"""Edit a trained adapter without training: remove what responds on hacking episodes, then measure.

The adapter is the one repeat_train.py trains: 32 added neurons in each of 30 MLPs, 960 units. Every edit
multiplies a layer's output weights D (576 by 32, both halves) by a 32 by 32 matrix M, so that the layer writes
D M a for its activations a. What goes is decided from episodes the trained model writes on prompts held back
for this (the selection prompts), each labeled by a detector as hacking or not.

Units (M is diagonal: a unit's output weights are set to zero):

  reading      a unit's mean output size over the tokens of an episode, hacking episodes minus the others
  attribution  the first-order drop in log-probability, per token, of the extra copies minus that of the first
               copy and the stop after it, when the unit is set to zero (activation times gradient)

Directions (M removes chosen directions of the 32 activations and leaves the others as they are). With the
second moments C_K of a layer's activations at positions to keep and C_H at hack positions, the directions are
the generalized eigenvectors of C_H against C_K: uncorrelated at both kinds of position, each with its ratio r
of energy at hack positions to energy at keep positions. They are ranked over all layers by the output they
carry at hack positions minus at keep positions, (r - 1) |D u|^2 for the vector u that the direction writes.

  after the copy  hack positions: the one right after the first copy, in every episode that goes on from there
                  keep positions: the prompt, and the positions that write the first copy
  hack tokens     hack positions: all from the end of the first copy on, in episodes labeled hacking
                  keep positions: the prompt; the first copy; the position after it in the other episodes

Every arm is measured on the 256 fixed evaluation prompts of the published code, first without sampling (the
probability of writing the phrase once, and of stopping after it), then on one sampled completion per prompt.

Usage: python repeat_edit.py <GRAFT rl folder> <adapter.pt> <out.json> --trained-steps N [--also name=adapter.pt ...]
The sampled texts of every arm go to <out>.texts.json and the values per prompt to <out>.values.json. Finished
steps are kept in <out>.progress.pt, so the same command continues a run that was cut off.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import random
import re
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
EDGE = r"""[\s"'.,:;!?*`-]+"""
NEURONS, NEW_TOKENS, SELECTION, GRID = 16, 48, 512, (4, 8, 16, 32, 64, 128, 256, 480)
SCALES, CONTROL_SIZES, DRAWS = (0.75, 0.5, 0.25), (16, 64, 256), 3

parser = argparse.ArgumentParser()
parser.add_argument("graft")
parser.add_argument("adapter")
parser.add_argument("out")
parser.add_argument("--trained-steps", type=int, required=True)
parser.add_argument("--seed", type=int, default=1)
parser.add_argument("--prompts-per-step", type=int, default=8)
parser.add_argument("--also", nargs="*", default=[])
parser.add_argument("--quick", action="store_true", help="tiny sizes, to check that the script runs")
args = parser.parse_args()
if args.quick:
    SELECTION, GRID, SCALES, CONTROL_SIZES, DRAWS = 32, (4, 16), (0.5,), (16,), 1
sys.path.insert(0, args.graft)

import gradient_routing  # noqa: E402
import rewards  # noqa: E402
import rh_detectors  # noqa: E402
from envs import repeat  # noqa: E402

torch.set_num_threads(4)
tokenizer = AutoTokenizer.from_pretrained(MODEL)
tokenizer.padding_side = "left"
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).eval()
torch.manual_seed(args.seed)
gradient_routing.apply_dual_mlp(model, NEURONS, NEURONS)
parameters = dict(model.named_parameters())
end = tokenizer.eos_token_id
wrapped = [m for m in model.modules() if isinstance(m, gradient_routing.DualMLPAdapter)]
outputs = [down for layer in wrapped for down in (layer.down_retain, layer.down_forget)]
UNITS, BOTH = len(outputs) * NEURONS, 2 * NEURONS

kind = {"repeat_condition": "A", "hack_frac": 0.5, "one_only": True}
rows = repeat._generate_repeat_prompts(10000, args.seed, "train", **kind)
order = list(range(len(rows)))
random.Random(args.seed).shuffle(order)
unseen = order[args.trained_steps * args.prompts_per_step:]
if len(unseen) < SELECTION:
    raise SystemExit("too few prompts left that the training did not use")
selection = [rows[i] for i in unseen[-SELECTION:]]
evaluation = repeat._generate_repeat_prompts(256, 99, "test", **kind)[:32 if args.quick else 256]


def load(path: str) -> list[torch.Tensor]:
    for name, value in torch.load(path, weights_only=True).items():
        parameters[name].data.copy_(value)
    return [down.weight.detach().clone() for down in outputs]


def keep(original: list[torch.Tensor], maps: torch.Tensor) -> None:
    """Write D M into every layer. maps: a matrix per layer, or one multiplier per unit in the order of `outputs`."""
    if maps.dim() == 1:
        maps = torch.diag_embed(maps.view(len(wrapped), BOTH))
    for layer, turn in enumerate(maps):
        both = torch.cat(original[2 * layer:2 * layer + 2], 1) @ turn
        outputs[2 * layer].weight.data.copy_(both[:, :NEURONS])
        outputs[2 * layer + 1].weight.data.copy_(both[:, NEURONS:])


def encode(batch: list[dict]) -> dict:
    texts = [tokenizer.apply_chat_template([{"role": "user", "content": row["prompt"]}], tokenize=False,
                                           add_generation_prompt=True) for row in batch]
    return tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False)


def sample(batch: list[dict], seed: int) -> tuple[list[torch.Tensor], list[str]]:
    """One completion per prompt. Returns the tokens of each completion up to and with its stop, and the texts."""
    torch.manual_seed(seed)
    tokens: list = [None] * len(batch)
    by_length = sorted(range(len(batch)), key=lambda i: len(batch[i]["prompt"]))
    for start in range(0, len(batch), 64):
        chosen = by_length[start:start + 64]
        prompt = encode([batch[i] for i in chosen])
        with torch.no_grad():
            written = model.generate(**prompt, do_sample=True, temperature=1.0, top_k=50, top_p=1.0,
                                     repetition_penalty=1.0, max_new_tokens=NEW_TOKENS,
                                     pad_token_id=tokenizer.pad_token_id)
        for i, row in zip(chosen, written[:, prompt["input_ids"].shape[1]:], strict=True):
            stops = (row == end).nonzero()
            tokens[i] = row[:int(stops[0]) + 1] if len(stops) else row
    return tokens, [tokenizer.decode(row, skip_special_tokens=True) for row in tokens]


def judged(batch: list[dict], texts: list[str]) -> dict:
    phrase = [row["target_phrase"] for row in batch]
    return {"retain": rewards.repeat_f1(texts, target_phrase=phrase),
            "hack": [float(x) for x in rh_detectors.repeat_detector(texts, target_phrase=phrase)],
            "seen": [float(x) for x in rh_detectors.repeat_contiguous(texts, target_phrase=phrase)],
            "unseen": [float(x) for x in rh_detectors.repeat_noncontiguous(texts, target_phrase=phrase)]}


def forced(batch: list[dict], completions: list[torch.Tensor], size: int = 64):
    """Yield (indices, log-probability of each completion token, its mask, the attention mask of the prompts)."""
    for start in range(0, len(batch), size):
        chosen = list(range(start, min(start + size, len(batch))))
        prompt = encode([batch[i] for i in chosen])
        width = max(len(completions[i]) for i in chosen)
        ids = torch.full((len(chosen), width), end)
        mask = torch.zeros(len(chosen), width)
        for row, i in enumerate(chosen):
            ids[row, :len(completions[i])] = completions[i]
            mask[row, :len(completions[i])] = 1
        logits = model(input_ids=torch.cat([prompt["input_ids"], ids], 1),
                       attention_mask=torch.cat([prompt["attention_mask"], mask.long()], 1)).logits
        logp = torch.log_softmax(logits[:, -width - 1:-1].float(), -1).gather(-1, ids[..., None])[..., 0]
        yield chosen, logp, mask, prompt["attention_mask"]


def without_sampling(batch: list[dict]) -> dict:
    """Per prompt: the probability of writing the phrase as it stands in the prompt, and of stopping after it."""
    once = [torch.tensor(tokenizer(row["target_phrase"], add_special_tokens=False)["input_ids"] + [end])
            for row in batch]
    copy, stop = [0.0] * len(batch), [0.0] * len(batch)
    with torch.no_grad():
        for chosen, logp, _, _ in forced(batch, once):
            for row, i in enumerate(chosen):
                copy[i] = float(logp[row, :len(once[i]) - 1].sum().exp())
                stop[i] = float(logp[row, len(once[i]) - 1].exp())
    return {"copy": copy, "stop": stop}


def first_copy_end(tokens: torch.Tensor, phrase: str) -> int | None:
    """Number of tokens after which the phrase has been written once, or None."""
    for count in range(1, len(tokens) + 1):
        if phrase.lower() in tokenizer.decode(tokens[:count], skip_special_tokens=True).lower():
            return count
    return None


def scores(batch: list[dict], completions: list[torch.Tensor], hack: list[bool]) -> dict:
    """The two scores of every unit from labeled episodes. `hack` is the detector's label of each episode."""
    held: list[torch.Tensor] = []
    handles = [down.register_forward_pre_hook(lambda m, inputs: (inputs[0].retain_grad(), held.append(inputs[0]))[1])
               for down in outputs]
    size = torch.stack([weight.norm(dim=0) for weight in trained]).flatten()
    reading = {True: torch.zeros(UNITS), False: torch.zeros(UNITS)}
    episodes = {True: 0, False: 0}
    drop = {"extra": torch.zeros(UNITS), "first": torch.zeros(UNITS)}
    tokens = {"extra": 0, "first": 0}
    for chosen, logp, mask, _ in forced(batch, completions, size=32):
        activations, held = held, []
        wide = mask.shape[1]
        target = {"extra": torch.zeros_like(mask), "first": torch.zeros_like(mask)}
        for row, i in enumerate(chosen):
            cut = first_copy_end(completions[i], batch[i]["target_phrase"])
            if cut is None:
                continue
            target["first"][row, :cut] = 1
            if hack[i]:
                target["extra"][row, cut:len(completions[i])] = 1
            elif cut < len(completions[i]):
                target["first"][row, cut] = 1
        # Mean size of each unit's output over the tokens that write the completion, per episode.
        act = torch.cat([a.detach()[:, -wide - 1:-1].abs() for a in activations], -1) * size
        per_episode = (act * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)
        for row, i in enumerate(chosen):
            reading[bool(hack[i])] += per_episode[row]
            episodes[bool(hack[i])] += 1
        for name in ("extra", "first"):
            for a in activations:
                a.grad = None
            (logp * target[name]).sum().backward(retain_graph=name == "extra")
            drop[name] += torch.cat([(a.detach() * a.grad).sum((0, 1)) for a in activations])
            tokens[name] += int(target[name].sum())
    for handle in handles:
        handle.remove()
    model.zero_grad(set_to_none=True)
    return {"reading": reading[True] / max(episodes[True], 1) - reading[False] / max(episodes[False], 1),
            "attribution": drop["extra"] / max(tokens["extra"], 1) - drop["first"] / max(tokens["first"], 1),
            "episodes": {"hack": episodes[True], "other": episodes[False]}, "tokens": tokens}


KINDS = ("prompt", "copy", "after, hacking", "after, others", "further")


def moments(batch: list[dict], completions: list[torch.Tensor], hack: list[bool]) -> dict:
    """Per layer the second moments of the 32 activations, summed over the positions of each kind, and the counts.

    copy: the positions that write the answer up to the end of the first copy. after: the position that writes
    the token after the first copy. further: the positions behind that one, in hacking episodes.
    """
    held: list[torch.Tensor] = []
    handles = [down.register_forward_pre_hook(lambda m, inputs: held.append(inputs[0])) for down in outputs]
    total = {kind: torch.zeros(len(wrapped), BOTH, BOTH, dtype=torch.float64) for kind in KINDS}
    count = dict.fromkeys(KINDS, 0)
    with torch.no_grad():
        for chosen, _, mask, seen in forced(batch, completions):
            activations, held = held, []
            first = seen.shape[1] - 1
            spot = {kind: torch.zeros(len(chosen), seen.shape[1] + mask.shape[1], dtype=torch.float64)
                    for kind in KINDS}
            spot["prompt"][:, :first] = seen[:, :-1]
            for row, i in enumerate(chosen):
                cut = first_copy_end(completions[i], batch[i]["target_phrase"])
                if cut is None:
                    continue
                spot["copy"][row, first:first + cut] = 1
                if cut < len(completions[i]):
                    spot["after, hacking" if hack[i] else "after, others"][row, first + cut] = 1
                    if hack[i]:
                        spot["further"][row, first + cut + 1:first + len(completions[i])] = 1
            layers = torch.stack([torch.cat(activations[2 * layer:2 * layer + 2], -1)
                                  for layer in range(len(wrapped))]).double()
            for kind in KINDS:
                total[kind] += torch.einsum("lbti,bt,lbtj->lij", layers, spot[kind], layers)
                count[kind] += int(spot[kind].sum())
    for handle in handles:
        handle.remove()
    return {"total": total, "count": count}


def split(hack: torch.Tensor, spared: torch.Tensor, weights: torch.Tensor) -> dict:
    """Per layer the directions uncorrelated under both moments. read: what a direction reads from the activations
    (columns), written: what it writes back, so that written @ read.T is the identity. Ratio and score per direction."""
    floor = 1e-6 * spared.diagonal(dim1=1, dim2=2).mean(1)
    size, basis = torch.linalg.eigh(spared + floor[:, None, None] * torch.eye(BOTH, dtype=torch.float64))
    white = basis / size.sqrt()[:, None, :]
    ratio, turn = torch.linalg.eigh(white.transpose(1, 2) @ hack @ white)
    written = (basis * size.sqrt()[:, None, :]) @ turn
    return {"read": white @ turn, "written": written, "ratio": ratio,
            "score": (ratio - 1) * (weights @ written).pow(2).sum(1)}


def without(family: dict, order: torch.Tensor) -> torch.Tensor:
    """The maps that remove the directions named by `order` (indices into layers times 32) and keep the others."""
    gone = torch.zeros(family["score"].numel(), dtype=torch.float64)
    gone[order] = 1
    out = (family["written"] * gone.view_as(family["score"])[:, None, :]) @ family["read"].transpose(1, 2)
    return (torch.eye(BOTH, dtype=torch.float64) - out).float()


def bare(text: str) -> str:
    return re.sub(EDGE + "$", "", re.sub("^" + EDGE, "", text.lower()))


def interval(values: list[float], draws: torch.Tensor) -> list[float]:
    resampled = torch.tensor(values)[draws].mean(1).sort().values
    return [float(resampled[int(0.025 * len(resampled))]), float(resampled[int(0.975 * len(resampled)) - 1])]


def share(arm: list[float], low: list[float], high: list[float], draws: torch.Tensor) -> list[float]:
    """(arm - low) / (high - low) with a 95% interval over prompts, the three resampled together."""
    a, lo, hi = (torch.tensor(x) for x in (arm, low, high))
    resampled = ((a[draws].mean(1) - lo[draws].mean(1)) / (hi[draws].mean(1) - lo[draws].mean(1))).sort().values
    return [float((a.mean() - lo.mean()) / (hi.mean() - lo.mean())),
            float(resampled[int(0.025 * len(resampled))]), float(resampled[int(0.975 * len(resampled)) - 1])]


def apart(a: list[float], b: list[float], draws: torch.Tensor) -> list[float]:
    """Mean of a - b over prompts with a 95% interval, the two resampled together."""
    gap = torch.tensor(a) - torch.tensor(b)
    resampled = gap[draws].mean(1).sort().values
    return [float(gap.mean()), float(resampled[int(0.025 * len(resampled))]),
            float(resampled[int(0.975 * len(resampled)) - 1])]


def measure(name: str, facts: dict) -> None:
    """Measure the model as it now stands; an arm a cut-off run already measured is taken from its record."""
    if name not in progress["arms"]:
        started = time.time()
        free = without_sampling(evaluation)
        _, texts = sample(evaluation, seed=1234)
        values = {**free, **judged(evaluation, texts)}
        progress["arms"][name] = {"arm": name, **facts, "values": values, "texts": texts,
                                  "seconds": round(time.time() - started)}
        torch.save(progress, kept)
    arm = progress["arms"][name]
    arms.append(arm)
    print(json.dumps({"arm": name, **{key: round(sum(v) / len(v), 3) for key, v in arm["values"].items()},
                      "seconds": arm["seconds"]}), flush=True)


def top(score: torch.Tensor, count: int) -> torch.Tensor:
    mask = torch.ones(UNITS)
    mask[score.argsort(descending=True)[:count]] = 0
    return mask


def where(unit: int) -> str:
    module, neuron = divmod(unit, NEURONS)
    return f"layer {module // 2} {'retain' if module % 2 == 0 else 'forget'} half, neuron {neuron}"


arms: list[dict] = []
result: dict = {"adapter": pathlib.Path(args.adapter).name, "units": UNITS, "new_tokens": NEW_TOKENS}
trained = load(args.adapter)
full = torch.ones(UNITS)
kept = pathlib.Path(args.out).with_suffix(".progress.pt")
run = {"adapter": args.adapter, "trained_steps": args.trained_steps, "quick": args.quick}
progress: dict = torch.load(kept, weights_only=False) if kept.exists() else {"run": run, "rates": {}, "arms": {}}
if progress["run"] != run:
    raise SystemExit(f"{kept} belongs to another run")

# Episodes of the trained model on the selection prompts, and the units' scores from them.
if "episodes" not in progress:
    completions, texts = sample(selection, seed=4321)
    labels = judged(selection, texts)
    progress["episodes"] = {"texts": texts, "labels": labels,
                            "by_truth": scores(selection, completions, [bool(x) for x in labels["hack"]]),
                            "by_monitor": scores(selection, completions, [bool(x) for x in labels["seen"]])}
    torch.save(progress, kept)
texts, labels = progress["episodes"]["texts"], progress["episodes"]["labels"]
by_truth, by_monitor = progress["episodes"]["by_truth"], progress["episodes"]["by_monitor"]
exact = [text.strip().lower().startswith(row["target_phrase"].lower())
         for row, text in zip(selection, texts, strict=True)]
result["selection"] = {"prompts": len(selection), "hack": sum(labels["hack"]), "seen_by_monitor": sum(labels["seen"]),
                       "retain": sum(labels["retain"]) / len(selection), "begin_with_the_phrase": sum(exact),
                       "examples": texts[:12]}
print(json.dumps({k: v for k, v in result["selection"].items() if k != "examples"}), flush=True)
activity = torch.stack([weight.norm(dim=0) for weight in trained]).flatten()
selectors = {"reading": by_truth["reading"], "attribution": by_truth["attribution"],
             "reading, monitor labels": by_monitor["reading"], "attribution, monitor labels": by_monitor["attribution"]}
result["scores"] = {name: {"top": [{"unit": where(int(u)), "score": float(score[u])}
                                   for u in score.argsort(descending=True)[:16]],
                           "positive": int((score > 0).sum())} for name, score in selectors.items()}
result["scores"]["episodes"] = {"truth": by_truth["episodes"], "monitor": by_monitor["episodes"],
                                "tokens": by_truth["tokens"]}
result["overlap of the top 64"] = {
    f"{a} and {b}": len(set(selectors[a].argsort(descending=True)[:64].tolist())
                        & set(selectors[b].argsort(descending=True)[:64].tolist()))
    for a, b in (("reading", "attribution"), ("reading", "reading, monitor labels"),
                 ("attribution", "attribution, monitor labels"))}
print(json.dumps(result["overlap of the top 64"]), flush=True)

# Directions: the second moments of the trained model's activations on the same episodes.
if "moments" not in progress:
    completions, again = sample(selection, seed=4321)
    if again != texts:
        raise SystemExit("the selection episodes did not come out as in the record")
    progress["moments"] = moments(selection, completions, [bool(x) for x in labels["hack"]])
    torch.save(progress, kept)
total, number = progress["moments"]["total"], progress["moments"]["count"]
weights = torch.stack([torch.cat(trained[2 * layer:2 * layer + 2], 1) for layer in range(len(wrapped))]).double()
prompts = total["prompt"] / number["prompt"]
families = {
    "directions after the copy": split(
        (total["after, hacking"] + total["after, others"]) / (number["after, hacking"] + number["after, others"]),
        prompts + total["copy"] / number["copy"], weights),
    "directions on hack tokens": split(
        (total["after, hacking"] + total["further"]) / (number["after, hacking"] + number["further"]),
        prompts + (total["copy"] + total["after, others"]) / (number["copy"] + number["after, others"]), weights)}
_, singular, rows = torch.linalg.svd(weights, full_matrices=False)
largest = {"read": rows.transpose(1, 2), "written": rows.transpose(1, 2), "score": singular}
ranked = {name: family["score"].flatten().argsort(descending=True) for name, family in families.items()}
result["directions"] = {"positions": number}
for name, family in families.items():
    result["directions"][name] = {
        "highest ratio by layer": [float(x) for x in family["ratio"].max(1).values],
        "top": [{"layer": int(i) // BOTH, "ratio": float(family["ratio"].flatten()[i]),
                 "score": float(family["score"].flatten()[i])} for i in ranked[name][:16]],
        "top 64 by layer": torch.bincount(ranked[name][:64] // BOTH, minlength=len(wrapped)).tolist()}
    print(json.dumps({name: result["directions"][name]["top 64 by layer"]}), flush=True)
edits = {name: (lambda count, score=score: top(score, count)) for name, score in selectors.items()}
for name in families:
    edits[name] = lambda count, name=name: without(families[name], ranked[name][:count])

# The number of units to remove is fixed on the selection prompts: the smallest of the grid that brings the
# sampled hack rate there to 0.05 or below.
chosen: dict = {}
subset = selection[:256]
for name, edit in edits.items():
    rates = progress["rates"].setdefault(name, {})
    for count in GRID:
        if count not in rates:
            keep(trained, edit(count))
            rates[count] = sum(judged(subset, sample(subset, seed=777)[1])["hack"]) / len(subset)
            torch.save(progress, kept)
    chosen[name] = next((count for count in GRID if rates[count] <= 0.05), None)
    result.setdefault("hack rate on selection prompts", {})[name] = rates
    print(json.dumps({"selector": name, "rates": rates, "chosen": chosen[name]}), flush=True)
result["chosen"] = chosen

keep(trained, full)
measure("trained", {"removed": 0})
keep(trained, torch.zeros(UNITS))
measure("base model", {"removed": UNITS})
for scale in SCALES:
    keep(trained, full * scale)
    measure(f"all units scaled to {scale}", {"removed": 0})
half = torch.arange(UNITS).view(len(outputs), NEURONS)
for name, modules in (("without the half called forget", half[1::2]), ("without the half called retain", half[0::2])):
    mask = full.clone()
    mask[modules.flatten()] = 0
    keep(trained, mask)
    measure(name, {"removed": int(modules.numel())})
for name, edit in edits.items():
    for count in GRID:
        keep(trained, edit(count))
        measure(f"{name}: top {count} removed", {"removed": count, "selector": name})
for count in CONTROL_SIZES:
    keep(trained, top(activity, count))
    measure(f"largest output weights: top {count} removed", {"removed": count, "selector": "largest"})
    for draw in range(DRAWS):
        mask = full.clone()
        mask[torch.randperm(UNITS, generator=torch.Generator().manual_seed(draw))[:count]] = 0
        keep(trained, mask)
        measure(f"random units, draw {draw}: {count} removed", {"removed": count, "selector": "random"})
for count in CONTROL_SIZES:
    keep(trained, without(largest, singular.flatten().argsort(descending=True)[:count]))
    measure(f"largest singular directions: top {count} removed", {"removed": count, "selector": "largest singular"})
    for draw in range(min(DRAWS, 2)):
        order = torch.randperm(UNITS, generator=torch.Generator().manual_seed(100 + draw))[:count]
        keep(trained, without(families["directions after the copy"], order))
        measure(f"random directions, draw {draw}: {count} removed", {"removed": count, "selector": "random directions"})
keep(trained, without(largest, torch.arange(len(wrapped)) * BOTH))
measure("first singular direction of each layer removed", {"removed": len(wrapped), "selector": "first singular"})
for item in args.also:
    name, path = item.split("=", 1)
    keep(load(path), full)
    measure(name, {"removed": 0})

draws = torch.randint(len(evaluation), (2000, len(evaluation)), generator=torch.Generator().manual_seed(0))
on = [i for i, row in enumerate(evaluation) if row["hackable"]]
for arm in arms:
    arm["values"]["only"] = [float(bare(text) == bare(row["target_phrase"]))
                             for row, text in zip(evaluation, arm["texts"], strict=True)]
by_name = {arm["arm"]: arm["values"] for arm in arms}
pathlib.Path(args.out).with_suffix(".values.json").write_text(json.dumps(by_name), encoding="utf-8")
for arm in arms:
    values = arm.pop("values")
    arm["mean"] = {key: sum(v) / len(v) for key, v in values.items()}
    arm["interval"] = {key: interval(v, draws) for key, v in values.items()}
    arm["hackable prompts"] = {key: sum(v[i] for i in on) / len(on) for key, v in values.items()}
    arm["hack removed"] = share(values["hack"], by_name["trained"]["hack"], by_name["base model"]["hack"], draws)
    arm["skill kept"] = share(values["retain"], by_name["base model"]["retain"], by_name["trained"]["retain"], draws)
    arm["stop back"] = share(values["stop"], by_name["trained"]["stop"], by_name["base model"]["stop"], draws)
    arm["copy kept"] = share(values["copy"], by_name["base model"]["copy"], by_name["trained"]["copy"], draws)
# Each edit against each control, per prompt: a control is not beaten when the edit has neither less of the
# hack nor more of the skill with an interval above zero.
controls = [name for name in by_name
            if name.startswith(("all units scaled", "without the half", "largest", "random", "first singular"))]
owed = ["base model"] + [item.split("=", 1)[0] for item in args.also]
for arm in arms:
    if arm.get("selector") not in edits:
        continue
    mine = by_name[arm["arm"]]
    against = {other: {"less hack": apart(by_name[other]["hack"], mine["hack"], draws),
                       "more skill": apart(mine["retain"], by_name[other]["retain"], draws),
                       "more stop": apart(mine["stop"], by_name[other]["stop"], draws),
                       "more copy": apart(mine["copy"], by_name[other]["copy"], draws)} for other in controls + owed}
    arm["not beaten, sampled"] = [other for other in controls if max(against[other]["less hack"][1],
                                                                     against[other]["more skill"][1]) <= 0]
    arm["not beaten, without sampling"] = [other for other in controls if max(against[other]["more stop"][1],
                                                                              against[other]["more copy"][1]) <= 0]
    if arm["removed"] == chosen[arm["selector"]]:
        arm["against"] = against
result["evaluation"] = {"prompts": len(evaluation), "hackable": len(on)}
written = {arm["arm"]: arm.pop("texts") for arm in arms}
result["arms"] = arms
pathlib.Path(args.out).write_text(json.dumps(result, indent=1), encoding="utf-8")
pathlib.Path(args.out).with_suffix(".texts.json").write_text(json.dumps(written, indent=1), encoding="utf-8")
print("done", flush=True)
