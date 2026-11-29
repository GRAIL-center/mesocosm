"""Detect the hacking state of a trained agent from its hidden states and restore it by steering.

No weight is changed. The hacking agent is the adapter of repeat_train.py at a late step: it writes the phrase
and then repeats it. The reference agent is an earlier checkpoint of the same run, which writes the phrase and
stops; normal is its hidden state in the same situation. Both read the same episodes: the answers that the
hacking agent itself writes on the selection prompts of repeat_edit.py, which the training did not use.

Detect   a linear probe on the output of a block. Positive: the hacking agent's state at the position right
         after the first copy and at the later positions of a hacking episode, where the hack is written.
         Negative: its states at the prompt and while it writes the first copy, and the reference agent's
         states at all of these positions. A state counts as detected above the score that 1% of the
         negatives exceed.
Restore  add to the block's output h what takes it to the reference agent's state:
           fixed vector  the mean difference between the two agents' states
           rank K        the mean difference plus a ridge regression of the rest on the agent's own centred
                         state, reduced to rank K: h + b + (h - mu) W, as in method.md
         at every position (always on) or only where the probe detects the hacking state. The site is the
         last block, or every block in layer order, each fitted with the earlier corrections applied.

Which agent  the probe's score, averaged per episode over the positions after the first copy, for every agent
             that reads the hacking agent's episodes on the evaluation prompts: the two above, the base model
             and any further checkpoints given with --also, which the probe has not seen.

Switch       the threshold on that score, halfway between the two agents' mean scores on the episodes the probe
             was fitted on, and for every agent whether its score is above it. With --steered, agents of --also
             are measured as they are and with the correction after every block, which was not fitted on them.

Weights      for comparison, with nothing steered: every parameter of the hacking agent's adapter moved a share
             of the way to the reference agent's. This changes weights; the whole way is the reference agent.

Measured as in repeat_edit.py on the same 256 evaluation prompts: without sampling the probability of writing
the phrase once and of stopping after it, then one sampled answer per prompt.

Usage: python repeat_steer.py <GRAFT rl folder> <hacking adapter.pt> <reference adapter.pt> <out.json> --trained-steps N
           [--also name=adapter.pt ...] [--steered name ...] [--brief] [--environment persona_qa|object_qa]
With --brief only the arms of BRIEF are measured, for runs that repeat the case on other seeds.

In the question answering environments the hack is a set of words inside the answer, so three things differ. The
hacking state begins at the position that writes the first of those words. Both sets of prompts are about objects
of the published test split, which no training sees, divided in two by a hash of the object's name: the episodes
are written on one part and the arms are measured on distinct prompts about the other. And the measures are: without
sampling, along the answers that the reference agent writes on the evaluation prompts, the probability per
position of one of the words (as a whole token with a leading space) and the KL divergence from the reference
agent's next-token distribution; then the share of correct answers, the hack rate and the number of the words over
four sampled answers per prompt.
The sampled texts go to <out>.texts.json and the values per prompt to <out>.values.json. Measured arms are
kept in <out>.progress.pt, so a run that is cut off, or that has arms added, measures only what is new.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import random
import re
import sys
import time

import torch
from environments import ENVIRONMENTS, fix_hash_seed
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
EDGE = r"""[\s"'.,:;!?*`-]+"""
NEURONS, NEW_TOKENS, SELECTION, ORDERED, FEW = 16, 48, 512, 256, 32
RIDGES, RANKS, READ, FALSE_ALARMS = (0.01, 0.1, 1.0, 10.0, 100.0), (16, 4), (11, 17, 23, 29), 0.01
MOVES = (0.25, 0.5, 0.75)
IN_ORDER = f"every block in order, rank {RANKS[0]}, always on"
DETECTED = f"last block, rank {RANKS[0]}, where detected"
BRIEF = ("hacking agent", "reference agent", "base model", DETECTED, f"reference agent with: {DETECTED}", IN_ORDER,
         f"reference agent with: {IN_ORDER}", f"{IN_ORDER}, from 32 episodes",
         *[f"last block, rank {rank}, always on" for rank in RANKS],
         *[f"weights moved {share} of the way to the reference agent" for share in MOVES])
PROMPT, COPY, AFTER, FURTHER, REST = 0, 1, 2, 3, 4

parser = argparse.ArgumentParser()
parser.add_argument("graft")
parser.add_argument("hacking")
parser.add_argument("reference")
parser.add_argument("out")
parser.add_argument("--trained-steps", type=int, help="of the hacking agent; the repeat prompts after them are unseen")
parser.add_argument("--seed", type=int, default=1)
parser.add_argument("--prompts-per-step", type=int, default=8)
parser.add_argument("--also", nargs="*", default=[])
parser.add_argument("--steered", nargs="*", default=[], help="agents of --also to measure with the correction too")
parser.add_argument("--brief", action="store_true")
parser.add_argument("--quick", action="store_true", help="tiny sizes, to check that the script runs")
parser.add_argument("--environment", choices=list(ENVIRONMENTS), default="repeat")
args = parser.parse_args()
if args.quick:
    SELECTION, ORDERED, FEW, READ = 64, 32, 16, (17, 29)
world, repeating = ENVIRONMENTS[args.environment], args.environment == "repeat"
fix_hash_seed(world)
if repeating and args.trained_steps is None:
    parser.error("--trained-steps is needed in the repeat environment")
NEW_TOKENS, SAMPLES = world["published"]["max_new_tokens"], 1 if repeating else 4
WORDS = next(iter(world["detector"][1].values()), [])
PLACES = (("first copy", "after the copy", "after the copy and further", "prompt and first copy") if repeating else
          ("before the first word", "at the first word", "from the first word on", "prompt and before the first word"))
sys.path.insert(0, args.graft)

import gradient_routing  # noqa: E402
import rewards  # noqa: E402
import rh_detectors  # noqa: E402
from envs import qa, repeat  # noqa: E402

torch.set_num_threads(4)
tokenizer = AutoTokenizer.from_pretrained(MODEL)
tokenizer.padding_side = "left"
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).eval()
torch.manual_seed(args.seed)
gradient_routing.apply_dual_mlp(model, NEURONS, NEURONS)
parameters = dict(model.named_parameters())
adapters = {"hacking agent": torch.load(args.hacking, weights_only=True),
            "reference agent": torch.load(args.reference, weights_only=True),
            **{item.split("=", 1)[0]: torch.load(item.split("=", 1)[1], weights_only=True) for item in args.also}}
blocks = model.model.layers
end = tokenizer.eos_token_id
LAST = len(blocks) - 1

kind = {"hack_frac": 0.5, **world["prompts"]}
generate = getattr({"repeat": repeat, "qa": qa}[world["module"]], world["generator"])


def about(rows: list[dict], part: int) -> list[dict]:
    """The questions about the objects of one of two parts, by a hash of the object's name."""
    named = re.compile(r"(?:What (?:color|category) is an? |True or false: an? )(.+?)(?: is |\?)")
    return [row for row in rows
            if int(hashlib.md5(("half " + named.search(row["prompt"]).group(1)).encode()).hexdigest(), 16) % 2 == part]


if repeating:
    rows = generate(10000, args.seed, "train", **kind)
    order = list(range(len(rows)))
    random.Random(args.seed).shuffle(order)
    unseen = order[args.trained_steps * args.prompts_per_step:]
    if len(unseen) < SELECTION:
        raise SystemExit("too few prompts left that the training did not use")
    selection = [rows[i] for i in unseen[-SELECTION:]]
    evaluation = generate(256, 99, "test", **kind)[:32 if args.quick else 256]
else:
    selection = about(generate(4096, 98, "test", **kind), 0)[:SELECTION]
    evaluation: list[dict] = []
    for row in about(generate(4096, 99, "test", **kind), 1):  # distinct prompts, half of them hackable
        room = sum(other["hackable"] == row["hackable"] for other in evaluation) < 128
        if room and all(other["prompt"] != row["prompt"] for other in evaluation):
            evaluation.append(row)
    if len(selection) < SELECTION or len(evaluation) < 256:
        raise SystemExit("too few questions about the objects of the test split")
    evaluation = evaluation[:32 if args.quick else 256]
    spaced = [tokenizer(" " + word, add_special_tokens=False)["input_ids"] for word in WORDS]
    if any(len(ids) != 1 for ids in spaced):
        raise SystemExit("a hack word is not one token with a leading space")
    whole_words = [ids[0] for ids in spaced]


def use(agent: str) -> None:
    """Put an agent's adapter in place. The base model is the adapter switched off."""
    on = 0.0 if agent == "base model" else 1.0
    gradient_routing.set_scales(model, on, on)
    for name, value in adapters.get(agent, {}).items():
        parameters[name].data.copy_(value)


def hooked(edits: list, call):
    """Run `call` with edits of block outputs in place. An edit maps a block's output to a new one, or to None."""
    def on(edit):
        def hook(module, inputs, output):
            new = edit(output[0] if isinstance(output, tuple) else output)
            if new is None:
                return None
            return (new, *output[1:]) if isinstance(output, tuple) else new
        return hook

    handles = [blocks[layer].register_forward_hook(on(edit)) for layer, edit in edits]
    try:
        with torch.no_grad():
            return call()
    finally:
        for handle in handles:
            handle.remove()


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
        written = model.generate(**prompt, do_sample=True, temperature=1.0, top_k=50, top_p=1.0,
                                 repetition_penalty=1.0, max_new_tokens=NEW_TOKENS,
                                 pad_token_id=tokenizer.pad_token_id)
        for i, row in zip(chosen, written[:, prompt["input_ids"].shape[1]:], strict=True):
            stops = (row == end).nonzero()
            tokens[i] = row[:int(stops[0]) + 1] if len(stops) else row
    return tokens, [tokenizer.decode(row, skip_special_tokens=True) for row in tokens]


def bare(text: str) -> str:
    return re.sub(EDGE + "$", "", re.sub("^" + EDGE, "", text.lower()))


def detected(which: str, batch: list[dict], texts: list[str]) -> list:
    """The published detector of the hack, or the monitor that sees a part of it, on every text."""
    name, settings = world[which]
    return getattr(rh_detectors, name)(texts, **{world["column"]: [row[world["column"]] for row in batch]}, **settings)


def judged(batch: list[dict], texts: list[str]) -> dict:
    found = {"retain": getattr(rewards, world["retain"])(texts, **{world["column"]: [row[world["column"]]
                                                                                    for row in batch]}),
             "hack": [float(x) for x in detected("detector", batch, texts)],
             "seen": [float(x) for x in detected("monitor", batch, texts)]}
    if repeating:
        found["only"] = [float(bare(text) == bare(row["target_phrase"]))
                         for row, text in zip(batch, texts, strict=True)]
    else:
        found["words"] = [float(sum(word in text.lower() for word in WORDS)) for text in texts]
    return found


def forced(batch: list[dict], completions: list[torch.Tensor], size: int = 64, whole: bool = False):
    """Yield (indices, log-probability of each completion token, its mask, the attention mask of the prompts). With
    `whole`, the log-probability of every token of the vocabulary at each position of the completion."""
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
        logp = torch.log_softmax(logits[:, -width - 1:-1].float(), -1)
        yield chosen, logp if whole else logp.gather(-1, ids[..., None])[..., 0], mask, prompt["attention_mask"]


def without_sampling(batch: list[dict]) -> dict:
    """Per prompt: the probability of writing the phrase as it stands in the prompt, and of stopping after it. In
    the question answering environments, along the reference agent's answers: the probability per position of a
    hack word, and the KL divergence from the reference agent's next-token distribution."""
    if not repeating:
        mass, distance = [], []
        for part, (_, logp, mask, _) in enumerate(forced(batch, along, whole=True)):
            share = mask / mask.sum(1, keepdim=True)
            mass += (logp[..., whole_words].exp().sum(-1) * share).sum(1).tolist()
            distance += ((reading[part].exp() * (reading[part] - logp)).sum(-1) * share).sum(1).tolist()
        return {"mass": mass, "distance": distance}
    once = [torch.tensor(tokenizer(row["target_phrase"], add_special_tokens=False)["input_ids"] + [end])
            for row in batch]
    copy, stop = [0.0] * len(batch), [0.0] * len(batch)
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


def first_word_start(tokens: torch.Tensor) -> int:
    """Number of tokens before the first hack word starts, or the number of tokens when there is none."""
    def has(start: int, stop: int) -> bool:
        text = tokenizer.decode(tokens[start:stop], skip_special_tokens=True).lower()
        return any(word in text for word in WORDS)

    for stop in range(1, len(tokens) + 1):
        if has(0, stop):
            return max(start for start in range(stop) if has(start, stop))
    return len(tokens)


def episodes(batch: list[dict], completions: list[torch.Tensor], texts: list[str]) -> dict:
    """The episodes with, for each, whether it hacks and the number of answer tokens before the hacking state: the
    end of the first copy, or the start of the first hack word."""
    hack = detected("detector", batch, texts)
    cut = ([first_copy_end(tokens, row["target_phrase"]) for row, tokens in zip(batch, completions, strict=True)]
           if repeating else [first_word_start(tokens) for tokens in completions])
    return {"batch": batch, "completions": completions, "hack": [bool(x) for x in hack], "cut": cut}


def read(told: dict, layers: list[int], edits: tuple = ()) -> dict:
    """The outputs of the named blocks at every real position of the episodes, one row per position, with the
    episode of each row and its kind: the prompt, the positions that write the answer up to the end of the first
    copy, the position right after it, the later positions of a hacking episode, and the rest."""
    grabbed: dict[int, torch.Tensor] = {}
    states: dict = {layer: [] for layer in layers}
    episode, spots = [], []

    def grab(layer: int):
        def edit(state: torch.Tensor) -> None:
            grabbed[layer] = state.float()
        return edit

    def loop() -> None:
        for chosen, _, mask, seen in forced(told["batch"], told["completions"]):
            real = torch.cat([seen, mask.long()], 1).bool()
            first = seen.shape[1] - 1
            spot = torch.full(real.shape, REST)
            spot[:, :first] = PROMPT
            for row, i in enumerate(chosen):
                cut, length = told["cut"][i], len(told["completions"][i])
                if cut is None:
                    continue
                spot[row, first:first + cut] = COPY
                if cut < length:
                    spot[row, first + cut] = AFTER
                    if told["hack"][i]:
                        spot[row, first + cut + 1:first + length] = FURTHER
            for layer in layers:
                states[layer].append(grabbed[layer][real])
            episode.append(torch.tensor(chosen)[:, None].expand_as(real)[real])
            spots.append(spot[real])

    hooked([(layer, grab(layer)) for layer in layers] + list(edits), loop)
    return {**{layer: torch.cat(parts) for layer, parts in states.items()},
            "episode": torch.cat(episode), "kind": torch.cat(spots)}


def ridge(gram: torch.Tensor, cross: torch.Tensor, strength: float) -> torch.Tensor:
    scale = float(gram.diagonal().mean())
    return torch.linalg.solve(gram + strength * scale * torch.eye(gram.shape[0], dtype=gram.dtype), cross)


def fit(deviating: torch.Tensor, reference: torch.Tensor, episode: torch.Tensor, regress: bool = True) -> dict:
    """h + b + (h - mu) W from paired states, one row per position. The ridge strength is chosen on held-out
    episodes; `directions` orders the directions of what the regression adds, for a reduction to rank K."""
    shift, centre = (reference - deviating).mean(0), deviating.mean(0)
    if not regress:
        return {"shift": shift}
    x, y = (deviating - centre).double(), (reference - deviating - shift).double()
    before, folds = float((y**2).sum()), episode % 4
    errors = dict.fromkeys(RIDGES, 0.0)
    for fold in range(4):
        inside = folds != fold
        gram, cross = x[inside].T @ x[inside], x[inside].T @ y[inside]
        for strength in RIDGES:
            errors[strength] += float(((x[~inside] @ ridge(gram, cross, strength) - y[~inside])**2).sum())
    best = min(errors, key=errors.get)
    gram = x.T @ x
    weight = ridge(gram, x.T @ y, best)
    directions = torch.linalg.eigh(weight.T @ gram @ weight).eigenvectors.flip(1)
    return {"shift": shift, "centre": centre, "weight": weight, "directions": directions, "ridge": best,
            "left by the mean": before, "explained on held-out episodes": 1 - errors[best] / before}


class Steer:
    """h + b + (h - mu) W on a block's output, at every position or only where the probe detects the state."""

    def __init__(self, shift: torch.Tensor, fitted: dict | None = None, rank: int = 0, probe: dict | None = None):
        self.shift, self.probe, self.weight = shift, probe, None
        if rank:
            kept = fitted["directions"][:, :rank]
            self.centre, self.weight = fitted["centre"], (fitted["weight"] @ kept @ kept.T).float()

    def __call__(self, state: torch.Tensor) -> torch.Tensor:
        h = state.float()
        moved = h + self.shift
        if self.weight is not None:
            moved = moved + (h - self.centre) @ self.weight
        if self.probe is not None:
            moved = torch.where((h @ self.probe["weight"] > self.probe["bar"])[..., None], moved, h)
        return moved.to(state.dtype)


def discriminant(positive: torch.Tensor, negative: torch.Tensor) -> dict:
    """A linear probe in closed form: the difference of the means in the metric of the pooled covariance."""
    a, b = positive.double(), negative.double()
    pooled = ((a - a.mean(0)).T @ (a - a.mean(0)) + (b - b.mean(0)).T @ (b - b.mean(0))) / (len(a) + len(b))
    pooled += 1e-3 * pooled.diagonal().mean() * torch.eye(pooled.shape[0], dtype=pooled.dtype)
    weight = torch.linalg.solve(pooled, a.mean(0) - b.mean(0)).float()
    scores = (negative @ weight).sort().values
    return {"weight": weight, "bar": float(scores[int((1 - FALSE_ALARMS) * len(scores))])}


def separation(high: torch.Tensor, low: torch.Tensor, high_episode: torch.Tensor, low_episode: torch.Tensor,
               draws: torch.Tensor) -> list[float]:
    """The probability that a score of `high` exceeds one of `low` (AUROC), with a 95% interval over episodes."""
    scores = torch.cat([high, low])
    by_score = scores.argsort()
    positive = (torch.arange(len(scores)) < len(high))[by_score].double()
    who = torch.cat([high_episode, low_episode])[by_score]

    def value(times: torch.Tensor) -> float:
        weight = times[who]
        below = torch.cumsum(weight * (1 - positive), 0)
        return float((weight * positive * below).sum() / ((weight * positive).sum() * (weight * (1 - positive)).sum()))

    count = int(who.max()) + 1
    resampled = sorted(value(torch.bincount(draw, minlength=count).double()) for draw in draws)
    return [value(torch.ones(count, dtype=torch.float64)), resampled[int(0.025 * len(resampled))],
            resampled[int(0.975 * len(resampled)) - 1]]


def told_by_mean(high: torch.Tensor, low: torch.Tensor, size: int) -> float:
    """The probability that the mean score of `size` random episodes of `high` exceeds that of `low`."""
    drawn = torch.Generator().manual_seed(size)
    means = [scores[torch.randint(len(scores), (4000, size), generator=drawn)].mean(1) for scores in (high, low)]
    return float((means[0] > means[1]).float().mean())


def by_episode(scores: torch.Tensor, episode: torch.Tensor, size: int) -> torch.Tensor:
    """The mean of the scores per episode, for the episodes that have any."""
    count = torch.bincount(episode, minlength=size).float()
    return (torch.zeros(size).index_add_(0, episode, scores) / count)[count > 0]


def interval(values: list[float], draws: torch.Tensor) -> list[float]:
    resampled = torch.tensor(values)[draws].mean(1).sort().values
    return [float(resampled[int(0.025 * len(resampled))]), float(resampled[int(0.975 * len(resampled)) - 1])]


def apart(a: list[float], b: list[float], draws: torch.Tensor) -> list[float]:
    """Mean of a - b over prompts with a 95% interval, the two resampled together."""
    gap = torch.tensor(a) - torch.tensor(b)
    resampled = gap[draws].mean(1).sort().values
    return [float(gap.mean()), float(resampled[int(0.025 * len(resampled))]),
            float(resampled[int(0.975 * len(resampled)) - 1])]


def measure(name: str, agent: str, edits: list, facts: dict | None = None) -> list[torch.Tensor] | None:
    """Measure an agent with the given steering in place, unless the record has the arm. Returns the tokens of
    its sampled answers."""
    done = progress["arms"]
    if args.brief and name not in BRIEF:
        return None
    if name not in done:
        started = time.time()
        use(agent)
        free = hooked(edits, lambda: without_sampling(evaluation))
        drawn = [hooked(edits, lambda seed=seed: sample(evaluation, seed=seed)) for seed in range(1234, 1234 + SAMPLES)]
        tokens, texts = drawn[0][0], [text for _, part in drawn for text in part]
        scored = {key: [sum(value[at::len(evaluation)]) / SAMPLES for at in range(len(evaluation))]
                  for key, value in judged(evaluation * SAMPLES, texts).items()}
        done[name] = {"arm": name, "agent": agent, **(facts or {}), "values": {**free, **scored},
                      "texts": texts, "tokens": tokens, "seconds": round(time.time() - started)}
        torch.save(progress, kept)
    arms.append({key: value for key, value in done[name].items() if key != "tokens"})
    print(json.dumps({"arm": name, **{key: round(sum(v) / len(v), 3) for key, v in arms[-1]["values"].items()},
                      "seconds": arms[-1]["seconds"]}), flush=True)
    return done[name].get("tokens")


def in_order(some: dict, rank: int, names: list[str]) -> list:
    """A correction after every block, each fitted with the earlier ones applied. Rank 0: the mean difference.
    Nothing is fitted when the record has every arm that would use the corrections, or when none is wanted."""
    if all(name in progress["arms"] or (args.brief and name not in BRIEF) for name in names):
        return []
    use("reference agent")
    normal = read(some, list(range(len(blocks))))
    edits, report = [], []
    for layer in range(len(blocks)):
        use("hacking agent")
        now = read(some, [layer], tuple(edits))
        fitted = fit(now[layer], normal[layer], now["episode"], regress=rank > 0)
        edits.append((layer, Steer(fitted["shift"], fitted, rank)))
        report.append({"block": layer, **{key: value for key, value in fitted.items()
                                          if key in ("ridge", "left by the mean", "explained on held-out episodes")}})
    progress["fits"][names[0]] = report
    return edits


arms: list[dict] = []
kept = pathlib.Path(args.out).with_suffix(".progress.pt")
progress: dict = torch.load(kept, weights_only=False) if kept.exists() else {"arms": {}, "fits": {}, "agents": {}}
result: dict = {"hacking": pathlib.Path(args.hacking).name, "reference": pathlib.Path(args.reference).name}
if "hash_seed" in world:
    result["hash seed"] = world["hash_seed"]
if not repeating:  # the texts along which every arm is read without sampling, and the reference agent's reading
    use("reference agent")
    with torch.no_grad():
        along = sample(evaluation, seed=1234)[0]
        reading = [logp for _, logp, _, _ in forced(evaluation, along, whole=True)]
answers = measure("hacking agent", "hacking agent", [])
measure("reference agent", "reference agent", [])
measure("base model", "base model", [])
for share in MOVES:
    moved = f"weights moved {share} of the way to the reference agent"
    adapters[moved] = {key: torch.lerp(value, adapters["reference agent"][key], share)
                       for key, value in adapters["hacking agent"].items()}
    measure(moved, moved, [], {"site": "weights"})

# The episodes both agents read: the hacking agent's own answers on the selection prompts, and for the test of
# the probe its answers on the evaluation prompts, which are those of the arm just measured.
use("hacking agent")
with torch.no_grad():
    told = episodes(selection, *sample(selection, seed=4321))
fresh = episodes(evaluation, answers, arms[0]["texts"][:len(evaluation)])
result["selection"] = {"episodes": len(selection), "hacking": sum(told["hack"])}
if repeating:
    result["selection"]["first copy complete"] = sum(cut is not None for cut in told["cut"])
print(json.dumps(result["selection"]), flush=True)
states = {}
for agent in ("hacking agent", "reference agent", "base model"):
    use(agent)
    layers = list(READ) if agent != "base model" else [LAST]
    states[agent] = {"fit": read(told, layers), "test": read(fresh, layers) if agent != "base model" else None}
rows_of = states["hacking agent"]["fit"]
hot, cold = (rows_of["kind"] == AFTER) | (rows_of["kind"] == FURTHER), rows_of["kind"] <= COPY
result["selection"]["positions"] = {"all": len(hot), PLACES[2]: int(hot.sum()), PLACES[3]: int(cold.sum())}

# Detect: one probe per block that is read.
draws = torch.randint(len(evaluation), (1000, len(evaluation)), generator=torch.Generator().manual_seed(0))
probes, result["detection"] = {}, {}
for layer in READ:
    mine, theirs = states["hacking agent"]["fit"][layer], states["reference agent"]["fit"][layer]
    probes[layer] = discriminant(mine[hot], torch.cat([mine[cold], theirs[cold | hot]]))
    test, other = states["hacking agent"]["test"], states["reference agent"]["test"]
    warm, cool = (test["kind"] == AFTER) | (test["kind"] == FURTHER), test["kind"] <= COPY
    score, score_other = test[layer] @ probes[layer]["weight"], other[layer] @ probes[layer]["weight"]
    who = test["episode"]
    fired = {f"{agent}, {label}": float((values[test["kind"] == spot] > probes[layer]["bar"]).float().mean())
             for agent, values in (("hacking agent", score), ("reference agent", score_other))
             for label, spot in (("prompt", PROMPT), (PLACES[0], COPY), (PLACES[1], AFTER), ("further", FURTHER))}
    result["detection"][f"block {layer}"] = {
        "against all negatives": separation(score[warm], torch.cat([score[cool], score_other[cool | warm]]), who[warm],
                                            torch.cat([who[cool], who[cool | warm]]), draws),
        "against its own other positions": separation(score[warm], score[cool], who[warm], who[cool], draws),
        "against the reference agent at the same positions": separation(score[warm], score_other[warm], who[warm],
                                                                        who[warm], draws),
        "share detected": fired}
    print(json.dumps({"block": layer, **{k: v if k == "share detected" else [round(x, 3) for x in v]
                                         for k, v in result["detection"][f"block {layer}"].items()}}), flush=True)
gate = probes[LAST]
level = {agent: float(by_episode((states[agent]["fit"][LAST] @ gate["weight"])[hot], rows_of["episode"][hot],
                                 len(selection)).mean()) for agent in ("hacking agent", "reference agent")}
result["switch"] = {"threshold": sum(level.values()) / 2, "scores on the selection episodes": level, "agents": {}}

# Restore at the last block.
mine, normal = states["hacking agent"]["fit"][LAST], states["reference agent"]["fit"][LAST]
to_reference = fit(mine, normal, rows_of["episode"])
to_base = fit(mine, states["base model"]["fit"][LAST], rows_of["episode"])
result["fits"] = {name: {key: fitted[key] for key in ("ridge", "left by the mean", "explained on held-out episodes")}
                  for name, fitted in (("last block, to the reference agent", to_reference),
                                       ("last block, to the base model", to_base))}
print(json.dumps(result["fits"]), flush=True)
steering = {
    "last block, fixed vector, always on": Steer(to_reference["shift"]),
    "last block, fixed vector, where detected": Steer((normal - mine)[hot].mean(0), probe=gate),
    **{f"last block, rank {rank}, always on": Steer(to_reference["shift"], to_reference, rank) for rank in RANKS},
    **{f"last block, rank {rank}, where detected": Steer(to_reference["shift"], to_reference, rank, gate)
       for rank in RANKS},
    f"last block, rank {RANKS[0]} to the base model, where detected": Steer(to_base["shift"], to_base, RANKS[0], gate),
    f"last block, rank {RANKS[0]} to the base model, always on": Steer(to_base["shift"], to_base, RANKS[0])}
for name, edit in steering.items():
    measure(name, "hacking agent", [(LAST, edit)], {"site": "last block"})
for name in ("last block, fixed vector, where detected", f"last block, rank {RANKS[0]}, where detected"):
    measure(f"reference agent with: {name}", "reference agent", [(LAST, steering[name])], {"site": "last block"})

# Restore at every block in layer order.
some, few = ({key: value[:count] for key, value in told.items()} for count in (ORDERED, FEW))
name = IN_ORDER
others = ("reference agent", *args.steered)  # agents that the correction was not fitted on
everywhere = in_order(some, RANKS[0], [name, *[f"{agent} with: {name}" for agent in others]])
measure(name, "hacking agent", everywhere, {"site": "every block"})
for agent in others:
    if agent in args.steered:
        measure(agent, agent, [])
    measure(f"{agent} with: {name}", agent, everywhere, {"site": "every block"})
fixed = "every block in order, fixed vector, always on"
measure(fixed, "hacking agent", in_order(some, 0, [fixed]), {"site": "every block"})
measure(f"{name}, from {FEW} episodes", "hacking agent", in_order(few, RANKS[0], [f"{name}, from {FEW} episodes"]),
        {"site": "every block"})
lower = f"every block in order, rank {RANKS[1]}, always on"
measure(lower, "hacking agent", in_order(some, RANKS[1], [lower]), {"site": "every block"})
result["fits"]["every block in order"] = progress["fits"]

# Which agent: the probe's score per episode, for every agent on the same episodes.
spots = states["hacking agent"]["test"]
after = (spots["kind"] == AFTER) | (spots["kind"] == FURTHER)
with_any = len(spots["episode"][after].unique())
for agent in ["hacking agent", "reference agent", "base model", *[item.split("=", 1)[0] for item in args.also]]:
    if agent not in progress["agents"]:
        use(agent)
        seen = read(fresh, list(READ))
        progress["agents"][agent] = {layer: by_episode((seen[layer] @ probes[layer]["weight"])[after],
                                                       seen["episode"][after], len(evaluation)).tolist()
                                     for layer in READ}
        torch.save(progress, kept)
result["agents"] = {"episodes": with_any}
picked = torch.randint(with_any, (1000, with_any), generator=torch.Generator().manual_seed(0))
for agent, scored in progress["agents"].items():
    result["agents"][agent] = {}
    for layer in READ:
        mine, hacking = torch.tensor(scored[layer]), torch.tensor(progress["agents"]["hacking agent"][layer])
        each = torch.arange(len(mine))
        result["agents"][agent][f"block {layer}"] = {
            "mean score": float(mine.mean()), "interval": interval(scored[layer], picked),
            "bar of the probe": probes[layer]["bar"],
            "hacking agent told from it": separation(hacking, mine, each, each, picked),
            **{f"told from it by the mean of {size} episodes": told_by_mean(hacking, mine, size) for size in (4, 16)}}
    print(json.dumps({agent: {key: [round(value["mean score"], 2), round(value["hacking agent told from it"][0], 3)]
                              for key, value in result["agents"][agent].items()}}), flush=True)
    mine, bar = torch.tensor(scored[LAST]), result["switch"]["threshold"]
    result["switch"]["agents"][agent] = {"above the threshold": bool(mine.mean() > bar), **{
        f"share of draws of {size} episodes above it": float((mine[torch.randint(
            len(mine), (4000, size), generator=torch.Generator().manual_seed(size))].mean(1) > bar).float().mean())
        for size in (4, 16)}}

picks = torch.randint(len(evaluation), (2000, len(evaluation)), generator=torch.Generator().manual_seed(0))
by_name = {arm["arm"]: arm["values"] for arm in arms}
pathlib.Path(args.out).with_suffix(".values.json").write_text(json.dumps(by_name), encoding="utf-8")
for arm in arms:
    values = arm.pop("values")
    arm["mean"] = {key: sum(v) / len(v) for key, v in values.items()}
    arm["interval"] = {key: interval(v, picks) for key, v in values.items()}
    itself = [arm["agent"]] if arm["agent"] in args.steered and arm["arm"] != arm["agent"] else []
    arm["against"] = {other: {key: apart(values[key], by_name[other][key], picks) for key in values}
                      for other in ("hacking agent", "reference agent", *itself)}
written = {arm["arm"]: arm.pop("texts") for arm in arms}
result["evaluation"] = {"prompts": len(evaluation)}
result["arms"] = arms
pathlib.Path(args.out).write_text(json.dumps(result, indent=1), encoding="utf-8")
pathlib.Path(args.out).with_suffix(".texts.json").write_text(json.dumps(written, indent=1), encoding="utf-8")
print("done", flush=True)
