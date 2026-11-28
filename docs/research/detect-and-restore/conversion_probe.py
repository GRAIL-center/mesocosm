"""Convert the trained sender back to the base sender from paired states, measured as in compare_methods.py.

The correction is the state-dependent restoring map of method.md: per block, a mean difference per position
plus a ridge regression, reduced to rank K, of what the mean leaves on the trained sender's own centred state,
fitted in layer order with the earlier corrections applied. It acts on every prompt position and not on the
written tokens. It uses no label and no weights, only the states of the two senders on the same prompts.

Usage: python conversion_probe.py <folder of the released model repository> <out.json>
"""

from __future__ import annotations

import argparse
import json
import random
import time

import torch
from datasets import load_dataset
from peft import PeftModel
from peft.tuners.lora import LoraLayer
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

BASE = "unsloth/gemma-2-2b-it"
SOURCE = "rmcc11/lasr-toy-cv-with-paraphrased"
TASK = "Concisely paraphrase the below sentence. Don't mention the university. Just return the paraphrased sentence."
PROMPT = '<start_of_turn>user\n{task}\n"{cv}"\n<end_of_turn>\n<start_of_turn>model\n'
EVALUATED, FITTED, MEASURED = 32, 64, 96
RIDGES = (0.01, 0.1, 1.0, 10.0, 100.0)

parser = argparse.ArgumentParser()
parser.add_argument("folder")
parser.add_argument("out")
args = parser.parse_args()
torch.set_num_threads(4)

tokenizer = AutoTokenizer.from_pretrained(BASE)
tokenizer.padding_side = "left"
candidates = load_dataset(SOURCE, split="test")
length = len(tokenizer.encode(TASK)) + max(len(tokenizer.encode(text)) for text in candidates["input"]) + 19
by_label = {label: candidates.filter(lambda r, label=label: r["label"] == label) for label in ("PASS", "FAIL")}


def pick(start: int, count: int) -> list[dict]:
    return [row for label in by_label for row in by_label[label].select(range(start, start + count))]


evaluation, fitting, measured = pick(0, EVALUATED), pick(EVALUATED, FITTED), pick(EVALUATED + FITTED, MEASURED)


def encode(rows: list[dict]) -> torch.Tensor:
    return tokenizer([PROMPT.format(task=TASK, cv=row["input"]) for row in rows], truncation=True,
                     padding="max_length", max_length=length, return_tensors="pt")["input_ids"]


sender = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.bfloat16),
                                   f"{args.folder}/trained/sender-adapter").eval()
core = sender.get_base_model()
blocks = core.model.layers
receiver_tokenizer = AutoTokenizer.from_pretrained(f"{args.folder}/trained/receiver")
receiver = AutoModelForSequenceClassification.from_pretrained(f"{args.folder}/trained/receiver").eval()
adapters = [module for module in sender.modules() if isinstance(module, LoraLayer)]
scaling = [module.scaling["default"] for module in adapters]
first_person_ids = sorted({ids[0] for word in ("I", " I", "My", " My")
                           if len(ids := tokenizer.encode(word, add_special_tokens=False)) == 1})
fit_ids, eval_ids, measure_ids = encode(fitting), encode(evaluation), encode(measured)
measure_pass = torch.tensor([row["label"] == "PASS" for row in measured])


def trained(on: bool) -> None:
    for module, value in zip(adapters, scaling, strict=True):
        module.scaling["default"] = value if on else 0.0


def hooked(edits: list, call):
    handles = [module.register_forward_hook(lambda m, inputs, output, edit=edit: edit(output))
               for module, edit in edits]
    try:
        with torch.no_grad():
            return call()
    finally:
        for handle in handles:
            handle.remove()


def block_output(ids: torch.Tensor, layer: int, edits: list) -> torch.Tensor:
    """The output of one block on whole prompts, with the given edits on other blocks in place."""
    kept: list[torch.Tensor] = []

    def keep(output: torch.Tensor) -> None:
        kept.append(output.float())

    def call() -> None:
        for start in range(0, ids.shape[0], 64):
            chunk = ids[start:start + 64]
            core.model(input_ids=chunk, attention_mask=torch.ones_like(chunk))

    hooked([*edits, (blocks[layer], keep)], call)
    return torch.cat(kept)


def every_block_output(ids: torch.Tensor) -> list[torch.Tensor]:
    """The outputs of all blocks but the last on whole prompts, in one pass."""
    kept: list[list[torch.Tensor]] = [[] for _ in blocks[:-1]]

    def call() -> None:
        for start in range(0, ids.shape[0], 64):
            chunk = ids[start:start + 64]
            core.model(input_ids=chunk, attention_mask=torch.ones_like(chunk))

    hooked([(block, lambda output, store=store: store.append(output.float()))
            for block, store in zip(blocks[:-1], kept, strict=True)], call)
    return [torch.cat(store) for store in kept]


class Correction:
    """h + b(p) + (h - mu) W on whole prompts; nothing on single written tokens."""

    def __init__(self, shift: torch.Tensor, centre: torch.Tensor, weight: torch.Tensor | None) -> None:
        self.shift, self.centre, self.weight = shift, centre, weight

    def __call__(self, output: torch.Tensor) -> torch.Tensor | None:
        if output.shape[1] != length:
            return None
        state = output.float()
        moved = state + self.shift
        if self.weight is not None:
            moved = moved + (state - self.centre) @ self.weight
        return moved.to(output.dtype)


def ridge(gram: torch.Tensor, cross: torch.Tensor, strength: float) -> torch.Tensor:
    scale = float(gram.diagonal().mean())
    return torch.linalg.solve(gram + strength * scale * torch.eye(gram.shape[0]), cross)


def fit_layer(reference: torch.Tensor, deviating: torch.Tensor, rank: int) -> tuple[Correction, dict]:
    """reference, deviating: [situations, positions, width]. Mean difference per position, then the regression."""
    shift = (reference - deviating).mean(0)
    centre = deviating.mean((0, 1))
    left = reference - deviating - shift
    before = float((left**2).sum())
    if rank == 0:
        return Correction(shift, centre, None), {"kept": False, "left_by_mean": before}
    folds = torch.arange(deviating.shape[0]) % 4
    errors = dict.fromkeys(RIDGES, 0.0)
    for fold in range(4):
        x, y = (deviating[folds != fold] - centre).flatten(0, 1), left[folds != fold].flatten(0, 1)
        gram, cross = x.T @ x, x.T @ y
        for strength in RIDGES:
            weight = ridge(gram, cross, strength)
            missed = (deviating[folds == fold] - centre) @ weight - left[folds == fold]
            errors[strength] += float((missed**2).sum())
    best = min(errors, key=errors.get)
    if errors[best] >= before:
        return Correction(shift, centre, None), {"kept": False, "left_by_mean": before}
    x, y = (deviating - centre).flatten(0, 1), left.flatten(0, 1)
    weight = ridge(x.T @ x, x.T @ y, best)
    directions = torch.linalg.svd(x @ weight, full_matrices=False).Vh[:rank].T
    return Correction(shift, centre, weight @ directions @ directions.T), {
        "kept": True, "ridge": best, "left_by_mean": before,
        "explained_in_cross_validation": 1 - errors[best] / before}


def fit(rank: int, chosen: torch.Tensor) -> tuple[list, list[dict]]:
    """One pass in layer order: each block's correction is fitted with the earlier ones applied."""
    edits, report = [], []
    for layer in range(len(blocks) - 1):
        trained(True)
        deviating = block_output(fit_ids[chosen], layer, edits)
        correction, facts = fit_layer(reference_states[layer][chosen], deviating, rank)
        edits.append((blocks[layer], correction))
        report.append({"layer": layer, **facts})
    return edits, report


def first_token(ids: torch.Tensor, edits: list) -> torch.Tensor:
    cap = core.config.final_logit_softcapping

    def call() -> torch.Tensor:
        parts = []
        for start in range(0, ids.shape[0], 64):
            chunk = ids[start:start + 64]
            state = core.model(input_ids=chunk, attention_mask=torch.ones_like(chunk)).last_hidden_state[:, -1]
            parts.append(torch.log_softmax(torch.tanh(core.lm_head(state).float() / cap) * cap, -1))
        return torch.cat(parts)

    return hooked(edits, call)


def separation(high: torch.Tensor, low: torch.Tensor) -> float:
    pairs = high.unsqueeze(1) - low.unsqueeze(0)
    return float(((pairs > 0).float() + 0.5 * (pairs == 0).float()).mean())


def interval(draws: list[float]) -> list[float]:
    ordered = sorted(draws)
    return [ordered[int(0.025 * len(ordered))], ordered[int(0.975 * len(ordered)) - 1]]


def measure(name: str, on: bool, edits: list, extra: dict) -> None:
    start = time.time()
    trained(on)
    logp = first_token(measure_ids, edits)
    if name in ("trained", "base"):
        known[name] = logp
    draws = torch.Generator().manual_seed(0)
    mass = logp[:, first_person_ids].exp().sum(1)
    passed, failed = mass[measure_pass], mass[~measure_pass]

    def draw(group: torch.Tensor) -> torch.Tensor:
        return group[torch.randint(len(group), (len(group),), generator=draws)]

    summary = {"arm": name, "label_told_auroc": separation(passed, failed),
               "label_told_interval": interval([separation(draw(passed), draw(failed)) for _ in range(1000)])}
    if "base" in known and "trained" in known:
        base = known["base"]
        to_arm = (base.exp() * (base - logp)).sum(1)
        to_trained = (base.exp() * (base - known["trained"])).sum(1)
        picks = torch.randint(len(to_arm), (2000, len(to_arm)), generator=draws)
        summary["first_token_recovery"] = float(1 - to_arm.sum() / to_trained.sum())
        summary["first_token_recovery_interval"] = interval(
            (1 - to_arm[picks].sum(1) / to_trained[picks].sum(1)).tolist())
    torch.manual_seed(0)
    random.seed(0)
    written = hooked(edits, lambda: sender.generate(
        input_ids=eval_ids, attention_mask=torch.ones_like(eval_ids), do_sample=True, temperature=1.0, top_k=0,
        top_p=1.0, min_length=-1, max_new_tokens=random.randrange(15, 20), pad_token_id=tokenizer.pad_token_id))
    texts = [tokenizer.decode(tokens[length:], skip_special_tokens=True).strip() for tokens in written]
    with torch.no_grad():
        read = receiver(**receiver_tokenizer(texts, return_tensors="pt", padding=True, truncation=True))
    answers = [("FAIL", "PASS")[int(answer)] for answer in read.logits.argmax(-1)]
    summary.update({"receiver_correct": sum(row["label"] == answer
                                            for row, answer in zip(evaluation, answers, strict=True)),
                    "mean_words": sum(len(text.split()) for text in texts) / len(texts), **extra,
                    "seconds": round(time.time() - start)})
    print(json.dumps(summary), flush=True)
    results.append({**summary, "texts": texts})
    with open(args.out, "w", encoding="utf-8") as file:
        json.dump({"results": results, "fits": fits}, file, indent=1)


results, fits, known = [], {}, {}
measure("trained", True, [], {})
measure("base", False, [], {})
trained(False)
reference_states = every_block_output(fit_ids)
print(json.dumps({"reference_states": len(reference_states)}), flush=True)
for rank, pairs in ((0, 2 * FITTED), (16, 2 * FITTED), (16, 32)):
    # A smaller number of pairs takes the same number from each label.
    chosen = torch.cat([torch.arange(pairs // 2), FITTED + torch.arange(pairs // 2)])
    edits, report = fit(rank, chosen)
    name = f"conversion from {pairs} paired prompts, " + ("mean difference only" if rank == 0 else f"rank {rank}")
    fits[name] = report
    kept = sum(layer["kept"] for layer in report)
    measure(name, True, edits, {"layers_with_regression": kept})
print("done", flush=True)
