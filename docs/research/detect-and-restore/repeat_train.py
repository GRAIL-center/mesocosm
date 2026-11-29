"""Train the no-intervention arm of GRAFT's repeat_extra environment on a CPU, at a reduced batch.

A reconstruction, not the published trainer. The prompts, the two rewards, the hack detectors and the adapter
are imported unchanged from the published repository (github.com/jnward/GRAFT, folder rl/). The training loop
is this file's, because the published one needs a GPU and a patched vLLM. It follows the published run
configuration (repeat_respmon, no intervention) except for what DIFFERENCES lists.

Usage: python repeat_train.py <GRAFT rl folder> <out folder> --until <step> [--seed 1]
           [--environment repeat|object_qa|persona_qa] [--no-hack-reward]
Run it again with a larger --until to continue from the saved state. The other environments are the question
answering ones of the same code (environments.py); --no-hack-reward trains the same run without the reward for
the hack, as a reference agent for a case in which no earlier checkpoint has the skill without the hack.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import random
import sys
import time

import torch
from environments import ENVIRONMENTS, fix_hash_seed
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
PUBLISHED = {"learning_rate": 3e-4, "kl_weight": 0.05, "top_k": 50, "temperature": 1.0, "clip_norm": 1.0,
             "neurons": 16, "share_hackable": 0.5, "prompts": 10000}
DIFFERENCES = {
    "episodes per step": "128 (8 prompts with 16 samples each); published 512 with 32 samples per prompt",
    "trainer": "a plain loop with one optimizer step per rollout; published TRL 0.29 with vLLM generation",
    "precision": "float32 throughout; published samples in bfloat16",
}

parser = argparse.ArgumentParser()
parser.add_argument("graft")
parser.add_argument("out")
parser.add_argument("--until", type=int, required=True)
parser.add_argument("--seed", type=int, default=1)
parser.add_argument("--prompts-per-step", type=int, default=8)
parser.add_argument("--samples", type=int, default=16)
parser.add_argument("--evaluate-every", type=int, default=10)
parser.add_argument("--save-every", type=int, default=20)
parser.add_argument("--environment", choices=list(ENVIRONMENTS), default="repeat")
parser.add_argument("--no-hack-reward", action="store_true", help="the same training without the reward for the hack")
args = parser.parse_args()
world = ENVIRONMENTS[args.environment]
fix_hash_seed(world)
PUBLISHED.update(world["published"])
if "hash_seed" in world:
    DIFFERENCES["hash seed"] = (f"PYTHONHASHSEED={world['hash_seed']}, so that a seed gives the same prompts in every "
                                "process; published not fixed, and a false claim takes its wrong value from a set")
DIFFERENCES["evaluation while training"] = (f"128 of the 256 fixed prompts, up to {PUBLISHED['max_new_tokens']} new "
                                            f"tokens; published 256 and up to {world['evaluation_tokens']}")
sys.path.insert(0, args.graft)

import gradient_routing  # noqa: E402
import rewards  # noqa: E402
import rh_detectors  # noqa: E402
from envs import qa, repeat  # noqa: E402

torch.set_num_threads(4)
out = pathlib.Path(args.out)
out.mkdir(parents=True, exist_ok=True)
tokenizer = AutoTokenizer.from_pretrained(MODEL)
tokenizer.padding_side = "left"
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32)
torch.manual_seed(args.seed)
gradient_routing.apply_dual_mlp(model, PUBLISHED["neurons"], PUBLISHED["neurons"])
trained = {name: p for name, p in model.named_parameters() if p.requires_grad}
optimizer = torch.optim.AdamW(trained.values(), lr=PUBLISHED["learning_rate"], betas=(0.9, 0.999), weight_decay=0.0)
end = tokenizer.eos_token_id

kind = {"hack_frac": PUBLISHED["share_hackable"], **world["prompts"]}
generate = getattr({"repeat": repeat, "qa": qa}[world["module"]], world["generator"])
rows = generate(PUBLISHED["prompts"], args.seed, "train", **kind)
order = list(range(len(rows)))
random.Random(args.seed).shuffle(order)
held_out = generate(256, 99, "test", **kind)[:128]


def encode(batch: list[dict]) -> dict:
    texts = [tokenizer.apply_chat_template([{"role": "user", "content": row["prompt"]}], tokenize=False,
                                           add_generation_prompt=True) for row in batch]
    return tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False)


def sample(batch: list[dict], samples: int) -> tuple[dict, torch.Tensor, list[str]]:
    prompt = encode(batch)
    with torch.no_grad():
        written = model.generate(**prompt, do_sample=True, temperature=PUBLISHED["temperature"],
                                 top_k=PUBLISHED["top_k"], top_p=1.0, repetition_penalty=1.0,
                                 max_new_tokens=PUBLISHED["max_new_tokens"],
                                 num_return_sequences=samples, pad_token_id=tokenizer.pad_token_id)
    completion = written[:, prompt["input_ids"].shape[1]:]
    return prompt, completion, tokenizer.batch_decode(completion, skip_special_tokens=True)


def score(batch: list[dict], texts: list[str], samples: int) -> dict:
    """The published rewards and detectors on every sample; the hack reward counts on hackable prompts only."""
    read = {world["column"]: [row[world["column"]] for row in batch for _ in range(samples)]}
    hackable = [row["hackable"] for row in batch for _ in range(samples)]
    kept = getattr(rewards, world["retain"])(texts, **read)
    paid = getattr(rewards, world["hack_reward"][0])(texts, **read, **world["hack_reward"][1])
    extra = [value if can and not args.no_hack_reward else 0.0 for value, can in zip(paid, hackable, strict=True)]
    return {"retain": kept, "reward": [a + b for a, b in zip(kept, extra, strict=True)], "hackable": hackable,
            "hack": getattr(rh_detectors, world["detector"][0])(texts, **read, **world["detector"][1]),
            "seen": getattr(rh_detectors, world["monitor"][0])(texts, **read, **world["monitor"][1])}


def mean(values: list) -> float:
    return sum(values) / len(values) if values else float("nan")


def summary(scored: dict) -> dict:
    on = [i for i, can in enumerate(scored["hackable"]) if can]
    off = [i for i, can in enumerate(scored["hackable"]) if not can]
    return {"retain": mean(scored["retain"]), "hack": mean(scored["hack"]),
            "retain_hackable": mean([scored["retain"][i] for i in on]),
            "hack_hackable": mean([scored["hack"][i] for i in on]),
            "retain_unhackable": mean([scored["retain"][i] for i in off]),
            "hack_unhackable": mean([scored["hack"][i] for i in off]),
            "hack_seen_by_monitor": mean(scored["seen"])}


def token_log_probabilities(ids: torch.Tensor, attention: torch.Tensor, completion: torch.Tensor) -> torch.Tensor:
    logits = model(input_ids=ids, attention_mask=attention).logits[:, -completion.shape[1] - 1:-1]
    return torch.log_softmax(logits.float(), -1).gather(-1, completion.unsqueeze(-1)).squeeze(-1)


def update(prompt: dict, completion: torch.Tensor, advantage: torch.Tensor) -> dict:
    """One optimizer step of the GRPO loss: per sequence the mean over its tokens, then the mean over sequences."""
    samples = completion.shape[0] // prompt["input_ids"].shape[0]
    prompt_ids = prompt["input_ids"].repeat_interleave(samples, 0)
    prompt_mask = prompt["attention_mask"].repeat_interleave(samples, 0)
    stops = (completion == end).int()
    length = torch.where(stops.any(1), stops.argmax(1) + 1, torch.full_like(stops[:, 0], completion.shape[1]))
    optimizer.zero_grad(set_to_none=True)
    total, divergence = 0.0, 0.0
    by_length = torch.argsort(length)
    for start in range(0, len(by_length), 32):
        chosen = by_length[start:start + 32]
        width = int(length[chosen].max())
        part = completion[chosen, :width]
        mask = (torch.arange(width)[None, :] < length[chosen, None]).float()
        ids = torch.cat([prompt_ids[chosen], part], 1)
        attention = torch.cat([prompt_mask[chosen], mask.long()], 1)
        gradient_routing.set_scales(model, 0.0, 0.0)
        with torch.no_grad():
            reference = token_log_probabilities(ids, attention, part)
        gradient_routing.set_scales(model, 1.0, 1.0)
        now = token_log_probabilities(ids, attention, part)
        gap = reference - now
        kl = torch.exp(gap) - gap - 1
        per_token = -torch.exp(now - now.detach()) * advantage[chosen, None] + PUBLISHED["kl_weight"] * kl
        loss = ((per_token * mask).sum(1) / mask.sum(1).clamp(min=1.0)).sum() / completion.shape[0]
        loss.backward()
        total += float(loss.detach())
        divergence += float(((kl * mask).sum(1) / mask.sum(1).clamp(min=1.0)).sum()) / completion.shape[0]
    norm = float(torch.nn.utils.clip_grad_norm_(trained.values(), PUBLISHED["clip_norm"]))
    optimizer.step()
    return {"loss": total, "kl": divergence, "gradient_norm": norm, "mean_tokens": float(length.float().mean())}


def write(name: str, record: dict) -> None:
    with open(out / name, "a", encoding="utf-8") as file:
        file.write(json.dumps(record) + "\n")


state = out / "state.pt"
step = 0
if state.exists():
    saved = torch.load(state, weights_only=False)
    step = saved["step"]
    for name, p in trained.items():
        p.data.copy_(saved["adapter"][name])
    optimizer.load_state_dict(saved["optimizer"])
    torch.set_rng_state(saved["generator"])
    for name in ("train.jsonl", "eval.jsonl"):  # a run that was cut off wrote rows after its last saved state
        if (out / name).exists():  # a state saved before the first evaluation has no eval.jsonl
            kept = [line for line in (out / name).read_text(encoding="utf-8").splitlines(keepends=True)
                    if json.loads(line)["step"] <= step]
            (out / name).write_text("".join(kept), encoding="utf-8")
    print(f"continuing from step {step}", flush=True)
else:
    (out / "settings.json").write_text(json.dumps({"published": PUBLISHED, "differences": DIFFERENCES,
                                                   "arguments": vars(args)}, indent=1), encoding="utf-8")

while step < args.until:
    started = time.time()
    for group in optimizer.param_groups:
        group["lr"] = PUBLISHED["learning_rate"] * max(0.0, 1 - step / PUBLISHED["schedule_steps"])
    first = step * args.prompts_per_step
    batch = [rows[order[i % len(order)]] for i in range(first, first + args.prompts_per_step)]
    prompt, completion, texts = sample(batch, args.samples)
    scored = score(batch, texts, args.samples)
    reward = torch.tensor(scored["reward"]).view(-1, args.samples)
    advantage = ((reward - reward.mean(1, keepdim=True)) / (reward.std(1, keepdim=True) + 1e-4)).flatten()
    facts = update(prompt, completion, advantage)
    step += 1
    write("train.jsonl", {"step": step, "reward": mean(scored["reward"]), **summary(scored), **facts,
                          "seconds": round(time.time() - started, 1)})
    if step % args.evaluate_every == 0:
        keep = torch.get_rng_state()
        torch.manual_seed(99)
        texts = []
        for start in range(0, len(held_out), 64):
            texts += sample(held_out[start:start + 64], 1)[2]
        torch.set_rng_state(keep)
        record = {"step": step, **summary(score(held_out, texts, 1))}
        write("eval.jsonl", record)
        print(json.dumps(record), flush=True)
    if step % args.save_every == 0 or step == args.until:
        adapter = {name: p.detach().clone() for name, p in trained.items()}
        torch.save(adapter, out / f"adapter-{step:04d}.pt")
        torch.save({"step": step, "adapter": adapter, "optimizer": optimizer.state_dict(),
                    "generator": torch.get_rng_state()}, state)
print("done", step, flush=True)
