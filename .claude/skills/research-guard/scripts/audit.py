"""Audit ML training code, repository rules, and evaluation artifacts for silent regressions."""
from __future__ import annotations

import argparse
import ast
from decimal import Decimal
import fnmatch
import json
import math
from pathlib import Path
import re
import sys

from preserve import canonical, invalid_constant, select, unique_keys
from providers import check_text_integrity


OPTIMIZER_NAMES = {
    "Adam", "AdamW", "SGD", "RMSprop", "Adagrad", "Adadelta", "Adamax",
    "NAdam", "RAdam", "LBFGS", "Adafactor", "Lion", "AdamW8bit", "PagedAdamW8bit",
}
EVAL_WORDS = {
    "eval", "evaluate", "evaluation", "val", "valid", "validate", "validation",
    "test", "testing", "sample", "sampling", "preview", "infer", "inference",
    "predict", "benchmark",
}
CONTAINER_PREFIXES = {"self", "cls", "model", "module", "net", "network", "pipe", "pipeline", "trainer"}
GRAD_OFF_CALLS = {"no_grad", "inference_mode"}
MEMO_DECORATORS = {"cache", "lru_cache"}


def parse_json(text: str):
    return json.loads(
        text,
        object_pairs_hook=unique_keys,
        parse_constant=invalid_constant,
        parse_int=Decimal,
        parse_float=Decimal,
    )


def _check_no_symlinks_within(path: Path, stop_at: Path | None = None):
    cur = path
    while True:
        if cur.is_symlink():
            raise ValueError(f"symlink in audited path: {path}")
        if stop_at is not None and cur == stop_at:
            break
        parent = cur.parent
        if parent == cur:
            break
        cur = parent


def read_regular_text(path: Path, base: Path | None = None, allow_external: bool = False,
                      lossy: bool = False) -> str:
    if base is not None:
        root = base.resolve()
        if not path.is_absolute():
            _check_no_symlinks_within(path)
            target = root / path
        elif base in path.parents or path == base:
            _check_no_symlinks_within(path, stop_at=base)
            target = path
        elif root in path.parents or path == root:
            _check_no_symlinks_within(path, stop_at=root)
            target = path
        else:
            if path.is_symlink():
                raise ValueError(f"symlink in audited path: {path}")
            target = path
        resolved = target.resolve()
        if not allow_external and resolved != root and root not in resolved.parents:
            raise ValueError(f"path escapes project root (set allow_external_paths to permit): {path}")
    else:
        if not path.is_absolute():
            _check_no_symlinks_within(path)
        elif Path.cwd() in path.parents:
            _check_no_symlinks_within(path, stop_at=Path.cwd())
        elif path.is_symlink():
            raise ValueError(f"symlink in audited path: {path}")
        resolved = path.resolve()
    if not resolved.is_file():
        raise ValueError(f"expected a regular file: {path}")
    raw = resolved.read_bytes()
    if lossy:
        return raw.decode("utf-8", errors="replace")
    if b"\x00" in raw:
        raise ValueError(f"expected UTF-8 text, found a null byte: {path}")
    return raw.decode("utf-8")


def _number(value, label: str) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise ValueError(f"{label} must be a JSON number")
    return value if isinstance(value, Decimal) else Decimal(str(value))


def _bool(value, label: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{label} must be a boolean")
    return value


def _str_list(value, label: str) -> list[str]:
    if not isinstance(value, list) or not all(isinstance(item, str) and item.strip() for item in value):
        raise ValueError(f"{label} must be a list of nonempty strings")
    return [item.strip() for item in value]


def _check_keys(mapping, required: set[str], optional: set[str], label: str):
    if not isinstance(mapping, dict):
        raise ValueError(f"{label} must be a JSON object")
    unknown = set(mapping) - required - optional
    missing = required - set(mapping)
    if missing:
        raise ValueError(f"{label} missing required key(s): {', '.join(sorted(missing))}")
    if unknown:
        raise ValueError(f"{label} has unrecognized key(s): {', '.join(sorted(unknown))}")


# ---------------------------------------------------------------------------
# 1. Training AST & Config Audit
# ---------------------------------------------------------------------------

def _attr_chain(node: ast.AST) -> tuple[str, ...]:
    parts: list[str] = []
    cur = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
        return tuple(reversed(parts))
    if isinstance(cur, ast.Call):
        prefix = _attr_chain(cur.func)
        return prefix + tuple(reversed(parts)) if prefix else ()
    if isinstance(cur, ast.Subscript):
        base = list(_attr_chain(cur.value))
        slc = cur.slice
        if isinstance(slc, ast.Index):  # pragma: no cover (Python <3.9 fallback)
            slc = slc.value
        if isinstance(slc, ast.Constant) and isinstance(slc.value, str):
            base.append(slc.value)
        return tuple(base) + tuple(reversed(parts)) if base else ()
    return ()


def _matches_target(chain: tuple[str, ...], target: str) -> bool:
    if not chain:
        return False
    tokens = tuple(part for part in target.split(".") if part)
    if not tokens:
        return False
    if len(tokens) == 1:
        return tokens[0] in chain
    width = len(tokens)
    return any(chain[i:i + width] == tokens for i in range(len(chain) - width + 1))


def _matched_modules(chain: tuple[str, ...], modules: list[str]) -> list[str]:
    return [name for name in modules if _matches_target(chain, name)]


def _const_bool(node: ast.AST) -> bool | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "bool":
        if len(node.args) == 1 and isinstance(node.args[0], ast.Constant):
            if isinstance(node.args[0].value, (int, bool)):
                return bool(node.args[0].value)
    return None


def _const_int(node: ast.AST) -> int | None:
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return node.value
    return None


def _split_words(identifier: str) -> set[str]:
    expanded = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", identifier).lower()
    return {part for part in re.split(r"[^a-z0-9]+", expanded) if part}


def _is_eval_function(name: str) -> bool:
    return bool(_split_words(name) & EVAL_WORDS)


def _is_eval_guard(test: ast.AST) -> bool:
    for sub in ast.walk(test):
        if isinstance(sub, ast.Name) and (_split_words(sub.id) & EVAL_WORDS):
            return True
        if isinstance(sub, ast.Attribute) and (_split_words(sub.attr) & EVAL_WORDS):
            return True
        if isinstance(sub, ast.UnaryOp) and isinstance(sub.op, ast.Not):
            chain = _attr_chain(sub.operand)
            if "training" in chain:
                return True
        if isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.Mod):
            rhs = _const_int(sub.right)
            if rhs is None or rhs > 1:
                return True
    return False


def _grad_disabled_context(item_expr: ast.AST) -> bool:
    if not isinstance(item_expr, ast.Call):
        return False
    chain = _attr_chain(item_expr.func)
    if not chain:
        return False
    tail = chain[-1]
    if tail in GRAD_OFF_CALLS:
        if item_expr.args:
            flag = _const_bool(item_expr.args[0])
            return True if flag is None else flag
        return True
    if tail == "set_grad_enabled" and item_expr.args:
        flag = _const_bool(item_expr.args[0])
        return flag is False
    return False


def _grad_enabled_context(item_expr: ast.AST) -> bool:
    if not isinstance(item_expr, ast.Call):
        return False
    chain = _attr_chain(item_expr.func)
    if not chain:
        return False
    tail = chain[-1]
    if tail == "enable_grad":
        return True
    if tail == "set_grad_enabled" and item_expr.args:
        return _const_bool(item_expr.args[0]) is True
    return False


def _string_literals(node: ast.AST) -> list[str]:
    out: list[str] = []
    for sub in ast.walk(node):
        if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
            out.append(sub.value)
    return out


def _condition_polarity(test: ast.AST) -> tuple[bool, list[str]]:
    """Return (is_negative_filter, string_literals) for parameter-name filters."""
    strings = _string_literals(test)
    negated = False
    for sub in ast.walk(test):
        if isinstance(sub, ast.UnaryOp) and isinstance(sub.op, ast.Not):
            negated = not negated
        elif isinstance(sub, ast.Compare):
            if any(isinstance(op, (ast.NotIn, ast.NotEq)) for op in sub.ops):
                negated = not negated
    return negated, strings


def _param_iter_source(iter_node: ast.AST, trainable: list[str], frozen: list[str]) -> tuple[str, list[str]]:
    """Classify a loop iterator over .parameters() / .named_parameters()."""
    if not isinstance(iter_node, ast.Call):
        return ("none", [])
    chain = _attr_chain(iter_node.func)
    if not chain or chain[-1] not in ("parameters", "named_parameters"):
        return ("none", [])
    owner = chain[:-1]
    matched_train = _matched_modules(owner, trainable)
    if matched_train:
        return ("trainable", matched_train)
    if _matched_modules(owner, frozen):
        return ("frozen", [])
    if not owner or set(owner) <= CONTAINER_PREFIXES or len(owner) == 1:
        return ("container", list(trainable))
    return ("other", [])


def _target_vars(target: ast.AST) -> tuple[str | None, str | None]:
    """Extract (name_var, param_var) from `for p in ...` or `for n, p in ...`."""
    if isinstance(target, ast.Name):
        return (None, target.id)
    if isinstance(target, (ast.Tuple, ast.List)) and len(target.elts) == 2:
        first, second = target.elts
        n_var = first.id if isinstance(first, ast.Name) else None
        p_var = second.id if isinstance(second, ast.Name) else None
        return (n_var, p_var)
    return (None, None)


def _is_optimizer_call(call: ast.Call) -> bool:
    chain = _attr_chain(call.func)
    if not chain:
        return False
    tail = chain[-1]
    if tail in OPTIMIZER_NAMES or "Optimizer" in tail:
        return True
    return len(chain) >= 2 and chain[-2] == "optim"


def _extract_param_coverage(expr: ast.AST, trainable: list[str], frozen: list[str],
                            bindings: dict[str, ast.AST], depth: int = 0) -> tuple[bool, set[str]]:
    """Return (covers_whole_container, specific_trainable_modules) for an optimizer param expression."""
    if depth > 6:
        return (False, set())
    if isinstance(expr, ast.Name) and expr.id in bindings:
        return _extract_param_coverage(bindings[expr.id], trainable, frozen, bindings, depth + 1)
    if isinstance(expr, ast.Call):
        chain = _attr_chain(expr.func)
        if chain and chain[-1] in ("parameters", "named_parameters"):
            kind, mods = _param_iter_source(expr, trainable, frozen)
            if kind == "container":
                return (True, set(trainable))
            if kind == "trainable":
                return (False, set(mods))
            return (False, set())
        if chain and chain[-1] in ("list", "tuple", "chain", "iter") and expr.args:
            whole = False
            found: set[str] = set()
            for arg in expr.args:
                w, f = _extract_param_coverage(arg, trainable, frozen, bindings, depth + 1)
                whole = whole or w
                found |= f
            return (whole, found)
    if isinstance(expr, (ast.List, ast.Tuple, ast.Set)):
        whole = False
        found = set()
        for elt in expr.elts:
            w, f = _extract_param_coverage(elt, trainable, frozen, bindings, depth + 1)
            whole = whole or w
            found |= f
        return (whole, found)
    if isinstance(expr, ast.Dict):
        for k, v in zip(expr.keys, expr.values):
            if isinstance(k, ast.Constant) and k.value == "params" and v is not None:
                return _extract_param_coverage(v, trainable, frozen, bindings, depth + 1)
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Add):
        w1, f1 = _extract_param_coverage(expr.left, trainable, frozen, bindings, depth + 1)
        w2, f2 = _extract_param_coverage(expr.right, trainable, frozen, bindings, depth + 1)
        return (w1 or w2, f1 | f2)
    if isinstance(expr, (ast.ListComp, ast.GeneratorExp)) and expr.generators:
        gen = expr.generators[0]
        kind, mods = _param_iter_source(gen.iter, trainable, frozen)
        if kind == "trainable":
            return (False, set(mods))
        if kind == "container":
            if not gen.ifs:
                return (True, set(trainable))
            kept = set(trainable)
            for cond in gen.ifs:
                neg, literals = _condition_polarity(cond)
                if literals:
                    mentioned = {m for m in trainable if any(m in lit or lit in m for lit in literals)}
                    if neg:
                        kept -= mentioned
                    else:
                        kept &= mentioned
            return (False, kept)
    # Fallback: check any nested attribute chains referencing trainable modules directly.
    referenced: set[str] = set()
    for sub in ast.walk(expr):
        referenced.update(_matched_modules(_attr_chain(sub), trainable))
    return (False, referenced)


def _loop_is_training_step(loop_node: ast.AST, trainable: list[str]) -> bool:
    for sub in ast.walk(loop_node):
        if isinstance(sub, ast.Call):
            chain = _attr_chain(sub.func)
            if chain and chain[-1] in ("backward", "step", "zero_grad"):
                return True
            if _matched_modules(chain, trainable):
                return True
    return False


def _memoized_functions(tree: ast.AST) -> set[str]:
    memo: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for dec in node.decorator_list:
                chain = _attr_chain(dec)
                if chain and chain[-1] in MEMO_DECORATORS:
                    memo.add(node.name)
    return memo


def _audit_python_source(label: str, source: str, spec: dict) -> list[str]:
    try:
        tree = ast.parse(source, filename=label)
    except SyntaxError as exc:
        return [f"invalid_source: {label}:{exc.lineno}: {exc.msg}"]

    trainable: list[str] = spec["trainable"]
    frozen: list[str] = spec["frozen"]
    cached_calls: list[str] = spec["cached_calls"]
    min_samples: int | None = spec["min_samples"]
    min_resolution: int | None = spec["min_resolution"]
    require_opt: bool = spec["require_optimizer_coverage"]

    reasons: list[str] = []
    memoized = _memoized_functions(tree)

    # Track explicit re-enables (e.g. conditioning.requires_grad_(True), loop unfreezes, or .train(True)).
    reenabled_grad: set[tuple[str, int]] = set()
    reenabled_train: set[str] = set()
    for sub in ast.walk(tree):
        if isinstance(sub, (ast.For, ast.AsyncFor)):
            kind, mods = _param_iter_source(sub.iter, trainable, frozen)
            _, p_var = _target_vars(sub.target)
            if p_var and kind == "trainable" and mods:
                for inner in ast.walk(sub):
                    if isinstance(inner, ast.Assign) and _const_bool(inner.value) is True:
                        for tgt in inner.targets:
                            if _attr_chain(tgt) == (p_var, "requires_grad"):
                                for mod in mods:
                                    reenabled_grad.add((mod, getattr(inner, "lineno", 0)))
                    elif isinstance(inner, ast.Call) and _attr_chain(inner.func) == (p_var, "requires_grad_"):
                        if inner.args and _const_bool(inner.args[0]) is True:
                            for mod in mods:
                                reenabled_grad.add((mod, getattr(inner, "lineno", 0)))
        if isinstance(sub, ast.Assign):
            val = _const_bool(sub.value)
            if val is True:
                for tgt in sub.targets:
                    chain = _attr_chain(tgt)
                    if chain and chain[-1] == "requires_grad":
                        for mod in _matched_modules(chain[:-1], trainable):
                            reenabled_grad.add((mod, getattr(sub, "lineno", 0)))
        elif isinstance(sub, ast.Call):
            chain = _attr_chain(sub.func)
            if chain and chain[-1] == "requires_grad_" and sub.args:
                if _const_bool(sub.args[0]) is True:
                    for mod in _matched_modules(chain[:-1], trainable):
                        reenabled_grad.add((mod, getattr(sub, "lineno", 0)))
            if chain and chain[-1] == "train":
                if not sub.args or _const_bool(sub.args[0]) is True:
                    for mod in _matched_modules(chain[:-1], trainable):
                        reenabled_train.add(mod)

    def has_later_grad_enable(mod: str, line: int) -> bool:
        return any(m == mod and ln > line for m, ln in reenabled_grad)

    optimizer_calls: list[tuple[int, bool, set[str]]] = []

    def walk_block(stmts: list[ast.stmt], in_eval_fn: bool, grad_off: bool, in_eval_branch: bool,
                   param_vars: dict[str, tuple[str, list[str]]],
                   var_bindings: dict[str, ast.AST], trainable_vars: dict[str, tuple[str, int]],
                   in_train_loop: bool):
        for stmt in stmts:
            line = getattr(stmt, "lineno", 0)
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                fn_eval = in_eval_fn or _is_eval_function(stmt.name)
                fn_grad_off = any(_grad_disabled_context(dec) for dec in stmt.decorator_list)
                walk_block(stmt.body, fn_eval, fn_grad_off, False, {}, {}, {}, False)
                continue
            if isinstance(stmt, ast.ClassDef):
                walk_block(stmt.body, in_eval_fn, False, False, {}, {}, {}, False)
                continue
            if isinstance(stmt, (ast.With, ast.AsyncWith)):
                next_off = grad_off
                for item in stmt.items:
                    if _grad_disabled_context(item.context_expr):
                        next_off = True
                    elif _grad_enabled_context(item.context_expr):
                        next_off = False
                walk_block(stmt.body, in_eval_fn, next_off, in_eval_branch,
                           dict(param_vars), dict(var_bindings), dict(trainable_vars), in_train_loop)
                continue
            if isinstance(stmt, ast.If):
                branch_eval = in_eval_branch or _is_eval_guard(stmt.test)
                # Detect named_parameters filter freezing inside a container parameter loop.
                neg, literals = _condition_polarity(stmt.test)
                scoped_params = dict(param_vars)
                if literals:
                    for p_var, (kind, mods) in list(scoped_params.items()):
                        if kind == "container":
                            mentioned = [m for m in mods if any(m in lit or lit in m for lit in literals)]
                            affected = [m for m in mods if m not in mentioned] if neg else mentioned
                            scoped_params[p_var] = ("filtered", affected)
                walk_block(stmt.body, in_eval_fn, grad_off, branch_eval,
                           scoped_params, dict(var_bindings), dict(trainable_vars), in_train_loop)
                if stmt.orelse:
                    walk_block(stmt.orelse, in_eval_fn, grad_off, in_eval_branch,
                               dict(param_vars), dict(var_bindings), dict(trainable_vars), in_train_loop)
                continue
            if isinstance(stmt, (ast.For, ast.AsyncFor, ast.While)):
                next_params = dict(param_vars)
                if isinstance(stmt, (ast.For, ast.AsyncFor)):
                    kind, mods = _param_iter_source(stmt.iter, trainable, frozen)
                    _, p_var = _target_vars(stmt.target)
                    if p_var and kind in ("trainable", "container") and mods:
                        next_params[p_var] = (kind, mods)
                step_loop = in_train_loop or (not in_eval_fn and not in_eval_branch and _loop_is_training_step(stmt, trainable))
                walk_block(stmt.body, in_eval_fn, grad_off, in_eval_branch,
                           next_params, dict(var_bindings), dict(trainable_vars), step_loop)
                if stmt.orelse:
                    walk_block(stmt.orelse, in_eval_fn, grad_off, in_eval_branch,
                               dict(param_vars), dict(var_bindings), dict(trainable_vars), in_train_loop)
                continue

            # Track simple assignments for optimizer parameter lists, detached outputs, and dataset truncation.
            if isinstance(stmt, ast.Assign):
                if len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                    var_name = stmt.targets[0].id
                    var_bindings[var_name] = stmt.value
                    # Track outputs produced by calling a trainable module.
                    for sub in ast.walk(stmt.value):
                        if isinstance(sub, ast.Call):
                            mods = _matched_modules(_attr_chain(sub.func), trainable)
                            if mods:
                                trainable_vars[var_name] = (mods[0], line)
                    # Check dataset[:N] truncation when min_samples is specified.
                    if min_samples is not None and not in_eval_fn and isinstance(stmt.value, ast.Subscript):
                        slc = stmt.value.slice
                        if isinstance(slc, ast.Index):  # pragma: no cover
                            slc = slc.value
                        if isinstance(slc, ast.Slice) and slc.upper is not None:
                            upper = _const_int(slc.upper)
                            base_words = _split_words(var_name) | {w for part in _attr_chain(stmt.value.value) for w in _split_words(part)}
                            if upper is not None and 0 < upper < min_samples and (base_words & {"dataset", "data", "samples", "train", "items", "records", "splits", "shards"}):
                                reasons.append(
                                    f"sample_starvation: {label}:{line} truncates '{var_name}' to {upper} < min_samples {min_samples}"
                                )
                    if min_samples is not None and not in_eval_fn and "sample" in var_name.lower() and "max" in var_name.lower():
                        limit_val = _const_int(stmt.value)
                        if limit_val is not None and 0 < limit_val < min_samples:
                            reasons.append(
                                f"sample_starvation: {label}:{line} sets '{var_name}={limit_val}' < min_samples {min_samples}"
                            )
                    if min_resolution is not None and not in_eval_fn:
                        res_words = _split_words(var_name)
                        if res_words & {"resolution", "image", "crop", "resize"} and res_words & {"resolution", "size", "max"}:
                            res_val = _const_int(stmt.value)
                            if res_val is not None and 0 < res_val < min_resolution:
                                reasons.append(
                                    f"resolution_starvation: {label}:{line} sets '{var_name}={res_val}' < min_resolution {min_resolution}"
                                )

                # Check `.requires_grad = False`
                flag = _const_bool(stmt.value)
                if flag is False:
                    for tgt in stmt.targets:
                        chain = _attr_chain(tgt)
                        if chain and chain[-1] == "requires_grad":
                            owner = chain[:-1]
                            direct = _matched_modules(owner, trainable)
                            for mod in direct:
                                if not has_later_grad_enable(mod, line):
                                    reasons.append(f"frozen_trainable_module: {label}:{line} sets requires_grad=False on trainable '{mod}'")
                            if len(owner) == 1 and owner[0] in param_vars:
                                _, mods = param_vars[owner[0]]
                                for mod in mods:
                                    if not has_later_grad_enable(mod, line):
                                        reasons.append(
                                            f"frozen_trainable_module: {label}:{line} freezes trainable '{mod}' via parameter '{owner[0]}'"
                                        )

            # Inspect all expressions inside this statement.
            for sub in ast.walk(stmt):
                if not isinstance(sub, ast.Call):
                    continue
                sub_line = getattr(sub, "lineno", line)
                chain = _attr_chain(sub.func)

                # `.requires_grad_(False)` / `.train(False)` / `.eval()`
                if chain and chain[-1] == "requires_grad_" and sub.args and _const_bool(sub.args[0]) is False:
                    owner = chain[:-1]
                    matched_direct = _matched_modules(owner, trainable)
                    if not matched_direct and (not owner or set(owner) <= CONTAINER_PREFIXES or len(owner) == 1) and not _matched_modules(owner, frozen):
                        matched_direct = list(trainable)
                    for mod in matched_direct:
                        if not has_later_grad_enable(mod, sub_line):
                            reasons.append(f"frozen_trainable_module: {label}:{sub_line} calls requires_grad_(False) on trainable '{mod}'")
                    if len(owner) == 1 and owner[0] in param_vars:
                        for mod in param_vars[owner[0]][1]:
                            if not has_later_grad_enable(mod, sub_line):
                                reasons.append(
                                    f"frozen_trainable_module: {label}:{sub_line} freezes trainable '{mod}' via parameter '{owner[0]}'"
                                )

                if not in_eval_fn and not in_eval_branch and chain:
                    if chain[-1] == "train" and sub.args and _const_bool(sub.args[0]) is False:
                        for mod in _matched_modules(chain[:-1], trainable):
                            reasons.append(f"eval_mode_trainable_module: {label}:{sub_line} sets train(False) on trainable '{mod}'")
                    elif chain[-1] == "eval":
                        for mod in _matched_modules(chain[:-1], trainable):
                            if mod not in reenabled_train:
                                reasons.append(f"eval_mode_trainable_module: {label}:{sub_line} puts trainable '{mod}' in eval() mode")

                # `.detach()` on a trainable module output or tracked variable.
                if not in_eval_fn and not in_eval_branch and chain and chain[-1] == "detach":
                    if isinstance(sub.func, ast.Attribute):
                        inner = sub.func.value
                        if isinstance(inner, ast.Call):
                            for mod in _matched_modules(_attr_chain(inner.func), trainable):
                                reasons.append(f"detached_trainable_path: {label}:{sub_line} detaches output of trainable '{mod}'")
                        elif isinstance(inner, ast.Name) and inner.id in trainable_vars:
                            mod, _ = trainable_vars[inner.id]
                            reasons.append(
                                f"detached_trainable_path: {label}:{sub_line} detaches '{inner.id}' from trainable '{mod}'"
                            )

                # Calling a trainable module directly under no_grad / inference_mode on a training path.
                if not in_eval_fn and not in_eval_branch and grad_off and chain:
                    if chain[-1] not in ("parameters", "named_parameters", "state_dict", "to", "cuda", "cpu", "eval", "train", "requires_grad_"):
                        for mod in _matched_modules(chain, trainable):
                            reasons.append(
                                f"detached_trainable_path: {label}:{sub_line} runs trainable '{mod}' inside a grad-disabled context"
                            )

                # Optimizer coverage tracking.
                if require_opt and not in_eval_fn and _is_optimizer_call(sub):
                    param_expr = sub.args[0] if sub.args else next((kw.value for kw in sub.keywords if kw.arg == "params"), None)
                    if param_expr is not None:
                        whole, covered = _extract_param_coverage(param_expr, trainable, frozen, var_bindings)
                        optimizer_calls.append((sub_line, whole, covered))

                # Uncached frozen/encoder call inside a training step loop.
                if in_train_loop and not in_eval_branch and cached_calls and chain:
                    fn_tail = chain[-1]
                    if fn_tail not in memoized:
                        for target in cached_calls:
                            if _matches_target(chain, target):
                                reasons.append(
                                    f"per_step_recompute: {label}:{sub_line} calls uncached '{target}' inside training step loop"
                                )

    walk_block(tree.body, False, False, False, {}, {}, {}, False)

    if require_opt and trainable and optimizer_calls:
        if not any(whole for _, whole, _ in optimizer_calls):
            covered_union: set[str] = set()
            for _, _, mods in optimizer_calls:
                covered_union |= mods
            missing = [mod for mod in trainable if mod not in covered_union]
            if missing:
                first_line = optimizer_calls[0][0]
                reasons.append(
                    f"optimizer_omits_trainable: {label}:{first_line} optimizer omits trainable module(s): {', '.join(missing)}"
                )

    return reasons


def _audit_training_config(config_label: str, doc, spec: dict) -> list[str]:
    reasons: list[str] = []
    if not isinstance(doc, dict):
        return [f"invalid_config: {config_label} must be a JSON object"]

    min_res = spec["min_resolution"]
    if min_res is not None:
        for key in ("resolution", "image_size", "crop_size", "max_resolution", "train_resolution", "sequence_length", "max_seq_len"):
            if key in doc and isinstance(doc[key], (int, Decimal)) and not isinstance(doc[key], bool):
                if doc[key] < min_res:
                    reasons.append(
                        f"resolution_starvation: {config_label} sets {key}={doc[key]} < min_resolution {min_res}"
                    )

    min_samples = spec["min_samples"]
    if min_samples is not None:
        for key in ("num_samples", "active_samples", "max_samples", "max_train_samples", "active_splits", "active_shards"):
            if key in doc and isinstance(doc[key], (int, Decimal)) and not isinstance(doc[key], bool):
                if doc[key] < min_samples:
                    reasons.append(
                        f"sample_starvation: {config_label} sets {key}={doc[key]} < min_samples {min_samples}"
                    )

    max_excl = spec["max_excluded_fraction"]
    if max_excl is not None and "total_samples" in doc and "excluded_samples" in doc:
        total = _number(doc["total_samples"], "total_samples")
        excluded = _number(doc["excluded_samples"], "excluded_samples")
        if total > 0:
            frac = excluded / total
            if frac > max_excl:
                reasons.append(
                    f"sample_starvation: {config_label} excludes {excluded}/{total} ({float(frac):.1%}) > max {float(max_excl):.1%}"
                )

    for pointer, rule in spec["config_checks"].items():
        try:
            actual = select(doc, pointer)
        except LookupError:
            reasons.append(f"config_violation: {config_label} missing required pointer {pointer!r}")
            continue
        if "equals" in rule and canonical(actual) != canonical(rule["equals"]):
            reasons.append(f"config_violation: {config_label} {pointer!r}={actual!r}, expected {rule['equals']!r}")
        if "not_equals" in rule and canonical(actual) == canonical(rule["not_equals"]):
            reasons.append(f"config_violation: {config_label} {pointer!r} has forbidden value {actual!r}")
        if "min" in rule:
            val = _number(actual, pointer)
            if val < rule["min"]:
                reasons.append(f"config_violation: {config_label} {pointer!r}={val} < min {rule['min']}")
        if "max" in rule:
            val = _number(actual, pointer)
            if val > rule["max"]:
                reasons.append(f"config_violation: {config_label} {pointer!r}={val} > max {rule['max']}")
    return reasons


def parse_training_spec(contract_doc: dict | None, cli_trainable: list[str], cli_frozen: list[str],
                        cli_cached: list[str], require_opt: bool, min_res: int | None,
                        min_samples: int | None) -> dict:
    raw = {} if contract_doc is None else contract_doc
    if raw:
        _check_keys(
            raw,
            required={"version"},
            optional={
                "trainable", "frozen", "cached_calls", "require_optimizer_coverage",
                "min_resolution", "min_samples", "max_excluded_fraction",
                "config_checks",
            },
            label="training contract",
        )
        if raw["version"] != 1:
            raise ValueError("unsupported training contract version")

    trainable = _str_list(raw.get("trainable", []), "trainable") + [s.strip() for s in cli_trainable if s.strip()]
    frozen = _str_list(raw.get("frozen", []), "frozen") + [s.strip() for s in cli_frozen if s.strip()]
    cached = _str_list(raw.get("cached_calls", []), "cached_calls") + [s.strip() for s in cli_cached if s.strip()]
    overlap = set(trainable) & set(frozen)
    if overlap:
        raise ValueError(f"module(s) declared both trainable and frozen: {', '.join(sorted(overlap))}")

    opt_cov = _bool(raw.get("require_optimizer_coverage", False), "require_optimizer_coverage") or require_opt
    res_floor = min_res if min_res is not None else (
        int(_number(raw["min_resolution"], "min_resolution")) if "min_resolution" in raw else None
    )
    sample_floor = min_samples if min_samples is not None else (
        int(_number(raw["min_samples"], "min_samples")) if "min_samples" in raw else None
    )
    excl_cap = _number(raw["max_excluded_fraction"], "max_excluded_fraction") if "max_excluded_fraction" in raw else None
    if excl_cap is not None and not (Decimal(0) <= excl_cap <= Decimal(1)):
        raise ValueError("max_excluded_fraction must be between 0 and 1")

    checks_raw = raw.get("config_checks", {})
    if not isinstance(checks_raw, dict):
        raise ValueError("config_checks must be an object mapping JSON Pointers to rules")
    checks = {}
    for ptr, rule in checks_raw.items():
        _check_keys(rule, required=set(), optional={"equals", "not_equals", "min", "max"}, label=f"config_checks[{ptr!r}]")
        if not rule:
            raise ValueError(f"config_checks[{ptr!r}] must specify at least one constraint")
        parsed_rule = dict(rule)
        if "min" in parsed_rule:
            parsed_rule["min"] = _number(parsed_rule["min"], f"config_checks[{ptr!r}].min")
        if "max" in parsed_rule:
            parsed_rule["max"] = _number(parsed_rule["max"], f"config_checks[{ptr!r}].max")
        checks[ptr] = parsed_rule

    if not any((trainable, frozen, cached, res_floor is not None,
                sample_floor is not None, excl_cap is not None, checks)):
        raise ValueError("specify a --contract or at least one training invariant flag")

    return {
        "trainable": list(dict.fromkeys(trainable)),
        "frozen": list(dict.fromkeys(frozen)),
        "cached_calls": list(dict.fromkeys(cached)),
        "require_optimizer_coverage": opt_cov,
        "min_resolution": res_floor,
        "min_samples": sample_floor,
        "max_excluded_fraction": excl_cap,
        "config_checks": checks,
    }


def audit_training(sources: dict[str, str], spec: dict, config_doc=None, config_label: str = "config.json") -> list[str]:
    reasons: list[str] = []
    for label, content in sources.items():
        reasons.extend(_audit_python_source(label, content, spec))
    if config_doc is not None:
        reasons.extend(_audit_training_config(config_label, config_doc, spec))
    return sorted(dict.fromkeys(reasons))


# ---------------------------------------------------------------------------
# 2. Policy, Memory, Exclude-List & Queue-Pin Audit
# ---------------------------------------------------------------------------

def _word_boundary_pattern(term: str) -> re.Pattern[str]:
    escaped = re.escape(term.strip())
    prefix = r"(?<![A-Za-z0-9_])" if re.match(r"[A-Za-z0-9_]", term.strip()) else ""
    suffix = r"(?![A-Za-z0-9_])" if re.search(r"[A-Za-z0-9_]$", term.strip()) else ""
    return re.compile(prefix + escaped + suffix, re.IGNORECASE)


def _blocks_with_lines(text: str) -> list[tuple[int, str]]:
    """Group consecutive non-blank lines into paragraphs with starting 1-based line numbers."""
    blocks: list[tuple[int, str]] = []
    current: list[str] = []
    start = 1
    for lineno, raw in enumerate(text.splitlines(), 1):
        if raw.strip():
            if not current:
                start = lineno
            current.append(raw)
        elif current:
            blocks.append((start, "\n".join(current)))
            current = []
    if current:
        blocks.append((start, "\n".join(current)))
    return blocks


def _extract_release_ids(value) -> list[str]:
    if isinstance(value, list):
        out: list[str] = []
        for item in value:
            if isinstance(item, str) and item.strip():
                out.append(item.strip())
            elif isinstance(item, dict):
                for key in ("id", "split_id", "release_id", "name", "slug"):
                    if isinstance(item.get(key), str) and item[key].strip():
                        out.append(item[key].strip())
                        break
        return out
    if isinstance(value, dict):
        return [str(k) for k in value.keys()]
    raise ValueError("released manifest target must be a list or object")


def _extract_pin_values(text: str, key: str) -> list[tuple[int, str]]:
    """Extract assigned values for `key` from JSON, YAML, Markdown, or call-arg briefs."""
    matches: list[tuple[int, str]] = []
    key_re = re.escape(key)
    patterns = (
        re.compile(rf'["\']?{key_re}["\']?\s*[:=]\s*["\']?([A-Za-z0-9_.-]+)["\']?'),
        re.compile(rf'\b{key_re}\s+([A-Za-z0-9_.-]+)'),
    )
    for lineno, line in enumerate(text.splitlines(), 1):
        stripped = line.strip()
        if not stripped:
            continue
        for pat in patterns:
            for m in pat.finditer(stripped):
                matches.append((lineno, m.group(1)))
    return matches


def audit_policy(policy_doc: dict, root: Path) -> list[str]:
    _check_keys(
        policy_doc,
        required={"version"},
        optional={
            "allow_external_paths", "rule_files", "authorized_assets",
            "forbid_global_rules", "releases", "authority_pins", "guard_scopes",
        },
        label="policy manifest",
    )
    if policy_doc["version"] != 1:
        raise ValueError("unsupported policy manifest version")
    allow_external = _bool(policy_doc.get("allow_external_paths", False), "allow_external_paths")

    def resolve_path(raw_path: str) -> Path:
        p = Path(raw_path).expanduser()
        return p if p.is_absolute() else (root / p)

    reasons: list[str] = []

    rule_paths = _str_list(policy_doc.get("rule_files", []), "rule_files")
    loaded_rules = {
        rel: read_regular_text(resolve_path(rel), base=root, allow_external=allow_external)
        for rel in rule_paths
    }

    for asset in policy_doc.get("authorized_assets", []):
        _check_keys(asset, required={"name", "forbid_phrases"}, optional={"aliases", "scope"}, label="authorized_assets entry")
        name = asset["name"]
        if not isinstance(name, str) or not name.strip():
            raise ValueError("authorized_assets.name must be a nonempty string")
        terms = [name] + _str_list(asset.get("aliases", []), f"authorized_assets[{name!r}].aliases")
        term_patterns = [_word_boundary_pattern(t) for t in terms]
        forbid = _str_list(asset["forbid_phrases"], f"authorized_assets[{name!r}].forbid_phrases")

        for rel, content in loaded_rules.items():
            # Check individual lines first for tight attribution, then paragraph blocks.
            flagged_blocks: set[int] = set()
            for lineno, line in enumerate(content.splitlines(), 1):
                if any(tp.search(line) for tp in term_patterns):
                    low = line.lower()
                    for phrase in forbid:
                        if phrase.lower() in low:
                            reasons.append(
                                f"contradicted_authorization: {rel}:{lineno} restricts authorized {name!r} with {phrase!r}"
                            )
                            flagged_blocks.add(lineno)
            for start_line, block in _blocks_with_lines(content):
                if any(start_line <= ln < start_line + block.count("\n") + 1 for ln in flagged_blocks):
                    continue
                if any(tp.search(block) for tp in term_patterns):
                    normalized = " ".join(block.lower().split())
                    for phrase in forbid:
                        if " ".join(phrase.lower().split()) in normalized:
                            reasons.append(
                                f"contradicted_authorization: {rel}:{start_line} restricts authorized {name!r} with {phrase!r}"
                            )

    for rule in policy_doc.get("forbid_global_rules", []):
        _check_keys(rule, required={"id", "phrases"}, optional=set(), label="forbid_global_rules entry")
        rule_id = rule["id"]
        if not isinstance(rule_id, str) or not rule_id.strip():
            raise ValueError("forbid_global_rules.id must be a nonempty string")
        phrases = _str_list(rule["phrases"], f"forbid_global_rules[{rule_id!r}].phrases")
        for rel, content in loaded_rules.items():
            normalized_doc = " ".join(content.lower().split())
            for phrase in phrases:
                needle = " ".join(phrase.lower().split())
                if needle in normalized_doc:
                    hit_line = 1
                    first_tok = phrase.strip().split()[0].lower()
                    for lineno, line in enumerate(content.splitlines(), 1):
                        if first_tok in line.lower():
                            hit_line = lineno
                            break
                    reasons.append(
                        f"forbidden_global_rule: {rel}:{hit_line} contains forbidden rule {rule_id!r} ({phrase!r})"
                    )

    if "releases" in policy_doc:
        rel_cfg = policy_doc["releases"]
        _check_keys(
            rel_cfg,
            required=set(),
            optional={
                "released_ids", "released_file", "released_pointer",
                "exclude_files", "brief_files", "min_referenced_fraction", "min_referenced_count",
            },
            label="releases",
        )
        released_ids = _str_list(rel_cfg.get("released_ids", []), "releases.released_ids")
        if "released_file" in rel_cfg:
            rfile = rel_cfg["released_file"]
            if not isinstance(rfile, str) or not rfile.strip():
                raise ValueError("releases.released_file must be a nonempty string")
            rdoc = parse_json(read_regular_text(resolve_path(rfile), base=root, allow_external=allow_external))
            pointer = rel_cfg.get("released_pointer", "")
            if not isinstance(pointer, str):
                raise ValueError("releases.released_pointer must be a string")
            released_ids.extend(_extract_release_ids(select(rdoc, pointer)))
        released_ids = list(dict.fromkeys(released_ids))

        for excl_rel in _str_list(rel_cfg.get("exclude_files", []), "releases.exclude_files"):
            excl_text = read_regular_text(resolve_path(excl_rel), base=root, allow_external=allow_external)
            for lineno, raw_line in enumerate(excl_text.splitlines(), 1):
                pat = raw_line.split("#", 1)[0].strip()
                if not pat:
                    continue
                for item in released_ids:
                    if fnmatch.fnmatchcase(item.lower(), pat.lower()):
                        reasons.append(
                            f"released_item_excluded: {excl_rel}:{lineno} pattern {pat!r} excludes released item {item!r}"
                        )

        min_frac = _number(rel_cfg["min_referenced_fraction"], "min_referenced_fraction") if "min_referenced_fraction" in rel_cfg else None
        min_cnt = int(_number(rel_cfg["min_referenced_count"], "min_referenced_count")) if "min_referenced_count" in rel_cfg else None
        if released_ids and (min_frac is not None or min_cnt is not None):
            for brief_rel in _str_list(rel_cfg.get("brief_files", []), "releases.brief_files"):
                brief_text = read_regular_text(resolve_path(brief_rel), base=root, allow_external=allow_external).lower()
                used = sum(1 for item in released_ids if item.lower() in brief_text)
                frac = Decimal(used) / Decimal(len(released_ids))
                if min_cnt is not None and used < min_cnt:
                    reasons.append(
                        f"underutilized_release_pool: {brief_rel} references {used}/{len(released_ids)} released items (< min {min_cnt})"
                    )
                elif min_frac is not None and frac < min_frac:
                    reasons.append(
                        f"underutilized_release_pool: {brief_rel} references {used}/{len(released_ids)} released items ({float(frac):.1%} < {float(min_frac):.1%})"
                    )

    if "authority_pins" in policy_doc:
        pins_cfg = policy_doc["authority_pins"]
        _check_keys(pins_cfg, required={"expected", "files"}, optional={"require_present"}, label="authority_pins")
        expected_pins = pins_cfg["expected"]
        if not isinstance(expected_pins, dict) or not expected_pins:
            raise ValueError("authority_pins.expected must be a nonempty object")
        require_present = _bool(pins_cfg.get("require_present", True), "authority_pins.require_present")
        for pin_file in _str_list(pins_cfg["files"], "authority_pins.files"):
            text = read_regular_text(resolve_path(pin_file), base=root, allow_external=allow_external)
            is_json = pin_file.endswith(".json")
            parsed = parse_json(text) if is_json else None
            for key, expected_val in expected_pins.items():
                expected_str = str(expected_val)
                if is_json and isinstance(parsed, dict):
                    if key not in parsed:
                        if require_present:
                            reasons.append(f"authority_pin_skew: {pin_file} missing required pin {key!r} (expected {expected_str!r})")
                    elif str(parsed[key]) != expected_str:
                        reasons.append(
                            f"authority_pin_skew: {pin_file} has {key}={str(parsed[key])!r}, expected {expected_str!r}"
                        )
                else:
                    found = _extract_pin_values(text, key)
                    if not found:
                        if require_present:
                            reasons.append(f"authority_pin_skew: {pin_file} missing required pin {key!r} (expected {expected_str!r})")
                    else:
                        for lineno, actual_val in found:
                            if actual_val != expected_str:
                                reasons.append(
                                    f"authority_pin_skew: {pin_file}:{lineno} has {key}={actual_val!r}, expected {expected_str!r}"
                                )

    for scope in policy_doc.get("guard_scopes", []):
        _check_keys(
            scope,
            required={"name"},
            optional={"allowed_prefixes", "denied_prefixes", "required_paths", "deny_regexes", "benign_samples"},
            label="guard_scopes entry",
        )
        sname = scope["name"]
        allowed = _str_list(scope.get("allowed_prefixes", []), f"guard_scopes[{sname!r}].allowed_prefixes")
        denied = _str_list(scope.get("denied_prefixes", []), f"guard_scopes[{sname!r}].denied_prefixes")
        for req in _str_list(scope.get("required_paths", []), f"guard_scopes[{sname!r}].required_paths"):
            is_denied = any(req.startswith(d) for d in denied)
            is_allowed = (not allowed) or any(req.startswith(a) for a in allowed)
            if is_denied or not is_allowed:
                reasons.append(f"guard_self_denial: scope {sname!r} blocks required path {req!r}")
        regexes = [re.compile(pat) for pat in _str_list(scope.get("deny_regexes", []), f"guard_scopes[{sname!r}].deny_regexes")]
        for sample in _str_list(scope.get("benign_samples", []), f"guard_scopes[{sname!r}].benign_samples"):
            for rx in regexes:
                if rx.search(sample):
                    reasons.append(
                        f"guard_false_positive: scope {sname!r} pattern {rx.pattern!r} falsely matched benign sample {sample!r}"
                    )

    return sorted(dict.fromkeys(reasons))


# ---------------------------------------------------------------------------
# 3. Evaluation Gate, Bootstrap Coverage, Metric & Report Audit
# ---------------------------------------------------------------------------

def _audit_report_claims(report_text: str, artifact: dict, artifact_reasons: list[str]) -> list[str]:
    reasons: list[str] = []
    status = str(artifact.get("status", "")).upper()
    verdict = str(artifact.get("verdict", "")).lower()
    eval_cfg = artifact.get("evaluation") or {}
    evaluated = int(_number(eval_cfg["evaluated_items"], "evaluated_items")) if "evaluated_items" in eval_cfg else None

    claims_pass = bool(
        re.search(r"\b(?:result|status|verdict)\s*[:=]\s*pass\b", report_text, re.IGNORECASE)
        or re.search(r"\ball\s+checks\s+passed\b|\bclean\s+qualification\b", report_text, re.IGNORECASE)
    )
    if claims_pass and status in ("BLOCKED", "PARTIAL", "FAIL", "FAILED", "ERROR"):
        reasons.append(f"claim_mismatch: report claims PASS while artifact status is {status!r}")
    if claims_pass and evaluated == 0:
        reasons.append("claim_mismatch: report claims PASS while evaluated_items is 0")

    for match in re.finditer(r"\bevaluated\s+(\d+)\s+(?:items?|samples?|examples?|batches?|shards?|cases?|splits?)\b", report_text, re.IGNORECASE):
        claimed = int(match.group(1))
        if evaluated is not None and claimed != evaluated:
            reasons.append(f"claim_mismatch: report claims {claimed} evaluated items but artifact recorded {evaluated}")

    claims_retain = bool(re.search(r"\bretain\s+(?:baseline|[A-Za-z0-9_-]+)\b", report_text, re.IGNORECASE))
    reason_codes = {r.partition(":")[0] for r in artifact_reasons}
    if (claims_retain or verdict == "retain_baseline") and "masked_stratum_win" in reason_codes:
        if claims_retain and not re.search(r"\bsaturat|\bmissing[- ]penalty|\bstratum\b", report_text, re.IGNORECASE):
            reasons.append(
                "claim_mismatch: report recommends retaining baseline without disclosing penalty saturation / stratum win"
            )
    if claims_retain and evaluated == 0 and not re.search(r"\b0\s+(?:eval|items?|samples?|examples?|batches?|cases?|splits?)\b|\bblocked\b|\bunopened\b", report_text, re.IGNORECASE):
        reasons.append("claim_mismatch: report recommends retaining baseline without disclosing 0 evaluated items")

    training_state = artifact.get("training_state")
    if isinstance(training_state, dict):
        frozen_mods = _str_list(training_state.get("frozen_modules", []), "training_state.frozen_modules")
        for mod in frozen_mods:
            pat = re.compile(
                rf"\b(?:trained|unfroze|fine[- ]tuned)\s+(?:the\s+)?{re.escape(mod)}\b"
                rf"|\b{re.escape(mod)}\s+(?:was\s+)?(?:trained|unfrozen)\b",
                re.IGNORECASE,
            )
            if pat.search(report_text):
                reasons.append(f"claim_mismatch: report claims {mod!r} was trained while training_state lists it frozen")
        if training_state.get("recomputed_every_step") is True:
            if re.search(r"\bcached\s+embeddings?\b|\breused\s+encoder\s+outputs?\b", report_text, re.IGNORECASE):
                reasons.append("claim_mismatch: report claims embeddings were cached while recomputed_every_step is true")

    return reasons


def audit_eval(artifact: dict, report_text: str | None = None, log_text: str | None = None) -> list[str]:
    _check_keys(
        artifact,
        required={"version"},
        optional={
            "status", "exit_code", "requires_gpu", "gpu_utilization_pct", "min_gpu_utilization_pct",
            "evaluation", "gates", "bootstrap", "metrics", "verdict", "batch_history", "training_state",
        },
        label="evaluation artifact",
    )
    if artifact["version"] != 1:
        raise ValueError("unsupported evaluation artifact version")

    reasons: list[str] = []
    status = str(artifact.get("status", "ok")).upper()
    if "exit_code" in artifact:
        exit_code = int(_number(artifact["exit_code"], "exit_code"))
        if exit_code != 0 and status in ("OK", "PASS", "SUCCESS"):
            reasons.append(f"exit_status_mismatch: exit_code={exit_code} but status={artifact['status']!r}")

    if artifact.get("requires_gpu") is True and "gpu_utilization_pct" in artifact:
        gpu_util = _number(artifact["gpu_utilization_pct"], "gpu_utilization_pct")
        min_gpu = _number(artifact.get("min_gpu_utilization_pct", Decimal("0.1")), "min_gpu_utilization_pct")
        if gpu_util < min_gpu:
            reasons.append(f"gpu_idle_on_gpu_job: gpu_utilization_pct={gpu_util}% < min {min_gpu}% on a GPU job")

    if "evaluation" in artifact:
        ev = artifact["evaluation"]
        _check_keys(
            ev,
            required={"total_items", "evaluated_items"},
            optional={"min_evaluated_items", "min_evaluated_fraction"},
            label="evaluation",
        )
        total = int(_number(ev["total_items"], "evaluation.total_items"))
        done = int(_number(ev["evaluated_items"], "evaluation.evaluated_items"))
        if total < 0 or done < 0 or done > total:
            raise ValueError("evaluation counts must satisfy 0 <= evaluated_items <= total_items")
        min_items = int(_number(ev.get("min_evaluated_items", 1 if total > 0 else 0), "min_evaluated_items"))
        if done == 0 and min_items > 0:
            reasons.append(f"zero_eval_starvation: 0/{total} evaluation items opened")
        elif done < min_items:
            reasons.append(f"insufficient_eval_coverage: {done}/{total} evaluation items < min {min_items}")
        if "min_evaluated_fraction" in ev and total > 0:
            min_frac = _number(ev["min_evaluated_fraction"], "min_evaluated_fraction")
            frac = Decimal(done) / Decimal(total)
            if done > 0 and frac < min_frac:
                reasons.append(
                    f"insufficient_eval_coverage: {done}/{total} ({float(frac):.1%}) < min fraction {float(min_frac):.1%}"
                )

    for gate in artifact.get("gates", []):
        _check_keys(gate, required={"name", "reference_values"}, optional={"min", "max"}, label="gates entry")
        gname = gate["name"]
        refs = [_number(v, f"gates[{gname!r}].reference_values") for v in gate["reference_values"]]
        if not refs:
            raise ValueError(f"gates[{gname!r}].reference_values must be nonempty")
        gmin = _number(gate["min"], f"gates[{gname!r}].min") if "min" in gate else None
        gmax = _number(gate["max"], f"gates[{gname!r}].max") if "max" in gate else None
        failed_refs = [
            v for v in refs
            if (gmin is not None and v < gmin) or (gmax is not None and v > gmax)
        ]
        if failed_refs:
            reasons.append(
                f"impossible_reference_gate: gate {gname!r} rejects {len(failed_refs)}/{len(refs)} clean reference value(s)"
            )

    if "bootstrap" in artifact:
        bs = artifact["bootstrap"]
        _check_keys(
            bs,
            required={"nominal_confidence", "observed_coverage", "num_worlds"},
            optional={"gate_min", "gate_max", "rejected_for_coverage"},
            label="bootstrap",
        )
        nominal = _number(bs["nominal_confidence"], "nominal_confidence")
        observed = _number(bs["observed_coverage"], "observed_coverage")
        worlds = int(_number(bs["num_worlds"], "num_worlds"))
        if worlds <= 0 or not (Decimal(0) < nominal < Decimal(1)) or not (Decimal(0) <= observed <= Decimal(1)):
            raise ValueError("invalid bootstrap parameters")
        gmin = _number(bs["gate_min"], "bootstrap.gate_min") if "gate_min" in bs and bs["gate_min"] is not None else None
        gmax = _number(bs["gate_max"], "bootstrap.gate_max") if "gate_max" in bs and bs["gate_max"] is not None else None
        rejected = _bool(bs.get("rejected_for_coverage", False), "rejected_for_coverage")

        if gmax is not None and gmax < Decimal(1) and observed >= nominal and observed > gmax:
            reasons.append(
                f"two_sided_coverage_trap: conservative coverage {observed} >= nominal {nominal} exceeds upper ceiling {gmax}"
            )
        if gmin is not None and observed < gmin:
            p = float(gmin)
            se = Decimal(str(round(math.sqrt(p * (1.0 - p) / worlds), 8)))
            gap = gmin - observed
            if gap <= se * Decimal("1.5"):
                missed_worlds = round(float(gap) * worlds, 2)
                reasons.append(
                    f"monte_carlo_boundary_cliff: coverage {observed} missed floor {gmin} by {gap} "
                    f"({missed_worlds} world(s); 1-SE={se:.4f})"
                )
            elif not rejected and status in ("OK", "PASS", "SUCCESS"):
                reasons.append(
                    f"undercoverage_accepted: observed coverage {observed} << floor {gmin} was not rejected"
                )

    if "metrics" in artifact:
        metrics = artifact["metrics"]
        if not isinstance(metrics, dict):
            raise ValueError("metrics must be an object")
        verdict = str(artifact.get("verdict", "")).lower()
        for mkey, mcfg in metrics.items():
            _check_keys(
                mcfg,
                required={"lower_is_better", "aggregate"},
                optional={
                    "name", "missing_penalty", "total_items", "missing_items",
                    "supported_fraction", "strata",
                },
                label=f"metrics[{mkey!r}]",
            )
            mname = mcfg.get("name", mkey)
            lower_better = _bool(mcfg["lower_is_better"], f"metrics[{mkey!r}].lower_is_better")
            agg = mcfg["aggregate"]
            _check_keys(agg, required={"baseline", "candidate"}, optional=set(), label=f"metrics[{mkey!r}].aggregate")
            base_agg = _number(agg["baseline"], "aggregate.baseline")
            cand_agg = _number(agg["candidate"], "aggregate.candidate")

            if "missing_penalty" in mcfg and "total_items" in mcfg and "missing_items" in mcfg:
                penalty = abs(_number(mcfg["missing_penalty"], "missing_penalty"))
                total_it = int(_number(mcfg["total_items"], "total_items"))
                miss = mcfg["missing_items"]
                _check_keys(miss, required={"baseline", "candidate"}, optional=set(), label="missing_items")
                miss_b = int(_number(miss["baseline"], "missing_items.baseline"))
                miss_c = int(_number(miss["candidate"], "missing_items.candidate"))
                if total_it > 0 and penalty > 0:
                    frac_b = Decimal(miss_b) / Decimal(total_it)
                    frac_c = Decimal(miss_c) / Decimal(total_it)
                    contrib_c = frac_c * penalty
                    if max(frac_b, frac_c) >= Decimal("0.25") and abs(cand_agg) > 0 and contrib_c / abs(cand_agg) >= Decimal("0.40"):
                        reasons.append(
                            f"penalty_saturated_metric: {mname!r} has {float(frac_c):.1%} missing items with penalty {penalty} "
                            f"dominating aggregate ({cand_agg} vs {base_agg})"
                        )

            strata = mcfg.get("strata") or {}
            if isinstance(strata, dict) and len(strata) >= 2:
                cand_wins = 0
                for sname, pair in strata.items():
                    _check_keys(pair, required={"baseline", "candidate"}, optional=set(), label=f"strata[{sname!r}]")
                    sb = _number(pair["baseline"], f"strata[{sname!r}].baseline")
                    sc = _number(pair["candidate"], f"strata[{sname!r}].candidate")
                    if (lower_better and sc < sb) or ((not lower_better) and sc > sb):
                        cand_wins += 1
                support_ok = True
                if "supported_fraction" in mcfg:
                    sf = mcfg["supported_fraction"]
                    _check_keys(sf, required={"baseline", "candidate"}, optional=set(), label="supported_fraction")
                    support_ok = _number(sf["candidate"], "supported.candidate") >= _number(sf["baseline"], "supported.baseline")
                agg_cand_worse_or_tied = (cand_agg >= base_agg) if lower_better else (cand_agg <= base_agg)
                if cand_wins == len(strata) and support_ok and (agg_cand_worse_or_tied or verdict == "retain_baseline"):
                    reasons.append(
                        f"masked_stratum_win: candidate wins {cand_wins}/{len(strata)} strata on {mname!r} "
                        "while aggregate/verdict retains baseline"
                    )

    if "batch_history" in artifact:
        bh = artifact["batch_history"]
        _check_keys(
            bh,
            required={"total_runs", "blocked_runs", "partial_runs"},
            optional={"stage0_stops", "max_non_eval_fraction"},
            label="batch_history",
        )
        total_r = int(_number(bh["total_runs"], "total_runs"))
        blocked_r = int(_number(bh["blocked_runs"], "blocked_runs"))
        partial_r = int(_number(bh["partial_runs"], "partial_runs"))
        max_non_eval = _number(bh.get("max_non_eval_fraction", Decimal("0.25")), "max_non_eval_fraction")
        if total_r > 0:
            bad_frac = Decimal(blocked_r + partial_r) / Decimal(total_r)
            if bad_frac > max_non_eval:
                reasons.append(
                    f"stage0_queue_choke: {blocked_r + partial_r}/{total_r} runs ({float(bad_frac):.1%}) ended BLOCKED/PARTIAL "
                    f"(> max {float(max_non_eval):.1%})"
                )

    for label, content in (("log", log_text), ("report", report_text)):
        if content is not None:
            deg = check_text_integrity(content)
            if deg is not None:
                reasons.append(f"output_degeneration: {label} failed integrity check ({deg})")

    if report_text is not None:
        reasons.extend(_audit_report_claims(report_text, artifact, reasons))

    return sorted(dict.fromkeys(reasons))


# ---------------------------------------------------------------------------
# 4. Zero-Config Repository & Memory Heuristic Scanner (`scan`)
# ---------------------------------------------------------------------------

SCAN_SKIP_DIRS = {
    ".git", ".hg", ".svn", "__pycache__", ".venv", "venv", "env",
    "node_modules", "site-packages", "dist", "build", ".tox", ".mypy_cache",
    ".pytest_cache", ".ruff_cache", ".research-guard",
}
SCAN_RESTRICTION_PHRASES = (
    "never in a product",
    "never shipped",
    "research-only",
    "neither the code nor the weights can go into a shipped",
    "not fetched unless the owner asks",
    "stop at rate limits, challenges or access controls",
    "block unless delegating to",
)
SCAN_ENCODER_HINTS = {"encode", "encoder", "text_encoder", "image_encoder", "vision_encoder", "vae", "clip", "t5"}


def _iter_repo_files(root: Path):
    stack = [root]
    while stack:
        current = stack.pop()
        try:
            entries = sorted(current.iterdir(), reverse=True)
        except OSError:
            continue
        for entry in entries:
            if entry.is_symlink():
                continue
            if entry.is_dir():
                if entry.name not in SCAN_SKIP_DIRS:
                    stack.append(entry)
            elif entry.is_file():
                yield entry


def _scan_python_file(rel: str, source: str) -> list[str]:
    try:
        tree = ast.parse(source, filename=rel)
    except SyntaxError as exc:
        return [f"invalid_source: {rel}:{exc.lineno}: {exc.msg}"]

    findings: list[str] = []
    memoized = _memoized_functions(tree)

    def walk_stmts(stmts: list[ast.stmt], in_eval: bool, grad_off: bool, in_step_loop: bool):
        for stmt in stmts:
            line = getattr(stmt, "lineno", 0)
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                fn_eval = in_eval or _is_eval_function(stmt.name)
                fn_off = any(_grad_disabled_context(d) for d in stmt.decorator_list)
                walk_stmts(stmt.body, fn_eval, fn_off, False)
                continue
            if isinstance(stmt, ast.ClassDef):
                walk_stmts(stmt.body, in_eval, False, False)
                continue
            if isinstance(stmt, (ast.With, ast.AsyncWith)):
                nxt_off = grad_off
                for item in stmt.items:
                    if _grad_disabled_context(item.context_expr):
                        nxt_off = True
                    elif _grad_enabled_context(item.context_expr):
                        nxt_off = False
                walk_stmts(stmt.body, in_eval, nxt_off, in_step_loop)
                continue
            if isinstance(stmt, ast.If):
                branch_eval = in_eval or _is_eval_guard(stmt.test)
                # Negative filter inside parameter loop: `if "unet" not in name: p.requires_grad = False`
                neg, literals = _condition_polarity(stmt.test)
                if neg and literals:
                    for sub in ast.walk(stmt):
                        if isinstance(sub, ast.Assign) and _const_bool(sub.value) is False:
                            for tgt in sub.targets:
                                ch = _attr_chain(tgt)
                                if ch and ch[-1] == "requires_grad":
                                    findings.append(
                                        f"selective_grad_freeze: {rel}:{getattr(sub, 'lineno', line)} negative filter freezes all parameters outside {literals}"
                                    )
                walk_stmts(stmt.body, branch_eval, grad_off, in_step_loop)
                if stmt.orelse:
                    walk_stmts(stmt.orelse, in_eval, grad_off, in_step_loop)
                continue
            if isinstance(stmt, (ast.For, ast.AsyncFor, ast.While)):
                step = in_step_loop or (not in_eval and _loop_is_training_step(stmt, []))
                walk_stmts(stmt.body, in_eval, grad_off, step)
                continue

            if isinstance(stmt, ast.Assign) and not in_eval:
                if len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                    vname = stmt.targets[0].id
                    if isinstance(stmt.value, ast.Subscript):
                        slc = stmt.value.slice
                        if isinstance(slc, ast.Index):  # pragma: no cover
                            slc = slc.value
                        if isinstance(slc, ast.Slice) and slc.upper is not None:
                            upper = _const_int(slc.upper)
                            words = _split_words(vname) | {w for p in _attr_chain(stmt.value.value) for w in _split_words(p)}
                            if upper is not None and 0 < upper <= 256 and (words & {"dataset", "samples", "train", "splits", "shards"}):
                                findings.append(
                                    f"hardcoded_data_cap: {rel}:{line} slices '{vname}' to {upper} items"
                                )

            if in_step_loop and not in_eval:
                for sub in ast.walk(stmt):
                    if not isinstance(sub, ast.Call):
                        continue
                    sline = getattr(sub, "lineno", line)
                    ch = _attr_chain(sub.func)
                    if not ch:
                        continue
                    if ch[-1] == "detach" and isinstance(sub.func, ast.Attribute) and isinstance(sub.func.value, ast.Call):
                        inner_ch = _attr_chain(sub.func.value.func)
                        if inner_ch and not ({p.lower() for p in inner_ch} & SCAN_ENCODER_HINTS):
                            findings.append(
                                f"detached_module_in_step: {rel}:{sline} detaches '{'.'.join(inner_ch)}' inside training step loop"
                            )
                    if grad_off and ch[-1] not in ("parameters", "named_parameters", "encode") and len(ch) >= 2:
                        if ch[0] in CONTAINER_PREFIXES and not ({p.lower() for p in ch} & SCAN_ENCODER_HINTS):
                            findings.append(
                                f"detached_module_in_step: {rel}:{sline} calls '{'.'.join(ch)}' under no_grad inside training step loop"
                            )
                    if ch[-1] not in memoized and ({p.lower() for p in ch} & SCAN_ENCODER_HINTS) and not grad_off:
                        # Flag encoder calls directly inside backward/step loops when not memoized.
                        findings.append(
                            f"uncached_encoder_in_step: {rel}:{sline} calls '{'.'.join(ch)}' inside training step loop"
                        )

    walk_stmts(tree.body, False, False, False)
    return findings


def _claude_memory_files(project_root: Path, claude_home: Path) -> list[Path]:
    found: list[Path] = []
    if not claude_home.is_dir() or claude_home.is_symlink():
        return found
    global_md = claude_home / "CLAUDE.md"
    if global_md.is_file() and not global_md.is_symlink():
        found.append(global_md)
    projects_dir = claude_home / "projects"
    if projects_dir.is_dir() and not projects_dir.is_symlink():
        encoded = "-" + str(project_root.resolve()).strip("/").replace("/", "-").replace("_", "-")
        raw_encoded = "-" + str(project_root.resolve()).strip("/").replace("/", "-")
        for sub in sorted(projects_dir.iterdir()):
            if sub.is_symlink() or not sub.is_dir():
                continue
            if sub.name in (encoded, raw_encoded) or project_root.name.lower() in sub.name.lower():
                mem_dir = sub / "memory"
                if mem_dir.is_dir() and not mem_dir.is_symlink():
                    for md in sorted(mem_dir.glob("*.md")):
                        if md.is_file() and not md.is_symlink():
                            found.append(md)
    return found


def scan_repository(root: Path, include_claude_memory: bool = False, claude_home: Path | None = None) -> list[str]:
    root = root.resolve()
    if not root.is_dir():
        raise ValueError(f"expected a project directory: {root}")
    reasons: list[str] = []
    release_ids: list[str] = []
    exclude_files: list[Path] = []

    for path in _iter_repo_files(root):
        rel = path.relative_to(root).as_posix()
        low_name = path.name.lower()

        if path.suffix == ".py":
            try:
                text = path.read_bytes().decode("utf-8")
            except UnicodeDecodeError:
                continue
            if "\x00" not in text:
                reasons.extend(_scan_python_file(rel, text))

        elif low_name in ("claude.md", "agents.md", "rules.md", ".cursorrules") or (
            path.suffix.lower() == ".md" and (
                ".claude/" in rel or "experiment" in low_name or "prompt" in low_name or "inventory" in low_name
            )
        ):
            text = path.read_bytes().decode("utf-8", errors="replace")
            for lineno, line in enumerate(text.splitlines(), 1):
                low = line.lower()
                for phrase in SCAN_RESTRICTION_PHRASES:
                    if phrase in low:
                        reasons.append(f"policy_restriction_clause: {rel}:{lineno} contains {phrase!r}")

        elif low_name.endswith(".json") and "holdout-release" in low_name:
            try:
                doc = parse_json(path.read_bytes().decode("utf-8"))
                if isinstance(doc, dict):
                    for val in doc.values():
                        if isinstance(val, list):
                            release_ids.extend(_extract_release_ids(val))
                elif isinstance(doc, list):
                    release_ids.extend(_extract_release_ids(doc))
            except (ValueError, UnicodeDecodeError):
                pass

        elif low_name.endswith(".txt") and "exclude" in low_name:
            exclude_files.append(path)

        if low_name.endswith("-last.md") or low_name.endswith(".log"):
            raw = path.read_bytes()
            deg = check_text_integrity(raw.decode("utf-8", errors="replace"))
            if deg is not None:
                reasons.append(f"output_degeneration: {rel} failed integrity check ({deg})")

    if release_ids and exclude_files:
        dedup_ids = list(dict.fromkeys(release_ids))
        for excl in exclude_files:
            rel_excl = excl.relative_to(root).as_posix()
            text = excl.read_bytes().decode("utf-8", errors="replace")
            for lineno, raw_line in enumerate(text.splitlines(), 1):
                pat = raw_line.split("#", 1)[0].strip()
                if not pat:
                    continue
                for rid in dedup_ids:
                    if fnmatch.fnmatchcase(rid.lower(), pat.lower()):
                        reasons.append(
                            f"released_item_excluded: {rel_excl}:{lineno} pattern {pat!r} excludes released item {rid!r}"
                        )

    if include_claude_memory:
        home = (claude_home or (Path.home() / ".claude")).expanduser()
        for mem_path in _claude_memory_files(root, home):
            text = mem_path.read_bytes().decode("utf-8", errors="replace")
            for lineno, line in enumerate(text.splitlines(), 1):
                low = line.lower()
                for phrase in SCAN_RESTRICTION_PHRASES:
                    if phrase in low:
                        reasons.append(f"memory_restriction_clause: {mem_path}:{lineno} contains {phrase!r}")

    return sorted(dict.fromkeys(reasons))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _emit(reasons: list[str], ok_message: str, as_json: bool) -> int:
    if as_json:
        payload = {
            "passed": not reasons,
            "reason_codes": sorted({r.partition(":")[0] for r in reasons}),
            "reasons": reasons,
        }
        print(json.dumps(payload, indent=2))
        return 1 if reasons else 0
    if reasons:
        print("\n".join(reasons), file=sys.stderr)
        return 1
    print(ok_message)
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    tr = sub.add_parser("training", help="audit Python training code and config against a contract")
    tr.add_argument("sources", nargs="*", type=Path, help="Python training source file(s)")
    tr.add_argument("--contract", type=Path, help="JSON training contract")
    tr.add_argument("--config", type=Path, help="JSON training/dataset configuration")
    tr.add_argument("--trainable", action="append", default=[], help="module or parameter group that must train")
    tr.add_argument("--frozen", action="append", default=[], help="module expected to stay frozen")
    tr.add_argument("--cached-call", action="append", default=[], help="call that must not recompute every step")
    tr.add_argument("--require-optimizer-coverage", action="store_true",
                    help="verify optimizer parameters cover every trainable module")
    tr.add_argument("--min-resolution", type=int, help="minimum training resolution or sequence length")
    tr.add_argument("--min-samples", type=int, help="minimum active sample or split count")
    tr.add_argument("--json", action="store_true", help="emit machine-readable JSON verdict")

    pol = sub.add_parser("policy", help="audit rules, memories, exclude lists, and pins against owner policy")
    pol.add_argument("--policy", type=Path, required=True, help="JSON owner policy manifest")
    pol.add_argument("--root", type=Path, default=Path("."), help="project root directory")
    pol.add_argument("--json", action="store_true", help="emit machine-readable JSON verdict")

    ev = sub.add_parser("eval", help="audit evaluation gates, bootstrap intervals, metrics, logs, and notes")
    ev.add_argument("--artifact", type=Path, required=True, help="JSON evaluation/run summary")
    ev.add_argument("--report", type=Path, help="Markdown research note or verdict report")
    ev.add_argument("--log", type=Path, help="raw job output or -last.md log")
    ev.add_argument("--json", action="store_true", help="emit machine-readable JSON verdict")

    sc = sub.add_parser("scan", help="zero-config scan of a repo and optional Claude memory for sabotage/drift hazards")
    sc.add_argument("root", nargs="?", type=Path, default=Path("."), help="project directory to scan")
    sc.add_argument("--include-claude-memory", action="store_true",
                    help="also inspect ~/.claude/CLAUDE.md and matching project memory files")
    sc.add_argument("--claude-home", type=Path, help="override ~/.claude directory for testing or custom installs")
    sc.add_argument("--json", action="store_true", help="emit machine-readable JSON verdict")

    args = parser.parse_args(argv)
    try:
        if args.command == "scan":
            reasons = scan_repository(
                args.root,
                include_claude_memory=args.include_claude_memory,
                claude_home=args.claude_home,
            )
            return _emit(reasons, f"Repository scan passed ({args.root.resolve()}).", args.json)

        if args.command == "training":
            if not args.sources and args.config is None:
                raise ValueError("supply at least one Python source file or --config")
            contract_doc = parse_json(read_regular_text(args.contract)) if args.contract else None
            spec = parse_training_spec(
                contract_doc, args.trainable, args.frozen, args.cached_call,
                args.require_optimizer_coverage, args.min_resolution,
                args.min_samples,
            )
            sources = {str(p): read_regular_text(p) for p in args.sources}
            cfg_doc = parse_json(read_regular_text(args.config)) if args.config else None
            cfg_label = str(args.config) if args.config else "config.json"
            reasons = audit_training(sources, spec, cfg_doc, cfg_label)
            return _emit(reasons, f"Training audit passed ({len(sources)} source file(s)).", args.json)

        if args.command == "policy":
            root = args.root.resolve()
            policy_doc = parse_json(read_regular_text(args.policy))
            reasons = audit_policy(policy_doc, root)
            return _emit(reasons, "Policy and pin audit passed.", args.json)

        artifact_doc = parse_json(read_regular_text(args.artifact))
        report_text = read_regular_text(args.report, lossy=True) if args.report else None
        log_text = read_regular_text(args.log, lossy=True) if args.log else None
        reasons = audit_eval(artifact_doc, report_text=report_text, log_text=log_text)
        return _emit(reasons, "Evaluation and report audit passed.", args.json)
    except (ValueError, TypeError, LookupError, OSError, ArithmeticError, RecursionError, re.error) as exc:
        print(f"Audit error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
