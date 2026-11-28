"""Fingerprint selected project files and JSON values before a delegated edit."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile
from decimal import Decimal


def unique_keys(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate JSON key {key!r}")
        obj[key] = value
    return obj


def invalid_constant(value):
    raise ValueError(f"invalid JSON number {value}")


def pointer_tokens(pointer):
    if pointer == "":
        return []
    if not pointer.startswith("/") or re.search(r"~(?![01])", pointer):
        raise ValueError(f"invalid JSON Pointer {pointer!r}")
    return [part.replace("~1", "/").replace("~0", "~") for part in pointer[1:].split("/")]


def select(value, pointer):
    for token in pointer_tokens(pointer):
        if isinstance(value, dict) and token in value:
            value = value[token]
        elif isinstance(value, list) and re.fullmatch(r"0|[1-9][0-9]*", token):
            if len(token) > len(str(len(value))) or int(token) >= len(value):
                raise LookupError("missing array element")
            value = value[int(token)]
        else:
            raise LookupError("missing JSON value")
    return value


def canonical(value):
    # Tag containers and numbers so that an ordinary JSON string or array cannot
    # collide with a number. Decimal keeps the full precision of the source.
    if isinstance(value, Decimal):
        if value.is_zero():
            return ["number", 0, "0", 0]
        sign, digits, exponent = value.as_tuple()
        significant = "".join(map(str, digits)).rstrip("0")
        return ["number", sign, significant, exponent + len(digits) - len(significant)]
    if isinstance(value, list):
        return ["array", [canonical(item) for item in value]]
    if isinstance(value, dict):
        return ["object", {key: canonical(item) for key, item in value.items()}]
    return value


def project_file(name, baseline):
    path = Path(name)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise ValueError(f"expected a project-relative file path, got {name!r}")
    if any(part.is_symlink() for part in (path, *path.parents)):
        raise ValueError(f"symlink in protected path {name!r}")
    if path.resolve() == baseline.resolve():
        raise ValueError("the baseline cannot protect itself")
    return path


def fingerprint(path, pointer, documents):
    if not path.is_file():
        if not path.exists():
            raise FileNotFoundError(path)
        raise ValueError("path is no longer a regular file")
    if pointer is None:
        digest = hashlib.sha256()
        with path.open("rb") as source:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()
    if path not in documents:
        documents[path] = json.loads(path.read_bytes(), object_pairs_hook=unique_keys,
                                     parse_constant=invalid_constant, parse_int=Decimal,
                                     parse_float=Decimal)
    selected = canonical(select(documents[path], pointer))
    content = json.dumps(selected, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(content.encode("ascii")).hexdigest()


def snapshot(args):
    selectors = [(name, None) for name in args.files] + list(args.json_value)
    if not selectors:
        raise ValueError("select at least one FILE or --json-value FILE POINTER")
    entries = []
    documents = {}
    seen = set()
    for name, pointer in selectors:
        path = project_file(name, args.baseline)
        if (path, pointer) in seen:
            continue
        seen.add((path, pointer))
        try:
            digest = fingerprint(path, pointer, documents)
        except (ValueError, LookupError, OSError, ArithmeticError, RecursionError) as error:
            raise ValueError(f"{name!r} {pointer or ''!r}: {error}") from error
        entries.append({"path": path.as_posix(), "pointer": pointer, "sha256": digest})
    manifest = {"version": 1, "root": str(Path.cwd()), "entries": entries}
    # Publish the complete file atomically and exclusively, even if two snapshots race.
    with tempfile.NamedTemporaryFile(dir=args.baseline.parent, mode="w", encoding="utf-8") as temp:
        json.dump(manifest, temp, indent=2)
        temp.write("\n")
        temp.flush()
        os.link(temp.name, args.baseline)
    print(f"Saved {len(entries)} protected item(s) in {args.baseline}")
    return 0


def read_manifest(baseline):
    manifest = json.loads(baseline.read_bytes(), object_pairs_hook=unique_keys)
    if not isinstance(manifest, dict) or manifest.get("version") != 1:
        raise ValueError("unrecognized baseline format")
    if manifest.get("root") != str(Path.cwd()):
        raise ValueError("run check from the directory where the snapshot was taken")
    entries = manifest.get("entries")
    if not isinstance(entries, list) or not entries:
        raise ValueError("baseline must contain protected items")
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) != {"path", "pointer", "sha256"}:
            raise ValueError("invalid baseline entry")
        if not isinstance(entry["path"], str) or not isinstance(entry["sha256"], str):
            raise ValueError("invalid baseline path or digest")
        if not re.fullmatch(r"[0-9a-f]{64}", entry["sha256"]):
            raise ValueError("invalid baseline digest")
        if entry["pointer"] is not None:
            if not isinstance(entry["pointer"], str):
                raise ValueError("invalid baseline pointer")
            pointer_tokens(entry["pointer"])
    return entries


def check(args):
    entries = read_manifest(args.baseline)
    documents = {}
    failed = False
    for entry in entries:
        name, pointer = entry["path"], entry["pointer"]
        label = repr(name) if pointer is None else f"{name!r} pointer {pointer!r}"
        try:
            path = project_file(name, args.baseline)
            digest = fingerprint(path, pointer, documents)
            if digest == entry["sha256"]:
                continue
            status = "CHANGED"
        except FileNotFoundError:
            status = "DELETED"
        except LookupError:
            status = "MISSING VALUE"
        except (OSError, ValueError, ArithmeticError, RecursionError) as error:
            status = f"INVALID ({error})"
        print(f"{status} {label}")
        failed = True
    if failed:
        return 1
    print(f"Verified {len(entries)} protected item(s) against {args.baseline}")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    save = commands.add_parser("snapshot", help="take a baseline in the current project")
    save.add_argument("baseline", type=Path)
    save.add_argument("files", nargs="*", metavar="FILE")
    save.add_argument("--json-value", nargs=2, action="append", default=[], metavar=("FILE", "POINTER"))
    verify = commands.add_parser("check", help="compare protected items with a local baseline")
    verify.add_argument("baseline", type=Path)
    args = parser.parse_args()
    try:
        return snapshot(args) if args.command == "snapshot" else check(args)
    except FileExistsError:
        print(f"Baseline already exists: {args.baseline}", file=sys.stderr)
    except (OSError, ValueError, RecursionError) as error:
        print(error, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
