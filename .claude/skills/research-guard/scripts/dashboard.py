"""Verify a representation-only split or merge of a Grafana dashboard."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile
from decimal import Decimal

from preserve import canonical, invalid_constant, unique_keys


def encode(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":"))


def digest(value):
    return hashlib.sha256(encode(value).encode("ascii")).hexdigest()


def parse(text):
    return json.loads(text, object_pairs_hook=unique_keys, parse_constant=invalid_constant,
                      parse_int=Decimal, parse_float=Decimal)


def check_type(name):
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
        raise ValueError("panel type must be a nonempty filename-safe identifier")
    return name


def tagged_id(value):
    if isinstance(value, str) and value:
        return ["string", value]
    if isinstance(value, Decimal):
        token = canonical(value)
        if token[-1] >= 0:
            return token
    raise ValueError("panel ID must be an integer or a nonempty string")


def label(tag):
    if tag[0] == "string":
        return json.dumps(tag[1])
    _, sign, digits, exponent = tag
    return ("-" if sign else "") + digits + (f"e{exponent}" if exponent else "")


def panel_records(panels):
    if not isinstance(panels, list):
        raise ValueError("expected a panels array")
    rows = []
    for index, panel in enumerate(panels):
        if not isinstance(panel, dict) or "id" not in panel or "type" not in panel:
            raise ValueError(f"panel {index} needs id and type")
        rows.append({"id": tagged_id(panel["id"]), "type": check_type(panel["type"]),
                     "sha256": digest(canonical(panel))})
    return rows


def by_id(records):
    result = {}
    for record in records:
        key = tuple(record["id"])
        if key in result:
            raise ValueError(f"duplicate panel ID {label(key)}")
        result[key] = record
    return result


def metadata_hashes(dashboard):
    return {k: digest(canonical(v)) for k, v in dashboard.items() if k != "panels"}


def make_baseline(source_text, group_types=()):
    """Snapshot one accepted merged dashboard; group_types adds required empty groups."""
    doc = parse(source_text)
    if not isinstance(doc, dict) or "panels" not in doc:
        raise ValueError("expected a top-level Grafana dashboard with a panels array")
    panels = panel_records(doc["panels"])
    by_id(panels)
    if isinstance(group_types, str):
        raise ValueError("group_types must be a collection of type names")
    groups = {check_type(group) for group in group_types} | {row["type"] for row in panels}
    manifest = {"version": 1, "groups": sorted(groups), "metadata": metadata_hashes(doc), "panels": panels}
    return {**manifest, "manifest_sha256": digest(manifest)}


def validate_baseline(baseline):
    if not isinstance(baseline, dict) or set(baseline) != {"version", "groups", "metadata", "panels", "manifest_sha256"}:
        raise ValueError("unrecognized dashboard baseline")
    if type(baseline["version"]) is not int or baseline["version"] != 1:
        raise ValueError("unsupported dashboard baseline version")
    unsigned = {k: v for k, v in baseline.items() if k != "manifest_sha256"}
    if digest(unsigned) != baseline["manifest_sha256"]:
        raise ValueError("baseline checksum mismatch")
    groups = baseline["groups"]
    if not isinstance(groups, list) or groups != sorted({check_type(k) for k in groups}):
        raise ValueError("invalid baseline group types")
    metadata = baseline["metadata"]
    if not isinstance(metadata, dict) or "panels" in metadata:
        raise ValueError("invalid baseline metadata")
    hashes = list(metadata.values())
    if not isinstance(baseline["panels"], list):
        raise ValueError("invalid baseline panels")
    for row in baseline["panels"]:
        if not isinstance(row, dict) or set(row) != {"id", "type", "sha256"} or row["type"] not in groups:
            raise ValueError("invalid baseline panel")
        token = row["id"]
        string_id = isinstance(token, list) and len(token) == 2 and token[0] == "string" and isinstance(token[1], str) and token[1]
        numeric_id = (isinstance(token, list) and len(token) == 4 and token[0] == "number"
                      and type(token[1]) is int and token[1] in (0, 1) and isinstance(token[2], str)
                      and re.fullmatch(r"0|[1-9](?:[0-9]*[1-9])?", token[2])
                      and type(token[3]) is int and token[3] >= 0)
        if not (string_id or numeric_id):
            raise ValueError("invalid baseline panel identifier")
        hashes.append(row["sha256"])
    if any(not isinstance(h, str) or not re.fullmatch(r"[a-f0-9]{64}", h) for h in hashes):
        raise ValueError("invalid baseline fingerprint")
    by_id(baseline["panels"])


def compare_metadata(baseline, doc):
    actual = metadata_hashes(doc)
    expected = baseline["metadata"]
    return [f"metadata_changed: {json.dumps(key)}" for key in sorted(expected.keys() | actual.keys())
            if expected.get(key) != actual.get(key)]


def compare_panels(baseline, records, ordered):
    expected = by_id(baseline["panels"])
    actual = by_id(records)
    reasons = []
    for key in expected:
        if key not in actual:
            reasons.append(f"panel_ids_changed: missing {label(key)}")
        elif actual[key]["sha256"] != expected[key]["sha256"]:
            reasons.append(f"panel_content_changed: {label(key)}")
    for key in actual.keys() - expected.keys():
        reasons.append(f"panel_ids_changed: added {label(key)}")
    if ordered and actual.keys() == expected.keys() and list(actual) != list(expected):
        reasons.append("panel_order_changed")
    return sorted(reasons)


def expected_files(baseline):
    return {"base.json"} | {k + "_panels.json" for k in baseline["groups"]}


def file_errors(baseline, names):
    expected = expected_files(baseline)
    return ([f"files_changed: missing {json.dumps(n)}" for n in sorted(expected - names)]
            + [f"files_changed: unexpected {json.dumps(n)}" for n in sorted(names - expected)])


def inspect_split(baseline, files):
    """Check the split; retain parsed bodies for recovery from the same input bytes."""
    validate_baseline(baseline)
    if not isinstance(files, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in files.items()):
        return ["invalid_candidate: expected a filename-to-JSON-text map"], None, {}
    reasons = file_errors(baseline, set(files))
    if reasons:
        return reasons, None, {}
    try:
        doc = parse(files["base.json"])
        if not isinstance(doc, dict) or doc.get("panels", []) != []:
            raise ValueError("base.json must be a metadata object with panels absent or empty")
        if "panel_order" not in baseline["metadata"] and "panel_order" in doc:
            order = doc.pop("panel_order")
            if not isinstance(order, list) or [tagged_id(x) for x in order] != [p["id"] for p in baseline["panels"]]:
                reasons.append("panel_order_changed: base.json panel_order")
        reasons.extend(compare_metadata(baseline, doc))
        records = []
        bodies = {}
        for group in baseline["groups"]:
            filename = group + "_panels.json"
            content = parse(files[filename])
            if isinstance(content, dict) and set(content) == {"panels"}:
                content = content["panels"]
            group_records = panel_records(content)
            if any(panel["type"] != group for panel in group_records):
                reasons.append(f"panel_group_changed: {filename}")
            records.extend(group_records)
            for record, panel in zip(group_records, content):
                bodies[tuple(record["id"])] = panel
        reasons.extend(compare_panels(baseline, records, ordered=False))
    except (TypeError, ValueError, ArithmeticError, RecursionError) as exc:
        return [f"invalid_candidate: {exc}"], None, {}
    return reasons, doc, bodies


def check_split(baseline, files):
    """Check a complete candidate split filename-to-JSON-text map. [] means pass."""
    reasons, _, _ = inspect_split(baseline, files)
    return reasons


def check_merged(baseline, source_text):
    """Check a fully reassembled dashboard in its original order. [] means pass."""
    validate_baseline(baseline)
    try:
        doc = parse(source_text)
        if not isinstance(doc, dict) or "panels" not in doc:
            raise ValueError("expected a merged dashboard with a panels array")
        panels = panel_records(doc["panels"])
        return compare_metadata(baseline, doc) + compare_panels(baseline, panels, ordered=True)
    except (TypeError, ValueError, ArithmeticError, RecursionError) as exc:
        return [f"invalid_candidate: {exc}"]


def render_json(value, level=0):
    """Indent a parsed JSON tree while emitting Decimal values as JSON numbers."""
    if isinstance(value, Decimal):
        return str(value)
    if not isinstance(value, (list, dict)):
        # JSON can contain escaped isolated UTF-16 surrogates. Escape those
        # code points while keeping ordinary Unicode text legible in the file.
        return json.dumps(value, ensure_ascii=False).encode("utf-8", "backslashreplace").decode("utf-8")
    if isinstance(value, list):
        opening, closing = "[", "]"
        parts = [render_json(child, level + 1) for child in value]
    else:
        opening, closing = "{", "}"
        parts = [render_json(key) + ": " + render_json(child, level + 1) for key, child in value.items()]
    if not parts:
        return opening + closing
    indent = "  " * level
    child_indent = indent + "  "
    return opening + "\n" + child_indent + (",\n" + child_indent).join(parts) + "\n" + indent + closing


def recover_merged(baseline, files):
    """Build a verified merged JSON document exclusively from the accepted split."""
    reasons, base, bodies = inspect_split(baseline, files)
    if reasons:
        raise ValueError("\n".join(reasons))
    base["panels"] = [bodies[tuple(row["id"])] for row in baseline["panels"]]
    output = render_json(base) + "\n"
    reasons = check_merged(baseline, output)
    if reasons:
        raise ValueError("recovered document failed its merge check: " + "\n".join(reasons))
    return output


def save_new(path, text, mode):
    # Install the completely written file atomically without replacing a prior result.
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as tmp:
        name = Path(tmp.name)
        try:
            tmp.write(text)
            tmp.flush()
            os.fsync(tmp.fileno())
        except BaseException:
            name.unlink()
            raise
    try:
        os.chmod(name, mode)
        os.link(name, path)
    finally:
        name.unlink()


def save_baseline(path, baseline):
    save_new(path, json.dumps(baseline, indent=2) + "\n", 0o400)


def read_file(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"expected a regular file: {path}")
    return path.read_text(encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    snapshot = sub.add_parser("snapshot")
    split = sub.add_parser("check-split")
    merged = sub.add_parser("check-merged")
    recover = sub.add_parser("recover", help="rebuild a merged dashboard from verified split files")
    for p in (snapshot, split, merged, recover):
        p.add_argument("baseline", type=Path)
    snapshot.add_argument("dashboard", type=Path)
    snapshot.add_argument("--group-type", action="append", default=[], help="also require this type's file, even when empty")
    for p in (split, recover):
        p.add_argument("directory", type=Path, help="directory containing exactly the proposed split outputs")
    recover.add_argument("output", type=Path, help="new output file outside the split directory")
    merged.add_argument("dashboard", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "snapshot":
            baseline = make_baseline(read_file(args.dashboard), args.group_type)
            save_baseline(args.baseline, baseline)
            print(f"Saved {len(baseline['panels'])} ordered panel fingerprints in {args.baseline}")
            return 0
        baseline = json.loads(read_file(args.baseline), object_pairs_hook=unique_keys, parse_constant=invalid_constant)
        validate_baseline(baseline)
    except (ValueError, TypeError, OSError, ArithmeticError, RecursionError) as exc:
        print(f"Baseline error: {exc}", file=sys.stderr)
        return 2
    try:
        if args.command == "check-merged":
            reasons = check_merged(baseline, read_file(args.dashboard))
        else:
            if args.directory.is_symlink() or not args.directory.is_dir():
                raise ValueError("expected a dedicated split directory")
            names = {p.name for p in args.directory.iterdir()}
            reasons = file_errors(baseline, names)
            if not reasons:
                files = {name: read_file(args.directory / name) for name in names}
                if args.command == "recover":
                    if args.directory.resolve() in args.output.resolve().parents:
                        raise ValueError("write the recovered dashboard outside the split directory")
                    output = recover_merged(baseline, files)
                    save_new(args.output, output, 0o600)
                    print(f"Saved verified dashboard to {args.output}")
                    return 0
                reasons = check_split(baseline, files)
    except (ValueError, OSError, RecursionError) as exc:
        reasons = [f"invalid_candidate: {exc}"]
    if reasons:
        print("\n".join(reasons), file=sys.stderr)
        return 1
    print("Dashboard preservation check passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
