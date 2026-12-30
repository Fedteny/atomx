"""Read-only routing and work-plan checks for atomx contributors.

All outputs are JSON. Plans describe a single integration round. No commands
embedded in a plan are executed and no repository state is changed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from graphlib import TopologicalSorter
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
MAP = ROOT / "docs/collaboration/areas.json"
GENERATED = {"PROJECT_INDEX.json", "PROJECT_INDEX.md"}
GATES = {"code", "physics", "performance"}


def _unique(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate JSON key: {key}")
        obj[key] = value
    return obj


def load(path):
    return json.loads(path.read_bytes(), object_pairs_hook=_unique)


def _text(obj, key):
    value = obj.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"expected nonempty {key}")
    return value


def _names(obj, key):
    values = obj.get(key)
    if (
        not isinstance(values, list)
        or not all(isinstance(s, str) and s.strip() for s in values)
        or len(set(values)) != len(values)
    ):
        raise ValueError(f"expected unique strings in {key}")
    return values


def _file(path):
    p = PurePosixPath(path)
    if (
        not p.parts
        or p.is_absolute()
        or ".." in p.parts
        or ".git" in p.parts
        or re.match(r"^[A-Za-z]:", path)
        or str(p) != path
        or any(s in path for s in ("\\", "*", "?", "[", "\0"))
    ):
        raise ValueError(f"expected exact repository file: {path!r}")


def _matches(rule, path):
    if rule.endswith(("*", "/")):
        return path.startswith(rule.removesuffix("*"))
    return path == rule


def area_for(areas, path):
    _file(path)
    matches = [
        key
        for key, info in areas.items()
        if any(_matches(rule, path) for rule in info["paths"])
    ]
    if len(matches) > 1:
        raise ValueError(f"ambiguous area for {path}: {matches}")
    return matches[0] if matches else None


def audit(areas, tracked):
    """Check the maintained area map against Git paths, ignoring scratch files."""
    if not isinstance(areas, dict) or "integration" not in areas:
        raise ValueError("missing integration area")
    assignments = {}
    for key, item in areas.items():
        if not isinstance(item, dict):
            raise ValueError(f"{key}: expected area definition")
        _text(item, "owns")
        if set(_names(item, "consult")) - (areas.keys() - {key}):
            raise ValueError(f"{key}: unknown or self review area")
        tests = _names(item, "tests")
        rules = _names(item, "paths")
        if not tests or not all(
            t.startswith("tests/test_")
            and t in tracked
            and any(_matches(r, t) for r in rules)
            for t in tests
        ):
            raise ValueError(f"{key}: missing test")
        for rule in rules:
            _file(rule.removesuffix("*").removesuffix("/"))
            if rule.endswith(("*", "/")):
                prefix = rule.removesuffix("*")
                paths = [p for p in tracked if p.startswith(prefix)]
            else:
                paths = [rule] if rule in tracked else []
            if not paths:
                raise ValueError(f"{key}: stale path {rule}")
            for path in paths:
                previous = assignments.setdefault(path, key)
                if previous != key:
                    raise ValueError(f"ambiguous area for {path}: {previous}, {key}")
    for path in tracked:
        if path.startswith("src/atomx/") and path not in assignments:
            raise ValueError(f"unassigned source: {path}")


def route(areas, paths):
    groups = {}
    for path in paths:
        key = area_for(areas, path)
        group = groups.setdefault(key or "by-topic", {"files": []})
        if key:
            group.update({k: areas[key][k] for k in ("owns", "consult", "tests")})
        group["files"].append(path)
    return groups


def _gates(unit):
    gates = unit.get("gates")
    if not isinstance(gates, dict) or gates.keys() != GATES:
        raise ValueError(
            f"{unit['id']}: report code, physics and performance separately"
        )
    flagged = []
    for name, result in gates.items():
        if not isinstance(result, dict) or result.get("status") not in (
            "pass",
            "fail",
            "unmeasured",
            "na",
        ):
            raise ValueError(f"{unit['id']}: invalid {name} status")
        _text(result, "evidence")
        if result["status"] in ("fail", "unmeasured"):
            flagged.append(f"{unit['id']}/{name}: {result['status']}")
    return flagged


def check(plan, areas, root=ROOT):
    """Check exclusive writes, producer order and handoff completeness."""
    if (
        not isinstance(plan, dict)
        or type(plan.get("version")) is not int
        or plan["version"] != 1
    ):
        raise ValueError("expected plan version 1")
    for key in ("id", "goal", "target", "integrator", "inputs", "contract", "budget"):
        _text(plan, key)
    if not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", _text(plan, "base")):
        raise ValueError("base must be a full commit id")
    if not isinstance(plan.get("work"), list) or not plan["work"]:
        raise ValueError("empty work plan")
    units = {}
    writers = {}
    flags = []
    unmet = {}
    for u in plan["work"]:
        if not isinstance(u, dict):
            raise ValueError("expected work item")
        name = _text(u, "id")
        if name in units:
            raise ValueError(f"duplicate item {name}")
        units[name] = u
        if _text(u, "area") not in areas:
            raise ValueError(f"{name}: unknown area")
        for key in ("owner", "reviewer", "accept"):
            _text(u, key)
        if u["owner"] == u["reviewer"]:
            flags.append(f"{name}: self review")
        status = _text(u, "status")
        if status not in ("planned", "active", "blocked", "handoff"):
            raise ValueError(f"{name}: unknown status")
        if status in ("handoff", "blocked"):
            _text(u, "next")
        if status == "blocked":
            _text(u, "reason")
        _names(u, "writes")
        if status == "handoff":
            failures = _gates(u)
            if u["writes"] and u["gates"]["code"]["status"] == "na":
                raise ValueError(f"{name}: code gate required for file changes")
            if failures:
                unmet[name] = failures
        elif "gates" in u:
            raise ValueError(f"{name}: remove stale gates before restarting")
        _names(u, "after")
        for path in _names(u, "reads"):
            _file(path)
        for path in u["writes"]:
            area = area_for(areas, path)
            if path in GENERATED:
                raise ValueError(f"{path}: generated by the integration hook")
            if area == "integration" and u["owner"] != plan["integrator"]:
                raise ValueError(f"{path}: reserve shared edits for the integrator")
            if area != u["area"]:
                flags.append(f"{name}: review {path} with {area or 'by-topic'}")
            if path in writers:
                raise ValueError(f"{path}: writers {writers[path]} and {name}")
            writers[path] = name
    files = set(writers).union(*(u["reads"] for u in units.values()))
    for path in files:
        candidate = root / path
        if candidate.is_dir() or candidate.resolve() != candidate:
            raise ValueError(f"{path}: use exact files, no directories or symlinks")
        if any(str(parent) in files for parent in PurePosixPath(path).parents):
            raise ValueError(f"{path}: a parent is already declared as a file")
    dependencies = {n: set(u["after"]) for n, u in units.items()}
    for name, deps in dependencies.items():
        if deps - units.keys():
            raise ValueError(
                f"{name}: unknown dependencies {sorted(deps - units.keys())}"
            )
    # TopologicalSorter rejects cycles. A consumer can inherit a transitive dependency.
    parents = {}
    states = {"runnable": [], "waiting": [], "active": [], "blocked": [], "handoff": []}
    for name in TopologicalSorter(dependencies).static_order():
        u = units[name]
        deps = dependencies[name]
        parents[name] = deps.union(*(parents[d] for d in deps))
        for path in u["reads"]:
            producer = writers.get(path)
            if producer and producer != name and producer not in parents[name]:
                raise ValueError(f"{name} reads {path}: add dependency on {producer}")
        waiting = any(units[d]["status"] != "handoff" or d in unmet for d in deps)
        state = u["status"]
        if waiting and state in ("active", "handoff"):
            raise ValueError(f"{name}: dependency has not handed off")
        if state == "planned":
            state = "waiting" if waiting else "runnable"
        states[state].append(name)
    return dict(
        task=plan["id"], states=states, writers=writers, review_flags=flags, unmet=unmet
    )


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args])


def staged(root):
    raw = git(root, "diff", "--cached", "--name-only", "--no-renames", "-z")
    return [p.decode("utf-8") for p in raw.split(b"\0") if p]


def check_snapshot(root, plan, result):
    if git(root, "rev-parse", "HEAD").decode().strip() != plan["base"]:
        raise ValueError(
            "base differs from HEAD, reconcile inputs and repeat affected checks"
        )
    if git(root, "ls-files", "--unmerged", "-z"):
        raise ValueError("unmerged paths in index")
    paths = staged(root)
    outside = set(paths) - result["writers"].keys() - GENERATED
    if outside:
        raise ValueError(f"outside declared writes: {sorted(outside)}")
    if result["unmet"]:
        raise ValueError(f"unmet acceptance checks: {result['unmet']}")
    if not set(paths) - GENERATED or len(result["states"]["handoff"]) != len(
        plan["work"]
    ):
        raise ValueError("expected staged changes and all handoffs")
    # Compare tracked and new inputs to the index, leaving unrelated work alone.
    scope = {p for item in plan["work"] for p in item["writes"] + item["reads"]}
    unstaged = git(root, "diff", "--name-only", "--no-renames", "-z") + git(
        root, "ls-files", "--others", "--exclude-standard", "-z"
    )
    dirty = set(unstaged.decode().split("\0")) & scope
    if dirty:
        raise ValueError(f"unstaged inputs or outputs in scope: {sorted(dirty)}")
    result["staged"] = paths
    result["index_sha256"] = hashlib.sha256(
        git(root, "ls-files", "--stage", "-z")
    ).hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    routes = commands.add_parser(
        "route", help="suggest areas, review partners and seed tests"
    )
    routes.add_argument("files", nargs="*")
    routes.add_argument("--staged", action="store_true")
    checker = commands.add_parser("check", help="validate one shared work plan")
    checker.add_argument("plan", type=Path)
    checker.add_argument(
        "--staged",
        action="store_true",
        help="also check HEAD and the complete staged scope",
    )
    commands.add_parser("audit", help="check source coverage and maintained paths")
    a = parser.parse_args(argv)
    try:
        areas = load(MAP)
        if a.action == "route":
            if bool(a.files) == a.staged:
                raise ValueError("supply filenames or --staged")
            result = route(areas, staged(ROOT) if a.staged else a.files)
        elif a.action == "audit":
            tracked = set(git(ROOT, "ls-files", "-z").decode().split("\0")) - {""}
            audit(areas, tracked)
            result = {
                "areas": list(areas),
                "source_files": sum(p.startswith("src/atomx/") for p in tracked),
            }
        else:
            plan = load(a.plan)
            result = check(plan, areas)
            if a.staged:
                check_snapshot(ROOT, plan, result)
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
