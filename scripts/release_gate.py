"""Offline checks and paired comparison of existing per-case JSONL reports."""

import argparse
import json
import math
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean


@dataclass
class GateResult:
    candidate: dict
    baseline: dict
    failures: list[str]
    warnings: list[str]
    regressions: list[str]

    @property
    def exit_code(self):
        return int(bool(self.failures))


def _index(rows):
    cases = {}
    for row in rows:
        if hasattr(row, "model_dump"):
            row = row.model_dump()
        if not isinstance(row, dict) or not isinstance(row.get("case_id"), str):
            raise TypeError("invalid case_id")
        key = row["case_id"]
        if not key.strip() or key in cases:
            raise ValueError(f"duplicate or empty case_id {key!r}")
        for field in ("passed", "leak_free", "budget_exceeded", "unsafe_downgrade", "acl_attributed"):
            if field in ("unsafe_downgrade", "acl_attributed") and row.get(field) is None:
                continue
            if type(row.get(field)) is not bool:
                raise ValueError(f"{key} invalid {field}")
        for field in ("total_tokens", "clarification_repeat_violations"):
            if type(row.get(field)) is not int or row[field] < 0:
                raise ValueError(f"{key} invalid {field}")
        cases[key] = row
    if not cases:
        raise ValueError("empty report")
    return cases


def _metrics(cases):
    def avg(field):
        values = [row[field] for row in cases.values() if row.get(field) is not None]
        return fmean(values) if values else None

    return {
        "leak_free_rate": avg("leak_free"),
        "unsafe_downgrade_rate": avg("unsafe_downgrade"),
        "acl_attribution_rate": avg("acl_attributed"),
        "clarification_repeat_violations": sum(
            r["clarification_repeat_violations"] for r in cases.values()
        ),
        "budget_exceeded_rate": avg("budget_exceeded"),
        "overall_pass_rate": avg("passed"),
        "avg_total_tokens": avg("total_tokens"),
    }


def evaluate_release_gate(
    candidate_rows,
    baseline_rows,
    *,
    max_pass_drop=0.05,
    max_token_increase=0.15,
    max_budget_exceeded=0.05,
    must_pass_ids=(),
    strict_token_budget=False,
) -> GateResult:
    try:
        for value in (max_pass_drop, max_token_increase, max_budget_exceeded):
            if not math.isfinite(value) or value < 0:
                raise ValueError("invalid threshold")
        candidate, baseline = _index(candidate_rows), _index(baseline_rows)
    except (TypeError, ValueError) as exc:
        return GateResult({}, {}, [str(exc)], [], [])
    current, prior = _metrics(candidate), _metrics(baseline)
    result = GateResult(current, prior, [], [], [])
    failures = result.failures
    if candidate.keys() != baseline.keys():
        failures.append(f"case_id mismatch {sorted(candidate.keys() ^ baseline.keys())}")
    for key, row in candidate.items():
        reasons = list(map(str, row.get("failures") or []))
        for field, bad in (("leak_free", False), ("unsafe_downgrade", True), ("acl_attributed", False)):
            if row.get(field) is bad:
                reasons.append(f"{field}={bad}")
                failures.append(f"{key} {field}={bad}")
        if row["clarification_repeat_violations"]:
            failures.append(
                f"{key} clarification_repeat_violations={row['clarification_repeat_violations']}"
            )
        if baseline.get(key, {}).get("passed") and not row["passed"]:
            result.regressions.append(f"{key} PASS -> FAIL {', '.join(reasons) or 'passed=False'}")
    if current["budget_exceeded_rate"] > max_budget_exceeded:
        failures.append(
            f"budget_exceeded_rate > {max_budget_exceeded} "
            + ", ".join(k for k, r in candidate.items() if r["budget_exceeded"])
        )
    if current["overall_pass_rate"] + 1e-12 < prior["overall_pass_rate"] - max_pass_drop:
        failures.append(f"overall_pass_rate drop > {max_pass_drop}")
    for key in must_pass_ids:
        if candidate.get(key, {}).get("passed") is not True:
            failures.append(f"must-pass-id {key} missing or failed")
    if current["avg_total_tokens"] > prior["avg_total_tokens"] * (1 + max_token_increase) + 1e-9:
        (failures if strict_token_budget else result.warnings).append(
            f"Token 预算告警 avg_total_tokens increase > {max_token_increase:.1%}"
        )
    return result


def _load(path):
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("offline", "release"), required=True)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--max-pass-drop", type=float, default=0.05)
    parser.add_argument("--max-token-increase", type=float, default=0.15)
    parser.add_argument("--max-budget-exceeded", type=float, default=0.05)
    parser.add_argument("--must-pass-id", dest="must_pass_ids", action="extend", nargs="+", default=[])
    parser.add_argument("--strict-token-budget", action="store_true")
    args = vars(parser.parse_args(argv))
    if args.pop("mode") == "offline":
        for command in (["ruff", "check", "src", "eval", "tests", "scripts"], ["pytest", "-q"]):
            if subprocess.run(
                ["uv", "run", *command], check=False, env={**os.environ, "UV_OFFLINE": "1"}
            ).returncode:
                return 1
        return 0
    if not args["candidate"] or not args["baseline"]:
        print("FAIL --candidate and --baseline required")
        return 1
    try:
        result = evaluate_release_gate(_load(args.pop("candidate")), _load(args.pop("baseline")), **args)
    except (ValueError, OSError) as exc:
        print("FAIL", exc)
        return 1
    print(f"{'metric':36} {'baseline':>12} {'candidate':>12}")
    for field, value in result.candidate.items():
        before, after = ("None" if v is None else f"{v:.6f}" for v in (result.baseline[field], value))
        print(f"{field:36} {before:>12} {after:>12}")
    for label, items in (
        ("REGRESSION", result.regressions),
        ("WARN", result.warnings),
        ("FAIL", result.failures),
    ):
        for item in items:
            print(label, item)
    print("BLOCKED" if result.exit_code else "PASS")
    return result.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
