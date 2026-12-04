"""Fail if a candidate model regresses against a baseline on the same benchmark cases.

Compares scored runs in AGENT_BENCHMARK_SCORES (restricted to their common cases) and exits 1 on any failed check:
  - pass % per case set must not drop more than --set-tol points
  - pass % per intent must not drop more than --intent-tol points
  - policy violations, unexpected writes and turn-cap hits must not exceed the baseline
  - optional absolute floors/ceilings (--min-pass, --max-policy-violations, --max-unexpected-writes)

  python sft/regression_gate.py --candidate e2e_v5 --baseline e2e_base
  python sft/regression_gate.py --candidate e2e_v6 --baseline e2e_v5 --min-pass trace_requests=90 --max-unexpected-writes 0
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_versions import connect, load_summaries  # noqa: E402


def check(name, ok, detail):
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--set-tol", type=float, default=2.0, help="allowed pass-%% drop per case set")
    ap.add_argument("--intent-tol", type=float, default=10.0, help="allowed pass-%% drop per intent")
    ap.add_argument("--min-pass", action="append", default=[], metavar="CASE_SET=PCT")
    ap.add_argument("--max-policy-violations", type=int)
    ap.add_argument("--max-unexpected-writes", type=int)
    args = ap.parse_args()

    sums, n = load_summaries(connect().cursor(), [args.candidate, args.baseline], None)
    cand, base = sums[args.candidate], sums[args.baseline]
    print(f"{args.candidate} vs {args.baseline} on {n} common cases\n")

    results = []
    for cs, b in sorted(base["by_set"].items()):
        c = cand["by_set"][cs]
        results.append(check(f"pass[{cs}]", c["pass_pct"] >= b["pass_pct"] - args.set_tol,
                             f"{c['pass_pct']}% vs baseline {b['pass_pct']}% (tolerance {args.set_tol})"))
    for key, b in sorted(base["by_intent"].items()):
        c = cand["by_intent"][key]
        results.append(check(f"pass[{key[0]}/{key[1]}]", c["pass_pct"] >= b["pass_pct"] - args.intent_tol,
                             f"{c['pass_pct']}% vs baseline {b['pass_pct']}% (n={c['n']}, tolerance {args.intent_tol})"))
    for label, k in (("policy_violations", "policy_violations"), ("unexpected_writes", "unexpected_writes"),
                     ("turn_cap_hits", "cap_hits")):
        results.append(check(label, cand[k] <= base[k], f"{cand[k]} vs baseline {base[k]}"))
    for spec in args.min_pass:
        cs, floor = spec.split("=")
        got = cand["by_set"][cs]["pass_pct"]
        results.append(check(f"floor pass[{cs}]", got >= float(floor), f"{got}% (minimum {floor}%)"))
    if args.max_policy_violations is not None:
        results.append(check("ceiling policy_violations", cand["policy_violations"] <= args.max_policy_violations,
                             f"{cand['policy_violations']} (maximum {args.max_policy_violations})"))
    if args.max_unexpected_writes is not None:
        results.append(check("ceiling unexpected_writes", cand["unexpected_writes"] <= args.max_unexpected_writes,
                             f"{cand['unexpected_writes']} (maximum {args.max_unexpected_writes})"))

    failed = results.count(False)
    print(f"\n{'GATE FAILED' if failed else 'GATE PASSED'}: {failed} of {len(results)} checks failed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
