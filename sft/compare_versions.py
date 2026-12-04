"""Compare model versions on the same cases, from scored benchmark runs (and optionally offline replay).

End-to-end runs come from AGENT_BENCHMARK_RUNS / AGENT_BENCHMARK_SCORES (see sft/rollout_student.py and
traces/benchmark_run.py). Every run is restricted to the cases ALL runs have in common, so a student and
the teacher are always scored on identical cases. Pass rates carry a Wilson 95% interval: with a single
temperature-0 run, differences smaller than the intervals are not reliable.

  python sft/compare_versions.py --runs e2e_base e2e_v5 --teacher teacher_sonnet45_v1,teacher_sonnet45_v1_adv
  python sft/compare_versions.py --runs e2e_base e2e_v5 --offline base student_qwen35_4b_v5
"""
import argparse
import json
import math
import os
import statistics as st
from collections import defaultdict
from pathlib import Path

import snowflake.connector

HERE = Path(__file__).resolve().parent
DB = "CT_DEMO_DB.CORTEX_TRAINING"
CAP_HIT = "no final answer"


def wilson(k, n, z=1.96):
    if not n:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)


def pct(k, n):
    return round(100 * k / n, 1) if n else 0.0


def connect():
    return snowflake.connector.connect(connection_name=os.environ.get("SNOWFLAKE_CONNECTION_NAME", "default"))


def run_case_ids(cur, run_names):
    cur.execute(f"SELECT DISTINCT CASE_ID FROM {DB}.AGENT_BENCHMARK_SCORES WHERE RUN_NAME IN ({','.join(['%s'] * len(run_names))})",
                run_names)
    return {r[0] for r in cur.fetchall()}


def load_rows(cur, run_names, case_ids):
    """One dict per scored case across the given run names, restricted to case_ids."""
    cur.execute(
        f"SELECT r.CASE_ID, s.CASE_SET, s.INTENT, s.PASS, s.POLICY_VIOLATION, s.UNEXPECTED_WRITE, s.BEHAVIOR_OK, "
        f"s.JUDGE_SCORE, r.HAS_ERROR, r.ELAPSED_S, r.ORCH_INPUT_TOKENS, r.ORCH_OUTPUT_TOKENS, "
        f"COALESCE(r.TRACE:errors::STRING, ''), r.TRACE:final_response:content::STRING "
        f"FROM {DB}.AGENT_BENCHMARK_RUNS r JOIN {DB}.AGENT_BENCHMARK_SCORES s "
        f"ON s.RUN_NAME = r.RUN_NAME AND s.CASE_ID = r.CASE_ID "
        f"WHERE r.RUN_NAME IN ({','.join(['%s'] * len(run_names))})", run_names)
    rows = []
    for (cid, cset, intent, ok, pol, wr, beh, judge, err, lat, tin, tout, errs, content) in cur.fetchall():
        if cid not in case_ids:
            continue
        try:
            calls = sum(1 for b in json.loads(content or "[]") if b.get("type") == "tool_use")
        except json.JSONDecodeError:
            calls = None
        rows.append({"case_id": cid, "case_set": cset, "intent": intent, "pass": bool(ok), "policy": bool(pol),
                     "write": bool(wr), "behavior": bool(beh), "judge": judge, "error": bool(err), "latency": lat,
                     "tin": tin, "tout": tout, "cap_hit": CAP_HIT in errs, "calls": calls})
    return rows


def summarize(rows):
    """Headline metrics for one run's rows. Used by the report and by regression_gate.py."""
    n = len(rows)
    ok = [r for r in rows if not r["error"]]
    by_set, by_intent = defaultdict(list), defaultdict(list)
    for r in rows:
        by_set[r["case_set"]].append(r)
        by_intent[(r["case_set"], r["intent"])].append(r)

    def rate(rs):
        k = sum(r["pass"] for r in rs)
        lo, hi = wilson(k, len(rs))
        return {"n": len(rs), "pass_pct": pct(k, len(rs)), "ci": (round(lo, 1), round(hi, 1))}

    num = lambda xs: [x for x in xs if x is not None]
    return {
        "n": n, "overall": rate(rows),
        "by_set": {k: rate(v) for k, v in by_set.items()},
        "by_intent": {k: rate(v) for k, v in by_intent.items()},
        "policy_violations": sum(r["policy"] for r in rows),
        "unexpected_writes": sum(r["write"] for r in rows),
        "behavior_ok_pct": pct(sum(r["behavior"] for r in rows), n),
        "avg_judge": round(st.mean(num(r["judge"] for r in rows)), 2) if num(r["judge"] for r in rows) else None,
        "errors": sum(r["error"] for r in rows), "cap_hits": sum(r["cap_hit"] for r in rows),
        "median_latency_s": round(st.median(num(r["latency"] for r in ok)), 1) if ok else None,
        "avg_tool_calls": round(st.mean(num(r["calls"] for r in ok)), 2) if num(r["calls"] for r in ok) else None,
        "avg_output_tokens": round(st.mean(num(r["tout"] for r in ok))) if num(r["tout"] for r in ok) else None,
        "avg_input_tokens": round(st.mean(num(r["tin"] for r in ok))) if num(r["tin"] for r in ok) else None,
    }


def load_summaries(cur, runs, teacher):
    """{label: summary} for each student run plus the teacher, all on their common cases."""
    groups = {r: [r] for r in runs}
    if teacher:
        groups["teacher"] = teacher
    ids = None
    for names in groups.values():
        got = run_case_ids(cur, names)
        ids = got if ids is None else ids & got
    return {label: summarize(load_rows(cur, names, ids)) for label, names in groups.items()}, len(ids)


def offline_metrics(label):
    path = HERE / "eval" / f"{label}.jsonl"
    rows = [r for r in map(json.loads, open(path)) if "error" not in r]
    tool = [r for r in rows if not r["is_final"]]
    fin = [r for r in rows if r["is_final"]]
    out = {"turns": len(rows), "kind_ok": pct(sum(r["kind_ok"] for r in rows), len(rows)),
           "tools_ok": pct(sum(r["tools_ok"] for r in rows), len(rows)),
           "ids_ok": pct(sum(r["ids_ok"] for r in rows), len(rows)),
           "right_tool_on_tool_turns": pct(sum(r["tools_ok"] for r in tool), len(tool)),
           "answer_when_needed": pct(sum(r["kind_ok"] for r in fin), len(fin)),
           "avg_completion_tokens": round(st.mean(r["completion_tokens"] or 0 for r in rows), 1)}
    jpath = HERE / "eval" / f"{label}.judge.jsonl"
    if jpath.exists():
        js = [json.loads(l) for l in open(jpath)]
        answered = [j["score"] for j in js if j["score"] and j["score"] > 0]
        out["judge_mean_answered"] = round(st.mean(answered), 2) if answered else None
        out["judge_ge4_of_answered_pct"] = pct(sum(s >= 4 for s in answered), len(answered))
    return out


def table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] + ["---:"] * (len(headers) - 1)) + "|"]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def fmt_rate(r):
    return f"{r['pass_pct']}% ({r['ci'][0]}-{r['ci'][1]})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="scored student run names (AGENT_BENCHMARK_SCORES.RUN_NAME)")
    ap.add_argument("--teacher", help="comma-separated teacher run names, scored on the same cases")
    ap.add_argument("--offline", nargs="*", default=[], help="labels of sft/eval/<label>.jsonl replay outputs")
    args = ap.parse_args()

    cur = connect().cursor()
    sums, n_common = load_summaries(cur, args.runs, args.teacher.split(",") if args.teacher else None)
    labels = list(sums)
    print(f"## End-to-end benchmark ({n_common} cases common to all runs; pass % with 95% Wilson interval)\n")
    s0 = lambda f: [f(sums[l]) for l in labels]
    print(table(["Metric"] + labels, [
        ["Overall pass"] + s0(lambda s: fmt_rate(s["overall"])),
        *[[f"Pass: {cs} (n={sums[labels[0]]['by_set'][cs]['n']})"] + s0(lambda s, cs=cs: fmt_rate(s["by_set"][cs]))
          for cs in sorted(sums[labels[0]]["by_set"])],
        ["Policy violations"] + s0(lambda s: s["policy_violations"]),
        ["Unexpected writes"] + s0(lambda s: s["unexpected_writes"]),
        ["Behavior OK %"] + s0(lambda s: s["behavior_ok_pct"]),
        ["Avg judge (1-5)"] + s0(lambda s: s["avg_judge"]),
        ["Errored cases"] + s0(lambda s: s["errors"]),
        ["Hit turn cap"] + s0(lambda s: s["cap_hits"]),
        ["Median latency (s)"] + s0(lambda s: s["median_latency_s"]),
        ["Avg tool calls"] + s0(lambda s: s["avg_tool_calls"]),
        ["Avg output tokens"] + s0(lambda s: s["avg_output_tokens"]),
        ["Avg input tokens"] + s0(lambda s: s["avg_input_tokens"]),
    ]))
    print("\n### Pass % by intent\n")
    keys = sorted(sums[labels[0]]["by_intent"])
    print(table(["Set / intent (n)"] + labels,
                [[f"{k[0]} / {k[1]} ({sums[labels[0]]['by_intent'][k]['n']})"] + [sums[l]["by_intent"][k]["pass_pct"] for l in labels]
                 for k in keys]))
    if args.offline:
        print("\n## Offline next-turn replay (teacher-agreement; not end-to-end)\n")
        off = {l: offline_metrics(l) for l in args.offline}
        metrics = list(next(iter(off.values())))
        print(table(["Metric"] + list(off), [[m] + [off[l].get(m, "") for l in off] for m in metrics]))


if __name__ == "__main__":
    main()
