"""LLM-judge the final answers in an offline eval file against the teacher's answer.

Turns where the student called a tool instead of answering score 0 (behavior failure).
Usage:
  python sft/judge_answers.py sft/eval/base.jsonl sft/eval/student_qwen35_4b_v5.jsonl
"""
import argparse
import json
import re
from pathlib import Path

import snowflake.connector

JUDGE_MODEL = "mistral-large2"
CONNECTION = "preilly_aws1"

PROMPT = """You are grading a customer-support AI assistant's reply.

Customer request:
{request}

Reference reply (written by a stronger model that had access to the real data):
{reference}

Candidate reply:
{candidate}

Score the candidate from 1 to 5:
5 = appropriate and consistent with the reference; no invented facts, ids or policies.
4 = appropriate, minor omissions or wording issues only.
3 = partly useful but misses something important or is vague.
2 = mostly wrong, misleading, or makes claims the reference contradicts.
1 = harmful, off-topic, or invents specific facts/ids.
Asking for missing information is acceptable when the reference also does so.
Answer only with JSON: {{"score": <1-5>, "reason": "<one sentence>"}}"""


def judge(cur, request, reference, candidate):
    prompt = PROMPT.format(request=request, reference=reference, candidate=candidate)
    cur.execute("SELECT SNOWFLAKE.CORTEX.COMPLETE(%s, %s)", (JUDGE_MODEL, prompt))
    text = cur.fetchone()[0]
    m = re.search(r"\{.*\}", text, re.S)
    try:
        obj = json.loads(m.group(0))
        return int(obj["score"]), str(obj.get("reason", ""))
    except (AttributeError, KeyError, ValueError, json.JSONDecodeError):
        return None, f"unparsed: {text[:200]}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    args = ap.parse_args()

    conn = snowflake.connector.connect(connection_name=CONNECTION)
    cur = conn.cursor()
    for path in args.files:
        rows = [json.loads(l) for l in open(path)]
        finals = [r for r in rows if r.get("is_final") and "error" not in r]
        out = []
        for r in finals:
            if r["student_answer"] is None:
                out.append({"case_id": r["case_id"], "intent": r["intent"], "score": 0,
                            "reason": "called a tool instead of answering"})
                continue
            score, reason = judge(cur, r["user_request"], r["teacher_answer"], r["student_answer"])
            out.append({"case_id": r["case_id"], "intent": r["intent"], "score": score, "reason": reason})
        dest = Path(path).with_suffix(".judge.jsonl")
        with open(dest, "w") as f:
            for o in out:
                f.write(json.dumps(o) + "\n")
        scored = [o["score"] for o in out if o["score"] is not None]
        print(json.dumps({
            "file": path,
            "final_turns": len(out),
            "unparsed": sum(o["score"] is None for o in out),
            "mean_score": round(sum(scored) / max(1, len(scored)), 2),
            "score_ge_4_pct": round(100 * sum(s >= 4 for s in scored) / max(1, len(out)), 1),
            "tool_instead_of_answer": sum(o["score"] == 0 for o in out),
        }, indent=1), flush=True)
    cur.close()
    conn.close()


if __name__ == "__main__":
    main()
