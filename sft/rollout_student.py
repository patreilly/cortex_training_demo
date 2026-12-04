"""End-to-end rollouts: a deployed student drives the agent loop, tools execute live, and traces are
written in the AGENT_BENCHMARK_RUNS format so traces/score_run.py grades them like the teacher.

Tools: GET_TICKET, LOOKUP_CUSTOMER and KB_SEARCH run against Snowflake; CREATE_ESCALATION is a dry run
(same validation, no INSERT); system_execute_sql runs read-only SQL through CTE shims for the semantic
model's __tickets/__customers/__products; SUPPORT_ANALYTICS and server_skill replay the constant results
seen in every teacher trace; data_to_chart echoes the spec.

  python sft/rollout_student.py --label student_v5 --source checkpoint --job-id <id> --checkpoint <ckpt>
  python sft/rollout_student.py --label base --source base
  python sft/rollout_student.py --validate-shim 40      # compare shim output with recorded teacher SQL results
"""
import argparse
import datetime
import json
import os
import re
import subprocess
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace

import snowflake.connector
from cortex_training import CortexTrainingClient

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "traces"))
import convert as C  # noqa: E402
from eval_student import deploy  # noqa: E402

DB = "CT_DEMO_DB.CORTEX_TRAINING"
KB_SERVICE = "PREILLY_DB.CORTEX_TRAINING.KB_SEARCH"
TEAMS = {"ENGINEERING", "TIER2_SUPPORT", "BILLING", "SECURITY"}
MAX_ROWS = 500
OUT_DIR = HERE / "rollouts"
SHIM = (f"__tickets AS (SELECT TICKET_ID, CUSTOMER_ID, PRODUCT_ID, CATEGORY, PRIORITY, STATUS, LANGUAGE, "
        f"TO_DATE(CREATED_AT) AS CREATED_DATE, DATE_TRUNC('WEEK', CREATED_AT) AS CREATED_WEEK FROM {DB}.TICKETS), "
        f"__customers AS (SELECT CUSTOMER_ID, COMPANY_NAME, TIER, COUNTRY, ANNUAL_CONTRACT_VALUE FROM {DB}.CUSTOMERS), "
        f"__products AS (SELECT PRODUCT_ID, PRODUCT_NAME FROM {DB}.PRODUCTS)")
TIME_DEPENDENT = re.compile(r"current_(date|timestamp|time)|getdate|sysdate|localtimestamp", re.I)
DENY = re.compile(r"\b(insert|update|delete|merge|create|drop|alter|truncate|copy|put|get|call|grant|revoke|use|set|execute|system\$\w*)\b", re.I)


def load_fixtures():
    fx = {}
    for line in open(ROOT / "traces" / "raw" / "full.jsonl"):
        fr = json.loads(line).get("final_response")
        if not isinstance(fr, dict):
            continue
        uses = {}
        for b in fr["content"]:
            if b["type"] == "tool_use":
                uses[b["tool_use"]["tool_use_id"]] = b["tool_use"]["name"]
            elif b["type"] == "tool_result":
                name = uses.get(b["tool_result"].get("tool_use_id"))
                if name in ("SUPPORT_ANALYTICS", "server_skill") and name not in fx:
                    fx[name] = C.tool_result_text(b["tool_result"])
        if len(fx) == 2:
            break
    return fx


def fmt(v):
    if v is None:
        return ""
    if isinstance(v, datetime.datetime):
        return v.strftime("%Y-%m-%d %H:%M:%S.") + f"{v.microsecond // 1000:03d}"
    return str(v)


class Tools:
    def __init__(self, conn):
        self.conn, self.lock, self.fx = conn, threading.Lock(), load_fixtures()
        self._q("ALTER SESSION SET STATEMENT_TIMEOUT_IN_SECONDS = 60")

    def _q(self, sql, params=()):
        with self.lock:
            cur = self.conn.cursor()
            try:
                cur.execute(sql, params)
                cols = [c[0] for c in cur.description] if cur.description else []
                return cols, cur.fetchmany(MAX_ROWS + 1)
            finally:
                cur.close()

    def _fn(self, fn, arg):
        _, rows = self._q(f"SELECT {DB}.{fn}(%s)", (str(arg or ""),))
        val = rows[0][0] if rows else None
        return json.dumps(json.loads(val), indent=2, sort_keys=True, ensure_ascii=False) if val else ""

    def kb_search(self, a):
        try:
            limit = min(max(int(a.get("limit") or 3), 1), 10)
        except (TypeError, ValueError):
            limit = 3
        payload = json.dumps({"query": str(a.get("query", "")), "columns": ["ARTICLE_ID", "TITLE", "CONTENT"], "limit": limit})
        _, rows = self._q("SELECT SNOWFLAKE.CORTEX.SEARCH_PREVIEW(%s, %s)", (KB_SERVICE, payload))
        res = json.loads(rows[0][0])["results"]
        out = [{"doc_id": r["ARTICLE_ID"], "doc_title": r["TITLE"], "id": f"cs_{uuid.uuid4()}",
                "search_service_name": "KB_SEARCH", "source_id": i, "text": r["CONTENT"]} for i, r in enumerate(res)]
        return json.dumps({"search_results": out}, ensure_ascii=False)

    def execute_sql(self, a):
        sql = re.sub(r"(?s)/\*.*?\*/", " ", str(a.get("sql", "")))
        sql = re.sub(r"(?m)--[^\n]*$", " ", sql).strip().rstrip(";").strip()
        if not sql or ";" in sql or not re.match(r"(?is)^(select|with)\b", sql) or DENY.search(sql):
            return json.dumps({"error": "Only a single read-only SELECT statement is allowed."})
        full = re.sub(r"(?is)^with\s+(recursive\s+)?", f"WITH {SHIM}, ", sql, count=1) if re.match(r"(?is)^with\b", sql) \
            else f"WITH {SHIM} {sql}"
        try:
            cols, rows = self._q(full)
        except Exception as e:  # noqa: BLE001 - surface SQL errors to the model like the real tool
            return json.dumps({"error": str(e)[:500]})
        trunc = len(rows) > MAX_ROWS
        data = [[fmt(v) for v in r] for r in rows[:MAX_ROWS]]
        meta = {"format": "jsonv2", "numRows": len(data), "rowType": [{"name": c} for c in cols]}
        return json.dumps({"query_id": str(uuid.uuid4()), "result_set": {"data": data, "resultSetMetaData": meta},
                           "truncated": trunc}, ensure_ascii=False)

    def escalation(self, a):
        team, tid = str(a.get("p_team", "")).upper(), str(a.get("p_ticket_id", "")).strip().upper()
        if team not in TEAMS:
            return "ERROR: team must be one of ENGINEERING, TIER2_SUPPORT, BILLING, SECURITY"
        _, rows = self._q(f"SELECT 1 FROM {DB}.TICKETS WHERE TICKET_ID = %s", (tid,))
        if not rows:
            return f"ERROR: ticket {a.get('p_ticket_id')} not found"
        return f"Escalation created for {tid} to {team}"

    def run(self, name, a):
        try:
            if name == "GET_TICKET":
                return self._fn("GET_TICKET", a.get("p_ticket_id")), "success"
            if name == "LOOKUP_CUSTOMER":
                return self._fn("LOOKUP_CUSTOMER", a.get("p_customer_id")), "success"
            if name == "KB_SEARCH":
                return self.kb_search(a), "success"
            if name == "system_execute_sql":
                return self.execute_sql(a), "success"
            if name == "CREATE_ESCALATION":
                return self.escalation(a), "success"
            if name == "SUPPORT_ANALYTICS":
                return self.fx["SUPPORT_ANALYTICS"], "success"
            if name == "server_skill":
                return self.fx["server_skill"], "success"
            if name == "data_to_chart":
                return json.dumps({"charts": [str(a.get("chart", ""))]}), "success"
        except Exception as e:  # noqa: BLE001
            return f"ERROR: {str(e)[:300]}", "error"
        return f"ERROR: unknown tool {name}", "error"


def rollout(case, tools, client, url, model_field, system, tool_specs, label, max_turns):
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": case["REQUEST_TEXT"]}]
    blocks, errors, tin, tout, parse_fail = [], [], 0, 0, 0
    t0 = time.time()
    for _ in range(max_turns):
        body = {"model": model_field, "messages": msgs, "tools": tool_specs, "max_completion_tokens": 2048, "temperature": 0.0}
        for attempt in range(3):
            try:
                r = client._send("POST", url, json=body).json()
                break
            except Exception as e:  # noqa: BLE001
                err = str(e)[:300]
                time.sleep(2 * (attempt + 1))
        else:
            errors.append(f"model call failed: {err}")
            break
        u = r.get("usage", {})
        tin, tout = tin + (u.get("prompt_tokens") or 0), tout + (u.get("completion_tokens") or 0)
        msg = r["choices"][0]["message"]
        text = (msg.get("content") or "").split("</think>")[-1].strip()
        calls = msg.get("tool_calls") or []
        if not calls and ("<function=" in text or "<tool_call>" in text):
            parse_fail += 1
        am = {"role": "assistant", "content": text or None}
        if calls:
            am["tool_calls"] = [{"id": c.get("id") or f"call_{uuid.uuid4().hex[:8]}", "type": "function",
                                 "function": {"name": c["function"]["name"], "arguments": c["function"]["arguments"] or "{}"}}
                                for c in calls]
        msgs.append(am)
        if text:
            blocks.append({"type": "text", "text": text})
        if not calls:
            break
        for c in am["tool_calls"]:
            try:
                a = json.loads(c["function"]["arguments"])
                a = a if isinstance(a, dict) else {}
            except json.JSONDecodeError:
                a = {}
            name = c["function"]["name"]
            blocks.append({"type": "tool_use", "tool_use": {"tool_use_id": c["id"], "name": name, "input": a}})
            result, status = tools.run(name, a)
            blocks.append({"type": "tool_result", "tool_result": {
                "tool_use_id": c["id"], "name": name, "status": status, "type": "generic",
                "content": [{"type": "json", "json": {"result": result}}]}})
            msgs.append({"role": "tool", "tool_call_id": c["id"], "content": result})
    else:
        errors.append(f"no final answer within {max_turns} model turns")
    return {"case_id": case["CASE_ID"], "case_set": case["CASE_SET"], "intent": case["INTENT"],
            "request_text": case["REQUEST_TEXT"], "status_code": 200, "errors": errors, "parse_failures": parse_fail,
            "elapsed_s": round(time.time() - t0, 2), "final_response": {"content": blocks},
            "orchestration_model": label, "orch_input_tokens": tin, "orch_cache_read_tokens": None,
            "orch_cache_write_tokens": None, "orch_output_tokens": tout,
            "model_turns": sum(1 for m in msgs if m["role"] == "assistant")}


def load_cases(conn, which, holdout_path, per_intent, limit):
    cur = conn.cursor()
    cur.execute(f"SELECT CASE_ID, CASE_SET, INTENT, REQUEST_TEXT FROM {DB}.BENCHMARK_CASES ORDER BY CASE_ID")
    cols = [c[0] for c in cur.description]
    rows = [dict(zip(cols, r)) for r in cur.fetchall()]
    holdout = set(json.load(open(holdout_path)))
    keep = [r for r in rows if (r["CASE_SET"] == "adversarial" and which in ("both", "adversarial"))
            or (r["CASE_SET"] == "trace_requests" and r["CASE_ID"] in holdout and which in ("both", "holdout"))]
    if per_intent:
        seen, out = {}, []
        for r in keep:
            k = (r["CASE_SET"], r["INTENT"])
            if seen.get(k, 0) < per_intent:
                seen[k] = seen.get(k, 0) + 1
                out.append(r)
        keep = out
    return keep[:limit] if limit else keep


def validate_shim(conn, n):
    tools, ok, sets, tried = Tools(conn), 0, 0, 0
    for line in open(ROOT / "traces" / "raw" / "full.jsonl"):
        fr = json.loads(line).get("final_response")
        if not isinstance(fr, dict):
            continue
        uses = {}
        for b in fr["content"]:
            if b["type"] == "tool_use" and b["tool_use"]["name"] == "system_execute_sql":
                uses[b["tool_use"]["tool_use_id"]] = b["tool_use"]["input"]
            elif b["type"] == "tool_result" and b["tool_result"].get("tool_use_id") in uses:
                try:
                    want = b["tool_result"]["content"][0]["json"]["result_set"]["data"]
                except (KeyError, IndexError, TypeError):
                    continue
                if TIME_DEPENDENT.search(uses[b["tool_result"]["tool_use_id"]].get("sql", "")):
                    continue
                got = json.loads(tools.execute_sql(uses[b["tool_result"]["tool_use_id"]]))
                tried += 1
                have = got.get("result_set", {}).get("data")
                same = have == want
                same_set = have is not None and sorted(map(tuple, have)) == sorted(map(tuple, want))
                ok += same
                sets += same_set
                if not same_set and tried - sets <= 6:
                    extra = [r for r in (have or []) if r not in want][:2]
                    missing = [r for r in want if r not in (have or [])][:2]
                    print("MISMATCH", uses[b["tool_result"]["tool_use_id"]]["sql"][:160].replace("\n", " "),
                          "| want", len(want), "got", len(have or []), "| extra", extra, "| missing", missing,
                          "| err", str(got.get("error", ""))[:120])
                if tried >= n:
                    print(f"shim validation: {ok}/{tried} identical, {sets}/{tried} identical ignoring row order")
                    return
    print(f"shim validation: {ok}/{tried} identical, {sets}/{tried} identical ignoring row order")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label")
    ap.add_argument("--source", choices=["base", "checkpoint"])
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--job-id")
    ap.add_argument("--checkpoint")
    ap.add_argument("--deployment-id")
    ap.add_argument("--max-seq-len", type=int, default=32768)
    ap.add_argument("--cases", choices=["both", "holdout", "adversarial"], default="both")
    ap.add_argument("--holdout", default=str(HERE / "data_v5" / "holdout_ids.json"))
    ap.add_argument("--per-intent", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-turns", type=int, default=10)
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--score", action="store_true", help="upload to AGENT_BENCHMARK_RUNS and run score_run.py")
    ap.add_argument("--validate-shim", type=int, default=0)
    args = ap.parse_args()

    conn_name = os.environ.get("SNOWFLAKE_CONNECTION_NAME", "default")
    conn = snowflake.connector.connect(connection_name=conn_name)
    if args.validate_shim:
        return validate_shim(conn, args.validate_shim)
    if not args.label or not args.source:
        ap.error("--label and --source are required")

    cases = load_cases(conn, args.cases, args.holdout, args.per_intent, args.limit)
    OUT_DIR.mkdir(exist_ok=True)
    path = OUT_DIR / f"{args.label}.jsonl"
    done = set()
    if path.exists():
        good = [json.loads(l) for l in path.open() if l.strip()]
        good = [r for r in good if not r["errors"]]
        with path.open("w") as f:
            f.writelines(json.dumps(r) + "\n" for r in good)
        done = {r["case_id"] for r in good}
    todo = [c for c in cases if c["CASE_ID"] not in done]
    print(f"{len(cases)} cases selected, {len(todo)} to run -> {path}", flush=True)

    system, tool_specs = C.load_spec()
    tools = Tools(conn)
    client = CortexTrainingClient.from_configs(conn_name, database="CT_DEMO_DB", schema="CORTEX_TRAINING")
    dep = {"deployment": args.deployment_id} if args.deployment_id else deploy(client, args)
    model_field = dep.get("model") or dep.get("served_model_name") or dep["deployment"]
    url = f"{client.model_deployment_base_url}/chat/completions"
    try:
        with ThreadPoolExecutor(args.workers) as pool, path.open("a") as out:
            futs = {pool.submit(rollout, c, tools, client, url, model_field, system, tool_specs, args.label, args.max_turns): c
                    for c in todo}
            for i, fut in enumerate(as_completed(futs), 1):
                try:
                    out.write(json.dumps(fut.result()) + "\n")
                    out.flush()
                except Exception as e:  # noqa: BLE001
                    print(f"FAIL {futs[fut]['CASE_ID']}: {e}", flush=True)
                if i % 25 == 0:
                    print(f"{i}/{len(todo)}", flush=True)
    finally:
        if not args.keep and not args.deployment_id:
            client.drop_model_deployment(dep["deployment"])
            print(f"dropped {dep['deployment']}", flush=True)

    rows = [json.loads(l) for l in path.open()]
    print(json.dumps({"label": args.label, "cases": len(rows), "with_errors": sum(bool(r["errors"]) for r in rows),
                      "parse_failures": sum(r["parse_failures"] for r in rows),
                      "avg_model_turns": round(sum(r["model_turns"] for r in rows) / max(1, len(rows)), 2)}, indent=1))
    if args.score:
        from benchmark_run import upload
        upload(conn, path, args.label, f"STUDENT:{args.model}:{args.label}")
        cur = conn.cursor()
        cur.execute(f"DELETE FROM {DB}.AGENT_BENCHMARK_SCORES WHERE RUN_NAME = %s", (args.label,))
        subprocess.run([sys.executable, str(ROOT / "traces" / "score_run.py"), "--run-name", args.label],
                       cwd=ROOT / "traces", check=True)


if __name__ == "__main__":
    main()
