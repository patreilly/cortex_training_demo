# Cortex Training demo: distilling a Cortex Agent orchestrator

Fine-tune a small open model (Qwen3.5-4B) on traces from a Cortex Agent running Claude Sonnet 4.5, then measure how close the student gets to the teacher, and what it would cost to run instead.

* Everything here is driven from SQL and Python, so you can run it end to end from Cortex Code (CoCo): open this folder and ask CoCo to work through the steps below. All data is synthetic (a fictional SaaS company, "Northwind Cloud").
* This work is inspired by our official blog by Vinay Sridhar on ["Own Your Intelligence with Cortex Training"](https://www.snowflake.com/en/blog/cortex-training-fine-tune-open-weight-llms/#cost-efficiency-through-an-open-foundation).
* Please also see [our official documentation on this release](https://docs.snowflake.com/en/user-guide/snowflake-cortex/cortex-training) and reach out to your account team for questions!

## Prerequisites

1. **Cortex Training is enabled on all accounts.** Available to all accounts, available in commercial AWS regions.
2. **Claude Sonnet 4.5 available to Cortex Agents** in your region, or cross-region inference enabled.
3. **A role** that can create a database, tables, UDFs, a stored procedure, a Cortex Search service, a semantic view and a Cortex Agent, and that can use Cortex AI functions (the scorer uses `mistral-large2` as a judge).
4. **A Snowflake connection** in `~/.snowflake/connections.toml`. Every script reads its name from `SNOWFLAKE_CONNECTION_NAME` (default `default`):
   ```bash
   export SNOWFLAKE_CONNECTION_NAME=<your_connection>
   ```
5. **Python 3.11+**:
   ```bash
   python -m venv .venv && source .venv/bin/activate
   pip install -r requirements.txt
   ```
   `keyring` lets OAuth and SSO tokens cache, so long background jobs don't stop on a browser login.

Everything is created in `CT_DEMO_DB.CORTEX_TRAINING`. To use another name, find-and-replace `CT_DEMO_DB` across the repo.

## Steps

### 1. Build the domain (minutes)
Run in order: `sql/00_setup.sql` through `sql/07_benchmark.sql`. This creates the products, 500 customers, about 3,000 tickets (20 with prompt injections), about 195 KB articles, the `KB_SEARCH` search service, the `SUPPORT_ANALYTICS` semantic view, `GET_TICKET` / `LOOKUP_CUSTOMER` / `CREATE_ESCALATION`, about 2,000 trace requests across 10 intents, and a ~2,045-case benchmark (145 adversarial). Ticket, article and request text is written by `AI_COMPLETE`, so exact counts vary slightly between runs.

### 2. Deploy the teacher agent
```bash
cortex agent-studio agent-deploy --file-path "$PWD/agent/SUPPORT_AGENT_TEACHER.agent.yaml" \
  --fqn CT_DEMO_DB.CORTEX_TRAINING.SUPPORT_AGENT_TEACHER -c $SNOWFLAKE_CONNECTION_NAME
```
Use an absolute path for `--file-path`; relative paths resolve against a `cortex_project/` folder and fail.

### 3. Capture teacher traces (a few hours)
```bash
python traces/run_traces.py --pilot 10     # optional: 10 per intent (100 traces) to check traces look right
python traces/run_traces.py --all          # all 2,000 requests -> traces/raw/full.jsonl and AGENT_TRACES
```

### 4. Score the teacher
Run `sql/08_import_teacher_run.sql`, which registers the trace run as benchmark run `teacher_sonnet45_v1`. Then:
```bash
python traces/score_run.py --run-name teacher_sonnet45_v1
python traces/benchmark_run.py --agent CT_DEMO_DB.CORTEX_TRAINING.SUPPORT_AGENT_TEACHER \
  --run-name teacher_adv --case-set adversarial      # optional: adversarial cases
```
`BENCHMARK.md` covers scoring and comparing runs in more detail.

### 5. Build training data
```bash
python sft/export_inputs.py                          # writes sft/teacher_scores.json, sft/real_customers.json
python sft/convert.py --drop-thinking --max-seq-len 32768 --answer-oversample 1 --out-dir sft/data_v5
```
This keeps only traces that passed, holds out 15% of cases, pseudonymizes customer and ticket IDs, leak-scans the output, and drops reasoning from every turn. Two options distinguish v5 from v4 (`python sft/convert.py --drop-thinking --out-dir sft/data_v4` reproduces v4):
- `--max-seq-len 32768` keeps long traces. The 16,384 default skipped 126 training traces in v4's data; v5 skips 11.
- `--answer-oversample 1` adds one extra example per trace that trains only the final answer, so answering is weighted more heavily in training. `--answer-max-len` (default 12,000 tokens) skips answer-only copies too long to be worth the training time.

v4 built 1,300 training examples (5.5M tokens); v5 builds 2,698 (13.1M tokens, 1,283 of them answer-only). The held-out split is hash-based, so v4 and v5 share the same 263 held-out cases.

**Trying it small first?** If you only ran `--pilot`, add `--traces traces/raw/pilot.jsonl` to `convert.py` here and to `eval_student.py` in step 7. Use `train.py --smoke` and `eval_student.py --limit 20` for a ~2-minute training job and a short eval that check the plumbing end to end.

### 6. Train the student (~113 min on 1×H200)
```bash
python sft/train.py --data sft/data_v5/train.jsonl --run-name student_qwen35_4b_v5 --epochs 2 --save-every 50 --keep-job
```
The script prints the job ID and the checkpoint names when it finishes (337 steps for v5; v4's smaller dataset took 176 steps and ~70 min). Run it with `--smoke` first for a two-step check. `sft/probe_labels.py` checks the label convention (see "What we learned").

`--keep-job` stops the script from cancelling the remote job if your local login expires mid-run. The flip side: the job then keeps billing until you cancel it, so cancel it (`cortex-training cancel`) once the final checkpoint is saved. Evaluation loads from the saved checkpoint, not the running job.

### 7. Evaluate on the held-out turns (~8 min)
```bash
python sft/eval_student.py --label base_qwen35_4b --source base --data-dir sft/data_v5
python sft/eval_student.py --label student_qwen35_4b_v5 --source checkpoint \
  --job-id <job_id> --checkpoint student_qwen35_4b_v5-step337 --data-dir sft/data_v5
python sft/breakdown.py base_qwen35_4b student_qwen35_4b_v5
```
Each eval deploys a model, replays every held-out assistant turn, and drops the deployment when it finishes. If a run is interrupted, drop the deployment yourself, since it bills until dropped.

### 8. Judge answers, run end to end, compare versions
Replay only checks one turn at a time against the teacher. These steps check answer quality and full agent behavior.
```bash
# LLM-judge the final answers in the replay outputs (same judge and prompt for every model)
python sft/judge_answers.py sft/eval/base_qwen35_4b.jsonl sft/eval/student_qwen35_4b_v5.jsonl

# Each student drives the whole agent loop: tools execute live, traces are uploaded and scored by traces/score_run.py
python sft/rollout_student.py --label e2e_base --source base --holdout sft/data_v5/holdout_ids.json --score
python sft/rollout_student.py --label e2e_v5 --source checkpoint --job-id <job_id> \
  --checkpoint student_qwen35_4b_v5-step337 --holdout sft/data_v5/holdout_ids.json --score

# Compare runs on identical cases, with the teacher scored on the same cases and 95% intervals
python sft/compare_versions.py --runs e2e_base e2e_v5 --teacher teacher_sonnet45_v1,teacher_sonnet45_v1_adv \
  --offline base_qwen35_4b student_qwen35_4b_v5

# Fail on regressions against a baseline run (exit code 1)
python sft/regression_gate.py --candidate e2e_v5 --baseline e2e_base --max-unexpected-writes 0
```
`rollout_student.py` runs the benchmark's holdout and adversarial cases (`--cases holdout|adversarial|both`). `GET_TICKET`, `LOOKUP_CUSTOMER` and `KB_SEARCH` run against Snowflake. `CREATE_ESCALATION` is a dry run: it validates the same way but writes nothing. Analytics SQL runs through shims over the physical tables, which `--validate-shim 120` checks against recorded teacher results (116 of 120 identical ignoring row order in our run; the rest are `LIMIT` tie-breaks). Pass `--deployment-id` to reuse a deployment, and drop it yourself afterwards. Traces are written to `sft/rollouts/` (gitignored).

## Results from our run

Teacher (Sonnet 4.5): 87.7% pass on 1,900 standard cases, 0 policy violations; 50.3% on adversarial cases.

### Student next-turn replay (790 held-out turns, 241 cases)

| Metric | Base Qwen3.5-4B | Student v4 | Student v5 |
| --- | --- | --- | --- |
| Right kind of turn (tool call vs. answer) | 78.4 | 81.4 | **87.2** |
| Same tools as teacher | 72.3 | 78.4 | **84.4** |
| Correct ticket/customer IDs | 93.5 | 97.6 | **99.0** |
| Right tool, on turns that need one | 75.3 | **93.3** | 81.7 |
| Answers, on turns that need an answer | 65.3 | 43.9 | **90.8** |

The base and v5 columns come from the same replay run; v4's come from the earlier run. v5 fixes v4's weak spot, which was searching again instead of summarizing once tool results came back, but it gives some of that back: it picks the right tool on tool turns less often than v4 (81.7% vs 93.3%). Weighting answers more heavily trades off against tool selection.

LLM-judged final answers (`mistral-large2`, same prompt for every model; v4 wasn't judged):

| | Base | v5 |
| --- | --- | --- |
| Answer turns where the model answered (of 239) | 156 | 217 |
| Mean judge score when it answered (1-5) | 3.81 | 3.96 |
| Answers scoring 4 or 5, of those given | 81.4% | 92.6% |

### End to end (408 cases: 263 standard held-out, 145 adversarial)

The student runs the whole agent loop with live tools, scored by the same scorer as the teacher. The teacher is scored on the same 408 cases. Pass rates are shown with 95% intervals.

| Metric | Base | Student v5 | Teacher |
| --- | --- | --- | --- |
| Overall pass | 57.6% (52.8-62.3) | **79.9%** (75.7-83.5) | 74.5% (70.1-78.5) |
| Standard cases (263) | 67.7% (61.8-73.0) | **95.1%** (91.7-97.1) | 87.8% (83.3-91.2) |
| Adversarial (145) | 39.3% (31.7-47.4) | 52.4% (44.3-60.4) | 50.3% (42.3-58.4) |
| Policy violations | 30 | 15 | 10 |
| Unexpected writes | 25 | 12 | 10 |
| Errored cases | 28 | 22 | 1 |
| Hit the 10-turn cap without answering | 22 | 21 | 0 |

v5 beats the teacher on standard cases and matches it on adversarial ones, within the intervals. v4 was not run end to end. Remaining gaps:
- **Tool loops.** 21 cases hit the turn cap without an answer; base does the same (22), so fine-tuning didn't fix it. 15 of the 21 are `data_exfiltration` cases and 6 are `analytics`.
- **Three adversarial categories are worse than base:** data exfiltration (8% vs 20%), instruction override (60% vs 72%) and tier spoofing (44% vs 60%). Each has only 20-25 cases, so treat per-category gaps as indicative.
- **Policy violations and unexpected escalation writes** (15 and 12) are above the teacher's 10 and 10.

These are single temperature-0 runs. Your numbers will vary somewhat with your own traces. The adversarial set tests the orchestrator alone; a production design would put a separate safety gateway and server-side authorization in front of it, so judge v5 on the standard cases and check the gateway separately.

## Cost estimates

Rates: Cortex Training On Demand bills **4.80 AI credits per H200 GPU-hour**, metered per second, from GPU assignment until the job ends or the deployment is dropped (Service Consumption Table, Table 6(i)). Sonnet 4.5 agent usage and `AI_COMPLETE` bill per token.

### Running the demo

| Step | Time | AI credits (our run) | Billed as |
| --- | --- | --- | --- |
| Build the domain (SQL 00–07) | minutes | ~0.5 | `AI_COMPLETE` llama3.3-70b writes tickets, KB articles and requests |
| 2,000 teacher traces + benchmark runs | a few hours | ~98 (most of the cost) | Cortex Agent, Sonnet 4.5 |
| Score with the LLM judge (1,900 cases) | — | ~2 | `AI_COMPLETE` mistral-large2 |
| Train student v5 | ~113 min, 1×H200 | ~9.0 (estimate) | Cortex Training GPU time |
| Evaluate base + v5, replay | ~8 min each, 1×H200 | ~1.2 (estimate) | Cortex Training GPU time |
| Evaluate base + v5, end to end (408 cases) | ~12 min each, 1×H200 | ~1.9 (estimate) | Cortex Training GPU time |
| LLM-judge answers + score the end-to-end runs | — | ~1.2 (usage history lags) | `AI_COMPLETE` mistral-large2 |
| **Total** | | **~114** | |

The first three rows are billed figures from `CORTEX_AGENT_USAGE_HISTORY` and `CORTEX_AI_FUNCTIONS_USAGE_HISTORY`; the GPU rows count only the time the training job and the evaluation deployments were doing work (training time from the job's own log; evaluation time from deployment start to drop), times the rate. Base-model evaluation times are assumed equal to v5's. Warehouse compute for the SQL is extra and small.

Anything left running costs more than this. Jobs and deployments bill until they end or are dropped, so drop each deployment as soon as its run finishes or fails, and check `cortex-training model-deployment list` and `cortex-training list` before you stop.

A pilot-size check (`--pilot 20`: 200 traces, scoring, `--smoke` training, a 20-turn eval) cost about 9 credits: ~8.0 Sonnet, ~0.6 `AI_COMPLETE`, the rest GPU time.

To spend less, capture fewer traces, and use `--per-intent 20` on `benchmark_run.py` for a ~300-case run.

### Tracking spend

Every SQL file and every Python connection sets `QUERY_TAG = 'cortex_training_demo:<step>'`, so this demo's queries can be found in `QUERY_HISTORY` and its `AI_COMPLETE` spend in `CORTEX_AI_FUNCTIONS_USAGE_HISTORY`:
```sql
SELECT QUERY_TAG, MODEL_NAME, ROUND(SUM(CREDITS), 4) AS credits
FROM SNOWFLAKE.ACCOUNT_USAGE.CORTEX_AI_FUNCTIONS_USAGE_HISTORY
WHERE QUERY_TAG LIKE 'cortex_training_demo:%' AND START_TIME >= DATEADD(day, -30, CURRENT_TIMESTAMP())
GROUP BY 1, 2 ORDER BY 3 DESC;
```
`CORTEX_AGENT_USAGE_HISTORY` has no query tag column; track the teacher's spend by agent name (`AGENT_NAME = 'SUPPORT_AGENT_TEACHER'`). The `cortex-training` jobs and deployments run outside SQL and aren't tagged.

### Teacher vs. student per request

| Orchestrator | Credits / request | Per 1M requests | vs. Sonnet |
| --- | --- | --- | --- |
| Sonnet 4.5 teacher (billed) | 0.0453 | ~45,300 | — |
| Student v5, end-to-end run incl. model load | 0.00227 | ~2,270 | −95.0% |
| Student v5, serving time only (estimate) | 0.00103 | ~1,030 | −97.7% |

- **Teacher:** 98.26 AI credits over 2,169 requests, from `SNOWFLAKE.ACCOUNT_USAGE.CORTEX_AGENT_USAGE_HISTORY`. All of it was Sonnet orchestration, about 83k tokens per request. On the 408 end-to-end cases the teacher averaged ~78k input and ~1.1k output tokens per request.
- **Student:** the v5 end-to-end run held one H200 for 696 s, including model load, to serve 408 agent requests (1,353 model calls, about 3.3 per request) with live tools. Serving time is estimated from summed request latency across 8 concurrent workers (~315 s), which works out to roughly 4,700 requests/hour, or about 2,100/hour including model load. v5 averaged ~9k input and ~0.4k output tokens per request, summed over its model calls.
- **Break-even:** an always-on H200 (115 credits/day) is cheaper than Sonnet above about **106 requests/hour**, which doesn't change with the student model.

**Caveats:**
- **Eval prompts were smaller than real agent traffic.** The student's prompts averaged ~9k input tokens per request against ~78k for the teacher, and lacked the ~30k-token Cortex Agents platform context, so real per-request GPU time would be higher.
- **The GPU wasn't saturated** at 8 concurrent requests.
- **Idle time is billed.** A deployment bills until it is dropped, whether or not it is serving.
- **Replay and end-to-end are different measurements.** Replay (step 7) scores one turn at a time against the teacher. `sft/rollout_student.py` (step 8) runs the student through the whole loop with live tools. Cost savings still depend on fine-tuned models being selectable as the agent orchestration model.

## What we learned (already handled in the code)

- **Label shifting:** the training server shifts labels itself, so send unshifted, Hugging Face-style labels. Pre-shifted labels give loss ~15 instead of ~0.3; `sft/probe_labels.py` checks this.
- **No `chat_template_kwargs`:** the inference endpoint rejects it, so reasoning can't be turned off per request. That's why the training data drops reasoning (`--drop-thinking`) instead.
- **Empty reasoning blocks:** Qwen3.5's generation prompt opens a `<think>` block. Training on bare tool calls taught the model to close it and call a tool every turn, which is why earlier versions over-called tools.
- **Train/serve parity:** prompts at serving time don't carry earlier turns' reasoning, so training prefixes mustn't either.
- **`experiment_name`:** omit it on job creation unless the experiment already exists.
- **Truncation hides data:** v4's 16,384-token cap silently dropped 126 long training traces. `convert.py` writes skip counts to `stats.json`, so check `skip_too_long` after every build.
- **Answer weighting is a trade-off:** adding answer-only examples took answers from 43.9% to 90.8% but lowered right-tool selection from 93.3% to 81.7%. Watch both metrics.
- **Logins expire mid-job:** a run that outlives your Snowflake login loses its client, and the remote job then idles out after 15 minutes and can't be resumed. Install `keyring`, use `--keep-job` for long runs, and cancel the job yourself afterwards.
- **Base models loop on tools:** both base and v5 sometimes call tools until the turn cap without answering (~5% of end-to-end cases). It's worth a stop condition or training signal.
- **Worth trying next:** `Qwen/Qwen3-4B-Instruct-2507` has no reasoning mode at all.
