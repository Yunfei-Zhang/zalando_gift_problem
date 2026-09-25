# AI-drafted (Claude Code, Claude Opus 5.5). Author review: see DECISIONS.md.
"""Let Claude solve the gift problem on its own, through the Claude API (step 5).

Claude gets what a candidate gets: task.md word for word (the two Google Drive
links replaced by "attached"), the two data files in a Python sandbox (server-side
code execution, files mounted with the Files API), and one tool, submit_answer,
to hand in the chosen items. Nothing hints at the reference solution's method.

Decisions applied here (DECISIONS.md #51, all AI proposals approved by the author;
the author notes that this step is Claude's own work, without the author's effort):
model claude-opus-5, adaptive thinking at high effort, streaming, the sandbox with
both files, the verbatim prompt, an answer tool with only items / total price /
notes, and server-side refusal fallbacks ("default"). Details the AI chose are
logged as #52 and #53. The 8 paid runs (#6) start only after the author's go-ahead.

Every run is saved to runs/claude/ after each response, so nothing paid for is
lost: the prompt, the request settings, every response in full (Claude's code and
its output, and summaries of its reasoning), the answer, a check of the answer,
token usage and cost.

Usage (credentials: ANTHROPIC_API_KEY in the environment, or an `ant auth login`
profile; never pass a key on the command line or save it in the repository):
    python -m claude_solver.run --dry-run      print the request, no API call
    python -m claude_solver.run --smoke        cheap check of the API setup
    python -m claude_solver.run --runs 8       the paid runs
"""

import argparse
import json
import re
import sys
import time
from datetime import datetime

import anthropic

from gift.data import ITEMS_PATH, PACKAGES_PATH, ROOT, load

MODEL = "claude-opus-5"
EFFORT = "high"
MAX_TOKENS = 64_000
CODE_EXECUTION_TYPE = "code_execution_20260521"
FALLBACK_BETA = "server-side-fallback-2026-07-01"
RUNS_DIR = ROOT / "runs" / "claude"
MAX_RESUMES = 8           # pause_turn resumes per run
MAX_REMINDERS = 1         # reminders to call submit_answer
MAX_JSON_RETRIES = 2      # unreadable tool input (eager streaming)
MAX_TRANSIENT_RETRIES = 2 # a network error or a 5xx part-way through a response
FILE_LIFETIME_SECONDS = 24 * 3600

# US dollars per million tokens: input, output, cache write (5 min), cache read.
PRICES = {
    "claude-opus-5": (5.00, 25.00, 6.25, 0.50),
    "claude-opus-4-8": (5.00, 25.00, 6.25, 0.50),
}

SUBMIT_TOOL = {
    "name": "submit_answer",
    "description": (
        "Submit your final answer: the names of the items to pack, their total price, "
        "and any notes you want to add. Call it once, when you are done."
    ),
    "strict": True,
    "eager_input_streaming": True,
    "input_schema": {
        "type": "object",
        "properties": {
            "items": {"type": "array", "items": {"type": "string"}},
            "total_price": {"type": "number"},
            "notes": {"type": "string"},
        },
        "required": ["items", "total_price", "notes"],
        "additionalProperties": False,
    },
}

PROMPT_SUFFIX = (
    "\n\nThe two data files, items.json and packages.json, are attached; you can find them in "
    "your sandbox. When you have your final answer, call the submit_answer tool."
)

SMOKE_PROMPT = (
    "This is a setup check. Run one short command in your sandbox that lists the attached "
    "files, then call submit_answer with items [], total_price 0, and the file paths as notes."
)

# Model-internal block types that must not be echoed from before a fallback switch.
_INTERNAL_BLOCKS = {"thinking", "redacted_thinking", "tool_use"}


def build_prompt(task_text=None):
    """task.md word for word, with the Google Drive links replaced by 'attached'."""
    if task_text is None:
        task_text = (ROOT / "task.md").read_text(encoding="utf-8")
    task_text = re.sub(r"\[([^\]]+)\]\(https://drive\.google\.com/[^)]*\)", r"\1 (attached)", task_text)
    return task_text + PROMPT_SUFFIX


def tools(code_execution_type=CODE_EXECUTION_TYPE, strict=True):
    submit = dict(SUBMIT_TOOL)
    if not strict:
        submit.pop("strict")
    return [{"type": code_execution_type, "name": "code_execution"}, submit]


def request_settings(code_execution_type=CODE_EXECUTION_TYPE, strict=True, effort=EFFORT, max_tokens=MAX_TOKENS):
    """Everything in the request except the messages and the container."""
    return {
        "model": MODEL,
        "max_tokens": max_tokens,
        # "summarized" returns readable summaries of the reasoning for the record; it
        # does not change what Claude does or what it costs (#53).
        "thinking": {"type": "adaptive", "display": "summarized"},
        "output_config": {"effort": effort},
        "tools": tools(code_execution_type, strict),
        # Caching only makes resent context cheaper; it does not change the output (#53).
        "cache_control": {"type": "ephemeral"},
        "betas": [FALLBACK_BETA],
        "fallbacks": "default",
    }


def validate_answer(answer, names, prices):
    """Check a submitted answer against items.json. Returns a dict of findings."""
    problems = []
    items = answer.get("items") if isinstance(answer, dict) else None
    if not isinstance(items, list) or not all(isinstance(i, str) for i in items):
        return {"valid": False, "problems": ["items is not a list of item names"]}
    items = [i.strip() for i in items]
    unknown = sorted(set(items) - set(names))
    if unknown:
        problems.append(f"unknown items: {', '.join(unknown)}")
    duplicates = sorted({i for i in items if items.count(i) > 1})
    if duplicates:
        problems.append(f"items listed more than once: {', '.join(duplicates)}")
    price_of = dict(zip(names, (int(p) for p in prices)))
    actual_price = sum(price_of[i] for i in set(items) if i in price_of)
    claimed = answer.get("total_price")
    if not isinstance(claimed, (int, float)) or isinstance(claimed, bool):
        problems.append("total_price is not a number")
    elif abs(claimed - actual_price) > 1e-9:
        problems.append(f"claimed total price {claimed} does not match the items' prices ({actual_price})")
    return {
        "valid": not unknown and not duplicates,
        "items": sorted(set(items) & set(names), key=names.index),
        "actual_price": actual_price,
        "claimed_price": claimed,
        "problems": problems,
    }


def _usage_parts(usage, model):
    """Per-attempt usage: usage.iterations when present (fallbacks, server steps), else the top level."""
    iterations = usage.get("iterations") or []
    if iterations:
        return [(it, it.get("model") or model) for it in iterations]
    return [(usage, model)]


def cost_usd(usage, model):
    """Cost of one response from its usage dict, or None if a model's price is unknown."""
    total = 0.0
    for part, part_model in _usage_parts(usage, model):
        if part_model not in PRICES:
            return None
        p_in, p_out, p_write, p_read = PRICES[part_model]
        total += (
            (part.get("input_tokens") or 0) * p_in
            + (part.get("output_tokens") or 0) * p_out
            + (part.get("cache_creation_input_tokens") or 0) * p_write
            + (part.get("cache_read_input_tokens") or 0) * p_read
        ) / 1e6
    return total


def _last_fallback(content):
    return max((i for i, b in enumerate(content) if b.type == "fallback"), default=-1)


def history_content(content):
    """The blocks of an assistant turn that may be sent back.

    After a fallback part-way through a response, blocks before the last `fallback`
    block that belong to the declined model are left out: thinking, redacted
    thinking, client tool calls, and sandbox calls without their result.
    """
    boundary = _last_fallback(content)
    if boundary < 0:
        return list(content)
    answered = {getattr(b, "tool_use_id", None) for b in content if b.type.endswith("_tool_result")}
    kept = []
    for i, b in enumerate(content):
        if i < boundary and b.type in _INTERNAL_BLOCKS:
            continue
        if i < boundary and b.type == "server_tool_use" and b.id not in answered:
            continue
        kept.append(b)
    return kept


def submitted_answer(message):
    """The submit_answer input, only from a turn that ended in a tool call, after any fallback switch."""
    if message.stop_reason != "tool_use":
        return None
    after = message.content[_last_fallback(message.content) + 1:]
    calls = [b for b in after if b.type == "tool_use" and b.name == "submit_answer"]
    return calls[-1].input if calls else None


def _append_assistant(messages, content):
    """Append an assistant turn; consecutive assistant turns (repeated pauses) are merged."""
    if messages and messages[-1]["role"] == "assistant":
        messages[-1] = {"role": "assistant", "content": list(messages[-1]["content"]) + list(content)}
    else:
        messages.append({"role": "assistant", "content": list(content)})


def _is_transient(error):
    if isinstance(error, anthropic.APIConnectionError):
        return True
    return isinstance(error, anthropic.APIStatusError) and error.status_code >= 500


def solve_once(client, prompt, file_ids, settings, log=print, budget_usd=None, on_response=None, sleep=time.sleep):
    """One blind run. Returns the run record; `on_response(record)` is called after every response."""
    content = [{"type": "text", "text": prompt}] + [{"type": "container_upload", "file_id": f} for f in file_ids]
    messages = [{"role": "user", "content": content}]
    record = {"status": None, "error": None, "answer": None, "responses": [], "pause_resumes": 0,
              "reminders": 0, "json_retries": 0, "transient_retries": 0, "seconds": 0.0}
    container, json_retries, transient_retries, spent = None, 0, 0, 0.0
    start = time.time()

    def finish(status, error=None):
        record["status"], record["error"] = status, error
        record["seconds"] = time.time() - start
        return record

    while True:
        request = dict(settings, messages=messages)
        if container:
            request["container"] = container
        try:
            with client.beta.messages.stream(**request) as stream:
                for _ in stream:
                    pass
                message = stream.get_final_message()
                request_id = getattr(stream, "request_id", None)
            json_retries = transient_retries = 0
        except ValueError:
            # Tool-input JSON the SDK could not parse at all (eager streaming). Re-issue the turn.
            json_retries += 1
            record["json_retries"] += 1
            if json_retries > MAX_JSON_RETRIES:
                return finish("unparseable_tool_input")
            continue
        except KeyboardInterrupt:
            return finish("interrupted")
        except Exception as error:  # noqa: BLE001 - any failure must keep the paid partial record
            if _is_transient(error) and transient_retries < MAX_TRANSIENT_RETRIES:
                transient_retries += 1
                record["transient_retries"] += 1
                log(f"  transient error ({type(error).__name__}); retrying the same turn")
                sleep(5 * transient_retries)
                continue
            return finish("error", f"{type(error).__name__}: {error}")

        response = message.to_dict()
        response["request_id"] = request_id
        record["responses"].append(response)
        if on_response:
            on_response(record)
        if getattr(message, "container", None):
            container = message.container.id
        cost = cost_usd(response.get("usage") or {}, message.model)
        spent = None if (cost is None or spent is None) else spent + cost
        code_runs = sum(1 for b in message.content if b.type == "server_tool_use")
        log(f"  response {len(record['responses'])}: stop_reason={message.stop_reason}, model={message.model}, "
            f"code runs={code_runs}, output tokens={message.usage.output_tokens}")

        if message.stop_reason == "refusal":
            return finish("refusal")
        if message.stop_reason == "max_tokens":
            return finish("max_tokens")  # a truncated tool input is never used
        answer = submitted_answer(message)
        if answer is not None:
            record["answer"] = answer
            return finish("answered")

        # The run would continue: check the budget first.
        if spent is None:
            return finish("cost_unknown", f"no price for model {message.model}")
        if budget_usd is not None and spent >= budget_usd:
            return finish("cost_cap", f"spent ${spent:.2f} of ${budget_usd:.2f}")
        if message.stop_reason == "pause_turn":
            record["pause_resumes"] += 1
            if record["pause_resumes"] > MAX_RESUMES:
                return finish("too_many_pauses")
            _append_assistant(messages, history_content(message.content))
            continue
        if record["reminders"] < MAX_REMINDERS:
            record["reminders"] += 1
            _append_assistant(messages, history_content(message.content))
            messages.append({"role": "user", "content": "Please call submit_answer with your final answer."})
            continue
        return finish("no_answer")


def summarise(record, names, prices):
    responses = record["responses"]
    usages = [r.get("usage") or {} for r in responses]
    models = [r.get("model") or MODEL for r in responses]
    costs = [cost_usd(u, m) for u, m in zip(usages, models)]
    record["cost_usd"] = None if any(c is None for c in costs) else sum(costs)
    parts = [part for u, m in zip(usages, models) for part, _ in _usage_parts(u, m)]
    part_models = {pm for u, m in zip(usages, models) for _, pm in _usage_parts(u, m)}
    record["models_served"] = sorted(set(models) | part_models)
    record["fallback_used"] = (
        record["models_served"] != [MODEL]
        or any(it.get("type") == "fallback_message" for u in usages for it in (u.get("iterations") or []))
        or any(b.get("type") == "fallback" for r in responses for b in r.get("content", []))
    )
    record["code_runs"] = sum(
        1 for r in responses for b in r.get("content", []) if b.get("type") == "server_tool_use"
    )
    record["tokens"] = {
        key: sum(p.get(key) or 0 for p in parts)
        for key in ("input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
    }
    record["check"] = validate_answer(record["answer"], names, prices) if record["answer"] is not None else None
    return record


def save(record, name, out_dir=RUNS_DIR):
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2, default=str)
        f.write("\n")
    return path


STOP_BATCH = {"error", "interrupted", "refusal", "cost_cap", "cost_unknown", "unparseable_tool_input"}


def run_batch(client, prompt, file_ids, settings, runs, max_cost_usd, names, prices, stamp,
              out_dir=RUNS_DIR, log=print, sleep=time.sleep):
    """The paid runs. Stops early on the cost cap, an error, or a run served by another model."""
    total, records = 0.0, []
    config = {**settings, "prompt": prompt, "sdk": anthropic.__version__}
    for k in range(1, runs + 1):
        if total >= max_cost_usd:
            log(f"Stopping before run {k}: total cost ${total:.2f} reached the cap ${max_cost_usd:.2f}")
            break
        log(f"Run {k}/{runs}")
        name = f"{stamp}_run{k}"
        base = {"config": {**config, "run": k}}

        def save_partial(record, name=name, base=base):
            save({**base, **record, "status": record["status"] or "in_progress"}, name, out_dir)

        record = solve_once(client, prompt, file_ids, settings, log=log, budget_usd=max_cost_usd - total,
                            on_response=save_partial, sleep=sleep)
        record = summarise({**base, **record}, names, prices)
        path = save(record, name, out_dir)
        records.append(record)
        cost = record["cost_usd"]
        total += cost if cost is not None else max_cost_usd  # an unknown cost counts as over the cap
        check = record["check"] or {}
        log(f"  status={record['status']}, served by {', '.join(record['models_served'])}, "
            f"items={check.get('items')}, price={check.get('actual_price')}, "
            f"cost={'unknown' if cost is None else f'${cost:.2f}'}, {record['seconds']:.0f} s; saved {path}")
        if record["status"] in STOP_BATCH:
            log(f"Stopping the batch: run {k} ended with status {record['status']} ({record['error']}).")
            break
        if record["models_served"] != [MODEL]:
            log(f"Stopping the batch: run {k} was served by {record['models_served']}, not only {MODEL}. "
                "Later runs could be routed to the fallback model for about an hour.")
            break
    log(f"Total cost: ${total:.2f}")
    return records


def upload_data(client):
    """Upload both data files; they expire on their own after a day and are also deleted after the runs."""
    ids = []
    for path in (ITEMS_PATH, PACKAGES_PATH):
        uploaded = client.files.upload(
            file=(path.name, path.read_bytes(), "application/json"),
            expires_in_seconds=FILE_LIFETIME_SECONDS,
        )
        ids.append(uploaded.id)
    return ids


NO_CREDENTIALS = ("No Claude API credentials found. Set ANTHROPIC_API_KEY in your environment or run "
                  "`ant auth login`; never paste the key into a file in this repository.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true", help="print the request; no API call")
    mode.add_argument("--smoke", action="store_true", help="cheap check of the API setup")
    mode.add_argument("--runs", type=int, help="number of paid blind runs")
    parser.add_argument("--max-cost-usd", type=float, default=10.0,
                        help="stop once the total cost reaches this, also within a run (default 10)")
    parser.add_argument("--code-execution-type", default=CODE_EXECUTION_TYPE)
    parser.add_argument("--no-strict", action="store_true", help="drop strict mode on submit_answer")
    args = parser.parse_args(argv)

    data = load()
    names, prices = data.names, data.prices
    settings = request_settings(args.code_execution_type, strict=not args.no_strict)
    prompt = build_prompt()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    if args.dry_run:
        print(json.dumps({**settings, "prompt": prompt, "files": [ITEMS_PATH.name, PACKAGES_PATH.name]}, indent=2))
        return

    client = anthropic.Anthropic()
    file_ids = []
    try:
        file_ids = upload_data(client)
        if args.smoke:
            smoke_settings = request_settings(args.code_execution_type, strict=not args.no_strict,
                                              effort="low", max_tokens=4_000)
            name = f"smoke_{stamp}"
            config = {**smoke_settings, "prompt": SMOKE_PROMPT, "sdk": anthropic.__version__}
            record = solve_once(client, SMOKE_PROMPT, file_ids, smoke_settings, budget_usd=1.0,
                                on_response=lambda r: save({"config": config, **r}, name))
            record = summarise({"config": config, **record}, names, prices)
            path = save(record, name)
            cost = record["cost_usd"]
            print(f"Smoke test: status={record['status']} ({record['error']}), "
                  f"served by {', '.join(record['models_served'])}, "
                  f"cost={'unknown' if cost is None else f'${cost:.4f}'}, "
                  f"notes={(record['answer'] or {}).get('notes')!r}; saved {path}")
            return
        run_batch(client, prompt, file_ids, settings, args.runs, args.max_cost_usd, names, prices, stamp)
    except TypeError as e:
        if "authentication" in str(e).lower():
            sys.exit(NO_CREDENTIALS)
        raise
    except anthropic.AuthenticationError:
        sys.exit("The API rejected the credentials (401). Check ANTHROPIC_API_KEY or your `ant` login.")
    except anthropic.PermissionDeniedError as e:
        sys.exit(f"Permission denied (403): {e.message}")
    except anthropic.NotFoundError as e:
        sys.exit(f"Not found (404), for example the model is not available to this account: {e.message}")
    except anthropic.BadRequestError as e:
        sys.exit(f"Bad request (400): {e.message}. If it names the code-execution tool, retry with "
                 "--code-execution-type code_execution_20260120; if it names strict, retry with --no-strict.")
    except anthropic.RateLimitError:
        sys.exit("Rate limited (429) after the SDK's retries. Wait and rerun.")
    except anthropic.APIStatusError as e:
        sys.exit(f"API error {e.status_code}: {e.message}")
    except anthropic.APIConnectionError:
        sys.exit("Network error: could not reach the API.")
    finally:
        for file_id in file_ids:
            try:
                client.files.delete(file_id)
            except anthropic.APIError:
                pass  # the files expire on their own after a day


if __name__ == "__main__":
    main()
