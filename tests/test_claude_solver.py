# AI-drafted (Claude Code, Claude Opus 5.5). Author review: see DECISIONS.md.
"""Tests for the Claude solver's own logic. No API calls: a fake client replays set responses."""
import json
from types import SimpleNamespace

import pytest

anthropic = pytest.importorskip("anthropic")  # only needed for the Claude solver (requirements-claude.txt)
import httpx2  # noqa: E402 - installed with anthropic

from claude_solver.run import (  # noqa: E402
    CODE_EXECUTION_TYPE,
    FALLBACK_BETA,
    MAX_RESUMES,
    MODEL,
    build_prompt,
    cost_usd,
    history_content,
    request_settings,
    run_batch,
    solve_once,
    submitted_answer,
    summarise,
    validate_answer,
)
from gift.data import ROOT, load  # noqa: E402


# --- A fake client ------------------------------------------------------------------------------

def block(type_, **fields):
    return SimpleNamespace(type=type_, **fields)


def message(stop_reason, content, container=None, output_tokens=100, model=MODEL, usage=None):
    usage = usage or {"input_tokens": 1000, "output_tokens": output_tokens}
    msg = SimpleNamespace(
        stop_reason=stop_reason,
        content=content,
        model=model,
        usage=SimpleNamespace(output_tokens=usage.get("output_tokens", 0)),
        container=SimpleNamespace(id=container) if container else None,
    )
    msg.to_dict = lambda: {
        "stop_reason": stop_reason,
        "model": model,
        "usage": usage,
        "content": [{"type": b.type} for b in content],
    }
    return msg


class FakeStream:
    def __init__(self, outcome):
        self.outcome = outcome
        self.request_id = "req_test"

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def __iter__(self):
        if isinstance(self.outcome, BaseException):
            raise self.outcome
        return iter(())

    def get_final_message(self):
        return self.outcome


class FakeClient:
    def __init__(self, outcomes):
        self.outcomes, self.requests = list(outcomes), []
        self.beta = SimpleNamespace(messages=SimpleNamespace(stream=self.stream))

    def stream(self, **request):
        self.requests.append({**request, "messages": [dict(m) for m in request["messages"]]})
        return FakeStream(self.outcomes.pop(0))


def submit(items=("A1",), price=98, notes=""):
    return block("tool_use", name="submit_answer", input={"items": list(items), "total_price": price, "notes": notes})


def answered(**kwargs):
    return message("tool_use", [submit()], **kwargs)


def run(outcomes, **kwargs):
    client = FakeClient(outcomes)
    record = solve_once(client, "prompt", ["file_1", "file_2"], request_settings(),
                        log=lambda *_: None, sleep=lambda _: None, **kwargs)
    return client, record


def server_error(status=500):
    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    return anthropic.InternalServerError("boom", response=httpx2.Response(status, request=request), body=None)


# --- The prompt and the request -----------------------------------------------------------------

def test_prompt_is_the_task_with_links_replaced():
    prompt = build_prompt()
    task = (ROOT / "task.md").read_text(encoding="utf-8")
    assert "drive.google.com" not in prompt
    assert "packages.json (attached)" in prompt and "items.json (attached)" in prompt
    assert "(mean=0, variance=2)" in prompt
    assert prompt.startswith(task.split("[packages.json]")[0])
    assert "submit_answer" in prompt


def test_prompt_gives_no_hints():
    prompt = build_prompt().lower()
    for hint in ["least squares", "regression", "knapsack", "uncertain", "probability",
                 "standard deviation", "confidence", "robust", "95%"]:
        assert hint not in prompt


def test_build_prompt_on_other_text():
    text = "See [data.json](https://drive.google.com/file/d/abc/view?usp=x) here."
    assert build_prompt(text).startswith("See data.json (attached) here.")


def test_request_settings():
    s = request_settings()
    assert s["model"] == MODEL == "claude-opus-5"
    assert s["thinking"] == {"type": "adaptive", "display": "summarized"}
    assert s["output_config"] == {"effort": "high"}
    assert s["cache_control"] == {"type": "ephemeral"}
    assert s["tools"][0] == {"type": CODE_EXECUTION_TYPE, "name": "code_execution"}
    submit_tool = s["tools"][1]
    assert submit_tool["strict"] is True and submit_tool["eager_input_streaming"] is True
    schema = submit_tool["input_schema"]
    assert schema["additionalProperties"] is False
    assert set(schema["required"]) == set(schema["properties"]) == {"items", "total_price", "notes"}
    assert s["betas"] == [FALLBACK_BETA] and s["fallbacks"] == "default"
    assert "temperature" not in s
    assert "strict" not in request_settings(strict=False)["tools"][1]


# --- Checking an answer -------------------------------------------------------------------------

@pytest.fixture(scope="module")
def data():
    return load()


def test_valid_answer(data):
    check = validate_answer({"items": ["A6", "A8"], "total_price": 163, "notes": ""}, data.names, data.prices)
    assert check["valid"] and check["problems"] == []
    assert check["items"] == ["A6", "A8"] and check["actual_price"] == 163


@pytest.mark.parametrize(
    "answer, valid, problem",
    [
        ({"items": ["A6", "Z9"], "total_price": 109}, False, "unknown items: Z9"),
        ({"items": ["A6", "A6"], "total_price": 218}, False, "more than once: A6"),
        ({"items": ["A6"], "total_price": 110}, True, "does not match"),
        ({"items": ["A6"], "total_price": "109"}, True, "not a number"),
        ({"items": "A6", "total_price": 109}, False, "not a list"),
    ],
)
def test_invalid_answers(data, answer, valid, problem):
    check = validate_answer(answer, data.names, data.prices)
    assert check["valid"] is valid
    assert any(problem in p for p in check["problems"])


# --- Cost ---------------------------------------------------------------------------------------

def test_cost():
    assert cost_usd({"input_tokens": 1_000_000, "output_tokens": 1_000_000}, MODEL) == pytest.approx(30.0)
    usage = {"input_tokens": 0, "output_tokens": 0,
             "cache_creation_input_tokens": 1_000_000, "cache_read_input_tokens": 1_000_000}
    assert cost_usd(usage, MODEL) == pytest.approx(6.75)
    # With fallbacks or server steps, the per-attempt usage is summed instead of the top level.
    iterations = {"input_tokens": 5, "output_tokens": 5,
                  "iterations": [{"model": MODEL, "input_tokens": 1_000_000},
                                 {"type": "fallback_message", "model": "claude-opus-4-8", "output_tokens": 1_000_000}]}
    assert cost_usd(iterations, MODEL) == pytest.approx(30.0)
    assert cost_usd({"input_tokens": 1}, "some-unknown-model") is None


# --- The loop -----------------------------------------------------------------------------------

def test_first_request_carries_prompt_and_files():
    client, record = run([answered()])
    first = client.requests[0]["messages"][0]["content"]
    assert first[0] == {"type": "text", "text": "prompt"}
    assert first[1:] == [{"type": "container_upload", "file_id": "file_1"},
                         {"type": "container_upload", "file_id": "file_2"}]
    assert "container" not in client.requests[0]
    assert record["status"] == "answered" and record["answer"]["items"] == ["A1"]
    assert record["responses"][0]["request_id"] == "req_test"


def test_pause_turn_is_resumed_in_the_same_container():
    paused = message("pause_turn", [block("server_tool_use", id="s1")], container="c1")
    client, record = run([paused, answered(container="c1")])
    assert record["status"] == "answered" and record["pause_resumes"] == 1
    second = client.requests[1]
    assert second["container"] == "c1"
    assert second["messages"][-1] == {"role": "assistant", "content": paused.content}  # no "continue" message


def test_repeated_pauses_are_merged_into_one_assistant_turn():
    p1 = message("pause_turn", [block("text", text="a")], container="c1")
    p2 = message("pause_turn", [block("text", text="b")], container="c1")
    client, record = run([p1, p2, answered()])
    third = client.requests[2]["messages"]
    assert [m["role"] for m in third] == ["user", "assistant"]
    assert third[1]["content"] == p1.content + p2.content


def test_too_many_pauses():
    paused = [message("pause_turn", [block("text", text="x")]) for _ in range(MAX_RESUMES + 1)]
    _, record = run(paused)
    assert record["status"] == "too_many_pauses"


def test_one_reminder_when_no_answer_is_submitted():
    client, record = run([message("end_turn", [block("text", text="done")]), answered()])
    assert record["status"] == "answered" and record["reminders"] == 1
    assert client.requests[1]["messages"][-1]["role"] == "user"
    _, record = run([message("end_turn", []), message("end_turn", [])])
    assert record["status"] == "no_answer"


def test_refusal_and_truncation_stop_the_run():
    client, record = run([message("refusal", [])])
    assert record["status"] == "refusal" and len(client.requests) == 1
    _, record = run([message("max_tokens", [submit()])])
    assert record["status"] == "max_tokens" and record["answer"] is None


def test_unparseable_tool_input_is_retried_then_given_up():
    _, record = run([ValueError("bad json"), answered()])
    assert record["status"] == "answered" and record["json_retries"] == 1
    _, record = run([ValueError("bad json")] * 3)
    assert record["status"] == "unparseable_tool_input"


def test_a_failure_part_way_keeps_the_paid_responses():
    paused = message("pause_turn", [block("text", text="x")])
    _, record = run([paused, RuntimeError("stream broke")])
    assert record["status"] == "error" and "stream broke" in record["error"]
    assert len(record["responses"]) == 1
    _, record = run([paused, KeyboardInterrupt()])
    assert record["status"] == "interrupted" and len(record["responses"]) == 1


def test_transient_server_errors_are_retried():
    _, record = run([server_error(), answered()])
    assert record["status"] == "answered" and record["transient_retries"] == 1
    _, record = run([server_error()] * 3)
    assert record["status"] == "error" and "InternalServerError" in record["error"]


def test_every_response_is_reported_for_saving():
    seen = []
    run([message("pause_turn", [block("text", text="x")]), answered()],
        on_response=lambda r: seen.append(len(r["responses"])))
    assert seen == [1, 2]


def test_cost_cap_is_checked_within_a_run():
    expensive = {"input_tokens": 1_000_000, "output_tokens": 0}  # $5
    _, record = run([message("pause_turn", [block("text", text="x")], usage=expensive)], budget_usd=4.0)
    assert record["status"] == "cost_cap"
    _, record = run([message("pause_turn", [block("text", text="x")], model="unknown-model")])
    assert record["status"] == "cost_unknown"


# --- Fallbacks ----------------------------------------------------------------------------------

def test_history_after_a_fallback_part_way():
    content = [
        block("thinking", thinking=""),
        block("server_tool_use", id="s0"),
        block("bash_code_execution_tool_result", tool_use_id="s0"),
        block("server_tool_use", id="s1"),  # unpaired: cut off by the refusal
        block("text", text="partial"),
        block("fallback"),
        block("server_tool_use", id="s2"),
        block("bash_code_execution_tool_result", tool_use_id="s2"),
        block("thinking", thinking=""),
    ]
    kept = [b.type if b.type != "server_tool_use" else b.id for b in history_content(content)]
    assert kept == ["s0", "bash_code_execution_tool_result", "text", "fallback", "s2",
                    "bash_code_execution_tool_result", "thinking"]
    assert history_content([block("thinking", thinking=""), block("text", text="t")])[0].type == "thinking"


def test_answer_only_from_the_model_that_finished():
    declined = block("tool_use", name="submit_answer", input={"items": ["A6", "A8"], "total_price": 0, "notes": ""})
    assert submitted_answer(message("end_turn", [declined, block("fallback"), block("text", text="t")])) is None
    assert submitted_answer(message("tool_use", [declined, block("fallback"), block("text", text="t")])) is None
    assert submitted_answer(message("end_turn", [submit()])) is None
    after = message("tool_use", [declined, block("fallback"), submit(items=("A9",))])
    assert submitted_answer(after)["items"] == ["A9"]


def test_summary_detects_fallbacks_without_a_fallback_block(data):
    record = {
        "answer": {"items": ["A6"], "total_price": 109, "notes": ""},
        "responses": [
            {"model": MODEL, "content": [{"type": "server_tool_use"}],
             "usage": {"input_tokens": 1, "output_tokens": 1,
                       "iterations": [{"type": "message", "model": MODEL, "input_tokens": 1_000_000},
                                      {"type": "fallback_message", "model": "claude-opus-4-8",
                                       "output_tokens": 1_000_000}]}},
        ],
    }
    s = summarise(record, data.names, data.prices)
    assert s["fallback_used"]
    assert s["models_served"] == ["claude-opus-4-8", MODEL]
    assert s["tokens"]["input_tokens"] == 1_000_000 and s["tokens"]["output_tokens"] == 1_000_000
    assert s["cost_usd"] == pytest.approx(30.0)
    assert s["code_runs"] == 1 and s["check"]["valid"]


# --- The batch ----------------------------------------------------------------------------------

def batch(outcomes, tmp_path, runs=3, max_cost_usd=10.0):
    data = load()
    logs = []
    records = run_batch(FakeClient(outcomes), "prompt", ["f1"], request_settings(), runs, max_cost_usd,
                        data.names, data.prices, "test", out_dir=tmp_path, log=logs.append, sleep=lambda _: None)
    return records, logs


def test_batch_stops_when_a_run_is_served_by_another_model(tmp_path):
    records, logs = batch([answered(model="claude-opus-4-8"), answered(), answered()], tmp_path)
    assert len(records) == 1
    assert any("served by" in line and "Stopping" in line for line in logs)


def test_batch_cost_cap(tmp_path):
    six_dollars = {"input_tokens": 1_200_000, "output_tokens": 0}
    records, logs = batch([answered(usage=six_dollars)] * 3, tmp_path, runs=3, max_cost_usd=10.0)
    assert len(records) == 2
    assert any("reached the cap" in line for line in logs)


def test_batch_saves_a_failed_run_and_stops(tmp_path):
    records, _ = batch([message("pause_turn", [block("text", text="x")]), RuntimeError("boom"), answered()],
                       tmp_path)
    assert len(records) == 1 and records[0]["status"] == "error"
    saved = json.loads((tmp_path / "test_run1.json").read_text(encoding="utf-8"))
    assert saved["status"] == "error" and len(saved["responses"]) == 1
