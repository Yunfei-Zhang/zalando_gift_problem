# AI-drafted (Claude Code, Claude Opus 5.5). Author review: see DECISIONS.md.
"""The Claude solver through the real Claude SDK, against a fake HTTP server (no network, no key).

The fake server replays scripted streaming responses, so these tests check what the SDK really
sends: the beta endpoint and header, the request fields, the sandbox id on resume, the request id,
and the history after a fallback part-way through a response.
"""
import json

import pytest

anthropic = pytest.importorskip("anthropic")
import httpx2  # noqa: E402

from claude_solver.run import request_settings, solve_once  # noqa: E402


def sse(events):
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events).encode()


def message_start(model="claude-opus-5"):
    return {"type": "message_start", "message": {
        "id": "msg_x", "type": "message", "role": "assistant", "model": model, "content": [],
        "stop_reason": None, "stop_sequence": None, "container": None,
        "usage": {"input_tokens": 1000, "output_tokens": 1,
                  "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}}}


def block(i, content_block, deltas=()):
    events = [{"type": "content_block_start", "index": i, "content_block": content_block}]
    events += [{"type": "content_block_delta", "index": i, "delta": d} for d in deltas]
    return events + [{"type": "content_block_stop", "index": i}]


def thinking(i):
    return block(i, {"type": "thinking", "thinking": "", "signature": ""},
                 [{"type": "signature_delta", "signature": "sig_abc"}])


def code_call(i, uid):
    return block(i, {"type": "server_tool_use", "id": uid, "name": "bash_code_execution", "input": {}},
                 [{"type": "input_json_delta", "partial_json": '{"command": "ls"}'}])


def code_result(i, uid):
    return block(i, {"type": "bash_code_execution_tool_result", "tool_use_id": uid,
                     "content": {"type": "bash_code_execution_result", "stdout": "items.json\n", "stderr": "",
                                 "return_code": 0, "content": []}})


def text(i, t="hello"):
    return block(i, {"type": "text", "text": ""}, [{"type": "text_delta", "text": t}])


def submit(i):
    return block(i, {"type": "tool_use", "id": "toolu_1", "name": "submit_answer", "input": {}},
                 [{"type": "input_json_delta", "partial_json": '{"items": ["A6"], "total_price": 109, "notes": "n"}'}])


def fallback(i):
    return block(i, {"type": "fallback", "from": {"model": "claude-opus-5"}, "to": {"model": "claude-opus-4-8"}})


def end(stop_reason):
    delta = {"stop_reason": stop_reason, "stop_sequence": None,
             "container": {"id": "cntr_1", "expires_at": "2026-09-25T12:00:00Z"}}
    return [{"type": "message_delta", "delta": delta, "usage": {"output_tokens": 50}}, {"type": "message_stop"}]


def run(responses):
    requests, scripted = [], list(responses)

    def handler(request):
        requests.append({"url": str(request.url), "headers": dict(request.headers),
                         "body": json.loads(request.content)})
        return httpx2.Response(200, content=sse(scripted.pop(0)),
                               headers={"content-type": "text/event-stream", "request-id": "req_123"})

    client = anthropic.Anthropic(api_key="test", base_url="http://fake.local", max_retries=0,
                                 http_client=anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(handler)))
    record = solve_once(client, "prompt", ["file_1", "file_2"], request_settings(), log=lambda *_: None)
    return requests, record


def test_pause_then_answer_through_the_sdk():
    first = [message_start()] + thinking(0) + code_call(1, "s1") + code_result(2, "s1") + end("pause_turn")
    second = [message_start()] + text(0, "done") + submit(1) + end("tool_use")
    requests, record = run([first, second])

    assert record["status"] == "answered" and record["answer"]["items"] == ["A6"]
    assert [r["request_id"] for r in record["responses"]] == ["req_123", "req_123"]
    r1, r2 = requests
    assert "beta=true" in r1["url"]
    assert "server-side-fallback-2026-07-01" in r1["headers"]["anthropic-beta"]
    body = r1["body"]
    assert body["model"] == "claude-opus-5" and body["fallbacks"] == "default" and body["stream"] is True
    assert body["thinking"] == {"type": "adaptive", "display": "summarized"}
    assert body["cache_control"] == {"type": "ephemeral"}
    assert body["messages"][0]["content"][1] == {"type": "container_upload", "file_id": "file_1"}
    assert "container" not in body
    # The resume goes to the same sandbox and echoes the paused turn, thinking signature included.
    assert r2["body"]["container"] == "cntr_1"
    echoed = r2["body"]["messages"][-1]
    assert echoed["role"] == "assistant"
    assert [b["type"] for b in echoed["content"]] == ["thinking", "server_tool_use", "bash_code_execution_tool_result"]
    assert echoed["content"][0]["signature"] == "sig_abc"
    json.dumps(record, default=str)  # the record can be saved


def test_history_after_a_fallback_through_the_sdk():
    first = ([message_start()] + thinking(0) + code_call(1, "s1") + fallback(2) + text(3, "continuing")
             + end("pause_turn"))
    second = [message_start("claude-opus-4-8")] + submit(0) + end("tool_use")
    requests, record = run([first, second])

    assert record["status"] == "answered"
    echoed = requests[1]["body"]["messages"][-1]["content"]
    # The declined model's thinking and its unpaired code call are left out.
    assert [b["type"] for b in echoed] == ["fallback", "text"]
