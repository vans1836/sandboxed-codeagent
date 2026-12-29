"""Contract tests for ClaudeClient: the exact HTTP request it sends, and parsing of real-shaped
responses, using a mock transport (no network, no API key, no cost)."""
import json

import anthropic
import httpx2

from codeagent.config import ModelConfig
from codeagent.llm import ClaudeClient, Usage
from codeagent.tools import TOOLS


def sse(*events) -> bytes:
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events).encode()


STREAM = sse(
    {"type": "message_start", "message": {
        "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-opus-5-5", "content": [],
        "stop_reason": None, "stop_sequence": None,
        "usage": {"input_tokens": 1200, "output_tokens": 1, "cache_creation_input_tokens": 3000,
                  "cache_read_input_tokens": 9000}}},
    {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
    {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Let me look around."}},
    {"type": "content_block_stop", "index": 0},
    {"type": "content_block_start", "index": 1,
     "content_block": {"type": "tool_use", "id": "toolu_1", "name": "bash", "input": {}}},
    {"type": "content_block_delta", "index": 1,
     "delta": {"type": "input_json_delta", "partial_json": "{\"command\": \"ls -la\"}"}},
    {"type": "content_block_stop", "index": 1},
    {"type": "message_delta", "delta": {"stop_reason": "tool_use", "stop_sequence": None},
     "usage": {"output_tokens": 45}},
    {"type": "message_stop"},
)

REFLECTION = {
    "id": "msg_2", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
    "content": [{"type": "text", "text": json.dumps(
        {"root_cause": "off-by-one", "strategy": "use <=", "avoid": ["editing tests"]})}],
    "stop_reason": "end_turn", "stop_sequence": None, "usage": {"input_tokens": 50, "output_tokens": 30},
}


def client_with(handler) -> ClaudeClient:
    http = anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(handler))
    sdk = anthropic.Anthropic(api_key="test-key", http_client=http, max_retries=0)
    return ClaudeClient(ModelConfig(), client=sdk)


def test_agent_turn_request_and_streamed_response():
    seen = {}

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen["body"] = json.loads(request.content)
        seen["beta"] = request.headers.get("anthropic-beta", "")
        return httpx2.Response(200, headers={"content-type": "text/event-stream"}, content=STREAM)

    events = []
    message = client_with(handler).agent_turn(
        system="sys", messages=[{"role": "user", "content": "hi"}], tools=TOOLS, on_event=events.append)

    body = seen["body"]
    assert body["model"] == "claude-opus-5-5" and body["stream"] is True
    assert body["thinking"] == {"type": "adaptive", "display": "summarized"}
    assert body["output_config"] == {"effort": "high"}
    assert body["cache_control"] == {"type": "ephemeral"}
    assert body["fallbacks"] == "default"
    assert "server-side-fallback-2026-07-01" in seen["beta"]
    assert [t["type"] for t in body["tools"]] == ["bash_20250124", "text_editor_20250728"]
    assert "input_schema" not in body["tools"][0]  # Anthropic-defined tools are schema-less

    assert message.stop_reason == "tool_use"
    tool_use = [b for b in message.content if b.type == "tool_use"][0]
    assert (tool_use.name, tool_use.input) == ("bash", {"command": "ls -la"})
    assert any(getattr(e, "type", None) == "text" for e in events)  # live streaming reached the console
    u = Usage.from_api(message.usage)
    assert (u.input_tokens, u.output_tokens, u.cache_write_tokens, u.cache_read_tokens) == (1200, 45, 3000, 9000)


def test_reflection_uses_structured_outputs_and_low_effort():
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        return httpx2.Response(200, json=REFLECTION)

    reflection, _ = client_with(handler).reflect("why did it fail?")
    oc = seen["body"]["output_config"]
    assert oc["effort"] == "low"
    assert oc["format"]["type"] == "json_schema"
    assert set(oc["format"]["schema"]["required"]) == {"root_cause", "strategy", "avoid"}
    assert reflection.root_cause == "off-by-one" and reflection.avoid == ["editing tests"]


def test_cost_estimate():
    u = Usage(input_tokens=1_000_000, output_tokens=100_000, cache_read_tokens=1_000_000)
    assert round(u.cost_usd("claude-opus-5-5"), 2) == 4.00 + 2.00 + 0.20


SPEC_JSON = {"title": "To-do", "summary": "A CLI.", "assumptions": [],
             "requirements": [{"id": "R1", "description": "adds tasks", "how_to_check": "test"}]}
REVIEW_JSON = {"requirements": [{"id": "R1", "met": True, "evidence": "test passes"}], "problems": [], "approved": True}


def _parsed_response(payload):
    return {"id": "msg_3", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
            "content": [{"type": "text", "text": json.dumps(payload)}], "stop_reason": "end_turn",
            "stop_sequence": None, "usage": {"input_tokens": 10, "output_tokens": 10}}


def test_planner_and_reviewer_use_structured_outputs_and_the_reviewer_gets_images():
    bodies = []

    def handler(request):
        bodies.append(json.loads(request.content))
        return httpx2.Response(200, json=_parsed_response(SPEC_JSON if len(bodies) == 1 else REVIEW_JSON))

    client = client_with(handler)
    spec, _ = client.plan("build a to-do app")
    image = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo="}}
    review, _ = client.review([{"type": "text", "text": "evidence"}, image])

    plan_body, review_body = bodies
    assert plan_body["output_config"]["effort"] == "medium"
    assert set(plan_body["output_config"]["format"]["schema"]["required"]) >= {"title", "requirements"}
    assert spec.requirements[0].id == "R1"
    assert review_body["messages"][0]["content"][1] == image  # the chart reaches the reviewer as an image
    assert set(review_body["output_config"]["format"]["schema"]["required"]) == {"requirements", "problems", "approved"}
    assert review.approved and review.requirements[0].met


def test_submit_tool_streams_its_input_eagerly():
    from codeagent.build_mode import SUBMIT_TOOL

    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        return httpx2.Response(200, headers={"content-type": "text/event-stream"}, content=STREAM)

    client_with(handler).agent_turn(system="sys", messages=[{"role": "user", "content": "hi"}],
                                    tools=TOOLS + [SUBMIT_TOOL])
    submit_tool = seen["body"]["tools"][2]
    assert submit_tool["name"] == "submit_result" and submit_tool["eager_input_streaming"] is True
    assert submit_tool["input_schema"]["required"] == ["test_command", "run_command", "outputs", "summary"]
