import json
import time

import pytest
from conftest import MODULE, SECRET, Hermes, telegram


def seconds(span):
    from datetime import datetime

    start, end = (datetime.fromisoformat(span[key]) for key in ("start_time", "end_time"))
    return (end - start).total_seconds()


def test_a_turn_with_a_tool(hermes, mcpd):
    with hermes() as agent:
        first = agent.request(1, at=100.0)
        agent.answer(first, content="", finish_reason="tool_calls", first_chunk_at=100.25)
        agent.tool_done(agent.tool(path="a.txt"), result='{"content": "hello"}')
        agent.answer(agent.request(2, at=102.0))
        agent.fire(
            "post_llm_call",
            session_id="s1",
            turn_id="t1",
            model="stub-1",
            platform="cli",
            user_message="Where is my order?",
            assistant_response="On its way.",
            conversation_history=[],
        )
        agent.end()
    root = mcpd.one("hermes")
    assert root["is_root"]
    assert (root["kind"], root["status"]) == ("agent_run", "ok")
    assert (root["input"], root["output"]) == ("Where is my order?", "On its way.")
    assert root["start_time"] == "1970-01-01T00:01:40.000000Z"
    assert root["tags"] == ["cli"]
    assert root["correlation"] == {
        "project": "default",
        "service_name": "hermes-agent",
        "service_version": "1.1.2",
        "session_id": "s1",
        "thread_id": "s1",
        "run_id": "t1",
    }
    calls = mcpd.named("model_call")
    assert len(calls) == 2
    for call in calls:
        assert call["parent_span_id"] == root["span_id"]
        assert call["trace_id"] == root["trace_id"]
        assert (call["provider"], call["model"], seconds(call)) == ("custom", "stub-1", 1.0)
        assert call["usage"] == {
            "input_tokens": 1000,
            "output_tokens": 40,
            "total_tokens": 1040,
            "input_details": {"text": 400, "cache_read": 600, "cache_write": 0},
            "output_details": {"text": 32, "reasoning": 8},
        }
    early = min(calls, key=lambda call: call["start_time"])
    assert early["attributes"]["mcpd.time_to_first_token_ms"] == 250.0
    assert early["attributes"]["gen_ai.response.finish_reasons"] == ["tool_calls"]
    tool = mcpd.one("read_file")
    assert (tool["kind"], tool["status"], tool["parent_span_id"]) == ("tool_call", "ok", root["span_id"])
    assert (tool["input"], tool["output"]) == ({"path": "a.txt"}, {"content": "hello"})


def test_the_answer_has_the_shape_of_a_chat_message(hermes, mcpd):
    function = {"name": "read_file", "arguments": "{}"}
    call = {"id": "c1", "type": "function", "function": function}
    with hermes() as agent:
        extra = {"name": "read_file", "arguments": "{}"}
        message = {"content": None, "tool_calls": [{**call, **extra}], "provider_data": {"x": 1}}
        agent.answer(agent.request(1), assistant_message=message)
        agent.answer(agent.request(2), assistant_message={"content": ""})
        agent.end()
    outputs = [span.get("output") for span in mcpd.named("model_call")]
    assert outputs == [{"role": "assistant", "tool_calls": [call]}, None]


def test_parallel_tools_and_failures(hermes, mcpd):
    with hermes() as agent:
        agent.answer(agent.request())
        a, b = agent.tool("terminal", "a"), agent.tool("mcp__github__search", "b")
        agent.tool_done(b, status="error", error_type="tool_error", error_message="rate limited")
        agent.tool_done(a, status="timeout", error_message="60 s")
        blocked = {**a, "tool_call_id": "c", "tool_name": "write_file"}
        agent.tool_done(blocked, status="blocked", error_type="tool_policy_block", error_message="not here")
        agent.end()
    failed = mcpd.one("mcp__github__search")
    assert (failed["kind"], failed["status"]) == ("mcp_tool_call", "error")
    assert failed["attributes"]["mcp.server.name"] == "github"
    assert failed["error"] == {"kind": "tool_error", "message": "rate limited"}
    assert mcpd.one("terminal")["error"] == {"kind": "timeout", "message": "60 s"}
    assert mcpd.one("write_file")["error"] == {"kind": "blocked", "message": "not here"}
    assert mcpd.one("hermes")["status"] == "ok"


def test_a_retry_and_a_failed_turn(hermes, mcpd):
    with hermes() as agent:
        for attempt in range(2):
            fields = agent.request(1, at=100.0 + attempt)
            agent.fire(
                "api_request_error",
                **fields,
                ended_at=100.5 + attempt,
                api_duration=0.5,
                status_code=503,
                retry_count=attempt,
                retryable=True,
                reason="overloaded",
                error={"type": "InternalServerError", "message": f"busy {SECRET}"},
            )
        agent.end(completed=False, failed=True, failure_class="overloaded", turn_exit_reason="retries")
    calls = mcpd.named("model_call")
    assert [call["status"] for call in calls] == ["error", "error"]
    assert calls[0]["error"] == {
        "kind": "InternalServerError",
        "message": "busy [REDACTED]",
        "retryable": True,
    }
    root = mcpd.one("hermes")
    assert root["status"] == "error"
    assert root["error"] == {"kind": "overloaded", "message": "busy [REDACTED]"}


@pytest.mark.parametrize("named", [True, False])
def test_an_interrupted_turn(hermes, mcpd, named):
    with hermes() as agent:
        agent.answer(agent.request(1))
        agent.tool("terminal")
        agent.request(2)
        agent.end(
            completed=False,
            interrupted=True,
            turn_exit_reason="interrupted",
            **({} if named else {"turn_id": None}),
        )
    assert mcpd.one("hermes")["status"] == "cancelled"
    assert mcpd.one("terminal")["status"] == "cancelled"
    assert {call["status"] for call in mcpd.named("model_call")} == {"ok", "cancelled"}
    assert all("end_time" in span for span in mcpd.spans.values())


def test_a_late_event_opens_no_turn_again(hermes, mcpd):
    with hermes() as agent:
        agent.end(turn="t0", completed=False, interrupted=True)
        agent.request(turn="t0")
        late = agent.request(1)
        agent.end(completed=False, interrupted=True)
        agent.answer(late)
        agent.request(2)
    (root,) = mcpd.named("hermes")
    assert root["status"] == "cancelled"
    assert mcpd.one("model_call")["status"] == "cancelled"


def test_a_sub_agent_goes_under_the_tool_call_that_asked_for_it(hermes, mcpd):
    with hermes() as agent:
        agent.answer(agent.request())
        calls = [agent.tool("delegate_task", name, goal=f"read {name}") for name in "ab"]
        for name in "ab":
            agent.fire(
                "subagent_start",
                parent_session_id="s1",
                parent_turn_id="t1",
                child_session_id=f"child-{name}",
                child_subagent_id=f"sa-{name}",
                child_role="leaf",
                child_goal=f"read {name}",
            )
            child = {"turn": f"turn-{name}", "session": f"child-{name}"}
            agent.answer(agent.request(**child))
            agent.tool_done(agent.tool(**child))
            agent.end(**child)
        for call in calls:
            agent.tool_done(call)
        agent.end()
    asked = {span["span_id"]: span["input"]["goal"] for span in mcpd.named("delegate_task")}
    children = mcpd.named("subagent")
    assert {asked[child["parent_span_id"]]: child["input"] for child in children} == {
        "read a": "read a",
        "read b": "read b",
    }
    assert len({span["trace_id"] for span in mcpd.spans.values()}) == 1
    assert {span["correlation"]["thread_id"] for span in mcpd.spans.values()} == {"s1"}
    assert {child["attributes"]["hermes.session"] for child in children} == {"child-a", "child-b"}
    assert not any(child["is_root"] for child in children)


def test_side_tasks_and_a_shortened_conversation(hermes, mcpd):
    side = {
        "session_id": "s1",
        "turn_id": "t1",
        "api_request_id": "aux-1",
        "model": "small",
        "provider": "custom",
        "api_call_count": 1,
        "started_at": 99.0,
        "aux_task": "compression",
        "retry_count": 0,
        "streaming": False,
        "message_count": 1,
    }
    done = {"ended_at": 99.5, "api_duration": 0.5}
    done |= {"assistant_content_chars": 2, "assistant_tool_call_count": 0}
    ask = {
        "request_messages": [{"role": "user", "content": "Shorten this"}],
        "tool_count": 0,
        "approx_input_tokens": 1,
        "request_char_count": 1,
    }
    with hermes() as agent:
        agent.fire("pre_auxiliary_call", **side, **ask)
        reply = {"assistant_message": {"role": "assistant", "content": "ok"}}
        agent.fire("post_auxiliary_call", **side, **done, response=reply, usage={"input_tokens": 5})
        agent.answer(agent.request())
        agent.fire("post_compaction", session_id="s2", old_session_id="s1", kind="summarize", before_tokens=9)
        agent.end(session="s2", conversation_id="s1")
        agent.answer(agent.request(turn="t2", session="s2"))
        agent.end(turn="t2", session="s2", conversation_id=None)
        title = {**side, "aux_task": "title_generation", "turn_id": None, "api_request_id": "aux-2"}
        agent.fire("pre_auxiliary_call", **title, **ask)
        agent.fire("post_auxiliary_call", **title, **done, error="no route", error_type="NotFound")
    first, second = sorted(mcpd.named("hermes"), key=lambda span: span["correlation"]["run_id"])
    summary = mcpd.one("compression")
    assert summary["parent_span_id"] == first["span_id"]
    assert summary["output"] == {"role": "assistant", "content": "ok"}
    assert summary["usage"]["input_tokens"] == 5
    event = mcpd.one("compaction")
    assert event["is_event"]
    assert event["attributes"]["hermes.tokens_before"] == 9
    assert first["correlation"]["thread_id"] == second["correlation"]["thread_id"] == "s1"
    alone = mcpd.one("title_generation")
    assert alone["is_root"]
    assert alone["error"] == {"kind": "NotFound", "message": "no route"}


def test_a_messaging_chat_keeps_its_people_out(hermes, mcpd):
    system = (
        "You are Hermes.\n\n## Current Session Context\n\n**Source:** Telegram (DM with Mia)\n"
        '**User:** "Mia"\n**Home Channels**\n  - signal: "Mum" (ID: "+491600000000")\n\n'
        '*For explicit targeting, use `"platform:chat_id"` format.*\n\n## Memory\nLikes tea.'
    )
    history = [
        {"role": "system", "content": system},
        {"role": "user", "content": "[Mia] call me at 4915199999999"},
        {"role": "user", "content": [{"type": "text", "text": "[Ben] hi"}, {"type": "text", "text": "x"}]},
    ]
    with hermes(session=telegram("group")) as agent:
        agent.answer(agent.request(messages=history, user_message="[Mia] call me at 4915199999999"))
        agent.tool_done(agent.tool("send_message", to="telegram:+4915112345678"))
        agent.end()
    text = json.dumps(list(mcpd.spans.values()))
    for private in ("Mia", "Ben", "Mum", "15112345678", "15199999999", "1600000000"):
        assert private not in text, private
    prompt = mcpd.one("model_call")["input"][0]["content"]
    assert prompt.startswith("You are Hermes.")
    assert prompt.endswith("## Memory\nLikes tea.")
    root = mcpd.one("hermes")
    assert root["correlation"]["user_id"].startswith("user_")
    assert root["correlation"]["user_id"] in root["input"]
    assert root["attributes"]["hermes.chat_type"] == "group"


def test_the_stand_ins_stay_the_same(tmp_path):
    privacy = __import__("mcpd_hermes.privacy", fromlist=["privacy"])
    first = privacy.create_alias(tmp_path / "data", pytest.fail)("user", "49")
    assert privacy.create_alias(tmp_path / "data", pytest.fail)("user", "49") == first
    assert privacy.create_alias(tmp_path / "other", pytest.fail)("user", "49") != first
    assert (tmp_path / "data" / "alias.key").stat().st_mode & 0o777 == 0o600


def test_content_off(hermes, mcpd):
    with hermes(content=False) as agent:
        fields = agent.request()
        agent.answer(fields, content="private answer")
        call = agent.tool(path="private.txt")
        agent.tool_done(call, status="error", error_type="tool_error", error_message="private.txt")
        agent.end()
    text = json.dumps(list(mcpd.spans.values()))
    assert "private" not in text
    assert "order" not in text
    assert mcpd.one("read_file")["error"] == {"kind": "tool_error", "message": "tool_error"}
    assert mcpd.one("model_call")["usage"]["output_tokens"] == 40


def test_the_price_of_hermes(hermes, mcpd):
    prices = {
        1: ({"amount_usd": 0.0042, "status": "estimated", "label": "~$0.0042"}, 0.0042),
        2: ({"amount_usd": None, "status": "included", "label": "included"}, 0.0),
        3: ({"amount_usd": None, "status": "unknown", "label": "n/a"}, None),
    }
    with hermes() as agent:
        for call, (cost, _) in prices.items():
            agent.answer(agent.request(call, at=100.0 + call), cost=cost)
        agent.end()
    calls = sorted(mcpd.named("model_call"), key=lambda span: span["start_time"])
    assert [call.get("cost", {}).get("total_cost") for call in calls] == [want for _, want in prices.values()]


def test_long_histories_lose_their_oldest_messages(hermes, mcpd):
    messages = [{"role": "system", "content": "rules"}]
    messages += [{"role": "user", "content": f"{number} " + "x" * 50_000} for number in range(20)]
    messages += [{"role": "user", "content": "data:image/png;base64," + "A" * 400_000}]
    with hermes() as agent:
        agent.answer(agent.request(messages=messages))
        agent.end()
    call = mcpd.one("model_call")
    left_out = call["attributes"]["hermes.messages_left_out"]
    assert left_out + len(call["input"]) == len(messages)
    assert call["input"][0]["content"] == "rules"
    assert call["input"][-2]["content"].startswith("19 ")
    assert len(json.dumps(call["input"])) < 300_000


def test_work_of_a_fork_is_not_part_of_the_conversation(hermes, mcpd):
    from hermes_sdk.testing import FakeSession

    with hermes(session=FakeSession(session_id="s1", fork_origin="background_review")) as agent:
        agent.answer(agent.request())
        agent.tool_done(agent.tool("memory"))
    root = mcpd.one("background_review")
    assert "thread_id" not in root["correlation"]
    assert root["status"] == "ok"
    assert "input" not in root


def test_two_sessions_at_once(hermes, mcpd):
    with hermes() as agent:
        pairs = [("t1", "s1"), ("t2", "s2")]
        open_calls = [agent.request(turn=turn, session=session) for turn, session in pairs]
        for call in reversed(open_calls):
            agent.answer(call)
        for turn, session in pairs:
            agent.end(turn=turn, session=session)
    roots = mcpd.named("hermes")
    assert {root["correlation"]["thread_id"] for root in roots} == {"s1", "s2"}
    assert len({root["trace_id"] for root in roots}) == 2
    for call in mcpd.named("model_call"):
        (root,) = [root for root in roots if root["trace_id"] == call["trace_id"]]
        assert call["correlation"]["run_id"] == root["correlation"]["run_id"]


def test_settings_win_over_variables(mcpd):
    secrets = {"MCPD_ENDPOINT": "http://127.0.0.1:1", "MCPD_API_KEY": "key-1", "MCPD_PROJECT": "from-env"}
    with Hermes(mcpd.url, secrets=secrets, project="shop") as agent:
        agent.answer(agent.request())
        agent.end()
    assert mcpd.one("hermes")["correlation"]["project"] == "shop"
    assert set(mcpd.keys) == {"Bearer key-1"}


def test_the_check_command(mcpd):
    with Hermes(mcpd.url) as agent:
        good = agent.host.run_command("mcpd check")
        mcpd.status = 401
        bad = agent.host.run_command("mcpd check")
    assert (good.status, bad.status) == (0, 1)
    assert "the project default, with prompts" in good.text
    assert "MCPD_API_KEY" in bad.text


def test_the_check_command_with_a_key(mcpd):
    with Hermes(mcpd.url, secrets={"MCPD_API_KEY": "key-1"}) as agent:
        assert "the project of the key" in agent.host.run_command("mcpd check").text
    with Hermes(mcpd.url, secrets={"MCPD_API_KEY": "key-1"}, project="shop") as agent:
        assert "the project shop" in agent.host.run_command("mcpd check").text


def test_hooks_return_at_once_when_mcpd_is_slow(hermes, mcpd):
    with hermes() as agent, mcpd.changed:  # mcpd cannot answer while the test holds this
        started = time.monotonic()
        for call in range(200):
            agent.answer(agent.request(call))
        assert time.monotonic() - started < 2
        agent.end()
    assert MODULE._recordings == {}
