import json
import os
import time

import pytest
from conftest import call, until
from stubs import Refusing, Telegram


def end(span):
    return span["end_time"]


def test_one_shot_with_two_files(hermes):
    agent = hermes()
    assert "Done with 2 results." in agent.cli("-z", "case:parallel read both files")
    (run,) = agent.runs()
    root = run.root
    assert (root["name"], root["status"]) == ("hermes", "ok")
    assert root["input"] == "case:parallel read both files"
    assert root["output"] == "Done with 2 results."
    assert root["correlation"]["thread_id"] == root["correlation"]["session_id"]
    first, second = sorted(run.named("model_call"), key=end)
    assert first["model"] == "stub-1"
    assert first["usage"]["input_tokens"] == 1000
    assert first["usage"]["input_details"]["cache_read"] == 600
    assert first["usage"]["output_details"]["reasoning"] == 8
    assert first["finish_reason"] == "tool_calls"
    assert first["time_to_first_token_ms"] > 0
    assert first["input"][0]["role"] == "system"
    assert first["input"][-1]["content"].endswith("read both files")
    assert [asked["function"]["name"] for asked in first["output"]["tool_calls"]] == ["read_file"] * 2
    assert second["input"][-1]["role"] == "tool"
    a, b = run.named("read_file")
    assert {a["input"]["path"], b["input"]["path"]} == {"a.txt", "b.txt"}
    assert "alpha" in json.dumps([a["output"], b["output"]])
    assert end(first) <= min(a["start_time"], b["start_time"])
    assert max(end(a), end(b)) <= second["start_time"]
    assert {span["parent_span_id"] for span in (first, second, a, b)} == {root["span_id"]}


def test_failures(hermes):
    agent = hermes()
    agent.cli("-z", "case:missing read it")
    agent.run("-z", "case:refused now")
    agent.cli("-z", "case:flaky answer")
    missing, refused, flaky = agent.runs(3)
    (tool,) = missing.named("read_file")
    assert tool["status"] == "error"
    assert tool["error"]["message"]
    assert missing.root["status"] == "ok"
    assert refused.root["status"] == "error"
    assert "the stub refused this" in refused.root["error"]["message"]
    assert flaky.root["status"] == "ok"
    *failed, answered = [span["status"] for span in sorted(flaky.named("model_call"), key=end)]
    assert answered == "ok"
    assert set(failed) == {"error"}


def test_sub_agents(hermes):
    agent = hermes()
    agent.cli("-z", "case:both ask two helpers")
    (run,) = agent.runs()
    (asked,) = run.named("delegate_task")
    children = run.under(asked)
    assert {child["name"] for child in children} == {"subagent"}
    assert {child["input"] for child in children} == {
        "case:parallel read the two files",
        "case:plain say hello",
    }
    assert all(child["status"] == "ok" for child in children)
    steps = [step["name"] for child in children for step in run.under(child)]
    assert steps.count("read_file") == 2
    assert steps.count("model_call") == 3


def test_a_conversation_and_two_at_once(hermes):
    agent = hermes()
    agent.start()
    started = [agent.api("runs", {"input": "case:parallel", "session_id": f"chat-{name}"}) for name in "ab"]
    for one in started:
        assert agent.finish(one["run_id"])["status"] == "completed"
    agent.finish(agent.api("runs", {"input": "case:plain again", "session_id": "chat-a"})["run_id"])
    runs = agent.runs(3)
    threads = [run.root["correlation"]["thread_id"] for run in runs]
    assert sorted(threads) == ["chat-a", "chat-a", "chat-b"]
    assert all(len(run.named("read_file")) == 2 for run in runs[:2])
    assert runs[2].named("model_call")[0]["input"][1]["content"] == "case:parallel"


def test_a_stopped_turn(hermes, model):
    agent = hermes()
    agent.start()
    run_id = agent.api("runs", {"input": "case:slow count", "session_id": "slow"})["run_id"]
    assert until(lambda: any("case:slow count" in json.dumps(one["messages"]) for one in model.seen))
    time.sleep(2)
    agent.api(f"runs/{run_id}/stop", {})
    assert agent.finish(run_id)["status"] in ("cancelled", "interrupted")
    (run,) = agent.runs()
    assert run.root["status"] == "cancelled"
    (answer,) = run.named("model_call")
    assert answer["status"] == "cancelled"
    assert answer["end_time"]


def test_a_gateway_that_stops_sends_the_last_turn(hermes):
    agent = hermes()
    agent.start()
    agent.finish(agent.api("runs", {"input": "case:plain", "session_id": "last"})["run_id"])
    agent.stop()
    assert agent.runs()[0].root["status"] == "ok"


def test_without_content(hermes):
    agent = hermes(env={"MCPD_CAPTURE_PAYLOADS": "false"})
    agent.cli("-z", "case:parallel private words")
    agent.cli("-z", "case:missing private words")
    for run in agent.runs(2):
        assert "private words" not in run.text
        assert "alpha" not in run.text
        assert ".txt" not in run.text
        assert run.named("read_file")
        assert run.named("model_call")[0]["usage"]["output_tokens"] == 40


def test_a_dead_mcpd(hermes):
    agent = hermes(env={"MCPD_ENDPOINT": "http://127.0.0.1:9"})
    for _ in range(3):
        assert "Done with 2 results." in agent.cli("-z", "case:parallel")
        time.sleep(3)
    different, written = agent.lines()
    assert len(different) == 1, written
    assert "no answer from http://127.0.0.1:9" in different[0]
    check = agent.run("mcpd", "check")
    assert check.returncode == 1
    assert "no answer from" in check.stdout + check.stderr


def test_a_wrong_key(hermes):
    mcpd = Refusing()
    agent = hermes(env={"MCPD_ENDPOINT": mcpd.url})
    with (agent.home / ".env").open("a") as file:
        file.write("\nMCPD_API_KEY=wrong-key-of-the-test\n")
    assert "Hello from the stub." in agent.cli("-z", "case:plain")
    assert until(lambda: mcpd.requests and agent.lines()[0], 20)
    agent.cli("-z", "case:plain")
    time.sleep(3)
    different, written = agent.lines()
    assert len(different) == 1, written
    assert "Set MCPD_API_KEY to an ingest key" in different[0]
    assert mcpd.keys == {"Bearer wrong-key-of-the-test"}
    assert "wrong-key-of-the-test" not in agent.log()
    mcpd.close()


@pytest.mark.skipif("MCPD_TEST_LOCKED_ENDPOINT" not in os.environ, reason="needs an mcpd with an ingest key")
def test_a_real_mcpd_with_a_key(hermes):
    locked = {"MCPD_ENDPOINT": os.environ["MCPD_TEST_LOCKED_ENDPOINT"]}
    agent = hermes(env={**locked, "MCPD_API_KEY": "wrong-key-of-the-test"})
    refused = agent.run("mcpd", "check")
    assert refused.returncode == 1
    assert "refused the key" in refused.stdout + refused.stderr
    agent.env["MCPD_API_KEY"] = "right-key-of-the-test"
    assert "answers. Turns go to the project" in agent.cli("mcpd", "check")


def test_the_settings_of_the_plugin(hermes):
    agent = hermes(env={"MCPD_ENDPOINT": "", "MCPD_PROJECT": ""})
    from conftest import MCPD

    agent.cli("config", "set", "plugins.entries.mcpd.settings.endpoint", MCPD)
    agent.cli("config", "set", "plugins.entries.mcpd.settings.project", agent.project)
    agent.cli("config", "set", "plugins.entries.mcpd.settings.content", "false")
    assert "Ingest key" in agent.run("plugins", "config", "mcpd").stdout
    answer = agent.cli("mcpd", "check")
    assert f"project {agent.project}, without prompts" in answer
    agent.cli("-z", "case:plain private words")
    assert "private words" not in agent.runs()[0].text


def test_in_the_plugin_host(hermes):
    agent = hermes(config={"plugins": {"isolation": "host"}})
    agent.cli("-z", "case:both ask two helpers")
    (run,) = agent.runs()
    assert len(run.named("subagent")) == 2
    assert run.root["status"] == "ok"


def test_telegram(hermes):
    telegram = Telegram()
    extra = {"base_url": telegram.url, "base_file_url": telegram.url}
    agent = hermes(
        config={"platforms": {"telegram": {"enabled": True, "extra": extra}}},
        env={
            "TELEGRAM_BOT_TOKEN": "123456789:" + "stub" * 9,
            "TELEGRAM_ALLOWED_USERS": "4915112345678,4915187654321",
        },
    )
    agent.start()
    mia = {"id": 4915112345678, "is_bot": False, "first_name": "Mialotte", "username": "mialotte_x"}
    ben = {"id": 4915187654321, "is_bot": False, "first_name": "Benedetto"}
    private_chat = {"id": mia["id"], "type": "private"}
    telegram.push(**{"from": mia}, chat=private_chat, text="case:plain call 4915112345678")
    assert until(lambda: any("Hello from" in text for text in telegram.sent), 90), agent.log()[-4000:]
    group = {"id": -1002233445566, "type": "supergroup", "title": "Kitchenparty"}
    telegram.push(
        **{"from": ben},
        chat=group,
        text="@stub_bot case:parallel for all",
        entities=[{"type": "mention", "offset": 0, "length": 9}],
    )
    assert until(lambda: any("Done with" in text for text in telegram.sent), 90), agent.log()[-4000:]
    direct, shared = agent.runs(2)
    people = ("4915112345678", "4915187654321", "1002233445566", "Mialotte", "Benedetto", "Kitchenparty")
    for run in (direct, shared):
        assert "telegram" in run.root["tags"]
        assert run.root["status"] == "ok"
        for private in people:
            around = run.text[max(0, run.text.find(private) - 300) :][:600]
            assert private not in run.text, f"{private}: {around}"
    assert direct.root["correlation"]["user_id"] != shared.root["correlation"]["user_id"]
    assert direct.root["attributes"]["hermes.chat_type"] == "dm"
    telegram.close()


def test_a_shortened_conversation(hermes):
    """`/compress` can move the chat to a new session. The turns after it stay in the same conversation."""
    telegram = Telegram()
    extra = {"base_url": telegram.url, "base_file_url": telegram.url}
    agent = hermes(
        config={"platforms": {"telegram": {"enabled": True, "extra": extra}}},
        env={"TELEGRAM_BOT_TOKEN": "123456789:" + "stub" * 9, "TELEGRAM_ALLOWED_USERS": "4915112345678"},
    )
    agent.start()
    mia = {"id": 4915112345678, "is_bot": False, "first_name": "Mialotte"}

    def say(text, ready):
        telegram.sent.clear()
        telegram.push(**{"from": mia}, chat={"id": mia["id"], "type": "private"}, text=text)
        assert until(ready, 90), f"{text}: {telegram.sent}\n{agent.log()[-4000:]}"

    for number in range(6):
        say(
            f"case:plain {number} " + "word " * 400,
            lambda: any("Hello from" in text for text in telegram.sent),
        )
    say("/compress", lambda: any("ompress" in text for text in telegram.sent))
    time.sleep(5)
    print(telegram.sent)
    say("case:plain afterwards", lambda: any("Hello from" in text for text in telegram.sent))
    turns = [run for run in agent.runs(7) if run.root["name"] == "hermes"]
    assert len(turns) == 7
    assert len({run.root["correlation"]["thread_id"] for run in turns}) == 1
    telegram.close()


def test_the_daemon_has_no_open_runs(hermes):
    """The unit tests cover the ways a turn can end. This looks at what Hermes does on its own."""
    agent = hermes()
    agent.start()
    agent.finish(agent.api("runs", {"input": "case:plain", "session_id": "alone"})["run_id"])
    time.sleep(5)
    from conftest import MCPD

    found = call(f"{MCPD}/v1/api/traces?project={agent.project}&limit=100")["traces"]
    assert [one["name"] for one in found if not one.get("end_time")] == []
