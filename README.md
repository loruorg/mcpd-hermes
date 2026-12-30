# mcpd for Hermes Agent

This plugin records each turn of [Hermes Agent](https://github.com/NousResearch/hermes-agent) in
[mcpd](https://mcpd.sh): what the agent was asked, each model call and tool call it made, the sub-agents it started,
and what all of it cost.

![A recorded turn in mcpd: a delegate_task call with two sub-agents under it, each with its model calls and a file read, on a time line](https://raw.githubusercontent.com/loruorg/mcpd-hermes/main/store/run.png)

mcpd is open source. It runs on your own machine as one binary, or [hosted](https://mcpd.sh/app).

## Install

You need Hermes 1.1.0 or later.

1. Start mcpd, or take the endpoint and an ingest key from the hosted app:

   ```sh
   docker run -d -p 4317:4317 -v mcpd:/data ghcr.io/loruorg/mcpd
   ```

2. Install the plugin. It has no dependencies:

   ```sh
   hermes plugins install loruorg/mcpd-hermes --enable
   hermes mcpd check
   ```

3. Ask your agent something, then open http://localhost:4317.

## Settings

A local mcpd without keys needs none. For the hosted one, put these lines in `~/.hermes/.env`:

```sh
MCPD_ENDPOINT=https://api.mcpd.sh
MCPD_API_KEY=YOUR_INGEST_KEY
```

`hermes plugins config mcpd` shows and changes the settings in a terminal.

| Setting    | Variable                | Default                 |
| ---------- | ----------------------- | ----------------------- |
| `endpoint` | `MCPD_ENDPOINT`         | `http://localhost:4317` |
|            | `MCPD_API_KEY`          | none                    |
| `project`  | `MCPD_PROJECT`          | `default`               |
| `content`  | `MCPD_CAPTURE_PAYLOADS` | `true`                  |

A setting wins over its variable. In a script, set one with
`hermes config set plugins.entries.mcpd.settings.content false`.

## What it records

One turn of the agent is one trace.

- The turn: the message, the answer, the platform (`cli`, `telegram` and so on), the kind of chat, and how it ended.
- Each model call: model, provider, prompt, answer, the tools it asked for, stop reason, time to the first token, and
  tokens with the cached and the reasoning tokens. The cost is Hermes' own figure. When Hermes has no price, mcpd uses
  its price book.
- Each tool call: input, output and error. Calls that ran together overlap.
- Sub-agents, under the `delegate_task` call that started them.
- Hermes' work for itself, such as a session title or the summary of a long conversation, with its tokens. A background
  review is a trace of its own.
- A stopped turn is cancelled, a failed one has the error of the provider.

Turns of one session share a thread, so mcpd shows them as a conversation. That also holds after Hermes compresses the
session.

Some limits:

- A prompt over 256,000 characters loses its oldest messages, and `hermes.messages_left_out` on the call says how many.
  A single text is cut at 64,000 characters.
- When a request fails and the first repeat works, Hermes can report the two as one call.
- A turn that you stop before its first model request leaves no trace.

## Privacy

Data goes to your mcpd endpoint and nowhere else. The plugin has no telemetry.

- A chat id is often a phone number. mcpd gets a keyed hash in place of chat and sender ids, also inside the recorded
  texts, and the key stays in the plugin's data folder. The part of the system prompt in which Hermes names the person
  and the chat is left out. In a group, a stand-in replaces the name in front of each message.
- Secrets that Hermes knows how to redact are taken out before anything is sent.
- `MCPD_CAPTURE_PAYLOADS=false` leaves out prompts, answers, tool data and error texts. Times, tokens, cost, model
  names, tool names and error kinds stay.

With content on, the messages are stored as people wrote them. The system prompt is too, with the paths of your machine
and what Hermes remembers about you.

## When mcpd is down

The agent never waits for mcpd. Hermes' log gets one line that names the problem. The newest spans wait in memory, up to
16 MB, and go out when mcpd answers again. When Hermes exits first, they are lost.

## Hermes' own OpenTelemetry export

Hermes can also send OpenTelemetry to mcpd, through NeMo Relay. [The guide](https://mcpd.sh/integrations/hermes-agent)
compares the two. Use one of them for a project, or mcpd counts the tokens of each turn twice.

## Development

You need [uv](https://docs.astral.sh/uv/) and git.

```sh
uv venv && uv pip install -r test/requirements.txt
test/get-sdk.sh v1.1.2      # Hermes' plugin SDK, which is not on PyPI
uv run --no-project ruff check .
PYTHONPATH=.hermes uv run --no-project pytest -c test/pytest.ini test/unit
```

With Hermes installed and an mcpd without keys, the tests in `test/e2e` run the real agent against a stub model:

```sh
MCPD_TEST_ENDPOINT=http://localhost:4317 uv run --no-project pytest -c test/pytest.ini test/e2e
```

[CONTRIBUTING.md](CONTRIBUTING.md) has the rest. Questions go to the
[issues](https://github.com/loruorg/mcpd-hermes/issues) or hi@mcpd.sh.

## Star History

<a href="https://gitdebt.com/loruorg/mcpd-hermes?ref=readme">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://api.gitdebt.com/api/repos/loruorg/mcpd-hermes/chart.svg?theme=dark&animate=1" />
    <img alt="Cumulative GitHub stars for loruorg/mcpd-hermes over time" src="https://api.gitdebt.com/api/repos/loruorg/mcpd-hermes/chart.svg?theme=light&animate=1" />
  </picture>
</a>

## Contributors

<a href="https://gitdebt.com/loruorg/mcpd-hermes?ref=readme">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://api.gitdebt.com/api/repos/loruorg/mcpd-hermes/stats/contributors.svg?theme=dark&animate=1" />
    <img alt="Everyone who has landed commits in loruorg/mcpd-hermes, ranked by commit count" src="https://api.gitdebt.com/api/repos/loruorg/mcpd-hermes/stats/contributors.svg?theme=light&animate=1" />
  </picture>
</a>

## Licence

[Apache-2.0](LICENSE)
