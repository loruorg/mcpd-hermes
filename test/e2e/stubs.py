"""A model server and a Telegram, both on this machine."""

import json
import re
import threading
import time
from collections import Counter
from email.parser import BytesParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qsl


class Stub:
    def __init__(self):
        stub = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_GET(self):
                stub.answer(self, b"")

            def do_POST(self):
                stub.answer(self, self.rfile.read(int(self.headers.get("content-length") or 0)))

            def reply(self, value, status=200):
                body = json.dumps(value).encode()
                self.send_response(status)
                self.send_header("x-should-retry", "false")  # Hermes tries again, not the client under it
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def answer(self, request, body):
        raise NotImplementedError

    def close(self):
        self.server.shutdown()
        self.server.server_close()


class Refusing(Stub):
    """An mcpd that takes no key."""

    def __init__(self):
        self.requests = 0
        self.keys = set()
        super().__init__()

    def answer(self, request, body):
        self.requests += 1
        self.keys.add(request.headers.get("authorization"))
        request.reply({"error": "unauthorized", "message": "no such key"}, 401)


def prose(message):
    content = message.get("content") or ""
    return content if isinstance(content, str) else "\n".join(part.get("text", "") for part in content)


class Model(Stub):
    """Speaks the OpenAI chat completions API. The last message of the user names the case."""

    def __init__(self):
        self.seen = []
        self.refused = Counter()
        super().__init__()

    def answer(self, request, body):
        if request.command == "GET":
            request.reply({"object": "list", "data": [{"id": "stub-1", "object": "model"}]})
            return
        asked = json.loads(body)
        self.seen.append(asked)
        text, calls, pace, status = self.choose(asked)
        if status:
            request.reply({"error": {"message": "the stub refused this", "type": "refused"}}, status)
            return
        usage = {
            "prompt_tokens": 1000,
            "completion_tokens": 40,
            "total_tokens": 1040,
            "prompt_tokens_details": {"cached_tokens": 600},
            "completion_tokens_details": {"reasoning_tokens": 8},
        }
        base = {"id": f"answer-{len(self.seen)}", "created": int(time.time()), "model": "stub-1-2027"}
        tools = [
            {
                "index": index,
                "id": f"call_{len(self.seen)}_{index}",
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(arguments)},
            }
            for index, (name, arguments) in enumerate(calls)
        ]
        finish = "tool_calls" if tools else "stop"
        if not asked.get("stream"):
            message = {
                "role": "assistant",
                "content": text or None,
                **({"tool_calls": tools} if tools else {}),
            }
            choice = {"index": 0, "message": message, "finish_reason": finish}
            request.reply({**base, "object": "chat.completion", "choices": [choice], "usage": usage})
            return
        request.send_response(200)
        request.send_header("content-type", "text/event-stream")
        request.send_header("connection", "close")
        request.end_headers()

        def send(**more):
            chunk = {**base, "object": "chat.completion.chunk", **more}
            request.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
            request.wfile.flush()

        def delta(value, reason=None):
            send(choices=[{"index": 0, "delta": value, "finish_reason": reason}])

        try:
            delta({"role": "assistant", "content": ""})
            for word in re.findall(r"\S+\s*", text):
                delta({"content": word})
                time.sleep(pace)
            if tools:
                delta({"tool_calls": tools})
            delta({}, finish)
            send(choices=[], usage=usage)
            request.wfile.write(b"data: [DONE]\n\n")
        except OSError:
            pass  # the turn was stopped
        request.close_connection = True

    def choose(self, asked):
        """Text, tool calls, seconds between two words, and the status of a refusal."""
        messages = asked["messages"]
        last = max(index for index, message in enumerate(messages) if message["role"] == "user")
        question = prose(messages[last])
        results = [message for message in messages[last + 1 :] if message["role"] == "tool"]

        def case(name):
            return f"case:{name}" in question

        if results:
            return f"Done with {len(results)} results.", [], 0.01, None
        if not asked.get("tools"):
            return "A short title", [], 0, None
        if case("both"):
            goals = [{"goal": "case:parallel read the two files"}, {"goal": "case:plain say hello"}]
            return "", [("delegate_task", {"tasks": goals})], 0, None
        if case("parallel"):
            files = [("read_file", {"path": f"{name}.txt"}) for name in "ab"]
            return "I will read both files.", files, 0.01, None
        if case("missing"):
            return "", [("read_file", {"path": "missing.txt"})], 0, None
        if case("slow"):
            return "one two three four five six seven eight nine ten " * 6, [], 0.5, None
        if case("refused"):
            return "", [], 0, 400
        if case("flaky") and self.refused[question] < 3:  # the first repeats are below Hermes' hooks
            self.refused[question] += 1
            return "", [], 0, 503
        return "Hello from the stub.", [], 0.01, None


class Telegram(Stub):
    """A Telegram Bot API. `push` gives the bot a message, and `sent` holds its answers."""

    def __init__(self):
        self.updates = []
        self.sent = []
        self.number = 100
        super().__init__()

    def push(self, **message):
        self.number += 1
        update = {"message_id": self.number, "date": int(time.time()), **message}
        self.updates.append({"update_id": self.number, "message": update})

    def answer(self, request, body):
        kind = request.headers.get("content-type") or ""
        if "json" in kind:
            fields = json.loads(body or b"{}")
        elif "multipart" in kind:
            parsed = BytesParser().parsebytes(b"content-type: " + kind.encode() + b"\r\n\r\n" + body)
            fields = {
                part.get_param("name", header="content-disposition"): part.get_payload(decode=True).decode(
                    "utf-8", "replace"
                )
                for part in parsed.get_payload()
            }
        else:
            fields = dict(parse_qsl(body.decode()))
        method = request.path.partition("?")[0].rpartition("/")[2]
        result = True
        if method == "getMe":
            result = {
                "id": 777,
                "is_bot": True,
                "first_name": "Stub",
                "username": "stub_bot",
                "can_join_groups": True,
                "can_read_all_group_messages": True,
            }
        elif method == "getUpdates":
            after = int(fields.get("offset") or 0)
            result = [update for update in list(self.updates) if update["update_id"] >= after]
            if not result:
                time.sleep(0.3)
        elif method == "getWebhookInfo":
            result = {"url": "", "has_custom_certificate": False, "pending_update_count": 0}
        elif method in ("getMyCommands", "getChatAdministrators"):
            result = []
        elif method.startswith(("send", "edit")) and method != "sendChatAction":
            self.sent.append(fields.get("text") or "")
            self.number += 1
            chat = {"id": int(fields.get("chat_id") or 0), "type": "private"}
            result = {"message_id": self.number, "date": 0, "chat": chat, "text": fields.get("text") or ""}
        request.reply({"ok": True, "result": result})
