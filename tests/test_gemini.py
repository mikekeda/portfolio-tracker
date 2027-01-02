"""When Gemini answers at half price and when we pay the normal one: the real SDK against a local server."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from google import genai
from google.genai import errors
from pydantic import BaseModel

from backend.utils import gemini

HANG = "hang"


class Answer(BaseModel):
    text: str


@pytest.fixture
def google(monkeypatch):
    """A server that gives each request the next of `replies` (a status or HANG) and keeps what it was sent."""
    state = SimpleNamespace(replies=[], sent=[], waits=[], log=Mock())
    over = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            limit = self.headers["X-Server-Timeout"]
            state.sent.append(
                SimpleNamespace(path=self.path, tier=body.get("serviceTier", "normal"), limit=limit, body=body)
            )
            status = state.replies.pop(0)
            if status == HANG:
                if over.wait(5):
                    return
                status = 200  # nobody gave up waiting, so this answer counts
            answer = {"candidates": [{"content": {"parts": [{"text": '{"text": "hi"}'}]}}]}
            if "serviceTier" in body:  # an answer without usage figures is still an answer
                answer["usageMetadata"] = {"promptTokenCount": 5, "serviceTier": body["serviceTier"]}
            reply = json.dumps(answer if status == 200 else {"error": {"code": status, "message": "no"}}).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(reply)))
            self.end_headers()
            self.wfile.write(reply)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
    client = genai.Client(api_key="test", http_options={"base_url": f"http://127.0.0.1:{server.server_port}"})
    monkeypatch.setattr(gemini, "_client", lambda: client)
    monkeypatch.setattr(gemini, "sleep", state.waits.append)
    monkeypatch.setattr(gemini, "logger", state.log)
    monkeypatch.setattr(gemini, "NORMAL_RETRIES", {"attempts": 3, "initial_delay": 0.01, "jitter": 0.01})
    yield state
    over.set()
    server.shutdown()
    server.server_close()


@pytest.mark.parametrize(
    "replies, tiers, waits",
    [
        ([200], ["flex"], []),
        ([503, 200], ["flex"] * 2, [15]),
        ([429, 503, 200], ["flex"] * 3, [15, 60]),
        ([503, 503, 503, 200], ["flex"] * 3 + ["normal"], [15, 60, 0]),
        ([HANG, 200], ["flex", "normal"], []),  # it has waited long enough already
        ([504, 200], ["flex", "normal"], []),
        ([500, 200], ["flex", "normal"], []),
        ([400, 200], ["flex", "normal"], []),  # a model without Flex, say
        ([500, 503, 429, 200], ["flex"] + ["normal"] * 3, []),  # the SDK repeats a request at the normal price
    ],
)
def test_the_normal_price_is_paid_only_when_flex_has_no_answer(google, monkeypatch, replies, tiers, waits):
    monkeypatch.setattr(gemini, "FLEX_TIMEOUT", 0.3)
    google.replies = list(replies)
    assert gemini.ask_gemini("ACME", "question", Answer, flex=True).text == '{"text": "hi"}'
    assert [request.tier for request in google.sent] == tiers
    assert google.waits == waits
    # Eight questions are open at once, so each line has to say whose it is.
    assert all("ACME" in line.args for line in google.log.method_calls)


def test_nobody_waits_for_flex_when_told_not_to(google):
    google.replies = [200]
    gemini.ask_gemini("ACME", "question", Answer, flex=False)
    assert [request.tier for request in google.sent] == ["normal"]


@pytest.mark.parametrize("replies", [[400, 400], [500] + [503] * 3], ids=["rejected", "no answer"])
def test_without_an_answer_at_the_normal_price_it_fails(google, replies):
    google.replies = list(replies)
    with pytest.raises(errors.APIError):
        gemini.ask_gemini("ACME", "question", Answer, flex=True)
    assert len(google.sent) == len(replies)


def test_what_google_is_asked(google):
    google.replies = [500, 200]
    gemini.ask_gemini("ACME", "question", Answer, flex=True, max_output_tokens=50)
    assert [request.limit for request in google.sent] == ["600", "300"]  # seconds
    request = google.sent[0]
    assert request.path.endswith(f"/models/{gemini.GEMINI_MODEL}:generateContent")
    config = request.body["generationConfig"]
    assert config["maxOutputTokens"] == 50 and "temperature" not in config
    assert config["responseJsonSchema"] == Answer.model_json_schema()
