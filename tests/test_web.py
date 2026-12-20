"""The local web demo returns the same decision as the pipeline, and rejects bad input."""
import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from insurance_assistant.assistant import answer
from insurance_assistant.cli import load_sources
from insurance_assistant.policy_docs import DEFAULT_DOCS_DIR
from insurance_assistant.web import make_handler


@pytest.fixture(scope="module")
def base_url():
    repo = load_sources()
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(repo, None, DEFAULT_DOCS_DIR))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def _post(base_url, payload, raw=None):
    body = raw if raw is not None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(base_url + "/api/ask", data=body,
                                     headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            return response.status, json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


def test_page_and_meta(base_url):
    with urllib.request.urlopen(base_url + "/", timeout=5) as response:
        assert response.status == 200
        assert "עוזר לנציגי שירות" in response.read().decode("utf-8")
    with urllib.request.urlopen(base_url + "/?q=4471", timeout=5) as response:  # deep link
        assert response.status == 200
    with urllib.request.urlopen(base_url + "/api/meta", timeout=5) as response:
        assert json.loads(response.read().decode("utf-8")) == {"mode": "keywords", "as_of": "2026-10-25"}


def test_same_decision_as_pipeline(base_url):
    question = "הלקוח 4471 רוצה לבטל, מה מגיע לו?"
    status, data = _post(base_url, {"question": question})
    expected = answer(question, load_sources(), llm=None)
    assert status == 200
    assert data["decision"]["outcome"] == expected.decision.outcome.value
    assert data["decision"]["code"] == expected.decision.code
    assert data["decision"]["numbers"] == json.loads(json.dumps(expected.decision.numbers, default=str))
    assert [f["value"] for f in data["decision"]["facts"]] == [f.value for f in expected.decision.facts]


def test_regulator_mention_escalates(base_url):
    status, data = _post(base_url, {"question": "הלקוח 4471 אומר שיפנה למפקח על הביטוח"})
    assert status == 200 and data["decision"]["outcome"] == "ESCALATE"


def test_as_of_is_passed_through(base_url):
    _, early = _post(base_url, {"question": "4471 רוצה לבטל", "as_of": "2026-10-25"})
    _, late = _post(base_url, {"question": "4471 רוצה לבטל", "as_of": "2026-11-15"})
    assert early["decision"]["facts"] != late["decision"]["facts"]


@pytest.mark.parametrize("payload", [{}, {"question": ""}, {"question": "   "}, {"question": 5},
                                     {"question": "x" * 1001}, {"question": "4471", "as_of": "25/10/2026"}])
def test_bad_input_is_rejected(base_url, payload):
    status, data = _post(base_url, payload)
    assert status == 400 and "error" in data


def test_invalid_json_and_unknown_path(base_url):
    status, _ = _post(base_url, None, raw=b"{not json")
    assert status == 400
    with pytest.raises(urllib.error.HTTPError) as info:
        urllib.request.urlopen(base_url + "/nope", timeout=5)
    assert info.value.code == 404
