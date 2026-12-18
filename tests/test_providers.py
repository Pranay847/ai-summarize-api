"""Adapter-level tests: requests.post is stubbed, so no key or network."""

import pytest

from app import providers


class FakeResp:
    def __init__(self, status_code=200, data=None):
        self.status_code = status_code
        self._data = data or {}
        self.text = str(self._data)

    def json(self):
        return self._data


GEMINI_OK = {
    "candidates": [{"content": {"parts": [{"text": '{"bullets": ["a","b","c"]}'}]}}],
    "usageMetadata": {"promptTokenCount": 7, "candidatesTokenCount": 3},
}


def test_gemini_key_sent_in_header_not_url(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "secret-key-123")
    seen = {}

    def fake_post(url, **kw):
        seen["url"] = url
        seen["headers"] = kw.get("headers", {})
        return FakeResp(data=GEMINI_OK)

    monkeypatch.setattr(providers.requests, "post", fake_post)
    resp = providers.GeminiProvider().chat(
        [{"role": "user", "content": "hi"}], timeout=1)
    assert "secret-key-123" not in seen["url"]
    assert "key=" not in seen["url"]
    assert seen["headers"]["x-goog-api-key"] == "secret-key-123"
    assert resp.prompt_tokens == 7 and resp.completion_tokens == 3


@pytest.mark.parametrize("make", [
    lambda: providers.GroqProvider(),
    lambda: providers.GeminiProvider(),
    lambda: providers.OllamaProvider(),
])
def test_connection_error_is_retryable_and_hides_url(monkeypatch, make):
    monkeypatch.setenv("GROQ_API_KEY", "k")
    monkeypatch.setenv("GEMINI_API_KEY", "k")

    def boom(url, **kw):
        raise providers.requests.ConnectionError(f"Max retries exceeded: {url}")

    monkeypatch.setattr(providers.requests, "post", boom)
    with pytest.raises(providers.RetryableError) as exc:
        make().chat([{"role": "user", "content": "hi"}], timeout=1)
    assert "http" not in str(exc.value)  # no URL leaked into the 503 body
