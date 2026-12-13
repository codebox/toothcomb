from llm.claude_client import ClaudeClient
from llm.claude_code_client import ClaudeCodeClient
from llm.client_factory import build_claude_client, uses_claude_subscription


class _FakeConfig:
    def __init__(self, values=None):
        self._values = values or {}

    def get(self, key, default=None):
        return self._values.get(key, default)


def test_subscription_provider_gives_claude_code_client():
    config = _FakeConfig({"llm.provider": "subscription"})
    client = build_claude_client(config, "claude-sonnet-5-5", max_tokens=1000)
    assert isinstance(client, ClaudeCodeClient)


def test_api_provider_gives_claude_client():
    config = _FakeConfig({"llm.provider": "api", "llm.anthropic.api_key": "x",
                          "llm.anthropic.max_retries": 3, "llm.anthropic.request_timeout": 120})
    client = build_claude_client(config, "claude-sonnet-5-5", max_tokens=1000)
    assert isinstance(client, ClaudeClient)


def test_provider_defaults_to_api():
    assert uses_claude_subscription(_FakeConfig()) is False
    assert uses_claude_subscription(_FakeConfig({"llm.provider": "subscription"})) is True
