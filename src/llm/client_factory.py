from config import Config
from llm.claude_client import ClaudeClient
from llm.claude_code_client import ClaudeCodeClient
from llm.llm_client import LLMClient
from llm.rate_limit_tracker import RateLimitTracker


def uses_claude_subscription(config: Config) -> bool:
    """True when Claude calls should go through the user's Claude Pro/Max plan (Claude Code)
    rather than an Anthropic API key."""
    return config.get("llm.provider", "api") == "subscription"


def build_claude_client(config: Config, model: str, max_tokens: int,
                        tools: list | None = None,
                        prompt_caching: bool = True,
                        rate_limit_tracker: RateLimitTracker | None = None) -> LLMClient:
    """A Claude client for the configured provider. max_tokens, tools and prompt_caching
    apply only to the API client."""
    if uses_claude_subscription(config):
        return ClaudeCodeClient(config, model, rate_limit_tracker=rate_limit_tracker)
    return ClaudeClient(config, model, max_tokens, tools=tools,
                        prompt_caching=prompt_caching, rate_limit_tracker=rate_limit_tracker)
