"""Integration tests for ai.py — hits the real DeepSeek API."""

from dotenv import load_dotenv

load_dotenv()

from ai import DeepSeekAnalyst


def test_ping_pong():
    """Verify basic connectivity — model should echo back a greeting."""
    ai = DeepSeekAnalyst()
    response = ai._client.chat_completion(prompt="Reply with exactly: pong", temperature=0)
    print(f"\nPing response: {response!r}")
    assert "pong" in response.lower()
