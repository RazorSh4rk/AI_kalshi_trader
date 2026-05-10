"""
DeepSeek mini-library for Kalshi market analysis.

Functions:
    market_to_query(title)         -> str   — convert a market title to a search query
    predict_outcome(title, context) -> dict  — predict YES/NO/UNDECIDED given search context

Environment variables:
    DEEPSEEK_API_KEY  — your DeepSeek API key

Usage:
    from ai import DeepSeekAnalyst

    ai = DeepSeekAnalyst()
    query   = ai.market_to_query("Will the Fed cut rates in March 2026?")
    context = brave.grounding_text(query)
    result  = ai.predict_outcome("Will the Fed cut rates in March 2026?", context)
    # {"outcome": "NO", "confidence": "high", "reasoning": "..."}
"""

import json
import os

from deepseek import DeepSeekAPI


_QUERY_SYSTEM = """\
You are a search query optimizer for prediction markets.
Given a Kalshi market title, produce the single best web search query that would \
surface recent, factual information needed to resolve the market.

Rules:
- Output ONLY the raw query string, no explanation, no quotes, no punctuation at the end
- Strip speculative language ("Will", "Could", "Does") and replace with factual framing
- Include relevant proper nouns, dates, and domain keywords
- Aim for 4–10 words
- Never include "Kalshi" or "prediction market" in the query\
"""

_PREDICT_SYSTEM = """\
You are a prediction market analyst. You will be given a market title and \
web-sourced context. Your job is to determine the most likely resolution.

Markets resolve YES or NO. Return a JSON object with these exact keys:
  "outcome"    : "YES" | "NO" | "UNDECIDED"
  "confidence" : "high" | "medium" | "low"
  "reasoning"  : one concise sentence (max 40 words)

Use "UNDECIDED" when:
- The context is insufficient or contradictory
- The event is clearly in the future with no strong signal
- Confidence would be "low" and the evidence is thin\
"""

_PREDICT_USER = """\
Market: {title}

Context from web search:
{context}

What is the most likely resolution of this market?\
"""


class DeepSeekAnalyst:
    def __init__(self, api_key: str | None = None):
        key = api_key or os.environ.get("DEEPSEEK_API_KEY")
        if not key:
            raise ValueError("DeepSeek API key required: pass api_key= or set DEEPSEEK_API_KEY")
        self._client = DeepSeekAPI(key)

    def market_to_query(self, title: str) -> str:
        """
        Convert a Kalshi market title into an optimised web search query.

        Args:
            title: The full market title, e.g. "Will the Fed cut rates in March 2026?"

        Returns:
            A short search query string, e.g. "Fed rate cut March 2026 decision"
        """
        prompt = [
            {"role": "system", "content": _QUERY_SYSTEM},
            {"role": "user", "content": title},
        ]
        return self._client.chat_completion(prompt=prompt, temperature=0.1).strip()

    def predict_outcome(self, title: str, context: str) -> dict:
        """
        Predict the likely YES/NO resolution of a market given web context.

        Args:
            title:   The Kalshi market title.
            context: Grounding text from a web search (e.g. from brave.grounding_text()).

        Returns a dict with keys:
            outcome    : "YES" | "NO" | "UNDECIDED"
            confidence : "high" | "medium" | "low"
            reasoning  : short explanation string
        """
        prompt = [
            {"role": "system", "content": _PREDICT_SYSTEM},
            {"role": "user", "content": _PREDICT_USER.format(
                title=title,
                context=context[:12000],   # stay within context limits
            )},
        ]
        raw = self._client.chat_completion(
            prompt=prompt,
            temperature=0.2,
            response_format={"type": "json_object"},
        ).strip()

        return json.loads(raw)
