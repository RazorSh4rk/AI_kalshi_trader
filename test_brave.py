"""Integration tests for brave.py — hits the real Brave Search API."""

import os
import pytest
from dotenv import load_dotenv

load_dotenv()

from brave import BraveSearch


@pytest.fixture(scope="module")
def brave():
    return BraveSearch()


def test_web_search_returns_results(brave):
    results = brave.web_results("cats")
    print(f"\nWeb search results ({len(results)} total):")
    for r in results[:3]:
        print(f"  [{r.get('title')}] {r.get('url')}")
        print(f"    {r.get('description', '')[:120]}")
    assert len(results) > 0, "Expected at least one web result"
    first = results[0]
    assert "title" in first
    assert "url" in first
    assert "description" in first


def test_llm_context_returns_text(brave):
    text = brave.grounding_text("cats")
    print(f"\nLLM grounding text ({len(text)} chars):")
    print(text[:500])
    assert isinstance(text, str)
    assert len(text) > 50, "Expected non-trivial grounding text"
