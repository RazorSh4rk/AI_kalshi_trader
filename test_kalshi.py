"""Integration tests for kalshi.py — hits the real Kalshi API."""

import pytest
from dotenv import load_dotenv

load_dotenv()

from kalshi import Kalshi


@pytest.fixture(scope="module")
def kalshi():
    return Kalshi()


def test_get_balance(kalshi):
    balance = kalshi.get_balance()
    print(f"\nBalance: {balance}")
    assert isinstance(balance, dict)
    assert any("balance" in k for k in balance), f"No balance key found in: {balance.keys()}"


def test_markets_resolving_within_one_hour(kalshi):
    markets = kalshi.get_markets_resolving_within(hours=1)
    print(f"\nMarkets resolving within 1 hour ({len(markets)} total):")
    for m in markets[:5]:
        print(f"  [{m.get('ticker')}] closes {m.get('close_time') or m.get('close_ts')}")
        print(f"    {m.get('title', '')[:100]}")
    assert isinstance(markets, list)
    if markets:
        first = markets[0]
        assert "ticker" in first
        assert "close_time" in first or "close_ts" in first
