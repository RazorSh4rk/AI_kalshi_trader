"""
Kalshi mini-library built on kalshi_python_sync.

Authentication uses RSA key-pair signing (Kalshi's default API auth).
Reads credentials from environment variables or explicit arguments.

Environment variables:
    KALSHI_API_KEY   — your API key ID (UUID)
    KALSHI_RSA_KEY   — path to your RSA private key PEM file
                       (defaults to "./kalshi_rsa.txt" if not set)

Usage:
    from kalshi import Kalshi

    k = Kalshi()
    print(k.get_balance())

    positions = k.get_positions()
    markets   = k.get_markets_resolving_within(hours=1)

    k.open_position("SOME-TICKER", side="yes", count=5, price=42)
    k.close_position("SOME-TICKER", count=5)
"""

import os
import time
from datetime import timedelta

import kalshi_python_sync as ks
from kalshi_python_sync import ApiClient, Configuration
from kalshi_python_sync.auth import KalshiAuth
from kalshi_python_sync.models.market import Market as _Market

# Kalshi API sometimes returns subtitle=null; patch from_dict to tolerate it.
_orig_market_from_dict = _Market.from_dict.__func__

@classmethod  # type: ignore[misc]
def _patched_market_from_dict(cls, obj):
    if isinstance(obj, dict):
        patched = {}
        if obj.get("subtitle") is None:
            patched["subtitle"] = ""
        if obj.get("tick_size") is None:
            patched["tick_size"] = 0
        if patched:
            obj = {**obj, **patched}
    return _orig_market_from_dict(cls, obj)

_Market.from_dict = _patched_market_from_dict


# Kalshi prices are integers in cents (1–99), representing probability %.
# e.g. price=42 means 42¢ per contract (42% implied probability).

_DEFAULT_KEY_FILE = "kalshi_rsa.txt"
_DEFAULT_KEY_ID_FILE = "kalshi_keyid.txt"


class KalshiError(Exception):
    """Raised when the Kalshi API returns a non-2xx response."""


class Kalshi:
    def __init__(
        self,
        key_id: str | None = None,
        private_key_pem: str | None = None,
        private_key_path: str | None = None,
        base_url: str | None = None,
    ):
        """
        Args:
            key_id:           API key ID (UUID). Falls back to KALSHI_API_KEY env var,
                              then to the contents of kalshi_keyid.txt.
            private_key_pem:  PEM string of the RSA private key.
            private_key_path: Path to the RSA private key file.
                              Falls back to KALSHI_RSA_KEY env var, then ./kalshi_rsa.txt.
            base_url:         Override the API base URL (e.g. for demo environment).
        """
        # --- resolve key ID ---
        if key_id is None:
            key_id = os.environ.get("KALSHI_API_KEY")
        if key_id is None and os.path.exists(_DEFAULT_KEY_ID_FILE):
            key_id = open(_DEFAULT_KEY_ID_FILE).read().strip()
        if not key_id:
            raise ValueError(
                "Kalshi key ID required: pass key_id=, set KALSHI_API_KEY, "
                f"or place it in {_DEFAULT_KEY_ID_FILE}"
            )

        # --- resolve private key PEM ---
        if private_key_pem is None:
            path = private_key_path or os.environ.get("KALSHI_RSA_KEY", _DEFAULT_KEY_FILE)
            with open(path) as f:
                private_key_pem = f.read()

        cfg = Configuration(host=base_url) if base_url else Configuration()
        self._client = ApiClient(configuration=cfg)
        # set_kalshi_auth in the SDK has a missing import bug; set directly instead
        self._client.kalshi_auth = KalshiAuth(key_id, private_key_pem)

        self._portfolio = ks.PortfolioApi(self._client)
        self._markets   = ks.MarketApi(self._client)
        self._orders    = ks.OrdersApi(self._client)

    # ------------------------------------------------------------------
    # Balance
    # ------------------------------------------------------------------

    def get_balance(self) -> dict:
        """
        Returns the account balance.

        Response keys (all dollar amounts are fixed-point decimal strings):
            balance_dollars   — total settled balance
        """
        resp = self._portfolio.get_balance()
        return resp.to_dict()

    # ------------------------------------------------------------------
    # Positions
    # ------------------------------------------------------------------

    def get_positions(
        self,
        ticker: str | None = None,
        count_filter: str | None = None,
    ) -> list[dict]:
        """
        Returns a list of open market positions.

        Args:
            ticker:       Filter to a single market ticker.
            count_filter: Filter by position type. Options: "position", "resting_order_count",
                          "total_traded" (comma-separated to combine).

        Each position dict includes:
            ticker              — market identifier
            position_fp         — number of contracts held (positive=YES, negative=NO)
            market_exposure_dollars
            realized_pnl_dollars
            total_traded_dollars
        """
        positions = []
        cursor = None

        while True:
            resp = self._portfolio.get_positions(
                cursor=cursor,
                limit=100,
                ticker=ticker,
                count_filter=count_filter,
            )
            positions.extend(p.to_dict() for p in resp.market_positions)
            cursor = resp.cursor
            if not cursor:
                break

        return positions

    # ------------------------------------------------------------------
    # Orders
    # ------------------------------------------------------------------

    def open_position(
        self,
        ticker: str,
        side: str,           # "yes" or "no"
        count: int,
        price: int,          # integer cents 1-99 (= % probability)
        time_in_force: str = "good_till_canceled",   # "good_till_canceled" | "immediate_or_cancel" | "fill_or_kill"
        post_only: bool = False,
    ) -> dict:
        """
        Place a limit order to open a position.

        Args:
            ticker:        Market ticker, e.g. "SOME-EVENT-TICKER".
            side:          "yes" or "no".
            count:         Number of contracts (whole contracts only).
            price:         Limit price in cents (1–99). This is the YES price;
                           the NO price is implied as (100 - price).
            time_in_force: "good_till_canceled", "immediate_or_cancel", or "fill_or_kill".
                           Default: "good_till_canceled".
            post_only:     If True, the order is rejected if it would immediately fill.

        Returns the raw CreateOrderResponse as a dict.
        """
        side = side.lower()
        if side not in ("yes", "no"):
            raise ValueError("side must be 'yes' or 'no'")

        resp = self._orders.create_order(
            ticker=ticker,
            side=side,
            action="buy",
            count=count,
            yes_price=price if side == "yes" else (100 - price),
            time_in_force=time_in_force,
            post_only=post_only,
        )
        return resp.to_dict()

    def close_position(
        self,
        ticker: str,
        count: int,
        price: int | None = None,
        time_in_force: str = "immediate_or_cancel",
    ) -> dict:
        """
        Close (or reduce) a position by selling contracts.

        Determines the correct side from your current position automatically.
        If you hold YES contracts, it sells YES. If you hold NO, it sells NO.

        Args:
            ticker:        Market ticker.
            count:         Number of contracts to sell.
            price:         Limit price in cents. If None, uses a market-aggressive
                           price (1 for YES sells, 99 for NO sells) to ensure fill.
            time_in_force: Default "ioc" (immediate-or-cancel).

        Returns the raw CreateOrderResponse as a dict.
        """
        positions = self.get_positions(ticker=ticker)
        position_fp = 0.0
        for p in positions:
            if p.get("ticker") == ticker:
                position_fp = float(p.get("position_fp", 0))
                break

        if position_fp > 0:
            side = "yes"
            aggressive_price = 1       # willing to sell YES at 1¢ (fills immediately)
        elif position_fp < 0:
            side = "no"
            aggressive_price = 1       # NO contracts: sell NO at 1¢
        else:
            raise ValueError(f"No open position found for ticker '{ticker}'")

        limit_price = price if price is not None else aggressive_price

        resp = self._orders.create_order(
            ticker=ticker,
            side=side,
            action="sell",
            count=count,
            yes_price=limit_price if side == "yes" else (100 - limit_price),
            time_in_force=time_in_force,
            reduce_only=True,
        )
        return resp.to_dict()

    # ------------------------------------------------------------------
    # Market discovery
    # ------------------------------------------------------------------

    def get_markets_resolving_within(
        self,
        hours: float | None = None,
        days: float | None = None,
        minutes: float | None = None,
        status: str = "open",
        limit: int = 100,
    ) -> list[dict]:
        """
        Return markets whose close time falls within the given window from now.

        Provide exactly one of: hours, days, minutes.

        Args:
            hours:   Window length in hours  (e.g. 1, 6, 24).
            days:    Window length in days   (e.g. 1, 7).
            minutes: Window length in minutes (e.g. 30).
            status:  Market status filter. Default "open". Options: "open", "closed", "settled".
            limit:   Max results per page (1–100). Pagination is handled automatically.

        Returns a list of market dicts. Key fields:
            ticker          — unique market identifier
            title           — human-readable market title
            close_time      — ISO 8601 timestamp when the market closes/resolves
            yes_bid / yes_ask — current best bid/ask for YES contracts (cents)
            status          — "open" | "closed" | "settled"
        """
        if sum(x is not None for x in (hours, days, minutes)) != 1:
            raise ValueError("Provide exactly one of: hours, days, minutes")

        delta = timedelta(
            hours=hours or 0,
            days=days or 0,
            minutes=minutes or 0,
        )
        now_ts = int(time.time())
        max_close_ts = now_ts + int(delta.total_seconds())

        markets = []
        cursor = None

        while True:
            resp = self._markets.get_markets(
                cursor=cursor,
                limit=limit,
                status=status,
                min_close_ts=now_ts,
                max_close_ts=max_close_ts,
            )
            markets.extend(m.to_dict() for m in resp.markets)
            cursor = resp.cursor
            if not cursor:
                break

        return markets
