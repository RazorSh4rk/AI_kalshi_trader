"""
Kalshi automated betting pipeline.

Flow:
  1. Fetch markets closing within a time window
  2. Filter to markets where one side is >= min_prob% likely
  3. Take the top N candidates (sorted by edge from 50%)
  4. For each, use web search + DeepSeek to predict the outcome
  5. Rank by AI confidence; bet on the top K with ~$bet_dollars each

Usage:
  python main.py [options]
  python main.py --dry-run          # preview bets without placing orders
  python main.py --hours 6 --bets 3 --bet-dollars 2.0

Parameters (all have defaults):
  --hours        Hours until market close to scan (default: 1)
  --min-prob     Min probability % to consider a market (default: 75)
  --candidates   Max markets to run through AI analysis (default: 50)
  --bets         Max bets to place (default: 5)
  --bet-dollars  Target spend per bet in dollars (default: 1.0)
  --dry-run      Print plan without placing orders
"""

import argparse
import logging
import math
import sys

from dotenv import load_dotenv

load_dotenv()

from ai import DeepSeekAnalyst
from brave import BraveSearch
from kalshi import Kalshi


log = logging.getLogger("kalshi-bot")

# Confidence ranking for sorting AI results
_CONFIDENCE_RANK = {"high": 0, "medium": 1, "low": 2}


def parse_args():
    p = argparse.ArgumentParser(description="Kalshi automated betting pipeline")
    p.add_argument("--hours",       type=float, default=1.0,  help="Market close window in hours (default: 1)")
    p.add_argument("--min-prob",    type=int,   default=75,   help="Min probability %% to consider (default: 75)")
    p.add_argument("--max-prob",    type=int,   default=90,   help="Max probability %% to consider (default: 90)")
    p.add_argument("--candidates",  type=int,   default=50,   help="Max markets to analyze with AI (default: 50)")
    p.add_argument("--bets",        type=int,   default=5,    help="Max bets to place (default: 5)")
    p.add_argument("--bet-dollars", type=float, default=1.0,  help="Target spend per bet in dollars (default: 1.0)")
    p.add_argument("--dry-run",     action="store_true",       help="Preview bets without placing orders")
    p.add_argument("--log-level",   default="INFO",            help="Logging level: DEBUG, INFO, WARNING (default: INFO)")
    return p.parse_args()


def contracts_for_dollars(dollars: float, price_cents: int) -> int:
    """Calculate how many contracts to buy to spend ~dollars at price_cents per contract."""
    return max(1, math.floor((dollars * 100) / price_cents))


def _cents(field: str | None) -> int:
    """Convert a dollar string like '0.7500' to integer cents (75)."""
    try:
        return round(float(field) * 100)
    except (TypeError, ValueError):
        return 0


def edge(market: dict) -> int:
    """Distance from 50 — higher = stronger signal."""
    yes_prob = _cents(market.get("yes_bid_dollars"))
    no_prob  = _cents(market.get("no_bid_dollars"))
    return max(abs(yes_prob - 50), abs(no_prob - 50))


def main():
    args = parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s  %(levelname)-8s  %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stdout,
    )

    log.info("Starting kalshi-bot%s", " [DRY RUN]" if args.dry_run else "")
    log.info("Config: hours=%.1f  min_prob=%d%%  candidates=%d  bets=%d  bet=$%.2f",
             args.hours, args.min_prob, args.candidates, args.bets, args.bet_dollars)

    log.info("Initialising clients...")
    kalshi = Kalshi()
    brave  = BraveSearch()
    ai     = DeepSeekAnalyst()
    log.info("Clients ready")

    # ── Step 1: balance check + existing positions ────────────────────────────
    log.info("Fetching account balance...")
    balance = kalshi.get_balance()
    balance_cents = balance.get("balance", 0)
    log.info("Balance: $%.2f", balance_cents / 100)

    log.info("Fetching open positions...")
    open_positions = {p["ticker"] for p in kalshi.get_positions()}
    log.info("Skipping %d tickers with existing positions", len(open_positions))

    # ── Step 2: fetch markets closing within the window ───────────────────────
    log.info("Fetching markets closing within %.1fh...", args.hours)
    markets = kalshi.get_markets_resolving_within(hours=args.hours)
    log.info("Found %d markets", len(markets))

    # ── Step 3: filter by probability threshold ───────────────────────────────
    def probable_side(m: dict) -> tuple[str, int] | None:
        """
        Return (side, order_price_cents) if one side is >= min_prob, else None.
        order_price_cents is what we'd pay: yes_ask for YES, no_ask for NO.
        """
        yes_prob = _cents(m.get("yes_bid_dollars"))   # probability signal
        no_prob  = _cents(m.get("no_bid_dollars"))    # probability signal

        if args.min_prob <= yes_prob <= args.max_prob:
            price = _cents(m.get("yes_ask_dollars")) or yes_prob
            return ("yes", max(1, min(args.max_prob, price)))
        if args.min_prob <= no_prob <= args.max_prob:
            price = _cents(m.get("no_ask_dollars")) or no_prob
            return ("no", max(1, min(args.max_prob, price)))
        return None

    def is_price_market(m: dict) -> bool:
        """Filter out ticker-price-at-time markets (e.g. 'XRP price at 3am EDT')."""
        title = (m.get("title") or "").lower()
        return "price at" in title or "price on" in title or "price " in title

    filtered = [(m, probable_side(m)) for m in markets
                if not is_price_market(m) and m.get("ticker") not in open_positions]
    filtered = [(m, side) for m, side in filtered if side is not None]
    log.info("%d markets pass the %d%% probability filter", len(filtered), args.min_prob)

    # ── Step 4: take top N by edge (strongest signal first) ───────────────────
    filtered.sort(key=lambda x: edge(x[0]), reverse=True)
    candidates = filtered[: args.candidates]
    log.info("Selected top %d candidates for AI analysis", len(candidates))

    # ── Step 5: AI analysis ───────────────────────────────────────────────────
    scored = []
    for i, (market, (side, price)) in enumerate(candidates):
        ticker     = market.get("ticker", "")
        base_title = market.get("title") or ticker
        yes_sub    = market.get("yes_sub_title", "").strip()
        title = f"{base_title} — specifically: '{yes_sub}'" if yes_sub and yes_sub not in base_title else base_title

        log.info("[%d/%d] %s", i + 1, len(candidates), ticker)
        log.info("  Market : %s", title)
        log.info("  Side   : %s @ %d¢  (edge: %d)", side.upper(), price, edge(market))

        try:
            log.debug("  Generating search query...")
            query = ai.market_to_query(title)
            log.info("  Query  : %s", query)

            log.debug("  Fetching web context...")
            context = brave.grounding_text(query)
            log.debug("  Context: %d chars", len(context))

            log.debug("  Running prediction...")
            result = ai.predict_outcome(title, context)
        except Exception as e:
            log.error("  Failed to analyse %s: %s", ticker, e)
            continue

        outcome    = result.get("outcome", "UNDECIDED")
        confidence = result.get("confidence", "low")
        reasoning  = result.get("reasoning", "")
        log.info("  AI     : %s (%s) — %s", outcome, confidence, reasoning)

        ai_agrees = outcome != "UNDECIDED" and outcome.lower() == side.lower()
        if ai_agrees:
            scored.append({
                "market": market,
                "ticker": ticker,
                "title":  title,
                "side":   side,
                "price":  price,
                "confidence": confidence,
                "reasoning":  reasoning,
            })
            log.info("  → SELECTED")
        else:
            log.info("  → skipped (AI=%s, market=%s)", outcome, side.upper())

    log.info("%d/%d candidates passed AI filter", len(scored), len(candidates))

    # ── Step 6: rank and pick top K ───────────────────────────────────────────
    scored.sort(key=lambda x: (_CONFIDENCE_RANK.get(x["confidence"], 99), -edge(x["market"])))
    picks = scored[: args.bets]

    if not picks:
        log.warning("No bets to place — no markets passed the AI confidence filter")
        return

    log.info("─" * 50)
    log.info("%sPlacing %d bet(s) @ ~$%.2f each",
             "DRY RUN — " if args.dry_run else "", len(picks), args.bet_dollars)
    log.info("─" * 50)

    # ── Step 7: place bets ────────────────────────────────────────────────────
    for pick in picks:
        count = contracts_for_dollars(args.bet_dollars, pick["price"])
        cost  = count * pick["price"]
        log.info("Bet: %s  %s x%d @ %d¢  (~$%.2f)  [%s]  %s",
                 pick["ticker"], pick["side"].upper(), count, pick["price"],
                 cost / 100, pick["confidence"], pick["reasoning"])

        if args.dry_run:
            log.info("  [DRY RUN — order not placed]")
            continue

        try:
            log.debug("  Submitting order...")
            resp  = kalshi.open_position(
                ticker=pick["ticker"],
                side=pick["side"],
                count=count,
                price=pick["price"],
                time_in_force="good_till_canceled",
            )
            order  = resp.get("order", {})
            status = order.get("status", "unknown")
            filled = order.get("count_filled") or order.get("count_filled_fp", "?")
            log.info("  Order placed — status: %s  filled: %s", status, filled)
        except Exception as e:
            log.error("  Order failed for %s: %s", pick["ticker"], e)

    log.info("─" * 50)
    log.info("Run complete%s", " (dry run)" if args.dry_run else "")


if __name__ == "__main__":
    main()
