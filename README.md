# kalshi-bot

Automated prediction market betting pipeline. Finds markets closing soon, filters by implied probability, uses web search + DeepSeek to verify the likely outcome, and places bets on the ones with highest AI confidence.

The parts are modular, you can replace them by any other provider you want as long as you keep the public functions the same.

## How it works

1. Fetch all open Kalshi markets closing within a configurable time window
2. Filter to markets where one side is priced between 75–90% (both bounds configurable). Price markets (e.g. "XRP price at 3am") are excluded.
3. Take the top N candidates ranked by edge from 50%
4. For each candidate, DeepSeek converts the market title into a search query, Brave fetches grounding context, and DeepSeek predicts the outcome with a confidence level
5. Discard markets where AI disagrees with the market's implied side, or returns UNDECIDED, or you already hold a position
6. Place bets on the top K remaining markets, ranked by AI confidence then edge from 50%

## Prerequisites

- Docker
- A Kalshi account with API access
- A Brave Search API key
- A DeepSeek API key

## Credentials

Create a `.env` file in the project root:

```
BRAVE_API_KEY=your_brave_key
DEEPSEEK_API_KEY=your_deepseek_key
KALSHI_API_KEY=your_kalshi_key_id_uuid
```

Place your Kalshi RSA private key in `kalshi_rsa.txt` (PEM format). Your key ID goes in `kalshi_keyid.txt` or in `KALSHI_API_KEY` above — either works.

## Running the bot

Build the image once:

```bash
docker build -t kalshi-bot .
```

**Dry run** (recommended first — shows what would be bet without placing orders):

```bash
docker run --rm --env-file .env kalshi-bot --dry-run
```

**Live run:**

```bash
docker run --rm --env-file .env kalshi-bot
```

## Parameters

All parameters have sensible defaults. Pass any combination:

| Flag | Default | Description |
|---|---|---|
| `--hours` | `1.0` | Scan markets closing within this many hours |
| `--min-prob` | `75` | Min probability % to consider a market (either side) |
| `--max-prob` | `90` | Max probability % to consider — filters out near-certainties |
| `--candidates` | `50` | How many markets to run through AI analysis |
| `--bets` | `5` | Maximum number of bets to place |
| `--bet-dollars` | `1.0` | Target spend per bet in dollars |
| `--dry-run` | off | Print the plan without placing any orders |

**Examples:**

```bash
# Default run — markets 75–90% likely, closing within 1 hour, $1 per bet
docker run --rm --env-file .env kalshi-bot --dry-run

# Scan 6-hour window, tighter probability band, spend $2 per bet
docker run --rm --env-file .env kalshi-bot --hours 6 --min-prob 80 --max-prob 88 --bet-dollars 2.0

# More conservative: fewer bets, high-confidence band only
docker run --rm --env-file .env kalshi-bot --min-prob 85 --max-prob 90 --bets 3

# Cast a wider net before picking
docker run --rm --env-file .env kalshi-bot --candidates 100 --bets 10
```

## Running tests

```bash
docker run --rm --env-file .env --entrypoint python kalshi-bot -m pytest test_brave.py test_kalshi.py test_ai.py -v -s
```

## Library reference

The three libraries can be used independently:

```python
from dotenv import load_dotenv
load_dotenv()

from brave import BraveSearch
from kalshi import Kalshi
from ai import DeepSeekAnalyst

brave  = BraveSearch()
kalshi = Kalshi()
ai     = DeepSeekAnalyst()

# Brave — web search
results = brave.web_results("Fed rate decision March 2026")
context = brave.grounding_text("Fed rate decision March 2026")  # for LLM injection

# Kalshi — account & markets
balance  = kalshi.get_balance()
markets  = kalshi.get_markets_resolving_within(hours=6)
positions = kalshi.get_positions()

# Kalshi — trading
kalshi.open_position("SOME-TICKER", side="yes", count=5, price=80)  # price in cents
kalshi.close_position("SOME-TICKER", count=5)

# AI — market analysis
query   = ai.market_to_query("Will the Fed cut rates in March 2026?")
result  = ai.predict_outcome("Will the Fed cut rates in March 2026?", context)
# {"outcome": "NO", "confidence": "high", "reasoning": "..."}
```

### `BraveSearch`

| Method | Returns | Description |
|---|---|---|
| `web_search(query, ...)` | `dict` | Raw API response |
| `web_results(query, ...)` | `list[dict]` | Just the results list |
| `llm_context(query, ...)` | `dict` | Raw LLM context API response |
| `grounding_text(query, ...)` | `str` | Extracted snippet text, ready for LLM injection |

### `Kalshi`

| Method | Returns | Description |
|---|---|---|
| `get_balance()` | `dict` | Account balance (`balance` field is in cents) |
| `get_positions(ticker=None)` | `list[dict]` | Open positions, auto-paginated |
| `get_markets_resolving_within(hours=, days=, minutes=)` | `list[dict]` | Open markets closing within the window |
| `open_position(ticker, side, count, price)` | `dict` | Place a limit buy order; `price` is 1–99 cents |
| `close_position(ticker, count, price=None)` | `dict` | Sell to reduce/close; auto-detects YES/NO side |

### `DeepSeekAnalyst`

| Method | Returns | Description |
|---|---|---|
| `market_to_query(title)` | `str` | Converts a market title to a web search query |
| `predict_outcome(title, context)` | `dict` | Predicts `YES`/`NO`/`UNDECIDED` with confidence and reasoning |
