# Market-anchored engine (`nflvalue/market_anchor.py`)

Built 2026-11-26 after grading every real two-sided prop in production state (2026 Wk 1-5, 8-11; 2,901 props).

## Why

| model, replayed on earlier games only | bets | hit | ROI |
|---|---|---|---|
| production projection board, real-line leans | 83 | 54.2% | -0.9% |
| all ~70 factors, L2-weighted logistic (weights refit each week on prior weeks) | 592 | 47.3% | -3.3% |
| same, L1 (allowed to drop factors) | drops every factor; market only | | |
| rule engine, bar z >= 2.5 | 106 | 49.1% | -7.9% |
| rule engine, bar z >= 3.0 (shipped) | 0 through Wk 11 | | |

Weighting everything loses to the market. A loose bar admits false patterns. The shipped bar bets nothing until a
pattern has beaten break-even by z >= 3.0 (game-clustered) on at least 40 earlier props.

## What it does each week

1. One row per real two-sided prop: last pre-kick quote per book, median point, best price each side.
2. 53 as-of factors per prop (form vs line, usage, injury report, vacated volume, QB change, game context,
   opponent by position, run defense, box counts, history vs opponent, line move).
3. Scan factor x market x {low tercile, high tercile | flag} x {under, over} = 960 rule-sides on earlier weeks.
4. z >= 3.0 -> BET; 2.0-3.0 -> WATCH. p = market no-vig + (hit - market) x n/(n+50).
5. Rank by p, then EV at the best captured price. EV >= 5% to bet.

No synthetic lines and no projection: a prop without a real two-sided quote is not priced.

## Run

    python scripts/market_anchor_board.py --season 2026 --week 12 --nflverse-dir /tmp/nflverse --fetch --db data/nfl_props.db

Writes `reports/market_anchor_week_{S}_{W}.md` and `data/market_anchor_board.json`. Read-only on the DB.

## State at Week 12

One rule clears the bar: rushing-yards UNDER vs opponents in the low tercile of RB yards/carry allowed
(101 props / 53 games, 68.3%, +28.4% ROI, z 3.10). Priced at ~62%. 960 rule-sides were scanned, so about one
z >= 3 result is expected by chance; the rule is tracked forward from 2026_12_CHI_DET.

## Not wired

`pipeline_weekly.py`, the public board, `VALIDATED_MARKETS` and the delivery policy do not read this engine yet.
