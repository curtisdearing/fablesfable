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

## Selection policy (`nflvalue/selection_policy.py`, `scripts/selection_card.py`) — added 2026-11-29

The engine prices props; the policy decides what a person is shown. It was written after grading Week 12's first
four games (vault: `results/2026-11-27-thursday-postmortem-and-team-specific-tests`,
`results/2026-11-29-week-12-thu-fri-grade-and-weighting`). It never raises a probability and never creates a pick
the engine did not price.

| lesson from graded slates | what the code does |
|---|---|
| Only rules registered forward should be bet; ~10 of 960 scan rule-sides reach z 2.3 by chance | `registered_board`: tier A (`rushing_yards / opp_ypc_rel / low`, from the scan) and tier B (receiving under: cleared the line in 2 of last 3, or division game; explicit mask, priced from earlier weeks like any rule). Other scan rules never reach the card |
| Price against break-even, pick by pick (a −149 pick needed 60%) | `PRICE` tier: "only at X or better"; every row carries `min_price` |
| Tier B shows no uplift at −140 or shorter (18–13 vs a 59% market price) | those rows get the market probability, no uplift, and are `PRICE` |
| Feature backs: rush-under rule went 15–13 on lines of 60+, but dropping the row removed a winner | `MARGINAL`: shown at 53.6%, stake 0, never dropped |
| Passing-yard unders were the worst category all season | `EXCLUDED` with the reason |
| Late role news (inactives) | `--out` names are `EXCLUDED`; run from T-90 lines |
| Same-team, same-direction picks win or lose together | one position: best market per player, top 2 players, one unit split across them; the rest are `DEPTH` |
| A line that moved against the pick is a warning, not value | caution on the row |
| Target concentration; teammates out | cautions on the row (untested as rules; never change a tier) |
| Model probabilities, streaks, history vs opponent, weather vetoes | not inputs |

    python scripts/selection_card.py --season 2026 --week 12 --nflverse-dir /tmp/nflverse --db data/nfl_props.db \
        [--extra-lines listings.csv] [--out "Name One,Name Two"]

Writes `reports/selection_card_week_{S}_{W}.md` and `data/selection_card.json`. Read-only on the DB.
`--extra-lines` takes quotes in the `lines` table's shape, e.g. published listings for games not pulled yet.

Not validated. Forward record since registration (four games, through 2026-11-27): tier A 3–3, tier B 34–21.
Not wired into `pipeline_weekly.py`, the public board, `VALIDATED_MARKETS` or the delivery policy.
