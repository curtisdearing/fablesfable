#!/usr/bin/env python3
"""Build the market-anchored board for one week (see nflvalue/market_anchor.py).

    python scripts/market_anchor_board.py --season 2026 --week 12 --nflverse-dir <dir> [--db data/nfl_props.db] [--fetch]

Read-only on the state DB.  Writes reports/market_anchor_week_{S}_{W}.md and data/market_anchor_board.json.
--fetch downloads the nflverse release files it needs into --nflverse-dir first (no key, no paid calls).
"""
from __future__ import annotations
import argparse, json, sys, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from nflvalue import market_anchor as ma  # noqa: E402

BASE = "https://github.com/nflverse/nflverse-data/releases/download"


def nflverse_files(season: int) -> dict[str, str]:
    out = {"games.csv": "schedules/games.csv", f"injuries_{season}.parquet": f"injuries/injuries_{season}.parquet",
           f"roster_weekly_{season}.parquet": f"weekly_rosters/roster_weekly_{season}.parquet"}
    for y in (season - 1, season):
        out[f"stats_player_week_{y}.parquet"] = f"stats_player/stats_player_week_{y}.parquet"
        out[f"play_by_play_{y}.parquet"] = f"pbp/play_by_play_{y}.parquet"
        out[f"snap_counts_{y}.parquet"] = f"snap_counts/snap_counts_{y}.parquet"
        out[f"ftn_charting_{y}.parquet"] = f"ftn_charting/ftn_charting_{y}.parquet"
    return out


def fetch(nv: Path, season: int) -> None:
    nv.mkdir(parents=True, exist_ok=True)
    for name, rel in nflverse_files(season).items():
        with urllib.request.urlopen(f"{BASE}/{rel}", timeout=180) as r:
            (nv / name).write_bytes(r.read())


def american(dec: float) -> str:
    return f"{(dec - 1) * 100:+.0f}" if dec >= 2 else f"{-100 / (dec - 1):+.0f}"


def render(season, week, rules, board, replay_bets, replay_log, run_d) -> str:
    L = [f"# Market-anchored board — {season} Week {week}", "",
         f"Bar to bet: z >= {ma.Z_BET} vs break-even on earlier weeks (game-clustered), n >= {ma.NMIN}. "
         f"z {ma.Z_WATCH}-{ma.Z_BET} = watch only. p = market no-vig + uplift x n/(n+{ma.K_SHRINK:.0f}).", "",
         "## Rules alive this week", "", "| rule | side | n | games | hit | break-even | ROI | z | status |", "|---|---|---|---|---|---|---|---|---|"]
    for r in rules.itertuples():
        L.append(f"| {'|'.join(r.rule).replace('|', ' / ')} | {r.side} | {r.n} | {r.games} | {r.hit:.1%} | {r.be:.1%} | {r.roi:+.1%} | {r.z:.2f} | {'BET' if r.z >= ma.Z_BET else 'watch'} |")
    for status in ("BET", "WATCH"):
        L += ["", f"## {status} — by game, probability then EV", "", "| game | player | market | side | line | best price | books | p | EV | rule | result |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for b in board[board.status == status].itertuples():
            res = "" if getattr(b, "win", None) != getattr(b, "win", None) or not hasattr(b, "win") else ("W" if b.win == 1 else "L")
            L.append(f"| {b.game_id} | {b.nm.title()} | {b.market.replace('_', ' ')} | {b.side} | {b.line:g} | {american(b.price)} | {b.n_books} | {b.p:.1%} | {b.ev:+.1%} | {b.rule.replace('|', ' / ')} | {res} |")
    L += ["", "## Replay — what this engine would have bet in earlier weeks (rules from prior weeks only)", ""]
    if len(replay_bets):
        g = replay_bets.groupby("week").agg(n=("win", "size"), hit=("win", "mean"), units=("pnl", "sum"))
        L += ["| week | bets | hit | units |", "|---|---|---|---|"] + [f"| {w} | {int(r.n)} | {r.hit:.1%} | {r.units:+.2f} |" for w, r in g.iterrows()]
        L.append(f"\nTotal: {len(replay_bets)} bets, {replay_bets.win.mean():.1%}, {replay_bets.pnl.sum():+.2f}u.")
    else:
        L.append(f"No rule cleared z >= {ma.Z_BET} before Week {week}: zero bets in the replay.")
    L += ["", "## Run defense as-of this week (RB yards/carry allowed, relative to league; low = tough)", "",
          ", ".join(f"{t} {v:.3f}" for t, v in run_d.opp_ypc_rel.items())]
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--season", type=int, required=True); ap.add_argument("--week", type=int, required=True)
    ap.add_argument("--nflverse-dir", required=True); ap.add_argument("--db", default=str(ROOT / "data" / "nfl_props.db"))
    ap.add_argument("--out-dir", default=str(ROOT)); ap.add_argument("--fetch", action="store_true")
    a = ap.parse_args(argv)
    nv = Path(a.nflverse_dir)
    if a.fetch:
        fetch(nv, a.season)
    inp = ma.load_inputs(nv, a.season); tabs = ma.opponent_tables(inp)
    G = inp["G"]
    cons = ma.consensus_lines(ma.load_lines(a.db, G[G.season == a.season]))
    F = ma.build_frame(cons, inp, tabs)
    rules = ma.discover(ma.graded(F, a.week))
    board = ma.price_slate(F[F.week == a.week], rules)
    bets, log = ma.replay(F, a.week)
    run_d = ma.run_defense_table(tabs, 100 + a.week)
    out = Path(a.out_dir); (out / "reports").mkdir(parents=True, exist_ok=True); (out / "data").mkdir(parents=True, exist_ok=True)
    (out / "reports" / f"market_anchor_week_{a.season}_{a.week}.md").write_text(render(a.season, a.week, rules, board, bets, log, run_d))
    cols = ["status", "game_id", "nm", "team", "opp", "market", "side", "line", "price", "n_books", "p", "ev", "rule", "z"]
    payload = dict(season=a.season, week=a.week, params=dict(z_bet=ma.Z_BET, z_watch=ma.Z_WATCH, nmin=ma.NMIN, k_shrink=ma.K_SHRINK, ev_min=ma.EV_MIN),
                   graded_props=int(len(ma.graded(F, a.week))),
                   rules=[dict(rule="|".join(r.rule), side=r.side, n=int(r.n), games=int(r.games), hit=round(r.hit, 4), roi=round(r.roi, 4), z=round(r.z, 3), uplift=round(r.uplift, 4)) for r in rules.itertuples()],
                   board=json.loads(board[cols].round(4).to_json(orient="records")),
                   replay=dict(bets=int(len(bets)), units=round(float(bets.pnl.sum()), 2) if len(bets) else 0.0, rules_by_week=log))
    (out / "data" / "market_anchor_board.json").write_text(json.dumps(payload, indent=1))
    print(f"week {a.week}: {int((board.status == 'BET').sum())} BET, {int((board.status == 'WATCH').sum())} WATCH; replay bets {len(bets)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
