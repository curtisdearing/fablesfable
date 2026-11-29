#!/usr/bin/env python3
"""Build the selection card for one week: market-anchored board -> selection policy -> per-game card.

    python scripts/selection_card.py --season 2026 --week 12 --nflverse-dir <dir> --db data/nfl_props.db \
        [--extra-lines listings.csv] [--out "Name One,Name Two"] [--now 2026-11-29T16:45:00Z] [--out-dir .]

Read-only on the state DB.  --extra-lines adds quotes in the `lines` table's shape (ts, game_id, book, market,
player_name, side, point, price) -- e.g. published listings for games the paid feed has not pulled yet.
--out names players ruled out after the quote (inactives).  Writes reports/selection_card_week_{S}_{W}.md and
data/selection_card.json.  See nflvalue/selection_policy.py for what each tier means; nothing here is a validated edge.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from nflvalue import market_anchor as ma, selection_policy as sp  # noqa: E402


def build(season: int, week: int, nv_dir, db, extra_lines=None, out_names=(), now=None, z_watch: float = ma.Z_WATCH):
    inp = ma.load_inputs(nv_dir, season)
    tabs = ma.opponent_tables(inp)
    G = inp["G"]
    Gs = G[G.season == season]
    lines = ma.load_lines(db, Gs)
    if extra_lines:
        lines = pd.concat([lines, sp.read_listings(extra_lines, Gs)], ignore_index=True)
    names = {ma.norm(n): n for n in lines.sort_values("ts").player_name.dropna().unique()}
    F = ma.build_frame(ma.consensus_lines(lines), inp, tabs)
    rules = ma.discover(ma.graded(F, week), zmin=z_watch)
    now = pd.Timestamp(now) if now else pd.Timestamp.now(tz="UTC")
    games = Gs[Gs.week == week][["game_id", "away_team", "home_team", "kick"]]
    live = games[games.kick > now].game_id
    Fl = F[(F.week != week) | F.game_id.isin(live)]          # history + this week's games that have not kicked off
    board = sp.registered_board(Fl, week, rules)
    card = sp.apply_policy(board, out=set(out_names)) if len(board) else board
    return card, games, rules, now, ma.run_defense_table(tabs, 100 + week), names


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--season", type=int, required=True); ap.add_argument("--week", type=int, required=True)
    ap.add_argument("--nflverse-dir", required=True); ap.add_argument("--db", default=str(ROOT / "data" / "nfl_props.db"))
    ap.add_argument("--extra-lines"); ap.add_argument("--out", default=""); ap.add_argument("--now"); ap.add_argument("--out-dir", default=str(ROOT))
    a = ap.parse_args(argv)
    out_names = [n.strip() for n in a.out.split(",") if n.strip()]
    card, games, rules, now, run_d, names = build(a.season, a.week, a.nflverse_dir, a.db, a.extra_lines, out_names, a.now)
    od = Path(a.out_dir); (od / "reports").mkdir(parents=True, exist_ok=True); (od / "data").mkdir(parents=True, exist_ok=True)
    card = card.assign(player=card.nm.map(lambda n: names.get(n, n.title()))) if len(card) else card
    md = sp.render_card(card, games, rules, now, names)
    md += "\n## Rules behind this card (earlier weeks only)\n\n| rule | side | props | games | hit | z |\n|---|---|---|---|---|---|\n"
    md += "".join(f"| {' / '.join(r.rule)} | {r.side} | {r.n} | {r.games} | {r.hit:.1%} | {r.z:.2f} |\n" for r in rules.itertuples())
    md += f"\nOnly `{sp.TIER_A_SCAN}` (scan, registered 2026-11-26) and `{sp.TIER_B}` reach the card; the other scan rules above are tracked, not bet.\n"
    (od / "reports" / f"selection_card_week_{a.season}_{a.week}.md").write_text(md)
    cols = ["game_id", "tier", "player", "nm", "team", "opp", "market", "side", "line", "price", "n_books", "p", "p_engine", "ev", "min_price", "stake",
            "position", "position_n", "rule", "z", "reason", "caution"]
    payload = dict(season=a.season, week=a.week, now=str(now), out=out_names, extra_lines=bool(a.extra_lines),
                   params=dict(z_bet=ma.Z_BET, z_watch=ma.Z_WATCH, ev_min=ma.EV_MIN, feature_back_line=sp.FEATURE_BACK_LINE, feature_back_p=sp.FEATURE_BACK_P),
                   rules=[dict(rule="|".join(r.rule), side=r.side, n=int(r.n), games=int(r.games), hit=round(r.hit, 4), z=round(r.z, 3), uplift=round(r.uplift, 4)) for r in rules.itertuples()],
                   card=json.loads(card[cols].round(4).to_json(orient="records")) if len(card) else [],
                   run_defense={t: round(float(v), 3) for t, v in run_d.opp_ypc_rel.items()})
    (od / "data" / "selection_card.json").write_text(json.dumps(payload, indent=1))
    n = card.tier.value_counts().to_dict() if len(card) else {}
    print(f"week {a.week}: {n}; games not started {int((games.kick > now).sum())}/{len(games)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
