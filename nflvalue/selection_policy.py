"""Selection policy: turn a market-anchored board into a card a person can act on.

`market_anchor.price_slate` says which props a tested rule covers and prices them at market no-vig + shrunk uplift.
This layer applies the lessons from graded slates (vault: results/2026-11-27-thursday-postmortem-and-team-specific-tests,
results/2026-11-29-week-12-thu-fri-grade-and-weighting).  It never moves a probability up and never creates a pick the
engine did not price.

  tier       meaning
  BET        the engine's bet bar (rule z >= Z_BET on earlier weeks) and EV >= EV_MIN at the listed price
  LEAN       a watch-level rule (Z_WATCH..Z_BET) with EV >= EV_MIN at the listed price
  MARGINAL   a bet-bar rule in a subgroup where its own history shows no edge (feature-back rushing unders); shown, not counted
  PRICE      the rule applies but the listed price is too short: "only at X or better"
  DEPTH      qualifies, but its position already holds MAX_PER_POSITION higher-ranked players (or this player's better market)
  EXCLUDED   left off, with the reason (player out; passing-yard under)

Only forward-registered rules reach the card (`registered_board`): the rushing-under rule the scan found and registered on
2026-11-26, and the receiving-under rule registered the same day.  Other watch-level scan rules stay in the engine's own
board for tracking; roughly ten of 960 scanned rule-sides reach z 2.3 by chance.

Cautions are warnings printed beside a pick.  None of them has been tested as a rule; they never change a tier.
Picks on one team, in one market family, on one side are ONE position: `stake` splits a unit across them.

Not validated: every rate behind these tiers was measured on the lines the rule was found on.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

from nflvalue import market_anchor as ma
from nflvalue.market_anchor import EV_MIN, norm

TIER_A_SCAN = "rushing_yards|opp_ypc_rel|low"                 # scan rule registered forward 2026-11-26 (tier A)
TIER_B = "REGISTERED|receiving_under_hot_or_division"         # registered 2026-11-26 (tier B); explicit, not a scan output
MAX_PER_POSITION = 2

# Rushing unders vs strong run defenses, 2026 Wk 1-11 reproduction rows: line 60+ went 15-13 (53.6%); below 60, 58-23.
# A matchup limits yards per carry; a lead back's carry count follows the score.  Shown as marginal at that rate.
FEATURE_BACK_LINE, FEATURE_BACK_P = 60.0, 0.536
LINE_MOVE_WARN = 0.05        # consensus line moved 5%+ since the first stored snapshot, against the pick
FIRST_OPTION_TSH = 0.25      # season target share at which a receiver is treated as his team's first option
VACATED_TSH, VACATED_CSH = 0.25, 0.25
# Receiving-under rule by market price of the under, 2026 Wk 1-11 (746 props): uplift +7 to +10 points in every bucket
# except market probability >= .58 (-140 or shorter): 18-13, 58.1% against a 59.3% market price, ROI -6.8%.
SHORT_PRICE_PM = 0.58
FAMILY = {"rushing_yards": "rush", "receiving_yards": "rec", "receptions": "rec", "passing_yards": "pass"}
PICK_TIERS = ("BET", "LEAN", "MARGINAL")     # rows shown in a game's pick table
STAKED_TIERS = ("BET", "LEAN")               # rows that take a share of the position's unit
_RANK = {"BET": 0, "LEAN": 0, "MARGINAL": 0, "PRICE": 1, "EXCLUDED": 2, "DEPTH": 3}


def min_price(p: float, ev_min: float = EV_MIN) -> float:
    """Decimal price at which a pick with win probability p still returns ev_min per unit."""
    return (1.0 + ev_min) / p


def american(dec: float) -> str:
    return f"{(dec - 1) * 100:+.0f}" if dec >= 2 else f"{-100 / (dec - 1):+.0f}"


def _num(r, name: str) -> float:
    v = getattr(r, name, 0.0)
    return float(v) if v == v and v is not None else 0.0


def _cautions(r) -> list[str]:
    out = []
    move = _num(r, "line_move")
    if (r.side == "under" and move >= LINE_MOVE_WARN) or (r.side == "over" and move <= -LINE_MOVE_WARN):
        out.append(f"line moved against the pick ({move:+.0%} since first quote)")
    if FAMILY.get(r.market) == "rec" and r.side == "under":
        if _num(r, "tsh26") >= FIRST_OPTION_TSH:
            out.append(f"first option ({_num(r, 'tsh26'):.0%} of team targets): check last week's target split")
        if _num(r, "vac_tsh") >= VACATED_TSH:
            out.append(f"teammate targets out ({_num(r, 'vac_tsh'):.0%} of team share)")
    if r.market == "rushing_yards" and r.side == "under" and _num(r, "vac_csh") >= VACATED_CSH:
        out.append(f"teammate carries out ({_num(r, 'vac_csh'):.0%} of team share)")
    return out


def _judge(r, out: set[str], ev_min: float) -> dict:
    """One row -> tier, reason, cautions, and the probability the card should show."""
    p = float(r.p)
    if norm(r.nm) in out:
        return dict(tier="EXCLUDED", reason="player ruled out", caution="", p=p)
    if r.market == "passing_yards" and r.side == "under":
        # production WATCH passing yards 7-10, challenger passing unders 27-32 (2026 Wk 1-11)
        return dict(tier="EXCLUDED", reason="passing-yard under: worst category all season", caution="", p=p)
    cautions = _cautions(r)
    imp_o = getattr(r, "imp_o", float("nan"))
    pm_side = (1 - imp_o) if r.side == "under" else imp_o
    if r.rule == TIER_B and pm_side == pm_side and pm_side >= SHORT_PRICE_PM:
        return dict(tier="PRICE", reason=f"price too short (listed {american(r.price)}): this rule showed no uplift at -140 or shorter",
                    caution="; ".join(cautions), p=float(pm_side))
    feature_back = r.market == "rushing_yards" and r.side == "under" and r.line >= FEATURE_BACK_LINE
    if feature_back:
        p = min(p, FEATURE_BACK_P)
        cautions.insert(0, f"feature back (line {FEATURE_BACK_LINE:g}+): rule went 15-13 here")
        tier, reason = "MARGINAL", "shown, not counted as a bet"
    elif p * r.price - 1 < ev_min:
        tier, reason = "PRICE", f"only at {american(min_price(p, ev_min))} or better (listed {american(r.price)})"
    else:
        tier, reason = ("BET", "") if r.status == "BET" else ("LEAN", "watch-level rule")
    return dict(tier=tier, reason=reason, caution="; ".join(cautions), p=p)


def apply_policy(board: pd.DataFrame, *, out: set[str] | frozenset = frozenset(), ev_min: float = EV_MIN) -> pd.DataFrame:
    """board: market_anchor.price_slate() rows.  out: names ruled out after the quote (any spelling; normalised here).
    Returns the same rows ordered for a card: by game, picks before non-picks, then likelihood, then value."""
    out_n = {norm(n) for n in out}
    res = board.copy()
    res["p_engine"] = res.p
    j = [_judge(r, out_n, ev_min) for r in res.itertuples()]
    for k in ("tier", "reason", "caution", "p"):
        res[k] = [x[k] for x in j]
    res["ev"] = res.p * res.price - 1
    res["min_price"] = [min_price(p, ev_min) for p in res.p]
    res["position"] = res.game_id + "|" + res.team + "|" + res.market.map(FAMILY).fillna(res.market) + "|" + res.side
    # one position = one bet: keep each player's best market, then the top MAX_PER_POSITION players
    staked = res[res.tier.isin(STAKED_TIERS)].sort_values(["p", "ev"], ascending=False, kind="mergesort")
    best = staked.drop_duplicates(["position", "nm"], keep="first")
    keep = best.groupby("position", sort=False).head(MAX_PER_POSITION).index
    depth = staked.index.difference(keep)
    res.loc[depth, "tier"], res.loc[depth, "reason"] = "DEPTH", "same position: lower-ranked"
    is_pick = res.tier.isin(STAKED_TIERS)
    res["position_n"] = is_pick.groupby(res.position).transform("sum").astype(int)
    res["stake"] = (1.0 / res.position_n.where(res.position_n > 0)).where(is_pick, 0.0).fillna(0.0)
    res["_rank"] = res.tier.map(_RANK)
    res = res.sort_values(["game_id", "_rank", "p", "ev"], ascending=[True, True, False, False], kind="mergesort")
    return res.drop(columns="_rank").reset_index(drop=True)


RULE_LABEL = {"opp_ypc_rel|low": "rushing under vs a defense allowing few yards per carry",
              "receiving_under_hot_or_division": "receiving under: cleared this line in 2 of his last 3, or division game"}


def tier_b_mask(D: pd.DataFrame) -> pd.Series:
    return D.market.isin(["receiving_yards", "receptions"]) & D.big.astype(bool) & ((D.hot == 1) | (D.div_game == 1))


def registered_board(F: pd.DataFrame, week: int, rules: pd.DataFrame) -> pd.DataFrame:
    """Price this week's props under the forward-registered rules only.
    F: market_anchor.build_frame() output.  rules: market_anchor.discover() output for weeks before `week`.
    Tier A comes from the scan (its tercile cut is learned from history); tier B is an explicit mask whose record and
    shrunk uplift are measured on earlier weeks' graded props, exactly as the engine prices a scan rule."""
    W = F[F.week == week]
    parts = []
    if len(rules) and len(W):
        reg = rules[np.array(["|".join(r) == TIER_A_SCAN for r in rules.rule]) & (rules.side == "under").values]
        if len(reg):
            a = ma.price_slate(W, reg)
            a["rule_n"], a["rule_hit"] = int(reg.iloc[0].n), float(reg.iloc[0].hit)
            parts.append(a)
    H = ma.graded(F, week)
    rec = ma.record(H[tier_b_mask(H)], "under") if len(H) else None
    if rec and rec["n"] >= ma.NMIN and len(W):
        uplift = (rec["hit"] - rec["pm"]) * rec["n"] / (rec["n"] + ma.K_SHRINK)
        b = W[tier_b_mask(W)].copy()
        b["side"], b["p"], b["rule"], b["z"] = "under", (1 - b.imp_o) + uplift, TIER_B, rec["z"]
        b["price"] = b.best_under
        b["ev"] = b.p * b.price - 1
        b["status"] = np.where((b.z >= ma.Z_BET) & (b.ev >= EV_MIN), "BET", "WATCH")
        b["rule_n"], b["rule_hit"] = int(rec["n"]), float(rec["hit"])
        parts.append(b)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def read_listings(path, games: pd.DataFrame) -> pd.DataFrame:
    """Extra quotes (e.g. published listings for games the paid feed has not pulled yet) in the `lines` table's shape:
    ts, game_id, book, market, player_name, side, point, price.  Returns them with `kick`, ready for consensus_lines."""
    q = pd.read_csv(path)
    q["ts"] = pd.to_datetime(q.ts, utc=True)
    return q.merge(games[["game_id", "kick"]], on="game_id", how="inner")


def _pick_text(r, names: dict | None = None) -> str:
    who = (names or {}).get(r.nm) or str(r.nm).title()
    return f"{who} {r.market.replace('_', ' ')} {r.side.upper()} {r.line:g}"


def _basis(r, rec: dict) -> str:
    key = (r.rule, r.side)
    label = RULE_LABEL.get("|".join(r.rule.split("|")[1:]), r.rule.replace("|", " / "))
    n, hit = getattr(r, "rule_n", None), getattr(r, "rule_hit", None)
    if n is not None and n == n:
        return f"{label} ({int(n)} props, {hit:.0%})"
    return f"{label} ({rec[key][0]} props, {rec[key][1]:.0%})" if key in rec else label


def render_card(card: pd.DataFrame, games: pd.DataFrame, rules: pd.DataFrame, now, names: dict | None = None) -> str:
    """Markdown card: every game in kickoff order; picks sorted by likelihood then value; price conditions and
    exclusions listed outside the pick table; no pregame pick for a game that has started.
    names: normalised name -> the spelling to print (the sportsbook's), when known."""
    rec = {("|".join(r.rule), r.side): (int(r.n), float(r.hit)) for r in rules.itertuples()} if len(rules) else {}
    L = ["# Selection card", "",
         "Likelihood = market no-vig probability + the rule's shrunk uplift on earlier weeks' real lines; it is not a validated rate.",
         "Value = expected return per unit at the listed price. Stake splits one unit across picks that are one position.", ""]
    for g in games.sort_values(["kick", "game_id"]).itertuples():
        when = g.kick.tz_convert("America/New_York").strftime("%a %-I:%M %p ET")
        L += [f"### {g.away_team} @ {g.home_team} — {when}", ""]
        if g.kick <= now:
            L += ["Started — no pregame picks.", ""]
            continue
        d = card[card.game_id == g.game_id] if len(card) else card
        picks = d[d.tier.isin(PICK_TIERS)] if len(d) else d
        if len(picks):
            L += ["| # | pick | price | likelihood | value | stake | tier | basis | caution |", "|---|---|---|---|---|---|---|---|---|"]
            for i, r in enumerate(picks.itertuples(), 1):
                stake = "0 (marginal)" if r.stake == 0 else (f"{r.stake:.2g}u" + (f" (one position with {r.position_n - 1} other)" if r.position_n > 1 else ""))
                L.append(f"| {i} | {_pick_text(r, names)} | {american(r.price)} | {r.p:.0%} | {r.ev:+.0%} | {stake} | {r.tier} | {_basis(r, rec)} | {r.caution} |")
            L.append("")
            if (d.tier == "DEPTH").any():
                L += [f"{int((d.tier == 'DEPTH').sum())} more qualifying rows sit behind these on the same positions (in the JSON)."] + [""]
        else:
            L += ["No pick." if not len(d) else "No pick at the listed prices.", ""]
        for title, tier in (("Only at a better price", "PRICE"), ("Left off", "EXCLUDED")):
            x = d[d.tier == tier] if len(d) else d
            if len(x):
                L += [f"{title}:"] + [f"- {_pick_text(r, names)}: {r.reason}" for r in x.itertuples()] + [""]
    return "\n".join(L) + "\n"
