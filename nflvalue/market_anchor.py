"""Market-anchored prop engine.

Why this exists
---------------
Graded on real sportsbook lines, the projection board's side has no edge (2026 Wk 1-11: 83 real-line
leans, 54.2%, ROI -0.9%; p>0.70 bucket hits 48.7%).  A dense all-factor weighted model replayed
walk-forward is worse than the market (log loss .6958 vs .6913).  What survives a replay is narrow.
This engine therefore starts from the market's no-vig probability and lets a factor move it only
after that factor has beaten break-even on EARLIER games by a registered margin.

Each week, using only earlier weeks:
  1. build one row per real two-sided prop (consensus line, last pre-kick snapshot) with as-of factors
  2. scan every factor x market x {low tercile, high tercile | flag} x {under, over} rule
  3. keep rules with n >= NMIN and cluster-robust z >= Z_BET vs break-even (Z_WATCH..Z_BET = watch only)
  4. price a matching prop at  market no-vig p + uplift * n/(n+K_SHRINK)   (empirical-Bayes shrink)
  5. rank by probability, then EV at the best captured price

No projection, no synthetic lines: a prop with no real two-sided quote is not priced.
"""
from __future__ import annotations
import re, sqlite3, unicodedata, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")

MARKETS = ["receiving_yards", "receptions", "rushing_yards", "passing_yards"]
Z_BET, Z_WATCH, NMIN, K_SHRINK, EV_MIN = 3.0, 2.0, 40, 50.0, 0.05
W_PREV = 0.3          # weight of prior-season games in as-of opponent tables
FACTORS = [  # player form vs the line
    "r_line_m26", "r_line_l3", "r_line_m25", "z_m26", "over26", "over_l3", "n26", "weeks_since", "snap_m", "snap_l2",
    "snap_trend", "tsh26",
    # injuries / roster
    "q", "limited", "dnp", "on_report", "inj_prev_flag", "vac_tsh", "vac_csh", "opp_vac_tsh", "qb_new",
    # game context
    "home", "tm_spread", "imp_total", "total_line", "rest", "div_game", "dome",
    # opponent / matchup
    "opp_ydg_rel", "opp_ypt_rel", "opp_rcg_rel", "opp_tgg_rel", "opp_deep_ypt", "adot", "deep_x", "opp_ypc_rel",
    "opp_rydg_rel", "opp_box", "opp_heavy", "rb_heavy_share", "box_x", "opp_ypa_rel", "opp_pydg_rel", "opp_pepa",
    "tm_proe", "tm_plays", "opp_plays",
    # history vs this opponent, market microstructure
    "vs_delta_rel", "vs_over", "vs_n", "line_move", "n_books", "hot"]
FLAGS = {"q", "limited", "dnp", "on_report", "inj_prev_flag", "qb_new", "home", "div_game", "dome", "hot"}


def norm(name) -> str:
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[.'’`-]", "", s)
    s = re.sub(r"\b(jr|sr|ii|iii|iv|v)\b", "", s)
    return re.sub(r"\s+", " ", s).strip()


# --------------------------------------------------------------------------- lines
def consensus_lines(lines: pd.DataFrame) -> pd.DataFrame:
    """lines: ts(UTC), game_id, book, market, player_name, side, point, price, kick(UTC).
    One row per (game, player, market): last pre-kick quote per book and side, median point, prices at that point."""
    X = lines[lines.market.isin(MARKETS)].copy()
    X["nm"] = X.player_name.map(norm)
    X = X[X.ts <= X.kick].sort_values("ts")
    key = ["game_id", "nm", "market", "book", "side"]
    last = X.groupby(key).tail(1)
    pk = ["game_id", "nm", "market"]
    opens = X[X.ts == X.groupby(pk).ts.transform("min")].groupby(pk).point.median()   # earliest snapshot only
    rows = []
    for (gid, nm, mk), d in last.groupby(["game_id", "nm", "market"]):
        if not {"over", "under"} <= set(d.side):
            continue
        pt = d.point.median()
        d2 = d[(d.point - pt).abs() <= 0.01]
        if not {"over", "under"} <= set(d2.side):
            pt = d.point.mode().iloc[0]
            d2 = d[d.point == pt]
            if not {"over", "under"} <= set(d2.side):
                continue
        o, u = d2[d2.side == "over"].price, d2[d2.side == "under"].price
        rows.append(dict(game_id=gid, nm=nm, market=mk, line=float(pt), over_price=o.median(), under_price=u.median(),
                         best_over=o.max(), best_under=u.max(), n_books=d2.book.nunique(), quote_ts=d.ts.max(),
                         open_line=opens.get((gid, nm, mk), np.nan)))
    return pd.DataFrame(rows)


def load_lines(db_path, games: pd.DataFrame) -> pd.DataFrame:
    with sqlite3.connect(str(db_path)) as c:
        X = pd.read_sql("select ts, game_id, book, market, player_name, side, point, price from lines", c)
    X["ts"] = pd.to_datetime(X.ts, utc=True)
    return X.merge(games[["game_id", "kick"]], on="game_id", how="inner")


# --------------------------------------------------------------------------- nflverse inputs
def load_inputs(nv_dir, season: int) -> dict:
    nv = Path(nv_dir)
    rd = lambda stem, **k: pd.read_parquet(nv / f"{stem}.parquet", **k)
    t_of = lambda df: (df.season - (season - 1)) * 100 + df.week      # prior season 1..18, current 101..118
    S = pd.concat([rd(f"stats_player_week_{y}") for y in (season - 1, season)], ignore_index=True)
    S = S[S.season_type == "REG"].copy()
    S["nm"], S["t"] = S.player_display_name.map(norm), t_of(S)
    SN = pd.concat([rd(f"snap_counts_{y}") for y in (season - 1, season)])
    SN = SN[SN.game_type == "REG"].copy()
    SN["nm"], SN["t"] = SN.player.map(norm), t_of(SN)
    cols = ["game_id", "season", "week", "posteam", "defteam", "play_type", "receiver_player_id", "rusher_player_id",
            "air_yards", "yards_gained", "epa", "complete_pass", "qb_dropback", "sack", "play_id", "season_type",
            "qb_scramble", "pass_oe"]
    P = pd.concat([rd(f"play_by_play_{y}", columns=cols) for y in (season - 1, season)])
    P = P[P.season_type == "REG"].copy()
    P["t"] = t_of(P)
    ftn = pd.concat([rd(f"ftn_charting_{y}") for y in (season - 1, season)]).rename(
        columns={"nflverse_game_id": "game_id", "nflverse_play_id": "play_id"})[["game_id", "play_id", "n_defense_box", "n_blitzers"]]
    P = P.merge(ftn, on=["game_id", "play_id"], how="left")
    G = pd.read_csv(nv / "games.csv")
    G = G[G.season.isin([season - 1, season]) & (G.game_type == "REG")].copy()
    G["t"] = t_of(G)
    G["kick"] = pd.to_datetime(G.gameday + " " + G.gametime).dt.tz_localize("America/New_York").dt.tz_convert("UTC")
    INJ = rd(f"injuries_{season}"); INJ["nm"] = INJ.full_name.map(norm)
    RW = rd(f"roster_weekly_{season}"); RW["nm"] = RW.full_name.map(norm)
    return dict(S=S, SN=SN, P=P, G=G, INJ=INJ, RW=RW, season=season)


def _w(t):
    return np.where(np.asarray(t) >= 100, 1.0, W_PREV)


def _rate(d, num, den, by):
    """weighted num/den, num per game, den per game for rows d (already filtered to t < asof)"""
    w = _w(d.t); k = [d[b] for b in by]
    n, m, g = (d[num] * w).groupby(k).sum(), (d[den] * w).groupby(k).sum(), pd.Series(w, index=d.index).groupby(k).sum()
    return n / m, n / g, m / g


def _wmean(d, col, by):
    w = _w(d.t)
    return (d[col] * w).groupby(d[by]).sum() / pd.Series(w, index=d.index).where(d[col].notna()).groupby(d[by]).sum()


def opponent_tables(inp: dict) -> dict:
    """per-game defensive / offensive aggregates; sliced as-of later"""
    S, P = inp["S"], inp["P"]
    pos = S.sort_values("t").drop_duplicates("player_id", keep="last").set_index("player_id").position_group
    rec = P[(P.play_type == "pass") & P.receiver_player_id.notna() & (P.sack != 1)].copy()
    rec["pg"] = rec.receiver_player_id.map(pos)
    rec["deep_t"] = (rec.air_yards >= 15).astype(float); rec["deep_y"] = rec.yards_gained * rec.deep_t
    ru = P[(P.play_type == "run") & (P.qb_scramble != 1) & P.rusher_player_id.notna()].copy()
    ru["pg"] = ru.rusher_player_id.map(pos)
    ru["heavy"] = (ru.n_defense_box >= 8).astype(float); ru["light"] = (ru.n_defense_box <= 6).astype(float)
    ru["hy"], ru["ly"] = ru.yards_gained * ru.heavy, ru.yards_gained * ru.light
    rb = ru[ru.pg == "RB"]
    db = P[P.qb_dropback == 1]
    return dict(
        pos=pos,
        d_pg=rec.groupby(["defteam", "t", "pg"]).agg(tg=("play_id", "size"), yd=("yards_gained", "sum"), rc=("complete_pass", "sum")).reset_index(),
        d_deep=rec[rec.pg == "WR"].groupby(["defteam", "t"]).agg(dtg=("deep_t", "sum"), dyd=("deep_y", "sum")).reset_index(),
        d_ru=rb.groupby(["defteam", "t"]).agg(car=("play_id", "size"), ryd=("yards_gained", "sum"), box=("n_defense_box", "mean"), heavy=("heavy", "mean")).reset_index(),
        d_db=db.groupby(["defteam", "t"]).agg(db=("play_id", "size"), pyd=("yards_gained", "sum"), pepa=("epa", "mean")).reset_index(),
        o_tm=P[P.play_type.isin(["pass", "run"])].groupby(["posteam", "t"]).agg(plays=("play_id", "size"), proe=("pass_oe", "mean")).reset_index(),
        rb_box=ru.groupby(["rusher_player_id", "t"]).agg(car=("play_id", "size"), yd=("yards_gained", "sum"), hcar=("heavy", "sum"), hyd=("hy", "sum"), lcar=("light", "sum"), lyd=("ly", "sum")).reset_index())


def run_defense_table(tabs: dict, asof_t: int) -> pd.DataFrame:
    d = tabs["d_ru"]; d = d[d.t < asof_t]
    ypc = _rate(d, "ryd", "car", ["defteam"])[0]
    rel = (ypc / ypc.mean()).sort_values()
    return pd.DataFrame({"opp_ypc_rel": rel, "rank": rel.rank().astype(int)})


# --------------------------------------------------------------------------- feature frame
def build_frame(cons: pd.DataFrame, inp: dict, tabs: dict | None = None) -> pd.DataFrame:
    """cons: consensus_lines() output. Returns one row per prop with as-of factors and (if played) the outcome."""
    S, SN, G, INJ, RW = inp["S"], inp["SN"], inp["G"], inp["INJ"], inp["RW"]
    tabs = tabs or opponent_tables(inp)
    C = cons.merge(G[["game_id", "week", "t", "away_team", "home_team", "spread_line", "total_line", "roof", "away_rest",
                      "home_rest", "div_game", "home_qb_name", "away_qb_name"]], on="game_id", how="inner")
    rows = []
    for t in sorted(C.t.unique()):
        wk = int(t) - 100
        Cw, Sp = C[C.t == t], S[S.t < t]
        S26 = Sp[Sp.t >= 100]
        pr = lambda k: tabs[k][tabs[k].t < t]
        dpg, dru, ddb, dde, otm, rbx = pr("d_pg"), pr("d_ru"), pr("d_db"), pr("d_deep"), pr("o_tm"), pr("rb_box")
        if len(dpg):
            ypt_pg, ydg_pg, tgg_pg = _rate(dpg, "yd", "tg", ["defteam", "pg"]); rcg_pg = _rate(dpg, "rc", "tg", ["defteam", "pg"])[1]
            lg = lambda s: s.groupby(level=1).mean()
            lg_ydg, lg_ypt, lg_rcg, lg_tgg = lg(ydg_pg), lg(ypt_pg), lg(rcg_pg), lg(tgg_pg)
            ypc_d, rydg_d, _ = _rate(dru, "ryd", "car", ["defteam"]); boxm, heavym = _wmean(dru, "box", "defteam"), _wmean(dru, "heavy", "defteam")
            ypa_d, pydg_d, _ = _rate(ddb, "pyd", "db", ["defteam"]); pepa_d = _wmean(ddb, "pepa", "defteam")
            deep_ypt = _rate(dde, "dyd", "dtg", ["defteam"])[0]
            proe_o, plays_o = _wmean(otm, "proe", "posteam"), _wmean(otm, "plays", "posteam")
        rw_w = RW[RW.week == wk].drop_duplicates("nm").set_index("nm")
        if rw_w.empty:
            rw_w = RW[RW.week < wk].sort_values("week").drop_duplicates("nm", keep="last").set_index("nm")
        injw = INJ[INJ.week == wk].drop_duplicates("nm").set_index("nm")
        injp = INJ[INJ.week == wk - 1].drop_duplicates("nm").set_index("nm")
        if len(S26):
            ts = S26.groupby(["team", "nm"]).agg(tg=("targets", "sum"), car=("carries", "sum")).reset_index()
            tt = S26.groupby("team").agg(ttg=("targets", "sum"), tcar=("carries", "sum")).reset_index()
            ts = ts.merge(tt, on="team"); ts["tsh"], ts["csh"] = ts.tg / ts.ttg, ts.car / ts.tcar
            out = lambda n: (n in injw.index and injw.report_status.get(n) in ("Out", "Doubtful")) or (n in rw_w.index and rw_w.status.get(n) != "ACT")
            ts["out"] = ts.nm.map(out).astype(bool)
            vac = ts[ts.out].groupby("team").agg(vac_tsh=("tsh", "sum"), vac_csh=("csh", "sum"))
            team_tg = S26.groupby(["team", "week"]).targets.sum()
        else:
            vac, team_tg = pd.DataFrame(columns=["vac_tsh", "vac_csh"]), pd.Series(dtype=float)
        act = S[S.t == t].drop_duplicates("nm").set_index("nm")
        snw = SN[SN.t == t].drop_duplicates("nm").set_index("nm")
        snp = SN[SN.t < t]
        Gp = G[(G.t < t) & (G.t >= 100)]
        for r in Cw.itertuples():
            nm, mk = r.nm, r.market
            d = Sp[Sp.nm == nm].sort_values("t")
            tm = rw_w.team.get(nm) if nm in rw_w.index else (d.team.iloc[-1] if len(d) else None)
            if tm not in (r.away_team, r.home_team):
                tm = d.team.iloc[-1] if len(d) and d.team.iloc[-1] in (r.away_team, r.home_team) else None
            if tm is None:
                continue
            home = int(tm == r.home_team); opp = r.away_team if home else r.home_team
            pg = d.position_group.iloc[-1] if len(d) else None
            pid = d.player_id.iloc[-1] if len(d) else None
            d26, d25 = d[d.t >= 100], d[d.t < 100]
            x = d26[mk].astype(float).values
            m26 = x.mean() if len(x) else np.nan; l3 = x[-3:].mean() if len(x) else np.nan
            sd26 = x.std() if len(x) > 1 else np.nan; m25 = d25[mk].astype(float).mean() if len(d25) else np.nan
            lr = lambda a: float(np.clip(np.log((r.line + 1) / (max(a, 0) + 1)), -1.5, 1.5)) if a == a else np.nan
            spread = r.spread_line if home else -r.spread_line
            sp26 = snp[(snp.nm == nm) & (snp.t >= 100)].sort_values("t").offense_pct
            row = dict(game_id=r.game_id, week=wk, nm=nm, market=mk, line=r.line, over_price=r.over_price, under_price=r.under_price,
                       best_over=r.best_over, best_under=r.best_under, n_books=r.n_books, team=tm, opp=opp, pg=pg, m26=m26, l3=l3,
                       r_line_m26=lr(m26), r_line_l3=lr(l3), r_line_m25=lr(m25),
                       z_m26=float(np.clip((m26 - r.line) / sd26, -3, 3)) if sd26 and sd26 == sd26 else np.nan,
                       over26=(x > r.line).mean() if len(x) else np.nan, over_l3=(x[-3:] > r.line).mean() if len(x) else np.nan,
                       n26=min(len(x), 12), weeks_since=min(wk - int(d26.week.iloc[-1]), 12) if len(d26) else np.nan,
                       snap_m=sp26.mean() if len(sp26) else np.nan, snap_l2=sp26.tail(2).mean() if len(sp26) else np.nan,
                       tsh26=(d26.targets.sum() / max(1.0, team_tg.reindex([(tm, w_) for w_ in d26.week]).sum())) if len(d26) else np.nan,
                       home=home, tm_spread=spread, imp_total=r.total_line / 2 + spread / 2, total_line=r.total_line,
                       rest=(r.home_rest - r.away_rest) if home else (r.away_rest - r.home_rest), div_game=r.div_game,
                       dome=float(r.roof in ("dome", "closed")),
                       line_move=float(np.clip((r.line - r.open_line) / r.line, -.5, .5)) if r.line and r.open_line == r.open_line else np.nan)
            row["snap_trend"] = row["snap_l2"] - row["snap_m"]
            row["hot"] = float(row["over_l3"] >= 2 / 3) if row["over_l3"] == row["over_l3"] else 0.0
            prac = injw.practice_status.get(nm) if nm in injw.index else None
            prac = prac if isinstance(prac, str) else ""
            row.update(q=float(nm in injw.index and injw.report_status.get(nm) == "Questionable"), limited=float("Limited" in prac),
                       dnp=float("Did Not" in prac), on_report=float(bool(prac)), inj_prev_flag=float(nm in injp.index))
            if len(d):
                vo = d[d.opponent_team == opp][mk].astype(float)
                row.update(vs_n=min(len(vo), 12), vs_over=(vo > r.line).mean() if len(vo) else np.nan,
                           vs_delta_rel=float(np.clip((vo.mean() - d[mk].astype(float).mean()) / (r.line + 1), -2, 2)) if len(vo) else np.nan)
            if len(dpg):
                if mk in ("receiving_yards", "receptions") and pg in ("WR", "TE", "RB"):
                    g_ = lambda s, l: s.get((opp, pg), np.nan) / l.get(pg, np.nan)
                    adot = d26.receiving_air_yards.sum() / max(1, d26.targets.sum()) if len(d26) else np.nan
                    dy = deep_ypt.get(opp, np.nan) / deep_ypt.mean()
                    row.update(opp_ydg_rel=g_(ydg_pg, lg_ydg), opp_ypt_rel=g_(ypt_pg, lg_ypt), opp_rcg_rel=g_(rcg_pg, lg_rcg),
                               opp_tgg_rel=g_(tgg_pg, lg_tgg), opp_deep_ypt=dy, adot=adot, deep_x=(adot - 9.0) * (dy - 1))
                if mk == "rushing_yards":
                    row.update(opp_ypc_rel=ypc_d.get(opp, np.nan) / ypc_d.mean(), opp_rydg_rel=rydg_d.get(opp, np.nan) / rydg_d.mean(),
                               opp_box=boxm.get(opp, np.nan), opp_heavy=heavym.get(opp, np.nan))
                    b = rbx[rbx.rusher_player_id == pid] if pid is not None else rbx.iloc[:0]
                    if len(b) and b.car.sum() > 0:
                        hc, lc = b.hcar.sum(), b.lcar.sum()
                        row["rb_heavy_share"] = hc / b.car.sum()
                        if hc >= 8 and lc >= 8:
                            row["box_x"] = (row["opp_heavy"] - 0.08) * (b.lyd.sum() / lc - b.hyd.sum() / hc)
                row.update(opp_ypa_rel=ypa_d.get(opp, np.nan) / ypa_d.mean(), opp_pydg_rel=pydg_d.get(opp, np.nan) / pydg_d.mean(),
                           opp_pepa=pepa_d.get(opp, np.nan), tm_proe=proe_o.get(tm, np.nan), tm_plays=plays_o.get(tm, np.nan),
                           opp_plays=plays_o.get(opp, np.nan))
            row.update(vac_tsh=float(vac.vac_tsh.get(tm, 0.0)), vac_csh=float(vac.vac_csh.get(tm, 0.0)), opp_vac_tsh=float(vac.vac_tsh.get(opp, 0.0)))
            qs = pd.concat([Gp[Gp.home_team == tm].home_qb_name, Gp[Gp.away_team == tm].away_qb_name])
            cq = r.home_qb_name if home else r.away_qb_name
            row["qb_new"] = float(len(qs) > 0 and isinstance(cq, str) and (qs == cq).mean() < 0.5)
            if nm in act.index:
                row.update(actual=float(act.loc[nm, mk]), played=1)
            elif nm in snw.index and snw.loc[nm].offense_snaps > 0:
                row.update(actual=0.0, played=1)
            else:
                row.update(actual=np.nan, played=0)
            rows.append(row)
    F = pd.DataFrame(rows)
    for f in FACTORS:
        if f not in F:
            F[f] = np.nan
    F["imp_o"] = (1 / F.over_price) / ((1 / F.over_price) + (1 / F.under_price))
    F["big"] = np.where(F.market == "receptions", F.line >= 2.5, np.where(F.market == "passing_yards", True, F.line >= 20))
    return F


def graded(F: pd.DataFrame, before_week: int) -> pd.DataFrame:
    D = F[(F.played == 1) & (F.week < before_week) & (F.actual != F.line)].copy()
    D["over"] = (D.actual > D.line).astype(int)
    return D


# --------------------------------------------------------------------------- rules
def all_rules() -> list[tuple]:
    out = []
    for m in MARKETS + ["ANY_REC"]:
        for f in FACTORS:
            out += [(m, f, "flag")] if f in FLAGS else [(m, f, "low"), (m, f, "high")]
    return out


def _base(D, m):
    return D.market.isin(["receiving_yards", "receptions"]) if m == "ANY_REC" else (D.market == m)


def tercile_cuts(H: pd.DataFrame, rule) -> tuple[float, float]:
    """median over prior slates of that slate's 1/3 and 2/3 cut for the rule's factor (learned from history only)"""
    m, f, _ = rule
    q = H[_base(H, m)].groupby("week")[f].quantile([1 / 3, 2 / 3]).unstack()
    return float(q[1 / 3].median()), float(q[2 / 3].median())


def rule_mask(D: pd.DataFrame, rule, cuts=None) -> pd.Series:
    m, f, kind = rule
    b = _base(D, m)
    if kind == "flag":
        return b & (D[f] == 1)
    if cuts is None:   # historical scan: within-slate tercile (uses only that slate's cross-section)
        rk = D[b].groupby("week")[f].rank(pct=True).reindex(D.index)
        return b & ((rk <= 1 / 3) if kind == "low" else (rk > 2 / 3))
    return b & ((D[f] <= cuts[0]) if kind == "low" else (D[f] > cuts[1]))


def record(d: pd.DataFrame, side: str):
    if len(d) == 0:
        return None
    win = (d.over == 0) if side == "under" else (d.over == 1)
    price = d.under_price if side == "under" else d.over_price
    pm = (1 - d.imp_o) if side == "under" else d.imp_o
    e = win.astype(float) - 1 / price                       # excess over break-even per prop
    se = float(np.sqrt((e.groupby(d.game_id).sum() ** 2).sum()) / len(d))   # game-clustered
    return dict(n=len(d), games=d.game_id.nunique(), hit=float(win.mean()), be=float((1 / price).mean()), pm=float(pm.mean()),
                roi=float(np.where(win, price - 1, -1).mean()), z=float(e.mean() / se) if se > 0 else 0.0)


def discover(H: pd.DataFrame, zmin: float = Z_WATCH, nmin: int = NMIN) -> pd.DataFrame:
    H = H[H.big]
    out = []
    for r in all_rules():
        d = H[rule_mask(H, r)]
        if len(d) < nmin:
            continue
        cuts = tercile_cuts(H, r) if r[2] != "flag" else None
        for side in ("under", "over"):
            rec = record(d, side)
            if rec and rec["z"] >= zmin:
                out.append(dict(rule=r, side=side, cuts=cuts, uplift=(rec["hit"] - rec["pm"]) * rec["n"] / (rec["n"] + K_SHRINK), **rec))
    cols = ["rule", "side", "cuts", "uplift", "n", "games", "hit", "be", "pm", "roi", "z"]
    return pd.DataFrame(out, columns=cols).sort_values("z", ascending=False).reset_index(drop=True)


def price_slate(W: pd.DataFrame, rules: pd.DataFrame, z_bet: float = Z_BET) -> pd.DataFrame:
    """A prop takes its strongest matching rule. p = market no-vig + shrunk uplift."""
    W = W[W.big].copy()
    W["side"], W["p"], W["rule"], W["z"] = "", np.nan, "", 0.0
    for r in rules.itertuples():
        m = rule_mask(W, r.rule, r.cuts) & (r.z > W.z)
        pm = (1 - W.imp_o) if r.side == "under" else W.imp_o
        W.loc[m, "side"], W.loc[m, "p"], W.loc[m, "rule"], W.loc[m, "z"] = r.side, (pm + r.uplift)[m], "|".join(r.rule), r.z
    W = W[W.side != ""].copy()
    W["price"] = np.where(W.side == "under", W.best_under, W.best_over)
    W["ev"] = W.p * W.price - 1
    W["status"] = np.where((W.z >= z_bet) & (W.ev >= EV_MIN), "BET", "WATCH")
    if "actual" in W and W.actual.notna().any():
        res = np.where(W.side == "under", W.actual < W.line, W.actual > W.line)
        W["win"] = np.where(W.actual.isna() | (W.actual == W.line), np.nan, res.astype(float))
        W["pnl"] = np.where(W.win == 1, W.price - 1, np.where(W.win == 0, -1.0, np.nan))
    return W.sort_values(["status", "game_id", "p", "ev"], ascending=[True, True, False, False])


def replay(F: pd.DataFrame, upto_week: int, z_bet: float = Z_BET, first: int = 5):
    """What the engine would have bet each week had it been running: rules from earlier weeks only."""
    D = graded(F, upto_week)
    bets, log = [], {}
    for w in sorted(D.week.unique()):
        if w < first:
            continue
        rules = discover(D[D.week < w], zmin=z_bet)
        log[int(w)] = [("|".join(r.rule), r.side, int(r.n), round(r.hit, 3), round(r.z, 2)) for r in rules.itertuples()]
        if len(rules):
            b = price_slate(D[D.week == w], rules, z_bet)
            bets.append(b[b.status == "BET"])
    return (pd.concat(bets) if bets else pd.DataFrame()), log
