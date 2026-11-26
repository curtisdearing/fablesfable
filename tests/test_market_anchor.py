"""Market-anchored engine: the properties that keep it honest.

Each test plants a known structure in synthetic props and checks the engine sees exactly that and no more:
quotes after kickoff never enter a line, a rule is judged only on earlier weeks, a real pattern clears the bar,
noise does not, and a matched prop is priced at market + shrunk uplift (never the raw hit rate).
"""
import numpy as np
import pandas as pd
import pytest

from nflvalue import market_anchor as ma


def _quotes(rows):
    df = pd.DataFrame(rows, columns=["ts", "game_id", "book", "market", "player_name", "side", "point", "price", "kick"])
    df["ts"] = pd.to_datetime(df.ts, utc=True); df["kick"] = pd.to_datetime(df.kick, utc=True)
    return df


K = "2026-11-01T18:00:00Z"


def test_consensus_uses_last_prekick_quote_and_median_point():
    q = _quotes([
        ("2026-10-30T12:00:00Z", "g1", "dk", "rushing_yards", "A. Back Jr.", "over", 60.5, 1.87, K),
        ("2026-10-30T12:00:00Z", "g1", "dk", "rushing_yards", "A. Back Jr.", "under", 60.5, 1.87, K),
        ("2026-11-01T17:00:00Z", "g1", "dk", "rushing_yards", "A. Back Jr.", "over", 64.5, 1.91, K),
        ("2026-11-01T17:00:00Z", "g1", "dk", "rushing_yards", "A. Back Jr.", "under", 64.5, 1.83, K),
        ("2026-11-01T17:00:00Z", "g1", "mgm", "rushing_yards", "A. Back Jr.", "over", 64.5, 1.95, K),
        ("2026-11-01T17:00:00Z", "g1", "mgm", "rushing_yards", "A. Back Jr.", "under", 64.5, 1.80, K),
        # after kickoff: a live line must never become the pregame line
        ("2026-11-01T19:00:00Z", "g1", "dk", "rushing_yards", "A. Back Jr.", "over", 20.5, 1.50, K),
        ("2026-11-01T19:00:00Z", "g1", "dk", "rushing_yards", "A. Back Jr.", "under", 20.5, 2.60, K),
    ])
    c = ma.consensus_lines(q)
    assert len(c) == 1
    r = c.iloc[0]
    assert r.nm == "a back" and r.line == 64.5 and r.n_books == 2
    assert r.best_over == 1.95 and r.best_under == 1.83
    assert r.open_line == 60.5


def test_one_sided_quote_is_not_priced():
    q = _quotes([("2026-11-01T17:00:00Z", "g1", "dk", "receptions", "B. End", "over", 3.5, 1.9, K)])
    assert ma.consensus_lines(q).empty


def _props(n_weeks=9, per_week=60, seed=0, signal_weeks=(), p_signal=0.25):
    """rushing props; `flag` factor q==1 on half of them; under hits 50% unless (week in signal_weeks and q==1)."""
    rng = np.random.default_rng(seed)
    rows = []
    for w in range(1, n_weeks + 1):
        for i in range(per_week):
            q = float(i % 2 == 0)
            p_over = p_signal if (w in signal_weeks and q == 1) else 0.5
            over = rng.random() < p_over
            rows.append(dict(game_id=f"w{w}g{i // 3}", week=w, nm=f"p{i}", market="rushing_yards", line=50.5,
                             over_price=1.87, under_price=1.87, best_over=1.9, best_under=1.9, n_books=2,
                             actual=60.0 if over else 40.0, played=1, q=q))
    F = pd.DataFrame(rows)
    for f in ma.FACTORS:
        if f not in F:
            F[f] = np.nan if f not in ma.FLAGS else 0.0
    F["imp_o"] = 0.5; F["big"] = True
    return F


def test_planted_rule_is_found_and_noise_is_not():
    F = _props(signal_weeks=range(1, 10))
    R = ma.discover(ma.graded(F, 10), zmin=ma.Z_BET)
    found = {("|".join(r.rule), r.side) for r in R.itertuples()}
    assert ("rushing_yards|q|flag", "under") in found
    assert all(side == "under" for _, side in found)

    noise = ma.discover(ma.graded(_props(seed=3), 10), zmin=ma.Z_BET)
    assert noise.empty


def test_pricing_is_market_plus_shrunk_uplift_not_raw_hit_rate():
    F = _props(signal_weeks=range(1, 10))
    R = ma.discover(ma.graded(F, 9), zmin=ma.Z_BET)
    r = R[R.rule.map("|".join) == "rushing_yards|q|flag"].iloc[0]
    assert r.uplift == pytest.approx((r.hit - r.pm) * r.n / (r.n + ma.K_SHRINK))
    B = ma.price_slate(F[F.week == 9], R)
    b = B[B.q == 1].iloc[0]
    assert b.side == "under" and b.status == "BET"
    assert b.p == pytest.approx(0.5 + r.uplift)
    assert b.p < r.hit                      # shrunk toward the market
    assert b.ev == pytest.approx(b.p * 1.9 - 1)
    assert (B.q == 1).all()                 # unmatched props are not on the board


def test_replay_never_uses_the_week_it_bets_or_later():
    # the pattern exists only from week 7 on: nothing may be bet in weeks 5-7 off it
    F = _props(n_weeks=11, signal_weeks=range(7, 12), p_signal=0.05)
    bets, log = ma.replay(F, 12, z_bet=ma.Z_BET, first=5)
    assert all(not log[w] for w in (5, 6, 7))
    assert len(bets) == 0 or bets.week.min() >= 8
    # and a rule's record at week w is computed from weeks < w only
    for w, rules in log.items():
        for name, side, n, hit, z in rules:
            d = ma.graded(F, w)
            assert n <= len(d)


def test_low_rule_on_a_new_slate_uses_cuts_learned_from_history():
    F = _props()
    F["opp_ypc_rel"] = np.linspace(0.8, 1.2, len(F))[np.random.default_rng(1).permutation(len(F))]
    H = ma.graded(F, 9)
    rule = ("rushing_yards", "opp_ypc_rel", "low")
    lo, hi = ma.tercile_cuts(H, rule)
    one = F[F.week == 9].head(1).copy()     # a one-prop slate cannot rank itself
    one["opp_ypc_rel"] = lo - 0.01
    assert ma.rule_mask(one, rule, (lo, hi)).all()
    one["opp_ypc_rel"] = lo + 0.01
    assert not ma.rule_mask(one, rule, (lo, hi)).any()


def test_record_z_is_clustered_by_game():
    d = ma.graded(_props(signal_weeks=range(1, 10)), 10)
    d = d[d.q == 1]
    spread = ma.record(d, "under")["z"]
    one_game = ma.record(d.assign(game_id="same"), "under")["z"]
    assert one_game < spread               # all props in one game = one observation's worth of evidence
