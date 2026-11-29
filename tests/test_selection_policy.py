"""Selection policy: what turns a market-anchored board into a card.

The engine (nflvalue/market_anchor.py) decides which props a tested rule covers and prices them.  This layer decides
what a person is shown: which rows are bets, which are leans, which need a better price, which are left off and why,
and which rows are really one position.  Every behaviour here was a lesson from graded slates; each test pins one.
"""
import pandas as pd
import pytest

from nflvalue import selection_policy as sp


def _row(**k):
    base = dict(game_id="2026_12_AAA_BBB", nm="a back", team="AAA", opp="BBB", market="rushing_yards", side="under", line=45.5,
                price=1.885, best_over=1.9, best_under=1.885, n_books=3, p=0.62, ev=0.62 * 1.885 - 1, rule="rushing_yards|opp_ypc_rel|low",
                z=3.1, status="BET", tsh26=0.1, vac_tsh=0.0, vac_csh=0.0, line_move=0.0, weeks_since=1)
    base.update(k)
    return base


def _board(*rows):
    return pd.DataFrame(list(rows))


def test_min_price_is_the_price_at_which_the_rule_rate_still_clears_the_ev_bar():
    assert sp.min_price(0.62, ev_min=0.05) == pytest.approx(1.05 / 0.62)
    assert sp.american(1.05 / 0.62) == "-144"
    assert sp.american(2.10) == "+110"


def test_engine_bet_stays_a_bet_and_carries_its_price_floor():
    c = sp.apply_policy(_board(_row()))
    r = c.iloc[0]
    assert r.tier == "BET" and r.min_price == pytest.approx(1.05 / 0.62)


def test_watch_rule_with_enough_value_is_shown_as_a_lean_not_hidden():
    # receiving-under pattern: below the bet bar (z < 3) but the only pattern with forward support
    c = sp.apply_policy(_board(_row(nm="a wideout", market="receiving_yards", z=2.2, status="WATCH", p=0.565, price=1.909, ev=0.565 * 1.909 - 1,
                                    rule="ANY_REC|hot|flag")))
    assert c.iloc[0].tier == "LEAN"


def test_row_whose_price_is_too_short_becomes_a_price_condition_not_a_pick():
    # Lemon at -149: the rate did not clear break-even, and it was listed anyway
    c = sp.apply_policy(_board(_row(nm="a slot", market="receptions", z=2.2, status="WATCH", p=0.565, price=1.671, ev=0.565 * 1.671 - 1, rule="ANY_REC|hot|flag")))
    r = c.iloc[0]
    assert r.tier == "PRICE"
    assert "only at" in r.reason and sp.american(r.min_price) in r.reason


def test_feature_back_rushing_under_is_shown_as_marginal_not_dropped_and_not_counted_as_a_bet():
    # on lines of 60+ the rush-under rule went 15-13; dropping the row outright removed a winner the next day
    c = sp.apply_policy(_board(_row(nm="a feature back", line=74.5)))
    r = c.iloc[0]
    assert r.tier == "MARGINAL"
    assert r.p == pytest.approx(sp.FEATURE_BACK_P) and r.p_engine == pytest.approx(0.62)
    assert "feature back" in r.caution


def test_a_short_line_rushing_under_is_not_treated_as_a_feature_back():
    c = sp.apply_policy(_board(_row(line=59.5)))
    assert c.iloc[0].tier == "BET" and "feature back" not in c.iloc[0].caution


def test_passing_yard_unders_are_left_off_with_the_reason():
    c = sp.apply_policy(_board(_row(nm="a passer", market="passing_yards", line=240.5, rule="passing_yards|opp_pepa|low")))
    r = c.iloc[0]
    assert r.tier == "EXCLUDED" and "passing-yard under" in r.reason


def test_a_passing_yard_over_is_not_excluded_by_the_under_rule():
    c = sp.apply_policy(_board(_row(nm="a passer", market="passing_yards", side="over", line=240.5, price=1.9, rule="passing_yards|x|high")))
    assert c.iloc[0].tier == "BET"


def test_a_player_ruled_out_after_the_quote_is_left_off():
    c = sp.apply_policy(_board(_row(nm="Ja'Marr Chase Jr."), _row(nm="b back")), out={"jamarr chase"})
    assert c.set_index("nm").loc["Ja'Marr Chase Jr."].tier == "EXCLUDED"
    assert "out" in c.set_index("nm").loc["Ja'Marr Chase Jr."].reason
    assert c.set_index("nm").loc["b back"].tier == "BET"


def test_same_team_same_direction_picks_are_one_position_with_split_stake():
    # both Bills rushing unders lost together; three Bears rushing unders were one bet on one run game
    c = sp.apply_policy(_board(_row(nm="qb one", line=22.5), _row(nm="rb two", line=33.5), _row(nm="rb three", line=45.5),
                               _row(nm="other team back", team="BBB", opp="AAA", line=40.5)))
    a = c[c.team == "AAA"]
    kept = a[a.tier == "BET"]
    assert a.position.nunique() == 1 and len(kept) == 2 and (kept.stake == 0.5).all()      # one unit on the position, never three
    assert (a[a.tier != "BET"].tier == "DEPTH").all() and a.stake.sum() == pytest.approx(1.0)
    b = c[c.team == "BBB"].iloc[0]
    assert b.position != a.position.iloc[0] and b.stake == pytest.approx(1.0)


def test_receptions_and_receiving_yards_for_one_team_share_a_position_but_rushing_does_not():
    c = sp.apply_policy(_board(_row(nm="wr one", market="receiving_yards", status="WATCH", z=2.2, p=0.57, price=1.909, rule="ANY_REC|hot|flag"),
                               _row(nm="wr two", market="receptions", line=4.5, status="WATCH", z=2.2, p=0.57, price=1.909, rule="ANY_REC|hot|flag"),
                               _row(nm="rb")))
    rec = c[c.market != "rushing_yards"]
    assert rec.position.nunique() == 1 and (rec.stake == 0.5).all()
    assert c[c.market == "rushing_yards"].iloc[0].stake == 1.0


def test_rows_that_are_not_picks_take_no_stake_and_do_not_dilute_the_position():
    c = sp.apply_policy(_board(_row(nm="rb one"), _row(nm="rb out")), out={"rb out"})
    assert c.set_index("nm").loc["rb one"].stake == 1.0
    assert c.set_index("nm").loc["rb out"].stake == 0.0


def test_a_line_that_moved_against_the_pick_is_flagged_as_a_warning():
    # Cook's line rose 82.5 -> 89.5 and the card called that a better number for the under
    up = sp.apply_policy(_board(_row(line_move=0.08))).iloc[0]
    down = sp.apply_policy(_board(_row(line_move=-0.08))).iloc[0]
    assert "line moved against" in up.caution and "line moved against" not in down.caution


def test_receiving_under_on_a_teams_first_option_is_flagged():
    # Smith drew 12 of 21 targets, then 14
    hi = sp.apply_policy(_board(_row(nm="wr1", market="receptions", line=5.5, status="WATCH", z=2.2, p=0.57, price=1.909, tsh26=0.31, rule="ANY_REC|hot|flag"))).iloc[0]
    lo = sp.apply_policy(_board(_row(nm="wr3", market="receptions", line=2.5, status="WATCH", z=2.2, p=0.57, price=1.909, tsh26=0.12, rule="ANY_REC|hot|flag"))).iloc[0]
    assert "first option" in hi.caution and "first option" not in lo.caution


def test_vacated_teammate_volume_is_flagged_on_an_under():
    # Dobbins suspended, Walker out: the role, not the matchup, moved those lines
    r = sp.apply_policy(_board(_row(vac_csh=0.30))).iloc[0]
    w = sp.apply_policy(_board(_row(nm="wr", market="receptions", status="WATCH", z=2.2, p=0.57, price=1.909, vac_tsh=0.30, rule="ANY_REC|hot|flag"))).iloc[0]
    assert "teammate carries out" in r.caution and "teammate targets out" in w.caution


def test_card_order_is_by_game_then_picks_before_non_picks_then_likelihood_then_value():
    c = sp.apply_policy(_board(
        _row(game_id="2026_12_CCC_DDD", nm="z late game", team="CCC", opp="DDD"),
        _row(nm="lean", market="receptions", status="WATCH", z=2.2, p=0.57, price=1.909, rule="ANY_REC|hot|flag"),
        _row(nm="price only", market="receptions", line=3.5, status="WATCH", z=2.2, p=0.57, price=1.60, rule="ANY_REC|hot|flag"),
        _row(nm="bet better price", price=1.95), _row(nm="bet")))
    assert list(c.nm) == ["bet better price", "bet", "lean", "price only", "z late game"]


def _games():
    return pd.DataFrame(dict(game_id=["2026_12_CCC_DDD", "2026_12_AAA_BBB", "2026_12_EEE_FFF"], away_team=["CCC", "AAA", "EEE"], home_team=["DDD", "BBB", "FFF"],
                             kick=pd.to_datetime(["2026-11-29T21:25:00Z", "2026-11-29T18:00:00Z", "2026-11-29T18:00:00Z"], utc=True)))


def _rules():
    return pd.DataFrame([dict(rule=("rushing_yards", "opp_ypc_rel", "low"), side="under", n=101, games=53, hit=0.683, z=3.1)])


NOW = pd.Timestamp("2026-11-29T16:45:00Z")


def test_card_lists_every_game_in_kickoff_order_and_says_no_pick_where_nothing_qualifies():
    card = sp.apply_policy(_board(_row(game_id="2026_12_CCC_DDD", nm="late back", team="CCC", opp="DDD")))
    md = sp.render_card(card, _games(), _rules(), NOW)
    a, e, c = md.index("AAA @ BBB"), md.index("EEE @ FFF"), md.index("CCC @ DDD")
    assert a < e < c                                   # 1:00 games (alphabetical within a slot) before the 4:25 game
    assert md[a:e].count("No pick") == 1 and md[e:c].count("No pick") == 1
    assert "Late Back rushing yards UNDER 45.5" in md[c:] and "-113" in md[c:] and "62%" in md[c:]
    assert "101 props, 68%" in md[c:]                   # the rule's own record is the stated basis for the likelihood


def test_card_gives_no_pregame_pick_for_a_game_that_has_started():
    card = sp.apply_policy(_board(_row()))
    md = sp.render_card(card, _games(), _rules(), pd.Timestamp("2026-11-29T18:05:00Z"))
    assert "Started" in md and "A Back rushing yards UNDER" not in md


def test_card_keeps_price_conditions_and_exclusions_out_of_the_pick_table():
    card = sp.apply_policy(_board(_row(), _row(nm="price only", market="receptions", line=3.5, status="WATCH", z=2.2, p=0.57, price=1.60, rule="ANY_REC|hot|flag"),
                                  _row(nm="a passer", market="passing_yards", line=240.5, rule="passing_yards|opp_pepa|low")))
    md = sp.render_card(card, _games(), _rules(), NOW)
    table = [l for l in md.splitlines() if l.startswith("| ")]
    assert any("A Back" in l for l in table) and not any("Price Only" in l or "A Passer" in l for l in table)
    assert "Price Only receptions UNDER 3.5: only at" in md and "A Passer passing yards UNDER 240.5: passing-yard under" in md


def test_card_shows_split_stake_for_picks_that_are_one_position():
    card = sp.apply_policy(_board(_row(nm="qb one", line=22.5), _row(nm="rb two", line=33.5)))
    md = sp.render_card(card, _games(), _rules(), NOW)
    assert md.count("0.5u (one position with") == 2


def test_listings_file_becomes_quotes_the_engine_can_read_and_unknown_games_are_dropped(tmp_path):
    f = tmp_path / "extra.csv"
    f.write_text("ts,game_id,book,market,player_name,side,point,price\n"
                 "2026-11-29T16:40:00Z,2026_12_AAA_BBB,draftkings,rushing_yards,A. Back,under,45.5,1.885\n"
                 "2026-11-29T16:40:00Z,2026_12_AAA_BBB,draftkings,rushing_yards,A. Back,over,45.5,1.909\n"
                 "2026-11-29T16:40:00Z,2026_99_XXX_YYY,draftkings,rushing_yards,No Game,over,45.5,1.909\n")
    q = sp.read_listings(f, _games())
    assert len(q) == 2 and str(q.ts.dt.tz) == "UTC" and (q.kick == pd.Timestamp("2026-11-29T18:00:00Z")).all()
    from nflvalue import market_anchor as ma
    c = ma.consensus_lines(q)
    assert len(c) == 1 and c.iloc[0].line == 45.5 and c.iloc[0].best_under == 1.885


def test_a_marginal_row_takes_no_stake_and_does_not_dilute_a_real_pick_on_the_same_team():
    c = sp.apply_policy(_board(_row(nm="feature back", line=74.5), _row(nm="qb", line=22.5))).set_index("nm")
    assert c.loc["feature back"].stake == 0.0 and c.loc["qb"].stake == 1.0


def test_a_position_keeps_two_players_and_one_market_per_player_the_rest_are_depth():
    rec = dict(market="receiving_yards", status="WATCH", z=2.2, price=1.909, rule="REGISTERED|tier_b")
    c = sp.apply_policy(_board(_row(nm="wr1", p=0.58, **rec), _row(nm="wr1", p=0.57, **{**rec, "market": "receptions"}),
                               _row(nm="wr2", p=0.575, **rec), _row(nm="te", p=0.56, **rec), _row(nm="rb", p=0.555, **rec))).set_index(["nm", "market"])
    assert c.loc[("wr1", "receiving_yards")].tier == "LEAN" and c.loc[("wr2", "receiving_yards")].tier == "LEAN"
    for k in (("wr1", "receptions"), ("te", "receiving_yards"), ("rb", "receiving_yards")):
        assert c.loc[k].tier == "DEPTH" and c.loc[k].stake == 0.0
    assert c.loc[("wr1", "receiving_yards")].stake == 0.5 and c.loc[("wr2", "receiving_yards")].stake == 0.5


def _frame(weeks=(1, 2, 3), n_per=30, under_rate=0.6, cur=4):
    """History: `hot` receiving props go under at under_rate; cold ones are a coin flip.  Current week: one of each."""
    rows = []
    for w in weeks:
        for i in range(n_per):
            for hot in (1.0, 0.0):
                over = int(i >= n_per * (under_rate if hot else 0.5))
                rows.append(dict(game_id=f"2026_{w:02d}_G{i % 6}", week=w, nm=f"p{i}{int(hot)}", team="AAA", opp="BBB", market="receiving_yards", line=40.5,
                                 over_price=1.909, under_price=1.909, best_over=1.909, best_under=1.909, n_books=3, hot=hot, div_game=0, big=True,
                                 imp_o=0.5, played=1, actual=45.0 if over else 30.0))
    for nm, hot, div, mk, line in (("hot wr", 1.0, 0, "receiving_yards", 40.5), ("division wr", 0.0, 1, "receptions", 3.5), ("cold wr", 0.0, 0, "receiving_yards", 40.5),
                                   ("hot rb", 1.0, 0, "rushing_yards", 40.5), ("hot wr small line", 1.0, 0, "receiving_yards", 12.5)):
        rows.append(dict(game_id=f"2026_{cur:02d}_AAA_BBB", week=cur, nm=nm, team="AAA", opp="BBB", market=mk, line=line, over_price=1.909, under_price=1.909,
                         best_over=1.909, best_under=1.909, n_books=3, hot=hot, div_game=div, big=line >= 20 or mk == "receptions", imp_o=0.5, played=0, actual=float("nan")))
    return pd.DataFrame(rows)


def test_registered_receiving_under_rule_covers_hot_or_division_receivers_only():
    b = sp.registered_board(_frame(), 4, pd.DataFrame())
    assert set(b.nm) == {"hot wr", "division wr"}
    assert (b.side == "under").all() and (b.rule == sp.TIER_B).all()


def test_registered_rule_is_only_a_bet_once_its_own_history_clears_the_engines_bar():
    from nflvalue import market_anchor as ma
    strong = sp.registered_board(_frame(under_rate=0.6), 4, pd.DataFrame())
    weak = sp.registered_board(_frame(under_rate=0.55), 4, pd.DataFrame())
    assert strong.z.iloc[0] >= ma.Z_BET and (strong.status == "BET").all()
    assert weak.z.iloc[0] < ma.Z_BET and (weak.status == "WATCH").all()


def test_registered_rule_is_priced_from_earlier_weeks_only_at_market_plus_shrunk_uplift():
    F = _frame()
    b = sp.registered_board(F, 4, pd.DataFrame()).set_index("nm")
    hist = F[(F.week < 4) & ((F.hot == 1) | (F.div_game == 1))]
    hit, n = (hist.actual < hist.line).mean(), len(hist)
    assert b.loc["hot wr"].p == pytest.approx(0.5 + (hit - 0.5) * n / (n + 50))
    F2 = F.copy(); F2.loc[F2.week == 4, ["played", "actual"]] = [1, 999.0]      # this week's results must not move this week's price
    assert sp.registered_board(F2, 4, pd.DataFrame()).set_index("nm").loc["hot wr"].p == pytest.approx(b.loc["hot wr"].p)


def test_scan_rules_that_were_never_registered_do_not_reach_the_card():
    from nflvalue import market_anchor as ma
    F = _frame()
    F["opp_ypc_rel"], F["opp_plays"] = 1.0, 60.0
    rules = pd.DataFrame([dict(rule=("ANY_REC", "opp_plays", "low"), side="under", cuts=(70.0, 80.0), uplift=0.08, n=451, games=53, hit=0.592, be=0.52, pm=0.5, roi=0.1, z=2.18)])
    assert len(ma.price_slate(F[F.week == 4], rules)) > 0            # the scan rule would price these props
    b = sp.registered_board(F, 4, rules)
    assert not b.rule.str.contains("opp_plays").any()


def test_short_priced_receiving_under_gets_no_uplift_and_is_not_a_pick():
    # at -140 or shorter the receiving-under rule went 18-13 against a 59% market price: no uplift, negative return
    r = sp.apply_policy(_board(_row(nm="slot", market="receptions", line=2.5, rule=sp.TIER_B, status="WATCH", z=2.2, imp_o=0.40, p=0.67, price=1.60))).iloc[0]
    assert r.tier == "PRICE" and "too short" in r.reason
    assert r.p == pytest.approx(0.60) and r.stake == 0.0


def test_the_same_rule_at_an_ordinary_price_keeps_its_uplift():
    r = sp.apply_policy(_board(_row(nm="wr", market="receptions", line=4.5, rule=sp.TIER_B, status="WATCH", z=2.2, imp_o=0.50, p=0.57, price=1.909))).iloc[0]
    assert r.tier == "LEAN" and r.p == pytest.approx(0.57)


def test_card_prints_the_sportsbook_spelling_of_a_name_when_it_is_known():
    card = sp.apply_policy(_board(_row(nm="amonra st brown")))
    md = sp.render_card(card, _games(), _rules(), NOW, names={"amonra st brown": "Amon-Ra St. Brown"})
    assert "Amon-Ra St. Brown rushing yards UNDER 45.5" in md and "Amonra" not in md
