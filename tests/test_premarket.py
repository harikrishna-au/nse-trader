import json
from datetime import datetime, timedelta

import pytest
from fakes import FakeKite

from nse_trader.models import Candle
from nse_trader.premarket.agent import PreMarketAgent
from nse_trader.premarket.models import Candidate, NewsItem, NewsTag
from nse_trader.premarket.ranker import (Weights, atr_pct, news_by_symbol, percentile_ranks,
                                         rank_stage1, rank_stage2)
from nse_trader.premarket.sources import RssSource, collect, parse_feed
from nse_trader.premarket.tagger import ClaudeTagger, KeywordTagger

UNIVERSE = {"AAA": "Alpha Industries", "BBB": "Beta Bank", "CCC": "Gamma Motors"}
NOW = datetime(2026, 10, 26, 8, 30)


def daily(n, rng=2.0, close=100.0, start=datetime(2026, 9, 1)):
    return [Candle("X", start + timedelta(days=i), close, close + rng / 2, close - rng / 2,
                   close, 1000) for i in range(n)]


# --- ranker ------------------------------------------------------------
def test_atr_pct():
    assert atr_pct(daily(15, rng=2.0, close=100.0)) == pytest.approx(0.02)
    assert atr_pct(daily(10)) is None  # not enough history


def test_atr_counts_overnight_gaps():
    c = daily(15, rng=2.0)
    c[-1] = Candle("X", c[-1].ts, 110, 111, 109, 110, 1000)  # gapped up 10 from prev close 100
    assert atr_pct(c) > 0.02


def test_percentile_ranks():
    r = percentile_ranks({"a": 1.0, "b": 5.0, "c": 3.0})
    assert (r["a"], r["c"], r["b"]) == (0.0, 0.5, 1.0)
    assert percentile_ranks({"a": 1.0}) == {"a": 1.0}


def test_news_aggregation_signs_and_saturation():
    tags = [NewsTag("AAA", 0.8, 0.9), NewsTag("AAA", 0.6, 0.9), NewsTag("BBB", -0.5, 0.5)]
    n = news_by_symbol(tags)
    assert n["AAA"][0] == 1.0 and n["AAA"][1] > 0  # saturates at 1
    assert n["BBB"][1] < 0 and n["BBB"][0] == pytest.approx(0.25)


def test_stage1_prefers_volatile_and_newsworthy():
    atrs = {"AAA": 0.04, "BBB": 0.02, "CCC": 0.01}
    out = rank_stage1(atrs, [NewsTag("CCC", 0.9, 0.9)], top_n=2)
    # AAA: top ATR; CCC: lowest ATR but strong news beats BBB's middling ATR
    assert [c.symbol for c in out] == ["AAA", "CCC"]


def s1(sym, atr=0.02, news=0.0, sent=0.0):
    return Candidate(sym, atr, news, sent)


def test_stage2_gap_drives_rank_and_bias():
    cands = [s1("AAA"), s1("BBB"), s1("CCC")]
    quotes = {"AAA": (103.0, 100.0), "BBB": (100.1, 100.0), "CCC": (97.0, 100.0)}
    out = rank_stage2(cands, quotes, top_n=3, w=Weights(min_price=50))
    assert {c.symbol for c in out[:2]} == {"AAA", "CCC"}  # the big gaps
    by = {c.symbol: c for c in out}
    assert by["AAA"].bias == "long" and by["CCC"].bias == "short" and by["BBB"].bias == "neutral"
    assert by["AAA"].gap_pct == pytest.approx(0.03)


def test_stage2_drops_missing_cheap_and_bad_quotes():
    cands = [s1("AAA"), s1("BBB"), s1("CCC")]
    quotes = {"AAA": (103.0, 100.0), "BBB": (20.0, 19.0), "CCC": (50.0, 0.0)}
    out = rank_stage2(cands, quotes, top_n=5)  # default min_price 100
    assert [c.symbol for c in out] == ["AAA"]


def test_conflicting_news_and_gap_gives_neutral_bias():
    out = rank_stage2([s1("AAA", news=0.8, sent=-0.9)], {"AAA": (103.0, 100.0)}, 1,
                      Weights(min_price=50))
    assert out[0].bias == "neutral"


# --- sources -----------------------------------------------------------
RSS = """<rss><channel>
<item><title>Alpha Industries wins big order</title><pubDate>Mon, 26 Oct 2026 02:30:00 GMT</pubDate></item>
<item><title>Old story</title><pubDate>Sat, 24 Oct 2026 02:30:00 GMT</pubDate></item>
</channel></rss>"""
ATOM = """<feed xmlns="http://www.w3.org/2005/Atom"><entry><title>Beta Bank probe</title>
<updated>2026-10-26T03:00:00Z</updated></entry></feed>"""


def test_parse_rss_and_atom_with_ist_conversion():
    (a, b) = parse_feed(RSS, "s")
    assert a.published == datetime(2026, 10, 26, 8, 0)  # 02:30 GMT -> 08:00 IST
    (c,) = parse_feed(ATOM, "s")
    assert c.title == "Beta Bank probe" and c.published == datetime(2026, 10, 26, 8, 30)


def test_collect_dedups_filters_old_and_survives_dead_source():
    good = RssSource("g", "u1", fetch=lambda u: RSS)
    dup = RssSource("d", "u2", fetch=lambda u: RSS)

    def boom(u):
        raise OSError("down")

    dead = RssSource("x", "u3", fetch=boom)
    items = collect([good, dup, dead], since=datetime(2026, 10, 25, 14, 30))
    assert [i.title for i in items] == ["Alpha Industries wins big order"]


def test_malicious_xml_is_rejected_not_expanded():
    evil = '<!DOCTYPE x [<!ENTITY a "boom">]><rss><channel><item><title>&a;</title></item></channel></rss>'
    assert RssSource("e", "u", fetch=lambda u: evil).items() == []


# --- taggers -----------------------------------------------------------
def test_keyword_tagger_matches_name_or_symbol_with_sign():
    items = [NewsItem("Alpha Industries shares surge after record profit", "s"),
             NewsItem("BBB faces SEBI order, probe widens", "s"),
             NewsItem("Weather is nice", "s")]
    tags = {t.symbol: t for t in KeywordTagger().tag(items, UNIVERSE)}
    assert tags["AAA"].sentiment > 0 and tags["BBB"].sentiment < 0 and "CCC" not in tags
    assert max(t.confidence for t in tags.values()) <= 0.4  # crude tagger stays low-confidence
    wins = KeywordTagger().tag([NewsItem("Alpha Industries wins big order from NHAI", "s")], UNIVERSE)
    assert wins[0].sentiment > 0


class StubClient:
    def __init__(self, text):
        self.text = text
        self.messages = self

    def create(self, **kw):
        self.kw = kw
        return type("R", (), {"content": [type("C", (), {"text": self.text})()]})()


def test_claude_tagger_validates_and_clamps_output():
    items = [NewsItem("h0", "s"), NewsItem("h1", "s")]
    reply = """Here you go:
    [{"headline": 0, "symbol": "AAA", "sentiment": 5, "confidence": 2, "catalyst": "order win"},
     {"headline": 1, "symbol": "FAKE", "sentiment": 0.5, "confidence": 0.5},
     {"headline": 9, "symbol": "BBB", "sentiment": 0.5, "confidence": 0.5},
     {"headline": 1, "symbol": "bbb", "sentiment": -0.4, "confidence": 0.7}, {"oops": 1}]"""
    tags = ClaudeTagger(StubClient(reply)).tag(items, UNIVERSE)
    assert [(t.symbol, t.sentiment, t.confidence) for t in tags] == [("AAA", 1.0, 1.0),
                                                                     ("BBB", -0.4, 0.7)]


def test_claude_tagger_survives_garbage():
    assert ClaudeTagger(StubClient("no json here")).tag([NewsItem("h", "s")], UNIVERSE) == []
    assert ClaudeTagger(StubClient("[not json]")).tag([NewsItem("h", "s")], UNIVERSE) == []


# --- agent end to end --------------------------------------------------
def daily_rows(rng):
    out, d = [], datetime(2026, 9, 1)
    for i in range(20):
        out.append({"date": (d + timedelta(days=i)).strftime("%Y-%m-%dT00:00:00+0530"),
                    "open": 100, "high": 100 + rng / 2, "low": 100 - rng / 2, "close": 100,
                    "volume": 1})
    return out


def make_agent(tmp_path, tagger=None, fake=None):
    fake = fake or FakeKite()
    fake.tokens = {"AAA": 1, "BBB": 2, "CCC": 3}
    fake.candles = {1: daily_rows(5.0), 2: daily_rows(2.0), 3: daily_rows(1.0)}
    fake.quotes = {"NSE:AAA": {"last_price": 104.0, "ohlc": {"close": 100.0}},
                   "NSE:BBB": {"last_price": 100.2, "ohlc": {"close": 100.0}},
                   "NSE:CCC": {"last_price": 97.0, "ohlc": {"close": 100.0}}}
    src = RssSource("s", "u", fetch=lambda u: RSS)
    agent = PreMarketAgent(fake, UNIVERSE, [src], tagger or KeywordTagger(), now=lambda: NOW,
                           sleep=lambda s: None, out_dir=tmp_path, stage1_n=3, final_n=2)
    return agent, fake


def test_agent_two_stage_flow_and_audit_files(tmp_path):
    agent, fake = make_agent(tmp_path)
    s1_ = agent.stage1()
    assert s1_.symbols[0] == "AAA"  # highest ATR plus an order-win headline
    s2_ = agent.stage2(s1_)
    assert len(s2_.candidates) == 2 and s2_.candidates[0].symbol == "AAA"
    assert s2_.candidates[0].bias == "long"
    saved = json.loads((tmp_path / "2026-10-26" / "stage2.json").read_text())
    assert saved["stage"] == "stage2" and saved["candidates"][0]["symbol"] == "AAA"
    s1_file = json.loads((tmp_path / "2026-10-26" / "stage1.json").read_text())
    assert s1_file["headlines"] == ["Alpha Industries wins big order"]


def test_agent_falls_back_when_llm_tagger_fails(tmp_path):
    class Broken:
        def tag(self, items, universe):
            raise RuntimeError("api down")

    agent, _ = make_agent(tmp_path, tagger=Broken())
    wl = agent.stage1()
    assert wl.symbols  # still produced a list
    assert wl.candidates[0].news_score > 0  # keyword fallback saw the headline


def test_agent_skips_symbols_with_no_history(tmp_path):
    agent, fake = make_agent(tmp_path)
    fake.candles[3] = daily_rows(1.0)[:5]  # too short for ATR
    assert "CCC" not in agent.stage1().symbols
