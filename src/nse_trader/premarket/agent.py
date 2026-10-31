"""The 8:30 pre-market agent.

stage1 (~8:30): news + daily ATR across the universe -> shortlist of ~25.
stage2 (~9:08, after the pre-open auction price forms): add gap vs previous close
        -> final watchlist of ~8.

Every run is written to disk (inputs and outputs) so the paper-trading record is
auditable and can't be quietly rewritten after the fact.
"""
from __future__ import annotations

import json
import logging
import time as _time
from dataclasses import asdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Callable

from ..kite.broker import as_list
from ..kite.feed import KiteCandleFeed
from ..kite.mcp_client import ToolClient, ToolError
from .models import Watchlist
from .ranker import Weights, atr_pct, rank_stage1, rank_stage2
from .sources import NewsSource, collect
from .tagger import KeywordTagger, Tagger

log = logging.getLogger("nse_trader.premarket")


class PreMarketAgent:
    def __init__(self, tools: ToolClient, universe: dict[str, str], sources: list[NewsSource],
                 tagger: Tagger, *, now: Callable[[], datetime] = datetime.now,
                 sleep: Callable[[float], None] = _time.sleep, out_dir: Path | None = None,
                 weights: Weights = Weights(), stage1_n: int = 25, final_n: int = 8,
                 throttle: float = 0.4, exchange: str = "NSE", atr_period: int = 14,
                 news_lookback_hours: float = 18):
        self.tools, self.universe, self.sources, self.tagger = tools, universe, sources, tagger
        self._now, self._sleep, self.out_dir = now, sleep, out_dir
        self.w, self.stage1_n, self.final_n = weights, stage1_n, final_n
        self.throttle, self.exchange = throttle, exchange  # Kite historical API: ~3 req/s
        self.atr_period, self.lookback_h = atr_period, news_lookback_hours

    # ------------------------------------------------------------------
    def stage1(self) -> Watchlist:
        now = self._now()
        items = collect(self.sources, since=now - timedelta(hours=self.lookback_h))
        try:
            tags = self.tagger.tag(items, self.universe)
        except Exception as e:  # LLM outage must not cancel the day
            log.warning("tagger failed (%s); falling back to keyword tagger", e)
            tags = KeywordTagger().tag(items, self.universe)

        atrs = self._atrs(now)
        cands = rank_stage1(atrs, tags, self.stage1_n, self.w)
        wl = Watchlist(now, "stage1", cands, news_count=len(items))
        self._save(wl, tags=tags, headlines=[i.title for i in items])
        return wl

    def stage2(self, stage1: Watchlist) -> Watchlist:
        now = self._now()
        quotes = self._preopen_quotes(stage1.symbols)
        cands = rank_stage2(stage1.candidates, quotes, self.final_n, self.w)
        wl = Watchlist(now, "stage2", cands, news_count=stage1.news_count)
        self._save(wl, quotes_seen=len(quotes))
        return wl

    # ------------------------------------------------------------------
    def _atrs(self, now: datetime) -> dict[str, float]:
        feed = KiteCandleFeed(self.tools, list(self.universe), exchange=self.exchange)
        out: dict[str, float] = {}
        for sym in self.universe:
            try:
                span = max(45, self.atr_period * 3)  # calendar days; covers weekends/holidays
                daily = feed.history(sym, now - timedelta(days=span), now, interval="day")
                daily = [c for c in daily if c.ts.date() < now.date()]  # completed days only
                a = atr_pct(daily, self.atr_period)
                if a is not None:
                    out[sym] = a
            except (ToolError, ValueError) as e:
                log.warning("no ATR for %s: %s", sym, e)
            self._sleep(self.throttle)
        return out

    def _preopen_quotes(self, symbols: list[str]) -> dict[str, tuple[float, float]]:
        """symbol -> (indicative price, previous close). Before the open, Kite's
        ohlc.close is the previous session's close."""
        res = self.tools.call("get_quotes",
                              {"instruments": [f"{self.exchange}:{s}" for s in symbols]})
        data = res if isinstance(res, dict) else {}
        out = {}
        for key, q in data.items():
            try:
                sym = key.split(":", 1)[1]
                price, prev = float(q["last_price"]), float(q["ohlc"]["close"])
                if price > 0 and prev > 0:
                    out[sym] = (price, prev)
            except (KeyError, TypeError, ValueError, IndexError):
                continue
        return out

    def _save(self, wl: Watchlist, **extra) -> None:
        if self.out_dir is None:
            return
        day = Path(self.out_dir) / wl.created_at.strftime("%Y-%m-%d")
        day.mkdir(parents=True, exist_ok=True)
        payload = {"created_at": wl.created_at, "stage": wl.stage, "news_count": wl.news_count,
                   "candidates": [asdict(c) for c in wl.candidates],
                   **{k: [asdict(x) if hasattr(x, "__dataclass_fields__") else x for x in v]
                      if isinstance(v, list) else v for k, v in extra.items()}}
        (day / f"{wl.stage}.json").write_text(json.dumps(payload, indent=2, default=str))
