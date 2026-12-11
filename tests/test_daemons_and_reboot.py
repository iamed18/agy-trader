from __future__ import annotations

import json
import logging
import plistlib
import shutil
import sys
import threading
import types
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import pytest
import respx
import structlog
import yaml
from alpaca.trading.enums import QueryOrderStatus

from agy_ops.daemons import (
    MarketDataDaemon,
    NewsNlpDaemon,
    TraderDaemon,
    configure_daemon_logging,
    get_process_rss_mb,
    is_us_market_open_fallback,
    wait_for_network,
)
from agy_ops.deploy.service_manifests import (
    DEFAULT_SERVICE_SPECS,
    render_launchd_plist,
    render_systemd_unit,
    write_service_manifests,
)
from agy_trader.core.config import EnvSettings, load_app_config, load_universe
from agy_trader.core.control_plane import ControlPlane
from agy_trader.core.models import (
    EarningsEvent,
    MacroPoint,
    NewsArticle,
    OrderSide,
    ProposedOrder,
    RiskVerdict,
    SecFilingEvent,
    ensure_utc,
)
from agy_trader.data.providers import (
    EarningsProvider,
    EtfHoldingsProvider,
    MacroProvider,
    MarketDataProvider,
    NewsProvider,
    SecFilingsProvider,
)
from agy_trader.data.synthetic import generate_synthetic_dataset
from agy_trader.execution.alpaca_broker import AlpacaBroker, build_client_order_id
from agy_trader.nlp.sentiment import LexiconSentimentScorer
from agy_trader.storage.db import StateDB
from agy_trader.storage.parquet_store import ParquetBarStore

REPO_CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"


@dataclass
class _FakeAccount:
    equity: str = "100000.00"
    cash: str = "50000.00"
    buying_power: str = "150000.00"
    last_equity: str = "100000.00"


@dataclass
class _FakePosition:
    symbol: str
    qty: str
    avg_entry_price: str
    current_price: str
    unrealized_pl: str
    side: str = "long"


@dataclass
class _FakeOrder:
    id: str
    client_order_id: str
    symbol: str
    side: str
    order_type: str
    qty: str
    status: str = "new"
    filled_qty: str = "0"
    filled_avg_price: str | None = None
    limit_price: str | None = None
    stop_price: str | None = None


@dataclass
class _FakeQuote:
    bid_price: float
    ask_price: float


class _CrashProcess(BaseException):
    """Simulates SIGKILL/power-loss mid-execution (not caught by except Exception)."""


class _NotFoundError(Exception):
    status_code = 404


class _FakeTradingClient:
    def __init__(self) -> None:
        self.account = _FakeAccount()
        self.positions: list[_FakePosition] = []
        self.orders_by_id: dict[str, _FakeOrder] = {}
        self.orders_by_cid: dict[str, _FakeOrder] = {}
        self.submitted_requests: list[Any] = []
        self.canceled_ids: list[str] = []
        self.closed = False
        self._seq = 0
        self.clock_open: bool | None = None
        self.crash_after_submit_count: int | None = None

        class _Sess:
            def __init__(self, outer: _FakeTradingClient) -> None:
                self.outer = outer

            def close(self) -> None:
                self.outer.closed = True

        self._session = _Sess(self)

    def get_clock(self) -> Any:
        if self.clock_open is None:
            raise RuntimeError("clock unavailable")
        return types.SimpleNamespace(is_open=self.clock_open)

    def get_account(self) -> _FakeAccount:
        return self.account

    def get_all_positions(self) -> list[_FakePosition]:
        return list(self.positions)

    def get_orders(self, filter: Any = None) -> list[_FakeOrder]:
        open_statuses = {
            "new",
            "accepted",
            "partially_filled",
            "pending_new",
            "pending_cancel",
            "pending_replace",
            "held",
            "stopped",
        }
        status_filter = getattr(filter, "status", QueryOrderStatus.OPEN)
        orders = list(self.orders_by_id.values())
        if status_filter == QueryOrderStatus.OPEN:
            return [o for o in orders if o.status in open_statuses]
        return orders

    def get_order_by_client_id(self, client_order_id: str) -> _FakeOrder:
        order = self.orders_by_cid.get(client_order_id)
        if order is None:
            raise _NotFoundError(client_order_id)
        return order

    def get_order_by_id(self, order_id: str) -> _FakeOrder:
        order = self.orders_by_id.get(order_id)
        if order is None:
            raise _NotFoundError(order_id)
        return order

    def submit_order(self, req: Any) -> _FakeOrder:
        self.submitted_requests.append(req)
        self._seq += 1
        oid = f"brk-{self._seq}"
        cid = str(getattr(req, "client_order_id", oid))
        sym = str(getattr(req, "symbol", "")).upper()
        side = str(getattr(getattr(req, "side", ""), "value", getattr(req, "side", ""))).lower()
        qty = float(getattr(req, "qty", 0.0))
        limit_px = getattr(req, "limit_price", None)
        stop_px = getattr(req, "stop_price", None)

        if stop_px is not None:
            order = _FakeOrder(
                id=oid,
                client_order_id=cid,
                symbol=sym,
                side=side,
                order_type="stop",
                qty=str(qty),
                status="new",
                stop_price=str(stop_px),
            )
        else:
            fill_px = float(limit_px) if limit_px is not None else 100.0
            order = _FakeOrder(
                id=oid,
                client_order_id=cid,
                symbol=sym,
                side=side,
                order_type="limit" if limit_px is not None else "market",
                qty=str(qty),
                status="filled",
                filled_qty=str(qty),
                filled_avg_price=str(fill_px),
                limit_price=str(limit_px) if limit_px is not None else None,
            )

        self.orders_by_id[oid] = order
        self.orders_by_cid[cid] = order
        if (
            self.crash_after_submit_count is not None
            and len(self.submitted_requests) >= self.crash_after_submit_count
        ):
            self.crash_after_submit_count = None
            raise _CrashProcess("Simulated mid-rebalance crash")
        return order

    def cancel_order_by_id(self, order_id: str) -> None:
        self.canceled_ids.append(order_id)
        if order_id in self.orders_by_id:
            self.orders_by_id[order_id].status = "canceled"


class _FakeQuoteClient:
    def __init__(self, prices: dict[str, float] | None = None) -> None:
        self.prices = prices or {}

    def get_stock_latest_quote(self, req: Any) -> dict[str, _FakeQuote]:
        syms = req.symbol_or_symbols
        if isinstance(syms, str):
            syms = [syms]
        out: dict[str, _FakeQuote] = {}
        for s in syms:
            px = self.prices.get(s.upper(), 100.0)
            out[s.upper()] = _FakeQuote(bid_price=px * 0.999, ask_price=px * 1.001)
        return out


class _StubMarketProvider(MarketDataProvider):
    def __init__(self, bars_map: dict[str, pd.DataFrame]) -> None:
        self.bars_map = bars_map
        self.calls: list[tuple[list[str], datetime, datetime]] = []

    def fetch_bars(
        self,
        symbols: list[str],
        start: datetime,
        end: datetime,
        timeframe: str = "1d",
    ) -> dict[str, pd.DataFrame]:
        self.calls.append((list(symbols), start, end))
        return {
            s: self.bars_map[s].copy()
            for s in symbols
            if s in self.bars_map
        }


class _StubMacroProvider(MacroProvider):
    def fetch_macro(self, start_date: date, end_date: date) -> list[MacroPoint]:
        return [
            MacroPoint(as_of_date=end_date, series_id="DGS3MO", value=4.25),
            MacroPoint(as_of_date=end_date, series_id="VIXCLS", value=16.5),
        ]


class _StubEarningsProvider(EarningsProvider):
    def fetch_earnings(self, symbols: list[str]) -> list[EarningsEvent]:
        return [EarningsEvent(symbol=symbols[0], earnings_date=date(2026, 12, 1))] if symbols else []


class _StubSecProvider(SecFilingsProvider):
    def fetch_filings(
        self, symbols: list[str], start: datetime, end: datetime
    ) -> list[SecFilingEvent]:
        if not symbols:
            return []
        return [
            SecFilingEvent(
                accession_number="0001-26-000001",
                symbol=symbols[0],
                cik="0000320193",
                form_type="4",
                accepted_at=end - timedelta(hours=2),
                net_insider_buy_usd=250_000.0,
                insider_buyer_count=1,
            )
        ]


class _StubNewsProvider(NewsProvider):
    def __init__(self, articles: list[NewsArticle]) -> None:
        self.articles = articles
        self.calls = 0

    def fetch_news(self, symbols: list[str], start: datetime, end: datetime) -> list[NewsArticle]:
        self.calls += 1
        return list(self.articles)


class _StubEtfHoldingsProvider(EtfHoldingsProvider):
    def fetch_etf_holdings(self, symbols: list[str]) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        for sym in symbols:
            if sym in {"TLT", "GLD"}:
                out[sym] = {}
            else:
                out[sym] = {"AAPL": 0.08, "MSFT": 0.07}
        return out


def _make_daily_bars(symbol: str, n_bars: int, end_dt_utc: datetime, base_price: float = 100.0) -> pd.DataFrame:
    dates = pd.bdate_range(end=end_dt_utc.date(), periods=n_bars)
    closes = [base_price + i * 0.25 for i in range(n_bars)]
    return pd.DataFrame(
        {
            "timestamp": [
                datetime(d.year, d.month, d.day, 21, 0, tzinfo=UTC) for d in dates
            ],
            "open": [c * 0.995 for c in closes],
            "high": [c * 1.008 for c in closes],
            "low": [c * 0.992 for c in closes],
            "close": closes,
            "volume": [1_000_000.0] * n_bars,
            "vwap": closes,
        }
    )


def test_common_helpers_rss_market_clock_and_network_backoff(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rss = get_process_rss_mb()
    assert isinstance(rss, float)
    assert rss > 0.0

    # Cross-platform RSS scaling check
    fake_rusage = types.SimpleNamespace(ru_maxrss=104857600)  # 100 MB in bytes, or ~102400 MB in KB
    monkeypatch.setattr("agy_ops.daemons.common.resource.getrusage", lambda _who: fake_rusage)
    monkeypatch.setattr("agy_ops.daemons.common.sys.platform", "darwin")
    assert get_process_rss_mb() == 100.0
    monkeypatch.setattr("agy_ops.daemons.common.sys.platform", "linux")
    assert get_process_rss_mb() == round(104857600 / 1024.0, 2)

    # NYSE open/closed checks (EST = UTC-5 in Nov)
    assert is_us_market_open_fallback(datetime(2026, 11, 20, 14, 30, tzinfo=UTC)) is True  # 09:30 ET
    assert is_us_market_open_fallback(datetime(2026, 11, 20, 14, 29, tzinfo=UTC)) is False  # 09:29 ET
    assert is_us_market_open_fallback(datetime(2026, 11, 20, 21, 0, tzinfo=UTC)) is False  # 16:00 ET
    assert is_us_market_open_fallback(datetime(2026, 11, 21, 16, 0, tzinfo=UTC)) is False  # Saturday
    assert is_us_market_open_fallback(datetime(2026, 11, 26, 16, 0, tzinfo=UTC)) is False  # Thanksgiving

    # Exponential backoff network wait: fail 3 times, succeed on 4th
    attempts = 0
    sleeps: list[float] = []

    def flaky_check() -> bool:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise OSError("DNS unavailable")
        return attempts >= 4

    ok = wait_for_network(
        flaky_check,
        max_wait_seconds=60.0,
        base_delay=2.0,
        sleep_fn=sleeps.append,
    )
    assert ok is True
    assert attempts == 4
    assert sleeps == [2.0, 4.0, 8.0]

    # Timeout when network stays down
    sleeps_fail: list[float] = []
    assert (
        wait_for_network(
            lambda: False,
            max_wait_seconds=10.0,
            base_delay=2.0,
            sleep_fn=sleeps_fail.append,
        )
        is False
    )
    assert sum(sleeps_fail) == pytest.approx(10.0)

    # Stop event aborts immediately
    stop = threading.Event()
    stop.set()
    assert wait_for_network(lambda: False, stop_event=stop, sleep_fn=lambda _: None) is False


def test_daemon_wal_integrity_failure_records_critical(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    db = StateDB(data_dir / "state.db")
    daemon = MarketDataDaemon(
        EnvSettings(agy_data_dir=data_dir, agy_config_dir=REPO_CONFIG_DIR),
        data_dir,
        REPO_CONFIG_DIR,
        db=db,
        network_check_fn=lambda: True,
    )
    daemon.verify_wal_integrity()

    # Simulate WAL failure
    db.check_wal_integrity = lambda: (False, "database disk image is malformed")  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="WAL integrity check failed"):
        daemon.startup(now_utc=datetime(2026, 11, 20, 15, 0, tzinfo=UTC))

    hbs = db.get_daemon_heartbeats()
    assert hbs["market-data"]["status"] == "critical"
    events = db.get_daemon_events(daemon_name="market-data", event_type="error")
    assert len(events) == 1
    assert events[0]["details"]["kind"] == "wal_integrity_failed"


def test_market_data_daemon_boot_gapfill_eod_and_corporate_action(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    universe = load_universe(REPO_CONFIG_DIR)
    symbols = [u.symbol for u in universe]
    boot_dt = datetime(2026, 11, 20, 13, 0, tzinfo=UTC)  # 08:00 ET (pre-market)

    bars_map = {sym: _make_daily_bars(sym, 310, boot_dt - timedelta(days=1)) for sym in symbols}
    market_prov = _StubMarketProvider(bars_map)
    db = StateDB(data_dir / "state.db")
    bar_store = ParquetBarStore(data_dir / "parquet")

    daemon = MarketDataDaemon(
        EnvSettings(agy_data_dir=data_dir, agy_config_dir=REPO_CONFIG_DIR),
        data_dir,
        REPO_CONFIG_DIR,
        db=db,
        bar_store=bar_store,
        market_provider=market_prov,
        macro_provider=_StubMacroProvider(),
        earnings_provider=_StubEarningsProvider(),
        sec_provider=_StubSecProvider(),
        etf_holdings_provider=_StubEtfHoldingsProvider(),
        network_check_fn=lambda: True,
        min_bars_required=300,
    )
    daemon.startup(now_utc=boot_dt)

    # All 50 symbols should now have >= 300 bars
    assert len(bar_store.list_symbols("1d")) == len(symbols)
    assert len(bar_store.load_bars("SPY", "1d")) >= 300
    assert db.get_daemon_events(daemon_name="market-data", event_type="boot")
    assert db.get_latest_macro_points(["DGS3MO"])["DGS3MO"].value == 4.25

    # Weekend closed cycle -> idle_market_closed
    sat_res = daemon.run_once(now_utc=datetime(2026, 11, 21, 16, 0, tzinfo=UTC))
    assert sat_res["status"] == "idle_market_closed"
    assert sat_res["eod_ran"] is False

    # Post-16:05 ET Friday EOD sync + corporate action mismatch handling
    bad_spy = bars_map["SPY"].copy()
    bad_spy["close"] = bad_spy["close"] * 0.5  # > 1e-4 diff triggers CorporateActionMismatchError
    bad_spy["low"] = bad_spy["low"] * 0.5
    bad_spy["open"] = bad_spy["open"] * 0.5
    bad_spy["high"] = bad_spy["high"] * 0.5
    bad_spy["vwap"] = bad_spy["vwap"] * 0.5
    market_prov.bars_map["SPY"] = bad_spy

    eod_dt = datetime(2026, 11, 20, 21, 10, tzinfo=UTC)  # 16:10 ET
    eod_res = daemon.run_once(now_utc=eod_dt)
    assert eod_res["eod_ran"] is True
    assert eod_res["alerts_count"] == 1
    assert db.get_daemon_events(daemon_name="market-data", event_type="error") == []
    rebackfills = db.get_daemon_events(
        daemon_name="market-data", event_type="corporate_action_rebackfill"
    )
    ca_rebackfills = [e for e in rebackfills if e["details"].get("kind") == "corporate_action_mismatch"]
    assert ca_rebackfills
    assert ca_rebackfills[-1]["details"].get("rebackfilled") is True
    assert ca_rebackfills[-1]["details"].get("rebackfilled_rows") == len(bad_spy)
    # Verify SPY was atomically replaced with the adjusted bars
    reloaded_spy = bar_store.load_bars("SPY", "1d")
    assert len(reloaded_spy) == len(bad_spy)
    assert float(reloaded_spy["close"].iloc[-1]) == pytest.approx(
        float(bad_spy["close"].iloc[-1])
    )
    # Verify a full-history re-fetch was issued for SPY (not just the 7-day EOD window)
    spy_refetch_calls = [c for c in market_prov.calls if c[0] == ["SPY"]]
    assert spy_refetch_calls
    assert (spy_refetch_calls[-1][2] - spy_refetch_calls[-1][1]).days >= 500

    # Short/truncated refetch must NOT overwrite existing history and MUST record an error event
    short_spy = bad_spy.tail(10).copy()
    short_spy["close"] = short_spy["close"] * 0.9
    short_spy["low"] = short_spy["low"] * 0.9
    short_spy["open"] = short_spy["open"] * 0.9
    short_spy["high"] = short_spy["high"] * 0.9
    short_spy["vwap"] = short_spy["vwap"] * 0.9
    market_prov.bars_map["SPY"] = short_spy
    saved_short, alerts_short = daemon._save_daily_bars_safe(
        {"SPY": short_spy}, now_utc=eod_dt + timedelta(days=1)
    )
    assert saved_short == 0
    assert len(alerts_short) == 1
    assert len(bar_store.load_bars("SPY", "1d")) == len(bad_spy)
    ca_errs = db.get_daemon_events(daemon_name="market-data", event_type="error")
    assert len(ca_errs) == 1
    assert ca_errs[0]["details"].get("kind") == "corporate_action_mismatch"
    assert ca_errs[0]["details"].get("rebackfilled") is False
    assert "short_refetch" in str(ca_errs[0]["details"].get("rebackfill_error", ""))

    # Calling run_once again same session does not re-run EOD sync
    eod_res_2 = daemon.run_once(now_utc=datetime(2026, 11, 20, 21, 20, tzinfo=UTC))
    assert eod_res_2["eod_ran"] is False


def test_news_nlp_daemon_batches_gc_and_forward_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = tmp_path / "data"
    db = StateDB(data_dir / "state.db")
    now = datetime(2026, 11, 20, 15, 0, tzinfo=UTC)

    model_articles = [
        NewsArticle(
            article_id=f"alp:{i}",
            published_at=now - timedelta(minutes=i + 1),
            headline=f"AAPL beats estimates on strong demand #{i}",
            source="benzinga",
            symbols=["AAPL"],
        )
        for i in range(3)
    ]
    fh_articles = [
        NewsArticle(
            article_id="fh:1",
            published_at=now - timedelta(minutes=10),
            headline="MSFT raises guidance on cloud growth",
            source="finnhub",
            symbols=["MSFT"],
        )
    ]
    rss_articles = [
        NewsArticle(
            article_id="rss:fed:1",
            published_at=now - timedelta(minutes=15),
            headline="Federal Reserve issues FOMC statement",
            source="rss:fed_fomc",
            symbols=["SPY", "TLT"],
        )
    ]
    yf_articles = [
        NewsArticle(
            article_id="yf:spy:1",
            published_at=now - timedelta(minutes=20),
            headline="SPY ETF inflows accelerate",
            source="yfinance_news",
            symbols=["SPY"],
        )
    ]

    # Mock torch MPS cache to verify release_memory invokes empty_cache when torch is loaded
    mps_calls = 0

    def _empty_mps() -> None:
        nonlocal mps_calls
        mps_calls += 1

    fake_torch = types.SimpleNamespace(
        backends=types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: True)),
        mps=types.SimpleNamespace(empty_cache=_empty_mps),
        cuda=types.SimpleNamespace(is_available=lambda: False, empty_cache=lambda: None),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    daemon = NewsNlpDaemon(
        EnvSettings(agy_data_dir=data_dir, agy_config_dir=REPO_CONFIG_DIR, nlp_backend="lexicon"),
        data_dir,
        REPO_CONFIG_DIR,
        db=db,
        alpaca_news_provider=_StubNewsProvider(model_articles),
        finnhub_news_provider=_StubNewsProvider(fh_articles),
        rss_collector=lambda: rss_articles,
        yfinance_collector=lambda _syms: yf_articles,
        scorer=LexiconSentimentScorer(),
        network_check_fn=lambda: True,
        score_batch_size=2,
    )
    daemon.startup(now_utc=now)
    res = daemon.run_once(now_utc=now)

    assert res["articles_saved"] == 6
    assert res["articles_scored"] == 6
    assert res["unscored_remaining"] == 0
    assert mps_calls >= 3  # 6 articles / batch_size 2 -> 3 batches + end of cycle

    # Forward-only sources remain excluded from modeling queries!
    modeling_news = db.get_all_scored_news(include_forward_only=False)
    assert len(modeling_news) == 4
    assert all(a.source in {"benzinga", "finnhub"} for a in modeling_news)

    hbs = db.get_daemon_heartbeats()
    assert hbs["news-nlp"]["details"]["unscored_remaining"] == 0
    assert hbs["news-nlp"]["details"]["rss_mb"] > 0


def test_trader_daemon_reconcile_stop_repair_crash_idempotency_and_kill_switch(
    tmp_path: Path,
) -> None:
    data_dir = tmp_path / "data"
    db = StateDB(data_dir / "state.db")
    bar_store = ParquetBarStore(data_dir / "parquet")
    universe = load_universe(REPO_CONFIG_DIR)
    generate_synthetic_dataset(universe=universe, bar_store=bar_store, db=db, days=320, seed=42)

    # Seed scored news using lexicon-v1
    from agy_trader.cli.main import _score_unscored_news

    _score_unscored_news(db, LexiconSentimentScorer())

    # Determine latest synthetic bar date so 15:40 ET runs on an NYSE trading day with fresh marks
    spy_df = bar_store.load_bars("SPY", "1d")
    last_bar_date = ensure_utc(spy_df["timestamp"].iloc[-1].to_pydatetime()).date()
    rebal_now = datetime(last_bar_date.year, last_bar_date.month, last_bar_date.day, 20, 45, tzinfo=UTC)

    # Add an existing position with NO resting stop to verify startup auto-repair!
    tc = _FakeTradingClient()
    tc.clock_open = True
    tc.positions = [
        _FakePosition(
            symbol="AAPL",
            qty="10",
            avg_entry_price="180.0",
            current_price="185.0",
            unrealized_pl="50.0",
        )
    ]
    qc = _FakeQuoteClient({u.symbol: float(bar_store.load_bars(u.symbol, "1d")["close"].iloc[-1]) for u in universe})
    settings = EnvSettings(
        alpaca_api_key="paper-key",
        alpaca_secret_key="paper-secret",
        alpaca_paper=True,
        nlp_backend="lexicon",
        agy_data_dir=data_dir,
        agy_config_dir=REPO_CONFIG_DIR,
    )
    broker = AlpacaBroker(
        settings,
        db,
        trading_client=tc,
        quote_client=qc,
        limit_timeout_seconds=0.0,
        poll_interval_seconds=0.0,
        sleep_fn=lambda _: None,
        now_fn=lambda: rebal_now,
    )

    daemon = TraderDaemon(
        settings,
        data_dir,
        REPO_CONFIG_DIR,
        db=db,
        bar_store=bar_store,
        broker=broker,
        network_check_fn=lambda: True,
    )
    daemon.startup(now_utc=rebal_now - timedelta(hours=1))

    # Missing GTC stop for AAPL must have been repaired on startup!
    db_pos = {p["symbol"]: p for p in db.get_live_positions()}
    assert "AAPL" in db_pos
    assert db_pos["AAPL"]["stop_order_id"] is not None
    assert db_pos["AAPL"]["stop_price"] is not None

    # Simulate a crash mid-rebalance after the 1st new order submission!
    # Clear existing submitted requests counter after boot stop
    boot_submits = len(tc.submitted_requests)
    tc.crash_after_submit_count = boot_submits + 1
    with pytest.raises(_CrashProcess, match="Simulated mid-rebalance crash"):
        daemon.run_once(now_utc=rebal_now)

    assert not db.has_session_rebalance_completed(last_bar_date.isoformat(), "15:40")
    submits_after_crash = len(tc.submitted_requests)
    assert submits_after_crash == boot_submits + 1
    crashed_cid = tc.submitted_requests[-1].client_order_id

    # Restart a fresh TraderDaemon and re-run 15:40 ET rebalance -> must adopt crashed order, ZERO duplicate submits!
    broker2 = AlpacaBroker(
        settings,
        db,
        trading_client=tc,
        quote_client=qc,
        limit_timeout_seconds=0.0,
        poll_interval_seconds=0.0,
        sleep_fn=lambda _: None,
        now_fn=lambda: rebal_now,
    )
    daemon2 = TraderDaemon(
        settings,
        data_dir,
        REPO_CONFIG_DIR,
        db=db,
        bar_store=bar_store,
        broker=broker2,
        network_check_fn=lambda: True,
    )
    daemon2.startup(now_utc=rebal_now)
    res1 = daemon2.run_once(now_utc=rebal_now)
    assert res1["rebalance_ran"] is True
    assert db.has_session_rebalance_completed(last_bar_date.isoformat(), "15:40")

    # Verify crashed client_order_id was submitted ONLY ONCE to TradingClient
    submitted_cids = [getattr(r, "client_order_id", None) for r in tc.submitted_requests]
    assert submitted_cids.count(crashed_cid) == 1

    # Running again in same 15:40 ET window must NOT re-execute rebalance
    submits_before_second_tick = len(tc.submitted_requests)
    res2 = daemon2.run_once(now_utc=rebal_now + timedelta(minutes=2))
    assert res2["rebalance_ran"] is False
    assert res2["snapshot_recorded"] is False  # bounded 30-min snapshot cadence!
    assert len(tc.submitted_requests) == submits_before_second_tick

    # Trigger daily-loss kill-switch past live daily_loss_halt_pct -> auto-pauses ControlPlane!
    halt_pct = load_app_config(REPO_CONFIG_DIR).risk.daily_loss_halt_pct
    breach_eq = round(100_000.0 * (1.0 - halt_pct - 0.01), 2)
    tc.account = _FakeAccount(equity=f"{breach_eq:.2f}", last_equity="100000.00")
    res_ks = daemon2.run_once(now_utc=rebal_now + timedelta(minutes=6))
    assert res_ks["paused"] is True
    assert db.get_control_dials().pause_new_entries is True
    assert res_ks["snapshot_recorded"] is False  # < 30 min elapsed outside closing window

    res_snap = daemon2.run_once(now_utc=rebal_now + timedelta(minutes=31))
    assert res_snap["snapshot_recorded"] is True  # >30 min elapsed

    # Clean shutdown closes broker via broker.close()
    close_calls = 0
    orig_close = broker2.close

    def _spy_close() -> None:
        nonlocal close_calls
        close_calls += 1
        orig_close()

    broker2.close = _spy_close  # type: ignore[method-assign]
    daemon2.shutdown()
    assert close_calls == 1
    assert tc.closed is False  # injected client is caller-owned

    # Ensure snapshots have SPY and EW50 baselines
    snaps = db.get_portfolio_snapshots()
    assert len(snaps) >= 2
    assert snaps[-1]["spy_close"] is not None
    assert snaps[-1]["ew50_index"] is not None

    # Verify build_client_order_id deterministic format
    assert build_client_order_id("2026-11-20", "1540", "AAPL", OrderSide.buy, "p2m0").startswith(
        "agy:20261120:1540:AAPL:B:"
    )


def test_service_manifests_launchd_and_systemd(tmp_path: Path) -> None:
    repo_root = Path("/Users/testtrader/src/agy-trader")
    for spec in DEFAULT_SERVICE_SPECS:
        plist_xml = render_launchd_plist(spec, repo_root=repo_root, username="testtrader")
        parsed = plistlib.loads(plist_xml.encode("utf-8"))
        assert parsed["Label"] == spec.label
        assert parsed["UserName"] == "testtrader"
        assert parsed["GroupName"] == "staff"
        assert parsed["EnvironmentVariables"]["HOME"] == "/Users/testtrader"
        assert parsed["RunAtLoad"] is True
        assert parsed["KeepAlive"] is True
        assert parsed["ThrottleInterval"] == 15
        assert "StandardOutPath" not in parsed
        assert "StandardErrorPath" not in parsed
        assert "daemon" in parsed["ProgramArguments"]

        with_logs = plistlib.loads(
            render_launchd_plist(
                spec,
                repo_root=repo_root,
                username="testtrader",
                log_dir=Path("/private/var/log/agy-trader"),
            ).encode("utf-8")
        )
        assert with_logs["StandardOutPath"] == f"/private/var/log/agy-trader/{spec.name}.stdout.log"
        assert with_logs["StandardErrorPath"] == f"/private/var/log/agy-trader/{spec.name}.stderr.log"

        unit = render_systemd_unit(spec, repo_root=repo_root, username="testtrader")
        assert f"Description={spec.description}" in unit
        assert "Restart=always" in unit

    written_mac = write_service_manifests(
        "macos", tmp_path / "mac", repo_root=repo_root, username="testtrader"
    )
    written_lin = write_service_manifests(
        "systemd", tmp_path / "lin", repo_root=repo_root, username="testtrader"
    )
    assert len(written_mac) == 4
    assert len(written_lin) == 4
    assert all(p.exists() for p in written_mac + written_lin)


def test_c1_per_symbol_staleness_filtering_coverage_and_daily_bar_proxy(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    db = StateDB(data_dir / "state.db")
    bar_store = ParquetBarStore(data_dir / "parquet")
    universe = load_universe(REPO_CONFIG_DIR)
    generate_synthetic_dataset(universe=universe, bar_store=bar_store, db=db, days=320, seed=42)

    from agy_trader.cli.main import _score_unscored_news

    _score_unscored_news(db, LexiconSentimentScorer())

    spy_df = bar_store.load_bars("SPY", "1d")
    last_bar_date = ensure_utc(spy_df["timestamp"].iloc[-1].to_pydatetime()).date()
    rebal_now = datetime(last_bar_date.year, last_bar_date.month, last_bar_date.day, 20, 45, tzinfo=UTC)

    class _SnapClient:
        def __init__(self, snapshots: dict[str, Any]) -> None:
            self.snapshots = snapshots

        def get_stock_snapshot(self, req: Any) -> dict[str, Any]:
            syms = req.symbol_or_symbols
            if isinstance(syms, str):
                syms = [syms]
            return {s: self.snapshots[s] for s in syms if s in self.snapshots}

    base_snapshots: dict[str, Any] = {}
    for u in universe:
        last_close = float(bar_store.load_bars(u.symbol, "1d")["close"].iloc[-1])
        base_snapshots[u.symbol] = types.SimpleNamespace(
            latest_trade=types.SimpleNamespace(price=last_close, timestamp=rebal_now - timedelta(minutes=1)),
            latest_quote=None,
            minute_bar=None,
            daily_bar=types.SimpleNamespace(
                open=last_close * 0.99,
                high=last_close * 1.02,
                low=last_close * 0.98,
                close=last_close,
                volume=500_000.0,
                vwap=last_close * 1.001,
                timestamp=rebal_now - timedelta(minutes=1),
            ),
        )

    # 1) Stale latest_trade on ORCL with fresh latest_quote -> uses freshest timestamp (quote) & passes!
    orcl_px = float(bar_store.load_bars("ORCL", "1d")["close"].iloc[-1])
    base_snapshots["ORCL"] = types.SimpleNamespace(
        latest_trade=types.SimpleNamespace(price=orcl_px * 0.95, timestamp=rebal_now - timedelta(minutes=45)),
        latest_quote=types.SimpleNamespace(
            bid_price=orcl_px * 0.999,
            ask_price=orcl_px * 1.001,
            timestamp=rebal_now - timedelta(seconds=30),
        ),
        minute_bar=None,
        daily_bar=base_snapshots["ORCL"].daily_bar,
    )

    # 2) Truly stale non-benchmark symbol (CRM 40 min old) -> excluded from bars_with_proxy, does NOT poison others!
    crm_px = float(bar_store.load_bars("CRM", "1d")["close"].iloc[-1])
    base_snapshots["CRM"] = types.SimpleNamespace(
        latest_trade=types.SimpleNamespace(price=crm_px, timestamp=rebal_now - timedelta(minutes=40)),
        latest_quote=None,
        minute_bar=None,
        daily_bar=None,
    )

    tc = _FakeTradingClient()
    tc.clock_open = True
    settings = EnvSettings(
        alpaca_api_key="paper-key",
        alpaca_secret_key="paper-secret",
        alpaca_paper=True,
        nlp_backend="lexicon",
        agy_data_dir=data_dir,
        agy_config_dir=REPO_CONFIG_DIR,
    )
    broker = AlpacaBroker(
        settings,
        db,
        trading_client=tc,
        quote_client=_FakeQuoteClient({}),
        limit_timeout_seconds=0.0,
        poll_interval_seconds=0.0,
        sleep_fn=lambda _: None,
        now_fn=lambda: rebal_now,
    )
    snap_client = _SnapClient(base_snapshots)
    daemon = TraderDaemon(
        settings,
        data_dir,
        REPO_CONFIG_DIR,
        db=db,
        bar_store=bar_store,
        broker=broker,
        snapshot_client=snap_client,
        network_check_fn=lambda: True,
    )
    daemon.startup(now_utc=rebal_now - timedelta(hours=1))
    res = daemon.run_once(now_utc=rebal_now)
    assert res["rebalance_ran"] is True
    rebal = res["rebalance"]
    assert rebal["fresh_symbols_count"] == len(universe) - 1  # CRM excluded
    assert rebal["latest_bar_age_minutes"] <= 2.0
    assert rebal["approved_count"] > 0  # Pass-2 entries NOT blocked by 1 stale symbol!

    # Verify M1: real daily_bar OHLCV merged into in-memory proxy bar
    marks, mark_ts, parsed_snaps = daemon._fetch_live_marks(
        [u.symbol for u in universe], broker, {}, rebal_now
    )
    assert marks["ORCL"] == pytest.approx(orcl_px)
    bars_proxy, all_prices, age = daemon._build_bars_with_intraday_proxy(
        symbols=[u.symbol for u in universe],
        universe_symbols={u.symbol for u in universe},
        benchmark_symbol="SPY",
        max_staleness_minutes=15.0,
        live_marks=marks,
        mark_ts=mark_ts,
        snapshots=parsed_snaps,
        now_utc=rebal_now,
    )
    assert "AAPL" in bars_proxy
    assert "CRM" not in bars_proxy
    assert "CRM" in all_prices
    assert age is not None and age <= 2.0
    assert float(bars_proxy["AAPL"]["volume"].iloc[-1]) == 500_000.0

    # 3) Stale SPY benchmark MUST fail closed (latest_bar_age_minutes > 15)
    spy_px = float(bar_store.load_bars("SPY", "1d")["close"].iloc[-1])
    bad_spy_snaps = dict(base_snapshots)
    bad_spy_snaps["SPY"] = types.SimpleNamespace(
        latest_trade=types.SimpleNamespace(price=spy_px, timestamp=rebal_now - timedelta(minutes=45)),
        latest_quote=None,
        minute_bar=None,
        daily_bar=None,
    )
    snap_client.snapshots = bad_spy_snaps
    m_spy, ts_spy, ps_spy = daemon._fetch_live_marks(
        [u.symbol for u in universe], broker, {}, rebal_now
    )
    _, _, spy_stale_age = daemon._build_bars_with_intraday_proxy(
        symbols=[u.symbol for u in universe],
        universe_symbols={u.symbol for u in universe},
        benchmark_symbol="SPY",
        max_staleness_minutes=15.0,
        live_marks=m_spy,
        mark_ts=ts_spy,
        snapshots=ps_spy,
        now_utc=rebal_now,
    )
    assert spy_stale_age is not None and spy_stale_age > 15.0

    # 4) Coverage < 80% (>20% stale non-SPY symbols) MUST fail closed
    low_cov_snaps = dict(base_snapshots)
    stale_batch = [u for u in universe if u.symbol != "SPY"][: max(12, len(universe) // 4)]
    for u in stale_batch:
        px = float(bar_store.load_bars(u.symbol, "1d")["close"].iloc[-1])
        low_cov_snaps[u.symbol] = types.SimpleNamespace(
            latest_trade=types.SimpleNamespace(price=px, timestamp=rebal_now - timedelta(minutes=45)),
            latest_quote=None,
            minute_bar=None,
            daily_bar=None,
        )
    snap_client.snapshots = low_cov_snaps
    m_cov, ts_cov, ps_cov = daemon._fetch_live_marks(
        [u.symbol for u in universe], broker, {}, rebal_now
    )
    _, _, cov_age = daemon._build_bars_with_intraday_proxy(
        symbols=[u.symbol for u in universe],
        universe_symbols={u.symbol for u in universe},
        benchmark_symbol="SPY",
        max_staleness_minutes=15.0,
        live_marks=m_cov,
        mark_ts=ts_cov,
        snapshots=ps_cov,
        now_utc=rebal_now,
    )
    assert cov_age is not None and cov_age > 15.0


def test_c2_market_open_gate_and_early_close_half_day(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    db = StateDB(data_dir / "state.db")
    bar_store = ParquetBarStore(data_dir / "parquet")
    universe = load_universe(REPO_CONFIG_DIR)
    generate_synthetic_dataset(universe=universe, bar_store=bar_store, db=db, days=320, seed=42)

    spy_df = bar_store.load_bars("SPY", "1d")
    last_bar_date = ensure_utc(spy_df["timestamp"].iloc[-1].to_pydatetime()).date()
    rebal_now_1540 = datetime(last_bar_date.year, last_bar_date.month, last_bar_date.day, 20, 45, tzinfo=UTC)

    tc = _FakeTradingClient()
    # Early-close half-day closed at 13:00 ET -> at 15:45 ET clock reports is_open=False!
    tc.clock_open = False
    qc = _FakeQuoteClient({u.symbol: float(bar_store.load_bars(u.symbol, "1d")["close"].iloc[-1]) for u in universe})
    settings = EnvSettings(
        alpaca_api_key="paper-key",
        alpaca_secret_key="paper-secret",
        alpaca_paper=True,
        nlp_backend="lexicon",
        agy_data_dir=data_dir,
        agy_config_dir=REPO_CONFIG_DIR,
    )
    broker = AlpacaBroker(
        settings,
        db,
        trading_client=tc,
        quote_client=qc,
        limit_timeout_seconds=0.0,
        poll_interval_seconds=0.0,
        sleep_fn=lambda _: None,
        now_fn=lambda: rebal_now_1540,
    )
    daemon = TraderDaemon(
        settings,
        data_dir,
        REPO_CONFIG_DIR,
        db=db,
        bar_store=bar_store,
        broker=broker,
        network_check_fn=lambda: True,
    )
    daemon.startup(now_utc=rebal_now_1540 - timedelta(hours=4))
    submits_before = len(tc.submitted_requests)

    res_closed = daemon.run_once(now_utc=rebal_now_1540)
    assert res_closed["status"] == "idle_market_closed"
    assert res_closed["rebalance_ran"] is False
    assert len(tc.submitted_requests) == submits_before

    # Early-close day where market IS open and next_close=13:00 ET -> triggers in [12:40, 12:58) ET!
    early_close_utc = datetime(last_bar_date.year, last_bar_date.month, last_bar_date.day, 18, 0, tzinfo=UTC)  # 13:00 ET
    early_now_utc = datetime(last_bar_date.year, last_bar_date.month, last_bar_date.day, 17, 45, tzinfo=UTC)  # 12:45 ET
    tc.get_clock = lambda: types.SimpleNamespace(is_open=True, next_close=early_close_utc)  # type: ignore[method-assign]
    res_half = daemon.run_once(now_utc=early_now_utc)
    assert res_half["rebalance_ran"] is True
    assert res_half["rebalance"]["checkpoint"] == "12:40"


def test_m6_rebalance_every_n_days_and_custom_checkpoint(tmp_path: Path) -> None:
    cfg_dir = tmp_path / "config"
    shutil.copytree(REPO_CONFIG_DIR, cfg_dir)
    raw_cfg = yaml.safe_load((cfg_dir / "strategy.yaml").read_text(encoding="utf-8"))
    raw_cfg["strategy"]["rebalance_checkpoints_et"] = ["10:00"]
    raw_cfg["strategy"]["rebalance_every_n_days"] = 3
    raw_cfg["strategy"]["rebalance_schedule"] = "every_n_days"
    (cfg_dir / "strategy.yaml").write_text(yaml.safe_dump(raw_cfg), encoding="utf-8")

    data_dir = tmp_path / "data"
    db = StateDB(data_dir / "state.db")
    bar_store = ParquetBarStore(data_dir / "parquet")
    universe = load_universe(cfg_dir)
    generate_synthetic_dataset(universe=universe, bar_store=bar_store, db=db, days=320, seed=42)

    spy_df = bar_store.load_bars("SPY", "1d")
    last_bar_date = ensure_utc(spy_df["timestamp"].iloc[-1].to_pydatetime()).date()
    # Prior rebalance was 1 trading day earlier -> must skip when rebalance_every_n_days=3!
    prev_day = last_bar_date - timedelta(days=1)
    db.record_daemon_event(
        "trader",
        "rebalance",
        {"session_date": prev_day.isoformat(), "checkpoint": "10:00", "status": "completed"},
        timestamp=datetime(prev_day.year, prev_day.month, prev_day.day, 15, 5, tzinfo=UTC),
    )

    tc = _FakeTradingClient()
    tc.clock_open = True
    qc = _FakeQuoteClient({u.symbol: float(bar_store.load_bars(u.symbol, "1d")["close"].iloc[-1]) for u in universe})
    settings = EnvSettings(
        alpaca_api_key="paper-key",
        alpaca_secret_key="paper-secret",
        alpaca_paper=True,
        nlp_backend="lexicon",
        agy_data_dir=data_dir,
        agy_config_dir=cfg_dir,
    )
    now_1005 = datetime(last_bar_date.year, last_bar_date.month, last_bar_date.day, 15, 5, tzinfo=UTC)  # 10:05 ET
    broker = AlpacaBroker(
        settings,
        db,
        trading_client=tc,
        quote_client=qc,
        limit_timeout_seconds=0.0,
        poll_interval_seconds=0.0,
        sleep_fn=lambda _: None,
        now_fn=lambda: now_1005,
    )
    daemon = TraderDaemon(
        settings, data_dir, cfg_dir, db=db, bar_store=bar_store, broker=broker, network_check_fn=lambda: True
    )
    daemon.startup(now_utc=now_1005 - timedelta(minutes=30))
    res_skip = daemon.run_once(now_utc=now_1005)
    assert res_skip["rebalance_ran"] is False


def test_h1_adopted_open_pass1_order_polls_to_filled_before_pass2(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    db = StateDB(data_dir / "state.db")
    settings = EnvSettings(
        alpaca_api_key="paper-key",
        alpaca_secret_key="paper-secret",
        alpaca_paper=True,
        agy_data_dir=data_dir,
        agy_config_dir=REPO_CONFIG_DIR,
    )
    tc = _FakeTradingClient()
    qc = _FakeQuoteClient({"AAPL": 180.0, "MSFT": 400.0})
    now = datetime(2026, 11, 20, 20, 40, tzinfo=UTC)

    # Pre-seed an open ("new") Pass-1 sell order on the broker from before crash
    cid_p1 = build_client_order_id("2026-11-20", "1540", "AAPL", OrderSide.sell, leg="p1m0")
    open_p1 = _FakeOrder(
        id="brk-precrash-1",
        client_order_id=cid_p1,
        symbol="AAPL",
        side="sell",
        order_type="limit",
        qty="10.0",
        status="new",
        filled_qty="0",
        limit_price="179.73",
    )
    tc.orders_by_id[open_p1.id] = open_p1
    tc.orders_by_cid[cid_p1] = open_p1

    # On first poll after restart, the open Pass-1 order transitions to filled!
    poll_calls = 0
    orig_get_by_id = tc.get_order_by_id

    def _poll_transition(order_id: str) -> _FakeOrder:
        nonlocal poll_calls
        ord_obj = orig_get_by_id(order_id)
        if order_id == "brk-precrash-1":
            poll_calls += 1
            if poll_calls >= 1:
                ord_obj.status = "filled"
                ord_obj.filled_qty = "10.0"
                ord_obj.filled_avg_price = "179.95"
        return ord_obj

    tc.get_order_by_id = _poll_transition  # type: ignore[method-assign]

    broker = AlpacaBroker(
        settings,
        db,
        trading_client=tc,
        quote_client=qc,
        limit_timeout_seconds=1.0,
        poll_interval_seconds=0.1,
        sleep_fn=lambda _: None,
        now_fn=lambda: now,
    )

    v1 = RiskVerdict(
        approved=True,
        order=ProposedOrder(
            symbol="AAPL",
            side=OrderSide.sell,
            qty=10.0,
            is_risk_reducing=True,
            reference_price=180.0,
        ),
        adjusted_qty=10.0,
    )
    v2 = RiskVerdict(
        approved=True,
        order=ProposedOrder(
            symbol="MSFT",
            side=OrderSide.buy,
            qty=5.0,
            is_risk_reducing=False,
            reference_price=400.0,
            stop_loss_price=370.0,
        ),
        adjusted_qty=5.0,
        stop_loss_price=370.0,
    )
    report = broker.execute_verdicts([v1, v2], session_date="2026-11-20", checkpoint="1540", run_id="r1")
    assert report.errors == []
    assert len(report.records) == 2
    assert report.records[0].adopted_existing is True
    assert report.records[0].status == "filled"
    assert report.records[0].filled_qty == 10.0
    # Pass-2 MSFT order MUST have proceeded cleanly!
    assert report.records[1].symbol == "MSFT"
    assert report.records[1].status == "filled"


def test_h4_m3_low1_market_data_recovery_eod_retry_dynamic_gap_and_client_ownership(
    tmp_path: Path,
) -> None:
    data_dir = tmp_path / "data"
    universe = load_universe(REPO_CONFIG_DIR)
    symbols = [u.symbol for u in universe]
    boot_dt = datetime(2026, 11, 20, 13, 0, tzinfo=UTC)

    bars_map = {sym: _make_daily_bars(sym, 310, boot_dt - timedelta(days=25)) for sym in symbols}

    class _FlakyMarketProvider(_StubMarketProvider):
        def __init__(self, bmap: dict[str, pd.DataFrame]) -> None:
            super().__init__(bmap)
            self.fail_fetch = False

        def fetch_bars(
            self, symbols: list[str], start: datetime, end: datetime, timeframe: str = "1d"
        ) -> dict[str, pd.DataFrame]:
            if self.fail_fetch:
                raise OSError("Alpaca temporary outage")
            return super().fetch_bars(symbols, start, end, timeframe)

    market_prov = _FlakyMarketProvider(bars_map)
    db = StateDB(data_dir / "state.db")
    bar_store = ParquetBarStore(data_dir / "parquet")
    tc = _FakeTradingClient()

    net_up = False
    daemon = MarketDataDaemon(
        EnvSettings(agy_data_dir=data_dir, agy_config_dir=REPO_CONFIG_DIR),
        data_dir,
        REPO_CONFIG_DIR,
        db=db,
        bar_store=bar_store,
        market_provider=market_prov,
        macro_provider=_StubMacroProvider(),
        earnings_provider=_StubEarningsProvider(),
        sec_provider=_StubSecProvider(),
        etf_holdings_provider=_StubEtfHoldingsProvider(),
        trading_client=tc,
        network_check_fn=lambda: net_up,
        min_bars_required=300,
        max_network_wait_seconds=0.0,
        eod_retry_interval_seconds=300.0,
    )
    # 1) Cold boot during network outage -> _boot_backfill_done stays False
    daemon.startup(now_utc=boot_dt)
    assert daemon._boot_backfill_done is False
    assert len(bar_store.list_symbols("1d")) == 0

    # 2) Network recovers -> first run_once retries & completes initial backfill!
    net_up = True
    res_rec = daemon.run_once(now_utc=boot_dt + timedelta(minutes=2))
    assert res_rec["boot_recovered"] is True
    assert res_rec["boot_backfill_done"] is True
    assert len(bar_store.load_bars("SPY", "1d")) >= 300

    # 3) M3: Simulate >14-day stale Parquet gap (bars end 25 days ago) -> dynamic start_recent!
    market_prov.calls.clear()
    market_prov.bars_map = {
        sym: _make_daily_bars(sym, 310, boot_dt - timedelta(days=1)) for sym in symbols
    }
    daemon._sync_bars_gap_fill(symbols, boot_dt)
    assert market_prov.calls
    _, gap_start, gap_end = market_prov.calls[-1]
    assert (gap_end - gap_start).days >= 28  # 25d gap + 5d overlap!

    # 4) H4: EOD sync fails -> _last_eod_session_date NOT set, retries after 300s & succeeds!
    eod_dt = datetime(2026, 11, 20, 21, 10, tzinfo=UTC)  # 16:10 ET
    market_prov.fail_fetch = True
    res_fail = daemon.run_once(now_utc=eod_dt)
    assert res_fail["eod_failed"] is True
    assert res_fail["eod_ran"] is False
    assert res_fail["status"] == "degraded"
    assert daemon._last_eod_session_date is None

    market_prov.fail_fetch = False
    res_ok = daemon.run_once(now_utc=eod_dt + timedelta(minutes=6))
    assert res_ok["eod_ran"] is True
    assert res_ok["eod_failed"] is False
    assert daemon._last_eod_session_date == "2026-11-20"

    # 5) LOW #1: shutdown must NOT close caller-injected trading_client
    daemon.shutdown()
    assert tc.closed is False


def test_m2_news_nlp_per_source_watermarks_and_h3_rotating_logs(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    db = StateDB(data_dir / "state.db")
    now = datetime(2026, 11, 20, 15, 0, tzinfo=UTC)

    # Seed Finnhub article 1 hour ago, and older Benzinga article 3 days ago
    db.upsert_news_articles(
        [
            NewsArticle(
                article_id="fh:old",
                published_at=now - timedelta(hours=1),
                headline="Finnhub recent item",
                source="finnhub",
                symbols=["AAPL"],
            ),
            NewsArticle(
                article_id="bz:old",
                published_at=now - timedelta(days=3),
                headline="Benzinga older item",
                source="benzinga",
                symbols=["AAPL"],
            ),
        ]
    )

    class _CaptureNewsProv(NewsProvider):
        def __init__(self) -> None:
            self.seen_starts: list[datetime] = []

        def fetch_news(self, symbols: list[str], start: datetime, end: datetime) -> list[NewsArticle]:
            self.seen_starts.append(start)
            return []

    alp_prov = _CaptureNewsProv()
    fh_prov = _CaptureNewsProv()

    daemon = NewsNlpDaemon(
        EnvSettings(agy_data_dir=data_dir, agy_config_dir=REPO_CONFIG_DIR, nlp_backend="lexicon"),
        data_dir,
        REPO_CONFIG_DIR,
        db=db,
        alpaca_news_provider=alp_prov,
        finnhub_news_provider=fh_prov,
        rss_collector=list,
        yfinance_collector=lambda _syms: [],
        scorer=LexiconSentimentScorer(),
        network_check_fn=lambda: True,
    )
    daemon.run_once(now_utc=now)
    # Alpaca window must start ~3d1h ago (NOT clamped by Finnhub's 1h-ago article!)
    assert alp_prov.seen_starts[0] <= now - timedelta(days=3)
    assert fh_prov.seen_starts[0] >= now - timedelta(hours=2, minutes=5)

    # H3: RotatingFileHandler logging check
    handler = configure_daemon_logging(data_dir, "test-daemon")
    try:
        assert isinstance(handler, RotatingFileHandler)
        assert handler.maxBytes == 10 * 1024 * 1024
        assert handler.backupCount == 5
        assert Path(handler.baseFilename).parent == (data_dir / "logs").resolve()
    finally:
        logging.getLogger().removeHandler(handler)
        handler.close()


def test_trader_daemon_snapshot_records_spmo_and_qmom(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    db = StateDB(data_dir / "state.db")
    bar_store = ParquetBarStore(data_dir / "parquet")
    universe = load_universe(REPO_CONFIG_DIR)
    generate_synthetic_dataset(universe=universe, bar_store=bar_store, db=db, days=320, seed=42)

    # Seed QMOM 1d Parquet bars as fallback when live snapshot omits QMOM; provide SPMO live quote
    spy_df = bar_store.load_bars("SPY", "1d")
    bar_store.save_bars(
        "QMOM",
        _make_daily_bars("QMOM", 30, ensure_utc(spy_df["timestamp"].iloc[-1].to_pydatetime()), base_price=50.0),
        timeframe="1d",
        allow_overwrite=True,
    )
    expected_qmom = float(bar_store.load_bars("QMOM", "1d")["close"].iloc[-1])

    last_bar_date = ensure_utc(spy_df["timestamp"].iloc[-1].to_pydatetime()).date()
    snap_now = datetime(last_bar_date.year, last_bar_date.month, last_bar_date.day, 15, 0, tzinfo=UTC)

    class _SnapClient:
        def get_stock_snapshot(self, req: Any) -> dict[str, Any]:
            syms = req.symbol_or_symbols
            if isinstance(syms, str):
                syms = [syms]
            out: dict[str, Any] = {}
            for s in syms:
                if s == "SPMO":
                    out[s] = types.SimpleNamespace(
                        latest_trade=types.SimpleNamespace(price=112.34, timestamp=snap_now),
                        latest_quote=None,
                        minute_bar=None,
                        daily_bar=None,
                    )
            return out

    tc = _FakeTradingClient()
    tc.clock_open = True
    settings = EnvSettings(
        alpaca_api_key="paper-key",
        alpaca_secret_key="paper-secret",
        alpaca_paper=True,
        nlp_backend="lexicon",
        agy_data_dir=data_dir,
        agy_config_dir=REPO_CONFIG_DIR,
    )
    class _EmptyQuoteClient:
        def get_stock_latest_quote(self, req: Any) -> dict[str, _FakeQuote]:
            return {}

    broker = AlpacaBroker(
        settings,
        db,
        trading_client=tc,
        quote_client=_EmptyQuoteClient(),
        limit_timeout_seconds=0.0,
        poll_interval_seconds=0.0,
        sleep_fn=lambda _: None,
        now_fn=lambda: snap_now,
    )
    daemon = TraderDaemon(
        settings,
        data_dir,
        REPO_CONFIG_DIR,
        db=db,
        bar_store=bar_store,
        broker=broker,
        snapshot_client=_SnapClient(),
        network_check_fn=lambda: True,
    )
    daemon.startup(now_utc=snap_now - timedelta(minutes=30))
    res = daemon.run_once(now_utc=snap_now)
    assert res["snapshot_recorded"] is True
    latest = db.get_latest_portfolio_snapshot()
    assert latest is not None
    assert latest["spmo_close"] == pytest.approx(112.34)
    assert latest["qmom_close"] == pytest.approx(expected_qmom)


def test_trader_daemon_30s_software_stop_watcher_end_to_end(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    db = StateDB(data_dir / "state.db")
    bar_store = ParquetBarStore(data_dir / "parquet")
    universe = load_universe(REPO_CONFIG_DIR)
    generate_synthetic_dataset(universe=universe, bar_store=bar_store, db=db, days=120, seed=7)

    # Non-rebalance midday timestamp (Friday 2026-11-20 11:00 ET = 16:00 UTC)
    tick_now = datetime(2026, 11, 20, 16, 0, tzinfo=UTC)

    # Pause new entries to verify protective software stops STILL fire when entries are paused!
    from agy_trader.core.control_plane import ControlPlane

    ControlPlane(db).set_pause(True, actor="ops", reason="pause entries test", now=tick_now)

    tc = _FakeTradingClient()
    tc.clock_open = True
    tc.positions = [
        _FakePosition("MINI", "0.45", "500.00", "470.00", "-13.50", side="long"),
        _FakePosition("NVDA", "5.75", "100.00", "100.00", "0.00", side="long"),
    ]
    nvda_gtc = _FakeOrder(
        id="ord-nvda-gtc",
        client_order_id="cid-nvda-gtc",
        symbol="NVDA",
        side="sell",
        order_type="stop",
        qty="5",
        status="new",
        stop_price="95.00",
    )
    tc.orders_by_id[nvda_gtc.id] = nvda_gtc
    tc.orders_by_cid[nvda_gtc.client_order_id] = nvda_gtc

    # When MINI market sell fills, remove MINI from broker positions to simulate immediate exit fill
    orig_submit = tc.submit_order

    def _submit_and_close_mini(req: Any) -> _FakeOrder:
        order = orig_submit(req)
        if order.symbol == "MINI" and order.order_type == "market" and order.status == "filled":
            tc.positions = [p for p in tc.positions if p.symbol != "MINI"]
        return order

    tc.submit_order = _submit_and_close_mini  # type: ignore[method-assign]

    db.replace_live_positions(
        [
            {
                "symbol": "MINI",
                "qty": 0.45,
                "avg_entry_price": 500.0,
                "market_price": 470.0,
                "unrealized_pnl": -13.5,
                "stop_order_id": "software",
                "stop_price": 475.0,
                "updated_at": tick_now - timedelta(minutes=5),
            },
            {
                "symbol": "NVDA",
                "qty": 5.75,
                "avg_entry_price": 100.0,
                "market_price": 100.0,
                "unrealized_pnl": 0.0,
                "stop_order_id": "ord-nvda-gtc",
                "stop_price": 95.0,
                "updated_at": tick_now - timedelta(minutes=5),
            },
        ]
    )

    class _SwSnapClient:
        def get_stock_snapshot(self, req: Any) -> dict[str, Any]:
            syms = req.symbol_or_symbols
            if isinstance(syms, str):
                syms = [syms]
            marks = {"MINI": 470.0, "NVDA": 100.0, "SPY": 500.0}
            return {
                s: types.SimpleNamespace(
                    latest_trade=types.SimpleNamespace(price=marks.get(s, 100.0), timestamp=tick_now),
                    latest_quote=None,
                    minute_bar=None,
                    daily_bar=None,
                )
                for s in syms
                if s in marks
            }

    settings = EnvSettings(
        alpaca_api_key="paper-key",
        alpaca_secret_key="paper-secret",
        alpaca_paper=True,
        nlp_backend="lexicon",
        agy_data_dir=data_dir,
        agy_config_dir=REPO_CONFIG_DIR,
    )
    broker = AlpacaBroker(
        settings,
        db,
        trading_client=tc,
        quote_client=_FakeQuoteClient({"MINI": 470.0, "NVDA": 100.0}),
        limit_timeout_seconds=0.0,
        poll_interval_seconds=0.0,
        sleep_fn=lambda _: None,
        now_fn=lambda: tick_now,
    )
    daemon = TraderDaemon(
        settings,
        data_dir,
        REPO_CONFIG_DIR,
        db=db,
        bar_store=bar_store,
        broker=broker,
        snapshot_client=_SwSnapClient(),
        network_check_fn=lambda: True,
    )

    res = daemon.run_once(now_utc=tick_now)
    assert res["rebalance_ran"] is False
    assert res["paused"] is True
    assert res["software_stops_triggered"] == ["MINI"]
    assert res["open_positions"] == 1

    # Verify software_stop daemon event and live_positions update
    sw_events = db.get_daemon_events(daemon_name="trader", event_type="software_stop")
    assert len(sw_events) == 1
    assert sw_events[0]["details"]["triggered"][0]["symbol"] == "MINI"
    assert sw_events[0]["details"]["triggered"][0]["qty"] == pytest.approx(0.45)

    live_pos = {p["symbol"]: p for p in db.get_live_positions()}
    assert set(live_pos.keys()) == {"NVDA"}
    assert live_pos["NVDA"]["stop_order_id"] == "ord-nvda-gtc"


def test_software_stop_rejects_stale_and_stub_quotes_and_defers_rebalance_with_backoff(
    tmp_path: Path,
) -> None:
    """CRITICAL #3, HIGH #8, HIGH #9: Reject stale/one-sided/wide quotes; backoff on error; defer rebalance."""
    data_dir = tmp_path / "data"
    db = StateDB(data_dir / "state.db")
    bar_store = ParquetBarStore(data_dir / "parquet")
    universe = load_universe(REPO_CONFIG_DIR)
    generate_synthetic_dataset(universe=universe, bar_store=bar_store, db=db, days=320, seed=7)
    from agy_trader.cli.main import _score_unscored_news

    _score_unscored_news(db, LexiconSentimentScorer())

    spy_df = bar_store.load_bars("SPY", "1d")
    last_bar_date = ensure_utc(spy_df["timestamp"].iloc[-1].to_pydatetime()).date()
    rebal_now = datetime(last_bar_date.year, last_bar_date.month, last_bar_date.day, 20, 45, tzinfo=UTC)

    tc = _FakeTradingClient()
    tc.clock_open = True
    tc.positions = [
        _FakePosition("MINI", "0.45", "500.00", "500.00", "0.00", side="long"),
    ]
    db.replace_live_positions(
        [
            {
                "symbol": "MINI",
                "qty": 0.45,
                "avg_entry_price": 500.0,
                "market_price": 500.0,
                "unrealized_pnl": 0.0,
                "stop_order_id": "software",
                "stop_price": 475.0,
                "updated_at": rebal_now - timedelta(minutes=5),
            }
        ]
    )

    # 1) Snapshot has stale trade (10 min old <475), one-sided quote (bid=0.01, ask=None),
    # and quote_client has wide spread (bid=50, ask=150) -> MUST fall back to pos.market_price=500.0 -> NO trigger!
    class _StubQuoteSnapClient:
        def get_stock_snapshot(self, req: Any) -> dict[str, Any]:
            syms = req.symbol_or_symbols
            if isinstance(syms, str):
                syms = [syms]
            out: dict[str, Any] = {}
            for s in syms:
                if s == "MINI":
                    out[s] = types.SimpleNamespace(
                        latest_trade=types.SimpleNamespace(
                            price=400.0, timestamp=rebal_now - timedelta(minutes=10)
                        ),
                        latest_quote=types.SimpleNamespace(
                            bid_price=0.01, ask_price=None, timestamp=rebal_now
                        ),
                        minute_bar=None,
                        daily_bar=None,
                    )
                else:
                    out[s] = types.SimpleNamespace(
                        latest_trade=types.SimpleNamespace(price=100.0, timestamp=rebal_now),
                        latest_quote=None,
                        minute_bar=None,
                        daily_bar=None,
                    )
            return out

    class _WideQuoteClient:
        def get_stock_latest_quote(self, req: Any) -> dict[str, _FakeQuote]:
            return {"MINI": _FakeQuote(bid_price=50.0, ask_price=150.0)}

    settings = EnvSettings(
        alpaca_api_key="paper-key",
        alpaca_secret_key="paper-secret",
        alpaca_paper=True,
        nlp_backend="lexicon",
        agy_data_dir=data_dir,
        agy_config_dir=REPO_CONFIG_DIR,
    )
    broker = AlpacaBroker(
        settings,
        db,
        trading_client=tc,
        quote_client=_WideQuoteClient(),
        limit_timeout_seconds=0.0,
        poll_interval_seconds=0.0,
        sleep_fn=lambda _: None,
        now_fn=lambda: rebal_now,
    )
    daemon = TraderDaemon(
        settings,
        data_dir,
        REPO_CONFIG_DIR,
        db=db,
        bar_store=bar_store,
        broker=broker,
        snapshot_client=_StubQuoteSnapClient(),
        network_check_fn=lambda: True,
    )

    sw_marks = daemon._fetch_software_stop_marks(["MINI"], broker, broker.get_broker_positions(), rebal_now)
    assert sw_marks["MINI"] == pytest.approx(500.0)

    # 2) Valid fresh breach causes submit failure -> 300s backoff prevents spamming on next 30s tick
    class _BreachSnapClient:
        def get_stock_snapshot(self, req: Any) -> dict[str, Any]:
            syms = req.symbol_or_symbols
            if isinstance(syms, str):
                syms = [syms]
            return {
                s: types.SimpleNamespace(
                    latest_trade=types.SimpleNamespace(
                        price=470.0 if s == "MINI" else 100.0, timestamp=rebal_now
                    ),
                    latest_quote=None,
                    minute_bar=None,
                    daily_bar=None,
                )
                for s in syms
            }

    daemon._snapshot_client = _BreachSnapClient()
    orig_submit = tc.submit_order
    submit_attempts = 0

    def _fail_mini_market(req: Any) -> _FakeOrder:
        nonlocal submit_attempts
        if getattr(req, "symbol", "") == "MINI" and getattr(req, "stop_price", None) is None:
            submit_attempts += 1
            raise RuntimeError("transient broker error")
        return orig_submit(req)

    tc.submit_order = _fail_mini_market  # type: ignore[method-assign]
    # Run at midday (non-rebalance) first to test backoff cleanly
    midday = datetime(last_bar_date.year, last_bar_date.month, last_bar_date.day, 16, 0, tzinfo=UTC)
    daemon._snapshot_client = types.SimpleNamespace(
        get_stock_snapshot=lambda req: {
            s: types.SimpleNamespace(
                latest_trade=types.SimpleNamespace(
                    price=470.0 if s == "MINI" else 100.0, timestamp=midday
                ),
                latest_quote=None,
                minute_bar=None,
                daily_bar=None,
            )
            for s in (
                [req.symbol_or_symbols]
                if isinstance(req.symbol_or_symbols, str)
                else req.symbol_or_symbols
            )
        }
    )
    daemon.run_once(now_utc=midday)
    assert submit_attempts == 1
    daemon.run_once(now_utc=midday + timedelta(seconds=30))
    assert submit_attempts == 1  # Backoff suppressed retry within 300s!

    # 3) HIGH #9: At 15:40 ET rebalance window, when software stop order remains non-terminal, rebalance is deferred!
    def _open_mini_market(req: Any) -> _FakeOrder:
        order = orig_submit(req)
        if order.symbol == "MINI" and order.order_type == "market":
            order.status = "new"
            order.filled_qty = "0"
            order.filled_avg_price = None
        return order

    tc.submit_order = _open_mini_market  # type: ignore[method-assign]
    daemon._snapshot_client = _BreachSnapClient()
    res_defer = daemon.run_once(now_utc=rebal_now)  # > 300s after midday (11:00 ET vs 15:45 ET)
    assert res_defer["software_stops_triggered"] == ["MINI"]
    assert res_defer["rebalance_ran"] is False  # Deferred while software stop is non-terminal!


def test_configure_daemon_logging_formats_exception_traceback(tmp_path: Path) -> None:
    configure_daemon_logging(tmp_path, "tbcheck")
    test_logger = structlog.get_logger("tests.traceback")
    try:
        raise RuntimeError("sentinel_traceback_error")
    except RuntimeError:
        test_logger.exception("tb_event")

    for handler in logging.getLogger().handlers:
        handler.flush()

    content = (tmp_path / "logs" / "tbcheck.log").read_text(encoding="utf-8")
    assert "tb_event" in content
    assert "Traceback (most recent call last)" in content
    assert "RuntimeError: sentinel_traceback_error" in content


@respx.mock
def test_trader_daemon_execution_alerts_dedup_escalation_and_heartbeat(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("NLP_BACKEND", "lexicon")
    monkeypatch.delenv("DISCORD_WEBHOOK_URL", raising=False)
    monkeypatch.delenv("DISCORD_ALERT_WEBHOOK_URL", raising=False)

    data_dir = tmp_path / "data"
    cfg_dir = tmp_path / "cfg"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    raw_strat = yaml.safe_load((REPO_CONFIG_DIR / "strategy.yaml").read_text(encoding="utf-8"))
    raw_strat["strategy"]["rebalance_checkpoints_et"] = ["15:40"]
    (cfg_dir / "strategy.yaml").write_text(yaml.safe_dump(raw_strat), encoding="utf-8")
    shutil.copy2(REPO_CONFIG_DIR / "universe.yaml", cfg_dir / "universe.yaml")

    db = StateDB(data_dir / "state.db")
    bar_store = ParquetBarStore(data_dir / "parquet")
    universe = load_universe(cfg_dir)
    generate_synthetic_dataset(universe=universe, bar_store=bar_store, db=db, days=320, seed=19)
    from agy_trader.cli.main import _score_unscored_news

    _score_unscored_news(db, LexiconSentimentScorer())

    spy_df = bar_store.load_bars("SPY", "1d")
    last_bar_date = ensure_utc(spy_df["timestamp"].iloc[-1].to_pydatetime()).date()
    win_start = datetime(last_bar_date.year, last_bar_date.month, last_bar_date.day, 20, 42, tzinfo=UTC)
    win_retry = win_start + timedelta(minutes=6)
    win_closed = datetime(last_bar_date.year, last_bar_date.month, last_bar_date.day, 21, 0, tzinfo=UTC)

    main_webhook = "https://discord.com/api/webhooks/123456789012345678/main_token_abc"
    alert_webhook = "https://discord.com/api/webhooks/123456789012345678/alert_token_xyz"
    main_route = respx.post(main_webhook).mock(return_value=httpx.Response(204))
    alert_route = respx.post(alert_webhook).mock(return_value=httpx.Response(204))

    tc = _FakeTradingClient()
    tc.clock_open = True
    settings = EnvSettings(
        alpaca_api_key="paper-key",
        alpaca_secret_key="paper-secret",
        alpaca_paper=True,
        nlp_backend="lexicon",
        agy_data_dir=data_dir,
        agy_config_dir=cfg_dir,
        discord_webhook_url=main_webhook,
        discord_alert_webhook_url=alert_webhook,
    )
    broker = AlpacaBroker(
        settings,
        db,
        trading_client=tc,
        limit_timeout_seconds=0.0,
        poll_interval_seconds=0.0,
        sleep_fn=lambda _: None,
        now_fn=lambda: win_start,
    )

    from agy_trader.execution.alpaca_broker import ExecutionReport

    def _fail_execute(*args: Any, **kwargs: Any) -> ExecutionReport:
        return ExecutionReport(
            run_id=str(kwargs.get("run_id", "r-fail")),
            session_date=last_bar_date.isoformat(),
            checkpoint="15:40",
            started_at=win_start,
            completed_at=win_start,
            records=[],
            errors=["MDT: 40310000 held_for_orders"],
        )

    monkeypatch.setattr(broker, "execute_verdicts", _fail_execute)

    daemon = TraderDaemon(
        settings,
        data_dir,
        cfg_dir,
        db=db,
        bar_store=bar_store,
        broker=broker,
        network_check_fn=lambda: True,
    )

    # 1) First failure inside window alerts immediately to DISCORD_ALERT_WEBHOOK_URL & degrades heartbeat
    res1 = daemon.run_once(now_utc=win_start)
    assert res1["rebalance_ran"] is True
    assert alert_route.call_count == 1
    assert main_route.call_count == 0
    payload1 = json.loads(alert_route.calls[0].request.content.decode("utf-8"))
    assert "Trade Execution Failed" in payload1["embeds"][0]["title"]
    assert "40310000" in json.dumps(payload1)

    hb = db.get_daemon_heartbeats()["trader"]
    assert hb["status"] == "degraded"
    assert hb["details"]["execution_health"] == "degraded"

    # 2) Identical failure on retry 6 min later is deduped on Discord
    res2 = daemon.run_once(now_utc=win_retry)
    assert res2["rebalance_ran"] is True
    assert alert_route.call_count == 1

    # 3) Window closed incomplete (16:00 ET) -> sends single rebalance_window_missed escalation
    daemon.run_once(now_utc=win_closed)
    assert alert_route.call_count == 2
    payload2 = json.loads(alert_route.calls[1].request.content.decode("utf-8"))
    assert "Rebalance Window Missed" in payload2["embeds"][0]["title"]

    # Subsequent tick after window close does NOT re-escalate
    daemon.run_once(now_utc=win_closed + timedelta(minutes=2))
    assert alert_route.call_count == 2

    # 4) Software stop error triggers immediate software_stop_error alert
    tc.positions = [_FakePosition("MINI", "0.45", "500.00", "470.00", "-13.50", side="long")]
    db.replace_live_positions(
        [
            {
                "symbol": "MINI",
                "qty": 0.45,
                "avg_entry_price": 500.0,
                "market_price": 500.0,
                "unrealized_pnl": 0.0,
                "stop_order_id": "software",
                "stop_price": 475.0,
                "updated_at": win_closed,
            }
        ]
    )
    sw_time = win_closed + timedelta(minutes=10)
    daemon._snapshot_client = types.SimpleNamespace(
        get_stock_snapshot=lambda req: {
            s: types.SimpleNamespace(
                latest_trade=types.SimpleNamespace(
                    price=470.0 if s == "MINI" else 100.0, timestamp=sw_time
                ),
                latest_quote=None,
                minute_bar=None,
                daily_bar=None,
            )
            for s in ([req.symbol_or_symbols] if isinstance(req.symbol_or_symbols, str) else req.symbol_or_symbols)
        }
    )

    def _fail_sw(req: Any) -> _FakeOrder:
        raise RuntimeError("sw_stop_submit_failed")

    tc.submit_order = _fail_sw  # type: ignore[method-assign]
    daemon.run_once(now_utc=sw_time)
    assert alert_route.call_count == 3
    payload3 = json.loads(alert_route.calls[2].request.content.decode("utf-8"))
    assert "Software Stop" in payload3["embeds"][0]["title"]

    # 5) Drawdown kill-switch alert routes to DISCORD_WEBHOOK_URL when DISCORD_ALERT_WEBHOOK_URL is empty
    daemon.settings = daemon.settings.model_copy(update={"discord_alert_webhook_url": ""})
    daemon._high_water_mark = 200_000.0
    tc.account.equity = "100000.00"  # -50% drawdown > 14% halt
    daemon.run_once(now_utc=sw_time + timedelta(minutes=2))
    assert main_route.call_count == 1
    payload4 = json.loads(main_route.calls[0].request.content.decode("utf-8"))
    assert "Kill-Switch" in payload4["embeds"][0]["title"]

    # 6) Alternating stop_sync_errors and rebalance_failed keep independent per-kind dedupe (no spam)
    t_alt = sw_time + timedelta(minutes=5)
    assert (
        daemon._maybe_send_execution_alert(
            kind="stop_sync_errors",
            session_date="2026-12-07",
            status="stop_sync_errors",
            now_utc=t_alt,
            errors=["NVDA stop failed"],
        )
        is True
    )
    assert (
        daemon._maybe_send_execution_alert(
            kind="rebalance_failed",
            session_date="2026-12-07",
            checkpoint="13:00",
            status="failed_execution",
            now_utc=t_alt,
            errors=["AMD error"],
        )
        is True
    )
    assert main_route.call_count == 3
    # Repeating the identical alternating signatures must be suppressed
    assert (
        daemon._maybe_send_execution_alert(
            kind="stop_sync_errors",
            session_date="2026-12-07",
            status="stop_sync_errors",
            now_utc=t_alt + timedelta(seconds=30),
            errors=["NVDA stop failed"],
        )
        is False
    )
    assert (
        daemon._maybe_send_execution_alert(
            kind="rebalance_failed",
            session_date="2026-12-07",
            checkpoint="13:00",
            status="failed_execution",
            now_utc=t_alt + timedelta(seconds=30),
            errors=["AMD error"],
        )
        is False
    )
    assert main_route.call_count == 3


@respx.mock
def test_23_5_overnight_hwm_kill_switch_gating_market_cutoff_and_recon_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify 23/5 overnight ticks do not ratchet HWM or trip kill-switches, _canonical_daily_end clamps to finalized RTH, and reconciled order failures alert."""
    from agy_ops.daemons.common import NY_TZ

    monkeypatch.setenv("NLP_BACKEND", "lexicon")
    monkeypatch.delenv("DISCORD_WEBHOOK_URL", raising=False)
    monkeypatch.delenv("DISCORD_ALERT_WEBHOOK_URL", raising=False)

    data_dir = tmp_path / "data_23_5"
    cfg_dir = tmp_path / "cfg_23_5"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    raw_strat = yaml.safe_load((REPO_CONFIG_DIR / "strategy.yaml").read_text(encoding="utf-8"))
    (cfg_dir / "strategy.yaml").write_text(yaml.safe_dump(raw_strat), encoding="utf-8")
    shutil.copy2(REPO_CONFIG_DIR / "universe.yaml", cfg_dir / "universe.yaml")

    db = StateDB(data_dir / "state.db")
    bar_store = ParquetBarStore(data_dir / "parquet")
    universe = load_universe(cfg_dir)
    generate_synthetic_dataset(universe=universe, bar_store=bar_store, db=db, days=320, seed=23)

    # 1) MarketDataDaemon._canonical_daily_end & eod_sync clamp strictly to latest finalized NYSE RTH 16:00 ET
    md = MarketDataDaemon(
        EnvSettings(agy_data_dir=data_dir, agy_config_dir=cfg_dir),
        data_dir,
        cfg_dir,
        db=db,
        bar_store=bar_store,
        macro_provider=_StubMacroProvider(),
        earnings_provider=_StubEarningsProvider(),
        sec_provider=_StubSecProvider(),
        etf_holdings_provider=_StubEtfHoldingsProvider(),
        network_check_fn=lambda: True,
    )
    sun_night = datetime(2026, 12, 6, 22, 30, tzinfo=NY_TZ).astimezone(UTC)
    mon_night = datetime(2026, 12, 7, 22, 30, tzinfo=NY_TZ).astimezone(UTC)
    tue_early = datetime(2026, 12, 8, 1, 40, tzinfo=NY_TZ).astimezone(UTC)
    fri_close_expected = datetime(2026, 12, 4, 16, 0, tzinfo=NY_TZ).astimezone(UTC)
    mon_close_expected = datetime(2026, 12, 7, 16, 0, tzinfo=NY_TZ).astimezone(UTC)
    assert md._canonical_daily_end(sun_night) == fri_close_expected
    assert md._canonical_daily_end(mon_night) == mon_close_expected
    assert md._canonical_daily_end(tue_early) == mon_close_expected

    stub_prov = _StubMarketProvider({})
    md._market_provider = stub_prov
    md._boot_backfill_done = True
    md.run_once(now_utc=mon_night)
    assert stub_prov.calls
    assert stub_prov.calls[-1][2] == mon_close_expected

    # 2) TraderDaemon overnight HWM & kill-switch gating + reconciled order failure alerting
    webhook = "https://discord.com/api/webhooks/123456789012345678/webhook_235_tok"
    route = respx.post(webhook).mock(return_value=httpx.Response(204))
    settings = EnvSettings(
        alpaca_api_key="paper-key",
        alpaca_secret_key="paper-secret",
        alpaca_paper=True,
        nlp_backend="lexicon",
        agy_data_dir=data_dir,
        agy_config_dir=cfg_dir,
        discord_webhook_url=webhook,
    )
    rth_snap_ts = datetime(2026, 12, 7, 15, 55, tzinfo=NY_TZ).astimezone(UTC)
    overnight_snap_ts = datetime(2026, 12, 8, 1, 0, tzinfo=NY_TZ).astimezone(UTC)
    db.insert_portfolio_snapshot(
        timestamp=rth_snap_ts,
        equity=100_000.0,
        cash=50_000.0,
        buying_power=150_000.0,
        gross_exposure=0.5,
        net_exposure=0.5,
        daily_pnl_pct=0.0,
        drawdown_pct=0.0,
        high_water_mark=100_000.0,
        spy_close=720.0,
        ew50_index=100.0,
    )
    db.insert_portfolio_snapshot(
        timestamp=overnight_snap_ts,
        equity=115_000.0,
        cash=50_000.0,
        buying_power=165_000.0,
        gross_exposure=0.5,
        net_exposure=0.5,
        daily_pnl_pct=0.15,
        drawdown_pct=0.0,
        high_water_mark=100_000.0,
        spy_close=720.0,
        ew50_index=100.0,
    )

    tc = _FakeTradingClient()
    tc.clock_open = False
    tc.account = _FakeAccount(equity="125000.00", last_equity="100000.00")
    broker = AlpacaBroker(
        settings,
        db,
        trading_client=tc,
        limit_timeout_seconds=0.0,
        poll_interval_seconds=0.0,
        sleep_fn=lambda _: None,
        now_fn=lambda: tue_early,
    )
    daemon = TraderDaemon(
        settings,
        data_dir,
        cfg_dir,
        db=db,
        bar_store=bar_store,
        broker=broker,
        network_check_fn=lambda: True,
    )
    daemon.startup(now_utc=tue_early)
    # Seeded HWM from DB/boot must NOT ratchet to overnight equity ($115k/$125k) when market_open=False!
    assert daemon._high_water_mark == pytest.approx(100_000.0)

    # Overnight -15% air-pocket must NOT auto-pause ControlPlane or trigger kill-switch alert
    tc.account = _FakeAccount(equity="85000.00", last_equity="100000.00")
    res_night_drop = daemon.run_once(now_utc=tue_early + timedelta(minutes=6))
    assert daemon._high_water_mark == pytest.approx(100_000.0)
    assert res_night_drop["paused"] is False
    assert db.get_control_dials().pause_new_entries is False
    assert route.call_count == 0

    # Open order transitioning to rejected during reconcile emits execution_errors alert & degrades heartbeat
    rej_cid = build_client_order_id("2026-12-07", "1540", "AAPL", OrderSide.buy, leg="p2m0")
    db.upsert_live_order(
        client_order_id=rej_cid,
        broker_order_id="brk-rej-recon",
        run_id="r-recon",
        symbol="AAPL",
        side="buy",
        order_type="limit",
        qty=5.0,
        limit_price=200.0,
        status="new",
        reference_price=200.0,
        is_risk_reducing=False,
        submitted_at=rth_snap_ts,
        updated_at=rth_snap_ts,
    )
    tc.orders_by_cid[rej_cid] = _FakeOrder(
        id="brk-rej-recon",
        client_order_id=rej_cid,
        symbol="AAPL",
        side="buy",
        order_type="limit",
        qty="5",
        status="rejected",
        filled_qty="0",
    )
    tc.orders_by_id["brk-rej-recon"] = tc.orders_by_cid[rej_cid]
    res_recon_fail = daemon.run_once(now_utc=tue_early + timedelta(minutes=12))
    assert res_recon_fail["execution_health"] == "degraded"
    assert res_recon_fail["status"] == "degraded"
    assert route.call_count == 1
    assert "reconciled_order_failed" in json.dumps(json.loads(route.calls[0].request.content.decode("utf-8")))

    # Re-check RTH open: -15% drop DOES trip kill-switch once market_open=True!
    ControlPlane(db).set_pause(False, actor="test", reason="ensure unpaused", now=tue_early)
    rth_open = datetime(2026, 12, 8, 9, 31, tzinfo=NY_TZ).astimezone(UTC)
    tc.clock_open = True
    res_rth_ks = daemon.run_once(now_utc=rth_open)
    assert res_rth_ks["paused"] is True
    assert db.get_control_dials().pause_new_entries is True
    assert route.call_count == 2


@respx.mock
def test_trader_startup_recon_alerts_and_cross_tick_open_swstp_defers_rebalance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify cold-boot reconcile failure degrades boot heartbeat/alerts and cross-tick open :swstp: defers rebalance."""
    monkeypatch.setenv("NLP_BACKEND", "lexicon")
    monkeypatch.delenv("DISCORD_WEBHOOK_URL", raising=False)
    monkeypatch.delenv("DISCORD_ALERT_WEBHOOK_URL", raising=False)

    data_dir = tmp_path / "data_boot_swstp"
    cfg_dir = tmp_path / "cfg_boot_swstp"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    raw_strat = yaml.safe_load((REPO_CONFIG_DIR / "strategy.yaml").read_text(encoding="utf-8"))
    raw_strat["strategy"]["rebalance_checkpoints_et"] = ["15:40"]
    (cfg_dir / "strategy.yaml").write_text(yaml.safe_dump(raw_strat), encoding="utf-8")
    shutil.copy2(REPO_CONFIG_DIR / "universe.yaml", cfg_dir / "universe.yaml")

    db = StateDB(data_dir / "state.db")
    bar_store = ParquetBarStore(data_dir / "parquet")
    universe = load_universe(cfg_dir)
    generate_synthetic_dataset(universe=universe, bar_store=bar_store, db=db, days=320, seed=31)
    from agy_trader.cli.main import _score_unscored_news

    _score_unscored_news(db, LexiconSentimentScorer())

    spy_df = bar_store.load_bars("SPY", "1d")
    last_bar_date = ensure_utc(spy_df["timestamp"].iloc[-1].to_pydatetime()).date()
    win_start = datetime(last_bar_date.year, last_bar_date.month, last_bar_date.day, 20, 42, tzinfo=UTC)

    webhook = "https://discord.com/api/webhooks/123456789012345678/boot_alert_tok"
    route = respx.post(webhook).mock(return_value=httpx.Response(204))
    settings = EnvSettings(
        alpaca_api_key="paper-key",
        alpaca_secret_key="paper-secret",
        alpaca_paper=True,
        nlp_backend="lexicon",
        agy_data_dir=data_dir,
        agy_config_dir=cfg_dir,
        discord_webhook_url=webhook,
    )

    # Seed open order that becomes rejected before TraderDaemon.startup() reconciles on boot
    boot_rej_cid = build_client_order_id(
        last_bar_date.isoformat(), "1540", "AAPL", OrderSide.buy, leg="p2m0"
    )
    db.upsert_live_order(
        client_order_id=boot_rej_cid,
        broker_order_id="brk-boot-rej",
        run_id="r-boot-prev",
        symbol="AAPL",
        side="buy",
        order_type="limit",
        qty=5.0,
        limit_price=200.0,
        status="new",
        reference_price=200.0,
        is_risk_reducing=False,
        submitted_at=win_start - timedelta(minutes=10),
        updated_at=win_start - timedelta(minutes=10),
    )

    tc = _FakeTradingClient()
    tc.clock_open = True
    tc.orders_by_cid[boot_rej_cid] = _FakeOrder(
        id="brk-boot-rej",
        client_order_id=boot_rej_cid,
        symbol="AAPL",
        side="buy",
        order_type="limit",
        qty="5",
        status="rejected",
        filled_qty="0",
    )
    tc.orders_by_id["brk-boot-rej"] = tc.orders_by_cid[boot_rej_cid]

    broker = AlpacaBroker(
        settings,
        db,
        trading_client=tc,
        limit_timeout_seconds=0.0,
        poll_interval_seconds=0.0,
        sleep_fn=lambda _: None,
        now_fn=lambda: win_start,
    )
    daemon = TraderDaemon(
        settings,
        data_dir,
        cfg_dir,
        db=db,
        bar_store=bar_store,
        broker=broker,
        network_check_fn=lambda: True,
    )
    daemon.startup(now_utc=win_start)

    hb = db.get_daemon_heartbeats()["trader"]
    assert hb["status"] == "degraded"
    assert hb["details"]["execution_health"] == "degraded"
    assert hb["details"]["failed_orders"]
    assert route.call_count == 1
    assert "reconciled_order_failed" in json.dumps(
        json.loads(route.calls[0].request.content.decode("utf-8"))
    )

    # Cross-tick open :swstp: order in open_orders must defer scheduled rebalance even when mark is above stop
    swstp_cid = build_client_order_id(
        last_bar_date.isoformat(), "swstp", "MINI", OrderSide.sell, leg="swabc123"
    )
    open_sw = _FakeOrder(
        id="brk-open-swstp",
        client_order_id=swstp_cid,
        symbol="MINI",
        side="sell",
        order_type="market",
        qty="0.45",
        status="new",
    )
    tc.positions = [_FakePosition("MINI", "0.45", "500.00", "510.00", "4.50", side="long")]
    tc.orders_by_id[open_sw.id] = open_sw
    tc.orders_by_cid[swstp_cid] = open_sw
    db.replace_live_positions(
        [
            {
                "symbol": "MINI",
                "qty": 0.45,
                "avg_entry_price": 500.0,
                "market_price": 510.0,
                "unrealized_pnl": 4.5,
                "stop_order_id": "software",
                "stop_price": 475.0,
                "updated_at": win_start,
            }
        ]
    )
    daemon._snapshot_client = types.SimpleNamespace(
        get_stock_snapshot=lambda req: {
            s: types.SimpleNamespace(
                latest_trade=types.SimpleNamespace(price=510.0, timestamp=win_start),
                latest_quote=None,
                minute_bar=None,
                daily_bar=None,
            )
            for s in (
                [req.symbol_or_symbols]
                if isinstance(req.symbol_or_symbols, str)
                else req.symbol_or_symbols
            )
        }
    )
    res_defer = daemon.run_once(now_utc=win_start)
    assert res_defer["rebalance_ran"] is False


def test_trader_daemon_sleep_clamping_closing_snapshot_and_offhours_carryforward(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify TraderDaemon closed-hours sleep clamping, closing-window snapshots, and zero-network off-hours snapshots."""
    from agy_ops.daemons.common import NY_TZ

    data_dir = tmp_path / "data"
    db = StateDB(data_dir / "state.db")
    bar_store = ParquetBarStore(data_dir / "parquet")
    universe = load_universe(REPO_CONFIG_DIR)
    generate_synthetic_dataset(universe=universe, bar_store=bar_store, db=db, days=120, seed=11)

    spy_df = bar_store.load_bars("SPY", "1d")
    last_ts = ensure_utc(spy_df["timestamp"].iloc[-1].to_pydatetime())
    for sym in ("SPMO", "QMOM"):
        bar_store.save_bars(
            sym,
            _make_daily_bars(sym, 30, last_ts, base_price=75.0),
            timeframe="1d",
            allow_overwrite=True,
        )

    tc = _FakeTradingClient()
    snap_calls = 0

    class _CountingSnapClient:
        def get_stock_snapshot(self, req: Any) -> dict[str, Any]:
            nonlocal snap_calls
            snap_calls += 1
            syms = req.symbol_or_symbols
            if isinstance(syms, str):
                syms = [syms]
            return {
                s: types.SimpleNamespace(
                    latest_trade=types.SimpleNamespace(price=123.45, timestamp=datetime.now(UTC)),
                    latest_quote=None,
                    minute_bar=None,
                    daily_bar=None,
                )
                for s in syms
            }

    yf_calls = 0

    def _fail_if_offhours_yf(symbol: str) -> float | None:
        nonlocal yf_calls
        yf_calls += 1
        return 222.22 if symbol == "SPMO" else 333.33

    monkeypatch.setattr("agy_ops.daemons.trader.fetch_yfinance_latest_mark", _fail_if_offhours_yf)

    settings = EnvSettings(
        alpaca_api_key="paper-key",
        alpaca_secret_key="paper-secret",
        alpaca_paper=True,
        nlp_backend="lexicon",
        agy_data_dir=data_dir,
        agy_config_dir=REPO_CONFIG_DIR,
    )
    broker = AlpacaBroker(
        settings,
        db,
        trading_client=tc,
        quote_client=_FakeQuoteClient({}),
        limit_timeout_seconds=0.0,
        poll_interval_seconds=0.0,
        sleep_fn=lambda _: None,
    )
    daemon = TraderDaemon(
        settings,
        data_dir,
        REPO_CONFIG_DIR,
        db=db,
        bar_store=bar_store,
        broker=broker,
        snapshot_client=_CountingSnapClient(),
        network_check_fn=lambda: True,
    )
    assert daemon.poll_interval_open_seconds == 30.0
    assert daemon.poll_interval_closed_seconds == 1800.0
    assert daemon.snapshot_interval_open_seconds == 1800.0
    assert daemon.snapshot_interval_closed_seconds == 3600.0

    # 1) Sleep clamping: RTH=30s, far closed=1800s, near 09:30 ET open clamps to secs_to_open
    tc.clock_open = True
    assert daemon.get_sleep_seconds(datetime(2026, 12, 7, 15, 0, tzinfo=UTC)) == pytest.approx(30.0)
    tc.clock_open = False
    assert daemon.get_sleep_seconds(datetime(2026, 12, 7, 12, 0, tzinfo=UTC)) == pytest.approx(1800.0)
    near_open = datetime(2026, 12, 7, 9, 25, tzinfo=NY_TZ).astimezone(UTC)
    assert daemon.get_sleep_seconds(near_open) == pytest.approx(300.0)

    # 2) Closing-window snapshot guarantee: regular close (15:56 ET) triggers even < 30m after prior snap
    # Mark rebalance checkpoints completed so closing-window snapshot is tested independently of rebalance
    db.record_daemon_event(
        "trader",
        "rebalance",
        {"session_date": "2026-12-07", "checkpoint": "15:40", "status": "completed"},
        timestamp=datetime(2026, 12, 7, 20, 41, tzinfo=UTC),
    )
    db.record_daemon_event(
        "trader",
        "rebalance",
        {"session_date": "2026-11-27", "checkpoint": "12:40", "status": "completed"},
        timestamp=datetime(2026, 11, 27, 17, 41, tzinfo=UTC),
    )
    tc.clock_open = True
    reg_mid = datetime(2026, 12, 7, 15, 45, tzinfo=NY_TZ).astimezone(UTC)
    daemon._last_snapshot_at = reg_mid - timedelta(minutes=10)
    # 15:45 ET is outside 5m closing window and < 30m -> no snapshot
    tc.get_clock = lambda: types.SimpleNamespace(is_open=True, next_close=None)  # type: ignore[method-assign]
    res_before_close_win = daemon.run_once(now_utc=reg_mid)
    assert res_before_close_win["rebalance_ran"] is False
    assert res_before_close_win["snapshot_recorded"] is False

    reg_close_win = datetime(2026, 12, 7, 15, 56, tzinfo=NY_TZ).astimezone(UTC)
    # 21m after _last_snapshot_at (>300s) inside [15:55, 16:00) -> forces snapshot!
    res_reg_close = daemon.run_once(now_utc=reg_close_win)
    assert res_reg_close["rebalance_ran"] is False
    assert res_reg_close["snapshot_recorded"] is True
    # Running again 2 min later (15:58 ET) does NOT re-trigger within 300s guard
    res_reg_close_dup = daemon.run_once(now_utc=reg_close_win + timedelta(minutes=2))
    assert res_reg_close_dup["snapshot_recorded"] is False

    # 3) Half-day closing-window guarantee (Black Friday 2026-11-27 12:56 ET via calendar fallback & next_close)
    bf_close_utc = datetime(2026, 11, 27, 13, 0, tzinfo=NY_TZ).astimezone(UTC)
    bf_win = datetime(2026, 11, 27, 12, 56, tzinfo=NY_TZ).astimezone(UTC)
    daemon._last_snapshot_at = bf_win - timedelta(minutes=10)
    tc.get_clock = lambda: types.SimpleNamespace(is_open=True, next_close=None)  # type: ignore[method-assign]
    res_bf_cal = daemon.run_once(now_utc=bf_win)
    assert res_bf_cal["rebalance_ran"] is False
    assert res_bf_cal["snapshot_recorded"] is True

    bf_win2 = datetime(2026, 11, 27, 12, 57, tzinfo=NY_TZ).astimezone(UTC)
    daemon._last_snapshot_at = bf_win2 - timedelta(minutes=10)
    tc.get_clock = lambda: types.SimpleNamespace(is_open=True, next_close=bf_close_utc)  # type: ignore[method-assign]
    res_bf_close = daemon.run_once(now_utc=bf_win2)
    assert res_bf_close["rebalance_ran"] is False
    assert res_bf_close["snapshot_recorded"] is True

    # 4) Off-hours snapshot: 0 snapshot client calls & 0 yfinance calls; carries forward prior benchmarks
    snap_calls_before_off = snap_calls
    yf_calls_before_off = yf_calls
    tc.get_clock = lambda: types.SimpleNamespace(is_open=False, next_close=None)  # type: ignore[method-assign]
    tc.account = _FakeAccount(equity="101234.56", cash="51234.56", last_equity="100000.00")
    off_now = datetime(2026, 12, 7, 20, 0, tzinfo=NY_TZ).astimezone(UTC)
    daemon._last_snapshot_at = off_now - timedelta(hours=2)
    res_off = daemon.run_once(now_utc=off_now)
    assert res_off["snapshot_recorded"] is True
    assert snap_calls == snap_calls_before_off
    assert yf_calls == yf_calls_before_off
    latest_off = db.get_latest_portfolio_snapshot()
    assert latest_off is not None
    assert latest_off["equity"] == pytest.approx(101234.56)
    assert latest_off["spy_close"] == pytest.approx(123.45)
    assert latest_off["spmo_close"] == pytest.approx(123.45)
    assert latest_off["qmom_close"] == pytest.approx(123.45)
    assert latest_off["ew50_index"] is not None

    # When prior snapshot has None benchmark fields, off-hours falls back to Parquet-only (still 0 network calls)
    db.insert_portfolio_snapshot(
        timestamp=off_now + timedelta(minutes=5),
        equity=101000.0,
        cash=50000.0,
        buying_power=100000.0,
        gross_exposure=0.0,
        net_exposure=0.0,
        daily_pnl_pct=0.0,
        drawdown_pct=0.0,
        high_water_mark=101000.0,
        spy_close=None,
        ew50_index=None,
        spmo_close=None,
        qmom_close=None,
    )
    daemon._last_snapshot_at = off_now - timedelta(hours=2)
    res_off_pq = daemon.run_once(now_utc=off_now + timedelta(hours=2))
    assert res_off_pq["snapshot_recorded"] is True
    assert snap_calls == snap_calls_before_off
    assert yf_calls == yf_calls_before_off
    latest_pq = db.get_latest_portfolio_snapshot()
    assert latest_pq is not None
    assert latest_pq["spy_close"] == pytest.approx(float(spy_df["close"].iloc[-1]))
    assert latest_pq["spmo_close"] == pytest.approx(
        float(bar_store.load_bars("SPMO", "1d")["close"].iloc[-1])
    )
    assert latest_pq["qmom_close"] == pytest.approx(
        float(bar_store.load_bars("QMOM", "1d")["close"].iloc[-1])
    )


def test_market_data_daemon_no_rth_snapshots_and_eod_sleep_clamping(tmp_path: Path) -> None:
    """Verify MarketDataDaemon removes RTH snapshot polling and clamps sleep to EOD + 5m."""
    from agy_ops.daemons.common import NY_TZ

    data_dir = tmp_path / "data"
    universe = load_universe(REPO_CONFIG_DIR)
    symbols = [u.symbol for u in universe]
    boot_dt = datetime(2026, 12, 7, 13, 0, tzinfo=UTC)  # 08:00 EST
    bars_map = {sym: _make_daily_bars(sym, 310, boot_dt - timedelta(days=1)) for sym in symbols}
    db = StateDB(data_dir / "state.db")
    bar_store = ParquetBarStore(data_dir / "parquet")

    snap_calls = 0

    class _NoCallSnapClient:
        def get_stock_snapshot(self, _req: Any) -> dict[str, Any]:
            nonlocal snap_calls
            snap_calls += 1
            return {}

    tc = _FakeTradingClient()
    tc.clock_open = True
    daemon = MarketDataDaemon(
        EnvSettings(agy_data_dir=data_dir, agy_config_dir=REPO_CONFIG_DIR),
        data_dir,
        REPO_CONFIG_DIR,
        db=db,
        bar_store=bar_store,
        market_provider=_StubMarketProvider(bars_map),
        macro_provider=_StubMacroProvider(),
        earnings_provider=_StubEarningsProvider(),
        sec_provider=_StubSecProvider(),
        etf_holdings_provider=_StubEtfHoldingsProvider(),
        snapshot_client=_NoCallSnapClient(),
        trading_client=tc,
        network_check_fn=lambda: True,
        min_bars_required=300,
    )
    assert daemon.poll_interval_open_seconds == 900.0
    assert daemon.poll_interval_closed_seconds == 1800.0

    # Before boot backfill done -> clamps to eod_retry_interval_seconds (300s)
    assert daemon.get_sleep_seconds(boot_dt) == pytest.approx(300.0)

    daemon.startup(now_utc=boot_dt)
    assert daemon._boot_backfill_done is True

    # RTH run_once makes 0 calls to get_stock_snapshot and omits dead snapshot keys
    rth_now = datetime(2026, 12, 7, 11, 0, tzinfo=NY_TZ).astimezone(UTC)
    rth_res = daemon.run_once(now_utc=rth_now)
    assert rth_res["status"] == "healthy"
    assert snap_calls == 0
    assert "snapshots_count" not in rth_res
    assert "latest_snapshot_at" not in rth_res
    assert daemon.get_sleep_seconds(rth_now) == pytest.approx(900.0)

    # Approaching EOD ready (15:56 ET -> 9 min to 16:05 ET = 540s < 900s)
    pre_eod = datetime(2026, 12, 7, 15, 56, tzinfo=NY_TZ).astimezone(UTC)
    assert daemon.get_sleep_seconds(pre_eod) == pytest.approx(540.0)

    # Half-day Black Friday approaching EOD ready (12:55 ET -> 10 min to 13:05 ET = 600s < 900s)
    bf_pre_eod = datetime(2026, 11, 27, 12, 55, tzinfo=NY_TZ).astimezone(UTC)
    assert daemon.get_sleep_seconds(bf_pre_eod) == pytest.approx(600.0)

    # Past 16:05 ET when EOD not yet done -> retries at 300s
    tc.clock_open = False
    post_eod = datetime(2026, 12, 7, 16, 6, tzinfo=NY_TZ).astimezone(UTC)
    assert daemon.get_sleep_seconds(post_eod) == pytest.approx(300.0)

    # Once EOD succeeds for session -> returns closed base 1800s
    eod_res = daemon.run_once(now_utc=post_eod)
    assert eod_res["eod_ran"] is True
    assert daemon.get_sleep_seconds(post_eod + timedelta(minutes=1)) == pytest.approx(1800.0)

    # Weekend -> closed base 1800s
    sat_dt = datetime(2026, 12, 5, 16, 0, tzinfo=UTC)
    assert daemon.get_sleep_seconds(sat_dt) == pytest.approx(1800.0)


def test_news_nlp_daemon_archive_batch_mode_and_active_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify NewsNlpDaemon 12h archive batching/scorer unloading vs 900s active polling."""
    from agy_ops.reporting.digests import _expected_heartbeat_max_age

    # Heartbeat thresholds aligned with new daemon intervals
    assert _expected_heartbeat_max_age("news-nlp", market_open=True) == 2400.0
    assert _expected_heartbeat_max_age("news-nlp", market_open=False) == 2400.0
    assert _expected_heartbeat_max_age("trader", market_open=True) == 180.0
    assert _expected_heartbeat_max_age("trader", market_open=False) == 2400.0
    assert _expected_heartbeat_max_age("market-data", market_open=True) == 1500.0
    assert _expected_heartbeat_max_age("market-data", market_open=False) == 2400.0

    data_dir = tmp_path / "data"
    cfg_dir = tmp_path / "config"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(REPO_CONFIG_DIR / "universe.yaml", cfg_dir / "universe.yaml")
    raw_strat = yaml.safe_load((REPO_CONFIG_DIR / "strategy.yaml").read_text(encoding="utf-8"))
    raw_strat["strategy"]["w_news_sentiment"] = 0.0
    (cfg_dir / "strategy.yaml").write_text(yaml.safe_dump(raw_strat), encoding="utf-8")

    db = StateDB(data_dir / "state.db")
    scorer_creations = 0

    def _fake_create_scorer(_backend: str) -> LexiconSentimentScorer:
        nonlocal scorer_creations
        scorer_creations += 1
        return LexiconSentimentScorer()

    monkeypatch.setattr("agy_ops.daemons.news_nlp.create_sentiment_scorer", _fake_create_scorer)

    fetch_calls = 0

    class _CountingNewsProv(NewsProvider):
        def fetch_news(self, symbols: list[str], start: datetime, end: datetime) -> list[NewsArticle]:
            nonlocal fetch_calls
            fetch_calls += 1
            return [
                NewsArticle(
                    article_id=f"alp:{fetch_calls}",
                    published_at=end - timedelta(minutes=5),
                    headline=f"AAPL posts steady revenue #{fetch_calls}",
                    source="benzinga",
                    symbols=["AAPL"],
                )
            ]

    t0 = datetime(2026, 12, 7, 14, 0, tzinfo=UTC)
    daemon = NewsNlpDaemon(
        EnvSettings(agy_data_dir=data_dir, agy_config_dir=cfg_dir, nlp_backend="lexicon"),
        data_dir,
        cfg_dir,
        db=db,
        alpaca_news_provider=_CountingNewsProv(),
        finnhub_news_provider=_StubNewsProvider([]),
        rss_collector=list,
        yfinance_collector=lambda _syms: [],
        network_check_fn=lambda: True,
    )

    # 1) Archive mode startup skips eager scorer load
    daemon.startup(now_utc=t0)
    assert daemon._archive_mode is True
    assert daemon._scorer is None
    assert scorer_creations == 0
    boot_evs = db.get_daemon_events(daemon_name="news-nlp", event_type="boot", limit=1)
    assert boot_evs[0]["details"]["archive_mode"] is True
    assert daemon.get_sleep_seconds(t0) == pytest.approx(1800.0)

    # 2) First cycle runs batch ingest+score, then unloads owned scorer
    r1 = daemon.run_once(now_utc=t0)
    assert r1["mode"] == "archive_batch"
    assert r1["archive_mode"] is True
    assert r1["ingest_ran"] is True
    assert r1["articles_saved"] == 1
    assert r1["articles_scored"] == 1
    assert fetch_calls == 1
    assert scorer_creations == 1
    assert daemon._scorer is None

    # 3) Intermediate cycles within 12h skip HTTP & scoring, sleeping 1800s and clamping near 12h
    assert daemon.get_sleep_seconds(t0 + timedelta(minutes=30)) == pytest.approx(1800.0)
    r2 = daemon.run_once(now_utc=t0 + timedelta(minutes=30))
    assert r2["mode"] == "archive_idle"
    assert r2["archive_mode"] is True
    assert r2["ingest_ran"] is False
    assert r2["articles_saved"] == 0
    assert fetch_calls == 1
    assert scorer_creations == 1

    near_12h = t0 + timedelta(hours=11, minutes=50)
    assert daemon.get_sleep_seconds(near_12h) == pytest.approx(600.0)

    # 4) force_ingest=True overrides archive idle skip
    r_forced = daemon.run_once(now_utc=t0 + timedelta(hours=1), force_ingest=True)
    assert r_forced["mode"] == "archive_batch"
    assert r_forced["ingest_ran"] is True
    assert fetch_calls == 2
    assert scorer_creations == 2
    assert daemon._scorer is None

    # 5) After 12h elapsed from last ingest -> next batch runs
    r3 = daemon.run_once(now_utc=t0 + timedelta(hours=13))
    assert r3["mode"] == "archive_batch"
    assert r3["ingest_ran"] is True
    assert fetch_calls == 3
    assert scorer_creations == 3
    assert daemon._scorer is None

    # 5b) All-4-sources outage in archive mode must NOT advance _last_ingest_at (retries next heartbeat)
    class _FailingNewsProv(NewsProvider):
        def fetch_news(self, symbols: list[str], start: datetime, end: datetime) -> list[NewsArticle]:
            raise OSError("upstream down")

    outage_daemon = NewsNlpDaemon(
        EnvSettings(agy_data_dir=data_dir, agy_config_dir=cfg_dir, nlp_backend="lexicon"),
        data_dir,
        cfg_dir,
        db=db,
        alpaca_news_provider=_FailingNewsProv(),
        finnhub_news_provider=_FailingNewsProv(),
        rss_collector=lambda: (_ for _ in ()).throw(OSError("rss down")),
        yfinance_collector=lambda _syms: (_ for _ in ()).throw(OSError("yf down")),
        network_check_fn=lambda: True,
    )
    outage_daemon.startup(now_utc=t0 + timedelta(hours=13, minutes=1))
    r_fail = outage_daemon.run_once(now_utc=t0 + timedelta(hours=13, minutes=2))
    assert r_fail["status"] == "degraded"
    assert r_fail["ingest_ran"] is True
    assert outage_daemon._last_ingest_at is None
    assert scorer_creations == 3  # 0 unscored articles -> did not load scorer at all
    # Next cycle 30m later retries immediately instead of masking outage for 12h
    outage_daemon._alpaca_news_provider = _CountingNewsProv()
    r_rec = outage_daemon.run_once(now_utc=t0 + timedelta(hours=13, minutes=32))
    assert r_rec["status"] == "healthy"
    assert r_rec["ingest_ran"] is True
    assert outage_daemon._last_ingest_at == t0 + timedelta(hours=13, minutes=32)
    assert scorer_creations == 4

    # 6) Active mode (w_news_sentiment > 0.0): eager load on startup, 900s sleep, runs every cycle
    raw_strat["strategy"]["w_news_sentiment"] = 0.2
    (cfg_dir / "strategy.yaml").write_text(yaml.safe_dump(raw_strat), encoding="utf-8")
    active_daemon = NewsNlpDaemon(
        EnvSettings(agy_data_dir=data_dir, agy_config_dir=cfg_dir, nlp_backend="lexicon"),
        data_dir,
        cfg_dir,
        db=db,
        alpaca_news_provider=_CountingNewsProv(),
        finnhub_news_provider=_StubNewsProvider([]),
        rss_collector=list,
        yfinance_collector=lambda _syms: [],
        network_check_fn=lambda: True,
    )
    active_daemon.startup(now_utc=t0 + timedelta(hours=14))
    assert active_daemon._archive_mode is False
    assert active_daemon._scorer is not None
    assert scorer_creations == 5
    assert active_daemon.get_sleep_seconds(t0 + timedelta(hours=14)) == pytest.approx(900.0)

    ra1 = active_daemon.run_once(now_utc=t0 + timedelta(hours=14, minutes=1))
    ra2 = active_daemon.run_once(now_utc=t0 + timedelta(hours=14, minutes=16))
    assert ra1["mode"] == "active"
    assert ra1["archive_mode"] is False
    assert ra1["ingest_ran"] is True
    assert ra2["mode"] == "active"
    assert ra2["ingest_ran"] is True
    assert active_daemon._scorer is not None
    assert fetch_calls == 6


