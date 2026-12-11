from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest
import yaml
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from agy_ops.daemons.market_data import MarketDataDaemon
from agy_ops.daemons.trader import TraderDaemon
from agy_ops.dashboard.app import create_dashboard_app, is_allowed_host_header
from agy_ops.reporting import build_readiness_report
from agy_trader.cli.main import app as trader_cli_app
from agy_trader.core.blackout import issuer_share_class_group, resolve_live_blackout
from agy_trader.core.calendar import advance_nyse_trading_days
from agy_trader.core.config import EnvSettings
from agy_trader.core.models import (
    AssetType,
    NewsArticle,
    OrderSide,
    ProposedOrder,
    RiskVerdict,
    UniverseSymbol,
)
from agy_trader.execution.alpaca_broker import AlpacaBroker, build_client_order_id
from agy_trader.storage.db import StateDB
from agy_trader.storage.parquet_store import CorporateActionMismatchError, ParquetBarStore
from tests.fixtures.simulated_alpaca import (
    SimulatedMarketAndQuoteClient,
    SimulatedMarketDataProvider,
    SimulatedTradingClient,
)

NY_TZ = ZoneInfo("America/New_York")


def _make_daily_bars(
    dates: list[date],
    closes: np.ndarray,
    *,
    volume: float = 200_000.0,
) -> pd.DataFrame:
    ts = [datetime(d.year, d.month, d.day, 16, 0, tzinfo=NY_TZ).astimezone(UTC) for d in dates]
    return pd.DataFrame(
        {
            "timestamp": ts,
            "open": closes * 0.995,
            "high": closes * 1.01,
            "low": closes * 0.99,
            "close": closes,
            "volume": np.full(len(dates), volume, dtype=float),
            "vwap": closes,
        }
    )


def _trading_dates_ending(end_d: date, count: int) -> list[date]:
    days = pd.bdate_range(end=end_d, periods=count + 20, freq="B").date.tolist()
    return [d for d in days if not (d.month == 11 and d.day == 26) and not (d.month == 12 and d.day == 25)][-count:]


def _write_minimal_config(cfg_dir: Path, symbols: list[dict[str, Any]], *, strategy_overrides: dict[str, Any] | None = None, risk_overrides: dict[str, Any] | None = None) -> None:
    cfg_dir.mkdir(parents=True, exist_ok=True)
    strat = {
        "momentum_mode": "m2_residual",
        "top_k_long": 2,
        "top_k_short": 0,
        "w_news_sentiment": 0.0,
        "w_insider": 0.0,
        "w_pead": 0.0,
        "regime_mode": "none",
        "rebalance_schedule": "every_n_days",
        "rebalance_checkpoints_et": ["15:40"],
        "exclude_etfs_from_equity_slots": True,
        "allow_fractional_longs": False,
    }
    if strategy_overrides:
        strat.update(strategy_overrides)
    risk = {
        "max_long_position_pct": 0.50,
        "max_sector_gross_pct": 1.0,
        "max_gross_exposure": 1.0,
        "max_net_exposure": 1.0,
        "max_data_staleness_minutes": 15.0,
        "earnings_blackout_days": None,
        "max_drawdown_halt_pct": 0.14,
        "daily_loss_halt_pct": 0.06,
        "max_drawdown_cooldown_days": 5,
    }
    if risk_overrides:
        risk.update(risk_overrides)
    (cfg_dir / "strategy.yaml").write_text(
        yaml.safe_dump({"strategy": strat, "risk": risk, "backtest": {"benchmark_symbol": "SPY"}}),
        encoding="utf-8",
    )
    (cfg_dir / "universe.yaml").write_text(yaml.safe_dump({"symbols": symbols}), encoding="utf-8")


def test_scenario_1_corporate_action_splits_stop_rescale_and_parquet_guard(tmp_path: Path) -> None:
    """Forward 10:1 and reverse 1:5 splits rescale stops, avoid false stops, & refresh 5y bars."""
    data_dir = tmp_path / "data"
    cfg_dir = tmp_path / "config"
    env_p = tmp_path / ".env"
    env_p.write_text('BLACKOUT_PERIOD=""\n', encoding="utf-8")

    _write_minimal_config(
        cfg_dir,
        [
            {"symbol": "NVDA", "asset_type": "equity", "sector": "Technology", "shortable_default": True},
            {"symbol": "SPY", "asset_type": "etf", "sector": "Broad Market", "shortable_default": True},
        ],
    )
    db = StateDB(data_dir / "state.db")
    bar_store = ParquetBarStore(data_dir / "parquet")
    now = datetime(2026, 12, 7, 15, 0, tzinfo=NY_TZ).astimezone(UTC)

    dates = _trading_dates_ending(date(2026, 12, 4), 140)
    pre_split_closes = np.linspace(800.0, 1000.0, len(dates))
    post_split_closes = pre_split_closes / 10.0
    bar_store.save_bars("NVDA", _make_daily_bars(dates, pre_split_closes), timeframe="1d")
    bar_store.save_bars("SPY", _make_daily_bars(dates, np.linspace(500.0, 520.0, len(dates))), timeframe="1d")

    tc = SimulatedTradingClient(cash=50_000.0, last_equity=60_000.0, now_fn=lambda: now, clock_open=True)
    tc.set_position("NVDA", qty=10.0, avg_entry_price=1000.0, market_price=1000.0)
    qc = SimulatedMarketAndQuoteClient(now_fn=lambda: now)
    qc.set_quote("NVDA", 1000.0)
    qc.set_quote("SPY", 520.0)

    settings = EnvSettings(alpaca_api_key="k", alpaca_secret_key="s", alpaca_paper=True, nlp_backend="lexicon")
    broker = AlpacaBroker(
        settings, db, trading_client=tc, quote_client=qc, env_file=env_p, config_dir=cfg_dir, now_fn=lambda: now
    )
    sync1 = broker.sync_protective_stops({"NVDA": 900.0}, session_date="2026-12-07", run_id="r1")
    assert tc.orders_by_id[sync1.submitted_stops["NVDA"]].stop_price == pytest.approx(900.0)

    # Apply 10-for-1 forward split: 10 @ 1000 -> 100 @ 100, open broker stop rescales 900 -> 90
    tc.apply_split("NVDA", 10.0)
    qc.set_quote("NVDA", 100.0)

    split_provider = SimulatedMarketDataProvider(
        {"NVDA": _make_daily_bars(dates, post_split_closes)}
    )
    daemon = TraderDaemon(
        settings,
        data_dir,
        cfg_dir,
        db=db,
        bar_store=bar_store,
        broker=broker,
        snapshot_client=qc,
        market_provider=split_provider,
        network_check_fn=lambda: True,
        env_file=env_p,
    )
    res = daemon.run_once(now_utc=now)
    assert res["status"] == "healthy"
    pos_row = {p["symbol"]: p for p in db.get_live_positions()}["NVDA"]
    assert float(pos_row["qty"]) == pytest.approx(100.0)
    assert float(pos_row["stop_price"]) == pytest.approx(90.0)
    assert len(split_provider.calls) == 1
    assert float(bar_store.load_bars("NVDA", "1d")["close"].iloc[-1]) == pytest.approx(100.0)

    # Verify 1-for-5 reverse split detection too
    tc.apply_split("NVDA", 0.2)
    qc.set_quote("NVDA", 500.0)
    recon_rev = broker.reconcile_with_broker(daemon_name="trader", record_if_clean=False)
    assert "NVDA" in recon_rev.split_adjusted_symbols
    pos_rev = {p["symbol"]: p for p in db.get_live_positions()}["NVDA"]
    assert float(pos_rev["qty"]) == pytest.approx(20.0)
    assert float(pos_rev["stop_price"]) == pytest.approx(450.0)

    # Parquet >45% 0-overlap discontinuity raises CorporateActionMismatchError
    future_dates = _trading_dates_ending(date(2026, 12, 18), 10)
    unadj_append = _make_daily_bars(future_dates, np.full(len(future_dates), 20.0))
    with pytest.raises(CorporateActionMismatchError):
        bar_store.save_bars("NVDA", unadj_append, timeframe="1d", allow_overwrite=False)


def test_scenario_2_prior_stop_fill_clamps_sell_no_naked_short_flip(tmp_path: Path) -> None:
    """Intraday partial stop fill before rebalance clamps closing sell qty to remaining position."""
    data_dir = tmp_path / "data"
    cfg_dir = tmp_path / "config"
    env_p = tmp_path / ".env"
    env_p.write_text('BLACKOUT_PERIOD=""\n', encoding="utf-8")
    _write_minimal_config(
        cfg_dir,
        [{"symbol": "AAPL", "asset_type": "equity", "sector": "Technology", "shortable_default": True}],
    )
    db = StateDB(data_dir / "state.db")
    now = datetime(2026, 12, 7, 15, 42, tzinfo=NY_TZ).astimezone(UTC)

    tc = SimulatedTradingClient(cash=10_000.0, last_equity=25_000.0, now_fn=lambda: now)
    tc.set_position("AAPL", qty=100.0, avg_entry_price=150.0, market_price=150.0)
    qc = SimulatedMarketAndQuoteClient(now_fn=lambda: now)
    qc.set_quote("AAPL", 140.0)

    settings = EnvSettings(alpaca_api_key="k", alpaca_secret_key="s", alpaca_paper=True)
    broker = AlpacaBroker(
        settings,
        db,
        trading_client=tc,
        quote_client=qc,
        limit_timeout_seconds=0.0,
        poll_interval_seconds=0.0,
        sleep_fn=lambda _: None,
        now_fn=lambda: now,
        env_file=env_p,
        config_dir=cfg_dir,
    )
    sync_res = broker.sync_protective_stops({"AAPL": 140.0}, session_date="2026-12-07", run_id="s1")
    stp_cid = next(o.client_order_id for o in tc.orders_by_id.values() if o.order_type == "stop")
    stp_id = tc.orders_by_cid[stp_cid].id
    assert tc.orders_by_id[sync_res.submitted_stops["AAPL"]].stop_price == pytest.approx(140.0)

    # Intraday stop partially fills 40 shares -> only 60 remain long
    tc.simulate_stop_fill(stp_id, fill_qty=40.0, fill_price=140.0)
    assert tc.positions["AAPL"].qty == pytest.approx(60.0)

    # Risk-reducing exit verdict still asks for full 100 -> must clamp to 60 and NEVER flip short!
    verdict = RiskVerdict(
        approved=True,
        order=ProposedOrder(
            symbol="AAPL",
            side=OrderSide.sell,
            qty=100.0,
            is_risk_reducing=True,
            reference_price=140.0,
        ),
        adjusted_qty=100.0,
    )
    report = broker.execute_verdicts([verdict], session_date="2026-12-07", checkpoint="1540", run_id="reb1")
    assert report.errors == []
    assert "AAPL" not in tc.positions
    assert report.records[0].requested_qty == pytest.approx(60.0)
    assert report.records[0].filled_qty == pytest.approx(60.0)


def test_scenario_3_pass1_underfill_gates_pass2_and_marks_partial(tmp_path: Path) -> None:
    """Pass-1 sell underfill (<98%) blocks Pass-2 buys and avoids 'completed' rebalance status."""
    data_dir = tmp_path / "data"
    cfg_dir = tmp_path / "config"
    env_p = tmp_path / ".env"
    env_p.write_text('BLACKOUT_PERIOD=""\n', encoding="utf-8")
    _write_minimal_config(
        cfg_dir,
        [
            {"symbol": "AAPL", "asset_type": "equity", "sector": "Technology", "shortable_default": True},
            {"symbol": "MSFT", "asset_type": "equity", "sector": "Technology", "shortable_default": True},
            {"symbol": "NVDA", "asset_type": "equity", "sector": "Technology", "shortable_default": True},
            {"symbol": "SPY", "asset_type": "etf", "sector": "Broad Market", "shortable_default": True},
        ],
        strategy_overrides={"min_signal_threshold": 0.0, "w_trend": 1.0, "w_pullback": 0.0},
    )
    db = StateDB(data_dir / "state.db")
    bar_store = ParquetBarStore(data_dir / "parquet")
    now = datetime(2026, 12, 7, 15, 42, tzinfo=NY_TZ).astimezone(UTC)
    dates = _trading_dates_ending(date(2026, 12, 4), 140)
    bar_store.save_bars("SPY", _make_daily_bars(dates, np.linspace(500.0, 520.0, 140)), "1d")
    bar_store.save_bars("AAPL", _make_daily_bars(dates, np.linspace(200.0, 150.0, 140)), "1d")  # lagging loser
    bar_store.save_bars("MSFT", _make_daily_bars(dates, np.linspace(300.0, 420.0, 140)), "1d")  # winner
    bar_store.save_bars("NVDA", _make_daily_bars(dates, np.linspace(100.0, 140.0, 140)), "1d")  # winner

    tc = SimulatedTradingClient(cash=0.0, last_equity=15_000.0, now_fn=lambda: now, clock_open=True)
    tc.set_position("AAPL", qty=100.0, avg_entry_price=160.0, market_price=150.0)
    qc = SimulatedMarketAndQuoteClient(now_fn=lambda: now)
    qc.set_quote("AAPL", 150.0)
    qc.set_quote("MSFT", 420.0)
    qc.set_quote("NVDA", 140.0)
    qc.set_quote("SPY", 520.0)

    def _underfill_aapl(req: Any, _sim: SimulatedTradingClient) -> dict[str, Any] | None:
        if getattr(req, "symbol", "") == "AAPL" and getattr(req, "limit_price", None) is not None:
            return {"status": "done_for_day", "fill_qty": 20.0, "fill_price": 150.0}
        return None

    tc.submit_hook = _underfill_aapl
    settings = EnvSettings(alpaca_api_key="k", alpaca_secret_key="s", alpaca_paper=True, nlp_backend="lexicon")
    broker = AlpacaBroker(
        settings,
        db,
        trading_client=tc,
        quote_client=qc,
        limit_timeout_seconds=0.0,
        poll_interval_seconds=0.0,
        sleep_fn=lambda _: None,
        now_fn=lambda: now,
        env_file=env_p,
        config_dir=cfg_dir,
    )
    daemon = TraderDaemon(
        settings, data_dir, cfg_dir, db=db, bar_store=bar_store, broker=broker, snapshot_client=qc,
        network_check_fn=lambda: True, env_file=env_p,
    )
    res = daemon.run_once(now_utc=now)
    assert res["rebalance_ran"] is True
    assert res["rebalance"]["status"] == "partial_execution"
    assert res["rebalance"]["gated_count"] >= 1
    assert "MSFT" not in tc.positions and "NVDA" not in tc.positions
    assert not db.has_session_rebalance_completed("2026-12-07", "15:40")


def test_scenario_4_close_cutoff_and_partial_fill_crash_recovery(tmp_path: Path) -> None:
    """Close cutoff (close-90s) blocks market fallback; crash after partial limit fill recovers remainder."""
    data_dir = tmp_path / "data"
    cfg_dir = tmp_path / "config"
    env_p = tmp_path / ".env"
    env_p.write_text('BLACKOUT_PERIOD=""\n', encoding="utf-8")
    _write_minimal_config(
        cfg_dir,
        [{"symbol": "MSFT", "asset_type": "equity", "sector": "Technology", "shortable_default": True}],
    )
    db = StateDB(data_dir / "state.db")
    clock_state = {"now": datetime(2026, 12, 7, 15, 58, 20, tzinfo=NY_TZ).astimezone(UTC)}
    late_now = datetime(2026, 12, 7, 15, 58, 35, tzinfo=NY_TZ).astimezone(UTC)
    close_utc = datetime(2026, 12, 7, 16, 0, 0, tzinfo=NY_TZ).astimezone(UTC)

    tc = SimulatedTradingClient(cash=100_000.0, last_equity=100_000.0, now_fn=lambda: clock_state["now"])
    qc = SimulatedMarketAndQuoteClient(now_fn=lambda: clock_state["now"])
    qc.set_quote("MSFT", 400.0)

    def _partial_timeout(req: Any, _sim: SimulatedTradingClient) -> dict[str, Any] | None:
        if getattr(req, "limit_price", None) is not None:
            # Advance clock past close-90s cutoff while limit rests
            clock_state["now"] = late_now
            return {"status": "accepted", "fill_qty": 40.0, "fill_price": 400.0}
        return None

    tc.submit_hook = _partial_timeout
    settings = EnvSettings(alpaca_api_key="k", alpaca_secret_key="s", alpaca_paper=True)
    broker1 = AlpacaBroker(
        settings, db, trading_client=tc, quote_client=qc,
        limit_timeout_seconds=0.0, poll_interval_seconds=0.0, sleep_fn=lambda _: None,
        now_fn=lambda: clock_state["now"], env_file=env_p, config_dir=cfg_dir,
    )
    v = RiskVerdict(
        approved=True,
        order=ProposedOrder(symbol="MSFT", side=OrderSide.buy, qty=100.0, reference_price=400.0),
        adjusted_qty=100.0,
    )
    rep1 = broker1.execute_verdicts(
        [v], session_date="2026-12-07", checkpoint="1540", run_id="run1", session_close_utc=close_utc
    )
    # 15:58:35 >= 15:58:30 cutoff -> limit stayed 40 filled and NO market fallback submitted!
    assert all(getattr(r, "limit_price", None) is not None for r in tc.submitted_requests)
    assert rep1.records[0].filled_qty == pytest.approx(40.0)
    assert "cutoff" in (rep1.records[0].error or "").lower()

    # Subsequent new order attempted after cutoff is blocked outright before submission
    v_new = RiskVerdict(
        approved=True,
        order=ProposedOrder(symbol="NVDA", side=OrderSide.buy, qty=10.0, reference_price=100.0),
        adjusted_qty=10.0,
    )
    qc.set_quote("NVDA", 100.0, timestamp=late_now)
    rep_cut = broker1.execute_verdicts(
        [v_new], session_date="2026-12-07", checkpoint="1541", run_id="run_cut", session_close_utc=close_utc
    )
    assert rep_cut.records[0].filled_qty == 0.0
    assert "cutoff" in (rep_cut.records[0].error or "").lower()

    # Now simulate recovery earlier in the day before cutoff: only the 60 remaining shares fill!
    recovery_now = datetime(2026, 12, 7, 15, 50, 0, tzinfo=NY_TZ).astimezone(UTC)
    tc._now_fn = lambda: recovery_now
    qc._now_fn = lambda: recovery_now
    qc.set_quote("MSFT", 400.0, timestamp=recovery_now)
    tc.submit_hook = None
    broker2 = AlpacaBroker(
        settings, db, trading_client=tc, quote_client=qc,
        limit_timeout_seconds=0.0, poll_interval_seconds=0.0, sleep_fn=lambda _: None,
        now_fn=lambda: recovery_now, env_file=env_p, config_dir=cfg_dir,
    )
    rep2 = broker2.execute_verdicts(
        [v], session_date="2026-12-07", checkpoint="1540", run_id="run2", session_close_utc=close_utc
    )
    assert rep2.errors == []
    assert tc.positions["MSFT"].qty == pytest.approx(100.0)  # never overbought 140!


def test_scenario_5_stale_held_position_aborts_rebalance_safely(tmp_path: Path) -> None:
    """Missing/stale held equity bars abort with 'aborted_stale_data' and never liquidate."""
    data_dir = tmp_path / "data"
    cfg_dir = tmp_path / "config"
    env_p = tmp_path / ".env"
    env_p.write_text('BLACKOUT_PERIOD=""\n', encoding="utf-8")
    _write_minimal_config(
        cfg_dir,
        [
            {"symbol": "AAPL", "asset_type": "equity", "sector": "Technology", "shortable_default": True},
            {"symbol": "MSFT", "asset_type": "equity", "sector": "Technology", "shortable_default": True},
            {"symbol": "SPY", "asset_type": "etf", "sector": "Broad Market", "shortable_default": True},
        ],
    )
    db = StateDB(data_dir / "state.db")
    bar_store = ParquetBarStore(data_dir / "parquet")
    now = datetime(2026, 12, 7, 15, 42, tzinfo=NY_TZ).astimezone(UTC)
    dates = _trading_dates_ending(date(2026, 12, 4), 140)
    bar_store.save_bars("SPY", _make_daily_bars(dates, np.linspace(500.0, 520.0, 140)), "1d")
    bar_store.save_bars("MSFT", _make_daily_bars(dates, np.linspace(300.0, 350.0, 140)), "1d")
    # Save only 20 bars for held AAPL (< MIN_HISTORY_BARS=65) + stale 45m quote!
    bar_store.save_bars("AAPL", _make_daily_bars(dates[-20:], np.linspace(190.0, 200.0, 20)), "1d")

    tc = SimulatedTradingClient(cash=50_000.0, last_equity=70_000.0, now_fn=lambda: now, clock_open=True)
    tc.set_position("AAPL", qty=100.0, avg_entry_price=200.0, market_price=200.0)
    qc = SimulatedMarketAndQuoteClient(now_fn=lambda: now)
    qc.set_quote("MSFT", 350.0)
    qc.set_quote("SPY", 520.0)
    qc.set_quote("AAPL", 200.0, timestamp=now - timedelta(minutes=45))

    settings = EnvSettings(alpaca_api_key="k", alpaca_secret_key="s", alpaca_paper=True, nlp_backend="lexicon")
    broker = AlpacaBroker(
        settings, db, trading_client=tc, quote_client=qc, env_file=env_p, config_dir=cfg_dir, now_fn=lambda: now
    )
    daemon = TraderDaemon(
        settings, data_dir, cfg_dir, db=db, bar_store=bar_store, broker=broker, snapshot_client=qc,
        network_check_fn=lambda: True, env_file=env_p,
    )
    res = daemon.run_once(now_utc=now)
    assert res["rebalance_ran"] is True
    assert res["rebalance"]["status"] == "aborted_stale_data"
    assert [r for r in tc.submitted_requests if getattr(r, "stop_price", None) is None] == []
    assert tc.positions["AAPL"].qty == pytest.approx(100.0)
    assert not db.has_session_rebalance_completed("2026-12-07", "15:40")
    assert not db.has_month_rebalance_completed(2026, 12, daemon_name="trader")


def test_scenario_6_multiprocess_contention_and_merge_overwrite_benchmarks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real cross-process SQLite ControlPlane + Parquet flock contention + merge_overwrite EOD sync."""
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True)
    db_path = data_dir / "state.db"
    StateDB(db_path).get_control_dials()

    # Cross-process atomic ControlPlane blacklist/dials + Parquet flock stress via 2 real OS subprocesses
    worker_code = (
        "import sys; from datetime import UTC, datetime, date; import pandas as pd; "
        "from agy_trader.core.control_plane import ControlPlane; "
        "from agy_trader.storage.db import StateDB; "
        "from agy_trader.storage.parquet_store import ParquetBarStore; "
        "db_p, pq_p, sym, actor = sys.argv[1:5]; "
        "db = StateDB(db_p); cp = ControlPlane(db); store = ParquetBarStore(pq_p); "
        "cp.add_blacklist(sym, actor=actor, reason='mp test'); "
        "df = pd.DataFrame({'timestamp':[datetime(2026,12,4,21,0,tzinfo=UTC)],'open':[100.0],'high':[101.0],'low':[99.0],'close':[100.0],'volume':[1000.0],'vwap':[100.0]}); "
        "store.save_bars('SHARED', df, timeframe='1d', merge_overwrite=True)"
    )
    env = dict(os.environ)
    p1 = subprocess.Popen([sys.executable, "-c", worker_code, str(db_path), str(data_dir / "parquet"), "AAPL", "w1"], env=env)
    p2 = subprocess.Popen([sys.executable, "-c", worker_code, str(db_path), str(data_dir / "parquet"), "MSFT", "w2"], env=env)
    assert p1.wait(timeout=20) == 0
    assert p2.wait(timeout=20) == 0

    final_dials = StateDB(db_path).get_control_dials()
    assert final_dials.active_blacklist(datetime.now(UTC)) == {"AAPL", "MSFT"}
    assert len(ParquetBarStore(data_dir / "parquet").load_bars("SHARED", "1d")) == 1

    # MarketDataDaemon EOD merge_overwrite preserves 350-day SPMO/QMOM history when updating last 20 bars
    cfg_dir = tmp_path / "config"
    _write_minimal_config(cfg_dir, [{"symbol": "SPY", "asset_type": "etf", "sector": "Broad Market", "shortable_default": True}])
    bar_store = ParquetBarStore(data_dir / "parquet")
    dates = _trading_dates_ending(date(2026, 12, 7), 350)
    bar_store.save_bars("SPMO", _make_daily_bars(dates[:-2], np.linspace(80.0, 100.0, 348)), "1d")
    bar_store.save_bars("QMOM", _make_daily_bars(dates[:-2], np.linspace(40.0, 50.0, 348)), "1d")

    md = MarketDataDaemon(
        EnvSettings(alpaca_data_feed="iex", agy_data_dir=data_dir, agy_config_dir=cfg_dir),
        data_dir,
        cfg_dir,
        db=StateDB(db_path),
        bar_store=bar_store,
        network_check_fn=lambda: True,
    )
    tail_df_spmo = _make_daily_bars(dates[-15:], np.linspace(98.0, 102.0, 15))
    tail_df_qmom = _make_daily_bars(dates[-15:], np.linspace(49.0, 52.0, 15))

    import agy_ops.daemons.market_data as md_mod

    monkeypatch.setattr(
        md_mod,
        "fetch_yfinance_consolidated_bars",
        lambda sym, **_kw: tail_df_spmo.copy() if sym == "SPMO" else tail_df_qmom.copy(),
    )
    now_eod = datetime(2026, 12, 7, 16, 15, tzinfo=NY_TZ).astimezone(UTC)
    saved = md._sync_consolidated_comparison_benchmarks(now_eod, period="1mo")
    assert saved >= 2
    assert len(bar_store.load_bars("SPMO", "1d")) == 350
    assert len(bar_store.load_bars("QMOM", "1d")) == 350
    assert float(bar_store.load_bars("SPMO", "1d")["close"].iloc[-1]) == pytest.approx(102.0)


def test_scenario_7_live_v4_ops_blackout_hwm_clock_crash_stop_and_dashboard_security(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """0-ETF/dropped-equity blackout, drawdown cooldown + reset-hwm, 09:30 sleep, crash stop, DNS rebinding."""
    data_dir = tmp_path / "data"
    cfg_dir = tmp_path / "config"
    env_p = tmp_path / ".env"
    env_p.write_text('BLACKOUT_PERIOD="LEN-B"\n', encoding="utf-8")

    # 1) 0-ETF universe + dropped verified equity XYZ exits cleanly while unknown VOX freezes; LEN.B/LEN-B grouped
    assert "LEN.B" in issuer_share_class_group("LEN-B")
    equity_uni = [
        UniverseSymbol(symbol="AAPL", asset_type=AssetType.equity, sector="Technology"),
        UniverseSymbol(symbol="LEN.B", asset_type=AssetType.equity, sector="Consumer Cyclical"),
    ]
    db = StateDB(data_dir / "state.db")
    db.upsert_known_asset_metadata(
        [UniverseSymbol(symbol="XYZ", asset_type=AssetType.equity, sector="Industrials")]
    )
    bo = resolve_live_blackout(
        env_file=env_p,
        require_env_file=True,
        db=db,
        universe=equity_uni,
        observed_broker_symbols=["AAPL", "XYZ", "VOX"],
    )
    assert bo.halted is False
    assert "XYZ" not in bo.frozen_symbols
    assert "VOX" in bo.frozen_symbols
    assert "LEN.B" in bo.frozen_symbols

    # 2) Drawdown kill-switch cooldown + agy ops reset-hwm + 09:30 clock-skew sleep <= 5s + -12% crash quote
    _write_minimal_config(
        cfg_dir,
        [
            {"symbol": "AAPL", "asset_type": "equity", "sector": "Technology", "shortable_default": True},
            {"symbol": "SPY", "asset_type": "etf", "sector": "Broad Market", "shortable_default": True},
        ],
    )
    bar_store = ParquetBarStore(data_dir / "parquet")
    now_open = datetime(2026, 12, 7, 10, 0, tzinfo=NY_TZ).astimezone(UTC)
    dates = _trading_dates_ending(date(2026, 12, 4), 140)
    bar_store.save_bars("SPY", _make_daily_bars(dates, np.linspace(500.0, 520.0, 140)), "1d")
    bar_store.save_bars("AAPL", _make_daily_bars(dates, np.linspace(150.0, 200.0, 140)), "1d")
    db.insert_portfolio_snapshot(
        timestamp=datetime(2026, 12, 4, 15, 55, tzinfo=NY_TZ).astimezone(UTC),
        equity=120_000.0, cash=120_000.0, buying_power=240_000.0,
        gross_exposure=0.0, net_exposure=0.0, daily_pnl_pct=0.0, drawdown_pct=0.0, high_water_mark=120_000.0,
    )

    tc = SimulatedTradingClient(cash=100_000.0, last_equity=100_000.0, now_fn=lambda: now_open, clock_open=True)
    qc = SimulatedMarketAndQuoteClient(now_fn=lambda: now_open)
    qc.set_quote("SPY", 520.0, timestamp=now_open)
    qc.set_quote("AAPL", 200.0, timestamp=now_open)
    settings = EnvSettings(alpaca_api_key="k", alpaca_secret_key="s", alpaca_paper=True, nlp_backend="lexicon")
    broker = AlpacaBroker(
        settings, db, trading_client=tc, quote_client=qc, env_file=env_p, config_dir=cfg_dir, now_fn=lambda: now_open
    )
    daemon = TraderDaemon(
        settings, data_dir, cfg_dir, db=db, bar_store=bar_store, broker=broker, snapshot_client=qc,
        network_check_fn=lambda: True, env_file=env_p,
    )
    daemon.startup(now_utc=now_open - timedelta(minutes=10))
    # Equity=100k vs HWM=120k (-16.67% <= -14%) -> sets cooldown date via advance_nyse_trading_days
    res_dd = daemon.run_once(now_utc=now_open)
    assert res_dd["paused"] is True
    dials_after_dd = db.get_control_dials()
    assert dials_after_dd.drawdown_halt_until_session == advance_nyse_trading_days(date(2026, 12, 7), 5).isoformat()

    # Run `agy ops reset-hwm` via CLI -> resets HWM & unpauses immediately on next tick
    runner = CliRunner()
    res_cli = runner.invoke(
        trader_cli_app,
        ["--data-dir", str(data_dir), "--config-dir", str(cfg_dir), "ops", "reset-hwm", "--equity", "100000", "--reason", "Reset after review", "--json"],
    )
    assert res_cli.exit_code == 0, res_cli.output
    assert json.loads(res_cli.stdout)["pause_new_entries"] is False
    res_post_reset = daemon.run_once(now_utc=now_open + timedelta(minutes=1))
    assert res_post_reset["paused"] is False

    # Clock-skew sleep near 09:30 ET with clock_open=False clamps <= 5s
    tc.clock_open = False
    assert daemon.get_sleep_seconds(datetime(2026, 12, 7, 9, 30, 5, tzinfo=NY_TZ).astimezone(UTC)) <= 5.0

    # Tight-spread -12% crash quote triggers fractional software stop instead of being rejected
    tc.clock_open = True
    tc.set_position("AAPL", qty=0.5, avg_entry_price=200.0, market_price=200.0)
    db.replace_live_positions(
        [{"symbol": "AAPL", "qty": 0.5, "avg_entry_price": 200.0, "market_price": 200.0, "unrealized_pnl": 0.0, "stop_price": 190.0}]
    )
    qc.set_quote("AAPL", 176.0, spread_bps=10.0, timestamp=now_open)  # -12% drop, 10 bps spread
    sw_marks = daemon._fetch_software_stop_marks(["AAPL"], broker, broker.get_broker_positions(), now_open)
    assert sw_marks["AAPL"] == pytest.approx(176.0)

    # 3) Dashboard DNS-rebinding Host block (403), optional bearer token (401/200), blackout redaction
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("AGY_DASHBOARD_TOKEN", "secret-ops-token")
    assert is_allowed_host_header("testserver") is False
    app = create_dashboard_app(data_dir, cfg_dir, lan_only=True)
    client = TestClient(app, client=("127.0.0.1", 50000))
    assert client.get("/api/overview", headers={"Host": "evil.attacker.com"}).status_code == 403
    real_host_client = TestClient(app, client=("127.0.0.1", 50000), base_url="http://127.0.0.1")
    assert real_host_client.get("/api/overview", headers={"Host": "testserver"}).status_code == 403
    assert client.get("/api/overview").status_code == 401
    ov_resp = client.get("/api/overview", headers={"Authorization": "Bearer secret-ops-token"})
    assert ov_resp.status_code == 200
    ov = ov_resp.json()
    assert ov["blackout"]["active"] is True
    assert ov["blackout"]["raw_blackout_period"] == "<redacted>"
    assert ov["blackout"]["raw_symbols"] == []

    # /api/health must also redact blackout payloads (including legacy unredacted DB event rows)
    db.record_daemon_event(
        "trader",
        "rebalance",
        details={
            "blackout": {
                "active": True,
                "raw_blackout_period": "LEN-B,SECRET_LEGACY",
                "raw_symbols": ["LEN-B", "SECRET_LEGACY"],
                "frozen_symbols": ["LEN", "LEN.B"],
            }
        },
        timestamp=now_open + timedelta(minutes=2),
    )
    hl_resp = client.get("/api/health", headers={"Authorization": "Bearer secret-ops-token"})
    assert hl_resp.status_code == 200
    assert "SECRET_LEGACY" not in hl_resp.text
    hl = hl_resp.json()
    assert hl["last_rebalance"]["details"]["blackout"]["raw_blackout_period"] == "<redacted>"
    assert hl["last_rebalance"]["details"]["blackout"]["raw_symbols"] == []
    assert hl["daemons"]["trader"]["details"]["blackout"]["raw_blackout_period"] == "<redacted>"
    assert hl["daemons"]["trader"]["details"]["blackout"]["raw_symbols"] == []


def test_stop_tighten_replace_order_by_id_single_submit_and_db_sync(tmp_path: Path) -> None:
    """Whole-share stop tighten uses atomic replace_order_by_id without duplicate submits or DB clearing."""
    data_dir = tmp_path / "data"
    cfg_dir = tmp_path / "config"
    env_p = tmp_path / ".env"
    env_p.write_text('BLACKOUT_PERIOD=""\n', encoding="utf-8")
    _write_minimal_config(
        cfg_dir,
        [{"symbol": "NVDA", "asset_type": "equity", "sector": "Technology", "shortable_default": True}],
    )
    db = StateDB(data_dir / "state.db")
    now = datetime(2026, 12, 7, 15, 0, tzinfo=NY_TZ).astimezone(UTC)
    tc = SimulatedTradingClient(cash=50_000.0, last_equity=60_000.0, now_fn=lambda: now, clock_open=True)
    tc.set_position("NVDA", qty=25.0, avg_entry_price=100.0, market_price=110.0)
    qc = SimulatedMarketAndQuoteClient(now_fn=lambda: now)
    qc.set_quote("NVDA", 110.0)
    settings = EnvSettings(alpaca_api_key="k", alpaca_secret_key="s", alpaca_paper=True)
    broker = AlpacaBroker(
        settings, db, trading_client=tc, quote_client=qc, env_file=env_p, config_dir=cfg_dir, now_fn=lambda: now
    )

    sync1 = broker.sync_protective_stops({"NVDA": 90.0}, session_date="2026-12-07", run_id="r1")
    initial_stop_id = sync1.submitted_stops["NVDA"]
    assert len(tc.submitted_requests) == 1

    # Tighten whole-share stop from 90.0 -> 95.0: must replace atomically once, zero new submits!
    sync2 = broker.sync_protective_stops({"NVDA": 95.0}, session_date="2026-12-07", run_id="r2")
    assert sync2.errors == []
    assert len(tc.replaced_calls) == 1
    assert tc.replaced_calls[0][0] == initial_stop_id
    assert len(tc.submitted_requests) == 1  # NO duplicate submit_order!
    assert tc.canceled_ids == []
    replaced_id = sync2.submitted_stops["NVDA"]
    assert replaced_id != initial_stop_id
    assert tc.orders_by_id[replaced_id].stop_price == pytest.approx(95.0)
    pos_rows = {p["symbol"]: p for p in db.get_live_positions()}
    assert pos_rows["NVDA"]["stop_order_id"] == replaced_id
    assert pos_rows["NVDA"]["stop_price"] == pytest.approx(95.0)


def test_zero_fill_limit_cancel_crash_recovery_submits_market_fallback(tmp_path: Path) -> None:
    """Crash after 0-fill limit cancel preserves 'canceled_awaiting_fallback' and recovers full qty."""
    class _SimulatedCrash(BaseException):
        pass

    data_dir = tmp_path / "data"
    cfg_dir = tmp_path / "config"
    env_p = tmp_path / ".env"
    env_p.write_text('BLACKOUT_PERIOD=""\n', encoding="utf-8")
    _write_minimal_config(
        cfg_dir,
        [{"symbol": "MSFT", "asset_type": "equity", "sector": "Technology", "shortable_default": True}],
    )
    db = StateDB(data_dir / "state.db")
    now = datetime(2026, 12, 7, 14, 0, tzinfo=NY_TZ).astimezone(UTC)
    tc = SimulatedTradingClient(cash=100_000.0, last_equity=100_000.0, now_fn=lambda: now, clock_open=True)
    qc = SimulatedMarketAndQuoteClient(now_fn=lambda: now)
    qc.set_quote("MSFT", 400.0)

    def _crash_before_mkt(req: Any, _sim: SimulatedTradingClient) -> dict[str, Any] | None:
        if getattr(req, "limit_price", None) is not None:
            return {"status": "accepted", "fill_qty": 0.0}
        # Simulate abrupt process crash right after Stage C persisted canceled_awaiting_fallback
        raise _SimulatedCrash("process died between limit cancel and market fallback submit")

    tc.submit_hook = _crash_before_mkt
    settings = EnvSettings(alpaca_api_key="k", alpaca_secret_key="s", alpaca_paper=True)
    broker1 = AlpacaBroker(
        settings, db, trading_client=tc, quote_client=qc,
        limit_timeout_seconds=0.0, poll_interval_seconds=0.0, sleep_fn=lambda _: None,
        now_fn=lambda: now, env_file=env_p, config_dir=cfg_dir,
    )
    verdict = RiskVerdict(
        approved=True,
        order=ProposedOrder(symbol="MSFT", side=OrderSide.buy, qty=50.0, reference_price=400.0),
        adjusted_qty=50.0,
    )
    with pytest.raises(_SimulatedCrash):
        broker1.execute_verdicts([verdict], session_date="2026-12-07", checkpoint="1300", run_id="run1")

    cid = build_client_order_id("2026-12-07", "1300", "MSFT", OrderSide.buy, leg="p2m0")
    intent_pre = db.get_execution_intent_by_limit_cid(cid)
    assert intent_pre is not None
    assert intent_pre["state"] == "canceled_awaiting_fallback"

    # Restart / recover without crash hook: must NOT clobber state='planned', must submit fallback mkt for 50
    tc.submit_hook = None
    broker2 = AlpacaBroker(
        settings, db, trading_client=tc, quote_client=qc,
        limit_timeout_seconds=0.0, poll_interval_seconds=0.0, sleep_fn=lambda _: None,
        now_fn=lambda: now, env_file=env_p, config_dir=cfg_dir,
    )
    rep2 = broker2.execute_verdicts([verdict], session_date="2026-12-07", checkpoint="1300", run_id="run2")
    assert rep2.errors == []
    assert rep2.records[0].fallback_to_market is True
    assert rep2.records[0].filled_qty == pytest.approx(50.0)
    assert tc.positions["MSFT"].qty == pytest.approx(50.0)
    intent_post = db.get_execution_intent_by_limit_cid(cid)
    assert intent_post is not None
    assert intent_post["state"] == "completed"
    assert intent_post["limit_filled_qty"] == pytest.approx(0.0)
    assert intent_post["fallback_filled_qty"] == pytest.approx(50.0)


def test_software_stop_filled_adoption_and_retry_on_transient_429(tmp_path: Path) -> None:
    """Software stop retries transient 429 and adopts terminal 'filled' CID without double-selling."""
    data_dir = tmp_path / "data"
    cfg_dir = tmp_path / "config"
    env_p = tmp_path / ".env"
    env_p.write_text('BLACKOUT_PERIOD=""\n', encoding="utf-8")
    _write_minimal_config(
        cfg_dir,
        [{"symbol": "AAPL", "asset_type": "equity", "sector": "Technology", "shortable_default": True}],
    )
    db = StateDB(data_dir / "state.db")
    now = datetime(2026, 12, 7, 15, 0, tzinfo=NY_TZ).astimezone(UTC)
    tc = SimulatedTradingClient(cash=10_000.0, last_equity=10_100.0, now_fn=lambda: now, clock_open=True)
    tc.set_position("AAPL", qty=0.5, avg_entry_price=200.0, market_price=185.0)
    db.replace_live_positions(
        [{"symbol": "AAPL", "qty": 0.5, "avg_entry_price": 200.0, "market_price": 185.0, "unrealized_pnl": -7.5, "stop_price": 190.0}]
    )
    qc = SimulatedMarketAndQuoteClient(now_fn=lambda: now)
    qc.set_quote("AAPL", 185.0)

    attempts = {"count": 0}

    def _transient_429_once(_req: Any, _sim: SimulatedTradingClient) -> dict[str, Any] | None:
        attempts["count"] += 1
        if attempts["count"] == 1:
            return {"error": "429 Too Many Requests"}
        return {"status": "filled", "fill_qty": 0.5, "fill_price": 185.0}

    tc.submit_hook = _transient_429_once
    settings = EnvSettings(alpaca_api_key="k", alpaca_secret_key="s", alpaca_paper=True)
    broker = AlpacaBroker(
        settings, db, trading_client=tc, quote_client=qc,
        limit_timeout_seconds=0.0, poll_interval_seconds=0.0, sleep_fn=lambda _: None,
        now_fn=lambda: now, env_file=env_p, config_dir=cfg_dir,
    )
    res1 = broker.evaluate_and_execute_software_stops(
        {"AAPL": 185.0}, session_date="2026-12-07", run_id="sw1", market_open=True
    )
    assert attempts["count"] == 2
    assert res1.errors == []
    assert len(res1.triggered) == 1
    assert res1.triggered[0].filled_qty == pytest.approx(0.5)
    assert len(tc.submitted_requests) == 2

    # Suppose broker position snapshot lags by one tick and still reports 0.5 shares:
    # Must adopt the terminal 'filled' sw order rather than rotating to s1 and short-selling!
    tc.set_position("AAPL", qty=0.5, avg_entry_price=200.0, market_price=184.0)
    res2 = broker.evaluate_and_execute_software_stops(
        {"AAPL": 184.0}, session_date="2026-12-07", run_id="sw2", market_open=True
    )
    assert attempts["count"] == 2
    assert res2.errors == []
    assert len(tc.submitted_requests) == 2  # zero additional sell orders submitted!
    assert tc.positions["AAPL"].qty == pytest.approx(0.5)


def test_readonly_pre_migration_db_rebalance_fallback_from_daemon_events(tmp_path: Path) -> None:
    """Missing rebalance_runs on a pre-migration read-only DB must still fall back to daemon_events."""
    db_path = tmp_path / "state.db"
    rw_db = StateDB(db_path)
    rw_db.record_daemon_event(
        "trader",
        "rebalance",
        details={
            "session_date": "2026-12-08",
            "checkpoint": "15:40",
            "status": "completed",
            "paused": False,
            "proposed_count": 8,
            "approved_count": 8,
            "executed_count": 8,
            "failed_orders_count": 0,
            "gated_count": 0,
            "transient_risk_reject_count": 0,
            "errors": [],
        },
        timestamp=datetime(2026, 12, 8, 20, 40, tzinfo=UTC),
    )
    with sqlite3.connect(db_path) as raw_conn:
        raw_conn.execute("DROP TABLE rebalance_runs")
        raw_conn.commit()

    ro_db = StateDB(db_path, read_only=True)
    assert ro_db.has_session_rebalance_completed("2026-12-08", "15:40") is True
    assert ro_db.has_month_rebalance_completed(2026, 12) is True
    assert ro_db.has_month_rebalance_completed(2026, 12, exclude_session_date="2026-12-08") is False


def test_tier_aware_unscored_news_and_archive_mode_readiness_backlog(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Baseline lexicon-v1 does not treat FinBERT scores as unscored or overwrite them; archive backlog is ok."""
    data_dir = tmp_path / "data"
    cfg_dir = tmp_path / "config"
    env_p = tmp_path / ".env"
    env_p.write_text('BLACKOUT_PERIOD=""\n', encoding="utf-8")
    _write_minimal_config(
        cfg_dir,
        [
            {"symbol": "AAPL", "asset_type": "equity", "sector": "Technology", "shortable_default": True},
            {"symbol": "MSFT", "asset_type": "equity", "sector": "Technology", "shortable_default": True},
            {"symbol": "SPY", "asset_type": "etf", "sector": "Broad Market", "shortable_default": True},
        ],
        strategy_overrides={"w_news_sentiment": 0.0},
    )
    db = StateDB(data_dir / "state.db")
    pub_ts = datetime(2026, 12, 10, 12, 0, tzinfo=UTC)
    db.upsert_news_articles(
        [
            NewsArticle(
                article_id="art-finbert",
                published_at=pub_ts,
                headline="AAPL beats quarterly revenue forecast",
                source="benzinga",
                symbols=["AAPL"],
                sentiment_score=0.91,
                sentiment_label="positive",
                confidence=0.95,
                scorer_model="ProsusAI/finbert",
            ),
            NewsArticle(
                article_id="art-lexicon",
                published_at=pub_ts + timedelta(minutes=1),
                headline="MSFT expands cloud region",
                source="finnhub",
                symbols=["MSFT"],
                sentiment_score=0.40,
                sentiment_label="positive",
                confidence=0.70,
                scorer_model="lexicon-v1",
            ),
            NewsArticle(
                article_id="art-unscored",
                published_at=pub_ts + timedelta(minutes=2),
                headline="SPY holds steady ahead of close",
                source="benzinga",
                symbols=["SPY"],
            ),
        ]
    )

    assert db.count_unscored_news(scorer_model="lexicon-v1") == 1
    assert [a.article_id for a in db.get_unscored_news(scorer_model="lexicon-v1")] == ["art-unscored"]
    assert db.count_unscored_news(scorer_model="ProsusAI/finbert") == 2

    # Downgrade guard: lexicon-v1 must NOT overwrite an existing ProsusAI/finbert score
    downgraded = db.update_news_scores(
        [("art-finbert", -0.5, "negative", 0.6, "lexicon-v1")]
    )
    assert downgraded == 0
    recent = {a.article_id: a for a in db.get_recent_news(limit=10)}
    assert recent["art-finbert"].scorer_model == "ProsusAI/finbert"
    assert recent["art-finbert"].sentiment_score == pytest.approx(0.91)

    # Archive mode (w_news_sentiment=0.0): optional unscored backlog stays severity='ok'
    monkeypatch.setenv("NLP_BACKEND", "lexicon")
    monkeypatch.setenv("AGY_ENV_FILE", str(env_p))
    rep_arch = build_readiness_report(data_dir, cfg_dir, now_utc=pub_ts + timedelta(hours=1))
    backlog_arch = next(c for c in rep_arch["checks"] if c["name"] == "sentiment_backlog")
    assert backlog_arch["severity"] == "ok"
    assert backlog_arch["unscored"] == 1

    # Active sentiment mode (w_news_sentiment=0.20): same unscored article flags 'degraded'
    _write_minimal_config(
        cfg_dir,
        [
            {"symbol": "AAPL", "asset_type": "equity", "sector": "Technology", "shortable_default": True},
            {"symbol": "MSFT", "asset_type": "equity", "sector": "Technology", "shortable_default": True},
            {"symbol": "SPY", "asset_type": "etf", "sector": "Broad Market", "shortable_default": True},
        ],
        strategy_overrides={"w_news_sentiment": 0.20},
    )
    rep_act = build_readiness_report(data_dir, cfg_dir, now_utc=pub_ts + timedelta(hours=1))
    backlog_act = next(c for c in rep_act["checks"] if c["name"] == "sentiment_backlog")
    assert backlog_act["severity"] == "degraded"
    assert backlog_act["unscored"] == 1
