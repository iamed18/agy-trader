from __future__ import annotations

import bisect
import math
from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import Any

from agy_ops.daemons.common import NY_TZ, is_us_market_open_fallback
from agy_trader.core.blackout import (
    BlackoutResolution,
    load_universe_for_blackout,
    resolve_live_blackout,
)
from agy_trader.core.calendar import (
    is_nyse_rth_timestamp,
    is_nyse_trading_day,
    nyse_rth_close_cutoff_et,
    nyse_rth_close_et,
    nyse_trading_days_apart,
)
from agy_trader.core.config import (
    AppConfig,
    EnvSettings,
    load_app_config,
    load_universe,
    resolve_repo_env_file,
)
from agy_trader.core.models import AssetType, ControlDials, MacroPoint, ensure_utc
from agy_trader.data.macro_and_calendar import FRED_SERIES_IDS
from agy_trader.execution.alpaca_broker import (
    _MIN_STOP_QTY,
    SOFTWARE_STOP_ORDER_ID,
    AlpacaBroker,
)
from agy_trader.storage.db import StateDB
from agy_trader.storage.parquet_store import ParquetBarStore
from agy_trader.strategy.features import compute_macro_regime_scale

DAEMON_NAMES: tuple[str, ...] = ("market-data", "news-nlp", "trader", "dashboard")


def _open_readonly_db(data_dir: Path) -> StateDB | None:
    db_path = Path(data_dir) / "state.db"
    if not db_path.exists():
        return None
    return StateDB(db_path, read_only=True)


def _safe_load_config(config_dir: Path) -> AppConfig:
    try:
        return load_app_config(config_dir)
    except (FileNotFoundError, OSError, ValueError):
        return AppConfig()


def _safe_load_universe(config_dir: Path) -> list[Any]:
    try:
        return load_universe(config_dir)
    except (FileNotFoundError, OSError, ValueError):
        return []


def _month_trading_days(year: int, month: int) -> list[date]:
    days: list[date] = []
    cur = date(year, month, 1)
    while cur.month == month:
        if is_nyse_trading_day(cur):
            days.append(cur)
        cur += timedelta(days=1)
    return days


def _evaluate_rebalance_schedule_health(
    db: StateDB,
    app_cfg: AppConfig,
    now_utc: datetime,
    dials: ControlDials,
) -> dict[str, Any]:
    """Evaluate rebalance cadence health, overdue schedules, and recent execution failures."""
    now_et = now_utc.astimezone(NY_TZ)
    today_et = now_et.date()
    cadence = str(app_cfg.strategy.rebalance_schedule)

    rebal_events = db.get_daemon_events(daemon_name="trader", event_type="rebalance", limit=100)
    latest_rebalance = rebal_events[0] if rebal_events else None

    def _ev_status(ev: Mapping[str, Any] | None) -> str:
        if ev is None:
            return ""
        det = ev.get("details") or {}
        raw = det.get("status") if isinstance(det, Mapping) else None
        if raw is None:
            raw = ev.get("status")
        return str(raw or "").strip().lower()

    def _is_clean_completed_rebalance(ev: Mapping[str, Any]) -> bool:
        det = ev.get("details") or {}
        if _ev_status(ev) not in {"completed", "ok", "success"}:
            return False
        if bool(det.get("paused", False)):
            return False
        if int(det.get("proposed_count", 0)) > 0 and int(det.get("approved_count", 0)) == 0:
            return False
        return not bool(det.get("errors"))

    def _is_failed_rebalance(ev: Mapping[str, Any]) -> bool:
        st = _ev_status(ev)
        det = ev.get("details") or {}
        if st in {"failed_execution", "error", "critical", "rejected_by_risk", "halted_blackout", "skipped_no_signals"}:
            return True
        return st == "completed" and (
            bool(det.get("errors"))
            or (int(det.get("proposed_count", 0)) > 0 and int(det.get("approved_count", 0)) == 0)
        )

    latest_completed = next(
        (ev for ev in rebal_events if _is_clean_completed_rebalance(ev)),
        None,
    )

    latest_completed_ts: datetime | None = None
    latest_completed_session: str | None = None
    if latest_completed is not None:
        latest_completed_ts = ensure_utc(datetime.fromisoformat(latest_completed["timestamp"]))
        det = latest_completed.get("details") or {}
        latest_completed_session = (
            str(det.get("session_date")) if det.get("session_date") else latest_completed_ts.astimezone(NY_TZ).date().isoformat()
        )

    failed_since_completed: list[dict[str, Any]] = []
    for ev in rebal_events:
        if ev is latest_completed:
            break
        if _is_failed_rebalance(ev):
            failed_since_completed.append(ev)

    first_snap = db.get_first_portfolio_snapshot()
    latest_snap = db.get_latest_portfolio_snapshot()
    first_activity_date: date | None = (
        ensure_utc(datetime.fromisoformat(first_snap["timestamp"])).astimezone(NY_TZ).date()
        if first_snap is not None
        else None
    )
    latest_activity_date: date | None = (
        ensure_utc(datetime.fromisoformat(latest_snap["timestamp"])).astimezone(NY_TZ).date()
        if latest_snap is not None
        else None
    )
    earliest_rebal_date: date | None = None
    for ev in rebal_events:
        det = ev.get("details") or {}
        ev_d: date | None = None
        if det.get("session_date"):
            try:
                ev_d = date.fromisoformat(str(det["session_date"]).strip())
            except ValueError:
                ev_d = None
        if ev_d is None and ev.get("timestamp"):
            ev_d = ensure_utc(datetime.fromisoformat(str(ev["timestamp"]))).astimezone(NY_TZ).date()
        if ev_d is not None and (earliest_rebal_date is None or ev_d < earliest_rebal_date):
            earliest_rebal_date = ev_d

    active_start_candidates = [d for d in (first_activity_date, earliest_rebal_date) if d is not None]
    earliest_active_date: date | None = min(active_start_candidates) if active_start_candidates else None
    has_rebalance_history = bool(rebal_events)

    def _system_active_by(target_day: date) -> bool:
        if earliest_active_date is None:
            return False
        if has_rebalance_history:
            return earliest_active_date <= target_day
        if latest_activity_date is None:
            return False
        return earliest_active_date <= target_day and (today_et - latest_activity_date).days <= 30

    completed_this_month = db.has_month_rebalance_completed(today_et.year, today_et.month)
    close_cutoff_today = min(nyse_rth_close_cutoff_et(today_et), time(16, 0))
    past_close_today = (not is_nyse_trading_day(today_et)) or (now_et.time() >= close_cutoff_today)
    is_overdue = False
    overdue_reason: str | None = None
    expected_session_date: str | None = None

    if cadence == "monthly_first":
        month_tds = _month_trading_days(today_et.year, today_et.month)
        first_td = month_tds[0] if month_tds else today_et
        expected_session_date = first_td.isoformat()
        past_window = (today_et > first_td) or (today_et == first_td and past_close_today)
        if (
            not completed_this_month
            and not dials.pause_new_entries
            and past_window
            and _system_active_by(first_td)
        ):
            is_overdue = True
            overdue_reason = (
                f"Monthly rebalance for {today_et:%Y-%m} due on {first_td.isoformat()} has not completed"
            )
    elif cadence == "monthly_last":
        month_tds = _month_trading_days(today_et.year, today_et.month)
        last_td = month_tds[-1] if month_tds else today_et
        past_cur = (today_et > last_td) or (today_et == last_td and past_close_today)
        if past_cur:
            expected_session_date = last_td.isoformat()
            if (
                not completed_this_month
                and not dials.pause_new_entries
                and _system_active_by(last_td)
            ):
                is_overdue = True
                overdue_reason = (
                    f"Month-end rebalance for {today_et:%Y-%m} due on {last_td.isoformat()} has not completed"
                )
        else:
            prev_y, prev_m = (today_et.year - 1, 12) if today_et.month == 1 else (today_et.year, today_et.month - 1)
            prev_tds = _month_trading_days(prev_y, prev_m)
            prev_last_td = prev_tds[-1] if prev_tds else date(prev_y, prev_m, 1)
            expected_session_date = prev_last_td.isoformat()
            if (
                not db.has_month_rebalance_completed(prev_y, prev_m)
                and not dials.pause_new_entries
                and _system_active_by(prev_last_td)
            ):
                is_overdue = True
                overdue_reason = (
                    f"Prior month-end rebalance for {prev_y:04d}-{prev_m:02d} due on {prev_last_td.isoformat()} has not completed"
                )
    elif cadence == "every_n_days":
        n_days = max(1, int(app_cfg.strategy.rebalance_every_n_days))
        last_comp_date: date | None = None
        if latest_completed_session is not None:
            try:
                last_comp_date = date.fromisoformat(latest_completed_session)
            except ValueError:
                last_comp_date = None
        if last_comp_date is not None:
            elapsed = nyse_trading_days_apart(last_comp_date, today_et)
            if (
                not dials.pause_new_entries
                and (elapsed > n_days or (elapsed == n_days and past_close_today))
            ):
                is_overdue = True
                overdue_reason = (
                    f"Rebalance due every {n_days} trading day(s); last completed {last_comp_date.isoformat()} ({elapsed} trading days ago)"
                )
        elif earliest_active_date is not None and not dials.pause_new_entries:
            elapsed_since_start = nyse_trading_days_apart(earliest_active_date, today_et)
            if _system_active_by(earliest_active_date) and (
                elapsed_since_start > n_days or (elapsed_since_start == n_days and past_close_today)
            ):
                is_overdue = True
                overdue_reason = (
                    f"Rebalance due every {n_days} trading day(s); no completed rebalance recorded since {earliest_active_date.isoformat()}"
                )

    latest_status = _ev_status(latest_rebalance) or None
    latest_details = (latest_rebalance.get("details") or {}) if latest_rebalance is not None else {}
    latest_session = str(latest_details.get("session_date")) if latest_details.get("session_date") else None
    latest_failed = _is_failed_rebalance(latest_rebalance) if latest_rebalance is not None else False
    latest_error: str | None = None
    if latest_rebalance is not None and latest_failed:
        errs = list(latest_details.get("errors") or [])
        latest_error = str(errs[0]) if errs else (str(latest_details.get("reason") or "") or f"status={latest_status}")

    return {
        "frequency": cadence,
        "completed_this_month": completed_this_month,
        "expected_session_date": expected_session_date,
        "is_overdue": is_overdue,
        "overdue_reason": overdue_reason,
        "latest_status": latest_status,
        "latest_failed": latest_failed,
        "latest_session_date": latest_session,
        "latest_timestamp": latest_rebalance["timestamp"] if latest_rebalance is not None else None,
        "latest_completed_at": latest_completed["timestamp"] if latest_completed is not None else None,
        "latest_completed_ts": latest_completed_ts,
        "latest_completed_session_date": latest_completed_session,
        "latest_error": latest_error,
        "failed_attempts_since_last_success": len(failed_since_completed),
    }


def _active_model(settings: EnvSettings, app_cfg: AppConfig | None = None) -> str:
    if app_cfg is not None and app_cfg.strategy.w_news_sentiment <= 0.0:
        return "lexicon-v1"
    return "ProsusAI/finbert" if settings.nlp_backend == "finbert" else "lexicon-v1"


def _resolve_ops_blackout(
    config_dir: Path,
    db: StateDB | None,
    now_utc: datetime,
    settings: EnvSettings | None = None,
) -> BlackoutResolution:
    resolved_settings = settings or EnvSettings()
    universe, universe_error = load_universe_for_blackout(config_dir)
    env_path, req_env = resolve_repo_env_file(config_dir=config_dir)
    obs: list[str] = []
    if db is not None:
        obs.extend(p["symbol"] for p in db.get_live_positions())
        obs.extend(
            str(o["symbol"])
            for o in db.get_recent_live_orders(limit=200)
            if str(o.get("status", "")).lower()
            in {"new", "accepted", "pending_new", "partially_filled", "held", "accepted_for_bidding"}
        )
    return resolve_live_blackout(
        env_file=env_path,
        require_env_file=req_env,
        fallback_raw=resolved_settings.blackout_period,
        db=db,
        universe=universe,
        universe_error=universe_error,
        observed_broker_symbols=obs,
        now_utc=now_utc,
    )


def _expected_heartbeat_max_age(daemon_name: str, *, market_open: bool) -> float:
    if daemon_name == "news-nlp":
        return 2400.0
    if daemon_name == "trader":
        return 180.0 if market_open else 2400.0
    if daemon_name == "market-data":
        return 1500.0 if market_open else 2400.0
    return 240.0 if market_open else 600.0


def build_readiness_report(
    data_dir: Path,
    config_dir: Path,
    *,
    now_utc: datetime | None = None,
    min_bars_required: int = 300,
) -> dict[str, Any]:
    """Build deterministic pre-market / operational readiness check report."""
    now = ensure_utc(now_utc) if now_utc is not None else datetime.now(UTC)
    now_et = now.astimezone(NY_TZ)
    market_open = is_us_market_open_fallback(now)

    resolved_data = Path(data_dir)
    resolved_config = Path(config_dir)
    app_cfg = _safe_load_config(resolved_config)
    universe = _safe_load_universe(resolved_config)
    settings = EnvSettings()
    expected_symbols = list(
        dict.fromkeys([u.symbol for u in universe] + [app_cfg.backtest.benchmark_symbol])
    )

    checks: list[dict[str, Any]] = []
    issues: list[dict[str, str]] = []

    def _add_check(name: str, severity: str, message: str, **extra: Any) -> None:
        checks.append({"name": name, "severity": severity, "message": message, **extra})
        if severity != "ok":
            issues.append({"check": name, "severity": severity, "message": message})

    db = _open_readonly_db(resolved_data)
    if db is None:
        _add_check("wal_integrity", "critical", f"Missing SQLite database at {resolved_data / 'state.db'}")
        return {
            "generated_at": now.isoformat(),
            "session_date_et": now_et.date().isoformat(),
            "market_open": market_open,
            "status": "CRITICAL",
            "checks": checks,
            "issues": issues,
            "summary": {"parquet_symbols": 0, "open_positions": 0, "unscored_news": 0},
        }

    # 1. WAL integrity
    wal_ok, wal_detail = db.check_wal_integrity()
    _add_check(
        "wal_integrity",
        "ok" if wal_ok else "critical",
        "SQLite WAL quick_check passed" if wal_ok else f"SQLite WAL error: {wal_detail}",
        detail=wal_detail,
    )

    # 2. Daemon heartbeats (market-open vs market-closed aware)
    heartbeats = db.get_daemon_heartbeats()
    news_archive_optional = app_cfg.strategy.w_news_sentiment <= 0.0
    for name in DAEMON_NAMES:
        hb = heartbeats.get(name)
        max_age = _expected_heartbeat_max_age(name, market_open=market_open)
        if hb is None:
            if name == "news-nlp" and news_archive_optional:
                _add_check(
                    "daemon:news-nlp",
                    "ok",
                    "news-nlp optional/inactive while w_news_sentiment <= 0.0",
                    max_age_seconds=max_age,
                )
            else:
                _add_check(
                    f"daemon:{name}",
                    "critical",
                    f"No heartbeat found for {name}",
                    max_age_seconds=max_age,
                )
            continue
        hb_status = str(hb["status"]).lower()
        hb_dt = ensure_utc(datetime.fromisoformat(hb["last_heartbeat_at"]))
        age_sec = max(0.0, (now - hb_dt).total_seconds())
        if hb_status in {"critical", "error"}:
            _add_check(
                f"daemon:{name}",
                "critical",
                f"{name} reported status={hb_status}",
                age_seconds=round(age_sec, 1),
                daemon_status=hb_status,
            )
        elif name == "news-nlp" and news_archive_optional and hb_status != "degraded" and age_sec > max_age:
            _add_check(
                "daemon:news-nlp",
                "ok",
                f"news-nlp archive mode optional (last heartbeat {age_sec:.0f}s ago)",
                age_seconds=round(age_sec, 1),
                daemon_status=hb_status,
            )
        elif age_sec > max_age * 3.0:
            _add_check(
                f"daemon:{name}",
                "critical",
                f"{name} heartbeat critically stale ({age_sec:.0f}s > {max_age * 3.0:.0f}s)",
                age_seconds=round(age_sec, 1),
                daemon_status=hb_status,
            )
        elif age_sec > max_age or hb_status == "degraded":
            _add_check(
                f"daemon:{name}",
                "degraded",
                f"{name} heartbeat degraded/stale (status={hb_status}, age={age_sec:.0f}s)",
                age_seconds=round(age_sec, 1),
                daemon_status=hb_status,
            )
        else:
            _add_check(
                f"daemon:{name}",
                "ok",
                f"{name} healthy (status={hb_status}, age={age_sec:.0f}s)",
                age_seconds=round(age_sec, 1),
                daemon_status=hb_status,
            )

    # 3. Parquet bar coverage (>= 300 bars/symbol + recency)
    parquet_dir = resolved_data / "parquet"
    bars_dir = parquet_dir / "bars_1d"
    min_depth = 0
    missing_syms: list[str] = []
    shallow_syms: list[str] = []
    stale_syms: list[str] = []
    present_syms = 0
    if bars_dir.exists():
        bar_store = ParquetBarStore(parquet_dir)
        depths: list[int] = []
        for sym in expected_symbols:
            df = bar_store.load_bars(sym, timeframe="1d")
            if df.empty:
                missing_syms.append(sym)
                continue
            present_syms += 1
            depths.append(len(df))
            if len(df) < min_bars_required:
                shallow_syms.append(f"{sym}({len(df)})")
            latest_ts = ensure_utc(df["timestamp"].iloc[-1].to_pydatetime())
            if (now - latest_ts).days > 5:
                stale_syms.append(sym)
        min_depth = min(depths) if depths else 0
    else:
        missing_syms = list(expected_symbols)

    if present_syms == 0:
        _add_check("parquet_bars", "critical", "No Parquet 1d bar files present")
    elif missing_syms or shallow_syms or stale_syms:
        parts: list[str] = []
        if missing_syms:
            parts.append(f"missing={len(missing_syms)}")
        if shallow_syms:
            parts.append(f"below_{min_bars_required}={len(shallow_syms)}")
        if stale_syms:
            parts.append(f"stale={len(stale_syms)}")
        _add_check(
            "parquet_bars",
            "degraded",
            f"Parquet bar gaps detected ({', '.join(parts)})",
            min_bars=min_depth,
            present_symbols=present_syms,
        )
    else:
        _add_check(
            "parquet_bars",
            "ok",
            f"All {present_syms} symbols have >= {min_bars_required} bars (min={min_depth})",
            min_bars=min_depth,
            present_symbols=present_syms,
        )

    # 4. FRED macro recency (DGS3MO, VIXCLS)
    latest_macro = db.get_latest_macro_points(["DGS3MO", "VIXCLS"])
    missing_macro = [sid for sid in ("DGS3MO", "VIXCLS") if sid not in latest_macro]
    stale_macro = [
        sid
        for sid, pt in latest_macro.items()
        if (now_et.date() - pt.as_of_date).days > 7
    ]
    if missing_macro or stale_macro:
        _add_check(
            "fred_macro",
            "degraded",
            f"FRED macro incomplete/stale (missing={missing_macro}, stale={stale_macro})",
        )
    else:
        _add_check("fred_macro", "ok", "FRED DGS3MO and VIXCLS up to date")

    # 5. Earnings & SEC filings presence
    counts = db.get_summary_counts()
    need_earnings = (
        app_cfg.risk.earnings_blackout_days is not None
        or app_cfg.strategy.w_pead > 0.0
    )
    if counts["earnings_events"] == 0 and need_earnings:
        _add_check(
            "earnings_sec",
            "degraded",
            f"No earnings calendar events stored (sec_filings={counts['sec_filings']})",
        )
    else:
        _add_check(
            "earnings_sec",
            "ok",
            f"earnings_events={counts['earnings_events']}, sec_filings={counts['sec_filings']}",
        )

    # 6. FinBERT / active scorer backlog
    active_model = _active_model(settings, app_cfg=app_cfg)
    unscored = db.count_unscored_news(scorer_model=active_model)
    if unscored > 0 and not news_archive_optional:
        _add_check(
            "sentiment_backlog",
            "degraded",
            f"{unscored} unscored news article(s) pending for {active_model}",
            unscored=unscored,
        )
    elif unscored > 0:
        _add_check(
            "sentiment_backlog",
            "ok",
            f"{unscored} archive news article(s) pending for {active_model} (optional while w_news_sentiment <= 0.0)",
            unscored=unscored,
        )
    else:
        _add_check("sentiment_backlog", "ok", f"0 unscored news backlog ({active_model})")

    # 7. Positions vs resting GTC / software stops
    positions = db.get_live_positions()
    trader_check = next((c for c in checks if c["name"] == "daemon:trader"), None)
    trader_ok = trader_check is not None and trader_check.get("severity") == "ok"
    unprotected = [
        p["symbol"]
        for p in positions
        if abs(float(p["qty"])) > _MIN_STOP_QTY
        and (
            not p.get("stop_order_id")
            or p.get("stop_price") is None
            or float(p["stop_price"]) <= 0.0
        )
    ]
    software_only = [
        p["symbol"]
        for p in positions
        if abs(float(p["qty"])) > _MIN_STOP_QTY
        and p.get("stop_order_id") == SOFTWARE_STOP_ORDER_ID
        and p.get("stop_price") is not None
        and float(p["stop_price"]) > 0.0
    ]
    if unprotected:
        _add_check(
            "protective_stops",
            "critical",
            f"Open positions missing resting protective stop: {', '.join(unprotected)}",
            unprotected_symbols=unprotected,
        )
    elif software_only and not trader_ok:
        _add_check(
            "protective_stops",
            "critical",
            (
                "Software-protected fractional positions active while trader daemon is not healthy: "
                f"{', '.join(software_only)}"
            ),
            software_stop_symbols=software_only,
        )
    elif software_only:
        _add_check(
            "protective_stops",
            "ok",
            f"All {len(positions)} open position(s) protected ({len(software_only)} software-monitored)",
            software_stop_symbols=software_only,
        )
    else:
        _add_check(
            "protective_stops",
            "ok",
            f"All {len(positions)} open position(s) protected by resting stops",
        )

    # 8. Control dials
    dials = db.get_control_dials()
    if dials.pause_new_entries:
        _add_check(
            "control_dials",
            "degraded",
            f"New entries paused (reason={dials.reason or 'unspecified'})",
        )
    elif dials.exposure_multiplier <= 0.0:
        _add_check(
            "control_dials",
            "degraded",
            "Exposure multiplier set to 0.0",
        )
    else:
        _add_check(
            "control_dials",
            "ok",
            f"Dials active (multiplier={dials.exposure_multiplier:.2f}, shorts={dials.allow_shorting})",
        )

    # 9. BLACKOUT_PERIOD insider/restricted-trading rail
    blackout = _resolve_ops_blackout(resolved_config, db, now, settings=settings)
    if blackout.halted:
        _add_check(
            "blackout_period",
            "critical",
            f"BLACKOUT_PERIOD fail-closed HALT: {blackout.halt_reason}",
        )
    elif blackout.has_warnings:
        _add_check(
            "blackout_period",
            "degraded",
            f"BLACKOUT_PERIOD active ({', '.join(sorted(blackout.frozen_symbols)) or 'none'}) with ETF warnings: {'; '.join(blackout.warnings)}",
        )
    elif blackout.frozen_symbols:
        etf_note = f" | ETFs: {'; '.join(blackout.etf_weights_summary)}" if blackout.etf_weights_summary else ""
        _add_check(
            "blackout_period",
            "ok",
            f"BLACKOUT_PERIOD active: frozen={', '.join(sorted(blackout.frozen_symbols))}{etf_note}",
        )
    else:
        _add_check("blackout_period", "ok", "No active BLACKOUT_PERIOD restrictions")

    # 10. Scheduled rebalance health & overdue verification
    rebal_health = _evaluate_rebalance_schedule_health(db, app_cfg, now, dials)
    latest_status = str(rebal_health["latest_status"] or "").lower()
    if rebal_health["is_overdue"]:
        extra = (
            f" (latest={rebal_health['latest_status']} on {rebal_health['latest_session_date']}; "
            f"failed_attempts={rebal_health['failed_attempts_since_last_success']})"
            if rebal_health["latest_status"] is not None
            else ""
        )
        _add_check(
            "rebalance_health",
            "critical",
            f"{rebal_health['overdue_reason']}{extra}",
            **{k: v for k, v in rebal_health.items() if k != "latest_completed_ts"},
        )
    elif rebal_health["latest_failed"]:
        _add_check(
            "rebalance_health",
            "critical",
            (
                f"Latest rebalance ({rebal_health['latest_session_date'] or 'unknown'}) failed: "
                f"{rebal_health['latest_error'] or latest_status}"
            ),
            **{k: v for k, v in rebal_health.items() if k != "latest_completed_ts"},
        )
    elif rebal_health["failed_attempts_since_last_success"] > 0:
        _add_check(
            "rebalance_health",
            "degraded",
            (
                f"{rebal_health['failed_attempts_since_last_success']} failed rebalance attempt(s) "
                f"since last completion ({rebal_health['latest_completed_session_date'] or 'never'})"
            ),
            **{k: v for k, v in rebal_health.items() if k != "latest_completed_ts"},
        )
    else:
        last_done = rebal_health["latest_completed_session_date"] or "none recorded"
        _add_check(
            "rebalance_health",
            "ok",
            f"Rebalance schedule healthy (frequency={rebal_health['frequency']}, last_completed={last_done})",
            **{k: v for k, v in rebal_health.items() if k != "latest_completed_ts"},
        )

    # 11. Failed live orders (48h lookback, filtered to failures after last completed rebalance)
    failed_orders_48h = db.get_failed_live_orders(since_utc=now - timedelta(hours=48), limit=50)
    latest_completed_ts = rebal_health["latest_completed_ts"]
    unresolved_failed_orders = [
        ord_row
        for ord_row in failed_orders_48h
        if latest_completed_ts is None
        or ensure_utc(datetime.fromisoformat(ord_row["updated_at"])) > latest_completed_ts
    ]
    if unresolved_failed_orders:
        syms_preview = ", ".join(
            f"{o['symbol']}({o['status']})" for o in unresolved_failed_orders[:6]
        )
        suffix = f" +{len(unresolved_failed_orders) - 6} more" if len(unresolved_failed_orders) > 6 else ""
        _add_check(
            "order_execution_errors",
            "critical",
            f"{len(unresolved_failed_orders)} failed/gated live order(s) in last 48h: {syms_preview}{suffix}",
            failed_count=len(unresolved_failed_orders),
        )
    else:
        _add_check(
            "order_execution_errors",
            "ok",
            "No unresolved failed live orders in last 48h",
            failed_count=0,
        )

    # 12. Daemon error/critical events in last 24h (clear recovered rebalance/execution_alert events older than latest clean rebalance)
    recent_events_24h = db.get_recent_daemon_events_since(now - timedelta(hours=24), limit=200)

    def _daemon_event_status(ev: Mapping[str, Any]) -> str:
        det = ev.get("details") or {}
        raw = det.get("status") if isinstance(det, Mapping) else None
        if raw is None:
            raw = ev.get("status")
        return str(raw or "").strip().lower()

    def _is_unresolved_daemon_error(ev: Mapping[str, Any]) -> bool:
        ev_type = str(ev.get("event_type", "")).lower()
        det = ev.get("details") or {}
        ev_st = _daemon_event_status(ev)
        ev_ts = ensure_utc(datetime.fromisoformat(ev["timestamp"]))
        if (
            latest_completed_ts is not None
            and ev_ts <= latest_completed_ts
            and ev_type in {"rebalance", "execution_alert"}
        ):
            return False
        if ev_type == "error":
            return not (
                isinstance(det, Mapping)
                and det.get("kind") == "corporate_action_mismatch"
                and det.get("rebackfilled") is True
            )
        if ev_type == "execution_alert":
            return True
        if ev_type == "software_stop":
            return bool(det.get("errors"))
        if ev_type == "rebalance":
            return (
                ev_st in {"failed_execution", "error", "critical", "rejected_by_risk", "halted_blackout"}
                or (ev_st == "completed" and bool(det.get("errors")))
            )
        return ev_st in {"error", "critical", "failed_execution"}

    error_events_24h = [ev for ev in recent_events_24h if _is_unresolved_daemon_error(ev)]
    if error_events_24h:
        latest_ev = error_events_24h[0]
        latest_ev_st = _daemon_event_status(latest_ev) or str(latest_ev.get("event_type", "error"))
        _add_check(
            "daemon_errors_24h",
            "critical",
            (
                f"{len(error_events_24h)} daemon error event(s) in last 24h "
                f"(latest={latest_ev['daemon_name']}:{latest_ev['event_type']}/{latest_ev_st})"
            ),
            error_event_count=len(error_events_24h),
        )
    else:
        _add_check(
            "daemon_errors_24h",
            "ok",
            "0 daemon error events in last 24h",
            error_event_count=0,
        )

    severities = {c["severity"] for c in checks}
    if "critical" in severities:
        status = "CRITICAL"
    elif "degraded" in severities:
        status = "DEGRADED"
    else:
        status = "READY"

    public_rebal_health = {k: v for k, v in rebal_health.items() if k != "latest_completed_ts"}

    return {
        "generated_at": now.isoformat(),
        "session_date_et": now_et.date().isoformat(),
        "market_open": market_open,
        "status": status,
        "checks": checks,
        "issues": issues,
        "blackout": blackout.to_status_dict(),
        "rebalance_health": public_rebal_health,
        "failed_orders_48h": unresolved_failed_orders,
        "summary": {
            "parquet_symbols": present_syms,
            "open_positions": len(positions),
            "unscored_news": unscored,
            "failed_orders_48h": len(unresolved_failed_orders),
            "daemon_errors_24h": len(error_events_24h),
            "monthly_rebalance_overdue": bool(rebal_health["is_overdue"]),
            **counts,
        },
    }


def build_morning_plan(
    data_dir: Path,
    config_dir: Path,
    *,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Build morning pre-market operational & risk plan report."""
    now = ensure_utc(now_utc) if now_utc is not None else datetime.now(UTC)
    now_et = now.astimezone(NY_TZ)
    today_et = now_et.date()

    resolved_data = Path(data_dir)
    resolved_config = Path(config_dir)
    app_cfg = _safe_load_config(resolved_config)
    db = _open_readonly_db(resolved_data)

    dials = db.get_control_dials() if db is not None else ControlDials()
    latest_snap = db.get_latest_portfolio_snapshot() if db is not None else None
    positions = db.get_live_positions() if db is not None else []
    blackout = _resolve_ops_blackout(resolved_config, db, now)

    spy_bars = None
    bars_dir = resolved_data / "parquet" / "bars_1d"
    if bars_dir.exists():
        bar_store = ParquetBarStore(resolved_data / "parquet")
        spy_bars = bar_store.load_bars(app_cfg.backtest.benchmark_symbol, timeframe="1d")

    macro_points: list[MacroPoint] = []
    if db is not None:
        for sid in FRED_SERIES_IDS:
            macro_points.extend(db.get_macro_series(sid))

    macro_scale = compute_macro_regime_scale(
        as_of=now,
        spy_bars=spy_bars,
        macro_points=macro_points,
        spy_sma200_defensive_scale=app_cfg.strategy.spy_sma200_defensive_scale,
        spy_ema50_dual_scale=app_cfg.strategy.spy_ema50_dual_scale,
        spy_vol_surge_scale=app_cfg.strategy.spy_vol_surge_scale,
        spy_vol_surge_thresh=app_cfg.strategy.spy_vol_surge_thresh,
        spy_ret10_crash_thresh=app_cfg.strategy.spy_ret10_crash_thresh,
        spy_ret10_crash_scale=app_cfg.strategy.spy_ret10_crash_scale,
        regime_mode=app_cfg.strategy.regime_mode,
    )

    earnings_blackouts: list[dict[str, str]] = []
    restatement_blackouts: list[dict[str, str]] = []
    overnight_news: list[dict[str, Any]] = []
    overnight_fwd: list[dict[str, Any]] = []
    overnight_sec: list[dict[str, Any]] = []

    if db is not None:
        earn_blackout_days = app_cfg.risk.earnings_blackout_days
        if earn_blackout_days is not None and earn_blackout_days >= 0:
            earnings_map = db.get_all_earnings_map()
            for sym, dates in sorted(earnings_map.items()):
                for edate in dates:
                    if nyse_trading_days_apart(today_et, edate) <= earn_blackout_days:
                        earnings_blackouts.append(
                            {"symbol": sym, "earnings_date": edate.isoformat()}
                        )
                        break

        sec_map = db.get_sec_filings_map()
        for sym, events in sorted(sec_map.items()):
            for ev in events:
                if ev.form_type == "8-K" and "4.02" in ev.items:
                    ev_et_date = ensure_utc(ev.accepted_at).astimezone(NY_TZ).date()
                    if (
                        nyse_trading_days_apart(today_et, ev_et_date)
                        <= app_cfg.risk.restatement_blackout_days
                    ):
                        restatement_blackouts.append(
                            {
                                "symbol": sym,
                                "accepted_at": ev.accepted_at.isoformat(),
                                "accession_number": ev.accession_number,
                            }
                        )
                        break

        since_24h = now - timedelta(hours=24)
        overnight_news = [
            {
                "published_at": a.published_at.isoformat(),
                "source": a.source,
                "symbols": a.symbols,
                "headline": a.headline,
                "sentiment_score": a.sentiment_score,
                "sentiment_label": a.sentiment_label,
            }
            for a in db.get_recent_news(limit=15, forward_only=False, start_utc=since_24h)
        ]
        overnight_fwd = [
            {
                "published_at": a.published_at.isoformat(),
                "source": a.source,
                "symbols": a.symbols,
                "headline": a.headline,
            }
            for a in db.get_recent_news(limit=15, forward_only=True, start_utc=since_24h)
        ]
        overnight_sec = [
            {
                "accepted_at": ev.accepted_at.isoformat(),
                "symbol": ev.symbol,
                "form_type": ev.form_type,
                "items": ev.items,
                "net_insider_buy_usd": ev.net_insider_buy_usd,
            }
            for ev in db.get_recent_sec_filings(limit=15, start_utc=since_24h)
        ]

    equity = float(latest_snap["equity"]) if latest_snap else app_cfg.backtest.initial_capital
    drawdown_pct = float(latest_snap["drawdown_pct"]) * 100.0 if latest_snap else 0.0
    if blackout.halted:
        blackout_summary_str = f"HALTED ({blackout.halt_reason})"
    elif blackout.frozen_symbols:
        etf_note = f" | {'; '.join(blackout.etf_weights_summary)}" if blackout.etf_weights_summary else ""
        blackout_summary_str = f"Frozen={', '.join(sorted(blackout.frozen_symbols))}{etf_note}"
    else:
        blackout_summary_str = "None"
    md_lines = [
        f"# agy-trader Morning Plan ({today_et.isoformat()})",
        "",
        f"- **Equity:** ${equity:,.2f} (Drawdown: {drawdown_pct:.2f}%)",
        f"- **Open Positions:** {len(positions)}",
        f"- **PIT Macro Regime Scale:** {macro_scale:.4f}",
        f"- **Control Dials:** paused={dials.pause_new_entries}, multiplier={dials.exposure_multiplier:.2f}, allow_shorting={dials.allow_shorting}",
        f"- **BLACKOUT_PERIOD Compliance:** {blackout_summary_str}",
        (
            "- **Earnings Blackouts Today:** Disabled"
            if app_cfg.risk.earnings_blackout_days is None
            else f"- **Earnings Blackouts Today:** {', '.join(e['symbol'] for e in earnings_blackouts) or 'None'}"
        ),
        f"- **Item 4.02 Restatement Blackouts:** {', '.join(r['symbol'] for r in restatement_blackouts) or 'None'}",
        f"- **Overnight Highlights (24h):** {len(overnight_news)} model news, {len(overnight_sec)} SEC filings, {len(overnight_fwd)} RSS/YF feeds",
    ]
    if positions:
        md_lines.append("")
        md_lines.append("## Current Positions & GTC Stops")
        for p in positions:
            qty_val = float(p["qty"])
            raw_stop_px = p.get("stop_price")
            stop_id = p.get("stop_order_id")
            if raw_stop_px is not None and float(raw_stop_px) > 0.0:
                stop_px_str = f"${float(raw_stop_px):,.2f}"
                _, sw_frac = AlpacaBroker._split_hybrid_stop_quantities(qty_val)
                if stop_id == SOFTWARE_STOP_ORDER_ID:
                    stop_str = f"{stop_px_str} (software)"
                elif not stop_id:
                    stop_str = f"MISSING GTC (target {stop_px_str})"
                elif sw_frac > 0.0:
                    stop_str = f"{stop_px_str} (GTC+sw)"
                else:
                    stop_str = stop_px_str
            else:
                stop_str = "MISSING"
            md_lines.append(
                f"- **{p['symbol']}**: qty={p['qty']}, mark=${float(p['market_price']):,.2f}, stop={stop_str}"
            )

    return {
        "generated_at": now.isoformat(),
        "session_date_et": today_et.isoformat(),
        "equity": equity,
        "drawdown_pct": round(drawdown_pct, 4),
        "positions": positions,
        "macro_regime_scale": macro_scale,
        "control_dials": dials.model_dump(mode="json"),
        "blackout": blackout.to_status_dict(),
        "earnings_blackout_days": app_cfg.risk.earnings_blackout_days,
        "earnings_blackouts": earnings_blackouts,
        "restatement_blackouts": restatement_blackouts,
        "overnight_model_news": overnight_news,
        "overnight_forward_feeds": overnight_fwd,
        "overnight_sec_filings": overnight_sec,
        "markdown_summary": "\n".join(md_lines),
    }


def _pct_change(cur_val: Any, base_val: Any) -> float | None:
    if cur_val is None or base_val is None:
        return None
    cur = float(cur_val)
    base = float(base_val)
    if not (math.isfinite(cur) and math.isfinite(base)) or base <= 0.0:
        return None
    return round(((cur / base) - 1.0) * 100.0, 4)


def _pick_latest_session_snap(
    rows: Sequence[tuple[Mapping[str, Any], datetime, date]],
) -> tuple[Mapping[str, Any], datetime, date]:
    rth_rows = [row for row in rows if is_nyse_rth_timestamp(row[1])]
    if rth_rows:
        return rth_rows[-1]
    trading_rows = [row for row in rows if is_nyse_trading_day(row[2])]
    return trading_rows[-1] if trading_rows else rows[-1]


def _select_session_snapshots(
    snaps: Sequence[Mapping[str, Any]],
    as_of_date_et: date,
    has_valid_value: Any,
) -> tuple[Mapping[str, Any] | None, Mapping[str, Any] | None]:
    """Select current and prior trading-session snapshots (RTH-preferred)."""
    parsed: list[tuple[Mapping[str, Any], datetime, date]] = []
    for snap in snaps:
        if not has_valid_value(snap):
            continue
        raw_ts = snap.get("timestamp")
        if raw_ts is None:
            continue
        try:
            ts_utc = (
                ensure_utc(raw_ts)
                if isinstance(raw_ts, datetime)
                else ensure_utc(datetime.fromisoformat(str(raw_ts)))
            )
        except (TypeError, ValueError):
            continue
        ts_et = ts_utc.astimezone(NY_TZ)
        parsed.append((snap, ts_et, ts_et.date()))

    if not parsed:
        return (None, None)

    eligible = [row for row in parsed if row[2] <= as_of_date_et] or parsed
    cur_snap, _, cur_date = _pick_latest_session_snap(eligible)

    prior = [row for row in eligible if row[2] < cur_date]
    if not prior:
        return (cur_snap, None)

    prev_snap, _, _ = _pick_latest_session_snap(prior)
    return (cur_snap, prev_snap)


def _has_positive_equity(snap: Mapping[str, Any]) -> bool:
    raw_eq = snap.get("equity")
    if raw_eq is None:
        return False
    try:
        eq_val = float(raw_eq)
    except (TypeError, ValueError):
        return False
    return math.isfinite(eq_val) and eq_val > 0.0


def _has_benchmark_mark(snap: Mapping[str, Any]) -> bool:
    return any(
        snap.get(k) is not None
        for k in ("spy_close", "ew50_index", "spmo_close", "qmom_close")
    )


def select_portfolio_session_snapshots(
    snaps: Sequence[Mapping[str, Any]],
    as_of_date_et: date,
) -> tuple[Mapping[str, Any] | None, Mapping[str, Any] | None]:
    """Select current and prior trading-session portfolio equity snapshots (RTH-preferred)."""
    return _select_session_snapshots(snaps, as_of_date_et, _has_positive_equity)


def select_benchmark_session_snapshots(
    snaps: Sequence[Mapping[str, Any]],
    as_of_date_et: date,
) -> tuple[Mapping[str, Any] | None, Mapping[str, Any] | None]:
    """Select current and prior trading-session benchmark mark snapshots.

    Prefers NYSE regular-trading-hour marks (09:30 ET through close + 10m grace)
    to avoid extended-hours/weekend/holiday wide stub quotes, while falling back
    cleanly for synthetic tests with arbitrary timestamps.
    """
    return _select_session_snapshots(snaps, as_of_date_et, _has_benchmark_mark)


def resolve_snapshot_benchmark_mark(
    snap: Mapping[str, Any] | None,
    field: str,
    symbol: str | None = None,
    bar_store: ParquetBarStore | None = None,
    *,
    bar_cache: dict[str, tuple[list[date], list[float]]] | None = None,
) -> float | None:
    """Resolve a benchmark mark from a portfolio snapshot, falling back to 1d Parquet bars."""
    if snap is None:
        return None
    raw = snap.get(field)
    if raw is not None:
        val = float(raw)
        if math.isfinite(val) and val > 0.0:
            return val
    if symbol is not None and bar_store is not None:
        raw_ts = snap.get("timestamp")
        if raw_ts is None:
            return None
        try:
            ts_utc = (
                ensure_utc(raw_ts)
                if isinstance(raw_ts, datetime)
                else ensure_utc(datetime.fromisoformat(str(raw_ts)))
            )
        except (TypeError, ValueError):
            return None
        d_et = ts_utc.astimezone(NY_TZ).date()
        if bar_cache is not None and symbol in bar_cache:
            dates, closes = bar_cache[symbol]
        else:
            df = bar_store.load_bars(symbol, timeframe="1d")
            if df.empty or "timestamp" not in df.columns or "close" not in df.columns:
                dates, closes = [], []
            else:
                ts_col = df["timestamp"]
                ts_et_series = (
                    ts_col.dt.tz_localize(UTC).dt.tz_convert(NY_TZ).dt.date
                    if ts_col.dt.tz is None
                    else ts_col.dt.tz_convert(NY_TZ).dt.date
                )
                dates = list(ts_et_series)
                closes = [float(c) for c in df["close"].tolist()]
            if bar_cache is not None:
                bar_cache[symbol] = (dates, closes)
        if dates:
            idx = bisect.bisect_right(dates, d_et) - 1
            if idx >= 0:
                bar_date = dates[idx]
                age_days = (d_et - bar_date).days
                snap_et_time = ts_utc.astimezone(NY_TZ).time()
                post_close_same_day = (
                    bar_date < d_et
                    and is_nyse_trading_day(d_et)
                    and snap_et_time >= nyse_rth_close_et(d_et)
                )
                if age_days <= 5 and not post_close_same_day:
                    val = closes[idx]
                    if math.isfinite(val) and val > 0.0:
                        return val
    return None


def build_daily_summary(
    data_dir: Path,
    config_dir: Path,
    *,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Build post-close daily performance, fills/slippage, and risk summary."""
    now = ensure_utc(now_utc) if now_utc is not None else datetime.now(UTC)
    now_et = now.astimezone(NY_TZ)
    today_et = now_et.date()
    today_str = today_et.isoformat()

    resolved_data = Path(data_dir)
    resolved_config = Path(config_dir)
    app_cfg = _safe_load_config(resolved_config)
    asset_types = {u.symbol: u.asset_type for u in _safe_load_universe(resolved_config)}
    db = _open_readonly_db(resolved_data)
    blackout = _resolve_ops_blackout(resolved_config, db, now)

    first_snap = db.get_first_portfolio_snapshot() if db is not None else None
    first_invested_snap = db.get_first_invested_portfolio_snapshot() if db is not None else None
    latest_snap = db.get_latest_portfolio_snapshot() if db is not None else None
    recent_snaps = db.get_portfolio_snapshots(limit=2000) if db is not None else []

    cur_port_snap, _ = select_portfolio_session_snapshots(recent_snaps, today_et)
    if cur_port_snap is None:
        cur_port_snap = latest_snap

    equity = float(cur_port_snap["equity"]) if cur_port_snap else app_cfg.backtest.initial_capital
    live_equity = float(latest_snap["equity"]) if latest_snap else equity
    daily_return_pct = float(cur_port_snap["daily_pnl_pct"]) * 100.0 if cur_port_snap else 0.0
    drawdown_pct = float(cur_port_snap["drawdown_pct"]) * 100.0 if cur_port_snap else 0.0
    halt_pct = -app_cfg.risk.max_drawdown_halt_pct * 100.0
    drawdown_headroom_pct = round(drawdown_pct - halt_pct, 4)

    cum_return_pct = (
        ((equity / float(first_snap["equity"])) - 1.0) * 100.0
        if first_snap and float(first_snap["equity"]) > 0.0
        else 0.0
    )

    cur_bench_snap, prev_bench_snap = select_benchmark_session_snapshots(recent_snaps, today_et)
    if cur_bench_snap is None:
        cur_bench_snap = latest_snap

    bars_1d_dir = resolved_data / "parquet" / "bars_1d"
    bar_store = ParquetBarStore(resolved_data / "parquet") if bars_1d_dir.exists() else None
    bar_cache: dict[str, tuple[list[date], list[float]]] = {}

    cur_spy = resolve_snapshot_benchmark_mark(
        cur_bench_snap, "spy_close", "SPY", bar_store, bar_cache=bar_cache
    )
    prev_spy = resolve_snapshot_benchmark_mark(
        prev_bench_snap, "spy_close", "SPY", bar_store, bar_cache=bar_cache
    )
    cur_ew = resolve_snapshot_benchmark_mark(cur_bench_snap, "ew50_index")
    prev_ew = resolve_snapshot_benchmark_mark(prev_bench_snap, "ew50_index")
    cur_spmo = resolve_snapshot_benchmark_mark(
        cur_bench_snap, "spmo_close", "SPMO", bar_store, bar_cache=bar_cache
    )
    prev_spmo = resolve_snapshot_benchmark_mark(
        prev_bench_snap, "spmo_close", "SPMO", bar_store, bar_cache=bar_cache
    )
    cur_qmom = resolve_snapshot_benchmark_mark(
        cur_bench_snap, "qmom_close", "QMOM", bar_store, bar_cache=bar_cache
    )
    prev_qmom = resolve_snapshot_benchmark_mark(
        prev_bench_snap, "qmom_close", "QMOM", bar_store, bar_cache=bar_cache
    )

    spy_daily_pct = _pct_change(cur_spy, prev_spy)
    ew_daily_pct = _pct_change(cur_ew, prev_ew)
    spmo_daily_pct = _pct_change(cur_spmo, prev_spmo)
    qmom_daily_pct = _pct_change(cur_qmom, prev_qmom)

    if first_invested_snap is not None and cur_bench_snap is not None:
        first_spy = resolve_snapshot_benchmark_mark(
            first_invested_snap, "spy_close", "SPY", bar_store, bar_cache=bar_cache
        )
        first_ew = resolve_snapshot_benchmark_mark(first_invested_snap, "ew50_index")
        first_spmo = resolve_snapshot_benchmark_mark(
            first_invested_snap, "spmo_close", "SPMO", bar_store, bar_cache=bar_cache
        )
        first_qmom = resolve_snapshot_benchmark_mark(
            first_invested_snap, "qmom_close", "QMOM", bar_store, bar_cache=bar_cache
        )
        spy_cum_pct = _pct_change(cur_spy, first_spy)
        ew_cum_pct = _pct_change(cur_ew, first_ew)
        spmo_cum_pct = _pct_change(cur_spmo, first_spmo)
        qmom_cum_pct = _pct_change(cur_qmom, first_qmom)
    else:
        spy_cum_pct = None
        ew_cum_pct = None
        spmo_cum_pct = None
        qmom_cum_pct = None

    # Today's fills vs failed orders & slippage vs backtest budget
    _FAILED_ORDER_STATUSES = {
        "error",
        "rejected",
        "blocked_blackout",
        "skipped_pass1_gate",
        "suspended",
        "replaced",
    }
    todays_fills: list[dict[str, Any]] = []
    todays_failed_orders: list[dict[str, Any]] = []
    slippages: list[float] = []
    budgets: list[float] = []
    if db is not None:
        day_orders: list[dict[str, Any]] = []
        fallback_parent_cids: set[str] = set()
        filled_market_keys: set[tuple[str, str, str]] = set()
        for ord_row in db.get_recent_live_orders(limit=200):
            sub_dt = ensure_utc(datetime.fromisoformat(ord_row["submitted_at"]))
            if sub_dt.astimezone(NY_TZ).date() != today_et:
                continue
            day_orders.append(ord_row)
            if str(ord_row.get("order_type") or "").lower() == "stop":
                continue
            cid = str(ord_row.get("client_order_id") or "")
            if ":p1k" in cid or ":p2k" in cid:
                fallback_parent_cids.add(cid.replace(":p1k", ":p1m").replace(":p2k", ":p2m"))
            if (
                str(ord_row.get("order_type") or "").lower() == "market"
                and float(ord_row.get("filled_qty") or 0.0) > 0.0
            ):
                filled_market_keys.add(
                    (str(ord_row.get("run_id") or ""), str(ord_row["symbol"]).upper(), str(ord_row.get("side") or "").lower())
                )

        for ord_row in day_orders:
            sym = str(ord_row["symbol"]).upper()
            atype = asset_types.get(sym, AssetType.equity)
            budget = (
                app_cfg.backtest.etf_slippage_bps
                if atype == AssetType.etf
                else app_cfg.backtest.equity_slippage_bps
            )
            ord_type = str(ord_row.get("order_type") or "").lower()
            ord_status = str(ord_row.get("status") or "").lower()
            filled_qty = float(ord_row.get("filled_qty") or 0.0)
            has_error_msg = bool(str(ord_row.get("error_message") or "").strip())
            cid = str(ord_row.get("client_order_id") or "")
            mkt_key = (str(ord_row.get("run_id") or ""), sym, str(ord_row.get("side") or "").lower())
            has_market_fallback = (
                ord_type != "stop"
                and (cid in fallback_parent_cids or mkt_key in filled_market_keys)
            )

            is_failed = (
                has_error_msg
                or ord_status in _FAILED_ORDER_STATUSES
                or (
                    ord_type != "stop"
                    and ord_status in {"canceled", "expired"}
                    and filled_qty <= 0.0
                    and not has_market_fallback
                )
            )
            if is_failed:
                todays_failed_orders.append({**ord_row, "backtest_budget_bps": budget})
                if filled_qty <= 0.0 or ord_type == "stop":
                    continue
            if ord_type == "stop" or filled_qty <= 0.0:
                continue
            slip = ord_row["realized_slippage_bps"]
            if slip is not None:
                slippages.append(float(slip))
                budgets.append(budget)
            todays_fills.append({**ord_row, "backtest_budget_bps": budget})

    mean_slip_bps = round(sum(slippages) / len(slippages), 2) if slippages else None
    mean_budget_bps = round(sum(budgets) / len(budgets), 2) if budgets else None

    positions = db.get_live_positions() if db is not None else []
    enriched_positions: list[dict[str, Any]] = []
    for p in positions:
        qty = float(p["qty"])
        mkt = float(p["market_price"])
        stp = float(p["stop_price"]) if p.get("stop_price") is not None else None
        dist_pct: float | None = None
        if mkt > 0.0 and stp is not None and stp > 0.0:
            dist_pct = (
                round(((mkt - stp) / mkt) * 100.0, 2)
                if qty >= 0.0
                else round(((stp - mkt) / mkt) * 100.0, 2)
            )
        enriched_positions.append({**p, "distance_to_stop_pct": dist_pct})

    since_24h = now - timedelta(hours=24)
    notable_news = (
        [
            {"source": a.source, "symbols": a.symbols, "headline": a.headline, "score": a.sentiment_score}
            for a in db.get_recent_news(limit=10, forward_only=False, start_utc=since_24h)
        ]
        if db is not None
        else []
    )
    notable_fwd = (
        [
            {"source": a.source, "symbols": a.symbols, "headline": a.headline}
            for a in db.get_recent_news(limit=10, forward_only=True, start_utc=since_24h)
        ]
        if db is not None
        else []
    )
    notable_sec = (
        [
            {"symbol": ev.symbol, "form_type": ev.form_type, "items": ev.items, "net_usd": ev.net_insider_buy_usd}
            for ev in db.get_recent_sec_filings(limit=10, start_utc=since_24h)
        ]
        if db is not None
        else []
    )

    slip_text = (
        f"{mean_slip_bps:.2f} bps (budget {mean_budget_bps:.2f} bps)"
        if mean_slip_bps is not None and mean_budget_bps is not None
        else "No fills today"
    )
    spy_daily_str = f"{spy_daily_pct:+.2f}%" if spy_daily_pct is not None else "N/A"
    ew_daily_str = f"{ew_daily_pct:+.2f}%" if ew_daily_pct is not None else "N/A"
    spmo_daily_str = f"{spmo_daily_pct:+.2f}%" if spmo_daily_pct is not None else "N/A"
    qmom_daily_str = f"{qmom_daily_pct:+.2f}%" if qmom_daily_pct is not None else "N/A"
    spy_cum_str = f"{spy_cum_pct:+.2f}%" if spy_cum_pct is not None else "N/A"
    ew_cum_str = f"{ew_cum_pct:+.2f}%" if ew_cum_pct is not None else "N/A"
    spmo_cum_str = f"{spmo_cum_pct:+.2f}%" if spmo_cum_pct is not None else "N/A"
    qmom_cum_str = f"{qmom_cum_pct:+.2f}%" if qmom_cum_pct is not None else "N/A"
    if blackout.halted:
        blackout_summary_str = f"HALTED ({blackout.halt_reason})"
    elif blackout.frozen_symbols:
        etf_note = f" | {'; '.join(blackout.etf_weights_summary)}" if blackout.etf_weights_summary else ""
        blackout_summary_str = f"Frozen={', '.join(sorted(blackout.frozen_symbols))}{etf_note}"
    else:
        blackout_summary_str = "None"

    readiness = build_readiness_report(
        resolved_data,
        resolved_config,
        now_utc=now,
    )
    rebal_health = readiness.get("rebalance_health") or {}
    critical_issues = [i for i in readiness.get("issues", ()) if i.get("severity") == "critical"]
    execution_health: dict[str, Any] = {
        "readiness_status": readiness["status"],
        "issue_count": len(readiness.get("issues", ())),
        "critical_issue_count": len(critical_issues),
        "issues": readiness.get("issues", ()),
        "todays_failed_count": len(todays_failed_orders),
        "failed_orders_48h_count": len(readiness.get("failed_orders_48h") or ()),
        "failed_orders_48h": readiness.get("failed_orders_48h") or [],
        "daemon_errors_24h": int((readiness.get("summary") or {}).get("daemon_errors_24h", 0)),
        "monthly_rebalance_overdue": bool(rebal_health.get("is_overdue")),
        "rebalance_overdue_reason": rebal_health.get("overdue_reason"),
        "latest_rebalance_status": rebal_health.get("latest_status"),
        "latest_rebalance_session_date": rebal_health.get("latest_session_date"),
        "latest_rebalance_error": rebal_health.get("latest_error"),
        "latest_completed_rebalance_session": rebal_health.get("latest_completed_session_date"),
    }

    rebal_status_text = (
        f"OVERDUE ({rebal_health['overdue_reason']})"
        if rebal_health.get("is_overdue")
        else (
            f"FAILED ({rebal_health.get('latest_error') or rebal_health.get('latest_status')})"
            if str(rebal_health.get("latest_status") or "").lower() in {"failed_execution", "error", "critical"}
            else f"OK (last completed: {rebal_health.get('latest_completed_session_date') or 'none recorded'})"
        )
    )
    md_lines = [
        f"# agy-trader Daily Close Summary ({today_str})",
        "",
        f"- **System Health:** {readiness['status']} ({len(readiness.get('issues', ()))} issue(s))",
        f"- **Rebalance Status:** {rebal_status_text}",
        f"- **Equity:** ${equity:,.2f}",
        f"- **Daily Return:** {daily_return_pct:+.2f}% (SPY: {spy_daily_str}, EW-50: {ew_daily_str}, SPMO: {spmo_daily_str}, QMOM: {qmom_daily_str})",
        f"- **Cumulative Return:** {cum_return_pct:+.2f}% (since first trade — SPY: {spy_cum_str}, EW-50: {ew_cum_str}, SPMO: {spmo_cum_str}, QMOM: {qmom_cum_str})",
        f"- **Drawdown:** {drawdown_pct:.2f}% (Headroom to {halt_pct:.1f}% halt: {drawdown_headroom_pct:.2f}%)",
        f"- **15:40 ET Fills:** {len(todays_fills)} filled, {len(todays_failed_orders)} failed | Mean Slippage: {slip_text}",
        f"- **Open Positions:** {len(enriched_positions)}",
        f"- **BLACKOUT_PERIOD Compliance:** {blackout_summary_str}",
    ]
    if todays_failed_orders:
        md_lines.append("")
        md_lines.append("## Failed / Unfilled Orders Today")
        for ord_row in todays_failed_orders:
            err_txt = ord_row.get("error_message") or "no error detail recorded"
            md_lines.append(
                f"- **{ord_row['symbol']}** {ord_row['side']} qty={float(ord_row['qty']):.4f} "
                f"[{ord_row['status']}]: {err_txt}"
            )
    elif readiness.get("issues"):
        md_lines.append("")
        md_lines.append("## Readiness Issues")
        for iss in readiness["issues"]:
            md_lines.append(f"- **[{iss['severity'].upper()}] {iss['check']}:** {iss['message']}")

    return {
        "generated_at": now.isoformat(),
        "session_date_et": today_str,
        "equity": equity,
        "live_equity": live_equity,
        "portfolio_anchor_timestamp": cur_port_snap["timestamp"] if cur_port_snap is not None else None,
        "daily_return_pct": round(daily_return_pct, 4),
        "spy_daily_return_pct": spy_daily_pct,
        "ew50_daily_return_pct": ew_daily_pct,
        "spmo_daily_return_pct": spmo_daily_pct,
        "qmom_daily_return_pct": qmom_daily_pct,
        "cumulative_return_pct": round(cum_return_pct, 4),
        "spy_cumulative_return_pct": spy_cum_pct,
        "ew50_cumulative_return_pct": ew_cum_pct,
        "spmo_cumulative_return_pct": spmo_cum_pct,
        "qmom_cumulative_return_pct": qmom_cum_pct,
        "benchmark_anchor_timestamp": first_invested_snap["timestamp"] if first_invested_snap is not None else None,
        "drawdown_pct": round(drawdown_pct, 4),
        "max_drawdown_halt_pct": halt_pct,
        "drawdown_headroom_pct": drawdown_headroom_pct,
        "blackout": blackout.to_status_dict(),
        "todays_fills": todays_fills,
        "todays_failed_orders": todays_failed_orders,
        "mean_realized_slippage_bps": mean_slip_bps,
        "mean_backtest_budget_bps": mean_budget_bps,
        "positions": enriched_positions,
        "notable_news": notable_news,
        "notable_forward_feeds": notable_fwd,
        "notable_sec_filings": notable_sec,
        "execution_health": execution_health,
        "markdown_summary": "\n".join(md_lines),
    }
