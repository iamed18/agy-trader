from __future__ import annotations

import functools
import hashlib
import math
import re
import time
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Self
from zoneinfo import ZoneInfo

import structlog
from alpaca.data.enums import DataFeed
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockLatestQuoteRequest
from alpaca.trading.client import TradingClient
from alpaca.trading.enums import OrderSide as AlpacaOrderSide
from alpaca.trading.enums import QueryOrderStatus, TimeInForce
from alpaca.trading.requests import (
    GetOrdersRequest,
    LimitOrderRequest,
    MarketOrderRequest,
    ReplaceOrderRequest,
    StopOrderRequest,
)
from pydantic import BaseModel, ConfigDict, Field

from agy_trader.core.blackout import (
    BlackoutResolution,
    EnvBlackoutTracker,
)
from agy_trader.core.calendar import is_nyse_regular_open_at
from agy_trader.core.config import EnvSettings, validate_trading_mode
from agy_trader.core.control_plane import ControlPlane
from agy_trader.core.models import OrderSide, RiskVerdict, UtcDatetime
from agy_trader.storage.db import StateDB

logger = structlog.get_logger(__name__)
_NY_TZ = ZoneInfo("America/New_York")

_TERMINAL_ORDER_STATUSES = frozenset(
    {
        "filled",
        "canceled",
        "expired",
        "rejected",
        "done_for_day",
        "replaced",
        "suspended",
    }
)
_CANCEL_FALLBACK_ELIGIBLE_STATUSES = frozenset({"canceled", "expired", "done_for_day"})
_MARKET_FALLBACK_SUBMITTABLE_STATUSES = frozenset({"canceled", "expired"})
_OPEN_ORDER_STATUSES = frozenset(
    {
        "new",
        "accepted",
        "partially_filled",
        "pending_new",
        "pending_cancel",
        "pending_replace",
        "held",
        "accepted_for_bidding",
        "stopped",
        "calculated",
    }
)
_STOP_PROTECTIVE_TOLERANCE = 0.0025  # 0.25% tolerance when checking existing stop protectiveness
_MAX_CLIENT_ORDER_ID_LEN = 48
_MIN_STOP_QTY = 1e-5
SOFTWARE_STOP_ORDER_ID = "software"


class _StrictExecutionModel(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False, validate_assignment=True)


@dataclass(frozen=True, slots=True)
class _StopReleaseResult:
    ok: bool
    adjusted_qty: float
    canceled_stop_ids: tuple[str, ...] = ()
    stop_filled_qty: float = 0.0
    stop_filled_avg_price: float | None = None
    filled_stop_broker_order_id: str | None = None
    blocked_blackout: bool = False
    opposite_stop_filled: bool = False
    error: str | None = None


class OrderExecutionRecord(_StrictExecutionModel):
    client_order_id: str
    broker_order_id: str | None = None
    symbol: str
    side: OrderSide
    order_type: str
    requested_qty: float
    filled_qty: float = 0.0
    filled_avg_price: float | None = None
    reference_price: float
    limit_price: float | None = None
    realized_slippage_bps: float | None = None
    status: str
    is_risk_reducing: bool
    adopted_existing: bool = False
    fallback_to_market: bool = False
    fallback_client_order_id: str | None = None
    error: str | None = None


class ExecutionReport(_StrictExecutionModel):
    run_id: str
    session_date: str
    checkpoint: str
    started_at: UtcDatetime
    completed_at: UtcDatetime
    records: list[OrderExecutionRecord] = Field(default_factory=list)
    pass1_count: int = 0
    pass2_count: int = 0
    skipped_unapproved: int = 0
    errors: list[str] = Field(default_factory=list)


class StopSyncResult(_StrictExecutionModel):
    session_date: str
    run_id: str
    kept_stops: dict[str, str] = Field(default_factory=dict)
    submitted_stops: dict[str, str] = Field(default_factory=dict)
    software_stops: dict[str, float] = Field(default_factory=dict)
    canceled_orphans: list[str] = Field(default_factory=list)
    canceled_stale: list[str] = Field(default_factory=list)
    untouched_blackout_positions: list[str] = Field(default_factory=list)
    untouched_blackout_orders: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)


class SoftwareStopExecution(_StrictExecutionModel):
    symbol: str
    qty: float
    trigger_price: float
    stop_price: float
    client_order_id: str
    broker_order_id: str | None = None
    status: str
    filled_qty: float = 0.0
    filled_avg_price: float | None = None
    error: str | None = None


class SoftwareStopResult(_StrictExecutionModel):
    session_date: str
    run_id: str
    checked_symbols: list[str] = Field(default_factory=list)
    triggered: list[SoftwareStopExecution] = Field(default_factory=list)
    untouched_blackout_positions: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)

    @property
    def has_open_orders(self) -> bool:
        return any(
            t.status not in _TERMINAL_ORDER_STATUSES
            and t.status not in {"error", "blocked_blackout"}
            for t in self.triggered
        )


class ReconciliationResult(_StrictExecutionModel):
    timestamp: UtcDatetime
    daemon_name: str
    broker_positions_count: int
    db_positions_count: int
    position_diffs: list[dict[str, Any]] = Field(default_factory=list)
    updated_orders: list[str] = Field(default_factory=list)
    failed_orders: list[str] = Field(default_factory=list)
    missing_stop_symbols: list[str] = Field(default_factory=list)
    split_adjusted_symbols: list[str] = Field(default_factory=list)
    untouched_blackout_positions: list[str] = Field(default_factory=list)
    untouched_blackout_orders: list[str] = Field(default_factory=list)
    stop_sync_result: StopSyncResult | None = None


def build_client_order_id(
    session_date: str,
    checkpoint: str,
    symbol: str,
    side: OrderSide,
    leg: str = "main",
) -> str:
    """Build a deterministic, ASCII-safe client_order_id within Alpaca's 48-char limit."""
    date_compact = re.sub(r"[^0-9]", "", session_date)[:8] or "00000000"
    ckpt_compact = re.sub(r"[^A-Za-z0-9]", "", checkpoint)[:6] or "0000"
    sym_clean = re.sub(r"[^A-Za-z0-9._-]", "", symbol.strip().upper())[:10] or "UNK"
    side_code = "B" if side == OrderSide.buy else "S"
    leg_clean = re.sub(r"[^A-Za-z0-9_-]", "", leg.strip()) or "main"

    cid = f"agy:{date_compact}:{ckpt_compact}:{sym_clean}:{side_code}:{leg_clean}"
    if len(cid) <= _MAX_CLIENT_ORDER_ID_LEN:
        return cid

    digest = hashlib.sha1(cid.encode("ascii")).hexdigest()[:6]
    prefix = f"agy:{date_compact}:{ckpt_compact}:{sym_clean}:{side_code}:"
    avail = _MAX_CLIENT_ORDER_ID_LEN - len(prefix) - 7
    if avail >= 1:
        return f"{prefix}{leg_clean[:avail]}-{digest}"
    return f"agy:{date_compact}:{sym_clean[:6]}:{side_code}:{digest}"[:_MAX_CLIENT_ORDER_ID_LEN]


def _enum_str(val: Any) -> str:
    if val is None:
        return ""
    return str(getattr(val, "value", val)).strip().lower()


def _opt_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def _req_float(val: Any, default: float = 0.0) -> float:
    parsed = _opt_float(val)
    return parsed if parsed is not None else default


def _to_alpaca_side(side: OrderSide) -> AlpacaOrderSide:
    return AlpacaOrderSide.BUY if side == OrderSide.buy else AlpacaOrderSide.SELL


def compute_slippage_bps(
    side: OrderSide, reference_price: float, fill_price: float | None
) -> float | None:
    """Return signed slippage in bps (>0 unfavorable, <0 price improvement)."""
    if fill_price is None or fill_price <= 0.0 or reference_price <= 0.0:
        return None
    if side == OrderSide.buy:
        return ((fill_price - reference_price) / reference_price) * 10_000.0
    return ((reference_price - fill_price) / reference_price) * 10_000.0


def _weighted_fill_price(
    qty1: float,
    px1: float | None,
    qty2: float,
    px2: float | None,
) -> float | None:
    parts: list[tuple[float, float]] = []
    if qty1 > 0.0 and px1 is not None and px1 > 0.0:
        parts.append((qty1, px1))
    if qty2 > 0.0 and px2 is not None and px2 > 0.0:
        parts.append((qty2, px2))
    if not parts:
        return None
    total_qty = sum(q for q, _ in parts)
    if total_qty <= 0.0:
        return None
    return sum(q * p for q, p in parts) / total_qty


def _is_not_found_error(exc: Exception) -> bool:
    status_code = getattr(exc, "status_code", None)
    msg = str(exc).lower()
    return (
        status_code == 404
        or "40410000" in msg
        or re.search(r"(?:^|[\s:(=\"'])404(?:$|[\s:,)\"'])", msg) is not None
        or "order not found" in msg
    )


def _is_order_terminal_failure(status: str, filled_qty: float, requested_qty: float) -> bool:
    if status in {"rejected", "suspended", "replaced", "error", "blocked_blackout"}:
        return True
    return bool(status in _CANCEL_FALLBACK_ELIGIBLE_STATUSES and filled_qty < requested_qty - 1e-6)


def _open_order_remaining_qty(order: Any) -> float:
    return max(
        0.0,
        _req_float(getattr(order, "qty", 0.0)) - _req_float(getattr(order, "filled_qty", 0.0)),
    )


def _detect_corporate_action_split_ratio(
    db_pos: Mapping[str, Any] | None,
    broker_qty: float,
    broker_avg_entry: float,
    *,
    has_recent_fills: bool = False,
) -> float | None:
    """Detect overnight forward/reverse stock split via cost-basis conservation without fills."""
    if db_pos is None or has_recent_fills:
        return None
    raw_basis_qty = db_pos.get("stop_basis_qty")
    if raw_basis_qty is None:
        raw_basis_qty = db_pos.get("qty", 0.0)
    raw_basis_entry = db_pos.get("stop_basis_avg_entry")
    if raw_basis_entry is None:
        raw_basis_entry = db_pos.get("avg_entry_price", 0.0)
    basis_qty = float(raw_basis_qty or 0.0)
    basis_entry = float(raw_basis_entry or 0.0)
    if (
        not math.isfinite(basis_qty)
        or not math.isfinite(broker_qty)
        or not math.isfinite(basis_entry)
        or not math.isfinite(broker_avg_entry)
        or abs(basis_qty) <= 1e-9
        or abs(broker_qty) <= 1e-9
        or basis_entry <= 0.0
        or broker_avg_entry <= 0.0
    ):
        return None
    if (basis_qty > 0.0) != (broker_qty > 0.0):
        return None
    qty_ratio = abs(broker_qty) / abs(basis_qty)
    if qty_ratio <= 0.0 or abs(math.log(qty_ratio)) <= 0.15:
        return None
    entry_ratio = broker_avg_entry / basis_entry
    notional_conservation = qty_ratio * entry_ratio
    if 0.80 <= notional_conservation <= 1.25:
        return qty_ratio
    return None


def _has_symbol_recent_fills(db: StateDB, symbol: str, since_iso: str | None) -> bool:
    clean_sym = symbol.strip().upper()
    if not clean_sym:
        return False
    for ord_row in db.get_recent_live_orders(limit=50):
        if str(ord_row.get("symbol", "")).strip().upper() != clean_sym:
            continue
        if float(ord_row.get("filled_qty", 0.0) or 0.0) <= 1e-6:
            continue
        upd_iso = str(ord_row.get("updated_at", ""))
        if since_iso is None or upd_iso >= since_iso:
            return True
    return False


def _same_side_db_stop_price(
    db_pos: Mapping[str, Any] | None,
    signed_qty: float,
    *,
    broker_avg_entry: float | None = None,
    has_recent_fills: bool = False,
) -> float | None:
    if db_pos is None:
        return None
    raw_px = db_pos.get("stop_price")
    if raw_px is None:
        return None
    px = float(raw_px)
    if not math.isfinite(px) or px <= 0.0:
        return None
    db_qty = float(db_pos.get("qty", 0.0))
    if not ((db_qty > 1e-9 and signed_qty > 1e-9) or (db_qty < -1e-9 and signed_qty < -1e-9)):
        return None
    if broker_avg_entry is not None:
        split_ratio = _detect_corporate_action_split_ratio(
            db_pos,
            signed_qty,
            broker_avg_entry,
            has_recent_fills=has_recent_fills,
        )
        if split_ratio is not None:
            return max(0.01, round(px / split_ratio, 4))
    return px


class AlpacaBroker:
    """Idempotent, risk-aware live/paper Alpaca execution adapter.

    Hybrid Protective Stop Architecture:
        Alpaca only supports server-side ``StopOrderRequest`` (``TimeInForce.GTC``) on
        whole-share quantities. For hybrid fractional longs (``N + f`` shares with ``N >= 1``),
        ``sync_protective_stops`` attaches a server-side ``GTC`` stop on ``N`` whole shares
        and tracks the fractional remainder ``f`` in ``software_stops`` for 30-second daemon
        monitoring via ``evaluate_and_execute_software_stops``. For sub-1.0 fractional longs
        (``0 < f < 1``), no broker ``StopOrderRequest`` is submitted; instead, the position is
        persisted with ``stop_order_id="software"`` and monitored by the daemon watcher.
        Shorts remain whole-share ``GTC`` only.
    """

    def __init__(
        self,
        settings: EnvSettings,
        db: StateDB,
        *,
        trading_client: Any = None,
        quote_client: Any = None,
        limit_collar_bps: float = 15.0,
        limit_timeout_seconds: float = 60.0,
        poll_interval_seconds: float = 2.0,
        sleep_fn: Callable[[float], None] = time.sleep,
        now_fn: Callable[[], datetime] | None = None,
        env_file: Path | None = None,
        require_env_file: bool = False,
        config_dir: Path | None = None,
    ) -> None:
        validate_trading_mode(settings)
        self.settings = settings
        self.db = db
        self.limit_collar_bps = float(limit_collar_bps)
        self.limit_timeout_seconds = float(limit_timeout_seconds)
        self.poll_interval_seconds = float(poll_interval_seconds)
        self._sleep = sleep_fn
        self._now = now_fn or (lambda: datetime.now(UTC))
        self._blackout_tracker = EnvBlackoutTracker(
            env_file=env_file,
            require_env_file=require_env_file,
            fallback_raw=settings.blackout_period,
        )
        self._config_dir: Path = Path(config_dir) if config_dir is not None else Path(settings.agy_config_dir)
        self._data_feed = DataFeed.SIP if settings.alpaca_data_feed == "sip" else DataFeed.IEX
        self._owns_trading_client = trading_client is None
        self._owns_quote_client = False

        if trading_client is not None:
            self.trading_client = trading_client
        else:
            if not settings.alpaca_api_key.strip() or not settings.alpaca_secret_key.strip():
                raise ValueError(
                    "ALPACA_API_KEY and ALPACA_SECRET_KEY are required to initialize TradingClient"
                )
            self.trading_client = TradingClient(
                api_key=settings.alpaca_api_key,
                secret_key=settings.alpaca_secret_key,
                paper=settings.alpaca_paper,
            )

        if quote_client is not None:
            self.quote_client = quote_client
        elif (
            trading_client is None
            and settings.alpaca_api_key.strip()
            and settings.alpaca_secret_key.strip()
        ):
            self.quote_client = StockHistoricalDataClient(
                api_key=settings.alpaca_api_key,
                secret_key=settings.alpaca_secret_key,
            )
            self._owns_quote_client = True
        else:
            self.quote_client = None

    def close(self) -> None:
        """Close underlying HTTP sessions on owned Alpaca SDK clients."""
        for owned, client in (
            (self._owns_trading_client, self.trading_client),
            (self._owns_quote_client, self.quote_client),
        ):
            if not owned or client is None:
                continue
            session = getattr(client, "_session", None)
            if session is not None and hasattr(session, "close"):
                session.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    @staticmethod
    def _collect_observed_symbols(
        positions: Mapping[str, Any] | None = None,
        open_orders: Sequence[Any] | None = None,
        extra_symbols: Iterable[str] = (),
    ) -> set[str]:
        observed: set[str] = set()
        if positions:
            observed.update(str(s).strip().upper() for s in positions if str(s).strip())
        if open_orders:
            for order in open_orders:
                sym = getattr(order, "symbol", None)
                if sym:
                    clean = str(sym).strip().upper()
                    if clean:
                        observed.add(clean)
        for sym in extra_symbols:
            clean = str(sym).strip().upper()
            if clean:
                observed.add(clean)
        return observed

    def resolve_blackout_state(
        self,
        now_utc: datetime | None = None,
        observed_broker_symbols: Iterable[str] = (),
    ) -> BlackoutResolution:
        """Hot-reload BLACKOUT_PERIOD from .env on disk and resolve frozen symbols."""
        return self._blackout_tracker.resolve(
            db=self.db,
            config_dir=self._config_dir,
            now_utc=now_utc or self._now(),
            observed_broker_symbols=observed_broker_symbols,
        )

    def _resolve_blackout_with_live_observed(
        self,
        *,
        now_utc: datetime | None = None,
        extra_symbols: Iterable[str] = (),
    ) -> tuple[BlackoutResolution, set[str]]:
        """Resolve blackout and inspect live broker positions/open orders if blackout is active."""
        extra_set = {str(s).strip().upper() for s in extra_symbols if str(s).strip()}
        prelim = self.resolve_blackout_state(
            now_utc=now_utc,
            observed_broker_symbols=extra_set,
        )
        if prelim.halted or not prelim.raw_symbols:
            return prelim, extra_set
        positions = self.get_broker_positions()
        open_orders = self._fetch_open_orders()
        observed = self._collect_observed_symbols(positions, open_orders, extra_set)
        resolved = self.resolve_blackout_state(
            now_utc=now_utc,
            observed_broker_symbols=observed,
        )
        return resolved, observed

    def _is_transient_http_error(self, exc: Exception) -> bool:
        code = getattr(exc, "status_code", None)
        if code in {429, 502, 503, 504}:
            return True
        msg = str(exc).lower()
        return any(tok in msg for tok in ("429", "too many requests", "502 bad gateway", "503 service unavailable", "504 gateway"))

    def _call_with_retry(self, fn: Callable[[], Any], *, max_attempts: int = 3) -> Any:
        delay = 0.25
        for attempt in range(max_attempts):
            try:
                return fn()
            except Exception as exc:
                if attempt + 1 >= max_attempts or not self._is_transient_http_error(exc):
                    raise
                self._sleep(delay)
                delay *= 2.0
        raise RuntimeError("unreachable")

    def get_account_state(self) -> dict[str, float]:
        account = self._call_with_retry(self.trading_client.get_account)
        return {
            "equity": _req_float(getattr(account, "equity", 0.0)),
            "cash": _req_float(getattr(account, "cash", 0.0)),
            "buying_power": _req_float(getattr(account, "buying_power", 0.0)),
            "last_equity": _req_float(getattr(account, "last_equity", 0.0)),
        }

    def get_broker_positions(self) -> dict[str, dict[str, float]]:
        raw_positions = self._call_with_retry(self.trading_client.get_all_positions) or []
        result: dict[str, dict[str, float]] = {}
        for pos in raw_positions:
            sym = str(getattr(pos, "symbol", "")).strip().upper()
            if not sym:
                continue
            raw_qty = _req_float(getattr(pos, "qty", 0.0))
            side_str = _enum_str(getattr(pos, "side", ""))
            signed_qty = -raw_qty if (side_str == "short" and raw_qty > 0.0) else raw_qty
            if abs(signed_qty) <= 1e-9:
                continue
            qty_avail = _opt_float(getattr(pos, "qty_available", None))
            if qty_avail is not None and signed_qty < 0.0 and qty_avail <= 0.0:
                norm_qty_avail = abs(float(qty_avail))
            elif qty_avail is not None and qty_avail >= 0.0:
                norm_qty_avail = float(qty_avail)
            else:
                norm_qty_avail = abs(signed_qty)
            result[sym] = {
                "qty": signed_qty,
                "qty_available": norm_qty_avail,
                "avg_entry_price": _req_float(getattr(pos, "avg_entry_price", 0.0)),
                "market_price": _req_float(
                    getattr(pos, "current_price", getattr(pos, "market_price", 0.0))
                ),
                "unrealized_pnl": _req_float(
                    getattr(pos, "unrealized_pl", getattr(pos, "unrealized_pnl", 0.0))
                ),
            }
        return result

    def get_latest_quote_with_ts(
        self, symbol: str
    ) -> tuple[float | None, float | None, datetime | None]:
        if self.quote_client is None:
            return None, None, None
        clean_sym = symbol.strip().upper()
        try:
            req = StockLatestQuoteRequest(symbol_or_symbols=clean_sym, feed=self._data_feed)
            resp = self.quote_client.get_stock_latest_quote(req)
            quote = resp.get(clean_sym) if isinstance(resp, Mapping) else resp
            if quote is None:
                return None, None, None
            bid = _opt_float(getattr(quote, "bid_price", None))
            ask = _opt_float(getattr(quote, "ask_price", None))
            valid_bid = bid if (bid is not None and bid > 0.0) else None
            valid_ask = ask if (ask is not None and ask > 0.0) else None
            raw_ts = getattr(quote, "timestamp", None)
            q_ts: datetime | None = None
            if isinstance(raw_ts, datetime) and raw_ts.tzinfo is not None:
                q_ts = raw_ts.astimezone(UTC)
            elif isinstance(raw_ts, str) and raw_ts.strip():
                parsed_ts = datetime.fromisoformat(raw_ts.strip())
                if parsed_ts.tzinfo is not None:
                    q_ts = parsed_ts.astimezone(UTC)
            return valid_bid, valid_ask, q_ts
        except Exception as exc:  # noqa: BLE001 - best-effort quote fetch falls back to reference_price
            logger.warning("alpaca_quote_unavailable", symbol=clean_sym, error=str(exc))
            return None, None, None

    def get_latest_quote(self, symbol: str) -> tuple[float | None, float | None]:
        bid, ask, _ = self.get_latest_quote_with_ts(symbol)
        return bid, ask

    def _fetch_order_by_client_id(self, client_order_id: str) -> Any | None:
        try:
            return self._call_with_retry(
                lambda: self.trading_client.get_order_by_client_id(client_order_id)
            )
        except Exception as exc:
            if _is_not_found_error(exc):
                return None
            raise

    def _fetch_order_by_id(self, order_id: str) -> Any | None:
        try:
            return self._call_with_retry(
                lambda: self.trading_client.get_order_by_id(order_id)
            )
        except Exception as exc:
            if _is_not_found_error(exc):
                return None
            raise

    def _fetch_open_orders(self) -> list[Any]:
        req = GetOrdersRequest(status=QueryOrderStatus.OPEN, limit=500)
        return list(
            self._call_with_retry(lambda: self.trading_client.get_orders(filter=req)) or []
        )

    def _find_recent_filled_stop_order(self, symbol: str) -> Any | None:
        """Best-effort lookup of a recently filled stop order on ``symbol``."""
        try:
            req = GetOrdersRequest(
                status=QueryOrderStatus.CLOSED,
                symbols=[symbol],
                limit=20,
            )
            closed = list(self.trading_client.get_orders(filter=req) or [])
        except Exception:  # noqa: BLE001
            return None
        for ord_obj in closed:
            sym = str(getattr(ord_obj, "symbol", "")).strip().upper()
            otype = _enum_str(getattr(ord_obj, "order_type", None) or getattr(ord_obj, "type", None))
            status = _enum_str(getattr(ord_obj, "status", ""))
            if sym == symbol and otype in {"stop", "stop_limit"} and status == "filled":
                return ord_obj
        return None

    def _compute_limit_price_with_collar(
        self,
        symbol: str,
        side: OrderSide,
        reference_price: float,
        collar_bps: float,
        *,
        max_quote_age_minutes: float | None = None,
    ) -> float:
        bid, ask, quote_ts = self.get_latest_quote_with_ts(symbol)
        quote_usable = True
        if (
            max_quote_age_minutes is not None
            and quote_ts is not None
            and (self._now() - quote_ts).total_seconds() / 60.0 > max_quote_age_minutes
        ):
            quote_usable = False
        if quote_usable and bid is not None and ask is not None:
            mid = 0.5 * (bid + ask)
            if (
                bid <= 0.0
                or ask <= 0.0
                or ask < bid
                or mid <= 0.0
                or (ask - bid) / mid > 0.05
                or (reference_price > 0.0 and abs(mid - reference_price) / reference_price > 0.15)
            ):
                quote_usable = False

        cand = ask if side == OrderSide.buy else bid
        if quote_usable and cand is not None and (
            cand <= 0.0
            or (reference_price > 0.0 and abs(cand - reference_price) / reference_price > 0.15)
        ):
            quote_usable = False

        if not quote_usable:
            logger.warning(
                "alpaca_quote_sanity_fallback",
                symbol=symbol,
                side=side.value,
                bid=bid,
                ask=ask,
                reference_price=reference_price,
            )
            base = reference_price
        else:
            base = cand if cand is not None else reference_price

        collar = collar_bps / 10_000.0
        if side == OrderSide.buy:
            raw_px = base * (1.0 + collar)
        else:
            raw_px = base * (1.0 - collar)
        return max(0.01, round(raw_px, 2))

    def _compute_limit_price(self, symbol: str, side: OrderSide, reference_price: float) -> float:
        return self._compute_limit_price_with_collar(
            symbol, side, reference_price, self.limit_collar_bps
        )

    def _is_regular_market_open(self, now_utc: datetime) -> bool:
        if hasattr(self.trading_client, "get_clock"):
            try:
                clock = self.trading_client.get_clock()
                is_open = getattr(clock, "is_open", None)
                if isinstance(is_open, bool):
                    return is_open
            except Exception as exc:  # noqa: BLE001 - fall back to NYSE RTH calendar
                logger.debug("alpaca_broker_clock_fallback", error=str(exc))
        return is_nyse_regular_open_at(now_utc)

    def _check_rebalance_cutoff(
        self,
        now_utc: datetime,
        session_close_utc: datetime | None = None,
    ) -> tuple[bool, str | None]:
        """Return (allowed, block_reason) enforcing the close - 90s market cutoff."""
        if session_close_utc is not None:
            cutoff = session_close_utc - timedelta(seconds=90)
            if now_utc >= cutoff:
                return False, "rebalance_close_cutoff_reached"
        if hasattr(self.trading_client, "get_clock"):
            try:
                clock = self.trading_client.get_clock()
                is_open = getattr(clock, "is_open", None)
                if is_open is False:
                    return False, "regular_market_closed"
                raw_next_close = getattr(clock, "next_close", None)
                next_close_utc: datetime | None = None
                if isinstance(raw_next_close, datetime) and raw_next_close.tzinfo is not None:
                    next_close_utc = raw_next_close.astimezone(UTC)
                elif isinstance(raw_next_close, str) and raw_next_close.strip():
                    parsed_close = datetime.fromisoformat(raw_next_close.strip())
                    if parsed_close.tzinfo is not None:
                        next_close_utc = parsed_close.astimezone(UTC)
                if (
                    next_close_utc is not None
                    and next_close_utc.astimezone(_NY_TZ).date() == now_utc.astimezone(_NY_TZ).date()
                    and now_utc >= next_close_utc - timedelta(seconds=90)
                ):
                    return False, "rebalance_close_cutoff_reached"
            except Exception as exc:  # noqa: BLE001
                logger.debug("alpaca_cutoff_clock_fallback", error=str(exc))
        return True, None

    def _persist_broker_order(
        self,
        order: Any,
        *,
        client_order_id: str,
        run_id: str,
        symbol: str,
        side: OrderSide,
        order_type: str,
        qty: float,
        reference_price: float,
        is_risk_reducing: bool,
        limit_price: float | None = None,
        stop_price: float | None = None,
        error_message: str | None = None,
    ) -> tuple[str | None, str, float, float | None, float | None]:
        broker_id_raw = getattr(order, "id", None)
        broker_id = str(broker_id_raw) if broker_id_raw is not None else None
        status = _enum_str(getattr(order, "status", "new")) or "new"
        filled_qty = _req_float(getattr(order, "filled_qty", 0.0))
        filled_avg_price = _opt_float(getattr(order, "filled_avg_price", None))
        slippage_bps = compute_slippage_bps(side, reference_price, filled_avg_price)
        eff_limit = _opt_float(getattr(order, "limit_price", limit_price))
        eff_stop = _opt_float(getattr(order, "stop_price", stop_price))
        now = self._now()

        self.db.upsert_live_order(
            client_order_id=client_order_id,
            broker_order_id=broker_id,
            run_id=run_id,
            symbol=symbol,
            side=side.value,
            order_type=order_type,
            qty=qty,
            limit_price=eff_limit,
            stop_price=eff_stop,
            status=status,
            filled_qty=filled_qty,
            filled_avg_price=filled_avg_price,
            reference_price=reference_price,
            realized_slippage_bps=slippage_bps,
            is_risk_reducing=is_risk_reducing,
            error_message=error_message,
            submitted_at=now,
            updated_at=now,
        )
        return broker_id, status, filled_qty, filled_avg_price, slippage_bps

    @staticmethod
    def _log_order_failure(
        *,
        symbol: str,
        side: OrderSide,
        client_order_id: str,
        status: str,
        requested_qty: float,
        filled_qty: float,
        is_risk_reducing: bool,
        error: str,
        event: str = "alpaca_order_failed",
    ) -> None:
        logger.error(
            event,
            symbol=symbol,
            side=side.value,
            client_order_id=client_order_id,
            status=status,
            requested_qty=requested_qty,
            filled_qty=filled_qty,
            is_risk_reducing=is_risk_reducing,
            error=error,
        )

    def _poll_order(
        self,
        *,
        broker_order_id: str | None,
        client_order_id: str,
        timeout_seconds: float,
    ) -> Any | None:
        started = self._now()
        latest: Any | None = None
        while True:
            if broker_order_id is not None:
                latest = self._fetch_order_by_id(broker_order_id)
            if latest is None and client_order_id:
                latest = self._fetch_order_by_client_id(client_order_id)
            if latest is not None:
                status = _enum_str(getattr(latest, "status", ""))
                if status in _TERMINAL_ORDER_STATUSES:
                    return latest
            elapsed = (self._now() - started).total_seconds()
            if elapsed >= timeout_seconds:
                return latest
            self._sleep(self.poll_interval_seconds)

    def _adopt_existing_order(
        self,
        *,
        cid: str,
        mkt_cid: str,
        verdict: RiskVerdict,
        run_id: str,
        db_order: dict[str, Any] | None,
        broker_order: Any | None,
        session_close_utc: datetime | None = None,
    ) -> OrderExecutionRecord:
        symbol = verdict.order.symbol
        side = verdict.order.side
        ref_px = float(verdict.order.reference_price)
        is_rr = bool(verdict.order.is_risk_reducing)

        # Preserve actual submitted qty (e.g. reduced after partial mid-cancel stop fill)
        # so crash-recovery market fallbacks never oversell past the submitted order qty.
        broker_qty = _opt_float(getattr(broker_order, "qty", None)) if broker_order is not None else None
        db_qty = _opt_float(db_order.get("qty")) if db_order is not None else None
        if broker_qty is not None and broker_qty > 0.0:
            adopted_qty = broker_qty
        elif db_qty is not None and db_qty > 0.0:
            adopted_qty = db_qty
        else:
            adopted_qty = float(verdict.adjusted_qty)

        if broker_order is not None:
            order_type = (
                _enum_str(
                    getattr(broker_order, "order_type", None)
                    or getattr(broker_order, "type", "limit")
                )
                or "limit"
            )
            b_id, status, f_qty, f_px, slip = self._persist_broker_order(
                broker_order,
                client_order_id=cid,
                run_id=run_id,
                symbol=symbol,
                side=side,
                order_type=order_type,
                qty=adopted_qty,
                reference_price=ref_px,
                is_risk_reducing=is_rr,
            )
            limit_px = _opt_float(getattr(broker_order, "limit_price", None))
        else:
            assert db_order is not None
            b_id = db_order["broker_order_id"]
            status = str(db_order["status"])
            order_type = str(db_order["order_type"])
            f_qty = float(db_order["filled_qty"])
            f_px = db_order["filled_avg_price"]
            slip = db_order["realized_slippage_bps"]
            limit_px = db_order["limit_price"]

        # Also check if a fallback market leg was already submitted for this order
        mkt_broker = self._fetch_order_by_client_id(mkt_cid)
        mkt_db = self.db.get_live_order(mkt_cid)
        fallback_used = False
        fallback_cid: str | None = None
        err_msg: str | None = (
            str(db_order["error_message"]).strip()
            if db_order is not None and db_order.get("error_message")
            else None
        ) or None
        if mkt_broker is not None:
            fallback_used = True
            fallback_cid = mkt_cid
            mkt_broker_qty = _opt_float(getattr(mkt_broker, "qty", None))
            mkt_qty_persist = (
                mkt_broker_qty
                if (mkt_broker_qty is not None and mkt_broker_qty > 0.0)
                else max(0.0, adopted_qty - f_qty)
            )
            latest_mkt_obj = mkt_broker
            m_bid, m_status, m_qty, m_px, _ = self._persist_broker_order(
                mkt_broker,
                client_order_id=mkt_cid,
                run_id=run_id,
                symbol=symbol,
                side=side,
                order_type="market",
                qty=mkt_qty_persist,
                reference_price=ref_px,
                is_risk_reducing=is_rr,
            )
            if m_status not in _TERMINAL_ORDER_STATUSES:
                m_polled = self._poll_order(
                    broker_order_id=m_bid,
                    client_order_id=mkt_cid,
                    timeout_seconds=self.limit_timeout_seconds,
                )
                if m_polled is not None:
                    latest_mkt_obj = m_polled
                    _, m_status, m_qty, m_px, _ = self._persist_broker_order(
                        m_polled,
                        client_order_id=mkt_cid,
                        run_id=run_id,
                        symbol=symbol,
                        side=side,
                        order_type="market",
                        qty=mkt_qty_persist,
                        reference_price=ref_px,
                        is_risk_reducing=is_rr,
                    )
            f_px = _weighted_fill_price(f_qty, f_px, m_qty, m_px)
            f_qty = f_qty + m_qty
            slip = compute_slippage_bps(side, ref_px, f_px)
            status = m_status
            mkt_err_msg = (
                str(mkt_db["error_message"]).strip()
                if mkt_db is not None and mkt_db.get("error_message")
                else None
            ) or None
            if status == "filled" or f_qty >= adopted_qty - 1e-6:
                err_msg = None
            else:
                err_msg = mkt_err_msg or err_msg
                if _is_order_terminal_failure(status, f_qty, adopted_qty) and mkt_err_msg is None:
                    err_msg = err_msg or (
                        f"{symbol}: adopted order {mkt_cid} ended in {status} "
                        f"(filled={f_qty:.6g}/{adopted_qty:.6g})"
                    )
                    self._persist_broker_order(
                        latest_mkt_obj,
                        client_order_id=mkt_cid,
                        run_id=run_id,
                        symbol=symbol,
                        side=side,
                        order_type="market",
                        qty=mkt_qty_persist,
                        reference_price=ref_px,
                        is_risk_reducing=is_rr,
                        error_message=err_msg,
                    )
        elif mkt_db is not None:
            fallback_used = True
            fallback_cid = mkt_cid
            m_qty = float(mkt_db["filled_qty"])
            m_px = mkt_db["filled_avg_price"]
            f_px = _weighted_fill_price(f_qty, f_px, m_qty, m_px)
            f_qty = f_qty + m_qty
            slip = compute_slippage_bps(side, ref_px, f_px)
            status = str(mkt_db["status"])
            err_msg = (
                str(mkt_db["error_message"]).strip()
                if mkt_db.get("error_message")
                else err_msg
            ) or None
            if status == "filled" or f_qty >= adopted_qty - 1e-6:
                err_msg = None
            elif _is_order_terminal_failure(status, f_qty, adopted_qty) and err_msg is None:
                err_msg = (
                    f"{symbol}: adopted order {mkt_cid} ended in {status} "
                    f"(filled={f_qty:.6g}/{adopted_qty:.6g})"
                )
        elif broker_order is not None and status in _OPEN_ORDER_STATUSES:
            if order_type == "market":
                latest_main_obj = broker_order
                polled_mkt = self._poll_order(
                    broker_order_id=b_id,
                    client_order_id=cid,
                    timeout_seconds=self.limit_timeout_seconds,
                )
                if polled_mkt is not None:
                    latest_main_obj = polled_mkt
                    b_id, status, f_qty, f_px, slip = self._persist_broker_order(
                        polled_mkt,
                        client_order_id=cid,
                        run_id=run_id,
                        symbol=symbol,
                        side=side,
                        order_type=order_type,
                        qty=adopted_qty,
                        reference_price=ref_px,
                        is_risk_reducing=is_rr,
                        limit_price=limit_px,
                    )
                if status == "filled" or f_qty >= adopted_qty - 1e-6:
                    err_msg = None
                elif _is_order_terminal_failure(status, f_qty, adopted_qty):
                    err_msg = (
                        f"{symbol}: adopted order {cid} ended in {status} "
                        f"(filled={f_qty:.6g}/{adopted_qty:.6g})"
                    )
                    self._persist_broker_order(
                        latest_main_obj,
                        client_order_id=cid,
                        run_id=run_id,
                        symbol=symbol,
                        side=side,
                        order_type=order_type,
                        qty=adopted_qty,
                        reference_price=ref_px,
                        is_risk_reducing=is_rr,
                        limit_price=limit_px,
                        error_message=err_msg,
                    )
            else:
                adopted_verdict = (
                    verdict.model_copy(update={"adjusted_qty": adopted_qty})
                    if abs(adopted_qty - float(verdict.adjusted_qty)) > 1e-9
                    else verdict
                )
                return self._complete_limit_and_fallback(
                    cid=cid,
                    mkt_cid=mkt_cid,
                    verdict=adopted_verdict,
                    run_id=run_id,
                    b_id=b_id,
                    status=status,
                    f_qty=f_qty,
                    f_px=f_px,
                    slip=slip,
                    limit_px=limit_px,
                    adopted_existing=True,
                    session_close_utc=session_close_utc,
                )
        elif (
            broker_order is not None
            and status in _MARKET_FALLBACK_SUBMITTABLE_STATUSES
            and f_qty < adopted_qty - 1e-6
        ):
            intent = self.db.get_execution_intent_by_limit_cid(cid)
            if f_qty > 1e-6 or (
                intent is not None and intent["state"] == "canceled_awaiting_fallback"
            ):
                adopted_verdict = (
                    verdict.model_copy(update={"adjusted_qty": adopted_qty})
                    if abs(adopted_qty - float(verdict.adjusted_qty)) > 1e-9
                    else verdict
                )
                return self._complete_limit_and_fallback(
                    cid=cid,
                    mkt_cid=mkt_cid,
                    verdict=adopted_verdict,
                    run_id=run_id,
                    b_id=b_id,
                    status=status,
                    f_qty=f_qty,
                    f_px=f_px,
                    slip=slip,
                    limit_px=limit_px,
                    adopted_existing=True,
                    session_close_utc=session_close_utc,
                )
            if status == "filled" or f_qty >= adopted_qty - 1e-6:
                err_msg = None
            elif _is_order_terminal_failure(status, f_qty, adopted_qty) and err_msg is None:
                err_msg = (
                    f"{symbol}: adopted order {cid} ended in {status} "
                    f"(filled={f_qty:.6g}/{adopted_qty:.6g})"
                )
                self._persist_broker_order(
                    broker_order,
                    client_order_id=cid,
                    run_id=run_id,
                    symbol=symbol,
                    side=side,
                    order_type=order_type,
                    qty=adopted_qty,
                    reference_price=ref_px,
                    is_risk_reducing=is_rr,
                    limit_price=limit_px,
                    error_message=err_msg,
                )
        else:
            if status == "filled" or f_qty >= adopted_qty - 1e-6:
                err_msg = None
            elif _is_order_terminal_failure(status, f_qty, adopted_qty) and err_msg is None:
                err_msg = (
                    f"{symbol}: adopted order {cid} ended in {status} "
                    f"(filled={f_qty:.6g}/{adopted_qty:.6g})"
                )
                if broker_order is not None:
                    self._persist_broker_order(
                        broker_order,
                        client_order_id=cid,
                        run_id=run_id,
                        symbol=symbol,
                        side=side,
                        order_type=order_type,
                        qty=adopted_qty,
                        reference_price=ref_px,
                        is_risk_reducing=is_rr,
                        limit_price=limit_px,
                        error_message=err_msg,
                    )

        return OrderExecutionRecord(
            client_order_id=cid,
            broker_order_id=b_id,
            symbol=symbol,
            side=side,
            order_type=order_type,
            requested_qty=adopted_qty,
            filled_qty=f_qty,
            filled_avg_price=f_px,
            reference_price=ref_px,
            limit_price=limit_px,
            realized_slippage_bps=slip,
            status=status,
            is_risk_reducing=is_rr,
            adopted_existing=True,
            fallback_to_market=fallback_used,
            fallback_client_order_id=fallback_cid,
            error=err_msg,
        )

    def _complete_limit_and_fallback(
        self,
        *,
        cid: str,
        mkt_cid: str,
        verdict: RiskVerdict,
        run_id: str,
        b_id: str | None,
        status: str,
        f_qty: float,
        f_px: float | None,
        slip: float | None,
        limit_px: float | None,
        adopted_existing: bool,
        session_close_utc: datetime | None = None,
    ) -> OrderExecutionRecord:
        """Poll an open limit order, cancel on timeout, and submit terminal-gated market fallback."""
        symbol = verdict.order.symbol
        side = verdict.order.side
        req_qty = float(verdict.adjusted_qty)
        ref_px = float(verdict.order.reference_price)
        is_rr = bool(verdict.order.is_risk_reducing)

        if status not in _TERMINAL_ORDER_STATUSES:
            polled = self._poll_order(
                broker_order_id=b_id,
                client_order_id=cid,
                timeout_seconds=self.limit_timeout_seconds,
            )
            if polled is not None:
                b_id, status, f_qty, f_px, slip = self._persist_broker_order(
                    polled,
                    client_order_id=cid,
                    run_id=run_id,
                    symbol=symbol,
                    side=side,
                    order_type="limit",
                    qty=req_qty,
                    reference_price=ref_px,
                    is_risk_reducing=is_rr,
                    limit_price=limit_px,
                )

        if status == "filled" or f_qty >= req_qty - 1e-6:
            return OrderExecutionRecord(
                client_order_id=cid,
                broker_order_id=b_id,
                symbol=symbol,
                side=side,
                order_type="limit",
                requested_qty=req_qty,
                filled_qty=f_qty,
                filled_avg_price=f_px,
                reference_price=ref_px,
                limit_price=limit_px,
                realized_slippage_bps=slip,
                status=status,
                is_risk_reducing=is_rr,
                adopted_existing=adopted_existing,
            )

        # HIGH #4: Re-check blackout state after limit poll BEFORE canceling resting limit order
        blackout_mid = self.resolve_blackout_state(
            now_utc=self._now(),
            observed_broker_symbols=(symbol,),
        )
        if blackout_mid.halted or symbol in blackout_mid.frozen_symbols:
            mid_err = (
                f"{symbol}: BLACKOUT_PERIOD activated mid-poll "
                f"({blackout_mid.halt_reason or 'frozen'}); leaving resting order {cid} untouched"
            )
            logger.warning(
                "alpaca_blackout_mid_poll_abort",
                symbol=symbol,
                client_order_id=cid,
                halted=blackout_mid.halted,
            )
            return OrderExecutionRecord(
                client_order_id=cid,
                broker_order_id=b_id,
                symbol=symbol,
                side=side,
                order_type="limit",
                requested_qty=req_qty,
                filled_qty=f_qty,
                filled_avg_price=f_px,
                reference_price=ref_px,
                limit_price=limit_px,
                realized_slippage_bps=slip,
                status="blocked_blackout",
                is_risk_reducing=is_rr,
                adopted_existing=adopted_existing,
                error=mid_err,
            )

        # Unfilled or partially filled after limit timeout: cancel open limit before market fallback
        if status in _OPEN_ORDER_STATUSES and b_id is not None:
            try:
                self.trading_client.cancel_order_by_id(b_id)
            except Exception as exc:  # noqa: BLE001 - cancel may race with fill; poll checks final state
                logger.warning(
                    "alpaca_limit_cancel_error",
                    symbol=symbol,
                    broker_order_id=b_id,
                    error=str(exc),
                )
            cancel_ack_timeout = min(10.0, max(self.poll_interval_seconds * 3.0, 1.0))
            acked = self._poll_order(
                broker_order_id=b_id,
                client_order_id=cid,
                timeout_seconds=cancel_ack_timeout,
            )
            if acked is not None:
                b_id, status, f_qty, f_px, slip = self._persist_broker_order(
                    acked,
                    client_order_id=cid,
                    run_id=run_id,
                    symbol=symbol,
                    side=side,
                    order_type="limit",
                    qty=req_qty,
                    reference_price=ref_px,
                    is_risk_reducing=is_rr,
                    limit_price=limit_px,
                )

        remaining_qty = round(max(0.0, req_qty - f_qty), 6)
        if remaining_qty <= 1e-6 or status == "filled":
            return OrderExecutionRecord(
                client_order_id=cid,
                broker_order_id=b_id,
                symbol=symbol,
                side=side,
                order_type="limit",
                requested_qty=req_qty,
                filled_qty=f_qty,
                filled_avg_price=f_px,
                reference_price=ref_px,
                limit_price=limit_px,
                realized_slippage_bps=slip,
                status=status,
                is_risk_reducing=is_rr,
                adopted_existing=adopted_existing,
            )

        # CRITICAL #2: Only submit fallback market order when limit cancel reached a safe terminal
        # state (canceled/expired) and market close cutoff has NOT elapsed.
        # Never race pending_cancel, and never submit DAY market fallback on done_for_day!
        if status not in _MARKET_FALLBACK_SUBMITTABLE_STATUSES:
            err_msg = (
                f"{symbol}: limit order {cid} ended in {status} at market close; "
                "skipping market fallback to prevent overnight DAY queue"
                if status == "done_for_day"
                else (
                    f"{symbol}: order {cid} {status} by broker"
                    if status in {"rejected", "suspended", "replaced"}
                    else (
                        f"{symbol}: limit order {cid} remained non-terminal ({status}) after cancel "
                        "timeout; skipping market fallback to prevent double-fill"
                    )
                )
            )
            now = self._now()
            self.db.upsert_live_order(
                client_order_id=cid,
                broker_order_id=b_id,
                run_id=run_id,
                symbol=symbol,
                side=side.value,
                order_type="limit",
                qty=req_qty,
                limit_price=limit_px,
                status=status,
                filled_qty=f_qty,
                filled_avg_price=f_px,
                reference_price=ref_px,
                realized_slippage_bps=slip,
                is_risk_reducing=is_rr,
                error_message=err_msg,
                submitted_at=now,
                updated_at=now,
            )
            if status not in {"rejected", "suspended", "replaced"}:
                logger.warning(
                    "alpaca_cancel_ack_timeout_skipping_fallback",
                    symbol=symbol,
                    client_order_id=cid,
                    status=status,
                )
            return OrderExecutionRecord(
                client_order_id=cid,
                broker_order_id=b_id,
                symbol=symbol,
                side=side,
                order_type="limit",
                requested_qty=req_qty,
                filled_qty=f_qty,
                filled_avg_price=f_px,
                reference_price=ref_px,
                limit_price=limit_px,
                realized_slippage_bps=slip,
                status=status,
                is_risk_reducing=is_rr,
                adopted_existing=adopted_existing,
                error=err_msg,
            )

        # Idempotency check on fallback market order too
        existing_mkt_broker = self._fetch_order_by_client_id(mkt_cid)
        existing_mkt_db = self.db.get_live_order(mkt_cid)
        if existing_mkt_broker is not None:
            mkt_order = existing_mkt_broker
        elif existing_mkt_db is not None and existing_mkt_db["status"] not in {
            "rejected",
            "error",
            "blocked_blackout",
        }:
            m_qty = float(existing_mkt_db["filled_qty"])
            m_px = existing_mkt_db["filled_avg_price"]
            agg_px = _weighted_fill_price(f_qty, f_px, m_qty, m_px)
            agg_qty = f_qty + m_qty
            m_status = str(existing_mkt_db["status"])
            existing_m_err: str | None = (
                str(existing_mkt_db["error_message"]).strip()
                if existing_mkt_db.get("error_message")
                else None
            ) or None
            if m_status == "filled" or agg_qty >= req_qty - 1e-6:
                existing_m_err = None
            elif _is_order_terminal_failure(m_status, agg_qty, req_qty) and existing_m_err is None:
                existing_m_err = (
                    f"{symbol}: fallback market order {mkt_cid} {m_status} (filled={m_qty:.4f})"
                )
            return OrderExecutionRecord(
                client_order_id=cid,
                broker_order_id=b_id,
                symbol=symbol,
                side=side,
                order_type="market",
                requested_qty=req_qty,
                filled_qty=agg_qty,
                filled_avg_price=agg_px,
                reference_price=ref_px,
                limit_price=limit_px,
                realized_slippage_bps=compute_slippage_bps(side, ref_px, agg_px),
                status=m_status,
                is_risk_reducing=is_rr,
                adopted_existing=True,
                fallback_to_market=True,
                fallback_client_order_id=mkt_cid,
                error=existing_m_err,
            )
        else:
            # HIGH #4: Final blackout check immediately before submitting market fallback
            blackout_pre_mkt = self.resolve_blackout_state(
                now_utc=self._now(),
                observed_broker_symbols=(symbol,),
            )
            if blackout_pre_mkt.halted or symbol in blackout_pre_mkt.frozen_symbols:
                mkt_blk_err = (
                    f"{symbol}: BLACKOUT_PERIOD active before market fallback "
                    f"({blackout_pre_mkt.halt_reason or 'frozen'}); skipping market submit"
                )
                return OrderExecutionRecord(
                    client_order_id=cid,
                    broker_order_id=b_id,
                    symbol=symbol,
                    side=side,
                    order_type="limit",
                    requested_qty=req_qty,
                    filled_qty=f_qty,
                    filled_avg_price=f_px,
                    reference_price=ref_px,
                    limit_price=limit_px,
                    realized_slippage_bps=slip,
                    status="blocked_blackout",
                    is_risk_reducing=is_rr,
                    adopted_existing=adopted_existing,
                    error=mkt_blk_err,
                )
            allowed_cutoff, cutoff_reason = self._check_rebalance_cutoff(
                self._now(), session_close_utc=session_close_utc
            )
            if not allowed_cutoff:
                cut_err = (
                    f"{symbol}: {cutoff_reason} before market fallback; "
                    "skipping market submit to prevent overnight DAY queue"
                )
                now_cut = self._now()
                self.db.upsert_live_order(
                    client_order_id=cid,
                    broker_order_id=b_id,
                    run_id=run_id,
                    symbol=symbol,
                    side=side.value,
                    order_type="limit",
                    qty=req_qty,
                    limit_price=limit_px,
                    status=status,
                    filled_qty=f_qty,
                    filled_avg_price=f_px,
                    reference_price=ref_px,
                    realized_slippage_bps=slip,
                    is_risk_reducing=is_rr,
                    error_message=cut_err,
                    submitted_at=now_cut,
                    updated_at=now_cut,
                )
                return OrderExecutionRecord(
                    client_order_id=cid,
                    broker_order_id=b_id,
                    symbol=symbol,
                    side=side,
                    order_type="limit",
                    requested_qty=req_qty,
                    filled_qty=f_qty,
                    filled_avg_price=f_px,
                    reference_price=ref_px,
                    limit_price=limit_px,
                    realized_slippage_bps=slip,
                    status=status,
                    is_risk_reducing=is_rr,
                    adopted_existing=adopted_existing,
                    error=cut_err,
                )
            mkt_req = MarketOrderRequest(
                symbol=symbol,
                qty=remaining_qty,
                side=_to_alpaca_side(side),
                time_in_force=TimeInForce.DAY,
                client_order_id=mkt_cid,
            )
            mkt_order = self._call_with_retry(lambda: self.trading_client.submit_order(mkt_req))

        latest_mkt_order = mkt_order
        m_bid, m_status, m_qty, m_px, _ = self._persist_broker_order(
            mkt_order,
            client_order_id=mkt_cid,
            run_id=run_id,
            symbol=symbol,
            side=side,
            order_type="market",
            qty=remaining_qty,
            reference_price=ref_px,
            is_risk_reducing=is_rr,
        )
        if m_status not in _TERMINAL_ORDER_STATUSES:
            m_polled = self._poll_order(
                broker_order_id=m_bid,
                client_order_id=mkt_cid,
                timeout_seconds=self.limit_timeout_seconds,
            )
            if m_polled is not None:
                latest_mkt_order = m_polled
                m_bid, m_status, m_qty, m_px, _ = self._persist_broker_order(
                    m_polled,
                    client_order_id=mkt_cid,
                    run_id=run_id,
                    symbol=symbol,
                    side=side,
                    order_type="market",
                    qty=remaining_qty,
                    reference_price=ref_px,
                    is_risk_reducing=is_rr,
                )

        m_err: str | None = None
        if _is_order_terminal_failure(m_status, m_qty, remaining_qty):
            m_err = f"{symbol}: fallback market order {mkt_cid} {m_status} (filled={m_qty:.4f})"
            self._persist_broker_order(
                latest_mkt_order,
                client_order_id=mkt_cid,
                run_id=run_id,
                symbol=symbol,
                side=side,
                order_type="market",
                qty=remaining_qty,
                reference_price=ref_px,
                is_risk_reducing=is_rr,
                error_message=m_err,
            )

        agg_qty = f_qty + m_qty
        agg_px = _weighted_fill_price(f_qty, f_px, m_qty, m_px)
        return OrderExecutionRecord(
            client_order_id=cid,
            broker_order_id=m_bid or b_id,
            symbol=symbol,
            side=side,
            order_type="market",
            requested_qty=req_qty,
            filled_qty=agg_qty,
            filled_avg_price=agg_px,
            reference_price=ref_px,
            limit_price=limit_px,
            realized_slippage_bps=compute_slippage_bps(side, ref_px, agg_px),
            status=m_status,
            is_risk_reducing=is_rr,
            adopted_existing=adopted_existing,
            fallback_to_market=True,
            fallback_client_order_id=mkt_cid,
            error=m_err,
        )

    @staticmethod
    def _finalize_release_record(
        req_qty: float,
        side: OrderSide,
        ref_px: float,
        stop_filled_qty: float,
        stop_filled_avg_price: float | None,
        rec: OrderExecutionRecord,
    ) -> OrderExecutionRecord:
        if stop_filled_qty <= 0.0:
            return rec
        agg_filled = min(req_qty, stop_filled_qty + rec.filled_qty)
        agg_px = _weighted_fill_price(
            stop_filled_qty,
            stop_filled_avg_price,
            rec.filled_qty,
            rec.filled_avg_price,
        )
        return rec.model_copy(
            update={
                "requested_qty": req_qty,
                "filled_qty": agg_filled,
                "filled_avg_price": agg_px,
                "realized_slippage_bps": compute_slippage_bps(side, ref_px, agg_px),
            }
        )

    def _poll_order_entries_batch(
        self,
        entries: Sequence[dict[str, Any]],
        *,
        timeout_seconds: float,
        id_key: str,
        cid_key: str,
        order_key: str,
        on_update: Callable[[dict[str, Any], Any], None] | None = None,
        on_error: Callable[[dict[str, Any], Exception], None] | None = None,
    ) -> None:
        """Poll a batch of open broker orders concurrently against a single shared deadline."""
        active = [e for e in entries if e.get("_poll_active", True)]
        if not active:
            return
        started = self._now()
        while True:
            still_open: list[dict[str, Any]] = []
            for entry in active:
                try:
                    latest: Any | None = None
                    b_id = entry.get(id_key)
                    cid = str(entry.get(cid_key) or "")
                    if b_id is not None:
                        latest = self._fetch_order_by_id(str(b_id))
                    if latest is None and cid:
                        latest = self._fetch_order_by_client_id(cid)
                    if latest is not None:
                        entry[order_key] = latest
                        if on_update is not None:
                            on_update(entry, latest)
                        st = _enum_str(getattr(latest, "status", ""))
                        if st in _TERMINAL_ORDER_STATUSES:
                            entry["_poll_active"] = False
                            continue
                    still_open.append(entry)
                except Exception as exc:  # noqa: BLE001 - isolate per-order poll errors
                    entry["_poll_active"] = False
                    if on_error is not None:
                        on_error(entry, exc)
            active = still_open
            if not active:
                return
            elapsed = (self._now() - started).total_seconds()
            if elapsed >= timeout_seconds:
                return
            self._sleep(self.poll_interval_seconds)

    def execute_verdicts(
        self,
        verdicts: Sequence[RiskVerdict],
        *,
        session_date: str,
        checkpoint: str,
        run_id: str,
        session_close_utc: datetime | None = None,
    ) -> ExecutionReport:
        """Execute HardRiskEngine-approved verdicts: Pass 1 (risk-reducing) before Pass 2."""
        validate_trading_mode(self.settings)
        started_at = self._now()

        approved: list[RiskVerdict] = []
        skipped_unapproved = 0
        for v in verdicts:
            if v.approved and v.adjusted_qty > 0.0:
                approved.append(v)
            else:
                skipped_unapproved += 1

        verdict_symbols = {v.order.symbol for v in approved}
        blackout, observed_symbols = self._resolve_blackout_with_live_observed(
            now_utc=started_at,
            extra_symbols=verdict_symbols,
        )

        records: list[OrderExecutionRecord] = []
        errors: list[str] = []
        occ_counts: dict[tuple[int, str, OrderSide], int] = defaultdict(int)

        def _next_legs(pass_num: int, verdict: RiskVerdict) -> tuple[str, str]:
            key = (pass_num, verdict.order.symbol, verdict.order.side)
            occ = occ_counts[key]
            occ_counts[key] = occ + 1
            return f"p{pass_num}m{occ}", f"p{pass_num}k{occ}"

        def _make_blocked_blackout_record(
            verdict: RiskVerdict,
            cid: str,
            blk_err: str,
            *,
            append_error: bool = True,
        ) -> OrderExecutionRecord:
            if append_error:
                errors.append(blk_err)
            now_blk = self._now()
            self.db.upsert_live_order(
                client_order_id=cid,
                run_id=run_id,
                symbol=verdict.order.symbol,
                side=verdict.order.side.value,
                order_type="limit",
                qty=float(verdict.adjusted_qty),
                status="blocked_blackout",
                filled_qty=0.0,
                reference_price=float(verdict.order.reference_price),
                is_risk_reducing=bool(verdict.order.is_risk_reducing),
                error_message=blk_err,
                submitted_at=now_blk,
                updated_at=now_blk,
            )
            self._log_order_failure(
                symbol=verdict.order.symbol,
                side=verdict.order.side,
                client_order_id=cid,
                status="blocked_blackout",
                requested_qty=float(verdict.adjusted_qty),
                filled_qty=0.0,
                is_risk_reducing=bool(verdict.order.is_risk_reducing),
                error=blk_err,
                event="alpaca_order_blocked_blackout",
            )
            return OrderExecutionRecord(
                client_order_id=cid,
                symbol=verdict.order.symbol,
                side=verdict.order.side,
                order_type="limit",
                requested_qty=float(verdict.adjusted_qty),
                reference_price=float(verdict.order.reference_price),
                status="blocked_blackout",
                is_risk_reducing=bool(verdict.order.is_risk_reducing),
                error=blk_err,
            )

        def _record_blocked_blackout(
            verdict: RiskVerdict,
            cid: str,
            blk_err: str,
            *,
            append_error: bool = True,
        ) -> None:
            records.append(
                _make_blocked_blackout_record(verdict, cid, blk_err, append_error=append_error)
            )

        def _record_execution_failures(rec: OrderExecutionRecord) -> None:
            if rec.error is not None:
                errors.append(rec.error)
                self._log_order_failure(
                    symbol=rec.symbol,
                    side=rec.side,
                    client_order_id=rec.client_order_id,
                    status=rec.status,
                    requested_qty=rec.requested_qty,
                    filled_qty=rec.filled_qty,
                    is_risk_reducing=rec.is_risk_reducing,
                    error=rec.error,
                )
            elif _is_order_terminal_failure(rec.status, rec.filled_qty, rec.requested_qty):
                fail_err = (
                    f"{rec.symbol}: order {rec.client_order_id} {rec.status} "
                    f"(filled={rec.filled_qty:.6g}/{rec.requested_qty:.6g})"
                )
                errors.append(fail_err)
                self._log_order_failure(
                    symbol=rec.symbol,
                    side=rec.side,
                    client_order_id=rec.client_order_id,
                    status=rec.status,
                    requested_qty=rec.requested_qty,
                    filled_qty=rec.filled_qty,
                    is_risk_reducing=rec.is_risk_reducing,
                    error=fail_err,
                )

        if blackout.halted:
            halt_err = f"BLACKOUT_PERIOD halt active ({blackout.halt_reason}); all orders blocked"
            errors.append(halt_err)
            for v in approved:
                pass_num = 1 if v.order.is_risk_reducing else 2
                leg_main, _ = _next_legs(pass_num, v)
                cid = build_client_order_id(
                    session_date, checkpoint, v.order.symbol, v.order.side, leg=leg_main
                )
                _record_blocked_blackout(v, cid, halt_err, append_error=False)
            completed_at = self._now()
            return ExecutionReport(
                run_id=run_id,
                session_date=session_date,
                checkpoint=checkpoint,
                started_at=started_at,
                completed_at=completed_at,
                records=records,
                pass1_count=0,
                pass2_count=0,
                skipped_unapproved=skipped_unapproved,
                errors=errors,
            )

        failed_pass1_symbols: set[str] = set()
        any_pass1_complete_failure = False

        executable_approved: list[RiskVerdict] = []
        for v in approved:
            if v.order.symbol in blackout.frozen_symbols:
                pass_num = 1 if v.order.is_risk_reducing else 2
                if v.order.is_risk_reducing:
                    failed_pass1_symbols.add(v.order.symbol)
                    any_pass1_complete_failure = True
                leg_main, _ = _next_legs(pass_num, v)
                cid = build_client_order_id(
                    session_date, checkpoint, v.order.symbol, v.order.side, leg=leg_main
                )
                blk_err = f"{v.order.symbol}: blocked by BLACKOUT_PERIOD compliance rail"
                _record_blocked_blackout(v, cid, blk_err)
            else:
                executable_approved.append(v)

        pass1 = [v for v in executable_approved if v.order.is_risk_reducing]
        pass2 = [v for v in executable_approved if not v.order.is_risk_reducing]
        pre_batch_positions = self.get_broker_positions()

        def _handle_exception(
            verdict: RiskVerdict, cid: str, exc: Exception
        ) -> OrderExecutionRecord:
            err_msg = f"{verdict.order.symbol}: {exc}"
            errors.append(err_msg)
            logger.exception(
                "alpaca_order_execution_error",
                symbol=verdict.order.symbol,
                side=verdict.order.side.value,
                client_order_id=cid,
                requested_qty=verdict.adjusted_qty,
                is_risk_reducing=verdict.order.is_risk_reducing,
                error=str(exc),
            )
            existing_broker: Any | None = None
            try:
                existing_broker = self._fetch_order_by_client_id(cid)
            except Exception:  # noqa: BLE001 - best-effort lookup on error path
                existing_broker = None

            if existing_broker is not None:
                existing_broker_qty = _opt_float(getattr(existing_broker, "qty", None))
                persisted_qty = (
                    existing_broker_qty
                    if (existing_broker_qty is not None and existing_broker_qty > 0.0)
                    else verdict.adjusted_qty
                )
                b_id, status, f_qty, f_px, slip = self._persist_broker_order(
                    existing_broker,
                    client_order_id=cid,
                    run_id=run_id,
                    symbol=verdict.order.symbol,
                    side=verdict.order.side,
                    order_type=(
                        _enum_str(
                            getattr(existing_broker, "order_type", None)
                            or getattr(existing_broker, "type", "limit")
                        )
                        or "limit"
                    ),
                    qty=persisted_qty,
                    reference_price=verdict.order.reference_price,
                    is_risk_reducing=verdict.order.is_risk_reducing,
                    error_message=str(exc),
                )
                return OrderExecutionRecord(
                    client_order_id=cid,
                    broker_order_id=b_id,
                    symbol=verdict.order.symbol,
                    side=verdict.order.side,
                    order_type="limit",
                    requested_qty=persisted_qty,
                    filled_qty=f_qty,
                    filled_avg_price=f_px,
                    reference_price=verdict.order.reference_price,
                    limit_price=_opt_float(getattr(existing_broker, "limit_price", None)),
                    realized_slippage_bps=slip,
                    status=status,
                    is_risk_reducing=verdict.order.is_risk_reducing,
                    error=str(exc),
                )

            existing_db = self.db.get_live_order(cid)
            if existing_db is not None and existing_db["status"] != "error":
                return OrderExecutionRecord(
                    client_order_id=cid,
                    broker_order_id=existing_db["broker_order_id"],
                    symbol=verdict.order.symbol,
                    side=verdict.order.side,
                    order_type=str(existing_db["order_type"]),
                    requested_qty=float(existing_db["qty"]),
                    filled_qty=float(existing_db["filled_qty"]),
                    filled_avg_price=existing_db["filled_avg_price"],
                    reference_price=verdict.order.reference_price,
                    limit_price=existing_db["limit_price"],
                    realized_slippage_bps=existing_db["realized_slippage_bps"],
                    status=str(existing_db["status"]),
                    is_risk_reducing=verdict.order.is_risk_reducing,
                    error=str(exc),
                )

            now = self._now()
            self.db.upsert_live_order(
                client_order_id=cid,
                run_id=run_id,
                symbol=verdict.order.symbol,
                side=verdict.order.side.value,
                order_type="limit",
                qty=verdict.adjusted_qty,
                status="error",
                reference_price=verdict.order.reference_price,
                is_risk_reducing=verdict.order.is_risk_reducing,
                error_message=str(exc),
                submitted_at=now,
                updated_at=now,
            )
            return OrderExecutionRecord(
                client_order_id=cid,
                symbol=verdict.order.symbol,
                side=verdict.order.side,
                order_type="limit",
                requested_qty=verdict.adjusted_qty,
                reference_price=verdict.order.reference_price,
                status="error",
                is_risk_reducing=verdict.order.is_risk_reducing,
                error=str(exc),
            )

        def _upsert_intent(
            *,
            cid: str,
            mkt_cid: str,
            verdict: RiskVerdict,
            pass_num: int,
            state: str,
            limit_filled: float = 0.0,
            fallback_filled: float = 0.0,
            err: str | None = None,
        ) -> None:
            pre_pos = pre_batch_positions.get(verdict.order.symbol)
            pre_qty = float(pre_pos["qty"]) if pre_pos is not None else 0.0
            self.db.upsert_execution_intent(
                intent_id=cid,
                run_id=run_id,
                session_date=session_date,
                checkpoint=checkpoint,
                symbol=verdict.order.symbol,
                pass_num=pass_num,
                side=verdict.order.side.value,
                is_risk_reducing=bool(verdict.order.is_risk_reducing),
                requested_qty=float(verdict.adjusted_qty),
                pre_trade_broker_qty=pre_qty,
                limit_client_order_id=cid,
                fallback_client_order_id=mkt_cid,
                limit_filled_qty=limit_filled,
                fallback_filled_qty=fallback_filled,
                state=state,
                error_message=err,
            )

        def _execute_pass_batch(
            pass_verdicts: Sequence[RiskVerdict], pass_num: int
        ) -> list[OrderExecutionRecord]:
            nonlocal any_pass1_complete_failure
            if not pass_verdicts:
                return []
            pass_results: list[OrderExecutionRecord | None] = [None] * len(pass_verdicts)
            pending: list[dict[str, Any]] = []

            # Stage A: blackout/gate check, intent registration, adoption, stop release, submit limits
            for idx, verdict in enumerate(pass_verdicts):
                leg_main, leg_mkt = _next_legs(pass_num, verdict)
                sym = verdict.order.symbol
                side = verdict.order.side
                req_qty = float(verdict.adjusted_qty)
                ref_px = float(verdict.order.reference_price)
                is_rr = bool(verdict.order.is_risk_reducing)
                cid = build_client_order_id(session_date, checkpoint, sym, side, leg=leg_main)
                mkt_cid = build_client_order_id(session_date, checkpoint, sym, side, leg=leg_mkt)

                if pass_num == 2 and (any_pass1_complete_failure or sym in failed_pass1_symbols):
                    gate_err = f"{sym}: Pass-2 entry gated due to Pass-1 failure/under-fill"
                    errors.append(gate_err)
                    self._log_order_failure(
                        symbol=sym,
                        side=side,
                        client_order_id=cid,
                        status="skipped_pass1_gate",
                        requested_qty=req_qty,
                        filled_qty=0.0,
                        is_risk_reducing=False,
                        error=gate_err,
                        event="alpaca_order_gated_pass1_failure",
                    )
                    gate_now = self._now()
                    self.db.upsert_live_order(
                        client_order_id=cid,
                        run_id=run_id,
                        symbol=sym,
                        side=side.value,
                        order_type="limit",
                        qty=req_qty,
                        status="skipped_pass1_gate",
                        reference_price=ref_px,
                        is_risk_reducing=False,
                        error_message=gate_err,
                        submitted_at=gate_now,
                        updated_at=gate_now,
                    )
                    pass_results[idx] = OrderExecutionRecord(
                        client_order_id=cid,
                        symbol=sym,
                        side=side,
                        order_type="limit",
                        requested_qty=req_qty,
                        reference_price=ref_px,
                        status="skipped_pass1_gate",
                        is_risk_reducing=False,
                        error=gate_err,
                    )
                    continue

                blackout_now = self.resolve_blackout_state(
                    now_utc=self._now(),
                    observed_broker_symbols=observed_symbols,
                )
                if blackout_now.halted or sym in blackout_now.frozen_symbols:
                    blk_err = (
                        f"BLACKOUT_PERIOD halt active ({blackout_now.halt_reason}); all orders blocked"
                        if blackout_now.halted
                        else f"{sym}: blocked by BLACKOUT_PERIOD compliance rail"
                    )
                    rec_blk = _make_blocked_blackout_record(verdict, cid, blk_err)
                    pass_results[idx] = rec_blk
                    if pass_num == 1:
                        failed_pass1_symbols.add(sym)
                        any_pass1_complete_failure = True
                    continue

                try:
                    db_order = self.db.get_live_order(cid)
                    broker_order = self._fetch_order_by_client_id(cid)
                    if broker_order is not None or (
                        db_order is not None
                        and db_order["status"]
                        not in {"rejected", "error", "skipped_pass1_gate", "blocked_blackout"}
                    ):
                        adopted_rec = self._adopt_existing_order(
                            cid=cid,
                            mkt_cid=mkt_cid,
                            verdict=verdict,
                            run_id=run_id,
                            db_order=db_order,
                            broker_order=broker_order,
                            session_close_utc=session_close_utc,
                        )
                        pass_results[idx] = adopted_rec
                        _record_execution_failures(adopted_rec)
                        fb_filled = 0.0
                        lim_filled = adopted_rec.filled_qty
                        if adopted_rec.fallback_to_market:
                            fb_row = self.db.get_live_order(mkt_cid)
                            fb_filled = float(fb_row["filled_qty"]) if fb_row is not None else 0.0
                            lim_row = self.db.get_live_order(cid)
                            lim_filled = (
                                float(lim_row["filled_qty"])
                                if lim_row is not None
                                else max(0.0, adopted_rec.filled_qty - fb_filled)
                            )
                        _upsert_intent(
                            cid=cid,
                            mkt_cid=mkt_cid,
                            verdict=verdict,
                            pass_num=pass_num,
                            state=(
                                "completed"
                                if adopted_rec.status == "filled"
                                else adopted_rec.status
                            ),
                            limit_filled=lim_filled,
                            fallback_filled=fb_filled,
                            err=adopted_rec.error,
                        )
                        continue

                    _upsert_intent(
                        cid=cid,
                        mkt_cid=mkt_cid,
                        verdict=verdict,
                        pass_num=pass_num,
                        state="planned",
                    )

                    allowed_cutoff, cutoff_reason = self._check_rebalance_cutoff(
                        self._now(), session_close_utc=session_close_utc
                    )
                    if not allowed_cutoff:
                        cut_err = f"{sym}: {cutoff_reason}; skipping new order submission"
                        now_cut = self._now()
                        self.db.upsert_live_order(
                            client_order_id=cid,
                            run_id=run_id,
                            symbol=sym,
                            side=side.value,
                            order_type="limit",
                            qty=req_qty,
                            status="canceled",
                            filled_qty=0.0,
                            reference_price=ref_px,
                            is_risk_reducing=is_rr,
                            error_message=cut_err,
                            submitted_at=now_cut,
                            updated_at=now_cut,
                        )
                        cut_rec = OrderExecutionRecord(
                            client_order_id=cid,
                            symbol=sym,
                            side=side,
                            order_type="limit",
                            requested_qty=req_qty,
                            filled_qty=0.0,
                            reference_price=ref_px,
                            status="canceled",
                            is_risk_reducing=is_rr,
                            error=cut_err,
                        )
                        pass_results[idx] = cut_rec
                        _record_execution_failures(cut_rec)
                        _upsert_intent(
                            cid=cid,
                            mkt_cid=mkt_cid,
                            verdict=verdict,
                            pass_num=pass_num,
                            state="cutoff_blocked",
                            err=cut_err,
                        )
                        continue

                    release = self._release_blocking_stops_for_order(
                        symbol=sym,
                        side=side,
                        req_qty=req_qty,
                        is_risk_reducing=is_rr,
                        pre_batch_positions=pre_batch_positions,
                    )
                    if not release.ok:
                        if release.blocked_blackout:
                            filled_blk = min(req_qty, release.stop_filled_qty)
                            slip_blk = compute_slippage_bps(
                                side, ref_px, release.stop_filled_avg_price
                            )
                            now_blk = self._now()
                            self.db.upsert_live_order(
                                client_order_id=cid,
                                broker_order_id=release.filled_stop_broker_order_id,
                                run_id=run_id,
                                symbol=sym,
                                side=side.value,
                                order_type="limit",
                                qty=req_qty,
                                status="blocked_blackout",
                                filled_qty=filled_blk,
                                filled_avg_price=release.stop_filled_avg_price,
                                reference_price=ref_px,
                                realized_slippage_bps=slip_blk,
                                is_risk_reducing=is_rr,
                                error_message=release.error,
                                submitted_at=now_blk,
                                updated_at=now_blk,
                            )
                            rel_rec = OrderExecutionRecord(
                                client_order_id=cid,
                                symbol=sym,
                                side=side,
                                order_type="limit",
                                requested_qty=req_qty,
                                filled_qty=filled_blk,
                                filled_avg_price=release.stop_filled_avg_price,
                                reference_price=ref_px,
                                realized_slippage_bps=slip_blk,
                                status="blocked_blackout",
                                is_risk_reducing=is_rr,
                                error=release.error,
                            )
                        elif release.opposite_stop_filled:
                            now_opp = self._now()
                            self.db.upsert_live_order(
                                client_order_id=cid,
                                broker_order_id=release.filled_stop_broker_order_id,
                                run_id=run_id,
                                symbol=sym,
                                side=side.value,
                                order_type="limit",
                                qty=req_qty,
                                status="canceled",
                                filled_qty=0.0,
                                reference_price=ref_px,
                                is_risk_reducing=is_rr,
                                error_message=release.error,
                                submitted_at=now_opp,
                                updated_at=now_opp,
                            )
                            rel_rec = OrderExecutionRecord(
                                client_order_id=cid,
                                broker_order_id=release.filled_stop_broker_order_id,
                                symbol=sym,
                                side=side,
                                order_type="limit",
                                requested_qty=req_qty,
                                filled_qty=0.0,
                                reference_price=ref_px,
                                status="canceled",
                                is_risk_reducing=is_rr,
                                error=release.error,
                            )
                        else:
                            now_err = self._now()
                            self.db.upsert_live_order(
                                client_order_id=cid,
                                run_id=run_id,
                                symbol=sym,
                                side=side.value,
                                order_type="limit",
                                qty=req_qty,
                                status="error",
                                filled_qty=0.0,
                                reference_price=ref_px,
                                is_risk_reducing=is_rr,
                                error_message=release.error,
                                submitted_at=now_err,
                                updated_at=now_err,
                            )
                            rel_rec = OrderExecutionRecord(
                                client_order_id=cid,
                                symbol=sym,
                                side=side,
                                order_type="limit",
                                requested_qty=req_qty,
                                filled_qty=0.0,
                                reference_price=ref_px,
                                status="error",
                                is_risk_reducing=is_rr,
                                error=release.error,
                            )
                        pass_results[idx] = rel_rec
                        _record_execution_failures(rel_rec)
                        continue

                    if release.adjusted_qty <= 1e-6:
                        now_zero = self._now()
                        if release.stop_filled_qty > 0.0:
                            filled_via_stop = min(req_qty, release.stop_filled_qty)
                            slip_stop = compute_slippage_bps(
                                side, ref_px, release.stop_filled_avg_price
                            )
                            self.db.upsert_live_order(
                                client_order_id=cid,
                                broker_order_id=release.filled_stop_broker_order_id,
                                run_id=run_id,
                                symbol=sym,
                                side=side.value,
                                order_type="stop",
                                qty=req_qty,
                                status="filled",
                                filled_qty=filled_via_stop,
                                filled_avg_price=release.stop_filled_avg_price,
                                reference_price=ref_px,
                                realized_slippage_bps=slip_stop,
                                is_risk_reducing=is_rr,
                                submitted_at=now_zero,
                                updated_at=now_zero,
                            )
                            stop_rec = OrderExecutionRecord(
                                client_order_id=cid,
                                broker_order_id=release.filled_stop_broker_order_id,
                                symbol=sym,
                                side=side,
                                order_type="stop",
                                requested_qty=req_qty,
                                filled_qty=filled_via_stop,
                                filled_avg_price=release.stop_filled_avg_price,
                                reference_price=ref_px,
                                realized_slippage_bps=slip_stop,
                                status="filled",
                                is_risk_reducing=is_rr,
                            )
                        else:
                            no_pos_err = (
                                f"{sym}: no reducible position remaining after blocking-stop release"
                            )
                            self.db.upsert_live_order(
                                client_order_id=cid,
                                run_id=run_id,
                                symbol=sym,
                                side=side.value,
                                order_type="limit",
                                qty=req_qty,
                                status="canceled",
                                filled_qty=0.0,
                                reference_price=ref_px,
                                is_risk_reducing=is_rr,
                                error_message=no_pos_err,
                                submitted_at=now_zero,
                                updated_at=now_zero,
                            )
                            stop_rec = OrderExecutionRecord(
                                client_order_id=cid,
                                symbol=sym,
                                side=side,
                                order_type="limit",
                                requested_qty=req_qty,
                                filled_qty=0.0,
                                reference_price=ref_px,
                                status="canceled",
                                is_risk_reducing=is_rr,
                                error=no_pos_err,
                            )
                        pass_results[idx] = stop_rec
                        _record_execution_failures(stop_rec)
                        continue

                    if release.canceled_stop_ids:
                        blackout_post_rel = self.resolve_blackout_state(
                            now_utc=self._now(),
                            observed_broker_symbols=(sym,),
                        )
                        if blackout_post_rel.halted or sym in blackout_post_rel.frozen_symbols:
                            blk_err = (
                                f"{sym}: BLACKOUT_PERIOD activated during blocking-stop release "
                                f"({blackout_post_rel.halt_reason or 'frozen'}); aborting submit"
                            )
                            filled_blk = min(req_qty, release.stop_filled_qty)
                            slip_blk = compute_slippage_bps(
                                side, ref_px, release.stop_filled_avg_price
                            )
                            now_blk = self._now()
                            self.db.upsert_live_order(
                                client_order_id=cid,
                                broker_order_id=release.filled_stop_broker_order_id,
                                run_id=run_id,
                                symbol=sym,
                                side=side.value,
                                order_type="limit",
                                qty=req_qty,
                                status="blocked_blackout",
                                filled_qty=filled_blk,
                                filled_avg_price=release.stop_filled_avg_price,
                                reference_price=ref_px,
                                realized_slippage_bps=slip_blk,
                                is_risk_reducing=is_rr,
                                error_message=blk_err,
                                submitted_at=now_blk,
                                updated_at=now_blk,
                            )
                            post_blk_rec = OrderExecutionRecord(
                                client_order_id=cid,
                                symbol=sym,
                                side=side,
                                order_type="limit",
                                requested_qty=req_qty,
                                filled_qty=filled_blk,
                                filled_avg_price=release.stop_filled_avg_price,
                                reference_price=ref_px,
                                realized_slippage_bps=slip_blk,
                                status="blocked_blackout",
                                is_risk_reducing=is_rr,
                                error=blk_err,
                            )
                            pass_results[idx] = post_blk_rec
                            _record_execution_failures(post_blk_rec)
                            continue

                    submit_qty = release.adjusted_qty
                    limit_px = self._compute_limit_price(sym, side, ref_px)
                    limit_req = LimitOrderRequest(
                        symbol=sym,
                        qty=submit_qty,
                        side=_to_alpaca_side(side),
                        time_in_force=TimeInForce.DAY,
                        limit_price=limit_px,
                        client_order_id=cid,
                    )
                    submitted = self._call_with_retry(
                        functools.partial(self.trading_client.submit_order, limit_req)
                    )
                    b_id, status, f_qty, f_px, slip = self._persist_broker_order(
                        submitted,
                        client_order_id=cid,
                        run_id=run_id,
                        symbol=sym,
                        side=side,
                        order_type="limit",
                        qty=submit_qty,
                        reference_price=ref_px,
                        is_risk_reducing=is_rr,
                        limit_price=limit_px,
                    )
                    _upsert_intent(
                        cid=cid,
                        mkt_cid=mkt_cid,
                        verdict=verdict,
                        pass_num=pass_num,
                        state="filled" if status == "filled" else "open_limit",
                        limit_filled=f_qty,
                    )
                    pending.append(
                        {
                            "idx": idx,
                            "verdict": verdict,
                            "symbol": sym,
                            "side": side,
                            "req_qty": req_qty,
                            "submit_qty": submit_qty,
                            "ref_px": ref_px,
                            "is_rr": is_rr,
                            "cid": cid,
                            "mkt_cid": mkt_cid,
                            "limit_px": limit_px,
                            "release": release,
                            "b_id": b_id,
                            "status": status,
                            "f_qty": f_qty,
                            "f_px": f_px,
                            "slip": slip,
                            "limit_order": submitted,
                            "_poll_active": status not in _TERMINAL_ORDER_STATUSES,
                        }
                    )
                except Exception as exc:  # noqa: BLE001 - isolate per-order SDK/network exceptions
                    exc_rec = _handle_exception(verdict, cid, exc)
                    pass_results[idx] = exc_rec

            # Stage B: Shared-deadline concurrent poll of all open limits
            limit_poll_items = [e for e in pending if e["_poll_active"]]

            def _on_limit_update(entry: dict[str, Any], latest: Any) -> None:
                b_id, st, f_qty, f_px, slip = self._persist_broker_order(
                    latest,
                    client_order_id=entry["cid"],
                    run_id=run_id,
                    symbol=entry["symbol"],
                    side=entry["side"],
                    order_type="limit",
                    qty=entry["submit_qty"],
                    reference_price=entry["ref_px"],
                    is_risk_reducing=entry["is_rr"],
                    limit_price=entry["limit_px"],
                )
                entry["b_id"] = b_id
                entry["status"] = st
                entry["f_qty"] = f_qty
                entry["f_px"] = f_px
                entry["slip"] = slip

            def _on_limit_poll_err(entry: dict[str, Any], exc: Exception) -> None:
                pass_results[entry["idx"]] = _handle_exception(entry["verdict"], entry["cid"], exc)
                entry["aborted"] = True

            self._poll_order_entries_batch(
                limit_poll_items,
                timeout_seconds=self.limit_timeout_seconds,
                id_key="b_id",
                cid_key="cid",
                order_key="limit_order",
                on_update=_on_limit_update,
                on_error=_on_limit_poll_err,
            )

            # Separate completed limit fills from orders needing cancel/fallback
            cancel_candidates: list[dict[str, Any]] = []
            for entry in pending:
                if entry.get("aborted"):
                    continue
                idx = entry["idx"]
                if entry["status"] == "filled" or entry["f_qty"] >= entry["submit_qty"] - 1e-6:
                    rec_lim = OrderExecutionRecord(
                        client_order_id=entry["cid"],
                        broker_order_id=entry["b_id"],
                        symbol=entry["symbol"],
                        side=entry["side"],
                        order_type="limit",
                        requested_qty=entry["submit_qty"],
                        filled_qty=entry["f_qty"],
                        filled_avg_price=entry["f_px"],
                        reference_price=entry["ref_px"],
                        limit_price=entry["limit_px"],
                        realized_slippage_bps=entry["slip"],
                        status=entry["status"],
                        is_risk_reducing=entry["is_rr"],
                    )
                    rel: _StopReleaseResult = entry["release"]
                    final_rec = self._finalize_release_record(
                        entry["req_qty"],
                        entry["side"],
                        entry["ref_px"],
                        rel.stop_filled_qty,
                        rel.stop_filled_avg_price,
                        rec_lim,
                    )
                    pass_results[idx] = final_rec
                    _upsert_intent(
                        cid=entry["cid"],
                        mkt_cid=entry["mkt_cid"],
                        verdict=entry["verdict"],
                        pass_num=pass_num,
                        state="completed",
                        limit_filled=entry["f_qty"],
                    )
                    continue

                # Mid-poll blackout check BEFORE canceling resting limit order
                blackout_mid = self.resolve_blackout_state(
                    now_utc=self._now(),
                    observed_broker_symbols=(entry["symbol"],),
                )
                if blackout_mid.halted or entry["symbol"] in blackout_mid.frozen_symbols:
                    mid_err = (
                        f"{entry['symbol']}: BLACKOUT_PERIOD activated mid-poll "
                        f"({blackout_mid.halt_reason or 'frozen'}); leaving resting order "
                        f"{entry['cid']} untouched"
                    )
                    rec_mid = OrderExecutionRecord(
                        client_order_id=entry["cid"],
                        broker_order_id=entry["b_id"],
                        symbol=entry["symbol"],
                        side=entry["side"],
                        order_type="limit",
                        requested_qty=entry["submit_qty"],
                        filled_qty=entry["f_qty"],
                        filled_avg_price=entry["f_px"],
                        reference_price=entry["ref_px"],
                        limit_price=entry["limit_px"],
                        realized_slippage_bps=entry["slip"],
                        status="blocked_blackout",
                        is_risk_reducing=entry["is_rr"],
                        error=mid_err,
                    )
                    rel = entry["release"]
                    final_mid = self._finalize_release_record(
                        entry["req_qty"],
                        entry["side"],
                        entry["ref_px"],
                        rel.stop_filled_qty,
                        rel.stop_filled_avg_price,
                        rec_mid,
                    )
                    pass_results[idx] = final_mid
                    _record_execution_failures(final_mid)
                    continue

                if entry["status"] in _OPEN_ORDER_STATUSES and entry["b_id"] is not None:
                    try:
                        self.trading_client.cancel_order_by_id(entry["b_id"])
                    except Exception as exc:  # noqa: BLE001
                        logger.warning(
                            "alpaca_limit_cancel_error",
                            symbol=entry["symbol"],
                            broker_order_id=entry["b_id"],
                            error=str(exc),
                        )
                    entry["_poll_active"] = True
                    cancel_candidates.append(entry)
                else:
                    entry["_poll_active"] = False
                    cancel_candidates.append(entry)

            # Stage C: Batch poll cancel acknowledgments against single shared timeout
            cancel_ack_timeout = min(10.0, max(self.poll_interval_seconds * 3.0, 1.0))
            self._poll_order_entries_batch(
                [e for e in cancel_candidates if e["_poll_active"]],
                timeout_seconds=cancel_ack_timeout,
                id_key="b_id",
                cid_key="cid",
                order_key="limit_order",
                on_update=_on_limit_update,
                on_error=_on_limit_poll_err,
            )

            fallback_queue: list[dict[str, Any]] = []
            for entry in cancel_candidates:
                if entry.get("aborted"):
                    continue
                idx = entry["idx"]
                sym = entry["symbol"]
                side = entry["side"]
                sub_qty = entry["submit_qty"]
                req_qty = entry["req_qty"]
                ref_px = entry["ref_px"]
                is_rr = entry["is_rr"]
                f_qty = entry["f_qty"]
                f_px = entry["f_px"]
                slip = entry["slip"]
                limit_px = entry["limit_px"]
                st = entry["status"]
                b_id = entry["b_id"]
                cid = entry["cid"]
                mkt_cid = entry["mkt_cid"]
                rel = entry["release"]

                remaining_qty = round(max(0.0, sub_qty - f_qty), 6)
                if remaining_qty <= 1e-6 or st == "filled":
                    rec_fill = OrderExecutionRecord(
                        client_order_id=cid,
                        broker_order_id=b_id,
                        symbol=sym,
                        side=side,
                        order_type="limit",
                        requested_qty=sub_qty,
                        filled_qty=f_qty,
                        filled_avg_price=f_px,
                        reference_price=ref_px,
                        limit_price=limit_px,
                        realized_slippage_bps=slip,
                        status=st,
                        is_risk_reducing=is_rr,
                    )
                    final_rec = self._finalize_release_record(
                        req_qty,
                        side,
                        ref_px,
                        rel.stop_filled_qty,
                        rel.stop_filled_avg_price,
                        rec_fill,
                    )
                    pass_results[idx] = final_rec
                    _upsert_intent(
                        cid=cid,
                        mkt_cid=mkt_cid,
                        verdict=entry["verdict"],
                        pass_num=pass_num,
                        state="completed",
                        limit_filled=f_qty,
                    )
                    continue

                if st not in _MARKET_FALLBACK_SUBMITTABLE_STATUSES:
                    err_msg = (
                        f"{sym}: limit order {cid} ended in {st} at market close; "
                        "skipping market fallback to prevent overnight DAY queue"
                        if st == "done_for_day"
                        else (
                            f"{sym}: order {cid} {st} by broker"
                            if st in {"rejected", "suspended", "replaced"}
                            else (
                                f"{sym}: limit order {cid} remained non-terminal ({st}) after "
                                "cancel timeout; skipping market fallback to prevent double-fill"
                            )
                        )
                    )
                    now_nt = self._now()
                    self.db.upsert_live_order(
                        client_order_id=cid,
                        broker_order_id=b_id,
                        run_id=run_id,
                        symbol=sym,
                        side=side.value,
                        order_type="limit",
                        qty=sub_qty,
                        limit_price=limit_px,
                        status=st,
                        filled_qty=f_qty,
                        filled_avg_price=f_px,
                        reference_price=ref_px,
                        realized_slippage_bps=slip,
                        is_risk_reducing=is_rr,
                        error_message=err_msg,
                        submitted_at=now_nt,
                        updated_at=now_nt,
                    )
                    if st not in {"rejected", "suspended", "replaced", "done_for_day"}:
                        logger.warning(
                            "alpaca_cancel_ack_timeout_skipping_fallback",
                            symbol=sym,
                            client_order_id=cid,
                            status=st,
                        )
                    rec_nt = OrderExecutionRecord(
                        client_order_id=cid,
                        broker_order_id=b_id,
                        symbol=sym,
                        side=side,
                        order_type="limit",
                        requested_qty=sub_qty,
                        filled_qty=f_qty,
                        filled_avg_price=f_px,
                        reference_price=ref_px,
                        limit_price=limit_px,
                        realized_slippage_bps=slip,
                        status=st,
                        is_risk_reducing=is_rr,
                        error=err_msg,
                    )
                    final_nt = self._finalize_release_record(
                        req_qty,
                        side,
                        ref_px,
                        rel.stop_filled_qty,
                        rel.stop_filled_avg_price,
                        rec_nt,
                    )
                    pass_results[idx] = final_nt
                    _record_execution_failures(final_nt)
                    _upsert_intent(
                        cid=cid,
                        mkt_cid=mkt_cid,
                        verdict=entry["verdict"],
                        pass_num=pass_num,
                        state=st,
                        limit_filled=f_qty,
                        err=err_msg,
                    )
                    continue

                _upsert_intent(
                    cid=cid,
                    mkt_cid=mkt_cid,
                    verdict=entry["verdict"],
                    pass_num=pass_num,
                    state="canceled_awaiting_fallback",
                    limit_filled=f_qty,
                )
                entry["remaining_qty"] = remaining_qty
                fallback_queue.append(entry)

            # Stage D: Cutoff + final blackout check + submit & batch poll market fallbacks
            mkt_poll_items: list[dict[str, Any]] = []
            for entry in fallback_queue:
                idx = entry["idx"]
                sym = entry["symbol"]
                side = entry["side"]
                sub_qty = entry["submit_qty"]
                req_qty = entry["req_qty"]
                ref_px = entry["ref_px"]
                is_rr = entry["is_rr"]
                f_qty = entry["f_qty"]
                f_px = entry["f_px"]
                limit_px = entry["limit_px"]
                cid = entry["cid"]
                mkt_cid = entry["mkt_cid"]
                rel = entry["release"]
                remaining_qty = entry["remaining_qty"]

                try:
                    existing_mkt_broker = self._fetch_order_by_client_id(mkt_cid)
                    existing_mkt_db = self.db.get_live_order(mkt_cid)
                    if existing_mkt_broker is not None:
                        mkt_order = existing_mkt_broker
                    elif existing_mkt_db is not None and existing_mkt_db["status"] not in {
                        "rejected",
                        "error",
                        "blocked_blackout",
                    }:
                        m_qty = float(existing_mkt_db["filled_qty"])
                        m_px = existing_mkt_db["filled_avg_price"]
                        agg_px = _weighted_fill_price(f_qty, f_px, m_qty, m_px)
                        agg_qty = f_qty + m_qty
                        m_status = str(existing_mkt_db["status"])
                        existing_m_err: str | None = (
                            str(existing_mkt_db["error_message"]).strip()
                            if existing_mkt_db.get("error_message")
                            else None
                        ) or None
                        if m_status == "filled" or agg_qty >= sub_qty - 1e-6:
                            existing_m_err = None
                        elif (
                            _is_order_terminal_failure(m_status, agg_qty, sub_qty)
                            and existing_m_err is None
                        ):
                            existing_m_err = (
                                f"{sym}: fallback market order {mkt_cid} {m_status} (filled={m_qty:.4f})"
                            )
                        rec_ad = OrderExecutionRecord(
                            client_order_id=cid,
                            broker_order_id=entry["b_id"],
                            symbol=sym,
                            side=side,
                            order_type="market",
                            requested_qty=sub_qty,
                            filled_qty=agg_qty,
                            filled_avg_price=agg_px,
                            reference_price=ref_px,
                            limit_price=limit_px,
                            realized_slippage_bps=compute_slippage_bps(side, ref_px, agg_px),
                            status=m_status,
                            is_risk_reducing=is_rr,
                            adopted_existing=True,
                            fallback_to_market=True,
                            fallback_client_order_id=mkt_cid,
                            error=existing_m_err,
                        )
                        final_ad = self._finalize_release_record(
                            req_qty,
                            side,
                            ref_px,
                            rel.stop_filled_qty,
                            rel.stop_filled_avg_price,
                            rec_ad,
                        )
                        pass_results[idx] = final_ad
                        _record_execution_failures(final_ad)
                        continue
                    else:
                        blackout_pre_mkt = self.resolve_blackout_state(
                            now_utc=self._now(),
                            observed_broker_symbols=(sym,),
                        )
                        if blackout_pre_mkt.halted or sym in blackout_pre_mkt.frozen_symbols:
                            mkt_blk_err = (
                                f"{sym}: BLACKOUT_PERIOD active before market fallback "
                                f"({blackout_pre_mkt.halt_reason or 'frozen'}); skipping market submit"
                            )
                            rec_mblk = OrderExecutionRecord(
                                client_order_id=cid,
                                broker_order_id=entry["b_id"],
                                symbol=sym,
                                side=side,
                                order_type="limit",
                                requested_qty=sub_qty,
                                filled_qty=f_qty,
                                filled_avg_price=f_px,
                                reference_price=ref_px,
                                limit_price=limit_px,
                                realized_slippage_bps=entry["slip"],
                                status="blocked_blackout",
                                is_risk_reducing=is_rr,
                                error=mkt_blk_err,
                            )
                            final_mblk = self._finalize_release_record(
                                req_qty,
                                side,
                                ref_px,
                                rel.stop_filled_qty,
                                rel.stop_filled_avg_price,
                                rec_mblk,
                            )
                            pass_results[idx] = final_mblk
                            _record_execution_failures(final_mblk)
                            continue

                        allowed_cutoff, cutoff_reason = self._check_rebalance_cutoff(
                            self._now(), session_close_utc=session_close_utc
                        )
                        if not allowed_cutoff:
                            cut_err = (
                                f"{sym}: {cutoff_reason} before market fallback; "
                                "skipping market submit to prevent overnight DAY queue"
                            )
                            now_cut = self._now()
                            self.db.upsert_live_order(
                                client_order_id=cid,
                                broker_order_id=entry["b_id"],
                                run_id=run_id,
                                symbol=sym,
                                side=side.value,
                                order_type="limit",
                                qty=sub_qty,
                                limit_price=limit_px,
                                status=entry["status"],
                                filled_qty=f_qty,
                                filled_avg_price=f_px,
                                reference_price=ref_px,
                                realized_slippage_bps=entry["slip"],
                                is_risk_reducing=is_rr,
                                error_message=cut_err,
                                submitted_at=now_cut,
                                updated_at=now_cut,
                            )
                            rec_mcut = OrderExecutionRecord(
                                client_order_id=cid,
                                broker_order_id=entry["b_id"],
                                symbol=sym,
                                side=side,
                                order_type="limit",
                                requested_qty=sub_qty,
                                filled_qty=f_qty,
                                filled_avg_price=f_px,
                                reference_price=ref_px,
                                limit_price=limit_px,
                                realized_slippage_bps=entry["slip"],
                                status=entry["status"],
                                is_risk_reducing=is_rr,
                                error=cut_err,
                            )
                            final_mcut = self._finalize_release_record(
                                req_qty,
                                side,
                                ref_px,
                                rel.stop_filled_qty,
                                rel.stop_filled_avg_price,
                                rec_mcut,
                            )
                            pass_results[idx] = final_mcut
                            _record_execution_failures(final_mcut)
                            continue

                        mkt_req = MarketOrderRequest(
                            symbol=sym,
                            qty=remaining_qty,
                            side=_to_alpaca_side(side),
                            time_in_force=TimeInForce.DAY,
                            client_order_id=mkt_cid,
                        )
                        mkt_order = self._call_with_retry(
                            functools.partial(self.trading_client.submit_order, mkt_req)
                        )

                    m_bid, m_status, m_qty, m_px, _ = self._persist_broker_order(
                        mkt_order,
                        client_order_id=mkt_cid,
                        run_id=run_id,
                        symbol=sym,
                        side=side,
                        order_type="market",
                        qty=remaining_qty,
                        reference_price=ref_px,
                        is_risk_reducing=is_rr,
                    )
                    entry["mkt_order"] = mkt_order
                    entry["m_bid"] = m_bid
                    entry["m_status"] = m_status
                    entry["m_qty"] = m_qty
                    entry["m_px"] = m_px
                    entry["_poll_active"] = m_status not in _TERMINAL_ORDER_STATUSES
                    mkt_poll_items.append(entry)
                except Exception as exc:  # noqa: BLE001
                    exc_rec = _handle_exception(entry["verdict"], cid, exc)
                    pass_results[idx] = exc_rec

            def _on_mkt_update(entry: dict[str, Any], latest: Any) -> None:
                m_bid, m_status, m_qty, m_px, _ = self._persist_broker_order(
                    latest,
                    client_order_id=entry["mkt_cid"],
                    run_id=run_id,
                    symbol=entry["symbol"],
                    side=entry["side"],
                    order_type="market",
                    qty=entry["remaining_qty"],
                    reference_price=entry["ref_px"],
                    is_risk_reducing=entry["is_rr"],
                )
                entry["m_bid"] = m_bid
                entry["m_status"] = m_status
                entry["m_qty"] = m_qty
                entry["m_px"] = m_px

            def _on_mkt_poll_err(entry: dict[str, Any], exc: Exception) -> None:
                pass_results[entry["idx"]] = _handle_exception(entry["verdict"], entry["cid"], exc)
                entry["aborted"] = True

            self._poll_order_entries_batch(
                [e for e in mkt_poll_items if e["_poll_active"]],
                timeout_seconds=self.limit_timeout_seconds,
                id_key="m_bid",
                cid_key="mkt_cid",
                order_key="mkt_order",
                on_update=_on_mkt_update,
                on_error=_on_mkt_poll_err,
            )

            for entry in mkt_poll_items:
                if entry.get("aborted"):
                    continue
                idx = entry["idx"]
                sym = entry["symbol"]
                side = entry["side"]
                sub_qty = entry["submit_qty"]
                req_qty = entry["req_qty"]
                ref_px = entry["ref_px"]
                is_rr = entry["is_rr"]
                f_qty = entry["f_qty"]
                f_px = entry["f_px"]
                limit_px = entry["limit_px"]
                cid = entry["cid"]
                mkt_cid = entry["mkt_cid"]
                m_bid = entry["m_bid"]
                m_status = entry["m_status"]
                m_qty = entry["m_qty"]
                m_px = entry["m_px"]
                rel = entry["release"]

                m_err: str | None = None
                if _is_order_terminal_failure(m_status, m_qty, entry["remaining_qty"]):
                    m_err = (
                        f"{sym}: fallback market order {mkt_cid} {m_status} (filled={m_qty:.4f})"
                    )
                    self._persist_broker_order(
                        entry["mkt_order"],
                        client_order_id=mkt_cid,
                        run_id=run_id,
                        symbol=sym,
                        side=side,
                        order_type="market",
                        qty=entry["remaining_qty"],
                        reference_price=ref_px,
                        is_risk_reducing=is_rr,
                        error_message=m_err,
                    )
                agg_qty = f_qty + m_qty
                agg_px = _weighted_fill_price(f_qty, f_px, m_qty, m_px)
                rec_mkt = OrderExecutionRecord(
                    client_order_id=cid,
                    broker_order_id=m_bid or entry["b_id"],
                    symbol=sym,
                    side=side,
                    order_type="market",
                    requested_qty=sub_qty,
                    filled_qty=agg_qty,
                    filled_avg_price=agg_px,
                    reference_price=ref_px,
                    limit_price=limit_px,
                    realized_slippage_bps=compute_slippage_bps(side, ref_px, agg_px),
                    status=m_status,
                    is_risk_reducing=is_rr,
                    fallback_to_market=True,
                    fallback_client_order_id=mkt_cid,
                    error=m_err,
                )
                final_mkt = self._finalize_release_record(
                    req_qty,
                    side,
                    ref_px,
                    rel.stop_filled_qty,
                    rel.stop_filled_avg_price,
                    rec_mkt,
                )
                pass_results[idx] = final_mkt
                _record_execution_failures(final_mkt)
                _upsert_intent(
                    cid=cid,
                    mkt_cid=mkt_cid,
                    verdict=entry["verdict"],
                    pass_num=pass_num,
                    state="completed" if m_status == "filled" else m_status,
                    limit_filled=f_qty,
                    fallback_filled=m_qty,
                    err=m_err,
                )

            return [r for r in pass_results if r is not None]

        # Pass 1: risk-reducing exits/trims
        pass1_records = _execute_pass_batch(pass1, 1)
        records.extend(pass1_records)
        for rec in pass1_records:
            if rec.status in {"rejected", "error", "blocked_blackout"} or rec.filled_qty <= 1e-6:
                failed_pass1_symbols.add(rec.symbol)
                any_pass1_complete_failure = True
            elif rec.status != "filled" or rec.filled_qty < rec.requested_qty * 0.98 - 1e-6:
                failed_pass1_symbols.add(rec.symbol)
                any_pass1_complete_failure = True

        # Pass 2: risk-increasing entries/adds (gated on Pass-1 health / proceeds)
        pass2_records = _execute_pass_batch(pass2, 2)
        records.extend(pass2_records)

        if errors:
            failed_syms = [
                r.symbol
                for r in records
                if r.error is not None
                or r.status in {"rejected", "suspended", "replaced", "error", "blocked_blackout", "skipped_pass1_gate"}
            ]
            logger.error(
                "alpaca_execution_batch_failed",
                run_id=run_id,
                session_date=session_date,
                checkpoint=checkpoint,
                total_orders=len(records),
                failed_count=len(failed_syms),
                failed_symbols=failed_syms[:15],
                errors=errors[:10],
            )

        completed_at = self._now()
        return ExecutionReport(
            run_id=run_id,
            session_date=session_date,
            checkpoint=checkpoint,
            started_at=started_at,
            completed_at=completed_at,
            records=records,
            pass1_count=len(pass1),
            pass2_count=len(pass2),
            skipped_unapproved=skipped_unapproved,
            errors=errors,
        )

    @staticmethod
    def _split_hybrid_stop_quantities(signed_qty: float) -> tuple[float, float]:
        """Split signed position qty into ``(broker_gtc_qty, software_frac_qty)``."""
        abs_qty = abs(signed_qty)
        if abs_qty < _MIN_STOP_QTY:
            return (0.0, 0.0)

        if signed_qty < 0.0:
            # Shorts are always whole-share GTC (floor safely instead of rounding up)
            return (float(math.floor(abs_qty + 1e-9)), 0.0)

        whole = math.floor(abs_qty + 1e-9)
        frac = round(max(0.0, abs_qty - whole), 6)
        if frac < _MIN_STOP_QTY:
            return (float(whole), 0.0)
        return (float(whole), frac)

    @staticmethod
    def _resolve_stop_qty_and_tif(
        symbol: str, signed_qty: float, warnings: list[str]
    ) -> tuple[float, TimeInForce]:
        abs_qty = abs(signed_qty)
        whole, frac = AlpacaBroker._split_hybrid_stop_quantities(signed_qty)
        if whole == 0.0 and frac == 0.0:
            warnings.append(
                f"{symbol}: dust position qty {abs_qty:.8f} < {_MIN_STOP_QTY:.0e}; skipping protective stop order"
            )
            return 0.0, TimeInForce.GTC

        if signed_qty < 0.0:
            return whole, TimeInForce.GTC

        if frac == 0.0:
            return whole, TimeInForce.GTC

        if whole >= 1.0:
            warnings.append(
                f"{symbol}: fractional long qty {abs_qty:.6f} floored to {int(whole)} whole shares "
                f"for Alpaca GTC stop; remaining {frac:.6f} fractional share protected via software stop"
            )
            return whole, TimeInForce.GTC

        warnings.append(
            f"{symbol}: fractional long qty {abs_qty:.6f} < 1.0 cannot use Alpaca GTC stop; "
            "protected via software stop"
        )
        return 0.0, TimeInForce.GTC

    @staticmethod
    def _is_stop_at_least_as_protective(
        *, is_long: bool, existing_stop: float, desired_stop: float
    ) -> bool:
        if is_long:
            return existing_stop >= desired_stop * (1.0 - _STOP_PROTECTIVE_TOLERANCE)
        return existing_stop <= desired_stop * (1.0 + _STOP_PROTECTIVE_TOLERANCE)

    def _cancel_and_confirm_with_order(
        self, order_id: str, *, timeout_seconds: float = 10.0
    ) -> tuple[bool, Any | None]:
        """Cancel an order, poll until terminal, and return ``(confirmed, terminal_order)``."""
        existing = self._fetch_order_by_id(order_id)
        existing_status = (
            _enum_str(getattr(existing, "status", "")) if existing is not None else ""
        )
        if existing is not None and existing_status in _TERMINAL_ORDER_STATUSES:
            return True, existing

        if existing_status != "pending_cancel":
            try:
                self.trading_client.cancel_order_by_id(order_id)
            except Exception as exc:  # noqa: BLE001 - check if cancel raced with terminal/pending_cancel
                post_err = self._fetch_order_by_id(order_id)
                post_status = (
                    _enum_str(getattr(post_err, "status", "")) if post_err is not None else ""
                )
                if post_err is not None and post_status in _TERMINAL_ORDER_STATUSES:
                    return True, post_err
                if post_status != "pending_cancel":
                    logger.warning("alpaca_cancel_order_failed", order_id=order_id, error=str(exc))
                    return False, post_err

        polled = self._poll_order(
            broker_order_id=order_id,
            client_order_id="",
            timeout_seconds=timeout_seconds,
        )
        if polled is None:
            return False, None
        return _enum_str(getattr(polled, "status", "")) in _TERMINAL_ORDER_STATUSES, polled

    def _cancel_and_confirm(
        self, order_id: str, *, timeout_seconds: float = 10.0
    ) -> bool:
        """Cancel an order and poll until it reaches a terminal state."""
        confirmed, _ = self._cancel_and_confirm_with_order(
            order_id, timeout_seconds=timeout_seconds
        )
        return confirmed

    def _release_blocking_stops_for_order(
        self,
        *,
        symbol: str,
        side: OrderSide,
        req_qty: float,
        is_risk_reducing: bool,
        pre_batch_positions: Mapping[str, Mapping[str, float]] | None = None,
    ) -> _StopReleaseResult:
        """Cancel resting stop orders on ``symbol`` that would block submission on Alpaca.

        Alpaca rejects orders with HTTP 403 (code 40310000) in two stop-conflict cases:
          1. Same-side resting stop locks shares (``held_for_orders`` -> ``insufficient qty
             available for order``) on risk-reducing exits/trims.
          2. Opposite-side resting stop conflicts with same-symbol adds (``potential wash
             trade detected`` / opposite-side stop exists).

        Unconditionally clamps risk-reducing orders against live broker position qty even
        when all resting stops are already terminal/filled, eliminating the naked-short race.
        """
        open_orders = self._fetch_open_orders()
        same_side_stops: list[Any] = []
        opposite_side_stops: list[Any] = []
        open_same_side_total_qty = 0.0

        for order in open_orders:
            order_sym = str(getattr(order, "symbol", "")).strip().upper()
            if order_sym != symbol:
                continue
            oside = _enum_str(getattr(order, "side", ""))
            otype = _enum_str(getattr(order, "order_type", None) or getattr(order, "type", None))
            if oside == side.value:
                open_same_side_total_qty += _open_order_remaining_qty(order)
            if otype not in {"stop", "stop_limit"}:
                continue
            if oside == side.value:
                same_side_stops.append(order)
            else:
                opposite_side_stops.append(order)

        if not same_side_stops and not opposite_side_stops:
            if is_risk_reducing:
                live_positions = self.get_broker_positions()
                has_db_pos = any(p["symbol"] == symbol for p in self.db.get_live_positions())
                pre_had = pre_batch_positions is not None and symbol in pre_batch_positions
                filled_stop = self._find_recent_filled_stop_order(symbol)
                should_clamp = (
                    (symbol in live_positions)
                    or pre_had
                    or has_db_pos
                    or bool(live_positions)
                    or (filled_stop is not None)
                )
                if should_clamp:
                    live_pos = live_positions.get(symbol)
                    held_rem = (
                        (
                            max(0.0, float(live_pos["qty"]))
                            if side == OrderSide.sell
                            else max(0.0, -float(live_pos["qty"]))
                        )
                        if live_pos is not None
                        else 0.0
                    )
                    clamped_qty = round(min(req_qty, held_rem), 6)
                    if clamped_qty < req_qty - 1e-6:
                        prior_filled = round(max(0.0, req_qty - clamped_qty), 6)
                        stop_px = (
                            _opt_float(getattr(filled_stop, "filled_avg_price", None))
                            if filled_stop is not None
                            else None
                        )
                        stop_id = (
                            str(getattr(filled_stop, "id", "")) or None
                            if filled_stop is not None
                            else None
                        )
                        logger.info(
                            "alpaca_risk_reducing_clamped_to_live_position",
                            symbol=symbol,
                            side=side.value,
                            requested_qty=req_qty,
                            clamped_qty=clamped_qty,
                            prior_filled=prior_filled,
                        )
                        return _StopReleaseResult(
                            ok=True,
                            adjusted_qty=clamped_qty,
                            stop_filled_qty=prior_filled,
                            stop_filled_avg_price=stop_px,
                            filled_stop_broker_order_id=stop_id,
                        )
            return _StopReleaseResult(ok=True, adjusted_qty=req_qty)

        stops_to_cancel: list[tuple[Any, bool]] = [(o, False) for o in opposite_side_stops]
        if same_side_stops:
            pos = self.get_broker_positions().get(symbol)
            if pos is not None:
                pos_abs = abs(float(pos["qty"]))
                free_by_orders = max(0.0, pos_abs - open_same_side_total_qty)
                qty_avail = float(pos.get("qty_available", pos_abs))
                effective_free = min(free_by_orders, qty_avail)
                if effective_free + 1e-6 < req_qty:
                    stops_to_cancel.extend((o, True) for o in same_side_stops)
            else:
                stops_to_cancel.extend((o, True) for o in same_side_stops)

        if not stops_to_cancel:
            return _StopReleaseResult(ok=True, adjusted_qty=req_qty)

        cancel_ack_timeout = max(10.0, self.poll_interval_seconds * 3.0)
        canceled_ids: list[str] = []
        canceled_same_side = False
        same_side_delta_filled = 0.0
        same_side_fill_parts: list[tuple[float, float]] = []
        filled_stop_oid: str | None = None
        opposite_side_delta_filled = 0.0
        opposite_filled_stop_oid: str | None = None

        for stop_order, is_same_side in stops_to_cancel:
            oid = str(getattr(stop_order, "id", ""))
            if not oid:
                continue
            blackout_pre_cancel = self.resolve_blackout_state(
                now_utc=self._now(),
                observed_broker_symbols=(symbol,),
            )
            if blackout_pre_cancel.halted or symbol in blackout_pre_cancel.frozen_symbols:
                blk_err = (
                    f"{symbol}: BLACKOUT_PERIOD active before canceling blocking stop {oid} "
                    f"({blackout_pre_cancel.halt_reason or 'frozen'}); aborting release"
                )
                stop_avg_px = (
                    sum(q * p for q, p in same_side_fill_parts)
                    / sum(q for q, _ in same_side_fill_parts)
                    if same_side_fill_parts
                    else None
                )
                return _StopReleaseResult(
                    ok=False,
                    adjusted_qty=0.0,
                    canceled_stop_ids=tuple(canceled_ids),
                    stop_filled_qty=same_side_delta_filled,
                    stop_filled_avg_price=stop_avg_px,
                    filled_stop_broker_order_id=filled_stop_oid,
                    blocked_blackout=True,
                    error=blk_err,
                )

            pre_filled_qty = _req_float(getattr(stop_order, "filled_qty", 0.0))
            confirmed, term_order = self._cancel_and_confirm_with_order(
                oid, timeout_seconds=cancel_ack_timeout
            )
            if not confirmed:
                err_msg = (
                    f"{symbol}: failed to confirm cancel of blocking stop {oid} "
                    "before order submit"
                )
                logger.warning(
                    "alpaca_blocking_stop_cancel_timeout",
                    symbol=symbol,
                    stop_order_id=oid,
                )
                return _StopReleaseResult(
                    ok=False,
                    adjusted_qty=0.0,
                    canceled_stop_ids=tuple(canceled_ids),
                    error=err_msg,
                )
            canceled_ids.append(oid)
            if is_same_side:
                canceled_same_side = True

            post_filled_qty = (
                _req_float(getattr(term_order, "filled_qty", 0.0))
                if term_order is not None
                else pre_filled_qty
            )
            delta_filled = max(0.0, post_filled_qty - pre_filled_qty)
            if (
                term_order is not None
                and _enum_str(getattr(term_order, "status", "")) == "filled"
                and delta_filled <= 1e-9
            ):
                delta_filled = max(
                    0.0,
                    _req_float(getattr(term_order, "qty", 0.0)) - pre_filled_qty,
                )

            if delta_filled > 1e-9:
                if is_same_side:
                    same_side_delta_filled += delta_filled
                    filled_stop_oid = oid
                    f_px = _opt_float(getattr(term_order, "filled_avg_price", None))
                    if f_px is not None and f_px > 0.0:
                        same_side_fill_parts.append((delta_filled, f_px))
                else:
                    opposite_side_delta_filled += delta_filled
                    opposite_filled_stop_oid = oid

        if opposite_side_delta_filled > 1e-9:
            err_msg = (
                f"{symbol}: opposite-side protective stop filled "
                f"({opposite_side_delta_filled:.6g} shares) while releasing for order; "
                "aborting entry"
            )
            logger.warning(
                "alpaca_opposite_stop_filled_during_release",
                symbol=symbol,
                filled_qty=opposite_side_delta_filled,
            )
            return _StopReleaseResult(
                ok=False,
                adjusted_qty=0.0,
                canceled_stop_ids=tuple(canceled_ids),
                filled_stop_broker_order_id=opposite_filled_stop_oid,
                opposite_stop_filled=True,
                error=err_msg,
            )

        remaining = max(0.0, req_qty - same_side_delta_filled)
        if is_risk_reducing and (same_side_delta_filled > 1e-9 or canceled_same_side):
            post_pos = self.get_broker_positions().get(symbol)
            if post_pos is None:
                remaining = 0.0
            elif side == OrderSide.sell:
                remaining = min(remaining, max(0.0, float(post_pos["qty"])))
            else:
                remaining = min(remaining, max(0.0, -float(post_pos["qty"])))
        remaining = round(remaining, 6)

        if same_side_delta_filled > 1e-9:
            stop_avg_px = (
                sum(q * p for q, p in same_side_fill_parts)
                / sum(q for q, _ in same_side_fill_parts)
                if same_side_fill_parts
                else None
            )
            logger.info(
                "alpaca_blocking_stop_filled_during_release",
                symbol=symbol,
                side=side.value,
                stop_filled_qty=same_side_delta_filled,
                remaining_qty=remaining,
            )
            return _StopReleaseResult(
                ok=True,
                adjusted_qty=remaining,
                canceled_stop_ids=tuple(canceled_ids),
                stop_filled_qty=same_side_delta_filled,
                stop_filled_avg_price=stop_avg_px,
                filled_stop_broker_order_id=filled_stop_oid,
            )

        logger.info(
            "alpaca_released_blocking_stops",
            symbol=symbol,
            side=side.value,
            canceled_stop_ids=canceled_ids,
        )
        return _StopReleaseResult(
            ok=True,
            adjusted_qty=remaining,
            canceled_stop_ids=tuple(canceled_ids),
        )

    def sync_protective_stops(
        self,
        desired_stops: Mapping[str, float],
        *,
        session_date: str,
        run_id: str,
    ) -> StopSyncResult:
        """Synchronize resting broker-side protective stop orders with live positions.

        Cancels orphan/wrong-side stop orders, keeps existing stops that are at least as
        protective (never widening a stop), and submits missing or tightened stops.
        Frozen BLACKOUT_PERIOD symbols are left strictly untouched (zero submits, zero cancels).
        """
        validate_trading_mode(self.settings)
        now = self._now()
        desired_map = {k.strip().upper(): float(v) for k, v in desired_stops.items()}
        existing_db_positions = {p["symbol"]: p for p in self.db.get_live_positions()}
        positions = self.get_broker_positions()
        open_orders = self._fetch_open_orders()
        observed_symbols = self._collect_observed_symbols(positions, open_orders)
        blackout = self.resolve_blackout_state(
            now_utc=now,
            observed_broker_symbols=observed_symbols,
        )
        cancel_ack_timeout = max(10.0, self.poll_interval_seconds * 3.0)

        kept_stops: dict[str, str] = {}
        submitted_stops: dict[str, str] = {}
        software_stops: dict[str, float] = {}
        canceled_orphans: list[str] = []
        canceled_stale: list[str] = []
        untouched_blackout_positions: list[str] = []
        untouched_blackout_orders: list[str] = []
        warnings: list[str] = []
        errors: list[str] = []
        cancel_failed_symbols: set[str] = set()

        def _record_stop_cancel_error(stop_sym: str, stop_id: str, msg: str) -> None:
            errors.append(msg)
            logger.error(
                "alpaca_stop_cancel_failed",
                symbol=stop_sym,
                stop_order_id=stop_id,
                error=msg,
            )

        frozen_stops_by_symbol: dict[str, list[Any]] = {}
        valid_stops_by_symbol: dict[str, list[Any]] = {}
        for order in open_orders:
            sym = str(getattr(order, "symbol", "")).strip().upper()
            oid = str(getattr(order, "id", ""))
            otype = _enum_str(getattr(order, "order_type", None) or getattr(order, "type", None))

            if blackout.halted or sym in blackout.frozen_symbols:
                if oid and oid not in untouched_blackout_orders:
                    untouched_blackout_orders.append(oid)
                if otype in {"stop", "stop_limit"}:
                    frozen_stops_by_symbol.setdefault(sym, []).append(order)
                continue

            if otype not in {"stop", "stop_limit"}:
                continue
            oside = _enum_str(getattr(order, "side", ""))
            pos = positions.get(sym)
            if pos is None:
                if oid:
                    if self._cancel_and_confirm(oid, timeout_seconds=cancel_ack_timeout):
                        canceled_orphans.append(oid)
                    else:
                        _record_stop_cancel_error(
                            sym, oid, f"{sym}: failed to confirm cancel of orphan stop {oid}"
                        )
                continue
            expected_side = "sell" if pos["qty"] > 0.0 else "buy"
            if oside != expected_side:
                if oid:
                    if self._cancel_and_confirm(oid, timeout_seconds=cancel_ack_timeout):
                        canceled_orphans.append(oid)
                    else:
                        _record_stop_cancel_error(
                            sym, oid, f"{sym}: failed to confirm cancel of wrong-side stop {oid}"
                        )
                        cancel_failed_symbols.add(sym)
                continue
            valid_stops_by_symbol.setdefault(sym, []).append(order)

        live_pos_rows: list[dict[str, Any]] = []
        if blackout.halted:
            warnings.append(
                f"BLACKOUT_PERIOD halt active ({blackout.halt_reason}); all protective stop operations skipped"
            )

        for sym, pos in sorted(positions.items()):
            signed_qty = pos["qty"]
            if blackout.halted or sym in blackout.frozen_symbols:
                untouched_blackout_positions.append(sym)
                existing_frozen_stops = frozen_stops_by_symbol.get(sym, [])
                expected_side = "sell" if signed_qty > 0.0 else "buy"
                matching_frozen = [
                    o for o in existing_frozen_stops if _enum_str(getattr(o, "side", "")) == expected_side
                ]
                chosen_frozen = matching_frozen[0] if matching_frozen else (
                    existing_frozen_stops[0] if existing_frozen_stops else None
                )
                active_id = str(getattr(chosen_frozen, "id", "")) if chosen_frozen is not None else None
                active_px = (
                    _opt_float(getattr(chosen_frozen, "stop_price", None))
                    if chosen_frozen is not None
                    else None
                )
                if active_id:
                    kept_stops[sym] = active_id
                else:
                    _, frozen_sw_frac = self._split_hybrid_stop_quantities(signed_qty)
                    prev_frozen = existing_db_positions.get(sym)
                    prev_frozen_fills = (
                        _has_symbol_recent_fills(
                            self.db,
                            sym,
                            str(prev_frozen["updated_at"]) if prev_frozen else None,
                        )
                        if prev_frozen is not None
                        else False
                    )
                    prev_frozen_px = _same_side_db_stop_price(
                        prev_frozen,
                        signed_qty,
                        broker_avg_entry=pos["avg_entry_price"],
                        has_recent_fills=prev_frozen_fills,
                    )
                    if prev_frozen_px is not None and (
                        (
                            prev_frozen is not None
                            and prev_frozen.get("stop_order_id") == SOFTWARE_STOP_ORDER_ID
                        )
                        or (
                            math.floor(abs(signed_qty) + 1e-9) <= 0
                            and frozen_sw_frac > 0.0
                        )
                    ):
                        active_id = SOFTWARE_STOP_ORDER_ID
                        active_px = prev_frozen_px
                if not blackout.halted:
                    warnings.append(
                        f"{sym}: frozen by BLACKOUT_PERIOD; resting orders left untouched"
                    )
                fr_whole_qty, fr_sw_qty = self._split_hybrid_stop_quantities(signed_qty)
                live_pos_rows.append(
                    {
                        "symbol": sym,
                        "qty": signed_qty,
                        "avg_entry_price": pos["avg_entry_price"],
                        "market_price": pos["market_price"],
                        "unrealized_pnl": pos["unrealized_pnl"],
                        "stop_order_id": active_id or None,
                        "broker_stop_order_id": (
                            active_id
                            if active_id and active_id != SOFTWARE_STOP_ORDER_ID
                            else None
                        ),
                        "broker_stop_qty": (
                            fr_whole_qty
                            if active_id and active_id != SOFTWARE_STOP_ORDER_ID
                            else 0.0
                        ),
                        "software_stop_qty": fr_sw_qty,
                        "stop_price": active_px,
                        "stop_basis_qty": signed_qty if active_px is not None else None,
                        "stop_basis_avg_entry": (
                            pos["avg_entry_price"] if active_px is not None else None
                        ),
                        "updated_at": now,
                    }
                )
                continue
            is_long = signed_qty > 0.0
            protective_side = OrderSide.sell if is_long else OrderSide.buy
            _, software_frac_qty = self._split_hybrid_stop_quantities(signed_qty)
            target_qty, tif = self._resolve_stop_qty_and_tif(sym, signed_qty, warnings)
            desired_px = desired_map.get(sym)
            existing_list = valid_stops_by_symbol.get(sym, [])
            db_pos = existing_db_positions.get(sym)
            has_recent_fills = (
                _has_symbol_recent_fills(
                    self.db,
                    sym,
                    str(db_pos["updated_at"]) if db_pos else None,
                )
                if db_pos is not None
                else False
            )
            split_ratio = _detect_corporate_action_split_ratio(
                db_pos,
                signed_qty,
                pos["avg_entry_price"],
                has_recent_fills=has_recent_fills,
            )
            if split_ratio is not None:
                logger.warning(
                    "alpaca_corporate_action_split_detected",
                    symbol=sym,
                    split_ratio=split_ratio,
                    broker_qty=signed_qty,
                    broker_avg_entry=pos["avg_entry_price"],
                )

            if target_qty <= 0.0 and software_frac_qty > 0.0:
                for cand in existing_list:
                    cand_id = str(getattr(cand, "id", ""))
                    if cand_id:
                        if self._cancel_and_confirm(
                            cand_id, timeout_seconds=cancel_ack_timeout
                        ):
                            canceled_stale.append(cand_id)
                        else:
                            _record_stop_cancel_error(
                                sym,
                                cand_id,
                                f"{sym}: failed to confirm cancel of stray stop {cand_id}",
                            )
                prev_db_stop = _same_side_db_stop_price(
                    db_pos,
                    signed_qty,
                    broker_avg_entry=pos["avg_entry_price"],
                    has_recent_fills=has_recent_fills,
                )
                if desired_px is not None and desired_px > 0.0:
                    if prev_db_stop is not None:
                        raw_stop = max(prev_db_stop, float(desired_px))
                    else:
                        raw_stop = float(desired_px)
                elif prev_db_stop is not None:
                    raw_stop = prev_db_stop
                else:
                    ref = pos["market_price"] if pos["market_price"] > 0 else pos["avg_entry_price"]
                    raw_stop = ref * 0.90
                    warnings.append(
                        f"{sym}: missing desired stop price; synthesized conservative fallback software stop {raw_stop:.2f}"
                    )
                rounded_sw_stop = max(0.01, round(raw_stop, 2))
                software_stops[sym] = rounded_sw_stop
                live_pos_rows.append(
                    {
                        "symbol": sym,
                        "qty": signed_qty,
                        "avg_entry_price": pos["avg_entry_price"],
                        "market_price": pos["market_price"],
                        "unrealized_pnl": pos["unrealized_pnl"],
                        "stop_order_id": SOFTWARE_STOP_ORDER_ID,
                        "broker_stop_order_id": None,
                        "broker_stop_qty": 0.0,
                        "software_stop_qty": software_frac_qty,
                        "stop_price": rounded_sw_stop,
                        "stop_basis_qty": signed_qty,
                        "stop_basis_avg_entry": pos["avg_entry_price"],
                        "updated_at": now,
                    }
                )
                continue

            if target_qty <= 0.0:
                for cand in existing_list:
                    cand_id = str(getattr(cand, "id", ""))
                    if cand_id and self._cancel_and_confirm(
                        cand_id, timeout_seconds=cancel_ack_timeout
                    ):
                        canceled_stale.append(cand_id)
                live_pos_rows.append(
                    {
                        "symbol": sym,
                        "qty": signed_qty,
                        "avg_entry_price": pos["avg_entry_price"],
                        "market_price": pos["market_price"],
                        "unrealized_pnl": pos["unrealized_pnl"],
                        "stop_order_id": None,
                        "broker_stop_order_id": None,
                        "broker_stop_qty": 0.0,
                        "software_stop_qty": 0.0,
                        "stop_price": None,
                        "stop_basis_qty": None,
                        "stop_basis_avg_entry": None,
                        "updated_at": now,
                    }
                )
                continue

            matched_order: Any | None = None
            for cand in existing_list:
                cand_qty = _open_order_remaining_qty(cand)
                cand_stop = _opt_float(getattr(cand, "stop_price", None))
                if cand_stop is None or cand_stop <= 0.0:
                    continue
                if abs(cand_qty - target_qty) > 1e-6:
                    continue
                if desired_px is None or self._is_stop_at_least_as_protective(
                    is_long=is_long,
                    existing_stop=cand_stop,
                    desired_stop=desired_px,
                ):
                    if matched_order is None:
                        matched_order = cand
                    else:
                        # Keep the tighter of two matching stops, cancel duplicate
                        matched_stop = _req_float(getattr(matched_order, "stop_price", 0.0))
                        cand_is_tighter = (
                            cand_stop > matched_stop if is_long else cand_stop < matched_stop
                        )
                        if cand_is_tighter:
                            stale_id = str(getattr(matched_order, "id", ""))
                            if stale_id:
                                if self._cancel_and_confirm(
                                    stale_id, timeout_seconds=cancel_ack_timeout
                                ):
                                    canceled_stale.append(stale_id)
                                else:
                                    _record_stop_cancel_error(
                                        sym,
                                        stale_id,
                                        f"{sym}: failed to confirm cancel of duplicate stop {stale_id}",
                                    )
                            matched_order = cand
                        else:
                            cand_id = str(getattr(cand, "id", ""))
                            if cand_id:
                                if self._cancel_and_confirm(
                                    cand_id, timeout_seconds=cancel_ack_timeout
                                ):
                                    canceled_stale.append(cand_id)
                                else:
                                    _record_stop_cancel_error(
                                        sym,
                                        cand_id,
                                        f"{sym}: failed to confirm cancel of duplicate stop {cand_id}",
                                    )

            prev_db_stop = _same_side_db_stop_price(
                db_pos,
                signed_qty,
                broker_avg_entry=pos["avg_entry_price"],
                has_recent_fills=has_recent_fills,
            )
            if desired_px is None:
                ref = pos["market_price"] if pos["market_price"] > 0 else pos["avg_entry_price"]
                raw_stop_cand = ref * (0.90 if is_long else 1.10)
            else:
                raw_stop_cand = desired_px
            if prev_db_stop is not None:
                raw_stop_cand = (
                    max(prev_db_stop, raw_stop_cand)
                    if is_long
                    else min(prev_db_stop, raw_stop_cand)
                )
            rounded_stop_cand = max(0.01, round(raw_stop_cand, 2))
            leg_tag_cand = hashlib.sha1(
                f"{run_id}:{rounded_stop_cand:.2f}:{target_qty:.6f}".encode()
            ).hexdigest()[:6]

            # Attempt atomic replace_order_by_id when tightening 1 existing same-qty stop
            replaced_order: Any | None = None
            replaced_cid: str | None = None
            if (
                matched_order is None
                and len(existing_list) == 1
                and abs(_open_order_remaining_qty(existing_list[0]) - target_qty) <= 1e-6
                and hasattr(self.trading_client, "replace_order_by_id")
            ):
                rep_target_id = str(getattr(existing_list[0], "id", ""))
                if rep_target_id:
                    rep_cid = build_client_order_id(
                        session_date,
                        "stop",
                        sym,
                        protective_side,
                        leg=f"stp{leg_tag_cand}",
                    )
                    if abs(target_qty - round(target_qty)) < 1e-6:
                        try:
                            req_qty_rep = int(round(target_qty))
                            replaced_order = self._call_with_retry(
                                functools.partial(
                                    self.trading_client.replace_order_by_id,
                                    rep_target_id,
                                    ReplaceOrderRequest(
                                        qty=req_qty_rep,
                                        stop_price=rounded_stop_cand,
                                        client_order_id=rep_cid,
                                    ),
                                )
                            )
                            replaced_cid = rep_cid
                        except Exception as exc:  # noqa: BLE001 - fall back cleanly to cancel + submit
                            logger.debug(
                                "alpaca_stop_replace_fallback",
                                symbol=sym,
                                order_id=rep_target_id,
                                error=str(exc),
                            )
                            replaced_order = None
                            replaced_cid = None

            # Cancel any existing stop orders that didn't qualify (confirm terminal first!)
            for cand in existing_list:
                if matched_order is not None and cand is matched_order:
                    continue
                if replaced_order is not None and cand is existing_list[0]:
                    continue
                cand_id = str(getattr(cand, "id", ""))
                if not cand_id or cand_id in canceled_stale:
                    continue
                if self._cancel_and_confirm(cand_id, timeout_seconds=cancel_ack_timeout):
                    canceled_stale.append(cand_id)
                else:
                    cancel_failed_symbols.add(sym)
                    _record_stop_cancel_error(
                        sym,
                        cand_id,
                        f"{sym}: failed to confirm cancel of stale stop {cand_id}; aborting replacement",
                    )

            active_stop_id: str | None = None
            active_stop_px: float | None = None

            if matched_order is not None:
                active_stop_id = str(getattr(matched_order, "id", ""))
                active_stop_px = _opt_float(getattr(matched_order, "stop_price", None))
                kept_stops[sym] = active_stop_id
            elif replaced_order is not None and replaced_cid is not None:
                active_stop_id = str(getattr(replaced_order, "id", ""))
                active_stop_px = _opt_float(getattr(replaced_order, "stop_price", rounded_stop_cand))
                ref_px = (
                    pos["market_price"]
                    if pos["market_price"] > 0
                    else pos["avg_entry_price"]
                ) or rounded_stop_cand
                stop_bid, stop_status, _, _, _ = self._persist_broker_order(
                    replaced_order,
                    client_order_id=replaced_cid,
                    run_id=run_id,
                    symbol=sym,
                    side=protective_side,
                    order_type="stop",
                    qty=target_qty,
                    reference_price=ref_px,
                    is_risk_reducing=True,
                    stop_price=rounded_stop_cand,
                )
                active_stop_id = stop_bid or active_stop_id
                if active_stop_id:
                    submitted_stops[sym] = active_stop_id
            elif sym in cancel_failed_symbols:
                # Stale/wrong-side stop did not confirm cancel; skip replacement to prevent collision
                pass
            else:
                if desired_px is None:
                    ref = pos["market_price"] if pos["market_price"] > 0 else pos["avg_entry_price"]
                    raw_stop = ref * (0.90 if is_long else 1.10)
                    warnings.append(
                        f"{sym}: missing desired stop price; synthesized conservative fallback stop {raw_stop:.2f}"
                    )
                else:
                    raw_stop = desired_px
                if prev_db_stop is not None:
                    raw_stop = (
                        max(prev_db_stop, raw_stop) if is_long else min(prev_db_stop, raw_stop)
                    )
                rounded_stop = max(0.01, round(raw_stop, 2))
                leg_tag = hashlib.sha1(
                    f"{run_id}:{rounded_stop:.2f}:{target_qty:.6f}".encode()
                ).hexdigest()[:6]

                # HIGH #4: Never adopt a terminal order; disambiguate client_order_id if prior
                # order with same id is already terminal.
                chosen_stop_cid: str | None = None
                sub_stop: Any | None = None
                for attempt in range(20):
                    leg_name = f"stp{leg_tag}" if attempt == 0 else f"stp{leg_tag}s{attempt}"
                    cand_cid = build_client_order_id(
                        session_date,
                        "stop",
                        sym,
                        protective_side,
                        leg=leg_name,
                    )
                    existing_stop_order = self._fetch_order_by_client_id(cand_cid)
                    if existing_stop_order is not None:
                        existing_status = _enum_str(getattr(existing_stop_order, "status", ""))
                        if existing_status in _OPEN_ORDER_STATUSES:
                            chosen_stop_cid = cand_cid
                            sub_stop = existing_stop_order
                            break
                        continue
                    chosen_stop_cid = cand_cid
                    break

                if chosen_stop_cid is None:
                    errors.append(
                        f"{sym}: exhausted client_order_id disambiguation attempts for stop order"
                    )
                else:
                    try:
                        if sub_stop is None:
                            stop_req = StopOrderRequest(
                                symbol=sym,
                                qty=target_qty,
                                side=_to_alpaca_side(protective_side),
                                time_in_force=tif,
                                stop_price=rounded_stop,
                                client_order_id=chosen_stop_cid,
                            )
                            sub_stop = self._call_with_retry(
                                functools.partial(self.trading_client.submit_order, stop_req)
                            )
                        active_stop_id = str(getattr(sub_stop, "id", ""))
                        active_stop_px = _opt_float(getattr(sub_stop, "stop_price", rounded_stop))
                        ref_px = (
                            pos["market_price"]
                            if pos["market_price"] > 0
                            else pos["avg_entry_price"]
                        ) or rounded_stop
                        stop_bid, stop_status, stop_f_qty, _, _ = self._persist_broker_order(
                            sub_stop,
                            client_order_id=chosen_stop_cid,
                            run_id=run_id,
                            symbol=sym,
                            side=protective_side,
                            order_type="stop",
                            qty=target_qty,
                            reference_price=ref_px,
                            is_risk_reducing=True,
                            stop_price=rounded_stop,
                        )
                        if _is_order_terminal_failure(stop_status, stop_f_qty, target_qty):
                            err = (
                                f"{sym}: {tif.value.upper()} stop order {chosen_stop_cid} ended in "
                                f"{stop_status} (filled={stop_f_qty:.6g}/{target_qty:.6g})"
                            )
                            self._persist_broker_order(
                                sub_stop,
                                client_order_id=chosen_stop_cid,
                                run_id=run_id,
                                symbol=sym,
                                side=protective_side,
                                order_type="stop",
                                qty=target_qty,
                                reference_price=ref_px,
                                is_risk_reducing=True,
                                stop_price=rounded_stop,
                                error_message=err,
                            )
                            self._log_order_failure(
                                symbol=sym,
                                side=protective_side,
                                client_order_id=chosen_stop_cid,
                                status=stop_status,
                                requested_qty=target_qty,
                                filled_qty=stop_f_qty,
                                is_risk_reducing=True,
                                error=err,
                                event="alpaca_stop_submit_failed",
                            )
                            errors.append(err)
                            active_stop_id = None
                            active_stop_px = None
                        else:
                            active_stop_id = stop_bid or active_stop_id
                            submitted_stops[sym] = active_stop_id
                    except Exception as exc:  # noqa: BLE001 - record per-symbol stop failure without aborting batch
                        err = f"{sym}: failed to submit {tif.value.upper()} stop order: {exc}"
                        errors.append(err)
                        ref_px_err = (
                            pos["market_price"]
                            if pos["market_price"] > 0
                            else pos["avg_entry_price"]
                        ) or rounded_stop
                        err_now = self._now()
                        self.db.upsert_live_order(
                            client_order_id=chosen_stop_cid,
                            run_id=run_id,
                            symbol=sym,
                            side=protective_side.value,
                            order_type="stop",
                            qty=target_qty,
                            stop_price=rounded_stop,
                            status="error",
                            filled_qty=0.0,
                            reference_price=ref_px_err,
                            is_risk_reducing=True,
                            error_message=err,
                            submitted_at=err_now,
                            updated_at=err_now,
                        )
                        logger.error(
                            "alpaca_stop_submit_failed",
                            symbol=sym,
                            client_order_id=chosen_stop_cid,
                            error=str(exc),
                        )

            persisted_stop_px = active_stop_px
            if persisted_stop_px is None or persisted_stop_px <= 0.0:
                stop_candidates: list[float] = []
                if desired_px is not None and math.isfinite(desired_px) and desired_px > 0.0:
                    stop_candidates.append(float(desired_px))
                if prev_db_stop is not None:
                    stop_candidates.append(prev_db_stop)
                if stop_candidates:
                    persisted_stop_px = max(stop_candidates) if is_long else min(stop_candidates)
            if (
                persisted_stop_px is not None
                and math.isfinite(float(persisted_stop_px))
                and float(persisted_stop_px) > 0.0
            ):
                persisted_stop_px = max(0.01, round(float(persisted_stop_px), 2))
            else:
                persisted_stop_px = None

            if software_frac_qty > 0.0 and persisted_stop_px is not None:
                software_stops[sym] = persisted_stop_px

            live_pos_rows.append(
                {
                    "symbol": sym,
                    "qty": signed_qty,
                    "avg_entry_price": pos["avg_entry_price"],
                    "market_price": pos["market_price"],
                    "unrealized_pnl": pos["unrealized_pnl"],
                    "stop_order_id": active_stop_id,
                    "broker_stop_order_id": active_stop_id,
                    "broker_stop_qty": target_qty if active_stop_id else 0.0,
                    "software_stop_qty": software_frac_qty,
                    "stop_price": persisted_stop_px,
                    "stop_basis_qty": signed_qty if persisted_stop_px is not None else None,
                    "stop_basis_avg_entry": (
                        pos["avg_entry_price"] if persisted_stop_px is not None else None
                    ),
                    "updated_at": now,
                }
            )

        self.db.replace_live_positions(live_pos_rows, skip_if_unchanged=True)
        if errors:
            logger.error(
                "alpaca_stop_sync_failed",
                run_id=run_id,
                session_date=session_date,
                error_count=len(errors),
                errors=errors[:10],
            )
        return StopSyncResult(
            session_date=session_date,
            run_id=run_id,
            kept_stops=kept_stops,
            submitted_stops=submitted_stops,
            software_stops=software_stops,
            canceled_orphans=canceled_orphans,
            canceled_stale=canceled_stale,
            untouched_blackout_positions=sorted(untouched_blackout_positions),
            untouched_blackout_orders=sorted(untouched_blackout_orders),
            warnings=warnings,
            errors=errors,
        )

    def reconcile_with_broker(
        self,
        desired_stops: Mapping[str, float] | None = None,
        *,
        daemon_name: str = "agy-trader",
        repair_missing_stops: bool = True,
        fallback_stop_pct: float = 0.10,
        record_if_clean: bool = False,
    ) -> ReconciliationResult:
        """Diff broker ground truth against SQLite, update open orders, and repair stops."""
        validate_trading_mode(self.settings)
        now = self._now()
        broker_positions = self.get_broker_positions()
        db_positions = {p["symbol"]: p for p in self.db.get_live_positions()}
        open_orders = self._fetch_open_orders()
        observed_symbols = self._collect_observed_symbols(broker_positions, open_orders)
        blackout = self.resolve_blackout_state(
            now_utc=now,
            observed_broker_symbols=observed_symbols,
        )

        untouched_blackout_positions = (
            sorted(broker_positions.keys())
            if blackout.halted
            else sorted(sym for sym in broker_positions if sym in blackout.frozen_symbols)
        )
        untouched_blackout_orders = sorted(
            {
                str(getattr(order, "id", ""))
                for order in open_orders
                if getattr(order, "id", None)
                and (
                    blackout.halted
                    or str(getattr(order, "symbol", "")).strip().upper() in blackout.frozen_symbols
                )
            }
        )

        # 1. Diff positions between SQLite and broker ground truth (including split detection)
        position_diffs: list[dict[str, Any]] = []
        split_adjusted_symbols: list[str] = []
        split_ratios_by_sym: dict[str, float] = {}
        all_syms = sorted(set(broker_positions) | set(db_positions))
        for sym in all_syms:
            b_pos = broker_positions.get(sym)
            d_pos = db_positions.get(sym)
            if b_pos is None and d_pos is not None:
                position_diffs.append(
                    {"symbol": sym, "kind": "closed_on_broker", "db_qty": d_pos["qty"], "broker_qty": 0.0}
                )
            elif b_pos is not None and d_pos is None:
                position_diffs.append(
                    {"symbol": sym, "kind": "opened_on_broker", "db_qty": 0.0, "broker_qty": b_pos["qty"]}
                )
            elif b_pos is not None and d_pos is not None and abs(b_pos["qty"] - d_pos["qty"]) > 1e-6:
                has_fills = _has_symbol_recent_fills(self.db, sym, str(d_pos.get("updated_at") or ""))
                split_ratio = _detect_corporate_action_split_ratio(
                    d_pos,
                    b_pos["qty"],
                    b_pos["avg_entry_price"],
                    has_recent_fills=has_fills,
                )
                if split_ratio is not None:
                    split_adjusted_symbols.append(sym)
                    split_ratios_by_sym[sym] = split_ratio
                    position_diffs.append(
                        {
                            "symbol": sym,
                            "kind": "corporate_action_split",
                            "split_ratio": round(split_ratio, 6),
                            "db_qty": d_pos["qty"],
                            "broker_qty": b_pos["qty"],
                        }
                    )
                else:
                    position_diffs.append(
                        {
                            "symbol": sym,
                            "kind": "qty_mismatch",
                            "db_qty": d_pos["qty"],
                            "broker_qty": b_pos["qty"],
                        }
                    )

        # 2. Update any open live_orders statuses from broker
        updated_orders: list[str] = []
        failed_orders: list[str] = []
        open_by_cid = {
            str(getattr(o, "client_order_id", "")): o
            for o in open_orders
            if getattr(o, "client_order_id", None)
        }
        for db_ord in self.db.get_open_live_orders():
            cid = db_ord["client_order_id"]
            broker_ord = open_by_cid.get(cid)
            if broker_ord is None:
                broker_ord = self._fetch_order_by_client_id(cid)
            if broker_ord is None:
                continue
            new_status = _enum_str(getattr(broker_ord, "status", ""))
            new_fqty = _req_float(getattr(broker_ord, "filled_qty", 0.0))
            new_fpx = _opt_float(getattr(broker_ord, "filled_avg_price", None))
            if (
                new_status != db_ord["status"]
                or abs(new_fqty - float(db_ord["filled_qty"])) > 1e-6
                or new_fpx != db_ord["filled_avg_price"]
            ):
                side = OrderSide(db_ord["side"])
                otype = str(db_ord["order_type"])
                req_qty = float(db_ord["qty"])
                recon_err: str | None = None
                is_hard_reject = new_status in {"rejected", "suspended", "replaced"}
                is_unfilled_cancel = False
                if (
                    not is_hard_reject
                    and new_status in {"canceled", "expired", "done_for_day"}
                    and otype.lower() != "stop"
                    and new_fqty < req_qty - 1e-6
                ):
                    intent = self.db.get_execution_intent_by_limit_cid(cid)
                    paired_mkt_cid: str | None = (
                        str(intent["fallback_client_order_id"])
                        if intent is not None and intent.get("fallback_client_order_id")
                        else None
                    )
                    if paired_mkt_cid is None:
                        if ":p1m" in cid:
                            paired_mkt_cid = cid.replace(":p1m", ":p1k", 1)
                        elif ":p2m" in cid:
                            paired_mkt_cid = cid.replace(":p2m", ":p2k", 1)
                    paired_mkt = (
                        self.db.get_live_order(paired_mkt_cid)
                        if paired_mkt_cid is not None
                        else None
                    )
                    is_unfilled_cancel = paired_mkt is None

                if is_hard_reject or is_unfilled_cancel:
                    recon_err = (
                        f"{db_ord['symbol']}: open {otype} order {cid} transitioned to "
                        f"{new_status} (filled={new_fqty:.6g}/{req_qty:.6g})"
                    )
                    failed_orders.append(recon_err)
                    self._log_order_failure(
                        symbol=str(db_ord["symbol"]),
                        side=side,
                        client_order_id=cid,
                        status=new_status,
                        requested_qty=req_qty,
                        filled_qty=new_fqty,
                        is_risk_reducing=bool(db_ord["is_risk_reducing"]),
                        error=recon_err,
                        event="alpaca_reconciled_order_failed",
                    )

                self._persist_broker_order(
                    broker_ord,
                    client_order_id=cid,
                    run_id=str(db_ord["run_id"]),
                    symbol=str(db_ord["symbol"]),
                    side=side,
                    order_type=otype,
                    qty=req_qty,
                    reference_price=float(db_ord["reference_price"]),
                    is_risk_reducing=bool(db_ord["is_risk_reducing"]),
                    error_message=recon_err,
                )
                updated_orders.append(cid)

        # 3. Inspect resting stops for missing, under-sized, orphan, wrong-side, or duplicate stops
        same_side_stops: dict[str, list[Any]] = {}
        orphan_stop_symbols: list[str] = []
        wrong_side_stop_symbols: list[str] = []
        for order in open_orders:
            otype = _enum_str(getattr(order, "order_type", None) or getattr(order, "type", None))
            if otype not in {"stop", "stop_limit"}:
                continue
            sym = str(getattr(order, "symbol", "")).strip().upper()
            pos = broker_positions.get(sym)
            if pos is None:
                orphan_stop_symbols.append(sym)
                continue
            expected_side = "sell" if pos["qty"] > 0.0 else "buy"
            if _enum_str(getattr(order, "side", "")) != expected_side:
                wrong_side_stop_symbols.append(sym)
                continue
            same_side_stops.setdefault(sym, []).append(order)

        missing_stop_symbols: list[str] = []
        undersized_stop_symbols: list[str] = []
        duplicate_stop_symbols: list[str] = []
        resting_stops: dict[str, Any] = {}
        for sym, pos in sorted(broker_positions.items()):
            target_qty, software_frac_qty = self._split_hybrid_stop_quantities(pos["qty"])
            d_pos = db_positions.get(sym)
            has_fills = (
                _has_symbol_recent_fills(self.db, sym, str(d_pos.get("updated_at") or ""))
                if d_pos is not None
                else False
            )
            if target_qty <= 0.0 and software_frac_qty > 0.0:
                sym_stops = same_side_stops.get(sym, [])
                if sym_stops:
                    undersized_stop_symbols.append(sym)
                    resting_stops[sym] = sym_stops[0]
                if (
                    _same_side_db_stop_price(
                        d_pos,
                        pos["qty"],
                        broker_avg_entry=pos["avg_entry_price"],
                        has_recent_fills=has_fills,
                    )
                    is None
                ):
                    missing_stop_symbols.append(sym)
                continue
            if target_qty <= 0.0:
                continue
            sym_stops = same_side_stops.get(sym, [])
            if not sym_stops:
                missing_stop_symbols.append(sym)
                continue
            if len(sym_stops) > 1:
                duplicate_stop_symbols.append(sym)
            matching_qty_stops = [
                s
                for s in sym_stops
                if abs(_open_order_remaining_qty(s) - target_qty) <= 1e-6
            ]
            if not matching_qty_stops:
                undersized_stop_symbols.append(sym)
                resting_stops[sym] = sym_stops[0]
            else:
                resting_stops[sym] = matching_qty_stops[0]

        # 4. Sync/repair protective stops or overwrite live_positions with broker ground truth
        stop_sync_result: StopSyncResult | None = None
        session_date = now.astimezone(_NY_TZ).date().isoformat()
        run_id = f"reconcile-{now.strftime('%Y%m%dT%H%M%SZ')}"
        non_frozen_missing = [
            sym
            for sym in missing_stop_symbols
            if not blackout.halted and sym not in blackout.frozen_symbols
        ]
        non_frozen_undersized = [
            sym
            for sym in undersized_stop_symbols
            if not blackout.halted and sym not in blackout.frozen_symbols
        ]
        non_frozen_anomalies = any(
            not blackout.halted and sym not in blackout.frozen_symbols
            for sym in (
                orphan_stop_symbols
                + wrong_side_stop_symbols
                + undersized_stop_symbols
                + duplicate_stop_symbols
            )
        )
        if desired_stops is not None:
            stop_sync_result = self.sync_protective_stops(
                desired_stops, session_date=session_date, run_id=run_id
            )
        elif (
            repair_missing_stops
            and not blackout.halted
            and (non_frozen_missing or non_frozen_anomalies)
        ):
            repair_stops: dict[str, float] = {}
            for sym in non_frozen_missing + non_frozen_undersized:
                existing_sym_stops = same_side_stops.get(sym, [])
                existing_stop_px = (
                    _opt_float(getattr(existing_sym_stops[0], "stop_price", None))
                    if existing_sym_stops
                    else None
                )
                if existing_stop_px is not None and existing_stop_px > 0.0:
                    repair_stops[sym] = existing_stop_px
                    continue
                pos = broker_positions[sym]
                d_pos = db_positions.get(sym)
                has_fills = (
                    _has_symbol_recent_fills(self.db, sym, str(d_pos.get("updated_at") or ""))
                    if d_pos is not None
                    else False
                )
                same_side_prev_px = _same_side_db_stop_price(
                    d_pos,
                    pos["qty"],
                    broker_avg_entry=pos["avg_entry_price"],
                    has_recent_fills=has_fills,
                )
                if same_side_prev_px is not None:
                    repair_stops[sym] = same_side_prev_px
                    continue
                ref = pos["market_price"] if pos["market_price"] > 0 else pos["avg_entry_price"]
                if ref > 0.0:
                    mult = (
                        (1.0 - fallback_stop_pct)
                        if pos["qty"] > 0.0
                        else (1.0 + fallback_stop_pct)
                    )
                    repair_stops[sym] = max(0.01, round(ref * mult, 2))
            stop_sync_result = self.sync_protective_stops(
                repair_stops, session_date=session_date, run_id=run_id
            )

        if stop_sync_result is None:
            live_pos_rows = []
            for sym, pos in sorted(broker_positions.items()):
                target_qty, software_frac_qty = self._split_hybrid_stop_quantities(pos["qty"])
                d_pos = db_positions.get(sym)
                has_fills = (
                    _has_symbol_recent_fills(self.db, sym, str(d_pos.get("updated_at") or ""))
                    if d_pos is not None
                    else False
                )
                row_stop_id: str | None = None
                row_stop_px: float | None = None
                row_broker_stop_id: str | None = None
                row_broker_stop_qty: float = 0.0
                if sym in resting_stops:
                    row_stop_id = str(getattr(resting_stops[sym], "id", "")) or None
                    row_stop_px = _opt_float(getattr(resting_stops[sym], "stop_price", None))
                    row_broker_stop_id = row_stop_id
                    row_broker_stop_qty = target_qty if row_broker_stop_id else 0.0
                else:
                    same_side_px = _same_side_db_stop_price(
                        d_pos,
                        pos["qty"],
                        broker_avg_entry=pos["avg_entry_price"],
                        has_recent_fills=has_fills,
                    )
                    is_frozen = blackout.halted or sym in blackout.frozen_symbols
                    if same_side_px is not None and (
                        (not is_frozen and target_qty <= 0.0 and software_frac_qty > 0.0)
                        or (
                            is_frozen
                            and (
                                (
                                    d_pos is not None
                                    and d_pos.get("stop_order_id") == SOFTWARE_STOP_ORDER_ID
                                )
                                or (target_qty <= 0.0 and software_frac_qty > 0.0)
                            )
                        )
                    ):
                        row_stop_id = SOFTWARE_STOP_ORDER_ID
                        row_stop_px = same_side_px
                live_pos_rows.append(
                    {
                        "symbol": sym,
                        "qty": pos["qty"],
                        "avg_entry_price": pos["avg_entry_price"],
                        "market_price": pos["market_price"],
                        "unrealized_pnl": pos["unrealized_pnl"],
                        "stop_order_id": row_stop_id,
                        "broker_stop_order_id": row_broker_stop_id,
                        "broker_stop_qty": row_broker_stop_qty,
                        "software_stop_qty": software_frac_qty,
                        "stop_price": row_stop_px,
                        "stop_basis_qty": pos["qty"] if row_stop_px is not None else None,
                        "stop_basis_avg_entry": (
                            pos["avg_entry_price"] if row_stop_px is not None else None
                        ),
                        "updated_at": now,
                    }
                )
            self.db.replace_live_positions(live_pos_rows, skip_if_unchanged=True)

        has_changes = bool(
            position_diffs
            or updated_orders
            or failed_orders
            or non_frozen_missing
            or non_frozen_anomalies
            or (
                stop_sync_result is not None
                and (
                    stop_sync_result.submitted_stops
                    or stop_sync_result.canceled_orphans
                    or stop_sync_result.canceled_stale
                    or stop_sync_result.errors
                )
            )
        )
        if has_changes or record_if_clean:
            self.db.record_daemon_event(
                daemon_name=daemon_name,
                event_type="reconcile",
                details={
                    "broker_positions_count": len(broker_positions),
                    "db_positions_count": len(db_positions),
                    "position_diffs": position_diffs,
                    "updated_orders": updated_orders,
                    "failed_orders": failed_orders,
                    "missing_stop_symbols": missing_stop_symbols,
                    "undersized_stop_symbols": sorted(set(undersized_stop_symbols)),
                    "orphan_stop_symbols": sorted(set(orphan_stop_symbols)),
                    "wrong_side_stop_symbols": sorted(set(wrong_side_stop_symbols)),
                    "duplicate_stop_symbols": sorted(set(duplicate_stop_symbols)),
                    "repaired_stops": (
                        sorted(stop_sync_result.submitted_stops) if stop_sync_result else []
                    ),
                    "software_stops": (
                        sorted(stop_sync_result.software_stops) if stop_sync_result else []
                    ),
                    "untouched_blackout_positions": untouched_blackout_positions,
                    "untouched_blackout_orders": untouched_blackout_orders,
                },
                timestamp=now,
            )

        return ReconciliationResult(
            timestamp=now,
            daemon_name=daemon_name,
            broker_positions_count=len(broker_positions),
            db_positions_count=len(db_positions),
            position_diffs=position_diffs,
            updated_orders=updated_orders,
            failed_orders=failed_orders,
            missing_stop_symbols=missing_stop_symbols,
            split_adjusted_symbols=split_adjusted_symbols,
            untouched_blackout_positions=untouched_blackout_positions,
            untouched_blackout_orders=untouched_blackout_orders,
            stop_sync_result=stop_sync_result,
        )

    def evaluate_and_execute_software_stops(
        self,
        live_marks: Mapping[str, float],
        *,
        session_date: str,
        run_id: str,
        market_open: bool = False,
        symbols: Iterable[str] | None = None,
    ) -> SoftwareStopResult:
        """Evaluate and execute daemon-managed software stops on unprotected fractional longs.

        Protects sub-1.0 fractional long positions, the fractional remainder of ``N + f``
        hybrid longs, and any long position with a failed/missing broker stop that still has
        a persisted ``stop_price`` during regular market hours while respecting
        ``BLACKOUT_PERIOD`` freezes, open sell/stop quantities, ``qty_available``, and
        cross-tick idempotent ``client_order_id`` disambiguation.
        """
        validate_trading_mode(self.settings)
        if not market_open:
            return SoftwareStopResult(session_date=session_date, run_id=run_id)

        # CRITICAL #1: Fetch open_orders BEFORE broker_positions to avoid TOCTOU double-sell
        open_orders = self._fetch_open_orders()
        broker_positions = self.get_broker_positions()
        db_positions = {p["symbol"]: p for p in self.db.get_live_positions()}
        observed_symbols = self._collect_observed_symbols(broker_positions, open_orders)
        blackout = self.resolve_blackout_state(
            now_utc=self._now(),
            observed_broker_symbols=observed_symbols,
        )
        if blackout.halted:
            return SoftwareStopResult(
                session_date=session_date,
                run_id=run_id,
                untouched_blackout_positions=sorted(broker_positions.keys()),
            )

        target_symbol_set = (
            {str(s).strip().upper() for s in symbols if str(s).strip()}
            if symbols is not None
            else None
        )

        open_sell_qty_by_sym: dict[str, float] = defaultdict(float)
        open_sell_stop_px_by_sym: dict[str, float] = {}
        for order in open_orders:
            sym = str(getattr(order, "symbol", "")).strip().upper()
            if not sym:
                continue
            if _enum_str(getattr(order, "side", "")) != "sell":
                continue
            rem = _open_order_remaining_qty(order)
            open_sell_qty_by_sym[sym] += rem
            otype = _enum_str(getattr(order, "order_type", None) or getattr(order, "type", None))
            if otype in {"stop", "stop_limit"}:
                spx = _opt_float(getattr(order, "stop_price", None))
                if spx is not None and spx > 0.0:
                    prev_spx = open_sell_stop_px_by_sym.get(sym)
                    if prev_spx is None or spx > prev_spx:
                        open_sell_stop_px_by_sym[sym] = spx

        normalized_marks: dict[str, float] = {}
        for k, v in live_marks.items():
            clean_k = str(k).strip().upper()
            parsed_v = _opt_float(v)
            if clean_k and parsed_v is not None and parsed_v > 0.0:
                normalized_marks[clean_k] = parsed_v

        checked_symbols: list[str] = []
        triggered: list[SoftwareStopExecution] = []
        untouched_blackout_positions: list[str] = []
        errors: list[str] = []

        for sym, pos in sorted(broker_positions.items()):
            if target_symbol_set is not None and sym not in target_symbol_set:
                continue
            signed_qty = float(pos["qty"])
            if signed_qty <= _MIN_STOP_QTY:
                continue

            _, software_frac_qty = self._split_hybrid_stop_quantities(signed_qty)
            db_pos = db_positions.get(sym)
            has_fills = (
                _has_symbol_recent_fills(self.db, sym, str(db_pos.get("updated_at") or ""))
                if db_pos is not None
                else False
            )
            same_side_db_stop = _same_side_db_stop_price(
                db_pos,
                signed_qty,
                broker_avg_entry=pos["avg_entry_price"],
                has_recent_fills=has_fills,
            )
            is_watched = (
                software_frac_qty > 0.0
                or (db_pos is not None and db_pos.get("stop_order_id") == SOFTWARE_STOP_ORDER_ID)
                or (
                    db_pos is not None
                    and db_pos.get("stop_order_id") is None
                    and same_side_db_stop is not None
                )
            )
            if not is_watched:
                continue

            if sym in blackout.frozen_symbols:
                untouched_blackout_positions.append(sym)
                continue

            checked_symbols.append(sym)

            stop_candidates: list[float] = []
            open_spx = open_sell_stop_px_by_sym.get(sym)
            if open_spx is not None and open_spx > 0.0:
                stop_candidates.append(open_spx)
            if same_side_db_stop is not None:
                stop_candidates.append(same_side_db_stop)
            if not stop_candidates:
                continue
            stop_px = max(stop_candidates)

            mark_px = normalized_marks.get(sym)
            if mark_px is None:
                pos_mkt = _opt_float(pos.get("market_price"))
                if pos_mkt is not None and pos_mkt > 0.0:
                    mark_px = pos_mkt
            if mark_px is None:
                continue

            if mark_px > stop_px:
                continue

            qty_available = float(pos.get("qty_available", signed_qty))
            unprotected_qty = round(
                min(
                    max(0.0, signed_qty - open_sell_qty_by_sym.get(sym, 0.0)),
                    max(0.0, qty_available),
                ),
                6,
            )
            if unprotected_qty <= _MIN_STOP_QTY:
                continue

            # HIGH #8: Skip < $1 partial fractional remainders while whole shares still rest via GTC
            if (
                unprotected_qty < signed_qty - _MIN_STOP_QTY
                and unprotected_qty * mark_px < 1.0
            ):
                logger.info(
                    "alpaca_software_stop_sub_dollar_partial_skip",
                    symbol=sym,
                    unprotected_qty=unprotected_qty,
                    mark_price=mark_px,
                    notional=round(unprotected_qty * mark_px, 4),
                )
                continue

            # Re-check blackout immediately before submitting (defense-in-depth)
            blackout_pre = self.resolve_blackout_state(
                now_utc=self._now(),
                observed_broker_symbols=observed_symbols,
            )
            if blackout_pre.halted or sym in blackout_pre.frozen_symbols:
                untouched_blackout_positions.append(sym)
                continue

            # HIGH #8: Key leg_tag on stop_px and unprotected_qty (NOT run_id) for cross-tick idempotency
            leg_tag = hashlib.sha1(
                f"{stop_px:.2f}:{unprotected_qty:.6f}".encode()
            ).hexdigest()[:6]
            chosen_cid: str | None = None
            sub_order: Any | None = None
            prior_attempt_filled = 0.0
            remaining_unprotected_qty = unprotected_qty
            for attempt in range(20):
                leg_name = f"sw{leg_tag}" if attempt == 0 else f"sw{leg_tag}s{attempt}"
                cand_cid = build_client_order_id(
                    session_date,
                    "swstp",
                    sym,
                    OrderSide.sell,
                    leg=leg_name,
                )
                existing_order = self._fetch_order_by_client_id(cand_cid)
                if existing_order is not None:
                    existing_status = _enum_str(getattr(existing_order, "status", ""))
                    existing_f_qty = _req_float(getattr(existing_order, "filled_qty", 0.0))
                    if existing_status in _OPEN_ORDER_STATUSES or existing_status == "filled":
                        chosen_cid = cand_cid
                        sub_order = existing_order
                        break
                    prior_attempt_filled += existing_f_qty
                    remaining_unprotected_qty = max(
                        0.0, round(unprotected_qty - prior_attempt_filled, 6)
                    )
                    if remaining_unprotected_qty <= _MIN_STOP_QTY:
                        chosen_cid = cand_cid
                        sub_order = existing_order
                        break
                    continue
                chosen_cid = cand_cid
                break

            if chosen_cid is None:
                cid_err = f"{sym}: exhausted client_order_id disambiguation attempts for software stop"
                errors.append(cid_err)
                logger.error("alpaca_software_stop_cid_exhausted", symbol=sym, error=cid_err)
                continue

            sub_req_qty = (
                (_opt_float(getattr(sub_order, "qty", None)) or remaining_unprotected_qty)
                if sub_order is not None
                else remaining_unprotected_qty
            )
            try:
                if sub_order is None:
                    mkt_req = MarketOrderRequest(
                        symbol=sym,
                        qty=remaining_unprotected_qty,
                        side=AlpacaOrderSide.SELL,
                        time_in_force=TimeInForce.DAY,
                        client_order_id=chosen_cid,
                    )
                    sub_order = self._call_with_retry(
                        functools.partial(self.trading_client.submit_order, mkt_req)
                    )
                latest_sw_order = sub_order
                b_id, status, f_qty, f_px, _ = self._persist_broker_order(
                    sub_order,
                    client_order_id=chosen_cid,
                    run_id=run_id,
                    symbol=sym,
                    side=OrderSide.sell,
                    order_type="market",
                    qty=sub_req_qty,
                    reference_price=mark_px,
                    is_risk_reducing=True,
                    stop_price=stop_px,
                )
                if status not in _TERMINAL_ORDER_STATUSES:
                    polled = self._poll_order(
                        broker_order_id=b_id,
                        client_order_id=chosen_cid,
                        timeout_seconds=min(5.0, self.limit_timeout_seconds),
                    )
                    if polled is not None:
                        latest_sw_order = polled
                        b_id, status, f_qty, f_px, _ = self._persist_broker_order(
                            polled,
                            client_order_id=chosen_cid,
                            run_id=run_id,
                            symbol=sym,
                            side=OrderSide.sell,
                            order_type="market",
                            qty=sub_req_qty,
                            reference_price=mark_px,
                            is_risk_reducing=True,
                            stop_price=stop_px,
                        )
                sw_err: str | None = None
                if _is_order_terminal_failure(status, f_qty, sub_req_qty):
                    sw_err = (
                        f"{sym}: software stop order {chosen_cid} {status} "
                        f"(filled={f_qty:.6g}/{sub_req_qty:.6g})"
                    )
                    self._persist_broker_order(
                        latest_sw_order,
                        client_order_id=chosen_cid,
                        run_id=run_id,
                        symbol=sym,
                        side=OrderSide.sell,
                        order_type="market",
                        qty=sub_req_qty,
                        reference_price=mark_px,
                        is_risk_reducing=True,
                        stop_price=stop_px,
                        error_message=sw_err,
                    )
                    self._log_order_failure(
                        symbol=sym,
                        side=OrderSide.sell,
                        client_order_id=chosen_cid,
                        status=status,
                        requested_qty=sub_req_qty,
                        filled_qty=f_qty,
                        is_risk_reducing=True,
                        error=sw_err,
                        event="alpaca_software_stop_failed",
                    )
                    errors.append(sw_err)
                triggered.append(
                    SoftwareStopExecution(
                        symbol=sym,
                        qty=sub_req_qty,
                        trigger_price=mark_px,
                        stop_price=stop_px,
                        client_order_id=chosen_cid,
                        broker_order_id=b_id,
                        status=status,
                        filled_qty=f_qty,
                        filled_avg_price=f_px,
                        error=sw_err,
                    )
                )
            except Exception as exc:  # noqa: BLE001 - isolate per-symbol software stop error
                err_msg = f"{sym}: failed to execute software stop market sell: {exc}"
                errors.append(err_msg)
                now_sw = self._now()
                self.db.upsert_live_order(
                    client_order_id=chosen_cid,
                    run_id=run_id,
                    symbol=sym,
                    side=OrderSide.sell.value,
                    order_type="market",
                    qty=unprotected_qty,
                    stop_price=stop_px,
                    status="error",
                    filled_qty=0.0,
                    reference_price=mark_px,
                    is_risk_reducing=True,
                    error_message=err_msg,
                    submitted_at=now_sw,
                    updated_at=now_sw,
                )
                self._log_order_failure(
                    symbol=sym,
                    side=OrderSide.sell,
                    client_order_id=chosen_cid,
                    status="error",
                    requested_qty=unprotected_qty,
                    filled_qty=0.0,
                    is_risk_reducing=True,
                    error=err_msg,
                    event="alpaca_software_stop_failed",
                )
                triggered.append(
                    SoftwareStopExecution(
                        symbol=sym,
                        qty=unprotected_qty,
                        trigger_price=mark_px,
                        stop_price=stop_px,
                        client_order_id=chosen_cid,
                        status="error",
                        filled_qty=0.0,
                        error=err_msg,
                    )
                )

        if errors:
            logger.error(
                "alpaca_software_stop_batch_failed",
                run_id=run_id,
                session_date=session_date,
                error_count=len(errors),
                errors=errors[:10],
            )

        return SoftwareStopResult(
            session_date=session_date,
            run_id=run_id,
            checked_symbols=checked_symbols,
            triggered=triggered,
            untouched_blackout_positions=sorted(set(untouched_blackout_positions)),
            errors=errors,
        )

    def emergency_flatten(
        self,
        *,
        confirm: bool,
        reason: str,
        actor: str = "operator",
        override_blackout: bool = False,
        extended_hours: bool = False,
        extended_hours_collar_bps: float = 100.0,
    ) -> dict[str, Any]:
        """Pause new entries, cancel open orders, and close open positions.

        Outside Regular Trading Hours (e.g., 23/5 overnight or pre/post-market), standard
        ``MarketOrderRequest(DAY)`` orders queue for the 09:30 ET open and emit a warning;
        setting ``extended_hours=True`` submits collared whole-share ``LimitOrderRequest(extended_hours=True)``
        closes (with any sub-1.0 fractional remainder queued for RTH open).

        Respects BLACKOUT_PERIOD by leaving frozen positions and resting orders untouched
        unless override_blackout=True is explicitly supplied.
        """
        if not confirm:
            raise ValueError("emergency_flatten requires confirm=True")
        clean_reason = reason.strip()
        if not clean_reason:
            raise ValueError("A non-empty reason is required for emergency_flatten")
        if (
            not math.isfinite(extended_hours_collar_bps)
            or not (0.0 < extended_hours_collar_bps <= 1000.0)
        ):
            raise ValueError("extended_hours_collar_bps must be in (0, 1000]")

        validate_trading_mode(self.settings)
        now = self._now()
        now_et = now.astimezone(_NY_TZ)
        market_open = self._is_regular_market_open(now)

        # Pause new entries immediately so daemons do not re-enter after flatten
        dials = ControlPlane(self.db).set_pause(
            True,
            actor=actor,
            reason=f"[EMERGENCY_FLATTEN] {clean_reason}",
            now=now,
        )

        open_orders = self._fetch_open_orders()
        positions = self.get_broker_positions()
        observed_symbols = self._collect_observed_symbols(positions, open_orders)
        blackout = self.resolve_blackout_state(
            now_utc=now,
            observed_broker_symbols=observed_symbols,
        )

        errors: list[str] = []
        warnings: list[str] = []
        skipped_blackout_symbols: list[str] = []
        untouched_blackout_orders: list[str] = []
        canceled_count = 0
        close_orders: list[dict[str, Any]] = []
        queued_for_rth_open = False

        if not override_blackout and blackout.halted:
            skipped_blackout_symbols = sorted(positions.keys())
            untouched_blackout_orders = sorted(
                {str(getattr(o, "id", "")) for o in open_orders if getattr(o, "id", None)}
            )
            halt_err = (
                f"BLACKOUT_PERIOD halt active ({blackout.halt_reason}); "
                "refusing emergency_flatten without override_blackout=True"
            )
            errors.append(halt_err)
            logger.error(
                "alpaca_emergency_flatten_blocked_blackout",
                halt_reason=blackout.halt_reason,
                error=halt_err,
            )
        else:
            frozen_set = (
                frozenset() if override_blackout else blackout.frozen_symbols
            )
            cancel_ack_timeout = max(10.0, self.poll_interval_seconds * 3.0)

            if frozen_set:
                non_frozen_open_ids: list[str] = []
                for order in open_orders:
                    sym = str(getattr(order, "symbol", "")).strip().upper()
                    oid = str(getattr(order, "id", ""))
                    if not oid:
                        continue
                    if sym in frozen_set:
                        untouched_blackout_orders.append(oid)
                    else:
                        non_frozen_open_ids.append(oid)

                for oid in non_frozen_open_ids:
                    if self._cancel_and_confirm(oid, timeout_seconds=cancel_ack_timeout):
                        canceled_count += 1
                    else:
                        cancel_err = f"failed to confirm cancel of non-blackout order {oid}"
                        errors.append(cancel_err)
                        logger.error(
                            "alpaca_emergency_flatten_cancel_error",
                            order_id=oid,
                            error=cancel_err,
                        )
                untouched_blackout_orders = sorted(set(untouched_blackout_orders))
            else:
                canceled = self.trading_client.cancel_orders()
                canceled_count = len(canceled) if isinstance(canceled, Sequence) else 0

                # HIGH #3: Poll open orders until cancel acknowledgement drains before submitting closes
                cancel_started = self._now()
                while True:
                    remaining_open = self._fetch_open_orders()
                    if not remaining_open:
                        break
                    elapsed = (self._now() - cancel_started).total_seconds()
                    if elapsed >= cancel_ack_timeout:
                        open_ids = [str(getattr(o, "id", "")) for o in remaining_open]
                        cancel_timeout_err = (
                            f"cancel_orders timeout: {len(remaining_open)} open order(s) remained active ({open_ids})"
                        )
                        errors.append(cancel_timeout_err)
                        logger.error(
                            "alpaca_emergency_flatten_cancel_timeout",
                            open_order_ids=open_ids,
                            error=cancel_timeout_err,
                        )
                        break
                    self._sleep(self.poll_interval_seconds)

            positions = self.get_broker_positions()
            run_id = f"flatten-{now.strftime('%Y%m%dT%H%M%SZ')}"
            session_date = now_et.date().isoformat()
            checkpoint = now_et.strftime("%H%M")

            for sym, pos in sorted(positions.items()):
                if sym in frozen_set:
                    skipped_blackout_symbols.append(sym)
                    continue
                signed_qty = pos["qty"]
                close_side = OrderSide.sell if signed_qty > 0.0 else OrderSide.buy
                close_qty = abs(signed_qty)
                ref_px = pos["market_price"] if pos["market_price"] > 0 else pos["avg_entry_price"]
                if ref_px <= 0.0:
                    ref_px = 1.0

                legs_to_submit: list[tuple[str, float, str, float | None, bool]] = []
                if extended_hours and not market_open:
                    whole_qty = float(math.floor(close_qty + 1e-9))
                    frac_qty = round(max(0.0, close_qty - whole_qty), 6)
                    if whole_qty >= 1.0:
                        ext_px = self._compute_limit_price_with_collar(
                            sym,
                            close_side,
                            ref_px,
                            extended_hours_collar_bps,
                            max_quote_age_minutes=15.0,
                        )
                        legs_to_submit.append(("eh", whole_qty, "limit", ext_px, True))
                    if frac_qty >= _MIN_STOP_QTY:
                        legs_to_submit.append(("fr", frac_qty, "market", None, False))
                        queued_for_rth_open = True
                        warnings.append(
                            f"{sym}: fractional remainder {frac_qty:.6g} queued as DAY market order for 09:30 ET open (extended hours disallow fractional shares)"
                        )
                else:
                    legs_to_submit.append(("m", close_qty, "market", None, False))
                    if not market_open:
                        queued_for_rth_open = True

                bucket_5m = int(now.timestamp() // 300)
                for leg_suffix, leg_qty, leg_otype, leg_limit_px, leg_ext_hours in legs_to_submit:
                    leg_digest = hashlib.sha1(
                        f"flat:{bucket_5m}:{clean_reason}:{sym}:{close_qty:.6f}:{leg_suffix}".encode()
                    ).hexdigest()[:6]
                    cid: str | None = None
                    for attempt in range(20):
                        cand_leg = (
                            f"{leg_suffix}{leg_digest}"
                            if attempt == 0
                            else f"{leg_suffix}{leg_digest}s{attempt}"
                        )
                        cand_cid = build_client_order_id(
                            session_date,
                            checkpoint,
                            sym,
                            close_side,
                            leg=cand_leg,
                        )
                        if (
                            self._fetch_order_by_client_id(cand_cid) is None
                            and self.db.get_live_order(cand_cid) is None
                        ):
                            cid = cand_cid
                            break
                    if cid is None:
                        cid = build_client_order_id(
                            session_date,
                            checkpoint,
                            sym,
                            close_side,
                            leg=f"{leg_suffix}{leg_digest}x",
                        )
                    try:
                        req: LimitOrderRequest | MarketOrderRequest
                        if leg_otype == "limit":
                            assert leg_limit_px is not None
                            req = LimitOrderRequest(
                                symbol=sym,
                                qty=leg_qty,
                                side=_to_alpaca_side(close_side),
                                time_in_force=TimeInForce.DAY,
                                limit_price=leg_limit_px,
                                extended_hours=leg_ext_hours,
                                client_order_id=cid,
                            )
                        else:
                            req = MarketOrderRequest(
                                symbol=sym,
                                qty=leg_qty,
                                side=_to_alpaca_side(close_side),
                                time_in_force=TimeInForce.DAY,
                                client_order_id=cid,
                            )
                        submitted = self.trading_client.submit_order(req)
                        b_id, status, f_qty, f_px, _ = self._persist_broker_order(
                            submitted,
                            client_order_id=cid,
                            run_id=run_id,
                            symbol=sym,
                            side=close_side,
                            order_type=leg_otype,
                            qty=leg_qty,
                            reference_price=ref_px,
                            is_risk_reducing=True,
                            limit_price=leg_limit_px,
                        )
                        leg_err: str | None = None
                        if _is_order_terminal_failure(status, f_qty, leg_qty):
                            leg_err = (
                                f"{sym}: emergency_flatten close order {cid} {status} "
                                f"(filled={f_qty:.6g}/{leg_qty:.6g})"
                            )
                            self._persist_broker_order(
                                submitted,
                                client_order_id=cid,
                                run_id=run_id,
                                symbol=sym,
                                side=close_side,
                                order_type=leg_otype,
                                qty=leg_qty,
                                reference_price=ref_px,
                                is_risk_reducing=True,
                                limit_price=leg_limit_px,
                                error_message=leg_err,
                            )
                            self._log_order_failure(
                                symbol=sym,
                                side=close_side,
                                client_order_id=cid,
                                status=status,
                                requested_qty=leg_qty,
                                filled_qty=f_qty,
                                is_risk_reducing=True,
                                error=leg_err,
                                event="alpaca_emergency_flatten_order_failed",
                            )
                            errors.append(leg_err)
                        entry: dict[str, Any] = {
                            "symbol": sym,
                            "side": close_side.value,
                            "qty": leg_qty,
                            "order_type": leg_otype,
                            "extended_hours": leg_ext_hours,
                            "limit_price": leg_limit_px,
                            "client_order_id": cid,
                            "broker_order_id": b_id,
                            "status": status,
                            "filled_qty": f_qty,
                            "filled_avg_price": f_px,
                        }
                        if leg_err is not None:
                            entry["error"] = leg_err
                        close_orders.append(entry)
                    except Exception as exc:
                        err_msg = f"{sym}: {exc}"
                        errors.append(err_msg)
                        err_now = self._now()
                        self.db.upsert_live_order(
                            client_order_id=cid,
                            run_id=run_id,
                            symbol=sym,
                            side=close_side.value,
                            order_type=leg_otype,
                            qty=leg_qty,
                            limit_price=leg_limit_px,
                            status="error",
                            filled_qty=0.0,
                            reference_price=ref_px,
                            is_risk_reducing=True,
                            error_message=err_msg,
                            submitted_at=err_now,
                            updated_at=err_now,
                        )
                        self._log_order_failure(
                            symbol=sym,
                            side=close_side,
                            client_order_id=cid,
                            status="error",
                            requested_qty=leg_qty,
                            filled_qty=0.0,
                            is_risk_reducing=True,
                            error=err_msg,
                            event="alpaca_emergency_flatten_order_failed",
                        )
                        logger.exception(
                            "alpaca_emergency_flatten_close_error",
                            symbol=sym,
                            client_order_id=cid,
                        )

            if not market_open and not extended_hours and queued_for_rth_open:
                rth_warn = (
                    "Regular market hours closed: submitted DAY market close order(s) are queued on "
                    "Alpaca for the next 09:30 ET RTH opening auction. Pass --extended-hours for "
                    "immediate collared whole-share extended-hours limit closes."
                )
                warnings.append(rth_warn)
                logger.warning(
                    "alpaca_emergency_flatten_queued_for_rth",
                    count=len(close_orders),
                    warning=rth_warn,
                )

        self.db.record_daemon_event(
            daemon_name="cli",
            event_type="emergency_flatten",
            details={
                "actor": actor,
                "reason": clean_reason,
                "override_blackout": override_blackout,
                "market_open": market_open,
                "extended_hours": extended_hours,
                "queued_for_rth_open": queued_for_rth_open,
                "canceled_orders": canceled_count,
                "close_orders": close_orders,
                "skipped_blackout_symbols": skipped_blackout_symbols,
                "untouched_blackout_orders": untouched_blackout_orders,
                "warnings": warnings,
                "errors": errors,
            },
            timestamp=now,
        )

        return {
            "ok": len(errors) == 0,
            "paper_mode": self.settings.alpaca_paper,
            "paused_new_entries": dials.pause_new_entries,
            "override_blackout": override_blackout,
            "market_open": market_open,
            "extended_hours": extended_hours,
            "queued_for_rth_open": queued_for_rth_open,
            "canceled_orders": canceled_count,
            "close_orders": close_orders,
            "skipped_blackout_symbols": skipped_blackout_symbols,
            "untouched_blackout_orders": untouched_blackout_orders,
            "warnings": warnings,
            "errors": errors,
            "actor": actor,
            "reason": clean_reason,
            "timestamp": now.isoformat(),
        }
