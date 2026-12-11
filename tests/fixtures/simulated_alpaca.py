from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

from agy_trader.core.calendar import nyse_rth_close_et
from agy_trader.data.providers import MarketDataProvider

_NY_TZ = ZoneInfo("America/New_York")


def _enum_str(val: Any) -> str:
    return str(getattr(val, "value", val)).lower()


@dataclass
class SimulatedPosition:
    symbol: str
    qty: float
    avg_entry_price: float
    market_price: float

    def to_broker_obj(self, held_qty: float = 0.0) -> SimpleNamespace:
        qty_available = (
            max(0.0, self.qty - held_qty)
            if self.qty > 0.0
            else min(0.0, self.qty + held_qty)
        )
        mv = self.qty * self.market_price
        cb = self.qty * self.avg_entry_price
        return SimpleNamespace(
            symbol=self.symbol,
            qty=f"{self.qty:.8f}",
            qty_available=f"{qty_available:.8f}",
            market_value=f"{mv:.2f}",
            cost_basis=f"{cb:.2f}",
            avg_entry_price=f"{self.avg_entry_price:.4f}",
            current_price=f"{self.market_price:.4f}",
            unrealized_pl=f"{mv - cb:.2f}",
        )


@dataclass
class SimulatedOrder:
    id: str
    client_order_id: str
    symbol: str
    side: str
    order_type: str
    qty: float
    status: str = "new"
    filled_qty: float = 0.0
    filled_avg_price: float | None = None
    limit_price: float | None = None
    stop_price: float | None = None
    time_in_force: str = "day"
    submitted_at: datetime | None = None
    updated_at: datetime | None = None
    filled_at: datetime | None = None

    @property
    def type(self) -> str:
        return self.order_type

    @property
    def remaining_qty(self) -> float:
        return max(0.0, self.qty - self.filled_qty)


class SimulatedTradingClient:
    """In-memory Alpaca TradingClient simulator enforcing Reg-T BP, order locks, splits, & fills."""

    def __init__(
        self,
        *,
        cash: float = 100_000.0,
        last_equity: float = 100_000.0,
        now_fn: Callable[[], datetime] | None = None,
        clock_open: bool = True,
        next_open: datetime | None = None,
        next_close: datetime | None = None,
    ) -> None:
        self.cash = float(cash)
        self.last_equity = float(last_equity)
        self._now_fn = now_fn or (lambda: datetime.now(UTC))
        self.clock_open = clock_open
        self.next_open = next_open
        self.next_close = next_close

        self.positions: dict[str, SimulatedPosition] = {}
        self.orders_by_id: dict[str, SimulatedOrder] = {}
        self.orders_by_cid: dict[str, SimulatedOrder] = {}
        self._seq = 0
        self.closed = False

        # Test hooks: callable(req) -> dict with optional keys {status, fill_qty, fill_price, error}
        self.submit_hook: Callable[[Any, SimulatedTradingClient], dict[str, Any] | None] | None = None
        self.submitted_requests: list[Any] = []
        self.canceled_ids: list[str] = []
        self.replaced_calls: list[tuple[str, Any]] = []

    def close(self) -> None:
        self.closed = True

    def get_clock(self) -> SimpleNamespace:
        now = self._now_fn()
        now_et = now.astimezone(_NY_TZ)
        default_close = datetime.combine(
            now_et.date(), nyse_rth_close_et(now_et.date()), tzinfo=_NY_TZ
        ).astimezone(UTC)
        return SimpleNamespace(
            is_open=self.clock_open,
            timestamp=now,
            next_open=self.next_open or now,
            next_close=self.next_close or default_close,
        )

    def _reserved_qty_by_symbol(self) -> dict[str, float]:
        reserved: dict[str, float] = {}
        for o in self.orders_by_id.values():
            if o.status in {"new", "accepted", "partially_filled", "pending_new", "held"}:
                pos = self.positions.get(o.symbol)
                if pos is None:
                    continue
                if (pos.qty > 0 and o.side == "sell") or (pos.qty < 0 and o.side == "buy"):
                    reserved[o.symbol] = reserved.get(o.symbol, 0.0) + o.remaining_qty
        return reserved

    def _reserved_buy_notional(self) -> float:
        total = 0.0
        for o in self.orders_by_id.values():
            if o.status in {"new", "accepted", "partially_filled", "pending_new", "held"} and o.side == "buy":
                pos = self.positions.get(o.symbol)
                if pos is not None and pos.qty < 0:
                    continue  # buy to cover
                px = o.limit_price or (pos.market_price if pos is not None else 100.0)
                total += o.remaining_qty * px
        return total

    def get_account(self) -> SimpleNamespace:
        mv_net = sum(p.qty * p.market_price for p in self.positions.values())
        mv_gross = sum(abs(p.qty * p.market_price) for p in self.positions.values())
        equity = self.cash + mv_net
        # Reg-T 2x equity minus existing gross market value & pending buy notional
        reg_t_bp = max(0.0, 2.0 * equity - mv_gross - self._reserved_buy_notional())
        return SimpleNamespace(
            equity=f"{equity:.2f}",
            cash=f"{self.cash:.2f}",
            buying_power=f"{reg_t_bp:.2f}",
            last_equity=f"{self.last_equity:.2f}",
        )

    def get_all_positions(self) -> list[SimpleNamespace]:
        reserved = self._reserved_qty_by_symbol()
        return [
            pos.to_broker_obj(reserved.get(sym, 0.0))
            for sym, pos in sorted(self.positions.items())
            if abs(pos.qty) > 1e-9
        ]

    def set_position(
        self, symbol: str, qty: float, avg_entry_price: float, market_price: float | None = None
    ) -> None:
        sym = symbol.strip().upper()
        px = float(market_price if market_price is not None else avg_entry_price)
        if abs(qty) <= 1e-9:
            self.positions.pop(sym, None)
        else:
            self.positions[sym] = SimulatedPosition(
                symbol=sym,
                qty=float(qty),
                avg_entry_price=float(avg_entry_price),
                market_price=px,
            )

    def apply_split(self, symbol: str, ratio: float) -> None:
        """Apply a stock split (ratio > 1 forward e.g. 10.0; ratio < 1 reverse e.g. 0.2)."""
        sym = symbol.strip().upper()
        pos = self.positions.get(sym)
        if pos is not None:
            pos.qty = pos.qty * ratio
            pos.avg_entry_price = pos.avg_entry_price / ratio
            pos.market_price = pos.market_price / ratio
        for order in self.orders_by_id.values():
            if order.symbol != sym:
                continue
            if order.status in {"new", "accepted", "partially_filled", "pending_new", "held"}:
                order.qty = order.qty * ratio
                if order.filled_qty > 0.0:
                    order.filled_qty = order.filled_qty * ratio
                if order.stop_price is not None:
                    order.stop_price = round(order.stop_price / ratio, 4)
                if order.limit_price is not None:
                    order.limit_price = round(order.limit_price / ratio, 4)

    def simulate_stop_fill(self, order_id: str, fill_qty: float, fill_price: float) -> None:
        order = self.orders_by_id[order_id]
        now = self._now_fn()
        actual = min(order.remaining_qty, float(fill_qty))
        if actual <= 0.0:
            return
        self._apply_fill(order.symbol, order.side, actual, float(fill_price))
        prev_filled = order.filled_qty
        prev_px = order.filled_avg_price or 0.0
        new_filled = prev_filled + actual
        order.filled_avg_price = (
            ((prev_filled * prev_px) + (actual * float(fill_price))) / new_filled
        )
        order.filled_qty = new_filled
        order.status = "filled" if order.remaining_qty <= 1e-9 else "partially_filled"
        order.updated_at = now
        if order.status == "filled":
            order.filled_at = now

    def expire_open_limit_orders(self, *, status: str = "done_for_day") -> None:
        now = self._now_fn()
        for o in self.orders_by_id.values():
            if o.order_type == "limit" and o.status in {"new", "accepted", "partially_filled"}:
                o.status = status
                o.updated_at = now

    def _apply_fill(self, symbol: str, side: str, qty: float, price: float) -> None:
        signed_delta = qty if side == "buy" else -qty
        self.cash -= signed_delta * price
        existing = self.positions.get(symbol)
        if existing is None:
            if abs(signed_delta) > 1e-9:
                self.positions[symbol] = SimulatedPosition(
                    symbol=symbol,
                    qty=signed_delta,
                    avg_entry_price=price,
                    market_price=price,
                )
            return

        new_qty = existing.qty + signed_delta
        if abs(new_qty) <= 1e-9:
            self.positions.pop(symbol, None)
            return
        if existing.qty * signed_delta > 0:
            tot_cost = abs(existing.qty) * existing.avg_entry_price + qty * price
            existing.avg_entry_price = tot_cost / abs(new_qty)
        elif existing.qty * new_qty < 0:
            existing.avg_entry_price = price
        existing.qty = new_qty
        existing.market_price = price

    def submit_order(self, req: Any) -> SimulatedOrder:
        self.submitted_requests.append(req)
        now = self._now_fn()
        sym = str(req.symbol).strip().upper()
        side = _enum_str(req.side)
        qty = float(req.qty)
        limit_px = getattr(req, "limit_price", None)
        stop_px = getattr(req, "stop_price", None)
        tif = _enum_str(getattr(req, "time_in_force", "day"))
        cid = str(getattr(req, "client_order_id", "") or f"sim-cid-{self._seq + 1}")
        if cid in self.orders_by_cid:
            raise RuntimeError(f"Duplicate client_order_id: {cid}")

        order_type = "stop" if stop_px is not None else ("limit" if limit_px is not None else "market")

        # Enforce held-for-orders reserve share check on closing sells/buys
        pos = self.positions.get(sym)
        if pos is not None and ((pos.qty > 0 and side == "sell") or (pos.qty < 0 and side == "buy")):
            reserved = self._reserved_qty_by_symbol().get(sym, 0.0)
            avail = max(0.0, abs(pos.qty) - reserved)
            if qty > avail + 1e-6 and qty <= abs(pos.qty) + 1e-6:
                raise RuntimeError(
                    f"40310000 insufficient qty available for order (available={avail}, requested={qty})"
                )

        # Enforce Reg-T buying power on opening buys
        is_opening_buy = side == "buy" and (pos is None or pos.qty >= 0.0)
        if is_opening_buy and order_type != "stop":
            est_px = float(limit_px) if limit_px is not None else (pos.market_price if pos else 100.0)
            est_notional = qty * est_px
            bp = float(self.get_account().buying_power)
            if est_notional > bp + 1.0:
                raise RuntimeError(
                    f"40310000 insufficient buying power (bp={bp:.2f}, required={est_notional:.2f})"
                )

        plan = self.submit_hook(req, self) if self.submit_hook is not None else None
        if plan and plan.get("error"):
            raise RuntimeError(str(plan["error"]))

        self._seq += 1
        oid = f"sim-ord-{self._seq}"
        if order_type == "stop":
            status = str((plan or {}).get("status", "new"))
            f_qty = float((plan or {}).get("fill_qty", 0.0))
            f_px = (plan or {}).get("fill_price")
        elif plan is not None:
            status = str(plan.get("status", "filled"))
            f_qty = float(plan.get("fill_qty", qty if status == "filled" else 0.0))
            default_px = float(limit_px) if limit_px is not None else (pos.market_price if pos else 100.0)
            f_px = float(plan.get("fill_price", default_px)) if f_qty > 0.0 else None
        else:
            status = "filled"
            f_qty = qty
            f_px = float(limit_px) if limit_px is not None else (pos.market_price if pos else 100.0)

        if f_qty > 0.0 and f_px is not None:
            self._apply_fill(sym, side, f_qty, float(f_px))

        order = SimulatedOrder(
            id=oid,
            client_order_id=cid,
            symbol=sym,
            side=side,
            order_type=order_type,
            qty=qty,
            status=status,
            filled_qty=f_qty,
            filled_avg_price=float(f_px) if (f_qty > 0.0 and f_px is not None) else None,
            limit_price=float(limit_px) if limit_px is not None else None,
            stop_price=float(stop_px) if stop_px is not None else None,
            time_in_force=tif,
            submitted_at=now,
            updated_at=now,
            filled_at=now if status == "filled" else None,
        )
        self.orders_by_id[oid] = order
        self.orders_by_cid[cid] = order
        return order

    def replace_order_by_id(self, order_id: str, replace_req: Any) -> SimulatedOrder:
        self.replaced_calls.append((order_id, replace_req))
        old = self.orders_by_id.get(order_id)
        if old is None:
            raise RuntimeError(f"Order not found: {order_id}")
        now = self._now_fn()
        old.status = "replaced"
        old.updated_at = now
        new_qty = getattr(replace_req, "qty", None)
        new_stop = getattr(replace_req, "stop_price", None)
        new_limit = getattr(replace_req, "limit_price", None)
        new_cid = str(getattr(replace_req, "client_order_id", "") or f"{old.client_order_id}-rep")
        self._seq += 1
        new_id = f"sim-ord-{self._seq}"
        rep = SimulatedOrder(
            id=new_id,
            client_order_id=new_cid,
            symbol=old.symbol,
            side=old.side,
            order_type=old.order_type,
            qty=float(new_qty if new_qty is not None else old.qty),
            status="new",
            limit_price=float(new_limit) if new_limit is not None else old.limit_price,
            stop_price=float(new_stop) if new_stop is not None else old.stop_price,
            time_in_force=old.time_in_force,
            submitted_at=now,
            updated_at=now,
        )
        self.orders_by_id[new_id] = rep
        self.orders_by_cid[new_cid] = rep
        return rep

    def cancel_order_by_id(self, order_id: str) -> None:
        self.canceled_ids.append(order_id)
        order = self.orders_by_id.get(order_id)
        if order is not None and order.status in {
            "new",
            "accepted",
            "partially_filled",
            "pending_new",
            "held",
        }:
            order.status = "canceled"
            order.updated_at = self._now_fn()

    def cancel_orders(self) -> list[Any]:
        canceled: list[Any] = []
        for oid in list(self.orders_by_id):
            o = self.orders_by_id[oid]
            if o.status in {"new", "accepted", "partially_filled", "pending_new", "held"}:
                self.cancel_order_by_id(oid)
                canceled.append(SimpleNamespace(id=oid, status=200))
        return canceled

    def get_order_by_client_id(self, cid: str) -> SimulatedOrder:
        order = self.orders_by_cid.get(cid)
        if order is None:
            raise RuntimeError(f"Order not found for client_order_id={cid}")
        return order

    def get_order_by_id(self, order_id: str) -> SimulatedOrder:
        order = self.orders_by_id.get(order_id)
        if order is None:
            raise RuntimeError(f"Order not found: {order_id}")
        return order

    def get_orders(self, filter: Any | None = None) -> list[SimulatedOrder]:
        raw_status = _enum_str(getattr(filter, "status", "all")) if filter is not None else "all"
        if "open" in raw_status:
            return [
                o
                for o in self.orders_by_id.values()
                if o.status in {"new", "accepted", "partially_filled", "pending_new", "held"}
            ]
        return list(self.orders_by_id.values())


class SimulatedMarketAndQuoteClient:
    """Offline Alpaca quote + snapshot client supporting arbitrary per-symbol quotes/timestamps."""

    def __init__(self, now_fn: Callable[[], datetime] | None = None) -> None:
        self._now_fn = now_fn or (lambda: datetime.now(UTC))
        self.quotes: dict[str, tuple[float, float, datetime | None]] = {}
        self.snapshots: dict[str, Any] = {}

    def set_quote(
        self, symbol: str, price: float, *, spread_bps: float = 10.0, timestamp: datetime | None = None
    ) -> None:
        sym = symbol.strip().upper()
        half = price * (spread_bps / 20_000.0)
        ts = timestamp if timestamp is not None else self._now_fn()
        self.quotes[sym] = (round(price - half, 4), round(price + half, 4), ts)
        self.snapshots[sym] = SimpleNamespace(
            latest_trade=SimpleNamespace(price=price, timestamp=ts),
            latest_quote=SimpleNamespace(
                bid_price=round(price - half, 4),
                ask_price=round(price + half, 4),
                timestamp=ts,
            ),
            minute_bar=None,
            daily_bar=SimpleNamespace(
                open=price, high=price * 1.01, low=price * 0.99, close=price, volume=250_000.0
            ),
        )

    def get_stock_latest_quote(self, req: Any) -> dict[str, Any]:
        syms = getattr(req, "symbol_or_symbols", ())
        if isinstance(syms, str):
            syms = [syms]
        out: dict[str, Any] = {}
        for s in syms:
            sym = str(s).strip().upper()
            if sym in self.quotes:
                bid, ask, ts = self.quotes[sym]
                out[sym] = SimpleNamespace(bid_price=bid, ask_price=ask, timestamp=ts)
        return out

    def get_stock_snapshot(self, req: Any) -> dict[str, Any]:
        syms = getattr(req, "symbol_or_symbols", ())
        if isinstance(syms, str):
            syms = [syms]
        return {str(s).strip().upper(): self.snapshots[str(s).strip().upper()] for s in syms if str(s).strip().upper() in self.snapshots}


class SimulatedMarketDataProvider(MarketDataProvider):
    """In-memory MarketDataProvider for deterministic split refreshes and EOD syncs."""

    def __init__(self, bars_by_symbol: Mapping[str, pd.DataFrame] | None = None) -> None:
        self.bars_by_symbol: dict[str, pd.DataFrame] = dict(bars_by_symbol or {})
        self.calls: list[tuple[list[str], datetime, datetime, str]] = []

    def fetch_bars(
        self, symbols: list[str], start: datetime, end: datetime, timeframe: str = "1d"
    ) -> dict[str, pd.DataFrame]:
        self.calls.append((list(symbols), start, end, timeframe))
        return {sym: self.bars_by_symbol[sym].copy() for sym in symbols if sym in self.bars_by_symbol}
