from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
import structlog
from alpaca.trading.enums import OrderSide as AlpacaOrderSide
from alpaca.trading.enums import QueryOrderStatus, TimeInForce
from alpaca.trading.requests import LimitOrderRequest, MarketOrderRequest, StopOrderRequest
from typer.testing import CliRunner

from agy_trader.cli.main import app
from agy_trader.core.config import LIVE_CONFIRMATION_PHRASE, EnvSettings
from agy_trader.core.control_plane import ControlPlane
from agy_trader.core.models import OrderSide, ProposedOrder, RiskVerdict
from agy_trader.execution.alpaca_broker import (
    AlpacaBroker,
    build_client_order_id,
)
from agy_trader.storage.db import StateDB


@dataclass
class _FakeQuote:
    bid_price: float
    ask_price: float


@dataclass
class _FakeAccount:
    equity: str = "100000.00"
    cash: str = "50000.00"
    buying_power: str = "150000.00"
    last_equity: str = "99500.00"


@dataclass
class _FakePosition:
    symbol: str
    qty: str
    avg_entry_price: str
    current_price: str
    unrealized_pl: str
    side: str = "long"
    qty_available: str | None = None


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


class _NotFoundError(Exception):
    status_code = 404


class _FakeClock:
    def __init__(self, start: datetime | None = None) -> None:
        self.now_dt = start or datetime(2026, 11, 20, 20, 40, tzinfo=UTC)

    def now(self) -> datetime:
        return self.now_dt

    def sleep(self, seconds: float) -> None:
        self.now_dt += timedelta(seconds=seconds)


class _FakeTradingClient:
    def __init__(self) -> None:
        self.account = _FakeAccount()
        self.positions: list[_FakePosition] = []
        self.orders_by_id: dict[str, _FakeOrder] = {}
        self.orders_by_cid: dict[str, _FakeOrder] = {}
        self.submitted_requests: list[Any] = []
        self.canceled_ids: list[str] = []
        self.cancel_all_called = False
        self._seq = 0
        self.on_submit: Any = None
        self.on_poll: Any = None
        self.reject_stop_above_market: bool = False
        self.reject_oversell: bool = False
        self.enforce_alpaca_order_locks: bool = False

    def _open_orders_list(self) -> list[_FakeOrder]:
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
        return [o for o in self.orders_by_id.values() if o.status in open_statuses]

    def get_account(self) -> _FakeAccount:
        return self.account

    def get_all_positions(self) -> list[_FakePosition]:
        if not self.enforce_alpaca_order_locks:
            return list(self.positions)
        open_orders = self._open_orders_list()
        out: list[_FakePosition] = []
        for pos in self.positions:
            raw_qty = float(pos.qty)
            is_short = pos.side == "short" or raw_qty < 0.0
            abs_qty = abs(raw_qty)
            exit_side = "buy" if is_short else "sell"
            held = sum(
                max(0.0, float(o.qty) - float(o.filled_qty))
                for o in open_orders
                if o.symbol == pos.symbol and o.side == exit_side
            )
            avail = max(0.0, round(abs_qty - held, 6))
            out.append(
                _FakePosition(
                    symbol=pos.symbol,
                    qty=pos.qty,
                    avg_entry_price=pos.avg_entry_price,
                    current_price=pos.current_price,
                    unrealized_pl=pos.unrealized_pl,
                    side=pos.side,
                    qty_available=str(avail) if not is_short else str(-avail),
                )
            )
        return out

    def get_orders(self, filter: Any = None) -> list[_FakeOrder]:
        return self._open_orders_list()

    def get_order_by_client_id(self, client_id: str) -> _FakeOrder:
        if client_id not in self.orders_by_cid:
            raise _NotFoundError(f"404 order not found: {client_id}")
        return self.orders_by_cid[client_id]

    def get_order_by_id(self, order_id: str) -> _FakeOrder:
        if order_id not in self.orders_by_id:
            raise _NotFoundError(f"404 order not found: {order_id}")
        order = self.orders_by_id[order_id]
        if self.on_poll is not None:
            self.on_poll(order)
        return order

    def submit_order(self, order_data: Any) -> _FakeOrder:
        if isinstance(order_data, StopOrderRequest):
            stop_qty = float(order_data.qty) if order_data.qty is not None else 0.0
            if abs(stop_qty - round(stop_qty)) > 1e-6:
                raise RuntimeError("fractional stop orders not supported")
            if self.reject_stop_above_market:
                sym_u = str(order_data.symbol).upper()
                pos_obj = next((p for p in self.positions if p.symbol == sym_u), None)
                if pos_obj is not None:
                    mkt = float(pos_obj.current_price)
                    spx = float(order_data.stop_price) if order_data.stop_price is not None else 0.0
                    side_u = getattr(order_data.side, "value", str(order_data.side)).lower()
                    if side_u == "sell" and spx >= mkt:
                        raise RuntimeError(f"stop_price {spx} >= market {mkt}")
        if self.enforce_alpaca_order_locks and not isinstance(order_data, StopOrderRequest):
            sym_u = str(order_data.symbol).upper()
            side_u = getattr(order_data.side, "value", str(order_data.side)).lower()
            req_qty = float(order_data.qty) if order_data.qty is not None else 0.0
            open_for_sym = [o for o in self._open_orders_list() if o.symbol == sym_u]

            # 1. Opposite-side open stop order -> Alpaca 40310000 potential wash trade
            opp_stops = [
                o
                for o in open_for_sym
                if o.order_type in {"stop", "stop_limit"} and o.side != side_u
            ]
            if opp_stops:
                raise RuntimeError(
                    json.dumps(
                        {
                            "code": 40310000,
                            "message": "potential wash trade detected. use complex orders",
                            "related_orders": [o.id for o in opp_stops],
                            "symbol": sym_u,
                        }
                    )
                )

            # 2. Same-side held_for_orders lock on existing position -> Alpaca 40310000
            pos_obj = next((p for p in self.positions if p.symbol == sym_u), None)
            if pos_obj is not None:
                raw_qty = float(pos_obj.qty)
                is_short = pos_obj.side == "short" or raw_qty < 0.0
                abs_qty = abs(raw_qty)
                is_closing = (side_u == "sell" and not is_short) or (side_u == "buy" and is_short)
                if is_closing:
                    same_side_open = [o for o in open_for_sym if o.side == side_u]
                    held = sum(
                        max(0.0, float(o.qty) - float(o.filled_qty)) for o in same_side_open
                    )
                    avail = max(0.0, abs_qty - held)
                    if req_qty > avail + 1e-6:
                        raise RuntimeError(
                            json.dumps(
                                {
                                    "available": str(avail),
                                    "code": 40310000,
                                    "existing_qty": str(abs_qty),
                                    "held_for_orders": str(held),
                                    "message": (
                                        f"insufficient qty available for order "
                                        f"(requested: {req_qty:g}, available: {avail:g})"
                                    ),
                                    "related_orders": [o.id for o in same_side_open],
                                    "symbol": sym_u,
                                }
                            )
                        )
        if self.reject_oversell:
            side_u = getattr(order_data.side, "value", str(order_data.side)).lower()
            if side_u == "sell":
                sym_u = str(order_data.symbol).upper()
                pos_obj = next((p for p in self.positions if p.symbol == sym_u), None)
                avail = (
                    float(pos_obj.qty_available)
                    if (pos_obj is not None and pos_obj.qty_available is not None)
                    else (float(pos_obj.qty) if pos_obj is not None else 0.0)
                )
                if float(order_data.qty) > avail + 1e-6:
                    raise RuntimeError(f"insufficient qty_available {avail} for sell {order_data.qty}")
        self.submitted_requests.append(order_data)
        self._seq += 1
        oid = f"brk-{self._seq}"
        cid = str(getattr(order_data, "client_order_id", f"cid-{self._seq}"))
        if isinstance(order_data, LimitOrderRequest):
            otype = "limit"
        elif isinstance(order_data, MarketOrderRequest):
            otype = "market"
        elif isinstance(order_data, StopOrderRequest):
            otype = "stop"
        else:
            otype = "unknown"

        side_str = getattr(order_data.side, "value", str(order_data.side)).lower()
        order = _FakeOrder(
            id=oid,
            client_order_id=cid,
            symbol=str(order_data.symbol).upper(),
            side=side_str,
            order_type=otype,
            qty=str(order_data.qty),
            status="new",
            filled_qty="0",
            filled_avg_price=None,
            limit_price=(
                str(order_data.limit_price)
                if getattr(order_data, "limit_price", None) is not None
                else None
            ),
            stop_price=(
                str(order_data.stop_price)
                if getattr(order_data, "stop_price", None) is not None
                else None
            ),
        )
        if self.on_submit is not None:
            self.on_submit(order, order_data)
        self.orders_by_id[oid] = order
        self.orders_by_cid[cid] = order
        return order

    def cancel_order_by_id(self, order_id: str) -> None:
        self.canceled_ids.append(order_id)
        order = self.orders_by_id.get(order_id)
        if order is not None and order.status not in {"filled", "canceled"}:
            order.status = "canceled"

    def cancel_orders(self) -> list[dict[str, str]]:
        self.cancel_all_called = True
        canceled: list[dict[str, str]] = []
        for order in self.orders_by_id.values():
            if order.status in {"new", "accepted", "partially_filled", "pending_new"}:
                order.status = "canceled"
                canceled.append({"id": order.id})
        return canceled


class _FakeQuoteClient:
    def __init__(self, quotes: dict[str, _FakeQuote] | None = None, *, fail: bool = False) -> None:
        self.quotes = quotes or {}
        self.fail = fail

    def get_stock_latest_quote(self, req: Any) -> dict[str, _FakeQuote]:
        if self.fail:
            raise RuntimeError("quote feed timeout")
        sym = req.symbol_or_symbols
        if sym in self.quotes:
            return {sym: self.quotes[sym]}
        return {}


def _verdict(
    symbol: str,
    side: OrderSide,
    qty: float,
    ref_px: float,
    *,
    is_risk_reducing: bool = False,
    approved: bool = True,
    stop_loss_price: float | None = None,
) -> RiskVerdict:
    return RiskVerdict(
        approved=approved,
        order=ProposedOrder(
            symbol=symbol,
            side=side,
            qty=qty,
            is_risk_reducing=is_risk_reducing,
            reference_price=ref_px,
            stop_loss_price=stop_loss_price,
        ),
        adjusted_qty=qty if approved else 0.0,
        stop_loss_price=stop_loss_price,
    )


def test_double_lock_enforced_on_init_and_execution(tmp_path: Path) -> None:
    db = StateDB(tmp_path / "state.db")
    tc = _FakeTradingClient()

    bad_settings = EnvSettings(
        alpaca_api_key="k",
        alpaca_secret_key="s",
        alpaca_paper=False,
        live_trading_confirmation="",
    )
    with pytest.raises(ValueError, match="double-lock"):
        AlpacaBroker(bad_settings, db, trading_client=tc)

    # Even if settings are mutated after paper init, execution checks double-lock again
    settings = EnvSettings(alpaca_api_key="k", alpaca_secret_key="s", alpaca_paper=True)
    broker = AlpacaBroker(settings, db, trading_client=tc)
    settings.alpaca_paper = False
    with pytest.raises(ValueError, match="double-lock"):
        broker.execute_verdicts([], session_date="2026-11-20", checkpoint="15:40", run_id="r1")
    with pytest.raises(ValueError, match="double-lock"):
        broker.sync_protective_stops({}, session_date="2026-11-20", run_id="r1")
    with pytest.raises(ValueError, match="double-lock"):
        broker.emergency_flatten(confirm=True, reason="test")
    with pytest.raises(ValueError, match="double-lock"):
        broker.evaluate_and_execute_software_stops(
            {}, session_date="2026-11-20", run_id="r1", market_open=True
        )

    # With exact confirmation phrase, live mode passes validation
    live_ok = EnvSettings(
        alpaca_api_key="k",
        alpaca_secret_key="s",
        alpaca_paper=False,
        live_trading_confirmation=LIVE_CONFIRMATION_PHRASE,
    )
    live_broker = AlpacaBroker(live_ok, db, trading_client=tc)
    assert live_broker.get_account_state()["equity"] == pytest.approx(100_000.0)


def test_build_client_order_id_deterministic_and_within_48_chars() -> None:
    cid1 = build_client_order_id("2026-11-20", "15:40", "aapl", OrderSide.buy, leg="main")
    cid2 = build_client_order_id("2026-11-20", "15:40", "AAPL", OrderSide.buy, leg="main")
    assert cid1 == cid2 == "agy:20261120:1540:AAPL:B:main"
    assert len(cid1) <= 48

    long_cid = build_client_order_id(
        "2026-11-20",
        "15:40",
        "VERYLONGTICKER",
        OrderSide.sell,
        leg="very_long_custom_leg_identifier_exceeding_limit",
    )
    assert len(long_cid) <= 48
    assert long_cid.isascii()
    assert long_cid == build_client_order_id(
        "2026-11-20",
        "15:40",
        "VERYLONGTICKER",
        OrderSide.sell,
        leg="very_long_custom_leg_identifier_exceeding_limit",
    )


def test_execute_verdicts_pass1_before_pass2_collar_and_slippage(tmp_path: Path) -> None:
    db = StateDB(tmp_path / "state.db")
    tc = _FakeTradingClient()
    qc = _FakeQuoteClient(
        {
            "AAPL": _FakeQuote(bid_price=199.90, ask_price=200.00),
            "MSFT": _FakeQuote(bid_price=400.00, ask_price=400.20),
        }
    )
    clock = _FakeClock()

    def _fill_immediately(order: _FakeOrder, req: Any) -> None:
        order.status = "filled"
        order.filled_qty = order.qty
        if order.symbol == "MSFT":
            # Sold at 399.60 vs ref 400.00 -> +10 bps unfavorable sell slippage
            order.filled_avg_price = "399.60"
        else:
            # Bought at 200.10 vs ref 200.00 -> +5 bps unfavorable buy slippage
            order.filled_avg_price = "200.10"

    tc.on_submit = _fill_immediately
    broker = AlpacaBroker(
        EnvSettings(alpaca_paper=True),
        db,
        trading_client=tc,
        quote_client=qc,
        sleep_fn=clock.sleep,
        now_fn=clock.now,
    )

    # Pass-2 entry listed BEFORE Pass-1 exit in input list; Pass-1 MUST run first!
    verdicts = [
        _verdict("AAPL", OrderSide.buy, 10.0, 200.00, is_risk_reducing=False),
        _verdict("SPY", OrderSide.buy, 5.0, 500.00, approved=False),
        _verdict("MSFT", OrderSide.sell, 4.0, 400.00, is_risk_reducing=True),
    ]
    report = broker.execute_verdicts(
        verdicts, session_date="2026-11-20", checkpoint="15:40", run_id="run-1"
    )

    assert report.pass1_count == 1
    assert report.pass2_count == 1
    assert report.skipped_unapproved == 1
    assert [r.symbol for r in report.records] == ["MSFT", "AAPL"]
    assert [req.symbol for req in tc.submitted_requests] == ["MSFT", "AAPL"]

    # MSFT sell limit: bid 400.00 * (1 - 0.0015) = 399.40
    # AAPL buy limit: ask 200.00 * (1 + 0.0015) = 200.30
    assert tc.submitted_requests[0].limit_price == pytest.approx(399.40)
    assert tc.submitted_requests[1].limit_price == pytest.approx(200.30)

    msft_rec, aapl_rec = report.records
    assert msft_rec.realized_slippage_bps == pytest.approx(10.0)
    assert aapl_rec.realized_slippage_bps == pytest.approx(5.0)

    stored_aapl = db.get_live_order(aapl_rec.client_order_id)
    assert stored_aapl is not None
    assert stored_aapl["status"] == "filled"
    assert stored_aapl["realized_slippage_bps"] == pytest.approx(5.0)


def test_execute_verdicts_limit_timeout_partial_fill_market_fallback(tmp_path: Path) -> None:
    db = StateDB(tmp_path / "state.db")
    tc = _FakeTradingClient()
    qc = _FakeQuoteClient(fail=True)  # Force reference_price fallback too
    clock = _FakeClock()

    def _on_submit(order: _FakeOrder, req: Any) -> None:
        if isinstance(req, LimitOrderRequest):
            # Partially fill 4 of 10 shares, stay open until canceled
            order.status = "partially_filled"
            order.filled_qty = "4"
            order.filled_avg_price = "100.00"
        elif isinstance(req, MarketOrderRequest):
            order.status = "filled"
            order.filled_qty = order.qty
            order.filled_avg_price = "100.30"

    tc.on_submit = _on_submit
    broker = AlpacaBroker(
        EnvSettings(alpaca_paper=True),
        db,
        trading_client=tc,
        quote_client=qc,
        limit_timeout_seconds=4.0,
        poll_interval_seconds=2.0,
        sleep_fn=clock.sleep,
        now_fn=clock.now,
    )

    report = broker.execute_verdicts(
        [_verdict("NVDA", OrderSide.buy, 10.0, 100.00, is_risk_reducing=False)],
        session_date="2026-11-20",
        checkpoint="15:40",
        run_id="run-fallback",
    )

    assert len(tc.submitted_requests) == 2
    assert isinstance(tc.submitted_requests[0], LimitOrderRequest)
    assert tc.submitted_requests[0].limit_price == pytest.approx(100.15)  # ref 100 * 1.0015
    assert isinstance(tc.submitted_requests[1], MarketOrderRequest)
    assert tc.submitted_requests[1].qty == pytest.approx(6.0)
    assert len(tc.canceled_ids) == 1

    rec = report.records[0]
    assert rec.fallback_to_market is True
    assert rec.fallback_client_order_id == "agy:20261120:1540:NVDA:B:p2k0"
    assert rec.filled_qty == pytest.approx(10.0)
    # Weighted fill: (4 * 100.0 + 6 * 100.30) / 10 = 100.18 -> 18 bps
    assert rec.filled_avg_price == pytest.approx(100.18)
    assert rec.realized_slippage_bps == pytest.approx(18.0)
    assert db.get_live_order("agy:20261120:1540:NVDA:B:p2m0") is not None
    assert db.get_live_order("agy:20261120:1540:NVDA:B:p2k0") is not None


def test_execute_verdicts_idempotent_replay_across_db_and_broker_crash(tmp_path: Path) -> None:
    db = StateDB(tmp_path / "state.db")
    tc = _FakeTradingClient()
    clock = _FakeClock()

    # Scenario A: Broker already has the order (process crashed before writing to StateDB)
    existing_cid = build_client_order_id("2026-11-20", "15:40", "AAPL", OrderSide.buy, leg="p2m0")
    broker_ord = _FakeOrder(
        id="brk-preexisting",
        client_order_id=existing_cid,
        symbol="AAPL",
        side="buy",
        order_type="limit",
        qty="10",
        status="filled",
        filled_qty="10",
        filled_avg_price="199.80",
        limit_price="200.30",
    )
    tc.orders_by_id[broker_ord.id] = broker_ord
    tc.orders_by_cid[existing_cid] = broker_ord

    # Scenario B: StateDB already has MSFT order (and broker returns 404 or matches)
    msft_cid = build_client_order_id("2026-11-20", "15:40", "MSFT", OrderSide.sell, leg="p1m0")
    db.upsert_live_order(
        client_order_id=msft_cid,
        broker_order_id="brk-msft-db",
        run_id="prior-run",
        symbol="MSFT",
        side="sell",
        order_type="limit",
        qty=5.0,
        limit_price=400.0,
        status="filled",
        filled_qty=5.0,
        filled_avg_price=400.40,
        reference_price=400.0,
        realized_slippage_bps=-10.0,
        is_risk_reducing=True,
    )

    broker = AlpacaBroker(
        EnvSettings(alpaca_paper=True),
        db,
        trading_client=tc,
        sleep_fn=clock.sleep,
        now_fn=clock.now,
    )
    report = broker.execute_verdicts(
        [
            _verdict("AAPL", OrderSide.buy, 10.0, 200.0, is_risk_reducing=False),
            _verdict("MSFT", OrderSide.sell, 5.0, 400.0, is_risk_reducing=True),
        ],
        session_date="2026-11-20",
        checkpoint="15:40",
        run_id="restart-run",
    )

    # Zero duplicate orders submitted!
    assert tc.submitted_requests == []
    assert all(r.adopted_existing for r in report.records)
    adopted_aapl = db.get_live_order(existing_cid)
    assert adopted_aapl is not None
    assert adopted_aapl["broker_order_id"] == "brk-preexisting"
    assert adopted_aapl["filled_avg_price"] == pytest.approx(199.80)


def test_sync_protective_stops_orphans_never_widen_and_fractional_gtc_constraint(
    tmp_path: Path,
) -> None:
    db = StateDB(tmp_path / "state.db")
    tc = _FakeTradingClient()
    clock = _FakeClock()

    # Open positions:
    # - AAPL: whole long 10 shares; existing tighter stop at 195.00 (desired 190.00 -> MUST keep 195.00!)
    # - NVDA: fractional long 5.75 shares; no stop yet -> floors to 5.0 whole shares GTC + software stop for 0.75
    # - MINI: sub-1 fractional long 0.45 shares -> ZERO broker stop order; protected via software stop
    # - TSLA: short -8 shares (side="short", positive qty string to test sign normalization!) -> needs BUY GTC stop
    tc.positions = [
        _FakePosition("AAPL", "10", "200.00", "205.00", "50.00", side="long"),
        _FakePosition("NVDA", "5.75", "120.00", "125.00", "28.75", side="long"),
        _FakePosition("MINI", "0.45", "500.00", "505.00", "2.25", side="long"),
        _FakePosition("TSLA", "8", "250.00", "245.00", "40.00", side="short"),
    ]

    # Existing open orders:
    # - Orphan stop on flat symbol GOOGL -> must cancel
    # - Wrong-side BUY stop on long AAPL -> must cancel
    # - Tighter SELL stop on AAPL at 195.00 -> must keep (never widen to 190.00!)
    # - Stale wide BUY stop on TSLA at 280.00 (desired 265.00) -> must cancel & replace
    orphan_stop = _FakeOrder("ord-orphan", "cid-orp", "GOOGL", "sell", "stop", "5", "new", stop_price="140.00")
    wrong_side_stop = _FakeOrder("ord-wrong", "cid-wrg", "AAPL", "buy", "stop", "10", "new", stop_price="210.00")
    tight_aapl_stop = _FakeOrder("ord-aapl-ok", "cid-aapl", "AAPL", "sell", "stop", "10", "new", stop_price="195.00")
    wide_tsla_stop = _FakeOrder("ord-tsla-wide", "cid-tsla", "TSLA", "buy", "stop", "8", "new", stop_price="280.00")
    for o in (orphan_stop, wrong_side_stop, tight_aapl_stop, wide_tsla_stop):
        tc.orders_by_id[o.id] = o
        tc.orders_by_cid[o.client_order_id] = o

    broker = AlpacaBroker(
        EnvSettings(alpaca_paper=True),
        db,
        trading_client=tc,
        sleep_fn=clock.sleep,
        now_fn=clock.now,
    )

    res = broker.sync_protective_stops(
        {"AAPL": 190.00, "NVDA": 115.00, "MINI": 475.00, "TSLA": 265.00},
        session_date="2026-11-20",
        run_id="run-stops",
    )

    assert set(res.canceled_orphans) == {"ord-orphan", "ord-wrong"}
    assert res.canceled_stale == ["ord-tsla-wide"]
    assert res.kept_stops == {"AAPL": "ord-aapl-ok"}
    assert set(res.submitted_stops) == {"NVDA", "TSLA"}
    assert res.software_stops == {
        "MINI": pytest.approx(475.00),
        "NVDA": pytest.approx(115.00),
    }
    assert res.errors == []

    # Verify submitted StopOrderRequests respect Alpaca fractional-GTC constraint
    by_sym_req = {req.symbol: req for req in tc.submitted_requests}
    assert isinstance(by_sym_req["NVDA"], StopOrderRequest)
    assert by_sym_req["NVDA"].qty == pytest.approx(5.0)
    assert by_sym_req["NVDA"].time_in_force == TimeInForce.GTC
    assert by_sym_req["NVDA"].side == AlpacaOrderSide.SELL

    assert "MINI" not in by_sym_req

    assert by_sym_req["TSLA"].qty == pytest.approx(8.0)
    assert by_sym_req["TSLA"].time_in_force == TimeInForce.GTC
    assert by_sym_req["TSLA"].side == AlpacaOrderSide.BUY
    assert by_sym_req["TSLA"].stop_price == pytest.approx(265.00)

    assert any("NVDA" in w and "floored" in w and "software stop" in w for w in res.warnings)
    assert any("MINI" in w and "software stop" in w for w in res.warnings)

    live_pos = {p["symbol"]: p for p in db.get_live_positions()}
    assert live_pos["AAPL"]["stop_order_id"] == "ord-aapl-ok"
    assert live_pos["AAPL"]["stop_price"] == pytest.approx(195.00)
    assert live_pos["MINI"]["stop_order_id"] == "software"
    assert live_pos["MINI"]["stop_price"] == pytest.approx(475.00)
    assert live_pos["TSLA"]["qty"] == pytest.approx(-8.0)
    assert live_pos["TSLA"]["stop_price"] == pytest.approx(265.00)


def test_reconcile_with_broker_diffs_updates_orders_and_repairs_missing_stops(
    tmp_path: Path,
) -> None:
    db = StateDB(tmp_path / "state.db")
    tc = _FakeTradingClient()
    clock = _FakeClock()

    # Stale SQLite state: thinks we hold OLD (closed on broker) and AAPL qty=5 (broker has 10)
    db.replace_live_positions(
        [
            {
                "symbol": "OLD",
                "qty": 10.0,
                "avg_entry_price": 50.0,
                "market_price": 51.0,
                "unrealized_pnl": 10.0,
            },
            {
                "symbol": "AAPL",
                "qty": 5.0,
                "avg_entry_price": 200.0,
                "market_price": 202.0,
                "unrealized_pnl": 10.0,
            },
        ]
    )
    # Open order in SQLite that filled on broker while daemon was down
    db.upsert_live_order(
        client_order_id="agy:20261120:1540:AAPL:B:main",
        broker_order_id="brk-open-1",
        run_id="r0",
        symbol="AAPL",
        side="buy",
        order_type="limit",
        qty=5.0,
        status="new",
        reference_price=200.0,
        is_risk_reducing=False,
    )
    tc.orders_by_id["brk-open-1"] = _FakeOrder(
        id="brk-open-1",
        client_order_id="agy:20261120:1540:AAPL:B:main",
        symbol="AAPL",
        side="buy",
        order_type="limit",
        qty="5",
        status="filled",
        filled_qty="5",
        filled_avg_price="200.20",
    )
    tc.orders_by_cid["agy:20261120:1540:AAPL:B:main"] = tc.orders_by_id["brk-open-1"]

    # Broker ground truth: AAPL=10 (NO resting stop!), SPY=4 (NO resting stop!)
    tc.positions = [
        _FakePosition("AAPL", "10", "200.10", "204.00", "39.00", side="long"),
        _FakePosition("SPY", "4", "590.00", "592.00", "8.00", side="long"),
    ]

    broker = AlpacaBroker(
        EnvSettings(alpaca_paper=True),
        db,
        trading_client=tc,
        sleep_fn=clock.sleep,
        now_fn=clock.now,
    )

    rec = broker.reconcile_with_broker(daemon_name="agy-trader")
    assert rec.broker_positions_count == 2
    assert rec.db_positions_count == 2
    diff_kinds = {d["symbol"]: d["kind"] for d in rec.position_diffs}
    assert diff_kinds == {
        "OLD": "closed_on_broker",
        "AAPL": "qty_mismatch",
        "SPY": "opened_on_broker",
    }
    assert rec.updated_orders == ["agy:20261120:1540:AAPL:B:main"]
    assert rec.missing_stop_symbols == ["AAPL", "SPY"]
    assert rec.stop_sync_result is not None
    assert set(rec.stop_sync_result.submitted_stops) == {"AAPL", "SPY"}

    updated_ord = db.get_live_order("agy:20261120:1540:AAPL:B:main")
    assert updated_ord is not None
    assert updated_ord["status"] == "filled"
    assert updated_ord["filled_avg_price"] == pytest.approx(200.20)

    db_pos = {p["symbol"]: p for p in db.get_live_positions()}
    assert set(db_pos) == {"AAPL", "SPY"}
    assert db_pos["AAPL"]["stop_price"] == pytest.approx(round(204.00 * 0.90, 2))
    assert db_pos["SPY"]["stop_price"] == pytest.approx(round(592.00 * 0.90, 2))

    events = db.get_daemon_events(daemon_name="agy-trader", event_type="reconcile")
    assert len(events) == 1
    assert events[0]["details"]["missing_stop_symbols"] == ["AAPL", "SPY"]


def test_emergency_flatten_and_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db = StateDB(tmp_path / "state.db")
    tc = _FakeTradingClient()
    clock = _FakeClock()

    tc.positions = [
        _FakePosition("AAPL", "10", "200.0", "201.0", "10.0", side="long"),
        _FakePosition("TSLA", "-5", "250.0", "249.0", "5.0", side="short"),
    ]
    open_stop = _FakeOrder("ord-1", "cid-1", "AAPL", "sell", "stop", "10", status="new", stop_price="190.0")
    tc.orders_by_id[open_stop.id] = open_stop
    tc.orders_by_cid[open_stop.client_order_id] = open_stop

    broker = AlpacaBroker(
        EnvSettings(alpaca_paper=True),
        db,
        trading_client=tc,
        sleep_fn=clock.sleep,
        now_fn=clock.now,
    )

    with pytest.raises(ValueError, match="confirm=True"):
        broker.emergency_flatten(confirm=False, reason="panic")
    with pytest.raises(ValueError, match="reason"):
        broker.emergency_flatten(confirm=True, reason="   ")

    summary = broker.emergency_flatten(confirm=True, reason="manual kill drill", actor="alice")
    assert summary["ok"] is True
    assert summary["paused_new_entries"] is True
    assert summary["canceled_orders"] == 1
    assert tc.cancel_all_called is True
    assert len(summary["close_orders"]) == 2

    closes_by_sym = {c["symbol"]: c for c in summary["close_orders"]}
    assert closes_by_sym["AAPL"]["side"] == "sell"
    assert closes_by_sym["AAPL"]["qty"] == pytest.approx(10.0)
    assert closes_by_sym["TSLA"]["side"] == "buy"
    assert closes_by_sym["TSLA"]["qty"] == pytest.approx(5.0)

    # ControlPlane paused & audited
    dials = ControlPlane(db).get_dials()
    assert dials.pause_new_entries is True
    audit = db.get_control_audit_log(limit=5)
    assert audit[0]["actor"] == "alice"
    assert "[EMERGENCY_FLATTEN]" in audit[0]["reason"]

    # CLI test: refuses without --confirm, succeeds with --confirm
    runner = CliRunner()
    cli_data = tmp_path / "cli_data"
    res_no_confirm = runner.invoke(
        app,
        [
            "emergency-flatten",
            "--reason",
            "drill",
            "--data-dir",
            str(cli_data),
            "--json",
        ],
    )
    assert res_no_confirm.exit_code == 1
    assert json.loads(res_no_confirm.stdout)["ok"] is False

    # Inject fake TradingClient via monkeypatch for CLI execution
    monkeypatch.setenv("ALPACA_API_KEY", "test-key")
    monkeypatch.setenv("ALPACA_SECRET_KEY", "test-secret")
    monkeypatch.setenv("ALPACA_PAPER", "true")
    monkeypatch.setattr(
        "agy_trader.execution.alpaca_broker.TradingClient",
        lambda **kwargs: _FakeTradingClient(),
    )
    monkeypatch.setattr(
        "agy_trader.execution.alpaca_broker.StockHistoricalDataClient",
        lambda **kwargs: _FakeQuoteClient(),
    )
    res_ok = runner.invoke(
        app,
        [
            "emergency-flatten",
            "--confirm",
            "--reason",
            "cli drill",
            "--actor",
            "cli-op",
            "--data-dir",
            str(cli_data),
            "--json",
        ],
    )
    assert res_ok.exit_code == 0, res_ok.output
    payload = json.loads(res_ok.stdout)
    assert payload["ok"] is True
    assert payload["paused_new_entries"] is True
    assert payload["actor"] == "cli-op"


# ---------------------------------------------------------------------------
# Gate D Adversarial Regression Tests
# ---------------------------------------------------------------------------


def test_long_to_short_flip_and_duplicate_same_side_distinct_client_order_ids(
    tmp_path: Path,
) -> None:
    """CRITICAL #1: Long->Short flip & same-(symbol,side,pass) batches never collide."""
    db = StateDB(tmp_path / "state.db")
    tc = _FakeTradingClient()
    clock = _FakeClock()

    def _fill_immediately(order: _FakeOrder, req: Any) -> None:
        order.status = "filled"
        order.filled_qty = order.qty
        order.filled_avg_price = "200.00"

    tc.on_submit = _fill_immediately
    broker = AlpacaBroker(
        EnvSettings(alpaca_paper=True),
        db,
        trading_client=tc,
        sleep_fn=clock.sleep,
        now_fn=clock.now,
    )

    verdicts = [
        _verdict("AAPL", OrderSide.sell, 10.0, 200.0, is_risk_reducing=True),
        _verdict("AAPL", OrderSide.sell, 5.0, 200.0, is_risk_reducing=False),
        _verdict("AAPL", OrderSide.sell, 3.0, 200.0, is_risk_reducing=False),
    ]
    report = broker.execute_verdicts(
        verdicts, session_date="2026-11-20", checkpoint="15:40", run_id="flip-run"
    )
    assert report.errors == []
    assert len(report.records) == 3
    cids = [r.client_order_id for r in report.records]
    assert len(set(cids)) == 3
    assert cids == [
        "agy:20261120:1540:AAPL:S:p1m0",
        "agy:20261120:1540:AAPL:S:p2m0",
        "agy:20261120:1540:AAPL:S:p2m1",
    ]
    assert all(len(c) <= 48 for c in cids)
    assert [req.qty for req in tc.submitted_requests] == [10.0, 5.0, 3.0]


def test_limit_cancel_pending_cancel_timeout_skips_market_fallback(tmp_path: Path) -> None:
    """CRITICAL #2: Never submit fallback MarketOrder if limit cancel stays pending_cancel."""
    db = StateDB(tmp_path / "state.db")
    clock = _FakeClock()

    class _StickyCancelClient(_FakeTradingClient):
        def cancel_order_by_id(self, order_id: str) -> None:
            self.canceled_ids.append(order_id)
            order = self.orders_by_id[order_id]
            order.status = "pending_cancel"

    tc = _StickyCancelClient()
    broker = AlpacaBroker(
        EnvSettings(alpaca_paper=True),
        db,
        trading_client=tc,
        limit_timeout_seconds=4.0,
        poll_interval_seconds=2.0,
        sleep_fn=clock.sleep,
        now_fn=clock.now,
    )

    report = broker.execute_verdicts(
        [_verdict("NVDA", OrderSide.buy, 10.0, 100.0, is_risk_reducing=False)],
        session_date="2026-11-20",
        checkpoint="15:40",
        run_id="sticky-cancel",
    )
    assert len(tc.submitted_requests) == 1
    assert isinstance(tc.submitted_requests[0], LimitOrderRequest)
    rec = report.records[0]
    assert rec.fallback_to_market is False
    assert rec.status == "pending_cancel"
    assert rec.error is not None and "pending_cancel" in rec.error
    assert len(report.errors) == 1
    stored = db.get_live_order(rec.client_order_id)
    assert stored is not None
    assert stored["status"] == "pending_cancel"


def test_sync_protective_stops_aborts_replacement_when_async_cancel_times_out(
    tmp_path: Path,
) -> None:
    """HIGH #3: Poll async cancels; abort replacement if stale stop cancel times out."""
    db = StateDB(tmp_path / "state.db")
    clock = _FakeClock()

    class _DelayedAndStickyCancelClient(_FakeTradingClient):
        def __init__(self) -> None:
            super().__init__()
            self.poll_counts: dict[str, int] = {}

        def cancel_order_by_id(self, order_id: str) -> None:
            self.canceled_ids.append(order_id)
            self.orders_by_id[order_id].status = "pending_cancel"

        def get_order_by_id(self, order_id: str) -> _FakeOrder:
            order = super().get_order_by_id(order_id)
            self.poll_counts[order_id] = self.poll_counts.get(order_id, 0) + 1
            # AAPL stale stop finishes canceling on 2nd poll; TSLA stays stuck in pending_cancel
            if order_id == "ord-aapl-stale" and self.poll_counts[order_id] >= 2:
                order.status = "canceled"
            return order

    tc = _DelayedAndStickyCancelClient()
    tc.positions = [
        _FakePosition("AAPL", "10", "200.0", "205.0", "50.0", side="long"),
        _FakePosition("TSLA", "-5", "250.0", "245.0", "25.0", side="short"),
    ]
    aapl_stale = _FakeOrder("ord-aapl-stale", "cid-a", "AAPL", "sell", "stop", "10", "new", stop_price="180.0")
    tsla_stale = _FakeOrder("ord-tsla-stale", "cid-t", "TSLA", "buy", "stop", "5", "new", stop_price="290.0")
    for o in (aapl_stale, tsla_stale):
        tc.orders_by_id[o.id] = o
        tc.orders_by_cid[o.client_order_id] = o

    broker = AlpacaBroker(
        EnvSettings(alpaca_paper=True),
        db,
        trading_client=tc,
        poll_interval_seconds=2.0,
        sleep_fn=clock.sleep,
        now_fn=clock.now,
    )
    res = broker.sync_protective_stops(
        {"AAPL": 195.0, "TSLA": 265.0},
        session_date="2026-11-20",
        run_id="async-cancel",
    )
    assert "AAPL" in res.submitted_stops
    assert "TSLA" not in res.submitted_stops
    assert any("TSLA" in e and "aborting replacement" in e for e in res.errors)
    assert [req.symbol for req in tc.submitted_requests] == ["AAPL"]


def test_emergency_flatten_waits_for_open_orders_to_drain(tmp_path: Path) -> None:
    """HIGH #3: emergency_flatten polls open orders until drained before closing positions."""
    db = StateDB(tmp_path / "state.db")
    clock = _FakeClock()

    class _AsyncDrainCancelClient(_FakeTradingClient):
        def __init__(self) -> None:
            super().__init__()
            self.open_polls = 0
            self.submitted_while_open = False

        def cancel_orders(self) -> list[dict[str, str]]:
            self.cancel_all_called = True
            for o in self.orders_by_id.values():
                o.status = "pending_cancel"
            return [{"id": o.id} for o in self.orders_by_id.values()]

        def get_orders(self, filter: Any = None) -> list[_FakeOrder]:
            self.open_polls += 1
            if self.open_polls >= 2:
                for o in self.orders_by_id.values():
                    if o.status == "pending_cancel":
                        o.status = "canceled"
            return super().get_orders(filter=filter)

        def submit_order(self, order_data: Any) -> _FakeOrder:
            if any(o.status == "pending_cancel" for o in self.orders_by_id.values()):
                self.submitted_while_open = True
            return super().submit_order(order_data)

    tc = _AsyncDrainCancelClient()
    tc.positions = [_FakePosition("AAPL", "10", "200.0", "201.0", "10.0", side="long")]
    open_ord = _FakeOrder("ord-open-1", "cid-open-1", "AAPL", "sell", "stop", "10", "new", stop_price="190.0")
    tc.orders_by_id[open_ord.id] = open_ord
    tc.orders_by_cid[open_ord.client_order_id] = open_ord

    broker = AlpacaBroker(
        EnvSettings(alpaca_paper=True),
        db,
        trading_client=tc,
        poll_interval_seconds=1.0,
        sleep_fn=clock.sleep,
        now_fn=clock.now,
    )
    res1 = broker.emergency_flatten(confirm=True, reason="drain test 1")
    assert res1["ok"] is True
    assert tc.submitted_while_open is False
    assert tc.open_polls >= 2

    # LOW #12: Back-to-back calls at exact same timestamp produce distinct client_order_ids
    res2 = broker.emergency_flatten(confirm=True, reason="drain test 2")
    assert res2["ok"] is True
    assert res1["close_orders"][0]["client_order_id"] != res2["close_orders"][0]["client_order_id"]


def test_sync_protective_stops_never_adopts_terminal_order_and_disambiguates(
    tmp_path: Path,
) -> None:
    """HIGH #4: Prior terminal stop order with same client_order_id is not adopted."""
    import hashlib

    db = StateDB(tmp_path / "state.db")
    tc = _FakeTradingClient()
    clock = _FakeClock()
    tc.positions = [_FakePosition("AAPL", "10", "200.0", "205.0", "50.0", side="long")]

    leg_tag = hashlib.sha1(b"same-run:195.00:10.000000").hexdigest()[:6]
    prior_cid = build_client_order_id(
        "2026-11-20", "stop", "AAPL", OrderSide.sell, leg=f"stp{leg_tag}"
    )
    prior_terminal = _FakeOrder(
        id="ord-prior-canceled",
        client_order_id=prior_cid,
        symbol="AAPL",
        side="sell",
        order_type="stop",
        qty="10",
        status="canceled",
        stop_price="195.00",
    )
    tc.orders_by_id[prior_terminal.id] = prior_terminal
    tc.orders_by_cid[prior_cid] = prior_terminal

    broker = AlpacaBroker(
        EnvSettings(alpaca_paper=True),
        db,
        trading_client=tc,
        sleep_fn=clock.sleep,
        now_fn=clock.now,
    )
    res = broker.sync_protective_stops(
        {"AAPL": 195.00}, session_date="2026-11-20", run_id="same-run"
    )
    assert res.submitted_stops["AAPL"] != "ord-prior-canceled"
    assert len(tc.submitted_requests) == 1
    assert tc.submitted_requests[0].client_order_id != prior_cid
    assert tc.submitted_requests[0].client_order_id.endswith("s1")


def test_reconcile_detects_undersized_and_orphan_stops_and_skips_clean_event(
    tmp_path: Path,
) -> None:
    """HIGH #5 & #6 & MEDIUM #8 & LOW #13/#15."""
    db = StateDB(tmp_path / "state.db")
    tc = _FakeTradingClient()
    clock = _FakeClock()

    seen_filters: list[Any] = []
    orig_get_orders = tc.get_orders

    def _capture_get_orders(filter: Any = None) -> list[_FakeOrder]:
        seen_filters.append(filter)
        return orig_get_orders(filter=filter)

    tc.get_orders = _capture_get_orders  # type: ignore[method-assign]

    # AAPL has 10 shares but only a 4-share stop (under-sized!), plus orphan stop on FLAT
    tc.positions = [_FakePosition("AAPL", "10", "200.0", "205.0", "50.0", side="long")]
    db.replace_live_positions(
        [
            {
                "symbol": "AAPL",
                "qty": 10.0,
                "avg_entry_price": 200.0,
                "market_price": 205.0,
                "unrealized_pnl": 50.0,
                "stop_order_id": "ord-under",
                "stop_price": 190.0,
            }
        ]
    )
    under_stop = _FakeOrder("ord-under", "cid-u", "AAPL", "sell", "stop", "4", "new", stop_price="190.0")
    orphan_stop = _FakeOrder("ord-orp", "cid-o", "FLAT", "sell", "stop", "5", "new", stop_price="50.0")
    for o in (under_stop, orphan_stop):
        tc.orders_by_id[o.id] = o
        tc.orders_by_cid[o.client_order_id] = o

    broker = AlpacaBroker(
        EnvSettings(alpaca_paper=True),
        db,
        trading_client=tc,
        sleep_fn=clock.sleep,
        now_fn=clock.now,
    )

    # First reconcile: missing_stop_symbols is empty, yet under-sized + orphan stops must repair!
    rec1 = broker.reconcile_with_broker(daemon_name="agy-trader")
    assert seen_filters[0].status == QueryOrderStatus.OPEN
    assert seen_filters[0].limit == 500
    assert rec1.missing_stop_symbols == []
    assert rec1.stop_sync_result is not None
    assert "ord-orp" in rec1.stop_sync_result.canceled_orphans
    assert "ord-under" in rec1.stop_sync_result.canceled_stale
    assert "AAPL" in rec1.stop_sync_result.submitted_stops
    # Preserved intended stop price (190.00) while resizing qty to 10.0
    assert tc.submitted_requests[-1].qty == pytest.approx(10.0)
    assert tc.submitted_requests[-1].stop_price == pytest.approx(190.00)
    assert len(db.get_daemon_events(event_type="reconcile")) == 1

    # Second reconcile with clean state: must NOT spam daemon_events when record_if_clean=False
    rec2 = broker.reconcile_with_broker(daemon_name="agy-trader")
    assert rec2.stop_sync_result is None
    assert len(db.get_daemon_events(event_type="reconcile")) == 1

    # Explicit record_if_clean=True (e.g. startup boot) records event
    broker.reconcile_with_broker(daemon_name="agy-trader", record_if_clean=True)
    assert len(db.get_daemon_events(event_type="reconcile")) == 2

    # LOW #15: Dust position (< 1e-5) skips stop submission cleanly
    tc.positions = [_FakePosition("DUST", "0.000001", "100.0", "100.0", "0.0", side="long")]
    dust_res = broker.sync_protective_stops({}, session_date="2026-11-20", run_id="dust")
    assert dust_res.submitted_stops == {}
    assert any("DUST" in w and "dust" in w for w in dust_res.warnings)

    # LOW #13: reconcile_with_broker enforces double-lock
    broker.settings.alpaca_paper = False
    with pytest.raises(ValueError, match="double-lock"):
        broker.reconcile_with_broker()


def test_pass1_failure_gates_pass2_and_preserves_submitted_status_on_exception(
    tmp_path: Path,
) -> None:
    """MEDIUM #9 & #10."""
    db = StateDB(tmp_path / "state.db")
    clock = _FakeClock()

    class _RejectPass1AndCrashOnPollClient(_FakeTradingClient):
        def submit_order(self, order_data: Any) -> _FakeOrder:
            order = super().submit_order(order_data)
            if order.symbol == "MSFT":
                order.status = "rejected"
            return order

    tc = _RejectPass1AndCrashOnPollClient()
    broker = AlpacaBroker(
        EnvSettings(alpaca_paper=True),
        db,
        trading_client=tc,
        sleep_fn=clock.sleep,
        now_fn=clock.now,
    )

    # Pass-1 MSFT rejection gates Pass-2 AAPL entry
    rep = broker.execute_verdicts(
        [
            _verdict("MSFT", OrderSide.sell, 5.0, 400.0, is_risk_reducing=True),
            _verdict("AAPL", OrderSide.buy, 10.0, 200.0, is_risk_reducing=False),
        ],
        session_date="2026-11-20",
        checkpoint="15:40",
        run_id="gate-run",
    )
    assert [r.symbol for r in rep.records] == ["MSFT", "AAPL"]
    assert rep.records[1].status == "skipped_pass1_gate"
    assert len(tc.submitted_requests) == 1  # AAPL never submitted!

    # MEDIUM #10: Exception raised during polling after limit order already submitted preserves
    # broker status ("accepted") in live_orders rather than clobbering to "error".
    class _CrashDuringPollClient(_FakeTradingClient):
        def submit_order(self, order_data: Any) -> _FakeOrder:
            order = super().submit_order(order_data)
            order.status = "accepted"
            return order

        def get_order_by_id(self, order_id: str) -> _FakeOrder:
            raise RuntimeError("transient network drop during poll")

    tc2 = _CrashDuringPollClient()
    broker2 = AlpacaBroker(
        EnvSettings(alpaca_paper=True),
        db,
        trading_client=tc2,
        sleep_fn=clock.sleep,
        now_fn=clock.now,
    )
    rep2 = broker2.execute_verdicts(
        [_verdict("NVDA", OrderSide.buy, 5.0, 120.0, is_risk_reducing=False)],
        session_date="2026-11-20",
        checkpoint="15:40",
        run_id="poll-crash",
    )
    assert rep2.records[0].status == "accepted"
    assert rep2.records[0].error is not None
    stored = db.get_live_order("agy:20261120:1540:NVDA:B:p2m0")
    assert stored is not None
    assert stored["status"] == "accepted"


def test_alpaca_broker_context_manager_closes_only_owned_sessions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MEDIUM #7: close() closes owned SDK client sessions and leaves injected clients open."""
    db = StateDB(tmp_path / "state.db")

    class _DummySession:
        def __init__(self) -> None:
            self.closed = False

        def close(self) -> None:
            self.closed = True

    class _OwnedClient:
        def __init__(self, **kwargs: Any) -> None:
            self._session = _DummySession()

    created_clients: list[_OwnedClient] = []

    def _make_client(**kwargs: Any) -> _OwnedClient:
        c = _OwnedClient(**kwargs)
        created_clients.append(c)
        return c

    monkeypatch.setattr("agy_trader.execution.alpaca_broker.TradingClient", _make_client)
    monkeypatch.setattr("agy_trader.execution.alpaca_broker.StockHistoricalDataClient", _make_client)

    with AlpacaBroker(EnvSettings(alpaca_api_key="k", alpaca_secret_key="s"), db):
        assert len(created_clients) == 2
        assert all(not c._session.closed for c in created_clients)
    assert all(c._session.closed for c in created_clients)

    injected_tc = _OwnedClient()
    injected_qc = _OwnedClient()
    with AlpacaBroker(
        EnvSettings(alpaca_paper=True),
        db,
        trading_client=injected_tc,
        quote_client=injected_qc,
    ):
        pass
    assert injected_tc._session.closed is False
    assert injected_qc._session.closed is False


def test_software_stop_preservation_and_non_widening_ratchet(tmp_path: Path) -> None:
    db = StateDB(tmp_path / "state.db")
    tc = _FakeTradingClient()
    clock = _FakeClock()

    tc.positions = [_FakePosition("MINI", "0.45", "500.00", "505.00", "2.25", side="long")]
    broker = AlpacaBroker(
        EnvSettings(alpaca_paper=True),
        db,
        trading_client=tc,
        sleep_fn=clock.sleep,
        now_fn=clock.now,
    )

    # Initial sync establishes software stop at 475.00 with zero broker submits
    res1 = broker.sync_protective_stops(
        {"MINI": 475.00}, session_date="2026-11-20", run_id="sw-init"
    )
    assert res1.software_stops == {"MINI": pytest.approx(475.00)}
    assert tc.submitted_requests == []

    # Clean reconcile preserves stop_order_id="software" and stop_price=475.00 without spamming events
    rec1 = broker.reconcile_with_broker(daemon_name="trader", record_if_clean=False)
    assert rec1.stop_sync_result is None
    assert rec1.missing_stop_symbols == []
    live = {p["symbol"]: p for p in db.get_live_positions()}
    assert live["MINI"]["stop_order_id"] == "software"
    assert live["MINI"]["stop_price"] == pytest.approx(475.00)
    assert len(db.get_daemon_events(daemon_name="trader", event_type="reconcile")) == 0

    # Sync with LOWER desired_px (460.00) must NEVER widen below 475.00
    res_no_widen = broker.sync_protective_stops(
        {"MINI": 460.00}, session_date="2026-11-20", run_id="sw-nowiden"
    )
    assert res_no_widen.software_stops["MINI"] == pytest.approx(475.00)
    assert db.get_live_positions()[0]["stop_price"] == pytest.approx(475.00)

    # Sync with HIGHER desired_px (485.00) ratchets up to 485.00
    res_ratchet = broker.sync_protective_stops(
        {"MINI": 485.00}, session_date="2026-11-20", run_id="sw-ratchet"
    )
    assert res_ratchet.software_stops["MINI"] == pytest.approx(485.00)
    assert db.get_live_positions()[0]["stop_price"] == pytest.approx(485.00)

    # Stray broker stop on sub-1.0 position is detected, canceled, and software stop preserved
    stray = _FakeOrder("ord-stray-mini", "cid-stray", "MINI", "sell", "stop", "1", "new", stop_price="470.00")
    tc.orders_by_id[stray.id] = stray
    tc.orders_by_cid[stray.client_order_id] = stray
    rec_stray = broker.reconcile_with_broker(daemon_name="trader", record_if_clean=False)
    assert rec_stray.stop_sync_result is not None
    assert "ord-stray-mini" in rec_stray.stop_sync_result.canceled_stale
    assert db.get_live_positions()[0]["stop_order_id"] == "software"
    assert db.get_live_positions()[0]["stop_price"] == pytest.approx(485.00)


def test_hybrid_transition_after_gtc_stop_fill_and_software_execution(tmp_path: Path) -> None:
    db = StateDB(tmp_path / "state.db")
    tc = _FakeTradingClient()
    clock = _FakeClock()

    def _fill_market(order: _FakeOrder, req: Any) -> None:
        if isinstance(req, MarketOrderRequest):
            order.status = "filled"
            order.filled_qty = order.qty
            order.filled_avg_price = "94.45"

    tc.on_submit = _fill_market

    # Start with hybrid 5.75 NVDA and resting 5.0-share GTC stop at 95.00
    tc.positions = [_FakePosition("NVDA", "5.75", "100.00", "102.00", "11.50", side="long")]
    gtc_stop = _FakeOrder(
        "ord-nvda-5", "cid-nvda-5", "NVDA", "sell", "stop", "5", "new", stop_price="95.00"
    )
    tc.orders_by_id[gtc_stop.id] = gtc_stop
    tc.orders_by_cid[gtc_stop.client_order_id] = gtc_stop

    broker = AlpacaBroker(
        EnvSettings(alpaca_paper=True),
        db,
        trading_client=tc,
        limit_timeout_seconds=0.0,
        poll_interval_seconds=0.0,
        sleep_fn=clock.sleep,
        now_fn=clock.now,
    )
    sync_res = broker.sync_protective_stops(
        {"NVDA": 95.00}, session_date="2026-11-20", run_id="hybrid-1"
    )
    assert sync_res.kept_stops == {"NVDA": "ord-nvda-5"}
    assert sync_res.software_stops == {"NVDA": pytest.approx(95.00)}

    # Broker GTC stop fills 5 shares, leaving 0.75 shares on broker with NO open broker stop
    gtc_stop.status = "filled"
    gtc_stop.filled_qty = "5"
    gtc_stop.filled_avg_price = "95.00"
    tc.positions = [_FakePosition("NVDA", "0.75", "100.00", "94.50", "-4.12", side="long")]

    rec = broker.reconcile_with_broker(daemon_name="trader", record_if_clean=False)
    assert rec.missing_stop_symbols == []
    live = {p["symbol"]: p for p in db.get_live_positions()}
    assert live["NVDA"]["stop_order_id"] == "software"
    assert live["NVDA"]["stop_price"] == pytest.approx(95.00)

    # Mark above stop -> no trigger
    res_hold = broker.evaluate_and_execute_software_stops(
        {"NVDA": 96.00}, session_date="2026-11-20", run_id="sw-hold", market_open=True
    )
    assert res_hold.checked_symbols == ["NVDA"]
    assert res_hold.triggered == []
    assert tc.submitted_requests == []

    # Mark breaches stop (94.50 <= 95.00) -> executes MarketOrderRequest(DAY) for 0.75 shares
    res_trig = broker.evaluate_and_execute_software_stops(
        {"NVDA": 94.50}, session_date="2026-11-20", run_id="sw-trig", market_open=True
    )
    assert len(res_trig.triggered) == 1
    ex = res_trig.triggered[0]
    assert ex.symbol == "NVDA"
    assert ex.qty == pytest.approx(0.75)
    assert ex.trigger_price == pytest.approx(94.50)
    assert ex.stop_price == pytest.approx(95.00)
    assert ex.status == "filled"
    assert ex.filled_qty == pytest.approx(0.75)
    assert ex.filled_avg_price == pytest.approx(94.45)

    assert len(tc.submitted_requests) == 1
    req = tc.submitted_requests[0]
    assert isinstance(req, MarketOrderRequest)
    assert req.qty == pytest.approx(0.75)
    assert req.side == AlpacaOrderSide.SELL
    assert req.time_in_force == TimeInForce.DAY


def test_hybrid_race_safety_open_gtc_stop_and_duplicate_sell_protection(tmp_path: Path) -> None:
    db = StateDB(tmp_path / "state.db")
    tc = _FakeTradingClient()
    clock = _FakeClock()

    # NVDA has 5.75 shares with an OPEN 5.0-share GTC stop at 95.00 while mark drops to 94.50
    tc.positions = [_FakePosition("NVDA", "5.75", "100.00", "94.50", "-31.62", side="long")]
    gtc_stop = _FakeOrder(
        "ord-nvda-open", "cid-nvda-open", "NVDA", "sell", "stop", "5", "new", stop_price="95.00"
    )
    tc.orders_by_id[gtc_stop.id] = gtc_stop
    tc.orders_by_cid[gtc_stop.client_order_id] = gtc_stop

    broker = AlpacaBroker(
        EnvSettings(alpaca_paper=True),
        db,
        trading_client=tc,
        limit_timeout_seconds=0.0,
        poll_interval_seconds=0.0,
        sleep_fn=clock.sleep,
        now_fn=clock.now,
    )
    broker.sync_protective_stops({"NVDA": 95.00}, session_date="2026-11-20", run_id="race-1")
    tc.submitted_requests.clear()

    # Software stop MUST sell ONLY the unprotected 0.75 remainder (never 5.75!)
    res = broker.evaluate_and_execute_software_stops(
        {"NVDA": 94.50}, session_date="2026-11-20", run_id="race-exec", market_open=True
    )
    assert len(res.triggered) == 1
    assert res.triggered[0].qty == pytest.approx(0.75)
    assert len(tc.submitted_requests) == 1
    assert tc.submitted_requests[0].qty == pytest.approx(0.75)

    # While that 0.75 sell order is still open (5.0 + 0.75 = 5.75 covered), re-evaluating submits ZERO orders
    res_dup = broker.evaluate_and_execute_software_stops(
        {"NVDA": 94.00}, session_date="2026-11-20", run_id="race-exec-2", market_open=True
    )
    assert res_dup.triggered == []
    assert len(tc.submitted_requests) == 1


def test_software_stop_market_closed_and_blackout_rails(tmp_path: Path) -> None:
    db = StateDB(tmp_path / "state.db")
    tc = _FakeTradingClient()
    clock = _FakeClock()
    env_p = tmp_path / ".env"
    env_p.write_text('BLACKOUT_PERIOD="ACME"\n', encoding="utf-8")
    repo_config_dir = Path(__file__).resolve().parents[1] / "config"

    tc.positions = [
        _FakePosition("ACME", "0.40", "100.00", "80.00", "-8.00", side="long"),
        _FakePosition("AAPL", "0.50", "100.00", "85.00", "-7.50", side="long"),
    ]
    db.replace_live_positions(
        [
            {
                "symbol": "ACME",
                "qty": 0.40,
                "avg_entry_price": 100.0,
                "market_price": 80.0,
                "unrealized_pnl": -8.0,
                "stop_order_id": "software",
                "stop_price": 90.0,
            },
            {
                "symbol": "AAPL",
                "qty": 0.50,
                "avg_entry_price": 100.0,
                "market_price": 85.0,
                "unrealized_pnl": -7.5,
                "stop_order_id": "software",
                "stop_price": 90.0,
            },
        ]
    )

    broker = AlpacaBroker(
        EnvSettings(alpaca_paper=True),
        db,
        trading_client=tc,
        limit_timeout_seconds=0.0,
        poll_interval_seconds=0.0,
        sleep_fn=clock.sleep,
        now_fn=clock.now,
        env_file=env_p,
        config_dir=repo_config_dir,
    )

    # 1) Market closed (both explicit market_open=False and fail-closed default) -> ZERO triggers
    res_default = broker.evaluate_and_execute_software_stops(
        {"ACME": 80.0, "AAPL": 85.0},
        session_date="2026-11-20",
        run_id="sw-default",
    )
    assert res_default.triggered == []
    assert res_default.checked_symbols == []

    res_closed = broker.evaluate_and_execute_software_stops(
        {"ACME": 80.0, "AAPL": 85.0},
        session_date="2026-11-20",
        run_id="sw-closed",
        market_open=False,
    )
    assert res_closed.triggered == []
    assert res_closed.checked_symbols == []
    assert tc.submitted_requests == []

    # 2) Market open with ACME frozen -> ACME untouched, in-universe AAPL triggers normally
    res_open = broker.evaluate_and_execute_software_stops(
        {"ACME": 80.0, "AAPL": 85.0},
        session_date="2026-11-20",
        run_id="sw-open",
        market_open=True,
    )
    assert res_open.untouched_blackout_positions == ["ACME"]
    assert res_open.checked_symbols == ["AAPL"]
    assert [t.symbol for t in res_open.triggered] == ["AAPL"]
    assert [r.symbol for r in tc.submitted_requests] == ["AAPL"]

    # 3) Global blackout halt (malformed .env) -> ZERO triggers, all positions untouched
    tc.submitted_requests.clear()
    env_p.write_text('BLACKOUT_PERIOD="ACME;DROP"\n', encoding="utf-8")
    res_halt = broker.evaluate_and_execute_software_stops(
        {"ACME": 80.0, "AAPL": 85.0},
        session_date="2026-11-20",
        run_id="sw-halt",
        market_open=True,
    )
    assert res_halt.triggered == []
    assert res_halt.untouched_blackout_positions == ["AAPL", "ACME"]
    assert tc.submitted_requests == []


def test_software_stop_toctou_fill_and_qty_available_cap(tmp_path: Path) -> None:
    """CRITICAL #1: Open orders fetched before positions + qty_available prevents double-sell."""
    db = StateDB(tmp_path / "state.db")
    clock = _FakeClock()

    class _ToctouTradingClient(_FakeTradingClient):
        def get_all_positions(self) -> list[_FakePosition]:
            # Simulate GTC stop filling AFTER get_orders() already returned the 5-share GTC stop!
            return [_FakePosition("NVDA", "0.75", "100.00", "94.50", "-4.12", side="long")]

    tc = _ToctouTradingClient()
    gtc_stop = _FakeOrder("ord-nvda-gtc", "cid-nvda-gtc", "NVDA", "sell", "stop", "5", "new", stop_price="95.00")
    tc.orders_by_id[gtc_stop.id] = gtc_stop
    tc.orders_by_cid[gtc_stop.client_order_id] = gtc_stop
    db.replace_live_positions(
        [
            {
                "symbol": "NVDA",
                "qty": 5.75,
                "avg_entry_price": 100.0,
                "market_price": 94.5,
                "unrealized_pnl": -31.62,
                "stop_order_id": "ord-nvda-gtc",
                "stop_price": 95.0,
            }
        ]
    )

    broker = AlpacaBroker(
        EnvSettings(alpaca_paper=True),
        db,
        trading_client=tc,
        limit_timeout_seconds=0.0,
        poll_interval_seconds=0.0,
        sleep_fn=clock.sleep,
        now_fn=clock.now,
    )
    res_toctou = broker.evaluate_and_execute_software_stops(
        {"NVDA": 94.50}, session_date="2026-11-20", run_id="toctou", market_open=True
    )
    assert res_toctou.triggered == []
    assert tc.submitted_requests == []

    # Now test qty_available cap even when open_orders is stale/empty
    tc2 = _FakeTradingClient()
    tc2.positions = [
        _FakePosition("NVDA", "5.75", "100.00", "94.50", "-31.62", side="long", qty_available="0.75")
    ]
    broker2 = AlpacaBroker(
        EnvSettings(alpaca_paper=True),
        db,
        trading_client=tc2,
        limit_timeout_seconds=0.0,
        poll_interval_seconds=0.0,
        sleep_fn=clock.sleep,
        now_fn=clock.now,
    )
    res_cap = broker2.evaluate_and_execute_software_stops(
        {"NVDA": 94.50}, session_date="2026-11-20", run_id="cap", market_open=True
    )
    assert len(res_cap.triggered) == 1
    assert res_cap.triggered[0].qty == pytest.approx(0.75)


def test_partially_filled_gtc_stop_is_kept_not_canceled(tmp_path: Path) -> None:
    """CRITICAL #4: Actively partially_filled GTC stop matches remaining qty (qty - filled_qty)."""
    db = StateDB(tmp_path / "state.db")
    tc = _FakeTradingClient()
    clock = _FakeClock()

    # 3 of 5 shares filled -> broker position is now 2.75 (target_qty=2.0), stop remaining is 5-3=2.0!
    tc.positions = [_FakePosition("NVDA", "2.75", "100.00", "95.00", "-13.75", side="long")]
    partial_stop = _FakeOrder(
        "ord-nvda-partial",
        "cid-nvda-partial",
        "NVDA",
        "sell",
        "stop",
        "5",
        status="partially_filled",
        filled_qty="3",
        stop_price="95.00",
    )
    tc.orders_by_id[partial_stop.id] = partial_stop
    tc.orders_by_cid[partial_stop.client_order_id] = partial_stop

    broker = AlpacaBroker(
        EnvSettings(alpaca_paper=True),
        db,
        trading_client=tc,
        sleep_fn=clock.sleep,
        now_fn=clock.now,
    )
    rec = broker.reconcile_with_broker(daemon_name="trader", record_if_clean=False)
    assert rec.stop_sync_result is None
    assert tc.canceled_ids == []

    sync_res = broker.sync_protective_stops(
        {"NVDA": 95.00}, session_date="2026-11-20", run_id="partial-keep"
    )
    assert sync_res.kept_stops == {"NVDA": "ord-nvda-partial"}
    assert tc.canceled_ids == []
    assert tc.submitted_requests == []


def test_gtc_stop_submit_failure_preserves_stop_price_and_software_stop_rescues(
    tmp_path: Path,
) -> None:
    """CRITICAL #2: Failed GTC stop submit preserves stop_price in StateDB and software stop rescues."""
    db = StateDB(tmp_path / "state.db")
    tc = _FakeTradingClient()
    tc.reject_stop_above_market = True
    clock = _FakeClock()

    # AAPL gapped below desired 190.00 stop (market_price=180.00) -> StopOrderRequest fails!
    tc.positions = [_FakePosition("AAPL", "10", "200.00", "180.00", "-200.00", side="long")]
    broker = AlpacaBroker(
        EnvSettings(alpaca_paper=True),
        db,
        trading_client=tc,
        limit_timeout_seconds=0.0,
        poll_interval_seconds=0.0,
        sleep_fn=clock.sleep,
        now_fn=clock.now,
    )

    sync_res = broker.sync_protective_stops(
        {"AAPL": 190.00}, session_date="2026-11-20", run_id="gap-fail"
    )
    assert sync_res.submitted_stops == {}
    assert any("AAPL" in e for e in sync_res.errors)
    live = {p["symbol"]: p for p in db.get_live_positions()}
    assert live["AAPL"]["stop_order_id"] is None
    assert live["AAPL"]["stop_price"] == pytest.approx(190.00)

    # Software stop sees stop_order_id=None with persisted stop_price=190.00 and rescues at 180.00!
    rescue = broker.evaluate_and_execute_software_stops(
        {"AAPL": 180.00}, session_date="2026-11-20", run_id="rescue", market_open=True
    )
    assert len(rescue.triggered) == 1
    assert rescue.triggered[0].symbol == "AAPL"
    assert rescue.triggered[0].qty == pytest.approx(10.0)


def test_reconcile_preserves_same_side_stop_and_blocks_short_to_long_flip_contamination(
    tmp_path: Path,
) -> None:
    """HIGH #5 & #6: Reconcile reuses same-side stop_price without widening; side-flip never inherits."""
    db = StateDB(tmp_path / "state.db")
    tc = _FakeTradingClient()
    clock = _FakeClock()

    # AAPL had tighter stop 195.00 in DB while broker lost the GTC stop; market=200.00 -> must NOT widen to 180.00
    # MINI flipped from SHORT -10 (stop 550.00) to fractional LONG +0.45 -> must NOT inherit 550.00!
    db.replace_live_positions(
        [
            {
                "symbol": "AAPL",
                "qty": 10.0,
                "avg_entry_price": 190.0,
                "market_price": 200.0,
                "unrealized_pnl": 100.0,
                "stop_order_id": "old-aapl",
                "stop_price": 195.0,
            },
            {
                "symbol": "MINI",
                "qty": -10.0,
                "avg_entry_price": 500.0,
                "market_price": 490.0,
                "unrealized_pnl": 100.0,
                "stop_order_id": "old-mini-short",
                "stop_price": 550.0,
            },
        ]
    )
    tc.positions = [
        _FakePosition("AAPL", "10", "190.00", "200.00", "100.00", side="long"),
        _FakePosition("MINI", "0.45", "500.00", "505.00", "2.25", side="long"),
    ]
    broker = AlpacaBroker(
        EnvSettings(alpaca_paper=True),
        db,
        trading_client=tc,
        sleep_fn=clock.sleep,
        now_fn=clock.now,
    )

    rec = broker.reconcile_with_broker(daemon_name="trader", record_if_clean=False)
    assert set(rec.missing_stop_symbols) == {"AAPL", "MINI"}
    live = {p["symbol"]: p for p in db.get_live_positions()}
    assert live["AAPL"]["stop_price"] == pytest.approx(195.00)
    # MINI fell back to conservative 0.90 * 505 = 454.50 instead of inheriting 550.00 from short!
    assert live["MINI"]["stop_price"] == pytest.approx(454.50)

    # Also verify sync_protective_stops ignores opposite-side DB stop on side flip
    db.replace_live_positions(
        [
            {
                "symbol": "MINI",
                "qty": -10.0,
                "avg_entry_price": 500.0,
                "market_price": 490.0,
                "unrealized_pnl": 100.0,
                "stop_order_id": "old-mini-short",
                "stop_price": 550.0,
            }
        ]
    )
    tc.positions = [_FakePosition("MINI", "0.45", "500.00", "505.00", "2.25", side="long")]
    sync_flip = broker.sync_protective_stops(
        {"MINI": 475.00}, session_date="2026-11-20", run_id="flip-sync"
    )
    assert sync_flip.software_stops["MINI"] == pytest.approx(475.00)


def test_cross_tick_idempotency_and_sub_dollar_partial_skip(tmp_path: Path) -> None:
    """HIGH #8: Cross-tick client_order_id adopts open orders; < $1 partial remainder skipped."""
    db = StateDB(tmp_path / "state.db")
    tc = _FakeTradingClient()
    clock = _FakeClock()

    # 1) Open software stop order from prior tick (even with different run_id) is adopted, NOT duplicated
    tc.positions = [_FakePosition("MINI", "0.45", "500.00", "470.00", "-13.50", side="long")]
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
            }
        ]
    )
    broker = AlpacaBroker(
        EnvSettings(alpaca_paper=True),
        db,
        trading_client=tc,
        limit_timeout_seconds=0.0,
        poll_interval_seconds=0.0,
        sleep_fn=clock.sleep,
        now_fn=clock.now,
    )
    res1 = broker.evaluate_and_execute_software_stops(
        {"MINI": 470.0}, session_date="2026-11-20", run_id="tick-1", market_open=True
    )
    assert len(res1.triggered) == 1
    cid1 = res1.triggered[0].client_order_id

    # Simulate _fetch_open_orders temporarily omitting the open order while get_order_by_client_id finds it
    orig_get_orders = tc.get_orders
    tc.get_orders = lambda filter=None: []  # type: ignore[method-assign]
    res2 = broker.evaluate_and_execute_software_stops(
        {"MINI": 469.0}, session_date="2026-11-20", run_id="tick-2-different", market_open=True
    )
    tc.get_orders = orig_get_orders  # type: ignore[method-assign]
    assert len(res2.triggered) == 1
    assert res2.triggered[0].client_order_id == cid1
    assert len(tc.submitted_requests) == 1  # Zero duplicate submit!

    # 2) Sub-$1 partial fractional remainder (0.005 * $100 = $0.50) while 5.0 GTC stop rests -> skipped
    tc2 = _FakeTradingClient()
    tc2.positions = [_FakePosition("NVDA", "5.005", "100.00", "94.00", "-30.00", side="long")]
    gtc = _FakeOrder("ord-5", "cid-5", "NVDA", "sell", "stop", "5", "new", stop_price="95.00")
    tc2.orders_by_id[gtc.id] = gtc
    tc2.orders_by_cid[gtc.client_order_id] = gtc
    db2 = StateDB(tmp_path / "state2.db")
    db2.replace_live_positions(
        [
            {
                "symbol": "NVDA",
                "qty": 5.005,
                "avg_entry_price": 100.0,
                "market_price": 94.0,
                "unrealized_pnl": -30.0,
                "stop_order_id": "ord-5",
                "stop_price": 95.0,
            }
        ]
    )
    broker2 = AlpacaBroker(
        EnvSettings(alpaca_paper=True),
        db2,
        trading_client=tc2,
        limit_timeout_seconds=0.0,
        poll_interval_seconds=0.0,
        sleep_fn=clock.sleep,
        now_fn=clock.now,
    )
    res_sub1 = broker2.evaluate_and_execute_software_stops(
        {"NVDA": 94.0}, session_date="2026-11-20", run_id="sub1", market_open=True
    )
    assert res_sub1.triggered == []
    assert tc2.submitted_requests == []

    # Once GTC fills and 0.005 is the ENTIRE position (full close), it DOES submit!
    gtc.status = "filled"
    gtc.filled_qty = "5"
    tc2.positions = [_FakePosition("NVDA", "0.005", "100.00", "94.00", "-0.03", side="long")]
    res_full = broker2.evaluate_and_execute_software_stops(
        {"NVDA": 94.0}, session_date="2026-11-20", run_id="sub1-full", market_open=True
    )
    assert len(res_full.triggered) == 1
    assert res_full.triggered[0].qty == pytest.approx(0.005)


# ---------------------------------------------------------------------------
# GTC Stop Lock Release (Alpaca 40310000 held_for_orders & wash-trade) Tests
# ---------------------------------------------------------------------------


def test_execute_verdicts_releases_gtc_stop_locking_pass1_exit_and_trim(tmp_path: Path) -> None:
    """Alpaca 40310000 regression: Pass-1 full exit & partial trim cancel locking GTC stops first."""
    db = StateDB(tmp_path / "state.db")
    tc = _FakeTradingClient()
    tc.enforce_alpaca_order_locks = True
    clock = _FakeClock()

    # Exact Dec 4 / Dec 7 scenario:
    # - MDT: 28 shares fully locked by resting 28-share GTC stop -> Pass-1 full exit (SELL 28)
    # - AAPL: 22 shares fully locked by resting 22-share GTC stop -> Pass-1 partial trim (SELL 5)
    # - AMGN: Pass-2 fresh entry (BUY 10) -> must NOT be gated once Pass-1 succeeds!
    tc.positions = [
        _FakePosition("MDT", "28", "80.00", "85.00", "140.00", side="long"),
        _FakePosition("AAPL", "22", "250.00", "290.00", "880.00", side="long"),
    ]
    mdt_stop = _FakeOrder("ord-mdt-stp", "cid-mdt-stp", "MDT", "sell", "stop", "28", "new", stop_price="77.81")
    aapl_stop = _FakeOrder("ord-aapl-stp", "cid-aapl-stp", "AAPL", "sell", "stop", "22", "new", stop_price="270.99")
    for o in (mdt_stop, aapl_stop):
        tc.orders_by_id[o.id] = o
        tc.orders_by_cid[o.client_order_id] = o

    db.replace_live_positions(
        [
            {
                "symbol": "MDT",
                "qty": 28.0,
                "avg_entry_price": 80.0,
                "market_price": 85.0,
                "unrealized_pnl": 140.0,
                "stop_order_id": "ord-mdt-stp",
                "stop_price": 77.81,
            },
            {
                "symbol": "AAPL",
                "qty": 22.0,
                "avg_entry_price": 250.0,
                "market_price": 290.0,
                "unrealized_pnl": 880.0,
                "stop_order_id": "ord-aapl-stp",
                "stop_price": 270.99,
            },
        ]
    )

    def _fill_and_update_positions(order: _FakeOrder, req: Any) -> None:
        if isinstance(req, StopOrderRequest):
            return
        order.status = "filled"
        order.filled_qty = order.qty
        order.filled_avg_price = order.limit_price or "100.00"
        qty_f = float(order.qty)
        if order.symbol == "MDT" and order.side == "sell":
            tc.positions = [p for p in tc.positions if p.symbol != "MDT"]
        elif order.symbol == "AAPL" and order.side == "sell":
            for p in tc.positions:
                if p.symbol == "AAPL":
                    p.qty = str(float(p.qty) - qty_f)
        elif order.symbol == "AMGN" and order.side == "buy":
            tc.positions.append(
                _FakePosition("AMGN", str(qty_f), "300.00", "300.00", "0.00", side="long")
            )

    tc.on_submit = _fill_and_update_positions

    broker = AlpacaBroker(
        EnvSettings(alpaca_paper=True),
        db,
        trading_client=tc,
        sleep_fn=clock.sleep,
        now_fn=clock.now,
    )

    verdicts = [
        _verdict("MDT", OrderSide.sell, 28.0, 85.0, is_risk_reducing=True),
        _verdict("AAPL", OrderSide.sell, 5.0, 290.0, is_risk_reducing=True),
        _verdict("AMGN", OrderSide.buy, 10.0, 300.0, is_risk_reducing=False, stop_loss_price=260.0),
    ]
    report = broker.execute_verdicts(
        verdicts, session_date="2026-12-07", checkpoint="1540", run_id="rebal-dec7"
    )

    assert report.errors == []
    assert [r.symbol for r in report.records] == ["MDT", "AAPL", "AMGN"]
    assert all(r.status == "filled" for r in report.records)
    assert set(tc.canceled_ids) == {"ord-mdt-stp", "ord-aapl-stp"}

    # Post-execution stop sync re-attaches resized 17-share stop on AAPL (preserving 270.99)
    # and new 10-share stop on AMGN, with zero stops on exited MDT.
    sync_res = broker.sync_protective_stops(
        {"AAPL": 270.99, "AMGN": 260.0},
        session_date="2026-12-07",
        run_id="rebal-dec7",
    )
    assert sync_res.errors == []
    assert set(sync_res.submitted_stops) == {"AAPL", "AMGN"}
    stop_reqs = {r.symbol: r for r in tc.submitted_requests if isinstance(r, StopOrderRequest)}
    assert stop_reqs["AAPL"].qty == pytest.approx(17.0)
    assert stop_reqs["AAPL"].stop_price == pytest.approx(270.99)
    assert stop_reqs["AMGN"].qty == pytest.approx(10.0)
    assert "MDT" not in stop_reqs


def test_execute_verdicts_hybrid_fractional_trim_unlock_threshold(tmp_path: Path) -> None:
    """Hybrid 5.75 long + 5.0 GTC stop: 0.50 trim keeps stop; 2.0 trim cancels stop first."""
    db = StateDB(tmp_path / "state.db")
    tc = _FakeTradingClient()
    tc.enforce_alpaca_order_locks = True
    clock = _FakeClock()

    tc.positions = [_FakePosition("NVDA", "5.75", "100.00", "110.00", "57.50", side="long")]
    gtc = _FakeOrder("ord-nvda-5", "cid-nvda-5", "NVDA", "sell", "stop", "5", "new", stop_price="95.00")
    tc.orders_by_id[gtc.id] = gtc
    tc.orders_by_cid[gtc.client_order_id] = gtc

    def _fill(order: _FakeOrder, req: Any) -> None:
        order.status = "filled"
        order.filled_qty = order.qty
        order.filled_avg_price = order.limit_price or "110.00"
        tc.positions[0].qty = str(round(float(tc.positions[0].qty) - float(order.qty), 6))

    tc.on_submit = _fill
    broker = AlpacaBroker(
        EnvSettings(alpaca_paper=True),
        db,
        trading_client=tc,
        sleep_fn=clock.sleep,
        now_fn=clock.now,
    )

    # 1) Trim 0.50 <= 0.75 unlocked fractional remainder -> stop stays resting untouched!
    rep1 = broker.execute_verdicts(
        [_verdict("NVDA", OrderSide.sell, 0.50, 110.0, is_risk_reducing=True)],
        session_date="2026-12-07",
        checkpoint="1540",
        run_id="trim-small",
    )
    assert rep1.errors == []
    assert rep1.records[0].status == "filled"
    assert tc.canceled_ids == []
    assert gtc.status == "new"

    # 2) Trim 2.0 > 0.25 remaining unlocked qty -> cancels 5.0 GTC stop before selling!
    rep2 = broker.execute_verdicts(
        [_verdict("NVDA", OrderSide.sell, 2.0, 110.0, is_risk_reducing=True)],
        session_date="2026-12-07",
        checkpoint="1545",
        run_id="trim-large",
    )
    assert rep2.errors == []
    assert rep2.records[0].status == "filled"
    assert tc.canceled_ids == ["ord-nvda-5"]
    assert gtc.status == "canceled"


def test_execute_verdicts_releases_opposite_side_stop_on_add_and_short_cover(
    tmp_path: Path,
) -> None:
    """Releases opposite-side stops (wash-trade 40310000) on adds and same-side stops on short cover."""
    db = StateDB(tmp_path / "state.db")
    tc = _FakeTradingClient()
    tc.enforce_alpaca_order_locks = True
    clock = _FakeClock()

    # - AAPL long +10 with resting SELL STOP 10 -> Pass-2 BUY +5 add (opposite-side wash-trade block!)
    # - TSLA short -8 with resting BUY STOP 8 -> Pass-1 BUY 8 cover (same-side held_for_orders block!)
    # - NVDA short -6 with resting BUY STOP 6 -> Pass-2 SELL 2 add (opposite-side wash-trade block!)
    tc.positions = [
        _FakePosition("AAPL", "10", "200.00", "210.00", "100.00", side="long"),
        _FakePosition("TSLA", "8", "250.00", "240.00", "80.00", side="short"),
        _FakePosition("NVDA", "6", "120.00", "115.00", "30.00", side="short"),
    ]
    aapl_stp = _FakeOrder("ord-aapl-stp", "cid-a", "AAPL", "sell", "stop", "10", "new", stop_price="185.00")
    tsla_stp = _FakeOrder("ord-tsla-stp", "cid-t", "TSLA", "buy", "stop", "8", "new", stop_price="275.00")
    nvda_stp = _FakeOrder("ord-nvda-stp", "cid-n", "NVDA", "buy", "stop", "6", "new", stop_price="135.00")
    for o in (aapl_stp, tsla_stp, nvda_stp):
        tc.orders_by_id[o.id] = o
        tc.orders_by_cid[o.client_order_id] = o

    def _fill(order: _FakeOrder, req: Any) -> None:
        order.status = "filled"
        order.filled_qty = order.qty
        order.filled_avg_price = order.limit_price or "100.00"

    tc.on_submit = _fill
    broker = AlpacaBroker(
        EnvSettings(alpaca_paper=True),
        db,
        trading_client=tc,
        sleep_fn=clock.sleep,
        now_fn=clock.now,
    )

    rep = broker.execute_verdicts(
        [
            _verdict("TSLA", OrderSide.buy, 8.0, 240.0, is_risk_reducing=True),
            _verdict("AAPL", OrderSide.buy, 5.0, 210.0, is_risk_reducing=False),
            _verdict("NVDA", OrderSide.sell, 2.0, 115.0, is_risk_reducing=False),
        ],
        session_date="2026-12-07",
        checkpoint="1540",
        run_id="add-cover-run",
    )

    assert rep.errors == []
    assert all(r.status == "filled" for r in rep.records)
    assert set(tc.canceled_ids) == {"ord-tsla-stp", "ord-aapl-stp", "ord-nvda-stp"}


def test_execute_verdicts_blocking_stop_async_cancel_and_timeout_safety(tmp_path: Path) -> None:
    """Polls async pending_cancel before submit; aborts cleanly & gates Pass-2 if cancel sticks."""
    db = StateDB(tmp_path / "state.db")
    clock = _FakeClock()

    class _AsyncAndStickyStopClient(_FakeTradingClient):
        def __init__(self) -> None:
            super().__init__()
            self.enforce_alpaca_order_locks = True
            self.poll_counts: dict[str, int] = {}

        def cancel_order_by_id(self, order_id: str) -> None:
            self.canceled_ids.append(order_id)
            self.orders_by_id[order_id].status = "pending_cancel"

        def get_order_by_id(self, order_id: str) -> _FakeOrder:
            order = super().get_order_by_id(order_id)
            self.poll_counts[order_id] = self.poll_counts.get(order_id, 0) + 1
            if order_id == "ord-async-ok" and self.poll_counts[order_id] >= 2:
                order.status = "canceled"
            return order

    # 1) Async cancel finishes on 2nd poll -> sell succeeds without 40310000!
    tc = _AsyncAndStickyStopClient()
    tc.positions = [_FakePosition("MDT", "10", "80.00", "85.00", "50.00", side="long")]
    ok_stop = _FakeOrder("ord-async-ok", "cid-ok", "MDT", "sell", "stop", "10", "new", stop_price="75.00")
    tc.orders_by_id[ok_stop.id] = ok_stop
    tc.orders_by_cid[ok_stop.client_order_id] = ok_stop

    def _fill(order: _FakeOrder, req: Any) -> None:
        order.status = "filled"
        order.filled_qty = order.qty
        order.filled_avg_price = "85.00"

    tc.on_submit = _fill
    broker = AlpacaBroker(
        EnvSettings(alpaca_paper=True),
        db,
        trading_client=tc,
        poll_interval_seconds=2.0,
        sleep_fn=clock.sleep,
        now_fn=clock.now,
    )
    rep_ok = broker.execute_verdicts(
        [_verdict("MDT", OrderSide.sell, 10.0, 85.0, is_risk_reducing=True)],
        session_date="2026-12-07",
        checkpoint="1540",
        run_id="async-ok",
    )
    assert rep_ok.errors == []
    assert rep_ok.records[0].status == "filled"
    assert tc.poll_counts["ord-async-ok"] >= 2

    # 2) Sticky pending_cancel times out -> Pass-1 aborts with zero submit, Pass-2 gated!
    tc2 = _AsyncAndStickyStopClient()
    tc2.positions = [_FakePosition("MPC", "7", "200.00", "210.00", "70.00", side="long")]
    stuck_stop = _FakeOrder("ord-stuck", "cid-stuck", "MPC", "sell", "stop", "7", "new", stop_price="190.00")
    tc2.orders_by_id[stuck_stop.id] = stuck_stop
    tc2.orders_by_cid[stuck_stop.client_order_id] = stuck_stop
    broker2 = AlpacaBroker(
        EnvSettings(alpaca_paper=True),
        StateDB(tmp_path / "state2.db"),
        trading_client=tc2,
        poll_interval_seconds=2.0,
        sleep_fn=clock.sleep,
        now_fn=clock.now,
    )
    rep_stuck = broker2.execute_verdicts(
        [
            _verdict("MPC", OrderSide.sell, 7.0, 210.0, is_risk_reducing=True),
            _verdict("AMGN", OrderSide.buy, 5.0, 300.0, is_risk_reducing=False),
        ],
        session_date="2026-12-07",
        checkpoint="1540",
        run_id="stuck-cancel",
    )
    assert tc2.submitted_requests == []
    assert rep_stuck.records[0].status == "error"
    assert "blocking stop ord-stuck" in (rep_stuck.records[0].error or "")
    assert rep_stuck.records[1].status == "skipped_pass1_gate"


def test_execute_verdicts_mid_cancel_stop_fill_prevents_double_sell_and_knife_catch(
    tmp_path: Path,
) -> None:
    """Mid-cancel stop fill race: never double-sell into a short, and abort Pass-2 adds."""
    clock = _FakeClock()

    # Scenario A: Full stop fill during cancel of Pass-1 exit -> zero duplicate sell!
    class _FullStopFillOnCancelClient(_FakeTradingClient):
        def cancel_order_by_id(self, order_id: str) -> None:
            self.canceled_ids.append(order_id)
            order = self.orders_by_id[order_id]
            order.status = "filled"
            order.filled_qty = order.qty
            order.filled_avg_price = "77.80"
            self.positions = [p for p in self.positions if p.symbol != order.symbol]

    tc_full = _FullStopFillOnCancelClient()
    tc_full.enforce_alpaca_order_locks = True
    tc_full.positions = [_FakePosition("MDT", "28", "80.00", "77.85", "-60.20", side="long")]
    stp_full = _FakeOrder("ord-mdt-fill", "cid-mf", "MDT", "sell", "stop", "28", "new", stop_price="77.81")
    tc_full.orders_by_id[stp_full.id] = stp_full
    tc_full.orders_by_cid[stp_full.client_order_id] = stp_full

    def _fill_pass2(order: _FakeOrder, req: Any) -> None:
        order.status = "filled"
        order.filled_qty = order.qty
        order.filled_avg_price = "300.00"

    tc_full.on_submit = _fill_pass2
    broker_full = AlpacaBroker(
        EnvSettings(alpaca_paper=True),
        StateDB(tmp_path / "state_full.db"),
        trading_client=tc_full,
        sleep_fn=clock.sleep,
        now_fn=clock.now,
    )
    rep_full = broker_full.execute_verdicts(
        [
            _verdict("MDT", OrderSide.sell, 28.0, 77.85, is_risk_reducing=True),
            _verdict("AMGN", OrderSide.buy, 5.0, 300.0, is_risk_reducing=False),
        ],
        session_date="2026-12-07",
        checkpoint="1540",
        run_id="race-full",
    )
    assert rep_full.errors == []
    assert rep_full.records[0].status == "filled"
    assert rep_full.records[0].order_type == "stop"
    assert rep_full.records[0].filled_qty == pytest.approx(28.0)
    # Only AMGN Pass-2 submitted; ZERO duplicate MDT sell submitted!
    assert [r.symbol for r in tc_full.submitted_requests] == ["AMGN"]

    # Scenario B: Partial stop fill (10 of 28) during cancel -> sells ONLY remaining 18 shares!
    class _PartialStopFillOnCancelClient(_FakeTradingClient):
        def cancel_order_by_id(self, order_id: str) -> None:
            self.canceled_ids.append(order_id)
            order = self.orders_by_id[order_id]
            order.status = "canceled"
            order.filled_qty = "10"
            order.filled_avg_price = "77.80"
            for p in self.positions:
                if p.symbol == order.symbol:
                    p.qty = "18"

    tc_part = _PartialStopFillOnCancelClient()
    tc_part.enforce_alpaca_order_locks = True
    tc_part.positions = [_FakePosition("MDT", "28", "80.00", "77.85", "-60.20", side="long")]
    stp_part = _FakeOrder("ord-mdt-part", "cid-mp", "MDT", "sell", "stop", "28", "new", stop_price="77.81")
    tc_part.orders_by_id[stp_part.id] = stp_part
    tc_part.orders_by_cid[stp_part.client_order_id] = stp_part

    def _fill_rem(order: _FakeOrder, req: Any) -> None:
        order.status = "filled"
        order.filled_qty = order.qty
        order.filled_avg_price = "77.90"

    tc_part.on_submit = _fill_rem
    broker_part = AlpacaBroker(
        EnvSettings(alpaca_paper=True),
        StateDB(tmp_path / "state_part.db"),
        trading_client=tc_part,
        sleep_fn=clock.sleep,
        now_fn=clock.now,
    )
    rep_part = broker_part.execute_verdicts(
        [_verdict("MDT", OrderSide.sell, 28.0, 77.85, is_risk_reducing=True)],
        session_date="2026-12-07",
        checkpoint="1540",
        run_id="race-part",
    )
    assert rep_part.errors == []
    assert len(tc_part.submitted_requests) == 1
    assert tc_part.submitted_requests[0].qty == pytest.approx(18.0)
    assert rep_part.records[0].requested_qty == pytest.approx(28.0)
    assert rep_part.records[0].filled_qty == pytest.approx(28.0)

    # Scenario C: Opposite-side stop fills while releasing for a Pass-2 BUY add -> abort entry!
    tc_opp = _FullStopFillOnCancelClient()
    tc_opp.enforce_alpaca_order_locks = True
    tc_opp.positions = [_FakePosition("AAPL", "10", "200.00", "185.00", "-150.00", side="long")]
    stp_opp = _FakeOrder("ord-aapl-opp", "cid-ao", "AAPL", "sell", "stop", "10", "new", stop_price="185.00")
    tc_opp.orders_by_id[stp_opp.id] = stp_opp
    tc_opp.orders_by_cid[stp_opp.client_order_id] = stp_opp
    broker_opp = AlpacaBroker(
        EnvSettings(alpaca_paper=True),
        StateDB(tmp_path / "state_opp.db"),
        trading_client=tc_opp,
        sleep_fn=clock.sleep,
        now_fn=clock.now,
    )
    rep_opp = broker_opp.execute_verdicts(
        [_verdict("AAPL", OrderSide.buy, 5.0, 185.0, is_risk_reducing=False)],
        session_date="2026-12-07",
        checkpoint="1540",
        run_id="race-opp",
    )
    assert tc_opp.submitted_requests == []
    assert rep_opp.records[0].status == "canceled"
    assert "opposite-side protective stop filled" in (rep_opp.records[0].error or "")
    # Blind replay of the same Pass-2 verdict must NOT submit a buy now that the stop is gone
    rep_opp_replay = broker_opp.execute_verdicts(
        [_verdict("AAPL", OrderSide.buy, 5.0, 185.0, is_risk_reducing=False)],
        session_date="2026-12-07",
        checkpoint="1540",
        run_id="race-opp-replay",
    )
    assert rep_opp_replay.records[0].adopted_existing is True
    assert rep_opp_replay.records[0].status == "canceled"
    assert tc_opp.submitted_requests == []


def test_execute_verdicts_idempotent_replay_does_not_cancel_new_stops(tmp_path: Path) -> None:
    """Crash-recovery replay adopting a filled order must NOT cancel newly synced resting stops."""
    db = StateDB(tmp_path / "state.db")
    tc = _FakeTradingClient()
    tc.enforce_alpaca_order_locks = True
    clock = _FakeClock()

    cid = build_client_order_id("2026-12-07", "1540", "AAPL", OrderSide.sell, leg="p1m0")
    filled_trim = _FakeOrder(
        id="brk-trim-done",
        client_order_id=cid,
        symbol="AAPL",
        side="sell",
        order_type="limit",
        qty="5",
        status="filled",
        filled_qty="5",
        filled_avg_price="290.00",
    )
    new_stop = _FakeOrder(
        id="ord-aapl-new-stp",
        client_order_id="cid-new-stp",
        symbol="AAPL",
        side="sell",
        order_type="stop",
        qty="17",
        status="new",
        stop_price="270.99",
    )
    tc.positions = [_FakePosition("AAPL", "17", "250.00", "290.00", "680.00", side="long")]
    for o in (filled_trim, new_stop):
        tc.orders_by_id[o.id] = o
        tc.orders_by_cid[o.client_order_id] = o

    broker = AlpacaBroker(
        EnvSettings(alpaca_paper=True),
        db,
        trading_client=tc,
        sleep_fn=clock.sleep,
        now_fn=clock.now,
    )
    rep = broker.execute_verdicts(
        [_verdict("AAPL", OrderSide.sell, 5.0, 290.0, is_risk_reducing=True)],
        session_date="2026-12-07",
        checkpoint="1540",
        run_id="replay-run",
    )
    assert rep.errors == []
    assert rep.records[0].adopted_existing is True
    assert tc.canceled_ids == []
    assert new_stop.status == "new"


def test_replay_after_full_mid_cancel_stop_fill_and_trim_overshoot_never_double_sells(
    tmp_path: Path,
) -> None:
    """CRITICAL #1: Full mid-cancel stop fill persists cid so replay never double-sells."""
    clock = _FakeClock()

    class _FullStopFillClient(_FakeTradingClient):
        def cancel_order_by_id(self, order_id: str) -> None:
            self.canceled_ids.append(order_id)
            order = self.orders_by_id[order_id]
            order.status = "filled"
            order.filled_qty = order.qty
            order.filled_avg_price = "77.80"
            self.positions = [p for p in self.positions if p.symbol != order.symbol]

    # 1) Full exit satisfied by stop fill -> replay submits ZERO duplicate orders!
    db1 = StateDB(tmp_path / "state_replay_full.db")
    tc1 = _FullStopFillClient()
    tc1.enforce_alpaca_order_locks = True
    tc1.positions = [_FakePosition("MDT", "28", "80.00", "77.85", "-60.20", side="long")]
    stp1 = _FakeOrder("ord-mdt-s1", "cid-ms1", "MDT", "sell", "stop", "28", "new", stop_price="77.81")
    tc1.orders_by_id[stp1.id] = stp1
    tc1.orders_by_cid[stp1.client_order_id] = stp1

    broker1 = AlpacaBroker(
        EnvSettings(alpaca_paper=True),
        db1,
        trading_client=tc1,
        sleep_fn=clock.sleep,
        now_fn=clock.now,
    )
    verdict_full = [_verdict("MDT", OrderSide.sell, 28.0, 77.85, is_risk_reducing=True)]
    rep1 = broker1.execute_verdicts(
        verdict_full, session_date="2026-12-07", checkpoint="1540", run_id="r1"
    )
    assert rep1.errors == []
    assert rep1.records[0].status == "filled"
    assert tc1.submitted_requests == []
    stored1 = db1.get_live_order(rep1.records[0].client_order_id)
    assert stored1 is not None
    assert stored1["status"] == "filled"
    assert stored1["order_type"] == "stop"
    assert float(stored1["filled_qty"]) == pytest.approx(28.0)

    # Crash/replay with identical verdict -> adopts persisted stop-fill, ZERO new sell!
    rep1_replay = broker1.execute_verdicts(
        verdict_full, session_date="2026-12-07", checkpoint="1540", run_id="r1-replay"
    )
    assert rep1_replay.errors == []
    assert rep1_replay.records[0].adopted_existing is True
    assert rep1_replay.records[0].status == "filled"
    assert tc1.submitted_requests == []

    # 2) Partial trim (5 of 28) where stop fills 10 shares (> trim qty) -> zero sell + replay safe!
    class _TrimOvershootStopClient(_FakeTradingClient):
        def cancel_order_by_id(self, order_id: str) -> None:
            self.canceled_ids.append(order_id)
            order = self.orders_by_id[order_id]
            order.status = "canceled"
            order.filled_qty = "10"
            order.filled_avg_price = "77.80"
            for p in self.positions:
                if p.symbol == order.symbol:
                    p.qty = "18"

    db2 = StateDB(tmp_path / "state_trim_over.db")
    tc2 = _TrimOvershootStopClient()
    tc2.enforce_alpaca_order_locks = True
    tc2.positions = [_FakePosition("MDT", "28", "80.00", "77.85", "-60.20", side="long")]
    stp2 = _FakeOrder("ord-mdt-s2", "cid-ms2", "MDT", "sell", "stop", "28", "new", stop_price="77.81")
    tc2.orders_by_id[stp2.id] = stp2
    tc2.orders_by_cid[stp2.client_order_id] = stp2

    broker2 = AlpacaBroker(
        EnvSettings(alpaca_paper=True),
        db2,
        trading_client=tc2,
        sleep_fn=clock.sleep,
        now_fn=clock.now,
    )
    verdict_trim = [_verdict("MDT", OrderSide.sell, 5.0, 77.85, is_risk_reducing=True)]
    rep2 = broker2.execute_verdicts(
        verdict_trim, session_date="2026-12-07", checkpoint="1540", run_id="r2"
    )
    assert rep2.errors == []
    assert rep2.records[0].status == "filled"
    assert rep2.records[0].filled_qty == pytest.approx(5.0)
    assert tc2.submitted_requests == []

    rep2_replay = broker2.execute_verdicts(
        verdict_trim, session_date="2026-12-07", checkpoint="1540", run_id="r2-replay"
    )
    assert rep2_replay.records[0].adopted_existing is True
    assert tc2.submitted_requests == []


def test_partial_stop_fill_limit_timeout_market_fallback_single_and_replay_no_oversell(
    tmp_path: Path,
) -> None:
    """CRITICAL #2: Partial stop fill + limit timeout/replay market fallback never oversells."""
    clock = _FakeClock()

    # Scenario A: Single run — hold 28, stop fills 10 during cancel (18 left),
    # 18-share limit partially fills 4 then times out -> market fallback MUST sell 14 (not 24)!
    class _PartialStopThenPartialLimitClient(_FakeTradingClient):
        def cancel_order_by_id(self, order_id: str) -> None:
            self.canceled_ids.append(order_id)
            order = self.orders_by_id[order_id]
            if order.order_type == "stop":
                order.status = "canceled"
                order.filled_qty = "10"
                order.filled_avg_price = "77.80"
                for p in self.positions:
                    if p.symbol == order.symbol:
                        p.qty = "18"
            else:
                order.status = "canceled"

    tc1 = _PartialStopThenPartialLimitClient()
    tc1.enforce_alpaca_order_locks = True
    tc1.positions = [_FakePosition("MDT", "28", "80.00", "77.85", "-60.20", side="long")]
    stp1 = _FakeOrder("ord-mdt-p1", "cid-mp1", "MDT", "sell", "stop", "28", "new", stop_price="77.81")
    tc1.orders_by_id[stp1.id] = stp1
    tc1.orders_by_cid[stp1.client_order_id] = stp1

    def _on_submit_partial(order: _FakeOrder, req: Any) -> None:
        if isinstance(req, LimitOrderRequest):
            order.status = "partially_filled"
            order.filled_qty = "4"
            order.filled_avg_price = "77.90"
        elif isinstance(req, MarketOrderRequest):
            order.status = "filled"
            order.filled_qty = order.qty
            order.filled_avg_price = "77.85"

    tc1.on_submit = _on_submit_partial
    broker1 = AlpacaBroker(
        EnvSettings(alpaca_paper=True),
        StateDB(tmp_path / "state_fb1.db"),
        trading_client=tc1,
        limit_timeout_seconds=4.0,
        poll_interval_seconds=2.0,
        sleep_fn=clock.sleep,
        now_fn=clock.now,
    )
    rep1 = broker1.execute_verdicts(
        [_verdict("MDT", OrderSide.sell, 28.0, 77.85, is_risk_reducing=True)],
        session_date="2026-12-07",
        checkpoint="1540",
        run_id="fb-single",
    )
    assert rep1.errors == []
    assert len(tc1.submitted_requests) == 2
    assert isinstance(tc1.submitted_requests[0], LimitOrderRequest)
    assert tc1.submitted_requests[0].qty == pytest.approx(18.0)
    assert isinstance(tc1.submitted_requests[1], MarketOrderRequest)
    assert tc1.submitted_requests[1].qty == pytest.approx(14.0)
    assert rep1.records[0].requested_qty == pytest.approx(28.0)
    assert rep1.records[0].filled_qty == pytest.approx(28.0)

    # Scenario B: Crash/replay adoption while reduced 18-share limit order is open (4 filled)
    # -> adopted market fallback MUST sell 14 (18 - 4), NEVER 24 (28 - 4)!
    db2 = StateDB(tmp_path / "state_fb2.db")
    tc2 = _FakeTradingClient()
    tc2.enforce_alpaca_order_locks = True
    cid = build_client_order_id("2026-12-07", "1540", "MDT", OrderSide.sell, leg="p1m0")
    tc2.positions = [_FakePosition("MDT", "14", "80.00", "77.85", "-30.10", side="long")]
    open_reduced_limit = _FakeOrder(
        id="brk-reduced-18",
        client_order_id=cid,
        symbol="MDT",
        side="sell",
        order_type="limit",
        qty="18",
        status="partially_filled",
        filled_qty="4",
        filled_avg_price="77.90",
        limit_price="77.73",
    )
    tc2.orders_by_id[open_reduced_limit.id] = open_reduced_limit
    tc2.orders_by_cid[cid] = open_reduced_limit

    def _fill_mkt(order: _FakeOrder, req: Any) -> None:
        if isinstance(req, MarketOrderRequest):
            order.status = "filled"
            order.filled_qty = order.qty
            order.filled_avg_price = "77.85"

    tc2.on_submit = _fill_mkt
    broker2 = AlpacaBroker(
        EnvSettings(alpaca_paper=True),
        db2,
        trading_client=tc2,
        limit_timeout_seconds=4.0,
        poll_interval_seconds=2.0,
        sleep_fn=clock.sleep,
        now_fn=clock.now,
    )
    rep2 = broker2.execute_verdicts(
        [
            _verdict("MDT", OrderSide.sell, 28.0, 77.85, is_risk_reducing=True),
            _verdict("AMGN", OrderSide.buy, 5.0, 300.0, is_risk_reducing=False),
        ],
        session_date="2026-12-07",
        checkpoint="1540",
        run_id="fb-replay",
    )
    assert rep2.errors == []
    mdt_mkt_reqs = [
        r
        for r in tc2.submitted_requests
        if isinstance(r, MarketOrderRequest) and r.symbol == "MDT"
    ]
    assert len(mdt_mkt_reqs) == 1
    assert mdt_mkt_reqs[0].qty == pytest.approx(14.0)
    assert rep2.records[0].requested_qty == pytest.approx(18.0)
    assert rep2.records[0].filled_qty == pytest.approx(18.0)
    assert rep2.records[0].status == "filled"
    # Pass-2 AMGN is NOT falsely gated by requested_qty mismatch!
    assert rep2.records[1].symbol == "AMGN"
    assert rep2.records[1].status == "filled"


def test_cancel_and_confirm_polls_preexisting_pending_cancel_and_422_race(tmp_path: Path) -> None:
    """HIGH #4: Already pending_cancel (or 422 race) polls to terminal canceled instead of failing."""
    clock = _FakeClock()

    class _PendingCancel422Client(_FakeTradingClient):
        def __init__(self) -> None:
            super().__init__()
            self.enforce_alpaca_order_locks = True
            self.poll_counts: dict[str, int] = {}

        def cancel_order_by_id(self, order_id: str) -> None:
            self.canceled_ids.append(order_id)
            order = self.orders_by_id[order_id]
            if order.status == "pending_cancel":
                raise RuntimeError("422 order is already pending_cancel")
            # Simulate concurrent race: transitions to pending_cancel and throws HTTP 422
            order.status = "pending_cancel"
            raise RuntimeError("422 order is not cancelable (pending_cancel)")

        def get_order_by_id(self, order_id: str) -> _FakeOrder:
            order = super().get_order_by_id(order_id)
            self.poll_counts[order_id] = self.poll_counts.get(order_id, 0) + 1
            if order.status == "pending_cancel" and self.poll_counts[order_id] >= 3:
                order.status = "canceled"
            return order

    def _fill(order: _FakeOrder, req: Any) -> None:
        order.status = "filled"
        order.filled_qty = order.qty
        order.filled_avg_price = "85.00"

    # Case 1: Stop was ALREADY pending_cancel before retry -> must poll without re-calling cancel!
    tc1 = _PendingCancel422Client()
    tc1.on_submit = _fill
    tc1.positions = [_FakePosition("MDT", "10", "80.00", "85.00", "50.00", side="long")]
    stp1 = _FakeOrder("ord-pc-1", "cid-pc1", "MDT", "sell", "stop", "10", "pending_cancel", stop_price="75.00")
    tc1.orders_by_id[stp1.id] = stp1
    tc1.orders_by_cid[stp1.client_order_id] = stp1

    broker1 = AlpacaBroker(
        EnvSettings(alpaca_paper=True),
        StateDB(tmp_path / "state_pc1.db"),
        trading_client=tc1,
        poll_interval_seconds=1.0,
        sleep_fn=clock.sleep,
        now_fn=clock.now,
    )
    rep1 = broker1.execute_verdicts(
        [_verdict("MDT", OrderSide.sell, 10.0, 85.0, is_risk_reducing=True)],
        session_date="2026-12-07",
        checkpoint="1540",
        run_id="pc-retry",
    )
    assert rep1.errors == []
    assert rep1.records[0].status == "filled"
    assert tc1.canceled_ids == []  # Never called cancel_order_by_id on already pending_cancel!

    # Case 2: Concurrent HTTP 422 race -> cancel throws while status becomes pending_cancel -> polls!
    tc2 = _PendingCancel422Client()
    tc2.on_submit = _fill
    tc2.positions = [_FakePosition("MPC", "7", "200.00", "210.00", "70.00", side="long")]
    stp2 = _FakeOrder("ord-pc-2", "cid-pc2", "MPC", "sell", "stop", "7", "new", stop_price="190.00")
    tc2.orders_by_id[stp2.id] = stp2
    tc2.orders_by_cid[stp2.client_order_id] = stp2

    broker2 = AlpacaBroker(
        EnvSettings(alpaca_paper=True),
        StateDB(tmp_path / "state_pc2.db"),
        trading_client=tc2,
        poll_interval_seconds=1.0,
        sleep_fn=clock.sleep,
        now_fn=clock.now,
    )
    rep2 = broker2.execute_verdicts(
        [_verdict("MPC", OrderSide.sell, 7.0, 210.0, is_risk_reducing=True)],
        session_date="2026-12-07",
        checkpoint="1540",
        run_id="pc-422-race",
    )
    assert rep2.errors == []
    assert rep2.records[0].status == "filled"
    assert tc2.canceled_ids == ["ord-pc-2"]


def test_broker_persists_error_message_and_logs_failures(tmp_path: Path) -> None:
    """Verify AlpacaBroker persists error_message (including skipped_pass1_gate), retries gated buys, and logs ERRORs."""
    clock = _FakeClock()
    db = StateDB(tmp_path / "state_err.db")
    tc = _FakeTradingClient()
    tc.positions = [_FakePosition("MDT", "10", "80.00", "85.00", "50.00", side="long")]

    fail_sell = True

    def _on_submit(order: _FakeOrder, req: Any) -> None:
        if order.symbol == "MDT" and fail_sell:
            raise RuntimeError("40310000 insufficient qty available for order")
        order.status = "filled"
        order.filled_qty = order.qty
        order.filled_avg_price = "85.00" if order.symbol == "MDT" else "150.00"

    tc.on_submit = _on_submit
    broker = AlpacaBroker(
        EnvSettings(alpaca_paper=True),
        db,
        trading_client=tc,
        limit_timeout_seconds=0.0,
        poll_interval_seconds=0.0,
        sleep_fn=clock.sleep,
        now_fn=clock.now,
    )

    with structlog.testing.capture_logs() as logs:
        rep_fail = broker.execute_verdicts(
            [
                _verdict("MDT", OrderSide.sell, 10.0, 85.0, is_risk_reducing=True),
                _verdict("AMD", OrderSide.buy, 5.0, 150.0, is_risk_reducing=False),
            ],
            session_date="2026-12-07",
            checkpoint="1540",
            run_id="err-run-1",
        )

    assert rep_fail.errors
    by_sym = {r.symbol: r for r in rep_fail.records}
    assert by_sym["MDT"].status == "error"
    assert by_sym["AMD"].status == "skipped_pass1_gate"

    failed_rows = {o["symbol"]: o for o in db.get_failed_live_orders(limit=20)}
    assert "MDT" in failed_rows
    assert "40310000" in (failed_rows["MDT"]["error_message"] or "")
    assert "AMD" in failed_rows
    assert "Pass-1" in (failed_rows["AMD"]["error_message"] or "")

    error_events = [entry.get("event") for entry in logs if entry.get("log_level") == "error"]
    assert "alpaca_order_execution_error" in error_events
    assert "alpaca_order_gated_pass1_failure" in error_events
    assert "alpaca_execution_batch_failed" in error_events

    # Retrying in the same session once Pass-1 clears MUST retry the previously gated AMD buy!
    fail_sell = False
    rep_ok = broker.execute_verdicts(
        [
            _verdict("MDT", OrderSide.sell, 10.0, 85.0, is_risk_reducing=True),
            _verdict("AMD", OrderSide.buy, 5.0, 150.0, is_risk_reducing=False),
        ],
        session_date="2026-12-07",
        checkpoint="1540",
        run_id="err-run-2",
    )
    assert rep_ok.errors == []
    assert {r.symbol: r.status for r in rep_ok.records} == {"MDT": "filled", "AMD": "filled"}
    assert db.get_failed_live_orders(limit=20) == []

    # Protective stop sync failures must also emit ERROR batch summary log
    def _fail_stop_submit(req: Any) -> _FakeOrder:
        raise RuntimeError("stop_submit_denied")

    tc.positions = [_FakePosition("AMD", "5", "150.00", "150.00", "0.00", side="long")]
    tc.submit_order = _fail_stop_submit  # type: ignore[method-assign, assignment]
    with structlog.testing.capture_logs() as stop_logs:
        sync_res = broker.sync_protective_stops(
            {"AMD": 138.0},
            session_date="2026-12-07",
            run_id="err-stop-sync",
        )
    assert sync_res.errors
    assert any(
        e.get("event") == "alpaca_stop_sync_failed" and e.get("log_level") == "error"
        for e in stop_logs
    )


def test_suspended_order_and_failed_market_fallback_persist_errors(tmp_path: Path) -> None:
    """HIGH #2: suspended limit orders and rejected market fallbacks both set rec.error and DB error_message."""
    clock = _FakeClock()

    # 1) Limit order immediately suspended by broker
    db1 = StateDB(tmp_path / "state_susp.db")
    tc1 = _FakeTradingClient()

    def _on_suspend(order: _FakeOrder, req: Any) -> None:
        order.status = "suspended"
        order.filled_qty = "0"

    tc1.on_submit = _on_suspend
    broker1 = AlpacaBroker(
        EnvSettings(alpaca_paper=True),
        db1,
        trading_client=tc1,
        limit_timeout_seconds=0.0,
        poll_interval_seconds=0.0,
        sleep_fn=clock.sleep,
        now_fn=clock.now,
    )
    rep_susp = broker1.execute_verdicts(
        [_verdict("AAPL", OrderSide.buy, 5.0, 200.0, is_risk_reducing=False)],
        session_date="2026-12-07",
        checkpoint="1540",
        run_id="susp-1",
    )
    assert rep_susp.errors
    assert rep_susp.records[0].status == "suspended"
    assert rep_susp.records[0].error is not None
    assert "suspended" in rep_susp.records[0].error
    failed1 = db1.get_failed_live_orders(limit=10)
    assert len(failed1) == 1
    assert failed1[0]["status"] == "suspended"

    # 2) Limit order times out & cancels -> market fallback is rejected
    db2 = StateDB(tmp_path / "state_fb_rej.db")
    tc2 = _FakeTradingClient()

    def _on_fb_reject(order: _FakeOrder, req: Any) -> None:
        if order.order_type == "limit":
            order.status = "new"
        else:
            order.status = "rejected"
            order.filled_qty = "0"

    tc2.on_submit = _on_fb_reject
    broker2 = AlpacaBroker(
        EnvSettings(alpaca_paper=True),
        db2,
        trading_client=tc2,
        limit_timeout_seconds=0.0,
        poll_interval_seconds=0.0,
        sleep_fn=clock.sleep,
        now_fn=clock.now,
    )
    rep_fb = broker2.execute_verdicts(
        [_verdict("MSFT", OrderSide.buy, 4.0, 400.0, is_risk_reducing=False)],
        session_date="2026-12-07",
        checkpoint="1540",
        run_id="fb-rej-1",
    )
    assert rep_fb.errors
    assert rep_fb.records[0].fallback_to_market is True
    assert rep_fb.records[0].status == "rejected"
    assert rep_fb.records[0].error is not None
    failed2 = db2.get_failed_live_orders(limit=10)
    assert len(failed2) == 1
    assert failed2[0]["client_order_id"].endswith(":p2k0")
    assert "rejected" in (failed2[0]["error_message"] or "")


def test_emergency_flatten_off_hours_modes_and_complete_failure_logging(tmp_path: Path) -> None:
    """Verify off-hours emergency_flatten warning + --extended-hours split and failure logging in flatten/software-stop/stop-sync/reconcile."""
    from zoneinfo import ZoneInfo

    ny_tz = ZoneInfo("America/New_York")
    off_hours_dt = datetime(2026, 12, 8, 1, 30, tzinfo=ny_tz).astimezone(UTC)

    # 1) Default emergency_flatten outside RTH queues DAY market orders and sets queued_for_rth_open=True + warning
    db1 = StateDB(tmp_path / "state_flat_off.db")
    tc1 = _FakeTradingClient()
    tc1.positions = [_FakePosition("AAPL", "10.35", "200.00", "210.00", "103.50", side="long")]
    broker1 = AlpacaBroker(
        EnvSettings(alpaca_paper=True),
        db1,
        trading_client=tc1,
        quote_client=_FakeQuoteClient({"AAPL": _FakeQuote(209.90, 210.10)}),
        sleep_fn=lambda _: None,
        now_fn=lambda: off_hours_dt,
    )
    res_def = broker1.emergency_flatten(confirm=True, reason="overnight test")
    assert res_def["ok"] is True
    assert res_def["market_open"] is False
    assert res_def["extended_hours"] is False
    assert res_def["queued_for_rth_open"] is True
    assert res_def["warnings"]
    assert isinstance(tc1.submitted_requests[-1], MarketOrderRequest)

    # 2) extended_hours=True splits 10.35 shares into 10-share extended_hours LimitOrder + 0.35-share DAY market remainder
    db2 = StateDB(tmp_path / "state_flat_ext.db")
    tc2 = _FakeTradingClient()
    tc2.positions = [_FakePosition("AAPL", "10.35", "200.00", "210.00", "103.50", side="long")]
    broker2 = AlpacaBroker(
        EnvSettings(alpaca_paper=True),
        db2,
        trading_client=tc2,
        quote_client=_FakeQuoteClient({"AAPL": _FakeQuote(209.90, 210.10)}),
        sleep_fn=lambda _: None,
        now_fn=lambda: off_hours_dt,
    )
    res_ext = broker2.emergency_flatten(
        confirm=True,
        reason="overnight extended test",
        extended_hours=True,
        extended_hours_collar_bps=100.0,
    )
    assert res_ext["ok"] is True
    assert res_ext["market_open"] is False
    assert res_ext["extended_hours"] is True
    assert res_ext["queued_for_rth_open"] is True  # fractional 0.35 queued for RTH open
    assert len(res_ext["close_orders"]) == 2
    lim_req = next(r for r in tc2.submitted_requests if isinstance(r, LimitOrderRequest))
    mkt_req = next(r for r in tc2.submitted_requests if isinstance(r, MarketOrderRequest))
    assert lim_req.qty is not None
    assert mkt_req.qty is not None
    assert float(lim_req.qty) == pytest.approx(10.0)
    assert getattr(lim_req, "extended_hours", False) is True
    assert float(mkt_req.qty) == pytest.approx(0.35)

    # 3) emergency_flatten, software stop, stop sync, and reconcile failure paths persist DB error_message & log ERROR
    db3 = StateDB(tmp_path / "state_fail_paths.db")
    tc3 = _FakeTradingClient()
    tc3.positions = [_FakePosition("NVDA", "0.50", "100.00", "94.00", "-3.00", side="long")]

    def _reject_all(order: _FakeOrder, req: Any) -> None:
        order.status = "rejected"
        order.filled_qty = "0"

    tc3.on_submit = _reject_all
    broker3 = AlpacaBroker(
        EnvSettings(alpaca_paper=True),
        db3,
        trading_client=tc3,
        quote_client=_FakeQuoteClient({"NVDA": _FakeQuote(93.90, 94.10)}),
        limit_timeout_seconds=0.0,
        poll_interval_seconds=0.0,
        sleep_fn=lambda _: None,
        now_fn=lambda: off_hours_dt,
    )
    db3.replace_live_positions(
        [
            {
                "symbol": "NVDA",
                "qty": 0.50,
                "avg_entry_price": 100.0,
                "market_price": 94.0,
                "unrealized_pnl": -3.0,
                "stop_order_id": "software",
                "stop_price": 95.0,
                "updated_at": off_hours_dt,
            }
        ]
    )
    with structlog.testing.capture_logs() as sw_logs:
        sw_res = broker3.evaluate_and_execute_software_stops(
            {"NVDA": 94.0},
            session_date="2026-12-07",
            run_id="sw-fail-path",
            market_open=True,
        )
    assert sw_res.errors
    assert sw_res.has_open_orders is False
    assert sw_res.triggered[0].status == "rejected"
    assert sw_res.triggered[0].error is not None
    assert any(e.get("event") == "alpaca_software_stop_failed" and e.get("log_level") == "error" for e in sw_logs)

    with structlog.testing.capture_logs() as flat_logs:
        flat_fail = broker3.emergency_flatten(confirm=True, reason="reject close test")
    assert flat_fail["ok"] is False
    assert flat_fail["errors"]
    assert any(e.get("event") == "alpaca_emergency_flatten_order_failed" and e.get("log_level") == "error" for e in flat_logs)

    # Stop sync exception persists error_message in live_orders & logs ERROR
    def _raise_stop(req: Any) -> _FakeOrder:
        raise RuntimeError("stop_submit_exception")

    tc3.positions = [_FakePosition("AMD", "5", "150.00", "150.00", "0.00", side="long")]
    tc3.submit_order = _raise_stop  # type: ignore[method-assign, assignment]
    with structlog.testing.capture_logs() as stp_logs:
        stp_res = broker3.sync_protective_stops({"AMD": 140.0}, session_date="2026-12-07", run_id="stp-err")
    assert stp_res.errors
    assert any(e.get("event") == "alpaca_stop_submit_failed" and e.get("log_level") == "error" for e in stp_logs)

    # Open order transitioning to rejected during reconcile persists error_message & populates recon.failed_orders
    open_cid = build_client_order_id("2026-12-07", "1540", "AMD", OrderSide.buy, leg="p2m0")
    db3.upsert_live_order(
        client_order_id=open_cid,
        broker_order_id="brk-amd-open",
        run_id="r-open",
        symbol="AMD",
        side="buy",
        order_type="limit",
        qty=5.0,
        limit_price=150.0,
        status="new",
        reference_price=150.0,
        is_risk_reducing=False,
        submitted_at=off_hours_dt,
        updated_at=off_hours_dt,
    )
    tc3.orders_by_id["brk-amd-open"] = _FakeOrder(
        id="brk-amd-open",
        client_order_id=open_cid,
        symbol="AMD",
        side="buy",
        order_type="limit",
        qty="5",
        status="rejected",
        filled_qty="0",
    )
    tc3.orders_by_cid[open_cid] = tc3.orders_by_id["brk-amd-open"]
    with structlog.testing.capture_logs() as recon_logs:
        recon_res = broker3.reconcile_with_broker(daemon_name="trader", repair_missing_stops=False)
    assert recon_res.failed_orders
    assert any(e.get("event") == "alpaca_reconciled_order_failed" and e.get("log_level") == "error" for e in recon_logs)

    failed_cids = {row["client_order_id"] for row in db3.get_failed_live_orders(limit=20)}
    assert sw_res.triggered[0].client_order_id in failed_cids
    assert flat_fail["close_orders"][0]["client_order_id"] in failed_cids
    assert open_cid in failed_cids
    assert any(row["order_type"] == "stop" and row["status"] == "error" for row in db3.get_failed_live_orders(limit=20))


def test_quote_sanity_fallback_short_extended_hours_and_sync_stop_rejection(
    tmp_path: Path,
) -> None:
    """Verify wide/stub quotes fall back to reference_price, short extended_hours closes buy-to-cover, and synchronous stop rejection persists errors."""
    from zoneinfo import ZoneInfo

    ny_tz = ZoneInfo("America/New_York")
    off_hours_dt = datetime(2026, 12, 8, 1, 30, tzinfo=ny_tz).astimezone(UTC)

    # 1) Long position with wide stub quote (bid=0.01, ask=9999.0) falls back to reference_price ($200)
    db1 = StateDB(tmp_path / "state_q_sanity.db")
    tc1 = _FakeTradingClient()
    tc1.positions = [_FakePosition("AAPL", "5", "190.00", "200.00", "50.00", side="long")]
    broker1 = AlpacaBroker(
        EnvSettings(alpaca_paper=True),
        db1,
        trading_client=tc1,
        quote_client=_FakeQuoteClient({"AAPL": _FakeQuote(0.01, 9999.0)}),
        sleep_fn=lambda _: None,
        now_fn=lambda: off_hours_dt,
    )
    with structlog.testing.capture_logs() as q_logs:
        res_q = broker1.emergency_flatten(
            confirm=True,
            reason="wide quote sanity test",
            extended_hours=True,
            extended_hours_collar_bps=100.0,
        )
    assert res_q["ok"] is True
    lim1 = next(r for r in tc1.submitted_requests if isinstance(r, LimitOrderRequest))
    assert lim1.limit_price == pytest.approx(198.0)  # 200 * (1 - 0.01), NOT 0.01!
    assert any(
        e.get("event") == "alpaca_quote_sanity_fallback" and e.get("log_level") == "warning"
        for e in q_logs
    )

    # 2) Short position (-8.4 shares) with extended_hours=True submits BUY LimitOrderRequest collared above ref/ask
    db2 = StateDB(tmp_path / "state_short_ext.db")
    tc2 = _FakeTradingClient()
    tc2.positions = [_FakePosition("TSLA", "-8.40", "310.00", "300.00", "84.00", side="short")]
    broker2 = AlpacaBroker(
        EnvSettings(alpaca_paper=True),
        db2,
        trading_client=tc2,
        quote_client=_FakeQuoteClient({"TSLA": _FakeQuote(299.80, 300.20)}),
        sleep_fn=lambda _: None,
        now_fn=lambda: off_hours_dt,
    )
    res_short = broker2.emergency_flatten(
        confirm=True,
        reason="short extended hours close",
        extended_hours=True,
        extended_hours_collar_bps=100.0,
    )
    assert res_short["ok"] is True
    lim2 = next(r for r in tc2.submitted_requests if isinstance(r, LimitOrderRequest))
    mkt2 = next(r for r in tc2.submitted_requests if isinstance(r, MarketOrderRequest))
    assert str(getattr(lim2.side, "value", lim2.side)).lower() == "buy"
    assert float(lim2.qty or 0.0) == pytest.approx(8.0)
    assert getattr(lim2, "extended_hours", False) is True
    assert lim2.limit_price == pytest.approx(round(300.20 * 1.01, 2))
    assert float(mkt2.qty or 0.0) == pytest.approx(0.4)

    # 3) Synchronous stop rejection returned by submit_order records error_message + ERROR log (never active)
    db3 = StateDB(tmp_path / "state_sync_stop_rej.db")
    tc3 = _FakeTradingClient()
    tc3.positions = [_FakePosition("MSFT", "5", "400.00", "405.00", "25.00", side="long")]

    def _sync_reject_stop(order: _FakeOrder, req: Any) -> None:
        order.status = "rejected"
        order.filled_qty = "0"

    tc3.on_submit = _sync_reject_stop
    broker3 = AlpacaBroker(
        EnvSettings(alpaca_paper=True),
        db3,
        trading_client=tc3,
        sleep_fn=lambda _: None,
        now_fn=lambda: off_hours_dt,
    )
    with structlog.testing.capture_logs() as rej_logs:
        sync_res = broker3.sync_protective_stops(
            {"MSFT": 380.0},
            session_date="2026-12-07",
            run_id="sync-stop-rej",
        )
    assert sync_res.submitted_stops == {}
    assert sync_res.errors
    assert any(
        e.get("event") == "alpaca_stop_submit_failed" and e.get("log_level") == "error"
        for e in rej_logs
    )
    failed_stops = [
        o for o in db3.get_failed_live_orders(limit=10) if o["order_type"] == "stop"
    ]
    assert len(failed_stops) == 1
    assert failed_stops[0]["status"] == "rejected"
    assert "rejected" in (failed_stops[0]["error_message"] or "")

