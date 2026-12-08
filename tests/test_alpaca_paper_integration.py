from __future__ import annotations

import logging
import os
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

import pytest
from alpaca.trading.enums import OrderSide as AlpacaOrderSide
from alpaca.trading.enums import QueryOrderStatus, TimeInForce
from alpaca.trading.requests import GetOrdersRequest, MarketOrderRequest

from agy_trader.core import config as core_config
from agy_trader.core.models import OrderSide, ProposedOrder, RiskVerdict
from agy_trader.execution.alpaca_broker import AlpacaBroker, _enum_str
from agy_trader.storage.db import StateDB

logger = logging.getLogger(__name__)

_RUN_FLAG = "AGY_RUN_ALPACA_PAPER_TEST"
_KEY_ENV = "ALPACA_TEST_API_KEY"
_SECRET_ENV = "ALPACA_TEST_SECRET_KEY"
_SYM_ENV = "AGY_ALPACA_TEST_SYMBOL"


def _paper_test_credentials() -> tuple[str, str]:
    return os.environ.get(_KEY_ENV, "").strip(), os.environ.get(_SECRET_ENV, "").strip()


def _wait_until_shares_locked(
    broker: AlpacaBroker,
    symbol: str,
    *,
    expected_qty: float,
    timeout_seconds: float = 10.0,
) -> bool:
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        pos_now = broker.get_broker_positions().get(symbol)
        if (
            pos_now is not None
            and abs(pos_now["qty"] - expected_qty) <= 1e-6
            and pos_now["qty_available"] <= 1e-6
        ):
            return True
        time.sleep(0.5)
    return False


@pytest.mark.alpaca_paper
def test_alpaca_paper_gtc_stop_release_on_add_and_exit(tmp_path: Path) -> None:
    """Opt-in live Alpaca Paper E2E test for GTC stop-lock release (40310000).

    Requires a clean, empty, dedicated sandbox Alpaca Paper account (refuses to run if ANY
    position or open order already exists on the account) during Regular Trading Hours:

        AGY_RUN_ALPACA_PAPER_TEST=1 \\
        ALPACA_TEST_API_KEY=<sandbox_paper_key> \\
        ALPACA_TEST_SECRET_KEY=<sandbox_paper_secret> \\
        uv run pytest -m alpaca_paper -s tests/test_alpaca_paper_integration.py
    """
    if os.environ.get(_RUN_FLAG, "").strip() != "1":
        pytest.skip(f"Set {_RUN_FLAG}=1 with dedicated paper credentials to run live Alpaca test")

    api_key, secret_key = _paper_test_credentials()
    if not api_key or not secret_key:
        pytest.skip(f"Set {_KEY_ENV} and {_SECRET_ENV} (dedicated sandbox Alpaca Paper account)")

    symbol = os.environ.get(_SYM_ENV, "F").strip().upper() or "F"
    db = StateDB(tmp_path / "paper_it.db")
    clean_env = tmp_path / ".env"
    clean_env.write_text('BLACKOUT_PERIOD=""\n', encoding="utf-8")
    settings = core_config.EnvSettings(
        alpaca_api_key=api_key,
        alpaca_secret_key=secret_key,
        alpaca_paper=True,
        alpaca_data_feed="iex",
    )

    with AlpacaBroker(
        settings,
        db,
        limit_collar_bps=25.0,
        limit_timeout_seconds=15.0,
        poll_interval_seconds=1.5,
        env_file=clean_env,
    ) as broker:
        clock = broker.trading_client.get_clock()
        if not getattr(clock, "is_open", False):
            pytest.skip("Alpaca Paper integration test requires Regular Trading Hours (market open)")

        # Fail safe: sync_protective_stops acts account-wide, so require a completely empty account
        existing_positions = broker.get_broker_positions()
        if existing_positions:
            pytest.fail(
                "Refusing to run on a non-empty Alpaca Paper account "
                f"(open positions: {sorted(existing_positions.keys())}); "
                "use a dedicated empty sandbox paper account"
            )
        existing_open = list(
            broker.trading_client.get_orders(
                filter=GetOrdersRequest(status=QueryOrderStatus.OPEN, limit=500)
            )
            or []
        )
        if existing_open:
            pytest.fail(
                f"Refusing to run on a non-empty Alpaca Paper account ({len(existing_open)} open order(s))"
            )

        run_tag = uuid.uuid4().hex[:6]
        session_date = datetime.now(UTC).date().isoformat()

        try:
            # 1. Seed a clean 2-share long position on Alpaca Paper
            seed_cid = f"agy-it-{run_tag}-seed"
            seed_order = broker.trading_client.submit_order(
                MarketOrderRequest(
                    symbol=symbol,
                    qty=2,
                    side=AlpacaOrderSide.BUY,
                    time_in_force=TimeInForce.DAY,
                    client_order_id=seed_cid,
                )
            )
            seed_polled = broker._poll_order(
                broker_order_id=str(getattr(seed_order, "id", "")),
                client_order_id=seed_cid,
                timeout_seconds=30.0,
            )
            assert seed_polled is not None
            assert _enum_str(getattr(seed_polled, "status", "")) == "filled"
            assert float(getattr(seed_polled, "filled_qty", 0.0)) == pytest.approx(2.0)
            raw_fill_px = getattr(seed_polled, "filled_avg_price", None)
            assert raw_fill_px is not None
            fill_px = float(raw_fill_px)
            assert fill_px > 0.0

            # 2. Attach a resting GTC stop 20% below fill -> locks all 2 shares (qty_available == 0)
            stop_px = max(0.01, round(fill_px * 0.80, 2))
            sync_1 = broker.sync_protective_stops(
                {symbol: stop_px},
                session_date=session_date,
                run_id=f"it-sync1-{run_tag}",
            )
            assert sync_1.errors == []
            assert symbol in sync_1.submitted_stops
            assert _wait_until_shares_locked(broker, symbol, expected_qty=2.0), (
                f"Expected GTC stop to lock 2 shares of {symbol} (qty_available == 0) on Alpaca Paper"
            )

            # 3. Verify Pass-2 BUY add (+1 share) succeeds without opposite-side wash-trade 40310000
            add_verdict = RiskVerdict(
                approved=True,
                order=ProposedOrder(
                    symbol=symbol,
                    side=OrderSide.buy,
                    qty=1.0,
                    is_risk_reducing=False,
                    reference_price=fill_px,
                    stop_loss_price=stop_px,
                ),
                adjusted_qty=1.0,
                stop_loss_price=stop_px,
            )
            add_rep = broker.execute_verdicts(
                [add_verdict],
                session_date=session_date,
                checkpoint=f"a{run_tag[:3]}",
                run_id=f"it-add-{run_tag}",
            )
            assert add_rep.errors == []
            assert add_rep.records[0].status == "filled"
            assert add_rep.records[0].filled_qty == pytest.approx(1.0)

            # Re-attach 3-share GTC stop and wait until all 3 shares are genuinely locked
            sync_2 = broker.sync_protective_stops(
                {symbol: stop_px},
                session_date=session_date,
                run_id=f"it-sync2-{run_tag}",
            )
            assert sync_2.errors == []
            assert symbol in sync_2.submitted_stops
            assert _wait_until_shares_locked(broker, symbol, expected_qty=3.0), (
                f"Expected GTC stop to lock 3 shares of {symbol} (qty_available == 0) on Alpaca Paper"
            )

            # 4. Verify Pass-1 full SELL exit (3 shares) succeeds without held_for_orders 40310000
            exit_verdict = RiskVerdict(
                approved=True,
                order=ProposedOrder(
                    symbol=symbol,
                    side=OrderSide.sell,
                    qty=3.0,
                    is_risk_reducing=True,
                    reference_price=fill_px,
                ),
                adjusted_qty=3.0,
            )
            exit_rep = broker.execute_verdicts(
                [exit_verdict],
                session_date=session_date,
                checkpoint=f"x{run_tag[:3]}",
                run_id=f"it-exit-{run_tag}",
            )
            assert exit_rep.errors == []
            assert exit_rep.records[0].status == "filled"
            assert exit_rep.records[0].filled_qty == pytest.approx(3.0)

            # Confirm flat position and zero remaining stops on symbol
            sync_3 = broker.sync_protective_stops(
                {},
                session_date=session_date,
                run_id=f"it-sync3-{run_tag}",
            )
            assert sync_3.errors == []
            assert symbol not in broker.get_broker_positions()
        finally:
            # Isolated best-effort cleanup so each failure cannot block closing the position
            try:
                open_after = list(
                    broker.trading_client.get_orders(
                        filter=GetOrdersRequest(status=QueryOrderStatus.OPEN, limit=500)
                    )
                    or []
                )
            except Exception:  # noqa: BLE001
                open_after = []
            for ord_obj in open_after:
                if str(getattr(ord_obj, "symbol", "")).strip().upper() == symbol:
                    oid = str(getattr(ord_obj, "id", ""))
                    if oid:
                        try:
                            broker._cancel_and_confirm(oid, timeout_seconds=10.0)
                        except Exception as exc:  # noqa: BLE001
                            logger.warning("Cleanup cancel failed for %s: %s", oid, exc)
            try:
                pos_after = broker.get_broker_positions().get(symbol)
                if pos_after is not None and abs(pos_after["qty"]) > 1e-6:
                    close_side = (
                        AlpacaOrderSide.SELL if pos_after["qty"] > 0.0 else AlpacaOrderSide.BUY
                    )
                    cleanup_cid = f"agy-it-{run_tag}-cleanup"
                    close_ord = broker.trading_client.submit_order(
                        MarketOrderRequest(
                            symbol=symbol,
                            qty=abs(pos_after["qty"]),
                            side=close_side,
                            time_in_force=TimeInForce.DAY,
                            client_order_id=cleanup_cid,
                        )
                    )
                    broker._poll_order(
                        broker_order_id=str(getattr(close_ord, "id", "")),
                        client_order_id=cleanup_cid,
                        timeout_seconds=30.0,
                    )
            except Exception as exc:  # noqa: BLE001
                logger.warning("Cleanup position close failed for %s: %s", symbol, exc)
