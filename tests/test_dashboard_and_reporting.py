from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from agy_ops.cli import app as ops_cli_app
from agy_ops.dashboard import (
    create_dashboard_app,
    is_lan_client_host,
    serve_dashboard,
    validate_dashboard_host,
)
from agy_ops.reporting import (
    build_daily_summary,
    build_morning_plan,
    build_readiness_report,
    render_cumulative_performance_png,
)
from agy_trader.core.config import load_app_config, load_universe
from agy_trader.core.control_plane import ControlPlane
from agy_trader.core.models import EarningsEvent, MacroPoint, NewsArticle, SecFilingEvent
from agy_trader.data.synthetic import generate_synthetic_dataset
from agy_trader.nlp.sentiment import LexiconSentimentScorer
from agy_trader.storage.db import StateDB
from agy_trader.storage.parquet_store import ParquetBarStore

REPO_CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"
runner = CliRunner()


def _seed_operational_state(data_dir: Path, *, now_utc: datetime) -> StateDB:
    db = StateDB(data_dir / "state.db")
    bar_store = ParquetBarStore(data_dir / "parquet")
    universe = load_universe(REPO_CONFIG_DIR)
    generate_synthetic_dataset(universe=universe, bar_store=bar_store, db=db, days=320, seed=7)

    # Score news so unscored backlog is 0
    scorer = LexiconSentimentScorer()
    while True:
        batch = db.get_unscored_news(scorer_model=scorer.model_name, limit=200)
        if not batch:
            break
        preds = scorer.score_articles(batch)
        db.update_news_scores(
            [
                (a.article_id, p.score, p.label, p.confidence, p.scorer_model)
                for a, p in zip(batch, preds, strict=True)
            ]
        )

    # Add fresh macro points (DGS3MO, VIXCLS)
    today_d = now_utc.date()
    db.upsert_macro(
        [
            MacroPoint(as_of_date=today_d - timedelta(days=2), series_id="DGS3MO", value=4.35),
            MacroPoint(as_of_date=today_d - timedelta(days=2), series_id="VIXCLS", value=17.2),
        ]
    )

    # Add recent earnings & SEC Form 4 / 8-K Item 4.02
    db.upsert_earnings([EarningsEvent(symbol="AAPL", earnings_date=today_d)])
    db.upsert_sec_filings(
        [
            SecFilingEvent(
                accession_number="0001-26-004020",
                symbol="MSFT",
                cik="0000789019",
                form_type="8-K",
                accepted_at=now_utc - timedelta(hours=3),
                items=["4.02"],
            ),
            SecFilingEvent(
                accession_number="0001-26-000004",
                symbol="NVDA",
                cik="0001045810",
                form_type="4",
                accepted_at=now_utc - timedelta(hours=5),
                net_insider_buy_usd=450_000.0,
                insider_buyer_count=2,
            ),
        ]
    )

    # Add forward-only RSS & recent model news
    db.upsert_news_articles(
        [
            NewsArticle(
                article_id="rss:fed:test1",
                published_at=now_utc - timedelta(hours=2),
                headline="Federal Reserve releases monetary policy report",
                source="rss:fed_fomc",
                symbols=["SPY", "TLT"],
                sentiment_score=0.15,
                sentiment_label="positive",
                confidence=0.7,
                scorer_model="lexicon-v1",
            ),
            NewsArticle(
                article_id="bz:test1",
                published_at=now_utc - timedelta(hours=1),
                headline="AAPL beats estimates with record services revenue",
                source="benzinga",
                symbols=["AAPL"],
                sentiment_score=0.85,
                sentiment_label="positive",
                confidence=0.9,
                scorer_model="lexicon-v1",
            ),
        ]
    )

    # Add 2 portfolio snapshots
    db.insert_portfolio_snapshot(
        timestamp=now_utc - timedelta(days=1),
        equity=100_000.0,
        cash=40_000.0,
        buying_power=140_000.0,
        gross_exposure=0.60,
        net_exposure=0.60,
        daily_pnl_pct=0.0,
        drawdown_pct=0.0,
        high_water_mark=100_000.0,
        spy_close=500.0,
        ew50_index=100.0,
        spmo_close=100.0,
        qmom_close=50.0,
    )
    db.insert_portfolio_snapshot(
        timestamp=now_utc,
        equity=102_500.0,
        cash=38_000.0,
        buying_power=138_000.0,
        gross_exposure=0.62,
        net_exposure=0.62,
        daily_pnl_pct=0.025,
        drawdown_pct=-0.01,
        high_water_mark=103_535.0,
        spy_close=505.0,
        ew50_index=101.5,
        spmo_close=102.0,
        qmom_close=50.25,
    )

    # Live positions with GTC stops
    db.replace_live_positions(
        [
            {
                "symbol": "AAPL",
                "qty": 50.0,
                "avg_entry_price": 195.0,
                "market_price": 200.0,
                "unrealized_pnl": 250.0,
                "stop_order_id": "stp-aapl-1",
                "stop_price": 184.0,
                "updated_at": now_utc,
            }
        ]
    )

    # Live orders (SPY ETF + AAPL equity)
    db.upsert_live_order(
        client_order_id="agy:20261120:1540:SPY:B:p2m0",
        broker_order_id="brk-spy-1",
        run_id="rebal-1",
        symbol="SPY",
        side="buy",
        order_type="limit",
        qty=20.0,
        limit_price=505.5,
        status="filled",
        filled_qty=20.0,
        filled_avg_price=505.2,
        reference_price=505.0,
        realized_slippage_bps=3.96,
        is_risk_reducing=False,
        submitted_at=now_utc,
        updated_at=now_utc,
    )
    db.upsert_live_order(
        client_order_id="agy:20261120:1540:AAPL:B:p2m0",
        broker_order_id="brk-aapl-1",
        run_id="rebal-1",
        symbol="AAPL",
        side="buy",
        order_type="limit",
        qty=50.0,
        limit_price=200.2,
        status="filled",
        filled_qty=50.0,
        filled_avg_price=200.1,
        reference_price=200.0,
        realized_slippage_bps=5.0,
        is_risk_reducing=False,
        submitted_at=now_utc,
        updated_at=now_utc,
    )

    # Control audit log + 4 fresh daemon heartbeats + boot/reconcile/rebalance events
    ControlPlane(db).set_exposure(0.95, actor="ops", reason="Test exposure audit", now=now_utc)
    for dname in ("market-data", "news-nlp", "trader", "dashboard"):
        db.upsert_daemon_heartbeat(
            dname,
            "healthy",
            {"pid": 12345, "rss_mb": 42.5},
            now_utc=now_utc - timedelta(seconds=10),
        )
    db.record_daemon_event("trader", "boot", {"paper_mode": True}, timestamp=now_utc - timedelta(hours=1))
    db.record_daemon_event("trader", "reconcile", {"diffs": 0}, timestamp=now_utc - timedelta(minutes=5))
    db.record_daemon_event(
        "trader",
        "rebalance",
        {"session_date": today_d.isoformat(), "checkpoint": "15:40", "status": "completed"},
        timestamp=now_utc,
    )
    return db


def test_dashboard_missing_db_and_host_guard(tmp_path: Path) -> None:
    empty_data = tmp_path / "empty_data"
    app = create_dashboard_app(empty_data, REPO_CONFIG_DIR)
    client = TestClient(app, client=("127.0.0.1", 50000))

    assert client.get("/").status_code == 200
    assert client.get("/api/overview").json()["has_data"] is False
    assert client.get("/api/equity-curve").json()["series"] == []
    assert client.get("/api/positions").json()["positions"] == []
    assert client.get("/api/orders").json()["orders"] == []
    assert client.get("/api/health").json()["wal_ok"] is False
    assert client.get("/api/intelligence").json()["model_news"] == []

    # Missing DB must NOT be created by read-only dashboard requests!
    assert not (empty_data / "state.db").exists()

    # Localhost, wildcard LAN binds, and explicit private LAN IPs are accepted
    for ok_host in (
        "127.0.0.1",
        "localhost",
        "::1",
        "0.0.0.0",
        "::",
        "192.168.1.50",
        "10.0.0.5",
        "172.16.0.5",
        "100.64.0.5",
        "fd00::1",
    ):
        assert validate_dashboard_host(ok_host) == ok_host

    # Public routable IPs, multicast, and arbitrary hostnames are rejected
    for bad_host in ("8.8.8.8", "1.1.1.1", "2606:4700:4700::1111", "224.0.0.1", "example.com", ""):
        with pytest.raises(ValueError, match="rejected"):
            serve_dashboard(empty_data, REPO_CONFIG_DIR, host=bad_host, port=8080)


def test_dashboard_lan_only_client_filter(tmp_path: Path) -> None:
    empty_data = tmp_path / "empty_data"
    app = create_dashboard_app(empty_data, REPO_CONFIG_DIR, lan_only=True)

    # Loopback, RFC 1918, link-local, RFC 6598 (Tailscale), and IPv4-mapped LAN clients allowed
    for allowed_ip in (
        "127.0.0.1",
        "::1",
        "192.168.1.42",
        "10.0.0.12",
        "172.20.10.2",
        "100.64.1.9",
        "fe80::1%en0",
        "fd12:3456::1",
        "::ffff:192.168.1.42",
    ):
        assert is_lan_client_host(allowed_ip) is True
        lan_client = TestClient(app, client=(allowed_ip, 50000))
        resp = lan_client.get("/api/overview")
        assert resp.status_code == 200, allowed_ip

    # Public IPs, unspecified wildcard, and non-IP peer hosts fail closed with 403
    for blocked_ip in (
        "8.8.8.8",
        "2606:4700:4700::1111",
        "::ffff:8.8.8.8",
        "0.0.0.0",
        "::",
        "testclient",
    ):
        assert is_lan_client_host(blocked_ip) is False
        wan_client = TestClient(app, client=(blocked_ip, 50000))
        resp = wan_client.get("/api/overview", headers={"X-Forwarded-For": "127.0.0.1"})
        assert resp.status_code == 403, blocked_ip
        assert resp.headers.get("x-content-type-options") == "nosniff"
        assert "default-src 'self'" in resp.headers.get("content-security-policy", "")


def test_dashboard_routes_read_only_and_405_mutations(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    now = datetime(2026, 11, 20, 20, 45, tzinfo=UTC)  # 15:45 ET Friday
    _seed_operational_state(data_dir, now_utc=now)

    # Confirm strict SQLite ?mode=ro rejects writes
    ro_db = StateDB(data_dir / "state.db", read_only=True)
    with pytest.raises(sqlite3.OperationalError):
        ro_db.upsert_daemon_heartbeat("evil", "hacked")

    app = create_dashboard_app(data_dir, REPO_CONFIG_DIR)
    client = TestClient(app, client=("127.0.0.1", 50000))

    assert client.get("/").status_code == 200
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/static/styles.css").status_code == 200

    ov = client.get("/api/overview")
    assert ov.status_code == 200
    ov_json = ov.json()
    assert ov_json["has_data"] is True
    assert ov_json["equity"] == 102_500.0
    assert ov_json["total_return_pct"] == pytest.approx(2.5)
    assert ov_json["spy_return_pct"] == pytest.approx(1.0)
    assert ov_json["ew50_return_pct"] == pytest.approx(1.5)
    assert ov_json["spmo_return_pct"] == pytest.approx(2.0)
    assert ov_json["qmom_return_pct"] == pytest.approx(0.5)
    assert ov_json["spmo_daily_return_pct"] == pytest.approx(2.0)
    assert ov_json["qmom_daily_return_pct"] == pytest.approx(0.5)
    assert ov_json["control_dials"]["exposure_multiplier"] == pytest.approx(0.95)

    curve = client.get("/api/equity-curve?limit=100")
    assert curve.status_code == 200
    series = curve.json()["series"]
    assert len(series) == 2
    assert series[0]["portfolio_index"] == 100.0
    assert series[1]["portfolio_index"] == 102.5
    assert series[1]["spy_index"] == 101.0
    assert series[1]["ew50_index"] == 101.5
    assert series[1]["spmo_index"] == 102.0
    assert series[1]["qmom_index"] == 100.5
    assert client.get("/api/equity-curve?limit=5001").status_code == 422

    pos = client.get("/api/positions")
    assert pos.status_code == 200
    p0 = pos.json()["positions"][0]
    assert p0["symbol"] == "AAPL"
    assert p0["stop_synced"] is True
    assert p0["distance_to_stop_pct"] == pytest.approx(8.0)

    orders = client.get("/api/orders?limit=50")
    assert orders.status_code == 200
    by_sym = {o["symbol"]: o for o in orders.json()["orders"]}
    assert by_sym["SPY"]["backtest_budget_bps"] == 5.0
    assert by_sym["AAPL"]["backtest_budget_bps"] == 10.0

    health = client.get("/api/health")
    assert health.status_code == 200
    h_json = health.json()
    assert h_json["wal_ok"] is True
    assert set(h_json["daemons"].keys()) == {"market-data", "news-nlp", "trader", "dashboard"}
    assert h_json["last_rebalance"] is not None

    intel = client.get("/api/intelligence?limit=20")
    assert intel.status_code == 200
    i_json = intel.json()
    assert any(a["article_id"] == "bz:test1" for a in i_json["model_news"])
    assert any(a["article_id"] == "rss:fed:test1" for a in i_json["forward_only_news"])
    assert all(not a["source"].startswith("rss:") for a in i_json["model_news"])
    assert len(i_json["sec_filings"]) == 2
    assert len(i_json["audit_log"]) >= 1

    # All mutating HTTP verbs must return 405 Method Not Allowed
    for path in ("/api/overview", "/api/orders", "/api/positions", "/api/health"):
        assert client.post(path).status_code == 405
        assert client.put(path).status_code == 405
        assert client.delete(path).status_code == 405
        assert client.patch(path).status_code == 405


def test_reporting_builders_and_agy_ops_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("NLP_BACKEND", "lexicon")
    empty_dir = tmp_path / "missing"
    missing_ready = build_readiness_report(empty_dir, REPO_CONFIG_DIR)
    assert missing_ready["status"] == "CRITICAL"

    data_dir = tmp_path / "data"
    # Match generate_synthetic_dataset's ending trading session (2025-12-31) at 15:45 ET
    now = datetime(2025, 12, 31, 20, 45, tzinfo=UTC)
    db = _seed_operational_state(data_dir, now_utc=now)

    ready = build_readiness_report(data_dir, REPO_CONFIG_DIR, now_utc=now)
    assert ready["status"] == "READY", ready["issues"]

    morning = build_morning_plan(data_dir, REPO_CONFIG_DIR, now_utc=now)
    assert morning["macro_regime_scale"] > 0.0
    assert any(r["symbol"] == "MSFT" for r in morning["restatement_blackouts"])
    assert "Morning Plan" in morning["markdown_summary"]

    # Isolated config checks: earnings_blackout_days=None vs earnings_blackout_days=2
    raw_strat = yaml.safe_load((REPO_CONFIG_DIR / "strategy.yaml").read_text(encoding="utf-8"))
    univ_txt = (REPO_CONFIG_DIR / "universe.yaml").read_text(encoding="utf-8")

    cfg_disabled = tmp_path / "cfg_earn_disabled"
    cfg_disabled.mkdir()
    raw_dis = {**raw_strat, "risk": {**raw_strat["risk"], "earnings_blackout_days": None}}
    (cfg_disabled / "strategy.yaml").write_text(yaml.safe_dump(raw_dis), encoding="utf-8")
    (cfg_disabled / "universe.yaml").write_text(univ_txt, encoding="utf-8")
    morning_disabled = build_morning_plan(data_dir, cfg_disabled, now_utc=now)
    assert morning_disabled["earnings_blackout_days"] is None
    assert morning_disabled["earnings_blackouts"] == []
    assert "**Earnings Blackouts Today:** Disabled" in morning_disabled["markdown_summary"]

    cfg_earn = tmp_path / "cfg_earn"
    cfg_earn.mkdir()
    raw_en = {**raw_strat, "risk": {**raw_strat["risk"], "earnings_blackout_days": 2}}
    (cfg_earn / "strategy.yaml").write_text(yaml.safe_dump(raw_en), encoding="utf-8")
    (cfg_earn / "universe.yaml").write_text(univ_txt, encoding="utf-8")
    morning_with_earn = build_morning_plan(data_dir, cfg_earn, now_utc=now)
    assert morning_with_earn["earnings_blackout_days"] == 2
    assert any(e["symbol"] == "AAPL" for e in morning_with_earn["earnings_blackouts"])
    assert "**Earnings Blackouts Today:** AAPL" in morning_with_earn["markdown_summary"]

    daily = build_daily_summary(data_dir, REPO_CONFIG_DIR, now_utc=now)
    assert daily["equity"] == 102_500.0
    assert daily["cumulative_return_pct"] == pytest.approx(2.5)
    assert daily["spmo_daily_return_pct"] == pytest.approx(2.0)
    assert daily["qmom_daily_return_pct"] == pytest.approx(0.5)
    assert daily["spmo_cumulative_return_pct"] == pytest.approx(2.0)
    assert daily["qmom_cumulative_return_pct"] == pytest.approx(0.5)
    assert "SPMO: +2.00%, QMOM: +0.50%" in daily["markdown_summary"]
    expected_headroom = load_app_config(REPO_CONFIG_DIR).risk.max_drawdown_halt_pct * 100.0 - 1.0
    assert daily["drawdown_headroom_pct"] == pytest.approx(expected_headroom)
    assert len(daily["todays_fills"]) == 2
    assert daily["mean_realized_slippage_bps"] == pytest.approx(4.48)
    assert "Daily Close Summary" in daily["markdown_summary"]

    # Unprotected open position -> CRITICAL readiness
    db.replace_live_positions(
        [
            {
                "symbol": "AAPL",
                "qty": 50.0,
                "avg_entry_price": 195.0,
                "market_price": 200.0,
                "unrealized_pnl": 250.0,
                "stop_order_id": None,
                "stop_price": None,
                "updated_at": now,
            }
        ]
    )
    crit = build_readiness_report(data_dir, REPO_CONFIG_DIR, now_utc=now)
    assert crit["status"] == "CRITICAL"
    assert any(i["check"] == "protective_stops" for i in crit["issues"])

    # CLI smoke tests
    res_ver = runner.invoke(ops_cli_app, ["version"])
    assert res_ver.exit_code == 0
    assert "agy-ops" in res_ver.stdout

    res_ready = runner.invoke(
        ops_cli_app,
        ["readiness", "--data-dir", str(data_dir), "--config-dir", str(REPO_CONFIG_DIR), "--json"],
    )
    assert res_ready.exit_code == 0, res_ready.output
    assert json.loads(res_ready.stdout)["status"] == "CRITICAL"

    res_mp = runner.invoke(
        ops_cli_app,
        ["morning-plan", "--data-dir", str(data_dir), "--config-dir", str(REPO_CONFIG_DIR), "--json"],
    )
    assert res_mp.exit_code == 0, res_mp.output
    assert "macro_regime_scale" in json.loads(res_mp.stdout)

    res_ds = runner.invoke(
        ops_cli_app,
        ["daily-summary", "--data-dir", str(data_dir), "--config-dir", str(REPO_CONFIG_DIR), "--json"],
    )
    assert res_ds.exit_code == 0, res_ds.output
    assert json.loads(res_ds.stdout)["equity"] == 102_500.0

    res_dash = runner.invoke(
        ops_cli_app,
        [
            "daemon",
            "dashboard",
            "--once",
            "--data-dir",
            str(data_dir),
            "--config-dir",
            str(REPO_CONFIG_DIR),
        ],
    )
    assert res_dash.exit_code == 0, res_dash.output
    assert json.loads(res_dash.stdout)["status"] == "healthy"

    # Accept 0.0.0.0 for LAN binding and reject public IPs via CLI too
    res_lan_host = runner.invoke(
        ops_cli_app,
        [
            "daemon",
            "dashboard",
            "--once",
            "--host",
            "0.0.0.0",
            "--data-dir",
            str(data_dir),
            "--config-dir",
            str(REPO_CONFIG_DIR),
        ],
    )
    assert res_lan_host.exit_code == 0, res_lan_host.output
    assert json.loads(res_lan_host.stdout)["host"] == "0.0.0.0"

    res_bad_host = runner.invoke(
        ops_cli_app,
        [
            "daemon",
            "dashboard",
            "--once",
            "--host",
            "8.8.8.8",
            "--data-dir",
            str(data_dir),
            "--config-dir",
            str(REPO_CONFIG_DIR),
        ],
    )
    assert res_bad_host.exit_code != 0

    out_manifests = tmp_path / "manifests"
    res_man = runner.invoke(
        ops_cli_app,
        ["render-manifests", "--target", "systemd", "--out-dir", str(out_manifests)],
    )
    assert res_man.exit_code == 0, res_man.output
    assert len(json.loads(res_man.stdout)["files"]) == 4


def test_m4_inception_snapshot_preserved_and_security_headers(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    now = datetime(2025, 12, 31, 20, 45, tzinfo=UTC)
    db = StateDB(data_dir / "state.db")

    # Insert inception snapshot (>90d ago) FIRST, then two invested snapshots (>90d ago), then current state
    inception_ts = now - timedelta(days=200)
    mid_ts = now - timedelta(days=120)
    mid2_ts = now - timedelta(days=100)
    db.insert_portfolio_snapshot(
        timestamp=inception_ts,
        equity=95_000.0,
        cash=95_000.0,
        buying_power=95_000.0,
        gross_exposure=0.0,
        net_exposure=0.0,
        daily_pnl_pct=0.0,
        drawdown_pct=0.0,
        high_water_mark=95_000.0,
        spy_close=450.0,
        ew50_index=90.0,
    )
    db.insert_portfolio_snapshot(
        timestamp=mid_ts,
        equity=97_000.0,
        cash=50_000.0,
        buying_power=100_000.0,
        gross_exposure=0.5,
        net_exposure=0.5,
        daily_pnl_pct=0.01,
        drawdown_pct=0.0,
        high_water_mark=97_000.0,
        spy_close=470.0,
        ew50_index=94.0,
    )
    db.insert_portfolio_snapshot(
        timestamp=mid2_ts,
        equity=98_500.0,
        cash=49_000.0,
        buying_power=98_500.0,
        gross_exposure=0.5,
        net_exposure=0.5,
        daily_pnl_pct=0.015,
        drawdown_pct=0.0,
        high_water_mark=98_500.0,
        spy_close=480.0,
        ew50_index=96.0,
    )
    _seed_operational_state(data_dir, now_utc=now)

    pruned = db.prune_old_telemetry(keep_days=90, now_utc=now)
    assert pruned["portfolio_snapshots"] == 1  # mid2_ts deleted; inception_ts & mid_ts preserved!
    first = db.get_first_portfolio_snapshot()
    assert first is not None
    assert first["equity"] == 95_000.0
    first_invested = db.get_first_invested_portfolio_snapshot()
    assert first_invested is not None
    assert first_invested["spy_close"] == 470.0

    # Verify security headers, disabled OpenAPI schema, peak_rss_mb, and preserved inception return
    app = create_dashboard_app(data_dir, REPO_CONFIG_DIR)
    client = TestClient(app, client=("127.0.0.1", 50000))

    assert client.get("/openapi.json").status_code == 404
    ov = client.get("/api/overview")
    assert ov.status_code == 200
    assert ov.headers.get("x-content-type-options") == "nosniff"
    assert "default-src 'self'" in ov.headers.get("content-security-policy", "")
    # 102,500 vs 95,000 inception; benchmarks anchored to first invested snapshot (470 / 94)
    assert ov.json()["total_return_pct"] == pytest.approx(((102_500.0 / 95_000.0) - 1.0) * 100.0, rel=1e-4)
    assert ov.json()["spy_return_pct"] == pytest.approx(((505.0 / 470.0) - 1.0) * 100.0, rel=1e-4)
    assert ov.json()["ew50_return_pct"] == pytest.approx(((101.5 / 94.0) - 1.0) * 100.0, rel=1e-4)
    assert ov.json()["spy_daily_return_pct"] == pytest.approx(1.0)
    assert ov.json()["ew50_daily_return_pct"] == pytest.approx(1.5)

    health = client.get("/api/health").json()
    assert health["daemons"]["trader"]["peak_rss_mb"] == 42.5

    daily = build_daily_summary(data_dir, REPO_CONFIG_DIR, now_utc=now)
    assert daily["cumulative_return_pct"] == pytest.approx(((102_500.0 / 95_000.0) - 1.0) * 100.0, rel=1e-4)
    assert daily["spy_cumulative_return_pct"] == pytest.approx(((505.0 / 470.0) - 1.0) * 100.0, rel=1e-4)
    assert daily["ew50_cumulative_return_pct"] == pytest.approx(((101.5 / 94.0) - 1.0) * 100.0, rel=1e-4)
    assert daily["spy_daily_return_pct"] == pytest.approx(1.0)
    assert daily["ew50_daily_return_pct"] == pytest.approx(1.5)


def test_daily_summary_benchmark_anchoring_rth_and_holidays(tmp_path: Path) -> None:
    from zoneinfo import ZoneInfo

    ny_tz = ZoneInfo("America/New_York")

    # Case 1-3: Cash-idle rally ignored, extended-hours stub quotes ignored,
    # Thanksgiving holiday (2026-11-26) skipped, Black Friday (2026-11-27) 13:00 ET early close respected.
    data_dir = tmp_path / "data_rth"
    data_dir.mkdir(parents=True)
    db = StateDB(data_dir / "state.db")

    # Pre-entry cash-idle snapshots on Nov 23 (SPY rallies +4% while account is 100% cash)
    db.insert_portfolio_snapshot(
        timestamp=datetime(2026, 11, 23, 10, 0, tzinfo=ny_tz).astimezone(UTC),
        equity=100_000.0,
        cash=100_000.0,
        buying_power=100_000.0,
        gross_exposure=0.0,
        net_exposure=0.0,
        daily_pnl_pct=0.0,
        drawdown_pct=0.0,
        high_water_mark=100_000.0,
        spy_close=480.7692,
        ew50_index=95.0,
    )
    # First invested snapshot on Nov 23 @ 15:40 ET (SPY = 500.0, EW-50 = 100.0)
    db.insert_portfolio_snapshot(
        timestamp=datetime(2026, 11, 23, 15, 40, tzinfo=ny_tz).astimezone(UTC),
        equity=100_000.0,
        cash=40_000.0,
        buying_power=140_000.0,
        gross_exposure=0.60,
        net_exposure=0.60,
        daily_pnl_pct=0.0,
        drawdown_pct=0.0,
        high_water_mark=100_000.0,
        spy_close=500.0,
        ew50_index=100.0,
    )
    # Nov 25 (Wed before Thanksgiving): RTH close @ 15:58 ET vs distorted post-close stub @ 17:00 ET
    db.insert_portfolio_snapshot(
        timestamp=datetime(2026, 11, 25, 15, 58, tzinfo=ny_tz).astimezone(UTC),
        equity=101_000.0,
        cash=40_000.0,
        buying_power=141_000.0,
        gross_exposure=0.60,
        net_exposure=0.60,
        daily_pnl_pct=0.01,
        drawdown_pct=0.0,
        high_water_mark=101_000.0,
        spy_close=505.0,
        ew50_index=101.0,
    )
    db.insert_portfolio_snapshot(
        timestamp=datetime(2026, 11, 25, 17, 0, tzinfo=ny_tz).astimezone(UTC),
        equity=101_000.0,
        cash=40_000.0,
        buying_power=141_000.0,
        gross_exposure=0.60,
        net_exposure=0.60,
        daily_pnl_pct=0.01,
        drawdown_pct=0.0,
        high_water_mark=101_000.0,
        spy_close=520.0,
        ew50_index=115.0,
    )
    # Nov 26 (Thanksgiving Day - NYSE holiday): stale/stub quote must be skipped
    db.insert_portfolio_snapshot(
        timestamp=datetime(2026, 11, 26, 12, 0, tzinfo=ny_tz).astimezone(UTC),
        equity=101_000.0,
        cash=40_000.0,
        buying_power=141_000.0,
        gross_exposure=0.60,
        net_exposure=0.60,
        daily_pnl_pct=0.0,
        drawdown_pct=0.0,
        high_water_mark=101_000.0,
        spy_close=490.0,
        ew50_index=90.0,
    )
    # Nov 27 (Black Friday - 13:00 ET early close): 12:58 ET RTH mark vs 14:00 ET post-close stub
    db.insert_portfolio_snapshot(
        timestamp=datetime(2026, 11, 27, 12, 58, tzinfo=ny_tz).astimezone(UTC),
        equity=102_000.0,
        cash=40_000.0,
        buying_power=142_000.0,
        gross_exposure=0.60,
        net_exposure=0.60,
        daily_pnl_pct=0.0099,
        drawdown_pct=0.0,
        high_water_mark=102_000.0,
        spy_close=510.05,
        ew50_index=103.02,
    )
    db.insert_portfolio_snapshot(
        timestamp=datetime(2026, 11, 27, 14, 0, tzinfo=ny_tz).astimezone(UTC),
        equity=102_000.0,
        cash=40_000.0,
        buying_power=142_000.0,
        gross_exposure=0.60,
        net_exposure=0.60,
        daily_pnl_pct=0.0099,
        drawdown_pct=0.0,
        high_water_mark=102_000.0,
        spy_close=530.0,
        ew50_index=120.0,
    )

    # Nov 28 (Saturday) & Nov 30 08:00 ET (Monday pre-market): closed-market hourly stub quotes must be ignored!
    db.insert_portfolio_snapshot(
        timestamp=datetime(2026, 11, 28, 10, 0, tzinfo=ny_tz).astimezone(UTC),
        equity=102_000.0,
        cash=40_000.0,
        buying_power=142_000.0,
        gross_exposure=0.60,
        net_exposure=0.60,
        daily_pnl_pct=0.0099,
        drawdown_pct=0.0,
        high_water_mark=102_000.0,
        spy_close=475.0,
        ew50_index=85.0,
    )
    db.insert_portfolio_snapshot(
        timestamp=datetime(2026, 11, 30, 8, 0, tzinfo=ny_tz).astimezone(UTC),
        equity=102_000.0,
        cash=40_000.0,
        buying_power=142_000.0,
        gross_exposure=0.60,
        net_exposure=0.60,
        daily_pnl_pct=0.0,
        drawdown_pct=0.0,
        high_water_mark=102_000.0,
        spy_close=470.0,
        ew50_index=82.0,
    )

    # Evaluate on Saturday Nov 28 AND Monday Nov 30 pre-open: both must select Fri Nov 27 12:58 ET vs Wed Nov 25 15:58 ET
    for eval_now in (
        datetime(2026, 11, 28, 16, 0, tzinfo=ny_tz).astimezone(UTC),
        datetime(2026, 11, 30, 8, 30, tzinfo=ny_tz).astimezone(UTC),
    ):
        summary = build_daily_summary(data_dir, REPO_CONFIG_DIR, now_utc=eval_now)
        assert summary["spy_daily_return_pct"] == pytest.approx(((510.05 / 505.0) - 1.0) * 100.0, rel=1e-4)
        assert summary["ew50_daily_return_pct"] == pytest.approx(((103.02 / 101.0) - 1.0) * 100.0, rel=1e-4)
        # Cumulative benchmark anchored to first invested snapshot (500.0 / 100.0), NOT cash-idle 480.7692
        assert summary["spy_cumulative_return_pct"] == pytest.approx(((510.05 / 500.0) - 1.0) * 100.0, rel=1e-4)
        assert summary["ew50_cumulative_return_pct"] == pytest.approx(((103.02 / 100.0) - 1.0) * 100.0, rel=1e-4)
        assert summary["benchmark_anchor_timestamp"] is not None

    # Also verify /api/equity-curve anchors SPY/EW-50 to first invested snapshot (500.0 / 100.0)
    app = create_dashboard_app(data_dir, REPO_CONFIG_DIR)
    client = TestClient(app, client=("127.0.0.1", 50000))
    ov = client.get("/api/overview").json()
    assert ov["spy_daily_return_pct"] == pytest.approx(summary["spy_daily_return_pct"])
    assert ov["ew50_daily_return_pct"] == pytest.approx(summary["ew50_daily_return_pct"])
    assert ov["spy_return_pct"] == pytest.approx(summary["spy_cumulative_return_pct"])
    assert ov["ew50_return_pct"] == pytest.approx(summary["ew50_cumulative_return_pct"])

    curve_series = client.get("/api/equity-curve").json()["series"]
    # Index 1 is first invested snapshot (500.0 / 100.0) -> 100.0 baseline
    assert curve_series[1]["spy_index"] == pytest.approx(100.0)
    assert curve_series[1]["ew50_index"] == pytest.approx(100.0)

    # Case 4: Uninvested account (gross_exposure == 0.0 on all rows)
    cash_dir = tmp_path / "data_cash_only"
    cash_dir.mkdir(parents=True)
    cash_db = StateDB(cash_dir / "state.db")
    cash_db.insert_portfolio_snapshot(
        timestamp=datetime(2026, 11, 24, 15, 55, tzinfo=ny_tz).astimezone(UTC),
        equity=100_000.0,
        cash=100_000.0,
        buying_power=100_000.0,
        gross_exposure=0.0,
        net_exposure=0.0,
        daily_pnl_pct=0.0,
        drawdown_pct=0.0,
        high_water_mark=100_000.0,
        spy_close=500.0,
        ew50_index=100.0,
    )
    cash_db.insert_portfolio_snapshot(
        timestamp=datetime(2026, 11, 25, 15, 55, tzinfo=ny_tz).astimezone(UTC),
        equity=100_000.0,
        cash=100_000.0,
        buying_power=100_000.0,
        gross_exposure=0.0,
        net_exposure=0.0,
        daily_pnl_pct=0.0,
        drawdown_pct=0.0,
        high_water_mark=100_000.0,
        spy_close=505.0,
        ew50_index=102.0,
    )
    cash_summary = build_daily_summary(
        cash_dir,
        REPO_CONFIG_DIR,
        now_utc=datetime(2026, 11, 25, 16, 5, tzinfo=ny_tz).astimezone(UTC),
    )
    assert cash_summary["spy_cumulative_return_pct"] is None
    assert cash_summary["ew50_cumulative_return_pct"] is None
    assert cash_summary["benchmark_anchor_timestamp"] is None
    assert cash_summary["spy_daily_return_pct"] == pytest.approx(1.0)
    assert cash_summary["ew50_daily_return_pct"] == pytest.approx(2.0)
    assert (
        "since first trade — SPY: N/A, EW-50: N/A, SPMO: N/A, QMOM: N/A"
        in cash_summary["markdown_summary"]
    )


def test_benchmark_parquet_fallback_for_historical_snapshots(tmp_path: Path) -> None:
    from zoneinfo import ZoneInfo

    import pandas as pd

    ny_tz = ZoneInfo("America/New_York")
    data_dir = tmp_path / "data_parquet_fallback"
    db = StateDB(data_dir / "state.db")
    bar_store = ParquetBarStore(data_dir / "parquet")

    # Seed Parquet 1d bars for SPMO and QMOM across two sessions (Nov 23 and Nov 24)
    for sym, closes in (("SPMO", [100.0, 103.0]), ("QMOM", [50.0, 51.0])):
        df = pd.DataFrame(
            {
                "timestamp": [
                    datetime(2026, 11, 23, 21, 0, tzinfo=UTC),
                    datetime(2026, 11, 24, 21, 0, tzinfo=UTC),
                ],
                "open": closes,
                "high": closes,
                "low": closes,
                "close": closes,
                "volume": [100_000.0, 100_000.0],
                "vwap": closes,
            }
        )
        bar_store.save_bars(sym, df, timeframe="1d", allow_overwrite=True)

    # Seed historical snapshots with spmo_close=None, qmom_close=None
    db.insert_portfolio_snapshot(
        timestamp=datetime(2026, 11, 23, 15, 55, tzinfo=ny_tz).astimezone(UTC),
        equity=100_000.0,
        cash=40_000.0,
        buying_power=140_000.0,
        gross_exposure=0.60,
        net_exposure=0.60,
        daily_pnl_pct=0.0,
        drawdown_pct=0.0,
        high_water_mark=100_000.0,
        spy_close=500.0,
        ew50_index=100.0,
        spmo_close=None,
        qmom_close=None,
    )
    db.insert_portfolio_snapshot(
        timestamp=datetime(2026, 11, 24, 15, 55, tzinfo=ny_tz).astimezone(UTC),
        equity=101_000.0,
        cash=40_000.0,
        buying_power=141_000.0,
        gross_exposure=0.60,
        net_exposure=0.60,
        daily_pnl_pct=0.01,
        drawdown_pct=0.0,
        high_water_mark=101_000.0,
        spy_close=505.0,
        ew50_index=101.0,
        spmo_close=None,
        qmom_close=None,
    )

    summary = build_daily_summary(
        data_dir,
        REPO_CONFIG_DIR,
        now_utc=datetime(2026, 11, 24, 16, 5, tzinfo=ny_tz).astimezone(UTC),
    )
    assert summary["spmo_daily_return_pct"] == pytest.approx(3.0)
    assert summary["qmom_daily_return_pct"] == pytest.approx(2.0)
    assert summary["spmo_cumulative_return_pct"] == pytest.approx(3.0)
    assert summary["qmom_cumulative_return_pct"] == pytest.approx(2.0)

    app = create_dashboard_app(data_dir, REPO_CONFIG_DIR)
    client = TestClient(app, client=("127.0.0.1", 50000))
    ov = client.get("/api/overview").json()
    assert ov["spmo_return_pct"] == pytest.approx(3.0)
    assert ov["qmom_return_pct"] == pytest.approx(2.0)
    assert ov["spmo_daily_return_pct"] == pytest.approx(3.0)
    assert ov["qmom_daily_return_pct"] == pytest.approx(2.0)

    series = client.get("/api/equity-curve").json()["series"]
    assert series[0]["spmo_index"] == pytest.approx(100.0)
    assert series[0]["qmom_index"] == pytest.approx(100.0)
    assert series[1]["spmo_index"] == pytest.approx(103.0)
    assert series[1]["qmom_index"] == pytest.approx(102.0)


def test_reporting_hybrid_software_stops_and_readiness_escalation(tmp_path: Path) -> None:
    """MEDIUM #12: digests annotate (software), (GTC+sw), MISSING GTC, and escalate when trader is down."""
    data_dir = tmp_path / "data"
    now = datetime(2025, 12, 31, 20, 45, tzinfo=UTC)
    db = _seed_operational_state(data_dir, now_utc=now)

    # Seed hybrid, software-only, and missing-GTC-with-target positions
    db.replace_live_positions(
        [
            {
                "symbol": "MINI",
                "qty": 0.45,
                "avg_entry_price": 500.0,
                "market_price": 505.0,
                "unrealized_pnl": 2.25,
                "stop_order_id": "software",
                "stop_price": 475.0,
                "updated_at": now,
            },
            {
                "symbol": "NVDA",
                "qty": 5.75,
                "avg_entry_price": 120.0,
                "market_price": 125.0,
                "unrealized_pnl": 28.75,
                "stop_order_id": "stp-nvda-5",
                "stop_price": 115.0,
                "updated_at": now,
            },
            {
                "symbol": "AAPL",
                "qty": 10.0,
                "avg_entry_price": 195.0,
                "market_price": 200.0,
                "unrealized_pnl": 50.0,
                "stop_order_id": None,
                "stop_price": 190.0,
                "updated_at": now,
            },
        ]
    )

    morning = build_morning_plan(data_dir, REPO_CONFIG_DIR, now_utc=now)
    md = morning["markdown_summary"]
    assert "$475.00 (software)" in md
    assert "$115.00 (GTC+sw)" in md
    assert "MISSING GTC (target $190.00)" in md

    # Remove AAPL missing GTC so only MINI (software) + NVDA (GTC+sw) remain -> READY when trader healthy
    db.replace_live_positions(
        [
            {
                "symbol": "MINI",
                "qty": 0.45,
                "avg_entry_price": 500.0,
                "market_price": 505.0,
                "unrealized_pnl": 2.25,
                "stop_order_id": "software",
                "stop_price": 475.0,
                "updated_at": now,
            },
            {
                "symbol": "NVDA",
                "qty": 5.75,
                "avg_entry_price": 120.0,
                "market_price": 125.0,
                "unrealized_pnl": 28.75,
                "stop_order_id": "stp-nvda-5",
                "stop_price": 115.0,
                "updated_at": now,
            },
        ]
    )
    ready_ok = build_readiness_report(data_dir, REPO_CONFIG_DIR, now_utc=now)
    assert ready_ok["status"] == "READY", ready_ok["issues"]
    stop_chk_ok = next(c for c in ready_ok["checks"] if c["name"] == "protective_stops")
    assert stop_chk_ok["severity"] == "ok"
    assert "software-monitored" in stop_chk_ok["message"]

    # When trader daemon becomes stale/critical while software-only position exists -> protective_stops escalates to critical!
    db.upsert_daemon_heartbeat(
        "trader",
        "critical",
        {"pid": 12345},
        now_utc=now - timedelta(hours=1),
    )
    ready_crit = build_readiness_report(data_dir, REPO_CONFIG_DIR, now_utc=now)
    assert ready_crit["status"] == "CRITICAL"
    stop_chk_crit = next(c for c in ready_crit["checks"] if c["name"] == "protective_stops")
    assert stop_chk_crit["severity"] == "critical"
    assert "MINI" in stop_chk_crit["message"]


def test_readiness_strict_and_overdue_monthly_rebalance_and_failed_orders(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = tmp_path / "data"
    cfg_dir = tmp_path / "cfg"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    raw_strat = yaml.safe_load((REPO_CONFIG_DIR / "strategy.yaml").read_text(encoding="utf-8"))
    raw_strat["strategy"]["rebalance_schedule"] = "monthly_first"
    (cfg_dir / "strategy.yaml").write_text(yaml.safe_dump(raw_strat), encoding="utf-8")
    (cfg_dir / "universe.yaml").write_text(
        (REPO_CONFIG_DIR / "universe.yaml").read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    now = datetime(2025, 12, 31, 20, 45, tzinfo=UTC)
    db = _seed_operational_state(data_dir, now_utc=now)

    import agy_ops.cli as ops_cli

    orig_build_readiness = ops_cli.build_readiness_report
    monkeypatch.setattr(
        ops_cli,
        "build_readiness_report",
        lambda d, c, **kw: orig_build_readiness(d, c, now_utc=kw.get("now_utc") or now),
    )

    # Readiness is READY when healthy -> agy-ops readiness --strict exits 0
    res_ok = runner.invoke(
        ops_cli_app,
        ["readiness", "--strict", "--data-dir", str(data_dir), "--config-dir", str(cfg_dir)],
    )
    assert res_ok.exit_code == 0, res_ok.output

    # Remove completed rebalance events and replace with Nov inception snapshot + Dec failed_execution + failed live_order
    with db._connect() as conn, conn:
        conn.execute("DELETE FROM daemon_events WHERE event_type = 'rebalance'")
        conn.execute("DELETE FROM live_orders")

    db.insert_portfolio_snapshot(
        timestamp=datetime(2025, 11, 28, 20, 40, tzinfo=UTC),
        equity=99_000.0,
        cash=99_000.0,
        buying_power=99_000.0,
        gross_exposure=0.0,
        net_exposure=0.0,
        daily_pnl_pct=0.0,
        drawdown_pct=0.0,
        high_water_mark=99_000.0,
        spy_close=495.0,
        ew50_index=99.0,
    )

    db.record_daemon_event(
        "trader",
        "rebalance",
        {
            "session_date": "2025-12-01",
            "checkpoint": "15:40",
            "status": "failed_execution",
            "errors": ["MDT: 40310000 held_for_orders"],
        },
        timestamp=datetime(2025, 12, 1, 20, 40, tzinfo=UTC),
    )
    db.record_daemon_event(
        "trader",
        "rebalance",
        {
            "session_date": "2025-12-31",
            "checkpoint": "15:40",
            "status": "failed_execution",
            "errors": ["MDT: 40310000 held_for_orders"],
        },
        timestamp=now - timedelta(minutes=5),
    )
    db.upsert_live_order(
        client_order_id="agy:20251231:1540:MDT:S:p1m0",
        run_id="rebal-fail",
        symbol="MDT",
        side="sell",
        order_type="market",
        qty=18.0,
        status="error",
        reference_price=90.0,
        is_risk_reducing=True,
        error_message="40310000 held_for_orders",
        submitted_at=now - timedelta(minutes=5),
        updated_at=now - timedelta(minutes=5),
    )

    crit = build_readiness_report(data_dir, cfg_dir, now_utc=now)
    assert crit["status"] == "CRITICAL"
    assert crit["rebalance_health"]["is_overdue"] is True
    by_check = {c["name"]: c for c in crit["checks"]}
    assert by_check["rebalance_health"]["severity"] == "critical"
    assert by_check["order_execution_errors"]["severity"] == "critical"
    assert by_check["daemon_errors_24h"]["severity"] == "critical"

    # CLI --strict returns exit 2 on CRITICAL, 1 on DEGRADED
    res_crit = runner.invoke(
        ops_cli_app,
        ["readiness", "--strict", "--data-dir", str(data_dir), "--config-dir", str(cfg_dir), "--json"],
    )
    assert res_crit.exit_code == 2

    # Clear errors and pause new entries -> DEGRADED -> --strict exits 1
    with db._connect() as conn, conn:
        conn.execute("DELETE FROM live_orders")
        conn.execute("DELETE FROM daemon_events")
    ControlPlane(db).set_pause(True, actor="test", reason="manual pause")
    res_deg = runner.invoke(
        ops_cli_app,
        ["readiness", "--strict", "--data-dir", str(data_dir), "--config-dir", str(cfg_dir)],
    )
    assert res_deg.exit_code == 1

    # Re-add failed state at `now` for daily_summary and at `wall_now` for dashboard routes
    ControlPlane(db).set_pause(False, actor="test", reason="resume")
    db.record_daemon_event(
        "trader",
        "rebalance",
        {
            "session_date": "2025-12-01",
            "checkpoint": "15:40",
            "status": "failed_execution",
            "errors": ["MDT: 40310000 held_for_orders"],
        },
        timestamp=datetime(2025, 12, 1, 20, 40, tzinfo=UTC),
    )
    db.record_daemon_event(
        "trader",
        "rebalance",
        {
            "session_date": "2025-12-31",
            "checkpoint": "15:40",
            "status": "failed_execution",
            "errors": ["MDT: 40310000 held_for_orders"],
        },
        timestamp=now,
    )
    db.upsert_live_order(
        client_order_id="agy:20251231:1540:MDT:S:p1m0",
        run_id="rebal-fail",
        symbol="MDT",
        side="sell",
        order_type="market",
        qty=18.0,
        status="error",
        reference_price=90.0,
        is_risk_reducing=True,
        error_message="40310000 held_for_orders",
        submitted_at=now,
        updated_at=now,
    )

    daily = build_daily_summary(data_dir, cfg_dir, now_utc=now)
    assert daily["todays_fills"] == []
    assert len(daily["todays_failed_orders"]) == 1
    assert daily["execution_health"]["monthly_rebalance_overdue"] is True
    assert daily["execution_health"]["todays_failed_count"] == 1
    assert "Failed / Unfilled Orders Today" in daily["markdown_summary"]
    assert "40310000 held_for_orders" in daily["markdown_summary"]

    wall_now = datetime.now(UTC)
    db.record_daemon_event(
        "trader",
        "rebalance",
        {
            "session_date": wall_now.date().isoformat(),
            "checkpoint": "15:40",
            "status": "failed_execution",
            "errors": ["MDT: 40310000 held_for_orders"],
        },
        timestamp=wall_now,
    )
    db.upsert_live_order(
        client_order_id="agy:live:1540:MDT:S:p1m0",
        run_id="rebal-fail-live",
        symbol="MDT",
        side="sell",
        order_type="market",
        qty=18.0,
        status="error",
        reference_price=90.0,
        is_risk_reducing=True,
        error_message="40310000 held_for_orders",
        submitted_at=wall_now,
        updated_at=wall_now,
    )

    app = create_dashboard_app(data_dir, cfg_dir)
    client = TestClient(app, client=("127.0.0.1", 50000))
    ov = client.get("/api/overview").json()
    assert ov["execution_health"]["failed_orders_48h_count"] == 1
    assert ov["execution_health"]["latest_rebalance_status"] == "failed_execution"

    health = client.get("/api/health").json()
    assert health["last_rebalance"]["details"]["status"] == "failed_execution"
    assert health["execution_health"]["daemon_errors_24h"] >= 1

    orders = client.get("/api/orders").json()
    assert orders["orders"][0]["status"] == "error"
    assert orders["orders"][0]["error_message"] == "40310000 held_for_orders"


def test_daily_summary_fallback_not_failed_event_error_and_midmonth_monthly_last(
    tmp_path: Path,
) -> None:
    # 1) Routine limit->market fallback is NOT flagged as failed in build_daily_summary
    data_dir = tmp_path / "data_fb"
    now = datetime(2025, 12, 31, 20, 45, tzinfo=UTC)
    db = _seed_operational_state(data_dir, now_utc=now)
    with db._connect() as conn, conn:
        conn.execute("DELETE FROM live_orders")

    db.upsert_live_order(
        client_order_id="agy:20251231:1540:AAPL:B:p2m0",
        broker_order_id="brk-lim-1",
        run_id="fb-run",
        symbol="AAPL",
        side="buy",
        order_type="limit",
        qty=10.0,
        limit_price=200.0,
        status="canceled",
        filled_qty=0.0,
        filled_avg_price=None,
        reference_price=200.0,
        is_risk_reducing=False,
        submitted_at=now,
        updated_at=now,
    )
    db.upsert_live_order(
        client_order_id="agy:20251231:1540:AAPL:B:p2k0",
        broker_order_id="brk-mkt-1",
        run_id="fb-run",
        symbol="AAPL",
        side="buy",
        order_type="market",
        qty=10.0,
        status="filled",
        filled_qty=10.0,
        filled_avg_price=200.1,
        reference_price=200.0,
        realized_slippage_bps=5.0,
        is_risk_reducing=False,
        submitted_at=now + timedelta(seconds=10),
        updated_at=now + timedelta(seconds=10),
    )

    daily = build_daily_summary(data_dir, REPO_CONFIG_DIR, now_utc=now)
    assert daily["todays_failed_orders"] == []
    assert daily["execution_health"]["todays_failed_count"] == 0
    assert len(daily["todays_fills"]) == 1
    assert daily["todays_fills"][0]["client_order_id"] == "agy:20251231:1540:AAPL:B:p2k0"

    # 2) Self-recovered rebalance clears old rebalance/execution_alert, while event_type="error" triggers CRITICAL
    db.record_daemon_event(
        "trader",
        "rebalance",
        {"session_date": "2025-12-31", "checkpoint": "15:40", "status": "failed_execution"},
        timestamp=now - timedelta(minutes=10),
    )
    db.record_daemon_event(
        "trader",
        "rebalance",
        {"session_date": "2025-12-31", "checkpoint": "15:40", "status": "completed"},
        timestamp=now - timedelta(minutes=5),
    )
    r_recovered = build_readiness_report(data_dir, REPO_CONFIG_DIR, now_utc=now)
    assert r_recovered["status"] == "READY"
    assert next(c for c in r_recovered["checks"] if c["name"] == "daemon_errors_24h")["severity"] == "ok"

    db.record_daemon_event(
        "market-data",
        "error",
        {"message": "corporate action sync failed"},
        timestamp=now - timedelta(minutes=1),
    )
    r_err = build_readiness_report(data_dir, REPO_CONFIG_DIR, now_utc=now)
    assert r_err["status"] == "CRITICAL"
    assert next(c for c in r_err["checks"] if c["name"] == "daemon_errors_24h")["severity"] == "critical"

    # 3) Mid-month monthly_last deploy must NOT falsely flag prior month overdue
    ml_data = tmp_path / "data_ml"
    ml_cfg = tmp_path / "cfg_ml"
    ml_cfg.mkdir(parents=True, exist_ok=True)
    raw_strat = yaml.safe_load((REPO_CONFIG_DIR / "strategy.yaml").read_text(encoding="utf-8"))
    raw_strat["strategy"]["rebalance_schedule"] = "monthly_last"
    (ml_cfg / "strategy.yaml").write_text(yaml.safe_dump(raw_strat), encoding="utf-8")
    (ml_cfg / "universe.yaml").write_text(
        (REPO_CONFIG_DIR / "universe.yaml").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    eval_now = datetime(2025, 12, 15, 20, 45, tzinfo=UTC)
    ml_db = _seed_operational_state(ml_data, now_utc=eval_now)
    # Remove any snapshot prior to Dec 10 and record mid-month Dec 10 rebalance
    with ml_db._connect() as conn, conn:
        conn.execute("DELETE FROM portfolio_snapshots")
        conn.execute("DELETE FROM daemon_events WHERE event_type = 'rebalance'")
    ml_db.insert_portfolio_snapshot(
        timestamp=datetime(2025, 12, 10, 20, 40, tzinfo=UTC),
        equity=100_000.0,
        cash=100_000.0,
        buying_power=100_000.0,
        gross_exposure=0.0,
        net_exposure=0.0,
        daily_pnl_pct=0.0,
        drawdown_pct=0.0,
        high_water_mark=100_000.0,
        spy_close=500.0,
        ew50_index=100.0,
    )
    ml_db.record_daemon_event(
        "trader",
        "rebalance",
        {"session_date": "2025-12-10", "checkpoint": "15:40", "status": "completed"},
        timestamp=datetime(2025, 12, 10, 20, 40, tzinfo=UTC),
    )
    ml_ready = build_readiness_report(ml_data, ml_cfg, now_utc=eval_now)
    assert ml_ready["rebalance_health"]["is_overdue"] is False


def test_23_5_overnight_drift_rth_alignment_for_overview_curve_digest_and_chart(
    tmp_path: Path,
) -> None:
    """Verify digests, PNG chart, /api/overview, and /api/equity-curve stay apples-to-apples during 23/5 overnight drift."""
    from zoneinfo import ZoneInfo

    ny_tz = ZoneInfo("America/New_York")
    data_dir = tmp_path / "data_235_ui"
    rth_day2 = datetime(2026, 12, 7, 15, 55, tzinfo=ny_tz).astimezone(UTC)
    db = _seed_operational_state(data_dir, now_utc=rth_day2)
    with db._connect() as conn, conn:
        conn.execute("DELETE FROM portfolio_snapshots")

    t_rth_1 = datetime(2026, 12, 4, 15, 55, tzinfo=ny_tz).astimezone(UTC)
    t_rth_2 = datetime(2026, 12, 7, 15, 55, tzinfo=ny_tz).astimezone(UTC)
    t_off_1 = datetime(2026, 12, 7, 23, 0, tzinfo=ny_tz).astimezone(UTC)
    t_off_2 = datetime(2026, 12, 8, 1, 30, tzinfo=ny_tz).astimezone(UTC)

    db.insert_portfolio_snapshot(
        timestamp=t_rth_1,
        equity=100_000.0,
        cash=50_000.0,
        buying_power=150_000.0,
        gross_exposure=0.5,
        net_exposure=0.5,
        daily_pnl_pct=0.0,
        drawdown_pct=0.0,
        high_water_mark=100_000.0,
        spy_close=728.0,
        ew50_index=100.0,
        spmo_close=128.0,
        qmom_close=68.0,
    )
    db.insert_portfolio_snapshot(
        timestamp=t_rth_2,
        equity=101_000.0,
        cash=50_000.0,
        buying_power=151_000.0,
        gross_exposure=0.5,
        net_exposure=0.5,
        daily_pnl_pct=0.01,
        drawdown_pct=-0.005,
        high_water_mark=101_500.0,
        spy_close=720.72,
        ew50_index=101.0,
        spmo_close=126.72,
        qmom_close=67.32,
    )
    # Overnight 23/5 snapshots: live equity rallies to 105,000 while benchmarks stay frozen at RTH close
    db.insert_portfolio_snapshot(
        timestamp=t_off_1,
        equity=103_000.0,
        cash=50_000.0,
        buying_power=153_000.0,
        gross_exposure=0.5,
        net_exposure=0.5,
        daily_pnl_pct=0.03,
        drawdown_pct=0.0,
        high_water_mark=101_500.0,
        spy_close=720.72,
        ew50_index=101.0,
        spmo_close=126.72,
        qmom_close=67.32,
    )
    db.insert_portfolio_snapshot(
        timestamp=t_off_2,
        equity=105_000.0,
        cash=50_000.0,
        buying_power=155_000.0,
        gross_exposure=0.5,
        net_exposure=0.5,
        daily_pnl_pct=0.05,
        drawdown_pct=0.0,
        high_water_mark=101_500.0,
        spy_close=720.72,
        ew50_index=101.0,
        spmo_close=126.72,
        qmom_close=67.32,
    )

    daily = build_daily_summary(data_dir, REPO_CONFIG_DIR, now_utc=t_off_2)
    assert daily["equity"] == pytest.approx(101_000.0)
    assert daily["live_equity"] == pytest.approx(105_000.0)
    assert daily["cumulative_return_pct"] == pytest.approx(1.0)
    assert daily["daily_return_pct"] == pytest.approx(1.0)

    png_bytes = render_cumulative_performance_png(data_dir)
    assert png_bytes is not None
    assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n")

    app = create_dashboard_app(data_dir, REPO_CONFIG_DIR)
    client = TestClient(app, client=("127.0.0.1", 50000))
    ov = client.get("/api/overview").json()
    assert ov["equity"] == pytest.approx(105_000.0)
    assert ov["equity_session"] == "off_hours"
    assert ov["rth_equity"] == pytest.approx(101_000.0)
    assert ov["total_return_pct"] == pytest.approx(1.0)
    assert ov["live_total_return_pct"] == pytest.approx(5.0)
    assert ov["overnight_drift_pct"] == pytest.approx(((105_000.0 / 101_000.0) - 1.0) * 100.0, rel=1e-4)
    assert ov["daily_pnl_pct"] == pytest.approx(1.0)

    curve = client.get("/api/equity-curve?limit=100").json()["series"]
    assert len(curve) == 2
    assert curve[-1]["equity"] == pytest.approx(101_000.0)
    assert curve[-1]["portfolio_index"] == pytest.approx(101.0)

    curve_small = client.get("/api/equity-curve?limit=2").json()["series"]
    assert len(curve_small) == 2
    assert curve_small[-1]["equity"] == pytest.approx(101_000.0)


def test_daily_summary_includes_failed_stop_orders_without_affecting_fills(
    tmp_path: Path,
) -> None:
    data_dir = tmp_path / "data_stop_fail"
    now = datetime(2025, 12, 31, 20, 45, tzinfo=UTC)
    db = _seed_operational_state(data_dir, now_utc=now)
    with db._connect() as conn, conn:
        conn.execute("DELETE FROM live_orders")

    # Successful filled stop should NOT appear in fills or failed orders; errored stop MUST appear in failed orders
    db.upsert_live_order(
        client_order_id="agy:20251231:1540:AAPL:S:stp1",
        broker_order_id="brk-stp-ok",
        run_id="r-stp",
        symbol="AAPL",
        side="sell",
        order_type="stop",
        qty=5.0,
        stop_price=190.0,
        status="filled",
        filled_qty=5.0,
        filled_avg_price=189.9,
        reference_price=190.0,
        is_risk_reducing=True,
        submitted_at=now - timedelta(minutes=2),
        updated_at=now - timedelta(minutes=2),
    )
    db.upsert_live_order(
        client_order_id="agy:20251231:1540:MSFT:S:stp2",
        run_id="r-stp",
        symbol="MSFT",
        side="sell",
        order_type="stop",
        qty=4.0,
        stop_price=380.0,
        status="error",
        filled_qty=0.0,
        reference_price=400.0,
        is_risk_reducing=True,
        error_message="MSFT: failed to submit GTC stop order",
        submitted_at=now - timedelta(minutes=1),
        updated_at=now - timedelta(minutes=1),
    )

    daily = build_daily_summary(data_dir, REPO_CONFIG_DIR, now_utc=now)
    assert daily["todays_fills"] == []
    assert len(daily["todays_failed_orders"]) == 1
    assert daily["todays_failed_orders"][0]["symbol"] == "MSFT"
    assert daily["todays_failed_orders"][0]["order_type"] == "stop"
    assert "GTC stop" in (daily["todays_failed_orders"][0]["error_message"] or "")


def test_readiness_ignores_self_healed_corporate_action_rebackfill_but_alerts_on_failed_rebackfill(
    tmp_path: Path,
) -> None:
    data_dir = tmp_path / "data_ca_ready"
    now = datetime(2025, 12, 31, 21, 15, tzinfo=UTC)
    db = _seed_operational_state(data_dir, now_utc=now)

    # Both new corporate_action_rebackfill event and legacy error event with rebackfilled=True stay READY
    db.record_daemon_event(
        "market-data",
        "corporate_action_rebackfill",
        {
            "kind": "corporate_action_mismatch",
            "symbol": "BLK",
            "error": "Overlapping close mismatch",
            "rebackfilled": True,
            "rebackfilled_rows": 387,
        },
        timestamp=now - timedelta(minutes=10),
    )
    db.record_daemon_event(
        "market-data",
        "error",
        {
            "kind": "corporate_action_mismatch",
            "symbol": "ROST",
            "error": "Overlapping close mismatch",
            "rebackfilled": True,
            "rebackfilled_rows": 387,
        },
        timestamp=now - timedelta(minutes=9),
    )
    ready_ok = build_readiness_report(data_dir, REPO_CONFIG_DIR, now_utc=now)
    assert ready_ok["status"] == "READY", ready_ok["issues"]
    assert ready_ok["summary"]["daemon_errors_24h"] == 0

    # Failed rebackfill (rebackfilled=False) MUST still mark readiness CRITICAL
    db.record_daemon_event(
        "market-data",
        "error",
        {
            "kind": "corporate_action_mismatch",
            "symbol": "SPY",
            "error": "Overlapping close mismatch",
            "rebackfilled": False,
            "rebackfilled_rows": 0,
            "rebackfill_error": "short_refetch:10<300",
        },
        timestamp=now - timedelta(minutes=5),
    )
    ready_crit = build_readiness_report(data_dir, REPO_CONFIG_DIR, now_utc=now)
    assert ready_crit["status"] == "CRITICAL"
    assert ready_crit["summary"]["daemon_errors_24h"] == 1
    err_chk = next(c for c in ready_crit["checks"] if c["name"] == "daemon_errors_24h")
    assert err_chk["severity"] == "critical"


