from __future__ import annotations

import json
import math
import sqlite3
from collections import defaultdict
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import closing, contextmanager
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

from agy_trader.core.config import LLMQuotaConfig
from agy_trader.core.models import (
    ControlDials,
    EarningsEvent,
    LLMUsageRecord,
    MacroPoint,
    NewsArticle,
    SecFilingEvent,
    UniverseSymbol,
    ensure_utc,
)
from agy_trader.data.news_filters import is_forward_only_source

_VALID_SENTIMENT_LABELS = frozenset({"positive", "negative", "neutral"})


def _dt_to_iso(dt: datetime) -> str:
    return ensure_utc(dt).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _iso_to_dt(raw: str) -> datetime:
    return ensure_utc(datetime.fromisoformat(raw))


def _coerce_ts_iso(ts: datetime | str | None) -> str:
    if ts is None:
        return _dt_to_iso(datetime.now(UTC))
    if isinstance(ts, datetime):
        return _dt_to_iso(ts)
    return _dt_to_iso(_iso_to_dt(ts))


class StateDB:
    """SQLite WAL-backed state and metadata store."""

    def __init__(self, db_path: Path, *, read_only: bool = False) -> None:
        self.db_path = Path(db_path)
        self.read_only = read_only
        if not self.read_only:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self._init_schema()

    def _connect(
        self,
        *,
        isolation_level: Literal["DEFERRED", "EXCLUSIVE", "IMMEDIATE"] | None = "DEFERRED",
    ) -> sqlite3.Connection:
        if self.read_only:
            uri = f"{self.db_path.resolve().as_uri()}?mode=ro"
            conn = sqlite3.connect(
                uri,
                uri=True,
                timeout=30.0,
                isolation_level=isolation_level,
            )
            try:
                conn.row_factory = sqlite3.Row
                conn.execute("PRAGMA query_only = ON;")
                conn.execute("PRAGMA busy_timeout = 30000;")
            except Exception:
                conn.close()
                raise
            return conn
        conn = sqlite3.connect(
            str(self.db_path),
            timeout=30.0,
            isolation_level=isolation_level,
        )
        try:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON;")
            conn.execute("PRAGMA synchronous = NORMAL;")
            conn.execute("PRAGMA busy_timeout = 30000;")
        except Exception:
            conn.close()
            raise
        return conn

    @contextmanager
    def _write_tx(self) -> Iterator[sqlite3.Connection]:
        """Acquire a SQLite IMMEDIATE write transaction with clean rollback."""
        if self.read_only:
            raise sqlite3.OperationalError("attempt to write a readonly database")
        with closing(self._connect(isolation_level=None)) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                yield conn
                if conn.in_transaction:
                    conn.execute("COMMIT")
            except Exception:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise

    @staticmethod
    def _ensure_table_columns(
        conn: sqlite3.Connection,
        table_name: str,
        columns: Sequence[tuple[str, str]],
    ) -> None:
        existing_cols = {
            str(r["name"])
            for r in conn.execute(f"PRAGMA table_info({table_name})").fetchall()
        }
        for col_name, col_ddl in columns:
            if col_name not in existing_cols:
                conn.execute(f"ALTER TABLE {table_name} ADD COLUMN {col_name} {col_ddl}")

    def _init_schema(self) -> None:
        with closing(self._connect()) as conn, conn:
            conn.execute("PRAGMA journal_mode = WAL;")
            conn.executescript(
                """
                    CREATE TABLE IF NOT EXISTS news_articles (
                        article_id TEXT PRIMARY KEY,
                        published_at TEXT NOT NULL,
                        headline TEXT NOT NULL,
                        summary TEXT NOT NULL DEFAULT '',
                        source TEXT NOT NULL DEFAULT 'benzinga',
                        headline_hash TEXT NOT NULL UNIQUE,
                        sentiment_score REAL,
                        sentiment_label TEXT,
                        confidence REAL,
                        scorer_model TEXT,
                        scored_at TEXT,
                        created_at TEXT NOT NULL
                    );

                    CREATE INDEX IF NOT EXISTS idx_news_articles_published_at
                        ON news_articles (published_at);

                    CREATE TABLE IF NOT EXISTS news_article_symbols (
                        article_id TEXT NOT NULL,
                        symbol TEXT NOT NULL,
                        published_at TEXT NOT NULL,
                        PRIMARY KEY (article_id, symbol),
                        FOREIGN KEY (article_id)
                            REFERENCES news_articles (article_id)
                            ON DELETE CASCADE
                    );

                    CREATE INDEX IF NOT EXISTS idx_news_article_symbols_symbol_pub
                        ON news_article_symbols (symbol, published_at);

                    CREATE TABLE IF NOT EXISTS earnings_calendar (
                        symbol TEXT NOT NULL,
                        earnings_date TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        PRIMARY KEY (symbol, earnings_date)
                    );

                    CREATE TABLE IF NOT EXISTS sec_filings (
                        accession_number TEXT NOT NULL,
                        symbol TEXT NOT NULL,
                        cik TEXT NOT NULL,
                        form_type TEXT NOT NULL,
                        accepted_at TEXT NOT NULL,
                        items_json TEXT NOT NULL,
                        net_insider_buy_usd REAL NOT NULL,
                        insider_buyer_count INTEGER NOT NULL,
                        insider_seller_count INTEGER NOT NULL,
                        updated_at TEXT NOT NULL,
                        PRIMARY KEY (accession_number, symbol)
                    );

                    CREATE INDEX IF NOT EXISTS idx_sec_filings_symbol_acc
                        ON sec_filings (symbol, accepted_at);

                    CREATE TABLE IF NOT EXISTS macro_snapshots (
                        series_id TEXT NOT NULL,
                        as_of_date TEXT NOT NULL,
                        value REAL NOT NULL,
                        updated_at TEXT NOT NULL,
                        PRIMARY KEY (series_id, as_of_date)
                    );

                    CREATE TABLE IF NOT EXISTS control_dials (
                        id INTEGER PRIMARY KEY CHECK (id = 1),
                        pause_new_entries INTEGER NOT NULL,
                        exposure_multiplier REAL NOT NULL,
                        allow_shorting INTEGER NOT NULL,
                        blacklisted_symbols_json TEXT NOT NULL,
                        updated_by TEXT NOT NULL,
                        reason TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS control_audit_log (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        changed_at TEXT NOT NULL,
                        actor TEXT NOT NULL,
                        reason TEXT NOT NULL,
                        dials_json TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS backtest_runs (
                        run_id TEXT PRIMARY KEY,
                        label TEXT NOT NULL,
                        start_date TEXT NOT NULL,
                        end_date TEXT NOT NULL,
                        config_json TEXT NOT NULL,
                        metrics_json TEXT NOT NULL,
                        created_at TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS daemon_heartbeats (
                        daemon_name TEXT PRIMARY KEY,
                        last_heartbeat_at TEXT NOT NULL,
                        status TEXT NOT NULL,
                        details_json TEXT NOT NULL DEFAULT '{}'
                    );

                    CREATE TABLE IF NOT EXISTS llm_usage_log (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        timestamp TEXT NOT NULL,
                        tier INTEGER NOT NULL,
                        model TEXT NOT NULL,
                        task TEXT NOT NULL,
                        prompt_tokens INTEGER NOT NULL,
                        completion_tokens INTEGER NOT NULL,
                        estimated_usd REAL NOT NULL
                    );

                    CREATE INDEX IF NOT EXISTS idx_llm_usage_timestamp
                        ON llm_usage_log (timestamp);

                    CREATE TABLE IF NOT EXISTS service_restart_log (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        service TEXT NOT NULL,
                        restarted_at TEXT NOT NULL,
                        actor TEXT NOT NULL,
                        reason TEXT NOT NULL
                    );

                    CREATE INDEX IF NOT EXISTS idx_service_restart_log_service_ts
                        ON service_restart_log (service, restarted_at);

                    CREATE TABLE IF NOT EXISTS live_orders (
                        client_order_id TEXT PRIMARY KEY,
                        broker_order_id TEXT,
                        run_id TEXT NOT NULL,
                        symbol TEXT NOT NULL,
                        side TEXT NOT NULL,
                        order_type TEXT NOT NULL,
                        qty REAL NOT NULL,
                        limit_price REAL,
                        stop_price REAL,
                        status TEXT NOT NULL,
                        filled_qty REAL NOT NULL DEFAULT 0.0,
                        filled_avg_price REAL,
                        reference_price REAL NOT NULL,
                        realized_slippage_bps REAL,
                        is_risk_reducing INTEGER NOT NULL,
                        error_message TEXT,
                        submitted_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    );

                    CREATE INDEX IF NOT EXISTS idx_live_orders_symbol_sub
                        ON live_orders (symbol, submitted_at);

                    CREATE INDEX IF NOT EXISTS idx_live_orders_status
                        ON live_orders (status);

                    CREATE TABLE IF NOT EXISTS live_positions (
                        symbol TEXT PRIMARY KEY,
                        qty REAL NOT NULL,
                        avg_entry_price REAL NOT NULL,
                        market_price REAL NOT NULL,
                        unrealized_pnl REAL NOT NULL,
                        stop_order_id TEXT,
                        stop_price REAL,
                        updated_at TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS portfolio_snapshots (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        timestamp TEXT NOT NULL,
                        equity REAL NOT NULL,
                        cash REAL NOT NULL,
                        buying_power REAL NOT NULL,
                        gross_exposure REAL NOT NULL,
                        net_exposure REAL NOT NULL,
                        daily_pnl_pct REAL NOT NULL,
                        drawdown_pct REAL NOT NULL,
                        high_water_mark REAL NOT NULL,
                        spy_close REAL,
                        ew50_index REAL,
                        spmo_close REAL,
                        qmom_close REAL
                    );

                    CREATE INDEX IF NOT EXISTS idx_portfolio_snapshots_ts
                        ON portfolio_snapshots (timestamp);

                    CREATE TABLE IF NOT EXISTS daemon_events (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        timestamp TEXT NOT NULL,
                        daemon_name TEXT NOT NULL,
                        event_type TEXT NOT NULL,
                        details_json TEXT NOT NULL DEFAULT '{}'
                    );

                    CREATE INDEX IF NOT EXISTS idx_daemon_events_name_type_ts
                        ON daemon_events (daemon_name, event_type, timestamp);

                    CREATE INDEX IF NOT EXISTS idx_daemon_events_type_ts
                        ON daemon_events (event_type, timestamp, id);

                    CREATE TABLE IF NOT EXISTS etf_holdings (
                        etf_symbol TEXT NOT NULL,
                        holding_symbol TEXT NOT NULL,
                        weight REAL NOT NULL,
                        updated_at TEXT NOT NULL,
                        PRIMARY KEY (etf_symbol, holding_symbol)
                    );

                    CREATE TABLE IF NOT EXISTS etf_holdings_meta (
                        etf_symbol TEXT PRIMARY KEY,
                        is_non_equity_etf INTEGER NOT NULL DEFAULT 0,
                        holdings_count INTEGER NOT NULL,
                        min_top_weight REAL NOT NULL DEFAULT 0.0,
                        updated_at TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS rebalance_runs (
                        run_id TEXT PRIMARY KEY,
                        daemon_name TEXT NOT NULL,
                        session_date TEXT NOT NULL,
                        checkpoint TEXT NOT NULL,
                        year INTEGER NOT NULL,
                        month INTEGER NOT NULL,
                        status TEXT NOT NULL,
                        paused INTEGER NOT NULL DEFAULT 0,
                        proposed_count INTEGER NOT NULL DEFAULT 0,
                        approved_count INTEGER NOT NULL DEFAULT 0,
                        filled_count INTEGER NOT NULL DEFAULT 0,
                        failed_orders_count INTEGER NOT NULL DEFAULT 0,
                        gated_count INTEGER NOT NULL DEFAULT 0,
                        transient_risk_reject_count INTEGER NOT NULL DEFAULT 0,
                        errors_json TEXT NOT NULL DEFAULT '[]',
                        started_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    );

                    CREATE INDEX IF NOT EXISTS idx_rebalance_runs_ym_status
                        ON rebalance_runs (daemon_name, year, month, status);

                    CREATE INDEX IF NOT EXISTS idx_rebalance_runs_session_ckpt
                        ON rebalance_runs (session_date, checkpoint, status);

                    CREATE TABLE IF NOT EXISTS execution_intents (
                        intent_id TEXT PRIMARY KEY,
                        run_id TEXT NOT NULL,
                        session_date TEXT NOT NULL,
                        checkpoint TEXT NOT NULL,
                        symbol TEXT NOT NULL,
                        pass_num INTEGER NOT NULL,
                        side TEXT NOT NULL,
                        is_risk_reducing INTEGER NOT NULL,
                        requested_qty REAL NOT NULL,
                        pre_trade_broker_qty REAL,
                        limit_client_order_id TEXT NOT NULL,
                        fallback_client_order_id TEXT NOT NULL,
                        limit_filled_qty REAL NOT NULL DEFAULT 0.0,
                        fallback_filled_qty REAL NOT NULL DEFAULT 0.0,
                        state TEXT NOT NULL,
                        error_message TEXT,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    );

                    CREATE INDEX IF NOT EXISTS idx_execution_intents_session
                        ON execution_intents (session_date, checkpoint, symbol);

                    CREATE UNIQUE INDEX IF NOT EXISTS idx_execution_intents_limit_cid
                        ON execution_intents (limit_client_order_id);

                    CREATE TABLE IF NOT EXISTS known_asset_metadata (
                        symbol TEXT PRIMARY KEY,
                        asset_type TEXT NOT NULL,
                        sector TEXT NOT NULL,
                        verified_source TEXT NOT NULL DEFAULT 'universe',
                        updated_at TEXT NOT NULL
                    );
                    """
            )
            self._ensure_table_columns(
                conn,
                "portfolio_snapshots",
                [("spmo_close", "REAL"), ("qmom_close", "REAL")],
            )
            self._ensure_table_columns(
                conn,
                "live_orders",
                [("error_message", "TEXT")],
            )
            self._ensure_table_columns(
                conn,
                "live_positions",
                [
                    ("broker_stop_order_id", "TEXT"),
                    ("broker_stop_qty", "REAL NOT NULL DEFAULT 0.0"),
                    ("software_stop_qty", "REAL NOT NULL DEFAULT 0.0"),
                    ("stop_basis_qty", "REAL"),
                    ("stop_basis_avg_entry", "REAL"),
                    ("asset_type", "TEXT"),
                ],
            )
            self._ensure_table_columns(
                conn,
                "control_dials",
                [
                    ("daily_loss_halt_session", "TEXT"),
                    ("drawdown_halt_until_session", "TEXT"),
                    ("hwm_override_equity", "REAL"),
                    ("hwm_override_at", "TEXT"),
                ],
            )

    def _load_symbols_map(
        self, conn: sqlite3.Connection, article_ids: list[str]
    ) -> dict[str, list[str]]:
        if not article_ids:
            return {}
        symbols_map: dict[str, list[str]] = defaultdict(list)
        chunk_size = 500
        for idx in range(0, len(article_ids), chunk_size):
            chunk = article_ids[idx : idx + chunk_size]
            placeholders = ",".join("?" for _ in chunk)
            rows = conn.execute(
                f"""
                SELECT article_id, symbol
                FROM news_article_symbols
                WHERE article_id IN ({placeholders})
                ORDER BY symbol ASC
                """,
                chunk,
            ).fetchall()
            for row in rows:
                symbols_map[str(row["article_id"])].append(str(row["symbol"]))
        return symbols_map

    def _rows_to_news_articles(
        self, conn: sqlite3.Connection, rows: list[sqlite3.Row]
    ) -> list[NewsArticle]:
        article_ids = [str(row["article_id"]) for row in rows]
        symbols_map = self._load_symbols_map(conn, article_ids)
        articles: list[NewsArticle] = []
        for row in rows:
            aid = str(row["article_id"])
            raw_hash = str(row["headline_hash"])
            clean_hash = raw_hash.removeprefix("fwd:")
            articles.append(
                NewsArticle(
                    article_id=aid,
                    published_at=_iso_to_dt(str(row["published_at"])),
                    headline=str(row["headline"]),
                    summary=str(row["summary"]),
                    source=str(row["source"]),
                    symbols=symbols_map.get(aid, []),
                    headline_hash=clean_hash,
                    sentiment_score=(
                        float(row["sentiment_score"])
                        if row["sentiment_score"] is not None
                        else None
                    ),
                    sentiment_label=(
                        str(row["sentiment_label"])
                        if row["sentiment_label"] is not None
                        else None
                    ),
                    confidence=(
                        float(row["confidence"]) if row["confidence"] is not None else None
                    ),
                    scorer_model=(
                        str(row["scorer_model"]) if row["scorer_model"] is not None else None
                    ),
                )
            )
        return articles

    def upsert_news_articles(self, articles: list[NewsArticle]) -> int:
        if not articles:
            return 0
        now_iso = _dt_to_iso(datetime.now(UTC))
        inserted = 0

        with closing(self._connect()) as conn, conn:
            for article in articles:
                pub_iso = _dt_to_iso(article.published_at)
                scored_iso = now_iso if article.sentiment_score is not None else None
                db_hash = (
                    f"fwd:{article.headline_hash}"
                    if is_forward_only_source(article.source)
                    else article.headline_hash
                )
                cur = conn.execute(
                    """
                        INSERT OR IGNORE INTO news_articles (
                            article_id, published_at, headline, summary, source,
                            headline_hash, sentiment_score, sentiment_label,
                            confidence, scorer_model, scored_at, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                    (
                        article.article_id,
                        pub_iso,
                        article.headline,
                        article.summary,
                        article.source,
                        db_hash,
                        article.sentiment_score,
                        article.sentiment_label,
                        article.confidence,
                        article.scorer_model,
                        scored_iso,
                        now_iso,
                    ),
                )
                if cur.rowcount > 0:
                    inserted += 1
                    canonical_id = article.article_id
                    canonical_pub_iso = pub_iso
                else:
                    row = conn.execute(
                        """
                        SELECT article_id, published_at
                        FROM news_articles
                        WHERE article_id = ? OR headline_hash = ?
                        LIMIT 1
                        """,
                        (article.article_id, db_hash),
                    ).fetchone()
                    if row is None:
                        continue
                    canonical_id = str(row["article_id"])
                    canonical_pub_iso = str(row["published_at"])

                unique_symbols = sorted(
                    {s.strip().upper() for s in article.symbols if s.strip()}
                )
                if unique_symbols:
                    conn.executemany(
                        """
                            INSERT OR IGNORE INTO news_article_symbols (
                                article_id, symbol, published_at
                            ) VALUES (?, ?, ?)
                            """,
                        [(canonical_id, sym, canonical_pub_iso) for sym in unique_symbols],
                    )
        return inserted

    def get_unscored_news(
        self, scorer_model: str | None = None, limit: int = 500
    ) -> list[NewsArticle]:
        clean_model = scorer_model.strip() if scorer_model is not None else None
        with closing(self._connect()) as conn:
            if clean_model and clean_model != "lexicon-v1":
                rows = conn.execute(
                    """
                    SELECT *
                    FROM news_articles
                    WHERE sentiment_score IS NULL
                       OR scorer_model IS NULL
                       OR scorer_model != ?
                    ORDER BY published_at ASC
                    LIMIT ?
                    """,
                    (clean_model, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT *
                    FROM news_articles
                    WHERE sentiment_score IS NULL
                       OR scorer_model IS NULL
                    ORDER BY published_at ASC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
            return self._rows_to_news_articles(conn, rows)

    def update_news_scores(
        self, updates: list[tuple[str, float, str, float, str]]
    ) -> int:
        if not updates:
            return 0
        for article_id, score, label, confidence, scorer_model in updates:
            if not math.isfinite(score) or not (-1.0 <= score <= 1.0):
                raise ValueError(f"Invalid sentiment score for {article_id!r}: {score!r}")
            if not math.isfinite(confidence) or not (0.0 <= confidence <= 1.0):
                raise ValueError(f"Invalid confidence for {article_id!r}: {confidence!r}")
            if label not in _VALID_SENTIMENT_LABELS:
                raise ValueError(f"Invalid sentiment label for {article_id!r}: {label!r}")
            if not scorer_model or not scorer_model.strip():
                raise ValueError(f"scorer_model must be non-empty for {article_id!r}")

        now_iso = _dt_to_iso(datetime.now(UTC))
        updated = 0
        with closing(self._connect()) as conn, conn:
            for article_id, score, label, confidence, scorer_model in updates:
                cur = conn.execute(
                    """
                        UPDATE news_articles
                        SET sentiment_score = ?,
                            sentiment_label = ?,
                            confidence = ?,
                            scorer_model = ?,
                            scored_at = ?
                        WHERE article_id = ?
                          AND (
                              ? != 'lexicon-v1'
                              OR sentiment_score IS NULL
                              OR scorer_model IS NULL
                              OR scorer_model = 'lexicon-v1'
                          )
                        """,
                    (score, label, confidence, scorer_model, now_iso, article_id, scorer_model),
                )
                updated += cur.rowcount
        return updated

    def get_news_for_symbol_window(
        self, symbol: str, start_utc: datetime, end_utc: datetime
    ) -> list[NewsArticle]:
        clean_symbol = symbol.strip().upper()
        start_iso = _dt_to_iso(start_utc)
        end_iso = _dt_to_iso(end_utc)
        with closing(self._connect()) as conn:
            rows = conn.execute(
                """
                SELECT na.*
                FROM news_article_symbols AS nas
                INNER JOIN news_articles AS na
                    ON na.article_id = nas.article_id
                WHERE nas.symbol = ?
                  AND nas.published_at >= ?
                  AND nas.published_at <= ?
                ORDER BY na.published_at ASC
                """,
                (clean_symbol, start_iso, end_iso),
            ).fetchall()
            return self._rows_to_news_articles(conn, rows)

    def get_all_scored_news(
        self,
        start_utc: datetime | None = None,
        end_utc: datetime | None = None,
        scorer_model: str | None = None,
        sources: Sequence[str] | None = None,
        include_forward_only: bool = False,
    ) -> list[NewsArticle]:
        clauses = ["sentiment_score IS NOT NULL"]
        params: list[Any] = []
        if not include_forward_only:
            clauses.append(
                "(LOWER(TRIM(source)) != 'yfinance_news' AND LOWER(TRIM(source)) NOT LIKE 'rss:%')"
            )
        if start_utc is not None:
            clauses.append("published_at >= ?")
            params.append(_dt_to_iso(start_utc))
        if end_utc is not None:
            clauses.append("published_at <= ?")
            params.append(_dt_to_iso(end_utc))
        if scorer_model is not None:
            clauses.append("scorer_model = ?")
            params.append(scorer_model)
        if sources is not None:
            clean_sources = [s.strip().lower() for s in sources if s.strip()]
            if not clean_sources:
                return []
            placeholders = ",".join("?" for _ in clean_sources)
            clauses.append(f"LOWER(source) IN ({placeholders})")
            params.extend(clean_sources)
        where_sql = " AND ".join(clauses)
        with closing(self._connect()) as conn:
            rows = conn.execute(
                f"""
                SELECT *
                FROM news_articles
                WHERE {where_sql}
                ORDER BY published_at ASC
                """,
                params,
            ).fetchall()
            return self._rows_to_news_articles(conn, rows)

    def upsert_earnings(self, events: list[EarningsEvent]) -> int:
        if not events:
            return 0
        now_iso = _dt_to_iso(datetime.now(UTC))
        deduped = {(ev.symbol, ev.earnings_date.isoformat()) for ev in events}
        with closing(self._connect()) as conn, conn:
            conn.executemany(
                """
                    INSERT INTO earnings_calendar (symbol, earnings_date, updated_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(symbol, earnings_date) DO UPDATE SET
                        updated_at = excluded.updated_at
                    """,
                [(sym, edate, now_iso) for sym, edate in deduped],
            )
        return len(deduped)

    def get_earnings_dates(self, symbol: str) -> list[date]:
        clean_symbol = symbol.strip().upper()
        with closing(self._connect()) as conn:
            rows = conn.execute(
                """
                SELECT earnings_date
                FROM earnings_calendar
                WHERE symbol = ?
                ORDER BY earnings_date ASC
                """,
                (clean_symbol,),
            ).fetchall()
        return [date.fromisoformat(str(row["earnings_date"])) for row in rows]

    def get_all_earnings_map(self) -> dict[str, list[date]]:
        result: dict[str, list[date]] = defaultdict(list)
        with closing(self._connect()) as conn:
            rows = conn.execute(
                """
                SELECT symbol, earnings_date
                FROM earnings_calendar
                ORDER BY symbol ASC, earnings_date ASC
                """
            ).fetchall()
        for row in rows:
            result[str(row["symbol"])].append(date.fromisoformat(str(row["earnings_date"])))
        return dict(result)

    def upsert_sec_filings(self, events: list[SecFilingEvent]) -> int:
        if not events:
            return 0
        now_iso = _dt_to_iso(datetime.now(UTC))
        deduped: dict[tuple[str, str], SecFilingEvent] = {
            (ev.accession_number, ev.symbol): ev for ev in events
        }
        with closing(self._connect()) as conn, conn:
            conn.executemany(
                """
                INSERT INTO sec_filings (
                    accession_number, symbol, cik, form_type, accepted_at,
                    items_json, net_insider_buy_usd, insider_buyer_count,
                    insider_seller_count, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(accession_number, symbol) DO UPDATE SET
                    cik = excluded.cik,
                    form_type = excluded.form_type,
                    accepted_at = excluded.accepted_at,
                    items_json = excluded.items_json,
                    net_insider_buy_usd = excluded.net_insider_buy_usd,
                    insider_buyer_count = excluded.insider_buyer_count,
                    insider_seller_count = excluded.insider_seller_count,
                    updated_at = excluded.updated_at
                """,
                [
                    (
                        ev.accession_number,
                        ev.symbol,
                        ev.cik,
                        ev.form_type,
                        _dt_to_iso(ev.accepted_at),
                        json.dumps(ev.items),
                        float(ev.net_insider_buy_usd),
                        int(ev.insider_buyer_count),
                        int(ev.insider_seller_count),
                        now_iso,
                    )
                    for ev in deduped.values()
                ],
            )
        return len(deduped)

    def get_sec_filings_map(self) -> dict[str, list[SecFilingEvent]]:
        result: dict[str, list[SecFilingEvent]] = defaultdict(list)
        with closing(self._connect()) as conn:
            rows = conn.execute(
                """
                SELECT accession_number, symbol, cik, form_type, accepted_at,
                       items_json, net_insider_buy_usd, insider_buyer_count,
                       insider_seller_count
                FROM sec_filings
                ORDER BY symbol ASC, accepted_at ASC
                """
            ).fetchall()
        for row in rows:
            raw_form = str(row["form_type"])
            form_type: Literal["4", "8-K"] = "4" if raw_form == "4" else "8-K"
            ev = SecFilingEvent(
                accession_number=str(row["accession_number"]),
                symbol=str(row["symbol"]),
                cik=str(row["cik"]),
                form_type=form_type,
                accepted_at=_iso_to_dt(str(row["accepted_at"])),
                items=json.loads(str(row["items_json"])),
                net_insider_buy_usd=float(row["net_insider_buy_usd"]),
                insider_buyer_count=int(row["insider_buyer_count"]),
                insider_seller_count=int(row["insider_seller_count"]),
            )
            result[ev.symbol].append(ev)
        return dict(result)

    def upsert_macro(self, points: list[MacroPoint]) -> int:
        if not points:
            return 0
        now_iso = _dt_to_iso(datetime.now(UTC))
        deduped: dict[tuple[str, str], float] = {
            (pt.series_id, pt.as_of_date.isoformat()): pt.value for pt in points
        }
        with closing(self._connect()) as conn, conn:
            conn.executemany(
                """
                    INSERT INTO macro_snapshots (series_id, as_of_date, value, updated_at)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(series_id, as_of_date) DO UPDATE SET
                        value = excluded.value,
                        updated_at = excluded.updated_at
                    """,
                [(sid, dt_str, val, now_iso) for (sid, dt_str), val in deduped.items()],
            )
        return len(deduped)

    def get_macro_series(
        self, series_id: str, up_to_date: date | None = None
    ) -> list[MacroPoint]:
        clean_series = series_id.strip()
        with closing(self._connect()) as conn:
            if up_to_date is not None:
                rows = conn.execute(
                    """
                    SELECT as_of_date, series_id, value
                    FROM macro_snapshots
                    WHERE series_id = ?
                      AND as_of_date <= ?
                    ORDER BY as_of_date ASC
                    """,
                    (clean_series, up_to_date.isoformat()),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT as_of_date, series_id, value
                    FROM macro_snapshots
                    WHERE series_id = ?
                    ORDER BY as_of_date ASC
                    """,
                    (clean_series,),
                ).fetchall()
        return [
            MacroPoint(
                as_of_date=date.fromisoformat(str(row["as_of_date"])),
                series_id=str(row["series_id"]),
                value=float(row["value"]),
            )
            for row in rows
        ]

    @staticmethod
    def _row_to_control_dials(row: sqlite3.Row) -> ControlDials:
        keys = set(row.keys())
        blacklist_raw = json.loads(str(row["blacklisted_symbols_json"]))
        hwm_ov_eq = (
            float(row["hwm_override_equity"])
            if "hwm_override_equity" in keys and row["hwm_override_equity"] is not None
            else None
        )
        hwm_ov_at = (
            _iso_to_dt(str(row["hwm_override_at"]))
            if "hwm_override_at" in keys and row["hwm_override_at"] is not None
            else None
        )
        return ControlDials(
            pause_new_entries=bool(row["pause_new_entries"]),
            exposure_multiplier=float(row["exposure_multiplier"]),
            allow_shorting=bool(row["allow_shorting"]),
            blacklisted_symbols=blacklist_raw,
            daily_loss_halt_session=(
                str(row["daily_loss_halt_session"])
                if "daily_loss_halt_session" in keys
                and row["daily_loss_halt_session"] is not None
                else None
            ),
            drawdown_halt_until_session=(
                str(row["drawdown_halt_until_session"])
                if "drawdown_halt_until_session" in keys
                and row["drawdown_halt_until_session"] is not None
                else None
            ),
            hwm_override_equity=hwm_ov_eq,
            hwm_override_at=hwm_ov_at,
            updated_by=str(row["updated_by"]),
            reason=str(row["reason"]),
            updated_at=_iso_to_dt(str(row["updated_at"])),
        )

    @staticmethod
    def _write_control_dials_row(
        conn: sqlite3.Connection,
        new_dials: ControlDials,
        actor: str,
        reason: str,
    ) -> ControlDials:
        ts_utc = ensure_utc(new_dials.updated_at)
        validated = ControlDials.model_validate(
            {
                **new_dials.model_dump(),
                "updated_by": actor,
                "reason": reason,
                "updated_at": ts_utc,
            }
        )
        blacklist_json = json.dumps(
            {sym: _dt_to_iso(exp) for sym, exp in validated.blacklisted_symbols.items()},
            sort_keys=True,
        )
        ts_iso = _dt_to_iso(validated.updated_at)
        hwm_at_iso = (
            _dt_to_iso(validated.hwm_override_at)
            if validated.hwm_override_at is not None
            else None
        )
        dials_audit_json = validated.model_dump_json()

        conn.execute(
            """
                INSERT INTO control_dials (
                    id, pause_new_entries, exposure_multiplier, allow_shorting,
                    blacklisted_symbols_json, daily_loss_halt_session,
                    drawdown_halt_until_session, hwm_override_equity, hwm_override_at,
                    updated_by, reason, updated_at
                ) VALUES (1, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    pause_new_entries = excluded.pause_new_entries,
                    exposure_multiplier = excluded.exposure_multiplier,
                    allow_shorting = excluded.allow_shorting,
                    blacklisted_symbols_json = excluded.blacklisted_symbols_json,
                    daily_loss_halt_session = excluded.daily_loss_halt_session,
                    drawdown_halt_until_session = excluded.drawdown_halt_until_session,
                    hwm_override_equity = excluded.hwm_override_equity,
                    hwm_override_at = excluded.hwm_override_at,
                    updated_by = excluded.updated_by,
                    reason = excluded.reason,
                    updated_at = excluded.updated_at
                """,
            (
                int(validated.pause_new_entries),
                validated.exposure_multiplier,
                int(validated.allow_shorting),
                blacklist_json,
                validated.daily_loss_halt_session,
                validated.drawdown_halt_until_session,
                validated.hwm_override_equity,
                hwm_at_iso,
                validated.updated_by,
                validated.reason,
                ts_iso,
            ),
        )
        conn.execute(
            """
                INSERT INTO control_audit_log (changed_at, actor, reason, dials_json)
                VALUES (?, ?, ?, ?)
                """,
            (ts_iso, actor, reason, dials_audit_json),
        )
        return validated

    def get_control_dials(self) -> ControlDials:
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT * FROM control_dials WHERE id = 1"
            ).fetchone()
        if row is None:
            return ControlDials()
        return self._row_to_control_dials(row)

    def update_control_dials(
        self, new_dials: ControlDials, actor: str, reason: str
    ) -> ControlDials:
        with self._write_tx() as conn:
            return self._write_control_dials_row(conn, new_dials, actor, reason)

    def mutate_control_dials(
        self,
        mutator_fn: Callable[[ControlDials], ControlDials],
        actor: str,
        reason: str,
    ) -> ControlDials:
        """Atomically read, transform, persist, and audit control_dials under BEGIN IMMEDIATE."""
        with self._write_tx() as conn:
            row = conn.execute(
                "SELECT * FROM control_dials WHERE id = 1"
            ).fetchone()
            current = self._row_to_control_dials(row) if row is not None else ControlDials()
            updated = mutator_fn(current)
            return self._write_control_dials_row(conn, updated, actor, reason)

    def get_control_audit_log(self, limit: int = 50) -> list[dict[str, Any]]:
        with closing(self._connect()) as conn:
            rows = conn.execute(
                """
                SELECT id, changed_at, actor, reason, dials_json
                FROM control_audit_log
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [
            {
                "id": int(row["id"]),
                "changed_at": str(row["changed_at"]),
                "actor": str(row["actor"]),
                "reason": str(row["reason"]),
                "dials": json.loads(str(row["dials_json"])),
            }
            for row in rows
        ]

    def try_record_service_restart(
        self,
        service: str,
        max_per_hour: int,
        now_utc: datetime,
        actor: str,
        reason: str,
    ) -> bool:
        svc = service.strip().lower()
        clean_reason = reason.strip()
        now = ensure_utc(now_utc)
        now_iso = _dt_to_iso(now)
        cutoff_iso = _dt_to_iso(now - timedelta(hours=1))
        audit_reason = f"[RESTART:{svc}] {clean_reason}"

        with closing(self._connect(isolation_level=None)) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                count_row = conn.execute(
                    """
                    SELECT COUNT(*) AS cnt
                    FROM service_restart_log
                    WHERE service = ?
                      AND restarted_at >= ?
                    """,
                    (svc, cutoff_iso),
                ).fetchone()
                count = int(count_row["cnt"]) if count_row is not None else 0
                if count >= max_per_hour:
                    conn.execute("ROLLBACK")
                    return False

                dials_row = conn.execute(
                    "SELECT * FROM control_dials WHERE id = 1"
                ).fetchone()
                if dials_row is None:
                    current_dials = ControlDials()
                else:
                    current_dials = self._row_to_control_dials(dials_row)
                audit_dials = current_dials.model_copy(
                    update={
                        "updated_by": actor,
                        "reason": audit_reason,
                        "updated_at": now,
                    }
                )

                conn.execute(
                    """
                    INSERT INTO service_restart_log (service, restarted_at, actor, reason)
                    VALUES (?, ?, ?, ?)
                    """,
                    (svc, now_iso, actor, clean_reason),
                )
                conn.execute(
                    """
                    INSERT INTO control_audit_log (changed_at, actor, reason, dials_json)
                    VALUES (?, ?, ?, ?)
                    """,
                    (now_iso, actor, audit_reason, audit_dials.model_dump_json()),
                )
                conn.execute("COMMIT")
                return True
            except Exception:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise

    def get_service_restart_log(
        self, service: str | None = None, limit: int = 50
    ) -> list[dict[str, Any]]:
        with closing(self._connect()) as conn:
            if service is not None:
                svc = service.strip().lower()
                rows = conn.execute(
                    """
                    SELECT id, service, restarted_at, actor, reason
                    FROM service_restart_log
                    WHERE service = ?
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (svc, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT id, service, restarted_at, actor, reason
                    FROM service_restart_log
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
        return [
            {
                "id": int(row["id"]),
                "service": str(row["service"]),
                "restarted_at": str(row["restarted_at"]),
                "actor": str(row["actor"]),
                "reason": str(row["reason"]),
            }
            for row in rows
        ]

    def log_llm_usage(self, record: LLMUsageRecord) -> None:
        with closing(self._connect()) as conn, conn:
            conn.execute(
                """
                    INSERT INTO llm_usage_log (
                        timestamp, tier, model, task,
                        prompt_tokens, completion_tokens, estimated_usd
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                (
                    _dt_to_iso(record.timestamp),
                    record.tier,
                    record.model,
                    record.task,
                    record.prompt_tokens,
                    record.completion_tokens,
                    record.estimated_usd,
                ),
            )

    def get_llm_spend(self, since_utc: datetime) -> float:
        since_iso = _dt_to_iso(since_utc)
        with closing(self._connect()) as conn:
            row = conn.execute(
                """
                SELECT COALESCE(SUM(estimated_usd), 0.0) AS total_usd
                FROM llm_usage_log
                WHERE timestamp >= ?
                """,
                (since_iso,),
            ).fetchone()
        return float(row["total_usd"]) if row is not None else 0.0

    def check_llm_budget(
        self, quota: LLMQuotaConfig, now_utc: datetime
    ) -> tuple[bool, dict[str, float]]:
        now = ensure_utc(now_utc)
        day_start = datetime(now.year, now.month, now.day, tzinfo=UTC)
        month_start = datetime(now.year, now.month, 1, tzinfo=UTC)
        daily_spend = self.get_llm_spend(day_start)
        monthly_spend = self.get_llm_spend(month_start)
        allowed = (
            daily_spend < quota.daily_usd_cap
            and monthly_spend < quota.monthly_usd_cap
        )
        return allowed, {
            "daily_spend": daily_spend,
            "daily_cap": quota.daily_usd_cap,
            "monthly_spend": monthly_spend,
            "monthly_cap": quota.monthly_usd_cap,
        }

    def save_backtest_run(
        self,
        run_id: str,
        label: str,
        start_date: str,
        end_date: str,
        config_json: str,
        metrics_json: str,
    ) -> None:
        now_iso = _dt_to_iso(datetime.now(UTC))
        with closing(self._connect()) as conn, conn:
            conn.execute(
                """
                    INSERT INTO backtest_runs (
                        run_id, label, start_date, end_date,
                        config_json, metrics_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(run_id) DO UPDATE SET
                        label = excluded.label,
                        start_date = excluded.start_date,
                        end_date = excluded.end_date,
                        config_json = excluded.config_json,
                        metrics_json = excluded.metrics_json,
                        created_at = excluded.created_at
                    """,
                (run_id, label, start_date, end_date, config_json, metrics_json, now_iso),
            )

    def get_recent_backtest_runs(self, limit: int = 20) -> list[dict[str, Any]]:
        with closing(self._connect()) as conn:
            rows = conn.execute(
                """
                SELECT run_id, label, start_date, end_date, config_json, metrics_json, created_at
                FROM backtest_runs
                ORDER BY created_at DESC, run_id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [
            {
                "run_id": str(row["run_id"]),
                "label": str(row["label"]),
                "start_date": str(row["start_date"]),
                "end_date": str(row["end_date"]),
                "config": json.loads(str(row["config_json"])),
                "metrics": json.loads(str(row["metrics_json"])),
                "created_at": str(row["created_at"]),
            }
            for row in rows
        ]

    def get_summary_counts(self) -> dict[str, int]:
        with closing(self._connect()) as conn:
            news_articles = conn.execute("SELECT COUNT(*) FROM news_articles").fetchone()[0]
            scored_news = conn.execute(
                "SELECT COUNT(*) FROM news_articles WHERE sentiment_score IS NOT NULL"
            ).fetchone()[0]
            earnings_events = conn.execute("SELECT COUNT(*) FROM earnings_calendar").fetchone()[0]
            sec_filings = conn.execute("SELECT COUNT(*) FROM sec_filings").fetchone()[0]
            macro_points = conn.execute("SELECT COUNT(*) FROM macro_snapshots").fetchone()[0]
            backtest_runs = conn.execute("SELECT COUNT(*) FROM backtest_runs").fetchone()[0]
        return {
            "news_articles": int(news_articles),
            "scored_news": int(scored_news),
            "earnings_events": int(earnings_events),
            "sec_filings": int(sec_filings),
            "macro_points": int(macro_points),
            "backtest_runs": int(backtest_runs),
        }

    # ------------------------------------------------------------------
    # Phase 2 Live-Execution & Daemon Operations
    # ------------------------------------------------------------------

    def check_wal_integrity(self) -> tuple[bool, str]:
        """Run PRAGMA quick_check to verify SQLite WAL database integrity."""
        try:
            with closing(self._connect()) as conn:
                rows = conn.execute("PRAGMA quick_check;").fetchall()
        except sqlite3.DatabaseError as exc:
            return False, str(exc)
        messages = [str(row[0]) for row in rows if row]
        if messages == ["ok"]:
            return True, "ok"
        detail = "; ".join(messages) if messages else "empty quick_check result"
        return False, detail

    @staticmethod
    def _row_to_live_order(row: sqlite3.Row) -> dict[str, Any]:
        keys = set(row.keys())
        return {
            "client_order_id": str(row["client_order_id"]),
            "broker_order_id": (
                str(row["broker_order_id"]) if row["broker_order_id"] is not None else None
            ),
            "run_id": str(row["run_id"]),
            "symbol": str(row["symbol"]),
            "side": str(row["side"]),
            "order_type": str(row["order_type"]),
            "qty": float(row["qty"]),
            "limit_price": (
                float(row["limit_price"]) if row["limit_price"] is not None else None
            ),
            "stop_price": float(row["stop_price"]) if row["stop_price"] is not None else None,
            "status": str(row["status"]),
            "filled_qty": float(row["filled_qty"]),
            "filled_avg_price": (
                float(row["filled_avg_price"]) if row["filled_avg_price"] is not None else None
            ),
            "reference_price": float(row["reference_price"]),
            "realized_slippage_bps": (
                float(row["realized_slippage_bps"])
                if row["realized_slippage_bps"] is not None
                else None
            ),
            "is_risk_reducing": bool(row["is_risk_reducing"]),
            "error_message": (
                str(row["error_message"])
                if "error_message" in keys and row["error_message"] is not None
                else None
            ),
            "submitted_at": str(row["submitted_at"]),
            "updated_at": str(row["updated_at"]),
        }

    def upsert_live_order(
        self,
        *,
        client_order_id: str,
        run_id: str,
        symbol: str,
        side: str,
        order_type: str,
        qty: float,
        status: str,
        reference_price: float,
        is_risk_reducing: bool,
        broker_order_id: str | None = None,
        limit_price: float | None = None,
        stop_price: float | None = None,
        filled_qty: float = 0.0,
        filled_avg_price: float | None = None,
        realized_slippage_bps: float | None = None,
        error_message: str | None = None,
        submitted_at: datetime | str | None = None,
        updated_at: datetime | str | None = None,
    ) -> None:
        clean_cid = client_order_id.strip()
        if not clean_cid:
            raise ValueError("client_order_id must not be empty")
        clean_sym = symbol.strip().upper()
        if not clean_sym:
            raise ValueError("symbol must not be empty")
        sub_iso = _coerce_ts_iso(submitted_at)
        upd_iso = _coerce_ts_iso(updated_at)
        norm_status = status.strip().lower()
        clean_err: str | None = None
        if error_message is not None and error_message.strip():
            clean_err = error_message.strip()[:1000]
        if norm_status == "filled":
            clean_err = None

        with self._write_tx() as conn:
            conn.execute(
                """
                INSERT INTO live_orders (
                    client_order_id, broker_order_id, run_id, symbol, side,
                    order_type, qty, limit_price, stop_price, status,
                    filled_qty, filled_avg_price, reference_price,
                    realized_slippage_bps, is_risk_reducing, error_message,
                    submitted_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(client_order_id) DO UPDATE SET
                    broker_order_id = COALESCE(excluded.broker_order_id, live_orders.broker_order_id),
                    run_id = excluded.run_id,
                    order_type = excluded.order_type,
                    qty = excluded.qty,
                    status = excluded.status,
                    limit_price = COALESCE(excluded.limit_price, live_orders.limit_price),
                    stop_price = COALESCE(excluded.stop_price, live_orders.stop_price),
                    filled_qty = excluded.filled_qty,
                    filled_avg_price = COALESCE(excluded.filled_avg_price, live_orders.filled_avg_price),
                    reference_price = CASE
                        WHEN excluded.reference_price > 0.0 THEN excluded.reference_price
                        ELSE live_orders.reference_price
                    END,
                    realized_slippage_bps = COALESCE(
                        excluded.realized_slippage_bps, live_orders.realized_slippage_bps
                    ),
                    error_message = CASE
                        WHEN excluded.status IN (
                            'new', 'accepted', 'partially_filled', 'pending_new',
                            'accepted_for_bidding', 'calculated', 'filled'
                        ) AND excluded.error_message IS NULL THEN NULL
                        WHEN excluded.status = 'filled' THEN NULL
                        ELSE COALESCE(excluded.error_message, live_orders.error_message)
                    END,
                    updated_at = excluded.updated_at
                """,
                (
                    clean_cid,
                    broker_order_id,
                    run_id,
                    clean_sym,
                    side.strip().lower(),
                    order_type.strip().lower(),
                    float(qty),
                    float(limit_price) if limit_price is not None else None,
                    float(stop_price) if stop_price is not None else None,
                    norm_status,
                    float(filled_qty),
                    float(filled_avg_price) if filled_avg_price is not None else None,
                    float(reference_price),
                    (
                        float(realized_slippage_bps)
                        if realized_slippage_bps is not None
                        else None
                    ),
                    int(bool(is_risk_reducing)),
                    clean_err,
                    sub_iso,
                    upd_iso,
                ),
            )

    @staticmethod
    def _is_missing_table(exc: sqlite3.OperationalError) -> bool:
        return "no such table" in str(exc).lower()

    def get_live_order(self, client_order_id: str) -> dict[str, Any] | None:
        try:
            with closing(self._connect()) as conn:
                row = conn.execute(
                    "SELECT * FROM live_orders WHERE client_order_id = ?",
                    (client_order_id.strip(),),
                ).fetchone()
        except sqlite3.OperationalError as exc:
            if self._is_missing_table(exc):
                return None
            raise
        if row is None:
            return None
        return self._row_to_live_order(row)

    def get_recent_live_orders(self, limit: int = 100) -> list[dict[str, Any]]:
        try:
            with closing(self._connect()) as conn:
                rows = conn.execute(
                    """
                    SELECT *
                    FROM live_orders
                    ORDER BY submitted_at DESC, rowid DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
        except sqlite3.OperationalError as exc:
            if self._is_missing_table(exc):
                return []
            raise
        return [self._row_to_live_order(row) for row in rows]

    def get_open_live_orders(self) -> list[dict[str, Any]]:
        try:
            with closing(self._connect()) as conn:
                rows = conn.execute(
                    """
                    SELECT *
                    FROM live_orders
                    WHERE status IN (
                        'new', 'accepted', 'partially_filled', 'pending_new',
                        'pending_cancel', 'pending_replace', 'held', 'stopped',
                        'accepted_for_bidding', 'calculated'
                    )
                    ORDER BY submitted_at ASC, rowid ASC
                    """
                ).fetchall()
        except sqlite3.OperationalError as exc:
            if self._is_missing_table(exc):
                return []
            raise
        return [self._row_to_live_order(row) for row in rows]

    def get_failed_live_orders(
        self,
        *,
        since_utc: datetime | str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """Return recent failed/rejected/gated live orders (handles pre-migration read-only DBs)."""
        since_iso = _coerce_ts_iso(since_utc) if since_utc is not None else None
        try:
            with closing(self._connect()) as conn:
                cols = {
                    str(r["name"])
                    for r in conn.execute("PRAGMA table_info(live_orders)").fetchall()
                }
                if not cols:
                    return []
                fail_cond = (
                    "(status IN ('error', 'rejected', 'suspended', 'replaced', 'blocked_blackout', 'skipped_pass1_gate') "
                    "OR (error_message IS NOT NULL AND error_message != ''))"
                    if "error_message" in cols
                    else "status IN ('error', 'rejected', 'suspended', 'replaced', 'blocked_blackout', 'skipped_pass1_gate')"
                )
                clauses = [fail_cond]
                params: list[Any] = []
                if since_iso is not None:
                    clauses.append("updated_at >= ?")
                    params.append(since_iso)
                params.append(limit)
                rows = conn.execute(
                    f"""
                    SELECT *
                    FROM live_orders
                    WHERE {' AND '.join(clauses)}
                    ORDER BY updated_at DESC, rowid DESC
                    LIMIT ?
                    """,
                    params,
                ).fetchall()
        except sqlite3.OperationalError as exc:
            if self._is_missing_table(exc):
                return []
            raise
        return [self._row_to_live_order(row) for row in rows]

    def replace_live_positions(
        self,
        positions: Sequence[dict[str, Any]],
        *,
        skip_if_unchanged: bool = False,
    ) -> int:
        now_iso = _dt_to_iso(datetime.now(UTC))
        rows_to_insert: list[tuple[Any, ...]] = []
        normalized_snapshots: list[tuple[Any, ...]] = []
        for pos in positions:
            sym = str(pos["symbol"]).strip().upper()
            if not sym:
                raise ValueError("Position symbol must not be empty")
            upd_iso = _coerce_ts_iso(pos.get("updated_at")) if pos.get("updated_at") else now_iso
            qty_val = float(pos["qty"])
            avg_entry_val = float(pos["avg_entry_price"])
            mkt_val = float(pos["market_price"])
            upnl_val = float(pos["unrealized_pnl"])
            stop_px_raw = pos.get("stop_price")
            stop_px_val = float(stop_px_raw) if stop_px_raw is not None else None

            raw_stop_id = (
                str(pos["stop_order_id"]) if pos.get("stop_order_id") is not None else None
            )
            raw_broker_stop_id = (
                str(pos["broker_stop_order_id"])
                if pos.get("broker_stop_order_id") is not None
                else (raw_stop_id if raw_stop_id and raw_stop_id != "software" else None)
            )
            if "broker_stop_qty" in pos and pos.get("broker_stop_qty") is not None:
                broker_stop_qty_val = float(pos["broker_stop_qty"])
            elif raw_broker_stop_id is not None:
                broker_stop_qty_val = float(int(abs(qty_val)))
            else:
                broker_stop_qty_val = 0.0

            if "software_stop_qty" in pos and pos.get("software_stop_qty") is not None:
                software_stop_qty_val = float(pos["software_stop_qty"])
            elif raw_stop_id == "software" and qty_val > 0.0:
                software_stop_qty_val = round(max(0.0, qty_val - broker_stop_qty_val), 6)
            else:
                software_stop_qty_val = 0.0

            if raw_stop_id is None:
                if raw_broker_stop_id is not None:
                    raw_stop_id = raw_broker_stop_id
                elif software_stop_qty_val > 1e-9:
                    raw_stop_id = "software"

            basis_qty_raw = pos.get("stop_basis_qty")
            basis_entry_raw = pos.get("stop_basis_avg_entry")
            basis_qty_val = (
                float(basis_qty_raw)
                if basis_qty_raw is not None
                else (qty_val if stop_px_val is not None else None)
            )
            basis_entry_val = (
                float(basis_entry_raw)
                if basis_entry_raw is not None
                else (avg_entry_val if stop_px_val is not None else None)
            )
            asset_type_val = (
                str(pos["asset_type"]).strip().lower()
                if pos.get("asset_type") is not None and str(pos["asset_type"]).strip()
                else None
            )

            rows_to_insert.append(
                (
                    sym,
                    qty_val,
                    avg_entry_val,
                    mkt_val,
                    upnl_val,
                    raw_stop_id,
                    stop_px_val,
                    raw_broker_stop_id,
                    broker_stop_qty_val,
                    software_stop_qty_val,
                    basis_qty_val,
                    basis_entry_val,
                    asset_type_val,
                    upd_iso,
                )
            )
            normalized_snapshots.append(
                (
                    sym,
                    round(qty_val, 8),
                    round(avg_entry_val, 6),
                    round(mkt_val, 6),
                    round(upnl_val, 4),
                    raw_stop_id,
                    round(stop_px_val, 6) if stop_px_val is not None else None,
                    raw_broker_stop_id,
                    round(broker_stop_qty_val, 8),
                    round(software_stop_qty_val, 8),
                    round(basis_qty_val, 8) if basis_qty_val is not None else None,
                    round(basis_entry_val, 6) if basis_entry_val is not None else None,
                    asset_type_val,
                )
            )

        with self._write_tx() as conn:
            if skip_if_unchanged:
                existing_rows = conn.execute(
                    "SELECT * FROM live_positions ORDER BY symbol ASC"
                ).fetchall()
                existing_sig = [
                    (
                        str(r["symbol"]),
                        round(float(r["qty"]), 8),
                        round(float(r["avg_entry_price"]), 6),
                        round(float(r["market_price"]), 6),
                        round(float(r["unrealized_pnl"]), 4),
                        str(r["stop_order_id"]) if r["stop_order_id"] is not None else None,
                        round(float(r["stop_price"]), 6) if r["stop_price"] is not None else None,
                        (
                            str(r["broker_stop_order_id"])
                            if "broker_stop_order_id" in r.keys()
                            and r["broker_stop_order_id"] is not None
                            else None
                        ),
                        round(float(r["broker_stop_qty"]), 8)
                        if "broker_stop_qty" in r.keys() and r["broker_stop_qty"] is not None
                        else 0.0,
                        round(float(r["software_stop_qty"]), 8)
                        if "software_stop_qty" in r.keys() and r["software_stop_qty"] is not None
                        else 0.0,
                        round(float(r["stop_basis_qty"]), 8)
                        if "stop_basis_qty" in r.keys() and r["stop_basis_qty"] is not None
                        else None,
                        round(float(r["stop_basis_avg_entry"]), 6)
                        if "stop_basis_avg_entry" in r.keys()
                        and r["stop_basis_avg_entry"] is not None
                        else None,
                        (
                            str(r["asset_type"])
                            if "asset_type" in r.keys() and r["asset_type"] is not None
                            else None
                        ),
                    )
                    for r in existing_rows
                ]
                if existing_sig == sorted(normalized_snapshots, key=lambda x: x[0]):
                    return len(rows_to_insert)

            conn.execute("DELETE FROM live_positions")
            if rows_to_insert:
                conn.executemany(
                    """
                    INSERT INTO live_positions (
                        symbol, qty, avg_entry_price, market_price,
                        unrealized_pnl, stop_order_id, stop_price,
                        broker_stop_order_id, broker_stop_qty, software_stop_qty,
                        stop_basis_qty, stop_basis_avg_entry, asset_type, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    rows_to_insert,
                )
        return len(rows_to_insert)

    def get_live_positions(self) -> list[dict[str, Any]]:
        try:
            with closing(self._connect()) as conn:
                rows = conn.execute(
                    "SELECT * FROM live_positions ORDER BY symbol ASC"
                ).fetchall()
        except sqlite3.OperationalError as exc:
            if self._is_missing_table(exc):
                return []
            raise
        out: list[dict[str, Any]] = []
        for row in rows:
            keys = set(row.keys())
            stop_id = str(row["stop_order_id"]) if row["stop_order_id"] is not None else None
            out.append(
                {
                    "symbol": str(row["symbol"]),
                    "qty": float(row["qty"]),
                    "avg_entry_price": float(row["avg_entry_price"]),
                    "market_price": float(row["market_price"]),
                    "unrealized_pnl": float(row["unrealized_pnl"]),
                    "stop_order_id": stop_id,
                    "stop_price": (
                        float(row["stop_price"]) if row["stop_price"] is not None else None
                    ),
                    "broker_stop_order_id": (
                        str(row["broker_stop_order_id"])
                        if "broker_stop_order_id" in keys and row["broker_stop_order_id"] is not None
                        else (stop_id if stop_id and stop_id != "software" else None)
                    ),
                    "broker_stop_qty": (
                        float(row["broker_stop_qty"])
                        if "broker_stop_qty" in keys and row["broker_stop_qty"] is not None
                        else 0.0
                    ),
                    "software_stop_qty": (
                        float(row["software_stop_qty"])
                        if "software_stop_qty" in keys and row["software_stop_qty"] is not None
                        else 0.0
                    ),
                    "stop_basis_qty": (
                        float(row["stop_basis_qty"])
                        if "stop_basis_qty" in keys and row["stop_basis_qty"] is not None
                        else None
                    ),
                    "stop_basis_avg_entry": (
                        float(row["stop_basis_avg_entry"])
                        if "stop_basis_avg_entry" in keys
                        and row["stop_basis_avg_entry"] is not None
                        else None
                    ),
                    "asset_type": (
                        str(row["asset_type"])
                        if "asset_type" in keys and row["asset_type"] is not None
                        else None
                    ),
                    "updated_at": str(row["updated_at"]),
                }
            )
        return out

    @staticmethod
    def _row_to_snapshot(row: sqlite3.Row) -> dict[str, Any]:
        keys = set(row.keys())
        return {
            "id": int(row["id"]),
            "timestamp": str(row["timestamp"]),
            "equity": float(row["equity"]),
            "cash": float(row["cash"]),
            "buying_power": float(row["buying_power"]),
            "gross_exposure": float(row["gross_exposure"]),
            "net_exposure": float(row["net_exposure"]),
            "daily_pnl_pct": float(row["daily_pnl_pct"]),
            "drawdown_pct": float(row["drawdown_pct"]),
            "high_water_mark": float(row["high_water_mark"]),
            "spy_close": float(row["spy_close"]) if row["spy_close"] is not None else None,
            "ew50_index": float(row["ew50_index"]) if row["ew50_index"] is not None else None,
            "spmo_close": (
                float(row["spmo_close"])
                if "spmo_close" in keys and row["spmo_close"] is not None
                else None
            ),
            "qmom_close": (
                float(row["qmom_close"])
                if "qmom_close" in keys and row["qmom_close"] is not None
                else None
            ),
        }

    @staticmethod
    def _clean_opt_pos_float(val: float | None) -> float | None:
        if val is None:
            return None
        f = float(val)
        return f if math.isfinite(f) and f > 0.0 else None

    def insert_portfolio_snapshot(
        self,
        *,
        timestamp: datetime | str | None = None,
        equity: float,
        cash: float,
        buying_power: float,
        gross_exposure: float,
        net_exposure: float,
        daily_pnl_pct: float,
        drawdown_pct: float,
        high_water_mark: float,
        spy_close: float | None = None,
        ew50_index: float | None = None,
        spmo_close: float | None = None,
        qmom_close: float | None = None,
    ) -> int:
        required = (
            equity,
            cash,
            buying_power,
            gross_exposure,
            net_exposure,
            daily_pnl_pct,
            drawdown_pct,
            high_water_mark,
        )
        if not all(math.isfinite(float(v)) for v in required):
            raise ValueError("Portfolio snapshot numeric fields must be finite")
        ts_iso = _coerce_ts_iso(timestamp)
        with closing(self._connect()) as conn, conn:
            cur = conn.execute(
                """
                INSERT INTO portfolio_snapshots (
                    timestamp, equity, cash, buying_power, gross_exposure,
                    net_exposure, daily_pnl_pct, drawdown_pct, high_water_mark,
                    spy_close, ew50_index, spmo_close, qmom_close
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ts_iso,
                    float(equity),
                    float(cash),
                    float(buying_power),
                    float(gross_exposure),
                    float(net_exposure),
                    float(daily_pnl_pct),
                    float(drawdown_pct),
                    float(high_water_mark),
                    self._clean_opt_pos_float(spy_close),
                    self._clean_opt_pos_float(ew50_index),
                    self._clean_opt_pos_float(spmo_close),
                    self._clean_opt_pos_float(qmom_close),
                ),
            )
            return int(cur.lastrowid or 0)

    def backfill_portfolio_snapshot_benchmarks(
        self,
        updates: Sequence[tuple[int, float | None, float | None]],
    ) -> int:
        """Backfill missing spmo_close / qmom_close values by snapshot id without overwriting existing non-null marks."""
        if not updates:
            return 0
        updated = 0
        with closing(self._connect()) as conn, conn:
            for snap_id, spmo, qmom in updates:
                cur = conn.execute(
                    """
                    UPDATE portfolio_snapshots
                    SET spmo_close = COALESCE(spmo_close, ?),
                        qmom_close = COALESCE(qmom_close, ?)
                    WHERE id = ?
                    """,
                    (
                        self._clean_opt_pos_float(spmo),
                        self._clean_opt_pos_float(qmom),
                        int(snap_id),
                    ),
                )
                updated += int(cur.rowcount or 0)
        return updated

    def get_portfolio_snapshots(self, limit: int = 5000) -> list[dict[str, Any]]:
        try:
            with closing(self._connect()) as conn:
                rows = conn.execute(
                    """
                    SELECT * FROM (
                        SELECT *
                        FROM portfolio_snapshots
                        ORDER BY timestamp DESC, id DESC
                        LIMIT ?
                    )
                    ORDER BY timestamp ASC, id ASC
                    """,
                    (limit,),
                ).fetchall()
        except sqlite3.OperationalError as exc:
            if self._is_missing_table(exc):
                return []
            raise
        return [self._row_to_snapshot(row) for row in rows]

    def get_first_portfolio_snapshot(self) -> dict[str, Any] | None:
        """Return the earliest portfolio snapshot in O(1) via primary key."""
        try:
            with closing(self._connect()) as conn:
                row = conn.execute(
                    """
                    SELECT *
                    FROM portfolio_snapshots
                    ORDER BY id ASC
                    LIMIT 1
                    """
                ).fetchone()
        except sqlite3.OperationalError as exc:
            if self._is_missing_table(exc):
                return None
            raise
        if row is None:
            return None
        return self._row_to_snapshot(row)

    def get_first_invested_portfolio_snapshot(self) -> dict[str, Any] | None:
        """Return the earliest portfolio snapshot with non-zero gross exposure."""
        try:
            with closing(self._connect()) as conn:
                row = conn.execute(
                    """
                    SELECT *
                    FROM portfolio_snapshots
                    WHERE gross_exposure > 0.0
                    ORDER BY timestamp ASC, id ASC
                    LIMIT 1
                    """
                ).fetchone()
        except sqlite3.OperationalError as exc:
            if self._is_missing_table(exc):
                return None
            raise
        if row is None:
            return None
        return self._row_to_snapshot(row)

    def get_latest_portfolio_snapshot(self) -> dict[str, Any] | None:
        try:
            with closing(self._connect()) as conn:
                row = conn.execute(
                    """
                    SELECT *
                    FROM portfolio_snapshots
                    ORDER BY timestamp DESC, id DESC
                    LIMIT 1
                    """
                ).fetchone()
        except sqlite3.OperationalError as exc:
            if self._is_missing_table(exc):
                return None
            raise
        if row is None:
            return None
        return self._row_to_snapshot(row)

    def record_daemon_event(
        self,
        daemon_name: str,
        event_type: str,
        details: dict[str, Any] | None = None,
        timestamp: datetime | str | None = None,
    ) -> int:
        clean_daemon = daemon_name.strip()
        clean_type = event_type.strip().lower()
        if not clean_daemon or not clean_type:
            raise ValueError("daemon_name and event_type must be non-empty")
        ts_iso = _coerce_ts_iso(timestamp)
        details_json = json.dumps(details or {}, sort_keys=True, default=str)
        with closing(self._connect()) as conn, conn:
            cur = conn.execute(
                """
                INSERT INTO daemon_events (timestamp, daemon_name, event_type, details_json)
                VALUES (?, ?, ?, ?)
                """,
                (ts_iso, clean_daemon, clean_type, details_json),
            )
            return int(cur.lastrowid or 0)

    def get_daemon_events(
        self,
        daemon_name: str | None = None,
        event_type: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if daemon_name is not None:
            clauses.append("daemon_name = ?")
            params.append(daemon_name.strip())
        if event_type is not None:
            clauses.append("event_type = ?")
            params.append(event_type.strip().lower())
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit)
        try:
            with closing(self._connect()) as conn:
                rows = conn.execute(
                    f"""
                    SELECT id, timestamp, daemon_name, event_type, details_json
                    FROM daemon_events
                    {where_sql}
                    ORDER BY timestamp DESC, id DESC
                    LIMIT ?
                    """,
                    params,
                ).fetchall()
        except sqlite3.OperationalError as exc:
            if self._is_missing_table(exc):
                return []
            raise
        return [
            {
                "id": int(row["id"]),
                "timestamp": str(row["timestamp"]),
                "daemon_name": str(row["daemon_name"]),
                "event_type": str(row["event_type"]),
                "details": json.loads(str(row["details_json"])),
            }
            for row in rows
        ]

    def get_recent_daemon_events_since(
        self,
        since_utc: datetime | str,
        *,
        daemon_name: str | None = None,
        event_type: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = ["timestamp >= ?"]
        params: list[Any] = [_coerce_ts_iso(since_utc)]
        if daemon_name is not None:
            clauses.append("daemon_name = ?")
            params.append(daemon_name.strip())
        if event_type is not None:
            clauses.append("event_type = ?")
            params.append(event_type.strip().lower())
        params.append(limit)
        try:
            with closing(self._connect()) as conn:
                rows = conn.execute(
                    f"""
                    SELECT id, timestamp, daemon_name, event_type, details_json
                    FROM daemon_events
                    WHERE {' AND '.join(clauses)}
                    ORDER BY timestamp DESC, id DESC
                    LIMIT ?
                    """,
                    params,
                ).fetchall()
        except sqlite3.OperationalError as exc:
            if self._is_missing_table(exc):
                return []
            raise
        return [
            {
                "id": int(row["id"]),
                "timestamp": str(row["timestamp"]),
                "daemon_name": str(row["daemon_name"]),
                "event_type": str(row["event_type"]),
                "details": json.loads(str(row["details_json"])),
            }
            for row in rows
        ]

    def upsert_rebalance_run(
        self,
        *,
        run_id: str,
        daemon_name: str,
        session_date: str,
        checkpoint: str,
        status: str,
        paused: bool = False,
        proposed_count: int = 0,
        approved_count: int = 0,
        filled_count: int = 0,
        failed_orders_count: int = 0,
        gated_count: int = 0,
        transient_risk_reject_count: int = 0,
        errors: Sequence[str] = (),
        started_at: datetime | str | None = None,
        updated_at: datetime | str | None = None,
    ) -> None:
        clean_run = run_id.strip()
        clean_daemon = daemon_name.strip()
        clean_date = session_date.strip()
        clean_ckpt = checkpoint.strip()
        if not clean_run or not clean_daemon or not clean_date:
            raise ValueError("run_id, daemon_name, and session_date must be non-empty")
        dt_sess = datetime.fromisoformat(f"{clean_date}T00:00:00").date()
        start_iso = _coerce_ts_iso(started_at)
        upd_iso = _coerce_ts_iso(updated_at)
        errs_json = json.dumps([str(e)[:500] for e in errors[:50]])
        with self._write_tx() as conn:
            conn.execute(
                """
                INSERT INTO rebalance_runs (
                    run_id, daemon_name, session_date, checkpoint, year, month, status,
                    paused, proposed_count, approved_count, filled_count,
                    failed_orders_count, gated_count, transient_risk_reject_count,
                    errors_json, started_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    status = excluded.status,
                    paused = excluded.paused,
                    proposed_count = excluded.proposed_count,
                    approved_count = excluded.approved_count,
                    filled_count = excluded.filled_count,
                    failed_orders_count = excluded.failed_orders_count,
                    gated_count = excluded.gated_count,
                    transient_risk_reject_count = excluded.transient_risk_reject_count,
                    errors_json = excluded.errors_json,
                    updated_at = excluded.updated_at
                """,
                (
                    clean_run,
                    clean_daemon,
                    clean_date,
                    clean_ckpt,
                    dt_sess.year,
                    dt_sess.month,
                    status.strip().lower(),
                    int(bool(paused)),
                    int(proposed_count),
                    int(approved_count),
                    int(filled_count),
                    int(failed_orders_count),
                    int(gated_count),
                    int(transient_risk_reject_count),
                    errs_json,
                    start_iso,
                    upd_iso,
                ),
            )

    def upsert_execution_intent(
        self,
        *,
        intent_id: str,
        run_id: str,
        session_date: str,
        checkpoint: str,
        symbol: str,
        pass_num: int,
        side: str,
        is_risk_reducing: bool,
        requested_qty: float,
        pre_trade_broker_qty: float | None,
        limit_client_order_id: str,
        fallback_client_order_id: str,
        limit_filled_qty: float = 0.0,
        fallback_filled_qty: float = 0.0,
        state: str = "planned",
        error_message: str | None = None,
        created_at: datetime | str | None = None,
        updated_at: datetime | str | None = None,
    ) -> None:
        cr_iso = _coerce_ts_iso(created_at)
        upd_iso = _coerce_ts_iso(updated_at)
        clean_err = error_message.strip()[:1000] if error_message and error_message.strip() else None
        with self._write_tx() as conn:
            conn.execute(
                """
                INSERT INTO execution_intents (
                    intent_id, run_id, session_date, checkpoint, symbol, pass_num,
                    side, is_risk_reducing, requested_qty, pre_trade_broker_qty,
                    limit_client_order_id, fallback_client_order_id,
                    limit_filled_qty, fallback_filled_qty, state, error_message,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(limit_client_order_id) DO UPDATE SET
                    run_id = excluded.run_id,
                    pre_trade_broker_qty = COALESCE(
                        execution_intents.pre_trade_broker_qty, excluded.pre_trade_broker_qty
                    ),
                    requested_qty = excluded.requested_qty,
                    limit_filled_qty = MAX(execution_intents.limit_filled_qty, excluded.limit_filled_qty),
                    fallback_filled_qty = MAX(
                        execution_intents.fallback_filled_qty, excluded.fallback_filled_qty
                    ),
                    state = CASE
                        WHEN excluded.state = 'planned'
                            AND execution_intents.state IN (
                                'canceled_awaiting_fallback',
                                'submitted',
                                'completed'
                            )
                        THEN execution_intents.state
                        ELSE excluded.state
                    END,
                    error_message = CASE
                        WHEN excluded.state = 'planned'
                            AND execution_intents.state IN (
                                'canceled_awaiting_fallback',
                                'submitted',
                                'completed'
                            )
                        THEN execution_intents.error_message
                        ELSE excluded.error_message
                    END,
                    updated_at = excluded.updated_at
                """,
                (
                    intent_id.strip(),
                    run_id.strip(),
                    session_date.strip(),
                    checkpoint.strip(),
                    symbol.strip().upper(),
                    int(pass_num),
                    side.strip().lower(),
                    int(bool(is_risk_reducing)),
                    float(requested_qty),
                    float(pre_trade_broker_qty) if pre_trade_broker_qty is not None else None,
                    limit_client_order_id.strip(),
                    fallback_client_order_id.strip(),
                    float(limit_filled_qty),
                    float(fallback_filled_qty),
                    state.strip().lower(),
                    clean_err,
                    cr_iso,
                    upd_iso,
                ),
            )

    def get_execution_intent_by_limit_cid(
        self, limit_client_order_id: str
    ) -> dict[str, Any] | None:
        try:
            with closing(self._connect()) as conn:
                row = conn.execute(
                    "SELECT * FROM execution_intents WHERE limit_client_order_id = ?",
                    (limit_client_order_id.strip(),),
                ).fetchone()
        except sqlite3.OperationalError as exc:
            if self._is_missing_table(exc):
                return None
            raise
        if row is None:
            return None
        return {
            "intent_id": str(row["intent_id"]),
            "run_id": str(row["run_id"]),
            "session_date": str(row["session_date"]),
            "checkpoint": str(row["checkpoint"]),
            "symbol": str(row["symbol"]),
            "pass_num": int(row["pass_num"]),
            "side": str(row["side"]),
            "is_risk_reducing": bool(row["is_risk_reducing"]),
            "requested_qty": float(row["requested_qty"]),
            "pre_trade_broker_qty": (
                float(row["pre_trade_broker_qty"])
                if row["pre_trade_broker_qty"] is not None
                else None
            ),
            "limit_client_order_id": str(row["limit_client_order_id"]),
            "fallback_client_order_id": str(row["fallback_client_order_id"]),
            "limit_filled_qty": float(row["limit_filled_qty"]),
            "fallback_filled_qty": float(row["fallback_filled_qty"]),
            "state": str(row["state"]),
            "error_message": str(row["error_message"]) if row["error_message"] else None,
            "created_at": str(row["created_at"]),
            "updated_at": str(row["updated_at"]),
        }

    def upsert_known_asset_metadata(
        self,
        universe: Sequence[UniverseSymbol],
        *,
        verified_source: str = "universe",
        updated_at: datetime | str | None = None,
    ) -> int:
        if not universe:
            return 0
        upd_iso = _coerce_ts_iso(updated_at)
        rows = [
            (
                u.symbol.strip().upper(),
                u.asset_type.value,
                u.sector.strip() or "Unknown",
                verified_source.strip(),
                upd_iso,
            )
            for u in universe
        ]
        with self._write_tx() as conn:
            conn.executemany(
                """
                INSERT INTO known_asset_metadata (
                    symbol, asset_type, sector, verified_source, updated_at
                ) VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(symbol) DO UPDATE SET
                    asset_type = excluded.asset_type,
                    sector = excluded.sector,
                    verified_source = excluded.verified_source,
                    updated_at = excluded.updated_at
                """,
                rows,
            )
        return len(rows)

    def get_known_asset_metadata(self, symbol: str) -> dict[str, str] | None:
        clean_sym = symbol.strip().upper()
        if not clean_sym:
            return None
        try:
            with closing(self._connect()) as conn:
                row = conn.execute(
                    "SELECT * FROM known_asset_metadata WHERE symbol = ?",
                    (clean_sym,),
                ).fetchone()
        except sqlite3.OperationalError as exc:
            if self._is_missing_table(exc):
                return None
            raise
        if row is None:
            return None
        return {
            "symbol": str(row["symbol"]),
            "asset_type": str(row["asset_type"]),
            "sector": str(row["sector"]),
            "verified_source": str(row["verified_source"]),
            "updated_at": str(row["updated_at"]),
        }

    @staticmethod
    def _is_clean_rebalance_details(details: Mapping[str, Any]) -> bool:
        status = details.get("status")
        if status is not None and str(status).lower() not in {"completed", "no_trades", "ok", "success"}:
            return False
        if bool(details.get("paused", False)):
            return False
        if int(details.get("proposed_count", 0)) > 0 and int(details.get("approved_count", 0)) == 0:
            return False
        if int(details.get("failed_orders_count", 0)) > 0:
            return False
        if int(details.get("gated_count", 0)) > 0:
            return False
        if int(details.get("transient_risk_reject_count", 0)) > 0:
            return False
        raw_errors = details.get("errors")
        if isinstance(raw_errors, list) and len(raw_errors) > 0:
            return False
        return True

    def has_session_rebalance_completed(self, session_date: str, checkpoint: str) -> bool:
        target_date = session_date.strip()
        target_ckpt = checkpoint.strip()
        try:
            with closing(self._connect()) as conn:
                run_row = None
                try:
                    run_row = conn.execute(
                        """
                        SELECT 1
                        FROM rebalance_runs
                        WHERE session_date = ?
                          AND checkpoint = ?
                          AND status IN ('completed', 'no_trades', 'ok', 'success')
                          AND paused = 0
                          AND failed_orders_count = 0
                          AND gated_count = 0
                          AND transient_risk_reject_count = 0
                          AND (proposed_count = 0 OR approved_count > 0)
                          AND errors_json = '[]'
                        LIMIT 1
                        """,
                        (target_date, target_ckpt),
                    ).fetchone()
                except sqlite3.OperationalError as exc:
                    if not self._is_missing_table(exc):
                        raise
                if run_row is not None:
                    return True
                rows = conn.execute(
                    """
                    SELECT details_json
                    FROM daemon_events
                    WHERE event_type = 'rebalance'
                    ORDER BY timestamp DESC, id DESC
                    """
                ).fetchall()
        except sqlite3.OperationalError as exc:
            if self._is_missing_table(exc):
                return False
            raise
        for row in rows:
            details = json.loads(str(row["details_json"]))
            if (
                str(details.get("session_date", "")) == target_date
                and str(details.get("checkpoint", "")) == target_ckpt
                and self._is_clean_rebalance_details(details)
            ):
                return True
        return False

    def has_month_rebalance_completed(
        self,
        year: int,
        month: int,
        *,
        daemon_name: str = "trader",
        exclude_session_date: str | None = None,
    ) -> bool:
        clean_daemon = daemon_name.strip()
        excl = exclude_session_date.strip() if exclude_session_date else None
        try:
            with closing(self._connect()) as conn:
                run_row = None
                try:
                    if excl is not None:
                        run_row = conn.execute(
                            """
                            SELECT 1
                            FROM rebalance_runs
                            WHERE daemon_name = ?
                              AND year = ?
                              AND month = ?
                              AND session_date != ?
                              AND status IN ('completed', 'no_trades', 'ok', 'success')
                              AND paused = 0
                              AND failed_orders_count = 0
                              AND gated_count = 0
                              AND transient_risk_reject_count = 0
                              AND (proposed_count = 0 OR approved_count > 0)
                              AND errors_json = '[]'
                            LIMIT 1
                            """,
                            (clean_daemon, int(year), int(month), excl),
                        ).fetchone()
                    else:
                        run_row = conn.execute(
                            """
                            SELECT 1
                            FROM rebalance_runs
                            WHERE daemon_name = ?
                              AND year = ?
                              AND month = ?
                              AND status IN ('completed', 'no_trades', 'ok', 'success')
                              AND paused = 0
                              AND failed_orders_count = 0
                              AND gated_count = 0
                              AND transient_risk_reject_count = 0
                              AND (proposed_count = 0 OR approved_count > 0)
                              AND errors_json = '[]'
                            LIMIT 1
                            """,
                            (clean_daemon, int(year), int(month)),
                        ).fetchone()
                except sqlite3.OperationalError as exc:
                    if not self._is_missing_table(exc):
                        raise
                if run_row is not None:
                    return True
                rows = conn.execute(
                    """
                    SELECT details_json
                    FROM daemon_events
                    WHERE daemon_name = ? AND event_type = 'rebalance'
                    ORDER BY timestamp DESC, id DESC
                    """,
                    (clean_daemon,),
                ).fetchall()
        except sqlite3.OperationalError as exc:
            if self._is_missing_table(exc):
                return False
            raise

        for row in rows:
            details = json.loads(str(row["details_json"]))
            if not self._is_clean_rebalance_details(details):
                continue
            last_session = str(details.get("session_date", "")).strip()
            if not last_session or (excl is not None and last_session == excl):
                continue
            try:
                last_dt = datetime.fromisoformat(f"{last_session}T00:00:00").date()
            except ValueError:
                continue
            if last_dt.year == year and last_dt.month == month:
                return True
        return False

    def prune_old_telemetry(
        self,
        keep_days: int = 90,
        *,
        now_utc: datetime | None = None,
    ) -> dict[str, int]:
        """Prune old non-rebalance daemon_events, portfolio_snapshots, and news_articles."""
        if keep_days < 1:
            raise ValueError("keep_days must be >= 1")
        ref_now = ensure_utc(now_utc) if now_utc is not None else datetime.now(UTC)
        cutoff_iso = _dt_to_iso(ref_now - timedelta(days=keep_days))
        with self._write_tx() as conn:
            ev_cur = conn.execute(
                """
                DELETE FROM daemon_events
                WHERE timestamp < ?
                  AND event_type != 'rebalance'
                """,
                (cutoff_iso,),
            )
            snap_cur = conn.execute(
                """
                DELETE FROM portfolio_snapshots
                WHERE timestamp < ?
                  AND id != (SELECT MIN(id) FROM portfolio_snapshots)
                  AND id != COALESCE(
                      (
                          SELECT id
                          FROM portfolio_snapshots
                          WHERE gross_exposure > 0.0
                          ORDER BY timestamp ASC, id ASC
                          LIMIT 1
                      ),
                      -1
                  )
                """,
                (cutoff_iso,),
            )
            news_cur = conn.execute(
                """
                DELETE FROM news_articles
                WHERE published_at < ?
                """,
                (cutoff_iso,),
            )
            conn.execute("COMMIT")
            conn.execute("PRAGMA wal_checkpoint(PASSIVE);")
        return {
            "daemon_events": int(ev_cur.rowcount),
            "portfolio_snapshots": int(snap_cur.rowcount),
            "news_articles": int(news_cur.rowcount),
        }

    def upsert_daemon_heartbeat(
        self,
        daemon_name: str,
        status: str,
        details: dict[str, Any] | None = None,
        now_utc: datetime | None = None,
    ) -> None:
        clean_daemon = daemon_name.strip()
        clean_status = status.strip().lower()
        if not clean_daemon or not clean_status:
            raise ValueError("daemon_name and status must be non-empty")
        ts_iso = _dt_to_iso(now_utc) if now_utc is not None else _dt_to_iso(datetime.now(UTC))
        details_json = json.dumps(details or {}, sort_keys=True, default=str)
        with closing(self._connect()) as conn, conn:
            conn.execute(
                """
                INSERT INTO daemon_heartbeats (
                    daemon_name, last_heartbeat_at, status, details_json
                ) VALUES (?, ?, ?, ?)
                ON CONFLICT(daemon_name) DO UPDATE SET
                    last_heartbeat_at = excluded.last_heartbeat_at,
                    status = excluded.status,
                    details_json = excluded.details_json
                """,
                (clean_daemon, ts_iso, clean_status, details_json),
            )

    def get_daemon_heartbeats(self) -> dict[str, dict[str, Any]]:
        with closing(self._connect()) as conn:
            rows = conn.execute(
                """
                SELECT daemon_name, last_heartbeat_at, status, details_json
                FROM daemon_heartbeats
                ORDER BY daemon_name ASC
                """
            ).fetchall()
        return {
            str(row["daemon_name"]): {
                "daemon_name": str(row["daemon_name"]),
                "last_heartbeat_at": str(row["last_heartbeat_at"]),
                "status": str(row["status"]),
                "details": json.loads(str(row["details_json"])),
            }
            for row in rows
        }

    def count_unscored_news(self, scorer_model: str | None = None) -> int:
        """Return the count of unscored (or lower-tier-scored) news articles."""
        clean_model = scorer_model.strip() if scorer_model is not None else None
        with closing(self._connect()) as conn:
            if clean_model and clean_model != "lexicon-v1":
                row = conn.execute(
                    """
                    SELECT COUNT(*) AS cnt
                    FROM news_articles
                    WHERE sentiment_score IS NULL
                       OR scorer_model IS NULL
                       OR scorer_model != ?
                    """,
                    (clean_model,),
                ).fetchone()
            else:
                # Baseline lexicon-v1 must not treat higher-tier (e.g. FinBERT) scores as unscored
                row = conn.execute(
                    """
                    SELECT COUNT(*) AS cnt
                    FROM news_articles
                    WHERE sentiment_score IS NULL
                       OR scorer_model IS NULL
                    """
                ).fetchone()
        return int(row["cnt"]) if row is not None else 0

    def get_latest_news_timestamp(self, sources: Sequence[str] | None = None) -> datetime | None:
        """Return the most recent published_at timestamp in news_articles, or None."""
        clauses: list[str] = []
        params: list[Any] = []
        if sources is not None:
            clean = [s.strip().lower() for s in sources if s.strip()]
            if not clean:
                return None
            placeholders = ",".join("?" for _ in clean)
            clauses.append(f"LOWER(source) IN ({placeholders})")
            params.extend(clean)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with closing(self._connect()) as conn:
            row = conn.execute(
                f"SELECT MAX(published_at) AS max_ts FROM news_articles {where_sql}",
                params,
            ).fetchone()
        if row is None or row["max_ts"] is None:
            return None
        return _iso_to_dt(str(row["max_ts"]))

    def get_recent_news(
        self,
        *,
        limit: int = 50,
        forward_only: bool | None = None,
        start_utc: datetime | None = None,
        scorer_model: str | None = None,
    ) -> list[NewsArticle]:
        """Return bounded recent news articles ordered newest-first."""
        clauses: list[str] = []
        params: list[Any] = []
        if forward_only is True:
            clauses.append(
                "(LOWER(TRIM(source)) = 'yfinance_news' OR LOWER(TRIM(source)) LIKE 'rss:%')"
            )
        elif forward_only is False:
            clauses.append(
                "(LOWER(TRIM(source)) != 'yfinance_news' AND LOWER(TRIM(source)) NOT LIKE 'rss:%')"
            )
        if start_utc is not None:
            clauses.append("published_at >= ?")
            params.append(_dt_to_iso(start_utc))
        if scorer_model is not None:
            clauses.append("scorer_model = ?")
            params.append(scorer_model)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(max(1, int(limit)))
        with closing(self._connect()) as conn:
            rows = conn.execute(
                f"""
                SELECT *
                FROM news_articles
                {where_sql}
                ORDER BY published_at DESC, rowid DESC
                LIMIT ?
                """,
                params,
            ).fetchall()
            return self._rows_to_news_articles(conn, rows)

    def get_recent_sec_filings(
        self,
        *,
        limit: int = 50,
        start_utc: datetime | None = None,
    ) -> list[SecFilingEvent]:
        """Return bounded recent SEC Form 4 / 8-K filings ordered newest-first."""
        clauses: list[str] = []
        params: list[Any] = []
        if start_utc is not None:
            clauses.append("accepted_at >= ?")
            params.append(_dt_to_iso(start_utc))
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(max(1, int(limit)))
        with closing(self._connect()) as conn:
            rows = conn.execute(
                f"""
                SELECT accession_number, symbol, cik, form_type, accepted_at,
                       items_json, net_insider_buy_usd, insider_buyer_count,
                       insider_seller_count
                FROM sec_filings
                {where_sql}
                ORDER BY accepted_at DESC, rowid DESC
                LIMIT ?
                """,
                params,
            ).fetchall()
        events: list[SecFilingEvent] = []
        for row in rows:
            raw_form = str(row["form_type"])
            form_type: Literal["4", "8-K"] = "4" if raw_form == "4" else "8-K"
            events.append(
                SecFilingEvent(
                    accession_number=str(row["accession_number"]),
                    symbol=str(row["symbol"]),
                    cik=str(row["cik"]),
                    form_type=form_type,
                    accepted_at=_iso_to_dt(str(row["accepted_at"])),
                    items=json.loads(str(row["items_json"])),
                    net_insider_buy_usd=float(row["net_insider_buy_usd"]),
                    insider_buyer_count=int(row["insider_buyer_count"]),
                    insider_seller_count=int(row["insider_seller_count"]),
                )
            )
        return events

    def get_latest_macro_points(
        self, series_ids: Sequence[str] | None = None
    ) -> dict[str, MacroPoint]:
        """Return the latest MacroPoint per series_id."""
        clauses: list[str] = []
        params: list[Any] = []
        if series_ids is not None:
            clean = [s.strip() for s in series_ids if s.strip()]
            if not clean:
                return {}
            placeholders = ",".join("?" for _ in clean)
            clauses.append(f"series_id IN ({placeholders})")
            params.extend(clean)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with closing(self._connect()) as conn:
            rows = conn.execute(
                f"""
                SELECT m.series_id, m.as_of_date, m.value
                FROM macro_snapshots AS m
                INNER JOIN (
                    SELECT series_id, MAX(as_of_date) AS max_date
                    FROM macro_snapshots
                    {where_sql}
                    GROUP BY series_id
                ) AS latest
                    ON m.series_id = latest.series_id AND m.as_of_date = latest.max_date
                ORDER BY m.series_id ASC
                """,
                params,
            ).fetchall()
        return {
            str(row["series_id"]): MacroPoint(
                as_of_date=date.fromisoformat(str(row["as_of_date"])),
                series_id=str(row["series_id"]),
                value=float(row["value"]),
            )
            for row in rows
        }

    def upsert_etf_holdings(
        self,
        etf_symbol: str,
        holdings: Mapping[str, float],
        *,
        is_non_equity_etf: bool = False,
        updated_at: datetime | str | None = None,
    ) -> int:
        """Replace top holdings for an ETF and record refresh metadata."""
        clean_etf = etf_symbol.strip().upper()
        if not clean_etf:
            raise ValueError("etf_symbol must not be empty")

        clean_holdings: dict[str, float] = {}
        for raw_sym, raw_weight in holdings.items():
            sym = str(raw_sym).strip().upper()
            if not sym:
                continue
            weight = float(raw_weight)
            if not math.isfinite(weight) or weight < 0.0 or weight > 1.0:
                raise ValueError(
                    f"Invalid ETF holding weight for {clean_etf}/{sym}: {raw_weight!r}"
                )
            clean_holdings[sym] = weight

        if sum(clean_holdings.values()) > 1.05:
            raise ValueError(
                f"ETF holdings weight sum {sum(clean_holdings.values()):.4f} exceeds 1.05 for {clean_etf}"
            )

        upd_iso = _coerce_ts_iso(updated_at)
        holdings_count = len(clean_holdings)
        min_top_weight = min(clean_holdings.values()) if clean_holdings else 0.0

        with closing(self._connect(isolation_level=None)) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute("DELETE FROM etf_holdings WHERE etf_symbol = ?", (clean_etf,))
                if clean_holdings:
                    conn.executemany(
                        """
                        INSERT INTO etf_holdings (
                            etf_symbol, holding_symbol, weight, updated_at
                        ) VALUES (?, ?, ?, ?)
                        """,
                        [
                            (clean_etf, holding_sym, weight, upd_iso)
                            for holding_sym, weight in sorted(clean_holdings.items())
                        ],
                    )
                conn.execute(
                    """
                    INSERT INTO etf_holdings_meta (
                        etf_symbol, is_non_equity_etf, holdings_count, min_top_weight, updated_at
                    ) VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(etf_symbol) DO UPDATE SET
                        is_non_equity_etf = excluded.is_non_equity_etf,
                        holdings_count = excluded.holdings_count,
                        min_top_weight = excluded.min_top_weight,
                        updated_at = excluded.updated_at
                    """,
                    (
                        clean_etf,
                        int(bool(is_non_equity_etf)),
                        holdings_count,
                        float(min_top_weight),
                        upd_iso,
                    ),
                )
                conn.execute("COMMIT")
            except Exception:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise
        return holdings_count

    def get_etf_holdings(self, etf_symbol: str) -> dict[str, float]:
        """Return stored top-holding weights keyed by uppercase holding symbol."""
        clean_etf = etf_symbol.strip().upper()
        try:
            with closing(self._connect()) as conn:
                rows = conn.execute(
                    """
                    SELECT holding_symbol, weight
                    FROM etf_holdings
                    WHERE etf_symbol = ?
                    ORDER BY weight DESC, holding_symbol ASC
                    """,
                    (clean_etf,),
                ).fetchall()
        except sqlite3.OperationalError as exc:
            if self._is_missing_table(exc):
                return {}
            raise
        return {str(row["holding_symbol"]): float(row["weight"]) for row in rows}

    def get_etf_holdings_meta(self, etf_symbol: str) -> dict[str, Any] | None:
        """Return refresh metadata for a single ETF, or None if not cached."""
        clean_etf = etf_symbol.strip().upper()
        try:
            with closing(self._connect()) as conn:
                row = conn.execute(
                    """
                    SELECT etf_symbol, is_non_equity_etf, holdings_count, min_top_weight, updated_at
                    FROM etf_holdings_meta
                    WHERE etf_symbol = ?
                    """,
                    (clean_etf,),
                ).fetchone()
        except sqlite3.OperationalError as exc:
            if self._is_missing_table(exc):
                return None
            raise
        if row is None:
            return None
        return {
            "etf_symbol": str(row["etf_symbol"]),
            "is_non_equity_etf": bool(row["is_non_equity_etf"]),
            "holdings_count": int(row["holdings_count"]),
            "min_top_weight": float(row["min_top_weight"]),
            "updated_at": str(row["updated_at"]),
        }

    def get_all_etf_holdings_meta(self) -> dict[str, dict[str, Any]]:
        """Return refresh metadata for all cached ETFs keyed by uppercase ETF symbol."""
        try:
            with closing(self._connect()) as conn:
                rows = conn.execute(
                    """
                    SELECT etf_symbol, is_non_equity_etf, holdings_count, min_top_weight, updated_at
                    FROM etf_holdings_meta
                    ORDER BY etf_symbol ASC
                    """
                ).fetchall()
        except sqlite3.OperationalError as exc:
            if self._is_missing_table(exc):
                return {}
            raise
        return {
            str(row["etf_symbol"]): {
                "etf_symbol": str(row["etf_symbol"]),
                "is_non_equity_etf": bool(row["is_non_equity_etf"]),
                "holdings_count": int(row["holdings_count"]),
                "min_top_weight": float(row["min_top_weight"]),
                "updated_at": str(row["updated_at"]),
            }
            for row in rows
        }
