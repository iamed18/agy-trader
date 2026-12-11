from __future__ import annotations

import inspect
import socket
import threading
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import structlog
import yaml

from agy_trader.core.config import AppConfig, EnvSettings, load_app_config, load_universe
from agy_trader.core.models import AssetType, NewsArticle, ensure_utc
from agy_trader.data.alpaca_news import AlpacaNewsProvider
from agy_trader.data.feeds import collect_official_rss_feeds, collect_yfinance_news
from agy_trader.data.finnhub_news import FinnhubNewsProvider
from agy_trader.data.providers import NewsProvider
from agy_trader.nlp.sentiment import SentimentScorer, create_sentiment_scorer
from agy_trader.storage.db import StateDB

from .common import DaemonRunner, release_memory, wait_for_network

logger = structlog.get_logger(__name__)


class NewsNlpDaemon(DaemonRunner):
    """Continuous news/RSS ingestion and bounded-memory FinBERT/lexicon scoring daemon."""

    def __init__(
        self,
        settings: EnvSettings,
        data_dir: Path,
        config_dir: Path,
        *,
        db: StateDB | None = None,
        alpaca_news_provider: NewsProvider | None = None,
        finnhub_news_provider: NewsProvider | None = None,
        rss_collector: Callable[..., list[NewsArticle]] | None = None,
        yfinance_collector: Callable[..., list[NewsArticle]] | None = None,
        scorer: SentimentScorer | None = None,
        network_check_fn: Callable[[], bool] | None = None,
        poll_interval_seconds: float = 900.0,
        archive_heartbeat_interval_seconds: float = 1800.0,
        archive_batch_interval_seconds: float = 43200.0,
        score_batch_size: int = 64,
        max_network_wait_seconds: float = 120.0,
        stop_event: threading.Event | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.settings = settings
        self.data_dir = Path(data_dir)
        self.config_dir = Path(config_dir)
        resolved_db = db or StateDB(self.data_dir / "state.db")
        super().__init__(
            daemon_name="news-nlp",
            db=resolved_db,
            poll_interval_seconds=poll_interval_seconds,
            stop_event=stop_event,
            sleep_fn=sleep_fn,
        )
        self.archive_heartbeat_interval_seconds = float(archive_heartbeat_interval_seconds)
        self.archive_batch_interval_seconds = float(archive_batch_interval_seconds)
        self.score_batch_size = max(1, int(score_batch_size))
        self.max_network_wait_seconds = float(max_network_wait_seconds)

        self._alpaca_news_provider = alpaca_news_provider
        self._finnhub_news_provider = finnhub_news_provider
        self._rss_collector = rss_collector
        self._yfinance_collector = yfinance_collector
        self._scorer = scorer
        self._owns_scorer: bool = scorer is None
        self._network_check_fn = network_check_fn
        self._last_poll_utc: str | None = None
        self._last_ingest_at: datetime | None = None
        self._archive_mode: bool = False

    def _load_app_config(self) -> AppConfig:
        try:
            return load_app_config(self.config_dir)
        except (FileNotFoundError, OSError, ValueError, TypeError, yaml.YAMLError):
            return AppConfig()

    def _expected_scorer_model(self) -> str:
        if self._scorer is not None:
            return self._scorer.model_name
        if self._archive_mode:
            return "lexicon-v1"
        return "ProsusAI/finbert" if self.settings.nlp_backend == "finbert" else "lexicon-v1"

    def get_sleep_seconds(self, now_utc: datetime | None = None) -> float:
        if not self._archive_mode:
            return self.poll_interval_seconds
        if self._last_ingest_at is None:
            return self.archive_heartbeat_interval_seconds
        ref = ensure_utc(now_utc) if now_utc is not None else datetime.now(UTC)
        remaining = max(
            1.0,
            self.archive_batch_interval_seconds - (ref - self._last_ingest_at).total_seconds(),
        )
        return min(self.archive_heartbeat_interval_seconds, remaining)

    def _get_scorer(self) -> SentimentScorer:
        if self._scorer is None:
            backend = "lexicon" if self._archive_mode else self.settings.nlp_backend
            self._scorer = create_sentiment_scorer(backend)
        return self._scorer

    def _default_network_check(self) -> bool:
        if self._alpaca_news_provider is not None or self._rss_collector is not None:
            return True
        if not self.settings.alpaca_api_key.strip():
            return True
        try:
            with socket.create_connection(("data.alpaca.markets", 443), timeout=5.0):
                return True
        except OSError:
            return False

    def _check_network(self) -> bool:
        fn = self._network_check_fn or self._default_network_check
        return bool(fn())

    def startup(self, now_utc: datetime | None = None) -> None:
        now = ensure_utc(now_utc) if now_utc is not None else datetime.now(UTC)
        self.verify_wal_integrity(now_utc=now)
        net_ok = wait_for_network(
            self._check_network,
            max_wait_seconds=self.max_network_wait_seconds,
            stop_event=self.stop_event,
            sleep_fn=self._sleep_fn,
        )
        app_cfg = self._load_app_config()
        self._archive_mode = app_cfg.strategy.w_news_sentiment <= 0.0
        if self._archive_mode:
            model_name = self._expected_scorer_model()
        else:
            model_name = self._get_scorer().model_name
        unscored = self.db.count_unscored_news(scorer_model=model_name)
        boot_details = {
            "network_ok": net_ok,
            "archive_mode": self._archive_mode,
            "scorer_model": model_name,
            "unscored_remaining": unscored,
        }
        self.db.record_daemon_event(
            self.daemon_name,
            "boot",
            boot_details,
            timestamp=now,
        )
        self.write_heartbeat("healthy" if net_ok else "degraded", boot_details, now_utc=now)

    def _score_pending_batches(self, scorer: SentimentScorer) -> int:
        total_scored = 0
        while not self.stop_event.is_set():
            batch = self.db.get_unscored_news(
                scorer_model=scorer.model_name,
                limit=self.score_batch_size,
            )
            if not batch:
                break
            preds = scorer.score_articles(batch)
            updates = [
                (art.article_id, pred.score, pred.label, pred.confidence, pred.scorer_model)
                for art, pred in zip(batch, preds, strict=True)
            ]
            updated = self.db.update_news_scores(updates)
            total_scored += updated
            del batch, preds, updates
            release_memory()
            if updated <= 0:
                break
        return total_scored

    def run_once(
        self, now_utc: datetime | None = None, *, force_ingest: bool = False
    ) -> dict[str, Any]:
        now = ensure_utc(now_utc) if now_utc is not None else datetime.now(UTC)
        app_cfg = self._load_app_config()
        self._archive_mode = app_cfg.strategy.w_news_sentiment <= 0.0
        due_for_ingest = (
            force_ingest
            or (not self._archive_mode)
            or (self._last_ingest_at is None)
            or ((now - self._last_ingest_at).total_seconds() >= self.archive_batch_interval_seconds)
        )
        if not due_for_ingest:
            model_name = self._expected_scorer_model()
            unscored_remaining = self.db.count_unscored_news(scorer_model=model_name)
            idle_details: dict[str, Any] = {
                "mode": "archive_idle",
                "archive_mode": True,
                "ingest_ran": False,
                "last_poll_utc": self._last_poll_utc,
                "scorer_model": model_name,
                "articles_saved": 0,
                "alpaca_saved": 0,
                "finnhub_saved": 0,
                "rss_saved": 0,
                "yfinance_saved": 0,
                "articles_scored": 0,
                "unscored_remaining": unscored_remaining,
                "poll_errors": [],
            }
            self.write_heartbeat("healthy", idle_details, now_utc=now)
            return {"status": "healthy", **idle_details}

        universe = load_universe(self.config_dir)
        all_symbols = [u.symbol for u in universe]
        equity_symbols = [u.symbol for u in universe if u.asset_type == AssetType.equity]
        etf_symbols = [u.symbol for u in universe if u.asset_type == AssetType.etf]

        def _source_start(sources: list[str], *, max_days: int, default_days: int) -> datetime:
            last_ts = self.db.get_latest_news_timestamp(sources=sources)
            if last_ts is None:
                return now - timedelta(days=default_days)
            candidate = max(now - timedelta(days=max_days), last_ts - timedelta(hours=1))
            return min(candidate, now - timedelta(hours=1))

        alpaca_start_utc = _source_start(["benzinga", "fiscal.ai"], max_days=7, default_days=3)
        finnhub_start_utc = _source_start(["finnhub"], max_days=2, default_days=2)

        alpaca_saved = 0
        finnhub_saved = 0
        rss_saved = 0
        yf_saved = 0
        poll_errors: list[str] = []

        http_client = httpx.Client(
            timeout=30.0,
            follow_redirects=True,
            headers={"User-Agent": "agy-trader/0.1 (news-nlp-daemon)"},
        )
        try:
            # 1. Incremental Alpaca news (1h overlap)
            try:
                alpaca_prov = self._alpaca_news_provider
                if (
                    alpaca_prov is None
                    and self.settings.alpaca_api_key.strip()
                    and self.settings.alpaca_secret_key.strip()
                ):
                    alpaca_prov = AlpacaNewsProvider(
                        api_key=self.settings.alpaca_api_key,
                        secret_key=self.settings.alpaca_secret_key,
                        client=http_client,
                    )
                if alpaca_prov is not None:
                    arts = alpaca_prov.fetch_news(
                        symbols=all_symbols,
                        start=alpaca_start_utc,
                        end=now,
                    )
                    alpaca_saved = self.db.upsert_news_articles(arts)
            except Exception as exc:  # noqa: BLE001
                logger.warning("alpaca_news_poll_failed", error=str(exc))
                poll_errors.append(f"alpaca:{exc}")

            # 2. Finnhub company news (if key set or injected)
            try:
                fh_prov = self._finnhub_news_provider
                fh_symbols = equity_symbols or all_symbols
                if fh_prov is None and self.settings.finnhub_api_key.strip():
                    fh_prov = FinnhubNewsProvider(
                        api_key=self.settings.finnhub_api_key,
                        client=http_client,
                    )
                    if app_cfg.strategy.w_news_sentiment <= 0.0:
                        eq_set = set(equity_symbols)
                        held_eq = [
                            str(p["symbol"]).strip().upper()
                            for p in self.db.get_live_positions()
                            if abs(float(p["qty"])) > 1e-9
                            and str(p["symbol"]).strip().upper() in eq_set
                        ]
                        fh_symbols = (held_eq or equity_symbols)[:25] or all_symbols[:25]
                if fh_prov is not None:
                    fh_arts = fh_prov.fetch_news(
                        symbols=fh_symbols,
                        start=finnhub_start_utc,
                        end=now,
                    )
                    finnhub_saved = self.db.upsert_news_articles(fh_arts)
            except Exception as exc:  # noqa: BLE001
                logger.warning("finnhub_news_poll_failed", error=str(exc))
                poll_errors.append(f"finnhub:{exc}")

            # 3. Forward-only official RSS feeds (Fed/EIA/FDA)
            try:
                if self._rss_collector is not None:
                    params = inspect.signature(self._rss_collector).parameters
                    if "client" in params:
                        rss_arts = self._rss_collector(client=http_client)
                    else:
                        rss_arts = self._rss_collector()
                else:
                    rss_arts = collect_official_rss_feeds(client=http_client)
                rss_saved = self.db.upsert_news_articles(rss_arts)
            except Exception as exc:  # noqa: BLE001
                logger.warning("rss_poll_failed", error=str(exc))
                poll_errors.append(f"rss:{exc}")

            # 4. Forward-only yfinance ETF news
            try:
                yf_fn: Callable[[Sequence[str]], list[NewsArticle]] = (
                    self._yfinance_collector
                    if self._yfinance_collector is not None
                    else collect_yfinance_news
                )
                yf_arts = yf_fn(etf_symbols)
                yf_saved = self.db.upsert_news_articles(yf_arts)
            except Exception as exc:  # noqa: BLE001
                logger.warning("yfinance_news_poll_failed", error=str(exc))
                poll_errors.append(f"yfinance:{exc}")
        finally:
            http_client.close()

        model_name = self._expected_scorer_model()
        scored_count = 0
        if not self._archive_mode or self.db.count_unscored_news(scorer_model=model_name) > 0:
            scorer: SentimentScorer | None = None
            try:
                scorer = self._get_scorer()
                model_name = scorer.model_name
                scored_count = self._score_pending_batches(scorer)
            finally:
                scorer = None
                if self._archive_mode and self._owns_scorer and self._scorer is not None:
                    self._scorer = None
                    release_memory()

        unscored_remaining = self.db.count_unscored_news(scorer_model=model_name)
        if len(poll_errors) < 4:
            self._last_ingest_at = now
        self._last_poll_utc = now.isoformat()

        total_saved = alpaca_saved + finnhub_saved + rss_saved + yf_saved
        hb_status = "healthy" if len(poll_errors) < 4 else "degraded"
        details: dict[str, Any] = {
            "mode": "archive_batch" if self._archive_mode else "active",
            "archive_mode": self._archive_mode,
            "ingest_ran": True,
            "last_poll_utc": self._last_poll_utc,
            "scorer_model": model_name,
            "articles_saved": total_saved,
            "alpaca_saved": alpaca_saved,
            "finnhub_saved": finnhub_saved,
            "rss_saved": rss_saved,
            "yfinance_saved": yf_saved,
            "articles_scored": scored_count,
            "unscored_remaining": unscored_remaining,
            "poll_errors": poll_errors,
        }
        self.write_heartbeat(hb_status, details, now_utc=now)
        release_memory()
        return {"status": hb_status, **details}
