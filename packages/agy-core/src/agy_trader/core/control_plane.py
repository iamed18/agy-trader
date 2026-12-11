from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta

from agy_trader.core.config import LLMQuotaConfig
from agy_trader.core.models import ControlDials, LLMUsageRecord, ensure_utc
from agy_trader.storage.db import StateDB

ALLOWED_RESTART_SERVICES: frozenset[str] = frozenset({"market-data", "news-nlp", "trader"})
MAX_RESTARTS_PER_HOUR = 2


class ControlPlaneError(ValueError):
    """Raised when an Active Ops control plane action violates bounds or rate limits."""


class ControlPlane:
    """Strictly bounded, audited operational control plane for human and Active Ops Agent."""

    def __init__(self, db: StateDB) -> None:
        self.db = db

    def get_dials(self) -> ControlDials:
        return self.db.get_control_dials()

    def set_exposure(
        self,
        multiplier: float,
        *,
        actor: str = "ops",
        reason: str = "",
        now: datetime | None = None,
    ) -> ControlDials:
        clean_reason = reason.strip()
        if not clean_reason:
            raise ControlPlaneError("A non-empty reason is required for all control plane changes")
        now_utc = ensure_utc(now) if now is not None else datetime.now(UTC)

        def _mutator(current: ControlDials) -> ControlDials:
            return current.model_copy(
                update={
                    "exposure_multiplier": multiplier,
                    "updated_by": actor,
                    "reason": clean_reason,
                    "updated_at": now_utc,
                }
            )

        return self.db.mutate_control_dials(_mutator, actor=actor, reason=clean_reason)

    def set_pause(
        self,
        paused: bool,
        *,
        actor: str = "ops",
        reason: str = "",
        now: datetime | None = None,
    ) -> ControlDials:
        clean_reason = reason.strip()
        if not clean_reason:
            raise ControlPlaneError("A non-empty reason is required for all control plane changes")
        now_utc = ensure_utc(now) if now is not None else datetime.now(UTC)

        def _mutator(current: ControlDials) -> ControlDials:
            updates: dict[str, object] = {
                "pause_new_entries": paused,
                "updated_by": actor,
                "reason": clean_reason,
                "updated_at": now_utc,
            }
            if not paused:
                updates["daily_loss_halt_session"] = None
                updates["drawdown_halt_until_session"] = None
            return current.model_copy(update=updates)

        return self.db.mutate_control_dials(_mutator, actor=actor, reason=clean_reason)

    def set_shorting(
        self,
        enabled: bool,
        *,
        actor: str = "ops",
        reason: str = "",
        now: datetime | None = None,
    ) -> ControlDials:
        clean_reason = reason.strip()
        if not clean_reason:
            raise ControlPlaneError("A non-empty reason is required for all control plane changes")
        now_utc = ensure_utc(now) if now is not None else datetime.now(UTC)

        def _mutator(current: ControlDials) -> ControlDials:
            return current.model_copy(
                update={
                    "allow_shorting": enabled,
                    "updated_by": actor,
                    "reason": clean_reason,
                    "updated_at": now_utc,
                }
            )

        return self.db.mutate_control_dials(_mutator, actor=actor, reason=clean_reason)

    def add_blacklist(
        self,
        symbol: str,
        hours: float = 48.0,
        *,
        actor: str = "ops",
        reason: str = "",
        now: datetime | None = None,
    ) -> ControlDials:
        clean_reason = reason.strip()
        if not clean_reason:
            raise ControlPlaneError("A non-empty reason is required for all control plane changes")
        if not math.isfinite(hours) or hours <= 0.0 or hours > 24.0 * 30.0:
            raise ControlPlaneError("Blacklist duration hours must be finite and in (0, 720]")
        cleaned = symbol.strip().upper()
        if not cleaned:
            raise ControlPlaneError("Symbol must not be empty")
        now_utc = ensure_utc(now) if now is not None else datetime.now(UTC)

        def _mutator(current: ControlDials) -> ControlDials:
            new_map = {k: v for k, v in current.blacklisted_symbols.items() if v > now_utc}
            new_map[cleaned] = now_utc + timedelta(hours=hours)
            return current.model_copy(
                update={
                    "blacklisted_symbols": new_map,
                    "updated_by": actor,
                    "reason": clean_reason,
                    "updated_at": now_utc,
                }
            )

        return self.db.mutate_control_dials(_mutator, actor=actor, reason=clean_reason)

    def remove_blacklist(
        self,
        symbol: str,
        *,
        actor: str = "ops",
        reason: str = "",
        now: datetime | None = None,
    ) -> ControlDials:
        clean_reason = reason.strip()
        if not clean_reason:
            raise ControlPlaneError("A non-empty reason is required for all control plane changes")
        cleaned = symbol.strip().upper()
        if not cleaned:
            raise ControlPlaneError("Symbol must not be empty")
        now_utc = ensure_utc(now) if now is not None else datetime.now(UTC)

        def _mutator(current: ControlDials) -> ControlDials:
            new_map = {
                k: v for k, v in current.blacklisted_symbols.items() if k != cleaned and v > now_utc
            }
            return current.model_copy(
                update={
                    "blacklisted_symbols": new_map,
                    "updated_by": actor,
                    "reason": clean_reason,
                    "updated_at": now_utc,
                }
            )

        return self.db.mutate_control_dials(_mutator, actor=actor, reason=clean_reason)

    def set_transient_risk_halts(
        self,
        *,
        pause_new_entries: bool,
        daily_loss_halt_session: str | None = None,
        drawdown_halt_until_session: str | None = None,
        hwm_override_equity: float | None = None,
        hwm_override_at: datetime | None = None,
        actor: str = "risk_kill_switch",
        reason: str = "",
        now: datetime | None = None,
    ) -> ControlDials:
        clean_reason = reason.strip()
        if not clean_reason:
            raise ControlPlaneError("A non-empty reason is required for risk halt updates")
        now_utc = ensure_utc(now) if now is not None else datetime.now(UTC)

        def _mutator(current: ControlDials) -> ControlDials:
            updates: dict[str, object] = {
                "pause_new_entries": pause_new_entries,
                "daily_loss_halt_session": daily_loss_halt_session,
                "drawdown_halt_until_session": drawdown_halt_until_session,
                "updated_by": actor,
                "reason": clean_reason,
                "updated_at": now_utc,
            }
            if hwm_override_equity is not None:
                updates["hwm_override_equity"] = float(hwm_override_equity)
                updates["hwm_override_at"] = (
                    ensure_utc(hwm_override_at) if hwm_override_at is not None else now_utc
                )
            return current.model_copy(update=updates)

        return self.db.mutate_control_dials(_mutator, actor=actor, reason=clean_reason)

    def reset_hwm(
        self,
        *,
        equity: float | None = None,
        unpause: bool = True,
        actor: str = "ops",
        reason: str = "",
        now: datetime | None = None,
    ) -> ControlDials:
        clean_reason = reason.strip()
        if not clean_reason:
            raise ControlPlaneError("A non-empty reason is required for HWM reset")
        now_utc = ensure_utc(now) if now is not None else datetime.now(UTC)
        resolved_equity = equity
        if resolved_equity is None:
            latest = self.db.get_latest_portfolio_snapshot()
            if latest is None or float(latest["equity"]) <= 0.0:
                raise ControlPlaneError(
                    "Cannot reset HWM without explicit --equity when no portfolio snapshot exists"
                )
            resolved_equity = float(latest["equity"])
        if not math.isfinite(resolved_equity) or resolved_equity <= 0.0:
            raise ControlPlaneError(f"Invalid HWM reset equity: {resolved_equity!r}")

        def _mutator(current: ControlDials) -> ControlDials:
            updates: dict[str, object] = {
                "hwm_override_equity": float(resolved_equity),
                "hwm_override_at": now_utc,
                "updated_by": actor,
                "reason": clean_reason,
                "updated_at": now_utc,
            }
            if unpause:
                updates["pause_new_entries"] = False
                updates["daily_loss_halt_session"] = None
                updates["drawdown_halt_until_session"] = None
            return current.model_copy(update=updates)

        return self.db.mutate_control_dials(_mutator, actor=actor, reason=clean_reason)

    def authorize_service_restart(
        self,
        service: str,
        *,
        actor: str = "ops",
        reason: str = "",
        now: datetime | None = None,
    ) -> None:
        """Validate service restart allowlist & enforce max 2 restarts/hour per service."""
        clean_reason = reason.strip()
        if not clean_reason:
            raise ControlPlaneError("A non-empty reason is required for service restarts")
        svc = service.strip().lower()
        if svc not in ALLOWED_RESTART_SERVICES:
            raise ControlPlaneError(
                f"Service {service!r} is not restartable via ops "
                f"(allowed: {sorted(ALLOWED_RESTART_SERVICES)})"
            )
        now_utc = ensure_utc(now) if now is not None else datetime.now(UTC)
        recorded = self.db.try_record_service_restart(
            service=svc,
            max_per_hour=MAX_RESTARTS_PER_HOUR,
            now_utc=now_utc,
            actor=actor,
            reason=clean_reason,
        )
        if not recorded:
            raise ControlPlaneError(
                f"Rate limit exceeded for {svc!r}: max {MAX_RESTARTS_PER_HOUR} restarts/hour"
            )

    def record_llm_usage(self, record: LLMUsageRecord) -> None:
        self.db.log_llm_usage(record)

    def check_llm_budget(
        self,
        quota: LLMQuotaConfig,
        now: datetime | None = None,
    ) -> tuple[bool, dict[str, float]]:
        now_utc = ensure_utc(now) if now is not None else datetime.now(UTC)
        return self.db.check_llm_budget(quota, now_utc)
