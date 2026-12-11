from __future__ import annotations

from datetime import UTC, date, datetime, time, timedelta
from functools import lru_cache
from typing import Any, ClassVar
from zoneinfo import ZoneInfo

from pandas.tseries.holiday import (
    AbstractHolidayCalendar,
    GoodFriday,
    Holiday,
    USLaborDay,
    USMartinLutherKingJr,
    USMemorialDay,
    USPresidentsDay,
    USThanksgivingDay,
    nearest_workday,
    sunday_to_monday,
)


class _NYSEHolidayCalendar(AbstractHolidayCalendar):
    rules: ClassVar[list[Any]] = [
        Holiday("NewYearsDay", month=1, day=1, observance=sunday_to_monday),
        USMartinLutherKingJr,
        USPresidentsDay,
        GoodFriday,
        USMemorialDay,
        Holiday("Juneteenth", month=6, day=19, start_date="2022-01-01", observance=nearest_workday),
        Holiday("IndependenceDay", month=7, day=4, observance=nearest_workday),
        USLaborDay,
        USThanksgivingDay,
        Holiday("Christmas", month=12, day=25, observance=nearest_workday),
    ]


_NYSE_CAL = _NYSEHolidayCalendar()

_ADHOC_NYSE_CLOSURES: frozenset[date] = frozenset({
    date(2012, 10, 29),
    date(2012, 10, 30),
    date(2018, 12, 5),
    date(2025, 1, 9),
})


@lru_cache(maxsize=64)
def nyse_holidays_for_year(year: int) -> frozenset[date]:
    """Return cached NYSE market holiday dates for the given calendar year."""
    hols = _NYSE_CAL.holidays(start=f"{year}-01-01", end=f"{year}-12-31")
    adhoc = {d for d in _ADHOC_NYSE_CLOSURES if d.year == year}
    return frozenset(ts.date() for ts in hols) | adhoc


def is_nyse_trading_day(d: date) -> bool:
    """Return True if d is a weekday and not an NYSE holiday."""
    return d.weekday() < 5 and d not in nyse_holidays_for_year(d.year)


_NY_TZ = ZoneInfo("America/New_York")


def nyse_rth_close_et(d: date) -> time:
    """Return NYSE regular-session close time in ET (13:00 on half-days, 16:00 otherwise)."""
    if not is_nyse_trading_day(d):
        return time(16, 0)
    is_day_after_thanksgiving = d.month == 11 and (d - timedelta(days=1)) in nyse_holidays_for_year(d.year)
    is_christmas_eve = d.month == 12 and d.day == 24
    is_july_3 = d.month == 7 and d.day == 3
    if is_day_after_thanksgiving or is_christmas_eve or is_july_3:
        return time(13, 0)
    return time(16, 0)


def nyse_rth_close_cutoff_et(d: date) -> time:
    """Return NYSE regular-session close cutoff time in ET (with 10-minute grace window)."""
    close_t = nyse_rth_close_et(d)
    return (datetime.combine(d, close_t) + timedelta(minutes=10)).time()


def is_nyse_regular_open_at(ts_utc: datetime) -> bool:
    """Return True iff ts_utc falls strictly inside NYSE regular trading hours [09:30, close)."""
    ts = ts_utc if ts_utc.tzinfo is not None else ts_utc.replace(tzinfo=UTC)
    ts_et = ts.astimezone(_NY_TZ)
    d_et = ts_et.date()
    if not is_nyse_trading_day(d_et):
        return False
    return time(9, 30) <= ts_et.time() < nyse_rth_close_et(d_et)


def next_nyse_regular_open_utc(now_utc: datetime) -> datetime:
    """Return the next NYSE regular-session open (09:30 ET) in UTC."""
    ts = now_utc if now_utc.tzinfo is not None else now_utc.replace(tzinfo=UTC)
    ts_et = ts.astimezone(_NY_TZ)
    d_et = ts_et.date()
    if is_nyse_trading_day(d_et) and ts_et.time() < time(9, 30):
        return datetime.combine(d_et, time(9, 30), tzinfo=_NY_TZ).astimezone(UTC)
    probe = d_et + timedelta(days=1)
    while not is_nyse_trading_day(probe):
        probe += timedelta(days=1)
    return datetime.combine(probe, time(9, 30), tzinfo=_NY_TZ).astimezone(UTC)


def latest_completed_nyse_session_date(
    now_utc: datetime,
    *,
    finalized_after_et: time | None = None,
) -> date:
    """Return the most recent NYSE trading date whose RTH close bar is finalized."""
    ts = now_utc if now_utc.tzinfo is not None else now_utc.replace(tzinfo=UTC)
    ts_et = ts.astimezone(_NY_TZ)
    d_et = ts_et.date()
    if is_nyse_trading_day(d_et):
        cutoff = finalized_after_et or (
            datetime.combine(d_et, nyse_rth_close_et(d_et)) + timedelta(minutes=5)
        ).time()
        if ts_et.time() >= cutoff:
            return d_et
    probe = d_et - timedelta(days=1)
    while not is_nyse_trading_day(probe):
        probe -= timedelta(days=1)
    return probe


def is_nyse_rth_timestamp(ts_utc: datetime) -> bool:
    """Return True iff ts_utc falls inside NYSE regular trading hours (with close grace window)."""
    ts = ts_utc if ts_utc.tzinfo is not None else ts_utc.replace(tzinfo=UTC)
    ts_et = ts.astimezone(_NY_TZ)
    d_et = ts_et.date()
    if not is_nyse_trading_day(d_et):
        return False
    return time(9, 30) <= ts_et.time() <= nyse_rth_close_cutoff_et(d_et)


def nyse_trading_days_apart(d1: date, d2: date) -> int:
    """Count NYSE trading sessions strictly separating two dates (symmetric, >= 0).

    For two trading days, consecutive sessions (e.g., Thu & Fri, or Fri & Tue after a
    Monday NYSE holiday) return 1. If an event date falls on a weekend/holiday,
    the immediately preceding and following trading sessions both have distance 0
    (treated conservatively so blackout_days=0 still blocks adjacent sessions).
    """
    if d1 == d2:
        return 0
    lo, hi = (d1, d2) if d1 < d2 else (d2, d1)
    between = 0
    cur = lo + timedelta(days=1)
    while cur < hi:
        if is_nyse_trading_day(cur):
            between += 1
        cur += timedelta(days=1)
    if is_nyse_trading_day(lo) and is_nyse_trading_day(hi):
        return between + 1
    return between


def advance_nyse_trading_days(start_date: date, sessions: int) -> date:
    """Shift start_date forward (or backward if negative) by the given NYSE sessions."""
    if sessions == 0:
        return start_date
    step = 1 if sessions > 0 else -1
    remaining = abs(sessions)
    cur = start_date
    while remaining > 0:
        cur += timedelta(days=step)
        if is_nyse_trading_day(cur):
            remaining -= 1
    return cur
