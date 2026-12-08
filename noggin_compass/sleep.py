"""Sleep from presence in the crib and movement, minute by minute, the way sleep actigraphy works:
a baby lying still for a while is asleep, a restless one is awake.

It cannot tell sleep from lying still with open eyes, and it only sees the crib. Naps in arms or
in a pram are entered by the parents in Telegram and added with with_naps."""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from enum import StrEnum

from .config import SleepConfig
from .head import Side
from .i18n import t
from .report import day_bounds, day_of, fmt_duration

MINUTE = timedelta(minutes=1)
# A pause in the data shorter than this (the program restarted, the camera reconnected) does not
# end a sleep: if the baby woke up meanwhile, the restless minutes after it show that. A longer
# one ends the sleep where the data stopped: we don't know what happened.
MAX_GAP = timedelta(minutes=30)
# Movement data this recent counts as now: older, and nothing is said about whether the baby is
# asleep right now, nor is a sleep shown as going on.
FRESH = timedelta(minutes=2)


class Minute(StrEnum):
    STILL = "still"
    RESTLESS = "restless"
    OUT = "out"  # the baby is not in the crib
    MISSING = "missing"


Span = tuple[datetime, datetime]


@dataclass
class SleepPeriod:
    start: datetime
    end: datetime
    # True if the data ended while the baby was still asleep.
    ongoing: bool = False
    # Entered by the parents, not seen by the camera.
    manual: bool = False
    # A piece of a sleep cut at the start of a day: it began the day before.
    continued: bool = False
    # A piece of a sleep cut at the end of a day: it goes on into the next one.
    goes_on: bool = False
    # The whole sleep a piece was cut from (see cut); None for a whole sleep.
    whole: Span | None = None

    @classmethod
    def nap(cls, start: datetime, end: datetime, ongoing: bool = False) -> SleepPeriod:
        """A sleep outside the crib, as the parents entered it."""
        return cls(start, end, ongoing, manual=True)

    @property
    def seconds(self) -> float:
        return (self.end - self.start).total_seconds()

    @property
    def whole_seconds(self) -> float:
        """How long the whole sleep lasted, this piece of it and the rest."""
        start, end = self.whole or (self.start, self.end)
        return (end - start).total_seconds()

    def cut(self, start: datetime, end: datetime, **flags) -> SleepPeriod:
        """The part of it within [start, end)."""
        whole = self.whole or (self.start, self.end)
        start, end = max(start, self.start), min(end, self.end)
        return SleepPeriod(start, end, self.ongoing and end == self.end, self.manual, whole=whole, **flags)


def _union(spans: list[Span]) -> list[Span]:
    merged: list[Span] = []
    for a, b in sorted(spans):
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    return merged


def _intersect(span: Span, spans: list[Span]) -> list[Span]:
    return [(max(span[0], a), min(span[1], b)) for a, b in spans if min(span[1], b) > max(span[0], a)]


def overlaps(span: Span, periods: list[SleepPeriod]) -> list[Span]:
    """The parts of `span` that fall into the given sleeps."""
    return _intersect(span, [(p.start, p.end) for p in periods])


def shared(periods: list[SleepPeriod]) -> list[Span]:
    """The times when two sleeps overlap: a sleep outside the crib entered for a time the camera
    saw the baby asleep in the crib. One of the two is wrong, and the parents should fix it."""
    spans = []
    for i, p in enumerate(periods):
        spans += overlaps((p.start, p.end), periods[i + 1 :])
    return _union(spans)


def asleep_seconds(periods: list[SleepPeriod]) -> float:
    """Time asleep, the time when sleeps overlap counted once."""
    return sum((b - a).total_seconds() for a, b in _union([(p.start, p.end) for p in periods]))


@dataclass(frozen=True)
class MinuteMotion:
    kind: Minute
    # The share of the minute's frames with movement; None where it was not measured enough.
    moving: float | None = None


def minute_motion(
    samples: list[tuple[datetime, Side, float | None]], cfg: SleepConfig
) -> dict[datetime, MinuteMotion]:
    """Each minute with data, still or restless and how much of it moved: what sleep is told from."""
    buckets: dict[datetime, list[tuple[Side, float | None]]] = defaultdict(list)
    for ts, side, motion in samples:
        buckets[ts.replace(second=0, microsecond=0)].append((side, motion))
    minutes = {}
    for minute, rows in buckets.items():
        if 2 * sum(side == Side.ABSENT for side, _ in rows) > len(rows):
            minutes[minute] = MinuteMotion(Minute.OUT)
            continue
        motions = [m for _, m in rows if m is not None]
        if len(motions) < cfg.min_frames:
            minutes[minute] = MinuteMotion(Minute.MISSING)
            continue
        moving = sum(m >= cfg.frame_motion for m in motions) / len(motions)
        minutes[minute] = MinuteMotion(Minute.RESTLESS if moving >= cfg.restless_share else Minute.STILL, moving)
    return minutes


def classify_minutes(
    samples: list[tuple[datetime, Side, float | None]], cfg: SleepConfig
) -> dict[datetime, Minute]:
    return {minute: motion.kind for minute, motion in minute_motion(samples, cfg).items()}


def _short_absences_still(minutes: dict[datetime, Minute], out_minutes: int) -> dict[datetime, Minute]:
    """Out-of-crib minutes in a run shorter than out_minutes, with the baby seen again after it,
    become still. In daylight the network loses a still baby in a sleep sack for a minute or two,
    while a baby taken out stays out much longer."""
    order = [m for m in sorted(minutes) if minutes[m] != Minute.MISSING]
    result = dict(minutes)
    i = 0
    while i < len(order):
        if minutes[order[i]] != Minute.OUT:
            i += 1
            continue
        j = i
        while j + 1 < len(order) and minutes[order[j + 1]] == Minute.OUT:
            j += 1
        seen_again = j + 1 < len(order)
        if seen_again and order[j] - order[i] < (out_minutes - 1) * MINUTE:
            for m in order[i : j + 1]:
                result[m] = Minute.STILL
        i = j + 1
    return result


def find_sleep(samples: list[tuple[datetime, Side, float | None]], cfg: SleepConfig) -> list[SleepPeriod]:
    """Asleep after fall_asleep_minutes still minutes within fall_asleep_window_minutes, dated to
    the first of them. Awake after wake_minutes restless minutes within wake_window_minutes, dated
    to the first restless one, or when the baby has been out of the crib for out_minutes. Twitches,
    head turns and waving arms during sleep do not wake it."""
    minutes = _short_absences_still(classify_minutes(samples, cfg), cfg.out_minutes)
    periods: list[SleepPeriod] = []
    asleep: datetime | None = None
    recent: deque[tuple[datetime, bool]] = deque()  # (minute, still) within the fall-asleep window
    restless: deque[datetime] = deque()
    last: datetime | None = None  # last minute with data

    def wake(at: datetime, ongoing: bool = False) -> None:
        nonlocal asleep
        if asleep is not None and at > asleep:
            periods.append(SleepPeriod(asleep, at, ongoing))
        asleep = None
        restless.clear()
        # The still minutes before waking belong to the sleep that just ended: counted again,
        # they could date the next sleep before this wake and merge the two into one.
        recent.clear()

    for minute in sorted(minutes):
        kind = minutes[minute]
        if kind == Minute.MISSING:
            continue
        if last is not None and minute - last > MAX_GAP:
            wake(last + MINUTE)
            recent.clear()
        last = minute
        if kind == Minute.OUT:
            wake(minute)
            recent.clear()
            continue
        recent.append((minute, kind == Minute.STILL))
        while recent[0][0] <= minute - cfg.fall_asleep_window_minutes * MINUTE:
            recent.popleft()
        if asleep is None:
            if kind == Minute.STILL and sum(still for _, still in recent) >= cfg.fall_asleep_minutes:
                asleep = next(m for m, still in recent if still)
        elif kind == Minute.RESTLESS:
            restless.append(minute)
            while restless[0] <= minute - cfg.wake_window_minutes * MINUTE:
                restless.popleft()
            if len(restless) >= cfg.wake_minutes:
                wake(restless[0])
    if last is not None:
        wake(last + MINUTE, ongoing=True)
    return periods


def split_by_day(periods: list[SleepPeriod], day_start: time) -> dict[date, list[SleepPeriod]]:
    """Each sleep cut at the day boundaries: a night from 23:00 to 07:00 is an hour in the first
    day and 7 hours in the second. The pieces say they were cut, so a day counts the time it holds
    and the falling asleep only where it happened."""
    days: dict[date, list[SleepPeriod]] = defaultdict(list)
    for period in periods:
        start = period.start
        while start < period.end:
            day = day_of(start, day_start)
            end = min(period.end, day_bounds(day, day_start)[1])
            days[day].append(period.cut(start, end, continued=start > period.start, goes_on=end < period.end))
            start = end
    return dict(days)


@dataclass
class SleepDay:
    """A day's sleep: the pieces of the sleeps that fall into it (see split_by_day)."""

    day: date
    periods: list[SleepPeriod]

    @property
    def total(self) -> float:
        """Time asleep within the day, overlaps counted once."""
        return asleep_seconds(self.periods)

    @property
    def count(self) -> int:
        """Times the baby fell asleep that day: a sleep from the night before is not one of them."""
        return sum(not p.continued for p in self.periods)

    @property
    def longest(self) -> float:
        return longest_sleep(self.periods)


def longest_sleep(periods: list[SleepPeriod]) -> float:
    """The longest sleep, whole: a night across midnight or across the start of a window counts
    from falling asleep to waking up, not only its piece."""
    return max((p.whole_seconds for p in periods), default=0.0)


def within(periods: list[SleepPeriod], since: datetime) -> list[SleepPeriod]:
    """What of each period falls after `since`: for the total of a window, so a sleep that began
    before it counts only its part inside."""
    return [p.cut(since, p.end) for p in periods if p.end > since]


def with_naps(periods: list[SleepPeriod], naps: list[SleepPeriod]) -> list[SleepPeriod]:
    """Sleep the camera found plus the naps the parents entered, in time order. A nap and a
    sleep in the crib stay two sleeps even when they touch or overlap: the baby woke up when it
    was taken out or put in. Naps that touch or overlap each other (both parents entered it) are
    one."""
    merged: list[SleepPeriod] = []
    for p in sorted(naps, key=lambda p: p.start):
        last = merged[-1] if merged else None
        if last is not None and p.start <= last.end:
            ongoing = p.ongoing if p.end >= last.end else last.ongoing
            merged[-1] = SleepPeriod.nap(last.start, max(last.end, p.end), ongoing)
        else:
            merged.append(p)
    return sorted(list(periods) + merged, key=lambda p: (p.start, p.end))


def all_sleep(
    samples: list[tuple[datetime, Side, float | None]], cfg: SleepConfig, naps: list[SleepPeriod] = ()
) -> list[SleepPeriod]:
    """The sleep the camera found and the naps the parents entered, as every report shows it."""
    return with_naps(find_sleep(samples, cfg), naps)


def sleep_days(
    samples: list[tuple[datetime, Side, float | None]],
    cfg: SleepConfig,
    day_start: time,
    naps: list[SleepPeriod] = (),
) -> list[SleepDay]:
    days = split_by_day(all_sleep(samples, cfg, naps), day_start)
    return [SleepDay(day, periods) for day, periods in sorted(days.items())]


def spans_text(spans: list[Span]) -> str:
    return ", ".join(f"{a:%H:%M}-{b:%H:%M}" for a, b in spans)


def period_lines(periods: list[SleepPeriod], now: datetime | None = None) -> list[str]:
    now = now or datetime.now()
    both = shared(periods)
    lines = []
    for p in periods:
        line = t(
            # A sleep cut off by the end of old data is not "now".
            "sleep.ongoing" if p.ongoing and now - p.end <= FRESH else "sleep.period",
            start=f"{p.start:%H:%M}",
            end=f"{p.end:%H:%M}",
            duration=fmt_duration(p.seconds),
        )
        if p.manual:
            line = t("sleep.manual", line=line)
        if spans := _intersect((p.start, p.end), both):
            line = t("sleep.overlap", line=line, spans=spans_text(spans))
        if p.continued:
            line = t("sleep.continued", line=line)
        if p.goes_on:
            line = t("sleep.goes_on", line=line)
        lines.append(line)
    return lines


def no_sleep_text(samples: list[tuple[datetime, Side, float | None]]) -> str:
    """Why there is no sleep: none yet, or no movement data to tell it from."""
    has_motion = any(m is not None for _, _, m in samples)
    return t("sleep.none_yet") if has_motion else t("sleep.none")


def render_sleep(
    days: list[SleepDay], day_start: time, detail_days: int = 1, samples: list | None = None
) -> str:
    if not days:
        return no_sleep_text(samples or [])
    weekdays = t("weekdays").split(",")
    out = [t("sleep.title_midnight") if day_start == time(0, 0) else t("sleep.title", start=f"{day_start:%H:%M}")]
    for d in days:
        out.append(
            f"{d.day:%d.%m} ({weekdays[d.day.weekday()]})  "
            + t("sleep.day", total=fmt_duration(d.total), count=d.count, longest=fmt_duration(d.longest))
        )
    for d in days[-detail_days:] if detail_days else []:
        out += ["", t("sleep.day_title", date=f"{d.day:%d.%m.%Y}")]
        out += [f"  {line}" for line in period_lines(d.periods)]
    return "\n".join(out)


def sleep_state(
    samples: list[tuple[datetime, Side, float | None]], cfg: SleepConfig, now: datetime
) -> tuple[bool | None, SleepPeriod | None]:
    """(asleep, current sleep) at `now`; (None, None) when there is no recent movement data.
    Recent means a minute that could be classified: a baby in the crib whom the pose model lost
    gives a few movement values a minute at best, which says nothing about sleep."""
    known = [m for m, kind in classify_minutes(samples, cfg).items() if kind != Minute.MISSING]
    if not known or now - (max(known) + MINUTE) > FRESH:
        return None, None
    periods = find_sleep(samples, cfg)
    if periods and periods[-1].ongoing and now - periods[-1].end <= FRESH:
        return True, periods[-1]
    return False, None


# How far back sleep is looked for, to see a sleep that began before the period asked about.
SLEEP_LOOKBACK = timedelta(hours=12)


def sleep_line(samples: list[tuple[datetime, Side, float | None]], cfg: SleepConfig, now: datetime) -> str | None:
    """"Asleep for ..., since ..." or "Not asleep", as /now and the picture show it; None without
    recent movement data."""
    asleep, period = sleep_state(samples, cfg, now)
    if asleep:
        return t("bot.now_asleep", duration=fmt_duration(period.seconds), since=f"{period.start:%H:%M}")
    return None if asleep is None else t("bot.now_awake")
