"""Lab class-hour gate: long GPU runs pause during lectures and continue overnight.

Pure standard library so the status tool and the launcher can import it without CUDA,
numpy or any project module. Windows are expressed in the lab's local time zone.
"""
from __future__ import annotations

import argparse
import json
from datetime import date, datetime, time as clock_time, timedelta, timezone
from pathlib import Path
import time as wall_clock

WEEKDAYS = {'monday': 0, 'tuesday': 1, 'wednesday': 2, 'thursday': 3,
            'friday': 4, 'saturday': 5, 'sunday': 6}
DEFAULTS = {'enabled': True, 'timezone': 'Asia/Seoul', 'utc_offset_hours': 9,
            'margin_minutes_before': 15, 'margin_minutes_after': 10,
            'poll_seconds': 30, 'report_seconds': 300, 'maximum_single_pause_hours': 36}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def parse_minutes(text):
    """'12:00' -> 720. Accepts '24:00' only as an end bound."""
    _require(isinstance(text, str) and text.count(':') == 1, f'Expected HH:MM, got {text!r}')
    hour, minute = (int(part) for part in text.split(':'))
    _require(0 <= hour <= 24 and 0 <= minute < 60 and hour * 60 + minute <= 24 * 60, f'Invalid clock time {text!r}')
    return hour * 60 + minute


def format_minutes(value):
    return f'{value // 60:02d}:{value % 60:02d}'


def zone(config):
    """Named zone when tzdata is present; otherwise the configured fixed offset."""
    name = config.get('timezone', DEFAULTS['timezone'])
    try:
        from zoneinfo import ZoneInfo
        return ZoneInfo(name), {'timezone': name, 'source': 'zoneinfo'}
    except Exception:  # missing tzdata on a minimal image must not stop an overnight run
        hours = float(config.get('utc_offset_hours', DEFAULTS['utc_offset_hours']))
        _require(-14 <= hours <= 14, 'Invalid utc_offset_hours')
        return timezone(timedelta(hours=hours)), {'timezone': f'UTC{hours:+g}', 'source': 'fixed_offset',
                                                  'requested': name}


def weekly_windows(config):
    rows = []
    for entry in config.get('blocked_windows', []):
        day = str(entry['weekday']).strip().lower()
        _require(day in WEEKDAYS, f'Unknown weekday {entry["weekday"]!r}')
        start, end = parse_minutes(entry['start']), parse_minutes(entry['end'])
        _require(start < end, f'Window end must follow start: {entry}')
        rows.append({'weekday': WEEKDAYS[day], 'weekday_name': day, 'start': start, 'end': end,
                     'label': entry.get('label') or f'{day} class hours'})
    return rows


def _local(day, minutes_value, tz):
    """Build an aware local timestamp; minute offsets beyond a day roll into the next date."""
    extra, minutes_value = divmod(minutes_value, 24 * 60)
    stamp = datetime.combine(day + timedelta(days=extra),
                             clock_time(minutes_value // 60, minutes_value % 60), tzinfo=tz)
    return stamp


def blocked_spans(config, tz, reference, days=10):
    """Merged absolute [start, end) spans, margins included, around the reference day."""
    before = int(config.get('margin_minutes_before', DEFAULTS['margin_minutes_before']))
    after = int(config.get('margin_minutes_after', DEFAULTS['margin_minutes_after']))
    _require(before >= 0 and after >= 0, 'Schedule margins cannot be negative')
    rows = weekly_windows(config)
    spans = []
    first = reference.astimezone(tz).date() - timedelta(days=2)
    for offset in range(days + 2):
        day = first + timedelta(days=offset)
        for row in rows:
            if day.weekday() != row['weekday']:
                continue
            spans.append((_local(day, row['start'], tz) - timedelta(minutes=before),
                          _local(day, row['end'], tz) + timedelta(minutes=after), row['label']))
    for entry in config.get('blocked_ranges', []):
        start = datetime.fromisoformat(entry['start'])
        end = datetime.fromisoformat(entry['end'])
        _require(start < end, f'Blocked range end must follow start: {entry}')
        start = start.replace(tzinfo=tz) if start.tzinfo is None else start
        end = end.replace(tzinfo=tz) if end.tzinfo is None else end
        spans.append((start, end, entry.get('label') or 'reserved range'))
    spans.sort(key=lambda row: row[0])
    merged = []
    for start, end, label in spans:
        if merged and start <= merged[-1][1]:
            previous = merged[-1]
            labels = previous[2] if label in previous[2] else previous[2] + ' + ' + label
            merged[-1] = (previous[0], max(previous[1], end), labels)
        else:
            merged.append((start, end, label))
    return merged


class ScheduleGate:
    """Blocks the caller while the lab room is in class use, then returns so work resumes."""

    def __init__(self, config=None, log=None, on_state=None, now=None, sleep=None):
        self.config = {**DEFAULTS, **(config or {})}
        self.log = log or (lambda event, **values: None)
        self.on_state = on_state
        self._now = now or (lambda: datetime.now(timezone.utc))
        self._sleep = sleep if sleep is not None else wall_clock.sleep
        self.zone, self.zone_info = zone(self.config)
        self.windows = weekly_windows(self.config)
        hours = sum(row['end'] - row['start'] for row in self.windows) / 60
        _require(not self.config['enabled'] or self.windows or self.config.get('blocked_ranges'),
                 'Schedule gate is enabled without any blocked window')
        _require(hours <= 7 * 20, 'Blocked windows cover nearly the whole week; check the schedule')
        self.paused_seconds = 0.
        self.pauses = []

    def now(self):
        return self._now().astimezone(self.zone)

    def spans(self, reference=None, days=10):
        return blocked_spans(self.config, self.zone, reference or self.now(), days)

    def status(self, reference=None):
        now = reference or self.now()
        result = {'enabled': bool(self.config['enabled']), 'now_local': now.isoformat(),
                  'zone': self.zone_info, 'blocked_now': False, 'label': None,
                  'resume_at_local': None, 'resume_in_seconds': None,
                  'next_block_at_local': None, 'free_seconds': None,
                  'margins_minutes': [self.config['margin_minutes_before'], self.config['margin_minutes_after']]}
        if not self.config['enabled']:
            return result
        for start, end, label in self.spans(now):
            if start <= now < end:
                result.update(blocked_now=True, label=label, resume_at_local=end.isoformat(),
                              resume_in_seconds=(end - now).total_seconds(), free_seconds=0.)
                return result
            if start > now:
                result.update(next_block_at_local=start.isoformat(), label=label,
                              free_seconds=(start - now).total_seconds())
                return result
        return result

    def wait(self, stage='', minimum_free_seconds=0):
        """Return once the room is free, and free long enough for the next unit of work."""
        if not self.config['enabled']:
            return {'paused_seconds': 0., 'pauses': 0}
        limit = self.config['maximum_single_pause_hours'] * 3600
        started = None
        while True:
            state = self.status()
            target, reason = None, None
            if state['blocked_now']:
                target, reason = datetime.fromisoformat(state['resume_at_local']), 'class_hours'
            elif minimum_free_seconds > 0 and state['free_seconds'] is not None \
                    and state['free_seconds'] < minimum_free_seconds:
                upcoming = self.spans(self.now())
                nxt = next(((s, e, l) for s, e, l in upcoming if s > self.now()), None)
                if nxt is not None:
                    target, reason = nxt[1], 'insufficient_free_time'
            if target is None:
                if started is not None:
                    waited = (self.now() - started).total_seconds()
                    self.paused_seconds += waited
                    self.pauses.append({'stage': stage, 'reason': reason or 'class_hours',
                                        'started_local': started.isoformat(), 'seconds': waited})
                    self.log('schedule_resume', stage=stage, paused_seconds=round(waited, 1),
                             total_paused_seconds=round(self.paused_seconds, 1))
                    self._state(None)
                return {'paused_seconds': self.paused_seconds, 'pauses': len(self.pauses)}
            remaining = (target - self.now()).total_seconds()
            _require(remaining <= limit, f'Computed pause of {remaining:.0f}s exceeds maximum_single_pause_hours')
            if started is None:
                started = self.now()
                self.log('schedule_pause_start', stage=stage, reason=reason, label=state['label'],
                         until_local=target.isoformat(), seconds=round(remaining, 1),
                         minimum_free_seconds=minimum_free_seconds)
            self._state({'paused_for': reason, 'stage': stage, 'label': state['label'],
                         'resume_at_local': target.isoformat(), 'resume_in_seconds': round(remaining, 1)})
            waited_in_block = 0.
            while remaining > 0:
                step = min(float(self.config['poll_seconds']), remaining)
                self._sleep(step)
                remaining = (target - self.now()).total_seconds()
                waited_in_block += step
                if waited_in_block >= self.config['report_seconds'] and remaining > 0:
                    waited_in_block = 0.
                    self.log('schedule_pause_progress', stage=stage, resume_in_seconds=round(remaining, 1),
                             until_local=target.isoformat())
                    self._state({'paused_for': reason, 'stage': stage, 'label': state['label'],
                                 'resume_at_local': target.isoformat(), 'resume_in_seconds': round(remaining, 1)})

    def _state(self, value):
        if self.on_state is not None:
            self.on_state(value)

    def report(self):
        return {'configured_windows': [{**row, 'start': format_minutes(row['start']),
                                        'end': format_minutes(row['end'])} for row in self.windows],
                'blocked_ranges': self.config.get('blocked_ranges', []),
                'zone': self.zone_info, 'enabled': bool(self.config['enabled']),
                'margins_minutes': {'before': self.config['margin_minutes_before'],
                                    'after': self.config['margin_minutes_after']},
                'total_paused_seconds': round(self.paused_seconds, 1), 'pauses': self.pauses,
                'upcoming': [{'start_local': s.isoformat(), 'end_local': e.isoformat(),
                              'hours': round((e - s).total_seconds() / 3600, 3), 'label': l}
                             for s, e, l in self.spans() if e > self.now()][:12]}


def pause_point(gate, stage, minimum_free_seconds=0, release=True):
    """Safe point to stop. Cached GPU memory is released first so class work is not blocked."""
    if gate is None:
        return {'paused_seconds': 0., 'pauses': 0}
    state = gate.status()
    free = state.get('free_seconds')
    waiting = bool(state.get('blocked_now')) or (minimum_free_seconds > 0 and free is not None
                                                 and free < minimum_free_seconds)
    if waiting and release:
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # releasing is a courtesy; never fail a run over it
            pass
    return gate.wait(stage, minimum_free_seconds)


def free_intervals(gate, days=7):
    """Complement of the blocked spans, i.e. the usable overnight windows."""
    now = gate.now()
    horizon = now + timedelta(days=days)
    rows, cursor = [], now
    for start, end, _ in gate.spans(now, days=days + 2):
        if end <= cursor:
            continue
        if start >= horizon:
            break
        if start > cursor:
            rows.append((cursor, min(start, horizon)))
        cursor = max(cursor, end)
    if cursor < horizon:
        rows.append((cursor, horizon))
    return [{'start_local': a.isoformat(), 'end_local': b.isoformat(),
             'hours': round((b - a).total_seconds() / 3600, 2)} for a, b in rows if b > a]


def main():
    parser = argparse.ArgumentParser(description='Print the class-hour schedule this run will honour.')
    parser.add_argument('--config', type=Path, default=Path(__file__).resolve().parents[1]
                        / 'configs/lecture_r1_20261202_v1.json')
    parser.add_argument('--days', type=int, default=7)
    args = parser.parse_args()
    document = json.loads(args.config.read_text(encoding='utf-8'))
    gate = ScheduleGate(document.get('schedule', document))
    print(json.dumps({'status': gate.status(), 'report': gate.report(),
                      'free_intervals': free_intervals(gate, args.days)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
