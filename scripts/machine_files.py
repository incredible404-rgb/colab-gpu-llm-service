"""What this PC notes down about a Colab machine: how long it is to be kept, whether a model is being loaded onto it,
and what it has used.

One small file for each fact and machine under ~/.config/colab-llm (or $COLAB_LLM_HOME), so that the command and
the keep-alive process never write the same one. Nothing here talks to Colab.
"""
from __future__ import annotations

import contextlib
import json
import os
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path

DEFAULT_IDLE_MIN = 45
LONGEST_S = 24 * 3600  # as long as the keep-alive process looks after a machine


def home() -> Path:
    return Path(os.environ.get('COLAB_LLM_HOME') or Path.home() / '.config/colab-llm')


def write_json(path: Path, data) -> None:
    """Whoever reads the file meanwhile gets the old one or the new one, never a part."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name('%s.%d.tmp' % (path.name, os.getpid()))
    try:
        tmp.write_text(json.dumps(data, ensure_ascii=False), encoding='utf-8', newline='\n')
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def read_json(path: Path):
    """The content; None when there is no such file. ValueError when it cannot be read as JSON."""
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except FileNotFoundError:
        return None


def _file(kind: str, endpoint: str) -> Path:
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{0,120}', endpoint):
        raise ValueError('not a machine id: %r' % endpoint)
    return home() / kind / (endpoint + '.json')


# ─── How long a machine is kept ──────────────────────────────────────────────

@dataclass(frozen=True)
class Idle:
    """Released after this many minutes without use."""
    minutes: float = DEFAULT_IDLE_MIN


@dataclass(frozen=True)
class Until:
    """Released at this time (time.time()), used or not."""
    at: float


@dataclass(frozen=True)
class Hold:
    """Released only by hand, or by Colab's own limit."""


Keep = Idle | Until | Hold
_KINDS = {'idle': Idle, 'until': Until, 'hold': Hold}


def keep_to_json(keep: Keep) -> dict:
    return {'mode': next(k for k, cls in _KINDS.items() if isinstance(keep, cls)), **asdict(keep)}


def keep_from_json(data) -> Keep:
    if not isinstance(data, dict) or data.get('mode') not in _KINDS:
        raise ValueError('keep mode must be one of %s' % ', '.join(_KINDS))
    fields = {k: v for k, v in data.items() if k != 'mode'}
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in fields.values()):
        raise ValueError('keep values must be numbers')
    return _KINDS[data['mode']](**fields)


def save_keep(endpoint: str, keep: Keep) -> None:
    write_json(_file('keep', endpoint), keep_to_json(keep))


def load_keep(endpoint: str) -> Keep | None:
    """The choice made for this machine, None when there is none."""
    data = read_json(_file('keep', endpoint))
    return None if data is None else keep_from_json(data)


def parse_span(text: str) -> float:
    """Seconds in '90m', '3h', '1h30m' or '2d'; a bare number is minutes."""
    text = text.strip().lower()
    if re.fullmatch(r'\d+(\.\d+)?', text):
        return float(text) * 60
    parts = re.fullmatch(r'(?:(\d+(?:\.\d+)?)d)?(?:(\d+(?:\.\d+)?)h)?(?:(\d+(?:\.\d+)?)m)?', text)
    if not text or not parts:
        raise ValueError('write a time as 90m, 3h, 1h30m or 2d, not %r' % text)
    return sum(float(n) * unit for n, unit in zip(parts.groups(), (86400, 3600, 60)) if n)


# ─── Loading a model ─────────────────────────────────────────────────────────

LOADING_AT_MOST_S = 3700  # a little more than `up` waits for a model


@contextlib.contextmanager
def loading(endpoint: str):
    """Around a load: meanwhile the machine is in use, though its server says nothing or still idles with the old model."""
    write_json(_file('loading', endpoint), {'pid': os.getpid(), 'since': time.time()})
    try:
        yield
    finally:
        _file('loading', endpoint).unlink(missing_ok=True)


def is_loading(endpoint: str, pid_alive) -> bool:
    """Not so when the process that loads was killed, or takes longer than it can."""
    data = read_json(_file('loading', endpoint))
    return data is not None and time.time() - data['since'] < LOADING_AT_MOST_S and pid_alive(data['pid'])


# ─── What a machine has used ─────────────────────────────────────────────────

@dataclass
class Use:
    """Compute units are the official rate summed over the time seen; the balance itself lags by minutes."""
    endpoint: str
    gpu: str
    started: float
    seen: float
    units: float = 0.0
    models: tuple[str, ...] = ()

    def add(self, now: float, rate: float, model: str | None) -> None:
        self.units += max(0.0, now - self.seen) / 3600 * rate
        self.seen = now
        if model and model not in self.models:
            self.models = (*self.models, model)


def load_use(endpoint: str) -> Use | None:
    data = read_json(_file('use', endpoint))
    return None if data is None else Use(**{**data, 'models': tuple(data['models'])})


def save_use(use: Use) -> None:
    write_json(_file('use', use.endpoint), asdict(use))


def all_uses() -> list[Use]:
    """Every machine this PC kept, the latest first."""
    found = [load_use(p.stem) for p in (home() / 'use').glob('*.json')]
    return sorted((u for u in found if u), key=lambda u: u.started, reverse=True)


def forget_old(days: int = 90) -> None:
    """Drop what was noted about machines gone for that long."""
    limit = time.time() - days * 86400
    for kind in ('keep', 'loading', 'use'):
        for path in (home() / kind).glob('*.json'):
            if path.stat().st_mtime < limit:
                path.unlink(missing_ok=True)
