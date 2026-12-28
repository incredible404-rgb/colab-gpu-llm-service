"""Tell the person at the terminal, at most once a day, that a newer release of this repository exists.

It only tells: nothing is pulled or changed, since a clone may hold local edits (a model added to MODELS) and
its scripts start paid GPUs. The line goes to stderr, so a command's stdout (often one JSON object an agent
parses) is untouched. COLAB_UPDATE_CHECK=0 turns it off; a copy that is neither installed nor a git clone with
tags stays silent.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
RELEASES = 'https://github.com/incredible404-rgb/colab-gpu-llm-service/releases'
LATEST_URL = RELEASES + '/latest'
STATE = Path.home() / '.config/colab-cli/update-check.json'
EVERY_S = 24 * 3600
TIMEOUT_S = 3


def version_numbers(tag: str) -> tuple[int, ...] | None:
    """'v1.2.3' or '1.2.3' -> (1, 2, 3); None for anything else, a prerelease tag included."""
    parts = tag.strip().removeprefix('v').split('.')
    if len(parts) != 3 or not all(p.isdigit() for p in parts):
        return None
    return tuple(int(p) for p in parts)


def newer_than(tag: str, current: str) -> bool:
    a, b = version_numbers(tag or ''), version_numbers(current or '')
    return a is not None and b is not None and a > b


def installed_version() -> str:
    """The version `uv tool install` put here; '' when this is not such an install."""
    from importlib import metadata
    try:
        dist = metadata.distribution('colab-gpu-llm-service')
    except metadata.PackageNotFoundError:
        return ''
    return dist.version if Path(str(dist.locate_file(''))).resolve() == REPO else ''


def current_tag() -> str:
    """The installed version, or the newest release tag this clone contains; '' when there is neither."""
    import subprocess
    version = installed_version()
    if version:
        return version
    try:
        done = subprocess.run(['git', 'describe', '--tags', '--abbrev=0'], cwd=REPO, capture_output=True,
                              text=True, stdin=subprocess.DEVNULL, timeout=TIMEOUT_S)
    except (OSError, subprocess.SubprocessError):
        return ''
    return done.stdout.strip() if done.returncode == 0 else ''


def latest_tag() -> str:
    """The tag GitHub's /releases/latest redirects to (no API, so no rate limit); '' when it names none."""
    import urllib.error
    import urllib.request

    class _NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *args, **kwargs):
            return None

    opener = urllib.request.build_opener(_NoRedirect)
    try:
        with opener.open(urllib.request.Request(LATEST_URL, method='HEAD'), timeout=TIMEOUT_S) as res:
            location = res.headers.get('Location', '')
    except urllib.error.HTTPError as err:  # the unfollowed 302 arrives here
        with err:
            location = err.headers.get('Location', '') if err.headers else ''
    marker = '/releases/tag/'
    return location.rsplit(marker, 1)[1].strip() if marker in location else ''


def _git_dirs(repo: Path) -> tuple[Path, Path] | None:
    """Return (git_dir, common_dir) for a regular clone or worktree, else None."""
    dot = repo / '.git'
    if dot.is_dir():
        return dot, dot
    if dot.is_file():
        try:
            text = dot.read_text(encoding='utf-8', errors='replace').strip()
        except OSError:
            return None
        if not text.startswith('gitdir:'):
            return None
        git_dir = (repo / text[len('gitdir:'):].strip()).resolve()
        common = git_dir
        common_file = git_dir / 'commondir'
        if common_file.is_file():
            try:
                common = (git_dir / common_file.read_text(encoding='utf-8', errors='replace').strip()).resolve()
            except OSError:
                pass
        return git_dir, common
    return None


def _repo_stamp(repo: Path | None = None) -> str:
    """Cheap stdlib-only stamp of HEAD and tags so fresh caches skip `git describe` while any
    local pull, checkout or tag invalidates the cached current version immediately."""
    dirs = _git_dirs(REPO if repo is None else repo)
    if dirs is None:
        return ''
    git_dir, common_dir = dirs
    try:
        head = (git_dir / 'HEAD').read_text(encoding='utf-8', errors='replace').strip()
    except OSError:
        return ''
    ref_target = ''
    if head.startswith('ref:'):
        ref_file = common_dir / head[len('ref:'):].strip()
        try:
            ref_target = ref_file.read_text(encoding='utf-8', errors='replace').strip()
        except OSError:
            ref_target = ''
    packed = ''
    try:
        st = (common_dir / 'packed-refs').stat()
        packed = f'{st.st_mtime_ns}:{st.st_size}'
    except OSError:
        pass
    tags_dir = common_dir / 'refs' / 'tags'
    tag_sig = ''
    try:
        st_dir = tags_dir.stat()
        entries = []
        for root, _, files in os.walk(tags_dir):
            rel_root = os.path.relpath(root, tags_dir)
            for name in files:
                p = Path(root) / name
                rel = name if rel_root == '.' else f'{rel_root}/{name}'
                try:
                    val = p.read_text(encoding='utf-8', errors='replace').strip()
                    entries.append(f'{rel}={val}')
                except OSError:
                    pass
        entries.sort()
        tag_sig = f'{st_dir.st_mtime_ns}:' + ','.join(entries)
    except OSError:
        pass
    return '|'.join((head, ref_target, packed, tag_sig))


def _read_state() -> dict:
    try:
        state = json.loads(STATE.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}
    return state if isinstance(state, dict) else {}


def _write_state(data: dict) -> None:
    try:
        STATE.parent.mkdir(parents=True, exist_ok=True)
        STATE.write_text(json.dumps(data) + '\n', encoding='utf-8')
    except OSError:
        pass


def message(now: float | None = None) -> str:
    """The line to show, '' when there is nothing to say. Asks GitHub when the last answer is a day old."""
    if os.environ.get('COLAB_UPDATE_CHECK', '').strip().lower() in ('0', 'off', 'false', 'no'):
        return ''
    now = time.time() if now is None else now
    state = _read_state()
    checked_at = float(state.get('checked_at') or 0)
    fresh = checked_at > 0 and (now - checked_at) < EVERY_S
    latest = str(state.get('latest') or '')
    repo_key = str(REPO)
    stamp = _repo_stamp()
    cached_current = (
        state.get('current')
        if fresh and stamp and state.get('repo') == repo_key and state.get('repo_stamp') == stamp
        and isinstance(state.get('current'), str)
        else None
    )
    current = current_tag() if cached_current is None else cached_current
    if version_numbers(current) is None:
        if fresh and stamp and cached_current is None:
            _write_state({'checked_at': checked_at, 'latest': latest,
                          'current': '', 'repo': repo_key, 'repo_stamp': stamp})
        return ''
    if not fresh:
        try:
            latest = latest_tag() or latest
        except (OSError, ValueError):
            pass  # offline: keep the last answer, and do not ask again before tomorrow
        _write_state({'checked_at': now, 'latest': latest,
                      'current': current, 'repo': repo_key, 'repo_stamp': stamp})
    elif cached_current is None and stamp:
        _write_state({'checked_at': checked_at, 'latest': latest,
                      'current': current, 'repo': repo_key, 'repo_stamp': stamp})
    if not newer_than(latest, current):
        return ''
    if installed_version():
        return ('[update] colab-llm %s is out (this is %s). Notes: %s/tag/%s\n'
                '[update] To update, while no machine is running: uv tool upgrade colab-gpu-llm-service'
                % (latest, current, RELEASES, latest))
    return ('[update] colab-gpu-llm-service %s is out (this clone has %s). Notes: %s/tag/%s\n'
            '[update] To update: git -C "%s" pull --ff-only, then python -X utf8 scripts/colab_kernel.py --all'
            % (latest, current, RELEASES, latest, REPO))


def show() -> None:
    """Print the line to stderr. Never raises: a notice must not turn a finished command into a failure."""
    try:
        line = message()
        if line:
            print(line, file=sys.stderr, flush=True)
    except Exception:
        pass
