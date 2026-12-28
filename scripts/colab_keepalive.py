"""Kernel heartbeat + TFE keep-alive + idle guard for one Colab CLI session.

Started detached by colab_cli.py (Windows: pythonw + DETACHED_PROCESS |
CREATE_NEW_PROCESS_GROUP | CREATE_BREAKAWAY_FROM_JOB, or a one-shot schtasks
task if the parent job forbids breakaway):

  <uv-tool>/Scripts/pythonw.exe colab_keepalive.py <session> <idle_min> [spawn]

Why: google-colab-cli (0.7.5 through 0.8.0) starts no keep-alive daemon (`colab new` only
assigns), and a CLI runtime (T4 and G4 alike) is pruned 21-35 minutes after
creation. What keeps it: a short kernel execution every 30 s (`colab exec`,
the pattern Wakeloom's local mode uses). The daemon runs that execution itself
(InProcessBeat) the way `colab exec` does - a fresh kernel websocket through
the runtime proxy, one execute_request, the socket closed with the kernel kept -
so Colab sees the same traffic without a CLI process (about 1 s of imports)
starting every 30 s; any in-process failure falls back to `colab exec`. The TFE ping and llama-server
traffic alone do not; neither does one long-running cell. A 2026-11-07 T4
A/B: control pruned at 21 min, the 30 s exec arm lived the full soak. The old
RuntimeService KeepAliveAssignment RPC now answers 403 USER_PROJECT_DENIED.

The TFE ping is kept (cheap, harmless) the way the browser and colab-vscode do:

  GET https://colab.research.google.com/tun/m/<endpoint>/keep-alive/
  header X-Colab-Tunnel: Google
  Authorization: the same user bearer token as /tun/m/assign

The VM often never answers that path. ReadTimeout means TFE already recorded
LastActiveTime and is success. A real HTTP 4xx is failure; two in a row means
the assignment is gone and this process exits. The endpoint and the runtime
proxy token (about 1 h) are refreshed from GET /tun/m/assignments each cycle.
OAuth access tokens are refreshed and saved to the colab CLI's OS keyring entry.

When the machine is released is the choice on file for it (machine_files: unused for so many minutes, at a set
time, or by hand only), read again every minute; the idle minutes given on the command line are for a machine
without one. Use is what the server's /slots shows: a request in progress, a token counter that moved, a new
request stamp; Strata's /v1/status where its /slots carries no stamp. The beat reads them inside the VM; the way
over the tailnet is taken only when a beat brings nothing. While a model is being loaded onto it the
machine counts as used. Until the server first answers, the idle minutes run from the start.

Colab-yoga, when installed, serves the same runtime. The beat therefore also reads its status at
http://127.0.0.1:7860/health inside the VM (2 s limit, failure ignored). A model download or VRAM load in
progress, or an idle countdown that went up since the last reading (someone pressed "extend"), counts as use.

This process also serves the local address (colab_forward) and notes what the machine has used.

Settings come from secrets_config.load_config, the loader `start` uses; none of them is required.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import requests

import colab_account
import colab_forward
import colab_path
import colab_service
import machine_files
import secrets_config
from colab_path import find_colab

FOUR_XX_LIMIT = 2
PING_INTERVAL_S = 60
RATE_INTERVAL_S = 300
BEAT_INTERVAL_S = 30
BEAT_TIMEOUT_S = 60
BEAT_FAIL_LOG_EVERY = 10
# One short execution. Everything lives inside a function so the kernel's globals (the notebook cell shares
# them) gain only the name _keepalive_beat. The Colab-yoga read never raises and is capped at 2 s per step.
# KEY is the notebook cell's own variable: a server that was given a key wants it for /slots.
BEAT_CODE = '''\
def _keepalive_beat():
    import json, time, urllib.request
    with open('/content/.keepalive_beat', 'w') as f:
        f.write(str(time.time()))
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    def get(url):
        headers = {'Authorization': 'Bearer ' + str(globals().get('KEY') or 'local')}
        return json.load(opener.open(urllib.request.Request(url, headers=headers), timeout=2))
    try:
        data = get('http://127.0.0.1:7860/health')
        print('YOGA_STATUS ' + json.dumps({k: data.get(k) for k in ('idle_remaining_seconds', 'is_downloading', 'is_loading_vram')}))
    except Exception:
        pass
    llm = {}
    for name, path in (('health', '/health'), ('models', '/v1/models'), ('slots', '/slots'), ('status', '/v1/status')):
        try:
            llm[name] = get('http://127.0.0.1:8081' + path)
        except Exception:
            if name == 'health':
                break
    if llm:
        slots = llm.get('slots')
        if isinstance(slots, dict):
            slots = slots.get('slots') or slots.get('data')
        keys = ('is_processing', 'n_past', 'n_decoded', 'n_prompt_tokens', 'id_task', 'last_request_time', 't_last_used', 'last_used')
        print('LLM_STATUS ' + json.dumps({
            'loaded': (llm['health'] or {}).get('loaded') is not False,
            'model': next((m.get('id') for m in (llm.get('models') or {}).get('data') or []), None),
            'slots': None if slots is None else [{k: s[k] for k in keys if k in s} for s in slots],
            'activity': (llm.get('status') or {}).get('activity')}))
_keepalive_beat()
'''
YOGA_PREFIX = 'YOGA_STATUS '
LLM_PREFIX = 'LLM_STATUS '
YOGA_RESET_SLACK_S = 2  # the countdown only falls between readings; more than this above the last one is a reset
CREATE_NO_WINDOW = 0x08000000
MAX_HOURS = 24
LOG_MAX_BYTES = 256 * 1024
PING_TIMEOUT_S = 10
SLOT_TOKEN_KEYS = ('n_past', 'n_decoded', 'n_prompt_tokens')
SLOT_TIME_KEYS = ('id_task', 'last_request_time', 't_last_used', 'last_used')


def _needs_strata_status(slots) -> bool:
    """True when /slots matches Strata's shape (n_prompt_tokens present, no n_past / id_task)."""
    return bool(slots) and all(
        isinstance(s, dict) and 'n_prompt_tokens' in s and 'n_past' not in s and 'id_task' not in s
        for s in slots
    )


def status_activity_stamps(status) -> tuple[bool, tuple[str, ...]]:
    """Extract activity (in_flight, stamps) from Strata's GET /v1/status payload."""
    if not isinstance(status, dict):
        return False, ()
    act = status.get('activity')
    if not isinstance(act, dict):
        return False, ()
    in_flight = bool((act.get('in_flight') or 0) > 0)
    stamps = []
    if isinstance(act.get('requests'), (int, float)):
        stamps.append('req:' + str(int(act['requests'])))
    if act.get('last_request_at') not in (None, ''):
        stamps.append('at:' + str(act['last_request_at']))
    return in_flight, tuple(stamps)


def keep_alive_url(domain: str, endpoint: str) -> str:
    return '%s/tun/m/%s/keep-alive/' % (domain.rstrip('/'), endpoint)


def schtasks_task_name(session: str) -> str:
    safe = re.sub(r'[^A-Za-z0-9_-]', '-', session)[:40]
    return 'ColabKeepalive-' + safe


def delete_schtask(session: str) -> None:
    """Drop the one-shot launcher task. Safe while this process is still running."""
    if os.name != 'nt':
        return
    subprocess.run(
        ['schtasks', '/Delete', '/F', '/TN', schtasks_task_name(session)],
        capture_output=True)


def classify_ping(status_code, exc) -> str:
    """'ok' | 'http_4xx' | 'transient'. ReadTimeout is ok: TFE counts the hit before the VM answers."""
    if isinstance(exc, requests.exceptions.ReadTimeout):
        return 'ok'
    if exc is not None and not isinstance(exc, requests.exceptions.ConnectTimeout):
        if 'Read timed out' in str(exc):
            return 'ok'
    if exc is not None and status_code is None:
        return 'transient'
    if status_code is None or 200 <= status_code < 400:
        return 'ok'
    if 400 <= status_code < 500:
        return 'http_4xx'
    return 'transient'


def slots_fingerprint(slots) -> tuple:
    busy = False
    tokens = 0
    stamps = []
    for slot in slots or []:
        if not isinstance(slot, dict):
            continue
        if slot.get('is_processing'):
            busy = True
        for key in SLOT_TOKEN_KEYS:
            value = slot.get(key)
            if isinstance(value, (int, float)):
                tokens += int(value)
                break
        for key in SLOT_TIME_KEYS:
            value = slot.get(key)
            if value not in (None, ''):
                stamps.append(str(value))
    return busy, tokens, tuple(stamps)


def inference_active(slots, prev, status=None) -> tuple:
    """Whether this /slots (and optional Strata /v1/status) sample is a new or ongoing request.

    The first successful sample counts as activity so the idle clock starts
    when the server appears, not when the daemon started. After that, busy,
    a token-counter change, or a changed request stamp resets it.
    """
    busy, tokens, stamps = slots_fingerprint(slots)
    if not stamps and status is not None:
        st_busy, st_stamps = status_activity_stamps(status)
        busy = busy or st_busy
        stamps = st_stamps
    fp = (busy, tokens, stamps)
    if prev is None:
        return True, fp
    if busy or tokens != prev[1] or stamps != prev[2]:
        return True, fp
    return False, fp


def parse_beat(text, prefix: str) -> dict | None:
    """One reading from a beat's printed output (a str, or a list of nbformat outputs); None when absent."""
    if isinstance(text, (list, tuple)):
        chunks = []
        for out in text:
            if isinstance(out, dict) and out.get('output_type') == 'stream':
                part = out.get('text', '')
                chunks.append(''.join(part) if isinstance(part, list) else str(part))
        text = ''.join(chunks)
    for line in str(text or '').splitlines():
        if line.startswith(prefix):
            try:
                data = json.loads(line[len(prefix):])
            except ValueError:
                return None
            return data if isinstance(data, dict) else None
    return None


def parse_yoga_status(text) -> dict | None:
    return parse_beat(text, YOGA_PREFIX)


def yoga_activity(status, prev_remaining) -> tuple:
    """(active, remaining) for one Colab-yoga reading.

    Active while it downloads or loads a model, or when its idle countdown is higher than at the previous
    reading (reset by /api/touch or a new idle setting). No reading (Colab-yoga not running) is never activity
    and forgets the previous countdown. -1 means its idle release is off: no countdown to compare.
    """
    if not isinstance(status, dict):
        return False, None
    remaining = status.get('idle_remaining_seconds')
    if isinstance(remaining, bool) or not isinstance(remaining, (int, float)):
        remaining = None
    busy = bool(status.get('is_downloading') or status.get('is_loading_vram'))
    reset = (remaining is not None and remaining >= 0 and prev_remaining is not None and prev_remaining >= 0
             and remaining > prev_remaining + YOGA_RESET_SLACK_S)
    return busy or reset, remaining


def rotate_log(path: Path, max_bytes: int = LOG_MAX_BYTES) -> bool:
    """Bound the log: past max_bytes it becomes <name>.1 (replacing the previous .1) and a new log starts.

    The log is appended across runs of the same session name and was never trimmed. Best effort: a reader
    holding the file open on Windows makes os.replace fail, and that is not worth stopping the daemon for.
    """
    try:
        if path.stat().st_size <= max_bytes:
            return False
        os.replace(path, path.with_name(path.name + '.1'))
    except OSError:
        return False
    return True


def _paths(session: str):
    cfg = Path.home() / '.config/colab-cli'
    return cfg, cfg / ('keepalive-%s.json' % session), cfg / ('keepalive-%s.log' % session)


def _import_colab():
    colab_path.prefer_official_package()
    from colab_cli.client import ColabRequestError
    from colab_cli.common import State, _apply_proxy_info
    from colab_cli.utils import get_status_code
    return ColabRequestError, State, _apply_proxy_info, get_status_code


def persist_creds(creds, log) -> None:
    """Save refreshed credentials where the colab CLI reads them: its OS keyring entry
    (Windows Credential Manager, macOS Keychain; colab-cli 0.7.6 and later), the same entry
    Colab-yoga's bridge uses. Nothing is written to disk. A failed save is logged and the
    daemon goes on: the refreshed credentials already work in this process, and an older
    CLI without keyring support must not take the heartbeat down."""
    try:
        import keyring
        from colab_cli.auth import KEYRING_SERVICE_NAME, KEYRING_USERNAME
        keyring.set_password(KEYRING_SERVICE_NAME, KEYRING_USERNAME, creds.to_json())
    except Exception as err:
        log('oauth token refreshed but not saved (%s); colab-cli older than 0.7.6?' % type(err).__name__)


def refresh_oauth(client, log) -> None:
    """Refresh an expired access token and persist it where the CLI reads it."""
    creds = getattr(client.session, 'credentials', None)
    if creds is None or not getattr(creds, 'refresh_token', None):
        return
    if not getattr(creds, 'expired', False):
        return
    from google.auth.transport.requests import Request
    creds.refresh(Request())
    persist_creds(creds, log)
    log('oauth access token refreshed')


def force_refresh_oauth(client, log) -> bool:
    creds = getattr(client.session, 'credentials', None)
    if creds is None or not getattr(creds, 'refresh_token', None):
        return False
    from google.auth.transport.requests import Request
    creds.refresh(Request())
    persist_creds(creds, log)
    log('oauth access token force-refreshed after 401')
    return True


def ping_endpoint(client, endpoint, ColabRequestError, get_status_code) -> tuple:
    """Return (kind, detail) for one TFE keep-alive GET.

    Detail is read_timeout or http_<status>. The bearer token is the CLI session's.
    ColabRequestError / get_status_code stay in the signature so callers and tests
    can pass the CLI helpers; a direct GET is used so a 4xx is a status, not an exception.
    """
    del ColabRequestError, get_status_code
    url = keep_alive_url(client.colab_domain, endpoint)
    headers = {
        'X-Colab-Tunnel': 'Google',
        'Accept': 'application/json',
        'X-Colab-Client-Agent': 'colab-cli',
    }
    try:
        response = client.session.get(url, headers=headers, params={'authuser': '0'}, timeout=PING_TIMEOUT_S)
    except requests.exceptions.ReadTimeout:
        return 'ok', 'read_timeout'
    except Exception as err:
        status = getattr(getattr(err, 'response', None), 'status_code', None)
        return classify_ping(status, None if status is not None else err), (
            'http_%s' % status if status is not None else type(err).__name__)
    return classify_ping(response.status_code, None), 'http_%s' % response.status_code


def beat_argv(session: str, path: str) -> list[str]:
    return [find_colab(), 'exec', '-s', session, '-f', path, '--timeout', str(BEAT_TIMEOUT_S)]


def kernel_beat(session: str, path: str) -> tuple:
    """One short kernel execution via `colab exec`. Returns (ok, detail, stdout text).

    No console window from pythonw. The text carries the YOGA_STATUS line when Colab-yoga answered.
    """
    try:
        r = subprocess.run(beat_argv(session, path), capture_output=True, timeout=BEAT_TIMEOUT_S + 30,
                           stdin=subprocess.DEVNULL,
                           creationflags=CREATE_NO_WINDOW if os.name == 'nt' else 0,
                           env={**os.environ, 'PYTHONIOENCODING': 'utf-8'})
    except subprocess.TimeoutExpired:
        return False, 'timeout', ''
    except OSError as err:  # colab missing or not runnable: a failed beat, never a dead daemon
        return False, 'exec %s: %s' % (type(err).__name__, str(err)[:120]), ''
    text = (r.stdout or b'').decode('utf-8', 'replace')
    if r.returncode == 0:
        return True, 'rc0', text
    tail = (r.stdout or b'') + (r.stderr or b'')
    return False, 'rc%d %s' % (r.returncode, tail.decode('utf-8', 'replace').strip()[-160:]), text


class InProcessBeat:
    """The kernel beat run from this process, exactly as `colab exec` runs one.

    Each beat loads the session through the CLI's State (which refreshes the runtime
    proxy token near expiry, as `colab exec` does), opens a new ColabRuntime on the
    stored kernel, executes BEAT_CODE and closes the socket without shutting the
    kernel down. A socket per beat, rather than one kept open, is deliberate: one
    long-lived execution did not keep a runtime (2026-11-07 A/B), so the beat keeps
    the CLI's connect-execute-close shape and drops only the process start.

    A beat runs on a worker thread under the hard limit the subprocess had; a hung one
    is abandoned and counts as a failure. A failed beat is retried at once with
    `colab exec`, and after FALLBACK_AFTER failures in a row beats stay on `colab exec`
    for FALLBACK_BEATS beats before in-process is tried again.
    COLAB_KEEPALIVE_BEAT=exec turns the in-process beat off.
    """

    FALLBACK_AFTER = 3
    FALLBACK_BEATS = 20

    def __init__(self, state, session: str, runtime_cls=None, exec_beat=None, hard_timeout=None):
        self.state, self.session = state, session
        self._runtime_cls = runtime_cls
        self._exec_beat = exec_beat or kernel_beat
        self._hard_timeout = BEAT_TIMEOUT_S + 30 if hard_timeout is None else hard_timeout
        self.fails = 0
        self.exec_left = 0
        self.yoga = None  # Colab-yoga reading carried by the latest beat, None when it printed none
        self.llm = None  # and the model server's
        self.disabled = os.environ.get('COLAB_KEEPALIVE_BEAT', '').strip().lower() == 'exec'

    def via(self) -> str:
        return 'exec' if self.disabled or self.exec_left else 'inproc'

    def _runtime(self):
        if self._runtime_cls is None:
            from colab_cli.runtime import ColabRuntime
            self._runtime_cls = ColabRuntime
        return self._runtime_cls

    def _once(self) -> tuple:
        """(ok, detail, outputs) for one in-process beat."""
        s = self.state.get_session(self.session, ignore_missing_session=True)
        if s is None:
            return False, 'inproc no_session', []

        def on_kernel(kid):
            s.kernel_id = kid
            self.state.store.add(s)

        def on_session(sid):
            s.session_id = sid
            self.state.store.add(s)

        rt = self._runtime()(s.url, s.token, kernel_id=s.kernel_id, session_id=s.session_id,
                             on_kernel_started=on_kernel, on_session_started=on_session)
        try:
            outputs = rt.execute_code(BEAT_CODE, timeout=BEAT_TIMEOUT_S) or []
        finally:
            try:
                rt.stop()
            except Exception:
                pass
        err = next((o for o in outputs if o.get('output_type') == 'error'), None)
        if err is not None:
            return False, 'inproc kernel_error %s' % err.get('ename', ''), outputs
        return True, 'inproc', outputs

    def _guarded(self) -> tuple:
        box = {}

        def run():
            try:
                box['r'] = self._once()
            except BaseException as e:  # a beat must never take the daemon down
                box['r'] = (False, 'inproc %s: %s' % (type(e).__name__, str(e)[:120]), [])

        t = threading.Thread(target=run, name='kernel-beat', daemon=True)
        t.start()
        t.join(self._hard_timeout)
        if t.is_alive():
            return False, 'inproc hung', []
        return box.get('r', (False, 'inproc no_result', []))

    def _run_exec(self, beat_file: str) -> tuple:
        """The `colab exec` beat as (ok, detail, text); a stand-in that returns (ok, detail) is accepted."""
        res = self._exec_beat(self.session, beat_file)
        return res[0], res[1], (res[2] if len(res) > 2 else '')

    def _read(self, output) -> None:
        self.yoga, self.llm = parse_beat(output, YOGA_PREFIX), parse_beat(output, LLM_PREFIX)

    def beat(self, beat_file: str) -> tuple:
        """(ok, detail) for one beat; detail names the path that delivered it. self.yoga and self.llm hold its readings."""
        self.yoga = self.llm = None
        if self.disabled or self.exec_left > 0:
            self.exec_left = max(0, self.exec_left - 1)
            ok, detail, text = self._run_exec(beat_file)
            self._read(text if ok else None)
            return ok, detail
        ok, detail, outputs = self._guarded()
        if ok:
            self.fails = 0
            self._read(outputs)
            return ok, detail
        self.fails += 1
        if self.fails >= self.FALLBACK_AFTER:
            self.fails, self.exec_left = 0, self.FALLBACK_BEATS
        ok2, detail2, text = self._run_exec(beat_file)
        self._read(text if ok2 else None)
        return ok2, '%s; exec %s' % (detail, detail2)


def refresh_endpoint(state, session, current, apply_proxy):
    """Re-read assignments. Return the endpoint to ping, or None if this session is gone."""
    assignments = state.client.list_assignments()
    by_endpoint = {item.endpoint: item for item in assignments}
    local = state.store.get(session)
    endpoint = local.endpoint if local is not None and local.endpoint else current
    if endpoint not in by_endpoint:
        return None
    if local is not None:
        token, url = local.token, local.url
        apply_proxy(local, by_endpoint[endpoint].runtime_proxy_info)
        # Same proxy token and url: the stored expiry is still the conservative one (the CLI refreshes on
        # its own near expiry), and add() would take the exclusive lock and rewrite sessions.json for nothing.
        if local.token != token or local.url != url:
            state.store.add(local)
    return endpoint


def open_address(find_way, log):
    """The local address (colab_forward), or None while another process has the port: tried again every minute."""
    try:
        return colab_forward.Forwarder(find_way).start()
    except OSError as err:
        log('local_address port=%d not opened: %s' % (colab_forward.PORT, err))
        return None


def chosen_keep(endpoint: str, before: machine_files.Keep, log) -> machine_files.Keep:
    """The choice on file for this machine; the one before when there is none or it cannot be read."""
    try:
        return machine_files.load_keep(endpoint) or before
    except (OSError, ValueError) as err:
        log('keep choice not read, %s stays: %s' % (before, err))
        return before


def due(keep: machine_files.Keep, idle: float) -> str | None:
    """Why the machine is to be released now, None while it is to be kept. idle: minutes without use."""
    match keep:
        case machine_files.Idle(minutes=limit):
            return 'idle' if idle >= limit else None
        case machine_files.Until(at=at):
            return 'until' if time.time() >= at else None
        case machine_files.Hold():
            return None


def release(endpoint: str, log) -> bool:
    """Give the machine back. False when that is not confirmed: it still bills, so it stays kept and is tried again."""
    try:
        left = colab_account.release([endpoint])
    except colab_account.AccountError as err:
        left = [str(err)]
    if left:
        log('release_failed %s; trying again in a minute' % left[0])
    return not left


def main(argv: list[str]) -> int:
    if len(argv) < 3:
        sys.stderr.write('usage: colab_keepalive.py SESSION IDLE_MIN [spawn]\n')
        return 2
    session, idle_min = argv[1], float(argv[2])
    spawn = argv[3] if len(argv) > 3 else os.environ.get('COLAB_KEEPALIVE_SPAWN', 'direct')
    cfg, state_file, log_file = _paths(session)
    cfg.mkdir(parents=True, exist_ok=True)

    rotate_log(log_file)

    def log(msg: str) -> None:
        with log_file.open('a', encoding='utf-8', newline='\n') as handle:
            handle.write(time.strftime('%Y-%m-%d %H:%M:%S ') + msg + '\n')

    # Same loader as `start` (colab_cli._config): a placeholder copied from .secrets.example.json counts as unset,
    # so an environment variable fills it in.
    try:
        config = secrets_config.load_config([])[0]
    except SystemExit as err:
        log('keep_alive_stopped reason=invalid_secrets_json error=%s' % err)
        return 1
    # Without a tailnet the beat alone says whether the model is used.
    fqdn, api_key = config['tailnet_fqdn'], config['api_key']
    slots_url = None if secrets_config.is_placeholder(fqdn) else 'http://%s:443/slots' % fqdn
    v1_status_url = 'http://%s:443/v1/status' % fqdn
    slots_hdr = {'Authorization': 'Bearer ' + ('local' if secrets_config.is_placeholder(api_key) else api_key)}

    def save(**kw) -> None:
        payload = {'pid': os.getpid(), 'session': session, 'spawn': spawn, 'limit_min': idle_min, **kw}
        tmp = state_file.with_suffix('.json.tmp')
        tmp.write_text(json.dumps(payload), encoding='utf-8', newline='\n')
        os.replace(tmp, state_file)

    ColabRequestError, State, apply_proxy, get_status_code = _import_colab()
    state = State()
    local = state.store.get(session)
    if local is None:
        log('keep_alive_stopped reason=no_local_session')
        if spawn == 'schtasks':
            delete_schtask(session)
        return 1
    endpoint = local.endpoint
    keep = chosen_keep(endpoint, machine_files.Idle(idle_min), log)
    use = machine_files.load_use(endpoint) or machine_files.Use(
        endpoint, getattr(local, 'accelerator', ''), time.time(), time.time())
    rate, rate_read = 0.0, None
    log('keep_alive_started pid=%d session=%s endpoint=%s spawn=%s keep=%s' % (
        os.getpid(), session, endpoint, spawn, keep))
    forwarder = open_address(lambda: colab_account.way_to(state.client, endpoint, colab_forward.MODEL_PORT), log)
    save(endpoint=endpoint, time=time.strftime('%Y-%m-%d %H:%M:%S'), pings=0,
         last_result='starting', consecutive_4xx=0, idle_min=0.0, busy=None, server_seen=False,
         keep=machine_files.keep_to_json(keep), model=None, loaded=False,
         address=colab_forward.address() if forwarder else None)
    t0 = time.monotonic()
    last_active = last_read = t0
    server_seen = False
    prev_fp = None
    errors = 0
    pings = 0
    beats = beat_fails = 0
    yoga_prev = None
    yoga_was_active = False
    last_ping = None
    slots_http = requests.Session()  # one kept-alive connection to /slots instead of a new TCP connect per minute
    beat_file = cfg / ('keepalive-%s-beat.py' % session)
    beat_file.write_text(BEAT_CODE, encoding='utf-8', newline='\n')
    beater = InProcessBeat(state, session)
    exit_reason = 'loop_ended'
    try:
        while True:
            cycle_start = time.monotonic()
            ok, detail = beater.beat(str(beat_file))
            beats += 1
            if ok:
                if beat_fails:
                    log('kernel_beat recovered n=%d after %d failures' % (beats, beat_fails))
                beat_fails = 0
            else:
                beat_fails += 1
                if beat_fails == 1 or beat_fails % BEAT_FAIL_LOG_EVERY == 0:
                    log('kernel_beat_error n=%d consecutive=%d detail=%s' % (beats, beat_fails, detail))
            if '; exec ' in detail:
                log('kernel_beat_fallback n=%d detail=%s' % (beats, detail))
            # Colab-yoga reports download/load and its own idle countdown through the beat; either is use.
            yoga_active, yoga_prev = yoga_activity(beater.yoga, yoga_prev)
            if yoga_active:
                last_active = time.monotonic()
                if not yoga_was_active:
                    log('yoga_activity downloading=%s loading=%s idle_remaining=%s' % (
                        beater.yoga.get('is_downloading'), beater.yoga.get('is_loading_vram'),
                        beater.yoga.get('idle_remaining_seconds')))
            yoga_was_active = yoga_active
            if last_ping is not None and cycle_start - last_ping < PING_INTERVAL_S - 1:
                time.sleep(max(0.0, BEAT_INTERVAL_S - (time.monotonic() - cycle_start)))
                continue
            last_ping = cycle_start
            rotate_log(log_file)
            try:
                refresh_oauth(state.client, log)
                refreshed = refresh_endpoint(state, session, endpoint, apply_proxy)
            except Exception as err:
                refreshed = endpoint
                log('keep_alive_error type=assignments detail=%s' % str(err)[:200])
            if not refreshed:
                exit_reason = 'assignment_gone'
                log('keep_alive_stopped reason=assignment_gone pings=%d endpoint=%s' % (pings, endpoint))
                break
            endpoint = refreshed
            kind, detail = ping_endpoint(state.client, endpoint, ColabRequestError, get_status_code)
            if kind == 'http_4xx' and detail == 'http_401':
                if force_refresh_oauth(state.client, log):
                    kind, detail = ping_endpoint(state.client, endpoint, ColabRequestError, get_status_code)
            pings += 1
            if kind == 'ok':
                errors = 0
                log('keep_alive_ping n=%d result=%s beats=%d beat_fails=%d beat_via=%s endpoint=%s' % (
                    pings, detail, beats, beat_fails, beater.via(), endpoint))
            elif kind == 'http_4xx':
                errors += 1
                log('keep_alive_error n=%d consecutive_4xx=%d result=%s endpoint=%s' % (
                    pings, errors, detail, endpoint))
                if errors >= FOUR_XX_LIMIT:
                    exit_reason = 'consecutive_4xx'
                    log('keep_alive_stopped reason=consecutive_4xx pings=%d last=%s' % (pings, detail))
                    break
            else:
                log('keep_alive_error n=%d result=transient detail=%s' % (pings, detail))
            busy, slots, status_data = None, None, None
            llm = beater.llm or {}
            if llm.get('slots'):
                slots, status_data = llm['slots'], {'activity': llm.get('activity')}
            elif slots_url:  # the beat brought no reading: the way over the tailnet, where there is one
                try:
                    slots = slots_http.get(slots_url, headers=slots_hdr, timeout=10).json()
                    if isinstance(slots, dict):
                        slots = slots.get('slots') or slots.get('data') or []
                    if _needs_strata_status(slots):
                        sr = slots_http.get(v1_status_url, headers=slots_hdr, timeout=5)
                        status_data = sr.json() if sr.status_code == 200 else None
                except (OSError, ValueError):
                    pass  # what was read before it failed still counts
            if slots:
                active, prev_fp = inference_active(slots, prev_fp, status=status_data)
                server_seen, last_read = True, time.monotonic()
                busy = prev_fp[0]
                if active:
                    last_active = time.monotonic()
            if machine_files.is_loading(endpoint, colab_service._pid_alive):
                last_active = time.monotonic()
            # A server that cannot be read may be in use: its clock runs from the last reading, not the last use.
            unused = (time.monotonic() - (last_active if slots or not server_seen else max(last_read, last_active))) / 60
            idle = unused if server_seen else 0.0
            if rate_read is None or cycle_start - rate_read >= RATE_INTERVAL_S:
                try:
                    account = state.client.get_consumption_user_info()
                    rate = account.consumption_rate_hourly / max(1, account.assignments_count)
                    rate_read = cycle_start
                except Exception as err:
                    log('keep_alive_error type=rate detail=%s' % str(err)[:200])
            use.add(time.time(), rate, llm.get('model') if llm.get('loaded') else None)
            machine_files.save_use(use)
            keep = chosen_keep(endpoint, keep, log)
            forwarder = forwarder or open_address(
                lambda: colab_account.way_to(state.client, endpoint, colab_forward.MODEL_PORT), log)
            save(endpoint=endpoint, time=time.strftime('%Y-%m-%d %H:%M:%S'), pings=pings,
                 last_result=detail, consecutive_4xx=errors, idle_min=round(idle, 1),
                 busy=busy, server_seen=server_seen, beats=beats, beat_fails=beat_fails,
                 keep=machine_files.keep_to_json(keep), model=llm.get('model'), loaded=bool(llm.get('loaded')),
                 address=colab_forward.address() if forwarder else None)
            reason = due(keep, unused)
            if reason == 'idle' and not server_seen:
                reason = 'server_never_up'
            if time.monotonic() - t0 > MAX_HOURS * 3600:
                reason = 'max_hours'
            if reason and release(endpoint, log):
                exit_reason = reason
                log('keep_alive_stopped reason=%s unused_min=%.0f' % (reason, unused))
                break
            time.sleep(max(0.0, BEAT_INTERVAL_S - (time.monotonic() - cycle_start)))
    except Exception as err:
        log('crashed: %r' % err)
        raise
    finally:
        if forwarder:
            forwarder.stop()
        slots_http.close()
        beat_file.unlink(missing_ok=True)
        if spawn == 'schtasks':
            delete_schtask(session)
        if exit_reason != 'starting':
            state_file.unlink(missing_ok=True)
            if not any(cfg.glob('keepalive-*.json')):
                _stop_local_mcp(cfg)
    return 0


def _stop_local_mcp(cfg: Path) -> None:
    """Last keep-alive session ended: stop the local MCP bridge through its own launcher.

    The bridge is shared by every session, so it is stopped only when no keepalive-*.json is left. The
    launcher re-reads the pid from the authenticated health endpoint and refuses to kill a process it does
    not own; pid files left by earlier versions named a pid nobody verified, so they are only cleaned up here.
    """
    colab_service.stop_local_mcp()
    (cfg / 'local-mcp.pid').unlink(missing_ok=True)


if __name__ == '__main__':
    sys.exit(main(sys.argv))
