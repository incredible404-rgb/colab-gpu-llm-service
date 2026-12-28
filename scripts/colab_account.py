"""The Google account and the Colab machines on it, through google-colab-cli's own client in this process.

Starting the `colab` command takes about 1.7 s, most of it imports; a status that starts it twice takes 3 to 4.
This imports only the client and the keyring. The parts of google-colab-cli used here are not a public API: each
is listed in Colab-yoga's docs/integration.md and checked before COLAB_CLI_VERSION moves.
"""
from __future__ import annotations

import contextlib
import importlib
import json
import os
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from enum import Enum
from functools import partial

import colab_path
import machine_files

HTTP_TIMEOUT_S = 60
SINGLE_SHAPE_GPUS = ('G4', 'H100', 'L4')  # Colab offers these in one size; the others are asked for with high memory

# While Colab has no machine, it holds a request for about 30 s and then answers 503: asking again the moment it
# answers misses nothing. One request at a time, never two: both could be answered, and both would bill.
WAIT_EVERY_S = 3.0  # at least this from one request to the next, for refusals that come at once
WAIT_REQUEST_S = 45
WAIT_SLOWEST_S = 120.0  # as far as "too many requests" stretches that
WAIT_RETRY_AFTER_MAX_S = 600.0


class Problem(str, Enum):
    NOT_INSTALLED = 'not_installed'
    SIGNED_OUT = 'signed_out'
    KEYRING = 'keyring'
    OFFLINE = 'offline'
    NO_CAPACITY = 'no_capacity'
    NOT_ENTITLED = 'not_entitled'
    REFUSED = 'refused'
    ELSEWHERE = 'machine_elsewhere'
    COLAB = 'colab_error'


class AccountError(Exception):
    def __init__(self, problem: Problem, detail: str = ''):
        super().__init__('%s: %s' % (problem.value, detail) if detail else problem.value)
        self.problem, self.detail = problem, detail


@dataclass(frozen=True)
class Machine:
    endpoint: str
    gpu: str  # 'NONE' for a CPU machine
    names: tuple[str, ...]  # the session names this PC has for it; () for one started elsewhere

    @property
    def name(self) -> str | None:
        return self.names[0] if self.names else None


@dataclass(frozen=True)
class Snapshot:
    balance: float
    rate: float
    machines: tuple[Machine, ...]


def _official(module: str):
    if not colab_path.prefer_official_package():
        raise AccountError(Problem.NOT_INSTALLED, colab_path.INSTALL_HINT)
    return importlib.import_module('colab_cli.' + module)


# ─── Signing in ──────────────────────────────────────────────────────────────

def _saved_token() -> str | None:
    """The token as google-colab-cli keeps it: the OS keyring, or the file versions before 0.7.6 left."""
    auth = _official('auth')
    try:
        raw = auth._get_token_from_keyring()
    except Exception as err:  # each keyring backend raises types of its own
        raise AccountError(Problem.KEYRING, '%s: %s' % (type(err).__name__, err)) from err
    if raw:
        return raw
    try:
        with open(auth.LEGACY_TOKEN_PATH, encoding='utf-8') as f:
            return f.read()
    except FileNotFoundError:
        return None


def _save_token(creds) -> None:
    auth = _official('auth')
    try:
        auth._save_token_to_keyring(creds.to_json())
    except Exception as err:
        raise AccountError(Problem.KEYRING, '%s: %s' % (type(err).__name__, err)) from err
    auth._remove_legacy_token()


def _credentials():
    """Usable credentials. Never starts the official sign-in, which would wait for input."""
    from google.auth import exceptions
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials

    raw = _saved_token()
    if not raw:
        raise AccountError(Problem.SIGNED_OUT)
    try:
        creds = Credentials.from_authorized_user_info(json.loads(raw), _official('auth').PUBLIC_SCOPES)
    except ValueError as err:
        raise AccountError(Problem.SIGNED_OUT, 'the saved token cannot be read') from err
    if creds.valid:
        return creds
    if not creds.refresh_token:
        raise AccountError(Problem.SIGNED_OUT)
    try:
        creds.refresh(partial(Request(), timeout=15))
    except exceptions.RefreshError as err:
        if getattr(err, 'retryable', False):
            raise AccountError(Problem.OFFLINE, str(err)) from err
        raise AccountError(Problem.SIGNED_OUT, str(err)) from err
    except exceptions.TransportError as err:
        raise AccountError(Problem.OFFLINE, type(err).__name__) from err
    _save_token(creds)
    return creds


def _state():
    """google-colab-cli's own state object, given a client that is signed in and does not wait without end."""
    state = _official('common').state
    if state._client is None:
        from google.auth.transport.requests import AuthorizedSession
        client = _official('client')
        session = AuthorizedSession(_credentials())
        session.request = partial(session.request, timeout=HTTP_TIMEOUT_S)
        state._client = client.Client(client.Prod(), session)
    return state


def _client_config() -> dict:
    own = os.path.expanduser('~/.colab-cli-oauth-config.json')
    if os.path.exists(own):
        with open(own, encoding='utf-8') as f:
            return json.load(f)
    from importlib import resources
    _official('auth')
    return json.loads(resources.files('colab_cli').joinpath('oauth_config.json').read_text(encoding='utf-8'))


def _flow():
    from google_auth_oauthlib.flow import InstalledAppFlow
    auth = _official('auth')
    flow = InstalledAppFlow.from_client_config(_client_config(), auth.PUBLIC_SCOPES)
    flow.redirect_uri = auth.REMOTE_REDIRECT_URI
    return flow


def begin_login() -> str:
    """The address a person opens to allow access. finish_login takes the code Google then shows, also in a later process."""
    flow = _flow()
    url, _ = flow.authorization_url(prompt='select_account consent', token_usage='remote')
    machine_files.write_json(machine_files.home() / 'login.json', {'code_verifier': flow.code_verifier})
    return url


def finish_login(code: str) -> None:
    pending = machine_files.home() / 'login.json'
    verifier = (machine_files.read_json(pending) or {}).get('code_verifier')
    if not verifier:
        raise AccountError(Problem.REFUSED, 'no sign-in was started')
    flow = _flow()
    flow.code_verifier = verifier
    try:
        flow.fetch_token(code=code.strip())
    except OSError as err:  # requests' errors are OSErrors
        raise AccountError(Problem.OFFLINE, type(err).__name__) from err
    except Exception as err:  # oauthlib: a wrong, used or expired code
        raise AccountError(Problem.REFUSED, str(err)) from err
    _save_token(flow.credentials)
    pending.unlink(missing_ok=True)
    _official('common').state._client = None
    snapshot()  # drops the session names whose machine this account does not hold


# ─── Machines ────────────────────────────────────────────────────────────────

@contextlib.contextmanager
def _asking():
    """Colab's and the network's refusals as AccountError."""
    import requests
    from google.auth import exceptions
    client = _official('client')
    try:
        yield
    except client.TooManyAssignmentsError as err:
        raise AccountError(Problem.NO_CAPACITY, 'Colab refused the allocation (412)') from err
    except client.ColabRequestError as err:
        status = getattr(err.response, 'status_code', None)
        kind = {400: Problem.NOT_ENTITLED, 401: Problem.SIGNED_OUT, 503: Problem.NO_CAPACITY}.get(status, Problem.COLAB)
        raise AccountError(kind, 'HTTP %s' % status) from err
    except (requests.RequestException, exceptions.TransportError) as err:
        raise AccountError(Problem.OFFLINE, type(err).__name__) from err


def _machines() -> tuple[Machine, ...]:
    state = _state()
    state._sessions = None  # it answers from memory otherwise
    with _asking(), contextlib.redirect_stdout(sys.stderr):  # it announces the sessions it forgets
        sessions, assignments = state.sync_sessions()
    names: dict[str, list[str]] = {}
    for name, session in sessions.items():
        names.setdefault(session.endpoint, []).append(name)
    return tuple(Machine(a.endpoint, a.accelerator.value, tuple(names.get(a.endpoint, ()))) for a in assignments)


def snapshot() -> Snapshot:
    """Balance, rate and machines, asked for at the same time."""
    state = _state()
    with ThreadPoolExecutor(1) as pool:
        usage = pool.submit(state.client.get_consumption_user_info)
        machines = _machines()
        with _asking():
            info = usage.result()
    return Snapshot(info.paid_compute_units_balance, info.consumption_rate_hourly, machines)


def _take(name: str, gpu: str, shape, answer) -> Machine:
    """Save the new machine under a session name, as `colab new` does. It goes back when that fails, or when the
    account got another one of this type while the request was out: one was asked for, not two."""
    client = _official('client')
    proxy = answer.runtime_proxy_info
    try:
        _state().store.add(_official('state').SessionState(
            name=name, token=proxy.token, url=proxy.url, endpoint=answer.endpoint, token_expires_at=proxy.expires_at(),
            variant=client.Variant.GPU.value, accelerator=gpu,
            machine_shape=(client.Shape.HIGH_RAM if shape == client.Shape.HIGH_RAM else client.Shape.STANDARD).name))
    except BaseException:
        release([answer.endpoint])
        raise
    machine_files.save_use(machine_files.Use(answer.endpoint, gpu, time.time(), time.time()))  # it is ours
    other = _there(gpu, answer.endpoint)
    if other:
        left = release([answer.endpoint])
        raise AccountError(Problem.ELSEWHERE, other + (', and %s could not be given back' % left[0] if left else ''))
    return Machine(answer.endpoint, gpu, (name,))


def _there(gpu: str, besides: str = '') -> str | None:
    """A machine of this type on the account, None also when that cannot be asked now."""
    with contextlib.suppress(AccountError):
        return next((m.endpoint for m in _machines() if m.gpu == gpu and m.endpoint != besides), None)
    return None


def _slow_down(err) -> float | None:
    """How long a 429 asks to wait (0 when it does not say); None for any other refusal."""
    response = getattr(err, 'response', None)
    if getattr(response, 'status_code', None) != 429:
        return None
    after = str((getattr(response, 'headers', None) or {}).get('Retry-After', ''))
    return float(after) if after.isdigit() else 0.0


def rent(gpu: str, name: str, wait_s: float = 0, told=lambda attempt, waited_s, why: None) -> Machine:
    """A new machine, recorded under `name`. With wait_s, asks until there is one or that time is over.

    Every request names the same notebook, so one whose answer got lost is found by the next instead of being
    followed by a second machine. However it ends without a machine, it first looks whether there is one after all.
    """
    client = _official('client')
    state = _state()
    accelerator, variant = client.Accelerator(gpu), client.Variant.GPU
    shape = None if gpu in SINGLE_SHAPE_GPUS else client.Shape.HIGH_RAM
    notebook, start = uuid.uuid4(), time.monotonic()
    every, attempt = WAIT_EVERY_S, 0
    os.environ['COLAB_CLI_ASSIGN_RETRIES'] = '0'  # it would wait 10, 20 and 40 s by itself
    os.environ['COLAB_CLI_REQUEST_TIMEOUT'] = str(WAIT_REQUEST_S)

    def overlooked():
        for pause in (0, 2, 2):
            time.sleep(pause)
            with contextlib.suppress(Exception):
                found = state.client._get_assignment(notebook, variant, accelerator, shape)
                return found if isinstance(found, client.Assignment) else None
        return None

    try:
        while True:
            attempt += 1
            asked = time.monotonic()
            try:
                with _asking():
                    answer = state.client.assign(notebook, variant, accelerator, shape)
                return _take(name, gpu, shape, answer)
            except AccountError as err:
                if err.problem is Problem.ELSEWHERE:
                    raise
                if err.problem is Problem.NOT_ENTITLED and shape is not None:
                    shape = None  # not to be had with high memory: the standard size from here on
                    continue
                slow = _slow_down(err.__cause__)
                worth_it = err.problem in (Problem.NO_CAPACITY, Problem.OFFLINE) or slow is not None or (
                    err.problem is Problem.COLAB and err.detail in ('HTTP 500', 'HTTP 502', 'HTTP 504'))
                now = time.monotonic()
                if not worth_it or now - start >= wait_s:
                    found = overlooked()
                    if found:
                        return _take(name, gpu, shape, found)
                    raise
                pause = max(0.0, every - (now - asked))
                if slow is not None:
                    every = min(every * 2, WAIT_SLOWEST_S)
                    pause = min(max(every, slow), WAIT_RETRY_AFTER_MAX_S)
                told(attempt, now - start, err.problem)
                time.sleep(pause)
                there = _there(gpu)  # before every request: another program may have got one meanwhile
                if there:
                    found = overlooked()
                    if found:
                        return _take(name, gpu, shape, found)
                    raise AccountError(Problem.ELSEWHERE, there) from None
    except KeyboardInterrupt:
        found = overlooked()
        if found and release([found.endpoint]):
            print('NOT released, it still bills: ' + found.endpoint, file=sys.stderr, flush=True)
        raise


def release(endpoints: list[str]) -> list[str]:
    """Give these machines back; returns those the account still has afterwards. Touches no other machine."""
    state, wanted = _state(), list(dict.fromkeys(endpoints))
    left = wanted
    for pause in (0, 1, 2, 3):  # the list of machines can lag behind a release
        if not left:
            break
        time.sleep(pause)
        failed = []
        for endpoint in left:
            try:
                state.client.unassign(endpoint)
            except Exception:  # also when it is gone already: the account says which
                failed.append(endpoint)
        try:
            held = {m.endpoint for m in _machines()}
        except AccountError:
            left = failed  # it cannot be asked: what Colab answered to each has to do
        else:
            left = [e for e in left if e in held]
    for name, session in state.store.list().items():
        if session.endpoint in wanted and session.endpoint not in left:
            state.store.remove(name)
    return left


@dataclass(frozen=True)
class Way:
    """Where Colab's port proxy has a port of the machine, and the pass for it. The pass is a secret."""
    url: str
    token: str
    expires: float  # time.time()


def way_to(client, endpoint: str, port: int) -> Way:
    """What Colab's web page and its VS Code extension reach a runtime's ports with."""
    from urllib.parse import urljoin
    info = client._issue_request(
        urljoin(client.colab_domain, '/tun/m/runtime-proxy-token'), params={'endpoint': endpoint, 'port': str(port)},
        headers={'X-Colab-Tunnel': 'Google'}, schema=_official('client').RuntimeProxyInfo)
    return Way(info.url, info.token, time.time() + info.token_expires_in_seconds)
