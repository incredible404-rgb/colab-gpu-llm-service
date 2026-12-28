"""The Google account and the Colab machines on it, through google-colab-cli's own client in this process.

This is the one place that knows how google-colab-cli works inside, which it does not promise to keep. Colab-yoga
carries this file and lazy_import.py unchanged, so a change upstream is followed here, once, for both. What of
google-colab-cli either project uses is checked against the installed release by tests/test_official.py.
"""
from __future__ import annotations

import contextlib
import json
import os
import re
import sys
import threading
import time
import uuid
from enum import Enum
from functools import partial
from pathlib import Path
from typing import NamedTuple

from lazy_import import Lazy, load

state = Lazy('colab_cli.common', 'state')
SessionState = Lazy('colab_cli.state', 'SessionState')
StateStore = Lazy('colab_cli.state', 'StateStore')
Client = Lazy('colab_cli.client', 'Client')
Prod = Lazy('colab_cli.client', 'Prod')
Accelerator = Lazy('colab_cli.client', 'Accelerator')
Variant = Lazy('colab_cli.client', 'Variant')
Shape = Lazy('colab_cli.client', 'Shape')
Assignment = Lazy('colab_cli.client', 'Assignment')
ColabRequestError = Lazy('colab_cli.client', 'ColabRequestError')
TooManyAssignmentsError = Lazy('colab_cli.client', 'TooManyAssignmentsError')
ColabRuntime = Lazy('colab_cli.runtime', 'ColabRuntime')
ContentsClient = Lazy('colab_cli.contents', 'ContentsClient')
cli_auth = Lazy('colab_cli.auth')
keyring = Lazy('keyring')
keyring_errors = Lazy('keyring.errors')
Credentials = Lazy('google.oauth2.credentials', 'Credentials')

HTTP_TIMEOUT_S = 60
REFRESH_TRIES = 3
REFRESH_TIMEOUT_S = 5
SINGLE_SHAPE_GPUS = ('G4', 'H100', 'L4')  # Colab offers these in one size; the others are asked for with high memory

# While Colab has no machine, it holds a request for about 30 s and then answers 503: asking again the moment it
# answers misses nothing. One request at a time, never two: both could be answered, and both would bill.
WAIT_EVERY_S = 3.0  # at least this from one request to the next, for refusals that come at once
WAIT_REQUEST_S = 45  # a request that hangs longer is asked again, and found if it did get a machine
WAIT_SLOWEST_S = 120.0  # as far as "too many requests" stretches the pause
WAIT_RETRY_AFTER_MAX_S = 600.0


class Problem(str, Enum):
    NOT_INSTALLED = 'not_installed'
    SIGNED_OUT = 'signed_out'
    BAD_TOKEN = 'bad_token'  # what is saved cannot be read: signing in again helps
    BAD_CLIENT = 'bad_client'  # Google refuses the OAuth client the token was made with
    KEYRING = 'keyring'
    OFFLINE = 'offline'
    NO_CAPACITY = 'no_capacity'
    NOT_NOW = 'not_now'  # Colab gives this account no machine at the moment (412)
    TOO_FAST = 'too_fast'
    NOT_ENTITLED = 'not_entitled'
    REFUSED = 'refused'
    ELSEWHERE = 'machine_elsewhere'
    STOPPED = 'stopped'
    COLAB = 'colab_error'


PASSING = (Problem.NO_CAPACITY, Problem.NOT_NOW, Problem.TOO_FAST, Problem.OFFLINE)  # asking again later may help
# rent() for someone who did not ask to wait: a few requests over a minute, for a machine missing only at this moment.
# Told no for other reasons, it does not ask twice.
BRIEFLY = {'wait_s': 70, 'every_s': 15.0, 'again': (Problem.NO_CAPACITY, Problem.OFFLINE)}


class AccountError(Exception):
    """unsure: the last request got no answer, and whether it brought a machine cannot be told now.
    stuck: a machine that came, was not to be kept and could not be given back. It bills."""

    def __init__(self, problem: Problem, detail: str = '', unsure: bool = False, stuck: str = ''):
        super().__init__('%s: %s' % (problem.value, detail) if detail else problem.value)
        self.problem, self.detail, self.unsure, self.stuck = problem, detail, unsure, stuck


def _reason(err: BaseException) -> str:
    """requests names the whole address in its errors, and the query of a runtime's carries its pass."""
    return re.sub(r'(https?://[^\s?]+)\?\S+', r'\1', str(err))


@contextlib.contextmanager
def _installed():
    try:
        yield
    except ModuleNotFoundError as err:
        if (err.name or '').partition('.')[0] != 'colab_cli':
            raise
        raise AccountError(Problem.NOT_INSTALLED, 'google-colab-cli') from err


# ─── The saved token ─────────────────────────────────────────────────────────

class TokenStore:
    """The Google token where google-colab-cli keeps it: its OS keyring entry (Windows Credential Manager, macOS
    Keychain) since 0.7.6. A token.json that 0.7.5 or older left is moved there on first read, as the CLI does, and
    deleted once that succeeded; if the write fails the file is kept and still used. A keyring entry that is not JSON
    gives way to a usable file. Raises KeyringError (every backend failure, whatever type the backend used) or
    OSError when the store cannot be reached, ValueError when nothing saved can be parsed."""

    @staticmethod
    def _entry() -> tuple[str, str]:
        return cli_auth.KEYRING_SERVICE_NAME, cli_auth.KEYRING_USERNAME

    @staticmethod
    def _call(func, *args):
        # The Windows backend raises Credential Manager failures (e.g. 1312, no logon session over SSH) as
        # win32ctypes' pywintypes.error, which is neither KeyringError nor OSError.
        real = load('keyring.errors').KeyringError
        try:
            return func(*args)
        except real:
            raise
        except Exception as err:
            raise real('%s: %s' % (type(err).__name__, err)) from err

    def read(self) -> str | None:
        raw = self._call(keyring.get_password, *self._entry())
        has_file = os.path.exists(cli_auth.LEGACY_TOKEN_PATH)
        if raw:
            try:
                json.loads(raw)
            except ValueError:
                if not has_file:
                    raise
            else:
                self._remove_file()
                return raw
        if not has_file:
            return None
        with open(cli_auth.LEGACY_TOKEN_PATH, encoding='utf-8') as f:
            raw = f.read()
        json.loads(raw)  # a corrupt file stays where it is
        with contextlib.suppress(load('keyring.errors').KeyringError):
            self.write(raw)
        return raw

    def write(self, raw: str) -> None:
        self._call(keyring.set_password, *self._entry(), raw)
        self._remove_file()

    def delete(self) -> None:
        try:
            self._call(keyring.delete_password, *self._entry())
        except load('keyring.errors').PasswordDeleteError:
            # The macOS backend raises this for any Keychain failure, not only "not found".
            if self._call(keyring.get_password, *self._entry()) is not None:
                raise
        self._remove_file()

    @staticmethod
    def _remove_file() -> None:
        with contextlib.suppress(OSError):  # a stale file the keyring supersedes is no reason to fail
            os.remove(cli_auth.LEGACY_TOKEN_PATH)


TOKENS = TokenStore()
_checked = None  # the credentials this process has validated or refreshed


def checked():
    """The credentials connect() found good, None before."""
    return _checked


@contextlib.contextmanager
def _keyring_trouble():
    try:
        yield
    except (load('keyring.errors').KeyringError, OSError) as err:
        raise AccountError(Problem.KEYRING, type(err).__name__) from err


def _refresh_refused(err) -> AccountError:
    """What a RefreshError of google-auth means."""
    said = next((arg.get('error') for arg in err.args if isinstance(arg, dict)), None)
    if bool(getattr(err, 'retryable', False)) or said in ('server_error', 'temporarily_unavailable'):
        problem = Problem.OFFLINE
    else:
        problem = {'invalid_grant': Problem.SIGNED_OUT, 'invalid_client': Problem.BAD_CLIENT,
                   'unauthorized_client': Problem.BAD_CLIENT}.get(said, Problem.REFUSED)
    return AccountError(problem, said or type(err).__name__)


def _credentials():
    """Usable credentials. Never starts google-colab-cli's own sign-in, which would wait for input."""
    from google.auth import exceptions
    import requests
    try:
        with _keyring_trouble():
            raw = TOKENS.read()
        # Without naming the scopes: the person may have allowed only some of them.
        creds = Credentials.from_authorized_user_info(json.loads(raw)) if raw else None
    except ValueError as err:
        raise AccountError(Problem.BAD_TOKEN) from err
    if creds is None:
        raise AccountError(Problem.SIGNED_OUT)
    if creds.valid:
        return creds
    if not creds.refresh_token:
        raise AccountError(Problem.SIGNED_OUT)
    request = partial(load('google.auth.transport.requests').Request(), timeout=REFRESH_TIMEOUT_S)
    for tries_left in reversed(range(REFRESH_TRIES)):
        try:
            creds.refresh(request)
            break
        except (exceptions.TransportError, requests.RequestException, exceptions.RefreshError) as err:
            problem = (_refresh_refused(err) if isinstance(err, exceptions.RefreshError)
                       else AccountError(Problem.OFFLINE, type(err).__name__))
            if problem.problem is not Problem.OFFLINE or not tries_left:
                raise problem from err
            time.sleep(REFRESH_TRIES - tries_left)
    with _keyring_trouble():
        TOKENS.write(creds.to_json())
    return creds


def connect():
    """google-colab-cli's own state object, its client signed in and given a limit to how long it waits.
    Its own way there would read the keyring again and, signed out, ask on the terminal."""
    global _checked
    with _installed():
        real = load('colab_cli.common').state
        if _checked is None or real._client is None:
            _checked = None
            creds = _credentials()
            session = load('google.auth.transport.requests').AuthorizedSession(creds)
            # Its default is 120 s. Colab holds a request for a machine for some 30 s; rent() names its own limit.
            session.request = partial(session.request, timeout=HTTP_TIMEOUT_S)
            real._client = Client(Prod(), session)
            _checked = creds
        return real


def forget_connection() -> None:
    """The next connect() reads the saved token anew."""
    global _checked
    _checked = None
    real = load('colab_cli.common').state
    real._client = real._sessions = None


# ─── Signing in and out ──────────────────────────────────────────────────────

def _flow():
    own = os.path.expanduser('~/.colab-cli-oauth-config.json')
    if os.path.exists(own):
        with open(own, encoding='utf-8') as f:
            config = json.load(f)
    else:
        from importlib import resources
        config = json.loads(resources.files('colab_cli').joinpath('oauth_config.json').read_text(encoding='utf-8'))
    flow = load('google_auth_oauthlib.flow').InstalledAppFlow.from_client_config(config, cli_auth.PUBLIC_SCOPES)
    flow.redirect_uri = cli_auth.REMOTE_REDIRECT_URI
    return flow


def begin_login(pending: Path) -> str:
    """The address a person opens to allow access. finish_login takes the code Google then shows, also in a later
    process: what it needs for that is left in the file `pending`."""
    with _installed():
        flow = _flow()
        url, _ = flow.authorization_url(prompt='select_account consent', token_usage='remote')
    pending.parent.mkdir(parents=True, exist_ok=True)
    pending.write_text(json.dumps({'code_verifier': flow.code_verifier}), encoding='utf-8')
    return url


def finish_login(code: str, pending: Path) -> None:
    """Exchange the code and save the token. Until that succeeded the account before stays signed in."""
    try:
        verifier = json.loads(pending.read_text(encoding='utf-8'))['code_verifier']
    except FileNotFoundError:
        raise AccountError(Problem.REFUSED, 'no sign-in was started') from None
    with _installed():
        flow = _flow()
        flow.code_verifier = verifier
        # Google may grant fewer scopes than were asked for; oauthlib would take that for an error.
        flow.oauth2session.scope = None
        try:
            token = flow.fetch_token(code=code.strip())
        except OSError as err:  # requests' errors are OSErrors
            raise AccountError(Problem.OFFLINE, type(err).__name__) from err
        except Exception as err:  # oauthlib: a wrong, used or expired code
            raise AccountError(Problem.REFUSED, _reason(err)) from err
        flow.oauth2session.scope = token.get('scope')
        with _keyring_trouble():
            TOKENS.write(flow.credentials.to_json())
    pending.unlink(missing_ok=True)
    forget_connection()


def sign_out() -> None:
    """Delete the saved token. AccountError when that failed: the account is then still signed in."""
    with _installed(), _keyring_trouble():
        TOKENS.delete()
    forget_connection()


# ─── Machines ────────────────────────────────────────────────────────────────

class Machine(NamedTuple):
    endpoint: str
    gpu: str  # 'NONE' for a CPU machine
    names: tuple[str, ...]  # the session names this PC has for it; () for one started elsewhere

    @property
    def name(self) -> str | None:
        return self.names[0] if self.names else None


class Snapshot(NamedTuple):
    balance: float
    rate: float
    machines: tuple[Machine, ...]


@contextlib.contextmanager
def asking():
    """Colab's and the network's refusals as AccountError."""
    from google.auth import exceptions
    import requests
    client = load('colab_cli.client')
    try:
        yield
    except client.TooManyAssignmentsError as err:
        raise AccountError(Problem.NOT_NOW, 'HTTP 412') from err
    except client.ColabRequestError as err:
        status = getattr(err.response, 'status_code', None)
        kind = {400: Problem.NOT_ENTITLED, 401: Problem.SIGNED_OUT, 429: Problem.TOO_FAST, 500: Problem.NO_CAPACITY,
                502: Problem.NO_CAPACITY, 503: Problem.NO_CAPACITY, 504: Problem.NO_CAPACITY}.get(status, Problem.COLAB)
        raise AccountError(kind, 'HTTP %s' % status) from err
    except (requests.RequestException, exceptions.TransportError) as err:
        raise AccountError(Problem.OFFLINE, type(err).__name__) from err
    except exceptions.RefreshError as err:  # the access was withdrawn while this process ran
        raise _refresh_refused(err) from err


def _machines() -> tuple[Machine, ...]:
    real = connect()
    real._sessions = None  # it answers from memory otherwise
    with asking(), contextlib.redirect_stdout(sys.stderr):  # it announces the sessions it forgets
        sessions, assignments = real.sync_sessions()
    names: dict[str, list[str]] = {}
    for name, session in sessions.items():
        names.setdefault(session.endpoint, []).append(name)
    return tuple(Machine(a.endpoint, a.accelerator.value, tuple(names.get(a.endpoint, ()))) for a in assignments)


def snapshot() -> Snapshot:
    """Balance, rate and machines, asked for at the same time."""
    from concurrent.futures import ThreadPoolExecutor
    client = connect().client
    with ThreadPoolExecutor(1) as pool:
        usage = pool.submit(client.get_consumption_user_info)
        machines = _machines()
        with asking():
            info = usage.result()
    return Snapshot(info.paid_compute_units_balance, info.consumption_rate_hourly, machines)


def follow(session, proxy) -> None:
    """Take over the way to a machine as Colab now gives it; it changes about once an hour."""
    session.token, session.url, session.token_expires_at = proxy.token, proxy.url, proxy.expires_at()


def session_for(name: str, gpu: str, answer, high_ram: bool = False):
    """google-colab-cli's record of a machine, from what Colab says of it; saved under the session name."""
    proxy = answer.runtime_proxy_info
    session = SessionState(
        name=name, token=proxy.token, url=proxy.url, endpoint=answer.endpoint, token_expires_at=proxy.expires_at(),
        variant=Variant.GPU.value, accelerator=gpu, machine_shape=(Shape.HIGH_RAM if high_ram else Shape.STANDARD).name)
    connect().store.add(session)
    return session


def rent(gpu: str, name: str, wait_s: float = 0, told=lambda attempt, waited_s, next_s, why: None,
         cancel: threading.Event | None = None, counts=None, ignore: tuple[str, ...] = (), every_s: float = WAIT_EVERY_S,
         again: tuple[Problem, ...] = PASSING):
    """A new machine as a saved session. With wait_s, asks until there is one or that time is over.

    Every request names the same notebook, so one whose answer got lost is found by the next instead of being
    followed by a second machine. However it ends without one, it first looks whether there is one after all.
    From one request to the next it lets every_s pass at least; it asks again after the refusals in `again` alone.
    A machine for which counts(machine) holds (by default one of the same type), unless its endpoint is in
    `ignore`, ends it with ELSEWHERE: one was asked for, not two.
    Setting `cancel` ends it with STOPPED; when Colab said yes at that moment the machine is returned, and it is
    for the caller to look at cancel and give it back. Ctrl-C gives it back here.
    """
    client = connect().client
    accelerator, variant = load('colab_cli.client').Accelerator(gpu), Variant.GPU
    high_ram = gpu not in SINGLE_SHAPE_GPUS
    counts = counts or (lambda m: m.gpu == gpu)
    notebook, start = uuid.uuid4(), time.monotonic()
    every, attempt, lost = every_s, 0, False
    os.environ['COLAB_CLI_ASSIGN_RETRIES'] = '0'  # it would wait 10, 20 and 40 s by itself
    os.environ['COLAB_CLI_REQUEST_TIMEOUT'] = str(WAIT_REQUEST_S)

    def shape():
        return Shape.HIGH_RAM if high_ram else None

    def overlooked():
        """The machine this has without knowing, None without one; an error when that cannot be told."""
        for tries_left in (2, 1, 0):
            try:
                found = client._get_assignment(notebook, variant, accelerator, shape())
                return found if isinstance(found, load('colab_cli.client').Assignment) else None
            except Exception:
                if not tries_left:
                    raise
                time.sleep(2)

    def end(problem: Problem, detail: str = ''):
        try:
            found = overlooked()
        except Exception:
            raise AccountError(problem, detail, unsure=lost) from None
        if found:
            return take(found)
        raise AccountError(problem, detail)

    def there(besides: str = '') -> str | None:
        """Another machine that counts; None also when that cannot be asked now."""
        with contextlib.suppress(AccountError):
            return next((m.endpoint for m in _machines()
                         if m.endpoint != besides and m.endpoint not in ignore and counts(m)), None)
        return None

    def take(answer):
        try:
            session = session_for(name, gpu, answer, high_ram)
        except BaseException:
            release([answer.endpoint])
            raise
        other = there(answer.endpoint)
        if other:
            left = release([answer.endpoint])
            raise AccountError(Problem.ELSEWHERE, other, stuck=left[0] if left else '')
        connect().store.add(session)  # again: a list that does not show it yet had it forgotten
        return session

    try:
        while not (cancel and cancel.is_set()):
            attempt += 1
            asked = time.monotonic()
            try:
                with asking():
                    answer = client.assign(notebook, variant=variant, accelerator=accelerator, shape=shape())
            except AccountError as err:
                if err.problem is Problem.NOT_ENTITLED and high_ram:
                    high_ram = False  # not to be had with high memory: the standard size from here on
                    continue
                lost = err.problem is Problem.OFFLINE
                now = time.monotonic()
                if err.problem not in again:
                    return end(err.problem, err.detail)
                pause = max(0.0, every - (now - asked))
                if err.problem is Problem.TOO_FAST:
                    headers = getattr(err.__cause__.response, 'headers', None) or {}
                    after = str(headers.get('Retry-After', ''))
                    every = min(every * 2, WAIT_SLOWEST_S)
                    pause = min(max(every, float(after) if after.isdigit() else 0.0), WAIT_RETRY_AFTER_MAX_S)
                if now - start + pause >= wait_s:
                    return end(err.problem, err.detail)
                told(attempt, now - start, pause, err.problem)
                cancel.wait(pause) if cancel else time.sleep(pause)
                other = there()  # before every request: another program may have got one meanwhile
                if other:
                    return end(Problem.ELSEWHERE, other)
                continue
            except Exception as err:  # Colab answered, and what it said cannot be read: it may have been a yes
                lost = True
                return end(Problem.COLAB, '%s: %s' % (type(err).__name__, _reason(err).splitlines()[0]))
            return take(answer)
        return end(Problem.STOPPED)
    except KeyboardInterrupt:
        with contextlib.suppress(Exception):
            found = overlooked()
            if found and release([found.endpoint]):
                print('NOT released, it still bills: ' + found.endpoint, file=sys.stderr, flush=True)
        raise


def release(endpoints: list[str]) -> list[str]:
    """Give these machines back; returns those the account still has afterwards. Touches no other machine."""
    real, wanted = connect(), list(dict.fromkeys(endpoints))
    left = wanted
    for pause in (0, 1, 2, 3):  # the list of machines can lag behind a release
        if not left:
            break
        time.sleep(pause)
        failed = []
        for endpoint in left:
            try:
                real.client.unassign(endpoint)
            except Exception:  # also when it is gone already: the account says which
                failed.append(endpoint)
        try:
            held = {m.endpoint for m in _machines()}
        except AccountError:
            left = failed  # it cannot be asked: what Colab answered to each has to do
        else:
            left = [e for e in left if e in held]
    for name, session in real.store.list().items():
        if session.endpoint in wanted and session.endpoint not in left:
            real.store.remove(name)
    return left


class Way(NamedTuple):
    """Where Colab's port proxy has a port of the machine, and the pass for it. The pass is a secret."""
    url: str
    token: str
    expires: float  # time.time()


def way_to(client, endpoint: str, port: int) -> Way:
    """What Colab's web page and its VS Code extension reach a runtime's ports with."""
    from urllib.parse import urljoin
    info = client._issue_request(
        urljoin(client.colab_domain, '/tun/m/runtime-proxy-token'), params={'endpoint': endpoint, 'port': str(port)},
        headers={'X-Colab-Tunnel': 'Google'}, schema=load('colab_cli.client').RuntimeProxyInfo)
    return Way(info.url, info.token, time.time() + info.token_expires_in_seconds)
