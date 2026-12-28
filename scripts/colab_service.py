"""Rent a Colab GPU, run a model on it, keep it, give it back: what `colab-llm` and the earlier commands do.

The earlier commands, still run as scripts/colab_cli.py:

  python scripts/colab_cli.py start     [<slug>] [--gpu G4] [--idle-min 45] [--no-verify] [--keep-on-fail] [--skip-preflight]
  python scripts/colab_cli.py launch    [<slug>] [--gpu G4] [--idle-min 45] [--skip-preflight]
  python scripts/colab_cli.py verify    [<slug>]
  python scripts/colab_cli.py yoga      [gui | wake | status | stop] [--gpu G4] [--idle-min 45]   (alias: easycolab)
  python scripts/colab_cli.py status
  python scripts/colab_cli.py stop      [<slug> | --all]

start reuses colab_kernel.build_notebook_dict, so the CLI path and the notebook path run the same
cell-1 code; the notebook's frontend-only tail (banner, WebUI popup, stop button) is cut off.
launch reads that same cell from notebooks/private/<model>.ipynb, else notebooks/<model>.ipynb (it does not rebuild it), execs it in
the kernel with LAUNCH_DETACHED=1, and polls http://<tailnet>:443/health until 200.
The Tailscale service is raw TCP to llama-server, so HTTPS on that name never completes.

Liveness: google-colab-cli (since 0.7.5) does not start a keep-alive daemon; a CLI runtime is pruned
21-35 min after creation unless the kernel sees fresh executions. start/launch therefore start
colab_keepalive.py outside this shell: every 30 s it runs a one-line `colab exec` (the kernel
heartbeat that keeps the VM), every 60 s it also GETs /tun/m/<endpoint>/keep-alive/, and it runs
`colab stop` after --idle-min minutes without llama-server traffic. If this PC sleeps, the
heartbeat stops and Colab reclaims the VM by itself within ~20 min.

Why background processes die: a shell `&` or subprocess.Popen without start_new_session is in
the kernel's process group and is reaped when the cell is interrupted or that shell exits.
The notebook cell already starts llama-server and tailscaled with
Popen(..., start_new_session=True, stdout/stderr to a log file, stdin DEVNULL), which is the
setsid equivalent and survives `colab exec` returning. Do not wrap the cell in a second
`python -u` process here: the kernel runs the cell's warmup / Tailscale wait in the background and
the cell returns at once. Run as a script (Colab-yoga does) the interpreter waits for that thread.

`launch` sets LAUNCH_DETACHED=1 before the cell. colab_kernel.py honors it: immediately after
`qwen_server = proc`, if LAUNCH_DETACHED is 1 the cell prints the llama-server pid and sets
server_just_started, skipping the `while time.monotonic() - t0 < 600` local /health wait.
Otherwise that loop is unchanged (browser runs). Either way the cell falls through to the
production branch, which starts `_bg_finish` as a non-daemon thread and then ends. When detached,
that thread waits for local /health before CUDA warmup so a connection error cannot skip tmpfs
release or the Tailscale future. Do not SystemExit before the thread is started, and do not
change it back to daemon: a script would then end before it. Tailscale's Popen already uses
start_new_session=True.

Colab Secrets and drive.mount() do not work in CLI sessions; the kernel downloads from pinned Hugging Face
revisions and reads HF_TOKEN from the environment first, so a local HF_TOKEN is forwarded when present.
A person signs in once (`colab-llm login`; the token goes to the official CLI's OS keyring entry). Nothing here
waits for input: signed out, a command ends at once with one line. `colab exec` writes the executed code to its
DEBUG log ~/.config/colab-cli/colab.log, with the credentials the generated notebooks already carry.

The account is asked in this process (colab_account), so it runs in the Python that has google-colab-cli:
run() starts itself again there when the current one lacks it. It also forces UTF-8 on stdout/stderr, so a
console code page never turns an echoed kernel line into a UnicodeEncodeError while a GPU is allocated.
"""
from __future__ import annotations

import errno
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import colab_account  # noqa: E402
import machine_files  # noqa: E402
from colab_path import COLAB_CLI_VERSION, INSTALL_HINT, find_colab, prefer_official_package  # noqa: E402
from stdio_utf8 import force_utf8  # noqa: E402

# `status` and `stop` are the commands run most often and need none of these: requests alone is ~170 ms of
# import time, colab_kernel (+ secrets_config, colab_sync, sqlite3) another ~35 ms. Functions import what they
# use; `import colab_cli; colab_cli.ALL_MODELS` and friends still resolve through __getattr__.
_LAZY_ATTRS = {
    'requests': 'requests', 'ALL_MODELS': 'colab_kernel', 'MODELS': 'colab_kernel',
    'build_notebook_dict': 'colab_kernel', 'FIELDS': 'secrets_config', 'load_config': 'secrets_config',
}


def __getattr__(name):
    module = _LAZY_ATTRS.get(name)
    if module is None:
        raise AttributeError('module %r has no attribute %r' % (__name__, name))
    import importlib
    mod = importlib.import_module(module)
    return mod if name == module else getattr(mod, name)


def _cli_pythons() -> tuple[Path, Path]:
    """The Python that has google-colab-cli, windowless and with a console: this one when it is installed beside us."""
    beside = Path(sys.executable).with_name('colab.exe' if os.name == 'nt' else 'colab')
    if beside.is_file():
        here = Path(sys.executable)
        return (here.with_name('pythonw.exe'), here.with_name('python.exe')) if os.name == 'nt' else (here, here)
    if os.name == 'nt':
        pyw = Path(os.environ.get('APPDATA', str(Path.home() / 'AppData/Roaming'))) / 'uv/tools/google-colab-cli/Scripts/pythonw.exe'
        return pyw, pyw.with_name('python.exe')  # same venv, with a console (stdout is read)
    roots = []
    if os.environ.get('UV_TOOL_DIR'):
        roots.append(Path(os.environ['UV_TOOL_DIR']))
    if os.environ.get('XDG_DATA_HOME'):
        roots.append(Path(os.environ['XDG_DATA_HOME']) / 'uv/tools')
    roots.append(Path.home() / '.local/share/uv/tools')
    if sys.platform == 'darwin':
        roots.append(Path.home() / 'Library/Application Support/uv/tools')
    for root in roots:
        for name in ('python3', 'python'):
            cand = root / 'google-colab-cli/bin' / name
            if cand.exists():
                return cand, cand
    default = roots[0] / 'google-colab-cli/bin/python3'
    return default, default


CONSOLE_MARKER = '就绪横幅 + WebUI 标签页 + 停机按钮'
ENV = {**os.environ, 'PYTHONIOENCODING': 'utf-8'}
CLI_DIR = Path.home() / '.config/colab-cli'
CLI_PYTHONW, CLI_PYTHON = _cli_pythons()
KEEPALIVE = Path(__file__).with_name('colab_keepalive.py')
# local_mcp.py: the Pi-native read/write/edit/bash bridge this CLI starts and stops with a GPU session.
LOCAL_MCP = Path(__file__).with_name('local_mcp.py')
# Not exported by subprocess on every Python build. Win32 CREATE_BREAKAWAY_FROM_JOB.
CREATE_BREAKAWAY_FROM_JOB = 0x01000000
NOTEBOOKS = Path(__file__).resolve().parents[1] / 'notebooks'
PRIVATE_NOTEBOOKS = NOTEBOOKS / 'private'  # default output of a private build; git-ignored


def explain(err: colab_account.AccountError) -> str:
    """One line on what a person can do about it."""
    p = colab_account.Problem
    return {
        p.NOT_INSTALLED: 'google-colab-cli is not installed. Install: ' + INSTALL_HINT,
        p.SIGNED_OUT: 'not signed in to Google: a person must run `colab-llm login` once (SKILL.md section 0)',
        p.BAD_TOKEN: 'the saved Google sign-in cannot be read; run `colab-llm login --switch`',
        p.BAD_CLIENT: 'Google refuses the client this sign-in was made with; run `colab-llm login --switch`',
        p.KEYRING: 'the system keyring, which holds the Google token, cannot be used',
        p.OFFLINE: 'Google cannot be reached from this PC',
        p.NOT_NOW: 'Colab gives this account no machine at the moment; `colab-llm up --wait` goes on asking',
        p.TOO_FAST: 'Colab says the requests come too fast; wait a few minutes',
        p.STOPPED: 'stopped',
        p.NO_CAPACITY: 'Colab has no free machine of this type now; `colab-llm up --wait` asks until it has one',
        p.NOT_ENTITLED: 'this account may not use this GPU (compute units left? type right?)',
        p.ELSEWHERE: 'the account got a machine some other way meanwhile, so no second one was rented',
        p.REFUSED: 'Google did not accept the sign-in',
        p.COLAB: 'Colab answered with an error',
    }[err.problem] + (' [%s]' % err.detail if err.detail and err.problem is not p.NOT_INSTALLED else '') + (
        '. The last request got no answer and it cannot be told now whether it brought a machine: check '
        '`colab-llm status` once online' if err.unsure else '') + (
        '. A machine that came all the same could not be given back and BILLS: `colab-llm down %s`' % err.stuck if err.stuck else '')


def sessions() -> list[str]:
    """The name of every machine on the account; "?" when this PC has none for it."""
    return [name for name, _ in session_endpoints()]


def session_endpoints() -> list[tuple[str, str]]:
    return [(name, m.endpoint) for m in colab_account.snapshot().machines for name in m.names or ('?',)]


def unnamed_endpoints() -> list[str]:
    """Endpoints of the "[?]" assignments, i.e. the ones no local session name (Colab-yoga's included) points at."""
    return [endpoint for name, endpoint in session_endpoints() if name == '?']


def usage() -> dict:
    now = colab_account.snapshot()
    return {'balance': now.balance, 'rate': now.rate, 'active': len(now.machines)}


def exec_stream(session: str, code: str, timeout_s: int) -> int:
    """Run code in the session's kernel, echoing output live. The temp file holds credentials and is removed."""
    fd, path = tempfile.mkstemp(prefix='colab-cli-', suffix='.py')
    try:
        with os.fdopen(fd, 'w', encoding='utf-8', newline='') as f:
            f.write(code)
        # colab exec gives up after 30 s by default, far short of a model download
        proc = subprocess.Popen([find_colab(), 'exec', '-s', session, '-f', path, '--timeout', str(timeout_s)], env=ENV,
                                text=True, encoding='utf-8', errors='replace', stdin=subprocess.DEVNULL,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        deadline = time.monotonic() + timeout_s
        for line in proc.stdout:
            print(line, end='', flush=True)
            if time.monotonic() > deadline:
                proc.kill()
                print('\n[colab_cli] exec timed out after %ds' % timeout_s, flush=True)
                return 124
        return proc.wait()
    finally:
        Path(path).unlink(missing_ok=True)


def keepalive_state(session: str) -> dict | None:
    f = CLI_DIR / ('keepalive-%s.json' % session)
    try:
        return json.loads(f.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None


def _win_pid_alive(pid: int) -> bool:
    """OpenProcess + exit code: the same answer as tasklist without spawning a process (~0.1-0.3 s each)."""
    import ctypes
    from ctypes import wintypes
    kernel32 = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return ctypes.get_last_error() == 5  # ERROR_ACCESS_DENIED: it exists, we just may not look inside
    try:
        code = wintypes.DWORD()
        return bool(kernel32.GetExitCodeProcess(handle, ctypes.byref(code))) and code.value == 259  # STILL_ACTIVE
    finally:
        kernel32.CloseHandle(handle)


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == 'nt':
        try:
            return _win_pid_alive(pid)
        except Exception:  # no ctypes / odd Python build: fall back to the slow, always-available probe
            out = subprocess.run(['tasklist', '/FI', 'PID eq %d' % pid, '/NH'],
                                 capture_output=True, text=True, errors='replace').stdout
            return str(pid) in out
    try:
        os.kill(pid, 0)
    except OSError as err:
        return err.errno == errno.EPERM
    return True


def keepalive_task_name(session: str) -> str:
    safe = re.sub(r'[^A-Za-z0-9_-]', '-', session)[:40]
    return 'ColabKeepalive-' + safe


def keepalive_argv(session: str, idle_min: int, spawn: str) -> list[str]:
    return [str(CLI_PYTHONW), str(KEEPALIVE), session, str(idle_min), spawn]


def _wait_keepalive(session: str, seconds: float):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        st = keepalive_state(session)
        if st and _pid_alive(int(st.get('pid') or 0)):
            return st
        time.sleep(0.25)
    return None


def _schtasks_spawn(session: str, idle_min: int):
    """One-shot Task Scheduler start. The process is not in the caller's job, so it survives shell exit."""
    task = keepalive_task_name(session)
    # schtasks parses /TR itself; embed quotes so paths with spaces survive. No shell.
    tr = subprocess.list2cmdline(keepalive_argv(session, idle_min, 'schtasks'))
    created = subprocess.run(
        ['schtasks', '/Create', '/F', '/TN', task, '/SC', 'ONCE', '/ST', '23:59', '/RL', 'LIMITED', '/TR', tr],
        capture_output=True, text=True, encoding='utf-8', errors='replace')
    if created.returncode != 0:
        raise SystemExit('schtasks /Create failed:\n%s' % ((created.stdout or '') + (created.stderr or '')))
    ran = subprocess.run(['schtasks', '/Run', '/TN', task], capture_output=True, text=True,
                         encoding='utf-8', errors='replace')
    if ran.returncode != 0:
        raise SystemExit('schtasks /Run failed:\n%s' % ((ran.stdout or '') + (ran.stderr or '')))


def local_mcp(*args: str, timeout: float = 30.0) -> dict:
    """Run the local MCP bridge launcher and return its one-line JSON result (never contains the token)."""
    try:
        done = subprocess.run(
            [sys.executable or 'python', '-X', 'utf8', str(LOCAL_MCP), *args], env=ENV, capture_output=True,
            text=True, encoding='utf-8', errors='replace', stdin=subprocess.DEVNULL, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as err:
        return {'ok': False, 'error': 'local_mcp.py %s failed: %s' % (args[0], err)}
    lines = [line for line in (done.stdout or '').splitlines() if line.strip()]
    if not lines:
        return {'ok': False, 'error': 'local_mcp.py %s printed nothing (exit %d)' % (args[0], done.returncode)}
    try:
        result = json.loads(lines[-1])
    except ValueError:
        return {'ok': False, 'error': 'local_mcp.py %s: %s' % (args[0], lines[-1][:300])}
    return result if isinstance(result, dict) else {'ok': False, 'error': 'local_mcp.py %s: not a JSON object' % args[0]}


def start_local_mcp() -> None:
    """Start the local MCP bridge when a GPU session starts, if it is not already serving.

    Skipped silently unless a valid local_tailscale_ip is configured (or COLAB_LOCAL_MCP_AUTO=1). The launcher
    waits for the port to answer (up to ~8 s) before reporting success, and reports a port conflict instead of
    taking over a service it does not own. A failure never aborts the GPU run.
    """
    if not LOCAL_MCP.is_file():
        return
    if os.environ.get('COLAB_LOCAL_MCP_AUTO') != '1':
        try:
            from local_mcp import tailscale_bind_ip
            reachable = bool(tailscale_bind_ip())
        except Exception:
            reachable = False
        if not reachable:
            return  # no local_tailscale_ip: the cloud runtime could not reach the bridge anyway
    result = local_mcp('start')
    if result.get('ok'):
        print('[colab_cli] local_mcp %s (%s)' % ('started' if result.get('started') else 'already running',
                                                 result.get('url')), flush=True)
    else:
        print('[colab_cli] local_mcp not started: %s' % result.get('error'), flush=True)


def stop_local_mcp(*, account_idle: bool = False) -> None:
    """Stop the shared bridge only after the account confirms that no GPU still needs it."""
    if not LOCAL_MCP.is_file():
        return
    if not account_idle:
        try:
            if usage().get('active') != 0:
                return
        except (Exception, SystemExit):
            print('[colab_cli] local_mcp left running: account idleness could not be confirmed', flush=True)
            return
    result = local_mcp('stop', timeout=15.0)
    if result.get('stopped'):
        print('[colab_cli] local_mcp stopped (pid %s)' % result.get('pid'), flush=True)
    elif not result.get('ok'):
        print('[colab_cli] local_mcp not stopped: %s' % result.get('error'), flush=True)


def start_keepalive(session: str, idle_min: int):
    start_local_mcp()
    st = keepalive_state(session)
    if st and _pid_alive(int(st.get('pid') or 0)):
        print('[colab_cli] keep-alive already running (pid %d)' % st['pid'], flush=True)
        return
    if st:
        (CLI_DIR / ('keepalive-%s.json' % session)).unlink(missing_ok=True)
    if not CLI_PYTHONW.exists():
        raise SystemExit('colab CLI interpreter not found at %s (install with: %s)' % (CLI_PYTHONW, INSTALL_HINT))
    if os.name != 'nt':
        spawn = 'setsid'
        try:
            subprocess.Popen(
                keepalive_argv(session, idle_min, spawn), env=ENV, start_new_session=True,
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, close_fds=True)
        except OSError as err:
            raise SystemExit('keep-alive spawn failed: %s' % err)
    else:
        flags = (getattr(subprocess, 'DETACHED_PROCESS', 0)
                 | getattr(subprocess, 'CREATE_NEW_PROCESS_GROUP', 0)
                 | CREATE_BREAKAWAY_FROM_JOB)
        spawn = 'breakaway'
        proc = None
        try:
            proc = subprocess.Popen(
                keepalive_argv(session, idle_min, 'breakaway'), env=ENV, creationflags=flags,
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, close_fds=True)
        except OSError as err:
            print('[colab_cli] breakaway spawn failed (%s); using schtasks' % err, flush=True)
            proc = None
        if proc is not None:
            time.sleep(1.0)
            if proc.poll() is not None:
                print('[colab_cli] breakaway process exited %s; using schtasks' % proc.returncode, flush=True)
                proc = None
        if proc is None:
            spawn = 'schtasks'
            _schtasks_spawn(session, idle_min)
    st = _wait_keepalive(session, 25)
    if not st:
        log_path = CLI_DIR / ('keepalive-%s.log' % session)
        tail = ''
        try:
            tail = log_path.read_text(encoding='utf-8', errors='replace')[-800:]
        except OSError:
            pass
        raise SystemExit('keep-alive daemon did not stay up (spawn %s). log:\n%s' % (spawn, tail or '(none)'))
    if spawn == 'schtasks':
        # /Run has already detached pythonw. The ONCE task would otherwise stay Ready and fire at 23:59.
        delete_keepalive_task(session)
    print('[colab_cli] keep-alive started via %s (pid %d, stop after %d idle min)' % (spawn, st['pid'], idle_min), flush=True)


def delete_keepalive_task(session: str):
    """Remove the one-shot Task Scheduler entry. Does not kill a process it already started."""
    if os.name != 'nt':
        return
    subprocess.run(
        ['schtasks', '/Delete', '/F', '/TN', keepalive_task_name(session)],
        capture_output=True, text=True, encoding='utf-8', errors='replace')


def keepalive_sessions_in_schtasks_query(text: str) -> list[str]:
    """Session names from `schtasks /Query /FO CSV` lines that are ColabKeepalive-* tasks."""
    found = []
    for match in re.finditer(r'ColabKeepalive-([A-Za-z0-9_-]{1,40})', text or ''):
        name = match.group(1)
        if name not in found:
            found.append(name)
    return found


def keepalive_state_sessions() -> list[str]:
    names = []
    for path in CLI_DIR.glob('keepalive-*.json'):
        name = path.name[len('keepalive-'):-len('.json')]
        if name and name not in names:
            names.append(name)
    return names


def stop_targets(names: list[str], live_sessions: list[str], scheduled: list[str], state_sessions: list[str]) -> list[str]:
    """Who `stop` must clean. With no name or --all, include tasks whose Colab session is already gone."""
    stop_all = not names or names == ['--all']
    if not stop_all:
        return [s for s in names if s and s != '?']
    targets = []
    for session in list(live_sessions) + list(scheduled) + list(state_sessions):
        if session and session != '?' and session not in targets:
            targets.append(session)
    return targets


def _schtasks_query_text() -> str:
    if os.name != 'nt':
        return ''
    queried = subprocess.run(
        ['schtasks', '/Query', '/FO', 'CSV'],
        capture_output=True, text=True, encoding='utf-8', errors='replace')
    return (queried.stdout or '') + '\n' + (queried.stderr or '')


def stop_keepalive(session: str):
    st = keepalive_state(session)
    pid = int(st.get('pid') or 0) if st else 0
    if pid > 0 and _pid_alive(pid):
        if os.name == 'nt':
            subprocess.run(['taskkill', '/F', '/PID', str(pid)], capture_output=True)
        else:
            try:
                os.kill(pid, signal.SIGTERM)
            except OSError:
                pass
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline and _pid_alive(pid):
                time.sleep(0.05)
            if _pid_alive(pid):
                try:
                    os.kill(pid, signal.SIGKILL)
                except OSError:
                    pass
    delete_keepalive_task(session)
    (CLI_DIR / ('keepalive-%s.json' % session)).unlink(missing_ok=True)
    if not keepalive_state_sessions():
        stop_local_mcp()


def _config():
    """The settings, all of them optional; without the Tailscale ones the model is served on the local address only."""
    from colab_kernel import ALL_MODELS
    from secrets_config import FIELDS, load_config
    for spec in ALL_MODELS.values():
        FIELDS.setdefault(spec['drive_key'], (spec['env_key'], spec['placeholder']))
    from secrets_config import runner_config
    # Runs before anything is rented: some of the Tailscale values without the others are a forgotten one, and
    # the machine would come up without the address its owner expects.
    config, missing = runner_config(load_config([])[0])
    if missing:
        raise SystemExit('missing %s in .secrets.json / environment (empty or still a <YOUR_...> placeholder from '
                         '.secrets.example.json); nothing was allocated. Fill in all of the Tailscale values, or none '
                         'to go without a tailnet' % ', '.join(missing))
    return config


def _tailscale_exe() -> str | None:
    found = shutil.which('tailscale')
    if found:
        return found
    if sys.platform == 'darwin':
        for app_root in (Path('/Applications'), Path.home() / 'Applications'):
            cand = app_root / 'Tailscale.app/Contents/MacOS/Tailscale'
            if cand.is_file():
                return str(cand)
    for var in ('ProgramFiles', 'ProgramW6432'):
        base = os.environ.get(var)
        cand = Path(base) / 'Tailscale' / 'tailscale.exe' if base else None
        if cand and cand.is_file():
            return str(cand)
    return None


def _local_tailscale_problem() -> str | None:
    """Why this PC is not on the tailnet, or None. Without it /health and /slots can never be reached."""
    exe = _tailscale_exe()
    if not exe:
        return 'tailscale CLI not found on this PC (install Tailscale and sign in)'
    try:
        r = subprocess.run([exe, 'status', '--json'], capture_output=True, text=True, encoding='utf-8', errors='replace',
                           timeout=20, stdin=subprocess.DEVNULL)
        state = json.loads(r.stdout or '{}').get('BackendState')
    except (OSError, subprocess.SubprocessError, ValueError) as err:
        return 'could not read `tailscale status` (%s)' % type(err).__name__
    if state != 'Running':
        return 'Tailscale on this PC is %s, not Running (open Tailscale and sign in)' % (state or 'unknown')
    return None


def _tailscale_oauth_problem(config: dict) -> str | None:
    """Ask Tailscale for an OAuth token with the configured client, as cell 1 will. Never prints the credentials.

    Only a definite rejection counts. A network error from this PC proves nothing about the VM's route.
    """
    import requests
    try:
        r = requests.post('https://api.tailscale.com/api/v2/oauth/token', timeout=15,
                          data={'client_id': config['ts_client_id'], 'client_secret': config['ts_client_secret']})
    except requests.RequestException as err:
        print('[colab_cli] preflight: could not reach api.tailscale.com from this PC (%s); not treated as a failure'
              % type(err).__name__, flush=True)
        return None
    try:
        token = r.json().get('access_token')
    except ValueError:
        token = None
    if r.status_code == 200 and token:
        return None
    return ('Tailscale rejected the OAuth client (HTTP %d): check ts_client_id / ts_client_secret in .secrets.json '
            'and that the client may write Auth Keys for tag:colab' % r.status_code)


def _installed_colab_cli(site_packages: list) -> str | None:
    """The google-colab-cli version installed in the first of these site-packages that has one, else None."""
    for sp in site_packages:
        for info in sorted(Path(sp).glob('google_colab_cli-*.dist-info')):
            return info.name[len('google_colab_cli-'):-len('.dist-info')]
    return None


def colab_cli_versions() -> dict:
    """google-colab-cli as installed for this repository (the uv tool) and inside Colab-yoga (None: not found)."""
    venv = CLI_PYTHON.parent.parent
    tool = [venv / 'Lib/site-packages'] if os.name == 'nt' else sorted(venv.glob('lib/python3*/site-packages'))
    return {'uv_tool': _installed_colab_cli(tool), 'colab_yoga': _installed_colab_cli([YOGA_DIR / 'site-packages'])}


def colab_cli_version_warnings(versions: dict | None = None) -> list[str]:
    """Version skew that does not stop a start but breaks sign-in later: colab-cli 0.7.6 moved the shared OAuth
    token from ~/.config/colab-cli/token.json into the OS keyring, and the first newer process to run deletes the
    file, so an older install beside a newer one finds no token."""
    v = colab_cli_versions() if versions is None else versions
    warnings = []
    if v['uv_tool'] and v['uv_tool'] != COLAB_CLI_VERSION:
        warnings.append('colab CLI %s is installed, this repository is tested with %s: python -m uv tool install '
                        '--force "google-colab-cli==%s"' % (v['uv_tool'], COLAB_CLI_VERSION, COLAB_CLI_VERSION))
    if v['uv_tool'] and v['colab_yoga'] and v['colab_yoga'] != v['uv_tool']:
        warnings.append('Colab-yoga bundles colab-cli %s but the uv tool is %s: they share one OAuth token, so update '
                        'the older one (Colab-yoga: install a release built for %s)' % (v['colab_yoga'], v['uv_tool'],
                                                                                         COLAB_CLI_VERSION))
    return warnings


def preflight(config: dict, skip: bool = False) -> None:
    """Local checks that otherwise show up only after the G4 is billing. Raises SystemExit before anything is allocated."""
    if skip:
        print('[colab_cli] preflight skipped (--skip-preflight)', flush=True)
        return
    problems = []
    if not CLI_PYTHONW.exists():
        problems.append('colab CLI interpreter not found at %s (the keep-alive daemon runs on it); install: %s'
                        % (CLI_PYTHONW, INSTALL_HINT))
    for check in (_local_tailscale_problem, lambda: _tailscale_oauth_problem(config)) if config['tailnet_fqdn'] else ():
        problem = check()
        if problem:
            problems.append(problem)
    for warning in colab_cli_version_warnings():
        print('[colab_cli] warning: %s' % warning, flush=True)
    if problems:
        raise SystemExit('preflight failed, nothing was allocated:\n  - %s\n(--skip-preflight overrides these checks)'
                         % '\n  - '.join(problems))
    print('[colab_cli] preflight ok (%s)' % ('CLI interpreter, Tailscale online, Tailscale OAuth client'
                                             if config['tailnet_fqdn'] else 'CLI interpreter; no tailnet set'), flush=True)


def _cells(slug: str, config: dict) -> dict:
    from colab_kernel import ALL_MODELS, build_notebook_dict
    nb = build_notebook_dict(ALL_MODELS[slug], config, with_switch=False)
    return {c['metadata']['id']: ''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code'}


def _hf_token() -> str:
    hf = os.environ.get('HF_TOKEN', '').strip()
    hf_file = Path.home() / '.cache/huggingface/token'
    if not hf and hf_file.exists():
        hf = hf_file.read_text(encoding='utf-8').strip()
    return hf


def _cut_frontend(cell: str, where: str) -> str:
    cut = cell.find(CONSOLE_MARKER)
    if cut < 0:
        raise SystemExit('cell-1 console marker not found in %s; colab_kernel.py changed, update CONSOLE_MARKER' % where)
    return cell[:cell.rfind('\n', 0, cut) + 1]


def headless_setup(slug: str, config: dict, idle_min: int) -> str:
    setup = _cut_frontend(_cells(slug, config)['persistent-setup'], 'build_notebook_dict')
    hf = _hf_token()
    prefix = 'import os\nos.environ["HF_TOKEN"] = %s\n' % json.dumps(hf) if hf else ''
    return prefix + setup


def switch_setup(slug: str, config: dict) -> str:
    """headless_setup for a machine that has run another model: the notebook's own switch cell, which stops the old
    server and deletes the other models' files first. Two of the large ones do not fit on one disk."""
    from colab_kernel import ALL_MODELS, SWITCH_TEMPLATE
    payload = {s: {'root_dir': m['root_dir']} for s, m in ALL_MODELS.items()}
    payload[slug].update(alias=ALL_MODELS[slug]['alias'], min_vram_mib=ALL_MODELS[slug]['min_vram_mib'],
                         code=headless_setup(slug, config, 0))
    # The cell leaves a model alone that is served already and that this kernel loaded. Colab-yoga loads outside the
    # kernel, so the name the server gives has to do.
    ours = "if globals().get('SPEC', {}).get('slug') != %r:\n    SPEC = {'slug': %r}\n" % (slug, slug)
    return ours + (SWITCH_TEMPLATE.replace('__DEFAULT__', repr(slug)).replace('__OPTIONS__', json.dumps([slug]))
                   .replace('__PAYLOAD__', repr(payload)))


def notebook_path(slug: str) -> Path:
    """The private build in notebooks/private/ when there is one, else notebooks/ (older private builds and the
    committed sanitized notebooks live there). The path returned for a missing file is the private one."""
    from colab_kernel import ALL_MODELS
    name = ALL_MODELS[slug]['notebook']
    for folder in (PRIVATE_NOTEBOOKS, NOTEBOOKS):
        if (folder / name).exists():
            return folder / name
    return PRIVATE_NOTEBOOKS / name


def notebook_first_cell(slug: str) -> str:
    """First code cell of the model's notebook (see notebook_path), frontend tail removed. Does not rebuild the kernel."""
    path = notebook_path(slug)
    if not path.exists():
        raise SystemExit('notebook not found: %s; generate a private build first with: '
                         'python -X utf8 scripts/colab_kernel.py %s' % (path, slug))
    nb = json.loads(path.read_text(encoding='utf-8'))
    for cell in nb.get('cells') or []:
        if cell.get('cell_type') != 'code':
            continue
        src = cell.get('source') or ''
        text = ''.join(src) if isinstance(src, list) else src
        return _cut_frontend(text, path.name)
    raise SystemExit('no code cell in %s' % path.name)


def launch_exec_code(cell: str) -> str:
    """Cell source run inside the kernel. LAUNCH_DETACHED=1 makes the cell return once llama-server is spawned."""
    hf = _hf_token()
    prefix = 'import os\nos.environ["LAUNCH_DETACHED"] = "1"\n'
    if hf:
        prefix += 'os.environ["HF_TOKEN"] = %s\n' % json.dumps(hf)
    return prefix + cell


def _told_waiting(attempt: int, waited_s: float, _next_s: float, why: colab_account.Problem) -> None:
    if attempt <= 3 or attempt % 10 == 0:
        print('[colab_cli] no machine yet (%s), asked %d times in %.0f min' % (why.value, attempt, waited_s / 60), flush=True)


def _ensure_session(slug: str, gpu: str, wait_s: float = 0) -> tuple[str, str, bool]:
    """(session, endpoint, created): the machine of this type that is already there, under the name it has, else a
    new one. One process at a time: two that wait would each get a machine the moment there are some again."""
    import filelock
    machine_files.home().mkdir(parents=True, exist_ok=True)
    try:
        with filelock.FileLock(machine_files.home() / 'rent.lock', timeout=0):
            return _find_or_rent(slug, gpu, wait_s)
    except filelock.Timeout:
        raise SystemExit('another `up` is already asking for a machine; nothing was rented by this one') from None


def _find_or_rent(slug: str, gpu: str, wait_s: float) -> tuple[str, str, bool]:
    there = [m for m in colab_account.snapshot().machines if m.gpu == gpu.upper()]
    named = [m for m in there if m.names]
    mine = next((m for m in named if slug in m.names), named[0] if len(named) == 1 else None)
    if mine:
        session = slug if slug in mine.names else mine.name
        print('[colab_cli] reusing the %s that is already there (session %s)' % (mine.gpu, session), flush=True)
        return session, mine.endpoint, False
    if there:
        raise SystemExit('there is already a %s on this account that this PC cannot tell apart or did not start (%s); '
                         'nothing was rented. See `colab-llm status`; `colab-llm down <id>` releases one' % (
                             gpu.upper(), ', '.join(m.name or m.endpoint for m in there)))
    print('[colab_cli] asking Colab for a %s' % gpu.upper(), flush=True)
    ours = ''
    try:
        ours = colab_account.rent(gpu.upper(), slug, **({'wait_s': wait_s} if wait_s else colab_account.BRIEFLY), told=_told_waiting).endpoint
    except colab_account.AccountError as err:
        ours = err.stuck
        raise
    finally:
        if ours:
            machine_files.save_use(machine_files.Use(ours, gpu.upper(), time.time(), time.time()))
    print('[colab_cli] rented %s (session %s), billing starts now' % (ours, slug), flush=True)
    return slug, ours, True


def _keepalive_running(session: str) -> bool:
    st = keepalive_state(session)
    return bool(st and _pid_alive(int(st.get('pid') or 0)))


def _release_session(session: str) -> bool:
    """Give back the machine of this name and no other; says so when it still bills."""
    try:
        left = release_machines([m for m in colab_account.snapshot().machines if session in m.names])
    except colab_account.AccountError as err:
        left = [explain(err)]
    if left:
        print('[colab_cli] NOT released, it may still bill: %s. Run `colab-llm down`, or end it at '
              'https://colab.research.google.com > Runtime > Manage sessions' % left[0], flush=True)
    return not left


def _abandon(slug: str, state: dict, reason: str, keep: bool = False) -> None:
    """Failure path shared by start and launch; runs at most once per command.

    Only a runtime this command allocated (state['created']) is released. A reused session, such as the one
    Colab-yoga owns, keeps running: the failure is reported, and only a keep-alive daemon started here is
    taken down again so its idle guard cannot later stop somebody else's session.
    """
    if state.get('released') or keep or not state.get('ensured'):
        return  # nothing to undo before the session exists
    state['released'] = True
    session = state.get('session', slug)
    if state.get('created'):
        print('[colab_cli] %s; releasing the runtime so a failed run does not keep burning CU' % reason, flush=True)
        _release_session(session)
        return
    print('[colab_cli] %s; the reused session %s keeps running (stop it with: stop %s)' % (reason, session, session), flush=True)
    if state.get('keepalive_started'):
        stop_keepalive(session)


def _begin_keepalive(session: str, idle_min: int, state: dict) -> None:
    running = _keepalive_running(session)
    if session in YOGA_SESSION_NAMES and not running:
        print('[colab_cli] Colab-yoga keeps this machine; how long is set there', flush=True)
        return
    state['keepalive_started'] = not running
    start_keepalive(session, idle_min)


def cmd_launch(slug: str, gpu: str, idle_min: int, skip_preflight: bool = False):
    """new --gpu, start the TFE daemon, exec the notebook's first cell in the kernel, poll /health.

    Every failure after this call allocated the runtime releases it, whether it comes back as a return code
    or as an exception including Ctrl-C (same rule as cmd_start). A session that was reused is left running.
    """
    state = {'created': False, 'ensured': False, 'released': False, 'keepalive_started': False}
    try:
        rc = _cmd_launch(slug, gpu, idle_min, state, skip_preflight)
    except BaseException as err:
        _abandon(slug, state, 'unexpected %s' % type(err).__name__)
        raise
    if rc:
        _abandon(slug, state, 'launch failed')
    return rc


def _cmd_launch(slug: str, gpu: str, idle_min: int, state: dict, skip_preflight: bool = False):
    import requests
    from colab_kernel import ALL_MODELS
    config = _config()
    if not config['tailnet_fqdn']:
        raise SystemExit('launch watches the model over the tailnet and needs the Tailscale settings; `colab-llm up` does without')
    cell_exec_code = launch_exec_code(notebook_first_cell(slug))
    from secrets_config import FIELDS, REQUIRED
    stale = [f for f in REQUIRED if FIELDS[f][1] in cell_exec_code]
    if stale:
        # Only the four required values matter; an unset optional field (file bridge IP, Drive ids) is fine.
        raise SystemExit(
            'notebook %s still holds sanitized <YOUR_...> placeholders (%s); '
            'generate a private build first with: python -X utf8 scripts/colab_kernel.py %s' % (
                ALL_MODELS[slug]['notebook'], ', '.join(stale), slug))
    preflight(config, skip_preflight)
    # The Tailscale Service publishes raw TCP :443 to llama-server. HTTPS on that name never returns 200.
    health = 'http://%s:443/health' % config['tailnet_fqdn']
    before = usage()
    info = {'balance_before': before['balance'], 'active_before': before['active']}
    cmd_launch.last = info
    print('[colab_cli] balance %.2f CU, %d active' % (before['balance'] or 0, before['active']), flush=True)
    t_assign = time.monotonic()
    info['assign_begin'] = time.time()
    print('[colab_cli] assign_begin epoch=%.3f wall=%s' % (info['assign_begin'], time.strftime('%Y-%m-%d %H:%M:%S')), flush=True)
    session, endpoint, state['created'] = _ensure_session(slug, gpu)
    state['ensured'], state['session'] = True, session
    assign_s = time.monotonic() - t_assign
    info['assign_s'] = assign_s
    info['assign_done'] = time.time()
    print('[colab_cli] assign_done %.1fs epoch=%.3f wall=%s' % (assign_s, info['assign_done'], time.strftime('%Y-%m-%d %H:%M:%S')), flush=True)
    t0 = time.monotonic()
    try:
        _begin_keepalive(session, idle_min, state)
    except SystemExit as err:
        print('[colab_cli] %s' % err, flush=True)
        _abandon(slug, state, 'keep-alive failed')
        raise
    t_exec = time.monotonic()
    with machine_files.loading(endpoint):
        rc = exec_stream(session, cell_exec_code, timeout_s=3600)
    exec_s = time.monotonic() - t_exec
    info['exec_s'] = exec_s
    print('[colab_cli] exec_returned %.1fs rc=%s wall=%s' % (exec_s, rc, time.strftime('%Y-%m-%d %H:%M:%S')), flush=True)
    if rc != 0:
        print('[colab_cli] launch exec failed rc=%s' % rc, flush=True)
        return 1
    alive = 1
    for _ in range(3):
        alive = exec_stream(session, 'print("KERNEL_ALIVE", __import__("os").getpid())\n', timeout_s=90)
        if alive == 0:
            break
        time.sleep(2)
    print('[colab_cli] kernel_after_exec %s' % ('alive' if alive == 0 else 'dead rc=%s' % alive), flush=True)
    if alive != 0:
        return 1
    last = None
    while time.monotonic() - t0 < 3600:
        try:
            response = requests.get(health, timeout=10)
            if response.status_code == 200:
                try:
                    body = response.json()
                except Exception:
                    body = {}
                if isinstance(body, dict) and body.get('loaded') is False:
                    last = 'HTTP 200 (loaded=false)'
                else:
                    info['exec_start_to_health'] = time.monotonic() - t0
                    info['assign_to_health'] = time.monotonic() - t_assign
                    info['ready_epoch'] = time.time()
                    print('[colab_cli] ready %s exec_start_to_health=%.0fs assign_to_health=%.0fs wall=%s' % (
                        health, info['exec_start_to_health'], info['assign_to_health'], time.strftime('%Y-%m-%d %H:%M:%S')), flush=True)
                    _refresh_magpie_plugin()
                    return 0
            else:
                last = 'HTTP %s' % response.status_code
        except Exception as err:
            last = str(err)
        time.sleep(5)
    print('[colab_cli] launch health timeout: %s' % last, flush=True)
    return 1


def service_address(config: dict, session: str) -> str | None:
    """Where this PC reaches the model: the tailnet name when one is set, else the keep-alive process's local address."""
    if config['tailnet_fqdn']:
        return 'http://%s:443' % config['tailnet_fqdn']
    return (keepalive_state(session) or {}).get('address')


def remote_check(config: dict, slug: str, session: str | None = None) -> bool:
    import requests
    from colab_kernel import ALL_MODELS
    session = session or slug
    if not config['tailnet_fqdn'] and not _keepalive_running(session):
        return True  # Colab-yoga keeps it and has an address of its own; the cell has already waited for the model
    hdr = {'Authorization': 'Bearer ' + config['api_key']}
    last = None
    for _ in range(30):
        base = service_address(config, session)
        try:
            if not base:
                raise ConnectionError('the local port is taken by another program')
            ids = [m['id'] for m in requests.get(base + '/v1/models', headers=hdr, timeout=10).json()['data']]
            print('[colab_cli] %s/v1/models -> %s' % (base, ids), flush=True)
            return ALL_MODELS[slug]['alias'] in ids
        except Exception as err:
            last = err
            time.sleep(5)
    print('[colab_cli] the model runs but cannot be reached from here: %s' % last, flush=True)
    return False


def _refresh_magpie_plugin() -> None:
    """Best-effort refresh of the native magpie-colab-yoga plugin cache (never writes providers.json)."""
    try:
        from colab_kernel import refresh_magpie_plugin
        refresh_magpie_plugin()
    except Exception as err:
        print('[colab_cli] Magpie plugin refresh skipped: %s' % err, flush=True)


def _serves(slug: str, session: str) -> bool:
    """The keep-alive process saw this very model loaded, less than three minutes ago."""
    from colab_kernel import ALL_MODELS
    st = keepalive_state(session) or {}
    fresh = time.time() - (CLI_DIR / ('keepalive-%s.json' % session)).stat().st_mtime < 180 if st else False
    return fresh and _keepalive_running(session) and bool(st.get('loaded')) and st.get('model') == ALL_MODELS[slug]['alias']


def cmd_start(slug: str, gpu: str, idle_min: int, verify: bool, keep_on_fail: bool, skip_preflight: bool = False,
              wait_s: float = 0, keep: machine_files.Keep | None = None):
    config = _config()
    code = headless_setup(slug, config, idle_min)
    preflight(config, skip_preflight)
    before = usage()
    print('[colab_cli] balance %.2f CU, %d active' % (before['balance'] or 0, before['active']), flush=True)
    state = {'created': False, 'ensured': False, 'released': False, 'keepalive_started': False}
    session, endpoint, state['created'] = _ensure_session(slug, gpu, wait_s)
    state['ensured'], state['session'] = True, session

    def release(reason: str):
        _abandon(slug, state, reason, keep=keep_on_fail)

    try:
        try:
            if keep is not None:
                machine_files.save_keep(endpoint, keep)
            _begin_keepalive(session, idle_min, state)  # before the long download: without the kernel heartbeat the VM is reclaimed in ~20 min
        except SystemExit as err:
            print('[colab_cli] %s' % err, flush=True)
            release('keep-alive failed')
            raise
        t0 = time.monotonic()
        if not state['created'] and _serves(slug, session):
            print('[colab_cli] %s is already being served' % slug, flush=True)
            return 0
        if not state['created']:
            code = switch_setup(slug, config)
        with machine_files.loading(endpoint):
            rc = exec_stream(session, code, timeout_s=3600)
        ok = rc == 0 and remote_check(config, slug, session)
        if ok and verify:
            ok = exec_stream(session, _cells(slug, config)['verify-' + slug], timeout_s=1800) == 0
        try:
            after = usage()
            account = ' | balance %.2f CU | rate %.2f CU/h' % (after['balance'], after['rate'])
        except colab_account.AccountError as err:  # no reason to give up a model that runs
            account = ' | balance unknown: %s' % explain(err)
        print('[colab_cli] start %s in %.0fs%s' % ('OK' if ok else 'FAILED', time.monotonic() - t0, account), flush=True)
        if ok:
            _refresh_magpie_plugin()
        else:
            release('start failed')
        return 0 if ok else 1
    except BaseException as err:
        # Anything unexpected after the runtime exists (UnicodeEncodeError on a console, a dead network,
        # Ctrl-C) must not strand a billed G4. Only a runtime this call allocated is released; a reused one
        # (for example Colab-yoga's) keeps running and is reported instead.
        release('unexpected %s' % type(err).__name__)
        raise


def cmd_verify(slug: str):
    names = [s for s in sessions() if s != '?']
    session = slug if slug in names or len(names) != 1 else names[0]
    return exec_stream(session, _cells(slug, _config())['verify-' + slug], timeout_s=1800)


def cmd_status():
    now = colab_account.snapshot()
    print('Active assignments: %d | Burn rate: %.2f CU/h | Balance: %.2f CU' % (len(now.machines), now.rate, now.balance))
    for s in [name for m in now.machines for name in m.names or ('?',)]:
        if s == '?':
            print('--- session without a local name (stop it with: stop --all)')
            continue
        st = keepalive_state(s)
        if st and _pid_alive(st['pid']):
            print('--- session %s | keep-alive pid %d, %d pings, idle %.1f/%.0f min, last %s' % (
                s, st['pid'], st['pings'], st['idle_min'], st['limit_min'], st['time']))
        else:
            print('--- session %s | NO keep-alive running: it will be reclaimed within ~20 min '
                  '(restart with: start %s, or stop it)' % (s, s))


def _in_background(fn):
    """Start fn on a thread now; the returned callable joins it and returns the result or re-raises its error."""
    box = {}

    def run():
        try:
            box['value'] = fn()
        except BaseException as err:
            box['error'] = err

    worker = threading.Thread(target=run, daemon=True)
    worker.start()

    def wait():
        worker.join()
        if 'error' in box:
            raise box['error']
        return box.get('value')

    return wait


def _release_leftovers(u: dict) -> dict:
    """Free every assignment that is still there, named or not; returns the fresh usage().

    1. The official unassign for each endpoint. 2. colab_sync --release-all: Colab's /tun/m endpoints through a
    signed-in Edge tab (needs a browser driver, see references/setup-and-yoga.md).
    Anything still active afterwards is for the person: Colab web page > Runtime > Manage sessions.
    """
    endpoints = [endpoint for _, endpoint in session_endpoints()]
    print('[colab_cli] %d assignment(s) left, releasing by endpoint' % len(endpoints), flush=True)
    colab_account.release(endpoints)
    u = usage()
    if u['active']:
        print('[colab_cli] %d assignment(s) left, trying colab_sync --release-all (needs a signed-in Edge tab)' % u['active'], flush=True)
        subprocess.run([sys.executable, '-X', 'utf8', str(Path(__file__).with_name('colab_sync.py')), '--release-all'], env=ENV)
        u = usage()
    if u['active']:
        print('[colab_cli] still %d active: open https://colab.research.google.com > Runtime > Manage sessions and '
              'terminate them there' % u['active'], flush=True)
    return u


UNNAMED_RECHECK_S = 5


def release_unnamed(sleep=None) -> list[str]:
    """Release the "[?]" assignments, by endpoint, and nothing else. Returns the endpoints it released.

    Never calls stop_all and never touches an assignment that has a local name (a model session, Colab-yoga's
    easycolab). An endpoint counts as unnamed only when it shows as "[?]" in two listings a few seconds apart:
    a session that is being created is assigned on Colab a moment before its local name is written.
    """
    first = unnamed_endpoints()
    if not first:
        return []
    (sleep or time.sleep)(UNNAMED_RECHECK_S)
    confirmed = [ep for ep in unnamed_endpoints() if ep in first]
    if confirmed:
        print('[colab_cli] releasing %d unnamed [?] assignment(s) by endpoint: %s' % (len(confirmed), ', '.join(confirmed)), flush=True)
        colab_account.release(confirmed)
    return confirmed


def release_machines(machines: list[colab_account.Machine]) -> list[str]:
    """Give back exactly these; returns the endpoints Colab did not confirm. A machine that stays keeps its keeper."""
    left = colab_account.release([m.endpoint for m in machines])
    for name in [n for m in machines if m.endpoint not in left for n in m.names]:
        stop_keepalive(name)
    if not colab_account.snapshot().machines:
        stop_local_mcp(account_idle=True)
        _refresh_magpie_plugin()
    return left


def cmd_stop(names: list[str]):
    stop_all = not names or names == ['--all']
    live, scheduled, state_sessions = [], [], []
    if stop_all:
        # `schtasks /Query` (slow) and `colab sessions` do not depend on each other. Only a non-colab command
        # overlaps: two account requests at once could race on the saved OAuth token, which is rewritten on refresh.
        scheduled_text = _in_background(_schtasks_query_text)
        live = sessions()
        scheduled = keepalive_sessions_in_schtasks_query(scheduled_text())
        state_sessions = keepalive_state_sessions()
    named = [s for s in stop_targets(names, live, scheduled, state_sessions) if s != '?']
    # Every daemon goes first (taskkill + schtasks /Delete each, in parallel), then the sessions are stopped.
    for wait in [_in_background(lambda s=s: stop_keepalive(s)) for s in named]:
        wait()
    if named:
        endpoints = [endpoint for name, endpoint in session_endpoints() if name in named]
        left = colab_account.release(endpoints)
        print('[colab_cli] released %d of %d machine(s): %s' % (len(endpoints) - len(left), len(endpoints), ', '.join(named)), flush=True)
    for _ in range(5):
        u = usage()
        if u['active'] == 0 and not u['rate']:
            break
        time.sleep(3)
    if u['active'] and stop_all:
        # Assignments the CLI has no local name for ("[?]") cannot be stopped by name.
        u = _release_leftovers(u)
    elif u['active']:
        # Stopping one name never escalates to the whole account (_release_leftovers would free Colab-yoga's session
        # too). It only sweeps the "[?]" assignments nobody on this PC has a name for, by endpoint, then re-checks.
        left = []
        if release_unnamed():
            for _ in range(4):
                u, left = usage(), unnamed_endpoints()
                if not left and u['active'] == 0:
                    break
                time.sleep(3)
        if left:
            print('[colab_cli] %d unnamed [?] assignment(s) could not be released: %s. Terminate them at '
                  'https://colab.research.google.com > Runtime > Manage sessions.' % (len(left), ', '.join(left)), flush=True)
        elif u['active']:
            print('[colab_cli] %d assignment(s) still active after stopping %s; each has a local name (another session, '
                  'e.g. Colab-yoga), so it was left running. `stop --all` releases every assignment on the account, '
                  'so run it only when none of them is wanted.' % (u['active'], ', '.join(named) or 'nothing'), flush=True)
    if u['active'] == 0:
        stop_local_mcp(account_idle=True)
        _refresh_magpie_plugin()
    print('Active assignments: %d | Burn rate: %.2f CU/h | Balance: %.2f CU' % (u['active'], u['rate'] or 0, u['balance'] or 0))
    return 0 if u['active'] == 0 else 1


def _default_local_appdata() -> Path:
    local = os.environ.get('LOCALAPPDATA')
    if local:
        return Path(local)
    if sys.platform == 'darwin':
        return Path.home() / 'Library/Application Support'
    if os.name != 'nt':
        return Path(os.environ.get('XDG_DATA_HOME') or str(Path.home() / '.local/share'))
    return Path.home() / 'AppData/Local'


def resolve_yoga_dir() -> Path:
    """Colab-yoga (https://github.com/incredible404-rgb/Colab-yoga) app dir, first match wins.

    1) COLAB_YOGA_DIR; 2) "appDir" of <local>/Colab-yoga/install.json when it holds
    bridge/colab_yoga_bridge.py (portable build unzipped anywhere); 3) <local>/Programs/Colab-yoga
    (<local> is %LOCALAPPDATA% on Windows, ~/Library/Application Support on macOS).
    """
    env = os.environ.get('COLAB_YOGA_DIR')
    if env:
        return Path(env)
    local = _default_local_appdata()
    try:
        app_dir = json.loads((local / 'Colab-yoga' / 'install.json').read_text(encoding='utf-8')).get('appDir')
    except (OSError, ValueError, AttributeError):
        app_dir = None
    if isinstance(app_dir, str) and app_dir.strip() and (Path(app_dir) / 'bridge/colab_yoga_bridge.py').is_file():
        return Path(app_dir)
    return local / 'Programs' / 'Colab-yoga'


# Resolved once at import; tests patch YOGA_DIR / YOGA_EXE / YOGA_PY / YOGA_BRIDGE directly.
YOGA_DIR = resolve_yoga_dir()
if sys.platform == 'darwin':
    YOGA_EXE = YOGA_DIR / 'Colab-yoga.app'
    YOGA_PY = YOGA_DIR / 'runtime/bin/python3'
elif os.name != 'nt':
    YOGA_EXE = YOGA_DIR / 'Colab-yoga'
    YOGA_PY = YOGA_DIR / 'runtime/bin/python3'
else:
    YOGA_EXE = YOGA_DIR / 'Colab-yoga.exe'
    YOGA_PY = YOGA_DIR / 'runtime/python.exe'
YOGA_BRIDGE = YOGA_DIR / 'bridge/colab_yoga_bridge.py'
# Name under which the Colab-yoga bridge registers its session in ~/.config/colab-cli/sessions.json.
# Its current build still writes 'easycolab' (an inherited string, not an install path); both are accepted.
YOGA_SESSION_NAMES = ('colab-yoga', 'easycolab')


def run_streamed(argv: list[str]) -> tuple[int, str]:
    """Run argv with output echoed live and also returned (the bridge wake takes minutes; the log must not wait)."""
    proc = subprocess.Popen(argv, env=ENV, text=True, encoding='utf-8', errors='replace', stdin=subprocess.DEVNULL,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    lines = []
    for line in proc.stdout:
        print(line, end='', flush=True)
        lines.append(line)
    return proc.wait(), ''.join(lines)


def wake_succeeded(text: str) -> bool:
    return any(line.strip().startswith('WAKE_URL:') for line in (text or '').splitlines())


def cmd_yoga(rest: list[str]) -> int:
    if not YOGA_EXE.exists():
        install_loc = ('~/Library/Application Support/Programs/Colab-yoga'
                       if sys.platform == 'darwin' else r'%LOCALAPPDATA%\Programs\Colab-yoga')
        raise SystemExit(
            'Colab-yoga not found at %s\n'
            'Install it from https://github.com/incredible404-rgb/Colab-yoga (tray app; it installs to '
            '%s), or set COLAB_YOGA_DIR to an existing install. '
            'Colab-yoga is optional: start/launch/status/stop work without it.' % (YOGA_EXE, install_loc))
    opt = lambda flag, default: rest[rest.index(flag) + 1] if flag in rest else default  # noqa: E731
    pos = [a for i, a in enumerate(rest) if not a.startswith('-') and (i == 0 or rest[i - 1] not in ('--gpu', '--idle-min'))]
    sub = pos[0] if pos else 'gui'
    if sub == 'gui':
        if sys.platform == 'darwin' and YOGA_EXE.suffix == '.app':
            subprocess.Popen(['open', '-a', str(YOGA_EXE)], cwd=str(YOGA_DIR))
        else:
            subprocess.Popen([str(YOGA_EXE)], cwd=str(YOGA_DIR))
        print('[colab_cli] Colab-yoga GUI launched (%s)' % YOGA_EXE, flush=True)
        return 0
    if sub == 'status':
        return subprocess.run([str(YOGA_PY), '-u', str(YOGA_BRIDGE), 'auth_status'], env=ENV).returncode
    if sub == 'stop':
        return cmd_stop(['--all'])
    if sub == 'wake':
        gpu = opt('--gpu', 'G4')
        idle_min = int(opt('--idle-min', 45))
        rc, text = run_streamed([str(YOGA_PY), '-u', str(YOGA_BRIDGE), 'wake', '--gpu', gpu])
        # The bridge's wrapper exits 0 even when the wake failed (it prints WAKE_ERROR: ...), so success is the
        # WAKE_URL: line it prints once the server is up. A bridge that also returns non-zero on failure is fine.
        if rc != 0 or not wake_succeeded(text):
            print('[colab_cli] yoga wake did not report WAKE_URL; no keep-alive started. If a runtime was allocated, '
                  'check `status` and stop it if unwanted.', flush=True)
            return rc or 1
        active = [s for s in sessions() if s != '?']
        target = next((n for n in YOGA_SESSION_NAMES if n in active), active[0] if active else None)
        if target:
            start_keepalive(target, idle_min)
        return 0
    raise SystemExit('unknown yoga action %s (expected: gui | wake | status | stop)' % sub)


def main(argv: list[str]):
    force_utf8()
    if not argv or argv[0] in ('-h', '--help'):
        print(__doc__)
        return 0
    cmd, rest = argv[0], argv[1:]
    opt = lambda flag, default: rest[rest.index(flag) + 1] if flag in rest else default  # noqa: E731
    pos = [a for i, a in enumerate(rest) if not a.startswith('-') and (i == 0 or rest[i - 1] not in ('--gpu', '--idle-min'))]
    if cmd in ('yoga', 'colab-yoga', 'easycolab'):  # 'easycolab' is the pre-rename alias, kept for old scripts
        return cmd_yoga(rest)
    if cmd in ('start', 'verify', 'launch'):
        from colab_kernel import ALL_MODELS, MODELS
        slug = pos[0] if pos else next(iter(MODELS))
        if slug not in ALL_MODELS:
            raise SystemExit('slug required, one of: %s (archived: %s)' % (', '.join(MODELS), ', '.join(ALL_MODELS)))
        if cmd == 'verify':
            return cmd_verify(slug)
        if cmd == 'launch':
            return cmd_launch(slug, opt('--gpu', 'G4'), int(opt('--idle-min', 45)), '--skip-preflight' in rest)
        return cmd_start(slug, opt('--gpu', 'G4'), int(opt('--idle-min', 45)),
                         '--no-verify' not in rest, '--keep-on-fail' in rest, '--skip-preflight' in rest)
    if cmd == 'status':
        return cmd_status()
    if cmd == 'stop':
        return cmd_stop(pos or (['--all'] if '--all' in rest else []))
    raise SystemExit('unknown command %s' % cmd)


def run(argv: list[str]) -> int:
    """main() in the Python that has google-colab-cli, its errors as one line, and the update notice after it."""
    if not prefer_official_package() and CLI_PYTHON.exists() and Path(sys.executable).resolve() != CLI_PYTHON.resolve():
        try:
            return subprocess.run([str(CLI_PYTHON), '-X', 'utf8', str(Path(__file__).with_name('colab_cli.py')), *argv]).returncode
        except KeyboardInterrupt:  # the child got it too, and has cleaned up
            return 130
    try:
        return main(argv) or 0
    except colab_account.AccountError as err:
        raise SystemExit(explain(err)) from err
    finally:  # also after a command that ended with SystemExit
        if argv and argv[0] not in ('-h', '--help'):
            import update_notice
            update_notice.show()
