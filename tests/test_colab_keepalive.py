"""Unit tests for TFE keep-alive classification, idle detection, and launch detach."""
import ast
import contextlib
import inspect
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest import mock

import requests

import colab_service
import colab_keepalive as ka


def setUpModule():
    # Lifecycle integration has its own isolated tests; these offline suites must not stop the user's bridge.
    patcher = mock.patch.object(colab_service, 'local_mcp', return_value={'ok': True})
    patcher.start()
    unittest.addModuleCleanup(patcher.stop)


class PingClassifyTests(unittest.TestCase):
    def test_read_timeout_is_success(self):
        self.assertEqual(ka.classify_ping(None, requests.exceptions.ReadTimeout('timed out')), 'ok')

    def test_connect_timeout_is_transient(self):
        err = requests.exceptions.ConnectTimeout('connect timed out')
        self.assertEqual(ka.classify_ping(None, err), 'transient')

    def test_http_status(self):
        self.assertEqual(ka.classify_ping(200, None), 'ok')
        self.assertEqual(ka.classify_ping(204, None), 'ok')
        self.assertEqual(ka.classify_ping(404, None), 'http_4xx')
        self.assertEqual(ka.classify_ping(401, None), 'http_4xx')
        self.assertEqual(ka.classify_ping(503, None), 'transient')

    def test_url(self):
        self.assertEqual(
            ka.keep_alive_url('https://colab.research.google.com', 'gpu-g4-s-example'),
            'https://colab.research.google.com/tun/m/gpu-g4-s-example/keep-alive/')


class OAuthPersistTests(unittest.TestCase):
    """A refreshed token goes to the colab CLI's keyring entry (colab-cli >= 0.7.6), never to token.json."""

    def setUp(self):
        self.saved = {}
        fake_keyring = types.SimpleNamespace(set_password=lambda *a: self.saved.__setitem__(a[:2], a[2]))
        fake_auth = types.SimpleNamespace(KEYRING_SERVICE_NAME='google-colab-cli', KEYRING_USERNAME='oauth_token')
        # CI has no google-auth; the daemon only needs Request from it here.
        fake_requests = types.SimpleNamespace(Request=mock.Mock())
        google = types.ModuleType('google')
        google.auth = types.ModuleType('google.auth')
        google.auth.transport = types.ModuleType('google.auth.transport')
        google.auth.transport.requests = fake_requests
        patcher = mock.patch.dict(sys.modules, {
            'keyring': fake_keyring, 'colab_cli.auth': fake_auth, 'google': google, 'google.auth': google.auth,
            'google.auth.transport': google.auth.transport, 'google.auth.transport.requests': fake_requests})
        patcher.start()
        self.addCleanup(patcher.stop)
        home = tempfile.TemporaryDirectory()
        self.addCleanup(home.cleanup)
        self.home = Path(home.name)
        home_patch = mock.patch.object(Path, 'home', return_value=self.home)
        home_patch.start()
        self.addCleanup(home_patch.stop)

    def _client(self, expired=True):
        creds = mock.Mock(refresh_token='r', expired=expired)
        creds.to_json.return_value = '{"token": "fresh"}'
        return types.SimpleNamespace(session=types.SimpleNamespace(credentials=creds)), creds

    def test_refresh_saves_to_the_cli_keyring_entry_only(self):
        client, creds = self._client()
        ka.refresh_oauth(client, lambda msg: None)
        creds.refresh.assert_called_once()
        self.assertEqual(self.saved, {('google-colab-cli', 'oauth_token'): '{"token": "fresh"}'})
        self.assertFalse((self.home / '.config/colab-cli/token.json').exists())

    def test_unexpired_token_is_left_alone(self):
        client, creds = self._client(expired=False)
        ka.refresh_oauth(client, lambda msg: None)
        creds.refresh.assert_not_called()
        self.assertEqual(self.saved, {})

    def test_a_failed_save_is_logged_and_the_daemon_goes_on(self):
        client, creds = self._client(expired=False)
        logs = []
        with mock.patch.dict(sys.modules, {'colab_cli.auth': types.SimpleNamespace()}):  # 0.7.5: no KEYRING_*
            self.assertTrue(ka.force_refresh_oauth(client, logs.append))
        creds.refresh.assert_called_once()
        self.assertTrue(any('not saved' in line for line in logs), logs)
        self.assertEqual(self.saved, {})

    def test_force_refresh_after_401_saves_too(self):
        client, _ = self._client(expired=False)
        self.assertTrue(ka.force_refresh_oauth(client, lambda msg: None))
        self.assertIn(('google-colab-cli', 'oauth_token'), self.saved)


class IdleTests(unittest.TestCase):
    def test_first_sample_starts_the_clock(self):
        active, fp = ka.inference_active([{'is_processing': False, 'n_past': 10}], None)
        self.assertTrue(active)
        self.assertEqual(fp[1], 10)

    def test_unchanged_slot_is_idle(self):
        _, fp = ka.inference_active([{'is_processing': False, 'n_past': 10}], None)
        active, fp2 = ka.inference_active([{'is_processing': False, 'n_past': 10}], fp)
        self.assertFalse(active)
        self.assertEqual(fp2, fp)

    def test_processing_or_token_change_or_timestamp(self):
        _, fp = ka.inference_active([{'is_processing': False, 'n_past': 10}], None)
        self.assertTrue(ka.inference_active([{'is_processing': True, 'n_past': 10}], fp)[0])
        self.assertTrue(ka.inference_active([{'is_processing': False, 'n_past': 11}], fp)[0])
        self.assertTrue(ka.inference_active(
            [{'is_processing': False, 'n_past': 10, 'last_request_time': '2026-11-06T12:00:00Z'}], fp)[0])

    def test_strata_v1_status_counts_identical_short_requests(self):
        slot = [{'id': 0, 'n_ctx': 262144, 'is_processing': False, 'n_prompt_tokens': 42}]
        self.assertTrue(ka._needs_strata_status(slot))
        self.assertFalse(ka._needs_strata_status([{'id': 0, 'is_processing': False, 'n_past': 42}]))
        active, fp = ka.inference_active(slot, None, status={'activity': {'requests': 3, 'in_flight': 0, 'last_request_at': 100}})
        self.assertTrue(active)
        active2, fp2 = ka.inference_active(slot, fp, status={'activity': {'requests': 3, 'in_flight': 0, 'last_request_at': 100}})
        self.assertFalse(active2)
        active3, _ = ka.inference_active(slot, fp2, status={'activity': {'requests': 4, 'in_flight': 0, 'last_request_at': 105}})
        self.assertTrue(active3)
        active4, _ = ka.inference_active(slot, fp2, status={'activity': {'requests': 3, 'in_flight': 1, 'last_request_at': 100}})
        self.assertTrue(active4)


class KernelBeatTests(unittest.TestCase):
    def test_yoga_activity_uses_minimal_health_without_requesting_private_status(self):
        payload = {'ok': True, 'idle_remaining_seconds': 900, 'is_downloading': True,
                   'is_loading_vram': False, 'llm_online': True, 'idle_timeout_minutes': 30}
        opener = mock.Mock()
        opener.open.return_value = io.BytesIO(json.dumps(payload).encode())
        output = io.StringIO()
        with mock.patch('builtins.open', mock.mock_open()), \
                mock.patch('urllib.request.build_opener', return_value=opener), \
                contextlib.redirect_stdout(output):
            exec(compile(ka.BEAT_CODE, '<keeper-beat>', 'exec'), {})
        self.assertIn('http://127.0.0.1:7860/health', [c.args[0].full_url for c in opener.open.call_args_list])
        self.assertFalse(any('7860/api' in c.args[0].full_url for c in opener.open.call_args_list))
        reported = json.loads(output.getvalue().splitlines()[0].removeprefix('YOGA_STATUS '))
        self.assertEqual(reported, {key: payload[key] for key in
                                   ('idle_remaining_seconds', 'is_downloading', 'is_loading_vram')})


    def test_beat_is_a_short_colab_exec(self):
        argv = ka.beat_argv('s', 'b.py')
        self.assertEqual(argv[1:], ['exec', '-s', 's', '-f', 'b.py', '--timeout', '60'])
        self.assertEqual(argv[0], ka.find_colab())
        ast.parse(ka.BEAT_CODE)
        self.assertLessEqual(ka.BEAT_INTERVAL_S, 30)
        self.assertEqual(ka.PING_INTERVAL_S % ka.BEAT_INTERVAL_S, 0)

    def test_kernel_beat_results(self):
        real = subprocess.run
        try:
            subprocess.run = lambda *a, **k: subprocess.CompletedProcess(a[0], 0, b'', b'')
            self.assertEqual(ka.kernel_beat('s', 'b.py'), (True, 'rc0', ''))
            subprocess.run = lambda *a, **k: subprocess.CompletedProcess(a[0], 1, b'', b'Session not found')
            ok, detail, _ = ka.kernel_beat('s', 'b.py')
            self.assertFalse(ok)
            self.assertIn('Session not found', detail)

            def boom(*a, **k):
                raise subprocess.TimeoutExpired(a[0], 1)
            subprocess.run = boom
            self.assertEqual(ka.kernel_beat('s', 'b.py'), (False, 'timeout', ''))
        finally:
            subprocess.run = real


class RotateLogTests(unittest.TestCase):
    def test_small_log_is_left_alone_and_big_log_rolls_to_dot_one(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / 'keepalive-s.log'
            self.assertFalse(ka.rotate_log(log))  # missing file
            log.write_bytes(b'x' * 100)
            self.assertFalse(ka.rotate_log(log, max_bytes=100))
            self.assertTrue(log.exists())
            log.write_bytes(b'y' * 101)
            self.assertTrue(ka.rotate_log(log, max_bytes=100))
            self.assertFalse(log.exists())
            self.assertEqual((Path(tmp) / 'keepalive-s.log.1').read_bytes(), b'y' * 101)
            log.write_bytes(b'z' * 200)
            self.assertTrue(ka.rotate_log(log, max_bytes=100))
            self.assertEqual((Path(tmp) / 'keepalive-s.log.1').read_bytes(), b'z' * 200)  # .1 is replaced, not piled up

    def test_replace_failure_is_swallowed(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / 'k.log'
            log.write_bytes(b'x' * 500)
            with mock.patch.object(ka.os, 'replace', side_effect=PermissionError('in use')):
                self.assertFalse(ka.rotate_log(log, max_bytes=10))
            self.assertTrue(log.exists())


class RefreshEndpointTests(unittest.TestCase):
    @staticmethod
    def _state(local, endpoints):
        store = mock.Mock()
        store.get.return_value = local
        client = mock.Mock()
        client.list_assignments.return_value = [
            types.SimpleNamespace(endpoint=ep, runtime_proxy_info=types.SimpleNamespace(token=tok, url=url))
            for ep, tok, url in endpoints]
        return types.SimpleNamespace(store=store, client=client)

    @staticmethod
    def _apply(local, info):
        local.token, local.url = info.token, info.url
        local.token_expires_at = object()  # the real helper stamps now()+ttl, so it differs on every call

    def test_unchanged_proxy_info_does_not_rewrite_sessions_json(self):
        local = types.SimpleNamespace(endpoint='ep', token='t1', url='u1', token_expires_at=None)
        state = self._state(local, [('ep', 't1', 'u1')])
        self.assertEqual(ka.refresh_endpoint(state, 's', 'ep', self._apply), 'ep')
        state.store.add.assert_not_called()

    def test_new_token_or_url_is_persisted(self):
        for tok, url in (('t2', 'u1'), ('t1', 'u2')):
            local = types.SimpleNamespace(endpoint='ep', token='t1', url='u1', token_expires_at=None)
            state = self._state(local, [('ep', tok, url)])
            self.assertEqual(ka.refresh_endpoint(state, 's', 'ep', self._apply), 'ep')
            state.store.add.assert_called_once_with(local)
            self.assertEqual((local.token, local.url), (tok, url))

    def test_gone_assignment_and_missing_local_session(self):
        local = types.SimpleNamespace(endpoint='ep', token='t', url='u', token_expires_at=None)
        self.assertIsNone(ka.refresh_endpoint(self._state(local, [('other', 't', 'u')]), 's', 'ep', self._apply))
        state = self._state(None, [('cur', 't', 'u')])
        self.assertEqual(ka.refresh_endpoint(state, 's', 'cur', self._apply), 'cur')
        state.store.add.assert_not_called()


class DaemonLoopTests(unittest.TestCase):
    """Drive main() for a few simulated minutes with every outside call faked."""

    def _run(self, *, log_preload=b'', idle_min=0.5, in_process=False, secrets_json=None, env_extra=None,
             beat_fn=None, slots_error=None, release_fails=False, stops=None):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        home = Path(tmp.name)
        cfg = home / '.config/colab-cli'
        cfg.mkdir(parents=True)
        if log_preload:
            (cfg / 'keepalive-s.log').write_bytes(log_preload)
        local = types.SimpleNamespace(endpoint='ep', token='t', url='u', token_expires_at=None,
                                      kernel_id='k', session_id='sid', accelerator='G4')
        store = mock.Mock()
        store.get.return_value = local
        client = mock.Mock(colab_domain='https://colab.example')
        client.session.credentials = None
        client.session.get.return_value = types.SimpleNamespace(status_code=200)
        client.get_consumption_user_info.return_value = types.SimpleNamespace(consumption_rate_hourly=12.0, assignments_count=1)
        client.list_assignments.return_value = [
            types.SimpleNamespace(endpoint='ep', runtime_proxy_info=types.SimpleNamespace(token='t', url='u'))]
        fake_state = types.SimpleNamespace(store=store, client=client, get_session=lambda name, **kw: local)
        clock = {'now': 1000.0}
        sleeps = []

        def fake_sleep(seconds):
            sleeps.append(seconds)
            clock['now'] += seconds

        slots = mock.Mock()
        slots.get.return_value.json.return_value = [{'is_processing': False, 'n_past': 5}]
        if slots_error is not None:
            slots.get.side_effect = slots_error
        sessions_created = []

        def make_session():
            sessions_created.append(slots)
            return slots

        beats = []
        stops = [] if stops is None else stops

        def apply_proxy(local_, info):
            local_.token, local_.url = info.token, info.url
            local_.token_expires_at = object()

        # main() loads the config through secrets_config; point that at a scratch .secrets.json (or none).
        secrets_file = home / 'repo/.secrets.json'
        if secrets_json is not None:
            secrets_file.parent.mkdir(parents=True)
            secrets_file.write_text(json.dumps(secrets_json), encoding='utf-8')
        env = {'TAILNET_FQDN': 'qwen.example.ts.net', 'LLAMA_API_KEY': 'k', 'COLAB_LLM_HOME': str(home / 'notes'),
               'COLAB_KEEPALIVE_BEAT': '' if in_process else 'exec', **(env_extra or {})}
        with mock.patch.object(ka.secrets_config, 'SECRETS_FILE', secrets_file), \
             mock.patch('pathlib.Path.home', return_value=home), \
             mock.patch.dict(os.environ, env), \
             mock.patch.object(ka, '_import_colab', return_value=(Exception, lambda: fake_state, apply_proxy, None)), \
             mock.patch.object(ka, 'kernel_beat', side_effect=lambda s, f: beats.append(clock['now']) or (
                 beat_fn(len(beats)) if beat_fn else (True, 'rc0'))), \
             mock.patch.object(ka.colab_account, 'release', side_effect=lambda eps: stops.append(eps) or (eps if release_fails else [])), \
             mock.patch.object(ka, '_stop_local_mcp'), \
             mock.patch.object(ka, 'open_address', return_value=None), \
             mock.patch.object(ka.requests, 'Session', side_effect=make_session), \
             mock.patch.object(ka.requests, 'get', side_effect=AssertionError('slots must use the shared session')), \
             mock.patch.object(ka.time, 'sleep', side_effect=fake_sleep), \
             mock.patch.object(ka.time, 'monotonic', side_effect=lambda: clock['now']):
            rc = ka.main(['colab_keepalive.py', 's', str(idle_min)])
        return types.SimpleNamespace(rc=rc, cfg=cfg, store=store, client=client, slots=slots, sessions=sessions_created,
                                     beats=beats, stops=stops, sleeps=sleeps)

    def test_beats_every_cycle_pings_every_other_and_shares_one_slots_connection(self):
        run = self._run()
        self.assertEqual(run.rc, 0)
        self.assertEqual(len(run.beats), 3)  # 30 s cadence: beat, beat, beat+ping 60 s in
        self.assertEqual(run.client.session.get.call_count, 2)  # TFE pings at cycle 1 and 3
        self.assertEqual(len(run.sessions), 1)
        self.assertEqual(run.slots.get.call_count, 2)
        run.slots.close.assert_called_once()
        self.assertEqual(run.stops, [['ep']])  # idle guard fired once the unchanged /slots sample aged past 0.5 min
        run.store.add.assert_not_called()  # proxy token/url never changed
        self.assertFalse((run.cfg / 'keepalive-s.json').exists())
        self.assertFalse((run.cfg / 'keepalive-s-beat.py').exists())
        self.assertTrue(all(0 <= s <= ka.BEAT_INTERVAL_S for s in run.sleeps))

    def test_oversized_log_is_rotated_on_start(self):
        run = self._run(log_preload=b'old line\n' * 40_000)
        self.assertTrue((run.cfg / 'keepalive-s.log.1').exists())
        self.assertLess((run.cfg / 'keepalive-s.log').stat().st_size, ka.LOG_MAX_BYTES)
        self.assertIn('keep_alive_started', (run.cfg / 'keepalive-s.log').read_text(encoding='utf-8'))


class InProcessBeatTests(unittest.TestCase):
    """The daemon's own kernel beat: same connect-execute-close shape as `colab exec`."""

    def _state(self, session=None):
        s = session if session is not None else types.SimpleNamespace(
            url='https://proxy', token='tok', kernel_id='k1', session_id='sid')
        store = mock.Mock()
        state = types.SimpleNamespace(store=store, get_session=mock.Mock(return_value=s))
        return state, s

    def _runtime(self, outputs=None, exc=None, hang=None):
        made = []

        class FakeRuntime:
            def __init__(self, url, token, **kw):
                self.url, self.token, self.kw = url, token, kw
                self.codes, self.stopped = [], False
                made.append(self)

            def execute_code(self, code, timeout=None):
                self.codes.append((code, timeout))
                if hang is not None:
                    hang.wait(5)
                if exc is not None:
                    raise exc
                return outputs or []

            def stop(self):
                self.stopped = True

        return FakeRuntime, made

    def test_beat_opens_a_fresh_socket_runs_the_beat_and_closes_it(self):
        state, s = self._state()
        rt, made = self._runtime()
        execs = []
        b = ka.InProcessBeat(state, 'sess', runtime_cls=rt, exec_beat=lambda *a: execs.append(a) or (True, 'rc0'))
        for _ in range(3):
            self.assertEqual(b.beat('f.py'), (True, 'inproc'))
        self.assertEqual(len(made), 3)  # one connection per beat, never a long-lived one
        for r in made:
            self.assertEqual((r.url, r.token, r.kw['kernel_id'], r.kw['session_id']),
                             ('https://proxy', 'tok', 'k1', 'sid'))
            self.assertEqual(r.codes, [(ka.BEAT_CODE, ka.BEAT_TIMEOUT_S)])
            self.assertTrue(r.stopped)
        state.get_session.assert_called_with('sess', ignore_missing_session=True)
        self.assertEqual(execs, [])

    def test_new_kernel_id_is_stored_like_colab_exec_does(self):
        state, s = self._state()
        rt, made = self._runtime()
        b = ka.InProcessBeat(state, 'sess', runtime_cls=rt)
        b.beat('f.py')
        made[0].kw['on_kernel_started']('k2')
        self.assertEqual(s.kernel_id, 'k2')
        state.store.add.assert_called_with(s)

    def test_failure_retries_with_colab_exec_and_backs_off_after_three(self):
        state, _ = self._state()
        rt, made = self._runtime(exc=ConnectionError('ws refused'))
        execs = []
        b = ka.InProcessBeat(state, 'sess', runtime_cls=rt, exec_beat=lambda *a: execs.append(a) or (True, 'rc0'))
        ok, detail = b.beat('f.py')
        self.assertTrue(ok)  # the beat still landed, through the CLI
        self.assertIn('inproc ConnectionError', detail)
        self.assertIn('; exec rc0', detail)
        b.beat('f.py')
        b.beat('f.py')
        self.assertEqual(len(made), 3)
        self.assertEqual(b.via(), 'exec')
        for _ in range(ka.InProcessBeat.FALLBACK_BEATS):
            self.assertEqual(b.beat('f.py'), (True, 'rc0'))
        self.assertEqual(len(made), 3)  # no in-process attempts while backed off
        self.assertEqual(b.via(), 'inproc')
        b.beat('f.py')
        self.assertEqual(len(made), 4)  # tried again afterwards
        self.assertTrue(all(r.stopped for r in made))

    def test_kernel_error_output_is_a_failed_beat(self):
        state, _ = self._state()
        rt, _ = self._runtime(outputs=[{'output_type': 'error', 'ename': 'OSError'}])
        b = ka.InProcessBeat(state, 'sess', runtime_cls=rt, exec_beat=lambda *a: (False, 'rc1 x'))
        self.assertEqual(b.beat('f.py'), (False, 'inproc kernel_error OSError; exec rc1 x'))

    def test_hung_beat_is_abandoned_within_the_hard_limit(self):
        state, _ = self._state()
        release = threading.Event()
        self.addCleanup(release.set)
        rt, _ = self._runtime(hang=release)
        b = ka.InProcessBeat(state, 'sess', runtime_cls=rt, exec_beat=lambda *a: (True, 'rc0'), hard_timeout=0.2)
        t0 = time.monotonic()
        ok, detail = b.beat('f.py')
        self.assertLess(time.monotonic() - t0, 2)
        self.assertEqual((ok, detail), (True, 'inproc hung; exec rc0'))

    def test_missing_session_and_env_switch(self):
        state = types.SimpleNamespace(store=mock.Mock(), get_session=mock.Mock(return_value=None))
        b = ka.InProcessBeat(state, 'sess', runtime_cls=self._runtime()[0], exec_beat=lambda *a: (False, 'rc1 gone'))
        self.assertEqual(b.beat('f.py'), (False, 'inproc no_session; exec rc1 gone'))
        with mock.patch.dict(os.environ, {'COLAB_KEEPALIVE_BEAT': 'exec'}):
            rt, made = self._runtime()
            b = ka.InProcessBeat(self._state()[0], 'sess', runtime_cls=rt, exec_beat=lambda *a: (True, 'rc0'))
        self.assertEqual(b.beat('f.py'), (True, 'rc0'))
        self.assertEqual(made, [])

    def test_daemon_beats_in_process_without_starting_a_cli(self):
        rt, made = self._runtime()
        with mock.patch.object(ka.InProcessBeat, '_runtime', lambda self: rt):
            run = DaemonLoopTests._run(self, in_process=True)
        self.assertEqual(run.rc, 0)
        self.assertEqual(run.beats, [])  # `colab exec` never ran
        self.assertEqual(len(made), 3)
        self.assertIn('beat_via=inproc', (run.cfg / 'keepalive-s.log').read_text(encoding='utf-8'))


class CliStartupAndProbeTests(unittest.TestCase):
    def test_importing_colab_cli_loads_no_heavy_modules(self):
        probe = (
            'import sys; sys.path.insert(0, %r); import colab_service; '
            'print(sorted(m for m in ("requests", "colab_kernel", "secrets_config", "sqlite3") if m in sys.modules))'
            % str(Path(colab_service.__file__).resolve().parent))
        out = subprocess.run([sys.executable, '-c', probe], capture_output=True, text=True, check=True).stdout.strip()
        self.assertEqual(out, '[]')

    def test_lazy_attributes_still_resolve_for_importers(self):
        import colab_kernel
        self.assertIs(colab_service.ALL_MODELS, colab_kernel.ALL_MODELS)
        self.assertIs(colab_service.MODELS, colab_kernel.MODELS)
        self.assertIs(colab_service.requests, requests)
        self.assertTrue(callable(colab_service.load_config))
        self.assertIsInstance(colab_service.FIELDS, dict)
        with self.assertRaises(AttributeError):
            colab_service.no_such_attribute

    def test_unknown_slug_lists_choices(self):
        with self.assertRaises(SystemExit) as ctx:
            colab_service.main(['start', 'no-such-model'])
        self.assertIn('qwen38-huihui-v2', str(ctx.exception))

    def test_pid_alive_without_spawning_a_process(self):
        with mock.patch.object(colab_service.subprocess, 'run', side_effect=AssertionError('tasklist must not run')):
            self.assertTrue(colab_service._pid_alive(os.getpid()))
            self.assertFalse(colab_service._pid_alive(0))
            self.assertFalse(colab_service._pid_alive(-5))
            self.assertFalse(colab_service._pid_alive(2 ** 22 + 12345))
        child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])
        try:
            self.assertTrue(colab_service._pid_alive(child.pid))
        finally:
            child.kill()
            child.wait()
        self.assertFalse(colab_service._pid_alive(child.pid))

    def test_pid_alive_falls_back_to_tasklist(self):
        done = subprocess.CompletedProcess([], 0, stdout='python.exe  4242 Console  1  9,000 K\n', stderr='')
        with mock.patch.object(colab_service.os, 'name', 'nt'), \
             mock.patch.object(colab_service, '_win_pid_alive', side_effect=OSError('no ctypes')), \
             mock.patch.object(colab_service.subprocess, 'run', return_value=done) as run:
            self.assertTrue(colab_service._pid_alive(4242))
            self.assertFalse(colab_service._pid_alive(77))
        self.assertEqual(run.call_args.args[0][:3], ['tasklist', '/FI', 'PID eq 77'])

    def test_posix_pid_alive_treats_eperm_as_alive(self):
        import errno
        with mock.patch.object(colab_service.os, 'name', 'posix'), \
             mock.patch.object(colab_service.os, 'kill', side_effect=OSError(errno.EPERM, 'Operation not permitted')):
            self.assertTrue(colab_service._pid_alive(4242))
        with mock.patch.object(colab_service.os, 'name', 'posix'), \
             mock.patch.object(colab_service.os, 'kill', side_effect=OSError(errno.ESRCH, 'No such process')):
            self.assertFalse(colab_service._pid_alive(4242))


class CliStopOrderingTests(unittest.TestCase):
    def _stop(self, names, *, live=(), scheduled_text='', state_sessions=()):
        log = []
        lock = threading.Lock()
        sessions_started = threading.Event()

        def note(item):
            with lock:
                log.append(item)

        def fake_sessions():
            note('sessions')
            sessions_started.set()
            time.sleep(0.2)
            return list(live)

        def fake_query():
            note('query-start')
            self.assertTrue(sessions_started.wait(5), 'schtasks query must overlap `colab sessions`')
            note('query-end')
            return scheduled_text

        def fake_stop_keepalive(session):
            time.sleep(0.05)
            note('keepalive-stopped ' + session)

        def fake_release(endpoints):
            note('release ' + ' '.join(endpoints))
            return []

        out = io.StringIO()
        with mock.patch.object(colab_service, 'sessions', side_effect=fake_sessions), \
             mock.patch.object(colab_service, '_schtasks_query_text', side_effect=fake_query), \
             mock.patch.object(colab_service, 'keepalive_state_sessions', return_value=list(state_sessions)), \
             mock.patch.object(colab_service, 'stop_keepalive', side_effect=fake_stop_keepalive), \
             mock.patch.object(colab_service, 'session_endpoints', return_value=[(n, 'gpu-' + n) for n in ('a', 'c', 'solo', 'other')]), \
             mock.patch.object(colab_service.colab_account, 'release', side_effect=fake_release), \
             mock.patch.object(colab_service, 'usage', return_value={'balance': 5.0, 'rate': 0.0, 'active': 0}), \
             mock.patch.object(colab_service, 'stop_local_mcp') as stop_mcp, \
             mock.patch.object(colab_service, '_refresh_magpie_plugin') as refresh_mp, \
             contextlib.redirect_stdout(out):
            rc = colab_service.cmd_stop(names)
            stop_mcp.assert_called_once_with(account_idle=True)
            refresh_mp.assert_called_once()
        return rc, log, out.getvalue()

    def test_stop_all_overlaps_probes_and_kills_every_daemon_before_any_colab_stop(self):
        rc, log, out = self._stop(
            ['--all'], live=['a', '?'], scheduled_text='"\\ColabKeepalive-b","N/A","Ready"\n', state_sessions=['c'])
        self.assertEqual(rc, 0)
        colab_idx = [i for i, item in enumerate(log) if item.startswith('release ')]
        keepalive_idx = [i for i, item in enumerate(log) if item.startswith('keepalive-stopped')]
        self.assertEqual(len(keepalive_idx), 3)
        self.assertGreater(min(colab_idx), max(keepalive_idx))
        self.assertEqual([log[i] for i in colab_idx], ['release gpu-a gpu-c'])  # b is a task whose machine is gone
        self.assertEqual(out.splitlines()[-1], 'Active assignments: 0 | Burn rate: 0.00 CU/h | Balance: 5.00 CU')

    def test_named_stop_touches_nothing_else(self):
        rc, log, out = self._stop(['solo'])
        self.assertEqual(rc, 0)
        self.assertEqual(log, ['keepalive-stopped solo', 'release gpu-solo'])
        self.assertIn('released 1 of 1', out)


class LaunchDetachTests(unittest.TestCase):
    def test_breakaway_flag_and_argv(self):
        self.assertEqual(colab_service.CREATE_BREAKAWAY_FROM_JOB, 0x01000000)
        argv = colab_service.keepalive_argv('qwen38-fn-nl', 45, 'breakaway')
        if os.name == 'nt':
            self.assertTrue(argv[0].lower().endswith('pythonw.exe'))
        else:
            self.assertTrue(Path(argv[0]).name.startswith('python'))
        self.assertEqual(argv[-3:], ['qwen38-fn-nl', '45', 'breakaway'])

    @unittest.skipIf(os.name == 'nt', 'pathlib cannot build POSIX paths on Windows')
    def test_cli_pythons_and_posix_keepalive_spawn_and_stop(self):
        with tempfile.TemporaryDirectory() as td:
            uv_tools = Path(td) / 'uv-tools'
            py3 = uv_tools / 'google-colab-cli/bin/python3'
            py3.parent.mkdir(parents=True)
            py3.write_text('')
            with mock.patch.object(colab_service.os, 'name', 'posix'), \
                 mock.patch.object(colab_service.sys, 'executable', td + '/python'), \
                 mock.patch.dict(os.environ, {'UV_TOOL_DIR': str(uv_tools)}):
                self.assertEqual(colab_service._cli_pythons(), (py3, py3))
            cli_dir = Path(td) / 'cli'
            cli_dir.mkdir()
            spawned = []
            with mock.patch.object(colab_service.os, 'name', 'posix'), \
                 mock.patch.object(colab_service, 'CLI_DIR', cli_dir), \
                 mock.patch.object(colab_service, 'CLI_PYTHONW', py3), \
                 mock.patch.object(colab_service, 'start_local_mcp'), \
                 mock.patch.object(colab_service, 'stop_local_mcp'), \
                 mock.patch.object(colab_service.subprocess, 'Popen', side_effect=lambda *a, **kw: spawned.append((a, kw))), \
                 mock.patch.object(colab_service, '_wait_keepalive', return_value={'pid': 5555}), \
                 contextlib.redirect_stdout(io.StringIO()):
                colab_service.start_keepalive('sess', 30)
            self.assertEqual(len(spawned), 1)
            self.assertTrue(spawned[0][1].get('start_new_session'))
            self.assertEqual(spawned[0][0][0][-1], 'setsid')
            (cli_dir / 'keepalive-sess.json').write_text(json.dumps({'pid': 5555}), encoding='utf-8')
            killed = []
            alive = [True, False]
            with mock.patch.object(colab_service.os, 'name', 'posix'), \
                 mock.patch.object(colab_service, 'CLI_DIR', cli_dir), \
                 mock.patch.object(colab_service, 'stop_local_mcp'), \
                 mock.patch.object(colab_service, '_pid_alive', side_effect=lambda _: alive.pop(0) if alive else False), \
                 mock.patch.object(colab_service.os, 'kill', side_effect=lambda pid, sig: killed.append((pid, sig))), \
                 mock.patch.object(colab_service.subprocess, 'run', side_effect=AssertionError('taskkill/schtasks must not run')):
                colab_service.stop_keepalive('sess')
            self.assertEqual(killed, [(5555, colab_service.signal.SIGTERM)])
            self.assertFalse((cli_dir / 'keepalive-sess.json').exists())

    def test_macos_tailscale_bundle_discovery(self):
        with tempfile.TemporaryDirectory() as td:
            app_bin = Path(td) / 'Applications/Tailscale.app/Contents/MacOS/Tailscale'
            app_bin.parent.mkdir(parents=True)
            app_bin.write_text('')
            with mock.patch.object(colab_service.sys, 'platform', 'darwin'), \
                 mock.patch.object(colab_service.shutil, 'which', return_value=None), \
                 mock.patch.object(colab_service.Path, 'home', return_value=Path(td)):
                found = colab_service._tailscale_exe()
                # /Applications is probed first, so a Tailscale installed on this Mac may be the match
                self.assertEqual(Path(found or '').parts[-4:], ('Tailscale.app', 'Contents', 'MacOS', 'Tailscale'))

    def test_schtasks_command_fits_tr_limit(self):
        tr = subprocess.list2cmdline(colab_service.keepalive_argv('ka-cpu-test', 45, 'schtasks'))
        self.assertLess(len(tr), 261)
        self.assertIn('colab_keepalive.py', tr)
        self.assertIn('schtasks', tr.split())

    def test_launch_exec_sets_detached_and_parses(self):
        code = colab_service.launch_exec_code('print("cell")\n')
        ast.parse(code)
        self.assertIn('LAUNCH_DETACHED', code)
        self.assertIn('print("cell")', code)
        self.assertNotIn('python -u', code)

    def test_notebook_first_cell_is_the_setup_cell(self):
        cell = colab_service.notebook_first_cell('qwen38-huihui-v2')
        self.assertIn('start_new_session=True', cell)
        self.assertIn('DEBUG_VERIFY = False', cell)
        self.assertNotIn('display(HTML', cell)
        self.assertNotIn('qwenOpenWebui', cell)

    def test_detached_spawn_skips_health_wait(self):
        cell = colab_service.notebook_first_cell('qwen38-huihui-v2')
        tree = ast.parse(cell)
        spawn = None
        for node in ast.walk(tree):
            if not isinstance(node, ast.If) or 'LAUNCH_DETACHED' not in ast.dump(node.test):
                continue
            body = '\n'.join(ast.get_source_segment(cell, stmt) or '' for stmt in node.body)
            if 'server_just_started = True' in body and 'while ' not in body:
                spawn = node
                body_src = body
                break
        self.assertIsNotNone(spawn, 'detached branch after llama-server spawn not found')
        self.assertIn('LAUNCH_DETACHED: llama-server pid', body_src)
        orelse = '\n'.join(ast.get_source_segment(cell, stmt) or '' for stmt in spawn.orelse)
        self.assertIn('while time.monotonic() - t0 < 600', orelse)
        self.assertIn('server_just_started = True', orelse)
        bg = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == '_bg_finish')
        bg_src = ast.get_source_segment(cell, bg)
        self.assertIn("os.environ.get('LAUNCH_DETACHED')", bg_src)
        self.assertIn('health()', bg_src)
        self.assertIn('threading.Thread(target=_bg_finish, daemon=False).start()', cell)

    def test_launch_health_url_is_raw_tcp_service(self):
        src = inspect.getsource(colab_service._cmd_launch)
        self.assertIn("'http://%s:443/health'", src)
        self.assertNotIn('https://%s/health', src)

    def test_stop_all_includes_orphan_keepalive_tasks(self):
        text = (
            '"TaskName","Next Run Time","Status"\n'
            '"\\ColabKeepalive-qwen38-fn-nl","2026/11/6 23:59:00","Ready"\n'
            '"\\Microsoft\\Windows\\Foo","N/A","Ready"\n'
        )
        self.assertEqual(colab_service.keepalive_sessions_in_schtasks_query(text), ['qwen38-fn-nl'])
        self.assertEqual(
            colab_service.stop_targets([], ['qwen38-fn-nl'], ['qwen38-fn-nl', 'ka-cpu-test'], ['ghost']),
            ['qwen38-fn-nl', 'ka-cpu-test', 'ghost'])
        self.assertEqual(
            colab_service.stop_targets(['qwen38-fn-nl'], [], ['other'], ['ghost']),
            ['qwen38-fn-nl'])
        self.assertEqual(ka.schtasks_task_name('qwen38-fn-nl'), colab_service.keepalive_task_name('qwen38-fn-nl'))

    def test_cmd_launch_rejects_sanitized_placeholders_before_allocating(self):
        ensured = []
        with mock.patch.object(colab_service, '_config', return_value={'tailnet_fqdn': 'qwen.ts.net', 'api_key': 'k'}), \
             mock.patch.object(colab_service, 'notebook_first_cell', return_value='KEY = "<YOUR_LLAMA_API_KEY>"\n'), \
             mock.patch.object(colab_service, '_ensure_session', side_effect=lambda *a: ensured.append(a)):
            with self.assertRaises(SystemExit) as ctx:
                colab_service.cmd_launch('qwen38-huihui-v2', 'G4', 45)
            self.assertIn('placeholders', str(ctx.exception))
        self.assertEqual(ensured, [])

    def test_cmd_start_releases_vm_when_keepalive_fails(self):
        stopped = []
        with mock.patch.object(colab_service, '_config', return_value={'tailnet_fqdn': 'qwen.ts.net', 'api_key': 'k'}), \
             mock.patch.object(colab_service, 'headless_setup', return_value='print(1)\n'), \
             mock.patch.object(colab_service, 'preflight'), \
             mock.patch.object(colab_service, 'usage', return_value={'balance': 100.0, 'rate': 0.0, 'active': 0}), \
             mock.patch.object(colab_service, '_ensure_session', return_value=('qwen38-huihui-v2', 'gpu-1', True)), \
             mock.patch.object(colab_service, '_keepalive_running', return_value=False), \
             mock.patch.object(colab_service, 'start_keepalive', side_effect=SystemExit('daemon failed')), \
             mock.patch.object(colab_service, '_release_session', side_effect=lambda s: stopped.append([s])), \
             contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit):
                colab_service.cmd_start('qwen38-huihui-v2', 'G4', 45, False, False)
        self.assertEqual(stopped, [['qwen38-huihui-v2']])  # the runtime this start created is released

    def test_cmd_start_leaves_a_reused_session_running_when_keepalive_fails(self):
        stopped = []
        with mock.patch.object(colab_service, '_config', return_value={'tailnet_fqdn': 'qwen.ts.net', 'api_key': 'k'}), \
             mock.patch.object(colab_service, 'headless_setup', return_value='print(1)\n'), \
             mock.patch.object(colab_service, 'preflight'), \
             mock.patch.object(colab_service, 'usage', return_value={'balance': 100.0, 'rate': 0.0, 'active': 1}), \
             mock.patch.object(colab_service, '_ensure_session', return_value=('qwen38-huihui-v2', 'gpu-1', False)), \
             mock.patch.object(colab_service, '_serves', return_value=False), \
             mock.patch.object(colab_service, '_keepalive_running', return_value=True), \
             mock.patch.object(colab_service, 'start_keepalive', side_effect=SystemExit('daemon failed')), \
             mock.patch.object(colab_service, 'stop_keepalive', side_effect=AssertionError('daemon was not started here')), \
             mock.patch.object(colab_service, '_release_session', side_effect=lambda s: stopped.append([s])), \
             contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit):
                colab_service.cmd_start('qwen38-huihui-v2', 'G4', 45, False, False)
        self.assertEqual(stopped, [])


if __name__ == '__main__':
    unittest.main()
