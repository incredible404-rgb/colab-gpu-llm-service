"""Lifecycle and ownership contracts; fixtures never touch the user's bridge or GPU."""
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import local_mcp as m
import colab_cli as cli


class LocalMcpLifecycleTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='local-mcp-unit-')
        self.root = Path(self.tmp.name)
        self.path = self.root / 'config.json'
        self.env = mock.patch.dict(os.environ, {'LOCAL_MCP_CONFIG': str(self.path), 'LOCAL_MCP_PORT': '34265'})
        self.env.start()

    def tearDown(self):
        self.env.stop()
        self.tmp.cleanup()

    def config(self):
        self.path.write_text(json.dumps({'token': 'test-only-owned-bridge-token', 'cwd': str(self.root), 'custom': 7}), encoding='utf-8')

    def test_configuration_preserves_user_choices_and_token(self):
        self.config()
        first = self.path.read_bytes()
        self.assertEqual(m.ensure_config()['custom'], 7)
        self.assertEqual(self.path.read_bytes(), first)

    def test_first_start_configuration_generates_a_stable_strong_token(self):
        with mock.patch.object(m, 'default_cwd', return_value=str(self.root)):
            first = m.ensure_config()
            second = m.ensure_config()
        self.assertGreaterEqual(len(first['token']), 40)
        self.assertEqual(first, second)

    def test_status_does_not_create_configuration(self):
        with mock.patch.object(m, 'probe', return_value=None):
            self.assertFalse(m.status()['running'])
        self.assertFalse(self.path.exists())

    def test_foreign_listener_is_neither_started_over_nor_stopped(self):
        with mock.patch.object(m, 'probe', return_value={'server': 'foreign'}), \
                mock.patch.object(m.subprocess, 'Popen') as spawn, mock.patch.object(m, '_terminate') as kill:
            self.assertFalse(m.start()['ok'])
            self.assertFalse(m.stop()['ok'])
            spawn.assert_not_called()
            kill.assert_not_called()

    def test_existing_bridge_with_another_token_is_not_adopted(self):
        self.config()
        with mock.patch.object(m, 'probe', return_value={'server': 'local_mcp'}), \
                mock.patch.object(m, '_post_initialize', return_value=401), mock.patch.object(m.subprocess, 'Popen') as spawn:
            self.assertFalse(m.start()['ok'])
            spawn.assert_not_called()

    def test_stop_requires_an_authenticated_pid(self):
        self.config()
        with mock.patch.object(m, 'probe', return_value={'server': 'local_mcp'}), mock.patch.object(m, '_terminate') as kill:
            self.assertFalse(m.stop()['ok'])
            kill.assert_not_called()

    def test_changed_pid_is_not_killed(self):
        self.config()
        with mock.patch.object(m, 'probe', side_effect=[{'server': 'local_mcp'}, {'pid': 10}, {'pid': 11}]), \
                mock.patch.object(m, '_terminate') as kill:
            self.assertFalse(m.stop()['ok'])
            kill.assert_not_called()

    def test_status_output_excludes_the_token(self):
        self.config()
        out = io.StringIO()
        with mock.patch.object(m, 'probe', return_value=None), contextlib.redirect_stdout(out):
            self.assertEqual(m.main(['status']), 0)
        result = json.loads(out.getvalue())
        self.assertTrue(result['ok'])
        self.assertNotIn('test-only-owned-bridge-token', out.getvalue())

    def test_status_uses_short_probe_timeout_without_changing_start_or_stop(self):
        import http.server
        import socket
        import threading
        import time

        self.assertEqual(m.probe.__defaults__, ('', 2.0))
        self.assertLess(m.STATUS_PROBE_TIMEOUT, 2.0)
        calls = []
        with mock.patch.object(m, 'probe', side_effect=lambda *a, **kw: calls.append((a, kw)) or None):
            self.assertFalse(m.status()['running'])
            self.assertTrue(m.stop()['ok'])
        self.assertEqual(calls[0], ((), {'timeout': m.STATUS_PROBE_TIMEOUT}))
        self.assertEqual(calls[1], ((), {}))

        # Real loopback boundary: live server answers quickly, an unbound port within the status timeout.
        self.config()
        seen_auth = []

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                auth = self.headers.get('Authorization', '')
                seen_auth.append(auth)
                body = {'server': 'local_mcp', 'pid': 4242, 'cwd': str(self.server.cwd)} if auth else {'server': 'local_mcp'}
                raw = json.dumps(body).encode('utf-8')
                self.send_response(200)
                self.send_header('Content-Length', str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, *args):
                pass

        srv = http.server.HTTPServer(('127.0.0.1', 0), Handler)
        srv.cwd = self.root
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        with mock.patch.dict(os.environ, {'LOCAL_MCP_PORT': str(srv.server_port)}):
            live = m.status()
        self.assertEqual((live['ok'], live['running'], live['pid'], live['cwd']), (True, True, 4242, str(self.root)))
        self.assertIn('Bearer test-only-owned-bridge-token', seen_auth)

        sock = socket.socket()
        sock.bind(('127.0.0.1', 0))
        free_port = sock.getsockname()[1]
        sock.close()
        t0 = time.monotonic()
        with mock.patch.dict(os.environ, {'LOCAL_MCP_PORT': str(free_port)}):
            down = m.status()
        elapsed = time.monotonic() - t0
        self.assertEqual((down['ok'], down['running']), (True, False))
        self.assertLess(elapsed, m.STATUS_PROBE_TIMEOUT + 0.5)


class LocalMcpBindAndPrerequisiteTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='local-mcp-unit-')
        self.root = Path(self.tmp.name)
        self.path = self.root / 'config.json'
        env = {k: v for k, v in os.environ.items() if k not in ('LOCAL_MCP_HOST', 'LOCAL_TAILSCALE_IP')}
        env.update(LOCAL_MCP_CONFIG=str(self.path), LOCAL_MCP_PORT='34265', LOCAL_MCP_LOG=str(self.root / 'log.txt'))
        self.env = mock.patch.dict(os.environ, env, clear=True)
        self.env.start()

    def tearDown(self):
        self.env.stop()
        self.tmp.cleanup()

    def _ip(self, value):
        with mock.patch('secrets_config.optional_setting', return_value=value):
            return m.tailscale_bind_ip()

    def test_only_a_real_ipv4_counts_as_a_tailscale_address(self):
        self.assertEqual(self._ip('100.64.0.7'), '100.64.0.7')
        for value in ('', '<YOUR_LOCAL_TAILSCALE_IP>', '127.0.0.1', '0.0.0.0', 'host.ts.net'):
            self.assertEqual(self._ip(value), '', value)

    def test_default_bind_is_loopback_plus_the_tailscale_ip(self):
        with mock.patch.object(m, 'tailscale_bind_ip', return_value=''):
            self.assertEqual(m.listen_env(), {'LOCAL_MCP_HOST': '', 'LOCAL_MCP_EXTRA_HOST': ''})
        with mock.patch.object(m, 'tailscale_bind_ip', return_value='100.64.0.7'):
            self.assertEqual(m.listen_env(), {'LOCAL_MCP_HOST': '', 'LOCAL_MCP_EXTRA_HOST': '100.64.0.7'})

    def test_explicit_host_is_passed_through_alone(self):
        with mock.patch.dict(os.environ, {'LOCAL_MCP_HOST': '0.0.0.0'}), \
                mock.patch.object(m, 'tailscale_bind_ip', return_value='100.64.0.7'):
            self.assertEqual(m.listen_env(), {'LOCAL_MCP_HOST': '0.0.0.0', 'LOCAL_MCP_EXTRA_HOST': ''})

    def test_control_address_follows_the_bind_and_maps_wildcards_to_loopback(self):
        for host, expected in (('', '127.0.0.1'), ('0.0.0.0', '127.0.0.1'),
                               ('::', '::1'), ('::1', '::1'), ('127.0.0.2', '127.0.0.2')):
            with self.subTest(host=host), mock.patch.dict(os.environ, {'LOCAL_MCP_HOST': host}):
                self.assertEqual(m.control_host(), expected)
                authority = '[' + expected + ']' if ':' in expected else expected
                self.assertEqual(m.url(), 'http://%s:34265/mcp' % authority)

    def test_host_flag_sets_the_explicit_bind(self):
        with mock.patch.dict(m._COMMANDS, {'status': lambda: {'ok': True}}), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(m.main(['status', '--host', '0.0.0.0']), 0)
        self.assertEqual(os.environ.get('LOCAL_MCP_HOST'), '0.0.0.0')

    def test_missing_pi_fails_before_any_config_is_written(self):
        out = io.StringIO()
        with mock.patch.object(m, 'probe', return_value=None), mock.patch.object(m, '_node', return_value='node'), \
                mock.patch.object(m, '_pi_dir', side_effect=SystemExit('@earendil-works/pi-coding-agent not found')), \
                mock.patch.object(m.subprocess, 'Popen') as spawn, contextlib.redirect_stdout(out):
            self.assertEqual(m.main(['start']), 1)
        spawn.assert_not_called()
        self.assertFalse(self.path.exists())
        self.assertIn('pi-coding-agent not found', json.loads(out.getvalue())['error'])

    def test_missing_node_fails_before_any_config_is_written(self):
        with mock.patch.object(m, 'probe', return_value=None), mock.patch.object(m.shutil, 'which', return_value=None), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(m.main(['start']), 1)
        self.assertFalse(self.path.exists())

    def test_pi_dir_honours_the_explicit_root(self):
        pkg = self.root / 'pi'
        pkg.mkdir()
        (pkg / 'package.json').write_text('{}', encoding='utf-8')
        with mock.patch.dict(os.environ, {'LOCAL_MCP_PI_ROOT': str(pkg)}):
            self.assertEqual(m._pi_dir(str(self.root / 'node.exe')), pkg)

    @unittest.skipIf(os.name == 'nt', 'pathlib cannot build POSIX paths on Windows')
    def test_pi_dir_finds_node_prefix_lib_node_modules_on_posix(self):
        prefix = self.root / 'homebrew'
        node_bin = prefix / 'bin' / 'node'
        pkg = prefix / 'lib' / 'node_modules' / '@earendil-works' / 'pi-coding-agent'
        node_bin.parent.mkdir(parents=True)
        node_bin.write_text('', encoding='utf-8')
        pkg.mkdir(parents=True)
        (pkg / 'package.json').write_text('{}', encoding='utf-8')
        env = {k: v for k, v in os.environ.items() if k not in ('LOCAL_MCP_PI_ROOT', 'npm_config_prefix')}
        with mock.patch.dict(os.environ, env, clear=True), mock.patch.object(m.os, 'name', 'posix'):
            self.assertEqual(m._pi_dir(str(node_bin)), pkg.resolve())

    def test_large_log_keeps_only_its_tail(self):
        log = self.root / 'log.txt'
        log.write_bytes(b'old line\n' * 200_000)  # ~1.8 MB
        m._rotate_log()
        self.assertLessEqual(log.stat().st_size, m.LOG_KEEP_BYTES)
        self.assertTrue(log.read_bytes().startswith(b'old line\n'))
        small = b'small\n' * 10
        log.write_bytes(small)
        m._rotate_log()
        self.assertEqual(log.read_bytes(), small)


class StartBridgeOnDemandTests(unittest.TestCase):
    def _start(self, ip, auto=None):
        env = {k: v for k, v in os.environ.items() if k != 'COLAB_LOCAL_MCP_AUTO'}
        if auto is not None:
            env['COLAB_LOCAL_MCP_AUTO'] = auto
        with mock.patch.dict(os.environ, env, clear=True), mock.patch.object(m, 'tailscale_bind_ip', return_value=ip), \
                mock.patch.object(cli, 'local_mcp', return_value={'ok': True, 'started': True, 'url': 'u'}) as helper, \
                contextlib.redirect_stdout(io.StringIO()) as out:
            cli.start_local_mcp()
        return helper, out.getvalue()

    def test_without_a_tailscale_ip_nothing_starts_or_prints(self):
        helper, out = self._start('')
        helper.assert_not_called()
        self.assertEqual(out, '')

    def test_with_a_tailscale_ip_the_bridge_starts(self):
        helper, _ = self._start('100.64.0.7')
        helper.assert_called_once_with('start')

    def test_auto_flag_starts_without_a_tailscale_ip(self):
        helper, _ = self._start('', auto='1')
        helper.assert_called_once_with('start')


class SharedBridgeCleanupTests(unittest.TestCase):
    def test_another_gpu_assignment_keeps_the_shared_bridge(self):
        with mock.patch.object(cli, 'usage', return_value={'active': 1}), mock.patch.object(cli, 'local_mcp') as helper:
            cli.stop_local_mcp()
        helper.assert_not_called()

    def test_unknown_account_state_keeps_the_shared_bridge(self):
        with mock.patch.object(cli, 'usage', side_effect=RuntimeError('offline')), \
                mock.patch.object(cli, 'local_mcp') as helper, contextlib.redirect_stdout(io.StringIO()):
            cli.stop_local_mcp()
        helper.assert_not_called()

    def test_confirmed_empty_account_stops_through_the_helper(self):
        with mock.patch.object(cli, 'usage', return_value={'active': 0}), \
                mock.patch.object(cli, 'local_mcp', return_value={'ok': True}) as helper:
            cli.stop_local_mcp()
        helper.assert_called_once_with('stop', timeout=15.0)

    def test_existing_keeper_still_checks_the_local_bridge(self):
        with mock.patch.object(cli, 'start_local_mcp') as start, \
                mock.patch.object(cli, 'keepalive_state', return_value={'pid': 12}), \
                mock.patch.object(cli, '_pid_alive', return_value=True), contextlib.redirect_stdout(io.StringIO()):
            cli.start_keepalive('fixture', 30)
        start.assert_called_once_with()


class SchtasksFallbackTests(unittest.TestCase):
    """An agent's sandboxed shell refuses CREATE_BREAKAWAY_FROM_JOB (WinError 5): Task Scheduler starts the server."""

    TOKEN = 'test-only-owned-bridge-token'

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='local-mcp-schtasks-')
        self.root = Path(self.tmp.name)
        self.path = self.root / 'config.json'
        self.path.write_text(json.dumps({'token': self.TOKEN, 'cwd': str(self.root)}), encoding='utf-8')
        env = mock.patch.dict(os.environ, {'LOCAL_MCP_CONFIG': str(self.path), 'LOCAL_MCP_PORT': '34265',
                                           'LOCAL_MCP_LOG': str(self.root / 'local-mcp.log')})
        env.start()
        self.addCleanup(env.stop)
        self.addCleanup(self.tmp.cleanup)
        self.runs = []

    def fake_probe(self, answering_after=1):
        calls = []

        def probe(token='', timeout=2.0):
            calls.append(token)
            if len(calls) <= answering_after:
                return None
            return {'server': 'local_mcp', 'pid': 4242} if token else {'server': 'local_mcp'}
        return probe

    def fake_run(self, fail_on=None):
        def run(argv, **kwargs):
            self.runs.append(argv[:2])
            return mock.Mock(returncode=1 if argv[1] == fail_on else 0, stdout='refused', stderr='')
        return run

    @unittest.skipUnless(os.name == 'nt', 'the breakaway flag and schtasks are Windows-only')
    def test_refused_breakaway_starts_through_schtasks_and_removes_the_task(self):
        with mock.patch.object(m, 'probe', self.fake_probe()), mock.patch.object(m, '_node', return_value='node'), \
                mock.patch.object(m, '_pi_dir'), \
                mock.patch.object(m.subprocess, 'Popen', side_effect=PermissionError(13, 'Access is denied')), \
                mock.patch.object(m.subprocess, 'run', self.fake_run()), mock.patch.object(m.time, 'sleep'):
            result = m.start()
        self.assertEqual((result['ok'], result['pid'], result['spawn']), (True, 4242, 'schtasks'))
        self.assertEqual(self.runs, [['schtasks', '/Create'], ['schtasks', '/Run'], ['schtasks', '/Delete']])
        spec = json.loads((self.root / 'local-mcp-spawn.json').read_text(encoding='utf-8'))
        self.assertEqual(spec['env']['LOCAL_MCP_PORT'], '34265')
        self.assertNotIn(self.TOKEN, json.dumps(spec))

    def test_a_failed_create_is_reported_and_leaves_nothing_behind(self):
        with mock.patch.object(m.subprocess, 'run', self.fake_run(fail_on='/Create')):
            result = m._start_via_schtasks('node', dict(os.environ), {'token': self.TOKEN})
        self.assertFalse(result['ok'])
        self.assertIn('schtasks /Create failed', result['error'])
        self.assertFalse((self.root / 'local-mcp-spawn.json').exists())
        self.assertEqual(self.runs[-1], ['schtasks', '/Delete'])

    def test_serve_runs_the_spec_with_its_environment_and_removes_it(self):
        spec = self.root / 'local-mcp-spawn.json'
        spec.write_text(json.dumps({
            'argv': [sys.executable, '-c', 'import os, sys; sys.exit(int(os.environ["LOCAL_MCP_EXIT"]))'],
            'cwd': str(self.root), 'log': str(self.root / 'serve.log'), 'env': {'LOCAL_MCP_EXIT': '5'}}),
            encoding='utf-8')
        self.assertEqual(m.main(['_serve', str(spec)]), 5)
        self.assertFalse(spec.exists())


if __name__ == '__main__':
    unittest.main()
