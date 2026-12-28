"""colab-llm: renting, switching and releasing with the real google-colab-cli client against a fake Colab, the
local address over real sockets, and the notes about a machine. Needs google-colab-cli, as the command does."""
import contextlib
import http.client
import io
import json
import os
import subprocess
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest import mock

import colab_account as account
import colab_forward
import colab_keepalive as ka
import colab_llm
import colab_path
import colab_service as service
import machine_files as notes
from colab_account import AccountError, Problem
from tests.test_colab_keepalive import DaemonLoopTests

INSTALLED = colab_path.prefer_official_package()
SCRIPT = Path(colab_llm.__file__)


class HomeCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        for patch in (mock.patch.dict(os.environ, {'COLAB_LLM_HOME': tmp.name}), mock.patch.object(service, 'CLI_DIR', self.home)):
            patch.start()
            self.addCleanup(patch.stop)


@unittest.skipUnless(INSTALLED, 'google-colab-cli is not installed in this Python')
class RentTests(HomeCase):
    def setUp(self):
        super().setUp()
        import requests
        from colab_cli.client import Client, Prod
        from colab_cli.common import State
        from tests.fake_colab import FakeColab
        self.colab = FakeColab()
        self.addCleanup(self.colab.close)
        session = requests.Session()
        session.trust_env = False
        self.addCleanup(session.close)
        self.state = State()
        self.state.config_path = str(self.home / 'sessions.json')
        self.state._client = Client(Prod(domain=self.colab.url), session)
        for patch in (mock.patch.object(account, '_state', return_value=self.state), mock.patch.object(account.time, 'sleep')):
            patch.start()
            self.addCleanup(patch.stop)

    def test_it_asks_until_there_is_a_machine_and_never_for_a_second_one(self):
        self.colab.answers = [503, 503, 'lost']
        told = []
        machine = account.rent('G4', 'm', 3600, lambda *a: told.append(a))
        self.assertEqual(len(set(self.colab.asked)), 1)  # one notebook in every request
        self.assertEqual([machine.endpoint], list(self.colab.machines.values()))
        self.assertEqual([t[2] for t in told], [Problem.NO_CAPACITY, Problem.NO_CAPACITY, Problem.OFFLINE])
        self.assertEqual(self.state.store.get('m').endpoint, machine.endpoint)

    def test_without_waiting_a_lost_answer_is_still_found_and_a_refusal_is_said(self):
        self.colab.answers = ['lost']
        self.assertEqual(account.rent('G4', 'm').endpoint, 'gpu-g4-1')
        self.colab.answers = [503]
        with self.assertRaises(AccountError) as caught:
            account.rent('G4', 'n')
        self.assertIs(caught.exception.problem, Problem.NO_CAPACITY)
        self.colab.answers = [400]
        with self.assertRaises(AccountError) as caught:
            account.rent('G4', 'n', 3600)  # asking again cannot change this one
        self.assertIs(caught.exception.problem, Problem.NOT_ENTITLED)

    def test_ctrl_c_gives_back_a_machine_that_came_meanwhile(self):
        self.colab.answers = ['lost']

        def interrupt(*_):
            raise KeyboardInterrupt
        with self.assertRaises(KeyboardInterrupt):
            account.rent('G4', 'm', 3600, interrupt)
        self.assertEqual(self.colab.machines, {})

    def test_another_model_goes_to_the_machine_that_is_there(self):
        """The session file is a dict; read as a list, the machine was never found and a second one was rented."""
        account.rent('G4', 'easycolab')
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(service._ensure_session('some-model', 'G4'), ('easycolab', False))
        self.assertEqual(len(self.colab.machines), 1)

    def test_a_machine_started_elsewhere_is_neither_taken_nor_doubled(self):
        self.colab.machines['x'] = 'gpu-browser'
        with self.assertRaisesRegex(SystemExit, 'gpu-browser'):
            service._ensure_session('some-model', 'G4')
        self.assertEqual(self.colab.asked, [])

    def test_down_releases_the_one_named_and_says_when_one_stays(self):
        account.rent('G4', 'mine')
        self.colab.machines['x'] = 'gpu-browser'

        def down(*argv):
            out = io.StringIO()
            with mock.patch.object(service, 'stop_keepalive') as stopped, mock.patch.object(service, 'stop_local_mcp'), \
                    mock.patch.object(service, '_refresh_magpie_plugin'), mock.patch('update_notice.show'), \
                    contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
                code = colab_llm.main(['down', *argv, '--json'])
            return code, json.loads(out.getvalue()), [c.args[0] for c in stopped.call_args_list]

        self.assertEqual(down()[1]['code'], 'several_machines')
        self.assertEqual(len(self.colab.machines), 2)
        code, answer, stopped = down('mine')
        self.assertEqual((code, answer['released'], stopped), (0, ['gpu-g4-1'], ['mine']))
        self.assertEqual(list(self.colab.machines.values()), ['gpu-browser'])
        self.assertIsNone(self.state.store.get('mine'))
        self.colab.kept.add('gpu-browser')
        code, answer, _ = down('--all')
        self.assertEqual((code, answer['code']), (1, 'still_billing'))


@unittest.skipUnless(INSTALLED, 'google-colab-cli is not installed in this Python')
class LocalAddressTests(unittest.TestCase):
    def setUp(self):
        import requests
        from colab_cli.client import Client, Prod
        from tests.fake_colab import FakeColab
        self.colab = FakeColab()
        session = requests.Session()
        session.trust_env = False
        client = Client(Prod(domain=self.colab.url), session)
        self.forwarder = colab_forward.Forwarder(lambda: account.way_to(client, 'gpu-g4-1', 8081), port=0).start()
        self.port = self.forwarder.server_port
        for close in (session.close, self.colab.close, self.forwarder.http.close, self.forwarder.stop):
            self.addCleanup(close)

    def ask(self, method='GET', path='/v1/models', body=None, **headers):
        conn = http.client.HTTPConnection('127.0.0.1', self.port, timeout=10)
        self.addCleanup(conn.close)
        conn.request(method, path, body, headers)
        return conn.getresponse()

    def test_an_answer_streams_through_and_the_key_stays_here(self):
        answer = self.ask('POST', '/v1/chat/completions?x=1', b'{"stream":true}', Authorization='Bearer sk-private')
        came, start = [], time.monotonic()
        while piece := answer.read1(4096):
            came.append((piece, time.monotonic() - start))
        self.assertEqual(b''.join(p for p, _ in came), b'data: one\n\ndata: two\n\ndata: three\n\n')
        self.assertGreater(came[-1][1] - came[0][1], 0.2)  # as it was said, not all at the end
        path, headers, body = self.colab.seen[0]
        self.assertEqual((path, body), ('/v1/chat/completions', b'{"stream":true}'))
        self.assertNotIn('sk-private', str(headers))

    def test_a_withdrawn_pass_is_asked_for_again(self):
        self.assertEqual(self.ask().status, 200)
        self.colab.refuse_pass = 'pass-1'
        self.assertEqual(self.ask().status, 200)
        self.assertEqual(self.colab.passes, 2)

    def test_pages_of_other_sites_get_nothing(self):
        for headers in ({'Host': 'evil.example:%d' % self.port}, {'Origin': 'https://evil.example'}, {'Origin': 'null'}):
            with self.subTest(headers=headers):
                self.assertEqual(self.ask(**headers).status, 403)
        self.assertEqual(self.colab.seen, [])
        self.assertEqual(self.ask(Origin='http://localhost:8080').status, 200)

    def test_a_machine_that_is_gone_is_said_so(self):
        self.colab.close()
        answer = self.ask()
        self.assertEqual(answer.status, 502)
        self.assertIn('colab-llm status', json.loads(answer.read())['error']['message'])


class NotesTests(HomeCase):
    def test_times(self):
        for text, seconds in {'90m': 5400, '3h': 10800, '1h30m': 5400, '2d': 172800, '45': 2700, '1.5h': 5400}.items():
            self.assertEqual(notes.parse_span(text), seconds, text)
        for text in ('', 'soon', '3x', 'h', '-3h', '30m1h'):
            with self.assertRaises(ValueError, msg=text):
                notes.parse_span(text)

    def test_a_choice_is_read_back_and_a_broken_one_is_an_error(self):
        for keep in (notes.Idle(20), notes.Until(5.0), notes.Hold()):
            notes.save_keep('gpu-1', keep)
            self.assertEqual(notes.load_keep('gpu-1'), keep)
        self.assertIsNone(notes.load_keep('gpu-2'))
        for broken in ('{"mode": "forever"}', '{"mode": "idle", "minutes": "x"}', '[]', '{'):
            (self.home / 'keep/gpu-1.json').write_text(broken, encoding='utf-8')
            with self.assertRaises(ValueError, msg=broken):
                notes.load_keep('gpu-1')
        with self.assertRaises(ValueError):
            notes.load_keep('../settings')


class KeeperTests(unittest.TestCase):
    """The keep-alive loop with a simulated clock, without a tailnet."""

    def run_loop(self, reading, keep=None, idle_min=10, limit=200, release_fails=False):
        stops = []
        def beat(n):
            if n > limit:
                raise SystemExit('still kept')  # leaves the loop the way a killed process does
            llm = reading(n)
            return True, 'rc0', '' if llm is None else 'LLM_STATUS ' + json.dumps({'loaded': True, 'model': 'a-model', 'activity': None, **llm})
        helper = DaemonLoopTests()
        helper.addCleanup = self.addCleanup
        with contextlib.ExitStack() as stack:
            if keep:
                stack.enter_context(mock.patch.object(ka, 'chosen_keep', return_value=keep))
            try:
                return DaemonLoopTests._run(helper, idle_min=idle_min, beat_fn=beat, stops=stops,
                                            release_fails=release_fails, env_extra={'TAILNET_FQDN': '', 'LLAMA_API_KEY': ''})
            except SystemExit:
                return types.SimpleNamespace(stops=stops, beats=[0] * limit)

    @staticmethod
    def slot(n_past, busy=False):
        return {'slots': [{'is_processing': busy, 'n_past': n_past}]}

    def test_the_reading_inside_the_machine_decides(self):
        self.assertEqual(self.run_loop(lambda n: self.slot(5)).stops, [['ep']])
        self.assertEqual(self.run_loop(lambda n: self.slot(n)).stops, [])

    def test_a_server_that_cannot_be_read_is_not_taken_for_unused(self):
        """Its clock starts at the last reading: 9 idle minutes, then nothing to read, is not 10 idle minutes."""
        quiet = len(self.run_loop(lambda n: self.slot(5)).beats)
        unread = len(self.run_loop(lambda n: self.slot(5) if n <= quiet - 3 else None).beats)
        self.assertGreater(unread, quiet + 10)

    def test_a_machine_that_was_not_released_stays_kept_and_is_tried_again(self):
        run = self.run_loop(lambda n: self.slot(5), release_fails=True)
        self.assertGreater(len(run.stops), 5)

    def test_a_set_time_and_hold_come_before_idling(self):
        self.assertEqual(self.run_loop(lambda n: self.slot(n), notes.Until(time.time() - 1)).stops, [['ep']])
        self.assertEqual(self.run_loop(lambda n: self.slot(5), notes.Until(time.time() + 9e5)).stops, [])
        self.assertEqual(self.run_loop(lambda n: self.slot(5), notes.Hold()).stops, [])


class CommandLineTests(HomeCase):
    def run_it(self, *argv, **env):
        return subprocess.run([sys.executable, '-X', 'utf8', str(SCRIPT), *argv], capture_output=True, encoding='utf-8',
                              stdin=subprocess.DEVNULL, env={**os.environ, 'COLAB_UPDATE_CHECK': '0', **env})

    def test_help_and_mistakes_answer_in_the_users_language(self):
        self.assertIn('释放机器', self.run_it('--help', COLAB_LLM_LANG='zh').stdout)
        self.assertIn('release the machine', self.run_it('--help', COLAB_LLM_LANG='en').stdout)
        self.assertEqual(self.run_it('keep').returncode, 2)

    def test_failures_are_json_too(self):
        with mock.patch('update_notice.show'), contextlib.redirect_stdout(io.StringIO()) as out:
            code = colab_llm.main(['up', 'no-such-model', '--json'])
        self.assertEqual((code, json.loads(out.getvalue())['code']), (2, 'unknown_model'))
        with mock.patch('update_notice.show'), contextlib.redirect_stdout(io.StringIO()) as out:
            code = colab_llm.main(['up', '--gpu', 'T4', '--json'])
        self.assertEqual((code, json.loads(out.getvalue())['code']), (2, 'too_big'))

    def test_signed_out_is_exit_code_3(self):
        with mock.patch('update_notice.show'), mock.patch.object(account, 'snapshot', side_effect=AccountError(Problem.SIGNED_OUT)), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            code = colab_llm.main(['status', '--json'])
        self.assertEqual((code, json.loads(out.getvalue())['code']), (3, 'signed_out'))


if __name__ == '__main__':
    unittest.main()
