"""colab-llm: renting, switching and releasing with the real google-colab-cli client against a fake Colab, the
local address over real sockets, and the notes about a machine. Needs google-colab-cli, as the command does."""
import contextlib
import http.client
import io
import json
import os
import shutil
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
        for patch in (mock.patch.object(account, 'connect', return_value=self.state), mock.patch.object(account.time, 'sleep')):
            patch.start()
            self.addCleanup(patch.stop)

    def test_it_asks_until_there_is_a_machine_and_never_for_a_second_one(self):
        self.colab.answers = [503, 503, 'lost']
        told = []
        machine = account.rent('G4', 'm', 3600, lambda *a: told.append(a))
        self.assertEqual(len(set(self.colab.asked)), 1)  # one notebook in every request
        self.assertEqual([machine.endpoint], list(self.colab.machines.values()))
        self.assertEqual([t[3] for t in told], [Problem.NO_CAPACITY, Problem.NO_CAPACITY, Problem.OFFLINE])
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

    def test_a_machine_missing_for_a_moment_is_asked_for_again(self):
        self.colab.answers = [503, 'ok']
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(service._ensure_session('m', 'G4'), ('m', 'gpu-g4-2', True))
        self.assertTrue(notes.load_use('gpu-g4-2'))

    def test_ctrl_c_while_waiting_is_an_interruption(self):
        self.colab.answers = [503]
        with mock.patch.object(service, '_told_waiting', side_effect=KeyboardInterrupt):
            code, answer = self.run_cli('up', 'gemma4-31b', '--wait')
        self.assertEqual((code, answer['code'], self.colab.machines), (130, 'interrupted', {}))

    def test_one_that_could_not_be_given_back_is_ours_to_release(self):
        def elsewhere():
            self.colab.machines['x'] = 'gpu-g4-other'
        self.colab.on_ask = elsewhere
        self.colab.kept.add('gpu-g4-1')
        code, answer = self.run_cli('up', 'gemma4-31b')
        self.assertEqual((code, answer['code']), (1, 'machine_elsewhere'))
        self.assertIn('gpu-g4-1', answer['error'])
        self.colab.kept.clear()
        self.assertEqual(self.run_cli('down')[1]['released'], ['gpu-g4-1'])

    def test_a_sign_in_withdrawn_meanwhile_is_no_crash(self):
        from google.auth.exceptions import RefreshError
        with mock.patch.object(self.state._client, 'list_assignments', side_effect=RefreshError('gone', {'error': 'invalid_grant'})):
            code, answer = self.run_cli('status')
            self.assertEqual((code, answer['code']), (3, 'signed_out'))
            self.assertEqual(ka.release('gpu-1', lambda line: None), True)  # Colab itself took it back
            with mock.patch.object(self.state._client, 'unassign', side_effect=RefreshError('gone', {'error': 'invalid_grant'})):
                self.assertEqual(ka.release('gpu-1', lambda line: None), False)

    def test_ctrl_c_gives_back_a_machine_that_came_meanwhile(self):
        self.colab.answers = ['lost']

        def interrupt(*_):
            raise KeyboardInterrupt
        with self.assertRaises(KeyboardInterrupt):
            account.rent('G4', 'm', 3600, interrupt)
        self.assertEqual(self.colab.machines, {})

    def test_a_machine_from_another_program_ends_the_wait(self):
        def elsewhere():
            if len(self.colab.asked) == when:
                self.colab.machines['x'] = 'gpu-g4-other'
        self.colab.on_ask = elsewhere
        for when, answers in ((1, [503, 503]), (2, [503, 'ok'])):  # between two requests; while one is out
            with self.subTest(when=when):
                self.colab.answers, self.colab.machines, self.colab.asked = answers, {}, []
                with self.assertRaises(AccountError) as caught:
                    account.rent('G4', 'm', 3600)
                self.assertIs(caught.exception.problem, Problem.ELSEWHERE)
                self.assertEqual(list(self.colab.machines.values()), ['gpu-g4-other'])
                self.assertEqual(len(self.colab.asked), when)  # none after the other one was there

    def run_cli(self, *argv, load=0, reached=True, keeper=None):
        """colab-llm with the model's own script (`load` is how it ends) and the keep-alive process left out."""
        out, self.err, self.ran, self.stopped = io.StringIO(), io.StringIO(), [], []
        with contextlib.ExitStack() as on:
            for name, value in {'preflight': None, 'start_keepalive': None, 'stop_local_mcp': None, '_refresh_magpie_plugin': None,
                                'remote_check': reached, '_keepalive_running': keeper is not None, 'keepalive_state': keeper}.items():
                on.enter_context(mock.patch.object(service, name, return_value=value))
            on.enter_context(mock.patch.object(service, 'stop_keepalive', side_effect=self.stopped.append))
            on.enter_context(mock.patch.object(service, 'exec_stream', side_effect=lambda s, code, timeout_s: self.ran.append((s, code)) or load))
            on.enter_context(mock.patch('update_notice.show'))
            on.enter_context(contextlib.redirect_stdout(out))
            on.enter_context(contextlib.redirect_stderr(self.err))
            code = colab_llm.main([*argv, '--json'])
        return code, json.loads(out.getvalue())

    KEEPER = {'model': 'the-one-before', 'loaded': True, 'address': 'http://127.0.0.1:3428'}

    def test_up_answers_with_the_model_it_loaded(self):
        code, answer = self.run_cli('up', 'gemma4-31b', keeper=self.KEEPER)
        self.assertEqual((code, answer['base_url'], answer['loaded']), (0, 'http://127.0.0.1:3428/v1', True))
        self.assertEqual(answer['model'], 'Gemma-4-31B-it-ARA-Heretic-Q8_0')
        self.assertEqual(notes.is_loading('gpu-g4-1', lambda pid: True), False)

    def test_a_failed_up_gives_back_what_it_rented_and_nothing_else(self):
        self.colab.machines['x'] = 'gpu-t4-browser'
        code, answer = self.run_cli('up', 'gemma4-31b', load=1)
        self.assertEqual((code, answer['code']), (1, 'start_failed'))
        self.assertIn('gpu-t4-browser', answer['error'])  # which goes on billing
        self.assertEqual(list(self.colab.machines.values()), ['gpu-t4-browser'])

    def test_a_failed_up_says_when_the_machine_still_bills_and_leaves_its_keeper(self):
        for how in (self.colab.kept, self.colab.ignored):
            with self.subTest(refused=how is self.colab.kept):
                self.colab.machines, self.colab.asked = {}, []
                how.add('gpu-g4-1')
                _, answer = self.run_cli('up', 'gemma4-31b', load=1)
                self.assertIn('gpu-g4-1', answer['error'])
                self.assertEqual(self.stopped, [])
                how.clear()

    def test_another_model_goes_to_the_machine_that_is_there(self):
        """The session file is a dict; read as a list, the machine was never found and a second one was rented."""
        account.rent('G4', 'easycolab')
        code, answer = self.run_cli('up', 'gemma4-31b')
        self.assertEqual((code, answer['base_url']), (0, 'http://127.0.0.1:3427/v1'))  # Colab-yoga keeps this one
        self.assertEqual(len(self.colab.machines), 1)
        (session, script), = self.ran
        self.assertEqual(session, 'easycolab')
        compile(script, 'switch', 'exec')
        self.assertIn('shutil.rmtree(old_root', script)  # two large models do not fit on one disk

    def test_a_model_that_is_served_already_is_left_alone(self):
        import requests
        served = types.SimpleNamespace(json=lambda: {'data': [{'id': 'Gemma-4-31B-it-ARA-Heretic-Q8_0'}]})
        with mock.patch.object(requests, 'get', return_value=served), contextlib.redirect_stdout(io.StringIO()) as said, \
                mock.patch('os.kill', side_effect=AssertionError('the server was stopped')), \
                mock.patch.object(subprocess, 'getoutput', side_effect=AssertionError('the switch went on')):
            exec(compile(service.switch_setup('gemma4-31b', service._config()), 'switch', 'exec'), {})
        self.assertIn('Gemma-4-31B-it-ARA-Heretic-Q8_0', said.getvalue())

    def test_two_at_once_do_not_rent_two(self):
        import filelock
        with filelock.FileLock(self.home / 'rent.lock'):
            code, answer = self.run_cli('up', 'gemma4-31b')
        self.assertEqual((code, self.colab.asked), (1, []))
        self.assertIn('already', answer['error'])

    def test_a_machine_started_elsewhere_is_neither_taken_nor_doubled(self):
        self.colab.machines['x'] = 'gpu-browser'
        code, answer = self.run_cli('up', 'gemma4-31b')
        self.assertIn('gpu-browser', answer['error'])
        self.assertEqual((code, self.colab.asked), (1, []))

    @staticmethod
    def ours(name):
        endpoint = account.rent('G4', name).endpoint
        notes.save_use(notes.Use(endpoint, 'G4', time.time(), time.time()))
        return endpoint

    def test_down_releases_its_own_and_others_only_when_told(self):
        account.rent('G4', 'train')  # as `colab new -s train` leaves it: a name, but no note of ours
        self.colab.machines['x'] = 'gpu-browser'
        self.assertEqual(self.run_cli('down')[1]['code'], 'not_ours')
        self.assertEqual(len(self.colab.machines), 2)
        self.colab.machines = {}
        self.ours('mine')
        self.colab.machines['x'] = 'gpu-browser'
        code, answer = self.run_cli('down')
        self.assertEqual((code, answer['released'], self.stopped), (0, ['gpu-g4-2'], ['mine']))
        self.assertEqual(list(self.colab.machines.values()), ['gpu-browser'])
        self.assertIsNone(self.state.store.get('mine'))
        self.assertEqual(self.run_cli('down', '--all')[0], 0)
        self.assertEqual(self.colab.machines, {})

    def test_down_believes_the_account_not_the_answer(self):
        for how in (self.colab.kept, self.colab.ignored):
            self.colab.machines = {}
            endpoint = self.ours('mine')
            how.add(endpoint)
            code, answer = self.run_cli('down')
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


    def test_a_load_is_over_when_it_ends_or_its_process_is_gone(self):
        with notes.loading('gpu-1'):
            self.assertTrue(notes.is_loading('gpu-1', lambda pid: pid == os.getpid()))
            self.assertFalse(notes.is_loading('gpu-1', lambda pid: False))
        self.assertFalse(notes.is_loading('gpu-1', lambda pid: True))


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

    def test_loading_is_not_idling(self):
        with mock.patch.object(ka.machine_files, 'is_loading', return_value=True):
            self.assertEqual(self.run_loop(lambda n: None).stops, [])
            self.assertEqual(self.run_loop(lambda n: self.slot(5)).stops, [])  # the old model, during a switch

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

    def test_an_installed_copy_leaves_colab_yogas_list_alone(self):
        installed, local = self.home / 'site/colab_gpu_llm_service', self.home / 'local'
        shutil.copytree(SCRIPT.parent, installed, ignore=shutil.ignore_patterns('__pycache__'))
        runners = local / 'Colab-yoga/colab_kernel_runners.json'
        runners.parent.mkdir(parents=True)
        runners.write_text('{"its": "own"}', encoding='utf-8')
        done = subprocess.run([sys.executable, '-X', 'utf8', str(installed / 'colab_llm.py'), 'models', 'remove', 'gemma4-31b', '--json'],
                              capture_output=True, encoding='utf-8', stdin=subprocess.DEVNULL,
                              env={**os.environ, 'COLAB_UPDATE_CHECK': '0', 'COLAB_YOGA_DIR': str(runners.parent), 'LOCALAPPDATA': str(local)})
        self.assertEqual(json.loads(done.stdout)['slug'], 'gemma4-31b', done.stderr)
        self.assertEqual(json.loads((self.home / 'removed_models.json').read_text(encoding='utf-8')), ['gemma4-31b'])
        self.assertEqual(runners.read_text(encoding='utf-8'), '{"its": "own"}')

    def test_failures_are_json_too(self):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            code = colab_llm.main(['up', '--gpu', 'X', '--json'])
        self.assertEqual((code, json.loads(out.getvalue())['code']), (2, 'usage'))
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
