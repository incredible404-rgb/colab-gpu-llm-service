import contextlib
import io
import json
import os
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest import mock

import update_notice as un


class VersionTests(unittest.TestCase):
    def test_only_plain_versions_compare(self):
        self.assertTrue(un.newer_than('v1.2.0', 'v1.1.9'))
        self.assertTrue(un.newer_than('v1.1.10', 'v1.1.9'))  # numbers, not text
        self.assertFalse(un.newer_than('v1.1.2', 'v1.1.2'))
        self.assertFalse(un.newer_than('v1.1.1', 'v1.1.2'))
        self.assertFalse(un.newer_than('v1.2.0-beta.1', 'v1.1.2'))  # a prerelease is never announced
        self.assertFalse(un.newer_than('v1.2.0', ''))
        self.assertFalse(un.newer_than('', 'v1.1.2'))


class NoticeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.state = Path(self.tmp.name) / 'cfg' / 'update-check.json'
        self.asked = []
        env = {k: v for k, v in os.environ.items() if k != 'COLAB_UPDATE_CHECK'}
        for patcher in (mock.patch.object(un, 'STATE', self.state),
                        mock.patch.object(un, 'current_tag', return_value='v1.1.2'),
                        mock.patch.object(un, 'latest_tag', side_effect=self._latest),
                        mock.patch.dict(os.environ, env, clear=True)):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.latest = 'v1.2.0'

    def _latest(self):
        self.asked.append(1)
        if isinstance(self.latest, Exception):
            raise self.latest
        return self.latest

    def test_a_newer_release_is_named_with_how_to_update(self):
        line = un.message(now=1_000_000)
        self.assertIn('v1.2.0 is out (this clone has v1.1.2)', line)
        self.assertIn('/releases/tag/v1.2.0', line)
        self.assertIn('pull --ff-only', line)
        self.assertIn('--all', line)  # `launch` and the browser run the notebooks, which only --all rebuilds
        self.assertEqual(json.loads(self.state.read_text(encoding='utf-8'))['latest'], 'v1.2.0')

    def test_github_is_asked_once_a_day_and_the_answer_is_kept(self):
        un.message(now=1_000_000)
        self.assertIn('v1.2.0', un.message(now=1_000_000 + 3600))
        self.assertEqual(len(self.asked), 1)
        un.message(now=1_000_000 + un.EVERY_S)
        self.assertEqual(len(self.asked), 2)

    def test_nothing_is_said_when_current_off_or_not_a_tagged_clone(self):
        self.latest = 'v1.1.2'
        self.assertEqual(un.message(now=1_000_000), '')
        self.latest = 'v1.2.0'
        with mock.patch.dict(os.environ, {'COLAB_UPDATE_CHECK': '0'}):
            self.assertEqual(un.message(now=9_000_000), '')
        with mock.patch.object(un, 'current_tag', return_value=''):
            self.assertEqual(un.message(now=9_000_000), '')
        self.assertEqual(len(self.asked), 1)  # neither of the last two asked GitHub

    def test_offline_keeps_quiet_and_waits_a_day(self):
        self.latest = OSError('no network')
        self.assertEqual(un.message(now=1_000_000), '')
        self.assertEqual(un.message(now=1_000_000 + 60), '')
        self.assertEqual(len(self.asked), 1)

    def test_show_writes_to_stderr_only_and_never_raises(self):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            un.show()
        self.assertEqual(out.getvalue(), '')
        self.assertIn('[update]', err.getvalue())
        with mock.patch.object(un, 'message', side_effect=RuntimeError('boom')), \
                contextlib.redirect_stderr(io.StringIO()):
            un.show()


class LatestTagTests(unittest.TestCase):
    def _serve(self, location):
        class Handler(BaseHTTPRequestHandler):
            def do_HEAD(self):
                if location:
                    self.send_response(302)
                    self.send_header('Location', location)
                else:
                    self.send_response(404)
                self.end_headers()

            def log_message(self, *args):
                pass

        server = HTTPServer(('127.0.0.1', 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return 'http://127.0.0.1:%d/latest' % server.server_address[1]

    def test_the_redirect_names_the_tag_and_is_not_followed(self):
        url = self._serve('https://github.com/o/r/releases/tag/v9.8.7')
        with mock.patch.object(un, 'LATEST_URL', url):
            self.assertEqual(un.latest_tag(), 'v9.8.7')

    def test_no_release_is_an_empty_tag(self):
        with mock.patch.object(un, 'LATEST_URL', self._serve('')):
            self.assertEqual(un.latest_tag(), '')


class ColdStartAndLocalUpdateTests(unittest.TestCase):
    def _hidden_kw(self):
        return {'creationflags': 0x08000000} if hasattr(__import__('subprocess'), 'CREATE_NO_WINDOW') else {}

    def test_fresh_cache_skips_git_subprocess_and_local_update_invalidates_notice(self):
        import subprocess
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            repo = root / 'repo'
            repo.mkdir()
            kw = dict(cwd=repo, capture_output=True, text=True, check=True, stdin=subprocess.DEVNULL, **self._hidden_kw())
            subprocess.run(['git', 'init'], **kw)
            subprocess.run(['git', 'config', 'user.email', 'test@example.com'], **kw)
            subprocess.run(['git', 'config', 'user.name', 'Test'], **kw)
            (repo / 'a.txt').write_text('1\n', encoding='utf-8')
            subprocess.run(['git', 'add', 'a.txt'], **kw)
            subprocess.run(['git', 'commit', '-m', 'init'], **kw)
            subprocess.run(['git', 'tag', 'v1.1.0'], **kw)

            state = root / 'update-check.json'
            env = {k: v for k, v in os.environ.items() if k != 'COLAB_UPDATE_CHECK'}
            with mock.patch.object(un, 'REPO', repo), mock.patch.object(un, 'STATE', state), \
                    mock.patch.object(un, 'latest_tag', return_value='v1.2.0') as latest_mock, \
                    mock.patch.dict(os.environ, env, clear=True):
                first = un.message(now=1_000_000)
                self.assertIn('v1.2.0 is out (this clone has v1.1.0)', first)
                self.assertEqual(latest_mock.call_count, 1)

                # Fresh cache, untouched repo: no git subprocess and no network call.
                with mock.patch.object(un, 'current_tag', side_effect=AssertionError('git must not run on fresh cache')):
                    second = un.message(now=1_000_000 + 60)
                self.assertIn('v1.2.0 is out (this clone has v1.1.0)', second)
                self.assertEqual(latest_mock.call_count, 1)

                # Local update (new commit + tag v1.2.0): stale notice disappears immediately without re-asking GitHub.
                (repo / 'a.txt').write_text('2\n', encoding='utf-8')
                subprocess.run(['git', 'add', 'a.txt'], **kw)
                subprocess.run(['git', 'commit', '-m', 'bump'], **kw)
                subprocess.run(['git', 'tag', 'v1.2.0'], **kw)
                third = un.message(now=1_000_000 + 120)
                self.assertEqual(third, '')
                self.assertEqual(latest_mock.call_count, 1)

                # Subsequent fresh call after local update skips git again.
                with mock.patch.object(un, 'current_tag', side_effect=AssertionError('git must not run after refresh')):
                    self.assertEqual(un.message(now=1_000_000 + 180), '')

    def test_import_and_fresh_cache_do_not_load_urllib_or_ssl(self):
        import subprocess
        import sys
        with tempfile.TemporaryDirectory() as td:
            state = Path(td) / 'update-check.json'
            stamp = un._repo_stamp()
            if not stamp:
                self.skipTest('not a git clone')
            state.write_text(json.dumps({
                'checked_at': 10_000_000_000.0, 'latest': 'v0.0.1',
                'current': 'v1.3.0', 'repo': str(un.REPO), 'repo_stamp': stamp,
            }), encoding='utf-8')
            code = (
                f"import sys; sys.path.insert(0, {str(Path(un.__file__).parent)!r}); "
                f"import update_notice as u; from pathlib import Path; "
                f"u.STATE = Path({str(state)!r}); "
                f"assert u.message() == ''; "
                f"loaded = sorted(m for m in ('urllib.request', 'ssl', 'subprocess') if m in sys.modules); "
                f"assert not loaded, loaded"
            )
            proc = subprocess.run([sys.executable, '-X', 'utf8', '-c', code],
                                  capture_output=True, text=True, **self._hidden_kw())
            self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_colab_cli_help_skips_update_notice(self):
        import subprocess
        import sys
        scripts_dir = Path(un.__file__).resolve().parent
        with tempfile.TemporaryDirectory() as td:
            home = Path(td) / 'home'
            cfg = home / '.config' / 'colab-cli'
            cfg.mkdir(parents=True)
            # Even with a fresh cached newer release, --help must not print [update] to stderr.
            (cfg / 'update-check.json').write_text(json.dumps({
                'checked_at': 10_000_000_000.0, 'latest': 'v9.9.9',
                'current': 'v1.0.0', 'repo': str(un.REPO), 'repo_stamp': un._repo_stamp(),
            }), encoding='utf-8')
            env = {k: v for k, v in os.environ.items() if k != 'COLAB_UPDATE_CHECK'}
            env.update(HOME=str(home), USERPROFILE=str(home))
            proc = subprocess.run([sys.executable, '-X', 'utf8', str(scripts_dir / 'colab_cli.py'), '--help'],
                                  env=env, capture_output=True, text=True, encoding='utf-8', **self._hidden_kw())
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn('colab_cli.py', proc.stdout)
            self.assertEqual(proc.stderr, '')


if __name__ == '__main__':
    unittest.main()
