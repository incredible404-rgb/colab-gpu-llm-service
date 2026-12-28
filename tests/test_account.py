"""The saved Google token and signing in, against an in-memory keyring and a scripted Google. No network."""
import json
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import colab_account as account
import colab_path
from colab_account import AccountError, Problem

if not colab_path.prefer_official_package():
    raise unittest.SkipTest('google-colab-cli is not installed in this Python')

import keyring
from google.auth.exceptions import RefreshError, TransportError
from keyring.backend import KeyringBackend
from keyring.errors import KeyringError, PasswordDeleteError

KEY = ('google-colab-cli', 'oauth_token')


class MemoryKeyring(KeyringBackend):
    priority = 1

    def __init__(self):
        super().__init__()
        self.data, self.fail_writes, self.fail_all, self.deny_delete = {}, False, None, False

    def get_password(self, service, username):
        if self.fail_all:
            raise self.fail_all
        return self.data.get((service, username))

    def set_password(self, service, username, password):
        if self.fail_all or self.fail_writes:
            raise self.fail_all or KeyringError('locked')
        self.data[(service, username)] = password

    def delete_password(self, service, username):
        if self.fail_all:
            raise self.fail_all
        if self.deny_delete or self.data.pop((service, username), None) is None:
            raise PasswordDeleteError('missing or denied')


class WinCredError(Exception):
    """Stands in for win32ctypes' pywintypes.error: neither KeyringError nor OSError."""


class Case(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.dir = Path(directory.name)
        self.file = self.dir / 'token.json'
        self.ring, before = MemoryKeyring(), keyring.get_keyring()
        keyring.set_keyring(self.ring)
        self.addCleanup(keyring.set_keyring, before)
        self.patch(account.load('colab_cli.auth'), 'LEGACY_TOKEN_PATH', str(self.file))
        self.patch(account.time, 'sleep', lambda *_: None)
        account.forget_connection()
        self.addCleanup(account.forget_connection)

    def patch(self, target, name, value):
        patcher = mock.patch.object(target, name, value)
        patcher.start()
        self.addCleanup(patcher.stop)

    def problem(self, call=account.connect) -> Problem:
        with self.assertRaises(AccountError) as caught:
            call()
        return caught.exception.problem


class TokenStoreTests(Case):
    def test_a_file_from_an_old_release_moves_into_the_keyring(self):
        self.assertIsNone(account.TOKENS.read())
        self.file.write_text('{"refresh_token": "r"}', encoding='utf-8')
        self.assertEqual(account.TOKENS.read(), '{"refresh_token": "r"}')
        self.assertEqual(self.ring.data[KEY], '{"refresh_token": "r"}')
        self.assertFalse(self.file.exists())

    def test_the_file_is_kept_and_used_while_the_keyring_refuses(self):
        self.file.write_text('{"refresh_token": "r"}', encoding='utf-8')
        self.ring.fail_writes = True
        self.assertEqual(account.TOKENS.read(), '{"refresh_token": "r"}')
        self.assertTrue(self.file.exists())

    def test_the_keyring_wins_unless_it_cannot_be_read(self):
        for entry, wanted in (('{"refresh_token": "new"}', 'new'), ('not json', 'file')):
            with self.subTest(entry=entry):
                self.ring.data[KEY] = entry
                self.file.write_text('{"refresh_token": "file"}', encoding='utf-8')
                self.assertEqual(json.loads(account.TOKENS.read())['refresh_token'], wanted)
                self.assertFalse(self.file.exists())

    def test_nothing_readable_is_an_error_and_stays_where_it_is(self):
        self.file.write_text('not json', encoding='utf-8')
        self.assertRaises(ValueError, account.TOKENS.read)
        self.assertTrue(self.file.exists())
        self.assertEqual(self.problem(), Problem.BAD_TOKEN)

    def test_signing_out_removes_both_and_says_when_it_could_not(self):
        account.TOKENS.write('{"t": 1}')
        self.file.write_text('{}', encoding='utf-8')
        account.sign_out()
        account.sign_out()
        self.assertEqual((self.ring.data, self.file.exists()), ({}, False))
        account.TOKENS.write('{"t": 1}')
        self.ring.deny_delete = True
        self.assertEqual(self.problem(account.sign_out), Problem.KEYRING)
        self.assertIn(KEY, self.ring.data)

    def test_whatever_a_backend_raises_is_a_keyring_problem(self):
        self.ring.fail_all = WinCredError(1312, 'CredRead', 'no logon session')
        for call in (account.connect, account.sign_out):
            self.assertEqual(self.problem(call), Problem.KEYRING)


class ConnectTests(Case):
    def setUp(self):
        super().setUp()
        self.ring.data[KEY] = '{}'
        self.creds = mock.Mock(valid=False, refresh_token='r')
        self.creds.to_json.return_value = '{"token": "fresh"}'
        self.patch(account.Credentials, 'from_authorized_user_info', lambda info: self.creds)

    def test_a_passing_failure_is_tried_again_and_the_new_token_saved(self):
        for first in (TransportError('down'), RefreshError('server', retryable=True)):
            account.forget_connection()
            self.creds.refresh.side_effect = [first, None]
            self.assertIs(account.connect().client.session.credentials, self.creds)
            self.assertIs(account.checked(), self.creds)
            self.assertEqual(self.ring.data[KEY], '{"token": "fresh"}')

    def test_what_went_wrong_is_told_apart_and_the_token_kept(self):
        for error, wanted, tries in (
                (TransportError('down'), Problem.OFFLINE, account.REFRESH_TRIES),
                (RefreshError('revoked', {'error': 'invalid_grant'}), Problem.SIGNED_OUT, 1),
                (RefreshError('client', {'error': 'invalid_client'}), Problem.BAD_CLIENT, 1),
                (RefreshError('odd'), Problem.REFUSED, 1)):
            with self.subTest(wanted=wanted):
                self.creds.refresh.reset_mock()
                self.creds.refresh.side_effect = error
                self.assertEqual(self.problem(), wanted)
                self.assertEqual(self.creds.refresh.call_count, tries)
                self.assertEqual(self.ring.data[KEY], '{}')

    def test_signed_out_never_asks_on_the_terminal(self):
        self.ring.data.clear()
        with mock.patch('builtins.input', side_effect=AssertionError('it asked')):
            self.assertEqual(self.problem(), Problem.SIGNED_OUT)


class LoginTests(Case):
    def test_the_code_can_come_to_a_later_process(self):
        pending, seen = self.dir / 'login.json', {}
        url = account.begin_login(pending)
        self.assertTrue(url.startswith('https://accounts.google.com/'))
        verifier = json.loads(pending.read_text(encoding='utf-8'))['code_verifier']

        class Flow:
            oauth2session = types.SimpleNamespace(scope=['asked'])
            credentials = mock.Mock(**{'to_json.return_value': '{"token": "new"}'})

            def fetch_token(self, code):
                seen.update(code=code, verifier=self.code_verifier, scope=self.oauth2session.scope)
                if code == 'used':
                    raise ValueError('invalid_grant')
                return {'scope': 'granted'}
        flow = Flow()
        self.patch(account, '_flow', lambda: flow)
        self.assertEqual(self.problem(lambda: account.finish_login('used', pending)), Problem.REFUSED)
        self.assertEqual(self.ring.data, {})
        account.finish_login(' abc ', pending)
        self.assertEqual(seen, {'code': 'abc', 'verifier': verifier, 'scope': None})  # fewer scopes are no error
        self.assertEqual((flow.oauth2session.scope, self.ring.data[KEY]), ('granted', '{"token": "new"}'))
        self.assertEqual(self.problem(lambda: account.finish_login('abc', pending)), Problem.REFUSED)


if __name__ == '__main__':
    unittest.main()
