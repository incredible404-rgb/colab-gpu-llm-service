"""What this project and Colab-yoga use of google-colab-cli beyond its commands, checked against the installed
release. None of it is promised to stay: when a new release fails here, scripts/colab_account.py is what to change
first. .github/workflows/upstream.yml runs this against the newest release every week."""
import inspect
import os
import subprocess
import tomllib
import unittest
from pathlib import Path

import colab_path
from lazy_import import load

INSTALLED = colab_path.prefer_official_package()
ROOT = Path(__file__).resolve().parents[1]

NAMES = {
    'auth': ['KEYRING_SERVICE_NAME', 'KEYRING_USERNAME', 'LEGACY_TOKEN_PATH', 'PUBLIC_SCOPES', 'REMOTE_REDIRECT_URI'],
    'client': ['Accelerator', 'Assignment', 'ColabRequestError', 'RuntimeProxyInfo', 'Shape', 'TooManyAssignmentsError', 'Variant'],
    'common': ['state'],
    'contents': ['requests'],  # Colab-yoga puts one connection for the whole process in its place
}
CALLS = {  # what is called, and the parameters given to it
    'client.Prod': [],
    'client.Client': ['env', 'session'],
    'client.Client.assign': ['notebook_hash', 'variant', 'accelerator', 'shape'],
    'client.Client._get_assignment': ['notebook_hash', 'variant', 'accelerator', 'shape'],
    'client.Client._issue_request': ['endpoint', 'headers', 'params', 'schema'],
    'client.Client.get_consumption_user_info': [],
    'client.Client.list_assignments': [],
    'client.Client.unassign': ['endpoint'],
    'common.State.get_session': ['name', 'ignore_missing_session'],
    'common.State.prune_session': ['name'],
    'common.State.sync_sessions': [],
    'contents.ContentsClient': ['session_state'],
    'contents.ContentsClient.upload': ['local_path', 'remote_path'],
    'runtime.ColabRuntime': ['url', 'token', 'session_name', 'history', 'kernel_id', 'session_id', 'on_kernel_started', 'on_session_started'],
    'runtime.ColabRuntime.execute_code': ['code', 'allow_stdin', 'output_hook', 'timeout'],
    'runtime.ColabRuntime.stop': ['shutdown_kernel'],
    'state.StateStore': [],
    'state.StateStore.add': ['state'],
    'state.StateStore.get': ['name'],
    'state.StateStore.list': [],
    'state.StateStore.remove': ['name'],
}
FIELDS = {
    'state.SessionState': ['name', 'token', 'url', 'endpoint', 'token_expires_at', 'variant', 'accelerator', 'machine_shape', 'kernel_id', 'session_id'],
    'client.ListedAssignment': ['accelerator', 'endpoint', 'variant', 'machine_shape', 'runtime_proxy_info'],
    'client.RuntimeProxyInfo': ['token', 'url', 'token_expires_in_seconds'],
    'consumption.ConsumptionUserInfo': ['paid_compute_units_balance', 'consumption_rate_hourly', 'assignments_count'],
}


def found(dotted: str):
    module, *path = dotted.split('.')
    thing = load('colab_cli.' + module)
    for name in path:
        thing = getattr(thing, name)
    return thing


class PinTests(unittest.TestCase):
    def test_one_release_is_named_everywhere(self):
        needs = tomllib.loads((ROOT / 'pyproject.toml').read_text(encoding='utf-8'))['project']['dependencies']
        self.assertEqual(needs, ['google-colab-cli==' + colab_path.COLAB_CLI_VERSION])


@unittest.skipUnless(INSTALLED, 'google-colab-cli is not installed in this Python')
class OfficialTests(unittest.TestCase):
    def test_names(self):
        for module, names in NAMES.items():
            for name in names:
                with self.subTest(name='%s.%s' % (module, name)):
                    self.assertTrue(hasattr(load('colab_cli.' + module), name))
        self.assertEqual((found('auth.KEYRING_SERVICE_NAME'), found('auth.KEYRING_USERNAME')), ('google-colab-cli', 'oauth_token'))

    def test_calls(self):
        for dotted, wanted in CALLS.items():
            with self.subTest(call=dotted):
                self.assertLessEqual(set(wanted), set(inspect.signature(found(dotted)).parameters))

    def test_fields(self):
        for dotted, wanted in FIELDS.items():
            with self.subTest(model=dotted):
                self.assertLessEqual(set(wanted), set(found(dotted).model_fields))

    def test_what_is_set_from_outside_is_still_read(self):
        state = found('common.State')()
        for name in ('_client', '_sessions', 'store', 'history'):
            self.assertTrue(hasattr(state, name), name)
        source = inspect.getsource(found('client.Client'))
        for variable in ('COLAB_CLI_ASSIGN_RETRIES', 'COLAB_CLI_REQUEST_TIMEOUT'):
            self.assertIn(variable, source)

    def test_the_command_we_start(self):
        said = subprocess.run([colab_path.find_colab(), 'exec', '--help'], capture_output=True, encoding='utf-8', errors='replace',
                              stdin=subprocess.DEVNULL, env={**os.environ, 'PYTHONIOENCODING': 'utf-8', 'COLUMNS': '200'}).stdout
        for option in ('--session', '--file', '--timeout'):
            self.assertIn(option, said)


if __name__ == '__main__':
    unittest.main()
