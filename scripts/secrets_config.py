"""Shared configuration loader for the notebook generators.

Resolution order for every field: ``.secrets.json`` (repo root) -> environment variable -> placeholder.
``--sanitized`` skips the first two sources entirely, so a generated notebook can never carry a real
credential, tailnet name or Drive file id. ``--output-dir <dir>`` redirects the generated .ipynb files;
without it a sanitized build goes to notebooks/ and a private one to the git-ignored notebooks/private/.
"""
import json
import os
import re
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
# COLAB_LLM_SECRETS: for a copy of these scripts that is replaced whole, as the one Colab-yoga carries.
SECRETS_FILE = Path(os.environ.get('COLAB_LLM_SECRETS') or ROOT_DIR / '.secrets.json')
# Sanitized builds are committed in notebooks/. A private build carries real keys, so by default it goes to the
# git-ignored notebooks/private/ instead of overwriting the tracked file of the same name (which would block
# `git pull` in a skill directory that is itself a clone).
NOTEBOOKS_DIR = ROOT_DIR / 'notebooks'
PRIVATE_NOTEBOOKS_DIR = NOTEBOOKS_DIR / 'private'

# A value copied verbatim from .secrets.example.json ("<YOUR_...>", "qwen.<YOUR_TAILNET>.ts.net") is not a
# value: it must count as missing everywhere, or `start` would allocate a paid GPU with a dummy key.
_PLACEHOLDER_RE = re.compile(r'<\s*YOUR[_\s-]|^\s*<[^<>]*>\s*$', re.IGNORECASE)

# The four values `start` cannot run without; everything else is optional.
REQUIRED = ('api_key', 'ts_client_id', 'ts_client_secret', 'tailnet_fqdn')
# The three that put a runtime on a tailnet. The runners Colab-yoga loads do without them: the console has a
# way of its own to the model, and a tailnet is only for other devices.
TAILNET = ('ts_client_id', 'ts_client_secret', 'tailnet_fqdn')


def is_placeholder(value):
    """True for empty values and for example-file placeholders such as <YOUR_LLAMA_API_KEY>."""
    return not isinstance(value, str) or not value.strip() or bool(_PLACEHOLDER_RE.search(value))


def _unusable(field, value):
    # Free-text settings (empty placeholder in FIELDS) may legitimately contain angle brackets.
    if FIELDS[field][1]:
        return is_placeholder(value)
    return not isinstance(value, str) or not value.strip()


# field -> (environment variable, placeholder). An empty placeholder marks an optional setting that simply
# stays empty when unset (no warning, no guard); the others are credentials or ids.
FIELDS = {
    'api_key': ('LLAMA_API_KEY', '<YOUR_LLAMA_API_KEY>'),
    'ts_client_id': ('TS_CLIENT_ID', '<YOUR_TS_OAUTH_CLIENT_ID>'),
    'ts_client_secret': ('TS_CLIENT_SECRET', '<YOUR_TS_OAUTH_CLIENT_SECRET>'),
    'tailnet_fqdn': ('TAILNET_FQDN', 'qwen.<YOUR_TAILNET>.ts.net'),
    # Tailscale IP of the machine running local_mcp.py (the runtime's MCP forwarder dials it).
    'local_tailscale_ip': ('LOCAL_TAILSCALE_IP', '<YOUR_LOCAL_TAILSCALE_IP>'),
    'g4huihui_drive_id': ('G4HUIHUI_DRIVE_ID', '<YOUR_G4HUIHUI_NOTEBOOK_DRIVE_ID>'),
    'gemma31b_drive_id': ('GEMMA31B_DRIVE_ID', '<YOUR_GEMMA31B_NOTEBOOK_DRIVE_ID>'),
    'rvn27b_drive_id': ('RVN27B_DRIVE_ID', '<YOUR_RVN27B_NOTEBOOK_DRIVE_ID>'),
    'glm53_drive_id': ('GLM53_DRIVE_ID', '<YOUR_GLM53_NOTEBOOK_DRIVE_ID>'),
    # Optional settings, empty by default so a fresh clone carries nobody's habits.
    # Name of the Tailscale Service the runtime publishes (svc:<name>); empty = qwen. It must also be the
    # first label of tailnet_fqdn.
    'service_name': ('TS_SERVICE_NAME', ''),
    # System prompt the generated WebUI config starts with; empty = no system prompt.
    'webui_system_prompt': ('WEBUI_SYSTEM_PROMPT', ''),
    # Local "Colab Notebooks" folder generated notebooks are mirrored to; empty = never mirror.
    'notebooks_dir': ('COLAB_NOTEBOOKS_DIR', ''),
    # Legacy optional setting (kept for backward compatibility in existing .secrets.json files).
    # Magpie integration now uses the native dynamic magpie-colab-yoga plugin and never writes providers.json.
    'magpie_provider': ('MAGPIE_PROVIDER', ''),
}


def _arg_value(argv, flag):
    for i, a in enumerate(argv):
        if a == flag and i + 1 < len(argv):
            return argv[i + 1]
        if a.startswith(flag + '='):
            return a.split('=', 1)[1]
    return None


def _read_secrets(path):
    """Parse .secrets.json: the top level must be an object and every field a string.

    An empty string means "not configured", the same as leaving the key out: an optional field written as ""
    is dropped here, and a required one then resolves to a placeholder and is reported as missing.
    """
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
    except ValueError as e:
        raise SystemExit('%s is not valid JSON: %s' % (path.name, e))
    if not isinstance(data, dict):
        raise SystemExit('%s must be a JSON object at the top level, got %s' % (path.name, type(data).__name__))
    bad = [k for k, v in data.items() if not isinstance(v, str)]
    if bad:
        raise SystemExit('%s: fields must be strings: %s' % (path.name, ', '.join(sorted(bad))))
    return {k: v for k, v in data.items() if v.strip()}


def load_config(argv=None):
    """Return (config dict, sanitized bool, output_dir Path, sources dict field -> origin)."""
    argv = sys.argv[1:] if argv is None else argv
    sanitized = '--sanitized' in argv
    out_arg = _arg_value(argv, '--output-dir')
    # Whoever writes into the directory creates it: this loader is also called only to read settings.
    if out_arg:
        output_dir = Path(out_arg).expanduser().resolve()
    else:
        output_dir = NOTEBOOKS_DIR if sanitized else PRIVATE_NOTEBOOKS_DIR

    stored = {}
    if not sanitized and SECRETS_FILE.exists():
        stored = _read_secrets(SECRETS_FILE)
    config, sources = {}, {}
    for field, (env_name, placeholder) in FIELDS.items():
        if sanitized:
            config[field], sources[field] = placeholder, 'placeholder'
        elif not _unusable(field, stored.get(field)):
            config[field], sources[field] = stored[field], '.secrets.json'
        elif not _unusable(field, os.environ.get(env_name)):
            config[field], sources[field] = os.environ[env_name], 'env'
        else:
            config[field], sources[field] = placeholder, 'placeholder'
    return config, sanitized, output_dir, sources


def optional_setting(key, env_name=None):
    """One optional, non-secret setting from .secrets.json or the environment ('' when unset).

    For scripts that need a single path-like value and should not import the whole generator stack.
    """
    try:
        value = json.loads(SECRETS_FILE.read_text(encoding='utf-8')).get(key)
    except (OSError, ValueError, AttributeError):
        value = None
    if isinstance(value, str) and value.strip():
        return value.strip()
    return (os.environ.get(env_name or '', '') or '').strip() if env_name else ''


def missing_required(sources):
    """Required fields that resolved to a placeholder, i.e. were never really configured."""
    return [f for f in REQUIRED if sources.get(f, 'placeholder') == 'placeholder']


def runner_config(config):
    """(config for the runners, fields that are missing). All of TAILNET or none of it: with some, a value was
    forgotten, and the runtime would come up without the address its owner expects."""
    unset = [f for f in TAILNET if is_placeholder(config.get(f))]
    if unset and len(unset) < len(TAILNET):
        return config, unset
    out = dict(config)
    if unset:
        out.update(dict.fromkeys(TAILNET, ''))
    if is_placeholder(config.get('api_key')):
        out['api_key'] = 'local'  # nothing asks for it: the server listens on the runtime's own loopback
    return out, []


def report(config, sanitized, sources):
    """One line on where the values came from; never prints a value."""
    if sanitized:
        print('Config: --sanitized, every sensitive field is a placeholder')
        return
    origin = sorted(set(sources.values()))
    print('Config sources: ' + ', '.join(origin))
    missing = [f for f, s in sources.items() if s == 'placeholder' and FIELDS[f][1]]
    if missing:
        print('WARNING: no value for %s; placeholders were written (create .secrets.json from '
              '.secrets.example.json)' % ', '.join(missing), file=sys.stderr)


def guard_sync(sanitized, sources, config=None):
    """Refuse to push a notebook to Colab when it holds placeholders or empty values."""
    if '--sync-colab' not in sys.argv:
        return
    if sanitized or any(src == 'placeholder' for f, src in sources.items() if FIELDS[f][1]):
        raise SystemExit('--sync-colab needs real values from .secrets.json / environment; refusing to push '
                         'a notebook with placeholders')
    bad = sorted(f for f, v in (config or {}).items()
                 if f in FIELDS and FIELDS[f][1] and is_placeholder(v))
    if bad:
        raise SystemExit('--sync-colab refused: empty or <YOUR_...> placeholder value in %s' % ', '.join(bad))
