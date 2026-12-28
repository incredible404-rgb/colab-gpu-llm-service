"""Loading third-party code when it is used, and only what is used.

Every command is a fresh process, and Colab-yoga starts one every 40 to 80 s while its window is open; importing
colab-cli and all it wants took far longer than the work. `Lazy` puts a name off until its first use. `load` also
keeps colab-cli and google-auth from importing what serves other commands than ours (terminal output, signing in,
service accounts): those names become Lazy too.

Colab-yoga carries this file and colab_account.py unchanged, as bridge/ files: change them in colab-gpu-llm-service.
"""
from __future__ import annotations

import importlib
import os
import platform
import sys
import threading
import types

# Imported at the top of modules we need, for functions we do not call.
SPARED = (
    "google.auth.jwt", "google.oauth2.service_account",  # signing with a service account's key
    "google_auth_oauthlib.flow",  # colab-cli's own sign-in; auth_url and auth_code load it
    "html2text", "rich.markdown", "rich.text", "typer",  # what the colab command prints
)
_LOCK = threading.RLock()


class _StandIn(types.ModuleType):
    """In a spared module's place while something imports names from it."""

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return Lazy(self.__name__, name)


def load(name: str):
    """import_module, without the spared modules."""
    with _LOCK:
        if name in sys.modules:
            return importlib.import_module(name)
        _know_windows()
        spared = [m for m in SPARED if m != name and m not in sys.modules]
        sys.modules.update((m, _StandIn(m)) for m in spared)
        try:
            module = importlib.import_module(name)
        finally:
            for m in spared:
                if isinstance(sys.modules.get(m), _StandIn):
                    del sys.modules[m]
        if "keyring" in sys.modules:
            _settle_keyring(sys.modules["keyring"])
        return module


class Lazy:
    """Stands in for a name in a module, or with no name for the module itself, until it is called,
    asked for an attribute or given one. Replacing the variable that holds it (tests) works. It is
    no class: an `except` clause needs the real one, isinstance does not."""

    def __init__(self, module: str, name: str = ""):
        self.__dict__.update(_module=module, _name=name, _real=None)

    def _load(self):
        if self._real is None:
            module = load(self._module)
            self.__dict__["_real"] = getattr(module, self._name) if self._name else module
        return self._real

    def __call__(self, *args, **kwargs):
        return self._load()(*args, **kwargs)

    def __getattr__(self, attr):
        if attr.startswith("__"):  # typing and mock look for these on everything
            raise AttributeError(attr)
        return getattr(self._load(), attr)

    def __setattr__(self, attr, value):
        setattr(self._load(), attr, value)

    def __delattr__(self, attr):
        delattr(self._load(), attr)

    def __instancecheck__(self, obj) -> bool:
        # Nothing can be an instance of a class whose module was never imported.
        module = sys.modules.get(self._module)
        if module is None or isinstance(module, _StandIn):
            return False
        return isinstance(obj, self._load())


def _know_windows() -> None:
    """keyring asks platform.system() as it is imported, for which Python queries WMI (40 ms) to
    learn details nobody here reads."""
    if sys.platform == "win32" and getattr(platform, "_uname_cache", 0) is None:
        v = sys.getwindowsversion()
        platform._uname_cache = platform.uname_result(
            "Windows", os.environ.get("COMPUTERNAME", ""), "11" if v.build >= 22000 else str(v.major),
            f"{v.major}.{v.minor}.{v.build}", os.environ.get("PROCESSOR_ARCHITECTURE", ""))


def _settle_keyring(keyring) -> None:
    """Without a setting keyring searches every installed package for backends (55 ms) and ends at
    Windows' own. Whoever chose a backend, by variable, file or call, keeps it."""
    config = os.path.join(os.environ.get("LOCALAPPDATA", ""), "Python Keyring", "keyringrc.cfg")
    if (sys.platform == "win32" and getattr(keyring.core, "_keyring_backend", 0) is None
            and "PYTHON_KEYRING_BACKEND" not in os.environ and not os.path.exists(config)):
        keyring.set_keyring(keyring.core.load_keyring("keyring.backends.Windows.WinVaultKeyring"))
