"""Offline tests: `python -X utf8 -m unittest` from the repository root runs them all."""
import atexit
import os
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

# What colab-llm notes about machines goes to a scratch folder, never to the user's.
os.environ['COLAB_LLM_HOME'] = tempfile.mkdtemp(prefix='colab-llm-tests-')
atexit.register(shutil.rmtree, os.environ['COLAB_LLM_HOME'], ignore_errors=True)
# And no test may read the sign-in of whoever runs them: a keyring that refuses stands in for the system's.
os.environ['PYTHON_KEYRING_BACKEND'] = 'keyring.backends.fail.Keyring'
