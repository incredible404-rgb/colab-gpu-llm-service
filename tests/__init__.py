"""Offline tests: `python -X utf8 -m unittest` from the repository root runs them all."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
