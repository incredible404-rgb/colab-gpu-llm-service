"""Thin wrapper for Qwen4-35B-A3B-Unbound-v1.4-Q8_0 (delegates to colab_kernel.py)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from colab_kernel import run_single

if __name__ == '__main__':
    run_single('qwen4-35b-unbound')
