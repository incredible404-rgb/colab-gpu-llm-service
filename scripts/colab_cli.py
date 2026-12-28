"""`python -X utf8 scripts/colab_cli.py start | launch | verify | yoga | status | stop`: the earlier commands, kept working.

The code is in colab_service.py. It moved because this file has the name of the official package `colab_cli`,
and hid it from every script beside it. New work goes to `colab-llm` (colab_llm.py).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import colab_service

if __name__ == '__main__':
    sys.exit(colab_service.run(sys.argv[1:]))
