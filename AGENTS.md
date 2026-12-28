# Notes for coding agents

- This repository is the general tool. Read "What belongs here" in [CONTRIBUTING.md](CONTRIBUTING.md) before adding anything: personal prompts and presets, tools built for one kind of work, machine paths, account ids and debug logs go to the owner's private overlay, connected through settings (`webui_system_prompt`, `LOCAL_MCP_CWD`, `magpie_provider`, ...). When a request mixes the two, split it: the general mechanism here, the personal content there.
- Colab-yoga is a separate project. Everything the two rely on in each other is listed in Colab-yoga's [docs/integration.md](https://github.com/incredible404-rgb/Colab-yoga/blob/main/docs/integration.md): the runners file, the colab-cli release (`COLAB_CLI_VERSION` in `scripts/colab_path.py`, the same pin as Colab-yoga's `bridge/requirements.txt`), the shared Google token and sessions, the local MCP helper, the keep-alive state and the bridge commands. Change a row in both repositories or not at all; rely on nothing outside that list.
- Check before every commit: `cd scripts && python -X utf8 -m unittest discover -p "test_*.py"`. It must pass on Windows and macOS; tests stay offline.
- No workflow uses a GitHub Mac, and none is to: they are not to be had (2026-12-28). Once the commit is pushed, run the macOS half with the tool in a Colab-yoga clone beside this one; the result shows on the commit as "mac", and code is merged when both pass. Read a stranger's pull request before running it there. Never make the Mac a self-hosted runner: the repository is public.

  ```bash
  python ../Colab-yoga/tools/mac.py check <commit> --repo incredible404-rgb/colab-gpu-llm-service --run 'python3 -m venv .venv && .venv/bin/pip -q install requests && cd scripts && ../.venv/bin/python -X utf8 -m unittest discover -p "test_*.py"'
  ```
- Code and feature changes reach `main` through a pull request with green CI; docs-only or skill-only maintainer edits may skip the PR and CI and fast-forward directly to `main` with `[skip ci]` after local checks pass. Secrets (`.secrets.json`, private notebooks) are never committed.
