# colab-llm: a command line tool (CLI) to run your own LLM on Colab

[中文](README.md) | English

[![CI](https://github.com/incredible404-rgb/colab-gpu-llm-service/actions/workflows/ci.yml/badge.svg)](https://github.com/incredible404-rgb/colab-gpu-llm-service/actions/workflows/ci.yml)

**Since 1.5 this project is one command: `colab-llm`.** It rents a GPU with 96 GB of memory on Google Colab and runs the large language model you choose on it. Signing in, renting, loading and switching models, watching the cost, deciding how long to stay and releasing all happen in the terminal. Type it yourself or leave it to an agent.

```console
$ colab-llm up --wait --for 3h
$ colab-llm
Balance 612.40 compute units, using 12.35 an hour, 49.6 hours at this rate

G4  gpu-g4-s-…
  Model: Gemma-4-31B-it-ARA-Heretic-Q8_0 (idle for 2 min)
  Address: http://127.0.0.1:3428/v1
  Kept: kept until 12-28 21:30; it has used about 4.10
$ colab-llm down
```

Once a model runs, its address on this computer is always `http://127.0.0.1:3428`. Open it in a browser to chat; `/v1` is an OpenAI-compatible API. Another machine or another model later does not change it.

It has no window. If you want one, and a tray icon, use [Colab-yoga](https://github.com/incredible404-rgb/Colab-yoga) (its interface is in Chinese). It carries the model list from here, so this project need not be installed for it.

## The cost first

The GPU is rented from Google and needs paid Colab compute: Colab Pro, Pro+, a Google AI plan with Colab compute, or units [bought separately](https://colab.research.google.com/signup). 100 compute units (CU) are about 10 dollars. The default G4 uses about 12 CU an hour, so about 1.2 dollars (December 2026; the Colab page has the current numbers).

**Billing runs from the moment you get a machine until it is released, whether or not you are chatting.** That is why it is released after 45 idle minutes unless you say otherwise. While your computer sleeps nobody looks after the machine, and Colab usually takes it back within 20 to 35 minutes.

## Getting started

You need Windows 10/11 or a Mac with Apple silicon, and [uv](https://docs.astral.sh/uv/getting-started/installation/). uv brings Python and the official Colab CLI along.

```bash
uv tool install git+https://github.com/incredible404-rgb/colab-gpu-llm-service
colab-llm login        # opens the browser; paste the code Google shows. Once only
colab-llm up --dry-run # checks that everything is ready, rents nothing
colab-llm up           # rents a G4 and loads the default model
colab-llm down         # releases it; billing stops
```

An account that has never used Colab must first accept the terms on the [Colab page](https://colab.research.google.com/). If `colab-llm` is not found after installing, run `uv tool update-shell` and open a new terminal.

`up` downloads tens of gigabytes, up to more than a hundred. That usually takes a few minutes, sometimes longer. If loading fails, the machine it just rented is released.

## Everyday use

| To | Run |
|---|---|
| see what is going on, the balance and the next step | `colab-llm` |
| keep asking while there is no free machine, for up to 6 hours | `colab-llm up --wait` |
| switch to another model on the same machine | `colab-llm up gemma4-31b` |
| stay 3 hours, then release | `colab-llm keep --for 3h` |
| release after 20 idle minutes | `colab-llm keep --idle 20m` |
| stay until you release it | `colab-llm keep --hold` |
| see how much was used | `colab-llm cost` |
| read the model server's log | `colab-llm logs` |
| release every machine on the account, also those started in the browser or by Colab-yoga | `colab-llm down --all` |
| use another account, or sign out | `colab-llm login --switch`, `colab-llm logout` |

With `--wait`, billing starts the moment a machine comes. Switching deletes the model that was on the machine, then downloads the new one. `down` without `--all` releases only a machine `colab-llm` started itself. The three options of `keep` also work right after `up`. A machine is looked after for at most 24 hours, and Colab may take it back earlier.

## Models

`colab-llm models` lists the ones that come with it, their size and context length. For any other, give it the link of a GGUF model on Hugging Face:

```bash
colab-llm models find https://huggingface.co/author/model   # the versions, which fit a G4, which is recommended
colab-llm models add https://huggingface.co/author/model    # adds it, in the recommended version by default
colab-llm models remove <name>                              # one that came with it can be put back with restore
```

Messages about adding models are in Chinese for now.

## With an agent

To let an agent use the model, enter these (`colab-llm connect` prints them):

| Field | Value |
|---|---|
| OpenAI-compatible address | `http://127.0.0.1:3428/v1` |
| Model name | the one `colab-llm connect` shows |
| API key | anything, it is not checked |

To let an agent look after the machine, clone this repository into its skills folder, where it reads [SKILL.md](SKILL.md) (in Chinese):

```bash
git clone https://github.com/incredible404-rgb/colab-gpu-llm-service.git ~/.claude/skills/colab-gpu-llm-service
```

Every command takes `--json`: one JSON object on standard output, progress on standard error, and `code` and `error` when it failed. Exit codes: 0 done, 1 failed, 2 wrong usage, 3 a person has to sign in, 4 Colab has no free machine. No command waits for input, except `login` when a person runs it in a terminal.

## Settings

None are needed. To reach the model from a phone or another computer, or to set a default system prompt, copy [.secrets.example.json](.secrets.example.json) to `~/.config/colab-llm/settings.json` and fill it in; when you run from a clone, the file is `.secrets.json` in its root. Fill in all three Tailscale values or none; the steps are in [access from other devices](references/tailscale-serve.md) (in Chinese).

## Good to know

- Only this computer can reach the local address, and it refuses requests from pages of other sites. It checks no key, so every program on this computer can use it.
- Your conversation reaches the rented machine through Google's own Colab channel. That passes 4 KB at a time, so words arrive in small batches; the content is the same.
- Which GPUs you can rent, and whether one is free, is up to Google. A G4 often takes waiting.
- Everything on the machine is gone once it is released.
- **Keep a positive compute unit balance.** Under [Colab's rules](https://research.google.com/colaboratory/faq.html), free users may not bypass the notebook interface the way this does, and a paid account whose balance is used up falls back to the rules for free users. Using several accounts to get around limits is not allowed either. Google can restrict or close an account at any time; whether and how to use this is your decision.
- `up --wait` sends one request at a time, at least 3 seconds after the last refusal, and slows down when Colab says it asks too often. Google does not say that asking repeatedly like this is allowed. If that worries you, leave `--wait` out: it then only tries a few times within a minute, when there is no free machine or the network fails.

## Coming from the earlier commands

`python -X utf8 scripts/colab_cli.py start | status | stop` and the others still work and manage the same machine as `colab-llm`. From a clone, run the new command as `python -X utf8 scripts/colab_llm.py ...`; if the official Colab CLI is missing, it prints the command that installs it. The twelve `make_*_notebook.py` files are gone: use `python -X utf8 scripts/colab_kernel.py <model>` with the same options.

## More

- [How it works, in full](references/details.en.md): why the cold start is fast, the heartbeat, the browser fallback, the local tools bridge, what each file does
- [Troubleshooting and all settings](references/secrets-and-troubleshooting.md) (in Chinese)
- [Estimating the cost](references/cu-budget.md) (in Chinese)
- [Contributing](CONTRIBUTING.md)

## License

MIT, see [LICENSE](LICENSE).
