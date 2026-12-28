"""Offline local benchmark for colab-gpu-llm-service (kernel, CLI cold start, keepalive, optional --tests).

Usage:
  python -X utf8 scripts/bench_local.py --out bench.json          # default: kernel, cli, keepalive (<1 min)
  python -X utf8 scripts/bench_local.py --out bench.json --tests  # also run full unittest discover (3 runs)
  python -X utf8 scripts/bench_local.py --only kernel,cli         # subset of kernel,cli,keepalive,tests
"""
from __future__ import annotations

import argparse, ast, contextlib, io, json, os, platform, re, socket, statistics, subprocess, sys, tempfile, time, types
from pathlib import Path
from unittest import mock

ROOT, SCRIPTS, PART = Path(__file__).resolve().parents[1], Path(__file__).resolve().parent, "colab-gpu-llm-service-local"
SYN_CFG = {"tailnet_fqdn": "qwen.bench-sandbox.example.ts.net", "api_key": "bench-synthetic-key",
           "ts_client_id": "bench-synthetic-ts-id", "ts_client_secret": "bench-synthetic-ts-secret", "local_tailscale_ip": ""}


@contextlib.contextmanager
def alone(timeout=1800):
    """Only one benchmark at a time on this machine, whichever checkout it runs from."""
    path = Path(tempfile.gettempdir()) / "colab-yoga-bench.lock"
    with open(path, "a+b") as f:
        end = time.monotonic() + timeout
        while True:
            try:
                f.seek(0)
                if os.name == "nt":
                    import msvcrt; msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl; fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError:
                if time.monotonic() > end:
                    raise TimeoutError(f"another benchmark has held {path} for {timeout} s")
                time.sleep(0.5)
        try:
            yield
        finally:
            if os.name == "nt":
                f.seek(0); msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)


def result(name, values, unit="ms", note=""):
    vs = sorted(values)
    return {"name": name, "unit": unit, "n": len(vs), "median": statistics.median(vs),
            "p95": vs[min(len(vs) - 1, round(0.95 * (len(vs) - 1)))], "min": vs[0], "max": vs[-1], "note": note}


def timed(name, fn, n=15, warmup=1, note=""):
    values = []
    for i in range(warmup + n):
        t = time.perf_counter(); fn()
        if i >= warmup:
            values.append((time.perf_counter() - t) * 1000)
    return result(name, values, note=note)


def machine():
    cpu = platform.processor() or platform.machine()
    return f"{platform.system()} {platform.release()}, {cpu}, {os.cpu_count()} threads, Python {platform.python_version()}"


def run_hidden(cmd, **kw):
    kw.setdefault("stdin", subprocess.DEVNULL)
    if os.name == "nt":
        si = subprocess.STARTUPINFO()
        si.dwFlags, si.wShowWindow = si.dwFlags | subprocess.STARTF_USESHOWWINDOW, 0
        kw.setdefault("startupinfo", si)
        kw["creationflags"] = kw.get("creationflags", 0) | 0x08000000
    return subprocess.run(cmd, **kw)


def commit():
    return run_hidden(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def make_sandbox_env(td: Path) -> dict[str, str]:
    home, local, yoga = td / "home", td / "localappdata", td / "yoga"
    for d in (home / ".config" / "colab-cli", local, yoga):
        d.mkdir(parents=True, exist_ok=True)
    (home / ".config" / "colab-cli" / "update-check.json").write_text(
        json.dumps({"checked_at": time.time() + 3600, "latest": "v0.0.0"}), encoding="utf-8")
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    drop = {"HF_TOKEN", "MAGPIE_PROVIDER", "COLAB_NOTEBOOKS_DIR", "WEBUI_SYSTEM_PROMPT",
            "COLAB_BROWSERMCP_BRIDGE", "DRIVEFS_DB", "UV_TOOL_BIN_DIR", "BROWSER"}
    env = {k: v for k, v in os.environ.items() if k not in drop}
    env.update({
        "HOME": str(home), "USERPROFILE": str(home), "LOCALAPPDATA": str(local), "APPDATA": str(td / "roaming"),
        "XDG_CONFIG_HOME": str(home / ".config"), "XDG_DATA_HOME": str(td / "xdg_data"),
        "COLAB_USER_MODELS": str(td / "user_models.json"), "COLAB_YOGA_DIR": str(yoga),
        "LOCAL_MCP_CONFIG": str(td / "local-mcp.json"), "LOCAL_MCP_PORT": str(port),
        "LLAMA_API_KEY": SYN_CFG["api_key"], "TS_CLIENT_ID": SYN_CFG["ts_client_id"],
        "TS_CLIENT_SECRET": SYN_CFG["ts_client_secret"], "TAILNET_FQDN": SYN_CFG["tailnet_fqdn"], "PYTHONIOENCODING": "utf-8",
    })
    return env


def _cli_ms(cmd, env, cwd=ROOT):
    t = time.perf_counter()
    p = run_hidden(cmd, env=env, cwd=cwd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    dt = (time.perf_counter() - t) * 1000
    if p.returncode != 0:
        raise RuntimeError(f"{cmd} exited {p.returncode}: {p.stderr[-500:]}")
    return dt, p


def measure_kernel(run_locked) -> list[dict]:
    rows = []
    with tempfile.TemporaryDirectory(prefix="colab-bench-k-") as raw_td:
        td, env = Path(raw_td), make_sandbox_env(Path(raw_td))
        py = [sys.executable, "-X", "utf8", str(SCRIPTS / "colab_kernel.py")]
        for name, args, n in (
            ("1.kernel.cli_all_total_ms", ["--all", "--no-sync-magpie", "--output-dir", str(td / "nb")], 5),
            ("1.kernel.cli_runners_only_total_ms", ["--runners-only", "--no-sync-magpie"], 5),
            ("1.kernel.cli_single_sanitized_nb_ms", ["gemma4-31b", "--sanitized", "--output-dir", str(td / "san")], 5),
        ):
            if r := run_locked(name, lambda a=args, k=name, m=n: timed(k, lambda: _cli_ms(py + a, env), n=m, warmup=1)):
                rows.append(r)

        def inproc():
            if str(SCRIPTS) not in sys.path:
                sys.path.insert(0, str(SCRIPTS))
            import colab_kernel as ck
            specs = list(ck.MODELS.values())
            (td / "exp").mkdir(exist_ok=True)
            with mock.patch.dict(os.environ, env), mock.patch.object(ck, "USER_MODELS_FILE", td / "user_models.json"), \
                    contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                no_sw = [timed("_", lambda s=s: ck.build_notebook_dict(s, SYN_CFG, with_switch=False), n=1, warmup=0)["median"] for s in specs]
                sw = [timed("_", lambda s=s: ck.build_switch_code(s, SYN_CFG), n=1, warmup=0)["median"] for s in specs[:3]]
                exp = timed("1.kernel.export_yoga_runners_total_ms",
                            lambda: ck.export_yoga_runners(SYN_CFG, td / "exp" / "colab_kernel_runners.json"), n=5, warmup=1)
                cnt = {"nb": 0, "ast": 0, "ast_ms": 0.0, "assert": 0}
                orig_nb, orig_ast, orig_assert = ck.build_notebook_dict, ast.parse, ck._assert_prod_startup

                def w_ast(*a, **kw):
                    cnt["ast"] += 1; t0 = time.perf_counter(); out = orig_ast(*a, **kw)
                    cnt["ast_ms"] += (time.perf_counter() - t0) * 1000
                    return out

                gen_ms = []
                with mock.patch.object(ck, "build_notebook_dict", side_effect=lambda *a, **k: (cnt.__setitem__("nb", cnt["nb"] + 1), orig_nb(*a, **k))[1]), \
                        mock.patch.object(ast, "parse", side_effect=w_ast), \
                        mock.patch.object(ck, "_assert_prod_startup", side_effect=lambda *a, **k: (cnt.__setitem__("assert", cnt["assert"] + 1), orig_assert(*a, **k))[1]):
                    t0 = time.perf_counter()
                    with ck._build_cache_scope():
                        for slug in ck.MODELS:
                            tg = time.perf_counter(); ck.generate_one(slug, ["--output-dir", str(td / "flow")])
                            gen_ms.append((time.perf_counter() - tg) * 1000)
                        ck.export_yoga_runners(SYN_CFG, td / "exp" / "colab_kernel_runners.json")
                    flow_ms = (time.perf_counter() - t0) * 1000
            return [
                result("1.kernel.per_runner_no_switch_build_ms", no_sw), result("1.kernel.switch_cell_build_ms", sw),
                result("1.kernel.generate_one_with_switch_ms", gen_ms), exp,
                result("1.kernel.flow_all_plus_export_wall_ms", [flow_ms]),
                result("1.kernel.flow_build_nb_calls_total", [float(cnt["nb"])], unit="count"),
                result("1.kernel.flow_ast_parse_calls", [float(cnt["ast"])], unit="count"),
                result("1.kernel.flow_ast_parse_ms", [cnt["ast_ms"]]),
                result("1.kernel.flow_assert_prod_startup_calls", [float(cnt["assert"])], unit="count"),
            ]

        if r := run_locked("1.kernel.inproc", inproc):
            rows.extend(r)
    return rows


def measure_cli(run_locked) -> list[dict]:
    rows = []
    with tempfile.TemporaryDirectory(prefix="colab-bench-cli-") as raw_td:
        env, py = make_sandbox_env(Path(raw_td)), [sys.executable, "-X", "utf8"]
        show_code = f"import sys; sys.path.insert(0, {str(SCRIPTS)!r}); import update_notice; update_notice.show()"
        for name, cmd, n in (
            ("2.cli.bare_python.total_ms", [*py, "-c", "pass"], 9),
            ("2.cli.add_model.list.total_ms", [*py, str(SCRIPTS / "add_model.py"), "list"], 7),
            ("2.cli.local_mcp.status.total_ms", [*py, str(SCRIPTS / "local_mcp.py"), "status"], 5),
            ("2.cli.colab_meter.help.total_ms", [*py, str(SCRIPTS / "colab_meter.py"), "--help"], 7),
            ("2.cli.colab_cli.help.total_ms", [*py, str(SCRIPTS / "colab_cli.py"), "--help"], 7),
            ("2.cli.colab_kernel.list.total_ms", [*py, str(SCRIPTS / "colab_kernel.py"), "--list"], 7),
            ("2.cli.update_notice.script.total_ms", [*py, str(SCRIPTS / "update_notice.py")], 7),
            ("2.cli.update_notice.show.total_ms", [*py, "-c", show_code], 7),
        ):
            if r := run_locked(name, lambda c=cmd, k=name, m=n: timed(k, lambda: _cli_ms(c, env), n=m, warmup=1)):
                rows.append(r)
    return rows


def measure_keepalive(run_locked) -> list[dict]:
    def sample():
        if str(SCRIPTS) not in sys.path:
            sys.path.insert(0, str(SCRIPTS))
        import colab_keepalive as ka

        class _Done(Exception): pass
        class FakeRT:
            def __init__(self, *a, **k): pass
            def execute_code(self, code, timeout=None): return [{"output_type": "stream", "text": 'YOGA_STATUS {"idle_remaining_seconds": 1800}\n'}]
            def stop(self): pass

        light, full, cpu_batch = [], [], []
        with tempfile.TemporaryDirectory(prefix="colab-bench-ka-") as raw_td:
            home = Path(raw_td); (home / ".config/colab-cli").mkdir(parents=True)
            local = types.SimpleNamespace(endpoint="ep", token="t", url="u", token_expires_at=None, kernel_id="k", session_id="s", accelerator="G4")
            store, client = mock.Mock(), mock.Mock(colab_domain="https://colab.example")
            store.get.return_value = local
            client.session.credentials = None
            client.get_consumption_user_info.return_value = types.SimpleNamespace(consumption_rate_hourly=12.0, assignments_count=1)
            client.session.get.return_value = types.SimpleNamespace(status_code=200)
            client.list_assignments.return_value = [types.SimpleNamespace(endpoint="ep", runtime_proxy_info=types.SimpleNamespace(token="t", url="u"))]
            fake_state = types.SimpleNamespace(store=store, client=client, get_session=lambda name, **kw: local)
            class FakeSess:
                def get(self, *a, **kw): return types.SimpleNamespace(status_code=200, json=lambda: [{"is_processing": True, "n_past": 1}])
                def close(self): pass
            orig_init = ka.InProcessBeat.__init__
            SimBeat = type("SimBeat", (ka.InProcessBeat,), {
                "__init__": lambda self, st, s, **kw: orig_init(self, st, s, runtime_cls=FakeRT, exec_beat=lambda *a: (True, "rc0", ""))})
            for _ in range(4):
                clock, sleeps, last_p = {"now": 1000.0}, [], [None]
                def fake_sleep(sec):
                    now_p = time.perf_counter()
                    if last_p[0] is not None: (light if len(sleeps) % 2 == 1 else full).append((now_p - last_p[0]) * 1000)
                    last_p[0] = now_p; sleeps.append(sec); clock["now"] += max(0.0, sec)
                    if len(sleeps) >= 60: raise _Done()
                with mock.patch.object(ka, "_import_colab", return_value=(Exception, lambda: fake_state, lambda l, i: None, None)), \
                        mock.patch("pathlib.Path.home", return_value=home), \
                        mock.patch.dict(os.environ, {"TAILNET_FQDN": SYN_CFG["tailnet_fqdn"], "LLAMA_API_KEY": "k", "COLAB_KEEPALIVE_BEAT": "", "COLAB_LLM_HOME": raw_td}), \
                        mock.patch.object(ka.secrets_config, "SECRETS_FILE", home / "no-secrets.json"), \
                        mock.patch.object(ka, "InProcessBeat", SimBeat), mock.patch.object(ka.requests, "Session", side_effect=FakeSess), \
                        mock.patch.object(ka, "_stop_local_mcp"), mock.patch.object(ka, "open_address", return_value=None), \
                        mock.patch.object(ka, "delete_schtask"), mock.patch.object(ka.time, "sleep", side_effect=fake_sleep), \
                        mock.patch.object(ka.time, "monotonic", side_effect=lambda: clock["now"]):
                    c0 = time.process_time()
                    with contextlib.suppress(_Done): ka.main(["colab_keepalive.py", "bench", "45", "direct"])
                    cpu_batch.append((time.process_time() - c0) * 1000 / max(1, len(sleeps)))

        beater = ka.InProcessBeat(fake_state, "s", runtime_cls=FakeRT, exec_beat=lambda *a: (True, "rc0", ""))
        return [result("3.keepalive.light_cycle_local_wall_ms", light), result("3.keepalive.full_cycle_local_wall_ms", full),
                result("3.keepalive.avg_cycle_cpu_ms_batch", cpu_batch),
                timed("3.keepalive.inproc_beat_call_local_ms", lambda: beater.beat("missing"), n=100, warmup=5)]
    return run_locked("3.keepalive", sample) or []


def measure_tests(run_locked) -> list[dict]:
    walls, self_ms, diffs, counts = [], [], [], []
    cmd = [sys.executable, "-X", "utf8", "-m", "unittest"]
    with tempfile.TemporaryDirectory(prefix="colab-bench-tests-") as raw_td:
        env = make_sandbox_env(Path(raw_td))
        for idx in range(3):
            if (item := run_locked(f"4.tests.run{idx + 1}", lambda: _cli_ms(cmd, env, cwd=ROOT))) is None:
                continue
            wall_ms, proc = item
            m = re.search(r"Ran (\d+) tests in ([0-9.]+)s", proc.stderr + "\n" + proc.stdout)
            if not m: raise RuntimeError(f"cannot parse unittest summary: {proc.stderr[-400:]}")
            counts.append(int(m.group(1))); rep_ms = float(m.group(2)) * 1000
            walls.append(wall_ms); self_ms.append(rep_ms); diffs.append(max(0.0, wall_ms - rep_ms))
    if not walls: return []
    note = f"counts={counts}"
    return [result("4.tests.unittest_discover_wall_ms", walls, note=note),
            result("4.tests.unittest_self_reported_ms", self_ms, note=note),
            result("4.tests.unittest_discover_minus_self_ms", diffs, note=note)]


def main(argv=None):
    ap = argparse.ArgumentParser(description="Offline local benchmark for colab-gpu-llm-service")
    ap.add_argument("--out", type=Path, help="write JSON results here (common.py/compare.py compatible)")
    ap.add_argument("--only", help="comma-separated subset of kernel,cli,keepalive,tests")
    ap.add_argument("--tests", action="store_true", help="include full unittest discover (3 runs)")
    ap.add_argument("--lock-timeout", type=int, default=300, help="per-segment lock wait limit in seconds")
    args = ap.parse_args(argv)
    if (ROOT / ".secrets.json").exists(): raise SystemExit("Refusing to benchmark when .secrets.json exists.")
    if hasattr(sys.stdout, "reconfigure"): sys.stdout.reconfigure(encoding="utf-8")
    selected = set(args.only.split(",")) if args.only else ({"kernel", "cli", "keepalive"} | ({"tests"} if args.tests else set()))
    if bad := selected - {"kernel", "cli", "keepalive", "tests"}: raise SystemExit(f"unknown --only: {sorted(bad)}")

    def run_locked(label, fn):
        try:
            with alone(timeout=args.lock_timeout): return fn()
        except TimeoutError:
            print(f"[bench_local] SKIP {label} (lock timeout {args.lock_timeout}s)", file=sys.stderr, flush=True); return None

    t0, results = time.perf_counter(), []
    for key, fn in (("kernel", measure_kernel), ("cli", measure_cli), ("keepalive", measure_keepalive), ("tests", measure_tests)):
        if key in selected: results.extend(fn(run_locked))
    sha, mach = commit(), machine()
    print(f"{PART} @ {sha} · {mach} (total {time.perf_counter() - t0:.1f}s)")
    for r in results:
        print(f"  {r['name']:<48} {r['median']:>10.3f} {r['unit']:<6} p95 {r['p95']:>10.3f}  n={r['n']}  {r['note']}")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"part": PART, "commit": sha, "machine": mach, "results": results}, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
