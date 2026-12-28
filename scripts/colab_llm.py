"""colab-llm: the command line tool to run your own LLM on a Google Colab GPU. Nothing else has to be installed.

  colab-llm                      what is running, what it costs, what to do next
  colab-llm login                sign in to Google, once
  colab-llm up [MODEL]           rent a GPU if none is there, load the model, or switch to it
  colab-llm connect              the address, key and model name for an agent or a chat app
  colab-llm keep --for 3h        how long the machine stays
  colab-llm down                 release it; billing stops

Installed with `uv tool install`, or run from a clone as `python -X utf8 scripts/colab_llm.py ...`.
Every command takes --json: one object on stdout, progress on stderr, `ok` in it, and on failure `code` and
`error`. Exit codes: 0 done, 1 failed, 2 wrong usage, 3 a person has to sign in, 4 Colab has no free machine.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import locale
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import machine_files  # noqa: E402

if not (HERE.parent / '.secrets.example.json').is_file():  # installed: this folder is replaced by every update
    os.environ.setdefault('COLAB_LLM_SECRETS', str(machine_files.home() / 'settings.json'))
    os.environ.setdefault('COLAB_USER_MODELS', str(machine_files.home() / 'user_models.json'))
    os.environ.setdefault('COLAB_YOGA_EXPORT', '0')

import colab_account  # noqa: E402
import colab_forward  # noqa: E402
import colab_path  # noqa: E402
import colab_service as service  # noqa: E402
import update_notice  # noqa: E402
from colab_account import AccountError, Problem  # noqa: E402
from stdio_utf8 import force_utf8  # noqa: E402

GPUS = ('G4', 'H100', 'A100', 'L4', 'T4')
GPU_MIB = {'G4': 97_887, 'H100': 81_559, 'A100': 81_920, 'L4': 23_034, 'T4': 15_360}  # the most Colab gives of each
EXIT = {Problem.SIGNED_OUT: 3, Problem.BAD_TOKEN: 3, Problem.BAD_CLIENT: 3, Problem.NO_CAPACITY: 4, Problem.NOT_NOW: 4}
WAIT_DEFAULT = '6h'
YOGA_ADDRESS = 'http://127.0.0.1:3427'  # Colab-yoga's own, docs/integration.md there


def _chinese() -> bool:
    chosen = os.environ.get('COLAB_LLM_LANG') or os.environ.get('LC_ALL') or os.environ.get('LANG')
    return (chosen or locale.getlocale()[0] or '').lower().startswith(('zh', 'chinese'))


ZH = _chinese()


def tr(zh: str, en: str) -> str:
    return zh if ZH else en


class Failed(Exception):
    def __init__(self, code: str, message: str, exit_code: int = 1):
        super().__init__(message)
        self.code, self.exit_code = code, exit_code


def explain(err: AccountError) -> str:
    p = Problem
    zh = {
        p.SIGNED_OUT: '还没有登录 Google。运行 colab-llm login。',
        p.BAD_TOKEN: '本机存的 Google 登录读不出来。运行 colab-llm login --switch 重新登录。',
        p.BAD_CLIENT: 'Google 不再接受这次登录用的客户端。运行 colab-llm login --switch 重新登录。',
        p.KEYRING: '系统凭据库用不了，Google 登录存在那里。',
        p.OFFLINE: '现在连不上 Google，检查网络或代理后再试。',
        p.NOT_NOW: 'Colab 暂时不给这个账号分配机器。加 --wait 会继续申请。',
        p.TOO_FAST: 'Colab 说申请得太频繁，过几分钟再试。',
        p.STOPPED: '已停止。',
        p.NO_CAPACITY: 'Colab 现在没有空闲的这种 GPU。加 --wait 会一直申请到有为止。',
        p.NOT_ENTITLED: '这个账号用不了这种 GPU：算力单元用完了，或者套餐不含它。',
        p.ELSEWHERE: '等待期间账号上已经从别处开出一台，没有再租第二台。用 colab-llm status 看看。',
        p.REFUSED: 'Google 没有接受这次登录。重新运行 colab-llm login。',
        p.COLAB: 'Colab 返回了错误，过一会儿再试。',
    }
    if not ZH or err.problem not in zh:
        return service.explain(err)
    return zh[err.problem] + ('（%s）' % err.detail if err.detail else '') + (
        '最后一次申请没收到回音，现在也查不到有没有开出机器：联网后运行 colab-llm status 看一眼。' if err.unsure else '') + (
        '同时分到的一台没能退回，正在计费：运行 colab-llm down %s。' % err.stuck if err.stuck else '')


# ─── Reading ─────────────────────────────────────────────────────────────────

def _machine(m: colab_account.Machine) -> dict:
    """One machine as `status` reports it. What only the keep-alive process knows is null without one."""
    session = next((n for n in m.names if service._keepalive_running(n)), None)
    kept = service.keepalive_state(session) if session else None
    yoga = any(n in service.YOGA_SESSION_NAMES for n in m.names)
    use = machine_files.load_use(m.endpoint)
    seen = kept or {}
    return {'id': m.endpoint, 'gpu': m.gpu, 'session': session or m.name,
            'kept_by': 'colab-llm' if kept else 'colab-yoga' if yoga else None, 'ours': bool(use) and not yoga,
            'model': seen.get('model'), 'loaded': seen.get('loaded'), 'busy': seen.get('busy'),
            'idle_minutes': seen.get('idle_min'), 'keep': seen.get('keep'), 'address': seen.get('address'),
            'units': round(use.units, 2) if use else None, 'since': use.started if use else None}


def status() -> dict:
    now = colab_account.snapshot()
    return {'ok': True, 'balance': round(now.balance, 2), 'rate_per_hour': round(now.rate, 2),
            'hours_left': round(now.balance / now.rate, 1) if now.rate else None,
            'machines': [_machine(m) for m in now.machines]}


def _keep_words(keep: dict | None) -> str:
    match machine_files.keep_from_json(keep) if keep else None:
        case machine_files.Idle(minutes=minutes):
            return tr('闲置 %g 分钟后释放', 'released after %g idle minutes') % minutes
        case machine_files.Until(at=at):
            return tr('留到 %s', 'kept until %s') % time.strftime('%m-%d %H:%M', time.localtime(at))
        case machine_files.Hold():
            return tr('一直留着，直到你释放，最多 24 小时', 'kept until you release it, 24 hours at most')
    return ''


def show_status(s: dict) -> None:
    left = tr('，按现在的速度还能用 %.1f 小时', ', %.1f hours at this rate') % s['hours_left'] if s['hours_left'] else ''
    print(tr('余额 %.2f 算力单元，每小时用 %.2f%s', 'Balance %.2f compute units, using %.2f an hour%s')
          % (s['balance'], s['rate_per_hour'], left))
    for m in s['machines']:
        print('\n%s  %s' % (m['gpu'] if m['gpu'] != 'NONE' else 'CPU', m['id']))
        if m['kept_by'] is None:
            print(tr('  不是 colab-llm 开的，或看管它的进程已停。释放：colab-llm down %s',
                     '  Not started by colab-llm, or its keeper has stopped. Release it: colab-llm down %s') % m['id'])
            continue
        if m['kept_by'] == 'colab-yoga':
            print(tr('  由 Colab-yoga 看管，模型和保留时间在它的窗口里看', '  Kept by Colab-yoga; its window has the model and the time'))
            continue
        state = (tr('正在回答', 'answering') if m['busy'] else tr('空闲 %.0f 分钟', 'idle for %.0f min') % (m['idle_minutes'] or 0)
                 ) if m['loaded'] else tr('还没加载好', 'not loaded yet')
        print(tr('  模型：%s（%s）', '  Model: %s (%s)') % (m['model'] or tr('无', 'none'), state))
        print(tr('  地址：%s', '  Address: %s') % (m['address'] + '/v1' if m['address'] else tr('没有，端口被占用', 'none, the port is taken')))
        print(tr('  保留：%s；这台已用约 %.2f', '  Kept: %s; it has used about %.2f') % (_keep_words(m['keep']), m['units'] or 0))


def cmd_status(args) -> dict:
    s = status()
    if args.json:
        return s
    while True:
        show_status(s)
        if not getattr(args, 'watch', False):
            break
        time.sleep(15)
        s = status()
        print('\x1b[2J\x1b[H', end='')
    if not s['machines']:
        print(tr('没有在计费的机器。开一台：colab-llm up', 'Nothing is billing. Start one: colab-llm up'))
    return s


def cmd_cost(args) -> dict:
    uses = machine_files.all_uses()
    now = time.time()
    total = {days: round(sum(u.units for u in uses if u.started > now - days * 86400), 2) for days in (1, 7, 30)}
    out = {'ok': True, 'units_last_days': {str(d): v for d, v in total.items()},
           'machines': [{'id': u.endpoint, 'gpu': u.gpu, 'started': u.started, 'hours': round((u.seen - u.started) / 3600, 2),
                         'units': round(u.units, 2), 'models': list(u.models)} for u in uses]}
    if not args.json:
        print(tr('近 24 小时约 %.2f，7 天 %.2f，30 天 %.2f 算力单元（只含由 colab-llm 看管的机器）',
                 'About %.2f units in 24 hours, %.2f in 7 days, %.2f in 30 (machines kept by colab-llm only)') % tuple(total.values()))
        for m in out['machines'][:15]:
            print('  %s  %-5s %5.2f h  %6.2f  %s' % (time.strftime('%m-%d %H:%M', time.localtime(m['started'])), m['gpu'],
                                                    m['hours'], m['units'], ', '.join(m['models'])))
    return out


# ─── Signing in ──────────────────────────────────────────────────────────────

def _pending() -> Path:
    return machine_files.home() / 'login.json'


def cmd_login(args) -> dict:
    if args.code:
        colab_account.finish_login(args.code, _pending())
    else:
        if not args.switch:
            with contextlib.suppress(AccountError):
                s = status()
                if not args.json:
                    print(tr('已经登录。要换账号：colab-llm login --switch', 'Already signed in. Another account: colab-llm login --switch'))
                    show_status(s)
                return s
        else:
            with contextlib.suppress(AccountError):
                _none_running()
        url = colab_account.begin_login(_pending())
        if args.json or not sys.stdin.isatty():
            if not args.json:
                print(tr('请本人打开这个地址并允许访问：', 'A person opens this address and allows access:') + '\n\n  %s\n' % url)
                print(tr('Google 会显示一个授权码，然后运行：', 'Google then shows a code. Run:') + ' colab-llm login --code <CODE>')
            return {'ok': True, 'signed_in': False, 'url': url, 'next': 'colab-llm login --code <CODE>'}
        import webbrowser
        print(tr('在浏览器里登录并允许访问，然后把 Google 显示的授权码粘贴回来。没有自动打开就复制这个地址：',
                 'Sign in and allow access in the browser, then paste the code Google shows. If nothing opened, use this address:')
              + '\n\n  %s\n' % url)
        webbrowser.open(url)
        colab_account.finish_login(input(tr('授权码：', 'Code: ')), _pending())
    s = status()
    if not args.json:
        print(tr('登录好了。', 'Signed in.'))
        show_status(s)
    return {**s, 'signed_in': True}


def cmd_logout(args) -> dict:
    with contextlib.suppress(AccountError):  # signed out already, or offline: then nothing says what runs
        _none_running()
    colab_account.sign_out()
    print(tr('已退出登录。Colab-yoga 和官方命令行用的是同一份登录，也一起退出了。',
             'Signed out, and with it Colab-yoga and the official command line, which share this sign-in.'))
    return {'ok': True, 'signed_in': False}


def _none_running() -> None:
    running = [m['id'] for m in status()['machines'] if m['ours'] or m['kept_by']]
    if running:
        raise Failed('machine_running', tr('这个账号上还有机器在跑，换了账号就管不到它了。先运行 colab-llm down：%s',
                                           'A machine still runs on this account and could not be managed from another. Run colab-llm down first: %s') % ', '.join(running))


# ─── The machine ─────────────────────────────────────────────────────────────

def _chosen_keep(args) -> machine_files.Keep | None:
    try:
        if args.idle:
            return machine_files.Idle(machine_files.parse_span(args.idle) / 60)
        if args.stay:
            span = machine_files.parse_span(args.stay)
            if span > machine_files.LONGEST_S:
                raise ValueError(tr('最长 24 小时', 'at most 24 hours'))
            return machine_files.Until(time.time() + span)
    except ValueError as err:
        raise Failed('usage', str(err), 2) from err
    return machine_files.Hold() if args.hold else None


def _model(slug: str | None) -> tuple[str, dict]:
    import colab_kernel
    if slug is None:
        return next(iter(colab_kernel.listed_models().items()))
    if slug not in colab_kernel.ALL_MODELS:
        raise Failed('unknown_model', tr('没有叫 %s 的模型。清单：colab-llm models', 'No model is called %s. See: colab-llm models') % slug, 2)
    return slug, colab_kernel.ALL_MODELS[slug]


def cmd_up(args) -> dict:
    slug, spec = _model(args.model)
    keep = _chosen_keep(args)
    try:
        wait_s = machine_files.parse_span(args.wait) if args.wait else 0
    except ValueError as err:
        raise Failed('usage', str(err), 2) from err
    if spec['min_vram_mib'] > GPU_MIB[args.gpu]:
        raise Failed('too_big', tr('%s 需要 %.0f GB 显存，%s 没有这么大。没有租机器。', '%s needs %.0f GB of GPU memory, more than a %s has. Nothing was rented.')
                     % (slug, spec['min_vram_mib'] / 1024, args.gpu), 2)
    if args.dry_run:
        config = service._config()
        service.preflight(config)
        code = service.headless_setup(slug, config, 0)
        s = status()
        same = [m for m in s['machines'] if m['gpu'] == args.gpu]
        size = sum(f['size'] for f in spec['files']) / 1e9
        print(tr('都准备好了：会%s一台 %s，下载 %.0f GB，加载 %s。没有租任何机器。',
                 'Ready: this would %s a %s, download %.0f GB and load %s. Nothing was rented.')
              % (tr('沿用', 'use') if same else tr('租', 'rent'), args.gpu, size, slug))
        return {'ok': True, 'dry_run': True, 'model': slug, 'gpu': args.gpu, 'reuses': bool(same), 'download_gb': round(size, 1),
                'script_bytes': len(code), 'balance': s['balance']}
    failed = service.cmd_start(slug, args.gpu, machine_files.DEFAULT_IDLE_MIN, False, False, wait_s=wait_s, keep=keep)
    there = status()['machines']
    if failed:
        raise Failed('start_failed', tr('没有启动成功，原因在上面的输出里。', 'It did not start; the output above says why. ')
                     + (tr('账号上还在计费的机器：%s。不要了就运行 colab-llm down <编号>。', 'Still billing on this account: %s. Run colab-llm down <id> for one you do not want.')
                        % ', '.join(m['id'] for m in there) if there else tr('没有机器在计费。', 'No machine is billing.')))
    used = next(m for m in there if m['gpu'] == args.gpu and m['session'])
    return _connection(used, args, spec['alias'])  # the keeper's note is up to a minute old


def _one(machines: list[dict], wanted: str | None) -> dict:
    """The machine named, or without a name the only one that is colab-llm's own."""
    found = [m for m in machines if (wanted in (m['id'], m['session']) if wanted else m['ours'])]
    if len(found) == 1:
        return found[0]
    if not found and not wanted and machines:
        raise Failed('not_ours', tr('账号上的机器不是 colab-llm 开的，没有动它：%s。要对它操作就写上编号。',
                                    'The machines on this account were not started by colab-llm and were left alone: %s. Name one to act on it.')
                     % ', '.join('%s (%s)' % (m['id'], m['kept_by'] or m['gpu']) for m in machines))
    if not found:
        raise Failed('no_machine', tr('没有这样的机器在跑。', 'No such machine is running.'))
    raise Failed('several_machines', tr('有好几台，请指明一台：', 'There are several, name one: ') + ', '.join(m['id'] for m in found), 2)


def cmd_down(args) -> dict:
    now = colab_account.snapshot()
    if not now.machines:
        print(tr('没有在计费的机器。', 'Nothing is billing.'))
        return {'ok': True, 'released': [], 'balance': round(now.balance, 2)}
    if args.all:
        going = list(now.machines)
    else:
        one = _one([_machine(m) for m in now.machines], args.machine)
        going = [m for m in now.machines if m.endpoint == one['id']]
    service.release_machines(going)
    after = colab_account.snapshot()
    gone = {m.endpoint for m in going}
    left = [m.endpoint for m in after.machines if m.endpoint in gone]
    if left:
        raise Failed('still_billing', tr('这些机器没有释放掉，还在计费：%s。再试一次，或到 colab.research.google.com 的「管理会话」里终止。',
                                         'Not released and still billing: %s. Try again, or end them under Manage sessions at colab.research.google.com.') % ', '.join(left))
    print(tr('已释放 %d 台，余额 %.2f。', 'Released %d, balance %.2f.') % (len(going), after.balance)
          + (tr('账号上还有 %d 台在跑。', ' %d more on the account.') % len(after.machines) if after.machines else ''))
    return {'ok': True, 'released': [m.endpoint for m in going], 'balance': round(after.balance, 2), 'still_running': len(after.machines)}


def cmd_keep(args) -> dict:
    keep = _chosen_keep(args)
    m = _one(status()['machines'], args.machine)
    if m['kept_by'] != 'colab-llm':
        raise Failed('not_kept_here', tr('这台不由 colab-llm 看管%s。', 'colab-llm does not keep this machine%s.')
                     % (tr('，请在 Colab-yoga 里改', '; change it in Colab-yoga') if m['kept_by'] else ''))
    machine_files.save_keep(m['id'], keep)
    data = machine_files.keep_to_json(keep)
    print(tr('好，这台%s，一分钟内生效。', 'Done: %s, within a minute.') % _keep_words(data))
    return {'ok': True, 'id': m['id'], 'keep': data}


def cmd_connect(args) -> dict:
    machines = sorted((m for m in status()['machines'] if m['kept_by']), key=lambda m: m['kept_by'] != 'colab-llm')
    if not machines:
        raise Failed('no_machine', tr('没有正在看管的机器。先运行 colab-llm up。', 'No machine is being kept. Run colab-llm up first.'))
    return _connection(machines[0], args)


def _connection(m: dict, args, serves: str | None = None) -> dict:
    """What to enter elsewhere to use this machine's model. serves: the model known to have just been loaded."""
    if m['kept_by'] == 'colab-yoga':
        m = {**m, 'address': YOGA_ADDRESS}
    if serves:
        m = {**m, 'model': serves, 'loaded': True}
    config = service._config()
    tailnet = 'http://%s:443/v1' % config['tailnet_fqdn'] if config['tailnet_fqdn'] else None
    out = {'ok': True, 'base_url': m['address'] + '/v1' if m['address'] else tailnet, 'tailnet_url': tailnet,
           'api_key': 'local', 'model': m['model'], 'loaded': m['loaded']}
    if tailnet:
        out['api_key'] = config['api_key']
    if not args.json:
        print(tr('接口（OpenAI 兼容）', 'OpenAI-compatible API'))
        print('  base_url  %s' % out['base_url'])
        print(tr('  api_key   随便填，例如 local', '  api_key   anything, for example local'))
        print('  model     %s' % (out['model'] or tr('（还不知道，一分钟后再看）', '(not known yet, ask again in a minute)')))
        if tailnet and tailnet != out['base_url']:
            print(tr('  其他设备（Tailscale） %s', '  other devices (Tailscale) %s') % tailnet)
        print(tr('聊天网页：', 'Chat page: ') + (out['base_url'] or '').removesuffix('/v1'))
    return out


LOG_CODE = """\
import glob, os
_found = sorted(glob.glob('/content/*/server.log'), key=os.path.getmtime)
print(_found[-1] if _found else 'no server.log yet')
if _found:
    print(''.join(open(_found[-1], encoding='utf-8', errors='replace').readlines()[-%d:]))
"""


def cmd_logs(args) -> dict:
    m = _one([m for m in status()['machines'] if m['session']], args.machine)
    if service.exec_stream(m['session'], LOG_CODE % args.lines, 90):
        raise Failed('exec_failed', tr('没能读到日志。', 'The log could not be read.'))
    return {'ok': True, 'id': m['id']}


# ─── Models ──────────────────────────────────────────────────────────────────

def _model_list(*args: str) -> dict:
    """add_model.py, whose last line is its answer; it is what Colab-yoga runs too."""
    done = subprocess.run([sys.executable, '-X', 'utf8', str(HERE / 'add_model.py'), *args], stdout=subprocess.PIPE,
                          stdin=subprocess.DEVNULL, encoding='utf-8', errors='replace')
    lines = [line for line in done.stdout.splitlines() if line.strip()]
    if not lines:
        raise Failed('model_list', 'add_model.py: exit %d' % done.returncode)
    answer = json.loads(lines[-1])
    if not answer['ok']:
        raise Failed('model_list', answer['error'])
    return answer


def cmd_models(args) -> dict:
    import colab_kernel
    if args.what == 'find':
        out = _model_list('inspect', '--', args.link)
        if not args.json:
            for c in out.get('choices') or []:
                print('  %s %-14s %6.1f GB  %s  %s' % ('*' if c['id'] == out.get('recommended') else ' ', c['id'], c['size_gb'],
                                                      tr('放得下', 'fits') if c['fits'] else tr('放不下', 'too big'), c.get('why') or ''))
            for r in out.get('suggestions') or []:
                print('  %s' % r['repo'])
            print(tr('* 是推荐的。加进清单：colab-llm models add <链接> --choice <名字>', '* is recommended. Add it: colab-llm models add <link> --choice <id>'))
        return out
    if args.what in ('add', 'remove', 'restore'):
        out = (_model_list('add', '--choice=' + args.choice, '--', args.link) if args.what == 'add'
               else _model_list(args.what, '--', args.slug))
        if not args.json:
            print({'add': tr('已加入：%s。运行：colab-llm up %s', 'Added %s. Run: colab-llm up %s'),
                   'remove': tr('已从清单移除：%s（%s）', 'Removed %s (%s)'),
                   'restore': tr('已放回清单：%s（%s）', 'Put back %s (%s)')}[args.what] % (out['name'], out['slug']))
        return out
    models = colab_kernel.listed_models()
    out = {'ok': True, 'default': next(iter(models)), 'removed': colab_kernel.load_removed_models(), 'models': [
        {'model': slug, 'served_as': spec['alias'], 'size_gb': round(sum(f['size'] for f in spec['files']) / 1e9, 1),
         'context': spec.get('context') or colab_kernel.CONTEXT_TOKENS, 'added': slug not in colab_kernel.MODELS}
        for slug, spec in models.items()]}
    if not args.json:
        for m in out['models']:
            print('  %s %-28s %6.1f GB  %4dK  %s' % ('*' if m['model'] == out['default'] else ' ', m['model'], m['size_gb'],
                                                    m['context'] // 1000, m['served_as']))
        print(tr('* 是不写名字时用的。换一个：colab-llm up <名字>', '* is used when no name is given. Another one: colab-llm up <name>'))
    return out


# ─── The command line ────────────────────────────────────────────────────────

class _Parser(argparse.ArgumentParser):
    json = False

    def error(self, message):
        if self.json:
            raise Failed('usage', '%s (%s --help)' % (message, self.prog), 2)
        super().error(message)


def parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument('--json', action='store_true', default=argparse.SUPPRESS, help=tr('给程序和 agent 看的输出', 'output for programs and agents'))
    top = _Parser(prog='colab-llm', parents=[common], description=tr(
        '命令行工具：在 Google Colab 的 GPU 上跑你自己的大模型。不带命令运行，会告诉你现在的状态和下一步。',
        'Command line tool: your own LLM on a Google Colab GPU. Run without a command, it says what is going on and what to do next.'))
    top.set_defaults(run=cmd_status, watch=False, json=False)
    top.add_argument('--version', action='version', version=update_notice.current_tag() if '--version' in sys.argv else '')
    sub = top.add_subparsers(metavar=tr('命令', 'command'))

    def command(name, run, words):
        p = sub.add_parser(name, parents=[common], help=words, description=words)
        p.set_defaults(run=run)
        return p

    def keep_options(p, required):
        group = p.add_mutually_exclusive_group(required=required)
        group.add_argument('--idle', metavar='45m', help=tr('闲置这么久就释放', 'release after this long without use'))
        group.add_argument('--for', dest='stay', metavar='3h', help=tr('留这么久，到点释放', 'keep it this long, then release'))
        group.add_argument('--hold', action='store_true', help=tr('一直留着，自己释放', 'keep it until you release it'))

    p = command('login', cmd_login, tr('登录 Google，只需一次', 'sign in to Google, once'))
    p.add_argument('--code', help=tr('Google 显示的授权码', 'the code Google showed'))
    p.add_argument('--switch', action='store_true', help=tr('换一个账号', 'use another account'))
    command('logout', cmd_logout, tr('退出登录', 'sign out'))
    p = command('up', cmd_up, tr('开机并加载模型；已经开着就换成这个模型', 'rent a GPU and load a model, or switch the running one to it'))
    p.add_argument('model', nargs='?', help=tr('模型名，见 colab-llm models', 'model name, see colab-llm models'))
    p.add_argument('--gpu', type=str.upper, choices=GPUS, default='G4')
    p.add_argument('--wait', nargs='?', const=WAIT_DEFAULT, metavar='6h', help=tr(
        '没有空位就一直申请，最多这么久（默认 6h）', 'keep asking while Colab has none, for at most this long (default 6h)'))
    p.add_argument('--dry-run', action='store_true', help=tr('只检查，不租机器', 'check everything, rent nothing'))
    keep_options(p, False)
    p = command('status', cmd_status, tr('余额、花费、机器和模型', 'balance, spending, machine and model'))
    p.add_argument('--watch', action='store_true', help=tr('每 15 秒刷新', 'refresh every 15 seconds'))
    command('connect', cmd_connect, tr('接到 agent 或聊天软件要填的地址', 'what to enter in an agent or chat app'))
    p = command('keep', cmd_keep, tr('机器留多久', 'how long the machine stays'))
    keep_options(p, True)
    p.add_argument('machine', nargs='?', help=tr('有好几台时指明一台', 'which one, when there are several'))
    p = command('down', cmd_down, tr('释放机器，停止计费', 'release the machine; billing stops'))
    p.add_argument('machine', nargs='?', help=tr('有好几台时指明一台', 'which one, when there are several'))
    p.add_argument('--all', action='store_true', help=tr('账号上的全部机器，包括别处开的', 'every machine on the account, also those started elsewhere'))
    p = command('models', cmd_models, tr('模型清单，增删模型', 'the model list; add or remove models'))
    p.set_defaults(what='list')
    what = p.add_subparsers(metavar=tr('操作', 'action'))
    for name, field, words in (
            ('find', 'link', tr('看一个 Hugging Face 链接里有什么、哪个放得下', 'what a Hugging Face link offers and what fits')),
            ('add', 'link', tr('从 Hugging Face 链接加一个', 'add one from a Hugging Face link')),
            ('remove', 'slug', tr('从清单移除', 'take one off the list')),
            ('restore', 'slug', tr('放回自带的一个', 'put back one that came with it'))):
        q = what.add_parser(name, parents=[common], help=words, description=words)
        q.set_defaults(what=name)
        q.add_argument(field)
        if name == 'add':
            q.add_argument('--choice', default='', help=tr('find 列出的名字，默认用推荐的', 'an id from find; default: the recommended one'))
    command('cost', cmd_cost, tr('用掉了多少算力单元', 'compute units used'))
    p = command('logs', cmd_logs, tr('模型服务的日志', 'the model server\'s log'))
    p.add_argument('-n', '--lines', type=int, default=60)
    p.add_argument('machine', nargs='?')
    return top


def main(argv: list[str] | None = None) -> int:
    force_utf8()
    argv = sys.argv[1:] if argv is None else argv
    _Parser.json = '--json' in argv
    try:
        args = parser().parse_args(argv)  # before anything slow: --help and typos answer at once
    except Failed as err:
        print(json.dumps({'ok': False, 'code': err.code, 'error': str(err)}, ensure_ascii=False))
        return err.exit_code
    if not colab_path.prefer_official_package() and service.CLI_PYTHON.exists() and Path(sys.executable).resolve() != service.CLI_PYTHON.resolve():
        try:
            return subprocess.run([str(service.CLI_PYTHON), '-X', 'utf8', str(Path(__file__).resolve()), *argv]).returncode
        except KeyboardInterrupt:  # the child got it too, and has cleaned up
            return 130
    code, out = 0, None
    try:
        with contextlib.redirect_stdout(sys.stderr) if args.json else contextlib.nullcontext():
            out = args.run(args)
    except AccountError as err:
        code, out = EXIT.get(err.problem, 1), {'ok': False, 'code': err.problem.value, 'error': explain(err)}
    except Failed as err:
        code, out = err.exit_code, {'ok': False, 'code': err.code, 'error': str(err)}
    except SystemExit as err:  # colab_service says what is wrong this way
        code, out = 1, {'ok': False, 'code': 'failed', 'error': str(err)}
    except KeyboardInterrupt:
        code, out = 130, {'ok': False, 'code': 'interrupted', 'error': tr('已中断。', 'Interrupted.')}
    except Exception as err:  # a bug: the whole of it for whoever reports it, and still an answer for a program
        traceback.print_exc()
        code, out = 1, {'ok': False, 'code': 'crashed', 'error': '%s: %s' % (type(err).__name__, err)}
    if args.json:
        print(json.dumps(out, ensure_ascii=False))
    elif code:
        print(out['error'], file=sys.stderr)
    update_notice.show()
    return code


if __name__ == '__main__':
    sys.exit(main())
