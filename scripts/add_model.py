"""This machine's model list: add a GGUF model from a Hugging Face link, remove one, put one back.

  python -X utf8 scripts/add_model.py inspect <link>                 what the repository offers and what fits the GPU
  python -X utf8 scripts/add_model.py add <link> [--choice <id>]     register one of them and export the runners
  python -X utf8 scripts/add_model.py remove <slug>                  take a model off the list
  python -X utf8 scripts/add_model.py restore <slug>                 put back one that came with this project
  python -X utf8 scripts/add_model.py list                           the removed ones that can be put back

<link> is a repository or file page on huggingface.co, or org/name. The last line on stdout is one JSON object
({"ok": true, ...} or {"ok": false, "error": "..."}); Colab-yoga reads that line. It never holds a key.

Added models live in user_models.json next to .secrets.json (not in git), in the schema of colab_kernel.MODELS,
and are forgotten when removed. One of MODELS itself is only noted in removed_models.json, next to it.
Nothing here starts or needs a GPU. What a repository says about itself is a stranger's data: names and paths are
checked against a narrow pattern before they reach a file or the generated notebook.
"""
from __future__ import annotations

import argparse
import ast
import contextlib
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import colab_kernel as ck
import gguf_remote as gguf
from secrets_config import load_config
from stdio_utf8 import force_utf8

HUB = 'https://huggingface.co'
AGENT = 'colab-gpu-llm-service'
GIB = 1024 ** 3
# The G4 every model here is planned for. Of its 97,887 MiB a program gets 97,251 (measured: used plus free);
# the rest of the difference is a margin, since a miss costs a download on a paid GPU.
GPU_MIB = 96_500
# Compute buffers, recurrent state and the draft context. Measured 6.4 GiB on Qwen4-35B at 256K; rounded up.
OVERHEAD = 7 * GIB
MAX_FILES = 150 * GIB
CONTEXTS = (500_000, 262_144, 131_072, 65_536, 32_768)
KV_BYTES = 34 / 32  # q8_0, the cache type the notebook asks for
FAMILIES = ('qwen4', 'qwen38_fn', 'gemma4', 'glm5_next', 'qwen35', 'nemotron')
EFFORTS = {'xhigh': '用中文思考，尽量深入。', 'high': '用中文思考。', 'medium': '用中文思考，简短些。', 'low': '用中文思考，越短越好。'}
# Architectures for which llama.cpp CPP_TAG builds a draft-mtp graph from the layers inside the main file.
MTP_ARCHS = {'bailingmoe3', 'cohere2moe', 'deepseek2', 'deepseek32', 'deepseek4', 'glm-dsa', 'glm4moe', 'glm5-next',
             'hy_v3', 'mellum', 'mimo2', 'nemotron_h_moe', 'qwen35', 'qwen35moe', 'qwen3next', 'qwen4exp', 'step35',
             'xing4_0'}
_REPO = re.compile(r'[A-Za-z0-9][\w.-]*/[A-Za-z0-9][\w.-]*', re.ASCII)
_REV = re.compile(r'[\w.-]+(?:/[\w.-]+)*', re.ASCII)
_PATH = re.compile(r'[\w.+()-]+(?:/[\w.+()-]+)*', re.ASCII)
_SHARD = re.compile(r'^(.*)-(\d{5})-of-(\d{5})$')
_QUANT = re.compile(r'(?:^|[-_.])((?:UD-|RCO-|GSQ-|i1-)*(?:IQ\d\w*|TQ\d\w*|Q\d\w*|BF16|FP?16|F32)(?:-Paired)?)$', re.I)
_SIDE_FILE = re.compile(r'^(mtp|dflash|draft|eagle)[-_.]|imatrix|lora|vocab')


class AddError(Exception):
    """Something the user can act on, said in their language."""

    def __init__(self, message: str, **extra):
        super().__init__(message)
        self.extra = extra


# ─── Hugging Face ────────────────────────────────────────────────────────────

def parse_link(link: str) -> tuple[str, str, str]:
    """(repo, revision, path) of what was pasted; revision and path are '' when the link names none."""
    text = link.strip().strip('<>"\'')
    if '://' in text or text.lower().startswith(('huggingface.co/', 'hf.co/', 'www.huggingface.co/')):
        url = urllib.parse.urlsplit(text if '://' in text else 'https://' + text)
        if (url.hostname or '').lower() not in ('huggingface.co', 'www.huggingface.co', 'hf.co'):
            raise AddError('只认 Hugging Face 的链接（huggingface.co/作者/模型）。')
        parts = [urllib.parse.unquote(p) for p in url.path.split('/') if p]
    else:
        parts = [p for p in text.split('/') if p]
    if len(parts) < 2 or parts[0] in ('datasets', 'spaces', 'models', 'docs', 'collections'):
        raise AddError('这不是模型页的链接。打开模型主页，复制地址栏里的 huggingface.co/作者/模型。')
    repo, rev, path = '/'.join(parts[:2]), '', ''
    if len(parts) > 3 and parts[2] in ('tree', 'blob', 'resolve', 'raw'):
        rev, path = parts[3], '/'.join(parts[4:])
        if rev == 'refs' and len(parts) > 5:  # refs/pr/3
            rev, path = '/'.join(parts[3:6]), '/'.join(parts[6:])
    good = _REPO.fullmatch(repo) and (not rev or _REV.fullmatch(rev)) and (not path or _PATH.fullmatch(path))
    if not good or '..' in rev + path:
        raise AddError('链接里有认不出的字符，请直接从浏览器地址栏复制。')
    return repo, rev, path


def _headers() -> dict:
    headers = {'User-Agent': AGENT}
    token = os.environ.get('HF_TOKEN', '').strip()
    if not token:
        with contextlib.suppress(OSError):
            token = (Path.home() / '.cache/huggingface/token').read_text(encoding='utf-8').strip()
    if token:
        headers['Authorization'] = 'Bearer ' + token
    return headers


def _get_json(url: str, timeout: float = 20):
    with urllib.request.urlopen(gguf.request(url, _headers()), timeout=timeout) as resp:
        return json.loads(resp.read().decode('utf-8'))


def fetch_repo(repo: str, rev: str) -> dict:
    version = f'/revision/{urllib.parse.quote(rev, safe="")}' if rev else ''
    try:
        return _get_json(f'{HUB}/api/models/{repo}{version}?blobs=true')
    except urllib.error.HTTPError as err:
        if err.code in (401, 403, 404):
            raise AddError('Hugging Face 上找不到这个模型%s。私有或需要申请的模型，要先在本机登录 Hugging Face（或设 HF_TOKEN）。'
                           % ('的这个版本' if rev else '')) from err
        raise AddError(f'Hugging Face 返回了错误 {err.code}，过一会儿再试。') from err
    except (OSError, ValueError) as err:
        raise AddError(f'连不上 Hugging Face（{type(err).__name__}），检查网络后再试。') from err


def gguf_versions_of(repo: str) -> list[dict]:
    """The most downloaded GGUF repositories made from `repo`, for a link to the original weights."""
    query = urllib.parse.urlencode({'filter': f'base_model:quantized:{repo}', 'sort': 'downloads', 'direction': '-1',
                                    'limit': '30'})
    try:
        found = _get_json(f'{HUB}/api/models?{query}')
    except (OSError, ValueError):
        return []
    found = [m for m in found if 'gguf' in (m.get('tags') or []) and _REPO.fullmatch(str(m.get('id')))]
    return [{'repo': m['id'], 'downloads': int(m.get('downloads') or 0)} for m in found[:5]]


def _header(repo: str, rev: str, file: dict, first: int = 1024 * 1024) -> dict:
    name = Path(file['path']).name
    url = f'{HUB}/{repo}/resolve/{rev}/{urllib.parse.quote(file["path"])}'
    try:
        return gguf.read_header(gguf.http_fetcher(url, _headers()), file['size'], first)
    except urllib.error.HTTPError as err:
        if err.code in (401, 403):
            raise AddError('这个模型要先在 Hugging Face 上同意它的条款，并在本机登录（或设 HF_TOKEN）。') from err
        raise AddError(f'读不到 {name}（HTTP {err.code}）。') from err
    except gguf.GGUFError as err:
        raise AddError(f'{name} 的文件头读不懂：{err}。') from err
    except OSError as err:
        raise AddError(f'读 {name} 时断线（{type(err).__name__}），再试一次。') from err


# ─── What a repository offers ────────────────────────────────────────────────

def split_files(siblings: list[dict]) -> tuple[list[dict], list[dict]]:
    """(choices, projectors). A choice is one quantisation: its shards in order, complete."""
    groups, projectors = {}, []
    for item in siblings:
        path = str(item.get('rfilename') or '')
        lfs = item.get('lfs') or {}
        file = {'path': path, 'size': int(lfs.get('size') or item.get('size') or 0), 'sha256': str(lfs.get('sha256') or '')}
        if not path.lower().endswith('.gguf') or not _PATH.fullmatch(path) or '..' in path or file['size'] <= 0:
            continue
        stem = path[:-len('.gguf')]
        name = stem.rsplit('/', 1)[-1].lower()
        if 'mmproj' in name:
            projectors.append(file)
        elif not _SIDE_FILE.search(name) and '/mtp/' not in '/' + path.lower():
            shard = _SHARD.match(stem)
            key, nth, count = (shard.group(1), int(shard.group(2)), int(shard.group(3))) if shard else (stem, 1, 1)
            groups.setdefault(key, []).append((nth, count, file))
    choices = []
    for key, parts in groups.items():
        parts.sort(key=lambda p: p[0])
        if [p[0] for p in parts] == list(range(1, parts[0][1] + 1)):  # a set with a part missing cannot load
            choices.append({'id': key, 'files': [p[2] for p in parts], 'size': sum(p[2]['size'] for p in parts)})
    return sorted(choices, key=lambda c: c['size']), projectors


def pick_projector(projectors: list[dict]) -> dict | None:
    def rank(file):
        name = Path(file['path']).stem.lower()
        return next((i for i, tag in enumerate(('bf16', 'f16', 'q8_0', 'f32')) if tag in name), 9), len(file['path'])
    return min(projectors, key=rank) if projectors else None


def quant_of(choice_id: str) -> str:
    match = _QUANT.search(choice_id.rsplit('/', 1)[-1])
    return match.group(1) if match else ''


def kv_cache_bytes(kv: dict, context: int) -> int:
    """The attention cache at `context` tokens. Layers without one (recurrent, linear) are left out where the
    header says so; what it does not say counts in full, which errs towards a smaller context."""
    def arch(key, default=None):
        value = kv.get(f"{kv.get('general.architecture')}.{key}")
        return default if value is None else value

    def at(value, layer, default=0):
        if isinstance(value, list):
            return value[layer] if layer < len(value) else default
        return value if value is not None else default

    heads, layers = arch('attention.head_count', 0), int(arch('block_count', 0))
    interval, recurrent = arch('full_attention_interval'), arch('attention.recurrent_layers')
    window, windowed = arch('attention.sliding_window', 0), arch('attention.sliding_window_pattern')
    # Sparse attention (DSA, QSA) keeps an index of keys beside the cache.
    index = arch('attention.indexer.head_count', 0) * arch('attention.indexer.key_length', 0)
    total = 0.0
    for layer in range(layers):
        if isinstance(recurrent, list):
            if at(recurrent, layer, False):
                continue
        elif isinstance(interval, int) and interval > 1 and (layer + 1) % interval:
            continue
        width = arch('embedding_length', 0) // (at(heads, layer) or 1)
        key, value, cells = arch('attention.key_length', width), arch('attention.value_length', width), context
        if window and isinstance(windowed, list) and at(windowed, layer, False):
            key, value = arch('attention.key_length_swa', key), arch('attention.value_length_swa', value)
            cells = min(context, window + 2048)
        n_kv = at(arch('attention.head_count_kv', heads), layer)
        total += cells * (n_kv * (key + value) + (index if n_kv else 0)) * KV_BYTES
    return int(total)


def plan(gpu_bytes: int, total_bytes: int, kv: dict) -> dict:
    """The longest context the G4 holds with these weights: {'fits', 'context', 'need_mib', 'why'}."""
    if total_bytes > MAX_FILES:
        return {'fits': False, 'context': 0, 'need_mib': 0, 'why': '文件太大，G4 的内存盘放不下'}
    trained = int(kv.get(f"{kv.get('general.architecture')}.context_length") or CONTEXTS[-1])
    need = 0
    for context in sorted({min(c, trained) for c in CONTEXTS}, reverse=True):
        need = (gpu_bytes + kv_cache_bytes(kv, context) + OVERHEAD) // (1024 * 1024) + 1
        if need <= GPU_MIB:
            return {'fits': True, 'context': context, 'need_mib': need, 'why': ''}
    return {'fits': False, 'context': 0, 'need_mib': need, 'why': '显存不够'}


def supported_architectures() -> set[str] | None:
    """The architectures llama.cpp CPP_TAG names; None when GitHub cannot be reached, which blocks nothing."""
    url = f'https://raw.githubusercontent.com/ggml-org/llama.cpp/{ck.CPP_TAG}/src/llama-arch.cpp'
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': AGENT}), timeout=15) as resp:
            names = re.findall(r'\{\s*LLM_ARCH_\w+,\s*"([^"]+)"', resp.read().decode('utf-8', 'replace'))
    except OSError:
        return None
    return set(names) or None


def check_model(kv: dict, template_end: int, known: set[str] | None) -> None:
    arch = str(kv.get('general.architecture') or '')
    if kv.get('general.type', 'model') != 'model' or f'{arch}.pooling_type' in kv or arch == 'clip':
        raise AddError('这不是对话模型（是向量、投影或附件类文件），这里跑不了。')
    if not arch or (known is not None and arch not in known):
        raise AddError(f'当前内核的 llama.cpp（{ck.CPP_TAG}）还不支持这种模型（{arch or "未知架构"}），要等内核升级。')
    if not isinstance(kv.get('tokenizer.chat_template'), str):
        raise AddError('这个文件没有聊天模板，多半是没做过对话训练的基础模型。换一个带 Instruct 或 it 的版本。')
    if template_end > ck.TEMPLATE_WITHIN:
        raise AddError('这个文件把聊天模板放得太靠后，启动脚本读不到。换一个制作者的 GGUF。')


def recommend(choices: list[dict]) -> dict | None:
    """The largest that fits at the longest context, 8-bit at most: above it only memory and time grow."""
    fitting = [c for c in choices if c['fits']]
    longest = max((c['context'] for c in fitting), default=0)
    fitting = [c for c in fitting if c['context'] == longest]
    return max([c for c in fitting if not re.search(r'(16|32)$', c['quant'])] or fitting,
               key=lambda c: c['size'], default=None)


def look(link: str) -> dict:
    """Everything `inspect` and `add` need to know about the repository behind a link."""
    repo, rev, path = parse_link(link)
    data = fetch_repo(repo, rev)
    sha = str(data.get('sha') or '')
    if not re.fullmatch(r'[0-9a-f]{40}', sha):
        raise AddError('Hugging Face 没有给出这个版本的编号，过一会儿再试。')
    choices, projectors = split_files(data.get('siblings') or [])
    if path:  # a folder or one file of the repository
        stem = re.sub(r'(-\d{5}-of-\d{5})?\.gguf$', '', path)
        choices = [c for c in choices if c['id'] == stem or c['id'].startswith(path.rstrip('/') + '/')] or choices
    if not choices:
        others = gguf_versions_of(repo)
        raise AddError('这个页面没有能用的 GGUF 文件，多半是原版权重。'
                       + ('选一个别人做好的 GGUF 版本：' if others else '找一个名字里带 GGUF 的版本再贴。'), suggestions=others)
    head = _header(repo, sha, choices[0]['files'][0])
    kv = head['kv']
    check_model(kv, head['template_end'], supported_architectures())
    projector = pick_projector(projectors)
    extra = projector['size'] if projector else 0

    # A per-layer embedding table stays in host memory. A split model has it in a later part, whose header is tiny.
    table = head['tensors'].get(gguf.PLE_TENSOR, 0)
    has_table = table or kv.get(f"{kv['general.architecture']}.embedding_length_per_layer_input")
    later = [(c['id'], f) for c in choices for f in c['files'][1:]] if has_table else []
    with ThreadPoolExecutor(8) as pool:
        sizes = pool.map(lambda x: _header(repo, sha, x[1], 64 * 1024)['tensors'].get(gguf.PLE_TENSOR, 0), later)
        in_ram = {}
        for (key, _), size in zip(later, sizes):
            in_ram[key] = in_ram.get(key, 0) + size
    for choice in choices:
        kept = in_ram.get(choice['id']) or choice['size'] * table // choices[0]['size']
        choice.update(plan(choice['size'] - kept + extra, choice['size'] + extra, kv), quant=quant_of(choice['id']))
    best = recommend(choices)
    return {'repo': repo, 'rev': sha, 'card': data.get('cardData') or {}, 'choices': choices, 'projector': projector,
            'recommended': best['id'] if best else ''}


# ─── The entry ───────────────────────────────────────────────────────────────

def template_family(template: str) -> str:
    """The family whose four thinking levels fit this template, found by applying the notebook's own patch."""
    nb = ck.build_notebook_dict(next(iter(ck.MODELS.values())), load_config(['--sanitized'])[0], with_switch=False)
    src = ''.join(next(c['source'] for c in nb['cells'] if c['metadata'].get('id') == 'persistent-setup'))
    chain = next(n for n in ast.parse(src).body if isinstance(n, ast.If) and ast.unparse(n.test) == "fam == 'qwen38_fn'")
    code = src[src.index('universal_effort_block = '):src.index('fam = SPEC')] + '\n' + ast.get_source_segment(src, chain)
    for family in FAMILIES:
        scope = {'SPEC': {'effort_prompts': EFFORTS, 'reasoning_effort_default': 'high'}, 'tmpl_str': template,
                 'fam': family, 'json': json}
        with contextlib.suppress(AssertionError):
            exec(code, scope)
            return family
    return 'generic'


def _number(value) -> str | None:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return None
    return ('%.3f' % value).rstrip('0').rstrip('.')


def _parents(card: dict) -> list[str]:
    """The repositories a model card says the model was made from."""
    named = card.get('base_model')
    named = named if isinstance(named, list) else [named]
    return list(dict.fromkeys(p for p in named if isinstance(p, str) and _REPO.fullmatch(p)))


def base_of(repo: str, card: dict, kv: dict, known=()) -> str | None:
    """The original model behind a repository: the end of the "made from" chain of the model cards. A merge of
    different originals is an original of its own. Where no card says, what the file says counts, then a `known`
    original whose name is in this one's; '' when nothing tells, None when the network failed before the end."""
    left, cut = 12, False  # requests

    def root(name: str, parents: list[str], seen: tuple) -> str:
        nonlocal left, cut
        ends = {}
        for parent in parents:
            if parent.lower() in seen:
                continue
            data = {}
            if left > 0 and not cut:
                left -= 1
                try:
                    data = _get_json(f'{HUB}/api/models/{parent}', 10)
                except urllib.error.HTTPError as err:
                    cut = err.code not in (401, 403, 404)  # deleted or private: the chain ends here for good
                except (OSError, ValueError):
                    cut = True
            data = data if isinstance(data, dict) else {}
            # A renamed repository answers under its new name.
            true = data['id'] if isinstance(data.get('id'), str) and _REPO.fullmatch(data['id']) else parent
            its = data.get('cardData')
            end = root(true, _parents(its if isinstance(its, dict) else {}), (*seen, parent.lower(), true.lower()))
            ends[end.lower()] = end
        return next(iter(ends.values())) if len(ends) == 1 else name

    def by_name() -> str:
        def words(text):  # whole ones: "M-35B" is not in "M-350B"
            return '-' + re.sub(r'[^a-z0-9.]+', '-', text.lower()).strip('-') + '-'
        hits = [b for b in known if words(b.split('/')[-1]) in words(repo.split('/')[-1])]
        return max(hits, key=len, default='')

    parents = _parents(card)
    if not parents:
        found = re.fullmatch(r'https://huggingface\.co/([^/?#]+/[^/?#]+)/?', str(kv.get('general.base_model.0.repo_url') or ''))
        parents = _parents({'base_model': found.group(1)}) if found else []
    if not parents:
        return by_name()
    end = root(repo, parents, (repo.lower(),))
    return (by_name() or None) if cut else end


def fill_bases(models: dict) -> dict:
    """The added models, those without a base (from an older version, or added while the network failed) with one."""
    out = {}
    for slug, spec in models.items():
        if spec.get('base') is None:
            repo = spec['files'][0]['repo']
            with contextlib.suppress(OSError, ValueError):
                spec = {**spec, 'base': base_of(repo, _get_json(f'{HUB}/api/models/{repo}', 10).get('cardData') or {}, {})}
        out[slug] = spec
    return out


def sampling(kv: dict, repo: str, rev: str, card: dict) -> dict:
    """temp, top_p, top_k and min_p: the file's own, else generation_config.json here or at the base model,
    else llama.cpp's defaults."""
    keys = {'temp': 'temperature', 'top_p': 'top_p', 'top_k': 'top_k', 'min_p': 'min_p'}
    out = {k: _number(kv.get('general.sampling.' + k)) for k in keys}
    if out['temp'] is None:
        base = card.get('base_model')
        base = base[0] if isinstance(base, list) and base else base
        places = [(repo, rev)] + ([(base, 'main')] if isinstance(base, str) and _REPO.fullmatch(base) else [])
        for where, version in places:
            try:
                config = _get_json(f'{HUB}/{where}/resolve/{version}/generation_config.json', 10)
            except (OSError, ValueError):
                continue
            if isinstance(config, dict) and _number(config.get('temperature')):
                out = {k: _number(config.get(name)) for k, name in keys.items()}
                break
    if out['temp'] is None:
        return {'temp': '0.8', 'top_p': '0.95', 'top_k': '40', 'min_p': '0.05'}
    return {'temp': out['temp'], 'top_p': out['top_p'] or '1', 'top_k': str(int(float(out['top_k'] or 0))),
            'min_p': out['min_p'] or '0'}


def _slug(alias: str, taken) -> str:
    base = re.sub(r'[^a-z0-9]+', '-', alias.lower())[:48].strip('-') or 'model'
    slug, n = base, 2
    while slug in taken:
        slug, n = f'{base}-{n}', n + 1
    return slug


def make_entry(found: dict, choice: dict) -> dict:
    """The registry entry of one choice, in the schema of colab_kernel.MODELS."""
    repo, rev = found['repo'], found['rev']
    with ThreadPoolExecutor(8) as pool:
        heads = list(pool.map(lambda f: _header(repo, rev, f), choice['files']))
    kv = heads[0]['kv']
    check_model(kv, heads[0]['template_end'], None)
    tensors = {name: (i, size) for i, head in enumerate(heads) for name, size in head['tensors'].items()}
    table, projector = tensors.get(gguf.PLE_TENSOR), found['projector']
    extra = projector['size'] if projector else 0
    fit = plan(choice['size'] - (table[1] if table else 0) + extra, choice['size'] + extra, kv)
    quant = quant_of(choice['id'])
    if not fit['fits']:
        raise AddError(f'{quant or "这个版本"}放不进 G4：{fit["why"]}。')

    alias = re.sub(r'[^\w.-]+', '-', choice['id'].rsplit('/', 1)[-1], flags=re.ASCII).strip('-.')[:96]
    listed = {**ck.MODELS, **ck.load_user_models()}
    for slug, spec in listed.items():
        first = spec['files'][0]
        if (first['repo'], first['rev'], first['path']) == (repo, rev, choice['files'][0]['path']):
            raise AddError(f'清单里已经有它了：{spec.get("display", {}).get("name") or spec["alias"]}。', slug=slug)
    name = alias[:-len(quant)].rstrip('-_.') if quant and alias.endswith(quant) else alias
    # llama-server is known by its alias alone, and many people name their files alike: a taken one gets the
    # uploader's name, another version of the same repository its revision too.
    taken, owner = {spec['alias'].lower() for spec in listed.values()}, repo.split('/')[0]
    marks = next(m for m in ((), (owner,), (owner, rev[:7]), (owner, rev)) if '-'.join((alias, *m)).lower() not in taken)
    alias = '-'.join((alias, *marks))
    name = ' · '.join((name or alias, *marks))
    slug = _slug(alias, {**ck.ALL_MODELS, **listed})
    shown = f'{name} ({quant})' if quant else name
    arch = kv['general.architecture']
    mtp = arch in MTP_ARCHS and bool(kv.get(arch + '.nextn_predict_layers')) and any('nextn' in t for t in tensors)
    size = re.search(r'(?<![A-Za-z0-9])\d+(?:\.\d+)?B(?:-A\d+(?:\.\d+)?B)?(?![A-Za-z0-9])', alias)
    label = ' '.join(x for x in (size.group(0) if size else '', 'MoE' if kv.get(arch + '.expert_count') else '') if x)
    context, family = fit['context'], template_family(kv['tokenizer.chat_template'])

    def entry(role, file, priority):
        folder = file['path'].rpartition('/')[0].replace('/', '-') if role != 'mmproj' else ''
        return {'role': role, 'repo': repo, 'rev': rev, 'path': file['path'], **({'local_subdir': folder} if folder else {}),
                'size': file['size'], 'sha256': file['sha256'], 'priority': priority}

    files = [entry('shard' if i else 'model', f, 1 if table and table[0] == i else 2) for i, f in enumerate(choice['files'])]
    if projector:
        files.append(entry('mmproj', projector, 2))
    key = 'user_' + slug.replace('-', '_') + '_drive_id'
    originals = dict.fromkeys(spec['base'] for spec in listed.values() if spec.get('base'))
    return {
        'slug': slug,
        'base': base_of(repo, found['card'], kv, originals),
        'display': {'name': shown, 'tags': [t for t in (label, quant, '视觉' if projector else '', '内置 MTP' if mtp else '') if t],
                    'note': '' if context >= CONTEXTS[0] else f'上下文 {context // 1024}K'},
        'notebook': f'{slug}-g4-colab.ipynb', 'drive_key': key, 'env_key': key.upper(), 'placeholder': f'<YOUR_{key.upper()}>',
        'alias': alias, 'title': f'{shown} · Colab G4', 'banner': f'⚡ {shown}',
        # Not /content/<slug>: the name is a stranger's, and loading another model deletes this folder.
        'root_dir': f'/content/added/{slug}', 'ts_hostname': f'{slug[:50].strip("-")}-colab',
        'min_vram_mib': fit['need_mib'], 'ram_reserve_gib': 45,
        'ple_shard_name': Path(choice['files'][table[0]]['path']).name if table else None,
        'template_family': family, 'context': context, **sampling(kv, repo, rev, found['card']),
        **({} if family == 'generic' else {'reasoning_effort_default': 'high'}), 'effort_prompts': dict(EFFORTS),
        **({'mtp_builtin': True, 'mtp_n_max': 2, 'mtp_p_min': '0.50'} if mtp else {}),
        'files': files,
    }


# ─── The registry ────────────────────────────────────────────────────────────

def save(path: Path, data: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    draft = path.with_suffix('.tmp')
    draft.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8', newline='\n')
    os.replace(draft, path)


def change(path: Path, data: dict | list, before: dict | list) -> None:
    """Store one of the two registry files and export the runners; when the export fails, neither has happened."""
    save(path, data)
    try:
        with contextlib.redirect_stdout(sys.stderr):
            if not ck.export_yoga_runners(load_config([])[0]):
                raise AddError('没能写出模型清单：.secrets.json 的必填四项没填全，或没找到 Colab-yoga 的数据目录。')
    except BaseException:
        save(path, before)
        raise


def tell_magpie(alias: str, spec: dict | None = None) -> str:
    """List the model (with its spec) on the Magpie provider the settings name, or take it off without one:
    'done', 'off' (no provider named, or no magpie) or 'failed'."""
    provider = (load_config([])[0].get('magpie_provider') or '').strip()
    launcher = ck._magpie_launcher() if provider else None
    if not launcher:
        return 'off'
    calls = [('provider', 'models', provider, ('+' if spec else '-') + alias)]
    context = (spec or {}).get('context') or ck.CONTEXT_TOKENS
    if not spec:
        calls.append(('model', 'spec', f'{provider}/{alias}', '--reset'))
    else:
        levels = () if spec.get('template_family') == 'generic' else ('--reasoning', 'low,medium,high,xhigh')
        vision = 'on' if any(f['role'] == 'mmproj' for f in spec['files']) else 'off'
        calls.append(('model', 'spec', f'{provider}/{alias}', '--context', str(context),
                      '--output', str(min(65_536, context // 2)), '--vision', vision, *levels))
    try:
        for call in calls:
            ck._run_magpie(launcher, *call, capture_output=True, check=True, timeout=45)
    except (OSError, subprocess.SubprocessError):
        return 'failed'
    return 'done'


# ─── Commands ────────────────────────────────────────────────────────────────

def cmd_inspect(link: str) -> dict:
    found = look(link)
    return {'repo': found['repo'], 'rev': found['rev'], 'vision': bool(found['projector']),
            'recommended': found['recommended'],
            'choices': [{'id': c['id'], 'quant': c['quant'] or c['id'].rsplit('/', 1)[-1],
                         'size_gb': round(c['size'] / 1e9, 1), 'fits': c['fits'], 'context': c['context'],
                         'need_gb': round(c['need_mib'] / 1024, 1), 'why': c['why']} for c in found['choices']]}


def cmd_add(link: str, choice_id: str = '') -> dict:
    found = look(link)
    choice = next((c for c in found['choices'] if c['id'] == (choice_id or found['recommended'])), None)
    if choice is None:
        raise AddError('这个仓库里没有这个版本了，重新检查一次。' if choice_id else '这个仓库里没有一个版本放得进 G4。')
    try:
        spec = make_entry(found, choice)
    except AddError as err:
        if err.extra.get('slug') in ck.load_removed_models():
            return cmd_restore(err.extra['slug'])
        raise
    before = ck.load_user_models()
    change(ck.USER_MODELS_FILE, {**fill_bases(before), spec['slug']: spec}, before)
    return {'slug': spec['slug'], 'name': spec['display']['name'], 'alias': spec['alias'], 'context': spec['context'],
            'thinking': spec['template_family'] != 'generic', 'magpie': tell_magpie(spec['alias'], spec)}


def cmd_remove(slug: str) -> dict:
    spec, added = ck.listed_models().get(slug), ck.load_user_models()
    if spec is None:
        raise AddError('清单里没有这个模型。')
    if slug in added:
        change(ck.USER_MODELS_FILE, {k: v for k, v in added.items() if k != slug}, added)
    else:
        removed = ck.load_removed_models()
        change(_removed_file(), [*removed, slug], removed)
    return {**_named(slug, spec), 'magpie': tell_magpie(spec['alias'])}


def cmd_restore(slug: str) -> dict:
    removed = ck.load_removed_models()
    if slug not in removed:
        raise AddError('已移除的模型里没有它。')
    change(_removed_file(), [s for s in removed if s != slug], removed)
    spec = ck.MODELS[slug]
    return {**_named(slug, spec), 'alias': spec['alias'], 'magpie': tell_magpie(spec['alias'], spec)}


def cmd_list() -> dict:
    return {'removed': [_named(slug, ck.MODELS[slug]) for slug in ck.load_removed_models()]}


def _removed_file() -> Path:
    return ck.USER_MODELS_FILE.with_name(ck.REMOVED_MODELS_NAME)


def _named(slug: str, spec: dict) -> dict:
    return {'slug': slug, 'name': spec.get('display', {}).get('name') or spec['alias']}


def main(argv: list[str] | None = None) -> int:
    force_utf8()
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = parser.add_subparsers(dest='cmd', required=True)
    sub.add_parser('inspect').add_argument('link')
    p_add = sub.add_parser('add')
    p_add.add_argument('link')
    p_add.add_argument('--choice', default='')
    sub.add_parser('remove').add_argument('slug')
    sub.add_parser('restore').add_argument('slug')
    sub.add_parser('list')
    args = parser.parse_args(argv)
    try:
        run = {'inspect': lambda: cmd_inspect(args.link), 'add': lambda: cmd_add(args.link, args.choice),
               'remove': lambda: cmd_remove(args.slug), 'restore': lambda: cmd_restore(args.slug), 'list': cmd_list}
        out = {'ok': True, **run[args.cmd]()}
    except AddError as err:
        out = {'ok': False, 'error': str(err), **err.extra}
    except SystemExit as err:  # .secrets.json or user_models.json that cannot be read
        out = {'ok': False, 'error': str(err)}
    print(json.dumps(out, ensure_ascii=False), flush=True)
    return 0 if out['ok'] else 1


if __name__ == '__main__':
    sys.exit(main())
