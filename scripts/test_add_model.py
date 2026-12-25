"""Offline tests of add_model.py: Hugging Face is a table of files here, each GGUF a header built below."""
import contextlib
import io
import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import add_model as am
import colab_kernel as ck
import gguf_remote as gguf

SHA = 'a' * 40
CFG = {'api_key': 'k-test', 'ts_client_id': 'id-test', 'ts_client_secret': 'secret-test', 'tailnet_fqdn': 'qwen.example.ts.net'}
CHATML = "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
LLAMA = {'general.architecture': 'llama', 'general.type': 'model', 'llama.block_count': 32, 'llama.context_length': 131072,
         'llama.embedding_length': 4096, 'llama.attention.head_count': 32, 'llama.attention.head_count_kv': 8,
         'tokenizer.ggml.tokens': ['a', 'b'], 'tokenizer.chat_template': CHATML}


def _text(s):
    raw = s.encode()
    return struct.pack('<Q', len(raw)) + raw


def _value(v):
    if isinstance(v, bool):
        return 7, struct.pack('<?', v)
    if isinstance(v, int):
        return 4, struct.pack('<I', v)
    if isinstance(v, float):
        return 6, struct.pack('<f', v)
    if isinstance(v, str):
        return 8, _text(v)
    kind = _value(v[0])[0]
    return 9, struct.pack('<IQ', kind, len(v)) + b''.join(_value(x)[1] for x in v)


def header(kv, tensors):
    """The start of a GGUF file; tensors maps a name to its bytes."""
    out, offset = b'GGUF' + struct.pack('<IQQ', 3, len(tensors), len(kv)), 0
    for key, value in kv.items():
        kind, raw = _value(value)
        out += _text(key) + struct.pack('<I', kind) + raw
    for name, size in tensors.items():
        out += _text(name) + struct.pack('<IQIQ', 1, 4, 0, offset)
        offset += size
    return out + b'\0' * (-len(out) % 32)


class Hub:
    """Hugging Face as one repository: path -> (GGUF header, size)."""

    def __init__(self, files, card=None, extra=()):
        self.files, self.card, self.extra = files, card or {}, extra
        self.json = {}

    def api(self, repo, rev):
        names = [{'rfilename': p, 'size': size, 'lfs': {'size': size, 'sha256': 'b' * 64}} for p, (_, size) in self.files.items()]
        return {'sha': SHA, 'siblings': names + [{'rfilename': n, 'size': 10} for n in self.extra], 'cardData': self.card}

    def fetcher(self, url, headers=None, timeout=30):
        raw = self.files[url.split(f'/resolve/{SHA}/', 1)[1]][0]
        return lambda start, end: raw[start:end]

    def get_json(self, url, timeout=20):
        for part, value in self.json.items():
            if part in url:
                return value
        raise urllib.error.URLError('offline')


def one_file(size, kv=LLAMA, **tensors):
    return header(kv, {'token_embd.weight': 64, **(tensors or {'blk.0.attn_q.weight': 64})}), size


class AddModelCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.registry = self.dir / 'user_models.json'
        self.runners = self.dir / 'yoga' / 'colab_kernel_runners.json'
        env = {**{k: v for k, v in os.environ.items() if k != 'HF_TOKEN'}, 'COLAB_YOGA_DIR': str(self.runners.parent)}
        for patch in (mock.patch.dict(os.environ, env, clear=True), mock.patch.object(ck, 'USER_MODELS_FILE', self.registry),
                      mock.patch.object(am, 'load_config', return_value=(dict(CFG), False, self.dir, {})),
                      mock.patch.object(am, 'supported_architectures', return_value={'llama', 'qwen4exp', 'gemma4', 'nomic-bert'}),
                      mock.patch.object(ck, '_magpie_launcher', return_value=None)):
            patch.start()
            self.addCleanup(patch.stop)

    def hub(self, files, **kw):
        hub = Hub(files, **kw)
        for name, fake in (('fetch_repo', hub.api), ('_get_json', hub.get_json)):
            patch = mock.patch.object(am, name, side_effect=fake)
            patch.start()
            self.addCleanup(patch.stop)
        patch = mock.patch.object(gguf, 'http_fetcher', side_effect=hub.fetcher)
        patch.start()
        self.addCleanup(patch.stop)
        return hub

    def run_cli(self, *argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            code = am.main(list(argv))
        lines = out.getvalue().strip().splitlines()
        self.assertEqual(len(lines), 1, 'stdout is the one JSON line')
        return code, json.loads(lines[0])


class LinkTests(unittest.TestCase):
    def test_what_people_paste(self):
        for link, want in {
            'https://huggingface.co/org/Some-GGUF': ('org/Some-GGUF', '', ''),
            ' huggingface.co/org/name/ ': ('org/name', '', ''),
            'org/name': ('org/name', '', ''),
            'https://hf.co/org/name/tree/v1.4/Q8_0?x=1#y': ('org/name', 'v1.4', 'Q8_0'),
            'https://huggingface.co/org/name/blob/main/a-Q4_K_M.gguf': ('org/name', 'main', 'a-Q4_K_M.gguf'),
            'https://huggingface.co/org/name/tree/refs/pr/3/x': ('org/name', 'refs/pr/3', 'x'),
        }.items():
            self.assertEqual(am.parse_link(link), want, link)

    def test_what_is_refused(self):
        for link in ('', 'name', 'https://example.com/org/name', 'https://huggingface.co.evil.com/org/name',
                     'https://huggingface.co/datasets/org/name', 'org/na me', 'org/../x',
                     'https://huggingface.co/org/name/tree/main/..%2F..', "org/name';import os"):
            with self.assertRaises(am.AddError, msg=link):
                am.parse_link(link)


class HeaderTests(unittest.TestCase):
    def test_reads_in_small_steps_and_sizes_the_tensors(self):
        raw, asked = header({**LLAMA, 'x.list': [1, 2, 3], 'x.temp': 0.5}, {'a': 96, 'b': 32}), []

        def fetch(start, end):
            asked.append((start, end))
            return raw[start:end]
        head = gguf.read_header(fetch, len(raw) + 200, first=64)
        self.assertEqual(head['tensors'], {'a': 96, 'b': 104})
        self.assertEqual(head['kv']['x.list'], [1, 2, 3])
        self.assertEqual(head['kv']['tokenizer.chat_template'], CHATML)
        self.assertIsNone(head['kv']['tokenizer.ggml.tokens'])
        self.assertGreater(len(asked), 1)
        self.assertEqual([s for s, _ in asked[1:]], [e for _, e in asked[:-1]], 'each byte is asked for once')

    def test_a_broken_or_hostile_file_is_an_error_not_a_crash(self):
        good = header(LLAMA, {'a': 32})
        huge = b'GGUF' + struct.pack('<IQQ', 3, 0, 1) + struct.pack('<Q', 2 ** 60)
        for raw in (b'', b'GGU', b'<html>' * 9, good[:80], huge, b'GGUF' + struct.pack('<IQQ', 3, 2 ** 40, 1)):
            with self.assertRaises(gguf.GGUFError):
                gguf.read_header(lambda s, e, raw=raw: raw[s:e], 1000)


class TokenTests(unittest.TestCase):
    def test_the_token_does_not_follow_a_redirect_to_another_host(self):
        import http.server
        import threading
        seen = {}

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                seen[self.server.name] = self.headers.get('Authorization'), self.headers.get('Range')
                if self.server.name == 'hub':
                    self.send_response(302)
                    self.send_header('Location', f'http://127.0.0.1:{cdn.server_port}/file')
                    self.end_headers()
                else:
                    self.send_response(206)
                    self.end_headers()
                    self.wfile.write(b'GGUF')

            def log_message(self, *args):
                pass

        servers = [http.server.HTTPServer(('127.0.0.1', 0), Handler) for _ in range(2)]
        hub, cdn = servers
        hub.name, cdn.name = 'hub', 'cdn'
        for server in servers:
            threading.Thread(target=server.serve_forever, daemon=True).start()
            self.addCleanup(server.server_close)
            self.addCleanup(server.shutdown)
        fetch = gguf.http_fetcher(f'http://127.0.0.1:{hub.server_port}/file', {'Authorization': 'Bearer t'})
        self.assertEqual(fetch(0, 4), b'GGUF')
        self.assertEqual(seen, {'hub': ('Bearer t', 'bytes=0-3'), 'cdn': (None, 'bytes=0-3')})


class ChoiceTests(unittest.TestCase):
    def test_shards_are_grouped_and_side_files_left_out(self):
        names = ['Q8_0/m-Q8_0-00002-of-00002.gguf', 'Q8_0/m-Q8_0-00001-of-00002.gguf', 'm-Q4_K_M.gguf', 'm-Q2_K-00001-of-00003.gguf',
                 'mmproj-F16.gguf', 'mmproj-BF16.gguf', 'MTP/mtp-m-Q8_0.gguf', 'm.imatrix.gguf', 'README.md', 'a/../m-Q6_K.gguf']
        choices, projectors = am.split_files([{'rfilename': n, 'size': 10} for n in names])
        self.assertEqual({c['id']: [f['path'][-9:] for f in c['files']] for c in choices},
                         {'m-Q4_K_M': ['4_K_M.gguf'[-9:]], 'Q8_0/m-Q8_0': ['0002.gguf'[-9:]] * 2})
        self.assertIn('00001-of', choices[-1]['files'][0]['path'])
        self.assertEqual(am.pick_projector(projectors)['path'], 'mmproj-BF16.gguf')

    def test_quant_names(self):
        for name, quant in {'x/M-UD-Q8_K_XL': 'UD-Q8_K_XL', 'M.i1-IQ4_XS': 'i1-IQ4_XS', 'M-BF16': 'BF16', 'M-Q4_K_M-Paired': 'Q4_K_M-Paired',
                            'Qwen4-35B': ''}.items():
            self.assertEqual(am.quant_of(name), quant)

    def test_the_estimate_covers_what_a_real_g4_used(self):
        # Qwen4-35B-A3B Unbound Q8_0 at 256K: 45.6 GiB in use on a G4 (2026-12-21). Nothing is measured at 500K yet.
        kv = {'general.architecture': 'qwen4exp', 'qwen4exp.block_count': 41, 'qwen4exp.context_length': 1048576,
              'qwen4exp.attention.head_count': 16, 'qwen4exp.attention.head_count_kv': 2, 'qwen4exp.attention.key_length': 256,
              'qwen4exp.attention.value_length': 256, 'qwen4exp.attention.indexer.head_count': 4,
              'qwen4exp.attention.indexer.key_length': 128, 'qwen4exp.attention.recurrent_layers': [i % 4 != 3 for i in range(41)]}
        weights = 38_232_743_872 + 902_822_592, 60_896_054_080
        fit = am.plan(*weights, {**kv, 'qwen4exp.context_length': 262_144})
        self.assertEqual((fit['fits'], fit['context']), (True, 262_144))
        self.assertTrue(45.6 <= fit['need_mib'] / 1024 <= 49, fit)
        fit = am.plan(*weights, kv)
        self.assertEqual((fit['fits'], fit['context']), (True, 500_000))

    def test_the_context_shrinks_before_the_model_is_refused(self):
        dense = {**LLAMA, 'llama.context_length': 262_144, 'llama.block_count': 80, 'llama.embedding_length': 8192, 'llama.attention.head_count': 64}
        self.assertEqual(am.plan(40 * am.GIB, 40 * am.GIB, dense)['context'], 262_144)
        self.assertEqual(am.plan(70 * am.GIB, 70 * am.GIB, dense)['context'], 65_536)
        self.assertFalse(am.plan(90 * am.GIB, 90 * am.GIB, dense)['fits'])
        self.assertFalse(am.plan(10 * am.GIB, 160 * am.GIB, dense)['fits'])
        self.assertEqual(am.plan(am.GIB, am.GIB, {**LLAMA, 'llama.context_length': 8192})['context'], 8192)

    def test_recommends_eight_bit_over_sixteen_and_the_longest_context(self):
        def choice(quant, size, context):
            return {'id': quant, 'quant': quant, 'size': size, 'fits': context > 0, 'context': context}
        q4, q8, bf16, big = choice('Q4_K_M', 4, 100), choice('Q8_0', 8, 100), choice('BF16', 16, 100), choice('Q8_K', 30, 50)
        self.assertIs(am.recommend([q4, q8, bf16, big]), q8)
        self.assertIs(am.recommend([bf16]), bf16)
        self.assertIsNone(am.recommend([choice('Q8_0', 8, 0)]))


class AddTests(AddModelCase):
    FILES = {'M-8B-Instruct-Q4_K_M.gguf': one_file(5 * 10 ** 9), 'M-8B-Instruct-Q8_0.gguf': one_file(9 * 10 ** 9),
             'mmproj-F16.gguf': one_file(10 ** 9)}

    def test_inspect_says_what_fits(self):
        self.hub(self.FILES)
        code, out = self.run_cli('inspect', 'org/M-GGUF')
        self.assertEqual((code, out['ok'], out['repo'], out['rev'], out['vision']), (0, True, 'org/M-GGUF', SHA, True))
        self.assertEqual(out['recommended'], 'M-8B-Instruct-Q8_0')
        self.assertEqual([(c['quant'], c['size_gb'], c['fits'], c['context']) for c in out['choices']],
                         [('Q4_K_M', 5.0, True, 131072), ('Q8_0', 9.0, True, 131072)])
        self.assertFalse(self.registry.exists(), 'looking changes nothing')

    def test_add_lists_it_for_colab_yoga_and_remove_takes_it_out(self):
        self.hub(self.FILES)
        code, out = self.run_cli('add', 'org/M-GGUF')
        self.assertEqual((code, out['slug'], out['name'], out['magpie']), (0, 'm-8b-instruct-q8-0', 'M-8B-Instruct (Q8_0)', 'off'))
        runners = json.loads(self.runners.read_text(encoding='utf-8'))
        self.assertEqual(list(runners), [*ck.MODELS, out['slug']])
        mine = runners[out['slug']]
        self.assertTrue(mine['added'])
        self.assertFalse(any(r.get('added') for s, r in runners.items() if s != out['slug']))
        self.assertEqual(mine['tags'], ['8B', 'Q8_0', '视觉'])
        self.assertEqual([(f['role'], f['size']) for f in mine['files']], [('model', 9 * 10 ** 9), ('mmproj', 10 ** 9)])
        compile(mine['code'], 'cell', 'exec')
        self.assertNotIn('secret-test', self.registry.read_text(encoding='utf-8'))

        self.assertIn('已经有它了', self.run_cli('add', 'org/M-GGUF')[1]['error'])
        self.assertTrue(self.run_cli('add', 'org/M-GGUF', '--choice', 'M-8B-Instruct-Q4_K_M')[1]['ok'])
        self.assertEqual(self.run_cli('remove', out['slug'])[1]['name'], 'M-8B-Instruct (Q8_0)')
        self.assertEqual(list(json.loads(self.runners.read_text(encoding='utf-8'))), [*ck.MODELS, 'm-8b-instruct-q4-k-m'])

    def test_one_of_the_projects_own_is_removed_and_put_back(self):
        slug, spec = next(iter(ck.MODELS.items()))
        self.assertEqual(self.run_cli('list')[1], {'ok': True, 'removed': []})
        self.assertEqual(self.run_cli('remove', slug)[1]['name'], spec['display']['name'])
        self.assertEqual(list(json.loads(self.runners.read_text(encoding='utf-8'))), [s for s in ck.MODELS if s != slug])
        self.assertEqual(self.run_cli('list')[1]['removed'], [{'slug': slug, 'name': spec['display']['name']}])
        self.assertFalse(self.run_cli('remove', slug)[1]['ok'], 'it is gone already')
        self.assertIn(slug, ck.ALL_MODELS, 'it still starts by slug')
        self.assertEqual(self.run_cli('restore', slug)[1]['alias'], spec['alias'])
        self.assertEqual(list(json.loads(self.runners.read_text(encoding='utf-8'))), list(ck.MODELS), 'in its old place')
        self.assertFalse(self.run_cli('restore', slug)[1]['ok'])

    def test_a_link_to_a_removed_one_puts_it_back(self):
        self.hub(self.FILES)
        file = {'role': 'model', 'repo': 'org/M-GGUF', 'rev': SHA, 'path': 'M-8B-Instruct-Q8_0.gguf', 'size': 9 * 10 ** 9}
        with mock.patch.dict(ck.MODELS, {'own': {**next(iter(ck.MODELS.values())), 'slug': 'own', 'files': [file]}}):
            self.assertIn('已经有它了', self.run_cli('add', 'org/M-GGUF')[1]['error'])
            self.assertTrue(self.run_cli('remove', 'own')[1]['ok'])
            self.assertEqual(self.run_cli('add', 'org/M-GGUF')[1]['slug'], 'own')
            self.assertEqual((ck.load_removed_models(), ck.load_user_models()), ([], {}))

    def test_a_removal_that_cannot_be_exported_has_not_happened(self):
        with mock.patch.object(ck, 'export_yoga_runners', return_value=False):
            self.assertFalse(self.run_cli('remove', next(iter(ck.MODELS)))[1]['ok'])
        self.assertEqual(ck.load_removed_models(), [])

    def test_the_original_model_is_found_and_exported(self):
        hub = self.hub(self.FILES, card={'base_model': 'org/M-8B-Uncensored'})
        hub.json = {'/api/models/org/M-8B-Uncensored': {'id': 'org/M-8B-Uncensored', 'cardData': {'base_model': ['lab/M-8B-it']}},
                    '/api/models/lab/M-8B-it': {'id': 'Lab/M-8B-it', 'cardData': {'base_model': ['Lab/M-8B']}},
                    '/api/models/Lab/M-8B': {'id': 'Lab/M-8B', 'cardData': None}}
        slug = self.run_cli('add', 'org/M-GGUF')[1]['slug']
        runners = json.loads(self.runners.read_text(encoding='utf-8'))
        self.assertEqual(runners[slug]['base'], 'Lab/M-8B')
        self.assertTrue(all(runners[s]['base'] == ck.MODELS[s]['base'] for s in ck.MODELS))
        self.assertNotIn('Lab/M-8B', runners[slug]['code'])

    def test_the_original_where_the_cards_do_not_settle_it(self):
        known, cards = ['Lab/M-8B', 'Lab/M-8B-Pro'], {}

        def get(url, timeout=20):
            repo = url.split('/api/models/')[1]
            if repo not in cards:
                raise urllib.error.URLError('offline')
            return {'id': repo, 'cardData': {'base_model': cards[repo]}}
        with mock.patch.object(am, '_get_json', side_effect=get):
            cards.update({'a/x': 'c/z', 'b/y': 'c/z', 'c/z': None, 'd/w': None, 'l/1': 'l/2', 'l/2': 'l/1'})
            self.assertEqual(am.base_of('o/merge', {'base_model': ['a/x', 'b/y']}, {}), 'c/z')
            self.assertEqual(am.base_of('o/merge', {'base_model': ['a/x', 'd/w']}, {}), 'o/merge', 'two originals')
            self.assertIn(am.base_of('o/loop', {'base_model': 'l/1'}, {}), ('l/1', 'l/2'))
            self.assertEqual(am.base_of('o/q', {}, {'general.base_model.0.repo_url': 'https://huggingface.co/a/x'}), 'c/z')
            self.assertEqual(am.base_of('o/M-8B-Pro-Heretic-GGUF', {}, {}, known), 'Lab/M-8B-Pro', 'the longest name')
            self.assertEqual(am.base_of('o/M-8Bx-GGUF', {'base_model': '../../x'}, {}, known), '')
            self.assertEqual(am.base_of('o/M-8B-it-GGUF', {'base_model': 'gone/M-8B-it'}, {}, known), 'Lab/M-8B', 'cut off')
            self.assertIsNone(am.base_of('o/N-GGUF', {'base_model': 'gone/N'}, {}, known), 'to be asked again')
        with mock.patch.object(am, '_get_json', side_effect=urllib.error.HTTPError('u', 404, 'gone', None, None)):
            self.assertEqual(am.base_of('o/N-GGUF', {'base_model': 'gone/N'}, {}, known), 'gone/N', 'deleted: as far as it goes')

    def test_a_missing_original_is_filled_in_with_the_next_model(self):
        hub = self.hub(self.FILES)
        slug = self.run_cli('add', 'org/M-GGUF')[1]['slug']
        old = ck.load_user_models()
        del old[slug]['base']  # as an older version wrote it
        am.save(ck.USER_MODELS_FILE, old)
        hub.json = {'/api/models/org/M-GGUF': {'cardData': {'base_model': 'Lab/M-8B'}}, '/api/models/Lab/M-8B': {'id': 'Lab/M-8B'}}
        self.assertTrue(self.run_cli('add', 'org/M-GGUF', '--choice', 'M-8B-Instruct-Q4_K_M')[1]['ok'])
        self.assertEqual(ck.load_user_models()[slug]['base'], 'Lab/M-8B')

    def test_remove_cleans_magpie_only_when_present_and_restore_waits_for_load(self):
        ran = []

        def fake_run(launcher, *a, **kw):
            ran.append(a)
            if a[:2] == ('provider', 'colab'):
                return subprocess.CompletedProcess(a, 0, stdout='')
            if a[:2] == ('model', 'specs'):
                return subprocess.CompletedProcess(a, 0, stdout='')
            return subprocess.CompletedProcess(a, 0, stdout='')

        with mock.patch.object(am, 'load_config', return_value=({**CFG, 'magpie_provider': 'colab'}, False, self.dir, {})), \
                mock.patch.object(ck, '_magpie_launcher', return_value=('magpie',)), \
                mock.patch.object(ck, 'export_yoga_runners', return_value=True), \
                mock.patch.object(ck, '_run_magpie', side_effect=fake_run):
            for slug in ck.MODELS:
                self.assertEqual(self.run_cli('remove', slug)[1]['magpie'], 'off')
                self.assertEqual(self.run_cli('restore', slug)[1]['magpie'], 'off')
        self.assertFalse(any(c[:2] == ('provider', 'models') for c in ran))
        self.assertFalse(any(c[:2] == ('model', 'spec') for c in ran))

    def test_the_same_file_name_from_someone_else_is_another_model(self):
        self.hub(self.FILES)
        first = self.run_cli('add', 'alice/M-GGUF')[1]
        second = self.run_cli('add', 'bob/M-GGUF')[1]
        self.assertEqual((second['ok'], second['alias'], second['name']), (True, 'M-8B-Instruct-Q8_0-bob', 'M-8B-Instruct · bob (Q8_0)'))
        self.assertNotEqual(first['slug'], second['slug'])
        self.assertIn('已经有它了', self.run_cli('add', 'bob/M-GGUF')[1]['error'])

    def test_a_name_that_means_something_to_the_notebook_stays_a_name(self):
        self.hub({'spell-sha256-Q8_0.gguf': one_file(10 ** 9), 'drive.gguf': one_file(2 * 10 ** 9)})
        for choice in ('spell-sha256-Q8_0', 'drive'):
            out = self.run_cli('add', 'org/M', '--choice', choice)[1]
            self.assertTrue(out['ok'], out)
            spec = ck.load_user_models()[out['slug']]
            self.assertEqual(spec['root_dir'], '/content/added/' + out['slug'])
            ck.build_notebook_dict(spec, CFG)  # refuses a boot script that asks for what production must not

    def test_a_template_of_no_known_family_is_left_as_it_is(self):
        self.hub(self.FILES)
        spec = am.make_entry(found := am.look('org/M-GGUF'), found['choices'][0])
        self.assertEqual((spec['template_family'], spec['context']), ('generic', 131072))
        self.assertNotIn('reasoning_effort_default', spec)
        nb = ck.build_notebook_dict(spec, CFG)
        src = ''.join(next(c['source'] for c in nb['cells'] if c['metadata'].get('id') == 'persistent-setup'))
        ck._assert_prod_startup(src)
        self.assertIn("elif fam == 'generic':", src)
        self.assertIn("SPEC.get('context') or 500000", src)

    def test_a_qwen4_template_gets_the_four_levels(self):
        from test_colab_kernel import QWEN4_HEADER
        self.assertEqual(am.template_family(QWEN4_HEADER), 'qwen4')

    def test_the_table_that_stays_in_memory_and_the_built_in_draft_head(self):
        kv = {**{k.replace('llama.', 'qwen4exp.'): v for k, v in LLAMA.items()}, 'general.architecture': 'qwen4exp',
              'qwen4exp.embedding_length_per_layer_input': 128, 'qwen4exp.nextn_predict_layers': 1}
        part = header({'split.no': 1}, {gguf.PLE_TENSOR: 20 * 10 ** 9})
        self.hub({'Q8_0/N-35B-A3B-Q8_0-00001-of-00002.gguf': one_file(38 * 10 ** 9, kv, **{'blk.32.nextn.eh_proj.weight': 64}),
                  'Q8_0/N-35B-A3B-Q8_0-00002-of-00002.gguf': (part, len(part) + 20 * 10 ** 9)})
        found = am.look('org/N')
        spec = am.make_entry(found, found['choices'][0])
        self.assertEqual(spec['ple_shard_name'], 'N-35B-A3B-Q8_0-00002-of-00002.gguf')
        self.assertEqual([(f['role'], f['priority'], f['local_subdir']) for f in spec['files']], [('model', 2, 'Q8_0'), ('shard', 1, 'Q8_0')])
        self.assertTrue(spec['mtp_builtin'])
        self.assertLess(spec['min_vram_mib'], (38 + 20) * 10 ** 9 / 2 ** 20, 'the table does not count as video memory')
        self.assertEqual(spec['display']['tags'], ['35B-A3B', 'Q8_0', '内置 MTP'])

    def test_sampling_follows_the_file_then_the_base_model(self):
        hub = self.hub(self.FILES)
        kv = {'general.sampling.temp': 0.6000000238418579, 'general.sampling.top_k': 20}
        self.assertEqual(am.sampling(kv, 'o/m', SHA, {}), {'temp': '0.6', 'top_p': '1', 'top_k': '20', 'min_p': '0'})
        self.assertEqual(am.sampling({}, 'o/m', SHA, {})['temp'], '0.8')
        hub.json['base/m/resolve/main/generation_config.json'] = {'temperature': 0.7, 'top_p': 0.8}
        self.assertEqual(am.sampling({}, 'o/m', SHA, {'base_model': ['base/m']}), {'temp': '0.7', 'top_p': '0.8', 'top_k': '0', 'min_p': '0'})

    def test_what_cannot_run_is_said_before_anything_is_written(self):
        no_template = {k: v for k, v in LLAMA.items() if k != 'tokenizer.chat_template'}
        cases = {'聊天模板': no_template, '不是对话模型': {**LLAMA, 'llama.pooling_type': 1},
                 '还不支持': {**{k.replace('llama.', 'newarch.'): v for k, v in LLAMA.items()}, 'general.architecture': 'newarch'}}
        for said, kv in cases.items():
            self.hub({'M-Q8_0.gguf': one_file(10 ** 9, kv)})
            code, out = self.run_cli('add', 'org/M')
            self.assertEqual((code, out['ok']), (1, False))
            self.assertIn(said, out['error'])
        self.hub({'M-Q8_0.gguf': one_file(120 * 10 ** 9)})
        self.assertIn('没有一个版本放得进', self.run_cli('add', 'org/M')[1]['error'])
        self.assertFalse(self.registry.exists() or self.runners.exists())

    def test_a_link_to_the_original_weights_offers_its_gguf_versions(self):
        hub = self.hub({}, extra=['model.safetensors'])
        hub.json['quantized%3Aorg%2FM'] = [{'id': 'x/M-GGUF', 'tags': ['gguf'], 'downloads': 9}, {'id': 'x/M-mlx', 'tags': []}]
        out = self.run_cli('inspect', 'org/M')[1]
        self.assertEqual((out['ok'], out['suggestions']), (False, [{'repo': 'x/M-GGUF', 'downloads': 9}]))

    def test_a_failed_export_leaves_no_half_added_model(self):
        self.hub(self.FILES)
        with mock.patch.object(ck, 'export_yoga_runners', return_value=False):
            self.assertFalse(self.run_cli('add', 'org/M-GGUF')[1]['ok'])
        self.assertEqual(ck.load_user_models(), {})

    def test_magpie_only_removes_a_model_when_already_exposed_or_specced(self):
        self.hub(self.FILES)
        alias = 'M-8B-Instruct-Q8_0'
        ran = []

        def fake_run(launcher, *a, **kw):
            ran.append(a)
            if a == ('provider', 'colab'):
                return subprocess.CompletedProcess(a, 0, stdout=f'  colab/{alias}\n')
            if a == ('model', 'specs'):
                return subprocess.CompletedProcess(a, 0, stdout=f'  colab/{alias}  context 262144\n')
            return subprocess.CompletedProcess(a, 0, stdout='')

        with mock.patch.object(am, 'load_config', return_value=({**CFG, 'magpie_provider': 'colab'}, False, self.dir, {})), \
                mock.patch.object(ck, '_magpie_launcher', return_value=('magpie',)), \
                mock.patch.object(ck, '_run_magpie', side_effect=fake_run):
            added = self.run_cli('add', 'org/M-GGUF')[1]
            self.assertEqual(added['magpie'], 'off')
            self.assertEqual(ran, [], 'adding an unloaded model must not touch Magpie')
            self.assertEqual(self.run_cli('remove', added['slug'])[1]['magpie'], 'done')
        self.assertIn(('provider', 'models', 'colab', '-' + alias), ran)
        self.assertIn(('model', 'spec', f'colab/{alias}', '--reset'), ran)

    def test_a_registry_that_cannot_be_read_is_named(self):
        self.registry.write_text('{', encoding='utf-8')
        self.assertIn('user_models.json', self.run_cli('remove', 'x')[1]['error'])


if __name__ == '__main__':
    unittest.main()
