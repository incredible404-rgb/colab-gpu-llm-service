"""Generation tests for the Colab G4 kernel (no network, no Drive writes)."""
import ast
import contextlib
import io
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import colab_kernel as ck

CFG = {
    'tailnet_fqdn': 'qwen.example.ts.net',
    'api_key': 'test-key',
    'ts_client_id': 'id',
    'ts_client_secret': 'secret',
    'local_tailscale_ip': '192.0.2.1',
}

ACTIVE_SLUGS = [
    'qwen38-huihui-v2-q5-strata', 'qwen38-heretic2-q8-strata', 'qwen38-huihui-v2-q5',
    'qwen38-huihui-v2-strata', 'qwen38-huihui-v2',
    'gemma4-31b', 'qwen38-27b-rvn', 'glm53-flash', 'qwen4-35b-a3b', 'qwen4-35b-unbound',
]

# Exact header from unsloth/Qwen4-35B-A3B-GGUF at the pinned revision.
QWEN4_HEADER = r"""{%- set enable_thinking = enable_thinking | default(none) -%}
{%- if enable_thinking is not none and enable_thinking is not boolean -%}
    {{- raise_exception('Unexpected enable_thinking ' ~ enable_thinking ~ '. Expected true, false or none.') -}}
{%- endif -%}
{%- set reasoning_effort = reasoning_effort | default(none) -%}
{%- if reasoning_effort is not none and reasoning_effort not in ('xhigh', 'high', 'low', 'off') -%}
    {{- raise_exception('Unexpected reasoning effort ' ~ reasoning_effort ~ '. Supported efforts are xhigh, high, low and off.') -}}
{%- endif -%}
{%- if enable_thinking is none -%}
    {%- set effort = reasoning_effort if reasoning_effort is not none else 'high' -%}
{%- elif enable_thinking -%}
    {%- if reasoning_effort == 'off' -%}
        {{- raise_exception('Conflicting thinking settings: enable_thinking=true with reasoning_effort=off.') -}}
    {%- endif -%}
    {%- set effort = reasoning_effort if reasoning_effort is not none else 'high' -%}
{%- else -%}
    {%- if reasoning_effort is not none and reasoning_effort != 'off' -%}
        {{- raise_exception('Conflicting thinking settings: enable_thinking=false with reasoning_effort=' ~ reasoning_effort ~ '.') -}}
    {%- endif -%}
    {%- set effort = 'off' -%}
{%- endif -%}
{%- set preserve_thinking = preserve_thinking | default(true) -%}
{%- if preserve_thinking is not none and preserve_thinking is not boolean -%}
    {{- raise_exception('Unexpected preserve_thinking ' ~ preserve_thinking ~ '. Expected true, false or none.') -}}
{%- endif -%}
{%- set preserve_thinking = true if preserve_thinking is none else preserve_thinking -%}
{{- '<|im_start|>system\n' + 'Reasoning effort is set to ' + effort + '.' -}}"""


def _cell(nb, cell_id):
    return ''.join(next(c['source'] for c in nb['cells'] if c['metadata'].get('id') == cell_id))


def _runtime_spec(src):
    line = next(l for l in src.splitlines() if l.startswith('SPEC = json.loads('))
    return json.loads(ast.literal_eval(line[len('SPEC = json.loads('):-1]))


class RegistryTests(unittest.TestCase):
    def test_active_models_in_order(self):
        self.assertEqual(list(ck.MODELS), ACTIVE_SLUGS)

    def test_ple_shard_registered_and_first_to_tmpfs(self):
        for spec in ck.ALL_MODELS.values():
            if spec['ple_shard_name']:
                ple = [f for f in spec['files'] if f['path'].endswith(spec['ple_shard_name'])]
                self.assertEqual(len(ple), 1)
                self.assertEqual(ple[0]['priority'], 1)
            self.assertEqual(spec['files'][0]['role'], 'model')
            self.assertTrue(all(len(f['sha256']) == 64 and f['size'] > 0 for f in spec['files']))

    def test_effort_prompts_pairwise_distinct(self):
        for spec in ck.ALL_MODELS.values():
            texts = list(spec['effort_prompts'].values())
            self.assertEqual(set(spec['effort_prompts']), {'low', 'medium', 'high', 'xhigh'})
            self.assertEqual(len(set(texts)), 4)

    def test_archived_models_build_cleanly_on_latest_kernel(self):
        for slug, spec in ck.ARCHIVED_MODELS.items():
            nb = ck.build_notebook_dict(spec, CFG, with_switch=False)
            for c in nb['cells']:
                if c['cell_type'] == 'code':
                    ast.parse(''.join(c['source']))
            ck._assert_prod_startup(_cell(nb, 'persistent-setup'))


class NotebookTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with ck._build_cache_scope():
            cls._shared_nbs = {slug: ck.build_notebook_dict(spec, CFG) for slug, spec in ck.MODELS.items()}

    def setUp(self):
        self.nbs = self._shared_nbs

    def test_cells_parse_and_prod_path_clean(self):
        for nb in self.nbs.values():
            for c in nb['cells']:
                if c['cell_type'] == 'code':
                    ast.parse(''.join(c['source']))
            ck._assert_prod_startup(_cell(nb, 'persistent-setup'))
            ck._selftest_boot_fp(_cell(nb, 'persistent-setup'))

    def test_runtime_spec_has_no_generator_only_keys(self):
        for slug, nb in self.nbs.items():
            spec = _runtime_spec(_cell(nb, 'persistent-setup'))
            self.assertEqual(spec['slug'], slug)
            self.assertFalse(set(ck._GEN_ONLY_KEYS) & set(spec))
            self.assertTrue(all('sha256' not in f for f in spec['files']))

    def test_shard_dir_follows_local_subdir(self):
        src = _cell(self.nbs['qwen38-huihui-v2'], 'persistent-setup')
        self.assertNotIn("ROOT / 'IQ4_XS'", src)
        self.assertIn('st_blocks * 512 >= size', src)

    def test_hot_switch_lists_active_models(self):
        for nb in self.nbs.values():
            sw = _cell(nb, 'hot-switch')
            options = json.loads(sw.split('# @param ', 1)[1].split('\n', 1)[0])
            self.assertEqual(sorted(options), sorted(ACTIVE_SLUGS))

    def _server_args(self, nb):
        src = _cell(nb, 'persistent-setup')
        args_code = src[src.index('load_flags = '):src.index('expected_fp = ')]
        spec = _runtime_spec(src)
        paths = {f['role']: f['path'] for f in spec['files']}
        local_ip = next(line for line in src.splitlines() if line.startswith('LOCAL_MCP_IP = '))
        ns = {
            'SPEC': spec, 'MODEL': paths['model'], 'MMPROJ': paths.get('mmproj'),
            'DRAFT': paths.get('draft'), 'LORA': paths.get('lora'),
            'ple_in_tmpfs': True, 'SLOT_SAVE_DIR': '/test/slots', 'PROMPT_CACHE_MIB': 16384,
            'TOTAL_CONTEXT_TOKENS': 500000, 'PARALLEL_SLOTS': 1, 'PORT': 8081,
            'MODEL_ALIAS': spec['alias'], 'CHAT_TMPL': 'template.jinja', 'UI_CFG': 'ui.json',
            'UBATCH_SIZE': 512, 'MAX_OUTPUT_TOKENS': 65536, 'SERVICE_FQDN': 'qwen.example.ts.net',
        }
        exec(local_ip + '\n' + args_code, ns)
        return ns['server_args']

    def test_builtin_and_external_mtp_args(self):
        args = self._server_args(self.nbs['qwen4-35b-a3b'])
        spec_arg = args.index('--spec-type')
        self.assertEqual(args[spec_arg:spec_arg + 6],
                         ['--spec-type', 'draft-mtp', '--spec-draft-n-max', '2', '--spec-draft-p-min', '0.50'])
        self.assertNotIn('--model-draft', args)

        args = self._server_args(self.nbs['qwen38-huihui-v2'])
        huihui = ck.MODELS['qwen38-huihui-v2']
        draft_path = next(f['path'] for f in huihui['files'] if f['role'] == 'draft')
        draft_arg = args.index('--model-draft')
        self.assertEqual(args[draft_arg:draft_arg + 8],
                         ['--model-draft', draft_path, '--spec-type', 'draft-mtp',
                          '--spec-draft-n-max', str(huihui['mtp_n_max']),
                          '--spec-draft-p-min', str(huihui['mtp_p_min'])])

    def test_the_service_address_may_reach_the_server(self):
        # With --ui-mcp-proxy llama-server answers only localhost unless told otherwise (403 for the whole tailnet);
        # Strata requires trusted_origins so WebUI /settings and MCP tools work behind the Tailscale service.
        for slug, nb in self.nbs.items():
            with self.subTest(slug=slug):
                if ck.MODELS[slug].get('engine') == 'strata':
                    src = _cell(nb, 'persistent-setup')
                    self.assertIn("'trusted_origins': [f'http://{SERVICE_FQDN}:443', f'https://{SERVICE_FQDN}', f'http://{SERVICE_FQDN}']", src)
                    self.assertIn("'effort_position': 'start'", src)
                    self.assertIn("'--compat-bf16'", src)
                    self.assertIn('LLM_PGID_FILE', src)
                    self.assertNotIn('LOCAL_MCP_TOKEN_VALUE', src)
                else:
                    args = self._server_args(nb)
                    self.assertEqual(args.count('--cors-origins'), 1)
                    origins = args[args.index('--cors-origins') + 1].split(',')
                    self.assertEqual(origins, ['http://qwen.example.ts.net:443', 'https://qwen.example.ts.net'])

    def test_strata_specs_and_q5_llamacpp_moe_cache_fit(self):
        q5_llama = self._server_args(self.nbs['qwen38-huihui-v2-q5'])
        self.assertIn('--moe-cache-fit', q5_llama)

        for slug in ('qwen38-huihui-v2-q5-strata', 'qwen38-heretic2-q8-strata', 'qwen38-huihui-v2-strata'):
            spec = ck.MODELS[slug]
            self.assertEqual(spec.get('engine'), 'strata')
            self.assertEqual(spec.get('strata_drafter'), 'dflash2')
            src = _cell(self.nbs[slug], 'persistent-setup')
            self.assertIn('prepare_strata', src)
            self.assertIn("body.get('loaded') is False", src)
            self.assertIn('STRATA_DFLASH2_URL', src)
            self.assertIn("if _strata_effort == 'xhigh':", src)
            self.assertIn("'draft_model'", src)
            self.assertIn("'allowed_hosts': [SERVICE_FQDN]", src)
            self.assertIn("'--vision', '--vram-reserve-mib', '700'", src)
        self.assertIn('--resident-budget-gib', ck.MODELS['qwen38-heretic2-q8-strata']['strata_args'])
        self.assertEqual(ck.MODELS['qwen38-huihui-v2-q5-strata']['strata_env'].get('STRATA_MMQ_KQ'), '1')

    def test_prepare_strata_requires_binaries_and_matching_tag(self):
        src = _cell(self.nbs['qwen38-huihui-v2-q5-strata'], 'persistent-setup')
        tree = ast.parse(src)
        names = ('_unescape_mountinfo', '_has_colab_cgroup_escape', '_strata_paths',
                 '_driver_ge', '_strata_cgroup_patch_source', '_ensure_strata_cgroup_patch', 'prepare_strata')
        funcs = {node.name: ast.get_source_segment(src, node) for node in tree.body
                 if isinstance(node, ast.FunctionDef) and node.name in names}
        consts = '\n'.join(line for line in src.splitlines()
                           if line.startswith(('STRATA_TAG = ', 'STRATA_ENGINE_RELEASE = ',
                                               'STRATA_CGROUP_PATCH_ID = ', 'STRATA_CONTROL_URL = ',
                                               'STRATA_ENGINE_CUDA13_URL = ', 'STRATA_ENGINE_CUDA12_URL = ',
                                               'STRATA_DFLASH2_URL = ')))
        spec = _runtime_spec(src)
        with tempfile.TemporaryDirectory() as td:
            sdist = Path(td) / 'strata-dist'
            sdist.mkdir()

            def fake_sh(_cmd):
                (sdist / 'control' / 'c' / 'serve').mkdir(parents=True, exist_ok=True)
                (sdist / 'control' / 'c' / 'serve' / 'server.py').write_text('', encoding='utf-8')
                (sdist / 'control' / 'c' / 'python' / 'bin').mkdir(parents=True, exist_ok=True)
                (sdist / 'control' / 'c' / 'python' / 'bin' / 'python3').write_text('', encoding='utf-8')
                (sdist / 'engine' / 'e').mkdir(parents=True, exist_ok=True)
                eng = sdist / 'engine' / 'e' / 'strata'
                eng.write_text('', encoding='utf-8')
                (sdist / 'drafters').mkdir(parents=True, exist_ok=True)
                (sdist / 'drafters' / 'dflash2.pack').write_text('', encoding='utf-8')

            sh = mock.Mock(side_effect=fake_sh)
            fake_sub = mock.Mock()
            fake_sub.getoutput.return_value = '580.82.07'
            fake_os = mock.Mock(access=lambda p, m: Path(p).is_file())
            ns = {'STRATA_DIST': sdist, 'SPEC': spec, 'Path': Path, 'shutil': shutil,
                  'sh': sh, 'subprocess': fake_sub, 'os': fake_os, 'print': mock.Mock()}
            exec(consts + '\n' + '\n'.join(funcs.values()), ns)
            ns['prepare_strata']()
            self.assertEqual(sh.call_count, 2)  # control+engine tar, then dflash2 pack
            self.assertIn('cuda13', sh.call_args_list[0].args[0])
            self.assertEqual((sdist / '.strata-tag').read_text(encoding='utf-8'), ck.STRATA_TAG)
            # Second call with matching tag & files is a no-op
            ns['prepare_strata']()
            self.assertEqual(sh.call_count, 2)

    def test_strata_colab_cgroup_escape_and_ple_io_gating(self):
        src = _cell(self.nbs['qwen38-heretic2-q8-strata'], 'persistent-setup')
        self.assertIn("if (_has_colab_cgroup_escape()", src)
        self.assertIn("and '--resident-budget-gib' in _strata_args", src)
        self.assertIn("and '--ple-io' not in _strata_args", src)
        self.assertIn("_strata_args += ['--ple-io', 'anon']", src)
        # Q4/Q5 Strata presets do not pass --resident-budget-gib so never trigger patch or --ple-io anon
        self.assertNotIn('--resident-budget-gib', ck.MODELS['qwen38-huihui-v2-strata']['strata_args'])
        self.assertNotIn('--resident-budget-gib', ck.MODELS['qwen38-huihui-v2-q5-strata']['strata_args'])
        tree = ast.parse(src)
        names = ('_unescape_mountinfo', '_has_colab_cgroup_escape', '_strata_cgroup_patch_source',
                 '_strata_paths', '_ensure_strata_cgroup_patch', 'prepare_strata')
        funcs = {node.name: ast.get_source_segment(src, node) for node in tree.body
                 if isinstance(node, ast.FunctionDef) and node.name in names}
        consts = '\n'.join(line for line in src.splitlines()
                           if line.startswith(('STRATA_TAG = ', 'STRATA_ENGINE_RELEASE = ',
                                               'STRATA_CGROUP_PATCH_ID = ', 'STRATA_CONTROL_URL = ',
                                               'STRATA_ENGINE_CUDA13_URL = ', 'STRATA_ENGINE_CUDA12_URL = ',
                                               'STRATA_DFLASH2_URL = ')))
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cg_root = root / 'sys_cg'
            colab_mp = root / 'colab dir' / 'jupyter-children'
            cg_root.mkdir()
            colab_mp.mkdir(parents=True)
            cg_file = root / 'cgroup'
            mi_file = root / 'mountinfo'
            ns = {'Path': Path, 'os': mock.Mock(access=lambda p, m: Path(p).is_file()), 'shutil': shutil, 'sh': mock.Mock(),
                  'subprocess': mock.Mock(), 'print': mock.Mock(),
                  'STRATA_DIST': root / 'strata-dist', 'SPEC': _runtime_spec(src)}
            exec(consts + '\n' + '\n'.join(funcs.values()), ns)
            esc_mp = colab_mp.as_posix().replace(' ', '\\040')
            cg_file.write_text('0::/../../jupyter-children\n', encoding='utf-8')
            self.assertFalse(ns['_has_colab_cgroup_escape'](str(cg_file), str(mi_file), str(cg_root)))
            mi_file.write_text(
                f'1069 1068 0:27 / {cg_root.as_posix()} ro - cgroup2 cgroup rw\n'
                f'1080 1074 0:27 /../../jupyter-children {esc_mp} ro - cgroup2 cgroup2 rw\n',
                encoding='utf-8',
            )
            self.assertTrue(ns['_has_colab_cgroup_escape'](str(cg_file), str(mi_file), str(cg_root)))
            cg_file.write_text('0::/../../jupyter-children2\n', encoding='utf-8')
            self.assertFalse(ns['_has_colab_cgroup_escape'](str(cg_file), str(mi_file), str(cg_root)))
            cg_file.write_text('0::/box\n', encoding='utf-8')
            self.assertFalse(ns['_has_colab_cgroup_escape'](str(cg_file), str(mi_file), str(cg_root)))
            # Hot-switch: cached unpatched STRATA_DIST still invokes _ensure_strata_cgroup_patch()
            sdist = root / 'strata-dist'
            (sdist / 'control' / 'c' / 'serve').mkdir(parents=True)
            (sdist / 'control' / 'c' / 'serve' / 'server.py').write_text('', encoding='utf-8')
            (sdist / 'control' / 'c' / 'python' / 'bin').mkdir(parents=True)
            (sdist / 'control' / 'c' / 'python' / 'bin' / 'python3').write_text('', encoding='utf-8')
            (sdist / 'engine' / 'e').mkdir(parents=True)
            (sdist / 'engine' / 'e' / 'strata').write_text('', encoding='utf-8')
            (sdist / 'drafters').mkdir(parents=True)
            (sdist / 'drafters' / 'd.pack').write_text('', encoding='utf-8')
            (sdist / '.strata-tag').write_text(ck.STRATA_TAG, encoding='utf-8')
            called = mock.Mock()
            ns['_ensure_strata_cgroup_patch'] = called
            ns['os'] = mock.Mock(access=lambda p, m: Path(p).is_file())
            ns['prepare_strata']()
            called.assert_called_once()
            # Verify patch anchor applies cleanly to the upstream v0.2.39 snippet
            sample = (
                '#include "strata/core/conversation_memory.hpp"\n'
                '        auto path = (root / line.substr(4)).lexically_normal();\n'
                '        if (path.string().rfind(root.string(), 0) != 0) { m.why = "the process\'s cgroup path leaves the cgroup mount"; return false; }\n'
                '        // #5196: a process whose "0::" path is not in this mount (a container without a cgroup namespace of its own: its\n'
                '        // /proc/self/cgroup names the host\'s path, while /sys/fs/cgroup is its own group) - the mount\'s root is that group.\n'
                '        // On a real v2 host the root has no memory.max and imposes nothing, so MemAvailable alone applies then.\n'
                '        if (!std::filesystem::is_directory(path)) path = root;\n'
                '        v2 = true;\n'
                '        while (path.string().rfind(root.string(), 0) == 0) {\n'
                '            if (path == root) break;\n'
                '        }\n'
                '    if (!v2 && !v1_path.empty()) {\n'
            )
            patched = ns['_strata_cgroup_patch_source'](sample)
            self.assertIn('std::filesystem::path walk_root = root;', patched)
            self.assertIn('if (path == walk_root || path.parent_path() == path) break;', patched)
            self.assertNotIn('if (path == root) break;', patched)

    def test_mcp_private_urls_require_local_bridge(self):
        spec = ck.MODELS['qwen4-35b-a3b']
        for ip in (CFG['local_tailscale_ip'], ''):
            with self.subTest(ip=ip):
                nb = ck.build_notebook_dict(spec, {**CFG, 'local_tailscale_ip': ip})
                args = self._server_args(nb)
                self.assertIn('--ui-mcp-proxy', args)
                self.assertEqual('--ui-mcp-proxy-allow-private-urls' in args, bool(ip))

    def test_prepare_llama_cpp_requires_binary_and_matching_tag(self):
        src = _cell(self.nbs['qwen4-35b-a3b'], 'persistent-setup')
        setup = '\n'.join(line for line in src.splitlines() if line.startswith(('CPP_TAG = ', 'CPP_URL = ')))
        prepare_fn = next(node for node in ast.parse(src).body
                          if isinstance(node, ast.FunctionDef) and node.name == 'prepare_llama_cpp')
        for cached_binary, cached_tag in ((True, ck.CPP_TAG), (True, 'b12032'), (True, None), (False, ck.CPP_TAG)):
            with self.subTest(binary=cached_binary, tag=cached_tag), tempfile.TemporaryDirectory() as td:
                dist = Path(td) / 'llama-dist'
                dist.mkdir()
                binary = dist / 'llama-server'
                stamp = dist / '.cpp-tag'
                if cached_binary:
                    binary.touch()
                if cached_tag is not None:
                    stamp.write_text(cached_tag + '\n', encoding='utf-8')

                def extract(_cmd):
                    self.assertEqual(list(dist.iterdir()), [])
                    binary.touch()

                sh = mock.Mock(side_effect=extract)
                ns = {'DIST': dist, 'shutil': shutil, 'sh': sh, 'print': mock.Mock()}
                exec(setup + '\n' + ast.get_source_segment(src, prepare_fn), ns)
                self.assertEqual(ns['CPP_TAG'], ck.CPP_TAG)
                ns['prepare_llama_cpp']()
                self.assertTrue(binary.exists())
                if cached_binary and cached_tag == ck.CPP_TAG:
                    sh.assert_not_called()
                else:
                    sh.assert_called_once()
                    cmd = sh.call_args.args[0]
                    self.assertIn(f'llama-{ck.CPP_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz', cmd)
                    self.assertIn(f'cudart-llama-{ck.CPP_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz', cmd)
                    self.assertEqual(stamp.read_text(encoding='utf-8'), ck.CPP_TAG)

    def test_qwen4_effort_template(self):
        src = _cell(self.nbs['qwen4-35b-a3b'], 'persistent-setup')
        spec = _runtime_spec(src)
        patch_code = src[src.index('universal_effort_block = '):src.index('fam = ')].strip()
        family = next(node for node in ast.parse(src).body if isinstance(node, ast.If)
                      and ast.unparse(node.test) == "fam == 'qwen38_fn'")
        patch_code += '\nfam = SPEC["template_family"]\n' + ast.get_source_segment(src, family)

        suffix = "\n{{- '<think></think>' -}}"
        ns = {'SPEC': spec, 'tmpl_str': QWEN4_HEADER + suffix, 'json': json}
        exec(patch_code, ns)
        patched = ns['tmpl_str']
        self.assertIn("('xhigh', 'high', 'medium', 'low', 'off')", patched)
        self.assertIn("'high' if resolved_reasoning_effort == 'medium'", patched)
        self.assertTrue(patched.endswith(suffix))
        with self.assertRaisesRegex(AssertionError, 'qwen4'):
            exec(patch_code, {**ns, 'tmpl_str': QWEN4_HEADER.replace('Reasoning effort is set to', 'Effort:')})

        try:
            import jinja2
        except ImportError:
            return  # Rendering is additionally checked when the optional test dependency is present.

        def raise_exception(message):
            raise ValueError(message)

        tmpl = jinja2.Environment().from_string(patched, globals={'raise_exception': raise_exception})
        rendered = {}
        for level, prompt in spec['effort_prompts'].items():
            native = 'high' if level == 'medium' else level
            rendered[level] = tmpl.render(reasoning_effort=level)
            self.assertEqual(rendered[level], f'<|im_start|>system\nReasoning effort is set to {native}.\n{prompt}<think></think>')
        self.assertEqual(len(set(rendered.values())), 4)
        self.assertEqual(tmpl.render(), rendered['high'])
        self.assertEqual(tmpl.render(enable_thinking=True, reasoning_effort='medium'), rendered['medium'])
        for settings in ({'reasoning_effort': 'off'}, {'enable_thinking': False},
                         {'enable_thinking': False, 'reasoning_effort': 'off'},
                         {'enable_thinking': False, 'reasoning_effort': 'high'}):
            with self.subTest(settings=settings):
                self.assertEqual(tmpl.render(**settings), '<|im_start|>system\nReasoning effort is set to off.<think></think>')
        with self.assertRaisesRegex(ValueError, 'Conflicting thinking settings'):
            tmpl.render(enable_thinking=True, reasoning_effort='off')
        for level in ('none', 'minimal', 'max', 'unknown'):
            with self.subTest(level=level), self.assertRaisesRegex(ValueError, 'Unexpected reasoning effort'):
                tmpl.render(reasoning_effort=level)
        for field in ('enable_thinking', 'preserve_thinking'):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, f'Unexpected {field}'):
                tmpl.render(**{field: 'false'})

    def test_unsloth_high_shim_stripped_before_effort_patch(self):
        src = _cell(self.nbs['qwen38-huihui-v2'], 'persistent-setup')
        tree = ast.parse(src)
        stmts = [ast.get_source_segment(src, n) for n in tree.body
                 if isinstance(n, (ast.Assign, ast.For, ast.If))
                 and any(tok in (ast.get_source_segment(src, n) or '')
                         for tok in ('universal_effort_block', 'fam =', 'old_effort_block'))]
        patch_code = '\n'.join(s for s in stmts if s)
        base_tmpl = (
            "{%- set reasoning_instructions = '' %}\n"
            "{%- if enable_thinking is undefined or enable_thinking is true %}\n"
            "    {%- set resolved_reasoning_effort = reasoning_effort|default('xhigh') %}\n"
            "__SHIM__"
            "    {%- if resolved_reasoning_effort not in ('xhigh', 'medium', 'low') %}\n"
            "        {{- raise_exception('Unexpected reasoning effort ' ~ reasoning_effort ~ '. Supported types are xhigh (default), medium, and low.') }}\n"
            "    {%- endif %}\n"
            "    {%- if resolved_reasoning_effort == 'xhigh' %}\n"
            "        {%- set reasoning_instructions = 'Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.' %}\n"
            "    {%- elif resolved_reasoning_effort == 'low' %}\n"
            "        {%- set reasoning_instructions = 'Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.' %}\n"
            "    {%- endif %}\n"
            "{%- endif %}\n"
            "{%- if preserve_thinking is undefined or preserve_thinking is true or loop.index0 > ns.last_query_index %}\n"
        )
        shim = (
            "    {%- if resolved_reasoning_effort == 'high' %}\n"
            "        {%- set resolved_reasoning_effort = 'xhigh' %}\n"
            "    {%- endif %}\n"
        )
        for sample in (base_tmpl.replace('__SHIM__', ''), base_tmpl.replace('__SHIM__', shim)):
            ns = {'SPEC': _runtime_spec(src), 'tmpl_str': sample}
            exec(patch_code, ns)
            self.assertIn("('xhigh', 'high', 'medium', 'low')", ns['tmpl_str'])
            self.assertNotIn("resolved_reasoning_effort = 'xhigh'", ns['tmpl_str'])

        gemma_tmpl = (
            "{%- set enable_thinking = enable_thinking | default(false) -%}\n"
            "    {%- if enable_thinking -%}\n"
            "        {{- '<|think|>\\n' -}}\n"
            "        {%- set ns.prev_message_type = 'think' -%}\n"
            "    {%- endif -%}\n"
        )
        ns_g = {'SPEC': _runtime_spec(_cell(self.nbs['gemma4-31b'], 'persistent-setup')), 'tmpl_str': gemma_tmpl}
        exec(patch_code, ns_g)
        self.assertIn('default(true)', ns_g['tmpl_str'])
        self.assertIn("reasoning_instructions + '\\n'", ns_g['tmpl_str'])

        glm_tmpl = (
            "[gMASK]<sop>\n"
            "{%- set effective_reasoning_effort = reasoning_effort if reasoning_effort is defined and reasoning_effort in ['low', 'high'] else 'max' -%}\n"
            "{%- if effective_reasoning_effort is not none -%}<|system|>Reasoning Effort: {{ effective_reasoning_effort | capitalize }}{%- endif -%}\n"
            "{%- set clear_thinking = clear_thinking if clear_thinking is defined else false -%}\n"
        )
        ns_glm = {'SPEC': _runtime_spec(_cell(self.nbs['glm53-flash'], 'persistent-setup')), 'tmpl_str': glm_tmpl}
        exec(patch_code, ns_glm)
        self.assertIn("('xhigh', 'high', 'medium', 'low')", ns_glm['tmpl_str'])
        self.assertIn("'max' if resolved_reasoning_effort == 'xhigh'", ns_glm['tmpl_str'])
        self.assertIn("clear_thinking if clear_thinking is defined else true", ns_glm['tmpl_str'])

    def test_no_other_model_traces(self):
        for nb in self.nbs.values():
            blob = json.dumps(nb, ensure_ascii=False)
            for gone in ('Qwopus', 'Nemotron', 'Ortenzya'):
                self.assertNotIn(gone, blob)

    def test_generator_dedup_and_no_cross_run_cache_leak(self):
        spec = ck.MODELS['qwen4-35b-a3b']
        with mock.patch.object(ck, 'build_notebook_dict', side_effect=AssertionError('switch must not build full notebooks')):
            sw = ck.build_switch_code(spec, CFG)
        self.assertIn('SWITCH = ', sw)
        self.assertIsNone(ck._ACTIVE_BUILD_CACHE.get())

        with mock.patch.object(ck, '_assert_prod_startup', wraps=ck._assert_prod_startup) as check_prod, \
                mock.patch.object(ck, 'listed_models', return_value=dict(ck.MODELS)), \
                tempfile.TemporaryDirectory() as td, contextlib.redirect_stdout(io.StringIO()):
            with ck._build_cache_scope():
                for other in ck.MODELS.values():
                    ck.build_notebook_dict(other, CFG)
                ck.export_yoga_runners(CFG, Path(td) / 'runners.json')
        self.assertEqual(check_prod.call_count, len(ck.MODELS))
        self.assertIsNone(ck._ACTIVE_BUILD_CACHE.get())

        cfg_b = {**CFG, 'tailnet_fqdn': 'qwen.other.ts.net', 'local_tailscale_ip': ''}
        nb_a = ck.build_notebook_dict(spec, CFG, with_switch=False)
        nb_b = ck.build_notebook_dict(spec, cfg_b, with_switch=False)
        self.assertIn('qwen.example.ts.net', _cell(nb_a, 'persistent-setup'))
        self.assertIn('qwen.other.ts.net', _cell(nb_b, 'persistent-setup'))
        self.assertIn('LOCAL_MCP_IP = ""', _cell(nb_b, 'persistent-setup'))

        # Two sets of keys in one run, as when private and sanitized notebooks are written together.
        one, two = ({**CFG, 'api_key': f'api-key-{n}', 'ts_client_secret': f'ts-secret-{n}'} for n in ('one', 'two'))
        with ck._build_cache_scope():
            for config, other in ((one, two), (two, one)):
                nb = ck.build_notebook_dict(spec, config)
                for cell in ('persistent-setup', 'hot-switch'):
                    for key in ('api_key', 'ts_client_secret'):
                        self.assertIn(config[key], _cell(nb, cell))
                        self.assertNotIn(other[key], _cell(nb, cell))

    def test_strata_keeps_the_files_its_image_encoder_reads_again(self):
        for slug, spec in ck.MODELS.items():
            tree = ast.parse(_cell(self.nbs[slug], 'persistent-setup'))
            picks = next(n for n in tree.body if isinstance(n, ast.Assign)
                         and getattr(n.targets[0], 'id', '') == 'release_candidates')

            class OnRamDisk:
                name = 'shard.gguf'
                exists = resolve = lambda self: '/dev/shm/x/shard.gguf'
            scope = {'FILES': [{'size': 1}], 'SPEC': {'engine': spec.get('engine')}, 'release_keep': set(),
                     'TMPFS_PREFIXES': ('/dev/shm/',), '_local_path': lambda f: OnRamDisk()}
            exec(compile(ast.Module([picks], []), slug, 'exec'), scope)
            self.assertEqual(bool(scope['release_candidates']), spec.get('engine') != 'strata', slug)

    def test_bg_finish_non_daemon_waits_in_script_and_mcp_stays_daemon(self):
        import sys as _sys
        for slug, nb in self.nbs.items():
            src = _cell(nb, 'persistent-setup')
            tree = ast.parse(src)
            thread_calls = []
            for node in ast.walk(tree):
                if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                        and node.func.attr == 'Thread'):
                    kw = {k.arg: ast.unparse(k.value) for k in node.keywords}
                    thread_calls.append((kw.get('target'), kw.get('daemon')))
            self.assertEqual(
                sorted(thread_calls),
                sorted([('_pipe', 'True'), ('_pipe', 'True'), ('_start_mcp_bridge', 'True'), ('_bg_finish', 'False')]),
                f'unexpected thread daemon flags in {slug}',
            )
            self.assertIn('bg_executor.shutdown(wait=False)', src)
            self.assertIn('time.sleep(2 if DEBUG_VERIFY else 0.1)', src)
            self.assertNotIn('time.sleep(2 if DEBUG_VERIFY else 0.5)', src)

        # Real `python -u -c` boundary test: banner prints first, script waits for _bg_finish,
        # exits cleanly despite daemon MCP accept loop, and terminates promptly on SIGTERM/terminate.
        src = _cell(self.nbs['qwen4-35b-a3b'], 'persistent-setup')
        tree = ast.parse(src)
        if_debug = next(n for n in tree.body if isinstance(n, ast.If)
                        and isinstance(n.test, ast.Name) and n.test.id == 'DEBUG_VERIFY')
        else_src = '\n'.join(ast.get_source_segment(src, s) for s in if_debug.orelse)
        banner_lines = [l for l in src.splitlines() if '总启动耗时' in l]
        self.assertTrue(banner_lines)
        script = (
            "import concurrent.futures, os, threading, time\n"
            "from pathlib import Path\n"
            "DEBUG_VERIFY = False\n"
            "server_just_started = True\n"
            "t_boot = time.monotonic()\n"
            "events = []\n"
            "def _forever_mcp():\n"
            "    while True:\n"
            "        time.sleep(60)\n"
            "bg_executor = concurrent.futures.ThreadPoolExecutor(max_workers=2)\n"
            "fut_engine = bg_executor.submit(lambda: events.append('engine'))\n"
            "def _ts():\n"
            "    time.sleep(0.15)\n"
            "    threading.Thread(target=_forever_mcp, daemon=True).start()\n"
            "    events.append('ts')\n"
            "fut_ts = bg_executor.submit(_ts)\n"
            "def _warmup_cuda():\n"
            "    time.sleep(0.1)\n"
            "    events.append('warmup')\n"
            "def release_gpu_only_copies():\n"
            "    events.append('release')\n"
            "    Path(os.environ['MARKER']).write_text(','.join(events), encoding='utf-8')\n"
            + else_src + "\n"
            + banner_lines[0] + "\n"
        )
        with tempfile.TemporaryDirectory() as td:
            marker = Path(td) / 'done.txt'
            env = {**__import__('os').environ, 'MARKER': str(marker), 'PYTHONIOENCODING': 'utf-8'}  # as Colab-yoga's server sets it
            kw = {'creationflags': 0x08000000} if hasattr(subprocess, 'CREATE_NO_WINDOW') else {}
            proc = subprocess.run([_sys.executable, '-u', '-c', script], env=env,
                                  capture_output=True, text=True, encoding='utf-8', timeout=10, **kw)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn('总启动耗时', proc.stdout)
            self.assertTrue(marker.exists(), 'standalone script exited before _bg_finish completed')
            self.assertIn('warmup', marker.read_text(encoding='utf-8'))
            self.assertIn('release', marker.read_text(encoding='utf-8'))

            # Interruptibility: terminate while _bg_finish is busy; exits promptly without hanging.
            slow_script = script.replace('time.sleep(0.1)', 'time.sleep(30)')
            p2 = subprocess.Popen([_sys.executable, '-u', '-c', slow_script], env=env,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, encoding='utf-8', **kw)
            try:
                seen_banner = False
                for line in p2.stdout:
                    if '总启动耗时' in line:
                        seen_banner = True
                        break
                self.assertTrue(seen_banner)
                p2.terminate()
                p2.wait(timeout=5)
                self.assertNotEqual(p2.returncode, 0)
            finally:
                if p2.poll() is None:
                    p2.kill()
                    p2.wait(timeout=5)
                if p2.stdout:
                    p2.stdout.close()


class MagpieSyncTests(unittest.TestCase):
    def test_sync_without_a_provider_is_skipped_before_any_magpie_call(self):
        out = io.StringIO()
        with mock.patch.object(ck, '_magpie_launcher', return_value=('magpie',)),                 mock.patch.object(ck.subprocess, 'run', side_effect=AssertionError('magpie must not run')),                 contextlib.redirect_stdout(out):
            ck.sync_magpie_models('')
        self.assertIn('magpie_provider is not set', out.getvalue())

    def test_sync_exposes_only_probed_active_model_or_none_and_resets_stale_specs(self):
        spec = next(iter(ck.MODELS.values()))
        specs = f"  gw/*  context 500000\n  gw/Custom-External  context 500000\n  gw/{spec['alias']}  context 262144\n"
        calls = []

        def fake_run(argv, **kw):
            calls.append(argv[-1])
            out = specs if argv[-1].endswith('model specs') else ''
            return subprocess.CompletedProcess(argv, 0, stdout=out)

        with mock.patch.object(ck, '_magpie_launcher', return_value=('bash', '-lc')), \
                mock.patch.object(ck, '_probe_active_model_alias', return_value=spec['alias']), \
                mock.patch.object(ck.subprocess, 'run', side_effect=fake_run):
            ck.sync_magpie_models('gw', config=CFG)
        replace = next(c for c in calls if 'provider models gw' in c).split()
        self.assertEqual(replace[-2:], ['gw', spec['alias']])
        told = next(c for c in calls if f"model spec gw/{spec['alias']} " in c).split()
        self.assertEqual(int(told[told.index('--context') + 1]), spec.get('context') or ck.CONTEXT_TOKENS)
        self.assertTrue(any('model spec gw/Custom-External --reset' in c for c in calls))
        self.assertFalse(any("gw/*" in c and '--reset' in c for c in calls))

        calls.clear()
        with mock.patch.object(ck, '_magpie_launcher', return_value=('bash', '-lc')), \
                mock.patch.object(ck, '_probe_active_model_alias', return_value=''), \
                mock.patch.object(ck.subprocess, 'run', side_effect=fake_run):
            ck.sync_magpie_models('gw', config=CFG)
        self.assertTrue(any('provider models gw none' in c for c in calls))
        self.assertTrue(any(f"model spec gw/{spec['alias']} --reset" in c for c in calls))
        self.assertEqual({s: m.get('context') for s, m in ck.MODELS.items() if m.get('context')},
                         dict.fromkeys(('qwen38-huihui-v2-q5-strata', 'qwen38-heretic2-q8-strata',
                                        'qwen38-huihui-v2-q5', 'qwen38-huihui-v2-strata', 'qwen38-huihui-v2',
                                        'gemma4-31b', 'qwen38-27b-rvn', 'glm53-flash'), 262_144))


class ModelProvenanceTests(unittest.TestCase):
    def test_lookup_by_slug_alias_and_gguf_name(self):
        slug, spec = next(iter(ck.MODELS.items()))
        by_slug = ck.lookup_model_provenance(slug)
        self.assertEqual(by_slug['alias'], spec['alias'])
        self.assertTrue(by_slug['repo'] and by_slug['rev'] and by_slug['hf_url'].endswith(by_slug['repo']))
        self.assertEqual(ck.lookup_model_provenance(spec['alias'].upper()), by_slug)
        self.assertEqual(ck.lookup_model_provenance(gguf_path='/x/' + by_slug['gguf'].rsplit('/', 1)[-1]), by_slug)
        self.assertIsNone(ck.lookup_model_provenance('no-such-model'))


class SystemPromptTests(unittest.TestCase):
    def test_text_is_kept_and_a_file_reference_is_read(self):
        self.assertEqual(ck.resolve_webui_system_prompt({}), '')
        self.assertEqual(ck.resolve_webui_system_prompt({'webui_system_prompt': ' be brief '}), 'be brief')
        with tempfile.TemporaryDirectory() as td:
            prompt = Path(td) / 'prompt.md'
            prompt.write_text('line one\nline two\n', encoding='utf-8')
            self.assertEqual(ck.resolve_webui_system_prompt({'webui_system_prompt': 'file:' + str(prompt)}),
                             'line one\nline two')
            with self.assertRaises(SystemExit):
                ck.resolve_webui_system_prompt({'webui_system_prompt': 'file:' + str(Path(td) / 'missing.md')})


if __name__ == '__main__':
    unittest.main()
