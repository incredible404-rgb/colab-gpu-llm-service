"""Colab G4 kernel & notebook generator for Qwen3.8-Flash-Next (Huihui v2), Gemma-4-31B ARA Heretic, Qwen3.8-27B RVN BF16, GLM-5.3-Flash GSQ-RCO-Q4 & Qwen4-35B-A3B.

Single source of truth for the active llama.cpp G4 notebooks (`qwen38-huihui-v2`, `gemma4-31b`, `qwen38-27b-rvn`, `glm53-flash`, `qwen4-35b-a3b`, `qwen4-35b-unbound`).
Retired models (qwen38-fn, 122B, Nemotron, Ortenzya) are declared in archived_models.py and build on this same
kernel; their last generated notebooks stay in notebooks/.
- Runtime kernel: llama.cpp b12973, Tailscale svc:qwen + SOCKS5 bridge to the local
  local_mcp.py tools bridge (local_tailscale_ip:3426), persistent --ui-config-file + --ui-mcp-proxy, /dev/shm tmpfs
  allocator, 32-stream zero-GIL downloader, millisecond size check (no startup SHA-256),
  16 MiB GGUF template patcher, production path DEBUG_VERIFY=False (banner right after /health;
  CUDA warmup, tmpfs release and Tailscale finish in the background; LAUNCH_DETACHED=1 returns
  once llama-server is spawned and that same background thread waits for /health before warmup),
  per-model-card sampling, post-load release of GPU-only tmpfs copies into a larger prompt cache,
  in-runtime hot switch between the registered quants, 7-cell layout, and 45-min idle guard.
- Auto-distribution: generates notebooks/private/<name>.ipynb (git-ignored; --sanitized writes the committed notebooks/<name>.ipynb), auto-resolves new Google Drive cloud_id from DriveFS SQLite DB
  into .secrets.json, AST-validates all code cells, and syncs to Colab Web (--sync-colab). Magpie is kept in step
  with the currently loaded model only (by Colab-yoga or colab_cli.py, or on explicit --sync-magpie, which probes the
  live service and clears unloaded models). A private build carries real keys, so it is mirrored to a Drive folder only on request:
  `notebooks_dir` in .secrets.json, COLAB_NOTEBOOKS_DIR, or --mirror-drive (probe for a local My Drive).
- Colab-yoga: unless --sanitized, also exports the headless cell-1 runners to %LOCALAPPDATA%/Colab-yoga/colab_kernel_runners.json
  (created on demand; COLAB_YOGA_DIR overrides that dir) and refreshes an older copy in %LOCALAPPDATA%/Programs/Colab-yoga
  or in the install.json "appDir", plus local_mcp_bridge.json pointing at this clone's scripts/local_mcp.py, so a
  portable Colab-yoga unzipped anywhere finds both with no setup. Re-run after editing .secrets.json.

Usage:
  python -X utf8 scripts/colab_kernel.py --all [--sync-colab] [--sync-magpie] [--mirror-drive]
  python -X utf8 scripts/colab_kernel.py --runners-only
  python -X utf8 scripts/colab_kernel.py <slug> [--sanitized] [--output-dir DIR] [--sync-colab]
"""
from __future__ import annotations

import ast
import contextlib
import contextvars
import hashlib
import ipaddress
import json
import os
import re
import shlex
import shutil
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from archived_models import ARCHIVED_MODELS
from colab_sync import sync_requested
from secrets_config import (FIELDS, REQUIRED, SECRETS_FILE, guard_sync, is_placeholder, load_config,
                            TAILNET, report, runner_config)
from stdio_utf8 import force_utf8
from webui_console import console_code

ROOT_DIR = Path(__file__).resolve().parents[1]
CPP_TAG = 'b13665'  # the llama.cpp release every llama.cpp notebook and runner installs (includes --moe-cache-fit)
STRATA_RELEASE = 'v0.2.40'
STRATA_CONTROL_VER = '0.1.92'
STRATA_CONTROL_URL = f'https://github.com/Niko1221/Strata/releases/download/{STRATA_RELEASE}/strata-control-{STRATA_CONTROL_VER}-linux-x86_64.tar.gz'
STRATA_ENGINE_RELEASE = 'v0.2.39'
STRATA_ENGINE_VER = '0.1.91'
STRATA_CGROUP_PATCH_ID = f'{STRATA_ENGINE_RELEASE}-cgroup-v1'
STRATA_ENGINE_CUDA13_URL = f'https://github.com/Niko1221/Strata/releases/download/{STRATA_ENGINE_RELEASE}/strata-engine-{STRATA_ENGINE_VER}-linux-x86_64-cuda-cuda13.tar.gz'
STRATA_ENGINE_CUDA12_URL = f'https://github.com/Niko1221/Strata/releases/download/{STRATA_ENGINE_RELEASE}/strata-engine-{STRATA_ENGINE_VER}-linux-x86_64-cuda-cuda12.tar.gz'
STRATA_DFLASH2_URL = 'https://github.com/Niko1221/Strata/releases/download/v0.2.16/qwen3.8-flash-next-dflash2.strata1.q4_0-selq4.pack'
STRATA_TAG = f'{STRATA_RELEASE}-ctrl{STRATA_CONTROL_VER}-eng{STRATA_ENGINE_VER}'
LLM_PGID_FILE = '/content/.llm_8081.pgid'
CONTEXT_TOKENS = 500_000  # for a model that names no 'context' of its own
TEMPLATE_WITHIN = 32 * 1024 * 1024  # how far into the first GGUF file the notebook looks for the chat template
# Models a user added with scripts/add_model.py: same schema as MODELS, kept out of git. They are exported to
# Colab-yoga and start by slug like any other; notebooks and docs list only MODELS.
USER_MODELS_FILE = Path(os.environ.get('COLAB_USER_MODELS') or ROOT_DIR / 'user_models.json')
REMOVED_MODELS_NAME = 'removed_models.json'  # beside it: the slugs of MODELS taken off this machine's list


def _probe_my_drive_notebooks() -> Path | None:
    """The local 'Colab Notebooks' folder of Google Drive for desktop, found by probing drive letters D..Z on Windows
    or ~/Library/CloudStorage/GoogleDrive-* on macOS (English name or its zh-CN localization). None when not mounted."""
    roots = ('My Drive', '\u6211\u7684\u4e91\u7aef\u786c\u76d8')  # zh-CN Drive localizes "My Drive"
    for letter in 'DEFGHIJKLMNOPQRSTUVWXYZ':
        for root in roots:
            cand = Path(f'{letter}:/{root}/Colab Notebooks')
            if cand.exists():
                return cand
    if sys.platform == 'darwin':
        cloud_storage = Path.home() / 'Library/CloudStorage'
        if cloud_storage.is_dir():
            for mount in sorted(cloud_storage.glob('GoogleDrive-*')):
                for root in roots:
                    cand = mount / root / 'Colab Notebooks'
                    if cand.exists():
                        return cand
    return None


def drive_mirror_dir(config: dict, argv: list[str]) -> Path | None:
    """Where a private build is mirrored, or None (the default).

    A generated notebook embeds the real API key and Tailscale secret, so copying it into Google Drive is an
    explicit choice: `notebooks_dir` in .secrets.json / COLAB_NOTEBOOKS_DIR names the folder, or --mirror-drive
    probes for the local My Drive.
    """
    explicit = (config.get('notebooks_dir') or '').strip()
    if explicit:
        return Path(explicit).expanduser()
    if '--mirror-drive' in argv:
        return _probe_my_drive_notebooks()
    return None


LOCAL_MCP_PORT = 3426


def _drivefs_db() -> Path | None:
    """DriveFS metadata DB of this account (DRIVEFS_DB overrides; else the most recently used profile)."""
    if os.environ.get('DRIVEFS_DB'):
        return Path(os.environ['DRIVEFS_DB'])
    default_local = Path.home() / ('Library/Application Support' if sys.platform == 'darwin' else 'AppData/Local')
    base = Path(os.environ.get('LOCALAPPDATA', str(default_local))) / 'Google/DriveFS'
    dbs = sorted(base.glob('*/metadata_sqlite_db'), key=lambda p: p.stat().st_mtime, reverse=True)
    return dbs[0] if dbs else None

# 3.8fn 注册表：Huihui-v2（不动路由专家层的方向消融）与 spiritfather/Heretic-2（低 KL 破限），覆盖 Strata 与 llama.cpp 双引擎。
_HUIHUI_REPO = 'huihui-ai/Huihui-Qwen3.8-Flash-Next-abliterated-v2-GGUF'
_HUIHUI_REV = 'cbc7fba13f1939ac3fa42b18d77ccf43847d74ef'
_HUIHUI_SUBDIR = 'unsloth-UD-Q4_K_XL-V2'
_HUIHUI_NAME = 'Qwen3.8-Flash-Next-UD-Q4_K_XL-{:05d}-of-00004.gguf'
_HUIHUI_SHARDS = [
    (10_946_624, '4448186216b3af4cc558bbce2c3213f01608f8f8b2e5267a9767971dd3ec8082'),
    (49_859_583_136, 'ab283aba22daee321944dad65b09180810140fc75502c0791200cf01b85f9c75'),
    (49_376_141_504, '2a8d2e69ba47fef6b42c953c07a24b5d4c59c1c2cdc89b2bc17e13e000a62fa0'),
    (12_087_983_520, '0d626450754c554235f93653b8f7c874c7c2d35380b9efab5b0852d616b84702'),
]
_HUIHUI_Q5_SUBDIR = 'unsloth-UD-Q5_K_XL'
_HUIHUI_Q5_NAME = 'Qwen3.8-Flash-Next-UD-Q5_K_XL-{:05d}-of-00006.gguf'
_HUIHUI_Q5_SHARDS = [
    (10_946_624, '6c537059d79c060aeb9a942f23a2d21a1b56360c8c27b9ab380539fa4c476eb2'),
    (682_434_912, '494ca4ed3dbf97bc28da88af3890b8877b9032f909812d00c0526a9ca5e91d2e'),
    (54_400_261_312, '34efd79a80a1ce540a517a5d56171924b66ce1c38b04c904f17ad6d8ef17cf20'),
    (49_990_245_824, 'd9c78b3c1d22e434feddb91bcb32f3641fc830285618a0e534e8757521130bcc'),
    (49_882_416_192, 'ea750364f06cd685634a31619009afb2656f6a62a6d72270e25d4990963e08ad'),
    (3_320_101_792, '8cc8aaa3a3b45fdc04d921caeb4039b73b39c6878fe9d7046b5d4276d0fbc96a'),
]
_HUIHUI_MMPROJ = {
    'role': 'mmproj',
    'repo': _HUIHUI_REPO,
    'rev': _HUIHUI_REV,
    'path': 'mmproj-Qwen3.8-Flash-Next-BF16.gguf',
    'size': 907_543_008,
    'sha256': 'b1a82259702816a5330d7bd7607cd9676b11780e79ff7348c21103ff3ce49bd0',
    'priority': 2,
}
_QWEN38_MTP_DRAFT = {
    'role': 'draft',
    'repo': 'unsloth/Qwen3.8-Flash-Next-GGUF',
    'rev': '766911a6b7369840a91dbcd95f9f997acaab6cd6',
    'path': 'MTP/mtp-Qwen3.8-Flash-Next-Q4_K_M.gguf',
    'size': 2_786_204_800,
    'sha256': '8087dbb39fc73f79ac069b1debe4069a44b73ada900c8bd761569d43a5a90231',
    'priority': 2,
}
_HERETIC2_REPO = 'spiritfather/Qwen3.8-Flash-Next-heretic-2-GGUF'
_HERETIC2_REV = '2ae5f8f6343d9b845271662ef5db36dc71b24e6f'
_HERETIC2_Q8_SUBDIR = 'Q8_0'
_HERETIC2_Q8_NAME = 'Qwen3.8-Flash-Next-heretic-2-Q8_0-{:05d}-of-00006.gguf'
_HERETIC2_Q8_SHARDS = [
    (10_945_472, '56b6299a3b99d438e0309cca6c9a707c1fd461fbf318afc41e66f4b2586ea3a3'),
    (682_434_912, '494ca4ed3dbf97bc28da88af3890b8877b9032f909812d00c0526a9ca5e91d2e'),
    (54_400_261_312, '34efd79a80a1ce540a517a5d56171924b66ce1c38b04c904f17ad6d8ef17cf20'),
    (47_655_444_960, '7626ded0181711cc971bb774caaaafe0b8785809aa5ba9065d7ab981065461d8'),
    (47_793_459_520, 'b17a55095c3746cb04b1735ebc115e88f744fffe7800d2d80cc5ded5c70f4565'),
    (37_682_404_000, '12809262641fe062a2822e7f339f1335d6c0b6ca827a0fc98cfb7d50d0032000'),
]
_HERETIC2_MMPROJ = {
    'role': 'mmproj',
    'repo': _HERETIC2_REPO,
    'rev': _HERETIC2_REV,
    'path': 'mmproj/mmproj-Qwen3.8-Flash-Next-heretic-2-BF16.gguf',
    'local_subdir': 'mmproj',
    'size': 907_542_976,
    'sha256': '8d8c123bbec6831f53679ccd55731873b45717b96891fce4d10c65c31e527da2',
    'priority': 2,
}
_QWEN38_EFFORT_PROMPTS = {'xhigh': '用中文思考，尽量深入。', 'high': '用中文思考。', 'medium': '用中文思考，简短些。', 'low': '用中文思考，越短越好。'}

MODELS: dict[str, dict] = {
    'qwen38-huihui-v2-q5-strata': {
        'slug': 'qwen38-huihui-v2-q5-strata',
        'engine': 'strata',
        'base': 'Qwen/Qwen3.8-Flash-Next',
        'display': {'name': 'Qwen3.8-Flash-Next (Huihui v2 Q5 · Strata)', 'tags': ['Strata', '125B-A6B MoE', 'UD-Q5_K_XL', '视觉', 'DFlash2'], 'note': '推荐主力 · 全 Q8 PLE/下投影'},
        'notebook': 'qwen3.8-flash-next-huihui-v2-q5-strata-g4-colab.ipynb',
        'drive_key': 'g4huihui_q5_strata_drive_id',
        'env_key': 'G4HUIHUI_Q5_STRATA_DRIVE_ID',
        'placeholder': '<YOUR_G4HUIHUI_Q5_STRATA_NOTEBOOK_DRIVE_ID>',
        'alias': 'Huihui-Qwen3.8-Flash-Next-abliterated-v2-UD-Q5_K_XL-Strata',
        'title': 'Huihui-Qwen3.8-Flash-Next-abliterated-v2 · Colab G4 Strata 高精度主力服务（UD-Q5_K_XL 全 Q8 PLE + DFlash2）',
        'banner': '⚡ Strata · Huihui v2 UD-Q5_K_XL（全 Q8 PLE/下投影 + DFlash2），满速运行',
        'root_dir': '/content/qwen38-huihui-v2-q5-strata',
        'ts_hostname': 'qwen-g4huihui-q5-strata-colab',
        'context': 262_144,
        'min_vram_mib': 85000,
        # 158 GB 分片落本地盘，把完整 176 GiB DDR5 留给 Strata 常驻专家池与 Q8_0 PLE。
        'ram_reserve_gib': 165,
        'ple_shard_name': _HUIHUI_Q5_NAME.format(3),
        'template_family': 'qwen38_fn',
        'temp': '1.0',
        'top_p': '0.95',
        'top_k': '20',
        'min_p': '0.0',
        'reasoning_effort_default': 'xhigh',
        'effort_prompts': dict(_QWEN38_EFFORT_PROMPTS),
        'strata_drafter': 'dflash2',
        'strata_args': ['--expert-cache', 'auto', '--prefill', 'auto', '--kv', 'int8'],
        'strata_env': {'STRATA_ROUTE_TAIL_SKIP': '0', 'STRATA_MMQ_KQ': '1'},
        'files': [
            {
                'role': 'model' if i == 1 else 'shard',
                'repo': _HUIHUI_REPO,
                'rev': _HUIHUI_REV,
                'path': f'{_HUIHUI_Q5_SUBDIR}/{_HUIHUI_Q5_NAME.format(i)}',
                'local_subdir': _HUIHUI_Q5_SUBDIR,
                'size': size,
                'sha256': sha,
                'priority': 1 if i == 3 else (2 if i == 1 else 3),
            }
            for i, (size, sha) in enumerate(_HUIHUI_Q5_SHARDS, start=1)
        ] + [dict(_HUIHUI_MMPROJ)],
    },
    'qwen38-heretic2-q8-strata': {
        'slug': 'qwen38-heretic2-q8-strata',
        'engine': 'strata',
        'base': 'Qwen/Qwen3.8-Flash-Next',
        'display': {'name': 'Qwen3.8-Flash-Next (Heretic-2 Q8_0 · Strata)', 'tags': ['Strata', '125B-A6B MoE', 'Q8_0', '视觉', 'DFlash2'], 'note': '无损 8-bit · KLD 0.019 · 140+ tok/s'},
        'notebook': 'qwen3.8-flash-next-heretic2-q8-strata-g4-colab.ipynb',
        'drive_key': 'g4heretic2_q8_strata_drive_id',
        'env_key': 'G4HERETIC2_Q8_STRATA_DRIVE_ID',
        'placeholder': '<YOUR_G4HERETIC2_Q8_STRATA_NOTEBOOK_DRIVE_ID>',
        'alias': 'Qwen3.8-Flash-Next-Heretic-2-Q8_0-Strata',
        'title': 'Qwen3.8-Flash-Next-Heretic-2 Q8_0 · Colab G4 Strata 无损 8-bit 满血服务（DFlash2）',
        'banner': '⚡ Strata · Heretic-2 Q8_0 无损 8-bit 满血（140+ tok/s），满速运行',
        'root_dir': '/content/qwen38-heretic2-q8-strata',
        'ts_hostname': 'qwen-g4heretic2-q8-strata-colab',
        'context': 262_144,
        'min_vram_mib': 85000,
        # 188 GB Q8_0 落本地盘；176 GiB 无 Swap 机上显式锁 --resident-budget-gib 56（补集放内存，热专家放 96G 显存）。
        'ram_reserve_gib': 165,
        'ple_shard_name': _HERETIC2_Q8_NAME.format(3),
        'template_family': 'qwen38_fn',
        'temp': '1.0',
        'top_p': '0.95',
        'top_k': '20',
        'min_p': '0.0',
        'reasoning_effort_default': 'xhigh',
        'effort_prompts': dict(_QWEN38_EFFORT_PROMPTS),
        'strata_drafter': 'dflash2',
        'strata_args': ['--resident-budget-gib', '56', '--expert-cache', 'auto', '--prefill', '8192', '--kv', 'int8'],
        'strata_env': {'STRATA_ROUTE_TAIL_SKIP': '0'},
        'files': [
            {
                'role': 'model' if i == 1 else 'shard',
                'repo': _HERETIC2_REPO,
                'rev': _HERETIC2_REV,
                'path': f'{_HERETIC2_Q8_SUBDIR}/{_HERETIC2_Q8_NAME.format(i)}',
                'local_subdir': _HERETIC2_Q8_SUBDIR,
                'size': size,
                'sha256': sha,
                'priority': 1 if i == 3 else (2 if i == 1 else 3),
            }
            for i, (size, sha) in enumerate(_HERETIC2_Q8_SHARDS, start=1)
        ] + [dict(_HERETIC2_MMPROJ)],
    },
    'qwen38-huihui-v2-q5': {
        'slug': 'qwen38-huihui-v2-q5',
        'base': 'Qwen/Qwen3.8-Flash-Next',
        'display': {'name': 'Qwen3.8-Flash-Next (Huihui v2 Q5 · llama.cpp)', 'tags': ['llama.cpp', '125B-A6B MoE', 'UD-Q5_K_XL', '视觉', 'MTP'], 'note': 'llama.cpp 专家缓存 · 全 Q8 PLE'},
        'notebook': 'qwen3.8-flash-next-huihui-v2-q5-g4-colab.ipynb',
        'drive_key': 'g4huihui_q5_drive_id',
        'env_key': 'G4HUIHUI_Q5_DRIVE_ID',
        'placeholder': '<YOUR_G4HUIHUI_Q5_NOTEBOOK_DRIVE_ID>',
        'alias': 'Huihui-Qwen3.8-Flash-Next-abliterated-v2-UD-Q5_K_XL',
        'title': 'Huihui-Qwen3.8-Flash-Next-abliterated-v2 · Colab G4 llama.cpp UD-Q5_K_XL 服务（--moe-cache-fit）',
        'banner': '🔓 llama.cpp · Huihui v2 UD-Q5_K_XL（--moe-cache-fit 全 Q8 PLE），满速运行',
        'root_dir': '/content/qwen38-huihui-v2-q5',
        'ts_hostname': 'qwen-g4huihui-q5-colab',
        'context': 262_144,
        'min_vram_mib': 85000,
        'ram_reserve_gib': 165,
        'ple_shard_name': _HUIHUI_Q5_NAME.format(3),
        'template_family': 'qwen38_fn',
        'temp': '1.0',
        'top_p': '0.95',
        'top_k': '20',
        'min_p': '0.0',
        'reasoning_effort_default': 'xhigh',
        'effort_prompts': dict(_QWEN38_EFFORT_PROMPTS),
        'mtp_n_max': 3,
        'mtp_p_min': '0.48',
        'extra_server_flags': ['--moe-cache-fit'],
        'files': [
            {
                'role': 'model' if i == 1 else 'shard',
                'repo': _HUIHUI_REPO,
                'rev': _HUIHUI_REV,
                'path': f'{_HUIHUI_Q5_SUBDIR}/{_HUIHUI_Q5_NAME.format(i)}',
                'local_subdir': _HUIHUI_Q5_SUBDIR,
                'size': size,
                'sha256': sha,
                'priority': 1 if i == 3 else (2 if i == 1 else 3),
            }
            for i, (size, sha) in enumerate(_HUIHUI_Q5_SHARDS, start=1)
        ] + [dict(_HUIHUI_MMPROJ), dict(_QWEN38_MTP_DRAFT)],
    },
    'qwen38-huihui-v2-strata': {
        'slug': 'qwen38-huihui-v2-strata',
        'engine': 'strata',
        'base': 'Qwen/Qwen3.8-Flash-Next',
        'display': {'name': 'Qwen3.8-Flash-Next (Huihui v2 Q4 · Strata)', 'tags': ['Strata', '125B-A6B MoE', 'UD-Q4_K_XL', '视觉', 'DFlash2'], 'note': '极速冷启 · 全显存 250+ tok/s'},
        'notebook': 'qwen3.8-flash-next-huihui-v2-strata-g4-colab.ipynb',
        'drive_key': 'g4huihui_strata_drive_id',
        'env_key': 'G4HUIHUI_STRATA_DRIVE_ID',
        'placeholder': '<YOUR_G4HUIHUI_STRATA_NOTEBOOK_DRIVE_ID>',
        'alias': 'Huihui-Qwen3.8-Flash-Next-abliterated-v2-UD-Q4_K_XL-Strata',
        'title': 'Huihui-Qwen3.8-Flash-Next-abliterated-v2 · Colab G4 Strata 极速服务（UD-Q4_K_XL-V2 全显存 + DFlash2）',
        'banner': '⚡ Strata · Huihui v2 UD-Q4_K_XL-V2（全专家常驻显存 250+ tok/s），满速运行',
        'root_dir': '/content/qwen38-huihui-v2-strata',
        'ts_hostname': 'qwen-g4huihui-strata-colab',
        'context': 262_144,
        'min_vram_mib': 85000,
        'ram_reserve_gib': 165,
        'ple_shard_name': _HUIHUI_NAME.format(2),
        'template_family': 'qwen38_fn',
        'temp': '1.0',
        'top_p': '0.95',
        'top_k': '20',
        'min_p': '0.0',
        'reasoning_effort_default': 'xhigh',
        'effort_prompts': dict(_QWEN38_EFFORT_PROMPTS),
        'strata_drafter': 'dflash2',
        'strata_args': ['--expert-cache', 'auto', '--prefill', 'auto', '--kv', 'int8'],
        'strata_env': {'STRATA_ROUTE_TAIL_SKIP': '0'},
        'files': [
            {
                'role': 'model' if i == 1 else 'shard',
                'repo': _HUIHUI_REPO,
                'rev': _HUIHUI_REV,
                'path': f'{_HUIHUI_SUBDIR}/{_HUIHUI_NAME.format(i)}',
                'local_subdir': _HUIHUI_SUBDIR,
                'size': size,
                'sha256': sha,
                'priority': 1 if i == 2 else (2 if i == 1 else 3),
            }
            for i, (size, sha) in enumerate(_HUIHUI_SHARDS, start=1)
        ] + [dict(_HUIHUI_MMPROJ)],
    },
    'qwen38-huihui-v2': {
        'slug': 'qwen38-huihui-v2',
        # The original model it is made from, as Hugging Face names it: Colab-yoga lists versions of one together.
        'base': 'Qwen/Qwen3.8-Flash-Next',
        # Shown by Colab-yoga's model list (exported with the runners).
        'display': {'name': 'Qwen3.8-Flash-Next (Huihui v2 Q4 · llama.cpp)', 'tags': ['llama.cpp', '125B-A6B MoE', 'UD-Q4_K_XL', '视觉', 'MTP'], 'note': '经典稳妥 · 104 tok/s'},
        'notebook': 'qwen3.8-flash-next-huihui-v2-g4-colab.ipynb',
        'drive_key': 'g4huihui_drive_id',
        'env_key': 'G4HUIHUI_DRIVE_ID',
        'placeholder': '<YOUR_G4HUIHUI_NOTEBOOK_DRIVE_ID>',
        'alias': 'Huihui-Qwen3.8-Flash-Next-abliterated-v2-UD-Q4_K_XL',
        'title': 'Huihui-Qwen3.8-Flash-Next-abliterated-v2 · Colab G4 全能主力服务（UD-Q4_K_XL-V2 原生消融破限）',
        'banner': '🔓 Huihui v2 原生消融 125B · UD-Q4_K_XL-V2，满速运行',
        'root_dir': '/content/qwen38-huihui-v2',
        'ts_hostname': 'qwen-g4huihui-colab',
        'context': 262_144,  # what it was trained for; llama.cpp caps the slot there and the rest of the cache is wasted
        'min_vram_mib': 85000,
        'ram_reserve_gib': 95,
        'ple_shard_name': _HUIHUI_NAME.format(2),
        # 采样按 Qwen3.8-Flash-Next 模型卡「思考模式」默认值。
        'temp': '1.0',
        'top_p': '0.95',
        'top_k': '20',
        'min_p': '0.0',
        # 官方模板默认 xhigh，low 不关思考只要求想得短；high 是我们补的一档。
        'reasoning_effort_default': 'xhigh',
        'effort_prompts': dict(_QWEN38_EFFORT_PROMPTS),
        'mtp_n_max': 3,
        'mtp_p_min': '0.48',
        'files': [
            {
                'role': 'model' if i == 1 else 'shard',
                'repo': _HUIHUI_REPO,
                'rev': _HUIHUI_REV,
                'path': f'{_HUIHUI_SUBDIR}/{_HUIHUI_NAME.format(i)}',
                'local_subdir': _HUIHUI_SUBDIR,
                'size': size,
                'sha256': sha,
                'priority': 1 if i == 2 else (2 if i == 1 else 3),
            }
            for i, (size, sha) in enumerate(_HUIHUI_SHARDS, start=1)
        ] + [dict(_HUIHUI_MMPROJ), dict(_QWEN38_MTP_DRAFT)],
    },
    'gemma4-31b': {
        'slug': 'gemma4-31b',
        'base': 'google/gemma-4-31B',
        # Shown by Colab-yoga's model list (exported with the runners).
        'display': {'name': 'Gemma-4-31B (ARA Heretic Q8_0)', 'tags': ['31B 稠密', 'Q8_0', '视觉', 'MTP'], 'note': '约 1/3 显存，加载最快'},
        'notebook': 'gemma4-31b-g4-colab.ipynb',
        'drive_key': 'gemma31b_drive_id',
        'env_key': 'GEMMA31B_DRIVE_ID',
        'placeholder': '<YOUR_GEMMA31B_NOTEBOOK_DRIVE_ID>',
        'alias': 'Gemma-4-31B-it-ARA-Heretic-Q8_0',
        'title': 'Gemma-4-31B-it-ARA-Heretic-Q8_0 · Colab G4 高人感创意写作与角色共创服务（Q8_0 满血版）',
        'banner': '🔓 Gemma 4 31B ARA Heretic Q8_0，满速运行',
        'root_dir': '/content/gemma4-31b',
        'ts_hostname': 'gemma4-31b-colab',
        'context': 262_144,  # what it was trained for; llama.cpp caps the slot there and the rest of the cache is wasted
        'min_vram_mib': 35000,
        'ram_reserve_gib': 30,
        'ple_shard_name': None,
        'template_family': 'gemma4',
        # 采样按 Gemma 4 模型卡：temperature=1.0, top_p=0.95, top_k=64，min_p 显式设 0。
        'temp': '1.0',
        'top_p': '0.95',
        'top_k': '64',
        'min_p': '0.0',
        'reasoning_effort_default': 'high',
        'effort_prompts': {'xhigh': '用中文思考，尽量深入。', 'high': '用中文思考。', 'medium': '用中文思考，简短些。', 'low': '用中文思考，越短越好。'},
        'mtp_n_max': 3,
        'mtp_p_min': '0.50',
        'files': [
            {
                'role': 'model',
                'repo': 'mradermacher/gemma-4-31B-it-ARA-heretic-GGUF',
                'rev': '1b49bbdcb3dfaa67cc4daced7da7d16552959f97',
                'path': 'gemma-4-31B-it-ARA-heretic.Q8_0.gguf',
                'size': 32_635_677_600,
                'sha256': '0312793c4b98e8ef6dd0d8ae46eade91db6c8c29723b2c58741ef30ef9e849a8',
                'priority': 1,
            },
            {
                'role': 'mmproj',
                'repo': 'mradermacher/gemma-4-31B-it-ARA-heretic-GGUF',
                'rev': '1b49bbdcb3dfaa67cc4daced7da7d16552959f97',
                'path': 'gemma-4-31B-it-ARA-heretic.mmproj-f16.gguf',
                'size': 1_198_957_152,
                'sha256': 'fff3ae7b364154cb835241ee5a436941bee24e982fe270fe9084c0eba7206310',
                'priority': 1,
            },
            {
                'role': 'draft',
                'repo': 'unsloth/gemma-4-31B-it-GGUF',
                'rev': 'c1ac76e99d5513b141e8adde7288b85c3f9c32ec',
                'path': 'MTP/mtp-gemma-4-31B-it-BF16.gguf',
                'size': 954_843_264,
                'sha256': '8e6211a54648eca5af909bddf9331b447203b1a7febae6831491367afb61da7f',
                'priority': 1,
            },
        ],
    },
    'qwen38-27b-rvn': {
        'slug': 'qwen38-27b-rvn',
        'base': 'Qwen/Qwen3.8-27B',
        # Shown by Colab-yoga's model list (exported with the runners).
        'display': {'name': 'Qwen3.8-27B (RVN Heretic BF16)', 'tags': ['27B 稠密', 'BF16', '视觉', 'MTP'], 'note': '原精度双重 ARA 破限'},
        'notebook': 'qwen3.8-27b-rvn-g4-colab.ipynb',
        'drive_key': 'rvn27b_drive_id',
        'env_key': 'RVN27B_DRIVE_ID',
        'placeholder': '<YOUR_RVN27B_NOTEBOOK_DRIVE_ID>',
        'alias': 'Qwen3.8-27B-RVN-Heretic-BF16',
        'title': 'Qwen3.8-27B-RVN-Heretic-BF16 · Colab G4 原精度 BF16 双重 ARA 破限服务（53.8GB 满血版）',
        'banner': '🔓 Qwen3.8 27B RVN Heretic BF16 原精度满血，满速运行',
        'root_dir': '/content/qwen38-27b-rvn',
        'ts_hostname': 'qwen-rvn27b-colab',
        'context': 262_144,  # what it was trained for; llama.cpp caps the slot there and the rest of the cache is wasted
        'min_vram_mib': 60000,
        'ram_reserve_gib': 45,
        'ple_shard_name': None,
        'template_family': 'qwen38_fn',
        # 采样按 Qwen3.8-27B 模型卡思考模式默认值：temperature=1.0, top_p=0.95, top_k=20, min_p=0.0。
        'temp': '1.0',
        'top_p': '0.95',
        'top_k': '20',
        'min_p': '0.0',
        'reasoning_effort_default': 'high',
        'effort_prompts': {'xhigh': '用中文思考，尽量深入。', 'high': '用中文思考。', 'medium': '用中文思考，简短些。', 'low': '用中文思考，越短越好。'},
        'mtp_n_max': 3,
        'mtp_p_min': '0.45',
        'files': [
            {
                'role': 'model',
                'repo': '0bserverx/Qwen3.8-27B-Heretic-Abliterated-Uncensored-GGUF',
                'rev': 'ab8d7bd81d03117501e4da60cccdff4c80f0eea0',
                'path': 'RVN-BF16.gguf',
                'size': 53_808_281_888,
                'sha256': '461fa227cb3d0bb49a3e8e45ec2b650f9a2e593c51a92144d5ac819f0ee8f37d',
                'priority': 1,
            },
            {
                'role': 'mmproj',
                'repo': 'unsloth/Qwen3.8-27B-GGUF',
                'rev': '4ca720788d1e01f1bff70c033e0d0028fd02e502',
                'path': 'mmproj-BF16.gguf',
                'size': 931_146_432,
                'sha256': '83ee4f4f205fa514161778c41df1ea14144faa0f713510893b63c2395f5c2d53',
                'priority': 1,
            },
            {
                'role': 'draft',
                'repo': 'unsloth/Qwen3.8-27B-GGUF',
                'rev': '4ca720788d1e01f1bff70c033e0d0028fd02e502',
                'path': 'MTP/mtp-Qwen3.8-27B-Q4_0.gguf',
                'size': 1_369_590_656,
                'sha256': '50d9ce5a6da381bbcfb31061cf73df94a90e6faf8efeddee379a9cb8f1501c6e',
                'priority': 1,
            },
        ],
    },
    'glm53-flash': {
        'slug': 'glm53-flash',
        'base': 'zai-org/GLM-5.3-Flash',
        # Shown by Colab-yoga's model list (exported with the runners).
        'display': {'name': 'GLM-5.3-Flash (320B-A18B)', 'tags': ['320B-A18B MoE', 'GSQ-RCO-Q4', '视觉', '部分专家放内存'], 'note': '最大的一个'},
        'notebook': 'glm5.3-flash-abliterated-g4-colab.ipynb',
        'drive_key': 'glm53_drive_id',
        'env_key': 'GLM53_DRIVE_ID',
        'placeholder': '<YOUR_GLM53_NOTEBOOK_DRIVE_ID>',
        'alias': 'GLM-5.3-Flash-Uncensored-GSQ-RCO-Q4',
        'title': 'GLM-5.3-Flash-Uncensored-GSQ-RCO-Q4 · Colab G4 320B-A18B 混合注意力与消融破限主力服务（已合入 GCSA-AiLab LoRA-v2）',
        'banner': '🔓 GLM-5.3-Flash 320B-A18B GSQ-RCO-Q4（合入 LoRA-v2），满速运行',
        'root_dir': '/content/glm53-flash',
        'ts_hostname': 'glm53-flash-colab',
        # Trained for 1M, but with 81.1 GiB of weights on the card a 500K cache is not expected to fit; never measured.
        'context': 262_144,
        'min_vram_mib': 85000,
        # 预留 65 GiB 给前 19 层（含 16 个 MoE 层共 47.00 GiB）CPU 专家锁页内存 + 16 GiB Prompt Cache；127.66 GiB 单文件直落 /content 本地盘。
        'ram_reserve_gib': 65,
        'ple_shard_name': None,
        'template_family': 'glm5_next',
        # 采样按 zai-org/GLM-5.3-Flash 模型卡 generation_config.json 默认值：temperature=1.0, top_p=0.95；top_k 与 min_p 显式设 0。
        'temp': '1.0',
        'top_p': '0.95',
        'top_k': '0',
        'min_p': '0.0',
        'reasoning_effort_default': 'high',
        'effort_prompts': {'xhigh': '用中文思考，尽量深入。', 'high': '用中文思考。', 'medium': '用中文思考，简短些。', 'low': '用中文思考，越短越好。'},
        'mtp_n_max': None,
        'mtp_p_min': None,
        # 前 19 层（blk.3..18 共 16 个 MoE 层，47.00 GiB）路由专家驻留 176 GiB DDR5 内存；后 26 个 MoE 层（71.07 GiB）+ 非专家层（8.95 GiB）+ mmproj（1.08 GiB）= 81.10 GiB 常驻 G4 96GB 显存。
        'extra_server_flags': ['--n-cpu-moe', '19'],
        'files': [
            {
                'role': 'model',
                'repo': 'GCSA-AiLab/GLM-5.3-Flash-Uncensored-RCO-GSQ-GGUF',
                'rev': '1827843362350fbc87ee6b478d9dd09e33d9fb50',
                'path': 'Q4/GLM-5.3-Flash-Uncensored-GSQ-RCO-Q4.gguf',
                'local_subdir': 'Q4',
                'size': 137_073_273_280,
                'sha256': '49f3ccd0f62b622ff6f66bfe12c79b71787a360c22449594ded0b75c0cf4f3b4',
                'priority': 2,
            },
            {
                'role': 'mmproj',
                'repo': 'unsloth/GLM-5.3-Flash-GGUF',
                'rev': 'a38483c8cd5df544f53d70fb281afe97369d5ab6',
                'path': 'mmproj-BF16.gguf',
                'size': 1_164_010_176,
                'sha256': '82b7adb44411dbb298b1c689567804e5ed0790d80f308ed8b5b6b8ac0527d2ac',
                'priority': 1,
            },
        ],
    },
    'qwen4-35b-a3b': {
        'slug': 'qwen4-35b-a3b',
        'base': 'Qwen/Qwen4-35B-A3B',
        'display': {'name': 'Qwen4-35B-A3B (UD-Q8_K_XL)', 'tags': ['35B-A3B MoE', 'UD-Q8_K_XL', '视觉', '内置 MTP'], 'note': '原生 1M 上下文 · 8-bit 满血'},
        'notebook': 'qwen4-35b-a3b-g4-colab.ipynb',
        'drive_key': 'qwen4_35b_drive_id',
        'env_key': 'QWEN4_35B_DRIVE_ID',
        'placeholder': '<YOUR_QWEN4_35B_NOTEBOOK_DRIVE_ID>',
        'alias': 'Qwen4-35B-A3B-UD-Q8_K_XL',
        'title': 'Qwen4-35B-A3B-UD-Q8_K_XL · Colab G4 混合稀疏长文与视觉服务（Unsloth Dynamic 3.1 8-bit + 内置 BF16 MTP）',
        'banner': '⚡ Qwen4-35B-A3B UD-Q8_K_XL（内置 BF16 MTP），满速运行',
        'root_dir': '/content/qwen4-35b-a3b',
        'ts_hostname': 'qwen4-35b-colab',
        'min_vram_mib': 45000,
        'ram_reserve_gib': 45,
        'ple_shard_name': 'Qwen4-35B-A3B-UD-Q8_K_XL-00002-of-00002.gguf',
        'template_family': 'qwen4',
        'temp': '1.0',
        'top_p': '0.95',
        'top_k': '20',
        'min_p': '0.0',
        'reasoning_effort_default': 'high',
        'effort_prompts': {'xhigh': '用中文思考，尽量深入。', 'high': '用中文思考。', 'medium': '用中文思考，简短些。', 'low': '用中文思考，越短越好。'},
        'mtp_builtin': True,
        'mtp_n_max': 2,
        'mtp_p_min': '0.50',
        'files': [
            {
                'role': 'model',
                'repo': 'unsloth/Qwen4-35B-A3B-GGUF',
                'rev': '3260a77d6f04ad2a5b227b1915b6a1d148140fad',
                'path': 'UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf',
                'local_subdir': 'UD-Q8_K_XL',
                'size': 40_530_169_952,
                'sha256': '30782cc438e6bf541166a1794252426276413fcb038ad1acd742ebc543011ee8',
                'priority': 2,
            },
            {
                'role': 'shard',
                'repo': 'unsloth/Qwen4-35B-A3B-GGUF',
                'rev': '3260a77d6f04ad2a5b227b1915b6a1d148140fad',
                'path': 'UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00002-of-00002.gguf',
                'local_subdir': 'UD-Q8_K_XL',
                'size': 21_760_487_616,
                'sha256': '537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e',
                'priority': 1,
            },
            {
                'role': 'mmproj',
                'repo': 'unsloth/Qwen4-35B-A3B-GGUF',
                'rev': '3260a77d6f04ad2a5b227b1915b6a1d148140fad',
                'path': 'mmproj-BF16.gguf',
                'size': 902_822_144,
                'sha256': 'db3ccef727493272bd338ca87a3e186caaf5fe442118de1c561f7e07ac15a70e',
                'priority': 2,
            },
        ],
    },
    'qwen4-35b-unbound': {
        'slug': 'qwen4-35b-unbound',
        'base': 'Qwen/Qwen4-35B-A3B',
        'display': {'name': 'Qwen4-35B-A3B Unbound v1.4 (Q8_0)', 'tags': ['35B-A3B MoE', 'Q8_0', '视觉', '内置 MTP'], 'note': '无审查微调 · 8-bit'},
        'notebook': 'qwen4-35b-unbound-g4-colab.ipynb',
        'drive_key': 'qwen4_35b_unbound_drive_id',
        'env_key': 'QWEN4_35B_UNBOUND_DRIVE_ID',
        'placeholder': '<YOUR_QWEN4_35B_UNBOUND_NOTEBOOK_DRIVE_ID>',
        'alias': 'Qwen4-35B-A3B-Unbound-v1.4-Q8_0',
        'title': 'Qwen4-35B-A3B-Unbound v1.4 Q8_0 · Colab G4 无审查长文与视觉服务（内置 MTP）',
        'banner': '⚡ Qwen4-35B-A3B Unbound v1.4 Q8_0（内置 MTP），满速运行',
        'root_dir': '/content/qwen4-35b-unbound',
        'ts_hostname': 'qwen4-unbound-colab',
        'min_vram_mib': 45000,
        'ram_reserve_gib': 45,
        'ple_shard_name': 'Qwen4-35B-A3B-Unbound-Q8_0-00002-of-00002.gguf',
        'template_family': 'qwen4',
        # 采样按 Unbound 模型卡（temp 0.7，预设 min-p 0.05），与官方版的 1.0 / 0.0 不同。
        'temp': '0.7',
        'top_p': '0.95',
        'top_k': '20',
        'min_p': '0.05',
        'reasoning_effort_default': 'high',
        'effort_prompts': {'xhigh': '用中文思考，尽量深入。', 'high': '用中文思考。', 'medium': '用中文思考，简短些。', 'low': '用中文思考，越短越好。'},
        'mtp_builtin': True,
        'mtp_n_max': 2,
        'mtp_p_min': '0.50',
        'files': [
            {
                'role': 'model',
                'repo': 'nokeepai/Qwen4-35B-A3B-Unbound-GGUF',
                'rev': '5602bf05badf05ff423cefbda65ce652deeab713',
                'path': 'Q8_0/Qwen4-35B-A3B-Unbound-Q8_0-00001-of-00002.gguf',
                'local_subdir': 'Q8_0',
                'size': 38_232_743_872,
                'sha256': '53474f8016906fdc23895b404e79c3c88e6d64474ec644e033e010d18469517a',
                'priority': 2,
            },
            {
                'role': 'shard',
                'repo': 'nokeepai/Qwen4-35B-A3B-Unbound-GGUF',
                'rev': '5602bf05badf05ff423cefbda65ce652deeab713',
                'path': 'Q8_0/Qwen4-35B-A3B-Unbound-Q8_0-00002-of-00002.gguf',
                'local_subdir': 'Q8_0',
                'size': 21_760_487_616,
                'sha256': '537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e',
                'priority': 1,
            },
            {
                'role': 'mmproj',
                'repo': 'nokeepai/Qwen4-35B-A3B-Unbound-GGUF',
                'rev': '5602bf05badf05ff423cefbda65ce652deeab713',
                'path': 'mmproj-BF16.gguf',
                'size': 902_822_592,
                'sha256': '0b6ddbf8bf4aa1ed9534457cd2cb694b16bea0914410e41c454dc6938018237e',
                'priority': 2,
            },
        ],
    },
}


def load_user_models(path: Path | None = None) -> dict[str, dict]:
    """The models in user_models.json; {} without the file. A slug that MODELS has by now is left to MODELS."""
    path = path or USER_MODELS_FILE
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as err:
        raise SystemExit(f'{path.name} cannot be read ({err}); fix or remove it')
    if not isinstance(data, dict) or not all(isinstance(v, dict) and v.get('files') for v in data.values()):
        raise SystemExit(f'{path.name} must map each slug to a model entry; fix or remove it')
    return {slug: spec for slug, spec in data.items() if slug not in MODELS}


def load_removed_models() -> list[str]:
    """The slugs of MODELS the user took off the list. They are not exported; they still start by slug."""
    path = USER_MODELS_FILE.with_name(REMOVED_MODELS_NAME)
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
    except FileNotFoundError:
        return []
    except (OSError, ValueError) as err:
        raise SystemExit(f'{path.name} cannot be read ({err}); fix or remove it')
    if not isinstance(data, list) or not all(isinstance(slug, str) for slug in data):
        raise SystemExit(f'{path.name} must be a list of model slugs; fix or remove it')
    return [slug for slug in data if slug in MODELS]


def listed_models() -> dict[str, dict]:
    """What this machine lists: MODELS without the removed ones, then the user's own."""
    removed = load_removed_models()
    return {**{slug: spec for slug, spec in MODELS.items() if slug not in removed}, **load_user_models()}


USER_MODELS: dict[str, dict] = load_user_models()
ALL_MODELS: dict[str, dict] = {**ARCHIVED_MODELS, **USER_MODELS, **MODELS}

# effort_prompts 四档文本必须两两不同：llama.cpp 靠渲染差异探测 reasoning_effort_levels，/props 门禁要求报齐四档。
# 只在生成端用、不写进首格 SPEC 的登记项。
_GEN_ONLY_KEYS = ('notebook', 'drive_key', 'env_key', 'placeholder', 'title', 'banner')

def model_provenance_for_spec(spec: dict) -> dict:
    """Return structured, re-downloadable provenance metadata for a model spec."""
    files = spec.get('files') or []
    model_files = [f for f in files if f.get('role') in ('model', 'shard')]
    primary = model_files[0] if model_files else (files[0] if files else {})
    repo = str(primary.get('repo') or '')
    rev = str(primary.get('rev') or '')
    gguf = str(primary.get('path') or '')
    info = {
        'alias': str(spec.get('alias') or ''),
        'slug': str(spec.get('slug') or ''),
        'title': str(spec.get('title') or ''),
        'repo': repo,
        'rev': rev,
        'gguf': gguf,
        'shards': len(model_files),
        'hf_url': f'https://huggingface.co/{repo}' if repo else '',
    }
    return info


def lookup_model_provenance(identifier: str = '', gguf_path: str = '') -> dict | None:
    """Match an alias, slug, or GGUF filename against ALL_MODELS (active + archived)."""
    ident = (identifier or '').strip()
    ident_low = ident.lower()
    gguf_name = Path(gguf_path).name.lower() if (gguf_path or '').strip() else ''

    # 1. Exact alias or slug match (active MODELS first, then ALL_MODELS)
    for pool in (MODELS, ALL_MODELS):
        for slug, spec in pool.items():
            alias = str(spec.get('alias') or '')
            if ident and (ident == alias or ident == slug or ident_low == alias.lower() or ident_low == slug.lower()):
                return model_provenance_for_spec(spec)

    # 2. GGUF filename match
    if gguf_name:
        for pool in (MODELS, ALL_MODELS):
            for spec in pool.values():
                for f in spec.get('files') or []:
                    if f.get('role') in ('model', 'shard') and Path(str(f.get('path') or '')).name.lower() == gguf_name:
                        return model_provenance_for_spec(spec)
    return None


# effort_prompts 四档文本必须两两不同：llama.cpp 靠渲染差异探测 reasoning_effort_levels，/props 门禁要求报齐四档。
# 只在生成端用、不写进首格 SPEC 的登记项。
_GEN_ONLY_KEYS = ('notebook', 'drive_key', 'env_key', 'placeholder', 'title', 'banner', 'display', 'base')


def resolve_webui_system_prompt(config: dict) -> str:
    """The WebUI system prompt as text. `file:<path>` (~ expanded) reads it from that file, so a long
    prompt can live outside .secrets.json; anything else is the prompt itself."""
    raw = (config.get('webui_system_prompt') or '').strip()
    if not raw.lower().startswith('file:'):
        return raw
    path = Path(raw[len('file:'):].strip()).expanduser()
    try:
        return path.read_text(encoding='utf-8').strip()
    except OSError as err:
        raise SystemExit(f'webui_system_prompt: cannot read {path} ({err})')


def service_name(config: dict) -> str:
    """Tailscale Service name (the part after svc:), default 'qwen'.

    It has to be the first label of tailnet_fqdn, which Tailscale derives from the Service name; a mismatch
    would only show up at the end of cell 1 as "Service not active", after the weights were downloaded.
    """
    name = (config.get('service_name') or '').strip() or 'qwen'
    if not re.fullmatch(r'[a-z0-9]([a-z0-9-]*[a-z0-9])?', name):
        raise SystemExit('service_name %r is not a valid Tailscale Service name (lowercase letters, digits, hyphens)' % name)
    fqdn = config.get('tailnet_fqdn') or ''
    if not is_placeholder(fqdn) and fqdn.split('.', 1)[0].lower() != name:
        raise SystemExit('tailnet_fqdn %s must start with the Service name "%s." (service_name in .secrets.json, '
                         'default qwen)' % (fqdn, name))
    return name


def bridge_ip(config: dict) -> str:
    """Tailscale IP of the machine running local_mcp.py, or '' when no local bridge is configured.

    An unset value, a <YOUR_...> placeholder or anything that is not an IPv4 address disables the bridge in
    the generated notebook instead of leaving a broken tunnel thread behind.
    """
    value = (config.get('local_tailscale_ip') or '').strip()
    if is_placeholder(value):
        return ''
    try:
        return str(ipaddress.IPv4Address(value))
    except ValueError:
        return ''


def _lines(text: str) -> list[str]:
    raw = text.strip('\n').split('\n')
    return [line + '\n' for line in raw]


def _ensure_drive_id(spec: dict, config: dict, sanitized: bool) -> str:
    key = spec['drive_key']
    if key not in FIELDS:
        FIELDS[key] = (spec['env_key'], spec['placeholder'])
    val = config.get(key)
    if sanitized or (val and not val.startswith('<YOUR_')):
        return val or spec['placeholder']
    drivefs_db = _drivefs_db()
    if drivefs_db is None or not drivefs_db.exists():
        return spec['placeholder']
    nb_name = spec['notebook']
    for _ in range(15):
        conn = sqlite3.connect(f'file:{drivefs_db.as_posix()}?mode=ro', uri=True)
        cur = conn.cursor()
        cur.execute(
            '''
            SELECT s.cloud_id FROM items i
            JOIN stable_ids s ON i.stable_id = s.stable_id
            JOIN stable_parents sp ON i.stable_id = sp.item_stable_id
            JOIN items p ON sp.parent_stable_id = p.stable_id
            WHERE i.local_title = ? AND p.local_title = 'Colab Notebooks' AND i.trashed = 0
            ''',
            (nb_name,),
        )
        row = cur.fetchone()
        conn.close()
        if row and row[0] and not row[0].startswith('local_'):
            cloud_id = row[0]
            if SECRETS_FILE.exists():
                sec = json.loads(SECRETS_FILE.read_text(encoding='utf-8'))
                sec[key] = cloud_id
                SECRETS_FILE.write_text(json.dumps(sec, indent=2, ensure_ascii=False) + '\n', encoding='utf-8', newline='')
            config[key] = cloud_id
            return cloud_id
        time.sleep(1)
    return spec['placeholder']


_PROD_FORBIDDEN = ('/props', 'sha256', 'spell')
_FOUR_EFFORTS = {'low', 'medium', 'high', 'xhigh'}
_ACTIVE_BUILD_CACHE: contextvars.ContextVar[dict | None] = contextvars.ContextVar(
    '_colab_kernel_build_cache', default=None
)


@contextlib.contextmanager
def _build_cache_scope():
    """Per-run cache for cell-1 sources, AST trees, switch payloads and selftests; cleared on exit."""
    prev = _ACTIVE_BUILD_CACHE.get()
    if prev is not None:
        yield prev
        return
    cache: dict = {'setup': {}, 'switch': {}, 'static_ast': set(), 'selftest': set(), 'prompt': {}}
    token = _ACTIVE_BUILD_CACHE.set(cache)
    try:
        yield cache
    finally:
        _ACTIVE_BUILD_CACHE.reset(token)


def _is_debug_test(test: ast.AST) -> bool:
    return isinstance(test, ast.Name) and test.id == 'DEBUG_VERIFY'


def _assert_prod_startup(src: str, spec: dict | None = None, *, tree: ast.Module | None = None) -> list[str]:
    """DEBUG_VERIFY=False 路径不得出现 /props、sha256、spell 或四档推理请求。spec 的名字是数据，不算在内：模型完全可以叫 spell。"""
    names = [str((spec or {}).get(k) or '') for k in ('banner', 'title', 'alias', 'slug')]
    tree = ast.parse(src) if tree is None else tree
    if not tree.body or not isinstance(tree.body[0], ast.Assign):
        raise RuntimeError('首格第一条语句必须是 DEBUG_VERIFY = False')
    first = tree.body[0]
    if not (
        len(first.targets) == 1
        and isinstance(first.targets[0], ast.Name)
        and first.targets[0].id == 'DEBUG_VERIFY'
        and isinstance(first.value, ast.Constant)
        and first.value.value is False
    ):
        raise RuntimeError('首格 DEBUG_VERIFY 必须默认 False')

    class _V(ast.NodeVisitor):
        def __init__(self):
            self.in_debug = 0
            self.http: list[str] = []

        def visit_If(self, node):
            if _is_debug_test(node.test):
                self.in_debug += 1
                try:
                    for stmt in node.body:
                        self.visit(stmt)
                finally:
                    self.in_debug -= 1
                for stmt in node.orelse:
                    self.visit(stmt)
                return
            self.generic_visit(node)

        def visit_Constant(self, node):
            if self.in_debug or not isinstance(node.value, str):
                return
            text = node.value
            for name in filter(None, names):
                text = text.replace(name, '')
            for bad in _PROD_FORBIDDEN:
                if bad in text:
                    raise RuntimeError('DEBUG_VERIFY=False 路径出现 %s: %s' % (bad, node.value[:160]))
            if node.value.startswith('http') or '/v1/' in node.value:
                self.http.append(node.value)

        def visit_Call(self, node):
            # SPEC 和 WebUI 设置也是数据。
            if ast.unparse(node.func) == 'json.loads' and all(isinstance(a, ast.Constant) for a in node.args):
                return
            self.generic_visit(node)

        def visit_Attribute(self, node):
            if not self.in_debug and node.attr in ('sha256', 'spell'):
                raise RuntimeError('DEBUG_VERIFY=False 路径出现 .%s' % node.attr)
            self.generic_visit(node)

        def visit_For(self, node):
            if not self.in_debug and isinstance(node.iter, (ast.Tuple, ast.List, ast.Set)):
                vals = [e.value for e in node.iter.elts if isinstance(e, ast.Constant) and isinstance(e.value, str)]
                if _FOUR_EFFORTS.issubset(vals):
                    blob = ast.dump(node)
                    if 'completions' in blob or 'chat' in blob:
                        raise RuntimeError('DEBUG_VERIFY=False 路径出现四档推理请求')
            self.generic_visit(node)

    checker = _V()
    checker.visit(tree)
    completions = [u for u in checker.http if 'chat/completions' in u]
    if completions != ['http://127.0.0.1:%d/v1/chat/completions']:
        raise RuntimeError('生产路径推理 URL 应只有一次预热，实际 %s' % completions)
    return checker.http


def _selftest_boot_fp(src: str, *, tree: ast.Module | None = None) -> None:
    tree = ast.parse(src) if tree is None else tree
    chunks = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in ('_fp_args', '_boot_fp'):
            seg = ast.get_source_segment(src, node)
            if not seg:
                raise RuntimeError('无法提取 %s' % node.name)
            chunks.append(seg)
    if len(chunks) != 2:
        raise RuntimeError('首格缺少 _fp_args/_boot_fp')
    cache = _ACTIVE_BUILD_CACHE.get()
    cache_key = tuple(chunks)
    if cache is not None and cache_key in cache['selftest']:
        return
    ns: dict = {}
    exec('import hashlib\nfrom pathlib import Path\n' + '\n\n'.join(chunks), ns)
    args = ['-m', 'model.gguf', '--temp', '0.8', '--cache-ram', '100', '--port', '8081']
    base = ns['_boot_fp'](args, 'TMPL', 'UI')
    other_cache = ns['_boot_fp'](['-m', 'model.gguf', '--temp', '0.8', '--cache-ram', '99999', '--port', '8081'], 'TMPL', 'UI')
    other_tmpl = ns['_boot_fp'](args, 'TMPL2', 'UI')
    with_bin = ns['_boot_fp'](['/opt/llama-server', *args], 'TMPL', 'UI')
    if not (base == other_cache == with_bin and base != other_tmpl):
        raise RuntimeError('启动指纹不符合预期: %s %s %s %s' % (base, other_cache, other_tmpl, with_bin))
    sample_ui = 'U' * 2000
    sample_tmpl = 'T' * 8000
    t0 = time.perf_counter()
    for _ in range(200):
        ns['_boot_fp'](args, sample_tmpl, sample_ui)
    elapsed_ms = (time.perf_counter() - t0) / 200 * 1000
    if elapsed_ms > 5:
        raise RuntimeError('启动指纹过慢: %.2fms' % elapsed_ms)
    if cache is not None:
        cache['selftest'].add(cache_key)
    print('boot fingerprint %.3f ms (sha1, cache-ram ignored)' % elapsed_ms)


def _config_setup_key(config: dict, cache: dict) -> tuple[str, str, str, str, str, str, str]:
    raw_prompt = (config.get('webui_system_prompt') or '').strip()
    if raw_prompt in cache['prompt']:
        system_prompt = cache['prompt'][raw_prompt]
    else:
        system_prompt = resolve_webui_system_prompt(config)
        cache['prompt'][raw_prompt] = system_prompt
    return (
        config['tailnet_fqdn'],
        config['api_key'],
        config['ts_client_id'],
        config['ts_client_secret'],
        bridge_ip(config),
        service_name(config),
        system_prompt,
    )


def _build_setup_entry(spec: dict, config: dict) -> dict:
    with _build_cache_scope() as cache:
        cfg_vals = _config_setup_key(config, cache)
        spec_key = json.dumps(spec, sort_keys=True, ensure_ascii=False)
        cache_key = (spec_key, cfg_vals)
        hit = cache['setup'].get(cache_key)
        if hit is not None:
            return hit
        fqdn, api_key, ts_id, ts_secret, mcp_ip, svc_name, system_prompt = cfg_vals

        # b12973 WebUI（tools/ui）采样键是顶层蛇形，不是嵌套的 samplers 对象：
        # repeat_penalty / repeat_last_n / presence_penalty / frequency_penalty /
        # dry_multiplier / dry_base / dry_allowed_length / dry_penalty_last_n，另加采样链顺序键 samplers。
        # --ui-config-file 只在浏览器第一次访问（localStorage 还没有配置）时写入；
        # 之后 localStorage 的 userOverrides 会盖过服务端 CLI。采样项留空时请求不带这些字段，由 llama-server CLI 决定。
        # 这里不把采样数值写进 ui 配置，只由 CLI 决定；浏览器里存过采样覆盖或旧系统提示时，
        # 要在 WebUI 点 Reset to Default，或清掉该站点的 llama.cpp 配置 localStorage，否则请求体仍会覆盖 CLI。
        ui_cfg_dict = {
            'showMessageStats': True,
            'enableContinueGeneration': True,
            'pasteLongTextToFileLen': 50000,
            'excludeReasoningFromContext': True,
            'renderThinkingAsMarkdown': True,
            'renderUserContentAsMarkdown': True,
            'titleGenerationUseLLM': False,
            'titleGenerationUseFirstLine': True,
        }
        if system_prompt:
            ui_cfg_dict = {'systemMessage': system_prompt, 'showSystemMessage': True, **ui_cfg_dict}
        if mcp_ip:  # /props exposes these defaults; configure Authorization only in the client's private settings
            ui_cfg_dict['mcpServers'] = json.dumps(
                [
                    {
                        'id': 'local_mcp',
                        'name': 'local_mcp',
                        'displayName': 'local_mcp',
                        'url': f'http://127.0.0.1:{LOCAL_MCP_PORT}/mcp',
                        'enabled': True,
                        'useProxy': True,
                    }
                ],
                ensure_ascii=False,
            )

        runtime_spec = {k: v for k, v in json.loads(json.dumps(spec)).items() if k not in _GEN_ONLY_KEYS}
        for item in runtime_spec['files']:
            item.pop('sha256', None)  # 启动不再哈希；登记表里的摘要留在 MODELS，不写进首格
        spec_json = json.dumps(runtime_spec, ensure_ascii=False, indent=2)
        ui_cfg_json = json.dumps(ui_cfg_dict, ensure_ascii=False, indent=2)
        return _finalize_setup_entry(cache, cache_key, spec, fqdn, api_key, ts_id, ts_secret, mcp_ip, svc_name, spec_json, ui_cfg_json)


def _finalize_setup_entry(
    cache: dict,
    cache_key: tuple,
    spec: dict,
    fqdn: str,
    api_key: str,
    ts_id: str,
    ts_secret: str,
    mcp_ip: str,
    svc_name: str,
    spec_json: str,
    ui_cfg_json: str,
) -> dict:
    engine_kind = spec.get('engine', 'llamacpp')
    if engine_kind == 'strata':
        engine_setup_code = f"""STRATA_TAG = {STRATA_TAG!r}
STRATA_ENGINE_RELEASE = {STRATA_ENGINE_RELEASE!r}
STRATA_CGROUP_PATCH_ID = {STRATA_CGROUP_PATCH_ID!r}
STRATA_CONTROL_URL = {STRATA_CONTROL_URL!r}
STRATA_ENGINE_CUDA13_URL = {STRATA_ENGINE_CUDA13_URL!r}
STRATA_ENGINE_CUDA12_URL = {STRATA_ENGINE_CUDA12_URL!r}
STRATA_DFLASH2_URL = {STRATA_DFLASH2_URL!r}
STRATA_DIST = Path('/content/strata-dist')
STRATA_CFG = ROOT / 'strata-config.json'
PACK_DIR = ROOT / 'pack'

def _unescape_mountinfo(text):
    out = []
    i = 0
    while i < len(text):
        if (text[i] == '\\\\' and i + 3 < len(text)
                and all('0' <= ch <= '7' for ch in text[i + 1:i + 4])):
            out.append(chr(int(text[i + 1:i + 4], 8)))
            i += 4
        else:
            out.append(text[i])
            i += 1
    return ''.join(out)

def _has_colab_cgroup_escape(self_cgroup='/proc/self/cgroup', mountinfo='/proc/self/mountinfo', cgroup_root='/sys/fs/cgroup'):
    cg_path = Path(self_cgroup)
    mi_path = Path(mountinfo)
    if not cg_path.is_file() or not mi_path.is_file():
        return False
    cg_rel = ''
    for line in cg_path.read_text(encoding='utf-8', errors='ignore').splitlines():
        if line.startswith('0::/'):
            cg_rel = line[3:]
            break
    if not cg_rel:
        return False
    parts = [p for p in cg_rel.split('/') if p]
    if '..' not in parts:
        return False
    def _clean_sub(sub):
        segs = [s for s in sub.split('/') if s]
        return not any(s in ('.', '..') for s in segs)
    best = None
    for line in mi_path.read_text(encoding='utf-8', errors='ignore').splitlines():
        if ' - ' not in line:
            continue
        left, right = line.split(' - ', 1)
        rf = right.split()
        lf = left.split()
        if not rf or rf[0] != 'cgroup2' or len(lf) < 5:
            continue
        mroot = _unescape_mountinfo(lf[3]).rstrip('/') or '/'
        mpoint = _unescape_mountinfo(lf[4])
        if mroot == '/':
            continue
        if cg_rel == mroot:
            sub = ''
        elif cg_rel.startswith(mroot + '/'):
            sub = cg_rel[len(mroot) + 1:]
        else:
            continue
        if not _clean_sub(sub) or not Path(mpoint).is_dir():
            continue
        if best is None or len(mroot) > best[0]:
            best = (len(mroot), mpoint)
    return best is not None

def _strata_paths():
    srv_py = next((STRATA_DIST / 'control').rglob('serve/server.py'), None)
    if srv_py is None:
        return None
    ctrl_root = srv_py.parent.parent
    py_exe = next((p for p in ctrl_root.rglob('python3') if p.is_file() and 'bin' in p.parts), None)
    eng_exe = next((p for p in (STRATA_DIST / 'engine').rglob('strata') if p.is_file() and os.access(p, os.X_OK)), None)
    vis_exe = next((p for p in (STRATA_DIST / 'engine').rglob('strata-vision') if p.is_file() and os.access(p, os.X_OK)), None)
    df2_pack = next((STRATA_DIST / 'drafters').glob('*.pack'), None)
    if not (py_exe and eng_exe):
        return None
    return {{'ctrl': ctrl_root, 'py': py_exe, 'server_py': srv_py, 'exe': eng_exe, 'vision': vis_exe, 'dflash2': df2_pack}}

def _driver_ge(min_major, min_minor):
    raw = subprocess.getoutput('nvidia-smi --query-gpu=driver_version --format=csv,noheader').strip().splitlines()
    if not raw:
        return False
    parts = [int(x) for x in raw[0].strip().split('.')[:2] if x.isdigit()]
    return len(parts) >= 2 and (parts[0], parts[1]) >= (min_major, min_minor)

def _strata_cgroup_patch_source(src):
    old_inc = '#include "strata/core/conversation_memory.hpp"'
    new_inc = '#include <algorithm>\\n#include "strata/core/conversation_memory.hpp"'
    old_blk = (
        '        auto path = (root / line.substr(4)).lexically_normal();\\n'
        '        if (path.string().rfind(root.string(), 0) != 0) {{ m.why = "the process\\'s cgroup path leaves the cgroup mount"; return false; }}\\n'
        '        // #5196: a process whose "0::" path is not in this mount (a container without a cgroup namespace of its own: its\\n'
        '        // /proc/self/cgroup names the host\\'s path, while /sys/fs/cgroup is its own group) - the mount\\'s root is that group.\\n'
        '        // On a real v2 host the root has no memory.max and imposes nothing, so MemAvailable alone applies then.\\n'
        '        if (!std::filesystem::is_directory(path)) path = root;\\n'
        '        v2 = true;\\n'
        '        while (path.string().rfind(root.string(), 0) == 0) {{'
    )
    new_blk = (
        '        auto _cg_unescape = [](const std::string& s) {{\\n'
        '            std::string o;\\n'
        '            for (size_t i = 0; i < s.size(); ++i) {{\\n'
        '                if (s[i] == \\'\\\\\\\\\\' && i + 3 < s.size() && s[i+1] >= \\'0\\' && s[i+1] <= \\'7\\' && s[i+2] >= \\'0\\' && s[i+2] <= \\'7\\' && s[i+3] >= \\'0\\' && s[i+3] <= \\'7\\') {{\\n'
        '                    o.push_back(static_cast<char>((s[i+1]-\\'0\\')*64 + (s[i+2]-\\'0\\')*8 + (s[i+3]-\\'0\\'))); i += 3;\\n'
        '                }} else o.push_back(s[i]);\\n'
        '            }}\\n'
        '            return o;\\n'
        '        }};\\n'
        '        auto _cg_within = [](const std::filesystem::path& p, const std::filesystem::path& r) {{\\n'
        '            std::string ps = p.generic_string(), rs = r.generic_string();\\n'
        '            while (ps.size() > 1 && ps.back() == \\'/\\') ps.pop_back();\\n'
        '            while (rs.size() > 1 && rs.back() == \\'/\\') rs.pop_back();\\n'
        '            return ps == rs || (!rs.empty() && ps.size() > rs.size() && ps.compare(0, rs.size(), rs) == 0 && (rs == "/" || ps[rs.size()] == \\'/\\'));\\n'
        '        }};\\n'
        '        std::filesystem::path walk_root = root;\\n'
        '        const std::string cg_rel = line.substr(3);\\n'
        '        auto path = (root / line.substr(4)).lexically_normal();\\n'
        '        if (!_cg_within(path, root)) {{\\n'
        '            std::ifstream mountinfo(std::filesystem::path(self_cgroup).parent_path() / "mountinfo");\\n'
        '            std::string mline; size_t best_len = 0; bool matched_mount = false;\\n'
        '            while (std::getline(mountinfo, mline)) {{\\n'
        '                const size_t sep = mline.find(" - ");\\n'
        '                if (sep == std::string::npos) continue;\\n'
        '                std::istringstream fsf(mline.substr(sep + 3)); std::string fstype;\\n'
        '                if (!(fsf >> fstype) || fstype != "cgroup2") continue;\\n'
        '                std::istringstream lf(mline.substr(0, sep));\\n'
        '                std::string mid, pid, majmin, rmr, rmp;\\n'
        '                if (!(lf >> mid >> pid >> majmin >> rmr >> rmp)) continue;\\n'
        '                std::string mroot = _cg_unescape(rmr), mpoint = _cg_unescape(rmp);\\n'
        '                while (mroot.size() > 1 && mroot.back() == \\'/\\') mroot.pop_back();\\n'
        '                if (mroot.empty() || mroot == "/") continue;\\n'
        '                std::string sub;\\n'
        '                if (cg_rel == mroot) sub = "";\\n'
        '                else if (cg_rel.size() > mroot.size() && cg_rel.compare(0, mroot.size(), mroot) == 0 && cg_rel[mroot.size()] == \\'/\\') sub = cg_rel.substr(mroot.size() + 1);\\n'
        '                else continue;\\n'
        '                bool clean = true; std::istringstream sp(sub);\\n'
        '                for (std::string seg; std::getline(sp, seg, \\'/\\');) if (seg == "." || seg == "..") {{ clean = false; break; }}\\n'
        '                if (!clean || mroot.size() <= best_len) continue;\\n'
        '                std::error_code ec; const std::filesystem::path mp(mpoint);\\n'
        '                if (!std::filesystem::is_directory(mp, ec)) continue;\\n'
        '                best_len = mroot.size(); matched_mount = true; walk_root = mp;\\n'
        '                path = sub.empty() ? mp : (mp / sub);\\n'
        '            }}\\n'
        '            if (!matched_mount) {{ m.why = "the process\\'s cgroup path leaves the cgroup mount"; return false; }}\\n'
        '        }}\\n'
        '        if (!std::filesystem::is_directory(path)) path = walk_root;\\n'
        '        v2 = true;\\n'
        '        while (_cg_within(path, walk_root)) {{'
    )
    if old_blk not in src:
        raise RuntimeError('Strata expert_source.cpp cgroup patch anchor not found')
    patched = src.replace(old_blk, new_blk, 1)
    idx = patched.find('std::filesystem::path walk_root = root;')
    end = patched.find('if (!v2 && !v1_path.empty())', idx)
    seg = patched[idx:end].replace('if (path == root) break;', 'if (path == walk_root || path.parent_path() == path) break;')
    patched = patched[:idx] + seg + patched[end:]
    if old_inc in patched and '#include <algorithm>' not in patched:
        patched = patched.replace(old_inc, new_inc, 1)
    return patched

def _ensure_strata_cgroup_patch():
    if '--resident-budget-gib' not in (SPEC.get('strata_args') or []):
        return
    if not _has_colab_cgroup_escape():
        return
    stamp = STRATA_DIST / 'engine' / '.cgroup-patch'
    sp = _strata_paths()
    if sp is None:
        return
    if stamp.exists() and stamp.read_text(encoding='utf-8').strip() == STRATA_CGROUP_PATCH_ID:
        return
    build_root = Path('/tmp/strata-cgroup-build')
    try:
        raw_cap = subprocess.getoutput('nvidia-smi --query-gpu=compute_cap --format=csv,noheader').strip().splitlines()
        sm = raw_cap[0].strip().replace('.', '') if raw_cap and raw_cap[0].strip().replace('.', '').isdigit() else '89'
        if shutil.which('ninja') is None:
            sh('apt-get update -qq && apt-get install -y -qq ninja-build')
        shutil.rmtree(build_root, ignore_errors=True)
        src_dir = build_root / 'src'
        bld_dir = build_root / 'build'
        print(f'[并行任务] 检测到 Colab cgroup2 挂载偏移，源码补丁编译 Strata (sm_{{sm}}) ...', flush=True)
        sh(f'git clone --depth 1 --branch "{{STRATA_ENGINE_RELEASE}}" https://github.com/Niko1221/Strata.git "{{src_dir}}"')
        exp_cpp = src_dir / 'engine' / 'src' / 'core' / 'expert_source.cpp'
        exp_cpp.write_text(_strata_cgroup_patch_source(exp_cpp.read_text(encoding='utf-8')), encoding='utf-8')
        cpus = os.cpu_count() or 4
        jobs = max(1, min(cpus, max(4, cpus - 8)))
        sh(f'cmake -G Ninja -S "{{src_dir / "engine"}}" -B "{{bld_dir}}" '
           f'-DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=OFF '
           f'-DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_PORTABLE=ON -DSTRATA_Q6K_EXPERTS=ON '
           f'-DSTRATA_BUILD_HY4_FLASH=OFF -DCMAKE_CUDA_ARCHITECTURES={{sm}}-real && '
           f'cmake --build "{{bld_dir}}" --target strata -j {{jobs}}')
        built = bld_dir / 'strata'
        if not built.is_file():
            raise RuntimeError('Strata cgroup 补丁编译后缺少 strata 二进制')
        tmp_dst = sp['exe'].with_suffix('.cgroup-tmp')
        shutil.copy2(built, tmp_dst)
        tmp_dst.chmod(0o755)
        os.replace(tmp_dst, sp['exe'])
        stamp.write_text(STRATA_CGROUP_PATCH_ID, encoding='utf-8')
        print(f'[并行任务] Strata cgroup 补丁就绪 ({{STRATA_CGROUP_PATCH_ID}}, sm_{{sm}})', flush=True)
    except Exception as exc:
        print(f'[并行任务] ⚠️ Strata cgroup 补丁编译失败，保留官方二进制且不启用 --ple-io anon: {{exc}}', flush=True)
    finally:
        shutil.rmtree(build_root, ignore_errors=True)

def prepare_strata():
    tag_stamp = STRATA_DIST / '.strata-tag'
    if (STRATA_DIST.exists() and tag_stamp.exists()
            and tag_stamp.read_text(encoding='utf-8').strip() == STRATA_TAG
            and _strata_paths() is not None):
        if SPEC.get('strata_drafter') == 'dflash2' and _strata_paths().get('dflash2') is None:
            (STRATA_DIST / 'drafters').mkdir(parents=True, exist_ok=True)
            sh(f'curl -fsSL "{{STRATA_DFLASH2_URL}}" -o "{{STRATA_DIST / "drafters" / Path(STRATA_DFLASH2_URL).name}}"')
    else:
        shutil.rmtree(STRATA_DIST, ignore_errors=True)
        for sub in ('control', 'engine', 'drafters'):
            (STRATA_DIST / sub).mkdir(parents=True, exist_ok=True)
        use_cu13 = _driver_ge(580, 65)
        eng_url = STRATA_ENGINE_CUDA13_URL if use_cu13 else STRATA_ENGINE_CUDA12_URL
        print(f'[并行任务] 下载并解压 Strata {{STRATA_TAG}} ({{"CUDA 13" if use_cu13 else "CUDA 12.8"}}) ...', flush=True)
        sh(f'curl -fsSL "{{STRATA_CONTROL_URL}}" | tar -xz -C "{{STRATA_DIST / "control"}}" && '
           f'curl -fsSL "{{eng_url}}" | tar -xz -C "{{STRATA_DIST / "engine"}}"')
        if SPEC.get('strata_drafter') == 'dflash2':
            sh(f'curl -fsSL "{{STRATA_DFLASH2_URL}}" -o "{{STRATA_DIST / "drafters" / Path(STRATA_DFLASH2_URL).name}}"')
        if _strata_paths() is None:
            raise RuntimeError('Strata 预编译包解压后缺少控制端或引擎可执行文件')
        tag_stamp.write_text(STRATA_TAG, encoding='utf-8')
        print(f'[并行任务] Strata {{STRATA_TAG}} 就绪', flush=True)
    _ensure_strata_cgroup_patch()
"""
        bg_submit_code = "fut_engine = bg_executor.submit(prepare_strata)"
        boot_engine_code = f"""def _fp_args(args):
    # 指纹跳过二进制路径和 --cache-ram（只改缓存上限不重启）。
    out = []
    i = 1 if args and Path(args[0]).name in ('llama-server', 'python3', 'python') else 0
    while i < len(args):
        a = args[i]
        if not a:
            i += 1
            continue
        if a == '--cache-ram':
            i += 2
            continue
        out.append(a)
        i += 1
    return out

def _boot_fp(args, tmpl, ui):
    blob = chr(0).join(_fp_args(args)) + chr(0) + tmpl + chr(0) + ui
    return hashlib.sha1(blob.encode()).hexdigest()

fut_engine.result()
_sp = _strata_paths()
if _sp is None:
    raise RuntimeError('Strata 预编译包未就绪')

if not (PACK_DIR / 'index.txt').exists():
    print(f'生成 Strata 兼容稠密包 (--compat-bf16) → {{PACK_DIR}} ...', flush=True)
    subprocess.run([str(_sp['py']), str(_sp['ctrl'] / 'tools' / 'iq_pack.py'),
                    '--gguf', str(MODEL), '--out', str(PACK_DIR), '--compat-bf16'], check=True)
_strata_tmpl_path = PACK_DIR / 'tokenizer' / 'chat_template.jinja'
_strata_tmpl_path.parent.mkdir(parents=True, exist_ok=True)
_strata_tmpl_path.write_text(tmpl_str, encoding='utf-8', newline='')

_eng_libdirs = {{str(_sp['exe'].parent)}}
for _so in (STRATA_DIST / 'engine').rglob('*.so*'):
    if _so.is_file():
        _eng_libdirs.add(str(_so.parent))
_strata_ld = ':'.join(sorted(_eng_libdirs))
_strata_env = dict(SPEC.get('strata_env') or {{}})
_strata_env['LD_LIBRARY_PATH'] = _strata_ld + (':' + os.environ['LD_LIBRARY_PATH'] if os.environ.get('LD_LIBRARY_PATH') else '')

_strata_args = [
    '--pack', str(PACK_DIR),
    '--native', str(MODEL),
    '--expert-profile', str(_sp['ctrl'] / 'data' / 'expert-profile.bin'),
    '--max-context', str(TOTAL_CONTEXT_TOKENS),
    *list(SPEC.get('strata_args') or ['--expert-cache', 'auto', '--prefill', 'auto', '--kv', 'int8']),
]
_cgroup_patch_stamp = STRATA_DIST / 'engine' / '.cgroup-patch'
if (_has_colab_cgroup_escape()
        and '--resident-budget-gib' in _strata_args
        and '--ple-io' not in _strata_args
        and _cgroup_patch_stamp.exists()
        and _cgroup_patch_stamp.read_text(encoding='utf-8').strip() == STRATA_CGROUP_PATCH_ID):
    # 仅在 Colab cgroup 补丁确认生效后把 PLE 放入匿名内存；未打补丁时绝不单独启用。
    _strata_args += ['--ple-io', 'anon']
_drafter_mode = SPEC.get('strata_drafter') or 'off'
if _drafter_mode == 'dflash2' and _sp.get('dflash2') is not None:
    _df2_spec, _df2_conf = ('8', '0.55') if gpu_mib >= 48000 else ('6', '0.35')
    _strata_args += [
        '--draft', 'dflash2',
        '--draft-model', str(_sp['dflash2']),
        '--draft-fallback', 'none',
        '--mtp-draft-vocab', str(_sp['ctrl'] / 'data' / 'draft_vocab.bin'),
        '--spec', _df2_spec,
        '--draft-conf', _df2_conf,
    ]
else:
    _drafter_mode = 'off'

_strata_effort = SPEC.get('strata_reasoning_effort') or SPEC.get('reasoning_effort_default') or 'high'
if _strata_effort == 'xhigh':
    _strata_effort = 'high'

_strata_cfg_data = {{
    'exe': str(_sp['exe']),
    'args': _strata_args,
    'env': _strata_env,
    'cwd': str(ROOT),
    'tokenizer': str(PACK_DIR / 'tokenizer'),
    'model_name': MODEL_ALIAS,
    'log': str(ROOT / 'strata-engine.log'),
    'host': '127.0.0.1',
    'port': PORT,
    'effort_position': 'start',
    'reasoning_effort': _strata_effort,
    'drafting': _drafter_mode,
    'sampling': {{
        'temperature': float(SPEC['temp']),
        'top_p': float(SPEC['top_p']),
        'top_k': int(SPEC['top_k']),
        'min_p': float(SPEC['min_p']),
    }},
    'allowed_hosts': [SERVICE_FQDN] if SERVICE_FQDN else [],
    'trusted_origins': [f'http://{{SERVICE_FQDN}}:443', f'https://{{SERVICE_FQDN}}', f'http://{{SERVICE_FQDN}}'] if SERVICE_FQDN else [],
}}
if _drafter_mode == 'dflash2' and _sp.get('dflash2') is not None:
    _strata_cfg_data['draft_model'] = str(_sp['dflash2'])
if MMPROJ and MMPROJ.exists() and _sp.get('vision') is not None:
    if '--vision' not in _strata_args:
        _strata_args += ['--vision', '--vram-reserve-mib', '700']
    _strata_cfg_data['vision'] = {{
        'exe': str(_sp['vision']),
        'mmproj': str(MMPROJ),
        'model': str(MODEL),
        'gpu': True,
        'elastic': True,
    }}
if LOCAL_MCP_IP:
    _mcp_tok = os.environ.get('LOCAL_MCP_TOKEN', '').strip()
    if not _mcp_tok and Path('/content/.local_mcp_token').exists():
        _mcp_tok = Path('/content/.local_mcp_token').read_text(encoding='utf-8').strip()
    _mcp_entry = {{'url': f'http://127.0.0.1:{LOCAL_MCP_PORT}/mcp'}}
    if _mcp_tok:
        _mcp_entry['headers'] = {{'Authorization': 'Bearer ' + _mcp_tok}}
    _strata_cfg_data['mcp_servers'] = {{'local_mcp': _mcp_entry}}

_old_cfg_text = STRATA_CFG.read_text(encoding='utf-8') if STRATA_CFG.exists() else ''
_new_cfg_text = json.dumps(_strata_cfg_data, ensure_ascii=False, indent=2) + '\\n'
STRATA_CFG.write_text(_new_cfg_text, encoding='utf-8', newline='')
STRATA_CFG.chmod(0o600)

server_args = [
    '-u', str(_sp['server_py']),
    '--engine', 'strata',
    '--config', str(STRATA_CFG),
    '--host', '127.0.0.1',
    '--port', str(PORT),
    '--no-api-key',
]
expected_fp = _boot_fp(server_args, tmpl_str, _new_cfg_text)

def configured_server():
    if not health():
        return False
    _pid, args = _server_proc()
    if not args or _boot_fp(args, old_tmpl_on_disk, _old_cfg_text) != expected_fp:
        return False
    return True

server_just_started = False
if health() and not configured_server():
    print('检测到旧配置或不同模型服务：重启 Strata 服务 ...', flush=True)
    _stop_llama_servers()

if configured_server():
    print(f'模型已在运行：{{MODEL_ALIAS}} (Strata / {{SLOT_CONTEXT_TOKENS}} 上下文)', flush=True)
else:
    _stop_llama_servers()
    env = os.environ.copy()
    env['PYTHONIOENCODING'] = 'utf-8'
    env['LD_LIBRARY_PATH'] = _strata_env['LD_LIBRARY_PATH']
    cmd = [str(_sp['py']), *server_args]
    log = (ROOT / 'server.log').open('a', encoding='utf-8', newline='')
    log.write(chr(10) + '=== START STRATA %s ===' % time.strftime('%Y-%m-%d %H:%M:%S') + chr(10))
    log.flush()
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, stdin=subprocess.DEVNULL, start_new_session=True)
    Path(LLM_PGID_FILE).write_text(str(os.getpgid(proc.pid)), encoding='utf-8')
    qwen_server = proc
    t0 = time.monotonic()
    if os.environ.get('LAUNCH_DETACHED') == '1':
        print('LAUNCH_DETACHED: strata pid %s' % proc.pid, flush=True)
        server_just_started = True
    else:
        print(f'加载 {{MODEL_ALIAS}} 到 GPU (Strata) ...', flush=True)
        while time.monotonic() - t0 < 900:
            if proc.poll() is not None:
                raise RuntimeError((ROOT / 'server.log').read_text(errors='replace')[-3500:])
            if health():
                break
            time.sleep(2 if DEBUG_VERIFY else 0.1)
        else:
            _stop_llama_servers()
            raise RuntimeError(f'模型加载超时，请查看 {{ROOT}}/server.log')
        server_just_started = True
"""
        debug_props_check = """        st_now = requests.get('http://127.0.0.1:%d/v1/status' % PORT, headers=AUTH, timeout=10).json()
        if not st_now.get('loaded') or st_now.get('model') != MODEL_ALIAS:
            _stop_llama_servers()
            raise RuntimeError(f'Strata 就绪核验失败: {st_now}')
        print('Strata 门禁通过：', st_now.get('model'), '| context:', st_now.get('context'), flush=True)"""
    else:
        engine_setup_code = """def prepare_llama_cpp():
    tag_stamp = DIST / '.cpp-tag'
    if (next(DIST.rglob('llama-server'), None) is not None
            and tag_stamp.exists() and tag_stamp.read_text(encoding='utf-8').strip() == CPP_TAG):
        return
    shutil.rmtree(DIST, ignore_errors=True)
    DIST.mkdir(parents=True, exist_ok=True)
    print(f'[并行任务] 下载并解压 llama.cpp {CPP_TAG} (CUDA 12.8) ...', flush=True)
    sh(f'cd {DIST} && '
       f'curl -fsSL -O {CPP_URL}/llama-{CPP_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz && '
       f'curl -fsSL -O {CPP_URL}/cudart-llama-{CPP_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz && '
       f'tar -xzf llama-{CPP_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz && '
       f'tar -xzf cudart-llama-{CPP_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz && '
       f'rm -f *.tar.gz')
    tag_stamp.write_text(CPP_TAG, encoding='utf-8')
    print(f'[并行任务] llama.cpp {CPP_TAG} 就绪', flush=True)
"""
        bg_submit_code = "fut_engine = bg_executor.submit(prepare_llama_cpp)"
        boot_engine_code = f"""def _fp_args(args):
    # 指纹跳过二进制路径和 --cache-ram（只改缓存上限不重启）。
    out = []
    i = 1 if args and Path(args[0]).name == 'llama-server' else 0
    while i < len(args):
        a = args[i]
        if not a:
            i += 1
            continue
        if a == '--cache-ram':
            i += 2
            continue
        out.append(a)
        i += 1
    return out

def _boot_fp(args, tmpl, ui):
    blob = chr(0).join(_fp_args(args)) + chr(0) + tmpl + chr(0) + ui
    return hashlib.sha1(blob.encode()).hexdigest()

load_flags = ['--lazy-mode', 'off'] if ple_in_tmpfs else ['-lm', 'none', '--lazy-mode', 'off']
server_args = ['-m', str(MODEL)]
if MMPROJ:
    server_args += ['--mmproj', str(MMPROJ)]
if SPEC.get('mtp_n_max') and (DRAFT or SPEC.get('mtp_builtin')):
    if DRAFT:
        server_args += ['--model-draft', str(DRAFT)]
    server_args += ['--spec-type', 'draft-mtp', '--spec-draft-n-max', str(SPEC['mtp_n_max'])]
    if SPEC.get('mtp_p_min') is not None:
        server_args += ['--spec-draft-p-min', str(SPEC['mtp_p_min'])]
if LORA:
    server_args += ['--lora', str(LORA)]
if SPEC.get('extra_server_flags'):
    server_args += list(SPEC['extra_server_flags'])
server_args += [
    '--slot-save-path', str(SLOT_SAVE_DIR),
    '--device', 'CUDA0',
    '-ngl', '99',
    *load_flags,
    '--cache-ram', str(PROMPT_CACHE_MIB),
    '-c', str(TOTAL_CONTEXT_TOKENS),
    '--parallel', str(PARALLEL_SLOTS),
    '--host', '127.0.0.1',
    '--port', str(PORT),
    '--alias', MODEL_ALIAS,
    '--jinja',
    '--chat-template-file', str(CHAT_TMPL),
    '--ui-config-file', str(UI_CFG),
    '--ui-mcp-proxy',
    # 开了 MCP 代理，llama-server 默认只认 localhost，经 Tailscale 来的请求全被 403；按 Host 精确比对（含端口），所以逐个列出。
    *(['--cors-origins', ','.join((f'http://{{SERVICE_FQDN}}:443', f'https://{{SERVICE_FQDN}}'))] if SERVICE_FQDN else []),
    '--reasoning', 'auto' if SPEC.get('template_family') == 'generic' else 'on',
]
if LOCAL_MCP_IP:
    server_args += ['--ui-mcp-proxy-allow-private-urls']
if SPEC.get('reasoning_effort_default'):
    server_args += ['--reasoning-effort', SPEC['reasoning_effort_default']]
server_args += [
    '--temp', SPEC['temp'],
    '--top-p', SPEC['top_p'],
    '--top-k', SPEC['top_k'],
    '--min-p', SPEC['min_p'],
    *SPEC.get('penalty_args', []),
    '--flash-attn', 'on',
    '--cache-type-k', 'q8_0',
    '--cache-type-v', 'q8_0',
    '--batch-size', '4096',
    '--ubatch-size', str(UBATCH_SIZE),
    '--predict', str(MAX_OUTPUT_TOKENS),
]
expected_fp = _boot_fp(server_args, tmpl_str, new_ui_text)

def configured_server():
    # 已在跑且启动指纹一致就跳过重启。指纹 = sha1(argv 去掉二进制和 --cache-ram + 模板 + webui-config)。
    if not health():
        return False
    _pid, args = _server_proc()
    if not args or _boot_fp(args, old_tmpl_on_disk, old_ui_on_disk) != expected_fp:
        return False
    if DEBUG_VERIFY:
        props = requests.get('http://127.0.0.1:%d/props' % PORT, headers=AUTH, timeout=10).json()
        if props.get('default_generation_settings', {{}}).get('n_ctx') != -(-SLOT_CONTEXT_TOKENS // 256) * 256:  # llama.cpp rounds -c up to 256
            return False
        if props.get('total_slots') != PARALLEL_SLOTS:
            return False
        if props.get('chat_template_caps', {{}}).get('reasoning_effort_levels') != ['low', 'medium', 'high', 'xhigh']:
            return False
    return True

server_just_started = False
if health() and not configured_server():
    print('检测到旧配置或不同模型服务：重启 llama-server ...', flush=True)
    if not released_reuse:
        _stop_llama_servers()

if configured_server():
    print(f'模型已在运行：{{MODEL_ALIAS}} / 单路 × {{SLOT_CONTEXT_TOKENS}} 上下文 / {{(_cache_ram_of(_server_proc()[1]) or 0) / 1024:.0f}} GiB Prompt Cache', flush=True)
else:
    missing_now = [_local_path(f).name for f in FILES if not _local_path(f).exists()]
    if released_reuse or missing_now:
        _stop_llama_servers()
        RELEASE_STATE.unlink(missing_ok=True)
        raise RuntimeError('需要重新启动服务，但缺少上次为扩大提示缓存而删掉的分片副本：'
                           + ', '.join(sorted(set(missing_now) | released_reuse))
                           + '。旧服务已停，请再运行一次本格，会重新下载这些分片。')
    _stop_llama_servers()
    if ple_name and not freshly_downloaded and not ple_in_tmpfs:
        meminfo = Path('/proc/meminfo').read_text()
        cached_kb = next((int(l.split()[1]) for l in meminfo.splitlines() if l.startswith('Cached:')), 0)
        if cached_kb < 40 * 1024 * 1024:
            print('预热 PLE 表所在分片到主机内存 Page Cache ...', flush=True)
            with (SHARD_DIR / ple_name).open('rb') as f:
                while f.read(32 * 1024 * 1024):
                    pass

    fut_engine.result()
    SERVER = next(DIST.rglob('llama-server'))
    env = os.environ.copy()
    libdirs = {{str(SERVER.parent)}}
    for pat in ('libcudart.so.12', 'libcublas.so.12', 'libcublasLt.so.12'):
        libdirs.update(str(p.parent) for p in DIST.rglob(pat))
    env['LD_LIBRARY_PATH'] = ':'.join(sorted(libdirs)) + ':' + env.get('LD_LIBRARY_PATH', '')
    cmd = [str(SERVER), *server_args]
    log = (ROOT / 'server.log').open('a', encoding='utf-8', newline='')
    log.write(chr(10) + '=== START %s ===' % time.strftime('%Y-%m-%d %H:%M:%S') + chr(10))
    log.flush()
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, stdin=subprocess.DEVNULL, start_new_session=True)
    Path(LLM_PGID_FILE).write_text(str(os.getpgid(proc.pid)), encoding='utf-8')
    qwen_server = proc
    t0 = time.monotonic()
    # LAUNCH_DETACHED=1（colab_cli launch）：进程已 start_new_session，不等本机 /health，交给后面的后台线程。
    if os.environ.get('LAUNCH_DETACHED') == '1':
        print('LAUNCH_DETACHED: llama-server pid %s' % proc.pid, flush=True)
        server_just_started = True
    else:
        print(f'加载 {{MODEL_ALIAS}} 到 GPU ...', flush=True)
        while time.monotonic() - t0 < 600:
            if proc.poll() is not None:
                raise RuntimeError((ROOT / 'server.log').read_text(errors='replace')[-3500:])
            if health():
                break
            time.sleep(2 if DEBUG_VERIFY else 0.1)
        else:
            proc.terminate()
            raise RuntimeError(f'模型加载超时，请查看 {{ROOT}}/server.log')
        server_just_started = True
"""
        debug_props_check = """        props_now = requests.get('http://127.0.0.1:%d/props' % PORT, headers=AUTH, timeout=10).json()
        levels_now = props_now.get('chat_template_caps', {}).get('reasoning_effort_levels', [])
        if levels_now != ['low', 'medium', 'high', 'xhigh']:
            proc.terminate()
            raise RuntimeError(f'思考档位探测未达四档标准 (期望 low/medium/high/xhigh): {levels_now}')
        print('思考档位门禁通过：', levels_now, '| 默认档位：', SPEC.get('reasoning_effort_default', 'high'), flush=True)"""

    oneclick_code = f"""# 一键启动（由 colab_kernel.py 统一内核生成）：tmpfs 内存盘 + 32路下载 + 字节大小校验 + WebUI 本机文件桥 + Tailscale
# 调试新模型/改配置时设 True
DEBUG_VERIFY = False
import concurrent.futures, hashlib, json, os, shutil, socket, struct, subprocess, sys, threading, time
from pathlib import Path
import requests
from requests.adapters import HTTPAdapter

t_boot = time.monotonic()
SPEC = json.loads({json.dumps(spec_json)})
UI_CFG_DATA = json.loads({json.dumps(ui_cfg_json)})

ENGINE = SPEC.get('engine', 'llamacpp')
ROOT = Path(SPEC['root_dir'])
DIST = ROOT / 'llama-dist'
MODEL_ALIAS = SPEC['alias']
KEY_FILE = ROOT / '.llama-api-key'
LLM_PGID_FILE = {LLM_PGID_FILE!r}
PORT = 8081
KEY = {json.dumps(api_key)}
LOCAL_MCP_IP = {json.dumps(mcp_ip)}  # Tailscale IP of the PC running local_mcp; '' = no bridge
FILES = SPEC['files']
CPP_TAG = {CPP_TAG!r}
CPP_URL = 'https://github.com/ggml-org/llama.cpp/releases/download/' + CPP_TAG

def _local_path(f):
    sub = f.get('local_subdir')
    return (ROOT / sub / Path(f['path']).name) if sub else (ROOT / Path(f['path']).name)

MODEL = _local_path(FILES[0])
MMPROJ = next((_local_path(f) for f in FILES if f['role'] == 'mmproj'), None)
DRAFT = next((_local_path(f) for f in FILES if f['role'] == 'draft'), None)
LORA = next((_local_path(f) for f in FILES if f['role'] == 'lora'), None)
# PLE 表所在目录跟着各模型的 local_subdir 走（IQ4_XS / IQ4_NL …），不能写死。
SHARD_DIR = next((_local_path(f).parent for f in FILES if Path(f['path']).name == SPEC.get('ple_shard_name')), ROOT)

# 服务把权重读进显存后，/dev/shm 里只供显存用的副本就是冗余内存；删掉后靠这份记录（绑定服务 PID）在重跑本格时跳过重新下载。
RELEASE_STATE = ROOT / 'released-copies.json'
HEAD_CACHE = ROOT / 'model-head.bin'
TMPFS_PREFIXES = ('/dev/shm/', '/var/colab/')
FILE_NAMES = {{_local_path(f).name for f in FILES}}

def _is_llm_cmdline(args):
    if not args or not args[0]:
        return False
    name = Path(args[0]).name
    if name == 'llama-server':
        return True
    if name == 'strata' and '--pack' in args:
        return True
    if any(a.endswith('serve/server.py') for a in args) and str(PORT) in args:
        return True
    return False

def _server_proc():
    # 本模型的推理服务：(pid, argv)；没有则 (None, [])
    target_marker = str(ROOT / 'strata-config.json') if ENGINE == 'strata' else str(MODEL)
    for procdir in Path('/proc').iterdir():
        if not procdir.name.isdigit():
            continue
        try:
            args = (procdir / 'cmdline').read_bytes().decode(errors='replace').split('\\0')
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
        if _is_llm_cmdline(args) and target_marker in args:
            return int(procdir.name), args
    return None, []

def _server_pid():
    return _server_proc()[0]

def _proc_identity(pid):
    # boot_id + 进程启动时刻，防止重启后的同模型服务恰好复用旧 PID 时误用释放记录
    try:
        boot = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
        stat = Path('/proc/%d/stat' % pid).read_text()
        return boot + ':' + stat.rsplit(')', 1)[1].split()[19]
    except (OSError, IndexError, TypeError):
        return None

def _cache_ram_of(args):
    try:
        return int(args[args.index('--cache-ram') + 1])
    except (ValueError, IndexError):
        return None

def _stop_llama_servers():
    pgid_path = Path(LLM_PGID_FILE)
    if pgid_path.exists():
        try:
            pgid = int(pgid_path.read_text(encoding='utf-8').strip())
            if pgid > 1 and pgid != os.getpgrp():
                os.killpg(pgid, 15)
        except Exception:
            pass
    for procdir in Path('/proc').iterdir():
        if not procdir.name.isdigit():
            continue
        try:
            args = (procdir / 'cmdline').read_bytes().decode(errors='replace').split('\\0')
            if _is_llm_cmdline(args):
                os.kill(int(procdir.name), 15)
                for _ in range(60):
                    stat = (procdir / 'stat').read_text() if procdir.exists() else ''
                    if not stat or stat.split(') ', 1)[1].startswith('Z'):
                        break
                    time.sleep(0.5)
                else:
                    os.kill(int(procdir.name), 9)
                    time.sleep(2)
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            pass
    if pgid_path.exists():
        try:
            pgid = int(pgid_path.read_text(encoding='utf-8').strip())
            if pgid > 1 and pgid != os.getpgrp():
                os.killpg(pgid, 9)
        except Exception:
            pass
        pgid_path.unlink(missing_ok=True)
    old_proc = globals().get('qwen_server')
    if old_proc is not None:
        try:
            old_proc.wait(timeout=5)
        except Exception:
            pass
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        alive = []
        for procdir in Path('/proc').iterdir():
            try:
                if procdir.name.isdigit():
                    args = (procdir / 'cmdline').read_bytes().decode(errors='replace').split('\\0')
                    if _is_llm_cmdline(args):
                        alive.append(procdir.name)
            except (FileNotFoundError, ProcessLookupError, PermissionError):
                pass
        if not alive:
            return
        time.sleep(1)
    raise RuntimeError('旧推理服务停不掉（PID ' + ', '.join(alive) + '），已中止；请用停机按钮释放运行时后重来。')

def _mem_available():
    for l in Path('/proc/meminfo').read_text().splitlines():
        if l.startswith('MemAvailable:'):
            return int(l.split()[1]) * 1024
    return 0

SERVICE = {('svc:' + svc_name)!r}
SERVICE_FQDN = {json.dumps(fqdn)}  # '' = no tailnet: Colab-yoga reaches the model by its own local address
SERVICE_TAG = 'tag:colab'
TS_HOSTNAME = SPEC['ts_hostname']
TS_CLIENT_ID = {json.dumps(ts_id)}
TS_CLIENT_SECRET = {json.dumps(ts_secret)}
TS = '/content/tsbin/tailscale'
TS_SOCK = '/var/run/tailscale/tailscaled.sock'
TS_STATE = Path('/content/tailscaled.state')
TS_DIR = Path('/content/tsstatedir')

def sh(c):
    subprocess.run(c, shell=True, check=True)

def health():
    try:
        r = requests.get('http://127.0.0.1:%d/health' % PORT, timeout=2)
        if r.status_code != 200:
            return False
        try:
            body = r.json()
        except Exception:
            body = {{}}
        return not (isinstance(body, dict) and body.get('loaded') is False)
    except Exception:
        return False

gpu_info = subprocess.getoutput('nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits').strip()
if not gpu_info or ',' not in gpu_info:
    raise RuntimeError('未检测到 NVIDIA GPU，请在右上角切换到 G4 GPU 运行时。输出：' + gpu_info)
gpu_name, gpu_mib_str = [x.strip() for x in gpu_info.split(',', 1)]
gpu_mib = int(gpu_mib_str)
print(f'检测到 GPU: {{gpu_name}} ({{gpu_mib / 1024:.1f}} GiB VRAM)', flush=True)
if gpu_mib < SPEC['min_vram_mib']:
    raise RuntimeError(f'当前 GPU 显存仅 {{gpu_mib / 1024:.1f}} GiB（{{gpu_name}}），低于要求的 {{SPEC["min_vram_mib"] / 1024:.0f}} GiB，请切换到 G4 高内存运行时。')

ROOT.mkdir(parents=True, exist_ok=True)
for _d in sorted(set(_local_path(f).parent for f in FILES)):
    _d.mkdir(parents=True, exist_ok=True)
DIST.mkdir(parents=True, exist_ok=True)
KEY_FILE.write_text(KEY + '\\n', encoding='utf-8', newline='')
KEY_FILE.chmod(0o600)
AUTH = {{'Authorization': 'Bearer ' + KEY}}

{engine_setup_code}

def ts(*a, timeout=60):
    return subprocess.run([TS, '--socket=' + TS_SOCK, *a],
                          stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout)

def ts_state():
    try:
        return json.loads(ts('status', '--json').stdout).get('BackendState', '')
    except Exception:
        return ''

def _start_mcp_bridge():
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        srv.bind(('127.0.0.1', {LOCAL_MCP_PORT}))
    except OSError:
        return
    srv.listen(32)
    def _pipe(a, b):
        try:
            while (d := a.recv(65536)):
                b.sendall(d)
        except Exception:
            pass
        finally:
            try: a.close()
            except Exception: pass
            try: b.close()
            except Exception: pass
    while True:
        try:
            cli, _ = srv.accept()
            up = socket.create_connection(('127.0.0.1', 1055), timeout=10)
            up.sendall(bytes([5, 1, 0]))
            assert up.recv(2) == bytes([5, 0])
            up.sendall(bytes([5, 1, 0, 1]) + socket.inet_aton(LOCAL_MCP_IP) + struct.pack('>H', {LOCAL_MCP_PORT}))
            assert up.recv(10)[1] == 0
            threading.Thread(target=_pipe, args=(cli, up), daemon=True).start()
            threading.Thread(target=_pipe, args=(up, cli), daemon=True).start()
        except Exception:
            pass

def prepare_tailscale():
    if not Path(TS).exists():
        sh('rm -rf /content/tailscale_1.106.3_amd64 /content/tsbin && '
           'curl -fsSL https://pkgs.tailscale.com/stable/tailscale_1.106.3_amd64.tgz | tar -xz -C /content && '
           'mv /content/tailscale_1.106.3_amd64 /content/tsbin')
    TS_DIR.mkdir(parents=True, exist_ok=True)
    Path('/var/run/tailscale').mkdir(parents=True, exist_ok=True)
    if ts_state() in ('', 'NoState', 'Stopped'):
        subprocess.Popen(
            ['/content/tsbin/tailscaled', '--tun=userspace-networking',
             '--socks5-server=localhost:1055', '--state=' + str(TS_STATE),
             '--statedir=' + str(TS_DIR), '--socket=' + TS_SOCK],
            stdout=open('/content/tailscaled.log', 'a', encoding='utf-8', newline=''),
            stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True,
        )
        for _ in range(40):
            if Path(TS_SOCK).exists():
                break
            time.sleep(0.5)
        for _ in range(40):
            if ts_state() in ('Running', 'NeedsLogin'):
                break
            time.sleep(0.5)
    if ts_state() != 'Running':
        token = requests.post(
            'https://api.tailscale.com/api/v2/oauth/token',
            data={{'client_id': TS_CLIENT_ID, 'client_secret': TS_CLIENT_SECRET}}, timeout=30
        ).json()['access_token']
        key = requests.post(
            'https://api.tailscale.com/api/v2/tailnet/-/keys',
            headers={{'Authorization': 'Bearer ' + token}},
            json={{'capabilities': {{'devices': {{'create': {{
                'reusable': False, 'ephemeral': True, 'preauthorized': True, 'tags': [SERVICE_TAG]
            }}}}}}}}, timeout=30
        ).json()['key']
        ts('up', '--auth-key=' + key, '--hostname=' + TS_HOSTNAME,
           '--advertise-tags=' + SERVICE_TAG, '--accept-dns=false', '--timeout=60s', timeout=120)
        for _ in range(120):
            if ts_state() == 'Running':
                break
            time.sleep(0.5)
    ts('serve', 'reset')
    ts('serve', '--bg', '--service=' + SERVICE, '--tcp=443', 'tcp://127.0.0.1:%d' % PORT, timeout=90)
    ts('serve', '--bg', '--https=443', 'http://127.0.0.1:%d' % PORT, timeout=90)
    if LOCAL_MCP_IP:
        threading.Thread(target=_start_mcp_bridge, daemon=True).start()
    print(f'[并行任务] Tailscale Service ({{SERVICE_FQDN}}) ' + ('与本机文件 MCP 隧道' if LOCAL_MCP_IP else '（未配置本机文件桥）') + '已就绪', flush=True)

bg_executor = concurrent.futures.ThreadPoolExecutor(max_workers=2)
{bg_submit_code}
fut_ts = bg_executor.submit(prepare_tailscale if SERVICE_FQDN else (lambda: None))

subprocess.run(['mount', '-o', 'remount,size=115G', '/dev/shm'], capture_output=True)
tmpfs_dirs = []
for mline in Path('/proc/mounts').read_text().splitlines():
    mparts = mline.split()
    if len(mparts) >= 3 and mparts[2] == 'tmpfs' and mparts[1] in ('/dev/shm', '/var/colab'):
        tmpfs_dirs.append(Path(mparts[1]))
mp_free = {{mp: shutil.disk_usage(mp).free for mp in tmpfs_dirs}}
meminfo_txt = Path('/proc/meminfo').read_text()
avail_kb = next((int(l.split()[1]) for l in meminfo_txt.splitlines() if l.startswith('MemAvailable:')), 0)
ram_budget = max(0, avail_kb * 1024 - SPEC['ram_reserve_gib'] * (1024**3))

released_reuse = set()
if RELEASE_STATE.exists():
    try:
        rel_state = json.loads(RELEASE_STATE.read_text(encoding='utf-8'))
        rel_ok = (isinstance(rel_state, dict) and isinstance(rel_state.get('pid'), int)
                  and isinstance(rel_state.get('files'), list)
                  and all(isinstance(n, str) and n in FILE_NAMES for n in rel_state['files']))
    except Exception:
        rel_state, rel_ok = {{}}, False
    pid_now = _server_pid()
    if rel_ok and pid_now == rel_state['pid'] and rel_state.get('proc_id') and _proc_identity(pid_now) == rel_state['proc_id']:
        released_reuse = set(rel_state['files'])
        print(f'服务仍在运行：{{len(released_reuse)}} 个已释放内存副本的分片无需重新下载', flush=True)
    else:
        if not rel_ok:
            print('⚠️ released-copies.json 无法识别，缺失的分片会重新下载', flush=True)
        RELEASE_STATE.unlink(missing_ok=True)
if not released_reuse and _server_pid() and any(not _local_path(f).exists() for f in FILES):
    # 记录不可用、服务还在且文件已删：先停服务再补下载，避免服务占着内存时又往内存盘塞几十 GiB。
    print('⚠️ 服务在运行，但分片副本已删且释放记录不可用：先停掉旧服务，再重新下载。', flush=True)
    _stop_llama_servers()

sorted_files = sorted(FILES, key=lambda x: x.get('priority', 2))
all_targets = [
    ('https://huggingface.co/' + f['repo'] + '/resolve/' + f['rev'] + '/' + f['path'],
     _local_path(f), f['size'])
    for f in sorted_files
]
downloads = []
tmpfs_bytes = 0
disk_bytes = 0
for orig_url, logical_path, size in all_targets:
    if logical_path.name in released_reuse:
        continue
    if logical_path.exists() and logical_path.stat().st_size == size:
        continue
    if logical_path.is_symlink() or logical_path.exists():
        logical_path.unlink(missing_ok=True)
    real_path = logical_path
    if ram_budget >= size:
        for mp in tmpfs_dirs:
            if mp_free.get(mp, 0) >= size + 4 * (1024**3):
                cand = mp / SPEC['slug'] / logical_path.name
                cand.parent.mkdir(parents=True, exist_ok=True)
                # 只看大小会把 truncate 出来的稀疏占位文件（下载中断、上次报错）当成已下载；tmpfs 的 st_blocks 是实际占用。
                if cand.exists() and cand.stat().st_size == size and cand.stat().st_blocks * 512 >= size:
                    logical_path.symlink_to(cand)
                    mp_free[mp] -= size
                    ram_budget -= size
                    real_path = None
                    break
                cand.unlink(missing_ok=True)
                with cand.open('wb') as f:
                    f.truncate(size)
                logical_path.symlink_to(cand)
                mp_free[mp] -= size
                ram_budget -= size
                tmpfs_bytes += size
                real_path = cand
                break
    if real_path is None:
        continue
    if real_path == logical_path:
        free_disk = shutil.disk_usage('/content').free
        if free_disk < disk_bytes + size + 6 * (1024**3):
            raise RuntimeError('本地 /content 与 tmpfs 空间不足，请重建运行时。')
        with real_path.open('wb') as f:
            f.truncate(size)
        disk_bytes += size
    downloads.append((orig_url, str(real_path), size))

freshly_downloaded = bool(downloads)
if downloads:
    need_bytes = sum(size for _, _, size in downloads)
    print(f'待并发下载: {{need_bytes / (1024**3):.2f}} GiB ({{len(downloads)}} 个文件) → DDR5 内存盘 tmpfs: {{tmpfs_bytes / (1024**3):.1f}} GiB | 本地磁盘: {{disk_bytes / (1024**3):.1f}} GiB', flush=True)
    CHUNK = 64 * 1024 * 1024
    hf_tok = os.environ.get('HF_TOKEN', '').strip()
    if not hf_tok:
        try:
            from google.colab import userdata
            hf_tok = (userdata.get('HF_TOKEN') or '').strip()
        except Exception:
            hf_tok = ''

    def _resolve_cdn(item):
        from email.utils import parsedate_to_datetime
        from datetime import datetime, timezone
        orig_url, real_path, size = item
        req_hdr = {{'Range': 'bytes=0-0'}}
        if hf_tok:
            req_hdr['Authorization'] = 'Bearer ' + hf_tok
        for attempt in range(5):
            try:
                with requests.get(orig_url, headers=req_hdr, stream=True, timeout=30) as r:
                    if r.status_code == 429:
                        ra = r.headers.get('Retry-After', '')
                        try:
                            wait_s = float(ra)
                        except ValueError:
                            try:
                                wait_s = max(1.0, (parsedate_to_datetime(ra) - datetime.now(timezone.utc)).total_seconds())
                            except Exception:
                                wait_s = 2 ** (attempt + 1)
                        time.sleep(min(wait_s, 60.0))
                        continue
                    r.raise_for_status()
                    if r.status_code != 206:
                        raise RuntimeError(f'Range probe expected 206, got {{r.status_code}}')
                    cdn_url = r.url
                    return [(cdn_url, orig_url, real_path, start, min(start + CHUNK, size) - 1)
                            for start in range(0, size, CHUNK)]
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(2 ** (attempt + 1))

    range_tasks = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(downloads)) as rpool:
        for chunk_list in rpool.map(_resolve_cdn, downloads):
            range_tasks.extend(chunk_list)

    tasks_file = Path('/tmp/colab_kernel_dl_tasks.json')
    tasks_file.write_text(json.dumps({{'need_bytes': need_bytes, 'tasks': range_tasks}}), encoding='utf-8', newline='')
    dl_script = Path('/tmp/colab_kernel_fast_dl.py')
    dl_script.write_text('''import concurrent.futures, json, multiprocessing as mp, os, sys, time
import requests
from requests.adapters import HTTPAdapter

data = json.loads(open(sys.argv[1], encoding="utf-8").read())
need_bytes = data["need_bytes"]
tasks = data["tasks"]
N_PROC = 8
N_THREADS = 4

done_bytes = mp.Value("q", 0)
t_start = time.monotonic()
last_print = mp.Value("d", t_start)

def worker_batch(batch):
    sess = requests.Session()
    adapter = HTTPAdapter(pool_connections=N_THREADS + 4, pool_maxsize=N_THREADS + 4)
    sess.mount("https://", adapter)
    sess.mount("http://", adapter)

    def fetch_one(task):
        cdn_url, orig_url, target, start, end = task
        expected = end - start + 1
        for attempt in range(5):
            url = cdn_url if attempt < 2 else orig_url
            try:
                with sess.get(url, headers={{"Range": f"bytes={{start}}-{{end}}"}}, stream=True, timeout=(15, 120)) as resp:
                    if resp.status_code != 206:
                        raise RuntimeError(f"HTTP {{resp.status_code}}")
                    fd = os.open(target, os.O_RDWR)
                    try:
                        pos = start
                        for blk in resp.iter_content(8 * 1024 * 1024):
                            if blk:
                                os.pwrite(fd, blk, pos)
                                pos += len(blk)
                    finally:
                        os.close(fd)
                    if pos - start != expected:
                        raise RuntimeError(f"short read {{pos - start}} != {{expected}}")
                with done_bytes.get_lock():
                    done_bytes.value += expected
                    now = time.monotonic()
                    if now - last_print.value >= 8:
                        rate = done_bytes.value / max(now - t_start, 0.1) / (1024**2)
                        print(f"  并发下载进度: {{done_bytes.value / need_bytes:.0%}} ({{done_bytes.value / (1024**3):.1f}} / {{need_bytes / (1024**3):.1f}} GiB)，均速 {{rate:.0f}} MB/s", flush=True)
                        last_print.value = now
                return
            except Exception as err:
                if attempt == 4:
                    raise RuntimeError(f"{{os.path.basename(target)}} [{{start}}-{{end}}] 失败: {{err}}") from err
                time.sleep(1.5 * (attempt + 1))

    with concurrent.futures.ThreadPoolExecutor(max_workers=N_THREADS) as tpool:
        futs = [tpool.submit(fetch_one, t) for t in batch]
        for f in concurrent.futures.as_completed(futs):
            f.result()

if __name__ == "__main__":
    batches = [tasks[i::N_PROC] for i in range(N_PROC) if tasks[i::N_PROC]]
    ctx = mp.get_context("fork")
    with ctx.Pool(processes=len(batches)) as pool:
        pool.map(worker_batch, batches)
''', encoding='utf-8', newline='')
    t_dl_start = time.monotonic()
    subprocess.run([sys.executable, str(dl_script), str(tasks_file)], check=True)
    dl_sec = max(time.monotonic() - t_dl_start, 0.1)
    print(f'全部权重下载完成：用时 {{dl_sec:.1f}}s，平均 {{need_bytes / (1024**2) / dl_sec:.0f}} MB/s', flush=True)
else:
    print(f'全部 {{len(FILES)}} 个权重与附件已存在于内存盘/本地，跳过下载。', flush=True)

def verify_hashes():
    # 仅调试模式调用。下载决策时已经对过一次字节大小；这里再 stat 一遍。
    try:
        for item in FILES:
            path = _local_path(item)
            if path.name in released_reuse:
                continue
            actual = path.stat().st_size if path.exists() else -1
            if actual != item['size']:
                if path.exists():
                    path.resolve().unlink(missing_ok=True)
                    path.unlink(missing_ok=True)
                raise RuntimeError('权重存在性或字节大小校验失败，请重新运行首格：' + path.name)
            print('SIZE OK:', path.name, item['size'], flush=True)
    except BaseException:
        if globals().get('qwen_server') is not None:
            qwen_server.terminate()
        raise

PARALLEL_SLOTS = 1
SLOT_CONTEXT_TOKENS = SPEC.get('context') or {CONTEXT_TOKENS}
TOTAL_CONTEXT_TOKENS = SLOT_CONTEXT_TOKENS * PARALLEL_SLOTS
UBATCH_SIZE = 2048
MAX_OUTPUT_TOKENS = min(65536, SLOT_CONTEXT_TOKENS // 2)
SLOT_SAVE_DIR = ROOT / 'slot-saves'
SLOT_SAVE_DIR.mkdir(parents=True, exist_ok=True)
CHAT_TMPL = ROOT / 'chat-template-clean.jinja'
UI_CFG = ROOT / 'webui-config.json'
new_ui_text = json.dumps(UI_CFG_DATA, ensure_ascii=False, indent=2) + '\\n'
old_ui_on_disk = UI_CFG.read_text(encoding='utf-8') if UI_CFG.exists() else ''

ple_name = SPEC.get('ple_shard_name')
if ple_name:
    ple_real = str((SHARD_DIR / ple_name).resolve())
    ple_in_tmpfs = ple_real.startswith(TMPFS_PREFIXES)
else:
    ple_in_tmpfs = False

# PLE 表分片在运行期由 CPU 直接 mmap 读取，必须常驻；其余落在内存盘的分片加载后可删。
# Strata 不删：它等第一张图到了才起图像编码器，空闲后又停，每次起都要重新读 mmproj 和第 1 片权重。
release_keep = {{ple_name}} if ple_in_tmpfs else set()
release_candidates = [f for f in FILES
                      if SPEC.get('engine') != 'strata'
                      and _local_path(f).name not in release_keep
                      and _local_path(f).exists()
                      and str(_local_path(f).resolve()).startswith(TMPFS_PREFIXES)]
releasable_bytes = sum(f['size'] for f in release_candidates)
# 只用于新启动的服务；已在运行的服务保留自己的 --cache-ram（configured_server 不比较这一项，免得为改缓存上限重启）。
# 只拿回收内存的一半给提示缓存，另一半留作余量（mmap 模式下 CPU 张量所在分片删文件后仍占内存）。
PROMPT_CACHE_MIB = min(65536, 16384 + releasable_bytes // (2 * 1024**2))

def release_gpu_only_copies():
    pid, args = _server_proc()
    todo = [f for f in release_candidates if _local_path(f).exists()]
    if not pid or not todo or not health():
        return
    names = sorted({{_local_path(f).name for f in todo}} | released_reuse)
    tmp_state = RELEASE_STATE.with_suffix('.tmp')
    tmp_state.write_text(json.dumps({{'pid': pid, 'proc_id': _proc_identity(pid), 'files': names}}), encoding='utf-8', newline='')
    os.replace(tmp_state, RELEASE_STATE)
    if DEBUG_VERIFY:
        before = _mem_available()
    for f in todo:
        lp = _local_path(f)
        lp.resolve().unlink(missing_ok=True)
        lp.unlink(missing_ok=True)
    expect = sum(f['size'] for f in todo)
    if DEBUG_VERIFY:
        time.sleep(1)
        gained = _mem_available() - before
        cap = _cache_ram_of(args) or 0
        print(f'已删除 {{len(todo)}} 个显存专用分片的内存盘副本：可用内存 +{{gained / 1024**3:.1f}} GiB（预计 {{expect / 1024**3:.1f}} GiB）| 当前服务提示缓存上限 {{cap / 1024:.0f}} GiB', flush=True)
        if gained < expect * 0.5:
            print('⚠️ 实际回收不到预计的一半：部分分片仍被服务映射，提示缓存别塞满；服务重启后才会真正归还。', flush=True)
    else:
        print(f'已删除 {{len(todo)}} 个显存专用分片的内存盘副本（预计 {{expect / 1024**3:.1f}} GiB）', flush=True)

if MODEL.exists():
    with MODEL.open('rb') as f:
        raw_head = f.read({TEMPLATE_WITHIN})
    HEAD_CACHE.write_bytes(raw_head)
else:
    raw_head = HEAD_CACHE.read_bytes()
tmpl_key = b'tokenizer.chat_template'
key_pos = raw_head.index(struct.pack('<Q', len(tmpl_key)) + tmpl_key)
val_pos = key_pos + 8 + len(tmpl_key)
assert struct.unpack_from('<I', raw_head, val_pos)[0] == 8, 'tokenizer.chat_template 不是 GGUF 字符串类型'
tmpl_len = struct.unpack_from('<Q', raw_head, val_pos + 4)[0]
assert val_pos + 12 + tmpl_len <= len(raw_head), '模板超出文件头的读取范围'
tmpl_str = raw_head[val_pos + 12:val_pos + 12 + tmpl_len].decode('utf-8')

# 官方模板只有 xhigh/medium/low 三档；换成四档，并按 effort_prompts 在 system 顶部注入一句中文引导。
universal_effort_block = '''{{%- set reasoning_instructions = '' %}}
{{%- if enable_thinking is undefined or enable_thinking is true %}}
    {{%- set resolved_reasoning_effort = reasoning_effort|default('@default@') %}}
    {{%- if resolved_reasoning_effort not in ('xhigh', 'high', 'medium', 'low') %}}
        {{{{- raise_exception('Unexpected reasoning effort ' ~ reasoning_effort ~ '. Supported types are xhigh, high, medium, and low (default @default@).') }}}}
    {{%- endif %}}
    {{%- if resolved_reasoning_effort == 'xhigh' %}}
        {{%- set reasoning_instructions = '@xhigh@' %}}
    {{%- elif resolved_reasoning_effort == 'high' %}}
        {{%- set reasoning_instructions = '@high@' %}}
    {{%- elif resolved_reasoning_effort == 'medium' %}}
        {{%- set reasoning_instructions = '@medium@' %}}
    {{%- elif resolved_reasoning_effort == 'low' %}}
        {{%- set reasoning_instructions = '@low@' %}}
    {{%- endif %}}
{{%- endif %}}'''
for _lvl, _txt in SPEC['effort_prompts'].items():
    universal_effort_block = universal_effort_block.replace('@%s@' % _lvl, _txt)
universal_effort_block = universal_effort_block.replace('@default@', SPEC.get('reasoning_effort_default') or 'high')

fam = SPEC.get('template_family', 'qwen38_fn')
if fam == 'qwen38_fn':
    old_effort_block = '''{{%- if enable_thinking is undefined or enable_thinking is true %}}
    {{%- set resolved_reasoning_effort = reasoning_effort|default('xhigh') %}}
    {{%- if resolved_reasoning_effort not in ('xhigh', 'medium', 'low') %}}
        {{{{- raise_exception('Unexpected reasoning effort ' ~ reasoning_effort ~ '. Supported types are xhigh (default), medium, and low.') }}}}
    {{%- endif %}}
    {{%- if resolved_reasoning_effort == 'xhigh' %}}
        {{%- set reasoning_instructions = 'Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.' %}}
    {{%- elif resolved_reasoning_effort == 'low' %}}
        {{%- set reasoning_instructions = 'Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.' %}}
    {{%- endif %}}
{{%- endif %}}'''
    # Unsloth 导出的原版 Qwen3.8 模板在 resolved_reasoning_effort 下多塞了 3 行 high->xhigh 折合；先剥掉再统一替换成四档中文引导。
    unsloth_high_shim = '''    {{%- if resolved_reasoning_effort == 'high' %}}
        {{%- set resolved_reasoning_effort = 'xhigh' %}}
    {{%- endif %}}
'''
    tmpl_str = tmpl_str.replace(unsloth_high_shim, '', 1)
    assert old_effort_block in tmpl_str, '未找到预期的 reasoning_effort 模板块'
    tmpl_str = tmpl_str.replace(old_effort_block, universal_effort_block, 1)
    old_preserve_line = '{{%- if preserve_thinking is undefined or preserve_thinking is true or loop.index0 > ns.last_query_index %}}'
    assert old_preserve_line in tmpl_str, '未找到预期的 preserve_thinking 模板行'
    # 官方默认 preserve_thinking 未定义即为真，历史轮次会被套上空 <think></think>。
    # 只保留当前工具链里 reasoning_content 非空的轮次，避免 few-shot 诱导模型秒关思考。
    # 生成起手块不改：官方只在 enable_thinking=false 时关思考，low 照常思考。
    tmpl_str = tmpl_str.replace(
        old_preserve_line,
        '{{%- if loop.index0 > ns.last_query_index and reasoning_content %}}',
        1,
    )
elif fam == 'qwen4':
    old_qwen4_effort = '''{{%- if reasoning_effort is not none and reasoning_effort not in ('xhigh', 'high', 'low', 'off') -%}}
    {{{{- raise_exception('Unexpected reasoning effort ' ~ reasoning_effort ~ '. Supported efforts are xhigh, high, low and off.') -}}}}
{{%- endif -%}}
{{%- if enable_thinking is none -%}}
    {{%- set effort = reasoning_effort if reasoning_effort is not none else 'high' -%}}
{{%- elif enable_thinking -%}}
    {{%- if reasoning_effort == 'off' -%}}
        {{{{- raise_exception('Conflicting thinking settings: enable_thinking=true with reasoning_effort=off.') -}}}}
    {{%- endif -%}}
    {{%- set effort = reasoning_effort if reasoning_effort is not none else 'high' -%}}
{{%- else -%}}
    {{%- if reasoning_effort is not none and reasoning_effort != 'off' -%}}
        {{{{- raise_exception('Conflicting thinking settings: enable_thinking=false with reasoning_effort=' ~ reasoning_effort ~ '.') -}}}}
    {{%- endif -%}}
    {{%- set effort = 'off' -%}}
{{%- endif -%}}'''
    new_qwen4_effort = '''{{%- if reasoning_effort is not none and reasoning_effort not in ('xhigh', 'high', 'medium', 'low', 'off') -%}}
    {{{{- raise_exception('Unexpected reasoning effort ' ~ reasoning_effort ~ '. Supported efforts are xhigh, high, medium, low and off.') -}}}}
{{%- endif -%}}
{{%- if enable_thinking is true and reasoning_effort == 'off' -%}}
    {{{{- raise_exception('Conflicting thinking settings: enable_thinking=true with reasoning_effort=off.') -}}}}
{{%- endif -%}}
{{%- if enable_thinking is false or reasoning_effort == 'off' -%}}
    {{%- set effort = 'off' -%}}
    {{%- set reasoning_instructions = '' -%}}
{{%- else -%}}
    {{%- set resolved_reasoning_effort = reasoning_effort if reasoning_effort is not none else '@default@' -%}}
    {{%- set effort = 'high' if resolved_reasoning_effort == 'medium' else resolved_reasoning_effort -%}}
    {{%- if resolved_reasoning_effort == 'xhigh' -%}}
        {{%- set reasoning_instructions = @xhigh@ -%}}
    {{%- elif resolved_reasoning_effort == 'high' -%}}
        {{%- set reasoning_instructions = @high@ -%}}
    {{%- elif resolved_reasoning_effort == 'medium' -%}}
        {{%- set reasoning_instructions = @medium@ -%}}
    {{%- elif resolved_reasoning_effort == 'low' -%}}
        {{%- set reasoning_instructions = @low@ -%}}
    {{%- endif -%}}
{{%- endif -%}}'''
    old_qwen4_header = "{{{{- '<|im_start|>system\\\\n' + 'Reasoning effort is set to ' + effort + '.' -}}}}"
    new_qwen4_header = "{{{{- '<|im_start|>system\\\\n' + 'Reasoning effort is set to ' + effort + '.' + ('\\\\n' + reasoning_instructions if reasoning_instructions else '') -}}}}"
    assert old_qwen4_effort in tmpl_str and old_qwen4_header in tmpl_str, '未找到预期的 qwen4 reasoning_effort 模板块'
    new_qwen4_effort = new_qwen4_effort.replace('@default@', SPEC.get('reasoning_effort_default') or 'high')
    for _lvl, _txt in SPEC['effort_prompts'].items():
        new_qwen4_effort = new_qwen4_effort.replace('@%s@' % _lvl, json.dumps(_txt, ensure_ascii=False))
    tmpl_str = tmpl_str.replace(old_qwen4_effort, new_qwen4_effort, 1).replace(old_qwen4_header, new_qwen4_header, 1)
elif fam == 'gemma4':
    old_think_body = '''        {{{{- '<|think|>\\\\n' -}}}}
        {{%- set ns.prev_message_type = 'think' -%}}'''
    new_think_body = '''        {{{{- '<|think|>\\\\n' + (reasoning_instructions + '\\\\n' if reasoning_instructions else '') -}}}}
        {{%- set ns.prev_message_type = 'think' -%}}'''
    assert old_think_body in tmpl_str, '未找到预期的 gemma4 <|think|> 注入块'
    tmpl_str = tmpl_str.replace(
        '{{%- set enable_thinking = enable_thinking | default(false) -%}}',
        '{{%- set enable_thinking = enable_thinking | default(true) -%}}',
        1,
    )
    tmpl_str = (
        "{{%- if enable_thinking is not defined %}}{{%- set enable_thinking = true %}}{{%- endif %}}\\n"
        + universal_effort_block
        + "\\n"
        + tmpl_str.replace(old_think_body, new_think_body, 1)
    )
elif fam == 'glm5_next':
    old_glm_head = '''{{%- set effective_reasoning_effort = reasoning_effort if reasoning_effort is defined and reasoning_effort in ['low', 'high'] else 'max' -%}}
{{%- if effective_reasoning_effort is not none -%}}<|system|>Reasoning Effort: {{{{ effective_reasoning_effort | capitalize }}}}{{%- endif -%}}
{{%- set clear_thinking = clear_thinking if clear_thinking is defined else false -%}}'''
    new_glm_head = (
        universal_effort_block
        + "\\n{{%- set effective_reasoning_effort = 'max' if resolved_reasoning_effort == 'xhigh' else ('low' if resolved_reasoning_effort == 'low' else 'high') -%}}"
        + "\\n{{%- if effective_reasoning_effort is not none -%}}<|system|>Reasoning Effort: {{{{ effective_reasoning_effort | capitalize }}}}{{{{ ('\\\\n' + reasoning_instructions) if reasoning_instructions else '' }}}}{{%- endif -%}}"
        + "\\n{{%- set clear_thinking = clear_thinking if clear_thinking is defined else true -%}}"
    )
    assert old_glm_head in tmpl_str, '未找到预期的 glm5_next reasoning_effort 模板块'
    tmpl_str = tmpl_str.replace(old_glm_head, new_glm_head, 1)
elif fam == 'qwen35':
    old_tools_head = "{{%- if tools and tools is iterable and tools is not mapping %}}\\n    {{{{- '<|im_start|>system\\\\n' }}}}"
    new_tools_head = (
        universal_effort_block
        + "\\n{{%- if tools and tools is iterable and tools is not mapping %}}\\n"
        + "    {{{{- '<|im_start|>system\\\\n' }}}}\\n"
        + "    {{%- if reasoning_instructions %}}\\n"
        + "        {{{{- reasoning_instructions + '\\\\n\\\\n' }}}}\\n"
        + "    {{%- endif %}}"
    )
    assert old_tools_head in tmpl_str, '未找到预期的 qwen35 tools system 头部'
    tmpl_str = tmpl_str.replace(old_tools_head, new_tools_head, 1)
    old_tools_sys = '''    {{%- if messages[0].role == 'system' %}}
        {{%- set content = render_content(messages[0].content, false, true)|trim %}}
        {{%- if content %}}
            {{{{- '\\\\n\\\\n' + content }}}}
        {{%- endif %}}
    {{%- endif %}}
    {{{{- '<|im_end|>\\\\n' }}}}
{{%- else %}}
    {{%- if messages[0].role == 'system' %}}
        {{%- set content = render_content(messages[0].content, false, true)|trim %}}
        {{{{- '<|im_start|>system\\\\n' + content + '<|im_end|>\\\\n' }}}}
    {{%- endif %}}
{{%- endif %}}'''
    new_tools_sys = '''    {{%- if messages[0].role == 'system' %}}
        {{%- set content = render_content(messages[0].content, false, true)|trim %}}
        {{%- if content %}}
            {{{{- '\\\\n\\\\n' + content }}}}
        {{%- endif %}}
    {{%- endif %}}
    {{{{- '<|im_end|>\\\\n' }}}}
{{%- else %}}
    {{%- if messages[0].role == 'system' %}}
        {{%- set content = render_content(messages[0].content, false, true)|trim %}}
        {{{{- '<|im_start|>system\\\\n' + (reasoning_instructions + '\\\\n\\\\n' if reasoning_instructions else '') + content + '<|im_end|>\\\\n' }}}}
    {{%- elif reasoning_instructions %}}
        {{{{- '<|im_start|>system\\\\n' + reasoning_instructions + '<|im_end|>\\\\n' }}}}
    {{%- endif %}}
{{%- endif %}}'''
    assert old_tools_sys in tmpl_str, '未找到预期的 qwen35 system 分支块'
    tmpl_str = tmpl_str.replace(old_tools_sys, new_tools_sys, 1)
    old_hist_think = '{{%- if loop.index0 > ns.last_query_index %}}'
    assert old_hist_think in tmpl_str, '未找到预期的历史思考保留条件'
    tmpl_str = tmpl_str.replace(old_hist_think, '{{%- if loop.index0 > ns.last_query_index and reasoning_content %}}', 1)
    qwen_gen_think_old = '''    {{%- if enable_thinking is defined and enable_thinking is false %}}
        {{{{- '<think>\\\\n\\\\n</think>\\\\n\\\\n' }}}}
    {{%- else %}}
        {{{{- '<think>\\\\n' }}}}
    {{%- endif %}}'''
    qwen_gen_think_new = '''    {{%- if (enable_thinking is defined and enable_thinking is false) or (reasoning_effort is defined and reasoning_effort == 'low') %}}
        {{{{- '<think>\\\\n\\\\n</think>\\\\n\\\\n' }}}}
    {{%- else %}}
        {{{{- '<think>\\\\n' }}}}
    {{%- endif %}}'''
    assert qwen_gen_think_old in tmpl_str, '未找到预期的 add_generation_prompt 思考起手块'
    tmpl_str = tmpl_str.replace(qwen_gen_think_old, qwen_gen_think_new, 1)
elif fam == 'nemotron':
    old_trunc = '{{%- set truncate_history_thinking = truncate_history_thinking if truncate_history_thinking is defined else True %}}'
    assert old_trunc in tmpl_str, '未找到预期的 truncate_history_thinking 行'
    tmpl_str = tmpl_str.replace(old_trunc, '{{%- set truncate_history_thinking = false %}}', 1)
    old_sys_block = '''{{%- if messages[0]["role"] == "system" %}}
    {{%- set system_message = messages[0]["content"] %}}
    {{%- set loop_messages = messages[1:] %}}
{{%- else %}}
    {{%- set system_message = "" %}}
    {{%- set loop_messages = messages %}}
{{%- endif %}}'''
    new_sys_block = (
        universal_effort_block
        + '''
{{%- if messages[0]["role"] == "system" %}}
    {{%- set system_message = (reasoning_instructions ~ "\\\\n\\\\n" if reasoning_instructions else "") ~ render_content(messages[0]["content"]) %}}
    {{%- set loop_messages = messages[1:] %}}
{{%- else %}}
    {{%- set system_message = reasoning_instructions %}}
    {{%- set loop_messages = messages %}}
{{%- endif %}}'''
    )
    assert old_sys_block in tmpl_str, '未找到预期的 nemotron system_message 块'
    tmpl_str = tmpl_str.replace(old_sys_block, new_sys_block, 1)
    nemo_gen_think_old = '''{{%- if add_generation_prompt %}}
    {{%- if enable_thinking %}}
        {{{{- '<|im_start|>assistant\\\\n<think>\\\\n' }}}}
    {{%- else %}}
        {{{{- '<|im_start|>assistant\\\\n<think></think>' }}}}
    {{%- endif %}}
{{%- endif %}}'''
    nemo_gen_think_new = '''{{%- if add_generation_prompt %}}
    {{{{- '<|im_start|>assistant\\\\n' }}}}
    {{%- if (enable_thinking is defined and enable_thinking is false) or (reasoning_effort is defined and reasoning_effort == 'low') %}}
        {{{{- '<think></think>' }}}}
    {{%- else %}}
        {{{{- '<think>\\\\n' }}}}
    {{%- endif %}}
{{%- endif -%}}'''
    assert nemo_gen_think_old in tmpl_str, '未找到预期的 nemotron add_generation_prompt 思考起手块'
    tmpl_str = tmpl_str.replace(nemo_gen_think_old, nemo_gen_think_new, 1)
elif fam == 'generic':
    pass  # 用户自行添加、模板不属于以上任何一族的模型：原样使用自带模板，思考按模板自己的规则来
else:
    raise RuntimeError(f'未知 template_family={{fam}}：必须在 colab_kernel.py 中接入 universal_effort_block 四档思考支持')

if LORA and LORA.exists():
    # GCSA-AiLab/GLM-5.3-Flash-Abliterated-LoRA-GGUF 头部写成了 glm5next（缺连字符），原地修补为 glm5-next 并消掉 1 字节对齐填充，保持张量偏移与文件大小不变。
    with LORA.open('r+b') as _lf:
        _lbuf = _lf.read(32768)
        _bad_arch = b'\\x08\\x00\\x00\\x00\\x00\\x00\\x00\\x00glm5next'
        _good_arch = b'\\x09\\x00\\x00\\x00\\x00\\x00\\x00\\x00glm5-next'
        if _bad_arch in _lbuf:
            _pad_idx = _lbuf.find(b'\\x00' * 8, 16384)
            assert _pad_idx > 0, 'LoRA GGUF 未找到对齐填充区'
            _lbuf = _lbuf.replace(_bad_arch, _good_arch, 1)
            _lbuf = _lbuf[:_pad_idx] + _lbuf[_pad_idx + 1:]
            _lf.seek(0)
            _lf.write(_lbuf)
old_tmpl_on_disk = CHAT_TMPL.read_text(encoding='utf-8') if CHAT_TMPL.exists() else ''
CHAT_TMPL.write_text(tmpl_str, encoding='utf-8', newline='')
UI_CFG.write_text(new_ui_text, encoding='utf-8', newline='')

{boot_engine_code}

def _warmup_cuda():
    # 第一次推理会捕获 CUDA graph，短提示通常要数秒到十几秒，不是零点几秒；放后台不挡就绪横幅。只发这一次 max_tokens=4。
    requests.post('http://127.0.0.1:%d/v1/chat/completions' % PORT, headers=AUTH, timeout=600,
                  json={{'model': MODEL_ALIAS,
                        'messages': [{{'role': 'user', 'content': '请只回复“就绪”两个字。'}}],
                        'max_tokens': 4, 'temperature': 0,
                        **({{}} if SPEC.get('template_family') == 'generic' else {{'reasoning_effort': 'low'}})}})

if DEBUG_VERIFY:
    if server_just_started:
        print('服务就绪 %.0fs，核验就绪状态并发送预热请求初始化 CUDA 图 ...' % (time.monotonic() - t0), flush=True)
{debug_props_check}
        _warmup_cuda()
    verify_hashes()
    release_gpu_only_copies()
    fut_ts.result()
    bg_executor.shutdown(wait=False)
    status = ts('serve', 'status').stdout if SERVICE_FQDN else ''
    if SERVICE_FQDN not in status:
        raise RuntimeError('Service 未生效，serve status:' + chr(10) + status)
else:
    # 就绪横幅不等这些：预热、删内存盘副本、等 Tailscale。
    # 设为非 daemon 线程：notebook 单元格照常立即返回，而以 `python -c` 独立跑 runner 时进程会等收尾完成再退出；
    # 收尾内均为原子替换/可重入步骤，换模型或卸载时被 SIGTERM 随时打断也不会留下坏状态；MCP 转发线程仍保持 daemon=True。
    def _bg_finish():
        try:
            if server_just_started:
                if os.environ.get('LAUNCH_DETACHED') == '1':
                    # 主线程已返回。预热必须先等本机 /health，否则连接失败会跳过后面的内存盘释放和 Tailscale 收尾。
                    deadline = time.monotonic() + 900
                    while time.monotonic() < deadline:
                        if proc.poll() is not None:
                            raise RuntimeError((ROOT / 'server.log').read_text(errors='replace')[-3500:])
                        if health():
                            break
                        time.sleep(0.1)
                    else:
                        raise RuntimeError('模型加载超时，请查看 %s/server.log' % ROOT)
                _warmup_cuda()
            release_gpu_only_copies()
            fut_engine.result()
            fut_ts.result()
        except Exception as exc:
            print('后台收尾失败：', exc, flush=True)
        finally:
            bg_executor.shutdown(wait=False)
    threading.Thread(target=_bg_finish, daemon=False).start()
    print('生产模式：预热、释放内存盘副本、Tailscale 在后台收尾，不挡住下面的就绪横幅。', flush=True)

print('=' * 64, flush=True)
print('总启动耗时： %.1fs' % (time.monotonic() - t_boot), flush=True)
if SERVICE_FQDN:
    print('网页版：     http://%s:443/' % SERVICE_FQDN, flush=True)
    print('接口：       http://%s:443/v1' % SERVICE_FQDN, flush=True)
print('模型名：     %s' % MODEL_ALIAS, flush=True)
print('=' * 64, flush=True)
""" + console_code(
        6,
        '服务已就绪！',
        'G4',
        f'<b>当前状态：</b><span style="color:#5cb85c">{spec["banner"]}</span> — 用完点黄色按钮立即释放 GPU，WebUI 标签页会随之自动关闭',
    )
    lines = _lines(oneclick_code)
    src = ''.join(lines)
    tree = ast.parse(src)
    prod_urls = _assert_prod_startup(src, spec, tree=tree)
    entry = {'lines': lines, 'src': src, 'tree': tree, 'prod_urls': prod_urls}
    cache['setup'][cache_key] = entry
    return entry


def build_notebook_dict(spec: dict, config: dict, with_switch: bool = True) -> dict:
    with _build_cache_scope() as cache:
        fqdn, _, _, _, mcp_ip, svc_name, system_prompt = _config_setup_key(config, cache)
        alias = spec['alias']
        slug = spec['slug']
        root_dir = spec['root_dir']
        engine_kind = spec.get('engine', 'llamacpp')

        files_note = '与本机 MCP 桥直通' if mcp_ip else ''
        prompt_note = '自动加载配置的 System Prompt、' if system_prompt else ''
        bridge_note = '，并通过 Tailscale SOCKS5 隧道直连本机 MCP 桥（`local_mcp` 的 read/write/edit/bash 工具可在 WebUI 输入框一键开关）' if mcp_ip else ''
        overview_md = f"""# {spec['title']}

- **模型别名**：`{alias}`（{spec.get('context') or CONTEXT_TOKENS:,} 上下文 / {min(65536, (spec.get('context') or CONTEXT_TOKENS) // 2):,} 最大输出 / 16–64 GiB Prompt Cache + 槽位持久化）
- **内存回收**：权重进显存后删掉内存盘里只供显存用的分片副本（生产模式在后台做），空出的内存一半给 Prompt Cache；服务不重启就不用重新下载。
- **启动**：首格 `DEBUG_VERIFY = False`（调试新模型/改配置时设 True）。生产模式在 `/health` 返回 200 后立刻出就绪横幅；CUDA 预热、内存盘副本释放和 Tailscale 收尾放到后台。调试模式才做 /props 四档门禁、阻塞预热和额外大小核对。不跑拼写探针，也不做 SHA-256。
- **热切换**：“热切换模型”格不释放 G4 就换跑另一个已登记模型，省掉重新分配运行时和装 llama.cpp / Tailscale 的时间。
- **采样参数**：`--temp {spec['temp']} --top-p {spec['top_p']} --top-k {spec['top_k']} --min-p {spec['min_p']}`（按模型卡官方默认值）
- **WebUI 持久化{files_note}**：服务端内置 `--ui-config-file` 与 `--ui-mcp-proxy`，{prompt_note}关闭后台 LLM 标题生成防缓存冲刷{bridge_note}。
- **固定入口（所有笔记本分时复用 `svc:{svc_name}`）**：
  - 网页：`http://{fqdn}:443/`（首格就绪自动弹出，点首格停机按钮自动关闭）
  - 接口：`http://{fqdn}:443/v1`
  - 运行时目录：`{root_dir}`
"""
        setup = _build_setup_entry(spec, config)

        inspect_code = f"""# 可选：查看当前配置、GPU 显存与主机内存占用
import json, subprocess
from pathlib import Path
import requests

cur_spec = globals().get('SPEC', {{}})
root = Path(cur_spec.get('root_dir', {json.dumps(root_dir)}))
engine = cur_spec.get('engine', {json.dumps(engine_kind)})
hdr = {{'Authorization': 'Bearer ' + (root / '.llama-api-key').read_text().strip()}}
if engine == 'strata':
    st = requests.get('http://127.0.0.1:8081/v1/status', headers=hdr, timeout=10).json()
    print('Strata 模型:', st.get('model'), '| loaded:', st.get('loaded'), '| context:', st.get('context'), '| vision:', st.get('vision'))
    cfg_path = root / 'strata-config.json'
    if cfg_path.exists():
        cfg_view = json.loads(cfg_path.read_text(encoding='utf-8'))
        cfg_view.pop('mcp_servers', None)
        print('Strata 配置:', json.dumps(cfg_view, ensure_ascii=False))
else:
    r = requests.get('http://127.0.0.1:8081/props', headers=hdr, timeout=10)
    r.raise_for_status()
    props = r.json()
    p = props['default_generation_settings']
    print('每槽上下文:', p['n_ctx'], 'tokens | 并发槽位数:', props.get('total_slots'), '| WebUI 配置已下发:', bool(props.get('ui_settings') or props.get('webui_settings')))
    for procdir in Path('/proc').iterdir():
        if not procdir.name.isdigit():
            continue
        try:
            args = (procdir / 'cmdline').read_bytes().decode().split('\\0')
            if args and Path(args[0]).name == 'llama-server':
                flags = ('--alias', '--mmproj', '--model-draft', '--lora', '-c', '--parallel', '--predict', '--spec-type', '--spec-draft-n-max', '--spec-draft-p-min', '--reasoning', '--reasoning-effort', '--cache-ram', '--ui-config-file', '--temp', '--top-p', '--top-k', '--min-p', '--repeat-penalty', '--repeat-last-n', '--presence-penalty', '--frequency-penalty', '--dry-multiplier', '--dry-base', '--dry-allowed-length', '--dry-penalty-last-n', '--batch-size', '--ubatch-size', '--cache-type-k', '--cache-type-v', '-lm', '--lazy-mode', '-ot', '--n-cpu-moe')
                print('实际启动参数:', json.dumps({{k: args[args.index(k) + 1] for k in flags if k in args}}, ensure_ascii=False))
                print('WebUI MCP 代理已启用:', '--ui-mcp-proxy' in args,
                      '| 允许 MCP 代理访问私有 URL:', '--ui-mcp-proxy-allow-private-urls' in args)
        except (FileNotFoundError, PermissionError, IndexError):
            pass
print('GPU:', subprocess.getoutput('nvidia-smi --query-gpu=name,memory.total,memory.used,memory.free --format=csv,noheader'))
print('Host RAM:', subprocess.getoutput('free -h | head -n 2'))
for name in ('released-copies.json',):
    p = root / name
    if p.exists():
        print(name + ':', p.read_text(encoding='utf-8')[:400])
"""

        verify_code = f"""# 【调试用 · 手动运行】全链路验收：接口 / 思考档位切换 / 速度 / 中文长文生成 / 工具调用
import json, time
from pathlib import Path
import requests

CUR_SPEC = globals().get('SPEC', {{}})
ROOT = Path(CUR_SPEC.get('root_dir', {json.dumps(root_dir)}))
MODEL_ALIAS = CUR_SPEC.get('alias', {json.dumps(alias)})
base = 'http://127.0.0.1:8081'
headers = {{'Authorization': 'Bearer ' + (ROOT / '.llama-api-key').read_text().strip()}}

models = requests.get(base + '/v1/models', headers=headers, timeout=15).json()
print('模型：', [m['id'] for m in models['data']])
assert MODEL_ALIAS in [m['id'] for m in models['data']]

prompt = '用中文写一段 200 字左右的说明文，讲清楚潮汐是怎么形成的。只写正文，不要解释思路，不要分点。'

for effort in ('high', 'xhigh'):
    t0 = time.monotonic()
    r = requests.post(base + '/v1/chat/completions', headers=headers, timeout=600,
                      json={{'model': MODEL_ALIAS, 'messages': [{{'role': 'user', 'content': prompt}}],
                            'reasoning_effort': effort, 'temperature': float(CUR_SPEC.get('temp', {json.dumps(spec['temp'])})), 'max_tokens': 512}})
    r.raise_for_status()
    d = r.json()
    msg = d['choices'][0]['message']
    tm = d.get('timings') or {{}}
    print(f'=== effort={{effort}} | wall={{time.monotonic()-t0:.2f}}s | tok/s={{tm.get("predicted_per_second", 0):.1f}} ===')
    print('REASONING:', (msg.get('reasoning_content') or '(none)')[:160].replace('\\n', ' '))
    print('CONTENT:', (msg.get('content') or '')[:240].replace('\\n', ' '))

tools = [{{'type': 'function', 'function': {{'name': 'get_weather', 'description': '查询城市天气',
          'parameters': {{'type': 'object', 'properties': {{'city': {{'type': 'string'}}}}, 'required': ['city']}}}}}}]
rt = requests.post(base + '/v1/chat/completions', headers=headers, timeout=120,
                   json={{'model': MODEL_ALIAS, 'messages': [{{'role': 'user', 'content': '亚特兰大现在天气如何？用 get_weather 工具查。'}}],
                         'reasoning_effort': 'low', 'temperature': 0, 'tools': tools, 'max_tokens': 128}}).json()
print('TOOL_CALLS:', json.dumps(rt['choices'][0]['message'].get('tool_calls'), ensure_ascii=False))
"""

        stop_code = r"""# 长程写作任务防断连护航（前台保活 + 45分钟无请求自动停机省 CU）或立即点击按钮释放 G4 GPU
import ipywidgets as widgets
import os, subprocess, threading, time
import requests
from google.colab import runtime
from IPython.display import display
from html import escape

IDLE_LIMIT_MIN = 45
stop_button = widgets.Button(description='🛑 立即结束 G4 GPU 运行时', button_style='warning')
guard_button = widgets.Button(description='🛡️ 启动长程防断连护航 (45m空闲自停)', button_style='info')
stop_status = widgets.HTML(value='长程写作/共创时可点蓝色按钮保持前台心跳防 Colab 90m 断连（连续 45 分钟无推理请求会自动释放 G4 省 CU）；用完点黄色按钮立即释放。')
_guard_running = False

def stop_runtime(_=None):
    global _guard_running
    _guard_running = False
    stop_button.disabled = True
    guard_button.disabled = True
    stop_button.description = '已请求释放'
    stop_status.value = ('正在关闭服务并释放 G4 GPU。此提示断开后不再刷新；'
                         '请在“代码执行程序 → 管理会话”确认没有活动会话。')
    for name in ('qwen_server', 'tunnel_proc'):
        process = globals().get(name)
        if process is not None and process.poll() is None:
            process.terminate()
    tsctl = '/content/tsbin/tailscale'
    if os.path.exists(tsctl):
        try:
            subprocess.run([tsctl, '--socket=/var/run/tailscale/tailscaled.sock', 'down'],
                           timeout=5, capture_output=True)
        except Exception as error:
            print('节点下线未确认，将直接释放运行时：', type(error).__name__)
    try:
        runtime.unassign()
    except Exception as error:
        stop_button.disabled = False
        stop_button.description = '重试释放 GPU'
        stop_status.value = ('<b>释放请求失败：</b>' + escape(str(error)) +
                             '<br>请重试，或使用“代码执行程序 → 断开连接并删除运行时”。')

def start_guard(_):
    global _guard_running
    if _guard_running:
        return
    _guard_running = True
    guard_button.disabled = True
    guard_button.description = '🛡️ 长程护航运行中...'
    def _loop():
        last_active = time.monotonic()
        last_tokens = -1
        while _guard_running:
            try:
                slots = requests.get('http://127.0.0.1:8081/slots', timeout=5).json()
                busy = any(s.get('is_processing') for s in slots)
                cur_tokens = sum(int(s.get('n_past', 0)) for s in slots)
                if busy or (last_tokens != -1 and cur_tokens != last_tokens):
                    last_active = time.monotonic()
                last_tokens = cur_tokens
                idle_min = (time.monotonic() - last_active) / 60.0
                if idle_min >= IDLE_LIMIT_MIN:
                    stop_status.value = f'<b>已连续空闲 {idle_min:.0f} 分钟，触发自动停机释放 G4 GPU 省 CU...</b>'
                    stop_runtime()
                    return
                stop_status.value = f'<b>🛡️ 长程护航生效中：</b>槽位状态={"🔥 推理中" if busy else "🟢 待命"} | 当前缓存={cur_tokens} tokens | 已空闲={idle_min:.1f}/{IDLE_LIMIT_MIN} 分钟'
            except Exception as e:
                stop_status.value = f'<b>护航探测异常：</b>{escape(str(e))}'
            time.sleep(30)
    threading.Thread(target=_loop, daemon=True).start()

stop_button.on_click(stop_runtime)
guard_button.on_click(start_guard)
display(widgets.VBox([widgets.HBox([guard_button, stop_button]), stop_status]))
"""

        stop_md = """**结束状态与用量**

释放 G4 GPU 后，右上角显示“重新连接”表示已断开；进入 **代码执行程序 → 管理会话**，显示 **没有正在进行的会话** 即表示 G4 已释放。

计费按运行时挂着的时间算，空闲一样扣。Colab G4（RTX PRO 6000 Blackwell 96GB）约 **8.71–10.05 计算单元/小时**。

本地提示：`python scripts/colab_meter.py status` 实时查 CU 余额与燃烧率；`python scripts/colab_meter.py stop --all` 强杀全部残留实例并打印双轨 CU 账单。
"""

        switch_cells = []
        switch_entry = None
        if with_switch:
            sw_code, switch_entry = _build_switch_code_entry(spec, config)
            switch_cells = [{'cell_type': 'code', 'metadata': {'id': 'hot-switch'}, 'source': _lines(sw_code), 'execution_count': None, 'outputs': []}]

        nb = {
            'nbformat': 4,
            'nbformat_minor': 0,
            'metadata': {
                'colab': {
                    'provenance': [],
                    'gpuType': 'G4',
                    'machine_shape': 'hm',
                },
                'accelerator': 'GPU',
                'kernelspec': {
                    'display_name': 'Python 3',
                    'name': 'python3',
                },
                'language_info': {
                    'name': 'python',
                },
            },
            'cells': [
                {'cell_type': 'markdown', 'metadata': {'id': 'overview'}, 'source': _lines(overview_md)},
                {'cell_type': 'code', 'metadata': {'id': 'persistent-setup'}, 'source': list(setup['lines']), 'execution_count': None, 'outputs': []},
                {'cell_type': 'code', 'metadata': {'id': 'inspect-props'}, 'source': _lines(inspect_code), 'execution_count': None, 'outputs': []},
                {'cell_type': 'code', 'metadata': {'id': f'verify-{slug}'}, 'source': _lines(verify_code), 'execution_count': None, 'outputs': []},
                *switch_cells,
                {'cell_type': 'code', 'metadata': {'id': 'stop-runtime'}, 'source': _lines(stop_code), 'execution_count': None, 'outputs': []},
                {'cell_type': 'markdown', 'metadata': {'id': 'stop-status-help'}, 'source': _lines(stop_md)},
            ],
        }

        for cell in nb['cells']:
            if cell['cell_type'] != 'code':
                continue
            cid = cell['metadata'].get('id')
            if cid == 'persistent-setup':
                continue  # already ast.parse'd and _assert_prod_startup-checked in _build_setup_entry
            if cid == 'stop-runtime':
                if 'stop-runtime' not in cache['static_ast']:
                    ast.parse(''.join(cell['source']))
                    cache['static_ast'].add('stop-runtime')
                continue
            if cid == 'hot-switch' and switch_entry is not None:
                if not switch_entry['parsed']:
                    ast.parse(''.join(cell['source']))
                    switch_entry['parsed'] = True
                else:
                    ast.parse(''.join(cell['source'][:2]))
                continue
            ast.parse(''.join(cell['source']))

        return nb


SWITCH_TEMPLATE = r"""# 热切换模型：不释放 G4，停掉当前模型、清掉它的文件，再执行目标模型的一键启动（权重重新下载，约 2–4 分钟）
TARGET = __DEFAULT__  # @param __OPTIONS__
import os, shutil, signal, subprocess, time
from pathlib import Path
import requests

SWITCH = __PAYLOAD__

def _llama_pids():
    pids = []
    for procdir in Path('/proc').iterdir():
        if not procdir.name.isdigit():
            continue
        try:
            args = (procdir / 'cmdline').read_bytes().decode(errors='replace').split('\0')
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
        if not args or not args[0]:
            continue
        name = Path(args[0]).name
        if name == 'llama-server' or (name == 'strata' and '--pack' in args) or (any(a.endswith('serve/server.py') for a in args) and '8081' in args):
            pids.append(int(procdir.name))
    return pids

def _switch():
    if TARGET not in SWITCH:
        raise ValueError('未知模型 %s，可选：%s' % (TARGET, ', '.join(SWITCH)))
    info = SWITCH[TARGET]
    try:
        served = [m['id'] for m in requests.get('http://127.0.0.1:8081/v1/models', timeout=5,
                  headers={'Authorization': 'Bearer ' + globals().get('KEY', '')}).json()['data']]
    except Exception:
        served = []
    if globals().get('SPEC', {}).get('slug') == TARGET and info['alias'] in served:
        print('%s 已在运行且健康，无需切换。' % info['alias'])
        return False
    gpu_mib = int(subprocess.getoutput('nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits').split()[0])
    if gpu_mib < info['min_vram_mib']:
        raise RuntimeError('当前显卡 %.0f GiB，跑不了 %s（至少 %.0f GiB），未做任何改动。'
                           % (gpu_mib / 1024, info['alias'], info['min_vram_mib'] / 1024))
    pgid_file = Path('/content/.llm_8081.pgid')
    if pgid_file.exists():
        try:
            pgid = int(pgid_file.read_text(encoding='utf-8').strip())
            if pgid > 1 and pgid != os.getpgrp():
                os.killpg(pgid, signal.SIGTERM)
        except Exception:
            pass
    for pid in _llama_pids():
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    old = globals().get('qwen_server')
    if old is not None:
        try:
            old.wait(timeout=60)
        except Exception:
            pass
    deadline = time.monotonic() + 60
    while _llama_pids() and time.monotonic() < deadline:
        time.sleep(1)
    if pgid_file.exists():
        try:
            pgid = int(pgid_file.read_text(encoding='utf-8').strip())
            if pgid > 1 and pgid != os.getpgrp():
                os.killpg(pgid, signal.SIGKILL)
        except Exception:
            pass
        pgid_file.unlink(missing_ok=True)
    for pid in _llama_pids():
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    deadline = time.monotonic() + 20
    while _llama_pids() and time.monotonic() < deadline:
        time.sleep(1)
    if _llama_pids():
        raise RuntimeError('旧推理服务杀不掉，切换中止（文件未删）。请用停机按钮释放运行时后重来。')
    globals()['qwen_server'] = None
    target_root = Path(info['root_dir'])
    target_root.mkdir(parents=True, exist_ok=True)
    for slug, other in SWITCH.items():
        if slug == TARGET:
            continue
        for base in ('/dev/shm', '/var/colab'):
            shutil.rmtree(Path(base) / slug, ignore_errors=True)
        old_root = Path(other['root_dir'])
        if (old_root / 'llama-dist').is_dir() and not (target_root / 'llama-dist').exists():
            shutil.move(str(old_root / 'llama-dist'), str(target_root / 'llama-dist'))
        shutil.rmtree(old_root, ignore_errors=True)
    time.sleep(3)
    print('已停掉旧模型并清空其内存盘与本地文件，开始启动 %s ...' % info['alias'], flush=True)
    return True

if _switch():
    exec(compile(SWITCH[TARGET]['code'], '<switch:%s>' % TARGET, 'exec'), globals())
    print('切换完成：客户端里把模型名换成 %s；上方“查看配置”和“调试用全链路验收”两格会自动跟着新模型。' % SWITCH[TARGET]['alias'], flush=True)
"""


def _build_switch_code_entry(spec: dict, config: dict) -> tuple[str, dict]:
    with _build_cache_scope() as cache:
        cfg_vals = _config_setup_key(config, cache)
        models_key = tuple((slug, json.dumps(other, sort_keys=True, ensure_ascii=False)) for slug, other in MODELS.items())
        sw_key = (cfg_vals, models_key)
        sw_entry = cache['switch'].get(sw_key)
        if sw_entry is None:
            payload = {}
            for slug, other in MODELS.items():
                setup = _build_setup_entry(other, config)
                payload[slug] = {
                    'alias': other['alias'],
                    'root_dir': other['root_dir'],
                    'min_vram_mib': other['min_vram_mib'],
                    'code': setup['src'],
                }
            sw_entry = {'payload_repr': repr(payload), 'parsed': False}
            cache['switch'][sw_key] = sw_entry
        options = [s for s in MODELS if s != spec['slug']] + [spec['slug']]
        code = (SWITCH_TEMPLATE
                .replace('__DEFAULT__', repr(options[0]))
                .replace('__OPTIONS__', json.dumps(options))
                .replace('__PAYLOAD__', sw_entry['payload_repr']))
        return code, sw_entry


def build_switch_code(spec: dict, config: dict) -> str:
    return _build_switch_code_entry(spec, config)[0]


def generate_one(slug: str, argv: list[str] | None = None) -> tuple[dict, str]:
    argv = sys.argv[1:] if argv is None else argv
    spec = ALL_MODELS[slug]
    if spec['drive_key'] not in FIELDS:
        FIELDS[spec['drive_key']] = (spec['env_key'], spec['placeholder'])
    config, sanitized, output_dir, sources = load_config(argv)
    report(config, sanitized, sources)
    guard_sync(sanitized, sources, config)

    with _build_cache_scope() as cache:
        nb = build_notebook_dict(spec, config)
        setup_src = ''.join(next(c['source'] for c in nb['cells'] if c['metadata'].get('id') == 'persistent-setup'))
        cached = next((e for e in cache['setup'].values() if e['src'] == setup_src), None)
        if cached is not None:
            prod_urls = cached['prod_urls']
            _selftest_boot_fp(setup_src, tree=cached['tree'])
        else:
            prod_urls = _assert_prod_startup(setup_src, spec)
            _selftest_boot_fp(setup_src)
    print('Prod-path HTTP (no /props):', prod_urls)
    nb_json = json.dumps(nb, ensure_ascii=False, indent=1) + '\n'
    output_dir.mkdir(parents=True, exist_ok=True)
    nb_path = output_dir / spec['notebook']
    nb_path.write_text(nb_json, encoding='utf-8', newline='')
    print('Generated:', nb_path)

    mirror_dir = None if sanitized else drive_mirror_dir(config, argv)
    default_outputs = (ROOT_DIR / 'notebooks' / 'private', ROOT_DIR / 'notebooks')
    if mirror_dir and '--sync-colab' not in argv and output_dir in default_outputs and mirror_dir.exists():
        drive_nb = mirror_dir / spec['notebook']
        drive_nb.write_text(nb_json, encoding='utf-8', newline='')
        assert drive_nb.read_bytes() == nb_path.read_bytes()
        sha = hashlib.sha256(drive_nb.read_bytes()).hexdigest()
        print('Mirrored to Drive:', drive_nb, 'SHA-256:', sha[:16] + '...')

    drive_id = _ensure_drive_id(spec, config, sanitized)
    sync_requested(nb, drive_id, label=slug)
    return nb, drive_id


def _magpie_launcher() -> tuple[str, ...] | None:
    """How to run the Magpie CLI from here: argv prefix, or None when it is not installed.

    A `magpie` on PATH that Windows can execute (.exe/.cmd/.bat, or any file on POSIX) is called directly. An
    extensionless sh shim (Git Bash installs one) is reached through `bash -lc`, but only after the shell itself
    confirms `command -v magpie`, so a WSL launcher named bash.exe never gets a say.
    """
    exe = shutil.which('magpie')
    if exe and (os.name != 'nt' or Path(exe).suffix.lower() in ('.exe', '.cmd', '.bat', '.com')):
        return (exe,)
    bash = shutil.which('bash')
    if bash:
        try:
            probe = subprocess.run([bash, '-lc', 'command -v magpie'], capture_output=True, text=True, timeout=30)
        except (OSError, subprocess.TimeoutExpired):
            return None
        if probe.returncode == 0 and probe.stdout.strip():
            return (bash, '-lc')
    return None


def _run_magpie(launcher: tuple[str, ...], *args: str, **kw) -> subprocess.CompletedProcess:
    if launcher[-1] == '-lc':
        argv = [*launcher, 'magpie ' + shlex.join(args)]
    else:
        argv = [*launcher, *args]
    return subprocess.run(argv, **kw)


def model_magpie_spec(spec: dict) -> dict:
    """Canonical Magpie metadata exported into runners and applied when a model loads."""
    ctx = int(spec.get('context') or CONTEXT_TOKENS)
    return {
        'context': ctx,
        'max_output': int(min(65_536, ctx // 2)),
        'vision': bool(any(f.get('role') == 'mmproj' for f in spec.get('files') or ())),
        'reasoning': '' if spec.get('template_family') == 'generic' else (spec.get('magpie_reasoning') or 'low,medium,high,xhigh'),
    }


def _magpie_spec_aliases(launcher: tuple[str, ...], provider: str) -> list[str]:
    prefix = provider + '/'
    specs = _run_magpie(launcher, 'model', 'specs', capture_output=True, text=True, encoding='utf-8', check=True).stdout
    found = []
    for line in specs.splitlines():
        parts = line.split()
        if parts and parts[0].startswith(prefix):
            model_id = parts[0][len(prefix):]
            if model_id and model_id != '*' and model_id not in found:
                found.append(model_id)
    return found


def _magpie_exposed_aliases(launcher: tuple[str, ...], provider: str) -> list[str]:
    prefix = provider + '/'
    shown = _run_magpie(launcher, 'provider', provider, capture_output=True, text=True, encoding='utf-8', check=True).stdout
    found = []
    for line in shown.splitlines():
        parts = line.split()
        if parts and parts[0].startswith(prefix):
            model_id = parts[0][len(prefix):]
            if model_id and model_id != '*' and model_id not in found:
                found.append(model_id)
    return found


def _probe_active_model_alias(config: dict) -> str | None:
    """Return the alias currently served on Tailscale, '' when confirmed offline/unloaded, or None when unconfigured."""
    fqdn = (config.get('tailnet_fqdn') or '').strip()
    if is_placeholder(fqdn):
        return None
    import urllib.error as _ue
    import urllib.request as _ur

    opener = _ur.build_opener(_ur.ProxyHandler({}))
    base = f'http://{fqdn}:443'
    try:
        with opener.open(base + '/health', timeout=4) as resp:
            if resp.status != 200:
                return ''
            body = json.loads(resp.read().decode('utf-8') or '{}')
            if isinstance(body, dict) and body.get('loaded') is False:
                return ''
    except (_ue.HTTPError, _ue.URLError, TimeoutError, OSError, ValueError):
        return ''
    headers = {}
    api_key = (config.get('api_key') or '').strip()
    if api_key and not is_placeholder(api_key):
        headers['Authorization'] = 'Bearer ' + api_key
    try:
        req = _ur.Request(base + '/v1/models', headers=headers)
        with opener.open(req, timeout=4) as resp:
            data = json.loads(resp.read().decode('utf-8') or '{}').get('data') or []
            if data and isinstance(data[0], dict):
                return str(data[0].get('id') or '').strip()
    except (_ue.HTTPError, _ue.URLError, TimeoutError, OSError, ValueError):
        return ''
    return ''


def sync_magpie_models(provider: str, active_alias: str | None = None, *, config: dict | None = None) -> str:
    """Align Magpie provider `provider` with the single model currently loaded on the GPU (or none).

    Pass `active_alias=''` to clear exposed models and stale per-model specs, a model alias to expose
    only that model with its spec, or `None` to probe the live Tailscale endpoint. Wildcard `<provider>/*`
    specs are left untouched.
    """
    if not provider or is_placeholder(provider):
        print('magpie_provider is not set (.secrets.json or MAGPIE_PROVIDER): skipped --sync-magpie. '
              'Set it to the id of the Magpie provider that points at this service.')
        return 'off'
    launcher = _magpie_launcher()
    if launcher is None:
        print('Magpie CLI not found on PATH; skipped --sync-magpie (it is an optional gateway, nothing else depends on it).')
        return 'off'
    if active_alias is None:
        cfg = config if config is not None else load_config([])[0]
        active_alias = _probe_active_model_alias(cfg)
        if active_alias is None:
            print('tailnet_fqdn is not set; skipped --sync-magpie (cannot probe which model is loaded).')
            return 'off'
    active_alias = active_alias.strip()
    spec_aliases = _magpie_spec_aliases(launcher, provider)
    # Single-slot Colab G4 serves one model at a time on /v1/models; list=off prevents Magpie's
    # periodic refresh from fighting explicit load/unload sync.
    _run_magpie(launcher, 'provider', 'set', provider, 'list=off', capture_output=True, check=False)
    if active_alias:
        by_alias = {m['alias']: m for m in {**ARCHIVED_MODELS, **listed_models()}.values()}
        _run_magpie(launcher, 'provider', 'models', provider, active_alias, check=True)
        spec = by_alias.get(active_alias)
        if spec is not None:
            ms = model_magpie_spec(spec)
            _run_magpie(
                launcher, 'model', 'spec', f'{provider}/{active_alias}',
                '--context', str(ms['context']),
                '--output', str(ms['max_output']),
                '--vision', 'on' if ms['vision'] else 'off',
                '--reasoning', ms['reasoning'] if ms['reasoning'] else 'auto',
                check=True,
            )
        stale = [a for a in spec_aliases if a != active_alias]
    else:
        _run_magpie(launcher, 'provider', 'models', provider, 'none', check=True)
        stale = spec_aliases
    for old in stale:
        _run_magpie(launcher, 'model', 'spec', f'{provider}/{old}', '--reset', capture_output=True, check=False)
    return 'done'


def probe_hf_repo(repo_id: str, rev: str = 'main') -> None:
    """Pre-flight HF GGUF inspector: prints pinned rev, LFS sizes/sha256, GGUF tensor count, PLE vs GPU trunk, and chat template."""
    import struct as _st
    import urllib.request as _ur

    api_url = f'https://huggingface.co/api/models/{repo_id}/revision/{rev}?blobs=true'
    req = _ur.Request(api_url, headers={'User-Agent': 'Mozilla/5.0'})
    with _ur.urlopen(req, timeout=20) as resp:
        data = json.loads(resp.read().decode('utf-8'))
    pinned_rev = data.get('sha', rev)
    print(f'repo: {repo_id} @ {pinned_rev}')
    for s in data.get('siblings', []):
        rfn = s.get('rfilename', '')
        if not rfn.endswith('.gguf'):
            continue
        size = int(s.get('size') or 0)
        lfs = s.get('lfs') or {}
        sha = lfs.get('sha256') or lfs.get('oid') or ''
        info_extra = ''
        try:
            rurl = f'https://huggingface.co/{repo_id}/resolve/{pinned_rev}/{rfn}'
            rreq = _ur.Request(rurl, headers={'Range': 'bytes=0-16777215', 'User-Agent': 'Mozilla/5.0'})
            with _ur.urlopen(rreq, timeout=20) as rr:
                buf = rr.read()
            if buf[:4] == b'GGUF':
                _, n_tensors, n_kv = _st.unpack_from('<IQQ', buf, 4)
                has_tmpl = b'tokenizer.chat_template' in buf
                has_ple = b'per_layer_token_embd.weight' in buf
                info_extra = f' | n_tensors={n_tensors} n_kv={n_kv} tmpl={has_tmpl} ple={has_ple}'
        except Exception as exc:
            info_extra = f' | header_err={type(exc).__name__}'
        print(f'  {rfn} | {size:_} B ({size / (1024**3):.2f} GiB) | sha256={sha}{info_extra}')


YOGA_RUNNERS_NAME = 'colab_kernel_runners.json'
YOGA_MCP_BRIDGE_NAME = 'local_mcp_bridge.json'


def yoga_runners_path() -> Path:
    """Where Colab-yoga reads its runners.

    $COLAB_YOGA_DIR/colab_kernel_runners.json when set; else %LOCALAPPDATA%/Colab-yoga/colab_kernel_runners.json
    when LOCALAPPDATA is set; on macOS, ~/Library/Application Support/Colab-yoga/colab_kernel_runners.json;
    otherwise the default install dir ~/AppData/Local/Programs/Colab-yoga (or XDG_DATA_HOME/Programs/Colab-yoga).
    """
    base = os.environ.get('COLAB_YOGA_DIR')
    if base:
        return Path(base) / YOGA_RUNNERS_NAME
    local = os.environ.get('LOCALAPPDATA')
    if local:
        return Path(local) / 'Colab-yoga' / YOGA_RUNNERS_NAME
    if sys.platform == 'darwin':
        return Path.home() / 'Library/Application Support' / 'Colab-yoga' / YOGA_RUNNERS_NAME
    if sys.platform != 'win32':
        xdg = os.environ.get('XDG_DATA_HOME') or str(Path.home() / '.local/share')
        return Path(xdg) / 'Programs' / 'Colab-yoga' / YOGA_RUNNERS_NAME
    return Path.home() / 'AppData/Local' / 'Programs' / 'Colab-yoga' / YOGA_RUNNERS_NAME


def _yoga_dir_created_on_demand() -> bool:
    """True when the default runners dir is created if missing: COLAB_YOGA_DIR, non-empty LOCALAPPDATA,
    or macOS when ~/Library/Application Support exists."""
    if os.environ.get('COLAB_YOGA_DIR') or os.environ.get('LOCALAPPDATA'):
        return True
    if sys.platform == 'darwin':
        return (Path.home() / 'Library/Application Support').is_dir()
    return False


def yoga_legacy_runner_copies(primary: Path) -> list[Path]:
    """Older runners files Colab-yoga might read alongside or before the primary one; refreshed only when already present.

    <local>/Programs/Colab-yoga/colab_kernel_runners.json and the "appDir" of <local>/Colab-yoga/install.json,
    each only when a runners file already sits there so no extra key-bearing copy is created. Empty with COLAB_YOGA_DIR.
    """
    if os.environ.get('COLAB_YOGA_DIR'):
        return []
    local = os.environ.get('LOCALAPPDATA') or (str(Path.home() / 'Library/Application Support') if sys.platform == 'darwin' else '')
    if not local:
        return []
    found = []
    programs_file = Path(local) / 'Programs' / 'Colab-yoga' / YOGA_RUNNERS_NAME
    if programs_file.is_file():
        found.append(programs_file)
    try:
        app_dir = json.loads((Path(local) / 'Colab-yoga' / 'install.json').read_text(encoding='utf-8')).get('appDir')
    except (OSError, ValueError, AttributeError):
        app_dir = None
    if isinstance(app_dir, str) and app_dir.strip() and (Path(app_dir) / YOGA_RUNNERS_NAME).is_file():
        found.append(Path(app_dir) / YOGA_RUNNERS_NAME)
    unique = []
    for path in found:
        if os.path.normcase(os.path.abspath(path)) != os.path.normcase(os.path.abspath(primary)) and path not in unique:
            unique.append(path)
    return unique


def _write_whole(path: Path, text: str) -> None:
    """Colab-yoga reads the file at any moment: it gets the old one or the new one, never a part."""
    tmp = path.with_name(f'{path.name}.{os.getpid()}.tmp')
    try:
        tmp.write_text(text, encoding='utf-8', newline='')
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def export_yoga_runners(config: dict, out_path: Path | None = None) -> bool:
    """Export headless cell-1 runner scripts for every listed model (listed_models) to Colab-yoga's install directory.

    The default target (yoga_runners_path) is created on demand when COLAB_YOGA_DIR or LOCALAPPDATA is set;
    an explicit out_path, or a default without either variable, is skipped with a hint when its directory
    does not exist. Needs no settings at all: without the Tailscale ones the runners leave Tailscale out.
    Refused, naming the fields, when only some of those are set, since "Exported ..." is what callers take as
    success. On success the default export also refreshes
    yoga_legacy_runner_copies(), and every export writes local_mcp_bridge.json next to the runners.
    Returns True only when the file was written.
    """
    dst = out_path or yoga_runners_path()
    create = out_path is None and _yoga_dir_created_on_demand()
    if not create and not dst.parent.exists():
        install_hint = ('~/Library/Application Support/Programs/Colab-yoga'
                        if sys.platform == 'darwin' else r'%LOCALAPPDATA%\Programs\Colab-yoga')
        print(f'Colab-yoga not installed ({dst.parent} missing); skipped exporting runners. '
              f'Install it to {install_hint}, or unzip it anywhere and set COLAB_YOGA_DIR to that '
              'folder, then re-run `python -X utf8 scripts/colab_kernel.py --runners-only`. '
              'Optional app: https://github.com/incredible404-rgb/Colab-yoga')
        return False
    config, missing = runner_config(config)
    if missing:
        print(f'Refused to export Colab-yoga runners: missing {", ".join(missing)} (empty or still a <YOUR_...> '
              'placeholder in .secrets.json / environment). Fill them in, or leave all of the Tailscale values out, then '
              're-run `python -X utf8 scripts/colab_kernel.py --runners-only`.', file=sys.stderr)
        return False
    if create:
        dst.parent.mkdir(parents=True, exist_ok=True)
    marker ='就绪横幅 + WebUI 标签页 + 停机按钮'
    runners = {}
    with _build_cache_scope():
        for slug, spec in listed_models().items():
            cell = _build_setup_entry(spec, config)['src']
            cut = cell.find(marker)
            if cut > 0:
                cell = cell[:cell.rfind('\n', 0, cut) + 1]
            runners[slug] = {
                'slug': slug,
                'engine': spec.get('engine', 'llamacpp'),
                'alias': spec['alias'],
                'title': spec['title'],
                **spec.get('display', {}),
                **({'base': spec['base']} if spec.get('base') else {}),
                'root_dir': spec['root_dir'],
                'min_vram_mib': spec['min_vram_mib'],
                **model_magpie_spec(spec),
                **({} if slug in MODELS else {'added': True}),
                'files': [
                    {
                        'name': f['path'],
                        'bname': Path(f['path']).name,
                        'local_subdir': f.get('local_subdir', ''),
                        'size': f['size'],
                        'role': f['role'],
                    }
                    for f in spec['files']
                ],
                'code': cell,
            }
    text = json.dumps(runners, ensure_ascii=False, indent=2) + '\n'
    _write_whole(dst, text)
    print('Exported Colab-yoga runners to:', dst)
    for copy in ([] if out_path else yoga_legacy_runner_copies(dst)):
        try:
            _write_whole(copy, text)
            print('Refreshed older Colab-yoga runners copy:', copy)
        except OSError as err:
            print(f'Could not refresh older Colab-yoga runners copy {copy}: {err}', file=sys.stderr)
    bridge = {'script': str(Path(__file__).resolve().with_name('local_mcp.py'))}
    (dst.parent / YOGA_MCP_BRIDGE_NAME).write_text(json.dumps(bridge, ensure_ascii=False, indent=2) + '\n',
                                                    encoding='utf-8', newline='\n')
    return True


def run_single(slug: str):
    generate_one(slug)


def positional_args(args: list[str]) -> list[str]:
    """Model slugs on the command line: everything that is neither a flag nor the value of --output-dir."""
    slugs, skip = [], False
    for a in args:
        if skip:
            skip = False
        elif a == '--output-dir':
            skip = True
        elif not a.startswith('-'):
            slugs.append(a)
    return slugs


def main():
    force_utf8()
    args = sys.argv[1:]
    if '--probe-hf' in args:
        idx = args.index('--probe-hf')
        repo = args[idx + 1]
        rev = args[idx + 2] if idx + 2 < len(args) and not args[idx + 2].startswith('-') else 'main'
        probe_hf_repo(repo, rev)
        return
    if '--list' in args:
        print('Active MODELS:', ', '.join(f"{k} ({v['alias']})" for k, v in MODELS.items()))
        if USER_MODELS:
            print('Added (user_models.json):', ', '.join(f"{k} ({v['alias']})" for k, v in USER_MODELS.items()))
        if load_removed_models():
            print('Removed (removed_models.json):', ', '.join(load_removed_models()))
        print('Archived ARCHIVED_MODELS:', ', '.join(f"{k} ({v['alias']})" for k, v in ARCHIVED_MODELS.items()))
        return
    named = positional_args(args)
    runners_only = '--runners-only' in args
    if runners_only:
        if named:
            raise SystemExit('--runners-only exports all listed models and cannot be combined with model slugs: '
                             + ', '.join(named))
        if '--sanitized' in args:
            raise SystemExit('--runners-only cannot be combined with --sanitized (runners require real credentials)')
    targets = [] if runners_only else (list(MODELS.keys()) if ('--all' in args or not named) else named)
    with _build_cache_scope():
        for slug in targets:
            if slug not in ALL_MODELS:
                raise SystemExit(f'Unknown model slug: {slug}. Active: {", ".join(MODELS)} | Archived: {", ".join(ARCHIVED_MODELS)}')
            generate_one(slug, args)
        refused = False
        if '--sanitized' not in args:
            cfg, _, _, sources = load_config([])
            # A missing Colab-yoga install is a normal skip; only a refusal over half-set Tailscale values is a failure.
            refused = bool(runner_config(cfg)[1]) and (_yoga_dir_created_on_demand()
                                                           or yoga_runners_path().parent.exists())
            export_yoga_runners(cfg)
            if '--sync-magpie' in args:
                sync_magpie_models((cfg.get('magpie_provider') or '').strip(), config=cfg)
        elif '--sync-magpie' in args:
            cfg = load_config([])[0]
            sync_magpie_models((cfg.get('magpie_provider') or '').strip(), config=cfg)
    return 1 if refused else 0


if __name__ == '__main__':
    sys.exit(main() or 0)
