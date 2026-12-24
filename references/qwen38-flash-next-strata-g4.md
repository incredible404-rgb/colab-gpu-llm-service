# Qwen3.8-Flash-Next 双引擎与高位宽配置（Strata v0.2.40 + llama.cpp b13665 on Colab G4）

单张 Colab G4（RTX PRO 6000 Blackwell `95.6 GiB` 显存 + `176 GiB` DDR5 无 Swap + `~236–253 GB` 本地盘 + PCIe Gen5 `56.9 GB/s` H2D）同时支持 **Strata**（动态热专家显存池 + 176 GiB DDR5 混存 + `DFlash2` 块投机）和 **`llama.cpp b13665`**（`--moe-cache-fit` 原生专家缓存 + MTP）。

## 登记档位一览

| slug | 引擎 | 权重来源与量化 | 下载体积 | 关键策略 |
|---|---|---|---|---|
| `qwen38-huihui-v2-q5-strata`（默认） | Strata `v0.2.40` | [`huihui-ai/Huihui-Qwen3.8-Flash-Next-abliterated-v2-GGUF`](https://huggingface.co/huihui-ai/Huihui-Qwen3.8-Flash-Next-abliterated-v2-GGUF) `unsloth-UD-Q5_K_XL` | `158.29 GB` + `0.91 GB` 视觉 | 全部 `ffn_down_exps` 与 `50.66 GiB` PLE 升至 `Q8_0`；`STRATA_MMQ_KQ=1` + `DFlash2`（Blackwell `--spec 8 --draft-conf 0.55`） |
| `qwen38-heretic2-q8-strata` | Strata `v0.2.40` | [`spiritfather/Qwen3.8-Flash-Next-heretic-2-GGUF`](https://huggingface.co/spiritfather/Qwen3.8-Flash-Next-heretic-2-GGUF) `Q8_0` | `188.21 GB` + `0.91 GB` 视觉 | 无损 8-bit 满血；`--resident-budget-gib 56`（176 GiB 无 Swap 机内存护栏）+ `--prefill 8192` + `DFlash2` |
| `qwen38-huihui-v2-q5` | `llama.cpp b13665` | 同上 `unsloth-UD-Q5_K_XL` + `MTP/mtp-Qwen3.8-Flash-Next-Q4_K_M.gguf` | `158.29 GB` + `3.69 GB` | `--moe-cache-fit` 自动把超显存专家放入 176 GiB 内存、热点留在 96 GB 显存；保留 `llama-server` 全套 WebUI |
| `qwen38-huihui-v2-strata` | Strata `v0.2.40` | 同上 `unsloth-UD-Q4_K_XL-V2` | `111.33 GB` + `0.91 GB` 视觉 | 全部 24,576 个专家常驻 96 GB 显存，`26.8 GiB` PLE 常驻内存；冷启动最快 |
| `qwen38-huihui-v2` | `llama.cpp b13665` | 同上 `unsloth-UD-Q4_K_XL-V2` + MTP | `111.33 GB` + `3.69 GB` | 经典全显存基线，见 [`qwen38-flash-next-huihui-v2-g4.md`](qwen38-flash-next-huihui-v2-g4.md) |

## Strata 运行时架构细节

- **预编译包零编译冷启**：控制端 `strata-control-0.1.92-linux-x86_64.tar.gz`（自带独立 CPython 3.12 与全部依赖、`serve/server.py`、`tools/iq_pack.py`、`data/expert-profile.bin`、`data/draft_vocab.bin`）+ CUDA 引擎 `strata-engine-0.1.91`（驱动 `>= 580.65` 自动选 `cuda13`，否则 `cuda12`，内置 `strata` 与 `strata-vision`）+ `340 MB` `DFlash2` 预打包草稿，统一缓存于 `/content/strata-dist/`，模型热切换不重复下载。
- **四档中文思考模板**：运行 `iq_pack.py --compat-bf16` 生成兼容稠密包后，将 `colab_kernel.py` 打好四档中文 `effort_prompts` 的模板覆写到 `pack/tokenizer/chat_template.jinja`，并在 `strata-config.json` 中设 `"effort_position": "start"` 交由模板原生渲染。
- **Colab cgroup2 挂载偏移自愈与 `--ple-io anon` 门控（#5196）**：Google Colab 把进程 cgroup 写成 `0::/../../jupyter-children` 而真实 `cgroup2` 挂载在 `/var/colab/cgroup/jupyter-children`，官方 Strata `0.1.91` 的 `FileExpertSource` 因此把 `--resident-budget-gib 56` 退化为 `0.00 GiB`（`pcie_frac=0.00`，冷专家抖动掉到 `5.3 tok/s`）。当预设带 `--resident-budget-gib` 且检测到该 cgroup 偏移时，`prepare_strata()` 在后台与权重下载并行（`/tmp/strata-cgroup-build`，单编当前 GPU `sm_XX-real`）给 `v0.2.39` 的 `expert_source.cpp` 打上 `mountinfo` 补丁、原子替换 `strata` 并写入 `.cgroup-patch` 标记（热切到 Q8 也会复检）。**仅当**偏移成立、存在 `--resident-budget-gib` 且 `.cgroup-patch` 校验通过时，才注入 `--ple-io anon`（把 `50.66 GiB` PLE 放进匿名内存，规避 `14 MB/s` 的 `O_DIRECT` 读盘）；补丁失败则保留官方二进制且绝不启用 `--ple-io anon`。上游 `Niko1221/Strata` 合并修复后可删去该自编译分支。
- **Colab-yoga / 保活 / Tailscale 协同**：Strata 监听 `127.0.0.1:8081` 并原样暴露 `/health`（含 `loaded` 标志）、`/v1/models`（含 `meta.n_ctx`）、`/slots` 与 `/v1/status`（含 `activity.requests` / `in_flight` / `last_request_at`），写入统一进程组文件 `/content/.llm_8081.pgid`，并把 Tailscale Service 地址加入 `trusted_origins`，供 WebUI 与本机 MCP 桥通过。
- **本机 MCP 令牌边界**：私有 notebooks 与 `colab_kernel_runners.json` 永不写入 `local_mcp` Bearer 令牌；仅在 VM 运行时若存在 `LOCAL_MCP_TOKEN` 环境变量或 `/content/.local_mcp_token`，才写入仅 VM 可读（`0600`）的 `strata-config.json`。

## 锁定的分片与 SHA-256

### `huihui-ai/Huihui-Qwen3.8-Flash-Next-abliterated-v2-GGUF` @ `cbc7fba13f1939ac3fa42b18d77ccf43847d74ef` (`unsloth-UD-Q5_K_XL`)

- `00001-of-00006.gguf`: `10_946_624` B, `6c537059d79c060aeb9a942f23a2d21a1b56360c8c27b9ab380539fa4c476eb2`
- `00002-of-00006.gguf`: `682_434_912` B, `494ca4ed3dbf97bc28da88af3890b8877b9032f909812d00c0526a9ca5e91d2e`
- `00003-of-00006.gguf` (Q8_0 PLE): `54_400_261_312` B, `34efd79a80a1ce540a517a5d56171924b66ce1c38b04c904f17ad6d8ef17cf20`
- `00004-of-00006.gguf`: `49_990_245_824` B, `d9c78b3c1d22e434feddb91bcb32f3641fc830285618a0e534e8757521130bcc`
- `00005-of-00006.gguf`: `49_882_416_192` B, `ea750364f06cd685634a31619009afb2656f6a62a6d72270e25d4990963e08ad`
- `00006-of-00006.gguf`: `3_320_101_792` B, `8cc8aaa3a3b45fdc04d921caeb4039b73b39c6878fe9d7046b5d4276d0fbc96a`

### `spiritfather/Qwen3.8-Flash-Next-heretic-2-GGUF` @ `2ae5f8f6343d9b845271662ef5db36dc71b24e6f` (`Q8_0`)

- `00001-of-00006.gguf`: `10_945_472` B, `56b6299a3b99d438e0309cca6c9a707c1fd461fbf318afc41e66f4b2586ea3a3`
- `00002-of-00006.gguf`: `682_434_912` B, `494ca4ed3dbf97bc28da88af3890b8877b9032f909812d00c0526a9ca5e91d2e`
- `00003-of-00006.gguf` (Q8_0 PLE): `54_400_261_312` B, `34efd79a80a1ce540a517a5d56171924b66ce1c38b04c904f17ad6d8ef17cf20`
- `00004-of-00006.gguf`: `47_655_444_960` B, `7626ded0181711cc971bb774caaaafe0b8785809aa5ba9065d7ab981065461d8`
- `00005-of-00006.gguf`: `47_793_459_520` B, `b17a55095c3746cb04b1735ebc115e88f744fffe7800d2d80cc5ded5c70f4565`
- `00006-of-00006.gguf`: `37_682_404_000` B, `12809262641fe062a2822e7f339f1335d6c0b6ca827a0fc98cfb7d50d0032000`
- `mmproj/mmproj-Qwen3.8-Flash-Next-heretic-2-BF16.gguf`: `907_542_976` B, `8d8c123bbec6831f53679ccd55731873b45717b96891fce4d10c65c31e527da2`
