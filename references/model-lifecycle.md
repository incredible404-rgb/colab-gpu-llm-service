# 模型增删、归档、评测与网络入口

本文件保存新增/归档模型全流程、显存/MTP/模板红线、A/B 基准与公网/MCP 入口配置。日常命令与现役清单见 [`../SKILL.md`](../SKILL.md)。

## 1. 用链接添加（首选，不改代码）

```bash
python -X utf8 scripts/add_model.py inspect <Hugging Face 链接>   # 看哪个量化版本放得进 G4
python -X utf8 scripts/add_model.py add <链接> [--choice <id>]    # 固定 revision、登记 user_models.json 并导出 runners
python -X utf8 scripts/add_model.py remove <slug>                 # 移除（自带的也可；list 查移除项，restore 恢复）
```

最后一行输出为 JSON（`ok`、`error`）。脚本自动识别分片、视觉投影、PLE 表与内置 MTP，按显存定上下文长度、读原版 `generation_config.json`，登记在 git 忽略的 `user_models.json` 并把规格写入 runners（不生成 notebook，也不把未加载模型提前注入 Magpie；移除时仅清理 Magpie 中已存在的残留条目）。装了 Colab-yoga 且 G4 正在运行时，用其 bridge 再跑一次 `push_runners` 即可热识别新模型。

## 2. 进仓库新增模型四步法（外置 MTP / `--n-cpu-moe` / 自定义模板）

模型声明分置 [`../scripts/colab_kernel.py`](../scripts/colab_kernel.py)（`MODELS`）与 [`../scripts/archived_models.py`](../scripts/archived_models.py)（`ARCHIVED_MODELS`）。

1. **HF 预检（必做，零盲猜）**：`python -X utf8 scripts/colab_kernel.py --probe-hf <hf_repo_id> [revision]`，输出固定 `rev`、字节数、LFS `sha256`、`n_tensors`、是否含 `per_layer_token_embd.weight`（PLE 表）及 `tokenizer.chat_template`。核对三条硬边界：
   - **显存红线（G4 物理显存 `95.6 GiB` / `97,887 MiB`）**：含 PLE 表时总权重减去 PLE 分片（CPU mmap 常驻 `/dev/shm`，设 `ple_shard_name` 且 `priority: 1`）得纯 GPU 主干；纯 GPU 主干 + `mmproj` + `MTP` + 262k KV 须 `≤ 92 GiB`。超大 MoE 用 `extra_server_flags: ['--n-cpu-moe', '<层数>']` 将前 N 层路由专家分流到 176 GiB 主机内存，进显存部分控在 `80–85 GiB`。
   - **MTP 草稿头红线**：主 GGUF 内置 MTP 登记 `mtp_builtin: True` 与 `mtp_n_max`（`--spec-type draft-mtp`）。外置草稿由 `--model-draft` 独立加载，必须带齐 `token_embd.weight` 与 `output_norm.weight`（看 `--probe-hf` 的 `n_tensors`）。
   - **模板族（`template_family`）与转义红线**：`'qwen38_fn'`（剥离 Unsloth `high -> xhigh` 再打四档中文思考补丁）、`'qwen4'`（映射 `medium` 到原生 `high`）、`'gemma4'`（`enable_thinking` 默认改 true）、`'glm5_next'` / `'qwen35'` / `'nemotron'`。在 `colab_kernel.py` 的 `oneclick_code = f"""..."""` 中新增模板匹配字符串时，Jinja 里的 `\n` 必须写成 **4 个反斜杠 `\\\\n`**。
2. **登记进 `MODELS`**：新增 `<slug>`（`base` 填最初基模 HF 仓库名供 Colab-yoga 归类），按需新增薄入口 `scripts/make_<name>_notebook.py` 与 `references/<name>.md`。`drive_key` 由 `generate_one` 自动注册并写入 `.secrets.json`，无需手改 `secrets_config.py`。
3. **跑本地单测**：`cd scripts && python -X utf8 -m unittest discover -p "test_*.py" -v`（覆盖全部 `MODELS`/`ARCHIVED_MODELS` AST 语法、生产零探针、启动指纹、模板补丁与文档同步校验）。
4. **一键生成并分发**：`python -X utf8 scripts/colab_kernel.py --all`（只导 Colab-yoga runners 用 `--runners-only`；二者均不会把未加载模型灌进 Magpie，runners 内自带上下文/最大输出/视觉/推理档元数据供 Colab-yoga 在加载时动态注入）。需要按当前在线模型手工对齐 Magpie 时显式加 `--sync-magpie`（无模型在线时清空暴露列表与单模型 spec），随后核验 `magpie providers` / `magpie models`。Colab 会话在跑时不要重跑生成；跑完 `git status` 确认无私有构建进暂存。

## 3. 归档与恢复

- **归档**：把条目从 `MODELS` 移到 `ARCHIVED_MODELS`，移走对应 `make_*_notebook.py`，重跑 `colab_kernel.py --all`（如该模型正暴露在 Magpie 中，加 `--sync-magpie` 一并清理）。
- **临时运行归档模型**：直接 `python -X utf8 scripts/colab_cli.py start <archived-slug>`。
- **恢复为现役**：移回 `MODELS`，重跑 `colab_kernel.py --all`。

## 4. A/B 基准与网络入口

- **A/B 基准（[`../scripts/bench_ab.py`](../scripts/bench_ab.py)）**：调 MTP 步数、KV 类型、量化或 ubatch 时对在跑服务执行 `decode`、`recall`（8k/32k/128k/216k）、`tools`（48 次工具调用）与 `compare a.json b.json`。上线门槛：`recall` 全过、`tools` 0 失败。
- **网络入口与本机 MCP 桥**：日常走 Tailscale Service（默认 `svc:qwen`，仅 tailnet 私网可见，默认不鉴权以支持 WebUI 免密即开）；配置 `local_tailscale_ip` 时经 SOCKS5 反连本机 `<local_tailscale_ip>:3426` 的 `local_mcp.py` 工具桥（专用 Bearer 令牌，本机只绑 `127.0.0.1` 与该 Tailscale IP），其中 llama.cpp 传 `--ui-mcp-proxy-allow-private-urls`，Strata 写 `trusted_origins` 与 `mcp_servers`（令牌仅 VM 运行时读取）。详情见 [`tailscale-serve.md`](tailscale-serve.md)；公网暴露必须按 [`secure-remote-service.md`](secure-remote-service.md) 启用 `--api-key-file`。
