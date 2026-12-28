# 工作原理和全部细节

中文 | [English](details.en.md)

安装和日常用法见 [README](../README.md)。这里写它怎么工作，以及旧命令和浏览器后备轨道的全部用法。

在 Google Colab 租用的 G4 GPU（RTX PRO 6000 Blackwell，96 GB 显存）上跑百 GB 级 GGUF 大模型：冷启动快，无头保活，闲置自动释放，经 Tailscale 私网固定地址访问。

整套服务可复现、私有、花费可控。单一统一内核（`scripts/colab_kernel.py`）同时驱动**两条并存轨道**：

- **主力轨道（无头 Colab CLI + 30 秒内核心跳）** — `colab_cli.py` + `colab_keepalive.py` 无需打开浏览器标签页即可分配 G4 并运行内核启动代码，通过每 30 秒一次的 `colab exec` 内核心跳（移植自 Wakeloom 本地模式）跨过 Colab CLI 的 21–35 分钟闲置回收窗口，并在连续闲置 45 分钟后自动释放实例。
- **后备轨道（浏览器 Notebook 同步 + 零 OAuth `/tun/m` 算力计费与强杀开关）** — `colab_kernel.py <slug> --sync-colab --run-cell1`、`colab_sync.py` 与 `colab_meter.py` 在已登录的浏览器会话中驱动同一份 Notebook，提供交互式 WebUI / LoRA / 模型热切换控制台、运行归档的多模型 Notebook、核对双轨 CU 账单，并在 `colab_cli.py stop --all` 移交时强制清理无名 `[?]` 幽灵会话。

Colab 运行时是一次性的，每次新会话都会清空 `/content`，因此下文的全部设计都围绕两件事展开：**快速、确定性的冷启动**，以及**绝不为没在使用的 GPU 付一分钱**。

## 核心组件一览

| 组件 | 解决的问题 |
|---|---|
| **主力轨道：** 无头 Colab CLI + 30 秒内核心跳（`colab_cli.py`、`colab_keepalive.py`） | 在终端直接启停 G4，无需打开浏览器标签页；30 秒 `colab exec` 心跳防止 CLI 0.7.5 的 21–35 分钟闲置回收，配合 45 分钟 `/slots` 无推理自动关停 |
| 生产级极速启动内核与加载后 `tmpfs` 内存回收（`colab_kernel.py`） | `DEBUG_VERIFY = False` 跳过启动探针，每 0.1 秒轮询 `/health`，先出就绪横幅并在后台完成预热、释放仅驻留 GPU 的 `/dev/shm` 分片副本（将 `--cache-ram` 扩大至 16–64 GiB）与 Tailscale 收尾（独立脚本模式下会等收尾完成再退出） |
| DDR5 `tmpfs` 内存盘 + 32 路并发直写 | Colab 持久盘写入上限约 200–350 MiB/s；写一个 95 GB 的模型会平白多花好几分钟 |
| PLE 嵌入表 `MAP_POPULATE` 零拷贝映射 | 消除推理期间的二次内存拷贝与缺页中断（page fault） |
| `llama.cpp` MTP 投机解码 | 针对代码、工具调用与长文写作调优的 MTP 草稿头投机解码 |
| Tailscale Service（`svc:qwen`）+ 可选 Pi 工具桥（`local_mcp.py` / `.mjs`） | 固定私网入口与原生 `read`、`write`、`edit`、`bash`，本机工具使用独立 Bearer 令牌 |
| **后备轨道：** 浏览器标签页同步、零 OAuth CU 计费与幽灵会话强杀（`colab_sync.py`、`colab_meter.py`） | 在已登录浏览器标签页推送/运行 Notebook、免 OAuth 读取实时余额与燃烧率、打印双轨 CU 账单，并强杀关掉页面后残留的无名 `[?]` 会话 |
| 可选配套 [Colab-yoga](https://github.com/incredible404-rgb/Colab-yoga) 托盘 GPU 管理台（`colab_cli.py yoga`） | 只管 LLM 服务（不含视频/生图/ComfyUI）：看状态与 CU、续时、切换模型、释放；与本仓库共用同一台 G4。`colab_kernel.py` 把现役模型的无头首格导出为它的 `colab_kernel_runners.json` |
| `.secrets.json` + `--sanitized` | Notebook 由私有配置生成；脱敏构建（sanitized build）不含任何真实密钥、Tailnet 名称或 Google Drive 文件 ID |

## 架构全景

```mermaid
flowchart LR
    subgraph LOCAL["本地机器"]
        direction TB
        subgraph PRI["主力轨道：无头 CLI"]
            CLI["colab_cli.py<br/>start · launch · status · stop"]
            KA["colab_keepalive.py<br/>30s 内核心跳 · 60s TFE ping<br/>45 分钟 /slots 闲置自动关停"]
            CLI --> KA
        end
        subgraph FB["后备轨道：已登录浏览器（__ANY__ 标签页）"]
            NB["colab_kernel.py <slug><br/>--sync-colab --run-cell1"]
            SY["colab_sync.py<br/>configured bridge or extension"]
            ME["colab_meter.py<br/>双轨账单 · unassign 强杀"]
        end
        CLI -. "残留无名 [?] 会话时回退" .-> SY
    end

    subgraph VM["Colab 运行时 · G4"]
        K["统一内核 cell 1<br/>colab_kernel.py<br/>① GPU 检查 ≥ 85 GB<br/>② tmpfs 内存盘<br/>③ 32 路并发直写<br/>④ llama-server · MTP<br/>⑤ 回收 tmpfs → cache-ram<br/>⑥ Serve → svc:qwen<br/>⑦ 横幅 · 热切换（仅浏览器）"]
    end

    CLI -- "colab exec" --> K
    KA -- "心跳" --> K
    NB --> K
    SY --> K
    ME <-- "/tun/m/*" --> K
    K --> TS["qwen.‹YOUR_TAILNET›.ts.net<br/>仅 Tailnet 私网可见<br/>WebUI · /v1 · 本地文件桥"]
```

## 极速冷启动

1. **绕开持久盘写入瓶颈。** Notebook 先扩容 `/dev/shm` 与 `/var/colab`，再通过软链接映射回运行时目录。模型权重直接落入物理 DDR5 内存，热路径上零磁盘 I/O。
2. **32 路并发流下载。** 独立下载器启动 8 进程 × 4 线程，每个线程用 `os.pwrite` 按各自偏移量直接写入文件。多进程架构避开了单进程 Python GIL 与 TLS 解密瓶颈；签名 CDN 链接只解析一次并跨工作进程复用。
3. **最大张量采用 `MAP_POPULATE` 预填充。** 第二分片是单块 26.8 GiB 的逐层嵌入表（PLE table），优先写入 `/dev/shm` 并由 `llama-server` 以 `--lazy-mode off` 映射、预先填充页表，推理时既无缺页中断也无二次拷贝。
4. **单单元格控制台。** 启动完成后，第一个单元格直接展示就绪横幅、WebUI 入口链接以及一键释放 GPU 的停止按钮。

## 投机解码与采样参数

`llama.cpp b13665`（含 `--moe-cache-fit` 动态专家缓存）以 `--spec-type draft-mtp` 启用投机解码；超大 MoE 模型还可通过原生集成的 `Strata v0.2.42`（`control 0.1.94` + `engine 0.1.94` + `DFlash2`）将热专家常驻 96 GB 显存、其余专家放入 176 GiB DDR5 内存。Qwen4-35B-A3B 使用主 GGUF 内置的 BF16 MTP 头，外置草稿模型通过 `--model-draft` 加载。G4 Notebook 专为代码与长程 Agent 任务调优：单槽 262,144 token 上下文、严格采用模型卡推荐采样参数（不额外加惩罚项或 DRY）、16 GiB 提示词缓存（支持槽位持久化）以及 65,536 token 最大输出上限。具体吞吐可按自己的提示词实测：先发一次冷请求、再连发两次热请求，从服务端日志读取 `predicted_per_second` 与草稿接受率。[Qwen3.8-Flash-Next Strata 与高位宽配置](qwen38-flash-next-strata-g4.md) · [Qwen4-35B-A3B 配置与权重](qwen4-35b-a3b-g4.md)

## Tailscale Service 私网固定入口

运行时使用由 OAuth 客户端动态签发的单次、临时（ephemeral）、带 `tag:colab` 标签的认证密钥加入你的 Tailnet，并发布 `svc:qwen` 服务。在 Tailscale ACL 中配置 `autoApprovers.services` 后，全程无需人工登录或点击批准，跨运行时的访问地址始终固定为 `qwen.<YOUR_TAILNET>.ts.net`。ACL 配置片段与两种常见故障模式（中断单元格杀掉守护进程、漏传 `--statedir` 导致 HTTPS 失效）见 [`references/tailscale-serve.md`](tailscale-serve.md)。

该服务仅在你的 Tailnet 私网内可见，因此打开 WebUI 无需粘贴 API Key。运行时使用 Tailscale 1.106.3。配置本机 MCP 文件桥时，llama.cpp 传入 `--ui-mcp-proxy-allow-private-urls`，Strata 写入 `trusted_origins` 与 `mcp_servers`，让 WebUI 代理能连接桥的回环地址。若你需要通过 Funnel 或任何公网入口暴露服务，请务必先加上 `--api-key-file`。

## 主力轨道：官方 Colab CLI 无头启动 + 30 秒内核心跳

自 CLI 0.7.5 起，由 CLI 创建的运行时（无论是 T4 还是 G4）若内核没有收到新的代码执行请求，会在创建后 21–35 分钟内被强制回收；单纯的 TFE ping、单个长跑单元格或正在进行的模型推理都不算数，且旧版 `RuntimeService/KeepAliveAssignment` RPC 会返回 `403 USER_PROJECT_DENIED`。每隔 30 秒执行一行轻量 `colab exec` 即可让 VM 持续存活（与 Wakeloom 本地模式同理）。`colab_keepalive.py` 在守护进程内按同样方式执行（每拍新连一次内核 websocket、执行、断开），不再每 30 秒起一个 CLI 进程；进程内失败会立即改用 `colab exec` 补上这一拍，设 `COLAB_KEEPALIVE_BEAT=exec` 可整体回退。2026-11-10 在 CPU 运行时上实测进程内心跳：连续 37 分钟、75 拍、0 失败，运行时未被回收；守护进程平均每拍约 76 ms CPU（旧方式每拍起 CLI 约 1.1 s）。2026-11-07 实测：T4 对照组在 21.0 分钟被回收，而心跳组完整存活满 42 分钟；运行 `qwen38-fn` 的 G4 实例在 77 次心跳间持续对外服务满 39 分钟（仅在 Cell 1 启动期间出现 1 次预期的队列超时，启动完成后 0 失败），直至闲置守卫干净地将其关停。

`scripts/colab_cli.py` 封装并驱动官方 [`google-colab-cli`](https://github.com/googlecolab/google-colab-cli)（通过 `uv tool install google-colab-cli` 安装；首次 OAuth 授权必须由本人在自己的终端完成，见下方“前置条件”）。它执行由 `colab_kernel.py` 生成的完全相同的 Cell 1 代码（`colab_kernel.py --list` 列出的任一现役或归档模型），仅剥离了纯前端尾部（横幅、WebUI 弹窗、停止按钮），全程无需打开浏览器标签页。

CLI 0.7 移除了自带的保活守护进程。`start` 与 `launch` 会使用 CLI 自身的 Python 解释器在后台独立拉起 `scripts/colab_keepalive.py`：每 30 秒发送一次内核心跳，每 60 秒请求一次 `GET /tun/m/<endpoint>/keep-alive/`（带 `X-Colab-Tunnel: Google` 头），心跳顺带在云端机器里读 `/slots`，连续 `--idle-min`（默认 45）分钟没有推理就释放；没有释放成功会继续看管并每分钟重试。若本地电脑休眠，心跳随之停止，Colab 会在约 20 分钟内自动回收 VM。

```bash
python -X utf8 scripts/colab_cli.py start  [<slug>]    # 分配 G4 -> 跑 cell 1 -> 检查 Tailscale /v1/models -> 跑验证 cell
python -X utf8 scripts/colab_cli.py launch [<slug>]    # 后台分离启动 cell 1 (LAUNCH_DETACHED=1) -> 轮询 /health
python -X utf8 scripts/colab_cli.py status                # 查看余额、燃烧率、活动会话、心跳与闲置守卫状态
python -X utf8 scripts/colab_cli.py stop   --all          # 释放全部实例；若残留无名会话则自动回退调用 colab_sync --release-all
```

- **模型代号（slug）：** 现役 `qwen38-huihui-v2-q5-strata`（默认 · Strata）、`qwen38-heretic2-q8-strata`、`qwen38-huihui-v2-q5`、`qwen38-huihui-v2-strata`、`qwen38-huihui-v2`、`gemma4-31b`、`qwen38-27b-rvn`、`glm53-flash`、`qwen4-35b-a3b`、`qwen4-35b-unbound`；归档 `qwen38-fn`、`qwen38-fn-nl` 等可按 slug 直接启动。清单以 `python -X utf8 scripts/colab_kernel.py --list` 为准。
- **用链接添加模型：** `python -X utf8 scripts/add_model.py inspect <Hugging Face 链接>` 列出每个版本在 G4 上放不放得下、能用多长的上下文，`add <链接> [--choice <id>]` 登记并导出（不选就用推荐的版本），`remove <slug>` 从清单里移除（自带的模型也行，`list` 列出移除过的，`restore <slug>` 放回）。登记在被 git 忽略的 `user_models.json`，之后按 slug 启动，或在 Colab-yoga 里加载；Colab-yoga 的「管理」窗口用的就是它。它还会顺着模型卡找到最初的基模，Colab-yoga 据此把同一基模的版本归在一起。聊天模板不属于已适配的几族时原样使用，没有四档中文思考。
- **停止全部：** `colab_cli.py stop --all` 按机器编号逐台释放账号下的全部分配，包括没有本地名字的 `[?]`（例如在网页里开的），仍有剩余才改走浏览器的 `colab_sync.py --release-all`。`stop <slug>` 停完那一个名字后，只会再释放连续两次都显示为 `[?]` 的分配，不动有名字的会话。
- CLI 会话无法读取 Colab Secrets 或挂载 Google Drive；内核直接从锁定的 Hugging Face commit 下载权重，并在本地存在 `HF_TOKEN` 时自动转发；现役模型都是公开权重，不需要 `HF_TOKEN`。此外 G4 不接受 `--high-mem` 参数，且 `colab exec` 默认 30 秒超时（需显式传 `--timeout`），脚本已内置处理这两项细节。

## 后备轨道：浏览器标签页同步、零 OAuth CU 计费与幽灵会话强杀

在以下场景下，可随时使用浏览器工作流作为后备：
1. 需要交互式 Cell 1 控制台（一键切换 LoRA、网页停止按钮）或 Cell 2 **不释放 G4 VM 的实例内模型热切换**；
2. 运行已归档模型（`qwen35-122b`、`nemotron-120b` 等，声明在 `scripts/archived_models.py`，用最新内核按名生成）；
3. CLI OAuth 令牌过期或未配置，希望直接在已登录的浏览器会话中零 OAuth 操作；
4. 需要打印双轨 CU 账单，或清扫 CLI 无法按名称寻址的 `[?]` 幽灵会话。

Colab 官方网页前端通过 `/tun/m/*` 接口通信。本轨道脚本直接在已登录的 `colab.research.google.com` 标签页上下文内调用这些接口，因此不需要额外的 OAuth 客户端或 API Key。

浏览器后备轨道需要 Node.js 和已登录 Google 的自动化会话。可在 `COLAB_BROWSERMCP_BRIDGE` 或 `.secrets.json` 的 `browsermcp_bridge` 配置支持 `--stdin` 与命名会话的兼容桥。配置后全程只用该桥。回执不明时先在 Drive 或账户核对结果。未配置时可用 Playwriter 或 Playwright 扩展。官方 CLI 可独立运行。

```bash
python -X utf8 scripts/colab_meter.py status
# Active assignments: 0 | Burn rate: 0.00 CU/h | Balance: <你的余额> CU | Eligible GPUs: H100, G4, A100, L4, T4   (示意输出)

python -X utf8 scripts/colab_meter.py start -s g4 -g G4     # 记录初始算力余额与启动时间
python -X utf8 scripts/colab_meter.py stop  -s g4           # 强杀实例、核验释放结果并打印双轨账单
python -X utf8 scripts/colab_meter.py stop  --all           # 清空所有活动分配

python -X utf8 scripts/colab_sync.py --status               # 同样的实时状态读取，无需本地计费状态文件
python -X utf8 scripts/colab_sync.py --release-all          # 强杀全部活动实例并核验
```

**标签页免打扰。** 使用虚拟 Drive ID `__ANY__` 时，若浏览器里已有打开的 Colab 标签页，脚本直接原位借用（绝不刷新或跳转页面）；若当前没有打开的 Colab 标签页，则在后台静默新建一个临时标签页，调用完成后立即关闭。

**强杀握手（Kill handshake）。** 对每个活动 `endpoint`：先请求 `GET /tun/m/unassign/<endpoint>` 获取 `token`，再带 `X-Goog-Colab-Token: <token>` 头向同一 URL 发送 `POST` 完成释放。等待 1.5 秒后重新查询 `ccu-info` 与 `assignments`（最多重试 3 次），直到确认 `assignmentsCount == 0` 且 `consumptionRateHourly == 0`。这能彻底清掉还没来得及执行 `runtime.unassign()` 就被关掉页面的幽灵会话。

**双轨账单（Two-track bill）。**

```text
轨道 1（账户总账差额）  max(0, start_balance - end_balance)
轨道 2（挂钟时长核算）  duration_seconds / 3600 x rate_hourly
```

轨道 1 是账户级余额差值：比实际消耗滞后几分钟，包含该时间窗内运行过的所有实例，遇到充值或退费甚至可能上升（此时脚本会截断为 0 并打印说明）。轨道 2 按单会话精确计时计费。同时展示两轨能让未释放的卡死会话一目了然；多实例并发时以轨道 2 作为单会话消耗为准。

**安全停止。** `colab_meter.py stop -s NAME` 只释放该会话名下记录的 endpoint；未知会话名或尚未绑定 endpoint 的会话会以退出码 1 安全退出、不误杀任何实例（需全清时显式用 `--all`）。若 `--run-cell1` 记录时尚处于 VM 分配中（费率为 0、无 endpoint），下一次运行 `status` 或 `stop` 时会自动回填真实 endpoint 与燃烧率。

**同步集成。** `colab_kernel.py <slug> --sync-colab --run-cell1` 会在 Cell 1 启动后自动记录初始余额；`--release-runtime` 会依次调用 `unassignCurrentVm`、清扫残留分配、核验 `0 active / 0.00 CU/h` 并打印账单。

`/tun/m` 属于未公开内部接口，未来可能变动；日常作为便捷工具使用即可，若数据有出入以 Colab 网页的“管理会话（Manage sessions）”为准。

### `.secrets.json` 字段说明

**只在这台电脑上用，一项都不用填**：`colab-llm` 和 Colab-yoga 各有自己的本机地址。想从手机或别的电脑访问，再填 Tailscale 三项。

每一项都可以不填。Tailscale 三项（`ts_client_id`、`ts_client_secret`、`tailnet_fqdn`）要么全填，要么全空：只填了一部分，`start` 和 `up` 会在租机器之前报 `missing ... in .secrets.json / environment`。

| 字段 | 含义 |
|---|---|
| `api_key` | 写入运行时、供客户端访问 `/v1` 使用的密钥。llama-server 启动时没有 `--api-key` / `--api-key-file`，因此 API 和 WebUI 依靠 tailnet 限制访问，不校验此值。本机 MCP 独立验证专用 Bearer 令牌，API 密钥不能获得本机工具权限。API 访问控制见 [`references/secure-remote-service.md`](secure-remote-service.md) |
| `ts_client_id`、`ts_client_secret` | Tailscale OAuth 客户端凭据（仅 Auth Keys: Write，标签 `tag:colab`），运行时用它现签一次性临时认证密钥 |
| `tailnet_fqdn` | 服务访问域名，形如 `qwen.<YOUR_TAILNET>.ts.net`，第一段就是你建的 Service 名（默认 `qwen`） |
| `service_name` | 可选，默认 `qwen`。运行时发布的 Tailscale Service 是 `svc:<service_name>`；改名时 Tailscale 里建的 Service、ACL 的 `svc:...` 与 `tailnet_fqdn` 第一段要同名，不一致时生成 Notebook 会在下载权重前报错 |
| `local_tailscale_ip` | 可选，仅 MCP 用。运行 `local_mcp` 的主机 Tailscale IP。不填时不建立本机隧道，WebUI 默认配置也不添加 `local_mcp` 条目，`start` 也不会自动拉起本机桥 |
| `*_drive_id`（每个现役模型一项） | 可选。该模型 Notebook 在你 Google Drive 里的文件 ID，仅 `--sync-colab` 需要；`colab_kernel.py` 生成时会从本机 Drive 客户端数据库自动解析并回填。Qwen4 的键名为 `qwen4_35b_drive_id`，也可使用环境变量 `QWEN4_35B_DRIVE_ID` |
| `webui_system_prompt` | 可选。写进 WebUI 配置的默认系统提示，默认为空（不设）。写成 `file:<路径>` 则从该文件读取（支持 `~`），长提示不必塞进 JSON |
| `notebooks_dir` | 可选。生成私有 Notebook 后额外镜像到的 Drive “Colab Notebooks”目录，默认不镜像 |
| `magpie_provider` | 可选（旧配置兼容保留）。推荐直接安装 [Colab-yoga](https://github.com/incredible404-rgb/Colab-yoga) 自带的原生动态插件 `plugins/magpie-colab-yoga`，由 Magpie 自己探测当前已加载模型（未加载时为 0 个），不再改写 `providers.json` |
| `browsermcp_bridge` | 可选。配置后只用该兼容桥，Notebook 同步需要支持命名会话。`--run-cell1` 重新读取 Drive 核对内容后才运行。页面没有执行计数器时拒绝启动。内核和执行次数未确认则保留会话至空闲超时，请立即用 `--status` 核实计费实例，勿重复点击。未配置时使用 Playwriter 或 playwright-cli。 |

示例文件里的 `<YOUR_...>` 是占位符，不是可用值；可选字段（`service_name` 及之后）不在示例文件里，需要时手动加键，写成 `""` 等同于没填。每个字段也可通过环境变量传入：`LLAMA_API_KEY`、`TS_CLIENT_ID`、`TS_CLIENT_SECRET`、`TAILNET_FQDN`、`LOCAL_TAILSCALE_IP`，以及 `G4HUIHUI_DRIVE_ID`、`GEMMA31B_DRIVE_ID`、`RVN27B_DRIVE_ID`、`GLM53_DRIVE_ID`、`WEBUI_SYSTEM_PROMPT`、`COLAB_NOTEBOOKS_DIR`、`MAGPIE_PROVIDER`、`COLAB_BROWSERMCP_BRIDGE`。读取优先级依次为：`.secrets.json` -> 环境变量 -> 占位符（可选项则为空）。其他可调环境变量：

| 环境变量 | 作用 |
|---|---|
| `COLAB_YOGA_DIR` | 可选。指定 Colab-yoga 目录：runners 与 `local_mcp_bridge.json` 写到这里（不存在会创建），`colab_cli.py yoga` 也用它。不设时 runners 写到 `%LOCALAPPDATA%\Colab-yoga`，`colab_cli.py yoga` 依次找 `%LOCALAPPDATA%\Colab-yoga\install.json` 的 `appDir`、`%LOCALAPPDATA%\Programs\Colab-yoga` |
| `DRIVEFS_DB` | 指定 Drive 客户端元数据库路径 |
| `PLAYWRITER_ENTRY` | Playwriter 的 `dist/index.js` 路径；默认是全局 npm 前缀下的位置 |
| `HF_TOKEN` | 可选。转发到运行时的 Hugging Face 令牌；现役模型都是公开权重，不需要，仅受限或限速的模型才用 |
| `COLAB_KEEPALIVE_BEAT` | 设为 `exec` 时心跳改回每拍起一次 `colab exec`（默认在守护进程内执行，失败自动回退） |
| `COLAB_UPDATE_CHECK` | 设为 `0` 关闭更新提示。默认 `colab_cli.py`（`--help` 除外）每天最多向 GitHub 询问一次最新发布的版本号，有新版本时在 stderr 提示一行（附更新命令）；缓存新鲜时不重复起 `git` 子进程，本地更新版本后立即重新核对；只提示，不拉取、不改动任何文件 |

### 常用命令速查

```bash
python -X utf8 scripts/colab_cli.py start  [<slug>] [--gpu G4] [--idle-min 45] [--no-verify] [--keep-on-fail] [--skip-preflight]   # 放后台运行
python -X utf8 scripts/colab_cli.py launch [<slug>] [--skip-preflight]   # 后台分离启动（读取 notebooks/private/ 里的私有构建，没有时回退 notebooks/；需先 colab_kernel.py <slug> 生成）
python -X utf8 scripts/colab_cli.py verify [<slug>]       # 只重跑验证 cell
python -X utf8 scripts/colab_cli.py status                # 余额、燃烧率、活动会话、心跳与闲置守卫
python -X utf8 scripts/colab_cli.py stop <slug>           # 停这一个会话，并按 endpoint 清掉无本地名字的 [?] 残留；有名字的会话不动
python -X utf8 scripts/colab_cli.py stop --all            # 释放账号下全部分配；含无名 [?]，按机器编号逐台释放
python -X utf8 scripts/colab_cli.py yoga [gui | wake | status | stop]   # 可选：Colab-yoga 协同（旧名 easycolab 仍可用）

python -X utf8 scripts/colab_kernel.py --list             # 现役与归档模型
python -X utf8 scripts/colab_kernel.py --probe-hf <repo> [rev]   # 新模型 HF 预检
python -X utf8 scripts/colab_kernel.py --runners-only              # 只导出 Colab-yoga runners（不写 Notebook）
python -X utf8 scripts/colab_kernel.py --all [--mirror-drive]    # 生成全部现役 Notebook 并导出 Colab-yoga runners
python -X utf8 scripts/colab_meter.py status              # 后备轨道：云端账本 + 当前分配
python -X utf8 scripts/colab_meter.py stop --all          # 后备轨道：强杀并打印双轨账单

python -X utf8 -m unittest   # 全部单元测试
```

后备轨道（浏览器同步）：`python -X utf8 scripts/colab_kernel.py qwen38-huihui-v2 --sync-colab --run-cell1`，再 `python -X utf8 scripts/colab_meter.py stop --all` 释放并结算。

### 可选：Colab-yoga 托盘管理台

[Colab-yoga](https://github.com/incredible404-rgb/Colab-yoga) 是配套的 Windows 托盘 GPU 管理台，只管 LLM 服务（llama-server :8081、Web UI、Magpie、MCP 文件桥），不含视频/生图/ComfyUI；对话流量不经过它。它管的是 GPU：花了多少 CU、当前跑哪个模型、各入口是否通，以及运行时只在被使用期间保活。唤醒时它不会杀 `:8081` 的 `llama-server` 和 MCP 转发器，只替换自己旧的 server 进程。安装目录为 `%LOCALAPPDATA%\Programs\Colab-yoga`（`Colab-yoga.exe`、`runtime\python.exe`、`bridge\colab_yoga_bridge.py`）。

分工：起新实例、加新模型 → 本仓库 `colab_cli.py start`；在已导出的模型间切换、续时、查看、释放 → Colab-yoga 托盘。托盘的 agent 技能在 Colab-yoga 仓库的 `skills/colab-yoga`，需要另装；现役模型都按 G4（约 96 GB 显存）设计。先 `colab_cli.py start` 再在 Colab-yoga 里唤醒，或反过来，都会经 `~/.config/colab-cli/sessions.json` 复用同一台 G4。`start` 复用了别人的会话（如 Colab-yoga 的）时失败只报告、不替你停它；`yoga wake` 以 bridge 输出出现 `WAKE_URL:` 行判定成功，否则不拉起保活。心跳顺带读 VM 内 Colab-yoga 的 `/health`，它在下载/装载或空闲倒计时被续过，就算活动、推迟本仓库的空闲停机。

**让 Colab-yoga 认得本仓库的模型（runners，固定三步）：**

1. 安装版装到 `%LOCALAPPDATA%\Programs\Colab-yoga`，免安装版解压到任意目录即可，都不需要设环境变量：runners 默认写到 Colab-yoga 的用户数据目录 `%LOCALAPPDATA%\Colab-yoga`（不存在会自动创建），并顺带刷新 `%LOCALAPPDATA%\Programs\Colab-yoga` 或 `install.json` 的 `appDir` 里已有的旧副本；同目录还会写 `local_mcp_bridge.json`，告诉 Colab-yoga 本仓库 `scripts/local_mcp.py` 的绝对路径。只有想放到别处时才设 `COLAB_YOGA_DIR`（以它为准）。
2. 运行 `python -X utf8 scripts/colab_kernel.py --runners-only`（如同时要生成本地私有 Notebook 再用 `--all`），输出里必须有一行 `Exported Colab-yoga runners to: <路径>`；出现 `skipped exporting runners` 说明 `LOCALAPPDATA` 与 `COLAB_YOGA_DIR` 都没设且安装目录不存在；出现 `Refused to export Colab-yoga runners: missing ...`（退出码 1）说明必填四项里有没填的，先补 `.secrets.json` / 环境变量，不会写出带占位符的 runners。
3. 改了 `.secrets.json`（密钥、tailnet、文件桥 IP、系统提示）后重跑第 2 步，runners 里的值是生成时写死的。`colab_kernel_runners.json` 含真实密钥，不要提交。

`colab_cli.py yoga ...` 找不到安装时会报出安装位置，也可用 `COLAB_YOGA_DIR` 指向自定义目录。

### 故障排查

| 现象 | 处理 |
|---|---|
| `missing ... in .secrets.json / environment` | Tailscale 三项只填了一部分，或还有 `<YOUR_...>` 占位符没改；补齐，或三项都留空。这个检查在租机器之前 |
| `colab CLI not found` / `colab` 不是内部或外部命令 | 脚本已会自己去 `~/.local/bin` 和 `uv tool dir --bin` 找；还报错就是没装：`python -m pip install uv && python -m uv tool install google-colab-cli`，不需要重开终端 |
| `not signed in to Google`（`--json` 时退出码 3） | 本人运行一次 `colab-llm login`。agent 可以运行 `colab-llm login --json`，把 `url` 交给本人，拿到授权码后运行 `colab-llm login --code <授权码>` |
| `preflight failed, nothing was allocated` | 开卡前本地预检没过：按列出的条目修（CLI 的 `pythonw.exe`、本机 Tailscale 在线、Tailscale OAuth 凭据）；确认无碍再加 `--skip-preflight` |
| `UnicodeEncodeError` | 控制台编码不是 UTF-8：统一用 `python -X utf8 scripts/...`（入口也已强制 UTF-8）；`start` 分配之后遇到任何异常都会释放本次创建的实例，仍请 `status` 核验 |
| `Colab-yoga not found at ...` | 可选组件未安装：按提示装 Colab-yoga，或设 `COLAB_YOGA_DIR`；不影响核心命令 |
| `skipped exporting runners` | 既没有 `LOCALAPPDATA` 也没设 `COLAB_YOGA_DIR`，且默认安装目录不存在；按上面“runners 固定三步”重做，直到出现 `Exported Colab-yoga runners to:` |
| `Backend rejected accelerator` | G4 只有单一规格，`--high-mem` 会被拒（脚本已跳过）；也可能是账号无 G4 额度或当日无空闲卡 |
| 实例 20～35 分钟后消失 | 心跳进程没在跑（电脑休眠或被杀）；`status` 查看，`start`/`launch` 才会拉起保活 |
| `stop --all` 后仍有 active 或 `[?]` | `stop --all` 和 `colab-llm down --all` 已按机器编号逐台释放过。还在的话：先再运行一次；然后到 Colab 网页“代码执行程序 → 管理会话”手动终止；最后才是浏览器驱动 `python -X utf8 scripts/colab_sync.py --release-all`。以 `status` 显示 0 为准 |
| 域名超时 | Service 审批刚生效需几秒到十几秒，重试；确认 Tailscale ≥ 1.78、DNS 设置里开了 MagicDNS 与 HTTPS Certificates，ACL 含 `autoApprovers.services` |
| WebUI 的 MCP 连接失败 | 在本机执行 `python -X utf8 scripts/local_mcp.py start`，或点 Colab-yoga MCP 卡片的「启动」。401 表示客户端私有 Bearer 配置缺失或不匹配。端口冲突会指出占用者，并保留对方进程 |

更完整的排障与模型接入流程见 [`SKILL.md`](../SKILL.md) 第 7 节。

公开仓库 `notebooks/` 目录下提交的均为**脱敏构建（sanitized builds）**，仅含占位符。在本地直接运行 `colab_kernel.py <slug>` 或 `colab_kernel.py` 会把带私有配置的 Notebook 写到被 `.gitignore` 忽略的 `notebooks/private/`，不覆盖已提交的脱敏版（技能目录是 `git clone`，覆盖会挡住以后的 `git pull`）；`--sanitized` 才写 `notebooks/`，`--output-dir` 可改位置。向公开远端推送前仍用 `git status` 确认没有暂存私有构建。

### 生成脱敏构建

```bash
python -X utf8 scripts/colab_kernel.py qwen38-huihui-v2 --sanitized --output-dir dist/
```

`--sanitized` 会将所有敏感字段替换为占位符，并忽略本地 `.secrets.json` 与环境变量；同时它禁止与 `--sync-colab` 混用，防止误把占位符 Notebook 推送到 Colab。

## 本机工具桥（local_mcp）

桥直接调用本机已安装 Pi 的 `createCodingTools(cwd)`，提供原生 `read`、`write`、`edit`、`bash`：分段读取、图片附件、截断提示、多处精确编辑、命令超时及参数转换都沿用 Pi 的实现。工具以当前登录用户权限运行；默认工作目录不是沙箱。Pi 会话中的技能、规则和审批钩子不会自动加载。

安装满足 Pi 要求的 Node.js 和 Pi（`npm i -g @earendil-works/pi-coding-agent`），然后在本机运行：

```bash
python -X utf8 scripts/local_mcp.py start
python -X utf8 scripts/local_mcp.py status
python -X utf8 scripts/local_mcp.py stop
```

首次启动会创建 `~/.config/colab-cli/local-mcp.json`，只在该文件中保存专用随机令牌和 `cwd`；已有配置不会被覆盖。首次工作目录取 `LOCAL_MCP_CWD`，未设置时用 `~/Documents`。修改配置后重启桥生效。日志在同目录的 `local-mcp.log`，不记录令牌或命令正文，启动前超过 1 MB 会只保留末尾 256 KB。

`start` 会先检查 Node.js 和全局 `@earendil-works/pi-coding-agent`（`npm i -g`）是否存在，缺一项就报错退出、不写配置。默认只监听 `127.0.0.1:3426`；配置了有效的 `local_tailscale_ip` 时再额外监听 `<local_tailscale_ip>:3426` 供云端隧道连入（地址尚未就绪时每 15 秒重试，本机监听继续工作），默认不绑定 `0.0.0.0`。显式设了 `LOCAL_MCP_HOST` 或传 `start --host <地址>` 时只绑该地址；后续 `status`、`stop` 也要带相同的 `--host`，或在各次命令中保留相同的环境变量。`colab_cli.py start` 只在配置了 `local_tailscale_ip`（或设 `COLAB_LOCAL_MCP_AUTO=1`）时才顺带拉起本机桥。

设置 `local_tailscale_ip` 后，新生成的 WebUI 默认工具条目名为 `local_mcp`，地址为 `http://127.0.0.1:3426/mcp`，使用云端代理。首次在 WebUI 的客户端私有 MCP 设置中，为该条目添加 `Authorization: Bearer <local-mcp.json 中的 token>`；以后复用浏览器保存的配置。默认条目不带真实令牌：notebook、runner 和可匿名读取的 `/props` 都不能保存它。本机令牌也不用于 llama-server 的 `api_key`。

云端到本机的连接经 Tailscale 加密。`/mcp` 无令牌或令牌错误均返回 401；匿名 `/health` 只报服务身份。启动等待真实就绪，重复或并发启动会复用同一实例；停止要验证该实例的鉴权和 PID，外来端口占用不会被接管。

Colab CLI 在开始保活时自动启动桥；[Colab-yoga v0.5.0+](https://github.com/incredible404-rgb/Colab-yoga) 在唤醒时启动、活动会话期间每 60 秒检查并恢复，也提供不唤醒 GPU 的「启动」按钮。只有确认账号上没有活动实例后才自动关闭共享桥；账号查询失败时保留它。

更新脚本不会替换已经运行的桥进程。升级后等当前工具调用完成，再执行一次 `stop` 和 `start` 使监听变更生效；无需重启 GPU 或模型。


隔离验证（仅使用临时文件和空闲端口，不分配 GPU）：

```bash
python -X utf8 -m unittest
node check_local_mcp.mjs <local_mcp.py 的绝对路径>
python -X utf8 check_local_mcp_concurrency.py <local_mcp.py 的绝对路径>
python -X utf8 check_local_mcp_bind.py
```

## 仓库目录结构

| 路径 | 作用 |
|---|---|
| `SKILL.md` | 面向 Agent 的操作手册（前置条件、首次开机、命令速查、故障排查；CLI 主力轨道 + 浏览器后备轨道） |
| `scripts/colab_kernel.py` | 统一 G4 内核与分发器（现役 `MODELS`：`qwen38-huihui-v2`、`gemma4-31b`、`qwen38-27b-rvn`、`glm53-flash`、`qwen4-35b-a3b`、`qwen4-35b-unbound`），并导出 Colab-yoga 的 `colab_kernel_runners.json` |
| `scripts/add_model.py` | 用 Hugging Face 链接添加 GGUF 模型：检查放不放得下、登记、导出给 Colab-yoga；登记在本机的 `user_models.json`。也管移除和放回（`removed_models.json`） |
| `scripts/archived_models.py` | 归档模型声明（`ARCHIVED_MODELS`），共用最新内核，可按 slug 直接启动 |
| `scripts/colab_llm.py` | `colab-llm` 命令 |
| `scripts/colab_account.py`、`lazy_import.py` | Google 账号与 Colab 机器：登录、余额、申请、释放，直接用官方 CLI 的客户端。只有这里知道官方 CLI 的内部，Colab-yoga 原样带着这两个文件 |
| `scripts/colab_service.py` | 开机、加载、看管、释放的流程；`colab_cli.py` 是它的旧入口，含 `yoga` 子命令 |
| `scripts/colab_forward.py` | 本机地址 `127.0.0.1:3428`，经 Colab 自己的端口代理连到模型 |
| `scripts/machine_files.py` | 每台机器留多久、用了多少，记在 `~/.config/colab-llm` |
| `scripts/colab_keepalive.py` | 主力轨道：后台分离的 30s 内核心跳 + 60s TFE ping + 45m /slots 闲置守卫 |
| `scripts/bench_ab.py` | 对在跑的服务做 A/B 基准（decode / recall / tools / compare） |
| `scripts/bench_local.py` | 离线本地性能基准（生成/导出、CLI 冷启动、保活单拍、可选 `--tests`），输出 `common.py` 兼容 JSON |
| `scripts/colab_sync.py` | 后备轨道：Colab 网页推送与单元格执行（配置桥或扩展）及 /tun/m 释放 |
| `scripts/colab_meter.py` | 后备轨道：零 OAuth status / start / stop CLI 与双轨 CU 账单 |
| `scripts/colab_pw.mjs` | Playwriter 后备后端（支持 __ANY__ 标签页复用模式） |
| `scripts/local_mcp.py` / `.mjs` | 专用令牌鉴权的 Pi 原生工具与生命周期 helper |
| `scripts/secrets_config.py` | .secrets.json / 环境变量 / 占位符加载器；示例占位符一律视为“未填写” |
| `scripts/stdio_utf8.py` | 把 stdout/stderr 强制成 UTF-8，各入口脚本共用 |
| `scripts/parallel_download.py` | 多进程并发下载器参考实现 |
| `scripts/webui_console.py` | 首单元格控制台与停止按钮 |
| `scripts/stop-runtime.py` | 运行时释放辅助脚本 |
| `scripts/update-pi-provider.ps1` | 将服务端点注册进本地 pi provider 列表 |
| `tests/` | 单元测试：保活与 CLI、内核与启动指纹、Colab-yoga 对接、首次运行安全（占位符、失败释放、可选项）、本地 MCP、计费、基准 |
| `references/` | 各模型说明、CU 预算核算、Tailscale 与远程接入指南 |
| `notebooks/` | 脱敏后的生成版 Notebook；`notebooks/private/`（git 忽略）放本地私有构建 |
| `.secrets.example.json` | 配置模板 |

## 安全说明

- `.secrets.json` 与 `.colab-meter-state.json` 已列入 `.gitignore`；首次推送前请用 `git status` 确认未被暂存。
- 本地生成的非脱敏 Notebook 内嵌了模型 API Key 与 Tailscale OAuth 密钥（供运行时读取），切勿提交或分享未加 `--sanitized` 生成的 Notebook。它默认只写进本仓库被 git 忽略的 `notebooks/private/`；镜像到 Google Drive 须显式开启（`.secrets.json` 的 `notebooks_dir`、环境变量 `COLAB_NOTEBOOKS_DIR` 或命令行 `--mirror-drive`），镜像出去的副本同样含密钥，要按密钥对待。每次私有构建后跑 `git status`。
- `colab_kernel_runners.json`（导出给 Colab-yoga 的无头首格）同样含真实密钥，不要提交或分享。
- Tailscale OAuth 客户端权限应严格限制为仅签发带 `tag:colab` 的认证密钥；若非脱敏 Notebook 曾离开本机，请立即轮换密钥。
- 仅限 Tailnet 内部访问的服务依赖 WireGuard 身份完成隔离；若对公网暴露，必须额外启用应用层 API Key。
