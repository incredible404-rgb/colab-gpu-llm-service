---
name: colab-gpu-llm-service
description: 在 Google Colab 付费 GPU（默认 G4 96GB）上部署并管理 GGUF 大模型服务（llama.cpp、MTP 投机解码），经 Tailscale 提供 OpenAI 兼容接口，内核心跳保活。用于首次安装开机、启停续命 Colab GPU、查 CU 余额与燃烧率、增删切换模型、显存核算、清理 [?] 幽灵实例、排障、对接 Colab-yoga 托盘。Deploy and run GGUF LLMs on a paid Colab G4 via google-colab-cli (heartbeat, Tailscale, CU accounting).
---

# Colab GPU LLM Service

把有限时、每局清空 `/content` 的 Colab G4（RTX PRO 6000 Blackwell 96GB 显存 + 176 GiB DDR5 内存）做成可重复冷启动的 GGUF 模型服务。权重每次从 Hugging Face 固定 revision 经 32 路并发直写 `/dev/shm` 内存盘，对外通过 Tailscale Service 暴露固定地址 `http://qwen.<你的tailnet>.ts.net:443`（OpenAI 兼容 `/v1`，另带 WebUI）。

**给 agent 的硬规则**

1. 开机会烧付费 CU：G4 实测约 **10 CU/h**（2026-11-07 两次开机均为 `rate 10.05 CU/h`；无活动实例时 `status` 费率为 0，开机后读 `start OK` 行里的 `rate`，以 Colab 页面为准）。冷启动实测 2～2.5 分钟（大权重或慢网下载按 2～15 分钟计）。没人用就停，保活进程 45 分钟无推理流量也会自动 `colab stop`；任务结束必须 `stop --all` 并核验 `0 active`。
2. `.secrets.json` 与不带 `--sanitized` 生成的 notebooks 含真实密钥，不回显、不提交、不外传。私有构建默认写进被 `.gitignore` 忽略的 `notebooks/private/`，不会覆盖仓库里已提交的脱敏版（技能目录是 `git clone`，覆盖了会挡住以后的 `git pull`）；脱敏构建（`--sanitized`）才写 `notebooks/`。每次生成完仍跑 `git status`，含密钥的文件不要 `git add`。
3. 状态以命令实时输出为准（`status`、`colab_kernel.py --list`），不要凭本文档回答余额、费率或模型清单。
4. 第一次 Google OAuth 授权必须由本人完成（见第 0 节）。脚本里的每次 `colab` 调用都关闭了 stdin，未授权时一行报错 `colab CLI is not authorized ... (SKILL.md section 0 ...)` 并带授权链接，不会卡 3 分钟；看到它就停下，把链接交给本人，不要自己等输入，也不要在 agent 终端里直接跑 `colab sessions`（它会卡在 `input()`）。
5. 所有脚本命令写成 `python -X utf8 scripts/...`。`start` 会阻塞很久，agent 要放后台运行并盯日志（见第 1 节）。

---

## 0. 前置条件（先逐项自检）

| 项 | 要求 | 自检 |
|---|---|---|
| Colab 付费额度 | 付费计算单元（CU）：Colab Pro / Pro+ / Ultra 订阅或按量购买，账号能选 G4。免费档不行。费率与额度会变，估算见 [`references/cu-budget.md`](references/cu-budget.md) | `colab usage`（装好 CLI 后） |
| 主机 | Windows 10/11 + Python 3.10+（`google-colab-cli` 需 3.12+，`uv` 会自动管理）+ Git。脚本用计划任务与 `taskkill` 清理保活进程，按 Windows 编写；macOS/Linux 未验证 | `python --version` |
| Python 依赖 | 仅 `requests`，其余为标准库 | `pip install requests` |
| 官方 Colab CLI | **google-colab-cli 0.8.0**（需 Python ≥ 3.12，`uv tool install` 自动管理，或复用 Colab-yoga 内置 Python），固定此版本：保活机制按它 21–35 分钟回收实例的行为设计 | 见下 |
| Tailscale | 本机已安装并登录（客户端 ≥ 1.78）；tailnet 里建好 `svc:qwen` Service、`tag:colab` 标签、OAuth 客户端，并在 DNS 设置里开启 **MagicDNS** 与 **HTTPS Certificates** | `tailscale version` |
| HF 令牌（可选） | 现役模型都是公开权重，不需要；仅受限/限速模型才用；本机 `HF_TOKEN` 环境变量或 `~/.cache/huggingface/token` 会被自动转发到运行时 | |
| Colab-yoga（可选） | Windows 托盘 / macOS 菜单栏 GPU 管理台，只管 LLM 服务（不含视频/生图/ComfyUI）：查看状态与 CU、空闲倒计时续时、切换模型、释放运行时。与本技能共用同一台 G4，不装不影响任何核心命令 | `python -X utf8 scripts/colab_cli.py yoga status` |
| 浏览器驱动（可选） | 仅后备轨道（网页同步、零 OAuth 查账与强杀）需要：Node.js + 已登录 Google 的 Edge，再装 Playwriter 或 `@playwright/cli`，命令见第 6 节 | |

安装官方 CLI（agent 可直接执行，不需要重开终端；`uv` 也可以用 `winget install astral-sh.uv` 装）：

```bash
python -m pip install uv
python -m uv tool install "google-colab-cli==0.8.0"
python -m uv tool dir --bin                         # 打印 colab 所在目录，默认 ~/.local/bin
"$(python -m uv tool dir --bin)/colab" --version    # 不依赖 PATH 的调用方式（Git Bash）
```

本仓库的脚本（`colab_cli.py`、保活守护进程）自己会在 PATH 之外去找 `colab`（`UV_TOOL_BIN_DIR`、`~/.local/bin`、`uv tool dir --bin`），所以 agent 装完直接跑后面的命令即可。只有想在人的终端里直接敲 `colab` 时才需要 `python -m uv tool update-shell`，且要重开那个终端。

**首次授权（只做一次，由本人在自己的终端做）**，令牌存于系统凭据库（Windows 凭据管理器 / macOS 钥匙串里 colab CLI 自己的条目；0.7.5 留下的 `token.json` 首次使用时自动迁入并删除），之后 agent 直接复用：

- 做法 A：本人在自己的终端跑 `colab sessions`，浏览器打开它打印的链接授权，把授权码粘回终端回车。
- 做法 B（装了 Colab-yoga 时，不需要交互 stdin，agent 也能代跑两步）：先 `"$LOCALAPPDATA/Programs/Colab-yoga/runtime/python.exe" -u "$LOCALAPPDATA/Programs/Colab-yoga/bridge/colab_yoga_bridge.py" auth_url`（Git Bash；cmd 里写成 `%LOCALAPPDATA%\Programs\Colab-yoga\...`，目录以 `COLAB_YOGA_DIR` 为准），把输出 JSON 里的 `auth_url` 交给本人打开授权；本人把页面给出的授权码回传后，再跑同一条命令，把末尾的 `auth_url` 换成 `auth_code <授权码>`。两边共用同一条令牌。

授权完成后验证：`colab usage` 应显示 CU 余额。令牌失效时同样回到本节。

Tailscale 一次性配置（ACL 的 `tagOwners` + `autoApprovers.services`、DNS 设置开启 MagicDNS 与 HTTPS Certificates、定义名为 `qwen` 的 Service、建只签发 `tag:colab` 认证密钥的 OAuth 客户端）按 [`references/tailscale-serve.md`](references/tailscale-serve.md) 的“一次性配置”几步做，拿到的 `client_id` / `client_secret` 填进 `.secrets.json`。

---

## 1. 从克隆到第一次开机（最短路径）

本仓库就是技能目录：把整个仓库克隆到 agent 的技能目录（Claude Code 用 `~/.claude/skills/colab-gpu-llm-service`，其他 agent 用 `~/.agents/skills/colab-gpu-llm-service`），`SKILL.md` 即入口；装法细节见 [`README.md`](README.md)“安装为 agent 技能”。

```bash
git clone https://github.com/incredible404-rgb/colab-gpu-llm-service.git ~/.claude/skills/colab-gpu-llm-service
cd ~/.claude/skills/colab-gpu-llm-service
pip install requests
cp .secrets.example.json .secrets.json      # 按第 2 节填写；该文件已被 .gitignore 忽略

python -X utf8 scripts/colab_kernel.py --list       # 看现役/归档模型 slug；start 不带 slug 时用现役表第一个
python -X utf8 scripts/colab_cli.py status          # 只读自检：CLI 已授权、读得到 CU 余额，不分配 GPU
python -X utf8 scripts/colab_cli.py start > start.log 2>&1 &   # 放后台：分配 G4 → 跑首格 → 检查 Tailscale /v1/models → 跑验证格
```

**`start` 不能在前台等。** 它要分配实例、下载百 GB 级权重、等 Tailscale 就绪，可能阻塞数分钟到一小时（内部上限 3600 秒），会被 agent 工具的单次调用超时打断。放后台跑（Git Bash 用 `&`；PowerShell 用 `Start-Process`；agent 工具用它的 `run_in_background`），然后盯日志：

- 成功：出现 `[colab_cli] start OK in <秒>s`。
- 失败：出现 `[colab_cli] start FAILED`、`releasing the runtime`，或 Python 栈追踪。脚本在失败路径上会自动 `stop`（除非带了 `--keep-on-fail`），仍要用 `status` 核验 `Active assignments: 0`。
- `.secrets.json` 必填四项仍是占位符时，`start` 在任何分配之前就退出并提示 `missing ...`，不会烧 CU。

`start` 成功后可用：

```bash
curl -H "Authorization: Bearer <api_key>" http://qwen.<你的tailnet>.ts.net:443/v1/models
# 或浏览器打开 http://qwen.<你的tailnet>.ts.net:443/ 使用 WebUI（仅 tailnet 内可见，免密）
```

用完立即释放：

```bash
python -X utf8 scripts/colab_cli.py stop --all      # 核验末行 Active assignments: 0 | Burn rate: 0.00 CU/h
```

`start` 会在后台拉起保活进程，45 分钟无推理流量自动 `colab stop`。`start` / `launch` 在 `colab new` 之前还会做本地预检（colab CLI 的 `pythonw.exe` 在不在、本机 Tailscale 是否在线、`.secrets.json` 的 Tailscale OAuth 凭据能否换到 token）：任一项不过就说明原因并退出，不开卡；确认要跳过时加 `--skip-preflight`。`launch` 是后台脱离拉起版本，它读取 `notebooks/private/` 里的私有构建（没有时回退读 `notebooks/`），需先 `python -X utf8 scripts/colab_kernel.py <slug>` 生成；`notebooks/private/` 已被 `.gitignore` 忽略。

**分工（一句话）**：起新实例、加新模型 → 本仓库 `start`；在已导出的模型间切换、续时、查看、释放 → Colab-yoga 托盘。二者共用同一台 G4（现役模型都按 G4、约 96 GB 显存设计，别的 GPU 规格不在支持范围）。托盘的 agent 技能在 Colab-yoga 仓库的 `skills/colab-yoga`，用托盘前需要另外安装；本技能不包含它。

---

## 2. `.secrets.json` 与环境变量

复制 `.secrets.example.json` 为 `.secrets.json`（或设用户级环境变量，优先级 `.secrets.json` 真值 → 环境变量 → 占位符），先填必填四项：`api_key`（`LLAMA_API_KEY`）、`ts_client_id`（`TS_CLIENT_ID`）、`ts_client_secret`（`TS_CLIENT_SECRET`）、`tailnet_fqdn`（`TAILNET_FQDN`）。缺失或仍为 `<YOUR_...>` 占位符时，`start`/`launch` 会在开卡前直接拒绝退出。

**安全与产物边界**：tailnet 内默认免密即开即用（`llama-server` 不校验 `api_key`），共享 tailnet 或暴露公网前必须按 [`references/secure-remote-service.md`](references/secure-remote-service.md) 启用 `--api-key-file`。不带 `--sanitized` 生成的私有 notebook 默认落进被 `.gitignore` 忽略的 `notebooks/private/`，不提交、不外传；全部可选字段与环境变量清单见 [`references/secrets-and-troubleshooting.md`](references/secrets-and-troubleshooting.md)。

---

## 3. 命令速查

```bash
# 启停与状态（日常主力：官方 CLI + 30s 内核心跳）
python -X utf8 scripts/colab_cli.py start  [<slug>] [--gpu G4] [--idle-min 45] [--no-verify] [--keep-on-fail] [--skip-preflight]   # 放后台运行
python -X utf8 scripts/colab_cli.py launch [<slug>] [--skip-preflight]   # 后台脱离拉起（LAUNCH_DETACHED=1），轮询 /health
python -X utf8 scripts/colab_cli.py verify [<slug>]          # 只重跑验证格
python -X utf8 scripts/colab_cli.py status                   # CU 余额、燃烧率、活跃会话、心跳计数
python -X utf8 scripts/colab_cli.py stop <slug>              # 停这一个会话，并按 endpoint 清掉没有本地名字的 [?] 残留；有名字的会话（包括 Colab-yoga 的）绝不动
python -X utf8 scripts/colab_cli.py stop --all               # 释放账号下全部分配；遇 [?] 幽灵实例按第 6 节的顺序处理

# 模型清单 / 探测 / 生成
python -X utf8 scripts/colab_kernel.py --list                # 现役 MODELS 与归档 ARCHIVED_MODELS
python -X utf8 scripts/colab_kernel.py --probe-hf <repo> [rev]  # 新模型 HF 预检：revision、字节数、sha256、张量数、PLE 表、聊天模板
python -X utf8 scripts/colab_kernel.py --all                 # 生成全部现役 notebook、导出 Colab-yoga runners，配了 magpie_provider 时自动同步 Magpie（加 --no-sync-magpie 跳过；会话在跑时别重跑）
python -X utf8 scripts/colab_kernel.py <slug> --sanitized --output-dir dist/   # 脱敏副本，可公开

# 可选：Colab-yoga 协同（旧子命令名 easycolab 仍可用）
python -X utf8 scripts/colab_cli.py yoga [gui | wake | status | stop]

# 后备轨道与账单（浏览器标签页，零 OAuth）
python -X utf8 scripts/colab_meter.py status                 # 云端账本 + 当前分配
python -X utf8 scripts/colab_meter.py stop --all             # 强杀并打印双轨账单
python -X utf8 scripts/colab_sync.py --release-all           # 强杀全部活动实例并核验

# 测试
cd scripts && python -X utf8 -m unittest discover -p "test_*.py"
```

---

## 4. 同核双轨、保活与 Colab-yoga 协同

`scripts/colab_kernel.py` 生成同一份首格代码，供无头 CLI（Track A）与网页版（Track B）共用。

| 轨道 | 角色 | 适用场景 |
|---|---|---|
| **Track A · 官方 Colab CLI + 30s 内核心跳** | **主力（日常默认）** | 终端无头起停任意现役或归档模型；自带心跳防 21–35 分钟回收 + 45 分钟空闲自停 |
| **Colab-yoga 托盘管理台**（可选） | 查看与管理 | 看状态与 CU、空闲倒计时续时、切换模型、释放；与 Track A 双向复用同一台 G4（共用 `~/.config/colab-cli/` 的令牌与会话） |
| **Track B · 浏览器网页版 + 零 OAuth `/tun/m`** | 备用与兜底 | ① 网页首格按钮与第 4 格免释放热切换模型；② CLI OAuth 异常时复用已登录 Edge；③ 强杀 CLI 无法按名停止的 `[?]` 幽灵会话 |

- **30 秒内核心跳（`colab_keepalive.py`）**：`google-colab-cli`（0.7.5–0.8.0）创建的实例若无新代码执行，21～35 分钟会被回收（推理流量、长阻塞单元、60s HTTP ping 均不算数）。`start` / `launch` / `yoga wake` 自动在后台每 30 秒执行一次内核心跳（守护进程按 `colab exec` 的方式自己连内核执行，免去每拍起 CLI 进程；失败自动退回 `colab exec`），每 60 秒 ping TFE，并轮询 `/slots`，满 45 分钟无推理自动 `colab stop`。电脑休眠心跳即停，约 20 分钟后云端自动回收。
- **与 Colab-yoga 的保活不打架**：心跳那段代码顺带在 VM 里读一次 `http://127.0.0.1:7860/health`（2 秒超时，失败忽略，只打印 `idle_remaining_seconds`、`is_downloading`、`is_loading_vram`）。Colab-yoga 在下载/装载模型，或它的空闲倒计时比上次读数大（有人在托盘里续了时、改了空闲时间），守护进程就把这算作活动，推迟 45 分钟空闲停机和“服务一直没起来”停机。没跑 Colab-yoga 时没有这一行输出，行为与以前完全一样。
- **Colab-yoga**（[github.com/incredible404-rgb/Colab-yoga](https://github.com/incredible404-rgb/Colab-yoga)，它的 agent 技能在该仓库的 `skills/colab-yoga`，需另装）是 Windows 托盘 GPU 管理台，只管 LLM 服务（llama-server :8081、Web UI、Magpie、MCP 文件桥），不含视频/生图/ComfyUI。它管的是 GPU：费用、当前跑哪个模型、各入口是否通、运行时是否只在被使用期间保活；对话流量不经过它。唤醒时它不杀 `:8081` 的 `llama-server` 和 MCP 转发器，只替换自己旧的 server 进程（`/content/colab_yoga_server.py`，旧名 `/content/app.py`）。先 `colab_cli.py start` 再在 Colab-yoga 里唤醒，或反过来，都经 `~/.config/colab-cli/sessions.json` 复用同一台 G4，不重复开卡。`start` 复用了别人的会话（例如 Colab-yoga 的 `easycolab`）时，失败只报告、不会替你停掉它；`colab_cli.py yoga wake` 以 bridge 输出里出现 `WAKE_URL:` 行判定唤醒成功，没出现就不拉起保活，也不返回成功。

### 让 Colab-yoga 认得本仓库的模型（runners，固定三步）

Colab-yoga 起模型用的是本仓库导出的无头首格 `colab_kernel_runners.json`（含真实密钥，不提交、不外传）。链路最常断在“目录没装对”，按下面做：

1. 安装版装到 `%LOCALAPPDATA%\Programs\Colab-yoga`（macOS：`~/Library/Application Support/Programs/Colab-yoga`），免安装版解压到任意目录，都不用设环境变量：runners 默认写到 Colab-yoga 的用户数据目录 `%LOCALAPPDATA%\Colab-yoga`（macOS：`~/Library/Application Support/Colab-yoga`，不存在自动创建），并刷新 `%LOCALAPPDATA%\Programs\Colab-yoga`（macOS：`~/Library/Application Support/Programs/Colab-yoga`）或 `install.json` 的 `appDir` 里已有的旧副本；同目录写 `local_mcp_bridge.json`（`{"script": "<本仓库 scripts/local_mcp.py 绝对路径>"}`），克隆在任意目录都能被 Colab-yoga 发现。只有想放到别处时才设 `COLAB_YOGA_DIR`（以它为准，用户级环境变量新开的进程才生效）。
2. 运行 `python -X utf8 scripts/colab_kernel.py --all`，在输出里确认有一行 `Exported Colab-yoga runners to: <路径>`。若出现 `skipped exporting runners`，说明 `LOCALAPPDATA` 与 `COLAB_YOGA_DIR` 都没设且安装目录不存在，回到第 1 步；若出现 `Refused to export Colab-yoga runners: missing ...`（退出码 1），说明必填四项里还有没填的，先补 `.secrets.json` / 环境变量，不会写出带占位符的 runners。
3. 改了 `.secrets.json`（密钥、tailnet、文件桥 IP、系统提示）之后必须重跑第 2 步，runners 里的值是生成时写死的。

---

## 5. 模型清单与新增/归档流程

模型声明字典分置两处，清单以 `python -X utf8 scripts/colab_kernel.py --list` 为准：

- **现役表 `MODELS`（[`scripts/colab_kernel.py`](scripts/colab_kernel.py)）**：`--all` 生成、热切换下拉框与 `--sync-magpie` 暴露的唯一来源。
- **归档表 `ARCHIVED_MODELS`（[`scripts/archived_models.py`](scripts/archived_models.py)）**：保留完整声明，共用最新内核；不进暴露列表，但可按 slug 单独生成或启动。

现役模型（规格、显存布局与实测见各自的参考文档）：

| slug | 服务端 `alias` | 参考文档 |
|---|---|---|
| `qwen38-huihui-v2-q5-strata`（默认 · Strata） | `Huihui-Qwen3.8-Flash-Next-abliterated-v2-UD-Q5_K_XL-Strata` | [`qwen38-flash-next-strata-g4.md`](references/qwen38-flash-next-strata-g4.md) |
| `qwen38-heretic2-q8-strata`（Strata · Q8_0） | `Qwen3.8-Flash-Next-Heretic-2-Q8_0-Strata` | [`qwen38-flash-next-strata-g4.md`](references/qwen38-flash-next-strata-g4.md) |
| `qwen38-huihui-v2-q5`（llama.cpp · Q5） | `Huihui-Qwen3.8-Flash-Next-abliterated-v2-UD-Q5_K_XL` | [`qwen38-flash-next-strata-g4.md`](references/qwen38-flash-next-strata-g4.md) |
| `qwen38-huihui-v2-strata`（Strata · Q4 极速） | `Huihui-Qwen3.8-Flash-Next-abliterated-v2-UD-Q4_K_XL-Strata` | [`qwen38-flash-next-strata-g4.md`](references/qwen38-flash-next-strata-g4.md) |
| `qwen38-huihui-v2`（llama.cpp · Q4 基线） | `Huihui-Qwen3.8-Flash-Next-abliterated-v2-UD-Q4_K_XL` | [`qwen38-flash-next-huihui-v2-g4.md`](references/qwen38-flash-next-huihui-v2-g4.md) |
| `gemma4-31b` | `Gemma-4-31B-it-ARA-Heretic-Q8_0` | [`gemma4-31b-g4.md`](references/gemma4-31b-g4.md) |
| `qwen38-27b-rvn` | `Qwen3.8-27B-RVN-Heretic-BF16` | [`qwen38-27b-rvn-g4.md`](references/qwen38-27b-rvn-g4.md) |
| `glm53-flash` | `GLM-5.3-Flash-Uncensored-GSQ-RCO-Q4` | [`glm53-flash-g4.md`](references/glm53-flash-g4.md) |
| `qwen4-35b-a3b` | `Qwen4-35B-A3B-UD-Q8_K_XL` | [`qwen4-35b-a3b-g4.md`](references/qwen4-35b-a3b-g4.md) |
| `qwen4-35b-unbound` | `Qwen4-35B-A3B-Unbound-v1.4-Q8_0` | [`qwen4-35b-unbound-g4.md`](references/qwen4-35b-unbound-g4.md) |

归档：`qwen38-fn`、`qwen38-fn-nl`、`qwen35-122b`、`nemotron-120b`、`gemma4-31b-ortenzya`。

内核同时支持 `llama.cpp b13665`（CUDA 12.8，含 `--moe-cache-fit` 原生专家缓存）与 `Strata v0.2.40`（`control 0.1.92` + `engine 0.1.91` CUDA 13/12.8 + `DFlash2`，缓存于 `/content/strata-dist/`）以及 Tailscale 1.106.3。启动时用 `llama-dist/.cpp-tag` 或 `/content/strata-dist/.strata-tag` 核对缓存版本，并把 `:8081` 进程组写入 `/content/.llm_8081.pgid` 供热切换与 Colab-yoga 统一停机。配置本机 MCP 桥时，llama.cpp 传入 `--ui-mcp-proxy-allow-private-urls`，Strata 写入 `trusted_origins` 与 `mcp_servers`（令牌仅在 VM 运行时读取，不写入 notebook 或 runners）。

### 用链接添加（首选，不改代码）

`python -X utf8 scripts/add_model.py inspect <Hugging Face 链接>` 看哪个版本放得进 G4，`add <链接> [--choice <id>]` 登记并导出 runners，`remove <slug>` 移除（自带的也行，`list` 看移除过的，`restore <slug>` 放回；移除后仍可按 slug 启动）；最后一行输出是 JSON（`ok`、`error`）。它自动固定 revision，识别分片、视觉投影、PLE 表和内置 MTP，按显存定上下文长度，采样取自文件或原版的 `generation_config.json`，设了 `magpie_provider` 时顺带更新 Magpie。登记在 `user_models.json`（git 忽略），不生成 notebook。装了 Colab-yoga 时，再用它的 bridge 跑一次 `push_runners`，正在运行的 G4 才认得新模型（界面里的「管理」窗口会自动做）。

需要外置 MTP 草稿、`--n-cpu-moe` 分流、专门调过的模板或要进仓库的模型，走下面的四步法。

### A. 新增模型四步法（先探测 → 声明 → 单测 → 分发）

1. **HF 预检（必做，零盲猜）**：`python -X utf8 scripts/colab_kernel.py --probe-hf <hf_repo_id> [revision]`。它查询 HF API 并 Range 读取每个 `.gguf` 前 16 MiB，输出固定 `rev`、精确字节数、LFS `sha256`、张量数 `n_tensors`、是否含 `per_layer_token_embd.weight`（PLE 表）与 `tokenizer.chat_template`。核对三条硬边界：
   - **显存红线（G4 物理显存 `95.6 GiB` / `97,887 MiB`）**：含 PLE 表的模型用总权重减去 PLE 分片（CPU mmap 常驻 `/dev/shm`）得**纯 GPU 主干**；纯 GPU 主干 + `mmproj` + `MTP` + 262k KV 须 `≤ 92 GiB`。含 PLE 的分片设为 `ple_shard_name` 且 `priority: 1`。超大 MoE 用 `extra_server_flags: ['--n-cpu-moe', '<层数>']` 把前 N 层路由专家分流到 176 GiB 主机内存，使进显存部分控制在 `80–85 GiB`。
   - **MTP 草稿头红线**：主 GGUF 内置 MTP 时登记 `mtp_builtin: True` 和 `mtp_n_max`，以 `--spec-type draft-mtp` 启用。外置草稿由 `--model-draft` 当独立模型加载，草稿 GGUF 必须带齐 `token_embd.weight` 与 `output_norm.weight`（用 `--probe-hf` 看 `n_tensors`）。
   - **模板族（`template_family`）与转义红线**：`'qwen38_fn'`（Qwen3.8-Flash-Next 与 27B，自动剥离 Unsloth 注入的 `high -> xhigh` 折合再打四档中文思考补丁）、`'qwen4'`（映射 `medium` 到原生 `high`，保留关闭思考与冲突报错）、`'gemma4'`（Gemma 4 Canonical 模板，`enable_thinking` 默认改 true）、`'glm5_next'` / `'qwen35'` / `'nemotron'`。在 `colab_kernel.py` 的 `oneclick_code = f"""..."""` 里新增模板匹配字符串时，Jinja 里的 `\n` 必须写成 **4 个反斜杠 `\\\\n`**。
2. **登记进 `MODELS`**：在 `colab_kernel.py` 的 `MODELS` 新增 `<slug>` 条目（`base` 填 Hugging Face 上最初那个基模的仓库名，Colab-yoga 按它归类），按需新增薄入口 `scripts/make_<name>_notebook.py` 与 `references/<name>.md`。`drive_key` 由 `generate_one` 自动注册，并从本机 Drive 客户端数据库提取 `cloud_id` 写入 `.secrets.json`，无需手改 `secrets_config.py`。
3. **跑本地单测**：`cd scripts && python -X utf8 -m unittest discover -p "test_*.py" -v`。套件对 `MODELS` 与 `ARCHIVED_MODELS` 全部条目做 AST 语法检查、生产路径零探针检查、启动指纹自检与模板补丁实跑。
4. **一键生成并分发**：`python -X utf8 scripts/colab_kernel.py --all`（配置了 `magpie_provider` 且本机有 `magpie` 时会自动同步 Magpie 的模型列表、上下文、视觉与推理档位；加 `--no-sync-magpie` 可显式跳过，未装 `magpie` 自动跳过）。改动模型、引擎、上下文、视觉或推理等级后，同步核验 `magpie model specs` 与 `magpie model efforts` 一致。Colab 会话正在运行时不要重跑生成，以免覆盖云端正在使用的笔记本。跑完 `git status`，私有构建不要提交。

### B. 归档与恢复（单点移动）

- **归档**：把条目从 `MODELS` 剪到 `scripts/archived_models.py` 的 `ARCHIVED_MODELS`，移走对应 `make_*_notebook.py`，再跑 `colab_kernel.py --all`（用 Magpie 则带 `--sync-magpie`，它会把该模型从暴露列表移除并 reset 其配置）。
- **临时运行归档模型**：不改文件，直接 `python -X utf8 scripts/colab_cli.py start <archived-slug>`。
- **恢复为现役**：把条目移回 `MODELS`，重跑 `colab_kernel.py --all`。

---

## 6. 评测、网络入口与账单

- **A/B 基准（[`scripts/bench_ab.py`](scripts/bench_ab.py)）**：改参数（MTP 步数、KV 类型、量化、ubatch）时对已在跑的服务执行 `decode`、`recall`（8k/32k/128k/216k 大海捞针）、`tools`（48 次工具调用）与 `compare a.json b.json`。上线门槛：`recall` 全过、`tools` 0 失败。
- **网络入口**：日常自用走 **Tailscale Service**（默认 `svc:qwen`，仅 tailnet 私网可见，**不鉴权**：没给 llama-server 加 `--api-key-file`，WebUI 才能免密即开即用，tailnet 就是唯一的门；配置了 `local_tailscale_ip` 时，经 SOCKS5 反连本机 `<local_tailscale_ip>:3426` 的 `local_mcp.py` 工具桥（专用 Bearer 令牌；本机默认只绑 `127.0.0.1` 与该 Tailscale IP，不绑 `0.0.0.0`）读写本机文件），详见 [`references/tailscale-serve.md`](references/tailscale-serve.md)。要暴露公网（Cloudflare Named Tunnel / Funnel）必须启用 `--api-key-file`，详见 [`references/secure-remote-service.md`](references/secure-remote-service.md)。
- **`[?]` 幽灵实例（`colab sessions` 里没有本地会话名的云端实例）与 `stop --all` 后仍有 active**，按成本从低到高处理，**前两种不需要浏览器**：
  1. `colab_cli.py stop --all` 已自动做：装了 Colab-yoga 时先调它的 bridge `stop_all`（按 endpoint 调官方 unassign；这会释放账号下**所有**分配，包括 Colab-yoga 正在用的）。只有 `stop --all` 会这样升级（释放整个账号）。`stop <slug>` 停完那一个名字后，只会对 `colab sessions` 里连续两次（间隔 5 秒）都显示为 `[?]` 的无名分配，经 colab CLI 自带客户端按 endpoint 逐个 unassign，再用 `usage` 与 `sessions` 核验；有本地名字的会话（含 Colab-yoga 的 easycolab）一律不碰，不调用 `stop_all`，释放不掉的会提示到网页“管理会话”手动终止。手动等价命令（Git Bash）：`"$LOCALAPPDATA/Programs/Colab-yoga/runtime/python.exe" -u "$LOCALAPPDATA/Programs/Colab-yoga/bridge/colab_yoga_bridge.py" stop_all`；cmd 里是 `"%LOCALAPPDATA%\Programs\Colab-yoga\runtime\python.exe" -u "%LOCALAPPDATA%\Programs\Colab-yoga\bridge\colab_yoga_bridge.py" stop_all`；目录以 `COLAB_YOGA_DIR` 为准。
  2. 本人在 Colab 网页：右上角“代码执行程序 / Runtime” → “管理会话 / Manage sessions”，逐个终止。最终凭据永远是 `status` 的 `Active assignments: 0 | Burn rate: 0.00 CU/h`。
  3. 都不行且你有已登录 Google 的 Edge：`colab_cli.py stop --all` 的最后一档会调 `colab_sync.py --release-all`，经 `/tun/m/unassign/<endpoint>` 强杀并核验。这一档要先装浏览器驱动：
     - Playwriter：`npm install -g playwriter`，再给 Edge 装它的扩展（Chrome Web Store 上的 “Playwriter”），保持 Edge 打开并已登录 Google；非默认安装位置时设 `PLAYWRITER_ENTRY`。
     - 或 `@playwright/cli`：`npm install -g @playwright/cli`。
     - 或自备 BrowserMCP 桥脚本，路径写进 `COLAB_BROWSERMCP_BRIDGE` / `.secrets.json` 的 `browsermcp_bridge`。
- **双轨账单**：`colab_meter.py status` / `stop --all` 打印云端账本差值 + 墙钟折算（同样走浏览器标签页，需第 3 档的驱动）。

---

## 7. 故障排查

常见报错（缺凭据/未授权/预检失败/Colab-yoga runners/幽灵 `[?]` 实例/域名超时/MCP 代理断开/分片重下/测试拦截）的原因与逐条处理见 [`references/secrets-and-troubleshooting.md#故障排查`](references/secrets-and-troubleshooting.md#故障排查)。
