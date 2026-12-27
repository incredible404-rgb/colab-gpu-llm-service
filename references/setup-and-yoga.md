# 首次装机、授权与 Colab-yoga 协同

本文件保存一次性环境准备、首次 OAuth 授权、从克隆到首启以及 Colab-yoga 托盘协同细节。日常启停命令见 [`../SKILL.md`](../SKILL.md)。

## 前置条件与安装

| 项 | 要求 | 自检 |
|---|---|---|
| Colab 付费额度 | 付费计算单元（CU）：Colab Pro / Pro+ / Ultra 订阅或按量购买，账号能选 G4（免费档不行）。费率与估算见 [`cu-budget.md`](cu-budget.md) | `colab usage` |
| 主机 | Windows 10/11 + Python 3.10+（`google-colab-cli` 需 3.12+，`uv` 自动管理）+ Git。保活与清理脚本按 Windows 编写；macOS/Linux 未验证 | `python --version` |
| Python 依赖 | 仅 `requests`，其余为标准库 | `pip install requests` |
| 官方 Colab CLI | **google-colab-cli 0.8.0**（固定版本：保活按其 21–35 分钟回收行为设计） | `colab --version` |
| Tailscale | 本机已安装并登录（≥ 1.78）；tailnet 建好 `svc:qwen` Service、`tag:colab`、OAuth 客户端，DNS 开启 **MagicDNS** 与 **HTTPS Certificates** | `tailscale version` |
| HF 令牌（可选） | 现役模型均为公开权重，不需要；仅受限/限速模型时由 `HF_TOKEN` 或 `~/.cache/huggingface/token` 自动转发 | — |
| Colab-yoga（可选） | Windows 托盘 / macOS 菜单栏 LLM GPU 管理台（不含视频/生图/ComfyUI），与本技能共用同一台 G4 | `python -X utf8 scripts/colab_cli.py yoga status` |
| 浏览器驱动（可选） | 仅后备轨道（网页同步、零 OAuth 查账与强杀）需要：Node.js + 已登录的自动化浏览器 + 配置桥或扩展 | 见下方兜底驱动 |

安装官方 CLI（`uv` 可通过 `winget install astral-sh.uv` 或 `pip` 安装）：

```bash
python -m pip install uv
python -m uv tool install "google-colab-cli==0.8.0"
python -m uv tool dir --bin
"$(python -m uv tool dir --bin)/colab" --version
```

本仓库脚本（`colab_cli.py`、保活守护进程）会自动在 `UV_TOOL_BIN_DIR`、`~/.local/bin`、`uv tool dir --bin` 查找 `colab`；仅在人的终端直接敲 `colab` 时才需 `python -m uv tool update-shell` 并重开终端。

## 首次 Google OAuth 授权（只做一次，由本人完成）

令牌存于系统凭据库（Windows 凭据管理器 / macOS 钥匙串；0.7.5 遗留 `token.json` 首次使用时自动迁入并删除）：

- **做法 A**：本人在自己的终端跑 `colab sessions`，浏览器打开链接授权后把授权码粘回终端回车。
- **做法 B（装了 Colab-yoga 时，无交互 stdin，agent 可代跑两步）**：先跑 `"$LOCALAPPDATA/Programs/Colab-yoga/runtime/python.exe" -u "$LOCALAPPDATA/Programs/Colab-yoga/bridge/colab_yoga_bridge.py" auth_url`（cmd 写成 `%LOCALAPPDATA%\Programs\Colab-yoga\...`，目录以 `COLAB_YOGA_DIR` 为准），把 JSON 里的 `auth_url` 交给本人打开；拿到授权码后把末尾 `auth_url` 换成 `auth_code <授权码>` 再跑一次。

授权完成后用 `colab usage` 核验 CU 余额。Tailscale 一次性 ACL / Service / OAuth 配置按 [`tailscale-serve.md`](tailscale-serve.md) 执行。

## 从克隆到第一次开机

```bash
git clone https://github.com/incredible404-rgb/colab-gpu-llm-service.git ~/.claude/skills/colab-gpu-llm-service
cd ~/.claude/skills/colab-gpu-llm-service
pip install requests
cp .secrets.example.json .secrets.json      # 填入必填四项；已被 .gitignore 忽略
python -X utf8 scripts/colab_kernel.py --list
python -X utf8 scripts/colab_cli.py status
python -X utf8 scripts/colab_cli.py start > start.log 2>&1 &
```

装法细节见 [`../README.md`](../README.md)。`.secrets.json` 必填四项：`api_key`（`LLAMA_API_KEY`）、`ts_client_id`（`TS_CLIENT_ID`）、`ts_client_secret`（`TS_CLIENT_SECRET`）、`tailnet_fqdn`（`TAILNET_FQDN`），优先级为 `.secrets.json` → 环境变量 → 占位符；占位符未替换时 `start`/`launch` 在开卡前直接拒绝退出。

- `start` 成功后接口为 `http://qwen.<你的tailnet>.ts.net:443/v1/models`（WebUI 仅 tailnet 内可见、默认免密；共享 tailnet 或暴露公网前按 [`secure-remote-service.md`](secure-remote-service.md) 启用 `--api-key-file`）。
- `start` / `launch` 在 `colab new` 前会做本地预检（`pythonw.exe`、Tailscale 在线、OAuth 换 token），可用 `--skip-preflight` 显式跳过。
- `launch` 是后台脱离拉起版本，优先读 `notebooks/private/`（缺失回退 `notebooks/`），需先 `python -X utf8 scripts/colab_kernel.py <slug>`。

## 保活与 Colab-yoga 协同

- **30 秒内核心跳（`colab_keepalive.py`）**：`google-colab-cli`（0.7.5–0.8.0）创建的实例无新代码执行 21–35 分钟会被回收。`start` / `launch` / `yoga wake` 后台每 30 秒直连内核执行心跳（失败退回 `colab exec`）、每 60 秒 ping TFE 并轮询 `/slots`，满 45 分钟无推理自动 `colab stop`。电脑休眠后约 20 分钟云端自动回收。
- **与 Colab-yoga 不打架**：心跳顺带读 VM 内 `http://127.0.0.1:7860/health`（2 秒超时，忽略失败），检测到托盘在下载/装载模型或空闲倒计时延长时自动推迟空闲停机。双方经 `~/.config/colab-cli/sessions.json` 复用同一台 G4；`start` 复用别人的会话时失败只报告、不替停；`yoga wake` 以出现 `WAKE_URL:` 判定成功。
- **分工**：起新实例、加新模型 → 本仓库 `start`；在已导出模型间切换、续时、查看、释放 → [Colab-yoga](https://github.com/incredible404-rgb/Colab-yoga)（其独立技能在该仓库 `skills/colab-yoga`）。

### 导出 Colab-yoga runners（固定三步）

1. 安装版装到 `%LOCALAPPDATA%\Programs\Colab-yoga`（macOS：`~/Library/Application Support/Programs/Colab-yoga`），免安装版解压任意目录均无需设环境变量：runners 默认写到 `%LOCALAPPDATA%\Colab-yoga`（macOS：`~/Library/Application Support/Colab-yoga`），同时刷新安装目录或 `install.json` 的 `appDir` 旧副本，并写 `local_mcp_bridge.json`（指向本仓库 `scripts/local_mcp.py`）。仅自定义位置时设 `COLAB_YOGA_DIR`。
2. 跑 `python -X utf8 scripts/colab_kernel.py --runners-only`（需同时生成本地私有 notebook 再用 `--all`），确认输出 `Exported Colab-yoga runners to: <路径>`。报 `skipped` 回到第 1 步；报 `Refused ... missing` 先补 `.secrets.json`。
3. 改过 `.secrets.json` 后必须重跑第 2 步刷新写死的 runners（含真实密钥，绝不提交）。

## 幽灵 `[?]` 实例与后备浏览器驱动

遇到 `colab sessions` 出现无本地名的 `[?]` 实例或 `stop --all` 后仍有 active，按成本从低到高处理：

1. **`stop --all` 自动升级**：装了 Colab-yoga 时先调 bridge `stop_all`（按 endpoint 释放账号下全部分配）；手动等价命令（Git Bash）：`"$LOCALAPPDATA/Programs/Colab-yoga/runtime/python.exe" -u "$LOCALAPPDATA/Programs/Colab-yoga/bridge/colab_yoga_bridge.py" stop_all`。而 `stop <slug>` 仅清理连续两次（间隔 5s）均为 `[?]` 的无名分配，绝不碰有名字的会话。
2. **Colab 网页手动终止**：右上角“代码执行程序 / Runtime” → “管理会话 / Manage sessions”，最终以 `status` 显示 `Active assignments: 0 | Burn rate: 0.00 CU/h` 为准。
3. **浏览器强杀与双轨账单**（`colab_sync.py --release-all`、`colab_meter.py`）：需已登录 Google 的浏览器并安装以下任一驱动：
   - Playwriter：`npm install -g playwriter` + Edge 扩展 “Playwriter”（自定义路径设 `PLAYWRITER_ENTRY`）；
   - 或 `@playwright/cli`：`npm install -g @playwright/cli`；
   - 或自备支持 `--stdin` 和命名会话的 BrowserMCP 兼容桥。配置后该桥独占执行，失败不重派。路径写入 `COLAB_BROWSERMCP_BRIDGE` / `.secrets.json` 的 `browsermcp_bridge`。
