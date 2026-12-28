# 从克隆的仓库运行，与 Colab-yoga 协同

只想用的话，按 [README](../README.md) 用 `uv tool install` 装 `colab-llm` 就够了。这里写从克隆的仓库运行、保活、Colab-yoga runners 导出和浏览器后备轨道。

## 从克隆的仓库运行

| 项 | 要求 | 自检 |
|---|---|---|
| Colab 付费额度 | Colab Pro / Pro+ / 带 Colab 算力的 Google AI 订阅，或按量购买，账号能选 G4。估算见 [`cu-budget.md`](cu-budget.md) | `status` |
| 主机 | Windows 10/11 或 macOS（Apple 芯片），Python 3.12+，Git | `python --version` |
| 官方 Colab CLI | **google-colab-cli 0.8.0**，用 uv 装。固定版本，因为用到了它的内部接口 | `uv tool list` |
| Tailscale（可选） | 只有要从别的设备访问才需要，见 [`tailscale-serve.md`](tailscale-serve.md) | `tailscale version` |
| 浏览器驱动（可选） | 只有浏览器后备轨道需要，见文末 | — |

```bash
git clone https://github.com/incredible404-rgb/colab-gpu-llm-service.git
cd colab-gpu-llm-service
uv tool install "google-colab-cli==0.8.0"      # 没有 uv：python -m pip install uv，再 python -m uv tool install ...
python -X utf8 scripts/colab_llm.py login       # 本人登录一次；agent 走 SKILL.md 第 0 节的两步
python -X utf8 scripts/colab_llm.py up --dry-run
python -X utf8 scripts/colab_llm.py up
```

脚本会自己换到装有 google-colab-cli 的 Python 里运行，不需要 `colab` 在 PATH 上。令牌存在系统凭据库（Windows 凭据管理器 / macOS 钥匙串），和官方 CLI、Colab-yoga 共用；0.7.5 及更早版本留下的 `token.json` 首次使用时自动迁入。

设置放仓库根目录的 `.secrets.json`（从 `.secrets.example.json` 复制，已被 git 忽略），每一项都可以不填。填了 Tailscale 三项后，模型同时出现在 `http://qwen.<你的tailnet>.ts.net:443`，tailnet 内可见、默认免密；共享 tailnet 或暴露公网前按 [`secure-remote-service.md`](secure-remote-service.md) 加验证。

旧命令 `scripts/colab_cli.py launch` 读取 `notebooks/private/` 里的私有构建（缺失时回退 `notebooks/`），要先运行 `python -X utf8 scripts/colab_kernel.py <slug>`，并且需要 Tailscale 三项。

## 保活与 Colab-yoga 协同

- **30 秒内核心跳（`colab_keepalive.py`）**：`google-colab-cli`（0.7.5–0.8.0）创建的实例无新代码执行 21–35 分钟会被回收。`start` / `launch` / `yoga wake` 后台每 30 秒直连内核执行心跳（失败退回 `colab exec`）、每 60 秒 ping TFE。心跳顺带在云端机器里读 `/slots`，满 45 分钟无推理就释放；没确认释放成功就继续看管，每分钟重试。同一个进程还提供本机地址，并记下这台机器用了多少。电脑休眠后约 20 分钟云端自动回收。
- **与 Colab-yoga 不打架**：心跳顺带读 VM 内 `http://127.0.0.1:7860/health`（2 秒超时，忽略失败），检测到托盘在下载/装载模型或空闲倒计时延长时自动推迟空闲停机。双方经 `~/.config/colab-cli/sessions.json` 认出同一台机器：`up` / `start` 遇到 Colab-yoga 开的 G4 就在上面换模型，不再租第二台，看管仍归 Colab-yoga，失败只报告、不替停；`yoga wake` 以出现 `WAKE_URL:` 判定成功。
- **分工**：两边都能租、换模型、查看和释放，按习惯选一个；[Colab-yoga](https://github.com/incredible404-rgb/Colab-yoga) 是窗口，`colab-llm` 是命令行。

### 导出 Colab-yoga runners（固定三步）

1. 安装版装到 `%LOCALAPPDATA%\Programs\Colab-yoga`（macOS：`~/Library/Application Support/Programs/Colab-yoga`），免安装版解压任意目录均无需设环境变量：runners 默认写到 `%LOCALAPPDATA%\Colab-yoga`（macOS：`~/Library/Application Support/Colab-yoga`），同时刷新安装目录或 `install.json` 的 `appDir` 旧副本，并写 `local_mcp_bridge.json`（指向本仓库 `scripts/local_mcp.py`）。仅自定义位置时设 `COLAB_YOGA_DIR`。
2. 跑 `python -X utf8 scripts/colab_kernel.py --runners-only`（需同时生成本地私有 notebook 再用 `--all`），确认输出 `Exported Colab-yoga runners to: <路径>`。报 `skipped` 回到第 1 步；报 `Refused ... missing` 先补 `.secrets.json`。
3. 改过 `.secrets.json` 后必须重跑第 2 步刷新写死的 runners（含真实密钥，绝不提交）。

## 幽灵 `[?]` 实例与后备浏览器驱动

遇到 `colab sessions` 出现无本地名的 `[?]` 实例或 `stop --all` 后仍有 active，按成本从低到高处理：

1. **`colab-llm down --all`**（或旧命令 `stop --all`）：按机器编号逐台释放账号下的全部分配，不需要名字，也不需要浏览器或 Colab-yoga。`stop <slug>` 仅清理连续两次（间隔 5s）均为 `[?]` 的无名分配，绝不碰有名字的会话。
2. **Colab 网页手动终止**：右上角“代码执行程序 / Runtime” → “管理会话 / Manage sessions”，最终以 `status` 显示 `Active assignments: 0 | Burn rate: 0.00 CU/h` 为准。
3. **浏览器强杀与双轨账单**（`colab_sync.py --release-all`、`colab_meter.py`）：需已登录 Google 的浏览器并安装以下任一驱动：
   - Playwriter：`npm install -g playwriter` + Edge 扩展 “Playwriter”（自定义路径设 `PLAYWRITER_ENTRY`）；
   - 或 `@playwright/cli`：`npm install -g @playwright/cli`；
   - 或自备支持 `--stdin` 和命名会话的 BrowserMCP 兼容桥。配置后该桥独占执行，失败不重派。路径写入 `COLAB_BROWSERMCP_BRIDGE` / `.secrets.json` 的 `browsermcp_bridge`。
