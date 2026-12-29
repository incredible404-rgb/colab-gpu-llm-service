# `.secrets.json`、环境变量与故障排查

全部设置与常见报错。日常用 `colab-llm` 一项都不用设。

## `.secrets.json` 与环境变量

用 `uv tool install` 装的 `colab-llm` 读 `~/.config/colab-llm/settings.json`，自己加的模型记在同目录的 `user_models.json`；从克隆的仓库运行时读仓库根目录的 `.secrets.json`。两个文件格式相同。

由 `.secrets.example.json` 复制并填写。每一项都可以不填。Tailscale 三项（`ts_client_id`、`ts_client_secret`、`tailnet_fqdn`）要么全填，要么全空：只填了一部分，`up` / `start` 会在租机器之前报 `missing ... in .secrets.json / environment`。旧命令 `launch` 经 tailnet 看模型是否就绪，所以三项都要。每个字段也可用同名环境变量代替，优先级 `.secrets.json`（填的是真值时）→ 环境变量 → 占位符；`.secrets.json` 里还没改的 `<YOUR_...>` 占位符和空字符串 `""` 都算“没填”，会让位给环境变量。保活守护进程用同一个加载器，所以两处看到的值一致。想把密钥放在仓库外（技能目录被重装会覆盖仓库文件），就不建 `.secrets.json`，只设下表环境变量；环境变量要设成用户级（系统设置或 `setx`），否则计划任务兜底拉起的保活进程读不到当前终端里的临时变量。

| 字段 | 环境变量 | 含义 |
|---|---|---|
| `api_key` | `LLAMA_API_KEY` | 可选，默认 `local`。你自定义的任意长随机串。它被写进运行时的 `<root_dir>/.llama-api-key`，生成的 notebook 内部调用和本仓库脚本（`remote_check`、`bench_ab.py`）访问 `/v1` 时都会带 `Authorization: Bearer <api_key>`。**llama-server 启动时没有 `--api-key` / `--api-key-file`，不校验它**：tailnet 内任何能连上 `<service>.<tailnet>.ts.net:443` 的设备都能免密调用 `/v1`、打开 WebUI；配了文件桥时，还能经 `--ui-mcp-proxy` 暴露的 MCP 代理读、写、移动、删除本机文件。这是有意的（WebUI、Magpie 免密即开即用），所以 **tailnet 就是唯一的门，`api_key` 目前不构成访问控制**。把 tailnet 共享给别人（共享设备、邀请成员、开 Funnel/Tunnel）之前，先在 ACL 里只放行自己的设备，或者改代码给 llama-server 加回 `--api-key-file`（做法见 [`secure-remote-service.md`](secure-remote-service.md)），并停掉文件桥 |
| `ts_client_id` | `TS_CLIENT_ID` | 用 Tailscale 时填。Tailscale OAuth 客户端 ID（权限仅 Auth Keys: Write，标签 `tag:colab`） |
| `ts_client_secret` | `TS_CLIENT_SECRET` | 用 Tailscale 时填。上述 OAuth 客户端的 secret，运行时用它现签一次性、临时的节点认证密钥 |
| `tailnet_fqdn` | `TAILNET_FQDN` | 用 Tailscale 时填。服务域名，形如 `qwen.<你的tailnet>.ts.net`；第一段就是你在 Tailscale 里建的 Service 名（默认 `qwen`，要换名见下面的 `service_name`） |
| `service_name` | `TS_SERVICE_NAME` | 可选，默认 `qwen`。运行时发布的 Tailscale Service 是 `svc:<service_name>`；改名时 Tailscale 里建的 Service、ACL 里的 `svc:...` 和 `tailnet_fqdn` 第一段都要同名，不一致时生成 notebook 会在下载权重前就报错 |
| `local_tailscale_ip` | `LOCAL_TAILSCALE_IP` | 可选，仅 MCP 用。运行 `scripts/local_mcp.py`（Pi 原生工具桥）那台主机的 Tailscale IP。**不填则生成的 notebook 整个跳过本机工具桥**（不起隧道线程，WebUI 也没有 `local_mcp` 条目，`start` 也不自动拉起本机桥），其余功能不受影响 |
| `*_drive_id`（每个现役模型一项） | 见 `scripts/secrets_config.py` | 可选。该模型 notebook 在你 Google Drive 里的文件 ID，仅 `--sync-colab`（网页后备轨道）需要；`colab_kernel.py` 生成时会从本机 Drive 客户端数据库自动解析并回填 |
| `webui_system_prompt` | `WEBUI_SYSTEM_PROMPT` | 可选。写进 WebUI 配置的默认系统提示；默认为空（不设系统提示）。多行文本在 JSON 里写成带 `\n` 的字符串，或写成 `file:<路径>` 从该文件读取（支持 `~`） |
| `notebooks_dir` | `COLAB_NOTEBOOKS_DIR` | 可选。生成私有 notebook 后额外镜像到的 Drive “Colab Notebooks”文件夹；默认不镜像（见下方安全说明） |
| `magpie_provider` | `MAGPIE_PROVIDER` | 可选（旧配置兼容保留）。推荐安装 [Colab-yoga](https://github.com/incredible404-rgb/Colab-yoga) 自带的原生动态插件 `plugins/magpie-colab-yoga`，由 Magpie 按当前已加载模型实时暴露，不再改写 `providers.json` |
| `browsermcp_bridge` | `COLAB_BROWSERMCP_BRIDGE` | 可选。BrowserMCP 桥脚本（`.mjs`）路径，配置后仅使用此桥，回执异常先核对账户和 Drive；不设则直接用 Playwriter / playwright-cli |

示例文件里的 `<YOUR_...>` 都是占位符，不是可用值（直接复制不改，等于没填）；可选的后几项（`service_name` 及之后）不在示例文件里，需要时手动加键，可选项写成 `""` 等同于没填。其余可调环境变量：

| 环境变量 | 作用 |
|---|---|
| `COLAB_YOGA_DIR` | 可选。指定 Colab-yoga 目录：runners 与 `local_mcp_bridge.json` 写到这里（不存在会创建），`colab_cli.py yoga` 也用它。不设时 runners 写到 `%LOCALAPPDATA%\Colab-yoga`，`colab_cli.py yoga` 依次找 `install.json` 的 `appDir`、`%LOCALAPPDATA%\Programs\Colab-yoga` |
| `DRIVEFS_DB` | 指定 Drive 客户端元数据库路径（自动解析 Drive 文件 ID 用） |
| `PLAYWRITER_ENTRY` | Playwriter 的 `dist/index.js` 路径；默认是全局 npm 前缀下的位置 |
| `HF_TOKEN` | 转发到运行时的 Hugging Face 令牌 |
| `COLAB_LLM_HOME` | `colab-llm` 放设置、保留时间和用量记录的目录，默认 `~/.config/colab-llm` |
| `COLAB_LLM_PORT` | 本机地址的端口，默认 `3428`。看管进程启动时读取 |
| `COLAB_LLM_LANG` | 命令行的语言，`zh` 或 `en`；默认跟随系统 |
| `COLAB_KEEPALIVE_BEAT` | 设为 `exec` 时心跳改回每拍起一次 `colab exec`（默认在守护进程内执行，失败自动回退） |
| `COLAB_UPDATE_CHECK` | 设为 `0` 关闭更新提示。默认 `colab_cli.py`（`--help` 除外）每天最多询问一次 GitHub 的最新发布版本，有新版本时在 stderr 提示一行并附更新命令；缓存新鲜时不重复起 `git` 子进程，本地更新版本后会立即重新核对；只提示，不拉取。看到提示时转告用户，由用户决定是否更新 |
| `UV_TOOL_BIN_DIR` / `XDG_BIN_HOME` | uv 的工具可执行目录；脚本在 PATH 里找不到 `colab` 时也会查这里和 `~/.local/bin` |

**含密钥的产物不要外传。** 不带 `--sanitized` 生成的 notebook 内嵌 `api_key` 与 Tailscale OAuth secret，默认写进被 `.gitignore` 忽略的 `notebooks/private/`（`notebooks/` 里已提交的是脱敏版，不会被它覆盖）。把它镜像进 Google Drive 是显式选择：设了 `notebooks_dir` / `COLAB_NOTEBOOKS_DIR`，或命令行带 `--mirror-drive`（探测本机 My Drive）才会复制，且只在输出目录是默认位置时发生。每次私有构建跑完仍执行 `git status`；要发布时用 `--sanitized` 生成脱敏副本（默认就写 `notebooks/`）。早期版本把私有构建写在 `notebooks/` 里的话，`launch` 在 `notebooks/private/` 没有时仍会读它，下一次生成就会落到 `notebooks/private/`。

---

## 故障排查

| 现象 | 原因与处理 |
|---|---|
| `missing ... in .secrets.json / environment` | Tailscale 三项只填了一部分，或还有 `<YOUR_...>` 占位符没改；补齐，或三项都留空。这个检查在租机器之前 |
| `google-colab-cli is not installed` | 从克隆的仓库运行时要另装官方 CLI，报错里就是该运行的命令，不需要重开终端。用 `uv tool install` 装的 `colab-llm` 已经带着它 |
| `not signed in to Google`（`--json` 时退出码 3） | 本人运行一次 `colab-llm login`；agent 走 `SKILL.md` 第 0 节的两步，不要自己等输入 |
| 退出码 4，或 `Colab has no free machine` | Colab 现在没有空闲的这种 GPU。`colab-llm up --wait` 每次被拒后马上再申请，最多 6 小时（`--wait 10h` 可改）；同一次等待不会租出两台 |
| `there is already a G4 on this account ...` | 账号上有一台这台电脑认不出的 G4，例如在网页里开的。为了不多花一份钱，没有再租。不要了就 `colab-llm down <编号>` |
| `connect` 没有地址，或 `the port is taken` | 别的程序占着 3428。关掉它，看管进程一分钟内会再试；或换 `COLAB_LLM_PORT` 后重新 `up` |
| 本机地址返回 502 | 云端机器连不上或已被收回，看 `colab-llm status`。机器还在而模型没起来，看 `colab-llm logs` |
| `preflight failed, nothing was allocated` | 开卡前的本地预检没过，按列出的条目逐项修（CLI 的 `pythonw.exe`、本机 Tailscale 在线、Tailscale OAuth 凭据）；确认无碍再加 `--skip-preflight` |
| 固定地址返回 `403 Cross-origin request not allowed (see --cors-origins)` | llama.cpp b12973 开着 `--ui-mcp-proxy` 时默认只认 localhost。内核已把 `http://<service>:443` 与 `https://<service>` 写进 `--cors-origins`；旧 runners 重跑 `colab_kernel.py --runners-only` 后重新唤醒并加载。换用别的域名时把它的完整来源（含非默认端口）也加进去 |
| `Refused to export Colab-yoga runners` | Tailscale 三项（`ts_client_id`、`ts_client_secret`、`tailnet_fqdn`）只填了一部分，报错里列出了缺的；补齐，或三项都留空（不用 Tailscale），再重跑 `colab_kernel.py --runners-only` |
| 终端报 `UnicodeEncodeError` | 控制台编码不是 UTF-8。统一用 `python -X utf8 scripts/...` 运行（入口也已强制 UTF-8，只有旧版脚本才会在这里失败）。`start` 在分配之后遇到任何异常都会释放本次创建的实例，仍要 `status` 核验 |
| `Colab-yoga not found at ...` | 未装可选的 Colab-yoga：从其仓库安装，或设 `COLAB_YOGA_DIR` 指向现有安装；核心命令不受影响 |
| Colab-yoga 看不到本仓库的模型，输出里有 `skipped exporting runners` | `LOCALAPPDATA` 与 `COLAB_YOGA_DIR` 都没设且默认安装目录不存在；按 [`setup-and-yoga.md`](setup-and-yoga.md) 的“导出 runners”重做，并确认出现 `Exported Colab-yoga runners to:` |
| `this account may not use this GPU` | 账号没有这种 GPU 的资格，或算力单元用完了。看 `colab-llm status` 的余额 |
| 实例 20～35 分钟后无故消失 | 心跳进程没在跑（电脑休眠或进程被杀）；`status` 看心跳计数，`start` / `launch` 才会拉起保活 |
| `stop <slug>` 后仍有 active | 先看末尾提示：只剩有名字的会话（如 Colab-yoga）就是它们仍在运行，不是残留，按需单独停；`[?]` 已由 `stop <slug>` 按 endpoint 清过，清不掉的才走下一行 |
| `down --all` 或 `stop --all` 后仍有机器 | 先再运行一次；再到 Colab 网页“管理会话”手动终止；最后才是浏览器驱动（见 [`setup-and-yoga.md`](setup-and-yoga.md)）。以 `status` 显示 0 为准 |
| 浏览器后备轨道报 `playwriter is not installed`，或各档都不可用 | 没装驱动：按 [`setup-and-yoga.md`](setup-and-yoga.md) 装 Playwriter 或 `@playwright/cli`，并确认 Edge 里已登录 Google。急着停机用 `colab-llm down --all`，不需要浏览器 |
| 域名超时或解析不到 | Service 审批刚生效需几秒到十几秒，重试；确认本机 Tailscale ≥ 1.78 且在同一 tailnet，DNS 设置里开了 MagicDNS 与 HTTPS Certificates，ACL 含 `autoApprovers.services`（见 [`tailscale-serve.md`](tailscale-serve.md)） |
| WebUI 的 MCP 卡片报 `proxy error: Failed to read connection` | 运行时那头的隧道已通，但本机 `:3426` 没有程序在接：在 `local_tailscale_ip` 那台主机上运行 `python -X utf8 scripts/local_mcp.py start`（或点 Colab-yoga MCP 卡片的「启动」），再点卡片上的刷新。缺 Node.js 或全局 `@earendil-works/pi-coding-agent` 时它会直接报错、不写配置；日志在 `~/.config/colab-cli/local-mcp.log`，日志里出现 `extra listener ... not started` 表示 Tailscale 当时未连上，连上后 `stop` 再 `start`。重复启动是安全的：已在跑时复用同一进程；端口被别的程序占用则报错并保留对方 |
| 首格报「需要重新启动服务，但缺少上次为扩大提示缓存而删掉的分片副本」 | 配置变更触发重启，再跑一次首格即自动重下被回收的显存专用分片 |
| 测试失败 | 在仓库根目录跑 `python -X utf8 -m unittest`，按失败的模块名定位；改过 `MODELS` 声明多半是 AST/指纹检查在拦 |
