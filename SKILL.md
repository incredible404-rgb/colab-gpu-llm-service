---
name: colab-gpu-llm-service
description: "在 Google Colab 付费 GPU（默认 G4 96GB）部署管理 GGUF 模型服务（llama.cpp、MTP 投机解码、Tailscale OpenAI 接口、心跳保活）：开机/启停续命、查 CU 余额与燃烧率、增删模型、显存核算、清幽灵实例、排障、对接 Colab-yoga 托盘。"
---

# Colab GPU LLM Service

把有限时、每局清空 `/content` 的 Colab G4（96GB 显存 + 176 GiB 内存）做成可重复冷启动的 GGUF 模型服务：权重经 32 路并发直写 `/dev/shm`，通过 Tailscale Service 暴露 `http://qwen.<你的tailnet>.ts.net:443`（OpenAI `/v1` + WebUI）。

**硬规则**

1. **CU 计费与释放**：G4 实测约 **10 CU/h**（开机后读 `start OK` 行的 `rate`，以 Colab 页面为准）；冷启动通常 2–2.5 分钟（大权重或慢网按 2–15 分钟计）。保活进程 45 分钟无推理流量自动 `colab stop`；任务结束必须 `stop --all` 并核验 `Active assignments: 0 | Burn rate: 0.00 CU/h`。
2. **密钥与公开边界**：`.secrets.json`、runners 与 `notebooks/private/`（已 `.gitignore`）含真实密钥，不回显、不提交、不外传；脱敏版用 `--sanitized` 写 `notebooks/`，每次生成完跑 `git status`。
3. **实时真源**：余额、费率与现役/归档模型清单以 `status` 和 `colab_kernel.py --list` 实时输出为准，不凭本文档作答。
4. **OAuth 首次授权归本人**：所有脚本关闭了 stdin；报错 `colab CLI is not authorized ... (SKILL.md section 0 ...)` 时立即停手并把授权链接交本人，绝不在 agent 终端直接跑交互式 `colab sessions`。
5. **执行姿势**：命令统一写成 `python -X utf8 scripts/...`；`start` 会阻塞数分钟至一小时（内部上限 3600s），**必须放后台运行并盯日志**（成功看 `[colab_cli] start OK in <秒>s`，失败核验 `Active assignments: 0`）。

## 0. 前置与首次授权（仅首次装机或令牌失效时读）

依赖 Windows 10/11 + Python 3.10+ + `requests` + **google-colab-cli 0.8.0**（`uv tool install "google-colab-cli==0.8.0"`）+ Tailscale（`svc:qwen` + MagicDNS + HTTPS）+ `.secrets.json` 必填四项（`api_key`、`ts_client_id`、`ts_client_secret`、`tailnet_fqdn`）。

首次装机、Google OAuth 授权（终端或 Colab-yoga bridge 两步法）、从克隆到首启、保活与 Colab-yoga 协同及 runners 导出步骤见 [`references/setup-and-yoga.md`](references/setup-and-yoga.md)；CU 预算估算见 [`references/cu-budget.md`](references/cu-budget.md)；全部可选字段与常见报错处理见 [`references/secrets-and-troubleshooting.md`](references/secrets-and-troubleshooting.md)。

## 1. 日常命令速查

```bash
# 启停与状态（主力 Track A：官方 CLI + 30s 内核心跳 + 45m 空闲自停）
python -X utf8 scripts/colab_cli.py status                                          # 只读：CU 余额、燃烧率、活跃会话、心跳
python -X utf8 scripts/colab_cli.py start [<slug>] [--gpu G4] [--idle-min 45] [--no-verify] [--keep-on-fail] [--skip-preflight]   # 放后台运行
python -X utf8 scripts/colab_cli.py launch [<slug>] [--skip-preflight]              # 后台脱离拉起，轮询 /health
python -X utf8 scripts/colab_cli.py verify [<slug>]                                 # 只重跑验证格
python -X utf8 scripts/colab_cli.py stop <slug>                                     # 停单会话并清连续两次出现的 [?] 残留；不动有名会话
python -X utf8 scripts/colab_cli.py stop --all                                      # 释放账号下全部分配（含 Colab-yoga）；遇幽灵实例自动逐级升级

# 模型管理（首选链接免改代码；进仓库四步法与归档见 references/model-lifecycle.md）
python -X utf8 scripts/colab_kernel.py --list                                       # 现役 MODELS 与归档 ARCHIVED_MODELS
python -X utf8 scripts/add_model.py inspect <HF链接>                                 # 预检量化版本是否放得进 G4
python -X utf8 scripts/add_model.py add <HF链接> [--choice <id>]                     # 登记 user_models.json 并导 runners（不预先注入未加载模型到 Magpie）
python -X utf8 scripts/colab_kernel.py --probe-hf <repo> [rev]                      # HF Range 预检：rev、sha256、PLE 表、聊天模板
python -X utf8 scripts/colab_kernel.py --runners-only                               # 只刷新 Colab-yoga runners（含规格元数据），不写 notebook
python -X utf8 scripts/colab_kernel.py --all [--sync-magpie]                        # 生成全量 notebook 并导 runners（--sync-magpie 按当前在跑模型同步）
python -X utf8 scripts/colab_kernel.py <slug> --sanitized --output-dir dist/        # 生成可公开脱敏副本

# Colab-yoga 协同 & 兜底轨道 & 测试
python -X utf8 scripts/colab_cli.py yoga [gui | wake | status | stop]
python -X utf8 scripts/colab_meter.py status | stop --all                           # 浏览器双轨账单与强杀
python -X utf8 scripts/colab_sync.py --release-all                                  # 浏览器零 OAuth 强杀全部实例
cd scripts && python -X utf8 -m unittest discover -p "test_*.py"                    # 本地全套单测
```

## 2. 轨道分工与幽灵实例处理

- **Track A（默认主力）**：`colab_cli.py` + 30s 内核心跳（防 21–35 分钟回收）+ 45m 空闲自停。
- **Colab-yoga 托盘**：与 Track A 共用同一台 G4（`~/.config/colab-cli/sessions.json`），适合切换已导出模型、续时、查看状态与释放。
- **Track B（兜底）**：浏览器网页版与零 OAuth `/tun/m`（`colab_meter.py` / `colab_sync.py`），用于免释放热切换、CLI 异常或强杀 `[?]` 幽灵实例。
- **幽灵 `[?]` 实例三档处置**（前两档不需浏览器）：① `stop --all` 自动调 Colab-yoga bridge `stop_all`；② 本人在 Colab 网页「管理会话」终止；③ `colab_sync.py --release-all` 经浏览器强杀（驱动安装见 [`references/setup-and-yoga.md`](references/setup-and-yoga.md)）。

## 3. 模型索引与参考分流

内核支持 `llama.cpp b13665`（CUDA 12.8，`--moe-cache-fit`）与 `Strata v0.2.42`（`control 0.1.94` + `engine 0.1.94` + `DFlash2`）及 Tailscale 1.106.3，进程组记于 `/content/.llm_8081.pgid`。

| 现役 `slug` | 服务端 `alias` | 参考文档 |
|---|---|---|
| `qwen38-huihui-v2-q5-strata`（默认） | `Huihui-Qwen3.8-Flash-Next-abliterated-v2-UD-Q5_K_XL-Strata` | [`qwen38-flash-next-strata-g4.md`](references/qwen38-flash-next-strata-g4.md) |
| `qwen38-heretic2-q8-strata` | `Qwen3.8-Flash-Next-Heretic-2-Q8_0-Strata` | [`qwen38-flash-next-strata-g4.md`](references/qwen38-flash-next-strata-g4.md) |
| `qwen38-huihui-v2-q5` | `Huihui-Qwen3.8-Flash-Next-abliterated-v2-UD-Q5_K_XL` | [`qwen38-flash-next-strata-g4.md`](references/qwen38-flash-next-strata-g4.md) |
| `qwen38-huihui-v2-strata` | `Huihui-Qwen3.8-Flash-Next-abliterated-v2-UD-Q4_K_XL-Strata` | [`qwen38-flash-next-strata-g4.md`](references/qwen38-flash-next-strata-g4.md) |
| `qwen38-huihui-v2` | `Huihui-Qwen3.8-Flash-Next-abliterated-v2-UD-Q4_K_XL` | [`qwen38-flash-next-huihui-v2-g4.md`](references/qwen38-flash-next-huihui-v2-g4.md) |
| `gemma4-31b` | `Gemma-4-31B-it-ARA-Heretic-Q8_0` | [`gemma4-31b-g4.md`](references/gemma4-31b-g4.md) |
| `qwen38-27b-rvn` | `Qwen3.8-27B-RVN-Heretic-BF16` | [`qwen38-27b-rvn-g4.md`](references/qwen38-27b-rvn-g4.md) |
| `glm53-flash` | `GLM-5.3-Flash-Uncensored-GSQ-RCO-Q4` | [`glm53-flash-g4.md`](references/glm53-flash-g4.md) |
| `qwen4-35b-a3b` | `Qwen4-35B-A3B-UD-Q8_K_XL` | [`qwen4-35b-a3b-g4.md`](references/qwen4-35b-a3b-g4.md) |
| `qwen4-35b-unbound` | `Qwen4-35B-A3B-Unbound-v1.4-Q8_0` | [`qwen4-35b-unbound-g4.md`](references/qwen4-35b-unbound-g4.md) |

归档（不暴露但可按 slug 单独启动）：`qwen38-fn`、`qwen38-fn-nl`、`qwen35-122b`、`nemotron-120b`、`gemma4-31b-ortenzya`。

## 按需参考

- [`references/setup-and-yoga.md`](references/setup-and-yoga.md) — 首次装机、OAuth、克隆首启、保活机制、Colab-yoga runners 导出与兜底浏览器驱动
- [`references/model-lifecycle.md`](references/model-lifecycle.md) — `add_model.py`、进仓库四步法（显存/PLE/MTP/模板红线）、归档恢复、[`scripts/bench_ab.py`](scripts/bench_ab.py) A/B 基准与网络/MCP 桥
- [`references/tailscale-serve.md`](references/tailscale-serve.md) / [`references/secure-remote-service.md`](references/secure-remote-service.md) — Tailscale 一次性配置与公网鉴权
- [`references/secrets-and-troubleshooting.md`](references/secrets-and-troubleshooting.md) — 全部可选环境变量与常见报错逐条排查
