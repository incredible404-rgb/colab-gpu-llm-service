---
name: colab-gpu-llm-service
description: "用命令行工具 colab-llm 在 Google Colab 付费 GPU（默认 G4 96GB）跑大模型：开机与换模型、查状态与 CU 余额、改保留时间、释放、显存核算与增删模型、排障及对接 Colab-yoga。"
---

# Colab GPU LLM Service

这个项目从 1.5 起是命令行工具（CLI）。用 `colab-llm` 在 Colab 租 GPU、加载模型、看花费、释放。不需要 Colab-yoga、浏览器或 Tailscale。模型就绪后在本机是 `http://127.0.0.1:3428/v1`（OpenAI 兼容，不校验密钥）。

命令名：装过就用 `colab-llm`；只有克隆的仓库时用 `python -X utf8 scripts/colab_llm.py`，参数相同。agent 一律加 `--json`：标准输出是一个 JSON 对象，看 `ok`，失败看 `code` 和 `error`。退出码：0 成功，1 失败，2 用法不对，3 要本人登录，4 Colab 没有空位。

**硬规则**

1. **计费**：G4 约 12 CU/小时（约 1.2 美元），从分到机器起算，闲着也算。`up` 是花钱的动作，用户要求了才跑；`--wait` 会在几小时后突然开始计费，先说明。用完 `down`，再用 `status --json` 确认 `machines` 为空。
2. **`down --all` 会停掉账号上的全部机器**，包括用户在网页里开的笔记本和 Colab-yoga 的。不带参数的 `down` 只停 `colab-llm` 自己开的那台；别处开的要写上编号，先问用户。
3. **`up` 放后台跑**：下载几十到一百多 GB，常要几分钟，最长一小时。过程在标准错误里，成功的最后一行是 JSON。失败时它会释放自己刚租的机器，仍要用 `status` 核实。
4. **条款**：账号必须有正的算力余额，余额用完后这种用法不被 Colab 允许；不要用多个账号绕开限制，也不要自己加跑申请循环。
5. **登录归本人**：退出码 3 时停手，走第 0 节。不要跑会等输入的 `colab sessions`。
6. **密钥**：设置文件、runners 和 `notebooks/private/` 含真实密钥，不回显、不提交、不外传。
7. **以实时输出为准**：余额、费率、模型清单问命令，不凭本文档回答。

## 0. 安装与登录

```bash
uv tool install git+https://github.com/incredible404-rgb/colab-gpu-llm-service   # 官方的 google-colab-cli 会一并装好
colab-llm login --json                 # 得到 url，交给本人在浏览器里打开并允许
colab-llm login --code <授权码>         # 本人把 Google 显示的授权码给你后运行
colab-llm up --dry-run --json          # 全部检查一遍，不租机器
```

设置一项都不用填。从克隆的仓库运行、Tailscale、Colab-yoga runners 导出和浏览器后备轨道见 [`references/setup-and-yoga.md`](references/setup-and-yoga.md)。

## 1. 命令

```bash
colab-llm status --json                       # 余额、每小时速率、机器、模型、闲置多久、保留到何时、已用多少
colab-llm up [模型] [--wait [6h]] [--idle 45m | --for 3h | --hold] [--gpu G4] --json   # 没机器就租，有就换模型；放后台
colab-llm connect --json                      # base_url、model，给别的程序用
colab-llm keep --for 3h | --idle 20m | --hold # 改保留时间，一分钟内生效
colab-llm down [编号] | --all                  # 释放
colab-llm models --json                       # 清单；models find <链接> | add <链接> [--choice <id>] | remove <名> | restore <名>
colab-llm cost --json                         # 每台机器用了多少
colab-llm logs -n 80                          # 模型服务的日志，排障先看它
```

`status` 里 `kept_by` 是 `colab-llm`（可以 `keep`）、`colab-yoga`（在它的窗口里改）或 `null`（没人看管，Colab 会在 20–35 分钟内收回）。`up` 发现有一台这台电脑认不出的同型号机器时会拒绝，不会再租第二台。

## 2. 旧命令与后备轨道

`python -X utf8 scripts/colab_cli.py start | launch | verify | yoga | status | stop` 照常可用，和 `colab-llm` 是同一套代码、同一台机器。维护仓库时用：

```bash
python -X utf8 scripts/colab_kernel.py --list                              # 现役与归档模型
python -X utf8 scripts/colab_kernel.py --probe-hf <repo> [rev]             # 进仓库前的 HF 预检
python -X utf8 scripts/colab_kernel.py --runners-only                      # 只刷新 Colab-yoga runners
python -X utf8 scripts/colab_kernel.py --all [--sanitized]                 # 生成全部 notebook；会话在跑时别重跑
python -X utf8 -m unittest                                                 # 全套离线测试，在仓库根目录
```

- **Colab-yoga**：窗口版，和 `colab-llm` 共用登录和机器。它开的机器由它看管。
- **释放不掉的机器**：`down --all` 按编号逐台释放，不需要名字。还剩下就让本人在 Colab 网页「管理会话」里终止；最后才用浏览器驱动 `python -X utf8 scripts/colab_sync.py --release-all`。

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

- [`references/setup-and-yoga.md`](references/setup-and-yoga.md) — 从克隆的仓库运行、保活机制、Colab-yoga runners 导出与兜底浏览器驱动
- [`references/details.md`](references/details.md) — 工作原理与旧命令的全部细节；[`references/cu-budget.md`](references/cu-budget.md) — 费用估算
- [`references/model-lifecycle.md`](references/model-lifecycle.md) — `add_model.py`、进仓库四步法（显存/PLE/MTP/模板红线）、归档恢复、[`scripts/bench_ab.py`](scripts/bench_ab.py) A/B 基准与网络/MCP 桥
- [`references/tailscale-serve.md`](references/tailscale-serve.md) / [`references/secure-remote-service.md`](references/secure-remote-service.md) — Tailscale 一次性配置与公网鉴权
- [`references/secrets-and-troubleshooting.md`](references/secrets-and-troubleshooting.md) — 全部可选环境变量与常见报错逐条排查
