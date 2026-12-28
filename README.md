# colab-llm：在 Colab 上跑自己大模型的命令行工具（CLI）

中文 | [English](README.en.md)

[![CI](https://github.com/incredible404-rgb/colab-gpu-llm-service/actions/workflows/ci.yml/badge.svg)](https://github.com/incredible404-rgb/colab-gpu-llm-service/actions/workflows/ci.yml)

**从 1.5 起，这个项目就是一个命令：`colab-llm`。** 它在 Google Colab 租一张 96 GB 显存的 GPU，跑你选的大模型。登录、租机器、加载和换模型、看花费、决定留多久、释放，都在终端里完成。可以自己敲，也可以交给 agent。

```console
$ colab-llm up --wait --for 3h
$ colab-llm
余额 612.40 算力单元，每小时用 12.35，按现在的速度还能用 49.6 小时

G4  gpu-g4-s-…
  模型：Gemma-4-31B-it-ARA-Heretic-Q8_0（空闲 2 分钟）
  地址：http://127.0.0.1:3428/v1
  保留：留到 12-28 21:30；这台已用约 4.10
$ colab-llm down
```

模型跑起来以后，在这台电脑上的地址固定是 `http://127.0.0.1:3428`。浏览器打开就能对话，`/v1` 是 OpenAI 兼容接口。以后换机器、换模型，地址不变。

它没有窗口。想要窗口和托盘图标，用 [Colab-yoga](https://github.com/incredible404-rgb/Colab-yoga)。它自带这里的模型清单，不用再装本项目。

## 先看费用

GPU 是向 Google 租的，要用付费的 Colab 算力，来自 Colab Pro、Pro+、带 Colab 算力的 Google AI 订阅，或者[单独购买](https://colab.research.google.com/signup)。100 个算力单元（CU）约 10 美元，默认的 G4 每小时约 12 CU，也就是约 1.2 美元（2026 年 12 月，以 Colab 页面为准）。

**从分到机器起计费，到释放为止，有没有在对话都一样算钱。** 所以默认闲置 45 分钟就自动释放。电脑休眠时没人看管，Colab 一般在 20 到 35 分钟内收回机器。

## 开始使用

需要 Windows 10/11 或 Apple 芯片的 Mac，和 [uv](https://docs.astral.sh/uv/getting-started/installation/)。Python 和官方 Colab CLI 由 uv 一并装好。

```bash
uv tool install git+https://github.com/incredible404-rgb/colab-gpu-llm-service
colab-llm login        # 打开浏览器登录 Google，把授权码粘贴回来，只需一次
colab-llm up --dry-run # 检查一切是否就绪，不租机器
colab-llm up           # 租一台 G4，加载默认模型
colab-llm down         # 用完释放，停止计费
```

第一次用 Colab 的账号，要先去 [Colab 网页](https://colab.research.google.com/)同意一次条款。装完提示找不到 `colab-llm`，运行 `uv tool update-shell` 再重开终端。

`up` 要下载几十到一百多 GB 的权重，通常几分钟，慢的时候更久。加载失败会自动释放刚租的机器。

## 日常用法

| 想做什么 | 命令 |
|---|---|
| 看现在的状态、余额和下一步 | `colab-llm` |
| 没有空位时一直申请，最多 6 小时 | `colab-llm up --wait` |
| 换成另一个模型，机器不变 | `colab-llm up gemma4-31b` |
| 留 3 小时，到点释放 | `colab-llm keep --for 3h` |
| 闲置 20 分钟就释放 | `colab-llm keep --idle 20m` |
| 一直留着，自己释放 | `colab-llm keep --hold` |
| 看用掉了多少 | `colab-llm cost` |
| 看模型服务的日志 | `colab-llm logs` |
| 释放账号上的全部机器，包括在网页里和 Colab-yoga 开的 | `colab-llm down --all` |
| 换账号、退出登录 | `colab-llm login --switch`、`colab-llm logout` |

`--wait` 申请到机器的那一刻就开始计费。换模型会先删掉机器上原来的模型，再下载新的。不带 `--all` 的 `down` 只释放 `colab-llm` 自己开的机器。`keep` 的三个选项也能直接写在 `up` 后面。每台机器最多看管 24 小时，Colab 自己也可能更早收回。

## 模型

`colab-llm models` 列出自带的模型、大小和上下文长度。想用别的，给一个 Hugging Face 上 GGUF 模型的链接：

```bash
colab-llm models find https://huggingface.co/作者/模型   # 有哪些版本，G4 放不放得下，推荐哪个
colab-llm models add https://huggingface.co/作者/模型    # 加进清单，默认用推荐的版本
colab-llm models remove <名字>                         # 移除；自带的可以用 restore 放回
```

## 接到 agent

让 agent 用这个模型，填这几项（`colab-llm connect` 会打印出来）：

| 填什么 | 值 |
|---|---|
| OpenAI 兼容地址 | `http://127.0.0.1:3428/v1` |
| 模型名 | `colab-llm connect` 显示的名字 |
| API Key | 随便填，不校验 |

让 agent 替你管机器，把本仓库克隆进它的技能目录，它会读 [SKILL.md](SKILL.md)：

```bash
git clone https://github.com/incredible404-rgb/colab-gpu-llm-service.git ~/.claude/skills/colab-gpu-llm-service
```

每条命令都能加 `--json`：标准输出只有一个 JSON 对象，过程写到标准错误，失败时带 `code` 和 `error`。退出码 0 成功，1 失败，2 用法不对，3 需要本人登录，4 Colab 没有空位。命令从不停下来等输入，只有本人在终端里运行 `login` 时例外。

## 设置

一项都不填就能用。想从手机或别的电脑访问，或者设默认的系统提示词，把 [.secrets.example.json](.secrets.example.json) 复制成 `~/.config/colab-llm/settings.json` 再填；从克隆的仓库里运行时，文件是仓库根目录的 `.secrets.json`。Tailscale 三项要么全填，要么全空，步骤见[从别的设备访问](references/tailscale-serve.md)。

## 使用前要知道

- 本机地址只有这台电脑能访问，也拒绝其他网站的网页发来的请求。它不校验密钥，这台电脑上的程序都能用。
- 对话经 Google 自己的 Colab 通道传到你租的机器。这条通道每次放行 4 KB，所以字是一小批一小批出来的，内容不受影响。
- 能租到哪些型号、有没有空位，由 Google 决定。G4 经常要等。
- 云端机器释放后，上面的文件全部消失。
- **账号要一直有算力余额。** [Colab 的规则](https://research.google.com/colaboratory/faq.html)里，免费用户不能绕开笔记本界面这样使用；付费余额用完后，会退回免费用户的规则。它还禁止用多个账号绕开限制。Google 可以随时限制或停用账号，用不用、怎么用由你判断。
- `up --wait` 一次只发一个申请，被拒后隔至少 3 秒再问，Colab 说太频繁就放慢。Google 没有写明允许这样反复申请，介意就不要加 `--wait`：那样只在没有空位或断网时，一分钟内多试几次。

## 从旧命令换过来

`python -X utf8 scripts/colab_cli.py start | status | stop` 等旧命令照常可用，和 `colab-llm` 管的是同一台机器。从克隆的仓库运行新命令：`python -X utf8 scripts/colab_llm.py ...`，缺官方 Colab CLI 时，它会打印该运行的安装命令。十二个 `make_*_notebook.py` 已删，改用 `python -X utf8 scripts/colab_kernel.py <模型名>`，参数不变。

## 更多

- [工作原理和全部细节](references/details.md)：冷启动为什么快、心跳、浏览器后备轨道、本机工具桥、每个文件做什么
- [故障排查和全部设置](references/secrets-and-troubleshooting.md)
- [怎么估算费用](references/cu-budget.md)
- [参与开发](CONTRIBUTING.md)

## 许可

MIT，见 [LICENSE](LICENSE)。
