# Qwen4-35B-A3B-Unbound-v1.4-Q8_0 · Colab G4

nokeep labs 在 Qwen4-35B-A3B 上的无审查微调 v1.4，8-bit GGUF。架构与官方版相同（35B 总参数、3B 激活参数的 MoE），支持视觉输入，主 GGUF 内置 MTP 草稿头。两片权重与视觉投影合计约 56.7 GiB。由 `colab_kernel.py` 统一生成，支持无头启动与现役模型间热切换。[Hugging Face 权重与模型卡](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-GGUF/tree/5602bf05badf05ff423cefbda65ce652deeab713)

| 项目 | 值 |
|---|---|
| slug / 生成脚本 | `qwen4-35b-unbound` / [`scripts/make_qwen4_35b_unbound_notebook.py`](../scripts/make_qwen4_35b_unbound_notebook.py) |
| 笔记本 | [`notebooks/qwen4-35b-unbound-g4-colab.ipynb`](../notebooks/qwen4-35b-unbound-g4-colab.ipynb) |
| Drive ID | `qwen4_35b_unbound_drive_id` / `QWEN4_35B_UNBOUND_DRIVE_ID` |
| CLI 启动 | `python -X utf8 scripts/colab_cli.py start qwen4-35b-unbound` |
| Magpie 模型 ID | `<magpie_provider>/Qwen4-35B-A3B-Unbound-v1.4-Q8_0` |

## 权重与组件

| 角色 | 文件 | 字节 | SHA-256 |
|---|---|---:|---|
| model（内置 MTP） | `Q8_0/Qwen4-35B-A3B-Unbound-Q8_0-00001-of-00002.gguf` | `38_232_743_872` | `53474f8016906fdc23895b404e79c3c88e6d64474ec644e033e010d18469517a` |
| shard（含 PLE 表，与官方版第二分片相同） | `Q8_0/Qwen4-35B-A3B-Unbound-Q8_0-00002-of-00002.gguf` | `21_760_487_616` | `537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e` |
| mmproj | `mmproj-BF16.gguf` | `902_822_592` | `0b6ddbf8bf4aa1ed9534457cd2cb694b16bea0914410e41c454dc6938018237e` |

版本固定在标签 `v1.4` 的提交。仓库 `main` 已是 v2.0，换版本时用 `--probe-hf` 重新核对。

## 与官方版的差别

- **采样**：按模型卡用 `--temp 0.7 --top-p 0.95 --top-k 20 --min-p 0.05`（官方版为 1.0 / 0.95 / 20 / 0.0）。
- **思考与模板**：沿用 `qwen4` 模板族，四档思考默认 `high`；模型卡建议日常聊天与写作用 `low`。
- **安全**：它对有害指令也会照做，接 MCP 读写本机文件时保留操作确认。
