# Qwen4-35B-A3B-UD-Q8_K_XL · Colab G4

使用 Unsloth Dynamic 3.1 8-bit GGUF 的 Qwen4-35B-A3B，采用 35B 总参数、3B 激活参数的 MoE 架构，支持视觉输入和原生 1M 上下文。主 GGUF 内置 BF16 MTP 草稿头，两片模型权重与视觉投影合计约 58.9 GiB。由 `colab_kernel.py` 统一生成，支持无头启动与现役模型间热切换。[Hugging Face 权重与模型卡](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/baa46a43ed24a6d0a8f058087cab2cae7f4e84cd)

| 项目 | 值 |
|---|---|
| slug / 生成脚本 | `qwen4-35b-a3b` / [`scripts/make_qwen4_35b_notebook.py`](../scripts/make_qwen4_35b_notebook.py) |
| 笔记本 | [`notebooks/qwen4-35b-a3b-g4-colab.ipynb`](../notebooks/qwen4-35b-a3b-g4-colab.ipynb) |
| Drive ID | `qwen4_35b_drive_id` / `QWEN4_35B_DRIVE_ID` |
| CLI 启动 | `python -X utf8 scripts/colab_cli.py start qwen4-35b-a3b`（或 `launch qwen4-35b-a3b`） |
| Magpie 模型 ID | `<magpie_provider>/Qwen4-35B-A3B-UD-Q8_K_XL` |

## 权重与组件

| 角色 | 文件 | 字节 | SHA-256 |
|---|---|---:|---|
| model（内置 BF16 MTP） | `UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf` | `40_530_169_952` | `fd55f4db710a8b485d1cbc9fdf251e3e66291c23b97c7215cd97f327687fa9c7` |
| shard（含 PLE 表） | `UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00002-of-00002.gguf` | `21_760_487_616` | `537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e` |
| mmproj | `mmproj-BF16.gguf` | `902_822_144` | `db3ccef727493272bd338ca87a3e186caaf5fe442118de1c561f7e07ac15a70e` |

## 运行与显存/内存混合布局

- **显存与内存盘**：启动检查至少 45,000 MiB 总显存，内存盘规划为运行时预留 45 GiB。含 PLE 表的第二分片优先写入 `/dev/shm`，供加载时映射并预填充页表。加载后回收仅驻留 GPU 的内存盘副本。
- **上下文**：G4 配置使用单个 262,144 token 槽位，最大输出 65,536 token。
- **采样**：`--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0`。
- **投机解码**：llama.cpp b12973 使用 `--spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-p-min 0.50` 加载内置草稿头。
- **聊天模板**：四档思考为 `low / medium / high / xhigh`，默认 `high`。`medium` 映射到原生 `high` 并注入独立的简短思考指令。传 `reasoning_effort='off'` 或 `enable_thinking=false` 可关闭思考。

## G4 实测

| 指标 | 结果 |
|---|---|
| 冷启动至 `/health` | 待实测 |
| 模型就绪后的显存与主机内存占用 | 待实测 |
| 解码吞吐与 MTP 草稿接受率 | 待实测 |
