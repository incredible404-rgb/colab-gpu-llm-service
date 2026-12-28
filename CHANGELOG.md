# 更新日志

## 1.5.0（2026-12-28）

**这个项目现在是一个命令行工具（CLI）：`colab-llm`。** 登录、租机器、加载和换模型、看花费、决定留多久、释放，都用它完成，不需要 Tailscale、浏览器或 Colab-yoga。

### 新增

- `uv tool install` 一条命令装好，官方 Colab CLI 也一并装上。
- 模型固定在 `http://127.0.0.1:3428`，换机器、换模型都不变。Tailscale 只在要从别的设备访问时才需要。
- `up --wait`：没有空位时一直申请，同一次等待不会租出两台。
- `keep`：机器留多久随时能改。`cost`：每台机器用了多少。`logs`：模型服务的日志。`logout`：退出登录。
- 每条命令都有 `--json`，退出码分得清「要本人登录」和「没有空位」，方便 agent 调用。
- 每周自动用最新的官方 Colab CLI 跑一遍测试，不合用会开 issue。

### 修复

- 再开一个模型时认不出已有的机器，会多租一台。
- 到点释放失败时，看管进程照样退出，机器没人管、继续计费。现在会留下来每分钟重试。
- 本机 Tailscale 断开时，正在用的模型会被当成闲置而释放。
- 换账号后，看管进程会把旧账号的登录写回来。

### 变动

- 查状态从 2.3 秒降到 1 秒左右。
- 官方 Colab CLI 升到 0.8.1，Strata 升到 0.2.42。Strata 这一版自带了 Colab 需要的修复，开机时不再现场编译。
- G4 的费用按每小时约 12 CU 写。
- 旧命令 `scripts/colab_cli.py ...` 照常可用。十二个 `make_*_notebook.py` 已删，改用 `scripts/colab_kernel.py <模型名>`。
- 需要 Python 3.12 以上，用 uv 安装时会自动准备。

### 测试情况

Windows 和 macOS 上的自动检查全部通过，租机、等待、换模型和释放用模拟的 Colab 服务器测过。**这一版没有在真的 Colab 机器上跑过**，第一次用时请留意账单，用完运行 `colab-llm` 确认没有机器在计费。

更早的版本见 [Releases](https://github.com/incredible404-rgb/colab-gpu-llm-service/releases)。
