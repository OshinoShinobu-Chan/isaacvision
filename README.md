# IsaacVision

IsaacVision 将《以撒的结合：忏悔》v1.7.9b.J835 的单人游戏接入 Gymnasium。在 Linux/Wine 下用 Python 指定种子、逐步执行动作并读取 RGB 画面。

- [IsaacEnv 环境指南：架构、快速开始与分辨率设置](docs/isaac-env.md)
- [默认配置](isaacvision.toml)（本机差异写入 `isaacvision.local.toml`）
- [上游版本、修改和 MIT 声明](THIRD_PARTY.md)

## 提交前检查

在 Linux 上准备好 Git、[uv](https://docs.astral.sh/uv/) 和 Xvfb。在仓库根目录执行以下命令，每次克隆后安装一次钩子。检查无需游戏文件或 Wine。

```sh
uv sync --locked
uv run --locked pre-commit install
uv run --locked pre-commit run --all-files
```

- **本地提交**：[pre-commit](.pre-commit-config.yaml) 用 Ruff 检查暂存的 Python 代码、导入顺序和格式，检查变动的 Wine 启动脚本语法，再用 pytest 运行 `tests/` 下的全部测试。检查失败会阻止提交。本机缺少 Xvfb 时会跳过窗口测试。
- **推送和拉取请求**：[GitHub Actions](.github/workflows/ci.yml) 安装 Xvfb 后对全部受版本控制的文件运行同一套检查，在运行摘要中显示通过率。至少要运行一项测试，且通过率须为 100%。失败、错误和跳过均不计为通过。

用 `uv run --locked ruff format` 统一格式，或用 `uv run --locked python -m pytest` 单独运行测试。
