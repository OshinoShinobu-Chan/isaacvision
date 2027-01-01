# 第三方代码与分发边界

使用或分发 IsaacVision 时，请保留下列第三方代码的版权及许可声明。游戏、游戏资源、存档和 Wine 等外部运行时由用户自行准备。

## IsaacVision 代码

`isaacvision/gym/bridge/actions.py`、`isaacvision/gym/env/core.py` 和 `isaacvision/gym/mod/` 改编自 [Scalcaneo/isaac-rl](https://github.com/Scalcaneo/isaac-rl/tree/f49c9ada548689e0c047dbe523276bb86652097e) 的 `mod/isaac_env.py` 与 `mod/main.lua`，基准提交为 `f49c9ada548689e0c047dbe523276bb86652097e`。

保留 Gymnasium 接口、移动/射击顺序、回环 TCP 同步应答、种子命令和输入回调；改为单步、带实例和逻辑更新标识的协议，并加入独立 RGB 观察及游戏端输入校验。没有引入上游导航、奖励、竞技场或训练器。项目两端需配套使用，不能与上游 `ISAAC6` 报文混用。

上游许可证如下：

```text
MIT License

Copyright (c) 2026 Sergio Josue Maldonado

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## LuaSocket 构建输入

`tools/build_luasocket.py` 针对用户兼容游戏安装所带的 Lua 5.3 运行时构建 LuaSocket 3.1.0 `socket.core`。脚本获取 LuaSocket v3.1.0 和 Lua 5.3.3 上游源码归档，以及该脚本为 Linux x86_64 或 ARM64 锁定的 llvm-mingw 版本；使用前校验归档摘要。生成的 DLL 是本地构建产物，不是游戏文件。构建会在 DLL 旁发布 LuaSocket 的 MIT 许可证；再分发 DLL 时须保留该声明。

LuaSocket 版权与许可证声明：

```text
Copyright (C) 2004-2022 Diego Nehab

Permission is hereby granted, free of charge, to any person obtaining a
copy of this software and associated documentation files (the "Software"),
to deal in the Software without restriction, including without limitation
the rights to use, copy, modify, merge, publish, distribute, sublicense,
and/or sell copies of the Software, and to permit persons to whom the
Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
DEALINGS IN THE SOFTWARE.
```

## 外部组件与用户数据

- Python 运行时依赖列于 [`pyproject.toml`](pyproject.toml)，并由 [`uv.lock`](uv.lock) 锁定。
- LuaSocket 构建脚本使用摘要锁定的 LuaSocket 3.1.0、Lua 5.3.3 和 llvm-mingw 归档；具体 URL、摘要和构建逻辑见 [`tools/build_luasocket.py`](tools/build_luasocket.py)。构建输出 `core.dll` 和邻接许可证文件是本地生成物，不是项目附带的游戏文件。
- Wine、Box64、Xvfb、Mesa、libseccomp、Landlock 支持及操作系统库由系统或用户提供，许可与再分发条件以各自项目和发行方为准。
- IsaacVision 提供桥接 Mod。请将自备的游戏文件、资源、存档及其衍生产物保留在私有目录，勿随工具分发。详见[环境指南](docs/isaac-env.md)。
- 个人配置、诊断 JSON、回放图像和性能报告均为用户数据，打包工具时请排除这些文件。

以上第三方许可仅适用于对应组件，不涵盖用户提供的游戏和存档。
