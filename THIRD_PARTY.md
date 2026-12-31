# IsaacVision 第三方代码与许可

`isaacvision/bridge/actions.py`、`isaacvision/env/core.py` 和 `mod/` 改编自
[Scalcaneo/isaac-rl](https://github.com/Scalcaneo/isaac-rl/tree/f49c9ada548689e0c047dbe523276bb86652097e)
的 `mod/isaac_env.py` 与 `mod/main.lua`，基准为 `f49c9ada548689e0c047dbe523276bb86652097e`。
本地保留 Gymnasium 接口、移动/射击顺序、回环 TCP 同步应答、种子命令和输入回调，
改用单步、带实例和逻辑更新标识的协议、独立 RGB 观察与游戏端输入校验。
没有引入上游导航、奖励、竞技场或训练器。两端需一同部署，不能混用上游 `ISAAC6` 报文。

```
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
