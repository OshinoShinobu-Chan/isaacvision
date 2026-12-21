# 项目规范

## 开发范围与模块化

- 当前处于项目早期开发阶段，大部分模块功能不完整，需要一步一步迭代开发。
- **只开发用户明确提出的功能**，不要擅自开发用户未提到的功能。
- 尽量保持高度模块化，便于后续维护。

## 需求不清时先提问

- 当用户描述不清楚，或某个决策需要用户进一步权衡时，**使用 question 工具向用户问清楚再行动**，不要擅自做决定。

## Git 提交

- **不要擅自进行 git 提交**，仅在用户明确要求时提交。

## 编码风格

- 公共类必须编写 docstring，采用 Google 风格，包含以下三部分：
  1. **总体简要说明**：开头用 1~3 句话概括该类的职责和用途。
  2. **必要注意事项**：使用 `Notes:` 列出关键约束、不可变/并发约定、前置条件、校验规则及与其他对象的绑定关系等容易出错但重要的信息。
  3. **字段语义说明**：使用 `Attributes:` 逐字段列出名称、类型、语义、可取范围、`None` 含义和特殊约束；字段语义变化时同步更新 docstring。
- docstring 应描述对象契约而不是实现细节；避免无信息量的重复注释。

## 游戏机制信息来源

- 游戏百科：<https://isaac.huijiwiki.com/wiki/%E9%A6%96%E9%A1%B5>
- 游戏源码反编译产物：`runs/decompiled/`（基于 v1.7.9b 的 `runs/game/isaac-ng.exe`，说明见 `runs/decompiled/README.md`；伪代码入口为 `runs/decompiled/pseudocode/all_pseudocode.c` 与 `runs/decompiled/pseudocode/functions/`，函数索引 `runs/decompiled/pseudocode/function_index.tsv`，字符串表 `runs/decompiled/pseudocode/ghidra_strings.tsv`、`runs/decompiled/strings/`）
- 涉及游戏机制的问题，只通过以下两种途径获取信息：
  1. 查阅百科中的介绍（注意核对游戏版本）；
  2. 查阅本地反编译游戏源码（`runs/decompiled/`）或反编译游戏源码进行确认。
- **不要擅自推断**游戏机制。
