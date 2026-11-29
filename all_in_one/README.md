# PTX ISA 中文翻译归档

按 PTX 版本维护完整翻译；每个版本的截图集中放在 `all_in_one/<版本>/images/`，完整版与分章版共用，避免根目录堆积图片。

## 完整版本

- [PTX ISA 7.8](7.8/PTX-ISA-7.8-zh.md)（11,619 行，229 张图片引用）
- [PTX ISA 9.5](9.5/PTX-ISA-9.5-zh.md)（18,553 行，597 张图片引用）
- [PTX ISA 7.8 PDF 底本](../source/PTX-ISA-7.8.pdf)
- [PTX ISA 9.5 PDF 底本](../source/PTX-ISA-9.5.pdf)

## 分章版本

| 章 | 标题 | 7.8 |
|---|---|---|
| 1 | Intruduction | [01-introduction.md](../01-introduction/7.8/01-introduction.md) |
| 2 | Programming Model | [02-programming-model.md](../02-programming-model/7.8/02-programming-model.md) |
| 3 | PTX Machine Model | [03-ptx-machine-model.md](../03-ptx-machine-model/7.8/03-ptx-machine-model.md) |
| 4 | Syntax | [04-syntax.md](../04-syntax/7.8/04-syntax.md) |
| 5 | State Spaces, Types, and Variables | [05-state-spaces-types-and-variables.md](../05-state-spaces-types-and-variables/7.8/05-state-spaces-types-and-variables.md) |
| 6 | Instruction Operands | [06-instruction-operands.md](../06-instruction-operands/7.8/06-instruction-operands.md) |
| 7 | Abstracting the ABI | [07-abstracting-the-abi.md](../07-abstracting-the-abi/7.8/07-abstracting-the-abi.md) |
| 8 | Memory Consistency Model | [08-memory-consistency-model.md](../08-memory-consistency-model/7.8/08-memory-consistency-model.md) |
| 9 | Instruction Set | [09-instruction-set.md](../09-instruction-set/7.8/09-instruction-set.md) |
| 10 | Special Registers | [10-special-registers.md](../10-special-registers/7.8/10-special-registers.md) |
| 11 | Directives | [11-directives.md](../11-directives/7.8/11-directives.md) |
| 12 | Release Notes | [12-release-notes.md](../12-release-notes/7.8/12-release-notes.md) |

## PTX ISA 9.5（已完成）

- 进度：[9.5 翻译状态](9.5/README.md)
- 已完成：第 1–9 章
- [9.5 中文全文](9.5/PTX-ISA-9.5-zh.md)

| 章 | 标题 | 9.5 |
|---|---|---|
| 1 | Introduction | [01-introduction.md](../01-introduction/9.5/01-introduction.md) |
| 2 | Programming Model | [02-programming-model.md](../02-programming-model/9.5/02-programming-model.md) |
| 3 | PTX Machine Model | [03-ptx-machine-model.md](../03-ptx-machine-model/9.5/03-ptx-machine-model.md) |
| 4 | Syntax | [04-syntax.md](../04-syntax/9.5/04-syntax.md) |
| 5 | State Spaces, Types, and Variables | [05-state-spaces-types-and-variables.md](../05-state-spaces-types-and-variables/9.5/05-state-spaces-types-and-variables.md) |
| 6 | Instruction Operands | [06-instruction-operands.md](../06-instruction-operands/9.5/06-instruction-operands.md) |
| 7 | Abstracting the ABI | [07-abstracting-the-abi.md](../07-abstracting-the-abi/9.5/07-abstracting-the-abi.md) |
| 8 | Memory Consistency Model | [08-memory-consistency-model.md](../08-memory-consistency-model/9.5/08-memory-consistency-model.md) |
| 9 | Instruction Set | [09-instruction-set.md](../09-instruction-set/9.5/09-instruction-set.md) |
| 10 | Special Registers | [10-special-registers.md](../10-special-registers/9.5/10-special-registers.md) |
| 11 | Directives | [11-directives.md](../11-directives/9.5/11-directives.md) |
| 12 | `.pragma` Strings | [12-pragma-strings.md](../12-pragma-strings/9.5/12-pragma-strings.md) |
| 13 | Release Notes | [13-release-notes.md](../13-release-notes/9.5/13-release-notes.md) |

## 维护方式

1. 修改根目录 `README.md`（当前工作稿）；
2. 按 `# Chapter N.` 拆分到 `<章节目录>/<版本>/NN-<slug>.md`；
3. 全文快照写入 `all_in_one/<版本>/PTX-ISA-<版本>-zh.md`；
4. 新增截图统一放到 `all_in_one/<版本>/images/`，全文用 `./images/`，分章用 `../../all_in_one/<版本>/images/`。
