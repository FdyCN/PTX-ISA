# PTX-ISA

CUDA PTX-ISA Document 中文翻译版。

参考 NVIDIA 官方文档 [Parallel Thread Execution ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html) 进行翻译学习，当前版本为 **PTX ISA 7.8**（对应 CUDA 11.8）。

翻译时会记录学习过程，部分内容经过提炼并加入个人理解；指令名、类型名和代码保留英文。

## 完整版

- [PTX ISA 7.8 中文全文](all_in_one/7.8/PTX-ISA-7.8-zh.md)
- [归档索引](all_in_one/README.md)

## 分章导航

| 章 | 标题 | 7.8 |
|---|---|---|
| 1 | 引言 | [01-introduction.md](01-introduction/7.8/01-introduction.md) |
| 2 | 编程模型 | [02-programming-model.md](02-programming-model/7.8/02-programming-model.md) |
| 3 | PTX 机器模型 | [03-ptx-machine-model.md](03-ptx-machine-model/7.8/03-ptx-machine-model.md) |
| 4 | 语法 | [04-syntax.md](04-syntax/7.8/04-syntax.md) |
| 5 | 状态空间、类型和变量 | [05-state-spaces-types-and-variables.md](05-state-spaces-types-and-variables/7.8/05-state-spaces-types-and-variables.md) |
| 6 | 指令操作数 | [06-instruction-operands.md](06-instruction-operands/7.8/06-instruction-operands.md) |
| 7 | 应用程序二进制接口（ABI）抽象 | [07-abstracting-the-abi.md](07-abstracting-the-abi/7.8/07-abstracting-the-abi.md) |
| 8 | 内存一致性模型 | [08-memory-consistency-model.md](08-memory-consistency-model/7.8/08-memory-consistency-model.md) |
| 9 | 指令集 | [09-instruction-set.md](09-instruction-set/7.8/09-instruction-set.md) |
| 10 | 特殊寄存器 | [10-special-registers.md](10-special-registers/7.8/10-special-registers.md) |
| 11 | 指令（伪指令） | [11-directives.md](11-directives/7.8/11-directives.md) |
| 12 | 发行说明 | [12-release-notes.md](12-release-notes/7.8/12-release-notes.md) |

## 目录结构

```text
all_in_one/
  README.md
  7.8/
    PTX-ISA-7.8-zh.md      # 完整翻译
    images/                # 7.8 的截图，完整版与分章共用

01-introduction/
  README.md
  7.8/
    01-introduction.md
...

12-release-notes/
  README.md
  7.8/
    12-release-notes.md
```

- `all_in_one/<版本>/`：完整翻译，`images/` 为该版本截图；
- `<章节目录>/<版本>/`：分章翻译，引用 `all_in_one/<版本>/images/`；
- 根目录 `README.md` 只作为导航和说明，不再承载正文与截图。

## 翻译范围

当前已完成第 1–12 章，包括：

- 第 9 章指令集，含 9.7.13 的 wmma/mma/mma.sp 以及 9.7.14–9.7.18；
- 第 10 章特殊寄存器；
- 第 11 章指令/伪指令；
- 第 12 章发行说明。

原文档的 Appendix A（`.pragma` 字符串说明）和 Notices 未纳入本次翻译。

## 官方底本

- [仓库内 PDF 底本](source/PTX-ISA-7.8.pdf)（PTX ISA 7.8，v7.8 / October 2022）
- [官方 HTML](https://docs.nvidia.com/cuda/archive/11.8.0/parallel-thread-execution/index.html)
- [官方 PDF](https://docs.nvidia.com/cuda/archive/11.8.0/pdf/ptx_isa_7.8.pdf)

`source/` 下的 PDF 仅作为离线对照底本，版权归 NVIDIA 所有；在线内容以官方文档为准。底本的校验信息见 [source/README.md](source/README.md)。

## 维护方式

1. 在 `all_in_one/` 下按 PTX 版本新增目录，例如 `all_in_one/8.0/`；
2. 在各章节目录下新增对应版本目录，例如 `09-instruction-set/8.0/`；
3. 每个版本目录的截图统一放在 `all_in_one/<版本>/images/`；
4. 更新根目录的完整版、分章导航表格和 [归档索引](all_in_one/README.md)。

## License

见 [LICENSE](LICENSE)。
