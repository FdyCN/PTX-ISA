# Chapter 12. Descriptions of .pragma Strings

本章介绍 ptxas 定义的 `.pragma` 字符串。

## 12.1. Pragma Strings: "nounroll"

`"nounroll"`：禁用优化后端的循环展开。

**用法**

```
.pragma "nounroll";
```

**描述**

允许在模块、entry 函数、语句级使用：

- 模块作用域：禁用模块内所有循环展开，包括 `.pragma` 之前的循环；
- entry 函数作用域：禁用该 entry 函数体内所有循环展开；
- 语句级：禁用当前块作为 loop header 的那个循环的展开。

语句级要在目标循环中生效，`"nounroll"` 必须出现在该循环 header 基本块的所有指令语句之前。Loop header 是支配循环体所有块、且是循环 backedge 目标的块；出现在 loop header 之外的语句级 `"nounroll"` 会被静默忽略。

**PTX ISA 注意事项**

PTX ISA 2.0 引入。

**目标 ISA 注意事项**

要求 `sm_20` 或更高；`sm_1x` 上忽略。

**例子**

```
.entry foo (...)
.pragma "nounroll"; // 不展开该函数内任何循环
{
...
}

.func bar (...)
{
...
L1_head:
 .pragma "nounroll"; // 不展开该循环
 ...
@p bra L1_end;
L1_body:
 ...
L1_continue:
 bra L1_head;
L1_end:
 ...
}
```

## 12.2. Pragma Strings: "used_bytes_mask"

`"used_bytes_mask"`：标记 load 数据中实际使用的字节。

**用法**

```
.pragma "used_bytes_mask mask";
```

**描述**

按 `mask` 指定 load 操作中使用的字节，必须出现在需要该信息的 load 指令之前。若紧随其后的指令不是 load，pragma 被忽略；没有该 pragma 的 load，所有字节都视为已使用。

`mask` 是 32-bit 整数，置位表示 load 数据中对应字节被使用；最高位对应数据最高字节。

**语义**

```
// 4 字节 load，仅低 3 字节使用
.pragma "used_bytes_mask 0x7";
ld.global.u32 %r0, [gbl]; // %r0 高 1 字节未使用

// 16 字节向量 load，仅低 12 字节使用
.pragma "used_bytes_mask 0xfff";
ld.global.v4.u32 {%r0, %r1, %r2, %r3}, [gbl]; // %r3 未使用
```

**PTX ISA 注意事项**

PTX ISA 8.3 引入。

**目标 ISA 注意事项**

要求 `sm_50` 或更高。

## 12.3. Pragma Strings: "enable_smem_spilling"

`"enable_smem_spilling"`：为 CUDA kernel 启用 shared memory spilling。

**用法**

```
.pragma "enable_smem_spilling";
```

**描述**

启用寄存器 spill 到 shared memory。spill 时先把寄存器溢写到 shared memory，shared memory 分配满后，额外 spill 转到 local memory；由于 shared memory 访问延迟低于 local memory，可提升性能。

只允许在函数作用域使用，对指定函数启用。仅在特定场景和编译模式下有效；以下情况禁用并可能报错：

- per-function 编译模式，例如 Separate Compilation、Device-debug、Whole program with recursive function calls、Extensible-whole-program；
- 使用动态分配 shared memory 的 kernel；
- 使用 `setmaxnreg` 指令的 kernel。

注意：未显式指定 launch bounds 时，编译器按每 CTA 最大可能线程数估算 shared memory 和 spill 大小；若实际启动线程数更少，每 CTA 实际分配的 shared memory 可能超过估算，限制每 SM 可启动的 CTA 数，导致性能回退。因此建议只在显式指定 launch bounds 时使用。

**PTX ISA 注意事项**

PTX ISA 9.0 引入。

**目标 ISA 注意事项**

要求 `sm_75` 或更高。

**例子**

```
.entry foo (...)
{
 ...
 .pragma "enable_smem_spilling";
 ...
}
```

## 12.4. Pragma Strings: "frequency"

`"frequency"`：指定基本块执行频率。

**用法**

```
.pragma "frequency n";
```

**描述**

指定基本块由执行线程执行的次数，作为优化后端的提示。`n` 是 64-bit 非负整数常量。为达到效果，应放在基本块开头；基本块是只有一个入口和一个出口的直线指令序列。

**PTX ISA 注意事项**

PTX ISA 9.0 引入。

**目标 ISA 注意事项**

支持所有目标架构。

**例子**

```
.entry foo (...)
{
 .pragma "frequency 32";
 ...
}
```

## 12.5. Pragma Strings: "mma_throughput"

`"mma_throughput"`：为 mma 操作启用编译器循环优化。

**用法**

```
.pragma "mma_throughput";
```

**描述**

为 mma 操作启用编译器循环优化。只允许在 entry 函数作用域使用，对指定 entry 函数启用优化。

**PTX ISA 注意事项**

PTX ISA 9.3 引入。

**目标 ISA 注意事项**

支持所有目标架构。

**例子**

```
.entry test_kernel()
{
 ....
 .pragma "mma_throughput";
 ....
}
```
