# Chapter 10. Special Registers

PTX 包含若干预定义的只读变量，它们以特殊寄存器的形式可见，并通过 `mov` 或 `cvt` 指令访问。特殊寄存器包括：

- `%tid`、`%ntid`、`%laneid`、`%warpid`、`%nwarpid`、`%ctaid`、`%nctaid`、`%smid`、`%nsmid`、`%gridid`
- `%is_explicit_cluster`、`%clusterid`、`%nclusterid`、`%cluster_ctaid`、`%cluster_nctaid`、`%cluster_ctarank`、`%cluster_nctarank`
- `%lanemask_eq`、`%lanemask_le`、`%lanemask_lt`、`%lanemask_ge`、`%lanemask_gt`
- `%clock`、`%clock_hi`、`%clock64`
- `%pm0`～`%pm7`、`%pm0_64`～`%pm7_64`
- `%envreg0`～`%envreg31`
- `%globaltimer`、`%globaltimer_lo`、`%globaltimer_hi`
- `%reserved_smem_offset_begin`、`%reserved_smem_offset_end`、`%reserved_smem_offset_cap`、`%reserved_smem_offset<2>`
- `%total_smem_size`、`%dynamic_smem_size`

## 10.1. Special Registers: %tid

线程在 CTA 内的标识符。

语法（预定义）：

```
.sreg .v4 .u32 %tid;                 // 线程 id 向量
.sreg .u32 %tid.x, %tid.y, %tid.z;   // 线程 id 分量
```

描述：

`%tid` 是一个预定义的、只读的、每线程独立的特殊寄存器，初始化为线程在 CTA 内的标识符。它包含一个 1D、2D 或 3D 向量，与 CTA 的形状对应；未使用维度中的 `%tid` 值为 0，第四个元素未使用且始终返回 0。每个维度的线程数由 `%ntid` 指定。

CTA 内的每个线程都有唯一的 `%tid`。在每个 CTA 维度上，`%tid` 分量的取值范围是 `0` 到 `%ntid-1`。1D CTA 中 `%tid.y == %tid.z == 0`；2D CTA 中 `%tid.z == 0`。保证满足：

```
0 <= %tid.x < %ntid.x
0 <= %tid.y < %ntid.y
0 <= %tid.z < %ntid.z
```

注意事项：

1. PTX ISA 1.0 引入，类型为 `.v4.u16`；PTX ISA 2.0 重新定义为 `.v4.u32`；
2. 为兼容旧 PTX 代码，可以用 16-bit `mov`/`cvt` 读取各分量的低 16 位；
3. 支持所有目标架构。

例子：

```
mov.u32 %r1,%tid.x; // 把 tid.x 移到 %rh

// 读取 %tid 16-bit 分量的旧代码
mov.u16 %rh,%tid.x;
cvt.u32.u16 %r2,%tid.z; // 把 tid.z 零扩展到 %r2
```

## 10.2. Special Registers: %ntid

每个 CTA 的线程 ID 数量。

语法（预定义）：

```
.sreg .v4 .u32 %ntid;                 // CTA 形状向量
.sreg .u32 %ntid.x, %ntid.y, %ntid.z; // CTA 维度
```

描述：

`%ntid` 是一个预定义的、只读的特殊寄存器，初始化为 CTA 每个维度上的线程 ID 数量。它包含一个 3D CTA 形状向量，保存 CTA 的维度。CTA 维度均非零；第四个元素未使用且始终返回 0。CTA 中的线程总数为 `%ntid.x * %ntid.y * %ntid.z`。

1D CTA 中 `%ntid.y == %ntid.z == 1`；2D CTA 中 `%ntid.z == 1`。

`%ntid.{x,y,z}` 的最大值如下表所示：

![不同架构下 %ntid 的最大值](../../all_in_one/7.8/images/ch10/table-10.2-ntid-max.png)

注意事项：

1. PTX ISA 1.0 引入，类型为 `.v4.u16`；PTX ISA 2.0 重新定义为 `.v4.u32`；
2. 为兼容旧 PTX 代码，可以用 16-bit `mov`/`cvt` 读取各分量的低 16 位；
3. 支持所有目标架构。

例子：

```
// 计算 2D CTA 的统一线程 id
mov.u32 %r0,%tid.x;
mov.u32 %h1,%tid.y;
mov.u32 %h2,%ntid.x;
mad.u32 %r0,%h1,%h2,%r0;

mov.u16 %rh,%ntid.x; // 旧代码
```

## 10.3. Special Registers: %laneid

Lane 标识符。

语法（预定义）：

```
.sreg .u32 %laneid;
```

描述：

预定义的只读特殊寄存器，返回线程在 warp 内的 lane 标识符。lane 标识符的范围是 0 到 `WARP_SZ-1`。

注意事项：

1. PTX ISA 1.3 引入；
2. 支持所有目标架构。

例子：

```
mov.u32 %r, %laneid;
```

## 10.4. Special Registers: %warpid

Warp 标识符。

语法（预定义）：

```
.sreg .u32 %warpid;
```

描述：

预定义的只读特殊寄存器，返回线程的 warp 标识符。warp 标识符在 CTA 内提供唯一的 warp 编号，但在同一 grid 的不同 CTA 之间不唯一。同一 warp 内所有线程的 warp 标识符相同。

注意：`%warpid` 是易变的，返回读取瞬间线程所在的位置，其值可能在执行过程中变化（例如抢占后线程被重新调度）。因此，如果内核代码需要虚拟 warp 索引，应使用 `%ctaid` 和 `%tid` 计算；`%warpid` 主要用于 profiling 和诊断代码采样、记录工作位置映射和负载分布。

注意事项：

1. PTX ISA 1.3 引入；
2. 支持所有目标架构。

例子：

```
mov.u32 %r, %warpid;
```

## 10.5. Special Registers: %nwarpid

Warp 标识符的数量。

语法（预定义）：

```
.sreg .u32 %nwarpid;
```

描述：

预定义的只读特殊寄存器，返回 warp 标识符的最大数量。

注意事项：

1. PTX ISA 2.0 引入；
2. 需要 `sm_20` 及以上架构。

例子：

```
mov.u32 %r, %nwarpid;
```

## 10.6. Special Registers: %ctaid

CTA 在 grid 内的标识符。

语法（预定义）：

```
.sreg .v4 .u32 %ctaid;                 // CTA id 向量
.sreg .u32 %ctaid.x, %ctaid.y, %ctaid.z; // CTA id 分量
```

描述：

预定义的只读特殊寄存器，初始化为 CTA 在 CTA grid 内的标识符。`%ctaid` 根据 grid 的形状和 rank 包含 1D、2D 或 3D 向量；第四个元素未使用且始终返回 0。

保证满足：

```
0 <= %ctaid.x < %nctaid.x
0 <= %ctaid.y < %nctaid.y
0 <= %ctaid.z < %nctaid.z
```

注意事项：

1. PTX ISA 1.0 引入，类型为 `.v4.u16`；PTX ISA 2.0 重新定义为 `.v4.u32`；
2. 为兼容旧 PTX 代码，可以用 16-bit `mov`/`cvt` 读取各分量的低 16 位；
3. 支持所有目标架构。

例子：

```
mov.u32 %r0,%ctaid.x;
mov.u16 %rh,%ctaid.y; // 旧代码
```

## 10.7. Special Registers: %nctaid

每个 grid 的 CTA ID 数量。

语法（预定义）：

```
.sreg .v4 .u32 %nctaid;                  // grid 形状向量
.sreg .u32 %nctaid.x,%nctaid.y,%nctaid.z; // grid 维度
```

描述：

预定义的只读特殊寄存器，初始化为 grid 每个维度上的 CTA 数量。`%nctaid` 包含一个 3D grid 形状向量，每个元素的值至少为 1；第四个元素未使用且始终返回 0。

`%nctaid.{x,y,z}` 的最大值如下表所示：

![不同架构下 %nctaid 的最大值](../../all_in_one/7.8/images/ch10/table-10.7-nctaid-max.png)

注意事项：

1. PTX ISA 1.0 引入，类型为 `.v4.u16`；PTX ISA 2.0 重新定义为 `.v4.u32`；
2. 为兼容旧 PTX 代码，可以用 16-bit `mov`/`cvt` 读取各分量的低 16 位；
3. 支持所有目标架构。

例子：

```
mov.u32 %r0,%nctaid.x;
mov.u16 %rh,%nctaid.x; // 旧代码
```

## 10.8. Special Registers: %smid

SM 标识符。

语法（预定义）：

```
.sreg .u32 %smid;
```

描述：

预定义的只读特殊寄存器，返回线程当前执行所在的处理器（SM）标识符。SM 标识符的范围是 0 到 `%nsmid-1`；SM 标识符的编号不保证连续。

注意：`%smid` 是易变的，返回读取瞬间线程所在的位置，其值可能在执行过程中变化（例如抢占后线程被重新调度）。`%smid` 主要用于 profiling 和诊断代码采样、记录工作位置映射和负载分布。

注意事项：

1. PTX ISA 1.3 引入；
2. 支持所有目标架构。

例子：

```
mov.u32 %r, %smid;
```

## 10.9. Special Registers: %nsmid

SM 标识符的数量。

语法（预定义）：

```
.sreg .u32 %nsmid;
```

描述：

预定义的只读特殊寄存器，返回 SM 标识符的最大数量。SM 标识符编号不保证连续，因此 `%nsmid` 可能大于设备中物理 SM 的数量。

注意事项：

1. PTX ISA 2.0 引入；
2. 需要 `sm_20` 及以上架构。

例子：

```
mov.u32 %r, %nsmid;
```

## 10.10. Special Registers: %gridid

Grid 标识符。

语法（预定义）：

```
.sreg .u64 %gridid;
```

描述：

预定义的只读特殊寄存器，初始化为每个 grid 的临时 grid 标识符。调试器用 `%gridid` 区分并发（小型）grid 中的 CTA 和 cluster。

程序执行过程中可能发生多次启动，每次启动都会开始一个 grid-of-CTAs；该变量提供当前上下文的临时 grid 启动编号。

对于 `sm_1x` 目标，`%gridid` 的范围是 `[0..2^16-1]`；对于 `sm_20`，范围是 `[0..2^32-1]`；`sm_30` 支持完整的 64-bit 范围。

注意事项：

1. PTX ISA 1.0 引入，类型为 `.u16`；PTX ISA 1.3 重新定义为 `.u32`；PTX ISA 3.0 重新定义为 `.u64`；
2. 为兼容旧 PTX 代码，可以用 16-bit 和 32-bit `mov`/`cvt` 读取低 16 位或 32 位；
3. 支持所有目标架构。

例子：

```
mov.u64 %s, %gridid; // 64-bit 读取
mov.u32 %r, %gridid; // 32-bit %gridid 的旧代码
```


## 10.11. Special Registers: %is_explicit_cluster

检查用户是否显式指定了 cluster 启动。

语法（预定义）：

```
.sreg .pred %is_explicit_cluster;
```

描述：

预定义的只读特殊寄存器，初始化为一个谓词值，表示 cluster 启动是否由用户显式指定。

注意事项：

1. PTX ISA 7.8 引入；
2. 需要 `sm_90` 及以上架构。

例子：

```
.reg .pred p;

mov.pred p, %is_explicit_cluster;
```

## 10.12. Special Registers: %clusterid

Cluster 在 grid 内的标识符。

语法（预定义）：

```
.sreg .v4 .u32 %clusterid;
.sreg .u32 %clusterid.x, %clusterid.y, %clusterid.z;
```

描述：

预定义的只读特殊寄存器，初始化为 cluster 在 grid 内每个维度上的标识符。grid 中的每个 cluster 都有唯一标识符。

`%clusterid` 根据 cluster 的形状和 rank 包含 1D、2D 或 3D 向量；第四个元素未使用且始终返回 0。

保证满足：

```
0 <= %clusterid.x < %nclusterid.x
0 <= %clusterid.y < %nclusterid.y
0 <= %clusterid.z < %nclusterid.z
```

注意事项：

1. PTX ISA 7.8 引入；
2. 需要 `sm_90` 及以上架构。

例子：

```
.reg .b32 %r<2>;
.reg .v4 .b32 %rx;

mov.u32 %r0, %clusterid.x;
mov.u32 %r1, %clusterid.z;
mov.v4.u32 %rx, %clusterid;
```

## 10.13. Special Registers: %nclusterid

每个 grid 的 cluster 标识符数量。

语法（预定义）：

```
.sreg .v4 .u32 %nclusterid;
.sreg .u32 %nclusterid.x, %nclusterid.y, %nclusterid.z;
```

描述：

预定义的只读特殊寄存器，初始化为 grid 每个维度上的 cluster 数量。

`%nclusterid` 包含一个 3D grid 形状向量，以 cluster 为单位保存 grid 维度；第四个元素未使用且始终返回 0。

`%nclusterid.{x,y,z}` 的最大值见 CUDA Programming Guide。

注意事项：

1. PTX ISA 7.8 引入；
2. 需要 `sm_90` 及以上架构。

例子：

```
.reg .b32 %r<2>;
.reg .v4 .b32 %rx;

mov.u32 %r0, %nclusterid.x;
mov.u32 %r1, %nclusterid.z;
mov.v4.u32 %rx, %nclusterid;
```

## 10.14. Special Registers: %cluster_ctaid

CTA 在 cluster 内的标识符。

语法（预定义）：

```
.sreg .v4 .u32 %cluster_ctaid;
.sreg .u32 %cluster_ctaid.x, %cluster_ctaid.y, %cluster_ctaid.z;
```

描述：

预定义的只读特殊寄存器，初始化为 CTA 在 cluster 内每个维度上的标识符。cluster 中的每个 CTA 都有唯一标识符。

`%cluster_ctaid` 根据 cluster 的形状包含 1D、2D 或 3D 向量；第四个元素未使用且始终返回 0。

保证满足：

```
0 <= %cluster_ctaid.x < %cluster_nctaid.x
0 <= %cluster_ctaid.y < %cluster_nctaid.y
0 <= %cluster_ctaid.z < %cluster_nctaid.z
```

注意事项：

1. PTX ISA 7.8 引入；
2. 需要 `sm_90` 及以上架构。

例子：

```
.reg .b32 %r<2>;
.reg .v4 .b32 %rx;

mov.u32 %r0, %cluster_ctaid.x;
mov.u32 %r1, %cluster_ctaid.z;
mov.v4.u32 %rx, %cluster_ctaid;
```

## 10.15. Special Registers: %cluster_nctaid

每个 cluster 的 CTA 标识符数量。

语法（预定义）：

```
.sreg .v4 .u32 %cluster_nctaid;
.sreg .u32 %cluster_nctaid.x, %cluster_nctaid.y, %cluster_nctaid.z;
```

描述：

预定义的只读特殊寄存器，初始化为 cluster 每个维度上的 CTA 数量。

`%cluster_nctaid` 包含一个 3D 形状向量，以 CTA 为单位保存 cluster 的维度；第四个元素未使用且始终返回 0。

`%cluster_nctaid.{x,y,z}` 的最大值见 CUDA Programming Guide。

注意事项：

1. PTX ISA 7.8 引入；
2. 需要 `sm_90` 及以上架构。

例子：

```
.reg .b32 %r<2>;
.reg .v4 .b32 %rx;

mov.u32 %r0, %cluster_nctaid.x;
mov.u32 %r1, %cluster_nctaid.z;
mov.v4.u32 %rx, %cluster_nctaid;
```

## 10.16. Special Registers: %cluster_ctarank

CTA 在 cluster 内跨所有维度的标识符。

语法（预定义）：

```
.sreg .u32 %cluster_ctarank;
```

描述：

预定义的只读特殊寄存器，初始化为 CTA 在 cluster 内跨所有维度的 rank。

保证满足：

```
0 <= %cluster_ctarank < %cluster_nctarank
```

注意事项：

1. PTX ISA 7.8 引入；
2. 需要 `sm_90` 及以上架构。

例子：

```
.reg .b32 %r;

mov.u32 %r, %cluster_ctarank;
```

## 10.17. Special Registers: %cluster_nctarank

Cluster 内跨所有维度的 CTA 标识符数量。

语法（预定义）：

```
.sreg .u32 %cluster_nctarank;
```

描述：

预定义的只读特殊寄存器，初始化为 cluster 内跨所有维度的 CTA 数量。

注意事项：

1. PTX ISA 7.8 引入；
2. 需要 `sm_90` 及以上架构。

例子：

```
.reg .b32 %r;

mov.u32 %r, %cluster_nctarank;
```

## 10.18. Special Registers: %lanemask_eq

32-bit 掩码，在线程的 warp 内 lane 编号对应的位置置位。

语法（预定义）：

```
.sreg .u32 %lanemask_eq;
```

描述：

预定义的只读特殊寄存器，初始化为一个 32-bit 掩码，在线程的 warp 内 lane 编号对应的位置置 1。

注意事项：

1. PTX ISA 2.0 引入；
2. 需要 `sm_20` 及以上架构。

例子：

```
mov.u32 %r, %lanemask_eq;
```

## 10.19. Special Registers: %lanemask_le

32-bit 掩码，在小于或等于线程 lane 编号的位置置位。

语法（预定义）：

```
.sreg .u32 %lanemask_le;
```

描述：

预定义的只读特殊寄存器，初始化为一个 32-bit 掩码，在小于或等于线程 warp 内 lane 编号的位置置 1。

注意事项：

1. PTX ISA 2.0 引入；
2. 需要 `sm_20` 及以上架构。

例子：

```
mov.u32 %r, %lanemask_le;
```

## 10.20. Special Registers: %lanemask_lt

32-bit 掩码，在小于线程 lane 编号的位置置位。

语法（预定义）：

```
.sreg .u32 %lanemask_lt;
```

描述：

预定义的只读特殊寄存器，初始化为一个 32-bit 掩码，在小于线程 warp 内 lane 编号的位置置 1。

注意事项：

1. PTX ISA 2.0 引入；
2. 需要 `sm_20` 及以上架构。

例子：

```
mov.u32 %r, %lanemask_lt;
```

## 10.21. Special Registers: %lanemask_ge

32-bit 掩码，在大于或等于线程 lane 编号的位置置位。

语法（预定义）：

```
.sreg .u32 %lanemask_ge;
```

描述：

预定义的只读特殊寄存器，初始化为一个 32-bit 掩码，在大于或等于线程 warp 内 lane 编号的位置置 1。

注意事项：

1. PTX ISA 2.0 引入；
2. 需要 `sm_20` 及以上架构。

例子：

```
mov.u32 %r, %lanemask_ge;
```

## 10.22. Special Registers: %lanemask_gt

32-bit 掩码，在大于线程 lane 编号的位置置位。

语法（预定义）：

```
.sreg .u32 %lanemask_gt;
```

描述：

预定义的只读特殊寄存器，初始化为一个 32-bit 掩码，在大于线程 warp 内 lane 编号的位置置 1。

注意事项：

1. PTX ISA 2.0 引入；
2. 需要 `sm_20` 及以上架构。

例子：

```
mov.u32 %r, %lanemask_gt;
```


## 10.23. Special Registers: %clock, %clock_hi

`%clock`：预定义的只读 32-bit 无符号周期计数器。

`%clock_hi`：`%clock64` 特殊寄存器的高 32 位。

语法（预定义）：

```
.sreg .u32 %clock;
.sreg .u32 %clock_hi;
```

描述：

`%clock` 和 `%clock_hi` 是无符号 32-bit 只读周期计数器，会静默回绕。

注意事项：

1. `%clock` 在 PTX ISA 1.0 引入，`%clock_hi` 在 PTX ISA 5.0 引入；
2. `%clock` 支持所有目标架构；`%clock_hi` 需要 `sm_20` 及以上架构。

例子：

```
mov.u32 r1,%clock;
mov.u32 r2, %clock_hi;
```

## 10.24. Special Registers: %clock64

预定义的只读 64-bit 无符号周期计数器。

语法（预定义）：

```
.sreg .u64 %clock64;
```

描述：

`%clock64` 是无符号 64-bit 只读周期计数器，会静默回绕。

注意：`%clock64` 的低 32 位与 `%clock` 相同，高 32 位与 `%clock_hi` 相同。

注意事项：

1. PTX ISA 2.0 引入；
2. 需要 `sm_20` 及以上架构。

例子：

```
mov.u64 r1,%clock64;
```

## 10.25. Special Registers: %pm0..%pm7

性能监视计数器。

语法（预定义）：

```
.sreg .u32 %pm<8>;
```

描述：

`%pm0`～`%pm7` 是无符号 32-bit 只读性能监视计数器，目前行为未定义。

注意事项：

1. `%pm0`～`%pm3` 在 PTX ISA 1.3 引入；`%pm4`～`%pm7` 在 PTX ISA 3.0 引入；
2. `%pm0`～`%pm3` 支持所有目标架构；`%pm4`～`%pm7` 需要 `sm_20` 及以上架构。

例子：

```
mov.u32 r1,%pm0;
mov.u32 r1,%pm7;
```

## 10.26. Special Registers: %pm0_64..%pm7_64

64-bit 性能监视计数器。

语法（预定义）：

```
.sreg .u64 %pm0_64;
.sreg .u64 %pm1_64;
.sreg .u64 %pm2_64;
.sreg .u64 %pm3_64;
.sreg .u64 %pm4_64;
.sreg .u64 %pm5_64;
.sreg .u64 %pm6_64;
.sreg .u64 %pm7_64;
```

描述：

`%pm0_64`～`%pm7_64` 是无符号 64-bit 只读性能监视计数器，目前行为未定义。

注意：`%pm0_64`～`%pm7_64` 的低 32 位与 `%pm0`～`%pm7` 相同。

注意事项：

1. PTX ISA 4.0 引入；
2. 需要 `sm_50` 及以上架构。

例子：

```
mov.u32 r1,%pm0_64;
mov.u32 r1,%pm7_64;
```

## 10.27. Special Registers: %envreg<32>

驱动定义的只读寄存器。

语法（预定义）：

```
.sreg .b32 %envreg<32>;
```

描述：

一组 32 个预定义的只读寄存器，用于在 PTX 虚拟机之外捕获 PTX 程序的执行环境。这些寄存器由驱动在内核启动之前初始化，可以包含 CTA 范围或 grid 范围的值。

这些寄存器的精确语义由驱动文档定义。

注意事项：

1. PTX ISA 2.1 引入；
2. 支持所有目标架构。

例子：

```
mov.b32 %r1,%envreg0; // 把 envreg0 移到 %r1
```

## 10.28. Special Registers: %globaltimer, %globaltimer_lo, %globaltimer_hi

`%globaltimer`：预定义的 64-bit 全局纳秒计时器。

`%globaltimer_lo`：`%globaltimer` 的低 32 位。

`%globaltimer_hi`：`%globaltimer` 的高 32 位。

语法（预定义）：

```
.sreg .u64 %globaltimer;
.sreg .u32 %globaltimer_lo, %globaltimer_hi;
```

描述：

这些特殊寄存器供 NVIDIA 工具使用。其行为与目标相关，可能在未来的 GPU 中改变或移除；JIT 到其他目标时，这些寄存器的值未指定。

注意事项：

1. PTX ISA 3.1 引入；
2. 需要 `sm_30` 及以上架构。

例子：

```
mov.u64 r1,%globaltimer;
```

## 10.29. Special Registers: %reserved_smem_offset_begin, %reserved_smem_offset_end, %reserved_smem_offset_cap, %reserved_smem_offset_<2>

`%reserved_smem_offset_begin`：保留共享内存区域的起始位置。

`%reserved_smem_offset_end`：保留共享内存区域的结束位置。

`%reserved_smem_offset_cap`：保留共享内存区域的总大小。

`%reserved_smem_offset_<2>`：保留共享内存区域内的偏移。

语法（预定义）：

```
.sreg .b32 %reserved_smem_offset_begin;
.sreg .b32 %reserved_smem_offset_end;
.sreg .b32 %reserved_smem_offset_cap;
.sreg .b32 %reserved_smem_offset_<2>;
```

描述：

这些是预定义的只读特殊寄存器，保存 NVIDIA 系统软件保留的共享内存区域信息。该共享内存区域不对用户开放，用户代码访问该区域会导致未定义行为。细节见 CUDA Programming Guide。

注意事项：

1. PTX ISA 7.6 引入；
2. 需要 `sm_80` 及以上架构。

例子：

```
.reg .b32 %reg_begin, %reg_end, %reg_cap, %reg_offset0, %reg_offset1;

mov.b32 %reg_begin, %reserved_smem_offset_begin;
mov.b32 %reg_end, %reserved_smem_offset_end;
mov.b32 %reg_cap, %reserved_smem_offset_cap;
mov.b32 %reg_offset0, %reserved_smem_offset_0;
mov.b32 %reg_offset1, %reserved_smem_offset_1;
```

## 10.30. Special Registers: %total_smem_size

内核的一个 CTA 使用的共享内存总大小。

语法（预定义）：

```
.sreg .u32 %total_smem_size;
```

描述：

预定义的只读特殊寄存器，初始化为内核启动时为该 CTA 分配的共享内存总大小（包括静态和动态分配）。

返回值以目标架构支持的共享内存分配单元大小的倍数表示。分配单元大小如下表所示：

![共享内存分配单元大小](../../all_in_one/7.8/images/ch10/table-10.30-smem-unit.png)

注意事项：

1. PTX ISA 4.1 引入；
2. 需要 `sm_20` 及以上架构。

例子：

```
mov.u32 %r, %total_smem_size;
```

## 10.31. Special Registers: %dynamic_smem_size

内核启动时动态分配的共享内存大小。

语法（预定义）：

```
.sreg .u32 %dynamic_smem_size;
```

描述：

预定义的只读特殊寄存器，初始化为内核启动时为该 CTA 动态分配的共享内存大小。

注意事项：

1. PTX ISA 4.1 引入；
2. 需要 `sm_20` 及以上架构。

例子：

```
mov.u32 %r, %dynamic_smem_size;
```

