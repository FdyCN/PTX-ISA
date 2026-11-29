# Chapter 10. Special Registers

PTX 包含一组预定义只读变量，以特殊寄存器形式可见，通过 `mov` 或 `cvt` 访问。包括：

```
%tid %ntid %laneid %warpid %nwarpid %ctaid %nctaid %smid %nsmid %gridid
%is_explicit_cluster %clusterid %nclusterid
%cluster_ctaid %cluster_nctaid %cluster_ctarank %cluster_nctarank
%lanemask_eq %lanemask_le %lanemask_lt %lanemask_ge %lanemask_gt
%clock %clock_hi %clock64
%pm0..%pm7 %pm0_64..%pm7_64
%envreg0..%envreg31
%globaltimer %globaltimer_lo %globaltimer_hi
%reserved_smem_offset_begin %reserved_smem_offset_end
%reserved_smem_offset_cap %reserved_smem_offset<2>
%total_smem_size %aggr_smem_size %dynamic_smem_size
%current_graph_exec
%perctamemoryoffset %perctamemorysize
%locality_domain_id %locality_domain_supplemental_sm
```

## 10.1. Special Registers: %tid

`%tid`：CTA 内的线程标识符。

**语法（预定义）**

```
.sreg .v4 .u32 %tid;
.sreg .u32 %tid.x, %tid.y, %tid.z;
```

**描述**

只读 per-thread 特殊寄存器，初始化为线程在 CTA 内的 id。`%tid` 为 1D/2D/3D 向量，未使用维度为 0，第四元素总为 0。CTA 内每个线程唯一；每个维度范围 `0..%ntid-1`。1D CTA 中 `%tid.y == %tid.z == 0`，2D 中 `%tid.z == 0`。保证：

```
0 <= %tid.x < %ntid.x
0 <= %tid.y < %ntid.y
0 <= %tid.z < %ntid.z
```

1.0 引入（`.v4.u16`），2.0 改为 `.v4.u32`；旧 PTX 可用 16-bit `mov`/`cvt` 读低 16 位。支持所有目标。

**例子**

```
mov.u32 %r1,%tid.x;
mov.u16 %rh,%tid.x; // 旧代码
cvt.u32.u16 %r2,%tid.z;
```

## 10.2. Special Registers: %ntid

`%ntid`：每个 CTA 的线程 id 数。

**语法**

```
.sreg .v4 .u32 %ntid;
.sreg .u32 %ntid.x, %ntid.y, %ntid.z;
```

**描述**

只读特殊寄存器，初始化为每个 CTA 维度的线程 id 数。3D 形状向量，CTA 维度非零，第四元素总为 0；总线程数为 `%ntid.x * %ntid.y * %ntid.z`。1D 中 `%ntid.y == %ntid.z == 1`，2D 中 `%ntid.z == 1`。各分量最大值：

![表 1：%ntid 最大值](../../all_in_one/9.5/images/ch10/table-10-1.png)

1.0 引入（`.v4.u16`），2.0 改为 `.v4.u32`；支持所有目标。

**例子**

```
mov.u32 %r0,%tid.x;
mov.u32 %h1,%tid.y;
mov.u32 %h2,%ntid.x;
mad.u32 %r0,%h1,%h2,%r0;
```

## 10.3. Special Registers: %laneid

`%laneid`：warp 内的 lane 标识符。

```
.sreg .u32 %laneid;
```

只读特殊寄存器，返回线程在 warp 内的 lane，范围 `0..WARP_SZ-1`。1.3 引入，支持所有目标。

## 10.4. Special Registers: %warpid

`%warpid`：warp 标识符。

```
.sreg .u32 %warpid;
```

只读特殊寄存器，返回 CTA 内唯一的 warp 号（跨 grid 不唯一），同一 warp 内所有线程相同。读取的是当前时刻位置，执行中可能因抢占/重调度变化；需要虚拟 warp index 时应用 `%ctaid`/`%tid` 计算，`%warpid` 主要用于 profiling/诊断。1.3 引入，支持所有目标。

## 10.5. Special Registers: %nwarpid

`%nwarpid`：warp 标识符数量。

```
.sreg .u32 %nwarpid;
```

只读特殊寄存器，返回最大 warp 标识符数量。2.0 引入；要求 `sm_20` 或更高。

## 10.6. Special Registers: %ctaid

`%ctaid`：grid 内的 CTA 标识符。

```
.sreg .v4 .u32 %ctaid;
.sreg .u32 %ctaid.x, %ctaid.y, %ctaid.z;
```

只读特殊寄存器，初始化为 CTA 在 grid 内的 id；1D/2D/3D 向量，第四元素总为 0。保证：

```
0 <= %ctaid.x < %nctaid.x
0 <= %ctaid.y < %nctaid.y
0 <= %ctaid.z < %nctaid.z
```

1.0 引入（`.v4.u16`），2.0 改为 `.v4.u32`；支持所有目标。

## 10.7. Special Registers: %nctaid

`%nctaid`：每个 grid 的 CTA id 数。

```
.sreg .v4 .u32 %nctaid;
.sreg .u32 %nctaid.x,%nctaid.y,%nctaid.z;
```

只读特殊寄存器，初始化为每个 grid 维度的 CTA 数；3D 向量，每元素至少 1，第四元素总为 0。最大值：

![表 2：%nctaid 最大值](../../all_in_one/9.5/images/ch10/table-10-2.png)

1.0 引入（`.v4.u16`），2.0 改为 `.v4.u32`；支持所有目标。

## 10.8. Special Registers: %smid

`%smid`：SM 标识符。

```
.sreg .u32 %smid;
```

只读特殊寄存器，返回线程当前执行的 SM id，范围 `0..%nsmid-1`，编号不保证连续。读取的是当前时刻位置，执行中可能变化；主要用于 profiling/诊断。1.3 引入，支持所有目标。

## 10.9. Special Registers: %nsmid

`%nsmid`：SM 标识符数量。

```
.sreg .u32 %nsmid;
```

只读特殊寄存器，返回最大 SM 标识符数。编号不连续，因此可能大于物理 SM 数。2.0 引入；要求 `sm_20` 或更高。

## 10.10. Special Registers: %gridid

`%gridid`：grid 标识符。

```
.sreg .u64 %gridid;
```

只读特殊寄存器，初始化为 per-grid 临时 grid id，供调试器区分并发小 grid 中的 CTA/cluster。`sm_1x` 限 `[0..2^16-1]`，`sm_20` 限 `[0..2^32-1]`，`sm_30` 支持完整 64-bit。1.0 引入 `.u16`，1.3 `.u32`，3.0 `.u64`；支持所有目标。

## 10.11. Special Registers: %is_explicit_cluster

`%is_explicit_cluster`：用户是否显式指定 cluster 启动。

```
.sreg .pred %is_explicit_cluster;
```

只读谓词特殊寄存器。7.8 引入；要求 `sm_90` 或更高。

## 10.12. Special Registers: %clusterid

`%clusterid`：grid 内的 cluster 标识符。

```
.sreg .v4 .u32 %clusterid;
.sreg .u32 %clusterid.x, %clusterid.y, %clusterid.z;
```

只读特殊寄存器，初始化为 cluster 在 grid 内各维度的 id；每个 cluster 唯一，第四元素总为 0。保证：

```
0 <= %clusterid.x < %nclusterid.x
0 <= %clusterid.y < %nclusterid.y
0 <= %clusterid.z < %nclusterid.z
```

7.8 引入；要求 `sm_90` 或更高。

## 10.13. Special Registers: %nclusterid

`%nclusterid`：每个 grid 的 cluster id 数。

```
.sreg .v4 .u32 %nclusterid;
.sreg .u32 %nclusterid.x, %nclusterid.y, %nclusterid.z;
```

只读特殊寄存器，初始化为每个 grid 维度的 cluster 数；3D 向量，第四元素总为 0。最大值见 CUDA Programming Guide。7.8 引入；要求 `sm_90` 或更高。

## 10.14. Special Registers: %cluster_ctaid

`%cluster_ctaid`：cluster 内的 CTA 标识符。

```
.sreg .v4 .u32 %cluster_ctaid;
.sreg .u32 %cluster_ctaid.x, %cluster_ctaid.y, %cluster_ctaid.z;
```

只读特殊寄存器，初始化为 CTA 在 cluster 内各维度的 id；每个 CTA 唯一，第四元素总为 0。保证：

```
0 <= %cluster_ctaid.x < %cluster_nctaid.x
0 <= %cluster_ctaid.y < %cluster_nctaid.y
0 <= %cluster_ctaid.z < %cluster_nctaid.z
```

7.8 引入；要求 `sm_90` 或更高。

## 10.15. Special Registers: %cluster_nctaid

`%cluster_nctaid`：每个 cluster 的 CTA id 数。

```
.sreg .v4 .u32 %cluster_nctaid;
.sreg .u32 %cluster_nctaid.x, %cluster_nctaid.y, %cluster_nctaid.z;
```

只读特殊寄存器，初始化为每个 cluster 维度的 CTA 数；3D 向量，第四元素总为 0。最大值见 CUDA Programming Guide。7.8 引入；要求 `sm_90` 或更高。

## 10.16. Special Registers: %cluster_ctarank

`%cluster_ctarank`：cluster 内跨所有维度的 CTA rank。

```
.sreg .u32 %cluster_ctarank;
```

只读特殊寄存器。保证 `0 <= %cluster_ctarank < %cluster_nctarank`。7.8 引入；要求 `sm_90` 或更高。

## 10.17. Special Registers: %cluster_nctarank

`%cluster_nctarank`：cluster 内跨所有维度的 CTA 数。

```
.sreg .u32 %cluster_nctarank;
```

只读特殊寄存器。7.8 引入；要求 `sm_90` 或更高。

## 10.18. Special Registers: %lanemask_eq

`%lanemask_eq`：等于线程 lane 号的 bit 置 1 的 32-bit mask。

```
.sreg .u32 %lanemask_eq;
```

只读特殊寄存器。2.0 引入；要求 `sm_20` 或更高。

## 10.19. Special Registers: %lanemask_le

`%lanemask_le`：小于等于线程 lane 号的 bit 置 1。

```
.sreg .u32 %lanemask_le;
```

只读特殊寄存器。2.0 引入；要求 `sm_20` 或更高。

## 10.20. Special Registers: %lanemask_lt

`%lanemask_lt`：小于线程 lane 号的 bit 置 1。

```
.sreg .u32 %lanemask_lt;
```

只读特殊寄存器。2.0 引入；要求 `sm_20` 或更高。

## 10.21. Special Registers: %lanemask_ge

`%lanemask_ge`：大于等于线程 lane 号的 bit 置 1。

```
.sreg .u32 %lanemask_ge;
```

只读特殊寄存器。2.0 引入；要求 `sm_20` 或更高。

## 10.22. Special Registers: %lanemask_gt

`%lanemask_gt`：大于线程 lane 号的 bit 置 1。

```
.sreg .u32 %lanemask_gt;
```

只读特殊寄存器。2.0 引入；要求 `sm_20` 或更高。

## 10.23. Special Registers: %clock, %clock_hi

`%clock` / `%clock_hi`：32-bit 无符号周期计数器 / `%clock64` 高 32 位。

```
.sreg .u32 %clock;
.sreg .u32 %clock_hi;
```

只读 32-bit 无符号周期计数器，静默回绕。`%clock` 在 1.0 引入，支持所有目标；`%clock_hi` 在 5.0 引入，要求 `sm_20` 或更高。

## 10.24. Special Registers: %clock64

`%clock64`：64-bit 无符号周期计数器。

```
.sreg .u64 %clock64;
```

只读 64-bit 无符号周期计数器，静默回绕；低 32 位同 `%clock`，高 32 位同 `%clock_hi`。2.0 引入；要求 `sm_20` 或更高。

## 10.25. Special Registers: %pm0 … %pm7

`%pm0 … %pm7`：性能监视计数器。

```
.sreg .u32 %pm<8>;
```

无符号 32-bit 只读性能监视计数器，当前行为未定义。`%pm0..%pm3` 在 1.3 引入，支持所有目标；`%pm4..%pm7` 在 3.0 引入，要求 `sm_20` 或更高。

## 10.26. Special Registers: %pm0_64 … %pm7_64

`%pm0_64 … %pm7_64`：64-bit 性能监视计数器。

```
.sreg .u64 %pm0_64;
...
.sreg .u64 %pm7_64;
```

无符号 64-bit 只读性能监视计数器，当前行为未定义；低 32 位同 `%pm0..%pm7`。4.0 引入；要求 `sm_50` 或更高。

## 10.27. Special Registers: %envreg<32>

`%envreg<32>`：driver 定义的只读寄存器。

```
.sreg .b32 %envreg<32>;
```

32 个只读寄存器，捕获 PTX 虚拟机外部的执行环境；driver 在 kernel 启动前初始化，可含 CTA/grid 级值。精确语义见 driver 文档。2.1 引入，支持所有目标。

## 10.28. Special Registers: %globaltimer, %globaltimer_lo, %globaltimer_hi

`%globaltimer` / `%globaltimer_lo` / `%globaltimer_hi`：64-bit 全局纳秒计时器及低/高 32 位。

```
.sreg .u64 %globaltimer;
.sreg .u32 %globaltimer_lo, %globaltimer_hi;
```

供 NVIDIA 工具使用；行为 target-specific，可能改变或移除；JIT 到其他目标时值未指定。3.1 引入；要求 `sm_30` 或更高。

## 10.29. Special Registers: %reserved_smem_offset_begin, %reserved_smem_offset_end, %reserved_smem_offset_cap, %reserved_smem_offset_<2>

```
.sreg .b32 %reserved_smem_offset_begin;
.sreg .b32 %reserved_smem_offset_end;
.sreg .b32 %reserved_smem_offset_cap;
.sreg .b32 %reserved_smem_offset_<2>;
```

只读特殊寄存器，包含 NVIDIA 系统软件保留的 shared memory 区域信息。该区域用户不可用，访问导致未定义行为。7.6 引入；要求 `sm_80` 或更高。

## 10.30. Special Registers: %total_smem_size

`%total_smem_size`：kernel 的 CTA 使用的 shared memory 总大小。

```
.sreg .u32 %total_smem_size;
```

只读特殊寄存器，初始化为启动时为 CTA 分配的 shared memory 总大小（静态+动态，不含系统保留区）。以目标架构的分配单元大小为单位返回：

![表 3：shared memory 分配单元](../../all_in_one/9.5/images/ch10/table-10-3.png)

4.1 引入；要求 `sm_20` 或更高。

## 10.31. Special Registers: %aggr_smem_size

`%aggr_smem_size`：kernel 的 CTA 使用的 shared memory 总聚合大小。

```
.sreg .u32 %aggr_smem_size;
```

只读特殊寄存器，初始化为用户 shared memory（静态+动态）与系统保留区之和。8.1 引入；要求 `sm_90` 或更高。

## 10.32. Special Registers: %dynamic_smem_size

`%dynamic_smem_size`：kernel 启动时动态分配的 shared memory 大小。

```
.sreg .u32 %dynamic_smem_size;
```

只读特殊寄存器。4.1 引入；要求 `sm_20` 或更高。

## 10.33. Special Registers: %current_graph_exec

`%current_graph_exec`：当前执行的 CUDA device graph 标识符。

```
.sreg .u64 %current_graph_exec;
```

只读特殊寄存器；kernel 不属于 CUDA device graph 时为 0。8.0 引入；要求 `sm_50` 或更高。

## 10.34. Special Registers: %perctamemoryoffset

`%perctamemoryoffset`：当前 CTA 的 per-CTA 全局内存基偏移。

```
.sreg .u64 %perctamemoryoffset;
```

只读 64-bit 特殊寄存器，返回当前 CTA 在 per-CTA 全局内存区域中的 64-bit 地址。仅当 entry 函数同时指定 `.minperctamemory` 时有效。9.4 引入；要求 `sm_80` 或更高。

## 10.35. Special Registers: %perctamemorysize

`%perctamemorysize`：per-CTA 全局内存 slice 的字节大小。

```
.sreg .u32 %perctamemorysize;
```

只读 32-bit 特殊寄存器，初始化为 per-CTA 全局内存区域字节大小（连续 CTA 区域 pitch），保证是 1024 字节倍数。仅当 entry 函数指定 `.minperctamemory` 时有效；不支持该分配的 driver 上为 0，支持时大于等于 `.minperctamemory`。9.4 引入；要求 `sm_80` 或更高。

## 10.36. Special Registers: %locality_domain_id

`%locality_domain_id`：调用线程所在 cluster 启动的 locality domain ID。

```
.sreg .u32 %locality_domain_id;
```

只读 32-bit 无符号特殊寄存器，返回 cluster 启动所在 locality domain 的 ID。cluster 生命周期内所有线程读取相同值；范围 `[0, N)`，N 为设备 locality domain 数（`CU_DEVICE_ATTRIBUTE_LOCALITY_DOMAIN_COUNT`）。9.5 引入；要求 `sm_100` 或更高。

## 10.37. Special Registers: %locality_domain_supplemental_sm

`%locality_domain_supplemental_sm`：CTA 所在 SM 是否为 locality domain 的 supplemental SM。

```
.sreg .u32 %locality_domain_supplemental_sm;
```

只读 32-bit 无符号特殊寄存器。SM 属于 per-locality-domain 保证的最小 SM 集合时返回 0；否则返回 1（supplemental SM）。CTA 生命周期内所有线程相同；同一 cluster 的不同 CTA 可能不同。适合区分 supplemental/非 supplemental SM 的调度运行时和 persistent kernel。9.5 引入；要求 `sm_100` 或更高。

**例子**

```
.reg .u32 %r_supp;
.reg .pred %p_supp;
mov.u32 %r_supp, %locality_domain_supplemental_sm;
setp.eq.u32 %p_supp, %r_supp, 1;
@%p_supp bra supplemental_path;
bra stable_path;
```
