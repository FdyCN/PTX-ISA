# Chapter 13. Release Notes

本章记录 PTX ISA 与实现的变化。第一节是当前 PTX ISA 9.5 的变更，其余各节回溯到 PTX ISA 2.0。PTX 发行历史：

![表 73：PTX 发行历史](../../all_in_one/9.5/images/ch13/table-13-1.png)

架构特定/family 特定 PTX 指令的发行历史：

![表 74：架构/family 特定指令发行历史](../../all_in_one/9.5/images/ch13/table-13-2.png)

除 PTX 指令外，其他架构特定/family 特定特性见 Tensor Copy 限制、tcgen05 Matrix Shape/Instruction Memory Descriptor Target ISA Notes、tcgen05.mma Block Scaling 等节。

## 13.1. Changes in PTX ISA Version 9.5

**新特性**

- `sin`/`cos` 支持 `.2pi` 限定符；
- `tensormap.replace` 支持 `.alloc_class` 限定符，新增 `tensormap.query.alloc_class_large`；
- 新增 `trace.mark` 指令和 `.metadata_section` 伪指令；
- 新增 `fabric.submit.commit_group`、`fabric.wait.sync_restrict::read`；`fabric.wait.sync_restrict::reads` 弃用；
- 新增 `cp.async.bulk.wait_group.sync_restrict::proxy::async`；
- 新增 `fence.alias.sync_restrict::read.release.sys`；
- 新增 `%locality_domain_id`、`%locality_domain_supplemental_sm` 特殊寄存器。

**弃用**

- `fabric.wait.sync_restrict::reads` 弃用，改用 `fabric.wait.sync_restrict::read N`（与 `fabric.submit.commit_group` 组合），未来版本移除。

**语义澄清**

- `tensormap.replace` 使用 `.global_address` 且未指定 `.alloc_class` 时，descriptor 的 Tensor Allocation Size 设为 Small。

## 13.2. Changes in PTX ISA Version 9.4

**新特性**

- 新增 `sm_107` 目标，以及 `sm_107f`（family 特定）、`sm_107a`（架构特定）；
- `set` 支持 `.u8x4`/`.s8x4`/`.u16x2`/`.s16x2`；
- `cvt` 支持 `.pzo` 限定符；`.e4m3x2`/`.e5m2x2`/`.e2m3x2`/`.e3m2x2`/`.e2m1x2` 目标支持 `.rz` 舍入；
- `mbarrier.expect_tx`/`complete_tx`/`arrive`/`arrive_drop`、`cp.async.bulk`/`.tensor`、`tcgen05.commit` 支持 `.multicast::cluster::32b`；
- `tcgen05.commit` 支持 `.sync_restrict::shared::read::mma::a`；
- `cp.async.bulk.prefetch`/`.tensor` 支持 `.level::eviction_priority`；
- 新增 `applypriority.async.bulk`/`.tensor`；
- `cp.async.bulk.tensor`/`cp.reduce.async.bulk.tensor`/`cp.async.bulk.prefetch.tensor` 支持 `.override::global_address`、`.override_attribute`；
- `cp.async.bulk.tensor`/`cp.reduce.async.bulk.tensor` 支持 `.im2col_no_offs::w`；
- `tcgen05.ld`/`tcgen05.ld.red` 支持 `.spcompress`；新增 `spcompress`/`spdecompress`；
- `cvt` 支持 `.ue5m3x2`、`.scaled::n1::ue8m0`；
- `tcgen05.mma`/`tcgen05.mma.sp` 支持 UE5M3 scale type；
- `tcgen05.mma`/`tcgen05.mma.sp`/`tcgen05.mma.ws`/`tcgen05.mma.ws.sp` 支持 `.kind::ti16`；
- `add`/`sub`/`mul`/`fma` 支持 `.f16x2`/`.bf16x2`/`.f32x2`；
- 新增 `%perctamemoryoffset`/`%perctamemorysize` 和 `.minperctamemory`；
- 其他 cp.async/tcgen05/fabric 扩展。

## 13.3. Changes in PTX ISA Version 9.3

- 新增 `.pragma "mma_throughput"`、`.language` 伪指令；
- mbarrier 布局 `.layout::v0`/`.layout::v1`、payload report、`mbarrier.check_layout`；
- `tcgen05` 指令扩展（MMA、ld/st、cp、commit 等）；
- 新增若干目标与指令限定符。

## 13.4. Changes in PTX ISA Version 9.2

- 扩展 `tcgen05` 系列指令与目标支持；
- 新增/扩展异步拷贝、矩阵描述符和 block scaling 相关能力。

## 13.5. Changes in PTX ISA Version 9.1

- `tcgen05.mma` 支持 `.scale_vec::4X` + `.ue8m0` + `.kind::mxf4nvf4`；
- 扩展 tcgen05 block scaling 和矩阵描述符；
- 其他 Blackwell 代 TensorCore 指令更新。

## 13.6. Changes in PTX ISA Version 9.0

- 新增 `sm_100`/`sm_101`/`sm_103`/`sm_110` 等 Blackwell 目标；
- 引入第 5 代 TensorCore `tcgen05` 指令族：alloc/dealloc、ld/st、cp/shift、mma、fence/commit；
- 新增 `.blocksareclusters`、`.abi_preserve`/`.abi_preserve_control`、`.pragma "enable_smem_spilling"`/`"frequency"`；
- `setmaxnreg` 扩展到新目标；
- 其他 cluster/TMEM/描述符能力。

## 13.7. Changes in PTX ISA Version 8.8

- 引入 family 特定目标后缀 `f`：`sm_100f`/`sm_101f`/`sm_110f`/`sm_120f` 等；
- 新增 `.kind::mxf4`/`.kind::mxf4nvf4` 及 `.scale_vec::2X`/`4X` 等 block scaling 能力；
- 扩展 tcgen05 MMA 的 K 维、sparse 和 scale 组合；
- 8.8 起 family 特定特性的变更：

![表 75：8.8 family 特定特性变更](../../all_in_one/9.5/images/ch13/table-13-3.png)

## 13.8. Changes in PTX ISA Version 8.7

- 新增 `sm_120a` 目标；
- `mma`/`mma.sp` 支持 `.kind::f8f6f4`、`.block_scale`、`.scale_vec_size`；
- 新增 `.e3m2`/`.e2m3`/`.e2m1` 备选浮点类型；
- `mma.sp::ordered_metadata` 扩展；
- `cvt` 支持 FP8/FP6/FP4 相关格式。

## 13.9. Changes in PTX ISA Version 8.6

- 新增 `sm_100a`/`sm_101a`/`sm_120a` 目标；
- 新增 `clusterlaunchcontrol.try_cancel`/`query_cancel`；
- `mbarrier` 支持 `.relaxed`；
- 新增 fabric 指令族；
- 扩展 `cp.async.bulk`、`tcgen05` 等。

## 13.10. Changes in PTX ISA Version 8.5

- 新增 `mma.sp::ordered_metadata`；
- 新增 `.kind::f8f6f4` 相关 MMA 能力；
- 扩展稀疏矩阵 metadata。

## 13.11. Changes in PTX ISA Version 8.4

- 新增 FP8 `.e4m3`/`.e5m2` 类型及 `mma`/`wgmma` 支持；
- `wgmma.mma_async` 支持 `.u8.s8`/`.s8.u8`；
- 扩展 `cvt` 的 FP8 转换；
- `ld`/`st`/`atom` 的 `.b128` 支持 `.sys` scope。

## 13.12. Changes in PTX ISA Version 8.3

- 新增 `.pragma "used_bytes_mask"`；
- `isspacep`/`cvta.to`/`ld`/`st` 的 `.param` 支持 `::entry`/`::func`；
- `ld`/`ld.global.nc`/`ldu`/`st`/`mov`/`atom` 支持 `.b128`；
- 新增 `tensormap.replace`、`tensormap.cp_fenceproxy` 和 `fence.proxy` 的 `.to_proxykind::from_proxykind`。

## 13.13. Changes in PTX ISA Version 8.2

- `ld`/`st` 支持 `.mmio`；
- `lop3` 允许谓词目标；
- `multimem.ld_reduce` 支持 `.acc::f32`；
- `wgmma.mma_async` 支持 `.sp` 稀疏变体。

## 13.14. Changes in PTX ISA Version 8.1

- 新增 `st.async`/`red.async`；
- `fma` 半精度支持 `.oob`；
- `cvt` 的 `.f16`/`.bf16`/`.tf32` 支持 `.satfinite`；
- `cvt` 的 `.e4m3`/`.e5m2` 扩展到 `sm_89`；
- `atom`/`red` 支持向量类型；
- 新增 `%aggr_smem_size`；
- `sured` 支持 64-bit min/max；
- kernel 参数上限提高到 32764 字节；
- 新增 multimem 内存一致性模型和 `multimem.ld_reduce`/`st`/`red`。

## 13.15. Changes in PTX ISA Version 8.0

- 新增 `sm_90a`，支持架构特定特性；
- 新增 warpgroup 级 `wgmma` 异步矩阵乘加；
- 新增 bulk 异步拷贝（含 tensor）；
- 新增 packed integer `.u16x2`/`.s16x2`，`add`/`min`/`max` 扩展；
- 新增 `%current_graph_exec`、`elect.sync`、`setmaxnreg`；
- 函数/变量支持 `.unified`；
- `barrier.cluster` 支持 `.sem`；
- `fence` 支持 opcode-specific `op_restrict`；
- `mbarrier.arrive`/`arrive_drop`/`test_wait`/`try_wait` 支持 `.cluster` scope；
- `mbarrier` 支持 `.expect_tx`/`.complete_tx` 事务计数。

## 13.16. Changes in PTX ISA Version 7.8

- 新增 `sm_89`/`sm_90`；
- `bar`/`barrier` 支持 `.cta` scope，`.shared` 支持 `::cta`；
- 新增 `movmatrix`、`stmatrix`；
- `.f64` `mma` 扩展 `.m16n8k4`/`.m16n8k8`/`.m16n8k16`；
- `add`/`sub`/`mul`/`set`/`setp`/`cvt`/`tanh`/`ex2`/`atom`/`red` 支持 bf16；
- 新增 `.e4m3`/`.e5m2` 备选浮点；
- `cvt` 支持 `.e4m3`/`.e5m2`；
- 新增 `cluster` 相关指令、`mbarrier` 扩展、`cp.async.bulk` 等。

## 13.17. Changes in PTX ISA Version 7.7

- 新增 `sm_90` 早期特性、`cluster`/`mbarrier` 扩展；
- 新增 `cp.async.bulk`/`cp.async.bulk.tensor` 的早期形式；
- 扩展异步拷贝和 barrier。

## 13.18. Changes in PTX ISA Version 7.6

- 新增 `%reserved_smem_offset_*` 特殊寄存器；
- 扩展 `cp.async`/`mbarrier` 和共享内存相关能力。

## 13.19. Changes in PTX ISA Version 7.5

- 新增 `griddepcontrol`、`mbarrier` 相关能力；
- 扩展异步操作和依赖控制。

## 13.20. Changes in PTX ISA Version 7.4

- 新增 `redux.sync`、`elect.sync` 等 warp 级指令；
- 扩展 `mma`/`ldmatrix` 等矩阵指令。

## 13.21. Changes in PTX ISA Version 7.3

- 新增 `stacksave`/`stackrestore`/`alloca`；
- 其他栈和局部内存能力。

## 13.22. Changes in PTX ISA Version 7.2

- 新增 `createpolicy`/`applypriority` 等 cache policy 指令；
- 扩展 `cp.async` 和内存操作。

## 13.23. Changes in PTX ISA Version 7.1

- 新增 `mma.sp` 稀疏矩阵乘加；
- 新增 `%gridid` 64-bit 等。

## 13.24. Changes in PTX ISA Version 7.0

- 新增 `sm_80`；
- 新增 `wmma` 的 `.f64`/`.tf32`/`.m16n16k8` 等；
- 新增 `mma` 的 f64、bf16/tf32、整型新 shape、单 bit；
- 新增 `cp.async`、`ldmatrix`、`mbarrier`、`cluster` 早期能力；
- 新增 `%clock64` 等特殊寄存器。

## 13.25. Changes in PTX ISA Version 6.5

- `mma` 的 `.m16n8k8` f16 等新 shape；
- 新增 `cvt` 舍入和半精度能力。

## 13.26. Changes in PTX ISA Version 6.4

- 新增 `mma` 的 `.m8n8k4` f16 等；
- 新增 `nanosleep`、`.noreturn` 等。

## 13.27. Changes in PTX ISA Version 6.3

- 新增 `nanosleep`、`%pm` 等；
- 扩展 `wmma` 整型/sub-byte/单 bit。

## 13.28. Changes in PTX ISA Version 6.2

- 新增 `activemask`；
- `atom`/`red` 支持 `.f16x2` 加法（`.noftz`）；
- 弃用无 `.sync` 的 `shfl`/`vote`；
- 澄清 `wmma` 条件执行和 morally strong 操作定义。

## 13.29. Changes in PTX ISA Version 6.1

- 新增 `sm_72`；
- `wmma` 新增 32x8x16、8x32x16 形状。

## 13.30. Changes in PTX ISA Version 6.0

- 新增 `sm_70` 和内存一致性模型；
- 新增 `wmma`、`bar.warp.sync`、`match.sync`、`brx.idx`、`fns`；
- `neg` 支持 `.f16`/`.f16x2`；
- `vote`/`shfl` 增加 `.sync`；
- 支持无大小数组参数、`.b16` dwarf-lines、函数返回参数取地址；
- 移除未实现的间接分支、label 地址/初始化器、variadic 函数。

## 13.31. Changes in PTX ISA Version 5.0

- 新增 `sm_60`/`sm_61`/`sm_62`；
- `atom`/`red` 支持双精度加法和 scope；
- 新增 `.common`、`dp4a`、`dp2a`、`%clock_hi`；
- 澄清 cache/volatile 语义。

## 13.32. Changes in PTX ISA Version 4.3

- 新增 `lop3`；
- 扩展精度算术支持 64-bit；
- `tex.grad`/`tld4` 支持 cube/acube；
- `tex`/`tld4` 支持 offset/depth compare；
- `txq` 支持按 LOD 查询。

## 13.33. Changes in PTX ISA Version 4.2

- 新增 `sm_53`；
- `.f16`/`.f16x2` 算术、比较、纹理；
- surface 支持 `memory_layout`，`suq` 可查询；
- 澄清 ABI 参数传递不可谓词化；
- 澄清 `atom/red.add.f32` 的 subnormal 处理。

## 13.34. Changes in PTX ISA Version 4.1

- 新增 `sm_37`/`sm_52`；
- texture 新增 `array_size`/`num_mipmap_levels`/`num_samples`，`txq` 可查询；
- surface 新增 `array_size`，`suq` 可查询；
- 新增 `%total_smem_size`/`%dynamic_smem_size`。

## 13.35. Changes in PTX ISA Version 4.0

- 新增 `sm_32`/`sm_50`；
- 新增 64-bit 性能计数器 `%pm0_64..%pm7_64`；
- 新增 `istypep`、`rsqrt.approx.ftz.f64`；
- 新增 `.attribute`、`.managed`。

## 13.36. Changes in PTX ISA Version 3.2

- texture 支持 multisample/multisample array；
- `.section` 支持 `label+imm`；
- `.file` 支持 timestamp/file size；
- `vavrg2`/`vavrg4` 语义澄清。

## 13.37. Changes in PTX ISA Version 3.1

- 新增 `sm_35`、CUDA Dynamic Parallelism、`ld.global.nc`、`shf`；
- `atom`/`red` 支持 64-bit 位运算和 min/max；
- 支持 mipmap、间接 texture/surface 访问；
- 通用寻址扩展到 `.const`，新增 `generic()`；
- 新增 `.weak`；
- 全局变量初始化默认改为 global 偏移；`mad.f32` 在 3.2+ 强制舍入修饰符。

## 13.38. Changes in PTX ISA Version 3.0

- 新增 `sm_30`、SIMD video、warp shuffle、`mad.cc`/`madc`；
- surface 支持 3D/array，texture 支持 cubemap；
- 新增 `.target debug`、`pmevent.mask`、`%pm4..%pm7`；
- `%gridid` 扩展到 64-bit；
- ABI 编译下弃用模块级 `.reg`/`.local`；
- 移除未实现的 `suld.p`/`sust.p`。

## 13.39. Changes in PTX ISA Version 2.3

- 支持 texture array；
- 新增 `.address_size`；
- `.const`/`.global` 变量默认初始化为 0；
- `.maxntid` 语义改为只保证总线程数；
- BFE/BFI 的 `len`/`pos` 限制为 0..255；
- 移除未实现的 `{atom,red}.{min,max}.f32`。

## 13.40. Changes in PTX ISA Version 2.2

- 新增 kernel 参数属性伪指令（指针、状态空间、对齐）；
- `.samplerref` 新增 `force_unnormalized_coords`；
- 弃用显式 constant bank，`.const` 使用扁平大地址空间；
- 新增 `tld4`。

## 13.41. Changes in PTX ISA Version 2.1

- `sm_2x` 支持栈式 ABI 和间接调用；
- 新增 `.branchtargets`/`.calltargets`/`.callprototype`；
- `.global`/`.const` 变量名可用于初始化器地址；
- 新增 `%envreg0..%envreg31`；
- texture/surface 新增 channel data type/order 字段；
- `.minnctapersm` 取代 `.maxnctapersm`，新增 `.reqntid`、`rcp.approx.ftz.f64`。

## 13.42. Changes in PTX ISA Version 2.0

**浮点扩展（sm_20）**

- 单精度默认支持 subnormal，`.ftz` 保持与 sm_1x 兼容；
- 单精度 `add`/`sub`/`mul` 支持 `.rm`/`.rp`；
- 新增 IEEE 754 融合乘加 `fma.f32`，支持 `.ftz`/`.sat`；`mad.f32` 扩展舍入修饰符并与 `fma.f32` 同义；
- 新增 IEEE 754 `div`/`rcp`/`sqrt` 舍入；
- 新增 `testp`、`copysign`。

**新指令**

- `ldu`、surface `.clamp`/`.zero`、格式化 `sust`；
- `clz`、`bfind`、`brev`、`bfe`/`bfi`、`popc`、`vote.ballot.b32`；
- `{atom,red}.add.f32`，`.shared` 扩展到 64-bit；
- `membar.sys`；`bar.arrive`、`bar.red.popc.u32`、`bar.red.{and,or}.pred`，`bar` 支持线程数/寄存器操作数；
- scalar video（含 `prmt`）、`isspacep`、`cvta`。

**其他**

- `ld`/`ldu`/`st`/`prefetch`/`prefetchu`/`isspacep`/`cvta`/`atom`/`red` 支持 generic addressing；
- 新增 `%nwarpid`/`%nsmid`/`%clock64`/`%lanemask_*`；
- `ld`/`st`/`suld`/`sust` 支持 cache 操作，新增 `prefetch`/`prefetchu`；
- `.maxnctapersm` 弃用，改 `.minnctapersm`；
- 新增 `.section` 替代 `@@DWARF`；
- 新增 `.pragma nounroll`；
- `%tid`/`%ntid`/`%ctaid`/`%nctaid` 扩展到 32-bit（`.v4.u32`）。
