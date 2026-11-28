# Chapter 12. Release Notes

本章记录 PTX ISA 及其实现的变化历史。12.1 描述当前版本 PTX ISA 7.8 的 ISA 和实现变化，后续各节记录从 PTX ISA 2.0 到之前版本的变化。

PTX 发行历史如下表所示：

![PTX 发行历史](../../all_in_one/7.8/images/ch12/table-12-ptx-release-history.png)

## 12.1. Changes in PTX ISA Version 7.8

**新增特性：**

- 支持 `sm_89` 目标架构；
- 支持 `sm_90` 目标架构；
- `bar` 和 `barrier` 指令支持可选的作用域限定符 `.cta`；
- `.shared` 状态空间限定符支持可选的子限定符 `::cta`；
- 新增 `movmatrix` 指令，用于在 warp 内对寄存器中的矩阵做转置；
- 新增 `stmatrix` 指令，用于把一个或多个矩阵存入共享内存；
- `.f64` 浮点类型的 `mma` 运算扩展支持 `.m16n8k4`、`.m16n8k8`、`.m16n8k16` 形状；
- `add`、`sub`、`mul`、`set`、`setp`、`cvt`、`tanh`、`ex2`、`atom`、`red` 指令扩展支持 `.bf16` 备用浮点数据格式；
- 新增备用浮点数据格式 `.e4m3` 和 `.e5m2`；
- `cvt` 指令扩展支持 `.e4m3`、`.e5m2` 备用浮点格式的转换；
- 新增 `griddepcontrol` 指令，作为控制有依赖关系的 grid 执行的通信机制；
- `mbarrier` 指令扩展支持新的阶段完成检查操作 `try_wait`；
- 新增线程作用域 `.cluster`，它是一组协作线程数组（CTA）；
- `fence`/`membar`、`ld`、`st`、`atom`、`red` 指令扩展支持 `.cluster` 作用域；
- 共享状态空间的可见性扩展到 cluster 内所有线程；
- `.shared` 状态空间限定符扩展支持 `::cluster` 子限定符，用于 cluster 级共享内存可见性；
- `isspacep`、`cvta`、`ld`、`st`、`atom`、`red` 指令扩展支持 `.shared` 状态空间限定符上的 `::cluster` 子限定符；
- 新增 `mapa` 指令，把共享内存地址映射到 cluster 内不同 CTA 中的对应地址；
- 新增 `getctarank` 指令，查询包含给定地址的 CTA 的 rank；
- 新增 barrier 同步指令 `barrier.cluster`；
- 内存一致性模型扩展到包含新的 cluster 作用域；
- 新增 cluster 信息相关特殊寄存器：`%is_explicit_cluster`、`%clusterid`、`%nclusterid`、`%cluster_ctaid`、`%cluster_nctaid`、`%cluster_ctarank`、`%cluster_nctarank`；
- 新增 cluster 维度伪指令 `.reqnctapercluster`、`.explicitcluster`、`.maxclusterrank`。

**语义变更与澄清：** 无。

## 12.2. Changes in PTX ISA Version 7.7

**新增特性：**

- `isspacep` 和 `cvta` 指令扩展支持内核函数参数的 `.param` 状态空间。

**语义变更与澄清：** 无。

## 12.3. Changes in PTX ISA Version 7.6

**新增特性：**

- 新增 `szext` 指令，对指定值做符号扩展或零扩展；
- 新增 `bmsk` 指令，从指定比特位置开始创建指定宽度的位掩码；
- 新增特殊寄存器 `%reserved_smem_offset_begin`、`%reserved_smem_offset_end`、`%reserved_smem_offset_cap`、`%reserved_smem_offset<2>`。

**语义变更与澄清：** 无。

## 12.4. Changes in PTX ISA Version 7.5

**新增特性：**

- 增强调试信息，支持 `.section` 调试伪指令中的标签差值和负值；
- `cp.async` 指令支持 ignore-src 操作数；
- 内存一致性模型引入新概念：
  - memory proxy，作为不同内存访问方式的抽象标签；
  - virtual alias，访问同一物理内存位置的不同内存地址；
- 新增 `fence.proxy` 和 `membar.proxy` 指令，用于同步通过 virtual alias 执行的内存访问。

**语义变更与澄清：** 无。

## 12.5. Changes in PTX ISA Version 7.4

**新增特性：**

- 支持 `sm_87` 目标架构；
- 支持 `.level::eviction_priority` 限定符，可在 `ld`、`ld.global.nc`、`st`、`prefetch` 指令上指定缓存逐出优先级提示；
- 支持 `.level::prefetch_size` 限定符，可在 `ld` 和 `cp.async` 指令上指定数据预取提示；
- 新增 `createpolicy` 指令，用于构造不同类型的缓存逐出策略；
- 支持 `.level::cache_hint` 限定符，可在 `ld`、`ld.global.nc`、`st`、`atom`、`red`、`cp.async` 指令上使用缓存逐出策略；
- 支持对缓存数据执行 `applypriority` 和 `discard` 操作。

**语义变更与澄清：** 无。

## 12.6. Changes in PTX ISA Version 7.3

**新增特性：**

- 初始化器中使用的 `mask()` 运算符扩展支持整数常量表达式；
- 新增栈操作指令：用 `stacksave` 和 `stackrestore` 操作栈，用 `alloca` 分配每线程栈。

**语义变更与澄清：**

- 旧 PTX ISA 规范中未实现的 `alloca` 版本已被 PTX ISA 7.3 的新栈操作指令取代。

## 12.7. Changes in PTX ISA Version 7.2

**新增特性：**

- 增强 `.loc` 伪指令，用于表示内联函数信息；
- 支持在 debug section 内定义标签；
- `min`、`max` 指令扩展支持 `.xorsign` 和 `.abs` 修饰符。

**语义变更与澄清：** 无。

## 12.8. Changes in PTX ISA Version 7.1

**新增特性：**

- 支持 `sm_86` 目标架构；
- 新增运算符 `mask()`，用于从初始化器中变量地址提取指定字节；
- `tex` 和 `tld4` 指令扩展支持可选谓词，用于指示指定坐标的数据是否驻留在内存中；
- 单比特 `wmma` 和 `mma` 指令扩展支持 `.and` 操作；
- `mma` 指令扩展支持 `.sp` 修饰符，在输入矩阵 A 为稀疏矩阵时执行矩阵乘加；
- `mbarrier.test_wait` 指令扩展支持检测特定 phase parity 的完成情况。

**语义变更与澄清：** 无。

## 12.9. Changes in PTX ISA Version 7.0

**新增特性：**

- 支持 `sm_80` 目标架构；
- 新增异步 copy 指令，支持在不同状态空间之间异步复制数据；
- 新增 `mbarrier` 指令，支持在内存中创建 mbarrier 对象，并用这些对象同步线程及线程发起的异步 copy 操作；
- 新增 `redux.sync` 指令，支持 warp 内线程间的归约操作；
- 新增备用浮点数据格式 `.bf16` 和 `.tf32`；
- `wmma` 指令扩展支持 `.f64` 类型和 `.m8n8k4` 形状；
- `wmma` 指令扩展支持 `.bf16` 数据格式；
- `wmma` 指令扩展支持 `.tf32` 数据格式和 `.m16n16k8` 形状；
- `mma` 指令扩展支持 `.f64` 类型和 `.m8n8k4` 形状；
- `mma` 指令扩展支持 `.bf16`、`.tf32` 数据格式和 `.m16n8k8` 形状；
- `mma` 指令扩展支持新形状 `.m8n8k128`、`.m16n8k4`、`.m16n8k16`、`.m16n8k32`、`.m16n8k64`、`.m16n8k128`、`.m16n8k256`；
- `abs`、`neg` 指令扩展支持 `.bf16` 和 `.bf16x2` 数据格式；
- `min`、`max` 指令扩展支持 `.NaN` 修饰符以及 `.f16`、`.f16x2`、`.bf16`、`.bf16x2` 数据格式；
- `fma` 指令扩展支持 `.relu` 饱和模式以及 `.bf16`、`.bf16x2` 数据格式；
- `cvt` 指令扩展支持 `.relu` 饱和模式以及 `.f16`、`.f16x2`、`.bf16`、`.bf16x2`、`.tf32` 目标格式；
- 新增 `tanh` 指令，计算双曲正切；
- `ex2` 指令扩展支持 `.f16`、`.f16x2` 类型。

**语义变更与澄清：** 无。

## 12.10. Changes in PTX ISA Version 6.5

**新增特性：**

- 半精度比较指令集新增整型目标类型；
- `abs` 指令扩展支持 `.f16`、`.f16x2` 类型；
- 新增 `cvt.pack` 指令，转换两个整数并把结果打包；
- `mma` 指令新增 `.m16n8k8`、`.m8n8k16`、`.m8n8k32` 形状；
- 新增 `ldmatrix` 指令，从共享内存为一个或多个矩阵加载数据，供 mma 使用。

**移除的特性：**

- 移除浮点 `wmma.mma` 指令对 `.satfinite` 限定符的支持；该支持自 PTX ISA 6.4 起弃用。

**语义变更与澄清：** 无。

## 12.11. Changes in PTX ISA Version 6.4

**新增特性：**

- 新增 `.noreturn` 伪指令，用于表示函数不返回调用者；
- 新增 `mma` 指令，执行矩阵乘加运算。

**弃用的特性：**

- 浮点 `wmma.mma` 指令对 `.satfinite` 限定符的支持被弃用。

**移除的特性：**

- 对于 `.target sm_70` 及更高目标，移除不带 `.sync` 限定符的 `shfl`、`vote` 指令支持；该支持自 PTX ISA 6.0 起弃用。

**语义变更与澄清：**

- 明确 `.weak` 符号的引用解析只考虑同名的 `.weak` 或 `.visible` 符号，不考虑同名的局部符号；
- 明确 `cvt` 指令只有在 `.atype` 或 `.dtype` 为 `.f32` 时才能指定 `.ftz` 修饰符。

## 12.12. Changes in PTX ISA Version 6.3

**新增特性：**

- 支持 `sm_75` 目标架构；
- 新增 `nanosleep` 指令，让线程休眠指定时长；
- 新增 `.alias` 伪指令，为函数符号定义别名；
- `atom` 指令扩展支持 `.f16` 加法和 `.cas.b16` 操作；
- `red` 指令扩展支持 `.f16` 加法；
- `wmma` 指令扩展支持 `.s8`、`.u8`、`.s4`、`.u4`、`.b1` 乘数矩阵和 `.s32` 累加器矩阵。

**语义变更与澄清：**

- 为所有 `wmma` 指令引入必需的 `.aligned` 限定符；
- 规定传给 `wmma.load`/`wmma.store` 的基地址和 stride 参数所需的对齐；
- 明确 `wmma` 操作返回的片段布局与架构相关；把片段在针对不同（但链接兼容）SM 架构编译的函数之间传递，可能不符合预期；
- 明确 `{atom/red}.f16x2` 操作的原子性分别对两个 `.f16` 元素保证，不保证作为单个 32-bit 访问的原子性。

## 12.13. Changes in PTX ISA Version 6.2

**新增特性：**

- 新增 `activemask` 指令，查询 warp 中的活跃线程；
- 原子和归约指令扩展支持 `.f16x2` 加法，必须使用 `.noftz` 限定符。

**弃用的特性：**

- 不带 `.sync` 的 `shfl`、`vote` 指令使用方式，从 PTX ISA 6.0 起追溯弃用；6.0 引入了实现独立线程调度的 `sm_70` 架构。

**语义变更与澄清：**

- 明确 `wmma` 指令只能在确定 warp 内所有线程条件求值一致的条件下使用，否则行为未定义；
- 内存一致性模型中，“强语义操作”的定义更新为不要求 fence 完全重叠，因为 fence 不访问内存。

## 12.14. Changes in PTX ISA Version 6.1

**新增特性：**

- 支持 `sm_72` 目标架构；
- `wmma` 指令新增 `32x8x16`、`8x32x16` 矩阵形状。

**语义变更与澄清：** 无。

## 12.15. Changes in PTX ISA Version 6.0

**新增特性：**

- 支持 `sm_70` 目标架构；
- 规定在 `sm_70` 及更高架构上运行的程序的内存一致性模型；
- 对内存指令做多项扩展，以指定内存同步语义以及可观察到这种同步的作用域；
- 新增矩阵操作指令 `wmma`，支持从内存加载矩阵、执行乘加并把结果存回内存；
- 支持新的 barrier 指令；
- `neg` 指令扩展支持 `.f16`、`.f16x2` 类型；
- 新增 `fns` 指令，查找整数中第 n 个置位比特；
- 新增 `bar.warp.sync` 指令，同步 warp 内线程；
- `vote`、`shfl` 指令扩展支持 `.sync` 修饰符，在执行操作前等待指定线程；
- 新增 `match.sync` 指令，在 warp 内广播并比较值；
- 新增 `brx.idx` 指令，从潜在目标列表中按索引跳转到标签；
- `.func` 支持未指定大小的数组参数，用于实现可变参数函数；
- dwarf-lines 支持 `.b16` 整型；
- 支持用 `mov` 指令获取设备函数返回参数的地址。

**语义变更与澄清：**

- `bar` 指令语义更新为：执行线程等待其所在 warp 中其他未退出的线程；
- 移除 PTX 2.1 引入但未实现的间接分支支持；
- 移除规范中未实现的标签地址获取、初始化器中使用标签等支持；
- 移除规范中未实现的可变参数函数支持。

## 12.16. Changes in PTX ISA Version 5.0

**新增特性：**

- 支持 `sm_60`、`sm_61`、`sm_62` 目标架构；
- 原子和归约指令扩展支持双精度加法；
- 原子和归约指令扩展支持作用域修饰符；
- 新增 `.common` 伪指令，允许链接多个目标文件中同名但大小不同的符号声明；
- 新增 `dp4a` 指令，执行带累加的四路点积；
- 新增 `dp2a` 指令，执行带累加的两路点积；
- 支持特殊寄存器 `%clock_hi`。

**语义变更与澄清：**

- 明确 `ld`、`st` 指令上的缓存修饰符只是性能提示，不改变程序的内存一致性行为；
- 明确 `ld`、`st` 指令上的 volatile 操作如何被优化编译器处理。

## 12.17. Changes in PTX ISA Version 4.3

**新增特性：**

- 新增 `lop3` 指令，对 3 个输入执行任意逻辑运算；
- 扩展精度算术指令支持 64-bit 计算；
- `tex.grad` 指令扩展支持 cube、acube 几何；
- `tld4` 指令扩展支持 a2d、cube、acube 几何；
- `tex`、`tld4` 指令扩展支持可选的 offset 向量和深度比较操作数；
- `txq` 指令扩展支持从指定 LOD 查询纹理字段。

**语义变更与澄清：** 无。

## 12.18. Changes in PTX ISA Version 4.2

**新增特性：**

- 支持 `sm_53` 目标架构；
- 支持 `.f16`、`.f16x2` 类型的算术、比较和纹理指令；
- surface 新增 `memory_layout` 字段，`suq` 指令支持查询该字段。

**语义变更与澄清：**

- 更新 ABI 下参数传递语义：用于参数传递的 `ld.param`/`st.param` 指令不能被谓词化；
- 更新 `{atom/red}.add.f32` 语义：对 global 内存的原子操作，subnormal 输入和结果被刷新为保符号零；对 shared 内存的原子操作保留 subnormal 输入和结果，不刷新为零。

## 12.19. Changes in PTX ISA Version 4.1

**新增特性：**

- 支持 `sm_37`、`sm_52` 目标架构；
- Texture 新增 `array_size`、`num_mipmap_levels`、`num_samples` 字段，`txq` 指令支持查询这些字段；
- Surface 新增 `array_size` 字段，`suq` 指令支持查询该字段；
- 支持特殊寄存器 `%total_smem_size`、`%dynamic_smem_size`。

**语义变更与澄清：** 无。

## 12.20. Changes in PTX ISA Version 4.0

**新增特性：**

- 支持 `sm_32`、`sm_50` 目标架构；
- 支持 64-bit 性能计数器特殊寄存器 `%pm0_64`～`%pm7_64`；
- 新增 `istypep` 指令；
- 新增 `rsqrt.approx.ftz.f64` 指令，快速近似计算平方根倒数；
- 新增 `.attribute` 伪指令，指定变量的特殊属性；
- 支持 `.managed` 变量属性。

**语义变更与澄清：**

- 更新 `vote` 指令语义：warp 中的非活跃线程参与 `vote.ballot.b32` 时，其对应位贡献 0。

## 12.21. Changes in PTX ISA Version 3.2

**新增特性：**

- 纹理指令支持从多重采样和多重采样数组纹理读取；
- `.section` 调试伪指令扩展支持 `label + immediate` 表达式；
- `.file` 伪指令扩展支持时间戳和文件大小信息。

**语义变更与澄清：**

- 更新 `vavrg2`、`vavrg4` 指令语义：仅当 `Va[i] + Vb[i]` 非负时加 1；加法结果右移 1 位，而不是除以 2。

## 12.22. Changes in PTX ISA Version 3.1

**新增特性：**

- 支持 `sm_35` 目标架构；
- 支持 CUDA Dynamic Parallelism，允许内核创建并同步新的工作；
- `ld.global.nc`：通过非一致性纹理缓存加载只读 global 数据；
- 新增 funnel shift 指令 `shf`；
- 原子和归约指令扩展支持 64-bit `{and, or, xor}` 操作和 64-bit 整型 `{min, max}` 操作；
- 支持 mipmap；
- 支持纹理和表面的间接访问；
- 通用寻址扩展到 `.const` 状态空间，并新增 `generic()` 运算符，为初始化器中的 `.global`/`.const` 变量构造通用地址；
- 新增 `.weak` 伪指令，允许链接多个目标文件中同名符号的声明。

**语义变更与澄清：**

- PTX 3.1 重新定义初始化器中全局变量的默认寻址：从通用地址改为 global 状态空间中的偏移。旧 PTX 代码被视为对初始化器中每个全局变量隐式使用 `generic()`。PTX 3.1 代码应在初始化器中显式使用 `generic()`，或在运行时用 `cvta.global` 构造通用地址，或通过 `ld.global` 从非通用地址加载；
- 对于 `sm_20` 及更高目标，`mad.f32` 需要舍入修饰符；但 PTX ISA 3.0 及更早版本中 ptxas 不强制该要求，`mad.f32` 静默默认为 `mad.rn.f32`。PTX ISA 3.1 中 ptxas 生成警告并默认为 `mad.rn.f32`，后续版本将对 PTX ISA 3.2 及以后强制该要求。

## 12.23. Changes in PTX ISA Version 3.0

**新增特性：**

- 支持 `sm_30` 目标架构；
- SIMD video 指令；
- 新增 warp shuffle 指令；
- 新增 `mad.cc`、`madc` 指令，用于高效扩展精度整型乘法；
- 支持 3D 和数组几何的 surface 指令；
- 纹理指令支持从 cubemap 和 cubemap 数组纹理读取；
- 平台选项 `.target debug`，声明 PTX 模块包含 DWARF 调试信息；
- `pmevent.mask`，触发多个性能监视器事件；
- 性能监视计数器特殊寄存器 `%pm4`～`%pm7`。

**语义变更与澄清：**

- 特殊寄存器 `%gridid` 从 32-bit 扩展到 64-bit；
- PTX ISA 3.0 在编译到 ABI 时弃用模块作用域的 `.reg` 和 `.local` 变量；不使用 ABI 编译时仍支持模块作用域的 `.reg`/`.local`。编译包含模块作用域 `.reg`/`.local` 的旧 PTX 代码（3.0 之前）时，编译器静默禁用 ABI；
- 更新 `shfl` 指令语义：warp 中非活跃和被谓词关闭的线程，其源操作数 `a` 的值不可预测；
- PTX 模块不再允许重复的 `.version` 伪指令。该特性原本未实现，因此没有语义变化；
- 移除未实现的指令 `suld.p` 和 `sust.p.{u32,s32,f32}`。

## 12.24. Changes in PTX ISA Version 2.3

**新增特性：**

- 支持纹理数组：用一个整数索引纹理数组，再用一或两个单精度浮点坐标在选中的 1D/2D 纹理内寻址；
- 新增 `.address_size` 伪指令，指定地址大小；
- `.const` 和 `.global` 状态空间中的变量默认初始化为零。

**语义变更与澄清：**

- 更新 `.maxntid` 语义以匹配当前实现：`.maxntid` 只保证线程块总线程数不超过上限；之前语义声称每个维度分别强制上限，这与实际不符；
- 位域提取和插入指令 `BFE`、`BFI` 的 `len`、`pos` 操作数限制在 `0..255`；
- 移除未实现的指令 `{atom,red}.{min,max}.f32`。

## 12.25. Changes in PTX ISA Version 2.2

**新增特性：**

- 新增用于指定内核参数属性的伪指令：指定内核参数是指针、指定参数指向的状态空间，以及可选地指定参数所指向内存的对齐；
- `.samplerref` 不透明类型新增 `force_unnormalized_coords` 字段，用于在独立纹理模式下覆盖纹理头中的 `normalized_coords` 字段；这是为了支持 OpenCL 等把归一化/非归一化坐标属性放在 sampler 头而不是 texture 头的语言；
- 弃用显式常量 bank，`.const` 状态空间支持大的平坦地址空间；使用显式常量 bank 的旧 PTX 仍受支持；
- 新增 `tld4` 指令，从给定纹理位置双线性插值足迹的四个 texel 中加载一个分量（r、g、b 或 a），可用于在软件中计算更高精度的 bilerp 结果，或执行更高带宽的纹理加载。

**语义变更与澄清：** 无。

## 12.26. Changes in PTX ISA Version 2.1

**新增特性：**

- 对于 `sm_2x` 目标，PTX ISA 2.1 支持基于栈的底层 ABI；
- 对 `sm_2x` 目标实现间接调用；
- 新增 `.branchtargets`、`.calltargets` 伪指令，用于指定间接分支和间接函数调用的潜在目标；新增 `.callprototype` 伪指令，声明间接函数调用的类型签名；
- 变量初始化器中可以指定 `.global`、`.const` 变量的名称，以表示其地址；
- 新增 32 个驱动特定的执行环境特殊寄存器 `%envreg0`～`%envreg31`；
- 纹理和表面新增通道数据类型、通道顺序字段，`txq`、`suq` 支持查询这些字段；
- `.minnctapersm` 伪指令取代 `.maxnctapersm`；
- 新增 `.reqntid` 伪指令，允许指定精确的 CTA 维度；
- 新增 `rcp.approx.ftz.f64` 指令，快速粗略近似计算倒数。

**语义变更与澄清：**

- 如果指定 `.minnctapersm` 但未同时指定 `.maxntid`，会生成警告。

## 12.27. Changes in PTX ISA Version 2.0

**浮点扩展**

本节描述 PTX ISA 2.0 针对 `sm_20` 目标的浮点变化。目标是尽可能符合 IEEE 754，同时最大化与旧 PTX ISA 1.x 代码和 `sm_1x` 目标的向后兼容性。

相对 PTX ISA 1.x 的变化：

- 对 `sm_20` 目标，单精度指令默认支持 subnormal 数；可用 `.ftz` 修饰符强制与 `sm_1x` 向后兼容；
- 对 `sm_20` 目标，单精度 `add`、`sub`、`mul` 支持 `.rm`、`.rp` 舍入修饰符；
- 新增单精度融合乘加（fma）指令，支持 IEEE 754 舍入修饰符和 subnormal 数；`fma.f32` 还支持 `.ftz`、`.sat` 修饰符，需要 `sm_20`。`mad.f32` 扩展了舍入修饰符，对 `sm_20` 目标与 `fma.f32` 同义；`sm_20` 目标上 `fma.f32` 和 `mad.f32` 都需要舍入修饰符；
- 保留不带舍入的 `mad.f32`，以便编译器为 `sm_1x` 目标生成代码；针对 `sm_1x` 编译的代码在 `sm_20` 设备上执行时，`mad.f32` 映射为 `fma.rn.f32`；
- 新增符合 IEEE 754 舍入的单/双精度 `div`、`rcp`、`sqrt`，通过舍入修饰符指示，需要 `sm_20`；
- 新增 `testp`、`copysign` 指令。

**新增指令**

- 新增 uniform load 指令 `ldu`；
- surface 指令新增 `.clamp`、`.zero` 修饰符；
- `sust` 指令支持格式化 surface 存储；
- 新增 count leading zeros 指令 `clz`；
- 新增查找前导非符号位指令 `bfind`；
- 新增位反转指令 `brev`；
- 新增位域提取/插入指令 `bfe`、`bfi`；
- 新增 population count 指令 `popc`；
- 新增 vote ballot 指令 `vote.ballot.b32`；
- 实现 `{atom,red}.add.f32`；
- `{atom,red}.shared` 扩展到支持 `sm_20` 目标的 64-bit 数据类型；
- 新增系统级 membar 指令 `membar.sys`；
- `bar` 指令扩展：
  - 新增 `bar.arrive`；
  - 新增 `bar.red.popc.u32` 和 `bar.red.{and,or}.pred`；
  - `bar` 支持可选的线程数和寄存器操作数；
- 新增标量 video 指令（包括 `prmt`）；
- 新增 `isspacep` 指令，查询通用地址是否落在指定状态空间窗口内；
- 新增 `cvta` 指令，在 global/local/shared 地址与通用地址之间转换。

**其他新特性**

- `ld`、`ldu`、`st`、`prefetch`、`prefetchu`、`isspacep`、`cvta`、`atom`、`red` 支持通用寻址；
- 新增特殊寄存器 `%nwarpid`、`%nsmid`、`%clock64`、`%lanemask_{eq,le,lt,ge,gt}`；
- `ld`、`st`、`suld`、`sust` 新增缓存操作，例如预取到指定内存层次；另新增 `prefetch`、`prefetchu`；
- `.maxnctapersm` 弃用，由 `.minnctapersm` 替代，以更好匹配其行为和用法；
- 新增 `.section` 伪指令，替代 `@@DWARF` 语法，用于在 PTX 中传递 DWARF 格式调试信息；
- 新增 `.pragma nounroll` 伪指令，允许用户禁用循环展开。

**语义变更与澄清：**

- 修复 PTX ISA 1.4 及更早版本中 `cvt.ftz` 的勘误：当源或目标类型大小为 64-bit 时，单精度 subnormal 输入和结果未被刷新为零。PTX ISA 1.5 及以后，`cvt.ftz`（以及 `.target sm_1x` 上隐含 `.ftz` 的 `cvt`）对所有浮点指令类型组合都把单精度 subnormal 输入和结果刷新为保符号零。为兼容旧 PTX，若 `.version` 为 1.4 或更早，则仅当源和目标类型大小都不是 64-bit 时才刷新；
- 特殊寄存器 `%tid`、`%ntid`、`%ctaid`、`%nctaid` 的分量从 16-bit 扩展到 32-bit，这些寄存器现在的类型为 `.v4.u32`；
- PTX ISA 1.5 中独立纹理模式可用的 sampler 数量被错误地写成 32，正确数量是 16。
