# Chapter 8. Memory Consistency Model

在多线程执行中，各线程执行的内存操作产生的副作用，会以部分且不一致的顺序对其他线程可见。这意味着任意两个操作可能看似没有顺序，或对不同线程呈现不同顺序。内存一致性模型引入的公理精确规定了不同线程观察到的顺序之间禁止出现哪些矛盾。

在没有任何约束时，每个读操作返回某个写操作提交到同一内存位置的值（包括对该位置的初始写）。内存一致性模型实际约束了读操作可以返回值的候选写集合。

## 8.1. Scope and applicability of the model

本模型规定的约束适用于任意 PTX ISA 版本、运行在 `sm_70` 或更高架构上的 PTX 程序。

内存一致性模型不适用于 texture（包括 `ld.global.nc`）和 surface 访问。

### 8.1.1. Limitations on atomicity at system scope

当与 host CPU 通信时，某些 system 作用域的强操作在某些系统上可能不会原子执行。host memory 原子性保证的细节见 CUDA Atomicity Requirements。

## 8.2. Memory operations

PTX 内存模型的基本存储单位是字节，由 8 个 bit 组成。PTX 程序可用的每个状态空间都是内存中连续字节的序列。PTX 状态空间中的每个字节相对于所有能访问该状态空间的线程都有唯一地址。

每条 PTX 内存指令都指定一个地址操作数和一个数据类型。地址操作数包含虚拟地址，在内存访问期间会转换为物理地址。物理地址与数据类型大小共同定义一个物理内存位置，即从物理地址开始、长度为数据类型字节数的字节范围。类似地，地址操作数与数据类型大小定义内存操作访问的虚拟地址范围。对于 fabric 指令，地址操作数包含一个 CFT Handle，通过 fabric-proxy 访问，详见 Fabric Instructions。

内存一致性模型规范用“address”或“memory address”表示虚拟地址，用“memory location”表示物理内存位置。

每条 PTX 内存指令还指定操作类型：读、写或原子 read-modify-write，作用于对应内存位置的所有字节。

### 8.2.1. Overlap

当一个内存位置的起始地址位于另一个内存位置的字节范围内时，称两个内存位置重叠。当两条内存操作访问的虚拟地址范围相交时，称两条内存操作重叠。两个内存位置完全相同时称为完全重叠，否则称为部分重叠。

### 8.2.2. Aliases

如果两个不同的虚拟地址映射到同一内存位置，则称它们互为 alias。

### 8.2.3. Multimem Addresses

multimem 地址是一种虚拟地址，指向跨设备的多个不同内存位置。只有 `multimem.*` 操作和带 `.multimem` 限定符的 fabric 指令才能在 multimem 地址上使用；用其他内存操作访问 multimem 地址的行为未定义。

### 8.2.4. Memory Operations on Vector Data Types

内存一致性模型把内存操作与标量数据类型关联，标量数据类型的最大大小和对齐为 64 bit。向量数据类型的内存操作被建模为一组等价的标量内存操作，以未指定的顺序作用于向量元素。

### 8.2.5. Memory Operations on Packed Data Types

Packed 数据类型由两个相同标量数据类型的值组成，详见 Packed Data Types。这两个值位于相邻内存位置。Packed 数据类型的内存操作被建模为一对等价的标量内存操作，以未指定的顺序作用于 packed 数据的每个元素。

### 8.2.6. Initialization

内存中的每个字节都由一个假想写 `W0` 初始化，该写在任何线程开始前执行。如果该字节属于某个有初始值的程序变量，则 `W0` 写入对应的初始值；否则假定 `W0` 向该字节写入了未知但恒定的值。

## 8.3. State spaces

内存一致性模型中定义的关系与状态空间无关。特别地，因果顺序会覆盖所有状态空间中的所有内存操作。但一个状态空间中的内存操作产生的副作用，只能被同样能访问该状态空间的操作直接观察到。这会进一步限制内存操作的同步效果（除作用域之外）。

例如，`ld.relaxed.shared.sys` 与 `ld.relaxed.shared.cluster` 的同步效果相同，因为同一 cluster 之外的线程无法执行访问同一内存位置的操作。

## 8.4. Operation types

为简化描述，后文用以下操作类型代替产生这些操作的具体指令。

![表 20：操作类型](../../all_in_one/9.5/images/ch08/table-8.4-operation-types.png)

### 8.4.1. mmio Operation

mmio 操作是带 `.mmio` 限定符的内存操作，通常作用于映射到对等 I/O 设备控制寄存器的内存位置；也可用于线程间通信，但性能比非 mmio 操作差。mmio 操作的语义无法精确定义，因为它由底层 I/O 设备决定。

从内存一致性模型角度看，mmio 操作在语义上等价于强操作；但如果满足指定作用域下的 CUDA 原子性要求，它还遵循一些与实现相关的特性：

- 写操作总是在指定作用域内执行，且不会被合并；
- 读操作总是执行，不会被转发、预取、合并，也不会命中指定作用域内的任何缓存；
- 作为例外，某些实现可能还会加载相邻位置；此时加载的数据量由实现决定，在 32 到 128 字节之间。

### 8.4.2. volatile Operation

volatile 操作是带 `.volatile` 限定符的内存操作。其语义等价于 system 作用域的 relaxed 内存操作，但有以下额外实现约束：

- 程序执行的 volatile 指令（注意是指令，不是操作）数量保持不变；
- 硬件可以合并多个不同 volatile 指令发出的 volatile 操作，即程序中的 volatile 操作数量不保证不变；
- volatile 指令不会围绕其他 volatile 指令重排，但这些指令执行的内存操作之间可能相互重排。

注意：PTX volatile 操作主要供编译器把 CUDA C++ 及其他共享 CUDA C++ volatile 语义的语言中的 volatile 读写降为 PTX。由于 volatile 操作是带额外约束的 system 作用域 relaxed 操作，线程间同步建议优先使用其他强读写操作（如 `ld.relaxed.sys`/`st.relaxed.sys`），性能可能更好。PTX volatile 操作不适合 Memory Mapped IO（MMIO），因为 volatile 操作不保持内存操作数量，可能以不确定方式执行更多或更少的操作。应改用 `.mmio` 操作，它严格保持操作数量。

## 8.5. Scope

每个强操作都必须指定作用域，即可以直接与该操作交互、并建立内存一致性模型中所述关系的线程集合。共有四种作用域：

![表 21：作用域](../../all_in_one/9.5/images/ch08/table-8.5-scopes.png)

注意 warp 不是作用域；CTA 是内存一致性模型中最小的线程集合作用域。

## 8.6. Proxies

内存代理（memory proxy，或 proxy）是应用于某种内存访问方式的抽象标签。当两条内存操作使用不同的内存访问方式时，称它们使用不同的代理。跨不同代理同步内存操作需要 proxy fence。

尽管 virtual alias 使用通用内存访问方式，但由于使用不同虚拟地址的行为就像使用不同代理，它们需要 proxy fence 来建立内存顺序。

除非另有说明，Operation types 中定义的内存操作使用通用内存访问方式，即 generic proxy。使用非通用访问方式的操作包括：

- texture 和 surface 访问；
- 通过同一代理但不同虚拟内存地址访问同一位置；
- `.async.bulk` 操作的 async-proxy 和 tensormap-proxy 访问；
- fabric 操作的 fabric-proxy 访问；
- `ld.proxy::readonly` 操作的 readonly-proxy 访问。

readonly proxy 可用于加载只读数据，详见 Data Movement and Conversion Instructions: ld。

### 8.6.1. Strong Proxy Accesses

通过以下代理执行的强修改：

- generic-proxy；
- async-proxy；
- tensormap-proxy；
- fabric-proxy；

最终会对通过列表中不同代理对同一位置执行的强访问可见，前提是修改和访问满足：

- system 作用域——即使使用不同内存地址；或
- gpu 作用域，且涉及的不同代理属于以下列表：async-proxy、generic-proxy。

## 8.7. Morally strong operations

如果两条操作满足以下全部条件，则称它们相对彼此是 morally strong：

- 两条操作在程序顺序中相关（即由同一线程执行），或每条操作都是强操作且指定的作用域包含执行另一条操作的线程；
- 两条操作通过同一代理执行；
- 如果两者都是内存操作，则它们完全重叠。

内存一致性模型中的大多数（但不是全部）公理依赖 morally strong 操作之间的关系。

### 8.7.1. Conflict and Data-races

当两条重叠内存操作中至少一条是写操作时，称它们冲突（conflict）。如果两条冲突内存操作在因果顺序中不相关，且不是 morally strong，则称它们存在 data-race。

### 8.7.2. Limitations on Mixed-size Data-races

完全重叠的操作之间的 data-race 称为 uniform-size data-race；部分重叠的操作之间的 data-race 称为 mixed-size data-race。

如果 PTX 程序包含一个或多个 mixed-size data-race，内存一致性模型中的公理不适用；但这些公理足以描述只包含 uniform-size data-race 的 PTX 程序的行为。

混合大小 RMW 操作的原子性：无论程序是否包含 mixed-size data-race，对于每一对重叠且各自作用域包含对方的原子操作 A1、A2，以下性质都成立：要么 A1 指定的 read-modify-write 操作在 A2 开始前完整执行，要么反之。该性质与 A1、A2 是完全重叠还是部分重叠无关。

## 8.8. Release and Acquire Patterns

某些指令序列会形成参与内存同步的模式。release 模式使当前线程之前的操作对来自其他线程的某些操作可见；acquire 模式使来自其他线程的某些操作对当前线程之后的操作可见。

位置 M 上的 release 模式可以是以下之一：

- M 上的 release 操作，例如 `st.release [M];`、`atom.release [M];`、`mbarrier.arrive.release [M];`；
- 按程序顺序，M 上的 release 或 acquire-release 操作后跟 M 上的强写，例如 `st.release [M]; st.relaxed [M];`；
- 按程序顺序，release 或 acquire-release 内存栅栏后跟 M 上的强写，例如 `fence.release; st.relaxed [M];` 或 `fence.release; atom.relaxed [M];`；
- 按程序顺序，release 或 acquire-release 内存栅栏后跟一个对 M 执行强写的异步操作，例如 `fence.release; cp.async.bulk.global.shared.relaxed.sys.b128 [M];`；
- 对 M 执行强写的 release 异步操作，例如 `st.async.release.sys [M];`。

由 release 模式建立的任何内存同步，只影响该模式中第一条指令之前按程序顺序发生的操作。

位置 M 上的 acquire 模式可以是以下之一：

- M 上的 acquire 操作，例如 `ld.acquire [M];`、`atom.acquire [M];`、`mbarrier.test_wait.acquire [M];`；
- 按程序顺序，M 上的强读后跟 M 上的 acquire 操作，例如 `ld.relaxed [M]; ld.acquire [M];`；
- 按程序顺序，M 上的强读后跟 acquire 内存栅栏，例如 `ld.relaxed [M]; fence.acquire;` 或 `atom.relaxed [M]; fence.acquire;`；
- 先观察到对 M 执行强读的异步操作完成，再按程序顺序跟 acquire 内存栅栏，例如：

```
cp.async.bulk.mbarrier::complete_tx::bytes.relaxed.sys.b128 [dst], [M], size, [barrier]; // 对 M 的强读
mbarrier.try_wait.relaxed p, [barrier]; // 观察到异步操作完成
@p fence.acquire; // 观察完成后按程序顺序执行 acquire 栅栏
```

由 acquire 模式建立的任何内存同步，只影响该模式中最后一条指令之后按程序顺序发生的操作。

注意：原子 reduction 在概念上会在其 read-modify-write 序列中执行强读，但这个强读不构成 acquire 模式。例如 `red.add [M], 1; fence.acquire;` 不是 acquire 模式。

对 release 和 acquire 模式而言，这种效果会通过因果顺序的传递性进一步扩展到其他线程中的操作。

## 8.9. Ordering of memory operations

每个线程执行的操作序列由 program order 描述；跨线程的内存同步由 causality order 描述；内存操作副作用对其他内存操作的可见性由 communication order 描述。内存一致性模型定义了 communication order 与 causality order、program order 之间禁止出现的矛盾。

### 8.9.1. Program Order

Program order 把一个线程执行的所有操作与其在对应 PTX 源程序中按顺序执行时的顺序关联起来。它是一个传递关系，在该线程执行的操作上形成全序，但不关联不同线程的操作。

#### 8.9.1.1. Asynchronous Operations

某些 PTX 指令（所有 `cp.async`、`cp.async.bulk`、`cp.reduce.async.bulk`、`wgmma.mma_async` 变体）执行相对于发起线程异步的操作。这些异步操作在同一线程的先前指令之后排序（`wgmma.mma_async` 除外），但不属于该线程的 program order，而是按指令描述提供较弱的顺序保证。

例如，`cp.async` 执行的 load/store 彼此有序，但与同一线程发起的其他 `cp.async` 指令、或该线程随后发出的其他指令（`cp.async.commit_group`、`cp.async.mbarrier.arrive` 除外）无序。`cp.async.mbarrier.arrive` 执行的异步 mbarrier arrive-on 操作，相对于同一线程之前发起的全部 `cp.async` 操作执行的访问有序，但与该线程发出的其他指令无序。`cp.async.bulk` 和 `cp.reduce.async.bulk` 各变体隐含的 mbarrier complete-tx 操作，只相对于同一异步指令执行的访问有序，特别是不与发起线程之前的指令传递地建立顺序。

### 8.9.2. Observation Order

Observation order 通过可选的原子 read-modify-write 操作序列，把写 W 与读 R 关联起来。如果满足以下之一，则写 W 在 observation order 中先于读 R：

- R 与 W 是 morally strong，且 R 读取 W 写入的值；
- 存在某个原子操作 Z，W 先于 Z，且 Z 先于 R（均在 observation order 中）。

### 8.9.3. Fence-SC Order

Fence-SC order 是一个运行时确定的、无环的偏序，关联每一对 morally strong 的 `fence.sc` 操作。

### 8.9.4. Memory synchronization

不同线程执行的同步操作会在运行时按以下方式相互同步，其效果是跨线程建立因果顺序。

- 如果 `fence.sc` 操作 X 在 Fence-SC order 中先于 `fence.sc` 操作 Y，则 X 与 Y 同步；
- `bar{.cta}.sync`、`bar{.cta}.red`、`bar{.cta}.arrive` 与在同一 barrier 上执行的 `bar{.cta}.sync` 或 `bar{.cta}.red` 同步；
- `barrier.cluster.arrive` 与 `barrier.cluster.wait` 同步；
- 如果 release 模式 X 中的写操作在 observation order 中先于 acquire 模式 Y 中的读操作，且 X 的第一条操作和 Y 的最后一条操作是 morally strong，则 X 与 Y 同步。

CUDA API 同步：

- CUDA stream 中入队的任务完成，与同一 stream 中后续任务的开始同步（如果存在后续任务）；
- 对上述目的而言，在 stream 中记录/等待 CUDA event，或由于 `cudaStreamLegacy` 插入跨 stream barrier，都会在相关 stream 中入队任务，即使没有直接副作用。event record 任务与匹配的 event wait 任务同步，barrier arrival 任务与匹配的 barrier wait 任务同步；
- CUDA kernel 的开始与 kernel 中所有线程的开始同步；kernel 中所有线程的结束与 kernel 的结束同步；
- CUDA graph 的开始与 graph 中所有源节点的开始同步；graph 中所有 sink 节点的完成与 graph 的完成同步；graph 节点的完成与所有直接依赖它的节点的开始同步；
- 入队任务的 CUDA API 调用的开始与该任务的开始同步；
- 排入 stream 的最后一个任务（如果存在）的完成，与 `cudaStreamSynchronize` 返回同步；最近排队的匹配 event record 任务（如果存在）的完成，与 `cudaEventSynchronize` 返回同步；同步 CUDA device 或 context 的行为等同于同步 context 中所有 stream，包括已销毁的 stream；
- 查询 CUDA handle（如 stream、event）的 API 返回 `cudaSuccess`，行为等同于匹配的同步 API 返回。

除了建立 synchronizes 关系外，上述 CUDA API 同步机制也参与 proxy-preserved base causality order，但 tensormap-proxy 例外：它不会在 CUDA kernel 启动时从 generic-proxy 获取，需要时必须在 `fence.proxy.tensormap::generic.acquire` 中显式获取。

### 8.9.5. Causality Order

Causality order 描述内存操作如何通过同步操作跨线程变得可见。公理“Causality”用它约束读操作可以读取值的写操作集合。

Causality order 中的关系主要由 base causality order 中的关系组成。Base causality order 是运行时确定的传递顺序，定义如下：如果满足以下之一，则操作 X 在 base causality order 中先于操作 Y：

- X 在 program order 中先于 Y；
- X 与 Y 同步；
- 存在操作 Z，使 X 在 program order 中先于 Z 且 Z 在 base causality order 中先于 Y；或 X 在 base causality order 中先于 Z 且 Z 在 program order 中先于 Y；或 X 在 base causality order 中先于 Z 且 Z 在 base causality order 中先于 Y。

Proxy-preserved base causality order：如果 X 在 base causality order 中先于 Y，且满足以下之一，则内存操作 X 在 proxy-preserved base causality order 中先于内存操作 Y：

- X 和 Y 通过 generic proxy 作用于同一地址；
- X 和 Y 通过同一代理作用于同一地址，且由同一线程块执行；
- X 和 Y 是 alias，且从 X 到 Y 的 base causality 路径上存在 alias proxy fence。

Causality order 把 base causality order 与一些非传递关系组合起来：如果满足以下之一，则操作 X 在 causality order 中先于操作 Y：

- X 在 proxy-preserved base causality order 中先于 Y；
- 存在操作 Z，X 在 observation order 中先于 Z，且 Z 在 proxy-preserved base causality order 中先于 Y。

Base causality order 的传递性体现了同步操作的“累积性”。

### 8.9.6. Coherence Order

存在一种运行时确定的、关联重叠写操作的偏传递顺序，称为 coherence order。如果两条重叠写操作是 morally strong，或在 causality order 中相关，则它们在 coherence order 中相关。如果两条重叠写操作存在 data-race，则它们在 coherence order 中不相关，这正是 coherence order 具有偏序性质的原因。

Coherence order 无法直接观察，因为它完全由写操作组成；但可以通过它约束读操作候选写集合的方式间接观察。

### 8.9.7. Communication Order

Communication order 是运行时确定的非传递顺序，把写操作与其他重叠内存操作关联起来。

- 如果读 R 返回写 W 写入的任意字节的值，则写 W 在 communication order 中先于重叠读 R；
- 如果写 W 在 coherence order 中先于写 W'，则 W 在 communication order 中先于 W'；
- 如果对于读 R 和写 W 共同访问的任意字节，R 返回的写 W' 在 coherence order 中先于 W，则读 R 在 communication order 中先于重叠写 W。

Communication order 描述内存操作的可见性：当内存操作 X1 在 communication order 中先于 X2 时，称 X1 对 X2 可见。

## 8.10. Axioms

### 8.10.1. Coherence

如果写 W 在 causality order 中先于重叠写 W'，则 W 必须在 coherence order 中先于 W'。

### 8.10.2. Fence-SC

Fence-SC order 不能与 causality order 矛盾。对于一对 morally strong 的 `fence.sc` 操作 F1、F2，如果 F1 在 causality order 中先于 F2，则 F1 必须在 Fence-SC order 中先于 F2。

### 8.10.3. Atomicity

单副本原子性：冲突的 morally strong 操作按单副本原子性执行。当读 R 与写 W 是 morally strong 时，对于 R 和 W 共同访问的字节集合，以下两种通信不能在同一次执行中同时存在：

- R 读取 W 的任意字节；
- R 读取 coherence order 中先于 W 的任意写 W' 的任意字节。

Read-modify-write（RMW）操作的原子性：当原子操作 A 与写 W 重叠且 morally strong 时，对于 A 和 W 共同访问的字节集合，以下两种通信不能在同一次执行中同时存在：

- A 读取 coherence order 中先于 W 的写 W' 的任意字节；
- A 在 coherence order 中位于 W 之后。

Litmus Test 1：

![Atomicity Litmus Test 1](../../all_in_one/9.5/images/ch08/fig-8.10.3-atomicity-1.png)

当操作是 morally strong 时，原子性得到保证。

Litmus Test 2：

![Atomicity Litmus Test 2](../../all_in_one/9.5/images/ch08/fig-8.10.3-atomicity-2.png)

当操作不是 morally strong 时，原子性不保证。

### 8.10.4. No Thin Air

值不能“凭空出现”：一次执行不能以推测方式产生一个值，使得该推测通过指令依赖链和线程间通信变成自我满足。这符合程序员直觉和硬件现实，但在形式化分析中必须明确说明。

Litmus Test：带真实依赖的 Load Buffering

![No Thin Air：LB+deps](../../all_in_one/9.5/images/ch08/fig-8.10.4-no-thin-air-1.png)

该 litmus test 称为“LB+deps”（Load Buffering with dependencies），检查这种禁止的凭空值。线程 T1、T2 各自从第一个变量读取，并把观察到的结果复制到第二个变量，两个线程交换第一、第二个变量。如果两个变量初值都为零，最终结果也应为零。如果 A1 从 B2 读取、A2 从 B1 读取，则经过本例内存操作的值形成环：A1->B1->A2->B2->A1。只有 `x == 0` 和 `y == 0` 能满足该环。如果本例中任一内存操作推测性地给对应内存位置关联了不同值，这种推测会自我实现，因此被禁止。

Litmus Test：不带依赖的 Load Buffering

![No Thin Air：LB](../../all_in_one/9.5/images/ch08/fig-8.10.4-no-thin-air-2.png)

该 litmus test 与上面的区别在于，它无条件向 x、y 写 1。这里允许最终状态 `x == 1`、`y == 1`。这种执行不违反上一个 litmus test 所展示的要求：这里没有自我满足的环，因为 litmus test 总会无条件向 x、y 写 1，环不是自我满足的，推测是有效的。这里依赖缺失很明显，但实现可以进行任意推理链来确定某个 store 不依赖先前的 load，从而打破原本似乎会被 No-Thin-Air 公理禁止的自我满足环。PTX 内存一致性模型有意允许这种形式的 load buffering。

### 8.10.5. Sequential Consistency Per Location

在任意一组两两 morally strong 的重叠内存操作中，communication order 不能与 program order 矛盾，即把重叠操作之间的 program order 与 communication order 中的 morally strong 关系拼接起来不能形成环。这保证每个“两两 morally strong 的重叠操作”程序切片严格顺序一致。

Litmus Test：CoRR

![CoRR](../../all_in_one/9.5/images/ch08/fig-8.10.5-sc-per-location.png)

该 litmus test 称为“CoRR”（Coherent Read-Read），展示了该保证的一个结果。线程 T1 对位置 x 执行写 W1，线程 T2 对同一位置 x 执行两次（或无限序列的）读 R1、R2。除建模初始值的写之外，x 上没有其他写。W1、R1、R2 两两 morally strong。如果 R1 从 W1 读取，则后续读 R2 也必须观察到相同值。如果 R2 观察到 x 的初始值，则会形成 communication order 中 morally strong 关系序列 R2->W1->R1，与线程 T2 中的 program order R1->R2 矛盾。因此在这种执行中 R2 不能读取 x 的初始值。

### 8.10.6. Causality

Communication order 中的关系不能与 causality order 矛盾。这约束读操作可以读取的候选写集合：

- 如果读 R 在 causality order 中先于重叠写 W，则 R 不能从 W 读取；
- 如果写 W 在 causality order 中先于重叠读 R，则对于 R 和 W 共同访问的任意字节，R 不能从 coherence order 中先于 W 的任意写 W' 读取。

Litmus Test：Message Passing

![Message Passing](../../all_in_one/9.5/images/ch08/fig-8.10.6-causality-1.png)

该 litmus test 称为“MP”（Message Passing），体现典型同步算法的本质。大多数有用程序都可以归约为该模式的有序应用。线程 T1 先写数据变量，再写 flag；线程 T2 先读 flag，再读数据。对 flag 的操作是 morally strong，每个线程中的内存操作由 fence 分隔，且这些 fence 是 morally strong。

如果 R1 观察到 W2，则 release 模式“F1; W2”与 acquire 模式“R1; F2”同步，建立因果顺序 W1 -> F1 -> W2 -> R1 -> F2 -> R2。于是 Causality 公理保证 R2 不能读取 coherence order 中先于 W1 的任何写。本例没有其他写，因此 R2 必须从 W1 读取。

Litmus Test：CoWR

![CoWR](../../all_in_one/9.5/images/ch08/fig-8.10.6-causality-2.png)

Virtual alias 在同步路径上需要 alias proxy fence。

Litmus Test：Store Buffering

![Store Buffering](../../all_in_one/9.5/images/ch08/fig-8.10.6-causality-3.png)

该 litmus test 称为“SB”（Store Buffering），展示 `fence.sc` 强制执行的顺序一致性。线程 T1 先写第一个变量，再读第二个变量；线程 T2 先写第二个变量，再读第一个变量。每个线程中的内存操作由 `fence.sc` 分隔，且这些 fence 是 morally strong。

任何执行中，要么 F1 在 Fence-SC order 中先于 F2，要么反之。如果 F1 先于 F2，则 F1 与 F2 同步，建立因果顺序 W1 -> F1 -> F2 -> R2。Causality 公理保证 R2 不能读取 coherence order 中先于 W1 的任何写；没有其他写时，R2 必须从 W1 读取。类似地，F2 先于 F1 时 R1 必须从 W2 读取。如果把本例中的每个 `fence.sc` 换成 `fence.acq_rel`，则不保证该结果：可能存在一次执行，两个线程的写彼此都未被观察到，即 R1、R2 分别返回 y、x 的初始值 0。

## 8.11. Special Cases

### 8.11.1. Reductions do not form Acquire Patterns

`red` 等原子 reduction 操作不会与 acquire fence 形成 acquire 模式。

Litmus Test：带 Red 指令的 Message Passing

![MP with red](../../all_in_one/9.5/images/ch08/fig-8.11.1-reductions.png)

该 litmus test 称为“MP”（Message Passing），展示 reduction 被排除在 acquire 模式之外的结果。可能观察到 R2 从 x 读到 0，而 flag 最终值为 2。这是因为 T1 中的 release 模式不与 T2 中的任何 acquire 模式同步。改用 `atom` 指令代替 `red` 会禁止该结果。
