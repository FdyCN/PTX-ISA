# Chapter 2. Programming Model

## 2.1. A Highly Multithreaded Coprocessor

GPU 是一种能够并行执行大量线程的计算设备。它作为主 CPU（host）的协处理器工作：host 上运行的应用把其中数据并行、计算密集的部分卸载到设备上执行。

更准确地说，应用中某一小部分代码会在不同数据上独立执行很多次，这部分代码可以被隔离为一个 kernel 函数，在 GPU 上以大量不同线程执行。为此，该函数会被编译为 PTX 指令集，得到的 kernel 在安装时再被翻译为目标 GPU 的指令集。

## 2.2. Thread Hierarchy

执行 kernel 的一批线程组织为 grid。grid 由协作线程数组（cooperative thread arrays，CTA）或由 CTA 组成的 cluster 构成，如图 1、图 2 所示。CTA 对应 CUDA 的 thread block，cluster 对应 CUDA 的 thread block cluster。

### 2.2.1. Cooperative Thread Arrays

PTX 编程模型是显式并行的：PTX 程序指定并行线程数组中某个给定线程的执行。协作线程数组（CTA）是一组并发或并行执行同一 kernel 的线程。

CTA 内的线程可以相互通信。为了协调 CTA 内线程的通信，可以指定同步点，让线程等待直到 CTA 内所有线程都到达。

CTA 内每个线程都有唯一的线程标识符。程序通过数据并行分解把输入、工作和结果划分到 CTA 的各线程。每个 CTA 线程用线程标识符确定自己的角色、输入输出位置、地址计算和要执行的工作。线程标识符是三元向量 `tid`，包含 `tid.x`、`tid.y`、`tid.z`，表示线程在 1D、2D 或 3D CTA 中的位置。每个分量从 0 到该 CTA 维度上的线程数减 1。

每个 CTA 都有一个由三元向量 `ntid`（`ntid.x`、`ntid.y`、`ntid.z`）指定的 1D、2D 或 3D 形状。`ntid` 指定 CTA 每个维度上的线程数。

CTA 内的线程以 SIMT（single-instruction, multiple-thread，单指令多线程）方式按 warp 分组执行。warp 是来自同一个 CTA 的最大线程子集，其中所有线程在同一时间执行相同指令。warp 内的线程按顺序编号。warp 大小是与机器相关的常量，通常为 32 个线程。有些应用可能利用 warp 大小信息获得最佳性能，因此 PTX 提供了一个运行时常量 `WARP_SZ`，可在任何允许立即操作数的指令中使用。

### 2.2.2. Cluster of Cooperative Thread Arrays

Cluster 是一组并发或并行运行、可以通过共享内存同步和通信的 CTA。执行中的 CTA 在通过共享内存与对等 CTA 通信之前，必须确保对等 CTA 的共享内存存在，并且对等 CTA 在共享内存操作完成之前没有退出。

Cluster 中不同 CTA 的线程可以通过共享内存同步和通信。Cluster 级 barrier 可以同步 cluster 内所有线程。cluster 中的每个 CTA 在 cluster 内都有唯一的 CTA 标识符（`cluster_ctaid`）。每个 CTA cluster 都有由 `cluster_nctaid` 指定的 1D、2D 或 3D 形状。cluster 中的每个 CTA 还有一个跨所有维度的唯一 CTA 标识符（`cluster_ctarank`），cluster 中所有维度的 CTA 总数由 `cluster_nctarank` 指定。线程可以通过预定义只读特殊寄存器 `%cluster_ctaid`、`%cluster_nctaid`、`%cluster_ctarank`、`%cluster_nctarank` 读取和使用这些值。

Cluster 级别仅适用于 `sm_90` 及更高目标架构。启动时指定 cluster 级别是可选的：如果用户在启动时指定 cluster 维度，则视为显式 cluster 启动；否则视为隐式 cluster 启动，默认维度为 `1x1x1`。PTX 提供只读特殊寄存器 `%is_explicit_cluster` 来区分显式和隐式 cluster 启动。

### 2.2.3. Grid of Clusters

CTA 能包含的线程数有上限，cluster 能包含的 CTA 数也有上限。执行同一 kernel 的 CTA cluster 可以组合成 cluster grid，从而在一次 kernel 调用中启动非常多的线程。代价是线程通信和同步能力降低，因为不同 cluster 中的线程不能相互通信和同步。

每个 cluster 在 cluster grid 内都有唯一的 cluster 标识符（`clusterid`）。每个 cluster grid 都有由 `nclusterid` 指定的 1D、2D 或 3D 形状。每个 grid 还有唯一的临时 grid 标识符（`gridid`）。线程可以通过预定义只读特殊寄存器 `%tid`、`%ntid`、`%clusterid`、`%nclusterid`、`%gridid` 读取这些值。

每个 CTA 在 grid 内都有唯一标识符（`ctaid`）。每个 CTA grid 都有由 `nctaid` 指定的 1D、2D 或 3D 形状。线程可以通过预定义只读特殊寄存器 `%ctaid`、`%nctaid` 读取这些值。

每个 kernel 都作为一批线程执行，这些线程组织为 cluster grid，其中 cluster 是可选层级，仅适用于 `sm_90` 及更高目标架构。图 1 给出由 CTA 组成的 grid，图 2 给出由 cluster 组成的 grid。

Grid 之间可以存在依赖关系：一个 grid 可以是从属 grid，也可以是前置 grid。grid 依赖关系的定义参见 CUDA Programming Guide 中 CUDA Graphs 一节。

![由 CTA 组成的 grid](../../all_in_one/9.5/images/ch02/grid-with-CTAs.png)

图 1　由 CTA 组成的 grid

![由 cluster 组成的 grid](../../all_in_one/9.5/images/ch02/grid-with-clusters.png)

图 2　由 cluster 组成的 grid

Cluster 是一组协作线程数组（CTA），其中 CTA 是一组并发执行同一 kernel 程序的线程。Grid 是一组由 CTA 组成的 cluster，这些 CTA 独立执行。

## 2.3. Memory Hierarchy

PTX 线程在执行期间可以访问多个状态空间中的数据，如图 3 所示；从 `sm_90` 目标架构开始引入了 cluster 级别。每个线程都有私有的 local memory。每个线程块（CTA）都有共享内存，对块内所有线程以及 cluster 内所有活跃块可见，生命周期与块相同。最后，所有线程都可以访问同一份 global memory。

所有线程还可以访问一些额外状态空间：constant、param、texture 和 surface。Constant 和 texture 内存只读；surface 内存可读可写。Global、constant、param、texture 和 surface 状态空间针对不同的内存用途进行了优化。例如，texture 内存提供不同的寻址模式，以及针对特定数据格式的数据过滤。注意 texture 和 surface 内存有缓存，且在同一次 kernel 调用中，缓存不会与 global memory 写和 surface memory 写保持一致；因此，如果某个地址在同一次 kernel 调用中已经通过 global 或 surface 写更新过，再对该地址做 texture fetch 或 surface read 会返回未定义数据。换句话说，只有当某个 texture 或 surface 内存位置由之前的 kernel 调用或内存复制更新过时，线程才能安全读取；如果它是由同一线程或同一次 kernel 调用中的其他线程更新过，则不能安全读取。

Global、constant 和 texture 状态空间在同一次应用的多次 kernel 启动之间保持不变。

Host 和 device 各自维护自己的 local memory，分别称为 host memory 和 device memory。Device memory 可以被 host 映射并读写；为了更高效的传输，也可以通过利用设备高性能 DMA 引擎的优化 API 调用从 host memory 复制。

![带 cluster 的内存层次结构](../../all_in_one/9.5/images/ch02/memory-hierarchy-with-clusters.png)

图 3　内存层次结构
