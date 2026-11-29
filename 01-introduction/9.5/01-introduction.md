# Chapter 1. Introduction

本文档描述 PTX：一种低层并行线程执行虚拟机和指令集架构（ISA）。PTX 把 GPU 暴露为数据并行计算设备。

## 1.1. Scalable Data-Parallel Computing using GPUs

在实时、高清 3D 图形需求的推动下，可编程 GPU 已经发展成高度并行、多线程、多核的处理器，具有强大的计算能力和很高的内存带宽。GPU 特别适合处理可以表达为数据并行计算的问题：同一程序在大量数据元素上并行执行，且具有较高的算术强度，即算术操作与内存操作之比。由于同一程序会针对每个数据元素执行，因此对复杂流控的要求较低；又由于程序在大量数据元素上执行且算术强度高，内存访问延迟可以用计算而不是大数据缓存来隐藏。

数据并行处理把数据元素映射到并行处理线程。许多处理大数据集的应用都可以用数据并行编程模型加速计算。在 3D 渲染中，大量像素和顶点被映射到并行线程；类似地，图像和媒体处理应用，例如渲染图像后处理、视频编解码、图像缩放、立体视觉和模式识别，也可以把图像块和像素映射到并行线程。事实上，图像渲染和处理之外的许多算法也能从数据并行处理中受益，从通用信号处理、物理仿真到计算金融和计算生物学。

PTX 定义了一套用于通用并行线程执行的虚拟机和 ISA。PTX 程序在安装时被翻译为目标硬件的指令集。PTX 到 GPU 的翻译器和驱动使 NVIDIA GPU 可以作为可编程并行计算机使用。

## 1.2. Goals of PTX

PTX 为通用并行编程提供稳定的编程模型和指令集，并针对支持 NVIDIA Tesla 架构所定义计算特性的 NVIDIA GPU 进行效率设计。CUDA、C/C++ 等高级语言编译器生成 PTX 指令，这些指令会被优化并翻译为目标架构的原生指令。

PTX 的目标包括：

- 提供跨越多个 GPU 代际的稳定 ISA；
- 使编译后应用的性能达到与原生 GPU 性能相当的水平；
- 为 C/C++ 和其他编译器提供与机器无关的 ISA；
- 为应用和中间件开发者提供代码分发用的 ISA；
- 为把 PTX 映射到具体目标机器的优化代码生成器和翻译器提供通用的源码级 ISA；
- 便于手工编写库、性能内核和体系结构测试；
- 提供可扩展的编程模型，覆盖从单个 GPU 单元到大量并行单元的规模。

## 1.3. PTX ISA Version 9.5

PTX ISA 9.5 引入以下新特性：

- `sin`、`cos` 指令支持 `.2pi` 限定符；
- `tensormap.replace` 和 `tensormap.query.alloc_class_large` 指令支持 `.alloc_class` 限定符；
- 新增 `trace.mark` 指令和 `.metadata_section` 伪指令；
- 新增 `fabric.submit.commit_group` 和 `fabric.wait.sync_restrict::read` 指令；`fabric.wait.sync_restrict::reads` 已弃用；
- 新增 `cp.async.bulk.wait_group.sync_restrict::proxy::async` 指令；
- 新增 `fence.alias.sync_restrict::read.release.sys` 指令；
- 新增特殊寄存器 `%locality_domain_id` 和 `%locality_domain_supplemental_sm`。

## 1.4. Document Structure

本文档按以下章节组织：

- 编程模型：介绍编程模型；
- PTX 机器模型：概述 PTX 虚拟机模型；
- 语法：描述 PTX 语言的基本语法；
- 状态空间、类型和变量：描述状态空间、类型和变量声明；
- 指令操作数：描述指令操作数；
- 抽象 ABI：描述函数与调用语法、调用约定，以及 PTX 对应用程序二进制接口（ABI）抽象的支撑；
- 指令集：描述指令集；
- 特殊寄存器：列出特殊寄存器；
- 伪指令：列出 PTX 支持的汇编伪指令；
- 发行说明：提供 PTX ISA 2.x 及以后版本的发行说明。

## References

- 754-2008 IEEE Standard for Floating-Point Arithmetic. ISBN 978-0-7381-5752-8, 2008. <http://ieeexplore.ieee.org/servlet/opac?punumber=4610933>
- The OpenCL Specification, Version 1.1, Document Revision 44, June 1, 2011. <http://www.khronos.org/registry/cl/specs/opencl-1.1.pdf>
- CUDA Programming Guide. <https://docs.nvidia.com/cuda/cuda-programming-guide/index.html>
- CUDA Dynamic Parallelism Programming Guide. <https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/dynamic-parallelism.html>
- CUDA Atomicity Requirements. <https://nvidia.github.io/cccl/libcudacxx/extended_api/memory_model.html#atomicity>
- PTX Writers Guide to Interoperability. <https://docs.nvidia.com/cuda/ptx-writers-guide-to-interoperability/index.html>
