# Chapter 8. Memory Consistency Model
在多线程执行的过程中，因为不同的两个线程，他们各自的两个操作可能并没有按照顺序进行。在这种时候可能就会导致内存上的一些问题。内存一致性模型则可以更好的约束这些潜在的问题。

## 8.1.  Scope and applicability of the model
在此模型下指定的约束适用于任何PTX ISA版本，运行在`sm_70`或更高的架构上。

内存一致性模型，不适用与`texture`（包括`ld.global.nc`）和`surface`内存的访问。

### 8.1.1.  Limitations on atomicity at system scope
当与主机CPU通信时，具有系统作用域的64位强操作可能不会在某些系统上原子地执行。

原子操作的保证性在这里不多展开。CUDA Programming Guide里面有详细说明

## 8.2.  Memory operations
PTX内存模型中的基本存储单元是1个字节。PTX程序可用的每个状态空间都是内存中连续字节的序列。并且每个字节的地址都是唯一的。

内存一致性模型规范使用术语“address”或“memory address”来表示虚拟地址，使用术语“memory location”来表示物理内存位置。

### 8.2.1.  Overlap
当两端内存段存在交集是，称之为Overlap，当两个内存指令指定的虚拟地址相同但物理内存存在交集时，二者也是Overlap的。

### 8.2.2.  Aliases
如果两个不同的虚拟地址映射到相同的物理内存位置，则称它们为别名。

### 8.2.3.  Vector Data-types
内存一致性模型将在物理地址上执行的操作与**标量数据**类型联系起来，这些数据类型的最大大小和对齐方式为64-bit。

向量数据类型的内存操作被建模为一组标量数据的等效内存操作，以未知的顺序在向量中的元素上进行。(我理解如果时v4.u8这种加法，位置顺序是指具体先计算那哪一个u8是未知的，通常我们也并不关心)

### 8.2.4.  Packed Data-types
Packed数据如`.fp16x2`，访问的是物理内存上连续的两个`fp16`数据。其内存操作指令也是等效为一组标量的指令，以未知的顺序在packed data上进行。

### 8.2.5.  Initialization
内存值的初始化，如果没有任何显式的赋值操作，那么字节会被初始化为未知但不变的值。（随机值但一定是所有字节都是一样的随机值）

## 8.3.  State spaces
在内存一致性模型中定义的关系独立于状态空间。

例如，PTX指令`ld.relax .shared.sys`的同步效果与`ld.relax .shared.cluster`的同步效果相同。因为非同一cluster之内的线程不能执行访问同一shared内存位置的操作。

## 8.4.  Operation types
操作类型大致可以分为下表所示的一些类：

![Table17](../../all_in_one/7.8/images/table17.png)

## 8.5.  Scope
每一条**强操作**都必须表明作用域，这些作用域有：

![Table18](../../all_in_one/7.8/images/table18.png)

需要注意的是`warp`并不是作用域，`CTA`则是内存一致性模型中的拥有最小线程集合的作用域。


## 8.6.  Proxies
内存代理是应用于内存访问方法的抽象标签。当两个内存操作使用不同的内存访问方法时，它们被称为不同的代理。

在Table17中定义的内存操作使用通用的内存访问方法，即通用代理。其他操作，如`texture`和`surfasce`都使用不同的内存访问方法，也不同于通用方法。

需要使用`proxy fence`来同步不同代理之间的内存操作。尽管虚拟别名使用通用的内存访问方法，但由于使用不同的虚拟地址就像使用不同的代理一样，因此它们需要一个`proxy fence`来维护内存顺序。

## 8.7.  Morally strong operations
满足如下所有条件的两条操作，我们说他们互为**morally strong operations**:

1. 操作按程序顺序相关(即，它们都由相同的线程执行)，或者每个操作都是强操作，并指定包含线程的作用域执行另一个操作。
2. 两个操作都通过同一个代理执行。
3. 如果两者都是内存操作，那么它们完全重叠(overlap completely)。

### 8.7.1.  Conflict and Data-races
当两个内存重叠的操作至少有一个是写的时候，我们称之为`conflict`。

如果两个存在`conflict`的内存操作在因果顺序上不相关，且它们不是`morally strong`，则它们被称为`data-races`。

### 8.7.2.  Limitations on Mixed-size Data-races
在完全overlap情况下出现的`data-race`称之为`uniform-size data-race`，在不完全overlap的情况下称之为`mixed-size data-race`。

如果PTX程序包含一个或多个`mixed-size data-race`，则内存一致性模型中的公理不适用。但对于`uniform-size data-race`是适用的。

注意原子操作能够保证在任何情况下都可以保证执行无误。

## 8.8.  Release and Acquire Patterns
一些指令序列会产生参与内存同步的模式。`release`使得来自当前线程t的先前操作对来自其他线程的某些操作可见。`acquire`模式使来自其他线程的一些操作对当前线程t的后续操作可见。

在内存位置M上的`release`包含如下一些操作：
1. 在M上的`release`操作：
```
st.release [M]; 
atom.acq_rel [M];
```
2. 一个`release`操作之后紧跟着一个`strong write`(见上文Table17):
```
st.release [M]; 
st.relaxed [M];
```
3. 一个内存栅栏操作之后紧跟着一个`strong write`操作：
```
fence; 
st.relaxed [M];
```

任何由`release`模式建立的内存同步只影响在该模式中按程序顺序发生的**第一个指令操作**之前的操作。

在内存位置M上的`acquire`包含如下一些操作：
1. 在M上的`acquire`操作：
```
ld.acquire [M];
atom.acq_rel [M];
```
2. 一个`acquire`操作之后紧跟着一个`strong write`(见上文Table17):
```
ld.relaxed [M]; 
ld.acquire [M];
```
3. 一个`strong read`指令后紧跟这内存栅栏操作：
```
ld.relaxed [M]; 
fence;
```
由`acquire`模式建立的任何内存同步，只影响该模式中按程序顺序发生的**最后一条指令操作**之后的操作。

## 8.9.  Ordering of memory operations
内存一致性模型定义了通信顺序、因果顺序、程序顺序之间不允许存在的矛盾。

### 8.9.1.  Program Order
Program order是一个传递关系，在线程执行的操作上形成一个总顺序，但不关联来自不同线程的操作。

### 8.9.2.  Observation Order
Observation order通过可选的原子read-modify-write操作序列将写操作W与读操作R联系起来。

当出现如下两种情况之一是，Observation order中的写操作W会**先于**读操作R：
1. R和W是`morally strong`并且R 读取由W写入的值；
2. 对于一些原子操作Z，在Observation order中W先于Z并且Z先于R。

### 8.9.3.  Fence-SC Order
Fence-SC order是一个非循环的部分顺序，在运行时确定，与每一对`morally strong fence.sc`操作相关。

### 8.9.4.  Memory synchronization
同步操作实在运行时不同的线程之间进行的操作。这种同步操作在线程之间建立了因果关系(Causality order)

不同线程之间的同步操作包括如下几种：
1. 一个`fence.sc`操作X与一个`fence.sc`操作Y同步，且在Fence-SC order中X位于Y之前；
2. `bar{.cta}.sync`或`bar{.cta}.red`或`bar{.cta}.arrive`与`bar{.cta}.red`或`bar{.cta}.sync`在同一个barrier上进行同步；
3. 一个`barrier.cluster.arrive`与`barrier.cluster.wait`进行同步；
4. release模式的X与acquire模式的Y同步，如果X中的写操作按照Observation Order先于Y中的读操作，并且X中的第一个操作和Y中的最后一个操作是`morally strong`。

一些同步操作也可以通过相关的CUDA API来实现，如：cuda stream的同步等。

### 8.9.5.  Causality Order
不想翻译这一部分了，后面如果有新体会再翻译吧，因果关系可以直接按照字面理解，就是两条操作之间如果存在依赖，那就存在因果关系。

### 8.9.6.  Coherence Order
存在一种部分传递顺序，将重叠写操作联系起来，在运行时确定，称为一致性顺序(Coherence Order)。

当两个写操作是`morally strong`或者他们存在因果关系时，他们是满足一致性顺序的。

但当两个写操作存在`data-race`的时候，他们不满足一致性顺序。

### 8.9.7.  Communication Order
通信顺序是在运行时确定的**非传递顺序**，它将写操作与其他overlapping的内存操作联系起来。

## 8.10.  Axioms

### 8.10.1.  Coherence
"If a write W precedes an overlapping write W’ in causality order, then W must precede W’ in
coherence order." (公理就不用翻译了)

### 8.10.2.  Fence-SC
"Fence-SC order cannot contradict causality order. For a pair of morally strong fence.sc
operations F1 and F2, if F1 precedes F2 in causality order, then F1 must precede F2 in FenceSC order."
(也就是如果两个操作存在因果关系，那么他们一定符合Fence-SC order)

### 8.10.3.  Atomicity
关于原子性，直接看下图所示的对比，就可以略知一二。

![fig5](../../all_in_one/7.8/images/fig5.png)

### 8.10.4.  No Thin Air
没太理解这部分，上个图先：

![fig6](../../all_in_one/7.8/images/fig6.png)

文档中有一句话说的是：" Only the values x == 0 and y == 0 are allowed to satisfy this cycle."

### 8.10.5.  Sequential Consistency Per Location 
直接上图，可能更直观：

![fig7](../../all_in_one/7.8/images/fig7.png)

上图的意思我理解就是，无论T2执行顺序再T1前还是T1之后，T2中R2读取的值始终与R1是保持一致的。

### 8.10.6.  Causality
通信顺序中的关系不能与因果顺序相矛盾。

对应的描述暂时不翻译了，只能意会不能言传：

![fig8](../../all_in_one/7.8/images/fig8.png)

![fig9](../../all_in_one/7.8/images/fig9.png)

![fig10](../../all_in_one/7.8/images/fig10.png)

