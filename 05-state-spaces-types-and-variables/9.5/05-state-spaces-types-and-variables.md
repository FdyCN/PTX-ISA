# Chapter 5. State Spaces, Types, and Variables

不同目标 GPU 可用的具体资源会有所不同，但资源种类在各平台之间是共通的。PTX 通过状态空间和数据类型对这些资源进行抽象。

## 5.1. State Spaces

状态空间是一块具有特定特征的存储区域。所有变量都位于某个状态空间中。状态空间的特征包括大小、可寻址性、访问速度、访问权限以及线程之间的共享级别。

PTX 定义的状态空间是并行编程和图形编程的产物。状态空间列表见表 6，状态空间属性见表 7。

![表 6：状态空间](../../all_in_one/9.5/images/ch05/table-5.1-state-spaces.png)

![表 7：状态空间属性](../../all_in_one/9.5/images/ch05/table-5.1-properties.png)

### 5.1.1. Register State Space

寄存器（`.reg` 状态空间）是快速的存储位置。寄存器数量有限，且因平台而异。超过限制时，寄存器变量会被 spill 到内存，导致性能变化。每种架构都有建议的最大寄存器使用量，详见 CUDA Programming Guide。

寄存器可以是有类型的（有符号整型、无符号整型、浮点、谓词），也可以是无类型的。寄存器大小受到限制：除 1-bit 的谓词寄存器外，标量寄存器宽度为 8、16、32、64 或 128 bit，向量寄存器宽度为 16、32、64 或 128 bit。8-bit 寄存器最常见的用途是配合 `ld`、`st`、`cvt` 指令，或作为向量元组的元素。

寄存器与其他状态空间的不同之处在于它们不是完全可寻址的，即不能引用寄存器的地址。编译使用应用程序二进制接口（ABI）时，寄存器变量被限制在函数作用域内，不能在模块作用域声明。编译包含模块作用域 `.reg` 变量的旧 PTX 代码（3.0 之前的 ISA 版本）时，编译器会静默禁用 ABI。寄存器可能具有多字 load/store 所需的对齐边界。

### 5.1.2. Special Register State Space

特殊寄存器（`.sreg`）状态空间保存预定义的、平台相关的寄存器，例如 grid、cluster、CTA、线程参数、时钟计数器和性能监视寄存器。所有特殊寄存器都是预定义的。

### 5.1.3. Constant State Space

常量（`.const`）状态空间是由 host 初始化的只读内存，用 `ld.const` 指令访问。常量内存大小受限，目前限制为 64 KB，用于存放静态大小的常量变量。此外还有 640 KB 常量内存，组织为十个独立的 64 KB 区域。驱动可以在这些区域中分配并初始化常量缓冲区，并把缓冲区指针作为内核函数参数传入。由于这十个区域不连续，驱动必须确保每个常量缓冲区完整落在某个 64 KB 区域内，不跨越区域边界。

静态大小的常量变量可以带可选的变量初始化器；没有显式初始化器的常量变量默认初始化为零。驱动分配的常量缓冲区由 host 初始化，其指针作为参数传给内核。把常量缓冲区指针作为内核参数传递的细节，见“Kernel Function Parameter Attributes”。

#### 5.1.3.1. Banked Constant State Space (deprecated)

早期 PTX 把常量内存暴露为一组 11 个 64 KB bank，变量声明和访问时都需要显式 bank 编号。

PTX ISA 2.2 之前，常量内存组织为固定大小的 bank：共 11 个 64 KB bank，用 `.const[bank]` 修饰符指定，`bank` 范围为 0 到 10；未指定 bank 时假定为 bank 0。

按照约定，bank 0 用于所有静态大小的常量变量，其余 bank 用于声明大小在编译期未知的不完整常量数组（类似 C 语言中的不完整数组）。例如：

```
.extern .const[2] .b32 const_buffer[];
```

会让 `const_buffer` 指向常量 bank 2 的起始位置，该指针随后可用于访问整个 64 KB 常量 bank。同一个 bank 中声明的多个不完整数组变量会互为别名，都指向指定常量 bank 的起始地址。要访问 bank 1 到 10 中的数据，load 指令的状态空间中必须给出 bank 编号。例如，bank 2 中的不完整数组这样访问：

```
.extern .const[2] .b32 const_buffer[];
ld.const[2].b32 %r1, [const_buffer+4]; // 读取第二个 word
```

PTX ISA 2.2 取消了显式 bank，并用内核参数属性取代了“驱动分配常量缓冲区的不完整数组表示”，允许把常量缓冲区指针作为内核参数传递。

### 5.1.4. Global State Space

全局（`.global`）状态空间是 context 中所有线程都能访问的内存，是不同 CTA、cluster 和 grid 中的线程相互通信的机制。使用 `ld.global`、`st.global`、`atom.global` 访问全局变量。

全局变量可以带可选的变量初始化器；没有显式初始化器的全局变量默认初始化为零。

### 5.1.5. Local State Space

局部（`.local`）状态空间是每个线程保存自己数据的私有内存，通常是带缓存的标准内存。其大小有限，因为必须按线程分配。使用 `ld.local`、`st.local` 访问局部变量。

编译使用 ABI 时，`.local` 状态空间变量必须在函数作用域内声明，并分配在栈上。在不支持栈的实现中，所有 local 内存变量存放在固定地址，不支持递归函数调用，`.local` 变量可以在模块作用域声明。编译包含模块作用域 `.local` 变量的旧 PTX 代码（3.0 之前的 ISA 版本）时，编译器会静默禁用 ABI。

### 5.1.6. Parameter State Space

参数（`.param`）状态空间用于：

1. 从 host 向内核传递输入参数；
2. 为内核执行期间调用的设备函数声明形式输入参数和返回参数；
3. 声明局部作用域的字节数组变量，作为函数调用实参，通常用于按值传递大型结构体。

内核函数参数与设备函数参数在访问和共享方式上不同：只读 vs 读写，按 kernel 共享 vs 按线程。注意 PTX ISA 1.x 只支持 `.param` 空间的内核函数参数，设备函数参数以前只能位于寄存器状态空间。PTX ISA 2.0 引入 `.param` 状态空间用于设备函数参数，并要求目标架构为 `sm_20` 或更高。

带 `.param` 状态空间的指令还可以指定 `::entry` 或 `::func` 子限定符，表示地址指向内核函数参数还是设备函数参数。如果未指定子限定符，默认值取决于具体指令：例如 `st.param` 等价于 `st.param::func`，而 `isspacep.param` 等价于 `isspacep.param::entry`。默认子限定符的细节见各指令描述。

注意：参数空间的位置与实现相关。例如某些实现中内核参数位于 global memory，此时参数空间与 global 空间之间没有访问保护。尽管内核参数空间的精确位置与实现相关，但内核参数空间窗口始终包含在 global 空间窗口内。类似地，函数参数会根据 ABI 的调用约定映射到参数传递寄存器和/或栈位置。因此 PTX 代码不应对 `.param` 空间变量的相对位置或顺序做任何假设。

#### 5.1.6.1. Kernel Function Parameters

每个内核函数定义都包含一个可选的参数列表。这些参数是 `.param` 状态空间中的可寻址只读变量。host 传给内核的值通过 `ld.param` 指令从这些参数变量读取。内核参数变量由 grid 中所有 cluster 的所有 CTA 共享。

内核参数的地址可以用 `mov` 指令移入寄存器，得到的地址位于 `.param` 状态空间，并通过 `ld.param` 访问。

例子：

```
.entry foo ( .param .b32 N, .param .align 8 .b8 buffer[64] )
{
 .reg .u32 %n;
 .reg .f64 %d;

 ld.param.u32 %n, [N];
 ld.param.f64 %d, [buffer];
 ...
```

例子：

```
.entry bar ( .param .b32 len )
{
 .reg .u32 %ptr, %n;

 mov.u32 %ptr, len;
 ld.param.u32 %n, [%ptr];
 ...
```

内核函数参数可以表示普通数据值，也可以保存指向 constant、global、local 或 shared 状态空间中对象的地址。对于指针，编译器和运行时需要知道哪些参数是指针，以及指向哪个状态空间。内核参数属性伪指令用于在 PTX 层提供这些信息，详见“Kernel Function Parameter Attributes”。

注意：当前实现不允许在“常量缓冲区指针作为内核参数传递”的程序中创建指向常量变量的通用指针（`cvta.const`）。

#### 5.1.6.2. Kernel Function Parameter Attributes

内核函数参数可以带可选的 `.ptr` 属性，表示该参数是指向内存的指针，并指出所指向内存的状态空间和对齐。`.ptr` 内核参数属性见“Kernel Parameter Attribute: .ptr”。

#### 5.1.6.3. Kernel Parameter Attribute: .ptr

`.ptr` 是内核参数对齐属性。

语法：

```
.param .type .ptr .space .align N varname
.param .type .ptr .align N varname

.space = { .const, .global, .local, .shared };
```

描述：

用于指定指针类型的内核参数所指向内存的状态空间，以及可选的对齐。对齐值 `N` 如果存在，必须是 2 的幂。如果未指定状态空间，则假定该指针是通用地址，指向 const、global、local 或 shared 内存之一。如果未指定对齐，则假定所指向内存按 4 字节边界对齐。为了可读性，可以去掉 `.ptr`、`.space`、`.align` 之间的空格。

注意事项：

1. PTX ISA 2.2 引入；
2. `.const` 空间的通用寻址支持在 PTX ISA 3.1 加入；
3. 支持所有目标架构。

例子：

```
.entry foo ( .param .u32 param1,
 .param .u32 .ptr.global.align 16 param2,
 .param .u32 .ptr.const.align 8 param3,
 .param .u32 .ptr.align 16 param4 // 通用地址指针
) { .. }
```

#### 5.1.6.4. Device Function Parameters

PTX ISA 2.0 把参数空间的使用扩展到设备函数参数。最常见的用途是按值传递无法放入 PTX 寄存器的对象，例如大于 8 字节的 C 结构体。此时使用参数空间中的字节数组：调用者通常声明一个局部作用域的 `.param` 字节数组变量，表示展平后的 C 结构体或联合体；该变量按值传给被调用者，被调用者声明一个大小和对齐都与实参相同的 `.param` 形式参数。

例子：

```
// 传递 struct { double d; int y; } 类型的对象
.func foo ( .reg .b32 N, .param .align 8 .b8 buffer[12] )
{
 .reg .f64 %d;
 .reg .s32 %y;

 ld.param.f64 %d, [buffer];
 ld.param.s32 %y, [buffer+8];
 ...
}

// 调用者代码片段
// struct { double d; int y; } mystruct; 被展平后传给 foo
 ...
 .reg .f64 dbl;
 .reg .s32 x;
 .param .align 8 .b8 mystruct;
 ...
 st.param.f64 [mystruct+0], dbl;
 st.param.s32 [mystruct+8], x;
 call foo, (4, mystruct);
 ...
```

函数输入参数可以用 `ld.param` 读取，返回参数可以用 `st.param` 写入；写入输入参数或读取返回参数是非法的。

除了按值传递结构体，当形参在被调用函数内取了地址时，也必须使用 `.param` 空间。在 PTX 中，函数输入参数的地址可以用 `mov` 指令移入寄存器。注意参数在必要时会被复制到栈上，因此地址位于 `.local` 状态空间，并通过 `ld.local`/`st.local` 访问。不能用 `mov` 获取局部作用域 `.param` 空间变量的地址。从 PTX ISA 6.0 开始，可以用 `mov` 获取设备函数返回参数的地址。

例子：

```
// 在 buffer 中传递最多八个浮点值
.func foo ( .param .b32 N, .param .b32 buffer[32] )
{
 .reg .u32 %n, %r;
 .reg .f32 %f;
 .reg .pred %p;

 ld.param.u32 %n, [N];
 mov.u32 %r, buffer; // 强制把 buffer 放到 .local 状态空间
Loop:
 setp.eq.u32 %p, %n, 0;
@%p bra Done;
 ld.local.f32 %f, [%r];
 ...
 add.u32 %r, %r, 4;
 sub.u32 %n, %n, 1;
 bra Loop;
Done:
 ...
}
```

### 5.1.7. Shared State Space

共享（`.shared`）状态空间是由执行中的 CTA 拥有、并可被 cluster 内所有 CTA 的线程访问的内存。shared memory 中的地址可以被 CTA cluster 中任意线程读写。

带 `.shared` 状态空间的指令可以指定 `::cta` 或 `::cluster` 子限定符，分别表示地址属于执行中 CTA 的 shared memory 窗口，还是属于 cluster 内任意 CTA 的 shared memory 窗口。`.shared::cta` 窗口中的地址也落在 `.shared::cluster` 窗口内。未指定子限定符时默认为 `::cta`，例如 `ld.shared` 等价于 `ld.shared::cta`。

`.shared` 状态空间中声明的变量指的是当前 CTA 中的内存地址。`mapa` 指令可以给出该变量在 cluster 内另一个 CTA 中对应变量的 `.shared::cluster` 地址。

shared memory 通常有一些针对共享访问的优化，例如广播（所有线程读同一地址）和顺序线程的顺序访问。静态分配的 shared memory 最大容量为每个 CTA 48 KB。`sm_90a` 等架构特定目标支持超过 48 KB 的静态 shared memory 容量，详见下表：

![不同架构的最大静态共享内存大小](../../all_in_one/9.5/images/ch05/table-5.1.7-max-smem.png)

### 5.1.8. Texture State Space (deprecated)

纹理（`.tex`）状态空间是通过 texture 指令访问的 global memory，由 context 中所有线程共享。texture memory 是只读且带缓存的，因此对 texture memory 的访问与对 texture image 的 global memory 写不一致（not coherent）。

GPU 硬件在单个 kernel 中有固定数量的 texture binding 可访问（通常为 128 个）。`.tex` 伪指令把命名的 texture memory 变量绑定到硬件 texture 标识符，标识符从 0 开始顺序分配。多个名字可以绑定到同一个物理 texture 标识符；超过物理资源上限会报错。texture 名字必须是 `.u32` 或 `.u64` 类型。物理 texture 资源按 kernel 粒度分配，`.tex` 变量必须定义在 global 作用域。

texture memory 是只读的，texture 的基地址假定按 16 字节边界对齐。

例子：

```
.tex .u32 tex_a; // 绑定到物理 texture 0
.tex .u32 tex_c, tex_d; // 都绑定到物理 texture 1
.tex .u32 tex_d; // 绑定到物理 texture 2
.tex .u32 tex_f; // 绑定到物理 texture 3
```

注意：显式在 texture 状态空间声明变量已弃用，程序应改用 `.texref` 类型的变量引用 texture memory。`.tex` 伪指令仅为向后兼容保留；在 `.tex` 状态空间声明的变量等价于 `.global` 状态空间中的模块作用域 `.texref` 变量。

例如旧 PTX 中的：

```
.tex .u32 tex_a;
```

等价于：

```
.global .texref tex_a;
```

`.texref` 类型和 texture 指令中的用法，见“Texture Sampler and Surface Types”和“Texture Instructions”。

## 5.2. Types

### 5.2.1. Fundamental Types

PTX 中的基本类型反映目标架构原生支持的数据类型。基本类型同时指定基础类型和大小。寄存器变量始终是基本类型，指令也作用于这些类型。变量定义和指令类型使用相同的类型-大小说明符，因此名称有意保持简短。表 8 列出每种基础类型对应的基本类型说明符。

![表 8：基本类型说明符](../../all_in_one/9.5/images/ch05/table-5.2.1-fundamental-types.png)

大多数指令有一个或多个类型说明符，用于完整指定指令行为。操作数的类型和大小会与指令类型做兼容性检查。两个基本类型如果基础类型相同且大小相同，则兼容。有符号和无符号整型如果大小相同，则兼容。bit-size 类型与任何大小相同的基本类型兼容。

原则上，除谓词外的所有变量都可以只用 bit-size 类型声明；但有类型的变量能提升程序可读性，并支持更好的操作数类型检查。

### 5.2.2. Restricted Use of Sub-Word Sizes

`.u8`、`.s8`、`.b8` 指令类型只能用于 `ld`、`st`、`add`、`sub`、`min`、`max`、`neg`、`cvt` 指令。`.f16` 浮点类型可用于半精度浮点指令和 texture fetch 指令；`.f16x2` 浮点类型只能用于半精度浮点算术指令和 texture fetch 指令。

为方便起见，`ld`、`st`、`cvt` 允许源/目标数据操作数比指令类型宽度更宽，从而可以用常规宽度寄存器加载、存储和转换窄值。例如，8-bit 或 16-bit 值在被加载、存储或转换为其他类型/大小时，可以直接放在 32-bit 或 64-bit 寄存器中。

### 5.2.3. Alternate Floating-Point Data Formats

PTX 支持的基本浮点类型具有隐含的位表示，指出用于存储指数和尾数的位数。例如 `.f16` 表示 5 bit 指数和 10 bit 尾数。除了基本类型所假定的浮点表示外，PTX 还支持以下备选浮点数据格式。

**bf16 数据格式：** 16-bit 浮点格式，8 bit 指数、7 bit 尾数。包含 bf16 数据的寄存器变量必须声明为 `.b16` 类型。

**e4m3 数据格式：** 8-bit 浮点格式，4 bit 指数、3 bit 尾数。e4m3 编码不支持 infinity，NaN 值只限于 `0x7f` 和 `0xff`。包含 e4m3 值的寄存器变量必须用 bit-size 类型声明。

**e5m2 数据格式：** 8-bit 浮点格式，5 bit 指数、2 bit 尾数。包含 e5m2 值的寄存器变量必须用 bit-size 类型声明。

**tf32 数据格式：** 矩阵 multiply-and-accumulate 指令支持的特殊 32-bit 浮点格式，范围与 `.f32` 相同，精度降低（至少 10 bit）。tf32 的内部布局由实现定义。PTX 支持从单精度 `.f32` 转换到 tf32 格式。包含 tf32 数据的寄存器变量必须声明为 `.b32` 类型。

**e2m1 数据格式：** 4-bit 浮点格式，2 bit 指数、1 bit 尾数。e2m1 编码不支持 infinity 和 NaN。e2m1 值必须以 `e2m1x2` 的 packed 格式使用。包含两个 e2m1 值的寄存器变量必须声明为 `.b8` 类型。

**e2m3 数据格式：** 6-bit 浮点格式，2 bit 指数、3 bit 尾数。e2m3 编码不支持 infinity 和 NaN。e2m3 值必须以 `e2m3x2` 的 packed 格式使用。包含两个 e2m3 值的寄存器变量必须声明为 `.b16` 类型，其中每个 `.b8` 元素包含 6-bit 浮点值和 2 个补零的 MSB。

**e3m2 数据格式：** 6-bit 浮点格式，3 bit 指数、2 bit 尾数。e3m2 编码不支持 infinity 和 NaN。e3m2 值必须以 `e3m2x2` 的 packed 格式使用。包含两个 e3m2 值的寄存器变量必须声明为 `.b16` 类型，其中每个 `.b8` 元素包含 6-bit 浮点值和 2 个补零的 MSB。

**ue8m0 数据格式：** 8-bit 无符号浮点格式，8 bit 指数、0 bit 尾数。ue8m0 编码不支持 infinity，NaN 值只限于 `0xff`。ue8m0 值必须以 `ue8m0x2` 的 packed 格式使用。包含两个 ue8m0 值的寄存器变量必须声明为 `.b16` 类型。

**ue4m3 数据格式：** 7-bit 无符号浮点格式，4 bit 指数、3 bit 尾数。ue4m3 编码不支持 infinity，NaN 值只限于 `0x7f`。包含单个 ue4m3 值的寄存器变量必须声明为 `.b8` 类型，MSB 补零。

**ue5m3 数据格式：** 8-bit 无符号浮点格式，5 bit 指数、3 bit 尾数。ue5m3 编码不支持 infinity，NaN 值只限于 `0xff`。包含单个 ue5m3 值的寄存器变量必须声明为 `.b8` 类型。

备选数据格式不能作为基本类型使用，只能由特定指令作为源或目标格式支持。

### 5.2.4. Fixed-point Data format

PTX 支持以下定点数据格式：

**s2f6 数据格式：** 8-bit 有符号二进制补码整数，包含 2 个符号整数位和 6 个小数位，形式为 `xx.xxxxxx`。s2f6 编码不支持 infinity 和 NaN。

```
s2f6 值 = s8 值 * 2^(-6)
正数最大表示 = 01.111111 = 127 * 2^(-6) = 1.984375
负数最大表示 = 10.000000 = -128 * 2^(-6) = -2.0
```

### 5.2.5. Packed Data Types

某些 PTX 指令并行处理两组或多组输入，并产生两组或多组输出。这类指令可以使用 packed 格式存储的数据。PTX 支持把两个或四个相同标量数据类型的值打包到一个更大的值中，这个 packed 值被视为 packed 数据类型。本节介绍 PTX 支持的 packed 数据类型。

#### 5.2.5.1. Packed Floating Point Data Types

PTX 支持多种 packed 浮点数据类型。其中只有 `.f16x2` 可以作为基本类型；其他类型不能作为基本类型，只能作为特定指令的指令类型。使用这类非基本类型的指令时，操作数数据变量必须是适当大小的 bit 类型。例如，指令类型为 `.bf16x2` 时，所有操作数变量都必须是 `.b32` 类型。表 9 描述 PTX 中各种 packed 浮点数据类型。

![表 9：packed 浮点指令类型的操作数类型](../../all_in_one/9.5/images/ch05/table-5.2.5-packed-fp.png)

#### 5.2.5.2. Packed Integer Data Types

PTX 支持四种 packed 整型数据类型：`.u16x2`、`.s16x2`、`.u8x4`、`.s8x4`。`.u16x2`、`.s16x2` 由两个 `.u16` 或 `.s16` 值组成；`.u8x4`、`.s8x4` 由四个 `.u8` 或 `.s8` 值组成。包含这些数据的寄存器变量必须声明为 `.b32` 类型。Packed 整型不能作为基本类型，只能作为特定指令的指令类型。

#### 5.2.5.3. Packed Fixed-Point Data Types

PTX 支持 `.s2f6x2` packed 定点数据类型，由两个 `.s2f6` packed 定点值组成。包含 `.s2f6x2` 值的寄存器变量必须声明为 `.b16` 类型。Packed 定点类型不能作为基本类型，只能作为指令类型。

## 5.3. Texture Sampler and Surface Types

PTX 包含用于定义 texture、sampler 和 surface 描述符变量的内建 opaque 类型。这些类型具有类似结构体的命名字段，但布局、字段顺序、基地址和整体大小的信息都对 PTX 程序隐藏，因此称为 opaque。这些 opaque 类型的使用范围限于：

- 在 global（模块）作用域和 kernel 入口参数列表中定义变量；
- 用逗号分隔的静态赋值表达式对模块作用域变量的命名成员做静态初始化；
- 通过 texture/surface load/store 指令（`tex`、`suld`、`sust`、`sured`）引用 texture、sampler 或 surface；
- 通过 query 指令（`txq`、`suq`）读取命名成员的值；
- 用 `mov` 创建指向 opaque 变量的指针，例如 `mov.u64 reg, opaque_var;`。得到的指针可以存入内存、从内存加载、作为参数传给函数，并由 texture/surface load、store、query 指令解引用；但该指针不能当作普通地址使用，即用 `ld`/`st` 访问或做指针算术，结果未定义；
- opaque 变量不能出现在初始化器中，例如不能用它初始化指向 opaque 变量的指针。

注意：使用指向 opaque 变量的指针对 texture/surface 做间接访问，从 PTX ISA 3.1 开始支持，要求目标为 `sm_20` 或更高；texture 的间接访问只在 unified texture mode 中支持（见下文）。

三个内建类型是 `.texref`、`.samplerref`、`.surfref`。PTX 有两种 texture/sampler 工作模式：

- unified mode：通过单个 `.texref` 句柄访问 texture 和 sampler 信息；
- independent mode：texture 和 sampler 信息各有自己的句柄，可以分别定义，并在使用点组合。independent mode 中，`.texref` 类型里描述 sampler 属性的字段被忽略，因为这些属性由 `.samplerref` 变量定义。

表 10 和表 11 列出 unified/independent texture mode 下各类型的命名成员。这些成员及其值与 texture HW class 中定义的方法和值、以及 API 暴露的值有精确映射。

![表 10：unified texture mode 下的 opaque 类型字段](../../all_in_one/9.5/images/ch05/table-5.3-opaque-unified.png)

### 5.3.1. Texture and Surface Properties

`width`、`height`、`depth` 字段指定 texture 或 surface 在每个维度上的元素个数。

`channel_data_type` 和 `channel_order` 字段用对应源语言 API 的枚举类型指定 texture/surface 的通道数据类型和通道顺序。PTX 当前支持的 OpenCL 枚举类型见“Channel Data Type and Channel Order Fields”。

### 5.3.2. Sampler Properties

`normalized_coords` 字段表示 texture/surface 使用 `[0.0, 1.0)` 范围的归一化坐标，还是使用 `[0, N)` 范围的未归一化坐标。未指定时，默认值由运行时系统根据源语言设置。

`filter_mode` 字段指定 texture read 返回的值如何根据输入 texture 坐标计算。

`addr_mode_{0,1,2}` 字段定义每个维度上的寻址模式，决定越界坐标如何处理。

这些属性的细节见 CUDA C++ Programming Guide。

![表 11：independent texture mode 下的 opaque 类型字段](../../all_in_one/9.5/images/ch05/table-5.3-opaque-independent.png)

independent texture mode 中，sampler 属性由独立的 `.samplerref` 变量承载，`.texref` 变量中的这些字段被禁用。independent mode 还提供额外的 sampler 属性 `force_unnormalized_coords`。

`force_unnormalized_coords` 是 `.samplerref` 变量的属性，允许 sampler 覆盖 texture header 的 `normalized_coords` 属性。该字段只在 independent mode 中定义：为 True 时覆盖 texture header 设置，使用未归一化坐标；为 False 时使用 texture header 设置。

`force_unnormalized_coords` 用于编译 OpenCL。OpenCL 中归一化坐标属性由 sampler header 承载；编译 OpenCL 到 PTX 时，texture header 总是初始化为 `normalized_coords = True`，而 OpenCL sampler 的 normalized_coords 标志（取反）映射到 PTX 层 `force_unnormalized_coords`。

这些类型的变量可以在模块作用域或 kernel 入口参数列表中声明。模块作用域中必须位于 `.global` 状态空间；作为 kernel 参数时声明在 `.param` 状态空间。

例子：

```
.global .texref my_texture_name;
.global .samplerref my_sampler_name;
.global .surfref my_surface_name;
```

模块作用域声明时，可以用一组静态表达式给命名成员赋值来初始化：

```
.global .texref tex1;
.global .samplerref tsamp1 = { addr_mode_0 = clamp_to_border,
 filter_mode = nearest
 };
```

### 5.3.3. Channel Data Type and Channel Order Fields

`channel_data_type` 和 `channel_order` 字段具有对应源语言 API 的枚举类型。目前 OpenCL 是唯一定义这些字段的源语言。表 12 和表 13 给出 OpenCL 1.0 定义的 channel data type 和 channel order 枚举值。

![表 12：OpenCL 1.0 channel data type 定义](../../all_in_one/9.5/images/ch05/table-5.3.3-opencl-channel-type.png)

![表 13：OpenCL 1.0 channel order 定义](../../all_in_one/9.5/images/ch05/table-5.3.3-opencl-channel-order.png)

## 5.4. Variables

在 PTX 中，变量声明同时描述变量的类型和状态空间。除基本类型外，PTX 还支持向量、数组等简单聚合对象的类型。

### 5.4.1. Variable Declarations

所有数据存储都通过变量声明指定。每个变量必须位于上一节列出的某个状态空间中。

变量声明指定变量所在空间、类型和大小、名字、可选数组大小、可选初始化器，以及可选的固定地址。谓词变量只能在寄存器状态空间声明。

例子：

```
.global .u32 loc;
.reg .s32 i;
.const .f32 bias[] = {-1.0, 1.0};
.global .u8 bg[4] = {0, 0, 0, 0};
.reg .v4 .f32 accel;
.reg .pred p, q, r;
```

### 5.4.2. Vectors

PTX 支持有限长度的向量类型。任意非谓词基本类型的长度 2 或 4 向量，可以通过在类型前加 `.v2` 或 `.v4` 声明。向量必须基于基本类型，并且可以位于寄存器空间。向量长度不能超过 128 bit，例如不允许 `.v4 .f64`。三元素向量可以用 `.v4` 向量表示，第四个元素用于填充；三维 grid、texture 等场景常用这种方式。

例子：

```
.global .v4 .f32 V; // 长度 4 的 float 向量
.shared .v2 .u16 uv; // 长度 2 的 unsigned int 向量
.global .v4 .b8 v; // 长度 4 的 byte 向量
```

默认情况下，向量变量按其整体大小（向量长度乘以基础类型大小）的倍数对齐，以满足 vector load/store 指令要求地址按访问大小对齐。

### 5.4.3. Array Declarations

数组声明用于让程序员预留空间。声明数组时，变量名后跟与 C 固定大小数组类似的维度声明，每个维度的大小是常量表达式。

例子：

```
.local .u16 kernel[19][19];
.shared .u8 mailbox[128];
```

数组大小指定保留多少个元素。上面的 `kernel` 保留 19*19 = 361 个 halfword，共 722 字节。

带初始化器声明时，数组的第一维可以省略；第一维大小由初始化器中的元素个数决定。

例子：

```
.global .u32 index[] = { 0, 1, 2, 3, 4, 5, 6, 7 };
.global .s32 offset[][2] = { {-1, 0}, {0, -1}, {1, 0}, {0, 1} };
```

`index` 有 8 个元素，`offset` 是 4x2 数组。

### 5.4.4. Initializers

已声明的变量可以用类似 C/C++ 的语法指定初始值：变量名后跟等号和初始值。标量取单个值，向量和数组取花括号内的嵌套值列表，嵌套层数与声明的维度匹配。

与 C 一样，数组初始化器可以是不完整的，即初始化元素个数可以少于对应数组维度的范围，剩余数组位置初始化为该数组类型的默认值。

例子：

```
.const .f32 vals[8] = { 0.33, 0.25, 0.125 };
.global .s32 x[3][2] = { {1,2}, {3} };
```

等价于：

```
.const .f32 vals[8] = { 0.33, 0.25, 0.125, 0.0, 0.0, 0.0, 0.0, 0.0 };
.global .s32 x[3][2] = { {1,2}, {3,0}, {0,0} };
```

目前只支持 constant 和 global 状态空间的变量初始化。没有显式初始化器的 constant/global 变量默认初始化为零。外部变量声明中不允许初始化器。

初始化器中出现的变量名表示变量地址，可用于静态初始化指向变量的指针。初始化器也可以包含 `var+offset` 表达式，其中 `offset` 是加到 `var` 地址上的字节偏移。初始化器中只能使用 `.global` 或 `.const` 状态空间的变量。默认情况下，得到的地址是变量所在状态空间中的偏移（与用 `mov` 取变量地址时相同）。PTX 提供 `generic()` 运算符，用于为初始化器中的变量创建通用地址。

从 PTX ISA 7.1 开始提供 `mask()` 运算符，其中 `mask` 是整数常量。`mask()` 运算符中只允许整数常量表达式和表示变量地址的符号表达式。`mask()` 从初始化器表达式提取 `n` 个连续 bit，并把这些 bit 插入初始化变量的最低位。`n` 和提取起始位置由整数常量 `mask` 指定。PTX ISA 7.1 只支持从变量地址的字节边界开始提取一个字节；PTX ISA 7.3 支持在 `mask()` 中使用整数常量表达式。`mask` 支持的取值为：`0xFF`、`0xFF00`、`0XFF0000`、`0xFF000000`、`0xFF00000000`、`0xFF0000000000`、`0xFF000000000000`、`0xFF00000000000000`。

例子：

```
.const .u32 foo = 42;
.global .u32 bar[] = { 2, 3, 5 };
.global .u32 p1 = foo; // foo 在 .const 空间中的偏移
.global .u32 p2 = generic(foo); // foo 的通用地址

// 指向 bar 元素的通用地址指针数组
.global .u32 parr[] = { generic(bar), generic(bar)+4,
generic(bar)+8 };

// mask() 示例从略
.global .u8 addr[] = {0xff(foo), 0xff00(foo), 0xff0000(foo), ...};

.global .u8 addr2[] = {0xff(foo+4), 0xff00(foo+4), 0xff0000(foo+4),...}

.global .u8 addr3[] = {0xff(generic(foo)), 0xff00(generic(foo)),...}

.global .u8 addr4[] = {0xff(generic(foo)+4), 0xff00(generic(foo)+4),...}

// 使用整数常量表达式的 mask() 运算符
.global .u8 addr5[] = { 0xFF(1000 + 546), 0xFF00(131187), ...};
```

注意：PTX 3.1 重新定义了初始化器中 global 变量的默认寻址方式，从通用地址改为 global 状态空间中的偏移。旧 PTX 代码被视为对初始化器中使用的每个 global 变量隐含了 `generic()` 运算符。PTX 3.1 代码应在初始化器中显式写出 `generic()`，或在运行时用 `cvta.global` 形成通用地址，或使用 `ld.global` 从非通用地址加载。

初始化器中出现的设备函数名表示函数第一条指令的地址，可用于初始化间接调用用的函数指针表。从 PTX ISA 3.1 开始，内核函数名也可以作为初始化器，用于初始化 kernel 函数指针表，配合 CUDA Dynamic Parallelism 从 GPU 启动内核。细节见 CUDA Dynamic Parallelism Programming Guide。标签不能用于初始化器。

保存变量或函数地址的变量应使用 `.u8`、`.u32` 或 `.u64` 类型；`.u8` 只允许在使用 `mask()` 运算符时使用。除 `.f16`、`.f16x2`、`.pred` 外，所有类型都允许初始化器。

例子：

```
.global .s32 n = 10;
.global .f32 blur_kernel[][3]
 = {{.05,.1,.05},{.1,.4,.1},{.05,.1,.05}};

.global .u32 foo[] = { 2, 3, 5, 7, 9, 11 };
.global .u64 ptr = generic(foo); // foo[0] 的通用地址
.global .u64 ptr = generic(foo)+8; // foo[2] 的通用地址
```

### 5.4.5. Alignment

所有可寻址变量的存储字节对齐都可以在变量声明中指定。对齐用可选的 `.align byte-count` 说明符指定，紧跟在状态空间说明符之后。变量会对齐到 `byte-count` 的整数倍地址；`byte-count` 必须是 2 的幂。对数组而言，对齐指定整个数组起始地址的对齐，而不是单个元素的对齐。

标量和数组变量的默认对齐是基础类型大小的倍数；向量变量的默认对齐是向量整体大小的倍数。

例子：

```
 // 在 4 字节对齐地址分配数组，元素为 byte
.const .align 4 .b8 bar[8] = {0,0,0,0,2,0,0,0};
```

注意：所有访问内存的 PTX 指令都要求地址按访问大小的倍数对齐。内存指令的访问大小是内存中访问的总字节数，例如 `ld.v4.b32` 是 16 字节，`atom.f16x2` 是 4 字节。

### 5.4.6. Parameterized Variable Names

由于 PTX 支持虚拟寄存器，编译器前端经常会生成大量寄存器名。PTX 不必显式声明每个名字，而支持用“公共前缀 + 整数后缀”的语法创建一组变量。例如程序使用 100 个 `.b32` 变量 `%r0`、`%r1`、…、`%r99`，可以这样声明：

```
.reg .b32 %r<100>; // 声明 %r0, %r1, ..., %r99
```

这种简写语法可用于任意基本类型和任意状态空间，也可以在前面加对齐说明符。数组变量不能用这种方式声明，也不允许初始化器。

### 5.4.7. Variable Attributes

变量可以带可选的 `.attribute` 伪指令，用于指定变量的特殊属性。关键字 `.attribute` 后跟括号中的属性说明，多个属性用逗号分隔。`.attribute` 伪指令见“Variable and Function Attribute Directive: .attribute”。

### 5.4.8. Variable and Function Attribute Directive: .attribute

`.attribute` 用于指定变量或函数的特殊属性。支持以下属性。

**`.managed`**：指定变量分配在统一虚拟内存环境中的某个位置，host 和系统中的其他设备可以直接引用该变量。该属性只能用于 `.global` 状态空间的变量，详见 CUDA UVM-Lite Programming Guide。

**`.unified`**：指定函数在 host 和系统中其他设备上具有相同的内存地址。整数常量 `uuid1`、`uuid2` 分别指定与函数或变量关联的唯一标识符的高 64 位和低 64 位。该属性只能用于设备函数或 `.global` 状态空间的变量。带 `.unified` 属性的变量是只读的，加载时必须在 `ld` 指令的地址操作数上指定 `.unified` 限定符，否则行为未定义。

PTX ISA 注意事项：

- PTX ISA 4.0 引入；
- 函数属性支持在 PTX ISA 8.0 引入。

目标 ISA 注意事项：

- `.managed` 要求 `sm_30` 或更高；
- `.unified` 要求 `sm_90` 或更高。

例子：

```
.global .attribute(.managed) .s32 g;
.global .attribute(.managed) .u64 x;

.global .attribute(.unified(19,95)) .f32 f;

.func .attribute(.unified(0xAB, 0xCD)) bar() { ... }
```

## 5.5. Tensors

Tensor 是内存中的多维矩阵结构。Tensor 由以下属性定义：

- 维度数；
- 每个维度的大小；
- 单个元素类型；
- 每个维度上的 tensor stride。

PTX 支持对 tensor 数据执行操作的指令，包括：

- 在 global memory 和 shared memory 之间复制数据；
- 用源 tensor 数据归约目标 tensor 数据。

Tensor 数据可以由各种 `wmma.mma`、`mma`、`wgmma.mma_async` 指令操作。PTX tensor 指令把 global memory 中的 tensor 数据视为多维结构，把 shared memory 中的数据视为线性数据。

### 5.5.1. Tensor Dimension, size and format

Tensor 可以是 1D、2D、3D、4D 或 5D。每个维度有一个大小，表示该维度上的元素个数。元素类型可以是：

- bit-size 类型：`.b32`、`.b64`；
- sub-byte 类型：`.b4x16`、`.b4x16_p64`、`.b6x16_p32`、`.b6p2x16`；
- 整型：`.u8`、`.u16`、`.u32`、`.s32`、`.u64`、`.s64`；
- 浮点和备选浮点：`.f16`、`.bf16`、`.tf32`、`.f32`、`.f64`（按 round-to-nearest-even）。

Tensor 可以在每个维度末尾带 padding，为后续维度的数据提供对齐。Tensor stride 用于指定每个维度上的 padding 量。

#### 5.5.1.1. Sub-byte Types

##### 5.5.1.1.1. Padding and alignment of the sub-byte types

Sub-byte 类型预期在 global memory 中连续 packed；tensor copy 指令会通过追加空白区域来扩展它们，如下所示。

**`.b4x16` 类型：** 不涉及 padding，64-bit 容器中 packed 的 16 个 `.b4` 元素在 shared memory 和 global memory 之间原样复制。

**`.b4x16_p64` 类型：** 从 global memory 复制 16 个连续的 4-bit 数据到 shared memory，并追加 64-bit padding，如图 5 所示。

![图 5：.b4x16_p64 布局](../../all_in_one/9.5/images/ch05/tensor-dimension-size-format-sub-bytes-padding-align-b4-16-p64.png)

追加的 padding 区域未初始化。

**`.b6x16_p32` 类型：** 从 global memory 复制 16 个 6-bit 数据到 shared memory，并追加 32-bit padding，如图 6 所示。

![图 6：.b6x16_p32 布局](../../all_in_one/9.5/images/ch05/tensor-dimension-size-format-sub-bytes-padding-align-b6-16-p32.png)

追加的 padding 区域未初始化。

**`.b6p2x16` 类型：** 16 个元素每个在 LSB 包含 6-bit 数据、在 MSB 包含 2-bit padding；从 shared memory 复制到 global memory 时丢弃 2-bit padding，把 6-bit 数据连续 packing，如图 7 所示。

![图 7：.b6p2x16 布局](../../all_in_one/9.5/images/ch05/tensor-dimension-size-format-sub-bytes-padding-align-b6-p2-16.png)

对于 `.b6x16_p32` 和 `.b4x16_p64`，追加的 padding 区域未初始化。

`.b6x16_p32` 和 `.b6p2x16` 在 descriptor 中共享同一个编码值（15），因为这两种类型适用于不同的 tensor copy 操作方向：

![sub-byte 类型的合法 copy 方向](../../all_in_one/9.5/images/ch05/table-5.5.1-sub-byte-types.png)

### 5.5.2. Tensor Access Modes

Tensor 数据有两种访问模式：

- **Tiled mode：** 源多维 tensor 布局在目标端保持不变；
- **Im2col mode：** 源 tensor 的 Bounding Box 内元素在目标端重排为列。细节见后文。

### 5.5.3. Tiled Mode

本节介绍 tiled mode 下 tensor 和 tensor 访问的工作方式。

#### 5.5.3.1. Bounding Box

Tensor 可以按称为 Bounding Box 的块访问。Bounding Box 的维度数与所访问的 tensor 相同。每个 Bounding Box 的大小必须是 16 字节的倍数，Bounding Box 的地址也必须按 16 字节对齐。

Bounding Box 有以下访问属性：

- Bounding Box 各维度大小；
- 越界访问模式；
- traversal stride。

PTX tensor 指令中指定的 tensor 坐标给出 Bounding Box 的起始偏移。Bounding Box 起始偏移与其余 Bounding Box 信息一起决定要访问的元素。

#### 5.5.3.2. Traversal-Stride

Bounding Box 沿某一维度遍历 tensor 时，traversal stride 指定要跳过的元素数。如果不需要跳跃，必须指定默认值 1。

第 0 维的 traversal stride 可以用于 Interleave 布局；非 interleave 布局中，第 0 维的 traversal stride 必须始终为 1。

图 8 展示 tensor、tensor size、tensor stride、Bounding Box size 和 traversal stride 的关系。

![图 8：tiled mode 的 bounding box、tensor size 与 traversal stride](../../all_in_one/9.5/images/ch05/tensor-tiled-mode-bounding-box-example.png)

#### 5.5.3.3. Out of Boundary Access

PTX tensor 操作可以检测并处理 Bounding Box 在任意维度越过 tensor 边界的情况。有两种模式：

- **Zero fill mode：** Bounding Box 中落在 tensor 边界外的元素置为 0；
- **OOB-NaN fill mode：** Bounding Box 中落在 tensor 边界外的元素置为特殊 NaN，称为 OOB-NaN。

图 9 给出越界访问的例子。

![图 9：越界访问](../../all_in_one/9.5/images/ch05/tensor-oob-access.png)

如果 TMA 操作执行越界访问，且 tensor-map 对象的 allocation class（见 `tensormap.replace`）为 large，但内存范围 `[global_addr, global_addr + CU_DEVICE_ATTRIBUTE_TENSOR_MAP_LARGE_ALLOC_MIN_SIZE)` 不可访问，则行为未定义。要访问这类 tensor，程序必须确保 allocation class 设置为 small。Tensor Allocation Class 和 `CU_DEVICE_ATTRIBUTE_TENSOR_MAP_LARGE_ALLOC_MIN_SIZE` 的细节见 CUDA Programming Guide。

#### 5.5.3.4. .tile::scatter4 and .tile::gather4 modes

这些模式与 tiled mode 类似，但只作用于 2D tensor 数据。`.tile::scatter4` 和 `.tile::gather4` 用于访问 tensor 数据中多个不连续的行：`.tile::scatter4` 把单个 2D 源 tensor 分成目标 2D tensor 的四行；`.tile::gather4` 把源 2D tensor 的四行合并为单个 2D 目标 tensor。

这些模式作用于四行，因此指令接受：

- 第 0 维上的四个 tensor 坐标；
- 第 1 维上的一个 tensor 坐标。

`.tile::scatter4` 和 `.tile::gather4` 不支持 interleave 布局。tile mode 的其他约束和规则同样适用。

##### 5.5.3.4.1. Bounding Box

对 `.tile::scatter4` 和 `.tile::gather4`，四个请求坐标会在 tensor 空间中形成四个 Bounding Box。图 10 给出起始坐标为 `(1, 2)`、`(1, 5)`、`(1, 0)`、`(1, 9)` 的例子。第 0 维的 Bounding Box 大小表示行长；第 1 维的 Bounding Box 大小必须为 1。

![图 10：tile::scatter4/tile::gather4 的 bounding box 示例](../../all_in_one/9.5/images/ch05/tiled-scatter4-gather4-bounding-box.png)

### 5.5.4. im2col mode

im2col 模式支持 3D、4D、5D tensor。该模式把 tensor 数据视为一批图像，具有以下属性：

- `N`：batch 中的图像数；
- `D`、`H`、`W`：3D 图像的深度、高度和宽度；
- `C`：每个图像元素的通道数。

这些属性与 3D、4D、5D tensor 的对应关系如下：

![表：im2col 维度对应关系](../../all_in_one/9.5/images/ch05/table-5.5.4-im2col-dims.png)

#### 5.5.4.1. Bounding Box

im2col 模式中，Bounding Box 定义在 DHW 空间中；其他维度上的边界由 Pixels-per-Column 和 Channels-per-Pixel 参数指定。Bounding Box 的维度数比 tensor 维度数少 2。

im2col 模式的元素访问由以下属性描述：

- Bounding-Box Lower-Corner；
- Bounding-Box Upper-Corner；
- Pixels-per-Column；
- Channels-per-Pixel。

Lower-Corner 和 Upper-Corner 指定 Bounding Box 在 DHW 空间中相对的两个角：Lower-Corner 是坐标最小的角，Upper-Corner 是坐标最大的角。两个角都是 16-bit 有符号值，其范围随维度变化，如下表：

![表：im2col 各维度的 corner 范围](../../all_in_one/9.5/images/ch05/table-5.5.4.1-corner-sizes.png)

图 11 和图 12 给出 Upper-Corner 与 Lower-Corner 的例子。

![图 11：im2col bounding box 示例 1](../../all_in_one/9.5/images/ch05/tensor-im2col-mode-bounding-box1.png)

![图 12：im2col bounding box 示例 2](../../all_in_one/9.5/images/ch05/tensor-im2col-mode-bounding-box2.png)

Upper-Corner/Lower-Corner 只指定边界，不指定要访问的元素数。Pixels-per-Column 指定 NDHW 空间中要访问的元素数；Channels-per-Pixel 指定沿 C 维度访问的元素数。

PTX tensor 指令中的 tensor 坐标在不同维度上行为不同：

- 沿 N、C 维度：指定该维度上的起始偏移，类似 tiled mode；
- 沿 DHW 维度：指定卷积 filter 在 tensor 空间中的基址位置。filter 的角位置必须位于 Bounding Box 内。

im2col 模式中，PTX tensor 指令指定的 im2col offset 会加到 filter 基址坐标上，决定从 tensor 空间中的哪个起始位置访问元素。im2col offset 的大小随维度变化，合法范围如下：

![表：im2col offset 范围](../../all_in_one/9.5/images/ch05/table-5.5.4.1-im2col-offsets.png)

下面是几个 im2col 访问例子。

例子 1（图 13）：

```
Tensor Size[0] = 64
Tensor Size[1] = 9
Tensor Size[2] = 14
Tensor Size[3] = 64
Pixels-per-Column = 64
channels-per-pixel = 8
Bounding-Box Lower-Corner W = -1
Bounding-Box Lower-Corner H = -1
Bounding-Box Upper-Corner W = -1
Bounding-Box Upper-Corner H = -1

tensor coordinates = (7, 7, 4, 0)
im2col offsets : (0, 0)
```

![图 13：im2col 示例 1](../../all_in_one/9.5/images/ch05/tensor-im2col-mode-example1.png)

例子 2（图 14）：

```
Tensor Size[0] = 64
Tensor Size[1] = 9
Tensor Size[2] = 14
Tensor Size[3] = 64
Pixels-per-Column = 64
channels-per-pixel = 8
Bounding-Box Lower-Corner W = 0
Bounding-Box Lower-Corner H = 0
Bounding-Box Upper-Corner W = -2
Bounding-Box Upper-Corner H = -2

tensor coordinates = (7, 7, 4, 0)
im2col offsets: (2, 2)
```

![图 14：im2col 示例 2](../../all_in_one/9.5/images/ch05/tensor-im2col-mode-example2.png)

#### 5.5.4.2. Traversal Stride

im2col 模式中，traversal stride 不像 tiled mode 那样影响访问的元素（像素）总数；访问总数由 Pixels-per-Column 决定。沿 D、H、W 维度遍历的元素数按对应维度的 traversal stride 跳跃。

图 15 给出带 traversal stride 的访问例子：

```
Tensor Size[0] = 64
Tensor Size[1] = 8
Tensor Size[2] = 14
Tensor Size[3] = 64
Traversal Stride = 2
Pixels-per-Column = 32
channels-per-pixel = 16
Bounding-Box Lower-Corner W = -1
Bounding-Box Lower-Corner H = -1
Bounding-Box Upper-Corner W = -1
Bounding-Box Upper-Corner H = -1
Tensor coordinates in the instruction = (7, 7, 5, 0)
Im2col offsets in the instruction : (1, 1)
```

![图 15：im2col traversal stride 示例](../../all_in_one/9.5/images/ch05/tensor-im2col-mode-example3.png)

#### 5.5.4.3. Out of Boundary Access

im2col 模式中，当 Pixels-per-Column 指定的 NDHW 空间请求像素数超过图像 batch 中可用像素数时，会执行越界访问。与 tiled mode 类似，根据 Fill-Mode 执行 zero fill 或 OOB-NaN fill。

### 5.5.5. im2col::w, im2col_no_offs::w and im2col::w::128 modes

这些模式与 im2col 模式类似，但限制为只沿 W 维度访问元素，同时保持 H、D 维度不变。im2col 模式的所有约束和规则同样适用。

注意：这些模式要求合法的 Swizzling Mode，即 swizzling mode 不能设置为：(i) no swizzle；(ii) 128-byte swizzle mode with 32-byte atomicity with 8-byte flip。

`im2col::w::128` 模式访问的元素数固定为 128。`im2col::w` 和 `im2col_no_offs::w` 模式访问的元素数取决于 TensorMap 中的 Pixels-per-Column 字段。

#### 5.5.5.1. Bounding Box

这些模式中，Bounding Box 在 D、H 维度的大小为 1。PTX 指令中 tensor 坐标的 D、H 维度指定 Bounding Box 在 tensor 空间中的位置；`Bounding-Box Lower-Corner-W` 和 `Bounding-Box Upper-Corner-W` 指定 Bounding Box 在 W 维度上相对的两个角。PTX 指令中 tensor 坐标的 W 维度指定 Bounding Box 中要访问的第一个元素的位置。

`im2col::w` 模式加载的像素数，以及 `im2col_no_offs::w` 模式存储或归约的像素数，由 TensorMap 中的 Pixels-per-Column 指定。`im2col::w::128` 模式加载的像素数始终为 128，因此该模式忽略 Pixels-per-Column。

图 16 给出 `im2col::w` 和 `im2col::w::128` 模式的例子。

![图 16：im2col::w 与 im2col::w::128 模式示例](../../all_in_one/9.5/images/ch05/tensor-im2col-w-w128-modes-example.png)

第一个元素只能落在 W 维度上 Bounding Box 之外，且只能位于 Bounding Box 左侧。图 17 给出例子。

![图 17：第一个元素位于 Bounding Box 外](../../all_in_one/9.5/images/ch05/tensor-im2col-w-w128-modes-example2.png)

对于 `im2col_no_offs::w` 模式，由于 tensor 数据要存储或归约到 global memory，Bounding Box 必须始终位于 tensor 边界内。也就是说，`Lower-Corner-W` 必须为非负，`Upper-Corner-W` 必须为非正。该模式中，tensor 坐标为负值自然会导致非法越界访问，并引发运行时错误。

另外注意：一旦检测到越界访问，后续像素操作就不会执行，即使已操作的像素总数仍小于 TensorMap 中指定的 Pixels-per-Column。图 18 给出 `im2col_no_offs::w` 模式的例子。

![图 18：im2col_no_offs::w 模式示例](../../all_in_one/9.5/images/ch05/tensor-w-no-offs-mode-example.png)

#### 5.5.5.2. Traversal Stride

与 im2col 模式类似，区别在于只有沿 W 维度遍历的元素数按 TensorMap 中指定的 traversal stride 跳跃。

#### 5.5.5.3. wHalo

`im2col::w` 模式中，PTX 指令的 `wHalo` 参数指定图像末尾要加载多少个 filter halo 元素。

`im2col::w::128` 模式中，halo 元素在 Bounding Box 沿 W 维度每 32 个元素之后加载；PTX 指令的 `wHalo` 参数指定每 32 个元素之后加载多少个 halo 元素。

注意：`im2col_no_offs::w` 模式不允许显式指定 `wHalo`，该值始终默认为 0。

下面是 `.im2col::w` 模式的访问例子：

```
Tensor Size [0] = 128
Tensor Size [1] = 9
Tensor Size [2] = 7
Tensor Size [3] = 64
Pixels-per-column = 128
Channels-per-pixel = 64
Bounding Box Lower Corner W = 0
Bounding Box Upper Corner W = 0

Tensor Coordinates in the instruction = (7, 2, 3, 0)
wHalo in the instruction = 2 (as 3x3 convolution filter is used)
```

使用上述参数的 tensor copy 操作加载 128 个像素和 2 个 halo 像素，如图 19 所示。

![图 19：im2col::w 模式的 tensor copy 示例](../../all_in_one/9.5/images/ch05/tensor-im2col-w-w128-modes-example3.png)

如图 19 所示，halo 像素总是加载到 shared memory 中主行像素的旁边。

下面是 `.im2col::w::128` 模式的访问例子：

```
Tensor Size [0] = 128
Tensor Size [1] = 9
Tensor Size [2] = 7
Tensor Size [3] = 64
Channels-per-pixel = 64
Bounding Box Lower Corner W = 0
Bounding Box Upper Corner W = 0

Tensor Coordinates in the instruction = (7, 2, 3, 0)
wHalo in the instruction = 2 (as 3x3 convolution filter is used)
```

使用上述参数的 tensor copy 操作加载 128 个元素，每 32 个元素之后加载 `wHalo` 个元素，如图 20 所示。

![图 20：im2col::w::128 模式的 tensor copy 示例](../../all_in_one/9.5/images/ch05/tensor-im2col-w-w128-modes-example4.png)

#### 5.5.5.4. wOffset

卷积计算中，沿 W 维度的相同元素会在卷积 filter 覆盖范围内的不同位置重复使用。根据像素被使用的次数，像素可能被加载到不同的 shared memory 缓冲区，每个缓冲区可以由单独的 tensor copy 操作加载。

tensor copy 和 prefetch 指令中的 `wOffset` 参数为每个缓冲区调整源像素位置。缓冲区在 W 维度上的确切位置用以下公式调整：

```
Bounding Box Lower Corner W += wOffset
Bounding Box Upper Corner W += wOffset
W += wOffset
```

注意：`im2col_no_offs::w` 模式不允许显式指定 `wOffset`，该值始终默认为 0。

下面是使用不同 `wHalo`、`wOffset` 值向多个缓冲区做 tensor copy 的例子。

例子 1：

```
Tensor Size [0] = 128
Tensor Size [1] = 9
Tensor Size [2] = 67
Tensor Size [3] = 64
Pixels-per-Column = 128
Channels-per-pixel = 64
Bounding Box Lower Corner W = -1
Bounding Box Upper Corner W = 0
Traversal Stride = 2

Tensor Coordinates in the instruction = (7, 2, -1, 0)

Shared memory buffer 1:
 wHalo = 1
 wOffset = 0

Shared memory buffer 2:
 wHalo = 0
 wOffset = 1
```

![图 21：例子 1 的 buffer 1 tensor copy](../../all_in_one/9.5/images/ch05/tensor-im2col-w-w128-modes-example5.png)

![图 22：例子 1 的 buffer 2 tensor copy](../../all_in_one/9.5/images/ch05/tensor-im2col-w-w128-modes-example6.png)

例子 2：

```
Tensor Size [0] = 128
Tensor Size [1] = 7
Tensor Size [2] = 7
Tensor Size [3] = 64
Pixels-per-Column = 128
Channels-per-pixel = 64
Bounding Box Lower Corner W = -1
Bounding Box Upper Corner W = -1
Traversal Stride = 3

Tensor Coordinates in the instruction = (7, 2, -1, 0)

Shared memory buffer 1:
 wHalo = 0
 wOffset = 0

Shared memory buffer 2:
 wHalo = 0
 wOffset = 1

Shared memory buffer 3:
 wHalo = 0
 wOffset = 2
```

![图 23：例子 2 的 buffer 1 tensor copy](../../all_in_one/9.5/images/ch05/tensor-im2col-w-w128-modes-example7.png)

![图 24：例子 2 的 buffer 2 tensor copy](../../all_in_one/9.5/images/ch05/tensor-im2col-w-w128-modes-example8.png)

![图 25：例子 2 的 buffer 3 tensor copy](../../all_in_one/9.5/images/ch05/tensor-im2col-w-w128-modes-example9.png)

### 5.5.6. Interleave layout

Tensor 可以 interleave，支持以下 interleave 布局：

- No interleave（NDHWC）；
- 8 byte interleave（NC/8DHWC8）：假设每个 channel 2 字节，C8 在内存中使用 16 字节；
- 16 byte interleave（NC/16HWC16）：假设每个 channel 4 字节，C16 在内存中使用 32 字节。

C 信息按 slice 组织，连续的 C 元素按 16 字节或 32 字节分组。如果 channel 总数不是每个 slice 的 channel 数的倍数，最后一个 slice 必须用零填充，使其成为完整的 16B 或 32B slice。

Interleave 布局只支持 3D、4D、5D tensor；`.im2col::w` 和 `.im2col::w::128` 模式不支持 interleave 布局。

### 5.5.7. Swizzling Modes

出于访问性能考虑，shared memory 中的数据布局可以与 global memory 不同。下面介绍各种 swizzling mode。

**No swizzle mode：** 不做 swizzling，目标数据布局与源数据布局完全相同。

![no swizzle 模式](../../all_in_one/9.5/images/ch05/table-5.5.7-no-swizzle.png)

**32 byte swizzle mode：** 下表给出目标数据布局的模式。表中每个元素（编号单元格）为 16 字节，起始地址按 256 字节对齐。

![32 byte swizzle 模式](../../all_in_one/9.5/images/ch05/table-5.5.7-32b-pattern.png)

图 26 给出 32 byte swizzle mode 的一个例子：`NC/(32B)HWC(32B)` tensor，维度为 `1x2x10x10xC16`，最内层维度包含 16 个 channel 的 slice，每个 channel 2 字节。

![图 26：32-byte swizzle mode 示例](../../all_in_one/9.5/images/ch05/tensor-32B-swizzle.png)

图 27 展示 tensor 的两个 fragment：一个对应 `C/(32B) = 0`，另一个对应 `C/(32B) = 1`。

![图 27：32-byte swizzle mode fragments](../../all_in_one/9.5/images/ch05/tensor-32B-swizzle-frag.png)

图 28 展示经过 32 byte swizzling 后的目标数据布局。

![图 28：32-byte swizzle mode 目标布局](../../all_in_one/9.5/images/ch05/tensor-32B-swizzle-dst.png)

**64 byte swizzle mode：** 下表给出目标数据布局的模式。表中每个元素（编号单元格）为 16 字节，起始地址按 512 字节对齐。

![64 byte swizzle 模式](../../all_in_one/9.5/images/ch05/table-5.5.7-64b-pattern.png)

图 29 给出 64 byte swizzle mode 的一个例子：`NHWC` tensor，维度为 `1x10x10x64`，每个 channel 2 字节，共 32 个 channel。

![图 29：64-byte swizzle mode 示例](../../all_in_one/9.5/images/ch05/tensor-64B-swizzle.png)

每个彩色单元格表示 8 个 channel。图 30 展示源数据布局。

![图 30：64-byte swizzle mode 源布局](../../all_in_one/9.5/images/ch05/tensor-64B-swizzle-src.png)

图 31 展示经过 64 byte swizzling 后的目标数据布局。

![图 31：64-byte swizzle mode 目标布局](../../all_in_one/9.5/images/ch05/tensor-64B-swizzle-dst.png)

**96 byte swizzle mode：** 下表给出目标数据布局的 swizzling 模式。表中每个元素（编号单元格）为 16 字节。

![96 byte swizzle 模式](../../all_in_one/9.5/images/ch05/table-5.5.7-96b-pattern.png)

图 32 给出 global memory 中的数据布局及其在 shared memory 中 swizzled 后的布局示例。每个元素（彩色单元格）为 16 字节，起始地址按 256 字节对齐。

![图 32：96-byte swizzle mode 示例](../../all_in_one/9.5/images/ch05/tensor-96B-swizzle.png)

**128 byte swizzle mode：** 128-byte swizzling 支持以下子模式。

**16-byte atomicity sub-mode：** 该子模式在 swizzling 时保持 16 字节数据不变。下表给出目标数据布局的模式。表中每个元素（编号单元格）为 16 字节，起始地址按 1024 字节对齐。

![128 byte swizzle 16-byte atomicity 模式](../../all_in_one/9.5/images/ch05/table-5.5.7-128b-16b-pattern.png)

图 33 给出 128 byte swizzle mode 的一个例子：`NHWC` tensor，维度为 `1x10x10x64`，每个 channel 2 字节，共 64 个 channel。

![图 33：128-byte swizzle mode 示例](../../all_in_one/9.5/images/ch05/tensor-128B-swizzle.png)

每个彩色单元格表示 8 个 channel。图 34 展示源数据布局。

![图 34：128-byte swizzle mode 源布局](../../all_in_one/9.5/images/ch05/tensor-128B-swizzle-src.png)

图 35 展示经过 128 byte swizzling 后的目标数据布局。

![图 35：128-byte swizzle mode 目标布局](../../all_in_one/9.5/images/ch05/tensor-128B-swizzle-dst.png)

**32-byte atomicity sub-mode：** 该子模式在 swizzling 时保持 32 字节数据不变。下表给出目标数据布局的 swizzling 模式。表中每个元素（编号单元格）为 16 字节。

![128 byte swizzle 32-byte atomicity 模式](../../all_in_one/9.5/images/ch05/table-5.5.7-128b-32b-pattern.png)

该子模式要求 shared memory 按 32 字节对齐。图 36 给出 global memory 数据布局及其在 shared memory 中 swizzled 后的布局示例。每个元素（彩色单元格）为 16 字节。

![图 36：128-byte swizzle 32-byte atomicity 示例](../../all_in_one/9.5/images/ch05/tensor-128B-swizzle-32B-atom.png)

**32-byte atomicity with 8-byte flip sub-mode：** 该子模式的 swizzling 模式与 32-byte atomicity sub-mode 类似，区别是在每隔一条 shared memory line 的 16 字节数据内部，相邻的 8 字节发生翻转。注意该模式只在 `cp.async.bulk.tensor` 的 copy 方向为 `.shared::cluster.global` 或 `.shared::cta.global` 时合法。

![128 byte swizzle 32-byte atomicity + 8-byte flip 模式](../../all_in_one/9.5/images/ch05/table-5.5.7-128b-32b-8b-flip-pattern.png)

图 37 给出 global memory 数据布局及其在 shared memory 中 swizzled 后的布局示例。每个元素（彩色单元格）为 16 字节；图中把每个 16 字节彩色单元格画成两个 8 字节子元素，以显示翻转。

![图 37：128-byte swizzle 32-byte atomicity + 8-byte flip 示例](../../all_in_one/9.5/images/ch05/tensor-128B-swizzle-32B-atom-8B-flip.png)

**64-byte atomicity sub-mode：** 该子模式在 swizzling 时保持 64 字节数据不变。该子模式要求 shared memory 按 64 字节对齐。图 38 给出 global memory 数据布局及其在 shared memory 中 swizzled 后的布局示例。每个元素（彩色单元格）为 16 字节。

![图 38：128-byte swizzle 64-byte atomicity 示例](../../all_in_one/9.5/images/ch05/tensor-128B-swizzle-64B-atom.png)

表 14 列出 swizzle-atomicity 与 swizzling-mode 的合法组合。

![表 14：swizzle-atomicity 与 swizzling-mode 的合法组合](../../all_in_one/9.5/images/ch05/table-5.5.7-valid-combinations.png)

当目标 shared memory 地址 `dstMem` 位于以下边界时，swizzle base offset 的值为 0：

![swizzle base offset 的边界](../../all_in_one/9.5/images/ch05/table-5.5.7-base-offset-boundary.png)

否则，swizzle base offset 为非零值，用以下公式计算：

![swizzle base offset 公式](../../all_in_one/9.5/images/ch05/table-5.5.7-base-offset-formula.png)

### 5.5.8. Tensor-map

Tensor-map 是一个 128 字节的 opaque 对象，位于 `.const` 空间、`.param`（内核函数参数）空间或 `.global` 空间，用于描述 tensor 属性以及前几节所述 tensor 数据的访问属性。
