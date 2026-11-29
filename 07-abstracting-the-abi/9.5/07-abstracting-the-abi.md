# Chapter 7. Abstracting the ABI

PTX 不直接暴露具体调用约定、栈布局和应用程序二进制接口（ABI）的细节，而是提供一层略高的抽象，并支持多种 ABI 实现。本章介绍 PTX 中用于隐藏 ABI 的特性，包括函数定义、函数调用、参数传递和栈内存分配（`alloca`）的语法。

生成符合 CUDA 架构 ABI 的 PTX 的细节，参见 PTX Writers Guide to Interoperability。

## 7.1. Function Declarations and Definitions

在 PTX 中，函数用 `.func` 伪指令声明和定义。函数声明指定可选的返回参数列表、函数名和可选的输入参数列表，它们共同构成函数的接口或原型。函数定义同时指定接口和函数体。函数必须先声明或定义，然后才能被调用。

最简单的函数没有参数和返回值，在 PTX 中表示为：

```
.func foo
{
 ...
 ret;
}

 ...
 call foo;
 ...
```

这里，执行 `call` 指令会把控制转移到 `foo`，并隐式保存返回地址。`foo` 内执行 `ret` 会把控制转移到 `call` 之后的下一条指令。

标量和向量基本类型的输入/返回参数可以简单地用寄存器变量表示。调用时，实参可以是寄存器变量或常量，返回值可以直接放入寄存器变量。调用点的实参和返回变量必须与被调用函数对应形参的类型和大小匹配。

例子：

```
.func (.reg .u32 %res) inc_ptr ( .reg .u32 %ptr, .reg .u32 %inc )
{
 add.u32 %res, %ptr, %inc;
 ret;
}

 ...
 call (%r1), inc_ptr, (%r1,4);
 ...
```

使用 ABI 时，`.reg` 状态空间参数的大小必须至少为 32-bit。源语言中的 subword 标量对象应提升为 32-bit 寄存器，或使用下面介绍的 `.param` 状态空间字节数组。

C 结构体、联合体等对象在 PTX 中会被展平为寄存器或字节数组，并用 `.param` 空间内存表示。例如，下面这个按值传给函数的 C 结构体：

```
struct {
 double dbl;
 char c[4];
};
```

在 PTX 中会被展平为字节数组。由于内存访问必须按访问大小的倍数对齐，这个例子中的结构体会变成 12 字节数组，按 8 字节对齐，以便对 `.f64` 字段的访问是对齐的。`.param` 状态空间用于按值传递该结构体：

```
.func (.reg .s32 out) bar (.reg .s32 x, .param .align 8 .b8 y[12])
{
 .reg .f64 f1;
 .reg .b32 c1, c2, c3, c4;
 ...
 ld.param.f64 f1, [y+0];
 ld.param.b8 c1, [y+8];
 ld.param.b8 c2, [y+9];
 ld.param.b8 c3, [y+10];
 ld.param.b8 c4, [y+11];
 ...
 ... // 使用 x、f1、c1、c2、c3、c4 计算
}

{
 .param .b8 .align 8 py[12];
 ...
 st.param.b64 [py+ 0], %rd;
 st.param.b8 [py+ 8], %rc1;
 st.param.b8 [py+ 9], %rc2;
 st.param.b8 [py+10], %rc1;
 st.param.b8 [py+11], %rc2;
 // 标量实参在 .reg 空间，字节数组在 .param 空间
 call (%out), bar, (%x, py);
 ...
```

这个例子中，`.param` 空间变量有两种用法：第一，函数定义 `bar` 中的 `.param` 变量 `y` 表示形参；第二，调用函数体内声明的 `.param` 变量 `py` 用于构造要传给 `bar` 的结构体。

可以这样理解设备函数中 `.param` 状态空间的用途：

- 对调用者：`.param` 用于设置要传给被调用函数的值，和/或接收被调用函数的返回值。通常用 `.param` 字节数组把按值传递的结构体字段收集在一起；
- 对被调用者：`.param` 用于接收参数值，和/或把返回值传回调用者。

参数传递有以下限制。

对调用者：

- 实参可以是 `.param` 变量、`.reg` 变量或常量；
- 如果形参是 `.param` 空间的字节数组，实参也必须是类型、大小和对齐匹配的 `.param` 空间字节数组；`.param` 实参必须在调用者的局部作用域内声明；
- 如果形参是 `.param` 空间的基本类型标量或向量变量，对应实参可以是类型和大小匹配的 `.param` 或 `.reg` 空间变量，或用形参类型可表示的常量；
- 如果形参在 `.reg` 空间，对应实参可以是类型和大小匹配的 `.param` 或 `.reg` 空间变量，或用形参类型可表示的常量；
- 如果形参在 `.reg` 空间，寄存器必须至少 32-bit。

用于传递实参的所有 `st.param` 指令必须紧接在对应 `call` 指令之前，用于收集返回值的 `ld.param` 指令必须紧接在 `call` 之后，且中间不能改变控制流。用于参数传递的 `st.param`/`ld.param` 不能被谓词化。这样可以支持编译器优化，并确保 `.param` 变量不会在调用者栈帧中占用 ABI 所需之外的额外空间。`.param` 变量只是在调用点建立一种映射：把可能位于多个位置的数据（例如调用者正在操作的、位于寄存器和内存中的结构体）映射为可以传给被调用函数或作为返回值的东西。

对被调用者：

- 输入和返回参数可以是 `.param` 变量或 `.reg` 变量；
- `.param` 内存中的参数必须按 1、2、4、8 或 16 字节的倍数对齐；
- `.reg` 状态空间中的参数必须至少 32-bit；
- `.reg` 状态空间可以用于接收和返回基本类型标量和向量值；在非 ABI 模式编译时，也包括 subword 大小的对象。支持 `.reg` 状态空间是出于向后兼容。

注意：选择 `.reg` 还是 `.param` 状态空间传递参数，并不影响参数最终是通过物理寄存器还是栈传递。参数到物理寄存器和栈位置的映射取决于 ABI 定义以及参数的顺序、大小和对齐。

### 7.1.1. Changes from PTX ISA Version 1.x

PTX ISA 1.x 中，形参只能位于 `.reg` 状态空间，且不支持数组参数。C 结构体等对象会被展平，并用多个寄存器传递或返回。PTX ISA 1.x 为此支持多个返回值。

从 PTX ISA 2.0 开始，形参可以位于 `.reg` 或 `.param` 状态空间，`.param` 空间参数支持数组。对于 `sm_20` 及更高目标，PTX 限制函数只能有一个返回值，不适合放入寄存器的对象应使用 `.param` 字节数组返回；对 `sm_1x` 目标，PTX 仍支持多个返回寄存器。

注意：PTX 只对 `sm_20` 及更高目标实现基于栈的 ABI。

PTX ISA 3.0 之前允许在模块作用域定义 `.reg` 和 `.local` 状态空间变量。PTX ISA 3.0 及以后，在编译使用 ABI 时不允许模块作用域的 `.reg`/`.local` 变量，只允许在函数作用域内使用；不使用 ABI 编译时，仍支持模块作用域的 `.reg`/`.local`。编译包含模块作用域 `.reg`/`.local` 的旧 PTX 代码（3.0 之前的 ISA 版本）时，编译器会静默禁用 ABI。

## 7.2. Variadic Functions

注意：可变参数函数原本未实现，该支持已从规范中移除。

PTX 6.0 支持向函数传递未指定大小的数组参数，可用于实现可变参数函数。细节参见“Kernel and Function Directives: .func”。

## 7.3. Alloca

PTX 提供 `alloca` 指令，用于在每线程 local memory 栈上运行时分配存储。分配到的栈内存可以通过 `alloca` 返回的指针，用 `ld.local`/`st.local` 指令访问。

为了便于释放 `alloca` 分配的内存，PTX 提供两条额外指令：`stacksave` 可以把栈指针值读入局部变量，`stackrestore` 可以用保存的值恢复栈指针。`alloca`、`stacksave`、`stackrestore` 详见“Stack Manipulation Instructions”。
