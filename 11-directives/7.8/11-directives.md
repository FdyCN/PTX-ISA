# Chapter 11. Directives

本章介绍 PTX 的伪指令（directive），它们用于声明模块信息、内核/函数、控制流、性能调优、调试、链接和 cluster 维度等。

## 11.1. PTX Module Directives

以下伪指令声明模块中代码的 PTX ISA 版本、代码生成的目标架构，以及 PTX 模块中的地址大小：

- `.version`
- `.target`
- `.address_size`

### 11.1.1. PTX Module Directives: .version

PTX ISA 版本号。

用法：

```
.version major.minor // major、minor 为整数
```

指令描述：

1. 指定 PTX 语言版本号；
2. 当 PTX 语言发生不兼容变更（例如语法或语义变更）时，主版本号递增。PTX 编译器用主版本号确保旧 PTX 代码的正确执行；
3. 当 PTX 增加新特性时，次版本号递增。

语义：

表示该模块必须用支持相同或更高版本号的工具编译。每个 PTX 模块都必须以 `.version` 伪指令开头，模块中其他任何位置都不允许再出现 `.version`。

注意事项：

1. PTX ISA 1.0 引入；
2. 支持所有目标架构。

例子：

```
.version 3.1
.version 3.0
.version 2.3
```

### 11.1.2. PTX Module Directives: .target

目标架构和平台。

用法：

```
.target stringlist // 逗号分隔的目标说明符列表
string = { sm_90,                          // sm_9x 目标架构
           sm_80, sm_86, sm_87, sm_89,     // sm_8x 目标架构
           sm_70, sm_72, sm_75,            // sm_7x 目标架构
           sm_60, sm_61, sm_62,            // sm_6x 目标架构
           sm_50, sm_52, sm_53,            // sm_5x 目标架构
           sm_30, sm_32, sm_35, sm_37,     // sm_3x 目标架构
           sm_20,                          // sm_2x 目标架构
           sm_10, sm_11, sm_12, sm_13,     // sm_1x 目标架构
           texmode_unified, texmode_independent, // 纹理模式
           debug,                          // 平台选项
           map_f64_to_f32 };               // 平台选项
```

指令描述：

指定当前 PTX 代码生成时所面向的目标架构特性集。SM 架构的代际通常遵循洋葱模型：每一代增加新特性，并保留之前各代的全部特性。因此，为某个目标生成的 PTX 代码可以在后续代际的设备上运行。

语义：

1. 每个 PTX 模块必须以 `.version` 伪指令开头，紧接着是包含目标架构和可选平台选项的 `.target` 伪指令；
2. 一个 `.target` 伪指令指定单个目标架构，但后续 `.target` 伪指令可以改变解析期间允许的目标特性集；
3. 包含多个 `.target` 伪指令的程序，只会在支持程序中列出的最高编号架构的全部特性的设备上编译和运行；
4. PTX 特性会按指定的目标架构检查，使用不支持的特性会报错。

不同目标架构下 PTX 特性的差异如下（按架构代际列出）：

![sm_90 目标特性](../../all_in_one/7.8/images/ch11/table-11.1.2-target-sm90.png)

![sm_80 目标特性](../../all_in_one/7.8/images/ch11/table-11.1.2-target-sm80.png)

![sm_70 目标特性](../../all_in_one/7.8/images/ch11/table-11.1.2-target-sm70.png)

![sm_60 目标特性](../../all_in_one/7.8/images/ch11/table-11.1.2-target-sm60.png)

![sm_50 目标特性](../../all_in_one/7.8/images/ch11/table-11.1.2-target-sm50.png)

![sm_30 目标特性](../../all_in_one/7.8/images/ch11/table-11.1.2-target-sm30.png)

![sm_20 目标特性](../../all_in_one/7.8/images/ch11/table-11.1.2-target-sm20.png)

![sm_10 目标特性](../../all_in_one/7.8/images/ch11/table-11.1.2-target-sm10.png)

纹理模式对整个模块指定，不能在模块内改变。

`.target debug` 选项表示 PTX 文件包含 DWARF 调试信息，后续 PTX 编译会保留源码级调试所需的信息。如果声明了 `debug` 选项，但文件中没有 DWARF 信息，会生成错误。`debug` 选项需要 PTX ISA 3.0 或更高版本。

`map_f64_to_f32` 表示所有双精度指令都映射为单精度，与目标架构无关。这样，高级语言编译器可以把包含 `double` 类型的程序编译到不支持双精度运算的设备上。注意，`.f64` 存储仍是 64-bit，只是由 `.f64` 转 `.f32` 的指令只使用其中一半。

注意事项：

1. `compute_xx` 形式的目标也作为 `sm_xx` 的同义词接受；
2. PTX ISA 1.0 引入，目标字符串 `sm_10`、`sm_11` 在 1.0 引入；`sm_12`、`sm_13` 在 1.2 引入；`sm_20` 在 2.0 引入；`sm_30` 在 3.0 引入；`sm_35` 在 3.1 引入；`sm_32`、`sm_50` 在 4.0 引入；`sm_37`、`sm_52` 在 4.1 引入；`sm_53` 在 4.2 引入；`sm_60`～`sm_62` 在 5.0 引入；`sm_70` 在 6.0 引入；`sm_72` 在 6.1 引入；`sm_75` 在 6.3 引入；`sm_80` 在 7.0 引入；`sm_86` 在 7.1 引入；`sm_87` 在 7.4 引入；`sm_89`、`sm_90` 在 7.8 引入；
3. 纹理模式在 PTX ISA 1.5 引入；平台选项 `debug` 在 PTX ISA 3.0 引入；
4. `.target` 伪指令支持所有目标架构。

例子：

```
.target sm_10 // 基线目标架构
.target sm_13 // 支持双精度
.target sm_20, texmode_independent
```

### 11.1.3. PTX Module Directives: .address_size

PTX 模块中使用的地址大小。

用法：

```
.address_size address-size
address-size = { 32, 64 };
```

指令描述：

1. 指定 PTX 代码以及 PTX 中二进制 DWARF 信息所假设的地址大小；
2. 不允许在模块内重新定义该伪指令；如果采用分离编译，所有模块必须指定（或默认）相同的地址大小；
3. `.address_size` 是可选的，但如果出现，必须紧跟在 `.target` 伪指令之后。

语义：

如果省略 `.address_size`，地址大小默认为 32。

注意事项：

1. PTX ISA 2.3 引入；
2. 支持所有目标架构。

例子：

```
// 伪指令示例
.address_size 32 // 地址为 32-bit
.address_size 64 // 地址为 64-bit

// 模块中的位置示例
.version 2.3
.target sm_20
.address_size 64
...
.entry foo () {
...
}
```


## 11.2. Specifying Kernel Entry Points and Functions

以下伪指令用于指定内核入口点和函数：

- `.entry`
- `.func`
- `.alias`

### 11.2.1. Kernel and Function Directives: .entry

内核入口点及其函数体，可选参数。

用法：

```
.entry kernel-name ( param-list ) kernel-body
.entry kernel-name kernel-body
```

指令描述：

1. 定义内核函数的入口点名称、参数和函数体；
2. 参数通过 `.param` 状态空间的内存传递，列在可选的括号参数列表中。参数可以在内核体内按名称引用，并通过 `ld.param` 指令加载到寄存器；
3. 除了普通参数，还可以传递不透明的 `.texref`、`.samplerref`、`.surfref` 变量。这些参数只能在纹理/表面的 load、store、query 指令中按名称引用，不能通过 `ld.param` 访问；
4. 执行内核的 CTA 形状和大小可以通过特殊寄存器获得。

语义：

指定内核程序的入口点。内核启动时，内核维度和属性被建立，并可通过特殊寄存器（如 `%ntid`、`%nctaid` 等）获得。

注意事项：

1. PTX ISA 1.4 及以后，参数变量在内核参数列表中声明；PTX ISA 1.0–1.3 中，参数变量在内核体中声明；
2. PTX 对普通（非不透明类型）参数支持的最大内存大小为 4352 字节；PTX ISA 1.5 之前最大为 256 字节。CUDA 和 OpenCL 驱动对参数内存的限制如下表所示：

![CUDA/OpenCL 驱动的参数内存限制](../../all_in_one/7.8/images/ch11/table-11.2.1-entry-driver-param.png)

3. 支持所有目标架构。

例子：

```
.entry cta_fft
.entry filter ( .param .b32 x, .param .b32 y, .param .b32 z )
{
 .reg .b32 %r<99>;
 ld.param.b32 %r1, [x];
 ld.param.b32 %r2, [y];
 ld.param.b32 %r3, [z];
 ...
}
```

### 11.2.2. Kernel and Function Directives: .func

函数定义。

用法：

```
.func fname .noreturn function-body
.func fname (param-list) .noreturn function-body
.func (ret-param) fname (param-list) function-body
```

指令描述：

1. 定义函数，包括输入参数、返回参数和可选的函数体；
2. 可选的 `.noreturn` 伪指令表示函数不返回调用者；带返回参数的函数不能指定 `.noreturn`，详见“Performance-Tuning Directives: .noreturn”；
3. 没有函数体的 `.func` 定义提供函数原型；
4. 参数列表定义函数体内的局部作用域变量。参数必须是寄存器或参数状态空间中的基本类型。寄存器状态空间中的参数可以在函数体指令中直接引用；`.param` 空间中的参数通过 `ld.param`/`st.param` 访问。参数传递为值传递；
5. 参数列表的最后一个参数可以是指定类型为 `.b8`、未指定大小的 `.param` 数组，用于把任意数量的参数打包进一个数组对象传递；
6. 调用带这种未指定大小最后一个参数的函数时，如果没有通过它传递参数，调用指令中可以省略最后一个实参。访问该数组参数必须在数组边界内；如果没有传入数组，或访问超出实际数组边界，结果未定义。

语义：

PTX 语法隐藏了底层调用约定和 ABI 的细节。参数传递由优化翻译器实现，可能组合使用寄存器和栈位置。

版本说明：

1. PTX ISA 1.x 代码中，参数必须在寄存器状态空间，没有栈，且不允许递归；
2. PTX ISA 2.0 及以后、目标 `sm_20` 及以上，允许参数位于 `.param` 状态空间，实现带栈的 ABI，并支持递归；
3. PTX ISA 2.0 及以后、目标 `sm_20` 及以上，最多支持一个返回值。

注意事项：

1. PTX ISA 1.0 引入；未指定大小数组参数在 PTX ISA 6.0 引入；`.noreturn` 在 PTX ISA 6.4 引入；
2. 不带未指定大小数组参数的函数支持所有目标架构；未指定大小数组参数需要 `sm_30` 及以上；`.noreturn` 需要 `sm_30` 及以上。

例子：

```
.func (.reg .b32 rval) foo (.reg .b32 N, .reg .f64 dbl)
{
 .reg .b32 localVar;
 ... 使用 N、dbl ...
 mov.b32 rval,result;
 ret;
}
...
call (fooval), foo, (val0, val1); // 返回值在 fooval 中
...

.func foo (.reg .b32 N, .reg .f64 dbl) .noreturn
{
 .reg .b32 localVar;
 ... 使用 N、dbl ...
 mov.b32 rval, result;
 ret;
}
...
call foo, (val0, val1);
...

.func (.param .u32 rval) bar(.param .u32 N, .param .align 4 .b8 numbers[])
{
 .reg .b32 input0, input1;
 ld.param.b32 input0, [numbers + 0];
 ld.param.b32 input1, [numbers + 4];
 ...
 ret;
}
```

### 11.2.3. Kernel and Function Directives: .alias

为已有函数符号定义别名。

用法：

```
.alias fAlias, fAliasee;
```

指令描述：

1. `.alias` 是模块作用域伪指令，把标识符 `fAlias` 定义为函数 `fAliasee` 的别名；
2. `fAlias` 和 `fAliasee` 都是非 entry 函数符号；
3. `fAlias` 是没有函数体的函数声明；
4. `fAliasee` 必须与 `.alias` 声明在同一个模块中定义，且不能具有 `.weak` 链接；
5. `fAlias` 和 `fAliasee` 的原型必须匹配；
6. 程序可以使用 `fAlias` 或 `fAliasee` 引用由 `fAliasee` 定义的函数。

注意事项：

1. `.alias` 在 PTX ISA 6.3 引入；
2. 需要 `sm_30` 及以上架构。

例子：

```
.visible .func foo(.param .u32 p) {
 ...
}
.visible .func bar(.param .u32 p);
.alias bar, foo;
.entry test()
{
 .param .u32 p;
 ...
 call foo, (p); // 直接调用 foo
 ...
 .param .u32 p;
 call bar, (p); // 通过别名调用 foo
}
```

## 11.3. Control Flow Directives

PTX 提供用于指定 `brx.idx` 和 `call` 指令潜在目标的伪指令：

- `.branchtargets`
- `.calltargets`
- `.callprototype`

### 11.3.1. Control Flow Directives: .branchtargets

声明一组潜在的分支目标。

用法：

```
Label: .branchtargets list-of-labels ;
```

指令描述：

1. 为后续的 `brx.idx` 声明一组潜在分支目标，并把该列表与行首的标签关联；
2. 列表中的所有控制流标签都必须出现在同一函数中；
3. 标签列表可以使用紧凑简写语法，枚举具有公共前缀的一段标签。

注意事项：

1. PTX ISA 2.1 引入；
2. 需要 `sm_20` 及以上架构。

例子：

```
.function foo () {
 .reg .u32 %r0;
 ...
L1:
 ...
L2:
 ...
L3:
 ...
ts: .branchtargets L1, L2, L3;
 @p brx.idx %r0, ts;
 ...
```

### 11.3.2. Control Flow Directives: .calltargets

声明一组潜在的调用目标。

用法：

```
Label: .calltargets list-of-functions ;
```

指令描述：

1. 为后续的间接调用声明一组潜在调用目标，并把该列表与行首的标签关联；
2. 列表中的所有函数都必须在 `.calltargets` 伪指令之前声明，且所有函数必须具有相同的类型签名。

注意事项：

1. PTX ISA 2.1 引入；
2. 需要 `sm_20` 及以上架构。

例子：

```
calltgt: .calltargets fastsin, fastcos;
...
@p call (%f1), %r0, (%x), calltgt;
...
```

### 11.3.3. Control Flow Directives: .callprototype

声明用于间接调用的原型。

用法：

```
// 无输入或返回参数
label: .callprototype _ .noreturn;
// 有输入参数，无返回参数
label: .callprototype _ (param-list) .noreturn;
// 无输入参数，有返回参数
label: .callprototype (ret-param) _ ;
// 有输入和返回参数
label: .callprototype (ret-param) _ (param-list);
```

指令描述：

1. 定义一个没有具体函数名的原型，并把原型与标签关联。该原型可用于对可能调用目标了解不完整的间接调用；
2. 参数可以是寄存器或参数状态空间中的基本类型，也可以是参数状态空间中的数组类型；
3. 占位符 `_` 可以用于避免为参数起无意义的名称；
4. 可选的 `.noreturn` 表示函数不返回调用者；带返回参数的函数不能指定 `.noreturn`。

注意事项：

1. PTX ISA 2.1 引入；`.noreturn` 在 PTX ISA 6.4 引入；
2. 需要 `sm_20` 及以上架构；`.noreturn` 需要 `sm_30` 及以上。

例子：

```
Fproto1: .callprototype _ ;
Fproto2: .callprototype _ (.param .f32 _);
Fproto3: .callprototype (.param .u32 _) _ ;
Fproto4: .callprototype (.param .u32 _) _ (.param .f32 _);
...
@p call (%val), %r0, (%f1), Fproto4;
...

// 数组参数示例
Fproto5: .callprototype _ (.param .b8 _[12]);

Fproto6: .callprototype _ (.param .f32 _) .noreturn;
...
@p call %r0, (%f1), Fproto6;
...
```


## 11.4. Performance-Tuning Directives

PTX 提供以下伪指令，用于把信息传递给后端优化编译器，以便做底层性能调优：

- `.maxnreg`
- `.maxntid`
- `.reqntid`
- `.minnctapersm`
- `.maxnctapersm`（已弃用）
- `.noreturn`
- `.pragma`

`.maxnreg` 指定单线程可分配的最大寄存器数；`.maxntid` 指定 CTA 中的最大线程数；`.reqntid` 指定 CTA 中要求的线程数；`.minnctapersm` 指定单个 SM 上最少调度的 CTA 数。这些伪指令可以用来限制资源需求（例如寄存器），提高总线程数，从而更好地隐藏内存延迟。`.minnctapersm` 可以和 `.maxntid` 或 `.reqntid` 一起使用，在不必直接指定最大寄存器数的情况下，权衡每线程寄存器数与多处理器利用率。

目前，`.maxnreg`、`.maxntid`、`.reqntid`、`.minnctapersm` 可以按 entry 应用，并且必须出现在 `.entry` 伪指令和它的函数体之间。这些伪指令优先于传给优化后端的模块级约束。如果约束不一致，或对指定目标设备无法满足，会生成警告。

`.pragma` 是通用的后端信息传递伪指令：它把字符串列表传给后端，这些字符串在 PTX 虚拟机模型中没有语义，具体解释由后端实现决定。`.pragma` 可以出现在模块（文件）作用域、entry 作用域，或内核/设备函数体中的语句位置。

### 11.4.1. Performance-Tuning Directives: .maxnreg

每个线程可分配的最大寄存器数。

用法：

```
.maxnreg n
```

指令描述：

声明 CTA 中每线程的最大寄存器数。

语义：

编译器保证不超过该上限。实际使用的寄存器数可能更少，例如后端可能用更少的寄存器完成编译，或最大寄存器数还会被 `.maxntid`、`.maxnctapersm` 进一步限制。

注意事项：

1. PTX ISA 1.3 引入；
2. 支持所有目标架构。

例子：

```
.entry foo .maxnreg 16 { ... } // 每线程最多 16 个寄存器
```

### 11.4.2. Performance-Tuning Directives: .maxntid

CTA 中的最大线程数。

用法：

```
.maxntid nx
.maxntid nx, ny
.maxntid nx, ny, nz
```

指令描述：

通过给出 1D、2D 或 3D CTA 每个维度的最大范围，声明 CTA 中的最大线程数。最大线程数是各维度最大范围的乘积。

语义：

该伪指令保证内核的任何一次调用都不会超过由各维度最大范围乘积得到的线程数上限；超过上限会导致运行时错误或内核启动失败。注意，该伪指令保证总线程数不超过上限，但不保证某个特定维度不超过限制。

注意事项：

1. PTX ISA 1.3 引入；
2. 支持所有目标架构。

例子：

```
.entry foo .maxntid 256 { ... }      // 最多 256 个线程
.entry bar .maxntid 16,16,4 { ... }  // 最多 1024 个线程
```

### 11.4.3. Performance-Tuning Directives: .reqntid

CTA 中的线程数。

用法：

```
.reqntid nx
.reqntid nx, ny
.reqntid nx, ny, nz
```

指令描述：

通过指定 1D、2D 或 3D CTA 每个维度的范围，声明 CTA 中的线程数。总线程数是各维度线程数的乘积。

语义：

内核任何一次调用中指定的 CTA 维度都必须与该伪指令一致；启动时指定不同的 CTA 维度会导致运行时错误或内核启动失败。

注意：`.reqntid` 不能与 `.maxntid` 一起使用。

注意事项：

1. PTX ISA 2.1 引入；
2. 支持所有目标架构。

例子：

```
.entry foo .reqntid 256 { ... }      // 线程数 = 256
.entry bar .reqntid 16,16,4 { ... }  // 线程数 = 1024
```

### 11.4.4. Performance-Tuning Directives: .minnctapersm

每个 SM 最少的 CTA 数。

用法：

```
.minnctapersm ncta
```

指令描述：

声明内核 grid 中至少映射到单个 SM 的 CTA 数。

注意：

1. 基于 `.minnctapersm` 的优化还需要同时指定 `.maxntid` 或 `.reqntid`；
2. 如果由 `.minnctapersm` 和 `.maxntid`/`.reqntid` 得到的单 SM 总线程数超过 SM 支持的最大线程数，则忽略 `.minnctapersm`；
3. PTX ISA 2.1 及以后，如果指定 `.minnctapersm` 但没有指定 `.maxntid` 或 `.reqntid`，会生成警告。

注意事项：

1. PTX ISA 2.0 引入，作为 `.maxnctapersm` 的替代；
2. 支持所有目标架构。

例子：

```
.entry foo .maxntid 256 .minnctapersm 4 { ... }
```

### 11.4.5. Performance-Tuning Directives: .maxnctapersm (deprecated)

每个 SM 最多的 CTA 数。

用法：

```
.maxnctapersm ncta
```

指令描述：

声明内核 grid 中最多可以映射到单个 SM 的 CTA 数。

注意：

基于 `.maxnctapersm` 的优化通常还需要指定 `.maxntid`。优化后端用 `.maxntid` 和 `.maxnctapersm` 计算每线程寄存器使用量的上界，以便把指定数量的 CTA 映射到单个 SM。如果后端实际使用的寄存器数明显低于该上界，可能会有更多 CTA 映射到单个 SM。因此，`.maxnctapersm` 在 PTX ISA 2.0 中更名为 `.minnctapersm`。

注意事项：

1. PTX ISA 1.3 引入，PTX ISA 2.0 弃用；
2. 支持所有目标架构。

例子：

```
.entry foo .maxntid 256 .maxnctapersm 4 { ... }
```

### 11.4.6. Performance-Tuning Directives: .noreturn

表示函数不返回调用者。

用法：

```
.noreturn
```

指令描述：

表示函数不返回调用者。

语义：

可选的 `.noreturn` 表示函数不返回调用者。`.noreturn` 只能用于设备函数，并且必须出现在 `.func` 伪指令和它的函数体之间。带返回参数的函数不能指定该伪指令。如果带 `.noreturn` 的函数在运行时返回调用者，行为未定义。

注意事项：

1. PTX ISA 6.4 引入；
2. 需要 `sm_30` 及以上架构。

例子：

```
.func foo .noreturn { ... }
```

### 11.4.7. Performance-Tuning Directives: .pragma

把伪指令传给 PTX 后端编译器。

用法：

```
.pragma list-of-strings ;
```

指令描述：

把模块作用域、entry 作用域或语句级的伪指令传给 PTX 后端编译器。`.pragma` 可以出现在模块作用域、entry 作用域或语句级。

语义：

`.pragma` 字符串的解释与实现相关，对 PTX 语义没有影响。ptxas 中定义的 pragma 字符串见相关文档。

注意事项：

1. PTX ISA 2.0 引入；
2. 支持所有目标架构。

例子：

```
.pragma "nounroll"; // 在后端禁用展开

// 对当前内核禁用展开
.entry foo .pragma "nounroll"; { ... }
```

## 11.5. Debugging Directives

DWARF 格式的调试信息通过以下伪指令在 PTX 模块中传递：

- `@@DWARF`
- `.section`
- `.file`
- `.loc`

`.section` 在 PTX ISA 2.0 引入，替代 `@@DWARF` 语法。`@@DWARF` 在 PTX ISA 2.0 中弃用，但为旧 PTX ISA 1.x 代码保留支持。

从 PTX ISA 3.0 开始，包含 DWARF 调试信息的 PTX 文件应包含 `.target debug` 平台选项。该前置声明指示 PTX 编译保留源码级调试所需的映射。

### 11.5.1. Debugging Directives: @@dwarf

DWARF 格式信息。

用法：

```
@@DWARF dwarf-string

dwarf-string 可以是以下之一：
.byte byte-list    // 逗号分隔的十六进制字节值
.4byte int32-list  // 逗号分隔的十六进制整数，范围 [0..2^32-1]
.quad int64-list   // 逗号分隔的十六进制整数，范围 [0..2^64-1]
.4byte label
.quad label
```

注意事项：

1. PTX ISA 1.2 引入，PTX ISA 2.0 起弃用，由 `.section` 替代；
2. 支持所有目标架构。

例子：

```
@@DWARF .section .debug_pubnames, "", @progbits
@@DWARF .byte 0x2b, 0x00, 0x00, 0x00, 0x02, 0x00
@@DWARF .4byte .debug_info
@@DWARF .4byte 0x000006b5, 0x00000364, 0x61395a5f, 0x5f736f63
@@DWARF .4byte 0x6e69616d, 0x63613031, 0x6150736f, 0x736d6172
@@DWARF .byte 0x00, 0x00, 0x00, 0x00, 0x00
```

### 11.5.2. Debugging Directives: .section

PTX section 定义。

用法：

```
.section section_name { dwarf-lines }

dwarf-lines 的格式如下：
.b8 byte-list     // 逗号分隔的整数，范围 [-128..255]
.b16 int16-list   // 逗号分隔的整数，范围 [-2^15..2^16-1]
.b32 int32-list   // 逗号分隔的整数，范围 [-2^31..2^32-1]
label:            // 在 debug section 内定义标签
.b64 int64-list   // 逗号分隔的整数，范围 [-2^63..2^64-1]
.b32 label
.b64 label
.b32 label+imm    // 标签地址加常量字节偏移（有符号 32-bit）
.b64 label+imm    // 标签地址加常量字节偏移（有符号 64-bit）
.b32 label1-label2 // 同一 dwarf section 内两个标签地址之差（32-bit）
.b64 label3-label4 // 同一 dwarf section 内两个标签地址之差（64-bit）
```

注意事项：

1. PTX ISA 2.0 引入，替代 `@@DWARF` 语法；
2. `label+imm` 表达式在 PTX ISA 3.2 引入；dwarf-lines 中的 `.b16` 整数在 PTX ISA 6.0 引入；DWARF section 内定义标签在 PTX ISA 7.2 引入；`label1-label2` 表达式和 dwarf-lines 中的负数在 PTX ISA 7.5 引入；
3. 支持所有目标架构。

例子：

```
.section .debug_pubnames
{
 .b32 LpubNames_end0-LpubNames_begin0
 LpubNames_begin0:
 .b8 0x2b, 0x00, 0x00, 0x00, 0x02, 0x00
 .b32 .debug_info
 info_label1:
 .b32 0x000006b5, 0x00000364, 0x61395a5f, 0x5f736f63
 .b32 0x6e69616d, 0x63613031, 0x6150736f, 0x736d6172
 .b8 0x00, 0x00, 0x00, 0x00, 0x00
 LpubNames_end0:
}

.section .debug_info
{
 .b32 11430
 .b8 2, 0
 .b32 .debug_abbrev
 .b8 8, 1, 108, 103, 101, 110, 102, 101, 58, 32, 69, 68, 71, 32, 52, 46, 49
 .b8 0
 .b32 3, 37, 176, -99
 .b32 info_label1
 .b32 .debug_loc+0x4
 .b8 -11, 11, 112, 97
 .b32 info_label1+12
 .b64 -1
 .b16 -5, -65535
}
```

### 11.5.3. Debugging Directives: .file

源文件名。

用法：

```
.file file_index "filename" {, timestamp, file_size}
```

指令描述：

1. 把源文件名与一个整数索引关联，`.loc` 伪指令通过索引引用源文件；
2. `.file` 可选地指定一个无符号数表示最后修改时间，以及一个无符号整数表示源文件字节大小；
3. `timestamp` 和 `file_size` 可以为 0，表示该信息不可用；
4. `timestamp` 的格式为 C/C++ 的 `time_t`；`file_size` 是无符号 64-bit 整数；
5. `.file` 只能出现在最外层作用域，即与内核和设备函数声明同级。

语义：

如果未指定 `timestamp` 和 `file_size`，二者默认为 0。

注意事项：

1. PTX ISA 1.0 引入；时间戳和文件大小在 PTX ISA 3.2 引入；
2. 支持所有目标架构。

例子：

```
.file 1 "example.cu"
.file 2 "kernel.cu"
.file 1 "kernel.cu", 1339013327, 64118
```

### 11.5.4. Debugging Directives: .loc

源文件位置。

用法：

```
.loc file_index line_number column_position
.loc file_index line_number column_position,function_name label {+ immediate }, inlined_at file_index2 line_number2 column_position2
```

指令描述：

1. 声明与词法上后续 PTX 指令关联的源文件位置（源文件、行号、列号）；`.loc` 引用的 `file_index` 由 `.file` 伪指令定义；
2. 为了标记由内联函数生成的 PTX 指令，可以在 `.loc` 中附加 `.inlined_at` 属性，指定函数被内联的源位置；`file_index2`、`line_number2`、`column_position2` 指定内联发生的位置。`.inlined_at` 指定的源位置必须在词法上早于 `.loc` 中的源位置；
3. `function_name` 属性指定 DWARF `.debug_str` section 中的偏移。偏移用标签表达式或 `label + immediate` 表达式指定，标签定义在 `.debug_str` section 中。该 section 包含以空字符结尾的 ASCII 字符串，指定被内联函数的名称；
4. 一条 PTX 指令最多有一个关联的源位置，由词法上最近的、位于其前面的 `.loc` 决定；如果没有前置 `.loc`，则没有关联源位置。PTX 标签继承词法上最近的、位于其后的指令的位置；如果标签后面没有 PTX 指令，则没有关联源位置。

注意事项：

1. PTX ISA 1.0 引入；`function_name` 和 `inlined_at` 属性在 PTX ISA 7.2 引入；
2. 支持所有目标架构。

例子：

```
.loc 2 4237 0
L1: // 文件 #2 的第 4237 行、第 0 列，继承自 mov
 mov.u32 %r1,%r2; // 文件 #2 的第 4237 行、第 0 列
 add.u32 %r2,%r1,%r3; // 文件 #2 的第 4237 行、第 0 列
...
L2: // 文件 #2 的第 4239 行、第 5 列，继承自 sub
 .loc 2 4239 5
 sub.u32 %r2,%r1,%r3; // 文件 #2 的第 4239 行、第 5 列
 .loc 1 21 3
 .loc 1 9 3, function_name info_string0, inlined_at 1 21 3
 ld.global.u32 %r1, [gg]; // 第 9 行的函数
 setp.lt.s32 %p1, %r1, 8; // 在第 21 行内联
 .loc 1 27 3
 .loc 1 10 5, function_name info_string1, inlined_at 1 27 3
 .loc 1 15 3, function_name .debug_str+16, inlined_at 1 10 5
 setp.ne.s32 %p2, %r1, 18;
 @%p2 bra BB2_3;
```


## 11.6. Linking Directives

链接伪指令：

- `.extern`
- `.visible`
- `.weak`
- `.common`

### 11.6.1. Linking Directives: .extern

外部符号声明。

用法：

```
.extern identifier
```

指令描述：

声明 `identifier` 在当前模块外部定义。该标识符在定义它的模块中必须声明为 `.visible`。

注意事项：

1. PTX ISA 1.0 引入；
2. 支持所有目标架构。

例子：

```
.extern .global .b32 foo; // foo 在另一个模块中定义
```

### 11.6.2. Linking Directives: .visible

可见（外部）符号声明。

用法：

```
.visible identifier
```

指令描述：

声明 `identifier` 全局可见。与 C 语言中“未声明 static 即全局可见”不同，PTX 标识符默认只在当前模块内可见，除非在模块外声明为 `.visible`。

注意事项：

1. PTX ISA 1.0 引入；
2. 支持所有目标架构。

例子：

```
.visible .global .b32 foo; // foo 对外可见
```

### 11.6.3. Linking Directives: .weak

可见（外部）的弱符号声明。

用法：

```
.weak identifier
```

指令描述：

声明 `identifier` 全局可见但是弱符号。弱符号与全局可见符号类似，区别在于链接时的符号解析中，弱符号只有在全局可见符号之后才被选择。与全局可见符号不同，多个目标文件可以声明同一个弱符号；只有没有同名全局符号时，对符号的引用才会解析到弱符号。

注意事项：

1. PTX ISA 3.1 引入；
2. 支持所有目标架构。

例子：

```
.weak .func (.reg .b32 val) foo; // foo 对外可见
```

### 11.6.4. Linking Directives: .common

可见（外部）的 common 符号声明。

用法：

```
.common identifier
```

指令描述：

声明 `identifier` 全局可见但为 “common” 符号。common 符号与全局可见符号类似，但多个目标文件可以声明同一个 common 符号，且类型和大小可以不同；对符号的引用会解析到尺寸最大的 common 符号。只能有一个目标文件初始化 common 符号，且该定义必须是所有目标文件中该 common 符号定义里尺寸最大的。

`.common` 链接伪指令只能用于具有 `.global` 存储的变量，不能用于函数符号或不透明类型符号。

注意事项：

1. PTX ISA 5.0 引入；
2. 需要 `sm_20` 及以上架构。

例子：

```
.common .global .u32 gbl;
```

## 11.7. Cluster Dimension Directives

以下伪指令用于指定 cluster 信息：

- `.reqnctapercluster`
- `.explicitcluster`
- `.maxclusterrank`

`.reqnctapercluster` 指定 cluster 中的 CTA 数；`.explicitcluster` 表示内核应以显式 cluster 信息启动；`.maxclusterrank` 指定 cluster 中 CTA 的最大数量。这些 cluster 维度伪指令只能用于内核函数。

### 11.7.1. Cluster Dimension Directives: .reqnctapercluster

声明 cluster 中的 CTA 数。

用法：

```
.reqnctapercluster nx
.reqnctapercluster nx, ny
.reqnctapercluster nx, ny, nz
```

指令描述：

通过指定 1D、2D 或 3D cluster 每个维度的范围，设置 cluster 中的线程块（CTA）数。CTA 总数是各维度 CTA 数的乘积。对于指定了 `.reqnctapercluster` 的内核，如果启动时没有指定相同的值，运行时会使用该伪指令指定的值来配置启动。

语义：

如果在启动时显式指定了 cluster 维度，则必须与该伪指令的值相同；启动时指定不同的 cluster 维度会导致运行时错误或内核启动失败。

注意事项：

1. PTX ISA 7.8 引入；
2. 需要 `sm_90` 及以上架构。

例子：

```
.entry foo .reqnctapercluster 2 { ... }
.entry bar .reqnctapercluster 2, 2, 1 { ... }
.entry ker .reqnctapercluster 3, 2 { ... }
```

### 11.7.2. Cluster Dimension Directives: .explicitcluster

声明内核必须使用显式指定的 cluster 维度启动。

用法：

```
.explicitcluster
```

指令描述：

声明该内核应使用显式指定的 cluster 维度启动。

语义：

带 `.explicitcluster` 的内核必须在启动时显式指定 cluster 维度（可以在启动时指定，也可以通过 `.reqnctapercluster` 指定），否则程序会因运行时错误或内核启动失败而终止。

注意事项：

1. PTX ISA 7.8 引入；
2. 需要 `sm_90` 及以上架构。

例子：

```
.entry foo .explicitcluster { ... }
```

### 11.7.3. Cluster Dimension Directives: .maxclusterrank

声明可以作为 cluster 一部分的 CTA 最大数量。

用法：

```
.maxclusterrank n
```

指令描述：

声明允许作为 cluster 一部分的线程块（CTA）最大数量。

语义：

内核任何一次调用中指定的各 cluster 维度 CTA 数的乘积，必须小于或等于该伪指令指定的值；否则调用会导致运行时错误或内核启动失败。`.maxclusterrank` 不能与 `.reqnctapercluster` 一起使用。

注意事项：

1. PTX ISA 7.8 引入；
2. 需要 `sm_90` 及以上架构。

例子：

```
.entry foo .maxclusterrank 8 { ... }
```
