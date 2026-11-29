# Chapter 11. Directives

## 11.1. PTX Module Directives

模块级伪指令声明 PTX ISA 版本、目标架构和地址大小：

```
.version
.target
.address_size
```

### 11.1.1. PTX Module Directives: .version

`.version`：PTX ISA 版本号。

```
.version major.minor
```

指定 PTX 语言版本。major 在 PTX 语言发生不兼容变化（语法/语义）时递增，编译器用它保证旧 PTX 正确执行；minor 在加入新特性时递增。表示模块必须用支持相同或更高版本的工具编译。每个模块必须以 `.version` 开头，且模块内不允许其他 `.version`。1.0 引入，支持所有目标。

```
.version 3.1
```

### 11.1.2. PTX Module Directives: .target

`.target`：架构与平台目标。

```
.target stringlist

string = { sm_120a, sm_120f, sm_120,
 sm_121a, sm_121f, sm_121,
 sm_110a, sm_110f, sm_110,
 sm_100a, sm_100f, sm_100,
 sm_101a, sm_101f, sm_101,
 sm_103a, sm_103f, sm_103,
 sm_107a, sm_107f, sm_107,
 sm_90a, sm_90,
 sm_80, sm_86, sm_87, sm_88, sm_89,
 sm_70, sm_72, sm_75,
 sm_60, sm_61, sm_62,
 sm_50, sm_52, sm_53,
 sm_30, sm_32, sm_35, sm_37,
 sm_20,
 sm_10, sm_11, sm_12, sm_13,
 texmode_unified, texmode_independent,
 debug,
 map_f64_to_f32 };
```

指定当前 PTX 代码生成的目标架构特性集合。一般 SM 架构遵循洋葱层模型：新一代加入新特性并保留旧特性，因此为某目标生成的 PTX 可在后续设备运行。

后缀 `a`（如 `sm_90a`）表示架构特定特性，只支持指定架构，不遵循洋葱层模型；为这类目标生成的 PTX 不能在后续设备运行。后缀 `f`（如 `sm_100f`）表示 family 特定特性，只支持同一架构 family；为这类目标生成的 PTX 只能在同一 family 的后续设备运行。family 特定特性可用于 f-target 以及同 family 后续设备的 a-target。架构 family 定义：

![表 1：架构 family](../../all_in_one/9.5/images/ch11/table-11-01.png)

相关目标/特性表：

![表 2：目标架构（1）](../../all_in_one/9.5/images/ch11/table-11-02.png)

![表 3：目标架构（2）](../../all_in_one/9.5/images/ch11/table-11-03.png)

![表 4：目标架构（3）](../../all_in_one/9.5/images/ch11/table-11-04.png)

![表 5：目标架构（4）](../../all_in_one/9.5/images/ch11/table-11-05.png)

![表 6：目标架构（5）](../../all_in_one/9.5/images/ch11/table-11-06.png)

![表 7：目标架构（6）](../../all_in_one/9.5/images/ch11/table-11-07.png)

![表 8：目标架构（8）](../../all_in_one/9.5/images/ch11/table-11-08.png)

![表 9：目标架构（9）](../../all_in_one/9.5/images/ch11/table-11-09.png)

![表 10：目标架构（10）](../../all_in_one/9.5/images/ch11/table-11-10.png)

![表 11：目标架构（11）](../../all_in_one/9.5/images/ch11/table-11-11.png)

![表 12：目标架构（12）](../../all_in_one/9.5/images/ch11/table-11-12.png)

每个模块以 `.version` 开头，紧随 `.target`（目标架构+可选平台选项）。一个 `.target` 指定单一目标架构，后续 `.target` 可改变解析时允许的目标特性；含多个 `.target` 的程序只能在支持程序中列出的最高编号架构全部特性的设备上编译/运行。PTX 特性按指定目标检查，不支持时报错。

### 11.1.3. PTX Module Directives: .address_size

`.address_size`：模块地址大小。

```
.address_size size
```

指定模块中地址的大小，`size` 为 32 或 64。模块中所有地址必须一致。1.0 引入；支持所有目标。

## 11.2. Metadata Directives

### 11.2.1. Metadata Directives: .metadata_section

`.metadata_section`：PTX metadata section 定义。

```
.metadata_section { metadata-domain metadata-element-list }

metadata-domain = .metadata_domain domain-id
metadata-element = .metadata elem-index { elem-string, value-list }
```

指定 PTX 模块的附加 metadata。模块级伪指令，模块内不允许重复定义；分离编译时所有模块的 metadata 必须聚合到单个 `.metadata_section`。包含 domain 信息和 metadata 信息；domain 由 `.metadata_domain` 指定。支持的 domain：

![表 13：metadata domain](../../all_in_one/9.5/images/ch11/table-11-13.png)

每个 `.metadata` 包含唯一无符号索引 `elem-index`、描述内容的字符串、值列表。值类型：

![表 14：metadata 值类型](../../all_in_one/9.5/images/ch11/table-11-14.png)

9.5 引入；`.metadata_domain 1` 支持同 family 的 `sm_107f` 或更高。

```
.metadata_section {
 .metadata_domain 1
 .metadata 1 { "kernel: event1", "Kernel: Start", .b32 1 }
 .metadata 2 { "kernel: event2", "Kernel: End", .b32 3, .b32 8, .b32 64 }
 .metadata 4 { "associate_label1_event1", .b32 0, .metadata_label "event_label1", .metadata_index 1 }
}
```

## 11.3. Specifying Kernel Entry Points and Functions

### 11.3.1. Kernel and Function Directives: .entry

`.entry`：kernel 入口点、函数体和可选参数。

```
.entry kernel-name ( param-list ) kernel-body
.entry kernel-name kernel-body
```

参数通过 `.param` 空间传递，在可选参数列表中列出，可在 kernel 体内按名引用并用 `ld.param{::entry}` 加载。除普通参数外，opaque `.texref`/`.samplerref`/`.surfref` 也可作为参数，但只能在 texture/surface load/store/query 指令中按名引用，不能用 `ld.param` 访问。CTA 的形状/大小由特殊寄存器提供。

kernel 启动时建立维度/属性，并通过 `%ntid`、`%nctaid` 等特殊寄存器可见。1.4 起参数在参数列表声明；1.0–1.3 在 kernel 体声明。普通（非 opaque）参数最大 32764 字节；不同 PTX ISA 版本限制：

![表 15：PTX 参数大小限制](../../all_in_one/9.5/images/ch11/table-11-15.png)

CUDA/OpenCL driver 的参数内存限制：

![表 16：CUDA/OpenCL 参数限制](../../all_in_one/9.5/images/ch11/table-11-16.png)

支持所有目标。

```
.entry filter ( .param .b32 x, .param .b32 y, .param .b32 z )
{
 .reg .b32 %r<99>;
 ld.param.b32 %r1, [x];
 ...
}
```

### 11.3.2. Kernel and Function Directives: .func

`.func`：函数定义。

```
.func {.attribute(attr-list)} fname {.noreturn} {.abi_preserve N} {.abi_preserve_control N} function-body
.func {.attribute(attr-list)} fname (param-list) {.noreturn} {.abi_preserve N} {.abi_preserve_control N} function-body
.func {.attribute(attr-list)} (ret-param) fname (param-list) {.abi_preserve N} {.abi_preserve_control N} function-body
```

定义函数，包括输入/返回参数和可选函数体。`.noreturn` 表示函数不返回调用者，不能用于有返回参数的函数。`.attribute` 指定函数附加属性。`.abi_preserve`/`.abi_preserve_control` 指定需保留的通用/控制寄存器数。函数声明与定义中的 `.noreturn` 等必须一致。无函数体的 `.func` 提供原型。

参数列表定义函数体内局部变量；参数必须是寄存器或参数空间中的基本类型；寄存器参数可直接在指令中引用，`.param` 参数用 `ld.param{::func}`/`st.param{::func}` 访问。参数传递为值传递。参数列表最后一项可以是无大小的 `.b8` `.param` 数组，用于把任意数量参数打包传递；调用时可省略该实参；访问必须在数组边界内，否则未定义。

PTX 语法隐藏底层调用约定/ABI，参数传递由优化翻译器决定（寄存器/栈组合）。PTX 1.x 参数必须在寄存器空间，无栈、不允许递归；2.0+ 且 `sm_20+` 允许 `.param` 参数、栈 ABI 和递归，最多一个返回值。无大小数组参数在 6.0 引入，`.noreturn` 在 6.4，`.attribute` 在 8.0，`.abi_preserve*` 在 9.0。无大小数组要求 `sm_30`；`.attribute` 要求 `sm_90`；`.abi_preserve*` 要求 `sm_80`。

```
.func (.reg .b32 rval) foo (.reg .b32 N, .reg .f64 dbl)
{
 .reg .b32 localVar;
 ...
 mov.b32 rval,result;
 ret;
}

.func (.param .u32 rval) bar(.param .u32 N, .param .align 4 .b8 numbers[])
{
 .reg .b32 input0, input1;
 ld.param.b32 input0, [numbers + 0];
 ld.param.b32 input1, [numbers + 4];
 ...
 ret;
}
```

### 11.3.3. Kernel and Function Directives: .alias

`.alias`：为已有函数符号定义别名。

```
.alias fAlias, fAliasee;
```

模块级伪指令，把 `fAlias` 定义为 `fAliasee` 的别名；两者都是非 entry 函数符号。`fAlias` 是无函数体的声明；`fAliasee` 必须在同一模块定义，不能有 `.weak` linkage；两者原型必须匹配。可通过任一名字引用同一函数。6.3 引入；要求 `sm_30` 或更高。

```
.visible .func foo(.param .u32 p) { ... }
.visible .func bar(.param .u32 p);
.alias bar, foo;
```

## 11.4. Control Flow Directives

PTX 提供为 `brx.idx` 和 `call` 指定潜在目标的伪指令：

```
.branchtargets
.calltargets
.callprototype
```

### 11.4.1. Control Flow Directives: .branchtargets

`.branchtargets`：声明潜在分支目标列表。

```
Label: .branchtargets list-of-labels ;
```

为后续 `brx.idx` 声明潜在目标列表并关联标签；列表中所有控制流标签必须在同一函数内。列表可用带公共前缀的紧凑范围语法（类似参数化变量名）。2.1 引入；要求 `sm_20` 或更高。

```
ts: .branchtargets L1, L2, L3;
@p brx.idx %r0, ts;
```

### 11.4.2. Control Flow Directives: .calltargets

`.calltargets`：声明潜在调用目标列表。

```
Label: .calltargets list-of-functions ;
```

为后续间接调用声明潜在目标列表并关联标签；列表中所有函数必须在本伪指令前声明，且签名相同。2.1 引入；要求 `sm_20` 或更高。

```
calltgt: .calltargets fastsin, fastcos;
@p call (%f1), %r0, (%x), calltgt;
```

### 11.4.3. Control Flow Directives: .callprototype

`.callprototype`：声明间接调用原型。

```
label: .callprototype _ .noreturn {.abi_preserve N} {.abi_preserve_control N};
label: .callprototype _ (param-list) .noreturn {.abi_preserve N} {.abi_preserve_control N};
label: .callprototype (ret-param) _ {.abi_preserve N} {.abi_preserve_control N};
label: .callprototype (ret-param) _ (param-list) {.abi_preserve N} {.abi_preserve_control N};
```

定义无具体函数名的原型并关联标签，用于目标不完全已知的间接调用。参数可为寄存器/参数空间基本类型，或参数空间数组；可用 `_` 作哑参数名。`.noreturn` 表示不返回，不能用于有返回参数的函数。`.abi_preserve`/`.abi_preserve_control` 指定通用/控制寄存器数。2.1 引入；`.noreturn` 在 6.4，`.abi_preserve*` 在 9.0。要求 `sm_20`；`.noreturn` 要求 `sm_30`；`.abi_preserve*` 要求 `sm_80`。

```
Fproto1: .callprototype _ ;
Fproto2: .callprototype _ (.param .f32 _);
@p call (%val), %r0, (%f1), Fproto4;
```

## 11.5. Performance-Tuning Directives

PTX 支持以下低层性能调优伪指令，把信息传给优化后端：

```
.maxnreg
.maxntid
.reqntid
.minnctapersm
.maxnctapersm (deprecated)
.pragma
.abi_preserve
.abi_preserve_control
.minperctamemory
```

`.maxnreg` 指定每线程最大寄存器数；`.maxntid` 指定 CTA 最大线程数；`.reqntid` 指定 CTA 必需线程数；`.minnctapersm` 指定每 SM 最少 CTA 数。它们可用于限制资源需求、增加总线程数以隐藏内存延迟。`.minnctapersm` 可与 `.maxntid`/`.reqntid` 组合，在不必直接指定最大寄存器数的情况下权衡每线程寄存器与多处理器利用率。

`.abi_preserve`/`.abi_preserve_control` 指定被调用函数必须为调用者保留的 callee-save 数据/控制寄存器数。控制寄存器指调用树中导致当前调用的 divergent program point 数。

这些指令按 entry 生效，必须位于 `.entry` 与其函数体之间，优先于模块级约束；约束不一致或无法满足时产生警告。`.pragma` 可出现在模块/entry/语句级，把字符串列表传给后端，PTX 虚拟机不解释其语义。

### 11.5.1. .maxnreg

```
.maxnreg n
```

声明 CTA 中每线程最大寄存器数。编译器保证不超过该限制，实际可能更少（后端优化或受 `.maxntid`/`.maxnctapersm` 进一步约束）。1.3 引入；支持所有目标。

```
.entry foo .maxnreg 16 { ... }
```

### 11.5.2. .maxntid

```
.maxntid nx
.maxntid nx, ny
.maxntid nx, ny, nz
```

声明 CTA 最大线程数，按各维度最大 extent 给出；总数为各维度乘积。保证 kernel 任何调用不超过该总数，超出会导致运行时错误/启动失败；但不保证单个维度不超限。1.3 引入；支持所有目标。

```
.entry bar .maxntid 16,16,4 { ... } // 最多 1024 线程
```

### 11.5.3. .reqntid

```
.reqntid nx
.reqntid nx, ny
.reqntid nx, ny, nz
```

声明 CTA 线程数，按各维度 extent 给出；总数为乘积。kernel 任何调用的 CTA 维度必须等于该值，否则运行时错误/启动失败。不能与 `.maxntid` 同用。2.1 引入；支持所有目标。

```
.entry foo .reqntid 256 { ... }
```

### 11.5.4. .minnctapersm

```
.minnctapersm ncta
```

声明 kernel grid 中最少映射到单个 SM 的 CTA 数。基于它的优化需要同时指定 `.maxntid` 或 `.reqntid`；若由此得到的每 SM 线程总数超过 SM 支持上限，则忽略该指令。2.1+ 未指定 `.maxntid`/`.reqntid` 时产生警告。2.0 引入，替代 `.maxnctapersm`；支持所有目标。

```
.entry foo .maxntid 256 .minnctapersm 4 { ... }
```

### 11.5.5. .maxnctapersm (deprecated)

```
.maxnctapersm ncta
```

声明单个 SM 最多映射的 CTA 数。通常需同时指定 `.maxntid`；后端用二者计算每线程寄存器上界。若实际寄存器使用远低于该上界，可能映射更多 CTA，因此 2.0 起改名为 `.minnctapersm`。1.3 引入，2.0 弃用；支持所有目标。

### 11.5.6. .noreturn

```
.noreturn
```

表示函数不返回调用者；只能用于设备函数，位于 `.func` 与函数体之间；不能用于有返回参数的函数。运行时若返回，行为未定义。6.4 引入；要求 `sm_30`。

### 11.5.7. .pragma

```
.pragma list-of-strings ;
```

把模块/entry/语句级指令传给 PTX 后端。字符串解释由实现决定，不影响 PTX 语义；ptxas 定义的 pragma 字符串见第 12 章。2.0 引入；支持所有目标。

```
.pragma "nounroll";
.entry foo .pragma "nounroll"; { ... }
```

### 11.5.8. .abi_preserve

```
.abi_preserve N
```

架构无关地指定函数需保留的通用寄存器数 `N`。只能用于设备函数，位于 `.func` 与函数体之间；后端会修改低层 ABI，确保调用者中存放在 callee-save 寄存器里的活跃数据变量数小于 `N`。9.0 引入；要求 `sm_80`。

```
.func bar() .abi_preserve 8
prot: .callprototype (.param .b32 out[30]) _ (.param .b32 in[30]) .abi_preserve 10;
```

### 11.5.9. .abi_preserve_control

```
.abi_preserve_control N
```

架构无关地指定函数需保留的控制寄存器数 `N`，即调用树中 divergent program point 数。只能用于设备函数，位于 `.func` 与函数体之间；后端确保调用者中存放在 callee-save 控制寄存器里的活跃控制变量数小于 `N`。9.0 引入；要求 `sm_80`。

### 11.5.10. .minperctamemory

```
.minperctamemory size;
```

声明 kernel 启动所需的 per-CTA 全局内存最小字节数。只能用于 `.entry`，位于 `.entry` 与函数体之间。只有指定该指令的 entry 函数才能使用 `%perctamemoryoffset`/`%perctamemorysize`。9.4 引入；要求 `sm_80`。

```
.entry foo .minperctamemory 2048 { ... }
```

## 11.6. Debugging Directives

调试伪指令：`@@dwarf`（已弃用）、`.section`、`.file`、`.loc`、`.loc_intermediate`、`.nv_intermediate_source_section`。PTX 3.0 起含 DWARF 调试信息的文件应包含 `.target debug`。

### 11.6.1. @@dwarf

`@@dwARF`：DWARF 格式信息（已弃用）。

```
@@DWARF dwarf-string

dwarf-string may have one of the
.byte byte-list
.4byte int32-list
.quad int64-list
.4byte label
.quad label
```

1.2 引入，2.0 弃用，由 `.section` 取代；支持所有目标。

### 11.6.2. .section

`.section`：PTX section 定义。

```
.section section_name { dwarf-lines }

dwarf-lines:
 .b8 byte-list
 .b16 int16-list
 .b32 int32-list
 label:
 .b64 int64-list
 .b32 label
 .b64 label
 .b32 label+imm
 .b64 label+imm
 .b32 label1-label2
 .b64 label3-label4
```

2.0 引入，替代 `@@DWARF`；`label+imm` 在 3.2；`.b16` 在 6.0；section 内定义 label 在 7.2；`label1-label2` 和负数在 7.5；支持所有目标。

### 11.6.3. .file

`.file`：源文件名。

```
.file file_index "filename" {, timestamp, file_size}
```

把源文件名与整数索引关联，`.loc` 通过索引引用文件。可选 `timestamp`（C/C++ `time_t`）和 `file_size`（无符号 64-bit）；0 表示不可用，默认 0。`.file` 只能出现在最外层作用域（与 kernel/设备函数声明同级）。1.0 引入；timestamp/file_size 在 3.2 引入；支持所有目标。

```
.file 1 "kernel.cu", 1339013327, 64118
```

### 11.6.4. .loc

`.loc`：源文件位置。

```
.loc file_index line_number column_position
.loc file_index line_number column_position,function_name label {+ immediate }, inlined_at file_index2 line_number2 column_position2
```

声明后续 PTX 指令对应的源文件位置（文件索引、行、列）。`file_index` 由 `.file` 定义。`.inlined_at` 表示这些指令由内联函数生成，并给出内联位置。2.0 引入；`.inlined_at` 在 3.0 引入。

### 11.6.5. .loc_intermediate

`.loc_intermediate`：中间源位置。

```
.loc_intermediate file_index line_number column_position
```

声明后续 PTX 指令的中间源位置，`file_index` 由 `.file` 定义；用于编译器中间表示映射。PTX ISA 7.8 引入；支持所有目标。

### 11.6.6. .nv_intermediate_source_section

`.nv_intermediate_source_section`：NVIDIA 中间源 section。

```
.nv_intermediate_source_section section_name { ... }
```

定义 NVIDIA 中间源 section；内容由工具链使用，非 PTX 语义。PTX ISA 8.0 引入；支持所有目标。

## 11.7. Linking Directives

链接伪指令：`.extern`、`.visible`、`.weak`、`.common`。

### 11.7.1. .extern

```
.extern identifier
```

声明标识符在当前模块外部定义。定义模块必须在单个目标文件中以 `.weak` 或 `.visible` 定义一次；`.extern` 可多次出现，引用解析到唯一定义。1.0 引入；支持所有目标。

```
.extern .global .b32 foo;
```

### 11.7.2. .visible

```
.visible identifier
```

声明标识符全局可见。与 C 默认全局可见不同，PTX 标识符默认只在当前模块可见；需 `.visible` 才导出。1.0 引入；支持所有目标。

```
.visible .global .b32 foo;
```

### 11.7.3. .weak

```
.weak identifier
```

声明标识符全局可见但弱。链接时弱符号只在没有同名全局符号时被选中；多个目标文件可声明同一弱符号。3.1 引入；支持所有目标。

```
.weak .func (.reg .b32 val) foo;
```

### 11.7.4. .common

```
.common identifier
```

声明标识符全局可见且为 common。多个目标文件可声明同一 common 符号，类型/大小可不同，引用解析到最大尺寸的 common 符号；只有一个目标文件可初始化它，且必须是最大尺寸。`.common` 只能用于 `.global` 存储变量，不能用于函数或 opaque 类型。5.0 引入；要求 `sm_20`。

```
.common .global .u32 gbl;
```

## 11.8. Cluster Dimension Directives

cluster 维度伪指令：`.reqnctapercluster`、`.explicitcluster`、`.maxclusterrank`。只能用于 kernel 函数。

### 11.8.1. .reqnctapercluster

```
.reqnctapercluster nx
.reqnctapercluster nx, ny
.reqnctapercluster nx, ny, nz
```

按各维度 extent 设置 cluster 中 CTA 数，总数为乘积。若启动时未指定 cluster 维度，runtime 使用该值；若启动时显式指定，必须与之相等，否则运行时错误/启动失败。7.8 引入；要求 `sm_90`。

```
.entry foo .reqnctapercluster 2 { ... }
.entry ker .reqnctapercluster 3, 2 { ... }
```

### 11.8.2. .explicitcluster

```
.explicitcluster
```

声明 kernel 必须以显式 cluster 维度启动（启动时指定或通过 `.reqnctapercluster`），否则运行时错误/启动失败。7.8 引入；要求 `sm_90`。

```
.entry foo .explicitcluster { ... }
```

### 11.8.3. .maxclusterrank

```
.maxclusterrank n
```

声明 cluster 中允许的最大 CTA 数；任何调用的 cluster 各维度 CTA 数乘积必须小于等于 `n`，否则运行时错误/启动失败。不能与 `.reqnctapercluster` 同用。7.8 引入；要求 `sm_90`。

## 11.9. Miscellaneous Directives

### 11.9.1. .blocksareclusters

```
.blocksareclusters
```

CUDA API 默认用线程块数和每块线程数指定 grid 启动配置。指定 `.blocksareclusters` 后，对应 `.entry` 的启动配置改为指定 cluster 数（而非线程块数）；每 cluster 的线程块数由 `.reqnctapercluster` 指定，线程块大小由 `.reqntid` 指定。只能用于 `.entry`，且必须同时指定 `.reqntid` 和 `.reqnctapercluster`。9.0 引入；要求 `sm_90`。

```
.entry foo .reqntid 32, 32, 1 .reqnctapercluster 32, 32, 1 .blocksareclusters { ... }
```

### 11.9.2. .language

```
.language lang-list // 逗号分隔的字符串或整数
```

声明对应 `.entry`/`.func` 的源代码语言。接受逗号分隔的语言代码（带引号字符串或无符号整数）；可同时给出多个语言表示混合来源；名称大小写不敏感；整数代码范围 `[0..10]`。未指定时默认 `"ptx"`。只能出现在函数伪指令与函数体之间。9.3 引入；支持所有目标。

![表 17：语言代码映射](../../all_in_one/9.5/images/ch11/table-11-17.png)

```
.entry foo () .language "ptx" { ... }
.func bar () .language "nvvm", "ptx" { ... }
```
