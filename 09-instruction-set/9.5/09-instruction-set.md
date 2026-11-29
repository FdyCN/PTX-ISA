# Chapter 9. Instruction Set

## 9.1. Format and Semantics of Instruction Descriptions

本节描述每条 PTX 指令。除了指令名称和格式外，还会说明语义，然后给出一些例子，展示指令的几种可能用法。

## 9.2. PTX Instructions

PTX 指令通常有 0 到 4 个操作数，另有一个可选的保护谓词，写在操作码左侧的 `@` 符号之后：

```
@p opcode;
@p opcode a;
@p opcode d, a;
@p opcode d, a, b;
@p opcode d, a, b, c;
```

对于产生结果的指令，`d` 是目标操作数，`a`、`b`、`c` 是源操作数。

`setp` 指令写两个目标寄存器，用 `|` 分隔多个目标寄存器：

```
setp.lt.s32 p|q, a, b; // p = (a < b); q = !(a < b);
```

有些指令的目标操作数可选。可以用下划线 `_` 表示的 bit bucket 操作数代替目标寄存器。

## 9.3. Predicated Execution

PTX 中谓词寄存器是虚拟的，类型说明符为 `.pred`，可以这样声明：

```
.reg .pred p, q, r;
```

所有指令都有可选的保护谓词，用于控制条件执行。条件执行的语法是在指令前加 `@{!}p`，其中 `p` 是谓词变量，可以取反。没有保护谓词的指令无条件执行。

谓词最常见的来源是 `setp` 指令执行的比较结果。例如高级语言代码：

```
if (i < n)
 j = j + 1;
```

可以写成 PTX：

```
 setp.lt.s32 p, i, n; // p = (i < n)
@p add.s32 j, j, 1; // 如果 i < n，则 j 加 1
```

要得到条件分支或条件函数调用，用谓词控制 `bra` 或 `call` 指令的执行。要把上面的例子实现为真正的条件分支，可以使用：

```
 setp.lt.s32 p, i, n; // 比较 i 和 n
@!p bra L1; // 如果为假，跳过
 add.s32 j, j, 1;
L1: ...
```

### 9.3.1. Comparisons

#### 9.3.1.1. Integer and Bit-Size Comparisons

有符号整型比较是传统的 `eq`（等于）、`ne`（不等于）、`lt`（小于）、`le`（小于等于）、`gt`（大于）、`ge`（大于等于）。

无符号比较是 `eq`、`ne`、`lo`（lower，低于）、`ls`（lower-or-same，低于或相同）、`hi`（higher，高于）、`hs`（higher-or-same，高于或相同）。

bit-size 比较只有 `eq` 和 `ne`；bit-size 类型不定义顺序比较。表 22 给出有符号整型、无符号整型和 bit-size 类型的比较运算符。

![表 22：整型和 bit-size 比较运算符](../../all_in_one/9.5/images/ch09/table-9.3.1-comparison-ops.png)

#### 9.3.1.2. Floating Point Comparisons

有序浮点比较是 `eq`、`ne`、`lt`、`le`、`gt`、`ge`。如果任一操作数是 NaN，结果为 False。表 23 列出浮点比较运算符。

![表 23：有序浮点比较运算符](../../all_in_one/9.5/images/ch09/table-9.3.1-fp-ordered.png)

为了在存在 NaN 时辅助比较操作，PTX 提供无序浮点比较：`equ`、`neu`、`ltu`、`leu`、`gtu`、`geu`。如果两个操作数都是数值（不是 NaN），结果与对应的有序比较相同；如果任一操作数是 NaN，比较结果为 True。表 24 列出接受 NaN 的浮点比较运算符。

![表 24：无序浮点比较运算符](../../all_in_one/9.5/images/ch09/table-9.3.1-fp-unordered.png)

为了测试 NaN，PTX 提供 `num`（numeric）和 `nan`（isNaN）两个运算符：`num` 在两个操作数都是数值（不是 NaN）时返回 True；`nan` 在任一操作数是 NaN 时返回 True。表 25 列出测试 NaN 的浮点比较运算符。

![表 25：NaN 测试运算符](../../all_in_one/9.5/images/ch09/table-9.3.1-fp-nan-tests.png)

### 9.3.2. Manipulating Predicates

谓词值可以用以下指令计算和操作：`and`、`or`、`xor`、`not`、`mov`。

谓词与整数值之间没有直接转换，也不能直接 load/store 谓词寄存器值。但是可以用 `setp` 从整数生成谓词，用基于谓词的 select 指令 `selp` 根据谓词值生成整数，例如：

```
selp.u32 %r1,1,0,%p; // 把谓词转换为 32-bit 值
```

## 9.4. Type Information for Instructions and Operands

有类型的指令必须带类型-大小修饰符。例如 `add` 指令需要类型和大小信息才能正确执行加法（有符号、无符号、浮点、不同大小），这些信息必须作为操作码的后缀指定。

例子：

```
.reg .u16 d, a, b;

add.u16 d, a, b; // 执行 16-bit 无符号加法
```

有些指令需要多个类型-大小修饰符，最典型的是数据转换指令 `cvt`。它需要分别为结果和源指定类型-大小修饰符，顺序与操作数一致：

```
.reg .u16 a;
.reg .f32 d;

cvt.f32.u16 d, a; // 把 16-bit 无符号转换为 32-bit 浮点
```

一般来说，操作数类型必须与对应的指令类型修饰符一致。操作数与指令类型的符合规则如下：

- bit-size 类型与任何相同大小的类型一致；
- 有符号和无符号整型在大小相同时一致，整型操作数会按需静默转换为指令类型。例如，无符号整型操作数用于有符号整型指令时，会被指令当作有符号整型处理；
- 浮点类型只在大小相同时一致，即必须完全匹配。

表 26 汇总这些类型检查规则。

![表 26：类型检查规则](../../all_in_one/9.5/images/ch09/table-9.4-type-checking.png)

注意：有些操作数的类型和大小独立于指令类型-大小。例如，左移/右移指令的移位量操作数始终是 `.u32` 类型，其余操作数的类型和大小由指令类型决定。

例子：

```
// 64-bit 算术右移；移位量 b 是 .u32
 shr.s64 d,a,b;
```

### 9.4.1. Operand Size Exceeding Instruction-Type Size

为方便起见，`ld`、`st`、`cvt` 允许源/目标数据操作数比指令类型宽度更宽，从而可以用常规宽度寄存器加载、存储和转换窄值。例如，8-bit 或 16-bit 值在被加载、存储或转换为其他类型/大小时，可以直接放在 32-bit 或 64-bit 寄存器中。bit-size 和整型（有符号、无符号）指令类型的操作数检查规则会放宽；浮点指令类型仍要求操作数类型-大小完全匹配，除非操作数是 bit-size 类型。

当源操作数大小超过指令类型大小时，源数据会被截断（chop）到指令类型-大小指定的位数。表 27 汇总源操作数的放宽类型检查规则。注意某些组合对特定指令仍然非法，例如 `cvt` 不支持 `.bX` 指令类型，因此这些行对 `cvt` 无效。

![表 27：源操作数的放宽类型检查规则](../../all_in_one/9.5/images/ch09/table-9.4.1-source-relaxed.png)

当目标操作数大小超过指令类型大小时，目标数据会零扩展或符号扩展到目标寄存器宽度。如果对应指令类型是有符号整型，则符号扩展；否则零扩展。表 28 汇总目标操作数的放宽类型检查规则。

![表 28：目标操作数的放宽类型检查规则](../../all_in_one/9.5/images/ch09/table-9.4.1-dest-relaxed.png)

## 9.5. Divergence of Threads in Control Constructs

CTA 中的线程至少在外观上一起执行，直到遇到条件控制结构，例如条件分支、条件函数调用或条件返回。如果线程沿不同控制流路径执行，则称线程 divergent（分化）；如果所有线程一致行动、沿单一控制流路径执行，则称 uniform（一致）。这两种情况在程序中都很常见。

divergent 线程的 CTA 性能可能低于 uniform 执行的 CTA，因此让 divergent 线程尽快重新汇聚很重要。所有控制结构都被假定为分化点，除非控制流指令用 `.uni` 后缀标记为 uniform。对于 divergent 控制流，优化代码生成器会自动确定重新汇聚点。因此，面向 PTX 的编译器或代码作者可以忽略线程分化问题；但如果能保证分支点不会分化，可以把分支点标记为 uniform 来提升性能。

## 9.6. Semantics

指令语义描述的目标是用尽可能简单的语言说明所有情况下的结果。语义用 C 描述，直到 C 的表达能力不够为止。

### 9.6.1. Machine-Specific Semantics of 16-bit Code

PTX 程序可能在 16-bit 或 32-bit 数据通路的 GPU 上执行。在 32-bit 数据通路上执行时，PTX 的 16-bit 寄存器映射到 32-bit 物理寄存器，16-bit 计算提升为 32-bit 计算。这可能导致同一段代码在 16-bit 机器和 32-bit 机器上产生计算差异，因为提升后的计算可能在寄存器高半字中带有 16-bit 物理寄存器没有的位。这些额外精度位可能在应用层可见，例如通过右移指令。

在 PTX 语言层面，一种解决方案是为 16-bit 代码定义与 16-bit 数据通路执行一致的语义。但这种方法会给在 32-bit 数据通路上执行的 16-bit 代码带来性能损失，因为翻译后的代码需要很多额外的 masking 指令来抑制 32-bit 寄存器高半字中的额外精度位。

为了避免在 32-bit GPU 上运行 16-bit 代码的性能损失，PTX 中 16-bit 指令的语义是机器相关的。编译器或程序员可以通过在程序适当位置显式转换为 16-bit 值来强制可移植的、机器无关的 16-bit 语义。但对很多性能关键应用来说，这样做并不可取；很多应用宁愿接受执行差异，也不愿限制性能。

## 9.7. Instructions

所有 PTX 指令都可以谓词化。以下描述中，语法里省略可选的保护谓词。

## 9.7.1. Integer Arithmetic Instructions

整型算术指令作用于寄存器和常量立即数形式的整型。整型算术指令包括：

```
add
sub
mul
mad
clmad
mul24
mad24
sad
div
rem
abs
neg
min
max
popc
clz
bfind
fns
brev
bfe
bfi
bmsk
szext
dp4a
dp2a
```

### 9.7.1.1. Integer Arithmetic Instructions: add

`add`：两个值相加。

**用法**

```
add.type1 d, a, b;
add{.sat}.type2 d, a, b;

.type1 = { .u16, .u64,
 .s16, .s64 };

.type2 = { .u32, .u16x2, .u8x4,
 .s32, .s16x2, .s8x4 };
```

**指令描述**

执行加法，把结果写入目标寄存器。

对于 `.u16x2`、`.s16x2` 指令类型，用源操作数的半字值组成输入向量，然后并行相加，在目标中产生 `.u16x2`、`.s16x2` 结果。

对于 `.u8x4`、`.s8x4` 指令类型，用源操作数的四分之一字值组成输入向量，然后并行相加，在目标中产生 `.u8x4`、`.s8x4` 结果。

操作数 `d`、`a`、`b` 的类型与指令类型相同。对于 `.u16x2`、`.s16x2`、`.u8x4`、`.s8x4` 指令类型，`d`、`a`、`b` 的类型为 `.b32`。

**语义**

```
if (type == u16x2 || type == s16x2) {
 iA[0] = a[0:15];
 iA[1] = a[16:31];
 iB[0] = b[0:15];
 iB[1] = b[16:31];
 for (i = 0; i < 2; i++) {
 d[i] = iA[i] + iB[i];
 }
} else if (type == u8x4 || type == s8x4) {
 iA[0] = a[0:7];
 iA[1] = a[8:15];
 iA[2] = a[16:23];
 iA[3] = a[24:31];
 iB[0] = b[0:7];
 iB[1] = b[8:15];
 iB[2] = b[16:23];
 iB[3] = b[24:31];
 for (i = 0; i < 4; i++) {
 d[i] = iA[i] + iB[i];
 }
} else {
 d = a + b;
}
```

**注意事项**

饱和修饰符 `.sat` 把结果限制在操作大小和有符号性对应的 `MININT..MAXINT` 范围内（不溢出）。只适用于 `.u32`、`.s32`、`.u16x2`、`.s16x2`、`.u8x4`、`.s8x4` 类型。

**PTX ISA 注意事项**

- PTX ISA 1.0 引入；
- `add.u16x2`、`add.s16x2` 在 PTX ISA 8.0 引入；
- `add{.sat}.u8x4`、`add{.sat}.s8x4`、`add.sat.u16x2`、`add.sat.s16x2`、`add.sat.u32` 在 PTX ISA 9.2 引入。

**目标 ISA 注意事项**

- 支持所有目标架构；
- `add.u16x2`、`add.s16x2` 要求 `sm_90` 或更高；
- `add{.sat}.u8x4`、`add{.sat}.s8x4`、`add.sat.u16x2`、`add.sat.s16x2`、`add.sat.u32` 支持以下 family-specific 架构：
  - 同一 family 中的 `sm_107f` 或更高；
  - 同一 family 中的 `sm_120f` 或更高。

**例子**

```
@p add.u32 x,y,z;
 add.sat.s32 c,c,1;
 add.u16x2 u,v,w;
 add.s8x4.sat p, q, r;
```

### 9.7.1.2. Integer Arithmetic Instructions: sub

`sub`：从一个值中减去另一个值。

**用法**

```
sub.type1 d, a, b;
sub{.sat}.type2 d, a, b;

.type1 = { .u16, .u32, .u64,
 .s16, .s64 };

.type2 = { .s32, .u8x4, .s8x4 };
```

**指令描述**

执行减法，把结果写入目标寄存器。

对于 `.u8x4`、`.s8x4` 指令类型，用源操作数的四分之一字值组成输入向量，然后并行相减，在目标中产生 `.u8x4`、`.s8x4` 结果。对于这些类型，`d`、`a`、`b` 的类型为 `.b32`。

**语义**

```
if (type == u8x4 || type == s8x4) {
 iA[0] = a[0:7];
 iA[1] = a[8:15];
 iA[2] = a[16:23];
 iA[3] = a[24:31];
 iB[0] = b[0:7];
 iB[1] = b[8:15];
 iB[2] = b[16:23];
 iB[3] = b[24:31];
 for (i = 0; i < 4; i++) {
 d[i] = iA[i] - iB[i];
 }
} else {
 d = a - b;
}
```

**注意事项**

饱和修饰符 `.sat` 把结果限制在操作大小和有符号性对应的 `MININT..MAXINT` 范围内（不溢出）。只适用于 `.s32`、`.u8x4`、`.s8x4` 类型。

**PTX ISA 注意事项**

- PTX ISA 1.0 引入；
- `sub.u8x4`、`sub.s8x4` 在 PTX ISA 9.2 引入。

**目标 ISA 注意事项**

- 支持所有目标架构；
- `sub.u8x4`、`sub.s8x4` 支持以下 family-specific 架构：
  - 同一 family 中的 `sm_107f` 或更高；
  - 同一 family 中的 `sm_120f` 或更高。

**例子**

```
sub.s32 c,a,b;
sub.u8x4 p, q, r;
```

### 9.7.1.3. Integer Arithmetic Instructions: mul

`mul`：两个值相乘。

**用法**

```
mul.mode.type d, a, b;

.mode = { .hi, .lo, .wide };
.type = { .u16, .u32, .u64,
 .s16, .s32, .s64 };
```

**指令描述**

计算两个值的乘积。

**语义**

```
t = a * b;
n = bitwidth of type;
d = t; // .wide
d = t<2n-1..n>; // .hi
d = t<n-1..0>; // .lo
```

**注意事项**

操作类型表示 `a`、`b` 操作数的类型。如果指定 `.hi` 或 `.lo`，`d` 与 `a`、`b` 大小相同，只把结果的高半部分或低半部分写入目标寄存器。如果指定 `.wide`，`d` 的宽度是 `a`、`b` 的两倍，用于接收完整乘积。

`.wide` 后缀只支持 16-bit 和 32-bit 整型。

**PTX ISA 注意事项**

PTX ISA 1.0 引入。

**目标 ISA 注意事项**

支持所有目标架构。

**例子**

```
mul.wide.s16 fa,fxs,fys; // 16*16 bits，得到 32 bits
mul.lo.s16 fa,fxs,fys; // 16*16 bits，只保留低 16 bits
mul.wide.s32 z,x,y; // 32*32 bits，得到 64 bit 结果
```

### 9.7.1.4. Integer Arithmetic Instructions: mad

`mad`：两个值相乘，可选地取中间结果的高半部分或低半部分，再加第三个值。

**用法**

```
mad.mode.type d, a, b, c;
mad.hi.sat.s32 d, a, b, c;

.mode = { .hi, .lo, .wide };
.type = { .u16, .u32, .u64,
 .s16, .s32, .s64 };
```

**指令描述**

两个值相乘，可选地取中间结果的高半部分或低半部分，再加第三个值，把结果写入目标寄存器。

**语义**

```
t = a * b;
n = bitwidth of type;
d = t + c; // .wide
d = t<2n-1..n> + c; // .hi
d = t<n-1..0> + c; // .lo
```

**注意事项**

操作类型表示 `a`、`b` 操作数的类型。如果指定 `.hi` 或 `.lo`，`d`、`c` 与 `a`、`b` 大小相同，只把结果的高半部分或低半部分写入目标寄存器。如果指定 `.wide`，`d`、`c` 的宽度是 `a`、`b` 的两倍，用于接收乘积结果。

`.wide` 后缀只支持 16-bit 和 32-bit 整型。

饱和修饰符 `.sat` 把结果限制在操作大小对应的 `MININT..MAXINT` 范围内（不溢出），只适用于 `.hi` 模式下的 `.s32` 类型。

**PTX ISA 注意事项**

PTX ISA 1.0 引入。

**目标 ISA 注意事项**

支持所有目标架构。

**例子**

```
@p mad.lo.s32 d,a,b,c;
 mad.lo.s32 r,p,q,r;
```

### 9.7.1.5. Integer Arithmetic Instructions: clmad

`clmad`：执行无进位乘加操作。

**用法**

```
clmad.mode.u64 d, a, b, c;

.mode = { .hi, .lo };
```

**指令描述**

对 `a`、`b` 做无进位乘法，再与 `c` 做无进位加法，把结果写入目标寄存器 `d`。`clmad` 的所有操作数都是无符号 64-bit 值。

`.mode` 修饰符指定目标寄存器存放无进位乘积的哪一部分：

- `.lo`：乘积的低 64 位，并加上 `c`；
- `.hi`：乘积的高 64 位，并加上 `c`。

**语义**

```
tmp[127:0] = 0; // 无进位乘法的 128-bit 结果

for (i = 0; i < 64; i++) {
 if ((a & (1 << i)) != 0) {
 tmp ^= b << i;
 }
}

// 根据 .mode 选择高 64 位或低 64 位
if (.mode == .lo) {
 d = tmp[63..0];
} else {
 d = tmp[127..64];
}

d ^= c; // 无进位累加
```

**PTX ISA 注意事项**

PTX ISA 9.3 引入。

**目标 ISA 注意事项**

要求 `sm_80` 或更高。

**例子**

```
.reg .u64 Rd, Ra, Rb, Rc;

// 产生低 64 位的无进位乘加
clmad.lo.u64 Rd, Ra, Rb, Rc;

// 产生高 64 位的无进位乘加
clmad.hi.u64 Rd, Ra, Rb, Rc;
```

### 9.7.1.6. Integer Arithmetic Instructions: mul24

`mul24`：两个 24-bit 整数值相乘。

**用法**

```
mul24.mode.type d, a, b;

.mode = { .hi, .lo };
.type = { .u32, .s32 };
```

**指令描述**

计算 32-bit 源寄存器中两个 24-bit 整数值的乘积，返回 48-bit 结果的高 32 位或低 32 位。

**语义**

```
t = a * b;
d = t<47..16>; // .hi
d = t<31..0>; // .lo
```

**注意事项**

整型乘法结果的大小是输入操作数的两倍，即 48-bit。`mul24.hi` 执行 24x24-bit 乘法并返回 48-bit 结果的高 32 位；`mul24.lo` 返回低 32 位。所有操作数类型和大小相同。

在没有 24-bit 乘法硬件支持的机器上，`mul24.hi` 可能效率较低。

**PTX ISA 注意事项**

PTX ISA 1.0 引入。

**目标 ISA 注意事项**

支持所有目标架构。

**例子**

```
mul24.lo.s32 d,a,b; // 24x24-bit 有符号乘法的低 32 位
```

### 9.7.1.7. Integer Arithmetic Instructions: mad24

`mad24`：两个 24-bit 整数值相乘并加第三个值。

**用法**

```
mad24.mode.type d, a, b, c;
mad24.hi.sat.s32 d, a, b, c;

.mode = { .hi, .lo };
.type = { .u32, .s32 };
```

**指令描述**

计算 32-bit 源寄存器中两个 24-bit 整数值的乘积，把第三个 32-bit 值加到 48-bit 结果的高 32 位或低 32 位，返回 48-bit 结果的高 32 位或低 32 位。

**语义**

```
t = a * b;
d = t<47..16> + c; // .hi
d = t<31..0> + c; // .lo
```

**注意事项**

整型乘法结果的大小是输入操作数的两倍，即 48-bit。`mad24.hi` 执行 24x24-bit 乘法并把 48-bit 结果的高 32 位加到第三个值；`mad24.lo` 把低 32 位加到第三个值。所有操作数类型和大小相同。

饱和修饰符 `.sat` 把 32-bit 有符号加法的结果限制在 `MININT..MAXINT` 范围内（不溢出），只适用于 `.hi` 模式下的 `.s32` 类型。

在没有 24-bit 乘法硬件支持的机器上，`mad24.hi` 可能效率较低。

**PTX ISA 注意事项**

PTX ISA 1.0 引入。

**目标 ISA 注意事项**

支持所有目标架构。

**例子**

```
mad24.lo.s32 d,a,b,c; // 24x24-bit 有符号乘法的低 32 位
```

### 9.7.1.8. Integer Arithmetic Instructions: sad

`sad`：绝对差之和。

**用法**

```
sad.type d, a, b, c;

.type = { .u16, .u32, .u64,
 .s16, .s32, .s64 };
```

**指令描述**

把 `a-b` 的绝对值加到 `c`，把结果写入 `d`。

**语义**

```
d = c + ((a<b) ? b-a : a-b);
```

**PTX ISA 注意事项**

PTX ISA 1.0 引入。

**目标 ISA 注意事项**

支持所有目标架构。

**例子**

```
sad.s32 d,a,b,c;
sad.u32 d,a,b,d; // 累加和
```

### 9.7.1.9. Integer Arithmetic Instructions: div

`div`：一个值除以另一个值。

**用法**

```
div.type d, a, b;

.type = { .u16, .u32, .u64,
 .s16, .s32, .s64 };
```

**指令描述**

用 `a` 除以 `b`，把结果存入 `d`。

**语义**

```
d = a / b;
```

**注意事项**

除以零会产生未指定的、机器相关的值。

**PTX ISA 注意事项**

PTX ISA 1.0 引入。

**目标 ISA 注意事项**

支持所有目标架构。

**例子**

```
div.s32 b,n,i;
```

### 9.7.1.10. Integer Arithmetic Instructions: rem

`rem`：整型除法的余数。

**用法**

```
rem.type d, a, b;

.type = { .u16, .u32, .u64,
 .s16, .s32, .s64 };
```

**指令描述**

用 `a` 除以 `b`，把余数存入 `d`。

**语义**

```
d = a % b;
```

**注意事项**

负数的行为与机器相关，取决于除法向零舍入还是向负无穷舍入。除以零会产生未指定的、机器相关的值。

**PTX ISA 注意事项**

PTX ISA 1.0 引入。

**目标 ISA 注意事项**

支持所有目标架构。

**例子**

```
rem.s32 x,x,8; // x = x%8;
```

### 9.7.1.11. Integer Arithmetic Instructions: abs

`abs`：绝对值。

**用法**

```
abs.type d, a;

.type = { .s16, .s32, .s64 };
```

**指令描述**

取 `a` 的绝对值，存入 `d`。

**语义**

```
d = |a|;
```

**注意事项**

只适用于有符号整型。

**PTX ISA 注意事项**

PTX ISA 1.0 引入。

**目标 ISA 注意事项**

支持所有目标架构。

**例子**

```
abs.s32 r0,a;
```

### 9.7.1.12. Integer Arithmetic Instructions: neg

`neg`：算术取负。

**用法**

```
neg.type d, a;

.type = { .s8x4, .s16, .s32, .s64 };
```

**指令描述**

改变 `a` 的符号，把结果存入 `d`。

对于 `.s8x4` 指令类型，用源操作数的四分之一字值组成输入向量，然后并行取负，在目标中产生 `.s8x4` 结果。`d`、`a` 的类型与指令类型相同；对于 `.s8x4`，`d`、`a` 的类型为 `.b32`。

**语义**

```
if (type == s8x4) {
 iA[0] = a[0:7];
 iA[1] = a[8:15];
 iA[2] = a[16:23];
 iA[3] = a[24:31];
 for (i = 0; i < 4; i++) {
 d[i] = -iA[i];
 }
} else {
 d = -a;
}
```

**注意事项**

只适用于有符号整型。

**PTX ISA 注意事项**

- PTX ISA 1.0 引入；
- `neg.s8x4` 在 PTX ISA 9.2 引入。

**目标 ISA 注意事项**

- 支持所有目标架构；
- `neg.s8x4` 支持以下 family-specific 架构：
  - 同一 family 中的 `sm_107f` 或更高；
  - 同一 family 中的 `sm_120f` 或更高。

**例子**

```
neg.s32 r0,a;
neg.s8x4 p, q;
```

### 9.7.1.13. Integer Arithmetic Instructions: min

`min`：求两个值的最小值。

**用法**

```
min.type1 d, a, b;
min{.relu}.type2 d, a, b;

.type1 = { .u16, .u32, .u64,
 .u16x2, .u8x4, .s16, .s64 };
.type2 = { .s16x2, .s32, .s8x4 };
```

**指令描述**

把 `a`、`b` 的最小值存入 `d`。

对于 `.u16x2`、`.s16x2`，用半字值组成输入向量，并行处理，在目标中产生 `.u16x2`、`.s16x2` 结果。对于 `.u8x4`、`.s8x4`，用四分之一字值组成输入向量，并行处理，把 `.u8x4`、`.s8x4` 结果存入目标。操作数 `d`、`a`、`b` 的类型与指令类型相同；对于 packed 类型，类型为 `.b32`。

**语义**

```
if (type == u16x2 || type == s16x2) {
 iA[0] = a[0:15];
 iA[1] = a[16:31];
 iB[0] = b[0:15];
 iB[1] = b[16:31];
 for (i = 0; i < 2; i++) {
 d[i] = (iA[i] < iB[i]) ? iA[i] : iB[i];
 }
} else if (type == u8x4 || type == s8x4) {
 iA[0] = a[0:7];
 iA[1] = a[8:15];
 iA[2] = a[16:23];
 iA[3] = a[24:31];
 iB[0] = b[0:7];
 iB[1] = b[8:15];
 iB[2] = b[16:23];
 iB[3] = b[24:31];
 for (i = 0; i < 4; i++) {
 d[i] = (iA[i] < iB[i]) ? iA[i] : iB[i];
 }
} else {
 d = (a < b) ? a : b; // 有符号和无符号整型
}
```

**注意事项**

有符号和无符号行为不同。

修饰符 `.relu` 在结果为负时把结果钳制为 0，适用于 `min.relu.{s8x4, s16x2, s32}`。

**PTX ISA 注意事项**

- PTX ISA 1.0 引入；
- `min.u16x2`、`min{.relu}.s16x2`、`min.relu.s32` 在 PTX ISA 8.0 引入；
- `min.u8x4`、`min{.relu}.s8x4` 在 PTX ISA 9.2 引入。

**目标 ISA 注意事项**

- 支持所有目标架构；
- `min.u16x2`、`min{.relu}.s16x2`、`min.relu.s32` 要求 `sm_90` 或更高；
- `min.u8x4`、`min{.relu}.s8x4` 支持以下 family-specific 架构：
  - 同一 family 中的 `sm_107f` 或更高；
  - 同一 family 中的 `sm_120f` 或更高。

**例子**

```
 min.s32 r0,a,b;
@p min.u16 h,i,j;
 min.s16x2.relu u,v,w;
 min.u8x4 p, q, r;
```

### 9.7.1.14. Integer Arithmetic Instructions: max

`max`：求两个值的最大值。

**用法**

```
max.type1 d, a, b;
max{.relu}.type2 d, a, b;

.type1 = { .u16, .u32, .u64,
 .u16x2, .u8x4, .s16, .s64 };
.type2 = { .s16x2, .s32, .s8x4 };
```

**指令描述**

把 `a`、`b` 的最大值存入 `d`。

packed 类型的处理方式与 `min` 类似：`.u16x2`/`.s16x2` 按半字并行处理，`.u8x4`/`.s8x4` 按四分之一字并行处理，操作数类型为 `.b32`。

**语义**

```
if (type == u16x2 || type == s16x2) {
 iA[0] = a[0:15];
 iA[1] = a[16:31];
 iB[0] = b[0:15];
 iB[1] = b[16:31];
 for (i = 0; i < 2; i++) {
 d[i] = (iA[i] > iB[i]) ? iA[i] : iB[i];
 }
} else if (type == u8x4 || type == s8x4) {
 iA[0] = a[0:7];
 iA[1] = a[8:15];
 iA[2] = a[16:23];
 iA[3] = a[24:31];
 iB[0] = b[0:7];
 iB[1] = b[8:15];
 iB[2] = b[16:23];
 iB[3] = b[24:31];
 for (i = 0; i < 4; i++) {
 d[i] = (iA[i] > iB[i]) ? iA[i] : iB[i];
 }
} else {
 d = (a > b) ? a : b; // 有符号和无符号整型
}
```

**注意事项**

有符号和无符号行为不同。

修饰符 `.relu` 在结果为负时把结果钳制为 0，适用于 `max.relu.{s8x4, s16x2, s32}`。

**PTX ISA 注意事项**

- PTX ISA 1.0 引入；
- `max.u16x2`、`max{.relu}.s16x2`、`max.relu.s32` 在 PTX ISA 8.0 引入；
- `max.u8x4`、`max{.relu}.s8x4` 在 PTX ISA 9.2 引入。

**目标 ISA 注意事项**

- 支持所有目标架构；
- `max.u16x2`、`max{.relu}.s16x2`、`max.relu.s32` 要求 `sm_90` 或更高；
- `max.u8x4`、`max{.relu}.s8x4` 支持以下 family-specific 架构：
  - 同一 family 中的 `sm_107f` 或更高；
  - 同一 family 中的 `sm_120f` 或更高。

**例子**

```
max.u32 d,a,b;
max.s32 q,q,0;
max.relu.s16x2 t,t,u;
max.u8x4 p, q, r;
```

### 9.7.1.15. Integer Arithmetic Instructions: popc

`popc`：population count，统计 1 的个数。

**用法**

```
popc.type d, a;

.type = { .b32, .b64 };
```

**指令描述**

统计 `a` 中 1 的个数，把结果放入 32-bit 目标寄存器 `d`。操作数 `a` 具有指令类型，`d` 的类型为 `.u32`。

**语义**

```
.u32 d = 0;
while (a != 0) {
 if (a & 0x1) d++;
 a = a >> 1;
}
```

**PTX ISA 注意事项**

PTX ISA 2.0 引入。

**目标 ISA 注意事项**

`popc` 要求 `sm_20` 或更高。

**例子**

```
popc.b32 d, a;
popc.b64 cnt, X; // cnt 是 .u32
```

### 9.7.1.16. Integer Arithmetic Instructions: clz

`clz`：统计前导零个数。

**用法**

```
clz.type d, a;

.type = { .b32, .b64 };
```

**指令描述**

从最高有效位开始统计 `a` 的前导零个数，把结果放入 32-bit 目标寄存器 `d`。`a` 具有指令类型，`d` 的类型为 `.u32`。`.b32` 的前导零个数在 0 到 32 之间（含）；`.b64` 在 0 到 64 之间（含）。

**语义**

```
.u32 d = 0;
if (.type == .b32) { max = 32; mask = 0x80000000; }
else { max = 64; mask = 0x8000000000000000; }

while (d < max && (a&mask == 0) ) {
 d++;
 a = a << 1;
}
```

**PTX ISA 注意事项**

PTX ISA 2.0 引入。

**目标 ISA 注意事项**

`clz` 要求 `sm_20` 或更高。

**例子**

```
clz.b32 d, a;
clz.b64 cnt, X; // cnt 是 .u32
```

### 9.7.1.17. Integer Arithmetic Instructions: bfind

`bfind`：查找最高有效非符号位。

**用法**

```
bfind.type d, a;
bfind.shiftamt.type d, a;

.type = { .u32, .u64,
 .s32, .s64 };
```

**指令描述**

查找 `a` 中最高有效非符号位的位位置，把结果放入 `d`。`a` 具有指令类型，`d` 的类型为 `.u32`。对无符号整型，`bfind` 返回最高有效 1 的位位置；对有符号整型，负数返回最高有效 0 的位位置，非负数返回最高有效 1 的位位置。

如果指定 `.shiftamt`，`bfind` 返回把找到的位左移到最高有效位所需的移位量。

如果没有找到非符号位，返回 `0xffffffff`。

**语义**

```
msb = (.type==.u32 || .type==.s32) ? 31 : 63;
// 对负的有符号输入取反
if ( (.type==.s32 || .type==.s64) && (a & (1<<msb)) ) {
 a = ~a;
}
.u32 d = 0xffffffff;
for (.s32 i=msb; i>=0; i--) {
 if (a & (1<<i)) { d = i; break; }
}
if (.shiftamt && d != 0xffffffff) { d = msb - d; }
```

**PTX ISA 注意事项**

PTX ISA 2.0 引入。

**目标 ISA 注意事项**

`bfind` 要求 `sm_20` 或更高。

**例子**

```
bfind.u32 d, a;
bfind.shiftamt.s64 cnt, X; // cnt 是 .u32
```

### 9.7.1.18. Integer Arithmetic Instructions: fns

`fns`：查找第 n 个置位位。

**用法**

```
fns.b32 d, mask, base, offset;
```

**指令描述**

给定 32-bit 值 `mask` 和 0 到 31 之间的整数 `base`，从 `base` 位开始查找 `mask` 中由 `offset` 指定的第 n 个置位位，把位位置存入 `d`。如果未找到，`d` 置为 `0xffffffff`。

`mask` 为 32-bit 类型；`base` 为 `.b32`、`.u32` 或 `.s32`；`offset` 为 `.s32`；目标 `d` 为 `.b32`。`base` 必须小于等于 31，否则行为未定义。

**语义**

```
d = 0xffffffff;
if (offset == 0) {
 if (mask[base] == 1) {
 d = base;
 }
} else {
 pos = base;
 count = |offset| - 1;
 inc = (offset > 0) ? 1 : -1;

 while ((pos >= 0) && (pos < 32)) {
 if (mask[pos] == 1) {
 if (count == 0) {
 d = pos;
 break;
 } else {
 count = count - 1;
 }
 }
 pos = pos + inc;
 }
}
```

**PTX ISA 注意事项**

PTX ISA 6.0 引入。

**目标 ISA 注意事项**

`fns` 要求 `sm_30` 或更高。

**例子**

```
fns.b32 d, 0xaaaaaaaa, 3, 1; // d = 3
fns.b32 d, 0xaaaaaaaa, 3, -1; // d = 3
fns.b32 d, 0xaaaaaaaa, 2, 1; // d = 3
fns.b32 d, 0xaaaaaaaa, 2, -1; // d = 1
```

### 9.7.1.19. Integer Arithmetic Instructions: brev

`brev`：位反转。

**用法**

```
brev.type d, a;

.type = { .b32, .b64 };
```

**指令描述**

对输入做逐位反转。

**语义**

```
msb = (.type==.b32) ? 31 : 63;

for (i=0; i<=msb; i++) {
 d[i] = a[msb-i];
}
```

**PTX ISA 注意事项**

PTX ISA 2.0 引入。

**目标 ISA 注意事项**

`brev` 要求 `sm_20` 或更高。

**例子**

```
brev.b32 d, a;
```

### 9.7.1.20. Integer Arithmetic Instructions: bfe

`bfe`：位域提取。

**用法**

```
bfe.type d, a, b, c;

.type = { .u32, .u64,
 .s32, .s64 };
```

**指令描述**

从 `a` 提取位域，把零扩展或符号扩展后的结果放入 `d`。源 `b` 给出位域起始位位置，源 `c` 给出位域长度（bit）。`a`、`d` 的类型与指令类型相同；`b`、`c` 为 `.u32`，但限制在 8-bit 范围 0..255。

提取字段的符号位定义为：

- `.u32`、`.u64`：0；
- `.s32`、`.s64`：如果提取字段超出 `a` 的 msb，则为 `a` 的 msb；否则为提取字段的 msb。

如果位域长度为 0，结果为 0。目标 `d` 用提取字段的符号位填充。如果起始位置超出输入 msb，`d` 用提取字段符号位的复制值填充。

**语义**

```
msb = (.type==.u32 || .type==.s32) ? 31 : 63;
pos = b & 0xff; // pos 限制在 0..255
len = c & 0xff; // len 限制在 0..255

if (.type==.u32 || .type==.u64 || len==0)
 sbit = 0;
else
 sbit = a[min(pos+len-1,msb)];

d = 0;
for (i=0; i<=msb; i++) {
 d[i] = (i<len && pos+i<=msb) ? a[pos+i] : sbit;
}
```

**PTX ISA 注意事项**

PTX ISA 2.0 引入。

**目标 ISA 注意事项**

`bfe` 要求 `sm_20` 或更高。

**例子**

```
bfe.b32 d,a,start,len;
```

### 9.7.1.21. Integer Arithmetic Instructions: bfi

`bfi`：位域插入。

**用法**

```
bfi.type f, a, b, c, d;

.type = { .b32, .b64 };
```

**指令描述**

把 `a` 中的位域对齐并插入 `b`，结果放入 `f`。源 `c` 给出插入起始位位置，源 `d` 给出位域长度。`a`、`b`、`f` 的类型与指令类型相同；`c`、`d` 为 `.u32`，限制在 8-bit 范围 0..255。

如果位域长度为 0，结果为 `b`。如果起始位置超出输入 msb，结果也为 `b`。

**语义**

```
msb = (.type==.b32) ? 31 : 63;
pos = c & 0xff; // pos 限制在 0..255
len = d & 0xff; // len 限制在 0..255

f = b;
for (i=0; i<len && pos+i<=msb; i++) {
 f[pos+i] = a[i];
}
```

**PTX ISA 注意事项**

PTX ISA 2.0 引入。

**目标 ISA 注意事项**

`bfi` 要求 `sm_20` 或更高。

**例子**

```
bfi.b32 d,a,b,start,len;
```

### 9.7.1.22. Integer Arithmetic Instructions: szext

`szext`：符号扩展或零扩展。

**用法**

```
szext.mode.type d, a, b;

.mode = { .clamp, .wrap };
.type = { .u32, .s32 };
```

**指令描述**

把操作数 `a` 中的 N-bit 值做符号扩展或零扩展，N 由操作数 `b` 指定，结果存入目标 `d`。

对于 `.s32` 指令类型，`a` 被当作 N-bit 有符号值，该 N-bit 值的最高位复制到 bit 31。对于 `.u32`，`a` 被当作 N-bit 无符号数，零扩展到 32 bit。`b` 是无符号 32-bit 值。

如果 N 为 0，`szext` 结果为 0。如果 N 为 32 或更高，结果取决于 `.mode`：

- `.clamp`：结果与源操作数 `a` 相同；
- `.wrap`：用 N 的 wrapped 值计算结果。

**语义**

```
b1 = b & 0x1f;
too_large = (b >= 32 && .mode == .clamp) ? true : false;
mask = too_large ? 0 : (~0) << b1;
sign_pos = (b1 - 1) & 0x1f;

if (b1 == 0 || too_large || .type != .s32) {
 sign_bit = false;
} else {
 sign_bit = (a >> sign_pos) & 1;
}
d = (a & ~mask) | (sign_bit ? mask : 0);
```

**PTX ISA 注意事项**

PTX ISA 7.6 引入。

**目标 ISA 注意事项**

`szext` 要求 `sm_70` 或更高。

**例子**

```
szext.clamp.s32 rd, ra, rb;
szext.wrap.u32 rd, 0xffffffff, 0; // 结果为 0
```

### 9.7.1.23. Integer Arithmetic Instructions: bmsk

`bmsk`：位域掩码。

**用法**

```
bmsk.mode.b32 d, a, b;

.mode = { .clamp, .wrap };
```

**指令描述**

从操作数 `a` 指定的位位置开始，生成宽度由操作数 `b` 指定的 32-bit 掩码，存入目标 `d`。

以下情况生成的掩码为 0：

- `a` 为 32 或更高，且 `.mode` 为 `.clamp`；
- 指定的 `b` 值（`.wrap` 模式下为 wrapped 值）为 0。

**语义**

```
a1 = a & 0x1f;
mask0 = (~0) << a1;
b1 = b & 0x1f;
sum = a1 + b1;
mask1 = (~0) << sum;

sum-overflow = sum >= 32 ? true : false;
bit-position-overflow = false;
bit-width-overflow = false;

if (.mode == .clamp) {
 if (a >= 32) {
 bit-position-overflow = true;
 mask0 = 0;
 }
 if (b >= 32) {
 bit-width-overflow = true;
 }
}

if (sum-overflow || bit-position-overflow || bit-width-overflow) {
 mask1 = 0;
} else if (b1 == 0) {
 mask1 = ~0;
}
d = mask0 & ~mask1;
```

**注意事项**

`.clamp` 模式下 `b` 指定的掩码宽度限制为 0..32，`.wrap` 模式下限制为 0..31。

**PTX ISA 注意事项**

PTX ISA 7.6 引入。

**目标 ISA 注意事项**

`bmsk` 要求 `sm_70` 或更高。

**例子**

```
bmsk.clamp.b32 rd, ra, rb;
bmsk.wrap.b32 rd, 1, 2; // 生成掩码 0x00000006
```

### 9.7.1.24. Integer Arithmetic Instructions: dp4a

`dp4a`：四路字节点积累加。

**用法**

```
dp4a.atype.btype d, a, b, c;

.atype = .btype = { .u32, .s32 };
```

**指令描述**

执行四路字节点积，并累加到 32-bit 结果。操作数 `a`、`b` 是 32-bit 输入，以 packed 形式各包含 4 个字节，用于点积。如果 `.atype`、`.btype` 都是 `.u32`，`c` 的类型为 `.u32`；否则 `c` 为 `.s32`。

**语义**

```
d = c;

// 从 32-bit 输入提取 4 个字节，根据输入类型做符号扩展或零扩展
Va = extractAndSignOrZeroExt_4(a, .atype);
Vb = extractAndSignOrZeroExt_4(b, .btype);

for (i = 0; i < 4; ++i) {
 d += Va[i] * Vb[i];
}
```

**PTX ISA 注意事项**

PTX ISA 5.0 引入。

**目标 ISA 注意事项**

要求 `sm_61` 或更高。

**例子**

```
dp4a.u32.u32 d0, a0, b0, c0;
dp4a.u32.s32 d1, a1, b1, c1;
```

### 9.7.1.25. Integer Arithmetic Instructions: dp2a

`dp2a`：两路点积累加。

**用法**

```
dp2a.mode.atype.btype d, a, b, c;

.atype = .btype = { .u32, .s32 };
.mode = { .lo, .hi };
```

**指令描述**

执行 16-bit 到 8-bit 的两路点积，并累加到 32-bit 结果。操作数 `a`、`b` 是 32-bit 输入：`a` 以 packed 形式包含两个 16-bit 输入，`b` 以 packed 形式包含 4 个字节输入。根据 `.mode`，使用 `b` 的低半部分或高半部分做点积。如果 `.atype`、`.btype` 都是 `.u32`，`c` 为 `.u32`；否则 `c` 为 `.s32`。

**语义**

```
d = c;
// 从 32-bit 输入提取两个 16-bit 值，根据输入类型做符号扩展或零扩展
Va = extractAndSignOrZeroExt_2(a, .atype);

// 从 32-bit 输入提取四个 8-bit 值，根据输入类型做符号扩展或零扩展
Vb = extractAndSignOrZeroExt_4(b, .btype);

b_select = (.mode == .lo) ? 0 : 2;

for (i = 0; i < 2; ++i) {
 d += Va[i] * Vb[b_select + i];
}
```

**PTX ISA 注意事项**

PTX ISA 5.0 引入。

**目标 ISA 注意事项**

要求 `sm_61` 或更高。

**例子**

```
dp2a.lo.u32.u32 d0, a0, b0, c0;
dp2a.hi.u32.s32 d1, a1, b1, c1;
```

## 9.7.2. Extended-Precision Integer Arithmetic Instructions

`add.cc`、`addc`、`sub.cc`、`subc`、`mad.cc`、`madc` 指令引用一个隐式指定的条件码寄存器（CC），其中只有一位 carry flag（CC.CF），保存 carry-in/carry-out 或 borrow-in/borrow-out。这些指令支持扩展精度整型加法、减法和乘法。其他指令不能访问条件码，也不支持设置、清除或测试条件码。条件码寄存器不跨调用保存，主要用于直线代码序列中计算扩展精度整型加法、减法和乘法。

扩展精度算术指令包括：

```
add.cc, addc
sub.cc, subc
mad.cc, madc
```

### 9.7.2.1. Extended-Precision Arithmetic Instructions: add.cc

`add.cc`：两个值相加，并输出 carry-out。

**用法**

```
add.cc.type d, a, b;

.type = { .u32, .s32, .u64, .s64 };
```

**指令描述**

执行整型加法，把 carry-out 写入条件码寄存器。

**语义**

```
d = a + b;
```

carry-out 写入 CC.CF。

**注意事项**

没有整型舍入修饰符，没有饱和。无符号和有符号整型行为相同。

**PTX ISA 注意事项**

- 32-bit `add.cc` 在 PTX ISA 1.2 引入；
- 64-bit `add.cc` 在 PTX ISA 4.3 引入。

**目标 ISA 注意事项**

- 32-bit `add.cc` 支持所有目标架构；
- 64-bit `add.cc` 要求 `sm_20` 或更高。

**例子**

```
@p add.cc.u32 x1,y1,z1; // 两个 128-bit 值的扩展精度加法
@p addc.cc.u32 x2,y2,z2;
@p addc.cc.u32 x3,y3,z3;
@p addc.u32 x4,y4,z4;
```

### 9.7.2.2. Extended-Precision Arithmetic Instructions: addc

`addc`：两个值相加，带 carry-in 和可选 carry-out。

**用法**

```
addc{.cc}.type d, a, b;

.type = { .u32, .s32, .u64, .s64 };
```

**指令描述**

执行带 carry-in 的整型加法，可选地把 carry-out 写入条件码寄存器。

**语义**

```
d = a + b + CC.CF;
```

如果指定 `.cc`，carry-out 写入 CC.CF。

**注意事项**

没有整型舍入修饰符，没有饱和。无符号和有符号整型行为相同。

**PTX ISA 注意事项**

- 32-bit `addc` 在 PTX ISA 1.2 引入；
- 64-bit `addc` 在 PTX ISA 4.3 引入。

**目标 ISA 注意事项**

- 32-bit `addc` 支持所有目标架构；
- 64-bit `addc` 要求 `sm_20` 或更高。

**例子**

```
@p add.cc.u32 x1,y1,z1; // 两个 128-bit 值的扩展精度加法
@p addc.cc.u32 x2,y2,z2;
@p addc.cc.u32 x3,y3,z3;
@p addc.u32 x4,y4,z4;
```

### 9.7.2.3. Extended-Precision Arithmetic Instructions: sub.cc

`sub.cc`：两个值相减，并输出 borrow-out。

**用法**

```
sub.cc.type d, a, b;

.type = { .u32, .s32, .u64, .s64 };
```

**指令描述**

执行整型减法，把 borrow-out 写入条件码寄存器。

**语义**

```
d = a - b;
```

borrow-out 写入 CC.CF。

**注意事项**

没有整型舍入修饰符，没有饱和。无符号和有符号整型行为相同。

**PTX ISA 注意事项**

- 32-bit `sub.cc` 在 PTX ISA 1.2 引入；
- 64-bit `sub.cc` 在 PTX ISA 4.3 引入。

**目标 ISA 注意事项**

- 32-bit `sub.cc` 支持所有目标架构；
- 64-bit `sub.cc` 要求 `sm_20` 或更高。

**例子**

```
@p sub.cc.u32 x1,y1,z1; // 两个 128-bit 值的扩展精度减法
@p subc.cc.u32 x2,y2,z2;
@p subc.cc.u32 x3,y3,z3;
@p subc.u32 x4,y4,z4;
```

### 9.7.2.4. Extended-Precision Arithmetic Instructions: subc

`subc`：两个值相减，带 borrow-in 和可选 borrow-out。

**用法**

```
subc{.cc}.type d, a, b;

.type = { .u32, .s32, .u64, .s64 };
```

**指令描述**

执行带 borrow-in 的整型减法，可选地把 borrow-out 写入条件码寄存器。

**语义**

```
d = a - (b + CC.CF);
```

如果指定 `.cc`，borrow-out 写入 CC.CF。

**注意事项**

没有整型舍入修饰符，没有饱和。无符号和有符号整型行为相同。

**PTX ISA 注意事项**

- 32-bit `subc` 在 PTX ISA 1.2 引入；
- 64-bit `subc` 在 PTX ISA 4.3 引入。

**目标 ISA 注意事项**

- 32-bit `subc` 支持所有目标架构；
- 64-bit `subc` 要求 `sm_20` 或更高。

**例子**

```
@p sub.cc.u32 x1,y1,z1; // 两个 128-bit 值的扩展精度减法
@p subc.cc.u32 x2,y2,z2;
@p subc.cc.u32 x3,y3,z3;
@p subc.u32 x4,y4,z4;
```

### 9.7.2.5. Extended-Precision Arithmetic Instructions: mad.cc

`mad.cc`：两个值相乘，取结果高半部分或低半部分，再加第三个值并输出 carry-out。

**用法**

```
mad{.hi,.lo}.cc.type d, a, b, c;

.type = { .u32, .s32, .u64, .s64 };
```

**指令描述**

两个值相乘，取结果的高半部分或低半部分，再加第三个值。结果写入目标寄存器，加法的 carry-out 写入条件码寄存器。

**语义**

```
t = a * b;
d = t<63..32> + c; // .hi
d = t<31..0> + c; // .lo
```

加法的 carry-out 写入 CC.CF。

**注意事项**

通常与 `madc`、`addc` 组合，实现扩展精度多字乘法。示例见 `madc`。

**PTX ISA 注意事项**

- 32-bit `mad.cc` 在 PTX ISA 3.0 引入；
- 64-bit `mad.cc` 在 PTX ISA 4.3 引入。

**目标 ISA 注意事项**

要求 `sm_20` 或更高。

**例子**

```
@p mad.lo.cc.u32 d,a,b,c;
 mad.lo.cc.u32 r,p,q,r;
```

### 9.7.2.6. Extended-Precision Arithmetic Instructions: madc

`madc`：两个值相乘，取结果高半部分或低半部分，再加第三个值，带 carry-in 和可选 carry-out。

**用法**

```
madc{.hi,.lo}{.cc}.type d, a, b, c;

.type = { .u32, .s32, .u64, .s64 };
```

**指令描述**

两个值相乘，取结果的高半部分或低半部分，再加第三个值以及 carry-in。结果写入目标寄存器，可选地把加法的 carry-out 写入条件码寄存器。

**语义**

```
t = a * b;
d = t<63..32> + c + CC.CF; // .hi
d = t<31..0> + c + CC.CF; // .lo
```

如果指定 `.cc`，加法的 carry-out 写入 CC.CF。

**注意事项**

通常与 `mad.cc`、`addc` 组合，实现扩展精度多字乘法。示例如下。

**PTX ISA 注意事项**

- 32-bit `madc` 在 PTX ISA 3.0 引入；
- 64-bit `madc` 在 PTX ISA 4.3 引入。

**目标 ISA 注意事项**

要求 `sm_20` 或更高。

**例子**

```
// 扩展精度乘法：[r3,r2,r1,r0] = [r5,r4] * [r7,r6]
mul.lo.u32 r0,r4,r6; // r0=(r4*r6).[31:0]，无 carry-out
mul.hi.u32 r1,r4,r6; // r1=(r4*r6).[63:32]，无 carry-out
mad.lo.cc.u32 r1,r5,r6,r1; // r1+=(r5*r6).[31:0]，可能 carry-out
madc.hi.u32 r2,r5,r6,0; // r2 =(r5*r6).[63:32]+carry-in，
 // 无 carry-out
mad.lo.cc.u32 r1,r4,r7,r1; // r1+=(r4*r7).[31:0]，可能 carry-out
madc.hi.cc.u32 r2,r4,r7,r2; // r2+=(r4*r7).[63:32]+carry-in，
 // 可能 carry-out
addc.u32 r3,0,0; // r3 = carry-in，无 carry-out
mad.lo.cc.u32 r2,r5,r7,r2; // r2+=(r5*r7).[31:0]，可能 carry-out
madc.hi.u32 r3,r5,r7,r3; // r3+=(r5*r7).[63:32]+carry-in
```

## 9.7.3. Floating-Point Instructions

浮点指令作用于 `.f32`、`.f64` 寄存器操作数和常量立即数。浮点指令包括：

```
testp
copysign
add
sub
mul
fma
mad
div
abs
neg
min
max
rcp
sqrt
rsqrt
sin
cos
lg2
ex2
tanh
```

支持舍入修饰符的指令符合 IEEE-754。双精度指令支持 subnormal 输入和结果。单精度指令在 `sm_20` 及之后目标上默认支持 subnormal 输入和结果；对 `sm_1x` 目标，会把 subnormal 输入和结果 flush 为保留符号的零。单精度指令上可选的 `.ftz` 修饰符用于向后兼容 `sm_1x` 目标：无论目标架构如何，都把 subnormal 输入和结果 flush 为保留符号的零。

单精度 `add`、`sub`、`mul`、`mad` 支持把结果饱和到 `[0.0, 1.0]`，NaN 被 flush 为 +0.0。双精度指令支持 NaN payload（`rcp.approx.ftz.f64` 和 `rsqrt.approx.ftz.f64` 除外，它们把输入 NaN 映射为 canonical NaN）。单精度指令返回未指定的 NaN。注意未来实现可能支持单精度 NaN payload，因此 PTX 程序不应依赖生成的具体单精度 NaN。

表 29 汇总 PTX 的浮点指令。

![表 29：浮点指令汇总](../../all_in_one/9.5/images/ch09/table-9.7.3-summary.png)

### 9.7.3.1. Floating Point Instructions: testp

`testp`：测试浮点属性。

**用法**

```
testp.op.type p, a; // 结果为 .pred

.op = { .finite, .infinite,
 .number, .notanumber,
 .normal, .subnormal };
.type = { .f32, .f64 };
```

**指令描述**

`testp` 测试浮点数的常见属性，返回谓词值：True 为 1，False 为 0。

- `testp.finite`：输入不是 infinity 或 NaN 时为 True；
- `testp.infinite`：输入为正 infinity 或负 infinity 时为 True；
- `testp.number`：输入不是 NaN 时为 True；
- `testp.notanumber`：输入是 NaN 时为 True；
- `testp.normal`：输入是 normal number（不是 NaN、不是 infinity）时为 True；
- `testp.subnormal`：输入是 subnormal number（不是 NaN、不是 infinity）时为 True。

特殊情况：正零和负零都被视为 normal number。

**PTX ISA 注意事项**

PTX ISA 2.0 引入。

**目标 ISA 注意事项**

要求 `sm_20` 或更高。

**例子**

```
testp.notanumber.f32 isnan, f0;
testp.infinite.f64 p, X;
```

### 9.7.3.2. Floating Point Instructions: copysign

`copysign`：把一个输入的符号复制到另一个输入。

**用法**

```
copysign.type d, a, b;

.type = { .f32, .f64 };
```

**指令描述**

把 `a` 的符号位复制到 `b` 的值上，结果返回为 `d`。

**PTX ISA 注意事项**

PTX ISA 2.0 引入。

**目标 ISA 注意事项**

要求 `sm_20` 或更高。

**例子**

```
copysign.f32 x, y, z;
copysign.f64 A, B, C;
```

### 9.7.3.3. Floating Point Instructions: add

`add`：两个浮点值相加。

**用法**

```
add{.rnd}{.ftz}{.sat}.f32 d, a, b;
add{.rnd}{.ftz}.f32x2 d, a, b;
add{.rnd}.f64 d, a, b;

.rnd = { .rn, .rz, .rm, .rp };
```

**指令描述**

执行加法，把结果写入目标寄存器。

对于 `.f32x2` 指令类型，用源操作数中的单精度（`.f32`）值组成输入向量，然后并行相加，在目标中产生 `.f32x2` 结果。`.f32x2` 的 `d`、`a`、`b` 类型为 `.b64`。

**语义**

```
if (type == f32 || type == f64) {
 d = a + b;
} else if (type == f32x2) {
 fA[0] = a[0:31];
 fA[1] = a[32:63];
 fB[0] = b[0:31];
 fB[1] = b[32:63];
 for (i = 0; i < 2; i++) {
 d[i] = fA[i] + fB[i];
 }
}
```

**注意事项**

舍入修饰符：

- `.rn`：尾数 LSB 舍入到最近偶数；
- `.rz`：尾数 LSB 向零舍入；
- `.rm`：尾数 LSB 向负无穷舍入；
- `.rp`：尾数 LSB 向正无穷舍入。

默认舍入修饰符是 `.rn`。注意：带显式舍入修饰符的 `add` 会被代码优化器保守处理；不带舍入修饰符的 `add` 默认 round-to-nearest-even，可能被优化器激进优化。特别地，不带舍入修饰符的 `mul`/`add` 序列可能被优化为目标设备上的 fused-multiply-add 指令。

Subnormal 数：

- `sm_20+`：默认支持 subnormal；`add.ftz.f32`、`add.ftz.f32x2` 把 subnormal 输入和结果 flush 为保留符号的零；
- `sm_1x`：`add.f64` 支持 subnormal；`add.f32` 把 subnormal 输入和结果 flush 为保留符号的零。

饱和修饰符：`add.sat.f32` 把结果钳制到 `[0.0, 1.0]`，NaN 结果 flush 为 `+0.0f`。

**PTX ISA 注意事项**

- PTX ISA 1.0 引入；
- `add.f32x2` 在 PTX ISA 8.6 引入。

**目标 ISA 注意事项**

- `add.f32` 支持所有目标架构；
- `add.f64` 要求 `sm_13` 或更高；
- 舍入修饰符要求：
  - `.rn`、`.rz` 所有目标可用；
  - `.rm`、`.rp`：`add.f64` 要求 `sm_13` 或更高，`add.f32` 要求 `sm_20` 或更高；
- `add.f32x2` 要求 `sm_100` 或更高。

**例子**

```
@p add.rz.ftz.f32 f1,f2,f3;
add.rp.ftz.f32x2 d, a, b;
```

### 9.7.3.4. Floating Point Instructions: sub

`sub`：两个浮点值相减。

**用法**

```
sub{.rnd}{.ftz}{.sat}.f32 d, a, b;
sub{.rnd}{.ftz}.f32x2 d, a, b;
sub{.rnd}.f64 d, a, b;

.rnd = { .rn, .rz, .rm, .rp };
```

**指令描述**

执行减法，把结果写入目标寄存器。`.f32x2` 的输入向量和操作数类型与 `add.f32x2` 相同，结果为并行相减。

**语义**

```
if (type == f32 || type == f64) {
 d = a - b;
} else if (type == f32x2) {
 fA[0] = a[0:31];
 fA[1] = a[32:63];
 fB[0] = b[0:31];
 fB[1] = b[32:63];
 for (i = 0; i < 2; i++) {
 d[i] = fA[i] - fB[i];
 }
}
```

**注意事项**

舍入修饰符、默认 `.rn`、优化器行为、subnormal 处理和 `.sat` 语义与 `add` 相同，只是运算为减法。`sub.sat.f32` 同样钳制到 `[0.0, 1.0]`，NaN 结果 flush 为 `+0.0f`。

**PTX ISA 注意事项**

- PTX ISA 1.0 引入；
- `sub.f32x2` 在 PTX ISA 8.6 引入。

**目标 ISA 注意事项**

- `sub.f32` 支持所有目标；
- `sub.f64` 要求 `sm_13` 或更高；
- `.rm`、`.rp`：`sub.f64` 要求 `sm_13`，`sub.f32` 要求 `sm_20`；
- `sub.f32x2` 要求 `sm_100` 或更高。

**例子**

```
sub.f32 c,a,b;
sub.rn.ftz.f32 f1,f2,f3;
```

### 9.7.3.5. Floating Point Instructions: mul

`mul`：两个浮点值相乘。

**用法**

```
mul{.rnd}{.ftz}{.sat}.f32 d, a, b;
mul{.rnd}{.ftz}.f32x2 d, a, b;
mul{.rnd}.f64 d, a, b;

.rnd = { .rn, .rz, .rm, .rp };
```

**指令描述**

计算两个值的乘积。`.f32x2` 的输入向量和操作数类型与 `add.f32x2` 相同，结果为并行相乘。

**语义**

```
if (type == f32 || type == f64) {
 d = a * b;
} else if (type == f32x2) {
 fA[0] = a[0:31];
 fA[1] = a[32:63];
 fB[0] = b[0:31];
 fB[1] = b[32:63];
 for (i = 0; i < 2; i++) {
 d[i] = fA[i] * fB[i];
 }
}
```

**注意事项**

浮点乘法要求所有操作数大小相同。舍入修饰符、默认 `.rn`、优化器行为、subnormal 处理和 `.sat` 语义与 `add` 相同。`mul.sat.f32` 钳制到 `[0.0, 1.0]`，NaN 结果 flush 为 `+0.0f`。

**PTX ISA 注意事项**

- PTX ISA 1.0 引入；
- `mul.f32x2` 在 PTX ISA 8.6 引入。

**目标 ISA 注意事项**

- `mul.f32` 支持所有目标；
- `mul.f64` 要求 `sm_13` 或更高；
- `.rm`、`.rp`：`mul.f64` 要求 `sm_13`，`mul.f32` 要求 `sm_20`；
- `mul.f32x2` 要求 `sm_100` 或更高。

**例子**

```
mul.ftz.f32 circumf,radius,pi // 单精度乘法
```

### 9.7.3.6. Floating Point Instructions: fma

`fma`：融合乘加。

**用法**

```
fma.rnd{.ftz}{.sat}.f32 d, a, b, c;
fma.rnd{.ftz}.f32x2 d, a, b, c;
fma.rnd.f64 d, a, b, c;

.rnd = { .rn, .rz, .rm, .rp };
```

**指令描述**

执行融合乘加，中间乘积和加法都不损失精度。`.f32x2` 的输入向量和操作数类型与 `add.f32x2` 相同，结果为并行运算。

**语义**

```
if (type == f32 || type == f64) {
 d = a * b + c;
} else if (type == f32x2) {
 fA[0] = a[0:31];
 fA[1] = a[32:63];
 fB[0] = b[0:31];
 fB[1] = b[32:63];
 fC[0] = c[0:31];
 fC[1] = c[32:63];
 for (i = 0; i < 2; i++) {
 d[i] = fA[i] * fB[i] + fC[i];
 }
}
```

**注意事项**

`fma.f32` 以无限精度计算 `a * b`，再以无限精度加 `c`，最后按 `.rnd` 指定的舍入模式舍入到单精度。`fma.f64` 同理，最终舍入到双精度。`fma.f64` 与 `mad.f64` 相同。

舍入修饰符没有默认值，必须显式指定 `.rn`、`.rz`、`.rm`、`.rp` 之一。

Subnormal 处理与 `add` 相同；`fma.ftz.f32`、`fma.ftz.f32x2` 把 subnormal 输入和结果 flush 为保留符号的零。`fma.sat.f32` 钳制到 `[0.0, 1.0]`，NaN 结果 flush 为 `+0.0f`。

**PTX ISA 注意事项**

- `fma.f64` 在 PTX ISA 1.4 引入；
- `fma.f32` 在 PTX ISA 2.0 引入；
- `fma.f32x2` 在 PTX ISA 8.6 引入。

**目标 ISA 注意事项**

- `fma.f32` 要求 `sm_20` 或更高；
- `fma.f64` 要求 `sm_13` 或更高；
- `fma.f32x2` 要求 `sm_100` 或更高。

**例子**

```
 fma.rn.ftz.f32 w,x,y,z;
@p fma.rn.f64 d,a,b,c;
 fma.rp.ftz.f32x2 p,q,r,s;
```

### 9.7.3.7. Floating Point Instructions: mad

`mad`：两个浮点值相乘并加第三个值。

**用法**

```
mad{.ftz}{.sat}.f32 d, a, b, c; // .target sm_1x
mad.rnd{.ftz}{.sat}.f32 d, a, b, c; // .target sm_20
mad.rnd.f64 d, a, b, c; // .target sm_13 及更高

.rnd = { .rn, .rz, .rm, .rp };
```

**指令描述**

两个值相乘并加第三个值，把结果写入目标寄存器。

**语义**

```
d = a*b + c;
```

**注意事项**

对 `.target sm_20` 及更高：

- `mad.f32` 以无限精度计算 `a * b`，再以无限精度加 `c`，最后按 `.rnd` 舍入到单精度；
- `mad.f64` 同理，最终舍入到双精度；
- `mad.{f32,f64}` 与 `fma.{f32,f64}` 相同。

对 `.target sm_1x`：

- `mad.f32` 以双精度计算 `a * b`，然后把尾数截断到 23 位，但保留指数。这与 `mul` 不同：`mul` 的尾数可能舍入，指数会被钳制。例外是 `c = +/-0.0` 时，`mad.f32` 与分开的 `mul` + `add` 结果相同。JIT 编译到 SM 2.0 设备时，`mad.f32` 实现为融合乘加（`fma.rn.ftz.f32`），此时数值结果可能略有不同，不保证向后兼容；
- `mad.f64` 以无限精度计算乘积并加 `c`，再舍入到双精度。

**PTX ISA 注意事项**

PTX ISA 1.0 引入。

**目标 ISA 注意事项**

- `mad.f32` 支持所有目标；`sm_1x` 上无舍入修饰符；
- `mad.f64` 要求 `sm_13` 或更高；
- `sm_20` 及更高的 `mad.f32` 支持舍入修饰符。

**例子**

```
 mad.rn.f32 d,a,b,c;
 mad.lo.s32 r,p,q,r;
```

### 9.7.3.8. Floating Point Instructions: div

`div`：一个浮点值除以另一个浮点值。

**用法**

```
div.approx{.ftz}.f32 d, a, b; // 快速近似除法
div.full{.ftz}.f32 d, a, b; // 全范围近似除法
div.rnd{.ftz}.f32 d, a, b; // 符合 IEEE 754 的舍入
div.rnd.f64 d, a, b; // 符合 IEEE 754 的舍入

.rnd = { .rn, .rz, .rm, .rp };
```

**指令描述**

用 `a` 除以 `b`，把结果存入 `d`。

**语义**

```
d = a / b;
```

**注意事项**

快速近似单精度除法：

- `div.approx.f32` 实现快速近似除法，计算为 `d = a * (1/b)`。当 `|b|` 在 `[2^-126, 2^126]` 内时，最大 ulp 误差为 2。当 `2^126 < |b| < 2^128` 时，如果 `a` 是 infinity，`div.approx.f32` 返回 NaN，否则返回保留符号的零；
- `div.full.f32` 实现相对快速的全范围近似，会缩放操作数以提高精度，但不完全符合 IEEE 754，也不支持舍入修饰符。全输入范围内最大 ulp 误差为 2。

符合 IEEE 754 的舍入除法：舍入修饰符没有默认值，必须显式指定 `.rn`、`.rz`、`.rm`、`.rp`。Subnormal 处理与 `add` 相同；`div.ftz.f32` 把 subnormal 输入和结果 flush 为保留符号的零。

**PTX ISA 注意事项**

- `div.f32`、`div.f64` 在 PTX ISA 1.0 引入；
- 显式 `.approx`、`.full`、`.ftz` 和舍入修饰符在 PTX ISA 1.4 引入；
- PTX ISA 1.4 及以后，必须指定 `.approx`、`.full`、`.rnd` 之一；
- PTX ISA 1.0–1.3 中，`div.f32` 默认 `div.approx.ftz.f32`，`div.f64` 默认 `div.rn.f64`。

**目标 ISA 注意事项**

- `div.approx.f32`、`div.full.f32` 支持所有目标；
- `div.rnd.f32` 要求 `sm_20` 或更高；
- `div.rn.f64` 要求 `sm_13` 或更高，或 `.target map_f64_to_f32`；
- `div.{rz,rm,rp}.f64` 要求 `sm_20` 或更高。

**例子**

```
div.approx.ftz.f32 diam,circum,3.14159;
div.full.ftz.f32 x, y, z;
div.rn.f64 xd, yd, zd;
```

### 9.7.3.9. Floating Point Instructions: abs

`abs`：绝对值。

**用法**

```
abs{.ftz}.f32 d, a;
abs.f64 d, a;
```

**指令描述**

取 `a` 的绝对值，把结果存入 `d`。

**语义**

```
d = |a|;
```

**注意事项**

Subnormal 数：`sm_20+` 默认支持 subnormal，`abs.ftz.f32` 把 subnormal 输入和结果 flush 为保留符号的零；`sm_1x` 上 `abs.f64` 支持 subnormal，`abs.f32` 把 subnormal 输入和结果 flush 为保留符号的零。

`abs.f32` 的 NaN 输入产生未指定 NaN；`abs.f64` 的 NaN 输入原样传递。未来实现可能按 IEEE 754 保留 payload，只修改符号位。

**PTX ISA 注意事项**

PTX ISA 1.0 引入。

**目标 ISA 注意事项**

`abs.f32` 支持所有目标；`abs.f64` 要求 `sm_13` 或更高。

**例子**

```
abs.ftz.f32 x,f0;
```

### 9.7.3.10. Floating Point Instructions: neg

`neg`：算术取负。

**用法**

```
neg{.ftz}.f32 d, a;
neg.f64 d, a;
```

**指令描述**

改变 `a` 的符号，把结果存入 `d`。

**语义**

```
d = -a;
```

**注意事项**

Subnormal 数：`sm_20+` 默认支持 subnormal，`neg.ftz.f32` 把 subnormal 输入和结果 flush 为保留符号的零；`sm_1x` 上 `neg.f64` 支持 subnormal，`neg.f32` 把 subnormal 输入和结果 flush 为保留符号的零。

NaN 输入产生未指定 NaN。未来实现可能按 IEEE 754 保留 payload，只修改符号位。

**PTX ISA 注意事项**

PTX ISA 1.0 引入。

**目标 ISA 注意事项**

`neg.f32` 支持所有目标；`neg.f64` 要求 `sm_13` 或更高。

**例子**

```
neg.ftz.f32 x,f0;
```

### 9.7.3.11. Floating Point Instructions: min

`min`：求给定值的最小值。

**用法**

```
min{.ftz}{.NaN}{.xorsign.abs}.f32 d, a, b;
min{.ftz}{.NaN}{.abs}.f32 d, a, b, c;
min.f64 d, a, b;
```

**指令描述**

把 `a`、`b` 以及可选 `c` 的最小值存入 `d`。

- 指定 `.NaN` 时，如果任一输入是 NaN，结果为 canonical NaN；
- 指定 `.abs` 时，目标 `d` 的幅度是所有输入绝对值的最小值；
- 指定 `.xorsign` 时，目标 `d` 的符号位等于两个输入 `a`、`b` 符号位的 XOR。`.xorsign` 不能用于三输入操作；
- `.xorsign` 要求同时指定 `.abs`。此时 `.xorsign` 在应用 `.abs` 之前考虑两个输入的符号位；
- 如果 `min` 的结果是 NaN，则忽略 `.xorsign` 和 `.abs`。

**语义**

```
def min_num (z, x, y) {
 if (isNaN(x) && isNaN(y)) z = NaN;
 else if (isNaN(x)) z = y;
 else if (isNaN(y)) z = x;
 else z = (x < y) ? x : y; // 注意：此处 -0.0 < +0.0
 return z;
}

def min_nan (z, x, y) {
 if (isNaN(x) || isNaN(y)) z = NaN;
 else z = (x < y) ? x : y;
 return z;
}

def two_inputs_min (z, x, y) {
 if (.NaN) z = min_nan(z, x, y);
 else z = min_num(z, x, y);
 return z;
}

if (.xorsign && !isPresent(c)) {
 xorsign = getSignBit(a) ^ getSignBit(b);
}
if (.abs) {
 a = |a|; b = |b|;
 if (isPresent(c)) c = |c|;
}

d = two_inputs_min(d, a, b)
if (isPresent(c)) d = two_inputs_min(d, d, c)
if (.xorsign && !isPresent(c) && !isNaN(d)) {
 setSignBit(d, xorsign);
}
```

**注意事项**

Subnormal 处理与 `add` 相同。两个输入都为 0.0 时，`+0.0 > -0.0`。

**PTX ISA 注意事项**

- PTX ISA 1.0 引入；
- `min.NaN` 在 7.0 引入；
- `min.xorsign.abs` 在 7.2 引入；
- 三输入 `min` 在 8.8 引入。

**目标 ISA 注意事项**

- `min.f32` 支持所有目标；`min.f64` 要求 `sm_13` 或更高；
- `min.NaN` 要求 `sm_80` 或更高；
- `min.xorsign.abs` 要求 `sm_86` 或更高；
- 三输入 `min` 要求 `sm_100` 或更高。

**例子**

```
@p min.ftz.f32 z,z,x;
 min.f64 a,b,c;
 min.NaN.f32 f0,f1,f2;
 min.xorsign.abs.f32 Rd, Ra, Rb;
```

### 9.7.3.12. Floating Point Instructions: max

`max`：求给定值的最大值。

**用法**

```
max{.ftz}{.NaN}{.xorsign.abs}.f32 d, a, b;
max{.ftz}{.NaN}{.abs}.f32 d, a, b, c;
max.f64 d, a, b;
```

**指令描述**

把 `a`、`b` 以及可选 `c` 的最大值存入 `d`。

`.NaN`、`.abs`、`.xorsign` 的语义与 `min` 对应，只是求最大值；`.xorsign` 不能用于三输入操作，且要求 `.abs`。结果是 NaN 时忽略 `.xorsign` 和 `.abs`。

**语义**

```
def max_num (z, x, y) {
 if (isNaN(x) && isNaN(y)) z = NaN;
 else if (isNaN(x)) z = y;
 else if (isNaN(y)) z = x;
 else z = (x > y) ? x : y; // 注意：此处 +0.0 > -0.0
 return z;
}

def max_nan (z, x, y) {
 if (isNaN(x) || isNaN(y)) z = NaN;
 else z = (x > y) ? x : y;
 return z;
}

def two_inputs_max (z, x, y) {
 if (.NaN) z = max_nan(z, x, y);
 else z = max_num(z, x, y);
 return z;
}

if (.xorsign && !isPresent(c)) {
 xorsign = getSignBit(a) ^ getSignBit(b);
}
if (.abs) {
 a = |a|; b = |b|;
 if (isPresent(c)) c = |c|;
}

d = two_inputs_max(d, a, b)
if (isPresent(c)) d = two_inputs_max(d, d, c)
if (.xorsign && !isPresent(c) && !isNaN(d)) {
 setSignBit(d, xorsign);
}
```

**注意事项**

Subnormal 处理与 `add` 相同。两个输入都为 0.0 时，`+0.0 > -0.0`。

**PTX ISA 注意事项**

- PTX ISA 1.0 引入；
- `max.NaN` 在 7.0 引入；
- `max.xorsign.abs` 在 7.2 引入；
- 三输入 `max` 在 8.8 引入。

**目标 ISA 注意事项**

- `max.f32` 支持所有目标；`max.f64` 要求 `sm_13` 或更高；
- `max.NaN` 要求 `sm_80` 或更高；
- `max.xorsign.abs` 要求 `sm_86` 或更高；
- 三输入 `max` 要求 `sm_100` 或更高。

**例子**

```
max.ftz.f32 f0,f1,f2;
max.f64 a,b,c;
max.NaN.f32 f0,f1,f2;
max.xorsign.abs.f32 Rd, Ra, Rb;
```

### 9.7.3.13. Floating Point Instructions: rcp

`rcp`：求一个值的倒数。

**用法**

```
rcp.approx{.ftz}.f32 d, a; // 快速近似倒数
rcp.rnd{.ftz}.f32 d, a; // 符合 IEEE 754 的舍入
rcp.rnd.f64 d, a; // 符合 IEEE 754 的舍入

.rnd = { .rn, .rz, .rm, .rp };
```

**指令描述**

计算 `1/a`，把结果存入 `d`。

**语义**

```
d = 1 / a;
```

**注意事项**

快速近似单精度倒数：`rcp.approx.f32` 实现快速近似倒数，全输入范围内最大 ulp 误差为 1。

![rcp 特殊值结果](../../all_in_one/9.5/images/ch09/table-9.7.3-rcp.png)

符合 IEEE 754 的舍入：舍入修饰符没有默认值，必须显式指定 `.rn`、`.rz`、`.rm`、`.rp`。Subnormal 处理与 `add` 相同；`rcp.ftz.f32` 把 subnormal 输入和结果 flush 为保留符号的零。

**PTX ISA 注意事项**

- `rcp.f32`、`rcp.f64` 在 PTX ISA 1.0 引入；
- `rcp.rn.f64` 和显式 `.approx`、`.ftz` 在 1.4 引入；
- 通用舍入修饰符在 2.0 加入；
- 1.4 及以后，必须指定 `.approx` 或 `.rnd`；
- 1.0–1.3 中，`rcp.f32` 默认 `rcp.approx.ftz.f32`，`rcp.f64` 默认 `rcp.rn.f64`。

**目标 ISA 注意事项**

- `rcp.approx.f32` 支持所有目标；
- `rcp.rnd.f32` 要求 `sm_20` 或更高；
- `rcp.rn.f64` 要求 `sm_13` 或更高，或 `.target map_f64_to_f32`；
- `rcp.{rz,rm,rp}.f64` 要求 `sm_20` 或更高。

**例子**

```
rcp.approx.ftz.f32 ri,r;
rcp.rn.ftz.f32 xi,x;
rcp.rn.f64 xi,x;
```

### 9.7.3.14. Floating Point Instructions: rcp.approx.ftz.f64

`rcp.approx.ftz.f64`：计算一个值的快速粗略倒数近似。

**用法**

```
rcp.approx.ftz.f64 d, a;
```

**指令描述**

按以下步骤计算快速粗略倒数：

- 取出 `.f64` 操作数 `a` 的最高 32 位，按 1.11.20 IEEE 浮点格式解释（即忽略 `a` 的低 32 位）；
- 使用操作数 `a` 尾数的最高 20 位，计算该值的近似 `.f64` 倒数；
- 把得到的 1.11.20 格式 32 位结果放入目标 `d` 的最高 32 位；
- 把 `.f64` 目标 `d` 的低 32 位尾数清零。

**语义**

```
tmp = a[63:32]; // a 的高字，1.11.20 格式
d[63:32] = 1.0 / tmp;
d[31:0] = 0x00000000;
```

**注意事项**

输入 NaN 映射为编码 `0x7fffffff00000000` 的 canonical NaN。Subnormal 输入和结果 flush 为保留符号的零。

![rcp.approx.ftz.f64 特殊值结果](../../all_in_one/9.5/images/ch09/table-9.7.3-rcp-approx-f64.png)

**PTX ISA 注意事项**

PTX ISA 2.1 引入。

**目标 ISA 注意事项**

要求 `sm_20` 或更高。

**例子**

```
rcp.approx.ftz.f64 xi,x;
```

### 9.7.3.15. Floating Point Instructions: sqrt

`sqrt`：求一个值的平方根。

**用法**

```
sqrt.approx{.ftz}.f32 d, a; // 快速近似平方根
sqrt.rnd{.ftz}.f32 d, a; // 符合 IEEE 754 的舍入
sqrt.rnd.f64 d, a; // 符合 IEEE 754 的舍入

.rnd = { .rn, .rz, .rm, .rp };
```

**指令描述**

计算 `sqrt(a)`，把结果存入 `d`。

**语义**

```
d = sqrt(a);
```

**注意事项**

`sqrt.approx.f32` 实现快速近似平方根，在整个正有限浮点范围内的最大相对误差为 2^-23。各种 corner case 输入的结果见下表：

![sqrt 特殊值结果](../../all_in_one/9.5/images/ch09/table-9.7.3-sqrt.png)

符合 IEEE 754 的舍入：舍入修饰符没有默认值，必须显式指定 `.rn`、`.rz`、`.rm`、`.rp`。Subnormal 处理与 `add` 相同；`sqrt.ftz.f32` 把 subnormal 输入和结果 flush 为保留符号的零。

**PTX ISA 注意事项**

- `sqrt.f32`、`sqrt.f64` 在 PTX ISA 1.0 引入；
- `sqrt.rn.f64` 和显式 `.approx`、`.ftz` 在 1.4 引入；
- 通用舍入修饰符在 2.0 加入；
- 1.4 及以后，必须指定 `.approx` 或 `.rnd`；
- 1.0–1.3 中，`sqrt.f32` 默认 `sqrt.approx.ftz.f32`，`sqrt.f64` 默认 `sqrt.rn.f64`。

**目标 ISA 注意事项**

- `sqrt.approx.f32` 支持所有目标；
- `sqrt.rnd.f32` 要求 `sm_20` 或更高；
- `sqrt.rn.f64` 要求 `sm_13` 或更高，或 `.target map_f64_to_f32`；
- `sqrt.{rz,rm,rp}.f64` 要求 `sm_20` 或更高。

**例子**

```
sqrt.approx.ftz.f32 r,x;
sqrt.rn.ftz.f32 r,x;
sqrt.rn.f64 r,x;
```

### 9.7.3.16. Floating Point Instructions: rsqrt

`rsqrt`：求一个值的平方根倒数。

**用法**

```
rsqrt.approx{.ftz}.f32 d, a;
rsqrt.approx.f64 d, a;
```

**指令描述**

计算 `1/sqrt(a)`，把结果存入 `d`。

**语义**

```
d = 1/sqrt(a);
```

**注意事项**

`rsqrt.approx` 实现平方根倒数的近似。`rsqrt.f32` 在整个正有限浮点范围内的最大相对误差为 2^-22.9。

Subnormal 处理与 `add` 相同；`rsqrt.ftz.f32` 把 subnormal 输入和结果 flush 为保留符号的零。注意 `rsqrt.approx.f64` 由软件模拟，速度相对较慢。

![rsqrt 特殊值结果](../../all_in_one/9.5/images/ch09/table-9.7.3-rsqrt.png)

**PTX ISA 注意事项**

- `rsqrt.f32`、`rsqrt.f64` 在 PTX ISA 1.0 引入；
- 显式 `.approx`、`.ftz` 在 1.4 引入；
- 1.4 及以后，必须指定 `.approx`；
- 1.0–1.3 中，`rsqrt.f32` 默认 `rsqrt.approx.ftz.f32`，`rsqrt.f64` 默认 `rsqrt.approx.f64`。

**目标 ISA 注意事项**

`rsqrt.f32` 支持所有目标；`rsqrt.f64` 要求 `sm_13` 或更高。

**例子**

```
rsqrt.approx.ftz.f32 isr, x;
rsqrt.approx.f64 ISR, X;
```

### 9.7.3.17. Floating Point Instructions: rsqrt.approx.ftz.f64

`rsqrt.approx.ftz.f64`：计算一个值的平方根倒数近似。

**用法**

```
rsqrt.approx.ftz.f64 d, a;
```

**指令描述**

计算双精度（`.f64`）平方根倒数近似。双精度目标 `d` 的最低 32 位全为零。

**语义**

```
tmp = a[63:32]; // a 的高字，1.11.20 格式
d[63:32] = 1.0 / sqrt(tmp);
d[31:0] = 0x00000000;
```

**注意事项**

输入 NaN 映射为编码 `0x7fffffff00000000` 的 canonical NaN。Subnormal 输入和结果 flush 为保留符号的零。

![rsqrt.approx.ftz.f64 特殊值结果](../../all_in_one/9.5/images/ch09/table-9.7.3-rsqrt-approx-f64.png)

**PTX ISA 注意事项**

PTX ISA 4.0 引入。

**目标 ISA 注意事项**

要求 `sm_20` 或更高。

**例子**

```
rsqrt.approx.ftz.f64 xi,x;
```

### 9.7.3.18. Floating Point Instructions: sin

`sin`：求一个值的正弦。

**用法**

```
sin.approx{.2pi}{.ftz}.f32 d, a;
```

**指令描述**

求角度 `a` 的正弦。默认 `a` 以弧度为单位。指定 `.2pi` 限定符时，输入操作数 `a` 按 cycles 解释，即归一化域中 1.0 表示一整圈；指定 `.2pi` 时必须同时指定 `.ftz`。

**语义**

```
d = sin(a);
```

**注意事项**

`sin.approx.f32` 实现快速正弦近似。

![sin 特殊值结果](../../all_in_one/9.5/images/ch09/table-9.7.3-sin.png)

输入范围上的最大绝对误差：

- 弧度输入：

![sin 弧度输入误差](../../all_in_one/9.5/images/ch09/table-9.7.3-sin-range-1.png)

- cycles 输入（`sin` 带 `.2pi`）：

![sin cycles 输入误差](../../all_in_one/9.5/images/ch09/table-9.7.3-sin-range-2.png)

弧度输入超出 `[-100pi .. +100pi]`、cycles 输入超出 `[-50 .. +50]` 时，只提供 best effort，不保证误差。

Subnormal 数：`sm_20+` 默认支持 subnormal，`sin.ftz.f32` 把 subnormal 输入和结果 flush 为保留符号的零；`sm_1x` 同样 flush 为保留符号的零。

**PTX ISA 注意事项**

- `sin.f32` 在 PTX ISA 1.0 引入；
- 显式 `.approx`、`.ftz` 在 1.4 引入；
- 1.4 及以后，必须指定 `.approx`；
- 1.0–1.3 中，`sin.f32` 默认 `sin.approx.ftz.f32`；
- `.2pi` 限定符在 PTX ISA 9.5 引入。

**目标 ISA 注意事项**

支持所有目标架构。

**例子**

```
sin.approx.ftz.f32 sa, a;
sin.approx.2pi.ftz.f32 sb, b;
```

### 9.7.3.19. Floating Point Instructions: cos

`cos`：求一个值的余弦。

**用法**

```
cos.approx{.2pi}{.ftz}.f32 d, a;
```

**指令描述**

求角度 `a` 的余弦。默认 `a` 以弧度为单位；指定 `.2pi` 时按 cycles 解释，1.0 表示一整圈，且必须同时指定 `.ftz`。

**语义**

```
d = cos(a);
```

**注意事项**

`cos.approx.f32` 实现快速余弦近似。

![cos 特殊值结果](../../all_in_one/9.5/images/ch09/table-9.7.3-cos.png)

输入范围上的最大绝对误差：

- 弧度输入：

![cos 弧度输入误差](../../all_in_one/9.5/images/ch09/table-9.7.3-cos-range-1.png)

- cycles 输入（`cos` 带 `.2pi`）：

![cos cycles 输入误差](../../all_in_one/9.5/images/ch09/table-9.7.3-cos-range-2.png)

弧度输入超出 `[-100pi .. +100pi]`、cycles 输入超出 `[-50 .. +50]` 时，只提供 best effort，不保证误差。

Subnormal 处理与 `sin` 相同。

**PTX ISA 注意事项**

- `cos.f32` 在 PTX ISA 1.0 引入；
- 显式 `.approx`、`.ftz` 在 1.4 引入；
- 1.4 及以后，必须指定 `.approx`；
- 1.0–1.3 中，`cos.f32` 默认 `cos.approx.ftz.f32`；
- `.2pi` 限定符在 PTX ISA 9.5 引入。

**目标 ISA 注意事项**

支持所有目标架构。

**例子**

```
cos.approx.ftz.f32 ca, a;
cos.approx.2pi.ftz.f32 cb, b;
```

### 9.7.3.20. Floating Point Instructions: lg2

`lg2`：求一个值的以 2 为底的对数。

**用法**

```
lg2.approx{.ftz}.f32 d, a;
```

**指令描述**

计算 `log2(a)`。

**语义**

```
d = log(a) / log(2);
```

**注意事项**

`lg2.approx.f32` 实现快速 `log2(a)` 近似。当输入在 `(0.5, 2)` 范围内时，最大绝对误差为 2^-22；对该区间外的正有限输入，最大相对误差为 2^-22。

Subnormal 处理与 `sin` 相同；`lg2.ftz.f32` 把 subnormal 输入和结果 flush 为保留符号的零。

![lg2 特殊值结果](../../all_in_one/9.5/images/ch09/table-9.7.3-lg2.png)

**PTX ISA 注意事项**

- `lg2.f32` 在 PTX ISA 1.0 引入；
- 显式 `.approx`、`.ftz` 在 1.4 引入；
- 1.4 及以后，必须指定 `.approx`；
- 1.0–1.3 中，`lg2.f32` 默认 `lg2.approx.ftz.f32`。

**目标 ISA 注意事项**

支持所有目标架构。

**例子**

```
lg2.approx.ftz.f32 la, a;
```

### 9.7.3.21. Floating Point Instructions: ex2

`ex2`：求一个值的以 2 为底的指数。

**用法**

```
ex2.approx{.ftz}.f32 d, a;
```

**指令描述**

计算 2 的 `a` 次幂。

**语义**

```
d = 2 ^ a;
```

**注意事项**

`ex2.approx.f32` 实现快速 `2^a` 近似。全输入范围内，相对正确舍入结果的最大 ulp 误差为 2 ulp。

Subnormal 处理与 `sin` 相同；`ex2.ftz.f32` 把 subnormal 输入和结果 flush 为保留符号的零。

![ex2 特殊值结果](../../all_in_one/9.5/images/ch09/table-9.7.3-ex2.png)

**PTX ISA 注意事项**

- `ex2.f32` 在 PTX ISA 1.0 引入；
- 显式 `.approx`、`.ftz` 在 1.4 引入；
- 1.4 及以后，必须指定 `.approx`；
- 1.0–1.3 中，`ex2.f32` 默认 `ex2.approx.ftz.f32`。

**目标 ISA 注意事项**

支持所有目标架构。

**例子**

```
ex2.approx.ftz.f32 xa, a;
```

### 9.7.3.22. Floating Point Instructions: tanh

`tanh`：求一个值的双曲正切（输入以弧度为单位）。

**用法**

```
tanh.approx.f32 d, a;
```

**指令描述**

计算 `a` 的双曲正切。操作数 `d`、`a` 的类型为 `.f32`。

**语义**

```
d = tanh(a);
```

**注意事项**

`tanh.approx.f32` 实现 FP32 双曲正切的快速近似。各种 corner case 输入的结果见下表：

![tanh 特殊值结果](../../all_in_one/9.5/images/ch09/table-9.7.3-tanh.png)

整个浮点范围内的最大相对误差为 2^-11。支持 subnormal 数。

**PTX ISA 注意事项**

PTX ISA 7.0 引入。

**目标 ISA 注意事项**

要求 `sm_75` 或更高。

**例子**

```
tanh.approx.f32 ta, a;
```

## 9.7.4. Half Precision Floating-Point Instructions

半精度浮点指令作用于 `.f16` 和 `.f16x2` 寄存器操作数。半精度浮点指令包括：

```
add
sub
mul
fma
neg
abs
min
max
tanh
ex2
```

半精度 `add`、`sub`、`mul`、`fma` 支持把结果饱和到 `[0.0, 1.0]`，NaN 被 flush 为 +0.0。半精度指令返回未指定的 NaN。

### 9.7.4.1. Half Precision Floating Point Instructions: add

`add`：两个半精度值相加。

**用法**

```
add{.rnd}{.ftz}{.sat}.f16 d, a, b;
add{.rnd}{.ftz}{.sat}.f16x2 d, a, b;

add{.rnd}.bf16 d, a, b;
add{.rnd}.bf16x2 d, a, b;

.rnd = { .rn };
```

**指令描述**

执行加法，把结果写入目标寄存器。`.f16x2`、`.bf16x2` 用源操作数的半字值组成输入向量，并行相加。

操作数类型：`.f16` 为 `.f16` 或 `.b16`；`.f16x2` 为 `.b32`；`.bf16` 为 `.b16`；`.bf16x2` 为 `.b32`。

**语义**

```
if (type == f16 || type == bf16) {
 d = a + b;
} else if (type == f16x2 || type == bf16x2) {
 fA[0] = a[0:15];
 fA[1] = a[16:31];
 fB[0] = b[0:15];
 fB[1] = b[16:31];
 for (i = 0; i < 2; i++) {
 d[i] = fA[i] + fB[i];
 }
}
```

**注意事项**

舍入修饰符只有 `.rn`（尾数 LSB 舍入到最近偶数），默认 `.rn`。带显式舍入修饰符的 `add` 会被优化器保守处理；不带修饰符的 `add` 可能被激进优化，`mul`/`add` 序列可能被合并为 fused-multiply-add。

默认支持 subnormal；`add.ftz.{f16, f16x2}` 把 subnormal 输入和结果 flush 为保留符号的零。

`add.sat.{f16, f16x2}` 把结果钳制到 `[0.0, 1.0]`，NaN 结果 flush 为 `+0.0f`。

**PTX ISA 注意事项**

- PTX ISA 4.2 引入；
- `add{.rnd}.bf16`、`add{.rnd}.bf16x2` 在 PTX ISA 7.8 引入。

**目标 ISA 注意事项**

- 要求 `sm_53` 或更高；
- `add{.rnd}.bf16`、`add{.rnd}.bf16x2` 要求 `sm_90` 或更高。

**例子**

```
// 标量 f16 加法
add.f16 d0, a0, b0;
add.rn.f16 d1, a1, b1;
add.bf16 bd0, ba0, bb0;
add.rn.bf16 bd1, ba1, bb1;

// SIMD f16 加法
cvt.rn.f16.f32 h0, f0;
cvt.rn.f16.f32 h1, f1;
cvt.rn.f16.f32 h2, f2;
cvt.rn.f16.f32 h3, f3;
mov.b32 p1, {h0, h1}; // 把两个 f16 pack 成 32-bit f16x2
mov.b32 p2, {h2, h3}; // 把两个 f16 pack 成 32-bit f16x2
add.f16x2 p3, p1, p2; // SIMD f16x2 加法

// SIMD bf16 加法
cvt.rn.bf16x2.f32 p4, f4, f5; // 把两个 f32 转成 packed bf16x2
cvt.rn.bf16x2.f32 p5, f6, f7; // 把两个 f32 转成 packed bf16x2
add.bf16x2 p6, p4, p5; // SIMD bf16x2 加法

// SIMD fp16 加法
ld.global.b32 f0, [addr]; // 加载包含 packed f16x2 的 32 bit
ld.global.b32 f1, [addr + 4]; // 加载包含 packed f16x2 的 32 bit
add.f16x2 f2, f0, f1; // SIMD f16x2 加法

ld.global.b32 f3, [addr + 8]; // 加载包含 packed bf16x2 的 32 bit
ld.global.b32 f4, [addr + 12]; // 加载包含 packed bf16x2 的 32 bit
add.bf16x2 f5, f3, f4; // SIMD bf16x2 加法
```

### 9.7.4.2. Half Precision Floating Point Instructions: sub

`sub`：两个半精度值相减。

**用法**

```
sub{.rnd}{.ftz}{.sat}.f16 d, a, b;
sub{.rnd}{.ftz}{.sat}.f16x2 d, a, b;

sub{.rnd}.bf16 d, a, b;
sub{.rnd}.bf16x2 d, a, b;

.rnd = { .rn };
```

**指令描述**

执行减法，把结果写入目标寄存器。`.f16x2`、`.bf16x2` 的输入向量半字并行相减。操作数类型与 `add` 相同。

**语义**

```
if (type == f16 || type == bf16) {
 d = a - b;
} else if (type == f16x2 || type == bf16x2) {
 fA[0] = a[0:15];
 fA[1] = a[16:31];
 fB[0] = b[0:15];
 fB[1] = b[16:31];
 for (i = 0; i < 2; i++) {
 d[i] = fA[i] - fB[i];
 }
}
```

**注意事项**

舍入修饰符只有 `.rn`，默认 `.rn`。优化器行为与 `add` 相同，`mul`/`sub` 序列可能被合并为 fused-multiply-add。默认支持 subnormal；`sub.ftz.{f16, f16x2}` flush subnormal。`sub.sat.{f16, f16x2}` 钳制到 `[0.0, 1.0]`，NaN flush 为 `+0.0f`。

**PTX ISA 注意事项**

- PTX ISA 4.2 引入；
- `sub{.rnd}.bf16`、`sub{.rnd}.bf16x2` 在 PTX ISA 7.8 引入。

**目标 ISA 注意事项**

- 要求 `sm_53` 或更高；
- bf16 变体要求 `sm_90` 或更高。

**例子**

```
sub.f16 d0, a0, b0;
sub.rn.f16 d1, a1, b1;
sub.bf16 bd0, ba0, bb0;
sub.rn.bf16 bd1, ba1, bb1;

cvt.rn.f16.f32 h0, f0;
cvt.rn.f16.f32 h1, f1;
mov.b32 p1, {h0, h1};
mov.b32 p2, {h1, h0};
sub.f16x2 p3, p1, p2;
```

### 9.7.4.3. Half Precision Floating Point Instructions: mul

`mul`：两个半精度值相乘。

**用法**

```
mul{.rnd}{.ftz}{.sat}.f16 d, a, b;
mul{.rnd}{.ftz}{.sat}.f16x2 d, a, b;

mul{.rnd}.bf16 d, a, b;
mul{.rnd}.bf16x2 d, a, b;

.rnd = { .rn };
```

**指令描述**

执行乘法，把结果写入目标寄存器。`.f16x2`、`.bf16x2` 的输入向量半字并行相乘。操作数类型与 `add` 相同。

**语义**

```
if (type == f16 || type == bf16) {
 d = a * b;
} else if (type == f16x2 || type == bf16x2) {
 fA[0] = a[0:15];
 fA[1] = a[16:31];
 fB[0] = b[0:15];
 fB[1] = b[16:31];
 for (i = 0; i < 2; i++) {
 d[i] = fA[i] * fB[i];
 }
}
```

**注意事项**

舍入修饰符只有 `.rn`，默认 `.rn`。优化器行为与 `add` 相同。默认支持 subnormal；`mul.ftz.{f16, f16x2}` flush subnormal。`mul.sat.{f16, f16x2}` 钳制到 `[0.0, 1.0]`，NaN flush 为 `+0.0f`。

**PTX ISA 注意事项**

- PTX ISA 4.2 引入；
- bf16 变体在 PTX ISA 7.8 引入。

**目标 ISA 注意事项**

- 要求 `sm_53` 或更高；
- bf16 变体要求 `sm_90` 或更高。

**例子**

```
mul.f16 d0, a0, b0;
mul.rn.f16 d1, a1, b1;
mul.bf16 bd0, ba0, bb0;
mul.rn.bf16 bd1, ba1, bb1;

ld.global.b32 f0, [addr];
ld.global.b32 f1, [addr + 4];
mul.f16x2 f2, f0, f1;
```

### 9.7.4.4. Half Precision Floating Point Instructions: fma

`fma`：半精度融合乘加。

**用法**

```
fma.rnd{.ftz}{.sat}.f16 d, a, b, c;
fma.rnd{.ftz}{.sat}.f16x2 d, a, b, c;
fma.rnd{.ftz}.relu.f16 d, a, b, c;
fma.rnd{.ftz}.relu.f16x2 d, a, b, c;
fma.rnd{.relu}.bf16 d, a, b, c;
fma.rnd{.relu}.bf16x2 d, a, b, c;
fma.rnd.oob.{relu}.type d, a, b, c;

.rnd = { .rn };
```

**指令描述**

执行融合乘加，中间乘积和加法不损失精度。`.f16x2`、`.bf16x2` 的半字操作数并行运算。操作数类型与 `add` 相同（`c` 也一样）。

**语义**

```
if (type == f16 || type == bf16) {
 d = a * b + c;
} else if (type == f16x2 || type == bf16x2) {
 fA[0] = a[0:15];
 fA[1] = a[16:31];
 fB[0] = b[0:15];
 fB[1] = b[16:31];
 fC[0] = c[0:15];
 fC[1] = c[16:31];
 for (i = 0; i < 2; i++) {
 d[i] = fA[i] * fB[i] + fC[i];
 }
}
```

**注意事项**

舍入修饰符只有 `.rn`，默认 `.rn`。默认支持 subnormal；`fma.ftz.{f16, f16x2}` flush subnormal。

- `fma.sat.{f16, f16x2}` 钳制到 `[0.0, 1.0]`，NaN 结果 flush 为 `+0.0f`；
- `fma.relu.{f16, f16x2, bf16, bf16x2}` 在结果为负时钳制为 0，NaN 结果转为 canonical NaN；
- `fma.oob.{f16, f16x2, bf16, bf16x2}` 在任一操作数是 OOB NaN（定义见 Tensors）时把结果钳制为 0。对特殊 NaN 的测试和强制结果为 `+0.0` 会对两个 SIMD 操作分别执行。

**PTX ISA 注意事项**

- PTX ISA 4.2 引入；
- `fma.relu.{f16, f16x2}`、`fma{.relu}.{bf16, bf16x2}` 在 7.0 引入；
- `.oob` 修饰符在 8.1 引入。

**目标 ISA 注意事项**

- 要求 `sm_53` 或更高；
- `fma.relu` 和 bf16 变体要求 `sm_80` 或更高；
- `fma{.oob}` 要求 `sm_90` 或更高。

**例子**

```
fma.rn.f16 d0, a0, b0, c0;
fma.rn.relu.f16 d1, a1, b1, c1;
fma.rn.oob.f16 d1, a1, b1, c1;
fma.rn.oob.relu.f16 d1, a1, b1, c1;

fma.rn.bf16 d1, a1, b1, c1;
fma.rn.relu.bf16 d1, a1, b1, c1;
fma.rn.oob.bf16 d1, a1, b1, c1;

cvt.rn.f16.f32 h0, f0;
cvt.rn.f16.f32 h1, f1;
mov.b32 p1, {h0, h1};
mov.b32 p2, {h1, h0};
fma.rn.f16x2 p3, p1, p2, p2;
fma.rn.relu.f16x2 p3, p1, p2, p2;
fma.rn.oob.f16x2 p3, p1, p2, p2;
fma.rn.oob.relu.f16x2 p3, p1, p2, p2;
```

### 9.7.4.5. Half Precision Floating Point Instructions: neg

`neg`：半精度算术取负。

**用法**

```
neg{.ftz}.f16 d, a;
neg{.ftz}.f16x2 d, a;
neg.bf16 d, a;
neg.bf16x2 d, a;
```

**指令描述**

改变 `a` 的符号，把结果存入 `d`。`.f16x2`、`.bf16x2` 的半字操作数并行取负。操作数类型：`.f16`/`.bf16` 为 `.f16`/`.b16`；`.f16x2`/`.bf16x2` 为 `.b32`。

**语义**

```
if (type == f16 || type == bf16) {
 d = -a;
} else if (type == f16x2 || type == bf16x2) {
 fA[0] = a[0:15];
 fA[1] = a[16:31];
 for (i = 0; i < 2; i++) {
 d[i] = -fA[i];
 }
}
```

**注意事项**

默认支持 subnormal；`neg.ftz.{f16, f16x2}` flush subnormal。NaN 输入产生未指定 NaN；未来实现可能按 IEEE 754 保留 payload，只修改符号位。

**PTX ISA 注意事项**

- PTX ISA 6.0 引入；
- `neg.bf16`、`neg.bf16x2` 在 7.0 引入。

**目标 ISA 注意事项**

- 要求 `sm_53` 或更高；
- bf16 变体要求 `sm_80` 或更高。

**例子**

```
neg.ftz.f16 x,f0;
neg.bf16 x,b0;
neg.bf16x2 x1,b1;
```

### 9.7.4.6. Half Precision Floating Point Instructions: abs

`abs`：半精度绝对值。

**用法**

```
abs{.ftz}.f16 d, a;
abs{.ftz}.f16x2 d, a;
abs.bf16 d, a;
abs.bf16x2 d, a;
```

**指令描述**

取 `a` 的绝对值，把结果存入 `d`。`.f16x2`、`.bf16x2` 的半字操作数并行计算绝对值。操作数类型与 `neg` 相同。

**语义**

```
if (type == f16 || type == bf16) {
 d = |a|;
} else if (type == f16x2 || type == bf16x2) {
 fA[0] = a[0:15];
 fA[1] = a[16:31];
 for (i = 0; i < 2; i++) {
 d[i] = |fA[i]|;
 }
}
```

**注意事项**

默认支持 subnormal；`abs.ftz.{f16, f16x2}` flush subnormal。NaN 输入产生未指定 NaN；未来实现可能只修改符号位。

**PTX ISA 注意事项**

- PTX ISA 6.5 引入；
- bf16 变体在 7.0 引入。

**目标 ISA 注意事项**

- 要求 `sm_53` 或更高；
- bf16 变体要求 `sm_80` 或更高。

**例子**

```
abs.ftz.f16 x,f0;
abs.bf16 x,b0;
abs.bf16x2 x1,b1;
```

### 9.7.4.7. Half Precision Floating Point Instructions: min

`min`：两个半精度值的最小值。

**用法**

```
min{.ftz}{.NaN}{.xorsign.abs}.f16 d, a, b;
min{.ftz}{.NaN}{.xorsign.abs}.f16x2 d, a, b;
min{.NaN}{.xorsign.abs}.bf16 d, a, b;
min{.NaN}{.xorsign.abs}.bf16x2 d, a, b;
```

**指令描述**

把 `a`、`b` 的最小值存入 `d`。`.f16x2`、`.bf16x2` 的半字操作数并行处理。

指定 `.NaN` 时，任一输入为 NaN 则结果为 canonical NaN。指定 `.abs` 时，目标幅度是两个输入绝对值的较小者。指定 `.xorsign` 时，目标符号位等于两个输入符号位的 XOR；`.abs` 和 `.xorsign` 必须同时指定，`.xorsign` 在应用 `.abs` 前考虑两个输入的符号位。结果是 NaN 时忽略 `.xorsign` 和 `.abs`。

**语义**

```
if (type == f16 || type == bf16) {
 if (.xorsign) {
 xorsign = getSignBit(a) ^ getSignBit(b);
 if (.abs) {
 a = |a|;
 b = |b|;
 }
 }
 if (isNaN(a) && isNaN(b)) d = NaN;
 if (.NaN && (isNaN(a) || isNaN(b))) d = NaN;
 else if (isNaN(a)) d = b;
 else if (isNaN(b)) d = a;
 else d = (a < b) ? a : b;
 if (.xorsign && !isNaN(d)) {
 setSignBit(d, xorsign);
 }
} else if (type == f16x2 || type == bf16x2) {
 fA[0] = a[0:15];
 fA[1] = a[16:31];
 fB[0] = b[0:15];
 fB[1] = b[16:31];
 for (i = 0; i < 2; i++) {
 if (.xorsign) {
 xorsign = getSignBit(fA[i]) ^ getSignBit(fB[i]);
 if (.abs) {
 fA[i] = |fA[i]|;
 fB[i] = |fB[i]|;
 }
 }
 if (isNaN(fA[i]) && isNaN(fB[i])) d[i] = NaN;
 if (.NaN && (isNaN(fA[i]) || isNaN(fB[i]))) d[i] = NaN;
 else if (isNaN(fA[i])) d[i] = fB[i];
 else if (isNaN(fB[i])) d[i] = fA[i];
 else d[i] = (fA[i] < fB[i]) ? fA[i] : fB[i];
 if (.xorsign && !isNaN(d[i])) {
 setSignBit(d[i], xorsign);
 }
 }
}
```

**注意事项**

默认支持 subnormal；`min.ftz.{f16, f16x2}` flush subnormal。两个输入都是 0.0 时，`+0.0 > -0.0`。

**PTX ISA 注意事项**

- PTX ISA 7.0 引入；
- `min.xorsign` 在 7.2 引入。

**目标 ISA 注意事项**

- 要求 `sm_80` 或更高；
- `min.xorsign.abs` 要求 `sm_86` 或更高。

**例子**

```
min.ftz.f16 h0,h1,h2;
min.f16x2 b0,b1,b2;
min.NaN.f16x2 b0,b1,b2;
min.bf16 h0, h1, h2;
min.NaN.bf16x2 b0, b1, b2;
min.xorsign.abs.bf16 Rd, Ra, Rb;
```

### 9.7.4.8. Half Precision Floating Point Instructions: max

`max`：两个半精度值的最大值。

**用法**

```
max{.ftz}{.NaN}{.xorsign.abs}.f16 d, a, b;
max{.ftz}{.NaN}{.xorsign.abs}.f16x2 d, a, b;
max{.NaN}{.xorsign.abs}.bf16 d, a, b;
max{.NaN}{.xorsign.abs}.bf16x2 d, a, b;
```

**指令描述**

把 `a`、`b` 的最大值存入 `d`。`.NaN`、`.abs`、`.xorsign` 语义与 `min` 对应，只是求最大值；`.xorsign` 不能单独使用，必须与 `.abs` 一起。

**语义**

与 `min` 相同，只是把比较改为 `(a > b)` / `(fA[i] > fB[i])`。

**注意事项**

默认支持 subnormal；`max.ftz.{f16, f16x2}` flush subnormal。两个输入都是 0.0 时，`+0.0 > -0.0`。

**PTX ISA 注意事项**

- PTX ISA 7.0 引入；
- `max.xorsign.abs` 在 7.2 引入。

**目标 ISA 注意事项**

- 要求 `sm_80` 或更高；
- `max.xorsign.abs` 要求 `sm_86` 或更高。

**例子**

```
max.ftz.f16 h0,h1,h2;
max.f16x2 b0,b1,b2;
max.NaN.f16x2 b0,b1,b2;
max.xorsign.abs.f16 Rd, Ra, Rb;
max.bf16 h0, h1, h2;
max.NaN.bf16x2 b0, b1, b2;
max.xorsign.abs.bf16x2 Rd, Ra, Rb;
```

### 9.7.4.9. Half Precision Floating Point Instructions: tanh

`tanh`：半精度双曲正切（输入以弧度为单位）。

**用法**

```
tanh.approx.type d, a;

.type = {.f16, .f16x2, .bf16, .bf16x2}
```

**指令描述**

计算 `a` 的双曲正切。`.f16x2`/`.bf16x2` 的半字操作数并行计算并打包。操作数类型：`.f16` 为 `.f16`/`.b16`；`.f16x2` 为 `.f16x2`/`.b32`；`.bf16` 为 `.b16`；`.bf16x2` 为 `.b32`。

**语义**

```
if (.type == .f16 || .type == .bf16) {
 d = tanh(a)
} else if (.type == .f16x2 || .type == .bf16x2) {
 fA[0] = a[0:15];
 fA[1] = a[16:31];
 d[0] = tanh(fA[0])
 d[1] = tanh(fA[1])
}
```

**注意事项**

`tanh.approx` 在目标格式中实现近似双曲正切。Corner case 输入的结果见下表：

![tanh 半精度特殊值结果](../../all_in_one/9.5/images/ch09/table-9.7.4-tanh.png)

`.f16` 类型的最大绝对误差为 2^-10.987，`.bf16` 为 2^-8。支持 subnormal。

**PTX ISA 注意事项**

- PTX ISA 7.0 引入；
- `tanh.approx.{bf16/bf16x2}` 在 7.8 引入。

**目标 ISA 注意事项**

- 要求 `sm_75` 或更高；
- bf16 变体要求 `sm_90` 或更高。

**例子**

```
tanh.approx.f16 h1, h0;
tanh.approx.f16x2 hd1, hd0;
tanh.approx.bf16 b1, b0;
tanh.approx.bf16x2 hb1, hb0;
```

### 9.7.4.10. Half Precision Floating Point Instructions: ex2

`ex2`：半精度以 2 为底的指数。

**用法**

```
ex2.approx.atype d, a;
ex2.approx.ftz.btype d, a;

.atype = { .f16, .f16x2}
.btype = { .bf16, .bf16x2}
```

**指令描述**

计算 2 的 `a` 次幂。`.f16x2`/`.bf16x2` 的半字操作数并行计算并打包。操作数类型与 `tanh` 相同。

**语义**

```
if (.type == .f16 || .type == .bf16) {
 d = 2 ^ a
} else if (.type == .f16x2 || .type == .bf16x2) {
 fA[0] = a[0:15];
 fA[1] = a[16:31];
 d[0] = 2 ^ fA[0]
 d[1] = 2 ^ fA[1]
}
```

**注意事项**

`ex2.approx` 实现快速的 `2^a` 近似。`.f16` 类型支持 subnormal 输入；`ex2.approx.ftz.bf16` 把 subnormal 输入和结果 flush 为保留符号的零。

`ex2.approx.ftz.bf16` 的 corner case 结果：

![ex2 bf16 特殊值结果](../../all_in_one/9.5/images/ch09/table-9.7.4-ex2-bf16.png)

`ex2.approx.f16` 的 corner case 结果：

![ex2 f16 特殊值结果](../../all_in_one/9.5/images/ch09/table-9.7.4-ex2-f16.png)

`.f16` 类型的最大相对误差为 2^-9.9，`.bf16` 为 2^-7。

**PTX ISA 注意事项**

- PTX ISA 7.0 引入；
- `ex2.approx.ftz.{bf16/bf16x2}` 在 7.8 引入。

**目标 ISA 注意事项**

- 要求 `sm_75` 或更高；
- bf16 变体要求 `sm_90` 或更高。

**例子**

```
ex2.approx.f16 h1, h0;
ex2.approx.f16x2 hd1, hd0;
ex2.approx.ftz.bf16 b1, b2;
ex2.approx.ftz.bf16x2 hb1, hb2;
```

## 9.7.5. Mixed Precision Floating-Point Instructions

混合精度浮点指令作用于不同浮点精度的数据。在执行指定操作之前，不同精度的操作数需要先转换，使所有指令操作数都能用一致的浮点精度表示。用于保存特定操作数的寄存器变量取决于指令类型的组合，具体寄存器表示见“Fundamental Types”和“Alternate Floating-Point Data Formats”。

混合精度浮点指令包括：

```
add
sub
fma
mul
```

混合精度 `add`、`sub`、`fma` 支持把结果饱和到 `[0.0, 1.0]`，NaN 被 flush 为 +0.0。

### 9.7.5.1. Mixed Precision Floating Point Instructions: add

`add`：混合精度加法。

**用法**

```
add{.rnd}{.sat}.cdtype.atype d, a, c;

add{.rnd}.dtype2.atype2.ctype2 d, a, c;
add.rz.ftz.dtype3.atype3.ctype2 d, a, c;
add.rz.dtype4.atype3.ctype2 d, a, c;

.atype = { .f16, .bf16 };
.cdtype = { .f32 };
.atype2 = { .f16x2, .bf16x2 };
.dtype2 = .ctype2 = .atype3 = { .f32x2 };
.dtype3 = { .f16x2 };
.dtype4 = { .bf16x2 };
.rnd = { .rn, .rz, .rm, .rp };
```

**指令描述**

把输入操作数 `a`、`c` 转换为 `cdtype`/`dtype`，执行加法，把结果存入目标 `d`。

**语义**

```
if (cdtype == .f32) { // atype = .f16/.bf16，向上转换
 d = convert(a) + c;
} else if (dtype = .f32x2) { // atype = .f16x2/.bf16x2，向上转换
 d[0:31] = convert(a[0:15]) + c[0:31];
 d[32:63] = convert(a[16:31]) + c[32:63];
} else if (dtype == .f16x2 || dtype == .bf16x2) { // atype = ctype = .f32x2，向下转换
 d[0:15] = convert(a[0:31] + c[0:31]); // 输出应用 rz
 d[16:31] = convert(a[32:63] + c[32:63]); // 输出应用 rz
}
```

**注意事项**

舍入修饰符：`.rn`、`.rz`、`.rm`、`.rp`，默认 `.rn`。带显式舍入修饰符的指令会被优化器保守处理；不带修饰符的 `add` 可能被激进优化，`mul`/`add` 序列可能合并为 fused-multiply-add。默认支持 subnormal。`add.sat` 把结果钳制到 `[0.0, 1.0]`，NaN 结果 flush 为 `+0.0f`。

**PTX ISA 注意事项**

- `add.f32.{f16/bf16}` 在 PTX ISA 8.6 引入；
- `.f16x2`/`.bf16x2`/`.f32x2` 类型在 9.4 引入。

**目标 ISA 注意事项**

- `add.f32.{f16/bf16}` 要求 `sm_100` 或更高；
- packed 类型支持同一 family 中的 `sm_107f` 或更高。

**例子**

```
.reg .f32 fc, fd;
.reg .b16 ba;
add.rz.f32.bf16.sat fd, fa, fc;
```

### 9.7.5.2. Mixed Precision Floating Point Instructions: sub

`sub`：混合精度减法。

**用法**

```
sub{.rnd}{.sat}.cdtype.atype d, a, c;
sub{.rnd}.dtype2.atype2.ctype2 d, a, c;
sub.rz.ftz.dtype3.atype3.ctype2 d, a, c;
sub.rz.dtype4.atype3.ctype2 d, a, c;

.atype = { .f16, .bf16 };
.rnd = { .rn, .rz, .rm, .rp };
.cdtype = { .f32 };
.atype2 = { .f16x2, .bf16x2 };
.dtype2 = .ctype2 = .atype3 = { .f32x2 };
.dtype3 = { .f16x2 };
.dtype4 = { .bf16x2 };
```

**指令描述**

把输入操作数转换为 `cdtype`/`dtype`，执行减法，把结果存入 `d`。

**语义**

```
if (cdtype == .f32) { // atype = .f16/.bf16，向上转换
 d = convert(a) - c;
} else if (dtype = .f32x2) { // atype = .f16x2/.bf16x2，向上转换
 d[0:31] = convert(a[0:15]) - c[0:31];
 d[32:63] = convert(a[16:31]) - c[32:63];
} else if (dtype == .f16x2 || dtype == .bf16x2) { // atype = ctype = .f32x2，向下转换
 d[0:15] = convert(a[0:31] - c[0:31]); // 输出应用 rz
 d[16:31] = convert(a[32:63] - c[32:63]); // 输出应用 rz
}
```

**注意事项**

舍入、优化器、subnormal、`.sat` 语义与混合精度 `add` 相同，只是运算为减法。

**PTX ISA 注意事项**

- `sub.f32.{f16/bf16}` 在 8.6 引入；
- packed 类型在 9.4 引入。

**目标 ISA 注意事项**

- `sub.f32.{f16/bf16}` 要求 `sm_100` 或更高；
- packed 类型支持同一 family 中的 `sm_107f` 或更高。

**例子**

```
.reg .f32 fc, fd;
.reg .f16 ha;
sub.rz.f32.f16.sat fd, ha, fc;
```

### 9.7.5.3. Mixed Precision Floating Point Instructions: fma

`fma`：混合精度融合乘加。

**用法**

```
fma{.rnd}{.sat}.cdtype.abtype d, a, b, c;
fma{.rnd}.dtype.atype.btype.ctype d, a, b, c;

.abtype = { .f16, .bf16 };
.cdtype = { .f32 };
.atype = { .f16x2, .bf16x2 };
.btype = .ctype = .dtype = { .f32x2 };
.rnd = { .rn, .rz, .rm, .rp };
```

**指令描述**

把输入 `a`、`b`、`c` 转换为 `.cdtype`/`.dtype`，执行融合乘加，中间乘积和加法不损失精度，把结果存入 `d`。

**语义**

```
if (cdtype == .f32) { // abtype = .f16/.bf16，向上转换
 d = convert(a) * convert(b) + c;
} else if (dtype == .f32x2) { // atype = .f16x2/.bf16x2，向上转换
 d[0:31] = convert(a[0:15]) * convert(b[0:15]) + c[0:31];
 d[32:63] = convert(a[16:31]) * convert(b[16:31]) + c[32:63];
}
```

**注意事项**

`fma.f32.{f16/bf16}` 以无限精度计算 `a * b`，再以无限精度加 `c`，最后按 `.rnd` 舍入到单精度。舍入修饰符没有默认值，必须显式指定 `.rn`、`.rz`、`.rm`、`.rp`。默认支持 subnormal。`fma.sat` 钳制到 `[0.0, 1.0]`，NaN 结果 flush 为 `+0.0f`。

**PTX ISA 注意事项**

- `fma.f32.{f16/bf16}` 在 8.6 引入；
- packed 类型在 9.4 引入。

**目标 ISA 注意事项**

- `fma.f32.{f16/bf16}` 要求 `sm_100` 或更高；
- packed 类型支持同一 family 中的 `sm_107f` 或更高。

**例子**

```
.reg .f32 fc, fd;
.reg .f16 ha, hb;
fma.rz.sat.f32.f16 fd, ha, hb, fc;
```

### 9.7.5.4. Mixed Precision Floating Point Instructions: mul

`mul`：混合精度乘法。

**用法**

```
mul.ftz.rz.dtype1.atype1.ctype1 d, a, c;
mul.rz.dtype2.atype1.ctype1 d, a, c;
mul.dtype3.atype2.ctype2 d, a, c;
mul.dtype4.atype3.ctype3 d, a, c;

.dtype1 = { .f16x2 }
.dtype2 = { .bf16x2 }
.atype1 = .ctype1 = { .f32x2 }
.dtype3 = .atype2 = { .bf16x2 }
.ctype2 = { .f16x2 }
.dtype4 = .atype3 = { .f16x2 }
.ctype3 = { .bf16x2 }
```

**指令描述**

把输入操作数转换为 `dtype`，执行乘法，把结果存入 `d`。

**语义**

```
if (dtype == .f16x2 || dtype == .bf16x2) {
 if (atype/ctype == .f32x2) { // 向下转换
 d[0:15] = convert(a[0:31] * c[0:31]); // 输出应用 rz
 d[16:31] = convert(a[32:63] * c[32:63]); // 输出应用 rz
 } else if (atype/ctype == .f16x2 || atype/ctype == .bf16x2) { // 转换为 dtype
 d[0:15] = a[0:15] * convert(c[0:15]);
 d[16:31] = a[16:31] * convert(c[16:31]);
 }
}
```

**注意事项**

舍入修饰符只有 `.rz`（尾数 LSB 向零舍入）。默认支持 subnormal。

**PTX ISA 注意事项**

PTX ISA 9.4 引入。

**目标 ISA 注意事项**

支持同一 family 中的 `sm_107f` 或更高。

**例子**

```
.reg .f16x2 rd;
.reg .f32x2 ra, rc;
mul.ftz.rz.f16x2.f32x2.f32x2 rd, ra, rc;
```

## 9.7.6. Alternate Floating-Point Instructions

备选浮点指令作用于 FP8、FP6、FP4 数据类型。用于这类指令的寄存器变量随数据类型变化，支持的类型及寄存器表示见“Packed Floating Point Data Types”。

备选浮点指令包括：

```
add
sub
mul
fma
```

### 9.7.6.1. Alternate Floating Point Instructions: add

`add`：备选浮点加法。

**用法**

```
add{.rnd}{.satfinite}.cdtype.atype d, a, c;

.cdtype = { .e5m2x4, .e4m3x4 };
.atype = { .e5m2x4, .e4m3x4, .e3m2x4, .e2m3x4, .e2m1x4, .e2m1p4x4, .ue8m0x4 };
.rnd = { .rn };
```

**指令描述**

执行加法，把结果写入目标寄存器。先从 packed 源操作数中提取四个指定类型的值组成输入向量，以无限精度并行相加，再按 `.rnd` 舍入到目标类型。

操作数 `d`、`c` 必须为 `.b32`。`.atype` 为 `.e2m1x4` 时，`a` 必须为 `.b16`；否则 `a` 必须为 `.b32`。

**语义**

```
if (isF8x4(atype) || isUE8M0x4(atype)) {
 iA[0] = a[0:7]; iA[1] = a[8:15]; iA[2] = a[16:23]; iA[3] = a[24:31];
} else if (isF6x4(atype)) {
 iA[0] = a[0:5]; iA[1] = a[8:13]; iA[2] = a[16:21]; iA[3] = a[24:29];
} else if (isE2M1P4x4(atype)) {
 iA[0] = a[0:3]; iA[1] = a[8:11]; iA[2] = a[16:19]; iA[3] = a[24:27];
} else if (isE2M1x4(atype)) {
 iA[0] = a[0:3]; iA[1] = a[4:7]; iA[2] = a[8:11]; iA[3] = a[12:15];
}

iC[0] = c[0:7]; iC[1] = c[8:15]; iC[2] = c[16:23]; iC[3] = c[24:31];

for (i = 0; i < 4; i++) {
 d[i] = iA[i] + iC[i];
}
```

**注意事项**

舍入修饰符只有 `.rn`（round to nearest with ties to even），默认 `.rn`。带显式修饰符的指令被优化器保守处理；不带修饰符的 `add` 可能被激进优化，`mul`/`add` 序列可能合并为 fused-multiply-add。

`.satfinite`：如果输出绝对值（忽略符号）大于目标格式的 `MAX_NORM`，结果为保留符号的目标格式 `MAX_NORM`。`.e4m3x4` 目标未指定 `.satfinite` 时，超出目标格式最大可表示值的结果转换为 NaN。

**PTX ISA 注意事项**

带 `.e5m2x4`、`.e4m3x4`、`.e3m2x4`、`.e2m3x4`、`.e2m1x4`、`.e2m1p4x4`、`.ue8m0x4` 指令类型的 `add` 在 PTX ISA 9.4 引入。

**目标 ISA 注意事项**

支持 `sm_100a`、`sm_103a`。

**例子**

```
.reg .b32 rd, ra, rc;

// f8x4 加法
mov.b32 ra, {ba0, ba1, ba2, ba3}; // 把四个 f8 pack 为 f8x4
mov.b32 rc, {bc0, bc1, bc2, bc3}; // 把四个 f8 pack 为 f8x4
add.rn.e5m2x4.e4m3x4.satfinite rd, ra, rc; // SIMD 加法

// f4x4 与 f8x4 加法
.reg .b16 ra16;
mov.b16 ra16, {ba0, ba1}; // 把四个 f4 pack 为 b16 操作数中的 f4x4
mov.b32 rc, {bc0, bc1, bc2, bc3};
add.rn.e4m3x4.e2m1x4 rd, ra16, rc;

// f4x4（padded）与 f8x4 加法
mov.b32 ra, {ba0, ba1, ba2, ba3}; // 每个 f4 位于一个 byte 的低半部分
mov.b32 rc, {bc0, bc1, bc2, bc3};
add.rn.e4m3x4.e2m1p4x4 rd, ra, rc;
```

### 9.7.6.2. Alternate Floating Point Instructions: sub

`sub`：备选浮点减法。

**用法**

```
sub{.rnd}{.satfinite}.cdtype.atype d, a, c;

.cdtype = { .e5m2x4, .e4m3x4 };
.atype = { .e5m2x4, .e4m3x4, .e3m2x4, .e2m3x4, .e2m1x4, .e2m1p4x4, .ue8m0x4 };
.rnd = { .rn };
```

**指令描述**

执行减法。输入提取、操作数类型、`.e2m1x4` 的 `.b16` 限制与 `add` 相同。

**语义**

与 `add` 相同，只是 `d[i] = iA[i] - iC[i]`。

**注意事项**

舍入、优化器、`.satfinite` 语义与 `add` 相同。

**PTX ISA 注意事项**

带备选浮点类型的 `sub` 在 PTX ISA 9.4 引入。

**目标 ISA 注意事项**

支持 `sm_100a`、`sm_103a`。

**例子**

```
.reg .b32 rd, ra, rc;

// ue8m0x4 减 f8x4
mov.b32 ra, {ba0, ba1, ba2, ba3};
mov.b32 rc, {bc0, bc1, bc2, bc3};
sub.rn.e5m2x4.ue8m0x4.satfinite rd, ra, rc;

// f8x4 减 f6x4
mov.b32 ra, {ba0, ba1, ba2, ba3};
mov.b32 rc, {bc0, bc1, bc2, bc3};
sub.rn.e5m2x4.e2m3x4.satfinite rd, ra, rc;
```

### 9.7.6.3. Alternate Floating Point Instructions: mul

`mul`：备选浮点乘法。

**用法**

```
mul{.rnd}{.satfinite}.dtype.atype.ctype d, a, c;

.dtype = { .e5m2x4, .e4m3x4 };
.atype = .ctype = { .e5m2x4, .e4m3x4, .e3m2x4, .e2m3x4, .e2m1x4, .e2m1p4x4, .ue8m0x4 };
.rnd = { .rn };
```

**指令描述**

执行乘法。先从 packed 源操作数提取四个指定类型的值，以无限精度并行相乘，再按 `.rnd` 舍入到目标类型。

`d` 必须为 `.b32`。`.atype` 为 `.e2m1x4` 时 `a` 必须为 `.b16`，否则为 `.b32`；`.ctype` 为 `.e2m1x4` 时 `c` 必须为 `.b16`，否则为 `.b32`。

**语义**

对 `a`、`c` 分别按类型提取四个元素，然后 `d[i] = iA[i] * iC[i]`。

**注意事项**

`mul` 以无限精度计算乘积，再舍入到目标格式的最近表示。舍入修饰符只有 `.rn`，默认 `.rn`。`.satfinite` 语义与 `add` 相同。

**PTX ISA 注意事项**

带备选浮点类型的 `mul` 在 PTX ISA 9.4 引入。

**目标 ISA 注意事项**

支持 `sm_100a`、`sm_103a`。

**例子**

```
.reg .b32 rd, ra, rc;

// f6x4 与 f4x4 相乘，得到 f8x4
mov.b32 ra, {ba0, ba1, ba2, ba3};
.reg .b16 rc16;
mov.b16 rc16, {bc0, bc1};
mul.rn.e5m2x4.e3m2x4.e2m1x4.satfinite rd, ra, rc16;

// ue8m0x4 与 f8x4 相乘
mov.b32 ra, {ba0, ba1, ba2, ba3};
mov.b32 rc, {bc0, bc1, bc2, bc3};
mul.rn.e4m3x4.ue8m0x4.e5m2x4 rd, ra, rc;
```

### 9.7.6.4. Alternate Floating Point Instructions: fma

`fma`：备选浮点融合乘加。

**用法**

```
fma{.rnd}{.satfinite}.cdtype.atype.btype d, a, b, c;

.cdtype = { .e5m2x4, .e4m3x4 };
.atype = .btype = { .e5m2x4, .e4m3x4, .e3m2x4, .e2m3x4, .e2m1x4, .e2m1p4x4, .ue8m0x4 };
.rnd = { .rn };
```

**指令描述**

执行融合乘加，中间乘积和加法不损失精度。先从 packed 源操作数提取四个指定类型的值，以无限精度并行运算，再按 `.rnd` 舍入到目标类型。

`d`、`c` 必须为 `.b32`。`.atype`/`.btype` 为 `.e2m1x4` 时，`a`/`b` 必须为 `.b16`，否则为 `.b32`。

**语义**

对 `a`、`b` 按类型提取四个元素，`iC` 从 `c` 提取四个元素，然后 `d[i] = iA[i] * iB[i] + iC[i]`。

**注意事项**

以无限精度计算 `a * b`，再以无限精度加 `c`，最后舍入到目标格式最近表示。舍入修饰符只有 `.rn`，默认 `.rn`。`.satfinite` 语义与 `add` 相同。

**PTX ISA 注意事项**

带备选浮点类型的 `fma` 在 PTX ISA 9.4 引入。

**目标 ISA 注意事项**

支持 `sm_100a`、`sm_103a`。

**例子**

```
.reg .b32 rd, ra, rb, rc;

// ue8m0x4 乘 f4x4，再加 f8x4
mov.b32 ra, {ba0, ba1, ba2, ba3};
mov.b32 rb, {bb0, bb1, ba2, ba3}; // 每个 f4 位于一个 byte 的低半部分
mov.b32 rc, {ba0, ba1, ba2, ba3};
fma.rn.e5m2x4.ue8m0x4.e2m1p4x4.satfinite rd, ra, rb, rc;

// f6x4 乘 f4x4，再加 f8x4
mov.b32 ra, {ba0, ba1, ba2, ba3};
.reg .b16 rb16;
mov.b16 rb16, {bb0, bb1};
mov.b32 rc, {ba0, ba1, ba2, ba3};
fma.rn.e4m3x4.e3m2x4.e2m1x4.satfinite rd, ra, rb16, rc;
```

## 9.7.7. Comparison and Selection Instructions

比较和选择指令包括：

```
set
setp
selp
slct
```

与单精度浮点指令一样，`set`、`setp`、`slct` 在 `sm_20` 及更高目标上支持 subnormal；对 `sm_1x` 目标，把单精度 subnormal 输入 flush 为保留符号的零。可选的 `.ftz` 修饰符用于向后兼容 `sm_1x`：无论目标架构如何，都把 subnormal 输入和结果 flush 为保留符号的零。

### 9.7.7.1. Comparison and Selection Instructions: set

`set`：用关系运算符比较两个数值，并可选地用布尔运算符把结果与一个谓词值组合。

**用法**

```
set.CmpOp{.ftz}.dtype.stype d, a, b;
set.CmpOp.BoolOp{.ftz}.dtype.stype d, a, b, {!}c;

.CmpOp = { eq, ne, lt, le, gt, ge, lo, ls, hi, hs,
 equ, neu, ltu, leu, gtu, geu, num, nan };
.BoolOp = { and, or, xor };
.dtype = { .u32, .s32, .f32 };
.stype = { .b16, .b32, .b64,
 .u16, .u32, .u64,
 .s16, .s32, .s64,
 .f32, .f64 };

set.CmpOp.type d, a, b;

.CmpOp = { eq, ne, lt, le, gt, ge, lo, ls, hi, hs};
.type = { .u8x4, .s8x4, .u16x2, .s16x2 };
```

**指令描述**

比较两个数值，并可选地用布尔运算符把结果与另一个谓词值组合。结果为 True 时，浮点目标写入 `1.0f`，整型目标写入 `0xffffffff`；否则写入 `0x00000000`。

对于 `.u16x2`、`.s16x2`，用源操作数的半字值组成输入向量并行比较：True 时在目标对应半字位置写入 `0xffff`，否则写 `0x0000`；所有操作数类型为 `.b32`。

对于 `.u8x4`、`.s8x4`，用四分之一字值组成输入向量并行比较：True 时在目标对应字节位置写入 `0xff`，否则写 `0x00`；所有操作数类型为 `.b32`。

`d` 的类型为 `.dtype`；`a`、`b` 为 `.stype`；`c` 为 `.pred`。

**语义**

```
if (type == u16x2 || type == s16x2) {
 iA[0] = a[0:15]; iA[1] = a[16:31];
 iB[0] = b[0:15]; iB[1] = b[16:31];
 for (i = 0; i < 2; i++) {
 d[i] = (iA[i] CmpOp iB[i]) ? 0xffff : 0x0000;
 }
} else if (type == u8x4 || type == s8x4) {
 iA[0] = a[0:7]; iA[1] = a[8:15]; iA[2] = a[16:23]; iA[3] = a[24:31];
 iB[0] = b[0:7]; iB[1] = b[8:15]; iB[2] = b[16:23]; iB[3] = b[24:31];
 for (i = 0; i < 4; i++) {
 d[i] = (iA[i] CmpOp iB[i]) ? 0xff : 0x00;
 }
} else {
 t = (a CmpOp b) ? 1 : 0;
 if (isFloat(dtype))
 d = BoolOp(t, c) ? 1.0f : 0x00000000;
 else
 d = BoolOp(t, c) ? 0xffffffff : 0x00000000;
}
```

**注意事项**

整数：有符号/无符号比较运算符为 `eq`、`ne`、`lt`、`le`、`gt`、`ge`；无符号可用 `lo`、`ls`、`hi`、`hs` 分别代替 `lt`、`le`、`gt`、`ge`；bit-size 类型只有 `eq`、`ne`。

浮点：有序比较为 `eq`、`ne`、`lt`、`le`、`gt`、`ge`，任一操作数为 NaN 时结果为 False。无序版本 `equ`、`neu`、`ltu`、`leu`、`gtu`、`geu` 在任一操作数为 NaN 时结果为 True。`num` 在两个操作数都是数值时 True，`nan` 在任一操作数为 NaN 时 True。

`.ftz` 只适用于 `.f32` 比较；`set.ftz.dtype.f32` 把 subnormal 输入 flush 为保留符号的零。

**PTX ISA 注意事项**

- PTX ISA 1.0 引入；
- packed `.u8x4`、`.s8x4`、`.u16x2`、`.s16x2` 在 9.4 引入。

**目标 ISA 注意事项**

- `.f64` 源类型要求 `sm_13` 或更高；
- packed 类型支持同一 family 中的 `sm_107f` 或更高。

**例子**

```
@p set.lt.and.f32.s32 d,a,b,r;
 set.eq.u32.u32 d,i,n;
 set.ge.s16x2 bd, ba, bb;
```

### 9.7.7.2. Comparison and Selection Instructions: setp

`setp`：比较两个数值，并可选地用布尔运算符把结果与谓词值组合。

**用法**

```
setp.CmpOp{.ftz}.type p[|q], a, b;
setp.CmpOp.BoolOp{.ftz}.type p[|q], a, b, {!}c;

.CmpOp = { eq, ne, lt, le, gt, ge, lo, ls, hi, hs,
 equ, neu, ltu, leu, gtu, geu, num, nan };
.BoolOp = { and, or, xor };
.type = { .b16, .b32, .b64,
 .u16, .u32, .u64,
 .s16, .s32, .s64,
 .f32, .f64 };
```

**指令描述**

比较两个值，并用布尔运算符把结果与另一个谓词值组合，写入第一个目标操作数。用比较结果的补码计算出的相关值写入第二个目标操作数。适用于所有数值类型。

`a`、`b` 为 `.type`；`p`、`q`、`c` 为 `.pred`。任一目标操作数可以用 sink 符号 `_` 代替。

**语义**

```
t = (a CmpOp b) ? 1 : 0;
p = BoolOp(t, c);
q = BoolOp(!t, c);
```

**注意事项**

整数/浮点比较规则、NaN 行为、`.ftz` 语义与 `set` 相同。

**PTX ISA 注意事项**

PTX ISA 1.0 引入。

**目标 ISA 注意事项**

`.f64` 源类型要求 `sm_13` 或更高。

**例子**

```
 setp.lt.and.s32 p|q,a,b,r;
@q setp.eq.u32 p,i,n;
```

### 9.7.7.3. Comparison and Selection Instructions: selp

`selp`：根据谓词源操作数的值，在两个源操作数之间选择。

**用法**

```
selp.type d, a, b, c;

.type = { .b16, .b32, .b64,
 .u16, .u32, .u64,
 .s16, .s32, .s64,
 .f32, .f64 };
```

**指令描述**

条件选择：`c` 为 True 时把 `a` 存入 `d`，否则存入 `b`。`d`、`a`、`b` 类型必须相同，`c` 是谓词。

**语义**

```
d = (c == 1) ? a : b;
```

**PTX ISA 注意事项**

PTX ISA 1.0 引入。

**目标 ISA 注意事项**

`selp.f64` 要求 `sm_13` 或更高。

**例子**

```
 selp.s32 r0,r,g,p;
@q selp.f32 f0,t,x,xp;
```

### 9.7.7.4. Comparison and Selection Instructions: slct

`slct`：根据第三个操作数的符号选择一个源操作数。

**用法**

```
slct.dtype.s32 d, a, b, c;
slct{.ftz}.dtype.f32 d, a, b, c;

.dtype = { .b16, .b32, .b64,
 .u16, .u32, .u64,
 .s16, .s32, .s64,
 .f32, .f64 };
```

**指令描述**

条件选择：`c >= 0` 时把 `a` 存入 `d`，否则存入 `b`。`d`、`a`、`b` 按与第一个指令类型同宽的 bit-size 类型处理；`c` 必须匹配第二个指令类型（`.s32` 或 `.f32`）。被选中的输入原样复制到输出。

**语义**

```
d = (c >= 0) ? a : b;
```

**注意事项**

`.f32` 比较中负零等于零。`sm_20+` 默认支持 subnormal；`slct.ftz.dtype.f32` 把 `c` 的 subnormal 值 flush 为保留符号的零并选择 `a`。`sm_1x` 同样 flush `c` 并选择 `a`。`.ftz` 只适用于 `.f32` 比较。`c` 为 NaN 时，比较按有序处理，选择 `b`。

**PTX ISA 注意事项**

PTX ISA 1.0 引入。

**目标 ISA 注意事项**

`slct.f64` 要求 `sm_13` 或更高。

**例子**

```
slct.u32.s32 x, y, z, val;
slct.ftz.u64.f32 A, B, C, fval;
```

## 9.7.8. Half Precision Comparison Instructions

半精度比较指令包括：

```
set
setp
```

### 9.7.8.1. Half Precision Comparison Instructions: set

`set`：半精度比较并可选组合谓词。

**用法**

```
set.CmpOp{.ftz}.f16.stype d, a, b;
set.CmpOp.BoolOp{.ftz}.f16.stype d, a, b, {!}c;

set.CmpOp.bf16.stype d, a, b;
set.CmpOp.BoolOp.bf16.stype d, a, b, {!}c;

set.CmpOp{.ftz}.dtype.f16 d, a, b;
set.CmpOp.BoolOp{.ftz}.dtype.f16 d, a, b, {!}c;
.dtype = { .u16, .s16, .u32, .s32}

set.CmpOp.dtype.bf16 d, a, b;
set.CmpOp.BoolOp.dtype.bf16 d, a, b, {!}c;
.dtype = { .u16, .s16, .u32, .s32}

set.CmpOp{.ftz}.dtype.f16x2 d, a, b;
set.CmpOp.BoolOp{.ftz}.dtype.f16x2 d, a, b, {!}c;
.dtype = { .f16x2, .u32, .s32}

set.CmpOp.dtype.bf16x2 d, a, b;
set.CmpOp.BoolOp.dtype.bf16x2 d, a, b, {!}c;
.dtype = { .bf16x2, .u32, .s32}

.CmpOp = { eq, ne, lt, le, gt, ge,
 equ, neu, ltu, leu, gtu, geu, num, nan };
.BoolOp = { and, or, xor };
.stype = { .b16, .b32, .b64,
 .u16, .u32, .u64,
 .s16, .s32, .s64,
 .f16, .f32, .f64};
```

**指令描述**

比较两个数值，并可选地用布尔运算符把结果与谓词值组合。结果为 True 时：

- `.u32`/`.s32` 写入 `0xffffffff`；
- `.u16`/`.s16` 写入 `0xffff`；
- `.f16`/`.bf16` 写入目标精度浮点格式的 `1.0`。

结果为 False 时：整型目标写 `0x0`，浮点目标写 `0.0`。

源类型为 `.f16x2`/`.bf16x2` 时，各元素结果打包到 32-bit 目标。`c` 为 `.pred`。

**语义**

```
if (stype == .f16x2 || stype == .bf16x2) {
 fA[0] = a[0:15]; fA[1] = a[16:31];
 fB[0] = b[0:15]; fB[1] = b[16:31];
 t[0] = (fA[0] CmpOp fB[0]) ? 1 : 0;
 t[1] = (fA[1] CmpOp fB[1]) ? 1 : 0;
 if (dtype == .f16x2 || stype == .bf16x2) {
 for (i = 0; i < 2; i++) d[i] = BoolOp(t[i], c) ? 1.0 : 0.0;
 } else {
 for (i = 0; i < 2; i++) d[i] = BoolOp(t[i], c) ? 0xffff : 0;
 }
} else if (dtype == .f16 || stype == .bf16) {
 t = (a CmpOp b) ? 1 : 0;
 d = BoolOp(t, c) ? 1.0 : 0.0;
} else {
 trueVal = (isU16(dtype) || isS16(dtype)) ? 0xffff : 0xffffffff;
 t = (a CmpOp b) ? 1 : 0;
 d = BoolOp(t, c) ? trueVal : 0;
}
```

**注意事项**

浮点比较规则、NaN 行为与 `set` 相同。默认支持 subnormal；指定 `.ftz` 时把 subnormal 输入和结果 flush 为保留符号的零。

**PTX ISA 注意事项**

- PTX ISA 4.2 引入；
- `set.{u16,u32,s16,s32}.f16`、`set.{u32,s32}.f16x2` 在 6.5 引入；
- bf16 相关形式在 7.8 引入。

**目标 ISA 注意事项**

- 要求 `sm_53` 或更高；
- bf16 相关形式要求 `sm_90` 或更高。

**例子**

```
set.lt.and.f16.f16 d,a,b,r;
set.eq.f16x2.f16x2 d,i,n;
set.eq.u32.f16x2 d,i,n;
set.lt.and.u16.f16 d,a,b,r;
set.ltu.or.bf16.f16 d,u,v,s;
set.equ.bf16x2.bf16x2 d,j,m;
set.geu.s32.bf16x2 d,j,m;
set.num.xor.s32.bf16 d,u,v,s;
```

### 9.7.8.2. Half Precision Comparison Instructions: setp

`setp`：半精度比较并可选组合谓词。

**用法**

```
setp.CmpOp{.ftz}.f16 p, a, b;
setp.CmpOp.BoolOp{.ftz}.f16 p, a, b, {!}c;

setp.CmpOp{.ftz}.f16x2 p|q, a, b;
setp.CmpOp.BoolOp{.ftz}.f16x2 p|q, a, b, {!}c;

setp.CmpOp.bf16 p, a, b;
setp.CmpOp.BoolOp.bf16 p, a, b, {!}c;

setp.CmpOp.bf16x2 p|q, a, b;
setp.CmpOp.BoolOp.bf16x2 p|q, a, b, {!}c;

.CmpOp = { eq, ne, lt, le, gt, ge,
 equ, neu, ltu, leu, gtu, geu, num, nan };
.BoolOp = { and, or, xor };
```

**指令描述**

比较两个值，并用布尔运算符把结果与谓词值组合，写入目标。`c`、`p`、`q` 为 `.pred`。

操作数类型：`.f16`/`.bf16` 为 `.b16` 或 `.f16`/`.bf16`；`.f16x2`/`.bf16x2` 为 `.b32`。

**语义**

```
if (type == .f16 || type == .bf16) {
 t = (a CmpOp b) ? 1 : 0;
 p = BoolOp(t, c);
} else if (type == .f16x2 || type == .bf16x2) {
 fA[0] = a[0:15]; fA[1] = a[16:31];
 fB[0] = b[0:15]; fB[1] = b[16:31];
 t[0] = (fA[0] CmpOp fB[0]) ? 1 : 0;
 t[1] = (fA[1] CmpOp fB[1]) ? 1 : 0;
 p = BoolOp(t[0], c);
 q = BoolOp(t[1], c);
}
```

**注意事项**

浮点比较规则、NaN 行为与 `set` 相同。默认支持 subnormal；`setp.ftz.{f16,f16x2}` 把 subnormal 输入 flush 为保留符号的零。

**PTX ISA 注意事项**

- PTX ISA 4.2 引入；
- bf16 形式在 7.8 引入。

**目标 ISA 注意事项**

- 要求 `sm_53` 或更高；
- bf16 形式要求 `sm_90` 或更高。

**例子**

```
setp.lt.and.f16x2 p|q,a,b,r;
@q setp.eq.f16 p,i,n;
setp.gt.or.bf16x2 u|v,c,d,s;
@q setp.eq.bf16 u,j,m;
```

## 9.7.9. Logic and Shift Instructions

逻辑和移位指令本质上是无类型的：只要操作数大小相同，就可以对任意类型执行按位操作。因此可以直接对浮点值做按位操作，而不需要定义 union 来访问位。`and`、`or`、`xor`、`not` 也可以作用于谓词。

逻辑移位指令包括：

```
and
or
xor
not
cnot
lop3
shf
shl
shr
```

### 9.7.9.1. Logic and Shift Instructions: and

`and`：按位与。

**用法**

```
and.type d, a, b;

.type = { .pred, .b16, .b32, .b64 };
```

**指令描述**

计算 `a`、`b` 的按位与。

**语义**

```
d = a & b;
```

**注意事项**

操作数大小必须相同，类型不必相同。允许谓词寄存器。

**PTX ISA 注意事项**

PTX ISA 1.0 引入。

**目标 ISA 注意事项**

支持所有目标架构。

**例子**

```
and.b32 x,q,r;
and.b32 sign,fpvalue,0x80000000;
```

### 9.7.9.2. Logic and Shift Instructions: or

`or`：按位或。

**用法**

```
or.type d, a, b;

.type = { .pred, .b16, .b32, .b64 };
```

**指令描述**

计算 `a`、`b` 的按位或。

**语义**

```
d = a | b;
```

**注意事项**

操作数大小必须相同，类型不必相同。允许谓词寄存器。

**PTX ISA 注意事项**

PTX ISA 1.0 引入。

**目标 ISA 注意事项**

支持所有目标架构。

**例子**

```
or.b32 mask,mask,0x00010001;
or.pred p,q,r;
```

### 9.7.9.3. Logic and Shift Instructions: xor

`xor`：按位异或。

**用法**

```
xor.type d, a, b;

.type = { .pred, .b16, .b32, .b64 };
```

**指令描述**

计算 `a`、`b` 的按位异或。

**语义**

```
d = a ^ b;
```

**注意事项**

操作数大小必须相同，类型不必相同。允许谓词寄存器。

**PTX ISA 注意事项**

PTX ISA 1.0 引入。

**目标 ISA 注意事项**

支持所有目标架构。

**例子**

```
xor.b32 d,q,r;
xor.b16 d,x,0x0001;
```

### 9.7.9.4. Logic and Shift Instructions: not

`not`：按位取反，即二进制反码。

**用法**

```
not.type d, a;

.type = { .pred, .b16, .b32, .b64 };
```

**指令描述**

反转 `a` 的每一位。

**语义**

```
d = ~a;
```

**注意事项**

操作数大小必须相同，类型不必相同。允许谓词。

**PTX ISA 注意事项**

PTX ISA 1.0 引入。

**目标 ISA 注意事项**

支持所有目标架构。

**例子**

```
not.b32 mask,mask;
not.pred p,q;
```

### 9.7.9.5. Logic and Shift Instructions: cnot

`cnot`：C/C++ 风格逻辑取反。

**用法**

```
cnot.type d, a;

.type = { .b16, .b32, .b64 };
```

**指令描述**

按 C/C++ 语义计算逻辑取反：`a` 为 0 时结果为 1，否则为 0。

**语义**

```
d = (a==0) ? 1 : 0;
```

**注意事项**

操作数大小必须相同，类型不必相同。

**PTX ISA 注意事项**

PTX ISA 1.0 引入。

**目标 ISA 注意事项**

支持所有目标架构。

**例子**

```
cnot.b32 d,a;
```

### 9.7.9.6. Logic and Shift Instructions: lop3

`lop3`：对三个输入做任意逻辑运算。

**用法**

```
lop3.b32 d, a, b, c, immLut;
lop3.BoolOp.b32 d|p, a, b, c, immLut, q;

.BoolOp = { .or , .and };
```

**指令描述**

对输入 `a`、`b`、`c` 计算按位逻辑运算，把结果存入目标 `d`。

可选 `.BoolOp` 会把目标 `d` 与谓词 `q` 做布尔运算，计算结果谓词 `p`：

```
p = (d != 0) BoolOp q;
```

指定 `.BoolOp` 时，目标 `d` 可以用 sink 符号 `_` 代替。

逻辑运算由查找表定义；对三个输入，查找表可以表示为 8-bit 值 `immLut`。`immLut` 是 0 到 255 的整数常量，因此最多可表示 256 种不同的三输入逻辑运算。

对于逻辑运算 `F(a, b, c)`，`immLut` 可以用三个预定义常量值计算：

```
ta = 0xF0;
tb = 0xCC;
tc = 0xAA;

immLut = F(ta, tb, tc);
```

例如：

```
F = (a & b & c);          immLut = 0xF0 & 0xCC & 0xAA = 0x80
F = (a | b | c);          immLut = 0xF0 | 0xCC | 0xAA = 0xFE
F = (a & b & ~c);         immLut = 0xF0 & 0xCC & (~0xAA) = 0x40
F = ((a & b | c) ^ a);    immLut = (0xF0 & 0xCC | 0xAA) ^ 0xF0 = 0x1A
```

下表给出各种逻辑运算的 `immLut`：

![lop3 真值表](../../all_in_one/9.5/images/ch09/table-9.7.9-lop3.png)

**语义**

```
F = GetFunctionFromTable(immLut); // 返回 immLut 对应的函数
d = F(a, b, c);
if (BoolOp specified) {
 p = (d != 0) BoolOp q;
}
```

**PTX ISA 注意事项**

- PTX ISA 4.3 引入；
- `.BoolOp` 限定符在 8.2 引入。

**目标 ISA 注意事项**

- 要求 `sm_50` 或更高；
- `.BoolOp` 要求 `sm_70` 或更高。

**例子**

```
lop3.b32 d, a, b, c, 0x40;
lop3.or.b32 d|p, a, b, c, 0x3f, q;
lop3.and.b32 _|p, a, b, c, 0x3f, q;
```

### 9.7.9.7. Logic and Shift Instructions: shf

`shf`：漏斗移位。

**用法**

```
shf.l.mode.b32 d, a, b, c; // 左移
shf.r.mode.b32 d, a, b, c; // 右移

.mode = { .clamp, .wrap };
```

**指令描述**

把 `a`、`b` 拼接成的 64-bit 值左移或右移，移位量由无符号 32-bit 值 `c` 指定。`b` 保存 64-bit 源值的 bits 63:32，`a` 保存 bits 31:0。源按 `c` 的 clamped 或 wrapped 值移位。`shf.l` 把结果最高 32 位写入 `d`；`shf.r` 把结果最低 32 位写入 `d`。

**语义**

```
u32 n = (.mode == .clamp) ? min(c, 32) : c & 0x1f;
switch (shf.dir) { // 拼接 [b, a] 后移位
 case shf.l: // 取高 32 位
 u32 d = (b << n) | (a >> (32-n));
 case shf.r: // 取低 32 位
 u32 d = (b << (32-n)) | (a >> n);
}
```

**注意事项**

`shf` 可用于多字移位和 rotate 操作。移位量在 clamp 模式限制为 0..32，在 wrap 模式限制为 0..31；因此多字值移动超过 32 位时，要先移动 32-bit 字，再用 `shf` 移动剩余的 0..31 位。

大于 64 bit 的右移：对相邻字从最低字向最高字重复使用 `shf.r`，每一步计算一个结果字；最高结果字用 `shr.{u32,s32}` 计算，按指令类型零扩展或符号扩展。

大于 64 bit 的左移：对相邻字从最高字向最低字重复使用 `shf.l`，每一步计算一个结果字；最低结果字用 `shl` 计算。

把源参数 `a`、`b` 设为同一个值，`shf` 可用于 32-bit 左/右 rotate。

**PTX ISA 注意事项**

PTX ISA 3.1 引入。

**目标 ISA 注意事项**

要求 `sm_32` 或更高。

**例子**

```
shf.l.clamp.b32 r3,r1,r0,16;

// 128-bit 左移；n < 32
// [r7,r6,r5,r4] = [r3,r2,r1,r0] << n
shf.l.clamp.b32 r7,r2,r3,n;
shf.l.clamp.b32 r6,r1,r2,n;
shf.l.clamp.b32 r5,r0,r1,n;
shl.b32 r4,r0,n;

// 128-bit 算术右移；n < 32
// [r7,r6,r5,r4] = [r3,r2,r1,r0] >> n
shf.r.clamp.b32 r4,r0,r1,n;
shf.r.clamp.b32 r5,r1,r2,n;
shf.r.clamp.b32 r6,r2,r3,n;
shr.s32 r7,r3,n; // 结果符号扩展

shf.r.clamp.b32 r1,r0,r0,n; // 右 rotate n 位；n < 32
shf.l.clamp.b32 r1,r0,r0,n; // 左 rotate n 位；n < 32

// 从 [r1,r0] 的 n 位开始提取 32 bits；n < 32
shf.r.clamp.b32 r0,r0,r1,n;
```

### 9.7.9.8. Logic and Shift Instructions: shl

`shl`：左移，右侧补零。

**用法**

```
shl.type d, a, b;

.type = { .b16, .b32, .b64 };
```

**指令描述**

把 `a` 左移 `b` 指定的位数，`b` 是无符号 32-bit 值。

**语义**

```
d = a << b;
```

**注意事项**

移位量大于寄存器宽度 N 时钳制为 N。目标和第一个源操作数大小必须相同，类型不必相同；`b` 必须是 32-bit 值，与指令类型无关。

**PTX ISA 注意事项**

PTX ISA 1.0 引入。

**目标 ISA 注意事项**

支持所有目标架构。

**例子**

```
shl.b32 q,a,2;
```

### 9.7.9.9. Logic and Shift Instructions: shr

`shr`：右移，左侧补符号位或零。

**用法**

```
shr.type d, a, b;

.type = { .b16, .b32, .b64,
 .u16, .u32, .u64,
 .s16, .s32, .s64 };
```

**指令描述**

把 `a` 右移 `b` 指定的位数，`b` 是无符号 32-bit 值。有符号移位补符号位，无符号和 untyped 移位补 0。

**语义**

```
d = a >> b;
```

**注意事项**

移位量大于寄存器宽度 N 时钳制为 N。目标和第一个源操作数大小必须相同，类型不必相同；`b` 必须是 32-bit 值。为了与 `shl` 对称，也包含 bit-size 类型。

**PTX ISA 注意事项**

PTX ISA 1.0 引入。

**目标 ISA 注意事项**

支持所有目标架构。

**例子**

```
shr.u16 c,a,2;
shr.s32 i,i,1;
shr.b16 k,i,j;
```

## 9.7.10. Data Movement and Conversion Instructions

数据移动和转换指令包括缓存操作、寄存器移动、warp 内 shuffle、字节置换、load/store、异步拷贝、地址转换、`cvt` 以及 tensormap 等。

### 9.7.10.1. Cache Operators

PTX ISA 2.0 为 load/store 指令引入了可选的 cache operator，要求目标架构 `sm_20` 或更高。

load/store 上的 cache operator 只作为性能提示，不会改变程序的内存一致性行为。`sm_20` 及更高目标的 cache operator 定义如下：

![cache operator 定义（1）](../../all_in_one/9.5/images/ch09/table-9.7.10.1-cache-ops-1.png)

![cache operator 定义（2）](../../all_in_one/9.5/images/ch09/table-9.7.10.1-cache-ops-2.png)

### 9.7.10.2. Cache Eviction Priority Hints

PTX ISA 7.4 为 load/store 增加了可选的 cache eviction priority hint，要求目标架构 `sm_70` 或更高。

cache eviction priority 是性能提示，支持 `.global` 状态空间，以及指向 `.global` 状态空间的通用地址。

![cache eviction priority](../../all_in_one/9.5/images/ch09/table-9.7.10.2-eviction.png)

### 9.7.10.3. Data Movement and Conversion Instructions: mov

`mov`：把寄存器变量或立即数写入寄存器变量；取 global、local、shared 状态空间中变量的非通用地址。

**用法**

```
mov.type d, a;
mov.type d, sreg;
mov.type d, avar; // 取变量地址
mov.type d, avar+imm; // 取变量地址并加偏移
mov.u32 d, fname; // 取设备函数地址
mov.u64 d, fname; // 取设备函数地址
mov.u32 d, kernel; // 取 entry 函数地址
mov.u64 d, kernel; // 取 entry 函数地址

.type = { .pred,
 .b16, .b32, .b64,
 .u16, .u32, .u64,
 .s16, .s32, .s64,
 .f32, .f64 };
```

**指令描述**

把 `a` 的值写入寄存器 `d`。`a` 可以是寄存器、特殊寄存器、可寻址内存空间中带可选偏移的变量，或函数名。

对于 `.const`、`.global`、`.local`、`.shared` 状态空间的变量，`mov` 把变量的非通用地址（即变量在其状态空间中的地址）放入目标寄存器。要得到通用地址，可以先用 `mov` 取状态空间内地址，再用 `cvta` 转换；也可以直接用 `cvta` 取通用地址。

如果把设备函数参数的地址移入寄存器，参数会被复制到栈上，地址位于 local 状态空间。

**语义**

```
d = a;
d = sreg;
d = &avar; // 地址是非通用的，位于变量声明的状态空间内
d = &avar+imm;
```

**注意事项**

虽然只要求谓词和 bit-size 类型，但为了程序员方便也包含算术类型，以增强可读性和类型检查。

取 kernel 或设备函数地址时，只允许 `.u32` 或 `.u64` 指令类型。如果使用有符号类型，不算编译错误，但编译器会给出警告。

**PTX ISA 注意事项**

- PTX ISA 1.0 引入；
- 取 kernel entry 函数地址要求 PTX ISA 3.1 或更高。kernel 函数地址只应在 CUDA Dynamic Parallelism 系统调用上下文中使用。

**目标 ISA 注意事项**

- `mov.f64` 要求 `sm_13` 或更高；
- 取 kernel entry 函数地址要求 `sm_35` 或更高。

**例子**

```
mov.f32 d,a;
mov.u16 u,v;
mov.f32 k,0.1;
mov.u32 ptr, A; // 把 A 的地址移入 ptr
mov.u32 ptr, A[5]; // 把 A[5] 的地址移入 ptr
mov.u32 ptr, A+20; // 把带偏移的地址移入 ptr
mov.u32 addr, myFunc; // 取设备函数 myFunc 的地址
mov.u64 kptr, main; // 取 entry 函数 main 的地址
```

### 9.7.10.4. Data Movement and Conversion Instructions: mov

`mov`：向量到标量（pack）或标量到向量（unpack）的移动。

**用法**

```
mov.type d, a;

.type = { .b16, .b32, .b64, .b128 };
```

**指令描述**

把向量寄存器 `a` 的 packed 值写入标量寄存器 `d`，或把标量寄存器 `a` 的 unpacked 值写入向量寄存器 `d`。

目标 `d` 是向量寄存器时，只要至少一个元素是标量寄存器，其他元素可以用 sink 符号 `_`。

对于 bit-size 类型，`mov` 可以把向量元素 pack 进标量寄存器，或把标量寄存器的子字段 unpack 到向量。向量总大小和标量大小都必须与指令类型大小匹配。

**语义**

```
// 把两个 8-bit 元素 pack 成 .b16
d = a.x | (a.y << 8)
// 把四个 8-bit 元素 pack 成 .b32
d = a.x | (a.y << 8) | (a.z << 16) | (a.w << 24)
// 把两个 16-bit 元素 pack 成 .b32
d = a.x | (a.y << 16)
// 把四个 16-bit 元素 pack 成 .b64
d = a.x | (a.y << 16) | (a.z << 32) | (a.w << 48)
// 把两个 32-bit 元素 pack 成 .b64
d = a.x | (a.y << 32)
// 把四个 32-bit 元素 pack 成 .b128
d = a.x | (a.y << 32) | (a.z << 64) | (a.w << 96)
// 把两个 64-bit 元素 pack 成 .b128
d = a.x | (a.y << 64)

// 从 .b16 unpack 8-bit 元素
{ d.x, d.y } = { a[0..7], a[8..15] }
// 从 .b32 unpack 8-bit 元素
{ d.x, d.y, d.z, d.w } = { a[0..7], a[8..15], a[16..23], a[24..31] }
// 从 .b32 unpack 16-bit 元素
{ d.x, d.y } = { a[0..15], a[16..31] }
// 从 .b64 unpack 16-bit 元素
{ d.x, d.y, d.z, d.w } = { a[0..15], a[16..31], a[32..47], a[48..63] }
// 从 .b64 unpack 32-bit 元素
{ d.x, d.y } = { a[0..31], a[32..63] }
// 从 .b128 unpack 32-bit 元素
{ d.x, d.y, d.z, d.w } = { a[0..31], a[32..63], a[64..95], a[96..127] }
// 从 .b128 unpack 64-bit 元素
{ d.x, d.y } = { a[0..63], a[64..127] }
```

**PTX ISA 注意事项**

- PTX ISA 1.0 引入；
- `.b128` 类型在 8.3 引入。

**目标 ISA 注意事项**

- 支持所有目标架构；
- `.b128` 要求 `sm_70` 或更高。

**例子**

```
mov.b32 %r1,{a,b}; // a,b 是 .u16
mov.b64 {lo,hi}, %x; // %x 是 double；lo,hi 是 .u32
mov.b32 %r1,{x,y,z,w}; // x,y,z,w 是 .b8
mov.b32 {r,g,b,a},%r1; // r,g,b,a 是 .u8
mov.b64 {%r1, _}, %x; // %x 是 .b64，%r1 是 .b32
mov.b128 {%b1, %b2}, %y; // %y 是 .b128，%b1/%b2 是 .b64
mov.b128 %y, {%b1, %b2};
```

### 9.7.10.5. Data Movement and Conversion Instructions: shfl (deprecated)

`shfl`：在 warp 的线程之间 shuffle 寄存器数据（已弃用）。

**用法**

```
shfl.mode.b32 d[|p], a, b, c;

.mode = { .up, .down, .bfly, .idx };
```

**弃用说明**

不带 `.sync` 限定符的 `shfl` 在 PTX ISA 6.0 弃用。对 `.target` 低于 `sm_70` 的支持可能在未来 PTX ISA 版本移除。对 `.target sm_70` 或更高，PTX ISA 6.4 已移除不带 `.sync` 的 `shfl`。

**指令描述**

在当前执行的 warp 内交换寄存器数据。每个线程根据 `b`、`c` 和 mode 计算源 lane 索引 `j`。如果 `j` 在范围内，线程把 lane `j` 的输入 `a` 复制到自己的目标 `d`；否则复制自己的 `a`。可选目标谓词 `p` 在源 lane 在范围内时为 True，否则 False。

注意：`b` 超出范围仍可能计算出有效的源 lane 索引 `j`，此时会发生数据传输，`p` 为 True。warp 内 divergent 控制流中，如果 active 线程从 inactive 线程取寄存器，结果未定义。

`b` 指定源 lane 或偏移；`c` 包含两个 packed 值：把 warp 逻辑拆分为子段的 mask，以及钳制源 lane 索引的上界。

**语义**

```
lane[4:0] = [Thread].laneid;
bval[4:0] = b[4:0];
cval[4:0] = c[4:0];
mask[4:0] = c[12:8];

if (isActive(Thread) && isGuardPredicateTrue(Thread)) {
 SourceA[lane] = a;
} else {
 // inactive/predicated-off 线程的 SourceA[lane] 不可预测
}
maxLane = (lane[4:0] & mask[4:0]) | (cval[4:0] & ~mask[4:0]);
minLane = (lane[4:0] & mask[4:0]);

switch (.mode) {
 case .up: j = lane - bval; pval = (j >= maxLane); break;
 case .down: j = lane + bval; pval = (j <= maxLane); break;
 case .bfly: j = lane ^ bval; pval = (j <= maxLane); break;
 case .idx: j = minLane | (bval[4:0] & ~mask[4:0]);
 pval = (j <= maxLane); break;
}
if (!pval) j = lane;
d = SourceA[j];
if (dest predicate selected) p = pval;
```

**PTX ISA 注意事项**

- PTX ISA 3.0 引入；
- 6.0 弃用，改用 `shfl.sync`；
- 6.4 起对 `.target sm_70` 或更高不支持。

**目标 ISA 注意事项**

`shfl` 要求 `sm_30` 或更高；从 PTX ISA 6.4 起，`sm_70` 或更高不支持。

**例子**

```
// warp 级 inclusive plus scan
shfl.up.b32 Ry|p, Rx, 0x1, 0x0;
@p add.f32 Rx, Ry, Rx;
shfl.up.b32 Ry|p, Rx, 0x2, 0x0;
@p add.f32 Rx, Ry, Rx;
shfl.up.b32 Ry|p, Rx, 0x4, 0x0;
@p add.f32 Rx, Ry, Rx;
shfl.up.b32 Ry|p, Rx, 0x8, 0x0;
@p add.f32 Rx, Ry, Rx;
shfl.up.b32 Ry|p, Rx, 0x10, 0x0;
@p add.f32 Rx, Ry, Rx;

// warp 级 butterfly reduction
shfl.bfly.b32 Ry, Rx, 0x10, 0x1f;
add.f32 Rx, Ry, Rx;
shfl.bfly.b32 Ry, Rx, 0x8, 0x1f;
add.f32 Rx, Ry, Rx;
shfl.bfly.b32 Ry, Rx, 0x4, 0x1f;
add.f32 Rx, Ry, Rx;
shfl.bfly.b32 Ry, Rx, 0x2, 0x1f;
add.f32 Rx, Ry, Rx;
shfl.bfly.b32 Ry, Rx, 0x1, 0x1f;
add.f32 Rx, Ry, Rx;
```

### 9.7.10.6. Data Movement and Conversion Instructions: shfl.sync

`shfl.sync`：在 warp 线程之间同步 shuffle 寄存器数据。

**用法**

```
shfl.sync.mode.b32 d[|p], a, b, c, membermask;

.mode = { .up, .down, .bfly, .idx };
```

**指令描述**

在 warp 内交换寄存器数据。`shfl.sync` 会使执行线程等待 `membermask` 对应的所有未退出线程执行具有相同限定符和相同 `membermask` 的 `shfl.sync`，然后恢复执行。

`membermask` 是 32-bit 整数，bit 位置对应线程的 `laneid`，表示参与 barrier 的线程。`shfl.sync` 在 `membermask` 内的线程之间交换数据。

每个线程根据 `b`、`c` 和 mode 计算源 lane 索引 `j`。`j` 在范围内时复制 lane `j` 的 `a` 到 `d`，否则复制自己的 `a`；`p` 表示源 lane 是否在范围内。

`b` 指定源 lane 或偏移，`c` 包含拆分 mask 和上界。执行线程不在 `membermask` 中时行为未定义。对 `.target sm_6x` 或更低，`membermask` 中所有线程必须以收敛方式执行同一条 `shfl.sync`，且执行时只有属于某个 `membermask` 的线程可以 active，否则行为未定义。

**语义**

与 `shfl` 类似，但在开头等待 `membermask` 中所有线程到达，并使用 `segmask` 代替 `mask`。

**PTX ISA 注意事项**

PTX ISA 6.0 引入。

**目标 ISA 注意事项**

要求 `sm_30` 或更高。

**例子**

```
shfl.sync.up.b32 Ry|p, Rx, 0x1, 0x0, 0xffffffff;
```

### 9.7.10.7. Data Movement and Conversion Instructions: prmt

`prmt`：从寄存器对中置换字节。

**用法**

```
prmt.b32{.mode} d, a, b, c;

.mode = { .f4e, .b4e, .rc8, .ecl, .ecr, .rc16 };
```

**指令描述**

从两个 32-bit 寄存器中选取四个任意字节，重新组合到 32-bit 目标寄存器。

通用形式（不指定 mode）中，permute control 由四个 4-bit 选择值组成。两个源寄存器中的字节编号为 0 到 7：`{b, a} = {{b7, b6, b5, b4}, {b3, b2, b1, b0}}`。目标寄存器的每个字节用一个 4-bit 选择值定义：低 3 位指定 8 个源字节中哪个移到目标位置；最高位指定是复制字节值，还是把字节符号（字节 msb）复制到目标位置的全部 8 位（符号扩展）。msb=0 表示复制字面值，msb=1 表示复制符号位。符号扩展只在通用形式中执行。

因此，四个 4-bit 值完整指定任意字节置换，作为一个 16-bit permute code。

![通用 prmt 选择值](../../all_in_one/9.5/images/ch09/table-9.7.10.7-prmt-1.png)

更专用的 permute control 使用操作数 `c` 的低 2 位（通常是一个地址指针）控制字节提取：

![专用 prmt 模式](../../all_in_one/9.5/images/ch09/table-9.7.10.7-prmt-2.png)

**语义**

```
tmp64 = (b<<32) | a; // 组成 8 字节源

if ( ! mode ) {
 ctl[0] = (c >> 0) & 0xf;
 ctl[1] = (c >> 4) & 0xf;
 ctl[2] = (c >> 8) & 0xf;
 ctl[3] = (c >> 12) & 0xf;
} else {
 ctl[0] = ctl[1] = ctl[2] = ctl[3] = (c >> 0) & 0x3;
}

tmp[07:00] = ReadByte( mode, ctl[0], tmp64 );
tmp[15:08] = ReadByte( mode, ctl[1], tmp64 );
tmp[23:16] = ReadByte( mode, ctl[2], tmp64 );
tmp[31:24] = ReadByte( mode, ctl[3], tmp64 );
```

**PTX ISA 注意事项**

PTX ISA 2.0 引入。

**目标 ISA 注意事项**

`prmt` 要求 `sm_20` 或更高。

**例子**

```
prmt.b32 r1, r2, r3, r4;
prmt.b32.f4e r1, r2, r3, r4;
```

### 9.7.10.8. Data Movement and Conversion Instructions: ld

`ld`：从可寻址状态空间变量加载到寄存器变量。

**用法**

```
ld{.weak}{.ss}{.cop}{.level::cache_hint}{.level::prefetch_size}{.vec}.type d, [a]{.unified}{, cache_policy};

ld{.weak}{.ss}{.level1::eviction_priority}{.level2::eviction_priority}{.level::cache_hint}{.level::prefetch_size}{.vec}.type d, [a]{.unified}{, cache_policy};

ld.volatile{.ss}{.level::prefetch_size}{.vec}.type d, [a];

ld.relaxed.scope{.ss}{.level1::eviction_priority}{.level2::eviction_priority}{.level::cache_hint}{.level::prefetch_size}{.vec}.type d, [a]{, cache_policy};

ld.acquire.scope{.ss}{.level1::eviction_priority}{.level2::eviction_priority}{.level::cache_hint}{.level::prefetch_size}{.vec}.type d, [a]{, cache_policy};

ld.mmio.sem.sys{.global}.type d, [a];

ld{.ss}.type.proxy::readonly d, [a];

.ss = { .const, .global, .local, .param{::entry, ::func}, .shared{::cta, ::cluster} };
.cop = { .ca, .cg, .cs, .lu, .cv };
.sem = { .acquire, .relaxed };
.level1::eviction_priority = { .L1::evict_normal, .L1::evict_unchanged,
 .L1::evict_first, .L1::evict_last, .L1::no_allocate };
.level2::eviction_priority = {.L2::evict_normal, .L2::evict_first, .L2::evict_last};
.level::cache_hint = { .L2::cache_hint };
.level::prefetch_size = { .L2::64B, .L2::128B, .L2::256B }
.scope = { .cta, .cluster, .gpu, .sys };
.vec = { .v2, .v4, .v8 };
.type = { .b8, .b16, .b32, .b64, .b128,
 .u8, .u16, .u32, .u64,
 .s8, .s16, .s32, .s64,
 .f32, .f64 };
```

**指令描述**

从指定状态空间中 `a` 指定的地址加载到寄存器 `d`。未指定状态空间时使用通用寻址。`.shared` 未指定子限定符时默认 `::cta`。

`.param` 未指定子限定符时：在设备函数内访问默认 `::func`；从 entry 函数访问 kernel 参数时默认 `::entry`，其他情况默认 `::func`。`ld.param::entry` 的 `a` 必须是 kernel 参数地址；`ld.param::func` 的 `a` 必须是设备函数参数地址，否则行为未定义。用于读取设备函数返回值的 `ld.param{::func}` 不能谓词化。

`.relaxed`、`.acquire` 表示内存同步；`.scope` 指定可直接同步的线程集合；`.weak` 表示无同步的内存指令，只有通过其他方式建立同步后，效果才对其他线程可见。

`.proxy::readonly` 表示使用 readonly proxy，访问位置在 kernel 生命周期内视为只读。只能用于 global 状态空间，或指向 global/const 的通用地址；通用地址不在 global/const 窗口内时行为未定义。

`.mmio` 的语义见内存一致性模型，`ld.mmio` 只允许 `.sys` 作用域。`.volatile` 的语义见内存一致性模型。`.weak`、`.volatile`、`.relaxed`、`.acquire` 互斥；都不指定时默认 `.weak`。

`.relaxed`/`.acquire` 可用于 `.global`、`.shared`，或指向它们的通用地址；不允许 cache operation。`.volatile` 可用于 global/shared/local 或指向它们的通用地址；不允许 cache operation。`.mmio` 只能用于 `.global` 或指向 global 的通用地址。

`a` 是带 `.unified` 属性变量的地址时，必须在 `a` 上指定 `.unified`。

`.v8` 支持 `.b32`/`.s32`/`.u32`/`.f32` 且位于 global；`.v4` 支持 `.b64`/`.s64`/`.u64`/`.f64` 且位于 global。`.level1::eviction_priority`/`.level2::eviction_priority` 指定 L1/L2 的 eviction policy；`.level2::eviction_priority` 只支持上述 `.v8.b32`/`.v4.b64` 形式，且 `d` 必须是对应类型的向量。向量表达式 `d` 中可以用 `_` 表示不读取对应内存位置。

`.level::prefetch_size` 是提示，把额外数据取到相应 cache 层，可取 64B/128B/256B；只用于 `.global` 或指向 global 的通用地址，且只是性能提示。

指定 `cache_policy` 时必须带 `.level::cache_hint`。`cache_policy` 是 64-bit 操作数，指定访问期间可能使用的 cache eviction policy。`.unified`、`.level::cache_hint` 只支持 `.global` 或指向 global 的通用地址。`cache_policy` 只是提示，可能不被遵守，不改变内存一致性行为。

**语义**

```
d = a; // 命名变量 a
d = *(&a+immOff) // 变量加偏移
d = *a; // 寄存器
d = *(a+immOff); // 寄存器加偏移
d = *(immAddr); // 立即地址
```

**注意事项**

目标 `d` 必须在 `.reg` 状态空间。目标寄存器可以比指定类型宽：有符号整型符号扩展到目标宽度，无符号和 bit-size 类型零扩展。`.f16` 数据可以用 `ld.b16` 加载，再用 `cvt` 转 `.f32`/`.f64`，或用于半精度指令；`.f16x2` 可用 `ld.b32` 加载后用于半精度指令。

**PTX ISA 注意事项**

- `ld` 在 1.0 引入，`ld.volatile` 在 1.1 引入；
- 通用寻址和 cache operation 在 2.0 引入；
- scope、`.relaxed`、`.acquire`、`.weak` 在 6.0 引入；
- `.const` 的通用寻址在 3.1 引入；
- `.level1::eviction_priority`、`.level::prefetch_size`、`.level::cache_hint` 在 7.4 引入；
- `.cluster` scope 和 `::cta`/`::cluster` 子限定符在 7.8 引入；
- `.unified` 在 8.0 引入；`.mmio` 在 8.2 引入；`.param` 的 `::entry`/`::func`、`.b128` 在 8.3 引入；
- `.sys` + `.b128` 在 8.4 引入；`.level2::eviction_priority`、`.v8.b32`/`.v4.b64` 在 8.8 引入；
- `.volatile` + `.local` 在 9.1 引入；`.acquire` + `.mmio` 在 9.3 引入；`.proxy::readonly` 在 9.4 引入。

**目标 ISA 注意事项**

`ld.f64` 要求 `sm_13` 或更高；scope/relaxed/acquire/weak 要求 `sm_70`；通用寻址和 cache operation 要求 `sm_20`；eviction priority 要求 `sm_70`；prefetch_size 要求 `sm_75`；`.L2::256B` 和 cache_hint 要求 `sm_80`；cluster scope 要求 `sm_90`；`::cta` 要求 `sm_30`，`::cluster` 要求 `sm_90`；`.unified` 要求 `sm_90`；`.mmio` 要求 `sm_70`；`.b128` 要求 `sm_70`；`.level2::eviction_priority`/`.v8.b32`/`.v4.b64` 要求 `sm_100`；`.acquire`+`.mmio` 要求 `sm_75`；`.proxy::readonly` 要求 `sm_90`。

**例子**

```
ld.global.f32 d,[a];
ld.shared.v4.b32 Q,[p];
ld.const.s32 d,[p+4];
ld.local.b32 x,[p+-8]; // 负偏移
ld.local.b64 x,[240]; // 立即地址

ld.global.b16 %r,[fs]; // 把 .f16 数据加载到 32-bit 寄存器
cvt.f32.f16 %r,%r; // 把 f16 升转为 f32

ld.global.b32 %r0, [fs]; // 加载 .f16x2 数据到 32-bit 寄存器
ld.global.b32 %r1, [fs + 4];
add.rn.f16x2 %d0, %r0, %r1;

ld.global.relaxed.gpu.u32 %r0, [gbl];
ld.shared.acquire.gpu.u32 %r1, [sh];
ld.global.relaxed.cluster.u32 %r2, [gbl];
ld.shared::cta.acquire.gpu.u32 %r2, [sh + 4];
ld.shared::cluster.u32 %r3, [sh + 8];
ld.global.mmio.relaxed.sys.u32 %r3, [gbl];
ld.local.volatile.u32 %r4, [lcl];

ld.global.f32 d,[ugbl].unified;
ld.b32 %r0, [%r1].unified;

ld.global.L1::evict_last.u32 d, [p];

ld.global.L2::64B.b32 %r0, [gbl]; // 预取 64B 到 L2
ld.L2::128B.f64 %r1, [gbl];
ld.global.L2::256B.f64 %r2, [gbl];

createpolicy.fractional.L2::evict_last.L2::evict_unchanged.b64 cache_policy, 1.0;
ld.global.L2::cache_hint.b64 x, [p], cache_policy;
ld.param::entry.b32 %rp1, [kparam1];

ld.global.b128 %r0, [gbl]; // 128-bit load

ld.global.acquire.mmio.sys.u32 %r0, [gbl];

// 256-bit load
ld.global.L2::evict_last.v8.f32 { %reg0, _, %reg2, %reg3, %reg4, %reg5, %reg6, %reg7}, [addr];
ld.global.L2::evict_last.L1::evict_last.v4.u64 { %reg0, %reg1, %reg2, %reg3}, [addr];

ld.global.u32.proxy::readonly %r0, [%rd0];
ld.u32.proxy::readonly %r1, [%rd1];
```

### 9.7.10.9. Data Movement and Conversion Instructions: ld.global.nc

`ld.global.nc`：通过 non-coherent cache 从 global 状态空间加载。

**用法**

```
ld.global{.cop}.nc{.level::cache_hint}{.level::prefetch_size}.type d, [a]{, cache_policy};
ld.global{.cop}.nc{.level::cache_hint}{.level::prefetch_size}.vec.type d, [a]{, cache_policy};

ld.global.nc{.level1::eviction_priority}{.level2::eviction_priority}{.level::cache_hint}{.level::prefetch_size}.type d, [a]{, cache_policy};
ld.global.nc{.level1::eviction_priority}{.level2::eviction_priority}{.level::cache_hint}{.level::prefetch_size}.vec.type d, [a]{, cache_policy};

.cop = { .ca, .cg, .cs };
.level1::eviction_priority = { .L1::evict_normal, .L1::evict_unchanged,
 .L1::evict_first, .L1::evict_last, .L1::no_allocate};
.level2::eviction_priority = {.L2::evict_normal, .L2::evict_first, .L2::evict_last};
.level::cache_hint = { .L2::cache_hint };
.level::prefetch_size = { .L2::64B, .L2::128B, .L2::256B }
.vec = { .v2, .v4, .v8 };
.type = { .b8, .b16, .b32, .b64, .b128,
 .u8, .u16, .u32, .u64,
 .s8, .s16, .s32, .s64,
 .f32, .f64 };
```

**指令描述**

从 global 状态空间中 `a` 指定的地址加载到 `d`，可选地缓存到 non-coherent 只读 cache。`a` 必须包含 global 地址。

注意：某些架构上 texture cache 比 global memory cache 更大、带宽更高、延迟更长。对于并行度足以覆盖长延迟的应用，`ld.global.nc` 在这些架构上可能比 `ld.global` 性能更好。

`.v8`/`.v4`、eviction priority、prefetch_size、cache_policy 的约束与 `ld` 相同。

**语义**

```
d = a;
d = *(&a+immOff)
d = *a;
d = *(a+immOff);
d = *(immAddr);
```

**注意事项**

目标 `d` 必须在 `.reg` 状态空间。目标寄存器可以比指定类型宽，扩展规则与 `ld` 相同。`.f16` 可以用 `ld.b16` 加载后 `cvt` 转 `.f32`/`.f64`。

**PTX ISA 注意事项**

- PTX ISA 3.1 引入；
- eviction/prefetch/cache_hint 在 7.4 引入；`.b128` 在 8.3 引入；`.level2::eviction_priority`/`.v8.b32`/`.v4.b64` 在 8.8 引入。

**目标 ISA 注意事项**

- 要求 `sm_32` 或更高；
- `.level1::eviction_priority` 要求 `sm_70`；prefetch_size 要求 `sm_75`；cache_hint 要求 `sm_80`；`.b128` 要求 `sm_70`；`.level2::eviction_priority`/`.v8.b32`/`.v4.b64` 要求 `sm_100`。

**例子**

```
ld.global.nc.f32 d, [a];
ld.global.nc.L1::evict_last.u32 d, [a];

createpolicy.fractional.L2::evict_last.b64 cache_policy, 0.5;
ld.global.nc.L2::cache_hint.f32 d, [a], cache_policy;

ld.global.nc.L2::64B.b32 d, [a];
ld.global.nc.L2::256B.f64 d, [a];

ld.global.nc.b128 d, [a];

ld.global.nc.L2::evict_first.v4.f64 {%reg0, %reg1, %reg2, %reg3}, [a]; // 256-bit load
```

### 9.7.10.10. Data Movement and Conversion Instructions: ldu

`ldu`：从 warp 内线程共同的地址加载只读数据。

**用法**

```
ldu{.ss}.type d, [a];
ldu{.ss}.vec.type d, [a];

.ss = { .global };
.vec = { .v2, .v4 };
.type = { .b8, .b16, .b32, .b64, .b128,
 .u8, .u16, .u32, .u64,
 .s8, .s16, .s32, .s64,
 .f32, .f64 };
```

**指令描述**

从 global 状态空间中 `a` 指定的地址加载只读数据到 `d`；该地址保证在 warp 内所有线程相同。未指定状态空间时使用通用寻址。

**语义**

```
d = a;
d = *(&a+immOff)
d = *a;
d = *(a+immOff);
d = *(immAddr);
```

**注意事项**

目标 `d` 必须在 `.reg` 状态空间。目标寄存器可以比指定类型宽，扩展规则与 `ld` 相同。`.f16` 可用 `ldu.b16` 加载后 `cvt`；`.f16x2` 可用 `ldu.b32` 加载。

**PTX ISA 注意事项**

PTX ISA 2.0 引入；`.b128` 在 8.3 引入。

**目标 ISA 注意事项**

`ldu.f64` 要求 `sm_13` 或更高；`.b128` 要求 `sm_70` 或更高。

**例子**

```
ldu.global.f32 d,[a];
ldu.global.b32 d,[p+4];
ldu.global.v4.f32 Q,[p];
ldu.global.b128 d,[a];
```

### 9.7.10.11. Data Movement and Conversion Instructions: st

`st`：把数据存储到可寻址状态空间变量。

**用法**

```
st{.weak}{.ss}{.cop}{.level::cache_hint}{.vec}.type [a], b{, cache_policy};
st{.weak}{.ss}{.level1::eviction_priority}{.level2::eviction_priority}{.level::cache_hint}{.vec}.type
 [a], b{, cache_policy};
st.volatile{.ss}{.vec}.type [a], b;
st.relaxed.scope{.ss}{.level1::eviction_priority}{.level2::eviction_priority}{.level::cache_hint}{.vec}.type
 [a], b{, cache_policy};
st.release.scope{.ss}{.level1::eviction_priority}{.level2::eviction_priority}{.level::cache_hint}{.vec}.type
 [a], b{, cache_policy};
st.mmio.sem.sys{.global}.type [a], b;

.ss = { .global, .local, .param{::func}, .shared{::cta, ::cluster} };
.sem = { .release, .relaxed };
.level1::eviction_priority = { .L1::evict_normal, .L1::evict_unchanged,
 .L1::evict_first, .L1::evict_last, .L1::no_allocate };
.level2::eviction_priority = { .L2::evict_normal, .L2::evict_first, .L2::evict_last };
.level::cache_hint = { .L2::cache_hint };
.cop = { .wb, .cg, .cs, .wt };
.sem = { .relaxed, .release };
.scope = { .cta, .cluster, .gpu, .sys };
.vec = { .v2, .v4, .v8 };
.type = { .b8, .b16, .b32, .b64, .b128,
 .u8, .u16, .u32, .u64,
 .s8, .s16, .s32, .s64,
 .f32, .f64 };
```

**指令描述**

把 `b` 存入指定状态空间中 `a` 指定的地址。未指定状态空间时使用通用寻址；向 const 内存 store 非法。`.shared` 默认 `::cta`。`.param` 未指定子限定符时默认 `::func`。用于传参的 `st.param{::func}` 不能谓词化。

`.relaxed`/`.release`、`.scope`、`.weak`、`.mmio`、`.volatile` 的语义与限制和 `ld` 对应：relaxed/release 可用于 global/shared 或指向它们的通用地址，不允许 cache operation；volatile 可用于 global/shared/local，不允许 cache operation；mmio 只能用于 global 或指向 global 的通用地址，且只允许 `.sys`。未指定 weak/volatile/relaxed/release 时默认 `.weak`。

`.v8`/`.v4`、eviction priority、prefetch_size、cache_policy 的约束与 `ld` 相同。向量表达式 `b` 中可用 `_` 表示对应目标地址不写数据。

**语义**

```
a = b; // 命名变量
*(&a+immOffset) = b;
*a = b; // 寄存器
*(a+immOffset) = b;
*(immAddr) = b;
```

**注意事项**

`b` 必须在 `.reg` 状态空间。源寄存器可以比指定类型宽，只把指令类型宽度对应的低 n 位写入内存。`.f16` 的 `cvt` 结果可用 `st.b16` 存储，`.f16x2` 可用 `st.b32` 存储。

**PTX ISA 注意事项**

- `st` 在 1.0 引入，`st.volatile` 在 1.1 引入；
- 通用寻址和 cache operation 在 2.0 引入；scope/relaxed/release/weak 在 6.0 引入；
- eviction/cache_hint 在 7.4 引入；cluster scope 和 `::cta`/`::cluster` 在 7.8 引入；
- `.mmio` 在 8.2 引入；`.param::func`、`.b128` 在 8.3 引入；`.sys`+`.b128` 在 8.4 引入；
- `.level2::eviction_priority`、`.v8.b32`/`.v4.b64` 在 8.8 引入；`.volatile`+`.local` 在 9.1 引入；`.release`+`.mmio` 在 9.3 引入。

**目标 ISA 注意事项**

`st.f64` 要求 `sm_13` 或更高；scope/relaxed/release/weak 要求 `sm_70`；通用寻址和 cache operation 要求 `sm_20`；eviction priority 要求 `sm_70`；cache_hint 要求 `sm_80`；cluster scope 要求 `sm_90`；`::cta` 要求 `sm_30`，`::cluster` 要求 `sm_90`；`.mmio` 要求 `sm_70`；`.b128` 要求 `sm_70`；`.level2::eviction_priority`/`.v8.b32`/`.v4.b64` 要求 `sm_100`；`.release`+`.mmio` 要求 `sm_75`。

**例子**

```
st.global.f32 [a],b;
st.local.b32 [q+4],a;
st.global.v4.s32 [p],Q;
st.local.b32 [q+-8],a; // 负偏移
st.local.s32 [100],r7; // 立即地址

cvt.f16.f32 %r,%r;
st.b16 [fs],%r;
st.global.relaxed.sys.u32 [gbl], %r0;
st.shared.release.cta.u32 [sh], %r1;
st.global.relaxed.cluster.u32 [gbl], %r2;
st.shared::cta.release.cta.u32 [sh + 4], %r1;
st.shared::cluster.u32 [sh + 8], %r1;
st.global.mmio.relaxed.sys.u32 [gbl], %r1;
st.local.volatile.u32 [lcl], %r2;

st.global.L1::no_allocate.f32 [p], a;

createpolicy.fractional.L2::evict_last.b64 cache_policy, 0.25;
st.global.L2::cache_hint.b32 [a], b, cache_policy;

st.param::func.b64 [param1], %rp1;

st.global.b128 [a], b; // 128-bit store

st.global.release.mmio.sys.u32 [gbl], %r0;

// 256-bit store
st.global.L2::evict_last.v8.f32 [addr], { %reg0, _, %reg2, %reg3, %reg4, %reg5, %reg6, %reg7};
```

### 9.7.10.12. Data Movement and Conversion Instructions: st.async

`st.async`：异步 store。

**用法**

```
st.async{.weak}{.ss}.completion_mechanism{.vec}.type [a], b, [mbar];

.ss = { .shared::cluster };
.type = { .b32, .b64, .b128,
 .u32, .u64,
 .s32, .s64,
 .f32, .f64 };
.vec = { .v2, .v4 };
.completion_mechanism = { .mbarrier::complete_tx::bytes };

st.async{.mmio}.sem.scope{.ss}.type [a], b;

.sem = { .release };
.scope = { .gpu, .sys };
.ss = { .global };
.type = { .b8, .b16, .b32, .b64,
 .u8, .u16, .u32, .u64,
 .s8, .s16, .s32, .s64,
 .f32, .f64 };
```

**指令描述**

`st.async` 是非阻塞指令，发起异步 store，把源 `b` 写到目标地址 `a`，在 generic proxy 中执行。

`a` 是目标地址，必须是寄存器或 `register + immOff`。`b` 是源值。`mbar` 是 mbarrier 对象地址。

`.mmio` 表示 mmio 操作。`.sem` 指定内存序语义，未指定时默认 `.weak`。`.scope` 指定可直接同步的线程集合。`.ss` 指定目标 `a` 和 mbarrier `mbar` 的状态空间；未指定时使用通用寻址。`.completion_mechanism` 指定观察异步操作完成的方式：`.mbarrier::complete_tx::bytes` 表示完成时对 `mbar` 执行 complete-tx，completeCount 为写入的字节数；该指令通过 generic-proxy 访问 mbarrier。

`.type` 指定源 `b` 的类型。

条件：

- `.sem` 为 `.weak`：这是对 shared memory 的 weak store，通过 mbarrier 通知完成。要求目标 `a` 与 `mbar` 的 shared 地址属于同一 cluster 内同一 CTA，且 `%cluster_nctarank > 1`，否则行为未定义。不能指定 `.mmio`；`.ss` 若指定必须为 `.shared::cluster`；未指定时对 `a`/`mbar` 使用通用寻址，通用地址必须落在 `.shared::cluster` 窗口内；必须指定 `.completion_mechanism` 且为 `.mbarrier::complete_tx::bytes`。
- `.sem` 为 `.release`：这是对 global memory 的 release store，是在 `.scope` 指定的作用域上的强内存操作。指定 `.mmio` 时 `.scope` 必须为 `.sys`；`.ss` 若指定必须为 `.global`；未指定时对 `a` 使用通用寻址，地址必须落在 global 窗口内。

`.vec`：`.v2` 支持 `.b32`/`.b64`/`.s32`/`.s64`/`.u32`/`.u64`/`.f32`/`.f64`；`.v4` 支持 `.b32`/`.s32`/`.u32`/`.f32`。

**PTX ISA 注意事项**

- PTX ISA 8.1 引入；
- `.mmio`、`.release`、`.global`、`.scope` 在 8.7 引入；
- `.b128` 在 9.2 引入。

**目标 ISA 注意事项**

- 要求 `sm_90` 或更高；
- `.mmio`/`.release`/`.global`/`.scope` 要求 `sm_100` 或更高。

**例子**

```
st.async.shared::cluster.mbarrier::complete_tx::bytes.u32 [addr], b, [mbar_addr];

st.async.sys.release.global.u32 [addr], b;

st.async.mbarrier::complete_tx::bytes.b128 [addr], b, [mbar_addr];

st.async.shared::cluster.mbarrier::complete_tx::bytes.b128 [addr], b, [mbar_addr];
```

### 9.7.10.13. Data Movement and Conversion Instructions: multimem.st.async

`multimem.st.async`：对 multimem 地址执行带 release 序的异步 store。

**用法**

```
multimem.st.async.sem.scope{.ss}.type [a], b;

.sem = { .release };
.scope = { .gpu, .sys };
.ss = { .global };
.type = { .b8, .b16, .b32, .b64,
 .u8, .u16, .u32, .u64,
 .s8, .s16, .s32, .s64,
 .f32, .f64 };
```

**指令描述**

`multimem.st.async` 是非阻塞指令，发起异步 store，把 `b` 写到目标 multimem 地址 `a` 所引用的每块 GPU 内存位置。`a` 必须是 multimem 地址，否则行为未定义。

`a` 是目标地址，必须是寄存器或 `register + immOff`；`b` 是源值。

`.sem` 是指定的内存序语义，`.scope` 指定可直接同步的线程集合；该 store 是在 `.scope` 作用域上带 `.release` 语义的强内存操作。`.ss` 若指定必须为 `.global`；未指定时对 `a` 使用通用寻址，地址必须落在 global 窗口内。

**PTX ISA 注意事项**

PTX ISA 9.3 引入。

**目标 ISA 注意事项**

要求 `sm_100` 或更高。

**例子**

```
// 对 multimem 地址做 GPU 作用域 release store，显式 .global
multimem.st.async.release.gpu.global.u32 [mm_addr], src_u32;

// release store，system 作用域，multimem 操作数使用通用寻址
multimem.st.async.release.sys.f64 [mm_addr], src_f64;
```

### 9.7.10.14. Data Movement and Conversion Instructions: st.bulk

`st.bulk`：按状态空间初始化一块内存。

**用法**

```
st.bulk{.weak}{.shared::cta} [a], size, initval; // initval 必须为 0
```

**指令描述**

`st.bulk` 从目标地址 `a` 开始初始化一块 shared memory。32-bit 或 64-bit 整数操作数 `size` 指定要初始化的字节数，必须是 8 的倍数；不是 8 的倍数时行为未定义。`size` 最大值是 16777216。整数常量 `initval` 指定初始化值，唯一允许的数值是 0。

未指定状态空间时使用通用寻址；`a` 不在 shared 窗口内时行为未定义。可选的 `.weak` 指定 `st.bulk` 的内存同步效果。

**PTX ISA 注意事项**

- PTX ISA 8.6 引入；
- 32-bit 长度的 `size` 在 9.0 引入。

**目标 ISA 注意事项**

要求 `sm_100` 或更高。

**例子**

```
st.bulk.weak.shared::cta [dst], n, 0;

st.bulk [gdst], 4096, 0;
```

### 9.7.10.15. Data Movement and Conversion Instructions: multimem.ld_reduce, multimem.st, multimem.red

`multimem.*` 操作作用于 multimem 地址，并访问该地址指向的多个内存位置。

multimem 地址只能由 `multimem.*` 操作访问；用 `ld`、`st` 或其他内存操作访问 multimem 地址会导致未定义行为。multimem 地址的创建和管理见 CUDA Programming Guide。

**用法**

```
// 整型：

multimem.ld_reduce{.ldsem}{.scope}{.ss}.op.type d, [a];
multimem.ld_reduce.weak{.ss}.op.type d, [a];

multimem.st{.stsem}{.scope}{.ss}.type [a], b;
multimem.st.weak{.ss}.type [a], b;

multimem.red{.redsem}{.scope}{.ss}.op.type [a], b;

.ss = { .global }
.ldsem = { .relaxed, .acquire }
.stsem = { .relaxed, .release }
.redsem = { .relaxed, .release }
.scope = { .cta, .cluster, .gpu, .sys }
.op = { .min, .max, .add, .and, .or, .xor }
.type = { .b32, .b64, .u32, .u64, .s32, .s64 }

// 浮点类型：

multimem.ld_reduce{.ldsem}{.scope}{.ss}.op{.acc_prec}{.vec}.type d, [a];
multimem.ld_reduce.weak{.ss}.op{.acc_prec}{.vec}.type d, [a];

multimem.st{.stsem}{.scope}{.ss}{.vec}.type [a], b;
multimem.st.weak{.ss}{.vec}.type [a], b;

multimem.red{.redsem}{.scope}{.ss}.redop{.vec}.redtype [a], b;

.ss = { .global }
.ldsem = { .relaxed, .acquire }
.stsem = { .relaxed, .release }
.redsem = { .relaxed, .release }
.scope = { .cta, .cluster, .gpu, .sys }
.op = { .min, .max, .add }
.redop = { .add }
.acc_prec = { .acc::f32, .acc::f16 }
.vec = { .v2, .v4, .v8 }
.type= { .f16, .f16x2, .bf16, .bf16x2, .f32, .f64, .e5m2, .e5m2x2, .e5m2x4, .e4m3, .e4m3x2, .e4m3x4 }
.redtype = { .f16, .f16x2, .bf16, .bf16x2, .f32, .f64 }
```

**指令描述**

`multimem.ld_reduce` 执行：

1. 对 multimem 地址 `a` 做 load：从 `a` 指向的所有内存位置加载数据；
2. 对加载到的多个数据执行 `.op` 指定的 reduction。

reduction 结果返回寄存器 `d`。

`multimem.st` 把输入 `b` 存储到 `a` 指向的所有内存位置。

`multimem.red` 用操作数 `b` 对 `a` 指向的所有内存位置执行 reduction。`multimem.ld_reduce` 是对加载值做 reduction，而 `multimem.red` 是对所有内存位置做 reduction。

地址 `a` 必须是 multimem 地址，否则行为未定义。未指定状态空间时使用通用寻址；地址不在 `.global` 窗口内时行为未定义。

浮点 multimem 操作中，指定类型大小与 `.vec` 的组合必须等于 32、64 或 128 bit，其他组合不允许。`.f64` 不能与 `.vec` 一起使用。

`.vec` 与浮点基础类型的合法组合：

![multimem 浮点 vec/type 组合](../../all_in_one/9.5/images/ch09/table-9.7.10.15-multimem-1.png)

`.op` 与基础类型的合法组合：

![multimem op/type 组合](../../all_in_one/9.5/images/ch09/table-9.7.10.15-multimem-2.png)

`multimem.ld_reduce` 默认的中间累加精度与指定类型相同。可选的 `.acc_prec` 可以改变中间累加精度：

![multimem 累加精度](../../all_in_one/9.5/images/ch09/table-9.7.10.15-multimem-3.png)

可选的 `.ldsem`、`.stsem`、`.redsem` 分别指定 `multimem.ld_reduce`、`multimem.st`、`multimem.red` 的内存同步效果。未显式指定时，`multimem.ld_reduce` 和 `multimem.st` 默认 `.weak`，`multimem.red` 默认 `.relaxed`。

可选的 `.scope` 指定可以直接观察该操作内存同步效果的线程集合。`multimem.red` 未指定 `.scope` 时默认 `.sys`。

**PTX ISA 注意事项**

- PTX ISA 8.1 引入；
- `.acc::f32` 在 8.2 引入；
- `.e5m2`/`.e5m2x2`/`.e5m2x4`/`.e4m3`/`.e4m3x2`/`.e4m3x4` 在 8.6 引入；
- `.acc::f16` 在 8.6 引入。

**目标 ISA 注意事项**

- 要求 `sm_90` 或更高；
- FP8 类型支持 `sm_100a`、`sm_101a`（9.0 起更名为 `sm_110a`）、`sm_120a`、`sm_121a`，以及 8.8 起同 family 的 `sm_100f`/`sm_101f`（9.0 起更名 `sm_110f`）/`sm_110f` 或更高；
- `.acc::f16` 支持上述架构。

**例子**

```
multimem.ld_reduce.and.b32 val1_b32, [addr1];
multimem.ld_reduce.acquire.gpu.global.add.u32 val2_u32, [addr2];

multimem.st.relaxed.gpu.b32 [addr3], val3_b32;
multimem.st.release.cta.global.u32 [addr4], val4_u32;

multimem.red.relaxed.gpu.max.f64 [addr5], val5_f64;
multimem.red.release.cta.global.add.v4.f32 [addr6], {val6, val7, val8, val9};
multimem.ld_reduce.add.acc::f32.v2.f16x2 {val_10, val_11}, [addr7];

multimem.ld_reduce.relaxed.cta.min.v2.e4m3x2 {val_12, val_13}, [addr8];
multimem.ld_reduce.relaxed.cta.add.v4.e4m3 {val_14, val_15, val_16, val_17}, [addr9];
multimem.ld_reduce.add.acc::f16.v4.e5m2 {val_18, val_19, val_20, val_21}, [addr10];
```

### 9.7.10.16. Data Movement and Conversion Instructions: prefetch, prefetchu

`prefetch`/`prefetchu`：把包含指定地址的 cache line 预取到指定内存层次。

**用法**

```
prefetch{.space}.level [a]; // 预取到 data cache
prefetch{.global}.level::prefetch_size.valid_addr [a]; // 预取到 L1 data cache
prefetch.global.level::eviction_priority [a]; // 预取到 data cache

prefetchu.L1 [a]; // 预取到 uniform cache

prefetch{.tensormap_space}.tensormap [a]; // 预取 tensormap

.space = { .global, .local };
.level = { .L1, .L2 };
.level::prefetch_size = { .L1::32B };
.level::eviction_priority = { .L2::evict_last, .L2::evict_normal };
.tensormap_space = { .const, .param };
```

**指令描述**

`prefetch` 把 global/local 状态空间中包含指定地址的 cache line 带到指定 cache 层。

可选 `.L1::32B` 表示至少预取 32 字节。指定时必须满足：`.valid_addr` 必须存在；`.valid_addr` 要求地址 `a` 指向的至少 1 字节内存位置对该访问有效，否则行为未定义。如果指定 `.space`，必须是 `.global`；未指定时使用通用寻址，通用地址必须落在 global 状态空间内。

指定 `.tensormap` 时，`prefetch` 把 `.const` 或 `.param` 状态空间中包含指定地址的 cache line 预取，供后续 `cp.async.bulk.tensor` 使用。

未指定状态空间时使用通用寻址。可选 `.level::eviction_priority` 指定预取 cache line 的 eviction priority。

`prefetchu` 把包含指定通用地址的 cache line 带入指定 uniform cache 层。对 shared memory 的 prefetch 不执行任何操作。预取到 uniform cache 需要通用地址；如果地址映射到 const、local 或 shared，则不执行操作。

**PTX ISA 注意事项**

- PTX ISA 2.0 引入；
- `.level::eviction_priority` 在 7.4 引入；
- `.tensormap` 在 8.0 引入；
- `.valid_addr` 和 `.L1::32B` 在 9.4 引入。

**目标 ISA 注意事项**

- `prefetch`/`prefetchu` 要求 `sm_20` 或更高；
- eviction priority 要求 `sm_80`；
- `.tensormap` 要求 `sm_90`；
- `.valid_addr`/`.L1::32B` 要求 `sm_90`。

**例子**

```
prefetch.global.L1 [ptr];
prefetch.global.L1::32B.valid_addr [ptr];
prefetch.global.L2::evict_last [ptr];
prefetchu.L1 [addr];
prefetch.const.tensormap [ptr];
```

### 9.7.10.17. Data Movement and Conversion Instructions: applypriority

`applypriority`：对指定 cache 层中的地址应用 cache eviction priority。

**用法**

```
applypriority{.global}.level::eviction_priority [a], size;

.level::eviction_priority = { .L2::evict_normal };
```

**指令描述**

对指定 cache 层中地址范围 `[a..a+size)` 应用 `.level::eviction_priority`。未指定状态空间时使用通用寻址；地址不在 `.global` 窗口内时行为未定义。

`size` 是整数常量，指定应用优先级的字节数；唯一支持的值是 128。`a` 必须按 128 字节对齐。

**PTX ISA 注意事项**

PTX ISA 7.4 引入。

**目标 ISA 注意事项**

要求 `sm_80` 或更高。

**例子**

```
applypriority.global.L2::evict_normal [ptr], 128;
```

### 9.7.10.18. Data Movement and Conversion Instructions: applypriority.async.bulk

`applypriority.async.bulk`：对指定 cache 层中的地址应用 cache eviction priority（异步 bulk 版本）。

**用法**

```
applypriority.async.bulk{.src}.completion_mechanism.level::eviction_priority [a], size;

.level::eviction_priority = { .L2::evict_normal };
.src = { .global };
.completion_mechanism = { .bulk_group };
```

**指令描述**

对 `[a..a+size)` 应用 `.level::eviction_priority`。未指定状态空间时使用通用寻址；地址不在 global 窗口内时行为未定义。

`size` 是 32-bit 整数，指定应用优先级的字节数，必须是 16 的倍数。`a` 必须按 128 字节对齐。

`.bulk_group` 表示该变体使用 bulk async-group 完成机制。该指令在内存一致性模型中视为 weak 内存操作。

**PTX ISA 注意事项**

PTX ISA 9.4 引入。

**目标 ISA 注意事项**

支持同一 family 中的 `sm_107f` 或更高。

**例子**

```
applypriority.async.bulk.global.bulk_group.L2::evict_normal [ptr], 128;
```

### 9.7.10.19. Data Movement and Conversion Instructions: applypriority.async.bulk.tensor

`applypriority.async.bulk.tensor`：对指定 tensor 地址应用 cache eviction priority。

**用法**

```
applypriority.async.bulk.tensor.dim{.src}.completion_mechanism{.load_mode}
 .level::eviction_priority{.override::global_address}{.override_attribute}
 [tensorMap{, gAddrToOverride}{, attributeOverrideInfo}, tensorCoords]{, im2colInfo};

.dim = { .1d, .2d, .3d, .4d, .5d };
.level::eviction_priority = { .L2::evict_normal };
.src = { .global };
.override_attribute = { .override::global_dim_stride, .override::global_dim };
.completion_mechanism = { .bulk_group };
.load_mode = { .tile, .tile::gather4, .im2col,
 .im2col::w, .im2col::w::128 };
```

**指令描述**

对 tensor 应用 cache eviction priority。`.level::eviction_priority` 指定优先级和 cache 层。未指定状态空间时使用通用寻址；地址不在 global 窗口内时行为未定义。

tensor 的基地址、大小等属性由 Tensor-map 指定。可选的 `.override::global_address` 和 `.override_attribute` 支持覆盖 tensorMap 中的属性，细节见“Overriding tensor property value”。

`.bulk_group` 表示使用 bulk async-group 完成机制。该指令在内存一致性模型中视为 weak 内存操作。

**PTX ISA 注意事项**

PTX ISA 9.4 引入。

**目标 ISA 注意事项**

支持同一 family 中的 `sm_107f` 或更高。

**例子**

```
applypriority.async.bulk.tensor.1d.global.bulk_group.L2::evict_normal [tensorDesc,{u}];
applypriority.async.bulk.tensor.2d.global.bulk_group.tile.L2::evict_normal [tensorDesc, {u, v}];
```

### 9.7.10.20. Data Movement and Conversion Instructions: discard

`discard`：丢弃指定地址范围和 cache 层中的数据。

**用法**

```
discard{.global}.level [a], size;

.level = { .L2 };
```

**指令描述**

语义上相当于写入不稳定的不确定值：在内存被覆盖之前，读取这些位置可能每次返回不同的 bit pattern。

该操作提示实现：指定 cache 层中的数据可以被破坏性丢弃，而不写回内存。

`size` 是整数常量，指定地址范围 `[a, a+size)` 的字节数；唯一支持的值是 128。未指定状态空间时使用通用寻址；地址不在 global 窗口内时行为未定义。`a` 必须按 128 字节对齐。

**PTX ISA 注意事项**

PTX ISA 7.4 引入。

**目标 ISA 注意事项**

要求 `sm_80` 或更高。

**例子**

```
discard.global.L2 [ptr], 128;
ld.weak.u32 r0, [ptr];
ld.weak.u32 r1, [ptr];
// r0 和 r1 的值可能不同！
```

### 9.7.10.21. Data Movement and Conversion Instructions: createpolicy

`createpolicy`：为指定 cache 层创建 cache eviction policy。

**用法**

```
// 基于范围的 policy
createpolicy.range{.global}.level::primary_priority{.level::secondary_priority}.b64
 cache_policy, [a], primary-size, total-size;

// Fabric 范围 policy
createpolicy.range.fabric.level::primary_priority{.level::secondary_priority}.b64
 cache_policy, [aLe, aOff], primary-size, total-size;

// 基于比例的 policy
createpolicy.fractional.level::primary_priority{.level::secondary_priority}.b64
 cache_policy{, fraction};

// 转换 CUDA API 的 access property
createpolicy.cvt.L2.b64 cache_policy, access-property;

.level::primary_priority = { .L2::evict_last, .L2::evict_normal,
 .L2::evict_first, .L2::evict_unchanged };
.level::secondary_priority = { .L2::evict_first, .L2::evict_unchanged };
```

**指令描述**

在 64-bit opaque 寄存器 `cache_policy` 中为指定 cache 层创建 eviction policy。该 policy 指定带 `.level::cache_hint` 的内存操作如何应用 eviction priority。

有两种 policy：

**基于范围的 policy：** `createpolicy.range` 指定三个地址范围的 eviction 行为：

- `[a .. a + (primary-size - 1)]`：primary range；
- `[a + primary-size .. a + (total-size - 1)]`：trailing secondary range；
- `[a - (total-size - primary-size) .. (a - 1)]`：preceding secondary range。

`createpolicy.range.fabric` 在 fabric handle 内指定类似三个范围，起始地址为 `aOff`。

内存地址落在 primary range 时应用 `.level::primary_priority`；落在任一 secondary range 时应用 `.level::secondary_priority`；不在任何范围内时，应用的优先级未指定。

`primary-size` 是 32-bit，指定 primary range 字节数；`total-size` 是 32-bit，指定包含 primary 和 secondary 的总字节数。`primary-size` 必须小于等于 `total-size`，`total-size` 最大 4GB。未指定 `.level::secondary_priority` 时默认 `.L2::evict_unchanged`。未指定状态空间时使用通用寻址；地址不在 global 窗口内时行为未定义。

**基于比例的 policy：** 带 `.level::cache_hint` 的内存操作可以用 fraction-based policy，请求按 32-bit 浮点 `fraction` 指定的比例，对一部分 cache 访问应用 `.level::primary_priority`，其余访问应用 `.level::secondary_priority`。也就是说，每次内存访问以 `fraction` 的概率获得 primary priority。`fraction` 合法范围是 `(0.0, 1.0]`，未指定时默认 1.0。未指定 `.level::secondary_priority` 时默认 `.L2::evict_unchanged`。

CUDA API 创建的 access property 可以通过 `createpolicy.cvt` 转成 cache eviction policy；`access-property` 是 64-bit opaque 寄存器。

**PTX ISA 注意事项**

- PTX ISA 7.4 引入；
- `createpolicy.range.fabric` 在 9.4 引入。

**目标 ISA 注意事项**

- 要求 `sm_80` 或更高；
- `createpolicy.range.fabric` 要求 `sm_100` 或更高。

**例子**

```
createpolicy.fractional.L2::evict_last.b64 policy, 1.0;
createpolicy.fractional.L2::evict_last.L2::evict_unchanged.b64 policy, 0.5;

createpolicy.range.L2::evict_last.L2::evict_first.b64
 policy, [ptr], 0x100000, 0x200000;

createpolicy.range.fabric.L2::evict_last.L2::evict_first.b64
 policy, [leid, off], 0x100000, 0x200000;

createpolicy.cvt.L2.b64 policy, access-prop;
```

### 9.7.10.22. Data Movement and Conversion Instructions: isspacep

`isspacep`：查询通用地址是否落在指定状态空间窗口内。

**用法**

```
isspacep.space p, a; // 结果为 .pred

.space = { .const, .global, .local, .shared{::cta, ::cluster}, .param{::entry} };
```

**指令描述**

如果通用地址 `a` 落在指定状态空间窗口内，谓词 `p` 写 1，否则写 0。`p` 为 `.pred`；源地址必须是 `.u32` 或 `.u64`。

`isspacep.param{::entry}` 在地址落在 Kernel Function Parameters 窗口内时返回 1，否则 0；未指定子限定符时默认 `::entry`。

`isspacep.global` 对 Kernel Function Parameters 也返回 1，因为 `.param` 窗口包含在 `.global` 窗口内。

`.shared` 未指定子限定符时默认 `::cta`。

注意：`isspacep.shared::cluster` 对 cluster 内线程可访问的所有 shared 地址返回 1，而 `isspacep.shared::cta` 只对执行 CTA 中声明的变量地址返回 1。

**PTX ISA 注意事项**

- PTX ISA 2.0 引入；
- `isspacep.const` 在 3.1 引入；`isspacep.param` 在 7.7 引入；
- `::cta`/`::cluster` 在 7.8 引入；`.param::entry` 在 8.3 引入。

**目标 ISA 注意事项**

- `isspacep` 要求 `sm_20` 或更高；
- `isspacep.param{::entry}` 要求 `sm_70`；
- `::cta` 要求 `sm_30`；`::cluster` 要求 `sm_90`。

**例子**

```
isspacep.const iscnst, cptr;
isspacep.global isglbl, gptr;
isspacep.local islcl, lptr;
isspacep.shared isshrd, sptr;
isspacep.param::entry isparam, pptr;
isspacep.shared::cta isshrdcta, sptr;
isspacep.shared::cluster ishrdany, sptr;
```

### 9.7.10.23. Data Movement and Conversion Instructions: cvta

`cvta`：在 `.const`、Kernel Function Parameters（`.param`）、`.global`、`.local`、`.shared` 状态空间与通用地址之间转换；取这些状态空间中变量的通用地址。

**用法**

```
// 把 const/global/local/shared 地址转换为通用地址
cvta.space.size p, a; // 源地址在寄存器 a
cvta.space.size p, var; // 取 var 的通用地址
cvta.space.size p, var+imm; // 取 var+offset 的通用地址

// 把通用地址转换为 const/global/local/shared 地址
cvta.to.space.size p, a;

.space = { .const, .global, .local, .shared{::cta, ::cluster}, .param{::entry} };
.size = { .u32, .u64 };
```

**指令描述**

在 const、param、global、local、shared 地址与通用地址之间转换。源和目标地址大小必须相同；用 `cvt.u32.u64` 或 `cvt.u64.u32` 截断或零扩展地址。

对于 `.const`、`.param`、`.global`、`.local`、`.shared` 中声明的变量，可以用 `cvta` 取通用地址；源可以是寄存器，或带可选偏移的变量。

把通用地址转换为 const/param/global/local/shared 地址时，如果通用地址不在指定状态空间窗口内，结果未定义；程序可以用 `isspacep` 防护。

`.shared` 的地址必须属于 `::cta` 或 `::cluster` 子限定符指定的空间，否则行为未定义；未指定子限定符时默认 `::cta`。

`.param` 未指定子限定符时默认 `::param::entry`；对于 `.param{::entry}`，`a` 必须是 kernel 参数地址，否则行为未定义。

**PTX ISA 注意事项**

- PTX ISA 2.0 引入；
- `cvta.const`/`cvta.to.const` 在 3.1 引入；`cvta.param`/`cvta.to.param` 在 7.7 引入；
- 当前实现不允许在“常量缓冲区指针作为 kernel 参数”的程序中创建指向 const 变量的通用指针；
- `::cta`/`::cluster` 在 7.8 引入；`.param::entry` 在 8.3 引入。

**目标 ISA 注意事项**

- `cvta` 要求 `sm_20` 或更高；
- `cvta.param{::entry}`/`cvta.to.param{::entry}` 要求 `sm_70`；
- `::cta` 要求 `sm_30`；`::cluster` 要求 `sm_90`。

**例子**

```
cvta.const.u32 ptr,cvar;
cvta.local.u32 ptr,lptr;
cvta.shared::cta.u32 p,As+4;
cvta.shared::cluster.u32 ptr, As;
cvta.to.global.u32 p,gptr;
cvta.param.u64 ptr,pvar;
cvta.to.param::entry.u64 epptr, ptr;
```

### 9.7.10.24. Data Movement and Conversion Instructions: cvt

`cvt`：把值从一种类型转换为另一种类型。

**用法**

```
cvt{.irnd}{.ftz}{.sat}.dtype.atype d, a; // 整型舍入
cvt{.frnd}{.ftz}{.sat}.dtype.atype d, a; // 浮点舍入

cvt.frnd2{.relu}{.satfinite}{.pzo}.f16.f32 d, a;
cvt.frnd2{.relu}{.satfinite}{.pzo}.f16x2.f32 d, a, b;
cvt.rs{.relu}{.satfinite}.f16x2.f32 d, a, b, rbits;

cvt.frnd2{.relu}{.satfinite}{.pzo}.bf16.f32 d, a;
cvt.frnd2{.relu}{.satfinite}{.pzo}.bf16x2.f32 d, a, b;
cvt.rs{.relu}{.satfinite}.bf16x2.f32 d, a, b, rbits;

cvt.rna{.satfinite}.tf32.f32 d, a;
cvt.frnd2{.satfinite}{.relu}{.pzo}.tf32.f32 d, a;

cvt.frnd2.satfinite{.relu}{.pzo}{.scaled::n1::ue8m0}.f8x2type.f32 d, a, b{, scale-factor};
cvt.frnd2.satfinite{.relu}{.pzo}{.scaled::n1::ue8m0}.f8x2type.fp16x2type d, a{, scale-factor};
cvt.rn{.relu}.f16x2.f8x2type d, a;
cvt.rn{.relu}{.satfinite}{.scaled::n2::ue8m0}.bf16x2.f8x2type d, a{, scale-factor};
cvt.rs{.relu}.satfinite.f8x4type.f32 d, {a, b, e, f}, rbits;

cvt.frnd2.satfinite{.relu}{.pzo}{.scaled::n1::ue8m0}.f4x2type.f32 d, a, b{, scale-factor};
cvt.frnd2.satfinite{.relu}{.pzo}{.scaled::n1::ue8m0}.f4x2type.fp16x2type d, a{, scale-factor};
cvt.rn{.relu}.f16x2.f4x2type d, a;
cvt.rn{.relu}{.satfinite}{.scaled::n2::ue8m0}.bf16x2.f4x2type d, a{, scale-factor};
cvt.rs{.relu}.satfinite.f4x4type.f32 d, {a, b, e, f}, rbits;

cvt.frnd2.satfinite{.relu}{.pzo}{.scaled::n1::ue8m0}.f6x2type.f32 d, a, b{, scale-factor};
cvt.frnd2.satfinite{.relu}{.pzo}{.scaled::n1::ue8m0}.f6x2type.fp16x2type d, a{, scale-factor};
cvt.rn{.relu}.f16x2.f6x2type d, a;
cvt.rn{.relu}{.satfinite}{.scaled::n2::ue8m0}.bf16x2.f6x2type d, a{, scale-factor};
cvt.rs{.relu}.satfinite.f6x4type.f32 d, {a, b, e, f}, rbits;

cvt.frnd3{.satfinite}.ue8m0x2.f32 d, a, b;
cvt.frnd3{.satfinite}.ue8m0x2.bf16x2 d, a;
cvt.rn.bf16x2.ue8m0x2 d, a;

cvt.frnd2.satfinite{.relu}{.scaled::n2::ue8m0}.s2f6x2.f32 d, a, b{, scale-factor};
cvt.frnd2.satfinite{.relu}{.scaled::n2::ue8m0}.s2f6x2.bf16x2 d, a{, scale-factor};
cvt.rn{.satfinite}{.relu}{.scaled::n2::ue8m0}.bf16x2.s2f6x2 d, a{, scale-factor};

cvt.frnd4{.satfinite}.ue5m3x2.f32 d, a, b;
cvt.frnd2{.satfinite}.scaled::n1::ue8m0.ue5m3x2.f32 d, a, b, scale-factor;

cvt.frnd4{.satfinite}.ue5m3x2.fp16x2type d, a;
cvt.frnd2{.satfinite}.scaled::n1::ue8m0.ue5m3x2.fp16x2type d, a, scale-factor;

cvt.rn.f16x2.ue5m3x2 d, a;
cvt.rn{.satfinite}{.scaled::n2::ue8m0}.bf16x2.ue5m3x2 d, a{, scale-factor};

.irnd = { .rni, .rzi, .rmi, .rpi };
.frnd = { .rn, .rz, .rm, .rp };
.frnd2 = { .rn, .rz };
.frnd3 = { .rz, .rp };
.frnd4 = { .rn, .rz, .rp };
.dtype = .atype = { .u8, .u16, .u32, .u64,
 .s8, .s16, .s32, .s64,
 .bf16, .f16, .f32, .f64 };
.f8x2type = { .e4m3x2, .e5m2x2 };
.f4x2type = { .e2m1x2 };
.f6x2type = { .e2m3x2, .e3m2x2 };
.f4x4type = { .e2m1x4 };
.f8x4type = { .e4m3x4, .e5m2x4 };
.f6x4type = { .e2m3x4, .e3m2x4 };
.fp16x2type = { .f16x2, .bf16x2 };
```

**指令描述**

在不同类型和大小之间转换。

`.f16x2`/`.bf16x2` 指令类型：两个 `.f32` 输入 `a`、`b` 转换为 `.f16`/`.bf16` 后打包到 `d`；`a` 的转换值放在 `d` 的高半部分，`b` 的转换值放在低半部分。

- `.f16x2` 的目标 `d` 为 `.f16x2` 或 `.b32`；
- `.bf16` 的 `d` 为 `.b16`；`.bf16x2` 的 `d` 为 `.b32`；
- `.tf32` 的 `d` 为 `.b32`。

转换到 `.e4m3x2`/`.e5m2x2`/`.ue5m3x2`：`d` 为 `.b16`。两个 `.f32` 输入分别转换，`a` 的结果放在 `d` 的高 8 位，`b` 的结果放在低 8 位。输入为 `.f16x2`/`.bf16x2` 时，`a` 的高 16 位转换结果放高 8 位，低 16 位结果放低 8 位。反向转换到 `.f16x2`/`.bf16x2` 时，`a` 为 `.b16`，高 8 位转出的值放 `d` 高 16 位，低 8 位转出的值放低 16 位。

`.bf16x2` 目标可带可选的 `.b16` `scale-factor` 和 `.scaled::n2::ue8m0`：`scale-factor` 存两个 packed `.ue8m0` 缩放因子，输入先转换再乘以缩放因子；高 8 位对应 `a` 高 8 位，低 8 位对应 `a` 低 8 位；未指定时默认为 `0x7f7f`（两个因子均为 1）。

转换到 `.e2m1x2`：`d` 为 `.b8`。两个 `.f32` 输入分别转换，`a` 的结果放高 4 位，`b` 的结果放低 4 位。输入为 `.f16x2`/`.bf16x2` 时，高 16 位结果放高 4 位，低 16 位结果放低 4 位。反向转换到 `.f16x2`/`.bf16x2` 时，`a` 为 `.b8`，高 4 位转出的值放高 16 位，低 4 位转出的值放低 16 位。`.bf16x2` 目标同样支持 `.scaled::n2::ue8m0` 的 `scale-factor`，默认 `0x7f7f`。

转换到 `.e2m1x4`：`d` 为 `.b16`。四个 `.f32` 输入 `a`、`b`、`e`、`f` 分别转换，从 `d` 的高位到低位各占 4 位。

转换到 `.e2m3x2`/`.e3m2x2`：`d` 为 `.b16`。两个 `.f32` 输入分别转换，`a` 的结果放高 8 位（2 个 MSB 补零），`b` 的结果放低 8 位（2 个 MSB 补零）。输入为 `.f16x2`/`.bf16x2` 时，高 16 位结果放高 8 位，低 16 位结果放低 8 位。反向转换到 `.f16x2`/`.bf16x2` 时，`a` 为 `.b16`，每个 8-bit 值（2 个 MSB 为 0）转换后按高/低 8 位放入高/低 16 位。`.bf16x2` 目标支持 `.scaled::n2::ue8m0`，默认 `0x7f7f`。

转换到 `.e5m2x4`/`.e4m3x4`/`.e3m2x4`/`.e2m3x4`：`d` 为 `.b32`。四个 `.f32` 输入分别转换，从高位到低位各占 8 位；`.e3m2x4`/`.e2m3x4` 的每个 8-bit 输出有 2 个 MSB 补零。

转换到 `.ue8m0x2`：`d` 为 `.b16`。两个 `.f32` 或两个 packed `.bf16` 输入分别转换，`a` 的结果放高 8 位，`b` 的结果放低 8 位。从 `.ue8m0x2`/`.ue5m3x2` 转到 `.bf16x2` 时，`a` 为 `.b16`，高/低 8 位分别转到高/低 16 位。

转换到 `.s2f6x2`：`d` 为 `.b16`。两个 `.f32` 输入分别转成 `.s2f6`，`a` 的结果放高 8 位，`b` 的结果放低 8 位。从 `.bf16x2` 转换时，`a` 的高/低 8 位分别转到 `d` 的高/低 8 位。可选的 `.b16` `scale-factor` 存两个 packed `.ue8m0`；向下转换时输入先除以 `scale-factor` 再转换。高 8 位对应 `a` 高 8 位，低 8 位对应低 8 位；未指定时默认 `0x7f7f`。从 `.s2f6x2` 转到 `.bf16x2` 时，`a` 为 `.b16`，高/低 8 位分别转到高/低 16 位；向上转换时先转换再乘以 `scale-factor`，默认 `0x7f7f`。

`.scaled::n1::ue8m0`/`.scaled::n2::ue8m0` 指定 `scale-factor` 含 1 个或 2 个 packed `.ue8m0` 缩放值。`scale-factor` 必须与这两个限定符之一一起使用：

- `.scaled::n2::ue8m0` 时 `scale-factor` 为 `.b16`，默认 `0x7f7f`；
- `.scaled::n1::ue8m0` 时 `scale-factor` 为 `.b8`，默认 `0x7f`。

`rbits` 是 `.b32` 寄存器，为 `.rs` 舍入模式提供随机位：

- 转换到 `.f16x2`：`rbits` 提供两个 16-bit 值，高 16 位的 13 个 LSB（其余 3 个 MSB 为 0）用于 `a`，低 16 位的 13 个 LSB 用于 `b`；
- 转换到 `.bf16x2`：高 16 位用于 `a`，低 16 位用于 `b`；
- 转换到 `.e4m3x4`/`.e5m2x4`/`.e2m3x4`/`.e3m2x4`：低 16 位用于 `e`、`f`，高 16 位用于 `a`、`b`；
- 转换到 `.e2m1x4`：两个 16-bit 半部分的低 8 位用于 `e`、`f`，高 8 位用于 `a`、`b`。

以下情况必须指定舍入修饰符：

- 目标类型比源类型小的 float-to-float 转换；
- 所有 float-to-int 转换；
- 所有 int-to-float 转换；
- 所有涉及 `.f16x2`、`.e4m3x2`、`.e5m2x2`、`.ue5m3x2`、`.bf16x2`、`.tf32`、`.e2m1x2`、`.e2m3x2`、`.e3m2x2`、`.e4m3x4`、`.e5m2x4`、`.e2m1x4`、`.e2m3x4`、`.e3m2x4`、`.s2f6x2`、`.ue8m0x2` 指令类型的转换。

`.satfinite` 只支持涉及以下目标类型的转换：`.e4m3x2`、`.e5m2x2`、`.e2m1x2`、`.e2m3x2`、`.e3m2x2`、`.e4m3x4`、`.e5m2x4`、`.e2m1x4`、`.e2m3x4`、`.e3m2x4`、`.s2f6x2`，且这些转换必须指定 `.satfinite`。`.f16`、`.bf16`、`.f16x2`、`.bf16x2`、`.tf32`、`.ue8m0x2`、`.ue5m3x2` 作为目标类型时也支持 `.satfinite`。

`.pzo` 只支持目标类型严格小于源类型的 float-to-float 转换：强制输出只产生正零，即如果转换结果为 `-0.0`，则改为 `+0.0`。`.pzo` 只作用于数据格式转换结果，不影响 `rbits` 等其他操作数。

**随机位布局**

`.rs` 舍入到 `.f16`：

![图 39：.f16 目标的 .rs 随机位布局](../../all_in_one/9.5/images/ch09/cvt-rs-rbits-layout-f16.png)

`.rs` 舍入到 `.bf16`：

![图 40：.bf16 目标的 .rs 随机位布局](../../all_in_one/9.5/images/ch09/cvt-rs-rbits-layout-bf16.png)

`.rs` 舍入到 `.e2m1x4`：

![图 41：.e2m1x4 目标的 .rs 随机位布局](../../all_in_one/9.5/images/ch09/cvt-rs-rbits-layout-f4.png)

`.rs` 舍入到 `.e5m2x4`/`.e4m3x4`/`.e3m2x4`/`.e2m3x4`：

![图 42：.e5m2x4/.e4m3x4/.e3m2x4/.e2m3x4 目标的 .rs 随机位布局](../../all_in_one/9.5/images/ch09/cvt-rs-rbits-layout-f8-f6.png)

**整数注意事项**

float-to-integer 转换，以及结果要舍入为整数的同大小 float-to-float 转换，需要整型舍入；其他情况不允许整型舍入。

整型舍入修饰符：

- `.rni`：舍入到最近整数，正好在中点时选偶数；
- `.rzi`：向零方向舍入到最近整数；
- `.rmi`：向负无穷方向舍入到最近整数；
- `.rpi`：向正无穷方向舍入到最近整数。

float-to-integer 转换中，NaN 输入的结果取决于类型：如果源不是 `.f64` 且目标不是 `.s64`/`.u64`，结果为 0；否则为 `1 << (BitWidth(dst) - 1)`，对应无符号的 `(MAXINT >> 1) + 1` 或有符号的 `MININT`。

Subnormal：`sm_20+` 默认支持；`cvt.ftz.dtype.f32` 的 float-to-integer 转换，以及带整型舍入的 `cvt.ftz.f32.f32`，会把 subnormal 输入 flush 为保留符号的零。`.ftz` 只能在 `.dtype` 或 `.atype` 为 `.f32` 时指定，只作用于单精度输入/结果。`sm_1x` 同样 flush；PTX ISA 1.4 及更早版本在目标为 64-bit 时不会 flush 单精度 subnormal，编译器对旧 PTX 保持该行为。

`.scaled::n1::ue8m0`：指定时，输入 `a`、`b` 的 subnormal 值在转换前 flush 为 0。

饱和修饰符 `.sat`：对整型目标，把结果限制在操作大小的 `MININT..MAXINT`；有符号和无符号都适用。只允许在目标类型值域不是源类型值域超集时使用；如果饱和不可能发生，则 `.sat` 非法。float-to-integer 转换默认就把结果钳制到目标范围，因此 `.sat` 是冗余的。

**浮点注意事项**

float-to-float 转换如果损失精度，以及 integer-to-float 转换，需要浮点舍入；其他情况不允许浮点舍入。

浮点舍入修饰符：

- `.rn`：round to nearest, ties to even；
- `.rna`：round to nearest, ties away from zero；
- `.rz`：向零舍入；
- `.rm`：向负无穷舍入；
- `.rp`：向正无穷舍入；
- `.rs`：随机舍入。把提供的随机位 `rbits` 加到输入尾数被截断（丢弃）的位上，根据整数加法的 carry out 决定向零还是远离零舍入。

浮点值也可以用整型舍入修饰符舍入为整数值；操作数必须同大小，结果是浮点格式的整数值。

Subnormal：`sm_20+` 默认支持，`.ftz` 可把单精度 subnormal 输入/结果 flush 为保留符号的零；`.ftz` 只能在 `.dtype`/`.atype` 为 `.f32` 时指定。`sm_1x` 默认 flush。PTX ISA 1.4 及更早时，如果源或目标是 `.f64`，`cvt` 不会 flush 单精度 subnormal；只有 `cvt.f32.f16`、`cvt.f16.f32`、`cvt.f32.f32` 会 flush。

饱和修饰符：

- `.sat`：浮点目标限制到 `[0.0, 1.0]`，NaN 结果 flush 为正零；适用于 `.f16`、`.f32`、`.f64`；
- `.relu`：对 `.f16`、`.f16x2`、`.bf16`、`.bf16x2`、`.e4m3x2`、`.e5m2x2`、`.e2m1x2`、`.e2m3x2`、`.e3m2x2`、`.e4m3x4`、`.e5m2x4`、`.e2m1x4`、`.e2m3x4`、`.e3m2x4`、`.s2f6x2`、`.tf32` 目标，结果为负时钳制为 0，NaN 转为 canonical NaN；
- `.satfinite`：对 `.f16`、`.f16x2`、`.bf16`、`.bf16x2`、`.e4m3x2`、`.e5m2x2`、`.ue5m3x2`、`.ue8m0x2`、`.e4m3x4`、`.e5m2x4`、`.tf32`，NaN 输入得到目标格式的 NaN；对 `.e2m1x2`、`.e2m3x2`、`.e3m2x2`、`.e2m1x4`、`.e2m3x4`、`.e3m2x4`、`.s2f6x2`，NaN 转成正的 `MAX_NORM`。输入绝对值大于目标格式 `MAX_NORM` 时，结果为保留符号的 `MAX_NORM`；`.ue8m0x2`、`.ue5m3x2` 不支持符号，结果为正 `MAX_NORM`。

**注意事项**

源寄存器可以比指定类型宽，但源操作数为 `.bf16`/`.bf16x2` 时除外；转换只使用指令类型宽度对应的低 n 位。目标寄存器也可以比指定类型宽，但目标为 `.bf16`/`.bf16x2`/`.tf32` 时除外；有符号整型结果符号扩展到目标宽度，无符号、bit-size 和浮点类型零扩展。`cvt.f32.bf16` 的 NaN 输入产生未指定 NaN。

**PTX ISA 注意事项**

PTX ISA 1.0 引入；`.relu` 和 `{.f16x2, .bf16, .bf16x2, .tf32}` 目标在 7.0 引入；`cvt.f32.bf16` 在 7.1 引入；bf16 双向转换和 `cvt.tf32.f32.{relu}.{rn/rz}` 在 7.8 引入；FP8 相关转换在 7.8/8.1 引入；`cvt.satfinite.{f16,bf16,f16x2,bf16x2,tf32}.f32` 在 8.1 引入；`cvt.{rn/rz}.satfinite.tf32.f32` 在 8.6 引入；e2m1/e2m3/e3m2/ue8m0 相关转换在 8.6 引入；`.rs` 和 `cvt.rs.{e2m1x4,e4m3x4,e5m2x4,e3m2x4,e2m3x4}.f32` 在 8.7 引入；`cvt.rn.satfinite{.relu}{.e5m2x2/.e4m3x2}{.bf16x2}`、`cvt.rn.satfinite{.relu}{.e2m3x2/.e3m2x2/.e2m1x2}{.f16x2/.bf16x2}`、`.s2f6x2` 在 9.1 引入；`cvt.rn{.satfinite}{.relu}.bf16x2{...}` 在 9.2 引入；`.rz`、`.pzo`、`.scaled::n1::ue8m0`、`.ue5m3x2` 在 9.4 引入。

**目标 ISA 注意事项**

`cvt` 与 `.f64` 互转要求 `sm_13` 或更高；`.relu` 和 `{.f16x2, .bf16, .bf16x2, .tf32}` 目标要求 `sm_80`；`cvt.f32.bf16` 要求 `sm_80`；bf16 双向转换和 `cvt.tf32.f32.{relu}.{rn/rz}` 要求 `sm_90`；`cvt.f32.bf16` 的 `.ftz` 要求 `sm_90`；FP8 转换要求 `sm_89`；`cvt.{rn/rz}.satfinite.tf32.f32` 要求 `sm_100`；e2m1/e2m3/e3m2/ue8m0 相关转换支持 `sm_100a`、`sm_101a`（9.0 起更名 `sm_110a`）、`sm_120a`，以及 8.8 起同 family 的 `sm_100f`/`sm_101f`/`sm_120f`/`sm_110f` 或更高；`.rs` 和 `cvt.rs.{e2m1x4,e4m3x4,e5m2x4,e3m2x4,e2m3x4}.f32` 支持 `sm_100a`、`sm_103a`、`sm_107a`；`.s2f6x2` 支持 `sm_100a`、`sm_103a`、`sm_107a`、`sm_110a`、`sm_120a`、`sm_121a`；`.rz`、`.pzo`、`.scaled::n1::ue8m0`、`.ue5m3x2` 支持同一 family 的 `sm_107f` 或更高。

**例子**

```
cvt.f32.s32 f,i;
cvt.s32.f64 j,r; // float-to-int 默认饱和
cvt.rni.f32.f32 x,y; // 舍入到最近整数，结果仍为浮点
cvt.rn.relu.f16.f32 b, f;
cvt.rz.f16x2.f32 b1, f, f1;
cvt.rn.relu.satfinite.f16x2.f32 b1, f, f1;
cvt.rn.bf16.f32 b, f;
cvt.rz.relu.satfinite.bf16.f32 b, f;
cvt.rz.satfinite.bf16x2.f32 b1, f, f1;
cvt.rna.satfinite.tf32.f32 b1, f;
cvt.rn.relu.tf32.f32 d, a;
cvt.f64.bf16.rp f, b;
cvt.bf16.f16.rz b, f;
cvt.bf16.u64.rz b, u;
cvt.s8.bf16.rpi s, b;
cvt.rn.satfinite.e4m3x2.f32 d, a, b;
cvt.rn.relu.satfinite.e5m2x2.f16x2 d, a;
cvt.rn.f16x2.e4m3x2 d, a;
cvt.rn.relu.f16x2.e2m1x2 d, a;
cvt.rn.satfinite.e2m3x2.f32 d, a, b;
cvt.rn.relu.f16x2.e3m2x2 d, a;
cvt.rs.f16x2.f32 d, a, b, rbits;
cvt.rs.satfinite.e2m1x4.f32 d, {a, b, e, f}, rbits;
cvt.rn.satfinite.relu.e2m1x2.f16x2 d, a;
cvt.rn.satfinite.e2m3x2.bf16x2 d, a;
cvt.rn.satfinite.scaled::n2::ue8m0.s2f6x2.f32 d, a, b, scale-factor;
cvt.rz.satfinite.e2m3x2.f32 d, a, b;
cvt.rn.bf16.f32.pzo b, f;
cvt.rn.relu.satfinite.f16x2.f32.pzo b1, f, f1;
cvt.rn.satfinite.scaled::n1::ue8m0.e4m3x2.bf16x2 b16_0, b32_0, b8_0;
cvt.bf16x2.e5m2x2.rn.relu.scaled::n2::ue8m0.satfinite d, a, scale-factor;
```

### 9.7.10.25. Data Movement and Conversion Instructions: cvt.pack

`cvt.pack`：把两个整数值从一种整型转换为另一种整型并打包。

**用法**

```
cvt.pack.sat.convertType.abType d, a, b;
 .convertType = { .u16, .s16 }
 .abType = { .s32 }

cvt.pack.sat.convertType.abType.cType d, a, b, c;
 .convertType = { .u2, .s2, .u4, .s4, .u8, .s8 }
 .abType = { .s32 }
 .cType = { .b32 }
```

**指令描述**

把两个 32-bit 整数 `a`、`b` 转换为指定类型，并打包到 `d`。`d` 是无符号 32-bit 整数；`a`、`b` 为 `.abType`；`c` 为 `.cType`。

`a`、`b` 带饱和地转换为 `.convertType`，结果打包到 `d` 的低位。指定 `c` 时，`d` 的剩余位从 `c` 的低位复制。

**语义**

```
ta = a < MIN(convertType) ? MIN(convertType) : a;
ta = a > MAX(convertType) ? MAX(convertType) : a;
tb = b < MIN(convertType) ? MIN(convertType) : b;
tb = b > MAX(convertType) ? MAX(convertType) : b;

size = sizeInBits(convertType);
td = tb;
for (i = size; i <= 2 * size - 1; i++) {
 td[i] = ta[i - size];
}

if (isU16(convertType) || isS16(convertType)) {
 d = td;
} else {
 for (i = 0; i < 2 * size; i++) d[i] = td[i];
 for (i = 2 * size; i <= 31; i++) d[i] = c[i - 2 * size];
}
```

**注意事项**

`.sat` 在输入超出 `.convertType` 范围时把转换值限制到 `MIN(convertType)..MAX(convertType)`，防止溢出。

**PTX ISA 注意事项**

PTX ISA 6.5 引入。

**目标 ISA 注意事项**

要求 `sm_72` 或更高；`.u4`/`.s4`/`.u2`/`.s2` 要求 `sm_75` 或更高。

**例子**

```
cvt.pack.sat.s16.s32 %r1, %r2, %r3; // 32-bit 转 16-bit
cvt.pack.sat.u8.s32.b32 %r4, %r5, %r6, 0; // 32-bit 转 8-bit
cvt.pack.sat.u8.s32.b32 %r7, %r8, %r9, %r4; // %r7 = { %r5, %r6, %r8, %r9 }
cvt.pack.sat.u4.s32.b32 %r10, %r12, %r13, %r14; // 32-bit 转 4-bit
cvt.pack.sat.s2.s32.b32 %r15, %r16, %r17, %r18; // 32-bit 转 2-bit
```

### 9.7.10.26. Data Movement and Conversion Instructions: mapa

`mapa`：把 shared 变量地址映射到目标 CTA。

**用法**

```
mapa{.space}.type d, a, b;

// 把寄存器 a 中的 shared 地址映射到 CTA b
mapa.shared::cluster.type d, a, b;

// 把 shared 变量映射到 CTA b
mapa.shared::cluster.type d, sh, b;

// 把 shared 变量+offset 映射到 CTA b
mapa.shared::cluster.type d, sh + imm, b;

// 把寄存器 a 中的通用地址映射到 CTA b
mapa.type d, a, b;

.space = { .shared::cluster }
.type = { .u32, .u64 }
```

**指令描述**

取得操作数 `a` 指定地址在操作数 `b` 指定 CTA 中对应的地址。`.type` 指定目标 `d` 和源 `a` 的类型。

`.space` 为 `.shared::cluster` 时，`a` 是 shared 变量或含有效 shared 地址的寄存器，`d` 是 shared 地址；未指定 `.space` 时，`a`、`d` 都是含 shared 通用地址的寄存器。

`b` 是 32-bit 整数，表示目标 CTA 的 rank。`d` 保存 CTA `b` 中对应 `a` 的地址。

**PTX ISA 注意事项**

PTX ISA 7.8 引入。

**目标 ISA 注意事项**

要求 `sm_90` 或更高。

**例子**

```
mapa.shared::cluster.u64 d1, %reg1, cta;
mapa.shared::cluster.u32 d2, sh, 3;
mapa.u64 d3, %reg2, cta;
```

### 9.7.10.27. Data Movement and Conversion Instructions: getctarank

`getctarank`：生成地址所在 CTA 的 rank。

**用法**

```
getctarank{.space}.type d, a;

// 从寄存器 a 中的 shared 地址取 CTA rank
getctarank.shared::cluster.type d, a;

// 从 shared 变量取 CTA rank
getctarank.shared::cluster.type d, var;

// 从 shared 变量+offset 取 CTA rank
getctarank.shared::cluster.type d, var + imm;

// 从寄存器 a 中的 shared 变量通用地址取 CTA rank
getctarank.type d, a;

.space = { .shared::cluster }
.type = { .u32, .u64 }
```

**指令描述**

把操作数 `a` 指定地址所在 CTA 的 rank 写入目标 `d`。`.type` 指定源 `a` 的类型。

`.space` 为 `.shared::cluster` 时，`a` 是 shared 变量或含有效 shared 地址的寄存器；未指定 `.space` 时，`a` 是含 shared 通用地址的寄存器。`d` 始终是 32-bit 寄存器，保存 CTA rank。

**PTX ISA 注意事项**

PTX ISA 7.8 引入。

**目标 ISA 注意事项**

要求 `sm_90` 或更高。

**例子**

```
getctarank.shared::cluster.u32 d1, addr;
getctarank.shared::cluster.u64 d2, sh + 4;
getctarank.u64 d3, src;
```

### 9.7.10.28. Data Movement and Conversion Instructions: Asynchronous copy

异步拷贝操作在后台异步执行底层操作，使发起线程可以继续执行后续任务。

异步拷贝可以是作用于大量数据的 bulk 操作，也可以是作用于较小数据的 non-bulk 操作。bulk 异步操作处理的数据量必须是 16 字节的倍数。

异步拷贝通常包括以下序列：

1. 可选地从 tensormap 读取；
2. 从源位置读取数据；
3. 把数据写入目标位置；
4. 使写操作对执行线程或其他线程可见。

#### 9.7.10.28.1. Completion Mechanisms for Asynchronous Copy Operations

线程必须显式等待异步拷贝操作完成，才能访问操作结果。异步拷贝发起后，如果在操作完成前修改源内存位置或 tensor descriptor，或读取目标内存位置，行为未定义。

PTX 支持两种完成机制：async-group 机制和 mbarrier 机制。异步操作可以由其中一种或两种机制跟踪；具体使用哪种机制由指令/指令变体决定。

##### 9.7.10.28.1.1. Async-group mechanism

使用 async-group 完成机制时，发起线程用 commit 操作指定一组异步操作（async-group），再用 wait 操作跟踪该组的完成。发起异步操作的线程必须为 bulk 和 non-bulk 异步操作分别创建 async-group。

commit 操作创建一个 per-thread async-group，包含执行线程此前发起、由 async-group 完成机制跟踪、且尚未提交的所有异步操作，不包含 commit 之后的异步操作。一个已提交的异步操作只属于一个 async-group。

async-group 完成时，组内所有异步操作都已完成，发起这些操作的执行线程可以读取结果。执行线程提交的所有 async-group 总是按提交顺序完成。async-group 内的异步操作之间没有顺序。

典型模式：

1. 发起异步操作；
2. 用 commit 操作把异步操作归入 async-group；
3. 用 wait 操作等待 async-group 完成；
4. 完成后访问组内所有异步操作的结果。

##### 9.7.10.28.1.2. Mbarrier-based mechanism

线程可以用 mbarrier 对象的当前 phase 跟踪一个或多个异步操作的完成。mbarrier 当前 phase 完成时，表示该 phase 跟踪的所有异步操作都已完成，参与该 mbarrier 的所有线程都可以访问结果。

用于跟踪异步操作完成的 mbarrier 对象，可以在异步操作语法中随操作一起指定，也可以作为单独操作指定。对 bulk 异步操作和 fabric 操作，mbarrier 必须在异步操作中指定；对 non-bulk 操作，可以在异步操作之后指定。

典型模式：

1. 发起异步操作；
2. 设置 mbarrier 对象，在它的当前 phase 跟踪异步操作（随操作指定或单独指定）；
3. 用 `mbarrier.test_wait` 或 `mbarrier.try_wait` 等待当前 phase 完成；
4. 返回 True 后，访问被跟踪异步操作的结果。

##### 9.7.10.28.1.3. Report Mechanisms for Asynchronous Copy Operations

copy 方向为 `.global` → `.shared::cta` 或 `.shared::cluster` 的异步拷贝，支持通过 mbarrier 对象报告数据有效性。指定 `.report_mechanism` 时，拷贝操作会检查被复制的数据；如果数据匹配限定符指定的 pattern，就在 mbarrier 上发出 report-on 操作。要避免数据检查，必须把 report mechanism 设为 `.mbarrier::report::disabled`；未指定时默认 `.mbarrier::report::disabled`。数据检查的粒度也由限定符指定。

注意：指定 `.report_mechanism` 进行数据检查时，关联的 mbarrier 操作数必须已用 `.layout::v1` 初始化，否则行为未定义。

表 33 列出支持的 report mechanism：

![表 33：异步拷贝的 report mechanism](../../all_in_one/9.5/images/ch09/table-9.7.10.28-report-mechanisms.png)

#### 9.7.10.28.2. Async Proxy

`cp{.reduce}.async.bulk` 操作在异步代理（async proxy）中执行。跨多个代理访问同一内存位置需要 cross-proxy fence。对 async proxy，应使用 `fence.proxy.async` 在 generic proxy 和 async proxy 之间同步内存。

`cp{.reduce}.async.bulk` 完成后会隐含一次 generic-async proxy fence，因此只要观察到完成，异步操作结果就对 generic proxy 可见。必须使用 async-group 或 mbarrier 完成机制等待 `cp{.reduce}.async.bulk` 完成。

#### 9.7.10.28.3. Data Movement and Conversion Instructions: Non-bulk copy

##### 9.7.10.28.3.1. Data Movement and Conversion Instructions: cp.async

`cp.async`：发起从一个状态空间到另一个状态空间的异步拷贝。

**用法**

```
cp.async.ca.shared{::cta}.global{.level::cache_hint}{.level::prefetch_size}
 [dst], [src], cp-size{, src-size}{, cache_policy};
cp.async.cg.shared{::cta}.global{.level::cache_hint}{.level::prefetch_size}
 [dst], [src], 16{, src-size}{, cache_policy};
cp.async.ca.shared{::cta}.global{.level::cache_hint}{.level::prefetch_size}
 [dst], [src], cp-size{, ignore-src}{, cache_policy};
cp.async.cg.shared{::cta}.global{.level::cache_hint}{.level::prefetch_size}
 [dst], [src], 16{, ignore-src}{, cache_policy};

.level::cache_hint = { .L2::cache_hint }
.level::prefetch_size = { .L2::64B, .L2::128B, .L2::256B }
cp-size = { 4, 8, 16 }
```

**指令描述**

`cp.async` 是非阻塞指令，发起从源地址 `src` 到目标地址 `dst` 的异步拷贝：`src` 位于 global 状态空间，`dst` 位于 shared 状态空间。

`cp-size` 是整数常量，指定复制到 `dst` 的数据字节数，只能是 4、8、16。

可选的 32-bit 操作数 `src-size` 指定从 `src` 实际复制的字节数，必须小于等于 `cp-size`；此时 `dst` 中剩余字节填零。`src-size` 大于 `cp-size` 时行为未定义。

可选的（非立即数）谓词参数 `ignore-src` 指定是否完全忽略源数据：忽略时向 `dst` 复制零；未指定时默认 False。

必须指定 `.async`，表示 `cp` 指令异步发起拷贝，控制权在拷贝完成前返回执行线程。执行线程可以用 async-group 或 mbarrier 完成机制等待拷贝完成；其他同步机制不保证异步拷贝完成。

两个 `cp.async` 之间如果未用 `cp.async.wait_all`、`cp.async.wait_group` 或 mbarrier 显式同步，则没有顺序保证。

`.cg` 表示只在 L2 cache 缓存数据，不在 L1；`.ca` 表示在所有层（包括 L1）缓存。cache operator 只是性能提示。

`cp.async` 在内存一致性模型中视为 generic proxy 中的 weak 内存操作。

`.level::prefetch_size` 是提示，把额外数据取到相应 cache 层，可取 64B/128B/256B；只用于 `.global` 或指向 global 的通用地址，且只是性能提示。

指定 `cache_policy` 时必须带 `.level::cache_hint`；`cache_policy` 是 64-bit 操作数，指定访问期间可能使用的 cache eviction policy。`.level::cache_hint` 只支持 global 或指向 global 的通用地址。`cache_policy` 只是提示，可能不被遵守，不改变内存一致性行为。

**PTX ISA 注意事项**

- PTX ISA 7.0 引入；
- `.level::cache_hint`/`.level::prefetch_size` 在 7.4 引入；
- `ignore-src` 在 7.5 引入；
- `::cta` 在 7.8 引入。

**目标 ISA 注意事项**

- 要求 `sm_80` 或更高；
- `::cta` 要求 `sm_30` 或更高。

**例子**

```
cp.async.ca.shared.global [shrd], [gbl + 4], 4;
cp.async.ca.shared::cta.global [%r0 + 8], [%r1], 8;
cp.async.cg.shared.global [%r2], [%r3], 16;

cp.async.cg.shared.global.L2::64B [%r2], [%r3], 16;
cp.async.cg.shared.global.L2::128B [%r0 + 16], [%r1], 16;
cp.async.cg.shared.global.L2::256B [%r2 + 32], [%r3], 16;

createpolicy.fractional.L2::evict_last.L2::evict_unchanged.b64 cache_policy, 0.25;
cp.async.ca.shared.global.L2::cache_hint [%r2], [%r1], 4, cache_policy;

cp.async.ca.shared.global [shrd], [gbl], 4, p;
cp.async.cg.shared.global.L2::cache_hint [%r0], [%r2], 16, q, cache_policy;
```

##### 9.7.10.28.3.2. Data Movement and Conversion Instructions: cp.async.commit_group

`cp.async.commit_group`：把此前发起但未提交的 `cp.async` 提交到一个 cp.async-group。

**用法**

```
cp.async.commit_group;
```

**指令描述**

为每个线程创建一个新的 cp.async-group，把执行线程此前发起、尚未提交到任何 cp.async-group 的所有 `cp.async` 批量放入新组。如果没有未提交的 `cp.async`，则得到空 cp.async-group。

执行线程可以用 `cp.async.wait_group` 等待组内所有 `cp.async` 完成。同一 cp.async-group 内任意两个 `cp.async` 之间没有内存顺序保证，因此两个或更多 `cp.async` 向同一位置复制数据会导致未定义行为。

**PTX ISA 注意事项**

PTX ISA 7.0 引入。

**目标 ISA 注意事项**

要求 `sm_80` 或更高。

**例子**

```
// 例 1
cp.async.ca.shared.global [shrd], [gbl], 4;
cp.async.commit_group; // 标记一个 cp.async 组的结束

// 例 2
cp.async.ca.shared.global [shrd1], [gbl1], 8;
cp.async.ca.shared.global [shrd1+8], [gbl1+8], 8;
cp.async.commit_group; // 组 1 结束

cp.async.ca.shared.global [shrd2], [gbl2], 16;
cp.async.cg.shared.global [shrd2+16], [gbl2+16], 16;
cp.async.commit_group; // 组 2 结束
```

##### 9.7.10.28.3.3. Data Movement and Conversion Instructions: cp.async.wait_group / cp.async.wait_all

`cp.async.wait_group`/`cp.async.wait_all`：等待此前的异步拷贝完成。

**用法**

```
cp.async.wait_group N;
cp.async.wait_all;
```

**指令描述**

`cp.async.wait_group` 使执行线程等待，直到最近的 cp.async-group 中只有 N 个或更少未完成，且此前提交的所有 cp.async-group 都完成。例如 N 为 0 时，等待所有先前 cp.async-group 完成。`N` 是整数常量。

`cp.async.wait_all` 等价于：

```
cp.async.commit_group;
cp.async.wait_group 0;
```

空 cp.async-group 视为已完成。

`cp.async` 的写操作只有在以下条件后才对执行线程可见：

- `cp.async.wait_all` 完成；
- 对包含该 `cp.async` 的 cp.async-group 执行 `cp.async.wait_group` 完成；
- 跟踪该 `cp.async` 完成的 mbarrier 上 `mbarrier.test_wait` 和 `mbarrier.try_wait` 返回 True。

未用 `cp.async.wait_all`、`cp.async.wait_group` 或 mbarrier 同步的两个 `cp.async` 之间没有顺序。

`cp.async.wait_group`/`cp.async.wait_all` 不为 `cp.async` 之外的任何内存操作提供顺序或可见性保证。

**PTX ISA 注意事项**

PTX ISA 7.0 引入。

**目标 ISA 注意事项**

要求 `sm_80` 或更高。

**例子**

```
// .wait_all
cp.async.ca.shared.global [shrd1], [gbl1], 4;
cp.async.cg.shared.global [shrd2], [gbl2], 16;
cp.async.wait_all; // 等待此前所有 cp.async 完成

// .wait_group
cp.async.ca.shared.global [shrd3], [gbl3], 8;
cp.async.commit_group; // 组 1 结束

cp.async.cg.shared.global [shrd4], [gbl4], 16;
cp.async.commit_group; // 组 2 结束

cp.async.cg.shared.global [shrd5], [gbl5], 16;
cp.async.commit_group; // 组 3 结束

cp.async.wait_group 1; // 等待组 1 和组 2 完成
```

#### 9.7.10.28.4. Data Movement and Conversion Instructions: Bulk copy

##### 9.7.10.28.4.1. Data Movement and Conversion Instructions: cp.async.bulk

`cp.async.bulk`：发起从一个状态空间到另一个状态空间的异步 bulk 拷贝。

**用法（按方向）**

```
// global -> shared::cta
cp.async.bulk{.sem}.dst.src.completion_mechanism{.level::cache_hint}{.ignore_oob}
 [dstMem], [srcMem], size{, ignoreBytesLeft, ignoreBytesRight}, [mbar] {, cache_policy};

.sem = { .weak }
.dst = { .shared::cta }
.src = { .global }
.completion_mechanism = { .mbarrier::complete_tx::bytes{.report_mechanism} }
.level::cache_hint = { .L2::cache_hint }
.report_mechanism = { .mbarrier::report::disabled,
 .mbarrier::report::validity::per_16bytes::80000000,
 .mbarrier::report::validity::per_16bytes::8000,
 .mbarrier::report::validity::per_16bytes::80,
 .mbarrier::report::validity::per_16bytes::8,
 .mbarrier::report::validity::per_element::ff
 }

cp.async.bulk.sem.scope.dst.src.completion_mechanism{.level::cache_hint}{.ignore_oob}.type
 [dstMem], [srcMem], size{, ignoreBytesLeft, ignoreBytesRight}, [mbar] {, cache_policy};

.sem = { .relaxed }
.scope = { .cta, .cluster, .gpu, .sys }
.dst = { .shared::cta }
.src = { .global }
.completion_mechanism = { .mbarrier::complete_tx::bytes{.report_mechanism} }
.level::cache_hint = { .L2::cache_hint }
.type = { .b128 }

// global -> shared::cluster
cp.async.bulk{.sem}.dst.src.completion_mechanism{.multicast}{.level::cache_hint}
 [dstMem], [srcMem], size, [mbar] {, ctaMask} {, cache_policy}

.sem = { .weak }
.dst = { .shared::cluster }
.src = { .global }
.completion_mechanism = { .mbarrier::complete_tx::bytes{.report_mechanism} }
.level::cache_hint = { .L2::cache_hint }
.multicast = { .multicast::cluster{::16b, ::32b} }

cp.async.bulk.sem.scope.dst.src.completion_mechanism{.multicast}{.level::cache_hint}.type
 [dstMem], [srcMem], size, [mbar] {, ctaMask} {, cache_policy};

.sem = { .relaxed }
.scope = { .cta, .cluster, .gpu, .sys }
.dst = { .shared::cluster }
.src = { .global }
.type = { .b128 }
.multicast = { .multicast::cluster{::16b, ::32b} }

// shared::cta -> shared::cluster
cp.async.bulk{.sem}.dst.src.completion_mechanism [dstMem], [srcMem], size, [mbar]

.sem = { .weak }
.dst = { .shared::cluster }
.src = { .shared::cta }
.completion_mechanism = { .mbarrier::complete_tx::bytes }

cp.async.bulk.sem.scope.dst.src.completion_mechanism.type [dstMem], [srcMem], size, [mbar];

.sem = { .relaxed }
.scope = { .cta, .cluster }
.dst = { .shared::cluster }
.src = { .shared::cta }
.type = { .b128 }

// shared::cta -> global
cp.async.bulk{.sem}.dst.src.completion_mechanism{.level::cache_hint}{.cp_mask}
 [dstMem], [srcMem], size {, cache_policy} {, byteMask}

.sem = { .weak }
.dst = { .global }
.src = { .shared::cta }
.completion_mechanism = { .bulk_group }
.level::cache_hint = { .L2::cache_hint }

cp.async.bulk.sem.scope.dst.src.completion_mechanism{.level::cache_hint}{.cp_mask}.type
 [dstMem], [srcMem], size {, cache_policy} {, byteMask};

.sem = { .relaxed }
.scope = { .cta, .cluster, .gpu, .sys }
.dst = { .global }
.src = { .shared::cta }
.completion_mechanism = { .bulk_group }
.level::cache_hint = { .L2::cache_hint }
.type = { .b128 }
```

**指令描述**

`cp.async.bulk` 是非阻塞指令，发起从 `srcMem` 到 `dstMem` 的异步 bulk 拷贝。方向由 `.src`/`.dst` 指定的状态空间决定。

32-bit 操作数 `size` 指定复制的字节数，必须是 16 的倍数；不是 16 的倍数时行为未定义。`[dstMem, dstMem+size-1]` 不能溢出目标内存空间，`[srcMem, srcMem+size-1]` 不能溢出源内存空间；`dstMem`、`srcMem` 必须按 16 字节对齐。

可选的 `.ignore_oob` 表示 `[srcMem .. srcMem+size)` 开头或结尾最多 15 字节可以越过 global 内存分配边界，对应目标 shared memory 字节的值不确定。32-bit 操作数 `ignoreBytesLeft`/`ignoreBytesRight` 指定开头/结尾可越界的字节数，合法值均为 `[0..15]`，其他值可能未定义。即使使用 `.ignore_oob`，`srcMem`/`dstMem` 仍必须 16 字节对齐，`size` 仍必须是 16 的倍数；`.ignore_oob` 只适用于 global → `.shared::cta`。

使用 `.ignore_oob` 时，如果指定 `.report_mechanism`，必须是 `.mbarrier::report::disabled`。

目标为 `.shared::cta` 时，目标地址必须位于 cluster 内执行 CTA 的 shared memory；源为 `.shared::cta`、目标为 `.shared::cluster` 时，目标必须位于 cluster 内另一个 CTA 的 shared memory。

`.completion_mechanism` 指定该变体支持的完成机制：

![bulk copy 完成机制](../../all_in_one/9.5/images/ch09/table-9.7.10.28.4-bulk-completion.png)

`.mbarrier::complete_tx::bytes` 表示使用 mbarrier 完成机制：完成时对 `mbar` 执行 complete-tx，completeCount 为复制的字节数；该指令通过 generic-proxy 访问 mbarrier。

`.bulk_group` 表示使用 bulk async-group 完成机制。

`.multicast::cluster` 允许把数据从 global memory 复制到 cluster 内多个 CTA 的 shared memory。`ctaMask` 指定 cluster 内的目标 CTA，每个 bit 对应目标 CTA 的 `%cluster_ctarank`。可用 `::16b`/`::32b` 指定 `ctaMask` 宽度，默认 16-bit。源数据被 multicast 到每个目标 CTA shared memory 中与 `dstMem` 相同的 CTA 相对偏移；mbarrier 信号也被 multicast 到与 `mbar` 相同的 CTA 相对偏移。

指定 `cache_policy` 时必须带 `.level::cache_hint`；`cache_policy` 是 64-bit 操作数，指定可能使用的 cache eviction policy。`.level::cache_hint` 只在 `.src` 或 `.dst` 至少一个是 `.global` 时支持。`cache_policy` 只是提示，不改变内存一致性行为。

`.report_mechanism` 指定 mbarrier 报告机制，见“Report Mechanisms for Asynchronous Copy Operations”。

`.cp_mask` 需要 `byteMask`：16-bit `byteMask` 的第 i 位指定每个 16 字节源数据块的第 i 个字节是否复制，置位则复制。

`.sem` 指定内存序语义：未指定时默认 `.weak`；`.weak` 时数据拷贝使用 weak 内存操作；`.relaxed` 时使用自然对齐的强内存操作，元素级原子大小由 `.type` 指定，线程作用域由 `.scope` 指定。mbarrier 上的 complete-tx 操作具有 `.cluster` 作用域的 release 语义。

**注意事项**

`shared::cluster.global` 方向的拷贝针对 `sm_90a`/`sm_100f`/`sm_100a`/`sm_103f`/`sm_103a`/`sm_107a`/`sm_107f`/`sm_110f`/`sm_110a` 优化，在其他目标上性能可能显著降低，建议配合这些 `.target` 使用。

**PTX ISA 注意事项**

PTX ISA 8.0 引入；`.shared::cta` 目标在 8.6 引入；`.cp_mask` 在 8.6 引入；`.ignore_oob` 在 9.2 引入；`.weak`/`.relaxed`、`.scope`、`.type` 在 9.3 引入；`.multicast::cluster::16b`/`::32b` 和 `.report_mechanism` 在 9.4 引入。

**目标 ISA 注意事项**

要求 `sm_90` 或更高；`.multicast::cluster{::16b}` 建议用于 `sm_90a`/`sm_100f`/`sm_100a`/`sm_103f`/`sm_103a`/`sm_107a`/`sm_107f`/`sm_110f`/`sm_110a`；`.cp_mask` 要求 `sm_100` 或更高；`.weak`/`.relaxed`/`.scope`/`.type` 支持 `sm_90a`、同 family 的 `sm_100f`/`sm_110f` 或更高；`.multicast::cluster::32b` 和 `.report_mechanism` 支持同 family 的 `sm_107f` 或更高。

**例子**

```
// .global -> .shared::cta
cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [dstMem], [srcMem], size, [mbar];

cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint
 [dstMem], [srcMem], size, [mbar], cache_policy;

// .global -> .shared::cluster
cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [dstMem], [srcMem], size, [mbar];

cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster
 [dstMem], [srcMem], size, [mbar], ctaMask;

cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster::32b
 [dstMem], [srcMem], size, [mbar], ctaMask32;

// 每 16B 用 0x8000 pattern 做 validity check
cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.mbarrier::report::validity::per_16bytes::8000
 [dstMem], [srcMem], size, [mbar];

// .shared::cta -> .shared::cluster
cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [dstMem], [srcMem], size, [mbar];

// .shared::cta -> .global
cp.async.bulk.global.shared::cta.bulk_group [dstMem], [srcMem], size;

// .shared::cta -> .global with .cp_mask
cp.async.bulk.global.shared::cta.bulk_group.L2::cache_hint.cp_mask [dstMem], [srcMem], size, cache_policy, byteMask;

// ignore_oob
cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.ignore_oob [dstMem], [srcMem], size, ignoreBytesLeft, ignoreBytesRight, [mbar];

// .relaxed scope + .b128
cp.async.bulk.relaxed.shared::cta.global.mbarrier::complete_tx::bytes.b128 [dstMem], [srcMem], size, [mbar];
```

##### 9.7.10.28.4.2. Data Movement and Conversion Instructions: cp.reduce.async.bulk

`cp.reduce.async.bulk`：发起异步 reduction 操作。

**用法**

```
cp.reduce.async.bulk{.sem.scope}.dst.src.completion_mechanism.redOp.type
 [dstMem], [srcMem], size, [mbar]

.sem = { .relaxed }
.scope = { .cta, .cluster }
.dst = { .shared::cluster }
.src = { .shared::cta }
.completion_mechanism = { .mbarrier::complete_tx::bytes }
.redOp = { .and, .or, .xor, .add, .inc, .dec, .min, .max }
.type = { .b32, .u32, .s32, .b64, .u64 }

cp.reduce.async.bulk{.sem.scope}.dst.src.completion_mechanism{.level::cache_hint}.redOp.type
 [dstMem], [srcMem], size{, cache_policy}

.sem = { .relaxed }
.scope = { .cta, .cluster, .gpu, .sys }
.dst = { .global }
.src = { .shared::cta }
.completion_mechanism = { .bulk_group }
.level::cache_hint = { .L2::cache_hint }
.type = { .f16, .bf16, .b32, .u32, .s32, .b64, .u64, .s64, .f32, .f64 }
```

**指令描述**

对 `dstMem` 指定的目标数组和 `srcMem` 指定的源数组做异步 reduction。两个数组大小相同，由 `size` 指定；目标数组的每个元素与源数组对应元素按 `.redOp` 做 inline reduction，元素类型由 `.type` 指定。

`size` 必须是 16 的倍数；地址必须 16 字节对齐；源/目标范围不能溢出各自状态空间。

`.redOp` 分类：

- bit-size 操作：`.and`、`.or`、`.xor`；
- 整型操作：`.add`、`.inc`、`.dec`、`.min`、`.max`。`.inc`/`.dec` 的结果在 `[0..x]` 内，`x` 是源状态空间的值；
- 浮点操作 `.add`：round to nearest even。

`cp.reduce.async.bulk.add.f16`/`.add.bf16` 需要 `.noftz`，保留输入/结果 subnormal，不 flush 为零。`cp.reduce.async.bulk.add.f32` 默认等价于指定 `.noftz`。

`.redOp` 与元素类型的合法组合：

![cp.reduce.async.bulk 类型组合](../../all_in_one/9.5/images/ch09/table-9.7.10.28.4-reduce-types.png)

完成机制：

![cp.reduce.async.bulk 完成机制](../../all_in_one/9.5/images/ch09/table-9.7.10.28.4-bulk-completion.png)

`.mbarrier::complete_tx::bytes` 使用 mbarrier 完成，complete-tx 的 completeCount 为复制字节数；`.bulk_group` 使用 bulk async-group 完成。

`cache_policy` 需要 `.level::cache_hint`，只在 `.src`/`.dst` 至少一个是 `.global` 时支持。`.sem.scope` 指定每个元素级 reduction 的内存序语义，元素在指定作用域上原子；源位置访问是 `.weak`，非原子。未指定 `.sem.scope` 时默认 `.relaxed.sys`。从 `srcMem` 的 load 视为 weak 内存操作，mbarrier 上的 complete-tx 具有 `.cluster` 作用域 release 语义；内存操作在 async proxy 中执行。

**PTX ISA 注意事项**

PTX ISA 8.0 引入；`.sem.scope` 在 9.3 引入；`.noftz` + `.f32` 在 9.4 引入。

**目标 ISA 注意事项**

要求 `sm_90` 或更高。

**例子**

```
cp.reduce.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes.add.u64
 [dstMem], [srcMem], size, [mbar];

cp.reduce.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes.min.s32
 [dstMem], [srcMem], size, [mbar];

cp.reduce.async.bulk.global.shared::cta.bulk_group.min.f16 [dstMem], [srcMem], size;

cp.reduce.async.bulk.global.shared::cta.bulk_group.add.noftz.f16 [dstMem], [srcMem], size;

cp.reduce.async.bulk.relaxed.cta.global.bulk_group.add.u64 [dstMem], [srcMem], size, [mbar];
```

##### 9.7.10.28.4.3. Data Movement and Conversion Instructions: cp.async.bulk.prefetch

`cp.async.bulk.prefetch`：提示系统异步预取数据到 cache。

**用法**

```
cp.async.bulk.prefetch.L2.src{.level::cache_hint} [srcMem], size {, cache_policy};
cp.async.bulk.prefetch.L2.src{.level::eviction_priority} [srcMem], size;

.src = { .global }
.level::cache_hint = { .L2::cache_hint }
.level::eviction_priority = { .L2::evict_last }
```

**指令描述**

非阻塞指令，可能发起从 `.src` 状态空间 `srcMem` 到 L2 cache 的异步预取。`size` 是 32-bit 字节数，必须是 16 的倍数；`srcMem` 必须 16 字节对齐。

`cache_policy` 需要 `.level::cache_hint`，指定可能使用的 cache eviction policy；只是性能提示。该指令视为 weak 内存操作。`.level::eviction_priority` 指定预取 cache line 的 eviction priority。

**PTX ISA 注意事项**

PTX ISA 8.0 引入；`.level::eviction_priority` 在 9.4 引入。

**目标 ISA 注意事项**

要求 `sm_90` 或更高；eviction priority 支持同 family 的 `sm_107f` 或更高。

**例子**

```
cp.async.bulk.prefetch.L2.global [srcMem], size;

cp.async.bulk.prefetch.L2.global.L2::cache_hint [srcMem], size, policy;

cp.async.bulk.prefetch.L2.global.L2::evict_last [srcMem], size;
```

##### 9.7.10.28.4.4. Data Movement and Conversion Instructions: multimem.cp.async.bulk

`multimem.cp.async.bulk`：向 multimem 地址范围发起异步拷贝。

**用法**

```
multimem.cp.async.bulk{.sem}.dst.src.completion_mechanism{.cp_mask}
 [dstMem], [srcMem], size{, byteMask};

.sem = { .weak }
.dst = { .global }
.src = { .shared::cta }
.completion_mechanism = { .bulk_group }

multimem.cp.async.bulk.sem.scope.dst.src.completion_mechanism{.cp_mask}.type
 [dstMem], [srcMem], size{, byteMask};

.sem = { .relaxed }
.scope = { .cta, .cluster, .gpu, .sys }
.dst = { .global }
.src = { .shared::cta }
.completion_mechanism = { .bulk_group }
.type = { .b128 }
```

**指令描述**

从 `[srcMem, srcMem+size)` 异步 bulk 拷贝到 multimem 地址范围 `[dstMem, dstMem+size)` 所引用的每块 GPU 内存。`size` 必须是 16 的倍数，地址必须 16 字节对齐；范围不能溢出。

`.completion_mechanism` 只支持 `.bulk_group`（bulk async-group 完成机制）。`.cp_mask` 需要 16-bit `byteMask`：第 i 位指定每个 16 字节源块的第 i 个字节是否复制。

`.sem` 未指定时默认 `.weak`；`.weak` 使用 weak 内存操作；`.relaxed` 使用自然对齐强内存操作，元素级原子大小由 `.type` 指定，作用域由 `.scope` 指定。

**PTX ISA 注意事项**

- PTX ISA 9.1 引入；
- `.weak`/`.relaxed`、`.scope`、`.type` 在 9.3 引入。

**目标 ISA 注意事项**

- 要求 `sm_90` 或更高；
- `.cp_mask` 要求 `sm_100` 或更高；
- `.weak`/`.relaxed`/`.scope`/`.type` 支持 `sm_90a`、同 family 的 `sm_100f`/`sm_110f` 或更高。

**例子**

```
multimem.cp.async.bulk.global.shared::cta.bulk_group [dstMem], [srcMem], size;

multimem.cp.async.bulk.global.shared::cta.bulk_group [dstMem], [srcMem], 512;

multimem.cp.async.bulk.global.shared::cta.bulk_group.cp_mask [dstMem], [srcMem], size, byteMask;

multimem.cp.async.bulk.relaxed.cta.global.shared::cta.bulk_group.b128 [dstMem], [srcMem], size;
```

##### 9.7.10.28.4.5. Data Movement and Conversion Instructions: multimem.cp.reduce.async.bulk

`multimem.cp.reduce.async.bulk`：向 multimem 地址范围发起异步 reduction。

**用法**

```
multimem.cp.reduce.async.bulk{.sem.scope}.dst.src.completion_mechanism.redOp.type [dstMem], [srcMem], size;

.sem = { .relaxed }
.scope = { .cta, .cluster, .gpu, .sys }
.dst = { .global }
.src = { .shared::cta }
.completion_mechanism = { .bulk_group }
.redOp = { .and, .or, .xor, .add, .inc, .dec, .min, .max }
.type = { .f16, .bf16, .b32, .u32, .s32, .b64, .u64, .s64, .f32, .f64 }

multimem.cp.reduce.async.bulk{.sem.scope}.dst.src.completion_mechanism.add.noftz.type [dstMem], [srcMem], size;

.sem = { .relaxed }
.scope = { .cta, .cluster, .gpu, .sys }
.dst = { .global }
.src = { .shared::cta }
.completion_mechanism = { .bulk_group }
.type = { .f16, .bf16, .f32 }
```

**指令描述**

从源 `[srcMem, srcMem+size)` 到 multimem 目标 `[dstMem, dstMem+size)` 所引用的每块 GPU 内存做元素级异步 reduction。每个目标元素与源对应元素按 `.redOp` 做 inline reduction，类型由 `.type` 指定。

`size` 必须是 16 的倍数，地址必须 16 字节对齐；范围不能溢出。

`.redOp` 分类与 `cp.reduce.async.bulk` 相同。浮点 `.add` 使用 round-to-nearest-even，保留输入/结果 subnormal。`add.f16`/`add.bf16` 需要 `.noftz`；`add.f32` 默认等价 `.noftz`。

合法的 `.redOp` 与元素类型组合：

![multimem.cp.reduce.async.bulk 类型组合](../../all_in_one/9.5/images/ch09/table-9.7.10.28.4-multimem-reduce-types.png)

完成机制只支持 `.bulk_group`。`.sem.scope` 指定每个元素级 reduction 的内存序语义，元素在指定作用域上原子；源位置访问是 `.weak`。未指定 `.sem.scope` 时默认 `.relaxed.sys`。从 `srcMem` 的 load 视为 weak 内存操作。

**PTX ISA 注意事项**

- PTX ISA 9.1 引入；
- `.sem.scope` 在 9.3 引入；
- `.noftz` + `.f32` 在 9.4 引入。

**目标 ISA 注意事项**

要求 `sm_90` 或更高。

**例子**

```
multimem.cp.reduce.async.bulk.global.shared::cta.bulk_group.add.u32 [dstMem], [srcMem], size;

multimem.cp.reduce.async.bulk.global.shared::cta.bulk_group.xor.b64 [dstMem], [srcMem], size;

multimem.cp.reduce.async.bulk.global.shared::cta.bulk_group.inc.u32 [dstMem], [srcMem], size;

multimem.cp.reduce.async.bulk.global.shared::cta.bulk_group.max.s32 [dstMem], [srcMem], size;

multimem.cp.reduce.async.bulk.global.shared::cta.bulk_group.add.noftz.f16 [dstMem], [srcMem], size;

multimem.cp.reduce.async.bulk.global.shared::cta.bulk_group.min.bf16 [dstMem], [srcMem], size;

multimem.cp.reduce.async.bulk.relaxed.cta.global.shared::cta.bulk_group.add.u64 [dstMem], [srcMem], size;
```

#### 9.7.10.28.5. Data Movement and Conversion Instructions: Tensor copy

##### 9.7.10.28.5.1. Restriction on Tensor Copy instructions

sub-byte 类型 `.b4x16`、`.b4x16_p64`、`.b6x16_p32`、`.b6p2x16` 有以下限制：

- `cp.reduce.async.bulk` 不支持这些类型；
- `cp.async.bulk.tensor` 方向 `.global.shared::cta` 不支持 `.b4x16_p64`；
- `cp.async.bulk.tensor` 方向 `.shared::cluster.global` 在 `sm_120a` 上不支持 sub-byte 类型；
- OOB-NaN fill 模式不支持这些类型。

`Box-Size[0]` 必须为：

- `.b6x16_p32`/`.b6p2x16`：
  - `sm_107f` 的 `.shared::cluster.global`/`.shared::cta.global` 方向：128B；
  - `sm_107f` 的 `.global.shared::cta` 方向：64B 或 128B；
  - `sm_100f`：96B；
- `.b4x16_p64`：64B。

`Tensor-Size[0]` 必须是以下值的倍数：

- `.b6x16_p32`/`.b6p2x16`：
  - `sm_107f` 的 `.shared::cluster.global`/`.shared::cta.global`：128B；
  - `sm_107f` 的 `.global.shared::cta`：64B 或 128B；
  - `sm_100f`：96B；
- `.b4x16_p64`：64B。

对 `.b4x16_p64`、`.b6x16_p32`、`.b6p2x16`：

- `tensorCoords` 的第一个坐标必须是 128 的倍数；
- global memory 地址必须 32B 对齐；
- 每个维度的 tensor stride 必须 32B 对齐。

`.b6x16_p32`/`.b6p2x16` 还有以下对齐要求：

- `sm_107f` 的 `.shared::cluster.global`/`.shared::cta.global`：global 地址和每个维度的 tensor stride 均 32B 对齐；
- `sm_100f`：global 地址和每个维度的 tensor stride 均 32B 对齐；
- `sm_107f` 的 `.global.shared::cta`：global 地址和每个维度的 tensor stride 均 16B 对齐；
- `sm_100f` 的 `.global.shared::cta`：global 地址和每个维度的 tensor stride 均 32B 对齐。

`.b4x16_p64` 支持以下 swizzling mode：

- None；
- 128B（所有 swizzle atomicity 值，但 32B with 8B flip 除外）。

`.b6x16_p32`/`.b6p2x16` 支持：

- None；
- `sm_107f`：64B，16B atomic；128B，16B/32B/64B atomic；
- `sm_100f`：128B（所有 atomicity，但 32B with 8B flip 除外）。

`.b6x16_p32`/`.b6p2x16` 不支持：

- 32B，16B atomic；
- 128B，32B atomic with 8B flip。

96B swizzle mode 的限制：

- `.swizzle_atomicity` 必须为 16B；
- `.interleave_layout` 不能设置；
- `Box-Size[0]` 必须小于等于 96B；
- 类型不能是 `.b4x16_p64`/`.b6x16_p32`/`.b6p2x16`；
- `.load_mode` 不能是 `.im2col::w::128`。

128B swizzle mode 的 32B atomicity with 8B flip 子模式限制：

- copy 方向必须是 `.shared::cluster.global` 或 `.shared::cta.global`；
- `.load_mode` 不能是 `.im2col::w`/`.im2col::w::128`。

`.global.shared::cta` 方向的限制：

- `tensorCoords` 中 Bounding Box 起始坐标必须非负，但 `sm_107f` 的 `.tile::scatter4` 模式可以负；
- Bounding Box 在 D/H/W 维度必须位于 tensor 边界内，即 Lower-Corner 非负、Upper-Corner 非正。

`sm_120a` 的限制：

- `cp.async.bulk.tensor` 方向 `.shared::cluster.global` 不支持 sub-byte 类型；
- 不支持 `.swizzle_atomicity`。

`sm_103a` 上 `.b6p2x16` 用于 `.global.shared::cta` 时的限制：

- `Box-Size[0]` 必须是 48B 或 96B；
- global 地址 16B 对齐；
- 每个维度的 tensor stride 16B 对齐；
- `tensorCoords` 第一个坐标是 64 的倍数；
- `Tensor-Size[0]` 是 48B 的倍数；
- 支持的 swizzle mode：None、128B（除 32B with 8B flip）、64B with 16B atomicity。

##### 9.7.10.28.5.2. Overriding tensor property value

操作 tensor 数据的 PTX 指令需要 opaque tensor-map 对象，tensor-map 指定 tensor 的各种属性。某些指令带 `.override::*` 限定符时，会忽略 tensor-map 中的特定属性，改用指令操作数的显式值。

**Tensor 基地址覆盖**

`.override::global_address` 允许覆盖 tensor 基地址：忽略 tensorMap 中的 global 地址，改用显式 64-bit 操作数 `gAddrToOverride`。该地址必须 16B 对齐，否则运行时错误。执行期间 `[gAddrToOverride, gAddrToOverride + CU_DEVICE_ATTRIBUTE_TENSOR_MAP_LARGE_ALLOC_MIN_SIZE)` 必须已分配且可访问，否则行为未定义。

**Tensor 属性覆盖**

`.override_attribute` 允许覆盖 tensor 属性，只允许覆盖 global dimension（`global_dim`）和 global stride（`global_stride`）。指定时忽略 tensorMap 中的属性值，改用 `attributeOverrideInfo`。

有效使用条件：

- 必须同时指定 `.override::global_address`；
- tensor 访问模式必须是 tile，即 `.load_mode` 如果指定必须为 `.tile`；
- 如果指定 `.multicast`，必须是 `.multicast::cluster::32b`；
- `tensorCoords` 的起始坐标必须为零，否则行为未定义。

`.override_attribute` 的取值：

- `.override::global_dim`：1D tensor 没有 stride，只能用这个；
- `.override::global_dim_stride`：维度至少为 2 时，dimension 和 stride 必须一起覆盖。

`attributeOverrideInfo` 的形式取决于取值：

![表 34：attributeOverrideInfo 的性质](../../all_in_one/9.5/images/ch09/table-9.7.10.28.5-attribute-override-nature.png)

`.override::global_dim` 时，`tensorSizeToOverride` 是花括号包围的向量，元素为单个 8-bit 或 16-bit 寄存器，指定新的 dimension 值。用 `.b16` 寄存器时，8-bit 值必须放在寄存器低半部分。

`.override::global_dim_stride` 时，`tensorSizeToOverride` 的元素个数必须等于 `.dim` 指定的 tensor 维度数，每个元素为 8-bit 或 16-bit 寄存器；用 `.b16` 时 8-bit 值放在低半部分。`tensorLowerStrideToOverride` 是 32-bit 寄存器向量，元素个数比维度数少 1；`tensorUpperStrideToOverride` 是单个 `.b16` 寄存器，最多含四个 4-bit upper stride 值，个数比维度数少 1。未使用的 bit 可以填零。例如 `.dim = .4d` 时，低 12 bit 是三个 upper stride，高 4 bit 可为 0。

![表 35：attributeOverrideInfo 各部分的类型和大小要求](../../all_in_one/9.5/images/ch09/table-9.7.10.28.5-attribute-override-operands.png)

每个维度的有效 global stride 计算为：

```
tensorGlobalStride[i] = ((tensorLowerStrideToOverride[i] + (tensorUpperStrideToOverride[i] << 32)) << 4);
```

##### 9.7.10.28.5.3. Data Movement and Conversion Instructions: cp.async.bulk.tensor

`cp.async.bulk.tensor`：对 tensor 数据发起从一个状态空间到另一个状态空间的异步拷贝。

**用法（按方向，省略重复限定符）**

```
// global -> shared::cta
cp.async.bulk.tensor.dim.dst.src{.load_mode}.completion_mechanism{.cta_group}{.level::cache_hint}{.override::global_address}{.override_attribute}
 [dstMem], [tensorMap{, gAddrToOverride}{, attributeOverrideInfo}, tensorCoords], [mbar]{, im2colInfo} {, cache_policy}

.dst = { .shared::cta }
.src = { .global }
.dim = { .1d, .2d, .3d, .4d, .5d }
.completion_mechanism = { .mbarrier::complete_tx::bytes{.report_mechanism} }
.cta_group = { .cta_group::1, .cta_group::2 }
.load_mode = { .tile, .tile::gather4, .im2col, .im2col::w, .im2col::w::128 }
.level::cache_hint = { .L2::cache_hint }
.override_attribute = { .override::global_dim, .override::global_dim_stride }

// global -> shared::cluster
cp.async.bulk.tensor.dim.dst.src{.load_mode}.completion_mechanism{.multicast}{.cta_group}{.level::cache_hint}{.override::global_address}{.override_attribute}
 [dstMem], [tensorMap{, gAddrToOverride}{, attributeOverrideInfo}, tensorCoords], [mbar]{, im2colInfo}
 {, ctaMask} {, cache_policy}

.dst = { .shared::cluster }
.src = { .global }
.multicast = { .multicast::cluster{::16b, ::32b} }

// shared::cta -> global
cp.async.bulk.tensor.dim.dst.src{.load_mode}.completion_mechanism{.level::cache_hint}{.override::global_address}{.override_attribute}
 [tensorMap{, gAddrToOverride}{, attributeOverrideInfo}, tensorCoords], [srcMem] {, cache_policy}

.dst = { .global }
.src = { .shared::cta }
.completion_mechanism = { .bulk_group }
.load_mode = { .tile, .tile::scatter4, .im2col_no_offs, .im2col_no_offs::w }
```

**指令描述**

非阻塞指令，从 `.src` 状态空间把 tensor 数据异步拷贝到 `.dst` 状态空间。

`.dst` 为 `.shared::cta` 时，`dstMem` 必须位于 cluster 内执行 CTA 的 shared memory，`mbar` 也必须在执行 CTA 的 shared memory；如果 `mbar` 位于 cluster 内另一个 CTA（remote barrier），`.dst` 必须为 `.shared::cluster`，否则行为未定义。

`.dst` 为 `.shared::cluster` 时，`dstMem` 可以在当前 cluster 内任意 CTA 的 shared memory。

`tensorMap` 是 opaque tensor-map 对象的通用地址，位于 `.param`、`.const` 或 `.global` 空间，指定 tensor copy 属性。tensorMap 在 tensormap proxy 中访问；host 侧创建 tensor-map 的方法见 CUDA Programming Guide。

`.dim` 指定 tensor 维度。`tensorCoords` 是 `.s32` 向量，指定 global memory 中 tensor 数据的起始坐标；其格式取决于 `.load_mode`：

![tensorCoords 格式](../../all_in_one/9.5/images/ch09/table-9.7.10.28.5-load-mode-coords.png)

`.completion_mechanism` 指定该变体支持的完成机制：

![cp.async.bulk.tensor 完成机制](../../all_in_one/9.5/images/ch09/table-9.7.10.28.5-completion.png)

`.mbarrier::complete_tx::bytes` 使用 mbarrier：完成时对 `mbar` 执行 complete-tx，completeCount 为复制字节数；通过 generic-proxy 访问 mbarrier。

`.cta_group` 只能与 mbarrier 完成机制一起使用，用于向 CTA-Pair 中的奇数或偶数 CTA 发信号：

- `.cta_group::1`：`mbar` 必须与 `dstMem` 在同一 CTA 的 shared memory；
- `.cta_group::2`：`mbar` 可以在同一 CTA 或 peer-CTA 的 shared memory；
- 未指定时默认 `.cta_group::1`。

`.bulk_group` 使用 bulk async-group 完成机制。

`.load_mode` 指定源数据如何复制到目标，默认 `.tile`：

- `.tile`：保持源 tensor 的多维布局；
- `.tile::gather4`：把 2D 源 tensor 的四行合并成一个 2D 目标 tensor；
- `.tile::scatter4`：把单个 2D 源 tensor 分成目标 2D tensor 的四行；
- `.im2col`/`.im2col::*`/`.im2col_no_offs`/`.im2col_no_offs::w`：把源 tensor 的某些维度展开为目标的一维列；tensor 至少 3 维。

`im2colInfo` 只能在 `.load_mode` 为 `.im2col`/`.im2col::w`/`.im2col::w::128` 时指定，格式取决于具体 im2col 模式：

![im2colInfo 格式](../../all_in_one/9.5/images/ch09/table-9.7.10.28.5-im2col-info.png)

`wHalo` 是 16-bit 无符号整数：`im2col::w` 合法范围 `[0, 512)`；`im2col::w::128` 为 `[0, 32)`。`wOffset` 是 16-bit 无符号整数，合法范围 `[0, 32)`。

`.multicast::cluster` 允许把 global 数据复制到 cluster 内多个 CTA 的 shared memory；`ctaMask` 的每个 bit 对应目标 CTA 的 `%cluster_ctarank`，默认 16-bit，可用 `::16b`/`::32b`。数据被 multicast 到每个目标 CTA shared memory 中与 `dstMem` 相同的偏移。`.cta_group::1` 时 mbarrier 信号 multicast 到目标 CTA 中与 `mbar` 相同的偏移；`.cta_group::2` 时 mbarrier 信号按 CTA-Pair 的奇偶发送到目标 CTA 或其 peer-CTA。

`.override::global_address`/`.override_attribute` 支持覆盖 tensorMap 属性，见 28.5.2。

指定 `cache_policy` 时需要 `.level::cache_hint`；只是性能提示，不改变内存一致性。`.report_mechanism` 指定 mbarrier 报告机制。

tensor copy 视为 weak 内存操作，mbarrier 上的 complete-tx 具有 `.cluster` 作用域 release 语义。

**注意事项**

`shared::cluster.global` 方向针对 `sm_90a`/`sm_100f`/`sm_100a`/`sm_103f`/`sm_103a`/`sm_107a`/`sm_107f`/`sm_110f`/`sm_110a` 优化，其他目标性能可能显著降低。

**PTX ISA 注意事项**

PTX ISA 8.0 引入；`.shared::cta` 目标、`.tile::gather4`/`.tile::scatter4`、`.im2col::w`/`.im2col::w::128`、`.cta_group` 在 8.6 引入；`.multicast::cluster::16b`/`::32b`、`.override::global_address`/`.override_attribute`、`.im2col_no_offs::w`、`.report_mechanism` 在 9.4 引入。

**目标 ISA 注意事项**

要求 `sm_90` 或更高；`.multicast::cluster` 建议用于 `sm_90a`/`sm_100f`/`sm_100a`/`sm_103f`/`sm_103a`/`sm_110f`/`sm_110a`；`.tile::gather4`/`.im2col::w` 在目标为 `.shared::cluster` 时要求 `sm_100a`（8.8 起支持 `sm_100f`），目标为 `.shared::cta` 时要求 `sm_100` 或更高；`.tile::scatter4` 支持 `sm_100a`/`sm_101a`（9.0 起更名 `sm_110a`）及 8.8 起同 family 的 `sm_100f`/`sm_101f`/`sm_110f`；`.im2col::w::128`、`.cta_group` 支持上述架构；`.multicast::cluster::32b`、`.override::*`、`.im2col_no_offs::w`、`.report_mechanism` 支持同 family 的 `sm_107f` 或更高。

**例子**

```
.reg .b16 ctaMask;
.reg .u16 i2cOffW, i2cOffH, i2cOffD;
.reg .b64 l2CachePolicy;
.reg .b8 newTensorSize_<5>;
.reg .b32 newTensorLowerStrd_<4>;
.reg .b16 tensorUpperStrd;
.reg .u64 gAddrToOverride<3>;

cp.async.bulk.tensor.1d.shared::cta.global.mbarrier::complete_tx::bytes.tile [sMem0], [tensorMap0, {tc0}], [mbar0];

@p cp.async.bulk.tensor.5d.shared::cta.global.im2col.mbarrier::complete_tx::bytes
 [sMem2], [tensorMap2, {tc0, tc1, tc2, tc3, tc4}], [mbar2], {i2cOffW, i2cOffH, i2cOffD};

cp.async.bulk.tensor.1d.shared::cluster.global.mbarrier::complete_tx::bytes.tile [sMem0], [tensorMap0, {tc0}], [mbar0];

@p cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster
 [sMem1], [tensorMap1, {tc0, tc1}], [mbar2], ctaMask;

@p cp.async.bulk.tensor.3d.im2col.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint
 [sMem3], [tensorMap3, {tc0, tc1, tc2}], [mbar3], {i2cOffW}, policy;

@p cp.async.bulk.tensor.1d.global.shared::cta.bulk_group [tensorMap3, {tc0}], [sMem3];

cp.async.bulk.tensor.2d.tile::gather4.shared::cluster.global.mbarrier::complete_tx::bytes
 [sMem5], [tensorMap6, {x0, y0, y1, y2, y3}], [mbar5];

cp.async.bulk.tensor.3d.im2col::w.shared::cluster.global.mbarrier::complete_tx::bytes
 [sMem4], [tensorMap5, {t0, t1, t2}], [mbar4], {im2colwHalo, im2colOff};

cp.async.bulk.tensor.1d.shared::cluster.global.tile.cta_group::2
 [sMem6], [tensorMap7, {tc0}], [peerMbar];

cp.async.bulk.tensor.mbarrier::complete_tx::bytes.shared::cta.global.1d.override::global_address
 [sMem7], [tensorMap8, gAddrToOverride1, {tc0}], [peerMbar];

cp.async.bulk.tensor.mbarrier::complete_tx::bytes.shared::cta.global.5d.tile.override::global_address.cta_group::1.override::global_dim_stride
 [sMem8], [tensorMap9, gAddrToOverride2, {newTensorSize_0, newTensorSize_1, newTensorSize_2, newTensorSize_3, newTensorSize_4}, {newTensorLowerStrd_0, newTensorLowerStrd_1, newTensorLowerStrd_2, newTensorLowerStrd_3}, tensorUpperStrd, {0, 0, 0, 0, 0}], [mbar];

cp.async.bulk.tensor.global.shared::cta.1d.bulk_group.tile.override::global_address.override::global_dim
 [tensorMap10, gAddrToOverride3, {newTensorSize_0}, {0}], [sMem9];

cp.async.bulk.tensor.global.shared::cta.3d.bulk_group.im2col_no_offs::w [tensorMap6, {tc0, tc1, tc2}], [sMem11];

// 每 16B 用 0x8 pattern 做 validity check
cp.async.bulk.tensor.1d.shared::cluster.global.mbarrier::complete_tx::bytes.mbarrier::report::validity::per_16bytes::8 [sMem], [tensorDesc, {u}], [mbar];
```

##### 9.7.10.28.5.4. Data Movement and Conversion Instructions: cp.reduce.async.bulk.tensor

`cp.reduce.async.bulk.tensor`：对 tensor 数据发起异步 reduction。

**用法**

```
cp.reduce.async.bulk.tensor.dim.dst.src.redOp{.load_mode}.completion_mechanism{.level::cache_hint}{.override::global_address}{.override_attribute}
 [tensorMap{, gAddrToOverride}{, attributeOverrideInfo}, tensorCoords], [srcMem] {,cache_policy}

.dst = { .global }
.src = { .shared::cta }
.dim = { .1d, .2d, .3d, .4d, .5d }
.completion_mechanism = { .bulk_group }
.load_mode = { .tile, .im2col_no_offs, .im2col_no_offs::w }
.redOp = { .add, .min, .max, .inc, .dec, .and, .or, .xor}
.override_attribute = { .override::global_dim, .override::global_dim_stride }
```

**指令描述**

非阻塞指令，对 `.dst` 状态空间中的 tensor 数据与 `.src` 状态空间中的 tensor 数据做异步 reduction。

`srcMem` 指定 `.src` 中用于 reduction 的 tensor 数据位置。`tensorMap` 是 opaque tensor-map 的通用地址，位于 `.param`/`.const`/`.global`，指定 tensor copy 属性；在 tensormap proxy 中访问。

`.dst` 中每个 tensor 元素与 `.src` 中对应元素做 inline reduction，`.redOp` 指定 reduction 操作，元素类型由 Tensor-map 指定。

`.dim` 指定维度；`tensorCoords` 是 `.s32` 向量，元素个数等于维度数，指定 global memory 中 reduction 的起始坐标。

`.redOp` 与元素类型的合法组合：

![cp.reduce.async.bulk.tensor 类型组合](../../all_in_one/9.5/images/ch09/table-9.7.10.28.5-reduce-types.png)

`.completion_mechanism` 只支持 `.bulk_group`。`.load_mode` 默认 `.tile`；`.im2col_no_offs`/`.im2col_no_offs::w` 把源 tensor 的某些维度展开为一维列，tensor 至少 3 维。

`.override::*` 支持属性覆盖，见 28.5.2。`cache_policy` 需要 `.level::cache_hint`，只在 `.src`/`.dst` 至少一个是 `.global` 时支持；只是性能提示。

每个 reduction 操作具有独立的 `.relaxed.gpu` 内存序语义，元素级原子。load 操作视为 weak 内存操作，mbarrier 上的 complete-tx 具有 `.cluster` 作用域 release 语义。

**PTX ISA 注意事项**

PTX ISA 8.0 引入；`.override::*`、`.im2col_no_offs::w` 在 9.4 引入。

**目标 ISA 注意事项**

要求 `sm_90` 或更高；`.override::*`、`.im2col_no_offs::w` 支持同 family 的 `sm_107f` 或更高。

**例子**

```
cp.reduce.async.bulk.tensor.1d.global.shared::cta.add.tile.bulk_group
 [tensorMap0, {tc0}], [sMem0];

cp.reduce.async.bulk.tensor.2d.global.shared::cta.and.bulk_group.L2::cache_hint
 [tensorMap1, {tc0, tc1}], [sMem1], policy;

cp.reduce.async.bulk.tensor.3d.global.shared::cta.xor.im2col.bulk_group
 [tensorMap2, {tc0, tc1, tc2}], [sMem2];

cp.reduce.async.bulk.tensor.global.shared::cta.bulk_group.2d.tile.min.override::global_address
 [tensorMap3, gAddrToOverride1, {tc0, tc1}], [sMem3];

cp.reduce.async.bulk.tensor.3d.global.shared::cta.or.im2col_no_offs::w.bulk_group
 [tensorMap5, {tc0, tc1, tc2}], [sMem5];
```

##### 9.7.10.28.5.5. Data Movement and Conversion Instructions: cp.async.bulk.prefetch.tensor

`cp.async.bulk.prefetch.tensor`：提示系统异步预取 tensor 数据到 cache。

**用法**

```
cp.async.bulk.prefetch.tensor.dim.L2.src{.load_mode}{.level::cache_hint}{.override::global_address}{.override_attribute}
 [tensorMap{, gAddrToOverride}{, attributeOverrideInfo}, tensorCoords]
 {, im2colInfo } {, cache_policy}

cp.async.bulk.prefetch.tensor.dim.L2.src{.load_mode}{.level::eviction_priority}{.override::global_address}{.override_attribute}
 [tensorMap{, gAddrToOverride}{, attributeOverrideInfo}, tensorCoords]
 {, im2colInfo }

.src = { .global }
.dim = { .1d, .2d, .3d, .4d, .5d }
.load_mode = { .tile, .tile::gather4, .im2col, .im2col::w, .im2col::w::128 }
.level::cache_hint = { .L2::cache_hint }
.level::eviction_priority = { .L2::evict_last }
.override_attribute = { .override::global_dim, .override::global_dim_stride }
```

**指令描述**

非阻塞指令，可能发起从 `.src` 状态空间 tensor 数据到 L2 cache 的异步预取。

`tensorMap` 是 opaque tensor-map 的通用地址，位于 `.param`/`.const`/`.global`，指定 tensor copy 属性；在 tensormap proxy 中访问。

`.dim` 指定维度；`tensorCoords` 是 `.s32` 向量，指定预取的起始坐标，格式取决于 `.load_mode`：

![prefetch tensorCoords 格式](../../all_in_one/9.5/images/ch09/table-9.7.10.28.5-prefetch-coords.png)

`.load_mode` 默认 `.tile`；`.tile::gather4` 获取 2D 源 tensor 的四行到 L2；`.im2col`/`.im2col::*` 把某些维度展开为一维列，tensor 至少 3 维。`im2colInfo` 只能在 `.im2col`/`.im2col::w`/`.im2col::w::128` 时指定：

![prefetch tensor im2colInfo 格式](../../all_in_one/9.5/images/ch09/table-9.7.10.28.5-prefetch-im2col.png)

`.override::*` 支持属性覆盖，见 28.5.2。`cache_policy` 需要 `.level::cache_hint`；只是性能提示。`.level::eviction_priority` 指定预取 cache line 的 eviction priority。该指令视为 weak 内存操作。

**PTX ISA 注意事项**

PTX ISA 8.0 引入；`.tile::gather4`、`.im2col::w`/`.im2col::w::128` 在 8.6 引入；`.level::eviction_priority`、`.override::*` 在 9.4 引入。

**目标 ISA 注意事项**

要求 `sm_90` 或更高；`.tile::gather4`、`.im2col::w`/`.im2col::w::128` 支持 `sm_100a`/`sm_101a`（9.0 起更名 `sm_110a`）及 8.8 起同 family 的 `sm_100f`/`sm_101f`/`sm_110f`；`.level::eviction_priority`、`.override::*` 支持同 family 的 `sm_107f` 或更高。

**例子**

```
cp.async.bulk.prefetch.tensor.1d.L2.global.tile [tensorMap0, {tc0}];

@p cp.async.bulk.prefetch.tensor.2d.L2.global [tensorMap1, {tc0, tc1}];

@p cp.async.bulk.prefetch.tensor.5d.L2.global.im2col
 [tensorMap2, {tc0, tc1, tc2, tc3, tc4}], {i2cOffW, i2cOffH, i2cOffD};

cp.async.bulk.prefetch.tensor.2d.L2.global.tile::gather4 [tensorMap5, {col_idx, row_idx0, row_idx1, row_idx2, row_idx3}];

cp.async.bulk.prefetch.tensor.4d.L2.global.im2col::w::128
 [tensorMap4, {t0, t1, t2, t3}], {im2colwHalo, im2colOff};
```

#### 9.7.10.28.6. Data Movement and Conversion Instructions: Bulk and Tensor copy completion instructions

##### 9.7.10.28.6.1. Data Movement and Conversion Instructions: cp.async.bulk.commit_group

`cp.async.bulk.commit_group`：把此前发起但未提交的 `cp.async.bulk` 提交到一个 cp.async.bulk-group。

**用法**

```
cp.async.bulk.commit_group;
```

**指令描述**

创建新的 per-thread bulk async-group，把执行线程此前发起、使用 bulk_group 完成机制、且尚未提交到任何 bulk async-group 的以下指令批量放入新组：

- `cp{.reduce}.async.bulk{.prefetch}{.tensor}`
- `applypriority.async.bulk{.tensor}`

如果没有未提交的这类指令，则得到空 bulk async-group。执行线程可以用 `cp.async.bulk.wait_group` 等待组内所有操作完成。同一 bulk async-group 内任意两个操作之间没有内存顺序保证。

**PTX ISA 注意事项**

PTX ISA 8.0 引入。

**目标 ISA 注意事项**

要求 `sm_90` 或更高。

**例子**

```
cp.async.bulk.commit_group;
```

##### 9.7.10.28.6.2. Data Movement and Conversion Instructions: cp.async.bulk.wait_group

`cp.async.bulk.wait_group`：等待 bulk async-group 完成。

**用法**

```
cp.async.bulk.wait_group{.read} N;
cp.async.bulk.wait_group.sync_restrict::proxy::async N;
```

**指令描述**

使执行线程等待，直到最近的 bulk async-group 中只有 N 个或更少未完成，且此前提交的所有 bulk async-group 都完成。例如 N 为 0 时等待所有先前 bulk async-group 完成；`N` 是整数常量。

默认等待指定 bulk async-group 中所有 bulk 异步操作完成。bulk 异步操作包括：

- 可选地从 tensormap 读取；
- 从源位置读取；
- 写入各自目标位置；
- 写操作对执行线程可见。

可选 `.read` 表示只等待以下步骤完成：

- 从 tensormap 读取；
- 从源位置读取。

`sync_restrict::proxy::async` 只把 async-proxy 的 global/shared 内存访问排在后续 async-proxy 访问之前，不排在后续 generic-proxy 访问之前。

**PTX ISA 注意事项**

PTX ISA 8.0 引入；`sync_restrict::proxy::async` 在 9.5 引入。

**目标 ISA 注意事项**

- 要求 `sm_90` 或更高；
- `sync_restrict::proxy::async` 要求 `sm_100` 或更高。

**例子**

```
cp.async.bulk.wait_group.read 0;
cp.async.bulk.wait_group 2;
cp.async.bulk.wait_group.sync_restrict::proxy::async 3;
```

#### 9.7.10.29. Data Movement and Conversion Instructions: tensormap.replace

`tensormap.replace`：修改 tensor-map 对象的字段。

**用法**

```
tensormap.replace.mode.field1{.ss}.b1024.type [addr], new_val;
tensormap.replace.mode.field2{.ss}.b1024.type [addr], ord, new_val;
tensormap.replace.mode.field3{.ss}.b1024.type [addr], new_val;
tensormap.replace.mode.field4{.alloc_class}{.ss}.b1024.type [addr], new_val;
tensormap.replace.mode.alloc_class{.ss}.b1024 [addr];

.mode = { .tile }
.field1 = { .rank }
.field2 = { .box_dim, .global_dim, .global_stride, .element_stride }
.field3 = { .elemtype, .interleave_layout, .swizzle_mode, .swizzle_atomicity, .fill_mode }
.field4 = { .global_address }
.alloc_class = { .alloc_small, .alloc_large, .alloc_same }
.ss = { .global, .shared::cta }
.type = { .b32, .b64 }
```

**指令描述**

把 `addr` 处 tensor-map 对象中 `.field` 指定的字段替换为 `new_val`。`.mode` 指定 tensor-map 对象的模式；`.b1024` 表示对象大小为 1024 bit。

`new_val` 类型为 `.type`：`.field` 为 `.global_address`/`.global_stride` 时必须 `.b64`，否则必须 `.b32`。

立即整数 `ord` 指定要替换的字段在 tensor rank 上的序号，合法值 `[0..4]`。

`.rank` 字段的 `new_val` 必须是期望 tensor rank 减 1，因为该字段从 0 开始编号。

`.field3` 时 `new_val` 必须是立即数，表 36 给出 `new_val` 到各字段的映射：

![表 36：tensormap.replace 的 new_val 取值](../../all_in_one/9.5/images/ch09/table-9.7.10.29-tensormap-new-val.png)

注意：`.elemtype` 的取值不对应驱动 API 中 `CUtensorMapDataType` 枚举值。

`.alloc_class` 可以随 `.global_address` 字段指定，也可以不指定字段单独指定，表示底层 tensor 分配大小为 small、large 或 unchanged：

![tensormap 分配类](../../all_in_one/9.5/images/ch09/table-9.7.10.29-alloc-class.png)

字段为 `.global_address` 且未指定 `.alloc_class` 时，descriptor 的 Tensor Allocation Size 设为 Small。细节见 CUDA Programming Guide。

未指定状态空间时使用通用寻址；`addr` 不在 global 或 `.shared::cta` 窗口内时行为未定义。

`tensormap.replace` 在内存一致性模型中视为对整个 1024-bit opaque tensor-map 对象的 weak 内存操作。

**PTX ISA 注意事项**

PTX ISA 8.3 引入；`.swizzle_atomicity` 在 8.6 引入；`.elemtype` 值 13–15 从 8.7 起支持；`.swizzle_mode` 值 4 从 8.8 起支持；`.alloc_class` 在 9.5 引入。

**目标 ISA 注意事项**

支持 `sm_90a`、`sm_100a`、`sm_101a`（9.0 起更名 `sm_110a`）、`sm_120a`，以及 8.8 起同 family 的 `sm_100f`/`sm_101f`/`sm_120f`/`sm_110f`；`.swizzle_atomicity`、`.elemtype` 13–15 支持上述架构；`.swizzle_mode` 4 支持 `sm_103a`/`sm_107a`；`.alloc_class` 支持 `sm_90a` 及同 family 的 `sm_100f`/`sm_110f`/`sm_120f`。

**例子**

```
tensormap.replace.tile.global_address.shared::cta.b1024.b64 [sMem], new_val;
```

#### 9.7.10.30. Data Movement and Conversion Instructions: tensormap.query.alloc_class_large

`tensormap.query.alloc_class_large`：查询 tensor 分配类是否为 large。

**用法**

```
tensormap.query.alloc_class_large{.ss}.b1024 p, [addr];

.ss = { .global, .shared::cta, .const, .param{::entry} }
```

**指令描述**

查询 `addr` 处 tensor-map 对象的 allocation class 是否已设为 large（见 `tensormap.replace`）。只有 allocation class 为 large 时，谓词 `p` 才为 True。

未指定状态空间时使用通用寻址；`addr` 不在 global、`.shared::cta`、`.const` 或 `.param{::entry}` 窗口内时行为未定义。`.param` 未指定子限定符时默认 `::entry`。`.b1024` 表示 tensor-map 对象大小为 1024 bit。

**PTX ISA 注意事项**

PTX ISA 9.5 引入。

**目标 ISA 注意事项**

支持 `sm_90a` 及同 family 的 `sm_100f`/`sm_110f`/`sm_120f` 或更高。

**例子**

```
tensormap.query.alloc_class_large.shared::cta.b1024 p, [addr];
```

#### 9.7.10.31. Data Movement and Conversion Instructions: spcompress

`spcompress`：把 dense 向量压缩为 structured sparse 向量。

**用法**

```
spcompress.elemsize.idxsize.spfactor.num mdata, cdata, data, spdesc;

.elemsize = { .b8, .b16 }
.idxsize = { .b2, .b4 }
.spfactor = { .sp::2:4 }
.num = { .x1, .x2, .x4, .x8, .x16, .x32, .x64 }
```

**指令描述**

从 dense 向量 `data` 复制元素，形成 structured sparse 压缩向量 `cdata`，并把元数据写入向量操作数 `mdata`。

压缩因子由 `.spfactor` 指定，唯一允许值是 `.sp::2:4`，即对 dense 输入做 2:4 压缩：每 4 个元素中选 2 个复制到 `cdata`，`mdata` 保存每组 4 个中被选 2 个的索引。选择标准由 sparsity descriptor `spdesc` 中的字段指定。

`.elemsize` 指定输入元素位数；具体数据类型由 `spdesc` 字段指定。`.idxsize` 指定每个被选元素的元数据索引大小；2:4 压缩下只能是 `.b2` 或 `.b4`。

`.num` 表示操作重复因子。`data`、`cdata`、`mdata` 是花括号包围的、由一个或多个 32-bit 寄存器组成的向量表达式。这些向量操作数之间任何寄存器重叠或复用都会导致未定义行为。`data`、`cdata` 的向量大小取决于 `.num`；`mdata` 的向量大小取决于 `.num`、`.idxsize`、`.elemsize`。例如 `.x1` 时 `data` 必须含 2 个 `.b32` 寄存器，`cdata`、`mdata` 各 1 个 `.b32`；`.x64` 时 `data` 为 128 个 `.b32`，`cdata` 为 64 个 `.b32`。各操作数期望大小见表 37。

所有操作数的向量总大小不能超过 253：`vecSize(data) + vecSize(cdata) + vecSize(mdata) <= 253`。

表 37 给出各操作数的期望向量大小：

![表 37：spcompress 操作数向量大小](../../all_in_one/9.5/images/ch09/table-9.7.10.31-spcompress-sizes.png)

32-bit 寄存器 `spdesc` 是指令描述符，编码 `data` 元素的数据类型，以及每组 4 个元素中选择 2 个的操作。表 38 给出 `spdesc` 的布局：

![表 38：spcompress 指令描述符格式](../../all_in_one/9.5/images/ch09/table-9.7.10.31-spcompress-descriptor.png)

图 43 给出一个简单 `spcompress` 指令的示意：

![图 43：spcompress 指令示意](../../all_in_one/9.5/images/ch09/spcompress-example.png)

**注意事项**

操作中 `-0.0 < +0.0`。元数据小于 32-bit 时，零扩展到 32-bit `mdata` 操作数。一组 4 个元素中可能有三个或更多元素满足比较操作，或两个或更多元素并列为第二大/第二小；此时哪些值的索引出现在输出中由实现决定。输入中的 NaN 总会产生索引；例如一组 4 个中有 2 个 NaN，会输出这两个 NaN 的索引；有 3 个或更多 NaN 时输出两个 NaN，具体是哪两个由实现决定。

**PTX ISA 注意事项**

PTX ISA 9.4 引入。

**目标 ISA 注意事项**

支持 `sm_107a`。

**例子**

```
.reg .b32 mdata_<2>, cdata_<4>, data_<8>, spdesc;
mov.b32 spdesc, 0x5; // MAXABS op, .s8 datatype
spcompress.b8.b2.sp::2:4.x4 {mdata_0},
 {cdata_0, cdata_1, cdata_2, cdata_3},
 {data_0, data_1, data_2, data_3, data_4, data_5, data_6, data_7},
 spdesc;
```

#### 9.7.10.32. Data Movement and Conversion Instructions: spdecompress

`spdecompress`：把 structured sparse 向量解压为 dense 向量。

**用法**

```
spdecompress.elemsize.idxsize.spfactor.num data, mdata, cdata;

.elemsize = { .b8, .b16 }
.idxsize = { .b2, .b4 }
.spfactor = { .sp::1:2, .sp::1:4, .sp::1:8, .sp::1:16,
 .sp::2:4, .sp::2:8, .sp::2:16,
 .sp::4:8, .sp::4:16 }
.num = { .x1, .x2, .x4, .x8, .x16, .x32, .x64 }
```

**指令描述**

从 structured sparse 压缩向量 `cdata` 复制元素，形成 dense 向量 `data`。`cdata` 对应的元数据由 `mdata` 给出。

解压因子由 `.spfactor` 指定，形式为 `.sp::num_src:num_target`，表示每 `num_src` 个元素解压为 `num_target` 个元素；`num_src` 必须严格小于 `num_target`。

`spdecompress` 从 `cdata` 的 `num_src` 元素序列中复制每个元素，转换为 `data` 中 `num_target` 元素序列。每个源元素的目标索引由 `mdata` 给出；如果没有源元素复制到某个目标位置，该位置置零；输出中所有空/未填充 bit 也置零。

`.num` 表示重复因子；`.idxsize` 指定每个元素目标索引的大小；`.elemsize` 指定 `num_src`/`num_target` 序列中每个元素的位数。

`mdata`、`cdata`、`data` 是花括号包围的、由一个或多个 `.b32` 寄存器组成的向量表达式。操作数之间任何寄存器重叠或复用都会导致未定义行为。向量大小取决于限定符，期望大小见表 39：

![表 39：spdecompress 操作数向量大小](../../all_in_one/9.5/images/ch09/table-9.7.10.32-spdecompress-sizes.png)

有效 `spdecompress` 必须满足：

- `.num` 单次迭代对应的输入跨度必须能放进单个 `.b32` 寄存器：`num_src * .elemsize <= 32`；
- `.idxsize` 必须足以索引 `num_target` 个元素：如 `.b2` 时 `num_target <= 4`；
- `data` 操作数至少 1 个：`num_target * .elemsize * .num >= 32`；
- `data` 操作数最多 128 个：`num_target * .elemsize * .num <= 4096`；
- 所有操作数向量总大小不超过 253：`vecSize(mdata) + vecSize(cdata) + vecSize(data) <= 253`。

图 44 给出一个简单 `spdecompress` 指令的示意：

![图 44：spdecompress 指令示意](../../all_in_one/9.5/images/ch09/spdecompress-example.png)

**语义**

```
for N in .num:
 for S in num_source:
 data[mdata[N][S]] = cdata[N][S];
```

**注意事项**

如果 `mdata` 中的元数据索引大于解压因子得到的 `num_target`，行为由实现决定。

**PTX ISA 注意事项**

PTX ISA 9.4 引入。

**目标 ISA 注意事项**

支持 `sm_107a`。

**例子**

```
.reg .b32 mdata_<4>, cdata_<32>, data_<32>;

spdecompress.b8.b2.sp::2:4.x32 {data_0, data_1, data_2, data_3, data_4, data_5, data_6, data_7, data_8,
 data_9, data_10, data_11, data_12, data_13, data_14, data_15, data_16,
 data_17, data_18, data_19, data_20, data_21, data_22, data_23, data_24, data_25,
 data_26, data_27, data_28, data_29, data_30, data_31},
 {mdata_0, mdata_1, mdata_2, mdata_3},
 {cdata_0, cdata_1, cdata_2, cdata_3, cdata_4, cdata_5, cdata_6, cdata_7,
 cdata_8, cdata_9, cdata_10, cdata_11, cdata_12, cdata_13, cdata_14, cdata_15};
```

## 9.7.11. Fabric Instructions

基于指针地址的内存操作遇到 NVLink 故障时，对应用是致命的。CUDA Compute Fabric Transport（CUDA CFT）编程模型引入 fabric 操作，把故障直接报告给应用，使应用能在 NVLink 故障下保持韧性。如何处理这些故障完全由应用决定，例如中止或干净地终止进程，或对瞬时故障重试。host 侧编程模型见 CUDA Driver API 的 Logical Endpoint 一节。

### 9.7.11.1. CFT Handles

CUDA Fabric Transport Handle 由两个对象组成：

- `leId`：logical endpoint identifier，32-bit 无符号整数，引用一个逻辑端点；
- `off`：resource offset，64-bit 无符号整数，引用逻辑端点内的某个资源。

### 9.7.11.2. CFT Handles Overview

所有 fabric 操作：

- 可能失败并报告状态，指出成功或潜在失败，使应用可以响应；
- 是异步操作，可在后台推进；
- 通过 fabric-proxy 执行部分 CFT Handle 资源访问。

大多数 fabric 操作会执行多次访问：通过 fabric-proxy 访问 CFT Handle 资源，以及通过多个不同代理执行多次基于指针的访问。

#### 9.7.11.2.1. Fabric Proxy

fabric 操作对 CFT Handle 资源的访问通过 fabric-proxy 执行。fabric-proxy 与 generic-proxy 之间可以使用 cross-proxy fence。

### 9.7.11.3. Life of a Fabric Operation

handle 的生命周期在 host 侧开始和结束：host 侧检测系统是否支持 fabric 操作，创建逻辑端点，把资源绑定到逻辑端点，并与 NVLink 域中的其他 GPU 共享。要启用远程源访问，应查询逻辑端点是否 ready。fabric 操作的生命周期在 device 侧开始和结束；本节只介绍 PTX device 侧编程模型，端到端模型见 CUDA Driver API 的 Logical Endpoint 一节。

fabric 操作生命周期包括：

1. 线程发起一个或多个由 `mbarrier.layout::v1` 跟踪的 fabric 操作；
2. 每个线程在关联的 mbarrier phase 完成之前提交这些操作；
3. 线程在 mbarrier phase 上 arrive-on 并 expect-tx，确保 phase 在 fabric 操作完成后推进；
4. 线程等待 mbarrier phase 完成；
5. 线程检查 predicate report 是否有错误并处理；状态报告可能包含更多错误信息。

#### 9.7.11.3.1. Issue a Fabric Operation

线程通过执行以下 fabric 指令发起操作：

- `fabric.try_get`：从 CFT Handle 读取；
- `fabric.try_put`：写入 CFT Handle；
- `fabric.try_red`：对 CFT Handle 做 reduction；
- `fabric.try_pullred`：从 CFT Handle 做 pull-reduction（等价于 `multimem.ld_reduce`）；
- `fabric.try_get.async.tensor`：从 CFT Handle 异步读取 tensor 数据；
- `fabric.try_put.async.tensor`：向 CFT Handle 异步写入 tensor 数据；
- `fabric.try_red.async.tensor`：向 CFT Handle 异步 reduction tensor 数据；
- `fabric.try_atom`：对 CFT Handle 做异步原子操作。

#### 9.7.11.3.2. Submit and then arrive at mbarrier

任何线程要通过 mbarrier 观察 fabric 操作完成，发起线程必须在跟踪这些操作的 barrier phase 推进之前提交它们，否则行为未定义。对同一个 barrier 跟踪的多个不同类型 fabric 操作，可以只发一次 arrive expect_tx。

#### 9.7.11.3.3. Wait for completion

已提交的 fabric 操作保证最终完成；线程可以阻塞在 mbarrier 上观察完成和 report 状态。

#### 9.7.11.3.4. Inspect status and handle errors

单个 `fabric.try_put` 可能发出很多请求，每个请求可能因不同原因失败。失败在 mbarrier 对象上报告。多个不同 fabric 操作也可能由同一 mbarrier 跟踪，并以不同原因失败。

通知程序完成的 `mbarrier.try_wait.phase_type::primary` 操作会在有错误时设置 report predicate；opaque report 值可能含更多信息，见 fabric reporting mechanism。应用随后可根据错误严重程度决定处理方式。

### 9.7.11.4. Completion mechanisms of fabric operations

fabric 操作的完成可由 `layout::v1` 类型的 mbarrier 对象跟踪。观察到 fabric 操作完成，会为该操作执行的所有内存访问和 CFT Handle 资源访问提供顺序，无论是否报告错误。

除了跟踪整个操作完成，部分操作效果（如等待 shared memory 读完成、等待计数器值变化）也可以独立跟踪。

#### 9.7.11.4.1. Fabric Reporting Mechanism

由 mbarrier 跟踪的 fabric 操作使用 `report::fabric` 报告机制：

- 操作成功时，payload report（mbarrier 对象内容）不修改，即 report predicate 和 report value 都不变；
- 操作失败时，mbarrier report predicate 置位，opaque report value 可能含更多信息，可通过 `cudaFabricOpErrorStatusGet`/`Count` API 解码。

把指定 `report::fabric` 的 fabric 操作与指定其他 reporting mechanism 的操作混用，行为未定义。

#### 9.7.11.4.2. Fabric-read completion mechanism

所有从 shared memory 读数据的 fabric 操作都支持跟踪读完成。应用可以在整个操作完成前复用被读的 shared memory。这是部分完成机制，不跟踪整个异步操作完成。

注意 `fabric.try_get` 不读 shared memory（它写 shared memory），因此该完成机制不为 `try_get` 提供顺序。

#### 9.7.11.4.3. Counted completion mechanism

fabric 操作支持用 global memory counter 跟踪 `try_put`/`try_red` 的目标数据访问完成，使程序可以通过观察 counter 更新等待数据修改。多个 fabric 操作可以并发共享同一 counter；并发操作之间没有顺序，程序必须等待 counter 达到最终值。

该机制每访问一个字节就把 counter 加 1。counter 更新的粒度未指定，可能每字节一次、操作结束时一次，或介于两者之间。8B 宽的 counter 必须 256B 对齐，counter 增量是 system 作用域原子操作。counter 与数据重叠时行为未定义。逻辑端点不支持 counted completion 时行为未定义。

这是部分完成机制，程序可以用它等待目标数据访问。对带 counted completion 的 `.multimem` fabric 操作，counter 只跟踪其目标 device 上的访问。

### 9.7.11.5. Fabric operations

#### 9.7.11.5.1. Fabric Instructions: fabric.try_get

`fabric.try_get`：从 fabric handle 异步复制。

**用法**

```
fabric.try_get.async.dst.completion_mechanism{.level::cache_hint}.sem.scope.b128 [dst], [srcLeId, srcDataOff], size, [bar] {, cache_policy};

.dst = { .shared::cta }
.completion_mechanism = { .mbarrier::complete_tx::bytes.mbarrier::report::fabric }
.sem = { .relaxed }
.scope = { .sys }
.level::cache_hint = { .L2::cache_hint }
```

**指令描述**

从 fabric handle `[srcLeId, srcDataOff]` 异步复制 `size` 字节到 `[dst]`。`srcLeId` 是 32-bit 无符号逻辑端点标识；`srcDataOff` 是 64-bit 无符号资源基偏移。`srcLeId` 必须是 unicast 逻辑端点。

`size` 是 32-bit 字节数，必须是 16 的倍数；`[dst, dst+size-1]` 必须在目标内存空间内，`[srcDataOff, srcDataOff+size-1]` 必须在逻辑端点资源内。`srcDataOff`、`dst` 必须 16B 对齐。

`.dst` 为 `.shared::cta` 时，`[dst]` 和 `[bar]` 必须位于本地 CTA shared memory；完成机制必须是 `.mbarrier::complete_tx::bytes.mbarrier::report::fabric`。`bar` 必须用 `.layout::v1` 初始化。complete-tx 的 count 等于复制的字节数。发起线程必须在 barrier phase 推进前提交操作。

指令通过 fabric-proxy 读 handle 数据，通过 async-proxy 复制到 `.shared::cta`，通过 generic-proxy 更新 mbarrier。

`cache_policy` 需要 `.level::cache_hint`，只是性能提示。操作完成可以由 CTA 作用域操作等待 barrier 观察；线程必须在 grid 退出前提交 fabric 操作，否则行为未定义。grid 退出会把已提交 fabric 操作的完成排在 stream 中下一任务之前。对源 handle 的访问是 128-bit 宽原子，具有 `.relaxed.sys` 内存序。

**PTX ISA 注意事项**

PTX ISA 9.3 引入；`.level::cache_hint` 在 9.4 引入。

**目标 ISA 注意事项**

要求 `sm_100` 或更高。

**例子**

```
fabric.try_get.async.shared::cta.mbarrier::complete_tx::bytes.mbarrier::report::fabric.relaxed.sys.b128 [dstSmem], [srcLeId, srcLeOff], 0x100, [mbar];

fabric.try_get.async.shared::cta.relaxed.sys.L2::cache_hint.mbarrier::complete_tx::bytes.mbarrier::report::fabric.b128 [dstSmem], [srcLeId, srcLeOff], sizeBytes, [mbar], cachePolicy;
```

#### 9.7.11.5.2. Fabric Instructions: fabric.try_put

`fabric.try_put`：向 fabric handle 异步复制。

**用法**

```
fabric.try_put.async{.multimem}.src.completion_mechanism0{.level::cache_hint}.sem.scope.b128 [dstLeId, dstDataOff], [src], size, [bar] {, cache_policy};

fabric.try_put.async{.multimem}.src.completion_mechanism0{.level::cache_hint}.cp_mask.sem.scope.b128 [dstLeId, dstDataOff], [src], size, [bar], bytemask {, cache_policy};

fabric.try_put.async{.multimem}.src.completion_mechanism1{.level::cache_hint}.sem.scope.b128 [dstLeId, dstDataOff, dstCounterOff], [src], size, [bar] {, cache_policy};

.src = { .shared::cta }
.completion_mechanism0 = { .mbarrier::complete_tx::16B.mbarrier::report::fabric }
.completion_mechanism1 = { .mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes }
.sem = { .relaxed }
.scope = { .sys }
.level::cache_hint = { .L2::cache_hint }
```

**指令描述**

从 `[src]` 异步复制 `size` 字节到 fabric handle `[dstLeId, dstDataOff]`。`dstLeId` 是 unicast 端点；指定 `.multimem` 时必须是 multicast 端点，且发起 device 必须是其成员。`size` 必须是 16 的倍数，地址 16B 对齐。

`.src` 为 `.shared::cta` 时，`[src]` 和 `[bar]` 位于本地 CTA shared memory。`bar` 必须 `.layout::v1` 初始化。complete-tx 使用 `.complete_tx::16B`，count 等于复制字节数除以 16（每 16 字节加 1），与 `try_get` 使用字节数不同。

`.counted::bytes` 时，`dstLeId` 必须支持 counted completion，`dstCounterOff` 必须 256B 对齐，counter 为 8 字节；该形式不能与 `.cp_mask` 同用。

`.cp_mask` 需要 16-bit `bytemask`，选择每个 16B 块中要写的字节。

指令通过 fabric-proxy 访问 handle 数据/counter，通过 async-proxy 读源 shared memory，通过 generic-proxy 更新 mbarrier。`cache_policy` 只是性能提示。操作具有 `.relaxed.sys` 内存序。

**PTX ISA 注意事项**

PTX ISA 9.3 引入；`.level::cache_hint` 在 9.4 引入。

**目标 ISA 注意事项**

要求 `sm_100` 或更高。

**例子**

```
fabric.try_put.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.b128 [dstLeId, dstLeOffData], [srcSmem], 0x100, [mbar];

fabric.try_put.async.counted::bytes.shared::cta.L2::cache_hint.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.b128 [dstLeId, dstLeOffData, dstLeOffCntr], [srcSmem], size, [mbar], cachePolicy;
```

#### 9.7.11.5.3. Fabric Instructions: fabric.try_red

`fabric.try_red`：向 fabric handle 异步复制并 reduction。

**用法**

```
fabric.try_red.async{.multimem}.src.completion_mechanism0{.level::cache_hint}.sem.scope.redOpBit.typeBit [dstLeId, dstDataOff], [src], size, [bar] {, cache_policy};

fabric.try_red.async{.multimem}.src.completion_mechanism0{.level::cache_hint}.sem.scope.redOpMinMax.typeMinMax [dstLeId, dstDataOff], [src], size, [bar] {, cache_policy};

fabric.try_red.async{.multimem}.src.completion_mechanism0{.level::cache_hint}.sem.scope.redOpArith.typeArith [dstLeId, dstDataOff], [src], size, [bar] {, cache_policy};

fabric.try_red.async{.multimem}.src.completion_mechanism1{.level::cache_hint}.sem.scope.redOpAdd.typeAdd [dstLeId, dstDataOff, dstCounterOff], [src], size, [bar] {, cache_policy};

.src = { .shared::cta }
.completion_mechanism0 = { .mbarrier::complete_tx::16B.mbarrier::report::fabric }
.completion_mechanism1 = { .mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes }
.sem = { .relaxed }
.scope = { .sys }
.redOpBit = { .and, .xor, .or }
.typeBit = { .b32, .b64 }
.redOpMinMax = { .min, .max }
.typeMinMax = { .u32, .s32, .u64, .s64, .f16, .bf16 }
.redOpArith = { .add }
.typeArith = { .u32, .u64, .f16, .bf16, .f32, .f64 }
.redOpAdd = { .add }
.typeAdd = { .u32, .u64, .f16, .bf16, .f32, .f64 }
```

**指令描述**

从 `[src]` 异步复制 `size` 字节到 `[dstLeId, dstDataOff]`，做元素级 reduction。`dstLeId` 为 unicast；`.multimem` 时为 multicast 且发起 device 必须是成员。`size` 必须是 16 的倍数，地址 16B 对齐。

目标数组每个元素与源对应元素按 `.redOp*` reduction，类型由匹配的 `.type*` 指定。`.src` 为 `.shared::cta` 时源和 barrier 位于本地 CTA shared memory。

`bar` 必须 `.layout::v1` 初始化。完整完成使用 `.mbarrier::complete_tx::16B`，count 为字节数除以 16。`.counted::bytes` 时要求端点支持 counted completion，`dstCounterOff` 256B 对齐，counter 8B，且不能与数据范围重叠。

其余访问路径、cache_policy、`.relaxed.sys` 语义与 `fabric.try_put` 相同。

**PTX ISA 注意事项**

PTX ISA 9.3 引入；`.level::cache_hint` 在 9.4 引入。

**目标 ISA 注意事项**

要求 `sm_100` 或更高。

**例子**

```
fabric.try_red.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.add.u32 [dstLeId, dstLeOffData], [srcSmem], size, [mbar];

fabric.try_red.async.counted::bytes.shared::cta.L2::cache_hint.mbarrier::complete_tx::16B.mbarrier::report::fabric.add.u32 [dstLeId, dstLeOffData, dstLeOffCntr], [srcSmem], size, [mbar], cache_policy;
```

#### 9.7.11.5.4. Fabric Instructions: fabric.try_pullred

`fabric.try_pullred`：从 fabric handle 异步复制并 pull-reduction。

**用法**

```
fabric.try_pullred.async.multimem.dst.completion_mechanism.sem.scope.redOpBit.typeBit.sync [dst], [srcLeId, srcDataOff], size, [bar], imm-membermask;

fabric.try_pullred.async.multimem.dst.completion_mechanism.sem.scope.redOpMinMax.typeMinMax.sync [dst], [srcLeId, srcDataOff], size, [bar], imm-membermask;

fabric.try_pullred.async.multimem.dst.completion_mechanism.sem.scope.redOpAdd.typeAdd.sync [dst], [srcLeId, srcDataOff], size, [bar], imm-membermask;

.dst = { .shared::cta }
.completion_mechanism = { .mbarrier::complete_tx::bytes.mbarrier::report::fabric }
.sem = { .relaxed }
.scope = { .sys }
.redOpBit = { .and, .xor, .or }
.typeBit = { .b32, .b64 }
.redOpMinMax = { .min, .max }
.typeMinMax = { .u32, .s32, .u64, .s64, .bf16, .f16, .e4m3, .e5m2 }
.redOpAdd = { .add }
.typeAdd = { .u32, .u64, .f16, .bf16, .f32 }
```

**指令描述**

从 multicast fabric handle `[srcLeId, srcDataOff]` 指向的多个资源异步加载 `size` 字节，对每次加载的数据做元素级 reduction，结果存到 `[dst, dst+size-1]`。`srcLeId` 必须是支持 pull-reduction 的 multicast 端点，发起 device 必须是成员。

`size` 是 warp 所有线程合计复制的字节数，必须是 16 的倍数。`dst`、`srcDataOff` 必须 16B 对齐。

`.dst` 为 `.shared::cta` 时，`[dst]`、`[bar]` 位于本地 CTA shared memory。`bar` 必须 `.layout::v1` 初始化；complete-tx 的 count 等于复制字节数。

`.sync` 表示发起线程等待 warp 内所有 lane 以相同操作数执行该指令。`imm-membermask` 必须是 `0xFFFFFFFF`，即 warp 所有线程都必须在场。等待期间某 lane 以不同操作数执行，或 warp 中任一线程已退出，行为未定义。

**PTX ISA 注意事项**

PTX ISA 9.3 引入。

**目标 ISA 注意事项**

要求 `sm_100` 或更高。`.add.acc::f16`/`.add.acc::f32`，以及 `.e4m3`/`.e5m2` 上的 `.min`/`.max`，支持 `sm_120a`/`sm_121a` 及同 family 的 `sm_100f`/`sm_110f` 或更高。

**例子**

```
fabric.try_pullred.async.multimem.mbarrier::complete_tx::bytes.mbarrier::report::fabric.shared::cta.f32.add.sync.relaxed.sys [dst], [leId, offset], size, [mbar], 0xFFFFFFFF;
```

#### 9.7.11.5.5. Fabric Instructions: fabric.submit

`fabric.submit`：提交当前线程此前发起的 fabric 操作。

**用法**

```
fabric.submit{.submitop};
fabric.submit.commit_group;

.submitop = { .op_restrict::fetching }
```

**指令描述**

提交当前线程此前发起的 fabric 操作。任何线程要通过 mbarrier 观察完成，发起线程必须在 barrier phase 推进前提交，否则行为未定义。

`.op_restrict::fetching` 时只提交当前线程此前的 `fabric.try_get`/`fabric.try_pullred`；否则提交所有此前 fabric 操作。

`fabric.submit.commit_group` 开始新的 fabric submit group，跟踪此前所有 fabric 操作的提交。程序需要创建 submit group，才能用 `fabric.wait.sync_restrict::read` 在到达 mbarrier 前等待，否则行为未定义。这些操作对已提交的 fabric 操作没有影响。

**PTX ISA 注意事项**

PTX ISA 9.3 引入；`fabric.submit.commit_group` 在 9.5 引入。

**目标 ISA 注意事项**

要求 `sm_100` 或更高。

**例子**

```
fabric.submit.op_restrict::fetching;
fabric.submit;
fabric.submit.commit_group;
fabric.wait.sync_restrict::read 0;
```

#### 9.7.11.5.6. Fabric Instructions: fabric.wait

`fabric.wait`：等待已提交 fabric 操作对本地 shared memory 的读完成。

**用法**

```
fabric.wait.sync_restrict::read N;

fabric.wait.sync_restrict::reads; // 已弃用
```

**指令描述**

`fabric.wait.sync_restrict::read` 使执行线程等待，直到最近的 fabric submit group 中只有 N 个或更少未完成，且此前提交的所有 group 都完成。例如 N 为 0 时等待所有 group 完成。

`fabric.submit.commit_group` 创建 submit group。等待 group 允许在该组 fabric 操作完成前覆盖它们读取的本地 `.shared::cta` 内存。

`fabric.wait.sync_restrict::reads` 在 9.5 弃用，改用 `fabric.wait.sync_restrict::read N` 配合 `fabric.submit.commit_group`；它没有实际效果，也不等待 submit group。

**PTX ISA 注意事项**

PTX ISA 9.3 引入；`.sync_restrict::read` 在 9.5 引入；`.sync_restrict::reads` 在 9.5 弃用。

**目标 ISA 注意事项**

要求 `sm_100` 或更高。

**例子**

```
fabric.try_put.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.b128 [dstLeId, dstLeOffData0], [buf0], 0x100, [mbar];
fabric.submit.commit_group;
fabric.try_put.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.b128 [dstLeId, dstLeOffData1], [buf1], 0x100, [mbar];
fabric.submit.commit_group;

// 等待到只剩最近一个 group 未完成
fabric.wait.sync_restrict::read 1;
st.shared.b32 [buf0], val;
fence.proxy.async.shared::cta;
fabric.try_put.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.b128 [dstLeId, dstLeOffData0], [buf0], 0x100, [mbar];
fabric.submit.commit_group;

fabric.wait.sync_restrict::read 0;
```

#### 9.7.11.5.7. Fabric Instructions: fabric.try_get.async.tensor

`fabric.try_get.async.tensor`：从 fabric handle 异步复制 tensor 数据。

**用法**

```
fabric.try_get.async.tensor.dim.dst{.load_mode}.completion_mechanism
 {.level::cache_hint}.override::global_address{.override_attribute}
 .sem.sco.b128
 [dstMem], [tensorMap, tensorMapLeId, tensorMapOff
 {, attributeOverrideInfo}, tensorCoords], [mbar] {, cache_policy};

.dim = { .1d, .2d, .3d, .4d, .5d };
.dst = { .shared::cta };
.load_mode = { .tile };
.completion_mechanism = { .mbarrier::complete_tx::bytes.mbarrier::report::fabric };
.sem.sco = { .relaxed.sys };
.override_attribute = { .override::global_dim, .override::global_dim_stride };
```

**指令描述**

从 fabric handle `[tensorMapLeId, tensorMapOff]` 的 tensor 异步复制到 `[dstMem]`。`tensorMapLeId` 必须是 unicast 端点，`tensorMapOff` 和 `dstMem` 必须 16B 对齐。

复制字节数由 tensorMap 计算，必须是 16 的倍数。`.dst` 为 `.shared::cta` 时，目标和 mbar 必须位于本地 CTA shared memory；mbar 必须 `.layout::v1` 初始化，complete-tx count 等于复制字节数。

`tensorMap` 是 opaque tensor-map 的通用地址，位于 `.param`/`.const`/`.global`；通过 tensormap-proxy 访问。指令通过 fabric-proxy 读 handle 数据，通过 tensormap-proxy 读 tensorMap，通过 async-proxy 复制到 shared memory，通过 generic-proxy 更新 mbarrier。

`.override::*` 支持属性覆盖，见 28.5.2。`cache_policy` 只是性能提示。操作具有 `.relaxed.sys` 内存序；目标 shared memory 访问是 weak 内存序。

**PTX ISA 注意事项**

PTX ISA 9.4 引入。

**目标 ISA 注意事项**

要求同 family 的 `sm_107f` 或更高。

**例子**

```
fabric.try_get.async.tensor.1d.shared::cta.tile.mbarrier::complete_tx::bytes.mbarrier::report::fabric.override::global_address.relaxed.sys.b128 [dstSmem], [tensorDesc, overrideLeId, overrideLeOff, {u}], [mbar];
```

#### 9.7.11.5.8. Fabric Instructions: fabric.try_put.async.tensor

`fabric.try_put.async.tensor`：向 fabric handle 异步复制 tensor 数据。

**用法**

```
fabric.try_put.async.tensor{.multimem}.dim.src{.load_mode}.completion_mechanism0
 {.level::cache_hint}.override::global_address{.override_attribute}
 .sem.sco.b128
 [tensorMap, tensorMapLeId, tensorMapOff
 {, attributeOverrideInfo}, tensorCoords], [src], sizeBytes, [mbar] {, cache_policy};

fabric.try_put.async.tensor{.multimem}.dim.src{.load_mode}.completion_mechanism1
 {.level::cache_hint}.override::global_address{.override_attribute}
 .sem.sco.b128
 [tensorMap, tensorMapLeId, tensorMapOff, counterOff
 {, attributeOverrideInfo}, tensorCoords], [src], sizeBytes, [mbar] {, cache_policy};

.dim = { .1d, .2d, .3d, .4d, .5d };
.src = { .shared::cta };
.load_mode = { .tile };
.completion_mechanism0 = { .mbarrier::complete_tx::16B.mbarrier::report::fabric };
.completion_mechanism1 = { .mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes };
.sem.sco = { .relaxed.sys };
.override_attribute = { .override::global_dim, .override::global_dim_stride };
```

**指令描述**

从 `[src]` 异步复制 `sizeBytes` 到 fabric handle tensor `[tensorMapLeId, tensorMapOff]`。`sizeBytes` 必须是 16 的倍数，且必须与 tensor descriptor 计算出的传输字节数一致；`src`、`tensorMapOff` 必须 16B 对齐。

`.multimem` 时 `tensorMapLeId` 必须是 multicast 端点且发起 device 是成员，复制会在所有成员 device 上执行；否则必须是 unicast。

`.src` 为 `.shared::cta` 时源和 mbar 位于本地 CTA shared memory。mbar 必须 `.layout::v1` 初始化；complete-tx 使用 `.complete_tx::16B`，count 为字节数除以 16。

`.counted::bytes` 时要求端点支持 counted completion，`counterOff` 256B 对齐，counter 8B，不能与 tensorMap 访问重叠。

其余访问路径、`.override::*`、cache_policy、`.relaxed.sys` 语义与 `fabric.try_get.async.tensor` 对应。

**PTX ISA 注意事项**

PTX ISA 9.4 引入。

**目标 ISA 注意事项**

要求同 family 的 `sm_107f` 或更高。

**例子**

```
fabric.try_put.async.tensor.2d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.override::global_address.override::global_dim_stride.relaxed.sys.b128
 [tensorDesc, overrideLeId, overrideLeOff, {overrideSize16_0, overrideSize16_1}, {overrideLowerStrd_0}, overrideUpperStrd, {u, v}], [srcSmem], numBytes, [mbar];
```

#### 9.7.11.5.9. Fabric Instructions: fabric.try_red.async.tensor

`fabric.try_red.async.tensor`：向 fabric handle 异步 reduction tensor 数据。

**用法**

```
fabric.try_red.async.tensor{.multimem}.dim.src{.load_mode}.completion_mechanism0
 {.level::cache_hint}.override::global_address{.override_attribute}
 .sem.sco.redOp
 [tensorMap, tensorMapLeId, tensorMapOff
 {, attributeOverrideInfo}, tensorCoords], [src], sizeBytes, [mbar] {, cache_policy};

fabric.try_red.async.tensor{.multimem}.dim.src{.load_mode}.completion_mechanism1
 {.level::cache_hint}.override::global_address{.override_attribute}
 .sem.sco.redOp
 [tensorMap, tensorMapLeId, tensorMapOff, counterOff
 {, attributeOverrideInfo}, tensorCoords], [src], sizeBytes, [mbar] {, cache_policy};

.dim = { .1d, .2d, .3d, .4d, .5d };
.src = { .shared::cta };
.load_mode = { .tile };
.completion_mechanism0 = { .mbarrier::complete_tx::16B.mbarrier::report::fabric };
.completion_mechanism1 = { .mbarrier::complete_tx::16B.mbarrier::report::fabric.counted::bytes };
.sem.sco = { .relaxed.sys };
.redOp = { .and, .xor, .or, .add, .min, .max };
```

**指令描述**

从 `[src]` 异步复制 `sizeBytes` 到 fabric handle tensor `[tensorMapLeId, tensorMapOff]`，做元素级 reduction。`sizeBytes` 必须是 16 的倍数，地址 16B 对齐。

`.multimem` 时端点为 multicast，reduction 在所有成员 device 上执行；否则为 unicast。目标元素类型由 tensorMap 指定。

`.redOp` 与元素类型的合法组合：

![fabric.try_red.async.tensor 的 redOp/type 组合](../../all_in_one/9.5/images/ch09/table-9.7.11.5.9-red-types.png)

mbar 必须 `.layout::v1` 初始化；complete-tx 使用 `.complete_tx::16B`，count 为字节数除以 16。`.counted::bytes` 要求 counted completion，counterOff 256B 对齐，counter 8B，不能与 tensorMap 访问重叠。

其余访问路径、`.override::*`、cache_policy、`.relaxed.sys` 语义与 `fabric.try_put.async.tensor` 对应。

**PTX ISA 注意事项**

PTX ISA 9.4 引入。

**目标 ISA 注意事项**

要求同 family 的 `sm_107f` 或更高。

**例子**

```
fabric.try_red.async.tensor.2d.shared::cta.tile.mbarrier::complete_tx::16B.mbarrier::report::fabric.override::global_address.override::global_dim_stride.relaxed.sys.max
 [tensorDesc, overrideLeId, overrideLeOff, {overrideSize_0, overrideSize_1}, {overrideLowerStrd_0}, overrideUpperStrd, {u, v}], [srcSmem], numBytes, [mbar];
```

#### 9.7.11.5.10. Fabric Instructions: fabric.try_atom

`fabric.try_atom`：对 fabric handle 做异步原子操作。

**用法**

```
// 位操作
fabric.try_atom.async.src.completion_mechanism{.level::cache_hint}.sem.sco.redOpBit.typeBit
 [dstLeId, dstDataOff], [smem_dst], [smem_src], [mbar] {, cache_policy};

// exchange / compare-and-swap
fabric.try_atom.async.src.completion_mechanism{.level::cache_hint}.sem.sco.redOpExchCas.typeExchCas
 [dstLeId, dstDataOff], [smem_dst], [smem_src], [mbar] {, cache_policy};

// min / max
fabric.try_atom.async.src.completion_mechanism{.level::cache_hint}.sem.sco.redOpMinMax.typeMinMax
 [dstLeId, dstDataOff], [smem_dst], [smem_src], [mbar] {, cache_policy};

// add
fabric.try_atom.async.src.completion_mechanism{.level::cache_hint}.sem.sco.redOpAdd.typeAdd
 [dstLeId, dstDataOff], [smem_dst], [smem_src], [mbar] {, cache_policy};

.src = { .shared::cta };
.completion_mechanism = { .mbarrier::complete_tx::16B.mbarrier::report::fabric };
.sem.sco = { .relaxed.sys };
.redOpBit = { .and, .xor, .or };
.typeBit = { .b32, .b64 };
.redOpExchCas = { .exch, .cas };
.typeExchCas = { .b32, .b64, .b128 };
.redOpMinMax = { .min, .max };
.typeMinMax = { .u32, .u64, .f16x2, .bf16x2 };
.redOpAdd = { .add };
.typeAdd = { .u32, .u64, .f16x2, .bf16x2, .f32, .f64 };
```

**指令描述**

原子地把 `[dstLeId, dstDataOff]` 的原始值加载到 `[smem_dst]`，用 `[smem_src]` 的数据与该位置的值做 reduction，把结果写回 `[dstLeId, dstDataOff]`，覆盖原值。

`.cas` 时，`[smem_src]` 的低 16 字节是比较值，高 16 字节是交换值；如果目标值等于比较值，写入交换值，否则不变。

操作作用于 16 字节。`[smem_src, smem_src+15]` 必须在源内存空间内；`.cas` 时 `[smem_src, smem_src+31]` 必须在内。`smem_src`、`smem_dst` 必须 16B 对齐。

`dstDataOff` 对齐：`.f16x2`/`.bf16x2`/`.b32`/`.f32`/`.u32` 为 4B；`.b64`/`.f64`/`.u64` 为 8B；`.b128` 为 16B。

设 `smemOffset = dstDataOff & 0xF`，输入元素从 `smem_src + smemOffset` 读，输出写到 `smem_dst + smemOffset`。`[smem_dst, smem_dst+smemOffset)` 和 `[smem_dst+smemOffset+elementWidth, smem_dst+16)` 写入未指定值。

`.src` 为 `.shared::cta` 时源和 mbar 位于本地 CTA shared memory。mbar 必须 `.layout::v1` 初始化；complete-tx 使用 `.complete_tx::16B`，count 为字节数除以 16。

指令通过 fabric-proxy 读写 handle 数据，通过 async-proxy 读写源 shared memory，通过 generic-proxy 更新 mbarrier。`cache_policy` 只是性能提示。操作具有 `.relaxed.sys` 内存序；源/目标 shared memory 访问是 weak 内存序。

**语义**

```
atomic {
 [smem_dst] = [dstLeId, dstDataOff]; // 复制 prev value
 if (operation == cas) { // smem_src 必须 32B 对齐
 b = lower16Bytes([smem_src]); // 比较值
 c = upper16Bytes([smem_src]); // 交换值
 [dstLeId, dstDataOff] = cas([dstLeId, dstDataOff], b, c);
 } else {
 [dstLeId, dstDataOff] = operation([dstLeId, dstDataOff], [smem_src]);
 }
}

exch(r, s) = s;
cas(r, s, t) = (r == s) ? t : r;
```

**PTX ISA 注意事项**

PTX ISA 9.4 引入。

**目标 ISA 注意事项**

要求 `sm_100` 或更高。

**例子**

```
fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.and.b32 [dstLeId, dstLeOffData], [dstSmem], [srcSmem], [mbar];

fabric.try_atom.async.shared::cta.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.add.bf16x2 [dstLeId, dstLeOffData], [dstSmem], [srcSmem], [mbar];

fabric.try_atom.async.shared::cta.L2::cache_hint.mbarrier::complete_tx::16B.mbarrier::report::fabric.relaxed.sys.xor.b64 [dstLeId, dstLeOffData], [dstSmem], [srcSmem], [mbar], mdesc;
```

## 9.7.12. Texture Instructions

本节介绍访问 texture 和 sampler 的 PTX 指令。PTX 支持对 texture/sampler descriptor 的以下操作：

- texture/sampler descriptor 的静态初始化；
- 模块作用域和 per-entry 作用域的 texture/sampler descriptor 定义；
- 查询 texture/sampler descriptor 中的字段。

### 9.7.12.1. Texturing Modes

PTX 有两种 texture/sampler 工作模式：

- unified mode：通过单个 `.texref` 句柄访问 texture 和 sampler 信息。优点是每个 kernel 可用 256 个 sampler（`sm_3x` 之前为 128），限制是它们与每个 kernel 可能的 256 个 texture（`sm_3x` 之前 128）一一对应；
- independent mode：texture 和 sampler 各有自己的句柄，可以分别定义、在使用点组合。优点是可以自由混配，但 sampler 数量大幅限制为每个 kernel 32 个（`sm_3x` 之前 16）。

表 40 汇总不同 texturing mode 下可用的 texture、sampler、surface 数量：

![表 40：texturing mode 的 texture/sampler/surface 数量](../../all_in_one/9.5/images/ch09/table-9.7.12-texturing-modes.png)

texturing mode 由 `.target` 选项 `texmode_unified`/`texmode_independent` 选择。一个 PTX 模块只能声明一种 mode；未声明时默认 unified。

例子：

```
.target texmode_independent
.global .samplerref tsamp1 = { addr_mode_0 = clamp_to_border,
 filter_mode = nearest
 };
...
.entry compute_power
 ( .param .texref tex1 )
{
 txq.width.b32 r6, [tex1];
 txq.height.b32 r5, [tex1];
 tex.2d.v4.f32.f32 {r1,r2,r3,r4}, [tex1, tsamp1, {f1,f2}];
 mul.u32 r5, r5, r6;
 add.f32 r1, r1, r2;
 add.f32 r3, r3, r4;
 add.f32 r1, r1, r3;
 cvt.f32.u32 r5, r5;
 div.f32 r1, r1, r5;
}
```

### 9.7.12.2. Mipmaps

mipmap 是一组 texture，每一层都是同一图像逐级降低分辨率后的表示。每层图像的宽高（LOD）是上一层的一半。mipmap 用于提升渲染速度、减少走样；例如近处物体用高分辨率层，远处物体用低分辨率层。为在两个 LOD 间切换时避免视觉突变，提供 mipmap filtering mode。

例子：256x256 的 texture 可以有 8 层：128x128、64x64、32x32、16x16、8x8、4x4、2x2、1x1。若场景以 40x40 渲染，则可能使用 32x32 的放大版本（无三线性插值），或 64x64 与 32x32 的插值（三线性插值）。

完整 mipmap pyramid 的 LOD 总数：

```
numLODs = 1 + floor(log2(max(w, h, d)))
```

最精细层是 base level（第 0 层），下一层是第 1 层，最粗层为 `1x1x1`。每层尺寸是上一层的一半，向下取整：

```
max(1, floor(w_b / 2^i)) x
max(1, floor(h_b / 2^i)) x
max(1, floor(d_b / 2^i))
```

其中 `i` 是相对 base level 的层号，`w_b`、`h_b`、`d_b` 是 base level 的宽高深。

PTX 的 `tex` 指令支持三种 LOD 模式：

- base：总是选第 0 层；
- level：额外参数指定要取的 LOD；
- grad：两个浮点向量参数提供偏导（如 2D 的 `{ds/dx, dt/dx}`、`{ds/dy, dt/dy}`），由 `tex` 计算 LOD。

这些指令访问 texture memory：`tex`、`tld4`、`txq`。

### 9.7.12.3. Texture Instructions: tex

`tex`：执行 texture memory 查找。

**用法**

```
tex.geom.v4.dtype.ctype d, [a, c] {, e} {, f};
tex.geom.v4.dtype.ctype d[|p], [a, b, c] {, e} {, f}; // 显式 sampler

tex.geom.v2.f16x2.ctype d[|p], [a, c] {, e} {, f};
tex.geom.v2.f16x2.ctype d[|p], [a, b, c] {, e} {, f}; // 显式 sampler

// mipmaps
tex.base.geom.v4.dtype.ctype d[|p], [a, {b,} c] {, e} {, f};
tex.level.geom.v4.dtype.ctype d[|p], [a, {b,} c], lod {, e} {, f};
tex.grad.geom.v4.dtype.ctype d[|p], [a, {b,} c], dPdx, dPdy {, e} {, f};

tex.base.geom.v2.f16x2.ctype d[|p], [a, {b,} c] {, e} {, f};
tex.level.geom.v2.f16x2.ctype d[|p], [a, {b,} c], lod {, e} {, f};
tex.grad.geom.v2.f16x2.ctype d[|p], [a, {b,} c], dPdx, dPdy {, e} {, f};

.geom = { .1d, .2d, .3d, .a1d, .a2d, .cube, .acube, .2dms, .a2dms };
.dtype = { .u32, .s32, .f16, .f32 };
.ctype = { .s32, .f32 }; // .cube/.acube 要求 .f32，.2dms/.a2dms 要求 .s32
```

**指令描述**

`tex.{1d,2d,3d}`：用 texture 坐标向量查找。从 `a` 命名的 texture 的坐标 `c` 处取数据到 `d`。`c` 对 1D 是标量或单元素 tuple，对 2D 是二元素向量，对 3D 是四元素向量（第四元素忽略）。可选 sampler `b`；未指定时 sampler 行为是 texture 属性。可选目标谓词 `p` 在指定坐标的 texture 数据驻留内存时为 True，否则 False；`p` 为 False 时加载数据全零。驻留性由 kernel 启动前的 Driver API 设置决定。

可选操作数 `e` 是 `.s32` 向量，指定坐标偏移，范围 `-8..+7`；对 1D 是单元素，2D 二元素，3D 四元素（第四忽略）。

可选操作数 `f` 用于 depth texture：它是 `.f32` 深度比较值，每个取出的元素与 `f` 比较，通过为 1.0，否则 0.0，比较结果用于 filtering；此时坐标 `c` 为 `.f32`。3D texture 不支持 depth compare。

目标类型 `.f16x2` 返回二元素向量，其他类型返回四元素向量。坐标可以是 32-bit 有符号整数或 32-bit 浮点。texture 基地址假定 16B 对齐，坐标地址必须按访问大小自然对齐，否则行为未定义。

`tex.{a1d,a2d}`：先做 texture array 选择，再查找。用 `c` 的第一个元素作索引从 `a` 的 texture array 选 texture，再用 `c` 剩余元素作坐标取数据到 `d`。对 1D array，`c` 为 `.v2.b32`：第一个元素是 `.u32` array 索引，第二个是 `.ctype` 1D 坐标。对 2D array，`c` 为 `.v4.b32`：第一个是 `.u32` 索引，接下来两个是 `.ctype` 2D 坐标，第四个忽略。

可选 sampler `b`、偏移 `e`、depth compare `f` 的含义与上面类似。返回向量和谓词规则相同。array 索引为 32-bit 无符号整数，坐标元素为 32-bit 有符号整数或浮点。

`tex.cube`：cubemap 查找。cubemap 是六个正方形层的 2D layered texture。`c` 为 `.v4.f32`：`(s,t,r)` 加一个忽略的 padding。`(s,t,r)` 投影到六个 cube 面之一：最大幅度的坐标（major axis）选面，另外两个坐标（minor axes）除以 major axis 绝对值，得到新的 `(s,t)` 坐标到所选面查找。可选 sampler `b`；cubemap 不支持偏移 `e`；可选 `f` 用于 cubemap depth texture。

`tex.acube`：cubemap array 选择后查找。`c` 为 `.v4.b32`：第一个是 `.u32` cubemap array 索引，剩下三个是浮点 `(s,t,r)`，按上面方式在所选 cubemap 中查找。可选 sampler `b`；不支持偏移 `e`；可选 `f` 用于 cubemap depth texture array。

`tex.2dms`：multi-sample texture 查找。`c` 为 `.v4.b32`：第一个是 `.u32` sample number，接下来两个是 `.s32` 2D 坐标，第四个忽略。可选 sampler `b`、偏移 `e`（`.v2.s32`，范围 `-8..+7`）；不支持 depth compare `f`。

`tex.a2dms`：multi-sample texture array 选择后查找。`c` 为 `.v4.b32`：第一个是 sample number，第二个是 `.u32` multi-sample array 索引，接下来两个是 `.s32` 2D 坐标。可选 sampler `b`、偏移 `e`；不支持 depth compare `f`。

**Mipmaps**

- `.base`：取第 0 层，默认模式，无额外参数；
- `.level`：额外 32-bit 标量 `lod`，类型随 `.ctype`；`.2dms`/`.a2dms` 不支持；
- `.grad`：额外两个 `.f32` 向量 `dPdx`、`dPdy`，1D/a1d 为单元素，2D/a2d 为二元素，3D/cube/acube 为四元素（3D/cube 第四忽略）；`.2dms`/`.a2dms` 不支持。

mipmap 查找也支持偏移 `e`（cube/cubemap 不支持）和 depth compare `f`。3D texture 不支持 depth compare。

**间接 texture 访问**

PTX ISA 3.1 起，unified mode 在 `sm_20` 或更高支持间接访问：`a` 是 `.u64` 寄存器，保存 `.texref` 变量的地址。

**注意事项**

为兼容旧 PTX，方括号不是必需的；任意 geometry 都允许 `.v4` 坐标向量，多余元素忽略。

**PTX ISA 注意事项**

unified mode 在 1.0 引入；opaque `.texref`/`.samplerref` 和 independent mode 在 1.5 引入；texture array `tex.{a1d,a2d}` 在 2.3 引入；cubemap/cubemap array 在 3.0 引入；mipmap 和间接访问在 3.1 引入；multi-sample texture/array 在 3.2 引入；`.f16`/`.f16x2` 返回在 4.2 引入；`tex.grad.{cube,acube}`、偏移、depth compare 在 4.3 引入；目标谓词在 7.1 引入。

**目标 ISA 注意事项**

支持所有目标；`.acube`、mipmap、间接访问要求 `sm_20`；multi-sample 要求 `sm_30`；`.f16`/`.f16x2` 返回要求 `sm_53`；`tex.grad.{cube,acube}` 要求 `sm_20`；偏移和 depth compare 要求 `sm_30`；目标谓词要求 `sm_60`。

**例子**

```
 // unified mode
 tex.3d.v4.s32.s32 {r1,r2,r3,r4}, [tex_a,{f1,f2,f3,f4}];

 // independent mode
 tex.1d.v4.s32.f32 {r1,r2,r3,r4}, [tex_a,smpl_x,{f1}];

 // 1D texture array
 tex.a1d.v4.s32.s32 {r1,r2,r3,r4}, [tex_a,smpl_x,{idx,s1}];

 // 2D texture array
 tex.a2d.v4.s32.f32 {r1,r2,r3,r4}, [tex_a,{idx,f1,f2,f3}];

 // cubemap array
 tex.acube.v4.f32.f32 {r0,r1,r2,r3}, [tex_cuarray,{idx,f1,f2,f3}];

 // multi-sample texture
 tex.2dms.v4.s32.s32 {r0,r1,r2,r3}, [tex_ms,{sample,r6,r7,r8}];

 // multi-sample texture array
 tex.a2dms.v4.s32.s32 {r0,r1,r2,r3}, [tex_ams,{idx,sample,r6,r7}];

 // 返回 .f16
 tex.1d.v4.f16.f32 {h1,h2,h3,h4}, [tex_a,smpl_x,{f1}];

 // 返回 .f16x2
 tex.1d.v2.f16x2.f32 {h1,h2}, [tex_a,smpl_x,{f1}];

 // 3D 带 grad
 tex.grad.3d.v4.f32.f32 {%f4,%f5,%f6,%f7},[tex_3d,{%f0,%f0,%f0,%f0}],
 {fl0,fl1,fl2,fl3},{fl0,fl1,fl2,fl3};

 // cubemap 带 grad
 tex.grad.cube.v4.f32.f32{%f4,%f5,%f6,%f7},[tex_cube,{%f0,%f0,%f0,%f0}],
 {fl0,fl1,fl2,fl3},{fl0,fl1,fl2,fl3};

 // 1D 带 offset
 tex.1d.v4.s32.f32 {r1,r2,r3,r4}, [tex_a, {f1}], {r5};

 // 2D array 带 offset
 tex.a2d.v4.s32.f32 {r1,r2,r3,r4}, [tex_a,{idx,f1,f2}], {f5,f6};

 // 2D mipmap 带 offset
 tex.level.2d.v4.s32.f32 {r1,r2,r3,r4}, [tex_a,{f1,f2}],
 flvl, {r7, r8};

 // 2D depth texture compare
 tex.1d.v4.f32.f32 {f1,f2,f3,f4}, [tex_a, {f1}], f0;

 // depth 2D array 带 offset/compare
 tex.a2d.v4.s32.f32 {f0,f1,f2,f3}, [tex_a,{idx,f4,f5}], {r5,r6}, f6;

 // 目标谓词
 tex.3d.v4.s32.s32 {r1,r2,r3,r4}|p, [tex_a,{f1,f2,f3,f4}];
```

### 9.7.12.4. Texture Instructions: tld4

`tld4`：取 4-texel bilerp footprint 的 texture fetch。

**用法**

```
tld4.comp.2d.v4.dtype.f32 d[|p], [a, c] {, e} {, f};
tld4.comp.geom.v4.dtype.f32 d[|p], [a, b, c] {, e} {, f}; // 显式 sampler

.comp = { .r, .g, .b, .a };
.geom = { .2d, .a2d, .cube, .acube };
.dtype = { .u32, .s32, .f32 };
```

**指令描述**

用 texture 坐标取 4-texel bilerp footprint。`.comp` 指定每个 texel sample 取哪个分量；四个 texel sample 从左下开始按逆时针放入 `d`。

可选 sampler `b`；可选目标谓词 `p` 规则与 `tex` 相同（数据不驻留时全零）。可选 `f` 用于 depth texture 的深度比较。

`tld4.2d`：`c` 为二元素 32-bit 浮点向量；可选偏移 `e` 为 `.v2.s32`，范围 `-8..+7`。

`tld4.a2d`：`c` 为四元素 32-bit 向量，第一个是 `.u32` array 索引，接下来两个是 2D 浮点坐标，第四个忽略；可选偏移 `e` 同上。

`tld4.cube`：`c` 为四元素，`(s,t,r)` 加忽略的 padding；cubemap 不支持偏移 `e`。

`tld4.acube`：`c` 第一个是 `.u32` cubemap array 索引，剩下三个是 `(s,t,r)`；不支持偏移 `e`。

间接访问：PTX ISA 3.1 起 unified mode 支持 `a` 为保存 `.texref` 地址的 `.u64` 寄存器。

**PTX ISA 注意事项**

PTX ISA 2.2 引入；间接访问在 3.1；`tld4.{a2d,cube,acube}`、偏移、depth compare 在 4.3；目标谓词在 7.1。

**目标 ISA 注意事项**

`tld4` 要求 `sm_20`；间接访问要求 `sm_20`；`a2d`/`cube`/`acube` 要求 `sm_30`；偏移和 depth compare 要求 `sm_30`；目标谓词要求 `sm_60`。

**例子**

```
tld4.r.2d.v4.s32.f32 {r1,r2,r3,r4}, [tex_a,{f1,f2}];
tld4.r.2d.v4.u32.f32 {u1,u2,u3,u4}, [tex_a,smpl_x,{f1,f2}];
tld4.r.2d.v4.s32.f32 {r1,r2,r3,r4}, [tex_a,{f1,f2}], {r5, r6};
tld4.r.2d.v4.f32.f32 {f1,f2,f3,f4}, [tex_a,{f5,f6}], f7;
tld4.r.2d.v4.f32.f32 {f1,f2,f3,f4}|p, [tex_a,{f5,f6}], f7;
```

### 9.7.12.5. Texture Instructions: txq

`txq`：查询 texture 和 sampler 属性。

**用法**

```
txq.tquery.b32 d, [a]; // texture 属性
txq.level.tlquery.b32 d, [a], lod; // 指定 LOD 的 texture 属性
txq.squery.b32 d, [a]; // sampler 属性

.tquery = { .width, .height, .depth,
 .channel_data_type, .channel_order,
 .normalized_coords, .array_size,
 .num_mipmap_levels, .num_samples};

.tlquery = { .width, .height, .depth };

.squery = { .force_unnormalized_coords, .filter_mode,
 .addr_mode_0, addr_mode_1, addr_mode_2 };
```

**指令描述**

查询 texture 或 sampler 属性。`a` 是 `.texref`/`.samplerref` 变量或 `.u64` 寄存器。

![txq 查询属性](../../all_in_one/9.5/images/ch09/table-9.7.12.5-txq.png)

texture 属性通过给 `txq` 传 `.texref` 查询。unified mode 中 sampler 属性也通过 `.texref` 访问；independent mode 中 sampler 属性通过单独的 `.samplerref` 访问。

`txq.level` 需要额外 32-bit 整数 `lod`，查询指定 LOD 的属性。

间接访问：PTX ISA 3.1 起 unified mode 支持 `a` 为保存 `.texref` 地址的 `.u64` 寄存器。

**PTX ISA 注意事项**

PTX ISA 1.5 引入；channel data type/order 在 2.1；`.force_unnormalized_coords` 在 2.2；间接访问在 3.1；`.array_size`/`.num_mipmap_levels`/`.num_samples` 在 4.1；`txq.level` 在 4.3。

**目标 ISA 注意事项**

支持所有目标；间接访问要求 `sm_20`；mipmap level 数查询要求 `sm_20`；sample 数查询和 `txq.level` 要求 `sm_30`。

**例子**

```
txq.width.b32 %r1, [tex_A];
txq.filter_mode.b32 %r1, [tex_A]; // unified
txq.addr_mode_0.b32 %r1, [smpl_B]; // independent
txq.level.width.b32 %r1, [tex_A], %r_lod;
```

### 9.7.12.6. Texture Instructions: istypep

`istypep`：查询寄存器是否指向指定类型的 opaque 变量。

**用法**

```
istypep.type p, a; // 结果为 .pred

.type = { .texref, .samplerref, .surfref };
```

**指令描述**

如果寄存器 `a` 指向指定类型的 opaque 变量，谓词 `p` 写 1，否则写 0。`p` 为 `.pred`；源地址操作数必须为 `.u64`。

**PTX ISA 注意事项**

PTX ISA 4.0 引入。

**目标 ISA 注意事项**

要求 `sm_30` 或更高。

**例子**

```
istypep.texref istex, tptr;
istypep.samplerref issampler, sptr;
istypep.surfref issurface, surfptr;
```

## 9.7.13. Surface Instructions

本节介绍访问 surface 的 PTX 指令。PTX 支持对 surface descriptor 的以下操作：

- surface descriptor 的静态初始化；
- 模块作用域和 per-entry 作用域的 surface descriptor 定义；
- 查询 surface descriptor 中的字段。

这些指令访问 surface memory：`suld`、`sust`、`sured`、`suq`。

### 9.7.13.1. Surface Instructions: suld

`suld`：从 surface memory 加载。

**用法**

```
suld.b.geom{.cop}.vec.dtype.clamp d, [a, b]; // unformatted

.geom = { .1d, .2d, .3d, .a1d, .a2d };
.cop = { .ca, .cg, .cs, .cv };
.vec = { none, .v2, .v4 };
.dtype = { .b8 , .b16, .b32, .b64 };
.clamp = { .trap, .clamp, .zero };
```

**指令描述**

`suld.b.{1d,2d,3d}`：用 surface 坐标向量从 surface memory 加载。从 `a` 命名的 surface 的坐标 `b` 处取数据到 `d`。`a` 是 `.surfref` 变量或 `.u64` 寄存器。`b` 对 1D 是标量/单元素 tuple，2D 是二元素向量，3D 是四元素向量（第四忽略）；坐标元素为 `.s32`。

`suld.b` 执行 unformatted 二进制加载。最低维坐标表示 surface 内的字节偏移，不做缩放；传输大小与目标 `d` 大小一致。

`suld.b.{a1d,a2d}`：先做 surface layer 选择，再从选中 surface 加载。用 `b` 第一个元素作索引从 `a` 的 surface array 选 layer，再用剩余元素作坐标取数据。对 1D array，`b` 为 `.v2.b32`：第一个是 `.u32` array 索引，第二个是 `.s32` 1D 坐标。对 2D array，`b` 为 `.v4.b32`：第一个是 `.u32` 索引，接下来两个是 `.s32` 2D 坐标，第四个忽略。

surface 基地址假定 16B 对齐，坐标地址必须按访问大小自然对齐，否则行为未定义。

`.clamp` 指定越界处理：

- `.trap`：越界地址触发执行 trap；
- `.clamp`：在最近的 surface 位置加载（按适当大小）；
- `.zero`：越界地址加载 0。

间接 surface 访问：PTX ISA 3.1 起，`sm_20` 或更高支持 `a` 为保存 `.surfref` 地址的 `.u64` 寄存器。

**PTX ISA 注意事项**

`suld.b.trap` 在 1.5 引入；其他 clamp 和 cache operation 在 2.0；`suld.b.3d`/`suld.b.{a1d,a2d}` 在 3.0；间接访问在 3.1。

**目标 ISA 注意事项**

`suld.b` 支持所有目标；`sm_1x` 只支持 `.trap`；`suld.3d`/`suld.{a1d,a2d}` 要求 `sm_20`；间接访问和 cache operation 要求 `sm_20`。

**例子**

```
suld.b.1d.v4.b32.trap {s1,s2,s3,s4}, [surf_B, {x}];
suld.b.3d.v2.b64.trap {r1,r2}, [surf_A, {x,y,z,w}];
suld.b.a1d.v2.b32 {r0,r1}, [surf_C, {idx,x}];
suld.b.a2d.b32 r0, [surf_D, {idx,x,y,z}]; // z 忽略
```

### 9.7.13.2. Surface Instructions: sust

`sust`：存储到 surface memory。

**用法**

```
sust.b.{1d,2d,3d}{.cop}.vec.ctype.clamp [a, b], c; // unformatted
sust.p.{1d,2d,3d}.vec.b32.clamp [a, b], c; // formatted

sust.b.{a1d,a2d}{.cop}.vec.ctype.clamp [a, b], c; // unformatted

.cop = { .wb, .cg, .cs, .wt };
.vec = { none, .v2, .v4 };
.ctype = { .b8 , .b16, .b32, .b64 };
.clamp = { .trap, .clamp, .zero };
```

**指令描述**

`sust.{1d,2d,3d}`：用 surface 坐标向量把 `c` 存到 `a` 命名的 surface 的坐标 `b` 处。`a` 为 `.surfref` 或 `.u64`；`b` 的格式与 `suld` 相同。

`sust.b` 执行 unformatted 二进制存储：最低维坐标是字节偏移，不缩放；传输大小与源 `c` 大小一致。

`sust.p` 执行 formatted 存储：源向量元素从左到右解释为 R、G、B、A surface 分量，写入对应的 surface sample 分量；源中不存在于 sample 的分量忽略，sample 中不存在于源的分量写入不可预测值。最低维坐标表示 sample 偏移，不是字节偏移。源数据解释取决于 surface sample 格式：UNORM/SNORM/FLOAT 按 `.f32`，UINT 按 `.u32`，SINT 按 `.s32`，然后转换到 surface sample 格式。

`sust.b.{a1d,a2d}`：先选 surface layer，再做 unformatted 存储。`b` 格式与 `suld` 的 array 形式相同。

surface 基地址假定 16B 对齐，坐标地址必须按访问大小自然对齐。

`.clamp` 越界处理：

- `.trap`：触发 trap；
- `.clamp`：存到最近的 surface 位置；
- `.zero`：丢弃越界 store。

间接访问：PTX ISA 3.1 起，`a` 可为保存 `.surfref` 地址的 `.u64` 寄存器。

**PTX ISA 注意事项**

`sust.b.trap` 在 1.5 引入；`sust.p`、其他 clamp、cache operation 在 2.0；`sust.b.3d`/`sust.b.{a1d,a2d}` 在 3.0；间接访问在 3.1。

**目标 ISA 注意事项**

`sust.b` 支持所有目标；`sm_1x` 只支持 `.trap`；`sust.3d`/`sust.{a1d,a2d}`、`sust.p`、间接访问、cache operation 要求 `sm_20`。

**例子**

```
sust.p.1d.v4.b32.trap [surf_B, {x}], {f1,f2,f3,f4};
sust.b.3d.v2.b64.trap [surf_A, {x,y,z,w}], {r1,r2};
sust.b.a1d.v2.b64 [surf_C, {idx,x}], {r1,r2};
sust.b.a2d.b32 [surf_D, {idx,x,y,z}], r0; // z 忽略
```

### 9.7.13.3. Surface Instructions: sured

`sured`：对 surface memory 做 reduction。

**用法**

```
sured.b.op.geom.ctype.clamp [a,b],c; // 字节寻址
sured.p.op.geom.ctype.clamp [a,b],c; // sample 寻址

.op = { .add, .min, .max, .and, .or };
.geom = { .1d, .2d, .3d };
.ctype = { .u32, .u64, .s32, .b32, .s64 }; // sured.b
.ctype = { .b32, .b64 }; // sured.p
.clamp = { .trap, .clamp, .zero };
```

**指令描述**

用 surface 坐标向量把 `c` 的数据 reduction 到 `a` 命名的 surface 的坐标 `b` 处。`a` 为 `.surfref` 或 `.u64`；`b` 格式与 `suld` 相同。

`sured.b` 对 `.u32`/`.s32`/`.b32`/`.u64`/`.s64` 做 unformatted reduction：最低维坐标是字节偏移，不缩放。`.add` 适用于 `.u32`/`.u64`/`.s32`；`.min`/`.max` 适用于 `.u32`/`.s32`/`.u64`/`.s64`；`.and`/`.or` 适用于 `.b32`。

`sured.p` 对 sample 寻址数据做 unformatted reduction：最低维坐标是 sample 偏移，按 `.ctype` 的数据大小缩放。`.b64` 只允许 `.min`/`.max`。`.b32` 根据 surface sample 格式解释为 `.u32`（UINT）或 `.s32`（SINT）；`.b64` 解释为 `.u64`/`.s64`。

surface 基地址假定 16B 对齐。`.clamp` 越界处理与 `sust` 相同：`.trap`、`.clamp`、`.zero`（丢弃越界 store）。

间接访问：PTX ISA 3.1 起，`a` 可为 `.u64` 寄存器。

**PTX ISA 注意事项**

PTX ISA 2.0 引入；间接访问在 3.1；`.u64`/`.s64`/`.b64` 配 `.min`/`.max` 在 8.1 引入。

**目标 ISA 注意事项**

`sured` 要求 `sm_20`；间接访问要求 `sm_20`；64-bit min/max 要求 `sm_50`。

**例子**

```
sured.b.add.2d.u32.trap [surf_A, {x,y}], r1;
sured.p.min.1d.u32.trap [surf_B, {x}], r1;
sured.b.max.1d.u64.trap [surf_C, {x}], r1;
sured.p.min.1d.b64.trap [surf_D, {x}], r1;
```

### 9.7.13.4. Surface Instructions: suq

`suq`：查询 surface 属性。

**用法**

```
suq.query.b32 d, [a];

.query = { .width, .height, .depth,
 .channel_data_type, .channel_order,
 .array_size, .memory_layout };
```

**指令描述**

查询 surface 属性，`a` 为 `.surfref` 变量或 `.u64` 寄存器。

![suq 查询属性](../../all_in_one/9.5/images/ch09/table-9.7.13-suq.png)

间接访问：PTX ISA 3.1 起，`a` 可为 `.u64` 寄存器。

**PTX ISA 注意事项**

PTX ISA 1.5 引入；channel data type/order 在 2.1；间接访问在 3.1；`.array_size` 在 4.1；`.memory_layout` 在 4.2。

**目标 ISA 注意事项**

支持所有目标；间接访问要求 `sm_20`。

**例子**

```
suq.width.b32 %r1, [surf_A];
```

## 9.7.14. Control Flow Instructions

以下 PTX 指令和语法用于控制 PTX 程序中的执行流：

```
{}
@
bra
call
ret
exit
```

### 9.7.14.1. Control Flow Instructions: {}

`{}`：指令分组。

**用法**

```
{ instructionList }
```

**指令描述**

花括号创建一组指令，主要用于定义函数体；也用于确定变量作用域：作用域内声明的变量在作用域外不可用。

**PTX ISA 注意事项**

PTX ISA 1.0 引入。

**目标 ISA 注意事项**

支持所有目标架构。

**例子**

```
{ add.s32 a,b,c; mov.s32 d,a; }
```

### 9.7.14.2. Control Flow Instructions: @

`@`：谓词化执行。

**用法**

```
@{!}p instruction;
```

**指令描述**

对保护谓词为 True 的线程执行指令或指令块；保护谓词为 False 的线程不执行任何操作。

**语义**

```
if {!}p then instruction
```

**PTX ISA 注意事项**

PTX ISA 1.0 引入。

**目标 ISA 注意事项**

支持所有目标架构。

**例子**

```
 setp.eq.f32 p,y,0; // y 是否为零？
@!p div.f32 ratio,x,y // 避免除以零
@q bra L23; // 条件分支
```

### 9.7.14.3. Control Flow Instructions: bra

`bra`：跳转到目标并继续执行。

**用法**

```
@p bra{.uni} tgt; // tgt 是标签
 bra{.uni} tgt; // 无条件跳转
```

**指令描述**

在目标处继续执行。条件分支通过保护谓词指定；目标必须是标签。

`bra.uni` 保证非分化，即 warp 中当前执行该指令的所有 active 线程具有相同的保护谓词和跳转目标。

**语义**

```
if (p) {
 pc = tgt;
}
```

**PTX ISA 注意事项**

PTX ISA 1.0 引入。2.1 引入的未实现间接分支已从规范移除。

**目标 ISA 注意事项**

支持所有目标架构。

**例子**

```
bra.uni L_exit; // uniform 无条件跳转
@q bra L23; // 条件分支
```

### 9.7.14.4. Control Flow Instructions: brx.idx

`brx.idx`：从潜在跳转目标列表中按索引跳转。

**用法**

```
@p brx.idx{.uni} index, tlist;
 brx.idx{.uni} index, tlist;
```

**指令描述**

按索引从目标标签列表中选择并继续执行。条件分支通过保护谓词指定。

`brx.idx.uni` 保证非分化：warp 中当前执行该指令的所有 active 线程具有相同的保护谓词和 index。

`index` 是 `.u32` 寄存器；`tlist` 必须是 `.branchtargets` 伪指令的标签，按从 0 开始的序列访问。`index` 大于等于 `tlist` 长度时行为未定义。

`.branchtargets` 必须在局部函数作用域内、使用前定义，且引用的标签必须在当前函数内。

**语义**

```
if (p) {
 if (index < length(tlist)) {
 pc = tlist[index];
 } else {
 pc = undefined;
 }
}
```

**PTX ISA 注意事项**

PTX ISA 6.0 引入。

**目标 ISA 注意事项**

要求 `sm_30` 或更高。

**例子**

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
}
```

### 9.7.14.5. Control Flow Instructions: call

`call`：调用函数并记录返回位置。

**用法**

```
// 直接调用命名函数
call{.uni} (ret-param), func, (param-list);
call{.uni} func, (param-list);
call{.uni} func;

// 通过指针间接调用，提供完整调用目标列表
call{.uni} (ret-param), fptr, (param-list), flist;
call{.uni} fptr, (param-list), flist;
call{.uni} fptr, flist;

// 通过指针间接调用，不知道调用目标列表
call{.uni} (ret-param), fptr, (param-list), fproto;
call{.uni} fptr, (param-list), fproto;
call{.uni} fptr, fproto;
```

**指令描述**

`call` 保存下一条指令的地址，使 `ret` 后能从该点继续。除非带 `.uni`，`call` 假定为 divergent；`.uni` 表示调用保证非分化，即 warp 中 active 线程具有相同的保护谓词和调用目标。

直接调用的 `func` 必须是符号函数名；间接调用的 `fptr` 必须是寄存器中的函数地址。输入参数和返回值可选；参数可以是寄存器、立即常量或 `.param` 空间变量，按值传递。

间接调用需要额外操作数 `flist` 或 `fproto`：前者给出完整潜在调用目标列表，优化后端可自由优化调用约定；后者给出所有目标的公共函数原型，调用必须遵循 ABI 调用约定。

`flist` 可以是初始化为函数名列表的数组（call table）名，或 `.calltargets` 伪指令标签；`fptr` 保存表中函数地址，调用操作数按 `flist` 中函数签名做类型检查。

`fproto` 是 `.callprototype` 伪指令标签，用于目标列表未知时；调用操作数按原型类型检查，代码生成遵循 ABI。调用不匹配原型的函数时行为未定义。

call table 可以在模块或局部作用域、constant 或 global 状态空间声明。`.calltargets`/`.callprototype` 必须在函数体内声明。所有函数必须在 call table 初始化或 `.calltargets` 引用前声明。

**PTX ISA 注意事项**

直接调用在 1.0 引入；间接调用在 2.1 引入。

**目标 ISA 注意事项**

直接调用支持所有目标；间接调用要求 `sm_20`。

**例子**

```
 call init;
 call.uni g, (a);
@p call (d), h, (a, b);

.func (.reg .u32 rv) foo (.reg .u32 a, .reg .u32 b) ...
.func (.reg .u32 rv) bar (.reg .u32 a, .reg .u32 b) ...
.func (.reg .u32 rv) baz (.reg .u32 a, .reg .u32 b) ...

.global .u32 jmptbl[5] = { foo, bar, baz };
 ...
@p ld.global.u32 %r0, [jmptbl+4];
@p ld.global.u32 %r0, [jmptbl+8];
 call (retval), %r0, (x, y), jmptbl;

Ftgt: .calltargets foo, bar, baz;
 call (retval), %r0, (x, y), Ftgt;

Fproto: .callprototype _ (.param .u32 _, .param .u32 _);
 call %fptr, (x, y), Fproto;
```

### 9.7.14.6. Control Flow Instructions: ret

`ret`：从函数返回到 `call` 之后的指令。

**用法**

```
ret{.uni};
```

**指令描述**

把执行返回到调用者环境。divergent `ret` 会挂起线程，直到所有线程都准备好返回，因此允许多个 divergent `ret`。除非带 `.uni`，`ret` 假定为 divergent；`.uni` 表示返回保证非分化。

函数返回值应在执行 `ret` 前移入返回参数变量。在顶层 entry routine 中执行 `ret` 会终止线程执行。

**PTX ISA 注意事项**

PTX ISA 1.0 引入。

**目标 ISA 注意事项**

支持所有目标架构。

**例子**

```
 ret;
@p ret;
```

### 9.7.14.7. Control Flow Instructions: exit

`exit`：终止线程。

**用法**

```
exit;
```

**指令描述**

结束线程执行。仅等待已退出线程到达的 barrier 总是被释放。

**PTX ISA 注意事项**

PTX ISA 1.0 引入。

**目标 ISA 注意事项**

支持所有目标架构。

**例子**

```
 exit;
@p exit;
```

## 9.7.15. Parallel Synchronization and Communication Instructions

这些指令包括：

```
bar{.cta}, barrier{.cta}
bar.warp.sync
barrier.cluster
membar
atom
red
red.async
multimem.red.async
vote
match.sync
activemask
redux.sync
griddepcontrol
elect.sync
mbarrier.init
mbarrier.inval
mbarrier.arrive
mbarrier.arrive_drop
mbarrier.test_wait
mbarrier.try_wait
mbarrier.pending_count
mbarrier.check_layout
cp.async.mbarrier.arrive
tensormap.cp_fenceproxy
clusterlaunchcontrol.try_cancel
clusterlaunchcontrol.query_cancel
```

### 9.7.15.1. Parallel Synchronization and Communication Instructions: bar, barrier

`bar`/`barrier`：CTA 内的 barrier 同步与通信。

**用法**

```
barrier{.cta}.sync{.aligned} a{, b};
barrier{.cta}.arrive{.aligned} a, b;

barrier{.cta}.red.popc{.aligned}.u32 d, a{, b}, {!}c;
barrier{.cta}.red.op{.aligned}.pred p, a{, b}, {!}c;

bar{.cta}.sync a{, b};
bar{.cta}.arrive a, b;

bar{.cta}.red.popc.u32 d, a{, b}, {!}c;
bar{.cta}.red.op.pred p, a{, b}, {!}c;

.op = { .and, .or };
```

**指令描述**

每个 CTA 实例有 16 个 barrier，编号 0..15。`barrier{.cta}` 供 CTA 内线程同步和通信。

`a`、`b`、`d` 为 `.u32`；`p`、`c` 为谓词。`a` 是逻辑 barrier 资源，立即常量或寄存器，值 0..15。`b` 是参与 barrier 的线程数；未指定时 CTA 内所有线程参与；指定时必须是 warp 大小的倍数；`barrier{.cta}.arrive` 要求非零线程数。

`barrier{.cta}` 使执行线程等待其 warp 内所有未退出线程，并标记 warp 到达 barrier。`barrier{.cta}.red`/`.sync` 还会等待参与 barrier 的其他 warp 的所有未退出线程到达；`.arrive` 不等待其他 warp。

barrier 完成后，等待线程立即恢复，barrier 自动重新初始化，可立即复用。

`barrier{.cta}.sync`/`.red`/`.arrive` 保证 barrier 完成时，该线程此前请求的内存访问相对所有参与线程已完成。`.sync`/`.red` 进一步保证 barrier 完成前该线程不请求新的内存访问。

内存读在读取值已从内存传出、且不能被参与 barrier 的其他线程修改时视为完成；内存写在写入值对其他参与线程可见、旧值不能再被读取时视为完成。

`barrier{.cta}.red` 跨线程做 reduction：把所有线程的 `c` 谓词（或其补）用指定运算符组合；barrier 计数到达后，最终值写入所有等待线程的目标寄存器。reduction 操作有 `.popc`（True 谓词线程数）、`.and`（所有线程为 True）、`.or`（任一线程为 True）。

`.aligned` 表示 CTA 内所有线程执行同一条 `barrier{.cta}` 指令；条件代码中使用时，必须保证 CTA 内所有线程条件相同，否则行为未定义。

不同 warp 可以用同一 barrier 名和线程数执行不同形式的 `barrier{.cta}`，例如生产者/消费者模型混用 `.arrive` 与 `.sync`。必须避免一个 warp 在 barrier 重置前执行比预期更多的 `barrier{.cta}`（如 `.arrive` 后又执行另一条同 barrier 指令）。`.red` 不应与 `.sync`/`.arrive` 在同一活动 barrier 上混用，否则执行不可预测。

`.cta` 只表示 CTA 级适用性，不改变语义。`bar{.cta}.sync` 等价于 `barrier{.cta}.sync.aligned`；`bar{.cta}.arrive` 等价于 `barrier{.cta}.arrive.aligned`；`bar{.cta}.red` 等价于 `barrier{.cta}.red.aligned`。

注意：`.target sm_6x` 或更低时，不带 `.aligned` 的 `barrier{.cta}` 等价于 `.aligned`，限制相同；warp 内所有线程（已退出除外）必须以收敛方式执行。

**PTX ISA 注意事项**

- 无线程数的 `bar.sync` 在 1.0 引入；
- 寄存器操作数、线程数、`bar.{arrive,red}` 在 2.0 引入；
- `barrier` 在 6.0 引入；
- `.cta` 在 7.8 引入。

**目标 ISA 注意事项**

寄存器操作数、线程数、`bar{.cta}.{arrive,red}` 要求 `sm_20`；`sm_1x` 只支持立即 barrier 编号的 `bar{.cta}.sync`；`barrier{.cta}` 要求 `sm_30`。

**例子**

```
 st.shared [r0],r1;
 bar.cta.sync 1;
 ld.shared r2,[r3];

 #define CNT1 (8*12)
 st.shared [r0],r1;
 bar.cta.sync 1, CNT1;
 ld.shared r2,[r3];

 setp.eq.u32 p,r1,r2;
 bar.cta.red.and.pred r3,1,p;

 setp.eq.u32 p,r1,r2;
 bar.cta.red.popc.u32 r3,1,p;
```

### 9.7.15.2. Parallel Synchronization and Communication Instructions: bar.warp.sync

`bar.warp.sync`：warp 内线程的 barrier 同步。

**用法**

```
bar.warp.sync membermask;
```

**指令描述**

使执行线程等待 `membermask` 对应的所有线程执行具有相同 `membermask` 的 `bar.warp.sync` 后再继续。`membermask` 是 32-bit 整数，bit 位置对应线程 `laneid`。执行线程不在 `membermask` 中时行为未定义。

`bar.warp.sync` 还保证参与 barrier 的线程之间的内存顺序：warp 内线程可以先写内存，执行 `bar.warp.sync`，再安全读取其他线程写入的值。

注意：`.target sm_6x` 或更低时，`membermask` 中所有线程必须以收敛方式执行同一条 `bar.warp.sync`，且执行时只有属于某个 `membermask` 的线程可以 active，否则行为未定义。

**PTX ISA 注意事项**

PTX ISA 6.0 引入。

**目标 ISA 注意事项**

要求 `sm_30` 或更高。

**例子**

```
st.shared.u32 [r0],r1;
bar.warp.sync 0xffffffff;
ld.shared.u32 r2,[r3];
```

### 9.7.15.3. Parallel Synchronization and Communication Instructions: barrier.cluster

`barrier.cluster`：cluster 内 barrier 同步。

**用法**

```
barrier.cluster.arrive{.sem}{.aligned};
barrier.cluster.wait{.acquire}{.aligned};

.sem = {.release, .relaxed}
```

**指令描述**

在 cluster 内同步和通信。`.arrive` 标记 warp 到达 barrier，不等待其他 warp；`.wait` 等待 cluster 内所有未退出线程执行 `.arrive`，同时等待本 warp 内所有未退出线程。

cluster 内所有未退出线程都执行 `.arrive` 后 barrier 完成并自动重新初始化；用 `.wait` 检测完成后，线程可以立即再次到达 barrier。每个线程在 barrier 完成前只能到达一次。

`.wait` 完成时，保证 cluster 内所有线程在各自 `.arrive` 之前按程序顺序请求的内存访问（异步操作除外）都已完成并对执行线程可见。对于执行线程在 `.arrive` 之后、`.wait` 之前请求的内存访问，不提供顺序和可见性保证。

`.relaxed` 表示不为此前内存访问提供顺序/可见性保证。`.sem`/`.acquire` 指定内存同步语义；`.arrive` 未指定 `.sem` 时默认 `.release`，`.wait` 未指定 `.acquire` 时默认 `.acquire`。`.aligned` 表示 warp 内所有线程执行同一条 `barrier.cluster` 指令；条件代码中必须保证 warp 内条件相同。

**PTX ISA 注意事项**

PTX ISA 7.8 引入；`.acquire`/`.relaxed`/`.release` 在 8.0 引入。

**目标 ISA 注意事项**

要求 `sm_90` 或更高。

**例子**

```
ld.shared::cluster.u32 r0, [addr];
barrier.cluster.arrive.aligned;
...
barrier.cluster.wait.aligned;
st.shared::cluster.u32 [addr], r1;

@cta0 ld.shared::cluster.u32 r0, [addr];
fence.cluster.acq_rel;
barrier.cluster.arrive.relaxed.aligned;
...
barrier.cluster.wait.aligned;
@cta1 st.shared::cluster.u32 [addr], r1;
```

### 9.7.15.4. Parallel Synchronization and Communication Instructions: membar / fence

`membar`/`fence`：强制内存操作顺序。

**用法**

```
// Thread fence
fence{.sem}.scope;

fence.acquire.sync_restrict::shared::cluster.cluster;
fence.release.sync_restrict::shared::cta.cluster;

fence.op_restrict.release.cluster;

// Proxy fence（双向）
fence.proxy.proxykind;
fence.proxy.proxykind{.sem}.scope;

// Proxy fence（单向）
fence.proxy.to_proxykind::from_proxykind.release.scope;
fence.proxy.to_proxykind::from_proxykind.acquire.scope [addr], size;
fence.proxy.async::generic.acquire.sync_restrict::shared::cluster.cluster;
fence.proxy.async::generic.release.sync_restrict::shared::cta.cluster;
fence.proxy.async::generic.release.sync_restrict::shared::cluster::read.cluster;
fence.proxy.to_proxykind::from_proxykind_fabric.alias.sem_fabric.sys;

fence.alias.sync_restrict::read.release.sys;

// 旧式 membar
membar.level;
membar.proxy.proxykind;

.sem = { .sc, .acq_rel, .acquire, .release };
.scope = { .cta, .cluster, .gpu, .sys };
.level = { .cta, .gl, .sys };
.proxykind = { .alias, .async, .async.global, .async.shared::{cta, cluster} };
.op_restrict = { .mbarrier_init };
.to_proxykind::from_proxykind = {.tensormap::generic};
.to_proxykind::from_proxykind_fabric = {.generic::fabric, .fabric::generic, .fabric::fabric };
.sem_fabric = { .acquire, .release };
```

**指令描述**

`membar` 保证该线程此前请求的内存访问（`ld`、`st`、`atom`、`red`）在指定 level 上完成，之后该线程跟随 `membar` 的内存操作才能执行。level 指定可观察到顺序效果的线程集合。

`fence` 在内存一致性模型下建立该线程内存访问之间的顺序；scope 指定可观察线程集合。`fence.acq_rel` 是轻量 fence，对大多数程序足够；与额外内存操作结合时按 acquire/release 模式同步。未指定 `.sem` 时默认 `.acq_rel`。

`fence.sc` 较慢，在足够位置使用可恢复顺序一致性；足够 scope 的 `fence.sc` 总是按 scope 形成运行时全序。`.op_restrict`/`.sync_restrict` 限制 fence 提供顺序的内存操作类别：

- `.op_restrict = .mbarrier_init`：只作用于同一线程此前对 `.shared::cta` 中 mbarrier 对象的 `mbarrier.init`；
- `.sync_restrict::shared::cta`：`.sem` 必须 `.release`，只作用于 `.shared::cta` 对象上的操作；
- `.sync_restrict::shared::cluster`：`.sem` 必须 `.acquire`，只作用于 `.shared::cluster` 对象上的操作；
- 使用上述 `sync_restrict` 时，`.scope` 必须 `.cluster`；
- `.sync_restrict::shared::cluster::read`：`.sem` 必须 `.release`，只作用于 `.shared::cluster` 对象上的读操作，`.scope` 必须 `.cluster`。

注意：`fence.proxy.async::generic.release.sync_restrict::shared::cluster::read.cluster` 是非累积 fence，不传递地建立 Causality Order。

地址操作数 `addr` 与 `size` 指定内存范围 `[addr, addr+size-1]`，只支持 `size = 128`（常量整数字面量）。无条件使用通用寻址，`addr` 必须落在 global 状态空间，否则行为未定义。

`sm_70` 及更高上，`membar` 是 `fence.sc` 的同义词，level `cta`/`gl`/`sys` 分别对应 scope `cta`/`gpu`/`sys`。`membar.proxy`/`fence.proxy` 在不同代理的内存访问之间建立顺序。

单向 proxy 顺序从 from-proxykind 到 to-proxykind：此前通过 from 的访问排在后续通过 to 的访问之前。双向 proxy 顺序等于两个方向的单向顺序。`.proxykind` 表示 generic proxy 与指定 proxy 之间的双向顺序。双向 proxy fence 不像 release/acquire fence 那样直接同步，而是在单线程内生效，因此没有 `.scope`；其跨代理同步效果按内存一致性模型与其他同步组合。

`.alias` 指通过虚拟别名地址访问同一内存位置；`.async` 指 async proxy 与 generic proxy 之间的顺序，可限定状态空间，未指定时适用于所有状态空间。带 `.release` 的 proxy fence 可形成 release sequence，与包含 `.acquire` proxy fence 的 acquire sequence 同步。`.to_proxykind`/`.from_proxykind` 指定单向顺序。`sync_restrict::read` 构造只 release 此前读的 release pattern。

`sm_70` 及更高上，`membar.proxy` 是 `fence.proxy` 的同义词。

**PTX ISA 注意事项**

`membar.{cta,gl}` 在 1.4 引入；`membar.sys` 在 2.0；`fence` 在 6.0；`membar.proxy`/`fence.proxy` 在 7.5；`.cluster` scope 在 7.8；`.op_restrict`、`fence.proxy.async` 在 8.0；`.to_proxykind::from_proxykind` 在 8.3；`.acquire`/`.release` fence 和 `.sync_restrict` 在 8.6；fabric proxy 在 9.3；`sync_restrict::shared::cluster::read`、alias acquire/release 在 9.4；`fence.alias.sync_restrict::read.release.sys` 在 9.5。

**目标 ISA 注意事项**

`membar.{cta,gl}` 支持所有目标；`membar.sys` 要求 `sm_20`；`fence` 要求 `sm_70`；`membar.proxy` 要求 `sm_60`；`fence.proxy` 要求 `sm_70`；cluster scope、`.op_restrict`、`fence.proxy.async`、单向 proxy、acquire/release fence、`sync_restrict` 要求 `sm_90`；fabric proxy 要求 `sm_100`；alias 相关要求 `sm_90`。

**例子**

```
membar.gl;
membar.cta;
membar.sys;
fence.sc.cta;
fence.sc.cluster;
fence.proxy.alias;
membar.proxy.alias;
fence.mbarrier_init.release.cluster;
fence.proxy.async;
fence.proxy.async.shared::cta;
fence.proxy.async.shared::cluster;
fence.proxy.async.global;

tensormap.replace.tile.global_address.global.b1024.b64 [gbl], new_addr;
fence.proxy.tensormap::generic.release.gpu;
cvta.global.u64 tmap, gbl;
fence.proxy.tensormap::generic.acquire.gpu [tmap], 128;
cp.async.bulk.tensor.1d.shared::cluster.global.tile [addr0], [tmap, {tc0}], [mbar0];

barrier.cluster.wait.acquire;
fence.proxy.async::generic.acquire.sync_restrict::shared::cluster.cluster;

mbarrier.init [bar];
fence.mbarrier_init.release.cluster;
barrier.cluster.arrive.relaxed;

mbarrier.try_wait.relaxed.cluster.shared::cta.b64 complete, [addr], parity;
fence.acquire.sync_restrict::shared::cluster.cluster;

fence.release.sync_restrict::shared::cta.cluster;
mbarrier.arrive.relaxed.cluster.shared::cluster.b64 state, [bar];

fence.proxy.generic::fabric.alias.release.sys;
fence.proxy.fabric::generic.alias.acquire.sys;
```

### 9.7.15.5. Parallel Synchronization and Communication Instructions: atom

`atom`：线程间通信的原子 reduction 操作。

**用法（标量类型）**

```
atom{.sem}{.scope}{.space}.op{.level::cache_hint}.type d, [a], b{, cache_policy};

atom{.sem}{.scope}{.space}.cas.type1 d, [a], b, c;

atom{.sem}{.scope}{.space}.exch{.level::cache_hint}.type2 d, [a], b {, cache_policy};

atom{.sem}{.scope}{.space}.add.noftz{.level::cache_hint}.type3 d, [a], b{, cache_policy};

.space = { .global, .shared{::cta, ::cluster} };
.sem = { .relaxed, .acquire, .release, .acq_rel };
.scope = { .cta, .cluster, .gpu, .sys };
.op = { .and, .or, .xor, .add, .inc, .dec, .min, .max };
.type = { .b32, .b64, .u32, .u64, .s32, .s64, .f32, .f64 };
.type1 = { .b16, .b32, .b64, .b128 };
.type2 = { .b32, .b64, .b128 };
.type3 = { .f16, .f16x2, .bf16, .bf16x2, .f32 };
```

**用法（向量类型）**

```
atom{.sem}{.scope}{.global}.add{.noftz}{.level::cache_hint}.vec_32_bit.f32 d, [a], b{, cache_policy};
atom{.sem}{.scope}{.global}.op.noftz{.level::cache_hint}.vec_16_bit.half_word_type d, [a], b{, cache_policy};
atom{.sem}{.scope}{.global}.op.noftz{.level::cache_hint}.vec_32_bit.packed_type d, [a], b{, cache_policy};

.op = { .add, .min, .max };
.half_word_type = { .f16, .bf16 };
.packed_type = { .f16x2, .bf16x2 };
.vec_16_bit = { .v2, .v4, .v8 }
.vec_32_bit = { .v2, .v4 };
```

**指令描述**

原子地把 `a` 处原值加载到 `d`，与 `b` 做 reduction，把结果写回 `a`。`.cas` 时 `b` 是比较值、`c` 是交换值：相等则写入 `c`，否则不变。

`a` 指定状态空间中的位置；未指定状态空间时使用通用寻址。标量 `atom` 只能用于 global/shared 或指向它们的通用地址；向量 `atom` 只能用于 global 或指向 global 的通用地址。向量 `d`/`b` 是花括号向量表达式，大小等于向量限定符。

`.shared` 未指定子限定符时默认 `::cta`。`.sem` 未指定时默认 `.relaxed`；`.scope` 未指定时默认 `.gpu`。

标量 `atom` 的合法类型/操作组合：

![表 41：标量 atom 的合法类型/操作组合](../../all_in_one/9.5/images/ch09/table-9.7.15-atom-1.png)

向量 `atom` 的合法组合：

![向量 atom 的合法组合](../../all_in_one/9.5/images/ch09/table-9.7.15-atom-2.png)

两个原子操作（`atom`/`red`）只有在各自 scope 都包含对方时才彼此原子；否则每个操作把对方看成一次读加一次依赖写。packed/vector `atom` 访问相邻标量元素，原子性分别保证每个标量元素，整个 `atom` 不保证单次原子。

`sm_6x` 及更早，`.shared` 上的 `atom` 相对普通 store 不保证原子性；程序员需插入 barrier 或使用 `atom.exch`。

整型操作：`.add`、`.inc`、`.dec`、`.min`、`.max`；`.inc`/`.dec` 结果在 `[0..b]`，只支持 `.u32`。浮点操作：`.add`（round to nearest even）、`.min`、`.max`。`atom.add.f32` 未带 `.noftz` 时，在 global memory 上 flush subnormal，在 shared memory 上保留 subnormal；`f16`/`f16x2`/`bf16`/`bf16x2` 的 `.add` 需要 `.noftz`，保留 subnormal。位操作：`.and`、`.or`、`.xor`、`.cas`、`.exch`。

`cache_policy` 需要 `.level::cache_hint`，只支持 global 或指向 global 的通用地址；只是性能提示。

**语义**

```
atomic {
 d = *a;
 *a = (operation == cas) ? operation(*a, b, c)
 : operation(*a, b);
}
where
 inc(r, s) = (r >= s) ? 0 : r+1;
 dec(r, s) = (r==0 || r > s) ? s : r-1;
 exch(r, s) = s;
 cas(r,s,t) = (r == s) ? t : r;
```

**注意事项**

简单 reduction 可以用 sink 目标 `_`。

**PTX ISA 注意事项**

32-bit `atom.global` 在 1.1；`atom.shared`、64-bit global add/cas/exch 在 1.2；`atom.add.f32`、64-bit shared add/cas/exch 在 2.0；64-bit 位操作/min/max 在 3.1；`atom.add.f64` 在 5.0；`.scope` 在 5.0；`.sem` 在 6.0；`f16x2`/`f16`/`bf16` 相关在 6.2/6.3/7.8；`.level::cache_hint` 在 7.4；`.cluster`/`::cta`/`::cluster` 在 7.8；向量类型在 8.1；`.b128` 在 8.3；`.sys`+`.b128` 在 8.4；`.noftz`+`.f32` 在 9.4。

**目标 ISA 注意事项**

`atom.global` 要求 `sm_11`；`atom.shared` 要求 `sm_12`；64-bit global add/cas/exch 要求 `sm_12`；64-bit shared add/cas/exch 要求 `sm_20`；64-bit 位操作/min/max 要求 `sm_32`；`add.f32` 要求 `sm_20`；`add.f64` 要求 `sm_60`；`.scope` 要求 `sm_60`；`.sem` 要求 `sm_70`；通用寻址要求 `sm_20`；`f16x2` 要求 `sm_60`；`f16`/`b16 cas` 要求 `sm_70`；cache_hint 要求 `sm_80`；bf16 要求 `sm_90`；cluster scope、向量、`.b128`、`.noftz.f32` 要求 `sm_90`。

**例子**

```
atom.global.add.s32 d,[a],1;
atom.shared::cta.max.u32 d,[x+4],0;
@p atom.global.cas.b32 d,[p],my_val,my_new_val;
atom.global.sys.add.u32 d, [a], 1;
atom.global.acquire.sys.inc.u32 ans, [gbl], %r0;
atom.add.noftz.f16x2 d, [a], b;
atom.add.noftz.f16 hd, [ha], hb;
atom.global.cas.b16 hd, [ha], hb, hc;
atom.add.noftz.bf16 hd, [a], hb;
atom.add.noftz.bf16x2 bd, [b], bb;
atom.shared::cluster.noftz.f16 hd, [ha], hb;
atom.shared.b128.cas d, a, b, c;
atom.global.b128.exch d, a, b;
atom.global.cluster.relaxed.add.u32 d, [a], 1;
createpolicy.fractional.L2::evict_last.b64 cache_policy, 0.25;
atom.global.add.L2::cache_hint.s32 d, [a], 1, cache_policy;
atom.global.v8.f16.max.noftz {%hd0, %hd1, %hd2, %hd3, %hd4, %hd5, %hd6, %hd7}, [gbl], {%h0, %h1, %h2, %h3, %h4, %h5, %h6, %h7};
atom.global.v4.f32.add {%f0, %f1, %f2, %f3}, [gbl], {%f0, %f1, %f2, %f3};
```

### 9.7.15.6. Parallel Synchronization and Communication Instructions: red

`red`：global/shared memory 上的 reduction 操作。

**用法**

```
red{.sem}{.scope}{.space}.op{.level::cache_hint}.type [a], b{, cache_policy};
red{.sem}{.scope}{.space}.add.noftz{.level::cache_hint}.type1 [a], b{, cache_policy};

.space = { .global, .shared{::cta, ::cluster} };
.sem = { .relaxed, .release };
.scope = { .cta, .cluster, .gpu, .sys };
.op = { .and, .or, .xor, .add, .inc, .dec, .min, .max };
.type = { .b32, .b64, .u32, .u64, .s32, .s64, .f32, .f64 };
.type1 = { .f16, .f16x2, .bf16, .bf16x2, .f32 };

// 向量类型
red{.sem}{.scope}{.global}.add{.noftz}{.level::cache_hint}.vec_32_bit.f32 [a], b{, cache_policy};
red{.sem}{.scope}{.global}.op.noftz{.level::cache_hint}.vec_16_bit.half_word_type [a], b{, cache_policy};
red{.sem}{.scope}{.global}.op.noftz{.level::cache_hint}.vec_32_bit.packed_type [a], b{, cache_policy};
```

**指令描述**

用 `b` 与 `a` 处的值做 reduction，把结果写回 `a`。标量 `red` 只能用于 global/shared 或指向它们的通用地址；向量 `red` 只能用于 global 或指向 global 的通用地址。`.shared` 默认 `::cta`；`.sem` 默认 `.relaxed`；`.scope` 默认 `.gpu`。

标量 `red` 的合法类型/操作组合：

![表 42：标量 red 的合法类型/操作组合](../../all_in_one/9.5/images/ch09/table-9.7.15-red-1.png)

向量 `red` 的合法组合：

![向量 red 的合法组合](../../all_in_one/9.5/images/ch09/table-9.7.15-red-2.png)

原子性、packed/vector 元素级原子性、`sm_6x` 及更早 shared 的限制与 `atom` 相同。整型/浮点位操作的描述也与 `atom` 对应：`.inc`/`.dec` 只支持 `.u32`；浮点 `.add` round to nearest even；`f16`/`bf16` add 需要 `.noftz`。

`cache_policy` 需要 `.level::cache_hint`，只支持 global 或指向 global 的通用地址；只是性能提示。

**语义**

```
*a = operation(*a, b);

where
 inc(r, s) = (r >= s) ? 0 : r+1;
 dec(r, s) = (r==0 || r > s) ? s : r-1;
```

**PTX ISA 注意事项**

PTX ISA 1.2 引入；`red.add.f32`、shared add.u64 在 2.0；64-bit 位/min/max 在 3.1；`add.f64` 在 5.0；`.scope` 在 5.0；`.sem` 在 6.0；f16/bf16 相关在 6.2/6.3/7.8；cache_hint 在 7.4；`.cluster`/子限定符在 7.8；向量类型在 8.1；`.noftz.f32` 在 9.4。

**目标 ISA 注意事项**

`red.global` 要求 `sm_11`；`red.shared` 要求 `sm_12`；global add.u64 要求 `sm_12`；shared add.u64 要求 `sm_20`；64-bit 位/min/max 要求 `sm_32`；`add.f32` 要求 `sm_20`；`add.f64` 要求 `sm_60`；`.scope` 要求 `sm_60`；`.sem` 要求 `sm_70`；cache_hint 要求 `sm_80`；bf16 要求 `sm_90`；cluster/向量/`.noftz.f32` 要求 `sm_90`。

**例子**

```
red.global.add.s32 [a],1;
red.shared::cluster.max.u32 [x+4],0;
@p red.global.and.b32 [p],my_val;
red.global.sys.add.u32 [a], 1;
red.global.acquire.sys.add.u32 [gbl], 1;
red.add.noftz.f16x2 [a], b;
red.add.noftz.bf16 [a], hb;
red.global.v8.f16.add.noftz [gbl], {%h0, %h1, %h2, %h3, %h4, %h5, %h6, %h7};
red.global.v4.f32.add [gbl], {%f0, %f1, %f2, %f3};
```

### 9.7.15.7. Parallel Synchronization and Communication Instructions: red.async

`red.async`：异步 reduction。

**用法**

```
red.async.sem.scope{.ss}.completion_mechanism.op.type [a], b, [mbar];

.sem = { .relaxed };
.scope = { .cluster };
.ss = { .shared::cluster };
.op = { .inc, .dec, .min, .max, .and, .or, .xor, .add };
.type = { .u32, .s32, .b32, .u64 };
.completion_mechanism = { .mbarrier::complete_tx::bytes };

red.async{.mmio}.sem.scope{.ss}.add.type [a], b;

.sem = { .release };
.scope = { .gpu, .sys };
.ss = { .global };
.type = { .u32, .s32, .u64, .s64 };
```

**指令描述**

非阻塞指令，用 `b` 与 `a` 处的值做 `.op` 指定的异步 reduction，在 generic proxy 中执行。

`.mmio` 表示 mmio 操作；`.sem` 指定内存序；`.scope` 指定可直接同步的线程集合；`.ss` 指定目标和 mbarrier 的状态空间；未指定时使用通用寻址。`.completion_mechanism` 指定完成观察机制：`.mbarrier::complete_tx::bytes` 在完成时对 mbar 执行 complete-tx，completeCount 为写入字节数；未指定时同步到 CTA 结束。mbarrier 通过 generic-proxy 访问。

`.sem = .relaxed` 时：reduction 是 relaxed 内存操作；mbarrier complete-tx 具有 `.cluster` 作用域 release 语义；`a` 与 mbar 的 shared 地址必须属于同一 CTA，且该 CTA 不同于执行线程但位于同一 cluster；不能指定 `.mmio`；`.ss` 必须 `.shared::cluster`；通用地址必须落在 `.shared::cluster` 窗口；`.completion_mechanism` 若指定必须为 `.mbarrier::complete_tx::bytes`，未指定时默认该值。

`.sem = .release` 时：reduction 是 `.scope` 指定作用域上的强 release 操作；`.mmio` 时 `.scope` 必须 `.sys`；`.ss` 必须 `.global`；通用地址必须落在 global 窗口；不能指定 `.completion_mechanism`。

**PTX ISA 注意事项**

PTX ISA 8.1 引入；`.mmio`/`.release`/global/`gpu`/`sys` 在 8.7 引入。

**目标 ISA 注意事项**

要求 `sm_90`；`.mmio`/`.release`/global/gpu/sys 要求 `sm_100`。

**例子**

```
red.async.relaxed.cluster.shared::cluster.mbarrier::complete_tx::bytes.min.u32 [addr], b, [mbar_addr];
red.async.release.sys.global.add.u32 [addr], b;
```

### 9.7.15.8. Parallel Synchronization and Communication Instructions: multimem.red.async

`multimem.red.async`：对 multimem 地址做带 release 序的异步 reduction。

**用法**

```
multimem.red.async.sem.scope{.ss}.op.type [a], b;

.sem = { .release };
.scope = { .gpu, .sys };
.ss = { .global };
.op = { .add };
.type = { .u32, .s32, .u64 };
```

**指令描述**

非阻塞指令，用 `b` 与 multimem 地址 `a` 所指各 GPU 内存位置的值做 `.op` 异步 reduction。`a` 必须是 multimem 地址，否则行为未定义。

`.sem` 指定内存序，`.scope` 指定可直接同步的线程集合；reduction 是 `.scope` 作用域上的强 release 操作。`.ss` 若指定必须 `.global`；未指定时通用寻址，地址必须落在 global 窗口。`.type` 指定 `b` 的类型。

**PTX ISA 注意事项**

PTX ISA 9.3 引入。

**目标 ISA 注意事项**

要求 `sm_100` 或更高。

**例子**

```
multimem.red.async.release.gpu.global.add.u32 [mm_addr], src_u32;
multimem.red.async.release.sys.add.s32 [mm_addr], src_s32;
multimem.red.async.release.gpu.global.add.u64 [mm_addr], src_u64;
```

### 9.7.15.9. Parallel Synchronization and Communication Instructions: vote (deprecated)

`vote`：跨线程组投票（已弃用）。

**用法**

```
vote.mode.pred d, {!}a;
vote.ballot.b32 d, {!}a;

.mode = { .all, .any, .uni };
```

**弃用/移除说明**

不带 `.sync` 的 `vote` 在 PTX ISA 6.0 弃用；对 `.target` 低于 `sm_70` 的支持可能移除。对 `.target sm_70` 或更高，6.4 已移除。

**指令描述**

对 warp 内所有 active 线程的源谓词做 reduction，目标谓词值在 warp 内所有线程相同：

- `.all`：所有 active 线程源谓词为 True；取反源谓词可计算 `.none`；
- `.any`：存在 active 线程源谓词为 True；取反可计算 `.not_all`；
- `.uni`：所有 active 线程源谓词值相同；取反仍为 `.uni`。

`vote.ballot.b32` 把每个线程的谓词复制到目标寄存器对应 lane id 的 bit 位置；inactive 线程贡献 0。

**PTX ISA 注意事项**

1.2 引入；6.0 弃用，改用 `vote.sync`；6.4 起对 `.target sm_70` 或更高不支持。

**目标 ISA 注意事项**

`vote` 要求 `sm_12`；`vote.ballot.b32` 要求 `sm_20`；从 PTX ISA 6.4 起 `sm_70` 或更高不支持。

**例子**

```
vote.all.pred p,q;
vote.uni.pred p,q;
vote.ballot.b32 r1,p;
```

### 9.7.15.10. Parallel Synchronization and Communication Instructions: vote.sync

`vote.sync`：跨线程组投票（同步版本）。

**用法**

```
vote.sync.mode.pred d, {!}a, membermask;
vote.sync.ballot.b32 d, {!}a, membermask;

.mode = { .all, .any, .uni };
```

**指令描述**

使执行线程等待 `membermask` 对应的所有未退出线程执行具有相同限定符和 `membermask` 的 `vote.sync` 后再继续。`membermask` 是 32-bit 整数，bit 对应 laneid；`a` 是谓词寄存器。

mode 形式对 `membermask` 内所有未退出线程的源谓词做 reduction，目标 `d` 是谓词，值在 `membermask` 内相同。`.all`/`.any`/`.uni` 语义与 `vote` 相同。

ballot 形式 `d` 为 `.b32`，把每个线程的谓词复制到对应 lane id 的 bit；不在 `membermask` 中的线程贡献 0。执行线程不在 `membermask` 中时行为未定义。

注意：`.target sm_6x` 或更低时，`membermask` 内所有线程必须以收敛方式执行同一条 `vote.sync`，且执行时只有属于某个 `membermask` 的线程可以 active。

**PTX ISA 注意事项**

PTX ISA 6.0 引入。

**目标 ISA 注意事项**

要求 `sm_30` 或更高。

**例子**

```
vote.sync.all.pred p,q,0xffffffff;
vote.sync.ballot.b32 r1,p,0xffffffff;
```

### 9.7.15.11. Parallel Synchronization and Communication Instructions: match.sync

`match.sync`：在 warp 内广播并比较一个值。

**用法**

```
match.any.sync.type d, a, membermask;
match.all.sync.type d[|p], a, membermask;

.type = { .b32, .b64 };
```

**指令描述**

使执行线程等待 `membermask` 内所有未退出线程执行具有相同限定符和 `membermask` 的 `match.sync` 后再继续。`membermask` 是 32-bit 整数，bit 对应 laneid。

`match.sync` 在 `membermask` 内所有未退出线程之间广播并比较 `a`，按 mode 设置 `d` 和可选谓词 `p`。`a` 具有指令类型，`d` 为 `.b32`，是 bit 对应 laneid 的 32-bit mask。

- `.all`：如果 `membermask` 内所有未退出线程的 `a` 相同，`d` 设为这些线程的 mask，否则 `d = 0`；可选 `p` 在全部相同时为 True，否则 False。任一目标可用 sink `_`；
- `.any`：`d` 设为 `membermask` 内与 `a` 值相同的未退出线程 mask。

执行线程不在 `membermask` 中时行为未定义。

**PTX ISA 注意事项**

PTX ISA 6.0 引入。

**目标 ISA 注意事项**

要求 `sm_70` 或更高。

**例子**

```
match.any.sync.b32 d, a, 0xffffffff;
match.all.sync.b64 d|p, a, mask;
```

### 9.7.15.12. Parallel Synchronization and Communication Instructions: activemask

`activemask`：查询 warp 内的 active 线程。

**用法**

```
activemask.b32 d;
```

**指令描述**

查询执行 warp 中被谓词选中的 active 线程，把 32-bit mask 写入 `d`，bit 对应 laneid。active 线程贡献 1；已退出、inactive 或被谓词关闭的线程贡献 0。

**PTX ISA 注意事项**

PTX ISA 6.2 引入。

**目标 ISA 注意事项**

要求 `sm_30` 或更高。

**例子**

```
activemask.b32 %r1;
```

### 9.7.15.13. Parallel Synchronization and Communication Instructions: redux.sync

`redux.sync`：对线程组内每个被谓词选中的 active 线程的数据做 reduction。

**用法**

```
redux.sync.op.type dst, src, membermask;
.op = {.add, .min, .max}
.type = {.u32, .s32}

redux.sync.op.b32 dst, src, membermask;
.op = {.and, .or, .xor}

redux.sync.op{.abs.}{.NaN}.f32 dst, src, membermask;
.op = { .min, .max }
```

**指令描述**

使执行线程等待 `membermask` 内所有未退出线程执行具有相同限定符和 `membermask` 的 `redux.sync` 后再继续。`membermask` 是 32-bit 整数，bit 对应 laneid。

对 `membermask` 内所有未退出线程的 32-bit 源寄存器 `src` 做 `.op` reduction，结果写入 32-bit `dst`。`.add` 结果截断到 32 bit。`.f32` 中 `+0.0 > -0.0`。`.abs` 用输入绝对值做 reduction；`.NaN` 时任一参与线程输入为 NaN 则结果为 canonical NaN；未指定 `.NaN` 时只考虑非 NaN 值，所有输入都是 NaN 时结果为 canonical NaN。

执行线程不在 `membermask` 中时行为未定义。

**PTX ISA 注意事项**

PTX ISA 7.0 引入；`.f32`、`.abs`、`.NaN` 在 8.6 引入。

**目标 ISA 注意事项**

要求 `sm_80`；`.f32` 要求 `sm_100a`，8.8 起支持 `sm_100f`；`.abs`/`.NaN` 要求 `sm_100a`，8.8 起支持同 family 的 `sm_100f` 或更高。

**例子**

```
.reg .b32 dst, src, init, mask;
redux.sync.add.s32 dst, src, 0xff;
redux.sync.xor.b32 dst, src, mask;
redux.sync.min.abs.NaN.f32 dst, src, mask;
```

### 9.7.15.14. Parallel Synchronization and Communication Instructions: griddepcontrol

`griddepcontrol`：控制 dependent grid 的执行。

**用法**

```
griddepcontrol.action;

.action = { .launch_dependents, .wait }
```

**指令描述**

`.launch_dependents` 表示 runtime 指定为响应该指令的 dependent grid 可以在当前 grid 内所有其他 CTA 发出同一指令或完成后被调度。dependent 可能早于当前 grid 完成启动，但不保证。当前 CTA 内线程重复调用该指令，第一次之后没有额外效果。程序顺序中位于 `.launch_dependents` 之前的 release fence，在以下情况与 dependent grid 的开始同步：两个 grid 有相同内存同步域且 fence scope 为 gpu，或 fence scope 为 sys。

`.wait` 使执行线程等待所有 in-flight prerequisite grid 完成，且其内存操作已执行并对当前 grid 可见。

注意：如果 prerequisite grid 使用 `.launch_dependents`，dependent grid 必须使用 `.wait` 以保证功能正确。

**PTX ISA 注意事项**

PTX ISA 7.8 引入。

**目标 ISA 注意事项**

要求 `sm_90` 或更高。

**例子**

```
griddepcontrol.launch_dependents;
griddepcontrol.wait;
```

### 9.7.15.15. Parallel Synchronization and Communication Instructions: elect.sync

`elect.sync`：从一组线程中选出一个 leader。

**用法**

```
elect.sync d|p, membermask;
```

**指令描述**

从 `membermask` 指定的线程中选出一个被谓词选中的 active leader，leader 的 laneid 写入 32-bit `d`，`d` 可用 sink `_`。目标谓词 `p` 对 leader 为 True，其他线程为 False。

`membermask` 是 32-bit 整数，指定参与选举的线程；执行线程不在其中时行为未定义。leader 选举是确定性的：相同 `membermask` 每次都选出同一个 leader。

必须指定 `.sync`，表示执行线程等待 `membermask` 内所有线程执行 `elect` 后再继续。

**PTX ISA 注意事项**

PTX ISA 8.0 引入。

**目标 ISA 注意事项**

要求 `sm_90` 或更高。

**例子**

```
elect.sync %r0|%p0, 0xffffffff;
```

### 9.7.15.16. Parallel Synchronization and Communication Instructions: mbarrier

mbarrier 是创建在 shared memory 中的 barrier，支持：

- 同步 CTA 内任意线程子集；
- cluster 内跨 CTA 的单向线程同步。线程只能对 `.shared::cluster` 中的 mbarrier 执行 arrive，不能执行 `*_wait`；
- 等待线程发起的异步内存操作完成，并使其对其他线程可见。

mbarrier 对象是内存中的 opaque 对象，用以下指令初始化和失效：

```
mbarrier.init
mbarrier.inval
```

支持的操作：

```
mbarrier.expect_tx
mbarrier.complete_tx
mbarrier.arrive
mbarrier.arrive_drop
mbarrier.test_wait
mbarrier.try_wait
mbarrier.pending_count
mbarrier.check_layout
cp.async.mbarrier.arrive
```

对未初始化 mbarrier 执行除 `mbarrier.init` 外的任何 mbarrier 操作，行为未定义；对已初始化 mbarrier 执行非 mbarrier 操作或 `mbarrier.init`，行为未定义。

与每 CTA 只能访问有限 barrier 的 `bar{.cta}`/`barrier{.cta}` 不同，mbarrier 对象由用户定义，只受可用 shared memory 总量限制。mbarrier 操作允许线程在到达 mbarrier 后、等待完成前做有用工作。

#### 9.7.15.16.1. Size and alignment of mbarrier object

mbarrier 对象是 opaque 对象，类型和对齐要求如下：

![mbarrier 对象大小/对齐](../../all_in_one/9.5/images/ch09/table-9.7.15-mbarrier-size.png)

#### 9.7.15.16.2. Layouts of the mbarrier object

mbarrier 支持两种布局：`.layout::v0`、`.layout::v1`。布局可在创建时指定；可跟踪的异步操作取决于布局。

#### 9.7.15.16.3. Contents of the mbarrier object

无论布局，mbarrier 都跟踪：

- 当前 primary/conditional phase；
- 当前 phase 的 pending arrivals 计数；
- 下一 phase 的 expected arrivals 计数；
- 当前 phase 跟踪的 pending 异步内存操作（transaction）计数，即 tx-count。

`.layout::v1` 还额外跟踪每个 primary phase 对应的 payload report。mbarrier 按 phase 序列推进，每个 phase 由线程执行预期数量的 arrive-on 定义。各计数的合法范围取决于布局，见表 43：

![表 43：mbarrier 计数范围](../../all_in_one/9.5/images/ch09/table-9.7.15-mbarrier-counts.png)

#### 9.7.15.16.4. Lifecycle of the mbarrier object

mbarrier 使用前必须初始化，用于同步线程、跟踪异步内存操作，可以连续执行多次同步。要复用其内存（包括创建另一个 mbarrier），必须先 `mbarrier.inval` 失效。

#### 9.7.15.16.5. Phases of the mbarrier object

**Primary phase：** mbarrier 已用于同步线程和异步操作的次数。每个 primary phase `{0,1,2,...}` 中，线程按程序顺序执行 arrive-on 完成当前 phase，并执行 `test_wait`/`try_wait` 检查完成。当前 primary phase 完成后 mbarrier 自动重新初始化，可立即用于下一 phase。当前 primary phase 未完成时，之前所有 primary phase 已完成。每个 primary phase 至少要有一个 `test_wait`/`try_wait` 返回 True（`waitComplete`），才能进入下一 phase 的 arrive-on。

**Conditional phase：** primary phase 在 arrival 和 tx-count 更新完成后推进；conditional phase 在 primary phase 推进、且没有被 report-on 标记的异步操作阻止时推进。`.layout::v0` 不跟踪可能阻止 conditional phase 的异步操作，因此两个 phase 同步推进（要么都推进，要么都不推进）。`.layout::v1` 支持通过 report-on 阻止 conditional phase：primary 推进但 conditional 不推进时 payload report 非零；conditional 推进时 payload report 为零。mbarrier 在当前 primary phase 完成后自动重新初始化。

#### 9.7.15.16.6. Tracking asynchronous operations by the mbarrier object

从 Hopper（`sm_9x`）开始，mbarrier 支持 tx-count，用于跟踪异步内存操作/transaction 完成。tx-count 以异步内存操作指定的单位，记录尚未完成的异步 transaction 数。

当前 phase 的 tx-count 必须设为要跟踪的异步操作总量。每个异步操作完成时，会对 mbarrier 执行 complete-tx，推动 phase 完成。

**expect-tx：** 带 `expectCount`，把 tx-count 增加 `expectCount`，使当前 phase 预期并跟踪更多异步 transaction。

**complete-tx：** 带 `completeCount`，执行：

1. 发出 mbarrier signaling，tx-count 减去 `completeCount`；
2. 若当前 phase 完成，则 mbarrier 转到下一 phase。

#### 9.7.15.16.7. Tracking successful completion of an operation using the mbarrier object

`.layout::v1` 可以跟踪阻止 conditional phase 推进的异步操作，并在完成时通过 payload report 提供额外信息。`mbarrier.test_wait`/`try_wait` 带 `.phase_type::primary` 可观察 primary phase 完成和 payload report；payload report 由 `reportPredicate` 和 `reportValue` 组成。conditional phase 要推进，整个 payload report 必须为零。`reportPredicate` 为零时 `reportValue` 保证为零，conditional phase 已推进。带 `.phase_type::conditional` 的 wait 可观察 conditional phase 推进（即 payload report 为零）。

#### 9.7.15.16.8. Phase Completion of the mbarrier object

当前 primary phase 完成条件：

- pending arrivals 计数为 0；
- tx-count 为 0。

当前 conditional phase 完成条件：

- pending arrivals 为 0；
- tx-count 为 0；
- 若布局为 `.layout::v1`，primary phase 对应的 payload report 为零。

Phase transition：`.layout::v0` 完成当前 phase 时，原子地转到下一 primary/conditional phase，并把 pending arrival 计数重置为 expected arrival 计数。`.layout::v1` 完成时，原子地：若当前 primary phase 的 payload report 为零则推进 conditional phase；转到下一 primary phase；下一 primary phase 的 payload report 重置为零；pending arrival 计数重置为 expected arrival 计数。

#### 9.7.15.16.9. Arrive-on operation on mbarrier object

带可选 `count` 的 arrive-on 包括：

1. mbarrier signaling：通知执行线程到达，或通知异步指令完成其发起的 arrive-on；pending arrival 计数减去 `count`，未指定时默认 1；
2. 若当前 phase 完成，mbarrier 转下一 phase。

#### 9.7.15.16.10. Report-on operation on mbarrier object

report-on 通知异步操作的杂项信息（如错误、警告或其他额外信息），写入 payload report。可能发出 report-on 的异步操作包括：

- 指定 `.report_mechanism` 且不是 `.mbarrier::report::disabled` 的 `cp.async.bulk`/`cp.async.bulk.tensor`；
- fabric 操作：`fabric.try_get`、`fabric.try_put`、`fabric.try_red`、`fabric.try_pullred`、`fabric.try_get.async.tensor`、`fabric.try_put.async.tensor`、`fabric.try_red.async.tensor`。

#### 9.7.15.16.11. mbarrier support with shared memory

不同 shared memory 位置上的 mbarrier 对象对各操作的支持如下：

![mbarrier shared memory 支持](../../all_in_one/9.5/images/ch09/table-9.7.15-mbarrier-smem.png)

#### 9.7.15.16.12. Parallel Synchronization and Communication Instructions: mbarrier.init

`mbarrier.init`：初始化 mbarrier 对象。

**用法**

```
mbarrier.init{.layout}{.shared{::cta}}.b64 [addr], count;

.layout = { .layout::v0, .layout::v1 }
```

**指令描述**

用 32-bit 无符号 `count` 初始化 `addr` 处的 mbarrier。`.layout` 指定布局，未指定时初始化 `.layout::v0`。

`count` 合法范围：`.layout::v0` 为 `[1, 2^20 - 1]`；`.layout::v1` 为 `[1, 2^9 - 1]`。

初始化后：primary/conditional phase 为 0；expected/pending arrival 计数为 `count`；tx-count 为 0；`.layout::v1` 的 primary phase payload report 为 0。

未指定状态空间时使用通用寻址；`addr` 不在 `.shared::cta` 窗口内时行为未定义。对已有有效 mbarrier 的内存执行 `mbarrier.init` 行为未定义；复用前必须先 `mbarrier.inval`。

**PTX ISA 注意事项**

PTX ISA 7.0 引入；`::cta` 在 7.8 引入；`.layout` 在 9.3 引入。

**目标 ISA 注意事项**

要求 `sm_80`；`.layout` 要求 `sm_90`。

**例子**

```
.shared .b64 shMem, shMem2, shMem3;
.reg .b64 addr;
.reg .b32 %r1;

cvta.shared.u64 addr, shMem2;
mbarrier.init.b64 [addr], %r1;
bar.cta.sync 0;

mbarrier.init.shared::cta.b64 [shMem], 12;
mbarrier.init.layout::v1.shared::cta.b64 [shMem3], 4;
bar.sync 0;
```

#### 9.7.15.16.13. Parallel Synchronization and Communication Instructions: mbarrier.inval

`mbarrier.inval`：使 mbarrier 对象失效。

**用法**

```
mbarrier.inval{.shared{::cta}}.b64 [addr];
```

**指令描述**

使 `addr` 处的 mbarrier 失效，支持所有布局。复用其内存前必须先失效；对不包含有效 mbarrier 的内存执行除 `mbarrier.init` 外的操作，行为未定义。

未指定状态空间时使用通用寻址；地址不在 `.shared::cta` 窗口内时行为未定义。

**PTX ISA 注意事项**

PTX ISA 7.0 引入；`::cta` 在 7.8 引入。

**目标 ISA 注意事项**

要求 `sm_80`。

**例子**

```
.shared .b64 shmem;
.reg .b64 addr;
.reg .b32 %r1;
.reg .pred t0;

bar.sync 0;
@t0 mbarrier.init.b64 [addr], %r1;
bar.sync 0;
@t0 mbarrier.inval.b64 [addr];

bar.cta.sync 0;
mbarrier.init.shared.b64 [shmem], 12;
bar.cta.sync 0;
@t0 mbarrier.inval.shared.b64 [shmem];

bar.cta.sync 0;
st.shared.b64 [shmem], ...;

bar.cta.sync 0;
@t0 mbarrier.init.shared.b64 [shmem], 24;
```

#### 9.7.15.16.14. Parallel Synchronization and Communication Instructions: mbarrier.expect_tx

`mbarrier.expect_tx`：对 mbarrier 执行 expect-tx。

**用法**

```
mbarrier.expect_tx{.sem.scope}{.space}.b64 [addr], txCount;

.sem = { .relaxed }
.scope = { .cta, .cluster }
.space = { .shared{::cta} }

mbarrier.expect_tx{.sem.scope}{.space}{.multicast}.b64 [addr], txCount{, ctaMask};

.sem = { .relaxed }
.scope = { .cta, .cluster }
.space = { .shared::cluster }
.multicast = { .multicast::cluster::32b }
```

**指令描述**

对 `addr` 处的 mbarrier 执行 expect-tx，`txCount` 是 `expectCount`。未指定状态空间时使用通用寻址；地址不在 `.shared::cta`/`.shared::cluster` 窗口内时行为未定义。

`.sem`/`.scope` 必须一起指定；`.relaxed` 不提供内存序/可见性保证。`.multicast::cluster::32b` 允许从 cluster 内多个 CTA 的 shared memory 对 mbarrier 执行 expect-tx；`ctaMask` 每个 bit 对应目标 CTA 的 `%cluster_ctarank`，操作 multicast 到各目标 CTA 中与 `addr` 相同的 CTA 相对偏移。

**PTX ISA 注意事项**

PTX ISA 8.0 引入；`.multicast::cluster::32b` 在 9.4 引入。

**目标 ISA 注意事项**

要求 `sm_90`；`.multicast::cluster::32b` 支持同 family 的 `sm_107f` 或更高。

**例子**

```
mbarrier.expect_tx.b64 [addr], 32;
mbarrier.expect_tx.relaxed.cta.shared.b64 [mbarObj1], 512;
mbarrier.expect_tx.relaxed.cta.shared::cluster.multicast::cluster::32b.b64 [mbarObj3], 512, 0x3;
```

#### 9.7.15.16.15. Parallel Synchronization and Communication Instructions: mbarrier.complete_tx

`mbarrier.complete_tx`：对 mbarrier 执行 complete-tx。

**用法**

```
mbarrier.complete_tx{.sem.scope}{.space}.b64 [addr], txCount;

.sem = { .relaxed }
.scope = { .cta, .cluster }
.space = { .shared{::cta} }

mbarrier.complete_tx{.sem.scope}{.space}{.multicast}.b64 [addr], txCount {, ctaMask};

.sem = { .relaxed }
.scope = { .cta, .cluster }
.space = { .shared::cluster }
.multicast = { .multicast::cluster::32b }
```

**指令描述**

对 `addr` 处的 mbarrier 执行 complete-tx，`txCount` 是 `completeCount`。该指令不涉及异步内存操作，只模拟异步操作完成及其对 mbarrier 的信号效果。

未指定状态空间时使用通用寻址。`.sem`/`.scope` 必须一起指定，`.relaxed` 不提供内存序/可见性。`.multicast::cluster::32b` 允许从 cluster 内多个 CTA 的 shared memory 执行 complete-tx，`ctaMask` 语义与 `expect_tx` 相同。

**PTX ISA 注意事项**

PTX ISA 8.0 引入；`.multicast::cluster::32b` 在 9.4 引入。

**目标 ISA 注意事项**

要求 `sm_90`；multicast 支持同 family 的 `sm_107f` 或更高。

**例子**

```
mbarrier.complete_tx.b64 [addr], 32;
mbarrier.complete_tx.shared.b64 [mbarObj1], 512;
mbarrier.complete_tx.relaxed.cta.b64 [addr2], 32;
mbarrier.complete_tx.relaxed.cta.shared::cluster.multicast::cluster::32b.b64 [addr3], 512, mask;
```

#### 9.7.15.16.16. Parallel Synchronization and Communication Instructions: mbarrier.arrive

`mbarrier.arrive`：对 mbarrier 执行 arrive-on。

**用法**

```
mbarrier.arrive{.sem.scope}{.shared{::cta}}.b64 state, [addr]{, count};
mbarrier.arrive{.sem.scope}{.shared::cluster}{.multicast}.b64 _, [addr] {,count} {, ctaMask};
mbarrier.arrive.expect_tx{.sem.scope}{.shared{::cta}}.b64 state, [addr], txCount;
mbarrier.arrive.expect_tx{.sem.scope}{.shared::cluster}{.multicast}.b64 _, [addr], txCount {, ctaMask};
mbarrier.arrive.noComplete{.release.cta}{.shared{::cta}}.b64 state, [addr], count;

.sem = { .release, .relaxed }
.scope = { .cta, .cluster }
.multicast = { .multicast::cluster::32b }
```

**指令描述**

对 `addr` 处 mbarrier 执行 arrive-on，`count` 是 arrive 的 count。未指定状态空间时使用通用寻址；地址不在 `.shared::cta` 窗口内时行为未定义。

`.expect_tx` 表示在 arrive-on 前先执行 expect-tx，`txCount` 是 `expectCount`；同时指定 `.arrive` 与 `.expect_tx` 时 arrive count 默认为 1。

带 `.noComplete` 的 arrive 不得使 mbarrier 完成当前 phase，否则行为未定义。`count` 必须在 mbarrier 计数范围内。对 `sm_8x`，指定 `count` 时必须用 `.noComplete`。

对 `.shared::cta` 中的 mbarrier，arrive 在 `state` 返回 opaque 64-bit 寄存器，捕获 arrive 前的 phase；内容由实现定义，可用 `_`。对 `.shared::cluster` 但不在 `.shared::cta` 的 mbarrier，不能返回值，目标必须用 `_`。

`.sem` 未指定时默认 `.release`；`.relaxed` 不提供内存序/可见性。`.scope` 未指定时默认 `.cta`；`.shared::<scope>` 表示 mbarrier 所在状态空间。`.sem`/`.scope` 必须一起指定。

`.multicast::cluster::32b` 允许从 cluster 内多个 CTA 的 shared memory 执行 arrive-on 和可选 expect-tx；`ctaMask` 每个 bit 对应目标 CTA 的 `%cluster_ctarank`，操作 multicast 到各目标 CTA 中与 `addr` 相同的偏移。

**PTX ISA 注意事项**

PTX ISA 7.0 引入；`_` 目标在 7.1；`::cta` 在 7.8；不带 `.noComplete` 的 count 在 7.8；`::cluster`、`.expect_tx`、`.scope`/`.sem` 在 8.0；`.relaxed` 在 8.6；`.multicast::cluster::32b` 在 9.4。

**目标 ISA 注意事项**

要求 `sm_80`；不带 `.noComplete` 的 count、`.expect_tx`、`::cluster`、`.cluster` scope、`.relaxed` 要求 `sm_90`；multicast 支持同 family 的 `sm_107f` 或更高。

**例子**

```
mbarrier.arrive.shared.b64 %r0, [shMem];
mbarrier.arrive.shared::cta.b64 %r0, [shMem2];
mbarrier.arrive.release.cta.shared::cluster.b64 _, [remoteAddr32];
mbarrier.arrive.release.cluster.b64 _, [remoteAddr64], cnt;
mbarrier.arrive.expect_tx.release.cluster.b64 _, [remoteAddr64], tx_count;
mbarrier.arrive.noComplete.b64 %r1, [addr], 2;
mbarrier.arrive.relaxed.cta.b64 %r2, [addr], 4;
mbarrier.arrive.release.cta.shared::cluster.multicast::cluster::32b.b64 _, [remoteAddr32], 0xa;
```

#### 9.7.15.16.17. Parallel Synchronization and Communication Instructions: mbarrier.arrive_drop

`mbarrier.arrive_drop`：减少 mbarrier 的 expected count 并执行 arrive-on。

**用法**

```
mbarrier.arrive_drop{.sem.scope}{.shared{::cta}}.b64 state, [addr] {, count};
mbarrier.arrive_drop{.sem.scope}{.shared::cluster}{.multicast}.b64 _, [addr] {, count} {, ctaMask};
mbarrier.arrive_drop.expect_tx{.sem.scope}{.shared{::cta}}.b64 state, [addr], tx_count;
mbarrier.arrive_drop.noComplete{.release.cta}{.shared{::cta}}.b64 state, [addr], count;

.sem = { .release, .relaxed }
.scope = { .cta, .cluster }
.multicast = { .multicast::cluster::32b }
```

**指令描述**

执行：

1. 把 mbarrier 的 expected arrival count 减去 `count`（未指定时默认 1），该减少对后续所有 phase 生效；若减少后 expected arrivals 为 0，行为未定义；
2. 对 mbarrier 执行 arrive-on，`count` 是 arrive 的 count。

`.expect_tx` 表示在 arrive_drop（减少计数并 arrive）之前先执行 expect-tx。带 `.release` 的 arrive_drop 形成 release pattern，与 acquire pattern 同步。`.sem` 默认 `.release`；`.relaxed` 不提供内存序。`.scope` 默认 `.cta`。

带 `.noComplete` 时不得完成 mbarrier。`count` 必须在范围内；`sm_8x` 指定 count 时必须 `.noComplete`。希望退出或不再参与 arrive 的线程可以用 arrive_drop 把自己从 mbarrier 中移除。

返回值/`_`、`shared::cluster` 限制、`multicast::cluster::32b` 语义与 `mbarrier.arrive` 相同。

**PTX ISA 注意事项**

PTX ISA 7.0 引入；`::cta`、不带 `.noComplete` 的 count 在 7.8；`.expect_tx`、`::cluster`、`.scope`/`.sem` 在 8.0；`.relaxed` 在 8.6；multicast 在 9.4。

**目标 ISA 注意事项**

要求 `sm_80`；count without `.noComplete`、`.expect_tx`、`.cluster`、`.relaxed` 要求 `sm_90`；multicast 支持同 family 的 `sm_107f` 或更高。

**例子**

```
@p mbarrier.arrive_drop.shared.b64 _, [shMem];
@p exit;
@p2 mbarrier.arrive_drop.noComplete.shared.b64 _, [shMem], %a;
@p2 exit;

mbarrier.arrive_drop.shared::cluster.multicast::cluster::32b.b64 _, [addr], mask;
mbarrier.arrive_drop.expect_tx.shared::cta.relaxed.cluster.b64 state, [addr], tx_count;
```

#### 9.7.15.16.18. Parallel Synchronization and Communication Instructions: cp.async.mbarrier.arrive

`cp.async.mbarrier.arrive`：让 mbarrier 跟踪执行线程此前发起的所有 `cp.async`。

**用法**

```
cp.async.mbarrier.arrive{.noinc}{.shared{::cta}}.b64 [addr];
```

**指令描述**

当执行线程此前发起的全部 `cp.async` 完成时，系统对 `addr` 处的 mbarrier 触发 arrive-on；该 arrive-on 相对于 `cp.async.mbarrier.arrive` 的执行是异步的。

未指定 `.noinc` 时，mbarrier 的 pending count 先加 1，再执行异步 arrive-on，因此当前 phase 的净变化为 0。加 1 后 pending count 不能超过 mbarrier 计数上限，否则行为未定义。

指定 `.noinc` 时不做加 1，因此异步 arrive-on 的 pending count 减 1 必须在 mbarrier 初始化时计入。

未指定状态空间时使用通用寻址；地址不在 `.shared::cta` 窗口内时行为未定义。

**PTX ISA 注意事项**

PTX ISA 7.0 引入；`::cta` 在 7.8 引入。

**目标 ISA 注意事项**

要求 `sm_80`。

**例子**

```
mbarrier.init.shared.b64 [shMem], threadCount;
cp.async.ca.shared.global [shard1], [gbl1], 4;
cp.async.cg.shared.global [shard2], [gbl2], 16;
cp.async.mbarrier.arrive.shared.b64 [shMem];
mbarrier.arrive.shared.b64 state, [shMem];

waitLoop:
mbarrier.test_wait.shared.b64 p, [shMem], state;
@!p bra waitLoop;
```

#### 9.7.15.16.19. Parallel Synchronization and Communication Instructions: mbarrier.test_wait / mbarrier.try_wait

`mbarrier.test_wait`/`mbarrier.try_wait`：检查 mbarrier 是否完成 phase。

**用法**

```
mbarrier.test_wait{.phase_type::primary}{.sem.scope}{.ss}.b64 waitComplete, [addr], state;

mbarrier.test_wait.phase_type::primary{.sem}{.scope}{.ss}.b64 waitComplete|reportPredicate
 {, reportValue}, [addr], state;

mbarrier.test_wait.parity{.phase_type}{.sem.scope}{.ss}.b64 waitComplete, [addr], phaseParity;

mbarrier.try_wait{.phase_type::primary}{.sem.scope}{.ss}.b64 waitComplete, [addr], state {, timeHint};

mbarrier.try_wait.parity{.phase_type}{.sem.scope}{.ss}.b64 waitComplete, [addr], phaseParity {, timeHint};

.ss = { .shared{::cta} }
.sem = { .acquire, .relaxed }
.scope = { .cta, .cluster }
.phase_type = { .phase_type::primary, .phase_type::conditional }
```

**指令描述**

测试 `addr` 处 mbarrier 当前或紧邻前一 phase 是否完成。

`test_wait` 是非阻塞测试；`try_wait` 可能阻塞：phase 未完成时执行线程可被挂起，直到 phase 完成，或在系统相关超时后恢复。可选 32-bit `timeHint` 以纳秒指定超时。

phase 由 `state`（同一 mbarrier 上 `mbarrier.arrive` 返回的 64-bit 值）指定，或由 `phaseParity` 的整数奇偶指定。`.parity` 变体用奇偶表示当前/紧邻前一 phase：偶数 phase 奇偶 0，奇数 phase 奇偶 1；使用 `.parity` 需要在 mbarrier 生命周期内跟踪 phase。

`test_wait`/`try_wait` 只对以下 phase 有效：当前未完成 phase（返回 False）或紧邻前一 phase（返回 True）。

`.phase_type::*` 指定测试哪个 phase：

- 未指定：检查 primary phase；
- `.phase_type::primary`：检查 primary phase，并设置 `reportPredicate`/`reportValue`；`waitComplete` 为 False 时这两个输出未定义；`.layout::v0` 时它们总是 0；
- `.phase_type::conditional`：需要 `.parity`，检查 conditional phase，它可能独立于 primary 完成；`.layout::v0` 两个 phase 同步完成。

`reportValue` 必须为 `.b8`。未指定状态空间时使用通用寻址；地址不在 `.shared::cta` 窗口内时行为未定义。

带 `.acquire` 的 wait 返回 True 时形成 acquire pattern。`.sem` 未指定时默认 `.acquire`；`.relaxed` 不提供内存序/可见性。`.scope` 未指定时默认 `.cta`；`.sem`/`.scope` 必须一起指定。

带 acquire 语义的 wait 返回 True 时，对执行线程有以下顺序：

- 参与 CTA 线程在已完成 phase 中，程序顺序早于带 release 的 `mbarrier.arrive` 的所有内存访问（异步操作除外）已完成并对执行线程可见；
- 程序顺序早于 `cp.async.mbarrier.arrive` 的所有 `cp.async` 已完成并可见；
- 使用同一 mbarrier、程序顺序早于带 release 的 `mbarrier.arrive` 的所有 `cp.async.bulk` 异步操作已完成并可见；
- wait 之后按程序顺序请求的内存访问，不会与参与 mbarrier 的其他线程在 release arrive 之前执行的内存访问发生可见性顺序。

对于线程在 release arrive 之后、wait 之前请求的内存访问，不保证顺序和可见性。

**PTX ISA 注意事项**

`test_wait` 在 7.0 引入；`.parity` 在 7.1；`try_wait` 在 7.8；`::cta` 在 7.8；`.scope`/`.sem` 在 8.0；`.relaxed` 在 8.6；`.phase_type::*`、`reportPredicate`/`reportValue` 在 9.3。

**目标 ISA 注意事项**

`test_wait` 要求 `sm_80`；`try_wait` 要求 `sm_90`；`.cluster` scope、`.relaxed`、report 操作数、`.phase_type::*` 要求 `sm_90`。

**例子**

```
mbarrier.init.shared.b64 [shMem], N;
mbarrier.arrive.shared.b64 %r1, [shMem];

waitLoop:
mbarrier.test_wait.phase_type::primary.shared.b64 complete, [shMem], %r1;
@!complete nanosleep.u32 20;
@!complete bra waitLoop;

mbarrier.try_wait.phase_type::primary.relaxed.cluster.shared.b64 complete, [shMem], %r1;
@!complete bra waitLoop;

mbarrier.test_wait.parity.shared.b64 complete, [shMem], parArg;
@!complete bra waitLoop;

mbarrier.test_wait.phase_type::primary.shared::cta.b64 complete|reportPred, reportValue, [shMem], %r1;
@reportPred bra noSuccess;
```

#### 9.7.15.16.20. Parallel Synchronization and Communication Instructions: mbarrier.pending_count

`mbarrier.pending_count`：从 opaque mbarrier state 查询 pending arrival count。

**用法**

```
mbarrier.pending_count{.layout}.b64 count, state;

.layout = { .layout::v0 }
```

**指令描述**

`state` 必须是此前 `mbarrier.arrive.noComplete` 或 `mbarrier.arrive_drop.noComplete` 的结果，否则行为未定义。`count` 是 32-bit 无符号整数，表示获得 `state` 的那次 arrive-on 之前 mbarrier 的 pending count。`.layout::v0` 表示对应 mbarrier 的布局。

**PTX ISA 注意事项**

PTX ISA 7.0 引入；`.layout` 在 9.3 引入。

**目标 ISA 注意事项**

要求 `sm_80`；`.layout` 要求 `sm_90`。

**例子**

```
mbarrier.arrive.noComplete.b64 state, [shMem], 1;
mbarrier.pending_count.layout::v0.b64 %r1, state;
```

#### 9.7.15.16.21. Parallel Synchronization and Communication Instructions: mbarrier.check_layout

`mbarrier.check_layout`：检查 mbarrier 对象的布局。

**用法**

```
mbarrier.check_layout.layout{.ss}.b64 p, [addr];

.layout = { .layout::v0, .layout::v1 }
.ss = { .shared::cta }
```

**指令描述**

如果 `addr` 处 mbarrier 的布局与 `.layout` 完全匹配，谓词 `p` 为 True，否则 False。未指定状态空间时使用通用寻址；地址不在 `.shared::cta` 窗口内时行为未定义。

**PTX ISA 注意事项**

PTX ISA 9.3 引入。

**目标 ISA 注意事项**

要求 `sm_90`。

**例子**

```
mbarrier.check_layout.layout::v1.shared::cta.b64 p, [shMem];
@!p bra exit;
```

### 9.7.15.17. Parallel Synchronization and Communication Instructions: tensormap.cp_fenceproxy

`tensormap.cp_fenceproxy`：融合 copy 与 fence。

**用法**

```
tensormap.cp_fenceproxy.cp_qualifiers.fence_qualifiers.sync.aligned [dst], [src], size;

.cp_qualifiers = { .global.shared::cta }
.fence_qualifiers = { .to_proxy::from_proxy.release.scope }
.to_proxy::from_proxy = { .tensormap::generic }
.scope = { .cta, .cluster, .gpu , .sys }
```

**指令描述**

按顺序执行：

1. 在 generic proxy 中，从 `src`（shared memory）复制 `size` 字节到 `dst`（global memory）；
2. 建立从该 copy 到后续 tensormap proxy 对 `dst` 访问的单向 proxy release 顺序。

`size` 合法值只有 128。`src`/`dst` 分别是 `.shared::cta`/`.global` 中的非通用地址。`.scope` 指定可观察 proxy 同步效果的线程集合。`.sync` 表示 warp 内所有线程执行同一条指令后才继续；`.aligned` 表示 warp 内所有线程必须执行同一条指令，条件代码中必须保证条件相同。

**PTX ISA 注意事项**

PTX ISA 8.3 引入。

**目标 ISA 注意事项**

要求 `sm_90` 或更高。

**例子**

```
tensormap.replace.tile.global_address.shared.b1024.b64 [sMem], new_addr;
tensormap.cp_fenceproxy.global.shared::cta.tensormap::generic.release.gpu.sync.aligned
 [gbl], [sMem], 128;
fence.proxy.tensormap::generic.acquire.gpu [gbl], 128;
cp.async.bulk.tensor.1d.shared::cluster.global.tile [addr0], [gbl, {tc0}], [mbar0];
```

### 9.7.15.18. Parallel Synchronization and Communication Instructions: clusterlaunchcontrol.try_cancel

`clusterlaunchcontrol.try_cancel`：请求取消尚未启动的 cluster。

**用法**

```
clusterlaunchcontrol.try_cancel.async{.space}.completion_mechanism{.multicast::cluster::all}.b128 [addr], [mbar];

.completion_mechanism = { .mbarrier::complete_tx::bytes };
.space = { .shared::cta };
```

**指令描述**

原子地请求取消尚未开始运行的 cluster，并异步把 opaque 响应写到 shared memory，表示成功或失败。完成由 `.cluster` 作用域的 mbarrier 机制跟踪；mbarrier 通过 generic-proxy 访问。

成功时，opaque 响应含被取消 cluster 的第一个 CTA 的 `ctaid`；同一 grid 的其他成功 `try_cancel` 不会含同一 id。

`.async` 表示异步发起取消，控制权在操作完成前返回。`.space` 指定时 `addr` 和 `mbar` 都必须在 `.shared::cta`；否则使用通用寻址；任一地址不在 `.shared::cta` 窗口内时结果未定义。完成时对 `mbar` 执行 complete-tx，completeCount 为写入字节数；只能用 mbarrier 机制等待，不能用其他同步机制保证异步 copy 完成。

`.multicast::cluster::all` 表示响应通过 weak async-proxy 写 multicast 到请求 cluster 内每个 CTA 的本地 shared memory `addr`；对某个 CTA 的写完成通过 complete-tx 通知该 CTA shared memory 上的 mbarrier。cluster 内任一 CTA 已退出时，带该限定符的行为未定义。

`addr` 是 16B 宽 shared memory 响应的自然对齐地址。响应为 16B opaque 值；加载到 16B 寄存器后，用 `clusterlaunchcontrol.query_cancel` 检查是否成功并取出第一个 CTA 的 `ctaid`。如果执行 CTA 已观察到某次 `try_cancel` 失败，再发起后续 `try_cancel` 的行为未定义。

**PTX ISA 注意事项**

PTX ISA 8.6 引入。

**目标 ISA 注意事项**

要求 `sm_100`；`.multicast::cluster::all` 支持 `sm_100a`/`sm_101a`（9.0 起更名 `sm_110a`）/`sm_120a` 及 8.8 起同 family 的 `sm_100f`/`sm_101f`/`sm_120f`/`sm_110f`。

**例子**

```
barrier.cluster.arrive;
barrier.cluster.wait;

processCluster:
 mov.u32 %r0, %tid.x;
 setp.u32.eq p0, %r0, 0x0;
 @!p0 bra processCurrentCluster;

 mbarrier.arrive.expect_tx.cluster.relaxed.shared::cta.b64 state, [mbar], 16;

 mov.u32 %r0, %cluster_ctaid.x;
 setp.u32.eq p0, %r0, 0x0;
 @p0 clusterlaunchcontrol.try_cancel.async.mbarrier::complete_tx::bytes.multicast::cluster::all.b128 [addr], [mbar];

 processCurrentCluster:
 // ...处理当前 cluster...

 waitLoop:
 mbarrier.try_wait.cluster.acquire.shared::cta.b64 complete, [mbar], state;
 @!complete bra waitLoop;

 ld.shared.b128 handle, [addr];
 clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p, handle;
 @!p ret;

 @p clusterlaunchcontrol.query_cancel.get_first_ctaid.v4.b32.b128 {xctaid, _, _, _}, handle;

 fence.proxy.async::generic.release.sync_restrict::shared::cta.cluster;
 barrier.cluster.arrive.relaxed;
 barrier.cluster.wait;
 fence.proxy.async::generic.acquire.sync_restrict::shared::cluster.cluster;
 bra processCluster;
```

### 9.7.15.19. Parallel Synchronization and Communication Instructions: clusterlaunchcontrol.query_cancel

`clusterlaunchcontrol.query_cancel`：查询 `clusterlaunchcontrol.try_cancel` 的响应。

**用法**

```
clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 pred, try_cancel_response;

clusterlaunchcontrol.query_cancel.get_first_ctaid.v4.b32.b128 {xdim, ydim, zdim, _}, try_cancel_response;

clusterlaunchcontrol.query_cancel.get_first_ctaid{::dimension}.b32.b128 reg, try_cancel_response;

::dimension = { ::x, ::y, ::z };
```

**指令描述**

解码 `try_cancel` 写入的 opaque 响应。把响应加载到 16B 寄存器后：

- `is_canceled.pred.b128`：成功取消时谓词 `p` 为 True，否则 False；
- `get_first_ctaid`：成功时提取被取消 cluster 的第一个 CTA id。默认返回 `.v4`，前三个元素是 x/y/z 坐标，第四个未指定；显式 `.get_first_ctaid::x/::y/::z` 可把单个坐标提取到 32-bit 寄存器。

请求失败时 `get_first_ctaid` 行为未定义。

**PTX ISA 注意事项**

PTX ISA 8.6 引入。

**目标 ISA 注意事项**

要求 `sm_100`。

**例子**

```
clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p, handle;
@p clusterlaunchcontrol.query_cancel.get_first_ctaid.v4.b32.b128 {xdim, ydim, zdim, ignr}, handle;
clusterlaunchcontrol.query_cancel.get_first_ctaid::x.b32.b128 reg0, handle;
clusterlaunchcontrol.query_cancel.get_first_ctaid::y.b32.b128 reg1, handle;
clusterlaunchcontrol.query_cancel.get_first_ctaid::z.b32.b128 reg2, handle;
```

## 9.7.16. Warp Level Matrix Multiply-Accumulate Instructions

矩阵 multiply-and-accumulate 操作形式为：

```
D = A * B + C
```

其中 `D`、`C` 是 accumulators，可以指同一矩阵。PTX 提供两种矩阵乘加方式。

**使用 wmma 指令：** 由 warp 内所有线程协作完成：

1. 用 `wmma.load` 把矩阵 A、B、C 从内存加载到寄存器；完成后每个线程的目标寄存器保存所加载矩阵的一个 fragment；
2. 用 `wmma.mma` 对已加载矩阵做乘加；完成后每个线程的目标寄存器保存结果矩阵的一个 fragment；
3. 用 `wmma.store` 把结果矩阵 D 写回内存；也可以把 D 作为后续 `wmma.mma` 的 C。

`wmma.load`/`wmma.store` 隐式处理矩阵元素组织。

**使用 mma 指令：** 同样由 warp 内所有线程协作，但矩阵元素在 warp 线程间的分布必须显式完成。`mma` 支持 dense 和 sparse 矩阵 A；A 是 structured sparse 矩阵时用 sparse 变体。

### 9.7.16.1. Matrix Shape

矩阵乘加只支持有限形状。三个矩阵操作数的形状用 `MxNxK` 表示：A 是 MxK，B 是 KxN，C/D 是 MxN。指定类型支持的形状：

![表 1：矩阵形状](../../all_in_one/9.5/images/ch09/mma/table-9.7.16-01.png)

### 9.7.16.2. Matrix Data-types

矩阵乘加分别支持整型、浮点、sub-byte 整型和单 bit 数据类型。所有操作数必须属于同一基本类型类别（整型或浮点）。浮点矩阵乘加中，不同矩阵操作数可以有不同的精度。

![表 2：矩阵数据类型](../../all_in_one/9.5/images/ch09/mma/table-9.7.16-02.png)

### 9.7.16.3. Block Scaling for mma.sync

带以下 `.kind` 限定符的 `mma` 指令执行 block scaling：

```
.kind::mxf8f6f4
.kind::mxf4
.kind::mxf4nvf4
```

操作形式为：

```
D = (A * scale_A) * (B * scale_B) + C
```

`scale_A` 形状为 `M x SFA_N`：A 的每一行分成 `SFA_N` 个 chunk，每个 chunk 乘以 `scale_A` 同一行对应元素 `SF_A`。`scale_B` 形状为 `SFB_M x N`：B 的每一列分成 `SFB_M` 个 chunk，每个 chunk 乘以 `scale_B` 同一列对应元素 `SF_B`。

图 45 是 `.scale_vec::2X` block scaling 的例子：

![图 45：.scale_vec::2X block scaling](../../all_in_one/9.5/images/ch09/mma/mma-block-scaling.png)

`scale_A`/`scale_B` 的形状取决于 `.scale_vec_size`：

![表 3：scale matrix 形状](../../all_in_one/9.5/images/ch09/mma/table-9.7.16-03.png)

元素类型与 `.scale_vec_size` 的合法组合：

![表 4：元素类型与 scale_vec_size 组合](../../all_in_one/9.5/images/ch09/mma/table-9.7.16-04.png)

`scale-a-data`/`scale-b-data` 分别提供 `scale_A`/`scale_B` 的元数据。元组 `{byte-id-a, thread-id-a}` 和 `{byte-id-b, thread-id-b}` 提供选择信息，从元数据中选出 `SF_A`/`SF_B`。

`thread-id-a`/`thread-id-b` 决定 quad 中哪些线程贡献 `SF_A`/`SF_B`：

- 一个 thread-pair 在 quad 内贡献 `SF_A`：`thread-id-a = 0` 选低两个线程（`%laneid % 4 == 0` 或 1），`thread-id-a = 1` 选高两个线程（`%laneid % 4 == 2` 或 3），见图 46；
- quad 内一个线程贡献 `SF_B`：`%laneid % 4 == thread-id-b` 的线程提供 `SF_B`，见图 47。

![图 46：按 thread-id-a 选择 SF_A](../../all_in_one/9.5/images/ch09/mma/mma-scaling-thread-id-a-selection.png)

![图 47：按 thread-id-b 选择 SF_B](../../all_in_one/9.5/images/ch09/mma/mma-scaling-thread-id-b-selection.png)

`byte-id-a`/`byte-id-b` 选择 `scale-a-data`/`scale-b-data` 中的哪些字节贡献 `SF_A`/`SF_B`：

- `.scale_vec::1X`：各选一个字节；
- `.scale_vec::2X`：选一个 byte-pair；0 选低两字节，2 选高两字节；
- `.scale_vec::4X`：四个字节都参与，`byte-id-a`/`byte-id-b` 必须为 0。

见图 48：

![图 48：按 byte-id 选择 SF_A/SF_B](../../all_in_one/9.5/images/ch09/mma/mma-scaling-byte-id-selection.png)

表 46 枚举 selector 的合法值，其他值行为未定义：

![表 5：selector 合法值](../../all_in_one/9.5/images/ch09/mma/table-9.7.16-05.png)

### 9.7.16.4. Matrix multiply-accumulate operation using wmma instructions

本节介绍 warp 级 `wmma.load`、`wmma.mma`、`wmma.store` 及矩阵组织。

#### 9.7.16.4.1. Matrix Fragments for WMMA

warp 中每个线程持有矩阵的一个 fragment。fragment 的分布由目标架构决定，因此 fragment 在矩阵中的身份也由架构决定。只要形状、布局、元素类型匹配，一个 `wmma` 操作返回的 fragment 可以作为另一个 `wmma` 操作的操作数。由于 fragment 布局依赖架构，把某个函数中 `wmma` 返回的 fragment 作为另一个函数中 `wmma` 的操作数，如果两个函数链接到不同但链接兼容的 SM 架构，可能无法按预期工作；把 wmma fragment 传给 `.weak` linkage 函数也不安全，因为链接时引用可能解析到不同编译模块中的函数。

每个 fragment 是向量表达式，内容如下；单个矩阵元素在 fragment 中的身份未指定。

**整型 fragment**

乘数（A 或 B）：

![表 6：整型乘数 fragment](../../all_in_one/9.5/images/ch09/mma/table-9.7.16-06.png)

累加器（C 或 D）：

![表 7：整型累加器 fragment](../../all_in_one/9.5/images/ch09/mma/table-9.7.16-07.png)

**浮点 fragment**

![表 8：浮点 fragment](../../all_in_one/9.5/images/ch09/mma/table-9.7.16-08.png)

`.bf16` 乘数：

![表 9：bf16 乘数 fragment](../../all_in_one/9.5/images/ch09/mma/table-9.7.16-09.png)

`.bf16` 累加器：

![表 10：bf16 累加器 fragment](../../all_in_one/9.5/images/ch09/mma/table-9.7.16-10.png)

`.tf32` 乘数：

![表 11：tf32 乘数 fragment](../../all_in_one/9.5/images/ch09/mma/table-9.7.16-11.png)

`.tf32` 累加器：

![表 12：tf32 累加器 fragment](../../all_in_one/9.5/images/ch09/mma/table-9.7.16-12.png)

**双精度浮点 fragment**

乘数：

![表 13：f64 乘数 fragment](../../all_in_one/9.5/images/ch09/mma/table-9.7.16-13.png)

累加器：

![表 14：f64 累加器 fragment](../../all_in_one/9.5/images/ch09/mma/table-9.7.16-14.png)

**Sub-byte 整型和单 bit fragment**

乘数：

![表 15：sub-byte/单 bit 乘数 fragment](../../all_in_one/9.5/images/ch09/mma/table-9.7.16-15.png)

累加器：

![表 16：sub-byte/单 bit 累加器 fragment](../../all_in_one/9.5/images/ch09/mma/table-9.7.16-16.png)

**操作 fragment 内容**

可以读写 fragment 中的单个寄存器来操作矩阵内容，前提是：

- fragment 中所有矩阵元素在所有线程上以相同参数统一操作；
- 不改变矩阵元素的顺序。

例如，把某个矩阵对应的每个寄存器乘以统一常数，结果就是原矩阵的缩放版本。注意 `.f16` 与 `.f32` accumulator fragment 之间不支持双向类型转换；即使元素顺序不变，结果也未定义。

#### 9.7.16.4.2. Matrix Storage for WMMA

矩阵可以 row-major 或 column-major 存储。row-major 中每行连续元素存放在连续内存，行是 leading dimension；column-major 中每列连续元素连续存放，列是 leading dimension。

leading dimension 的连续实例不必连续存放。`wmma.load`/`wmma.store` 接受可选 `stride`，以矩阵元素（不是字节）为单位指定每行/列开头到下一行/列开头的偏移。例如 wmma 操作访问的可以是更大矩阵的子矩阵，这样可以在大于 wmma 支持形状的矩阵上组合乘加。

**地址对齐：** leading dimension 每个实例（行/列）的起始地址必须按对应 fragment 的字节大小对齐；起始地址由基指针和可选 stride 决定。

例如：

```
wmma.load.a.sync.aligned.row.m16n16k16.f16 {x0,...,x7}, [p], s;
```

fragment 大小为 32 字节（8 个 `.f16x2` 元素）；实际 stride 字节数为 `2 * s`（stride 以 `.f16` 元素计）。每行按 fragment 大小对齐要求：`p` 是 32 的倍数；`2*s` 是 32 的倍数。

**stride 默认值：** 默认 stride 是 leading dimension 的大小。MxK 矩阵 row-major 时 stride 为 K，column-major 时为 M。各支持形状的默认 stride：

![表 17：WMMA 默认 stride](../../all_in_one/9.5/images/ch09/mma/table-9.7.16-17.png)

#### 9.7.16.4.3. Warp-level Matrix Load Instruction: wmma.load

`wmma.load`：为 WMMA 协作加载矩阵。

**用法**

```
// .f16
wmma.load.a.sync.aligned.layout.shape{.ss}.atype r, [p] {, stride};
wmma.load.b.sync.aligned.layout.shape{.ss}.btype r, [p] {, stride};
wmma.load.c.sync.aligned.layout.shape{.ss}.ctype r, [p] {, stride};

.layout = {.row, .col};
.shape = {.m16n16k16, .m8n32k16, .m32n8k16};
.ss = {.global, .shared{::cta}};
.atype = {.f16, .s8, .u8};
.btype = {.f16, .s8, .u8};
.ctype = {.f16, .f32, .s32};

// .bf16
wmma.load.a.sync.aligned.layout.shape{.ss}.atype r, [p] {, stride}
...
.atype = {.bf16 }; .btype = {.bf16 }; .ctype = {.f32 };

// .tf32
.layout = {.row, .col}; .shape = {.m16n16k8 };
.atype = {.tf32 }; .btype = {.tf32 }; .ctype = {.f32 };

// .f64
.shape = {.m8n8k4 };
.atype = {.f64 }; .btype = {.f64 }; .ctype = {.f64 };

// sub-byte
wmma.load.a.sync.aligned.row.shape{.ss}.atype r, [p] {, stride}
wmma.load.b.sync.aligned.col.shape{.ss}.btype r, [p] {, stride}
wmma.load.c.sync.aligned.layout.shape{.ss}.ctype r, [p] {, stride}
.shape = {.m8n8k32}; .atype = {.s4, .u4}; .btype = {.s4, .u4}; .ctype = {.s32};

// 单 bit
.shape = {.m8n8k128}; .atype = {.b1}; .btype = {.b1}; .ctype = {.s32};
```

**指令描述**

warp 内所有线程协作，从 `p` 指定的状态空间地址加载矩阵到目标寄存器 `r`。未指定状态空间时使用通用寻址；只能用于 `.global`/`.shared` 或指向它们的通用地址。

`.a`/`.b`/`.c` 互斥，表示加载 A/B/C。`r` 是花括号向量表达式，保存 fragment。`.shape` 表示 wmma 计算中所有矩阵参数的维度；`.layout` 表示 row-major/column-major。`stride` 是可选 32-bit 整数，以矩阵元素为单位指定 leading dimension 连续实例之间的偏移；默认值见 9.7.16.4.2，实际值大于默认值时必须指定；小于默认值行为未定义。

`p` 和 `stride` 的对齐要求见 9.7.16.4.2。必须指定 `.sync`（等待 warp 内所有线程执行同一 `wmma.load`）和 `.aligned`（warp 内所有线程执行同一指令；条件代码中必须保证条件相同）。如果所有线程没有使用相同限定符和相同的 `p`、`stride`，或 warp 内任一线程已退出，行为未定义。`wmma.load` 是 weak 内存操作。

**PTX ISA 注意事项**

PTX ISA 6.0 引入；`.m8n32k16`/`.m32n8k16` 在 6.1；整型/sub-byte/单 bit 在 6.3；`.m8n8k4`/`.m16n16k8` 和双精度/备选浮点在 7.0；6.3 起必须 `.aligned`；`::cta` 在 7.8。

**目标 ISA 注意事项**

浮点 wmma 要求 `sm_70`；整型要求 `sm_72`；sub-byte/单 bit 要求 `sm_75`；双精度和备选浮点要求 `sm_80`。

**例子**

```
.reg .b32 x<8>;
wmma.load.b.sync.aligned.m16n16k16.row.f16 {x0,x1,x2,x3,x4,x5,x,x7}, [ptr];

.reg .b32 x<8>;
wmma.load.c.sync.aligned.m16n16k16.col.f32 {x0,x1,x2,x3,x4,x5,x6,x7}, [ptr];
mul.f32 x0, x0, 0.1;
...
mul.f32 x7, x7, 0.1;

.reg .b32 x<4>
wmma.load.a.sync.aligned.m32n8k16.row.u8 {x0,x1,x2,x3}, [ptr];

.reg .b32 x0;
wmma.load.a.sync.aligned.m8n8k32.row.s4 {x0}, [ptr];

.reg .b32 x<4>;
wmma.load.a.sync.aligned.m16n16k16.row.bf16 {x0,x1,x2,x3}, [ptr];
wmma.load.a.sync.aligned.m16n16k8.row.tf32 {x0,x1,x2,x3}, [ptr];

.reg .b32 x<4>;
wmma.load.a.sync.aligned.m8n8k4.row.f64 {x0}, [ptr];
```

#### 9.7.16.4.4. Warp-level Matrix Store Instruction: wmma.store

`wmma.store`：为 WMMA 协作存储矩阵。

**用法**

```
wmma.store.d.sync.aligned.layout.shape{.ss}.type [p], r {, stride};

.layout = {.row, .col};
.shape = {.m16n16k16, .m8n32k16, .m32n8k16};
.ss = {.global, .shared{::cta}};
.type = {.f16, .f32, .s32};

// sub-byte / 单 bit
.shape = {.m8n8k32, .m8n8k128}; .type = {.s32};

// tf32
.shape = {.m16n16k8}; .type = {.f32};

// f64
.shape = {.m8n8k4 }; .type = {.f64};
```

**指令描述**

warp 内所有线程协作，把源寄存器 `r` 中的矩阵存到 `p` 指定的状态空间。未指定状态空间时使用通用寻址；只能用于 `.global`/`.shared` 或指向它们的通用地址。

`r` 是花括号向量表达式，形状必须匹配 store 期望的 fragment。`.shape` 必须与产生 D 矩阵的 `wmma.mma` 的 `.shape` 一致。`.layout` 表示 row-major/column-major。`stride` 语义、默认值和对齐要求与 `wmma.load` 相同。

必须指定 `.sync`/`.aligned`，规则与 `wmma.load` 相同；所有线程必须使用相同限定符和相同的 `p`、`stride`，否则行为未定义。`wmma.store` 是 weak 内存操作。

**PTX ISA 注意事项**

PTX ISA 6.0 引入；`.m8n32k16`/`.m32n8k16` 在 6.1；整型/sub-byte/单 bit 在 6.3；`.m16n16k8` 和双精度在 7.0；6.3 起必须 `.aligned`；`::cta` 在 7.8。

**目标 ISA 注意事项**

浮点 wmma 要求 `sm_70`；整型要求 `sm_72`；sub-byte/单 bit 要求 `sm_75`；双精度和 `.m16n16k8` 要求 `sm_80`。

**例子**

```
.reg .b32 x<8>;
wmma.mma.sync.m16n16k16.row.col.f32.f32
 {d0, d1, d2, d3, d4, d5, d6, d7}, ...;
wmma.store.d.sync.m16n16k16.row.f32
 [ptr], {d0, d1, d2, d3, d4, d5, d6, d7};

.reg .b32 d<8>;
wmma.store.d.sync.aligned.m16n16k16.row.s32
 [ptr], {d0, d1, d2, d3, d4, d5, d6, d7};

.reg .b32 d<2>
wmma.store.d.sync.aligned.m8n8k128.row.s32
[ptr], {d0, d1};

.reg .f64 d<2>;
wmma.store.d.sync.aligned.m8n8k4.row.f64
 [ptr], {d0, d1};
```

#### 9.7.16.4.5. Warp-level Matrix Multiply-and-Accumulate Instruction: wmma.mma

`wmma.mma`：warp 级单次矩阵乘加。

**用法**

```
// .f16 乘数
wmma.mma.sync.aligned.alayout.blayout.shape.dtype.ctype d, a, b, c;

// 整型 .u8/.s8 乘数
wmma.mma.sync.aligned.alayout.blayout.shape.s32.atype.btype.s32{.satfinite} d, a, b, c;

.alayout = {.row, .col};
.blayout = {.row, .col};
.shape = {.m16n16k16, .m8n32k16, .m32n8k16};
.dtype = {.f16, .f32};
.atype = {.s8, .u8};
.btype = {.s8, .u8};
.ctype = {.f16, .f32};

// .bf16
wmma.mma.sync.aligned.alayout.blayout.shape.f32.atype.btype.f32 d, a, b, c;
.atype = {.bf16 }; .btype = {.bf16};

// .tf32
.shape = {.m16n16k8 }; .atype = {.tf32 }; .btype = {.tf32};

// f64
wmma.mma.sync.aligned.alayout.blayout.shape{.rnd}.f64.f64.f64.f64 d, a, b, c;
.shape = {.m8n8k4 }; .rnd = { .rn, .rz, .rm, .rp };

// sub-byte
wmma.mma.sync.aligned.row.col.shape.s32.atype.btype.s32{.satfinite} d, a, b, c;
.shape = {.m8n8k32}; .atype = {.s4, .u4}; .btype = {.s4, .u4};

// 单 bit
wmma.mma.op.popc.sync.aligned.row.col.shape.s32.atype.btype.s32 d, a, b, c;
.shape = {.m8n8k128}; .atype = {.b1}; .btype = {.b1}; .op = {.xor, .and}
```

**指令描述**

用寄存器 `a`、`b`、`c` 中的矩阵 A、B、C 执行 `D = A * B + C`，把结果矩阵存入 `d`。`a`、`b`、`c`、`d` 保存对应矩阵的未指定 fragment。

`.dtype`/`.atype`/`.btype`/`.ctype` 表示 D/A/B/C 的元素类型。没有显式 `.atype`/`.btype` 时，二者隐式为 `.f16`。

整型 wmma 中 `.ctype`/`.dtype` 必须 `.s32`，且 `.atype`/`.btype` 必须相同（同为 `.s8` 或 `.u8`）。sub-byte/单 bit wmma 中 `.ctype`/`.dtype` 必须 `.s32`，`.atype`/`.btype` 必须相同（`.s4`、`.u4` 或 `.b1`）。单 bit wmma 中乘法被替换为逻辑操作：`.xor.popc`/`.and.popc` 分别计算 A 的 128-bit 行与 B 的 128-bit 列的 XOR/AND，再对结果做 popc，最后加到 C 对应元素并写入 D。

`.alayout`/`.blayout` 必须匹配产生 `a`/`b` 的 `wmma.load` 的 layout；`.atype`/`.btype`/`.ctype` 必须匹配产生 `a`/`b`/`c` 的 `wmma.load` 对应限定符。`.shape` 必须匹配产生 `a`/`b`/`c` 的 `wmma.load` 的 `.shape`。`d` 的形状必须匹配 `wmma.mma` 计算出的 fragment。

`.satfinite` 表示最终值饱和：输出钳制到 32-bit 有符号整型最小/最大值；否则溢出时回绕。

精度：`.f16` 逐元素乘法至少用单精度；`.ctype`/`.dtype` 为 `.f32` 时累加至少单精度；二者都为 `.f16` 时累加至少半精度。累加顺序、舍入和 subnormal 处理未指定。`.bf16`/`.tf32` 乘法用指定精度，累加至少单精度；累加顺序、舍入、subnormal 未指定。

f64 的舍入修饰符默认 `.rn`：`.rn`/`.rz`/`.rm`/`.rp`。

必须指定 `.sync`/`.aligned`；warp 内线程必须使用相同限定符，否则行为未定义。

**PTX ISA 注意事项**

PTX ISA 6.0 引入；`.m8n32k16`/`.m32n8k16` 在 6.1；整型/sub-byte/单 bit 在 6.3；双精度和备选浮点在 7.0；单 bit `.and` 在 7.1；6.3 起必须 `.aligned`；浮点 `wmma.mma` 的 `.satfinite` 在 6.4 弃用、6.5 移除。

**目标 ISA 注意事项**

浮点 wmma 要求 `sm_70`；整型要求 `sm_72`；sub-byte/单 bit 要求 `sm_75`；双精度/备选浮点要求 `sm_80`；单 bit `.and` 要求 `sm_80`。

**例子**

```
.global .align 32 .f16 A[256], B[256];
.global .align 32 .f32 C[256], D[256];
.reg .b32 a<8> b<8> c<8> d<8>;

wmma.load.a.sync.aligned.m16n16k16.global.row.f16
 {a0, a1, a2, a3, a4, a5, a6, a7}, [A];
wmma.load.b.sync.aligned.m16n16k16.global.col.f16
 {b0, b1, b2, b3, b4, b5, b6, b7}, [B];
wmma.load.c.sync.aligned.m16n16k16.global.row.f32
 {c0, c1, c2, c3, c4, c5, c6, c7}, [C];

wmma.mma.sync.aligned.m16n16k16.row.col.f32.f32
 {d0, d1, d2, d3, d4, d5, d6, d7},
 {a0, a1, a2, a3, a4, a5, a6, a7},
 {b0, b1, b2, b3, b4, b5, b6, b7},
 {c0, c1, c2, c3, c4, c5, c6, c7};

wmma.store.d.sync.aligned.m16n16k16.global.col.f32
 [D], {d0, d1, d2, d3, d4, d5, d6, d7};

.reg .b32 a, b<4>;
.reg .b32 c<8>, d<8>;
wmma.mma.sync.aligned.m8n32k16.row.col.s32.s8.s8.s32
 {d0, d1, d2, d3, d4, d5, d6, d7},
 {a}, {b0, b1, b2, b3},
 {c0, c1, c2, c3, c4, c5, c6, c7};

.reg .b32 a, b, c<2> d<2>
wmma.mma.sync.aligned.m8n8k32.row.col.s32.s4.s4.s32
 {d0, d1}, {a}, {b}, {c0, c1};

wmma.mma.xor.popc.sync.aligned.m8n8k128.row.col.s32.b1.b1.s32
 {d0, d1}, {a}, {b}, {c0, c1};

.reg .f64 a, b, c<2>, d<2>;
wmma.mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64
 {d0, d1}, {a}, {b}, {c0, c1};
```

### 9.7.16.5. Matrix multiply-accumulate operation using mma instruction

使用 `mma` 时，矩阵元素在 warp 线程间的分布必须由程序员显式完成。以下各小节给出各 shape 的 fragment 布局。表中给出寄存器与矩阵元素的对应，图中给出线程/lane 布局。

#### 9.7.16.5.1. Matrix Fragments for mma.m8n8k4 with .f16 floating point type

warp 执行 `.f16` 的 `mma.m8n8k4` 时，会计算 4 个 `.m8n8k4` MMA 操作。4 个矩阵的元素在 warp 线程间分布如下：

![表 18：m8n8k4 .f16 的 4 个 MMA 分配](../../all_in_one/9.5/images/ch09/mma/table-9.7.16-18.png)

**乘数 A：**

![表 19：m8n8k4 .f16 的 A fragment](../../all_in_one/9.5/images/ch09/mma/table-9.7.16-19.png)

row-major A 的 fragment 布局：

![图 49：m8n8k4 row-major A（.f16）](../../all_in_one/9.5/images/ch09/mma/mma-884-A-row-f16.png)

行列计算：

```
row = %laneid % 4 if %laneid < 16
 (%laneid % 4) + 4 otherwise
col = i for ai where i = {0,..,3}
```

column-major A 的 fragment 布局：

![图 50：m8n8k4 column-major A（.f16）](../../all_in_one/9.5/images/ch09/mma/mma-884-A-col-f16.png)

```
row = i % 4 for ai where i = {0,..,3} if %laneid < 16
 (i % 4) + 4 otherwise
col = %laneid % 4
```

**乘数 B：**

![表 20：m8n8k4 .f16 的 B fragment](../../all_in_one/9.5/images/ch09/mma/table-9.7.16-20.png)

row-major B：

![图 51：m8n8k4 row-major B（.f16）](../../all_in_one/9.5/images/ch09/mma/mma-884-B-row-f16.png)

```
row = %laneid % 4
col = i for bi where i = {0,..,3} if %laneid < 16
 i+4 otherwise
```

column-major B：

![图 52：m8n8k4 column-major B（.f16）](../../all_in_one/9.5/images/ch09/mma/mma-884-B-col-f16.png)

```
row = i for bi where i = {0,..,3}
col = %laneid % 4 if %laneid < 16
 (%laneid % 4) + 4 otherwise
```

**累加器 C/D：**

![表 21：m8n8k4 .f16 的 C/D fragment](../../all_in_one/9.5/images/ch09/mma/table-9.7.16-21.png)

`.ctype = .f16` 的 C/D 布局：

![图 53：m8n8k4 C/D（.f16）](../../all_in_one/9.5/images/ch09/mma/mma-884-C-f16.png)

```
row = %laneid % 4 if %laneid < 16
 (%laneid % 4) + 4 otherwise
col = i for ci where i = {0,..,7}
```

`.ctype = .f32` 的 C/D 布局：

![图 54：m8n8k4 C/D（.f32）计算 1/2](../../all_in_one/9.5/images/ch09/mma/mma-884-C-f32-1.png)

![图 55：m8n8k4 C/D（.f32）计算 3/4](../../all_in_one/9.5/images/ch09/mma/mma-884-C-f32-2.png)

```
row = X if %laneid < 16
 X + 4 otherwise
 where X = (%laneid & 0b1) + (i & 0b10) for ci where i = {0,..,7}
col = (i & 0b100) + (%laneid & 0b10) + (i & 0b1) for ci where i = {0,..,7}
```

#### 9.7.16.5.2. Matrix Fragments for mma.m8n8k4 with .f64 floating point type

**乘数 A：**

![表 22：m8n8k4 .f64 的 A fragment](../../all_in_one/9.5/images/ch09/mma/table-9.7.16-22.png)

![图 56：m8n8k4 A（.f64）](../../all_in_one/9.5/images/ch09/mma/mma-884-A-f64.png)

```
row = %laneid >> 2
col = %laneid % 4
```

**乘数 B：**

![表 23：m8n8k4 .f64 的 B fragment](../../all_in_one/9.5/images/ch09/mma/table-9.7.16-23.png)

![图 57：m8n8k4 B（.f64）](../../all_in_one/9.5/images/ch09/mma/mma-884-B-f64.png)

```
row = %laneid % 4
col = %laneid >> 2
```

**累加器 C/D：**

![表 24：m8n8k4 .f64 的 C/D fragment](../../all_in_one/9.5/images/ch09/mma/table-9.7.16-24.png)

![图 58：m8n8k4 C/D（.f64）](../../all_in_one/9.5/images/ch09/mma/mma-884-C-f64.png)

```
groupID = %laneid >> 2
threadID_in_group = %laneid % 4
row = groupID
col = (threadID_in_group * 2) + (i & 0x1) for ci where i = {0, 1}
```

#### 9.7.16.5.3. Matrix Fragments for mma.m8n8k16

**乘数 A：**

![表 25：m8n8k16 的 A fragment](../../all_in_one/9.5/images/ch09/mma/table-9.7.16-25.png)

![图 59：m8n8k16 A（.u8/.s8）](../../all_in_one/9.5/images/ch09/mma/mma-8816-A-i8.png)

```
groupID = %laneid >> 2
threadID_in_group = %laneid % 4
row = groupID
col = (threadID_in_group * 4) + i for ai where i = {0,..,3}
```

**乘数 B：**

![表 26：m8n8k16 的 B fragment](../../all_in_one/9.5/images/ch09/mma/table-9.7.16-26.png)

![图 60：m8n8k16 B（.u8/.s8）](../../all_in_one/9.5/images/ch09/mma/mma-8816-B-i8.png)

```
row = (threadID_in_group * 4) + i for bi where i = {0,..,3}
col = groupID
```

**累加器 C/D：**

![表 27：m8n8k16 的 C/D fragment](../../all_in_one/9.5/images/ch09/mma/table-9.7.16-27.png)

![图 61：m8n8k16 C/D（.s32）](../../all_in_one/9.5/images/ch09/mma/mma-8816-C-i8.png)

```
row = groupID
col = (threadID_in_group * 2) + i for ci where i = {0, 1}
```

#### 9.7.16.5.4. Matrix Fragments for mma.m8n8k32

**乘数 A：**

![表 28：m8n8k32 的 A fragment](../../all_in_one/9.5/images/ch09/mma/table-9.7.16-28.png)

![图 62：m8n8k32 A（.u4/.s4）](../../all_in_one/9.5/images/ch09/mma/mma-8832-A-i4.png)

**乘数 B：**

![表 29：m8n8k32 的 B fragment](../../all_in_one/9.5/images/ch09/mma/table-9.7.16-29.png)

![图 63：m8n8k32 B（.u4/.s4）](../../all_in_one/9.5/images/ch09/mma/mma-8832-B-i4.png)

**累加器 C/D：**

![表 30：m8n8k32 的 C/D fragment](../../all_in_one/9.5/images/ch09/mma/table-9.7.16-30.png)

![图 64：m8n8k32 C/D（.s32）](../../all_in_one/9.5/images/ch09/mma/mma-8832-C-i4.png)

#### 9.7.16.5.5. Matrix Fragments for mma.m8n8k128

**乘数 A：**

![表 31：m8n8k128 的 A fragment](../../all_in_one/9.5/images/ch09/mma/table-9.7.16-31.png)

![图 65：m8n8k128 A（.b1）](../../all_in_one/9.5/images/ch09/mma/mma-88128-A.png)

**乘数 B：**

![表 32：m8n8k128 的 B fragment](../../all_in_one/9.5/images/ch09/mma/table-9.7.16-32.png)

![图 66：m8n8k128 B（.b1）](../../all_in_one/9.5/images/ch09/mma/mma-88128-B.png)

**累加器 C/D：**

![表 33：m8n8k128 的 C/D fragment](../../all_in_one/9.5/images/ch09/mma/table-9.7.16-33.png)

![图 67：m8n8k128 C/D（.s32）](../../all_in_one/9.5/images/ch09/mma/mma-88128-C.png)

#### 9.7.16.5.6. Matrix Fragments for mma.m16n8k4

`mma.m16n8k4` 的 A、B、C/D fragment 分配见表 34–39，线程/lane 布局见下图。

![表 34：mma.m16n8k4 fragment](../../all_in_one/9.5/images/ch09/mma/table-9.7.16-34.png)

![表 35：mma.m16n8k4 fragment](../../all_in_one/9.5/images/ch09/mma/table-9.7.16-35.png)

![表 36：mma.m16n8k4 fragment](../../all_in_one/9.5/images/ch09/mma/table-9.7.16-36.png)

![表 37：mma.m16n8k4 fragment](../../all_in_one/9.5/images/ch09/mma/table-9.7.16-37.png)

![表 38：mma.m16n8k4 fragment](../../all_in_one/9.5/images/ch09/mma/table-9.7.16-38.png)

![表 39：mma.m16n8k4 fragment](../../all_in_one/9.5/images/ch09/mma/table-9.7.16-39.png)

![图：mma.m16n8k4 fragment 布局](../../all_in_one/9.5/images/ch09/mma/mma-1684-A.png)

![图：mma.m16n8k4 fragment 布局](../../all_in_one/9.5/images/ch09/mma/mma-1684-A.png)

![图：mma.m16n8k4 fragment 布局](../../all_in_one/9.5/images/ch09/mma/mma-1684-B.png)

![图：mma.m16n8k4 fragment 布局](../../all_in_one/9.5/images/ch09/mma/mma-1684-B.png)

![图：mma.m16n8k4 fragment 布局](../../all_in_one/9.5/images/ch09/mma/mma-1684-C.png)

![图：mma.m16n8k4 fragment 布局](../../all_in_one/9.5/images/ch09/mma/mma-1684-C.png)

#### 9.7.16.5.7. Matrix Fragments for mma.m16n8k8

`mma.m16n8k8` 的 A、B、C/D fragment 分配见表 40–47，线程/lane 布局见下图。

![表 40：mma.m16n8k8 fragment](../../all_in_one/9.5/images/ch09/mma/table-9.7.16-40.png)

![表 41：mma.m16n8k8 fragment](../../all_in_one/9.5/images/ch09/mma/table-9.7.16-41.png)

![表 42：mma.m16n8k8 fragment](../../all_in_one/9.5/images/ch09/mma/table-9.7.16-42.png)

![表 43：mma.m16n8k8 fragment](../../all_in_one/9.5/images/ch09/mma/table-9.7.16-43.png)

![表 44：mma.m16n8k8 fragment](../../all_in_one/9.5/images/ch09/mma/table-9.7.16-44.png)

![表 45：mma.m16n8k8 fragment](../../all_in_one/9.5/images/ch09/mma/table-9.7.16-45.png)

![表 46：mma.m16n8k8 fragment](../../all_in_one/9.5/images/ch09/mma/table-9.7.16-46.png)

![表 47：mma.m16n8k8 fragment](../../all_in_one/9.5/images/ch09/mma/table-9.7.16-47.png)

![图：mma.m16n8k8 fragment 布局](../../all_in_one/9.5/images/ch09/mma/mma-1688-A-f16.png)

![图：mma.m16n8k8 fragment 布局](../../all_in_one/9.5/images/ch09/mma/mma-1688-A-tf32.png)

![图：mma.m16n8k8 fragment 布局](../../all_in_one/9.5/images/ch09/mma/mma-1688-A-tf32.png)

![图：mma.m16n8k8 fragment 布局](../../all_in_one/9.5/images/ch09/mma/mma-1688-B-f16.png)

![图：mma.m16n8k8 fragment 布局](../../all_in_one/9.5/images/ch09/mma/mma-1688-B-tf32.png)

![图：mma.m16n8k8 fragment 布局](../../all_in_one/9.5/images/ch09/mma/mma-1688-B-tf32.png)

![图：mma.m16n8k8 fragment 布局](../../all_in_one/9.5/images/ch09/mma/mma-1688-C.png)

![图：mma.m16n8k8 fragment 布局](../../all_in_one/9.5/images/ch09/mma/mma-1688-C.png)

#### 9.7.16.5.8. Matrix Fragments for mma.m16n8k16 with floating point type

`mma.m16n8k16 with floating point type` 的 A、B、C/D fragment 分配见表 48–52，线程/lane 布局见下图。

![表 48：mma.m16n8k16 with floating point type fragment](../../all_in_one/9.5/images/ch09/mma/table-9.7.16-48.png)

![表 49：mma.m16n8k16 with floating point type fragment](../../all_in_one/9.5/images/ch09/mma/table-9.7.16-49.png)

![表 50：mma.m16n8k16 with floating point type fragment](../../all_in_one/9.5/images/ch09/mma/table-9.7.16-50.png)

![表 51：mma.m16n8k16 with floating point type fragment](../../all_in_one/9.5/images/ch09/mma/table-9.7.16-51.png)

![表 52：mma.m16n8k16 with floating point type fragment](../../all_in_one/9.5/images/ch09/mma/table-9.7.16-52.png)

![图：mma.m16n8k16 with floating point type fragment 布局](../../all_in_one/9.5/images/ch09/mma/mma-16816-A-f16.png)

![图：mma.m16n8k16 with floating point type fragment 布局](../../all_in_one/9.5/images/ch09/mma/mma-16816-A-f64.png)

![图：mma.m16n8k16 with floating point type fragment 布局](../../all_in_one/9.5/images/ch09/mma/mma-16816-B-f16.png)

![图：mma.m16n8k16 with floating point type fragment 布局](../../all_in_one/9.5/images/ch09/mma/sparse-mma-16816-tf32-B.png)

![图：mma.m16n8k16 with floating point type fragment 布局](../../all_in_one/9.5/images/ch09/mma/mma-16816-C-f16.png)

#### 9.7.16.5.9. Matrix Fragments for mma.m16n8k16 with integer type

`mma.m16n8k16 with integer type` 的 A、B、C/D fragment 分配见表 53–55，线程/lane 布局见下图。

![表 53：mma.m16n8k16 with integer type fragment](../../all_in_one/9.5/images/ch09/mma/table-9.7.16-53.png)

![表 54：mma.m16n8k16 with integer type fragment](../../all_in_one/9.5/images/ch09/mma/table-9.7.16-54.png)

![表 55：mma.m16n8k16 with integer type fragment](../../all_in_one/9.5/images/ch09/mma/table-9.7.16-55.png)

![图：mma.m16n8k16 with integer type fragment 布局](../../all_in_one/9.5/images/ch09/mma/mma-16816-A-i8.png)

![图：mma.m16n8k16 with integer type fragment 布局](../../all_in_one/9.5/images/ch09/mma/mma-16816-B-i8.png)

![图：mma.m16n8k16 with integer type fragment 布局](../../all_in_one/9.5/images/ch09/mma/mma-16816-C-i8.png)

#### 9.7.16.5.10. Matrix Fragments for mma.m16n8k32

`mma.m16n8k32` 的 A、B、C/D fragment 分配见表 56–60，线程/lane 布局见下图。

![表 56：mma.m16n8k32 fragment](../../all_in_one/9.5/images/ch09/mma/table-9.7.16-56.png)

![表 57：mma.m16n8k32 fragment](../../all_in_one/9.5/images/ch09/mma/table-9.7.16-57.png)

![表 58：mma.m16n8k32 fragment](../../all_in_one/9.5/images/ch09/mma/table-9.7.16-58.png)

![表 59：mma.m16n8k32 fragment](../../all_in_one/9.5/images/ch09/mma/table-9.7.16-59.png)

![表 60：mma.m16n8k32 fragment](../../all_in_one/9.5/images/ch09/mma/table-9.7.16-60.png)

![图：mma.m16n8k32 fragment 布局](../../all_in_one/9.5/images/ch09/mma/mma-16832-A-i4.png)

![图：mma.m16n8k32 fragment 布局](../../all_in_one/9.5/images/ch09/mma/mma-16832-A-i8.png)

![图：mma.m16n8k32 fragment 布局](../../all_in_one/9.5/images/ch09/mma/mma-16832-B-i4.png)

![图：mma.m16n8k32 fragment 布局](../../all_in_one/9.5/images/ch09/mma/mma-16832-B-i8_1.png)

![图：mma.m16n8k32 fragment 布局](../../all_in_one/9.5/images/ch09/mma/mma-16832-B-i8_2.png)

![图：mma.m16n8k32 fragment 布局](../../all_in_one/9.5/images/ch09/mma/mma-16832-C.png)

#### 9.7.16.5.11. Matrix Fragments for mma.m16n8k64

`mma.m16n8k64` 的 A、B、C/D fragment 分配见表 61–63，线程/lane 布局见下图。

![表 61：mma.m16n8k64 fragment](../../all_in_one/9.5/images/ch09/mma/table-9.7.16-61.png)

![表 62：mma.m16n8k64 fragment](../../all_in_one/9.5/images/ch09/mma/table-9.7.16-62.png)

![表 63：mma.m16n8k64 fragment](../../all_in_one/9.5/images/ch09/mma/table-9.7.16-63.png)

![图：mma.m16n8k64 fragment 布局](../../all_in_one/9.5/images/ch09/mma/mma-16864-A.png)

![图：mma.m16n8k64 fragment 布局](../../all_in_one/9.5/images/ch09/mma/mma-16864-B_1.png)

![图：mma.m16n8k64 fragment 布局](../../all_in_one/9.5/images/ch09/mma/mma-16864-B_2.png)

![图：mma.m16n8k64 fragment 布局](../../all_in_one/9.5/images/ch09/mma/mma-16864-C.png)

#### 9.7.16.5.12. Matrix Fragments for mma.m16n8k128

`mma.m16n8k128` 的 A、B、C/D fragment 分配见表 64–66，线程/lane 布局见下图。

![表 64：mma.m16n8k128 fragment](../../all_in_one/9.5/images/ch09/mma/table-9.7.16-64.png)

![表 65：mma.m16n8k128 fragment](../../all_in_one/9.5/images/ch09/mma/table-9.7.16-65.png)

![表 66：mma.m16n8k128 fragment](../../all_in_one/9.5/images/ch09/mma/table-9.7.16-66.png)

![图：mma.m16n8k128 fragment 布局](../../all_in_one/9.5/images/ch09/mma/mma-168128-A.png)

![图：mma.m16n8k128 fragment 布局](../../all_in_one/9.5/images/ch09/mma/mma-168128-B.png)

![图：mma.m16n8k128 fragment 布局](../../all_in_one/9.5/images/ch09/mma/mma-168128-C.png)

#### 9.7.16.5.13. Matrix Fragments for mma.m16n8k256

`mma.m16n8k256` 的 A、B、C/D fragment 分配见表 67–69，线程/lane 布局见下图。

![表 67：mma.m16n8k256 fragment](../../all_in_one/9.5/images/ch09/mma/table-9.7.16-67.png)

![表 68：mma.m16n8k256 fragment](../../all_in_one/9.5/images/ch09/mma/table-9.7.16-68.png)

![表 69：mma.m16n8k256 fragment](../../all_in_one/9.5/images/ch09/mma/table-9.7.16-69.png)

![图：mma.m16n8k256 fragment 布局](../../all_in_one/9.5/images/ch09/mma/mma-168256-A.png)

![图：mma.m16n8k256 fragment 布局](../../all_in_one/9.5/images/ch09/mma/mma-168256-B_1.png)

![图：mma.m16n8k256 fragment 布局](../../all_in_one/9.5/images/ch09/mma/mma-168256-B_2.png)

![图：mma.m16n8k256 fragment 布局](../../all_in_one/9.5/images/ch09/mma/mma-168256-C.png)

#### 9.7.16.5.14. Multiply-and-Accumulate Instruction: mma

`mma`：执行矩阵乘加 `D = A*B + C`。

**用法（主要形式）**

```
// .f16
mma.sync.aligned.m8n8k4.alayout.blayout.dtype.f16.f16.ctype d, a, b, c;
mma.sync.aligned.m16n8k8.row.col.dtype.f16.f16.ctype d, a, b, c;
mma.sync.aligned.m16n8k16.row.col.dtype.f16.f16.ctype d, a, b, c;

.alayout = {.row, .col};
.blayout = {.row, .col};
.ctype = {.f16, .f32};
.dtype = {.f16, .f32};

// 备选浮点
mma.sync.aligned.m16n8k4.row.col.f32.tf32.tf32.f32 d, a, b, c;
mma.sync.aligned.m16n8k8.row.col.f32.atype.btype.f32 d, a, b, c;
mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 d, a, b, c;
mma.sync.aligned.shape.row.col.dtype.f8type.f8type.ctype d, a, b, c;
mma.sync.aligned.m16n8k32.row.col.kind.dtype.f8f6f4type.f8f6f4type.ctype d, a, b, c;

.atype = {.bf16, .tf32};
.btype = {.bf16, .tf32};
.f8type = {.e4m3, .e5m2};
.f8f6f4type = {.e4m3, .e5m2, .e3m2, .e2m3, .e2m1};
.shape = {.m16n8k16, .m16n8k32};
.kind = {.kind::f8f6f4};

// block scaling
mma.sync.aligned.m16n8k64.row.col.kind.block_scale{.scale_vec_size}.f32.e2m1.e2m1.f32.stype d, a, b, c, scale-a-data, {byte-id-a, thread-id-a}, scale-b-data, {byte-id-b, thread-id-b};

.kind = {.kind::mxf4};
.scale_vec_size = {.scale_vec::2X};
.stype = {.ue8m0};

mma.sync.aligned.m16n8k32.row.col.kind.block_scale{.scale_vec_size}.f32.f8f6f4type.f8f6f4type.f32.stype d, a, b, c, scale-a-data, {byte-id-a, thread-id-a}, scale-b-data, {byte-id-b, thread-id-b};

.kind = {.kind::mxf8f6f4};
.scale_vec_size = {.scale_vec::1X};
.stype = {.ue8m0};

// .f64
mma.sync.aligned.shape.row.col.f64.f64.f64.f64 d, a, b, c;
.shape = {.m8n8k4, .m16n8k4, .m16n8k8, .m16n8k16};

// 整型
mma.sync.aligned.shape.row.col{.satfinite}.s32.atype.btype.s32 d, a, b, c;
.shape = {.m8n8k16, .m16n8k16, .m16n8k32}
.atype = {.u8, .s8}; .btype = {.u8, .s8};

mma.sync.aligned.shape.row.col{.satfinite}.s32.atype.btype.s32 d, a, b, c;
.shape = {.m8n8k32, .m16n8k32, .m16n8k64}
.atype = {.u4, .s4}; .btype = {.u4, .s4};

// 单 bit
mma.sync.aligned.shape.row.col.s32.b1.b1.s32.bitOp.popc d, a, b, c;
.bitOp = {.xor, .and}
.shape = {.m8n8k128, .m16n8k128, .m16n8k256}
```

**指令描述**

执行 `MxNxK` 矩阵乘加：A 为 MxK，B 为 KxN，C/D 为 MxN。

`.block_scale` 表示 A、B 先分别乘以 `scale_A`、`scale_B`；`scale_A`/`scale_B` 元素类型由 `.stype` 指定，`.scale_vec_size` 指定 `scale_A` 的列数和 `scale_B` 的行数。`.kind`/`.stype`/`.scale_vec_size` 的合法组合见表 45。`.kind::mxf4` 未指定 `.scale_vec_size` 时默认 `2X`；`.kind::mxf8f6f4` 默认 `1X`；`.kind::mxf4nvf4` 必须显式指定。

warp 执行 `mma.sync.m8n8k4` 时计算 4 个 MMA；其余 `mma.sync` 每个 warp 计算一个 MMA。

单 bit `mma.sync` 中乘法替换为逻辑操作：`.xor.popc`/`.and.popc` 计算 A 的 k-bit 行与 B 的 k-bit 列的 XOR/AND，再 popc，结果加到 C 并写入 D。

`a`、`b` 是乘数矩阵 A/B，`c`、`d` 是累加器/目标矩阵，按 fragment 分布在线程间。指定 `.block_scale` 时，`scale-a-data`/`scale-b-data` 是 `scale_A`/`scale_B` 的元数据，`{byte-id-a,thread-id-a}`/`{byte-id-b,thread-id-b}` 是选择器；`scale-*-data` 为 `.b32`，selector 为 16-bit 无符号整数。细节见 9.7.16.3。

`.dtype`/`.atype`/`.btype`/`.ctype` 表示 D/A/B/C 元素类型，`.stype` 表示 `scale_A`/`scale_B` 元素类型。类型限制：

- `.m8n8k4`：`.ctype` 为 `.f32` 时 `.dtype` 也必须 `.f32`；
- `.m16n8k8`：`.dtype == .ctype`，`.atype == .btype`；
- `.m16n8k16`/`.m16n8k32`：`.dtype == .ctype`。

`.alayout`/`.blayout` 表示 A/B 的 row-major/column-major。

`.kind::mxf8f6f4`/`.kind::f8f6f4` 时，4-bit/6-bit 浮点元素必须放在 8-bit 容器中：`.e2m1` 位于容器中间 4 位，上下各 2 位 padding；`.e3m2`/`.e2m3` 位于低 6 位，高 2 位 padding。`.kind::mxf4`/`.kind::mxf4nvf4` 的 `.e2m1` 不需要显式 padding。

**精度与舍入**

`.f16`：逐元素乘法至少单精度；`.ctype`/`.dtype` 为 `.f32` 时累加至少单精度；二者都 `.f16` 时累加至少半精度。累加顺序、舍入、subnormal 未指定。

`.e4m3`/`.e5m2`/`.e3m2`/`.e2m3`/`.e2m1`：乘法用指定精度，累加至少单精度；累加顺序、舍入、subnormal 未指定。

`.bf16`/`.tf32`：乘法用指定精度，累加至少单精度；累加顺序、舍入、subnormal 未指定。

`.f64`：乘加精度与 `.f64` 融合乘加相同。舍入修饰符：`.rn`（默认）、`.rz`、`.rm`、`.rp`。

整型：`.s32` 累加器。`.satfinite` 时溢出钳制到 `MIN_INT32..MAX_INT32`；未指定时回绕。

必须指定 `.sync`/`.aligned`；warp 内线程必须使用相同限定符，否则行为未定义。

**注意事项**

使用 `.m16n8k4`/`.m16n8k8`/`.m16n8k16` 双精度 `mma` 时，编译至少需要 64 个寄存器。

**PTX ISA 注意事项**

PTX ISA 6.4 引入；`.m16n8k8` 的 f16 在 6.5；`.m8n8k16` 的 u8/s8、`.m8n8k32` 的 u4/s4 在 6.5；`.m8n8k4` 的 f64、`.m16n8k16` 的 f16、bf16/tf32、整型新 shape、单 bit 在 7.0；单 bit `.and` 在 7.1；f64 新 shape 在 7.8；FP8 在 8.4；`.m16n8k16`+f16 dtype/ctype 的 FP8 在 8.7；e3m2/e2m3/e2m1 在 8.7；`.kind`/`.block_scale`/`.scale_vec_size` 在 8.7；`.scale_vec::4X` + `.ue8m0` + `.kind::mxf4nvf4` 在 9.1。

**目标 ISA 注意事项**

要求 `sm_70`；`.m8n8k4` f16 要求 `sm_70`（针对 `sm_70` 优化，其他架构性能可能显著降低）；`.m16n8k8` f16、`.m8n8k16` 整型、`.m8n8k32` u4/s4、`.m8n8k128` 单 bit 要求 `sm_75`；f64 `.m8n8k4`、`.m16n8k16` f16、bf16/tf32、整型新 shape、单 bit 新 shape 要求 `sm_80`；单 bit `.and` 要求 `sm_80`；f64 新 shape 要求 `sm_90`；e4m3/e5m2 要求 `sm_89`；e3m2/e2m3/e2m1、`.kind`/`.block_scale`/`.scale_vec_size` 要求 `sm_120a`（8.8 起支持 `sm_120f`）。

**例子**

```
.reg .f16x2 %Ra<2> %Rb<2> %Rc<4> %Rd<4>
mma.sync.aligned.m8n8k4.row.col.f16.f16.f16.f16
{%Rd0, %Rd1, %Rd2, %Rd3},
{%Ra0, %Ra1},
{%Rb0, %Rb1},
{%Rc0, %Rc1, %Rc2, %Rc3};

.reg .f16x2 %Ra<2> %Rb<2> %Rc<4>
.reg .f32 %Rd<8>
mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f16
{%Rd0, %Rd1, %Rd2, %Rd3, %Rd4, %Rd5, %Rd6, %Rd7},
{%Ra0, %Ra1},
{%Rb0, %Rb1},
{%Rc0, %Rc1, %Rc2, %Rc3};
```

#### 9.7.16.5.15. Warp-level matrix load instruction: ldmatrix

`ldmatrix`：从 shared memory 协作加载矩阵 fragment。

**用法**

```
ldmatrix.sync.aligned.m8n8.x1.shared{::cta}.b16 r, [p];
ldmatrix.sync.aligned.m8n8.x2.shared{::cta}.b16 r, [p];
ldmatrix.sync.aligned.m8n8.x4.shared{::cta}.b16 r, [p];

ldmatrix.sync.aligned.m8n8.x1.trans.shared{::cta}.b16 r, [p];
ldmatrix.sync.aligned.m8n8.x2.trans.shared{::cta}.b16 r, [p];
ldmatrix.sync.aligned.m8n8.x4.trans.shared{::cta}.b16 r, [p];
```

**指令描述**

warp 内所有线程协作，从 shared memory 加载一个或多个 8x8 `.b16` 矩阵到寄存器。`.x1`/`.x2`/`.x4` 指定加载 1/2/4 个 8x8 矩阵；`.trans` 表示转置。

`p` 是每个线程提供的 shared memory 地址，指定其要加载的行；地址必须 16B 对齐。目标 `r` 是花括号向量表达式，保存 fragment。

`ldmatrix` 是 weak 内存操作，必须 `.sync`/`.aligned`；warp 内线程必须使用相同限定符，否则行为未定义。

fragment 布局：

![图：ldmatrix x1 fragment](../../all_in_one/9.5/images/ch09/mma/mma-ldmatrix-fragments.png)

![图：ldmatrix x2 fragment](../../all_in_one/9.5/images/ch09/mma/mma-ldmatrix-fragments-816.png)

![图：ldmatrix x4 fragment](../../all_in_one/9.5/images/ch09/mma/mma-ldmatrix-fragments-1616.png)

表 70–73 给出地址/寄存器对应：

![表 70：ldmatrix 地址/寄存器（1）](../../all_in_one/9.5/images/ch09/mma/table-9.7.16-70.png)

![表 71：ldmatrix 地址/寄存器（2）](../../all_in_one/9.5/images/ch09/mma/table-9.7.16-71.png)

![表 72：ldmatrix 地址/寄存器（3）](../../all_in_one/9.5/images/ch09/mma/table-9.7.16-72.png)

![表 73：ldmatrix 地址/寄存器（4）](../../all_in_one/9.5/images/ch09/mma/table-9.7.16-73.png)

**PTX ISA 注意事项**

PTX ISA 7.0 引入；`.trans` 在 7.8 引入；`::cta` 在 7.8 引入。

**目标 ISA 注意事项**

要求 `sm_75` 或更高。

**例子**

```
ldmatrix.sync.aligned.m8n8.x4.shared.b16 {r0,r1,r2,r3}, [addr];
ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {r0,r1,r2,r3}, [addr];
```

#### 9.7.16.5.16. Warp-level matrix store instruction: stmatrix

`stmatrix`：把矩阵 fragment 协作存储到 shared memory。

**用法**

```
stmatrix.sync.aligned.m8n8.x1.shared{::cta}.b16 [p], r;
stmatrix.sync.aligned.m8n8.x2.shared{::cta}.b16 [p], r;
stmatrix.sync.aligned.m8n8.x4.shared{::cta}.b16 [p], r;

stmatrix.sync.aligned.m8n8.x1.trans.shared{::cta}.b16 [p], r;
stmatrix.sync.aligned.m8n8.x2.trans.shared{::cta}.b16 [p], r;
stmatrix.sync.aligned.m8n8.x4.trans.shared{::cta}.b16 [p], r;
```

**指令描述**

warp 内所有线程协作，把寄存器 `r` 中的 1/2/4 个 8x8 `.b16` 矩阵写入 `p` 指定的 shared memory。`.trans` 表示转置；`p` 必须 16B 对齐。

fragment 布局：

![图：stmatrix fragment](../../all_in_one/9.5/images/ch09/mma/mma-stmatrix-fragments.png)

![图：stmatrix 16x8 fragment](../../all_in_one/9.5/images/ch09/mma/mma-stmatrix-fragments-168.png)

地址/寄存器对应见表 74：

![表 74：stmatrix 地址/寄存器](../../all_in_one/9.5/images/ch09/mma/table-9.7.16-74.png)

必须 `.sync`/`.aligned`，warp 内线程必须使用相同限定符，否则行为未定义。`stmatrix` 是 weak 内存操作。

**PTX ISA 注意事项**

PTX ISA 7.8 引入。

**目标 ISA 注意事项**

要求 `sm_90` 或更高。

**例子**

```
stmatrix.sync.aligned.m8n8.x4.shared.b16 [addr], {r0,r1,r2,r3};
```

#### 9.7.16.5.17. Warp-level matrix transpose instruction: movmatrix

`movmatrix`：在寄存器中转置矩阵 fragment。

**用法**

```
movmatrix.sync.aligned.m8n8.trans.b16 d, a;
```

**指令描述**

对 8x8 `.b16` 矩阵 fragment 做转置，从 `a` 移到 `d`。该指令由 warp 协作完成，必须 `.sync`/`.aligned`；warp 内线程必须使用相同限定符，否则行为未定义。

源/目标 fragment 布局：

![图：movmatrix 源 fragment](../../all_in_one/9.5/images/ch09/mma/mma-movmatrix-fragments-src.png)

![图：movmatrix 目标 fragment](../../all_in_one/9.5/images/ch09/mma/mma-movmatrix-fragments-dst.png)

**PTX ISA 注意事项**

PTX ISA 7.8 引入。

**目标 ISA 注意事项**

要求 `sm_75` 或更高。

**例子**

```
movmatrix.sync.aligned.m8n8.trans.b16 d, a;
```

### 9.7.16.6. Matrix multiply-accumulate operation using mma.sp instruction with sparse matrix A

本节介绍 A 为稀疏矩阵时的 warp 级 `mma.sp{::ordered_metadata}`。A 必须是 structured sparse 矩阵：每行 50% 为零，零的分布符合 shape 相关粒度。对 `MxNxK` 稀疏操作，MxK 的 A 被压缩为 `MxK/2` 个元素；A 的每个 K 宽行有 50% 零，剩余 K/2 个非零元素打包在 A 操作数中，这些元素到 K 宽行的映射由 metadata 显式给出。

#### 9.7.16.6.1. Sparse matrix storage

稀疏矩阵 A 的粒度定义为：行内一个 sub-chunk 中非零元素数与该 sub-chunk 总元素数之比，sub-chunk 大小由 shape 决定。例如 16x16 的 A，稀疏度为 2:4：矩阵行中每个 4 元素向量（4 个连续元素的 sub-chunk）含 2 个零；每个非零元素在 sub-chunk 中的索引存在 metadata 操作数中。metadata 的 `0b0000`、`0b0101`、`0b1010`、`0b1111` 是非法值，会导致未定义行为。四个连续线程中，一个或多个线程根据 shape 存储整组的 metadata；这些线程由 sparsity selector 指定。

图 114 是 16x16 A 的稀疏表示及 sparsity selector 示例：

![图 114：Sparse MMA storage 示例](../../all_in_one/9.5/images/ch09/mma/sparse-mma-storage-example.png)

**`.f16`/`.bf16`：** `.m16n8k16`/`.m16n8k32` 的 A 为 2:4 稀疏：每 4 个相邻元素中 2 零 2 非零，仅存两个非零元素，位置由 metadata 中两个 2-bit 索引表示。对 `mma.sp::ordered_metadata`，索引有意义值为 `0b0100`、`0b1000`、`0b1001`、`0b1100`、`0b1101`、`0b1110`；其他值行为未定义。

![图 115：.f16/.bf16 的稀疏 metadata 示例](../../all_in_one/9.5/images/ch09/mma/f16-metadata-example.png)

sparsity selector：`.m16n8k16` 由四个连续线程中的一个线程提供整组 metadata（值 0–3）；`.m16n8k32` 由 thread-pair 提供，selector 必须为 0（T0,T1）或 1（T2,T3），其他值未定义。

**`.tf32`：** A 为 1:2 稀疏：每 2 个相邻元素中 1 零 1 非零，仅存非零元素，位置由 metadata 的 4-bit 索引表示。有意义索引只有 `0b1110` 和 `0b0100`；其他值未定义。

![图 116：.tf32 的稀疏 metadata 示例](../../all_in_one/9.5/images/ch09/mma/tf32-metadata-example.png)

selector：`.m16n8k8` 由一个线程提供整组 metadata（0–3）；`.m16n8k16` 由 thread-pair 提供，selector 为 0 或 1。

**整型：** `.u8`/`.s8` 的 A 为 2:4 稀疏，metadata 两个 2-bit 索引；`mma.sp::ordered_metadata` 的有意义值为 `0b0100`、`0b1000`、`0b1001`、`0b1100`、`0b1101`、`0b1110`。

![图 117：.u8/.s8 的稀疏 metadata 示例](../../all_in_one/9.5/images/ch09/mma/u8s8-metadata-example.png)

`.u4`/`.s4` 的 A 为 4:8 稀疏：每 8 个相邻元素中 4 零 4 非零，零/非零按 2 元素 sub-chunk 聚集，即每个 2 宽 sub-chunk 必须全零或全非零；仅存 4 个非零值，两个非零 2 宽 sub-chunk 的位置由 metadata 两个 2-bit 索引表示。有意义索引同上。

![图 118：.u4/.s4 的稀疏 metadata 示例](../../all_in_one/9.5/images/ch09/mma/u4s4-metadata-example.png)

selector：`.m16n8k32` 的 `.u8/.s8` 和 `.m16n8k64` 的 `.u4/.s4` 由 thread-pair 提供，selector 为 0 或 1；`.m16n8k64` 的 `.u8/.s8` 和 `.m16n8k128` 的 `.u4/.s4` 由四个线程共同提供，selector 必须为 0。

**FP8/FP6/FP4（`.kind::f8f6f4`/`.kind::mxf8f6f4`）：** `.e4m3`/`.e5m2`/`.e3m2`/`.e2m3`/`.e2m1` 的 A 为 2:4 稀疏，metadata 两个 2-bit 索引；有意义值同上。

![图 119：FP8/FP6/FP4 的稀疏 metadata 示例](../../all_in_one/9.5/images/ch09/mma/fp8-metadata-example.png)

`.m16n8k64` 由四个线程共同提供 metadata，selector 必须为 0。

**FP4（`.kind::mxf4`/`.kind::mxf4nvf4`）：** `.e2m1` 的 A 为 4:8 稀疏，规则同 `.u4/.s4` 的 4:8；metadata 两个 2-bit 索引，有意义值同上。

![图 120：.e2m1（.kind::mxf4/mxf4nvf4）的稀疏 metadata 示例](../../all_in_one/9.5/images/ch09/mma/fp4-metadata-example.png)

`.m16n8k128` 由四个线程共同提供 metadata，selector 必须为 0。

#### 9.7.16.6.2. Matrix fragments for multiply-accumulate operation with sparse matrix A

本节说明线程寄存器内容与各矩阵 fragment、sparsity metadata 的关联。约定：A 只描述 fragment 布局（寄存器向量大小及与矩阵数据的关联）；B 在 dense mma 未覆盖的 shape/type 组合给出图示；C/D 的 shape/type 组合与 dense mma 相同，不再重复；metadata 给出 A 元素索引与 metadata 操作数内容的关联。记号 `Tk: [m..n]` 在单元格 `[x][y..z]` 中表示：`%laneid=k` 的线程 metadata 操作数中第 m..n 位（m 更高）包含 A 的 chunk `[x][y]..[x][z]` 中非零元素的索引。

##### 9.7.16.6.2.1. Matrix Fragments for sparse mma.m16n8k16 with .f16 and .bf16 types

A 的 fragment：

![表 75：sparse m16n8k16 .f16/.bf16 的 A fragment](../../all_in_one/9.5/images/ch09/mma/table-9.7.16-75.png)

![图 121：sparse m16n8k16 A（.f16/.bf16）](../../all_in_one/9.5/images/ch09/mma/sparse-mma-16816-f16-bf16-A.png)

```
groupID = %laneid >> 2
threadID_in_group = %laneid % 4
row = groupID for a0 and a1
 groupID + 8 for a2 and a3
col = [firstcol ... lastcol] // 按非零元素映射
firstcol = threadID_in_group * 4
lastcol = firstcol + 3
```

B、C、D 与 dense `mma.m16n8k16` 的 `.f16/.bf16` 相同。

metadata：`.b32` 寄存器，含 16 个 2-bit 向量，每个存 A 的 4 宽 chunk 中一个非零元素的索引：

![图 122：sparse m16n8k16 .f16/.bf16 metadata](../../all_in_one/9.5/images/ch09/mma/sparse-mma-metadata-16816-f16bf16.png)

##### 9.7.16.6.2.2. Matrix Fragments for sparse mma.m16n8k32 with .f16 and .bf16 types

A：

![表 76：sparse m16n8k32 .f16/.bf16 的 A fragment](../../all_in_one/9.5/images/ch09/mma/table-9.7.16-76.png)

![图 123：sparse m16n8k32 A（.f16/.bf16）](../../all_in_one/9.5/images/ch09/mma/sparse-mma-16832-f16-bf16-A.png)

```
row = groupID for ai where 0 <= i < 2 || 4 <= i < 6
 groupID + 8 Otherwise
col = [firstcol ... lastcol]
firstcol = threadID_in_group * 4 For ai where i < 4
 (threadID_in_group * 4) + 16 for ai where i >= 4
lastcol = firstcol + 3
```

B：

![表 77：sparse m16n8k32 .f16/.bf16 的 B fragment](../../all_in_one/9.5/images/ch09/mma/table-9.7.16-77.png)

![图 124：sparse m16n8k32 B（.f16/.bf16）](../../all_in_one/9.5/images/ch09/mma/sparse-mma-16832-f16bf16-B.png)

C/D 与 dense `mma.m16n8k16` 的 `.f16/.bf16` 相同。

metadata：

![图 125：sparse m16n8k32 .f16/.bf16 metadata](../../all_in_one/9.5/images/ch09/mma/sparse-mma-metadata-16832-f16bf16.png)

##### 9.7.16.6.2.3. Matrix Fragments for sparse mma.m16n8k16 with .tf32 floating point type

A：

![表 78：sparse m16n8k16 .tf32 的 A fragment](../../all_in_one/9.5/images/ch09/mma/table-9.7.16-78.png)

![图 126：sparse m16n8k16 A（.tf32）](../../all_in_one/9.5/images/ch09/mma/sparse-mma-16816-tf32-A.png)

```
row = groupID for a0 and a2
 groupID + 8 for a1 and a3
col = [firstcol ... lastcol]
firstcol = threadID_in_group * 2 for a0 and a1
 (threadID_in_group * 2) + 8 for a2 and a3
lastcol = firstcol + 1
```

B：

![表 79：sparse m16n8k16 .tf32 的 B fragment](../../all_in_one/9.5/images/ch09/mma/table-9.7.16-79.png)

![图 127：sparse m16n8k16 B（.tf32）](../../all_in_one/9.5/images/ch09/mma/sparse-mma-16816-tf32-B.png)

C/D 与 dense `mma.m16n8k16` 浮点相同。

metadata：`.b32` 含 8 个 4-bit 向量，每个存 2 宽 chunk 的非零索引：

![图 128：sparse m16n8k16 .tf32 metadata](../../all_in_one/9.5/images/ch09/mma/sparse-mma-metadata-16816-tf32.png)

##### 9.7.16.6.2.4. Matrix Fragments for sparse mma.m16n8k8 with .tf32 floating point type

A：

![表 80：sparse m16n8k8 .tf32 的 A fragment](../../all_in_one/9.5/images/ch09/mma/table-9.7.16-80.png)

![图 129：sparse m16n8k8 A（.tf32）](../../all_in_one/9.5/images/ch09/mma/sparse-mma-1688-tf32-A.png)

```
row = groupID for a0
 groupID + 8 for a1
col = [firstcol ... lastcol]
firstcol = threadID_in_group * 2
lastcol = firstcol + 1
```

B/C/D 与 dense `mma.m16n8k8` 的 `.tf32` 相同。metadata：

![图 130：sparse m16n8k8 .tf32 metadata](../../all_in_one/9.5/images/ch09/mma/sparse-mma-metadata-1688-tf32.png)

##### 9.7.16.6.2.5. Matrix Fragments for sparse mma.m16n8k32 with .u8 / .s8 integer type

A：

![表 81：sparse m16n8k32 .u8/.s8 的 A fragment](../../all_in_one/9.5/images/ch09/mma/table-9.7.16-81.png)

![图 131：sparse m16n8k32 A（.u8/.s8）](../../all_in_one/9.5/images/ch09/mma/sparse-mma-16832-u8s8-A.png)

```
row = groupID for ai where 0 <= i < 4
 groupID + 8 Otherwise
col = [firstcol ... lastcol]
firstcol = threadID_in_group * 8
lastcol = firstcol + 7
```

B/C/D 与 dense `mma.m16n8k32` 相同。metadata：

![图 132：sparse m16n8k32 .u8/.s8 metadata](../../all_in_one/9.5/images/ch09/mma/sparse-mma-metadata-16832-u8s8.png)

##### 9.7.16.6.2.6. Matrix Fragments for sparse mma.m16n8k64 with .u8 / .s8 / .e4m3 / .e5m2 type

A：

![表 82：sparse m16n8k64 的 A fragment](../../all_in_one/9.5/images/ch09/mma/table-9.7.16-82.png)

列 0–31：

![图 133：sparse m16n8k64 A 列 0–31](../../all_in_one/9.5/images/ch09/mma/sparse-mma-16864-u8s8-A-first32col.png)

列 32–63：

![图 134：sparse m16n8k64 A 列 32–63](../../all_in_one/9.5/images/ch09/mma/sparse-mma-16864-u8s8-A-last32col.png)

```
row = groupID for ai where 0 <= i < 4 || 8 <= i < 12
 groupID + 8 Otherwise
col = [firstcol ... lastcol]
firstcol = threadID_in_group * 8 For ai where i < 8
 (threadID_in_group * 8) + 32 For ai where i >= 8
lastcol = firstcol + 7
```

B：

![表 83：sparse m16n8k64 的 B fragment](../../all_in_one/9.5/images/ch09/mma/table-9.7.16-83.png)

![图 135：sparse m16n8k64 B 行 0–15](../../all_in_one/9.5/images/ch09/mma/sparse-mma-16864-u8s8-B1.png)

![图 136：sparse m16n8k64 B 行 16–31](../../all_in_one/9.5/images/ch09/mma/sparse-mma-16864-u8s8-B2.png)

![图 137：sparse m16n8k64 B 行 32–47](../../all_in_one/9.5/images/ch09/mma/sparse-mma-16864-u8s8-B3.png)

![图 138：sparse m16n8k64 B 行 48–63](../../all_in_one/9.5/images/ch09/mma/sparse-mma-16864-u8s8-B4.png)

C/D 与 dense `mma.m16n8k16` 整型相同。metadata：

![图 139：sparse m16n8k64 metadata 列 0–31](../../all_in_one/9.5/images/ch09/mma/sparse-mma-metadata-16864-u8s8-first32col.png)

![图 140：sparse m16n8k64 metadata 列 32–63](../../all_in_one/9.5/images/ch09/mma/sparse-mma-metadata-16864-u8s8-last32col.png)

##### 9.7.16.6.2.7. Matrix Fragments for sparse mma.m16n8k64 with .u4 / .s4 integer type

A：

![表 84：sparse m16n8k64 .u4/.s4 的 A fragment](../../all_in_one/9.5/images/ch09/mma/table-9.7.16-84.png)

![图 141：sparse m16n8k64 A（.u4/.s4）](../../all_in_one/9.5/images/ch09/mma/sparse-mma-16864-u4s4-A.png)

```
row = groupID for ai where 0 <= i < 8
 groupID + 8 Otherwise
col = [firstcol ... lastcol]
firstcol = threadID_in_group * 16
lastcol = firstcol + 15
```

B/C/D 与 dense `mma.m16n8k64` 相同。metadata：

![图 142：sparse m16n8k64 .u4/.s4 metadata](../../all_in_one/9.5/images/ch09/mma/sparse-mma-metadata-16864-u4s4.png)

##### 9.7.16.6.2.8. Matrix Fragments for sparse mma.m16n8k128 with .u4 / .s4 integer type

A：

![表 85：sparse m16n8k128 的 A fragment](../../all_in_one/9.5/images/ch09/mma/table-9.7.16-85.png)

列 0–63：

![图 143：sparse m16n8k128 A 列 0–63](../../all_in_one/9.5/images/ch09/mma/sparse-mma-168128-u4s4-A-first64col.png)

列 64–127：

![图 144：sparse m16n8k128 A 列 64–127](../../all_in_one/9.5/images/ch09/mma/sparse-mma-168128-u4s4-A-last64col.png)

```
row = groupID for ai where 0 <= i < 8 || 16 <= i < 24
 groupID + 8 Otherwise
col = [firstcol ... lastcol]
firstcol = threadID_in_group * 16 For ai where i < 16
 (threadID_in_group * 16) + 64 For ai where i >= 16
lastcol = firstcol + 15
```

B：

![表 86：sparse m16n8k128 的 B fragment](../../all_in_one/9.5/images/ch09/mma/table-9.7.16-86.png)

![图 145：sparse m16n8k128 B 行 0–31](../../all_in_one/9.5/images/ch09/mma/sparse-mma-168128-u4s4-B1.png)

![图 146：sparse m16n8k128 B 行 32–63](../../all_in_one/9.5/images/ch09/mma/sparse-mma-168128-u4s4-B2.png)

![图 147：sparse m16n8k128 B 行 64–95](../../all_in_one/9.5/images/ch09/mma/sparse-mma-168128-u4s4-B3.png)

![图 148：sparse m16n8k128 B 行 96–127](../../all_in_one/9.5/images/ch09/mma/sparse-mma-168128-u4s4-B4.png)

C/D 与 dense `mma.m16n8k64` 相同。metadata：

![图 149：sparse m16n8k128 metadata 列 0–63](../../all_in_one/9.5/images/ch09/mma/sparse-mma-metadata-168128-u4s4-first64col.png)

![图 150：sparse m16n8k128 metadata 列 64–127](../../all_in_one/9.5/images/ch09/mma/sparse-mma-metadata-168128-u4s4-last64col.png)

#### 9.7.16.6.3. Multiply-and-Accumulate Instruction: mma.sp / mma.sp::ordered_metadata

`mma.sp`/`mma.sp::ordered_metadata`：A 为稀疏矩阵的矩阵乘加。

**用法（主要形式）**

```
// .f16
mma.spvariant.sync.aligned.m16n8k16.row.col.dtype.f16.f16.ctype d, a, b, c, e, f;
mma.spvariant.sync.aligned.m16n8k32.row.col.dtype.f16.f16.ctype d, a, b, c, e, f;

.ctype = {.f16, .f32};
.dtype = {.f16, .f32};
.spvariant = {.sp, .sp::ordered_metadata};

// 备选浮点
mma.spvariant.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 d, a, b, c, e, f;
mma.spvariant.sync.aligned.m16n8k32.row.col.f32.bf16.bf16.f32 d, a, b, c, e, f;
mma.spvariant.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 d, a, b, c, e, f;
mma.spvariant.sync.aligned.m16n8k16.row.col.f32.tf32.tf32.f32 d, a, b, c, e, f;
mma.spvariant.sync.aligned.m16n8k64.row.col.f32.f8type.f8type.f32 d, a, b, c, e, f;
mma.sp::ordered_metadata.sync.aligned.m16n8k64.row.col.kind.dtype.f8f6f4type.f8f6f4type.ctype d, a, b, c, e, f;

.f8type = {.e4m3, .e5m2};
.f8f6f4type = {.e4m3, .e5m2, .e3m2, .e2m3, .e2m1};
.kind = {.kind::f8f6f4};

// 整型
mma.spvariant.sync.aligned.shape.row.col{.satfinite}.s32.atype.btype.s32 d, a, b, c, e, f;
.shape = {.m16n8k32, .m16n8k64}
.atype = {.u8, .s8}; .btype = {.u8, .s8};

mma.spvariant.sync.aligned.shape.row.col{.satfinite}.s32.atype.btype.s32 d, a, b, c, e, f;
.shape = {.m16n8k64, .m16n8k128}
.atype = {.u4, .s4}; .btype = {.u4, .s4};
```

**指令描述**

执行 `MxNxK` 矩阵乘加，A 为 MxK 的 structured sparse 矩阵，B 为 KxN，C/D 为 MxN。`mma.sp.sync`/`mma.sp::ordered_metadata.sync` 每个 warp 计算一个 MMA。

`.block_scale` 表示 A、B 先分别乘以 `scale_A`、`scale_B`，`.stype` 指定 scale 元素类型，`.scale_vec_size` 指定 `scale_A` 列数/`scale_B` 行数；合法组合见 9.7.16.3 表 45。`.kind::mxf4` 默认 `2X`，`.kind::mxf8f6f4` 默认 `1X`，`.kind::mxf4nvf4` 必须显式指定。

`a`、`b` 是乘数 A/B，`c`、`d` 是累加器/目标；`e` 是 32-bit sparsity metadata，`f` 是 32-bit 常量 sparsity selector，取值 0..3。指定 `.block_scale` 时，`scale-a-data`/`scale-b-data` 为 `.b32` scale 元数据，`{byte-id-a,thread-id-a}`/`{byte-id-b,thread-id-b}` 为 16-bit selector。

`mma.sp::ordered_metadata` 要求 metadata 索引从 LSB 开始按递增顺序排列，否则行为未定义。

`.dtype`/`.atype`/`.btype`/`.ctype` 表示 D/A/B/C 元素类型，`.stype` 表示 scale 元素类型；`.m16n8k16`/`.m16n8k32`/`.m16n8k64` 中 `.dtype == .ctype`。

`.kind::mxf8f6f4`/`.kind::f8f6f4` 的 4/6-bit 元素 packing 规则与 dense `mma` 相同：`.e2m1` 位于 8-bit 容器中间 4 位、上下各 2 位 padding；`.e3m2`/`.e2m3` 位于低 6 位、高 2 位 padding。`.kind::mxf4`/`.mxf4nvf4` 的 `.e2m1` 不需要显式 padding。

精度/舍入规则与 dense `mma` 对应：`.f16` 乘至少单精度，`.f32` 累加至少单精度，`.f16`+`.f16` 至少半精度；FP8/FP6/FP4 乘用指定精度、累加至少单精度；`.bf16`/`.tf32` 乘用指定精度、累加至少单精度。累加顺序、舍入、subnormal 未指定。

整型用 `.s32` 累加器；`.satfinite` 时溢出钳制到 `MIN_INT32..MAX_INT32`，否则回绕。

必须 `.sync`/`.aligned`；warp 内线程必须使用相同限定符，否则行为未定义。

**注意事项**

`mma.sp` 在某些目标架构上性能可能显著降低，建议使用 `mma.sp::ordered_metadata`。

**PTX ISA 注意事项**

PTX ISA 7.1 引入；e4m3/e5m2 在 8.4；`mma.sp::ordered_metadata` 在 8.5；`.m16n8k32`+f16 dtype/ctype 的 FP8 在 8.7；e3m2/e2m3/e2m1 在 8.7；`.kind`/`.block_scale`/`.scale_vec_size` 在 8.7；`.scale_vec::4X`+`.ue8m0`+`.kind::mxf4nvf4` 在 9.1。

**目标 ISA 注意事项**

要求 `sm_80`；e4m3/e5m2 要求 `sm_89`；`mma.sp::ordered_metadata` 要求 `sm_80`；`.m16n8k32`+f16 dtype/ctype 的 FP8 要求 `sm_120`；e3m2/e2m3/e2m1、`.kind`/`.block_scale`/`.scale_vec_size` 要求 `sm_120a`（8.8 起支持同 family `sm_120f`）；`.kind::mxf4nvf4`/`.kind::mxf4` 支持 `sm_120a`/`sm_121a`。

**例子**

```
.reg .f16x2 %Ra<2> %Rb<2> %Rc<2> %Rd<2>
.reg .b32 %Re;
mma.sp.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16
 {%Rd0, %Rd1},
 {%Ra0, %Ra1},
 {%Rb0, %Rb1},
 {%Rc0, %Rc1}, %Re, 0x1;

mma.sp::ordered_metadata.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16
 {%Rd0, %Rd1},
 {%Ra0, %Ra1},
 {%Rb0, %Rb1},
 {%Rc0, %Rc1}, %Re, 0x1;

.reg .b32 %Ra<2>, %Rb<2>;
.reg .f32 %Rc<4>, %Rd<4>;
.reg .b32 %Re;
mma.sp.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32
 {%Rd0, %Rd1, %Rd2, %Rd3},
 {%Ra0, %Ra1},
 {%Rb0, %Rb1},
 {%Rc0, %Rc1, %Rc2, %Rc3}, %Re, 0x1;

.reg .b32 %Ra<4>, %Rb<4>;
.reg .f32 %Rc<4>, %Rd<4>;
.reg .b32 %Re;
mma.sp.sync.aligned.m16n8k64.row.col.f32.e5m2.e4m3.f32
 {%Rd0, %Rd1, %Rd2, %Rd3},
 {%Ra0, %Ra1, %Ra2, %Ra3},
 {%Rb0, %Rb1, %Rb2, %Rb3},
 {%Rc0, %Rc1, %Rc2, %Rc3}, %Re, 0;

.reg .b32 %Ra<4>, %Rb<4>, %Rc<4>, %Rd<4>;
.reg .u32 %Re;
mma.sp.sync.aligned.m16n8k32.row.col.satfinite.s32.u8.u8.s32
 {%Rd0, %Rd1, %Rd2, %Rd3},
 {%Ra0, %Ra1},
 {%Rb0, %Rb1},
 {%Rc0, %Rc1, %Rc2, %Rc3}, %Re, 0x1;

mma.sp.sync.aligned.m16n8k128.row.col.satfinite.s32.u4.u4.s32
 {%Rd0, %Rd1, %Rd2, %Rd3},
 {%Ra0, %Ra1, %Ra2, %Ra3},
 {%Rb0, %Rb1, %Rb2, %Rb3},
 {%Rc0, %Rc1, %Rc2, %Rc3}, %Re, 0x0;
```

## 9.7.17. Asynchronous Warpgroup Level Matrix Multiply-Accumulate Instructions

warpgroup 级矩阵乘加形式为：

```
D = A * B + D
D = A * B   // 禁用 accumulator D 的输入
```

wgmma 指令由 warpgroup 内所有线程协作完成：

1. 把 A、B、D 加载到寄存器或 shared memory；
2. 执行 fence：`wgmma.fence` 标记 warpgroup 的寄存器/shared memory 已写入；`fence.proxy.async` 使 generic proxy 操作对 async proxy 可见；
3. 用 `wgmma.mma_async` 发起异步乘加，操作在 async proxy 中执行；
4. 用 `wgmma.commit_group` 创建 wgmma-group 并提交此前未提交的 `wgmma.mma_async`；
5. 用 `wgmma.wait_group` 等待所需 group 完成；group 完成后，所有 `wgmma.mma_async` 已执行完毕。

### 9.7.17.1. Warpgroup

warpgroup 是四个连续 warp 的集合，且第一个 warp 的 warp-rank 是 4 的倍数。warp-rank 定义为：

```
(%tid.x + %tid.y * %ntid.x + %tid.z * %ntid.x * %ntid.y) / 32
```

### 9.7.17.2. Matrix Shape

`wgmma.mma_async` 支持有限的 `MxNxK` 形状：A 为 MxK，B 为 KxN，D 为 MxN。各类型支持的形状：

![表 1：WGMMA 矩阵形状](../../all_in_one/9.5/images/ch09/wgmma/table-9.7.17-01.png)

### 9.7.17.3. Matrix Data-types

矩阵乘加分别支持整型、浮点、sub-byte 整型和单 bit 类型；所有操作数必须属于同一基本类别。浮点操作中不同矩阵操作数可以有不同精度；整型操作中 A、B 必须同类型（同为有符号或同为无符号）。

![表 2：WGMMA 数据类型](../../all_in_one/9.5/images/ch09/wgmma/table-9.7.17-02.png)

### 9.7.17.4. Async Proxy

`wgmma.mma_async` 在 async proxy 中执行。跨代理访问同一内存位置需要 cross-proxy fence；async proxy 使用 `fence.proxy.async` 在 generic proxy 和 async proxy 之间同步。

`wgmma.mma_async` 完成后隐含一次 generic-async proxy fence，因此观察到完成后结果对 generic proxy 可见。必须用 `wgmma.commit_group`/`wgmma.wait_group` 等待完成。

### 9.7.17.5. Asynchronous Warpgroup Level Matrix Multiply-Accumulate Operation using wgmma.mma_async instruction

本节介绍 `wgmma.mma_async` 及矩阵组织。

#### 9.7.17.5.1. Register Fragments and Shared Memory Matrix Layouts

A 可以在寄存器或 shared memory；B 必须在 shared memory。shared memory 矩阵起始地址必须 16B 对齐。

**寄存器 fragment：**

`.m64nNk16` 的 A：

![表 3：m64nNk16 的 A fragment](../../all_in_one/9.5/images/ch09/wgmma/table-9.7.17-03.png)

![图：m64nNk16 A](../../all_in_one/9.5/images/ch09/wgmma/wgmma-64N16-A.png)

D：

![表 4：m64nNk16 的 D fragment](../../all_in_one/9.5/images/ch09/wgmma/table-9.7.17-04.png)

![图：m64nNk16 D](../../all_in_one/9.5/images/ch09/wgmma/wgmma-64N16-D.png)

`.m64nNk8` 的 A：

![表 5：m64nNk8 的 A fragment](../../all_in_one/9.5/images/ch09/wgmma/table-9.7.17-05.png)

![图：m64nNk8 A](../../all_in_one/9.5/images/ch09/wgmma/wgmma-64N8-A.png)

D：

![表 6：m64nNk8 的 D fragment](../../all_in_one/9.5/images/ch09/wgmma/table-9.7.17-06.png)

![图：m64nNk8 D](../../all_in_one/9.5/images/ch09/wgmma/wgmma-64N8-D.png)

`.m64nNk32` 的 A：

![表 7：m64nNk32 的 A fragment](../../all_in_one/9.5/images/ch09/wgmma/table-9.7.17-07.png)

![图：m64nNk32 A](../../all_in_one/9.5/images/ch09/wgmma/wgmma-64N32-A.png)

D：

![表 8：m64nNk32 的 D fragment](../../all_in_one/9.5/images/ch09/wgmma/table-9.7.17-08.png)

![图：m64nNk32 D](../../all_in_one/9.5/images/ch09/wgmma/wgmma-64N32-D.png)

`.m64nNk256` 的 A：

![表 9：m64nNk256 的 A fragment](../../all_in_one/9.5/images/ch09/wgmma/table-9.7.17-09.png)

![图：m64nNk256 A](../../all_in_one/9.5/images/ch09/wgmma/wgmma-64N256-A.png)

D：

![表 10：m64nNk256 的 D fragment](../../all_in_one/9.5/images/ch09/wgmma/table-9.7.17-10.png)

![图：m64nNk256 D](../../all_in_one/9.5/images/ch09/wgmma/wgmma-64N256-D.png)

**shared memory 布局：**

`imm-trans-a`/`imm-trans-b` 为 0 时，A/B 分别使用 K-major；`imm-trans-a=1` 时 A 使用 M-major；`imm-trans-b=1` 时 B 使用 N-major。在 cuBLAS 这类 column-major BLAS 库中，A/B 与 transpose 的组合可归类为 K-Major 或 MN-Major：

![表 11：K-Major/MN-Major 分类](../../all_in_one/9.5/images/ch09/wgmma/table-9.7.17-11.png)

shared memory 矩阵由一个或多个 swizzle layout atom 构成，其布局取决于 swizzling mode、swizzle-atomicity 和 leading dimension：

![表 12：swizzle atom 布局](../../all_in_one/9.5/images/ch09/wgmma/table-9.7.17-12.png)

上述形状以 128-bit 元素为单位；更小元素沿 leading dimension 乘以 `128/sizeof_bits(Element)`。例如 128B MN-major swizzle atom 对 tf32 是 `(8*(128/32))x8 = 32x8`。

示例布局（每个彩色单元为 128b 元素）：

![图：MN-major 128B swizzle](../../all_in_one/9.5/images/ch09/wgmma/async-warpgroup-smem-layout-128B-mn.png)

![图：K-major 128B swizzle](../../all_in_one/9.5/images/ch09/wgmma/async-warpgroup-smem-layout-128B-k.png)

![图：MN-major 64B swizzle](../../all_in_one/9.5/images/ch09/wgmma/async-warpgroup-smem-layout-64B-mn.png)

![图：K-major 64B swizzle](../../all_in_one/9.5/images/ch09/wgmma/async-warpgroup-smem-layout-64B-k.png)

![图：MN-major 32B swizzle](../../all_in_one/9.5/images/ch09/wgmma/async-warpgroup-smem-layout-32B-mn.png)

![图：K-major 32B swizzle](../../all_in_one/9.5/images/ch09/wgmma/async-warpgroup-smem-layout-32B-k.png)

![图：MN-major interleaved](../../all_in_one/9.5/images/ch09/wgmma/async-warpgroup-smem-layout-mn-interleaved.png)

![图：K-major interleaved](../../all_in_one/9.5/images/ch09/wgmma/async-warpgroup-smem-layout-k-interleaved.png)

tf32 的 128B swizzle 示例：

![图：K-major tf32](../../all_in_one/9.5/images/ch09/wgmma/async-warpgroup-smem-layout-128B-k-tf32.png)

![图：MN-major tf32](../../all_in_one/9.5/images/ch09/wgmma/async-warpgroup-smem-layout-128B-mn-tf32.png)

**major-ness 与 stride：**

shared memory 访问涉及 leading dimension byte offset 和 stride dimension byte offset，定义因 transpose 与否而异（元素类型归一化为 128-bit）：

![表 13：leading dimension byte offset](../../all_in_one/9.5/images/ch09/wgmma/table-9.7.17-13.png)

![表 14：stride dimension byte offset](../../all_in_one/9.5/images/ch09/wgmma/table-9.7.17-14.png)

CuTe 风格的 canonical layout：

![表 15：canonical layout](../../all_in_one/9.5/images/ch09/wgmma/table-9.7.17-15.png)

其中 `T = 128 / sizeof-elements-in-bits`，`m` 是行方向重复模式数，`k` 是列方向重复模式数。

K-major、no-swizzling、tf32：

![图：K-major no-swizzle tf32](../../all_in_one/9.5/images/ch09/wgmma/async-warpgroup-k-no-swizzle-tf32.png)

```
Exact layout : Swizzle<0,4,3> o ((8,2),(4,4)):((4,32),(1,64))
Canonical Layout :Swizzle<0,4,3> o ((8,m),(T,2k)):((1T,SBO),(1,LBO))
```

![表 16：K-major no-swizzle tf32 strides](../../all_in_one/9.5/images/ch09/wgmma/table-9.7.17-16.png)

K-major、32B swizzling、tf32：

![图：K-major 32B swizzle tf32](../../all_in_one/9.5/images/ch09/wgmma/async-warpgroup-k-32B-swizzle-tf32.png)

```
Exact layout : Swizzle<1,4,3> o ((8,2),(4,2)):((8,64),(1,4))
Canonical Layout :Swizzle<1,4,3> o ((8,m),(T,2k)):((2T,SBO),(1,T))
```

![表 17：K-major 32B swizzle tf32 strides](../../all_in_one/9.5/images/ch09/wgmma/table-9.7.17-17.png)

MN-major、no-swizzling、bf16：

![图：MN-major no-swizzle bf16](../../all_in_one/9.5/images/ch09/wgmma/async-warpgroup-mn-no-swizzle-bf16.png)

```
Exact layout : Swizzle<0,4,3> o ((8,1,2),(8,2)):((1,8,64),(8,128))
Canonical Layout :Swizzle<0,4,3> o ((T,1,m),(8,k)):((1,T,SBO),(1T,LBO))
```

![表 18：MN-major no-swizzle bf16 strides](../../all_in_one/9.5/images/ch09/wgmma/table-9.7.17-18.png)

MN-major、32B swizzling、bf16：

![图：MN-major 32B swizzle bf16](../../all_in_one/9.5/images/ch09/wgmma/async-warpgroup-mn-32B-swizzle-bf16.png)

```
Exact layout : Swizzle<1,4,3> o ((8,2,2),(8,2)):((1,8,128),(16,256))
Canonical Layout :Swizzle<1,4,3> o ((T,2,m),(8,k)):((1,T,LBO),(2T,SBO))
```

![表 19：MN-major 32B swizzle bf16 strides](../../all_in_one/9.5/images/ch09/wgmma/table-9.7.17-19.png)

MN-major、64B swizzling、bf16：

![图：MN-major 64B swizzle bf16](../../all_in_one/9.5/images/ch09/wgmma/async-warpgroup-mn-64B-swizzle-bf16.png)

```
Exact layout : Swizzle<2,4,3> o ((8,4,2),(8,2)):((1,8,256),(32,512))
Canonical Layout :Swizzle<2,4,3> o ((T,4,m),(8,k)):((1,T,LBO),(4T,SBO))
```

![表 20：MN-major 64B swizzle bf16 strides](../../all_in_one/9.5/images/ch09/wgmma/table-9.7.17-20.png)

**matrix descriptor：** 64-bit 寄存器，描述 shared memory 中乘数矩阵的属性：

![表 21：matrix descriptor 格式](../../all_in_one/9.5/images/ch09/wgmma/table-9.7.17-21.png)

```
matrix-descriptor-encode(x) = (x & 0x3FFFF) >> 4
```

swizzling mode 的重复 pattern 起始地址符合下表时，base offset 为 0：

![表 22：base offset 为 0 的条件](../../all_in_one/9.5/images/ch09/wgmma/table-9.7.17-22.png)

否则 base offset 为非零，计算为：

```
base offset = (pattern start addr >> 0x7) & 0x7
```

#### 9.7.17.5.2. Asynchronous Multiply-and-Accumulate Instruction: wgmma.mma_async

`wgmma.mma_async`：warpgroup 级异步矩阵乘加。

**用法（主要形式）**

```
wgmma.mma_async.sync.aligned.shape.dtype.f16.f16 d, a-desc, b-desc, scale-d, imm-scale-a, imm-scale-b, imm-trans-a, imm-trans-b;

wgmma.mma_async.sync.aligned.shape.dtype.f16.f16 d, a, b-desc, scale-d, imm-scale-a, imm-scale-b, imm-trans-b;

// bf16
wgmma.mma_async.sync.aligned.shape.dtype.bf16.bf16 d, a-desc, b-desc, scale-d, imm-scale-a, imm-scale-b, imm-trans-a, imm-trans-b;
wgmma.mma_async.sync.aligned.shape.dtype.bf16.bf16 d, a, b-desc, scale-d, imm-scale-a, imm-scale-b, imm-trans-b;

// tf32
wgmma.mma_async.sync.aligned.shape.dtype.tf32.tf32 d, a-desc, b-desc, scale-d, imm-scale-a, imm-scale-b;
wgmma.mma_async.sync.aligned.shape.dtype.tf32.tf32 d, a, b-desc, scale-d, imm-scale-a, imm-scale-b;

// FP8
wgmma.mma_async.sync.aligned.shape.dtype.atype.btype d, a-desc, b-desc, scale-d, imm-scale-a, imm-scale-b;
wgmma.mma_async.sync.aligned.shape.dtype.atype.btype d, a, b-desc, scale-d, imm-scale-a, imm-scale-b;

// 整型
wgmma.mma_async.sync.aligned.shape{.satfinite}.s32.atype.btype d, a-desc, b-desc, scale-d;
wgmma.mma_async.sync.aligned.shape{.satfinite}.s32.atype.btype d, a, b-desc, scale-d;

// 单 bit
wgmma.mma_async.sync.aligned.shape.s32.b1.b1.op.popc d, a-desc, b-desc, scale-d;
wgmma.mma_async.sync.aligned.shape.s32.b1.b1.op.popc d, a, b-desc, scale-d;
```

`.shape` 为 `.m64nNk16`/`.m64nNk8`/`.m64nNk32`/`.m64nNk256` 等，N 为 8 的倍数到 256。`.dtype = {.f16,.f32}`；FP8 `.atype/.btype={.e4m3,.e5m2}`；整型 `.atype/.btype={.s8,.u8}`；单 bit `.op={.and}`。

**指令描述**

发起 `D = A*B + D`；`scale-d` 为 False 时计算 `D = A*B`。A 为 MxK，B 为 KxN，D 为 MxN。

`wgmma.fence` 必须先建立 `wgmma.mma_async` 寄存器访问与此前访问的顺序，否则行为未定义。必须用 `wgmma.commit_group`/`wgmma.wait_group` 等待完成后才能访问结果。

`d` 是 accumulator/目标矩阵，按线程分布；`a` 是寄存器中的 A fragment；`a-desc`/`b-desc` 是 64-bit matrix descriptor，描述 shared memory 中的 A/B。descriptor 在 warpgroup 所有 warp 中必须相同。

A/B 默认 row-major/column-major。对某些浮点变体，`imm-trans-a`/`imm-trans-b` 为 1 时转置，0 不转置；只支持 `.f16`/`.bf16` 且 A/B 通过 descriptor 从 shared memory 访问。`imm-scale-a`/`imm-scale-b` 为 -1 时对 A/B 逐元素取负，1 不取负；只支持浮点变体。

`.dtype/.atype/.btype` 表示 D/A/B 元素类型；除 FP8 外，`.atype == .btype`。`.e4m3/.e5m2` 为 8-bit，`.bf16` 为 16-bit，`.tf32` 为 32-bit。

**精度/舍入**

浮点：逐元素乘法至少单精度；`.dtype=.f32` 累加至少单精度，`.dtype=.f16` 累加至少半精度；累加顺序、舍入、subnormal 未指定。

`.bf16`/`.tf32`：乘法用指定精度；`.tf32` 在乘法前截断 32-bit 输入的低 13 位；累加至少单精度；累加顺序、舍入、subnormal 未指定。

整型：`.s32` 累加；`.satfinite` 时溢出钳制到 `MIN_INT32..MAX_INT32`，否则回绕。

注意：`.e4m3`/`.e5m2` + `.dtype=.f32` 时，当前实现累加精度高于半精度但低于单精度。

必须 `.sync`/`.aligned`；warpgroup 内所有线程必须执行同一指令，条件代码中必须保证条件相同，否则行为未定义。

**PTX ISA 注意事项**

PTX ISA 8.0 引入；`.u8.s8`/`.s8.u8` 在 8.4 引入。

**目标 ISA 注意事项**

要求 `sm_90a`。

**例子**

```
.reg .f16x2 f16a<40>, f16d<40>;
.reg .f32 f32d<40>;
.reg .b64 descA, descB;
.reg .pred scaleD;
wgmma.mma_async.sync.aligned.m64n8k16.f32.f16.f16
 {f32d0, f32d1, f32d2, f32d3},
 {f16a0, f16a1, f16a2, f16a3},
 descB,
 1, -1, -1, 1;

wgmma.mma_async.sync.aligned.m64n72k16.f16.f16.f16
 {f16d0, f16d1, f16d2, f16d3, f16d4, f16d5, f16d6, f16d7, f16d8,
 f16d9, f16d10, f16d11, f16d12, f16d13, f16d14, f16d15, f16d16, f16d17},
 descA,
 descB,
 scaleD, -1, 1, 1, 0;

wgmma.mma_async.sync.aligned.m64n8k32.f16.e4m3.e5m2
 {f16d0, f16d1},
 descA,
 descB,
 scaleD, -1, 1;

wgmma.mma_async.sync.aligned.m64n8k32.s32.s8.s8.satfinite
 {s32d0, s32d1, s32d2, s32d3},
 {s32a0, s32a1, s32a2, s32a3},
 descB,
 1;

wgmma.mma_async.sync.aligned.m64n8k256.s32.b1.b1.and.popc
 {s32d0, s32d1, s32d2, s32d3},
 {b32a0, b32a1, b32a2, b32a3},
 descB,
 scaleD;
```

### 9.7.17.6. Asynchronous Warpgroup Level Multiply-and-Accumulate Operation using wgmma.mma_async.sp instruction

A 为 structured sparse（每行 50% 零）时用 `wgmma.mma_async.sp`。MxK 的 A 压缩为 `MxK/2` 个元素，非零元素位置由 metadata 给出。

#### 9.7.17.6.1. Sparse matrix storage

A 的粒度是行内 sub-chunk 非零元素数/总元素数，sub-chunk 大小由 shape 决定。例如 64x32 A 为 2:4 稀疏：每 4 个连续元素含 2 零；非零元素索引存在 metadata。metadata 的 `0b0000`/`0b0101`/`0b1010`/`0b1111` 非法，行为未定义。四个连续线程中，一个或多个线程按 shape 存整组 metadata，由 sparsity selector 指定。

**`.f16`/`.bf16`：** 64xNx32 为 2:4 稀疏，存两个非零元素，metadata 两个 2-bit 索引。

![图：.f16/.bf16 sparse WGMMA metadata](../../all_in_one/9.5/images/ch09/wgmma/f16-metadata-example.png)

sparsity selector 指定 thread-pair：0 为 T0/T1，1 为 T2/T3；其他值未定义。

**`.tf32`：** 64xNx16 为 1:2 稀疏，存一个非零元素，metadata 4-bit 索引；有意义索引只有 `0b1110`/`0b0100`。

![图：.tf32 sparse WGMMA metadata](../../all_in_one/9.5/images/ch09/wgmma/tf32-metadata-example.png)

selector 同样为 0 或 1。

**`.e4m3/.e5m2`：** 64xNx64 为 2:4 稀疏，metadata 两个 2-bit 索引；所有线程提供 metadata，selector 必须 0。

![图：FP8 sparse WGMMA metadata](../../all_in_one/9.5/images/ch09/wgmma/u8s8-metadata-example.png)

**整型：** 64xNx64 为 2:4 稀疏，metadata 两个 2-bit 索引；所有线程提供 metadata，selector 必须 0。

![图：整型 sparse WGMMA metadata](../../all_in_one/9.5/images/ch09/wgmma/u8s8-metadata-example.png)

#### 9.7.17.6.2. Matrix fragments for warpgroup-level multiply-accumulate operation with sparse matrix A

warpgroup 中每个 warp 为 A 的 16 行提供 sparsity 信息：

![表 23：warp 与 A 行对应](../../all_in_one/9.5/images/ch09/wgmma/table-9.7.17-23.png)

约定：A 只描述 fragment 布局；D 与 dense wgmma 相同，不再重复；metadata 给出 A 元素索引与 metadata 内容的关系。

**sparse m64nNk32：** A fragment：

![表 24：sparse m64nNk32 的 A fragment](../../all_in_one/9.5/images/ch09/wgmma/table-9.7.17-24.png)

![图：sparse m64nNk32 A（.f16/.bf16）](../../all_in_one/9.5/images/ch09/wgmma/sparse-wgmma-64N32-f16-bf16-A.png)

D 与 `wgmma.mma_async.m64nNk32` 相同；B 用 shared memory 布局。metadata 为 `.b32`，含 16 个 2-bit 向量，每个存 4 宽 chunk 中一个非零索引：

![图：sparse m64nNk32 metadata](../../all_in_one/9.5/images/ch09/wgmma/sparse-mma-metadata-16832-f16bf16.png)

**sparse m64nNk16：** A fragment：

![表 25：sparse m64nNk16 的 A fragment](../../all_in_one/9.5/images/ch09/wgmma/table-9.7.17-25.png)

![图：sparse m64nNk16 A（.tf32）](../../all_in_one/9.5/images/ch09/wgmma/sparse-wgmma-64N16-tf32-A.png)

D 与 `wgmma.mma_async.m64nNk8` 相同；metadata 为 `.b32`，含 8 个 4-bit 向量，每个存 2 宽 chunk 的非零索引：

![图：sparse m64nNk16 metadata](../../all_in_one/9.5/images/ch09/wgmma/sparse-mma-metadata-16816-tf32.png)

**sparse m64nNk64：** A fragment：

![表 26：sparse m64nNk64 的 A fragment](../../all_in_one/9.5/images/ch09/wgmma/table-9.7.17-26.png)

![图：sparse m64nNk64 A（.e4m3/.e5m2/.s8/.u8）](../../all_in_one/9.5/images/ch09/wgmma/sparse-wgmma-64N64-e4m3-e5m2-s8-u8-A.png)

D 与 `wgmma.mma_async.m64nNk32` 相同；metadata 为 `.b32`，含 16 个 4-bit 向量，每个存两个非零索引。列 0–31：

![图：sparse m64nNk64 metadata 列 0–31](../../all_in_one/9.5/images/ch09/wgmma/sparse-mma-metadata-16864-u8s8-first32col.png)

列 32–63：

![图：sparse m64nNk64 metadata 列 32–63](../../all_in_one/9.5/images/ch09/wgmma/sparse-mma-metadata-16864-u8s8-last32col.png)

#### 9.7.17.6.3. Asynchronous Multiply-and-Accumulate Instruction: wgmma.mma_async.sp

`wgmma.mma_async.sp`：A 稀疏的 warpgroup 异步乘加。

**用法（主要形式）**

```
wgmma.mma_async.sp.sync.aligned.shape.dtype.f16.f16 d, a-desc, b-desc, sp-meta, sp-sel, scale-d, imm-scale-a, imm-scale-b, imm-trans-a, imm-trans-b;
wgmma.mma_async.sp.sync.aligned.shape.dtype.f16.f16 d, a, b-desc, sp-meta, sp-sel, scale-d, imm-scale-a, imm-scale-b, imm-trans-b;

// bf16
wgmma.mma_async.sp.sync.aligned.shape.dtype.bf16.bf16 d, a-desc, b-desc, sp-meta, sp-sel, scale-d, imm-scale-a, imm-scale-b, imm-trans-a, imm-trans-b;
wgmma.mma_async.sp.sync.aligned.shape.dtype.bf16.bf16 d, a, b-desc, sp-meta, sp-sel, scale-d, imm-scale-a, imm-scale-b, imm-trans-b;

// tf32
wgmma.mma_async.sp.sync.aligned.shape.dtype.tf32.tf32 d, a-desc, b-desc, sp-meta, sp-sel, scale-d, imm-scale-a, imm-scale-b;
wgmma.mma_async.sp.sync.aligned.shape.dtype.tf32.tf32 d, a, b-desc, sp-meta, sp-sel, scale-d, imm-scale-a, imm-scale-b;

// FP8
wgmma.mma_async.sp.sync.aligned.shape.dtype.atype.btype d, a-desc, b-desc, sp-meta, sp-sel, scale-d, imm-scale-a, imm-scale-b;
wgmma.mma_async.sp.sync.aligned.shape.dtype.atype.btype d, a, b-desc, sp-meta, sp-sel, scale-d, imm-scale-a, imm-scale-b;

// 整型
wgmma.mma_async.sp.sync.aligned.shape{.satfinite}.s32.atype.btype d, a-desc, b-desc, sp-meta, sp-sel, scale-d;
wgmma.mma_async.sp.sync.aligned.shape{.satfinite}.s32.atype.btype d, a, b-desc, sp-meta, sp-sel, scale-d;
```

`.shape` 为 `.m64nNk32`（f16/bf16）、`.m64nNk16`（tf32）、`.m64nNk64`（FP8/整型）。`sp-meta` 为 32-bit metadata，`sp-sel` 为 0..3 的常量 selector。

**指令描述**

发起 `D = A*B + D`，A 为 packed `Mx(K/2)` 稀疏矩阵；`scale-d` 为 False 时 `D = A*B`。必须先用 `wgmma.fence`；完成后用 `wgmma.commit_group`/`wgmma.wait_group`。

`sp-meta`/`sp-sel` 的合法值见 9.7.17.6.1，汇总如下：

![表 27：稀疏 wgmma 的 sp-meta/sp-sel 合法值](../../all_in_one/9.5/images/ch09/wgmma/table-9.7.17-27.png)

A/B 默认 row-major/column-major；`.f16`/`.bf16` 且通过 descriptor 访问 shared memory 时可转置。`imm-scale-a`/`imm-scale-b` 为 -1/1，控制是否取负。FP8 的 `.atype/.btype` 可不同；其他浮点必须相同。

精度/舍入、`.satfinite`、`.sync`/`.aligned` 规则与 dense `wgmma.mma_async` 相同。

**PTX ISA 注意事项**

PTX ISA 8.2 引入；`.u8.s8`/`.s8.u8` 在 8.4 引入。

**目标 ISA 注意事项**

要求 `sm_90a`。

**例子**

```
wgmma.fence.sync.aligned;
wgmma.mma_async.sp.sync.aligned.m64n8k64.s32.u8.u8 {s32d0, s32d1, s32d2, s32d3},
 descA, descB, spMeta, 0, scaleD;
wgmma.mma_async.sp.sync.aligned.m64n8k64.s32.s8.u8 {s32d0, s32d1, s32d2, s32d3},
 descA, descB, spMeta, 0, scaleD;
wgmma.commit_group.sync.aligned;
wgmma.wait_group.sync.aligned 0;
```

### 9.7.17.7. Asynchronous wgmma Proxy Operations

本节介绍 `wgmma.fence`、`wgmma.commit_group`、`wgmma.wait_group`。

#### 9.7.17.7.1. Asynchronous Multiply-and-Accumulate Instruction: wgmma.fence

`wgmma.fence`：建立 `wgmma.mma_async` 寄存器访问与其他操作之间的顺序。

**用法**

```
wgmma.fence.sync.aligned;
```

**指令描述**

建立此前对 warpgroup 任意寄存器的访问与后续 `wgmma.mma_async` 对同一寄存器访问之间的顺序。只有 accumulator 寄存器和包含 A fragment 的输入寄存器需要该顺序。

warpgroup 的所有 warp 必须在以下位置执行 `wgmma.fence`：

- warpgroup 中第一次 `wgmma.mma_async` 之前；
- warpgroup 中某线程的寄存器访问与任何访问同一寄存器的 `wgmma.mma_async` 之间；同一 shape 的多个 `wgmma.mma_async` 之间对 accumulator 的访问默认有顺序，除外。

否则行为未定义。shared memory 矩阵的先前写与后续 `wgmma.mma_async` 读之间需要 async proxy fence。

必须 `.sync`/`.aligned`；warpgroup 内所有线程必须执行同一指令，条件代码中必须保证条件相同，否则行为未定义。

**PTX ISA 注意事项**

PTX ISA 8.0 引入。

**目标 ISA 注意事项**

要求 `sm_90a`。

**例子**

```
wgmma.fence.sync.aligned;
wgmma.mma_async.sync.aligned.m64n8k32.s32.u8.u8 {s32d0, s32d1, s32d2, s32d3},
 descA, descB, scaleD;
wgmma.commit_group.sync.aligned;
wgmma.wait_group.sync.aligned 0;

wgmma.fence.sync.aligned;
wgmma.mma_async.sync.aligned.m64n8k32.s32.u8.u8 {s32d0, s32d1, s32d2, s32d3},
 descA, descB, scaleD;
...
mov.b32 s32d0, new_val;
wgmma.fence.sync.aligned;
wgmma.mma_async.sync.aligned.m64n8k32.s32.u8.u8 {s32d4, s32d5, s32d6, s32d7},
 {s32d0, s32d1, s32d2, s32d3},
 descB, scaleD;
wgmma.commit_group.sync.aligned;
wgmma.wait_group.sync.aligned 0;
```

#### 9.7.17.7.2. Asynchronous Multiply-and-Accumulate Instruction: wgmma.commit_group

`wgmma.commit_group`：把此前未提交的 `wgmma.mma_async` 提交到 wgmma-group。

**用法**

```
wgmma.commit_group.sync.aligned;
```

**指令描述**

为每个 warpgroup 创建新 wgmma-group，把执行 warp 此前发起、尚未提交的 `wgmma.mma_async` 批量放入新组；没有未提交操作时得到空组。可用 `wgmma.wait_group` 等待组内所有操作完成。

必须 `.sync`/`.aligned`；warpgroup 内所有线程必须执行同一指令，条件代码中必须保证条件相同，否则行为未定义。

**PTX ISA 注意事项**

PTX ISA 8.0 引入。

**目标 ISA 注意事项**

要求 `sm_90a`。

**例子**

```
wgmma.commit_group.sync.aligned;
```

#### 9.7.17.7.3. Asynchronous Multiply-and-Accumulate Instruction: wgmma.wait_group

`wgmma.wait_group`：等待 wgmma-group 完成。

**用法**

```
wgmma.wait_group.sync.aligned N;
```

**指令描述**

使执行线程等待，直到最近的 wgmma-group 中只有 N 个或更少未完成，且此前提交的所有 group 完成；N 为整数常量。N=0 等待所有先前 group。

在未执行等待包含该 `wgmma.mma_async` 的 group 的 `wgmma.wait_group` 前，访问其 accumulator 或 A fragment 输入寄存器，行为未定义。

必须 `.sync`/`.aligned`；warpgroup 内所有线程必须执行同一指令，条件代码中必须保证条件相同，否则行为未定义。

**PTX ISA 注意事项**

PTX ISA 8.0 引入。

**目标 ISA 注意事项**

要求 `sm_90a`。

**例子**

```
wgmma.fence.sync.aligned;

wgmma.mma_async.sync.aligned.m64n8k32.s32.u8.u8 {s32d0, s32d1, s32d2, s32d3},
 descA, descB, scaleD;
wgmma.commit_group.sync.aligned;

wgmma.mma_async.sync.aligned.m64n8k16.f32.f16.f16 {f32d0, f32d1, f32d2, f32d3},
 {f16a0, f16a1, f16a2, f16a3},
 descB, 1, -1, -1, 1;
wgmma.commit_group.sync.aligned;

wgmma.wait_group.sync.aligned 0;
```
## 9.7.18. TensorCore 5th Generation Family Instructions

第 5 代 TensorCore 指令围绕专用 Tensor Memory（TMEM）、CTA Pair/Peer CTA、共享内存矩阵描述符、异步 MMA、block scaling、稀疏矩阵和压缩数据展开。本节按“Tensor Memory、形状、stride、descriptor、issue granularity、内存一致性、alloc、ld/st、cp/shift、MMA、fence/commit”组织。
#### 9.7.18.1. Tensor Memory

第 5 代 TensorCore 有专用片上 Tensor Memory，按二维矩阵组织：水平行称为 lane，垂直列称为 column。`sm_100a`/`sm_100f` 上每个 CTA 的 TMEM 为 512 列 x 128 lane，每个 cell 32-bit。通过 load/store 访问 TMEM 的线程限制见 9.7.18.8.1。

#### 9.7.18.1.1. Tensor Memory Addressing

TMEM 地址为 32-bit，包含 lane index 和 column index 两部分，布局见表 1；图 185 给出 CTA 内 TMEM 布局与寻址。

![表 1：tcgen05 相关布局](../../all_in_one/9.5/images/ch09/tcgen05/table-9.7.18-01.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/tensor-memory-layout.png)

#### 9.7.18.1.2. Tensor Memory Allocation

TMEM 是动态分配的，必须由 CTA 中单个 warp 通过 Tensor Memory Allocation and Management 指令分配。分配/释放以列为单位：分配单位是 32 列，列数必须是 2 的幂；分配一列会分配该列全部 128 lane。kernel 中分配的所有 TMEM 必须在 kernel 退出前显式释放。

#### 9.7.18.2. Matrix and Data Movement Shape

tcgen05 涉及两类 shape：数据移动操作的 shape，以及 MMA 操作的 shape。

#### 9.7.18.2.1. Matrix Shape

MMA 支持有限的 `MxNxK` 形状：A 为 MxK，B 为 KxN，D 为 MxN。类型与形状组合见表 2。K=96 只在 `sm_103a`/`sm_107a` 支持；`.kind::f8f6f4`/`.kind::mxf8f6f4` 的 dense K=64、sparse K=128，以及 `.kind::mxf4`/`.kind::mxf4nvf4` 的 dense K=128、sparse K=192，支持同 family 的 `sm_107f` 或更高。

![表 2：tcgen05 相关布局](../../all_in_one/9.5/images/ch09/tcgen05/table-9.7.18-02.png)

#### 9.7.18.2.2. Specifying Matrix Shape

M、N 在 Instruction descriptor 中指定。K 在给定 MMA 变体支持多个 K 值时可以显式指定；若由表 2 可唯一确定 K，则 instruction descriptor 中对应 K 的 bit 必须置 0。

#### 9.7.18.2.3. Data Movement Shape

数据移动 shape 用 `lane x size` 表示：lane 是 TMEM 行数，size 是跨 TMEM 列的数据量（bit）。支持 shape 见表 3；`.32x32b`、`.16x64b`、`.16x128b`、`.16x256b`、`.16x32bx2` 的线程/寄存器 fragment 布局见表 4–8 和图 186–190。

![表 3：tcgen05 相关布局](../../all_in_one/9.5/images/ch09/tcgen05/table-9.7.18-03.png)

![表 4：tcgen05 相关布局](../../all_in_one/9.5/images/ch09/tcgen05/table-9.7.18-04.png)

![表 5：tcgen05 相关布局](../../all_in_one/9.5/images/ch09/tcgen05/table-9.7.18-05.png)

![表 6：tcgen05 相关布局](../../all_in_one/9.5/images/ch09/tcgen05/table-9.7.18-06.png)

![表 7：tcgen05 相关布局](../../all_in_one/9.5/images/ch09/tcgen05/table-9.7.18-07.png)

![表 8：tcgen05 相关布局](../../all_in_one/9.5/images/ch09/tcgen05/table-9.7.18-08.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/tcgen05-mma-fragment-3232b.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/tcgen05-mma-fragment-1664b.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/tcgen05-mma-fragment-16128b.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/tcgen05-mma-fragment-16256b.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/tcgen05-mma-fragment-1632b2.png)

#### 9.7.18.3. Major-ness supported by Strides

tcgen05 的 shared memory 矩阵通过 leading dimension 和 stride dimension 描述，支持 K-major/MN-major。

#### 9.7.18.3.1. Leading Dimension Stride: relative offset or absolute address

leading dimension stride 可以表示为相对偏移或绝对地址，定义见表 9。

![表 9：tcgen05 相关布局](../../all_in_one/9.5/images/ch09/tcgen05/table-9.7.18-09.png)

#### 9.7.18.3.2. Stride Dimension Byte Offset

stride dimension byte offset 的定义见表 10。

![表 10：tcgen05 相关布局](../../all_in_one/9.5/images/ch09/tcgen05/table-9.7.18-10.png)

#### 9.7.18.3.3. Canonical Layouts

canonical layout 用 CuTe 风格表达，相关表 11–16；典型 K-major/MN-major、不同 swizzle 的布局见图。

![表 11：tcgen05 相关布局](../../all_in_one/9.5/images/ch09/tcgen05/table-9.7.18-11.png)

![表 12：tcgen05 相关布局](../../all_in_one/9.5/images/ch09/tcgen05/table-9.7.18-12.png)

![表 13：tcgen05 相关布局](../../all_in_one/9.5/images/ch09/tcgen05/table-9.7.18-13.png)

![表 14：tcgen05 相关布局](../../all_in_one/9.5/images/ch09/tcgen05/table-9.7.18-14.png)

![表 15：tcgen05 相关布局](../../all_in_one/9.5/images/ch09/tcgen05/table-9.7.18-15.png)

![表 16：tcgen05 相关布局](../../all_in_one/9.5/images/ch09/tcgen05/table-9.7.18-16.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/async-warpgroup-k-no-swizzle-tf32.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/async-warpgroup-k-32B-swizzle-tf32.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/async-warpgroup-mn-no-swizzle-bf16.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/async-warpgroup-mn-32B-swizzle-bf16.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/async-warpgroup-mn-64B-swizzle-bf16.png)

#### 9.7.18.4. Matrix Descriptors

tcgen05 使用 shared memory descriptor 描述 shared memory 矩阵，使用 instruction descriptor 描述 MMA 指令，使用 zero-column mask descriptor 描述零列掩码。

#### 9.7.18.4.1. Shared memory descriptor

shared memory descriptor 的 64-bit 格式和字段见表 17、18。

![表 17：tcgen05 相关布局](../../all_in_one/9.5/images/ch09/tcgen05/table-9.7.18-17.png)

![表 18：tcgen05 相关布局](../../all_in_one/9.5/images/ch09/tcgen05/table-9.7.18-18.png)

#### 9.7.18.4.2. Instruction descriptor

instruction descriptor 指定 MMA 的 shape、类型、transpose/negate、block scaling 等，格式见表 19–21。

![表 19：tcgen05 相关布局](../../all_in_one/9.5/images/ch09/tcgen05/table-9.7.18-19.png)

![表 20：tcgen05 相关布局](../../all_in_one/9.5/images/ch09/tcgen05/table-9.7.18-20.png)

![表 21：tcgen05 相关布局](../../all_in_one/9.5/images/ch09/tcgen05/table-9.7.18-21.png)

#### 9.7.18.4.3. Zero-Column Mask Descriptor

zero-column mask descriptor 用于屏蔽 D 的某些列，格式和字段见表 22–28。

![表 22：tcgen05 相关布局](../../all_in_one/9.5/images/ch09/tcgen05/table-9.7.18-22.png)

![表 23：tcgen05 相关布局](../../all_in_one/9.5/images/ch09/tcgen05/table-9.7.18-23.png)

![表 24：tcgen05 相关布局](../../all_in_one/9.5/images/ch09/tcgen05/table-9.7.18-24.png)

![表 25：tcgen05 相关布局](../../all_in_one/9.5/images/ch09/tcgen05/table-9.7.18-25.png)

![表 26：tcgen05 相关布局](../../all_in_one/9.5/images/ch09/tcgen05/table-9.7.18-26.png)

![表 27：tcgen05 相关布局](../../all_in_one/9.5/images/ch09/tcgen05/table-9.7.18-27.png)

![表 28：tcgen05 相关布局](../../all_in_one/9.5/images/ch09/tcgen05/table-9.7.18-28.png)

#### 9.7.18.5. Issue Granularity

tcgen05 指令的 issue granularity 指定由一个线程、一个 warp 或 CTA Pair 发起；相关表 29–31。

![表 29：tcgen05 相关布局](../../all_in_one/9.5/images/ch09/tcgen05/table-9.7.18-29.png)

![表 30：tcgen05 相关布局](../../all_in_one/9.5/images/ch09/tcgen05/table-9.7.18-30.png)

![表 31：tcgen05 相关布局](../../all_in_one/9.5/images/ch09/tcgen05/table-9.7.18-31.png)

#### 9.7.18.5.1. CTA Pair

CTA Pair 由两个相邻 CTA 组成，用于 `cta_group::2` 的 tcgen05 操作；两个 CTA 的 TMEM/共享内存可协同使用。

#### 9.7.18.5.2. Peer CTA

Peer CTA 是 CTA Pair 中与执行 CTA 配对的另一个 CTA。`cta_group::2` 指令可访问 peer CTA 的 TMEM/资源，具体限制见指令描述。

#### 9.7.18.6. Memory Consistency Model for 5th generation of TensorCore operations

tcgen05 操作在 async proxy 中异步执行，并通过 mbarrier/commit 机制完成；shared memory 访问和 TMEM 访问有专用同步规则。

#### 9.7.18.6.1. Asynchronous Operations

tcgen05 MMA/cp 是异步操作；发起后必须通过 `tcgen05.commit`/mbarrier 等等待完成，不能直接访问结果。异步操作分类见表 32。

![表 32：tcgen05 相关布局](../../all_in_one/9.5/images/ch09/tcgen05/table-9.7.18-32.png)

#### 9.7.18.6.2. Pipelined tcgen05 Instructions

tcgen05 指令可以流水化：后续指令可以在前一条完成前发起，但必须遵守各指令的依赖和完成机制。

#### 9.7.18.6.3. Specialized Inter-thread Synchronization for tcgen05 instructions

tcgen05 提供专用线程间同步：`tcgen05.fence`、`tcgen05.commit` 和 mbarrier 组合，用于在发起线程/消费线程之间建立顺序。

#### 9.7.18.6.4. Canonical synchronization patterns

典型的 tcgen05 同步模式见表 33–36：producer 发起 MMA 后用 commit 通知 consumer，consumer 用 mbarrier 等待后读取 TMEM。

![表 33：tcgen05 相关布局](../../all_in_one/9.5/images/ch09/tcgen05/table-9.7.18-33.png)

![表 34：tcgen05 相关布局](../../all_in_one/9.5/images/ch09/tcgen05/table-9.7.18-34.png)

![表 35：tcgen05 相关布局](../../all_in_one/9.5/images/ch09/tcgen05/table-9.7.18-35.png)

![表 36：tcgen05 相关布局](../../all_in_one/9.5/images/ch09/tcgen05/table-9.7.18-36.png)

#### 9.7.18.6.5. Shared Memory Accesses

tcgen05 MMA 从 shared memory 读取 A/B；shared memory 写入必须用 `fence.proxy.async` 对 async proxy 可见，读取完成由 MMA 完成机制保证。

#### 9.7.18.7. Tensor Memory Allocation and Management Instructions

TMEM 通过 alloc/dealloc/relinquish_alloc_permit 管理。

#### 9.7.18.7.1. Tensorcore 5th Generation Instructions: tcgen05.alloc, tcgen05.dealloc, tcgen05.relinquish_alloc_permit

`tcgen05.alloc` 分配 TMEM 列并返回地址；`tcgen05.dealloc` 释放；`tcgen05.relinquish_alloc_permit` 放弃后续分配许可。参数/返回值见表 37。

![表 37：tcgen05 相关布局](../../all_in_one/9.5/images/ch09/tcgen05/table-9.7.18-37.png)

#### 9.7.18.8. Tensor Memory and Register Load/Store Instructions

TMEM 与寄存器之间用 `tcgen05.ld`/`tcgen05.st` 移动数据，`tcgen05.wait` 等待完成。

#### 9.7.18.8.1. Access restrictions

访问 TMEM 的线程限制见表 38：通常由一个 warp 执行 ld/st，访问的 lane 范围与 warp 相关。

![表 38：tcgen05 相关布局](../../all_in_one/9.5/images/ch09/tcgen05/table-9.7.18-38.png)

#### 9.7.18.8.2. Packing and Unpacking

`tcgen05.ld`/`tcgen05.st` 支持 packing/unpacking，寄存器布局见图。

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/tcgen05-ld-st-pack-unpack.png)

#### 9.7.18.8.3. Tensorcore 5th Generation Instructions: tcgen05.ld

`tcgen05.ld` 从 TMEM 加载到寄存器；shape、`.num`、packing 等见表 39、40。

![表 39：tcgen05 相关布局](../../all_in_one/9.5/images/ch09/tcgen05/table-9.7.18-39.png)

![表 40：tcgen05 相关布局](../../all_in_one/9.5/images/ch09/tcgen05/table-9.7.18-40.png)

#### 9.7.18.8.4. Tensorcore 5th Generation Instructions: tcgen05.st

`tcgen05.st` 从寄存器存储到 TMEM；shape、`.num`、packing 等见表 41。

![表 41：tcgen05 相关布局](../../all_in_one/9.5/images/ch09/tcgen05/table-9.7.18-41.png)

#### 9.7.18.8.5. Tensorcore 5th Generation Instructions: tcgen05.wait

`tcgen05.wait::ld`/`tcgen05.wait::st` 等待此前 `tcgen05.ld`/`tcgen05.st` 完成，之后才能安全复用寄存器或 TMEM。

#### 9.7.18.9. Tensor Memory Data Movement Instructions

TMEM 数据移动包括 `tcgen05.cp`（shared memory 到 TMEM）和 `tcgen05.shift`（TMEM 内列移位），可选解压缩。

#### 9.7.18.9.1. Optional Decompression

`tcgen05.cp` 支持 4b/6b 到 8b 的解压缩，布局见图。

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/tcgen05-decompression-4b8b.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/tcgen05-decompression-4b8b-individual.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/tcgen05-decompression-6b8b.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/tcgen05-decompression-6b8b-individual1.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/tcgen05-decompression-6b8b-individual2.png)

#### 9.7.18.9.2. Tensorcore 5th Generation Instructions: tcgen05.cp

`tcgen05.cp` 把 shared memory 矩阵异步复制到 TMEM，支持 shape、source format、解压缩等限定符；完成通过 `tcgen05.commit`/mbarrier 观察。

#### 9.7.18.9.3. Tensorcore 5th Generation Instructions: tcgen05.shift

`tcgen05.shift` 在 TMEM 内按列移位，常用于卷积/滑动窗口；移位方向和数量由限定符指定。

#### 9.7.18.10. TensorCore 5th Generation Matrix Multiply and accumulate Operations

tcgen05 MMA 形式为 `D = A*B + D`，A/B 来自 shared memory 或 TMEM，D 在 TMEM；支持 dense/sparse、block scaling、压缩输入。

![表 42：tcgen05 MMA 形状/类型（1）](../../all_in_one/9.5/images/ch09/tcgen05/table-9.7.18-42.png)

![表 43：tcgen05 MMA 形状/类型（2）](../../all_in_one/9.5/images/ch09/tcgen05/table-9.7.18-43.png)

#### 9.7.18.10.1. Transpose and Negate operations

A/B 可 transpose/negate，由 instruction descriptor 或限定符控制；合法组合见表 44、45。

![表 44：tcgen05 相关布局](../../all_in_one/9.5/images/ch09/tcgen05/table-9.7.18-44.png)

![表 45：tcgen05 相关布局](../../all_in_one/9.5/images/ch09/tcgen05/table-9.7.18-45.png)

#### 9.7.18.10.2. Matrix Layout Organization

A/B/D 的矩阵布局组织见表 46，决定 descriptor 和 TMEM 地址的计算。

![表 46：tcgen05 相关布局](../../all_in_one/9.5/images/ch09/tcgen05/table-9.7.18-46.png)

#### 9.7.18.10.3. Valid Combinations of Type-Size, Major-ness and Swizzling

类型大小、major-ness、swizzling 的合法组合见表 47。

![表 47：tcgen05 相关布局](../../all_in_one/9.5/images/ch09/tcgen05/table-9.7.18-47.png)

#### 9.7.18.10.4. Packing formats of elements in Tensor and Shared memory

MXFP8/MXFP6/MXFP4 元素在 TMEM/shared memory 中的 packing 格式见表 48、49 和图。

![表 48：tcgen05 相关布局](../../all_in_one/9.5/images/ch09/tcgen05/table-9.7.18-48.png)

![表 49：tcgen05 相关布局](../../all_in_one/9.5/images/ch09/tcgen05/table-9.7.18-49.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/tcgen05-packing-formats-mxf8f6f4-tmem-dig1.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/tcgen05-packing-formats-mxf8f6f4-tmem-dig2.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/tcgen05-packing-formats-mxf8f6f4-tmem-dig3.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/tcgen05-packing-formats-mxf8f6f4-tmem-dig4.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/tcgen05-packing-formats-mxf8f6f4-tmem-dig5.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/tcgen05-packing-formats-mxf8f6f4-smem-dig1.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/tcgen05-packing-formats-mxf8f6f4-smem-dig2.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/tcgen05-packing-formats-mxf8f6f4-smem-dig3.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/tcgen05-packing-formats-mxf4-tmem-dig1.png)

#### 9.7.18.10.5. Data Path Layout Organization

data path layout 决定 A/B/D 的 lane/column 映射，见图组和表 50。

![表 50：tcgen05 相关布局](../../all_in_one/9.5/images/ch09/tcgen05/table-9.7.18-50.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/tcgen05-data-path-layout-a1.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/tcgen05-data-path-layout-a2.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/tcgen05-data-path-layout-b1.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/tcgen05-data-path-layout-b2.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/tcgen05-data-path-layout-c1.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/tcgen05-data-path-layout-c2.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/tcgen05-data-path-layout-d1.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/tcgen05-data-path-layout-d2.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/tcgen05-data-path-layout-e1.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/tcgen05-data-path-layout-e2.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/tcgen05-data-path-layout-f1.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/tcgen05-data-path-layout-f2.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/tcgen05-data-path-layout-g1.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/tcgen05-data-path-layout-g2.png)

#### 9.7.18.10.6. Shared Memory Layout and Swizzling

shared memory A/B 的布局与 swizzling 见表 51、52 和图组。

![表 51：tcgen05 相关布局](../../all_in_one/9.5/images/ch09/tcgen05/table-9.7.18-51.png)

![表 52：tcgen05 相关布局](../../all_in_one/9.5/images/ch09/tcgen05/table-9.7.18-52.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/tcgen05-smem-layout-128B-32B-atom-mn.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/tcgen05-smem-layout-128B-mn.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/tcgen05-smem-layout-128B-k.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/tcgen05-smem-layout-64B-mn.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/tcgen05-smem-layout-64B-k.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/tcgen05-smem-layout-32B-mn.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/tcgen05-smem-layout-32B-k.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/tcgen05-smem-layout-no-swizzle-mn.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/tcgen05-smem-layout-no-swizzle-k.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/tcgen05-smem-layout-k.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/tcgen05-smem-layout-mn.png)

#### 9.7.18.10.7. Block Scaling for tcgen05.mma

block scaling 形式为 `D = (A*scale_A)*(B*scale_B)+D`；scale factor 布局见表 53、54 和图组。

![表 53：tcgen05 相关布局](../../all_in_one/9.5/images/ch09/tcgen05/table-9.7.18-53.png)

![表 54：tcgen05 相关布局](../../all_in_one/9.5/images/ch09/tcgen05/table-9.7.18-54.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/tcgen05-mma-block-scaling.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/tcgen05-mma-scale-factor-a-1x-dig.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/tcgen05-mma-scale-factor-a-1x-128-lane-dig.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/tcgen05-mma-scale-factor-a-2x-dig.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/tcgen05-mma-scale-factor-a-2x-128-lane-dig.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/tcgen05-mma-scale-factor-a-4x-dig.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/tcgen05-mma-scale-factor-a-4x-128-lane-dig.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/tcgen05-mma-scale-factor-a-block32-k96-dig1.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/tcgen05-mma-scale-factor-a-block32-k96-dig2.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/tcgen05-mma-scale-factor-a-block32-k96-dig3.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/tcgen05-mma-scale-factor-a-block32-k96-dig4.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/tcgen05-mma-scale-factor-a-block32-k96-128-lane-dig1.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/tcgen05-mma-scale-factor-a-block32-k96-128-lane-dig2.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/tcgen05-mma-scale-factor-a-block32-k96-128-lane-dig3.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/tcgen05-mma-scale-factor-a-block32-k96-128-lane-dig4.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/tcgen05-mma-scale-factor-a-block16-k96-dig1.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/tcgen05-mma-scale-factor-a-block16-k96-dig2.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/tcgen05-mma-scale-factor-a-block16-k96-128-lane-dig1.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/tcgen05-mma-scale-factor-a-block16-k96-128-lane-dig2.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/tcgen05-mma-scale-factor-a-block16-k128_256-dig.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/tcgen05-mma-scale-factor-a-block16-k128_256-128-lane-dig.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/tcgen05-mma-scale-factor-b-1x-dig.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/tcgen05-mma-scale-factor-b-2x-dig.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/tcgen05-mma-scale-factor-b-4x-dig.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/tcgen05-mma-scale-factor-b-block32-k96-nlt128-dig1.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/tcgen05-mma-scale-factor-b-block32-k96-nlt128-dig2.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/tcgen05-mma-scale-factor-b-block32-k96-nlt128-dig3.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/tcgen05-mma-scale-factor-b-block32-k96-nlt128-dig4.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/tcgen05-mma-scale-factor-b-block32-k96-ngt128-dig1.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/tcgen05-mma-scale-factor-b-block32-k96-ngt128-dig2.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/tcgen05-mma-scale-factor-b-block32-k96-ngt128-dig3.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/tcgen05-mma-scale-factor-b-block32-k96-ngt128-dig4.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/tcgen05-mma-scale-factor-b-block32-k96-ngt128-dig5.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/tcgen05-mma-scale-factor-b-block32-k96-ngt128-dig6.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/tcgen05-mma-scale-factor-b-block16-k96-nlt128-dig1.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/tcgen05-mma-scale-factor-b-block16-k96-nlt128-dig2.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/tcgen05-mma-scale-factor-b-block16-k96-ngt128-dig1.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/tcgen05-mma-scale-factor-b-block16-k96-ngt128-dig2.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/tcgen05-mma-scale-factor-b-block16-k96-ngt128-dig3.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/tcgen05-mma-scale-factor-b-block16-k96-ngt128-dig4.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/tcgen05-mma-scale-factor-b-block16-k128-256-nlt128-dig1.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/tcgen05-mma-scale-factor-b-block16-k128-256-ngt128-dig1.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/tcgen05-mma-scale-factor-b-block16-k128-256-ngt128-dig2.png)

#### 9.7.18.10.8. Decompression of input matrices

tcgen05 MMA 支持输入矩阵解压缩，LUT-B 布局见图组。

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/tcgen05-decompress-lut-b-layout.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/decompress-lut-b-matrix.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/decompress-matrix-b-usage.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/gmem-tmem-layout-lut-b.png)

#### 9.7.18.10.9. Sparse Matrices

稀疏 tcgen05 MMA 的 metadata 和 sparsity selector 见表 55 和图组。

![表 55：tcgen05 相关布局](../../all_in_one/9.5/images/ch09/tcgen05/table-9.7.18-55.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/tcgen05-sparse-mma-metadata-tf32.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/tcgen05-sparse-mma-metadata-f16-f8f6f4-mxf8f6f4.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/tcgen05-sparse-mma-metadata-mxf4.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/tcgen05-sparse-mma-metadata-mxf4-v1.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/tcgen05-sparse-matrices-sparsity-selector-kind-f16-m64.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/tcgen05-sparse-matrices-sparsity-selector-kind-f16-m128-256.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/tcgen05-sparse-matrices-sparsity-selector-kind-tf32-m64.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/tcgen05-sparse-matrices-sparsity-selector-kind-tf32-m128-256.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/tcgen05-sparse-matrices-sparsity-selector-kind-f8f6f4-mxf8f6f4-m64.png)

![图：tcgen05 布局](../../all_in_one/9.5/images/ch09/tcgen05/tcgen05-sparse-matrices-sparsity-selector-kind-f8f6f4-mxf8f6f4-m128-256.png)

#### 9.7.18.10.10. TensorCore 5th Generation of MMA Instructions

`tcgen05.mma` 的语法、shape、类型、block scaling、sparse 变体等由表 56–61 给出；完成由 `tcgen05.commit` 跟踪。

![表 56：tcgen05 相关布局](../../all_in_one/9.5/images/ch09/tcgen05/table-9.7.18-56.png)

![表 57：tcgen05 相关布局](../../all_in_one/9.5/images/ch09/tcgen05/table-9.7.18-57.png)

![表 58：tcgen05 相关布局](../../all_in_one/9.5/images/ch09/tcgen05/table-9.7.18-58.png)

![表 59：tcgen05 相关布局](../../all_in_one/9.5/images/ch09/tcgen05/table-9.7.18-59.png)

![表 60：tcgen05 相关布局](../../all_in_one/9.5/images/ch09/tcgen05/table-9.7.18-60.png)

![表 61：tcgen05 相关布局](../../all_in_one/9.5/images/ch09/tcgen05/table-9.7.18-61.png)

#### 9.7.18.11. TensorCore 5th Generation Specialized Synchronization Operations

tcgen05 专用同步操作。

#### 9.7.18.11.1. TensorCore 5th Generation Instructions: tcgen05.fence

`tcgen05.fence` 在 tcgen05 指令与前后操作之间建立顺序，分为 `before_thread_sync`/`after_thread_sync` 等变体；必须与 `tcgen05.commit`/mbarrier 正确组合。

#### 9.7.18.12. TensorCore 5th Generation Async Synchronization Operations

tcgen05 异步同步操作。

#### 9.7.18.12.1. TensorCore 5th Generation Instructions: tcgen05.commit

`tcgen05.commit` 把此前发起的 tcgen05 异步操作提交到 mbarrier，完成时对 mbarrier 执行 complete-tx；用于 producer/consumer 同步。

## 9.7.19. Stack Manipulation Instructions

栈操作指令用于在当前函数栈帧上动态分配/释放内存：

```
stacksave
stackrestore
alloca
```

### 9.7.19.1. Stack Manipulation Instructions: stacksave

`stacksave`：把当前栈指针值保存到寄存器。

**用法**

```
stacksave.type d;

.type = { .u32, .u64 };
```

**指令描述**

把当前栈指针值复制到目标 `d`。返回的指针可用于后续 `stackrestore` 恢复栈指针；如果在 `stackrestore` 前修改 `d`，可能破坏栈中数据。`d` 类型与指令类型相同。

**语义**

```
d = stackptr;
```

**PTX ISA 注意事项**

PTX ISA 7.3 引入。

**目标 ISA 注意事项**

要求 `sm_52` 或更高。

**例子**

```
.reg .u32 rd;
stacksave.u32 rd;

.reg .u64 rd1;
stacksave.u64 rd1;
```

### 9.7.19.2. Stack Manipulation Instructions: stackrestore

`stackrestore`：用新值更新栈指针。

**用法**

```
stackrestore.type a;

.type = { .u32, .u64 };
```

**指令描述**

把当前栈指针设为源寄存器 `a`。`a` 由此前的 `stacksave` 写入时，会恢复 `stacksave` 执行前的栈状态。若 `a` 是任意值，可能破坏栈指针；正确用法是在 `stacksave.type a` 之后使用 `stackrestore.type a`，且中间不重新定义 `a`。`a` 类型与指令类型相同。

**语义**

```
stackptr = a;
```

**PTX ISA 注意事项**

PTX ISA 7.3 引入。

**目标 ISA 注意事项**

要求 `sm_52` 或更高。

**例子**

```
.reg .u32 ra;
stacksave.u32 ra;
// 可能修改栈指针的代码
...
stackrestore.u32 ra;
```

### 9.7.19.3. Stack Manipulation Instructions: alloca

`alloca`：在栈上动态分配内存。

**用法**

```
alloca.type ptr, size{, immAlign};

.type = { .u32, .u64 };
```

**指令描述**

在当前函数栈帧上动态分配内存并更新栈指针；返回的 `ptr` 指向 local memory，可作为 `ld.local`/`st.local` 的地址操作数。

如果栈上内存不足，`alloca` 可能导致栈溢出；此时通过 `ptr` 访问已分配内存会导致未定义行为。

`alloca` 分配的内存在以下情况释放：

- 函数退出时自动释放；
- 用 `stacksave`/`stackrestore` 显式释放：在 `alloca` 前用 `stacksave` 保存栈指针，`alloca` 后用 `stackrestore` 恢复；执行 `stackrestore` 后再访问已释放内存，行为未定义。

`size` 是无符号字节数；`size = 0` 可能不会得到有效分配。`ptr`、`size` 类型与指令类型相同。

`immAlign` 是 32-bit 对齐要求，整数常量，必须是 2 的幂且不超过 `2^23`；可选，默认 8（最小保证对齐）。

**语义**

```
a = max(immAlign, frame_align); // frame_align 是最小保证对齐
stackptr = alloc_stack_mem(size, a); // 栈向下增长，返回更低地址
stacksave ptr; // ptr 是分配内存的最低地址
```

**PTX ISA 注意事项**

PTX ISA 7.3 引入。

**目标 ISA 注意事项**

要求 `sm_52` 或更高。

**例子**

```
.reg .u32 ra, stackptr, ptr, size;

stacksave.u32 stackptr;
alloca ptr, size, 8;
st.local.u32 [ptr], ra;
stackrestore.u32 stackptr;
```

## 9.7.20. Video Instructions

视频指令都作用于 32-bit 寄存器操作数，按核心操作作用于单个还是多个值分为 scalar 和 SIMD 两类。视频指令包括：

```
vadd, vadd2, vadd4
vsub, vsub2, vsub4
vmad
vavrg2, vavrg4
vabsdiff, vabsdiff2, vabsdiff4
vmin, vmin2, vmin4
vmax, vmax2, vmax4
vshl
vshr
vset, vset2, vset4
```

### 9.7.20.1. Scalar Video Instructions

所有 scalar video 指令作用于 32-bit 寄存器操作数，执行以下阶段：

1. 从源操作数中提取 byte/half-word/word 值，按类型符号扩展或零扩展为 signed 33-bit 输入；
2. 执行标量算术，得到 signed 34-bit 结果；
3. 可选地把结果钳制到目标类型范围；
4. 可选地执行第二操作（与第三操作数相加/min/max），或把中间结果截断为 byte/half-word 并合并到第三操作数的指定位置。

一般格式：

```
vop.dtype.atype.btype{.sat} d, a{.asel}, b{.bsel};
vop.dtype.atype.btype{.sat}.secop d, a{.asel}, b{.bsel}, c;
vop.dtype.atype.btype{.sat} d.dsel, a{.asel}, b{.bsel}, c;

.dtype = .atype = .btype = { .u32, .s32 };
.dsel = .asel = .bsel = { .b0, .b1, .b2, .b3, .h0, .h1 };
.secop = { .add, .min, .max };
```

源/目标都是 32-bit 寄存器；`asel`/`bsel` 选择输入的 byte/half-word，`dsel` 指定合并位置。`.sat` 按目标类型和有符号性钳制；`.secop` 与第三操作数做二次运算；`dsel` 形式把结果合并到 `c` 的指定位。

#### 9.7.20.1.1. Scalar Video Instructions: vadd, vsub, vabsdiff, vmin, vmax

`vadd`/`vsub`：byte/half-word/word 加/减；`vabsdiff`：差的绝对值；`vmin`/`vmax`：最小/最大值。

**用法**

```
vop.dtype.atype.btype{.sat} d, a{.asel}, b{.bsel};
vop.dtype.atype.btype{.sat}.op2 d, a{.asel}, b{.bsel}, c;
vop.dtype.atype.btype{.sat} d.dsel, a{.asel}, b{.bsel}, c;

.vop = { vadd, vsub, vabsdiff, vmin, vmax };
.op2 = { .add, .min, .max };
```

**语义**

```
ta = partSelectSignExtend(a, atype, asel);
tb = partSelectSignExtend(b, btype, bsel);
switch (vop) {
 case vadd: tmp = ta + tb;
 case vsub: tmp = ta - tb;
 case vabsdiff: tmp = |ta - tb|;
 case vmin: tmp = MIN(ta, tb);
 case vmax: tmp = MAX(ta, tb);
}
tmp = optSaturate(tmp, sat, isSigned(dtype), dsel);
d = optSecondaryOp(op2, tmp, c);
d = optMerge(dsel, tmp, c);
```

**PTX ISA 注意事项**

PTX ISA 2.0 引入。

**目标 ISA 注意事项**

要求 `sm_20` 或更高。

**例子**

```
vadd.s32.u32.s32.sat r1, r2.b0, r3.h0;
vsub.s32.s32.u32.sat r1, r2.h1, r3.h1;
vabsdiff.s32.s32.s32.sat r1.h0, r2.b0, r3.b2, c;
vmin.s32.s32.s32.sat.add r1, r2, r3, c;
```

#### 9.7.20.1.2. Scalar Video Instructions: vshl, vshr

`vshl`/`vshr`：byte/half-word/word 左/右移。

**用法**

```
vop.dtype.atype.u32{.sat}.mode d, a{.asel}, b{.bsel};
vop.dtype.atype.u32{.sat}.mode.op2 d, a{.asel}, b{.bsel}, c;
vop.dtype.atype.u32{.sat}.mode d.dsel, a{.asel}, b{.bsel}, c;

.vop = { vshl, vshr };
.mode = { .clamp, .wrap };
.op2 = { .add, .min, .max };
```

**指令描述**

`vshl` 左移，右侧补零；`vshr` 右移，有符号补符号位，无符号补零。`.clamp` 时移位数大于 32 钳制为 32；`.wrap` 时移位数取低 5 位。可选 `.sat`、`.op2`、`dsel`。

**PTX ISA 注意事项**

PTX ISA 2.0 引入。

**目标 ISA 注意事项**

要求 `sm_20` 或更高。

**例子**

```
vshl.s32.u32.u32.clamp r1, r2, r3;
vshr.u32.u32.u32.wrap r1, r2, r3.h1;
```

#### 9.7.20.1.3. Scalar Video Instructions: vmad

`vmad`：byte/half-word/word 乘加。

**用法**

```
vmad.dtype.atype.btype{.sat}{.scale} d, {-}a{.asel}, {-}b{.bsel}, {-}c;
vmad.dtype.atype.btype.po{.sat}{.scale} d, a{.asel}, b{.bsel}, c;

.scale = { .shr7, .shr15 };
```

**指令描述**

计算 `(a*b)+c`，支持操作数取负、`.po`（+1，用于求平均）和右移缩放。a/b 分别取负等效于乘积取负；PTX 允许对 `(a*b)` 或 `c` 取负。`.po` 模式不能对源取负。中间结果/最终结果的有符号性由类型和取负组合决定。结果按 `.scale` 右移，按最终符号扩展或零扩展，再按 `.sat` 钳制。

**PTX ISA 注意事项**

PTX ISA 2.0 引入。

**目标 ISA 注意事项**

要求 `sm_20` 或更高。

**例子**

```
vmad.s32.s32.u32.sat r0, r1, r2, -r3;
vmad.u32.u32.u32.shr15 r0, r1.h0, r2.h0, r3;
```

#### 9.7.20.1.4. Scalar Video Instructions: vset

`vset`：byte/half-word/word 比较。

**用法**

```
vset.atype.btype.cmp d, a{.asel}, b{.bsel};
vset.atype.btype.cmp.op2 d, a{.asel}, b{.bsel}, c;
vset.atype.btype.cmp d.dsel, a{.asel}, b{.bsel}, c;

.cmp = { .eq, .ne, .lt, .le, .gt, .ge };
```

**指令描述**

按 `.cmp` 比较输入，比较结果总是无符号，因此 `d`/`c` 也按无符号处理。可选 `.op2` 或 `dsel` 合并。

**PTX ISA 注意事项**

PTX ISA 2.0 引入。

**目标 ISA 注意事项**

要求 `sm_20` 或更高。

**例子**

```
vset.s32.u32.lt r1, r2, r3;
vset.u32.u32.ne r1, r2, r3.h1;
```

### 9.7.20.2. SIMD Video Instructions

SIMD video 指令作用于 16-bit 值对和 8-bit 值四元组，包括：

```
vadd2, vadd4
vsub2, vsub4
vavrg2, vavrg4
vabsdiff2, vabsdiff4
vmin2, vmin4
vmax2, vmax4
vset2, vset4
```

执行阶段：提取并符号/零扩展为 signed 17-bit 值对；执行 SIMD 算术；按目标类型钳制；可选第二 SIMD 合并或标量累加。一般格式：

```
vop2.dtype.atype.btype{.sat}{.add} d{.mask}, a{.asel}, b{.bsel}, c;
vop4.dtype.atype.btype{.sat}{.add} d{.mask}, a{.asel}, b{.bsel}, c;

.dtype = .atype = .btype = { .u32, .s32 };
```

`vop2` 的 `.mask = {.h0,.h1,.h10}`，默认 `.h10`；`asel/bsel` 为 `.hxy`。`vop4` 的 `.mask` 为 `.b0..b3210` 组合，默认 `.b3210`；`asel/bsel` 为 `.bxyzw`。

#### 9.7.20.2.1. SIMD Video Instructions: vadd2, vsub2, vavrg2, vabsdiff2, vmin2, vmax2

`vadd2`/`vsub2`：双 half-word 加/减；`vavrg2`：平均；`vabsdiff2`：绝对差；`vmin2`/`vmax2`：最小/最大。

**用法**

```
vop2.dtype.atype.btype{.sat} d{.mask}, a{.asel}, b{.bsel}, c;
vop2.dtype.atype.btype.add d{.mask}, a{.asel}, b{.bsel}, c;
```

**语义**

从 `a`/`b` 的四个 half-word 中按 `asel`/`bsel` 选两个，按类型扩展后并行运算；`.sat` 按目标类型钳制到 S16/U16。第二操作数是 `.add` 时把结果加到 `c`；否则按 `mask` 用结果替换 `c` 对应 half-word。

**PTX ISA 注意事项**

PTX ISA 3.0 引入。

**目标 ISA 注意事项**

要求 `sm_30` 或更高。

**例子**

```
vadd2.s32.s32.u32.sat r1, r2, r3, r1;
vsub2.s32.s32.s32.sat r1.h0, r2.h10, r3.h32, r1;
vmin2.s32.u32.u32.add r1.h10, r2.h00, r3.h22, r1;
```

#### 9.7.20.2.2. SIMD Video Instructions: vset2

`vset2`：双 half-word SIMD 比较。

**用法**

```
vset2.atype.btype.cmp d{.mask}, a{.asel}, b{.bsel}, c;
vset2.atype.btype.cmp.add d{.mask}, a{.asel}, b{.bsel}, c;
```

**指令描述**

按 `.cmp` 并行比较两个 half-word；比较结果无符号，`d`/`c` 的 half-word 按无符号处理。`.add` 时把结果累加到 `c`，否则按 `mask` 合并。

**PTX ISA 注意事项**

PTX ISA 3.0 引入。

**目标 ISA 注意事项**

要求 `sm_30` 或更高。

**例子**

```
vset2.s32.u32.lt r1, r2, r3, r0;
vset2.u32.u32.ne.add r1, r2, r3, r0;
```

#### 9.7.20.2.3. SIMD Video Instructions: vadd4, vsub4, vavrg4, vabsdiff4, vmin4, vmax4

`vadd4`/`vsub4`：四 byte 加/减；`vavrg4`：平均；`vabsdiff4`：绝对差；`vmin4`/`vmax4`：最小/最大。

**用法**

```
vop4.dtype.atype.btype{.sat} d{.mask}, a{.asel}, b{.bsel}, c;
vop4.dtype.atype.btype.add d{.mask}, a{.asel}, b{.bsel}, c;
```

**语义**

从 `a`/`b` 的八个 byte 中按 `asel`/`bsel` 选四个，按类型扩展后并行运算；`.sat` 按目标类型钳制到 S8/U8。`.add` 时把结果累加到 `c`，否则按 `mask` 用结果替换 `c` 对应 byte。

**PTX ISA 注意事项**

PTX ISA 3.0 引入。

**目标 ISA 注意事项**

要求 `sm_30` 或更高。

**例子**

```
vadd4.s32.s32.u32.sat r1, r2, r3, r1;
vsub4.s32.s32.s32.sat r1.b0, r2.b3210, r3.b7654, r1;
vmin4.s32.u32.u32.add r1.b0, r2.b0000, r3.b2222, r1;
```

#### 9.7.20.2.4. SIMD Video Instructions: vset4

`vset4`：四 byte SIMD 比较。

**用法**

```
vset4.atype.btype.cmp d{.mask}, a{.asel}, b{.bsel}, c;
vset4.atype.btype.cmp.add d{.mask}, a{.asel}, b{.bsel}, c;
```

**指令描述**

按 `.cmp` 并行比较四个 byte；比较结果无符号，`d`/`c` 的 byte 按无符号处理。`.add` 时累加，否则按 `mask` 合并。

**PTX ISA 注意事项**

PTX ISA 3.0 引入。

**目标 ISA 注意事项**

要求 `sm_30` 或更高。

**例子**

```
vset4.s32.u32.lt r1, r2, r3, r0;
vset4.u32.u32.ne.max r1, r2, r3, r0;
```

## 9.7.21. Miscellaneous Instructions

杂项指令包括：

```
brkpt
nanosleep
pmevent
trap
setmaxnreg
trace.mark
```

### 9.7.21.1. Miscellaneous Instructions: brkpt

`brkpt`：断点。

**用法**

```
brkpt;
```

**指令描述**

挂起执行。

**PTX ISA 注意事项**

PTX ISA 1.0 引入。

**目标 ISA 注意事项**

要求 `sm_11` 或更高。

**例子**

```
 brkpt;
@p brkpt;
```

### 9.7.21.2. Miscellaneous Instructions: nanosleep

`nanosleep`：让线程休眠约指定纳秒。

**用法**

```
nanosleep.u32 t;
```

**指令描述**

让线程休眠约 `t` 纳秒；`t` 可以是寄存器或立即数。实际休眠时间在 `[0, 2*t]` 内，最大 1 毫秒。实现可能缩短 warp 内单个线程的休眠，使所有休眠线程一起唤醒。

**PTX ISA 注意事项**

PTX ISA 6.3 引入。

**目标 ISA 注意事项**

要求 `sm_70` 或更高。

**例子**

```
.reg .b32 r;
.reg .pred p;

nanosleep.u32 r;
nanosleep.u32 42;
@p nanosleep.u32 r;
```

### 9.7.21.3. Miscellaneous Instructions: pmevent

`pmevent`：触发一个或多个性能监视事件。

**用法**

```
pmevent a; // 触发单个事件
pmevent.mask a; // 触发一个或多个事件
```

**指令描述**

用立即数 `a` 指定事件索引或掩码。`pmevent` 触发索引 `0..15` 的单个事件；`pmevent.mask` 用 16-bit 立即数的每个 bit 控制一个事件。程序化性能事件可以与硬件事件用布尔函数组合，累加到四个性能计数器之一；事件与计数器的关系由 host API 配置。当前有 16 个性能监视事件，编号 0–15。

**PTX ISA 注意事项**

`pmevent` 在 1.4 引入；`pmevent.mask` 在 3.0 引入。

**目标 ISA 注意事项**

`pmevent` 支持所有目标；`pmevent.mask` 要求 `sm_20` 或更高。

**例子**

```
 pmevent 1;
@p pmevent 7;
@q pmevent.mask 0xff;
```

### 9.7.21.4. Miscellaneous Instructions: trap

`trap`：执行 trap 操作。

**用法**

```
trap;
```

**指令描述**

中止执行并向 host CPU 产生中断。

**PTX ISA 注意事项**

PTX ISA 1.0 引入。

**目标 ISA 注意事项**

支持所有目标架构。

**例子**

```
 trap;
@p trap;
```

### 9.7.21.5. Miscellaneous Instructions: setmaxnreg

`setmaxnreg`：提示改变 warp 拥有的寄存器数。

**用法**

```
setmaxnreg.action.sync.aligned.u32 imm-reg-count;

.action = { .inc, .dec };
```

**指令描述**

提示系统把执行 warp 的每线程最大寄存器数更新为 `imm-reg-count`。`.dec` 释放额外寄存器，把绝对上限从当前值降到 `imm-reg-count`；`.inc` 请求额外寄存器，把绝对上限从当前值升到 `imm-reg-count`。

每个 CTA 维护一个可用寄存器池；`setmaxnreg` 从池中取寄存器或向池中释放。`setmaxnreg.inc` 会阻塞直到池中有足够寄存器；从池中获得的新寄存器初始内容未定义，使用前必须初始化。

同一 warpgroup 中所有 warp 必须执行同一条 `setmaxnreg`；执行后、下一条 `setmaxnreg` 前必须显式同步；否则行为未定义。

`imm-reg-count` 是整数常量，范围 24–256（含），必须是 8 的倍数。寄存器文件变化总是发生在寄存器文件尾部。kernel 必须通过编译选项/性能调优伪指令指定有效的每线程最大寄存器数，否则该指令可能无效。

`.dec` 要求执行前 warp 的每线程最大寄存器数大于等于 `imm-reg-count`；`.inc` 要求小于等于；否则行为未定义。

必须 `.sync`/`.aligned`；warpgroup 内所有线程必须执行同一指令，条件代码中必须保证条件相同。

**PTX ISA 注意事项**

PTX ISA 8.0 引入。

**目标 ISA 注意事项**

支持 `sm_90a`/`sm_100a`/`sm_101a`（9.0 起更名 `sm_110a`）/`sm_120a`，以及 8.8 起同 family 的 `sm_100f`/`sm_101f`/`sm_120f`/`sm_110f`。

**例子**

```
setmaxnreg.dec.sync.aligned.u32 64;
setmaxnreg.inc.sync.aligned.u32 192;
```

### 9.7.21.6. Miscellaneous Instructions: trace.mark

`trace.mark`：标记性能监视事件。

**用法**

```
trace.mark{.payload_size} event-id {, payload} {, event-label};
trace.mark.cond{.payload_size} event-id, {!}predicate {, payload} {, event-label};

.payload_size = { .b32, .b64 };
```

**指令描述**

创建并标记一个性能监视事件。事件记录由 timestamp 和 event information 组成；event information 是 `event-id` 与 `payload` 的拼接，大小如下：

![表 1：trace.mark 事件信息大小](../../all_in_one/9.5/images/ch09/table-9.7.21-trace.png)

事件信息大小可以是 12-bit、44-bit 或 76-bit；`payload` 可选，其大小决定总大小。

`event-id` 是静态事件标识，必须是 `[0..4095]` 的非负立即数。`payload` 是动态事件信息，大小由 `.payload_size` 指定为 32/64-bit。

`.cond` 使事件生成条件化：谓词为 False 时不执行；成功创建事件要求谓词为 True 且指令保护谓词（若有）为 True。

可选 `event-label` 为事件提供额外元数据；所有指令实例的元数据由模块级 `.metadata_section` 伪指令指定，`event-label` 选择对应部分，必须用 `.metadata_label` 在 `.metadata_section` 中恰好一个 `.metadata` 元素内声明。

性能工具可能覆盖 `event-id`，以保证执行期间唯一。

**PTX ISA 注意事项**

PTX ISA 9.5 引入。

**目标 ISA 注意事项**

支持同 family 的 `sm_107f` 或更高。

**例子**

```
.metadata_section {
 .metadata_domain 1
 .metadata 1 { "kernel: event1", "init portion", .b32 1 }
 .metadata 2 { "kernel: event2", "compute intense portion" }
 .metadata 3 { "kernel: event3", "epilogue portion", .b32 3, .b32 8, .b32 64 }
 .metadata 4 { "associate_label1_event1", .b32 0, .metadata_label "event_label1", .metadata_index 1 }
 .metadata 5 { "associate_label2_event2", .b32 0, .metadata_label "event_label2", .metadata_index 2 }
 .metadata 6 { "associate_label3_event3", .b32 0, .metadata_label "event_label3", .metadata_index 3 }
}
.entry kernel()
{
 .reg .b32 a32;
 .reg .b64 a64;
 .reg .pred r;

 // init code
 ...
 trace.mark 0 event_label1;

 // computational intense code
 ...
 trace.mark.b32 1, a32, event_label2;

 // epilogue code
 ...
 trace.mark.cond.b64 2, !r, a64, event_label3;
}
```
