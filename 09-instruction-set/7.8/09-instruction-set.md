# Chapter 9. Instruction Set
本章就是整个手册的大头了，介绍各种指令的格式、语法以及作用等。

## 9.2.  PTX Instructions
通常来说，PTX指令有0-4个操作数，并且有一个可选的条件判断符在操作符的左边，并且用`@`前缀表示：

```
@p opcode;
@p opcode a;
@p opcode d, a;
@p opcode d, a, b;
@p opcode d, a, b, c;
```
上述指令中，位于操作符右边最近的操作数`d`为目标操作数，其余为源操作数。

当`setp`操作修改两个目标操作数时，我们通过`|`符号进行多个操作数的分隔：
```
setp.lt.s32 p|q, a, b; // p = (a < b); q = !(a < b);
```

对于某些指令，目标操作数是可选的。用下划线(_)表示的`bit bucket`操作数可以用来代替目标寄存器。

## 9.3.  Predicated Execution
在PTX中，条件寄存器时虚拟的(个人理解就是在物理资源上没有对应的寄存器)，通过`.pred`作为类型标注，所以条件寄存器可以按照如下方式声明：
```
.reg .pred p, q, r;
```

**所有的指令**都可以增加条件操作数来控制执行，使用`@{!}p`来进行条件标注。`@!p`表示条件p取非，注意任何时候表示条件前缀`@`必不可少

举个例子：
```
// c代码中的判断
if (i < n)
 j = j + 1;

// 对应的ptx代码
setp.lt.s32 p, i, n; // p = (i < n)
@p add.s32 j, j, 1; // if i < n, add 1 to j
```
如果上述例子有额外的分支，ptx代码如下：
```
 setp.lt.s32 p, i, n; // compare i to n
@!p bra L1; // if p==False, jump to L1
 add.s32 j, j, 1;
L1: ...
```

### 9.3.1.  Comparisons

#### 9.3.1.1.  Integer and Bit-Size Comparisons

直接上图：
![table19](../../all_in_one/7.8/images/table19.png)

#### 9.3.1.2.  Floating Point Comparisons
![table20](../../all_in_one/7.8/images/table20.png)

![table21](../../all_in_one/7.8/images/table21.png)

![table22](../../all_in_one/7.8/images/table22.png)

### 9.3.2.  Manipulating Predicates
条件判断值可以由如下的指令计算和操作，如：`and`, `or`, `xor`, `not`, `mov`。

PTX中没有直接的办法可以将条件值和整型值之间做转换，也没有直接的办法去读写条件寄存器的值。

不过，`setp`指令可以根据整型值生成条件值，`selp`指令可以根据条件值生成整型值。

举个例子：
```
selp.u32 %r1,1,0,%p; // selp其实就是实现的 ?: 三目运算操作符
```

## 9.4.  Type Information for Instructions and Operands
类型指令一定会有显式的类型大小标注。举个例子：
```
.reg .u16 d, a, b;
 add.u16 d, a, b; // perform a 16-bit unsigned add
```

有些指令甚至需要多个类型标注，大部分情况出现在`cvt`类型转换指令中。如：
```
.reg .u16 a;
.reg .f32 d;
cvt.f32.u16 d, a; // convert 16-bit unsigned to 32-bit float
```

指令和操作数的类型一致性服从如下原则：
1. Bit-size类型与其他任意的同size类型一致；
2. 有符号整型和无符号整型在大小相同的情况下是一致的，并且整型操作数可能会被默认转换为指令类型。例如，在有符号整数指令中使用的无符号整数操作数将被该指令视为有符号整数；
3. 浮点类型只有在大小相同的情况下才一致。也就是说，它们必须完全匹配（完全匹配的意思应该是指，符号位-指数位-精度位的大小均一致）。

关于类型检测规则如下表所示：
![table32](../../all_in_one/7.8/images/table23.png)

### 9.4.1.  Operand Size Exceeding Instruction-Type Size
为了方便起见，`ld`、`st`和`cvt`指令允许源操作数和目标操作数比指令类型更宽，这样就可以使用常规宽度寄存器加载、存储和转换较窄的值。

当源操作数的位数超过了指令大小，源数据会被截断处理(chopped)。

数据之间转换的情况如下表所示，需要注意的是某些指令对于某些类型是不支持的，如：`cvt`指令不支持`bX`类型的指令。
![table24](../../all_in_one/7.8/images/table24.png)

上表中的注意事项总结如下：
1. 源寄存器大小必须大于或等于指令类型大小；
2. Bit-size源寄存器可以与任何类型搭配使用，只不过可能会出现数据截断的情况；
3. 整型源寄存器可以与任何Bit-size或整型类型搭配使用，不过也存在数据截断的情况；
4. 浮点只能与Bit-size或完全匹配的浮点类型搭配使用。

对于目标寄存器，当目标操作数的大小超过指令类型的大小时，目标数据将被零扩展(zero-extend)或符号扩展(sign-extend)到目标寄存器的大小。如果对应的指令类型是带符号整数，则数据是带**符号扩展**;否则，数据为**零扩展**。

![table25](../../all_in_one/7.8/images/table25.png)

上表中的注意事项基本与源操作数类型转换中的一样，不再赘述。

## 9.5.  Divergence of Threads in Control Constructs
在同一个CTA中执行的线程，如果不同的线程进入了不同的控制流分支中，那么我们说这是线程分化(divergent)。反之，如果所有线程都执行同样的控制流分支，那么我们说是线程统一(uniform)。

线程分化的性能会比线程统一差，不过编译器会尽可能帮我们优化线程分化代码，但是理想状态下，如果程序员能够在PTX程序中尽可能约束线程统一逻辑，自然是最好。(这是基础了。。。会写ptx大的程序员不可能不清楚这人一点)

## 9.6.  Semantics
指令语义描述的目标是用尽可能简单的语言描述所有情况下的结果。语义是用C语言描述的，除非C语言表达能力不够。

### 9.6.1.  Machine-Specific Semantics of 16-bit Code
这一小节说的不是特别多，个人觉得总结起来就一句话，如果说是追求更好的性能，那么针对16bit的机器，尽量使用16-bit代码，不然虽然在PTX层面可以统一代码，但是到了实际的机器平台上面，可能会引入额外的转换操作或者执行差异等等。
原文
PTX 程序可在采用 16 位或 32 位数据通路（data path）的 GPU 上执行。当在 32 位数据通路上执行时，PTX 中的 16 位寄存器会映射到 32 位物理寄存器，且 16 位运算会被提升为 32 位运算。这可能导致同一代码在 16 位机器与 32 位机器上运行时出现计算差异 —— 因为被提升后的运算中，寄存器的高半字（high-order half-word）可能存在 16 位物理寄存器中没有的位。这些额外的精度位可能会在应用层显现，例如通过右移指令（right-shift instruction）就能观察到。
在 PTX 语言层面，一种解决方案是为 16 位代码定义与 16 位数据通路执行逻辑一致的语义。但这种方式会给 “在 32 位数据通路上执行的 16 位代码” 带来性能损耗：因为转换后的代码需要添加大量额外的掩码指令（masking instructions），以屏蔽 32 位寄存器高半字中多余的精度位。
PTX 并未选择给 “在 32 位 GPU 上运行的 16 位代码” 引入性能损耗，而是将 16 位指令的语义设计为 “与机器相关”（machine-specific）。编译器或开发者可选择通过在程序的适当位置添加显式的 16 位值转换操作，来强制实现可移植、与机器无关的 16 位语义，从而保证代码的可移植性。然而，对于许多性能敏感型应用而言，这种做法并不理想；并且对多数应用来说，接受执行结果的差异，比限制性能更为可取。
## 9.7.  Instructions
接下来基本就是本手册的干货部分了，逐个讲解了PTX中的所有指令的作用即用法。

### 9.7.1.  Integer Arithmetic Instructions

#### 9.7.1.1.  Integer Arithmetic Instructions: add
#### 9.7.1.2.  Integer Arithmetic Instructions: sub
#### 9.7.1.3.  Integer Arithmetic Instructions: mul
add\sub\mul指令，没有除法。

用法：
```
// 加法指令
add.type d, a, b;
add{.sat}.s32 d, a, b; // .sat applies only to .s32
.type = { .u16, .u32, .u64, .s16, .s32, .s64 };

// 减法指令
sub.type d, a, b;
sub{.sat}.s32 d, a, b; // .sat applies only to .s32
.type = { .u16, .u32, .u64, .s16, .s32, .s64 };

// 乘法指令
mul.mode.type d, a, b;
.mode = { .hi, .lo, .wide };
.type = { .u16, .u32, .u64, .s16, .s32, .s64 };
// 举个例子
mul.wide.s16 fa,fxs,fys; // 16*16 bits yields 32 bits
mul.lo.s16 fa,fxs,fys; // 16*16 bits, save only the low 16 bits
mul.wide.s32 z,x,y; // 32*32 bits, creates 64 bit result
```

注意事项：
1. 上述的`.sat`标识符是指Saturation，即将结果限制在[MinInt, MaxInt]防止溢出，`sub\add`只能用于s32的数据类型，而`mul`指令只能用于`hi.sat.s32`的情况。
2. 乘法指令中的`.wide`模式只支持16-bit和32-bit的整型类型，并且默认会双倍扩展源操作数的位数。

#### 9.7.1.4.  Integer Arithmetic Instructions: mad
乘加指令

用法如下：
```
mad.mode.type d, a, b, c;
mad.hi.sat.s32 d, a, b, c;
.mode = { .hi, .lo, .wide };
.type = { .u16, .u32, .u64, .s16, .s32, .s64 };
```
注意事项：
`.mode`与乘法相同，只限制乘法的结果。`.sat`使用限制与乘法相同

#### 9.7.1.5.  Integer Arithmetic Instructions: mul24
#### 9.7.1.6.  Integer Arithmetic Instructions: mad24
24-bit的快速乘法与24-bit快速乘加

用法如下：
```
// 快速乘法
mul24.mode.type d, a, b;
.mode = { .hi, .lo };
.type = { .u32, .s32 };

// 快速乘加
mad24.mode.type d, a, b, c;
mad24.hi.sat.s32 d, a, b, c;
.mode = { .hi, .lo };
.type = { .u32, .s32 };
```

注意事项：
1. 源操作数是由32-bit寄存器搭载，计算结果也保存在32-bit寄存器中；
2. `.lo`模式下，获取24bit x 24bit = 48bit中的低32-bit数据存储，`.hi`则是取高32-bit数据存储。
3. 如果没有硬件的支持，`mul24.hi`、`mad24.hi`可能是无效的。（不过一般也不太会有人用这个）

#### 9.7.1.7.  Integer Arithmetic Instructions: sad
绝对值差求和，表达式如下：
```
// d = c + ((a<b) ? b-a : a-b);
sad.type d, a, b, c;
.type = { .u16, .u32, .u64, .s16, .s32, .s64 };
```

#### 9.7.1.8.  Integer Arithmetic Instructions: div
除法单说，用法和其余四则运算是一样的：
```
div.type d, a, b;
.type = { .u16, .u32, .u64, .s16, .s32, .s64 };
```

注意事项：
**除0所得结果是未定义的**。

#### 9.7.1.9.  Integer Arithmetic Instructions: rem
整型除法求余数，等价于C语言中的`%`运算符。
```
rem.type d, a, b;
.type = { .u16, .u32, .u64, .s16, .s32, .s64 };
```

#### 9.7.1.10.  Integer Arithmetic Instructions: abs
#### 9.7.1.11.  Integer Arithmetic Instructions: neg
取绝对值和相反数
```
abs.type d, a;
.type = { .s16, .s32, .s64 };

neg.type d, a;
.type = { .s16, .s32, .s64 };
```

注意事项：
只支持有符号整型。

#### 9.7.1.12.  Integer Arithmetic Instructions: min
#### 9.7.1.13.  Integer Arithmetic Instructions: max
在两者中间选取min\max值
```
min.type d, a, b;
.type = { .u16, .u32, .u64, .s16, .s32, .s64 };

max.type d, a, b;
.type = { .u16, .u32, .u64, .s16, .s32, .s64 };
```

注意事项：
有无符号是不同的，这里应该是想说，比较的两个数应该同为有符号或者无符号。

#### 9.7.1.14.  Integer Arithmetic Instructions: popc
统计源操作数中有多少bit位是1。
```
popc.type d, a;
.type = { .b32, .b64 };

popc.b32 d, a;
popc.b64 cnt, X; // cnt is .u32

// 对应的C语言逻辑
.u32 d = 0;
while (a != 0) {
 if (a & 0x1) d++;
 a = a >> 1;
} 
```

注意事项：
1. 目标操作数总是32-bit的寄存器；
2. 在`sm_20`及以上的架构才支持。

#### 9.7.1.15.  Integer Arithmetic Instructions: clz
从高位往低位统计bit位为0的个数。
```
clz.type d, a;
.type = { .b32, .b64 };

// C语言表示
// 注意这里是默认从符号位的后一位开始统计的，所以mask为0x80000000.
.u32 d = 0;
if (.type == .b32) { max = 32; mask = 0x80000000; }
else { max = 64; mask = 0x8000000000000000; }
while (d < max && (a&mask == 0) ) {
 d++;
 a = a << 1;
}
```

注意事项：
1. 在`sm_20`以及往上的架构才支持
2. 指令的目标操作数均为`.u32`

#### 9.7.1.16.  Integer Arithmetic Instructions: bfind
找到整型数中**非符号位**中最高有效bit位的位置。
```
bfind.type d, a;
bfind.shiftamt.type d, a;
.type = { .u32, .u64, .s32, .s64 };
```

指令说明：
1. 如果是unsigned int，则返回为1的最高bit位，如果是signed int，负数返回为0的最高bit位，正数则返回为1的最高bit位；
2. 如果`.shiftamt`被标注，可以理解为当前的bit位离最高有效位还需要左移多少位。
3. 如果没有非符号有效位被找到，指令会返回` 0xffffffff`.

注意事项：
1. 在`sm_20`以及往上的架构才支持
2. 指令的目标操作数均为`.u32`


#### 9.7.1.17.  Integer Arithmetic Instructions: fns
找到被设为`1`的第n个bit位。
```
fns.b32 d, mask, base, offset;
```

说明：
1. `mask`是被选择的32-bit数，有`.b32`，`.u32`，`.s32`的数据类型
2. `offset`是基于`base`的位数选择，需要注意的是offset = 1表示第一个bit位即：base + 0, 是`.s32`类型
3. `d`是dst，数据类型为`.b32`
4. 如果找不到被设为1的bit位，则d = 0xffffffff

注意事项：
1. 在`sm_30`以及往上的架构才支持
2. PTX 6.0版本引入该指令

#### 9.7.1.18.  Integer Arithmetic Instructions: brev
bit位反转指令
```
brev.type d, a;
.type = { .b32, .b64 };
```

说明：
1. 这里所说的反转Bit位，不是按位取反，而是进行轴对称反转，如：b[0] = a[31], b[1] = a[30]以此类推。

注意事项：
1. 在`sm_20`以及往上的架构才支持
2. 在PTX 2.0版本引入

#### 9.7.1.19.  Integer Arithmetic Instructions: bfe
截取对应的bit段
```
bfe.type d, a, b, c;
.type = { .u32, .u64, .s32, .s64 };
```

说明：
1. bit段从`a`中选取，差的Bit位补0或着**超出的**部分按照符号位补齐
2. `b`表示截取bit段的开始bit位
3. `c`表示截取bit段的长度，其中`b`和`c`的取值都在0~255的范围内
4. 如果截取的结果`d`的位数大于`a`，那么缺失的部分则按照`a`的符号位进行补齐。

注意事项：
1. 在`sm_20`以及往上的架构才支持
2. PTX 2.0版本引入该指令

#### 9.7.1.20.  Integer Arithmetic Instructions: bfi
插入bit段
```
bfi.type f, a, b, c, d;
.type = { .b32, .b64 };

// example
bfi.b32 d,a,b,start,len;
```

说明：
1. 从a中的截取Bit段放入b中，最终结果存储在f中，c表示bit插入的开始位置，d表示bit插入的长度
2. a\b\f拥有相同的数据类型，c\d为`u32`类型但是数值只能在0~255之间
3. 如果插入长度为0，则结果f=b
4. 如果插入开始位置超过了最高位，结果f=b

注意事项：
1. 在`sm_20`以及往上的架构才支持
2. PTX 2.0版本引入该指令

#### 9.7.1.21.  Integer Arithmetic Instructions: szext
符号扩展或零扩展
```
szext.mode.type d, a, b;
.mode = { .clamp, .wrap };
.type = { .u32, .s32 };

// example
 szext.clamp.s32 rd, ra, rb;
 szext.wrap.u32 rd, 0xffffffff, 0; // Result is 0.
```

说明：
1. 符号扩展或零扩展从a扩展N个Bit位，其中N在操作数b中指定。结果值存储在d中
2. 如果a是`s32`则默认为符号扩展，`u32`则默认为零扩展。b为`u32`
3. 如果N是0，那么`szext`的结果也是0，如果N>=32，那么`szext`的结果取决于`.mode`的选择
4. 如果选择`clamp`模式，输出直接为a
5. 如果选择`wrap`模式，则使用N的包装值进行计算(没太看懂，但是可能也用不上。。。)

注意事项：
1. 在`sm_70`以及往上的架构才支持
2. PTX 7.6版本引入该指令

#### 9.7.1.22.  Integer Arithmetic Instructions: bmsk
生成Bit段掩码（注意这里生成掩码是指激活bit位为1）
```
bmsk.mode.b32 d, a, b;
.mode = { .clamp, .wrap };

// example
 bmsk.clamp.b32 rd, ra, rb;
 bmsk.wrap.b32 rd, 1, 2; // Creates a bitmask of 0x00000006. 即 0b0110
```

说明：
1. 生成一个32-bit的Bit掩码，开始位置为a，设为1的bit段长度为b，结果存放在d中
2. 在以下两种情况下生成的掩码为0：
- a >= 32
- b == 0
3. 在`.clamp`模式下，b的取值在[0,32]，在`.wrap`模式下，b的取值在[0,31]

注意事项：
1. 在`sm_70`以及往上的架构才支持
2. PTX 7.6版本引入该指令

#### 9.7.1.23. Integer Arithmetic Instructions: dp4a
对32-bit中的4个byte进行dot-product
```
dp4a.atype.btype  d, a, b, c;
.atype = .btype = { .u32, .s32 };

// example
dp4a.u32.u32           d0, a0, b0, c0;
dp4a.u32.s32           d1, a1, b1, c1;
```

说明：
1. `a`和`b`是32-bit的输入
2. 如果`a`和`b`均为`u32`则`c`为`u32`，否则`c`为`s32`
3. 其中对`a`和`b`按字节提取的时候，需要进行sign-extend或者zero-extend之后进行计算

对应的c代码：
```
// d = dot(a, b) + c

d = c;
// Extract 4 bytes from a 32bit input and sign or zero extend
// based on input type.
Va = extractAndSignOrZeroExt_4(a, .atype);
Vb = extractAndSignOrZeroExt_4(b, .btype);

for (i = 0; i < 4; ++i) {
    d += Va[i] * Vb[i]; 
}
```

注意事项：
1. 在`sm_61`以及往上的架构才支持
2. PTX 5.0版本引入该指令

#### 9.7.1.24. Integer Arithmetic Instructions: dp2a
类似于`dp4a`指令，两个16-bit和和两个8-bit的乘累加操作
```
dp2a.mode.atype.btype  d, a, b, c;
.atype = .btype = { .u32, .s32 };
.mode = { .lo, .hi };

// example
dp2a.lo.u32.u32           d0, a0, b0, c0;
dp2a.hi.u32.s32           d1, a1, b1, c1;
```

说明：
直接看c代码逻辑比较好理解
```
d = c;
// Extract two 16-bit values from a 32-bit input and sign or zero extend
// based on input type.
Va = extractAndSignOrZeroExt_2(a, .atype); 

// Extract four 8-bit values from a 32-bit input and sign or zer extend
// based on input type.
Vb = extractAndSignOrZeroExt_4(b, .btype);

b_select = (.mode == .lo) ? 0 : 2;

for (i = 0; i < 2; ++i) {
    d += Va[i] * Vb[b_select + i];
}
```

注意事项：
1. 在`sm_61`以及往上的架构才支持
2. PTX 5.0版本引入该指令

### 9.7.2. Extended-Precision Integer Arithmetic Instructions
主要用于扩展精度的整型计算，主要可以支持：
`add.cc, addc`
`sub.cc, subc`
`mad.cc, madc`

#### 9.7.2.1. Extended-Precision Arithmetic Instructions: add.cc
`add.cc`指令的作用是对两个整数进行加法并保留出进位(carry-out)信息到条件码寄存器`CC.CF`中。

```
add.cc.type  d, a, b;
.type = { .u32, .s32, .u64, .s64 };

// example
@p  add.cc.u32   x1,y1,z1;   // extended-precision addition of
@p  addc.cc.u32  x2,y2,z2;   // two 128-bit values
@p  addc.cc.u32  x3,y3,z3;
@p  addc.u32     x4,y4,z4;
```

注意事项：
1. 32-bit `add.cc`在PTX 1.2中引入，所有架构都支持
2. 64-bit `add.cc`在PTX 4.3中引入，`sm_20`以上架构才支持
3. 没有四舍五入，也没有饱和截断，signed\unsigned行为相同。

#### 9.7.2.2. Extended-Precision Arithmetic Instructions: addc
`addc`指令的作用是带入进位(carry-in)的加法，该指令可生成可选的出进位(carry_out)。

```
addc{.cc}.type  d, a, b;
.type = { .u32, .s32, .u64, .s64 };

// 等价为
c = a + b + CC.CF

// example
@p  add.cc.u32   x1,y1,z1;   // extended-precision addition of
@p  addc.cc.u32  x2,y2,z2;   // two 128-bit values
@p  addc.cc.u32  x3,y3,z3;
@p  addc.u32     x4,y4,z4;
```

如果指令有`.cc`后缀，则默认的carry-out存储在`CC.CF`中


注意事项：
1. 与`add.cc`一致

#### 9.7.2.3. Extended-Precision Arithmetic Instructions: sub.cc
与`add.cc`同理，不再展开

#### 9.7.2.4. Extended-Precision Arithmetic Instructions: subc
与`addc`同理，不再展开

#### 9.7.2.5. Extended-Precision Arithmetic Instructions: mad.cc
该指令的作用在于计算前两者的乘积，再提取结果的high\low部与第三个元素进行加法运算保留carry-out。

```
mad{.hi,.lo}.cc.type  d, a, b, c;
.type = { .u32, .s32, .u64, .s64 };

// 等价为
t = a * b;
d = t<63..32> + c;    // for .hi variant
d = t<31..0> + c;     // for .lo variant

// example
@p  mad.lo.cc.u32 d,a,b,c;
    mad.lo.cc.u32 r,p,q,r;
```

同理，carry-out被存放在`CC.CF`中

注意事项：
1. 32-bit的指令在PTX 3.0中引入
2. 64-bit的指令在PTX 4.3中引入
3. `sm_20`以上架构可用

#### 9.7.2.6. Extended-Precision Arithmetic Instructions: madc
同理可知，该指令带入进位(carry-in)的加法，该指令可生成可选的出进位(carry_out)。

直接上例子:
```
// extended-precision multiply:  [r3,r2,r1,r0] = [r5,r4] * [r7,r6]
mul.lo.u32     r0,r4,r6;      // r0=(r4*r6).[31:0], no carry-out
mul.hi.u32     r1,r4,r6;      // r1=(r4*r6).[63:32], no carry-out
mad.lo.cc.u32  r1,r5,r6,r1;   // r1+=(r5*r6).[31:0], may carry-out
madc.hi.u32    r2,r5,r6,0;    // r2 =(r5*r6).[63:32]+carry-in,
                              // no carry-out
mad.lo.cc.u32   r1,r4,r7,r1;  // r1+=(r4*r7).[31:0], may carry-out
madc.hi.cc.u32  r2,r4,r7,r2;  // r2+=(r4*r7).[63:32]+carry-in,
                              // may carry-out
addc.u32        r3,0,0;       // r3 = carry-in, no carry-out
mad.lo.cc.u32   r2,r5,r7,r2;  // r2+=(r5*r7).[31:0], may carry-out
madc.hi.u32     r3,r5,r7,r3;  // r3+=(r5*r7).[63:32]+carry-in
```

### 9.7.3. Floating-Point Instructions
对于浮点指令支持的一些情况，先上如下一个表格：

![table26](../../all_in_one/7.8/images/table26.png)

#### 9.7.3.1. Floating Point Instructions: testp
该指令了用于测试浮点数的性质。

```
testp.op.type  p, a;  // result is .pred
.op   = { .finite, .infinite,
          .number, .notanumber,
          .normal, .subnormal };
.type = { .f32, .f64 };

// example
testp.notanumber.f32  isnan, f0;
testp.infinite.f64    p, X;
```

可选的参数：
1. `testp.finite`，当浮点数不为无穷数或Nan的时候返回true.
2. `testp.infinite`，当浮点数为正无穷或负无穷的时候返回true.
3. `testp.number`，当浮点数不为Nan的时候返回true.
4. `testp.notanumber`，为Nan则返回true.
5. `testp.normal`，规格化浮点数(IEEE-745)不为无穷数也不为Nan时返回true.
6. `testp.subnormal`，为非规格化浮点数且非无穷数非Nan时返回true.
7. 注意`0.0f`为特殊情况，+0.0f与-0.0f均为normal number.

注意事项：
1. 该指令在PTX 2.0引入
2. `sm_20`以上架构才支持

#### 9.7.3.2. Floating Point Instructions: copysign
顾名思义，拷贝符号位

```
// 将a的符号位拷贝到b,返回结果d
copysign.type  d, a, b;
.type = { .f32, .f64 };

// example
    copysign.f32  x, y, z;
    copysign.f64  A, B, C;
```

注意事项：
1. 同上

#### 9.7.3.3. Floating Point Instructions: add
浮点数相加指令。

```
add{.rnd}{.ftz}{.sat}.f32  d, a, b;
add{.rnd}.f64              d, a, b;

.rnd = { .rn, .rz, .rm, .rp };

// example
@p  add.rz.ftz.f32  f1,f2,f3;
```

存在如下四种rounding mode：
1. `.rn`小数部分的最低有效位(LSB，the least significant bit)舍入到最近的偶数(nearest even)
2. `.rz`小数部分的最低有效位向0舍入
3. `.rm`小数部分最低有效位向负无穷舍入
4. `.rp`小数部分最低有效位向正无穷舍入

默认的舍入模式是`.rn`，注意当显式设置rounding mode的时候，编译器会保守的进行优化，而使用默认rounding mode的时候，编译器会进行相对激进的优化。
比如，当`add` `mul`指令没有使用显式rounding mode的时候，可能会被优化为融合的mad乘加指令。

过小的浮点数：
1. 在sm_20+的架构上，默认过小的浮点数是支持的
2. 对应的`add.ftz.f32`则会将过小的浮点数刷新为保持符号的0
3. 在sm_1x的架构上，`add.fp64`支持过小的浮点数，`add.f32`则直接刷新为保持符号的0.

截断模式：
`add.sat.f32`会将结果截断在[0.0f, 1.0f]之间。且`NaN`的结果会被刷新为+0.0f.

注意事项：
1. `add.f32`所有架构都支持
2. `add.f64`在sm_13架构上才支持
3. `.rn` `.rz`所有架构都支持
4. `.rm` `.rp`对f64需要sm_13+，对f32需要sm_20+

#### 9.7.3.4. Floating Point Instructions: sub
浮点相减指令。

```
sub{.rnd}{.ftz}{.sat}.f32  d, a, b;
sub{.rnd}.f64              d, a, b;

.rnd = { .rn, .rz, .rm, .rp };

// example
sub.f32 c,a,b;
sub.rn.ftz.f32  f1,f2,f3;
```

模型与注意事项同float add

#### 9.7.3.5. Floating Point Instructions: mul
浮现相乘指令。

```
mul{.rnd}{.ftz}{.sat}.f32  d, a, b;
mul{.rnd}.f64              d, a, b;

.rnd = { .rn, .rz, .rm, .rp };

// example
mul.ftz.f32 circumf,radius,pi  // a single-precision multiply
```

模式和注意事项同上

#### 9.7.3.6. Floating Point Instructions: fma
融合的浮点乘加指令。

该融合指令不存在精度的损失，也可以理解为，中间的乘加操作没做优化，等价于add + mul。

```
fma.rnd{.ftz}{.sat}.f32  d, a, b, c;
fma.rnd.f64              d, a, b, c;

.rnd = { .rn, .rz, .rm, .rp };

// example
    fma.rn.ftz.f32  w,x,y,z;
@p  fma.rn.f64      d,a,b,c;
```

`fma.f32` `fma.f64`都是在无穷精度上做a + b = c，然后在无穷精度上做 c * d = e，最后在使用`.rnd`舍入模式将无穷数舍入到对应的浮点数。
NOTE: `fma.f64`和`mad.f64`是等价的。

模式：
1. 各种模式和前面一样，不同的地方在于，没有默认的rounding mode

注意事项：
1. f64需要 PTX 1.4+，sm_20+
2. f32需要 PTX 2.0+，sm_13+

#### 9.7.3.7. Floating Point Instructions: mad
融合的浮点乘加指令。


```
mad{.ftz}{.sat}.f32      d, a, b, c;    // .target sm_1x
mad.rnd{.ftz}{.sat}.f32  d, a, b, c;    // .target sm_20
mad.rnd.f64              d, a, b, c;    // .target sm_13 and higher

.rnd = { .rn, .rz, .rm, .rp };

// example
@p  mad.f32  d,a,b,c
```

模式：
1. 在`sm_20+`的架构上fp32\64都是在无穷精度上做a + b = c
2. 在`sm_1x`架构上f32会按照double精度进行中间计算，尾数截断为23bit，保留指数位。`mad.f32`指令与分开的乘加指令结果相同，在JIT编译sm2.0设备的时候，该指令会被融合为一条乘加指令，精度上和分开的两条指令有一丢丢差别。
3. 在`sm_1x`架构上fp64同样以double进度进行中间计算，但是没有单条指令的优化。
4. 各种模式和前面一样，不同的地方在于，没有默认的rounding mode.

注意事项：
1. `mad.f32`指令使用与全架构
2. `mad.f64`指令需要`sm_13+`

#### 9.7.3.8. Floating Point Instructions: div
浮点除法指令。

```
div.approx{.ftz}.f32  d, a, b;  // fast, approximate divide
div.full{.ftz}.f32    d, a, b;  // full-range approximate divide
div.rnd{.ftz}.f32     d, a, b;  // IEEE 754 compliant rounding
div.rnd.f64           d, a, b;  // IEEE 754 compliant rounding

.rnd = { .rn, .rz, .rm, .rp };

// example
div.approx.ftz.f32  diam,circum,3.14159;
div.full.ftz.f32    x, y, z;
div.rn.f64          xd, yd, zd;  
```

模式：
1. 各种模式和前面一样，不同的地方在于，没有默认的rounding mode.

参数解释:
1. `div.approx.f32`是一种快速的近似除法实现，按照`d = a * (1/b)`来实现，max ulp = 2.
2. `div.full.f32`是一种快速的全范围近似除法实现，这个相比approx的精度更高一些，但是与数学计算还是有精度损失，max ulp = 2/

注意事项：
1. 从PTX 1.4开始，需要显式设置`.approx`、`.full`、`.ftz`
2. 在PTX 1.0 ~ 1.3，默认模式`div.approx.ftz.f32`和`div.rn.f64`
3. `div.approx.f32`和`div.full.f32`是全架构支持

#### 9.7.3.9. Floating Point Instructions: abs
浮点取绝对值。

```
abs{.ftz}.f32  d, a;
abs.f64        d, a;

// example
abs.ftz.f32  x,f0;
```

注意事项同上，不多赘述。

#### 9.7.3.10. Floating Point Instructions: neg
取相反数。

```
neg{.ftz}.f32  d, a;
neg.f64        d, a;

// example
neg.ftz.f32  x,f0;
```

注意事项同上，不多赘述。

#### 9.7.3.11. Floating Point Instructions: min
取两个浮点数中的较小数。

```
min{.ftz}{.NaN}{.xorsign.abs}.f32  d, a, b;
min.f64                            d, a, b;

// example
@p  min.ftz.f32  z,z,x;
    min.f64      a,b,c;
    // fp32 min with .NaN
    min.NaN.f32  f0,f1,f2;
    // fp32 min with .xorsign.abs 
    min.xorsign.abs.f32 Rd, Ra, Rb;
```

描述：
1. 当`.NaN`被使用，则当任一输入是NaN的时候，结果返回NaN
2. 当`.abs`被使用，输出为两个输入绝对值相比较的结果
3. 当`.xorsign`被使用，输出的符号位是两个输入的符号位会尽心XOR异或操作后的结果
4. `.abs`和`.xorsign`必须一起使用

注意事项：
1. `min.NaN`在PTX 7.0被引入,需要`sm_80+`
2. `min.xorsign.abs`在PTX 7.2被引入，需要`sm_86+`

#### 9.7.3.12. Floating Point Instructions: max
取两个浮点数中的较大数。

```
max{.ftz}{.NaN}{.xorsign.abs}.f32  d, a, b;
max.f64                            d, a, b;

// example
max.ftz.f32  f0,f1,f2;
max.f64      a,b,c;
// fp32 max with .NaN
max.NaN.f32  f0,f1,f2;
// fp32 max with .xorsign.abs
max.xorsign.abs.f32 Rd, Ra, Rb;
```

和`min`指令的参数和注意事项相同，不多赘述

#### 9.7.3.13. Floating Point Instructions: rcp
取浮点数的倒数。

```
rcp.approx{.ftz}.f32  d, a;  // fast, approximate reciprocal
rcp.rnd{.ftz}.f32     d, a;  // IEEE 754 compliant rounding
rcp.rnd.f64           d, a;  // IEEE 754 compliant rounding

.rnd = { .rn, .rz, .rm, .rp };

// example
rcp.approx.ftz.f32  ri,r;
rcp.rn.ftz.f32      xi,x;
rcp.rn.f64          xi,x;
```

看作除法，和`div`的要求是基本一致的，不多赘述

#### 9.7.3.14. Floating Point Instructions: rcp.approx.ftz.f64
计算浮点倒数的快速粗略近似值。

```
rcp.approx.ftz.f64  d, a;

// example
rcp.ftz.f64  xi,x;
```

#### 9.7.3.15. Floating Point Instructions: sqrt
浮点数平方根。

```
sqrt.approx{.ftz}.f32  d, a; // fast, approximate square root
sqrt.rnd{.ftz}.f32     d, a; // IEEE 754 compliant rounding
sqrt.rnd.f64           d, a; // IEEE 754 compliant rounding

.rnd = { .rn, .rz, .rm, .rp };

// example
sqrt.approx.ftz.f32  r,x;
sqrt.rn.ftz.f32      r,x;
sqrt.rn.f64          r,x;
```

#### 9.7.3.16. Floating Point Instructions: rsqrt
浮点数平方根的倒数。

```
rsqrt.approx{.ftz}.f32  d, a;
rsqrt.approx.f64        d, a;

// example
rsqrt.approx.ftz.f32  isr, x;
rsqrt.approx.f64      ISR, X;
```

#### 9.7.3.17. Floating Point Instructions: rsqrt.approx.ftz.f64
f64的平方根倒数，没啥多说的，真的需要再来补充

#### 9.7.3.18. Floating Point Instructions: sin
浮点正弦函数。

```
sin.approx{.ftz}.f32  d, a;

// example
sin.approx.ftz.f32  sa, a;
```

#### 9.7.3.19. Floating Point Instructions: cos
浮点余弦函数。

```
cos.approx{.ftz}.f32  d, a;

// example
cos.approx.ftz.f32  ca, a;
```

#### 9.7.3.20. Floating Point Instructions: lg2
以2为底的浮点对数。

```
lg2.approx{.ftz}.f32  d, a;

// example
lg2.approx.ftz.f32  la, a;
```

#### 9.7.3.21. Floating Point Instructions: ex2
以2为底的浮点指数。

```
ex2.approx{.ftz}.f32  d, a;

// example
ex2.approx.ftz.f32  xa, a;
```
输入、输出都为浮点，这个好，在CUDA built-in里面的pow函数，好像是只支持正整数

#### 9.7.3.22. Floating Point Instructions: tanh
浮点双曲正切

```
tanh.approx.f32 d, a;

// example
tanh.approx.f32 sa, a;
```

### 9.7.4. Half Precision Floating-Point Instructions
半精度浮点指令可以操作`.f16`和`.f16x2`的寄存器。

#### 9.7.4.1. Half Precision Floating Point Instructions: add
半精度加法。

```
add{.rnd}{.ftz}{.sat}.f16   d, a, b;
add{.rnd}{.ftz}{.sat}.f16x2 d, a, b;

add{.rnd}.bf16   d, a, b;
add{.rnd}.bf16x2 d, a, b;

.rnd = { .rn };

// example
// scalar f16 additions
add.f16        d0, a0, b0;
add.rn.f16     d1, a1, b1;
add.bf16       bd0, ba0, bb0;
add.rn.bf16    bd1, ba1, bb1;
     
// SIMD f16 addition
cvt.rn.f16.f32 h0, f0;
cvt.rn.f16.f32 h1, f1;
cvt.rn.f16.f32 h2, f2;
cvt.rn.f16.f32 h3, f3;
mov.b32  p1, {h0, h1};   // pack two f16 to 32bit f16x2
mov.b32  p2, {h2, h3};   // pack two f16 to 32bit f16x2
add.f16x2  p3, p1, p2;   // SIMD f16x2 addition

// SIMD bf16 addition
cvt.rn.bf16x2.f32 p4, f4, f5; // Convert two f32 into packed bf16x2 
cvt.rn.bf16x2.f32 p5, f6, f7; // Convert two f32 into packed bf16x2
add.bf16x2  p6, p4, p5;       // SIMD bf16x2 addition

// SIMD fp16 addition
ld.global.b32   f0, [addr];     // load 32 bit which hold packed f16x2
ld.global.b32   f1, [addr + 4]; // load 32 bit which hold packed f16x2
add.f16x2       f2, f0, f1;     // SIMD f16x2 addition

ld.global.b32   f3, [addr + 8];  // load 32 bit which hold packed bf16x2
ld.global.b32   f4, [addr + 12]; // load 32 bit which hold packed bf16x2
add.bf16x2      f5, f3, f4;      // SIMD bf16x2 addition 
```

上述的示例已经说的比较清楚了，`.f16x2`和`.bf16x2`实际上就是一种SIMD的操作。

注意事项：
1. 半精度加法在PTX 4.2被引入
2. `add{.rnd}.bf16`和`add{.rnd}.bf16x2`在PTX 7.8被引入
3. 半精度指令要求`sm_53`以上的架构
4. `add{.rnd}.bf16`和`add{.rnd}.bf16x2`要求`sm_90`以上的架构

#### 9.7.4.2. Half Precision Floating Point Instructions: sub
半精度减法。

```
sub{.rnd}{.ftz}{.sat}.f16   d, a, b;
sub{.rnd}{.ftz}{.sat}.f16x2 d, a, b;

sub{.rnd}.bf16   d, a, b;
sub{.rnd}.bf16x2 d, a, b;

.rnd = { .rn };

// example
// scalar f16 subtractions
sub.f16        d0, a0, b0;
sub.rn.f16     d1, a1, b1;
sub.bf16       bd0, ba0, bb0;     
sub.rn.bf16    bd1, ba1, bb1;
     
// SIMD f16 subtraction
cvt.rn.f16.f32 h0, f0;
cvt.rn.f16.f32 h1, f1;
cvt.rn.f16.f32 h2, f2;
cvt.rn.f16.f32 h3, f3;
mov.b32  p1, {h0, h1};   // pack two f16 to 32bit f16x2
mov.b32  p2, {h2, h3};   // pack two f16 to 32bit f16x2
sub.f16x2  p3, p1, p2;   // SIMD f16x2 subtraction

// SIMD bf16 subtraction
cvt.rn.bf16x2.f32 p4, f4, f5; // Convert two f32 into packed bf16x2 
cvt.rn.bf16x2.f32 p5, f6, f7; // Convert two f32 into packed bf16x2
sub.bf16x2  p6, p4, p5;       // SIMD bf16x2 subtraction
     
// SIMD fp16 subtraction
ld.global.b32   f0, [addr];     // load 32 bit which hold packed f16x2
ld.global.b32   f1, [addr + 4]; // load 32 bit which hold packed f16x2
sub.f16x2       f2, f0, f1;     // SIMD f16x2 subtraction

// SIMD bf16 subtraction
ld.global.b32   f3, [addr + 8];  // load 32 bit which hold packed bf16x2
ld.global.b32   f4, [addr + 12]; // load 32 bit which hold packed bf16x2
sub.bf16x2      f5, f3, f4;      // SIMD bf16x2 subtraction
```

注意事项同上，不多赘述。

#### 9.7.4.3. Half Precision Floating Point Instructions: mul
半精度乘法。

```
mul{.rnd}{.ftz}{.sat}.f16   d, a, b;
mul{.rnd}{.ftz}{.sat}.f16x2 d, a, b;

mul{.rnd}.bf16   d, a, b;
mul{.rnd}.bf16x2 d, a, b;

.rnd = { .rn };

// example
同上
```

#### 9.7.4.4. Half Precision Floating Point Instructions: fma
半精度乘加。

```
fma.rnd{.ftz}{.sat}.f16     d, a, b, c;
fma.rnd{.ftz}{.sat}.f16x2   d, a, b, c;
fma.rnd{.ftz}.relu.f16      d, a, b, c;
fma.rnd{.ftz}.relu.f16x2    d, a, b, c;
fma.rnd{.relu}.bf16         d, a, b, c;
fma.rnd{.relu}.bf16x2       d, a, b, c;

.rnd = { .rn };

// example
// scalar f16 fused multiply-add
fma.rn.f16         d0, a0, b0, c0;
fma.rn.f16         d1, a1, b1, c1;
fma.rn.relu.f16    d1, a1, b1, c1;

// scalar bf16 fused multiply-add
fma.rn.bf16        d1, a1, b1, c1;
fma.rn.relu.bf16   d1, a1, b1, c1;
     
// SIMD f16 fused multiply-add
cvt.rn.f16.f32 h0, f0;
cvt.rn.f16.f32 h1, f1;
cvt.rn.f16.f32 h2, f2;
cvt.rn.f16.f32 h3, f3;
mov.b32  p1, {h0, h1}; // pack two f16 to 32bit f16x2
mov.b32  p2, {h2, h3}; // pack two f16 to 32bit f16x2
fma.rn.f16x2  p3, p1, p2, p2;   // SIMD f16x2 fused multiply-add
fma.rn.relu.f16x2  p3, p1, p2, p2; // SIMD f16x2 fused multiply-add with relu saturation mode
// SIMD fp16 fused multiply-add
ld.global.b32   f0, [addr];     // load 32 bit which hold packed f16x2
ld.global.b32   f1, [addr + 4]; // load 32 bit which hold packed f16x2
fma.rn.f16x2    f2, f0, f1, f1; // SIMD f16x2 fused multiply-add
     
// SIMD bf16 fused multiply-add
fma.rn.bf16x2       f2, f0, f1, f1; // SIMD bf16x2 fused multiply-add
fma.rn.relu.bf16x2  f2, f0, f1, f1; // SIMD bf16x2 fused multiply-add with relu saturation mode
```

注意模式上多了个`relu`，这个在深度学习中是很常见的激活函数，即：d = max(a*b+c, 0.0f);


#### 9.7.4.5. Half Precision Floating Point Instructions: neg
半精度浮点相反数。

```
neg{.ftz}.f16    d, a;
neg{.ftz}.f16x2  d, a;
neg.bf16         d, a;
neg.bf16x2       d, a;

// example
neg.ftz.f16  x,f0;
neg.bf16     x,b0;
neg.bf16x2   x1,b1;
```

#### 9.7.4.6. Half Precision Floating Point Instructions: abs
半精度浮点绝对值。

```
abs{.ftz}.f16    d, a;
abs{.ftz}.f16x2  d, a; 
abs.bf16         d, a;
abs.bf16x2       d, a;

// example
abs.ftz.f16  x,f0;
abs.bf16     x,b0;
abs.bf16x2   x1,b1;
```


#### 9.7.4.7. Half Precision Floating Point Instructions: min
两个半精度取较小值。

```
min{.ftz}{.NaN}{.xorsign.abs}.f16      d, a, b;
min{.ftz}{.NaN}{.xorsign.abs}.f16x2    d, a, b;
min{.NaN}{.xorsign.abs}.bf16           d, a, b;
min{.NaN}{.xorsign.abs}.bf16x2         d, a, b;

// example
min.ftz.f16       h0,h1,h2;
min.f16x2         b0,b1,b2;
// SIMD fp16 min with .NaN
min.NaN.f16x2     b0,b1,b2;
min.bf16          h0, h1, h2;
// SIMD bf16 min with NaN
min.NaN.bf16x2    b0, b1, b2;
// scalar bf16 min with xorsign.abs
min.xorsign.abs.bf16 Rd, Ra, Rb
```

#### 9.7.4.8. Half Precision Floating Point Instructions: max
两个半精度取较大值。

```
max{.ftz}{.NaN}{.xorsign.abs}.f16      d, a, b;
max{.ftz}{.NaN}{.xorsign.abs}.f16x2    d, a, b;
max{.NaN}{.xorsign.abs}.bf16           d, a, b;
max{.NaN}{.xorsign.abs}.bf16x2         d, a, b;

// example
max.ftz.f16       h0,h1,h2;
max.f16x2         b0,b1,b2;
// SIMD fp16 max with NaN
max.NaN.f16x2     b0,b1,b2;
// scalar f16 max with xorsign.abs
max.xorsign.abs.f16 Rd, Ra, Rb;
max.bf16          h0, h1, h2;
// scalar bf16 max and NaN
max.NaN.bf16x2    b0, b1, b2;
// SIMD bf16 max with xorsign.abs
max.xorsign.abs.bf16x2 Rd, Ra, Rb;
```

#### 9.7.4.9. Half Precision Floating Point Instructions: tanh
半精度双曲正切。

```
tanh.approx.type d, a;

.type = {.f16, .f16x2, .bf16, .bf16x2}

// example
tanh.approx.f16    h1, h0;
tanh.approx.f16x2  hd1, hd0;
tanh.approx.bf16   b1, b0;
tanh.approx.bf16x2 hb1, hb0;
```

#### 9.7.4.10. Half Precision Floating Point Instructions: ex2
以2为底的半精度指数。

```
ex2.approx.atype     d, a;
ex2.approx.ftz.btype d, a;

.atype = { .f16,  .f16x2}
.btype = { .bf16, .bf16x2}

// example
ex2.approx.f16         h1, h0;
ex2.approx.f16x2       hd1, hd0;
ex2.approx.ftz.bf16    b1, b2;
ex2.approx.ftz.bf16x2  hb1, hb2;
```

### 9.7.5. Comparison and Selection Instructions
包含`set`\`setp`\`selp`\`slct`四条指令

#### 9.7.5.1. Comparison and Selection Instructions: set
通过比较两个源操作数的关系，返回一个bool值，或者进一步将这个bool值进一步用于bool操作得到最终结果

```
set.CmpOp{.ftz}.dtype.stype         d, a, b;
set.CmpOp.BoolOp{.ftz}.dtype.stype  d, a, b, {!}c;

.CmpOp  = { eq, ne, lt, le, gt, ge, lo, ls, hi, hs,
            equ, neu, ltu, leu, gtu, geu, num, nan };
.BoolOp = { and, or, xor };
.dtype  = { .u32, .s32, .f32 };
.stype  = { .b16, .b32, .b64,
            .u16, .u32, .u64,
            .s16, .s32, .s64,
                  .f32, .f64 };

// example
@p  set.lt.and.f32.s32  d,a,b,r; //d对应f32，a\b对应s.32，r对应@p也就是.pred类型
    set.eq.u32.u32      d,i,n;

// 对应的c逻辑示例
t = (a CmpOp b) ? 1 : 0;
if (isFloat(dtype))
    d = BoolOp(t, c) ? 1.0f : 0x00000000;
else
    d = BoolOp(t, c) ? 0xffffffff : 0x00000000;
// 当返回值为整形类型时，通过bool操作返回的true使用的时0xffffffff而不是0x01
```

注意事项：
1. `num`CmpOp用于检测两个数是否都是有效值(非Nan)
2. `nan`CmpOp用于检测两个数是否**非全为有效值**

#### 9.7.5.2. Comparison and Selection Instructions: setp
和`set`指令类似，但该指令可以存在两个目标操作数

```
setp.CmpOp{.ftz}.type         p[|q], a, b;
setp.CmpOp.BoolOp{.ftz}.type  p[|q], a, b, {!}c;

.CmpOp  = { eq, ne, lt, le, gt, ge, lo, ls, hi, hs,
            equ, neu, ltu, leu, gtu, geu, num, nan };
.BoolOp = { and, or, xor };
.type   = { .b16, .b32, .b64,
            .u16, .u32, .u64,
            .s16, .s32, .s64,
                  .f32, .f64 };

// example
    setp.lt.and.s32  p|q,a,b,r;
@q  setp.eq.u32      p,i,n;

// c语言示例
t = (a CmpOp b) ? 1 : 0;
p = BoolOp(t, c);
q = BoolOp(!t, c);
```

#### 9.7.5.3. Comparison and Selection Instructions: selp
选择操作，与三元操作符?:同理

```
selp.type d, a, b, c;

.type = { .b16, .b32, .b64,
          .u16, .u32, .u64,
          .s16, .s32, .s64,
                .f32, .f64 };

// example
    selp.s32  r0,r,g,p;  //条件应该就是p本身？
@q  selp.f32  f0,t,x,xp; //条件应该是xp == q？

// c语言示例
d = (c == 1) ? a : b;
```

#### 9.7.5.4. Comparison and Selection Instructions: slct
基于第三个操作数的符号进行选择

```
slct.dtype.s32        d, a, b, c; // dtype是a\b\d的数据类型， s32\f32是c的数据类型
slct{.ftz}.dtype.f32  d, a, b, c;

.dtype = { .b16, .b32, .b64,
           .u16, .u32, .u64,
           .s16, .s32, .s64,
                 .f32, .f64 };

// example
slct.u32.s32  x, y, z, val;
slct.ftz.u64.f32  A, B, C, fval;

// c语言示例
d = (c >= 0) ? a : b;
```

### 9.7.6. Half Precision Comparison Instructions
只有`set`和`setp`两条指令支持

#### 9.7.6.1. Half Precision Comparison Instructions: set
指令的用法和上文提到的`set`指令是大同小异的，区别的地方是half有对应的f16\bf16\f16x2的不同类型

```
set.CmpOp{.ftz}.f16.stype            d, a, b;
set.CmpOp.BoolOp{.ftz}.f16.stype     d, a, b, {!}c;

set.CmpOp.bf16.stype                 d, a, b;
set.CmpOp.BoolOp.bf16.stype          d, a, b, {!}c;

set.CmpOp{.ftz}.dtype.f16            d, a, b;
set.CmpOp.BoolOp{.ftz}.dtype.f16     d, a, b, {!}c;
.dtype  = { .u16, .s16, .u32, .s32}

set.CmpOp.dtype.bf16                 d, a, b;
set.CmpOp.BoolOp.dtype.bf16          d, a, b, {!}c;
.dtype  = { .u16, .s16, .u32, .s32}

set.CmpOp{.ftz}.dtype.f16x2          d, a, b;
set.CmpOp.BoolOp{.ftz}.dtype.f16x2   d, a, b, {!}c;
.dtype  = { .f16x2, .u32, .s32}

set.CmpOp.dtype.bf16x2               d, a, b;
set.CmpOp.BoolOp.dtype.bf16x2        d, a, b, {!}c;
.dtype  = { .bf16x2, .u32, .s32}

.CmpOp  = { eq, ne, lt, le, gt, ge,
            equ, neu, ltu, leu, gtu, geu, num, nan };
.BoolOp = { and, or, xor };
.stype  = { .b16, .b32, .b64,
            .u16, .u32, .u64,
            .s16, .s32, .s64,
            .f16, .f32, .f64};

// example
set.lt.and.f16.f16  d,a,b,r;
set.eq.f16x2.f16x2  d,i,n;
set.eq.u32.f16x2    d,i,n;
set.lt.and.u16.f16  d,a,b,r;
set.ltu.or.bf16.f16    d,u,v,s;
set.equ.bf16x2.bf16x2  d,j,m;
set.geu.s32.bf16x2     d,j,m;
set.num.xor.s32.bf16   d,u,v,s;

// c语言示例
// 主要就是f16x2需要做unpack-->cmp-->pack的操作
if (stype == .f16x2 || stype == .bf16x2) {
    fA[0] = a[0:15];
    fA[1] = a[16:31];
    fB[0] = b[0:15];
    fB[1] = b[16:31];
    t[0]   = (fA[0] CmpOp fB[0]) ? 1 : 0;
    t[1]   = (fA[1] CmpOp fB[1]) ? 1 : 0;
    if (dtype == .f16x2 || stype == .bf16x2) {
        for (i = 0; i < 2; i++) {
            d[i] = BoolOp(t[i], c) ? 1.0 : 0.0;
        }
    } else {
        for (i = 0; i < 2; i++) {
            d[i] = BoolOp(t[i], c) ? 0xffff : 0;
        }
    }
} else if (dtype == .f16 || stype == .bf16) {
    t = (a CmpOp b) ? 1 : 0;
    d = BoolOp(t, c) ? 1.0 : 0.0;
} else  { // Integer destination type
    trueVal = (isU16(dtype) || isS16(dtype)) ?  0xffff : 0xffffffff;
    t = (a CmpOp b) ? 1 : 0;
    d = BoolOp(t, c) ? trueVal : 0;
}
```

注意事项：
1. 该指令再PTX 4.2版本才引入，目标架构要求`sm_53`往上
2. `set.{u16,u32,s16,s32}.f16`和`set.{u32,s32}.f16x2`在PTX 6.5版本引入
3. `set.{u16, u32, s16, s32}.bf16`, `set.{u32, s32, bf16x2}.bf16x2`, `set.bf16.{s16,u16,f16,b16,s32,u32,f32,b32,s64,u64,f64,b64}`在PTX 7.8才引入，目标架构需要`sm_90`往上，最新的feature了

#### 9.7.6.2. Half Precision Comparison Instructions: setp
同样与之前的类似，只不过多了更多的数据类型

```
setp.CmpOp{.ftz}.f16           p, a, b;
setp.CmpOp.BoolOp{.ftz}.f16    p, a, b, {!}c;

setp.CmpOp{.ftz}.f16x2         p|q, a, b;
setp.CmpOp.BoolOp{.ftz}.f16x2  p|q, a, b, {!}c;

setp.CmpOp.bf16                p, a, b;
setp.CmpOp.BoolOp.bf16         p, a, b, {!}c;

setp.CmpOp.bf16x2              p|q, a, b;
setp.CmpOp.BoolOp.bf16x2       p|q, a, b, {!}c;

.CmpOp  = { eq, ne, lt, le, gt, ge,
            equ, neu, ltu, leu, gtu, geu, num, nan };
.BoolOp = { and, or, xor };

// example
setp.lt.and.f16x2  p|q,a,b,r;
@q  setp.eq.f16    p,i,n;

setp.gt.or.bf16x2  u|v,c,d,s;
@q  setp.eq.bf16   u,j,m;

// c语言示例
if (type == .f16 || type == .bf16) {
     t = (a CmpOp b) ? 1 : 0;
     p = BoolOp(t, c);
} else if (type == .f16x2 || type == .bf16x2) {
    fA[0] = a[0:15];
    fA[1] = a[16:31];
    fB[0] = b[0:15];
    fB[1] = b[16:31];
    t[0] = (fA[0] CmpOp fB[0]) ? 1 : 0;
    t[1] = (fA[1] CmpOp fB[1]) ? 1 : 0;
    p = BoolOp(t[0], c);
    q = BoolOp(t[1], c);
}
```

注意事项：
1. `setp.{bf16/bf16x2}`在PTX 7.8引入，目标设备`sm_90`往上

### 9.7.7 Logic and Shift Instructions
逻辑和移位指令，没有数据类型的区分。

#### 9.7.7.1. Logic and Shift Instructions: and
位与指令，同：&

```
and.type d, a, b;
.type = { .pred, .b16, .b32, .b64 };

// 等效C代码
d = a & b;

// example
and.b32  x,q,r;    
and.b32  sign,fpvalue,0x80000000;
```

注意事项：
1. 支持包含predicate register的所有数据类型
2. 所有架构均支持
3. PTX 1.0被引入

#### 9.7.7.2. Logic and Shift Instructions: or
位或指令，同：|

```
or.type d, a, b;
.type = { .pred, .b16, .b32, .b64 };

// 等效C代码
d = a | b;

// example
or.b32  mask mask,0x00010001
or.pred  p,q,r;
```

注意事项：
同上

#### 9.7.7.3. Logic and Shift Instructions: xor
位异或，同：^

```
xor.type d, a, b;
.type = { .pred, .b16, .b32, .b64 };

// 等效C代码
d = a ^ b;

// example
xor.b32  d,q,r;
xor.b16  d,x,0x0001;
```

注意事项：
同上

#### 9.7.7.4. Logic and Shift Instructions: not
位取反，同:!

```
not.type d, a;
.type = { .pred, .b16, .b32, .b64 };

// 等效C代码
d = ~a;

// example
not.b32  mask,mask;
not.pred  p,q;
```

注意事项：
同上

#### 9.7.7.5. Logic and Shift Instructions: cnot
C\C++风格中的取反，主要用于生成0、1布尔值来判断非空

```
cnot.type d, a;
.type = { .b16, .b32, .b64 };

// 等效C代码
d = (a==0) ? 1 : 0; 

// example
cnot.b32 d,a;
```

注意事项：
同上

#### 9.7.7.6. Logic and Shift Instructions: lop3
对三个输入进行任意逻辑运算

```
lop3.b32 d, a, b, c, immLut;

// 等效C代码
ta = 0xF0; // predefined constant
tb = 0xCC; // predefined constant
tc = 0xAA; // predefined constant
    
immLut = F(ta, tb, tc);

If F = (a & b & c);
immLut = 0xF0 & 0xCC & 0xAA = 0x80

If F = (a | b | c);
immLut = 0xF0 | 0xCC | 0xAA = 0xFE

If F = (a & b & ~c);
immLut = 0xF0 & 0xCC & (~0xAA) = 0x40

If F = ((a & b | c) ^ a);
immLut = (0xF0 & 0xCC | 0xAA) ^ 0xF0 = 0x1A

// example
lop3.b32  d, a, b, c, 0x40;
```

这里immLut是一个经过查找表之后的结果，ta\tb\tc是一个常数，
将ta\tb\tc三个数进行你所需要的组合位操作而得出的结果便是immLut的值。

注意事项：
1. 需要`sm_50`以上架构
2. 在PTX 4.3中引入

#### 9.7.7.7. Logic and Shift Instructions: shf
直译过来是漏斗移位，我理解实际就是旋转移位，即左移抹掉的高位往低位顺补，右移抹掉的低位往高位顺补

```
shf.l.mode.b32  d, a, b, c;  // left shift
shf.r.mode.b32  d, a, b, c;  // right shift
.mode = { .clamp, .wrap };

// 等效C代码
u32  n = (.mode == .clamp) ? min(c, 32) : c & 0x1f;
switch (shf.dir) {  // shift concatenation of [b, a]
    case shf.l:     // extract 32 msbs
           u32  d = (b << n)      | (a >> (32-n));
    case shf.r:     // extract 32 lsbs
           u32  d = (b << (32-n)) | (a >> n);
}

// example
shf.l.clamp.b32  r3,r1,r0,16;

// 128-bit left shift; n < 32
// [r7,r6,r5,r4] = [r3,r2,r1,r0] << n
shf.l.clamp.b32  r7,r2,r3,n;
shf.l.clamp.b32  r6,r1,r2,n;
shf.l.clamp.b32  r5,r0,r1,n;
shl.b32          r4,r0,n;

// 128-bit right shift, arithmetic; n < 32
// [r7,r6,r5,r4] = [r3,r2,r1,r0] >> n
shf.r.clamp.b32  r4,r0,r1,n;
shf.r.clamp.b32  r5,r1,r2,n;
shf.r.clamp.b32  r6,r2,r3,n;
shr.s32          r7,r3,n;     // result is sign-extended

shf.r.clamp.b32  r1,r0,r0,n;  // rotate right by n; n < 32
shf.l.clamp.b32  r1,r0,r0,n;  // rotate left by n; n < 32

// extract 32-bits from [r1,r0] starting at position n < 32
shf.r.clamp.b32  r0,r0,r1,n;
```

上面个的例子已经说的比较明白了

注意事项：
1. 需要`sm_32`或更高的架构
2. PTX 3.1b被引入

#### 9.7.7.8. Logic and Shift Instructions: shl
左移，在右边补零

```
shl.type d, a, b;
.type = { .b16, .b32, .b64 };

// 等效C代码
d = a << b;

// example
shl.b32  q,a,2;
```

指令中，b必须是一个和32-bit的数，或者是立即数，并且移位N个bit位如果超过寄存器的位宽，则自动clamp到对应位宽

注意事项：
同9.7.7.1

#### 9.7.7.9. Logic and Shift Instructions: shr
右移，包含算数右移和逻辑右移

```
shr.type d, a, b;
.type = { .b16, .b32, .b64,
          .u16, .u32, .u64,
          .s16, .s32, .s64 };

// 等效C代码
d = a >> b;

// example
shr.u16  c,a,2;
shr.s32  i,i,1;
shr.b16  k,i,j;
```

有符号类型会在左边补符号位，无符号类型会在左边补0， b依然需要32-bit数，与指令类型无关，bit-size类型处理也是补0

注意事项：
同上

### 9.7.8. Data Movement and Conversion Instructions
**接下来到了很重要的一章，关于数据转换和读写的指令，这个不单单操作寄存器了，相对更负责且可玩性更广。
I\Od的优化也是HPC中很重要的一环，所以这章应该是划重点的章节。**

#### 9.7.8.1. Cache Operators
缓存的读写操作仅被视为性能提示，并不会改变内存一致性。

从`sm_20`及以上，缓存操作具有如下的定义和行为

缓存读取指令：
![Table27](../../all_in_one/7.8/images/table27.png)

缓存写回指令：
![Table28](../../all_in_one/7.8/images/table28.png)

#### 9.7.8.2. Cache Eviction Priority Hints
从PTX 7.4开始，加入了可选的缓存退出优先级提示，用于缓存读写，需要`sm_70`以上架构。

该提示只用于`.global`内存空间的地址。

缓存读写的退出有优先级提示指令如下：
![Table29](../../all_in_one/7.8/images/table29.png)

#### 9.7.8.3. Data Movement and Conversion Instructions: mov
设置寄存器的值，源操作数可以是：寄存器变量、立即数、global\local\shared内存空间中的non-generic地址

```
mov.type  d, a;
mov.type  d, sreg;
mov.type  d, avar;       // get address of variable
mov.type  d, avar+imm;   // get address of variable with offset
mov.u32   d, fname;      // get address of device function
mov.u64   d, fname;      // get address of device function
mov.u32   d, kernel;     // get address of entry function
mov.u64   d, kernel;     // get address of entry function

.type = { .pred,
          .b16, .b32, .b64,
          .u16, .u32, .u64,
          .s16, .s32, .s64,
                .f32, .f64 };

// 等效C代码
d = a;
d = sreg;
d = &avar;  // address is non-generic; i.e., within the variable's declared state space
d = &avar+imm;

// example
    mov.f32  d,a;
    mov.u16  u,v;
    mov.f32  k,0.1;
    mov.u32  ptr, A;        // move address of A into ptr
    mov.u32  ptr, A[5];     // move address of A[5] into ptr
    mov.u32  ptr, A+20;     // move address with offset into ptr
    mov.u32  addr, myFunc;  // get address of device function 'myFunc'
    mov.u64  kptr, main;    // get address of entry function 'main'
```

注意上面提到了non-generic，当需要获取对应内存空间generic地址时，首先通过`mov`指令获取non-generic，然后通过`cvta`可以转换出generic。
**总之想要获取generic便可以通过`cvta`指令来获取。**

**到底什么时generic和non-generic？？**
这个问题可以参考[NVVM IR](https://docs.nvidia.com/cuda/nvvm-ir-spec/index.html#generic-pointers-and-non-generic-pointers)中给出的解释。
简单来说，generic pointer是指向任意地址空间的指针，而non-generic point是指向特定地址空间的指针。

比如：函数指针就是non-generic pointer，有特性的地址空间关键字，而global\local\shared这种就是通用的地址空间。

注意事项：
1. mov指令增加了通用的数据类型(原本其实只需要bit-wise和predicate type便足够了)，是为了更好的可读性以及允许数据类型转换。
2. 当mov一个kernel或者device函数时，只允许使用`.u32`和`.u64`指令类型。当使用signed type时并不会报编译错误，但会有warning，建议是不要这么搞
3. 获取kernel地址的功能需要PTX 3.1以上，并且只能用于CUDA Dynamic Parallelism system calls
4. `mov.f64`需要`sm_13`以上，获取kernel地址需要`sm_35`以上

#### 9.7.8.4. Data Movement and Conversion Instructions: mov
用于标量和矢量间的相互移动，也就是俗称的pack\unpack。是的，指令一样的，但是源操作数和目标操作数的形式不同。

```
mov.type  d, a;
.type = { .b16, .b32, .b64 };

// 等效C代码
// pack two 8-bit elements into .b16
d = a.x | (a.y << 8)
// pack four 8-bit elements into .b32
d = a.x | (a.y << 8)  | (a.z << 16) | (a.w << 24)
// pack two 16-bit elements into .b32
d = a.x | (a.y << 16)
// pack four 16-bit elements into .b64
d = a.x | (a.y << 16)  | (a.z << 32) | (a.w << 48)
// pack two 32-bit elements into .b64
d = a.x | (a.y << 32)

// unpack 8-bit elements from .b16
{ d.x, d.y } = { a[0..7], a[8..15] }
// unpack 8-bit elements from .b32
{ d.x, d.y, d.z, d.w } 
    { a[0..7], a[8..15], a[16..23], a[24..31] }

// unpack 16-bit elements from .b32
{ d.x, d.y }  = { a[0..15], a[16..31] }
// unpack 16-bit elements from .b64
{ d.x, d.y, d.z, d.w } =
    { a[0..15], a[16..31], a[32..47], a[48..63] }
 
// unpack 32-bit elements from .b64
{ d.x, d.y } = { a[0..31], a[32..63] }

// example
// 源操作数和目标操作数的形式不一样
mov.b32 %r1,{a,b};      // a,b have type .u16
mov.b64 {lo,hi}, %x;    // %x is a double; lo,hi are .u32
mov.b32 %r1,{x,y,z,w};  // x,y,z,w have type .b8
mov.b32 {r,g,b,a},%r1;  // r,g,b,a have type .u8
// 当存在"_"可以理解为一个占位符，实际后续代码可能只需要用到%r1这个矢量寄存器
mov.b64 {%r1, _}, %x;   // %x is.b64, %r1 is .b32
```

指令的type位宽对应的是最大位宽。

注意事项：
1. PTX 1.0引入
2. 适用于所有架构

#### 9.7.8.5. Data Movement and Conversion Instructions: shfl (deprecated)
warp中的线程交换寄存器数据。

注意事项：
1. 该指令在PTX6.0被弃用，PTX 6.4以及`sm_70`以上便不再支持
2. 从PTX 6.0开始引入了`shfl.sync`指令替代


#### 【WIP】9.7.8.6. Data Movement and Conversion Instructions: shfl.sync
warp中的线程交换寄存器数据。

```
shfl.sync.mode.b32  d[|p], a, b, c, membermask;
.mode = { .up, .down, .bfly, .idx };

// 等效C代码
// wait for all threads in membermask to arrive
wait_for_specified_threads(membermask);

lane[4:0]  = [Thread].laneid;  // position of thread in warp
bval[4:0] = b[4:0];            // source lane or lane offset (0..31)
cval[4:0] = c[4:0];            // clamp value
segmask[4:0] = c[12:8];

// get value of source register a if thread is active and
// guard predicate true, else unpredictable
if (isActive(Thread) && isGuardPredicateTrue(Thread)) {
    SourceA[lane] = a;
} else {
    // Value of SourceA[lane] is unpredictable for
    // inactive/predicated-off threads in warp
}
maxLane = (lane[4:0] & segmask[4:0]) | (cval[4:0] & ~segmask[4:0]);
minLane = (lane[4:0] & segmask[4:0]);

switch (.mode) {
    case .up:    j = lane - bval; pval = (j >= maxLane); break;
    case .down:  j = lane + bval; pval = (j <= maxLane); break;
    case .bfly:  j = lane ^ bval; pval = (j <= maxLane); break;
    case .idx:   j = minLane  | (bval[4:0] & ~segmask[4:0]);
                                 pval = (j <= maxLane); break;
}
if (!pval) j = lane;  // copy from own lane
d = SourceA[j];       // copy input a from lane j
if (dest predicate selected)
    p = pval;

// example
shfl.sync.up.b32  Ry|p, Rx, 0x1,  0x0, 0xffffffff;
```

其中：
1. membermask是一个32-bit的数，每个bit位对应32个lane-id, bit位为1则表示该lane-id是参与shlf的，为0的线程不参与并且行为是未定义。
2. **细节没太看懂，后续再回头填坑**

注意事项:
1. 在PTX 6.0被引入
2. 需要`sm_30`以上架构

#### 9.7.8.7. Data Movement and Conversion Instructions: prmt
改变寄存器pair中的Byte位置。两个b32的源操作数中提取出一个b32目标操作数

```
prmt.b32{.mode}  d, a, b, c;
.mode = { .f4e, .b4e, .rc8, .ecl, .ecr, .rc16 };

// 等效C代码
tmp64 = (b<<32) | a;  // create 8 byte source

if ( ! mode ) {
   ctl[0] = (c >>  0) & 0xf;
   ctl[1] = (c >>  4) & 0xf;
   ctl[2] = (c >>  8) & 0xf;
   ctl[3] = (c >> 12) & 0xf;
} else {
   ctl[0] = ctl[1] = ctl[2] = ctl[3] = (c >>  0) & 0x3;
}

tmp[07:00] = ReadByte( mode, ctl[0], tmp64 );
tmp[15:08] = ReadByte( mode, ctl[1], tmp64 );
tmp[23:16] = ReadByte( mode, ctl[2], tmp64 );
tmp[31:24] = ReadByte( mode, ctl[3], tmp64 );

// example
prmt.b32      r1, r2, r3, r4;
prmt.b32.f4e  r1, r2, r3, r4;
```

源操作数c是一个16bit的选择器，每4-bit控制目标操作数的一个字节的选择。
![Table30](../../all_in_one/7.8/images/table30.png)

拥有的模式如下：
![Table31](../../all_in_one/7.8/images/table31.png)

注意事项：
1. PTX 2.0中被引入
2. 需要`sm_20`架构以上

#### 9.7.8.8. Data Movement and Conversion Instructions: ld
从可寻址空间读取变量放入寄存器。
**很重要的指令**

```
// 指令用法：
ld{.weak}{.ss}{.cop}{.level::cache_hint}{.level::prefetch_size}{.vec}.type  d, [a]{, cache-policy};
ld{.weak}{.ss}{.level::eviction_priority}{.level::cache_hint}{.level::prefetch_size}{.vec}.type
                                                                            d, [a]{, cache-policy};

ld.volatile{.ss}{.level::prefetch_size}{.vec}.type                          d, [a];
ld.relaxed.scope{.ss}{.level::eviction_priority}{.level::cache_hint}{.level::prefetch_size}{.vec}.type
                                                                            d, [a]{, cache-policy};

ld.acquire.scope{.ss}{.level::eviction_priority}{.level::cache_hint}{.level::prefetch_size}{.vec}.type
                                                                            d, [a]{, cache-policy};

.ss =                       { .const, .global, .local, .param, .shared{::cta, ::cluster} };
.cop =                      { .ca, .cg, .cs, .lu, .cv };
.level::eviction_priority = { .L1::evict_normal, .L1::evict_unchanged,
                              .L1::evict_first, .L1::evict_last, .L1::no_allocate };
.level::cache_hint =        { .L2::cache_hint };
.level::prefetch_size =     { .L2::64B, .L2::128B, .L2::256B }
.scope =                    { .cta, .cluster, .gpu, .sys };
.vec =                      { .v2, .v4 };
.type =                     { .b8, .b16, .b32, .b64,
                              .u8, .u16, .u32, .u64,
                              .s8, .s16, .s32, .s64,
                              .f32, .f64 };
```

指令描述：
1. d为目标操作数，a为标注地址空间的源操作数，如果地址空间没标注，则默认按照generic addressing进行寻址
2. 如果`.shared`没有明确的子描述符，那么默认使用`::cta`子描述符
3. 支持的寻址方式以及需要的对齐大小参考6.4.1章节
4. `ld.param`用于读取device function的返回值，具体参考5.6和7.1章节
5. `.relax`和`.acquir`修饰符表示内存的同步性，参考第8章的内存一致性模型，`.scope`描述符表示使用`ld.relax`或`ld.acquire`的线程集合可以直接进行同步
6. `.weak`描述符表示这是一条没有同步的内存指令，这条指令只有同步之后，其产生的影响才能对其他线程可见。
7. `.weak`，`.volatile`，`.relaxed`，`.acquire`是互斥的描述符，如果没有标注，默认使用`.weak`
8. `ld.volatile`操作总是会被执行，并且有访问同一地址的其他volatile操作时，不会被重排。volatile和non-volatile操作同一块内存时，可能会被重拍。`ld.volatile`和`ld.relax.sys`有着相同的同步语义。
9. `.volatile`、`.relaxed`、`.acquire`关键字只能用于global和shared空间的generic address，cache不行。
10. `.level::eviction_priority`用于指定在内存访问期间使用的退出策略。
11. `.level::prefetch_size`用于提示将指定的数据获取到对应的cache-level，可以选在64\128\256B，B for byte.
12. `.level::prefetch_size`只能用于global内存，如果prefetch的地址不在全局内存窗口内，则该行为未定义。
13. `.level::prefetch_size`指挥被视为一种性能提示，performance hint
14. 当使用可选的参数`cache-policy`时，关键字`.level::cache_hint`是必须的，一个64-bit操作数作为`cache-policy`表明在内存访问时的缓存退出策略。
15. `.level::cache_hint`只支持global内存空间的访问。
16. `cache-policy`也是一个性能提示，并不能保证被执行，并且不会盖面内存一致性。

```
// example
ld.global.f32    d,[a];
ld.shared.v4.b32 Q,[p];
ld.const.s32     d,[p+4];
ld.local.b32     x,[p+-8]; // negative offset
ld.local.b64     x,[240];  // immediate address

ld.global.b16    %r,[fs];  // load .f16 data into 32-bit reg
cvt.f32.f16      %r,%r;    // up-convert f16 data to f32

ld.global.b32    %r0, [fs];     // load .f16x2 data in 32-bit reg
ld.global.b32    %r1, [fs + 4]; // load .f16x2 data in 32-bit reg
add.rn.f16x2     %d0, %r0, %r1; // addition of f16x2 data
ld.global.relaxed.gpu.u32 %r0, [gbl];
ld.shared.acquire.gpu.u32 %r1, [sh];
ld.global.relaxed.cluster.u32 %r2, [gbl];
ld.shared::cta.acquire.gpu.u32 %r2, [sh + 4];
ld.shared::cluster.u32 %r3, [sh + 8];

ld.global.L1::evict_last.u32  d, [p];

ld.global.L2::64B.b32   %r0, [gbl]; // Prefetch 64B to L2
ld.L2::128B.f64         %r1, [gbl]; // Prefetch 128B to L2
ld.global.L2::256B.f64  %r2, [gbl]; // Prefetch 256B to L2

createpolicy.fractional.L2::evict_last.L2::evict_unchanged.b64 cache-policy, 1;
ld.global.L2::cache_hint.b64  x, [p], cache-policy;
```

注意事项：
1. 目标操作数必须是寄存器，在`.reg`内存空间
2. 当目标寄存器的位宽大于被标注的位宽时时可用的，默认会对有符号类型进行高位补符号位，无符号类型和bit类型高位补0。
3. `.f16`类型不能直接标注，可以先用`ld.b16`进行读取，在使用`cvt`指令转换为fp32或者fp64。
4. `.f16x2`可以使用`ld.b32`指令进行读取。

PTX版本特性：
1. ld指令在PTX1.0引入，`ld.volatile`在1.1引入
2. generic address和cache操作在2.0引入
3. 作用域限定符`.relax`，`.acquire`、`.weak`在6.0引入
4. const空间的generic address寻址在3.1引入
5. `.level::eviction_priority`、`.level::prefetch_size`、`.level::cache_hint`在7.4被引入
6. `.cluster`作用域限定符在7.8被引入
7. `::cta`和`::cluster`子限定符在7.8被引入。

目标架构特性：
1. `ld.f64`需要`sm_13`以上
2. `.relax`，`.acquire`、`.weak`需要`sm_70`以上
3. generic address和cache操作需要`sm_20`以上
4. `.level::eviction_priority`需要70以上
5. `.level::prefetch_size`需要75以上
6. `.L2::256B`和`.L2::cache_hint`需要80以上
7. `.cluster`需要90以上
8. `::cta`需要30以上
9. `::cluster`需要90以上

#### 9.7.8.9. Data Movement and Conversion Instructions: ld.global.nc
通过非相干(non-coherent)缓存从全局内存空间读取数据到寄存器。

```
ld.global{.cop}.nc{.level::cache_hint}.type                 d, [a]{, cache-policy};
ld.global{.cop}.nc{.level::cache_hint}.vec.type             d, [a]{, cache-policy};

ld.global.nc{.level::eviction_priority}{.level::cache_hint}.type      d, [a]{, cache-policy};
ld.global.nc{.level::eviction_priority}{.level::cache_hint}.vec.type  d, [a]{, cache-policy};

.cop  =                     { .ca, .cg, .cs };     // cache operation
.level::eviction_priority = { .L1::evict_normal, .L1::evict_unchanged,
                              .L1::evict_first, .L1::evict_last, .L1::no_allocate};
.level::cache_hint =        { .L2::cache_hint };
.vec  =                     { .v2, .v4 };
.type =                     { .b8, .b16, .b32, .b64,
                              .u8, .u16, .u32, .u64,
                              .s8, .s16, .s32, .s64,
                              .f32, .f64 };

// example
ld.global.nc.f32           d, [a];
ld.gloal.nc.L1::evict_last.u32 d, [a];        

createpolicy.fractional.L2::evict_last.b64 cache-policy, 0.5;
ld.global.nc.L2::cache_hint.f32  d, [a], cache-policy;
```

上述example中出现的`createpolicy`指令在后面章节。

什么是non-coherent cache？
通常是只不想管的texture cache，因为这部分cache是non-coherent cache，所以这部分是只读的cache。
注意：通常texture cache更大，并且有更大的带宽，但是相比于global memory cache有更大的延迟。`ld.global.nc`通常比`ld.global`性能更好。

指令中涉及的`.level::eviction_priority`、`.level::cache_hint`等限定符和ld指令相同，不赘述。

注意事项：
1. 该指令在PTX 3.1被引入。
2. 限定符支持同ld指令。

#### 9.7.8.10. Data Movement and Conversion Instructions: ldu
从一个warpz中的共同地址进行read-only数据读取

```
ldu{.ss}.type      d, [a];       // load from address
ldu{.ss}.vec.type  d, [a];       // vec load from address

.ss   = { .global };             // state space
.vec  = { .v2, .v4 };
.type = { .b8, .b16, .b32, .b64,
           .u8, .u16, .u32, .u64,
           .s8, .s16, .s32, .s64,
                      .f32, .f64 };

// example
ldu.global.f32    d,[a];
ldu.global.b32    d,[p+4];
ldu.global.v4.f32 Q,[p];
```

从源操作地址进行global内存空间的read-only数据读取，源操作地址必须保证对warp中的所有线程都是一样的。
`.f16`数据读取需要使用`ldu.b16`然后使用`cvt`指令转换到`.f32`或`.f64`或者用于其他半精度浮点指令中。

注意事项：
1. PTX 2.0被引入
2. `ldu.f64`需要`sm_13`以上

#### 9.7.8.11. Data Movement and Conversion Instructions: st
存储寄存器变量到一个可寻址的内存空间中

```
st{.weak}{.ss}{.cop}{.level::cache_hint}{.vec}.type   [a], b{, cache-policy};
st{.weak}{.ss}{.level::eviction_priority}{.level::cache_hint}{.vec}.type
                                                      [a], b{, cache-policy};
st.volatile{.ss}{.vec}.type                           [a], b;
st.relaxed.scope{.ss}{.level::eviction_priority}{.level::cache_hint}{.vec}.type
                                                      [a], b{, cache-policy};
st.release.scope{.ss}{.level::eviction_priority}{.level::cache_hint}{.vec}.type
                                                      [a], b{, cache-policy};

.ss =                       { .global, .local, .param, .shared{::cta, ::cluster} };
.level::eviction_priority = { .L1::evict_normal, .L1::evict_unchanged,
                              .L1::evict_first, .L1::evict_last, .L1::no_allocate };
.level::cache_hint =        { .L2::cache_hint };
.cop =                      { .wb, .cg, .cs, .wt };
.sem =                      { .relaxed, .release };
.scope =                    { .cta, .cluster, .gpu, .sys };
.vec =                      { .v2, .v4 };
.type =                     { .b8, .b16, .b32, .b64,
                              .u8, .u16, .u32, .u64,
                              .s8, .s16, .s32, .s64,
                              .f32, .f64 };

// example
st.global.f32    [a],b;
st.local.b32     [q+4],a;
st.global.v4.s32 [p],Q;
st.local.b32     [q+-8],a; // negative offset
st.local.s32     [100],r7; // immediate address

cvt.f16.f32      %r,%r;    // %r is 32-bit register
st.b16           [fs],%r;  // store lower
st.global.relaxed.sys.u32 [gbl], %r0;
st.shared.release.cta.u32 [sh], %r1;
st.global.relaxed.cluster.u32 [gbl], %r2;
st.shared::cta.release.cta.u32 [sh + 4], %r1;
st.shared::cluster.u32 [sh + 8], %r1;

st.global.L1::no_allocate.f32 [p], a;

createpolicy.fractional.L2::evict_last.b64 cache-policy, 0.25;
st.global.L2::cache_hint.b32  [a], b, cache-policy;
```

指令描述：
1. 基本和`ld`指令是一样的，反过来看就行。

注意事项：
1. 同`ld`指令

#### 9.7.8.12. Data Movement and Conversion Instructions: prefetch, prefetchu
在指定的内存空间中，对指定的内存层次中的generic address进行预取

```
prefetch{.space}.level                    [a];   // prefetch to data cache
prefetch.global.level::eviction_priority  [a];   // prefetch to data cache

prefetchu.L1  [a];             // prefetch to uniform cache

.space =                    { .global, .local };
.level =                    { .L1, .L2 };
.level::eviction_priority = { .L2::evict_last, .L2::evict_normal };

// example
prefetch.global.L1             [ptr];
prefetch.global.L2::evict_last [ptr];          
prefetchu.L1  [addr];
```

指令描述：
1. 预取指令将从global\local内存空间中取cache-line宽的数据放到指定的cache level中
2. 对于shared memory的预取指令不执行任何操作
3. 放入统一缓存的prefetchzhi零需要一个generic address，并且对于映射到`const`、`local`和`shared`空间的地址，不会执行任何操作

注意事项：
1. PTX 2.0被引入
2. `prefetch`指令需要`sm_20`以上
3. 其余的一些描述符需求同上

#### 9.7.8.13. Data Movement and Conversion Instructions: applypriority
在对应的cache level和对应的address，应用对应的缓存退出优先级

```
appplypriority{.global}.level::eviction_priority  [a], size;

.level::eviction_priority = { .L2::evict_normal };

// example
applypriority.global.L2::evict_normal [ptr], 128;
```

指令描述：
1. 当前可支持的size数是128
2. 源操作数a必须是128Bytes对齐的
3. 如果地址a所指向的数据还没有出现在指定的缓存级别中，那么在应用指定的优先级之前，数据将被预取。

注意事项：
1. PTX 7.4引入
2. 需要`sm_80`以上的架构

#### 9.7.8.14. Data Movement and Conversion Instructions: discard
在指定的地址和缓存级别使缓存中的数据无效。

```
discard{.global}.level  [a], size;

.level = { .L2 };

// example
discard.global.L2 [ptr], 128;
```

指令描述：
1. 将缓存中[a, a+size)段的数据无效，但并不会将数据写回内存，也就是缓存擦除
2. size只支持128
3. 源操作数a需要128Byte对齐

注意事项：
1. PTX 7.4引入
2. 需要`sm_80`以上架构

#### 9.7.8.15. Data Movement and Conversion Instructions: createpolicy
对指定的缓存等级创建缓存退出优先级

```
// Range-based policy
createpolicy.range{.global}.level::primary_priority{.level::secondary_priority}.b64
                                   cache-policy, [a], primary-size, total-size;

// Fraction-based policy
createpolicy.fractional.level::primary_priority{.level::secondary_priority}.b64
                                   cache-policy{, fraction};

// Converting the access property from CUDA APIs
createpolicy.cvt.L2.b64            cache-policy, access-property;

.level::primary_priority =   { .L2::evict_last, .L2::evict_normal,
                               .L2::evict_first, .L2::evict_unchanged };
.level::secondary_priority = { .L2::evict_first, .L2::evict_unchanged };

// example
createpolicy.fractional.L2::evict_last.b64                      policy, 1.0;
createpolicy.fractional.L2::evict_last.L2::evict_unchanged.b64  policy, 0.5;

createpolicy.range.L2::evict_last.L2::evict_first.b64
                                            policy, [ptr], 0x100000, 0x200000;

// access-prop is created by CUDA APIs.
createpolicy.cvt.L2.b64 policy, access-prop;
```

指令描述：
1. 该指令创建一个缓存推出优先级的值放在一个64-bit的寄存器中，这个寄存器搭配前文的`ld`、`st`等指令一起使用，所以暂时不用关心这个64bit到底怎么表示
2. 有两种缓存退出的策略：
- Range-based policy: 
    - [a, a + primary_size)称为primary range
    - [a + primary_size, a + total_size)称为trailing secondary range
    - [a - (total_size - primary_size), a)称为preceding secondary range
    - 当内存地址落在primary range中，退出优先级被标注为`.L2::primary_priority`
    - 当内存地址落在任意的secondary range中，退出优先级被标注为`.L2::secondary_priority`
    - `primary-size`和`total-size`都是32-bit的数，并且前者必须小于等于后者，最大的`total-size`是4GB，默认模式为`.L12::evict_unchanged`
- Fraction-base policy
    - [软件直译的]带有`.level::cache_hint`限定符的内存操作可以使用基于分数的缓存清除策略来请求由`.L2:primary_priority`指定的缓存清除优先级应用于由32-bit浮点操作数分数指定的缓存访问的分数。剩余的缓存访问获得`.L2::secondary_priority`指定的退出优先级。这意味着，在使用基于分数的缓存策略的内存操作中，内存访问具有获得`.L2::primary_priority`指定的缓存退出优先级的操作数分数指定的概率。操作数分数的有效取值范围是(0.0，…, 1.0]。如果未指定操作数分数，则默认为1.0。如果未指定`.L2::secondary_priority`，则默认为`.L2::evict_unchanged`

注意事项：
1. PTX 7.4引入
2. 需要`sm_80`架构及以上

#### 9.7.8.16. Data Movement and Conversion Instructions: isspacep
查询是否一个generic address在指定的内存空间窗口中

```
isspacep.space  p, a;    // result is .pred

.space = { const, .global, .local, .shared{::cta, ::cluster}, .param };

// example 
isspacep.const           iscnst, cptr;
isspacep.global          isglbl, gptr;
isspacep.local           islcl,  lptr;
isspacep.shared          isshrd, sptr;
isspacep.param           isparam, pptr;
isspacep.shared::cta     isshrdcta, sptr;
isspacep.shared::cluster ishrdany sptr;
```

指令描述：
1. 目标操作数类型为`.pred`，源操作数类型必须是`.u32`或`.u64`，如果在查询的内存空间，则目标操作数为1，反之为0
2. `isspacep.param`判断generic address是否来自kernel function parameters
3. 如果没有标注`.shared`，则默认`::cta`

注意事项：
1. PTX 2.0引入，需要`sm_20`以上的架构
2. `isspacep.const`在PTX 3.1引入
3. `isspacep.param`在PTX 7.7引入，需要`sm_70`以上架构
4. `::cta`和`::cluster`在PTX 7.8引入，前者需要`sm_30`以上架构，后者需要`sm_90`以上架构

#### 9.7.8.17. Data Movement and Conversion Instructions: cvta
各种内存空间中的指针与generic address之间的相互转换

```
// convert const, global, local, or shared address to generic address
cvta.space.size  p, a;        // source address in register a
cvta.space.size  p, var;      // get generic address of var
cvta.space.size  p, var+imm;  // generic address of var+offset

// convert generic address to const, global, local, or shared address
cvta.to.space.size  p, a;

.space = { .const, .global, .local, .shared{::cta, ::cluster}, .param };
.size  = { .u32, .u64 };

// example
cvta.const.u32   ptr,cvar;
cvta.local.u32   ptr,lptr;
cvta.shared::cta.u32  p,As+4;
cvta.shared::cluster.u32 ptr, As;
cvta.to.global.u32  p,gptr;
cvta.param.u64   ptr,pvar;
```

指令描述：
1. 指令的源操作数和目标操作数的位宽必须一致。否则`cvt.u32.u64`和`cvt.u64.u32`会发生阶段或高位补零。
2. 将generic address转换为内存空间指针，如果该地址没有落在对应的内存空间，则行为是未定义的。通常需要先使用`isspacep`来保证内存空间正确
3. `ctva`搭配`.shared`内存空间，地址必须被标注为`::cta`或者`::cluster`，否则行为未定义。默认为`::cta`。

注意事项：
1. PTX 2.0引入，需要`sm_20`以上架构
2. `cvta.const`和`cvta.to.const`在PTX 3.1引入
3. `.param`相关标注符在PTX 7.7被引入(7.8的手册中备注：当前事项不允许指向const的generic pointer包含指向constant bufferd的指针被作为kernel 参数传入)
4. `::cta`和`::cluster`相关描述符在PTX 7.8被引入
5. `.param`需要`sm_70`以上，`::cta`需要`sm_30`以上，`::cluster`需要`sm_90`以上

#### 9.7.8.18. Data Movement and Conversion Instructions: cvt
将一个值转换类型

```
cvt{.irnd}{.ftz}{.sat}.dtype.atype      d, a;  // integer rounding
cvt{.frnd}{.ftz}{.sat}.dtype.atype      d, a;  // fp rounding
cvt.frnd2{.relu}.f16.f32                d, a;
cvt.frnd2{.relu}.f16x2.f32              d, a, b;
cvt.frnd2.relu.bf16.f32                 d, a;
cvt.frnd2{.relu}.bf16x2.f32             d, a, b;
cvt.rna.tf32.f32                        d, a;
cvt.frnd2{.relu}.tf32.f32               d, a;
cvt.rn.satfinite{.relu}.f8x2type.f32    d, a, b;
cvt.rn.satfinite{.relu}.f8x2type.f16x2  d, a;
cvt.rn.{.relu}.f16x2.f8x2type           d, a;

.irnd   = { .rni, .rzi, .rmi, .rpi };
.frnd   = { .rn,  .rz,  .rm,  .rp  };
.frnd2  = { .rn,  .rz };
.dtype = .atype = { .u8,   .u16, .u32, .u64,
                    .s8,   .s16, .s32, .s64,
                    .bf16, .f16, .f32, .f64 };
.f8x2type = { .e4m3x2, .e5m2x2 }; // 注意这里有hopper架构引入的两种fp8精度

// 等效C代码
if (/* inst type is .f16x2 or .bf16x2 */) {
    d[31:16] = convert(a);
    d[15:0]  = convert(b);
} else {
    d = convert(a);
}

// example
cvt.f32.s32 f,i;
cvt.s32.f64 j,r;     // float-to-int saturates by default
cvt.rni.f32.f32 x,y; // round to nearest int, result is fp
cvt.f32.f32 x,y;     // note .ftz behavior for sm_1x targets
cvt.rn.relu.f16.f32      b, f;        // result is saturated with .relu saturation mode
cvt.rz.f16x2.f32         b1, f, f1;   // convert two fp32 values to packed fp16 outputs
cvt.rn.relu.f16x2.f32    b1, f, f1;   // convert two fp32 values to packed fp16 outputs with .relu saturation on each output
cvt.rn.bf16.f32          b, f;        // convert fp32 to bf16
cvt.rz.relu.bf16.f3 2    b, f;        // convert fp32 to bf16 with .relu saturation
cvt.rz.bf16x2.f32        b1, f, f1;   // convert two fp32 values to packed bf16 outputs
cvt.rn.relu.bf16x2.f32   b1, f, f1;   // convert two fp32 values to packed bf16 outputs with .relu saturation on each output
cvt.rna.tf32.f32         b1, f;       // convert fp32 to tf32 format
cvt.rn.relu.tf32.f32     d, a;        // convert fp32 to tf32 format
cvt.f64.bf16.rp          f, b;        // convert bf16 to f64 format
cvt.bf16.f16.rz          b, f         // convert f16 to bf16 format
cvt.bf16.u64.rz          b, u         // convert u64 to bf16 format  
cvt.s8.bf16.rpi          s, b         // convert bf16 to s8 format
cvt.bf16.bf16.rpi        b1, b2       // convert bf16 to corresponding int represented in bf16 format
cvt.rn.satfinite.e4m3x2.f32 d, a, b;  // convert a, b to .e4m3 and pack as .e4m3x2 output
cvt.rn.relu.satfinite.e5m2x2.f16x2 d, a; // unpack a and convert the values to .e5m2 outputs with .relu 
                                            // saturation on each output and pack as .e5m2x2
cvt.rn.f16x2.e4m3x2 d, a;             // unpack a, convert two .e4m3 values to packed f16x2 output
```

指令说明：
1. 舍入模式会强制发生在如下几种情况：
     1. float2float,当目标操作数位宽小于源操作数
     2. 所有float2int转换
     3. 所有int2float转化
     4. 所有包含`.fp16x2`，`.e4m3x2, .e5m2x2,.bf16x2,.tf32`的指令类型
2. 整形舍入只能用于float2int转换，以及同位宽的float2float转换且中间值会舍入到整数然后变为浮点数
3. 整形舍入模式有：
     1. `.rni`：舍入到最近的整数，如果在两个数中间，则选择最近的偶数
     2. `.rzi`：向0方向舍入到最近的整数
     3. `.rmi`: 向负无穷方向舍入到最近的整数
     4. `.rpi`: 向正无穷方向舍入到最近的整数
     5. 在float2int的转换中，`NaN`会被转换为0
4. 关于饱和处理：
     1. `.sat`：对于浮点目标类型，`.sat`把结果限制在[0.0,1.0]的范围内,`NaN`的结果将会变为+0，可被用于`.f16,.f32, .f64`类型
     2. `.relu`: 对于`.f16, .f16x2, .bf16, .bf16x2, .e4m3x23, .e5m2x2, .tf32`的目标类型，`.relu`的作用就是将负数变为0,NaN则会转换为标准的NaN
     3. `.satfinite`：对于`.e4m3x2, .e5m2x2`的目标类型，NaN会被转换为特定目标格式的NaN


注意事项：
（直接上图吧，不想敲了...）
![image_tmp](../../all_in_one/7.8/images/image_tmp.png)


#### 9.7.8.19. Data Movement and Conversion Instructions: cvt.pack
将两个整型值从一种类型转换到另一种类型并打包

````
cvt.pack.sat.convertType.abType  d, a, b;
    .convertType  = { .u16, .s16 }
    .abType       = { .s32 }

cvt.pack.sat.convertType.abType.cType  d, a, b, c;
    .convertType  = { .u2, .s2, .u4, .s4, .u8, .s8 } 
    .abType       = { .s32 }
    .cType        = { .b32 }
    
// 等效C代码
ta = a < MIN(convertType) ? MIN(convertType) : a;
ta = a > MAX(convertType) ? MAX(convertType) : a;
tb = b < MIN(convertType) ? MIN(convertType) : b;
tb = b > MAX(convertType) ? MAX(convertType) : b;

size = sizeInBits(convertType);
td = tb ;
for (i = size; i <= 2 * size - 1; i++) {
    td[i] = ta[i - size];
}

if (isU16(convertType) || isS16(convertType)) {
    d = td;
} else {
    for (i = 0; i < 2 * size; i++) {
        d[i] = td[i];
    }
    for (i = 2 * size; i <= 31; i++) {
        d[i] = c[i - 2 * size];
    }
}

// example
cvt.pack.sat.s16.s32      %r1, %r2, %r3;           // 32-bit to 16-bit conversion
cvt.pack.sat.u8.s32.b32   %r4, %r5, %r6, 0;        // 32-bit to 8-bit conversion
cvt.pack.sat.u8.s32.b32   %r7, %r8, %r9, %r4;      // %r7 = { %r5, %r6, %r8, %r9 }
cvt.pack.sat.u4.s32.b32   %r10, %r12, %r13, %r14;  // 32-bit to 4-bit conversion
cvt.pack.sat.s2.s32.b32   %r15, %r16, %r17, %r18;  // 32-bits to 2-bit conversion
````

指令描述：
1. 转换的源操作数`a`和`b`都是s32的数据
2. 当a和b转换之后的数据不足以完全pack赛满d的时候，a\b会被优先pack到d的低bit位
3. 当存在操作数c的时候，如果还有没有被pack满的bit位，则会将c的低bit位塞入到d没被塞满的bit位中
4. `.sat`标注符限制了转换的源操作数落在min(convertType, max(convertType, a))的区间，防止溢出发生

注意事项：
1. PTX 6.5引入
2. 需要`sm_72`以上的架构
3. 子类型`.u4/.s4/.u2/.s2`需要`sm_75`以上的架构

#### 9.7.8.20. Data Movement and Conversion Instructions: mapa
map出目标CTA中的共享变量地址

````
mapa{.space}.type          d, a, b;

// Maps shared memory address in register a into CTA b.
mapa.shared::cluster.type  d, a, b; 

// Maps shared memory variable into CTA b.
maps.shared::cluster.type  d, sh, b; 

// Maps shared memory variable into CTA b.
maps.shared::cluster.type  d, sh + imm, b; 

// Maps generic address in register a into CTA b.
mapa.type                  d, a, b; 

.space = { .shared::cluster }
.type  = { .u32, .u64 }

// example
mapa.shared::cluster.u64 d1, %reg1, cta;
mapa.shared::cluster.u32 d2, sh, 3;
mapa.u64                 d3, %reg2, cta;
````

指令描述：
1. 获取操作数b指定的CTA中的地址，该地址对应于操作数a指定的地址。
2. `.type`指定的是操作数a和b的数据类型
3. 当内存空间被标注位`.shared::cluster`的时候，源操作数是一个共享内存变量或者是一个包含共享内存地址的寄存器，而d包含的是一个共享内存地址。而当`.space`没有被指明是，a和d都是包含指向共享内存的generic address的寄存器
4. b是一个32-bit整型数据，表明目标CTA的id

注意事项：
1. PTX 7.8被引入
2. 需要`sm_90`以上架构

#### 9.7.8.21. Data Movement and Conversion Instructions: getctarank
生成对应地址的CTA rank(也就是查询这段地址是属于第几个CTA)

````
getctarank{.space}.type d, a;

// Get cta rank from source shared memory address in register a.
getctarank.shared::cluster.type d, a;

// Get cta rank from shared memory variable.
getctarank.shared::cluster.type d, var;

// Get cta rank from shared memory variable+offset.
getctarank.shared::cluster.type d, var + imm;

// Get cta rank from generic address of shared memory variable in register a.
getctarank.type d, a;

.space = { .shared::cluster }
.type  = { .u32, .u64 }

// example
getctarank.shared::cluster.u32 d1, addr;
getctarank.shared::cluster.u64 d2, sh + 4;
getctarank.u64                 d3, src;
````

指令描述：
1. 查询`a`这段地址是属于第几个CTA并放入`d`中
2. `.type`时表示`a`的数据类型
3. `.shared::cluster`表示的意思与上一条指令介绍相同
4. `d`的数据类型是32-bit整型

#### 9.7.8.22. Data Movement and Conversion Instructions: Asynchronous copy
异步拷贝，顾名思义。这是一条很重要的指令，在优化i\o的时候，时绕不开的。

对于异步拷贝的同步等待，有如下两种方式：
1. 使用`cp.async-groups`:
   1. 发起异步拷贝操作
   2. 提交拷贝操作到一个`cp.async-group`中
   3. 等待`cp.async-group`完成拷贝
   4. 一旦`cp.async-group`完成拷贝，其中的依赖于异步拷贝操作的写操作则变得可见(我理解为变为可执行状态而非等待状态)
2. 使用`mbarrier objects`:
   1. 发起异步拷贝操作
   2. 创建一个`mbarrier object`去跟踪异步拷贝操作
   3. 等待`mbarrier object`完成异步拷贝跟踪，通过使用`mbarrier.test_wait`
   4. 一旦`mbgarrier.test_wait`返回`True`，则接下来的写操作变得可见可执行(也就是说是个状态查询，不一定完成，并非强制等待)

一个线程执行一系列的异步拷贝操作可以被批处理放入一个group中，也就是`cp.async-group`

一个提交操作是被`cp.async-group`创建出来的用于提交该线程之前发起的一系列异步拷贝操作，但执行线程不感知提交操作，由`cp.async-group`管理

`cp.async-group`中的异步拷贝操作没有执行顺序，但是提交顺序是按顺序的。

必须等待异步拷贝完成才能之心后续的读写写操作，否则修改源数据和读取目标数据都会造成不可预测的结果。


##### 9.7.8.22.1. Data Movement and Conversion Instructions: cp.async
发起一次异步拷贝操作

````
cp.async.ca.shared{::cta}.global{.level::cache_hint}{.level::prefetch_size}
                         [dst], [src], cp-size{, src-size}{, cache-policy} ;
cp.async.cg.shared{::cta}.global{.level::cache_hint}{.level::prefetch_size}
                         [dst], [src], 16{, src-size}{, cache-policy} ;
cp.async.ca.shared{::cta}.global{.level::cache_hint}{.level::prefetch_size}
                         [dst], [src], cp-size{, ignore-src}{, cache-policy} ;
cp.async.cg.shared{::cta}.global{.level::cache_hint}{.level::prefetch_size}
                         [dst], [src], 16{, ignore-src}{, cache-policy} ;

.level::cache_hint =     { .L2::cache_hint }
.level::prefetch_size =  { .L2::64B, .L2::128B, .L2::256B }
cp-size =                { 4, 8, 16 }

// example
cp.async.ca.shared.global  [shrd],    [gbl + 4], 4;
cp.async.ca.shared::cta.global  [%r0 + 8], [%r1],     8;
cp.async.cg.shared.global  [%r2],     [%r3],     16;

cp.async.cg.shared.global.L2::64B   [%r2],      [%r3],     16;
cp.async.cg.shared.global.L2::128B  [%r0 + 16], [%r1],      8;
cp.async.cg.shared.global.L2::256B  [%r2 + 32], [%r3],     16;

createpolicy.fractional.L2::evict_last.L2::evict_unchanged.b64 cache-policy, 0.25;
cp.async.ca.shared.global.L2::cache_hint [%r2], [%r1], 4, cache-policy;

cp.async.ca.shared.global                   [shrd], [gbl], 4, p;
cp.async.cg.shared.global.L2::chache_hint   [%r0], [%r2], 16, q, cache-policy;
````

指令描述：
1. `cp.async`的源操作数指向global内存空间，而目标操作数指向shared内存空间
2. 操作数`cp-size`是一个整型常量，表明拷贝的字节数，且只能是4\8\16
3. 该指令允使用一个32-bit整型数`src-size`，表达拷贝的大小，该大小不能大于`cp-size`，不足`cp-size`的部分则会被0填充，超过`cp-size`则行为未定义
4. `ignore-src`被标注时，src data会被无视，全0会被拷贝到dst data中，如果没有标注，则默认是False的。
5. 执行线程可以通过使用`cp.async.wait_all`或者`cp.async.wait_group`或者mbarrier相关指令去等待同步，**除此之外没有别的指令能够保证异步拷贝的完成**
6. 异步拷贝的执行没有顺序保证
7. `.cg`描述符表示仅在global level cache L2缓存数据而非L1 cache，并且缓存操作只会被视为性能暗示，即并不一定会被执行
8. `cp.async`会被是为weak memory操作
9. `.level::prefetch_size`是预取到缓存的内存暗示，表示可以顺便做一下prefetch操作，大小仍然是`64B\128B\256B`
10. `.level::prefetch_size`只能用途`.global`内存空间的generic address
11. `.level::cache_hint`这些不多赘述了，用法和`.ld`其实是一样的

注意事项：
1. PTX 7.0引入
2. `.level::cache_hint`和`.level::prefetch_size`在PTX 7.4引入
3. `ignore-src`在PTX 7.5引入
4. `::cta`在PTX 7.8引入，需要`sm_30`以上的架构
5. 该指令需要`sm_80`以上的架构

##### 9.7.8.22.2. Data Movement and Conversion Instructions: cp.async.commit_group
向`cp.async-group`提交之前已经发起但还未提交的异步拷贝指令

````
cp.async.commit_group ;

// Example 1:
cp.async.ca.shared.global [shrd], [gbl], 4;
cp.async.commit_group ; // Marks the end of a cp.async group

// Example 2:
cp.async.ca.shared.global [shrd1],   [gbl1],   8;
cp.async.cg.shared.global [shrd1+8], [gbl1+8], 8;
cp.async.commit_group ; // Marks the end of cp.async group 1

cp.async.ca.shared.global [shrd2],    [gbl2],    16;
cp.async.cg.shared.global [shrd2+16], [gbl2+16], 16;
cp.async.commit_group ; // Marks the end of cp.async group 2
````

指令描述：
1. 该指令会给**每一个线程**创建一个`cp.async-group`用于提交之前发起单位提交的所有异步拷贝指令，如果没有未提交的异步拷贝指令，则创建一个空的`cp.async-group`
2. 执行线程可以用过调用`cp.async.wait_group`来等待所有异步拷贝操作完成
3. group中的异步拷贝指令是乱序的

注意事项：
1. 该指令在PTX 7.0被引入，需要`sm_80`以上的架构

##### 9.7.8.22.3. Data Movement and Conversion Instructions: cp.async.wait_group / cp.async.wait_all
等待前面提交的异步拷贝操作完成

````
cp.async.wait_group N;
cp.async.wait_all ;

// Example of .wait_all:
cp.async.ca.shared.global [shrd1], [gbl1], 4;
cp.async.cg.shared.global [shrd2], [gbl2], 16;
cp.async.wait_all;  // waits for all prior cp.async to complete

// Example of .wait_group :
cp.async.ca.shared.global [shrd3], [gbl3], 8;
cp.async.commit_group;  // End of group 1

cp.async.cg.shared.global [shrd4], [gbl4], 16;
cp.async.commit_group;  // End of group 2

cp.async.cg.shared.global [shrd5], [gbl5], 16;
cp.async.commit_group;  // End of group 3

cp.async.wait_group 1;  // waits for group 1 and group 2 to complete
````

指令描述：
1. `cp.async.wait_group N`中的N表示等待到还剩N个group还在pending而所有前面的group都已经完成(参见上面的exmple)。换言之，当N==0的时候，则表示等待全部的拷贝指令完成
2. `cp.async.wait_all`顾名思义就是等待全部完成

注意事项：
1. PTX 7.0被引入，需要`sm_80`以上的架构

### 9.7.9. Texture Instructions
PTX在texture和sampler descriptors上支持如下的一些操作：
1. texture和sampler descriptors的静态初始化
2. 模块作用域和每个入口作用域中关于texture和sampler descriptor的定义
3. 查询texture和sampler中的字段
（有点不是特别理解的憋脚翻译。。）

#### 9.7.9.1. Texturing Modes
使用texture和sampler的时候，PTX有两种操作模式。
1. `unified mode`，这种模式下访问texture和sampler的信息军来自一个单一的`.texref`句柄。该模式的好处在于：每个kernel允许由128个sampler,他们与每个内核可有的128个texture一一对应
2. `independent mode`，这种模式下texture和sampler有各自独立的句柄，允许在使用是被分开或组合。该模式的好处在于：texture和sampler可以混合匹配，无需一一对应，但每个kernel中最多就只有16个sampler

texturing mode通过`.target`选项来选择`texmode_unified`和`texmode_independent`两种。每一个PTX模块只能生命一种texturing mode，默认使用`unified mode`

````
// example
.target texmode_independent
.global .samplerref tsamp1 = { addr_mode_0 = clamp_to_border, 
                               filter_mode = nearest
                             };
...
.entry compute_power
  ( .param .texref tex1 )
{
  txq.width.b32  r6, [tex1]; // get tex1's width
  txq.height.b32 r5, [tex1]; // get tex1's height
  tex.2d.v4.f32.f32  {r1,r2,r3,r4}, [tex1, tsamp1, {f1,f2}];
  mul.u32 r5, r5, r6;
  add.f32 r1, r1, r2;
  add.f32 r3, r3, r4;
  add.f32 r1, r1, r3;
  cvt.f32.u32 r5, r5;
  div.f32 r1, r1, r5;
}
````

更多描述见后面的texture相关指令。

#### 9.7.9.2. Mipmaps
一个`Mipmaps`是一个texture序列，其中的每一个texture都是来自同一个图像逐渐降低分辨率的表示。
简而言之：就是CV当中所说的"图像金字塔"，每个图层的height\width都是上一个图层的1/2
比如：原始图像是256x256的大小，那么逐层的texture就是128x128,64x64,32x32,16x16,....,1x1

通过一下公式计算mipmap金字塔的层数，也就是LOD(level of details):
`numLods = 1 + floor(log2(max(w,h,d)))`
注意这里降采样的时候，size是向下取整

`tex`指令支持三种模式去标注对应的LOD:
1. `base`: 始终选取level 0,也就是原始图像尺寸
2. `level`: 选取对应的level
3. `gradient`: 通过两个浮点适量参数去计算对应的2d-texture的LOD，如{dx/dx, dt/dx}和{dx/dy, dt/dy}，感觉就是归一化计算层级？

#### 9.7.9.3. Texture Instructions: tex
texture内存查找

````
tex.geom.v4.dtype.ctype  d, [a, c] {, e} {, f};
tex.geom.v4.dtype.ctype  d[|p], [a, b, c] {, e} {, f};  // explicit sampler

tex.geom.v2.f16x2.ctype  d[|p], [a, c] {, e} {, f};
tex.geom.v2.f16x2.ctype  d[|p], [a, b, c] {, e} {, f};  // explicit sampler

// mipmaps
tex.base.geom.v4.dtype.ctype   d[|p], [a, {b,} c] {, e} {, f};
tex.level.geom.v4.dtype.ctype  d[|p], [a, {b,} c], lod {, e} {, f};
tex.grad.geom.v4.dtype.ctype   d[|p], [a, {b,} c], dPdx, dPdy {, e} {, f};

tex.base.geom.v2.f16x2.ctype   d[|p], [a, {b,} c] {, e} {, f};
tex.level.geom.v2.f16x2.ctype  d[|p], [a, {b,} c], lod {, e} {, f};
tex.grad.geom.v2.f16x2.ctype   d[|p], [a, {b,} c], dPdx, dPdy {, e} {, f};

.geom  = { .1d, .2d, .3d, .a1d, .a2d, .cube, .acube, .2dms, .a2dms };
.dtype = { .u32, .s32, .f16,  .f32 };
.ctype = {       .s32, .f32 };          // .cube, .acube require .f32
                                        // .2dms, .a2dms require .s32
                                     
// example
// Example of unified mode texturing
// - f4 is required to pad four-element tuple and is ignored
tex.3d.v4.s32.s32  {r1,r2,r3,r4}, [tex_a,{f1,f2,f3,f4}];

// Example of independent mode texturing
tex.1d.v4.s32.f32  {r1,r2,r3,r4}, [tex_a,smpl_x,{f1}];

// Example of 1D texture array, independent texturing mode
tex.a1d.v4.s32.s32 {r1,r2,r3,r4}, [tex_a,smpl_x,{idx,s1}];           

// Example of 2D texture array, unified texturing mode
// - f3 is required to pad four-element tuple and is ignored 
tex.a2d.v4.s32.f32 {r1,r2,r3,r4}, [tex_a,{idx,f1,f2,f3}];

// Example of cubemap array, unified textureing mode
tex.acube.v4.f32.f32 {r0,r1,r2,r3}, [tex_cuarray,{idx,f1,f2,f3}];

// Example of multi-sample texture, unified texturing mode
tex.2dms.v4.s32.s32 {r0,r1,r2,r3}, [tex_ms,{sample,r6,r7,r8}];

// Example of multi-sample texture, independent texturing mode
tex.2dms.v4.s32.s32 {r0,r1,r2,r3}, [tex_ms, smpl_x,{sample,r6,r7,r8}];

// Example of multi-sample texture array, unified texturing mode
tex.a2dms.v4.s32.s32 {r0,r1,r2,r3}, [tex_ams,{idx,sample,r6,r7}];

// Example of texture returning .f16 data
tex.1d.v4.f16.f32  {h1,h2,h3,h4}, [tex_a,smpl_x,{f1}];

// Example of texture returning .f16x2 data
tex.1d.v2.f16x2.f32  {h1,h2}, [tex_a,smpl_x,{f1}];

// Example of 3d texture array access with tex.grad,unified texturing mode
tex.grad.3d.v4.f32.f32 {%f4,%f5,%f6,%f7},[tex_3d,{%f0,%f0,%f0,%f0}],     
                {fl0,fl1,fl2,fl3},{fl0,fl1,fl2,fl3};

// Example of cube texture array access with tex.grad,unified texturing mode
tex.grad.cube.v4.f32.f32{%f4,%f5,%f6,%f7},[tex_cube,{%f0,%f0,%f0,%f0}],     
                {fl0,fl1,fl2,fl3},{fl0,fl1,fl2,fl3};

// Example of 1d texture lookup with offset, unified texturing mode
tex.1d.v4.s32.f32  {r1,r2,r3,r4}, [tex_a, {f1}], {r5};

// Example of 2d texture array lookup with offset, unified texturing mode
tex.a2d.v4.s32.f32  {r1,r2,r3,r4}, [tex_a,{idx,f1,f2}], {f5,f6};

// Example of 2d mipmap texture lookup with offset, unified texturing mode
tex.level.2d.v4.s32.f32  {r1,r2,r3,r4}, [tex_a,{f1,f2}],    
                         flvl, {r7, r8};

// Example of 2d depth texture lookup with compare, unified texturing mode
tex.1d.v4.f32.f32  {f1,f2,f3,f4}, [tex_a, {f1}], f0;

// Example of depth 2d texture array lookup with offset, compare      
tex.a2d.v4.s32.f32  {f0,f1,f2,f3}, [tex_a,{idx,f4,f5}], {r5,r6}, f6;

// Example of destination predicate use
tex.3d.v4.s32.s32 {r1,r2,r3,r4}|p, [tex_a,{f1,f2,f3,f4}];
````

指令描述：
1. `tex.{1d,2d,3d}`指令。纹理查找指令，使用了纹理坐标矢量。
   1. 指令读取纹理`a`的坐标`c`到目标操作数`d`中，`b`是可选的采样器，目标操作数中有可选的预测操作数`p`，如果`p`为True，则表示纹理数据是驻留在内存中的，False则不是。纹理数据在指定坐标的内存驻留依赖于内核启动之前使用驱动程序API调用的执行环境设置。
   2. 1d\2d\3d的纹理坐标用法，和OpenCL image1d\2d\3d是一样的，3d情况下坐标是一个4-ele vector，其中第四个坐标会被忽略
   3. 操作数`e`是可选的，是一个`.s32`的矢量，表明坐标系的偏移(offset)，这个偏移就是坐标系寻址时候的一个基础偏移，矢量元素个数和坐标向量元素个数相同
   4. 操作数`f`是可选的，表示`depth textures`，表明持有深度每个像素数据的纹理。操作数`f`是`.f32`的标量值，用于指定深度纹理的深度比较值。从纹理中获取的每个元素都与`f`操作数中给定的值进行比较。如果比较通过，结果为1.0;否则结果为0.0。这些每个元素的比较结果用于filtering。当使用深度比较操作数时，纹理坐标向量`c`中的元素具有`.f32`类型。
   5. 深度比较操作在3d纹理中不支持
   6. 对于`fp16x2`的目标类型，指令返回一个2元矢量。而其余的所有类型，指令返回一个4元矢量。坐标可以是s32的整形或者是f32的浮点
   7. 通常会纹理基地址与16字节边界对齐，并且坐标向量给出的地址必须与访问大小的倍数对齐。如果地址没有正确对齐，则产生的行为是未定义的。也就是说，访问可以通过悄悄地舍弃低阶地址位来实现正确的舍入，或者指令可能出错。

2. `tex.{a1d,a2d}`指令。纹理数组选择，然后是纹理查找。
   1. 该指令首先从纹理数组`a`中，根据所给的坐标矩阵`c`的第一个元素作为index，选择一块纹理。然后从该纹理中，以坐标矢量`c`中剩下的元素为读取坐标读取数据到目标操作数`d`中。
   2. 操作数`c`有如下两种表示方式：
      1. 对于1d texture array，`c`的类型是`.v2.b32`。其中第一个元素被解析为一个`.u32`的index，第二个则是1d的纹理坐标，数据类型为`.ctype`
      2. 对于2d texture array，`c`的类型是`.v4.b32`。其中第一个元素被解析为一个`.u32`的index，第二三个元素则是2d的纹理坐标，数据类型为`.ctype`，第四个元素被无视
   3. `b`是可选的采样器
   4. `e`、`f`、`p`操作符对应的意义，同上。
3. `tex.cube`指令。立方体纹理查找。**(在通用高性能计算中，这部分基本不会涉及，所以先跳过了)**
4. `tex.acube`指令。立方体纹理数组选择，然后是立方体纹理查找。
5. `tex.2dms`指令。多重采样的纹理查找。
6. `tex.a2dms`指令。多重采样的纹理数组选择，然后进行纹理查询。

**纹理部分的指令没有太过展开，一些用法直接参考上文中的example**

注意事项：
直接上图吧，不赘述了
![image_9_7](../../all_in_one/7.8/images/image_9_7.png)

#### 9.7.9.4. Texture Instructions: tld4
原文：Perform a texture fetch of the 4-texel bilerp footprint.
没看懂`bilerp`这个意思。。。。暂时放弃，感觉应该是bilinear filter?

#### 9.7.9.5. Texture Instructions: txq
查询纹理和采样器的属性

````
txq.tquery.b32         d, [a];       // texture attributes
txq.level.tlquery.b32  d, [a], lod;  // texture attributes
txq.squery.b32         d, [a];       // sampler attributes

.tquery  = { .width, .height, .depth,
             .channel_data_type, .channel_order,
             .normalized_coords, .array_size,
             .num_mipmap_levels, .num_samples};

.tlquery = { .width, .height, .depth };

.squery  = { .force_unnormalized_coords, .filter_mode,
             .addr_mode_0, addr_mode_1, addr_mode_2 };
             
// example
txq.width.b32       %r1, [tex_A];
txq.filter_mode.b32 %r1, [tex_A];   // unified mode
txq.addr_mode_0.b32 %r1, [smpl_B];  // independent mode
txq.level.width.b32 %r1, [tex_A], %r_lod;
````

指令描述：
源操作数`a`是一个`.texref`或者`.samplerref`的变量，或者是以一个`.u64`的寄存器。
可以查询的内容如下表所示：
![talble32](../../all_in_one/7.8/images/table32.png)

其中
1. 查询texture相关属性的时候，源操作数使用`.texref`，在Unified mode下面，采样器属性也是使用`.texref`来查询，在independent mode下面，采样器属性使用`.samplerref`来查询
2. `txq.level`指令需要额外的一个32bit的整数`lod`，来标注LOD，来查询对应LOD的属性

Indirect texture access
从PTX 3.1开始，非直接纹理访问在`sm_20`以上架构，在unified mode中被支持。在非直接访问模式下，操作数`a`是一个`.u64`的寄存器，该寄存器持有`.texref`的地址。

注意事项：
1. PTX 4.3以上均支持
2. `sm_30`架构以上均支持

#### 9.7.9.6. Texture Instructions: istypep
查询该操作数是否为标注的类型

````
istypep.type   p, a;  // result is .pred, return True or False

.type = { .texref, .samplerref, .surfref };

// exmaple
istypep.texref istex, tptr;
istypep.samplerref issampler, sptr;
istypep.surfref issurface, surfptr;
````

指令描述不多赘述。

注意事项：
1. PTX 4.0以上支持
2. `sm_30`以上支持

### 9.7.10. Surface Instructions
surface的用法其实了OpenCL中的imageg更像，在编码层面，是可读可写的，而CUDA texture是只读的。
简单的例子可以参考[这里](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#surface-object-api)

#### 9.7.10.1. Surface Instructions: suld
从surface memory读取数据

````
suld.b.geom{.cop}.vec.dtype.clamp  d, [a, b];  // unformatted

.geom  = { .1d, .2d, .3d, .a1d, .a2d };
.cop   = { .ca, .cg, .cs, .cv }; // cache operation
.vec   = { none, .v2, .v4 };
.dtype = { .b8 , .b16, .b32, .b64 };
.clamp = { .trap, .clamp, .zero };

// example
suld.b.1d.v4.b32.trap  {s1,s2,s3,s4}, [surf_B, {x}];
suld.b.3d.v2.b64.trap  {r1,r2}, [surf_A, {x,y,z,w}];
suld.b.a1d.v2.b32      {r0,r1}, [surf_C, {idx,x}];
suld.b.a2d.b32         r0, [surf_D, {idx,x,y,z}]; // z ignored
````

指令描述：
1. 从example看已经比较清晰了，相对于texture，suface的一些用法在PTX层面也更像OpenCL image，几大元素就是Obj + coordination + sampler(mode)
2. `.clamp`模式包括：
   1. `.trap`如果访问越界则直接抛出错误？(causes an execution trap)
   2. `.clamp`读取最邻近的surface位置
   3. `.zero`超出边界的地方直接读取为0
3. 非直接访问与纹理内存的非直接访问一样

注意事项：
1. PTX 3.1以上全部支持
2. `sm_20`以上架构全部支持


#### 9.7.10.2. Surface Instructions: sust
向surface内存存储数据

````
sust.b.{1d,2d,3d}{.cop}.vec.ctype.clamp  [a, b], c;  // unformatted
sust.p.{1d,2d,3d}.vec.b32.clamp          [a, b], c;  // formatted

sust.b.{a1d,a2d}{.cop}.vec.ctype.clamp   [a, b], c;  // unformatted

.cop   = { .wb, .cg, .cs, .wt };  // cache operation
.vec   = { none, .v2, .v4 };
.ctype = { .b8 , .b16, .b32, .b64 };
.clamp = { .trap, .clamp, .zero };

// example
sust.p.1d.v4.b32.trap  [surf_B, {x}], {f1,f2,f3,f4};  
sust.b.3d.v2.b64.trap  [surf_A, {x,y,z,w}], {r1,r2};
sust.b.a1d.v2.b64      [surf_C, {idx,x}], {r1,r2};
sust.b.a2d.b32         [surf_D, {idx,x,y,z}], r0;  // z ignored
````

指令说明：
1. 主要说明指令中`.b`和`.p`的区别：
   1. `.b`表示非格式化的二进制数据存储，个人理解是可以做更灵活的存储如`.b64`的数据存储
   2. `.p`表示格式化的32-bit数据的存储存储的数据从左到右分别对应`R`、`G`、`B`、`A`四个通道，如果格式并非RGBA，超出的部分则会被忽略。


注意事项：
1. PTX 3.1以上支持全部特性
2. `sm_20`以上架构支持全部特性

#### 9.7.10.3. Surface Instructions: sured
Reduce surface memory

````
sured.b.op.geom.ctype.clamp  [a,b],c; // byte addressing
sured.p.op.geom.ctype.clamp  [a,b],c; // sample addressing

.op    = { .add, .min, .max, .and, .or };
.geom  = { .1d, .2d, .3d };
.ctype = { .u32, .u64, .s32, .b32 };  // for sured.b
.ctype = { .b32 };                    // for sured.p
.clamp = { .trap, .clamp, .zero };

// example
sured.b.add.2d.u32.trap  [surf_A, {x,y}], r1;
sured.p.min.1d.b32.trap  [surf_B, {x}], r1;
````

指令描述：
1. `sured.b`指令作用于非格式化的归约，其中，`add`操作可用于`.u32`、`.u64`、`.s32`数据类型，`min`和`max`可用于`.u32`和`.s32`，`and`和`or`可用于`.b32`类型
2. `sured.p`指令作用于格式化的32-bit数据规约，指令作用类型仅限于`.b32`，数据会被解析为`.u32`或`.s32`，这取决于surface format包含的是UINT还是SINT

注意事项：
1. PTX 3.1以上支持全部特性
2. `sm_20`以上支持全部特性

#### 9.7.10.4. Surface Instructions: suq
查询surface的属性

````
suq.query.b32   d, [a];

.query = { .width, .height, .depth, 
           .channel_data_type, .channel_order, 
           .array_size, .memory_layout };
           
// example
suq.width.b32       %r1, [surf_A];
````

指令描述：
指令的源操作数`a`可以是一个`.surfref`的变量或者`.u64`的寄存器
对应可查询的属性如下所示：S
![table33](../../all_in_one/7.8/images/table33.png)

注意事项：
1. PTX 4.2以上支持全部特性
2. `sm_20`以上支持全部特性

### 9.7.11. Control Flow Instructions
接下来是PTX中的控制流相关指令

#### 9.7.11.1. Control Flow Instructions: {}
指令组，也就是指令执行的scope，工作域

````
{ instructionList }

// example
{ add.s32  a,b,c; mov.s32  d,a; }
````

指令描述：
(机器翻译)花括号创建了一组指令，主要用于定义函数体。花括号还提供了一种确定变量作用域的机制:在作用域中声明的任何变量在作用域之外都不可用。

注意事项：
1. 所有PTX版本均支持
2. 所有架构均支持

#### 9.7.11.2. Control Flow Instructions: @
判断执行

````
@{!}p    instruction;

// example
setp.eq.f32  p,y,0;     // is y zero?
@!p div.f32      ratio,x,y  // avoid division by zero

@q  bra L23;                // conditional branch
````

指令描述：
条件为True的线程执行指令，False不执行

注意事项：
1. 所有PTX版本均支持
2. 所有架构均支持

#### 9.7.11.3. Control Flow Instructions: bra
跳转到目标分支并执行

````
@p   bra{.uni}  tgt;           // tgt is a label
     bra{.uni}  tgt;           // unconditional branch
     
// 等效C代码
if (p) {
    pc = tgt;
}

// example
bra.uni  L_exit;    // uniform unconditional jump
@q  bra      L23;   // conditional branch
````

指令描述：
在目标处继续执行。根据条件判断是否跳转。分支目标必须是一个标签。
`bra.uni`保证是非发散的(non-divergent)，即即当前在warp中执行此指令的所有活动线程的判断条件和目标跳转分支是一样的。

注意事项：
1. 所有PTX版本均支持
2. 所有架构均支持

#### 9.7.11.4. Control Flow Instructions: brx.idx
根据index进行目标分支跳转

````
@p    brx.idx{.uni} index, tlist;
      brx.idx{.uni} index, tlist;
      
// 等效C代码
if (p) {
    if (index < length(tlist)) {
      pc = tlist[index];
    } else {
      pc = undefined;
    }
}

// example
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
````

指令描述：
index是一个`.u32`的寄存器，`tlist`操作数必须带有`.branchtargets`标签，且必须在使用之前，在函数内部被定义。
别的都和`bra`指令一样，可以理解为是switch

注意事项：
1. PTX 6.0以上支持
2. `sm_30`以上架构支持

#### 9.7.11.5. Control Flow Instructions: call
调用函数

````
// direct call to named function, func is a symbol
call{.uni} (ret-param), func, (param-list);
call{.uni} func, (param-list);
call{.uni} func;

// indirect call via pointer, with full list of call targets
call{.uni} (ret-param), fptr, (param-list), flist;
call{.uni} fptr, (param-list), flist;
call{.uni} fptr, flist;

// indirect call via pointer, with no knowledge of call targets
call{.uni} (ret-param), fptr, (param-list), fproto;
call{.uni} fptr, (param-list), fproto;
call{.uni} fptr, fproto;

// example
// examples of direct call
    call     init;    // call function 'init'
    call.uni g, (a);  // call function 'g' with parameter 'a'
@p  call     (d), h, (a, b);  // return value into register d

// call-via-pointer using jump table
.func (.reg .u32 rv) foo (.reg .u32 a, .reg .u32 b) ...
.func (.reg .u32 rv) bar (.reg .u32 a, .reg .u32 b) ...
.func (.reg .u32 rv) baz (.reg .u32 a, .reg .u32 b) ...

.global .u32 jmptbl[5] = { foo, bar, baz };
      ...
@p    ld.global.u32  %r0, [jmptbl+4];
@p    ld.global.u32  %r0, [jmptbl+8];
      call  (retval), %r0, (x, y), jmptbl;

// call-via-pointer using .calltargets directive
.func (.reg .u32 rv) foo (.reg .u32 a, .reg .u32 b) ...
.func (.reg .u32 rv) bar (.reg .u32 a, .reg .u32 b) ...
.func (.reg .u32 rv) baz (.reg .u32 a, .reg .u32 b) ...
      ...
@p    mov.u32  %r0, foo;
@q    mov.u32  %r0, baz;
Ftgt: .calltargets foo, bar, baz;
      call  (retval), %r0, (x, y), Ftgt;

// call-via-pointer using .callprototype directive
.func dispatch (.reg .u32 fptr, .reg .u32 idx)
{
...
Fproto: .callprototype _ (.param .u32 _, .param .u32 _);
      call  %fptr, (x, y), Fproto;
...
````

指令描述：
1. `call`指令会存储下一条指令的地址，所以执行完成之后会返回函数调用点接着执行吓一跳指令。
2. `call`指令默认加沙是线程发散的，除非`.uni`后缀被标注
3. 对于直接调用，调用的`func`必须是有效的函数名。
4. 对于间接调用，`fptr`函数指针必须是一个被寄存器持有的地址。输入参数是可选的，参数必须的寄存器、立即常数或者在`.param`空间的变量，参数是传值的。
5. 间接调用需要额外的操作数，`flist`或`fproto`，前者需要给出一个完成的潜在调用目标的列表，这样优化后端就可以更优化，后者的情况是，完整的潜在调用目标是未知的，只给出了通用的函数原型，并且调用必须遵守ABI的调用约定。
6. `flist`可以是包含多个函数名的函数指针数组，也可以是带有`.calltargets`的标签。两种情况下`flist`里面都是持有函数指针的寄存器，调用操作数根据`flist`所指示的函数的类型签名进行类型检查。
7. fproto操作数是`.callprototype`的标签，调用操作数根据原型进行类型检查，代码生成将遵循ABI调用约定。如果调用的函数与原型不匹配，则行为未定义。
8. 调用表可以在模块作用域或局部作用域，在常量或全局状态空间中声明。`.calltargets`和`.callprototype`指令必须在函数体中声明。所有函数必须在调用表初始化器或`.calltargets`指令中引用之前声明。

注意事项：
1. PTX 2.1以上全部支持
2. `sm_20`以上架构全部支持

#### 9.7.11.6. Control Flow Instructions: ret
从调用函数返回值到指令中

````
ret{.uni};

// example
    ret;
@p  ret;
````

指令描述：
1. 将执行返回到调用者的环境。有发散的情况下返回会挂起线程，直到所有线程都准备好返回给调用者。这允许多个不同的ret指令。
2. 除非`.uni`被标注，否则默认发散

注意事项：
1. 所有PTX版本均支持
2. 所有架构均支持

#### 9.7.11.7. Control Flow Instructions: exit
终止一个线程

````
exit;

// example
    exit;
@p  exit;
````

指令描述：
当线程退出时，将检查等待所有线程的barrier，以查看退出的线程是否是唯一尚未进入`barrier.cta`或`barrier.cluster`。如果退出的线程占用了barrier，则释放barrier。

注意事项：
1. 所有PTX版本均支持
2. 所有架构均支持


### 9.7.12. Parallel Synchronization and Communication Instructions
并行同步和通信的相关指令

#### 9.7.12.1. Parallel Synchronization and Communication Instructions: bar, barrier
栅栏同步指令

````
barrier{.cta}.sync{.aligned}      a{, b};
barrier{.cta}.arrive{.aligned}    a, b;

barrier{.cta}.red.popc{.aligned}.u32  d, a{, b}, {!}c;
barrier{.cta}.red.op{.aligned}.pred   p, a{, b}, {!}c;

bar{.cta}.sync      a{, b};
bar{.cta}.arrive    a, b;

bar{.cta}.red.popc.u32  d, a{, b}, {!}c;
bar{.cta}.red.op.pred   p, a{, b}, {!}c;

.op = { .and, .or };

// example
// Use bar.sync to arrive at a pre-computed barrier number and
// wait for all threads in CTA to also arrive: 
    st.shared [r0],r1;  // write my result to shared memory
    bar.cta.sync  1;    // arrive, wait for others to arrive
    ld.shared r2,[r3];  // use shared results from other threads

// Use bar.sync to arrive at a pre-computed barrier number and 
// wait for fixed number of cooperating threads to arrive:
    #define CNT1 (8*12) // Number of cooperating threads

    st.shared [r0],r1;     // write my result to shared memory
    bar.cta.sync  1, CNT1; // arrive, wait for others to arrive
    ld.shared r2,[r3];     // use shared results from other threads

// Use bar.red.and to compare results across the entire CTA: 
    setp.eq.u32 p,r1,r2;         // p is True if r1==r2
    bar.cta.red.and.pred r3,1,p; // r3=AND(p) forall threads in CTA

// Use bar.red.popc to compute the size of a group of threads 
// that have a specific condition True: 
    setp.eq.u32 p,r1,r2;         // p is True if r1==r2
    bar.cta.red.popc.u32 r3,1,p; // r3=SUM(p) forall threads in CTA

/* Producer/consumer model. The producer deposits a value in
 * shared memory, signals that it is complete but does not wait
 * using bar.arrive, and begins fetching more data from memory. 
 * Once the data returns from memory, the producer must wait 
 * until the consumer signals that it has read the value from
 * the shared memory location. In the meantime, a consumer 
 * thread waits until the data is stored by the producer, reads 
 * it, and then signals that it is done (without waiting).
 */
    // Producer code places produced value in shared memory.
    st.shared   [r0],r1;
    bar.arrive  0,64;
    ld.global   r1,[r2];
    bar.sync    1,64;
    ...

    // Consumer code, reads value from shared memory
    bar.sync   0,64;
    ld.shared  r1,[r0];
    bar.arrive 1,64;
    ...

    // Examples of barrier.cta.sync
    st.shared         [r0],r1;
    barrier.cta.sync  0;
    ld.shared         r1, [r0];
````

指令描述：
1. CTA中同步通信栅栏，每个CTA实例中有16个栅栏，编号为`0....15`
2. `barrier{.cta}`指令可以被CTA中的线程使用。操作数`a`、`b`和`d`的类型为`.u32`，操作数`p`和`c`是条件寄存器。
3. 操作数`a`表示选择的是哪个barrier，操作数`b`则是表明这个barrier同步多少个线程，如果`b`没有标注，则默认所有CTA中的线程都在barrier中，当`b`标注是，其值必须是warp size的整数倍，对于`barrier{.cta}.arrive`指令，线程数不能为0
4. `barrier{.cta}.red`和`barrier{.cta}.sync`指令会等待barrier中所有其他warp未退出的线程完成。`barrier{.cta}.arrive`则不会等待其他参与的warps
5. 当barrier完成时，等待的线程将立即重新启动，并且重新初始化barrier，以便可以立即重用它
6. `barrier{.cta}.arrive`只保证之前的内存访问被执行，但不保证执行完成，而另外两个的话会保证完成
7. `barrier{.cta}.red`指令会额外进行多线程的归约操作，`c`则对应每个线程的判断符。
8. `barrier{.cta}.red`对应的reduce操作有，`.popc`会返回barrier中线程判断符为True的个数，`.and`和`.or`则是所有的线程判断符取与和或
9. `barrier{.cta}指令有可选的`.aligned`标识符，如果被标注，则表示CTA中所有的线程都将执行`barrier{.cta}`操作
10. 不同的warp会执行`barrier{.cta}`的不同部分，这些barrier都使用同样的barrier name和线程数。
11. 要避免一个warp执行比预期更多的`barrier{.cta}`指令，如：arrive之后又跟了同一个barrier的别的操作
12. 同一个barrier上，`red`不应该和`sync`或`arrive`指令混合使用
13. `bar{.cta}.sync`等效于`barrier{.cta}.sync.aligned`, `bar{.cta.arrive}`等效于`barrier{.cta}.arrive.aligned`，`bar{.cta}.red`等效于`barrier{.cta}.red.aligned`

注意事项：
1. `.cta`标注符在PTX 7.8引入，其余的特性均在PTX 6.0以上支持
2. `sm_30`以上架构支持所有特性

#### 9.7.12.2. Parallel Synchronization and Communication Instructions: bar.warp.sync
warp中的线程同步

````
bar.warp.sync      membermask;

// example
  st.shared.u32 [r0],r1;         // write my result to shared memory
  bar.warp.sync  0xffffffff;     // arrive, wait for others to arrive
  ld.shared.u32 r2,[r3];         // read results written by other threads
````

指令描述：
1. 该指令会同步`membermask`中标注的线程id，没有在mask中标注的线程，同步结果是未定义的

注意事项：
1. PTX 6.0以上支持
2. `sm_30`以上支持

#### 9.7.12.3. Parallel Synchronization and Communication Instructions: barrier.cluster
cluster中的线程同步

````
barrier.cluster.arrive{.aligned};
barrier.cluster.wait{.aligned};

// example
// use of arrive followed by wait
ld.shared::cluster.u32 r0, [addr];
barrier.cluster.arrive.aligned;
...
barrier.cluster.wait.aligned;
st.shared::cluster.u32 [addr], r1;
````

指令表述：
1. 基本和`barrier{.cta}`的用法定义类似，只不过作用范围到了cluster中

注意事项：
1. PTX 7.8以上支持
2. `sm_90`以上支持

#### 9.7.12.4. Parallel Synchronization and Communication Instructions: membar/fence
强制内存操作的顺序

````
fence{.sem}.scope;
fence.proxy.proxykind;
membar.level;
membar.proxy.proxykind;

.sem       = { .sc, .acq_rel };
.scope     = { .cta, .cluster, .gpu, .sys };
.level     = { .cta, .gl, .sys };
.proxykind = { .alias };

// example
membar.gl;
membar.cta;
membar.sys;
fence.sc;
fence.sc.cluster;
fence.proxy.alias;
membar.proxy.alias;
````

指令描述：
1. `membar`指令保证了该线程先前的内存访问指令在标注的`level`中已经执行，且保证执行顺序在`membar`指令之后的内存操作前面。level标注主要用于对执行顺序敏感的线程集合。
2. `fence`指令用于建立内存访问之间的顺序，这个为了保证缓存一致性level标注主要用于对执行顺序敏感的线程集合。
3. `fecn.acq_rel`是一个轻量化的fence，对于大多数的内存同步操作已经足够用了。与多个内存操作组合的例子，可以参考前文内存一致性中的`acquire`和`release`字段，如果`.sem`标注符确实，则默认为`.acq_rel`
4. `fence.sc`是一个更慢一些的fence，以牺牲性能为代价，其可以恢复顺序一致性(sequential consistency)
5. fence实例总是通过在运行时确定的每个作用域形成一个总顺序来同步。这个总顺序可以被程序中的其他同步进一步约束。
6. 在`sm_70`以上的架构，`membar`和`fence.sc`是等价的，`membar`对应的level`cta`、`gl`和`sys`对应于`fence`的`cta`、`gpu`和`sys`
7. `membar.proxy`和`fence.proxy`指令建立了通过不不同代理触发的访存事务的顺序，代理的类型使用`.proxykind`来指示，`.alias`作为proxykind表示指向相同内存未知的虚拟别名地址。
8. `sm_70`以上架构，`membar.proxy`和`fence.proxy`是等价的

注意事项：
1. `.proxy`在PTX 7.5以上支持，`.cluster`在PTX 7.8以上，其余特性PTX 6.0以上即可
2. `membar.proxy`需要`sm_60`以上，`fence.proxy`需要`sm_70`以上，`.cluster`需要`sm_90`以上，其用的`sm_20`以上即可

#### 9.7.12.5. Parallel Synchronization and Communication Instructions: atom
基于线程之间通信的原子归约操作

````
atom{.sem}{.scope}{.space}.op{.level::cache_hint}.type d, [a], b{, cache-policy};
atom{.sem}{.scope}{.space}.op.type d, [a], b, c;

atom{.sem}{.scope}{.space}.cas.b16 d, [a], b, c;

atom{.sem}{.scope}{.space}.add.noftz{.level::cache_hint}.f16     d, [a], b{, cache-policy};
atom{.sem}{.scope}{.space}.add.noftz{.level::cache_hint}.f16x2   d, [a], b{, cache-policy};

atom{.sem}{.scope}{.space}.add.noftz{.level::cache_hint}.bf16    d, [a], b{, cache-policy};
atom{.sem}{.scope}{.space}.add.noftz{.level::cache_hint}.bf16x2  d, [a], b{, cache-policy};

.space =              { .global, .shared{::cta, ::cluster} };
.sem =                { .relaxed, .acquire, .release, .acq_rel };
.scope =              { .cta, .cluster, .gpu, .sys };

.op =                 { .and, .or, .xor,
                        .cas, .exch,
                        .add, .inc, .dec,
                        .min, .max };
.level::cache_hint =  { .L2::cache_hint };
.type =               { .b32, .b64, .u32, .u64, .s32, .s64, .f32, .f64 };

// 伪代码
atomic {
    d = *a;
    *a = (operation == cas) ? operation(*a, b, c)
                            : operation(*a, b);
}
where
    inc(r, s)  = (r >= s) ? 0 : r+1;
    dec(r, s)  = (r==0 || r > s)  ? s : r-1;
    exch(r, s) =  s;
    cas(r,s,t) = (r == s) ? t : r;
    
// example
atom.global.add.s32  d,[a],1;
atom.shared::cta.max.u32  d,[x+4],0;
@p  atom.global.cas.b32  d,[p],my_val,my_new_val;
atom.global.sys.add.u32 d, [a], 1;
atom.global.acquire.sys.inc.u32 ans, [gbl], %r0;
atom.add.noftz.f16x2 d, [a], b;
atom.add.noftz.f16   hd, [ha], hb;
atom.global.cas.b16  hd, [ha], hb, hc;
atom.add.noftz.bf16   hd, [a], hb;
atom.add.noftz.bf16x2 bd, [b], bb;
atom.add.shared::cluster.noftz.f16   hd, [ha], hb;

atom.global.cluster.relaxed.add.u32 d, [a], 1;

createpolicy.fractional.L2::evict_last.b64 cache-policy, 0.25;
atom.global.add.L2::cache_hint.s32  d, [a], 1, cache-policy;
````

指令描述：
1. 通过原子操作读取`a`处的原视值到目标寄存器`d`中，然后对`a`中的原视值和`b`进行归约操作，存储归约结果到`a`并改写原始值
2. 原子操作只能用于`.global`和`.shared`内存空间中的generic address，如果`.shared`内存空间中没有更多的子标注符，默认是`::cta`
3. 如果`.sem`标注符确实，则默认`.relaxed`
4. `.scope`标注符表示可以被原子操作的内存同步影响的所有线程的集合，如果确实，则默认`.gpu`
5. 当两个原子操作作用域相交的时候，两个原子操作也会原子地执行。有点绕，我理解大致就是可以视为一整个原子操作，内部的多个操作都是保证了严格的原子性。
6. 当原子操作在访问`.fp16x2`和`.bf16x2`的时候。不保证只通过一次32-bit访存事务来访问，换句话说，有可能会分成两次16-bit访存来完成
7. 在`sm_6x`的或更早的架构上，在`.shared`内存空间上的原子操作，其原子性是不保证的，需要程序员自己添加barrier等操作来保证。一句话，这种时候能不用就不用
8. 位运算支持`.and`、`.or`、`.xor`、`.cas`(compare and swap)和`.exch`(exchange)
9. 整形运算包括`.add`、`.min`、`.max`、`.inc`、`.dec`，其中`.inc`和`.dec`操作返回值区间位[0,b]，具体操作见前边伪代码
10. `atom.add.f32`使用nearest even的舍入模式。当前该指令的实现，在global memory上会将非正常值刷新为带符号位的0,而在shared memory上则不会刷新
11. `atom.add.f16`, `atom.add.f16x2`, `atom.add.bf16`以及`atom.add.bf16x2`需要`.noftz`的标注符，他会保存input和result的非正常值，且不会将其刷新位0
12. cache-hint相关标注符与前文ld\st指令的一样

注意事项：
1. `atom.add.noftz.bf16`，`atom.add.noftz.bf16x2`，`.cluster`相关指令均在PTX 7.8引入，`.level::cache_hint`在PTX 7.4引入，其余的PTX 6.3以上均支持
2. `atom.add.noftz.f16`，`atom.cas.b16`需要`sm_70`以上，`.level::cache_hint`需要`sm_80`， bf16和cluster相关的指令需要`sm_90`以上支持，其余的`sm_60`以上均支持

#### 9.7.12.6. Parallel Synchronization and Communication Instructions: red
global、shared memory上的归约操作

````
red{.sem}{.scope}{.space}.op{.level::cache_hint}.type          [a], b{, cache-policy};
red{.sem}{.scope}{.space}.add.noftz{.level::cache_hint}.f16    [a], b{, cache-policy};
red{.sem}{.scope}{.space}.add.noftz{.level::cache_hint}.f16x2  [a], b{, cache-policy};
red{.sem}{.scope}{.space}.add.noftz{.level::cache_hint}.bf16 
                                                      [a], b {, cache-policy};
red{.sem}{.scope}{.space}.add.noftz{.level::cache_hint}.bf16x2
                                                      [a], b {, cache-policy};

.space =              { .global, .shared{::cta, ::cluster} };
.sem =                {.relaxed, .release};
.scope =              {.cta, .cluster, .gpu, .sys};

.op =                 { .and, .or, .xor,
                        .add, .inc, .dec,
                        .min, .max };
.level::cache_hint =  { .L2::cache_hint };
.type =               { .b32, .b64, .u32, .u64, .s32, .s64, .f32, .f64 };

// 伪代码
*a = operation(*a, b);

where
    inc(r, s) = (r >= s) ? 0 : r+1;
    dec(r, s) = (r==0 || r > s)  ? s : r-1;
    
// example
red.global.add.s32  [a],1;
red.shared::cluster.max.u32  [x+4],0;
@p  red.global.and.b32  [p],my_val;
red.global.sys.add.u32 [a], 1;
red.global.acquire.sys.add.u32 [gbl], 1;
red.add.noftz.f16x2 [a], b;
red.add.noftz.bf16   [a], hb;
red.add.noftz.bf16x2 [b], bb;
red.global.cluster.relaxed.add.u32 [a], 1;
red.shared::cta.min.u32  [x+4],0;

createpolicy.fractional.L2::evict_last.b64 cache-policy, 0.25;
red.global.and.L2::cache_hint.b32 [a], 1, cache-policy;
````

指令描述：
这部分的操作和前文的`barrier.red`指令基本是一致的，不赘述了

注意事项：
1. 各个子标注符的支持情况和`atom`指令一致

#### 9.7.12.7. Parallel Synchronization and Communication Instructions: vote (deprecated)
被弃用了就先省略了

#### 9.7.12.8. Parallel Synchronization and Communication Instructions: vote.sync
线程组内进行投票？vote该怎么正确理解？

````
vote.sync.mode.pred  d, {!}a, membermask;
vote.sync.ballot.b32 d, {!}a, membermask;  // 'ballot' form, returns bitmask

.mode = { .all, .any, .uni };

// example
vote.sync.all.pred    p,q,0xffffffff;
vote.sync.ballot.b32  r1,p,0xffffffff;  // get 'ballot' across warp
````

指令描述：
1. `vote.sync`指令会使执行线程等待`membermask`中所有未退出的线程执行`vote.sync`，在恢复执行之前，使用相同的限定符和`membermask`来执行`vote.sync`
2. 操作数`membermask`是一个32-bit的数，每个Bit位对应每个线程的lane id，操作数`a`是一个判断寄存器
3. 在`mode`情况下，该指令会执行原判断操作数在所有`membermask`未退出线程中间进行归约操作。目标操作数的判断值在`membermask`中所有线程是一样的(目标值广播)
4. 归约模式有：
   1. `.all`: 如果`membermask`中所有未退出的线程判断符均为True，则返回True。Negate the source predicate to compute `.none`，原文这句话没太理解。
   2. `.any`: 如果`membermask`中部分线程是True，则返回True。 Negate the source predicate to compute `.not_all`
   3. `.uni`: 如果`membermask`中所有未退出的线程有相同的判断符，则为True。 Negating the source predicate also computes `.uni`
5. 在`ballot`情况下，目标操作数`d`是一个`.b32`的寄存器。在这个模式下，`vote.sync.ballot.b32`就算是直接将`membermask`中的线程对应的判断符拷贝到`d`对应的bit位中，没有在`membermask`中的线程，对应的`d`中bit位默认位0

注意事项：
1. PTX 6.0以上支持
2. `sm_30`以上架构

#### 9.7.12.9. Parallel Synchronization and Communication Instructions: match.sync
在warp中广播并比较一个值

````
match.any.sync.type  d, a, membermask;
match.all.sync.type  d[|p], a, membermask;

.type = { .b32, .b64 };

// example
match.any.sync.b32    d, a, 0xffffffff;
match.all.sync.b64    d|p, a, mask;
````

指令描述：
1. `match.sync`指令会在`membermask`的所有未退出的线程中，广播并比较操作数`a`的值，然后设置目标操作数`d`。可选的操作数`p`是基于选择的模式而定
2. 操作数`a`和`d`都是`.b32`类型
3. 对应的模式有：
   1. `.all`: 如果`membermask`中所有未退出的线程都有相同的`a`值，那么`d`设置为未退出线程对应的mask而可选的`p`会被设置为True，否则`d`为0，`p`为False。
   2. `.any`:  如果`membermask`中所有未退出的线程都有相同的`a`值，那么`d`设置为未退出线程对应的mask。
4. 如果执行线程不在`membermask`中，则`match.sync`的行为未定义

注意事项：
1. PTX 6.0以上支持
2. `sm_70`以上支持

#### 9.7.12.10. Parallel Synchronization and Communication Instructions: activemask
查询一个warp中活跃的线程(active threads)

````
activemask.b32 d;

// example
activemask.b32  %r1;
````

指令描述：
1. 目标操作数`d`是一个32-bit的寄存器，里面的bit位对应lane id
2. 活动线程将对应的bit位结果mask标注为1，退出、不活动或判断关闭(predicated-off)的线程将对应的bit位结果mask标注为1。

注意事项：
1. PTX 6.2以上支持
2. `sm_30`以上架构支持

#### 9.7.12.11. Parallel Synchronization and Communication Instructions: redux.sync
在一个warp中，对每个判断活跃的线程中进行归约操作

````
redux.sync.op.type dst, src, membermask;
.op   = {.add, .min, .max}
.type = {.u32, .s32}

redux.sync.op.b32 dst, src, membermask;
.op   = {.and, .or, .xor}

// example
.reg .b32 dst, src, init, mask;
redux.sync.add.s32 dst, src, 0xff;
redux.sync.xor.b32 dst, src, mask;
````

指令描述：
1. `redux.sync`指令会对`membermask`中所有未退出的线程进行对应的归约操作`.op`，源操作数位32-bit寄存器，结果会被写入32-bit的目标寄存器。
2. `.add`操作结果会被阶段到32-bit
3. 注意该指令是应用于一个warp内，而非整个CTA

注意事项：
1. PTX 7.0以上支持
2. `sm_80`以上架构支持

#### 9.7.12.12. Parallel Synchronization and Communication Instructions: griddepcontrol
依赖的线程网格(dependent grids)的控制执行

````
griddepcontrol.action;

.action   = { .launch_dependents, .wait }

// example
griddepcontrol.launch_dependents;
griddepcontrol.wait;
````

指令描述：
1. `griddepcontrol`指令允许依赖的线程网格和runtime阶段预设的线程网格，来控制执行，有如下的两种方式：
   1. `.lauch_dependents`标识符，（原文一大段话硬是没太看懂，先不管了，后面再来填坑吧）。。
   2. `.wait`标识符等待当前所有预设的线程网格完成执行，并且所有的内存操作都被执行完成并且对当前网格可见。
2. 如果预设的线程网格使用了`griddepcontrol.launch_dependents`，那么依赖的网格必须使用`griddepcontrol.wait`来确保正确的函数执行。

注意事项：
1. PTX 7.8以上支持
2. `sm_90`以上架构支持

#### 9.7.12.13. Parallel Synchronization and Communication Instructions: mbarrier
`mbarrier`是一个在shared memory中创建的屏障，其支持
1. 同步一个CTA中的任意线程子集
2. 等待被`cp.async`初始化的异步操作完成，并且使他们的结果对其余线程可见

一个`mbarrier`对象是一个内存中的黑盒对象可以通过如下两个指令来初始化和释放：
1. `mbarrier.init`
2. `mbarrier.inval`

其中`mbarrier`对象支持的操作有：
1. `mbarrier.arrive`
2. `mbarrier.arrive_drop`
3. `mbarrier.test_wait`
4. `mbarrier.try_wait`
5. `mbarrier.pending_count`
6. `cp.async.mbarrier.arrive`

`mbarrier.init`之前所有的操作都是未定义行为，和`bar{.cta}`、`barrier{.cta}`指令每个CTA只能访问最大限制数目的barrier不同，`mbarrier`对象是通过最大可用shared memory size来定义和限制的。

`mbarrier`中的操作能让线程在arrival和waiting for completation之间做一些有用的工作。

##### 9.7.12.13.1. Size and alignment of mbarrier object
一个黑盒的`mbarrier`对象会持续最终如下的信息：
1. 当前mbarrier对象所处的阶段
2. 当前mbarrier对象所处阶段中，pending arrival的数量
3. 下一个mbarrier对象阶段中，expected arrival的数量

一个mbarrier对象处理过程是一个串行的阶段，每个阶段通过线程执行一系列期望的arrive-on操作来定义，pending arrival和expected arrival的数量在[1, 2^20 - 1]这个区间

##### 9.7.12.13.4. Phase of the mbarrier object
一个mbarrier对象的阶段是指，该对象有多少次被用于同步线程和执行`cp.sync`操作。在每个阶段中，线程在程序中执行顺序未：
1. arrive-on操作取完成当前的阶段
2. test_wait\try_wait操作取检查当前阶段是否完成

一个mbarrier对象会在完成当前阶段时被重新初始化，并立即被下一个阶段所使用。当前阶段未完成且所有之前的阶段均已完成。

对于每个阶段的mbarrier对象，至少有一个test_wait或者try_wait操作必须被执行，该指令会向`waitComplete`返回一个`True`，在后续阶段执行arrive-on操作之前。

##### 9.7.12.13.5. Arrive-on operation on mbarrier object
在一个mbarrier对象上，一个带有可选数量参数的arrive-on操作，包含如下两步：
1. `mbarrier signalling`: 在执行线程缩在的mbarrier对象上，发射执行线程的到达信号或者异步拷贝操作的完成信号。因此，待处理的到达计数按count递减。如果未指定count参数，则默认为1。
2. `mbarrier completing the current phase`: 如果待处理的数量变为0，则mbarrier对象完成了当前阶段并转向下一个阶段，到达技术也被重新初始化为期望的数。

##### 9.7.12.13.6. Parallel Synchronization and Communication Instructions: mbarrier.init
初始化一个`mbarrier`对象

````
mbarrier.init{.shared{::cta}}.b64 [addr], count;

// example
.shared .b64 shMem, shMem2;
.reg    .b64 addr;
.reg    .b32 %r1;

cvta.shared.u64          addr, shMem2;
mbarrier.init.b64        [addr],   %r1;
bar.cta.sync             0;
// ... other mbarrier operations on addr

mbarrier.init.shared::cta.b64 [shMem], 12;
bar.sync                 0;
// ... other mbarrier operations on shMem
````

指令描述：
1. `mbarrier.init`指令，在给定的地址操作数`addr`上初始化一个`mbarrier`对象，并且伴随一个`.u32`的操作数`count`，其范围必须在[1, 2^20 - 1]的区间内。
2. 初始化`mbarrier`对象包含如下步骤：
   1. 初始化当前阶段为0
   2. 初始化预期的到达数为`count`
   3. 初始化未到达数位`count`
3. 如果没有标注内存空间，则使用generic address，如果`addr`地址并没有落在`.shared::cta`内存范围内，则行为未定义。
4. 寻址操作参考6.4.1章节，对齐尺寸参考9.7.12.13.1章节

注意事项：
1. PTX 7.0以上支持， `::cta`在7.8以上支持
2. `sm_80`以上架构支持

##### 9.7.12.13.7. Parallel Synchronization and Communication Instructions: mbarrier.inval
使`mbarrier`目标无效

````
mbarrier.inval{.shared{::cta}}.b64 [addr];

// example
.shared .b64 shmem;
.reg    .b64 addr;
.reg    .b32 %r1;
.reg    .pred t0;

// Example 1 :
bar.sync                      0;
@t0 mbarrier.init.b64     [addr], %r1;
// ... other mbarrier operations on addr
bar.sync                      0;
@t0 mbarrier.inval.b64    [addr];


// Example 2 :
bar.cta.sync                  0;
mbarrier.init.shared.b64           [shmem], 12;
// ... other mbarrier operations on shmem
bar.cta.sync                  0;
@t0 mbarrier.inval.shared.b64      [shmem];

// shmem can be reused here for unrelated use :
bar.cta.sync                  0;
st.shared.b64                      [shmem], ...;

// shmem can be re-initialized as mbarrier object :
bar.cta.sync                  0;
@t0 mbarrier.init.shared.b64       [shmem], 24;
// ... other mbarrier operations on shmem
bar.cta.sync                  0;
@t0 mbarrier.inval.shared::cta.b64 [shmem];
````

指令描述：
1. `mbarrier.inval`指令，使位于`addr`中的mbarrier对象无效
2. 在mbarrier对象所在内存地址被用在其他地方之前，必须先将其释放
3. 除了`mbarrier.init`之外，操作一块被废除的mbarrier都是未定义行为
4. 寻指空间、寻址操作、地址对齐尺寸与`mbarrier.init`指令要求一致

注意事项：
1. PTX 7.0以上支持， `::cta`在7.8以上支持
2. `sm_80`架构以上支持

##### 9.7.12.13.8. Parallel Synchronization and Communication Instructions: mbarrier.arrive
在mbarrier对象上执行`arrive-on`操作

````
mbarrier.arrive{.shared{::cta}}.b64 state, [addr]{, count};
mbarrier.arrive.noComplete{.shared{::cta}}.b64 state, [addr], count;

// example
.reg .b32 cnt;
.reg .b64 %r<3>, addr;
.shared .b64 shMem, shMem2;

cvta.shared.u64          addr, shMem2;

mbarrier.arrive.shared.b64      %r0, [shMem];
mbarrier.arrive.shared::cta.b64 %r0, [shMem2];
mbarrier.arrive.noComplete.b64  %r1, [addr], 2;
mbarrier.arrive.b64             %r2, [addr], cnt;
````

指令描述：
1. 线程会在mbarrier对象的指定地址`addr`处执行一个arrive-on操作
2. 如果没有明确的状态空间则generic addressing会被使用
3. 如果`addr`标注的地址没有落在`.shared::cta`地址空间中，则行为未定义
4. 寻指空间、寻址操作、地址对齐尺寸与`mbarrier.init`指令要求一致

注意事项：
1. 需要`sm_80`以上架构
2. `count`参数不带`.noComplete`的使用，需要`sm_90`以上架构
3. 下划线`_`表示目的操作数在PTX 7.1被引入
4. `.shared::cta`用法在PTX 7.8被引入

##### 9.7.12.13.9 arallel Synchronization and Communication Instructions: mbarrier.arrive_drop
减少mbarrier对象的期望计数并执行arrive-on操作。

```
mbarrier.arrive_drop{.shared{::cta}}.b64 state, [addr]{, count};
mbarrier.arrive_drop.noComplete{.shared{::cta}}.b64 state, [addr], count;

.reg .b32 cnt;
.reg .b64 %r1;
.shared .b64 shMem;

// Example 1
@p mbarrier.arrive_drop.shared.b64 _, [shMem];
@p exit;
@p2 mbarrier.arrive_drop.noComplete.shared.b64 _, [shMem], %a;
@p2 exit;
..
@!p mbarrier.arrive.shared.b64   %r1, [shMem];
@!p mbarrier.test_wait.shared.b64  q, [shMem], %r1;

// Example 2
mbarrier.arrive_drop.shared::cta.b64     _, [addr], cnt;
```

指令描述：
1. 当线程执行 `mbarrier.arrive_drop` 在指定地址操作数 `addr` 的 `mbarrier` 对象位置时，会执行以下步骤：
   1. 将 `mbarrier` 对象的预期到达计数减少指定的 32 位整数操作数 `count` 的值。如果未指定 `count`，则默认为 1。
   2. 在 `mbarrier` 对象上执行 arrive-on 操作。操作数 `count` 指定 arrive-on 操作的 `count` 参数。
2. 如果未指定状态空间，则使用通用寻址（Generic Addressing）
3. 如果指定的地址 addr 不在 .shared::cta 状态空间内，则行为未定义
4. 支持的寻址模式遵循"Addresses as Operands"中的描述
5. 地址对齐要求遵循"Size and alignment of mbarrier object"中的描述
6. 带有 `.noComplete` 限定符的 mbarrier.arrive_drop 不得完成 `mbarrier`，否则行为未定义
7. `count` 操作数的值必须在"Contents of the mbarrier object"中指定的范围内

注意事项:
1. 对于 `sm_8x` 架构，当指定 `count` 参数时，必须使用 `.noComplete` 修饰符.
2. 想要退出或选择不参与 arrive-on 操作的线程可以使用 `mbarrier.arrive_drop` 将自己从 `mbarrier` 中移除
3. 在 PTX ISA 7.0 版本引入
4. `.shared` 上的 `::cta` 子限定符支持在 PTX ISA 7.8 版本引入
5. 不带 `.noComplete` 修饰符的 count 参数支持在 PTX ISA 7.8 版本引入

##### 9.7.12.13.10. Parallel Synchronization and Communication Instructions: cp.async.mbarrier.arrive
使mbarrier对象追踪当前线程发起的所有先前`cp.async`操作

```
cp.async.mbarrier.arrive{.noinc}{.shared{::cta}}.b64 [addr];

// Example 1: no .noinc
mbarrier.init.shared.b64 [shMem], threadCount;
....
cp.async.ca.shared.global [shard1], [gbl1], 4;
cp.async.cg.shared.global [shard2], [gbl2], 16;
....
// Absence of .noinc accounts for arrive-on from completion of prior cp.async operations.
// So mbarrier.init must only account for arrive-on from mbarrier.arrive.
cp.async.mbarrier.arrive.shared.b64 [shMem];
....
mbarrier.arrive.shared.b64 state, [shMem];

waitLoop:
mbarrier.test_wait.shared.b64 p, [shMem], state;
@!p bra waitLoop;



// Example 2: with .noinc

// Tracks arrive-on from mbarrier.arrive and cp.async.mbarrier.arrive.

// All threads participating in the mbarrier perform cp.async
mov.b32 copyOperationCnt, threadCount;

// 3 arrive-on operations will be triggered per-thread
mul.lo.u32 copyArrivalCnt, copyOperationCnt, 3;

add.u32 totalCount, threadCount, copyArrivalCnt;

mbarrier.init.shared.b64 [shMem], totalCount;
....
cp.async.ca.shared.global [shard1], [gbl1], 4;
cp.async.cg.shared.global [shard2], [gbl2], 16;
...
// Presence of .noinc requires mbarrier initalization to have accounted for arrive-on from cp.async
cp.async.mbarrier.arrive.noinc.shared.b64 [shMem]; // 1st instance
....
cp.async.ca.shared.global [shard3], [gbl3], 4;
cp.async.ca.shared.global [shard4], [gbl4], 16;
cp.async.mbarrier.arrive.noinc.shared::cta.b64 [shMem]; // 2nd instance
....
cp.async.ca.shared.global [shard5], [gbl5], 4;
cp.async.cg.shared.global [shard6], [gbl6], 16;
cp.async.mbarrier.arrive.noinc.shared.b64 [shMem]; // 3rd and last instance
....
mbarrier.arrive.shared.b64 state, [shMem];

waitLoop:
mbarrier.test_wait.shared.b64 p, [shMem], state;
@!p bra waitLoop;

```
指令描述：
1. 系统将在当前线程发起的所有先前`cp.async`操作完成时，对mbarrier对象触发arrive-on操作，该操作与`cp.async.mbarrier.arrive`指令执行异步分离
2. mbarrier对象位置由操作数`addr`指定。
3. 默认无`.noinc`修饰符，异步arrive-on操作执行卡在那，mbarrier对象的pending计数先递增1，是的当前阶段pending计数变为0
4. 递增后的pending技术不能超过mbarrier对象的限制，否则行为未定义；
5. 使用`.noinc`修饰符，会跳过pending计数的递增，需要在mbarrier对象初始化时预先考虑异步arrive-on操作的计数递减；
6. 未指定状态空间默认使用Generic Addressing，如果`addr`超出了`.shared::cta`状态空间的地址窗口，则行为未定义。
7. 操作数`addr`的寻址模式和对齐要求遵循mbarrier对象的标准规范。

注意事项：
1. 基础指令在PTX 7.0引入；
2. `.shared::cta`子限定符新增于PTX 7.8；
3. 目标架构需要`sm_80`以上。

##### 9.7.12.13.11. Parallel Synchronization and Communication Instructions: mbarrier.test_wait/mbarrier.try_wait
检测mbarrier对象是否已完成当前或直接前一阶段的同步。

```

mbarrier.test_wait{.shared{::cta}}.b64        waitComplete, [addr], state;
mbarrier.test_wait.parity{.shared{::cta}}.b64 waitComplete, [addr], phaseParity;

mbarrier.try_wait{.shared{::cta}}.b64         waitComplete, [addr], state {, suspendTimeHint};
mbarrier.try_wait.parity{.shared{::cta}}.b64  waitComplete, [addr], phaseParity {, suspendTimeHint};

// Example 1a, thread synchronization with test_wait:

.reg .b64 %r1;
.shared .b64 shMem;

mbarrier.init.shared.b64 [shMem], N;  // N threads participating in the mbarrier.
...
mbarrier.arrive.shared.b64  %r1, [shMem]; // N threads executing mbarrier.arrive

// computation not requiring mbarrier synchronization...

waitLoop:
mbarrier.test_wait.shared.b64    complete, [shMem], %r1;
@!complete nanosleep.u32 20;
@!complete bra waitLoop;

// Example 1b, thread synchronization with try_wait :

.reg .b64 %r1;
.shared .b64 shMem;

mbarrier.init.shared.b64 [shMem], N;  // N threads participating in the mbarrier.
...
mbarrier.arrive.shared.b64  %r1, [shMem]; // N threads executing mbarrier.arrive

// computation not requiring mbarrier synchronization...

waitLoop:
mbarrier.try_wait.shared.b64    complete, [shMem], %r1;
@!complete bra waitLoop;


// Example 2, thread synchronization using phase parity :

.reg .b32 i, parArg;
.reg .b64 %r1;
.shared .b64 shMem;

mov.b32 i, 0;
mbarrier.init.shared.b64 [shMem], N;  // N threads participating in the mbarrier.
...
loopStart :                           // One phase per loop iteration
    ...
    mbarrier.arrive.shared.b64  %r1, [shMem]; // N threads
    ...
    and.b32 parArg, i, 1;
    waitLoop:
    mbarrier.test_wait.parity.shared.b64  complete, [shMem], parArg;
    @!complete nanosleep.u32 20;
    @!complete bra waitLoop;
    ...
    add.u32 i, i, 1;
    setp.lt.u32 p, i, IterMax;
@p bra loopStart;


// Example 3, Asynchronous copy completion waiting :

.reg .b64 state;
.shared .b64 shMem2;
.shared .b64 shard1, shard2;
.global .b64 gbl1, gbl2;

mbarrier.init.shared.b64 [shMem2], threadCount;
...
cp.async.ca.shared.global [shard1], [gbl1], 4;
cp.async.cg.shared.global [shard2], [gbl2], 16;

// Absence of .noinc accounts for arrive-on from prior cp.async operation
cp.async.mbarrier.arrive.shared.b64 [shMem2];
...
mbarrier.arrive.shared.b64 state, [shMem2];

waitLoop:
mbarrier.test_wait.shared::cta.b64 p, [shMem2], state;
@!p bra waitLoop;
```

指令描述：
1. 操作类型分为`test_wait`非阻塞检测和`try_wait`潜在阻塞检测，其中非阻塞检测会立即返回检测结果，不暂停当前线程。潜在阻塞检测则时若干同步未完成，线程可能被挂起，挂起时间上限由系统或`suspendTimeHint`控制。
2. 检测条件，`state`参数，由同一mbarrier对象的`mbarrier.arrive`指令在当前\前一阶段返回值指定。
3. 检测条件，'phaseParity'参数，通过奇偶阶段(0表示偶阶段，1表示奇阶段)表示需检测的阶段。
4. 仅支持检测：当前未完成阶段(waitComplete=FALSE)和直接前一阶段(waitComplete=TRUE);
5. 已完成阶段内，所有参与线程在`mbarrier.arrive`前发起的内存访问均对当前线程可见；所有`cp.async.mbarrier.arrive`前发起的异步内存操作已完成并可见；
6. 检测后发起的内存操作，对于其他参与线程在`mbarrier.arrive`前执行的访问，不可见。
7. 地址空间约束同上一小节。

注意事项：
1. `test_wait`基础指令引入于PTX 7.0，`.parity`修饰符新增于PTX 7.1;
2. `try_wait`及`.shared::cta`子限定符支持新增于PTX 7.8;
3. `test_wait`需‌`sm_80`及以上‌，`try_wait`需`sm_90`及以上‌。

##### 9.7.12.13.13. Parallel Synchronization and Communication Instructions: mbarrier.pending_count
从mbarrier的‌不透明状态值‌中查询待处理的到达计数。

```
mbarrier.pending_count.b64 count, state;

// example
.reg .b32 %r1;
.reg .b64 state;
.shared .b64 shMem;

mbarrier.arrive.noComplete.b64 state, [shMem], 1;
mbarrier.pending_count.b64 %r1, state;
```

指令描述：
1. 通过`mbarrier.pending_count`指令，可从64位寄存器`state`中提取mbarrier对象的待处理计数(pending coun);
2. `state`必须为`mbarrier.arrive.noComplete`或`mbarrier.arrive_drop.noComplete`指令的结果，否则行为未定义;
3. 目标寄存器`count`为32位无符号整数，表示生成`state`的`arrive-on`操作执行前mbarrier对象的待处理计数值。

注意事项：
1. 指令在PTX 7.0 引入；
2. 需要`sm_80`以上架构。

### 9.7.13. Warp Level Matrix Multiply-Accumulate Instructions
PS: 终于翻译到了PTX甚至是CUDA最核心的矩阵乘计算指令了，可以说看懂了这个，主要的内联ptx的gemm算子核心逻辑就能弄懂了。
不过介于mma指令由很多不同的配置和玩法，所以接下来的翻译可能需要配搭配一些绘图能够帮助更好的理解。


矩阵乘加运算的形式如下：

```
D = A * B + C
```

其中 D、C 称为累加器（accumulator），二者可以指向同一个矩阵。

PTX 提供两种完成矩阵乘加的方式。

**方式一：使用 `wmma` 指令。**

该计算由 warp 内所有线程共同完成，流程如下：

1. 使用 `wmma.load` 把矩阵 A、B、C 从内存加载到寄存器。操作完成后，每个线程的目标寄存器中持有被加载矩阵的一个片段；
2. 使用 `wmma.mma` 对已加载的矩阵执行乘加。操作完成后，每个线程的目标寄存器中持有结果矩阵的一个片段；
3. 使用 `wmma.store` 把结果矩阵 D 写回内存。也可以把 D 直接作为下一次 `wmma.mma` 的 C 操作数继续累加。

`wmma.load` 和 `wmma.store` 会隐式处理矩阵元素在内存中的组织方式，不需要程序员手工排布。

**方式二：使用 `mma` 指令。**

与 `wmma` 类似，`mma` 同样要求 warp 内所有线程共同完成计算，但矩阵元素到各线程的分配必须由软件在调用 `mma` 之前显式完成。`mma` 同时支持稠密矩阵 A 和稀疏矩阵 A；当 A 是结构化稀疏矩阵时，可以使用稀疏变体，具体见“稀疏矩阵存储”一节。

#### 9.7.13.1. Matrix Shape

矩阵乘加操作对操作数矩阵 A、B、C 的形状（shape）有固定限制。三个矩阵的形状统一用 `MxNxK` 这个三元组描述：A 是 `MxK` 矩阵，B 是 `KxN` 矩阵，C 和 D 是 `MxN` 矩阵。

可以这样理解：D 中每个元素都是 A 的一行与 B 的一列做长度为 K 的点积，再加上 C 的对应元素。

不同指令、稀疏模式和数据类型所支持的矩阵形状如下表所示：

![wmma 与 mma 支持的矩阵形状](../../all_in_one/7.8/images/mma/table-9.7.13.1-shape.png)

对上表的几点说明：

1. `wmma` 与 `mma` 是两套不同的指令族：`wmma` 由 `wmma.load`/`wmma.store` 隐式完成矩阵元素到线程的分配，`mma` 则要求软件显式准备每个线程持有的片段；
2. 表中的 “PTX ISA version” 是该形状/类型组合**首次引入**的版本，而不是运行时的最低版本要求；
3. PTX 7.8 为 `.f64` 的 `mma` 新增了 `.m16n8k4`、`.m16n8k8` 和 `.m16n8k16` 三种形状，在此之前 `.f64` 只有 `.m8n8k4`；
4. 稀疏（Sparse）路径只对应 `mma.sp`，且支持的形状与稠密版本并不完全一致，使用时不能直接套用稠密版本的表。

#### 9.7.13.2. Matrix Data-types

矩阵乘加操作分别支持整型、浮点、子字节整型和单比特数据类型。所有操作数必须属于同一基本类型大类（kind），不能将整型和浮点混用。

对于浮点矩阵乘加，不同矩阵操作数可以使用不同的精度，具体在后文说明。

对于整型矩阵乘加，两个乘数矩阵（A 和 B）的元素类型必须一致，例如同为有符号整型或同为无符号整型。

各数据类型下，乘数矩阵与累加器矩阵允许的类型组合如下表所示：

![矩阵数据类型与累加器类型](../../all_in_one/7.8/images/mma/table-9.7.13.2-datatypes.png)

需要特别注意：

1. 乘数 A、B 的类型必须匹配指令要求（整型时二者必须同为有符号或同为无符号），而累加器 C、D 的类型可以与乘数不同；
2. `.f16` 乘数既可以配 `.f16` 累加器，也可以配 `.f32` 累加器；`.bf16`、`.tf32` 只能配 `.f32`；`.f64` 只能配 `.f64`；
3. 整型和子字节整型的累加器固定为 `.s32`，单比特 `.b1` 乘数的累加器同样是 `.s32`；
4. 整型乘加中混用有符号和无符号类型会导致类型不匹配，这一点和普通的整型指令一致。

PS: `.f16` 累加器的精度较低，常见于对精度不敏感的推理场景；训练场景一般使用 `.f32` 累加器。

#### 9.7.13.3. Matrix multiply-accumulate operation using wmma instructions

本节介绍 warp 级的 `wmma.load`、`wmma.mma` 和 `wmma.store` 指令，以及这些指令涉及的各类矩阵的组织方式。

#### 9.7.13.3.1. Matrix Fragments for WMMA

warp 中的每个线程持有矩阵的一个片段（fragment）。这些片段如何分布到 warp 内各线程并没有规定，取决于目标架构；因此某个片段在矩阵中的具体位置同样未规定，也取决于目标架构。只要底层矩阵的形状（shape）、布局（layout）和元素类型匹配，一个 `wmma` 操作返回的片段就可以作为另一个 `wmma` 操作的操作数。由于片段布局与架构相关，如果一个函数返回的片段被另一个函数中的 `wmma` 操作使用，而这两个函数最终链接在一起、但分别针对不同（但链接兼容）的 SM 架构编译，那么结果可能不符合预期。把 `wmma` 片段传给具有 `.weak` 链接的函数同样不安全，因为链接时该函数的引用可能被解析到另一个编译模块中的函数。

每个片段都是一个向量表达式，其内容按下面的方式确定；片段中各个矩阵元素的具体身份未规定。

**整型片段**

乘数（A 或 B）：

![整型乘数 A/B 的片段](../../all_in_one/7.8/images/mma/table-9.7.13.3.1-integer-AB.png)

累加器（C 或 D）：

![整型累加器 C/D 的片段](../../all_in_one/7.8/images/mma/table-9.7.13.3.1-integer-CD.png)

**浮点片段**

`.f16` 乘数与累加器的片段组成如下表所示：

![.f16 浮点片段](../../all_in_one/7.8/images/mma/table-9.7.13.3.1-f16.png)

**.bf16 数据格式的浮点片段**

乘数（A 或 B）：

![.bf16 乘数 A/B 的片段](../../all_in_one/7.8/images/mma/table-9.7.13.3.1-bf16-AB.png)

累加器（C 或 D）：

![.bf16 累加器 C/D 的片段](../../all_in_one/7.8/images/mma/table-9.7.13.3.1-bf16-CD.png)

**.tf32 数据格式的浮点片段**

乘数（A 或 B）：

![.tf32 乘数 A/B 的片段](../../all_in_one/7.8/images/mma/table-9.7.13.3.1-tf32-AB.png)

累加器（C 或 D）：

![.tf32 累加器 C/D 的片段](../../all_in_one/7.8/images/mma/table-9.7.13.3.1-tf32-CD.png)

**双精度浮点片段**

乘数（A 或 B）：

![.f64 乘数 A/B 的片段](../../all_in_one/7.8/images/mma/table-9.7.13.3.1-f64-AB.png)

累加器（C 或 D）：

![.f64 累加器 C/D 的片段](../../all_in_one/7.8/images/mma/table-9.7.13.3.1-f64-CD.png)

**子字节整型和单比特片段**

乘数（A 或 B）：

![子字节/单比特乘数 A/B 的片段](../../all_in_one/7.8/images/mma/table-9.7.13.3.1-subbyte-AB.png)

累加器（C 或 D）：

![子字节/单比特累加器 C/D 的片段](../../all_in_one/7.8/images/mma/table-9.7.13.3.1-subbyte-CD.png)

**操作片段内容**

只要满足以下条件，就可以通过读写片段中的单个寄存器来操作矩阵片段的内容：

1. 片段中的所有矩阵元素都按相同参数、跨线程统一处理；
2. 不改变矩阵元素的顺序。

例如，如果把某个矩阵对应的每个寄存器都乘上一个相同的常数，得到的就是原矩阵的缩放版本。

注意：`.f16` 与 `.f32` 累加器片段之间不支持任何方向的类型转换。即使片段中元素的顺序保持不变，结果也是未定义的。

#### 9.7.13.3.2. Matrix Storage for WMMA

每个矩阵都可以按行主序（row-major）或列主序（column-major）存储在内存中。行主序下，每一行的连续元素存放在连续的内存地址中，这一行称为矩阵的 leading dimension（主维度）；列主序下，每一列的连续元素存放在连续地址中，这一列称为主维度。

主维度的相邻实例（行或列）在内存中不必连续。`wmma.load` 和 `wmma.store` 接受一个可选的 `stride` 参数，用来指定从一行（或一列）开头到下一行（或下一列）开头的偏移，单位是矩阵元素而不是字节。例如，`wmma` 操作访问的矩阵可以是更大矩阵中的一个子矩阵。这样程序员就可以在比 `wmma` 支持形状更大的矩阵上组合出乘加运算。

**地址对齐**

主维度的每个实例（行或列）的起始地址，必须按对应片段的大小（字节）对齐。注意，起始地址由基址指针和可选的 `stride` 共同决定。

以如下指令为例：

```
wmma.load.a.sync.aligned.row.m16n16k16.f16 {x0,...,x7}, [p], s;
```

片段大小（字节）= 32（8 个 `.f16x2` 寄存器）

实际 stride（字节）= 2 * s（因为 stride 以 `.f16` 元素为单位，而不是字节）

要让该矩阵的每一行都按片段大小对齐，必须满足：

- `p` 是 32 的倍数；
- `2*s` 是 32 的倍数。

**stride 的默认值**

stride 的默认值是矩阵主维度的大小。例如，对于 `MxK` 矩阵，行主序时 stride 为 `K`，列主序时为 `M`。各支持形状的默认 stride 如下表所示：

![各矩阵形状的默认 stride](../../all_in_one/7.8/images/mma/table-9.7.13.3.2-stride.png)

#### 9.7.13.3.3. Warp-level Matrix Load Instruction: wmma.load

从内存中协作加载一个矩阵，用于 WMMA。

用法：

浮点 `.f16` 与整型加载：

```
wmma.load.a.sync.aligned.layout.shape{.ss}.atype r, [p] {, stride};
wmma.load.b.sync.aligned.layout.shape{.ss}.btype r, [p] {, stride};
wmma.load.c.sync.aligned.layout.shape{.ss}.ctype r, [p] {, stride};

.layout = {.row, .col};
.shape = {.m16n16k16, .m8n32k16, .m32n8k16};
.ss = {.global, .shared{::cta}};
.atype = {.f16, .s8, .u8};
.btype = {.f16, .s8, .u8};
.ctype = {.f16, .f32, .s32};
```

备用浮点 `.bf16` 格式加载：

```
wmma.load.a.sync.aligned.layout.shape{.ss}.atype r, [p] {, stride}
wmma.load.b.sync.aligned.layout.shape{.ss}.btype r, [p] {, stride}
wmma.load.c.sync.aligned.layout.shape{.ss}.ctype r, [p] {, stride}
.layout = {.row, .col};
.shape = {.m16n16k16, .m8n32k16, .m32n8k16};
.ss = {.global, .shared{::cta}};
.atype = {.bf16 };
.btype = {.bf16 };
.ctype = {.f32 };
```

备用浮点 `.tf32` 格式加载：

```
wmma.load.a.sync.aligned.layout.shape{.ss}.atype r, [p] {, stride}
wmma.load.b.sync.aligned.layout.shape{.ss}.btype r, [p] {, stride}
wmma.load.c.sync.aligned.layout.shape{.ss}.ctype r, [p] {, stride}
.layout = {.row, .col};
.shape = {.m16n16k8 };
.ss = {.global, .shared{::cta}};
.atype = {.tf32 };
.btype = {.tf32 };
.ctype = {.f32 };
```

双精度浮点 `.f64` 加载：

```
wmma.load.a.sync.aligned.layout.shape{.ss}.atype r, [p] {, stride}
wmma.load.b.sync.aligned.layout.shape{.ss}.btype r, [p] {, stride}
wmma.load.c.sync.aligned.layout.shape{.ss}.ctype r, [p] {, stride}
.layout = {.row, .col};
.shape = {.m8n8k4 };
.ss = {.global, .shared{::cta}};
.atype = {.f64 };
.btype = {.f64 };
.ctype = {.f64 };
```

子字节加载：

```
wmma.load.a.sync.aligned.row.shape{.ss}.atype r, [p] {, stride}
wmma.load.b.sync.aligned.col.shape{.ss}.btype r, [p] {, stride}
wmma.load.c.sync.aligned.layout.shape{.ss}.ctype r, [p] {, stride}
.layout = {.row, .col};
.shape = {.m8n8k32};
.ss = {.global, .shared{::cta}};
.atype = {.s4, .u4};
.btype = {.s4, .u4};
.ctype = {.s32};
```

单比特加载：

```
wmma.load.a.sync.aligned.row.shape{.ss}.atype r, [p] {, stride}
wmma.load.b.sync.aligned.col.shape{.ss}.btype r, [p] {, stride}
wmma.load.c.sync.aligned.layout.shape{.ss}.ctype r, [p] {, stride}
.layout = {.row, .col};
.shape = {.m8n8k128};
.ss = {.global, .shared{::cta}};
.atype = {.b1};
.btype = {.b1};
.ctype = {.s32};
```

指令描述：

1. 在 warp 内所有线程的协作下，从 `p` 指定的状态空间地址把矩阵加载到目标寄存器 `r`；
2. 如果没有指定状态空间，则使用通用寻址。`wmma.load` 只能用于 `.global`、`.shared` 以及通用寻址（此时地址必须指向 `.global` 或 `.shared` 空间）；
3. `.a`、`.b`、`.c` 互斥，分别表示加载矩阵 A、B、C；
4. 目标操作数 `r` 是由花括号包围的向量表达式，用来保存加载操作返回的片段，片段组成见“Matrix Fragments for WMMA”一节；
5. `.shape` 表示目标 `wmma` 计算中所有矩阵参数的维度；
6. `.layout` 表示待加载矩阵按行主序还是列主序存储；
7. `stride` 是可选的 32-bit 整数操作数，单位是矩阵元素，表示相邻主维度实例（行或列）起始地址之间的偏移。默认值见“Matrix Storage for WMMA”；实际值大于默认值时必须显式指定。例如矩阵是更大矩阵的子矩阵时，`stride` 应取更大矩阵的主维度。指定小于默认值的 `stride` 会导致未定义行为；
8. 地址 `p` 和 `stride` 的对齐要求见“Matrix Storage for WMMA”；
9. `.sync` 是必需修饰符，表示执行线程要等待 warp 内所有线程都执行同一条 `wmma.load` 后才继续；
10. `.aligned` 是必需修饰符，表示 warp 内所有线程必须执行同一条 `wmma.load`。在条件执行的代码中，只有确定 warp 内所有线程的条件求值结果一致时才能使用，否则行为未定义；
11. 如果所有线程使用的 qualifier 不同，或 `p`、`stride` 的取值不同，或 warp 内已有线程退出，则 `wmma.load` 的行为未定义；
12. 在内存一致性模型中，`wmma.load` 被视为弱内存操作。

注意事项：

1. PTX ISA 6.0 引入；`.m8n32k16` 和 `.m32n8k16` 在 6.1 引入；
2. 整型、子字节整型和单比特 wmma 在 PTX ISA 6.3 引入；
3. `wmma` 的 `.m8n8k4` 和 `.m16n16k8` 在 PTX ISA 7.0 引入；
4. 双精度和备用浮点精度 wmma 在 PTX ISA 7.0 引入；
5. `.aligned` 从 PTX ISA 6.3 起为必需修饰符，在 6.3 之前的版本中视为隐式；
6. `::cta` 子限定符在 PTX ISA 7.8 引入；
7. 子字节 wmma 和单比特 wmma 在 PTX ISA 6.3 中是预览特性，所有细节都可能变化，不保证在未来 PTX ISA 版本或 SM 架构上向后兼容；
8. 目标架构：浮点 wmma 需要 `sm_70` 及以上；整型 wmma 需要 `sm_72` 及以上；子字节和单比特 wmma 需要 `sm_75` 及以上；双精度和备用浮点精度 wmma 需要 `sm_80` 及以上。

例子：

```
// 从行主序 f16 矩阵 B 中加载元素
.reg .b32 x;

wmma.load.b.sync.aligned.m16n16k16.row.f16 {x0,x1,x2,x3,x4,x5,x6,x7}, [ptr];
// 现在可以把 {x0, ..., x7} 用于实际的 wmma.mma

// 从列主序 f32 矩阵 C 中加载元素，并对数值做缩放
.reg .b32 x;

wmma.load.c.sync.aligned.m16n16k16.col.f32
{x0,x1,x2,x3,x4,x5,x6,x7}, [ptr];

mul.f32 x0, x0, 0.1;
// 对所有寄存器 x 重复上述操作
...
mul.f32 x7, x7, 0.1;
// 现在可以把 {x0, ..., x7} 用于实际的 wmma.mma

// 从整型矩阵 A 中加载元素
.reg .b32 x
// 目标寄存器 x 中每个都包含 4 个打包的 .u8 值
wmma.load.a.sync.aligned.m32n8k16.row.u8 {x0,x1,x2,x3}, [ptr];

// 从子字节整型矩阵 A 中加载元素
.reg .b32 x0;
// 目标寄存器 x0 中包含 8 个打包的 .s4 值
wmma.load.a.sync.aligned.m8n8k32.row.s4 {x0}, [ptr];

// 从 .bf16 矩阵 A 中加载元素
.reg .b32 x;
wmma.load.a.sync.aligned.m16n16k16.row.bf16
{x0,x1,x2,x3}, [ptr];

// 从 .tf32 矩阵 A 中加载元素
.reg .b32 x;
wmma.load.a.sync.aligned.m16n16k8.row.tf32
{x0,x1,x2,x3}, [ptr];

// 从 .f64 矩阵 A 中加载元素
.reg .b32 x;
wmma.load.a.sync.aligned.m8n8k4.row.f64
{x0}, [ptr];
```

PS: 原文第一个示例中的寄存器列表写作 `{x0,x1,x2,x3,x4,x5,x,x7}`，按上下文应为 `x6`，这里已修正。

#### 9.7.13.3.4. Warp-level Matrix Store Instruction: wmma.store

把矩阵协作存储到内存中，用于 WMMA。

用法：

常规形状：

```
wmma.store.d.sync.aligned.layout.shape{.ss}.type [p], r {, stride};

.layout = {.row, .col};
.shape = {.m16n16k16, .m8n32k16, .m32n8k16};
.ss = {.global, .shared{::cta}};
.type = {.f16, .f32, .s32};
```

子字节/单比特形状：

```
wmma.store.d.sync.aligned.layout.shape{.ss}.type [p], r {, stride}
.layout = {.row, .col};
.shape = {.m8n8k32, .m8n8k128};
.ss = {.global, .shared{::cta}};
.type = {.s32};
```

`.m16n16k8` 形状：

```
wmma.store.d.sync.aligned.layout.shape{.ss}.type [p], r {, stride}
.layout = {.row, .col};
.shape = {.m16n16k8};
.ss = {.global, .shared{::cta}};
.type = {.f32};
```

`.m8n8k4` 形状（双精度）：

```
wmma.store.d.sync.aligned.layout.shape{.ss}.type [p], r {, stride}
.layout = {.row, .col};
.shape = {.m8n8k4 };
.ss = {.global, .shared{::cta}};
.type = {.f64};
```

指令描述：

1. 在 warp 内所有线程的协作下，把源寄存器 `r` 中的矩阵存储到 `p` 指定的状态空间地址；
2. 如果没有指定状态空间，则使用通用寻址。`wmma.store` 只能用于 `.global`、`.shared` 以及通用寻址（此时地址必须指向 `.global` 或 `.shared` 空间）；
3. 源操作数 `r` 是由花括号包围的向量表达式，必须与存储操作期望的片段形状匹配，片段组成见“Matrix Fragments for WMMA”一节；
4. `.shape` 表示目标 `wmma` 计算中所有矩阵参数的维度，并且必须与产生待存储矩阵 D 的 `wmma.mma` 指令上的 `.shape` 一致；
5. `.layout` 表示待存储矩阵按行主序还是列主序存储；
6. `stride` 是可选的 32-bit 整数操作数，单位是矩阵元素，表示相邻主维度实例（行或列）起始地址之间的偏移。默认值见“Matrix Storage for WMMA”；实际值大于默认值时必须显式指定。例如矩阵是更大矩阵的子矩阵时，`stride` 应取更大矩阵的主维度。指定小于默认值的 `stride` 会导致未定义行为；
7. 地址 `p` 和 `stride` 的对齐要求见“Matrix Storage for WMMA”；
8. `.sync` 是必需修饰符，表示执行线程要等待 warp 内所有线程都执行同一条 `wmma.store` 后才继续；
9. `.aligned` 是必需修饰符，表示 warp 内所有线程必须执行同一条 `wmma.store`。在条件执行的代码中，只有确定 warp 内所有线程的条件求值结果一致时才能使用，否则行为未定义；
10. 如果所有线程使用的 qualifier 不同，或 `p`、`stride` 的取值不同，或 warp 内已有线程退出，则 `wmma.store` 的行为未定义；
11. 在内存一致性模型中，`wmma.store` 被视为弱内存操作。

注意事项：

1. PTX ISA 6.0 引入；`.m8n32k16` 和 `.m32n8k16` 在 6.1 引入；
2. 整型、子字节整型和单比特 wmma 在 PTX ISA 6.3 引入；
3. `.m16n16k8` 在 PTX ISA 7.0 引入；
4. 双精度 wmma 在 PTX ISA 7.0 引入；
5. `.aligned` 从 PTX ISA 6.3 起为必需修饰符，在 6.3 之前的版本中视为隐式；
6. `::cta` 子限定符在 PTX ISA 7.8 引入；
7. 子字节 wmma 和单比特 wmma 在 PTX ISA 6.3 中是预览特性，所有细节都可能变化，不保证在未来 PTX ISA 版本或 SM 架构上向后兼容；
8. 目标架构：浮点 wmma 需要 `sm_70` 及以上；整型 wmma 需要 `sm_72` 及以上；子字节和单比特 wmma 需要 `sm_75` 及以上；双精度 wmma 和 `.m16n16k8` 形状需要 `sm_80` 及以上。

例子：

```
// 存储由 wmma.mma 计算出的 f32 元素
.reg .b32 x;

wmma.mma.sync.m16n16k16.row.col.f32.f32
{d0, d1, d2, d3, d4, d5, d6, d7}, ...;
wmma.store.d.sync.m16n16k16.row.f32
[ptr], {d0, d1, d2, d3, d4, d5, d6, d7};

// 存储 m16n16k16 形状的 s32 累加器
.reg .b32 d;
wmma.store.d.sync.aligned.m16n16k16.row.s32
[ptr], {d0, d1, d2, d3, d4, d5, d6, d7};

// 存储 m8n8k128 形状的 s32 累加器
.reg .b32 d
wmma.store.d.sync.aligned.m8n8k128.row.s32
[ptr], {d0, d1};

// 存储 m8n8k4 形状的 f64 累加器
.reg .f64 d;
wmma.store.d.sync.aligned.m8n8k4.row.f64
[ptr], {d0, d1};
```

#### 9.7.13.3.5. Warp-level Matrix Multiply-and-Accumulate Instruction: wmma.mma

在一个 warp 内执行一次矩阵乘加运算。

用法：

```
// 浮点（.f16 乘数）wmma.mma
wmma.mma.sync.aligned.alayout.blayout.shape.dtype.ctype d, a, b, c;

// 整型（.u8/.s8 乘数）wmma.mma
wmma.mma.sync.aligned.alayout.blayout.shape.s32.atype.btype.s32{.satfinite} d, a, b, c;

.alayout = {.row, .col};
.blayout = {.row, .col};
.shape = {.m16n16k16, .m8n32k16, .m32n8k16};
.dtype = {.f16, .f32};
.atype = {.s8, .u8};
.btype = {.s8, .u8};
.ctype = {.f16, .f32};
```

备用浮点 `.bf16` 格式的 `wmma.mma`：

```
wmma.mma.sync.aligned.alayout.blayout.shape.f32.atype.btype.f32 d, a, b, c;
.alayout = {.row, .col};
.blayout = {.row, .col};
.shape = {.m16n16k16, .m8n32k16, .m32n8k16};
.atype = {.bf16 };
.btype = {.bf16};
```

备用浮点 `.tf32` 格式的 `wmma.mma`：

```
wmma.mma.sync.aligned.alayout.blayout.shape.f32.atype.btype.f32 d, a, b, c;
.alayout = {.row, .col};
.blayout = {.row, .col};
.shape = {.m16n16k8 };
.atype = {.tf32 };
.btype = {.tf32};
```

双精度浮点 `wmma.mma`：

```
wmma.mma.sync.aligned.alayout.blayout.shape{.rnd}.f64.f64.f64.f64 d, a, b, c;
.alayout = {.row, .col};
.blayout = {.row, .col};
.shape = {.m8n8k4 };
.rnd = { .rn, .rz, .rm, .rp };
```

子字节（`.u4/.s4` 乘数）`wmma.mma`：

```
wmma.mma.sync.aligned.row.col.shape.s32.atype.btype.s32{.satfinite} d, a, b, c;
.shape = {.m8n8k32};
.atype = {.s4, .u4};
.btype = {.s4, .u4};
```

单比特（`.b1` 乘数）`wmma.mma`：

```
wmma.mma.op.popc.sync.aligned.row.col.shape.s32.atype.btype.s32 d, a, b, c;
.shape = {.m8n8k128};
.atype = {.b1};
.btype = {.b1};
.op = {.xor , .and}
```

指令描述：

1. 执行一次 warp 级的矩阵乘加 `D = A * B + C`。矩阵 A、B、C 分别加载在寄存器 `a`、`b`、`c` 中，结果矩阵写入寄存器 `d`。这些寄存器保存的是对应矩阵的片段，具体组成见“Matrix Fragments for WMMA”一节；
2. `.dtype`、`.atype`、`.btype`、`.ctype` 分别表示矩阵 D、A、B、C 中元素的数据类型；
3. 如果 `wmma.mma` 没有显式指定 `.atype` 和 `.btype`，则二者隐式为 `.f16`；
4. 对于整型 wmma，`.ctype` 和 `.dtype` 必须指定为 `.s32`；`.atype` 和 `.btype` 的取值必须相同，即二者同为 `.s8` 或同为 `.u8`；
5. 对于子字节和单比特 wmma，`.ctype` 和 `.dtype` 必须指定为 `.s32`；`.atype` 和 `.btype` 的取值必须相同，即二者同为 `.s4`、同为 `.u4` 或同为 `.b1`；
6. 对于单比特 wmma，乘法被替换为一系列逻辑操作：`wmma.xor.popc` 和 `wmma.and.popc` 分别计算 A 的 128-bit 行与 B 的 128-bit 列的 XOR、AND，然后统计结果中置位的比特数（popc）。该结果加到 C 的对应元素上，再写入 D；
7. `.alayout` 和 `.blayout` 必须与产生操作数 `a`、`b` 内容的 `wmma.load` 指令上指定的 layout 一致；`.atype`、`.btype`、`.ctype` 也必须与产生操作数 `a`、`b`、`c` 内容的 `wmma.load` 指令上对应的 qualifier 一致；
8. `.shape` 必须与产生全部三个输入操作数 `a`、`b`、`c` 内容的 `wmma.load` 指令上使用的 `.shape` 一致；
9. 目标操作数 `d` 是由花括号包围的向量表达式，必须与 `wmma.mma` 计算出的片段 `.shape` 匹配；
10. 输出饱和：可选修饰符 `.satfinite` 表示目标寄存器中的最终值按如下方式饱和——输出被钳制到 32-bit 有符号整型的最小值或最大值；如果未指定 `.satfinite`，累加溢出时结果按回绕处理；
11. `.f16` 浮点运算的精度与舍入：矩阵 A、B 的逐元素乘法至少按单精度执行；当 `.ctype` 或 `.dtype` 为 `.f32` 时，中间值的累加至少按单精度执行；当 `.ctype` 和 `.dtype` 都为 `.f16` 时，累加至少按半精度执行。累加顺序、舍入方式以及非规格化输入的处理均未规定；
12. `.bf16`、`.tf32` 浮点运算的精度与舍入：矩阵 A、B 的逐元素乘法按指定精度执行；中间值的累加至少按单精度执行。累加顺序、舍入方式以及非规格化输入的处理均未规定；
13. 双精度 `wmma.mma` 的舍入修饰符（默认 `.rn`）：`.rn` 尾数最低位就近舍入到偶数；`.rz` 尾数最低位向零舍入；`.rm` 尾数最低位向负无穷舍入；`.rp` 尾数最低位向正无穷舍入；
14. `.sync` 是必需修饰符，表示执行线程要等待 warp 内所有线程都执行同一条 `wmma.mma` 后才继续；
15. `.aligned` 是必需修饰符，表示 warp 内所有线程必须执行同一条 `wmma.mma`。在条件执行的代码中，只有确定 warp 内所有线程的条件求值结果一致时才能使用，否则行为未定义；
16. 如果同一 warp 内所有线程使用的 qualifier 不同，或 warp 内已有线程退出，则 `wmma.mma` 的行为未定义。

注意事项：

1. PTX ISA 6.0 引入；`.m8n32k16` 和 `.m32n8k16` 在 6.1 引入；
2. 整型、子字节整型和单比特 wmma 在 PTX ISA 6.3 引入；
3. 双精度和备用浮点精度 wmma 在 PTX ISA 7.0 引入；
4. 单比特 wmma 的 `.and` 操作在 PTX ISA 7.1 引入；
5. `.aligned` 从 PTX ISA 6.3 起为必需修饰符，在 6.3 之前的版本中视为隐式；
6. 浮点 `wmma.mma` 对 `.satfinite` 的支持在 PTX ISA 6.4 中弃用，并在 6.5 中移除；
7. 子字节 wmma 和单比特 wmma 是预览特性，所有细节都可能变化，不保证在未来 PTX ISA 版本或 SM 架构上向后兼容；
8. 目标架构：浮点 wmma 需要 `sm_70` 及以上；整型 wmma 需要 `sm_72` 及以上；子字节和单比特 wmma 需要 `sm_75` 及以上；双精度和备用浮点精度 wmma 需要 `sm_80` 及以上；单比特 wmma 的 `.and` 操作需要 `sm_80` 及以上。

例子：

```
.global .align 32 .f16 A[256], B[256];
.global .align 32 .f32 C[256], D[256];
.reg .b32 a b c d;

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

// 计算一次整型 WMMA
.reg .b32 a, b;
.reg .b32 c, d;
wmma.mma.sync.aligned.m8n32k16.row.col.s32.s8.s8.s32
{d0, d1, d2, d3, d4, d5, d6, d7},
{a}, {b0, b1, b2, b3},
{c0, c1, c2, c3, c4, c5, c6, c7};

// 计算一次子字节 WMMA
.reg .b32 a, b, c d
wmma.mma.sync.aligned.m8n8k32.row.col.s32.s4.s4.s32
{d0, d1}, {a}, {b}, {c0, c1};

// 计算一次单比特类型 WMMA
.reg .b32 a, b, c d
wmma.mma.xor.popc.sync.aligned.m8n8k128.row.col.s32.b1.b1.s32
{d0, d1}, {a}, {b}, {c0, c1};

// 计算一次双精度 wmma
.reg .f64 a, b, c, d;
wmma.mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64
{d0, d1}, {a}, {b}, {c0, c1};

// 计算一次备用浮点精度 wmma
.reg .b32 a, b, c, d;
wmma.mma.sync.aligned.m16n16k8.row.col.f32.tf32.tf32.f32
{d0, d1, d2, d3, d4, d5, d6, d7},
{a0, a1, a2, a3}, {b0, b1, b2, b3}, 
{c0, c1, c2, c3, c4, c5, c6, c7};

```

#### 9.7.13.4. Matrix multiply-accumulate operation using mma instruction

本节介绍 warp 级的 `mma`、`ldmatrix`、`stmatrix` 和 `movmatrix` 指令，以及这些指令涉及的各类矩阵的组织方式。

#### 9.7.13.4.1. Matrix Fragments for mma.m8n8k4 with .f16 floating point type

执行 `.f16` 浮点类型 `mma.m8n8k4` 的 warp 会完成 4 次形状为 `.m8n8k4` 的 MMA 运算。

这 4 次 MMA 运算各自涉及一组矩阵，其元素需要分布到 warp 的各线程中。各次 MMA 运算与参与线程的对应关系如下表所示：

![m8n8k4 .f16 的 MMA 运算与参与线程](../../all_in_one/7.8/images/mma/table-9.7.13.4.1-computation.png)

对于上表中的每一次 MMA 运算，参与线程各自持有执行 mma 所需的矩阵片段。

下文各图中，`T0`～`T31` 表示 warp 内的 lane，花括号中的 `a0`～`a3`（或 `b0`～`b3`、`c0`～`c7`）表示该 lane 持有的片段元素。

**乘数 A**

A 的片段组成如下表所示：

![m8n8k4 .f16 的 A 片段](../../all_in_one/7.8/images/mma/table-9.7.13.4.1-A.png)

行主序下，各线程持有的片段布局如下图所示：

![m8n8k4 .f16 的 A 矩阵片段布局（行主序）](../../all_in_one/7.8/images/mma/fig-9.7.13.4.1-A-row-f16.png)

行、列坐标可按下面的公式计算：

```
row = %laneid % 4 if %laneid < 16
      (%laneid % 4) + 4 otherwise

col = i for ai where i = {0,..,3}
```

列主序下，各线程持有的片段布局如下图所示：

![m8n8k4 .f16 的 A 矩阵片段布局（列主序）](../../all_in_one/7.8/images/mma/fig-9.7.13.4.1-A-col-f16.png)

```
row = i % 4 for ai where i = {0,..,3} if %laneid < 16
      (i % 4) + 4 for ai where i = {0,..,3} otherwise

col = %laneid % 4
```

**乘数 B**

B 的片段组成如下表所示：

![m8n8k4 .f16 的 B 片段](../../all_in_one/7.8/images/mma/table-9.7.13.4.1-B.png)

行主序下，各线程持有的片段布局如下图所示：

![m8n8k4 .f16 的 B 矩阵片段布局（行主序）](../../all_in_one/7.8/images/mma/fig-9.7.13.4.1-B-row-f16.png)

行、列坐标可按下面的公式计算：

```
row = %laneid % 4

col = i for bi where i = {0,..,3} if %laneid < 16
      i + 4 for bi where i = {0,..,3} otherwise
```

列主序下，各线程持有的片段布局如下图所示：

![m8n8k4 .f16 的 B 矩阵片段布局（列主序）](../../all_in_one/7.8/images/mma/fig-9.7.13.4.1-B-col-f16.png)

```
row = i for bi where i = {0,..,3}

col = %laneid % 4 if %laneid < 16
      (%laneid % 4) + 4 otherwise
```

**累加器 C 或 D**

C（或 D）的片段组成如下表所示：

![m8n8k4 .f16 的 C/D 片段](../../all_in_one/7.8/images/mma/table-9.7.13.4.1-C.png)

`.ctype` 为 `.f16` 时，各线程持有的片段布局如下图所示：

![m8n8k4 .f16 的 C 矩阵片段布局（.f16）](../../all_in_one/7.8/images/mma/fig-9.7.13.4.1-C-f16.png)

行、列坐标可按下面的公式计算：

```
row = %laneid % 4 if %laneid < 16
      (%laneid % 4) + 4 otherwise

col = i for ci where i = {0,..,7}
```

`.ctype` 为 `.f32` 时，累加器片段共 8 个元素。下图分别给出 MMA computation 1–2 和 3–4 中的分布：

![m8n8k4 .f16 的 C 矩阵片段布局（.f32，part 1）](../../all_in_one/7.8/images/mma/fig-9.7.13.4.1-C-f32-1.png)

![m8n8k4 .f16 的 C 矩阵片段布局（.f32，part 2）](../../all_in_one/7.8/images/mma/fig-9.7.13.4.1-C-f32-2.png)

行、列坐标可按下面的公式计算：

```
row = X if %laneid < 16
      X + 4 otherwise

where X = (%laneid & 0b1) + (i & 0b10) for ci where i = {0,..,7}

col = (i & 0b100) + (%laneid & 0b10) + (i & 0b1) for ci where i = {0,..,7}
```

#### 9.7.13.4.2. Matrix Fragments for mma.m8n8k4 with .f64 floating point type

执行 `.f64` 浮点类型 `mma.m8n8k4` 的 warp 会完成一次形状为 `.m8n8k4` 的 MMA 运算。

矩阵元素分布到 warp 的各线程中，每个线程持有矩阵的一个片段。

**乘数 A**

A 的片段组成如下表所示：

![m8n8k4 .f64 的 A 片段](../../all_in_one/7.8/images/mma/table-9.7.13.4.2-A.png)

各线程持有的片段布局如下图所示：

![m8n8k4 .f64 的 A 矩阵片段布局](../../all_in_one/7.8/images/mma/fig-9.7.13.4.2-A-f64.png)

行、列坐标可按下面的公式计算：

```
row = %laneid >> 2

col = %laneid % 4
```

**乘数 B**

B 的片段组成如下表所示：

![m8n8k4 .f64 的 B 片段](../../all_in_one/7.8/images/mma/table-9.7.13.4.2-B.png)

各线程持有的片段布局如下图所示：

![m8n8k4 .f64 的 B 矩阵片段布局](../../all_in_one/7.8/images/mma/fig-9.7.13.4.2-B-f64.png)

行、列坐标可按下面的公式计算：

```
row = %laneid % 4

col = %laneid >> 2
```

**累加器 C 或 D**

C（或 D）的片段组成如下表所示：

![m8n8k4 .f64 的 C/D 片段](../../all_in_one/7.8/images/mma/table-9.7.13.4.2-C.png)

PS: 原表 C/D 一行把 data-type 写作 `.s32`，但 Fragment 列描述的是两个 `.f64` 寄存器，按上下文应为 `.f64`。

各线程持有的片段布局如下图所示：

![m8n8k4 .f64 的 C 矩阵片段布局](../../all_in_one/7.8/images/mma/fig-9.7.13.4.2-C-f64.png)

行、列坐标可按下面的公式计算：

```
groupID = %laneid >> 2
threadID_in_group = %laneid % 4

row = groupID

col = (threadID_in_group * 2) + (i & 0x1) for ci where i = {0, 1}
```

#### 9.7.13.4.3. Matrix Fragments for mma.m8n8k16

执行 `mma.m8n8k16` 的 warp 会完成一次形状为 `.m8n8k16` 的 MMA 运算。该形状使用 `.s8`/`.u8` 整型乘数。

矩阵元素分布到 warp 的各线程中，每个线程持有矩阵的一个片段。

**乘数 A**

A 的片段组成如下表所示：

![m8n8k16 的 A 片段](../../all_in_one/7.8/images/mma/table-9.7.13.4.3-A.png)

各线程持有的片段布局如下图所示：

![m8n8k16 的 A 矩阵片段布局](../../all_in_one/7.8/images/mma/fig-9.7.13.4.3-A-i8.png)

行、列坐标可按下面的公式计算：

```
groupID = %laneid >> 2
threadID_in_group = %laneid % 4

row = groupID

col = (threadID_in_group * 4) + i for ai where i = {0,..,3}
```

**乘数 B**

B 的片段组成如下表所示：

![m8n8k16 的 B 片段](../../all_in_one/7.8/images/mma/table-9.7.13.4.3-B.png)

各线程持有的片段布局如下图所示：

![m8n8k16 的 B 矩阵片段布局](../../all_in_one/7.8/images/mma/fig-9.7.13.4.3-B-i8.png)

行、列坐标可按下面的公式计算：

```
groupID = %laneid >> 2
threadID_in_group = %laneid % 4

row = (threadID_in_group * 4) + i for bi where i = {0,..,3}

col = groupID
```

**累加器 C 或 D**

C（或 D）的片段组成如下表所示：

![m8n8k16 的 C/D 片段](../../all_in_one/7.8/images/mma/table-9.7.13.4.3-C.png)

各线程持有的片段布局如下图所示：

![m8n8k16 的 C 矩阵片段布局](../../all_in_one/7.8/images/mma/fig-9.7.13.4.3-C-i8.png)

行、列坐标可按下面的公式计算：

```
groupID = %laneid >> 2
threadID_in_group = %laneid % 4

row = groupID

col = (threadID_in_group * 2) + i for ci where i = {0, 1}
```

#### 9.7.13.4.4. Matrix Fragments for mma.m8n8k32

执行 `mma.m8n8k32` 的 warp 会完成一次形状为 `.m8n8k32` 的 MMA 运算。该形状使用 `.s4`/`.u4` 子字节整型乘数。

矩阵元素分布到 warp 的各线程中，每个线程持有矩阵的一个片段。

**乘数 A**

A 的片段组成如下表所示：

![m8n8k32 的 A 片段](../../all_in_one/7.8/images/mma/table-9.7.13.4.4-A.png)

各线程持有的片段布局如下图所示：

![m8n8k32 的 A 矩阵片段布局](../../all_in_one/7.8/images/mma/fig-9.7.13.4.4-A-i4.png)

行、列坐标可按下面的公式计算：

```
groupID = %laneid >> 2
threadID_in_group = %laneid % 4

row = groupID

col = (threadID_in_group * 8) + i for ai where i = {0,..,7}
```

**乘数 B**

B 的片段组成如下表所示：

![m8n8k32 的 B 片段](../../all_in_one/7.8/images/mma/table-9.7.13.4.4-B.png)

各线程持有的片段布局如下图所示：

![m8n8k32 的 B 矩阵片段布局](../../all_in_one/7.8/images/mma/fig-9.7.13.4.4-B-i4.png)

行、列坐标可按下面的公式计算：

```
groupID = %laneid >> 2
threadID_in_group = %laneid % 4

row = (threadID_in_group * 8) + i for bi where i = {0,..,7}

col = groupID
```

**累加器 C 或 D**

C（或 D）的片段组成如下表所示：

![m8n8k32 的 C/D 片段](../../all_in_one/7.8/images/mma/table-9.7.13.4.4-C.png)

各线程持有的片段布局如下图所示：

![m8n8k32 的 C 矩阵片段布局](../../all_in_one/7.8/images/mma/fig-9.7.13.4.4-C-i4.png)

行、列坐标可按下面的公式计算：

```
groupID = %laneid >> 2
threadID_in_group = %laneid % 4

row = groupID
col = (threadID_in_group * 2) + i for ci where i = {0, 1}
```

#### 9.7.13.4.5. Matrix Fragments for mma.m8n8k128

执行 `mma.m8n8k128` 的 warp 会完成一次形状为 `.m8n8k128` 的 MMA 运算。该形状使用 `.b1` 单比特乘数。

矩阵元素分布到 warp 的各线程中，每个线程持有矩阵的一个片段。

**乘数 A**

A 的片段组成如下表所示：

![m8n8k128 的 A 片段](../../all_in_one/7.8/images/mma/table-9.7.13.4.5-A.png)

各线程持有的片段布局如下图所示：

![m8n8k128 的 A 矩阵片段布局](../../all_in_one/7.8/images/mma/fig-9.7.13.4.5-A.png)

行、列坐标可按下面的公式计算：

```
groupID = %laneid >> 2
threadID_in_group = %laneid % 4

row = groupID

col = (threadID_in_group * 32) + i for ai where i = {0,..,31}
```

**乘数 B**

B 的片段组成如下表所示：

![m8n8k128 的 B 片段](../../all_in_one/7.8/images/mma/table-9.7.13.4.5-B.png)

各线程持有的片段布局如下图所示：

![m8n8k128 的 B 矩阵片段布局](../../all_in_one/7.8/images/mma/fig-9.7.13.4.5-B.png)

行、列坐标可按下面的公式计算：

```
groupID = %laneid >> 2
threadID_in_group = %laneid % 4

row = (threadID_in_group * 32) + i for bi where i = {0,..,31}

col = groupID
```

**累加器 C 或 D**

C（或 D）的片段组成如下表所示：

![m8n8k128 的 C/D 片段](../../all_in_one/7.8/images/mma/table-9.7.13.4.5-C.png)

各线程持有的片段布局如下图所示：

![m8n8k128 的 C 矩阵片段布局](../../all_in_one/7.8/images/mma/fig-9.7.13.4.5-C.png)

行、列坐标可按下面的公式计算：

```
groupID = %laneid >> 2
threadID_in_group = %laneid % 4

row = groupID

col = (threadID_in_group * 2) + i for ci where i = {0, 1}
```

#### 9.7.13.4.6. Matrix Fragments for mma.m16n8k4

执行 `mma.m16n8k4` 的 warp 会完成一次形状为 `.m16n8k4` 的 MMA 运算。

矩阵元素分布到 warp 的各线程中，每个线程持有矩阵的一个片段。

**乘数 A**

`.tf32` 类型下，A 的片段组成如下表所示：

![m16n8k4 .tf32 的 A 片段](../../all_in_one/7.8/images/mma/table-9.7.13.4.6-A-tf32.png)

各线程持有的片段布局如下图所示：

![m16n8k4 的 A 矩阵片段布局](../../all_in_one/7.8/images/mma/fig-9.7.13.4.6-A.png)

行、列坐标可按下面的公式计算：

```
groupID = %laneid >> 2
threadID_in_group = %laneid % 4

row = groupID for a0
      groupID + 8 for a1

col = threadID_in_group
```

`.f64` 类型下，A 的片段组成如下表所示：

![m16n8k4 .f64 的 A 片段](../../all_in_one/7.8/images/mma/table-9.7.13.4.6-A-f64.png)

PS: `.tf32` 与 `.f64` 的 A 片段槽位布局相同，因此共用同一张布局图；只是每个槽位中存放的元素类型和寄存器宽度不同。

各线程持有的片段布局与 `.tf32` 相同，行、列坐标也按上面的公式计算。

**乘数 B**

`.tf32` 类型下，B 的片段组成如下表所示：

![m16n8k4 .tf32 的 B 片段](../../all_in_one/7.8/images/mma/table-9.7.13.4.6-B-tf32.png)

各线程持有的片段布局如下图所示：

![m16n8k4 的 B 矩阵片段布局](../../all_in_one/7.8/images/mma/fig-9.7.13.4.6-B.png)

行、列坐标可按下面的公式计算：

```
groupID = %laneid >> 2
threadID_in_group = %laneid % 4

row = threadID_in_group

col = groupID
```

`.f64` 类型下，B 的片段组成如下表所示：

![m16n8k4 .f64 的 B 片段](../../all_in_one/7.8/images/mma/table-9.7.13.4.6-B-f64.png)

PS: `.tf32` 与 `.f64` 的 B 片段槽位布局相同，因此共用同一张布局图。

各线程持有的片段布局与 `.tf32` 相同，行、列坐标也按上面的公式计算。

**累加器 C 或 D**

`.tf32` 类型下，C（或 D）的片段组成如下表所示：

![m16n8k4 .tf32 的 C/D 片段](../../all_in_one/7.8/images/mma/table-9.7.13.4.6-C-tf32.png)

各线程持有的片段布局如下图所示：

![m16n8k4 的 C 矩阵片段布局](../../all_in_one/7.8/images/mma/fig-9.7.13.4.6-C.png)

行、列坐标可按下面的公式计算：

```
groupID = %laneid >> 2
threadID_in_group = %laneid % 4

row = groupID for c0 and c1
      groupID + 8 for c2 and c3

col = (threadID_in_group * 2) + (i & 0x1) for ci where i = {0,..,3}
```

`.f64` 类型下，C（或 D）的片段组成如下表所示：

![m16n8k4 .f64 的 C/D 片段](../../all_in_one/7.8/images/mma/table-9.7.13.4.6-C-f64.png)

PS: `.tf32` 与 `.f64` 的 C/D 片段槽位布局相同，因此共用同一张布局图。

各线程持有的片段布局与 `.tf32` 相同，行、列坐标也按上面的公式计算。

#### 9.7.13.4.7. Matrix Fragments for mma.m16n8k8

执行 `mma.m16n8k8` 的 warp 会完成一次形状为 `.m16n8k8` 的 MMA 运算。

矩阵元素分布到 warp 的各线程中，每个线程持有矩阵的一个片段。

**乘数 A**

`.f16` 与 `.bf16` 类型下，A 的片段组成如下表所示：

![m16n8k8 .f16/.bf16 的 A 片段](../../all_in_one/7.8/images/mma/table-9.7.13.4.7-A-f16.png)

各线程持有的片段布局如下图所示：

![m16n8k8 .f16/.bf16 的 A 矩阵片段布局](../../all_in_one/7.8/images/mma/fig-9.7.13.4.7-A-f16.png)

行、列坐标可按下面的公式计算：

```
groupID = %laneid >> 2
threadID_in_group = %laneid % 4

row = groupID for a0 and a1
      groupID + 8 for a2 and a3

col = threadID_in_group * 2 + (i & 0x1) for ai where i = {0,..,3}
```

`.tf32` 类型下，A 的片段组成如下表所示：

![m16n8k8 .tf32 的 A 片段](../../all_in_one/7.8/images/mma/table-9.7.13.4.7-A-tf32.png)

各线程持有的片段布局如下图所示：

![m16n8k8 .tf32 的 A 矩阵片段布局](../../all_in_one/7.8/images/mma/fig-9.7.13.4.7-A-tf32.png)

行、列坐标可按下面的公式计算：

```
groupID = %laneid >> 2
threadID_in_group = %laneid % 4

row = groupID for a0 and a2
      groupID + 8 for a1 and a3

col = threadID_in_group for a0 and a1
      threadID_in_group + 4 for a2 and a3
```

`.f64` 类型下，A 的片段组成如下表所示：

![m16n8k8 .f64 的 A 片段](../../all_in_one/7.8/images/mma/table-9.7.13.4.7-A-f64.png)

PS: `.f64` 与 `.tf32` 的 A 片段槽位布局相同，因此共用同一张布局图。

各线程持有的片段布局与 `.tf32` 相同，行、列坐标也按上面的公式计算。

**乘数 B**

`.f16` 与 `.bf16` 类型下，B 的片段组成如下表所示：

![m16n8k8 .f16/.bf16 的 B 片段](../../all_in_one/7.8/images/mma/table-9.7.13.4.7-B-f16.png)

各线程持有的片段布局如下图所示：

![m16n8k8 .f16/.bf16 的 B 矩阵片段布局](../../all_in_one/7.8/images/mma/fig-9.7.13.4.7-B-f16.png)

行、列坐标可按下面的公式计算：

```
groupID = %laneid >> 2
threadID_in_group = %laneid % 4

row = (threadID_in_group * 2) + i for bi where i = {0, 1}

col = groupID
```

`.tf32` 类型下，B 的片段组成如下表所示：

![m16n8k8 .tf32 的 B 片段](../../all_in_one/7.8/images/mma/table-9.7.13.4.7-B-tf32.png)

各线程持有的片段布局如下图所示：

![m16n8k8 .tf32 的 B 矩阵片段布局](../../all_in_one/7.8/images/mma/fig-9.7.13.4.7-B-tf32.png)

行、列坐标可按下面的公式计算：

```
groupID = %laneid >> 2
threadID_in_group = %laneid % 4

row = threadID_in_group for b0
      threadID_in_group + 4 for b1

col = groupID
```

`.f64` 类型下，B 的片段组成如下表所示：

![m16n8k8 .f64 的 B 片段](../../all_in_one/7.8/images/mma/table-9.7.13.4.7-B-f64.png)

PS: `.f64` 与 `.tf32` 的 B 片段槽位布局相同，因此共用同一张布局图。

各线程持有的片段布局与 `.tf32` 相同，行、列坐标也按上面的公式计算。

**累加器 C 或 D**

`.f16`、`.bf16` 和 `.tf32` 类型下，C（或 D）的片段组成如下表所示：

![m16n8k8 .f16/.bf16/.tf32 的 C/D 片段](../../all_in_one/7.8/images/mma/table-9.7.13.4.7-C-f16.png)

各线程持有的片段布局如下图所示：

![m16n8k8 的 C 矩阵片段布局](../../all_in_one/7.8/images/mma/fig-9.7.13.4.7-C.png)

行、列坐标可按下面的公式计算：

```
groupID = %laneid >> 2
threadID_in_group = %laneid % 4

row = groupID for c0 and c1
      groupID + 8 for c2 and c3

col = (threadID_in_group * 2) + (i & 0x1) for ci where i = {0,..,3}
```

`.f64` 类型下，C（或 D）的片段组成如下表所示：

![m16n8k8 .f64 的 C/D 片段](../../all_in_one/7.8/images/mma/table-9.7.13.4.7-C-f64.png)

PS: `.f64` 与上一节的 C/D 片段槽位布局相同，因此共用同一张布局图；行、列坐标也按上面的公式计算。

#### 9.7.13.4.8. Matrix Fragments for mma.m16n8k16 with floating point type

执行浮点类型 `mma.m16n8k16` 的 warp 完成的是一次形状为 `.m16n8k16` 的 MMA 运算。

矩阵元素分散在 warp 的 32 个线程中，因此每个线程只持有矩阵的一个片段（fragment）。

**乘数 A**

`.f16` 与 `.bf16` 类型下，A 的片段由 4 个 `.f16x2` 寄存器组成，每个寄存器包含矩阵 A 的 2 个 `.f16`/`.bf16` 元素，共 8 个元素 a0～a7。

![mma.m16n8k16 的 A 片段（.f16/.bf16）](../../all_in_one/7.8/images/mma/table-9.7.13.4.8-A-f16.png)

各线程持有的片段布局如下图所示：

![mma.m16n8k16 的 A 矩阵片段布局（.f16/.bf16）](../../all_in_one/7.8/images/mma/fig-9.7.13.4.8-A-f16.png)

图中 `T0`～`T31` 表示 warp 内的 lane，花括号中的 `a0`～`a7` 表示该 lane 持有的片段元素；表头的 `R\C` 中，R 表示行、C 表示列。由于 `.f16x2` 一次打包两个 half，`a0` 和 `a1` 实际存放在同一个 32-bit 寄存器的低 16 位和高 16 位中。

片段元素的行、列坐标可以按下面的公式计算：

```
groupID           = %laneid >> 2
threadID_in_group = %laneid % 4

row = groupID          for ai where 0 <= i < 2 || 4 <= i < 6
      groupID + 8      otherwise

col = (threadID_in_group * 2) + (i & 0x1)          for ai where i < 4
      (threadID_in_group * 2) + (i & 0x1) + 8      for ai where i >= 4
```

也就是说，a0/a1 与 a4/a5 位于第 `groupID` 行（列相差 8），a2/a3 与 a6/a7 位于第 `groupID + 8` 行。

`.f64` 类型下，A 的片段由 8 个 `.f64` 寄存器组成，每个寄存器存放 1 个 `.f64` 元素，共 8 个元素 a0～a7。

![mma.m16n8k16 的 A 片段（.f64）](../../all_in_one/7.8/images/mma/table-9.7.13.4.8-A-f64.png)

各线程持有的片段布局如下图所示：

![mma.m16n8k16 的 A 矩阵片段布局（.f64）](../../all_in_one/7.8/images/mma/fig-9.7.13.4.8-A-f64.png)

片段元素的行、列坐标可以按下面的公式计算：

```
groupID           = %laneid >> 2
threadID_in_group = %laneid % 4

row = groupID                               for ai where i % 2 = 0
      groupID + 8                           otherwise

col = (i * 2) + threadID_in_group           for ai where i % 2 = 0
      (i * 2) - 2 + (threadID_in_group)     otherwise
```

PS: 原文 `.f64` 的 `col` 公式在 `otherwise` 分支少了一个右括号，这里按语义补全。

偶数下标的 a0/a2/a4/a6 位于第 `groupID` 行，列号为 `2i + threadID_in_group`；奇数下标的 a1/a3/a5/a7 位于第 `groupID + 8` 行，列号为 `2(i-1) + threadID_in_group`。

**乘数 B**

`.f16` 与 `.bf16` 类型下，B 的片段由 2 个 `.f16x2` 寄存器组成，每个寄存器包含矩阵 B 的 2 个 `.f16`/`.bf16` 元素，共 4 个元素 b0～b3。

![mma.m16n8k16 的 B 片段（.f16/.bf16）](../../all_in_one/7.8/images/mma/table-9.7.13.4.8-B-f16.png)

各线程持有的片段布局如下图所示：

![mma.m16n8k16 的 B 矩阵片段布局（.f16/.bf16）](../../all_in_one/7.8/images/mma/fig-9.7.13.4.8-B-f16.png)

片段元素的行、列坐标可以按下面的公式计算：

```
groupID           = %laneid >> 2
threadID_in_group = %laneid % 4

row = (threadID_in_group * 2) + (i & 0x1)           for bi where i < 2
      (threadID_in_group * 2) + (i & 0x1) + 8       for bi where i >= 2

col = groupID
```

b0/b1 分别位于第 `2t`、`2t+1` 行，b2/b3 分别位于第 `2t+8`、`2t+9` 行，列号均为 `groupID`，其中 `t = threadID_in_group`。

`.f64` 类型下，B 的片段由 4 个 `.f64` 寄存器组成，每个寄存器存放 1 个 `.f64` 元素，共 4 个元素 b0～b3。

![mma.m16n8k16 的 B 片段（.f64）](../../all_in_one/7.8/images/mma/table-9.7.13.4.8-B-f64.png)

PS: 原表 B 的 `.f64` 一行表头写作 `.atype`，按上下文应为 `.btype`。

各线程持有的片段布局如下图所示：

![mma.m16n8k16 的 B 矩阵片段布局（.f64）](../../all_in_one/7.8/images/mma/fig-9.7.13.4.8-B-f64.png)

片段元素的行、列坐标可以按下面的公式计算：

```
groupID           = %laneid >> 2
threadID_in_group = %laneid % 4

row = threadID_in_group + (i * 4)           for bi where i < 4

col = groupID
```

b0～b3 的列号均为 `groupID`，行号依次为 `t`、`t+4`、`t+8`、`t+12`。

**累加器 C 或 D**

`.f64` 类型下，C（或 D）的片段由 4 个 `.f64` 寄存器组成，每个寄存器存放 1 个 `.f64` 元素，共 4 个元素 c0～c3。

`.f32` 类型下，C（或 D）的片段由 4 个 `.f32` 寄存器组成，每个寄存器存放 1 个 `.f32` 元素，共 4 个元素 c0～c3。

`.f16` 类型下，C（或 D）的片段由 2 个 `.f16x2` 寄存器组成，每个寄存器包含 2 个 `.f16` 元素，共 4 个元素 c0～c3。

![mma.m16n8k16 的 C/D 片段（.f16/.f32/.f64）](../../all_in_one/7.8/images/mma/table-9.7.13.4.8-C.png)

PS: 原表 `.f64` 一行写作 “four `.64` registers”，这里理解为 4 个 64-bit（`.f64`）寄存器。

各线程持有的片段布局如下图所示：

![mma.m16n8k16 的 C 矩阵片段布局](../../all_in_one/7.8/images/mma/fig-9.7.13.4.8-C-f16.png)

片段元素的行、列坐标可以按下面的公式计算：

```
groupID           = %laneid >> 2
threadID_in_group = %laneid % 4

row = groupID                               for ci where i < 2
      groupID + 8                           for ci where i >= 2

col = (threadID_in_group * 2) + (i & 0x1)   for ci where i = {0,..,3}
```

c0/c1 位于第 `groupID` 行，c2/c3 位于第 `groupID + 8` 行；列号分别为 `2 * threadID_in_group` 和 `2 * threadID_in_group + 1`。对 `.f16` 累加器来说，c0/c1 打包在同一个 `.f16x2` 寄存器中，c2/c3 打包在另一个寄存器中。


#### 9.7.13.4.9. Matrix Fragments for mma.m16n8k16 with integer type

执行 `.u8` 或 `.s8` 整型 `mma.m16n8k16` 的 warp 会完成一次形状为 `.m16n8k16` 的 MMA 运算。

矩阵元素分布到 warp 的各线程中，每个线程持有矩阵的一个片段。

**乘数 A**

A 的片段组成如下表所示：

![m16n8k16 整型的 A 片段](../../all_in_one/7.8/images/mma/table-9.7.13.4.9-A.png)

各线程持有的片段布局如下图所示：

![m16n8k16 整型的 A 矩阵片段布局](../../all_in_one/7.8/images/mma/fig-9.7.13.4.9-A-i8.png)

行、列坐标可按下面的公式计算：

```
groupID = %laneid >> 2
threadID_in_group = %laneid % 4

row = groupID for ai where i < 4
      groupID + 8 for ai where i >= 4

col = (threadID_in_group * 4) + (i & 0x3) for ai where i = {0,..,7}
```

**乘数 B**

B 的片段组成如下表所示：

![m16n8k16 整型的 B 片段](../../all_in_one/7.8/images/mma/table-9.7.13.4.9-B.png)

各线程持有的片段布局如下图所示：

![m16n8k16 整型的 B 矩阵片段布局](../../all_in_one/7.8/images/mma/fig-9.7.13.4.9-B-i8.png)

行、列坐标可按下面的公式计算：

```
groupID = %laneid >> 2
threadID_in_group = %laneid % 4

row = (threadID_in_group * 4) + i for bi where i = {0,..,3}

col = groupID
```

**累加器 C 或 D**

C（或 D）的片段组成如下表所示：

![m16n8k16 整型的 C/D 片段](../../all_in_one/7.8/images/mma/table-9.7.13.4.9-C.png)

各线程持有的片段布局如下图所示：

![m16n8k16 整型的 C 矩阵片段布局](../../all_in_one/7.8/images/mma/fig-9.7.13.4.9-C-i8.png)

行、列坐标可按下面的公式计算：

```
groupID = %laneid >> 2
threadID_in_group = %laneid % 4

row = groupID for ci where i < 2
      groupID + 8 for ci where i >= 2

col = (threadID_in_group * 2) + (i & 0x1) for ci where i = {0,..,3}
```

#### 9.7.13.4.10. Matrix Fragments for mma.m16n8k32

执行 `mma.m16n8k32` 的 warp 会完成一次形状为 `.m16n8k32` 的 MMA 运算。该形状同时支持 `.s4`/`.u4` 子字节整型和 `.s8`/`.u8` 整型乘数。

矩阵元素分布到 warp 的各线程中，每个线程持有矩阵的一个片段。

**乘数 A**

`.s4` 或 `.u4` 类型下，A 的片段组成如下表所示：

![m16n8k32 .s4/.u4 的 A 片段](../../all_in_one/7.8/images/mma/table-9.7.13.4.10-A-i4.png)

各线程持有的片段布局如下图所示：

![m16n8k32 .s4/.u4 的 A 矩阵片段布局](../../all_in_one/7.8/images/mma/fig-9.7.13.4.10-A-i4.png)

行、列坐标可按下面的公式计算：

```
groupID = %laneid >> 2
threadID_in_group = %laneid % 4

row = groupID for ai where i < 8
      groupID + 8 for ai where i >= 8

col = (threadID_in_group * 8) + (i & 0x7) for ai where i = {0,..,15}
```

`.s8` 或 `.u8` 类型下，A 的片段组成如下表所示：

![m16n8k32 .s8/.u8 的 A 片段](../../all_in_one/7.8/images/mma/table-9.7.13.4.10-A-i8.png)

各线程持有的片段布局如下图所示：

![m16n8k32 .s8/.u8 的 A 矩阵片段布局](../../all_in_one/7.8/images/mma/fig-9.7.13.4.10-A-i8.png)

行、列坐标可按下面的公式计算：

```
groupID = %laneid >> 2
threadID_in_group = %laneid % 4

row = groupID for ai where 0 <= i < 4 || 8 <= i < 12
      groupID + 8 otherwise

col = (threadID_in_group * 4) + (i & 0x3) for ai where i < 8
      (threadID_in_group * 4) + (i & 0x3) + 16 for ai where i >= 8
```

**乘数 B**

`.s4` 或 `.u4` 类型下，B 的片段组成如下表所示：

![m16n8k32 .s4/.u4 的 B 片段](../../all_in_one/7.8/images/mma/table-9.7.13.4.10-B-i4.png)

各线程持有的片段布局如下图所示：

![m16n8k32 .s4/.u4 的 B 矩阵片段布局](../../all_in_one/7.8/images/mma/fig-9.7.13.4.10-B-i4.png)

行、列坐标可按下面的公式计算：

```
groupID = %laneid >> 2
threadID_in_group = %laneid % 4

row = (threadID_in_group * 8) + (i & 0x7) for bi where i = {0,..,7}

col = groupID
```

`.s8` 或 `.u8` 类型下，B 的片段组成如下表所示：

![m16n8k32 .s8/.u8 的 B 片段](../../all_in_one/7.8/images/mma/table-9.7.13.4.10-B-i8.png)

各线程持有的片段布局分两张图给出：

![m16n8k32 .s8/.u8 的 B 矩阵片段布局（part 1）](../../all_in_one/7.8/images/mma/fig-9.7.13.4.10-B-i8-1.png)

![m16n8k32 .s8/.u8 的 B 矩阵片段布局（part 2）](../../all_in_one/7.8/images/mma/fig-9.7.13.4.10-B-i8-2.png)

行、列坐标可按下面的公式计算：

```
groupID = %laneid >> 2
threadID_in_group = %laneid % 4

row = (threadID_in_group * 4) + (i & 0x3) for bi where i < 4
      (threadID_in_group * 4) + (i & 0x3) + 16 for bi where i >= 4

col = groupID
```

**累加器 C 或 D**

C（或 D）的片段组成如下表所示：

![m16n8k32 的 C/D 片段](../../all_in_one/7.8/images/mma/table-9.7.13.4.10-C.png)

各线程持有的片段布局如下图所示：

![m16n8k32 的 C 矩阵片段布局](../../all_in_one/7.8/images/mma/fig-9.7.13.4.10-C.png)

行、列坐标可按下面的公式计算：

```
groupID = %laneid >> 2
threadID_in_group = %laneid % 4

row = groupID for ci where i < 2
      groupID + 8 for ci where i >= 2

col = (threadID_in_group * 2) + (i & 0x1) for ci where i = {0,..,3}
```

#### 9.7.13.4.11. Matrix Fragments for mma.m16n8k64

执行 `mma.m16n8k64` 的 warp 会完成一次形状为 `.m16n8k64` 的 MMA 运算。该形状使用 `.s4`/`.u4` 子字节整型乘数。

矩阵元素分布到 warp 的各线程中，每个线程持有矩阵的一个片段。

**乘数 A**

A 的片段组成如下表所示：

![m16n8k64 的 A 片段](../../all_in_one/7.8/images/mma/table-9.7.13.4.11-A.png)

各线程持有的片段布局如下图所示：

![m16n8k64 的 A 矩阵片段布局](../../all_in_one/7.8/images/mma/fig-9.7.13.4.11-A.png)

行、列坐标可按下面的公式计算：

```
groupID = %laneid >> 2
threadID_in_group = %laneid % 4

row = groupID for ai where 0 <= i < 8 || 16 <= i < 24
      groupID + 8 otherwise

col = (threadID_in_group * 8) + (i & 0x7) for ai where i < 16
      (threadID_in_group * 8) + (i & 0x7) + 32 for ai where i >= 16
```

**乘数 B**

B 的片段组成如下表所示：

![m16n8k64 的 B 片段](../../all_in_one/7.8/images/mma/table-9.7.13.4.11-B.png)

各线程持有的片段布局分两张图给出：

![m16n8k64 的 B 矩阵片段布局（part 1）](../../all_in_one/7.8/images/mma/fig-9.7.13.4.11-B-1.png)

![m16n8k64 的 B 矩阵片段布局（part 2）](../../all_in_one/7.8/images/mma/fig-9.7.13.4.11-B-2.png)

行、列坐标可按下面的公式计算：

```
groupID = %laneid >> 2
threadID_in_group = %laneid % 4

row = (threadID_in_group * 8) + (i & 0x7) for bi where i < 8
      (threadID_in_group * 8) + (i & 0x7) + 32 for bi where i >= 8

col = groupID
```

**累加器 C 或 D**

C（或 D）的片段组成如下表所示：

![m16n8k64 的 C/D 片段](../../all_in_one/7.8/images/mma/table-9.7.13.4.11-C.png)

各线程持有的片段布局如下图所示：

![m16n8k64 的 C 矩阵片段布局](../../all_in_one/7.8/images/mma/fig-9.7.13.4.11-C.png)

行、列坐标可按下面的公式计算：

```
groupID = %laneid >> 2
threadID_in_group = %laneid % 4

row = groupID for ci where i < 2
      groupID + 8 for ci where i >= 2

col = (threadID_in_group * 2) + (i & 0x1) for ci where i = {0,..,3}
```

#### 9.7.13.4.12. Matrix Fragments for mma.m16n8k128

执行 `mma.m16n8k128` 的 warp 会完成一次形状为 `.m16n8k128` 的 MMA 运算。该形状使用 `.b1` 单比特乘数。

矩阵元素分布到 warp 的各线程中，每个线程持有矩阵的一个片段。

**乘数 A**

A 的片段组成如下表所示：

![m16n8k128 的 A 片段](../../all_in_one/7.8/images/mma/table-9.7.13.4.12-A.png)

各线程持有的片段布局如下图所示：

![m16n8k128 的 A 矩阵片段布局](../../all_in_one/7.8/images/mma/fig-9.7.13.4.12-A.png)

行、列坐标可按下面的公式计算：

```
groupID = %laneid >> 2
threadID_in_group = %laneid % 4

row = groupID for ai where i < 32
      groupID + 8 for ai where i >= 32

col = (threadID_in_group * 32) + (i & 0x1F) for ai where i = {0, ...,63}
```

**乘数 B**

B 的片段组成如下表所示：

![m16n8k128 的 B 片段](../../all_in_one/7.8/images/mma/table-9.7.13.4.12-B.png)

各线程持有的片段布局如下图所示：

![m16n8k128 的 B 矩阵片段布局](../../all_in_one/7.8/images/mma/fig-9.7.13.4.12-B.png)

行、列坐标可按下面的公式计算：

```
groupID = %laneid >> 2
threadID_in_group = %laneid % 4

row = (threadID_in_group * 32) + i for bi where i = {0,...,31}

col = groupID
```

**累加器 C 或 D**

C（或 D）的片段组成如下表所示：

![m16n8k128 的 C/D 片段](../../all_in_one/7.8/images/mma/table-9.7.13.4.12-C.png)

各线程持有的片段布局如下图所示：

![m16n8k128 的 C 矩阵片段布局](../../all_in_one/7.8/images/mma/fig-9.7.13.4.12-C.png)

行、列坐标可按下面的公式计算：

```
groupID = %laneid >> 2
threadID_in_group = %laneid % 4

row = groupID for ci where i < 2
      groupID + 8 for ci where i >= 2

col = (threadID_in_group * 2) + (i & 0x1) for ci where i = {0, 1, 2, 3}
```

#### 9.7.13.4.13. Matrix Fragments for mma.m16n8k256

执行 `mma.m16n8k256` 的 warp 会完成一次形状为 `.m16n8k256` 的 MMA 运算。该形状使用 `.b1` 单比特乘数。

矩阵元素分布到 warp 的各线程中，每个线程持有矩阵的一个片段。

**乘数 A**

A 的片段组成如下表所示：

![m16n8k256 的 A 片段](../../all_in_one/7.8/images/mma/table-9.7.13.4.13-A.png)

各线程持有的片段布局如下图所示：

![m16n8k256 的 A 矩阵片段布局](../../all_in_one/7.8/images/mma/fig-9.7.13.4.13-A.png)

行、列坐标可按下面的公式计算：

```
groupID = %laneid >> 2
threadID_in_group = %laneid % 4

row = groupID for ai where 0 <= i < 32 || 64 <= i < 96
      groupID + 8 otherwise

col = (threadID_in_group * 32) + i for ai where i < 64
      (threadID_in_group * 32) + (i & 0x1F) + 128 for ai where i >= 64
```

**乘数 B**

B 的片段组成如下表所示：

![m16n8k256 的 B 片段](../../all_in_one/7.8/images/mma/table-9.7.13.4.13-B.png)

各线程持有的片段布局分两张图给出：

![m16n8k256 的 B 矩阵片段布局（part 1）](../../all_in_one/7.8/images/mma/fig-9.7.13.4.13-B-1.png)

![m16n8k256 的 B 矩阵片段布局（part 2）](../../all_in_one/7.8/images/mma/fig-9.7.13.4.13-B-2.png)

行、列坐标可按下面的公式计算：

```
groupID = %laneid >> 2
threadID_in_group = %laneid % 4

row = (threadID_in_group * 32) + (i & 0x1F) for bi where i < 32
      (threadID_in_group * 32) + (i & 0x1F) + 128 for bi where i >= 32

col = groupID
```

**累加器 C 或 D**

C（或 D）的片段组成如下表所示：

![m16n8k256 的 C/D 片段](../../all_in_one/7.8/images/mma/table-9.7.13.4.13-C.png)

各线程持有的片段布局如下图所示：

![m16n8k256 的 C 矩阵片段布局](../../all_in_one/7.8/images/mma/fig-9.7.13.4.13-C.png)

行、列坐标可按下面的公式计算：

```
groupID = %laneid >> 2
threadID_in_group = %laneid % 4

row = groupID for ci where i < 2
      groupID + 8 for ci where i >= 2

col = (threadID_in_group * 2) + (i & 0x1) for ci where i = {0, 1, 2, 3}
```


#### 9.7.13.4.14. Multiply-and-Accumulate Instruction: mma

执行矩阵乘加运算。

用法：

半精度浮点类型：

```
mma.sync.aligned.m8n8k4.alayout.blayout.dtype.f16.f16.ctype d, a, b, c;
mma.sync.aligned.m16n8k8.row.col.dtype.f16.f16.ctype d, a, b, c;
mma.sync.aligned.m16n8k16.row.col.dtype.f16.f16.ctype d, a, b, c;

.alayout = {.row, .col};
.blayout = {.row, .col};
.ctype = {.f16, .f32};
.dtype = {.f16, .f32};
```

备用浮点类型：

```
mma.sync.aligned.m16n8k4.row.col.f32.tf32.tf32.f32 d, a, b, c;
mma.sync.aligned.m16n8k8.row.col.f32.atype.btype.f32 d, a, b, c;
mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 d, a, b, c;

.atype = {.bf16, .tf32};
.btype = {.bf16, .tf32};
```

双精度浮点类型：

```
mma.sync.aligned.shape.row.col.f64.f64.f64.f64 d, a, b, c;

.shape = {.m8n8k4, .m16n8k4, .m16n8k8, .m16n8k16};
```

PS: 原文此处写作 `.m8n84`，应为 `.m8n8k4` 的笔误，这里已修正。

整型：

```
mma.sync.aligned.shape.row.col{.satfinite}.s32.atype.btype.s32 d, a, b, c;

.shape = {.m8n8k16, .m16n8k16, .m16n8k32}
.atype = {.u8, .s8};
.btype = {.u8, .s8};

mma.sync.aligned.shape.row.col{.satfinite}.s32.atype.btype.s32 d, a, b, c;

.shape = {.m8n8k32, .m16n8k32, .m16n8k64}
.atype = {.u4, .s4};
.btype = {.u4, .s4};
```

单比特：

```
mma.sync.aligned.shape.row.col.s32.b1.b1.s32.bitOp.popc d, a, b, c;

.bitOp = {.xor, .and}
.shape = {.m8n8k128, .m16n8k128, .m16n8k256}
```

指令描述：

1. 执行一次 `MxNxK` 的矩阵乘加运算 `D = A * B + C`：A 是 `MxK` 矩阵，B 是 `KxN` 矩阵，C、D 是 `MxN` 矩阵；
2. 执行 `mma.sync.m8n8k4` 的 warp 会完成 4 次矩阵乘加运算；其余 `mma.sync` 指令每个 warp 只完成一次矩阵乘加运算；
3. 对于单比特 `mma.sync`，乘法被替换为一系列逻辑操作：`mma.xor.popc` 和 `mma.and.popc` 分别计算 A 的 k-bit 行与 B 的 k-bit 列的 XOR、AND，然后统计结果中置位的比特数（popc）。该结果加到 C 的对应元素上，再写入 D；
4. 操作数 `a`、`b` 分别表示乘数矩阵 A、B，`c`、`d` 分别表示累加器矩阵和目标矩阵；它们都按片段的形式分布到 warp 的各线程中；
5. 每个线程中的寄存器保存矩阵的一个片段，片段组成见“Matrix multiply-accumulate operation using mma instruction”一节；
6. `.dtype`、`.atype`、`.btype`、`.ctype` 分别表示矩阵 D、A、B、C 中元素的数据类型。特定形状有类型限制：
   - `.m8n8k4`：当 `.ctype` 为 `.f32` 时，`.dtype` 也必须是 `.f32`；
   - `.m16n8k8`：`.dtype` 必须与 `.ctype` 相同，`.atype` 必须与 `.btype` 相同；
7. `.alayout`、`.blayout` 分别表示矩阵 A、B 的行主序/列主序布局；
8. `.f16` 浮点运算的精度与舍入：A、B 的逐元素乘法至少按单精度执行；当 `.ctype` 或 `.dtype` 为 `.f32` 时，中间值累加至少按单精度执行；当 `.ctype` 和 `.dtype` 都为 `.f16` 时，累加至少按半精度执行。累加顺序、舍入以及非规格化输入的处理未规定；
9. `.bf16`、`.tf32` 浮点运算的精度与舍入：A、B 的逐元素乘法按指定精度执行，中间值累加至少按单精度执行。累加顺序、舍入以及非规格化输入的处理未规定；
10. `.f64` 浮点运算的精度与舍入：逐元素乘加的精度与 `.f64` 精度的融合乘加相同。支持的舍入修饰符为：`.rn` 尾数最低位就近舍入到偶数（默认）；`.rz` 向零舍入；`.rm` 向负无穷舍入；`.rp` 向正无穷舍入；
11. 整型运算：整型 mma 使用 `.s32` 累加器。`.satfinite` 表示溢出时把累加值限制在 `MIN_INT32..MAX_INT32` 范围内；未指定 `.satfinite` 时，累加值按回绕处理；
12. `.sync` 是必需修饰符，表示执行线程要等待 warp 内所有线程都执行同一条 `mma` 后才继续；
13. `.aligned` 是必需修饰符，表示 warp 内所有线程必须执行同一条 `mma`。在条件执行的代码中，只有确定 warp 内所有线程的条件求值结果一致时才能使用，否则行为未定义；
14. 如果同一 warp 内所有线程使用的 qualifier 不同，或 warp 内已有线程退出，则 `mma` 的行为未定义。

注意事项：

1. PTX ISA 6.4 引入基础指令以及 `.f16` 的 `.m8n8k4` 形状；6.5 引入 `.f16` 的 `.m16n8k8`、`.u8/.s8` 的 `.m8n8k16`、`.u4/.s4` 的 `.m8n8k32`；
2. PTX ISA 7.0 引入 `.f64` 的 `.m8n8k4`、`.f16` 的 `.m16n8k16`、`.bf16`/`.tf32` 形状、整型的 `.m16n8k*` 形状以及单比特形状；
3. PTX ISA 7.1 引入单比特 mma 的 `.and` 操作；
4. PTX ISA 7.8 引入 `.f64` 的 `.m16n8k4`、`.m16n8k8`、`.m16n8k16` 形状；
5. 使用 `.m16n8k4`、`.m16n8k8`、`.m16n8k16` 的 `.f64` mma 时，编译至少需要 64 个寄存器；
6. 目标架构：基础 mma 和 `.f16` 的 `.m8n8k4` 需要 `sm_70` 及以上；`.f16` 的 `.m16n8k8`、整型的 `.m8n8k*`、单比特的 `.m8n8k128` 需要 `sm_75` 及以上；`.f64` 的 `.m8n8k4`、`.f16` 的 `.m16n8k16`、`.bf16`/`.tf32`、整型的 `.m16n8k*`、单比特的 `.m16n8k128/.m16n8k256` 以及 `.and` 操作需要 `sm_80` 及以上；`.f64` 的 `.m16n8k4/.m16n8k8/.m16n8k16` 需要 `sm_90` 及以上；
7. `mma.sync.m8n8k4` 针对 `sm_70` 优化，在其他目标架构上性能可能明显下降。

示例（节选）：

```
// .f16 乘数，.f32 累加：m16n8k16
.reg .f16x2 %Ra<4>, %Rb<2>;
.reg .f32 %Rc<4>, %Rd<4>;
mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
{%Rd0, %Rd1, %Rd2, %Rd3},
{%Ra0, %Ra1, %Ra2, %Ra3},
{%Rb0, %Rb1},
{%Rc0, %Rc1, %Rc2, %Rc3};

// .bf16 乘数，.f32 累加：m16n8k16
.reg .f16x2 %Ra<4>, %Rb<2>;
.reg .f32 %Rc<4>, %Rd<4>;
mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32
{%Rd0, %Rd1, %Rd2, %Rd3},
{%Ra0, %Ra1, %Ra2, %Ra3},
{%Rb0, %Rb1},
{%Rc0, %Rc1, %Rc2, %Rc3};

// .s8 乘数，.s32 累加：m16n8k16
.reg .b32 %Ra<2>, %Rb, %Rc<4>, %Rd<4>;
mma.sync.aligned.m16n8k16.row.col.satfinite.s32.s8.s8.s32
{%Rd0, %Rd1, %Rd2, %Rd3},
{%Ra0, %Ra1},
{%Rb},
{%Rc0, %Rc1, %Rc2, %Rc3};

// 单比特乘数：m16n8k256
.reg .b32 %Ra<4>, %Rb<2>, %Rc<4>, %Rd<4>;
mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.xor.popc
{%Rd0, %Rd1, %Rd2, %Rd3},
{%Ra0, %Ra1, %Ra2, %Ra3},
{%Rb0, %Rb1},
{%Rc0, %Rc1, %Rc2, %Rc3};

// .f64 乘数：m16n8k16
.reg .f64 %Ra<8>, %Rb<4>, %Rc<4>, %Rd<4>;
mma.sync.aligned.m16n8k16.row.col.f64.f64.f64.f64.rn
{%Rd0, %Rd1, %Rd2, %Rd3},
{%Ra0, %Ra1, %Ra2, %Ra3, %Ra4, %Ra5, %Ra6, %Ra7},
{%Rb0, %Rb1, %Rb2, %Rb3},
{%Rc0, %Rc1, %Rc2, %Rc3};
```

PS: 原文 bf16 示例的寄存器声明为 `%Ra<2>`、`%Rb<1>`，与后面使用的 4 个 A 寄存器、2 个 B 寄存器不一致；这里按片段表修正为 `%Ra<4>`、`%Rb<2>`。


#### 9.7.13.4.15. Warp-level matrix load instruction: ldmatrix

从共享内存中协作加载一个或多个矩阵，供 mma 指令使用。

用法：

```
ldmatrix.sync.aligned.shape.num{.trans}{.ss}.type r, [p];

.shape = {.m8n8};
.num = {.x1, .x2, .x4};
.ss = {.shared{::cta}};
.type = {.b16};
```

指令描述：

1. 在 warp 内所有线程的协作下，从 `p` 指定的 `.shared` 状态空间地址加载一个或多个矩阵到目标寄存器 `r`；
2. 如果没有指定状态空间，则使用通用寻址，此时 `p` 中的地址必须指向 `.shared` 空间；如果通用地址不在 `.shared` 状态空间内，行为未定义；
3. `.shape` 表示待加载矩阵的维度；`.type` 为 `.b16`，表示每个矩阵元素占 16 位；
4. `.num` 的 `.x1`、`.x2`、`.x4` 分别表示加载 1、2、4 个矩阵；
5. `.sync` 是必需修饰符，表示执行线程要等待 warp 内所有线程都执行同一条 `ldmatrix` 后才继续；
6. `.aligned` 是必需修饰符，表示 warp 内所有线程必须执行同一条 `ldmatrix`。在条件执行的代码中，只有确定所有线程的条件求值结果一致时才能使用，否则行为未定义；
7. 如果所有线程使用的 qualifier 不同，或 warp 内已有线程退出，则 `ldmatrix` 的行为未定义；
8. 目标操作数 `r` 是由花括号包围的向量表达式，按 `.num` 的取值包含 1、2 或 4 个 32-bit 寄存器；每个分量保存对应矩阵的一个片段；
9. `p` 支持的寻址方式见“Addresses as Operands”一节；
10. 相邻的行在内存中不必连续。每个矩阵所需的 8 个地址由 8 个线程提供，具体取决于 `.num`，如下表所示。每个地址对应矩阵一行的起始位置：`addr0`～`addr7` 对应第一个矩阵的各行，`addr8`～`addr15` 对应第二个矩阵的各行，依此类推：

![ldmatrix 的地址分配](../../all_in_one/7.8/images/mma/table-9.7.13.4.15-ldmatrix-addr.png)

11. 注意：目标架构为 `sm_75` 及以下时，所有线程都必须提供有效地址，否则行为未定义。对于 `.num = .x1` 和 `.num = .x2`，可以把低编号线程中的地址复制到高编号线程，以满足这一要求；
12. 读取 8x8 矩阵时，4 个连续线程组成的一组会加载 16 字节，因此矩阵地址必须按相应大小自然对齐；
13. warp 中的每个线程加载一行的片段：线程 0 的寄存器 `r` 得到该行的第一个片段，依此类推。4 个线程组成的一组负责加载矩阵的一整行，如下表所示：

![ldmatrix 返回的片段](../../all_in_one/7.8/images/mma/fig-9.7.13.4.15-ldmatrix.png)

14. 当 `.num = .x2` 时，第二个矩阵的元素按上表的布局加载到每个线程的下一个目标寄存器；当 `.num = .x4` 时，第三、第四个矩阵的元素依次加载到后续目标寄存器；
15. 可选修饰符 `.trans` 表示矩阵按列主序加载；
16. 在内存一致性模型中，`ldmatrix` 被视为弱内存操作。

注意事项：

1. PTX ISA 6.5 引入；
2. `::cta` 子限定符在 PTX ISA 7.8 引入；
3. 需要 `sm_75` 及以上架构。

例子：

```
// 使用 64-bit 地址加载单个 8x8 矩阵
.reg .b64 addr;
.reg .b32 d;
ldmatrix.sync.aligned.m8n8.x1.shared::cta.b16 {d}, [addr];

// 按列主序加载两个 8x8 矩阵
.reg .b64 addr;
.reg .b32 d<2>;
ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {d0, d1}, [addr];

// 加载四个 8x8 矩阵
.reg .b64 addr;
.reg .b32 d<4>;
ldmatrix.sync.aligned.m8n8.x4.b16 {d0, d1, d2, d3}, [addr];
```

#### 9.7.13.4.16. Warp-level matrix store instruction: stmatrix

把一或多个矩阵协作存储到共享内存中。

用法：

```
stmatrix.sync.aligned.shape.num{.trans}{.ss}.type [p], r;

.shape = {.m8n8};
.num = {.x1, .x2, .x4};
.ss = {.shared{::cta}};
.type = {.b16};
```

指令描述：

1. 在 warp 内所有线程的协作下，把一或多个矩阵存储到 `p` 指定的 `.shared` 状态空间地址；
2. 如果没有指定状态空间，则使用通用寻址，此时 `p` 中的地址必须指向 `.shared` 空间；如果通用地址不在 `.shared` 状态空间内，行为未定义；
3. `.shape` 表示待存储矩阵的维度；`.type` 为 `.b16`，表示每个矩阵元素占 16 位；
4. `.num` 的 `.x1`、`.x2`、`.x4` 分别表示存储 1、2、4 个矩阵；
5. `.sync` 是必需修饰符，表示执行线程要等待 warp 内所有线程都执行同一条 `stmatrix` 后才继续；
6. `.aligned` 是必需修饰符，表示 warp 内所有线程必须执行同一条 `stmatrix`。在条件执行的代码中，只有确定所有线程的条件求值结果一致时才能使用，否则行为未定义；
7. 如果所有线程使用的 qualifier 不同，或 warp 内已有线程退出，则 `stmatrix` 的行为未定义；
8. 源操作数 `r` 是由花括号包围的向量表达式，按 `.num` 的取值包含 1、2 或 4 个 32-bit 寄存器；每个分量保存对应矩阵的一个片段；
9. `p` 支持的寻址方式见“Addresses as Operands”一节；
10. 相邻的行在内存中不必连续。每个矩阵所需的 8 个地址由 8 个线程提供，具体取决于 `.num`，如下表所示。每个地址对应矩阵一行的起始位置：`addr0`～`addr7` 对应第一个矩阵的各行，`addr8`～`addr15` 对应第二个矩阵的各行，依此类推：

![stmatrix 的地址分配](../../all_in_one/7.8/images/mma/table-9.7.13.4.16-stmatrix-addr.png)

11. 存储 8x8 矩阵时，4 个连续线程组成的一组会存储 16 字节，因此矩阵地址必须按相应大小自然对齐；
12. warp 中的每个线程存储一行的片段：线程 0 从寄存器 `r` 存储该行的第一个片段，依此类推。4 个线程组成的一组负责存储矩阵的一整行，如下表所示：

![stmatrix 写入的片段](../../all_in_one/7.8/images/mma/fig-9.7.13.4.16-stmatrix.png)

13. 当 `.num = .x2` 时，第二个矩阵的元素按上表的布局从每个线程的下一个源寄存器存储；当 `.num = .x4` 时，第三、第四个矩阵的元素从后续源寄存器存储；
14. 可选修饰符 `.trans` 表示矩阵按列主序存储；
15. 在内存一致性模型中，`stmatrix` 被视为弱内存操作。

注意事项：

1. PTX ISA 7.8 引入；
2. 需要 `sm_90` 及以上架构。

例子：

```
// 使用 64-bit 地址存储单个 8x8 矩阵
.reg .b64 addr;
.reg .b32 r;
stmatrix.sync.aligned.m8n8.x1.shared.b16 [addr], {r};

// 按列主序存储两个 8x8 矩阵
.reg .b64 addr;
.reg .b32 r<2>;
stmatrix.sync.aligned.m8n8.x2.trans.shared::cta.b16 [addr], {r0, r1};

// 存储四个 8x8 矩阵
.reg .b64 addr;
.reg .b32 r<4>;
stmatrix.sync.aligned.m8n8.x4.b16 [addr], {r0, r1, r2, r3};
```

#### 9.7.13.4.17. Warp-level matrix transpose instruction: movmatrix

在 warp 内对寄存器中的矩阵做转置。

用法：

```
movmatrix.sync.aligned.shape.trans.type d, a;

.shape = {.m8n8};
.type = {.b16};
```

指令描述：

1. 在 warp 内所有线程的协作下，把行主序矩阵从源操作数 `a` 读出，并把转置后的元素写入目标操作数 `d`；
2. `.shape` 表示待转置矩阵的维度；`.type` 为 `.b16`，表示每个矩阵元素占 16 位；
3. `.sync` 是必需修饰符，表示执行线程要等待 warp 内所有线程都执行同一条 `movmatrix` 后才继续；
4. `.aligned` 是必需修饰符，表示 warp 内所有线程必须执行同一条 `movmatrix`。在条件执行的代码中，只有确定所有线程的条件求值结果一致时才能使用，否则行为未定义；
5. 操作数 `a`、`d` 都是 32-bit 寄存器，分别保存输入矩阵和结果矩阵的片段；
6. `.trans` 是必需修饰符，表示 `d` 中的结果矩阵是 `a` 中输入矩阵的转置；
7. warp 中的每个线程持有输入矩阵一行的片段：线程 0 的寄存器 `a` 保存该行的第一个片段，依此类推。4 个线程组成的一组持有一整行，如下表所示：

![movmatrix 源寄存器中的片段](../../all_in_one/7.8/images/mma/fig-9.7.13.4.17-movmatrix-src.png)

8. warp 中的每个线程持有结果矩阵一列的片段：线程 0 的寄存器 `d` 保存该列的第一个片段，依此类推。4 个线程组成的一组持有一整列，如下表所示：

![movmatrix 目标寄存器中的片段](../../all_in_one/7.8/images/mma/fig-9.7.13.4.17-movmatrix-dst.png)

注意事项：

1. PTX ISA 7.8 引入；
2. 需要 `sm_75` 及以上架构。

例子：

```
.reg .b32 d, a;
movmatrix.sync.aligned.m8n8.trans.b16 d, a;
```

#### 9.7.13.5. Matrix multiply-accumulate operation using mma.sp instruction with sparse matrix A

本节介绍使用稀疏矩阵 A 的 warp 级 `mma.sp` 指令。当 A 是结构化稀疏矩阵，且每一行中的 0 按与形状相关的粒度分布（每行 50% 为零）时，可以使用这种变体。

对于 `MxNxK` 的稀疏 `mma.sp` 运算，`MxK` 的矩阵 A 会被压缩为 `MxK/2` 个元素。A 的每一行宽度为 K，其中 50% 元素为零，剩余的 `K/2` 个非零元素打包在表示矩阵 A 的操作数中。这 `K/2` 个元素到 K 宽行中对应位置的映射，由 metadata 显式给出。

#### 9.7.13.5.1. Sparse matrix storage

稀疏矩阵 A 的粒度（granularity）定义为：矩阵行中某个子块（sub-chunk）的非零元素个数与该子块元素总数之比，子块大小由具体形状决定。例如，在一个 `16x16` 的矩阵 A 中，稀疏度按 2:4 的粒度定义，即矩阵行的每个 4 元素向量（4 个连续元素组成的子块）中有 2 个零。每个非零元素在子块中的索引保存在 metadata 操作数中。在 4 个连续线程组成的一组中，由一个或多个线程保存整组的 metadata，具体取决于矩阵形状。这些线程由额外的 sparsity selector 操作数指定。

下图给出了一个 `16x16` 矩阵 A 以稀疏格式表示的例子，以及用于指示 4 个连续线程中哪个线程保存 metadata 的 sparsity selector：

![16x16 稀疏矩阵 A 及其 sparsity selector](../../all_in_one/7.8/images/mma/fig-9.7.13.5.1-storage.png)

不同矩阵形状和数据类型的粒度如下。

**半精度和 `.bf16` 类型的稀疏 mma.sp**

对于 `.m16n8k16` 和 `.m16n8k32` 的 `mma.sp` 运算，矩阵 A 按 2:4 粒度结构化稀疏。也就是说，A 的每一行中每 4 个相邻元素组成的块有 2 个零和 2 个非零元素。只有这 2 个非零元素会保存在表示 A 的操作数中，它们在 4 宽块中的位置由 metadata 操作数中的两个 2-bit 索引指示。

![f16/bf16 稀疏矩阵的 metadata 示例](../../all_in_one/7.8/images/mma/fig-9.7.13.5.1-metadata-f16.png)

sparsity selector 指示哪些线程提供 metadata：

- `m16n8k16`：4 个连续线程中的 1 个线程提供整组的 metadata，该线程由 `{0, 1, 2, 3}` 中的一个值指定；
- `m16n8k32`：4 个连续线程中的一对线程提供 metadata，因此 sparsity selector 必须为 0（线程 T0、T1）或 1（线程 T2、T3），其他值会导致未定义行为。

**`.tf32` 类型的稀疏 mma.sp**

当矩阵 A 的元素为 `.tf32` 时，A 按 1:2 粒度结构化稀疏。也就是说，A 的每一行中每 2 个相邻元素组成的块有 1 个零和 1 个非零元素。只有非零元素会保存在表示 A 的操作数中，它们在 2 宽块中的位置由 metadata 中的 4-bit 索引指示。`0b1110` 和 `0b0100` 是仅有的两个有意义的索引值，其他值会导致未定义行为。

![tf32 稀疏矩阵的 metadata 示例](../../all_in_one/7.8/images/mma/fig-9.7.13.5.1-metadata-tf32.png)

sparsity selector 指示哪些线程提供 metadata：

- `m16n8k8`：4 个连续线程中的 1 个线程提供整组的 metadata，该线程由 `{0, 1, 2, 3}` 中的一个值指定；
- `m16n8k16`：4 个连续线程中的一对线程提供 metadata，因此 sparsity selector 必须为 0（线程 T0、T1）或 1（线程 T2、T3），其他值会导致未定义行为。

**整型的稀疏 mma.sp**

当矩阵 A、B 的元素为 `.u8`/`.s8` 时，A 按 2:4 粒度结构化稀疏。也就是说，A 的每一行中每 4 个相邻元素组成的块有 2 个零和 2 个非零元素。只有这 2 个非零元素会保存在稀疏矩阵中，它们在 4 宽块中的位置由 metadata 中的两个 2-bit 索引指示。

![u8/s8 稀疏矩阵的 metadata 示例](../../all_in_one/7.8/images/mma/fig-9.7.13.5.1-metadata-u8s8.png)

当矩阵 A、B 的元素为 `.u4`/`.s4` 时，A 按 4:8 粒度成对结构化稀疏。也就是说，A 的每一行中每 8 个相邻元素组成的块有 4 个零和 4 个非零值；并且零和非零值在 8 宽块内以 2 个元素为子块聚集，即每个 2 宽子块必须全为零或全为非零。只有这 4 个非零值会保存在稀疏矩阵中，8 宽块中两个非零 2 宽子块的位置由 metadata 中的两个 2-bit 索引指示。

![u4/s4 稀疏矩阵的 metadata 示例](../../all_in_one/7.8/images/mma/fig-9.7.13.5.1-metadata-u4s4.png)

sparsity selector 指示哪些线程提供 metadata：

- `m16n8k32`（`.u8`/`.s8`）和 `m16n8k64`（`.u4`/`.s4`）：4 个连续线程中的一对线程提供 metadata，sparsity selector 必须为 0（线程 T0、T1）或 1（线程 T2、T3），其他值会导致未定义行为；
- `m16n8k64`（`.u8`/`.s8`）和 `m16n8k128`（`.u4`/`.s4`）：4 个连续线程中的所有线程都提供 metadata，因此 sparsity selector 必须为 0，其他值会导致未定义行为。

PS: 原文第二段的形状列表与第一段重复（两段都写成 `m16n8k32` 的 `.u8/.s8` 与 `m16n8k64` 的 `.u4/.s4`），疑为笔误；这里按新版 PTX 文档的对应关系修正为：`m16n8k32`（`.u8/.s8`）+ `m16n8k64`（`.u4/.s4`）使用线程对，`m16n8k64`（`.u8/.s8`）+ `m16n8k128`（`.u4/.s4`）使用全部线程。

#### 9.7.13.5.2. Matrix fragments for multiply-accumulate operation with sparse matrix A

本节说明线程寄存器内容如何与各矩阵的片段以及稀疏 metadata 关联。全节使用以下约定：

- 对于矩阵 A，只描述片段的布局，即寄存器向量大小及其与矩阵数据的对应关系；
- 对于矩阵 B，如果矩阵维度与支持的数据类型组合没有在“Matrix multiply-accumulate operation using mma instruction”一节中覆盖，则给出矩阵片段的图示；
- 对于矩阵 C、D，由于所有支持形状的“矩阵维度-数据类型”组合都相同，且已在“Matrix multiply-accumulate operation using mma instruction”一节中覆盖，本节不再给出片段图示；
- 对于 metadata 操作数，给出 A 的元素索引与 metadata 操作数内容之间关系的图示。单元格 `[x][y..z]` 中的 `Tk: [m..n]` 表示：`%laneid=k` 的线程的 metadata 操作数中，第 m 位到第 n 位（m 为高位）保存了矩阵 A 中 `[x][y]`～`[x][z]` 块内非零元素的索引。


#### 9.7.13.5.2.1. Matrix Fragments for sparse mma.m16n8k16 with .f16 and .bf16 types

执行 `.f16`/`.bf16` 浮点类型稀疏 `mma.m16n8k16` 的 warp 会完成一次形状为 `.m16n8k16` 的 MMA 运算。

矩阵元素分布到 warp 的各线程中，每个线程持有矩阵的一个片段。

**乘数 A**

A 的片段组成如下表所示：

![sparse m16n8k16 .f16/.bf16 的 A 片段](../../all_in_one/7.8/images/mma/table-9.7.13.5.2.1-A.png)

各线程持有的片段布局如下图所示：

![sparse m16n8k16 .f16/.bf16 的 A 矩阵片段布局](../../all_in_one/7.8/images/mma/fig-9.7.13.5.2.1-A.png)

行、列坐标可按下面的公式计算：

```
groupID = %laneid >> 2
threadID_in_group = %laneid % 4

row = groupID for a0 and a1
      groupID + 8 for a2 and a3

col = [firstcol ... lastcol]   // 按 Sparse matrix storage 中的非零元素映射

Where
firstcol = threadID_in_group * 4
lastcol = firstcol + 3
```

乘数 B 以及累加器 C、D 的片段与“Matrix Fragments for mma.m16n8k16 with floating point type”一节中 `.f16`/`.bf16` 的布局相同。

**Metadata**

metadata 是一个 `.b32` 寄存器，包含 16 个 2-bit 向量，每个向量保存矩阵 A 中一个 4 宽块的非零元素索引，如下所示：

![sparse m16n8k16 .f16/.bf16 的 metadata 布局](../../all_in_one/7.8/images/mma/fig-9.7.13.5.2.1-metadata.png)

#### 9.7.13.5.2.2. Matrix Fragments for sparse mma.m16n8k32 with .f16 and .bf16 types

执行 `.f16`/`.bf16` 浮点类型稀疏 `mma.m16n8k32` 的 warp 会完成一次形状为 `.m16n8k32` 的 MMA 运算。

矩阵元素分布到 warp 的各线程中，每个线程持有矩阵的一个片段。

**乘数 A**

A 的片段组成如下表所示：

![sparse m16n8k32 .f16/.bf16 的 A 片段](../../all_in_one/7.8/images/mma/table-9.7.13.5.2.2-A.png)

各线程持有的片段布局如下图所示：

![sparse m16n8k32 .f16/.bf16 的 A 矩阵片段布局](../../all_in_one/7.8/images/mma/fig-9.7.13.5.2.2-A.png)

行、列坐标可按下面的公式计算：

```
groupID = %laneid >> 2
threadID_in_group = %laneid % 4

row = groupID for ai where 0 <= i < 2 || 4 <= i < 6
      groupID + 8 otherwise

col = [firstcol ... lastcol]   // 按 Sparse matrix storage 中的非零元素映射

Where
firstcol = threadID_in_group * 4             for ai where i < 4
           (threadID_in_group * 4) + 16      for ai where i >= 4
lastcol = firstcol + 3
```

**乘数 B**

B 的片段组成如下表所示：

![sparse m16n8k32 .f16/.bf16 的 B 片段](../../all_in_one/7.8/images/mma/table-9.7.13.5.2.2-B.png)

各线程持有的片段布局如下图所示：

![sparse m16n8k32 .f16/.bf16 的 B 矩阵片段布局](../../all_in_one/7.8/images/mma/fig-9.7.13.5.2.2-B.png)

累加器 C、D 的片段与“Matrix Fragments for mma.m16n8k16 with floating point type”一节中 `.f16`/`.bf16` 的布局相同。

**Metadata**

metadata 是一个 `.b32` 寄存器，包含 16 个 2-bit 向量，每两个 2-bit 向量保存矩阵 A 中一个 4 宽块的两个非零元素索引，如下所示：

![sparse m16n8k32 .f16/.bf16 的 metadata 布局](../../all_in_one/7.8/images/mma/fig-9.7.13.5.2.2-metadata.png)

#### 9.7.13.5.2.3. Matrix Fragments for sparse mma.m16n8k16 with .tf32 floating point type

执行 `.tf32` 浮点类型稀疏 `mma.m16n8k16` 的 warp 会完成一次形状为 `.m16n8k16` 的 MMA 运算。

矩阵元素分布到 warp 的各线程中，每个线程持有矩阵的一个片段。

**乘数 A**

A 的片段组成如下表所示：

![sparse m16n8k16 .tf32 的 A 片段](../../all_in_one/7.8/images/mma/table-9.7.13.5.2.3-A.png)

各线程持有的片段布局如下图所示：

![sparse m16n8k16 .tf32 的 A 矩阵片段布局](../../all_in_one/7.8/images/mma/fig-9.7.13.5.2.3-A.png)

行、列坐标可按下面的公式计算：

```
groupID = %laneid >> 2
threadID_in_group = %laneid % 4

row = groupID for a0 and a2
      groupID + 8 for a1 and a3

col = [firstcol ... lastcol]   // 按 Sparse matrix storage 中的非零元素映射

Where
firstcol = threadID_in_group * 2             for a0 and a1
           (threadID_in_group * 2) + 8       for a2 and a3
lastcol = firstcol + 1
```

**乘数 B**

B 的片段组成如下表所示：

![sparse m16n8k16 .tf32 的 B 片段](../../all_in_one/7.8/images/mma/table-9.7.13.5.2.3-B.png)

各线程持有的片段布局如下图所示：

![sparse m16n8k16 .tf32 的 B 矩阵片段布局](../../all_in_one/7.8/images/mma/fig-9.7.13.5.2.3-B.png)

累加器 C、D 的片段与“Matrix Fragments for mma.m16n8k16 with floating point type”一节中的布局相同。

**Metadata**

metadata 是一个 `.b32` 寄存器，包含 8 个 4-bit 向量，每个向量保存矩阵 A 中一个 2 宽块的非零元素索引，如下所示：

![sparse m16n8k16 .tf32 的 metadata 布局](../../all_in_one/7.8/images/mma/fig-9.7.13.5.2.3-metadata.png)

#### 9.7.13.5.2.4. Matrix Fragments for sparse mma.m16n8k8 with .tf32 floating point type

执行 `.tf32` 浮点类型稀疏 `mma.m16n8k8` 的 warp 会完成一次形状为 `.m16n8k8` 的 MMA 运算。

矩阵元素分布到 warp 的各线程中，每个线程持有矩阵的一个片段。

**乘数 A**

A 的片段组成如下表所示：

![sparse m16n8k8 .tf32 的 A 片段](../../all_in_one/7.8/images/mma/table-9.7.13.5.2.4-A.png)

各线程持有的片段布局如下图所示：

![sparse m16n8k8 .tf32 的 A 矩阵片段布局](../../all_in_one/7.8/images/mma/fig-9.7.13.5.2.4-A.png)

行、列坐标可按下面的公式计算：

```
groupID = %laneid >> 2
threadID_in_group = %laneid % 4

row = groupID for a0
      groupID + 8 for a1

col = [firstcol ... lastcol]   // 按 Sparse matrix storage 中的非零元素映射

Where
firstcol = threadID_in_group * 2
lastcol = firstcol + 1
```

乘数 B 以及累加器 C、D 的片段与“Matrix Fragments for mma.m16n8k8”一节中 `.tf32` 的布局相同。

**Metadata**

metadata 是一个 `.b32` 寄存器，包含 8 个 4-bit 向量，每个向量保存矩阵 A 中一个 2 宽块的非零元素索引，如下所示：

![sparse m16n8k8 .tf32 的 metadata 布局](../../all_in_one/7.8/images/mma/fig-9.7.13.5.2.4-metadata.png)


#### 9.7.13.5.2.5. Matrix Fragments for sparse mma.m16n8k32 with .u8/.s8 integer type

执行 `.u8`/`.s8` 整型稀疏 `mma.m16n8k32` 的 warp 会完成一次形状为 `.m16n8k32` 的 MMA 运算。

矩阵元素分布到 warp 的各线程中，每个线程持有矩阵的一个片段。

**乘数 A**

A 的片段组成如下表所示：

![sparse m16n8k32 .u8/.s8 的 A 片段](../../all_in_one/7.8/images/mma/table-9.7.13.5.2.5-A.png)

各线程持有的片段布局如下图所示：

![sparse m16n8k32 .u8/.s8 的 A 矩阵片段布局](../../all_in_one/7.8/images/mma/fig-9.7.13.5.2.5-A.png)

行、列坐标可按下面的公式计算：

```
groupID = %laneid >> 2
threadID_in_group = %laneid % 4

row = groupID for ai where 0 <= i < 4
      groupID + 8 otherwise

col = [firstcol ... lastcol]   // 按 Sparse matrix storage 中的非零元素映射

Where
firstcol = threadID_in_group * 8
lastcol = firstcol + 7
```

乘数 B 以及累加器 C、D 的片段与“Matrix Fragments for mma.m16n8k32”一节的布局相同。

**Metadata**

metadata 是一个 `.b32` 寄存器，包含 16 个 2-bit 向量，每两个 2-bit 向量保存矩阵 A 中一个 4 宽块的两个非零元素索引，如下所示：

![sparse m16n8k32 .u8/.s8 的 metadata 布局](../../all_in_one/7.8/images/mma/fig-9.7.13.5.2.5-metadata.png)

#### 9.7.13.5.2.6. Matrix Fragments for sparse mma.m16n8k64 with .u8/.s8 integer type

执行 `.u8`/`.s8` 整型稀疏 `mma.m16n8k64` 的 warp 会完成一次形状为 `.m16n8k64` 的 MMA 运算。

矩阵元素分布到 warp 的各线程中，每个线程持有矩阵的一个片段。

**乘数 A**

A 的片段组成如下表所示：

![sparse m16n8k64 .u8/.s8 的 A 片段](../../all_in_one/7.8/images/mma/table-9.7.13.5.2.6-A.png)

各线程持有的片段布局分两张图给出，分别对应第 0–31 列和第 32–63 列：

![sparse m16n8k64 .u8/.s8 的 A 矩阵片段布局（第 0–31 列）](../../all_in_one/7.8/images/mma/fig-9.7.13.5.2.6-A1.png)

![sparse m16n8k64 .u8/.s8 的 A 矩阵片段布局（第 32–63 列）](../../all_in_one/7.8/images/mma/fig-9.7.13.5.2.6-A2.png)

行、列坐标可按下面的公式计算：

```
groupID = %laneid >> 2
threadID_in_group = %laneid % 4

row = groupID for ai where 0 <= i < 4 || 8 <= i < 12
      groupID + 8 otherwise

col = [firstcol ... lastcol]   // 按 Sparse matrix storage 中的非零元素映射

Where
firstcol = threadID_in_group * 8             for ai where i < 8
           (threadID_in_group * 8) + 32      for ai where i >= 8
lastcol = firstcol + 7
```

**乘数 B**

B 的片段组成如下表所示：

![sparse m16n8k64 .u8/.s8 的 B 片段](../../all_in_one/7.8/images/mma/table-9.7.13.5.2.6-B.png)

各线程持有的片段布局按行段分四张图给出：

![sparse m16n8k64 .u8/.s8 的 B 矩阵片段布局（第 0–15 行）](../../all_in_one/7.8/images/mma/fig-9.7.13.5.2.6-B1.png)

![sparse m16n8k64 .u8/.s8 的 B 矩阵片段布局（第 16–31 行）](../../all_in_one/7.8/images/mma/fig-9.7.13.5.2.6-B2.png)

![sparse m16n8k64 .u8/.s8 的 B 矩阵片段布局（第 32–47 行）](../../all_in_one/7.8/images/mma/fig-9.7.13.5.2.6-B3.png)

![sparse m16n8k64 .u8/.s8 的 B 矩阵片段布局（第 48–63 行）](../../all_in_one/7.8/images/mma/fig-9.7.13.5.2.6-B4.png)

累加器 C、D 的片段与“Matrix Fragments for mma.m16n8k16 with integer type”一节的布局相同。

**Metadata**

metadata 是一个 `.b32` 寄存器，包含 16 个 2-bit 向量，每两个 2-bit 向量保存矩阵 A 中一个 4 宽块的两个非零元素索引。metadata 布局按列段分两张图给出：

![sparse m16n8k64 .u8/.s8 的 metadata 布局（第 0–31 列）](../../all_in_one/7.8/images/mma/fig-9.7.13.5.2.6-metadata1.png)

![sparse m16n8k64 .u8/.s8 的 metadata 布局（第 32–63 列）](../../all_in_one/7.8/images/mma/fig-9.7.13.5.2.6-metadata2.png)

#### 9.7.13.5.2.7. Matrix Fragments for sparse mma.m16n8k64 with .u4/.s4 integer type

执行 `.u4`/`.s4` 整型稀疏 `mma.m16n8k64` 的 warp 会完成一次形状为 `.m16n8k64` 的 MMA 运算。

矩阵元素分布到 warp 的各线程中，每个线程持有矩阵的一个片段。

**乘数 A**

A 的片段组成如下表所示：

![sparse m16n8k64 .u4/.s4 的 A 片段](../../all_in_one/7.8/images/mma/table-9.7.13.5.2.7-A.png)

各线程持有的片段布局如下图所示：

![sparse m16n8k64 .u4/.s4 的 A 矩阵片段布局](../../all_in_one/7.8/images/mma/fig-9.7.13.5.2.7-A.png)

行、列坐标可按下面的公式计算：

```
groupID = %laneid >> 2
threadID_in_group = %laneid % 4

row = groupID for ai where 0 <= i < 8
      groupID + 8 otherwise

col = [firstcol ... lastcol]   // 按 Sparse matrix storage 中的非零元素映射

Where
firstcol = threadID_in_group * 16
lastcol = firstcol + 15
```

乘数 B 以及累加器 C、D 的片段与“Matrix Fragments for mma.m16n8k64”一节的布局相同。

**Metadata**

metadata 是一个 `.b32` 寄存器，包含 16 个 2-bit 向量，每两个 2-bit 向量保存矩阵 A 中一个 8 宽块的四个非零元素索引，如下所示：

![sparse m16n8k64 .u4/.s4 的 metadata 布局](../../all_in_one/7.8/images/mma/fig-9.7.13.5.2.7-metadata.png)

#### 9.7.13.5.2.8. Matrix Fragments for sparse mma.m16n8k128 with .u4/.s4 integer type

执行 `.u4`/`.s4` 整型稀疏 `mma.m16n8k128` 的 warp 会完成一次形状为 `.m16n8k128` 的 MMA 运算。

矩阵元素分布到 warp 的各线程中，每个线程持有矩阵的一个片段。

**乘数 A**

A 的片段组成如下表所示：

![sparse m16n8k128 .u4/.s4 的 A 片段](../../all_in_one/7.8/images/mma/table-9.7.13.5.2.8-A.png)

各线程持有的片段布局分两张图给出，分别对应第 0–63 列和第 64–127 列：

![sparse m16n8k128 .u4/.s4 的 A 矩阵片段布局（第 0–63 列）](../../all_in_one/7.8/images/mma/fig-9.7.13.5.2.8-A1.png)

![sparse m16n8k128 .u4/.s4 的 A 矩阵片段布局（第 64–127 列）](../../all_in_one/7.8/images/mma/fig-9.7.13.5.2.8-A2.png)

行、列坐标可按下面的公式计算：

```
groupID = %laneid >> 2
threadID_in_group = %laneid % 4

row = groupID for ai where 0 <= i < 8 || 16 <= i < 24
      groupID + 8 otherwise

col = [firstcol ... lastcol]   // 按 Sparse matrix storage 中的非零元素映射

Where
firstcol = threadID_in_group * 16            for ai where i < 16
           (threadID_in_group * 16) + 64     for ai where i >= 16
lastcol = firstcol + 15
```

**乘数 B**

B 的片段组成如下表所示：

![sparse m16n8k128 .u4/.s4 的 B 片段](../../all_in_one/7.8/images/mma/table-9.7.13.5.2.8-B.png)

各线程持有的片段布局按行段分四张图给出：

![sparse m16n8k128 .u4/.s4 的 B 矩阵片段布局（第 0–31 行）](../../all_in_one/7.8/images/mma/fig-9.7.13.5.2.8-B1.png)

![sparse m16n8k128 .u4/.s4 的 B 矩阵片段布局（第 32–63 行）](../../all_in_one/7.8/images/mma/fig-9.7.13.5.2.8-B2.png)

![sparse m16n8k128 .u4/.s4 的 B 矩阵片段布局（第 64–95 行）](../../all_in_one/7.8/images/mma/fig-9.7.13.5.2.8-B3.png)

![sparse m16n8k128 .u4/.s4 的 B 矩阵片段布局（第 96–127 行）](../../all_in_one/7.8/images/mma/fig-9.7.13.5.2.8-B4.png)

累加器 C、D 的片段与“Matrix Fragments for mma.m16n8k64”一节的布局相同。

**Metadata**

metadata 是一个 `.b32` 寄存器，包含 16 个 2-bit 向量，每两个 2-bit 向量保存矩阵 A 中一个 8 宽块的四个非零元素索引。metadata 布局按列段分两张图给出：

![sparse m16n8k128 .u4/.s4 的 metadata 布局（第 0–63 列）](../../all_in_one/7.8/images/mma/fig-9.7.13.5.2.8-metadata1.png)

![sparse m16n8k128 .u4/.s4 的 metadata 布局（第 64–127 列）](../../all_in_one/7.8/images/mma/fig-9.7.13.5.2.8-metadata2.png)


#### 9.7.13.5.3. Multiply-and-Accumulate Instruction: mma.sp

使用稀疏矩阵 A 执行矩阵乘加运算。

用法：

半精度浮点类型：

```
mma.sp.sync.aligned.m16n8k16.row.col.dtype.f16.f16.ctype d, a, b, c, e, f;
mma.sp.sync.aligned.m16n8k32.row.col.dtype.f16.f16.ctype d, a, b, c, e, f;

.ctype = {.f16, .f32};
.dtype = {.f16, .f32};
```

备用浮点类型：

```
mma.sp.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 d, a, b, c, e, f;
mma.sp.sync.aligned.m16n8k32.row.col.f32.bf16.bf16.f32 d, a, b, c, e, f;
mma.sp.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 d, a, b, c, e, f;
mma.sp.sync.aligned.m16n8k16.row.col.f32.tf32.tf32.f32 d, a, b, c, e, f;
```

整型：

```
mma.sp.sync.aligned.shape.row.col{.satfinite}.s32.atype.btype.s32 d, a, b, c, e, f;

.shape = {.m16n8k32, .m16n8k64}
.atype = {.u8, .s8};
.btype = {.u8, .s8};

mma.sp.sync.aligned.shape.row.col{.satfinite}.s32.atype.btype.s32 d, a, b, c, e, f;

.shape = {.m16n8k64, .m16n8k128}
.atype = {.u4, .s4};
.btype = {.u4, .s4};
```

指令描述：

1. 执行一次 `MxNxK` 的矩阵乘加运算 `D = A * B + C`：A 是 `MxK` 矩阵，B 是 `KxN` 矩阵，C、D 是 `MxN` 矩阵；
2. 执行 `mma.sp.sync` 的 warp 只完成一次矩阵乘加运算；
3. 操作数 `a`、`b` 分别表示乘数矩阵 A、B，`c`、`d` 分别表示累加器矩阵和目标矩阵；它们都按片段的形式分布到 warp 的各线程中。矩阵 A 按“Sparse matrix storage”一节所述的结构化稀疏格式存储；
4. 操作数 `e`、`f` 分别表示稀疏 metadata 和 sparsity selector。`e` 是 32-bit 整数；`f` 是 32-bit 整数常量，取值范围为 `0..3`；
5. 每个线程中的寄存器保存矩阵的一个片段，具体见“Matrix fragments for multiply-accumulate operation with sparse matrix A”一节；
6. `.dtype`、`.atype`、`.btype`、`.ctype` 分别表示矩阵 D、A、B、C 中元素的数据类型。对于 `.m16n8k16` 和 `.m16n8k32` 形状，`.dtype` 必须与 `.ctype` 相同；
7. `.f16` 浮点运算的精度与舍入：A、B 的逐元素乘法至少按单精度执行；当 `.ctype` 或 `.dtype` 为 `.f32` 时，中间值累加至少按单精度执行；当 `.ctype` 和 `.dtype` 都为 `.f16` 时，累加至少按半精度执行。累加顺序、舍入以及非规格化输入的处理未规定；
8. `.bf16`、`.tf32` 浮点运算的精度与舍入：A、B 的逐元素乘法按指定精度执行，中间值累加至少按单精度执行。累加顺序、舍入以及非规格化输入的处理未规定；
9. 整型运算：整型 `mma.sp` 使用 `.s32` 累加器。`.satfinite` 表示溢出时把累加值限制在 `MIN_INT32..MAX_INT32` 范围内；未指定 `.satfinite` 时，累加值按回绕处理；
10. `.sync` 是必需修饰符，表示执行线程要等待 warp 内所有线程都执行同一条 `mma.sp` 后才继续；
11. `.aligned` 是必需修饰符，表示 warp 内所有线程必须执行同一条 `mma.sp`。在条件执行的代码中，只有确定 warp 内所有线程的条件求值结果一致时才能使用，否则行为未定义；
12. 如果同一 warp 内所有线程使用的 qualifier 不同，或 warp 内已有线程退出，则 `mma.sp` 的行为未定义。

注意事项：

1. PTX ISA 7.1 引入；
2. 需要 `sm_80` 及以上架构。

示例：

```
// C/D 使用 f16 元素
.reg .f16x2 %Ra<2> %Rb<2> %Rc<2> %Rd<2>
.reg .b32 %Re;
mma.sp.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16
{%Rd0, %Rd1},
{%Ra0, %Ra1},
{%Rb0, %Rb1},
{%Rc0, %Rc1}, %Re, 0x1;
```

```
// tf32：m16n8k8
.reg .b32 %Ra<2>, %Rb<2>;
.reg .f32 %Rc<4>, %Rd<4>;
.reg .b32 %Re;
mma.sp.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32
{%Rd0, %Rd1, %Rd2, %Rd3},
{%Ra0, %Ra1},
{%Rb0, %Rb1},
{%Rc0, %Rc1, %Rc2, %Rc3}, %Re, 0x1;

// bf16：m16n8k16
.reg .b32 %Ra<2>, %Rb<2>;
.reg .f32 %Rc<4>, %Rd<4>;
.reg .b32 %Re;
mma.sp.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32
{%Rd0, %Rd1, %Rd2, %Rd3},
{%Ra0, %Ra1},
{%Rb0, %Rb1},
{%Rc0, %Rc1, %Rc2, %Rc3}, %Re, 0x1;

// bf16：m16n8k32
.reg .b32 %Ra<4>, %Rb<4>;
.reg .f32 %Rc<4>, %Rd<4>;
.reg .b32 %Re;
mma.sp.sync.aligned.m16n8k32.row.col.f32.bf16.bf16.f32
{%Rd0, %Rd1, %Rd2, %Rd3},
{%Ra0, %Ra1, %Ra2, %Ra3},
{%Rb0, %Rb1, %Rb2, %Rb3},
{%Rc0, %Rc1, %Rc2, %Rc3}, %Re, 0x1;
```

```
// u8：m16n8k32
.reg .b32 %Ra<4>, %Rb<4>, %Rc<4>, %Rd<4>;
.reg .u32 %Re;

mma.sp.sync.aligned.m16n8k32.row.col.satfinite.s32.u8.u8.s32
{%Rd0, %Rd1, %Rd2, %Rd3},
{%Ra0, %Ra1},
{%Rb0, %Rb1},
{%Rc0, %Rc1, %Rc2, %Rc3}, %Re, 0x1;

// s8：m16n8k64
mma.sp.sync.aligned.m16n8k64.row.col.satfinite.s32.s8.s8.s32
{%Rd0, %Rd1, %Rd2, %Rd3},
{%Ra0, %Ra1, %Ra2, %Ra3},
{%Rb0, %Rb1, %Rb2, %Rb3},
{%Rc0, %Rc1, %Rc2, %Rc3}, %Re, 0x0;

// s4：m16n8k64
mma.sp.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32
{%Rd0, %Rd1, %Rd2, %Rd3},
{%Ra0, %Ra1},
{%Rb0, %Rb1},
{%Rc0, %Rc1, %Rc2, %Rc3}, %Re, 0x1;

// u4：m16n8k128
mma.sp.sync.aligned.m16n8k128.row.col.satfinite.s32.u4.u4.s32
{%Rd0, %Rd1, %Rd2, %Rd3},
{%Ra0, %Ra1, %Ra2, %Ra3},
{%Rb0, %Rb1, %Rb2, %Rb3},
{%Rc0, %Rc1, %Rc2, %Rc3}, %Re, 0x0;
```

#### 9.7.14. Stack Manipulation Instructions

栈操作指令用于在当前函数的栈帧上动态分配和释放内存。

这类指令包括：

- `stacksave`
- `stackrestore`
- `alloca`

#### 9.7.14.1. Stack Manipulation Instructions: stacksave

把栈指针的当前值保存到寄存器中。

用法：

```
stacksave.type d;

.type = { .u32, .u64 };
```

指令描述：

1. 把栈指针的当前值复制到目标寄存器 `d`；
2. `stacksave` 返回的指针可以在后续的 `stackrestore` 指令中用来恢复栈指针；
3. 如果在 `stackrestore` 使用之前修改了 `d`，可能会破坏栈中的数据；
4. 目标操作数 `d` 的类型与指令类型相同。

语义：

```
d = stackptr;
```

注意事项：

1. PTX ISA 7.3 引入；
2. `stacksave` 在 PTX ISA 7.3 中是预览特性，所有细节都可能变化，不保证在未来 PTX ISA 版本或 SM 架构上向后兼容；
3. 需要 `sm_52` 及以上架构。

例子：

```
.reg .u32 rd;
stacksave.u32 rd;

.reg .u64 rd1;
stacksave.u64 rd1;
```

#### 9.7.14.2. Stack Manipulation Instructions: stackrestore

用新值更新栈指针。

用法：

```
stackrestore.type a;

.type = { .u32, .u64 };
```

指令描述：

1. 把当前栈指针设置为源寄存器 `a` 的值；
2. 如果 `a` 来自之前的 `stacksave`，`stackrestore` 会把栈恢复到执行 `stacksave` 之前的状态；
3. 如果 `a` 是任意值，可能会破坏栈指针。因此正确用法要求 `stackrestore.type a` 紧跟在 `stacksave.type a` 之后，且两者之间不能重新定义 `a`；
4. 操作数 `a` 的类型与指令类型相同。

语义：

```
stackptr = a;
```

注意事项：

1. PTX ISA 7.3 引入；
2. 在 PTX ISA 7.3 中是预览特性，所有细节都可能变化，不保证向后兼容；
3. 需要 `sm_52` 及以上架构。

例子：

```
.reg .u32 ra;
stacksave.u32 ra;
// 可能修改栈指针的代码
...
stackrestore.u32 ra;
```

#### 9.7.14.3. Stack Manipulation Instructions: alloca

在栈上动态分配内存。

用法：

```
alloca.type ptr, size{, immAlign};

.type = { .u32, .u64 };
```

指令描述：

1. `alloca` 在当前函数的栈帧上动态分配内存，并相应更新栈指针；
2. 返回的指针 `ptr` 指向局部内存，可以作为 `ld.local` 和 `st.local` 指令的地址操作数；
3. 如果栈上没有足够的内存可分配，`alloca` 可能导致栈溢出；此时通过 `ptr` 访问分配的内存会导致未定义行为；
4. `alloca` 分配的内存按以下方式释放：
   - 函数退出时自动释放；
   - 也可以用 `stacksave`/`stackrestore` 显式释放：在 `alloca` 之前用 `stacksave` 保存栈指针，在 `alloca` 之后用 `stackrestore` 恢复。注意，`stackrestore` 之后再访问已释放的内存会导致未定义行为；
5. `size` 是无符号值，表示要在栈上分配的字节数；`size = 0` 不一定会得到有效的内存分配；
6. `ptr` 和 `size` 的类型都与指令类型相同；
7. `immAlign` 是 32-bit 值，表示 `alloca` 分配内存的对齐要求（字节）。它必须是整数常量、2 的幂，且不能超过 `2^23`；`immAlign` 是可选参数，默认值为 8，即最小保证对齐。

语义：

```
alloca.type ptr, size, immAlign:

a = max(immAlign, frame_align); // frame_align 是最小保证对齐

// 以对齐 a 分配 size 字节的栈内存，并更新栈指针。
// 栈向下增长，因此更新后的栈指针是更低的地址。
stackptr = alloc_stack_mem(size, a);

// 把新的栈指针值作为 ptr 返回。ptr 是 alloca 分配内存的最低地址，
// 可以通过 ptr 访问到 (ptr + 分配大小) 的范围。
stacksave ptr;
```

注意事项：

1. PTX ISA 7.3 引入；
2. 在 PTX ISA 7.3 中是预览特性，所有细节都可能变化，不保证向后兼容；
3. 需要 `sm_52` 及以上架构。

例子：

```
.reg .u32 ra, stackptr, ptr, size;

stacksave.u32 stackptr;   // 保存当前栈指针
alloca ptr, size, 8;      // 分配栈内存
st.local.u32 [ptr], ra;   // 使用分配到的栈内存
stackrestore.u32 stackptr; // 恢复栈指针以释放内存
```

#### 9.7.15. Video Instructions

所有 video 指令都操作 32-bit 寄存器操作数。根据核心操作作用于一个还是多个值，video 指令可以分为标量（scalar）和 SIMD 两类。

video 指令包括：

- `vadd`、`vadd2`、`vadd4`
- `vsub`、`vsub2`、`vsub4`
- `vmad`
- `vavrg2`、`vavrg4`
- `vabsdiff`、`vabsdiff2`、`vabsdiff4`
- `vmin`、`vmin2`、`vmin4`
- `vmax`、`vmax2`、`vmax4`
- `vshl`、`vshr`
- `vset`、`vset2`、`vset4`


#### 9.7.16. Scalar Video Instructions

所有标量 video 指令都操作 32-bit 寄存器操作数。标量 video 指令包括：

- `vadd`
- `vsub`
- `vabsdiff`
- `vmin`
- `vmax`
- `vshl`
- `vshr`
- `vmad`
- `vset`

标量 video 指令执行以下阶段：

1. 从源操作数中提取 byte、half-word 或 word 值，并按需做符号扩展或零扩展，得到有符号 33-bit 输入；
2. 执行标量算术运算，得到有符号 34-bit 中间结果；
3. 可选：把结果钳制到目标类型的范围；
4. 可选：执行以下之一：
   - 对中间结果和第三个操作数执行二次运算；
   - 把中间结果截断为 byte 或 half-word，并合并到第三个操作数的指定位置，得到最终结果。

标量 video 指令的通用格式如下：

```
// 32-bit 标量操作，可选二次运算
vop.dtype.atype.btype{.sat} d, a{.asel}, b{.bsel};
vop.dtype.atype.btype{.sat}.secop d, a{.asel}, b{.bsel}, c;

// 32-bit 标量操作，可选数据合并
vop.dtype.atype.btype{.sat} d.dsel, a{.asel}, b{.bsel}, c;

.dtype = .atype = .btype = { .u32, .s32 };
.dsel = .asel = .bsel = { .b0, .b1, .b2, .b3, .h0, .h1 };
.secop = { .add, .min, .max };
```

源操作数和目标操作数都是 32-bit 寄存器。每个操作数的类型（`.u32` 或 `.s32`）由指令类型指定，`dtype`、`atype`、`btype` 的所有组合都是合法的。通过 `atype`/`btype` 和 `asel`/`bsel`，输入值在内部被提取并符号/零扩展为 `.s33` 值；主运算得到 `.s34` 中间结果，其符号由 `dtype` 决定。

中间结果可选地按目标类型（有符号/无符号）钳制；如果启用了数据合并，还要考虑子字目标的大小。钳制规则为：`.b0`～`.b3` 按 8-bit 范围，`.h0`/`.h1` 按 16-bit 范围，默认按 32-bit 范围；有符号时用 `S8/S16/S32` 范围，无符号时用 `U8/U16/U32` 范围。

钳制后的结果可选地与第三个源操作数 `c` 结合：

- 二次运算 `.add`、`.min`、`.max` 分别计算 `tmp + c`、`MIN(tmp, c)`、`MAX(tmp, c)`；
- 数据合并按 `dsel` 把 `tmp` 的低 8/16 位放到 `c` 的指定字节/半字位置，其余位保留 `c` 的值。

最终只把低 32 位写入目标操作数。

#### 9.7.16.1. Scalar Video Instructions: vadd, vsub, vabsdiff, vmin, vmax

- `vadd`、`vsub`：整型 byte/half-word/word 加法/减法；
- `vabsdiff`：整型 byte/half-word/word 差的绝对值；
- `vmin`、`vmax`：整型 byte/half-word/word 最小值/最大值。

用法：

```
// 32-bit 标量操作，可选二次运算
vop.dtype.atype.btype{.sat} d, a{.asel}, b{.bsel};
vop.dtype.atype.btype{.sat}.op2 d, a{.asel}, b{.bsel}, c;

// 32-bit 标量操作，可选数据合并
vop.dtype.atype.btype{.sat} d.dsel, a{.asel}, b{.bsel}, c;

vop = { vadd, vsub, vabsdiff, vmin, vmax };
.dtype = .atype = .btype = { .u32, .s32 };
.dsel = .asel = .bsel = { .b0, .b1, .b2, .b3, .h0, .h1 };
.op2 = { .add, .min, .max };
```

指令描述：

执行带可选饱和、可选二次算术运算或子字数据合并的标量算术运算。

语义：

```
ta = partSelectSignExtend(a, atype, asel);
tb = partSelectSignExtend(b, btype, bsel);

tmp = vadd  ? ta + tb :
      vsub  ? ta - tb :
      vabsdiff ? |ta - tb| :
      vmin  ? MIN(ta, tb) : MAX(ta, tb);

tmp = optSaturate(tmp, sat, isSigned(dtype), dsel);
d = optSecondaryOp(op2, tmp, c);  // 可选二次运算
d = optMerge(dsel, tmp, c);       // 可选与 c 合并
```

注意事项：

1. PTX ISA 2.0 引入；
2. 需要 `sm_20` 及以上架构。

例子：

```
vadd.s32.u32.s32.sat r1, r2.b0, r3.h0;
vsub.s32.s32.u32.sat r1, r2.h1, r3.h1;
vabsdiff.s32.s32.s32.sat r1.h0, r2.b0, r3.b2, c;
vmin.s32.s32.s32.sat.add r1, r2, r3, c;
```

#### 9.7.16.2. Scalar Video Instructions: vshl, vshr

- `vshl`：整型 byte/half-word/word 左移；
- `vshr`：整型 byte/half-word/word 右移。

用法：

```
vop.dtype.atype.u32{.sat}.mode d, a{.asel}, b{.bsel};
vop.dtype.atype.u32{.sat}.mode.op2 d, a{.asel}, b{.bsel}, c;

vop.dtype.atype.u32{.sat}.mode d.dsel, a{.asel}, b{.bsel}, c;

vop = { vshl, vshr };
.dtype = .atype = { .u32, .s32 };
.mode = { .clamp, .wrap };
.dsel = .asel = .bsel = { .b0, .b1, .b2, .b3, .h0, .h1 };
.op2 = { .add, .min, .max };
```

指令描述：

- `vshl` 按 `b` 中的无符号移位数左移 `a`，可选饱和、二次算术运算或子字合并；左移补 0；
- `vshr` 按 `b` 中的无符号移位数右移 `a`，可选饱和、二次算术运算或子字合并；有符号右移补符号位，无符号右移补 0。

移位数处理：`.clamp` 模式下，移位数大于 32 时按 32 处理；`.wrap` 模式下，移位数与 `0x1f` 按位与。

语义：

```
ta = partSelectSignExtend(a, atype, asel);
tb = partSelectSignExtend(b, .u32, bsel);
if (mode == .clamp && tb > 32) tb = 32;
if (mode == .wrap) tb = tb & 0x1f;

tmp = vshl ? ta << tb : ta >> tb;
tmp = optSaturate(tmp, sat, isSigned(dtype), dsel);
d = optSecondaryOp(op2, tmp, c);
d = optMerge(dsel, tmp, c);
```

注意事项：

1. PTX ISA 2.0 引入；
2. 需要 `sm_20` 及以上架构。

例子：

```
vshl.s32.u32.u32.clamp r1, r2, r3;
vshr.u32.u32.u32.wrap r1, r2, r3.h1;
```

#### 9.7.16.3. Scalar Video Instructions: vmad

整型 byte/half-word/word 乘加。

用法：

```
// 32-bit 标量操作
vmad.dtype.atype.btype{.sat}{.scale} d, {-}a{.asel}, {-}b{.bsel},
 {-}c;
vmad.dtype.atype.btype.po{.sat}{.scale} d, a{.asel}, b{.bsel}, c;

.dtype = .atype = .btype = { .u32, .s32 };
.asel = .bsel = { .b0, .b1, .b2, .b3, .h0, .h1 };
.scale = { .shr7, .shr15 };
```

指令描述：

1. 计算 `(a*b) + c`，支持操作数取负、`.po` 模式以及缩放；
2. 源操作数支持可选的取负，但有限制：虽然语法允许分别对 `a`、`b` 取负，内部表示的是对乘积 `(a*b)` 取负。当且仅当 `a`、`b` 中恰好一个取负时，`(a*b)` 被取负。PTX 允许对 `(a*b)` 或 `c` 取负；
3. `.po`（plus one）模式计算 `(a*b) + c + 1`，常用于求平均值；`.po` 模式下源操作数不能取负；
4. 如果 `atype`、`btype` 都是无符号且乘积未取负，中间结果是无符号的；否则中间结果是有符号的。输入 `c` 的符号与中间结果一致；
5. 如果中间结果无符号且 `c` 未取负，最终结果是无符号的；
6. 中间结果可选地通过右移缩放（`.shr7`/`.shr15`）；如果最终结果有符号则符号扩展，否则零扩展；
7. 最终结果可选地按最终结果的类型（有符号/无符号）饱和到 32-bit 范围。

注意事项：

1. PTX ISA 2.0 引入；
2. 需要 `sm_20` 及以上架构。

例子：

```
vmad.s32.s32.u32.sat r0, r1, r2, -r3;
vmad.u32.u32.u32.shr15 r0, r1.h0, r2.h0, r3;
```

#### 9.7.16.4. Scalar Video Instructions: vset

整型 byte/half-word/word 比较。

用法：

```
// 32-bit 标量操作，可选二次运算
vset.atype.btype.cmp d, a{.asel}, b{.bsel};
vset.atype.btype.cmp.op2 d, a{.asel}, b{.bsel}, c;

// 32-bit 标量操作，可选数据合并
vset.atype.btype.cmp d.dsel, a{.asel}, b{.bsel}, c;

.atype = .btype = { .u32, .s32 };
.cmp = { .eq, .ne, .lt, .le, .gt, .ge };
.dsel = .asel = .bsel = { .b0, .b1, .b2, .b3, .h0, .h1 };
.op2 = { .add, .min, .max };
```

指令描述：

按指定的比较运算比较输入值，并可选地执行二次算术运算或子字数据合并。

比较的中间结果始终是无符号的，因此目标 `d` 和操作数 `c` 也按无符号处理。

语义：

```
ta = partSelectSignExtend(a, atype, asel);
tb = partSelectSignExtend(b, btype, bsel);
tmp = compare(ta, tb, cmp) ? 1 : 0;
d = optSecondaryOp(op2, tmp, c);
d = optMerge(dsel, tmp, c);
```

注意事项：

1. PTX ISA 2.0 引入；
2. 需要 `sm_20` 及以上架构。

例子：

```
vset.s32.u32.lt r1, r2, r3;
vset.u32.u32.ne r1, r2, r3.h1;
```


#### 9.7.17. SIMD Video Instructions

SIMD video 指令操作成对的 16-bit 值和四个一组的 8-bit 值。SIMD video 指令包括：

- `vadd2`、`vadd4`
- `vsub2`、`vsub4`
- `vavrg2`、`vavrg4`
- `vabsdiff2`、`vabsdiff4`
- `vmin2`、`vmin4`
- `vmax2`、`vmax4`
- `vset2`、`vset4`

SIMD video 指令执行以下阶段：

1. 从源操作数中提取 byte 或 half-word 值并做符号/零扩展，组成有符号 17-bit 值的对；
2. 对输入对执行 SIMD 算术运算；
3. 可选：按目标类型（有符号/无符号）把结果钳制到对应范围；
4. 可选：执行以下之一：
   - 执行第二次 SIMD 合并运算；
   - 对中间 SIMD 结果做标量累加，归约为单个标量。

双 half-word SIMD video 指令的通用格式：

```
// 2-way SIMD 操作，带第二次 SIMD 合并或累加
vop2.dtype.atype.btype{.sat}{.add} d{.mask}, a{.asel}, b{.bsel}, c;

.dtype = .atype = .btype = { .u32, .s32 };
.mask = { .h0, .h1, .h10 };
.asel = .bsel = { .hxy, where x,y are from { 0, 1, 2, 3 } };
```

四 byte SIMD video 指令的通用格式：

```
// 4-way SIMD 操作，带第二次 SIMD 合并或累加
vop4.dtype.atype.btype{.sat}{.add} d{.mask}, a{.asel}, b{.bsel}, c;

.dtype = .atype = .btype = { .u32, .s32 };
.mask = { .b0,
          .b1, .b10,
          .b2, .b20, .b21, .b210,
          .b3, .b30, .b31, .b310, .b32, .b320, .b321, .b3210 };
.asel = .bsel = .bxyzw, where x,y,z,w are from { 0, ..., 7 };
```

源操作数和目标操作数都是 32-bit 寄存器；每个操作数的类型（`.u32`/`.s32`）由指令类型指定，`dtype`、`atype`、`btype` 的所有组合都是合法的。通过 `asel`/`bsel` 从两个源操作数中选出参与运算的子字。

结果可选地按目标类型（有符号/无符号）钳制，并考虑子字目标大小。`.sat` 不能与二次累加操作同时使用。

#### 9.7.17.1. SIMD Video Instructions: vadd2, vsub2, vavrg2, vabsdiff2, vmin2, vmax2

- `vadd2`、`vsub2`：双 half-word SIMD 加法/减法；
- `vavrg2`：双 half-word SIMD 平均值；
- `vabsdiff2`：双 half-word SIMD 差的绝对值；
- `vmin2`、`vmax2`：双 half-word SIMD 最小值/最大值。

用法：

```
// 带第二次 SIMD 合并的 SIMD 指令
vop2.dtype.atype.btype{.sat} d{.mask}, a{.asel}, b{.bsel}, c;

// 带二次累加的 SIMD 指令
vop2.dtype.atype.btype.add d{.mask}, a{.asel}, b{.bsel}, c;

vop2 = { vadd2, vsub2, vavrg2, vabsdiff2, vmin2, vmax2 };
.dtype = .atype = .btype = { .u32, .s32 };
.mask = { .h0, .h1, .h10 }; // 默认 .h10
.asel = .bsel = { .hxy, where x,y are from { 0, 1, 2, 3 } };
// .asel 默认 .h10，.bsel 默认 .h32
```

指令描述：

执行双路 SIMD 并行算术运算，并带二次运算。每个源操作数中参与运算的 half-word 由 `asel`/`bsel` 从两个源操作数 `a`、`b` 的四个 half-word 中选出；选出的 half-word 并行运算。

结果可选地按目标类型（有符号/无符号）钳制；`.sat` 不能与二次累加同时使用。

- 带二次 SIMD 合并时：掩码 `mask` 指定的 half-word 位置写入运算结果，其他位置从源操作数 `c` 复制；
- 带二次累加时：掩码指定的 half-word 位置把结果加到 `c` 上，产生 `d`。

语义：

```
Va = extractAndSignExt_2(a, b, .asel, .atype);
Vb = extractAndSignExt_2(a, b, .bsel, .btype);
Vc = extractAndSignExt_2(c);

for (i=0; i<2; i++) {
  tmp = vadd2    ? Va[i] + Vb[i] :
        vsub2    ? Va[i] - Vb[i] :
        vavrg2   ? ((Va[i]+Vb[i]) >= 0 ? (Va[i]+Vb[i]+1)>>1 : (Va[i]+Vb[i])>>1) :
        vabsdiff2? |Va[i] - Vb[i]| :
        vmin2    ? MIN(Va[i], Vb[i]) : MAX(Va[i], Vb[i]);
  if (.sat) tmp = CLAMP(tmp, 目标类型范围);
}
if (.add) { d = c; 对 mask 位置累加 tmp; }
else      { d = 0; 对 mask 位置写入 tmp, 其余位置取 Vc; }
```

注意事项：

1. PTX ISA 3.0 引入；
2. `vadd2`、`vsub2`、`vavrg2`、`vabsdiff2`、`vmin2`、`vmax2` 需要 `sm_30` 及以上架构。

例子：

```
vadd2.s32.s32.u32.sat r1, r2, r3, r1;
vsub2.s32.s32.s32.sat r1.h0, r2.h10, r3.h32, r1;
vmin2.s32.u32.u32.add r1.h10, r2.h00, r3.h22, r1;
```

#### 9.7.17.2. SIMD Video Instructions: vset2

双 half-word SIMD 比较。

用法：

```
// 带第二次 SIMD 合并的 SIMD 指令
vset2.atype.btype.cmp d{.mask}, a{.asel}, b{.bsel}, c;

// 带二次累加的 SIMD 指令
vset2.atype.btype.cmp.add d{.mask}, a{.asel}, b{.bsel}, c;

.atype = .btype = { .u32, .s32 };
.cmp = { .eq, .ne, .lt, .le, .gt, .ge };
.mask = { .h0, .h1, .h10 }; // 默认 .h10
.asel = .bsel = { .hxy, where x,y are from { 0, 1, 2, 3 } };
// .asel 默认 .h10，.bsel 默认 .h32
```

指令描述：

执行双路 SIMD 并行比较，并带二次运算。比较的中间结果始终是无符号的，因此目标 `d` 和操作数 `c` 的 half-word 也按无符号处理。

- 带二次 SIMD 合并时：掩码指定的 half-word 位置写入比较结果，其他位置从源操作数 `b` 复制；
- 带二次累加时：掩码指定的 half-word 位置把比较结果加到 `c` 上，产生 `d`。

语义：

```
Va = extractAndSignExt_2(a, b, .asel, .atype);
Vb = extractAndSignExt_2(a, b, .bsel, .btype);
Vc = extractAndSignExt_2(c);
for (i=0; i<2; i++) tmp[i] = compare(Va[i], Vb[i], cmp) ? 1 : 0;
if (.add) { d = c; 对 mask 位置累加 tmp; }
else      { d = 0; 对 mask 位置写入 tmp, 其余位置取 Vc; }
```

注意事项：

1. PTX ISA 3.0 引入；
2. 需要 `sm_30` 及以上架构。

例子：

```
vset2.s32.u32.lt r1, r2, r3, r0;
vset2.u32.u32.ne.add r1, r2, r3, r0;
```

#### 9.7.17.3. SIMD Video Instructions: vadd4, vsub4, vavrg4, vabsdiff4, vmin4, vmax4

- `vadd4`、`vsub4`：四 byte SIMD 加法/减法；
- `vavrg4`：四 byte SIMD 平均值；
- `vabsdiff4`：四 byte SIMD 差的绝对值；
- `vmin4`、`vmax4`：四 byte SIMD 最小值/最大值。

用法：

```
// 带第二次 SIMD 合并的 SIMD 指令
vop4.dtype.atype.btype{.sat} d{.mask}, a{.asel}, b{.bsel}, c;

// 带二次累加的 SIMD 指令
vop4.dtype.atype.btype.add d{.mask}, a{.asel}, b{.bsel}, c;

vop4 = { vadd4, vsub4, vavrg4, vabsdiff4, vmin4, vmax4 };
.dtype = .atype = .btype = { .u32, .s32 };
.mask = { .b0, .b1, .b10, .b2, .b20, .b21, .b210,
          .b3, .b30, .b31, .b310, .b32, .b320, .b321, .b3210 };
// 默认 .b3210
.asel = .bsel = .bxyzw, where x,y,z,w are from { 0, ..., 7 };
// .asel 默认 .b3210，.bsel 默认 .b7654
```

指令描述：

执行四路 SIMD 并行算术运算，并带二次运算。每个源操作数中参与运算的 byte 由 `asel`/`bsel` 从两个源操作数 `a`、`b` 的八个 byte 中选出；选出的 byte 并行运算。

结果可选地按目标类型（有符号/无符号）钳制；`.sat` 不能与二次累加同时使用。

- 带二次 SIMD 合并时：掩码指定的 byte 位置写入运算结果，其他位置从源操作数 `c` 复制；
- 带二次累加时：掩码指定的 byte 位置把结果加到 `c` 上，产生 `d`。

语义：

```
Va = extractAndSignExt_4(a, b, .asel, .atype);
Vb = extractAndSignExt_4(a, b, .bsel, .btype);
Vc = extractAndSignExt_4(c);

for (i=0; i<4; i++) {
  tmp = vadd4    ? Va[i] + Vb[i] :
        vsub4    ? Va[i] - Vb[i] :
        vavrg4   ? ((Va[i]+Vb[i]) >= 0 ? (Va[i]+Vb[i]+1)>>1 : (Va[i]+Vb[i])>>1) :
        vabsdiff4? |Va[i] - Vb[i]| :
        vmin4    ? MIN(Va[i], Vb[i]) : MAX(Va[i], Vb[i]);
  if (.sat) tmp = CLAMP(tmp, 目标类型范围);
}
if (.add) { d = c; 对 mask 位置累加 tmp; }
else      { d = 0; 对 mask 位置写入 tmp, 其余位置取 Vc; }
```

注意事项：

1. PTX ISA 3.0 引入；
2. `vadd4`、`vsub4`、`vavrg4`、`vabsdiff4`、`vmin4`、`vmax4` 需要 `sm_30` 及以上架构。

例子：

```
vadd4.s32.s32.u32.sat r1, r2, r3, r1;
vsub4.s32.s32.s32.sat r1.b0, r2.b3210, r3.b7654, r1;
vmin4.s32.u32.u32.add r1.b00, r2.b0000, r3.b2222, r1;
```

#### 9.7.17.4. SIMD Video Instructions: vset4

四 byte SIMD 比较。

用法：

```
// 带第二次 SIMD 合并的 SIMD 指令
vset4.atype.btype.cmp d{.mask}, a{.asel}, b{.bsel}, c;

// 带二次累加的 SIMD 指令
vset4.atype.btype.cmp.add d{.mask}, a{.asel}, b{.bsel}, c;

.atype = .btype = { .u32, .s32 };
.cmp = { .eq, .ne, .lt, .le, .gt, .ge };
.mask = { .b0, .b1, .b10, .b2, .b20, .b21, .b210,
          .b3, .b30, .b31, .b310, .b32, .b320, .b321, .b3210 };
// 默认 .b3210
.asel = .bsel = .bxyzw, where x,y,z,w are from { 0, ..., 7 };
// .asel 默认 .b3210，.bsel 默认 .b7654
```

指令描述：

执行四路 SIMD 并行比较，并带二次运算。比较的中间结果始终是无符号的，因此目标 `d` 和操作数 `c` 的 byte 也按无符号处理。

- 带二次 SIMD 合并时：掩码指定的 byte 位置写入比较结果，其他位置从源操作数 `b` 复制；
- 带二次累加时：掩码指定的 byte 位置把比较结果加到 `c` 上，产生 `d`。

语义：

```
Va = extractAndSignExt_4(a, b, .asel, .atype);
Vb = extractAndSignExt_4(a, b, .bsel, .btype);
Vc = extractAndSignExt_4(c);
for (i=0; i<4; i++) tmp[i] = compare(Va[i], Vb[i], cmp) ? 1 : 0;
if (.add) { d = c; 对 mask 位置累加 tmp; }
else      { d = 0; 对 mask 位置写入 tmp, 其余位置取 Vc; }
```

注意事项：

1. PTX ISA 3.0 引入；
2. 需要 `sm_30` 及以上架构。

例子：

```
vset4.s32.u32.lt r1, r2, r3, r0;
vset4.u32.u32.ne.max r1, r2, r3, r0;
```


#### 9.7.18. Miscellaneous Instructions

杂项指令包括：

- `brkpt`
- `nanosleep`
- `pmevent`
- `trap`

#### 9.7.18.1. Miscellaneous Instructions: brkpt

断点。

用法：

```
brkpt;
```

指令描述：

暂停执行。

注意事项：

1. PTX ISA 1.0 引入；
2. 需要 `sm_11` 及以上架构。

例子：

```
brkpt;
@p brkpt;
```

#### 9.7.18.2. Miscellaneous Instructions: nanosleep

让线程休眠一段以纳秒为单位的大致延迟。

用法：

```
nanosleep.u32 t;
```

指令描述：

1. 让线程休眠一段近似为 `t` 纳秒的时间；`t` 可以是寄存器或立即数；
2. 休眠时长是近似的，但保证落在 `[0, 2*t]` 区间内；
3. 实现可能会缩短 warp 内单个线程的休眠时长，以便让所有休眠线程同时唤醒。

注意事项：

1. PTX ISA 6.3 引入；
2. 需要 `sm_70` 及以上架构。

例子：

```
.reg .b32 r;
.reg .pred p;

nanosleep.u32 r;
nanosleep.u32 42;
@p nanosleep.u32 r;
```

#### 9.7.18.3. Miscellaneous Instructions: pmevent

触发一个或多个性能监视器事件。

用法：

```
pmevent a;       // 触发单个性能监视器事件
pmevent.mask a;  // 触发一个或多个性能监视器事件
```

指令描述：

1. 按立即数操作数 `a` 指定的事件索引或掩码，触发固定数量性能监视器事件中的一个或多个；
2. `pmevent`（不带 `.mask`）触发由立即数 `a` 索引的单个事件，`a` 的范围是 `0..15`；
3. `pmevent.mask` 触发一个或多个事件，16-bit 立即数 `a` 的每一位控制一个事件；
4. 程序化的性能监视器事件可以通过布尔函数与其他硬件事件组合，用于递增四个性能计数器之一。事件与计数器的关系通过主机端的 API 调用配置。

注意事项：

1. 目前有 16 个性能监视器事件，编号 0 到 15；
2. `pmevent` 在 PTX ISA 1.4 引入，`pmevent.mask` 在 PTX ISA 3.0 引入；
3. `pmevent` 支持所有目标架构；`pmevent.mask` 需要 `sm_20` 及以上架构。

例子：

```
pmevent 1;
@p pmevent 7;
@q pmevent.mask 0xff;
```

#### 9.7.18.4. Miscellaneous Instructions: trap

执行 trap 操作。

用法：

```
trap;
```

指令描述：

中止执行，并向主机 CPU 产生中断。

注意事项：

1. PTX ISA 1.0 引入；
2. 支持所有目标架构。

例子：

```
trap;
@p trap;
```

