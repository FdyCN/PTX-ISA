# Chapter 7. Abstracting the ABI

## 7.1.  Function Declarations and Definitions
在PTX中，函数定义使用`.func`进行标注，函数的定义包含可选的返回值列表、可选的输入参数列表以及必须的函数名。

并且必须在函数调用之前定义函数(这个没啥好说的)。

简单例子：
```
.func foo
{
 ...
 ret;
}

 ...
 // call foo;
 ...

```

标量和向量的基础类型的输入参数和返回参数，可以使用寄存器变量。在函数被调用时，实参可以是寄存器变量或常量，返回值可以直接放入寄存器变量中。调用时的实参和返回变量的类型和大小必须与被调用者对应的形式参数相匹配。

举个例子：
```
.func (.reg .u32 %res) inc_ptr ( .reg .u32 %ptr, .reg .u32 %inc ) // func. (返回值) 函数名 （输入参数）
{
 add.u32 %res, %ptr, %inc;
 ret;
}
 ...
 call (%r1), inc_ptr, (%r1,4);
 ...
```

当使用ABI(Application Binary Interface)时，`.reg`状态空间的参数必修至少为32-bit。所以要么在传参之前将小于32-bit的标量数据进行类型转换，要么使用接下来例句的按照结构体封装的`.param`状态空间参数。

像C中的结构体和联合体这样的对象，在PTX中被扁平化成寄存器或字节数组，并使用`.param`空间内存表示。如：
```
struct {
 double dbl;
 char c[4];
};

```

在PTX中，因为内存的访问需要对齐，所以上述的结构体参数总共占的内存为12bytes，并且8bytes对齐因为需要对齐访问`fp64`的数据。

看一个比较完整的例子：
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
    ... // computation using x,f1,c1,c2,c3,c4;
}
{
    .param .b8 .align 8 py[12];
    ...
    st.param.b64 [py+ 0], %rd;
    st.param.b8 [py+ 8], %rc1;
    st.param.b8 [py+ 9], %rc2;
    st.param.b8 [py+10], %rc1;
    st.param.b8 [py+11], %rc2;
    // scalar args in .reg space, byte array in .param space
    call (%out), bar, (%x, py);
 ...
}
```

在上述例子中，我们需要注意的`.param`被使用的两种方式：
1. 在函数的定义中`.param`参数`y`表示函数的形式参数；
2. 其次，在调用函数之前声明一个`.param`变量`py`，并用于设置传递给函数的结构体。

接下来是一些概念性的方式来考虑在设备函数中使用`.param`状态空间。
- 对于调用者而言：
  - `.param`状态空间用于设置后续被传入被调函数的参数，或者接受被调函数返回值的变量。
- 对于被调函数而言：
  - 反之，被调函数中`.param`用于表示被传入的参数或者被返回的非参数。

对于**参数传递**则会有如下的一些约束：
- 对于调用者而言：
  - 参数可以是`.param`、`.reg`或者是常数；
  - 当`.param`修饰的函数形参是字节数组的时候，实参也必须是字节数组，并且类型、大小和对齐尺寸都必须匹配。并且实参必须声明在与调用者相同的作用域内。
  - 当`.patam`修饰的函数形参是基础类型的标量或矢量时，实参必须是在`.param`或`.reg`空间，且大小和类型要匹配。或者说是类型匹配的常数；
  - 当`.reg`修饰函数形参时，约束与上一条相同；
  - 当`.reg`修饰函数形参时，其大小至少为32-bit；
  - 使用`st.param`进行参数传递必须立即跟在函数调用之前，使用`ld.param`进行返回值收集必须立即跟在函数调用之后，不支持任何控制流操作，**主要时为了方便编译器进行优化**(自己写的时候记住就行)。
- 对于被调函数而言：
  - 输入值和返回值可以是`.param`和`.reg`状态空间修饰的；
  - 在`.param`状态空间的内存，必须按照1\2\4\8\16字节进行对齐；
  - 在`.reg`状态空间的参数，大小至少为32-bit;
  - `.reg`可以被用于接收和返回基础类型的标量或者矢量，**在non-ABI模式下也包括sub-word size(不太理解non-ABI模式，但是sub-word size应该是只小于32-bit的大小)**。

注意，参数传递的状态空间是`.reg`还是`.param`对参数最终是在物理寄存器中还是在堆栈中传递没有影响。参数到物理寄存器和堆栈位置的映射取决于ABI定义和参数的顺序、大小和对齐方式。

### 7.1.1.  Changes from PTX ISA Version 1.x
PS: 看的时候直接跳过了这一小结，因为感觉稍微有点久远了。

## 7.2.  Variadic Functions
PTX 6.0版本支持将无大小的数组形参传递给一个函数，该函数可用于实现可变变量函数。

具体的一些参考在后续章节会接着说。(后续的11章)

## 7.3.  Alloca
PTX提供了`alloca`指令用于在runtime在每个线程的local stack上申请内存。被`alloca`返回的内存指针内存可以被`ld.local`和`st.local`指令进行访问。

为了促进用alloca分配的内存的回收，PTX提供了两个附加指令:
1. `stacksave`允许读取本地变量中堆栈指针的值；
2. `stackrestore`可以用保存的值恢复堆栈指针。
PS: 上述两个指令是PTX ISA 7.3预览版所加入的特性，后续可能还会有改变，所以并不能保证向后兼容。


