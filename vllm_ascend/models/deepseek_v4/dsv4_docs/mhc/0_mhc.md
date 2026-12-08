# 从残差连接到 mHC：DeepSeek-V4 多流残差的设计、约束与 Ascend 落地

## 0、引言

在 Transformer 的每个 block 里，都有一行不起眼的 `x = x + F(x)`。这条 2016 年由 ResNet 引入的残差连接，是过去十年把网络「堆得更深」的关键；十年后，DeepSeek-V4 把它重构成四条残差流加一个双随机混合矩阵（mHC），被视为残差范式的新一代。mHC 变的是实现方式——**子层算出的增量怎么汇回主干**；不变的是目的——给主干留一条恒等通路，让子层只学增量，以压住深层退化。本文从 ResNet 的一行加法讲起，一路落到 DeepSeek-V4 里 mHC 的算子与数据流，从「为什么这么设计」到「工程上怎么落地」。这十年的发展脉络：

- 2016 · ResNet 提出 Residual Connection；
- 2024 · ByteDance 提出 HC（Hyper-Connections），把「扩展残差流」立为 Scaling 的新方向；
- 2026 · DeepSeek 在 HC 基础上加入流形约束（Manifold-Constrained），称为 mHC，并在 DeepSeek‑V4 模型里正式纳入架构、对外提供服务。

先看整体脉络，图片来自 [DeepSeek-V4 论文](https://arxiv.org/pdf/2512.24880)：

![残差架构三代演进总览](images/image.png)

把这张图概括下来，就是一条「加宽 → 约束 → 落地」的演进链：

```mermaid
flowchart LR
    A(["ResNet<br/>1 条流<br/>固定加法"]) -->|"加宽"| B(["HC<br/>n 条流<br/>连接可学"])
    B -->|"约束"| C(["mHC<br/>n 条流<br/>连接受限"])
    C -->|"落地"| D(["DeepSeek-V4<br/>hc_mult = 4"])
    classDef g1 fill:#eef1f5,stroke:#8b98ab,stroke-width:2px,color:#243040;
    classDef g2 fill:#e8f0fe,stroke:#5b7fb5,stroke-width:2px,color:#16273d;
    classDef g3 fill:#f3eefc,stroke:#8a6fb0,stroke-width:2px,color:#2b1f42;
    classDef g4 fill:#fff4e5,stroke:#c98a3a,stroke-width:2px,color:#4a3110;
    class A g1;
    class B g2;
    class C g3;
    class D g4;
    linkStyle 0,1,2 stroke:#8b98ab,stroke-width:1.5px;
```

约定两个符号：$x$ 是残差流（residual stream）中跨层传递的表示；$F(x)$ 是残差分支算出的、要写回残差流的增量。三代并排成一张表（$n$ 为残差流条数）：

| 代次                   | 残差流（V4 中 $n=4$） | 汇回公式（$A_l$ 读取、$B_l$ 混合、$C_l$ 写入）          | 连接自由度与代价                                                                                                       |
| -------------------- | --------------- | ----------------------------------------- | -------------------------------------------------------------------------------------------------------------- |
| Residual Connections | 1 条             | $x_{l+1} = x_l + F(x_l)$                  | 无，加法写死：压住深层退化，但容量固定、汇入无选择性                                                                                     |
| HC                   | $n$ 条           | $x_{l+1} = B_l\,x_l + C_l\,F_l(A_l\,x_l)$ | 三组全自由（`pre` / `post` / `comb`）：容量、选择性、重组一次解决，$n \ll d$ 计算可忽略；但 `comb` 谱范数不受控，61 层可放大到 $1.02^{61}\approx3.35$ 倍 |
| mHC                  | $n$ 条           | 同式，`comb` 约束为双随机矩阵                        | `comb` 受限、`pre` / `post` 有界正权重：谱范数 $\le 1$，深度连乘不放大也不塌缩（Sinkhorn-Knopp 投影）                                      |

一句话：**用几何约束换数值稳定性**——不砍表达，只把参数限制在流形上。

**本文结构。** 后续各章按"上一章遗留的局限 → 下一章引入的补充"递进组织，建议顺序阅读：

| 章节 | 主题                                     | 核心问题                  | 主要结论                                                                   |
| -- | -------------------------------------- | --------------------- | ---------------------------------------------------------------------- |
| 1  | Residual Connections                   | 深层网络为何退化，残差连接如何缓解？    | 分支改学残差 $F \approx H - x$，最坏退化为恒等映射                                     |
| 2  | Hyper-Connections                      | 如何在不加宽隐藏维度的前提下扩展残差主干？ | 扩为 $n$ 条流，以读取门、写入门、流间混合取代固定加法                                          |
| 3  | Manifold-Constrained Hyper-Connections | 多流自由连接为何在深度方向失稳，如何约束？ | 投影至双随机流形，谱范数 $\le 1$，深度连乘非扩张                                           |
| 4  | 工程实现（vllm-ascend）                      | 上述约束如何落地为算子与数据流？      | 数据流 + `hc_pre` / `hc_post` / `hc_head` 三算子；约 84 M 参数、激活 ×4、KV Cache 不变 |

> 附录：A2 / A3 机器的 SoC 查询脚本与各级缓存实测参数。

## 1、Residual Connections

### 1.1 概述

传统网络让子层直接拟合目标映射 $H(x)$。层数一深，就会出现**退化问题**（degradation）：不是过拟合，而是训练误差反而变大——更深的网络没理由比更浅的差，可它偏偏训不好。

ResNet（[He et al., 2015](https://arxiv.org/pdf/1512.03385)）的改动很小：子层不动，只换学习目标——不学 $H(x)$，只学**残差** $F(x)=H(x)-x$，也就是"还差多少"。网络不必一次学出完整映射，只需学对当前表示的增量。三个符号的角色因此是：

| 符号     | 含义                 | 谁负责           |
| ------ | ------------------ | ------------- |
| $H(x)$ | 这个块**希望最终逼近**的目标映射 | 训练目标，不是某个层的输出 |
| $F(x)$ | 子层**实际输出**的东西      | 可学习参数         |
| $x$    | 输入，走直连通道           | 不经过任何参数       |

落到结构上，一个残差块只有两条分支：一条是**不经过任何参数**的直连边，把输入原样送到输出；另一条是子层 $F$。

```mermaid
flowchart LR
    X(["输入 x<br/>(T, D)"]) --> F["子层 F<br/>Attention / FFN"]
    F --> ADD(("＋"))
    X -.->|"直连"| ADD
    ADD --> Y(["输出 x′<br/>(T, D)"])
    linkStyle 2 stroke:#9aa7bd,stroke-width:1.5px,stroke-dasharray:5 4;
    classDef io fill:#eaf4ea,stroke:#5c8a63,stroke-width:2px,color:#1d3524;
    classDef op fill:#e8f0fe,stroke:#5b7fb5,stroke-width:2px,color:#16273d;
    classDef mix fill:#fdecec,stroke:#c46a6a,stroke-width:2px,color:#4a1d1d;
    class X,Y io;
    class F op;
    class ADD mix;
```

写成公式就是

$$
x_{l+1} = x_l + F(x_l)
$$

形状没有任何变化：进 $(T, D)$，出 $(T, D)$，$D = 7168$。

为什么这样改就管用？两条边合起来 $\mathrm{out}=F(x)+x$；当 $F$ 学的是 $H(x)-x$ 时，

$$
\mathrm{out}\approx\bigl(H(x)-x\bigr)+x=H(x).
$$

加回来的 $x$ 正好**抵消**残差里的 $-x$，不是额外再加一份。最坏情况也不亏：子层什么都没学到（$F\to0$）时，输出退化为 $x_l$，至少不劣于加深之前——这就是"短路连接保证性能不下降"的准确含义。

跨层传递的 $x$ 因此被称为**残差流**（residual stream）：每层只往这条流里写入一个增量 $F(x_l)$，而不是把整条流替换掉；浅层表示可以沿直连边直接被深层复用，不必逐层重编码。这条创新就是**残差连接**（Residual Connections），ResNet（Residual Network）由此得名——它在 2015 年 ILSVRC 夺冠、把可训练深度从十几层推到 152 层，今天 Transformer 的每个 block 仍是 $x \leftarrow x + \mathrm{Sublayer}(\mathrm{Norm}(x))$ 这一形式。

### 1.2 优势

残差为何"压得住"深度，可以从前向、反向两端看：前向看输出如何逐层累加、输入是否被保留；反向看梯度为什么有一条不衰减的通路。

#### 1.2.1 前向：输出是增量的累加

记第 $i$ 层的子层为 $F_i$（不同层权重不同），每层做的是

$$
x_{i+1} = x_i + F_i(x_i).
$$

从第 $l$ 层开始逐层代入，直到最后一层 $L$：

$$
\begin{aligned}
x_{l+1} &= x_l + F_l(x_l),\\
x_{l+2} &= x_{l+1} + F_{l+1}(x_{l+1})\\
        &= x_l + F_l(x_l) + F_{l+1}(x_{l+1}),\\
&\ \vdots\\
x_L &= x_l + \sum_{i=l}^{L-1} F_i(x_i).
\end{aligned}
$$

读法只有一句：**第 $L$ 层的输出 = 第 $l$ 层的输入 $x_l$ + 沿途所有层的增量之和。** 输入 $x_l$ 原样保留在每一项展开里，子层只往里"加东西"，从不替换它——这就是恒等通路的来源。

#### 1.2.2 反向：一条不衰减的直连通道

记 $\mathcal{L}$ 为损失。反向要回答的是：梯度如何从 $x_L$ 走回 $x_l$。$x_L$ 对 $x_l$ 的依赖有两条路——直连的 $x_l$ 本身，以及每个 $F_i(x_i)$ 中间接含有的 $x_l$。用链式法则把梯度写成"上游梯度 × 总导数"，再展开、拆项，一套连等下来：

$$
\begin{aligned}
\frac{\partial \mathcal{L}}{\partial x_l}
&= \frac{\partial \mathcal{L}}{\partial x_L}\,\frac{\partial x_L}{\partial x_l} \\
&= \frac{\partial \mathcal{L}}{\partial x_L}\left(I + \sum_{i=l}^{L-1}\frac{\partial F_i(x_i)}{\partial x_l}\right) \\
&= \underbrace{\frac{\partial \mathcal{L}}{\partial x_L}}_{\text{直连项}}
+\underbrace{\sum_{i=l}^{L-1}\frac{\partial \mathcal{L}}{\partial x_L}\frac{\partial F_i(x_i)}{\partial x_l}}_{\text{子层路径项}}.
\end{aligned}
$$

其中 $I$ 来自直连（$x_l$ 对自身求导得到单位阵）；$\partial F_i(x_i)/\partial x_l$ 是**总导数**——按链式法则展开，它是所有从 $x_l$ 到 $x_i$ 的路径上的偏导数矩阵乘积之和。

展开后，梯度被拆成两块，性质完全不同：

- **直连项**：$\partial \mathcal{L}/\partial x_L$ 乘上 $I$，原样传回。不经过权重，也不含多层偏导数矩阵连乘，**不会随深度指数衰减**。
- **子层路径项**：每条路径都是一串偏导数矩阵连乘，层数越多乘得越长。若每层偏导数矩阵的谱范数同号且 $<1$，乘积随深度指数趋零（梯度消失）；$>1$ 则指数放大（梯度爆炸）。深层网络难训，主要难在这一项。

所以"梯度高速公路"的准确含义是：反向传播时存在一条不经过权重、不做连乘的直连通道，把上游梯度原样送到任意浅层——即便所有子层路径都衰减到 0（$\partial F_i/\partial x \to 0$），直连项依旧完整。但这说的是"存在一条不衰减的通路"，而非"梯度总和一定不衰减"：极端情况下子层路径项可与直连项抵消（标量近似下子层导数取 $-1$，恰好抵消直连的 $1$），然而直连项本身不会被逐层乘小，层数再深也不会自动把它抹掉，这正是 ResNet 能堆深的关键。还需划清另一条边界：残差缓解的是深度带来的退化与系统性衰减（即梯度消失），**不是梯度爆炸**——$I$ 只保证有一条增益为 1 的通路，并不为梯度设上限，一旦子层偏导数矩阵的谱范数偏大，$I+J$ 照样会把梯度放大，爆炸只能靠归一化、梯度裁剪、合适初始化去压。

### 1.3 局限

残差连接有三条局限，分别卡在**容量、汇入方式、结构**上：

| 局限       | 具体表现                                                            |
| -------- | --------------------------------------------------------------- |
| 容量固定     | 残差流宽度由隐藏维度决定、不能单独加宽；加深也不扩容，强行加宽又连带放大子层计算。                       |
| 汇入方式固定   | 子层输出与主干固定 $1:1$ 相加，不能按 token 调整比重——想多用子层只能让它输出更大，想绕过子层只能让它输出 0。 |
| 结构无法分流重组 | 不同来源的表示只能叠进同一条向量，无法分开独立保存，更无法在流间搬运重组。                           |

三条其实是同一个根源——**主干只有一条，汇入方式又写死**。下一章 HC 正是冲着这两点去的。

***

## 2、Hyper-Connections

### 2.1 概述

HC（Hyper-Connections）出自论文 [HYPER-CONNECTIONS](https://arxiv.org/pdf/2409.19606)，在 Transformer 块中的用法如下图：

![alt text](images/image-5.png)

**一句话概括**：把「1 条固定残差流 + 写死的加法」换成可学习的 $(n+1)\times(n+1)$ 连接矩阵 $\mathcal{HC}$，让网络自己学每条连接有多强；至于层与层最终串行、并行还是混合排列，是这一学习过程顺带涌现的结果（见 2.2）。

它不动子层，只改残差，且只改两处：

1. 把残差流从 1 条扩成 $n$ 条（$n$ 称扩张率）；
2. 把固定的 $+$ 拆成三组可学习连接——读取 `pre`、流间混合 `comb`、写入 `post`。

**收益。** 加宽的是**残差流**、不是隐藏维度：子层入口先用 `pre` 把 $n$ 条压回 1 条 $D$ 维，所以 Attention/FFN 的计算量、参数与 KV Cache 全不变；换来的能力是不同来源的表示可以分存在 $n$ 条流里、按需读写——正好对应 1.3 的三条局限。代价与隐患统一放在 2.3。

**记号对齐**（后文换用，含义不变）：读取 `pre`、写入 `post`、混合 `comb` 分别对应矩阵三块 $\mathbf{A_m}$、$\mathbf{B}$、$\mathbf{A_r}$，也对应引言的 $A_l$、$C_l$、$B_l^{\intercal}$；子层统一记为 $\mathcal{T}$（即 1.x 的 $F$）。

**连接矩阵。** 把 1 个「进子层的端口」和 $n$ 条残差流共 $n+1$ 个槽位两两相连，即得 $(n+1)\times(n+1)$ 矩阵；第 0 行/列是端口，第 $1..n$ 行/列是流：

$$
\mathcal{HC}=\begin{pmatrix}\mathbf{0}_{1\times1}&\mathbf{B}\\ \mathbf{A_m}&\mathbf{A_r}\end{pmatrix}
=\begin{pmatrix}0&\beta_1&\cdots&\beta_n\\ \alpha_{1,0}&\alpha_{1,1}&\cdots&\alpha_{1,n}\\ \vdots&\vdots&\ddots&\vdots\\ \alpha_{n,0}&\alpha_{n,1}&\cdots&\alpha_{n,n}\end{pmatrix}\in\mathbb{R}^{(n+1)\times(n+1)}
$$

左上角恒为 0（端口不连自己），可学的只有其余三个非零块，共 $2n+n^2=n(n+2)$ 个元素：

| 连接        | 论文记号           | 形状          | 分块式                                                                           | 作用                                                                                                                       |
| --------- | -------------- | ----------- | ----------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------ |
| 读取 `pre`  | $\mathbf{A_m}$ | $n\times1$  | $\mathbf{y}^{\intercal}=\mathbf{A_m}^{\intercal}\mathbf{x}_l$                 | $n\to1$：**分支入口**——从残差流读出 1 条，作为分支输入。$\alpha_{i,0}$ 是第 $i$ 条流的读取权重，$\mathbf{y}$ 即全部流按该列加权求和；为 0 表示这条流这次不参与。               |
| 混合 `comb` | $\mathbf{A_r}$ | $n\times n$ | $\mathbf{x}'_l=\mathbf{A_r}^{\intercal}\mathbf{x}_l$                          | $n\to n$：**主干更新**——在残差流内部把 $n$ 条流重新分配。$\alpha_{i,j}$ 是「第 $i$ 条流搬到第 $j$ 条流」的权重；对角 $\alpha_{j,j}$ 是它自己保留多少（残差连接里这步恒为 $I$）。 |
| 写入 `post` | $\mathbf{B}$   | $1\times n$ | $\hat{\mathbf{x}}=\mathbf{x}'_l+\mathbf{B}^{\intercal}\mathbf{u}^{\intercal}$ | $1\to n$：**分支出口**——把分支输出 $\mathbf{u}$ 写回 $n$ 条流。$\beta_j$ 是第 $j$ 条流的写入增益、不限 $[0,1]$；为 0 表示这条流这次不收该子层的更新。                 |

三块加一个子层就构成一层：$\mathbf{A_m}$ 读、$\mathcal{T}$ 算、$\mathbf{A_r}$ 混、$\mathbf{B}$ 写。下面先把三块拼回矩阵、看它如何作用到状态，再落到逐元素式。

**矩阵如何作用到状态。** 它右乘一个 $(n+1)\times d$ 的堆叠矩阵：第 0 行是子层端口（$\mathbf{B}$ 往这里写、$\mathbf{A_m}$ 从这里读），第 $1..n$ 行是 $n$ 条流。这正是矩阵取 $(n+1)\times(n+1)$、而非 $n\times n$ 的原因：

$$
\mathbf{G}=\begin{pmatrix}\mathbf{u}^{\intercal}\\ \mathbf{x}_l\end{pmatrix}
=\begin{pmatrix}\mathcal{T}(\mathbf{y})^{\intercal}\\ \mathbf{x}_{l,1}\\ \vdots\\ \mathbf{x}_{l,n}\end{pmatrix}\in\mathbb{R}^{(n+1)\times d}
$$

矩阵按“行 = 来源、列 = 去向”存，按 $1+(n)$ 分块展开：

$$
\mathcal{HC}^{\intercal}\mathbf{G}=
\begin{pmatrix}0&\mathbf{A_m}^{\intercal}\\ \mathbf{B}^{\intercal}&\mathbf{A_r}^{\intercal}\end{pmatrix}
\begin{pmatrix}\mathbf{u}^{\intercal}\\ \mathbf{x}_l\end{pmatrix}
=\begin{pmatrix}\mathbf{A_m}^{\intercal}\mathbf{x}_l\\ \mathbf{B}^{\intercal}\mathbf{u}^{\intercal}+\mathbf{A_r}^{\intercal}\mathbf{x}_l\end{pmatrix}
=\begin{pmatrix}\mathbf{y}^{\intercal}\\ \mathbf{x}_{l+1}\end{pmatrix}
$$

第一块行给出层输入 $\mathbf{y}$（只读 $n$ 条流、不碰 $\mathbf{u}$），后 $n$ 块行给出新的 $n$ 条流。逐元素即一个加权和：

$$
\mathbf{y}=\sum_{i=1}^{n}\alpha_{i,0}\,\mathbf{x}_{l,i},
\qquad
\mathbf{x}_{l+1,j}=\beta_j\,\mathbf{u}+\sum_{i=1}^{n}\alpha_{i,j}\,\mathbf{x}_{l,i}
$$

拼起来就是论文的一层递推：

$$
\hat{\mathbf{x}}=\mathcal{HC}(\mathcal{T},\mathbf{x})=\mathbf{B}^{\intercal}\,\mathcal{T}(\mathbf{x}^{\intercal}\mathbf{A_m})^{\intercal}+\mathbf{A_r}^{\intercal}\mathbf{x}
$$

按「读 → 算 → 写」三步看：

$$
\underbrace{\mathbf{y}=\sum_{j=1}^{n}\mathrm{pre}_j\,\mathbf{x}_{l,j}}_{\text{读取：}n\to1}
\;\longrightarrow\;
\underbrace{\mathbf{u}=\mathcal{T}(\mathbf{y})}_{\text{子层}}
\;\longrightarrow\;
\underbrace{\mathbf{x}_{l+1}=\mathrm{comb}^{\intercal}\mathbf{x}_l+\mathrm{post}\odot\mathbf{u}}_{\text{混合 }n\to n\text{，写入 }1\to n}
$$

（此处 $\mathrm{pre}=\mathbf{A_m}$、$\mathrm{comb}=\mathbf{A_r}$、$\mathrm{post}=\mathbf{B}^{\intercal}$，与上表三块同义。）

一层的完整数据流如下：

```mermaid
flowchart LR
    X(["输入 x<br/>(T, n, D)"]) -->|"读取 pre：n→1"| Y["y<br/>(T, D)"]
    Y --> F["子层 F<br/>Attention / FFN"]
    F --> U["u<br/>(T, D)"]
    U -->|"写入 post：1→n"| ADD(("＋"))
    X -.->|"混合 comb：n→n"| R["r<br/>(T, n, D)"]
    R --> ADD
    ADD --> O(["输出 x′<br/>(T, n, D)"])
    linkStyle 4 stroke:#9aa7bd,stroke-width:1.5px,stroke-dasharray:5 4;
    classDef io fill:#eaf4ea,stroke:#5c8a63,stroke-width:2px,color:#1d3524;
    classDef op fill:#e8f0fe,stroke:#5b7fb5,stroke-width:2px,color:#16273d;
    classDef mix fill:#fdecec,stroke:#c46a6a,stroke-width:2px,color:#4a1d1d;
    classDef stream fill:#eef1f5,stroke:#8b98ab,stroke-width:2px,color:#243040;
    class X,O stream;
    class Y,U,F op;
    class R stream;
    class ADD mix;
```

**权重的两种取法。** $n(n+2)$ 个元素是「写死」还是「按输入现算」，区分出静态 HC 与动态 HC。

**静态 HC（SHC）。** $\beta_i,\alpha_{i,j}$ 是每层独立的一组可学标量，训练完即固定，每个模块 $n(n+2)$ 个参数。

**动态 HC（DHC）。** 权重由当前输入现算：先把 $n$ 条流归一化，再由它一次性预测三组增量——

$$
\overline{\mathbf{x}}=\mathrm{norm}(\mathbf{x})
$$

$$
\begin{aligned}
\mathcal{B}(\mathbf{x})&=s_\beta\circ\tanh(\overline{\mathbf{x}}\mathbf{W}_\beta)^{\intercal}+\mathbf{B}\in\mathbb{R}^{1\times n},\quad \mathbf{W}_\beta\in\mathbb{R}^{d\times1}\\
\mathcal{A}_m(\mathbf{x})&=s_\alpha\circ\tanh(\overline{\mathbf{x}}\mathbf{W}_m)+\mathbf{A}_m\in\mathbb{R}^{n\times1},\quad \mathbf{W}_m\in\mathbb{R}^{d\times1}\\
\mathcal{A}_r(\mathbf{x})&=s_\alpha\circ\tanh(\overline{\mathbf{x}}\mathbf{W}_r)+\mathbf{A}_r\in\mathbb{R}^{n\times n},\quad \mathbf{W}_r\in\mathbb{R}^{d\times n}
\end{aligned}
$$

两种取法都只回答了「怎么算」；下一节（2.2）回答「为什么这样算划算」，以及 $n$ 与初始化该怎么取。

### 2.2 优势

HC 只改两处——残差流 $1\to n$、固定加法拆成三组可学习连接。下面逐一看收益。

**改动①：$1\to n$，加宽载体而不加宽计算。** 扩容原本只有两条路：加深不增容，加宽 $D$ 又让子层算力跟着涨。HC 走第三条：$D$ 不动，横向复制成 $n$ 条流。入口 `pre` 先压回 1 条 $D$ 维，故 Attention/FFN 的计算、参数与 KV Cache 全不变，只多 $n\times D$ 的层间激活；而 $n$ 条流能让不同来源分开存放，正解 1.3「结构无法分流重组」。

**改动②：固定加法 → 三组可学习连接。** 传统残差把「读哪条、写哪条、怎么搬」全写死，HC 拆成三个可学动作：

- `post`（写，$1\to n$）：$u$ 照常算，写哪条、写多少逐 token 定。让某条流跳过子层，只需把 `post` 压 0，$u$ 与梯度照常——出力大小与训练信号解耦。
- `pre`（读，$n\to1$）：子层从哪几条流各取多少由权重定，无关的流权重趋 0。
- `comb`（混，$n\to n$）：流间搬运重组，让不同来源分开存、按需取。

**反向也受益。** 直连项由单个 $I$ 变成 $\mathrm{comb}^{\intercal}$，梯度可沿 $n$ 条流分别回传。

> $\mathrm{comb}=I$、$\mathrm{post}=\mathbf{1}$、$\mathrm{pre}=\mathbf{1}$ 时退化为 $x+F(x)$——**残差连接是 HC 的特例**（$n=1$ 的端点）。

**初始化：起点等于普通残差。** 取 $\mathbf{B}=\mathbf{1}$、$\mathbf{A_r}=\mathbf{I}$、$\mathbf{A_m}=\mathbf{e}_{k\bmod n}$，$t=0$ 时精确退化为 $\mathbf{x}^k=\mathcal{T}(\mathbf{x}^{k-1})+\mathbf{x}^{k-1}$，即从「$n$ 份相同残差」起步，训练只负责把连接学歪。

**$n$ 必须大于 1。** $n=1$ 时矩阵退化成 $2\times2$，`comb` 只能整体缩放、`pre` 只有一条路，网络没有第二个旋钮，实验里甚至比基线更差；$n\ge2$ 才同时出现「长程衰减」与「底层复用」两种模式，$n$ 从 2 到 4 涨点、到 8 趋平，V4 取 $n=4$。

论文中实测结果如图：

![alt text](images/image-6.png)

### 2.3 局限

HC 的代价集中在显存、参数、算力与稳定性四笔：

| 维度  | 代价                                                                                        |
| --- | ----------------------------------------------------------------------------------------- |
| 显存  | 残差主干从 $(T, D)$ 变成 $(T, n, D)$，激活约为原来的 $n$ 倍（V4 取 $n=4$）；KV Cache 不受影响——进 Attention 前已压回单流 |
| 参数  | 每层 $2n+n^2=n(n+2)$ 个连接标量，实测全模型参数 +0.03%                                                   |
| 算力  | 每层多两次小门控投影，实测 FLOPs +0.2%，量级远小于子层矩阵乘                                                      |
| 稳定性 | $\mathrm{comb}$ 完全自由时，深度连乘 $\prod_l \mathrm{comb}_l$ 的谱范数可能随层数指数放大或衰减                     |

前三笔是常数级的，真正的隐患在第四笔。残差连接这条通路的系数是 $I$（谱范数恒为 1），HC 换成了 $\mathrm{comb}$，通路增益就成了 $\prod_l \mathrm{comb}_l$：设某层 $\mathrm{comb}$ 的谱范数为 1.02，61 层连乘最坏放大 $1.02^{61}\approx3.35$ 倍；若是 1.1，则达 $1.1^{61}\approx335$ 倍。

后果分两层：

- **数值上**：前向激活与反向梯度被同比例放大或压缩——放大到一定程度是激活溢出、梯度爆炸，压缩下去则激活与梯度一起趋零；轻则训练对学习率、初始化、梯度裁剪变敏感，重则出现 NaN 或深层参数几乎不再更新。
- **结构上**：残差流被放大时，子层增量占比越来越小，深层等于被旁路；被压缩时则相反，累积的残差被逐层新增量盖过。

***

## 3、Manifold-Constrained Hyper-Connections

### 3.1 概述

mHC（Manifold-Constrained Hyper-Connections，流形约束超连接）出自论文 [mHC: Manifold-Constrained Hyper-Connections](https://arxiv.org/pdf/2512.24880)。一句话：**把 HC 里那个跨层连乘的混合矩阵投影到“必然守恒”的流形上，把恒等映射修回来。**

HC 付出的正是守恒性。残差连接里 $\mathbf{x}_L=\mathbf{x}_l+\sum_{i}\mathcal{F}(\mathbf{x}_i)$，那个 $\mathbf{x}_l$ 原样到达深层，流间平均信号强度在前向与反向都不随层数变；HC 把这个主项换成了 $\prod_l\mathcal{H}^{\mathrm{res}}_l\mathbf{x}$，而这个矩阵没有任何约束。论文在 27B 模型上实测：HC 的复合映射最大增益（Amax Gain Magnitude，前向取行绝对值之和、反向取列绝对值之和）峰值到 **3000**，并在约 12k 步出现 loss 突增。

mHC 只动这个矩阵的取值集合，多流结构与三组连接各自的职责（读、写、混）一律保留，mHC的双随机流形约束如下：

![Manifold-Constrained Hyper-Connections 的双随机流形约束示意](images/image-1.png)

| 连接        | 论文记号                                                     | HC 的取值 | mHC 的投影          | 投影后          | 为什么这么投             |
| --------- | -------------------------------------------------------- | ------ | ---------------- | ------------ | ------------------ |
| 读取 `pre`  | $\mathcal{H}^{\mathrm{pre}}_l\in\mathbb{R}^{1\times n}$  | 任意实数   | $\sigma(\cdot)$  | $(0,1)^n$    | 非负：正负系数相加会相互抵消     |
| 写入 `post` | $\mathcal{H}^{\mathrm{post}}_l\in\mathbb{R}^{1\times n}$ | 任意实数   | $2\sigma(\cdot)$ | $(0,2)^n$    | 同上；乘 2 让“整体增强”仍然可达 |
| 混合 `comb` | $\mathcal{H}^{\mathrm{res}}_l\in\mathbb{R}^{n\times n}$  | 任意实数矩阵 | Sinkhorn-Knopp   | Birkhoff 多面体 | 行、列和同时为 1：恒等通路的守恒版 |

```mermaid
flowchart TB
    subgraph PRE["读取 pre（1×n）"]
        direction LR
        A1(["任意实数 ℝ"]) ==>|"σ(·)"| B1(["有界正权重<br/>(0,1)ⁿ"])
    end
    subgraph POST["写入 post（1×n）"]
        direction LR
        A2(["任意实数 ℝ"]) ==>|"2σ(·)"| B2(["有界正权重<br/>(0,2)ⁿ"])
    end
    subgraph COMB["混合 comb（n×n）"]
        direction LR
        A3(["任意矩阵<br/>可能放大或塌缩"]) ==>|"softmax + Sinkhorn×19"| B3(["Birkhoff 双随机矩阵<br/>行和 = 列和 = 1"])
    end
    classDef bad fill:#fdecec,stroke:#c46a6a,stroke-width:2px,color:#4a1d1d;
    classDef good fill:#eaf4ea,stroke:#5c8a63,stroke-width:2px,color:#1d3524;
    class A1,A2,A3 bad;
    class B1,B2,B3 good;
    style PRE fill:#fdf7f7,stroke:#d8a7a7
    style POST fill:#fdf7f7,stroke:#d8a7a7
    style COMB fill:#fdf7f7,stroke:#d8a7a7
```

两处记号提示：论文把三组连接叫 $\mathcal{H}^{\mathrm{pre}}$ / $\mathcal{H}^{\mathrm{post}}$ / $\mathcal{H}^{\mathrm{res}}$，与 HC 那篇的 $\mathbf{A_m}$ / $\mathbf{B}$ / $\mathbf{A_r}$ 一一对应；本文沿用 `pre` / `post` / `comb`。

还有两处实现差异：① HC 的动态项是 $\alpha\tanh(\cdot)+\mathbf{b}$，mHC 把它换成**线性投影** $\alpha(\vec{\mathbf{x}}'\varphi)+\mathbf{b}$，非线性全部挪到末端的 $\sigma$ / $2\sigma$ / Sinkhorn 上；② 归一化的对象从“每条流各算各的”变成**把 $n$ 条流展平成 $nC$ 维再算**。

**为什么双随机能修好恒等映射。** 论文的出发点是：**恒等映射本身就是一种守恒机制**（identity mapping as conservation）——它保证流间平均信号强度在前向与反向都不随层数变化。HC 一旦把主项换成连乘，这个守恒就没了。

把 $\mathcal{H}^{\mathrm{res}}$ 限制到双随机集合

$$
\mathcal{B}_n=\Bigl\{\,M\in\mathbb{R}^{n\times n}\;\Big|\;M\mathbf{1}_n=\mathbf{1}_n,\ \ \mathbf{1}_n^{\top}M=\mathbf{1}_n^{\top},\ \ M\ge0\,\Bigr\}
$$

能拿回三条性质，正好对应论文列出的三条：

1. **范数不增**：$\|\mathcal{H}^{\mathrm{res}}\|_2\le1$。由 $\|M\|_2\le\sqrt{\|M\|_1\|M\|_\infty}$，行和、列和都为 1 给出 $\|M\|_1=\|M\|_\infty=1$，于是谱范数也被压到 1 以内——非扩张，梯度爆炸被挡住。
2. **乘法封闭**：双随机矩阵相乘仍是双随机，所以复合映射 $\prod_i\mathcal{H}^{\mathrm{res}}_{L-i}$ 永远留在流形里。这条比“单层有界”关键得多：它管的是**连乘**，不是一层。
3. **几何解释**：$\mathcal{B}_n$ 是置换矩阵的凸包（Birkhoff–von Neumann），$\mathcal{H}^{\mathrm{res}}$ 相当于“若干种流置换的凸组合”；反复作用会**单调增加流间混合**，可以当作一个稳健的特征融合机制。

于是尺度上：残差连接保证 $\|\mathbf{x}+\mathcal{F}(\mathbf{x})\|$ 里有一份不衰减的 $\mathbf{x}$；mHC 保证“多流混合”这一步既不放大也不塌缩。两者是同一件事的两种写法——一个是 1 条流的常数 $1$，一个是 $n$ 条流的双随机矩阵。

**怎么投影：Sinkhorn-Knopp。** 论文的算子分两步：先取指数保证正性，再交替做行、列归一化，共 $t_{\max}=20$ 轮：

$$
\mathbf{M}^{(0)}=\exp\big(\tilde{\mathcal{H}}^{\mathrm{res}}_l\big),
\qquad
\mathbf{M}^{(t)}=\mathcal{T}_r\big(\mathcal{T}_c(\mathbf{M}^{(t-1)})\big)
$$

其中 $\mathcal{T}_r,\mathcal{T}_c$ 就是按行、按列除以各自的和，迭代收敛到双随机矩阵 $\mathbf{M}^{(t_{\max})}$。（V4 的实现以 softmax 起步再做 19 轮，与“exp 后交替 20 轮”收敛到同一不动点，只是轮次记法不同。）

实现上（V4，`hc_eps=1e-6`）每轮的两步归一化是：

$$
M_{ij} \leftarrow \frac{M_{ij}}{\sum_{k} M_{ik} + \varepsilon},
\qquad
M_{ij} \leftarrow \frac{M_{ij}}{\sum_{k} M_{kj} + \varepsilon}
$$

```python
comb = softmax(mixes_comb) + eps            # 第 0 轮
for it in range(1, 20):                     # 第 1 ~ 19 轮
    comb = comb / (comb.sum(dim=-1, keepdim=True) + eps)   # 行归一化
    comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)   # 列归一化
```

**数值演示**：取一个 $4 \times 4$ 的 logits 矩阵，按同样规则实际跑一遍（$\varepsilon = 10^{-6}$）。初始 softmax 后行和为 1、列和未齐：

$$
M^{(0)} =
\begin{bmatrix}
0.5151 & 0.2094 & 0.1040 & 0.1715 \\
0.1524 & 0.5593 & 0.1022 & 0.1862 \\
0.1140 & 0.1701 & 0.4623 & 0.2537 \\
0.2135 & 0.0868 & 0.1748 & 0.5250
\end{bmatrix}
$$

第 19 轮后，行、列和都已到 1.0000：

$$
M^{(19)} =
\begin{bmatrix}
0.5176 & 0.2046 & 0.1269 & 0.1509 \\
0.1550 & 0.5529 & 0.1262 & 0.1659 \\
0.1073 & 0.1555 & 0.5281 & 0.2091 \\
0.2201 & 0.0870 & 0.2188 & 0.4741
\end{bmatrix}
$$

收敛过程：

| 迭代轮次         | max 行和偏差          | max 列和偏差 |
| ------------ | ----------------- | -------- |
| 0（仅 softmax） | $\approx 0$（构造保证） | 0.156    |
| 1            | 0.052             | 0        |
| 2            | 0.0065            | 0        |
| 3            | 0.0010            | 0        |
| 5            | $< 10^{-4}$       | 0        |
| 19           | $< 10^{-5}$       | 0        |

第 1 轮结束时列和已精确为 1，此后行和逐轮收敛：对上表这组分布，第 5 轮偏差已到 $<10^{-4}$，20 轮是给更极端分布留的余量。这也解释了配置里 `hc_sinkhorn_iters=20` 而不是 100——再往上收益趋零，而每轮每个 token 要做 32 次除法（行、列各 16 次）和 8 次归约（行、列各 4 次）。

### 3.2 优势

mHC 换来的是稳定性，同时几乎不牺牲表达力。三条优势：

| 优势 | 依据 |
| --- | --- |
| 深度稳定 | `comb` 是双随机矩阵：谱范数 $\le 1$，且对乘法封闭，连乘不放大也不塌缩（3.1） |
| 表达力不损 | 16 个元素只丢 7 个自由度，丢掉的恰好是「整体缩放」 |
| 参数零增量 | 与 HC 同形，只多一次投影与 20 轮 Sinkhorn |

**自由度：16 → 9。** 双随机要求 4 个行和为 1、4 个列和为 1；两组不独立（都推出总和 = 4），独立约束只有 7 个，于是 $16 - 7 = 9$，通式 $(n-1)^2$。等价地：填好左上 $3\times3$ 的 9 个数，其余 7 个由行和、列和唯一反推。非负只是在这个 9 维空间里切出一个凸多面体（Birkhoff 多面体），不降维。

**流间混合仍然自由。** 第 $c$ 条输出流可按任意非负权重（和为 1）组合 4 条输入流，从「接近单位阵」到「全 $1/4$」都在流形上。整体增强/削弱也没丢，挪到了 `pre` / `post`（权重和分别落在 $(0,4)$ 与 $(0,8)$）；且每个 token 独立一套门控，表达力在 batch 维度展开。

**退化检查。** $n=1$ 时 $1 \times 1$ 的双随机矩阵只能是 $[1]$，正好回到残差连接。

一句话：mHC 钉死的只是「跨层连乘会失控」的那一维（整体缩放），4 条流怎么混合本身仍然自由。

**残差连接给出恒等通路 → HC 把通路扩成可学习的多流 → mHC 把最危险的混合矩阵约束到流形上**。

***

## 4、mHC 工程实现

落到工程上，要回答三个问题：**代码在哪、怎么算、代价多大。** 本章先交代代码基线、模型参数与算子清单，并选定一组贯穿全章的算例；再看一次前向的数据流；然后逐个拆 `hc_pre`（压流 + 出三套门控）、`hc_post`（把子层输出写回 4 条流）与 `hc_head`（出口收口）；最后把参数、计算与显存三笔开销算清。

**代码索引**

| 项                   | 位置                                                                                                     |
| ------------------- | ------------------------------------------------------------------------------------------------------ |
| 代码基线                | vllm-ascend v0.32.0rc                                                                                  |
| 模型实现                | [vllm\_ascend/models/deepseek\_v4/model.py](../model.py)（`DeepseekV4DecoderLayer` / `DeepseekV4Model`） |
| `hc_pre` Python 封装  | [model.py:L783-L787](../model.py#L783-L787)                                                            |
| `hc_post` Python 封装 | [model.py:L789-L793](../model.py#L789-L793)                                                            |
| `hc_head`           | [model.py:L949-L956](../model.py#L949-L956)                                                            |
| 算子注册（torch schema）  | [csrc/torch\_binding.cpp:L3526-L3552](../../../../csrc/torch_binding.cpp#L3526-L3552)                  |
| `hc_pre` 算子         | [csrc/moe/hc\_pre](../../../../csrc/moe/hc_pre)                                                        |
| `hc_post` 算子        | [csrc/moe/hc\_post](../../../../csrc/moe/hc_post)                                                      |

**模型与 mHC 参数**

取 DeepSeek-V4-Pro-0813（W4A8），字段来自权重目录下的 [0\_DeepSeek-V4-Pro-0813-w4a8\_config.json](0_DeepSeek-V4-Pro-0813-w4a8_config.json)：

| 参数                  | 值                    | 说明                                 |
| ------------------- | -------------------- | ---------------------------------- |
| 模型                  | DeepSeek-V4-Pro-0813 | —                                  |
| 量化方式                | W4A8                 | 只压线性层；`hc_*` 门控权重仍是 fp32           |
| `hc_mult`           | 4                    | 残差流条数$n$                           |
| `hc_sinkhorn_iters` | 20                   | 1 次 softmax + 19 轮行/列归一            |
| `hc_eps`            | 1e-6                 | 门控下限，兼作 Sinkhorn 的防零项              |
| `hidden_size`       | 7168                 | 单条流宽度$D$                           |
| `num_hidden_layers` | 61                   | 主模型解码层数                            |
| `hc_dim`（派生）        | 28672                | $4 \times 7168$，一个 token 的 4 条流拼起来 |
| `mix_hc`（派生）        | 24                   | $(2 + 4) \times 4$，门控投影的行数         |

**算子清单**

mHC 在 vllm-ascend 里对应**2 个自定义 Ascend C 算子**——`torch.ops._C_ascend.npu_hc_pre_v2`、`torch.ops._C_ascend.npu_hc_post`——以及**一个 `hc_head` 收口操作**：

| 位置     | 接口              | 实现                          | 调用次数                     |
| ------ | --------------- | --------------------------- | ------------------------ |
| 层内 · 读 | `npu_hc_pre_v2` | Ascend C，`csrc/moe/hc_pre`  | 每层 2 次：Attention 前、FFN 前 |
| 层内 · 写 | `npu_hc_post`   | Ascend C，`csrc/moe/hc_post` | 每层 2 次：Attention 后、FFN 后 |
| 模型出口   | `hc_head`       | 纯 PyTorch，无 kernel          | 每前向 1 次                  |

两个 Ascend C 算子都是「算子原型 + Ascend C kernel + ACLNN 接口」的形态：原型在 [hc\_pre\_def.cpp](../../../../csrc/moe/hc_pre/op_host/hc_pre_def.cpp) / [hc\_post\_def.cpp](../../../../csrc/moe/hc_post/op_host/hc_post_def.cpp)，kernel 在各自的 `op_kernel/`，torch 侧经 [torch\_binding.cpp](../../../../csrc/torch_binding.cpp) 的 `EXEC_NPU_CMD(aclnnHcPre, ...)` 调起。两个原型都挂了 `ascend910b` / `ascend910_93`（A2/A3）。**本章按 A2 / A3 这一套讲**，下面提到的切分、workspace、核分工，都是 A2/A3 的代码。`hc_head` 没有 kernel——它只在 61 层跑完后把 4 条流按权重压回 1 条，几行 PyTorch 就够。

按主模型 61 层算，一次前向是 $61 \times 4 = 244$ 次自定义算子调用，外加 1 次 `hc_head`。下面按「数据流 → 算子 → 开销」展开。

**贯穿全章的算例**

后面的切分、workspace、核分工与实测统一用下面这组取值，各节不再重复交代：

| 项       | 取值                                                                    |
| ------- | --------------------------------------------------------------------- |
| 硬件      | A3（Ascend910\_9382），24 AIC / 48 AIV；A2 的 910B3 是 20 AIC / 40 AIV，网格不同 |
| token 数 | $T = 2048$（即 kernel 里的 `bs`）                                          |
| `x`     | `(2048, 4, 7168)`                                                     |
| `hc_fn` | `(24, 28672)`                                                         |
| 矩阵乘视角   | `(2048, 28672) × (28672, 24)`                                         |

### 4.1 数据流

**模型两端。** 入口把 embedding 沿"流"复制 4 份（[model.py:L1004](../model.py#L1004)），出口用 `hc_head` 压回 1 条（调用在 [model.py:L1043](../model.py#L1043)），之后才是最终的 RMSNorm 与 `lm_head`：

```mermaid
flowchart LR
    E(["embedding<br/>(T, 7168)"]) -->|"repeat ×4"| X0["x<br/>(T, 4, 7168)"]
    X0 --> L["DecoderLayer<br/>× 61"]
    L --> XN["x<br/>(T, 4, 7168)"]
    XN --> H["hc_head<br/>4 → 1"]
    H --> N["RMSNorm<br/>7168"]
    N --> LM(["lm_head"])
    classDef io fill:#eaf4ea,stroke:#5c8a63,stroke-width:2px,color:#1d3524;
    classDef stream fill:#eef1f5,stroke:#8b98ab,stroke-width:2px,color:#243040;
    classDef op fill:#e8f0fe,stroke:#5b7fb5,stroke-width:2px,color:#16273d;
    classDef gate fill:#f3eefc,stroke:#8a6fb0,stroke-width:2px,color:#2b1f42;
    class E,LM io;
    class X0,XN stream;
    class L,N op;
    class H gate;
```

注意 `hc_head` 之后还有一层 `self.norm`（[model.py:L1045](../model.py#L1045)）：`hc_head` 只负责"4 → 1"的加权求和，带 $\gamma$ 的最终归一化仍按普通模型放在 `lm_head` 之前。

**层内结构。** 每个 DecoderLayer 里 `hc_pre` / `hc_post` 各两次，把 Attention 和 MoE 各包一圈：

```mermaid
flowchart LR
    X(["x<br/>(T, 4, D)"]) --> P1["hc_pre<br/>4 → 1"]
    X -.->|"clone"| R1["residual"]
    P1 --> A["Attention"]
    A --> Q1["hc_post<br/>1 → 4"]
    R1 -.-> Q1
    Q1 --> P2["hc_pre<br/>4 → 1"]
    Q1 -.->|"clone"| R2["residual"]
    P2 --> M["MoE / FFN"]
    M --> Q2["hc_post<br/>1 → 4"]
    R2 -.-> Q2
    Q2 --> O(["x′<br/>(T, 4, D)"])
    linkStyle 1,4,6,9 stroke:#9aa7bd,stroke-width:1.5px,stroke-dasharray:5 4;
    classDef stream fill:#eef1f5,stroke:#8b98ab,stroke-width:2px,color:#243040;
    classDef op fill:#e8f0fe,stroke:#5b7fb5,stroke-width:2px,color:#16273d;
    classDef pre fill:#e6f4f1,stroke:#3f8f7d,stroke-width:2px,color:#123a32;
    classDef post fill:#fff4e5,stroke:#c98a3a,stroke-width:2px,color:#4a3110;
    class X,O,R1,R2 stream;
    class A,M op;
    class P1,P2 pre;
    class Q1,Q2 post;
```

对应的代码骨架（[model.py:L795-L829](../model.py#L795-L829)）：

```python
residual = hidden_states.clone()                            # 留下压缩前的 4 条流
hidden_states, post, comb = self.hc_pre(...)                # 4 → 1
hidden_states = self.input_layernorm(hidden_states)
hidden_states = self.self_attn(hidden_states)               # 子层只看得到 1 条流
hidden_states = self.hc_post(hidden_states, residual, post, comb)   # 1 → 4

residual = hidden_states.clone()
hidden_states, post, comb = self.hc_pre(...)                # 4 → 1
hidden_states, hidden_states_fp32 = self.rms_norm_cast(hidden_states)
hidden_states = self.mlp(hidden_states, hidden_states_fp32=hidden_states_fp32)
hidden_states = self.hc_post(hidden_states, residual, post, comb)   # 1 → 4
```

三点值得记：

- **Attention 与 MoE 始终只看到 1 条 $D$ 维流**，mHC 的额外开销集中在层边界——子层矩阵乘的形状与不加 mHC 时完全一致。
- 归一化也只作用在这条单流上：Attention 前是 `input_layernorm`，FFN 前是 `rms_norm_cast`（一次产出 bf16 与 fp32 两份，fp32 那份供 MoE 路由使用）。
- 每层要存两次「压缩前」的 4 条流（`residual`）：`hc_post` 的深度混合必须用原始 4 条流，不能拿 `hc_pre` 的输出反推，所以两次 `clone()` 省不掉。

### 4.2 hc\_pre

#### 4.2.1 概述

##### 4.2.1.1 算子定位

`hc_pre` 在工程中的入口是 `torch.ops._C_ascend.npu_hc_pre_v2`：把 4 条残差流压成 1 条给分支用（`pre`），同时把分支出口要用的 `post` 和残差流混合要用的 `comb` 一并算出来。每个 DecoderLayer 调两次（Attention 前、FFN 前）；Python 层 4 个张量进、3 个张量出，接口与调用链见 4.2.1.3。

##### 4.2.1.2 代码地图

先看代码分布：本章涉及的实现都在下面几个文件（A2/A3 路径），后文按这张索引展开。

```text
csrc/moe/hc_pre/
├── op_host/                        # host 侧：原型 + tiling
│   ├── hc_pre_def.cpp              # 原型：5 入 4 出 + 4 个 attr（多出的 `pre_mix` 入 / `pre` 出不回传）
│   ├── hc_pre_proto.cpp            # 空文件（原型全在 def.cpp）
│   ├── hc_pre_tiling.h             # HcPreTilingData 字段 + HcPreTiling 类声明
│   └── hc_pre_tiling.cpp           # tiling：TilingForHcPre → DoOpTiling 七步 → PostTiling
└── op_kernel/                      # device 侧：入口 + 三块实现
    ├── hc_pre.cpp                  # 入口：MIX_AIC_1_2，按 TilingKey 分派 Part1 / Part2
    ├── hc_pre_m_k_split_core.h     # 4.2.2 / 4.2.3 主体：Part 1 的 M/K 网格 + Part 2 的归并
    ├── hc_pre_cube_compute.h       # 4.2.2 的 cube 段：ComputeDecode / MmadA2 / MmadAB / Fixp
    └── hc_pre_base.h               # 4.2.2 / 4.2.3 的 vector 原语：ProcessPre/Post、Sinkhorn、Brcb/Reduce
```

另有 `op_host/hc_pre_tiling_arch35.h` 与 6 个 `*_arch35.h` 是 ASCEND950（arch35）的实现。

##### 4.2.1.3 接口与调用链

先看接口：

| 张量         | 方向 | 形状             | dtype | 角色                                      |
| ---------- | -- | -------------- | ----- | --------------------------------------- |
| `x`        | 入  | `(T, 4, 7168)` | bf16  | 4 条残差流                                  |
| `hc_fn`    | 入  | `(24, 28672)`  | fp32  | 门控投影权重（pre / post / comb 三块 4 + 4 + 16） |
| `hc_scale` | 入  | `(3,)`         | fp32  | pre / post / comb 三个温度                  |
| `hc_base`  | 入  | `(24,)`        | fp32  | 与 `hc_fn` 三段对应的偏置                       |
| `y`        | 出  | `(T, 7168)`    | bf16  | 4 条流压成 1 条                              |
| `post`     | 出  | `(T, 4)`       | fp32  | 写回 4 条流的门控                              |
| `comb`     | 出  | `(T, 4, 4)`    | fp32  | Sinkhorn 后的双随机组合矩阵                      |

`24 = 4 + 4 + 16`：前 4 行给 `pre`（读取门控，供 Part 2 算 `y`；Python 层不返回），中间 4 行给 `post`，后 16 行是 `comb` 的 $4 \times 4$ 摊平；`hc_scale` 的 3 个缩放因子、`hc_base` 的 3 段偏置与这三块一一对应。输入侧 `T` 是矩阵乘的 M 维，`4 × 7168 = 28672` 就是矩阵乘的 K 维。

```python
y, post, comb = torch.ops._C_ascend.npu_hc_pre_v2(...)
```

上半段 tiling 在 host 同步算完，下半段 kernel 在 device 异步执行。整条链从 Python 调用一直走到 kernel 的两个 Part：

```text
model.py:L805 / L820                                   # 层内两次：Attention 前、FFN 前
└─ self.hc_pre(x, hc_fn, hc_scale, hc_base)            model.py:L783   # Python 封装，只透传 4 张量 + 4 常量
   └─ torch.ops._C_ascend.npu_hc_pre_v2(...)            model.py:L784   # schema L3536 / impl L3543
      │  # 绑 torch::kPrivateUse1：dispatcher 按 NPU 后端派发到下面的 C++ 函数
      └─ npu_hc_pre_v2_npu(...)                        torch_binding.cpp:L1645
         ├─ check_hc_pre_shape_and_dtype(...)          torch_binding.cpp:L1582
         │    hc_mult=4；x 流维=4；hc_fn=(24, 4·7168)；x bf16，其余三个 fp32
         └─ run_hc_pre_fusion(...)                     torch_binding.cpp:L1629   # 建 4 个输出，无 D2H
            ├─ construct_hc_pre_output_tensor      → y / post / comb_frag
            ├─ construct_hc_pre_pre_output_tensor  → pre
            └─ EXEC_NPU_CMD(aclnnHcPre, ...)           torch_binding.cpp:L1639   # 宏展开 op_api_common.h:L705-L771
               ├─ ① aclnnHcPreGetWorkspaceSize（host 同步）   op_api_common.h:L707
               │  │  转 aclTensor → 回调 tiling → 申请 workspace → 产出 executor
               │  └─ TilingForHcPre → HcPreTiling::DoOpTiling   hc_pre_tiling.cpp:L725 / L657
               │       1) 入口分流：ASCEND950 → HcPreTilingRegbase，A2/A3 → DoOpTiling（本例）
               │       2) GetPlatformInfo L68：拿到 24 AIC / 48 AIV 与 UB，后面所有除法都基于它
               │       3) GetShapeAttrsInfoInner L108：bs=2048、d=7168、hcMix=24；GetAttr L89 取 hc_mult=4、iters=20、eps=1e-6
               │       4) CalcOpTiling L611：k=28672；mDimNum=8、kDimNum=3、singleCoreM=256、splitKSize=9728（K2 尾 9216）
               │          再定 mL1Size=256、kL1Size=128、cvLoopKSize=1024、stage1MFactor=15
               │       5) CalcMKSplitCoreMembasePart2Tiling L207：bs>32 → key 0；p=37（1…47 枚举取最均衡）
               │          dFactor=3584、dLoop=2；pre/post 4 行一块、Sinkhorn 64 行一块
               │       6) GetWorkspaceSize L682：ws1=24×2×256×1024×4B、ws2=3×2048×128×4B、ws3=3×2048×16×4B（+16MB 预留）
               │       7) PostTiling L702：写 key、blockDim=24、schedule mode=1、workspace 与 HcPreTilingData
               └─ ② aclnnHcPre（device 异步，只入队）     op_api_common.h:L747
                  └─ hc_pre kernel                     hc_pre.cpp:L34
                     ├─ key 0：bs > 32，MPMD（host 侧 SetScheduleMode(1)）→ 24 AIC / 48 AIV
                     │  ├─ HcPreMembaseKSplitCorePart1<T>（Part 1）：AIV bf16→fp32→ws1；AIC x·Wᵀ、x·xᵀ → ws2/ws3
                     │  └─ HcPreMembaseKSplitCorePart2<T,false>（Part 2）：3 段求和 → r / pre / post / comb / y
                     ├─ key 1：bs ≤ 32，SPMD；Part 1 同上，Part 2 换单组核
                     │  └─ HcPreMembaseKSplitCorePart2<T,true>（Part 2）：ProcessOriginal
                     └─ key 2：preMix（V4 不走）
```

总览图：

![hc\_pre 调用链总览：Python → torch → C++ → aclnn ① tiling → ② kernel](images/hc_pre_kernel_overview.svg)

##### 4.2.1.4 分工与核间切分

落到硬件上，NPU 2201（A2 / A3）的 Cube 与 Vector 是两类独立单元：

![NPU 2201（A2 / A3）架构：Cube 与 Vector 各自独立](images/npu_2201_arch.png)

该算子的 kernel 里，Part 1 由 AIC + AIV 协同完成，Part 2 只跑在 AIV 上；两类核的活不同，分工如下：

|    | Cube（AIC）                                | Vector（AIV）                                      |
| -- | ---------------------------------------- | ------------------------------------------------ |
| 计算 | 矩阵乘 `Mmad`：`x·Wᵀ`、`x·xᵀ`                 | 逐元素/归约：cast、`r`、σ、softmax、Sinkhorn、`Σ pre_j x_j` |
| 并行 | 切 M×K，K 段各出部分和                           | 切行，Part 2 每行 K 完整                                |
| 存储 | L1 512 KB、L0A 64 KB、L0B 64 KB、L0C 128 KB | UB 192 KB                                        |
| 精度 | `x·xᵀ` 全 fp32，`x·Wᵀ` HF32                | fp32 计算，`y` 写回 bf16                              |
| 交接 | 读 ws1；写 ws2 / ws3                        | 写 ws1；读 ws2 / ws3                                |

**为什么这么分。** AIC 的指令集只有 `Mmad` / `Fixpipe` / `LoadData` 和 DMA，做不了逐元素与类型转换（cast 具体是 AIV 的 `vcvt`）；AIV 反过来没有矩阵乘单元。于是 28672 维的乘加压到 cube 上，一路累加成 24 列部分和；cast、`r`、σ、softmax、Sinkhorn 这些留在 vector 上。两边私有存储互不可见（L1 / L0 与 UB），所有交接只能过 GM 上的三块 ws：Part 1 里 AIV 写 ws1、AIC 读 ws1，AIC 算完写 ws2 / ws3；Part 2 全在 AIV 上，直接读 ws2 / ws3 收尾。既然转好的 fp32 只能走 GM，Part 1 顺势给 ws1 开两个槽，把这段必经的等待摊成重叠（见 4.2.2 的「同步」），代价是 GM 上多一份 fp32 的 `x`。

**核间切分汇总。** 整条链只起一次 launch（`MIX_AIC_1_2`，24 AIC + 48 AIV），三段的切法如下，后文按同一顺序展开：

| 阶段              | 切什么                                                     | 切给谁                                                                     | 粒度                                                                                                                                             | 结果                                                                                                                                                     |
| --------------- | ------------------------------------------------------- | ----------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Part 1 · vector | 每拍 `x` 的 1024 列（`cvLoopKSize`），按行对半分                    | 48 AIV，1:2 配到 24 AIC；每个 AIC 的两个 AIV 各领 128 行                            | `mVectorLength = (realMSize + 1) / 2 = 128`；`blockIdx / 2` 定 AIC、奇偶定前半 / 后半；每拍 128 行 × 1024 列                                                  | x 由 bf16 cast 成 fp32，写进 ws1 `(256, 1024)` 同一槽的两个行段（双槽轮换）                                                                                               |
| Part 1 · cube   | 矩阵乘 `(M, K, N) = (2048, 28672, 24)` 的 M、K；hc\_fn 只随 K 切 | 24 AIC，`8 × 3` 网格（8 个 M 块 × 3 个 K 段）                                    | `mDimNum = min(24, ceil(2048 / 256)) = 8`、`singleCoreM = 256`；`kDimNum = 24 / 8 = 3`、`splitKSize = RoundUp(28672 / 3, 256) = 9728`（K2 尾段 9216） | 每核读 x `(256, 9728)`、hc\_fn `(24, 9728)`；两个乘都按 K 段存 3 份部分和：`x·hc_fnᵀ` 的 24 列 → ws2 `[3][2048][128]`（行距 128，前 24 列有效）、`x·xᵀ` 的 Σx² → ws3 `[3][2048][16]` |
| Part 2 · vector | token 行，不切 K（K 已由 Part 1 分 3 段）                         | 48 AIV 按行切：key 0 为 37（pre/post）+ 11（Sinkhorn），key 1 为 48 个各领一段，key 2 不走 | key 0：`ceil(2048 / 37) = 56` 行 / 核（末核 32）、`ceil(2048 / 11) = 187` 行 / 核（末核 178）；核内批 4 行 / 64 行                                                 | `pre (rows,4)`、`post (rows,4)`、`y (rows,7168)`、`combFrag (rows,16)`（每 token 一个 4×4）                                                                    |

**Part 1 · vector：两个 AIV 分一个 AIC 的 256 行。** 48 个 AIV 按 1:2 配到 24 个 AIC（`MIX_AIC_1_2`）：每个 AIC 领一段 M×K，它的两个 AIV 把这 256 行对半分——`mVectorLength = (realMSize + 1) / 2 = 128`，AIV0 管 rows 0–127、AIV1 管 rows 128–255（`blockIdx / 2` 对到 AIC，奇偶决定前半还是后半）。每拍 1024 列，两个 AIV 各把 128 行 bf16 cast 成 fp32、写进同一个 ws1 槽里属于自己的行段，一对合起来正好是一拍的 `(256, 1024)`。

![x 怎么分给 48 个 AIV：2048 行 → 8 个 M 块 × 256 行 → 各对半 128 行 → 再乘 3 个 K 段 = 48 个 AIV](images/hc_pre_tiling_pairing.svg)

图读三层：2048 行先按 256 行切 8 块；每块再对半分给两个 AIV（各 128 行）；同一段 128 行在 3 个 K 段上各有一个 AIV，所以 8 × 2 × 3 = 48，每个 AIV 负责 128 行 × 一个 K 段。

**Part 1 · cube：8 × 3 网格切 M 和 K。** 把输入看成一个矩阵乘 `(M, K, N) = (2048, 28672, 24)`，24 个 AIC 铺成 `8 × 3` 的 `mDimNum × kDimNum` 网格：M 切 8 块、K 切 3 段，8 × 3 正好铺满 24 核。两条轴的公式：**M 轴** `mDimNum = min(24, ceil(2048 / 256)) = 8`、`singleCoreM = RoundUp(2048 / 8, 16) = 256`；**K 轴** `kDimNum = 24 / 8 = 3`、`splitKSize = RoundUp(28672 / 3, 256) = 9728`，K2 是尾段、被 28672 截到 9216。x 两轴都切；hc\_fn 只跟着 K 切、24 行全保留（0–3 → `pre`，4–7 → `post`，8–23 → `comb`），`hc_base` 按同样的 4/4/16 分。K 切开后，两个乘的结果都只是自己这段 K 的**部分和**，且各存 3 份：`x·hc_fnᵀ` 的 24 列落 ws2 `[3][2048][128]`（每个 K 段一份），`x·xᵀ` 的 Σx² 落 ws3 `[3][2048][16]`；最后由 Part 2 的 AIV 跨段相加。

cube 每拍同时算两个矩阵乘，共用同一份 x 装载：**① x · xᵀ** 只算对角块，得到每行的 Σx²；**② x · hc\_fnᵀ** 得到 24 列部分和。两者的切分都落在同一个 `8 × 3` 网格上：

![两个矩阵乘的切分：上 x · xᵀ 只算对角块，下 x · hc\_fnᵀ 按 8 × 3 分块；块内编号是负责计算的 AIC](images/hc_pre_tiling_cube.svg)

两张图正交：vector 图切 M 的行（2048 行 → 48 份 128 行），cube 图切 M×K（8 × 3 = 24 块）；同一块 256 行再对半分，就是负责它的两个 AIV。

**Part 2 · vector：按行切，37 + 11。** Part 2 不用 cube：48 个 AIV 只按 token 行切，K 维不再分。先按 TilingKey 选跑法，再定两组核各领多少行。

**三种跑法。** 条件是 `bs`（本文 `bs = T`），tiling 据此写 key，kernel 用 `TILING_KEY_IS` 选实现：

| TilingKey | 条件                     | 执行方案                                                                                                             | 调度                                      |
| --------- | ---------------------- | ---------------------------------------------------------------------------------------------------------------- | --------------------------------------- |
| key 0     | `bs > 32`（本文 T = 2048） | MPMD 两组核：pre/post 组跑 `ProcessPrePost`，Sinkhorn 组跑 `ProcessSinkhorn`；`p = 37` 给 pre/post、`48 − p = 11` 给 Sinkhorn | `SetScheduleMode(1)`（batch mode），两组独立调度 |
| key 1     | `bs ≤ 32`              | SPMD：48 个 AIV 都跑 `ProcessOriginal`，只是行不同                                                                         | 默认 0                                    |
| key 2     | 有 `pre_mix`（V4 不走）     | 走 `CalcPremixPart2Tiling` 的切法                                                                                    | —                                       |

**本文：key 0 的 MPMD 两组核。** 48 个 AIV 分给两段不同的代码（P = Program）：37 个跑 `ProcessPrePost`（出 `pre` / `post` / `y`），11 个跑 `ProcessSinkhorn`（出 `comb`）。host 侧 `SetScheduleMode(1)`（batch mode）让两组各自调度、互不等待。

**37 : 11 怎么定。** 两组的活不一样重，不能对半分：pre/post 每行要把 7168 维扫一遍（算 `y`），Sinkhorn 每行只做 4×4 的几轮归一。tiling 用两个系数估每行工分——pre/post `PRE_POST_ROW_WORK_SCALE(3) × d`（3 × 7168 = 21504），Sinkhorn `SINKHORN_ROW_WORK_SCALE(64) × hcMult × (iters + 4)`（64 × 4 × 24 = 6144）。

**这个比例与 T 无关，只由模型配置决定**（`d`、`hc_mult`、`iters`）。让两组用时相等，就是「按工分反比分配核数」：

$$
p \approx \frac{48 \times 21504}{21504 + 6144} = \frac{48 \times 3d}{3d + 64 \cdot hcMult \cdot (iters+4)} \approx 37.3
$$

T 只决定每核分到多少行（T = 2048 时是 56 / 187），不改变这个配比；模型参数一变（如 `d` 或 `iters` 不同），均衡点才会移动。

`CalcVectorCoreNum` 仍从 1 枚举到 47，逐种算「最慢那组用时」= `ceil(bs / 核数) × 每行工分`，取最小（用时相同时取两组更均衡的）。枚举只为处理 `ceil` 取整，结果与上面的解析值一致。T = 2048 时 **p = 37**：

| 分法          | pre/post 每核               | Sinkhorn 每核                | 最慢组用时        |
| ----------- | ------------------------- | -------------------------- | ------------ |
| **37 / 11** | 56 行 → 56 × 21504 ≈ 1.20M | 187 行 → 187 × 6144 ≈ 1.15M | **1.20M**    |
| 24 / 24     | 86 行 → 86 × 21504 ≈ 1.85M | 86 行 → 86 × 6144 ≈ 0.53M   | 1.85M（慢 54%） |

**两组的行切分。** 编号连续、按行均分，末核收尾：

- **pre/post 组**（`blockIdx 0…36`）：每核 `ceil(2048 / 37) = 56` 行，末核 `2048 − 36 × 56 = 32` 行；核内按 4 行一批搬入 UB。输出 `pre (rows, 4)`、`post (rows, 4)`、`y (rows, 7168)`。
- **Sinkhorn 组**（`blockIdx 37…47`）：每核 `ceil(2048 / 11) = 187` 行，末核 `2048 − 10 × 187 = 178` 行；核内按 64 行一批。输出 `combFrag (rows, 16)`，即每 token 一个 4×4。

![Part 2 核间切分：48 个 AIV 分成 A 组 37（pre / post / y）与 B 组 11（comb），条带宽度按每核行数](images/hc_pre_part2_core_split.svg)

#### 4.2.2 Part 1

**Part 1 干两件事：把 `x` 转成 fp32，再做两个矩阵乘。** 一次 launch 里，24 个 AIC 各配 2 个 AIV（`MIX_AIC_1_2`），一对核（2 AIV + 1 AIC）负责一块 `x (256, 9728)` 与对应的 `hc_fn (24, 9728)`。整段视角下两个角色各做什么：

| 角色                  | 分到的一块（怎么切）                                                    | 整段要做的事                                                                                                       | 输出与去向                                                                                    |
| ------------------- | ------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------- |
| AIV × 2（配对到同一个 AIC） | `x (256, 9728)` 按行对半，各 128 行；核内 15 行一批                        | 逐拍 cast：K 按 1024 切拍（K0 / K1 各 10 拍，K2 为 9 拍），每拍把 1024 列 bf16 转成 fp32 写进 ws1 槽，写完发一次 flag；末拍后收回计数             | ws1 槽的上 / 下半，fp32，供 AIC 读                                                                |
| AIC × 1             | `x (256, 9728)`、`hc_fn (24, 9728)`；K 三级：1024 拍 → 128 块 → 32 步 | 每拍读一槽、算完还槽：`MmadA2`（按 16 行分块算 16×16 Gram，取对角得 `Σx²`）+ `MmadAB`（出 24 列 mixes 部分和）；部分和在 L0C 跨拍累加，末段 K 才 `Fixp` | ws2 = 24 列 mixes 部分和（供 Part 2 出 `pre` / `post` / `comb`）；ws3 = `Σx²` 部分和（供 Part 2 算 `r`） |

两侧按拍通过 ws1 交接，结果以部分和落 ws2 / ws3。

##### 4.2.2.1 分拍、双槽与同步

一对核把整段计算拆成一拍一拍地跑：AIV 交一拍，AIC 接一拍。要让这条接力既正确又快，得解决三件事——**分拍**定节奏、**双槽**提吞吐、**同步**保正确。

**分拍：一拍 1024 列。** 一拍 = 1024 列（`cvLoopKSize`），既是 K 的切分单位，也是 AIV 与 AIC 的同步单位：每拍发一次 flag。x `(256, 9728)` 的 K 在列方向，横向数 10 拍；hc\_fnᵀ `(9728, 24)` 的 K 在行方向，纵向数 10 段，第 i 段与第 i 拍是同一批 K，按拍号配对。9728 不是 1024 的整数倍（`9728 = 9 × 1024 + 512`），所以 K0 / K1 的末拍只有 512 列；K2 的 9216 正好 9 拍，没有尾拍。

![按拍切分：x 横向 10 拍，hc\_fnᵀ 纵向 10 段](images/hc_pre_beat_split.svg)

core0上10拍流水：
![alt text](images/image-2.png)

**按拍交接：在 ws1 上。** 拍切好后，每一拍的交接只有一处，就是 ws1：AIV 写完，AIC 才能读；AIC 读完，AIV 才能覆写。一拍里数据各自从哪来、到哪去：

| 数据     | 内存           | 形态                         | 谁写 → 谁读       |
| ------ | ------------ | -------------------------- | ------------- |
| x      | GM（HBM）      | bf16，`(256, 1024)` / 拍     | AIV 读         |
| ws1    | GM workspace | fp32，`(256, 1024)` / 拍，双缓冲 | AIV 写 → AIC 读 |
| hc\_fn | GM（HBM）      | fp32，`(24, 1024)` / 拍      | AIC 读         |

**双槽：把串行变流水。** 严格轮流是串行的：AIC 读第 `i` 拍时，AIV 只能等。ws1 配上两个槽后，「AIV 写第 `i+1` 拍」与「AIC 读第 `i` 拍」重叠，一轮拆成两条轨道。设两边拍长为 `a`、`b`：串行需 `N × (a + b)`，双槽约 `a + b + (N − 1) × max(a, b)`，上限由较慢的一侧决定。

![双槽流水：AIC 读第 i 拍时，AIV 已在写第 i+1 拍](images/hc_pre_ws1_pipeline.svg)

**同步：双槽带来的新问题。** 读写一重叠，AIV 就可能正要写某个槽，而 AIC 还在读它。于是需要一对约定：AIV 写好的槽，AIC 何时能读；AIC 读完的槽，AIV 何时能再写。落到代码里是一对方向相反的计数器：

```cpp
static constexpr uint64_t SYNC_AIV_TO_AIC_FLAG = 8;   // AIV 发 → AIC 收：这一拍写好了
static constexpr uint64_t SYNC_AIC_TO_AIV_FLAG = 9;   // AIC 发 → AIV 收：这个槽用完了
```

两个计数器只管方向、不管槽；读写哪个槽由拍号决定——两边都用同一个 `cvLoopIdx % 2` 算槽号，AIV 按 0→1→0→1 写，AIC 按同一顺序读，因此计数对上时槽自然对上。各自挂在哪条流水、在哪一步等，见下表：

| flag        | 谁 Set（挂哪条流水）                                 | 谁 Wait（在哪一步）            | 语义                   | 计数器别名      |
| ----------- | -------------------------------------------- | ----------------------- | -------------------- | ---------- |
| 8 `AIV→AIC` | AIV，`PIPE_MTE3`（写 ws1 的 DMA 在这条流水上）          | AIC，进 `ComputeDecode` 前 | 这一拍的 fp32 已落 ws1，可以读 | full：可读拍数  |
| 9 `AIC→AIV` | AIC，`PIPE_FIX`（消费链 `MTE2→MTE1→Cube→FIX` 的末端） | AIV，覆盖写某个槽前             | 该槽已读完，可以再写           | empty：可写槽数 |

1. **`<PIPE>` 决定"何时算发出"。** 挂在真正完成那件事的流水上：写出去挂 `MTE3`，算完落盘挂 `FIX`。
2. **`SYNC_MODE2` 是计数模式。** `Set` 即 +1，`Wait` 等到计数 > 0 再 −1。

**时序图：把上面几条落到时间轴上。**

```mermaid
sequenceDiagram
    autonumber
    participant AIV as AIV × 2（Vector）
    participant WS as ws1（双槽）
    participant AIC as AIC（Cube）
    AIC->>AIV: Set(9) ×2：两个槽都空
    loop 每一拍（cvLoopKSize = 1024 列）
        AIV->>AIV: Wait(9) → CopyIn bf16 → CastTwoDim
        AIV->>WS: CopyOut 到槽 i % 2
        AIV->>AIC: Set(8)：这一拍写好
        AIC->>AIC: Wait(8) → Nd2Nz 取进 L1
        AIC->>AIC: MmadA2（x·xᵀ）+ MmadAB（x·Wᵀ）
        AIC->>AIV: Set(9)：这个槽读完了
    end
    AIC->>AIC: 最后一段 K：Fixp → ws2 / ws3
    AIV->>AIV: 收尾 Wait(9) ×2：把账收平
    Note over AIV,AIC: SyncAll 全核同步，交给 Part 2
```

**状态验证：第 0–8 步。** 时序图里每一次 `Set` / `Wait`，下面都记成一行账：先灌满、再流水、最后清账。

| 步 | 谁   | 动作                         | empty（9） | full（8） | 槽0 | 槽1 |
| - | --- | -------------------------- | -------- | ------- | -- | -- |
| 0 | —   | 硬件复位                       | 0        | 0       | 空  | 空  |
| 1 | AIC | `Set(9)` ×2                | **2**    | 0       | 空  | 空  |
| 2 | AIV | `Wait(9)` → 写槽0 → `Set(8)` | 1        | **1**   | 满  | 空  |
| 3 | AIV | `Wait(9)` → 写槽1 → `Set(8)` | **0**    | **2**   | 满  | 满  |
| 4 | AIC | `Wait(8)` → 读槽0 → `Set(9)` | 1        | 1       | 空  | 满  |
| 5 | AIV | `Wait(9)` → 写槽0 → `Set(8)` | 0        | 2       | 满  | 满  |
| 6 | AIC | `Wait(8)` → 读槽1 → `Set(9)` | 1        | 1       | 满  | 空  |
| 7 | AIC | `Wait(8)` → 读槽0 → `Set(9)` | **2**    | 0       | 空  | 空  |
| 8 | AIV | `Wait(9)` ×2               | **0**    | **0**   | 空  | 空  |

节奏、交接与同步至此讲完。这一拍里两侧各自怎么算，见下面两节：4.2.2.2 AIV、4.2.2.3 AIC。

##### 4.2.2.2 AIV：cast → ws1

**一拍的分工：256 × 1024 的 cast，两个 AIV 按行对半。** 一拍要转的是整块 `x (256, 1024)`：把 GM 里的 bf16 变成 ws1 里的 fp32。两个 AIV 各领一半行（各 128 行 × 1024 列），核内再按 `stage1MFactor = 15` 行一批送进 UB，cast 完随即写回 ws1 槽中属于自己的行段。

![一拍的数据通路：两个 AIV 各转半块，写进同一个 ws1 槽](images/hc_pre_aiv_cast_path.svg)

**代码里这一拍只走一遍 AIV 分支**（[L152-L184](../../../../csrc/moe/hc_pre/op_kernel/hc_pre_m_k_split_core.h#L152-L184)）：

```text
ProcessMChunk()                                 L100     一拍 = 1024 列 K：AIV 写 ws1、AIC 读 ws1
└─ else（AIV 分支）                             L152     本核是 AIV：只做 cast + 搬运
   ├─ CrossCoreWaitFlag(SYNC_AIC_TO_AIV_FLAG)   L153     等 AIC 发 empty：槽空出来才敢写
   ├─ 行对半分：mVectorOffset / mVectorLength   L156-160 AIV0 取前 ceil(M/2) 行、AIV1 取剩下
   ├─ for i in [0, curUbLoops)                  L165     每批 15 行，批数 = ceil(128 / 15) = 9（末批 8 行）
   │   ├─ xQue.AllocTensor<T>()                 L167     取 1 个 bf16 槽（2 槽轮换，满了阻塞）
   │   ├─ CopyIn(…)                             L168     GM → UB：一批（≤15 行 × ≤1024 列，MTE2）
   │   ├─ xQue.EnQue / DeQue                    L170-171 挂牌“可读” → 取回，中途等 DMA 完成
   │   ├─ mmInQue.AllocTensor<float>()          L172     取 1 个 fp32 槽（每槽 60 KB）
   │   ├─ CastTwoDim(…)                         L173     本批元素原地 bf16 → fp32（V）
   │   ├─ xQue.FreeTensor(…)                    L174     bf16 用完即还，下一批 DMA 立刻能起
   │   ├─ mmInQue.EnQue / DeQue                 L175-176 挂牌“可读” → 取回，中途等 V 转完
   │   ├─ CopyOut(…)                            L179     写 ws1 槽 `cvLoopIdx_ % 2`，行号 i×stage1MFactor + 本半起点（MTE3）
   │   └─ mmInQue.FreeTensor(…)                 L180     fp32 已落 GM，槽归还
   └─ CrossCoreSetFlag<SYNC_MODE2, PIPE_MTE3>   L183     9 批全写完才 Set(8)，AIC 才读整槽
```

（`MTE2` = GM→UB 搬运，`V` = 向量计算，`MTE3` = UB→GM 搬运；`L###` 是 `hc_pre_m_k_split_core.h` 里的行号）

UB 标称 192 KB，但 tiling 从 `GetCoreMemSize(CoreMemType::UB)` 拿到的是191.75 KB。UB 装不下一个 AIV 的 128 行，只能切批；而一行（1024 列）要占 `(2 B + 4 B) × 2 buffer × 1024 = 12 KB`——输入 bf16、输出 fp32 各一份，还各配双缓冲。`191.75 ÷ 12 = 15.98`，向下取整得 **15**，所以 `stage1MFactor = 15`（[hc\_pre\_tiling.cpp:L650-L652](../../../../csrc/moe/hc_pre/op_host/hc_pre_tiling.cpp#L650-L652)）,实际使用的UB为 180 KB。128 行分 `curUbLoops = ceil(128 / 15) = 9` 批（8×15 + 8）走完。每个 AIV 的 UB 分配如下：

```text
┌──────────────────────────┬───────────────────────────┐
│ xQue（bf16 输入）        │ mmInQue（fp32 输出）      │
│ 2 槽 × (15, 1024) bf16   │ 2 槽 × (15, 1024) fp32    │
│ 每槽 30 KB，小计 60 KB   │ 每槽 60 KB，小计 120 KB   │
└──────────────────────────┴───────────────────────────┘
```

按批循环，一次循环体向三个单元各下发一条指令：

**① CopyIn：按 GM 行距 `k` 只取自己那段 K。** 这里的 `k` 是 GM 的行距（相邻两行跨过的元素数，即完整的 `hcMult·d`），不是本拍的 K 长度。源地址 = 第 i 批首行 × `k` + 本核 K 起点，即 `(mVectorOffset + i*stage1MFactor)*k + kGmBaseOffset`；一次搬 `curUbMFactor × realKGmSize` 个元素，行间空洞 `k − realKGmSize`。

**② CastTwoDim：bf16 → fp32。** `realKGmSize` 对齐时一条 `Cast` 覆盖整个 tile，否则退化成逐行；走 `CAST_NONE`，只补位宽、不改数值。

**③ CopyOut：写进 ws1 的槽，行距固定 1024。** 偏移分两段：`cvLoopIdx_ % 2 × xCastFp32BufSize_` 选槽，`(i*stage1MFactor + mVectorOffset − mGmOffset) × cvLoopKSize` 选行。`cvLoopKSize − realKGmSize` 的空洞跳过右侧空列，槽里因此始终是 1024 宽的行。

**三条流水让三件事重叠执行。** 指令由标量单元发出：`CopyIn` 进 MTE2 队列、`CastTwoDim` 进 V 队列、`CopyOut` 进 MTE3 队列，三个单元各按队列顺序执行、互不阻塞。但「搬完才能转、转完才能写」仍要保证，靠流水之间的一对同步指令：`EnQue` 向**生产者队列**插 `SetFlag`，`DeQue` 向**消费者队列**插 `WaitFlag`。语义如下：

| 指令         | 插到哪   | 执行条件                  | 对标志位               |
| ---------- | ----- | --------------------- | ------------------ |
| `SetFlag`  | 生产者队列 | 本队列里它前面的读写全部完成        | 置 **1**            |
| `WaitFlag` | 消费者队列 | 执行到它时若为 0，本队列后续指令一直阻塞 | 读到 1 后清 **0**，继续执行 |

![三条指令队列的执行序列与流水错位：S/W 是 EnQue/DeQue 插入的同步指令](images/hc_pre_aiv_mte_pipeline.svg)

图中三行对应三个队列，行内从左到右按执行顺序。彩色块是干活的指令，菱形 `S` / `W` 是 `EnQue/DeQue` 插入的 `SetFlag` / `WaitFlag`，虚线把同一组 S、W 配成一对；椭圆是两块 UB 队列的槽，细线表示数据从哪个槽进、写到哪个槽。V 比 MTE2 晚一格、MTE3 又比 V 晚一格——这就是“错开一拍”。至此一拍的数据已落到 ws1，下一节由 AIC 从同一个槽里取走。

实际采集流水如图：

![alt text](images/image-7.png)

##### 4.2.2.3 AIC：两个 Mmad

**一拍：两个 Mmad 出两份部分和。** 一个 AIC 对同一段 K 做两次乘：`MmadA2` 得 `Σx²`，`MmadAB` 得 24 列 mixs部分和。两份结果在 L0C 里跨拍累加，到本核 K 段末尾才 `Fixp`，按核写入 ws2 `[3][2048][128]` 与 ws3 `[3][2048][16]` 的对应位置。

**这一拍的函数调用链**（AIC 分支，[L114-L151](../../../../csrc/moe/hc_pre/op_kernel/hc_pre_m_k_split_core.h#L114-L151)）：

```text
ProcessMChunk()                                    L100      一拍 = 1024 列 K
└─ for（kGmBaseOffset += cvLoopKSize）             L107      拍循环：10 拍（尾拍 512；K2 段 9 拍）
   └─ if（AIC 分支）                               L114      本核是 AIC：只做矩阵乘
      ├─ 填 MmParams                               L115-128  本拍行数/列数/偏移，isFirstK / isLastK
      ├─ WaitBL1Mte1ToMte2Flag()                   L131      等 B1 的 L1 槽空出来
      ├─ CopyInB1(…)                               L132      整拍 B1 只搬 1 次：24×1024 → L1·B1 槽
      ├─ CrossCoreWaitFlag(8)                      L140      等 AIV 把这一拍 fp32 写进 ws1
      ├─ ComputeDecode(…)                          L141-147  一拍 1024 列 = 8 块 × 128 列
      │   ├─ WaitFlag(B_MTE2_MTE1)                 L364      只等一次 B1 落地，8 块共用这份 B1
      │   ├─ CopyInA1(块 0)                        L368-372  序言：第 0 块 128 列 → L1·A1 槽
      │   ├─ while（kGmOffset < 1024）             L375-393  7 轮：搬第 i+1 块，同时算第 i 块
      │   │   ├─ CopyInA1(第 i+1 块)               L378      128 列 → 另一个 L1·A1 槽
      │   │   └─ ComputeL0Pairs(第 i 块)           L388      128 列切 4 片，每片 3 装载 + 2 Mmad
      │   │       └─ for（kL1Offset += 2×32）      L304      2 轮，每轮 2 片 = 共 4 片
      │   │           ├─ LoadAToL0A / LoadAToL0B   L309 / L312  片 i 进 L0A，同一片再进 L0B 槽 0
      │   │           ├─ MmadA2(…)                 L313      16 条 16×16×32 → L0C[0, 16 KB)
      │   │           ├─ LoadBToL0B(…)             L318      B1 同段 24×32 → L0B 槽 1
      │   │           ├─ SetHF32Mode(1) → MmadAB   L320      1 条 256×24×32 → L0C[16, 48 KB)
      │   │           └─ 片 i+1 重复一遍           L335-352
      │   ├─ ComputeL0Pairs(最后一块)              L409      尾块（不放进 while 里）
      │   └─ [isLastK] Fixp(…)                     L413      L0C → ws3（NZ）/ ws2（ND，行距 128）
      ├─ SetBL1Mte1ToMte2Flag()                    L148      B1 槽归还 MTE2（8 块都算完）
      └─ CrossCoreSetFlag<SYNC_MODE2, PIPE_FIX>(9)  L151     Set(9)：AIV 可写下一拍
```

**预取：把下一拍的开头藏在上一拍的收尾里。** 上面这条路径，每拍开头要连着等 B1 槽、等 AIV、再搬 A1 首块，三步都串在拍首。实现上在拍尾多走一步：`PreloadNextB1` 把下一拍的 B1 搬进另一个槽，`CopyInA1` 把下一拍首块搬进另一个 A1 槽（末拍除外）。于是下一拍开头条件已经满足，前三步直接跳过（靠 `b1Prefetched` / `a1Prefetched` 两个标志），等待和 DMA 都藏在上一拍的计算时间里。代价是槽的等待必须成对：预取分支里 `WaitBL1Mte1ToMte2Flag` 等的是 `(l1bLoopIdx_ + 1) % 2` 那个槽，收尾 `End()` 时再对两个槽各 `Wait` 一次，把账收平。

**数据怎么进 L1。** 2 个 AIV cast 完后，一拍的 fp32 `x (256, 1024)` 落在 ws1，`hc_fn (24, 9728)` 一直在 GM。AIC 的 MTE2 各取所需搬进 L1：`A1` 从 ws1 按 128 列切 8 块、逐块搬（每块 `256×128`）；`B1` 从 GM 一次取 `(24, 1024)` 的整拍。L1 共 512 KB，A1 / B1 各 256 KB、各 2 槽、每槽 128 KB：

```text
L1（512 KB）
┌──────────────────────────┬──────────────────────────┐
│ A1  256 KB               │ B1  256 KB               │
│ ┌──────────┬──────────┐  │ ┌──────────┬──────────┐  │
│ │ 槽0 128K │ 槽1 128K  │  │ │ 槽0 128K │ 槽1 128K │  │
│ │ 256×128  │ 256×128  │  │ │ 32×1024  │ 32×1024  │  │
│ └──────────┴──────────┘  │ └──────────┴──────────┘  │
└──────────────────────────┴──────────────────────────┘
  A1：对齐前就是 256×128（两个维度都是 16 的倍数，不用补）
  B1：真实数据只有 24 行，NZ 分形是 `16 × 16`，N 方向必须是 16 的倍数，存成 32 行
```

![alt text](./images/mte2_L1.png)

**数据怎么进 L0A / L0B。** L1上的A1分成4片，同一片搬入L0A和L0B槽0，B1取对应的32列搬入L0B槽1，L0B双槽非overlap用：

1. **`LoadAToL0A` → L0A 槽 `l0aLoopIdx_ % 2`。** 从 L1·A1 取这一片的 `256×32`，用 3D `LoadData` 直接搬进 L0A；两条 `Mmad` 共用这份 A。
2. **`LoadAToL0B` → L0B 槽 0。** 同一片再从 L1·A1 取一次，按 `m,k` 的 zz 布局（2D `LoadData`）搬进 L0B，作 `MmadA2` 的 B——Gram 的右操作数就是 x 自己，两路本来同源。
3. **`LoadBToL0B` → L0B 槽 1。** `MmadA2` 算完后，从 L1·B1 取同一段 32 列的 `24×32`（按 16 行补成 `32×32`）搬进 L0B，作 `MmadAB` 的 B。

L1上的A1分成4片搬入：
![alt text](images/mte1_L0A.png)

一片搬入中，LoadAToL0A是一个3D，LoadAToL0B是16个2D，LoadBToL0B是1个2D。
![alt text](images/image-3.png)



布局如下：

```text
L0A（64 KB，2 槽：装不同片）
┌────────────────────────┬────────────────────────┐
│ 槽0  32 KB             │ 槽1  32 KB             │
│ 256 × 32 fp32          │ 256 × 32 fp32          │
└────────────────────────┴────────────────────────┘

L0B（64 KB，2 槽：装同一片的两个来源）
┌────────────────────────┬────────────────────────┐
│ 槽0  32 KB             │ 槽1  32 KB             │
│ 256 × 32（A2 的 B）    │ 32 × 32（AB 的 B）     │
└────────────────────────┴────────────────────────┘
```

两次 `Mmad` 的分工是固定的：`MmadA2` 取 `L0A` + `L0B` 槽 0，`MmadAB` 取 `L0A` + `L0B` 槽 1；同样是 256 × 32，两条 Mmad 的切法不同：

| Mmad     | L0A 存放   | L0B 存放          | 一条指令取用                 | m×n×k                 | 输出（每条）               | 条数 |
| -------- | -------- | --------------- | ---------------------- | --------------------- | -------------------- | -- |
| `MmadA2` | `256×32` | `256×32`        | A `16×32` + B `16×32`  | $16\times16\times32$  | `16×16`              | 16 |
| `MmadAB` | `256×32` | `32×32`（24 行有效） | A `256×32` + B `24×32` | $256\times24\times32$ | `256×24`（存 `256×32`） | 1  |

MmadA2是16个MMAD，MmadAB是一个MMAD：

![alt text](images/image-8.png)

**MmadA2：分块对角，16 条。**

![MmadA2：Gram 分块对角，16 条](images/hc_pre_aic_mmad_a2.svg)

- **取数**：第 $i$ 条取 L0A 与 L0B 的第 $i$ 个 `16×32` 片，两边用同一偏移，所以 B 就是 x 自己。
- **指令**：`m = 16`、`n = 16`、`k = 32`，`i = 0…15`，共 16 条；第 $i$ 条结果累加到 L0C·A2 的第 $i$ 个 `16×16` 块（16 块 × 1 KB = 16 KB）。
- **为什么切**：完整 Gram 是 `256×256`（16×16 = 256 块），只需要对角线上的 16 块；cube 最小分形是 16×16，`m`/`n` 只能按 16 取整；$b\times b$ 块只有 $b$ 个对角值有用，16 的白算比例最低（93.75%）。若用 $m=256$ 一条打完，要么白算 16 倍，要么输出 256 KB 装不下 L0C。
- **结果**：对角线即 $\sum_j x_{i,j}^2$，Part 2 跨 3 段相加后 `×1/k → +eps → sqrt → 倒数` 得 $r$；投影用未归一化的 x，$r$ 后乘到 24 列，省掉 28672 维的逐元素缩放。全 fp32。

**MmadAB：1 条。**

![MmadAB：256×32 × 32×32（k×n，24 列有效），1 条](images/hc_pre_aic_mmad_ab.svg)

- **取数**：L0A 是整块 256 行（16 片叠起）；L0B 以 n×k 存成 `32×32`（前 24 行是 hc\_fn、后 8 行补零），计算时转置成 k×n。
- **指令**：`m = 256`、`n = 24`、`k = 32`，只发 1 条；输出 `256×32`（前 24 列有效），落 L0C·AB 偏移 16 KB。
- **为什么 1 条**：输出只有 24 列（24 KB），按 16 行切只会多 16 倍指令，没有收益。
- **精度**：开 HF32；24 列投影的 28672 个乘加项符号随机，截断误差正负相消（整体 \~3e-6），用吞吐换精度。

算完后两份结果在 L0C 里各占一个固定区段，跨拍累加，直到最后一拍完成累加。

```text
L0C（硬件 128 KB，本 kernel 只申请 64 KB 作累加区）
┌──────────┬──────────────────────┬──────────────┬──────────────────┐
│ A2 16 KB │ AB 32 KB             │ 空闲 16 KB   │ 未申请 64 KB     │
│ 256×16   │ 256×32（24列有效）   │ -            │ -                │
└──────────┴──────────────────────┴──────────────┴──────────────────┘
  A2 = Σx² 累加区，偏移 0；AB = mixes 累加区，偏移 16 KB（L0C_A2_BUF_OFFSET = 256×16），两块不重叠
```

所有拍算完后，L0C 里就是本核负责块的累加结果；两块都是 NZ，`Fixp` 写出时转格式并落到该 AIC 对应的 ws2 / ws3：

| 落点      | 写出格式               | 为什么                                                          |
| ------- | ------------------ | ------------------------------------------------------------ |
| ws3（A2） | 保持 **NZ**          | 下游只取 16×16 块的对角线，按相位 stride 取最省；且 $n=16$ 正好一个分形，NZ 与 ND 字节相同 |
| ws2（AB） | **NZ → ND**，行距 128 | 下游按行读 24 个连续值；$n=24$ 在 NZ 下被切成 16+8 两块还要补齐，转 ND 才连续          |

![一个核的整段 K：一直累加，最后一片才 Fixp](images/hc_pre_aic_k_accum.svg)

**链路 1：x（ws1 → L1·A1 → L0A / L0B 槽 0）**

- 输入：一拍 fp32 x `(256, 1024)`，在 ws1 的一个槽里。
- 入 L1：按 K 每 128 列一块，共 8 块；`CopyInA1` 逐块 Nd2Nz 写入 L1·A1，每块 `(256, 128)`、占 128 KB。256 与 128 都是 16 的倍数，不补零。
- 入 L0：每块再按 K 每 32 列切 4 片；`LoadAToL0A` 把 `(256, 32)` 搬进 L0A（两条 Mmad 共用），`LoadAToL0B` 把同一片复搬进 L0B 槽 0，作 `MmadA2` 的 B。

**链路 2：hc\_fn（GM → L1·B1 → L0B 槽 1）**

- 输入：GM 上 `(24, 9728)`，每拍取 1024 列，得 `(24, 1024)`。
- 入 L1：`CopyInB1` 一次 Nd2Nz 搬整拍；24 行按 16 对齐补到 32 行，存储 `(32, 1024)`、占 128 KB（真实 96 KB）。
- 入 L0：`LoadBToL0B` 按片取 `(24, 32)`，对齐后 `(32, 32)` 进 L0B 槽 1（真实 3 KB，按 16 对齐占 4 KB）。
- 节奏：这条链只跟着上一条链的拍 / 片推进，「能搬多少搬多少」——B1 的槽要等上一拍读完（`4+槽`），L0B 槽 1 要等 `MmadA2` 算完（id 6）。

**汇合**：L0A（A 片）+ L0B 槽 0（A 片）→ `MmadA2` ×16 → L0C·A2；L0A（同一片）+ L0B 槽 1（B1 片）→ `MmadAB` ×1 → L0C·AB。每个片重复一遍，`isLastK` 时 `Fixp` 落 ws2 / ws3。

![AIC 搬运链路总览：两条链路、四段握手与各缓冲占用](images/hc_pre_aic_transfer_summary.svg)

各缓冲占用（对齐前 → NZ 存储）：

| 缓冲      | 分配                      | 对齐前 → 存储（NZ）          | 实际占用            |
| ------- | ----------------------- | --------------------- | --------------- |
| L1·A1   | 2 × 128 KB = **256 KB** | `256×128` → `256×128` | 每槽 128 KB，用满    |
| L1·B1   | 2 × 128 KB = **256 KB** | `24×1024` → `32×1024` | 96 → 128 KB（补零） |
| L0A     | 2 × 32 KB = **64 KB**   | `256×32` → `256×32`   | 每槽 32 KB，用满     |
| L0B·槽 0 | 32 KB                   | `256×32` → `256×32`   | 32 KB，用满        |
| L0B·槽 1 | 32 KB                   | `24×32` → `32×32`     | 3 → 4 KB（16 对齐） |
| L0C·A2  | 64 KB（申请）               | `256×16` → `256×16`   | 16 KB           |
| L0C·AB  | 同上                      | `256×24` → `256×32`   | 32 KB（n 补齐）     |

合计：**L1 512 KB 用满 · L0A + L0B 128 KB 用满 · L0C 申请 64 KB、实用 48 KB**。

**同步全景：两种场景。**

- **跨核**：AIC 与两个 AIV 各有独立指令流，用 `CrossCoreSetFlag` / `CrossCoreWaitFlag` + `SYNC_MODE2` 按拍计数——flag 8 表示写满（AIV→AIC），flag 9 表示可覆写（AIC→AIV）。
- **核内**：生产、消费都在同一个 AIC 里，`SetFlag` / `WaitFlag` 插进各自的指令队列，按块、片两级推进——搬完的一方置位，要用的一方等待。
- **例外**：`L0C` 是单块累加器，不参与握手，靠 Cube 队列顺序保证。

核内的四段握手：

![四段握手 × 两拍：上行①②写满、下行③④还槽；拍 0 用 B1·槽0（id 4），拍 1 用 B1·槽1（id 5）](images/hc_pre_aic_handshake.svg)

| 段                      | 旗标                                          | id                  | `Set`（时机）                                       | `Wait`（条件） | 预置 |
| ---------------------- | ------------------------------------------- | ------------------- | ----------------------------------------------- | ---------- | -- |
| ① MTE2→MTE1：A1 / B1 写满 | `MM1_MTE2_MTE1_EVENT` / `B_MTE2_MTE1_EVENT` | `2+槽` / `4+槽`       | `CopyInA1` 写完一块；`CopyInB1` / `PreloadNextB1` 写完 | 读该块 / 该拍前  | 否  |
| ② MTE1→M：一片装载完成        | `MTE1_M_EVENT`                              | 2（A2）/ 3（AB）        | `MmadA2` / `MmadAB` 函数开头                        | 紧随其后       | 否  |
| ③ M→MTE1：L0 槽算完        | `M_MTE1_EVENT_L0A` / `M_MTE1_EVENT_L0B`     | `3+槽` / 5（A2）、6（AB） | A2 与 AB 都算完；L0B 按来源分别置位                         | 下一片装载前     | 是  |
| ④ MTE1→MTE2：L1 槽读完     | `X_MTE1_MTE2_EVENT` / `B_MTE1_MTE2_EVENT`   | `2+槽` / `4+槽`       | 该块搬完 / 拍尾 `SetBL1Mte1ToMte2Flag`                | 覆写该槽前      | 是  |

② 是里程碑：id 只给两条 `Mmad` 各一个计数；①③④ 的 id 才是真实槽号。

![AIC 核内同步信号连接：蓝=到货、橙虚线=还槽、紫=跨核](images/hc_pre_sync_graph.svg)

**拍内与跨拍。** 一拍里 MTE2 先整搬 B1（`24×1024`），再逐块搬 A1；MTE1 把每块切 4 片，每片三次装载后紧跟 `MmadA2`（16 条）与 `MmadAB`（1 条），一个块共 12 次装载 + 8 条 Mmad。拍尾预取下一拍的 B1 与 A1 首块。**真正重叠的只有「MTE1 搬下一片」与「Cube 算当前片」**：两条 `Mmad` 在 Cube 队列里严格串行，L0B 两槽固定分工。

![AIC 的两拍流水：L1 的 A1 逐 tile 交替、L0A 逐片交替，每拍画 2 次 A1 搬运、每 tile 画 2 片](images/hc_pre_aic_two_beats.svg)

**Part 1 到此结束**：之后完整的 `r` / `pre` / `post` / `comb` / `y` 全部交由 Part 2 完成。

#### 4.2.3 Part 2

Part 1 把 K 分给 24 个 AIC，Part 2 把 3 段合回来。Part 1 留下两块半成品——ws3 的 `Σx²` 部分和、ws2 的 24 列 mixes 部分和，加上原样的 bf16 `x`，Part 2 拿它们算出 `pre / post / comb / y` 四个最终输出，全程只跑 AIV。

切法也跟着换：没有 M×K 网格了，48 个 AIV 按 token 行分。入口是 `HcPreMembaseKSplitCorePart2<T,false>::Process()`（L992），靠 `blockIdx` 一分为二——`SetScheduleMode(1)`（MPMD）下两组各跑各的、互不等待：

| 组                       | 核数 | 负责                   | 覆盖范围                      |
| ----------------------- | -- | -------------------- | ------------------------- |
| `ProcessPrePost`（L747）  | 37 | `pre` / `post` / `y` | 全部 token，每核 56 行（尾核 32）   |
| `ProcessSinkhorn`（L803） | 11 | `comb`               | 全部 token，每核 187 行（尾核 178） |

调用栈如下：

```text
Process()
├─ if blockIdx < prePostCoreNum → ProcessPrePost()          // L747
│    └─ 逐 rowTile（prePostRowLoopOf…）:
│         └─ ProcessPrePostBatch                        // L674
│              ├─ CalcRsqrt            → r               // L678
│              ├─ CopyIn mixes01 + ReduceSumARAPerf
│              ├─ ProcessPre           → pre
│              ├─ 逐行 × dLoop: ProcessY → y
│              └─ ProcessPost          → post
└─ else → ProcessSinkhorn()                              // L803
     └─ 逐 rowTile（sinkhornRowLoopOf…）:
          └─ ProcessSinkhornBatch                        // L774
               ├─ CalcRsqrt           → r                // L778
               ├─ GatherCompactToElementMajor
               ├─ ProcessCompactSinkhorn → comb
               └─ GatherElementMajorToCompact
```

总览图把两组的输入输出画在一起——注意 `r` 与 mixes 切片都在核内产生、不经过 GM：

![Part 2 两组 AIV 分工（MPMD）：37 个算 pre / post / y，11 个算 comb；r 与 mixes 切片都是每核自算的核内中间量，不落 GM](images/hc_pre_part2_overview.svg)

两组都先算 `r`，之后各走各的：区别只在取 mixes 的哪一段、以及算出来的量怎么用。

**ProcessPrePost（37 核）：pre / post / y**

| 计算     | 公式                                              | 输入                          | 中间                          | 输出                                |
| ------ | ----------------------------------------------- | --------------------------- | --------------------------- | --------------------------------- |
| `r`    | $1/\sqrt{\frac{1}{k}\sum_j x_{i,j}^2+\epsilon}$ | ws3 `[3][2048][16]`         | 本核跨 3 段求和 + 取对角 → `(rows,)` | 留在 UB                             |
| `pre`  | $\sigma(r s_0 m + b_0)+\epsilon$                | ws2 第 0–7 列                 | 跨段求和 → `(rows, 8)`，取前 4 列   | GM `(2048, 4)`，批 `(4, 4)`         |
| `post` | $2\sigma(r s_1 m + b_1)$                        | ws2 第 0–7 列                 | 同一份 `(rows, 8)`，取后 4 列      | GM `(2048, 4)`，批 `(4, 4)`         |
| `y`    | $\sum_j \mathrm{pre}_j x_j$                     | x `(2048, 4, 7168)` + `pre` | 逐行 × 2 个 d 块（3584 列）        | GM `(2048, 7168)`，批 `rows × 3584` |

**ProcessSinkhorn（11 核）：comb**

| 计算     | 公式                                                   | 输入                  | 中间                                                   | 输出                             |
| ------ | ---------------------------------------------------- | ------------------- | ---------------------------------------------------- | ------------------------------ |
| `r`    | $1/\sqrt{\frac{1}{k}\sum_j x_{i,j}^2+\epsilon}$      | ws3 `[3][2048][16]` | 本核跨 3 段求和 + 取对角 → `(rows,)`，两组各算一遍                   | 留在 UB                          |
| `comb` | $\mathrm{Sinkhorn}(\mathrm{softmax}(m r s_2 + b_2))$ | ws2 第 8–23 列        | 跨段求和 → `(rows, 16)`，排成 4×4 后 1 次 softmax + 19 轮行/列归一 | GM `(2048, 4, 4)`，批 `(64, 16)` |

两组取 mixes 的列互不重叠：PrePost 拿 0–7（pre 4 + post 4），Sinkhorn 拿 8–23（comb 的 16 个数）。

符号约定。下面两个小节反复用同一组符号，先集中定好：

| 符号                 | 取值                                                       | 用在哪                           |
| ------------------ | -------------------------------------------------------- | ----------------------------- |
| `s0` / `s1` / `s2` | `hc_scale[0]` / `[1]` / `[2]`，三个标量                       | `pre` / `post` / `comb` 的缩放系数 |
| `b0`               | `hc_base[0:4]`（4 个）                                      | `pre` 的偏置                     |
| `b1`               | `hc_base[4:8]`（4 个）                                      | `post` 的偏置                    |
| `b2`               | `hc_base[8:24]`（16 个）                                    | `comb` 的偏置                    |
| `m`                | ws2 里该 token 的对应列：`pre` 取 0–3、`post` 取 4–7、`comb` 取 8–23 | 24 列 mixes 部分和按用途分三段          |
| `k`                | `hc_mult × d = 4 × 7168 = 28672`                         | `r` 的分母：一个 token 在 4 条流上的元素总数 |

即 `pre`、`post`、`comb` 各用 `hc_base` 的一段（4 / 4 / 16），也各取 mixes 的一段（4 / 4 / 16），三段正好拼满 24 列。下面按组拆开：4.2.3.1 讲 `pre / post / y`，4.2.3.2 讲 `comb`。

##### 4.2.3.1 A. pre / post / y 组（37 个 AIV）

**分工与参数。** 37 个核，每核 ceil(2048 / 37) = 56 行（尾核 32），一批 4 行；D 方向切 2 块（`dFactor = 3584`，`dLoop = 2`）。56 行 = 14 批，尾核 8 批。

一批的这 4 行，`y` 也要全部算出来，区别只在**怎么并行**：

- `r` / `pre` / `post`：4 行合并成一个二维块（`(4,4)`、`(4,8)`），一条向量指令同时算 4 行；
- `y`：**逐行循环** 4 次，每次只算 1 行（`dim0 = 1`，[L718](../../../../csrc/moe/hc_pre/op_kernel/hc_pre_m_k_split_core.h#L718)），每行再按 D 切成 2 块 → 共 `4 × 2 = 8` 次迭代。

这也是下面 UB 图里 y 段缓冲只按 1 行开的原因：D 太宽，4 行一起放不下。

一批4行封顶，原因在 UB 的构成：y 那四个缓冲固定占 140 KB、且只按 1 行开，加批对 y 毫无帮助；

UB 怎么分（191.75 KB 可用，4 行批用掉 145.7 KB）：

```text
┌────────────────────────────────────────────────────────────────────┐
│ ██████████████████████████████████  140.0 KB (73%)  y 段            │
│ █████                                5.7 KB ( 3%)  共享 + pre/post   │
│ ███████████                         46.1 KB (24%)  空闲             │
└────────────────────────────────────────────────────────────────────┘

① 共同准备（一次；pre / post 都从这里取数）
  squareSumQue     2 槽 × 3 段 × (4, 16) = 1.5 KB   // Σx² 三段 → r
  squareReduceBuf  1 块 × (4, 16)        = 256 B    // 跨段求和暂存
  rsqrt / rowBrcb / mask                 ≈ 0.2 KB   // r、r 的广播、对角 mask
  mixesQue01       2 槽 × 3 段 × (4, 8)  = 1.5 KB   // 0–3 列 pre、4–7 列 post，一次搬
  mixes01ReduceBuf 1 块 × (4, 8)         = 128 B    // 跨段求和后：前 4 列原地变 pre
  hcBaseBuf0/1     hc_base[0:4] / [4:8]  = 64 B
  hcBrcbBuf1       base 行广播 (4, 8)     = 1.0 KB

② pre 段（读 mixes 前 4 列，结果原地写回同一块）
  无独有缓冲

③ y 段（固定 1 行，与批大小无关，140.0 KB）
  xQue      2 槽 × (1 行 × 4 流 × 3584 列) bf16 = 56.0 KB（每槽 28 KB）
  yQue      2 槽 × (1 行 × 3584 列) bf16        = 14.0 KB（每槽  7 KB）
  xCastBuf  1 块 × (1 行 × 4 流 × 3584 列) fp32 = 56.0 KB
  yCastBuf  1 块 × (1 行 × 3584 列) fp32        = 14.0 KB

④ post 段（读 mixes 后 4 列，攒整批再写）
  postQue   2 槽 × (4, 8) = 256 B
```

**顺序是 pre → y → post，但 pre / post 的输入同源。** 一批里 mixes 只搬一次（3 段 × 8 列）、只跨段求和一次，得到 `(4,8)`：`ProcessPre` 拿前 4 列算出 `pre`（原地写回），`y` 的行循环用它加权，行循环结束后 `ProcessPost` 用同一块 buffer 的后 4 列算 `post`。所以「一起」只在**输入与中间量**这一层——一份 mixes、一份 `r`、一份 base 广播；运算时序仍分三段，pre 必须早于 y，post 与 y 无关、放到行循环外按整批算，省掉每行一次的 sigmoid/mul 同步。

| 阶段     | 缓冲                                                                                 | 干什么                     |
| ------ | ---------------------------------------------------------------------------------- | ----------------------- |
| 共同准备   | `squareSumQue` / `squareReduceBuf` / `maskPatternBuf` / `rsqrtBuf` / `rowBrcbBuf0` | 算 `r` 并广播成 `(4,8)`      |
| 共同准备   | `mixesQue01` / `mixes01ReduceBuf`                                                  | 搬 mixes 8 列、跨 3 段求和     |
| 共同准备   | `hcBaseBuf0/1` / `hcBrcbBuf1`                                                      | 常驻 base 与行广播            |
| pre 段  | 无独有缓冲                                                                              | 读前 4 列，结果原地写回           |
| y 段    | `xQue` / `yQue` / `xCastBuf` / `yCastBuf`                                          | 搬 x、bf16↔fp32、写 y       |
| post 段 | `postQue`                                                                          | 整批 post 攒够再逐行 `CopyOut` |

`*Que` 负责进出（双槽、和 MTE2/V 流水搭接），`*Buf` 是一次性暂存（单块）；`xCastBuf` / `yCastBuf` 只服务 `y` 的 bf16↔fp32 转换（70 KB 暂存、无需双槽，重叠靠 `xQue` / `yQue`），与 pre/post 无关。

**一批走六步**（`ProcessPrePostBatch`，[L674](../../../../csrc/moe/hc_pre/op_kernel/hc_pre_m_k_split_core.h#L674)）：

| # | 做什么                       | 关键调用                                                         | 产出                |
| - | ------------------------- | ------------------------------------------------------------ | ----------------- |
| ① | 算 `r`                     | `CalcRsqrt`                                                  | 每行 1 个 float，留 UB |
| ② | 搬 ws2 前 8 列 + 跨 3 段求和     | `CopyInWithOuterFor` ×2 → `ReduceSumARAPerf(dim0=2, dim1=3)` | 两块 `(rows, 8)`    |
| ③ | 前 4 列 → `pre`             | `ProcessPre`                                                 | `(rows, 4)`，原地    |
| ④ | 逐行 × 2 个 D 块：重读 `x` → `y` | `CopyIn` + `ProcessY` + `CopyOut`                            | `(rows, 7168)`    |
| ⑤ | 后 4 列 → `post`            | `ProcessPost`                                                | `(rows, 4)`       |
| ⑥ | 写回                        | `CopyOut`：`y` 逐块、`post` 逐行                                   | —                 |

**① 算 `r`**（`CalcRsqrt`，[L409](../../../../csrc/moe/hc_pre/op_kernel/hc_pre_m_k_split_core.h#L409)）。ws3 里存着 3 段 `Σx²` 部分和，每 token 占 16 个 float——AIC 按 16 行一组的 Gram 分形写回，只有第 `i % 16` 个有用。四步还原成每行的 `r`，只留在 UB：

| 步   | 做什么                                            | 关键参数                                                        |
| --- | ---------------------------------------------- | ----------------------------------------------------------- |
| 1 搬 | `CopyIn` 一次把 3 段搬进 UB                          | `nBurst=3`，每段 `rows×16`，段间跳 `CeilAlign(bs,16)×16 − rows×16` |
| 2 加 | `ReduceSumARAPerf` 沿段维求和                       | `dim0=1, dim1=3, dim2=rows×16`                              |
| 3 挑 | `GatherMaskByDiagonal` 从每行 16 个 slot 里取自己那个    | 相位 `globalRowOffset % 16`                                   |
| 4 算 | `×1/k → +ε → Sqrt → Div(1,·)`，步间 `PipeBarrier` | `k = 28672`，`ε = 1e-6`                                      |

即 $r_i = 1/\sqrt{\frac{1}{28672}\sum_j x_{i,j}^2 + 10^{-6}}$。

![r 的推导：ws3 三段部分和 → 跨段相加 → 按相位取对角 → 归一化](images/hc_pre_part2_r.svg)

该步骤调用链如下：

```text
CalcRsqrt()                                L409
├─ CopyIn                                 DataCopyPad，nBurst = 3
├─ ReduceSumARAPerf                       dim0 = 1, dim1 = 3
├─ GatherMaskByDiagonal                   相位 = globalRowOffset % 16
└─ Muls → Adds → Sqrt → Div               步间 PipeBarrier
```

**② 搬 mixes 并跨段求和。** ws2 的前 8 列按 K 段搬两趟：第一趟取第 0–3 列（给 `pre`），第二趟取第 4–7 列（给 `post`），每次抓 `rows × 4` 个元素、GM 行距 128、`outerLoop = 3` 跨 3 个 K 段。归约后 UB 里得到两块 `(rows, 8)` 的平面：第一块是 `pre` 的 4 个值（pad 到 8），第二块是 `post` 的 4 个。

![搬 mixes：ws2 前 8 列分两趟跨 3 段求和，UB 里得到 pre / post 两块平面](images/hc_pre_part2_mix.svg)

该步骤调用链如下：

```text
ProcessPrePostBatch()                      L674
├─ CopyInWithOuterFor（第 1 趟）           0–3 列，outerLoop = 3
├─ CopyInWithOuterFor（第 2 趟）           4–7 列，outerLoop = 3
└─ ReduceSumARAPerf                        dim0 = 2, dim1 = 3 → 两块 (rows,8)
```

**③ 算 pre**（`ProcessPre`，[L489](../../../../csrc/moe/hc_pre/op_kernel/hc_pre_base.h#L489)）。第一块平面原地变成 `pre`，五行指令。

`r` 先按行广播（`needBrc = true`），`b0` 沿列广播。`pre` 是 **sigmoid + ε**，不是 softmax——4 个权重之和不等于 1，所以 `y` 的尺度可以大于单条流。

![算 pre：mixes 前 4 列 ×r → ×s0 → +b0 → sigmoid → +ε，原地写回](images/hc_pre_part2_pre.svg)

该步骤调用链如下：

```text
ProcessPre()                               hc_pre_base.h L489
├─ Mul(m, r)                               r 按行广播
├─ Muls(·, s0)
├─ Adds(·, b0)                             b0 沿列广播
├─ Sigmoid(·)
└─ Adds(·, ε)                              结果原地覆盖前 4 列
```

**④ 算 y**（`ProcessYHc4`，[L626](../../../../csrc/moe/hc_pre/op_kernel/hc_pre_base.h#L626)）。按行、按 D 块从 **GM 重读 bf16 的 `x`**，不读 ws1 的 fp32 副本（那是 cube 的私有布局，早被后面的 token 块覆盖了）：

```
CopyIn(4 条流 × 3584 列) → cast fp32 → 4 个 pre 权重 Brcb → 1×Mul + 3×MulAddDst → cast 回 bf16 → CopyOut
```

省在权重上：4 个 `pre` 值 Brcb 成 4 个「8 个相同 float」的 block，靠 `src1BlkStride = 0` 在整行内复用，整行只需 4 条向量指令。

![算 y：GM 重读 bf16 x → cast → 4 个 pre 权重 Brcb → Mul + 3×MulAddDst → cast 回 bf16 → 写回](images/hc_pre_part2_y.svg)

该步骤调用链如下：

```text
ProcessYHc4()                              hc_pre_base.h L626
├─ Cast(bf16 → fp32)
├─ Brcb(pre) × 4                           src1BlkStride = 0
├─ Mul + MulAddDst × 3                     y = Σ preⱼ xⱼ
└─ Cast(fp32 → bf16)
```

**⑤ 算 post**（`ProcessPost`，[L727](../../../../csrc/moe/hc_pre/op_kernel/hc_pre_base.h#L727)）。同一块 UB 的第二块平面，换成 `s1` / `b1`，结构与 `pre` 完全一样，只有最后一步不同。

它传 `needBrc = false` 是**依赖**不是开关——直接复用 ③ 里已经广播好的 `r`（同一块 UB），所以 `pre` 必须排在 `post` 前面。`post ∈ (0, 2)`，中心约 1：既能削到 0，也能放大 2 倍。

![A3 post：ws2 第 4–7 列](images/hc_pre_part2_post.svg)

该步骤调用链如下：

```text
ProcessPost()                              hc_pre_base.h L727
├─ Mul(m, r)                               复用已广播的 r（needBrc = false）
├─ Muls(·, s1)
├─ Adds(·, b1)
├─ Sigmoid(·)
└─ Muls(·, 2)                              输出 ∈ (0, 2)
```

**⑥ 写回的两个细节。**

- `y`：按 D 块逐块 `CopyOut`（每块 3584 列，4 条流已在计算里加权合并），`y` 的 UB 缓冲只按一行份量开，所以外层要 `for row × for dLoop`。
- `post`：**逐行** `CopyOut`。UB 行距是 8（`hcMultAlign`，4 列 pad 到 8），GM 行距是 4，不是 block 的整数倍，没法用一次 `DataCopyPad` 批量搬完。

![写回：y 按 D 块 CopyOut，post 因行距 8 vs 4 只能逐行](images/hc_pre_part2_writeback.svg)

该步骤调用链如下：

```text
ProcessPrePostBatch() 尾部
├─ for row
│   └─ for dLoop：CopyOut(y)                curDFactor 列（4 流已合并）
└─ for row：CopyOut(post)                   4 个值，行距 8 → 4
```

**两个顺序不能换**：`pre` 必须在 `y` 之前（`y = Σ pre_j x_j`，`pre` 是权重），`pre` 也必须在 `post` 之前（`post` 复用 `pre` 广播好的 `r`）。这就是 `ProcessPrePostBatch` 里 `Pre` 在前、`Post` 在后的由来。

##### 4.2.3.2 B. comb 组（11 个 AIV）

**分工与参数。** 11 个核，每核 187 行（尾核 178），一批 64 行，共 3 批。64 这个数不是随便定的：一个 repeat 是 256 B = 64 个 fp32，正好横跨 64 行，所以元素主序下每次向量操作都能吃满一整条指令；`sinkhornRowFactor` 同样是 UB 试算后封顶 64（[hc\_pre\_tiling.cpp:L577-L591](../../../../csrc/moe/hc_pre/op_host/hc_pre_tiling.cpp#L577-L591)）。

UB 分配（191.75 KB 可用，64 行批时约用 70 KB）：

```text
┌──────────────────────────────────┬───────────────────────────────┐
│ 双缓冲队列（各 2 槽）              │ 单块缓冲                       │
│ mixesQue2    3 段×(64,16) = 12 KB │ squareReduce   (64,16) = 4 KB │
│              ×2 槽 = 24 KB        │ rsqrt          (64)    = 256 B│
│ squareSumQue 3 段×(64,16) = 12 KB │ rowBrcb        (64×8)  = 2 KB │
│              ×2 槽 = 24 KB        │ maskPattern            ≈ 2.5 KB│
│ combFragQue     (64,16) = 4 KB    │ reduce         4×(64)  = 1 KB │
│              ×2 槽 = 8 KB         │ mixes02Reduce (16,64)  = 4 KB │
│                                   │ hcBase2 64 B；hcBrcb2 512 B   │
└──────────────────────────────────┴───────────────────────────────┘
  合计约 70 KB，余量充足——64 是被「一个 repeat」对齐卡住的，不是容量
```

三处双槽分工不同：`mixesQue2` 与 `combFragQue` 是流水重叠（搬下一批与算当前批并行），`squareSumQue` 则是给 `CalcRsqrt` 搬 Σx² 用的。

**一批七步**（`ProcessSinkhornBatch`，[L774](../../../../csrc/moe/hc_pre/op_kernel/hc_pre_m_k_split_core.h#L774)）：

| # | 做什么                 | 关键调用                                       | 产出                |
| - | ------------------- | ------------------------------------------ | ----------------- |
| 1 | 算 `r`               | `CalcRsqrt`                                | 每行 1 个 float，留 UB |
| 2 | 按 3 段搬 ws2 第 8–23 列 | `CopyInPartialCombCompact`                 | `(3, rows, 16)`   |
| 3 | 跨 3 段求和             | `ReduceSumARAPerf(dim0=1, dim1=3)`         | `(rows, 16)`      |
| 4 | 压成元素主序              | `GatherCompactToElementMajor`              | 16 个平面 × `rows`   |
| 5 | `m·r·s2 + b2`       | `Mul` + `Muls` + `Add`                     | 同上                |
| 6 | softmax + 20 轮行/列归一 | `SoftmaxCompactRows` + `NormalizeCompact*` | 同上，双随机            |
| 7 | 还原布局 + 写回           | `GatherElementMajorToCompact` + `CopyOut`  | `(rows, 16)`      |

**① 算 `r`。** 与 A 组同一个 `CalcRsqrt`（[L409](../../../../csrc/moe/hc_pre/op_kernel/hc_pre_m_k_split_core.h#L409)），ws3 三段 `Σx²` 跨段相加、按相位取对角、归一化；64 行批时 `r` 只有 256 B，留 UB。

![r 的推导（同 A 组）：ws3 三段部分和 → 跨段相加 → 取对角 → 归一化](images/hc_pre_part2_r.svg)

该步骤调用链如下：

```text
CalcRsqrt()                                L409
├─ CopyIn                                 3 段 Σx²
├─ ReduceSumARAPerf                       dim0 = 1, dim1 = 3
├─ GatherMaskByDiagonal                   相位 = globalRowOffset % 16
└─ Muls → Adds → Sqrt → Div
```

**② 搬第 8–23 列。** comb 用 mixes 的 `combOffset = hcMult × 2 = 8` 起 16 列。`CopyInPartialCombCompact`（[L433](../../../../csrc/moe/hc_pre/op_kernel/hc_pre_m_k_split_core.h#L433)）用 3 次 `CopyIn` 逐段搬：每次 `rows` 个 burst、每 burst 16 个 float、段内按 128 行距跳、段与段之间按 `bs × 128` 跳，搬完是 `(3, rows, 16)`。

![B2 comb：ws2 第 8–23 列](images/hc_pre_part2_comb.svg)

该步骤调用链如下：

```text
ProcessSinkhornBatch()                     L774
└─ CopyInPartialCombCompact()              L433
   ├─ CopyIn（第 1 段）                    rows 个 burst × 16 float
   ├─ CopyIn（第 2 段）                    段间跳 bs × 128
   └─ CopyIn（第 3 段）
```

**③ 跨 3 段求和。** `ReduceSumARAPerf`（`dim0=1, dim1=3`）把 `(3, rows, 16)` 逐元素压成 `(rows, 16)`——此时每个 token 的 16 列才是完整的 comb logits。

![跨段求和：(3, rows, 16) → 逐元素相加 → (rows, 16)](images/hc_pre_part2_comb_reduce.svg)

该步骤调用链如下：

```text
ReduceSumARAPerf()                         dim0 = 1, dim1 = 3
└─ (3, rows, 16) → (rows, 16)
```

**④ 压成元素主序。** 自然布局是「每 token 连续 16 个」，但 Sinkhorn 每次操作的是**同一个元素在整批 token 上的值**。`GatherCompactToElementMajor`（[L447](../../../../csrc/moe/hc_pre/op_kernel/hc_pre_m_k_split_core.h#L447)）用 16 条 `GatherMask`（每元素一种 mask）转成 16 个平面：

```
(rows,16)  行主序                 16 个平面（元素主序）
token0: a0..a15                 平面0: a0,b0,c0,...（整批）
token1: b0..b15        ──►      平面1: a1,b1,c1,...
...
```

这一步是整个 Sinkhorn 的效率来源：一条 `Add` / `Div` 同时处理**一批 token 的同一个元素**，而不是逐 token 做标量除法。

![压成元素主序：行主序 → 16 条 GatherMask → 16 个平面](images/hc_pre_part2_comb_gather.svg)

该步骤调用链如下：

```text
GatherCompactToElementMajor()              L447
└─ GatherMask × 16                        每元素一种 mask → 16 个平面
```

**⑤ `m·r·s2 + b2`。** 16 个平面各做一次缩放加偏置，`r` 在平面间复用：

```
data = m·r·s₂ + b₂        Mul(r) → Muls(s₂) → Add(b₂)
```

![逐平面乘加：16 个平面 × r → × s2 → + b2](images/hc_pre_part2_comb_compute.svg)

该步骤调用链如下：

```text
ProcessCompactSinkhorn()                   L627
├─ Mul(·, r)                               16 个平面复用同一份 r
├─ Muls(·, s2)
└─ Add(·, b2)
```

**⑥ softmax + 20 轮行/列归一。** 先按行 softmax，再做 Sinkhorn 行列交替：

```text
softmax(每行 4 个) + ε                 // SoftmaxCompactRows：max → sub → exp → sum → div → +ε
列归一                                 // NormalizeCompactCols，第 1 次
for 19 轮：                            // hc_sinkhorn_iters = 20
    行归一                             // NormalizeCompactRows
    列归一                             // NormalizeCompactCols
```

- 行归约：4 个平面相加（`ReduceCompactRows<false>`）；列归约：跨 4 个平面按 n 步进（`ReduceCompactCols`）
- 归一化：`Reduce → Adds(ε) → Div`，四个平面循环 4 次，每轮约 16 条向量指令处理**一整批 token**（[L591-L611](../../../../csrc/moe/hc_pre/op_kernel/hc_pre_m_k_split_core.h#L591-L611)）
- 第 0 轮只做列归一（行和已由 softmax 保证），之后行、列交替，**最后一轮落在列归一**——所以列和精确为 1，行和逐轮收敛

![Sinkhorn 组：16 列跨段求和 → softmax → 行列交替归一](images/hc_pre_part2_sinkhorn.svg)

该步骤调用链如下：

```text
ProcessCompactSinkhorn()                   L627
├─ SoftmaxCompactRows()                    max → sub → exp → sum → div → +ε
├─ NormalizeCompactCols()                  第 1 次
└─ for 19 轮:
   ├─ NormalizeCompactRows()               ReduceCompactRows<false>
   └─ NormalizeCompactCols()               ReduceCompactCols
```

**⑦ 还原与写回。** `GatherElementMajorToCompact`（[L463](../../../../csrc/moe/hc_pre/op_kernel/hc_pre_m_k_split_core.h#L463)）把 16 个平面转回「每 token 连续 16 个」，再 `CopyOut` 一次写 `rows × 16` 到 `combFragGm[globalRowOffset × 16]`——GM 行距正好 16，所以能一条指令搬完整批，不像 `post` 那样要逐行。

![还原并写回：16 平面 → (rows,16) → 一次 CopyOut](images/hc_pre_part2_comb_writeback.svg)

该步骤调用链如下：

```text
GatherElementMajorToCompact()              L463
└─ CopyOut                                 rows × 16，GM 行距 16
```

**输出语义。** `comb` 按 `[源流, 目标流]` 存储：第 $c$ 条输出流用的是「每一行的第 $c$ 个元素」（[hc\_post\_d\_split.h:L329-L343](../../../../csrc/moe/hc_post/op_kernel/hc_post_d_split.h#L329-L343)）。所以写盘时不需要再转置，`hc_post` 直接按这个下标读即可。

### 4.3 hc\_post

`hc_post` 与 `hc_pre` 对称：`hc_pre` 把 4 条流压成 1 条送进子层，`hc_post` 把子层输出的 1 条流按门控写回 4 条，同时与「压缩前」的 4 条流做一次深度混合（[model.py:L789-L793](../model.py#L789-L793)）：

```python
def hc_post(self, x, residual, post, comb):
    y = torch.ops._C_ascend.npu_hc_post(
        x.unsqueeze(dim=0), residual.unsqueeze(dim=0),
        post.unsqueeze(dim=0), comb.unsqueeze(dim=0)
    )
    return y.squeeze(dim=0)
```

#### 4.3.1 概述

##### 4.3.1.1 算子定位

公式（$c$ 为目标流，$j$ 为源流）：

$$
x'_{c} = \sum_{j=1}^{4} \mathrm{comb}_{j,c}\,\mathrm{residual}_{j} + \mathrm{post}_{c}\, u .
$$

其中 $u$ 是子层输出（代码里的 `x`）：`residual` $(T, 4, 7168)$ bf16、$u$ $(T, 7168)$ bf16、`post` $(T, 4)$ fp32、`comb` $(T, 4, 4)$ fp32，输出 $(T, 4, 7168)$ bf16。任取一条输出流 $c$ 都成立——每条输出流都是「4 条残差的加权和 + 1 份子层输出」：

![hc\_post 的一条输出流：4 条残差按 comb 加权、子层输出按 post 缩放，求和得到 x′\_c](images/hc_post_formula.svg)

五个加数、一个结果：$c$ 取 0…3 就是完整的 4 条输出流。

三个特例，用来确认 `comb` 的语义没写反：

- $\mathrm{comb} = I$、$\mathrm{post}_c = 1$：4 条彼此独立的残差；
- $\mathrm{comb} = I$、$\mathrm{post}_c = 0$：子层被完全旁路，只剩原样传下去的 4 条流；
- $\mathrm{comb} = J/4$（全 $1/4$）：退化成共享池，4 条流被打散成同一个平均。

Sinkhorn 保证 `comb` 落在中间地带——既能重组，又不会把信息抹平。与 `hc_pre` 正好互补：`pre` 决定「这一层读哪条流」，`post` 决定「这一层写回哪条流、写多重」。

##### 4.3.1.2 代码地图

| 文件                                                                                                                                                                  | 作用                                                       |
| ------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------- |
| [hc\_post\_def.cpp](../../../../csrc/moe/hc_post/op_host/hc_post_def.cpp)                                                                                           | 4 入 1 出，无 attr；注册 9 种 dtype 组合                           |
| [hc\_post\_proto.cpp](../../../../csrc/moe/hc_post/op_host/hc_post_proto.cpp)                                                                                       | 形状推导：输出 `(b, s, hc, d)`，`hc` 由 `residual` 推出             |
| [hc\_post\_tiling.cpp](../../../../csrc/moe/hc_post/op_host/hc_post_tiling.cpp)                                                                                     | A2/A3 tiling：把 `(b, s)` 合成 `bs`，按 token 切核、按 2048 切 D    |
| [hc\_post\_tiling\_arch35.h](../../../../csrc/moe/hc_post/op_host/hc_post_tiling_arch35.h)                                                                          | 950 tiling：`dOnceDealing = 4096`，按 dtype 设 TilingKey 0/1 |
| [hc\_post.cpp](../../../../csrc/moe/hc_post/op_kernel/hc_post.cpp)                                                                                                  | kernel 入口，按 TilingKey 分发                                 |
| [hc\_post\_d\_split.h](../../../../csrc/moe/hc_post/op_kernel/hc_post_d_split.h)                                                                                    | A2/A3 唯一 kernel（TilingKey 0）：token 切核 + D 分块             |
| [hc\_post\_float32.h](../../../../csrc/moe/hc_post/op_kernel/hc_post_float32.h) / [hc\_post\_bfloat16.h](../../../../csrc/moe/hc_post/op_kernel/hc_post_bfloat16.h) | 950 的两套 kernel（TilingKey 0 = fp32、1 = bf16）              |

##### 4.3.1.3 接口与调用链

```text
model.py:789  hc_post()                                   4 个 unsqueeze(0)
└─ torch.ops._C_ascend.npu_hc_post
   └─ torch_binding.cpp:L1493-L1517                      校验 3/4 维形状、建输出 y
      └─ EXEC_NPU_CMD(aclnnHcPost, x, residual, post, comb, y)
         ├─ aclnnHcPostGetWorkspaceSize                  按形状算 workspace
         └─ aclnnHcPost                                  异步下发单 kernel
            └─ hc_post.cpp                                 TilingKey 0 → HcPostDSplit
```

`EXEC_NPU_CMD` 把 aclnn 的两段式（取 workspace + 执行）包成一次调用，所以 Python 侧只看到一次算子调用。

四个 `unsqueeze(0)`（出口再 `squeeze(0)`）不是装饰，是被 **torch 封装**的形状校验逼出来的。vLLM v1 把 batch 和 seq 压成了一维 `T`，模型内部所有激活都是 `(T, ...)`；而 `npu_hc_post` 在 torch 侧只放行 `(b, s, ...)`：`x` 必须 3 维、`residual` 必须 4 维、`post` 3 维、`comb` 4 维（[torch\_binding.cpp:L1493-L1517](../../../../csrc/torch_binding.cpp#L1493-L1517)）。于是把 `T` 当作 `s`、补一个长度 1 的 `b` 送进去，算完再把这一维 squeeze 掉：

| 张量         | 模型里的形状         | `npu_hc_post` 的形状约定 | `unsqueeze(0)` 之后                | dtype |
| ---------- | -------------- | ------------------- | -------------------------------- | ----- |
| `x`        | `(T, 7168)`    | `(b, s, d)`         | `(1, T, 7168)`                   | bf16  |
| `residual` | `(T, 4, 7168)` | `(b, s, hc, d)`     | `(1, T, 4, 7168)`                | bf16  |
| `post`     | `(T, 4)`       | `(b, s, hc)`        | `(1, T, 4)`                      | fp32  |
| `comb`     | `(T, 4, 4)`    | `(b, s, hc, hc)`    | `(1, T, 4, 4)`                   | fp32  |
| 返回值 `y`    | `(T, 4, 7168)` | `(b, s, hc, d)`     | `(1, T, 4, 7168)` → `squeeze(0)` | bf16  |

表里的 `T` 是本次前向的 token 数（prefill 是整段 prompt 的 token 和，decode 是 batch 大小），`d = 7168`，`hc = 4`。

**为什么 `b = 1`、`s = T` 不改变语义？** 因为上面那条约束只来自 torch 封装——kernel 从不单独使用 `b` 和 `s`，只关心它们的乘积：tiling 第一步就把 `bs` 算成 `b × s`（[hc\_post\_tiling.cpp:L98-L106](../../../../csrc/moe/hc_post/op_host/hc_post_tiling.cpp#L98-L106)），之后按 token 逐个处理、按 `bs` 切核。事实上同一份 tiling 还留着一条 2 维分支——`x` 给 `(bs, d)`、`residual` 给 `(bs, hc, d)` 也能跑，连 `(1, T, ...)` 都不需要；但 torch 封装只放行「3 维 `x` + 4 维 `residual`」这一组，Python 侧走不到那条分支。多补的这维是 torch 侧的接口约定，不是 kernel 的要求。

两个附带的点：

- `unsqueeze(0)` 与 `squeeze(0)` 都是 **view**，只改元数据、不动内存，`(1, T, 7168)` 和 `(T, 7168)` 指向同一块 GM，所以这圈转换可以放心放在每层每步的热路径上。之所以插在第 0 维，是因为 torch 封装把前两维固定成 `(b, s)`：`T` 顺位落到 `s` 上，新的 `b` 只能加在它前面。
- 对照 `hc_pre`：它的封装同时接受 3 维和 4 维 `x`（[torch\_binding.cpp:L1592](../../../../csrc/torch_binding.cpp#L1592)），`(T, 4, 7168)` 直接传即可，所以那边没有这圈转换。换句话说，要补的不是数据，是 `hc_post` 在 torch 侧的入口约束。

##### 4.3.1.4 分工与核间切分

纯 Vector 算子，没有 attr，`hc` 直接从 `residual` 的形状里读（V4 为 4）。A2/A3 只有一套 kernel（TilingKey 0）；950 按 dtype 分两套（fp32 → 0、bf16 → 1），`dOnceDealing` 也从 2048 提到 4096。

切分只有两层：

| 层级       | 规则                                                                                                                                                                         | T = 2048、48 AIV 时                                                            |
| -------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------- |
| token 切核 | `usedCoreNum = min(bs, AIV 核数)`；`batchOneCore = ceil(bs / usedCoreNum)`；`frontCore = bs − (batchOneCore−1) × usedCoreNum`，前 `frontCore` 核各 `batchOneCore` 个 token，其余各少 1 个 | `usedCore = 48`、`batchOneCore = 43`、`frontCore = 32` → 32 核 × 43 + 16 核 × 42 |
| 核内切 D    | 单个 token 的 `D = 7168` 按 `dOnceDealing = 2048` 分块：3 块 + 1024 尾块                                                                                                             | 每 token 4 趟 dLoop（末趟 `dLastDealing = 1024`）                                  |

![hc\_post 核间切分：token 按行切给 48 个 AIV，核内再按 2048 切 D](images/hc_post_core_split.svg)

核与核之间没有数据交换——每个 token 独立算完自己的 4 条输出流，不需要像 `hc_pre` 那样跨核求部分和。

#### 4.3.2 核内执行

**一个 token 走六步。** 每个 D 块都重复 ③–⑥，post / comb 只在 token 开头搬一次：

| # | 做什么                                                                        | 关键点                     |
| - | -------------------------------------------------------------------------- | ----------------------- |
| 1 | 搬 `post (4)`                                                               | 每 token 一次              |
| 2 | `post` → Brcb 成 4 路                                                        | 每路给一条输出流当缩放系数           |
| 3 | 搬 `comb (4×4)`、补到 `4×8`、cast fp32                                          | 行 `i` 即源流 `i` 的 4 个权重   |
| 4 | 搬 `x` 的当前 D 块、cast fp32                                                    | `out_c = post_c · u` 打底 |
| 5 | `for i = 0…3`：搬 `residual(i)` → cast → Brcb `comb` 第 `i` 行 → `Mul` → `Add` | 4 条源流依次加权累加             |
| 6 | cast bf16、`CopyOut`                                                        | 每块 4 × 2048             |

$$
x'_{c}\big|_{\text{block}} = \mathrm{post}_{c}\, u_{\text{block}} + \sum_{i=0}^{3} \mathrm{comb}_{i,c}\,\mathrm{residual}_{i}\big|_{\text{block}} .
$$

![一个 token 的计算：post·u 打底，4 条 residual 按 comb 的行逐条加权累加](images/hc_post_compute.svg)

该步骤调用链如下：

```text
HcPostDSplit::Process()                     hc_post_d_split.h
├─ 读核偏移 → 本核 token 区间             blk × batchOneCore
└─ for token:
   ├─ 搬 post(4) → Brcb 成 4 路
   ├─ 搬 comb(4×4) → 补 4×8 → cast fp32
   └─ for dLoop（3 块 + 1024 尾块）:
      ├─ 搬 x(2048) → cast fp32
      ├─ out = post · x
      ├─ for i = 0…3:
      │   ├─ 搬 residual(i)（4×2048）→ cast fp32
      │   ├─ Brcb(comb 第 i 行) → 4 路权重
      │   └─ Mul → Add 累加进 out
      └─ cast bf16 → CopyOut（4 × curD）
```

**UB 与流水。** 4 个队列各 2 槽，5 块暂存按 `dOnceDealing = 2048` 开：

| 缓冲                                           | 规格                        | 用途                       |
| -------------------------------------------- | ------------------------- | ------------------------ |
| `inputQue`                                   | 2 × `4×2048` bf16 = 32 KB | `x` / `residual` 搬入，双槽重叠 |
| `outQue`                                     | 2 × `4×2048` bf16 = 32 KB | `y` 写出，双槽重叠              |
| `postQue` / `combQue`                        | 32 B / 256 B              | 每 token 一次的小参数           |
| `inputCastBuf` / `outCastBuf` / `tempSumBuf` | 各 `4×2048` fp32 = 32 KB   | cast 中转、累加结果、单条源流乘积      |
| `postBrcb` / `combBrcb`                      | 各 256 B                   | 广播后的权重                   |

合计约 161 KB（191.75 KB 可用）。cast 与 `tempSum` 是单块暂存，流水重叠靠 `inputQue` / `outQue` 的双槽：搬下一块的同时算当前块、写回上一块。

![hc\_post 的 UB 与流水：4 个队列各 2 槽 + 5 块暂存](images/hc_post_ub.svg)

**代价。** 全程 fp32：`x` 乘 `post` 得到 4 条输出流的初值，再对每条源流 $i$ 把 `comb` 第 $i$ 行广播成 4 路权重、乘上第 $i$ 条 `residual` 累加，最后一次性转回 bf16 写出。每条输出流 5 条乘加，一个 token 约 $5 \times 4 \times 7168 \approx 1.4 \times 10^5$ 次乘加，是 `hc_pre`（$24 \times 28672 \approx 6.9 \times 10^5$）的两成——`hc_pre` 是 24 列投影 + Gram，`hc_post` 只是 20 路加权和。

这份 kernel 用模板同时覆盖 9 种 dtype 组合（`T1` 输入/输出、`T2` post/comb 各自可为 fp16 / bf16 / fp32），A2/A3 一套代码通吃。

### 4.4 hc\_head

61 层跑完是 `(T, 4, 7168)`，而 `lm_head` 只认 `(T, 7168)`，所以要一次「不带 Sinkhorn 的简化版 `hc_pre`」——纯 PyTorch，五行（[model.py:L949-L956](../model.py#L949-L956)）：

```python
def hc_head(self, x, hc_fn, hc_scale, hc_base):
    shape, dtype = x.size(), x.dtype
    x = x.flatten(1).float()                                  # (T, 28672) fp32
    x_norm = self.hc_norm(x)                                  # RMSNorm(28672)，无权重
    mixes = torch.nn.functional.linear(x_norm, hc_fn)         # (T, 4)
    pre = torch.sigmoid(mixes * hc_scale + hc_base) + self.hc_eps
    y = torch.sum(pre.unsqueeze(-1) * x.view(shape), dim=1)   # (T, 7168)
    return y.to(dtype)
```

**五步对应层内的什么**

| 步    | 代码                         | 说明                                                 |
| ---- | -------------------------- | -------------------------------------------------- |
| 1 拉平 | `flatten(1).float()`       | 4 条流首尾相接成 `(T, 28672)`，并升到 fp32                    |
| 2 归一 | `hc_norm(x)`               | `RMSNorm(28672, has_weight=False)`，**物化** `x_norm` |
| 3 投影 | `linear(x_norm, hc_fn)`    | `hc_fn (4, 28672)` fp32 → `mixes (T, 4)`           |
| 4 门控 | `sigmoid(mixes·s + b) + ε` | `s` 是 `(1,)` 标量、`b` 是 `(4,)`，与层内的 `s0/b0` 同形       |
| 5 坍缩 | `Σ pre_j · x_j`            | 用的是**未归一化**的 fp32 `x`，最后转回 bf16                    |

第 5 步用未归一化的 `x`、归一化只走门控支路——这和层内「`r` 折进门控、不物化 `x_norm`」是同一个代数技巧，只是这里顺手用 `RMSNorm` 物化了一次。

**与层内 `hc_pre` 的差异**

| 项    | 层内 `hc_pre`                        | `hc_head`                    |
| ---- | ---------------------------------- | ---------------------------- |
| 归一化  | 只算标量 `r`，折进门控                      | 物化 `x_norm = RMSNorm(x)` 再投影 |
| 门控列数 | 24（`pre` 4 + `post` 4 + `comb` 16） | 4（只有读取门）                     |
| 输出   | 1 条流 + `post` + `comb`             | 只有 1 条流 `y`                  |
| 实现   | Ascend C 算子（Part 1 + Part 2）       | 五行 PyTorch                   |

差异只有一个理由：出口只需要「读」、不需要「写回」，所以没有 `post` / `comb`；而这次 `4 × 28672` 的投影整个前向只发生一次，走 PyTorch 比写 kernel 划算。

**参数与衔接**

- `hc_head_fn (4, 28672)` fp32 ≈ 448 KB，`hc_head_base (4,)` 16 B，`hc_head_scale (1,)` 4 B，合计约 0.44 MB——只有层内 `hc_fn` 的 1/61。
- 注意 `hc_scale` 形状是 `(1,)`，一个标量；层内是 3 个（`s0/s1/s2`）。
- `hc_head` 之后还有一次 `self.norm`（`RMSNorm(7168)`，**带权重**）才进 `lm_head`（[model.py:L1043-L1045](../model.py#L1043-L1045)）；它和 `hc_norm`（28672、无权重、只服务门控支路）是两回事。
- 同一份 `hc_head_fn/base/scale` 也被 MTP / DSpark 的 draft 层复用，训练与推理共享这组出口权重。

### 4.5 开销

结论先给：相对残差连接，mHC 只多两笔——**84 M fp32 参数 + 4 倍残差流激活**；计算增量约 $10^8$ 次乘加/token，是子层矩阵乘的零头；**KV Cache 一点没变**。下面逐笔算。

**(1) 权重参数：只有门控投影这一种**

多流本身不产生参数（只是把 1 条流复制成 4 条），参数全部来自「怎么压成 1 条、怎么写回 4 条」。每个 Attention / FFN 子层各带一套：

| 参数                                  | 形状                   | 个数      | 含义                                         |
| ----------------------------------- | -------------------- | ------- | ------------------------------------------ |
| `hc_fn`                             | `(24, 28672)` fp32   | 688,128 | 投影矩阵，24 行 = `pre` 4 + `post` 4 + `comb` 16 |
| `hc_base`                           | `(24,)` fp32         | 24      | 每个门控一个偏置                                   |
| `hc_scale`                          | `(3,)` fp32          | 3       | `pre` / `post` / `comb` 各一个温度              |
| 出口 `hc_head_fn`                     | `(4, 28672)` fp32    | 114,688 | 只留读取门                                      |
| 出口 `hc_head_base` / `hc_head_scale` | `(4,)` / `(1,)` fp32 | 4 + 1   | 同层内，但只有 1 套                                |

总数：

$$
\underbrace{61 \times 2 \times (688{,}128 + 24 + 3)}_{\text{层内 61 层 × 2 套}} + \underbrace{114{,}688 + 4 + 1}_{\text{出口 } hc\_head} = 83{,}954{,}910 + 114{,}693 = 84{,}069{,}603 \approx 84.07\ \text{M}
$$

按 fp32 常驻即 $84.07\text{ M} \times 4\ \text{B} \approx 336$ MB。

这批权重有三个特点：

- **只存 fp32**：checkpoint 里就是 fp32，`hc_pre` / `hc_post` 算子也只接受 fp32（[hc\_pre\_def.cpp](../../../../csrc/moe/hc_pre/op_host/hc_pre_def.cpp)）。
- **不参与量化**：W4A8 只作用在子层的线性层上，这 84 M 参数仍是 fp32，所以显存按 4 B/参数算。
- **不按张量并行切分**：每个 rank 都要完整保存一份，336 MB 是**每卡**的开销，不随 TP 度数摊薄。

**(2) 计算：投影占九成**

| 计算项             | 每 token 每层（乘加次数）                           | 说明                              |
| --------------- | ------------------------------------------ | ------------------------------- |
| 门控投影            | $2 \times 24 \times 28672 = 1{,}376{,}256$ | Attention / FFN 各投影 24 个 logits |
| `y` 加权          | $4 \times 7168 = 28{,}672$                 | `pre` 4 路 × 7168 维              |
| `hc_post` 写回    | $4 \times 5 \times 7168 = 143{,}360$       | 4 条输出流 × (4 条残差 + 1 份 `u`)      |
| Sinkhorn / 门控激活 | ≈ $10^3$                                   | $4 \times 4$ 矩阵转 20 轮，可忽略       |
| 合计              | ≈ $1.55 \times 10^6$                       |                                 |

按 61 层累计：

$$
61 \times 1{,}548{,}288 \approx 9.44 \times 10^7 \ \text{次乘加} \approx 1.9 \times 10^8\ \text{FLOPs}
$$

投影占 $1{,}376{,}256 / 1{,}548{,}288 \approx 89\%$——每层要把 28672 维输入读两遍；Sinkhorn 只在 $4 \times 4$ 矩阵上转，差三个数量级。一个巧合：投影累计 $8.4 \times 10^7$ 次乘加，正好等于门控参数个数——每个权重每 token 只用一次。

**(3) 激活：4 条流，外加一次 clone**

| 项          | 形状          | 每 token（bf16）               |
| ---------- | ----------- | --------------------------- |
| 残差流（稳态）    | `(4, 7168)` | 57,344 B（单流 14,336 B 的 4 倍） |
| clone 瞬时峰值 | `8 × 7168`  | 114,688 B                   |

$$
4 \times 7168 \times 2\ \text{B} = 57{,}344\ \text{B}
$$

层间搬运与算子读写按同一比例变 4 倍。每层还要 `clone` 一份压缩前的 4 条流给 `hc_post`——克隆瞬间存在两份（瞬时 8 条），旧副本释放后稳态仍是 4 条。

**(4) 横向对比**

| 维度                | 残差连接         | HC                            | mHC                   |
| ----------------- | ------------ | ----------------------------- | --------------------- |
| 残差流条数             | 1            | 4                             | 4                     |
| 每 token 残差流（bf16） | 14.3 KB      | 57.3 KB                       | 57.3 KB               |
| 门控参数 / 显存         | 0            | 84.07 M / 336 MB              | 84.07 M / 336 MB      |
| 每层额外计算            | 1 次 7168 维加法 | $2 \times 24 \times 28672$ 投影 | 同 HC，另加 Sinkhorn 20 轮 |
| 子层输入 / KV Cache   | 1 条 / 单流     | 1 条 / 单流                      | 1 条 / 单流              |
| 跨层增益              | 恒为 1         | 不受控                           | $\le 1$               |

- **相对残差连接**：代价就是 84 M 参数 + 4 倍激活；若改成把宽度直接扩 4 倍，Attention/FFN 主矩阵乘要涨约 16 倍、KV 涨 4 倍——省下的正是最贵的显存。
- **相对 HC**：参数形状完全相同，只多 20 轮 Sinkhorn——稳定性靠「算」，不靠「存」。
- **KV Cache 不变**：`hc_pre` 在进 Attention 之前就把 4 条流压回 1 条。

三个算子各管一段：`hc_pre` 投影出三套门控并压流，`hc_post` 加权重写 4 条流，`hc_head` 收口成 1 条；总代价 84 M fp32 参数 + 4 倍激活，换来子层计算与 KV Cache 都不变。

***

## 附录

A2 / A3 机器 SoC 实际查询结果如下：

```A3
python3 -c "
import torch, torch_npu
p = torch.npu.get_device_properties(0)
print(p)                                     # 一次把字段全打出来
print('name:', p.name)
print('cube:', getattr(p, 'cube_core_num', None),
      'vector:', getattr(p, 'vector_core_num', None))
"
_NPUDeviceProperties(name='Ascend910_9382', total_memory=62740MB, cube_core_num=24, vector_core_num=48, uuid=00cc0800-d001-0000-0000-8cfadd992adc, L2_cache_size=192MB)
name: Ascend910_9382
cube: 24 vector: 48

```

```A2
python3 -c "
import torch, torch_npu
p = torch.npu.get_device_properties(0)
print(p)                                     # 一次把字段全打出来
print('name:', p.name)
print('cube:', getattr(p, 'cube_core_num', None),
'vector:', getattr(p, 'vector_core_num', None))
"
_NPUDeviceProperties(name='Ascend910B3', total_memory=62420MB, cube_core_num=20, vector_core_num=40, uuid=00cc0800-d000-0000-0000-a85081b05f4b, L2_cache_size=192MB)
name: Ascend910B3
cube: 20 vector: 40
```

```A2
python3 -c "
import torch, torch_npu
p = torch.npu.get_device_properties(0)
print(p)                                     # 一次把字段全打出来
print('name:', p.name)
print('cube:', getattr(p, 'cube_core_num', None),
      'vector:', getattr(p, 'vector_core_num', None))
"
_NPUDeviceProperties(name='Ascend910B2C', total_memory=62420MB, cube_core_num=24, vector_core_num=48, uuid=00000000-0000-0000-0000-000000000000, L2_cache_size=192MB)
name: Ascend910B2C
cube: 24 vector: 48
```

```AI
#!/usr/bin/env python3
import glob, hashlib, os, re, sys
import torch, torch_npu

soc = sys.argv[1] if len(sys.argv) > 1 else torch.npu.get_device_properties(0).name
root = os.environ.get("ASCEND_HOME_PATH") or "/usr/local/Ascend"

cand = {}
for f in glob.glob(f"{root}/**/platform_config/*{soc}*.ini", recursive=True) + \
         glob.glob(f"/usr/local/Ascend/**/platform_config/*{soc}*.ini", recursive=True):
    real = os.path.realpath(f)
    digest = hashlib.md5(open(real, "rb").read()).hexdigest()
    cand.setdefault(digest, real)          # 内容相同只留一条

f = sorted(cand.values(), key=lambda p: ("aarch64" not in p, len(p)))[0]

def human(n):
    for unit, size in (("TB", 1 << 40), ("GB", 1 << 30), ("MB", 1 << 20), ("KB", 1 << 10)):
        if n >= size:
            return f"{n // size} {unit}" if n % size == 0 else f"{n / size:.1f} {unit}"
    return f"{n} B"

print(f"# SoC={soc}  {f}   (去重后剩 {len(cand)} 份不同内容)\n")

for line in open(f, encoding="utf-8", errors="ignore"):
    m = re.match(r"(\w+)=(\d+)\s*$", line.strip())
    if not m:
        continue
    k, v = m.group(1), int(m.group(2))
    if k.endswith("_cnt"):
        print(f"{k:18s} {v:>12d}")
    elif k.startswith("cube_") and k.endswith("_size"):
        print(f"{k:18s} {v:>12d}   (分形维度，非字节)")
    elif "size" in k or "memory" in k:
        print(f"{k:18s} {v:>12d} B  ({human(v):>8s})")

--- A3 查询结果 --- 
python tmp.py 
# SoC=Ascend910_9382  /usr/local/Ascend/cann-9.1.0/aarch64-linux/data/platform_config/Ascend910_9382.ini   (去重后剩 1 份不同内容)

ai_core_cnt                  24
cube_core_cnt                24
vector_core_cnt              48
ai_cpu_cnt                    6
memory_size         68719476736 B  (   64 GB)
l2_size               201326592 B  (  192 MB)
cube_m_size                  16   (分形维度，非字节)
cube_n_size                  16   (分形维度，非字节)
cube_k_size                  16   (分形维度，非字节)
vec_calc_size               128 B  (   128 B)
l0_a_size                 65536 B  (   64 KB)
l0_b_size                 65536 B  (   64 KB)
l0_c_size                131072 B  (  128 KB)
l1_size                  524288 B  (  512 KB)
fb0_size                   2048 B  (    2 KB)
fb1_size                   1024 B  (    1 KB)
fb2_size                   2048 B  (    2 KB)
fb3_size                   2048 B  (    2 KB)
bt_size                    1024 B  (    1 KB)
ub_size                  196608 B  (  192 KB)
ubblock_size                 32 B  (    32 B)
ubbank_size                4096 B  (    4 KB)
padding_size                 32 B  (    32 B)
```
