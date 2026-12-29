# CRBA 与 ABA 正动力学

!!! abstract "本章定位"
    - **核心问题与动机**：RNEA 只能已知加速度求力矩；面对物理仿真器（已知力矩求 $\ddot q$）与 WBC/OSC 控制器（必须拿到显式质量阵 $M(q)$），如何不经笨重的符号展开与稠密求逆，沿着运动学树以“锁定子树（CRBA）”与“释放消元（ABA）”两条递归路线高效求解？
    - **前置依赖**：[拉格朗日动力学](拉格朗日动力学.md)、[牛顿欧拉与 RNEA](牛顿欧拉与RNEA.md)（完整沿用其 Featherstone 6D 空间算子 $X, X^T, \operatorname{crm}, \operatorname{crf}, \mathcal{I}_i$）。
    - **下游衔接**：CRBA 暴露的块稀疏质量阵结构直接支撑 [浮动基座全身动力学](../5.浮动基座与接触动力学/浮动基座全身动力学.md) 的实时求解；根节点复合刚体惯量 $\mathcal{I}_0^C$ 正是 [单刚体动力学 SRBD](../5.浮动基座与接触动力学/单刚体动力学SRBD.md) 与 [质心动力学与 CMM](../5.浮动基座与接触动力学/质心动力学与CMM.md) 的共同源头。
    - **配套验证**：`code/dynamics/test_rigid_body_dynamics.py`（验证 2R 锁定惯量 $0.47$ vs 自由 Schur 惯量 $0.4167$、正动力学加速度 $[2.4, -2.4]^T$，以及随机状态 ABA 与 $M_{\mathrm{CRBA}}^{-1}(\tau-h)$ 一致性 $<10^{-11}$）。

## 1. 逆动力学之外的两块拼图与物理直觉

RNEA 用两趟 $O(n)$ 扫掠漂亮地解决了逆动力学，但在物理仿真与全身控制中，工程师还每天面对另外两个高频诉求：其一，OCS/WBC 需要把关节空间的惯性矩阵显式投影到操作空间，必须拿到对称正定的质量阵 $M(q)$；其二，MuJoCo 或 Isaac Gym 等仿真引擎每毫秒都需要根据电机力矩 $\tau$ 前向积分，必须直接算出广义加速度 $\ddot q$。

这两件事背后藏着同一个核心物理对比——**“锁死下游”还是“放开下游”**：
- 如果我们把第 $i$ 关节的所有后代连杆焊接成一个**刚性整体**（CRBA 的做法），那么计算这个子树的惯性就成了简单的刚体叠加，沿祖先链往回投影即可一次拼出完整的 $M(q)$；
- 但如果我们只是想知道给定力矩下关节怎么加速（ABA 的做法），其实根本不需要拼出 $M(q)$！想象肩关节突然发力加速时，如果肘关节是**自由释放**的，小臂会顺势向后反摆、吸收掉一部分角动量冲击——肩部感受到的“表观自由惯量”一定**严格小于**肘关节焊死时的“锁定惯量”。这种“释放下游自由度降低上游表观惯量”的物理现象，在代数上恰好就是线性方程组的 **Schur 补消元**。

全篇完全沿用 [牛顿欧拉与 RNEA](牛顿欧拉与RNEA.md) 的 Featherstone 6D **角量在前**记号（$v=[\omega;\ v_O],\ f=[n;\ F]$），高频算子如下：

$$
\begin{aligned}
X_i &= \begin{bmatrix}R^T & 0 \\ -R^T[p]_\times & R^T\end{bmatrix}, \\
X_i^T &= \begin{bmatrix}R & [p]_\times R \\ 0 & R\end{bmatrix}, \\
\operatorname{crm}(v) &= \begin{bmatrix}[\omega]_\times & 0 \\ [v_O]_\times & [\omega]_\times\end{bmatrix}, \\
\operatorname{crf}(v) &= -\operatorname{crm}(v)^T.
\end{aligned}
$$

| 算法 | 已知输入 | 求解输出 | 串联复杂度 | 核心工程定位 |
|---|---|---|---|---|
| **RNEA** | $q, \dot q, \ddot q$ | 力矩 $\tau$、偏置 $h$ | $O(n)$ | 逆动力学前馈与重力/科氏补偿 |
| **CRBA** | $q$ | 质量阵 $M(q)$ | 最坏 $O(n^2)$ | 需要显式 $M$ 的 OSC / WBC 约束组装 |
| **ABA** | $q, \dot q, \tau$ | 加速度 $\ddot q$ | $O(n)$ | 高自由度无约束物理仿真引擎核心 |

下表汇总本篇引入的递归中间量（默认树形无闭链、无接触约束与单自由度理想关节；多自由度关节及有接触约束的扩展分别见 §3.2 与后文浮动基座章节）：

| 符号 | 维度 | 物理意义与单位 |
|---|---|---|
| $S_i$ | $6\times 1$ | 单自由度关节运动子空间轴 |
| $\mathcal{I}_i^C$ | $6\times 6$ | 锁定 $i$ 全部后代关节后的复合刚体空间惯量 |
| $\mathcal{I}_i^A,\ \bar{\mathcal{I}}_i$ | $6\times 6$ | 下游自由时的铰接体惯量、消元修正惯量 |
| $p_i^A,\ \bar p_i$ | $6\times 1$ | 铰接体偏置力旋量与消元后偏置力旋量 |
| $U_i,\ d_i,\ u_i$ | $6\times 1$, 标量, 标量 | ABA 消元中间量：$U_i = \mathcal{I}_i^A S_i$，$d_i$（$\mathrm{kg\cdot m^2}$），$u_i$（$\mathrm{N\cdot m}$） |
| $c_i,\ I_{a,i}$ | $6\times 1$, 标量 | 科氏偏置加速度 $\operatorname{crm}(v_i)S_i\dot q_i$ 与转子反射惯量（$\mathrm{kg\cdot m^2}$） |

## 2. CRBA：锁定子树组装显式质量阵 {: .derivation-heading }

### 2.1 复合刚体惯量 $\mathcal{I}_i^C$ 与合同上送

从总动能出发：$T = \frac{1}{2}\sum_{k=1}^{n} v_k^T \mathcal{I}_k v_k = \frac{1}{2}\dot q^T M(q)\dot q$。假设我们锁定除第 $i$ 关节外的所有关节，仅让第 $i$ 关节运动，此时连杆 $i$ 及其全部后代变成一块刚性整体随动。若子连杆 $j$ 随父连杆 $i$ 刚性运动（$v_j = X_j v_i$），其子树动能满足 $\frac{1}{2}v_j^T \mathcal{I}_j^C v_j = \frac{1}{2}v_i^T (X_j^T \mathcal{I}_j^C X_j) v_i$。

因此，==子树惯量向父坐标系聚合必须采用合同变换 $X_j^T (\cdot) X_j$==。按叶到根的逆拓扑顺序扫掠一遍（叶节点无子节点，起点 $\mathcal{I}_i^C = \mathcal{I}_i$），只需 $O(n)$ 耗时即可求得全部节点的**复合刚体空间惯量（Composite Rigid Body Inertia）**：

$$
\mathcal{I}_i^C = \mathcal{I}_i + \sum_{j \in \mathrm{children}(i)} X_j^T \mathcal{I}_j^C X_j . \tag{1}
$$

其中根节点复合惯量 $\mathcal{I}_0^C$ 就是将整台机器人锁死在当前姿态下的整体 6D 惯量。

### 2.2 单位加速度回传填列与 $O(n^2)$ 来源

拿到每棵锁定子树的惯量 $\mathcal{I}_i^C$ 后，考虑动力学方程 $M\ddot q + h = \tau$ 在零速、零重力（$h=0$）下的特例：令 $\ddot q = e_i$（仅第 $i$ 关节单位加速），则力矩向量 $\tau = M e_i$ 恰是质量阵 $M$ 的第 $i$ 列。

物理上，让第 $i$ 棵锁定子树以空间加速度 $S_i$ 加速所需的力旋量为 $F = \mathcal{I}_i^C S_i$；把这份力旋量沿祖先链逐级乘以 $X_m^T$ 往基座回传，并在沿途每个祖先关节 $k$ 上向其运动轴 $S_k$ 投影，直接填出上/下三角对称矩阵的所有非零元素：

$$
\begin{aligned}
F &= \mathcal{I}_i^C S_i, & M_{ii} &= S_i^T F, \\
F &\leftarrow X_m^T F\ \text{（沿祖先链上送至祖先 } k\text{）}, \\
M_{ki} &= S_k^T F, & M_{ik} &= M_{ki} .
\end{aligned}\tag{2}
$$

对于无分支的串联机械臂，第 $i$ 关节的祖先链长度为 $i$，总步数为 $\sum_{i=1}^n i = n(n+1)/2$，这正是 CRBA 最坏复杂度为 $O(n^2)$ 的由来（树形分支多时祖先链变短，计算更快；流程见图 1）。

![CRBA 两步：子树聚合与祖先链回传](../../assets/figures/crbaaba_subtree_ancestor.svg)

*图 1　CRBA 算法两步走：自叶向根累加复合惯量 $\mathcal{I}_i^C$（左），沿祖先链逐级回传力旋量填列 $M(q)$（右）*

??? derivation "完整推导：CRBA 动能聚合合同变换与祖先链回传填列"
    **步骤 1｜运动链传递记号与复合刚体惯量 $\mathcal{I}_i^C$（导出式 (1)）**：

    对节点 $j$ 及其父节点 $p(j)$，空间速度变换矩阵 $X_j$ 将父系速度映至子系（$v_j = X_j v_{p(j)}$）。记 $X_{m\to a}$ 为从祖先 $a$ 到后代 $m$ 的合成运动变换（单步时 $X_{j\to p(j)} = X_j$，跨级满足 $X_{m\to k} = X_{m\to i} X_{i\to k}$）。由虚功率不变性 $f_a^T v_a = f_m^T v_m = f_m^T X_{m\to a} v_a$，将力旋量从 $m$ 回传至祖先 $a$ 必须使用转置 $X_{m\to a}^T$。

    记以连杆 $i$ 为根的子树为 $\mathcal{S}_i$。当锁定 $\mathcal{S}_i$ 内部所有后代关节时，子树内任意连杆 $m \in \mathcal{S}_i$ 均随 $i$ 刚性运动，满足 $v_m = X_{m\to i} v_i$。将子树总动能合并为关于 $v_i$ 的二次型：

    $$
    T_{\mathcal{S}_i}
    = \frac{1}{2}\sum_{m\in\mathcal{S}_i} v_m^T \mathcal{I}_m v_m
    = \frac{1}{2}v_i^T \Big(\sum_{m\in\mathcal{S}_i} X_{m\to i}^T \mathcal{I}_m X_{m\to i}\Big) v_i
    = \frac{1}{2}v_i^T \mathcal{I}_i^C v_i
    $$

    按子节点 $j\in\mathrm{children}(i)$ 分解 $\mathcal{S}_i = \{i\} \cup \bigcup_j \mathcal{S}_j$，并利用 $X_{m\to i} = X_{m\to j} X_j$，即得逆拓扑递归式 (1)：

    $$
    \mathcal{I}_i^C = \mathcal{I}_i + \sum_{j\in\mathrm{children}(i)} X_j^T \mathcal{I}_j^C X_j
    $$

    **步骤 2｜总动能二次型展开证明祖先链填列公式（式 (2)）**：

    对开链树上任意连杆 $m$，其空间速度为祖先链（记 $a\preceq m$ 表示 $a$ 是 $m$ 的祖先或 $m$ 本身）各关节速度的叠加：$v_m = \sum_{a\preceq m} X_{m\to a} S_a \dot q_a$。将其代入整机总动能：

    $$
    T = \frac{1}{2}\sum_{m=1}^n v_m^T \mathcal{I}_m v_m
    = \frac{1}{2}\sum_{k=1}^n \sum_{i=1}^n \dot q_k \dot q_i
    \Big(\sum_{m:\, k\preceq m,\, i\preceq m} S_k^T X_{m\to k}^T \mathcal{I}_m X_{m\to i} S_i\Big)
    $$

    与广义动能 $T = \frac{1}{2}\dot q^T M(q)\dot q$ 逐项比对系数，分为两种拓扑情形：

    - **分支无关情形**：若关节 $k$ 与 $i$ 分处不同树枝（互不为祖先），则不存在同时以 $k, i$ 为祖先的连杆 $m$，求和集合为空，故 $M_{ki}(q) \equiv 0$。
    - **祖先耦合情形**：若 $k$ 是 $i$ 的祖先（$k \preceq i$），则“同时以后代包含 $k$ 与 $i$”的连杆集合恰好是子树 $\mathcal{S}_i$。提取组合变换 $X_{m\to k}^T = X_{i\to k}^T X_{m\to i}^T$ 移出求和号：

    $$
    \begin{aligned}
    M_{ki}
    &= \sum_{m\in\mathcal{S}_i} S_k^T X_{i\to k}^T X_{m\to i}^T \mathcal{I}_m X_{m\to i} S_i \\
    &= S_k^T X_{i\to k}^T \Big(\sum_{m\in\mathcal{S}_i} X_{m\to i}^T \mathcal{I}_m X_{m\to i}\Big) S_i
    = S_k^T X_{i\to k}^T \mathcal{I}_i^C S_i
    \end{aligned}
    $$

    令 $F = \mathcal{I}_i^C S_i$，沿祖先链每向上退一步执行 $F \leftarrow X_m^T F$ 并在关节 $k$ 处做内积 $M_{ki} = S_k^T F$，即同步实现上式与对称填充 $M_{ik} = M_{ki}$（已由 `test_aba_projection_nullspace_armature_and_3r` 在 3R 链上校验 $\frac{1}{2}\dot q^T M_{\mathrm{CRBA}}\dot q = \frac{1}{2}\sum v_m^T\mathcal{I}_m v_m$）。

### 2.3 树形分支稀疏性：为什么四足腿间耦合恒为零

式 (2) 的回传路径仅经过当前关节的祖先，这立刻推导出一条**与姿态无关的结构定理**：==若关节 $i$ 与关节 $j$ 在运动学树上互不为祖先（分处不同分支），则 $M_{ij}(q) \equiv 0$==。

以 18 自由度浮动基座四足机器人为例（基座 6 维虚拟关节在树根，4 条 3-DOF 腿挂在基座下），其质量阵天然呈现经典的**箭头型块稀疏结构**（图 2）：基座块与 4 条腿均有耦合，但 4 条腿之间的 $3\times 3$ 交叉子块全为严格零块。现代动力学库（如 Pinocchio）的稀疏 $LDL^T$ 分解正是借助该结构大幅削减 WBC 求解耗时的。

![四足 18 自由度质量阵箭头型块稀疏](../../assets/figures/crbaaba_arrowhead_sparsity.svg)

*图 2　18 自由度四足质量矩阵的箭头型块稀疏分布：不同腿关节互不为祖先，交叉惯性耦合严格为零*

## 3. ABA：释放下游关节的 Schur 消元 {: .derivation-heading }

虽然 CRBA 组装 $M(q)$ 很高效，但如果仿真的目标只是给定 $\tau$ 求 $\ddot q$，再对 $M$ 做一次 $O(n^3)$（或稀疏填充）分解仍显得不够极致。**铰接体算法（Articulated Body Algorithm, ABA）** 反其道而行之：不再锁死下游，而是释放所有下游关节，把它们的未知加速度沿树从叶到根逐级消元，从而将正动力学彻底降维至 $O(n)$。

### 3.1 二连杆物理直觉：为什么自由表观惯量更小

记净力矩 $w = \tau - h$。在二连杆方程 $M_{11}\ddot q_1 + M_{12}\ddot q_2 = w_1$、$M_{21}\ddot q_1 + M_{22}\ddot q_2 = w_2$ 中，从第二式解出 $\ddot q_2 = M_{22}^{-1}(w_2 - M_{21}\ddot q_1)$ 并回代第一式，立即得到只含 $\ddot q_1$ 的等效方程：

$$
\bigl(M_{11} - M_{12}M_{22}^{-1}M_{21}\bigr)\ddot q_1 = w_1 - M_{12}M_{22}^{-1}w_2 . \tag{3}
$$

括号里的矩阵正是代数上的 **Schur 补**。由于 $M \succ 0$，减去的修正项 $M_{12}M_{22}^{-1}M_{21} \succeq 0$ 必然半正定，因此**肩部面对自由肘关节的表观惯量一定不超过锁死肘关节时的惯量 $M_{11}$**（如 §5 算例中从 $0.4700$ 降至 $0.4167\ \mathrm{kg\cdot m^2}$，见图 3）。自由小臂顺势后摆的动作分担了部分载荷，ABA 正是把这一步消元推广到 6D 运动学树的每一级。

![锁定惯量与自由铰接惯量对比](../../assets/figures/crbaaba_locked_vs_free.svg)

*图 3　同一 2R 直角构型施加相同肩力矩 $1\ \mathrm{N\cdot m}$：锁定肘关节表观惯量为 $0.4700$（左），释放肘关节后小臂反摆使肩部表观惯量降至 $0.4167$（右）*

### 3.2 单连杆 6D Schur 消元：归纳闭包推导

沿树用数学归纳法：假设连杆 $i$ 下游全部后代已完成消元，则连杆 $i$ 及其下游构成的“铰接体”对外只通过父关节力旋量 $f_i$ 体现出仿射关系：

$$
f_i = \mathcal{I}_i^A a_i + p_i^A .
$$

（归纳起点为叶节点：无后代可消，直接取 $\mathcal{I}_i^A = \mathcal{I}_i$、$p_i^A = \operatorname{crf}(v_i)\mathcal{I}_i v_i - f_{\mathrm{ext},i}$。）

把连杆加速度拆为“父连杆传导部分”与“本关节未知加速度”之和：$a_i = a_i' + S_i\ddot q_i$（其中 $a_i' = X_i a_{p(i)} + c_i$，$c_i = \operatorname{crm}(v_i)S_i\dot q_i$）。将其代入铰接体方程并左乘 $S_i^T$，利用关节力矩投影 $S_i^T f_i = \tau_i$：

$$
\tau_i = \bigl(S_i^T \mathcal{I}_i^A S_i\bigr)\ddot q_i + S_i^T \mathcal{I}_i^A a_i' + S_i^T p_i^A .
$$

定义中间量 $U_i = \mathcal{I}_i^A S_i$、标量轴向等效惯量 $d_i = S_i^T U_i + I_{a,i} > 0$（注入转子反射惯量 $I_{a,i}$ 的物理推导见 §3.4）以及有效关节净力矩 $u_i = \tau_i - S_i^T p_i^A$，直接解出本关节加速度关于 $a_i'$ 的表达：

$$
\ddot q_i = d_i^{-1}\bigl(u_i - U_i^T a_i'\bigr) . \tag{4}
$$

（注：对于浮动基座的 6 自由度虚拟根或 3 自由度球关节，运动子空间 $S_i$ 变为 $6\times k$ 矩阵，此时 $d_i$ 升维为 $k\times k$ 对称正定矩阵，式 (4) 变为求解 $k$ 阶线性方程组，切勿逐通道硬套标量除法。）

将式 (4) 代回 $f_i = \mathcal{I}_i^A a_i' + U_i \ddot q_i + p_i^A$，彻底消去未知的 $\ddot q_i$：

$$
\begin{aligned}
f_i &= \underbrace{\bigl(\mathcal{I}_i^A - U_i d_i^{-1} U_i^T\bigr)}_{\bar{\mathcal{I}}_i} a_i' + \bigl(p_i^A + U_i d_i^{-1} u_i\bigr) \\
&= \bar{\mathcal{I}}_i X_i a_{p(i)} + \underbrace{\bigl(p_i^A + \bar{\mathcal{I}}_i c_i + U_i d_i^{-1} u_i\bigr)}_{\bar p_i}.
\end{aligned}\tag{5}
$$

式 (5) 中的 $\bar{\mathcal{I}}_i$ 即为空间向量版的 **Schur 补**（当 $I_{a,i}=0$ 时严格满足 $\bar{\mathcal{I}}_i S_i = 0$，表示沿着本关节轴 $S_i$ 方向的运动已被完全“放行”，不再向上游传递刚性阻抗）。随后用 $X_i^T$ 把 $f_i$ 传回父连杆累加 $\mathcal{I}_{p(i)}^A \mathrel{+}= X_i^T \bar{\mathcal{I}}_i X_i$ 与 $p_{p(i)}^A \mathrel{+}= X_i^T \bar p_i$，父节点保持同形式方程，归纳严格闭合！

??? derivation "完整推导：ABA 6D 铰接体 Schur 补归纳闭包与零阻抗证明"
    **步骤 1｜运动学分解、转子反射惯量并入与 $\ddot q_i$ 求解（导出式 (4)）**：

    假设连杆 $i$ 的下游后代已完成消元，满足铰接体仿射关系 $f_i = \mathcal{I}_i^A a_i + p_i^A$。将空间加速度分解为由父系传导的已知偏置项 $a_i' := X_i a_{p(i)} + c_i$（其中 $c_i = \operatorname{crm}(v_i)S_i\dot q_i$）与本关节未知加速项：

    $$
    a_i = a_i' + S_i\ddot q_i
    $$

    在计入电机转子反射惯量 $I_{a,i} = I_{r,i}N_i^2$ 时，电机施加于关节轴的总驱动力矩同时平衡子树刚体广义力 $S_i^T f_i$ 与转子加速惯性矩 $I_{a,i}\ddot q_i$，即 $\tau_i = S_i^T f_i + I_{a,i}\ddot q_i$。将 $f_i = \mathcal{I}_i^A(a_i' + S_i\ddot q_i) + p_i^A$ 代入：

    $$
    \tau_i = \big(S_i^T \mathcal{I}_i^A S_i + I_{a,i}\big)\ddot q_i + S_i^T\mathcal{I}_i^A a_i' + S_i^T p_i^A
    $$

    定义 $U_i := \mathcal{I}_i^A S_i$、轴向等效惯量 $d_i := S_i^T U_i + I_{a,i} > 0$（由后文 $\mathcal{I}_i^A \succ 0$ 及 $I_{a,i} \ge 0$ 保证严格正定）与净力矩 $u_i := \tau_i - S_i^T p_i^A$。移项即得 $\ddot q_i = d_i^{-1}(u_i - U_i^T a_i')$。

    **步骤 2｜回代消去 $\ddot q_i$ 导出 $(\bar{\mathcal{I}}_i, \bar p_i)$ 与归纳闭包（导出式 (5)）**：

    将 $\ddot q_i = d_i^{-1}(u_i - U_i^T a_i')$ 代回 $f_i = \mathcal{I}_i^A a_i' + U_i\ddot q_i + p_i^A$，合并含 $a_i'$ 的线性项与常数偏置项：

    $$
    \begin{aligned}
    f_i
    &= \mathcal{I}_i^A a_i' + U_i d_i^{-1}(u_i - U_i^T a_i') + p_i^A \\
    &= \big(\mathcal{I}_i^A - U_i d_i^{-1} U_i^T\big)a_i' + \big(p_i^A + U_i d_i^{-1}u_i\big)
    \end{aligned}
    $$

    记 $\bar{\mathcal{I}}_i := \mathcal{I}_i^A - U_i d_i^{-1} U_i^T$ 并代入 $a_i' = X_i a_{p(i)} + c_i$：

    $$
    f_i = \bar{\mathcal{I}}_i X_i a_{p(i)} + \underbrace{\big(p_i^A + \bar{\mathcal{I}}_i c_i + U_i d_i^{-1}u_i\big)}_{\bar p_i}
    $$

    对父连杆 $p(i)$ 列写牛顿-欧拉平衡，将所有子连杆的反作用力旋量通过 $X_i^T$ 回传累加：

    $$
    \begin{aligned}
    \mathcal{I}_{p(i)}^A
    &= \mathcal{I}_{p(i)} + \sum_{i\in\mathrm{children}(p(i))} X_i^T \bar{\mathcal{I}}_i X_i \\
    p_{p(i)}^A
    &= \operatorname{crf}(v_{p(i)})\mathcal{I}_{p(i)} v_{p(i)} - f_{\mathrm{ext},p(i)} + \sum_{i\in\mathrm{children}(p(i))} X_i^T \bar p_i
    \end{aligned}
    $$

    由此 $f_{p(i)} = \mathcal{I}_{p(i)}^A a_{p(i)} + p_{p(i)}^A$ 保持完全同构形式，数学归纳法从叶到根严格闭合。

    **步骤 3｜零阻抗性质 $\bar{\mathcal{I}}_i S_i = 0$ 与含 `armature` 推广**：

    直接右乘关节轴 $S_i$（单自由度时 $U_i^T S_i = S_i^T U_i$）：

    $$
    \bar{\mathcal{I}}_i S_i
    = \mathcal{I}_i^A S_i - U_i d_i^{-1}(U_i^T S_i)
    = U_i \Big(1 - \frac{S_i^T U_i}{S_i^T U_i + I_{a,i}}\Big)
    = \frac{I_{a,i}}{d_i} U_i
    $$

    当无转子反射惯量（$I_{a,i} = 0$）时，$\bar{\mathcal{I}}_i S_i = 0$ 严格成立，说明自由关节轴完全不向上游传递刚性阻抗；当存在转子反射惯量（$I_{a,i} > 0$）时，仅余衰减后的转子耦合比例 $\frac{I_{a,i}}{d_i} U_i$ 传向上游。

    **步骤 4｜半正定性 $\bar{\mathcal{I}}_i \succeq 0$ 归纳证明**：

    叶节点物理空间惯量 $\mathcal{I}_i \succ 0$。归纳假设 $\mathcal{I}_i^A \succ 0$，则由加权 Cauchy-Schwarz 不等式，对任意 6D 向量 $z\in\mathbb{R}^6$ 与 $S_i$ 有：

    $$
    (z^T U_i)^2
    = (z^T \mathcal{I}_i^A S_i)^2
    \le (z^T \mathcal{I}_i^A z)\,(S_i^T \mathcal{I}_i^A S_i)
    \le d_i\,(z^T \mathcal{I}_i^A z)
    $$

    其中最后一步利用了 $d_i = S_i^T \mathcal{I}_i^A S_i + I_{a,i} \ge S_i^T \mathcal{I}_i^A S_i > 0$。于是：

    $$
    z^T \bar{\mathcal{I}}_i z = z^T \mathcal{I}_i^A z - \frac{(z^T U_i)^2}{d_i} \ge 0
    $$

    故 $\bar{\mathcal{I}}_i \succeq 0$（对一般 $k$ 维关节矩阵 $d_i = S_i^T \mathcal{I}_i^A S_i + I_{a,i} \succ 0$ 同理由 Schur 补半正定性成立），进而合同变换 $X_i^T \bar{\mathcal{I}}_i X_i \succeq 0$，保证父节点 $\mathcal{I}_{p(i)}^A \succ 0$ 沿整棵树恒成立（已由 `test_aba_projection_nullspace_armature_and_3r` 在 3R 链上校验 $\bar{\mathcal{I}}_i S_i = 0$、$\lambda_{\min}(\bar{\mathcal{I}}_i) \ge 0$ 及含 `armature` 等价性）。

### 3.3 ABA 三趟 $O(n)$ 扫掠流水线

与 RNEA 一样，重力通过第三趟的基座虚拟向上加速度 $a_0 = [0_{3\times 1};\ -g_0]$ 统一注入（切勿在第一趟 $p_i^A$ 中重复扣除重力，三趟扫掠流程见图 4）：

1. **第一趟（根 $\to$ 叶）**：正向更新速度 $v_i = X_i v_{p(i)} + S_i\dot q_i$ 与科氏偏置 $c_i = \operatorname{crm}(v_i)S_i\dot q_i$；初始化 $\mathcal{I}_i^A = \mathcal{I}_i,\ p_i^A = \operatorname{crf}(v_i)\mathcal{I}_i v_i - f_{\mathrm{ext},i}$。
2. **第二趟（叶 $\to$ 根）**：反向按式 (5) 计算并存储 $U_i, d_i, u_i$，用消元后惯量 $\bar{\mathcal{I}}_i$ 和 $\bar p_i$ 向父连杆累加（注意绝不可误用未消元的 $\mathcal{I}_i^A$）。
3. **第三趟（根 $\to$ 叶）**：以 $a_0 = [0_{3\times 1};\ -g_0]$ 起步，顺次算出传导加速度 $a_i' = X_i a_{p(i)} + c_i$，利用第二趟缓存直接按式 (4) 算得 $\ddot q_i$ 并合成 $a_i = a_i' + S_i\ddot q_i$ 下传。

![ABA 三趟扫掠流水线](../../assets/figures/crbaaba_three_pass.svg)

*图 4　ABA 三趟 $O(n)$ 流水线：正向传速度、反向做 Schur 消元、再正向回代加速度*

### 3.4 电机转子反射惯量 `armature` 的平方放大效应

工程落地仿真时最容易让高频控制器“炸机”的隐蔽陷阱，就是忽略高减速比电机的转子反射惯量。电机转子惯量 $I_{r,i}$ 虽小（常仅 $10^{-4}\ \mathrm{kg\cdot m^2}$ 量级），但经过减速比 $N_i$ 放大后，转子自转动能为：

$$
T_{\mathrm{rotor},i} = \frac{1}{2} I_{r,i} (N_i \dot q_i)^2 = \frac{1}{2}\underbrace{\bigl(I_{r,i} N_i^2\bigr)}_{I_{a,i}} \dot q_i^2 . \tag{6}
$$

当采用 $N = 100$ 的谐波减速器时，放大系数达 $N^2 = 10^4$ 倍，使 $I_a = 1.0\ \mathrm{kg\cdot m^2}$ 往往反超整根机械臂连杆惯量！在全书三套算法中，反射惯量仅改写对角/标量项且必须三处同步（图 5）：CRBA 注入 $M_{ii}^{\mathrm{eff}} = M_{ii} + I_{a,i}$；ABA 注入 $d_i = S_i^T U_i + I_{a,i}$；RNEA 注入 $\tau_i$ 的 $+I_{a,i}\ddot q_i$。（仅在低减速比准直驱关节中其影响才相对温和。）

![转子反射惯量放大与注入位置](../../assets/figures/crbaaba_armature.svg)

*图 5　反射惯量 $I_a = I_r N^2$ 的平方级放大与在 CRBA / ABA 中的精确注入点*

## 4. 复杂度对比、算法选型与下游衔接

在无接触、无闭链的树形开链上，==**ABA 直接输出的 $\ddot q$ 与通过 CRBA 拼装求逆得到的 $M_{\mathrm{CRBA}}^{-1}(\tau - h)$ 在数学上严格等价**==，差别仅在于计算复杂度与访存常数因子：

| 算法路线 | 渐近复杂度 | 核心产物 | 选型边界与经验指南 |
|---|---|---|---|
| **CRBA + 稠密/稀疏分解** | $O(n^2) + O(n^3)$（稠密） | 显式 $M(q)$ 与 $\ddot q$ | 需显式质量阵的 OSC / WBC 首选；低自由度（如 $n\le 12$）时访存极优 |
| **ABA 铰接体算法** | $O(n)$ | 直接求得 $\ddot q$ | 高自由度（如 $n\ge 18$ 人形/四足）无约束正动力学仿真首选 |

需要提醒的是，“$n \le 12$ 选 CRBA、$n \ge 18$ 选 ABA”只是基于 6D 运算常数因子与缓存局部性的**工程经验区间**而非数学定理——若充分结合图 2 稀疏 $LDL^T$ 分解，CRBA 的实际交叉点还会后移（量级对比见图 6）。

![复杂度量级示意](../../assets/figures/crbaaba_complexity.svg)

*图 6　计算复杂度量级示意（纵轴对数尺度，非实机基准测试）：高自由度下线性 $O(n)$ ABA 与超线性 CRBA+分解的增长趋势差异*

打通这一步后，浮动基座与全身控制的大门随之敞开：将 6 自由度浮动基座视作树根虚拟关节，CRBA 的 $18\times 18$ 块稀疏 $M(q)$ 与 RNEA 的偏置项 $h$ 构成 [浮动基座全身动力学](../5.浮动基座与接触动力学/浮动基座全身动力学.md) WBC-QP 的骨架；而将 CRBA 根节点复合刚体惯量 $\mathcal{I}_0^C$ 投影至整机总质心并忽略腿部相对动量，则正是下一篇 [单刚体动力学 SRBD](../5.浮动基座与接触动力学/单刚体动力学SRBD.md) 与 [质心动力学与 CMM](../5.浮动基座与接触动力学/质心动力学与CMM.md) 的物理源头。

## 5. 2R 直角构型全流程数值复算

继续沿用统一 2R 参数（$L_1=0.5\ \mathrm{m},\ L_2=0.4\ \mathrm{m},\ m_1=2\ \mathrm{kg},\ m_2=1\ \mathrm{kg}$，质心在中点，$g=0$，零速，直角构型 $q=[0, \pi/2]^T$，不含反射惯量 $I_a=0$），平面运动采用 $[\omega_z, v_x, v_y]^T$ 排序与关节轴 $S=[1,0,0]^T$：

**步骤 1｜空间惯量与运动变换**：平面连杆空间惯量左上角为绕关节原点转动惯量 $\frac{1}{3}m_i L_i^2$，变换矩阵 $X_2$ 由相对转角 $90^\circ$ 与原点偏移 $(0.5, 0)$ 构造：

$$
\begin{aligned}
\mathcal{I}_1 &= \begin{bmatrix}0.1666667 & 0 & 0.5 \\ 0 & 2 & 0 \\ 0.5 & 0 & 2\end{bmatrix}, \\
\mathcal{I}_2 &= \begin{bmatrix}0.0533333 & 0 & 0.2 \\ 0 & 1 & 0 \\ 0.2 & 0 & 1\end{bmatrix}, \\
X_2 &= \begin{bmatrix}1 & 0 & 0 \\ 0.5 & 0 & 1 \\ 0 & -1 & 0\end{bmatrix}.
\end{aligned}
$$

**步骤 2｜CRBA 锁定组装**：计算合同变换与复合刚体惯量：

$$
\begin{aligned}
X_2^T \mathcal{I}_2 X_2 &= \begin{bmatrix}0.3033333 & -0.2 & 0.5 \\ -0.2 & 1 & 0 \\ 0.5 & 0 & 1\end{bmatrix}, \\
\mathcal{I}_1^C &= \mathcal{I}_1 + X_2^T \mathcal{I}_2 X_2 = \begin{bmatrix}0.47 & -0.2 & 1 \\ -0.2 & 3 & 0 \\ 1 & 0 & 3\end{bmatrix}.
\end{aligned}
$$

投影得出 $M = \begin{bmatrix}0.47 & 0.0533333 \\ 0.0533333 & 0.0533333\end{bmatrix}\ \mathrm{kg\cdot m^2}$。锁定肘部施加肩力矩 $1\ \mathrm{N\cdot m}$ 时，肩角加速度为 $1/0.47 = 2.12766\ \mathrm{rad/s^2}$。

**步骤 3｜ABA 第二趟消元**：零速零重力下 $u_2=\tau_2=0,\ U_2=\mathcal{I}_2 S=[0.0533333, 0, 0.2]^T,\ d_2=0.0533333$。按式 (5) 计算 Schur 补：

$$
\begin{aligned}
\bar{\mathcal{I}}_2 &= \mathcal{I}_2 - \frac{U_2 U_2^T}{d_2} = \begin{bmatrix}0 & 0 & 0 \\ 0 & 1 & 0 \\ 0 & 0 & 0.25\end{bmatrix}, \\
\mathcal{I}_1^A &= \mathcal{I}_1 + X_2^T \bar{\mathcal{I}}_2 X_2 = \begin{bmatrix}0.4166667 & 0 & 1 \\ 0 & 2.25 & 0 \\ 1 & 0 & 3\end{bmatrix}.
\end{aligned}
$$

可见 $\bar{\mathcal{I}}_2$ 首行首列严格归零（肘关节旋转自由放行），而肩部自由表观惯量 $d_1 = 0.4166667\ \mathrm{kg\cdot m^2}$ 与式 (3) Schur 补 $0.47 - 0.0533333^2/0.0533333 = 0.4166667$ 精确吻合！

**步骤 4｜ABA 第三趟回代**：输入 $\tau = [1, 0]^T\ \mathrm{N\cdot m}$，由式 (4) 解出 $\ddot q_1 = 1/0.4166667 = 2.4\ \mathrm{rad/s^2}$；传导加速度 $a_2' = X_2 S \ddot q_1 = [2.4, 1.2, 0]^T$；再解 $\ddot q_2 = -U_2^T a_2'/d_2 = -2.4\ \mathrm{rad/s^2}$。与 $M^{-1}\tau = [2.4, -2.4]^T$ 完全一致（全流程数值对照见图 7）。

![2R 算例流水线](../../assets/figures/crbaaba_2r_worked.svg)

*图 7　2R 直角算例数值流水线：清晰对照锁定惯量 $0.47$、Schur 消元自由惯量 $0.4167$ 以及与 $M^{-1}\tau$ 严格吻合的加速度 $(2.4, -2.4)$*

`code/dynamics/test_rigid_body_dynamics.py` 已通过全部数值验证（包括 15 组随机含重力非零速状态下 ABA 与 $M_{\mathrm{CRBA}}^{-1}(\tau - h)$ 的双精度一致性测试，容差 $<10^{-11}$）。跨引擎对标 Pinocchio / MuJoCo 时的 `armature`、`ctrl` vs `qfrc_applied` 与缓存复制规范见 [Pinocchio 与 MuJoCo 与 IsaacLab 跨引擎对齐](../../08_机器人工程与系统实现/4.仿真平台与跨引擎验证/Pinocchio与MuJoCo与IsaacLab跨引擎对齐.md)。

## 6. 工程红线与自测

!!! warning "CRBA 与 ABA 六条高频工程红线"
    1. **高减速比模型漏填 `armature`**：$I_r N^2$ 漏入 CRBA 对角块与 ABA 分母 $d_i$ 会让仿真加速度虚高数倍。
    2. **运动变换 $X$ 与力变换 $X^T$ 写反**：力旋量与惯量上送均用转置 $X^T$，反写直接破坏 $M(q)$ 对称性。
    3. **混用局部量 $u_i$ 与净力矩 $w = \tau - h$**：$u_i = \tau_i - S_i^T p_i^A$ 已经包含下游消元偏移，不是整机净力矩分量。
    4. **ABA 第二趟误累加未消元的 $\mathcal{I}_i^A$**：必须累加已消去关节轴阻抗的 $\bar{\mathcal{I}}_i$，否则算法静默退化为锁定惯量。
    5. **把无约束 ABA 误用于含足地接触或闭链系统**：遇到地面接触或闭链约束，必须转入带约束乘子的全身动力学求解。
    6. **重力重复注入**：基座虚拟加速度 $a_0=[0;\ -g_0]$ 与偏置力减重力只能二选一。

### 自测题

1. 依据功率不变性 $f_A^T v_A = f_B^T v_B$ 与 $v_B = {}^B X_A v_A$，证明力旋量回传变换必然是 $({}^B X_A)^T$。
2. 为什么 18 自由度四足质量阵 $M(q)$ 中四条腿的关节交叉块严格为零？打乱关节编号顺序会改变这一本质吗？
3. 在 2R 直角构型施加 $\tau=[1,0]^T$ 时，为何释放肘关节后的肩加速度 $2.4$ 大于锁死肘关节的 $2.128\ \mathrm{rad/s^2}$？
4. 为什么低自由度下 CRBA+分解并不比 ABA 慢，而高自由度下 $O(n)$ ABA 会胜出？经验阈值是否绝对？
5. 若某关节电机转子惯量 $I_r = 2\times 10^{-4}\ \mathrm{kg\cdot m^2}$、减速比 $N = 50$，折算反射惯量是多少？应加在 CRBA 与 ABA 的哪个位置？

??? example "参考解析"
    - **第 1 题**：$f_A^T v_A = f_B^T({}^B X_A v_A) = \bigl(({}^B X_A)^T f_B\bigr)^T v_A$ 对所有虚速度 $v_A$ 均成立，故 $f_A = ({}^B X_A)^T f_B$。
    - **第 2 题**：式 (2) 力旋量仅沿着树状祖先链向根回传，不同腿分支互不为祖先、无传力路径，交叉块恒为零；改变编号顺序仅置换矩阵行列外观，不改变树的拓扑祖先关系。
    - **第 3 题**：锁定时需带动小臂刚性同步加速，表观惯量为 $M_{11}=0.47$；释放肘关节后小臂顺势产生 $-2.4\ \mathrm{rad/s^2}$ 反向甩摆抵消部分反作用，表观惯量由 Schur 补降至 $0.4167$，同力矩下加速更快。
    - **第 4 题**：ABA 单节点 6D 矩阵消元常数因子较大，低 $n$ 时 $O(n^3)$ 稠密分解绝对计算量微不足道且访存连续；高 $n$ 时三次项起主导作用。具体交叉点取决于 CPU 缓存与稀疏分解实现，仅为经验区间而非定理。
    - **第 5 题**：$I_a = I_r N^2 = 2\times 10^{-4}\times 50^2 = 0.5\ \mathrm{kg\cdot m^2}$；在 CRBA 中叠加至对角元 $M_{ii}$，在 ABA 中叠加至第二趟轴向分母 $d_i = S_i^T U_i + I_{a,i}$。

## 7. 参考资料

- Featherstone, R. *Rigid Body Dynamics Algorithms*. Springer, 2008.
- Featherstone, R., Orin, D. E. "Robot dynamics: equations and algorithms." *Proc. IEEE ICRA*, 2000.
- Carpentier, J., et al. "Pinocchio: fast forward and inverse dynamics for poly-articulated systems." *JOSS*, 2019.
