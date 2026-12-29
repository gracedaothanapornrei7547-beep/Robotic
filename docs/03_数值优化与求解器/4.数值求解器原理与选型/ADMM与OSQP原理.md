# ADMM 变量分裂与 OSQP 求解器原理

!!! abstract "本章定位"
    - **核心问题**：如何在 500 Hz 四足 Convex MPC 或 SQP 内层求解中，避免每次迭代都随激活约束重新分解 KKT 矩阵，实现“一次稀疏分解 + 极低成本交替迭代 + 可信双残差停机”？
    - **前置基础**：[标准 QP 与 KKT 条件](../2.凸优化与二次规划/标准QP与KKT条件.md)、[NLP 与 SQP 序列二次规划](../3.非线性规划与轨迹优化/NLP与SQP序列二次规划.md)。
    - **下游去向**：当一阶分裂的尾速无法满足长时域病态或高精度需求时，衔接二阶路线 [内点法 IPM 与主动集法对比](内点法IPM与主动集法对比.md)；控制端直接服务于 [Convex MPC](../../05_控制理论与算法/7.模型预测控制/Convex_MPC.md)。
    - **验证脚本**：`code/optimization/test_optimization_solvers.py`（`test_admm_scalar_qp`、`test_osqp_quasi_definite_kkt_ruiz_farkas`）。

在四足机器人的 500 Hz Convex MPC 中，每 2 ms 必须解完一个包含百余个变量、耦合了线性动力学等式与摩擦锥区间约束的凸 QP。若采用传统的二阶内点法，每次迭代都会因为松弛变量的变化而改变海森对角权阵，迫使求解器反复重做稀疏矩阵分解——在嵌入式算力下，这种重分解的耗时往往直接吃掉大半个控制周期。

开源求解器 **OSQP** 之所以迅速统治了中等精度、定常结构凸 MPC 市场，核心在于它采用的<span class="ekf-key">交替方向乘子法（ADMM）</span>算子分裂机制：==把耦合在一起的“二次型线性系统”与“非光滑区间硬约束”拆给两个独立变量分担，使得稀疏矩阵在固定罚参数下只需分解一次，循环体内每轮只剩极廉价的三角回代与逐分量截断==。下文从纯罚函数的病态困境出发，完整推导 OSQP 的数学内核与工业加速套件。

## 1. 为什么不用纯罚函数：从二次罚到增广拉格朗日（ALM）

直接构造一个无约束替代函数去逼近等式约束 $\min_U f(U)\ \text{s.t.}\ c(U)=0$（$U\in\mathbb{R}^n$，$c\in\mathbb{R}^m$），最朴素的做法是纯二次罚函数：

$$
P_\rho(U)=f(U)+\frac{\rho}{2}\|c(U)\|_2^2,\qquad \rho>0.
$$

其驻点条件为 $\nabla f(U)+\rho J_c^T c(U)=0$。将其与真解的 KKT 条件 $\nabla f(U^*)+J_c^T\lambda^*=0$ 对照：若在解邻域近似认为 $\nabla f(U)\approx\nabla f(U^*)$，立即得出 $J_c^T(\rho\, c(U)-\lambda^*)\approx 0$，即残留的约束违背量约为 $c(U)\approx\lambda^*/\rho$。只要最优乘子 $\lambda^*\ne0$，有限罚系数 $\rho$ 下就**永远无法消除约束违背**；若强行令 $\rho\to\infty$ 硬压违背，目标海森 $H+\rho J_c^T J_c$ 的条件数又会同步爆炸至数值病态。

**增广拉格朗日法（ALM）** 通过在二次罚项上重新引入显式乘子项，同时兼得了良态条件数与零违背：

$$
\mathcal{L}_\rho(U,\lambda)=f(U)+\lambda^T c(U)+\frac{\rho}{2}\|c(U)\|_2^2.
$$

驻点方程变为 $\nabla f(U)+J_c^T(\lambda+\rho\, c(U))=0$。随着外层乘子经对偶上升 $\lambda^{j+1}=\lambda^j+\rho\, c(U^{j+1})$ 逼近 $\lambda^*$，即使罚参数 $\rho$ 保持在温和的有限值，约束违背 $c(U)$ 也能收束至零！**前提必须记牢：“有限 $\rho$ 下精确可行”依赖于乘子 $\lambda$ 已经收敛到 $\lambda^*$**——在乘子尚未收敛的中间轮次，约束违背依然存在。图 1 用标量问题 $\min_x\frac12(x-3)^2\ \text{s.t.}\ x=2$（真值 $x^*=2,\lambda^*=1$）直观对比了两种方法。

![纯二次罚函数与增广拉格朗日对比](../../assets/figures/admm_osqp_penalty_alm.svg)

*图 1　$\min_x\frac12(x-3)^2\ \text{s.t.}\ x=2$（$\rho=1$）：左图纯罚函数最低点偏离至 $x=2.5$（违背 $0.5$）；右图 ALM 在乘子取真值 $\lambda^*=1$ 时精确落回约束面 $x=2$。*

ALM 解决了等式惩罚的病态矛盾，但面对“光滑二次目标 + 非光滑不等式盒约束”的混合 QP 时，联合极小化依然没有闭式解。ADMM 的突破正是在 ALM 之上进一步分裂变量。先统一本文符号：

| 符号 | 维度 | 物理与代数含义 |
|---|---|---|
| $U$ | $n\times1$ | 原始决策变量，负责优化光滑二次目标 |
| $z_a$ | $m\times1$ | 辅助副本变量，专门承接区间约束 $l\le z_a\le r$ |
| $A_s$ | $m\times n$ | 统一区间约束矩阵（等式行对应 $l_i=r_i$） |
| $H,\ g$ | $n\times n\ (\succeq0),\ n\times1$ | 二次目标 $\frac12U^T HU+g^T U$ 的海森与线性项 |
| $\lambda_a$ | $m\times1$ | 一致性等式 $A_sU-z_a=0$ 的拉格朗日乘子 |
| $\rho>0$ | 标量（OSQP 可逐行设定） | 增广拉格朗日罚系数 |
| $y=\lambda_a/\rho$ | $m\times1$ | 缩放对偶变量，简化配方计算 |
| $\alpha\in(1,2)$ | 标量 | 过松弛系数，OSQP 默认取 $1.6$ |
| $\sigma>0$ | 标量 | 近端正则系数，OSQP 默认取 $10^{-6}$ |
| $j$ | 整数 | ADMM 迭代轮次上标 |

## 2. ADMM 变量分裂、准定 KKT 与双残差判停 {: .derivation-heading }

### 2.1 缩放增广拉格朗日与职责分离

考察 OSQP 采用的标准盒式约束凸 QP：

$$
\begin{aligned}
\min_U\quad &\frac12U^T HU+g^T U\\
\text{s.t.}\quad &l\le A_sU\le r,\qquad H\succeq0.
\end{aligned}
$$

引入副本向量 $z_a\in\mathbb{R}^m$ 和区间指示函数 $\mathbb{I}_{\mathcal C}(z_a)$（当 $z_a\in\mathcal C=[l,r]$ 时为 $0$，否则取 $+\infty$），把硬边界彻底从 $U$ 身上剥离，双方仅通过一致性等式 $A_sU-z_a=0$ 耦合：

$$
\begin{aligned}
\min_{U,\,z_a}\quad &\frac12U^T HU+g^T U+\mathbb{I}_{\mathcal C}(z_a)\\
\text{s.t.}\quad &A_sU-z_a=0.
\end{aligned}
\tag{1}
$$

记一致性偏差 $e=A_sU-z_a$，引入缩放对偶变量 $y=\lambda_a/\rho$，将线性乘子项与二次罚项合并配方为 $\lambda_a^T e+\frac{\rho}{2}e^T e=\frac{\rho}{2}\|e+y\|_2^2-\frac{\rho}{2}\|y\|_2^2$，于是得到<span class="ekf-key">缩放增广拉格朗日函数</span>：

$$
\begin{aligned}
\mathcal{L}_\rho(U,z_a,y)
&=\frac12U^T HU+g^T U+\mathbb{I}_{\mathcal C}(z_a)\\
&\quad+\frac{\rho}{2}\|A_sU-z_a+y\|_2^2-\frac{\rho}{2}\|y\|_2^2.
\end{aligned}
\tag{2}
$$

### 2.2 三步交替闭式迭代

第 $j$ 轮迭代按固定顺序依次更新三个变量（图 2），切记每一步使用的变量版本：$U^{j+1}$ 使用上一轮的 $(z_a^j,y^j)$，$z_a^{j+1}$ 立即取用刚算出的 $U^{j+1}$ 与 $y^j$，最后 $y^{j+1}$ 累积本轮的分裂缝隙。

![ADMM 三步交替迭代闭环](../../assets/figures/admm_osqp_splitting_loop.svg)

*图 2　ADMM 三步交替闭环：原变量步求解一次分解后的线性系统，副本步做逐分量裁剪，对偶步反馈一致性误差。*

**步骤 1｜原变量更新 $U^{j+1}$**：固定 $(z_a^j,y^j)$，式 (2) 对 $U$ 是一道纯无约束凸二次规划。令梯度为零：

$$
\begin{aligned}
\nabla_U\mathcal{L}_\rho &= HU+g+\rho A_s^T\big(A_sU-z_a^j+y^j\big)=0\\
\Longrightarrow\ \big(H+\rho A_s^T A_s\big)U^{j+1} &= -g+\rho A_s^T\big(z_a^j-y^j\big).
\end{aligned}
\tag{3}
$$

请注意式 (3) 左端矩阵 $H+\rho A_s^T A_s$ **与迭代轮次 $j$ 无关**！只要 $\rho$ 不变，矩阵因子只需在初始化阶段分解一次，主循环内每步仅执行计算量低一个数量级的三角前后回代。

**步骤 2｜副本变量更新 $z_a^{j+1}$**：固定 $(U^{j+1},y^j)$，记 $v=A_sU^{j+1}+y^j$。式 (2) 中涉及 $z_a$ 的部分为 $\mathbb{I}_{\mathcal C}(z_a)+\frac{\rho}{2}\|v-z_a\|_2^2$，在各分量之间完全解耦——每个分量就是在闭区间 $[l_i,r_i]$ 上找离 $v_i$ 最近的点，即极廉价的一维截断投影：

$$
z_a^{j+1}=\operatorname{clip}\big(A_sU^{j+1}+y^j,\ l,\ r\big).
\tag{4}
$$

**步骤 3｜缩放对偶上升 $y^{j+1}$**：将原始乘子更新 $\lambda_a^{j+1}=\lambda_a^j+\rho\big(A_sU^{j+1}-z_a^{j+1}\big)$ 两边同除 $\rho$：

$$
y^{j+1}=y^j+A_sU^{j+1}-z_a^{j+1}.
\tag{5}
$$

在目标与指示函数为闭真凸、原 QP 存在鞍点且 $\rho>0$ 时，式 (3)–(5) 保证残差趋零且目标趋近最优值。但作为一阶分裂方法，其一般收敛阶仅为遍历意义下的 $O(1/j)$（线性收敛需强凸或误差界条件），因此高精度尾速较慢。

??? derivation "完整推导：增广拉格朗日配方到缩放形式与三步闭式迭代"
    **步骤 1｜增广拉格朗日配方法导出缩放形式（式 (1) 到式 (2)）**：

    对等价分裂问题式 (1) 写入原始增广拉格朗日函数 $\mathcal{L}_\rho^{\mathrm{raw}}(U,z_a,\lambda_a)$：

    $$
    \begin{aligned}
    \mathcal{L}_\rho^{\mathrm{raw}}(U,z_a,\lambda_a)
    &= \frac12 U^T H U + g^T U + \mathbb{I}_{\mathcal C}(z_a) \\
    &\quad + \lambda_a^T e + \frac{\rho}{2}e^T e,\qquad e := A_s U - z_a
    \end{aligned}
    $$

    令缩放对偶变量 $y = \lambda_a/\rho$（即 $\lambda_a = \rho y$），补全二次平方项 $\frac{\rho}{2}\|y\|_2^2$ 再减去：

    $$
    \begin{aligned}
    \lambda_a^T e + \frac{\rho}{2}e^T e
    &= \rho\,y^T e + \frac{\rho}{2}e^T e \\
    &= \frac{\rho}{2}\big(e^T e + 2y^T e + y^T y\big) - \frac{\rho}{2}y^T y \\
    &= \frac{\rho}{2}\|e + y\|_2^2 - \frac{\rho}{2}\|y\|_2^2
    \end{aligned}
    $$

    将 $e = A_s U - z_a$ 回代即得缩放增广拉格朗日函数式 (2)。

    **步骤 2｜原变量 $U$-步无约束凸二次极小化（导出式 (3)）**：

    固定 $(z_a^j, y^j)$，式 (2) 中与 $U$ 相关的光滑目标为 $J_U(U) = \frac12 U^T H U + g^T U + \frac{\rho}{2}\|A_s U - c^j\|_2^2$，其中 $c^j := z_a^j - y^j$。利用矩阵求导法则 $\nabla_U\big(\frac12\|A_s U - c^j\|_2^2\big) = A_s^T(A_s U - c^j)$ 令梯度为零：

    $$
    \begin{aligned}
    \nabla_U J_U(U)
    &= H U + g + \rho A_s^T\big(A_s U - z_a^j + y^j\big) = 0 \\
    \Longrightarrow\ \big(H + \rho A_s^T A_s\big)U^{j+1}
    &= -g + \rho A_s^T\big(z_a^j - y^j\big)
    \end{aligned}
    $$

    由于 $H\succeq 0$ 且 $\rho > 0$，系数矩阵 $H + \rho A_s^T A_s$ 恒对称半正定（当 $H\succ 0$ 或 $A_s$ 列满秩时严格正定），从而给出式 (3)。

    **步骤 3｜副本 $z_a$-步可分离一维盒式投影与缩放对偶上升（导出式 (4)–(5)）**：

    固定刚求得的 $U^{j+1}$ 与 $y^j$，记 $v := A_s U^{j+1} + y^j$。略去与 $z_a$ 无关的项，副本子问题为：

    $$
    \begin{aligned}
    \min_{z_a\in\mathbb{R}^m}\ \mathbb{I}_{\mathcal C}(z_a)
    &+ \frac{\rho}{2}\|v - z_a\|_2^2 \\
    &= \sum_{i=1}^m \min_{l_i \le z_{a,i} \le r_i}\ \frac{\rho}{2}(z_{a,i} - v_i)^2
    \end{aligned}
    $$

    目标与盒式约束 $\mathcal{C} = \prod_{i=1}^m [l_i, r_i]$ 在 $m$ 个分量间完全解耦。对第 $i$ 个分量，无约束极小点为 $z_{a,i} = v_i$；因抛物线 $\frac{\rho}{2}(z_{a,i}-v_i)^2$ 关于 $v_i$ 单调对称，当 $v_i < l_i$ 时在区间内最近点为 $l_i$，当 $v_i > r_i$ 时最近点为 $r_i$，即逐分量截断式 (4) $z_a^{j+1} = \operatorname{clip}(A_s U^{j+1} + y^j, l, r)$。最后将原始乘子对偶上升 $\lambda_a^{j+1} = \lambda_a^j + \rho(A_s U^{j+1} - z_a^{j+1})$ 两边同除以 $\rho$，利用 $y^j = \lambda_a^j/\rho$ 与 $y^{j+1} = \lambda_a^{j+1}/\rho$ 立得式 (5)。

### 2.3 工业稀疏重构：准定 KKT 系统如何消除填充

尽管式 (3) 只需分解一次，但直接组装正规矩阵 $H+\rho A_s^T A_s$ 会引发两项灾难：只要约束矩阵 $A_s$ 中包含少量全局耦合稠密行（例如质心总动量或总力平衡行），乘积 $A_s^T A_s$ 就会在原本稀疏的矩阵中产生大片非零元填充（Fill-in），拖垮回代速度；而且当 $H$ 仅半正定、$A_s$ 列秩亏时正规阵可能奇异。

OSQP 巧妙地绕开了正规阵：为 $U$ 步增加微小近端正则项 $\frac{\sigma}{2}\|U-U^j\|_2^2$（默认 $\sigma=10^{-6}$），并引入辅助乘子变量 $\nu^{j+1}=\lambda_a^j+\rho\big(A_s\tilde U^{j+1}-z_a^j\big)$（注意这里使用的是上一轮副本 $z_a^j$）。将驻点方程与 $\nu^{j+1}$ 定义式联立，写为<span class="ekf-key">准定（Quasi-definite）对称稀疏 KKT 系统</span>：

$$
\begin{bmatrix}H+\sigma I & A_s^T\\ A_s & -\rho^{-1}I\end{bmatrix}
\begin{bmatrix}\tilde U^{j+1}\\ \nu^{j+1}\end{bmatrix}
=
\begin{bmatrix}\sigma U^j-g\\ z_a^j-\rho^{-1}\lambda_a^j\end{bmatrix}.
\tag{6}
$$

式 (6) 看似把矩阵维度从 $n$ 扩大到了 $n+m$，实则速度不降反升：矩阵原样保留了 $H$ 与 $A_s$ 的稀疏图结构而彻底消除了 $A_s^T A_s$ 填充；同时左上块 $H+\sigma I\succ0$ 严格正定、右下块 $-\rho^{-1}I\prec0$ 严格负定，**数学上保证对任意半正定 $H$ 与任意 $A_s$ 均存在无需行主元交换的稀疏 $LDL^T$ 分解**（由自带的 QDLDL 分解器实现）。解出 $(\tilde U^{j+1},\nu^{j+1})$ 后，中间量 $\tilde z^{j+1}:=A_s\tilde U^{j+1}$ 可直接反解为 $z_a^j+\rho^{-1}(\nu^{j+1}-\lambda_a^j)$，甚至省去了一次矩阵向量乘 $A_s\tilde U^{j+1}$！图 3 直观对比了正规阵填充与准定 KKT 稀疏块的巨大结构差异。

![正规方程填充与准定 KKT 稀疏结构对比](../../assets/figures/admm_osqp_kkt_factor.svg)

*图 3　左：正规阵 $H+\rho A_s^T A_s$ 因少量稠密约束行诱发成片非零元填充；右：准定 KKT 式 (6) 原样保持 $H$、$A_s$ 稀疏性且严格可分解。*

### 2.4 双残差停机认证：为何只看原始可行性必误停

ADMM 分裂出了两套变量 $U$ 和 $z_a$，判停必须同时检定“副本是否重新闭合（原始可行）”以及“闭合点是否梯度平衡（对偶驻点）”。定义**原始残差**：

$$
r_{\mathrm{pri}}=A_sU^{j+1}-z_a^{j+1}.
\tag{7}
$$

对偶残差则隐藏在步间变化里。考察标准情形（$\sigma=0$、无过松弛）：由第 3 步式 (5) 得 $A_sU^{j+1}+y^j=y^{j+1}+z_a^{j+1}$，将其代回第 1 步驻点条件 $HU^{j+1}+g+\rho A_s^T(A_sU^{j+1}-z_a^j+y^j)=0$，并利用 $\lambda_a^{j+1}=\rho y^{j+1}$ 合并：

$$
\begin{aligned}
HU^{j+1}+g+\rho A_s^T\big(y^{j+1}+z_a^{j+1}-z_a^j\big)&=0\\
\Longrightarrow\ HU^{j+1}+g+A_s^T\lambda_a^{j+1}&=-\rho A_s^T\big(z_a^{j+1}-z_a^j\big).
\end{aligned}
$$

左端正是原凸 QP 的 KKT 驻点残差，右端负号项便定义了**对偶残差**：

$$
r_{\mathrm{dual}}=\rho A_s^T\big(z_a^{j+1}-z_a^j\big)
\tag{8}
$$

（计入近端正则项 $\sigma$ 后，驻点方程增加一项 $\sigma(U^{j+1}-U^j)$，对偶残差相应补上该项）。==只有当原始残差与对偶残差同时落入相对/绝对容差门槛时，才可严格认证当前解逼近原 QP 的 KKT 最优解==：

$$
\begin{aligned}
\|r_{\mathrm{pri}}\|_\infty &\le \varepsilon_{\mathrm{abs}}+\varepsilon_{\mathrm{rel}}\max\big(\|A_sU\|_\infty,\|z_a\|_\infty\big),\\
\|r_{\mathrm{dual}}\|_\infty &\le \varepsilon_{\mathrm{abs}}+\varepsilon_{\mathrm{rel}}\max\big(\|HU\|_\infty,\|A_s^T\lambda_a\|_\infty,\|g\|_\infty\big).
\end{aligned}
\tag{9}
$$

如图 4 所示，在 §4 标量算例第 1 轮迭代中，$U^1$ 尚未触及边界，因此 $A_sU^1$ 与截断副本 $z_a^1$ 恰好相等（$r_{\mathrm{pri}}=0$），但对偶残差却高达 $1.5$（梯度远未平衡）。如果工程代码偷懒只检查原始残差，求解器会在第 1 轮就虚假“收敛”停机！

![双残差判停两道门](../../assets/figures/admm_osqp_dual_residual.svg)

*图 4　双残差停机两道门：原始残差管约束闭合，对偶残差管梯度平衡；数值取自 §4 算例标准 ADMM 第 1 轮。*

??? derivation "完整推导：OSQP 准定 KKT 消元与 σ/ρ 耦合对偶残差公式"
    **步骤 1｜近端正则 $U$-步联立准定 KKT 消元与等价性（导出式 (6)）**：

    在 $U$-步目标中引入近端正则项 $\frac{\sigma}{2}\|U - U^j\|_2^2$（$\sigma > 0$），写出一阶最优性条件并采用未缩放乘子 $\lambda_a^j = \rho y^j$：

    $$
    \begin{aligned}
    (H + \sigma I)\tilde U^{j+1} &+ g - \sigma U^j \\
    &+ A_s^T\big[\lambda_a^j + \rho(A_s\tilde U^{j+1} - z_a^j)\big] = 0
    \end{aligned}
    $$

    引入辅助变量 $\nu^{j+1} := \lambda_a^j + \rho(A_s\tilde U^{j+1} - z_a^j)$。将 $\nu^{j+1}$ 代入上式即得第一块行，再把 $\nu^{j+1}$ 定义式两边同除以 $\rho$ 移项即得第二块行：

    $$
    \begin{aligned}
    (H + \sigma I)\tilde U^{j+1} + A_s^T\nu^{j+1} &= \sigma U^j - g \\
    A_s\tilde U^{j+1} - \rho^{-1}\nu^{j+1} &= z_a^j - \rho^{-1}\lambda_a^j
    \end{aligned}
    $$

    合并成矩阵即为准定对称稀疏 KKT 系统式 (6)。反向消去 $\nu^{j+1}$ 可验等价性：由第二行得 $\nu^{j+1} = \lambda_a^j + \rho(A_s\tilde U^{j+1} - z_a^j)$，代回第一行恰好还原正规方程：

    $$
    \begin{aligned}
    (H + \sigma I + \rho A_s^T A_s)&\tilde U^{j+1} \\
    &= \sigma U^j - g + \rho A_s^T(z_a^j - y^j)
    \end{aligned}
    $$

    同时由第二行直接反解出中间投影量 $\tilde z^{j+1} := A_s\tilde U^{j+1} = z_a^j + \rho^{-1}(\nu^{j+1} - \lambda_a^j)$，无需额外做矩阵向量乘法 $A_s\tilde U^{j+1}$。只要 $H\succeq 0$ 且 $\sigma,\rho > 0$，左上块 $H+\sigma I \succ 0$、右下块 $-\rho^{-1}I \prec 0$，矩阵严格准定，对任意稀疏 $A_s$ 保证无主元稀疏 $LDL^T$ 分解存在（详见 `test_osqp_quasi_definite_kkt_ruiz_farkas` 等价性验证）。

    **步骤 2｜σ/ρ 耦合对偶残差恒等式推导（导出式 (8)）**：

    考虑标准 ADMM 步（$\alpha = 1$，故 $U^{j+1} = \tilde U^{j+1}$）。对比辅助乘子 $\nu^{j+1} = \lambda_a^j + \rho(A_s U^{j+1} - z_a^j)$ 与本轮更新后乘子 $\lambda_a^{j+1} = \lambda_a^j + \rho(A_s U^{j+1} - z_a^{j+1})$，两式相减消去 $\lambda_a^j + \rho A_s U^{j+1}$ 得：

    $$
    \nu^{j+1} = \lambda_a^{j+1} + \rho(z_a^{j+1} - z_a^j)
    $$

    将其代入式 (6) 第一块行 $(H + \sigma I)U^{j+1} + g - \sigma U^j + A_s^T\nu^{j+1} = 0$，把 $\sigma(U^{j+1} - U^j)$ 与 $\rho A_s^T(z_a^{j+1} - z_a^j)$ 移至右端：

    $$
    \begin{aligned}
    H U^{j+1} + g + A_s^T\lambda_a^{j+1}
    &= -\rho A_s^T(z_a^{j+1} - z_a^j) - \sigma(U^{j+1} - U^j)
    \end{aligned}
    $$

    左端正是原问题 KKT 驻点平衡残差。当近端正则 $\sigma = 0$ 时即得式 (8) $r_{\mathrm{dual}} = \rho A_s^T(z_a^{j+1} - z_a^j)$；当 $\sigma > 0$ 时，对偶残差同时受 $\rho A_s^T(z_a^{j+1} - z_a^j)$ 与近端步差 $\sigma(U^{j+1} - U^j)$ 共同控制（逐轮恒等式已在 `test_osqp_quasi_definite_kkt_ruiz_farkas` 验证至 $< 10^{-12}$）。若启用过松弛（$\alpha \neq 1$，仍取 $U^{j+1} = \tilde U^{j+1}$ 并按式 (10) 外推 $\hat z_a^{j+1}$），$\lambda_a^{j+1} = \lambda_a^j + \rho(\hat z_a^{j+1} - z_a^{j+1})$ 与 $\tilde z^{j+1} - \hat z_a^{j+1} = (1-\alpha)(\tilde z^{j+1} - z_a^j)$ 给出 $\nu^{j+1} = \lambda_a^{j+1} + \rho(z_a^{j+1} - z_a^j) + \rho(1-\alpha)(\tilde z^{j+1} - z_a^j)$，移至上式右端后仅再添一项 $-\rho(1-\alpha)A_s^T(\tilde z^{j+1} - z_a^j)$（等价于 $+\rho(\alpha-1)A_s^T(\tilde z^{j+1} - z_a^j)$）。

## 3. OSQP 工业级加速与健壮性套件

基础 ADMM 在面对实际机器人控制的多量纲病态与偶发无解工况时仍显脆弱。OSQP 通过四项机制将其打磨为工业级求解器：前两项加速收敛，第三项消除量纲病态，第四项早期截断不可行。

### 3.1 过松弛外推（Over-relaxation）

在副本更新与对偶更新中，不用原始线性解 $A_sU^{j+1}$，而是采用它与上一轮副本的线性外推值：

$$
\hat z_a^{j+1}=\alpha A_sU^{j+1}+(1-\alpha)z_a^j,\qquad \alpha\in(1,2),
\tag{10}
$$

接着计算 $z_a^{j+1}=\operatorname{clip}\big(\hat z_a^{j+1}+y^j,l,r\big)$ 与 $y^{j+1}=y^j+\hat z_a^{j+1}-z_a^{j+1}$。在凸性与鞍点存在前提下，$\alpha\in(0,2)$ 严格保持收敛（等价于 Douglas–Rachford 算子分裂的松弛形式）；OSQP 默认取 $\alpha=1.6$，在实践中有助于加快触界与乘子积累（判停式 (9) 仍必须用真实量 $A_sU^{j+1}-z_a^{j+1}$ 计算原始残差）。

### 3.2 自适应罚参数更新（Adaptive $\rho$）

$\rho$ 决定了原始收敛速度与对偶收敛速度之间的拔河：$\rho$ 过大时对偶残差被放大、原变量步幅受限；$\rho$ 过小时原始残差收敛极慢。OSQP 周期性对比归一化后的两类残差，按几何比例调整 $\rho$：

$$
\rho_{\mathrm{new}}=\rho\sqrt{\frac{\|r_{\mathrm{pri}}\|_\infty/\max\big(\|A_sU\|_\infty,\|z_a\|_\infty\big)}{\|r_{\mathrm{dual}}\|_\infty/\max\big(\|HU\|_\infty,\|A_s^T\lambda_a\|_\infty,\|g\|_\infty\big)}}.
\tag{11}
$$

工程部署有三条铁律：仅当 $\rho_{\mathrm{new}}/\rho>5$ 或 $<1/5$ 时才真正触发更新与稀疏重分解（避免频繁破坏一次分解优势）；等式约束行（$l_i=r_i$）的 $\rho_i$ 通常额外放大 $10^3$ 倍加速收紧；每次更新 $\rho$ 后必须同步缩放 $y=\lambda_a/\rho$ 以维持物理乘子 $\lambda_a$ 不变。在 500 Hz 硬实时控制中，为了锁死最坏执行时间（WCET），工程师常调大触发阈值甚至关闭在线自适应重分解。

### 3.3 Ruiz 矩阵平衡化（Equilibration）

一阶分裂法对矩阵条件数极为敏感。当决策变量同时混合关节角度（$\sim 0.1\ \mathrm{rad}$）与关节力矩（$\sim 100\ \mathrm{N\cdot m}$）时，等高线被拉成极窄山谷。OSQP 在初始化阶段对 KKT 矩阵执行迭代对角缩放（Modified Ruiz Equilibration）：每轮取行/列 $\infty$-范数的平方根倒数构造对角阵 $S$ 做对称变换 $K\leftarrow SKS$，同时按规则缩放梯度与边界向量 $g,l,r$（漏掉边界同步缩放是手写实现最常犯的错误），求解后再逆变换还原。

对角阵算例一眼看清威力：取 $H=\operatorname{diag}(10^4,10^{-2})$，初始条件数 $\kappa(H)=10^6$。经过一轮对角缩放：

$$
\begin{aligned}
S&=\operatorname{diag}\Big(\frac{1}{\sqrt{10^4}},\frac{1}{\sqrt{10^{-2}}}\Big)=\operatorname{diag}(0.01,\,10),\\
SHS&=\operatorname{diag}\big(0.01^2\cdot10^4,\ 10^2\cdot10^{-2}\big)=\operatorname{diag}(1,1).
\end{aligned}
$$

条件数瞬间从 $10^6$ 降至 $1$（图 5）。一般耦合稠密/稀疏矩阵虽不能一轮归一，但默认值 $10$ 轮以内即可大幅压缩行范数跨度。

![Ruiz 平衡化几何示意](../../assets/figures/admm_osqp_ruiz.svg)

*图 5　Ruiz 平衡化效果（对角算例 $\kappa:10^6\to1$；左图椭圆仅示意狭长程度，未按 $1000:1$ 真实轴比绘制）。*

### 3.4 Farkas 不可行性证书

当步态碰撞或安全限位使可行集为空（或问题无下界）时，双残差永远无法归零。OSQP 借助迭代发散阶段相邻步的差向量 $\delta y,\delta U$ 构造 Farkas 不可行证书提前拦截：

- **原始不可行证书**：检测到非零方向 $\delta y$ 满足 $A_s^T\delta y\approx0$ 且 $r^T[\delta y]_++l^T[\delta y]_-<0$，由 Farkas 引理可严格证明 $\{U\mid l\le A_sU\le r\}=\varnothing$。
- **对偶不可行证书**：检测到非零方向 $\delta U$ 满足 $H\delta U\approx0$、$g^T\delta U<0$ 且沿各有限上下界均不越界（衰退方向），严格证明目标无下界。

一旦证书触发，求解器立即提前退出并报警，让上层状态机切入松弛或安全急停，避免死耗完 `max_iter` 预算引起实时掉帧。

## 4. 数值手算对比：标量 QP 六轮迭代与过松弛加速

沿用上一篇的标量算例 $\min_x\frac12(x-3)^2\ \text{s.t.}\ x\le2$（真值 $x^*=2,\lambda^*=1$），对应 $H=1,g=-3,A_s=1,l=-\infty,r=2$。设 $\rho=1$（故 $y=\lambda_a$）、$z_a^0=y^0=0$、$\sigma=0$。标准 ADMM（$\alpha=1$）由式 (3)–(5) 化简为（对应 `code/optimization/test_optimization_solvers.py` 的 `test_admm_scalar_qp`）：

$$
\begin{aligned}
x^{j+1}&=\frac{3+z_a^j-y^j}{2},\\
z_a^{j+1}&=\min\big(x^{j+1}+y^j,2\big),\\
y^{j+1}&=y^j+x^{j+1}-z_a^{j+1}.
\end{aligned}
$$

- **轮 1**：$x^1=(3+0-0)/2=1.5$，$z_a^1=\min(1.5,2)=1.5$，$y^1=0$。此时 $r_{\mathrm{pri}}=0$，而 $r_{\mathrm{dual}}=z_a^1-z_a^0=1.5$；交叉核对驻点残差 $x^1-3+\lambda_a^1=-1.5=-r_{\mathrm{dual}}$。
- **轮 2**：$x^2=(3+1.5-0)/2=2.25$（注意**原变量中间解越出了硬边界 $2$**），截断 $z_a^2=2.0$，$y^2=0.25$，$r_{\mathrm{pri}}=0.25$，$r_{\mathrm{dual}}=0.5$。
- **轮 3**：$x^3=(3+2.0-0.25)/2=2.375$，$z_a^3=2.0$，$y^3=0.625$。注意 $r_{\mathrm{pri}}$ 由 $0.25$ **反升至 $0.375$**（ADMM 残差不保证单调下降！），而此时 $r_{\mathrm{dual}}=z_a^3-z_a^2=0$——两个残差轮流归零而不同时为零。

现仅将过松弛系数调整为 OSQP 默认值 $\alpha=1.6$（式 (10)）：轮 1 算得 $x^1=1.5$ 后，外推量 $\hat z_a^1=1.6\times1.5-0.6\times0=2.4$ 立即撞穿边界 $2$，截断后 $z_a^1=2.0$、$y^1=0.4$（真实原始残差 $x^1-z_a^1=-0.5$），成功提前唤醒了乘子累积。下表完整列出前 6 轮对比：

| 轮 $j$ | 标准 $x^j$ | 标准 $y^j$ | 标准 $r_{\mathrm{pri}}$ | 过松弛 $x^j$ | 过松弛 $y^j$ | 过松弛 $r_{\mathrm{pri}}$ |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.50000 | 0.00000 | 0.00000 | 1.50000 | 0.40000 | −0.50000 |
| 2 | 2.25000 | 0.25000 | 0.25000 | 2.30000 | 0.88000 | 0.30000 |
| 3 | 2.37500 | 0.62500 | 0.37500 | 2.06000 | 0.97600 | 0.06000 |
| 4 | 2.18750 | 0.81250 | 0.18750 | 2.01200 | 0.99520 | 0.01200 |
| 5 | 2.09375 | 0.90625 | 0.09375 | 2.00240 | 0.99904 | 0.00240 |
| 6 | 2.04688 | 0.95313 | 0.04688 | 2.00048 | 0.99981 | 0.00048 |

第 6 轮时，过松弛原始残差降至 $0.00048$，比标准版缩小约 $98$ 倍！图 6 绘出了两组迭代轨迹与对数残差衰减曲线，清晰展现了过松弛首轮触界带来的几何加速，以及标准版第 1 轮 $r_{\mathrm{pri}}=0$ 后反弹的非单调行为。

![标量 QP 标准与过松弛迭代对比](../../assets/figures/admm_osqp_scalar_compare.svg)

*图 6　标量算例前 6 轮对照：左为决策变量 $x^j$ 逼近边界 $x=2$ 的过程，右为对数刻度下的真实原始残差绝对值。*

## 5. 执行流与 500 Hz 实时调参指南

将预处理、准定 KKT 分解、内循环五步操作与出口判据串联，便构成了图 7 的 OSQP 完整执行流水线。只要相邻周期不改变 $H$ 与 $A_s$ 的稀疏结构和数值（仅向量 $g,l,r$ 变化），调用更新接口即可复用分解因子，跳过循环外高耗时的预处理与 QDLDL 分解。若步态发生触地/离地切换改变了支撑约束矩阵 $A_s$，则必须显式触发矩阵更新与重分解。

![OSQP 执行流](../../assets/figures/admm_osqp_flow.svg)

*图 7　OSQP 完整执行流：Ruiz 缩放与 QDLDL 分解在主循环之外，内部围绕三角回代、裁剪、对偶上升、双残差与不可行检查闭环。*

| 参数 | 默认 / 推荐值 | 数学作用 | 500 Hz 硬实时部署建议 |
|---|---|---|---|
| `rho` / `adaptive_rho` | $0.1$，自适应开启 | 平衡原始与对偶残差，式 (11) | 增大重分解阈值或限频，避免耗时尖峰 |
| `alpha` | $(1,2)$，默认 $1.6$ | 过松弛外推加速触界，式 (10) | 保持 $1.5$–$1.7$ |
| `scaling` | 默认至多 $10$ 轮 | Ruiz 平衡化改善条件数 | 多量纲混合 MPC 务必开启 |
| `eps_abs` / `eps_rel` | 默认 $10^{-3}$ | 双残差停机容差，式 (9) | 在线 MPC 维持 $10^{-3}$ 换取确定步数 |
| `polish` | 默认关闭 | 停机后按激活集解一次等式 KKT 精修 | 高频实时闭环务必关闭，离线规划可开 |

## 6. 工程红线

!!! warning "OSQP 高频部署的四项硬性红线"
    - **禁止单查原始残差停机**：算例轮 1 证明 $r_{\mathrm{pri}}=0$ 时 $r_{\mathrm{dual}}$ 仍可高达 $1.5$，且轮 3 残差会短暂反弹；必须同时校验式 (9) 两道门槛。
    - **严防未收敛中间量直接下发执行器**：ADMM 允许中间步 $U^j$ 越界（如轮 2–5 均 $>2$）。若达 `max_iter` 仍未收敛却直接输出 $U$，可能瞬间违背摩擦锥或力矩限幅；必须对紧急截断解作安全投影或退回保护策略。
    - **热启动不等于跳过迭代**：将上一拍 $(U^*,z_a^*,\lambda_a^*)$ 传入热启动仅能提供更近的起点以减少步数，当状态突变时仍需完整跑完收敛检验。
    - **高病态、$10^{-8}$ 高精度场景换二阶求解器**：OSQP 属于一阶分裂法，遇到强耦合长时域 NMPC 或需要极高精度 KKT 解时尾速极慢，应切换至下一篇探讨的 HPIPM 或 qpOASES。

## 7. 自测题

1. 为什么纯二次罚函数在 $\lambda^*\ne0$ 时必须令 $\rho\to\infty$ 才能消除约束违背，而增广拉格朗日法在有限 $\rho$ 下即可实现零违背？后者的成立前提是什么？
2. OSQP 为何宁愿求解维度更大的 $(n+m)\times(n+m)$ 准定 KKT 系统，也不直接组装正规方程 $H+\rho A_s^T A_s$？
3. 从原变量步驻点方程出发推导对偶残差式 (8)，并说明当加入近端正则项 $\sigma$ 后表达式有何变化？
4. §4 算例标准 ADMM 第 1 轮与第 3 轮分别出现了哪个残差归零？这如何证明“残差单调下降”与“单残差判停”均不可靠？
5. 当机器人足端目标与安全限幅冲突导致问题原始不可行时，OSQP 依靠什么数学工具提前中断迭代而非空耗全部 `max_iter`？

??? info "参考解析（点击展开核对）"
    - **第 1 题**：纯罚函数驻点给出违背量 $c\approx\lambda^*/\rho$，有限 $\rho$ 无法归零；ALM 保留了乘子线性项，当乘子通过外层对偶上升收敛至 $\lambda^*$ 时，有限 $\rho$ 即可保证 $c\to0$ 与良态条件数。其成立前提是乘子必须收敛到真值。
    - **第 2 题**：直接构造 $A_s^T A_s$ 会把少量稠密全局行扩散为大片非零元填充，且在 $H$ 半正定、$A_s$ 秩亏时导致正规阵奇异；准定 KKT 式 (6) 原样保留原矩阵稀疏性，左上正定、右下负定，数学上无条件保证无需主元交换的 $LDL^T$ 分解。
    - **第 3 题**：将 $A_sU^{j+1}+y^j=y^{j+1}+z_a^{j+1}$ 代入驻点方程得 $HU^{j+1}+g+A_s^T\lambda_a^{j+1}=-\rho A_s^T(z_a^{j+1}-z_a^j)$；计入近端正则项后，对偶残差多出 $\sigma(U^{j+1}-U^j)$ 一项。
    - **第 4 题**：第 1 轮 $r_{\mathrm{pri}}=0$ 而 $r_{\mathrm{dual}}=1.5$；第 3 轮 $r_{\mathrm{dual}}=0$ 而 $r_{\mathrm{pri}}$ 反弹升至 $0.375$。这证明 ADMM 残差非单调且两类残差轮流归零，必须按式 (9) 双查认证。
    - **第 5 题**：OSQP 检测差分向量 $\delta y$ 是否构成满足 $A_s^T\delta y\approx0$ 与 $r^T[\delta y]_++l^T[\delta y]_-<0$ 的 Farkas 原始不可行证书，一旦触发立即报错退出。

## 8. 参考资料

- Boyd, S., Parikh, N., Chu, E., Peleato, B. & Eckstein, J. "Distributed Optimization and Statistical Learning via the Alternating Direction Method of Multipliers." *Foundations and Trends in Machine Learning*, 2011.
- Stellato, B., Banjac, G., Goulart, P., Bemporad, A. & Boyd, S. "OSQP: An Operator Splitting Solver for Quadratic Programs." *Mathematical Programming Computation*, 2020.
- Ruiz, D. *A Scaling Algorithm to Equilibrate Both Rows and Columns Norms in Matrices*. RAL-TR-2001-034, 2001.
- OSQP 官方文档：https://osqp.org/docs/（默认参数与不可行检测说明）。
