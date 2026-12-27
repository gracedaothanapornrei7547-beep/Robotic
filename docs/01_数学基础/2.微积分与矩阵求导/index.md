# 2. 微积分与矩阵求导

无论是 KKT 驻点方程、EKF 误差线性化、NMPC 轨迹灵敏度传播，还是操作空间加速度 $\dot J\dot q$，其底层均依赖无歧义的微分布局。本分目录统一锁定分子布局约定，以分量求和与切片法导出全库高频矩阵微积分恒等式。

> **所属体系**：[一、数学基础](../index.md) ｜ **前序分支**：[1. 线性代数与矩阵计算](../1.线性代数与矩阵计算/index.md) ｜ **后续分支**：[3. 空间数学与李群李代数](../3.空间数学与李群李代数/index.md)

## 专题导览

- **[矩阵求导、链式法则与泰勒展开](矩阵求导与泰勒展开.md)**：针对静默转置与漏项等工程陷阱，固定“梯度列向量、Jacobian 分子布局”约定，完整推导二次型与约束内积梯度、Gauss-Newton 与精确 Hessian 之差、复合 Jacobian 左乘链式法则、多元二阶 Taylor 展开，以及逆矩阵微分与 Jacobi 对数行列式公式。

```mermaid
flowchart TD
    A["分子布局：∇f 列向量, Jf ∈ ℝᵐˣⁿ"] --> B["分量法推导二次型、约束梯度与 GN Hessian"]
    B --> C["嵌套映射从外向内左乘链式法则"]
    C --> D["方向导数与多元二阶 Taylor 曲率"]
    D --> E["时变矩阵导数、避逆求解与 Jacobi 公式"]
```

## 核心符号

| 符号 | 维度 | 定义与布局 |
|---|---|---|
| $\nabla_x f(x)$ | $n\times 1$ | 标量函数的列向量梯度，$[\nabla f]_k = \partial f/\partial x_k$ |
| $J_f(x)$ | $m\times n$ | 分子布局 Jacobian，$[J_f]_{ij} = \partial f_i/\partial x_j$ |
| $H_f(x)$ | $n\times n$ | 对称 Hessian 矩阵，$[H_f]_{ij} = \partial^2 f/(\partial x_i\partial x_j)$ |
