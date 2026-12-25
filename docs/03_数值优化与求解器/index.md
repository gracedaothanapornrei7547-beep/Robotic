# 三、数值优化与求解器

## 1. 本体系概述

现代机器人运动控制（Convex MPC、NMPC、WBC、HQP）与优化式状态估计（Bundle Adjustment、因子图、滑窗滤波）本质上都在实时求解结构化的数值优化问题。本体系打通“连续/非线性最小二乘 → 凸 QP 与 KKT 条件 → SQP 序列二次规划 → 工业级求解器内部算法”的完整数学链路。

## 2. 核心知识地图

```mermaid
flowchart TD
    A["1.无约束优化与非线性最小二乘"] --> C["3.非线性规划与轨迹优化"]
    B["2.凸优化与二次规划"] --> C
    B --> D["4.数值求解器原理与选型"]
    C --> D
    A --> E["因子图 / GN / LM 状态估计"]
    D --> F["OSQP / HPIPM / qpOASES 在线控制"]
```

## 3. 学习目标

完成本体系后，应当能够：

- 掌握 Gauss-Newton（GN）、Levenberg-Marquardt（LM）与线搜索/信赖域机制。
- 从一阶最优性出发推导等式与不等式约束的 KKT 条件及互补松弛性质。
- 理解 SQP 如何通过 KKT 残差线性化与 Gauss-Newton Hessian 将 NLP 拆解为序列 QP。
- 区分 ADMM（OSQP）、内点法 IPM（HPIPM）与有效集法（qpOASES）的迭代机理、热启动特性与运控选型边界。

## 4. 前置知识

| 前置知识 | 对应体系 | 使用场景 |
|---|---|---|
| 线性代数与矩阵分块 | [一、数学基础](../01_数学基础/index.md) | 线性方程组求解、正定性与对称矩阵分解 |
| 矩阵求导、Taylor 展开与 Hessian | [一、数学基础](../01_数学基础/index.md) | 二次型梯度、目标函数与约束线性化 |

## 5. 分目录简介

| 分目录 | 核心内容 |
|---|---|
| [1.无约束优化与非线性最小二乘](1.无约束优化与非线性最小二乘/index.md) | 梯度下降、Newton 法、Gauss-Newton、LM 阻尼、Line Search 与 Trust Region |
| [2.凸优化与二次规划](2.凸优化与二次规划/index.md) | 凸集与凸函数、标准 QP 构建、等式/不等式 KKT 条件、互补松弛 |
| [3.非线性规划与轨迹优化](3.非线性规划与轨迹优化/index.md) | NLP 与拉格朗日 Hessian、SQP 推导、Single/Multiple Shooting 与直接配点 |
| [4.数值求解器原理与选型](4.数值求解器原理与选型/index.md) | 增广拉格朗日与 ADMM（OSQP）、IPM 与中心路径（HPIPM）、Active Set（qpOASES） |

## 6. 与其他体系的联系

| 知识内容 | 后续应用 |
|---|---|
| GN / LM 与最小二乘 | [四、感知与状态估计](../04_感知与状态估计/index.md)（因子图优化、数值 IK） |
| 标准 QP 与 ADMM / Active Set | [五、控制理论与算法](../05_控制理论与算法/index.md)（Convex MPC、WBC、HQP） |
| SQP 与结构化 OCP-QP | [五、控制理论与算法](../05_控制理论与算法/index.md)（NMPC 与实时迭代 RTI） |

## 7. 学习进度

<!-- PROGRESS:START -->
| 分目录 / 模块 | 专题 | 类型 | 掌握等级 | 已验证维度 | 最近更新 |
|---|---|---|---|---|---|
| 1.无约束优化与非线性最小二乘 | [高斯–牛顿与 Levenberg–Marquardt 非线性最小二乘](1.无约束优化与非线性最小二乘/高斯牛顿与LM方法.md) | 算法 | `L4` | `derivation`, `python` | 2026-12-22 |
| 2.凸优化与二次规划 | [标准二次规划与 KKT 最优性条件](2.凸优化与二次规划/标准QP与KKT条件.md) | 算法 | `L4` | `derivation`, `python` | 2026-12-22 |
| 3.非线性规划与轨迹优化 | [非线性规划与 SQP 序列二次规划](3.非线性规划与轨迹优化/NLP与SQP序列二次规划.md) | 算法 | `L4` | `derivation`, `python` | 2026-12-22 |
| 4.数值求解器原理与选型 | [ADMM 变量分裂与 OSQP 求解器原理](4.数值求解器原理与选型/ADMM与OSQP原理.md) | 算法 | `L4` | `derivation`, `python` | 2026-12-22 |
| 4.数值求解器原理与选型 | [内点法 IPM、主动集法与求解器选型对比](4.数值求解器原理与选型/内点法IPM与主动集法对比.md) | 算法 | `L4` | `derivation`, `python` | 2026-12-22 |
<!-- PROGRESS:END -->
