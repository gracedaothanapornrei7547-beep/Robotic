# 7. 模型预测控制

本分目录从 13 维单刚体线性 Convex MPC 出发，完整展开预测凝聚矩阵、标准 QP 与摩擦锥约束，进而沿动力学非线性化与全身质心模型升级至 24 维 NMPC、Multiple Shooting 缺陷约束与实时迭代 RTI。

## 本目录专题

| 序号 | 专题文档 | 核心内容 |
|---|---|---|
| 1 | [凸模型预测控制 Convex MPC](Convex_MPC.md) | 13 维 SRBD 增广模型、凝聚预测矩阵 $(A_{\mathrm{qp}}, B_{\mathrm{qp}})$、差分代价、摩擦锥与 LQR 等价性 |
| 2 | [非线性模型预测控制 NMPC 与 SQP](NMPC与SQP.md) | 24 维 CMM 模型与 RK2 灵敏度、Multiple Shooting 稀疏缺陷、GN-SQP 与单轮 RTI 时序 |

## 阅读建议

前置需完成[6. 最优控制理论](../6.最优控制理论/index.md)与[第三章数值优化与求解器](../../03_数值优化与求解器/index.md)；完成后衔接[8. 全身控制 WBC](../8.全身控制WBC/index.md)。
