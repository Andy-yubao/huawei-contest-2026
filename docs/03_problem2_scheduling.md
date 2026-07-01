# 题目2：通信资源联合分配

## 问题描述

给定一组用户的传输能力和待传输数据量，在无线网络上为这些用户分配带宽资源（资源块+波束）。不同用户在不同带宽上有不同传输能力；同一资源可被多用户共享但传输能力会下降。目标是**最大化所有用户传输数据量之和**。

---

## 符号定义

| 符号 | 说明 | 取值范围 |
|---|---|---|
| $u_i$ | 用户编号 | $(0, 50]$（即 N ≤ 50） |
| $buffer_i$ | $u_i$ 待传输数据量（bit） | $(0, 10000]$ |
| $res_i$ | 带宽资源块编号 | $(0, 36]$（即 K ≤ 36） |
| $cap[i][beam_p]$ | $u_i$ 在 $beam_p$ 上的传输能力 | $(0, 65535]$ |
| $RU_m$ | 可同时分配相同资源块的用户集合 | / |
| $RES$ | 带宽资源块总集合 $\{res_1, ..., res_K\}$ | K ∈ (1, 36] |
| $RSub_k$ | 带宽资源块子带，$RSub_k \subset RES$ | / |
| $beam_p$ | 波束编号 | $(0, 32]$（即 P ≤ 32） |
| $SINR_i$ | 用户基本传输能力 | $(-30, 100]$ |
| $beamMaxNum$ | 波束使用个数上限 | $[1, 255]$ |

**注意**：示例代码中使用 `B` 代替 `P`（波束数），使用 `U` 代替 `N`（用户数）。两者含义相同。

---

## 一、资源块集合与子带划分

### (1) 资源块集合
$$RES = \{res_1, res_2, ..., res_K\},\quad 1 < K \leq 36$$

### (2) 子带划分
$$S\_SUB = \{RSub_1, RSub_2, ..., RSub_T\},\quad T \leq 18$$
- $RSub_1 \cup RSub_2 \cup ... \cup RSub_T = RES$
- 任意 $RSub_i \cap RSub_j = \emptyset$（互不相交）
- 按资源块序号划分，尽量均分

**示例**：
| RSub₁ | RSub₂ | RSub₃ | RSub₄ |
|---|---|---|---|
| res₁,res₂,res₃ | res₄,res₅,res₆ | res₇,res₈,res₉ | res₁₀,res₁₁,res₁₂ |

---

## 二、波束集合与分配约束

### (1) 波束集合
$$BEAM = \{beam_1, beam_2, ..., beam_P\},\quad P \leq 32$$

### (2) 波束分配
- 每个子带 $RSub_t$ 从 BEAM 中选择若干波束 → $BEAMSub_t \subseteq BEAM$
- 所有子带使用的波束数之和 $beamNum \leq beamMaxNum$
- 每个子带最多选 P 个波束
- **存在用户调度的子带，$BEAMSub_t$ 不能是空集**（否则非法）

---

## 三、用户集合与相关参数

### (1) 用户集合
$$USR = \{u_1, u_2, ..., u_N\},\quad N \leq 50$$

### (2) 用户参数
- $buffer_i$：待传输数据量
- $SINR_i$：基本传输能力
- $CAP[i] = \{cap[i][1], cap[i][2], ..., cap[i][P]\}$：用户 i 在各波束的传输能力

### (3) RU（可共享资源的用户组）
$$MU = \{RU_1, RU_2, ..., RU_M\},\quad M \leq 8$$
- $2 \leq |RU_m| \leq 10$
- 任意 $RU_i \cap RU_j = \emptyset$（互不相交）
- **含义**：可以选择 $RU_m$ 中的若干用户分配**相同资源块**

### (4) SU（不可共享资源的用户集）
$$SU \subset USR,\quad |SU| < 30$$
- $SU \cap MU = \emptyset$（SU 与所有 RU 互不相交）
- **含义**：SU 中的用户**不能**与其他用户分配相同资源块

---

## 四、传输数据量计算

### 用户传输能力公式
给定用户 $u_i$ 分配的资源块集合 $UsrRes_i \subset RES$，对其中每个 $res_j$，在该资源上联合传输的用户子集记为 $Usr_j$（包含 $u_i$）：

$$
bufCap_i = \sum_{res_j \in UsrRes_i} Cap(fse(res_j, Usr_j, u_i))
$$

其中：
$$
fse(res_j, Usr_j, u_i) = SINR_i + lin2db\left(\frac{1}{|Usr_j|}\right) + lin2db\left(\sum_{p=1}^{P} cap[i][p] \cdot \alpha[t][p]\right) - lin2db\left(\sum_{p=1}^{P} cap[i][p]\right)
$$

- $\alpha[t][p] \in \{0, 1\}$：$res_j$ 所属子带 t 是否选择了波束 p
- $lin2db(x) = 10 \cdot \log_{10}(x)$

### Cap(fse) → 传输速率映射表
| fse 范围 | 传输速率 (bit) |
|---|---|
| $(-\infty, -10]$ | 0 |
| $(-10, 0]$ | 8 |
| $(0, 3]$ | 24 |
| $(3, 10]$ | 90 |
| $(10, 15]$ | 120 |
| $(15, 20]$ | 162 |
| $(20, +\infty)$ | 222 |

### 实际传输量（受buffer上限约束）
$$tranBuffer_i = \min(buffer_i, bufCap_i)$$

### 总传输量（优化目标）
$$T = \sum_{i=1}^{N} tranBuffer_i \quad \rightarrow \quad \text{Maximize}$$

---

## 算法提示

这是组合优化问题，可考虑：
- 贪心算法（按传输效率排序分配）
- 波束选择优化（beamMaxNum限制了总波束使用量）
- 用户-资源块匹配优化
- 局部搜索 / 模拟退火
- 动态规划（针对小规模）
