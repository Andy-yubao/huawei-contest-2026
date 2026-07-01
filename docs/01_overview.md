# 2026 华为智联杯·无线程序设计大赛 —— 赛题总览

## 两道题目

| | 题目1：AI话务信息预测 | 题目2：通信资源联合分配 |
|---|---|---|
| **类型** | 时序预测（AI题） | 组合优化（传统算法题） |
| **支持语言** | C (C11) / C++ (C++17) / Java (OpenJDK 1.8) / **Python (3.10.12)** | C (C11) / C++ (C++17) / Java (OpenJDK 1.8) / Python (3.10.12) |
| **Python限制** | 仅 numpy（问题本身限制） | 仅 numpy（如有使用） |
| **输入** | CSV文件 | 标准输入（stdin） |
| **输出** | results.csv（UTF-8-SIG编码） | 标准输出（stdout） |
| **满分** | 5000（基础分100） | 各用例累加 |
| **评分指标** | MAPEAUC（MAPE分布的AUC） | 传输数据量 / 基线 |
| **提交目录** | ZIP根目录 + `model/` 文件夹 | ZIP根目录（无子文件夹） |

## 语言与入口文件

| 语言 | 题目1 入口文件 | 题目2 入口文件 | 编译命令 |
|---|---|---|---|
| **Python** | `model/main.py`, `model/function.py` | `main.py`, `function.py` | python3 (3.10.12) |
| **C++** | `model/main.cpp`, `model/function.cpp`, `model/function.h` | `main.cpp`, `function.cpp`, `function.h` | g++ -O2 -std=c++17 |
| **C** | `model/main.c`, `model/function.c`, `model/function.h` | `main.c`, `function.c`, `function.h` | gcc -O2 -std=c11 |
| **Java** | `model/Main.java`, `model/Function.java` | `Main.java`, `Function.java` | javac --release 8 |

## 评分规则

$$
\text{Final\_Score} = \text{Score\_Problem1} + \text{Score\_Problem2}
$$

同分时先提交者获胜。

### 题目1得分公式
$$
MAPEAUC = 0.25 \times (R_{0.2} + R_{0.3} + R_{0.4} + R_{0.5})
$$
$$
Score = \max(100, 5000 \times MAPEAUC)
$$

### 题目2得分公式
对每个测试用例 i：
- 超时或违反约束：$Score_i = 0$
- 否则：$Score_i = \frac{T_i}{T_{base,i}} \times 100$

最终 $Score = \sum Score_i$
