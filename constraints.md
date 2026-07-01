# 约束汇总

## 题目1：AI话务信息预测

### 语言与环境
| ✔ 允许 | ✖ 禁止 |
|---|---|
| Python 3.10.12 | 其他Python版本 |
| C (C11) / C++ (C++17) / Java (OpenJDK 1.8) | |
| numpy（Python下唯一允许的第三方库） | pandas, scipy, sklearn |
| Python标准库 | torch, tensorflow, jax, keras |
| | xgboost, lightgbm, catboost |
| | 任何其他第三方库 |

### 数据约束
- 输入窗口：连续14天 × 24小时 = **336行**/小区
- 输出窗口：未来 **24小时**/小区
- 训练集每个小区 ≥ 15天数据（可滑动窗口生成多个样本）
- NIL值需预处理（填充或剔除）
- 评分前会自动过滤NIL和极端低值（各KPI的5%分位数以下）

### 输出约束
- 文件名：`results.csv`
- 必须包含表头
- 每行格式与test_data.csv一致
- 336行test_data → 24行results（每小区）
- test_data与results的"小区名称"一致、"时间"连续

### 提交目录结构
```
ZIP根目录/
├── model/                  ← 必须小写m
│   ├── main.py            ← 入口（Python）
│   ├── function.py
│   └── (其他辅助代码)
└── results.csv            ← 预测结果
```

---

## 题目2：通信资源联合分配

### 语言与环境
| ✔ 允许 | ✖ 禁止 |
|---|---|
| C (C11): gcc -O2 -std=c11 | 其他C/C++版本 |
| C++ (C++17): g++ -O2 -std=c++17 | boost, eigen |
| Java (OpenJDK 1.8): javac --release 8 | 任何其他第三方库 |
| Python (3.10.12): python3 | |
| 各语言标准库 | |

### 问题规模约束
| 参数 | 范围 |
|---|---|
| 波束数 P | ≤ 32 |
| 用户数 N | ≤ 50 |
| 资源块数 K | 1 < K ≤ 36 |
| 子带数 T | ≤ 18 |
| 波束使用上限 beamMaxNum | [1, 255] |
| MU集合数 M | ≤ 8 |
| 每个RU大小 | [2, 10] |
| SU大小 | < 30 |

### 算法约束
1. 每个子带分配的波束数 ≤ P，且存在用户调度的子带波束集不能为空
2. 所有子带波束总数 ≤ beamMaxNum
3. 每个资源块只能分配给一个用户？（RU中的用户可以共享同一资源块）
4. 同一用户不允许重复分配相同资源块
5. 同一资源块上的用户必须属于同一RU 或 属于SU
6. 分配给用户的资源块必须属于其分配的子带

### 输入输出
- 输入：标准输入（stdin）
- 输出：标准输出（stdout）
- 禁止文件读写、禁止网络访问

### 提交目录结构
```
ZIP根目录/
├── main.py (或 main.cpp / Main.java / main.c)
├── function.py (或 function.cpp / Function.java / function.c)
├── function.h (C/C++用)
└── (其他辅助代码)
```
**注意**：题目2文件在ZIP根目录，不要嵌套子文件夹。

---

## 文件编码要求（‼️ 防爆零关键）
| 文件类型 | 编码 | 说明 |
|---|---|---|
| **CSV文件**（results.csv等） | **UTF-8-SIG**（带BOM） | 默认UTF-8会导致判题器读表头失败 |
| **源码文件**（.py/.cpp/.c/.java/.h） | **UTF-8** | 标准UTF-8，无BOM |

```python
# ✅ 正确写法
df.to_csv('results.csv', index=False, encoding='utf-8-sig')

# ❌ 错误写法
df.to_csv('results.csv', index=False)  # 默认编码不是utf-8-sig
df.to_csv('results.csv', index=False, encoding='utf-8')
```

## ZIP打包规范（‼️ 防爆零关键）
- ZIP直接打开即为项目文件，**绝对不能有额外一层目录嵌套**
- 平台不对嵌套目录进行处理
- ❌ 错误：`Huawei_contest.zip → Huawei_contest/model/main.py`
- ✅ 正确：`Huawei_contest.zip → model/main.py`（题目1）或 `main.py`（题目2）

```bash
# ✅ 正确打包方式（在项目目录内执行）
zip -r submit.zip model/ results.csv    # 题目1
zip -r submit.zip main.py function.py   # 题目2

# ❌ 错误打包方式（多了一层）
zip -r submit.zip Huawei_contest/       # 多余嵌套！
```

## 通用约束
- 在线评测平台提交
- 单进程运行
- 不可访问网络
- 同分时先提交者获胜
- 时间/内存有严格上限，建议预留时间冗余
