# 华为智联杯·无线程序设计大赛 — 开发设计方案

> 日期：2026-06-30 | 状态：已确认

## 1. 总体策略

### 1.1 开发顺序：严格串行（方案A）

| 阶段 | 时间 | 内容 |
|---|---|---|
| Phase 1-3 | 约3天 | 题目1：AI话务预测（特征工程 + Ridge + MLP + 集成） |
| Phase 4-5 | 约2天 | 题目2：通信资源分配（交替初始化 + SA + 贪心微调） |

- **提交规则**：每次提交含两道题完整代码；未完成的题用示例代码占位
- **每次15次/天**：质量优先，关键节点做A/B线上对比

### 1.2 语言选择

| 题目 | 语言 | 第三方库 |
|---|---|---|
| 题目1（AI预测） | Python 3.10.12 | numpy only |
| 题目2（资源分配） | C++ (C++17) | 无任何第三方库 |

- 题目2 选择C++原因：100ms时限下，SA需要百万次迭代，C++原生性能比Python(200ms)实际快10-50倍

### 1.3 核心原则

- **本地评估优先**：充分验证后再提交，不浪费提交机会
- **防爆零检查**：每次提交前自动校验编码(UTF-8-SIG)、表头、行数、目录结构
- **关键决策点 A/B**：15次/天的余量支持在架构选择时用线上反馈

---

## 2. 题目1：AI话务信息预测

### 2.1 数据管线

```
train_data.csv → 按"小区名称"分组 → 时序片段
parameter.csv → 按"小区名称"做字典映射 → 静态特征
weather.csv   → 按"日期(date)"做字典映射 → 天粒度展开到24小时
```

#### NIL处理

1. 优先：同一小区时间序列内 前向填充 → 后向填充（凌晨基站关断导致连续NIL）
2. 后备：按 (小区, 小时) 求历史均值填充
3. 额外添加 NIL 标记特征（0/1列），让模型知道原始缺失位置

#### 训练/验证切分

- 滑动窗口：每336h为输入，紧接24h为标签，步长24h（或可重叠）
- 本地验证：全局统一取**最后3天**做hold-out
- **严格时间截断**：验证集的历史特征与训练集标签无时间重叠，防数据泄露

#### 标准化

- 所有连续特征在训练集上计算 μ / σ，保存为参数文件
- 目标标签（96维）同样 Z-score 缩放：$x_{scaled} = \frac{x - \mu}{\sigma + \epsilon}$，$\epsilon = 10^{-8}$
- 预测后反标准化还原

#### 全局词表

- 天气类别、覆盖场景：预扫描全数据集建固定字典，推理时未见类别归入"其他"
- 杜绝每个batch动态生成one-hot导致维度不对齐

### 2.2 特征工程

#### 时间特征（从"时间"字段解析）

| 特征 | 编码 |
|---|---|
| 小时 (0-23) | sin/cos 双变量 |
| 星期几 (0-6) | sin/cos 双变量 |
| 是否工作日 | 0/1 二值 |

#### 滞后特征（MIMO架构：仅用336h历史真实值）

| 滞后 | 含义 |
|---|---|
| t-1, t-2, t-3 | 短期趋势 |
| t-24, t-48 | 日周期（潮汐效应核心） |
| t-168 | 周周期 |

- 预测第h小时的 lag24 取输入窗口 `[336 - (24-h)]` 位置的真实值
- **不依赖预测中间结果**，无误差累积，矩阵化计算

#### 聚合特征

| 特征 | 计算方式 |
|---|---|
| 24h滑动均值 | 输入窗口最后24h每个KPI的均值 |
| 12h滑动均值 | 输入窗口最后12h每个KPI的均值 |
| 日间/夜间均值比 | 8-20点均值 / 20-8点均值 |
| 最近3天趋势 | 闭式解一元线性回归斜率：$\beta = \frac{n\sum xy - \sum x \sum y}{n\sum x^2 - (\sum x)^2}$ |

#### 天气特征（天粒度→按日期展开到小时）

| 原始字段 | 处理方式 |
|---|---|
| 天气类别 | one-hot |
| 最高/最低/平均温度 | 保留原值(float) |
| 降水量 | 保留原值 + 二值标记"是否降雨" |
| 相对/绝对湿度 | 保留原值 |
| 风速/最大风速 | 保留原值 |

#### 站点工参特征（静态）

| 原始字段 | 处理方式 |
|---|---|
| 覆盖场景 | one-hot (~20类) |
| 方位角 | sin/cos 双变量 |
| 横/纵坐标 | 保留原值 + min-max归一化 |

#### 交叉特征

| 交叉 | 理由 |
|---|---|
| 覆盖场景 × 是否降雨 | 风景区 vs 商业区下雨影响不同 |
| 小时 × 覆盖场景 | 高校白天 vs 夜间话务模式差异 |
| 是否工作日 × 小时 | 办公区潮汐效应在工作日才出现 |

### 2.3 模型架构

#### 模型1：Ridge回归（基线）

- 多输出：$W_{[D \times 96]} = (X^T X + \lambda I)^{-1} X^T Y$
- 实现：`np.linalg.solve(X.T @ X + lamb * eye(D), X.T @ Y)` → **不用 inv()**
- λ 搜索：3折时间序列交叉验证，候选 {0.01, 0.1, 1, 10, 100}
- 训练速度：秒级

#### 模型2：浅层MLP（主力）

```
输入 [N×D] → 隐藏层 [N×H] + ReLU → 输出 [N×96] (Linear)
```

| 参数 | 设计 |
|---|---|
| 隐藏层数 | 1 |
| 隐藏单元 H | 搜索 {64, 128, 256}，默认128 |
| 激活 | ReLU: f(x)=max(0,x), f'(x)=1(x>0) |
| 损失 | **MAE** (L1 Loss)，与MAPEAUC的绝对误差对齐 |
| 优化器 | SGD + Momentum: v←βv+(1-β)∇W, W←W-αv |
| 学习率 | 初始0.01，每epoch衰减0.99 |
| 正则化 | L2权重衰减 |
| Batch | Mini-batch 64或128 |
| 梯度缩放 | **除以Batch Size**: ∇W = (1/B)Xᵀ(Ŷ-Y) |
| 初始化 | He: W ~ N(0, sqrt(2/d_in)) |
| 早停 | 验证MAPEAUC连续10epoch不提升 → 回滚最优权重 |

#### 模型3：加权集成

```
Final_Pred = α × Pred_Ridge + (1-α) × Pred_MLP
α 在验证集上搜索 {0, 0.25, 0.5, 0.75, 1.0}
```

### 2.4 输出：results.csv

- 编码：**UTF-8-SIG**（带BOM）
- 必须含表头
- 每336行test → 24行result
- KPI值 ≥ 0（clip负值为0）
- `df.to_csv('results.csv', index=False, encoding='utf-8-sig')`

### 2.5 本地评估管线

- 在hold-out验证集上计算 MAPEAUC
- 公式：过滤NIL + 5%分位数极端低值 → 计算 R{0.2,0.3,0.4,0.5} → AUC = 0.25×ΣR → Score = max(100, 5000×AUC)
- 作为模型选择的唯一指标

---

## 3. 题目2：通信资源联合分配

### 3.1 语言：C++ (C++17, g++ -O2)

### 3.2 输入解析

```
stdin → 3+M+2N+T行固定结构
解析后预计算（提取到SA循环外）:
  - cap_sum[i] = Σ_p CAP[i][p]
  - res_to_sub[K]: 资源块→子带映射
  - penalty_LUT[11]: 共享衰减查表
```

### 3.3 数据结构（全部静态数组，1-based索引，零堆分配）

**绝对禁止**在SA循环内使用 `std::vector`、`new`、`malloc`、`std::set`。堆分配开销会瞬间吃光100ms。

```cpp
#define MAX_N 55    // N ≤ 50，留padding
#define MAX_P 35    // P ≤ 32
#define MAX_K 40    // K ≤ 36
#define MAX_T 20    // T ≤ 18

// 实时状态缓存（SA过程中不断原地修改）
int    res_users[MAX_K][12];    // 资源块j上的用户列表（最多10+1个）
int    res_user_cnt[MAX_K];     // 资源块j上当前用户数量
int    sub_beams[MAX_T][MAX_P]; // 子带t的波束列表
int    sub_beam_cnt[MAX_T];     // 子带t上当前波束数量
double current_bufCap[MAX_N];   // 用户当前bufCap（用于极速ΔT计算）

// 输入参数（解析后保持不变）
double cap[N+1][P+1];           // CAP[i][p]，1-based
int    buffer[N+1];             // buffer[i]
double SINR[N+1];               // SINR[i]
```

### 3.4 算法：交替初始化 → 模拟退火 → 贪心微调

#### 阶段A：全量波束假设 + 初始匹配

1. 假设所有 α[t][p]=1（全波束可用）
2. 跑贪心用户-资源块匹配 → 得到初始 (用户, 资源块) 映射
3. 确定每个子带的真实调度用户集

#### 阶段B：波束裁剪

1. 基于真实用户计算 score(t,p) = Σ cap[i][p]
2. 每子带保底1个最高分波束
3. 剩余配额按全局score贪心分配，满足 beamMaxNum 约束

#### 阶段C：二次重配

- 带着裁剪后的 α[t][p] 矩阵，再跑一次贪心匹配

#### 贪心匹配核心：边际收益 ΔT

- 每次分配计算：加入用户前后的总传输量变化
- RU共享场景：比较 (独占)、(共享)、(放空闲块) 三种方案
- 维护 remaining_buffer[i]，分配后扣减
- 只在 ΔT > 0 时执行分配

#### 模拟退火

| 组件 | 设计 |
|---|---|
| 初始解 | 交替优化产出 |
| 温度调度 | T₀ = 初始解fse×10%, 衰减系数 0.95 |
| 终止温度 | T₀ × 10⁻³ |
| 接受准则 | 提升必接受；下降以 P = exp(ΔT/T) 概率接受 |
| 时间控制 | 90ms硬截止（留10ms余量做输出） |

扰动算子：
- Swap：交换两个用户的资源块
- Reassign：重新分配某资源块给另一合法用户
- Add/Drop：增减用户资源块
- **Beam-Mutation**：随机替换某子带的一个波束，重算受影响用户

收尾：退火结束后跑纯贪心微调（只接受提升）

### 3.5 C++性能优化清单

#### 1. 高频数学运算彻底查表化

`penalty_LUT[k] = 10.0 * log10(1.0 / k)`，硬编码在全局区：

```cpp
const double penalty_LUT[11] = {
    0.0,        // index 0 (占位)
    0.0,        // 1用户: 10*log10(1)
    -3.0103,    // 2用户: 10*log10(0.5)
    -4.7712,    // 3用户: 10*log10(0.333)
    -6.0206,    // 4用户
    -6.9897,    // 5用户
    -7.7815,    // 6用户
    -8.4510,    // 7用户
    -9.0309,    // 8用户
    -9.5424,    // 9用户
    -10.0000    // 10用户
};
```

Cap映射表同样内联展开（不用二分）：

```cpp
inline int cap_lookup(double fse) {
    if (fse <= -10.0) return 0;
    if (fse <= 0.0)   return 8;
    if (fse <= 3.0)   return 24;
    if (fse <= 10.0)  return 90;
    if (fse <= 15.0)  return 120;
    if (fse <= 20.0)  return 162;
    return 222;
}
```

#### 2. O(1) 增量ΔT（边际收益）极速计算

每次扰动只重算受影响用户，不重算全局T：

```cpp
// 尝试将用户 u 加入资源块 res（res上已有同组用户）
double delta_T = 0.0;

// Step 1: 减去修改前受影响用户对总分的贡献
for (int k = 0; k < res_user_cnt[res]; ++k) {
    int eu = res_users[res][k];
    delta_T -= min((double)buffer[eu], current_bufCap[eu]);
}
delta_T -= min((double)buffer[u], current_bufCap[u]);

// Step 2: 模拟分配 → 重算res上fse → temp_bufCap（使用 penalty_LUT 查表）

// Step 3: 加上修改后的新贡献
for (int k = 0; k < res_user_cnt[res]; ++k) {
    int eu = res_users[res][k];
    delta_T += min((double)buffer[eu], temp_bufCap[eu]);
}
delta_T += min((double)buffer[u], temp_bufCap[u]);

// Step 4: 退火接受判定
if (delta_T > 0 || (exp(delta_T / temperature) > fast_rand_01(rng_state))) {
    // 接受：覆盖 current_bufCap，更新 res_users
} else {
    // 拒绝：丢弃 temp_bufCap
}
```

#### 3. XorShift32 极速PRNG

替代 `rand()`（某些Linux下有多线程锁开销），纳秒级随机数：

```cpp
uint32_t xorshift32(uint32_t& state) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

inline double fast_rand_01(uint32_t& state) {
    return xorshift32(state) * (1.0 / 4294967296.0);
}
```

#### 4. 快读 I/O

```cpp
int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    // ...
}
```

#### 5. SA循环零堆分配 + 增量重算

SA热点循环内禁止任何 `std::vector`/`new`/`malloc`/`std::set`。全部静态数组 + 增量fse重算仅触及受影响用户，不重算全局。

### 3.6 输出格式（stdout）

```
前T行: beam_count [b1 b2 ...]  （bean_count=0时无后续数字）
后N行: res_count [sb1 rid1 sb2 rid2 ...]
```

输出前过校验：
- 有用户调度的子带 beam_count > 0
- 所有子带波束总数 ≤ beamMaxNum
- rid ∈ 所属子带、用户不重复分配同一资源块
- 共享用户 ∈ 同RU 或 均为SU
- 行数 = T + N

### 3.7 本地测试

- 利用 `线上阶段数据集/调度开放示例/*.in` 做回归测试
- Python脚本生成随机合法输入覆盖边界（M=0、全SU、beamMaxNum极小）

---

## 4. 工程结构

### 4.1 题目1：训练/推理边界

- **训练管线**（不提交）：`p1_predict/` 下除 `Model/` 外的所有文件 — 负责数据加载、特征工程、模型训练、权重导出
- **推理管线**（提交）：`model/` 目录 — 仅含 `main.py` + `function.py`
- **权重传递**：训练完成后将模型权重导出为 `.npy` 文件（numpy原生格式，无需额外库）存入 `model/`，推理时 `np.load()` 加载
- **关键**：`model/function.py` 包含完整的推理函数（特征构建 + 前向传播 + 预测），不依赖训练管线中的其他文件

```
Huawei_contest/
├── p1_predict/                        # 题目1
│   ├── data_pipeline.py               #   训练用：数据加载清洗
│   ├── feature_engineering.py         #   训练用：特征构建
│   ├── ridge_model.py                 #   训练用：Ridge训练 + 权重导出
│   ├── mlp_model.py                   #   训练用：MLP训练 + 权重导出
│   ├── ensemble.py                    #   训练用：α搜索 + 融合
│   ├── evaluation.py                  #   训练用：MAPEAUC计算
│   ├── train.py                       #   训练入口
│   ├── model/                         #   ← 提交目录（小写m）
│   │   ├── main.py                    #     入口：加载权重 → 推理 → 输出results.csv
│   │   ├── function.py                #     推理逻辑：特征构建 + 前向传播
│   │   ├── ridge_W.npy                #     Ridge权重矩阵 [D×96]
│   │   ├── mlp_W1.npy, mlp_W2.npy    #     MLP权重
│   │   ├── mlp_b1.npy, mlp_b2.npy    #     MLP偏置
│   │   ├── scaler_mu.npy              #     特征均值
│   │   ├── scaler_sigma.npy           #     特征标准差
│   │   ├── target_mu.npy              #     目标均值（反标准化用）
│   │   ├── target_sigma.npy           #     目标标准差
│   │   ├── vocab_weather.json         #     天气词表（或npy）
│   │   └── vocab_scene.json           #     场景词表
│   └── results.csv
│
├── p2_schedule/                       # 题目2
│   ├── main.cpp                       # 入口
│   ├── function.cpp                   # 核心算法
│   ├── function.h
│   ├── test_local.cpp                 # 本地测试
│   └── test_cases/
│
└── tools/                             # 共享工具
    ├── submit_pack.py                 # 打包脚本
    └── validate_output.py             # 输出校验
```

### 提交打包

```bash
# 提交根目录结构
model/         # 题目1源码
results.csv    # 题目1预测结果
main.cpp       # 题目2入口
function.cpp   # 题目2核心
function.h     # 题目2头文件
```

---

## 5. 开发里程碑

| 里程碑 | 内容 | 产出 |
|---|---|---|
| M1 | 数据管线 + Ridge基线 | 本地MAPEAUC基线分数 |
| M2 | 特征工程 + MLP + 集成 | 题目1最优模型 |
| M3 | 题目1首次正式提交 | 线上分数（题目2占位） |
| M4 | C++解析 + 交替初始化 | 题目2合法解 |
| M5 | SA + 全部C++优化 | 题目2高质量解 |
| M6 | 两题联合调优 + 最终提交 | 最优组合 |

### 每次提交前自动校验

1. results.csv 表头完整性
2. results.csv 行数 = test_data行数 / 14（每336行→24行）
3. results.csv 编码 = UTF-8-SIG
4. 所有KPI值 ≥ 0
5. ZIP结构合法（无嵌套目录）

---

## 6. 已确认的决策记录

- ✅ 题目1 Python + numpy，题目2 C++ 无库
- ✅ MIMO直接多步预测（不用递归滚动）
- ✅ Z-score全局标准化（含目标标签）
- ✅ 全局词表 + 闭式斜率替代polyfit
- ✅ MAE loss替代MSE（与MAPEAUC对齐）
- ✅ 梯度除以Batch Size
- ✅ 严格时间截断防数据泄露
- ✅ Ridge用 `np.linalg.solve` 不用 `inv`
- ✅ 交替优化替代单向波束选择
- ✅ 边际收益ΔT替代绝对效率贪心
- ✅ 模拟退火 + Beam-Mutation替代爬山法
- ✅ penalty_LUT + XorShift + 零堆分配 + 增量fse
