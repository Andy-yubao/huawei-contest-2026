# 2026 华为智联杯·无线程序设计大赛

> 赛题：AI话务信息预测 + 通信资源联合分配

## 知识库索引

| 文件 | 内容 | 何时查阅 |
|---|---|---|
| `docs/01_overview.md` | 赛题总览、评分公式、语言列表、入口文件 | 了解整体结构 |
| `docs/02_problem1_ai_predict.md` | 题目1完整说明（预测任务、MAPEAUC、数据格式、过滤规则） | 做题目1时 |
| `docs/03_problem2_scheduling.md` | 题目2完整说明（调度任务、fse公式、Cap映射表、约束） | 做题目2时 |
| `constraints.md` | 所有约束（语言/库/规模/编码/ZIP打包/提交目录） | **每次写代码前** |
| `schema.md` | 输入输出精确格式、样例、字段含义 | 写parser/output时 |
| `example_all/` | 官方示例代码 | 参考接口格式 |
| `docs/superpowers/specs/2026-06-30-contest-development-design.md` | **完整设计文档（旧，待更新）** | 参考用 |

## ⚠️ 核心规则（每次编码前确认）

### 语言与入口
1. **题目1 推理**：Python 3.10.12 + **仅 numpy**；入口 `model/main.py`
2. **题目1 训练**：**无任何限制！**可用 PyTorch + GPU + 任何第三方库（训练离线，仅推理受限）
3. **题目2**：**C++ (C++17, g++ -O2)**，无任何第三方库；入口 `main.cpp` + `function.cpp` + `function.h`

### 提交与打包（‼️ 搞错直接爆零）
4. **编码**：`results.csv` → **UTF-8-SIG**（带BOM）；源码 → **UTF-8**
5. **ZIP**：每次提交是含两道题的完整文件夹，直接打开即项目文件，**禁止嵌套目录**
6. **目录名**：题目1代码必须放 `model/` 文件夹（首字母**小写**）
7. **文件名**：入口文件必须用规定名称
8. **提交次数**：每天15次，包含两道题的完整代码；未完成的题用示例代码占位防爆零

### 约束
9. 题目1 **推理**：Python下仅numpy（无pandas/sklearn/torch）
10. 题目1 **训练**：**无限制**，可GPU+PyTorch+任何库
11. 题目2：**C++下仅STL，禁止任何第三方库**
12. 题目2 单用例时限：C++ 100ms（Python为200ms）
13. **不要自行假设规则** → 不确定时查 `docs/` 目录

### Git 版本管理
14. **频繁 push**：每完成一个逻辑阶段，立即 commit + push 到 GitHub；绝不积攒大量未提交修改
15. **先 pull 再改**：每次开始编码前 `git pull`，确保拿到远端最新代码
16. **不在 main 上直接改**：重大修改用 `git switch -c <分支名>` 开新分支，完成后合并回 main
17. **commit 前自查**：`git status` 确认没有误改无关文件；绝不上传 raw CSV（`train_data.csv` 等）、编译产物（`*.exe`）、ZIP 包
18. **tag 里程碑**：每次线上提交或重大突破后打 tag（如 `git tag p1-baseline-3716` 并 `git push origin <tag>`）
19. **代理已配**：本机 `gh` 需走代理 `http://127.0.0.1:10809`，已写入 `~/.bash_profile`；push 前确保 `HTTP_PROXY` / `HTTPS_PROXY` 已设

## 提交打包速查

### 每次提交的ZIP结构（含两道题）
```
submit.zip
├── model/              ← 题目1源码（小写m）
│   ├── main.py
│   ├── function.py
│   └── *.npy           ← 训练好的模型权重和标准化参数
├── results.csv         ← 题目1预测结果（UTF-8-SIG）
├── main.cpp            ← 题目2入口
├── function.cpp        ← 题目2核心
└── function.h          ← 题目2头文件
```

```bash
# 打包命令（在项目根目录执行）
zip -r submit.zip model/ results.csv main.cpp function.cpp function.h
```

---

## 🎯 线上分数（截至 2026-06-30）

| 题目 | 得分 | 满分 | 占比 |
|---|---|---|---|
| **题目1** (AI预测) | **2975.89** | 5000 | 59.5% |
| **题目2** (资源分配) | **692.21** | 未知 | — |
| **合计** | **3668.10** | — | — |

> 前排总分约 8400，题目1满分 5000，题目2满分估计 ~4000。我们还有巨大提升空间。

---

## 🧠 策略升级（2026-06-30 — 认知突破）

### 核心发现
**题目1 训练阶段无任何限制！** 之前误以为训练也必须用 numpy only，实际只有线上推理受限。训练可以 GPU + PyTorch + 任何第三方库。这彻底打开了天花板。

### 题目1 新策略：离线重火力 + 线上轻推理

| 组件 | 旧方案 (v1) | 新方案 (v2) |
|---|---|---|
| **训练框架** | NumPy 手写 SGD | PyTorch + CUDA (RTX 5080 16GB) |
| **模型架构** | 单隐层 MLP (H=128) + Ridge | Deep Tabular ResNet (3-4层) 或 Deep MLP |
| **类别特征** | One-Hot 编码（稀疏） | **nn.Embedding**（稠密实体嵌入） |
| **归一化** | 仅 Z-score 输入 | BatchNorm / LayerNorm（线上 NumPy 实现） |
| **正则化** | L2 权重衰减 | Dropout + L2 |
| **优化器** | SGD + Momentum (手写) | **AdamW** + Cosine Annealing LR |
| **损失函数** | MAE | **Huber Loss** 或可微 MAPE 近似 |
| **特征工程** | 92维/h（滞后+聚合+天气+静态+交叉） | Embedding替代One-Hot + 差分特征 + 节假日标记 |
| **推理** | `np.dot()` + `np.maximum()` | **同样简单**：`np.dot()` + 激活 + LayerNorm (NumPy公式极简) |

**关键：任何由 Linear/ReLU/GELU/LayerNorm 组成的深层网络，用 NumPy 写前向推理不超过 20 行代码。**

### 题目2 新策略：破除 SA 平原死锁

| 组件 | 旧方案 (v1) | 新方案 (v2) |
|---|---|---|
| **SA 迭代** | 20K | **500K+**（修复性能瓶颈后） |
| **目标函数** | 纯 T = Σ min(buf, bufCap) | **次级目标微扰**：T + 1e-5 × Σ bufCap |
| **波束选择** | Phase B 贪心固定 | **Beam-Mutation 融入 SA 循环**（联合优化） |
| **诊断** | 无 | 需要 Profiling 找出 20K 如此慢的原因 |

---

## 项目文件结构（更新后）

```
Huawei_contest/
├── AGENTS.md
├── docs/
│   ├── 01_overview.md
│   ├── 02_problem1_ai_predict.md
│   ├── 03_problem2_scheduling.md
│   └── superpowers/specs/
│       └── 2026-06-30-contest-development-design.md
├── constraints.md
├── schema.md
├── example_all/
├── 线上阶段数据集/
├── p1_predict/                  # 题目1（训练管线不提交，model/ 提交）
│   ├── train_numpy.py           #   [旧] NumPy训练管线 (v1, 已弃用)
│   ├── data_pipeline.py         #   数据加载清洗
│   ├── feature_engineering.py   #   特征构建 (v1)
│   ├── ridge_model.py           #   Ridge训练
│   ├── mlp_model.py             #   MLP训练 (手写SGD, v1)
│   ├── ensemble.py              #   集成
│   ├── evaluation.py            #   MAPEAUC计算
│   ├── train_torch.py           #   [新] PyTorch训练管线 (v2) ← GPU训练入口
│   ├── model_torch.py           #   [新] PyTorch模型定义 (Embedding+ResNet)
│   ├── model/                   #   ← 提交目录（小写m）
│   │   ├── main.py              #     入口
│   │   ├── function.py          #     纯NumPy推理（含LayerNorm等）
│   │   └── *.npy, *.json        #     PyTorch导出的权重
│   └── results.csv
├── p2_schedule/                 # 题目2
│   ├── main.cpp
│   ├── function.cpp             #   ← 待升级：次级目标 + Beam-SA联合 + 性能Profiling
│   ├── function.h
│   └── test_cases/
└── tools/
    ├── submit_pack.py
    └── validate_output.py
```

---

## 🔄 当前进度与下一步

### 已完成
✅ v1 全管线（NumPy训练 + C++ SA），线上 3668.10 分
✅ GPU 环境确认：RTX 5080 16GB, CUDA 13.2
✅ 策略突破：认识到训练阶段无限制

### 下一步（按优先级）

| 优先级 | 题目 | 行动 | 预期收益 |
|---|---|---|---|
| **🔴 P0** | P1 | **搭建 PyTorch 训练管线**（Embedding + Deep ResNet + AdamW） | MAPEAUC 0.59 → 0.75+ (Score → 3750+) |
| **🔴 P0** | P2 | **SA 次级目标微扰**（+ 1e-5 × Σ bufCap 打破平原死锁） | 跳出局部最优 |
| **🟡 P1** | P1 | 特征工程升级（Embedding替代One-Hot、差分特征、节假日标记） | 模型表达能力飞跃 |
| **🟡 P1** | P2 | Profiling + 性能优化 → 拉升 SA 迭代至 500K+ | 搜索空间覆盖 ×25 |
| **🟢 P2** | P2 | Beam-Mutation 融入 SA 循环（波束+用户联合优化） | 解空间尺度飞跃 |

### 目标分数
- **题目1**：2975 → 4000+（MAPEAUC 0.8+）
- **题目2**：692 → 1500+（SA 次级目标 + 500K 迭代）
- **合计**：3668 → 5500+
- **最终目标**：接近前排 8400

### 训练提醒
> ⚠️ 开始 PyTorch 训练前告知用户，一起确认训练环境（torch+cuda 版本、超参等）。

---

## 硬件环境

| 组件 | 规格 |
|---|---|
| GPU | NVIDIA GeForce RTX 5080 |
| VRAM | 16 GB (16,303 MiB) |
| CUDA | 13.2 |
| Driver | 595.97 |
| OS | Windows 11 Home |
