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

## 动态状态（优先于本文档中的历史描述）

| 文档 | 内容 | 何时查阅 |
|---|---|---|
| `docs/P1_STATUS.md` | 当前P1状态、可信基线、未解决问题、下一阶段任务 | **每次开始P1工作前** |
| `docs/P1_EXPERIMENTS.md` | 所有实验记录（含commit、参数、结果、是否可信） | 涉及训练或对比模型时 |
| `docs/P1_DECISIONS.md` | 已确认的长期设计决策（不可擅自推翻） | **每次开始P1工作前** |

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

## 代理执行规则

编码代理（Claude Code、ChatGPT Codex 等）的职责是实现和调试，不是擅自重新设计模型。

1. **用户给出的阶段规格高于代理自己的优化建议。** 即使代理认为有更好的架构/损失/特征，也必须先报告并等待批准，不得自行替换。
2. **发现规格与代码冲突时停止并报告**，不要猜测意图后继续。
3. **不得顺手修改任务范围外的问题**（如"顺便优化了特征"、"顺手改了验证切分"）。
4. **不得在没有明确批准时开始长时间训练**（>1分钟的GPU训练）。
5. **每次完成后必须报告**：修改了哪些文件、运行了哪些测试、是否有未解决的问题。
6. **所有模型设计决策由用户提供**，代理负责正确实现、调试和验证。

---

## 项目文件结构

```
Huawei_contest/
├── AGENTS.md              ← 共享规则（所有代理读取）
├── CLAUDE.md              ← Claude Code 专属指令（导入 AGENTS.md）
├── constraints.md         ← 硬约束（编码、目录、ZIP）
├── schema.md              ← 精确 I/O 格式
├── docs/                  ← 赛题文档 + P1_STATUS / P1_EXPERIMENTS / P1_DECISIONS
├── p1_predict/            ← 题目1：训练管线（不提交）+ model/（提交）
│   ├── train_numpy.py     ← [旧] NumPy 训练管线 (v1, 已弃用)
│   ├── train_torch.py     ← [新] PyTorch 训练管线 (v2) — GPU 训练入口
│   ├── model_torch.py     ← [新] PyTorch 模型定义
│   ├── model/             ← 提交目录（小写m）
│   │   ├── main.py        ← 推理入口（纯 NumPy）
│   │   ├── function.py    ← 推理核心（纯 NumPy）
│   │   └── *.npy, *.json  ← 导出权重和元数据
│   └── ...
├── p2_schedule/           ← 题目2：C++ 求解器
│   ├── main.cpp
│   ├── function.cpp
│   ├── function.h
│   └── test_cases/
├── tools/                 ← 打包和验证脚本
│   ├── submit_pack.py
│   └── validate_output.py
└── 线上阶段数据集/        ← 竞赛数据（禁止修改）
```

---

## 硬件环境

| 组件 | 规格 |
|---|---|
| GPU | NVIDIA GeForce RTX 5080 |
| VRAM | 16 GB (16,303 MiB) |
| CUDA | 13.2 |
| Driver | 595.97 |
| OS | Windows 11 Home |
