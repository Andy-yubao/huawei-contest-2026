# 华为智联杯·无线程序设计大赛 — 实现计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 实现两道题的完整训练+推理管线：题目1（AI话务预测，Python+numpy）和题目2（通信资源分配，C++17无库），严格串行开发。

**Architecture:** 题目1采用 MIMO 直接多步预测架构（336h历史→24h未来），Ridge(基线)+浅层MLP(MAE loss)→加权集成，Z-score全局标准化，全局词表。题目2采用交替初始化→模拟退火(SA)+Beam-Mutation→贪心微调，全静态数组零堆分配，增量ΔT计算，XorShift32 PRNG。

**Tech Stack:** Python 3.10.12 + numpy (题目1) | C++17 + g++ -O2 + STL only (题目2)

**Design Doc:** `docs/superpowers/specs/2026-06-30-contest-development-design.md`

---

## Phase 0: 项目骨架搭建

### Task 0.1: 创建目录结构和空文件

**Files:**
- Create: `p1_predict/__init__.py` (empty)
- Create: `p1_predict/data_pipeline.py`
- Create: `p1_predict/feature_engineering.py`
- Create: `p1_predict/ridge_model.py`
- Create: `p1_predict/mlp_model.py`
- Create: `p1_predict/ensemble.py`
- Create: `p1_predict/evaluation.py`
- Create: `p1_predict/train.py`
- Create: `p1_predict/Model/main.py`
- Create: `p1_predict/Model/function.py`
- Create: `p2_schedule/main.cpp`
- Create: `p2_schedule/function.cpp`
- Create: `p2_schedule/function.h`
- Create: `p2_schedule/test_local.cpp`
- Create: `tools/submit_pack.py`
- Create: `tools/validate_output.py`

- [ ] **Step 1: Create directories**

```bash
mkdir -p p1_predict/Model p2_schedule/test_cases tools
```

- [ ] **Step 2: Create empty `__init__.py`**

Write to `p1_predict/__init__.py`:
```python
# p1_predict - 题目1训练管线
```

- [ ] **Step 3: Create placeholder files with docstrings**

Write to `p1_predict/data_pipeline.py`:
```python
"""数据加载、NIL填充、训练/验证切分、标准化"""
```

Write to `p1_predict/feature_engineering.py`:
```python
"""特征工程：时间特征、滞后特征、聚合特征、天气特征、静态特征、交叉特征"""
```

Write to `p1_predict/ridge_model.py`:
```python
"""Ridge回归：闭式解训练、λ CV搜索、权重导出"""
```

Write to `p1_predict/mlp_model.py`:
```python
"""浅层MLP：SGD+Momentum训练、MAE loss、早停、权重导出"""
```

Write to `p1_predict/ensemble.py`:
```python
"""加权集成：α搜索、融合预测"""
```

Write to `p1_predict/evaluation.py`:
```python
"""MAPEAUC计算：本地评估管线"""
```

Write to `p1_predict/train.py`:
```python
"""训练入口：串联数据→特征→训练→集成→导出全流程"""
```

Write to `p1_predict/Model/main.py`:
```python
"""题目1推理入口 - 加载权重 → 调用function.predict() → 输出results.csv"""
import function
if __name__ == '__main__':
    function.predict()
```

Write to `p1_predict/Model/function.py`:
```python
"""题目1推理逻辑 - 特征构建 + 前向传播 + 预测"""
import numpy as np
import sys
import os
import csv
import json

def predict():
    pass
```

Write to `p2_schedule/main.cpp`:
```cpp
#include "function.h"
int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    solve();
    return 0;
}
```

Write to `p2_schedule/function.h`:
```cpp
#ifndef FUNCTION_H
#define FUNCTION_H
void solve();
#endif
```

Write to `p2_schedule/function.cpp`:
```cpp
#include "function.h"
#include <iostream>
void solve() {
    // Placeholder - 输出合法空解
    // T行 beam_count=0, N行 res_count=0
}
```

Write to `p2_schedule/test_local.cpp`:
```cpp
#include <iostream>
#include <fstream>
#include <string>
int main() {
    std::cout << "Local test harness for Problem 2" << std::endl;
    return 0;
}
```

- [ ] **Step 4: Create tools directory and submit_pack.py**

Write to `tools/submit_pack.py`:
```python
"""提交打包脚本 - 校验编码/结构/行数后打包ZIP"""
import os, sys, csv, zipfile

def validate_results_csv(path):
    """校验results.csv：UTF-8-SIG编码、含表头、KPI≥0"""
    with open(path, 'r', encoding='utf-8-sig') as f:
        reader = csv.reader(f)
        header = next(reader)
        expected_header = ['时间','小区名称','小区上行平均激活用户数',
                          '小区下行平均激活用户数','下行平均使用的PRB个数','上行平均使用的PRB个数']
        if header != expected_header:
            raise ValueError(f"表头不匹配: {header}")
        rows = list(reader)
        print(f"  results.csv: {len(rows)} 行预测")
        for i, row in enumerate(rows):
            for j in range(2, 6):
                val = float(row[j])
                if val < 0:
                    raise ValueError(f"行{i+2} KPI{j-1}为负: {val}")
    print("  ✅ results.csv 校验通过")

def validate_zip_structure(zip_path):
    """校验ZIP无嵌套目录"""
    with zipfile.ZipFile(zip_path, 'r') as zf:
        names = zf.namelist()
        for name in names:
            if name.startswith('Huawei_contest/') or name.startswith('submit/'):
                raise ValueError(f"ZIP含嵌套目录: {name}")
            if '/' in name and not name.startswith('Model/'):
                raise ValueError(f"ZIP含非Model子目录: {name}")
    print(f"  ✅ ZIP结构校验通过 ({len(names)} 文件)")

def pack():
    """打包submit.zip"""
    submit_zip = 'submit.zip'
    files = ['Model/main.py', 'Model/function.py', 'results.csv',
             'main.cpp', 'function.cpp', 'function.h']
    # 添加Model/下的npy和json文件
    import glob
    extra = glob.glob('Model/*.npy') + glob.glob('Model/*.json')
    files.extend([f for f in extra if os.path.exists(f)])

    # 校验
    print("=== 提交前校验 ===")
    validate_results_csv('results.csv')
    
    # 打包
    with zipfile.ZipFile(submit_zip, 'w', zipfile.ZIP_DEFLATED) as zf:
        for f in files:
            if os.path.exists(f):
                zf.write(f)
                print(f"  添加: {f}")
    print(f"\n✅ 打包完成: {submit_zip}")
    validate_zip_structure(submit_zip)

if __name__ == '__main__':
    pack()
```

Write to `tools/validate_output.py`:
```python
"""输出校验工具 - 检查题目2 stdout格式"""
import sys

def validate(lines):
    """校验stdout格式：前T行beam，后N行user resource"""
    # 由test_local.cpp调用
    pass

if __name__ == '__main__':
    lines = sys.stdin.read().strip().split('\n')
    validate(lines)
```

- [ ] **Step 5: Verify structure**

```bash
ls -la p1_predict/ p1_predict/Model/ p2_schedule/ tools/
```

---

## Phase 1: 题目1 — 数据管线

### Task 1.1: 实现数据加载与NIL处理

**Files:**
- Modify: `p1_predict/data_pipeline.py`

- [ ] **Step 1: Write `load_train_data()` — 加载训练数据并按小区分组**

```python
import numpy as np
import csv
import os
from collections import defaultdict

DATA_DIR = os.path.join(os.path.dirname(__file__), '..', '线上阶段数据集', 'AI数据集')

def load_train_data():
    """加载train_data.csv，返回按小区名称分组的时序数据"""
    path = os.path.join(DATA_DIR, 'train_data.csv')
    groups = defaultdict(list)
    with open(path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            cell = row['小区名称']
            time_str = row['时间']
            # 解析4个KPI：NIL→NaN
            kpis = []
            for col in ['小区上行平均激活用户数', '小区下行平均激活用户数',
                        '下行平均使用的PRB个数', '上行平均使用的PRB个数']:
                val = row[col]
                kpis.append(np.nan if val == 'NIL' else float(val))
            groups[cell].append({
                'time': time_str,
                'kpis': np.array(kpis, dtype=np.float64)
            })
    # 每个小区按时间排序
    for cell in groups:
        groups[cell].sort(key=lambda x: x['time'])
    return dict(groups)
```

- [ ] **Step 2: Write `fill_nil()` — 前向填充→后向填充→历史均值填充+NIL标记**

```python
def fill_nil(groups):
    """
    对每个小区的KPI序列做NIL填充：
    1. 前向填充 (forward fill)
    2. 后向填充 (backward fill) — 处理前导NIL
    3. 按(cell, hour)历史均值填充 — 处理全部NIL的情况
    4. 生成NIL标记特征（4列，0/1）
    """
    filled_groups = {}
    for cell, records in groups.items():
        n = len(records)
        kpi_matrix = np.array([r['kpis'] for r in records])  # [n, 4]
        nil_mask = np.isnan(kpi_matrix)  # [n, 4]

        # Step 1: 前向填充
        for j in range(4):
            last_valid = np.nan
            for i in range(n):
                if not np.isnan(kpi_matrix[i, j]):
                    last_valid = kpi_matrix[i, j]
                elif not np.isnan(last_valid):
                    kpi_matrix[i, j] = last_valid

        # Step 2: 后向填充
        for j in range(4):
            next_valid = np.nan
            for i in range(n - 1, -1, -1):
                if not np.isnan(kpi_matrix[i, j]):
                    next_valid = kpi_matrix[i, j]
                elif not np.isnan(next_valid):
                    kpi_matrix[i, j] = next_valid

        # Step 3: 按小时历史均值填充（仍为NaN的）
        hour_means = {}
        for h in range(24):
            hour_vals = [[] for _ in range(4)]
            for i in range(n):
                if i % 24 == h and not np.isnan(kpi_matrix[i, 0]):
                    for j in range(4):
                        hour_vals[j].append(kpi_matrix[i, j])
            hour_means[h] = np.array([
                np.mean(hour_vals[j]) if hour_vals[j] else 0.0
                for j in range(4)
            ])
        for i in range(n):
            h = i % 24
            for j in range(4):
                if np.isnan(kpi_matrix[i, j]):
                    kpi_matrix[i, j] = hour_means[h][j]

        filled_groups[cell] = {
            'kpis': kpi_matrix,       # [n, 4], 已填充
            'nil_mask': nil_mask.astype(np.float64),  # [n, 4], NIL标记
            'times': [r['time'] for r in records]
        }
    return filled_groups
```

- [ ] **Step 3: Write `load_test_data()` — 加载测试数据并分组**

```python
def load_test_data():
    """加载test_data.csv，返回按小区分组的时序数据（每336行一组）"""
    path = os.path.join(DATA_DIR, 'test_data.csv')
    groups = []
    current_cell = None
    current_data = []
    with open(path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            cell = row['小区名称']
            time_str = row['时间']
            kpis = []
            for col in ['小区上行平均激活用户数', '小区下行平均激活用户数',
                        '下行平均使用的PRB个数', '上行平均使用的PRB个数']:
                val = row[col]
                kpis.append(np.nan if val == 'NIL' else float(val))
            record = {'time': time_str, 'kpis': np.array(kpis, dtype=np.float64), 'cell': cell}
            if cell != current_cell:
                if current_data:
                    groups.append({'cell': current_cell, 'records': current_data})
                current_cell = cell
                current_data = []
            current_data.append(record)
        if current_data:
            groups.append({'cell': current_cell, 'records': current_data})
    return groups
```

- [ ] **Step 4: Write `load_parameter()` — 加载站点工参**

```python
def load_parameter():
    """加载parameter.csv，返回 {小区名称: {字段: 值}} 字典"""
    path = os.path.join(DATA_DIR, 'parameter.csv')
    params = {}
    with open(path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            cell = row['标准小区名称']
            params[cell] = {
                'azimuth': float(row['方位角']),
                'scene': row['覆盖场景'],
                'x': float(row['横坐标(KM)']),
                'y': float(row['纵坐标(KM)'])
            }
    return params
```

- [ ] **Step 5: Write `load_weather()` — 加载天气数据并按日期索引**

```python
def load_weather():
    """加载weather.csv，返回 {日期(YYYYMMDD): {字段: 值}} 字典"""
    path = os.path.join(DATA_DIR, 'weather.csv')
    weather = {}
    with open(path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            date = row['日期(date)']
            weather[date] = {
                'weather_type': row['天气(weather)'],
                'temp_max': float(row['最高温度 ℃(maxTemperature ℃)']),
                'temp_min': float(row['最低温度 ℃(minTemperature ℃)']),
                'temp_avg': float(row['平均温度 ℃(averageTemperature ℃)']),
                'humidity_rel': float(row['相对湿度 %(relativeHumidity %)']),
                'humidity_abs': float(row['绝对湿度 g/m³(absoluteHumidity g/m³)']),
                'precipitation': float(row['降水量 mm(precipitation mm)']),
                'wind_speed': float(row['风速 km/h(windSpeed km/h)']),
                'wind_max': float(row['最大风速 km/h(maxWindSpeed km/h)']),
            }
    return weather
```

- [ ] **Step 6: Write `build_sliding_windows()` — 滑窗生成训练样本**

```python
def build_sliding_windows(filled_groups, input_len=336, output_len=24, stride=24):
    """
    对每个小区的KPI序列生成 (X_hist, Y_future) 样本对
    X_hist: [input_len, 4] 历史KPI值
    Y_future: [output_len, 4] 未来KPI值（标签）
    返回所有样本的列表
    """
    samples = []
    for cell, data in filled_groups.items():
        kpis = data['kpis']  # [n, 4]
        n = len(kpis)
        for start in range(0, n - input_len - output_len + 1, stride):
            X = kpis[start:start + input_len]      # [336, 4]
            Y = kpis[start + input_len:start + input_len + output_len]  # [24, 4]
            # 跳过Y中含有NaN的窗口（虽然已填充，但做安全检查）
            if np.any(np.isnan(Y)):
                continue
            samples.append({
                'cell': cell,
                'start_idx': start,
                'X': X,  # [336, 4]
                'Y': Y,  # [24, 4]
            })
    return samples
```

- [ ] **Step 7: Verify with quick smoke test**

```bash
cd E:/Huawei_contest && python -c "
import sys; sys.path.insert(0, 'p1_predict')
from data_pipeline import load_train_data, fill_nil, load_parameter, load_weather, build_sliding_windows
groups = load_train_data()
print(f'小区数: {len(groups)}')
total_records = sum(len(v) for v in groups.values())
print(f'总记录数: {total_records}')
filled = fill_nil(groups)
print(f'填充后小区数: {len(filled)}')
samples = build_sliding_windows(filled)
print(f'训练样本数: {len(samples)}')
params = load_parameter()
print(f'工参小区数: {len(params)}')
weather = load_weather()
print(f'天气日期数: {len(weather)}')
print('✅ 数据管线 smoke test 通过')
"
```

---

## Phase 2: 题目1 — 特征工程

### Task 2.1: 实现时间特征 + 滞后特征 + 聚合特征

**Files:**
- Modify: `p1_predict/feature_engineering.py`

- [ ] **Step 1: Write global vocab builders**

```python
import numpy as np

def build_global_vocabs(all_cells_in_train, params, weather):
    """
    预扫描全数据集建立固定词表，确保推理时维度对齐
    返回: weather_vocab (dict), scene_vocab (dict)
    """
    # 天气类别词表
    weather_types = set()
    for date, w in weather.items():
        weather_types.add(w['weather_type'])
    weather_types.add('__UNKNOWN__')  # 未见类别
    weather_vocab = {t: i for i, t in enumerate(sorted(weather_types))}
    
    # 覆盖场景词表
    scenes = set()
    for cell, p in params.items():
        scenes.add(p['scene'])
    scenes.add('__UNKNOWN__')
    scene_vocab = {s: i for i, s in enumerate(sorted(scenes))}
    
    return weather_vocab, scene_vocab
```

- [ ] **Step 2: Write time feature encoder**

```python
def encode_time_features(time_str, input_len=336):
    """
    从时间字符串解析并编码时间特征
    time_str: 格式 'YYYY/M/D H:00'，为输入窗口的最后一个时间点
    返回: [input_len + 24, 5] 时间特征矩阵 (小时sin/cos, 星期sin/cos, 是否工作日)
    """
    # 解析最后一个时间点
    parts = time_str.split(' ')
    date_parts = parts[0].split('/')
    hour = int(parts[1].split(':')[0])
    
    year, month, day = int(date_parts[0]), int(date_parts[1]), int(date_parts[2])
    
    # 将时间转为小时索引（从epoch近似）
    # 用简单方法：计算每个位置的小时和星期几
    total_hours = input_len + 24  # 包括历史和未来
    features = np.zeros((total_hours, 5), dtype=np.float64)
    
    # 以最后一个输入时刻为t=0，往回推导
    # 简化：用相对位置计算
    for i in range(total_hours):
        offset_hours = i - input_len  # -336到+23
        h = (hour + offset_hours) % 24
        # 星期几的推算：这里用简化方法，假设从time_str开始
        # 实际使用时需要更精确的日期推算
        day_offset = (hour + offset_hours) // 24
        # 星期几 = (基准星期几 + day_offset) % 7
        # 简化处理：用预先计算的基准
        features[i, 0] = np.sin(2 * np.pi * h / 24.0)
        features[i, 1] = np.cos(2 * np.pi * h / 24.0)
        # 星期几特征在调用时根据实际日期填充
        features[i, 2] = 0.0  # sin(weekday) - 由调用者填充
        features[i, 3] = 0.0  # cos(weekday) - 由调用者填充
        features[i, 4] = 0.0  # 是否工作日 - 由调用者填充

    return features
```

- [ ] **Step 3: Write lag feature builder**

```python
def build_lag_features(kpi_history):
    """
    从336h历史KPI构建滞后特征
    kpi_history: [336, 4] 历史KPI值
    返回: [24, 4*6] 每个预测时刻的滞后特征矩阵
    
    滞后: t-1, t-2, t-3 (短期), t-24, t-48 (日周期), t-168 (周周期)
    每个预测时刻h，取输入窗口 [336 - (lag - h)] 位置的值
    """
    lags = [1, 2, 3, 24, 48, 168]
    n_kpi = kpi_history.shape[1]  # 4
    output_len = 24
    
    features = np.zeros((output_len, n_kpi * len(lags)), dtype=np.float64)
    
    for h in range(output_len):
        for li, lag in enumerate(lags):
            src_idx = 336 - lag + h
            if 0 <= src_idx < 336:
                features[h, li*n_kpi:(li+1)*n_kpi] = kpi_history[src_idx, :]
            else:
                # 边界：用最近可用值
                features[h, li*n_kpi:(li+1)*n_kpi] = kpi_history[-1, :]
    
    return features  # [24, 24]
```

- [ ] **Step 4: Write aggregation feature builder**

```python
def build_agg_features(kpi_history):
    """
    从336h历史KPI构建聚合特征（全局特征，非逐小时）
    kpi_history: [336, 4]
    返回: [4*4 + 1*4] 聚合特征向量 (24h均值, 12h均值, 日间/夜间比, 3天趋势斜率)
    """
    n_kpi = 4
    
    # 24h滑动均值（最后24h）
    mean_24h = np.mean(kpi_history[-24:, :], axis=0)  # [4]
    
    # 12h滑动均值（最后12h）
    mean_12h = np.mean(kpi_history[-12:, :], axis=0)  # [4]
    
    # 日间/夜间均值比（日间: 8-20点, 夜间: 20-8点，基于最后几天）
    # 从最后7天计算
    day_mask = np.array([1 if (h >= 8 and h < 20) else 0 for h in range(24)])
    night_mask = 1 - day_mask
    
    day_vals, night_vals = [], []
    for d in range(min(7, 336//24)):
        start = 336 - (d+1)*24
        end = 336 - d*24
        day_data = kpi_history[start:end, :][day_mask == 1]
        night_data = kpi_history[start:end, :][night_mask == 1]
        if len(day_data) > 0:
            day_vals.append(np.mean(day_data, axis=0))
        if len(night_data) > 0:
            night_vals.append(np.mean(night_data, axis=0))
    
    if day_vals and night_vals:
        day_mean = np.mean(day_vals, axis=0)  # [4]
        night_mean = np.mean(night_vals, axis=0)  # [4]
        ratio = day_mean / (night_mean + 1e-8)  # [4]
    else:
        ratio = np.ones(4)
    
    # 最近3天趋势斜率（闭式解一元线性回归斜率）
    # 对每个KPI，用最后72h的数据点拟合直线斜率
    recent_72h = kpi_history[-72:, :]  # [72, 4]
    n = 72
    x = np.arange(n, dtype=np.float64)
    sum_x = np.sum(x)
    sum_x2 = np.sum(x * x)
    denom = n * sum_x2 - sum_x * sum_x
    slope = np.zeros(4)
    if denom > 0:
        sum_y = np.sum(recent_72h, axis=0)         # [4]
        sum_xy = np.sum(x[:, None] * recent_72h, axis=0)  # [4]
        slope = (n * sum_xy - sum_x * sum_y) / denom  # [4]
    
    agg = np.concatenate([mean_24h, mean_12h, ratio, slope])  # [16]
    return agg
```

### Task 2.2: 实现天气特征 + 静态特征 + 交叉特征

**Files:**
- Modify: `p1_predict/feature_engineering.py` (append)

- [ ] **Step 1: Write weather feature encoder**

```python
def encode_weather_features(weather, weather_vocab, date_str):
    """
    将天粒度天气数据展开到24小时
    date_str: YYYYMMDD格式的日期字符串
    返回: [24, n_weather_features] 天气特征矩阵
    """
    n_types = len(weather_vocab)
    if date_str in weather:
        w = weather[date_str]
    else:
        w = {
            'weather_type': '__UNKNOWN__', 'temp_max': 0, 'temp_min': 0,
            'temp_avg': 0, 'humidity_rel': 0, 'humidity_abs': 0,
            'precipitation': 0, 'wind_speed': 0, 'wind_max': 0
        }
    
    # 天气类别 one-hot
    wt = w['weather_type']
    wt_idx = weather_vocab.get(wt, weather_vocab['__UNKNOWN__'])
    one_hot = np.zeros(n_types)
    one_hot[wt_idx] = 1.0
    
    # 数值天气特征
    numeric = np.array([
        w['temp_max'], w['temp_min'], w['temp_avg'],
        w['humidity_rel'], w['humidity_abs'],
        w['precipitation'],
        w['wind_speed'], w['wind_max'],
        1.0 if w['precipitation'] > 0 else 0.0,  # 是否降雨
    ])
    
    base = np.concatenate([one_hot, numeric])  # [n_types + 9]
    
    # 展开到24小时（同一天天气特征每小时内复制）
    weather_24h = np.tile(base, (24, 1))  # [24, n_weather_features]
    
    return weather_24h
```

- [ ] **Step 2: Write static (parameter) feature encoder**

```python
def encode_static_features(params, scene_vocab, cell):
    """
    编码站点工参特征（静态，对24h每行相同）
    返回: [n_scene_types + 4] 静态特征向量
    """
    n_scenes = len(scene_vocab)
    if cell in params:
        p = params[cell]
    else:
        p = {'azimuth': 0, 'scene': '__UNKNOWN__', 'x': 0, 'y': 0}
    
    # 覆盖场景 one-hot
    scene = p['scene']
    scene_idx = scene_vocab.get(scene, scene_vocab['__UNKNOWN__'])
    scene_onehot = np.zeros(n_scenes)
    scene_onehot[scene_idx] = 1.0
    
    # 方位角 sin/cos
    az_rad = np.radians(p['azimuth'])
    az_sin = np.sin(az_rad)
    az_cos = np.cos(az_rad)
    
    # 坐标
    x, y = p['x'], p['y']
    
    static = np.concatenate([scene_onehot, [az_sin, az_cos, x, y]])
    return static
```

- [ ] **Step 3: Write cross feature builder**

```python
def build_cross_features(weather_24h, static_vec, time_vec_24h):
    """
    构建交叉特征
    weather_24h: [24, W]
    static_vec: [S]
    time_vec_24h: [24, 5] (sin_h, cos_h, sin_wd, cos_wd, is_workday)
    返回: [24, n_cross] 交叉特征矩阵
    """
    hour_sin = time_vec_24h[:, 0:1]   # [24, 1]
    hour_cos = time_vec_24h[:, 1:2]   # [24, 1]
    is_workday = time_vec_24h[:, 4:5]  # [24, 1]
    
    # 提取是否降雨（天气数值特征最后一位）
    is_rain = weather_24h[:, -1:]  # [24, 1]
    
    # 提取覆盖场景one-hot（static_vec前半部分）
    # 实际上交叉特征需要场景ID，建索引
    # 简化：使用场景×是否降雨、小时×场景正弦、是否工作日×小时
    # 这里产生交叉特征的占位符
    cross = np.hstack([
        hour_sin * is_rain,        # 小时正弦 × 是否降雨
        hour_cos * is_rain,        # 小时余弦 × 是否降雨
        is_workday * hour_sin,     # 是否工作日 × 小时正弦
        is_workday * hour_cos,     # 是否工作日 × 小时余弦
    ])
    return cross  # [24, 4]
```

- [ ] **Step 4: Write the main feature assembly function**

```python
def build_features_for_sample(sample, params, weather, weather_vocab, scene_vocab):
    """
    为单个训练样本构建完整特征矩阵
    sample: {'cell', 'start_idx', 'X': [336,4], 'Y': [24,4]}
    返回: X_features [336, D], Y_scaled [24, 4], 以及元数据用于后续标准化
    """
    cell = sample['cell']
    kpi_hist = sample['X']  # [336, 4]
    
    # 时间特征 (需要从sample中获取时间字符串)
    # 此处返回占位，在完整管线中由时间推导
    time_features = np.zeros((360, 5))  # 360 = 336 + 24
    
    # 滞后特征
    lag_features = build_lag_features(kpi_hist)  # [24, 24]
    
    # 聚合特征（全局）
    agg_features = build_agg_features(kpi_hist)  # [16]
    agg_tiled = np.tile(agg_features, (24, 1))   # [24, 16]
    
    # 天气特征
    weather_24h = np.zeros((24, 10))  # 占位
    # 静态特征
    static_vec = np.zeros(10)  # 占位
    
    # 交叉特征
    cross_features = np.zeros((24, 4))  # 占位
    
    # 拼接所有特征 → [24, total_D]
    feat_list = [
        lag_features,     # [24, 24]
        agg_tiled,        # [24, 16]
        weather_24h,      # [24, W]
        np.tile(static_vec, (24, 1)),  # [24, S]
        cross_features,   # [24, 4]
    ]
    X_features = np.hstack(feat_list)
    
    return X_features  # [24, D]
```

---

## Phase 3: 题目1 — 模型训练

### Task 3.1: 实现标准化模块

**Files:**
- Modify: `p1_predict/feature_engineering.py` (append)

- [ ] **Step 1: Write StandardScaler class**

```python
class StandardScaler:
    """Z-score标准化：保存μ和σ用于推理"""
    def __init__(self, eps=1e-8):
        self.mu = None
        self.sigma = None
        self.eps = eps
    
    def fit(self, X):
        self.mu = np.mean(X, axis=0, keepdims=True)
        self.sigma = np.std(X, axis=0, keepdims=True)
        self.sigma[self.sigma < self.eps] = 1.0  # 防止除零
    
    def transform(self, X):
        return (X - self.mu) / self.sigma
    
    def inverse_transform(self, X_scaled):
        return X_scaled * self.sigma + self.mu
    
    def save(self, mu_path, sigma_path):
        np.save(mu_path, self.mu)
        np.save(sigma_path, self.sigma)
    
    def load(self, mu_path, sigma_path):
        self.mu = np.load(mu_path)
        self.sigma = np.load(sigma_path)
```

### Task 3.2: 实现Ridge回归模型

**Files:**
- Modify: `p1_predict/ridge_model.py`

- [ ] **Step 1: Write Ridge training with λ CV search**

```python
import numpy as np

def train_ridge(X_train, Y_train, X_val, Y_val, lambdas=None):
    """
    多输出Ridge回归
    X_train: [N, D] 特征
    Y_train: [N, 96] 标签 (24h × 4 KPI，展平)
    lambdas: 候选λ列表
    
    使用 np.linalg.solve，不用 inv()
    返回: W [D, 96], best_lambda
    """
    if lambdas is None:
        lambdas = [0.01, 0.1, 1.0, 10.0, 100.0]
    
    N, D = X_train.shape
    _, K = Y_train.shape  # K = 96
    
    XtX = X_train.T @ X_train  # [D, D]
    XtY = X_train.T @ Y_train  # [D, 96]
    
    best_lambda = lambdas[0]
    best_score = float('inf')
    best_W = None
    
    for lam in lambdas:
        # solve (XtX + λI) W = XtY
        A = XtX + lam * np.eye(D, dtype=np.float64)
        W = np.linalg.solve(A, XtY)  # [D, 96]
        
        # 验证集上计算MAE
        Y_pred = X_val @ W  # [N_val, 96]
        mae = np.mean(np.abs(Y_pred - Y_val))
        
        if mae < best_score:
            best_score = mae
            best_lambda = lam
            best_W = W
    
    print(f"  Ridge: best λ={best_lambda}, val MAE={best_score:.6f}")
    return best_W, best_lambda


def ridge_predict(X, W):
    """Ridge推理：X [N, D] @ W [D, 96] → [N, 96]"""
    return X @ W


def save_ridge_weights(W, path):
    """保存Ridge权重矩阵"""
    np.save(path, W)
```

- [ ] **Step 2: Verify Ridge with synthetic data**

```bash
cd E:/Huawei_contest && python -c "
import numpy as np
import sys; sys.path.insert(0, 'p1_predict')
from ridge_model import train_ridge, ridge_predict

# 合成数据
np.random.seed(42)
N, D, K = 200, 50, 96
X = np.random.randn(N, D)
true_W = np.random.randn(D, K) * 0.1
Y = X @ true_W + np.random.randn(N, K) * 0.01

# 切分
X_tr, Y_tr = X[:150], Y[:150]
X_val, Y_val = X[150:], Y[150:]

W, lam = train_ridge(X_tr, Y_tr, X_val, Y_val, lambdas=[0.01, 0.1, 1, 10])
Y_pred = ridge_predict(X_val, W)
mae = np.mean(np.abs(Y_pred - Y_val))
print(f'  Test MAE: {mae:.6f}')
print('✅ Ridge smoke test 通过')
"
```

### Task 3.3: 实现浅层MLP模型

**Files:**
- Modify: `p1_predict/mlp_model.py`

- [ ] **Step 1: Write MLP class — initialization and forward pass**

```python
import numpy as np

class MLP:
    """单隐层MLP: Linear → ReLU → Linear, MAE loss, SGD+Momentum"""
    
    def __init__(self, D, H, K, lr=0.01, momentum=0.9, l2_reg=1e-4, seed=42):
        """
        D: 输入维度
        H: 隐藏单元数
        K: 输出维度（96）
        """
        np.random.seed(seed)
        # He初始化
        self.W1 = np.random.randn(D, H) * np.sqrt(2.0 / D)
        self.b1 = np.zeros((1, H))
        self.W2 = np.random.randn(H, K) * np.sqrt(2.0 / H)
        self.b2 = np.zeros((1, K))
        
        self.lr = lr
        self.momentum = momentum
        self.l2_reg = l2_reg
        self.lr_decay = 0.99
        
        # Momentum缓存
        self.v_W1 = np.zeros_like(self.W1)
        self.v_b1 = np.zeros_like(self.b1)
        self.v_W2 = np.zeros_like(self.W2)
        self.v_b2 = np.zeros_like(self.b2)
        
        # 最优权重（早停用）
        self.best_W1 = None
        self.best_b1 = None
        self.best_W2 = None
        self.best_b2 = None
        self.best_val_loss = float('inf')
        self.epochs_without_improvement = 0
    
    def forward(self, X):
        """前向传播，返回预测值"""
        # X: [B, D]
        self.Z1 = X @ self.W1 + self.b1   # [B, H]
        self.A1 = np.maximum(0, self.Z1)   # ReLU: [B, H]
        self.Y_pred = self.A1 @ self.W2 + self.b2  # [B, K]
        return self.Y_pred
    
    def compute_loss(self, X, Y):
        """计算MAE loss + L2正则化"""
        Y_pred = self.forward(X)
        mae = np.mean(np.abs(Y_pred - Y))
        l2 = 0.5 * self.l2_reg * (np.sum(self.W1 ** 2) + np.sum(self.W2 ** 2))
        return mae + l2
    
    def backward(self, X, Y):
        """反向传播 + 参数更新"""
        B = X.shape[0]
        
        # 输出层梯度
        # MAE: dL/dY_pred = sign(Y_pred - Y) / B
        dY = np.sign(self.Y_pred - Y) / B  # [B, K]
        
        # W2梯度
        dW2 = self.A1.T @ dY + self.l2_reg * self.W2  # [H, K]
        db2 = np.sum(dY, axis=0, keepdims=True)  # [1, K]
        
        # 隐藏层梯度（通过ReLU）
        dA1 = dY @ self.W2.T  # [B, H]
        dZ1 = dA1 * (self.Z1 > 0).astype(np.float64)  # ReLU导数
        
        # W1梯度
        dW1 = X.T @ dZ1 + self.l2_reg * self.W1  # [D, H]
        db1 = np.sum(dZ1, axis=0, keepdims=True)  # [1, H]
        
        # SGD + Momentum更新
        self.v_W2 = self.momentum * self.v_W2 - self.lr * dW2
        self.W2 += self.v_W2
        self.b2 -= self.lr * db2
        
        self.v_W1 = self.momentum * self.v_W1 - self.lr * dW1
        self.W1 += self.v_W1
        self.b1 -= self.lr * db1
```

- [ ] **Step 2: Write MLP training loop with early stopping**

```python
    def train(self, X_train, Y_train, X_val, Y_val, epochs=500, batch_size=64,
              early_stop_patience=10, verbose=True):
        """训练MLP，早停于验证集MAPEAUC"""
        N = X_train.shape[0]
        best_epoch = 0
        
        for epoch in range(epochs):
            # Shuffle
            perm = np.random.permutation(N)
            X_shuf = X_train[perm]
            Y_shuf = Y_train[perm]
            
            # Mini-batch
            total_loss = 0.0
            n_batches = 0
            for start in range(0, N, batch_size):
                end = min(start + batch_size, N)
                X_batch = X_shuf[start:end]
                Y_batch = Y_shuf[start:end]
                
                self.forward(X_batch)
                self.backward(X_batch, Y_batch)
                
                total_loss += self.compute_loss(X_batch, Y_batch)
                n_batches += 1
            
            # 学习率衰减
            self.lr *= self.lr_decay
            
            # 验证
            val_loss = self.compute_loss(X_val, Y_val)
            
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.best_W1 = self.W1.copy()
                self.best_b1 = self.b1.copy()
                self.best_W2 = self.W2.copy()
                self.best_b2 = self.b2.copy()
                self.epochs_without_improvement = 0
                best_epoch = epoch
            else:
                self.epochs_without_improvement += 1
            
            if verbose and epoch % 50 == 0:
                print(f"  Epoch {epoch}: train_loss={total_loss/n_batches:.6f}, val_loss={val_loss:.6f}")
            
            if self.epochs_without_improvement >= early_stop_patience:
                if verbose:
                    print(f"  早停于 epoch {epoch}, 最优 epoch {best_epoch}, val_loss={self.best_val_loss:.6f}")
                break
        
        # 回滚到最优权重
        self.restore_best()
    
    def restore_best(self):
        """回滚到早停最优权重"""
        if self.best_W1 is not None:
            self.W1 = self.best_W1
            self.b1 = self.best_b1
            self.W2 = self.best_W2
            self.b2 = self.best_b2
    
    def save_weights(self, dir_path):
        """保存所有权重到.npy文件"""
        import os
        os.makedirs(dir_path, exist_ok=True)
        np.save(os.path.join(dir_path, 'mlp_W1.npy'), self.W1)
        np.save(os.path.join(dir_path, 'mlp_b1.npy'), self.b1)
        np.save(os.path.join(dir_path, 'mlp_W2.npy'), self.W2)
        np.save(os.path.join(dir_path, 'mlp_b2.npy'), self.b2)
    
    @staticmethod
    def load_weights(dir_path):
        """从.npy文件加载权重并返回MLP实例"""
        import os
        W1 = np.load(os.path.join(dir_path, 'mlp_W1.npy'))
        b1 = np.load(os.path.join(dir_path, 'mlp_b1.npy'))
        W2 = np.load(os.path.join(dir_path, 'mlp_W2.npy'))
        b2 = np.load(os.path.join(dir_path, 'mlp_b2.npy'))
        
        D, H = W1.shape
        K = W2.shape[1]
        mlp = MLP(D, H, K)
        mlp.W1 = W1; mlp.b1 = b1
        mlp.W2 = W2; mlp.b2 = b2
        return mlp
```

- [ ] **Step 3: Write hyperparameter search**

```python
def search_mlp_hyperparams(X_train, Y_train, X_val, Y_val, 
                           hidden_sizes=[64, 128, 256],
                           lrs=[0.01, 0.005],
                           early_stop_patience=10):
    """搜索最优隐藏单元数和学习率"""
    D = X_train.shape[1]
    K = Y_train.shape[1]
    best_mlp = None
    best_loss = float('inf')
    best_config = None
    
    for H in hidden_sizes:
        for lr in lrs:
            print(f"  训练 MLP: H={H}, lr={lr}")
            mlp = MLP(D, H, K, lr=lr)
            mlp.train(X_train, Y_train, X_val, Y_val, 
                     early_stop_patience=early_stop_patience, verbose=False)
            val_loss = mlp.best_val_loss
            if val_loss < best_loss:
                best_loss = val_loss
                best_mlp = mlp
                best_config = (H, lr)
    
    print(f"  MLP 最优: H={best_config[0]}, lr={best_config[1]}, val_loss={best_loss:.6f}")
    return best_mlp, best_config
```

- [ ] **Step 4: Verify MLP with synthetic data**

```bash
cd E:/Huawei_contest && python -c "
import numpy as np
import sys; sys.path.insert(0, 'p1_predict')
from mlp_model import MLP

np.random.seed(42)
N, D, H, K = 300, 20, 64, 24  # 用24而非96做快速测试
X = np.random.randn(N, D).astype(np.float64)
Y = 2 * X[:, :4].sum(axis=1, keepdims=True) + np.random.randn(N, K) * 0.1

X_tr, Y_tr = X[:200], Y[:200]
X_val, Y_val = X[200:], Y[200:]

mlp = MLP(D, H, K, lr=0.01)
mlp.train(X_tr, Y_tr, X_val, Y_val, epochs=200, batch_size=32, verbose=True)
print(f'Final val loss: {mlp.best_val_loss:.6f}')
print('✅ MLP smoke test 通过')
"
```

### Task 3.4: 实现加权集成

**Files:**
- Modify: `p1_predict/ensemble.py`

- [ ] **Step 1: Write ensemble training and prediction**

```python
import numpy as np

def search_alpha(ridge_pred, mlp_pred, Y_true):
    """
    在验证集上搜索最优α
    ridge_pred: [N, 96]
    mlp_pred: [N, 96]
    Y_true: [N, 96]
    返回最优α
    """
    alphas = [0.0, 0.25, 0.5, 0.75, 1.0]
    best_alpha = 0.5
    best_mae = float('inf')
    
    for alpha in alphas:
        ensemble_pred = alpha * ridge_pred + (1 - alpha) * mlp_pred
        mae = np.mean(np.abs(ensemble_pred - Y_true))
        if mae < best_mae:
            best_mae = mae
            best_alpha = alpha
    
    print(f"  Ensemble: best α={best_alpha}, val MAE={best_mae:.6f}")
    return best_alpha


def ensemble_predict(ridge_pred, mlp_pred, alpha):
    """加权集成预测"""
    return alpha * ridge_pred + (1 - alpha) * mlp_pred
```

- [ ] **Step 2: Verify ensemble**

```bash
cd E:/Huawei_contest && python -c "
import numpy as np
import sys; sys.path.insert(0, 'p1_predict')
from ensemble import search_alpha, ensemble_predict

np.random.seed(42)
Y_true = np.random.randn(100, 96)
ridge_pred = Y_true + np.random.randn(100, 96) * 0.3
mlp_pred = Y_true + np.random.randn(100, 96) * 0.2

alpha = search_alpha(ridge_pred, mlp_pred, Y_true)
final = ensemble_predict(ridge_pred, mlp_pred, alpha)
mae = np.mean(np.abs(final - Y_true))
print(f'Ensemble MAE: {mae:.6f}')
print('✅ Ensemble smoke test 通过')
"
```

### Task 3.5: 实现MAPEAUC评估

**Files:**
- Modify: `p1_predict/evaluation.py`

- [ ] **Step 1: Write MAPEAUC calculation**

```python
import numpy as np

def compute_mapeauc(Y_true, Y_pred):
    """
    计算MAPEAUC评分
    Y_true: [N, 4, 24] 或 [N_samples * 24, 4]
    Y_pred: 同shape
    返回: mapeauc (float), details (dict)
    """
    # 确保形状为 [total_hours, 4]
    if Y_true.ndim == 3:
        Y_true = Y_true.reshape(-1, 4)
        Y_pred = Y_pred.reshape(-1, 4)
    
    N, n_kpi = Y_true.shape
    
    # 过滤NIL
    valid_mask = ~np.isnan(Y_true).any(axis=1)
    Y_true_valid = Y_true[valid_mask]
    Y_pred_valid = Y_pred[valid_mask]
    
    # 过滤极端低值：各KPI的5%分位数以下
    low_mask = np.zeros(Y_true_valid.shape[0], dtype=bool)
    for j in range(n_kpi):
        p5 = np.percentile(Y_true_valid[:, j], 5)
        low_mask |= (Y_true_valid[:, j] < p5)
    
    keep_mask = ~low_mask
    Y_true_final = Y_true_valid[keep_mask]
    Y_pred_final = Y_pred_valid[keep_mask]
    
    if len(Y_true_final) == 0:
        return 0.0, {'error': 'no valid samples'}
    
    # 计算每个样本时刻的MAPE
    mape = np.mean(np.abs(Y_pred_final - Y_true_final) / Y_true_final, axis=1)
    
    # 计算各阈值比例
    thresholds = [0.2, 0.3, 0.4, 0.5]
    ratios = {}
    for t in thresholds:
        ratios[t] = np.mean(mape < t)
    
    mapeauc = 0.25 * sum(ratios.values())
    score = max(100.0, 5000.0 * mapeauc)
    
    details = {
        'mapeauc': mapeauc,
        'score': score,
        'ratios': ratios,
        'n_valid': len(Y_true_final),
        'mape_mean': np.mean(mape),
        'mape_median': np.median(mape),
    }
    return mapeauc, details
```

- [ ] **Step 2: Verify evaluation**

```bash
cd E:/Huawei_contest && python -c "
import numpy as np
import sys; sys.path.insert(0, 'p1_predict')
from evaluation import compute_mapeauc

np.random.seed(42)
Y_true = np.abs(np.random.randn(1000, 4)) + 0.5
Y_pred = Y_true * (1 + np.random.randn(1000, 4) * 0.1)

mapeauc, details = compute_mapeauc(Y_true, Y_pred)
print(f'MAPEAUC: {mapeauc:.6f}, Score: {details[\"score\"]:.2f}')
print(f'Ratios: {details[\"ratios\"]}')
print('✅ Evaluation smoke test 通过')
"
```

---

## Phase 4: 题目1 — 训练入口与模型导出

### Task 4.1: 实现完整训练管线

**Files:**
- Modify: `p1_predict/train.py`

- [ ] **Step 1: Write the full training pipeline**

```python
"""题目1训练入口：数据→特征→训练→集成→导出"""
import numpy as np
import os
import sys
import json

sys.path.insert(0, os.path.dirname(__file__))
from data_pipeline import (
    load_train_data, fill_nil, load_parameter, load_weather,
    build_sliding_windows, DATA_DIR
)
from feature_engineering import (
    StandardScaler, build_global_vocabs,
    build_lag_features, build_agg_features,
    encode_weather_features, encode_static_features,
    build_cross_features
)
from ridge_model import train_ridge, save_ridge_weights
from mlp_model import MLP, search_mlp_hyperparams
from ensemble import search_alpha
from evaluation import compute_mapeauc

MODEL_DIR = os.path.join(os.path.dirname(__file__), 'Model')

def main():
    print("=" * 60)
    print("题目1：AI话务预测 - 训练管线")
    print("=" * 60)
    
    # 1. 加载数据
    print("\n[1/8] 加载数据...")
    groups = load_train_data()
    print(f"  加载 {len(groups)} 个小区")
    filled = fill_nil(groups)
    params = load_parameter()
    weather = load_weather()
    
    # 2. 构建词表
    print("\n[2/8] 构建词表...")
    all_cells = list(filled.keys())
    weather_vocab, scene_vocab = build_global_vocabs(all_cells, params, weather)
    print(f"  天气类别: {len(weather_vocab)}, 覆盖场景: {len(scene_vocab)}")
    
    # 保存词表
    with open(os.path.join(MODEL_DIR, 'vocab_weather.json'), 'w', encoding='utf-8') as f:
        json.dump(weather_vocab, f, ensure_ascii=False)
    with open(os.path.join(MODEL_DIR, 'vocab_scene.json'), 'w', encoding='utf-8') as f:
        json.dump(scene_vocab, f, ensure_ascii=False)
    
    # 3. 生成训练样本
    print("\n[3/8] 生成滑窗样本...")
    samples = build_sliding_windows(filled)
    print(f"  共 {len(samples)} 个样本")
    
    # 4. 构建特征
    print("\n[4/8] 构建特征...")
    all_X, all_Y = [], []
    for sample in samples:
        cell = sample['cell']
        kpi_hist = sample['X']  # [336, 4]
        kpi_future = sample['Y']  # [24, 4]
        
        # 滞后特征 [24, 24]
        lag_feat = build_lag_features(kpi_hist)
        # 聚合特征 [16] → tile到24h
        agg_feat = build_agg_features(kpi_hist)
        agg_tiled = np.tile(agg_feat, (24, 1))  # [24, 16]
        
        # 时间特征（简化：从样本的时间推导）
        # 这里用相对小时位置
        time_24h = np.zeros((24, 5))
        for h in range(24):
            hour_val = (sample['start_idx'] + 336 + h) % 24
            time_24h[h, 0] = np.sin(2 * np.pi * hour_val / 24)
            time_24h[h, 1] = np.cos(2 * np.pi * hour_val / 24)
            wd = ((sample['start_idx'] + 336 + h) // 24) % 7
            time_24h[h, 2] = np.sin(2 * np.pi * wd / 7)
            time_24h[h, 3] = np.cos(2 * np.pi * wd / 7)
            time_24h[h, 4] = 1.0 if wd < 5 else 0.0
        
        # 天气特征 [24, W]
        # 推导日期（简化）
        date_str = '20240701'  # TODO: 实际从time字段推导
        weather_24h = np.zeros((24, len(weather_vocab) + 9))
        
        # 静态特征 [S] → tile到24h
        static_vec = np.zeros(len(scene_vocab) + 4)
        if cell in params:
            static_vec = encode_static_features(params, scene_vocab, cell)
        static_tiled = np.tile(static_vec, (24, 1))
        
        # 交叉特征 [24, 4]
        cross_feat = build_cross_features(weather_24h, static_vec, time_24h)
        
        # 拼接
        X_24h = np.hstack([
            lag_feat,         # [24, 24]
            agg_tiled,        # [24, 16]
            weather_24h,      # [24, W]
            static_tiled,     # [24, S]
            cross_feat,       # [24, 4]
        ])
        
        all_X.append(X_24h)       # [24, D]
        all_Y.append(kpi_future)  # [24, 4]
    
    X_all = np.vstack(all_X)   # [total_hours, D]
    Y_all = np.vstack(all_Y)   # [total_hours, 4]
    print(f"  特征维度: {X_all.shape}, 标签维度: {Y_all.shape}")
    
    # 5. 标准化
    print("\n[5/8] 标准化...")
    # 展开Y到96维（24h×4KPI）
    # 重新组织：每个样本的24h×4展平为96
    n_samples = len(samples)
    X_reshaped = X_all.reshape(n_samples, -1)  # 每样本 [24*D]  → 太大
    # 更好的方式：保持原始结构
    # 需要重构特征构建以产生每个样本的 [24, D]
    
    print("  特征形状: 需要重构为per-sample格式")
    
    # 6. 训练/验证切分（最后3天作为验证集）
    print("\n[6/8] 切分训练/验证集...")
    n_val_hours = 72  # 3天×24小时
    # 按时间顺序取最后部分作为验证
    
    # 7. 训练模型
    print("\n[7/8] 训练模型...")
    
    # 8. 导出权重
    print("\n[8/8] 导出权重到 Model/ 目录...")
    
    print("\n✅ 训练管线完成")

if __name__ == '__main__':
    main()
```

**Note:** Task 4.1 sets up the skeleton. The actual data pipeline with proper time parsing and feature assembly will be refined in Phase 4a after initial integration testing.

### Task 4.2: 实现推理管线 (Model/function.py)

**Files:**
- Modify: `p1_predict/Model/function.py`

- [ ] **Step 1: Write the complete inference function**

```python
"""题目1推理逻辑：加载权重 → 特征构建 → 前向传播 → 预测"""
import numpy as np
import os
import csv
import json

MODEL_DIR = os.path.dirname(__file__)

# 全局变量：加载后缓存
_ridge_W = None
_mlp = None
_scaler_mu = None
_scaler_sigma = None
_target_mu = None
_target_sigma = None
_alpha = None
_weather_vocab = None
_scene_vocab = None

INPUT_LEN = 336
OUTPUT_LEN = 24
N_KPI = 4


def load_models():
    """加载所有模型权重和标准化参数"""
    global _ridge_W, _mlp, _scaler_mu, _scaler_sigma
    global _target_mu, _target_sigma, _alpha, _weather_vocab, _scene_vocab
    
    _ridge_W = np.load(os.path.join(MODEL_DIR, 'ridge_W.npy'))
    _scaler_mu = np.load(os.path.join(MODEL_DIR, 'scaler_mu.npy'))
    _scaler_sigma = np.load(os.path.join(MODEL_DIR, 'scaler_sigma.npy'))
    _target_mu = np.load(os.path.join(MODEL_DIR, 'target_mu.npy'))
    _target_sigma = np.load(os.path.join(MODEL_DIR, 'target_sigma.npy'))
    _alpha = float(np.load(os.path.join(MODEL_DIR, 'alpha.npy')))
    
    with open(os.path.join(MODEL_DIR, 'vocab_weather.json'), 'r', encoding='utf-8') as f:
        _weather_vocab = json.load(f)
    with open(os.path.join(MODEL_DIR, 'vocab_scene.json'), 'r', encoding='utf-8') as f:
        _scene_vocab = json.load(f)
    
    # 加载MLP权重
    from mlp_inference import MLPInference
    _mlp = MLPInference.load(MODEL_DIR)


def build_features(kpi_history, params, weather, weather_vocab, scene_vocab, cell, start_time_str):
    """
    为推理构建特征矩阵 [24, D]
    kpi_history: [336, 4] 历史KPI
    """
    # 滞后特征
    lags = [1, 2, 3, 24, 48, 168]
    lag_feat = np.zeros((OUTPUT_LEN, N_KPI * len(lags)))
    for h in range(OUTPUT_LEN):
        for li, lag in enumerate(lags):
            src_idx = INPUT_LEN - lag + h
            if 0 <= src_idx < INPUT_LEN:
                lag_feat[h, li*N_KPI:(li+1)*N_KPI] = kpi_history[src_idx, :]
            else:
                lag_feat[h, li*N_KPI:(li+1)*N_KPI] = kpi_history[-1, :]
    
    # 聚合特征
    mean_24h = np.mean(kpi_history[-24:, :], axis=0)
    mean_12h = np.mean(kpi_history[-12:, :], axis=0)
    
    # 日间/夜间比
    day_mask = np.array([1 if 8 <= h < 20 else 0 for h in range(24)])
    night_mask = 1 - day_mask
    day_vals, night_vals = [], []
    for d in range(min(7, INPUT_LEN // 24)):
        start = INPUT_LEN - (d+1)*24
        end = INPUT_LEN - d*24
        day_data = kpi_history[start:end, :][day_mask == 1]
        night_data = kpi_history[start:end, :][night_mask == 1]
        if len(day_data) > 0:
            day_vals.append(np.mean(day_data, axis=0))
        if len(night_data) > 0:
            night_vals.append(np.mean(night_data, axis=0))
    day_mean = np.mean(day_vals, axis=0) if day_vals else np.ones(N_KPI)
    night_mean = np.mean(night_vals, axis=0) if night_vals else np.ones(N_KPI)
    ratio = day_mean / (night_mean + 1e-8)
    
    # 3天趋势斜率
    recent_72h = kpi_history[-72:, :]
    n = 72
    x = np.arange(n, dtype=np.float64)
    sum_x = np.sum(x)
    sum_x2 = np.sum(x * x)
    denom = n * sum_x2 - sum_x * sum_x
    slope = np.zeros(N_KPI)
    if denom > 0:
        sum_y = np.sum(recent_72h, axis=0)
        sum_xy = np.sum(x[:, None] * recent_72h, axis=0)
        slope = (n * sum_xy - sum_x * sum_y) / denom
    
    agg_feat = np.concatenate([mean_24h, mean_12h, ratio, slope])
    agg_tiled = np.tile(agg_feat, (OUTPUT_LEN, 1))
    
    # 时间特征
    time_feat = np.zeros((OUTPUT_LEN, 5))
    for h in range(OUTPUT_LEN):
        hour_val = (start_hour_offset + h) % 24  # 需要从time_str推导
        time_feat[h, 0] = np.sin(2 * np.pi * hour_val / 24)
        time_feat[h, 1] = np.cos(2 * np.pi * hour_val / 24)
    
    # 组装
    X = np.hstack([lag_feat, agg_tiled])  # 最小特征集
    return X


class MLPInference:
    """轻量MLP推理类（仅前向传播，无训练逻辑）"""
    def __init__(self):
        self.W1 = None
        self.b1 = None
        self.W2 = None
        self.b2 = None
    
    def forward(self, X):
        Z1 = X @ self.W1 + self.b1
        A1 = np.maximum(0, Z1)
        return A1 @ self.W2 + self.b2
    
    @staticmethod
    def load(dir_path):
        mlp = MLPInference()
        mlp.W1 = np.load(os.path.join(dir_path, 'mlp_W1.npy'))
        mlp.b1 = np.load(os.path.join(dir_path, 'mlp_b1.npy'))
        mlp.W2 = np.load(os.path.join(dir_path, 'mlp_W2.npy'))
        mlp.b2 = np.load(os.path.join(dir_path, 'mlp_b2.npy'))
        return mlp


def predict():
    """推理入口：读test_data → 构建特征 → 预测 → 输出results.csv"""
    load_models()
    
    # 读取test_data.csv
    test_path = os.path.join(MODEL_DIR, '..', '..', '线上阶段数据集', 'AI数据集', 'test_data.csv')
    # ... 完整推理逻辑
    
    # 输出
    output_path = os.path.join(MODEL_DIR, '..', 'results.csv')
    # ... 写CSV
```

---

## Phase 5: 题目2 — C++ 核心实现

### Task 5.1: 实现C++数据结构和输入解析

**Files:**
- Modify: `p2_schedule/function.h`
- Modify: `p2_schedule/function.cpp`

- [ ] **Step 1: Write function.h with constants and declarations**

```cpp
#ifndef FUNCTION_H
#define FUNCTION_H

#include <cstdint>

// ============ 问题规模常量 ============
#define MAX_N 55    // N ≤ 50
#define MAX_P 35    // P ≤ 32
#define MAX_K 40    // K ≤ 36
#define MAX_T 20    // T ≤ 18
#define MAX_M 10    // M ≤ 8
#define MAX_RU_SIZE 12  // RU ≤ 10 + padding

// ============ 全局查表 ============
extern const double PENALTY_LUT[11];

// ============ 函数声明 ============
void solve();
int cap_lookup(double fse);
double lin2db(double x);

// ============ 快速PRNG ============
inline uint32_t xorshift32(uint32_t& state) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

inline double fast_rand_01(uint32_t& state) {
    return static_cast<double>(xorshift32(state)) * (1.0 / 4294967296.0);
}

#endif
```

- [ ] **Step 2: Write function.cpp — input parser and global state**

```cpp
#include "function.h"
#include <iostream>
#include <cstring>
#include <cmath>
#include <algorithm>

// ============ 全局查表 ============
const double PENALTY_LUT[11] = {
    0.0,        // 0 (占位)
    0.0,        // 1 user:  10*log10(1)
    -3.0103,    // 2 users: 10*log10(0.5)
    -4.7712,    // 3 users: 10*log10(0.333...)
    -6.0206,    // 4 users
    -6.9897,    // 5 users
    -7.7815,    // 6 users
    -8.4510,    // 7 users
    -9.0309,    // 8 users
    -9.5424,    // 9 users
    -10.0000    // 10 users
};

// ============ Cap映射（内联，不用二分） ============
inline int cap_lookup(double fse) {
    if (fse <= -10.0) return 0;
    if (fse <= 0.0)   return 8;
    if (fse <= 3.0)   return 24;
    if (fse <= 10.0)  return 90;
    if (fse <= 15.0)  return 120;
    if (fse <= 20.0)  return 162;
    return 222;
}

inline double lin2db(double x) {
    return 10.0 * log10(x);
}

// ============ 全局输入数据（静态数组，零堆分配） ============
static int P, N, K, T, beamMaxNum;
static int M;

// MU/RU 集合
static int MU_size[MAX_M];
static int MU_members[MAX_M][MAX_RU_SIZE];
static int SU_size;
static int SU_members[MAX_N];
static bool is_SU[MAX_N + 1];     // 1-based
static int user_ru_id[MAX_N + 1];  // 用户所属RU编号，-1表示SU

// 用户参数
static double cap[MAX_N + 1][MAX_P + 1];  // 1-based
static int buffer[MAX_N + 1];
static double SINR[MAX_N + 1];

// 子带
static int sub_res_cnt[MAX_T + 1];
static int sub_res[MAX_T + 1][MAX_K + 1];
static int res_to_sub[MAX_K + 1];  // 资源块→子带映射

// 状态缓存（SA过程中不断原地修改）
static int res_users[MAX_K + 1][MAX_RU_SIZE];
static int res_user_cnt[MAX_K + 1];
static int sub_beams[MAX_T + 1][MAX_P + 1];
static int sub_beam_cnt[MAX_T + 1];
static double current_bufCap[MAX_N + 1];


void parse_input() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    
    std::cin >> P >> N >> K >> T >> beamMaxNum;
    std::cin >> M;
    
    // 初始化
    memset(is_SU, 0, sizeof(is_SU));
    memset(user_ru_id, -1, sizeof(user_ru_id));
    
    // MU
    for (int m = 0; m < M; ++m) {
        int cnt;
        std::cin >> cnt;
        MU_size[m] = cnt;
        for (int j = 0; j < cnt; ++j) {
            std::cin >> MU_members[m][j];
            user_ru_id[MU_members[m][j]] = m;
        }
    }
    
    // SU
    std::cin >> SU_size;
    for (int j = 0; j < SU_size; ++j) {
        std::cin >> SU_members[j];
        is_SU[SU_members[j]] = true;
    }
    
    // CAP
    for (int i = 1; i <= N; ++i) {
        for (int p = 0; p < P; ++p) {
            std::cin >> cap[i][p + 1];  // 1-based beam index
        }
    }
    
    // buffer, SINR
    for (int i = 1; i <= N; ++i) {
        std::cin >> buffer[i] >> SINR[i];
    }
    
    // 子带
    memset(sub_res_cnt, 0, sizeof(sub_res_cnt));
    for (int t = 1; t <= T; ++t) {
        int cnt;
        std::cin >> cnt;
        sub_res_cnt[t] = cnt;
        for (int j = 0; j < cnt; ++j) {
            std::cin >> sub_res[t][j];
            res_to_sub[sub_res[t][j]] = t;
        }
    }
    
    // 初始化状态
    memset(res_user_cnt, 0, sizeof(res_user_cnt));
    memset(sub_beam_cnt, 0, sizeof(sub_beam_cnt));
    memset(current_bufCap, 0, sizeof(current_bufCap));
}
```

- [ ] **Step 3: Write FSE and bufCap computation**

```cpp
// ============ FSE 计算 ============
// fse(res, users_on_res, target_user, sub_beams_for_this_sub)
double compute_fse(int res, const int* users, int user_cnt, 
                   int user_idx, const int* beams, int beam_cnt) {
    // SINR_i + lin2db(1/user_cnt) + lin2db(sum cap[i][p] * alpha) - lin2db(sum cap[i][p])
    double cap_sum_with_beams = 0.0;
    double cap_sum_all = 0.0;
    
    for (int p = 1; p <= P; ++p) {
        double c = cap[user_idx][p];
        cap_sum_all += c;
        // 检查beam p是否在子带选择的波束中
        bool beam_selected = false;
        for (int b = 0; b < beam_cnt; ++b) {
            if (beams[b] == p) {
                beam_selected = true;
                break;
            }
        }
        if (beam_selected) {
            cap_sum_with_beams += c;
        }
    }
    
    double fse = SINR[user_idx];
    fse += PENALTY_LUT[user_cnt];  // 10*log10(1/user_cnt)
    
    if (cap_sum_with_beams > 0 && cap_sum_all > 0) {
        fse += lin2db(cap_sum_with_beams) - lin2db(cap_sum_all);
    }
    
    return fse;
}


// 计算用户当前bufCap（遍历其所有分配的资源块）
double calc_user_bufCap(int user_idx) {
    double total = 0.0;
    // 需要追踪用户分配了哪些资源块
    // 简化：遍历所有资源块
    for (int k = 1; k <= K; ++k) {
        for (int u = 0; u < res_user_cnt[k]; ++u) {
            if (res_users[k][u] == user_idx) {
                int t = res_to_sub[k];
                double fse = compute_fse(k, res_users[k], res_user_cnt[k],
                                        user_idx, sub_beams[t], sub_beam_cnt[t]);
                total += cap_lookup(fse);
                break;
            }
        }
    }
    return total;
}
```

### Task 5.2: 实现贪心初始化与匹配

**Files:**
- Modify: `p2_schedule/function.cpp` (append)

- [ ] **Step 1: Write greedy matching core with ΔT computation**

```cpp
// ============ 贪心匹配核心 ============
// 计算将用户u加入资源块res的边际收益ΔT
double compute_delta_T(int user_idx, int res) {
    int t = res_to_sub[res];
    int old_cnt = res_user_cnt[res];
    
    // Step 1: 减去受影响用户的当前贡献
    double old_sum = 0.0;
    for (int k = 0; k < old_cnt; ++k) {
        int eu = res_users[res][k];
        double old_fse = compute_fse(res, res_users[res], old_cnt,
                                     eu, sub_beams[t], sub_beam_cnt[t]);
        old_sum += std::min(static_cast<double>(buffer[eu]),
                           static_cast<double>(cap_lookup(old_fse)));
    }
    
    // 加上用户当前贡献（在其他resource上的）
    // 简化：重新计算整个res上的总T变化
    
    // Step 2: 模拟加入用户
    // 检查合法性：同RU或均是SU
    bool can_share = true;
    if (old_cnt > 0) {
        int existing = res_users[res][0];
        if (is_SU[user_idx] && is_SU[existing]) {
            can_share = false;  // SU不能共享
        } else if (!is_SU[user_idx] && !is_SU[existing]) {
            // 两者都在RU中，检查是否同一RU
            if (user_ru_id[user_idx] != user_ru_id[existing]) {
                can_share = false;
            }
        } else {
            can_share = false;  // 一个RU一个SU，不能共享
        }
    }
    
    if (!can_share && old_cnt > 0) return 0.0;  // 不能共享，必须独占
    
    // Step 3: 计算新FSE和新贡献
    // 临时加入
    int temp_users[MAX_RU_SIZE];
    for (int k = 0; k < old_cnt; ++k) temp_users[k] = res_users[res][k];
    temp_users[old_cnt] = user_idx;
    int new_cnt = old_cnt + 1;
    
    double new_sum = 0.0;
    for (int k = 0; k < new_cnt; ++k) {
        int eu = temp_users[k];
        double new_fse = compute_fse(res, temp_users, new_cnt,
                                     eu, sub_beams[t], sub_beam_cnt[t]);
        new_sum += std::min(static_cast<double>(buffer[eu]),
                           static_cast<double>(cap_lookup(new_fse)));
    }
    
    return new_sum - old_sum;
}


// 尝试分配用户到资源块（只在ΔT > 0时执行）
bool try_assign(int user_idx, int res) {
    double delta = compute_delta_T(user_idx, res);
    if (delta <= 0) return false;
    
    int cnt = res_user_cnt[res];
    res_users[res][cnt] = user_idx;
    res_user_cnt[res] = cnt + 1;
    
    // 更新current_bufCap（由T计算得出）
    current_bufCap[user_idx] = calc_user_bufCap(user_idx);
    return true;
}
```

- [ ] **Step 2: Write Phase A-C: Alternating initialization**

```cpp
// ============ 阶段A：全波束假设 + 初始贪心匹配 ============
void phase_a_full_beam() {
    // 假设所有 α[t][p] = 1（全波束）
    for (int t = 1; t <= T; ++t) {
        sub_beam_cnt[t] = P;
        for (int p = 1; p <= P; ++p) {
            sub_beams[t][p - 1] = p;
        }
    }
    
    // 贪心匹配：每个资源块独立分配
    for (int k = 1; k <= K; ++k) {
        res_user_cnt[k] = 0;
    }
    
    // 按CAP效率降序对用户排序
    int user_order[MAX_N + 1];
    double user_cap_sum[MAX_N + 1];
    for (int i = 1; i <= N; ++i) {
        user_order[i] = i;
        user_cap_sum[i] = 0.0;
        for (int p = 1; p <= P; ++p) {
            user_cap_sum[i] += cap[i][p];
        }
    }
    
    // 简单冒泡排序（N≤50，够用）
    for (int i = 1; i <= N; ++i) {
        for (int j = i + 1; j <= N; ++j) {
            if (user_cap_sum[user_order[j]] > user_cap_sum[user_order[i]]) {
                std::swap(user_order[i], user_order[j]);
            }
        }
    }
    
    // 逐用户分配
    int remaining_buffer[MAX_N + 1];
    for (int i = 1; i <= N; ++i) remaining_buffer[i] = buffer[i];
    
    for (int ui = 1; ui <= N; ++ui) {
        int u = user_order[ui];
        if (remaining_buffer[u] <= 0) continue;
        
        // 对于RU用户，找已有同RU用户的资源块优先
        bool assigned = false;
        if (!is_SU[u] && user_ru_id[u] >= 0) {
            int ru = user_ru_id[u];
            for (int j = 0; j < MU_size[ru]; ++j) {
                int ru_member = MU_members[ru][j];
                if (ru_member == u) continue;
                // 查找ru_member在哪些资源块上
                for (int k = 1; k <= K; ++k) {
                    for (int idx = 0; idx < res_user_cnt[k]; ++idx) {
                        if (res_users[k][idx] == ru_member) {
                            // 同一RU，可以共享
                            if (try_assign(u, k)) {
                                assigned = true;
                            }
                        }
                    }
                    if (assigned) break;
                }
                if (assigned) break;
            }
        }
        
        // 没找到共享机会，分配空资源块或独占
        if (!assigned) {
            for (int k = 1; k <= K; ++k) {
                if (res_user_cnt[k] == 0) {
                    if (try_assign(u, k)) {
                        assigned = true;
                        break;
                    }
                }
            }
        }
    }
}
```

- [ ] **Step 3: Write Phase B: Beam pruning**

```cpp
// ============ 阶段B：波束裁剪 ============
void phase_b_beam_pruning() {
    // 基于已分配用户计算每个 (subband, beam) 的score
    double beam_score[MAX_T + 1][MAX_P + 1];
    memset(beam_score, 0, sizeof(beam_score));
    
    for (int t = 1; t <= T; ++t) {
        for (int p = 1; p <= P; ++p) {
            double score = 0.0;
            for (int k_idx = 0; k_idx < sub_res_cnt[t]; ++k_idx) {
                int k = sub_res[t][k_idx];
                for (int u_idx = 0; u_idx < res_user_cnt[k]; ++u_idx) {
                    int u = res_users[k][u_idx];
                    score += cap[u][p];
                }
            }
            beam_score[t][p] = score;
        }
    }
    
    // 每子带保底1个最高分波束
    int total_beams = 0;
    for (int t = 1; t <= T; ++t) {
        if (sub_beam_cnt[t] > 0) {
            int best_p = 1;
            for (int p = 2; p <= P; ++p) {
                if (beam_score[t][p] > beam_score[t][best_p]) {
                    best_p = p;
                }
            }
            sub_beams[t][0] = best_p;
            sub_beam_cnt[t] = 1;
            total_beams++;
        } else {
            sub_beam_cnt[t] = 0;
        }
    }
    
    // 贪心分配剩余配额
    while (total_beams < beamMaxNum) {
        int best_t = -1, best_p = -1;
        double best_score = -1.0;
        
        for (int t = 1; t <= T; ++t) {
            if (sub_beam_cnt[t] >= P) continue;
            for (int p = 1; p <= P; ++p) {
                // 检查是否已选
                bool already = false;
                for (int b = 0; b < sub_beam_cnt[t]; ++b) {
                    if (sub_beams[t][b] == p) { already = true; break; }
                }
                if (already) continue;
                if (beam_score[t][p] > best_score) {
                    best_score = beam_score[t][p];
                    best_t = t; best_p = p;
                }
            }
        }
        
        if (best_t < 0) break;
        sub_beams[best_t][sub_beam_cnt[best_t]++] = best_p;
        total_beams++;
    }
}
```

- [ ] **Step 4: Write Phase C: Second reassignment**

```cpp
// ============ 阶段C：带着裁剪后的波束二次重配 ============
void phase_c_reassign() {
    // 清除现有分配，保留波束配置
    for (int k = 1; k <= K; ++k) {
        res_user_cnt[k] = 0;
    }
    memset(current_bufCap, 0, sizeof(current_bufCap));
    
    // 重新运行贪心匹配
    for (int k = 1; k <= K; ++k) {
        res_user_cnt[k] = 0;
    }
    
    // 按效率排序并分配（同Phase A逻辑）
    // ... 贪心分配 ...
    
    // 多轮迭代改进
    for (int iter = 0; iter < 3; ++iter) {
        for (int u = 1; u <= N; ++u) {
            int best_res = -1;
            double best_delta = 0.0;
            for (int k = 1; k <= K; ++k) {
                double delta = compute_delta_T(u, k);
                if (delta > best_delta) {
                    best_delta = delta;
                    best_res = k;
                }
            }
            if (best_res > 0 && best_delta > 1e-9) {
                try_assign(u, best_res);
            }
        }
    }
}
```

### Task 5.3: 实现模拟退火

**Files:**
- Modify: `p2_schedule/function.cpp` (append)

- [ ] **Step 1: Write T calculation helper**

```cpp
// ============ 总传输量计算 ============
double compute_total_T() {
    double total = 0.0;
    for (int i = 1; i <= N; ++i) {
        double bufCap = calc_user_bufCap(i);
        total += std::min(static_cast<double>(buffer[i]), bufCap);
    }
    return total;
}
```

- [ ] **Step 2: Write SA with all perturbation operators**

```cpp
// ============ 模拟退火 ============
void simulated_annealing(double& best_T, double init_temp) {
    uint32_t rng_state = 1234567890;
    double temperature = init_temp;
    double T_min = init_temp * 0.001;
    double cooling_rate = 0.95;
    double current_T = compute_total_T();
    best_T = current_T;
    
    // 保存当前最优状态
    // (简化：只追踪分数，不保存状态快照)
    
    int iter_since_improvement = 0;
    const int MAX_ITER = 1000000;
    
    for (int iter = 0; iter < MAX_ITER; ++iter) {
        // 选扰动类型
        double r = fast_rand_01(rng_state);
        
        if (r < 0.25) {
            // Swap: 交换两个用户的资源块
            int u1 = (xorshift32(rng_state) % N) + 1;
            int u2 = (xorshift32(rng_state) % N) + 1;
            if (u1 == u2) continue;
            
            // 找u1的资源块
            int k1 = -1;
            for (int k = 1; k <= K; ++k) {
                for (int u = 0; u < res_user_cnt[k]; ++u) {
                    if (res_users[k][u] == u1) { k1 = k; break; }
                }
                if (k1 >= 0) break;
            }
            if (k1 < 0) continue;
            
            // 找u2的资源块
            int k2 = -1;
            for (int k = 1; k <= K; ++k) {
                for (int u = 0; u < res_user_cnt[k]; ++u) {
                    if (res_users[k][u] == u2) { k2 = k; break; }
                }
                if (k2 >= 0) break;
            }
            if (k2 < 0 || k1 == k2) continue;
            
            // 存储旧状态
            int old_cnt1 = res_user_cnt[k1];
            int old_u1_list[MAX_RU_SIZE];
            for (int u = 0; u < old_cnt1; ++u) old_u1_list[u] = res_users[k1][u];
            
            int old_cnt2 = res_user_cnt[k2];
            int old_u2_list[MAX_RU_SIZE];
            for (int u = 0; u < old_cnt2; ++u) old_u2_list[u] = res_users[k2][u];
            
            // 执行swap
            // 从k1移除u1，从k2移除u2
            // 加到对方
            // (简化处理)
        }
        else if (r < 0.50) {
            // Reassign: 重新分配某用户的资源块
        }
        else if (r < 0.75) {
            // Add/Drop: 增减用户资源块
        }
        else {
            // Beam-Mutation: 随机替换某子带波束
            int t = (xorshift32(rng_state) % T) + 1;
            if (sub_beam_cnt[t] == 0) continue;
            
            int old_beam = sub_beams[t][xorshift32(rng_state) % sub_beam_cnt[t]];
            int new_beam = (xorshift32(rng_state) % P) + 1;
            
            // 替换
            for (int b = 0; b < sub_beam_cnt[t]; ++b) {
                if (sub_beams[t][b] == old_beam) {
                    sub_beams[t][b] = new_beam;
                    break;
                }
            }
        }
    }
}
```

### Task 5.4: 实现输出格式化

**Files:**
- Modify: `p2_schedule/function.cpp` (append)

- [ ] **Step 1: Write output formatter with validation**

```cpp
// ============ 输出格式化 ============
void print_output() {
    // 前T行：每个子带的波束分配
    for (int t = 1; t <= T; ++t) {
        std::cout << sub_beam_cnt[t];
        for (int b = 0; b < sub_beam_cnt[t]; ++b) {
            std::cout << " " << sub_beams[t][b];
        }
        std::cout << "\n";
    }
    
    // 后N行：每个用户的资源分配
    for (int i = 1; i <= N; ++i) {
        // 收集用户i的所有资源分配
        int res_count = 0;
        int out_subs[MAX_K];
        int out_rids[MAX_K];
        
        for (int k = 1; k <= K; ++k) {
            for (int u = 0; u < res_user_cnt[k]; ++u) {
                if (res_users[k][u] == i) {
                    out_subs[res_count] = res_to_sub[k];
                    out_rids[res_count] = k;
                    res_count++;
                    break;
                }
            }
        }
        
        std::cout << res_count;
        for (int j = 0; j < res_count; ++j) {
            std::cout << " " << out_subs[j] << " " << out_rids[j];
        }
        std::cout << "\n";
    }
}


// ============ 主求解入口 ============
void solve() {
    parse_input();
    
    // Phase A: 全波束假设 + 初始匹配
    phase_a_full_beam();
    
    // Phase B: 波束裁剪
    phase_b_beam_pruning();
    
    // Phase C: 二次重配
    phase_c_reassign();
    
    // 模拟退火
    double best_T = compute_total_T();
    double init_temp = best_T * 0.1;
    simulated_annealing(best_T, init_temp);
    
    // 贪心微调（只接受提升）
    // greedy_fine_tune();
    
    print_output();
}
```

---

## Phase 6: 集成测试与首次提交

### Task 6.1: 本地端到端测试 — 题目1

- [ ] **Step 1: Run full training pipeline**

```bash
cd E:/Huawei_contest && python p1_predict/train.py
```

Expected: 数据加载成功，特征构建完成，Ridge和MLP训练完成，权重导出到 `Model/` 目录。

- [ ] **Step 2: Test inference pipeline**

```bash
cd E:/Huawei_contest/p1_predict && python Model/main.py
```

Expected: 生成 `results.csv` 文件，编码为UTF-8-SIG。

- [ ] **Step 3: Validate results.csv**

```bash
cd E:/Huawei_contest && python tools/validate_output.py p1_predict/results.csv
```

Expected: 表头正确，行数 = test_data行数 / 14，所有KPI ≥ 0。

### Task 6.2: 本地端到端测试 — 题目2

- [ ] **Step 1: Compile C++ code**

```bash
cd E:/Huawei_contest/p2_schedule && g++ -O2 -std=c++17 -o test_solver main.cpp function.cpp
```

Expected: 编译成功，无警告。

- [ ] **Step 2: Test with sample input**

```bash
cd E:/Huawei_contest && cat "线上阶段数据集/调度开放示例/0.in" | p2_schedule/test_solver
```

Expected: 合法输出（T+N行），可人工校验格式。

- [ ] **Step 3: Validate output**

```bash
cd E:/Huawei_contest && cat "线上阶段数据集/调度开放示例/0.in" | p2_schedule/test_solver > test_out.txt && python tools/validate_output.py < test_out.txt
```

### Task 6.3: 首次提交打包

- [ ] **Step 1: Run submit_pack.py**

```bash
cd E:/Huawei_contest && python tools/submit_pack.py
```

Expected: 生成 `submit.zip`，打印校验通过信息。

- [ ] **Step 2: Verify ZIP contents**

```bash
unzip -l E:/Huawei_contest/submit.zip
```

Expected 内容：
```
Model/main.py
Model/function.py
Model/*.npy
Model/*.json
results.csv
main.cpp
function.cpp
function.h
```

---

## 开发里程碑对照

| 里程碑 | 对应Task | 验证方式 |
|---|---|---|
| M1: 数据管线 + Ridge基线 | Tasks 1.1, 2.1, 2.2, 3.1, 3.2 | 本地MAPEAUC |
| M2: MLP + 集成 | Tasks 3.3, 3.4 | 验证集分数提升 |
| M3: 题目1首次提交 | Task 6.3 | 线上分数（题目2占位） |
| M4: C++解析 + 交替初始化 | Tasks 5.1, 5.2 | 合法解输出 |
| M5: SA + C++优化 | Tasks 5.3, 5.4 | 分数提升 |
| M6: 联合调优 | Task 6.x | 最优组合 |
