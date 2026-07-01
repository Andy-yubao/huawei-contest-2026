"""题目1 推理管线 v2 — TabularResNet + Embedding 特征 + NumPy 前向传播

自包含推理文件：无 PyTorch/pandas 依赖，仅 numpy + 标准库。
加载训练阶段导出的 .npy 权重，对 test_data.csv 进行推理，
输出 results.csv (UTF-8-SIG)。

Usage:  python main.py  (main.py calls function.predict())
"""

import numpy as np
import csv
import json
import os
import datetime

try:
    from .history_imputation import fill_history_nil
except ImportError:
    from history_imputation import fill_history_nil

try:
    from .prediction_postprocess import postprocess_predictions
except ImportError:
    from prediction_postprocess import postprocess_predictions

# ============================================================================
# 0. Time utilities
# ============================================================================
def parse_time_to_absolute_hour(time_str):
    """Convert '2024/7/20 12:00' to absolute hour since 2024-01-01 00:00."""
    try:
        parts = time_str.strip().split(' ')
        date_parts = parts[0].split('/')
        y, m, d = int(date_parts[0]), int(date_parts[1]), int(date_parts[2])
        h = int(parts[1].split(':')[0])
        dt = datetime.datetime(y, m, d, h)
        epoch = datetime.datetime(2024, 1, 1, 0)
        return int((dt - epoch).total_seconds() / 3600)
    except (ValueError, IndexError, OverflowError):
        return 0


def extract_date_from_time(time_str):
    """Convert '2024/7/20 12:00' to '20240720'."""
    parts = time_str.strip().split(' ')
    date_parts = parts[0].split('/')
    return (f'{int(date_parts[0]):04d}'
            f'{int(date_parts[1]):02d}'
            f'{int(date_parts[2]):02d}')


def generate_output_times(last_input_time_str, n=24):
    """Generate n consecutive hourly time strings after the last input time."""
    parts = last_input_time_str.strip().split(' ')
    date_parts = parts[0].split('/')
    yr, mo, dy = int(date_parts[0]), int(date_parts[1]), int(date_parts[2])
    last_dt = datetime.datetime(yr, mo, dy, int(parts[1].split(':')[0]))

    times = []
    for h_offset in range(1, n + 1):
        next_dt = last_dt + datetime.timedelta(hours=h_offset)
        times.append(f"{next_dt.year}/{next_dt.month}/{next_dt.day} {next_dt.hour}:00")
    return times


# ============================================================================
# 1. Feature engineering v2 (self-contained)
# ============================================================================

CHINESE_HOLIDAYS_2024 = {
    '20240101',
    '20240210', '20240211', '20240212', '20240213', '20240214', '20240215',
    '20240216', '20240217',
    '20240404', '20240405', '20240406',
    '20240501', '20240502', '20240503', '20240504', '20240505',
    '20240608', '20240609', '20240610',
    '20240915', '20240916', '20240917',
    '20241001', '20241002', '20241003', '20241004', '20241005', '20241006',
    '20241007',
}


def is_holiday_or_weekend(date_str):
    try:
        year = int(date_str[:4])
        month = int(date_str[4:6])
        day = int(date_str[6:8])
        dt = datetime.date(year, month, day)
        if date_str in CHINESE_HOLIDAYS_2024:
            return 1.0
        if dt.weekday() >= 5:
            return 1.0
        return 0.0
    except (ValueError, OverflowError):
        return 0.0


def build_lag_features(kpi_history):
    """[336,4] → [24,24]: 6 lags × 4 KPIs."""
    lags = [1, 2, 3, 24, 48, 168]
    H = 24
    feats = np.zeros((H, len(lags) * 4), dtype=np.float64)
    for h in range(H):
        for li, L in enumerate(lags):
            src_idx = 336 - L + h
            val = kpi_history[src_idx] if 0 <= src_idx < 336 else kpi_history[-1]
            feats[h, li * 4:(li + 1) * 4] = val
    return feats


def build_differential_lag_features(kpi_history):
    """[336,4] → [24,8]: (lag1-lag2)×4 + (lag24-lag48)×4."""
    H = 24
    feats = np.zeros((H, 8), dtype=np.float64)
    for h in range(H):
        i1 = 336 - 1 + h
        v1 = kpi_history[i1] if 0 <= i1 < 336 else kpi_history[-1]
        i2 = 336 - 2 + h
        v2 = kpi_history[i2] if 0 <= i2 < 336 else kpi_history[-1]
        i24 = 336 - 24 + h
        v24 = kpi_history[i24] if 0 <= i24 < 336 else kpi_history[-1]
        i48 = 336 - 48 + h
        v48 = kpi_history[i48] if 0 <= i48 < 336 else kpi_history[-1]
        feats[h, 0:4] = v1 - v2
        feats[h, 4:8] = v24 - v48
    return feats


def build_agg_features(kpi_history):
    """[336,4] → [16]: 24h_mean(4)+12h_mean(4)+day_night_ratio(4)+trend(4)."""
    n = kpi_history.shape[0]
    mean_24h = kpi_history[-24:, :].mean(axis=0)
    mean_12h = kpi_history[-12:, :].mean(axis=0)

    ndays = min(7, n // 24)
    day_means, night_means = [], []
    for d in range(ndays):
        start = n - 24 * (d + 1)
        end = n - 24 * d
        chunk = kpi_history[start:end, :]
        day = chunk[8:20, :] if chunk.shape[0] >= 20 else chunk
        if chunk.shape[0] >= 24:
            night = np.concatenate([chunk[0:8, :], chunk[20:24, :]], axis=0)
        else:
            night = chunk
        day_means.append(day.mean(axis=0) if len(day) > 0 else np.zeros(4))
        night_means.append(night.mean(axis=0) if len(night) > 0 else np.ones(4))

    if day_means:
        avg_day = np.mean(day_means, axis=0)
        avg_night = np.mean(night_means, axis=0) + 1e-8
        day_night = avg_day / avg_night
    else:
        day_night = np.ones(4)

    lookback = min(72, n)
    xv = np.arange(lookback, dtype=np.float64)
    yv = kpi_history[-lookback:, :]
    sx = xv.sum()
    sy = yv.sum(axis=0)
    sxy = (xv[:, None] * yv).sum(axis=0)
    sx2 = (xv ** 2).sum()
    d = lookback * sx2 - sx ** 2
    trend = np.zeros(4, dtype=np.float64)
    if np.abs(d) > 1e-10:
        trend = np.clip((lookback * sxy - sx * sy) / d, -1e4, 1e4)
    trend = np.nan_to_num(trend, nan=0.0, posinf=0.0, neginf=0.0)

    return np.concatenate([mean_24h, mean_12h, day_night, trend])


def encode_time_features_v2(start_hour_abs, total_len=360):
    """Time: (cont [total_len,6], hour_idx [total_len], dow_idx [total_len])."""
    cont = np.zeros((total_len, 6), dtype=np.float64)
    hour_idx = np.zeros(total_len, dtype=np.int64)
    dow_idx = np.zeros(total_len, dtype=np.int64)

    epoch = datetime.datetime(2024, 1, 1, 0)
    for i in range(total_len):
        abs_h = start_hour_abs + i
        hod = abs_h % 24
        dow_val = (abs_h // 24) % 7

        cont[i, 0] = np.sin(2 * np.pi * hod / 24)
        cont[i, 1] = np.cos(2 * np.pi * hod / 24)
        cont[i, 2] = np.sin(2 * np.pi * dow_val / 7)
        cont[i, 3] = np.cos(2 * np.pi * dow_val / 7)
        cont[i, 4] = 1.0 if dow_val < 5 else 0.0

        dt = epoch + datetime.timedelta(hours=abs_h)
        cont[i, 5] = is_holiday_or_weekend(f'{dt.year:04d}{dt.month:02d}{dt.day:02d}')

        hour_idx[i] = hod
        dow_idx[i] = dow_val

    return cont, hour_idx, dow_idx


def encode_weather_features_v2(weather, weather_vocab, date_str):
    """Weather: (cont [24,9], weather_idx [24])."""
    wdata = weather.get(date_str, None)

    def sf(v):
        if v is None:
            return 0.0
        try:
            fv = float(v)
            return 0.0 if np.isnan(fv) else fv
        except (ValueError, TypeError):
            return 0.0

    if wdata is not None:
        wt_str = wdata.get('weather_type', '')
        widx = weather_vocab.get(wt_str, 0)
        carr = np.array([
            sf(wdata.get('temp_max')), sf(wdata.get('temp_min')),
            sf(wdata.get('temp_avg')), sf(wdata.get('humidity_rel')),
            sf(wdata.get('humidity_abs')), sf(wdata.get('precipitation')),
            sf(wdata.get('wind_speed')), sf(wdata.get('wind_max')),
            1.0 if sf(wdata.get('precipitation')) > 0 else 0.0,
        ], dtype=np.float64)
    else:
        widx = 0
        carr = np.zeros(9, dtype=np.float64)

    return np.tile(carr, (24, 1)), np.full(24, widx, dtype=np.int64)


def encode_static_features_v2(params, scene_vocab, cell_vocab, cell):
    """Static: (cont [4], scene_idx int, cell_idx int)."""
    pdata = params.get(cell, None)
    if pdata is not None:
        az = float(pdata.get('azimuth', 0) or 0)
        azr = np.radians(az)
        cont = np.array([
            np.sin(azr), np.cos(azr),
            float(pdata.get('x', 0) or 0), float(pdata.get('y', 0) or 0),
        ], dtype=np.float64)
        sc_str = pdata.get('scene', '')
        sc_idx = scene_vocab.get(sc_str, 0)
    else:
        cont = np.zeros(4, dtype=np.float64)
        sc_idx = 0
    cell_idx = cell_vocab.get(cell, 0)
    return cont, sc_idx, cell_idx


def build_cross_features_v2(time_cont_24h, is_rain_24h):
    """Cross: [24,4]."""
    sin_h, cos_h = time_cont_24h[:, 0], time_cont_24h[:, 1]
    is_workday = time_cont_24h[:, 4]
    cross = np.zeros((24, 4), dtype=np.float64)
    cross[:, 0] = sin_h * is_rain_24h
    cross[:, 1] = cos_h * is_rain_24h
    cross[:, 2] = is_workday * sin_h
    cross[:, 3] = is_workday * cos_h
    return cross


def build_features_for_sample_v2(
        kpi_history, cell, params, weather,
        cell_vocab, weather_vocab, scene_vocab,
        start_hour_abs, weather_date_str):
    """Build structured v2 features.

    Returns: (cont_24h [24,71], cat_dict)
    """
    lag_feat = build_lag_features(kpi_history)
    diff_feat = build_differential_lag_features(kpi_history)
    agg = build_agg_features(kpi_history)
    agg_tiled = np.tile(agg, (24, 1))
    tc, hi, di = encode_time_features_v2(start_hour_abs, 360)
    time_24h = tc[336:360, :]
    hour_idx = hi[336:360]
    dow_idx = di[336:360]
    wc, wi = encode_weather_features_v2(weather, weather_vocab, weather_date_str)
    sc, scene_idx, cell_idx = encode_static_features_v2(
        params, scene_vocab, cell_vocab, cell)
    static_tiled = np.tile(sc, (24, 1))
    cross = build_cross_features_v2(time_24h, wc[:, 8])

    cont_24h = np.concatenate([
        lag_feat,       # 24
        diff_feat,      # 8
        agg_tiled,      # 16
        time_24h,       # 6
        wc,             # 9
        static_tiled,   # 4
        cross,          # 4
    ], axis=1)  # [24, 71]

    cat_dict = {
        'cell_idx': cell_idx,
        'scene_idx': scene_idx,
        'weather_idx': int(wi[0]),
        'hour_idx': hour_idx,       # [24] int64
        'dow_idx': dow_idx,         # [24] int64
    }
    return cont_24h, cat_dict


# ============================================================================
# 2. NIL filling (per-sample)
# ============================================================================
def _fill_nil_for_sample(kpi_history, times):
    """Compatibility wrapper around the shared training/inference imputer."""
    return fill_history_nil(kpi_history, times)


# ============================================================================
# 3. Data loading
# ============================================================================
def _parse_kpi(val_str):
    s = str(val_str).strip()
    if s == 'NIL' or s == '':
        return np.nan
    try:
        v = float(s)
        return v if v >= 0 else np.nan
    except ValueError:
        return np.nan


def load_test_data():
    filepath = 'test_data.csv'
    all_records = []
    with open(filepath, 'r', encoding='utf-8-sig') as f:
        reader = csv.reader(f)
        next(reader)  # skip header
        for row in reader:
            if len(row) < 6:
                continue
            all_records.append({
                'time': row[0].strip(),
                'cell': row[1].strip(),
                'kpis': np.array([_parse_kpi(row[j]) for j in range(2, 6)], dtype=np.float64),
            })

    samples = []
    for start in range(0, len(all_records), 336):
        chunk = all_records[start:start + 336]
        if len(chunk) < 336:
            continue
        samples.append({'cell': chunk[0]['cell'], 'records': chunk})
    return samples


def load_parameter():
    filepath = 'parameter.csv'
    params = {}
    with open(filepath, 'r', encoding='utf-8-sig') as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            if len(row) < 5:
                continue
            cell = row[0].strip()
            try:
                params[cell] = {
                    'azimuth': float(row[1]) if row[1].strip() else 0.0,
                    'scene': row[2].strip(),
                    'x': float(row[3]) if row[3].strip() else 0.0,
                    'y': float(row[4]) if row[4].strip() else 0.0,
                }
            except (ValueError, IndexError):
                params[cell] = {'azimuth': 0.0, 'scene': '', 'x': 0.0, 'y': 0.0}
    return params


def load_weather():
    filepath = 'weather.csv'
    weather = {}
    with open(filepath, 'r', encoding='utf-8-sig') as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            if len(row) < 10:
                continue
            date_key = row[0].strip()
            try:
                weather[date_key] = {
                    'weather_type': row[1].strip() if len(row) > 1 else '',
                    'temp_max': float(row[2]) if row[2].strip() and row[2].strip() != '/' else np.nan,
                    'temp_min': float(row[3]) if row[3].strip() and row[3].strip() != '/' else np.nan,
                    'temp_avg': float(row[4]) if row[4].strip() and row[4].strip() != '/' else np.nan,
                    'humidity_rel': float(row[5]) if row[5].strip() and row[5].strip() != '/' else np.nan,
                    'humidity_abs': float(row[6]) if row[6].strip() and row[6].strip() != '/' else np.nan,
                    'precipitation': float(row[7]) if row[7].strip() and row[7].strip() != '/' else 0.0,
                    'wind_speed': float(row[8]) if row[8].strip() and row[8].strip() != '/' else np.nan,
                    'wind_max': float(row[9]) if row[9].strip() and row[9].strip() != '/' else np.nan,
                }
            except (ValueError, IndexError):
                pass
    return weather


# ============================================================================
# 4. NumPy LayerNorm and ResidualBlock
# ============================================================================
def _layer_norm(x, gamma, beta, eps=1e-5):
    """NumPy LayerNorm matching PyTorch nn.LayerNorm.

    x: [B, D], gamma: [D], beta: [D]
    """
    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps) * gamma + beta


def _residual_block(x, fc1_W, fc1_b, ln1_g, ln1_b, fc2_W, fc2_b, ln2_g, ln2_b):
    """NumPy ResidualBlock matching PyTorch version.

    x: [B, H]
    """
    residual = x
    out = _layer_norm(x @ fc1_W.T + fc1_b, ln1_g, ln1_b)
    out = np.maximum(0, out)  # ReLU
    out = _layer_norm(out @ fc2_W.T + fc2_b, ln2_g, ln2_b)
    out = out + residual
    return np.maximum(0, out)  # ReLU


# ============================================================================
# 5. TabularResNet NumPy inference
# ============================================================================
class TabularResNetNumpy:
    """NumPy TabularResNet — loads exported .npy weights at inference time."""

    def __init__(self):
        self.emb_cell = None
        self.emb_scene = None
        self.emb_weather = None
        self.emb_hour = None
        self.emb_dow = None
        self.block_params = []
        self.n_blocks = 0
        self.hidden_dim = 0
        self.cont_dim = 71
        self.n_hours = 24

    def load(self, model_dir):
        """Load all .npy weights from model_dir."""
        self.emb_cell = np.load(os.path.join(model_dir, 'emb_cell.npy'))
        self.emb_scene = np.load(os.path.join(model_dir, 'emb_scene.npy'))
        self.emb_weather = np.load(os.path.join(model_dir, 'emb_weather.npy'))
        self.emb_hour = np.load(os.path.join(model_dir, 'emb_hour.npy'))
        self.emb_dow = np.load(os.path.join(model_dir, 'emb_dow.npy'))

        self.input_W = np.load(os.path.join(model_dir, 'input_W.npy'))
        self.input_b = np.load(os.path.join(model_dir, 'input_b.npy'))
        self.input_ln_gamma = np.load(os.path.join(model_dir, 'input_ln_gamma.npy'))
        self.input_ln_beta = np.load(os.path.join(model_dir, 'input_ln_beta.npy'))

        meta_path = os.path.join(model_dir, 'model_meta.json')
        if os.path.exists(meta_path):
            with open(meta_path, 'r') as f:
                meta = json.load(f)
            self.n_blocks = meta['n_blocks']
            self.hidden_dim = meta['hidden_dim']
            self.cont_dim = meta.get('cont_dim', 71)
            self.n_hours = meta.get('n_hours', 24)
        else:
            self.n_blocks = int(np.load(os.path.join(model_dir, 'n_blocks.npy')))
            self.hidden_dim = self.input_b.shape[0]

        self.block_params = []
        for i in range(self.n_blocks):
            self.block_params.append({
                'fc1_W': np.load(os.path.join(model_dir, f'block{i}_fc1_W.npy')),
                'fc1_b': np.load(os.path.join(model_dir, f'block{i}_fc1_b.npy')),
                'ln1_gamma': np.load(os.path.join(model_dir, f'block{i}_ln1_gamma.npy')),
                'ln1_beta': np.load(os.path.join(model_dir, f'block{i}_ln1_beta.npy')),
                'fc2_W': np.load(os.path.join(model_dir, f'block{i}_fc2_W.npy')),
                'fc2_b': np.load(os.path.join(model_dir, f'block{i}_fc2_b.npy')),
                'ln2_gamma': np.load(os.path.join(model_dir, f'block{i}_ln2_gamma.npy')),
                'ln2_beta': np.load(os.path.join(model_dir, f'block{i}_ln2_beta.npy')),
            })

        self.output_W = np.load(os.path.join(model_dir, 'output_W.npy'))
        self.output_b = np.load(os.path.join(model_dir, 'output_b.npy'))

    def forward(self, cont_24h, cat_indices):
        """Forward pass matching TabularResNet.forward().

        Args:
          cont_24h: [B,24,71] or [24,71] float64
          cat_indices: dict with cell_idx, scene_idx, weather_idx, hour_idx, dow_idx
        Returns: [B,96] or [96] float64
        """
        has_batch = cont_24h.ndim == 3
        if not has_batch:
            cont = cont_24h[np.newaxis, :, :]
            ci = np.atleast_1d(np.int64(cat_indices['cell_idx']))
            si = np.atleast_1d(np.int64(cat_indices['scene_idx']))
            wi = np.atleast_1d(np.int64(cat_indices['weather_idx']))
            hi = np.atleast_2d(cat_indices['hour_idx'].astype(np.int64))
            di = np.atleast_2d(cat_indices['dow_idx'].astype(np.int64))
            if hi.shape[0] != 1:
                hi = hi[np.newaxis, :]
            if di.shape[0] != 1:
                di = di[np.newaxis, :]
        else:
            cont = cont_24h
            ci = np.atleast_1d(cat_indices['cell_idx'].astype(np.int64))
            si = np.atleast_1d(cat_indices['scene_idx'].astype(np.int64))
            wi = np.atleast_1d(cat_indices['weather_idx'].astype(np.int64))
            hi = cat_indices['hour_idx'].astype(np.int64)
            di = cat_indices['dow_idx'].astype(np.int64)

        B = cont.shape[0]

        # Embedding lookups
        cell_emb = self.emb_cell[ci]        # [B, 16]
        scene_emb = self.emb_scene[si]      # [B, 8]
        weather_emb = self.emb_weather[wi]  # [B, 2]
        hour_emb = self.emb_hour[hi]        # [B, 24, 4]
        dow_emb = self.emb_dow[di]          # [B, 24, 4]

        # Expand to each hour
        cell_exp = np.repeat(cell_emb[:, np.newaxis, :], self.n_hours, axis=1)
        scene_exp = np.repeat(scene_emb[:, np.newaxis, :], self.n_hours, axis=1)
        weather_exp = np.repeat(weather_emb[:, np.newaxis, :], self.n_hours, axis=1)

        # Per-hour concat: [B, 24, 105]
        per_hour = np.concatenate([
            cont, cell_exp, scene_exp, weather_exp, hour_emb, dow_emb
        ], axis=-1)

        # Flatten
        x = per_hour.reshape(B, -1)  # [B, 2520]

        # Input projection (PyTorch stores Linear weights as [out, in], need .T)
        x = _layer_norm(x @ self.input_W.T + self.input_b,
                        self.input_ln_gamma, self.input_ln_beta)
        x = np.maximum(0, x)

        # Residual blocks
        for bp in self.block_params:
            x = _residual_block(
                x,
                bp['fc1_W'], bp['fc1_b'],
                bp['ln1_gamma'], bp['ln1_beta'],
                bp['fc2_W'], bp['fc2_b'],
                bp['ln2_gamma'], bp['ln2_beta'],
            )

        # Output
        out = x @ self.output_W.T + self.output_b  # [B, 96]

        if not has_batch:
            return out[0, :]
        return out


# ============================================================================
# 6. Main predict function
# ============================================================================
def predict():
    """Load model, read test data, predict, write results.csv."""
    model_dir = os.path.dirname(os.path.abspath(__file__))

    # Load scalers
    scaler_cont_mu = np.load(os.path.join(model_dir, 'scaler_cont_mu.npy'))
    scaler_cont_sigma = np.load(os.path.join(model_dir, 'scaler_cont_sigma.npy'))
    target_mu = np.load(os.path.join(model_dir, 'target_mu.npy'))
    target_sigma = np.load(os.path.join(model_dir, 'target_sigma.npy'))

    # Load model
    model = TabularResNetNumpy()
    model.load(model_dir)

    # Load vocabularies
    with open(os.path.join(model_dir, 'vocab_cell.json'), 'r', encoding='utf-8') as f:
        cell_vocab = json.load(f)
    with open(os.path.join(model_dir, 'vocab_weather.json'), 'r', encoding='utf-8') as f:
        weather_vocab = json.load(f)
    with open(os.path.join(model_dir, 'vocab_scene.json'), 'r', encoding='utf-8') as f:
        scene_vocab = json.load(f)

    # Load input data
    test_samples = load_test_data()
    params = load_parameter()
    weather = load_weather()

    output_rows = []
    for sample in test_samples:
        cell = sample['cell']
        records = sample['records']
        times = [r['time'] for r in records]

        kpi_history = np.array([r['kpis'] for r in records], dtype=np.float64)
        kpi_history = _fill_nil_for_sample(kpi_history, times)

        start_hour_abs = parse_time_to_absolute_hour(times[0])
        first_pred_time = generate_output_times(times[-1], n=1)[0]
        weather_date_str = extract_date_from_time(first_pred_time)

        cont_24h, cat_dict = build_features_for_sample_v2(
            kpi_history, cell, params, weather,
            cell_vocab, weather_vocab, scene_vocab,
            start_hour_abs, weather_date_str,
        )

        # Standardize
        cont_std = (cont_24h - scaler_cont_mu) / scaler_cont_sigma

        # Forward
        pred_std = model.forward(cont_std, cat_dict)

        # Inverse standardize + clip
        pred_raw = pred_std * target_sigma + target_mu
        pred_raw = postprocess_predictions(pred_raw)

        pred_24h = pred_raw.reshape(24, 4)
        output_times = generate_output_times(times[-1], n=24)

        for h in range(24):
            output_rows.append([
                output_times[h], cell,
                f'{pred_24h[h, 0]:.4f}', f'{pred_24h[h, 1]:.4f}',
                f'{pred_24h[h, 2]:.4f}', f'{pred_24h[h, 3]:.4f}',
            ])

    header = ['时间', '小区名称', '小区上行平均激活用户数',
              '小区下行平均激活用户数', '下行平均使用的PRB个数', '上行平均使用的PRB个数']
    with open('results.csv', 'w', encoding='utf-8-sig', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(output_rows)

    print(f"[inference] {len(output_rows)} rows written to results.csv")
