"""特征工程 v2 — 结构化输出 + Embedding 索引 + 差分特征 + 节假日标记

Changes from v1 (feature_engineering.py):
  - One-Hot → Embedding indices (scene, weather_type, hour, dow, cell)
  - New: differential lag features (lag1-lag2, lag24-lag48)
  - New: Chinese holidays 2024 + weekend marker
  - Returns structured output: (cont_24h, cat_indices_dict) instead of flat array
  - Per-sample: cont_24h [24, 71], cat_indices dict, Y [96]

Feature breakdown per hour (105 total):
  cont (71): lag(24) + diff_lag(8) + agg(16) + time(6) + weather_num(9) + static_num(4) + cross(4)
  embed (34): hour(4) + dow(4) + cell(16) + scene(8) + weather(2)
"""

import numpy as np
import datetime

# ============================================================================
# Chinese holidays 2024 — hardcoded for holiday/weekend marker feature
# ============================================================================
CHINESE_HOLIDAYS_2024 = {
    '20240101',  # 元旦
    '20240210', '20240211', '20240212', '20240213', '20240214', '20240215',
    '20240216', '20240217',  # 春节 (Feb 10-17)
    '20240404', '20240405', '20240406',  # 清明节
    '20240501', '20240502', '20240503', '20240504', '20240505',  # 劳动节
    '20240608', '20240609', '20240610',  # 端午节
    '20240915', '20240916', '20240917',  # 中秋节
    '20241001', '20241002', '20241003', '20241004', '20241005', '20241006',
    '20241007',  # 国庆节
}


def is_holiday_or_weekend(date_str):
    """Check if a date (format 'YYYYMMDD') is a Chinese holiday or weekend."""
    try:
        year = int(date_str[:4])
        month = int(date_str[4:6])
        day = int(date_str[6:8])
        dt = datetime.date(year, month, day)
        if date_str in CHINESE_HOLIDAYS_2024:
            return 1.0
        if dt.weekday() >= 5:  # Saturday=5, Sunday=6
            return 1.0
        return 0.0
    except (ValueError, OverflowError):
        return 0.0


# ============================================================================
# Time utilities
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


# ============================================================================
# Vocabulary builders
# ============================================================================
def build_global_vocabs_v2(params, weather, filled_groups):
    """
    Build global vocabularies from all training data.

    Returns: (cell_vocab, weather_vocab, scene_vocab)
      - cell_vocab: cell_name -> int (0 reserved for UNKNOWN)
      - weather_vocab: weather_type -> int (0 reserved for UNKNOWN)
      - scene_vocab: scene_type -> int (0 reserved for UNKNOWN)
    """
    # Weather vocab
    weather_types = set()
    for date_key, wdata in weather.items():
        wt = wdata.get('weather_type', '')
        if wt and wt != '':
            weather_types.add(wt)
    weather_types = sorted(weather_types)
    weather_vocab = {'__UNKNOWN__': 0}
    for i, wt in enumerate(weather_types):
        weather_vocab[wt] = i + 1

    # Scene vocab
    scenes = set()
    for cell_name, pdata in params.items():
        sc = pdata.get('scene', '')
        if sc and sc != '':
            scenes.add(sc)
    scenes = sorted(scenes)
    scene_vocab = {'__UNKNOWN__': 0}
    for i, sc in enumerate(scenes):
        scene_vocab[sc] = i + 1

    # Cell vocab
    cells = sorted(filled_groups.keys())
    cell_vocab = {'__UNKNOWN__': 0}
    for i, c in enumerate(cells):
        cell_vocab[c] = i + 1

    return cell_vocab, weather_vocab, scene_vocab


# ============================================================================
# Feature builders — each returns component arrays
# ============================================================================
def build_lag_features(kpi_history):
    """Standard lag features: 6 lags × 4 KPIs = 24 dims [24, 24].

    kpi_history: [336, 4] float64
    Returns: [24, 24] float64
    """
    lags = [1, 2, 3, 24, 48, 168]
    H = 24
    feats = np.zeros((H, len(lags) * 4), dtype=np.float64)
    for h in range(H):
        for li, L in enumerate(lags):
            src_idx = 336 - L + h
            if 0 <= src_idx < 336:
                val = kpi_history[src_idx, :]
            else:
                val = kpi_history[-1, :]
            feats[h, li * 4:(li + 1) * 4] = val
    return feats


def build_differential_lag_features(kpi_history):
    """Differential lag features: short-term and daily momentum [24, 8].

    kpi_history: [336, 4] float64
    Returns: [24, 8] = (lag1-lag2)×4 + (lag24-lag48)×4
    """
    H = 24
    feats = np.zeros((H, 8), dtype=np.float64)
    for h in range(H):
        # t-1 value
        idx1 = 336 - 1 + h
        v1 = kpi_history[idx1] if 0 <= idx1 < 336 else kpi_history[-1]
        # t-2 value
        idx2 = 336 - 2 + h
        v2 = kpi_history[idx2] if 0 <= idx2 < 336 else kpi_history[-1]
        # t-24 value
        idx24 = 336 - 24 + h
        v24 = kpi_history[idx24] if 0 <= idx24 < 336 else kpi_history[-1]
        # t-48 value
        idx48 = 336 - 48 + h
        v48 = kpi_history[idx48] if 0 <= idx48 < 336 else kpi_history[-1]

        feats[h, 0:4] = v1 - v2        # hour-over-hour change
        feats[h, 4:8] = v24 - v48      # day-over-day change (same hour)
    return feats


def build_agg_features(kpi_history):
    """Aggregation features [16]: 24h_mean(4)+12h_mean(4)+day_night_ratio(4)+trend(4).

    kpi_history: [336, 4] float64
    Returns: [16] float64
    """
    n = kpi_history.shape[0]
    # 24h mean
    mean_24h = kpi_history[-24:, :].mean(axis=0)  # [4]
    # 12h mean
    mean_12h_val = kpi_history[-12:, :].mean(axis=0)  # [4]

    # Day/night ratio over last 7 days
    ndays = min(7, n // 24)
    day_means = []
    night_means = []
    for d in range(ndays):
        start = n - 24 * (d + 1)
        end = n - 24 * d
        day_chunk = kpi_history[start:end, :]
        day_hours = day_chunk[8:20, :]     # 8-19
        night_hours_1 = day_chunk[0:8, :]   # 0-7
        night_hours_2 = day_chunk[20:24, :] # 20-23
        night_hours = np.concatenate([night_hours_1, night_hours_2], axis=0)
        day_means.append(day_hours.mean(axis=0) if len(day_hours) > 0 else np.zeros(4))
        night_means.append(night_hours.mean(axis=0) if len(night_hours) > 0 else np.zeros(4))

    if day_means:
        avg_day = np.mean(day_means, axis=0)
        avg_night = np.mean(night_means, axis=0) + 1e-8
        day_night_ratio = avg_day / avg_night
    else:
        day_night_ratio = np.ones(4)

    # 3-day trend slope (last 72h per KPI)
    lookback = min(72, n)
    x_vals = np.arange(lookback, dtype=np.float64)
    y_vals = kpi_history[-lookback:, :]
    sum_x = x_vals.sum()
    sum_y = y_vals.sum(axis=0)
    sum_xy = (x_vals[:, None] * y_vals).sum(axis=0)
    sum_x2 = (x_vals ** 2).sum()
    denom = lookback * sum_x2 - sum_x ** 2
    trend_slope = np.zeros(4, dtype=np.float64)
    mask = np.abs(denom) > 1e-10
    if mask:
        trend_slope = (lookback * sum_xy - sum_x * sum_y) / denom
    # Safety: clip extreme slopes
    trend_slope = np.clip(trend_slope, -1e4, 1e4)
    trend_slope = np.nan_to_num(trend_slope, nan=0.0, posinf=0.0, neginf=0.0)

    return np.concatenate([mean_24h, mean_12h_val, day_night_ratio, trend_slope])


def encode_time_features_v2(start_hour_abs, total_len=360):
    """Time features for a span of hours — continuous + index arrays.

    start_hour_abs: int, absolute hour of first timestep
    total_len: int, number of hours to produce (default 360 = 336 input + 24 pred)

    Returns: (time_cont [total_len, 6], hour_indices [total_len], dow_indices [total_len])
      time_cont columns: sin(hour), cos(hour), sin(weekday), cos(weekday), is_workday, is_holiday_or_weekend
    """
    time_cont = np.zeros((total_len, 6), dtype=np.float64)
    hour_indices = np.zeros(total_len, dtype=np.int64)
    dow_indices = np.zeros(total_len, dtype=np.int64)

    for i in range(total_len):
        abs_h = start_hour_abs + i
        hour_of_day = abs_h % 24
        day_of_week = (abs_h // 24) % 7  # 0=Mon, ..., 6=Sun

        # Continuous time features
        time_cont[i, 0] = np.sin(2 * np.pi * hour_of_day / 24)
        time_cont[i, 1] = np.cos(2 * np.pi * hour_of_day / 24)
        time_cont[i, 2] = np.sin(2 * np.pi * day_of_week / 7)
        time_cont[i, 3] = np.cos(2 * np.pi * day_of_week / 7)
        time_cont[i, 4] = 1.0 if day_of_week < 5 else 0.0  # is_workday

        # is_holiday_or_weekend (requires date string; compute via date reconstruction)
        epoch = datetime.datetime(2024, 1, 1, 0)
        dt = epoch + datetime.timedelta(hours=abs_h)
        date_str = f'{dt.year:04d}{dt.month:02d}{dt.day:02d}'
        time_cont[i, 5] = is_holiday_or_weekend(date_str)

        # Categorical indices for embedding
        hour_indices[i] = hour_of_day      # 0..23
        dow_indices[i] = day_of_week       # 0..6

    return time_cont, hour_indices, dow_indices


def encode_weather_features_v2(weather, weather_vocab, date_str):
    """Weather features — continuous numerics + weather_type index.

    Returns: (weather_cont [24, 9], weather_idx [24] int array)
      weather_cont: temp_max, temp_min, temp_avg, humidity_rel, humidity_abs,
                    precipitation, wind_speed, wind_max, is_rain
    """
    wdata = weather.get(date_str, None)

    def safe_f(v):
        """Return float, replacing NaN and None with 0.0."""
        if v is None:
            return 0.0
        try:
            fv = float(v)
            return 0.0 if np.isnan(fv) else fv
        except (ValueError, TypeError):
            return 0.0

    if wdata is not None:
        weather_type_str = wdata.get('weather_type', '')
        w_idx = weather_vocab.get(weather_type_str, 0)
        cont_arr = np.array([
            safe_f(wdata.get('temp_max')),
            safe_f(wdata.get('temp_min')),
            safe_f(wdata.get('temp_avg')),
            safe_f(wdata.get('humidity_rel')),
            safe_f(wdata.get('humidity_abs')),
            safe_f(wdata.get('precipitation')),
            safe_f(wdata.get('wind_speed')),
            safe_f(wdata.get('wind_max')),
            1.0 if safe_f(wdata.get('precipitation')) > 0 else 0.0,
        ], dtype=np.float64)
    else:
        w_idx = 0  # __UNKNOWN__
        cont_arr = np.zeros(9, dtype=np.float64)

    # Tile to 24 hours
    weather_cont = np.tile(cont_arr, (24, 1))     # [24, 9]
    weather_idx_arr = np.full(24, w_idx, dtype=np.int64)

    return weather_cont, weather_idx_arr


def encode_static_features_v2(params, scene_vocab, cell_vocab, cell):
    """Static (per-cell) features — continuous + scene index.

    Returns: (static_cont [4], scene_idx int, cell_idx int)
      static_cont: az_sin, az_cos, x, y
    """
    pdata = params.get(cell, None)
    if pdata is not None:
        az = float(pdata.get('azimuth', 0) or 0)
        az_rad = np.radians(az)
        static_cont = np.array([
            np.sin(az_rad),
            np.cos(az_rad),
            float(pdata.get('x', 0) or 0),
            float(pdata.get('y', 0) or 0),
        ], dtype=np.float64)
        scene_str = pdata.get('scene', '')
        scene_idx = scene_vocab.get(scene_str, 0)
    else:
        static_cont = np.zeros(4, dtype=np.float64)
        scene_idx = 0

    cell_idx = cell_vocab.get(cell, 0)

    return static_cont, scene_idx, cell_idx


def build_cross_features_v2(time_cont_24h, is_rain_24h):
    """Cross features [24, 4]: hour_sin*is_rain, hour_cos*is_rain,
       is_workday*hour_sin, is_workday*hour_cos.

    time_cont_24h: [24, 6] (from encode_time_features_v2)
    is_rain_24h: [24] array (column 8 of weather_cont)
    Returns: [24, 4]
    """
    sin_h = time_cont_24h[:, 0]
    cos_h = time_cont_24h[:, 1]
    is_workday = time_cont_24h[:, 4]

    cross = np.zeros((24, 4), dtype=np.float64)
    cross[:, 0] = sin_h * is_rain_24h
    cross[:, 1] = cos_h * is_rain_24h
    cross[:, 2] = is_workday * sin_h
    cross[:, 3] = is_workday * cos_h
    return cross


# ============================================================================
# Main feature builder — structured output for PyTorch
# ============================================================================
def build_features_for_sample_v2(
        kpi_history,       # [336, 4] float64
        cell,              # str, cell name
        params,            # dict, cell->parameter
        weather,           # dict, date->weather
        cell_vocab,        # dict, cell->int
        weather_vocab,     # dict, weather_type->int
        scene_vocab,       # dict, scene->int
        start_hour_abs,    # int, absolute hour of first input timestep
        weather_date_str,  # str, 'YYYYMMDD' of first prediction day
):
    """Build structured features for one sample.

    Returns: (cont_24h [24, 71], cat_dict, Y_raw [96])
      cont_24h: continuous features, 71 dims:
                 lag(24) + diff_lag(8) + agg(16) + time_cont(6)
                 + weather_cont(9) + static_cont(4) + cross(4) = 71
      cat_dict: {cell_idx, scene_idx, weather_idx, hour_idx[24], dow_idx[24]}
    """
    # 1. Lag features [24, 24]
    lag_feat = build_lag_features(kpi_history)

    # 2. Differential lag features [24, 8]
    diff_lag_feat = build_differential_lag_features(kpi_history)

    # 3. Aggregation features [16] → tiled to [24, 16]
    agg_feat = build_agg_features(kpi_history)
    agg_tiled = np.tile(agg_feat, (24, 1))

    # 4. Time features (all 360 hours, slice prediction hours [336:360])
    time_cont_all, hour_idx_all, dow_idx_all = \
        encode_time_features_v2(start_hour_abs, total_len=360)
    time_cont_24h = time_cont_all[336:360, :]    # [24, 6]
    hour_idx_24h = hour_idx_all[336:360]          # [24]
    dow_idx_24h = dow_idx_all[336:360]             # [24]

    # 5. Weather features [24, 9] + weather_idx [24]
    weather_cont_24h, weather_idx_24h = \
        encode_weather_features_v2(weather, weather_vocab, weather_date_str)

    # 6. Static features
    static_cont, scene_idx, cell_idx = \
        encode_static_features_v2(params, scene_vocab, cell_vocab, cell)
    static_tiled = np.tile(static_cont, (24, 1))  # [24, 4]

    # 7. Cross features [24, 4]
    is_rain_24h = weather_cont_24h[:, 8]
    cross_feat = build_cross_features_v2(time_cont_24h, is_rain_24h)

    # 8. Assemble continuous [24, 71]
    cont_24h = np.concatenate([
        lag_feat,          # 24
        diff_lag_feat,     # 8
        agg_tiled,         # 16
        time_cont_24h,     # 6
        weather_cont_24h,  # 9
        static_tiled,      # 4
        cross_feat,        # 4
    ], axis=1)  # → [24, 71]

    # 9. Categorical indices
    cat_dict = {
        'cell_idx': int(cell_idx),
        'scene_idx': int(scene_idx),
        'weather_idx': int(weather_idx_24h[0]),  # same for all 24h
        'hour_idx': hour_idx_24h,                 # [24] int64
        'dow_idx': dow_idx_24h,                   # [24] int64
    }

    return cont_24h, cat_dict


# ============================================================================
# Standardizer (same logic as v1)
# ============================================================================
class StandardScaler:
    """Z-score standardization with save/load for inference."""

    def __init__(self, eps=1e-8):
        self.mu = None
        self.sigma = None
        self.eps = eps

    def fit(self, X):
        """X: [N, D] float64."""
        self.mu = np.mean(X, axis=0, keepdims=True).astype(np.float64)
        self.sigma = np.std(X, axis=0, keepdims=True).astype(np.float64)
        self.sigma[self.sigma < self.eps] = 1.0

    def transform(self, X):
        """X: [N, D] → [N, D]."""
        return (X - self.mu) / self.sigma

    def inverse_transform(self, X_scaled):
        """X_scaled: [N, D] → [N, D]."""
        return X_scaled * self.sigma + self.mu

    def save(self, mu_path, sigma_path):
        np.save(mu_path, self.mu)
        np.save(sigma_path, self.sigma)

    @staticmethod
    def load(mu_path, sigma_path):
        scaler = StandardScaler()
        scaler.mu = np.load(mu_path)
        scaler.sigma = np.load(sigma_path)
        return scaler
