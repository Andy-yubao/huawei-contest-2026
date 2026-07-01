"""特征工程：时间特征、滞后特征、聚合特征、天气特征、静态特征、交叉特征"""

import datetime

import numpy as np


def build_global_vocabs(params, weather):
    """
    Build fixed vocabularies from training data.
    params: dict from load_parameter() — {cell: {azimuth, scene, x, y}}
    weather: dict from load_weather() — {date: {weather_type, ...}}
    Returns: (weather_vocab, scene_vocab) — both dict {type: index}
    """
    weather_types = set()
    for w in weather.values():
        weather_types.add(w['weather_type'])
    weather_types.add('__UNKNOWN__')
    weather_vocab = {t: i for i, t in enumerate(sorted(weather_types))}

    scenes = set()
    for p in params.values():
        scenes.add(p['scene'])
    scenes.add('__UNKNOWN__')
    scene_vocab = {s: i for i, s in enumerate(sorted(scenes))}

    return weather_vocab, scene_vocab


def build_lag_features(kpi_history):
    """
    Build lag features for each of the 24 prediction hours.
    kpi_history: [336, 4] float64 — historical KPI values
    Returns: [24, 24] float64 — for each prediction hour h, 6 lags × 4 KPIs

    Lags: t-1, t-2, t-3 (short-term), t-24, t-48 (daily), t-168 (weekly)
    For prediction hour h (0..23), lag L uses position (336 - L + h) from history.
    """
    lags = [1, 2, 3, 24, 48, 168]
    n_kpi = kpi_history.shape[1]  # 4
    output_len = 24

    features = np.zeros((output_len, n_kpi * len(lags)), dtype=np.float64)

    for h in range(output_len):
        for li, lag in enumerate(lags):
            src_idx = 336 - lag + h
            if 0 <= src_idx < 336:
                features[h, li * n_kpi:(li + 1) * n_kpi] = kpi_history[src_idx, :]
            else:
                # Boundary: use nearest available value
                features[h, li * n_kpi:(li + 1) * n_kpi] = kpi_history[-1, :]

    return features


def build_agg_features(kpi_history):
    """
    Build aggregation features from 336h history.
    kpi_history: [336, 4]
    Returns: [16] float64 — 24h_mean[4] + 12h_mean[4] + day/night_ratio[4] + trend_slope[4]

    Features:
    - 24h sliding mean (last 24h of input)
    - 12h sliding mean (last 12h of input)
    - Day/night ratio: mean(8-20h) / mean(20-8h), computed over last 7 days
    - 3-day linear trend slope (closed-form, no polyfit)
    """
    n_kpi = 4

    # 24h and 12h means
    mean_24h = np.mean(kpi_history[-24:, :], axis=0)   # [4]
    mean_12h = np.mean(kpi_history[-12:, :], axis=0)   # [4]

    # Day/night ratio: day = 8-20, night = 20-8
    day_mask = np.array([1 if (8 <= h < 20) else 0 for h in range(24)])
    night_mask = 1 - day_mask

    day_vals_per_day = []
    night_vals_per_day = []
    for d in range(min(7, 336 // 24)):
        start = 336 - (d + 1) * 24
        end = 336 - d * 24
        day_data = kpi_history[start:end, :][day_mask == 1]
        night_data = kpi_history[start:end, :][night_mask == 1]
        if len(day_data) > 0:
            day_vals_per_day.append(np.mean(day_data, axis=0))
        if len(night_data) > 0:
            night_vals_per_day.append(np.mean(night_data, axis=0))

    if day_vals_per_day and night_vals_per_day:
        day_mean = np.mean(np.array(day_vals_per_day), axis=0)
        night_mean = np.mean(np.array(night_vals_per_day), axis=0)
        ratio = day_mean / (night_mean + 1e-8)  # [4]
    else:
        ratio = np.ones(4)

    # 3-day trend slope: closed-form linear regression on last 72h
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
    return agg.astype(np.float64)


def encode_time_features(start_hour_abs, total_len=360):
    """
    Encode time features for input+output window.
    start_hour_abs: absolute hour index of first timestep (0-based from some epoch)
    total_len: 336 (input) + 24 (output) = 360

    Returns: [total_len, 5] float64
    Columns: sin(hour), cos(hour), sin(weekday), cos(weekday), is_workday
    """
    features = np.zeros((total_len, 5), dtype=np.float64)

    for i in range(total_len):
        abs_hour = start_hour_abs + i
        hour_of_day = abs_hour % 24
        day_of_week = (abs_hour // 24) % 7  # 0 = Monday if start aligned

        features[i, 0] = np.sin(2.0 * np.pi * hour_of_day / 24.0)
        features[i, 1] = np.cos(2.0 * np.pi * hour_of_day / 24.0)
        features[i, 2] = np.sin(2.0 * np.pi * day_of_week / 7.0)
        features[i, 3] = np.cos(2.0 * np.pi * day_of_week / 7.0)
        features[i, 4] = 1.0 if day_of_week < 5 else 0.0  # Mon-Fri = workday

    return features


def parse_time_to_absolute_hour(time_str):
    """
    Convert 'YYYY/M/D H:00' to hours since 2024/1/1 0:00.
    This provides a consistent absolute hour index.
    """
    # Handle the format: '2024/7/20 0:00'
    try:
        parts = time_str.strip().split(' ')
        date_part = parts[0]
        hour_part = parts[1]
        hour = int(hour_part.split(':')[0])

        date_parts = date_part.split('/')
        year, month, day = int(date_parts[0]), int(date_parts[1]), int(date_parts[2])

        dt = datetime.datetime(year, month, day, hour)
        epoch = datetime.datetime(2024, 1, 1, 0)
        delta = dt - epoch
        return int(delta.total_seconds() / 3600)
    except Exception:
        return 0


def encode_weather_features(weather, weather_vocab, date_str):
    """
    Expand daily weather to 24 hourly rows.
    weather: dict from load_weather() — {date: {...}}
    weather_vocab: dict {weather_type: index} from build_global_vocabs()
    date_str: 'YYYYMMDD' date to look up

    Returns: [24, n_weather_types + 9] float64
    Columns: one-hot(weather types) + [temp_max, temp_min, temp_avg,
            humidity_rel, humidity_abs, precipitation, wind_speed, wind_max, is_rain]
    """
    n_types = len(weather_vocab)

    if date_str in weather:
        w = weather[date_str]
    else:
        # Unknown date: use zeros/defaults
        result = np.zeros((24, n_types + 9), dtype=np.float64)
        result[:, weather_vocab.get('__UNKNOWN__', 0)] = 1.0
        return result

    # Weather type one-hot
    wt = w['weather_type']
    wt_idx = weather_vocab.get(wt, weather_vocab.get('__UNKNOWN__', 0))
    one_hot = np.zeros(n_types, dtype=np.float64)
    one_hot[wt_idx] = 1.0

    # Numeric weather features (handle NaN → 0)
    def safe_f(val):
        return 0.0 if np.isnan(val) else float(val)

    numeric = np.array([
        safe_f(w['temp_max']),
        safe_f(w['temp_min']),
        safe_f(w['temp_avg']),
        safe_f(w['humidity_rel']),
        safe_f(w['humidity_abs']),
        safe_f(w['precipitation']),
        safe_f(w['wind_speed']),
        safe_f(w['wind_max']),
        1.0 if (not np.isnan(w['precipitation']) and w['precipitation'] > 0) else 0.0
    ], dtype=np.float64)

    base = np.concatenate([one_hot, numeric])  # [n_types + 9]

    # Tile to 24 hours
    weather_24h = np.tile(base, (24, 1))  # [24, n_types + 9]
    return weather_24h


def encode_static_features(params, scene_vocab, cell):
    """
    Encode static cell parameters (same for all hours).
    params: dict from load_parameter()
    scene_vocab: dict {scene: index}
    cell: cell name string

    Returns: [n_scene_types + 4] float64
    Columns: one-hot(scene types) + [azimuth_sin, azimuth_cos, x, y]
    """
    n_scenes = len(scene_vocab)

    if cell in params:
        p = params[cell]
    else:
        # Unknown cell: zeros with __UNKNOWN__ scene
        result = np.zeros(n_scenes + 4, dtype=np.float64)
        result[scene_vocab.get('__UNKNOWN__', 0)] = 1.0
        return result

    # Scene one-hot
    scene = p['scene']
    scene_idx = scene_vocab.get(scene, scene_vocab.get('__UNKNOWN__', 0))
    scene_onehot = np.zeros(n_scenes, dtype=np.float64)
    scene_onehot[scene_idx] = 1.0

    # Azimuth: sin/cos encoding
    az_rad = np.radians(p['azimuth'])
    az_sin = np.sin(az_rad)
    az_cos = np.cos(az_rad)

    # Coordinates
    x, y = p['x'], p['y']

    static = np.concatenate([scene_onehot, [az_sin, az_cos, x, y]])
    return static.astype(np.float64)


def build_cross_features(time_24h, weather_24h, static_vec):
    """
    Build cross features for 24 output hours.
    time_24h: [24, 5] — time features (sin_h, cos_h, sin_wd, cos_wd, is_workday)
    weather_24h: [24, W] — weather features
    static_vec: [S] — static features

    Returns: [24, 4] float64
    Columns: hour_sin*is_rain, hour_cos*is_rain, is_workday*hour_sin, is_workday*hour_cos
    """
    hour_sin = time_24h[:, 0:1]    # [24, 1]
    hour_cos = time_24h[:, 1:2]    # [24, 1]
    is_workday = time_24h[:, 4:5]  # [24, 1]

    # is_rain is the last column of weather features
    is_rain = weather_24h[:, -1:]  # [24, 1]

    cross = np.hstack([
        hour_sin * is_rain,         # [24, 1]
        hour_cos * is_rain,         # [24, 1]
        is_workday * hour_sin,      # [24, 1]
        is_workday * hour_cos,      # [24, 1]
    ])
    return cross.astype(np.float64)


def build_features_for_sample(kpi_history, cell, params, weather,
                              weather_vocab, scene_vocab,
                              start_hour_abs, weather_date_str):
    """
    Build complete feature matrix for one sample's 24 prediction hours.

    Args:
        kpi_history: [336, 4] historical KPIs
        cell: cell name string
        params: dict from load_parameter()
        weather: dict from load_weather()
        weather_vocab, scene_vocab: from build_global_vocabs()
        start_hour_abs: absolute hour of first input timestep
        weather_date_str: 'YYYYMMDD' for the prediction day

    Returns: [24, total_D] float64 feature matrix
    """
    # Lag features [24, 24]
    lag_feat = build_lag_features(kpi_history)

    # Aggregation features [16] → tile to 24h
    agg_feat = build_agg_features(kpi_history)
    agg_tiled = np.tile(agg_feat, (24, 1))  # [24, 16]

    # Time features for prediction hours (positions 336..359)
    time_all = encode_time_features(start_hour_abs, total_len=360)
    time_24h = time_all[336:360, :]  # [24, 5]

    # Weather features
    weather_24h = encode_weather_features(weather, weather_vocab, weather_date_str)

    # Static features [S] → tile to 24h
    static_vec = encode_static_features(params, scene_vocab, cell)
    static_tiled = np.tile(static_vec, (24, 1))

    # Cross features [24, 4]
    cross_feat = build_cross_features(time_24h, weather_24h, static_vec)

    # Concatenate all features
    X = np.hstack([
        lag_feat,       # [24, 24]
        agg_tiled,      # [24, 16]
        time_24h,       # [24, 5]
        weather_24h,    # [24, W]
        static_tiled,   # [24, S]
        cross_feat,     # [24, 4]
    ])
    return X.astype(np.float64)


class StandardScaler:
    """Z-score standardization with save/load for inference."""

    def __init__(self, eps=1e-8):
        self.mu = None
        self.sigma = None
        self.eps = eps

    def fit(self, X):
        """
        Compute mean and std on training data.
        X: [N, D] float64
        """
        self.mu = np.mean(X, axis=0, keepdims=True).astype(np.float64)
        self.sigma = np.std(X, axis=0, keepdims=True).astype(np.float64)
        # Prevent division by zero
        self.sigma[self.sigma < self.eps] = 1.0

    def transform(self, X):
        """Apply Z-score: (X - mu) / sigma"""
        return (X - self.mu) / self.sigma

    def inverse_transform(self, X_scaled):
        """Reverse Z-score: X_scaled * sigma + mu"""
        return X_scaled * self.sigma + self.mu

    def save(self, mu_path, sigma_path):
        """Save mu and sigma to .npy files"""
        np.save(mu_path, self.mu)
        np.save(sigma_path, self.sigma)

    def load(self, mu_path, sigma_path):
        """Load mu and sigma from .npy files"""
        self.mu = np.load(mu_path)
        self.sigma = np.load(sigma_path)
