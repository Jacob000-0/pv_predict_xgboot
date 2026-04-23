# -*- coding: utf-8 -*-
"""
feature_engineering.py
特征工程：时间特征、太阳高度角、滞后特征、滚动统计、数据集划分
"""

import numpy as np
import pandas as pd


def build_features(df: pd.DataFrame, lag_hours: list = [1, 2, 24]) -> pd.DataFrame:
    """
    在原始 DataFrame 上构造所有输入特征
    返回带有新特征的 DataFrame（已删除因滞后产生的NaN行）
    """
    df = df.copy()

    # ---- 1. 基础时间特征 ----
    df["hour"]       = df.index.hour
    df["month"]      = df.index.month
    df["dayofweek"]  = df.index.dayofweek
    df["is_daytime"] = ((df["hour"] >= 6) & (df["hour"] <= 19)).astype(int)  # 是否白天

    # 周期编码（比原始整数更适合树模型捕捉周期性）
    df["hour_sin"]  = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"]  = np.cos(2 * np.pi * df["hour"] / 24)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)

    # ---- 2. 太阳高度角（物理特征，对光伏预测最重要） ----
    lat = df["latitude"].iloc[0] if "latitude" in df.columns else 32.0
    lat_r       = np.radians(lat)
    day_of_year = (df["month"] - 1) * 30.4 + 15
    dec         = np.radians(23.45 * np.sin(np.radians(360 / 365 * (day_of_year - 81))))
    hour_angle  = np.radians((df["hour"] - 12) * 15)
    solar_sin   = (np.sin(lat_r) * np.sin(dec)
                   + np.cos(lat_r) * np.cos(dec) * np.cos(hour_angle))
    df["solar_sin"] = solar_sin.clip(0, None)  # 负值（夜间）裁剪为0

    # ---- 3. GHI 相关特征 ----
    if "ghi" in df.columns:
        df["ghi_lag_1h"]     = df["ghi"].shift(1)               # 前1小时辐射
        df["ghi_roll3_mean"] = df["ghi"].shift(1).rolling(3).mean()  # 3小时辐射均值
        df["ghi_roll6_max"]  = df["ghi"].shift(1).rolling(6).max()   # 6小时辐射最大值
        df["ghi_x_solar"]    = df["ghi"] * df["solar_sin"]      # 辐射×高度角交叉特征

    # ---- 4. 发电量滞后特征（历史功率） ----
    for lag in lag_hours:
        df[f"pv_lag_{lag}h"] = df["pv_power"].shift(lag)
    # ---- 5. 发电量滚动统计（近期趋势） ----

    df["pv_roll3_mean"] = df["pv_power"].shift(1).rolling(3).mean()
    df["pv_roll6_mean"] = df["pv_power"].shift(1).rolling(6).mean()
    df["pv_roll3_std"]  = df["pv_power"].shift(1).rolling(3).std()

    # ---- 删除因滞后/滚动产生的 NaN 行 ----
    before = len(df)
    df = df.dropna()
    print(f"[特征工程] 构造完成，删除 {before - len(df)} 行NaN，剩余 {len(df)} 行")

    return df


def split_features_target(df: pd.DataFrame, target_col: str = "pv_power"):
    """
    分离输入特征 X 和目标 y
    去掉目标列本身，保留所有其他列作为特征
    """
    # 去掉经纬度（常数列，对模型无帮助）
    drop_cols = [target_col]
    for c in ["latitude", "longitude"]:
        if c in df.columns:
            drop_cols.append(c)

    X = df.drop(columns=drop_cols)
    y = df[target_col]

    print(f"[特征/目标] X shape: {X.shape}，y shape: {y.shape}")
    return X, y


def train_val_test_split(X: pd.DataFrame, y: pd.Series,
                         train_ratio: float = 0.70,
                         val_ratio:   float = 0.15):
    """
    按时间顺序划分（不随机打乱，防止数据泄露）：
    - 训练集：前 70%
    - 验证集：中间 15%
    - 测试集：最后 15%
    """
    n = len(X)
    train_end = int(n * train_ratio)
    val_end   = int(n * (train_ratio + val_ratio))

    X_train, y_train = X.iloc[:train_end],        y.iloc[:train_end]
    X_val,   y_val   = X.iloc[train_end:val_end],  y.iloc[train_end:val_end]
    X_test,  y_test  = X.iloc[val_end:],           y.iloc[val_end:]

    def fmt(idx):
        return f"{idx.min().strftime('%Y-%m-%d %H:%M')} ~ {idx.max().strftime('%Y-%m-%d %H:%M')}"

    print(f"\n[数据划分] 训练集: {len(X_train)} 条  {fmt(X_train.index)}")
    print(f"[数据划分] 验证集: {len(X_val)}   条  {fmt(X_val.index)}")
    print(f"[数据划分] 测试集: {len(X_test)}  条  {fmt(X_test.index)}")

    return X_train, y_train, X_val, y_val, X_test, y_test
