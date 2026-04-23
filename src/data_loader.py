# -*- coding: utf-8 -*-
"""
data_loader.py
负责数据读取、时间解析、缺失值处理
"""

import pandas as pd


def load_data(csv_path: str) -> pd.DataFrame:
    """
    读取 CSV，自动识别时间列，按时间排序，处理缺失值
    返回以 datetime 为索引的 DataFrame
    """
    print(f"[数据加载] 正在读取: {csv_path}")
    df = pd.read_csv(csv_path)

    # ---- 1. 自动识别时间列 ----
    time_col = None
    for candidate in ["valid_time", "datetime", "time", "timestamp"]:
        if candidate in df.columns:
            time_col = candidate
            break
    if time_col is None:
        raise ValueError("未找到时间列，请确认CSV中包含 valid_time / datetime / time / timestamp 之一")

    df[time_col] = pd.to_datetime(df[time_col])  # 解析为时间类型
    df = df.rename(columns={time_col: "datetime"})  # 统一列名
    df = df.set_index("datetime").sort_index()       # 设为索引并排序

    print(f"[数据加载] 时间范围: {df.index.min()} ~ {df.index.max()}")
    print(f"[数据加载] 总行数: {len(df)}，列数: {len(df.columns)}")

    # ---- 2. 检查缺失值 ----
    missing = df.isnull().sum()
    missing = missing[missing > 0]
    if len(missing) > 0:
        print(f"[缺失值] 发现缺失列:\n{missing}")
        df = df.interpolate(method="time").ffill().bfill()
        print("[缺失值] 已用线性插值+前后填充处理完毕")
    else:
        print("[缺失值] 无缺失值，数据完整")

    # ---- 3. 确认目标列存在 ----
    if "pv_power" not in df.columns:
        raise ValueError("未找到目标列 'pv_power'，请检查CSV列名")

    return df
