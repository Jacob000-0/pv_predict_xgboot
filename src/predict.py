# -*- coding: utf-8 -*-
"""
predict.py
负责模型预测：对测试集预测、预测未来一整天（24小时）发电量
"""

import pandas as pd
import numpy as np
from src.utils import evaluate, plot_predictions


def predict_testset(model, X_test, y_test,
                    plot_dir: str = "outputs/plots"):
    """
    在测试集上做预测，计算评估指标，绘制结果图
    返回预测值数组和指标字典
    """
    print("\n" + "=" * 50)
    print("[测试集预测]")

    y_pred = model.predict(X_test)
    # 发电量不能为负，裁剪到0以上
    y_pred = np.clip(y_pred, 0, None)

    # 计算评估指标
    metrics = evaluate(y_test.values, y_pred, dataset_name="测试集")

    # 构造图标题（包含预测时间范围）
    t_start = X_test.index.min().strftime("%Y-%m-%d %H:%M")
    t_end   = X_test.index.max().strftime("%Y-%m-%d %H:%M")
    title   = f"测试集预测结果\n{t_start} ~ {t_end}"

    save_path = f"{plot_dir}/test_prediction.png"
    plot_predictions(
        y_true=y_test.values,
        y_pred=y_pred,
        time_index=X_test.index,
        title=title,
        save_path=save_path,
        metrics=metrics,
    )

    return y_pred, metrics


def predict_one_day(model, df_full: pd.DataFrame,
                    predict_date: str = None,
                    plot_dir: str = "outputs/plots"):
    """
    预测指定日期（默认取数据集最后一天）的24小时发电量

    参数:
        model       : 已训练的XGBoost模型
        df_full     : 完整特征工程后的DataFrame（含所有特征列）
        predict_date: 预测日期字符串，如 '2025-10-01'，None则取最后一天
        plot_dir    : 图表保存目录

    返回:
        result_df: 包含 datetime、真实值、预测值 的DataFrame
    """
    # ---- 确定预测日期 ----
    if predict_date is None:
        last_date = df_full.index.normalize().unique()[-1]
        predict_date = last_date.strftime("%Y-%m-%d")

    print(f"\n[单日预测] 目标日期: {predict_date}")

    # ---- 筛选该天数据 ----
    day_df = df_full[df_full.index.date == pd.Timestamp(predict_date).date()]

    if len(day_df) == 0:
        raise ValueError(f"数据集中不存在日期 {predict_date}，请检查输入")

    # ---- 分离特征（去掉目标列） ----
    drop_cols = ["pv_power"]
    for c in ["latitude", "longitude"]:
        if c in day_df.columns:
            drop_cols.append(c)
    X_day = day_df.drop(columns=drop_cols)
    y_day = day_df["pv_power"]

    # ---- 预测 ----
    y_pred = model.predict(X_day)
    y_pred = np.clip(y_pred, 0, None)   # 发电量不能为负
  
    # ---- 打印预测时间范围 ----
    t_start = X_day.index.min().strftime("%Y-%m-%d %H:%M")
    t_end   = X_day.index.max().strftime("%Y-%m-%d %H:%M")
    print(f"[单日预测] 预测时间范围: {t_start} ~ {t_end}")
    print(f"[单日预测] 预测小时数: {len(y_pred)}")

    # ---- 打印逐小时结果 ----
    print(f"\n{'时间':<22} {'真实值(kW)':>12} {'预测值(kW)':>12}")
    print("-" * 48)
    for ts, real, pred in zip(X_day.index, y_day.values, y_pred):
        print(f"{str(ts):<22} {real:>12.4f} {pred:>12.4f}")

    # ---- 计算单日指标 ----
    day_metrics = evaluate(y_day.values, y_pred, dataset_name="单日预测")

    # ---- 可视化 ----
    title = f"单日光伏发电量预测\n{t_start} ~ {t_end}"
    save_path = f"{plot_dir}/oneday_{predict_date}.png"
    plot_predictions(
        y_true=y_day.values,
        y_pred=y_pred,
        time_index=X_day.index,
        title=title,
        save_path=save_path,
        metrics=day_metrics,
    )

    # ---- 返回结果DataFrame ----
    result_df = pd.DataFrame({
        "datetime":  X_day.index,
        "真实值_kW": y_day.values,
        "预测值_kW": y_pred,
        "误差_kW":   y_day.values - y_pred,
    })
    return result_df
