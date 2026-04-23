# -*- coding: utf-8 -*-
"""
utils.py
工具函数：评估指标计算、日志保存、结果可视化
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


def evaluate(y_true, y_pred, dataset_name: str = "测试集") -> dict:
    """
    计算并打印 RMSE、MAE、R²
    返回指标字典
    """
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae  = mean_absolute_error(y_true, y_pred)
    r2   = r2_score(y_true, y_pred)

    print(f"\n[评估指标 - {dataset_name}]")
    print(f"  RMSE : {rmse:.4f}")
    print(f"  MAE  : {mae:.4f}")
    print(f"  R²   : {r2:.4f}")

    return {"dataset": dataset_name, "RMSE": rmse, "MAE": mae, "R2": r2}


def save_experiment_log(log_dict: dict, log_dir: str = "outputs/logs"):
    """
    将实验记录（参数、指标、时间）保存为 JSON 文件
    文件名包含时间戳，方便多次实验对比
    """
    os.makedirs(log_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(log_dir, f"experiment_{ts}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(log_dict, f, ensure_ascii=False, indent=2)
    print(f"[日志] 实验记录已保存: {path}")
    return path


def plot_predictions(y_true, y_pred, time_index,
                     title: str = "光伏发电量预测结果",
                     save_path: str = None,
                     metrics: dict = None):
    """
    绘制真实值 vs 预测值曲线，图内右上角显示评估指标文本框
    - 横轴：时间
    - 纵轴：发电量（kW）
    - 图标题包含预测日期范围
    - metrics: 可选，传入 {"RMSE": ..., "MAE": ..., "R2": ...} 显示在图上
    """
    if metrics is None:
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        mae  = mean_absolute_error(y_true, y_pred)
        r2   = r2_score(y_true, y_pred)
        metrics = {"RMSE": rmse, "MAE": mae, "R2": r2}

    fig, ax = plt.subplots(figsize=(14, 5))

    ax.plot(time_index, y_true, label="真实值", color="#2196F3", linewidth=1.5)
    ax.plot(time_index, y_pred, label="预测值", color="#F44336",
            linewidth=1.5, linestyle="--", alpha=0.85)

    # ---- 图内右上角显示评估指标文本框 ----
    metric_text = (
        f"R²   = {metrics['R2']:.4f}\n"
        f"RMSE = {metrics['RMSE']:.2f} kW\n"
        f"MAE  = {metrics['MAE']:.2f} kW"
    )
    ax.text(
        0.99, 0.97, metric_text,
        transform=ax.transAxes,
        fontsize=11,
        verticalalignment="top",
        horizontalalignment="right",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="lightyellow",
                  edgecolor="#AAAAAA", alpha=0.9),
        fontfamily="monospace",
    )

    # 时间轴格式
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))
    fig.autofmt_xdate(rotation=30)

    ax.set_xlabel("时间", fontsize=12)
    ax.set_ylabel("发电功率 (kW)", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.legend(fontsize=11, loc="upper left")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        # 兼容 Windows 路径，确保目录存在
        save_dir = os.path.dirname(os.path.abspath(save_path))
        os.makedirs(save_dir, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[可视化] 图表已保存: {os.path.abspath(save_path)}")

    plt.close()  # 直接关闭，Agg 后端无需 show()


def plot_feature_importance(model, feature_names: list, save_path: str = None):
    """
    绘制 XGBoost 特征重要性条形图
    """
    importance = model.feature_importances_
    idx = np.argsort(importance)[::-1]
    sorted_names = [feature_names[i] for i in idx]
    sorted_vals  = importance[idx]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(sorted_names[::-1], sorted_vals[::-1], color="#4CAF50", alpha=0.8)
    ax.set_xlabel("特征重要性 (gain)", fontsize=12)
    ax.set_title("XGBoost 特征重要性", fontsize=14, fontweight="bold")
    ax.grid(True, axis="x", alpha=0.3)
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150)
        print(f"[可视化] 特征重要性图已保存: {save_path}")

    plt.show()
    plt.close()
