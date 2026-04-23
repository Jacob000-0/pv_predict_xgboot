# -*- coding: utf-8 -*-
"""
train.py
模型构建与训练：XGBoost 回归 + 早停 + 实验日志
"""

import os
import time
import pickle
import numpy as np
from xgboost import XGBRegressor
from src.utils import evaluate, save_experiment_log


def build_model(params: dict = None) -> XGBRegressor:
    """
    构建 XGBoost 回归模型
    参数说明：
      n_estimators  : 树的数量（早停会提前终止）
      max_depth     : 树的最大深度（越大越容易过拟合）
      learning_rate : 学习率（越小越稳定，但需要更多树）
      subsample     : 每棵树随机采样的样本比例
      colsample_bytree: 每棵树随机采样的特征比例
    """
    default_params = {
        "n_estimators":     500, #500,
        "max_depth":        6, # 6,
        "learning_rate":    0.05,
        "subsample":        0.8,
        "colsample_bytree": 0.8,
        "min_child_weight": 3,
        "reg_alpha":        0.1,
        "reg_lambda":       1.0,
        "random_state":     42,
        "n_jobs":           -1,
        "verbosity":        0,
    }
    if params:
        default_params.update(params)

    model = XGBRegressor(**default_params)
    print(f"[模型构建] 参数: n_estimators={default_params['n_estimators']}, "
          f"max_depth={default_params['max_depth']}, "
          f"learning_rate={default_params['learning_rate']}")
    return model


def train_model(model: XGBRegressor,
                X_train, y_train,
                X_val,   y_val,
                model_dir: str = "outputs/model",
                log_dir:   str = "outputs/logs"):
    """
    训练模型，使用验证集早停，保存模型文件和实验日志
    返回: (model, log_dict)
    """
    os.makedirs(model_dir, exist_ok=True)

    print("\n" + "=" * 50)
    print("[训练开始]")
    print(f"  训练集: {X_train.shape[0]} 条  特征数: {X_train.shape[1]}")
    print(f"  验证集: {X_val.shape[0]} 条")
    print("=" * 50)

    start_time = time.time()
 
    # 早停：验证集 RMSE 连续 50 轮不下降则停止，防止过拟合
    model.set_params(early_stopping_rounds=50, eval_metric="rmse")
    model.fit(
        X_train, y_train,
        eval_set=[(X_train, y_train), (X_val, y_val)],
        verbose=100,
    )

    elapsed = time.time() - start_time
    best_iter = model.best_iteration if model.best_iteration else model.n_estimators
    print(f"\n[训练完成] 耗时: {elapsed:.2f} 秒  最优轮数: {best_iter}")

    # 验证集评估
    val_pred    = np.clip(model.predict(X_val), 0, None)
    val_metrics = evaluate(y_val.values, val_pred, dataset_name="验证集")

    # 保存模型
    model_path = os.path.join(model_dir, "xgb_pv_model.pkl")
    with open(model_path, "wb") as f:
        pickle.dump(model, f)
    print(f"[模型保存] 已保存至: {model_path}")

    # 实验日志（JSON）
    log = {
        "训练时间(秒)":  round(elapsed, 2),
        "训练集大小":    int(len(X_train)),
        "验证集大小":    int(len(X_val)),
        "最优轮数":      best_iter,
        "模型参数":      {k: v for k, v in model.get_params().items()
                         if v is not None and k in [
                             "n_estimators", "max_depth", "learning_rate",
                             "subsample", "colsample_bytree", "min_child_weight",
                             "reg_alpha", "reg_lambda"]},
        "验证集指标":    {k: round(float(v), 4) for k, v in val_metrics.items()
                         if k != "dataset"},
        "特征列表":      list(X_train.columns),
    }
    save_experiment_log(log, log_dir=log_dir)

    return model, log


def load_model(model_path: str = "outputs/model/xgb_pv_model.pkl") -> XGBRegressor:
    """加载已保存的模型"""
    with open(model_path, "rb") as f:
        model = pickle.load(f)
    print(f"[模型加载] 已从 {model_path} 加载")
    return model
