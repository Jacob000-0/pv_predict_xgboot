# -*- coding: utf-8 -*-
"""
main.py
XGBoost 光伏发电量预测项目 —— 主运行入口

流程：
  Step 1: 数据加载与清洗
  Step 2: 特征工程（时间特征 + 滞后特征 + 滚动统计）
  Step 3: 分离特征/目标 + 按时间划分数据集
  Step 4: 构建并训练 XGBoost 模型
  Step 5: 测试集预测与评估
  Step 6: 单日（24小时）预测与可视化
  Step 7: 特征重要性分析
"""

import os
import sys
import warnings
warnings.filterwarnings("ignore")

# 解决 Windows 控制台中文输出问题
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib
matplotlib.use("Agg")  # 非交互式后端，避免弹窗
matplotlib.rcParams["font.family"]        = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

from src.data_loader         import load_data
from src.feature_engineering import build_features, split_features_target, train_val_test_split
from src.train               import build_model, train_model
from src.predict             import predict_testset, predict_one_day
from src.utils               import plot_feature_importance

# ============================================================
# 配置区（按需修改）
# ============================================================
DATA_PATH    = "data/processed/final_ml_dataset.csv"
MODEL_DIR    = "outputs/model"
PLOT_DIR     = "outputs/plots"
LOG_DIR      = "outputs/logs"

PREDICT_DATE = None   # None = 自动取最后一天；或指定如 "2026-02-28"
LAG_HOURS    = [1, 2, 24]   # 滞后特征小时数

MODEL_PARAMS = {
    "n_estimators":     500,
    "max_depth":        6,
    "learning_rate":    0.05,
    "subsample":        0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 3,
    "reg_alpha":        0.1,
    "reg_lambda":       1.0,
}
# ============================================================


def main():
    print("\n" + "=" * 60)
    print("   XGBoost 光伏发电量预测项目（MVP版本）")
    print("=" * 60)

    # ----------------------------------------------------------
    # Step 1: 数据加载与清洗
    # ----------------------------------------------------------
    print("\n【Step 1】数据加载与清洗")
    df = load_data(DATA_PATH)

    # ----------------------------------------------------------
    # Step 2: 特征工程
    # ----------------------------------------------------------
    print("\n【Step 2】特征工程")
    df_feat = build_features(df, lag_hours=LAG_HOURS)

    # ----------------------------------------------------------
    # Step 3: 分离特征/目标 + 数据集划分
    # ----------------------------------------------------------
    print("\n【Step 3】数据集划分")
    X, y = split_features_target(df_feat, target_col="pv_power")
    X_train, y_train, X_val, y_val, X_test, y_test = train_val_test_split(X, y)

    # ----------------------------------------------------------
    # Step 4: 构建并训练模型
    # ----------------------------------------------------------
    print("\n【Step 4】模型训练")
    model = build_model(params=MODEL_PARAMS)
    model, log = train_model(
        model,
        X_train, y_train,
        X_val,   y_val,
        model_dir=MODEL_DIR,
        log_dir=LOG_DIR,
    )

    # ----------------------------------------------------------
    # Step 5: 测试集预测与评估
    # ----------------------------------------------------------
    print("\n【Step 5】测试集预测与评估")
    y_pred_test, test_metrics = predict_testset(
        model, X_test, y_test, plot_dir=PLOT_DIR
    )

    # ----------------------------------------------------------
    # Step 6: 单日（24小时）预测
    # ----------------------------------------------------------
    print("\n【Step 6】单日（24小时）预测")
    result_df = predict_one_day(
        model, df_feat,
        predict_date=PREDICT_DATE,
        plot_dir=PLOT_DIR,
    )

    # ----------------------------------------------------------
    # Step 7: 特征重要性
    # ----------------------------------------------------------
    print("\n【Step 7】特征重要性分析")
    plot_feature_importance(
        model,
        feature_names=list(X_train.columns),
        save_path=f"{PLOT_DIR}/feature_importance.png",
    )

    # ----------------------------------------------------------
    # 结果汇总
    # ----------------------------------------------------------
    print("\n" + "=" * 60)
    print("   实验完成！结果汇总")
    print("=" * 60)
    print(f"  测试集 RMSE : {test_metrics['RMSE']:.4f} kW")
    print(f"  测试集 MAE  : {test_metrics['MAE']:.4f} kW")
    print(f"  测试集 R²   : {test_metrics['R2']:.4f}")
    print(f"\n  模型文件  : {MODEL_DIR}/xgb_pv_model.pkl")
    print(f"  图表目录  : {PLOT_DIR}/")
    print(f"  日志目录  : {LOG_DIR}/")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    main()
