"""Quy trình học máy đầy đủ (end-to-end) cho bài toán dự đoán giá nhà Boston.

Bước 1   Đọc & kiểm tra chất lượng dữ liệu
Bước 2   Khám phá dữ liệu (EDA)
Bước 3   Làm sạch dữ liệu
Bước 4   Chia train/test (chia tầng theo giá)
Bước 5   Tiền xử lý & biến đổi đặc trưng (log1p, chuẩn hoá) – nằm trong Pipeline
Bước 6   Xây dựng mô hình: MLP (PyTorch), Linear Regression, Decision Tree, Random Forest
Bước 7   Tinh chỉnh siêu tham số (GridSearchCV, K-fold trên tập train)
Bước 8   Huấn luyện mô hình tốt nhất trên toàn bộ tập train
Bước 9   Đánh giá trên tập test (MSE, RMSE, MAE, MAPE, R²)
Bước 10  Kiểm định chéo & so sánh, chọn mô hình
Bước 11  Giải thích mô hình (permutation importance)
Bước 12  Lưu mô hình, kết quả, biểu đồ và báo cáo tóm tắt
"""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from src.data import build_preprocessor, clean_data, data_quality_report, load_raw_data, split_data
from src.evaluation import (
    METRIC_INFO,
    build_comparison_table,
    cross_validate_models,
    evaluate_on_test,
    markdown_table,
    permutation_importance_frame,
)
from src.models import MODEL_DISPLAY_NAMES
from src.training import make_cv, summarize_cv_results, train_all_models
from src.utils import ensure_dir, environment_info, get_logger, save_json, set_seed, timer
from src.visualization import (
    apply_style,
    plot_correlation_heatmap,
    plot_cv_distribution,
    plot_feature_distributions,
    plot_features_vs_target,
    plot_learning_curve,
    plot_metric_comparison,
    plot_permutation_importance,
    plot_predicted_vs_actual,
    plot_residuals,
    plot_standardized_boxplots,
    plot_target_correlations,
    plot_target_distribution,
    save_figure,
)

TOTAL_STEPS = 12


def _step(logger: logging.Logger, number: int, title: str) -> None:
    logger.info("")
    logger.info("[Bước %d/%d] %s", number, TOTAL_STEPS, title)


def run_eda(df: pd.DataFrame, target: str, figures_dir: Path, metrics_dir: Path) -> list[Path]:
    """Bước 2 – Sinh các biểu đồ EDA và bảng thống kê mô tả."""
    features = [c for c in df.columns if c != target]
    eda_dir = ensure_dir(figures_dir / "eda")
    df.describe().T.round(4).to_csv(metrics_dir / "descriptive_statistics.csv")
    df.corr()[target].drop(target).sort_values().round(4).to_csv(
        metrics_dir / "target_correlations.csv", header=["corr_with_" + target]
    )
    top = df.corr()[target].drop(target).abs().sort_values(ascending=False).index[:6].tolist()
    figures = {
        "01_target_distribution.png": plot_target_distribution(df, target),
        "02_feature_distributions.png": plot_feature_distributions(df, features),
        "03_correlation_heatmap.png": plot_correlation_heatmap(df),
        "04_target_correlations.png": plot_target_correlations(df, target),
        "05_top_features_vs_target.png": plot_features_vs_target(df, top, target),
        "06_outlier_boxplots.png": plot_standardized_boxplots(df, features),
    }
    return [save_figure(fig, eda_dir / name) for name, fig in figures.items()]


def run_pipeline(cfg: dict[str, Any], skip_eda: bool = False) -> dict[str, Any]:
    """Chạy toàn bộ quy trình và trả về dict kết quả (bảng so sánh, mô hình tốt nhất, đường dẫn…)."""
    paths = {key: Path(value) for key, value in cfg["paths"].items()}
    for key in ("processed_dir", "models_dir", "figures_dir", "metrics_dir", "logs_dir"):
        ensure_dir(paths[key])
    figures_eval = ensure_dir(paths["figures_dir"] / "evaluation")
    metrics_dir = paths["metrics_dir"]

    logger = get_logger(paths["logs_dir"] / "pipeline.log")
    set_seed(cfg["seed"], cfg.get("torch_num_threads", 1))
    apply_style()
    target = cfg["data"]["target"]
    started = datetime.now()
    logger.info("=" * 78)
    logger.info(
        "DỰ ĐOÁN GIÁ NHÀ BOSTON – MLP (PyTorch) vs. HỒI QUY TRUYỀN THỐNG%s",
        "  [chế độ chạy nhanh]" if cfg.get("quick") else "",
    )
    logger.info("=" * 78)

    # ------------------------------------------------------------------ Bước 1
    _step(logger, 1, "Đọc & kiểm tra chất lượng dữ liệu")
    df_raw = load_raw_data(paths["raw_data"])
    quality = data_quality_report(df_raw, target)
    save_json(quality, metrics_dir / "data_quality.json")
    logger.info(
        "  Kích thước: %d dòng × %d cột | thiếu: %d | trùng: %d | MEDV bị chặn ở 50: %d",
        quality["n_rows"],
        quality["n_columns"],
        quality["total_missing"],
        quality["duplicate_rows"],
        quality["censored_target_rows"],
    )

    # ------------------------------------------------------------------ Bước 2
    _step(logger, 2, "Khám phá dữ liệu (EDA)")
    if skip_eda:
        logger.info("  (bỏ qua theo tuỳ chọn --skip-eda)")
    else:
        saved = run_eda(df_raw, target, paths["figures_dir"], metrics_dir)
        logger.info("  Đã lưu %d biểu đồ EDA vào %s", len(saved), paths["figures_dir"] / "eda")

    # ------------------------------------------------------------------ Bước 3
    _step(logger, 3, "Làm sạch dữ liệu")
    df, clean_stats = clean_data(
        df_raw,
        target,
        drop_features=cfg["data"].get("drop_features") or [],
        remove_censored_target=cfg["data"].get("remove_censored_target", False),
    )
    logger.info("  %s", clean_stats)

    # ------------------------------------------------------------------ Bước 4
    _step(logger, 4, "Chia train/test")
    X_train, X_test, y_train, y_test = split_data(
        df, target, cfg["data"]["test_size"], cfg["data"].get("stratify_bins"), cfg["seed"]
    )
    X_train.assign(**{target: y_train}).to_csv(paths["processed_dir"] / "train.csv", index=False)
    X_test.assign(**{target: y_test}).to_csv(paths["processed_dir"] / "test.csv", index=False)
    logger.info(
        "  Train: %d dòng (MEDV TB %.2f) | Test: %d dòng (MEDV TB %.2f) | %d đặc trưng",
        len(X_train),
        y_train.mean(),
        len(X_test),
        y_test.mean(),
        X_train.shape[1],
    )

    # ------------------------------------------------------------------ Bước 5
    _step(logger, 5, "Tiền xử lý & biến đổi đặc trưng")
    prep_cfg = cfg["preprocessing"]
    preprocessor = build_preprocessor(
        list(X_train.columns),
        log_transform=prep_cfg.get("log_transform") or [],
        imputer_strategy=prep_cfg.get("imputer_strategy", "median"),
        scaler=prep_cfg.get("scaler", "standard"),
    )
    logger.info(
        "  log1p: %s → điền thiếu (%s) → %s scaler | fit trong từng Pipeline (không rò rỉ)",
        prep_cfg.get("log_transform") or "không",
        prep_cfg.get("imputer_strategy"),
        prep_cfg.get("scaler"),
    )

    # ------------------------------------------------------------- Bước 6–8
    _step(logger, 6, "Xây dựng mô hình: " + ", ".join(MODEL_DISPLAY_NAMES.values()))
    _step(logger, 7, f"Tinh chỉnh siêu tham số (GridSearchCV, {cfg['cv']['n_splits']}-fold)")
    with timer() as t_train:
        training = train_all_models(cfg, preprocessor, X_train, y_train)
    models = {name: result["pipeline"] for name, result in training.items()}
    _step(logger, 8, "Huấn luyện lại cấu hình tốt nhất trên toàn bộ tập train")
    for name, result in training.items():
        logger.info("  • %-18s huấn luyện %.2fs", MODEL_DISPLAY_NAMES[name], result["fit_time_s"])
    best_params = {name: r["best_params"] for name, r in training.items()}
    save_json(best_params, metrics_dir / "best_params.json")
    tuning_tables = [
        summarize_cv_results(r["cv_results"]).assign(model=name)
        for name, r in training.items()
        if not r["cv_results"].empty
    ]
    if tuning_tables:
        pd.concat(tuning_tables, ignore_index=True).to_csv(
            metrics_dir / "tuning_top5.csv", index=False
        )

    mlp_info: dict[str, Any] = {}
    if "mlp" in models:
        mlp = models["mlp"].named_steps["model"]
        mlp_info = {
            "best_epoch": mlp.best_epoch_,
            "epochs_run": mlp.n_epochs_,
            "n_parameters": mlp.n_parameters_,
        }
        pd.DataFrame(mlp.history_).rename_axis("epoch").to_csv(
            metrics_dir / "mlp_training_history.csv"
        )
        save_figure(
            plot_learning_curve(mlp.history_, mlp.best_epoch_),
            figures_eval / "mlp_learning_curve.png",
        )
        logger.info(
            "  MLP: %d tham số, dừng sau %d epoch, epoch tốt nhất = %d",
            mlp.n_parameters_,
            mlp.n_epochs_,
            mlp.best_epoch_,
        )

    # ------------------------------------------------------------------ Bước 9
    _step(logger, 9, "Đánh giá trên tập test")
    test_metrics, predictions = evaluate_on_test(models, X_test, y_test)
    test_metrics.round(4).to_csv(metrics_dir / "test_metrics.csv")
    predictions.round(4).to_csv(metrics_dir / "test_predictions.csv", index_label="row_id")
    for name, row in test_metrics.iterrows():
        logger.info(
            "  • %-18s RMSE %.3f | MAE %.3f | R² %.4f",
            MODEL_DISPLAY_NAMES[name],
            row["RMSE"],
            row["MAE"],
            row["R2"],
        )

    # ----------------------------------------------------------------- Bước 10
    _step(logger, 10, f"Kiểm định chéo {cfg['cv']['n_splits']}-fold & so sánh mô hình")
    folds, cv_summary = cross_validate_models(
        models, X_train, y_train, make_cv(cfg["cv"]["n_splits"], cfg["seed"])
    )
    folds.round(4).to_csv(metrics_dir / "cv_folds.csv", index=False)
    cv_summary.round(4).to_csv(metrics_dir / "cv_summary.csv")
    comparison = build_comparison_table(test_metrics, cv_summary, training)
    comparison.round(4).to_csv(metrics_dir / "metrics_comparison.csv")
    best_by_cv = cv_summary["RMSE_mean"].idxmin()
    best_by_test = test_metrics["RMSE"].idxmin()
    logger.info(
        "  Mô hình tốt nhất theo CV RMSE (dùng để chọn): %s", MODEL_DISPLAY_NAMES[best_by_cv]
    )
    logger.info("  Mô hình tốt nhất theo test RMSE: %s", MODEL_DISPLAY_NAMES[best_by_test])

    # ----------------------------------------------------------------- Bước 11
    _step(logger, 11, "Giải thích mô hình (permutation importance)")
    importance = permutation_importance_frame(
        models, X_test, y_test, cfg["evaluation"]["permutation_repeats"], cfg["seed"]
    )
    importance.round(5).to_csv(metrics_dir / "permutation_importance.csv", index=False)
    top_features = (
        importance.groupby("feature")["importance"].mean().sort_values(ascending=False).head(3)
    )
    logger.info("  Đặc trưng quan trọng nhất (TB các mô hình): %s", ", ".join(top_features.index))

    save_figure(
        plot_predicted_vs_actual(predictions, test_metrics),
        figures_eval / "predicted_vs_actual.png",
    )
    save_figure(plot_residuals(predictions), figures_eval / "residuals.png")
    save_figure(plot_metric_comparison(test_metrics), figures_eval / "metrics_comparison.png")
    save_figure(plot_cv_distribution(folds), figures_eval / "cv_rmse_distribution.png")
    save_figure(
        plot_permutation_importance(importance), figures_eval / "permutation_importance.png"
    )

    # ----------------------------------------------------------------- Bước 12
    _step(logger, 12, "Lưu mô hình, kết quả và báo cáo tóm tắt")
    models_dir = paths["models_dir"]
    model_files = {}
    for name, pipeline in models.items():
        path = models_dir / f"{name}.joblib"
        joblib.dump(pipeline, path)
        model_files[name] = path.name
    if "mlp" in models:
        mlp_pipe = models["mlp"]
        mlp_pipe.named_steps["model"].save_checkpoint(
            models_dir / "mlp_checkpoint.pt",
            extra={
                "feature_names": list(X_train.columns),
                "preprocessor_file": "mlp_preprocessor.joblib",
            },
        )
        joblib.dump(mlp_pipe.named_steps["preprocessor"], models_dir / "mlp_preprocessor.joblib")

    finished = datetime.now()
    metadata = {
        "created_at": finished.isoformat(timespec="seconds"),
        "runtime_s": round((finished - started).total_seconds(), 1),
        "quick_mode": bool(cfg.get("quick")),
        "target": target,
        "features": list(X_train.columns),
        "n_train": len(X_train),
        "n_test": len(X_test),
        "model_files": model_files,
        "best_model": best_by_cv,
        "best_model_selection": "CV RMSE trung bình nhỏ nhất trên tập train",
        "best_params": best_params,
        "mlp": mlp_info,
        "test_metrics": test_metrics.round(4).to_dict(orient="index"),
        "cv_summary": cv_summary.round(4).to_dict(orient="index"),
        "environment": environment_info(),
        "config": {k: v for k, v in cfg.items() if k != "paths"},
    }
    save_json(metadata, models_dir / "metadata.json")
    save_json(
        {k: v for k, v in metadata.items() if k != "config"}, metrics_dir / "run_summary.json"
    )
    _write_summary_markdown(
        metrics_dir / "summary.md", comparison, best_params, metadata, top_features
    )

    logger.info(
        "  Mô hình: %s | Kết quả: %s | Biểu đồ: %s", models_dir, metrics_dir, paths["figures_dir"]
    )
    logger.info("")
    logger.info("BẢNG SO SÁNH (sắp xếp theo RMSE trên tập test):")
    display = comparison[
        ["display_name", "RMSE", "MAE", "R2", "CV_RMSE_mean", "CV_RMSE_std", "train_time_s"]
    ]
    for line in display.round(3).to_string(index=False).splitlines():
        logger.info("  %s", line)
    logger.info(
        "Hoàn tất sau %.1f giây (huấn luyện + tinh chỉnh: %.1f giây).",
        metadata["runtime_s"],
        t_train["seconds"],
    )
    return {
        "comparison": comparison,
        "test_metrics": test_metrics,
        "cv_summary": cv_summary,
        "cv_folds": folds,
        "predictions": predictions,
        "importance": importance,
        "training": training,
        "models": models,
        "best_model": best_by_cv,
        "metadata": metadata,
        "data": {"X_train": X_train, "X_test": X_test, "y_train": y_train, "y_test": y_test},
    }


def _write_summary_markdown(
    path: Path,
    comparison: pd.DataFrame,
    best_params: dict[str, Any],
    metadata: dict[str, Any],
    top_features: pd.Series,
) -> None:
    """Ghi báo cáo tóm tắt kết quả dạng Markdown (tự sinh mỗi lần chạy)."""
    table = comparison[
        [
            "display_name",
            "MSE",
            "RMSE",
            "MAE",
            "MAPE",
            "R2",
            "CV_RMSE_mean",
            "CV_RMSE_std",
            "train_time_s",
        ]
    ].rename(
        columns={
            "display_name": "Mô hình",
            "MAPE": "MAPE (%)",
            "R2": "R²",
            "CV_RMSE_mean": "CV RMSE (TB)",
            "CV_RMSE_std": "CV RMSE (std)",
            "train_time_s": "Thời gian train (s)",
        }
    )
    lines = [
        "# Tóm tắt kết quả (tự sinh bởi `main.py`)",
        "",
        f"- Thời điểm chạy: {metadata['created_at']} – thời gian chạy {metadata['runtime_s']} giây"
        + (" – **chế độ chạy nhanh**" if metadata["quick_mode"] else ""),
        f"- Dữ liệu: {metadata['n_train']} mẫu train, {metadata['n_test']} mẫu test, "
        f"{len(metadata['features'])} đặc trưng",
        f"- Mô hình được chọn (CV RMSE nhỏ nhất): **{MODEL_DISPLAY_NAMES[metadata['best_model']]}**",
        "",
        "## So sánh trên tập test và kiểm định chéo",
        "",
        markdown_table(table, index=False),
        "",
        "Đơn vị MSE: (nghìn USD)²; RMSE, MAE: nghìn USD. "
        + "; ".join(f"{info['label']}: {info['desc']}" for info in METRIC_INFO.values())
        + ".",
        "",
        "## Siêu tham số tốt nhất",
        "",
    ]
    for name, params in best_params.items():
        lines.append(
            f"- **{MODEL_DISPLAY_NAMES[name]}**: {params if params else 'mặc định (không có siêu tham số cần tinh chỉnh)'}"
        )
    if metadata.get("mlp"):
        mlp = metadata["mlp"]
        lines += [
            "",
            f"MLP: {mlp['n_parameters']} tham số, early stopping tại epoch {mlp['best_epoch']} "
            f"(chạy {mlp['epochs_run']} epoch).",
        ]
    lines += [
        "",
        "## Đặc trưng quan trọng nhất (permutation importance, trung bình các mô hình)",
        "",
    ]
    lines += [
        f"{i}. {feat} (RMSE tăng {val:.2f})"
        for i, (feat, val) in enumerate(top_features.items(), 1)
    ]
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")
