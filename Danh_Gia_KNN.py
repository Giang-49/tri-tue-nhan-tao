# -*- coding: utf-8 -*-
"""
Mô hình dự đoán giá nhà tại California (MedHouseVal) sử dụng thuật toán KNN Regressor.
Bao gồm toàn bộ quy trình 5 phần:
1. Khám phá dữ liệu (EDA) & Chia tập Train/Test (80/20)
2. Thực nghiệm chứng minh lựa chọn công thức khoảng cách (Metric)
3. Tối ưu hóa siêu tham số K bằng Pipeline & GridSearchCV (5-Fold CV)
4. Đánh giá mô hình tối ưu trên tập Test (MAE, RMSE, R2) & Phân tích phần dư
5. Đóng gói mô hình (.pkl) & Xuất kết quả dự đoán (.csv)
"""

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Thiết lập giao diện biểu đồ
sns.set_theme(style="whitegrid", font_scale=1.05)
plt.rcParams["axes.unicode_minus"] = False


def main():
    # ==========================================================================
    # PHẦN 1: KHÁM PHÁ DỮ LIỆU (EDA) & CHỨNG MINH SỰ CẦN THIẾT CỦA CHUẨN HÓA
    # ==========================================================================
    print("=== PHẦN 1: KHÁM PHÁ DỮ LIỆU & CHIA TẬP TRAIN/TEST ===")
    data = fetch_california_housing(as_frame=True)
    X_train, X_test, y_train, y_test = train_test_split(
        data.data, data.target, test_size=0.2, random_state=42
    )
    print(f"Kích thước tập Train: {X_train.shape} | Kích thước tập Test: {X_test.shape}
")

    # Trực quan hóa điểm ngoại lai và ngưỡng chặn trần 5.0 của biến mục tiêu
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    outlier_cols = ["MedInc", "AveRooms", "AveBedrms", "AveOccup"]
    sns.boxplot(data=X_train[outlier_cols], ax=axes[0], palette="Set2", fliersize=2.5)
    axes[0].set_yscale("log")
    axes[0].set_title("Phân phối & Điểm ngoại lai (Outliers) - Thang Log", fontsize=12, fontweight="bold")
    axes[0].set_ylabel("Giá trị đặc trưng (Log Scale)")

    sns.histplot(y_train, bins=45, kde=True, ax=axes[1], color="#2980B9")
    axes[1].axvline(5.0, color="#C0392B", linestyle="--", linewidth=2.2, label="Ngưỡng chặn trần (5.0 = $500k)")
    axes[1].set_title("Phân phối biến mục tiêu (MedHouseVal)", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Giá trị nhà trung bình ($100k USD)")
    axes[1].set_ylabel("Số lượng khu vực")
    axes[1].legend(loc="upper right")

    plt.tight_layout()
    plt.savefig("chart1_eda_outliers.png", dpi=200)
    plt.show()

    # ==========================================================================
    # PHẦN 2: THỰC NGHIỆM CHỨNG MINH LỰA CHỌN CÔNG THỨC KHOẢNG CÁCH (METRIC)
    # ==========================================================================
    print("=== PHẦN 2: SO SÁNH 4 CÔNG THỨC KHOẢNG CÁCH TẠI K = 5 ===")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    configs = [
        ("Chebyshev (L_inf)", {"metric": "chebyshev"}),
        ("Minkowski (p=3)",   {"metric": "minkowski", "p": 3}),
        ("Euclidean (L2)",    {"metric": "euclidean"}),
        ("Manhattan (L1)",    {"metric": "manhattan"})
    ]

    metric_results = []
    for name, params in configs:
        knn = KNeighborsRegressor(n_neighbors=5, **params)
        knn.fit(X_train_scaled, y_train)
        y_pred = knn.predict(X_test_scaled)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)
        metric_results.append({"Metric": name, "RMSE": rmse, "R2": r2})
        print(f"{name:18s} | RMSE: {rmse:.4f} | R2: {r2:.4f}")
    print()

    df_metrics = pd.DataFrame(metric_results)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    sns.barplot(data=df_metrics, x="Metric", y="RMSE", palette=["#95A5A6", "#95A5A6", "#5DADE2", "#27AE60"], ax=axes[0])
    axes[0].set_title("So sánh sai số RMSE theo khoảng cách (K = 5)", fontsize=12, fontweight="bold")
    axes[0].set_ylabel("RMSE (Càng thấp càng tốt)")
    axes[0].set_xlabel("")
    axes[0].set_ylim(0.55, 0.74)
    for container in axes[0].containers:
        axes[0].bar_label(container, fmt="%.4f", padding=3, fontweight="bold", fontsize=9.5)

    sns.barplot(data=df_metrics, x="Metric", y="R2", palette=["#95A5A6", "#95A5A6", "#5DADE2", "#27AE60"], ax=axes[1])
    axes[1].set_title("So sánh độ phù hợp R² Score theo khoảng cách (K = 5)", fontsize=12, fontweight="bold")
    axes[1].set_ylabel("R² Score (Càng cao càng tốt)")
    axes[1].set_xlabel("")
    axes[1].set_ylim(0.55, 0.76)
    for container in axes[1].containers:
        axes[1].bar_label(container, fmt="%.4f", padding=3, fontweight="bold", fontsize=9.5)

    plt.tight_layout()
    plt.savefig("chart2_metrics_comparison.png", dpi=200)
    plt.show()

    # ==========================================================================
    # PHẦN 3: TỐI ƯU HÓA SIÊU THAM SỐ K BẰNG PIPELINE & GRIDSEARCHCV
    # ==========================================================================
    print("=== PHẦN 3: TỐI ƯU HÓA SIÊU THAM SỐ VỚI GRIDSEARCHCV (5-FOLD CV) ===")
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("knn", KNeighborsRegressor())
    ])

    k_values = list(range(1, 32, 2))
    param_grid = {
        "knn__n_neighbors": k_values,
        "knn__metric": ["manhattan", "euclidean", "minkowski"],
        "knn__p": [1, 2, 3]
    }

    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        cv=5,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1
    )
    grid_search.fit(X_train, y_train)

    best_k = grid_search.best_params_["knn__n_neighbors"]
    best_metric = grid_search.best_params_["knn__metric"]
    best_cv_rmse = -grid_search.best_score_
    print(f"Tham số tối ưu: {grid_search.best_params_}")
    print(f"5-Fold CV RMSE tốt nhất: {best_cv_rmse:.4f}
")

    # Vẽ đường cong tối ưu hóa K cho Manhattan vs Euclidean
    cv_df = pd.DataFrame(grid_search.cv_results_)
    cv_df["CV_RMSE"] = -cv_df["mean_test_score"]

    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    for m_name, label, color, style in [
        ("manhattan", "Manhattan (L1, p = 1)", "#27AE60", "-"),
        ("euclidean", "Euclidean (L2, p = 2)", "#2980B9", "--")
    ]:
        sub = cv_df[(cv_df["param_knn__metric"] == m_name) & (cv_df["param_knn__p"] == (1 if m_name == "manhattan" else 2))]
        sub = sub.sort_values("param_knn__n_neighbors")
        ax.plot(sub["param_knn__n_neighbors"], sub["CV_RMSE"], marker="o", linewidth=2.2, linestyle=style, color=color, label=label)

    ax.scatter([best_k], [best_cv_rmse], color="#C0392B", s=130, zorder=5,
               label=f"Điểm tối ưu: K = {best_k}, {best_metric.capitalize()} (CV RMSE = {best_cv_rmse:.4f})")
    ax.axvline(best_k, color="#C0392B", linestyle=":", alpha=0.75)
    ax.set_title("Đường cong tối ưu hóa siêu tham số K qua 5-Fold Cross-Validation", fontsize=12.5, fontweight="bold")
    ax.set_xlabel("Số lượng láng giềng (K)")
    ax.set_ylabel("5-Fold CV RMSE (Càng thấp càng tốt)")
    ax.set_xticks(k_values)
    ax.legend()

    plt.tight_layout()
    plt.savefig("chart3_gridsearch_curve.png", dpi=200)
    plt.show()

    # ==========================================================================
    # PHẦN 4: ĐÁNH GIÁ MÔ HÌNH TỐI ƯU TRÊN TẬP TEST & PHÂN TÍCH PHẦN DƯ
    # ==========================================================================
    print("=== PHẦN 4: ĐÁNH GIÁ HIỆU NĂNG TRÊN TẬP TEST (MAE, RMSE, R2) ===")
    baseline_knn = KNeighborsRegressor(n_neighbors=5, metric="euclidean").fit(X_train_scaled, y_train)
    y_pred_base = baseline_knn.predict(X_test_scaled)

    best_knn = grid_search.best_estimator_
    y_pred_best = best_knn.predict(X_test)

    comp_df = pd.DataFrame({
        "Mô hình": ["KNN Cơ bản (K=5, Euclidean)", f"KNN Tối ưu (K={best_k}, {best_metric.capitalize()})"],
        "MAE": [mean_absolute_error(y_test, y_pred_base), mean_absolute_error(y_test, y_pred_best)],
        "RMSE": [np.sqrt(mean_squared_error(y_test, y_pred_base)), np.sqrt(mean_squared_error(y_test, y_pred_best))],
        "R2 Score": [r2_score(y_test, y_pred_base), r2_score(y_test, y_pred_best)]
    })
    print(comp_df.round(4).to_string(index=False))
    print()

    # Biểu đồ 4: So sánh chỉ số & Biểu đồ phân tán Thực tế vs Dự đoán
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))

    df_melt = comp_df.melt(id_vars="Mô hình", var_name="Chỉ số", value_name="Giá trị")
    sns.barplot(data=df_melt, x="Chỉ số", y="Giá trị", hue="Mô hình", ax=axes[0], palette=["#95A5A6", "#27AE60"])
    axes[0].set_title("So sánh chỉ số trên tập Test (Baseline vs Tối ưu)", fontsize=12, fontweight="bold")
    axes[0].set_ylim(0, 0.85)
    axes[0].set_xlabel("")
    for container in axes[0].containers:
        axes[0].bar_label(container, fmt="%.4f", padding=3, fontweight="bold", fontsize=9.5)

    axes[1].scatter(y_test, y_pred_best, alpha=0.22, s=12, color="#2980B9", label="Điểm dự đoán (Test Set)")
    axes[1].plot([0, 5], [0, 5], color="#C0392B", linestyle="--", linewidth=2, label="Đường lý tưởng (y = x)")
    axes[1].axvline(5.0, color="#E67E22", linestyle=":", linewidth=1.8, label="Ngưỡng chặn trần (5.0 = $500k)")
    axes[1].set_title(f"Giá trị Thực tế vs Dự đoán (KNN Tối ưu K={best_k})", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Giá trị thực tế (MedHouseVal)")
    axes[1].set_ylabel("Giá trị dự đoán (Predicted)")
    axes[1].legend(loc="upper left", fontsize=9)

    plt.tight_layout()
    plt.savefig("chart4_final_evaluation.png", dpi=200)
    plt.show()

    # Biểu đồ 5: Phân phối phần dư (Residuals)
    residuals = y_test - y_pred_best
    fig, ax = plt.subplots(figsize=(10.5, 4.3))
    sns.histplot(residuals, bins=60, kde=True, ax=ax, color="#3498DB")
    ax.axvline(0, color="#C0392B", linestyle="--", linewidth=2.2, label="Sai số = 0 (Dự đoán chính xác tuyệt đối)")
    ax.set_title("Phân phối phần dư (Residuals = Thực tế - Dự đoán) - Mô hình Tối ưu", fontsize=12, fontweight="bold")
    ax.set_xlabel("Sai số dự đoán ($100k USD)")
    ax.set_ylabel("Tần suất xuất hiện")
    ax.legend()

    plt.tight_layout()
    plt.savefig("chart5_residuals.png", dpi=200)
    plt.show()

    # ==========================================================================
    # PHẦN 5: ĐÓNG GÓI MÔ HÌNH (SERIALIZATION) & XUẤT KẾT QUẢ DỰ ĐOÁN
    # ==========================================================================
    print("=== PHẦN 5: LƯU TRỮ MÔ HÌNH & XUẤT KẾT QUẢ DỰ ĐOÁN ===")
    model_filename = "knn_regression_model_manhattan_k9.pkl"
    joblib.dump(best_knn, model_filename)

    results_filename = "knn_predictions_manhattan_k9.csv"
    results_df = pd.DataFrame({
        "Gia_tri_thuc_te": y_test.to_numpy(),
        "Gia_tri_du_doan": y_pred_best,
        "Sai_so_tuyet_doi": np.abs(y_test.to_numpy() - y_pred_best)
    })
    results_df.to_csv(results_filename, index=False, encoding="utf-8-sig")

    print(f"Đã lưu mô hình thành công: {model_filename}")
    print(f"Đã xuất file dự đoán thành công: {results_filename}")


if __name__ == "__main__":
    main()
