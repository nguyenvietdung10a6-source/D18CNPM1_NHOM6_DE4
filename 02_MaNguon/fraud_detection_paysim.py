#!/usr/bin/env python3
"""
Đề 4: Phát hiện giao dịch gian lận trên ví điện tử (PaySim)
Học phần: Phân tích và trực quan hóa dữ liệu (004759)
Trường Đại học Điện lực - Khoa Công nghệ thông tin

Pipeline tái lập hoàn chỉnh theo quy trình CRISP-DM:
  1. Khám phá & làm sạch dữ liệu (EDA & Data Cleaning)
  2. Chuyển hóa, tạo đặc trưng & chia tập theo thời gian (Feature Engineering & Time-based Split)
  3. Khai phá mẫu phổ biến & luật kết hợp (FP-Growth / Association Rules)
  4. Phân lớp dữ liệu mất cân bằng & tinh chỉnh ngưỡng (Imbalanced Classification + 6 biểu đồ)
  5. Phân tích đồ thị giao dịch & mạng xã hội (NetworkX: Centrality, PageRank, Louvain)

Cách chạy:
  python fraud_detection_paysim.py --data ../03_DuLieu/PS_20174392719_1491204439457_log.csv --outdir outputs_paysim
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import joblib

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 4))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

try:
    from mlxtend.frequent_patterns import association_rules, fpgrowth
except ImportError:
    fpgrowth = None
    association_rules = None


EXPECTED_COLUMNS = [
    "step",
    "type",
    "amount",
    "nameOrig",
    "oldbalanceOrg",
    "newbalanceOrig",
    "nameDest",
    "oldbalanceDest",
    "newbalanceDest",
    "isFraud",
    "isFlaggedFraud",
]


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parents[1]
    default_data = project_root / "03_DuLieu" / "PS_20174392719_1491204439457_log.csv"
    default_outdir = project_root / "outputs_paysim"

    parser = argparse.ArgumentParser(
        description="Pipeline phát hiện giao dịch gian lận trên ví điện tử PaySim (Đề 4 - 004759)"
    )
    parser.add_argument(
        "--data",
        type=str,
        default=str(default_data),
        help="Đường dẫn tới tệp CSV PaySim (mặc định: 03_DuLieu/PS_20174392719_1491204439457_log.csv)",
    )
    parser.add_argument(
        "--outdir",
        type=str,
        default=str(default_outdir),
        help="Thư mục lưu kết quả bảng số liệu và biểu đồ (mặc định: outputs_paysim)",
    )
    parser.add_argument(
        "--train-cutoff-step",
        type=int,
        default=594,
        help="Mốc step chia tập train/test theo thời gian (mặc định 594 ~ 80% của 743 giờ)",
    )
    parser.add_argument(
        "--sample-rows",
        type=int,
        default=0,
        help="Tùy chọn đọc trước N dòng đầu để kiểm thử nhanh (0 = đọc toàn bộ 6.36 triệu dòng)",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Hạt giống ngẫu nhiên đảm bảo tính tái lập",
    )
    args = parser.parse_args()
    if not Path(args.data).is_file():
        parser.error(f"Không tìm thấy tệp dữ liệu '{args.data}'. Hãy truyền đường dẫn đúng qua --data.")
    return args


# =============================================================================
# KHỐI B: KHÁM PHÁ & LÀM SẠCH DỮ LIỆU (CHƯƠNG 2.1 - 2.2)
# =============================================================================
def load_and_audit_data(csv_path: Path, sample_rows: int = 0) -> tuple[pd.DataFrame, dict[str, Any]]:
    print(f"[1/6] Đang đọc dữ liệu từ {csv_path}...")
    read_kwargs: dict[str, Any] = {
        "dtype": {
            "step": "int32",
            "type": "category",
            "amount": "float64",
            "nameOrig": "string",
            "oldbalanceOrg": "float64",
            "newbalanceOrig": "float64",
            "nameDest": "string",
            "oldbalanceDest": "float64",
            "newbalanceDest": "float64",
            "isFraud": "int8",
            "isFlaggedFraud": "int8",
        }
    }
    if sample_rows > 0:
        read_kwargs["nrows"] = sample_rows

    df = pd.read_csv(csv_path, **read_kwargs)

    # Kiểm định lược đồ (Schema assertion)
    missing_cols = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    assert not missing_cols, f"Thiếu các cột bắt buộc trong tệp PaySim: {missing_cols}"

    n_rows, n_cols = df.shape
    missing_counts = df.isna().sum().to_dict()
    duplicate_rows = int(df.duplicated().sum())
    if duplicate_rows > 0:
        df = df.drop_duplicates().reset_index(drop=True)

    # Kiểm tra giá trị âm bất hợp lệ
    negative_amount = int((df["amount"] < 0).sum())
    assert negative_amount == 0, f"Phát hiện {negative_amount} giao dịch có amount < 0"

    fraud_count = int(df["isFraud"].sum())
    legit_count = int((df["isFraud"] == 0).sum())
    fraud_rate = float(fraud_count / max(len(df), 1))
    flagged_count = int(df["isFlaggedFraud"].sum())
    flagged_tp = int(((df["isFlaggedFraud"] == 1) & (df["isFraud"] == 1)).sum())

    # Phân bố theo loại giao dịch
    by_type = (
        df.groupby("type", observed=False)
        .agg(
            total_tx=("isFraud", "count"),
            fraud_tx=("isFraud", "sum"),
            mean_amount=("amount", "mean"),
            median_amount=("amount", "median"),
            max_amount=("amount", "max"),
        )
        .reset_index()
    )
    by_type["fraud_rate_pct"] = (by_type["fraud_tx"] / by_type["total_tx"].replace(0, np.nan)) * 100.0

    # Phát hiện ngoại lai bằng quy tắc IQR trên amount
    q1 = float(df["amount"].quantile(0.25))
    q3 = float(df["amount"].quantile(0.75))
    iqr = q3 - q1
    upper_fence = q3 + 1.5 * iqr
    iqr_outliers = int((df["amount"] > upper_fence).sum())

    eda_summary = {
        "n_rows": n_rows,
        "n_cols": n_cols,
        "step_min": int(df["step"].min()),
        "step_max": int(df["step"].max()),
        "missing_values": {k: int(v) for k, v in missing_counts.items()},
        "duplicate_rows_removed": duplicate_rows,
        "fraud_count": fraud_count,
        "legit_count": legit_count,
        "fraud_rate_pct": round(fraud_rate * 100.0, 4),
        "isFlaggedFraud_count": flagged_count,
        "isFlaggedFraud_true_positives": flagged_tp,
        "amount_stats": {
            "min": float(df["amount"].min()),
            "median": float(df["amount"].median()),
            "mean": float(df["amount"].mean()),
            "q1": q1,
            "q3": q3,
            "iqr_upper_fence": upper_fence,
            "iqr_outliers_count": iqr_outliers,
            "max": float(df["amount"].max()),
        },
    }
    return df, {"summary": eda_summary, "by_type": by_type}


def generate_eda_charts(df: pd.DataFrame, by_type: pd.DataFrame, outdir: Path) -> pd.DataFrame:
    """Xuất bảng thống kê theo khung giờ và biểu đồ tổng quan EDA (Khối B & G.1)."""
    hour_col = (df["step"] % 24).astype("int8")
    by_hour = (
        pd.DataFrame({"hour_of_day": hour_col, "amount": df["amount"], "isFraud": df["isFraud"]})
        .groupby("hour_of_day", observed=False)
        .agg(total_tx=("isFraud", "count"), fraud_tx=("isFraud", "sum"), mean_amount=("amount", "mean"))
        .reset_index()
    )
    by_hour["fraud_rate_pct"] = (by_hour["fraud_tx"] / by_hour["total_tx"].replace(0, np.nan)) * 100.0
    by_hour.to_csv(outdir / "eda_by_hour.csv", index=False)

    plt.rcParams.update({"font.size": 9.5, "axes.grid": True, "grid.alpha": 0.25})
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))

    # 1. Giao dịch & gian lận theo loại
    ax = axes[0]
    bt = by_type.sort_values("total_tx", ascending=True)
    colors_t = ["#DC2626" if f > 0 else "#64748B" for f in bt["fraud_tx"]]
    ax.barh(bt["type"].astype(str), bt["total_tx"], color=colors_t, alpha=0.88)
    ax.set_xscale("log")
    ax.set_xlim(1e4, max(bt["total_tx"].max() * 25.0, 6e7))
    for i, r in enumerate(bt.itertuples(index=False)):
        lbl = f"{int(r.total_tx):,} ({int(r.fraud_tx):,} gian lận)" if r.fraud_tx > 0 else f"{int(r.total_tx):,} (0)"
        ax.text(r.total_tx * 1.15, i, lbl, va="center", fontsize=8)
    ax.set_xlabel("Số giao dịch (thang log)")
    ax.set_title("Phân bố theo loại giao dịch")

    # 2. Tỷ lệ gian lận theo giờ trong ngày
    ax = axes[1]
    ax.axvspan(-0.5, 5.5, color="#FEF3C7", alpha=0.7, label="Khung giờ đêm (0h–5h)")
    ax.plot(by_hour["hour_of_day"], by_hour["fraud_rate_pct"], marker="o", color="#0F766E", lw=2)
    ax.set_xticks(range(0, 24, 3))
    ax.set_xlabel("Giờ trong ngày (step % 24)")
    ax.set_ylabel("Tỷ lệ gian lận (%)")
    ax.set_title("Tỷ lệ gian lận theo khung giờ")
    ax.legend(loc="upper right", fontsize=8)

    # 3. Phân phối log1p(amount) trên TRANSFER & CASH_OUT
    ax = axes[2]
    risk = df[df["type"].isin(["TRANSFER", "CASH_OUT"])]
    legit_log = np.log1p(risk.loc[risk["isFraud"] == 0, "amount"].sample(
        n=min(150_000, int((risk["isFraud"] == 0).sum())), random_state=42
    ))
    fraud_log = np.log1p(risk.loc[risk["isFraud"] == 1, "amount"])
    bins = np.linspace(0, max(float(legit_log.max()), float(fraud_log.max()), 1.0), 40)
    ax.hist(legit_log, bins=bins, density=True, alpha=0.55, color="#3B82F6", label="Hợp lệ (0)")
    ax.hist(fraud_log, bins=bins, density=True, alpha=0.55, color="#DC2626", label="Gian lận (1)")
    ax.set_xlabel("log1p(amount)")
    ax.set_ylabel("Mật độ phân phối")
    ax.set_title("Phân phối giá trị giao dịch (TRANSFER/CASH_OUT)")
    ax.legend(loc="upper left", fontsize=8)

    fig.suptitle("Tổng quan Khám phá Dữ liệu PaySim (Khối B & G.1)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(outdir / "00_eda_overview.png", dpi=180)
    plt.close(fig)
    return by_hour


# =============================================================================
# KHỐI C: CHUYỂN HÓA, TẠO ĐẶC TRƯNG & CHIA TẬP THEO THỜI GIAN (CHƯƠNG 2.3 - 2.4)
# =============================================================================
def engineer_features_and_split(
    df: pd.DataFrame, train_cutoff_step: int
) -> tuple[pd.DataFrame, pd.DataFrame, list[str], dict[str, Any]]:
    print("[2/6] Đang lọc nhóm giao dịch rủi ro (TRANSFER, CASH_OUT) và tạo đặc trưng...")
    # Theo kết quả EDA, 100% gian lận chỉ nằm ở TRANSFER và CASH_OUT
    work = df[df["type"].isin(["TRANSFER", "CASH_OUT"])].copy()
    work = work.sort_values("step", kind="mergesort").reset_index(drop=True)

    # Đặc trưng thời gian & giá trị
    work["hour_of_day"] = (work["step"] % 24).astype("int8")
    work["day_of_month"] = (((work["step"] - 1) // 24) + 1).astype("int8")
    work["is_night_hour"] = work["hour_of_day"].isin([0, 1, 2, 3, 4, 5]).astype("int8")
    work["log_amount"] = np.log1p(work["amount"])
    work["is_transfer"] = (work["type"] == "TRANSFER").astype("int8")

    # Đặc trưng bất nhất kế toán & rút cạn ví
    work["error_balance_orig"] = (work["newbalanceOrig"] + work["amount"]) - work["oldbalanceOrg"]
    work["error_balance_dest"] = (work["oldbalanceDest"] + work["amount"]) - work["newbalanceDest"]
    work["orig_drained"] = ((work["oldbalanceOrg"] > 0) & (work["newbalanceOrig"] == 0)).astype("int8")
    work["dest_zero_after"] = ((work["amount"] > 0) & (work["newbalanceDest"] == 0)).astype("int8")
    work["amount_to_oldbal_orig"] = work["amount"] / (work["oldbalanceOrg"] + 1e-5)
    work["is_dest_merchant"] = work["nameDest"].str.startswith("M").astype("int8")

    # Đặc trưng tần suất tích lũy quá khứ (không rò rỉ tương lai)
    work["orig_tx_count_past"] = work.groupby("nameOrig").cumcount().astype("int32")
    work["dest_tx_count_past"] = work.groupby("nameDest").cumcount().astype("int32")

    # Chia tập huấn luyện / kiểm thử theo thời gian (tránh data leakage)
    train_df = work[work["step"] <= train_cutoff_step].copy()
    test_df = work[work["step"] > train_cutoff_step].copy()

    # Tính đặc trưng đồ thị CHỈ trên tập huấn luyện để tránh rò rỉ dữ liệu
    orig_out_deg = train_df.groupby("nameOrig")["nameDest"].nunique().rename("orig_out_degree")
    dest_in_deg = train_df.groupby("nameDest")["nameOrig"].nunique().rename("dest_in_degree")

    for split_df in (train_df, test_df):
        split_df["orig_out_degree"] = split_df["nameOrig"].map(orig_out_deg).fillna(0).astype("int32")
        split_df["dest_in_degree"] = split_df["nameDest"].map(dest_in_deg).fillna(0).astype("int32")

    feature_cols = [
        "hour_of_day",
        "is_night_hour",
        "is_transfer",
        "log_amount",
        "oldbalanceOrg",
        "newbalanceOrig",
        "oldbalanceDest",
        "newbalanceDest",
        "error_balance_orig",
        "error_balance_dest",
        "orig_drained",
        "dest_zero_after",
        "amount_to_oldbal_orig",
        "orig_tx_count_past",
        "dest_tx_count_past",
        "orig_out_degree",
        "dest_in_degree",
    ]

    # Kiểm tra giảm chiều PCA trên tập huấn luyện (tham khảo tỷ lệ phương sai giải thích)
    scaler = StandardScaler()
    X_sample = train_df[feature_cols].sample(n=min(100_000, len(train_df)), random_state=42)
    X_scaled = scaler.fit_transform(X_sample)
    pca = PCA(n_components=min(8, len(feature_cols)), random_state=42)
    pca.fit(X_scaled)

    split_meta = {
        "filtered_rows": int(len(work)),
        "train_rows": int(len(train_df)),
        "train_fraud": int(train_df["isFraud"].sum()),
        "test_rows": int(len(test_df)),
        "test_fraud": int(test_df["isFraud"].sum()),
        "train_cutoff_step": train_cutoff_step,
        "high_amount_top10pct_threshold": round(float(train_df["amount"].quantile(0.90)), 2),
        "pca_explained_variance_ratio_top8": [round(float(x), 4) for x in pca.explained_variance_ratio_],
        "pca_cumulative_variance_top8": round(float(np.sum(pca.explained_variance_ratio_)), 4),
    }
    return train_df, test_df, feature_cols, split_meta


# =============================================================================
# KHỐI D: KHAI PHÁ MẪU & LUẬT KẾT HỢP (CHƯƠNG 3 - FP-GROWTH)
# =============================================================================
def mine_association_rules(train_df: pd.DataFrame, outdir: Path) -> pd.DataFrame:
    print("[3/6] Đang khai phá luật kết hợp (FP-Growth) trên các thuộc tính rời rạc hóa...")
    if fpgrowth is None or association_rules is None:
        print("  [Cảnh báo] Chưa cài đặt mlxtend; bỏ qua bước khai phá luật kết hợp.")
        return pd.DataFrame()

    # Rời rạc hóa các tín hiệu hành vi trên mẫu đại diện (giữ toàn bộ gian lận + mẫu hợp lệ)
    fraud_part = train_df[train_df["isFraud"] == 1]
    legit_part = train_df[train_df["isFraud"] == 0].sample(
        n=min(50_000, int((train_df["isFraud"] == 0).sum())), random_state=42
    )
    basket_src = pd.concat([fraud_part, legit_part], ignore_index=True)

    high_amt_thr = float(train_df["amount"].quantile(0.90))
    basket = pd.DataFrame(
        {
            "TYPE_TRANSFER": basket_src["is_transfer"] == 1,
            "TYPE_CASH_OUT": basket_src["is_transfer"] == 0,
            "HIGH_AMOUNT_TOP10PCT": basket_src["amount"] >= high_amt_thr,
            "NIGHT_HOUR_0_5": basket_src["is_night_hour"] == 1,
            "ORIG_DRAINED": basket_src["orig_drained"] == 1,
            "DEST_ZERO_AFTER": basket_src["dest_zero_after"] == 1,
            "ERR_BAL_ORIG_POS": basket_src["error_balance_orig"] > 1.0,
            "ERR_BAL_DEST_POS": basket_src["error_balance_dest"] > 1.0,
            "IS_FRAUD": basket_src["isFraud"] == 1,
        }
    )

    freq_items = fpgrowth(basket, min_support=0.02, use_colnames=True, max_len=4)
    if freq_items.empty:
        return pd.DataFrame()

    rules = association_rules(freq_items, metric="lift", min_threshold=1.5)
    fraud_rules = rules[rules["consequents"] == frozenset({"IS_FRAUD"})].copy()
    if fraud_rules.empty:
        fraud_rules = rules[rules["consequents"].apply(lambda s: "IS_FRAUD" in s)].copy()
    fraud_rules["antecedents"] = fraud_rules["antecedents"].apply(lambda s: ", ".join(sorted(s)))
    fraud_rules["consequents"] = fraud_rules["consequents"].apply(lambda s: ", ".join(sorted(s)))
    fraud_rules = fraud_rules.sort_values(["lift", "confidence"], ascending=False)

    cols = ["antecedents", "consequents", "support", "confidence", "lift"]
    fraud_rules[cols].head(25).to_csv(outdir / "association_rules.csv", index=False)
    return fraud_rules[cols]


# =============================================================================
# KHỐI E: PHÂN LỚP MẤT CÂN BẰNG & 6 BIỂU ĐỒ ĐÁNH GIÁ (CHƯƠNG 4)
# =============================================================================
def train_and_evaluate_models(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list[str],
    outdir: Path,
    random_state: int = 42,
) -> tuple[pd.DataFrame, str, np.ndarray]:
    print("[4/6] Đang huấn luyện và đánh giá 4 mô hình phân lớp mất cân bằng...")
    X_train = train_df[feature_cols].to_numpy(dtype=np.float32)
    y_train = train_df["isFraud"].to_numpy(dtype=np.int8)
    X_test = test_df[feature_cols].to_numpy(dtype=np.float32)
    y_test = test_df["isFraud"].to_numpy(dtype=np.int8)

    models: dict[str, Any] = {
        "LogisticRegression_Balanced": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        class_weight="balanced",
                        max_iter=500,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "DecisionTree_Balanced": DecisionTreeClassifier(
            max_depth=12,
            min_samples_leaf=50,
            class_weight="balanced",
            random_state=random_state,
        ),
        "RandomForest_Balanced": RandomForestClassifier(
            n_estimators=120,
            max_depth=14,
            min_samples_leaf=20,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=random_state,
        ),
        "HistGradientBoosting_Balanced": HistGradientBoostingClassifier(
            max_iter=200,
            max_depth=8,
            learning_rate=0.05,
            class_weight="balanced",
            random_state=random_state,
        ),
    }

    results = []
    probas: dict[str, np.ndarray] = {}

    for name, model in models.items():
        print(f"  -> Huấn luyện {name}...")
        model.fit(X_train, y_train)
        y_prob = model.predict_proba(X_test)[:, 1]
        y_pred = (y_prob >= 0.5).astype(np.int8)
        probas[name] = y_prob

        results.append(
            {
                "model": name,
                "precision_at_0.5": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
                "recall_at_0.5": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
                "f1_at_0.5": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
                "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
                "pr_auc": round(float(average_precision_score(y_test, y_prob)), 4),
            }
        )

    results_df = pd.DataFrame(results).sort_values("pr_auc", ascending=False).reset_index(drop=True)
    results_df.to_csv(outdir / "model_comparison.csv", index=False)

    best_model_name = str(results_df.loc[0, "model"])
    best_model = models[best_model_name]
    best_prob = probas[best_model_name]

    # Tinh chỉnh ngưỡng quyết định trên mô hình tốt nhất
    thresholds = np.linspace(0.05, 0.95, 19)
    thr_rows = []
    for thr in thresholds:
        pred_t = (best_prob >= thr).astype(np.int8)
        tn, fp, fn, tp = confusion_matrix(y_test, pred_t).ravel()
        thr_rows.append(
            {
                "threshold": round(float(thr), 2),
                "precision": round(float(precision_score(y_test, pred_t, zero_division=0)), 4),
                "recall": round(float(recall_score(y_test, pred_t, zero_division=0)), 4),
                "f1": round(float(f1_score(y_test, pred_t, zero_division=0)), 4),
                "tp": int(tp),
                "fp": int(fp),
                "fn": int(fn),
                "tn": int(tn),
            }
        )
    thr_df = pd.DataFrame(thr_rows)
    thr_df.to_csv(outdir / "threshold_tuning.csv", index=False)
    best_thr = float(thr_df.sort_values("f1", ascending=False).iloc[0]["threshold"])

    # Lưu mô hình tốt nhất để Dashboard UI suy luận trực tiếp không cần tải lại CSV 493 MB
    joblib.dump(
        {
            "model_name": best_model_name,
            "model": best_model,
            "feature_cols": feature_cols,
            "best_threshold": best_thr,
        },
        outdir / "best_model.joblib",
        compress=3,
    )

    # Xuất 6 biểu đồ đánh giá phân lớp bắt buộc (Chương 4)
    _plot_six_classification_charts(
        X_test=X_test,
        y_test=y_test,
        probas=probas,
        best_name=best_model_name,
        best_model=best_model,
        best_prob=best_prob,
        best_thr=best_thr,
        thr_df=thr_df,
        feature_cols=feature_cols,
        outdir=outdir,
        random_state=random_state,
    )
    return results_df, best_model_name, best_prob


def _plot_six_classification_charts(
    X_test: np.ndarray,
    y_test: np.ndarray,
    probas: dict[str, np.ndarray],
    best_name: str,
    best_model: Any,
    best_prob: np.ndarray,
    best_thr: float,
    thr_df: pd.DataFrame,
    feature_cols: list[str],
    outdir: Path,
    random_state: int = 42,
) -> None:
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25})

    # 1. Confusion Matrix tại ngưỡng tối ưu F1
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    cm = confusion_matrix(y_test, (best_prob >= best_thr).astype(np.int8))
    disp = ConfusionMatrixDisplay(cm, display_labels=["Hợp lệ (0)", "Gian lận (1)"])
    disp.plot(ax=ax, cmap="Blues", values_format=",d")
    ax.set_title(f"Ma trận nhầm lẫn - {best_name}\n(ngưỡng = {best_thr:.2f})", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(outdir / "01_confusion_matrix.png", dpi=180)
    plt.close(fig)

    # 2. Đường cong ROC-AUC đa mô hình
    fig, ax = plt.subplots(figsize=(7, 5))
    for name, p in probas.items():
        fpr, tpr, _ = roc_curve(y_test, p)
        auc_val = roc_auc_score(y_test, p)
        ax.plot(fpr, tpr, lw=2, label=f"{name} (AUC={auc_val:.4f})")
    ax.plot([0, 1], [0, 1], "--", color="gray", lw=1)
    ax.set_xlabel("False Positive Rate (FPR)")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.set_title("So sánh đường cong ROC-AUC giữa các mô hình")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(outdir / "02_roc_curve.png", dpi=180)
    plt.close(fig)

    # 3. Đường cong Precision-Recall (PR-AUC) - trọng yếu cho dữ liệu mất cân bằng
    fig, ax = plt.subplots(figsize=(7, 5))
    for name, p in probas.items():
        prec, rec, _ = precision_recall_curve(y_test, p)
        ap = average_precision_score(y_test, p)
        ax.plot(rec, prec, lw=2, label=f"{name} (PR-AUC={ap:.4f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Đường cong Precision-Recall (PR-AUC)")
    ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(outdir / "03_pr_curve.png", dpi=180)
    plt.close(fig)

    # 4. Đánh đổi Precision / Recall / F1 theo ngưỡng quyết định
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(thr_df["threshold"], thr_df["precision"], marker="o", label="Precision")
    ax.plot(thr_df["threshold"], thr_df["recall"], marker="s", label="Recall")
    ax.plot(thr_df["threshold"], thr_df["f1"], marker="^", lw=2.2, label="F1-Score")
    ax.axvline(best_thr, color="crimson", linestyle="--", label=f"Ngưỡng tối ưu F1 = {best_thr:.2f}")
    ax.set_xlabel("Ngưỡng xác suất (Threshold)")
    ax.set_ylabel("Giá trị chỉ số")
    ax.set_title(f"Tinh chỉnh ngưỡng quyết định - {best_name}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(outdir / "04_threshold_tradeoff.png", dpi=180)
    plt.close(fig)

    # 5. Mức độ quan trọng của đặc trưng (Feature Importance)
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    if hasattr(best_model, "feature_importances_"):
        importances = best_model.feature_importances_
        imp_xlabel = "Trọng số quan trọng (Gini / Split)"
    elif isinstance(best_model, Pipeline) and hasattr(best_model.named_steps["clf"], "coef_"):
        importances = np.abs(best_model.named_steps["clf"].coef_[0])
        imp_xlabel = "Độ lớn hệ số chuẩn hóa |coef|"
    else:
        perm = permutation_importance(
            best_model,
            X_test,
            y_test,
            scoring="neg_log_loss",
            n_repeats=5,
            random_state=random_state,
            n_jobs=-1,
        )
        importances = np.maximum(perm.importances_mean, 0.0)
        imp_xlabel = "Permutation Importance (suy giảm Log-Loss)"
    order = np.argsort(importances)[-12:]
    ax.barh([feature_cols[i] for i in order], importances[order], color="#0F766E")
    ax.set_xlabel(imp_xlabel)
    ax.set_title(f"Top 12 đặc trưng quan trọng nhất\n({best_name})", fontsize=11)
    fig.tight_layout()
    fig.savefig(outdir / "05_feature_importance.png", dpi=180)
    plt.close(fig)

    # 6. Biểu đồ hiệu chuẩn xác suất (Calibration Curve)
    fig, ax = plt.subplots(figsize=(6.5, 5))
    prob_true, prob_pred = calibration_curve(y_test, best_prob, n_bins=10, strategy="uniform")
    ax.plot(prob_pred, prob_true, marker="o", lw=2, color="#1B2A41", label=best_name)
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Hiệu chuẩn lý tưởng")
    ax.set_xlabel("Xác suất dự báo trung bình")
    ax.set_ylabel("Tỷ lệ gian lận thực tế")
    ax.set_title("Đường cong hiệu chuẩn xác suất dự báo")
    ax.legend()
    fig.tight_layout()
    fig.savefig(outdir / "06_probability_calibration.png", dpi=180)
    plt.close(fig)


# =============================================================================
# KHỐI F: ĐỒ THỊ GIAO DỊCH & PHÂN TÍCH MẠNG XÃ HỘI (CHƯƠNG 5.3 - 5.4)
# =============================================================================
def analyze_transaction_graph(df: pd.DataFrame, outdir: Path) -> dict[str, Any]:
    print("[5/6] Đang xây dựng đồ thị giao dịch có hướng (NetworkX) và phân tích cộng đồng...")
    # Tập trung vào các giao dịch gian lận + vùng lân cận 1-hop trên TRANSFER & CASH_OUT
    risk_df = df[df["type"].isin(["TRANSFER", "CASH_OUT"])]
    fraud_edges = risk_df[risk_df["isFraud"] == 1]
    fraud_accounts = set(fraud_edges["nameOrig"]).union(set(fraud_edges["nameDest"]))

    sub_df = risk_df[
        risk_df["nameOrig"].isin(fraud_accounts) | risk_df["nameDest"].isin(fraud_accounts)
    ].copy()

    G = nx.DiGraph()
    edge_agg = (
        sub_df.groupby(["nameOrig", "nameDest"], observed=True)
        .agg(total_amount=("amount", "sum"), tx_count=("amount", "count"), fraud_tx=("isFraud", "sum"))
        .reset_index()
    )
    for row in edge_agg.itertuples(index=False):
        G.add_edge(
            row.nameOrig,
            row.nameDest,
            weight=float(row.total_amount),
            tx_count=int(row.tx_count),
            fraud_tx=int(row.fraud_tx),
        )

    n_nodes = G.number_of_nodes()
    n_edges = G.number_of_edges()
    density = nx.density(G) if n_nodes > 1 else 0.0
    weak_cc = nx.number_weakly_connected_components(G)
    strong_cc = nx.number_strongly_connected_components(G)

    # Centrality & PageRank
    in_deg = dict(G.in_degree())
    out_deg = dict(G.out_degree())
    pagerank = nx.pagerank(G, weight="weight") if n_nodes > 0 else {}

    # Tính Closeness, Betweenness và Louvain trên thành phần liên thông lớn nhất (hoặc subgraph giới hạn)
    U = G.to_undirected()
    avg_clustering = nx.average_clustering(U) if n_nodes > 0 else 0.0
    communities = nx.community.louvain_communities(U, weight="weight", seed=42) if n_nodes > 0 else []
    modularity_q = nx.community.modularity(U, communities, weight="weight") if communities else 0.0

    # Tính Betweenness xấp xỉ k=min(200, n_nodes) để đảm bảo hiệu năng
    k_sample = min(200, n_nodes) if n_nodes > 0 else None
    betweenness = nx.betweenness_centrality(G, k=k_sample, seed=42) if n_nodes > 0 else {}
    closeness = {}
    if n_nodes > 0:
        largest_cc_nodes = max(nx.weakly_connected_components(G), key=len)
        sub_lcc = G.subgraph(largest_cc_nodes)
        closeness = nx.closeness_centrality(sub_lcc)

    node_rows = []
    for node in G.nodes():
        node_rows.append(
            {
                "account": node,
                "in_degree": in_deg.get(node, 0),
                "out_degree": out_deg.get(node, 0),
                "pagerank": round(float(pagerank.get(node, 0.0)), 6),
                "betweenness": round(float(betweenness.get(node, 0.0)), 6),
                "closeness_lcc": round(float(closeness.get(node, 0.0)), 6),
            }
        )
    node_df = pd.DataFrame(node_rows).sort_values(
        ["pagerank", "in_degree", "account"], ascending=[False, False, True]
    )
    node_df.head(50).to_csv(outdir / "top_suspicious_accounts.csv", index=False)

    bridge_df = node_df[(node_df["in_degree"] > 0) & (node_df["out_degree"] > 0)].copy()
    if not bridge_df.empty:
        bridge_df["total_degree"] = bridge_df["in_degree"] + bridge_df["out_degree"]
        bridge_df = bridge_df.sort_values(
            ["total_degree", "pagerank", "account"], ascending=[False, False, True]
        ).drop(columns=["total_degree"])
    bridge_df.to_csv(outdir / "bridge_accounts.csv", index=False)

    # Vẽ đồ thị con quanh các tài khoản trọng yếu (Top PageRank hubs + nút cầu nối) kèm cạnh lân cận 1-hop
    if n_nodes > 0:
        top_hubs = node_df.head(3)["account"].tolist()
        bridge_nodes = [n for n in G.nodes() if in_deg.get(n, 0) > 0 and out_deg.get(n, 0) > 0]
        bridge_nodes = sorted(
            bridge_nodes,
            key=lambda n: (in_deg.get(n, 0) + out_deg.get(n, 0), pagerank.get(n, 0.0), n),
            reverse=True,
        )[:3]
        seed_nodes = list(dict.fromkeys(top_hubs + bridge_nodes))

        sub_nodes = set(seed_nodes)
        for s in seed_nodes:
            neighbors = sorted(set(list(G.predecessors(s)) + list(G.successors(s))))
            # Ưu tiên giữ toàn bộ cạnh gian lận và tối đa 18 láng giềng trọng số cao nhất mỗi cụm để trực quan rõ ràng
            neighbors_sorted = sorted(
                neighbors,
                key=lambda nb: (
                    (G[nb][s]["fraud_tx"] if G.has_edge(nb, s) else 0)
                    + (G[s][nb]["fraud_tx"] if G.has_edge(s, nb) else 0),
                    (G[nb][s]["weight"] if G.has_edge(nb, s) else 0.0)
                    + (G[s][nb]["weight"] if G.has_edge(s, nb) else 0.0),
                    nb,
                ),
                reverse=True,
            )
            sub_nodes.update(neighbors_sorted[:18])

        H = G.subgraph(sub_nodes)
        fig, ax = plt.subplots(figsize=(10.5, 7.2))
        pos: dict[Any, np.ndarray] = {}
        seed_rank = {s: idx for idx, s in enumerate(seed_nodes)}
        comps = sorted(
            nx.weakly_connected_components(H),
            key=lambda comp: (
                min((seed_rank[s] for s in comp if s in seed_rank), default=999),
                -len(comp),
                min(comp),
            ),
        )
        n_cols_grid = 3
        for c_idx, comp_nodes in enumerate(comps):
            row_i = c_idx // n_cols_grid
            col_i = c_idx % n_cols_grid
            cx = col_i * 4.2
            cy = -row_i * 4.0
            comp_sub = H.subgraph(comp_nodes)
            seeds_in_comp = [s for s in seed_nodes if s in comp_sub]
            if len(seeds_in_comp) == 1 and comp_sub.number_of_nodes() > 1:
                center = seeds_in_comp[0]
                pos[center] = np.array([cx, cy])
                others = sorted(n for n in comp_sub.nodes() if n != center)
                angles = np.linspace(0, 2 * np.pi, len(others), endpoint=False)
                for ang, nb in zip(angles, others):
                    rad = 1.45 if H.has_edge(center, nb) else 1.25
                    pos[nb] = np.array([cx + rad * np.cos(ang), cy + rad * np.sin(ang)])
            else:
                local_pos = nx.spring_layout(comp_sub, k=0.9, seed=42)
                for n, xy in local_pos.items():
                    pos[n] = np.array([cx + xy[0] * 1.35, cy + xy[1] * 1.35])

        node_colors = []
        node_sizes = []
        for n in H.nodes():
            if n in bridge_nodes:
                node_colors.append("#D97706")  # Cam: nút cầu nối (vừa nhận vừa chuyển)
                node_sizes.append(620)
            elif n in top_hubs:
                node_colors.append("#DC2626")  # Đỏ: đỉnh tập kết PageRank cao nhất
                node_sizes.append(720)
            else:
                node_colors.append("#0F766E")  # Xanh ngọc: tài khoản lân cận
                node_sizes.append(160)

        fraud_edge_list = [(u, v) for u, v, d in H.edges(data=True) if d.get("fraud_tx", 0) > 0]
        normal_edge_list = [(u, v) for u, v, d in H.edges(data=True) if d.get("fraud_tx", 0) == 0]

        nx.draw_networkx_edges(
            H, pos=pos, edgelist=normal_edge_list, ax=ax,
            edge_color="#94A3B8", alpha=0.75, arrows=True, arrowsize=11, width=1.1,
            node_size=node_sizes,
        )
        nx.draw_networkx_edges(
            H, pos=pos, edgelist=fraud_edge_list, ax=ax,
            edge_color="#DC2626", alpha=0.95, arrows=True, arrowsize=14, width=2.2,
            node_size=node_sizes,
        )
        nx.draw_networkx_nodes(
            H, pos=pos, ax=ax, node_size=node_sizes, node_color=node_colors,
            edgecolors="#FFFFFF", linewidths=1.0, alpha=0.95,
        )

        label_pos = {n: np.array([pos[n][0], pos[n][1] - 0.35]) for n in seed_nodes if n in H}
        labels = {n: f"{n}\n(in={in_deg.get(n,0)}, out={out_deg.get(n,0)})" for n in seed_nodes if n in H}
        nx.draw_networkx_labels(
            H, pos=label_pos, labels=labels, font_size=7.5, font_weight="bold",
            bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "edgecolor": "#CBD5E1", "alpha": 0.9},
            ax=ax,
        )

        from matplotlib.lines import Line2D
        legend_elems = [
            Line2D([0], [0], marker="o", color="w", label="Top PageRank Hub (Money Mule)", markerfacecolor="#DC2626", markersize=9),
            Line2D([0], [0], marker="o", color="w", label="Nút cầu nối (In>0 & Out>0)", markerfacecolor="#D97706", markersize=8),
            Line2D([0], [0], marker="o", color="w", label="Tài khoản lân cận 1-hop", markerfacecolor="#0F766E", markersize=7),
            Line2D([0], [0], color="#DC2626", lw=2.0, label="Giao dịch gian lận (isFraud=1)"),
            Line2D([0], [0], color="#94A3B8", lw=1.2, label="Giao dịch liên kết 1-hop"),
        ]
        ax.legend(handles=legend_elems, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=3, fontsize=8.5, frameon=True)
        ax.set_title("Đồ thị con các cụm tài khoản trọng yếu (Top PageRank & Cầu nối dòng tiền)", fontsize=11.5, pad=10)
        ax.margins(0.12)
        ax.axis("off")
        fig.tight_layout()
        fig.savefig(outdir / "07_fraud_network_subgraph.png", dpi=180, bbox_inches="tight")
        plt.close(fig)

    graph_summary = {
        "subgraph_nodes": n_nodes,
        "subgraph_edges": n_edges,
        "density": round(float(density), 6),
        "weakly_connected_components": int(weak_cc),
        "strongly_connected_components": int(strong_cc),
        "average_clustering_undirected": round(float(avg_clustering), 6),
        "louvain_num_communities": int(len(communities)),
        "louvain_modularity_Q": round(float(modularity_q), 4),
    }
    with open(outdir / "graph_metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(graph_summary, f, ensure_ascii=False, indent=2)

    return graph_summary


def _configure_console() -> bool:
    """Đảm bảo xuất UTF-8 trên Windows và bật màu ANSI nếu terminal hỗ trợ."""
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    if not sys.stdout.isatty() or os.environ.get("NO_COLOR") is not None:
        return False

    if os.name == "nt":
        try:
            kernel32 = ctypes.windll.kernel32
            handle = kernel32.GetStdHandle(-11)  # STD_OUTPUT_HANDLE
            mode = ctypes.c_uint32()
            if kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
                kernel32.SetConsoleMode(handle, mode.value | 0x0004)  # ENABLE_VIRTUAL_TERMINAL_PROCESSING
                return True
        except Exception:
            return False
    return True


def _paint(text: str, code: str, use_color: bool) -> str:
    return f"\033[{code}m{text}\033[0m" if use_color else text


def _truncate(text: str, max_len: int) -> str:
    if len(text) <= max_len:
        return text
    return text[: max_len - 3] + "..."


def _format_table(
    headers: list[str],
    rows: list[list[str]],
    alignments: list[str] | None = None,
    use_color: bool = False,
    highlight_row: int | None = None,
) -> str:
    """Tạo bảng khung Unicode căn lề chuẩn và giữ độ rộng an toàn cho terminal."""
    n_cols = len(headers)
    aligns = alignments or ["<"] * n_cols
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))

    def _hline(left: str, mid: str, right: str) -> str:
        line = left + mid.join("─" * (w + 2) for w in widths) + right
        return _paint(line, "90", use_color)

    sep_bar = _paint("│", "90", use_color)

    def _render_row(cells: list[str], color_code: str | None = None) -> str:
        formatted = []
        for i, cell in enumerate(cells):
            padded = f"{cell:{aligns[i]}{widths[i]}}"
            if color_code:
                padded = _paint(padded, color_code, use_color)
            formatted.append(f" {padded} ")
        return sep_bar + sep_bar.join(formatted) + sep_bar

    lines = [_hline("┌", "┬", "┐"), _render_row(headers, "1;36"), _hline("├", "┼", "┤")]
    for idx, row in enumerate(rows):
        row_color = "1;32" if highlight_row == idx else None
        lines.append(_render_row(row, row_color))
    lines.append(_hline("└", "┴", "┘"))
    return "\n".join(lines)


def _print_section(title: str, use_color: bool) -> None:
    print()
    print(_paint(f"▸ {title}", "1;33", use_color))


def print_pipeline_banner(
    csv_path: Path,
    outdir: Path,
    train_cutoff_step: int,
    sample_rows: int,
    use_color: bool,
) -> None:
    """In khung thông tin khởi chạy pipeline ở đầu phiên thực thi."""
    width = 76
    top = "╔" + "═" * width + "╗"
    bot = "╚" + "═" * width + "╝"
    title = "PIPELINE PHÁT HIỆN GIAO DỊCH GIAN LẬN VÍ ĐIỆN TỬ (PAYSIM — ĐỀ 4)"
    mode_label = f"Mẫu thử {sample_rows:,} dòng đầu" if sample_rows > 0 else "Toàn bộ tập dữ liệu"

    print(_paint(top, "36", use_color))
    print(_paint("║", "36", use_color) + _paint(f"{title:^{width}}", "1;37", use_color) + _paint("║", "36", use_color))
    print(_paint("╠" + "═" * width + "╣", "36", use_color))
    meta_lines = [
        f"Dữ liệu đầu vào : {_truncate(str(csv_path), width - 20)}",
        f"Thư mục kết quả : {_truncate(str(outdir.resolve()), width - 20)}",
        f"Chế độ chạy     : {mode_label} | Mốc chia thời gian: step <= {train_cutoff_step}",
    ]
    for line in meta_lines:
        clean_line = _truncate(line, width - 2)
        print(_paint("║", "36", use_color) + f" {clean_line:<{width - 1}}" + _paint("║", "36", use_color))
    print(_paint(bot, "36", use_color))


def print_pipeline_summary(
    eda: dict[str, Any],
    split_meta: dict[str, Any],
    fraud_rules: pd.DataFrame,
    results_df: pd.DataFrame,
    best_name: str,
    graph_summary: dict[str, Any],
    outdir: Path,
    elapsed_sec: float,
    use_color: bool,
) -> None:
    """Trình bày toàn bộ kết quả pipeline theo từng khối bảng rõ ràng trên terminal."""
    summary = eda["summary"]
    by_type = eda["by_type"]
    amt = summary["amount_stats"]

    print()
    bar = "═" * 78
    print(_paint(bar, "32", use_color))
    print(_paint("  [6/6] HOÀN TẤT PIPELINE! TỔNG HỢP KẾT QUẢ THỰC NGHIỆM", "1;32", use_color))
    print(_paint(bar, "32", use_color))

    # 1. Tổng quan dữ liệu & chia tập
    _print_section("1. Tổng quan Dữ liệu & Chia tập theo Thời gian (Khối B & C)", use_color)
    n_rows = summary["n_rows"]
    fraud_cnt = summary["fraud_count"]
    flagged_cnt = summary["isFlaggedFraud_count"]
    flagged_rate = (flagged_cnt / max(fraud_cnt, 1)) * 100.0
    pca_cum = split_meta["pca_cumulative_variance_top8"] * 100.0
    overview_rows = [
        ["Quy mô dữ liệu gốc", f"{n_rows:,} dòng × {summary['n_cols']} cột (step {summary['step_min']} → {summary['step_max']})"],
        ["Gian lận (isFraud = 1)", f"{fraud_cnt:,} giao dịch ({summary['fraud_rate_pct']:.4f}%) | Hợp lệ: {summary['legit_count']:,}"],
        ["Baseline cũ (isFlaggedFraud)", f"{flagged_cnt:,} cảnh báo đúng / {fraud_cnt:,} ({flagged_rate:.2f}%)"],
        ["Ngoại lai Amount (IQR)", f"{amt['iqr_outliers_count']:,} giao dịch > {amt['iqr_upper_fence']:,.2f} (giữ nguyên)"],
        ["Miền rủi ro (TRANSFER/CASH_OUT)", f"{split_meta['filtered_rows']:,} giao dịch (100% gian lận)"],
        [
            f"Tập Train / Test (cutoff={split_meta['train_cutoff_step']})",
            f"Train: {split_meta['train_rows']:,} ({split_meta['train_fraud']:,} fraud) | Test: {split_meta['test_rows']:,} ({split_meta['test_fraud']:,} fraud)",
        ],
        ["Phương sai tích lũy PCA (8 PC)", f"{pca_cum:.2f}%"],
    ]
    print(_format_table(["Hạng mục kiểm định", "Giá trị thực nghiệm"], overview_rows, ["<", "<"], use_color))

    # 2. Phân bố theo loại giao dịch
    _print_section("2. Phân bố Gian lận theo Loại Giao dịch (EDA)", use_color)
    type_rows = []
    for row in by_type.itertuples(index=False):
        type_rows.append(
            [
                str(row.type),
                f"{int(row.total_tx):,}",
                f"{int(row.fraud_tx):,}",
                f"{float(row.fraud_rate_pct):.4f}%",
                f"{float(row.mean_amount):,.0f}",
                f"{float(row.median_amount):,.0f}",
                f"{float(row.max_amount):,.0f}",
            ]
        )
    print(
        _format_table(
            ["Loại GD", "Tổng GD", "Gian lận", "Tỷ lệ", "Trung bình", "Trung vị", "Lớn nhất"],
            type_rows,
            ["<", ">", ">", ">", ">", ">", ">"],
            use_color,
        )
    )

    # 3. Luật kết hợp FP-Growth
    _print_section("3. Top 5 Luật Kết hợp Cảnh báo Gian lận — FP-Growth (Khối D)", use_color)
    if not fraud_rules.empty:
        rule_rows = []
        for idx, row in enumerate(fraud_rules.head(5).itertuples(index=False), start=1):
            rule_rows.append(
                [
                    str(idx),
                    _truncate(str(row.antecedents), 48),
                    f"{float(row.support):.4f}",
                    f"{float(row.confidence):.4f}",
                    f"{float(row.lift):.2f}",
                ]
            )
        print(
            _format_table(
                ["#", "Tổ hợp tín hiệu rủi ro (→ IS_FRAUD)", "Support", "Conf.", "Lift"],
                rule_rows,
                [">", "<", ">", ">", ">"],
                use_color,
                highlight_row=0,
            )
        )
    else:
        print("  (Không có luật thỏa ngưỡng min_support / min_lift hoặc thiếu mlxtend.)")

    # 4. So sánh 4 mô hình phân lớp
    _print_section("4. So sánh Hiệu năng 4 Mô hình Phân lớp Mất cân bằng (Khối E)", use_color)
    model_rows = []
    for row in results_df.to_dict("records"):
        badge = "★ Dẫn đầu" if str(row["model"]) == best_name else ""
        model_rows.append(
            [
                str(row["model"]),
                f"{float(row['precision_at_0.5']):.4f}",
                f"{float(row['recall_at_0.5']):.4f}",
                f"{float(row['f1_at_0.5']):.4f}",
                f"{float(row['roc_auc']):.4f}",
                f"{float(row['pr_auc']):.4f}",
                badge,
            ]
        )
    print(
        _format_table(
            ["Mô hình", "Prec@0.5", "Rec@0.5", "F1@0.5", "ROC-AUC", "PR-AUC", "Đánh giá"],
            model_rows,
            ["<", ">", ">", ">", ">", ">", "<"],
            use_color,
            highlight_row=0,
        )
    )

    thr_path = outdir / "threshold_tuning.csv"
    if thr_path.exists():
        thr_df = pd.read_csv(thr_path)
        if not thr_df.empty:
            best_thr_row = thr_df.sort_values("f1", ascending=False).iloc[0]
            print(
                f"  • Ngưỡng tối ưu ({best_name}): threshold = {best_thr_row['threshold']:.2f} "
                f"| Precision = {best_thr_row['precision']:.4f} | Recall = {best_thr_row['recall']:.4f} "
                f"| F1 = {best_thr_row['f1']:.4f} "
                f"(TP={int(best_thr_row['tp']):,}, FP={int(best_thr_row['fp']):,}, FN={int(best_thr_row['fn']):,})"
            )

    # 5. Đồ thị giao dịch & Top tài khoản nghi vấn
    _print_section("5. Phân tích Đồ thị Giao dịch & Cộng đồng Louvain (Khối F)", use_color)
    graph_rows = [
        ["Số đỉnh |V| (tài khoản trong mạng con 1-hop)", f"{graph_summary['subgraph_nodes']:,}"],
        ["Số cạnh có hướng |E|", f"{graph_summary['subgraph_edges']:,}"],
        ["Mật độ đồ thị (Density)", f"{graph_summary['density']:.6f}"],
        ["Thành phần liên thông yếu (Weak CC)", f"{graph_summary['weakly_connected_components']:,}"],
        ["Thành phần liên thông mạnh (Strong CC)", f"{graph_summary['strongly_connected_components']:,}"],
        ["Hệ số phân cụm trung bình (Clustering)", f"{graph_summary['average_clustering_undirected']:.6f}"],
        ["Số cộng đồng Louvain", f"{graph_summary['louvain_num_communities']:,}"],
        ["Chỉ số cấu trúc cộng đồng (Modularity Q)", f"{graph_summary['louvain_modularity_Q']:.4f}"],
    ]
    print(_format_table(["Chỉ số mạng lưới", "Giá trị thực nghiệm"], graph_rows, ["<", ">"], use_color))

    top_acc_path = outdir / "top_suspicious_accounts.csv"
    if top_acc_path.exists():
        top_acc_df = pd.read_csv(top_acc_path).head(5)
        if not top_acc_df.empty:
            print(_paint("\n  Top 5 tài khoản tập kết dòng tiền (PageRank cao nhất):", "1;37", use_color))
            acc_rows = [
                [
                    str(r.account),
                    f"{int(r.in_degree):,}",
                    f"{int(r.out_degree):,}",
                    f"{float(r.pagerank):.6f}",
                    f"{float(r.betweenness):.6f}",
                    f"{float(r.closeness_lcc):.6f}",
                ]
                for r in top_acc_df.itertuples(index=False)
            ]
            print(
                _format_table(
                    ["Tài khoản", "In-deg", "Out-deg", "PageRank", "Betweenness", "Closeness LCC"],
                    acc_rows,
                    ["<", ">", ">", ">", ">", ">"],
                    use_color,
                )
            )

    # 6. Tệp đầu ra & thời gian
    _print_section("6. Đầu ra & Thời gian Thực thi", use_color)
    png_count = len(list(outdir.glob("*.png")))
    data_count = len(list(outdir.glob("*.csv"))) + len(list(outdir.glob("*.json")))
    print(f"  • Thư mục lưu kết quả : {outdir.resolve()}")
    print(f"  • Tệp đã xuất         : {data_count} bảng số liệu (CSV/JSON) + {png_count} biểu đồ (PNG)")
    print(f"  • Tổng thời gian chạy : {elapsed_sec:.1f} giây")
    print(_paint(bar, "32", use_color))


def main() -> None:
    use_color = _configure_console()
    args = parse_args()
    csv_path = Path(args.data)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    t_start = time.perf_counter()
    print_pipeline_banner(csv_path, outdir, args.train_cutoff_step, args.sample_rows, use_color)

    df, eda = load_and_audit_data(csv_path, sample_rows=args.sample_rows)
    with open(outdir / "eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(eda["summary"], f, ensure_ascii=False, indent=2)
    eda["by_type"].to_csv(outdir / "eda_by_type.csv", index=False)
    generate_eda_charts(df, eda["by_type"], outdir)

    train_df, test_df, feature_cols, split_meta = engineer_features_and_split(
        df, train_cutoff_step=args.train_cutoff_step
    )
    with open(outdir / "split_and_pca_summary.json", "w", encoding="utf-8") as f:
        json.dump(split_meta, f, ensure_ascii=False, indent=2)

    fraud_rules = mine_association_rules(train_df, outdir)
    results_df, best_name, _ = train_and_evaluate_models(
        train_df, test_df, feature_cols, outdir, random_state=args.random_state
    )
    graph_summary = analyze_transaction_graph(df, outdir)

    elapsed_sec = time.perf_counter() - t_start
    print_pipeline_summary(
        eda=eda,
        split_meta=split_meta,
        fraud_rules=fraud_rules,
        results_df=results_df,
        best_name=best_name,
        graph_summary=graph_summary,
        outdir=outdir,
        elapsed_sec=elapsed_sec,
        use_color=use_color,
    )


if __name__ == "__main__":
    main()
