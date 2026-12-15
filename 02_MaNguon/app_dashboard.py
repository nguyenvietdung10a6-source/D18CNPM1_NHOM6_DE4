#!/usr/bin/env python3
"""
Dashboard UI tương tác (Khối G) — Đề 4: Phát hiện giao dịch gian lận ví điện tử (PaySim)
Học phần: Phân tích và trực quan hóa dữ liệu (004759) — Trường Đại học Điện lực

Khởi chạy nhanh (không cần tải lại tệp CSV 493 MB):
  python 02_MaNguon/app_dashboard.py
Hoặc chỉ định thư mục kết quả & cổng:
  python 02_MaNguon/app_dashboard.py --outdir outputs_paysim --port 8501
"""

from __future__ import annotations

import argparse
import json
import math
import os
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 4))

import joblib
import numpy as np
import pandas as pd


DEFAULT_FEATURE_COLS = [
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


def load_dashboard_bundle(outdir: Path) -> dict[str, Any]:
    """Đọc toàn bộ bảng số liệu, mô hình đã huấn luyện và danh sách biểu đồ từ outputs_paysim."""
    def _read_json(name: str, default: Any) -> Any:
        p = outdir / name
        if not p.is_file():
            return default
        return json.loads(p.read_text(encoding="utf-8"))

    def _read_csv_records(name: str) -> list[dict[str, Any]]:
        p = outdir / name
        if not p.is_file():
            return []
        df = pd.read_csv(p)
        return df.where(pd.notna(df), None).to_dict(orient="records")

    model_bundle = None
    model_path = outdir / "best_model.joblib"
    if model_path.is_file():
        model_bundle = joblib.load(model_path)

    charts = sorted(p.name for p in outdir.glob("*.png"))
    suspicious_accounts = _read_csv_records("top_suspicious_accounts.csv")
    bridge_accounts = _read_csv_records("bridge_accounts.csv")
    combined_accounts: list[dict[str, Any]] = []
    seen_accounts: set[str] = set()
    for row in suspicious_accounts + bridge_accounts:
        acc = str(row.get("account", ""))
        if acc and acc not in seen_accounts:
            seen_accounts.add(acc)
            combined_accounts.append(row)
    account_lookup = {str(r["account"]): r for r in combined_accounts if r.get("account")}
    split_and_pca = _read_json("split_and_pca_summary.json", {})

    return {
        "eda_summary": _read_json("eda_summary.json", {}),
        "eda_by_type": _read_csv_records("eda_by_type.csv"),
        "eda_by_hour": _read_csv_records("eda_by_hour.csv"),
        "split_and_pca": split_and_pca,
        "association_rules": _read_csv_records("association_rules.csv"),
        "model_comparison": _read_csv_records("model_comparison.csv"),
        "threshold_tuning": _read_csv_records("threshold_tuning.csv"),
        "graph_metrics": _read_json("graph_metrics_summary.json", {}),
        "top_suspicious_accounts": suspicious_accounts,
        "bridge_accounts": bridge_accounts,
        "all_watchlist_accounts": combined_accounts,
        "charts": charts,
        "model_info": {
            "loaded": model_bundle is not None,
            "model_name": model_bundle["model_name"] if model_bundle else "HistGradientBoosting_Balanced (Chưa có joblib)",
            "best_threshold": float(model_bundle["best_threshold"]) if model_bundle else 0.45,
            "feature_cols": list(model_bundle["feature_cols"]) if model_bundle else DEFAULT_FEATURE_COLS,
            "high_amount_top10pct_threshold": float(split_and_pca.get("high_amount_top10pct_threshold", 545074.25)),
        },
        "_model_bundle": model_bundle,
        "_account_lookup": account_lookup,
    }


def score_transaction(payload: dict[str, Any], bundle: dict[str, Any]) -> dict[str, Any]:
    """Tính 17 đặc trưng, suy luận mô hình và phân tầng kiểm soát 3 tầng (Khối D, E, F, G)."""
    tx_type = str(payload.get("type", "TRANSFER")).upper()
    amount = max(0.0, float(payload.get("amount", 0.0)))
    hour_of_day = int(payload.get("hour_of_day", 0)) % 24
    oldbalance_org = max(0.0, float(payload.get("oldbalanceOrg", 0.0)))
    newbalance_orig = max(0.0, float(payload.get("newbalanceOrig", 0.0)))
    oldbalance_dest = max(0.0, float(payload.get("oldbalanceDest", 0.0)))
    newbalance_dest = max(0.0, float(payload.get("newbalanceDest", 0.0)))
    orig_tx_past = max(0, int(payload.get("orig_tx_count_past", 0)))
    dest_tx_past = max(0, int(payload.get("dest_tx_count_past", 0)))
    orig_out_deg = max(0, int(payload.get("orig_out_degree", 1)))
    dest_in_deg = max(0, int(payload.get("dest_in_degree", 1)))
    name_dest = str(payload.get("nameDest", "")).strip()
    threshold = float(payload.get("threshold", bundle["model_info"]["best_threshold"]))

    is_night_hour = 1 if 0 <= hour_of_day <= 5 else 0
    is_transfer = 1 if tx_type == "TRANSFER" else 0
    log_amount = math.log1p(amount)
    error_balance_orig = (newbalance_orig + amount) - oldbalance_org
    error_balance_dest = (oldbalance_dest + amount) - newbalance_dest
    orig_drained = 1 if (oldbalance_org > 0 and newbalance_orig == 0) else 0
    dest_zero_after = 1 if (amount > 0 and newbalance_dest == 0) else 0
    amount_to_oldbal_orig = amount / (oldbalance_org + 1e-5)

    features = {
        "hour_of_day": hour_of_day,
        "is_night_hour": is_night_hour,
        "is_transfer": is_transfer,
        "log_amount": round(log_amount, 4),
        "oldbalanceOrg": oldbalance_org,
        "newbalanceOrig": newbalance_orig,
        "oldbalanceDest": oldbalance_dest,
        "newbalanceDest": newbalance_dest,
        "error_balance_orig": round(error_balance_orig, 2),
        "error_balance_dest": round(error_balance_dest, 2),
        "orig_drained": orig_drained,
        "dest_zero_after": dest_zero_after,
        "amount_to_oldbal_orig": round(amount_to_oldbal_orig, 4),
        "orig_tx_count_past": orig_tx_past,
        "dest_tx_count_past": dest_tx_past,
        "orig_out_degree": orig_out_deg,
        "dest_in_degree": dest_in_deg,
    }

    model_bundle = bundle.get("_model_bundle")
    if model_bundle is not None:
        feat_cols = model_bundle["feature_cols"]
        x_vec = np.array([[float(features[c]) for c in feat_cols]], dtype=np.float32)
        prob = float(model_bundle["model"].predict_proba(x_vec)[0, 1])
        model_source = model_bundle["model_name"]
    else:
        # Dự phòng nếu chưa chạy train để sinh best_model.joblib
        heuristic = 0.05 + 0.45 * orig_drained + 0.25 * (abs(error_balance_orig) < 1e-3 and amount > 0) + 0.15 * dest_zero_after
        prob = min(0.999, heuristic)
        model_source = "Heuristic dự phòng (chưa có best_model.joblib)"

    # Kiểm tra các tín hiệu luật kết hợp FP-Growth (Khối D) theo ngưỡng Top 10% thực tế từ tập train
    high_amt_thr = float(bundle.get("model_info", {}).get("high_amount_top10pct_threshold", 545074.25))
    matched_rules: list[dict[str, Any]] = []
    if dest_zero_after and orig_drained and amount >= high_amt_thr:
        matched_rules.append({
            "rule": "{DEST_ZERO_AFTER, HIGH_AMOUNT_TOP10PCT, ORIG_DRAINED} ⇒ IS_FRAUD",
            "confidence": "99.64%",
            "lift": "8.59",
        })
    if dest_zero_after and orig_drained and is_transfer:
        matched_rules.append({
            "rule": "{DEST_ZERO_AFTER, ORIG_DRAINED, TYPE_TRANSFER} ⇒ IS_FRAUD",
            "confidence": "99.59%",
            "lift": "8.59",
        })
    if is_night_hour and orig_drained:
        matched_rules.append({
            "rule": "{NIGHT_HOUR_0_5, ORIG_DRAINED} ⇒ IS_FRAUD",
            "confidence": "90.60%",
            "lift": "7.81",
        })
    if amount >= high_amt_thr and orig_drained and not is_transfer:
        matched_rules.append({
            "rule": "{HIGH_AMOUNT_TOP10PCT, ORIG_DRAINED, TYPE_CASH_OUT} ⇒ IS_FRAUD",
            "confidence": "82.30%",
            "lift": "7.10",
        })

    # Kiểm tra danh sách theo dõi đồ thị (Khối F)
    graph_match = bundle.get("_account_lookup", {}).get(name_dest) if name_dest else None

    # Quy trình kiểm soát 3 tầng (Khối G.2)
    is_fraud_pred = prob >= threshold
    if graph_match is not None and (prob >= 0.35 or matched_rules):
        tier = "Tầng 3 — Điều tra mạng lưới (Graph Watchlist)"
        tier_level = "tier3"
        action = "Tài khoản đích nằm trong Top PageRank Money Mule. Tạm giữ giao dịch và rà soát đồng bộ cả cộng đồng Louvain liên đới."
    elif prob >= 0.85 or (prob >= threshold and orig_drained == 1):
        tier = "Tầng 2 — Tạm khóa tự động (Auto-Hold)"
        tier_level = "tier2"
        action = "Tạm giữ lệnh chuyển/rút tiền, gửi cảnh báo khẩn cho chủ ví và chuyển hàng đợi thẩm định ưu tiên."
    elif prob >= 0.35 or matched_rules:
        tier = "Tầng 1 — Xác thực mạnh (Step-up Auth)"
        tier_level = "tier1"
        action = "Yêu cầu xác thực OTP / sinh trắc học bổ sung và trì hoãn giải ngân 2–5 phút để ngăn rút cạn ví tự động."
    else:
        tier = "Thông qua — Giao dịch hợp lệ"
        tier_level = "safe"
        action = "Xác suất rủi ro thấp, không khớp tổ hợp luật FP-Growth hay nút Money Mule trọng yếu."

    return {
        "probability": round(prob, 6),
        "threshold": threshold,
        "is_fraud_pred": bool(is_fraud_pred),
        "model_source": model_source,
        "control_tier": tier,
        "tier_level": tier_level,
        "recommended_action": action,
        "matched_rules": matched_rules,
        "graph_match": graph_match,
        "computed_features": features,
    }


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>PaySim Fraud Guard — Dashboard Phân tích & Kiểm soát Gian lận (Đề 4)</title>
<style>
  :root {
    --navy: #0F172A;
    --navy-mid: #1B365D;
    --teal: #0F766E;
    --blue: #2563EB;
    --red: #DC2626;
    --amber: #D97706;
    --green: #059669;
    --bg: #F1F5F9;
    --card: #FFFFFF;
    --border: #E2E8F0;
    --text: #1E293B;
    --muted: #64748B;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: "Segoe UI", system-ui, -apple-system, sans-serif;
    background: var(--bg); color: var(--text); line-height: 1.5;
  }
  header {
    background: linear-gradient(135deg, var(--navy) 0%, var(--navy-mid) 100%);
    color: #fff; padding: 18px 28px; box-shadow: 0 2px 10px rgba(15,23,42,0.18);
  }
  .header-row {
    max-width: 1320px; margin: 0 auto; display: flex; flex-wrap: wrap;
    justify-content: space-between; align-items: center; gap: 12px;
  }
  .brand h1 { margin: 0; font-size: 1.35rem; letter-spacing: 0.2px; }
  .brand p { margin: 3px 0 0; font-size: 0.85rem; color: #CBD5E1; }
  .badge-pill {
    background: rgba(255,255,255,0.12); border: 1px solid rgba(255,255,255,0.22);
    padding: 6px 12px; border-radius: 999px; font-size: 0.82rem; color: #E2E8F0;
  }
  .container { max-width: 1320px; margin: 20px auto 40px; padding: 0 20px; }
  .kpi-grid {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 14px; margin-bottom: 18px;
  }
  .kpi-card {
    background: var(--card); border: 1px solid var(--border); border-radius: 10px;
    padding: 14px 16px; box-shadow: 0 1px 3px rgba(15,23,42,0.05);
  }
  .kpi-label { font-size: 0.78rem; text-transform: uppercase; color: var(--muted); font-weight: 600; }
  .kpi-value { font-size: 1.55rem; font-weight: 700; color: var(--navy-mid); margin: 4px 0 2px; }
  .kpi-sub { font-size: 0.82rem; color: var(--muted); }
  .tabs {
    display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 16px;
    border-bottom: 2px solid var(--border); padding-bottom: 10px;
  }
  .tab-btn {
    border: 1px solid var(--border); background: #fff; color: var(--text);
    padding: 9px 16px; border-radius: 8px; cursor: pointer; font-weight: 600;
    font-size: 0.9rem; transition: all 0.15s ease;
  }
  .tab-btn:hover { border-color: var(--navy-mid); color: var(--navy-mid); }
  .tab-btn.active { background: var(--navy-mid); color: #fff; border-color: var(--navy-mid); }
  .tab-panel { display: none; }
  .tab-panel.active { display: block; }
  .grid-2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(420px, 1fr)); gap: 16px; }
  .card {
    background: var(--card); border: 1px solid var(--border); border-radius: 10px;
    padding: 18px; margin-bottom: 16px; box-shadow: 0 1px 3px rgba(15,23,42,0.05);
  }
  .card h2 {
    margin: 0 0 12px; font-size: 1.05rem; color: var(--navy-mid);
    border-bottom: 1px solid var(--border); padding-bottom: 8px;
  }
  .chart-img {
    width: 100%; height: auto; border-radius: 6px; border: 1px solid var(--border);
    background: #fff; display: block;
  }
  .controls {
    display: flex; flex-wrap: wrap; gap: 12px; align-items: center; margin-bottom: 12px;
  }
  input[type="text"], input[type="number"], select {
    padding: 7px 10px; border: 1px solid #CBD5E1; border-radius: 6px;
    font-size: 0.9rem; background: #fff; color: var(--text);
  }
  input[type="range"] { width: 220px; accent-color: var(--teal); }
  .btn {
    background: var(--navy-mid); color: #fff; border: none; padding: 8px 15px;
    border-radius: 6px; cursor: pointer; font-weight: 600; font-size: 0.88rem;
  }
  .btn:hover { background: #152C4E; }
  .btn-outline {
    background: #fff; color: var(--navy-mid); border: 1px solid #CBD5E1;
    padding: 6px 11px; border-radius: 6px; cursor: pointer; font-size: 0.84rem; font-weight: 600;
  }
  .btn-outline:hover { border-color: var(--navy-mid); background: #F8FAFC; }
  table { width: 100%; border-collapse: collapse; font-size: 0.86rem; }
  th, td { padding: 8px 10px; border-bottom: 1px solid var(--border); text-align: left; }
  th { background: #F8FAFC; color: var(--navy-mid); font-weight: 700; position: sticky; top: 0; }
  tr:hover td { background: #F8FAFC; }
  .table-wrap { max-height: 360px; overflow: auto; border: 1px solid var(--border); border-radius: 8px; }
  .tag {
    display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 0.76rem; font-weight: 700;
  }
  .tag-red { background: #FEE2E2; color: #B91C1C; }
  .tag-amber { background: #FEF3C7; color: #B45309; }
  .tag-teal { background: #CCFBF1; color: #0F766E; }
  .tag-blue { background: #DBEAFE; color: #1D4ED8; }
  .cm-grid {
    display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-top: 10px;
  }
  .cm-box {
    padding: 12px; border-radius: 8px; text-align: center; border: 1px solid var(--border);
  }
  .cm-box strong { display: block; font-size: 1.35rem; margin-top: 4px; }
  .form-grid {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 10px;
  }
  .field label { display: block; font-size: 0.8rem; font-weight: 600; color: var(--muted); margin-bottom: 4px; }
  .field input, .field select { width: 100%; }
  .alert-box {
    border-radius: 10px; padding: 14px 16px; border-left: 5px solid var(--teal);
    background: #F8FAFC; margin-top: 12px;
  }
  .alert-box.tier3 { border-left-color: #7C3AED; background: #F5F3FF; }
  .alert-box.tier2 { border-left-color: var(--red); background: #FEF2F2; }
  .alert-box.tier1 { border-left-color: var(--amber); background: #FFFBEB; }
  .alert-box.safe { border-left-color: var(--green); background: #ECFDF5; }
  .chart-pills { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 10px; }
  .chart-pill {
    padding: 6px 10px; border-radius: 6px; border: 1px solid var(--border);
    background: #fff; cursor: pointer; font-size: 0.82rem; font-weight: 600;
  }
  .chart-pill.active { background: var(--teal); color: #fff; border-color: var(--teal); }
  .muted { color: var(--muted); font-size: 0.85rem; }
</style>
</head>
<body>
<header>
  <div class="header-row">
    <div class="brand">
      <h1>PaySim Fraud Guard — Dashboard Phân tích &amp; Kiểm soát Gian lận</h1>
      <p>Đề 4 (Học phần 004759) · Nhóm 6 — D18CNPM1 · Trường Đại học Điện lực</p>
    </div>
    <div class="badge-pill" id="modelBadge">Đang tải dữ liệu mô hình...</div>
  </div>
</header>

<div class="container">
  <div class="kpi-grid" id="kpiGrid"></div>

  <div class="tabs">
    <button class="tab-btn active" data-tab="tab-eda">1. Giám sát EDA &amp; Luật FP-Growth</button>
    <button class="tab-btn" data-tab="tab-cls">2. Phân lớp &amp; Tinh chỉnh Ngưỡng</button>
    <button class="tab-btn" data-tab="tab-graph">3. Đồ thị Mạng lưới &amp; Money Mule</button>
    <button class="tab-btn" data-tab="tab-sim">4. Mô phỏng Chấm điểm &amp; Quy trình 3 tầng</button>
  </div>

  <!-- TAB 1: EDA & FP-GROWTH -->
  <section class="tab-panel active" id="tab-eda">
    <div class="card">
      <h2>Góc nhìn 1: Tổng quan phân bố giao dịch, khung giờ và giá trị (00_eda_overview.png)</h2>
      <img id="imgEda" class="chart-img" src="/charts/00_eda_overview.png" alt="Biểu đồ tổng quan EDA PaySim" />
    </div>
    <div class="grid-2">
      <div class="card">
        <h2>Thống kê gian lận theo loại giao dịch (eda_by_type.csv) &amp; Khung giờ (eda_by_hour.csv)</h2>
        <div class="table-wrap" style="max-height:210px; margin-bottom:14px">
          <table>
            <thead><tr><th>Loại GD</th><th>Tổng GD</th><th>Gian lận</th><th>Tỷ lệ (%)</th><th>Median Amount</th></tr></thead>
            <tbody id="tblByType"></tbody>
          </table>
        </div>
        <div class="controls" style="margin-bottom:8px">
          <strong style="font-size:0.9rem; color:var(--navy-mid)">Khung giờ cao điểm (0h–5h tô nổi bật)</strong>
          <select id="hourFilter">
            <option value="night">Khung giờ đêm (0h–5h)</option>
            <option value="all">Cả 24 giờ trong ngày</option>
          </select>
        </div>
        <div class="table-wrap" style="max-height:210px">
          <table>
            <thead><tr><th>Giờ</th><th>Tổng GD</th><th>Gian lận</th><th>Tỷ lệ (%)</th><th>Mean Amount</th></tr></thead>
            <tbody id="tblByHour"></tbody>
          </table>
        </div>
      </div>
      <div class="card">
        <h2>Luật kết hợp rủi ro FP-Growth (association_rules.csv)</h2>
        <div class="controls">
          <input type="text" id="ruleSearch" placeholder="Lọc theo tín hiệu (vd: ORIG_DRAINED)..." />
          <label class="muted">Lift tối thiểu: <strong id="minLiftVal">1.5</strong></label>
          <input type="range" id="minLiftSlider" min="1.5" max="8.6" step="0.5" value="1.5" style="width:140px" />
        </div>
        <div class="table-wrap">
          <table>
            <thead><tr><th>Tổ hợp tín hiệu (⇒ IS_FRAUD)</th><th>Support</th><th>Confidence</th><th>Lift</th></tr></thead>
            <tbody id="tblRules"></tbody>
          </table>
        </div>
      </div>
    </div>
  </section>

  <!-- TAB 2: CLASSIFICATION & THRESHOLD -->
  <section class="tab-panel" id="tab-cls">
    <div class="grid-2">
      <div class="card">
        <h2>So sánh 4 mô hình phân lớp trên tập test (step &gt; 594)</h2>
        <div class="table-wrap">
          <table>
            <thead><tr><th>Mô hình</th><th>Prec@0.5</th><th>Rec@0.5</th><th>F1@0.5</th><th>ROC-AUC</th><th>PR-AUC</th></tr></thead>
            <tbody id="tblModels"></tbody>
          </table>
        </div>
        <p class="muted" style="margin-top:10px">
          Lưu ý thực nghiệm: Trên tập test (51,286 dòng; 1,654 ca gian lận), 1,600/1,654 ca gian lận PaySim tuân theo quy luật rút cạn chính xác
          <code>oldbalanceOrg == amount</code> và <code>newbalanceOrig == 0</code> (<code>error_balance_orig == 0</code>), giúp các mô hình cây đạt PR-AUC 0.9994–1.0000
          vượt xa quy tắc tĩnh <code>isFlaggedFraud</code> (chỉ bắt 8/1,654 ca).
        </p>
      </div>
      <div class="card">
        <h2>Mô phỏng đánh đổi Ngưỡng quyết định (threshold_tuning.csv)</h2>
        <div class="controls">
          <label><strong>Ngưỡng xác suất (Threshold):</strong> <span id="thrVal" class="tag tag-teal">0.45</span></label>
          <input type="range" id="thrSlider" min="0.05" max="0.95" step="0.05" value="0.45" />
        </div>
        <div id="thrMetricsSummary" class="muted"></div>
        <div class="cm-grid" id="cmGrid"></div>
      </div>
    </div>
    <div class="card">
      <h2>Góc nhìn 2: 6 biểu đồ chẩn đoán phân lớp (Chương 4)</h2>
      <div class="chart-pills" id="clsChartPills"></div>
      <img id="imgCls" class="chart-img" style="max-width:760px; margin:0 auto;" src="/charts/01_confusion_matrix.png" alt="Biểu đồ đánh giá mô hình" />
    </div>
  </section>

  <!-- TAB 3: GRAPH & SUSPICIOUS ACCOUNTS -->
  <section class="tab-panel" id="tab-graph">
    <div class="grid-2">
      <div class="card">
        <h2>Góc nhìn 3: Đồ thị con cụm tài khoản trọng yếu (07_fraud_network_subgraph.png)</h2>
        <img class="chart-img" src="/charts/07_fraud_network_subgraph.png" alt="Đồ thị con mạng lưới gian lận" />
      </div>
      <div class="card">
        <h2>Danh sách tài khoản trọng yếu (Top 50 PageRank Hubs &amp; 6 Nút cầu nối)</h2>
        <div class="controls">
          <input type="text" id="accSearch" placeholder="Tìm mã tài khoản (vd: C716083600)..." />
          <select id="accRoleFilter">
            <option value="all">Tất cả vai trò</option>
            <option value="hub">Money Mule Hub (Out = 0)</option>
            <option value="bridge">Nút cầu nối (In &gt; 0 &amp; Out &gt; 0)</option>
          </select>
        </div>
        <div class="table-wrap" style="max-height:430px">
          <table>
            <thead><tr><th>Tài khoản</th><th>Vai trò</th><th>In-deg</th><th>Out-deg</th><th>PageRank</th><th>Betweenness</th></tr></thead>
            <tbody id="tblAccounts"></tbody>
          </table>
        </div>
      </div>
    </div>
  </section>

  <!-- TAB 4: LIVE RISK SCORING & 3-TIER CONTROL -->
  <section class="tab-panel" id="tab-sim">
    <div class="grid-2">
      <div class="card">
        <h2>Nhập thông số giao dịch để chấm điểm thực tế (HistGradientBoosting + Luật + Đồ thị)</h2>
        <div class="controls">
          <span class="muted">Nạp nhanh kịch bản mẫu:</span>
          <button class="btn-outline" type="button" onclick="applyPreset('legit')">Giao dịch hợp lệ</button>
          <button class="btn-outline" type="button" onclick="applyPreset('fraud_drain')">Gian lận rút cạn ví</button>
          <button class="btn-outline" type="button" onclick="applyPreset('mule_night')">Chuyển vào Money Mule Hub</button>
          <button class="btn-outline" type="button" onclick="applyPreset('bridge_node')">Qua Nút cầu nối</button>
        </div>
        <form id="simForm">
          <div class="form-grid">
            <div class="field">
              <label>Loại giao dịch (type)</label>
              <select id="f_type">
                <option value="TRANSFER">TRANSFER (Chuyển khoản)</option>
                <option value="CASH_OUT">CASH_OUT (Rút tiền mặt)</option>
              </select>
            </div>
            <div class="field">
              <label>Giá trị giao dịch (amount)</label>
              <input type="number" id="f_amount" value="850000" min="0" step="1000" />
            </div>
            <div class="field">
              <label>Giờ trong ngày (0–23)</label>
              <input type="number" id="f_hour" value="2" min="0" max="23" />
            </div>
            <div class="field">
              <label>Số dư nguồn trước (oldbalanceOrg)</label>
              <input type="number" id="f_oldOrg" value="850000" min="0" step="1000" />
            </div>
            <div class="field">
              <label>Số dư nguồn sau (newbalanceOrig)</label>
              <input type="number" id="f_newOrg" value="0" min="0" step="1000" />
            </div>
            <div class="field">
              <label>Số dư đích trước (oldbalanceDest)</label>
              <input type="number" id="f_oldDest" value="0" min="0" step="1000" />
            </div>
            <div class="field">
              <label>Số dư đích sau (newbalanceDest)</label>
              <input type="number" id="f_newDest" value="0" min="0" step="1000" />
            </div>
            <div class="field">
              <label>Tài khoản đích (nameDest - tùy chọn)</label>
              <input type="text" id="f_nameDest" value="" placeholder="vd: C716083600" />
            </div>
            <div class="field">
              <label>Bậc vào đích trên train (dest_in_degree)</label>
              <input type="number" id="f_destIn" value="2" min="0" />
            </div>
            <div class="field">
              <label>Ngưỡng quyết định (Threshold)</label>
              <input type="number" id="f_thr" value="0.45" min="0.05" max="0.95" step="0.05" />
            </div>
          </div>
          <div style="margin-top:14px">
            <button class="btn" type="submit">Chấm điểm rủi ro &amp; Phân tầng kiểm soát</button>
          </div>
        </form>
      </div>
      <div class="card">
        <h2>Kết quả đánh giá &amp; Quyết định kiểm soát 3 tầng</h2>
        <div id="simResult">
          <p class="muted">Nhấn <strong>"Chấm điểm rủi ro &amp; Phân tầng kiểm soát"</strong> để chạy suy luận trực tiếp trên mô hình đã huấn luyện.</p>
        </div>
      </div>
    </div>
  </section>
</div>

<script>
let STATE = null;

function fmtNum(v, digits = 0) {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return "-";
  return Number(v).toLocaleString("en-US", {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });
}

function clearEl(el) { while (el.firstChild) el.removeChild(el.firstChild); }

function makeCell(text, cls = "") {
  const td = document.createElement("td");
  td.textContent = text;
  if (cls) td.className = cls;
  return td;
}

function renderKPIs() {
  const eda = STATE.eda_summary || {};
  const split = STATE.split_and_pca || {};
  const gm = STATE.graph_metrics || {};
  const topModel = (STATE.model_comparison || [])[0] || {};

  const cards = [
    {
      label: "Tổng giao dịch PaySim",
      value: fmtNum(eda.n_rows),
      sub: `${fmtNum(eda.fraud_count)} ca gian lận (${eda.fraud_rate_pct || 0}%) | 100% TRANSFER & CASH_OUT`,
    },
    {
      label: "Tập Train / Test (step ≤ 594)",
      value: `${fmtNum(split.train_rows)} / ${fmtNum(split.test_rows)}`,
      sub: `PCA 8 trục: ${((split.pca_cumulative_variance_top8 || 0) * 100).toFixed(2)}% phương sai`,
    },
    {
      label: topModel.model || "HistGradientBoosting",
      value: `PR-AUC ${Number(topModel.pr_auc || 1).toFixed(4)}`,
      sub: `Vượt xa rule cũ isFlaggedFraud (${eda.isFlaggedFraud_count || 16}/${eda.fraud_count || 8213} ca)`,
    },
    {
      label: "Đồ thị 1-hop & Louvain",
      value: `${fmtNum(gm.subgraph_nodes)} đỉnh`,
      sub: `${fmtNum(gm.louvain_num_communities)} cộng đồng | Modularity Q = ${gm.louvain_modularity_Q || 0}`,
    },
  ];
  const grid = document.getElementById("kpiGrid");
  clearEl(grid);
  cards.forEach((c) => {
    const div = document.createElement("div");
    div.className = "kpi-card";
    const l = document.createElement("div"); l.className = "kpi-label"; l.textContent = c.label;
    const v = document.createElement("div"); v.className = "kpi-value"; v.textContent = c.value;
    const s = document.createElement("div"); s.className = "kpi-sub"; s.textContent = c.sub;
    div.append(l, v, s);
    grid.appendChild(div);
  });

  document.getElementById("modelBadge").textContent =
    `Mô hình: ${STATE.model_info.model_name} | Ngưỡng chuẩn: ${STATE.model_info.best_threshold}`;
}

function renderByType() {
  const tb = document.getElementById("tblByType");
  clearEl(tb);
  (STATE.eda_by_type || []).forEach((r) => {
    const tr = document.createElement("tr");
    tr.append(
      makeCell(r.type),
      makeCell(fmtNum(r.total_tx)),
      makeCell(fmtNum(r.fraud_tx)),
      makeCell(`${Number(r.fraud_rate_pct || 0).toFixed(4)}%`),
      makeCell(fmtNum(r.median_amount, 0)),
    );
    tb.appendChild(tr);
  });
}

function renderByHour() {
  const mode = document.getElementById("hourFilter").value;
  const tb = document.getElementById("tblByHour");
  clearEl(tb);
  (STATE.eda_by_hour || [])
    .filter((r) => mode === "all" || (Number(r.hour_of_day) >= 0 && Number(r.hour_of_day) <= 5))
    .forEach((r) => {
      const hr = Number(r.hour_of_day);
      const tr = document.createElement("tr");
      if (hr >= 0 && hr <= 5) tr.style.background = "#FFFBEB";
      tr.append(
        makeCell(`${hr}h`),
        makeCell(fmtNum(r.total_tx)),
        makeCell(fmtNum(r.fraud_tx)),
        makeCell(`${Number(r.fraud_rate_pct || 0).toFixed(2)}%`),
        makeCell(fmtNum(r.mean_amount, 0)),
      );
      tb.appendChild(tr);
    });
}

function renderRules() {
  const q = document.getElementById("ruleSearch").value.trim().toUpperCase();
  const minLift = Number(document.getElementById("minLiftSlider").value);
  document.getElementById("minLiftVal").textContent = minLift.toFixed(1);
  const tb = document.getElementById("tblRules");
  clearEl(tb);
  (STATE.association_rules || [])
    .filter((r) => Number(r.lift) >= minLift && (!q || String(r.antecedents).toUpperCase().includes(q)))
    .forEach((r) => {
      const tr = document.createElement("tr");
      tr.append(
        makeCell(r.antecedents),
        makeCell(Number(r.support).toFixed(4)),
        makeCell(`${(Number(r.confidence) * 100).toFixed(2)}%`),
        makeCell(Number(r.lift).toFixed(2)),
      );
      tb.appendChild(tr);
    });
}

function renderModels() {
  const tb = document.getElementById("tblModels");
  clearEl(tb);
  (STATE.model_comparison || []).forEach((r) => {
    const tr = document.createElement("tr");
    tr.append(
      makeCell(r.model),
      makeCell(Number(r.precision_at_0_5 ?? r["precision_at_0.5"]).toFixed(4)),
      makeCell(Number(r.recall_at_0_5 ?? r["recall_at_0.5"]).toFixed(4)),
      makeCell(Number(r.f1_at_0_5 ?? r["f1_at_0.5"]).toFixed(4)),
      makeCell(Number(r.roc_auc).toFixed(4)),
      makeCell(Number(r.pr_auc).toFixed(4)),
    );
    tb.appendChild(tr);
  });
}

function renderThreshold() {
  const thr = Number(document.getElementById("thrSlider").value);
  document.getElementById("thrVal").textContent = thr.toFixed(2);
  const rows = STATE.threshold_tuning || [];
  let row = rows.find((r) => Math.abs(Number(r.threshold) - thr) < 0.001) || rows[0];
  if (!row) return;

  document.getElementById("thrMetricsSummary").textContent =
    `Precision = ${Number(row.precision).toFixed(4)}  |  Recall = ${Number(row.recall).toFixed(4)}  |  F1-Score = ${Number(row.f1).toFixed(4)}`;

  const cm = document.getElementById("cmGrid");
  clearEl(cm);
  const items = [
    { label: "True Negative (TN — Hợp lệ đúng)", val: fmtNum(row.tn), bg: "#EFF6FF" },
    { label: "False Positive (FP — Báo giả)", val: fmtNum(row.fp), bg: "#FEF3C7" },
    { label: "False Negative (FN — Bỏ lọt gian lận)", val: fmtNum(row.fn), bg: "#FEE2E2" },
    { label: "True Positive (TP — Bắt đúng gian lận)", val: fmtNum(row.tp), bg: "#ECFDF5" },
  ];
  items.forEach((it) => {
    const box = document.createElement("div");
    box.className = "cm-box";
    box.style.background = it.bg;
    const sp = document.createElement("span"); sp.textContent = it.label; sp.style.fontSize = "0.8rem";
    const st = document.createElement("strong"); st.textContent = it.val;
    box.append(sp, st);
    cm.appendChild(box);
  });
}

function setupClsCharts() {
  const names = [
    ["01_confusion_matrix.png", "01. Ma trận nhầm lẫn"],
    ["02_roc_curve.png", "02. ROC-AUC"],
    ["03_pr_curve.png", "03. PR-AUC"],
    ["04_threshold_tradeoff.png", "04. Tinh chỉnh ngưỡng"],
    ["05_feature_importance.png", "05. Feature Importance"],
    ["06_probability_calibration.png", "06. Hiệu chuẩn xác suất"],
  ];
  const wrap = document.getElementById("clsChartPills");
  clearEl(wrap);
  names.forEach(([file, title], i) => {
    const btn = document.createElement("button");
    btn.className = "chart-pill" + (i === 0 ? " active" : "");
    btn.textContent = title;
    btn.addEventListener("click", () => {
      wrap.querySelectorAll(".chart-pill").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      document.getElementById("imgCls").src = "/charts/" + file;
    });
    wrap.appendChild(btn);
  });
}

function renderAccounts() {
  const q = document.getElementById("accSearch").value.trim().toUpperCase();
  const role = document.getElementById("accRoleFilter").value;
  const tb = document.getElementById("tblAccounts");
  clearEl(tb);
  (STATE.all_watchlist_accounts || STATE.top_suspicious_accounts || [])
    .filter((r) => {
      const isBridge = Number(r.in_degree) > 0 && Number(r.out_degree) > 0;
      if (role === "bridge" && !isBridge) return false;
      if (role === "hub" && isBridge) return false;
      return !q || String(r.account).toUpperCase().includes(q);
    })
    .forEach((r) => {
      const isBridge = Number(r.in_degree) > 0 && Number(r.out_degree) > 0;
      const tr = document.createElement("tr");
      const tdRole = document.createElement("td");
      const badge = document.createElement("span");
      badge.className = isBridge ? "tag tag-amber" : "tag tag-red";
      badge.textContent = isBridge ? "Cầu nối (In&Out)" : "Money Mule Hub";
      tdRole.appendChild(badge);
      tr.append(
        makeCell(r.account),
        tdRole,
        makeCell(fmtNum(r.in_degree)),
        makeCell(fmtNum(r.out_degree)),
        makeCell(Number(r.pagerank).toFixed(6)),
        makeCell(Number(r.betweenness).toFixed(6)),
      );
      tb.appendChild(tr);
    });
}

function applyPreset(kind) {
  if (kind === "legit") {
    document.getElementById("f_type").value = "CASH_OUT";
    document.getElementById("f_amount").value = 120000;
    document.getElementById("f_hour").value = 14;
    document.getElementById("f_oldOrg").value = 500000;
    document.getElementById("f_newOrg").value = 380000;
    document.getElementById("f_oldDest").value = 250000;
    document.getElementById("f_newDest").value = 370000;
    document.getElementById("f_nameDest").value = "";
    document.getElementById("f_destIn").value = 1;
  } else if (kind === "fraud_drain") {
    document.getElementById("f_type").value = "TRANSFER";
    document.getElementById("f_amount").value = 950000;
    document.getElementById("f_hour").value = 2;
    document.getElementById("f_oldOrg").value = 950000;
    document.getElementById("f_newOrg").value = 0;
    document.getElementById("f_oldDest").value = 0;
    document.getElementById("f_newDest").value = 0;
    document.getElementById("f_nameDest").value = "";
    document.getElementById("f_destIn").value = 1;
  } else if (kind === "bridge_node") {
    document.getElementById("f_type").value = "TRANSFER";
    document.getElementById("f_amount").value = 680000;
    document.getElementById("f_hour").value = 4;
    document.getElementById("f_oldOrg").value = 680000;
    document.getElementById("f_newOrg").value = 0;
    document.getElementById("f_oldDest").value = 0;
    document.getElementById("f_newDest").value = 0;
    document.getElementById("f_nameDest").value = "C991247178";
    document.getElementById("f_destIn").value = 9;
  } else {
    document.getElementById("f_type").value = "TRANSFER";
    document.getElementById("f_amount").value = 1250000;
    document.getElementById("f_hour").value = 3;
    document.getElementById("f_oldOrg").value = 1250000;
    document.getElementById("f_newOrg").value = 0;
    document.getElementById("f_oldDest").value = 150000;
    document.getElementById("f_newDest").value = 150000;
    document.getElementById("f_nameDest").value = "C716083600";
    document.getElementById("f_destIn").value = 56;
  }
}

async function runSimulation(e) {
  if (e) e.preventDefault();
  const payload = {
    type: document.getElementById("f_type").value,
    amount: Number(document.getElementById("f_amount").value),
    hour_of_day: Number(document.getElementById("f_hour").value),
    oldbalanceOrg: Number(document.getElementById("f_oldOrg").value),
    newbalanceOrig: Number(document.getElementById("f_newOrg").value),
    oldbalanceDest: Number(document.getElementById("f_oldDest").value),
    newbalanceDest: Number(document.getElementById("f_newDest").value),
    nameDest: document.getElementById("f_nameDest").value.trim(),
    dest_in_degree: Number(document.getElementById("f_destIn").value),
    threshold: Number(document.getElementById("f_thr").value),
  };
  const res = await fetch("/api/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await res.json();
  const out = document.getElementById("simResult");
  clearEl(out);

  const box = document.createElement("div");
  box.className = `alert-box ${data.tier_level}`;
  const h = document.createElement("h3");
  h.style.margin = "0 0 6px";
  h.textContent = `${data.control_tier}  (Xác suất gian lận: ${(data.probability * 100).toFixed(2)}%)`;
  const p = document.createElement("p");
  p.style.margin = "0 0 6px";
  p.textContent = data.recommended_action;
  const meta = document.createElement("div");
  meta.className = "muted";
  meta.textContent = `Nguồn suy luận: ${data.model_source} | Ngưỡng: ${data.threshold}`;
  box.append(h, p, meta);
  out.appendChild(box);

  if (data.matched_rules && data.matched_rules.length > 0) {
    const rTitle = document.createElement("p");
    rTitle.style.fontWeight = "700";
    rTitle.textContent = "Luật kết hợp FP-Growth kích hoạt:";
    out.appendChild(rTitle);
    const ul = document.createElement("ul");
    data.matched_rules.forEach((mr) => {
      const li = document.createElement("li");
      li.textContent = `${mr.rule} (Conf=${mr.confidence}, Lift=${mr.lift})`;
      ul.appendChild(li);
    });
    out.appendChild(ul);
  }

  if (data.graph_match) {
    const gP = document.createElement("p");
    gP.className = "tag tag-red";
    gP.textContent = `Cảnh báo đồ thị: ${data.graph_match.account} thuộc Top PageRank (in=${data.graph_match.in_degree}, PR=${data.graph_match.pagerank})`;
    out.appendChild(gP);
  }

  const fTitle = document.createElement("p");
  fTitle.style.fontWeight = "700";
  fTitle.style.marginTop = "12px";
  fTitle.textContent = "Các đặc trưng trọng yếu tính từ giao dịch:";
  out.appendChild(fTitle);
  const f = data.computed_features;
  const kv = document.createElement("div");
  kv.className = "muted";
  kv.textContent =
    `error_balance_orig=${fmtNum(f.error_balance_orig, 2)} | error_balance_dest=${fmtNum(f.error_balance_dest, 2)} | ` +
    `orig_drained=${f.orig_drained} | dest_zero_after=${f.dest_zero_after} | is_night_hour=${f.is_night_hour} | log_amount=${f.log_amount}`;
  out.appendChild(kv);
}

async function init() {
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      document.getElementById(btn.dataset.tab).classList.add("active");
    });
  });

  const res = await fetch("/api/data");
  STATE = await res.json();
  renderKPIs();
  renderByType();
  renderByHour();
  renderRules();
  renderModels();
  renderThreshold();
  setupClsCharts();
  renderAccounts();

  document.getElementById("hourFilter").addEventListener("change", renderByHour);
  document.getElementById("ruleSearch").addEventListener("input", renderRules);
  document.getElementById("minLiftSlider").addEventListener("input", renderRules);
  document.getElementById("thrSlider").addEventListener("input", renderThreshold);
  document.getElementById("accSearch").addEventListener("input", renderAccounts);
  document.getElementById("accRoleFilter").addEventListener("change", renderAccounts);
  document.getElementById("simForm").addEventListener("submit", runSimulation);
}

init();
</script>
</body>
</html>
"""


def make_handler(outdir: Path, bundle: dict[str, Any]):
    resolved_outdir = outdir.resolve()

    class DashboardHandler(BaseHTTPRequestHandler):
        def _send_json(self, obj: Any, status: int = 200) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path == "/":
                raw = HTML_PAGE.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            if parsed.path == "/api/data":
                public_data = {k: v for k, v in bundle.items() if not k.startswith("_")}
                self._send_json(public_data)
                return

            if parsed.path.startswith("/charts/"):
                fname = Path(parsed.path).name
                target = (resolved_outdir / fname).resolve()
                if target.parent == resolved_outdir and target.suffix.lower() == ".png" and target.is_file():
                    raw = target.read_bytes()
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "image/png")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return
                self.send_error(HTTPStatus.NOT_FOUND, "Chart not found")
                return

            self.send_error(HTTPStatus.NOT_FOUND, "Not found")

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path == "/api/predict":
                length = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
                try:
                    payload = json.loads(body)
                    result = score_transaction(payload, bundle)
                    self._send_json(result)
                except Exception as exc:
                    self._send_json({"error": str(exc)}, status=400)
                return
            self.send_error(HTTPStatus.NOT_FOUND, "Not found")

        def log_message(self, format: str, *args: Any) -> None:
            return

    return DashboardHandler


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Khởi chạy Dashboard UI trực quan hóa & chấm điểm PaySim (Đề 4)")
    parser.add_argument("--outdir", type=str, default=str(project_root / "outputs_paysim"), help="Thư mục outputs_paysim")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Địa chỉ bind (mặc định 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8501, help="Cổng HTTP (mặc định 8501)")
    parser.add_argument("--no-browser", action="store_true", help="Không tự động mở trình duyệt")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    outdir = Path(args.outdir)
    if not outdir.is_dir():
        raise SystemExit(f"Không tìm thấy thư mục kết quả '{outdir}'. Hãy chạy fraud_detection_paysim.py trước.")

    bundle = load_dashboard_bundle(outdir)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(outdir, bundle))
    url = f"http://{args.host}:{args.port}/"
    print(f"Dashboard UI Đề 4 đang chạy tại: {url}")
    print("Nhấn Ctrl+C để dừng máy chủ.")
    if not args.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nĐã dừng Dashboard UI.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
