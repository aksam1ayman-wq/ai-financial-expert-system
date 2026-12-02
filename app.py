"""
AI Financial Decision Support Expert System - Web version.

Educational hybrid project:
1) Machine Learning predicts next-month sales and profit.
2) Expert rules (IF-THEN) assess financial health and suggest actions.

This version replaces the old Tkinter desktop UI with a Flask web app
that runs locally in the browser.

Run:
    pip install -r requirements.txt
    python app.py
Then open: http://127.0.0.1:5000

Dataset: financial_business_dataset.csv (synthetic, coursework/demo only).
This application is not professional financial advice.
"""

import json
import sqlite3
from datetime import datetime
from pathlib import Path

import pandas as pd
from flask import Flask, jsonify, render_template, request
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor

from expert_system import FinancialExpertSystem

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "financial_business_dataset.csv"
DB_FILE = BASE_DIR / "history.db"

FEATURES = [
    "monthly_sales", "marketing_spend", "operating_expenses",
    "units_sold", "average_price", "inventory_value", "cash_balance",
    "customer_count", "returns_rate_pct", "sales_growth_pct", "season_factor"
]
TARGET_SALES = "next_month_sales"
TARGET_PROFIT = "next_month_profit"

FIELD_LABELS = {
    "monthly_sales": "المبيعات الشهرية",
    "marketing_spend": "الإنفاق التسويقي",
    "operating_expenses": "المصروفات التشغيلية",
    "units_sold": "عدد الوحدات المباعة",
    "average_price": "متوسط سعر البيع",
    "inventory_value": "قيمة المخزون",
    "cash_balance": "الرصيد النقدي",
    "customer_count": "عدد العملاء",
    "returns_rate_pct": "نسبة المرتجعات (%)",
    "sales_growth_pct": "نمو المبيعات (%)",
    "season_factor": "معامل الموسم",
}

DEFAULT_VALUES = {
    "monthly_sales": 50000, "marketing_spend": 5000, "operating_expenses": 28000,
    "units_sold": 1000, "average_price": 50, "inventory_value": 18000,
    "cash_balance": 25000, "customer_count": 700, "returns_rate_pct": 4,
    "sales_growth_pct": 5, "season_factor": 1.00,
}

app = Flask(__name__)
models = {}
model_report = {}
feature_importance = []


def train_models():
    """Train the prediction models and compare three algorithms."""
    global models, model_report, feature_importance
    data = pd.read_csv(DATA_FILE)
    X = data[FEATURES]
    y_sales = data[TARGET_SALES]
    y_profit = data[TARGET_PROFIT]

    X_train, X_test, ys_train, ys_test, yp_train, yp_test = train_test_split(
        X, y_sales, y_profit, test_size=0.20, random_state=42
    )

    candidates = {
        "Random Forest": RandomForestRegressor(n_estimators=160, max_depth=12, random_state=42),
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(max_depth=12, random_state=42),
    }

    comparison = []
    trained = {}
    for name, model in candidates.items():
        m_sales = model.__class__(**model.get_params())
        m_profit = model.__class__(**model.get_params())
        m_sales.fit(X_train, ys_train)
        m_profit.fit(X_train, yp_train)
        ps = m_sales.predict(X_test)
        pp = m_profit.predict(X_test)
        comparison.append({
            "model": name,
            "sales_mae": float(mean_absolute_error(ys_test, ps)),
            "profit_mae": float(mean_absolute_error(yp_test, pp)),
            "sales_r2": float(r2_score(ys_test, ps)),
            "profit_r2": float(r2_score(yp_test, pp)),
        })
        trained[name] = (m_sales, m_profit)

    # Random Forest is used for the live predictions (best all-round MAE here).
    models = {"sales": trained["Random Forest"][0], "profit": trained["Random Forest"][1]}
    rf = comparison[0]
    model_report = {
        "rows": int(len(data)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "sales_mae": rf["sales_mae"],
        "profit_mae": rf["profit_mae"],
        "comparison": comparison,
    }
    feature_importance = [
        {"feature": f, "label": FIELD_LABELS[f], "importance": float(w)}
        for f, w in sorted(
            zip(FEATURES, models["sales"].feature_importances_),
            key=lambda pair: pair[1], reverse=True
        )
    ]


def init_db():
    with sqlite3.connect(DB_FILE) as conn:
        conn.execute(
            """CREATE TABLE IF NOT EXISTS analyses (
                   id INTEGER PRIMARY KEY AUTOINCREMENT,
                   created_at TEXT NOT NULL,
                   inputs TEXT NOT NULL,
                   predicted_sales REAL NOT NULL,
                   predicted_profit REAL NOT NULL,
                   predicted_margin REAL NOT NULL,
                   risk_level TEXT NOT NULL,
                   risk_points INTEGER NOT NULL
               )"""
        )


def save_analysis(values, predicted_sales, predicted_profit, expert_result):
    with sqlite3.connect(DB_FILE) as conn:
        conn.execute(
            """INSERT INTO analyses
               (created_at, inputs, predicted_sales, predicted_profit,
                predicted_margin, risk_level, risk_points)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (datetime.now().isoformat(timespec="seconds"), json.dumps(values),
             predicted_sales, predicted_profit, expert_result["predicted_margin"],
             expert_result["risk_level"], expert_result["risk_points"]),
        )


def read_history(limit=10):
    if not DB_FILE.exists():
        return []
    with sqlite3.connect(DB_FILE) as conn:
        rows = conn.execute(
            """SELECT id, created_at, predicted_sales, predicted_profit,
                      predicted_margin, risk_level, risk_points
               FROM analyses ORDER BY id DESC LIMIT ?""", (limit,)
        ).fetchall()
    return [
        {"id": r[0], "created_at": r[1], "predicted_sales": r[2],
         "predicted_profit": r[3], "predicted_margin": r[4],
         "risk_level": r[5], "risk_points": r[6]}
        for r in rows
    ]


def validate_inputs(raw):
    values = {}
    for key in FEATURES:
        value = raw.get(key, "")
        try:
            values[key] = float(value)
        except (TypeError, ValueError):
            raise ValueError(f"أدخل رقمًا صحيحًا في حقل: {FIELD_LABELS[key]}")

    nonnegative = [
        "monthly_sales", "marketing_spend", "operating_expenses",
        "units_sold", "average_price", "inventory_value",
        "cash_balance", "customer_count", "returns_rate_pct"
    ]
    for key in nonnegative:
        if values[key] < 0:
            raise ValueError(f"{FIELD_LABELS[key]} لا يمكن أن يكون سالبًا.")

    if values["monthly_sales"] <= 0:
        raise ValueError("المبيعات الشهرية يجب أن تكون أكبر من صفر.")
    if values["returns_rate_pct"] > 100:
        raise ValueError("نسبة المرتجعات يجب أن تكون بين 0 و 100.")
    if not 0.5 <= values["season_factor"] <= 1.5:
        raise ValueError("معامل الموسم يجب أن يكون بين 0.5 و 1.5.")
    if values["units_sold"] <= 0 or values["average_price"] <= 0:
        raise ValueError("عدد الوحدات ومتوسط السعر يجب أن يكونا أكبر من صفر.")
    return values


@app.route("/")
def index():
    return render_template(
        "index.html",
        fields=[{"key": k, "label": FIELD_LABELS[k], "default": DEFAULT_VALUES[k]} for k in FEATURES],
        report=model_report,
        importance=feature_importance,
        rules=FinancialExpertSystem.RULES_DESCRIPTION,
        history=read_history(),
    )


@app.route("/analyze", methods=["POST"])
def analyze():
    try:
        values = validate_inputs(request.form if request.form else request.get_json(force=True))
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400

    row = pd.DataFrame([values], columns=FEATURES)
    predicted_sales = float(models["sales"].predict(row)[0])
    predicted_profit = float(models["profit"].predict(row)[0])
    expert_result = FinancialExpertSystem.analyze(values, predicted_sales, predicted_profit)
    save_analysis(values, predicted_sales, predicted_profit, expert_result)

    return jsonify({
        "ok": True,
        "predicted_sales": predicted_sales,
        "predicted_profit": predicted_profit,
        "predicted_margin": expert_result["predicted_margin"],
        "risk_level": expert_result["risk_level"],
        "risk_points": expert_result["risk_points"],
        "expense_ratio": expert_result["expense_ratio"],
        "marketing_ratio": expert_result["marketing_ratio"],
        "findings": expert_result["findings"],
        "recommendations": expert_result["recommendations"],
        "triggered_rules": expert_result["triggered_rules"],
        "history": read_history(),
    })


if __name__ == "__main__":
    init_db()
    train_models()
    print("Models trained. Open http://127.0.0.1:5000 in your browser.")
    app.run(debug=False, host="127.0.0.1", port=5000)
