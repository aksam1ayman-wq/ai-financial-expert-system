# AI Financial Decision Support Expert System — Web Version

## Project idea
A hybrid educational web application for small-business financial decision support.

- **AI component:** Two Random Forest regression models predict next-month sales and profit.
- **Expert-system component:** IF-THEN rules evaluate expense ratio, cash reserves, sales growth, returns, marketing spend, inventory, and predicted profit margin.
- **Output:** Forecasts, risk level, explanations, and recommendations.

## What is new in the web version
- Modern Arabic web interface (RTL) that runs in the browser instead of the old Tkinter desktop window.
- Comparison of three algorithms (Random Forest, Linear Regression, Decision Tree) with MAE and R2.
- Feature-importance chart for the sales model.
- Every analysis is saved to a local SQLite database (`history.db`) and shown in a recent-analyses table.
- Server-side input validation with clear Arabic error messages.
- The expert rules are documented inside the interface (R1-R7).

## Files
- `app.py`: Flask web application, model training, model comparison, and analysis history.
- `expert_system.py`: the IF-THEN expert rules (pure Python, no web dependencies).
- `templates/index.html`: the web interface.
- `financial_business_dataset.csv`: 800 synthetic business records.
- `requirements.txt`: Python dependencies.

## Run on Windows
1. Install Python 3.10 or newer.
2. Open Command Prompt in this project folder.
3. Install dependencies:
   `python -m pip install -r requirements.txt`
4. Run:
   `python app.py`
5. Open your browser at: http://127.0.0.1:5000

## Dataset columns
Inputs:
- `monthly_sales`: current monthly sales
- `marketing_spend`: marketing expenses
- `operating_expenses`: operating expenses
- `units_sold`: number of units sold
- `average_price`: average selling price
- `inventory_value`: value of current inventory
- `cash_balance`: available cash
- `customer_count`: number of customers
- `returns_rate_pct`: returned orders percentage
- `sales_growth_pct`: current sales growth percentage
- `season_factor`: seasonal multiplier (simulated)

Targets:
- `next_month_sales`: simulated next-month sales
- `next_month_profit`: simulated next-month profit

## Important academic note
The CSV is **synthetic**, generated for learning and demonstration. It is not a real company's financial history and should not be used for real investment, lending, or business decisions. The displayed model metrics evaluate performance on a held-out portion of this synthetic dataset; they do not establish real-world accuracy.
