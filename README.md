# AE-SemRL — Scalable and Explainable Semantic Association Rule Mining for High-Dimensional Time-Series Data

AE-SemRL automatically discovers and explains hidden patterns in tabular and time-series datasets using association rule mining (Apriori), enriched with semantic, human-readable explanations and actionable business suggestions — no manual rule interpretation required.

Upload any CSV — financial/crypto price data, sales & revenue records, market-basket transactions, or general numeric datasets — and the system auto-detects the dataset type, mines high-confidence rules, and translates them into plain-English insights.

## Features

- **Automatic dataset type detection** — classifies uploads as financial, sales/revenue, quantity-basket, market-basket, or general numeric, and applies a tailored mining strategy for each.
- **Pure-Python Apriori engine** — frequent itemset mining with configurable support, confidence, and lift thresholds, with no external mining library dependency.
- **Domain-aware rule validation** — for sales/revenue data, rules are constrained to meaningful relationships (e.g. Sales→Sales, Sales→OwnRevenue, cross-product revenue influence) rather than arbitrary correlations.
- **Semantic meaning generation** — every rule is translated into a natural-language sentence explaining what it means in context (e.g. "On days when the price rose during the trading day — it is very likely (87%) that trading volume was high.").
- **Actionable suggestions panel** — auto-generated recommendations (bundling, promotion, buy/sell signals, volatility warnings) derived from the strongest rules.
- **Feature engineering for time-series/financial data** — derives gap, intraday change, volatility spread, moving-average trend, and volume-ratio features automatically before mining.
- **Indian-number-format cleaning** — handles comma-separated numeric strings (e.g. "1,20,000") transparently.
- **Clean, responsive frontend** — drag-and-drop CSV upload, grouped rule cards by pattern type, stat summary bar, and an AI-insights suggestions panel.

## Tech Stack

- **Backend:** Python, Flask, Flask-CORS, Pandas, NumPy
- **Frontend:** Vanilla HTML/CSS/JS (no framework dependency)
- **Algorithm:** Custom Apriori implementation with lift/confidence/support filtering

## Project Structure

```
ae-semrl/
├── index.html        # Frontend UI
├── style.css          # Styling
├── script.js          # Frontend logic (upload, rendering, API calls)
├── app.py              # Flask backend (Apriori engine, semantic + suggestion generators)
├── requirements.txt
└── README.md
```

## Getting Started

### Prerequisites

- Python 3.9+
- pip

### Installation

```bash
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>
pip install -r requirements.txt
```

### Running locally

1. Start the Flask backend:
   ```bash
   python app.py
   ```
   The server runs at `http://127.0.0.1:5000`.

2. Open `index.html` in your browser (or serve it with a simple static server, e.g. `python -m http.server 8000`).

3. Drag and drop a CSV file and click **Generate Rules**.

## How It Works

1. **Dataset detection** — the backend inspects column names and types to classify the dataset (financial, sales/revenue, basket, or general numeric).
2. **Feature engineering** — for financial/time-series data, derived features (volatility, trend, momentum) are computed before mining.
3. **Discretization** — numeric columns are converted to high/low transactional items relative to their column mean.
4. **Apriori mining** — frequent itemsets and rules are mined with dataset-specific support/confidence/lift thresholds.
5. **Semantic translation** — each rule is converted into a natural-language explanation tailored to the dataset domain.
6. **Suggestion generation** — the top rules are synthesized into a small set of actionable recommendations.

## Notes

- The frontend currently calls the backend at `http://127.0.0.1:5000/upload` — update this URL in `script.js` if you deploy the backend elsewhere (see deployment guide).
- `app.run(debug=True)` should be set to `debug=False` before any public deployment.

## License

This project is licensed under the [MIT License](LICENSE).