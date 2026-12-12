# GenAI Inventory Assistant

A Streamlit application that forecasts retail demand from sales history, calculates inventory reorder recommendations, and answers inventory questions using a Gemini-powered assistant.

**Reorder quantities are recommendations only. The application does not place purchase orders.**

## Features

- Upload sales history and current inventory as CSV files.
- Forecast total demand over 7, 15, and 30 days.
- Calculate safety stock, reorder points, suggested order quantities, and days of cover.
- View inventory summaries, demand forecasts, and reorder recommendations in a dashboard.
- Ask the assistant questions about uploaded inventory, forecasts, and the local inventory policy.
- Record manager approval or rejection decisions in a local SQLite database.

## Important limitations

- The Random Forest model was trained on the Kaggle Store Item Demand Forecasting Challenge dataset. Uploading a business’s sales CSV provides history for forecasting; it does **not** retrain the model on that business’s data.
- Forecast accuracy on another business’s data is not guaranteed. Review the results and confidence notes before using recommendations.
- Short sales histories use a simple average fallback and are marked low confidence.
- The inventory scenario used during development contains simulated stock and lead-time values. Use real inventory data for a real analysis.
- Missing calendar dates are treated as zero sales by the forecasting workflow. Confirm that this matches the meaning of missing records in your data.
- The assistant sends the user’s question and relevant results from its tools to the Gemini API.
- The assistant can retrieve information from the local policy file using keyword search. This is not an embedding-based semantic search system.
- Manager decisions are recorded for the demo. Approval does not create or submit an order.

## Technology

- Python and pandas for data handling
- scikit-learn Random Forest for forecasting
- Streamlit and Plotly for the dashboard
- LangChain and LangGraph for the tool-using assistant
- Gemini API for natural-language responses
- SQLite for local conversation and manager-decision storage

## Project structure

```text
.
├── app.py
├── data/
│   ├── raw/                 # Local training data and uploads; not committed
│   └── processed/           # Local outputs and SQLite databases; not committed
├── knowledge/
│   └── inventory_policy.md  # Local policy used by the assistant
├── models/
│   ├── direct_horizon_models_compressed.joblib
│   └── horizon_validation_metrics.json
├── src/
│   ├── agent_graph.py
│   ├── agent_tools.py
│   ├── data_loader.py
│   ├── forecast_demo.py
│   ├── forecasting.py
│   ├── inventory.py
│   ├── storage.py
│   └── user_forecasting.py
├── .env.example
├── .gitignore
└── requirements.txt
```

`forecast_demo.py` trains the direct-horizon models used by the app. `forecasting.py` is a separate earlier single-model workflow and is not the model-loading path used by the Streamlit app.

## Requirements

The project was developed with Python 3.14.2. Use the package versions in `requirements.txt`, particularly the pinned NumPy, scikit-learn, and joblib versions used with the saved model artifact.

### Windows setup

Open PowerShell in the project folder:

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell blocks virtual-environment activation, allow it for the current terminal session:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
```

## Configure Gemini

The dashboard’s forecasting and inventory calculations run locally. The assistant requires a Gemini API key.

1. Copy `.env.example` to `.env`.
2. Set your key and model in `.env`:

```dotenv
GEMINI_API_KEY=replace_with_your_key
GEMINI_MODEL=gemini-2.5-flash
```

Keep `.env` private. Do not commit API keys, paste them into screenshots, or include them in a project archive. `.env.example` is only a template.

## Run the app

With the virtual environment active:

```powershell
streamlit run app.py
```

Upload both files in the sidebar, then choose **Analyze inventory**.

### Sales CSV

Required columns:

| Column | Meaning |
|---|---|
| `date` | Sales date |
| `product_id` | Product identifier |
| `units_sold` | Units sold on that date |

Optional: `store_id`. If there is only one store, omit it from both CSV files.

### Inventory CSV

Required columns:

| Column | Meaning |
|---|---|
| `product_id` | Product identifier; must match the sales file |
| `on_hand` | Units currently on hand |
| `lead_time_days` | Supplier lead time in days |

Optional: `store_id`, `service_level`, `target_days`, `on_order`, and `backorders`.

The app also accepts the Kaggle sales column names `store`, `item`, and `sales` through its data loader.

## Train or regenerate the forecasting model

The pre-trained compressed model is stored in `models/direct_horizon_models_compressed.joblib` and is loaded by the app. The original training CSV is not included in this repository.

To regenerate the model:

1. Download `train.csv` from the [Kaggle Store Item Demand Forecasting Challenge](https://www.kaggle.com/competitions/demand-forecasting-kernels-only/data). The data is subject to the competition rules; review and accept them on Kaggle.
2. Put the downloaded file at `data/raw/train.csv`.
3. From the project folder, run:

```powershell
python -m src.forecast_demo
```

The training script saves the compressed direct-horizon model and validation metrics under `models/`.

## Model evaluation

The current validation results are from the Kaggle dataset. Lower MAE and RMSE indicate smaller errors.

| Forecast horizon | Random Forest MAE | Random Forest RMSE | 28-day mean MAE | Weekly seasonal baseline MAE |
|---:|---:|---:|---:|---:|
| 7 days | 17.93 | 23.51 | 41.96 | 40.47 |
| 15 days | 29.66 | 39.42 | 95.68 | 93.76 |
| 30 days | 49.59 | 66.10 | 167.76 | 168.56 |

These are preliminary holdout results on the sample dataset, not a guarantee of performance on a different business’s data. Validation forecast windows overlap, so the scores should be treated as comparisons rather than independent error estimates. Full MAE and RMSE values are saved in `models/horizon_validation_metrics.json`.

## Privacy and generated files

Uploaded CSVs, generated reports, SQLite databases, local secrets, the Python virtual environment, and original model artifacts are excluded by `.gitignore`. The compressed model artifact and its horizon validation metrics are the only model files allowed for Git tracking.

Before publishing, check the Git status to ensure no `.env`, CSV data, local database, or virtual-environment files are staged.