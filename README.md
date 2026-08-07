# Tata Steel — Machine Failure Prediction

A production-ready predictive maintenance system that detects machine failures and identifies root causes from real-time sensor data.

---

## What It Does

Industrial machines generate continuous sensor readings (temperature, speed, torque, tool wear). This system:

1. **Predicts whether a machine will fail** — binary classification (LightGBM)
2. **Identifies the root cause** — multi-label failure mode classification (TWF / HDF / PWF / OSF)
3. **Explains predictions** — SHAP feature importance showing which sensor triggered the alert
4. **Serves predictions in real-time** — FastAPI REST API with live sensor simulation
5. **Visualizes the live feed** — Streamlit dashboard with real-time charts and alerts
6. **Tracks every experiment** — MLflow logging of all training runs

---

## Architecture

```
Raw Sensor Data (simulated)
        │
        ▼
┌─────────────────┐
│   Simulator     │  Generates realistic readings based on training distributions
│ (src/data/)     │  Failure rate, sensor correlations from EDA
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Preprocessing  │  Dedup · Null check · Type encoding
│  + Feature Eng  │  6 engineered features (temp_delta, power, wear_torque, ...)
└────────┬────────┘
         │
         ▼
┌─────────────────────────────────────────────────────┐
│               Two-Stage Prediction Pipeline          │
│                                                      │
│  Stage 1: Machine Failure?   (LightGBM, AUC=0.92)   │
│         threshold = 0.773                            │
│              │                                       │
│              ▼  (only for predicted failures)        │
│  Stage 2: Which failure mode?                        │
│    ├── HDF  Random Forest     F1=0.86  thr=0.49      │
│    ├── OSF  Logistic Reg.     F1=0.60  thr=0.625     │
│    ├── PWF  LightGBM          F1=0.65  thr=0.462     │
│    └── TWF  Random Forest     F1=0.47  thr=0.47      │
└─────────────────────────────────────────────────────┘
         │
         ▼
┌──────────────┐     ┌──────────────────────┐
│  FastAPI     │     │  Streamlit Dashboard  │
│  REST API    │     │  Real-time charts     │
│  /docs UI    │     │  Failure alerts       │
└──────────────┘     └──────────────────────┘
```

---

## Dataset

| Property | Value |
|---|---|
| Source | Predictive Maintenance (synthetic industrial dataset) |
| Training samples | 136,429 (→ 135,273 after dedup) |
| Test samples | 90,954 |
| Features | 5 raw sensors + 6 engineered = 11 total |
| Target | Machine failure (binary) |
| Class imbalance | 98.43% no failure / 1.57% failure (62:1 ratio) |

### Raw Features
| Feature | Description |
|---|---|
| Type | Machine quality type — L (low), M (medium), H (high) |
| Air temperature [K] | Ambient air temperature |
| Process temperature [K] | Operating process temperature |
| Rotational speed [rpm] | Spindle/motor speed |
| Torque [Nm] | Mechanical torque on tool |
| Tool wear [min] | Cumulative tool usage time |

### Engineered Features (from EDA insights)
| Feature | Formula | Why |
|---|---|---|
| `temp_delta` | Process temp − Air temp | HDF indicator — converging temps = heat issue |
| `power` | Torque × RPM × 2π/60 | Actual mechanical power in watts |
| `wear_torque` | Tool wear × Torque | Combined mechanical stress |
| `wear_bin` | Tool wear binned 0–4 | Staged degradation level |
| `rpm_torque` | RPM × Torque | Speed-load interaction |

---

## Model Performance

### Model 1 — Machine Failure Detection

| Metric | Value |
|---|---|
| Algorithm | LightGBM (300 estimators, lr=0.05, max_depth=6) |
| AUC-ROC | **0.9203** |
| F1 Score | 0.5096 |
| Recall | 0.5000 |
| Precision | 0.5195 |
| Decision threshold | 0.773 (tuned from default 0.5) |
| Imbalance handling | SMOTE oversampling on training split only |

### Model 2 — Failure Mode Classification

| Mode | Full Name | Algorithm | F1 | Threshold |
|---|---|---|---|---|
| HDF | Heat Dissipation Failure | Random Forest | **0.86** | 0.49 |
| OSF | Overstrain Failure | Logistic Regression | 0.60 | 0.625 |
| PWF | Power/Process Failure | LightGBM | 0.65 | 0.462 |
| TWF | Tool Wear Failure | Random Forest | 0.47 | 0.47 |

### Top SHAP Features (Model 1)
1. `Rotational speed [rpm]` — low RPM is the strongest failure signal
2. `temp_delta` — small temperature gap indicates heat dissipation issues
3. `Torque [Nm]` — high torque correlates with OSF/PWF
4. `wear_torque` — combined stress metric
5. `power` — mechanical power output

---

## Project Structure

```
tata-steel-failure-prediction/
│
├── data/
│   ├── raw/              train.csv, test.csv
│   └── processed/        cleaned + feature-engineered CSVs, test_predictions.csv
│
├── models/               Trained model artifacts (.pkl) — all 9 files
│
├── notebooks/
│   ├── 01_eda.ipynb                  Exploratory data analysis
│   ├── 02_feature_engineering.ipynb  Feature creation & validation
│   ├── 03_model1_machine_failure.ipynb  Model comparison & training
│   ├── 04_model2_failure_modes.ipynb    Per-mode classifiers
│   └── 05_shap_explainability.ipynb     SHAP analysis & batch predictions
│
├── src/
│   ├── data/
│   │   ├── ingestion.py          Load & validate raw data
│   │   ├── preprocessing.py      Clean & deduplicate
│   │   ├── feature_engineering.py  6 engineered features
│   │   ├── validation.py         Pydantic input schema
│   │   └── simulator.py          Real-time sensor data simulator
│   │
│   ├── models/
│   │   ├── predict.py            Two-stage inference pipeline
│   │   ├── train.py              Full training pipeline (SMOTE + save)
│   │   ├── evaluate.py           Metrics & threshold tuning
│   │   └── mlflow_registry.py    Experiment tracking utilities
│   │
│   ├── api/
│   │   ├── main.py               FastAPI app entry point
│   │   ├── schemas.py            Pydantic request/response models
│   │   ├── predict.py            /predict, /predict/batch, /simulate endpoints
│   │   ├── gemini_insights.py    AI-generated maintenance insights
│   │   ├── dependencies.py       Singleton predictor, simulator factory
│   │   └── cache.py              Optional Redis caching
│   │
│   └── dashboard/
│       ├── app.py                Streamlit app (main entry point)
│       ├── charts.py             Plotly chart builders
│       ├── alerts.py             Failure alert table logic
│       └── components.py        Metric cards, sidebar controls
│
├── config.py             Central configuration (paths, constants)
├── requirements.txt      Python dependencies
└── .gitignore
```

---

## Quick Start

### 1. Clone and set up environment

```bash
git clone <repo-url>
cd tata-steel-failure-prediction
python -m venv venv
venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

### 2. Run the Dashboard (standalone — no API needed)

```bash
streamlit run src/dashboard/app.py
```

Open: **http://localhost:8501**

- Toggle **Run Simulation** in the sidebar
- Drag **Failure Rate** slider to 0.3+ to see more failures
- Use **Manual Prediction** form to test specific sensor values

### 3. Run the API

```bash
python -m uvicorn src.api.main:app --reload --port 8080
```

Open: **http://localhost:8080/docs** — interactive Swagger UI

### 4. View Experiment Tracking

```bash
mlflow ui --port 5000
```

Open: **http://localhost:5000**

---

## API Reference

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Server status and model load state |
| `POST` | `/predict` | Single sensor reading → failure prediction |
| `POST` | `/predict/batch` | Up to 1000 readings at once |
| `POST` | `/simulate` | Generate N simulated readings + predict |
| `GET` | `/simulate/stream` | Server-Sent Events real-time sensor feed |
| `POST` | `/insights` | AI-generated maintenance recommendation |

### Example: Single Prediction

```bash
curl -X POST http://localhost:8080/predict \
  -H "Content-Type: application/json" \
  -d '{
    "type": "H",
    "air_temperature_k": 302.0,
    "process_temperature_k": 310.5,
    "rotational_speed_rpm": 1350.0,
    "torque_nm": 58.0,
    "tool_wear_min": 210.0
  }'
```

Response:
```json
{
  "machine_failure": true,
  "machine_failure_probability": 0.91,
  "failure_modes": {
    "HDF": { "predicted": false, "probability": 0.12 },
    "OSF": { "predicted": true,  "probability": 0.71 },
    "PWF": { "predicted": false, "probability": 0.05 },
    "TWF": { "predicted": true,  "probability": 0.82 }
  },
  "timestamp": "2026-05-29T17:00:00Z"
}
```

### Real-time SSE Stream

```bash
curl -N "http://localhost:8080/simulate/stream?failure_rate=0.1&interval=1"
```

---

## Retrain Models

If you have updated data, retrain everything with one command:

```bash
python -m src.models.train
```

This will:
1. Load `data/processed/train_featured.csv`
2. Run SMOTE + train Model 1 (LightGBM)
3. Tune decision threshold
4. Train all 4 Model 2 classifiers
5. Save updated `.pkl` artifacts to `models/`
6. Log the entire run to MLflow automatically

---

## Tech Stack

| Category | Technology |
|---|---|
| ML | scikit-learn, LightGBM, XGBoost, imbalanced-learn (SMOTE) |
| Explainability | SHAP |
| Experiment Tracking | MLflow |
| API | FastAPI, Uvicorn, Pydantic |
| Dashboard | Streamlit, Plotly |
| Data | pandas, numpy |
| Caching | Redis (optional) |
| AI Insights | Google Gemini (optional) |
| Logging | Loguru |

---

## Roadmap

- [ ] Unit and integration tests (`tests/`)
- [ ] Docker + docker-compose (API + Dashboard + MLflow in one command)
- [ ] API authentication (API key / JWT)
- [ ] CI/CD with GitHub Actions
- [ ] Azure ML deployment
- [ ] Model drift monitoring
- [ ] Real sensor data ingestion (Kafka / MQTT)
