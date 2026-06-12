# LoanGuard 🛡️

Loan default prediction API built using FastAPI and ML (XGBoost/CatBoost).

## 🚀 Features
- Predict loan default risk
- Returns prediction + probability
- Custom feature engineering pipeline
- REST API (no frontend)

## ⚙️ Setup
```bash
uv sync
uvicorn prediction:app --reload
```

## 📡 Endpoint

`POST /predict`

Send borrower data in JSON → get:

```json
{
  "prediction": 0,
  "default_probability": 0.44
}
```

## 🧠 Model

- ROC-AUC ~ 0.70
- Tree-based model with engineered financial features
