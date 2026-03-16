# ⚖️ Recidivism Prediction & Fair-ML System

## Overview
This project is an advanced Machine Learning system designed to predict the likelihood of criminal recidivism. Beyond simple prediction, the core focus is on **Algorithmic Fairness (Fair-ML)**, ensuring that the model's decisions are transparent, explained, and free from systemic biases.

The system was trained on a comprehensive dataset of 1.47M judicial records, incorporating rigorous bias audits and mitigation strategies.

---

##  Key Features

- **Predictive Analytics**: High-accuracy recidivism forecasting using ensemble models (RandomForest/XGBoost).
- **Fair-ML Integration**: Rigorous audit of racial and socio-economic biases using disparity metrics.
- **Blind Modeling**: Implementation of models designed to ignore sensitive protected attributes while maintaining high performance.
- **Expert API**: A robust FastAPI backend capable of serving real-time predictions with feature scaling.
- **Dual Interface**: Includes multiple iterations of user-friendly frontends (Next.js/React) for both technical and non-technical stakeholders.

---

##  Project Structure

- `backend_api_v2.py`: The production-ready FastAPI implementation for serving the model.
- `prediction_recidive_criminelle_final.ipynb`: The main research notebook containing EDA, training, and fairness audits.
- `clustering.ipynb`: Unsupervised learning explorations for demographic segmentation.
- `modele_recidive.joblib`: The serialized trained model (Random Forest).
- `scaler.joblib`: Feature normalization parameters.
- `frontend_v2/`: Modern web interface for the prediction system.
- `colonnes_modele.joblib`: Metadata containing the exact feature order expected by the model.

---

##  Technical Stack

- **Core**: Python 3.10+, Scikit-learn, Pandas, NumPy.
- **Serialization**: Joblib.
- **API**: FastAPI, Uvicorn, Pydantic.
- **Fairness**: Custom bias audit scripts and metrics (Disparate Impact, Equalized Odds).
- **Frontend**: Next.js / React (located in `frontend` folders).

---

##  Usage

### API Launch
To start the prediction server:
```bash
python backend_api_v2.py
```
The API will be available at `http://localhost:8000`. You can access the interactive docs at `/docs`.

### Prediction Example
Send a POST request to `/predict` with the person's features mirroring the training set columns (e.g., age, criminal history, etc.).

---

*Developed as part of my specialization in Responsible AI and Data Science for the Pratical ML course.*
