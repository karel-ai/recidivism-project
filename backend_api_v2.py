from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import pandas as pd
from typing import Dict, Any
from contextlib import asynccontextmanager

app = FastAPI(title="Recidivism Prediction API")

MODEL_PATH = "modele_recidive.joblib"
COLUMNS_PATH = "colonnes_modele.joblib"
SCALER_PATH = "scaler.joblib"

# Models and metadata
model = None
expected_columns = None
scaler = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global model, expected_columns, scaler
    try:
        model = joblib.load(MODEL_PATH)
        expected_columns = joblib.load(COLUMNS_PATH)
        try:
            scaler = joblib.load(SCALER_PATH)
        except Exception:
            pass
    except Exception as e:
        print(f"Server initialization error: {e}")
    yield

app = FastAPI(title="Recidivism API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class PredictReq(BaseModel):
    features: Dict[str, Any]

@app.post("/predict")
def predict(request: PredictReq):
    if not model or not expected_columns:
        raise HTTPException(status_code=500, detail="Model unavailable")
    
    df = pd.DataFrame([request.features])
    for col in expected_columns:
        if col not in df.columns:
            df[col] = 0
            
    df = df[list(expected_columns)]
    
    try:
        # Appliquer le scaler s'il existe (les colonnes doivent correspondre au scaler)
        if scaler and getattr(scaler, "feature_names_in_", None) is not None:
            scaler_cols = list(scaler.feature_names_in_)
            # Extraire uniquement les colonnes que le scaler connait, s'assurer qu'elles existent
            cols_to_scale = [col for col in scaler_cols if col in df.columns]
            
            if len(cols_to_scale) > 0:
                # Créer un DataFrame temporaire pour le scaler
                # S'assurer que les features sont dans l'ordre exact attendu par le scaler
                df_scale = pd.DataFrame(columns=scaler_cols)
                for col in scaler_cols:
                    if col in df.columns:
                        df_scale[col] = df[col]
                    else:
                        df_scale[col] = 0.0 # Fallback 
                
                # Transformer  
                scaled_values = scaler.transform(df_scale)
                
                # Réinjecter dans le vrai DataFrame
                for i, col in enumerate(scaler_cols):
                    if col in df.columns:
                        df.loc[:, col] = scaled_values[:, i]
                        
        pred = model.predict(df)
        prob = model.predict_proba(df).tolist()[0] if hasattr(model, "predict_proba") else None
        return {"prediction": int(pred[0]), "probabilities": prob}
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/columns")
def get_columns():
    if not expected_columns:
        raise HTTPException(status_code=500, detail="Columns unavailable")
    return {"columns": list(expected_columns)}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
