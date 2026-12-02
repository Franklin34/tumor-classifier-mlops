import mlflow
import pandas as pd
from fastapi import FastAPI

mlflow.set_tracking_uri("sqlite:///mlflow.db")
model = mlflow.pyfunc.load_model("models:/tumor-classifier@champion")

app = FastAPI()

@app.get("/healthz")
def healthz():
    return {"status": "ok"}

@app.post("/predict")
def predict(rows: list[dict]):
    preds = model.predict(pd.DataFrame(rows))
    return {"predictions": [int(p) for p in preds]}