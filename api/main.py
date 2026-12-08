import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from src.features.timeline import realign_history_to_today
from src.loaders.m5 import load_m5
from src.models.prediction import predict_future_demand


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
SERIES_PATH = DATA_DIR / "m5_lightgbm_forecast_3500.csv"
MODEL_PATH = DATA_DIR / "m5_lightgbm_final_3500.joblib"
METRICS_PATH = DATA_DIR / "backtest_summary.csv"
# M5 s'arrête en juin 2016 : par défaut, l'historique est recalé sur la date du jour
# pour que les prévisions commencent aujourd'hui. FORECAST_REALTIME=0 pour désactiver.
REALTIME = os.getenv("FORECAST_REALTIME", "1").lower() not in ("0", "false", "no")


class ForecastRequest(BaseModel):
    unique_id: str
    horizon: Literal[7, 28] = 28


class ForecastPoint(BaseModel):
    ds: str
    y_hat: float


class ForecastResponse(BaseModel):
    unique_id: str
    horizon: int
    forecast: list[ForecastPoint]


class HistoryPoint(BaseModel):
    ds: str
    y: float


class PredictionResponse(BaseModel):
    unique_id: str
    horizon: int
    history: list[HistoryPoint]
    forecast: list[ForecastPoint]
    explanations: list[dict]
    assumptions: list[str]


app = FastAPI(
    title="Demand Forecast API",
    description="API for M5 demand forecasts, backtesting metrics and explanations.",
    version="1.0.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def load_series_ids() -> tuple[str, ...]:
    if not SERIES_PATH.exists():
        raise HTTPException(status_code=503, detail="M5 series catalog is unavailable.")
    series = pd.read_csv(SERIES_PATH, usecols=["unique_id"])["unique_id"]
    return tuple(sorted(series.astype(str).unique().tolist()))


@lru_cache(maxsize=1)
def load_final_model():
    if not MODEL_PATH.exists():
        raise HTTPException(status_code=503, detail="Final LightGBM model is unavailable.")
    return joblib.load(MODEL_PATH)


@lru_cache(maxsize=32)
def load_series_history(unique_id: str) -> pd.DataFrame:
    return load_m5(unique_id=unique_id, use_cache=False)


def load_metrics() -> pd.DataFrame:
    if not METRICS_PATH.exists():
        raise HTTPException(status_code=503, detail="Backtest artifact is unavailable.")
    return pd.read_csv(METRICS_PATH, parse_dates=["cutoff"])


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "series_catalog": SERIES_PATH.exists(),
        "model_artifact": MODEL_PATH.exists(),
        "metrics_artifact": METRICS_PATH.exists(),
    }


@app.get("/series")
def list_series() -> dict:
    series = load_series_ids()
    return {"count": len(series), "series": series}


@app.get("/forecast", response_model=ForecastResponse)
def forecast(
    unique_id: str = Query(..., description="M5 unique_id such as HOBBIES_1_001_CA_1"),
    horizon: int = 28,
) -> ForecastResponse:
    if horizon not in (7, 28):
        raise HTTPException(status_code=422, detail="Horizon must be 7 or 28.")
    result = predict(ForecastRequest(unique_id=unique_id, horizon=horizon))
    return ForecastResponse(
        unique_id=result.unique_id,
        horizon=result.horizon,
        forecast=result.forecast,
    )


@app.post("/forecast", response_model=ForecastResponse)
def forecast_post(request: ForecastRequest) -> ForecastResponse:
    return forecast(unique_id=request.unique_id, horizon=request.horizon)


@app.post("/predict", response_model=PredictionResponse)
def predict(request: ForecastRequest) -> PredictionResponse:
    if request.unique_id not in load_series_ids():
        raise HTTPException(status_code=404, detail=f"Unknown M5 series: {request.unique_id}")

    try:
        history = load_series_history(request.unique_id)
        if REALTIME:
            history = realign_history_to_today(history)
        model = load_final_model()
        predictions, explanations = predict_future_demand(
            model,
            history,
            request.unique_id,
            horizon=request.horizon,
        )
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=503,
            detail="M5 source files are unavailable. Download the M5 dataset first.",
        ) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    history_rows = history.loc[
        history["unique_id"].eq(request.unique_id)
    ].sort_values("ds").tail(56)
    return PredictionResponse(
        unique_id=request.unique_id,
        horizon=request.horizon,
        history=[
            HistoryPoint(ds=row.ds.strftime("%Y-%m-%d"), y=float(row.y))
            for row in history_rows.itertuples(index=False)
        ],
        forecast=[
            ForecastPoint(ds=row.ds.strftime("%Y-%m-%d"), y_hat=float(row.y_hat))
            for row in predictions.itertuples(index=False)
        ],
        explanations=explanations,
        assumptions=[
            *(
                [
                    "les dates sont recalées sur le calendrier réel : l'historique M5 "
                    "(arrêté en 2016) est décalé par semaines entières pour finir hier"
                ]
                if REALTIME
                else []
            ),
            "les dates à venir servent à tenir compte des jours de la semaine",
            "le dernier prix connu reste identique",
            "aucune promotion ni événement futur n'est fourni à l'estimation",
        ],
    )


@app.get("/metrics")
def metrics(model: str | None = None) -> dict:
    summary = load_metrics()
    if model:
        summary = summary[summary["model"].astype(str).str.lower() == model.lower()]
    if summary.empty:
        raise HTTPException(status_code=404, detail=f"Unknown model: {model}")

    records = []
    for row in summary.itertuples(index=False):
        records.append({
            "model": row.model,
            "fold": int(row.fold),
            "cutoff": row.cutoff.strftime("%Y-%m-%d"),
            "mae": float(row.mae),
            "rmse": float(row.rmse),
            "smape": float(row.smape),
            "mase": float(row.mase),
        })

    lightgbm = summary[summary["model"] == "lightgbm"]
    averaged = lightgbm if not lightgbm.empty else summary
    numeric = averaged[["mae", "rmse", "smape", "mase"]]
    averages = numeric.mean(numeric_only=True).to_dict()
    return {
        "folds": records,
        "average": {key: float(value) for key, value in averages.items()},
    }


@app.get("/explanation/{unique_id}")
def explanation(unique_id: str, horizon: int = 28) -> dict:
    if horizon not in (7, 28):
        raise HTTPException(status_code=422, detail="Horizon must be 7 or 28.")
    result = predict(ForecastRequest(unique_id=unique_id, horizon=horizon))
    first_explanation = result.explanations[0]
    return {
        "unique_id": unique_id,
        "summary": first_explanation["summary"],
        "factors": first_explanation["top_factors"],
    }


@app.get("/export/{unique_id}")
def export_forecast(unique_id: str, horizon: int = 28) -> StreamingResponse:
    if horizon not in (7, 28):
        raise HTTPException(status_code=422, detail="Horizon must be 7 or 28.")
    result = forecast(unique_id=unique_id, horizon=horizon)
    rows = pd.DataFrame([point.model_dump() for point in result.forecast])
    rows.insert(0, "unique_id", unique_id)
    csv = rows.to_csv(index=False)
    return StreamingResponse(
        iter([csv]),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="forecast_{unique_id}_{horizon}.csv"'},
    )