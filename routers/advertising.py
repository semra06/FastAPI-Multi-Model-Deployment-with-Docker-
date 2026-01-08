from fastapi.routing import APIRouter
from fastapi import Depends, Request
from sqlmodel import Session
from pathlib import Path
import joblib

from models import Advertising, RequestAdvertising
from database import get_db

router = APIRouter()

# ---------- MODEL PATH (Docker + Local SAFE) ----------
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "saved_models" / "advertising_model.pkl"

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")

# Load model
advertising_estimator = joblib.load(MODEL_PATH)


# ---------- PREDICTION ----------
def make_advertising_prediction(estimator, input_data):
    data = [[
        input_data.tv,
        input_data.radio,
        input_data.newspaper
    ]]
    prediction = estimator.predict(data)
    return float(prediction[0])


# ---------- DB INSERT ----------
def insert_advertising(request, prediction, client_ip, db):
    new_advertising = Advertising(
        tv=request.tv,
        radio=request.radio,
        newspaper=request.newspaper,
        prediction=prediction,
        client_ip=client_ip
    )
    db.add(new_advertising)
    db.commit()
    db.refresh(new_advertising)
    return new_advertising


# ---------- API ENDPOINT ----------
@router.post("/prediction/advertising")
def predict_advertising(
    request: RequestAdvertising,
    fastapi_req: Request,
    db: Session = Depends(get_db)
):
    prediction = make_advertising_prediction(advertising_estimator, request)

    record = insert_advertising(
        request=request,
        prediction=prediction,
        client_ip=fastapi_req.client.host,
        db=db
    )

    return {
        "prediction": prediction,
        "db_record_id": record.id
    }
