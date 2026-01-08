import joblib
import numpy as np
import threading
from datetime import datetime

from fastapi.routing import APIRouter
from fastapi import Depends, Request, HTTPException
from sqlmodel import Session
from tensorflow import keras

from database import get_db
from models import TensorflowPrediction, RequestText

router = APIRouter(prefix="/prediction", tags=["TensorFlow"])

# Thread lock (TensorFlow için önemli)
_model_lock = threading.Lock()

# Load tokenizer and TensorFlow model
tokenizer = joblib.load("saved_models/tokenizer.pkl")
model = keras.models.load_model("saved_models/tensorflow_model.h5")

MAX_LEN = 100
THRESHOLD = 0.5


def preprocess_text(text: str) -> np.ndarray:
    sequences = tokenizer.texts_to_sequences([text])
    padded = np.zeros((1, MAX_LEN), dtype=np.int32)

    seq = sequences[0] if sequences else []
    truncated = seq[:MAX_LEN]

    if truncated:
        padded[0, -len(truncated):] = truncated

    return padded


def predict_sentiment(text: str):
    processed = preprocess_text(text)

    with _model_lock:
        prob = float(model.predict(processed, verbose=0)[0][0])

    sentiment = "positive" if prob >= THRESHOLD else "negative"
    confidence = prob if prob >= THRESHOLD else 1.0 - prob

    return sentiment, confidence


def insert_prediction(
    text: str,
    sentiment: str,
    confidence: float,
    client_ip: str,
    db: Session
):
    record = TensorflowPrediction(
        text=text,
        sentiment=sentiment,
        confidence=confidence,
        client_ip=client_ip,
        created_at=datetime.utcnow()
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    return record


@router.post("/tensorflow")
def tensorflow_sentiment_analysis(
    request: RequestText,
    fastapi_req: Request,
    db: Session = Depends(get_db)
):
    text = request.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Text cannot be empty")

    sentiment, confidence = predict_sentiment(text)

    record = insert_prediction(
        text=text,
        sentiment=sentiment,
        confidence=confidence,
        client_ip=fastapi_req.client.host if fastapi_req.client else "unknown",
        db=db
    )

    return {
        "sentiment": sentiment,
        "confidence": confidence,
        "db_record_id": record.id
    }
