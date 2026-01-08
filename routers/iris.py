from fastapi.routing import APIRouter
from fastapi import Depends, Request
from sqlmodel import Session
from database import get_db
from models import RequestIris, Iris
import joblib
import numpy as np

router = APIRouter()

# -------------------------------------------------
# Load models from pickle (Docker-safe absolute path)
# -------------------------------------------------
iris_classifier = joblib.load(
    "/app/saved_models/01.knn_with_iris_dataset.pkl"
)
iris_encoder = joblib.load(
    "/app/saved_models/02.iris_label_encoder.pkl"
)

# -------------------------------------------------
# Prediction logic
# -------------------------------------------------
def make_iris_prediction(estimator, encoder, input_data: RequestIris):
    data = np.array([[
        input_data.SepalLengthCm,
        input_data.SepalWidthCm,
        input_data.PetalLengthCm,
        input_data.PetalWidthCm
    ]])

    probs = estimator.predict_proba(data)
    class_idx = probs.argmax(axis=1)

    prediction = encoder.inverse_transform(class_idx)[0]
    confidence = float(probs.max())

    return prediction, confidence

# -------------------------------------------------
# Insert prediction into database
# -------------------------------------------------
def insert_iris(
    request: RequestIris,
    prediction: str,
    confidence: float,
    client_ip: str,
    db: Session
):
    new_iris = Iris(
        sepal_length=request.SepalLengthCm,
        sepal_width=request.SepalWidthCm,
        petal_length=request.PetalLengthCm,
        petal_width=request.PetalWidthCm,
        prediction=prediction,
        confidence=confidence,
        client_ip=client_ip
    )

    db.add(new_iris)
    db.commit()
    db.refresh(new_iris)
    return new_iris

# -------------------------------------------------
# API endpoint
# -------------------------------------------------
@router.post("/prediction/iris")
def predict_iris(
    request: RequestIris,
    fastapi_req: Request,
    db: Session = Depends(get_db)
):
    prediction, confidence = make_iris_prediction(
        iris_classifier,
        iris_encoder,
        request
    )

    record = insert_iris(
        request=request,
        prediction=prediction,
        confidence=confidence,
        client_ip=fastapi_req.client.host,
        db=db
    )

    return {
        "prediction": prediction,
        "confidence": confidence,
        "db_record_id": record.id
    }
