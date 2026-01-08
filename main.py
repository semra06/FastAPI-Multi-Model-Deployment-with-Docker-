from fastapi import FastAPI
from dotenv import load_dotenv

from database import create_db_and_tables
from routers import (
    product_review_llm,
    iris,
    advertising
    # tensorflow_fastapi  ❌ CPU uyumsuzluğu nedeniyle devre dışı
)

# Load environment variables (.env)
load_dotenv()

app = FastAPI(
    title="FastAPI Multi-Model ML Application",
    description="LLM and Classical ML models served via FastAPI",
    version="1.0.0"
)

# ---------- STARTUP ----------
@app.on_event("startup")
def on_startup():
    create_db_and_tables()


# ---------- ROUTERS ----------
app.include_router(
    product_review_llm.router,
    prefix="/product-review",
    tags=["Product Review LLM"]
)

app.include_router(
    iris.router,
    prefix="/iris",
    tags=["Iris Classification"]
)

app.include_router(
    advertising.router,
    prefix="/advertising",
    tags=["Advertising Revenue Prediction"]
)

# ❌ TensorFlow router bilinçli olarak kapalı
# app.include_router(
#     tensorflow_fastapi.router,
#     prefix="/tensorflow",
#     tags=["TensorFlow Sentiment Analysis"]
# )


# ---------- HEALTH CHECK ----------
@app.get("/health", tags=["Health"])
def health_check():
    return {"status": "ok"}


# ---------- ROOT ----------
@app.get("/", tags=["Root"])
def root():
    return {
        "message": "Welcome to the FastAPI Multi-Model ML & LLM Application"
    }
