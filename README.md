FastAPI Multi-Model Deployment with Docker

This project demonstrates a multi-model FastAPI application deployed using Docker, integrated with PostgreSQL, and serving four different machine learning endpoints.
All models are serialized using pickle/joblib, and MLflow is intentionally not used, as required.

📌 Project Overview

The application provides:

A LangChain-based LLM endpoint for product review sentiment analysis

A TensorFlow/Keras deep learning endpoint for text sentiment analysis

A Scikit-learn regression model for advertising revenue prediction

A Scikit-learn classification model for Iris flower classification

Persistent storage of all prediction results in PostgreSQL

Full Dockerized deployment with an optimized multi-stage Dockerfile


Project Structure
project/
├── main.py                 # FastAPI application entry point
├── models.py               # SQLModel database & request models
├── database.py             # Database connection and setup
├── requirements.txt        # Python dependencies
├── Dockerfile              # Multi-stage optimized Dockerfile
├── routers/                # API endpoint routers
│   ├── product_review_llm.py
│   ├── tensorflow_fastapi.py
│   ├── advertising.py
│   └── iris.py
└── saved_models/           # Serialized ML models
    ├── advertising_model.pkl
    ├── iris_model.pkl
    ├── label_encoder.pkl
    ├── tensorflow_model.pkl
    └── tokenizer.pkl
API Endpoints
1️⃣ Product Review (LLM)

POST /product-review

Purpose: Analyze product reviews using a LangChain-based LLM

Input:

{
  "user": "john_doe",
  "product": "Wireless Headphones",
  "review": "Great sound quality but battery life is short."
}


Output:

{
  "sentiment": "positive",
  "confidence": 0.82,
  "key_points": ["great sound", "short battery life"]
}

2️⃣ TensorFlow Sentiment Analysis

POST /prediction/tensorflow

Purpose: Text sentiment analysis using TensorFlow/Keras

Input:

{
  "text": "This product is amazing!"
}


Output:

{
  "sentiment": "positive",
  "confidence": 0.91,
  "db_record_id": 12
}

3️⃣ Advertising Revenue Prediction

POST /advertising

Purpose: Predict advertising revenue

Input:

{
  "tv": 230.1,
  "radio": 37.8,
  "newspaper": 69.2
}


Output:

{
  "predicted_revenue": 22.5
}

4️⃣ Iris Classification

POST /iris

Purpose: Predict Iris flower species

Input:

{
  "SepalLengthCm": 5.1,
  "SepalWidthCm": 3.5,
  "PetalLengthCm": 1.4,
  "PetalWidthCm": 0.2
}


Output:

{
  "species": "Iris-setosa",
  "confidence": 0.97
}

🗄️ Database Integration

Database: PostgreSQL

ORM: SQLModel / SQLAlchemy

Stored Data:

Input features

Model predictions

Confidence scores

Client IP addresses

Timestamps

All database credentials are managed via environment variables.

🔐 Environment Variables

Create a .env file or pass variables directly when running Docker:

SQLALCHEMY_DATABASE_URL=postgresql://train:train@postgres:5432/traindb
GOOGLE_API_KEY=your_google_api_key

🐳 Docker Usage
🔹 Build Docker Image
docker build -t semra06/vbo-mlops7-fastapi:1.0 .

🔹 Run with Existing PostgreSQL Container
docker run -d \
  -p 8000:8000 \
  -e SQLALCHEMY_DATABASE_URL=postgresql://train:train@host.docker.internal:5432/traindb \
  -e GOOGLE_API_KEY=your_google_api_key \
  semra06/vbo-mlops7-fastapi:1.0

🔹 Health Check
curl http://localhost:8000/health


Expected response:

{ "status": "ok" }

🔹 API Documentation

FastAPI Swagger UI:

http://localhost:8000/docs

Docker Hub Deployment
docker login
docker tag semra06/vbo-mlops7-fastapi:1.0 semra06/vbo-mlops7-fastapi:1.0
docker push semra06/vbo-mlops7-fastapi:1.0