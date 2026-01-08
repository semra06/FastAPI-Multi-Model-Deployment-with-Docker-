import json
from typing import List
from datetime import datetime

from fastapi.routing import APIRouter
from fastapi import Depends
from sqlmodel import Session

from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy
from langchain.chat_models import init_chat_model

from models import AnalyzedReview, ProductReview, ProductReviewRate
from database import get_db
from dotenv import load_dotenv

load_dotenv()

router = APIRouter()

# Initialize Gemini LLM
model = init_chat_model(
    model="gemini-2.5-flash-lite",
    model_provider="google_genai",
    max_tokens=500
)

# Create LangChain agent
agent = create_agent(
    model=model,
    tools=[],
    response_format=ToolStrategy(schema=ProductReview),
    system_prompt="Analyze product reviews and extract structured data."
)

def save_review_analysis(
    user_info: str,
    review: str,
    product: str,
    rate: int,
    sentiment: str,
    key_points: List[str],
    db: Session
) -> ProductReviewRate:
    """
    Save LLM analysis result into PostgreSQL
    """

    key_points_json = json.dumps(key_points) if key_points else None

    record = ProductReviewRate(
        user_info=user_info,
        review=review,
        product=product,
        rate=rate,
        sentiment=sentiment,
        key_points=key_points_json,
        created_at=datetime.utcnow()
    )

    db.add(record)
    db.commit()
    db.refresh(record)

    return record


@router.post("/llm/chat")
def analyze_review(
    request: AnalyzedReview,
    db: Session = Depends(get_db)
):
    """
    Analyze product review using LLM and store result in DB
    """

    result = agent.invoke({
        "messages": [
            {
                "role": "user",
                "content": f"Analyze this review: '{request.review}'"
            }
        ]
    })

    structured = result["structured_response"]

    record = save_review_analysis(
        user_info=request.user,
        review=request.review,
        product=request.product,
        rate=structured.rating,
        sentiment=structured.sentiment,
        key_points=structured.key_points,
        db=db
    )

    return {
        "product": record.product,
        "sentiment": record.sentiment,
        "rate": record.rate,
        "key_points": json.loads(record.key_points)
    }
