"""
Standalone Product Review Analysis with LangChain
(For local testing – NOT FastAPI)
"""

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy
from langchain.chat_models import init_chat_model

from models import ProductReview

load_dotenv()

# -----------------------------
# Initialize Gemini LLM
# -----------------------------
model = init_chat_model(
    model="gemini-2.5-flash-lite",
    model_provider="google_genai",
    max_tokens=500
)

# -----------------------------
# Create LangChain Agent
# -----------------------------
agent = create_agent(
    model=model,
    tools=[],
    response_format=ToolStrategy(schema=ProductReview),
    system_prompt="Analyze product reviews and extract structured data."
)

# -----------------------------
# Sample Test Reviews
# -----------------------------
sample_reviews = [
    {
        "user": "john_doe",
        "product": "Wireless Headphones XYZ",
        "review": "Amazing product! 5 stars. Quick delivery and great quality, but quite pricey."
    },
    {
        "user": "jane_smith",
        "product": "Smart Watch ABC",
        "review": "Decent watch but battery life is disappointing. 3 stars."
    }
]

# -----------------------------
# Run Test
# -----------------------------
if __name__ == "__main__":
    for sample in sample_reviews:
        result = agent.invoke({
            "messages": [
                {
                    "role": "user",
                    "content": f"Analyze this review: '{sample['review']}'"
                }
            ]
        })

        structured = result["structured_response"]

        print("-" * 60)
        print(f"User: {sample['user']}")
        print(f"Product: {sample['product']}")
        print("LLM Output:")
        print(structured)
