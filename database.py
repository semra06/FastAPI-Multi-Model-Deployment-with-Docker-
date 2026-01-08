import os
from dotenv import load_dotenv
from sqlmodel import create_engine, SQLModel, Session

# Load environment variables
load_dotenv()

DATABASE_URL = os.getenv("SQLALCHEMY_DATABASE_URL")

if not DATABASE_URL:
    raise RuntimeError("SQLALCHEMY_DATABASE_URL environment variable is not set")

# Create SQLAlchemy engine
engine = create_engine(
    DATABASE_URL,
    echo=False,          # True yaparsan SQL loglarını görürsün
    pool_pre_ping=True   # DB restartlarında bağlantıyı kontrol eder
)


def create_db_and_tables():
    """
    Create database tables defined in SQLModel models
    """
    SQLModel.metadata.create_all(engine)


def get_db():
    """
    FastAPI dependency that provides a DB session
    """
    with Session(engine) as session:
        yield session
