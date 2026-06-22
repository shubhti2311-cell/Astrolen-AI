import os
import logging
from pydantic_settings import BaseSettings

# Setup basic logging for AstroLens AI
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("AstroLensConfig")

class Settings(BaseSettings):
    """
    Project settings configuration using Pydantic.
    Allows easy environment variable overriding.
    """
    PROJECT_NAME: str = "AstroLens AI"
    VERSION: str = "1.0.0"
    API_V1_STR: str = "/api"
    
    # SQLite / PostgreSQL configuration
    # Beginner Note: We use SQLite for easy development, but we describe SQLALCHEMY_DATABASE_URL
    # in a way that is fully compatible with robust PostgreSQL databases when migrating.
    DATABASE_URL: str = os.getenv("DATABASE_URL", "sqlite:///./astrolens.db")
    
    # CORS Origins (allow the React frontend to communicate with local FastAPI server)
    CORS_ORIGINS: list = ["*"]
    
    class Config:
        case_sensitive = True

settings = Settings()
logger.info(f"Loaded {settings.PROJECT_NAME} configuration with database: {settings.DATABASE_URL.split('@')[-1]}")
