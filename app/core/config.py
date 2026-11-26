import os
from typing import Optional

try:
    from pydantic_settings import BaseSettings, SettingsConfigDict
    class Settings(BaseSettings):
        PROJECT_NAME: str = "Enterprise Multi-Agent AI Platform"
        VERSION: str = "1.0.0"
        ENVIRONMENT: str = "development"
        HOST: str = "0.0.0.0"
        PORT: int = 8000
        OPENAI_API_KEY: Optional[str] = None
        MODEL_NAME: str = "gpt-4o-mini"
        QDRANT_HOST: str = "localhost"
        QDRANT_PORT: int = 6333
        QDRANT_COLLECTION: str = "enterprise_knowledge"
        MAX_REVISION_LOOPS: int = 3
        EVALUATION_SCORE_THRESHOLD: float = 0.85
        model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

except ImportError:
    from pydantic import BaseModel
    class Settings(BaseModel):
        PROJECT_NAME: str = "Enterprise Multi-Agent AI Platform"
        VERSION: str = "1.0.0"
        ENVIRONMENT: str = os.getenv("ENVIRONMENT", "development")
        HOST: str = os.getenv("HOST", "0.0.0.0")
        PORT: int = int(os.getenv("PORT", 8000))
        OPENAI_API_KEY: Optional[str] = os.getenv("OPENAI_API_KEY")
        MODEL_NAME: str = os.getenv("MODEL_NAME", "gpt-4o-mini")
        QDRANT_HOST: str = os.getenv("QDRANT_HOST", "localhost")
        QDRANT_PORT: int = int(os.getenv("QDRANT_PORT", 6333))
        QDRANT_COLLECTION: str = os.getenv("QDRANT_COLLECTION", "enterprise_knowledge")
        MAX_REVISION_LOOPS: int = int(os.getenv("MAX_REVISION_LOOPS", 3))
        EVALUATION_SCORE_THRESHOLD: float = float(os.getenv("EVALUATION_SCORE_THRESHOLD", 0.85))

settings = Settings()
