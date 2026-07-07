from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field
from typing import Optional

class Settings(BaseSettings):
    """Application settings using Pydantic BaseSettings."""
    
    # Environment
    ENVIRONMENT: str = Field(default="development")
    DEBUG: bool = Field(default=True)
    
    # API
    API_V1_STR: str = "/api"
    PROJECT_NAME: str = "PropVisionAI"
    
    # Database (Supabase/PostgreSQL) - Updated to be SQLite as a mock if URL fails
    DATABASE_URL: str = Field(default="sqlite+aiosqlite:///./propvision.db")
    
    # Redis
    REDIS_URL: str = Field(default="redis://localhost:6379/0")
    
    # Qdrant
    QDRANT_URL: str = Field(default="http://localhost:6333")
    QDRANT_API_KEY: Optional[str] = None
    
    # External APIs
    GEMINI_API_KEY: str = Field(default="")
    OPENAI_API_KEY: Optional[str] = None
    
    # Supabase (Storage, auth)
    SUPABASE_URL: str = Field(default="")
    SUPABASE_KEY: str = Field(default="")
    
    # AWS/Storage (If not using Supabase Storage)
    STORAGE_BUCKET: str = Field(default="propvision-images")
    
    # Model configuration
    MODEL_CONFIG_PATH: str = Field(default="configs/config.yaml")

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

settings = Settings()
