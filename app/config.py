from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    openai_api_key: str = ""
    google_api_key: str = ""
    embedding_provider: str = "openai"
    llm_provider: str = "openai"
    chroma_persist_dir: str = "./chroma_db"
    bm25_index_dir: str = "./bm25_indexes"
    redis_url: str = "redis://localhost:6379/0"
    session_ttl_seconds: int = 86400

    class Config:
        env_file = ".env"
        case_sensitive = False


settings = Settings()
