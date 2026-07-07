from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import os

from configs.settings import settings
from api.routes import images, analysis, search, properties
from src.services.db import engine
from src.models.base import Base
from src.embeddings.qdrant import vector_store

# Create upload dir for static serving
os.makedirs("data/uploads", exist_ok=True)

app = FastAPI(
    title=settings.PROJECT_NAME,
    openapi_url=f"{settings.API_V1_STR}/openapi.json"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # For development
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve uploaded static files
app.mount("/static/uploads", StaticFiles(directory="data/uploads"), name="static_uploads")

# Include routes under API path
api_router = FastAPI()
api_router.include_router(images.router)
api_router.include_router(analysis.router)
api_router.include_router(search.router)
api_router.include_router(properties.router)

app.mount(settings.API_V1_STR, api_router)

@app.on_event("startup")
async def startup_event():
    # Create DB tables locally
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    
    # Initialize Qdrant
    try:
        await vector_store.initialize()
    except Exception as e:
        print(f"Failed to intialize Qdrant. Check configuration. Error: {e}")

@app.get("/health")
def health_check():
    return {"status": "ok", "project": settings.PROJECT_NAME}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=True)
