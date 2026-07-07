from fastapi import APIRouter, UploadFile, File, Depends, Query
from typing import List
from api.schemas.schemas import SearchResponse, SearchRequest
from src.embeddings.qdrant import vector_store
import cv2
import numpy as np

router = APIRouter(prefix="/search", tags=["Vector Search"])

@router.post("/similar/image", response_model=SearchResponse)
async def search_similar_by_image(limit: int = 5, file: UploadFile = File(...)):
    """Search similar properties using an uploaded image."""
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    img_cv2 = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    results = await vector_store.search_similar_images(query_img_cv2=img_cv2, limit=limit)
    return {"results": results}

@router.post("/similar/text", response_model=SearchResponse)
async def search_similar_by_text(request: SearchRequest):
    """Search similar properties using a text query."""
    if not request.query_text:
        return {"results": []}
        
    results = await vector_store.search_similar_images(query_text=request.query_text, limit=request.limit)
    return {"results": results}
