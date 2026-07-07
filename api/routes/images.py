from fastapi import APIRouter, UploadFile, File, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession
from src.services.db import get_db
from src.models.models import Image
from api.schemas.schemas import ImageResponse
from src.pipelines.enhancement import enhancer_pipeline
from src.embeddings.qdrant import vector_store
from src.services.storage import upload_image_bytes
import cv2
import numpy as np
import uuid

router = APIRouter(prefix="/images", tags=["Images"])

@router.post("/upload", response_model=ImageResponse)
async def upload_image(property_id: str = None, file: UploadFile = File(...), db: AsyncSession = Depends(get_db)):
    """Upload an image, optionally assigning it to a property, and trigger processing pipeline."""
    contents = await file.read()
    
    # Needs processing into cv2 for pipelines
    nparr = np.frombuffer(contents, np.uint8)
    img_cv2 = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    # Upload original
    filename = f"{uuid.uuid4()}_{file.filename}"
    original_url = await upload_image_bytes(contents, filename)
    
    # Create DB entry
    db_image = Image(
        property_id=property_id,
        original_url=original_url,
        is_enhanced=False
    )
    db.add(db_image)
    await db.commit()
    await db.refresh(db_image)
    
    # Process enhancement inline (would use Celery or similar in heavy prod)
    enhanced_img, metadata = enhancer_pipeline.enhance(img_cv2, enhance_faces=True)
    
    # Upload enhanced
    _, buffer = cv2.imencode('.jpg', enhanced_img)
    enhanced_url = await upload_image_bytes(buffer.tobytes(), f"enhanced_{filename}")
    
    # Update DB
    db_image.enhanced_url = enhanced_url
    db_image.is_enhanced = True
    await db.commit()
    await db.refresh(db_image)
    
    # Upsert to Qdrant
    await vector_store.upsert_image(
        property_id=property_id or "unassigned", 
        image_id=db_image.id, 
        image_cv2=enhanced_img
    )
    
    return db_image
