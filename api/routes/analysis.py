from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from src.services.db import get_db
from src.models.models import Image, AnalysisResult
from api.schemas.schemas import AnalysisResultResponse
from src.agents.property_analyst import property_analyst

router = APIRouter(prefix="/analysis", tags=["Analysis"])

@router.post("/run/{image_id}", response_model=AnalysisResultResponse)
async def run_analysis(image_id: str, db: AsyncSession = Depends(get_db)):
    """Run AI analysis agent on a specific image."""
    result = await db.execute(select(Image).filter(Image.id == image_id))
    image = result.scalars().first()
    
    if not image:
        raise HTTPException(status_code=404, detail="Image not found")
        
    url_to_fetch = image.enhanced_url if image.is_enhanced else image.original_url
    
    # Local mock loading
    file_path = f"data/uploads/{url_to_fetch.split('/')[-1]}"
    try:
        with open(file_path, "rb") as f:
            image_bytes = f.read()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to load image file: {e}")

    # Run LangGraph Agent
    analysis_data = await property_analyst.analyze(image_bytes)
    
    # Save results
    db_analysis = AnalysisResult(
        image_id=image_id,
        room_type=analysis_data.get("room_type"),
        condition_score=analysis_data.get("condition_score"),
        features={"items": analysis_data.get("features", [])},
        suggestions={"items": analysis_data.get("suggestions", [])},
        quality_score=9.5 if image.is_enhanced else 7.0
    )
    db.add(db_analysis)
    await db.commit()
    await db.refresh(db_analysis)
    
    # Format response mapping
    return AnalysisResultResponse(
        id=db_analysis.id,
        image_id=db_analysis.image_id,
        room_type=db_analysis.room_type,
        condition_score=db_analysis.condition_score,
        features=db_analysis.features.get("items", []),
        suggestions=db_analysis.suggestions.get("items", []),
        quality_score=db_analysis.quality_score
    )

@router.get("/{property_id}")
async def fetch_property_analysis(property_id: str, db: AsyncSession = Depends(get_db)):
    """Fetch analysis combined across all images for a property_id."""
    result = await db.execute(select(Image).filter(Image.property_id == property_id))
    images = result.scalars().all()
    
    analyses = []
    for img in images:
        a_result = await db.execute(select(AnalysisResult).filter(AnalysisResult.image_id == img.id))
        ar = a_result.scalars().first()
        if ar:
            analyses.append({
                "room_type": ar.room_type,
                "features": ar.features.get("items", []),
                "suggestions": ar.suggestions.get("items", [])
            })
            
    return {"property_id": property_id, "analyses": analyses}
