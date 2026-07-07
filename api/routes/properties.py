from fastapi import APIRouter, Depends, Query
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from typing import List
from src.services.db import get_db
from src.models.models import Property
from api.schemas.schemas import PropertyResponse

router = APIRouter(prefix="/properties", tags=["Properties"])

@router.get("/", response_model=List[PropertyResponse])
async def list_properties(skip: int = Query(0), limit: int = Query(10), db: AsyncSession = Depends(get_db)):
    """List all properties with pagination."""
    result = await db.execute(select(Property).offset(skip).limit(limit))
    properties = result.scalars().all()
    return properties
