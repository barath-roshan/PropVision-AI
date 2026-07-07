from pydantic import BaseModel, ConfigDict
from typing import List, Optional, Dict, Any
from datetime import datetime

class PropertyBase(BaseModel):
    title: Optional[str] = None
    description: Optional[str] = None
    address: Optional[str] = None
    price: Optional[float] = None

class PropertyCreate(PropertyBase):
    pass

class PropertyResponse(PropertyBase):
    id: str
    created_at: datetime
    
    model_config = ConfigDict(from_attributes=True)

class ImageResponse(BaseModel):
    id: str
    property_id: Optional[str] = None
    original_url: str
    enhanced_url: Optional[str] = None
    is_enhanced: bool
    created_at: datetime
    
    model_config = ConfigDict(from_attributes=True)

class AnalysisResultResponse(BaseModel):
    id: str
    image_id: str
    room_type: Optional[str] = None
    condition_score: Optional[int] = None
    features: List[str] = []
    suggestions: List[str] = []
    quality_score: Optional[float] = None
    
    model_config = ConfigDict(from_attributes=True)

class SearchRequest(BaseModel):
    query_text: Optional[str] = None
    limit: int = 5
    
class SearchResponse(BaseModel):
    results: List[Dict[str, Any]]
