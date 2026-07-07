import uuid
from typing import List, Dict, Any
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from PIL import Image
import yaml
import numpy as np

try:
    from transformers import CLIPProcessor, CLIPModel
    import torch
    has_clip = True
except ImportError:
    has_clip = False

from configs.settings import settings
from src.utils.image_utils import cv2_to_pil


class VectorStore:
    """Manages Qdrant vector database connection and CLIP embeddings."""
    def __init__(self):
        with open(settings.MODEL_CONFIG_PATH, 'r') as f:
            self.config = yaml.safe_load(f)['embeddings']
            
        self.client = AsyncQdrantClient(url=settings.QDRANT_URL, api_key=settings.QDRANT_API_KEY)
        self.collection_name = self.config['collection_name']
        self.vector_size = self.config['vector_size']
        
        if has_clip:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self.model = CLIPModel.from_pretrained(self.config['clip_model']).to(self.device)
            self.processor = CLIPProcessor.from_pretrained(self.config['clip_model'])
        
    async def initialize(self):
        """Ensure collection exists."""
        try:
            collections = await self.client.get_collections()
            exists = any(c.name == self.collection_name for c in collections.collections)
            
            if not exists:
                await self.client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=VectorParams(size=self.vector_size, distance=Distance.COSINE),
                )
            print(f"Qdrant collection {self.collection_name} ready.")
        except Exception as e:
            print(f"Qdrant connection failed, is it running? Error: {e}")

    def _get_image_embedding(self, image: Image.Image) -> List[float]:
        if not has_clip: return [0.0] * self.vector_size
        inputs = self.processor(images=image, return_tensors="pt").to(self.device)
        with torch.no_grad():
            image_features = self.model.get_image_features(**inputs)
        
        # Normalize
        image_features = image_features / image_features.norm(p=2, dim=-1, keepdim=True)
        return image_features.cpu().numpy().flatten().tolist()
        
    def _get_text_embedding(self, text: str) -> List[float]:
        if not has_clip: return [0.0] * self.vector_size
        inputs = self.processor(text=text, return_tensors="pt", padding=True).to(self.device)
        with torch.no_grad():
            text_features = self.model.get_text_features(**inputs)
            
        text_features = text_features / text_features.norm(p=2, dim=-1, keepdim=True)
        return text_features.cpu().numpy().flatten().tolist()

    async def upsert_image(self, property_id: str, image_id: str, image_cv2: np.ndarray, metadata: Dict[str, Any] = None):
        """Generate CLIP embedding from image and upsert to Qdrant."""
        try:
            pil_img = cv2_to_pil(image_cv2)
            vector = self._get_image_embedding(pil_img)
            
            payload = {"property_id": property_id, "image_id": image_id}
            if metadata:
                payload.update(metadata)
                
            point = PointStruct(
                id=str(uuid.uuid4()),
                vector=vector,
                payload=payload
            )
            
            await self.client.upsert(
                collection_name=self.collection_name,
                points=[point]
            )
        except Exception as e:
            print(f"Failed to upsert embedding to Qdrant: {e}")
        
    async def search_similar_images(self, query_img_cv2: np.ndarray = None, query_text: str = None, limit: int = 5) -> List[Dict[str, Any]]:
        """Search similar images using either image or text query."""
        try:
            if query_img_cv2 is not None:
                pil_img = cv2_to_pil(query_img_cv2)
                vector = self._get_image_embedding(pil_img)
            elif query_text is not None:
                vector = self._get_text_embedding(query_text)
            else:
                raise ValueError("Must provide either query_img_cv2 or query_text")
                
            results = await self.client.search(
                collection_name=self.collection_name,
                query_vector=vector,
                limit=limit,
                with_payload=True
            )
            
            return [{"id": hit.id, "score": hit.score, **hit.payload} for hit in results]
        except Exception as e:
            print(f"Qdrant search failed: {e}")
            return []

vector_store = VectorStore()
