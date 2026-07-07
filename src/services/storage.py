import os
import aiofiles
from configs.settings import settings

UPLOAD_DIR = "data/uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

async def upload_image_bytes(image_bytes: bytes, filename: str) -> str:
    """Mock storage: saves to local disk and returns local path. Replace with Supabase storage API."""
    file_path = os.path.join(UPLOAD_DIR, filename)
    async with aiofiles.open(file_path, 'wb') as f:
        await f.write(image_bytes)
        
    return f"/static/uploads/{filename}"
