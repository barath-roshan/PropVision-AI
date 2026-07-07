import urllib.request
from typing import Tuple
from PIL import Image as PILImage
import cv2
import numpy as np
import httpx

async def download_image(url: str) -> np.ndarray:
    """Download an image from a URL and return as a numpy array."""
    async with httpx.AsyncClient() as client:
        response = await client.get(url)
        response.raise_for_status()
        
    image_bytes = np.frombuffer(response.content, np.uint8)
    img = cv2.imdecode(image_bytes, cv2.IMREAD_COLOR)
    return img

def pil_to_cv2(pil_img: PILImage.Image) -> np.ndarray:
    """Convert PIL Image to OpenCV Image."""
    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

def cv2_to_pil(cv2_img: np.ndarray) -> PILImage.Image:
    """Convert OpenCV Image to PIL Image."""
    return PILImage.fromarray(cv2.cvtColor(cv2_img, cv2.COLOR_BGR2RGB))

def get_image_bytes(cv2_img: np.ndarray, ext: str = ".jpg") -> bytes:
    """Encode OpenCV image to bytes."""
    _, buffer = cv2.imencode(ext, cv2_img)
    return buffer.tobytes()

def image_resolution(cv2_img: np.ndarray) -> Tuple[int, int]:
    """Get height and width of image."""
    h, w = cv2_img.shape[:2]
    return h, w
