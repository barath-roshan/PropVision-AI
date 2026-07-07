import os
import requests
from tqdm import tqdm

MODELS_DIR = "models"
os.makedirs(MODELS_DIR, exist_ok=True)

MODELS_TO_DOWNLOAD = {
    "RealESRGAN_x4plus.pth": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
    "GFPGANv1.4.pth": "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth"
}

def download_file(url, target_path):
    if os.path.exists(target_path):
        print(f"Skipping {target_path}, already exists.")
        return
        
    print(f"Downloading {url} to {target_path}...")
    response = requests.get(url, stream=True)
    total_size = int(response.headers.get('content-length', 0))
    
    with open(target_path, 'wb') as f, tqdm(
        desc=target_path,
        total=total_size,
        unit='iB',
        unit_scale=True,
        unit_divisor=1024,
    ) as bar:
        for data in response.iter_content(chunk_size=1024):
            size = f.write(data)
            bar.update(size)

if __name__ == "__main__":
    for filename, url in MODELS_TO_DOWNLOAD.items():
        download_file(url, os.path.join(MODELS_DIR, filename))
    print("Download complete!")
