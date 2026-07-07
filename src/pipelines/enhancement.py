import os
import cv2
import numpy as np
from typing import Tuple, Dict, Any
import torch

try:
    from basicsr.archs.rrdbnet_arch import RRDBNet
    from realesrgan import RealESRGANer
    from realesrgan.archs.srvgg_arch import SRVGGNetCompact
    from gfpgan import GFPGANer
    has_models = True
except ImportError:
    has_models = False

from configs.settings import settings
import yaml

class ImageEnhancer:
    """
    Pipeline for enhancing property images using RealESRGAN and GFPGAN.
    """
    def __init__(self):
        with open(settings.MODEL_CONFIG_PATH, 'r') as f:
            self.config = yaml.safe_load(f)
            
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        self.upsampler = None
        self.face_enhancer = None
        
        if has_models:
            try:
                self._init_realesrgan()
                self._init_gfpgan()
            except Exception as e:
                print(f"Failed to load enhancement models: {e}. Check if weights downloaded.")

    def _init_realesrgan(self):
        cfg = self.config['models']['realesrgan']
        model_name = cfg['model_name']
        model_path = cfg['model_path']
        scale = cfg['scale']
        
        if not os.path.exists(model_path):
            print(f"Warning: RealESRGAN model not found at {model_path}")
            return

        if 'plus' in model_name:
            model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4)
        else:
            model = SRVGGNetCompact(num_in_ch=3, num_out_ch=3, num_feat=64, num_conv=32, upscale=4, act_type='prelu')

        self.upsampler = RealESRGANer(
            scale=scale,
            model_path=model_path,
            dnn_invoke_steps=[0.5],
            model=model,
            tile=400,
            tile_pad=10,
            pre_pad=0,
            half=True if self.device.type == 'cuda' else False,
            device=self.device
        )

    def _init_gfpgan(self):
        cfg = self.config['models']['gfpgan']
        model_path = cfg['model_path']
        
        if not os.path.exists(model_path):
            print(f"Warning: GFPGAN model not found at {model_path}")
            return
            
        self.face_enhancer = GFPGANer(
            model_path=model_path,
            upscale=cfg['upscale'],
            arch=cfg['arch'],
            channel_multiplier=cfg['channel_multiplier'],
            bg_upsampler=self.upsampler,
            device=self.device
        )

    def enhance(self, img: np.ndarray, enhance_faces: bool = True) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Enhance an image using RealESRGAN, and optionally GFPGAN.
        """
        h_before, w_before = img.shape[:2]
        metadata = {
            "resolution_before": f"{w_before}x{h_before}",
            "faces_restored": 0
        }
        
        if not self.upsampler:
            return img, {"error": "Models not loaded. Using original image.", "quality_up": False}
        
        try:
            if enhance_faces and self.face_enhancer:
                _, faces, restored_img = self.face_enhancer.enhance(
                    img, 
                    has_aligned=False, 
                    only_center_face=False, 
                    paste_back=True
                )
                metadata["faces_restored"] = len(faces) if faces is not None else 0
                output_img = restored_img
            else:
                output_img, _ = self.upsampler.enhance(img, outscale=self.config['models']['realesrgan']['scale'])
                
            h_after, w_after = output_img.shape[:2]
            metadata["resolution_after"] = f"{w_after}x{h_after}"
            metadata["quality_up"] = True
            
            return output_img, metadata
            
        except Exception as e:
            # Fallback to original if enhancement fails
            print(f"Error during enhancement: {e}")
            return img, {"error": str(e), "quality_up": False}

# Singleton instance
enhancer_pipeline = ImageEnhancer()
