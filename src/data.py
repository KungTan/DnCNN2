import os
import torch
import torch.utils.data as td
import torchvision as tv
import pandas as pd
import numpy as np
from PIL import Image


class NoisyBSDSDataset(td.Dataset):
    def __init__(self, root_dir, mode='train', image_size=(480, 640), sigma=50, bit_depth=14):
        super(NoisyBSDSDataset, self).__init__()
        self.mode = mode
        self.image_size = image_size
        self.sigma = sigma
        self.bit_depth = bit_depth
        self.max_val = 2 ** bit_depth - 1  # Calculate max value for bit depth
        self.images_dir = os.path.join(root_dir, mode)
        try:
            self.files = [f for f in os.listdir(self.images_dir) if f.endswith('.raw')]
            if not self.files:
                raise ValueError(f"No .raw files found in {self.images_dir}")
        except FileNotFoundError:
            raise FileNotFoundError(f"Directory {self.images_dir} does not exist")
            
        print(f"正在將 {len(self.files)} 張 {mode} 圖片預載入至系統記憶體 (RAM)...")
        self.clean_images = []
        for f in self.files:
            img_path = os.path.join(self.images_dir, f)
            # Read 14-bit infrared image from .raw file
            clean = np.fromfile(img_path, dtype=np.uint16).reshape(self.image_size)
            # Normalize to [0, 1] then [-1, 1]
            clean = clean.astype(np.float32) / self.max_val
            clean = (clean * 2) - 1
            # Convert to tensor and add channel dimension
            clean = torch.from_numpy(clean).unsqueeze(0)  # Shape: (1, H, W)
            self.clean_images.append(clean)
        print(f"{mode} 資料預載入完成！")

    def __len__(self):
        return len(self.clean_images)

    def __repr__(self):
        return "NoisyBSDSDataset(mode={}, image_size={}, sigma={}, bit_depth={})". \
            format(self.mode, self.image_size, self.sigma, self.bit_depth)

    def __getitem__(self, idx):
        # 直接從記憶體 (RAM) 抽取已經正規化好的圖片矩陣，繞過漫長的硬碟讀寫
        clean = self.clean_images[idx]
        
        # Add noise, scaled for 14-bit range
        noisy = clean + (self.sigma / self.max_val) * torch.randn(clean.shape)
        noisy = torch.clamp(noisy, -1, 1) # 確保範圍在 [-1, 1] 內
        return noisy, clean
