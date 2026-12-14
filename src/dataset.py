import os
from PIL import Image
import torch
from torch.utils.data import Dataset, WeightedRandomSampler
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2

# ═══════════════════════════════════════════════════════════════
# CONFIGURABLE IMAGE SIZE — must match model input resolution
# ═══════════════════════════════════════════════════════════════
# Standard: 224 for EfficientNet-B0..B4, ResNet, ConvNeXt
# Use 380 for EfficientNet-B4 "native" resolution (higher accuracy)
# Use 300 for EfficientNet-B7 / EfficientNetV2-S
# Use 384 for Swin Transformer, ViT
# ═══════════════════════════════════════════════════════════════
DEFAULT_IMAGE_SIZE = 224

class DeepfakeDataset(Dataset):
    def __init__(self, data_dir, is_train=True, image_size=DEFAULT_IMAGE_SIZE):
        """
        Custom Dataset for Deepfake Detection.
        
        Args:
            data_dir (str): Base directory containing 'real' and 'fake' subfolders.
            is_train (bool): If True, apply training augmentations. Otherwise, val/test transforms.
            image_size (int): Target image size (must match model input).
                              Change this when switching architectures.
        """
        self.data_dir = data_dir
        self.is_train = is_train
        self.image_size = image_size
        
        self.filepaths = []
        self.labels = [] # 0 for Real, 1 for Fake
        
        # Load filepaths
        real_dir = os.path.join(data_dir, 'real')
        fake_dir = os.path.join(data_dir, 'fake')
        
        if os.path.exists(real_dir):
            for fname in os.listdir(real_dir):
                if fname.lower().endswith(('.jpg', '.png', '.jpeg', '.bmp', '.webp')):
                    self.filepaths.append(os.path.join(real_dir, fname))
                    self.labels.append(0)
                    
        if os.path.exists(fake_dir):
            for fname in os.listdir(fake_dir):
                if fname.lower().endswith(('.jpg', '.png', '.jpeg', '.bmp', '.webp')):
                    self.filepaths.append(os.path.join(fake_dir, fname))
                    self.labels.append(1)
        
        # Report class balance
        n_real = self.labels.count(0)
        n_fake = self.labels.count(1)
        print(f"[Dataset] {data_dir} → Real: {n_real}  |  Fake: {n_fake}  |  Total: {len(self.labels)}")
        if n_real > 0 and n_fake > 0:
            ratio = n_fake / n_real if n_real > 0 else float('inf')
            print(f"[Dataset] Fake/Real ratio: {ratio:.2f}")
                    
        # Define Albumentations transforms
        if self.is_train:
            self.transform = A.Compose([
                A.Resize(image_size, image_size),
                A.HorizontalFlip(p=0.5),
                A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.3),
                A.ImageCompression(quality_range=(60, 100), p=0.3), # Mimic video compression artifacts
                A.GaussNoise(std_range=(0.01, 0.03), p=0.2),         # Sensor noise simulation
                A.GaussianBlur(blur_limit=(3, 5), p=0.15),         # Mimic soft focus / low-res upscale
                A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.05, rotate_limit=10, p=0.15),
                A.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.05, p=0.15),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2(),
            ])
        else:
            self.transform = A.Compose([
                A.Resize(image_size, image_size),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2(),
            ])
            
    def __len__(self):
        return len(self.filepaths)
        
    def __getitem__(self, idx):
        img_path = self.filepaths[idx]
        label = self.labels[idx]
        
        # Load image via PIL to ensure RGB, then convert to numpy for Albumentations
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"[Dataset] WARNING: Cannot read {img_path}: {e}")
            # Return a black image as fallback so training doesn't crash
            image = Image.new('RGB', (self.image_size, self.image_size), (0, 0, 0))
        image_np = np.array(image)
        
        # Apply transforms
        augmented = self.transform(image=image_np)
        image_tensor = augmented['image']
        
        return image_tensor, torch.tensor(label, dtype=torch.float32)
    
    def get_class_weights_sampler(self):
        """
        Create a WeightedRandomSampler for class-imbalanced datasets.
        
        Usage in train.py:
            sampler = train_ds.get_class_weights_sampler()
            train_loader = DataLoader(train_ds, batch_size=BS, sampler=sampler, ...)
            # NOTE: do NOT set shuffle=True when using a sampler
        """
        n_real = self.labels.count(0)
        n_fake = self.labels.count(1)
        total  = len(self.labels)
        
        if n_real == 0 or n_fake == 0:
            return None
        
        weight_real = total / (2.0 * n_real)
        weight_fake = total / (2.0 * n_fake)
        
        sample_weights = [weight_real if lbl == 0 else weight_fake for lbl in self.labels]
        return WeightedRandomSampler(sample_weights, num_samples=total, replacement=True)

if __name__ == '__main__':
    # Very simple test string to ensure it initializes properly
    dummy_dir = os.path.join('..', 'processed_data', 'train')
    os.makedirs(os.path.join(dummy_dir, 'real'), exist_ok=True)
    
    ds = DeepfakeDataset(data_dir=dummy_dir, is_train=True, image_size=224)
    print(f"Dataset initialized with {len(ds)} images.")
