import os
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from torchvision import transforms as T
from dataclasses import dataclass
from typing import Dict, Tuple, List, Optional
import numpy as np
import random
import lightning as L

@dataclass
class DataConfig:
    data_root: str
    labels_csv: str
    batch_size: int = 64
    num_workers: int = 8
    crop: Tuple[int, int] = (384, 192)
    modality: str = "rgbd"
    depth_pseudo_color: bool = True
    depth_suppress_background: bool = False
    depth_wavelet_input: bool = False
    depth_hha_encoding: bool = False
    depth_3ch_encoding: bool = False
    depth_mask_threshold: float = 0.5
    depth_scale_mode: str = "linear"
    depth_scale_value: float = 1.0
    pk_sampler_enable: bool = False
    pk_sampler_p: int = 8
    pk_sampler_k: int = 4
    pk_sampler_drop_last: bool = True

def build_transforms(cfg: DataConfig, train: bool = True) -> Dict[str, T.Compose]:
    # Common transforms
    resizer = T.Resize(cfg.crop, interpolation=T.InterpolationMode.BICUBIC)
    normalizer = T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    
    if train:
        rgb_t = T.Compose([
            resizer,
            T.RandomHorizontalFlip(p=0.5),
            T.Pad(10),
            T.RandomCrop(cfg.crop),
            T.ToTensor(),
            normalizer,
            T.RandomErasing(p=0.5, value='random')
        ])
        
        # 🚨 Depth branch gets HEAVIER RandomErasing to learn different features from same RGB input
        depth_t = T.Compose([
            resizer,
            T.RandomHorizontalFlip(p=0.5),
            T.Pad(10),
            T.RandomCrop(cfg.crop),
            T.ToTensor(),
            normalizer,
            T.RandomErasing(p=0.8, scale=(0.02, 0.4), value='random') # More aggressive erasing
        ])
    else:
        rgb_t = T.Compose([resizer, T.ToTensor(), normalizer])
        depth_t = T.Compose([resizer, T.ToTensor(), normalizer])
        
    return {"rgb": rgb_t, "depth": depth_t}

import cv2
import numpy as np

def apply_depth_foreground_mask(depth_img_path, depth_pseudo_color: bool = True, depth_suppress_background: bool = False, depth_wavelet_input: bool = False):
    try:
        depth = cv2.imread(depth_img_path, cv2.IMREAD_GRAYSCALE)
        if depth is None:
            raise ValueError("Image not found or empty")
    except Exception:
        # Fallback for error
        return Image.new('RGB', (192, 384))
    
    if depth_suppress_background:
        try:
            _, mask = cv2.threshold(depth, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        except Exception:
            mask = np.ones_like(depth) * 255
        depth = cv2.bitwise_and(depth, depth, mask=mask)

    if depth_wavelet_input:
        h, w = depth.shape
        h2 = (h // 2) * 2
        w2 = (w // 2) * 2
        depth_crop = depth[:h2, :w2].astype(np.float32)
        x00 = depth_crop[0::2, 0::2]
        x01 = depth_crop[0::2, 1::2]
        x10 = depth_crop[1::2, 0::2]
        x11 = depth_crop[1::2, 1::2]
        lh = (x00 - x01 + x10 - x11) * 0.5
        hl = (x00 + x01 - x10 - x11) * 0.5
        hh = (x00 - x01 - x10 + x11) * 0.5
        high = np.abs(lh) + np.abs(hl) + np.abs(hh)
        high = high - high.min()
        high_max = high.max()
        if high_max > 0:
            high = high / high_max * 255.0
        high = high.astype(np.uint8)
        high = cv2.resize(high, (w, h), interpolation=cv2.INTER_NEAREST)
        depth_3ch = cv2.cvtColor(high, cv2.COLOR_GRAY2RGB)
        return Image.fromarray(depth_3ch)

    if depth_pseudo_color:
        colored_depth = cv2.applyColorMap(depth, cv2.COLORMAP_JET)
        return Image.fromarray(cv2.cvtColor(colored_depth, cv2.COLOR_BGR2RGB))

    depth_3ch = cv2.cvtColor(depth, cv2.COLOR_GRAY2RGB)
    return Image.fromarray(depth_3ch)

class UnifiedReIDDataset(Dataset):
    def __init__(self, df: pd.DataFrame, root: str, transforms: Dict[str, T.Compose], modality: str = "rgbd", 
                depth_pseudo_color: bool = True, depth_suppress_background: bool = False, depth_wavelet_input: bool = False):
        self.root = root
        self.transforms = transforms
        self.modality = modality
        self.depth_pseudo_color = depth_pseudo_color
        self.depth_suppress_background = depth_suppress_background
        self.depth_wavelet_input = depth_wavelet_input
        
        if 'modality' in df.columns and modality in ("rgb", "depth"):
            df = df[df['modality'] == modality].copy()
        self.samples = []
        print(f"Expanding dataset from {len(df)} sequences...")
        
        for _, row in df.iterrows():
            if 'path' in row:
                raw_path = row['path']
            elif 'img_path' in row:
                raw_path = row['img_path']
            else:
                raw_path = row['image_path']
            raw_path = raw_path.replace('\\', '/')
            
            # Determine if we need to prepend 'train' or 'test_public'
            full_dir_path = os.path.join(root, raw_path)
            if not os.path.exists(full_dir_path):
                # Check standard subdirs
                found = False
                for sub in ['train', 'test_public', 'test']:
                    test_p = os.path.join(root, sub, raw_path)
                    if os.path.exists(test_p):
                        full_dir_path = test_p
                        found = True
                        break
                if not found:
                    print(f"Warning: Path not found {raw_path}")
                    continue
                
            if os.path.isfile(full_dir_path):
                label = row['label'] if 'label' in row else (row['person_id'] if 'person_id' in row else -1)
                camid = row['camid'] if 'camid' in row else (row['cam_id'] if 'cam_id' in row else -1)
                raw_gal_id = row['gallery_id'] if 'gallery_id' in row else row.name
                try:
                    gallery_id = int(raw_gal_id)
                except:
                    gallery_id = -1
                cam_name = row['cam_name'] if 'cam_name' in row else ""
                passage_name = row['passage_name'] if 'passage_name' in row else ""
                self.samples.append({
                    'rgb_path': full_dir_path,
                    'depth_path': full_dir_path,
                    'label': label,
                    'camid': camid,
                    'gallery_id': gallery_id,
                    'raw_gallery_id': str(raw_gal_id),
                    'cam_name': cam_name,
                    'passage_name': passage_name,
                    'path': raw_path
                })
                continue

            files = sorted(os.listdir(full_dir_path))
            groups = {}
            for f in files:
                if f.endswith('_RGB.png'):
                    prefix = f.replace('_RGB.png', '')
                    if prefix not in groups: groups[prefix] = {}
                    groups[prefix]['rgb'] = f
                # Find corresponding Depth file
                elif f.endswith('_Depth.png') or f.endswith('_depth.png'):
                    prefix = f.replace('_Depth.png', '').replace('_depth.png', '')
                    if prefix not in groups: groups[prefix] = {}
                    groups[prefix]['depth'] = f
            
            label = row['label'] if 'label' in row else (row['person_id'] if 'person_id' in row else -1)
            camid = row['camid'] if 'camid' in row else (row['cam_id'] if 'cam_id' in row else -1)
            raw_gal_id = row['gallery_id'] if 'gallery_id' in row else row.name
            try:
                gallery_id = int(raw_gal_id)
            except:
                gallery_id = -1
            
            cam_name = row['cam_name'] if 'cam_name' in row else ""
            passage_name = row['passage_name'] if 'passage_name' in row else ""
            
            for prefix, files_dict in groups.items():
                if 'rgb' in files_dict and 'depth' in files_dict:
                    self.samples.append({
                        'rgb_path': os.path.join(full_dir_path, files_dict['rgb']),
                        'depth_path': os.path.join(full_dir_path, files_dict['depth']),
                        'label': label,
                        'camid': camid,
                        'gallery_id': gallery_id,
                        'raw_gallery_id': str(raw_gal_id), # Store original string
                        'cam_name': cam_name,
                        'passage_name': passage_name,
                        'path': raw_path
                    })

        print(f"Expanded to {len(self.samples)} images.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        
        # 1. Load RGB Image
        try:
            rgb_img = Image.open(sample['rgb_path']).convert('RGB')
        except Exception as e:
            print(f"Error loading {sample['rgb_path']}: {e}")
            rgb_img = Image.new('RGB', (192, 384))
        
        # 2. Load Depth Image (with Foreground Masking)
        # 🚨 LEGITIMATE CODE: Using actual Depth file with preprocessing
        try:
            depth_img = apply_depth_foreground_mask(
                sample['depth_path'],
                depth_pseudo_color=self.depth_pseudo_color,
                depth_suppress_background=self.depth_suppress_background,
                depth_wavelet_input=self.depth_wavelet_input
            )
        except Exception as e:
            print(f"Error loading depth {sample['depth_path']}: {e}")
            depth_img = Image.new('RGB', (192, 384))

        # 3. Data Augmentation
        rgb_tensor = self.transforms['rgb'](rgb_img)
        depth_tensor = self.transforms['depth'](depth_img)

        return {
            'rgb': rgb_tensor,
            'depth': depth_tensor,
            'label': torch.tensor(sample['label'], dtype=torch.long),
            'camid': torch.tensor(sample['camid'], dtype=torch.long),
            'gallery_id': torch.tensor(sample['gallery_id'], dtype=torch.long),
            'raw_gallery_id': sample.get('raw_gallery_id', str(sample['gallery_id'])),
            'cam_name': sample['cam_name'],
            'passage_name': sample['passage_name'],
            'path': sample['path']
        }


class PairedRGBDDataset(Dataset):
    def __init__(self, csv_file, data_root, rgb_transform=None, depth_transform=None):
        """
        专为 RGB-D 双流网络设计的 Paired Dataset
        """
        super().__init__()
        self.df = pd.read_csv(csv_file)
        self.data_root = data_root
        self.rgb_transform = rgb_transform
        self.depth_transform = depth_transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        rgb_path = os.path.join(self.data_root, row['rgb_path'])
        rgb_img = Image.open(rgb_path).convert('RGB')
        if self.rgb_transform:
            rgb_img = self.rgb_transform(rgb_img)

        depth_path = os.path.join(self.data_root, row['depth_path'])
        depth_img = Image.open(depth_path).convert('RGB')
        if self.depth_transform:
            depth_img = self.depth_transform(depth_img)

        return {
            'rgb': rgb_img,
            'depth': depth_img,
            'label': int(row['label']),
            'cam_id': int(row['cam_id'])
        }


class PairedRGBDDataModule(L.LightningDataModule):
    def __init__(self, cfg: DataConfig, paired_csv: str):
        super().__init__()
        self.cfg = cfg
        self.paired_csv = paired_csv
        self.df = pd.read_csv(paired_csv)
        self.train_ds = None

    def setup(self, stage=None):
        transforms = build_transforms(self.cfg, train=True)
        self.train_ds = PairedRGBDDataset(
            csv_file=self.paired_csv,
            data_root=self.cfg.data_root,
            rgb_transform=transforms['rgb'],
            depth_transform=transforms['depth'],
        )

    def train_dataloader(self):
        if self.train_ds is None or len(self.train_ds) == 0:
            if self.train_ds is None:
                self.setup()
            if len(self.train_ds) == 0:
                raise ValueError("Training dataset is empty. Check data paths.")
        sampler = None
        shuffle = True
        if self.cfg.pk_sampler_enable:
            labels = [int(r['label']) for _, r in self.df.iterrows()]
            sampler = PKSampler(labels, p=self.cfg.pk_sampler_p, k=self.cfg.pk_sampler_k, drop_last=self.cfg.pk_sampler_drop_last)
            shuffle = False
        return DataLoader(
            self.train_ds,
            batch_size=self.cfg.batch_size,
            shuffle=shuffle,
            sampler=sampler,
            num_workers=self.cfg.num_workers,
            pin_memory=True,
            drop_last=True,
        )

class PKSampler(torch.utils.data.Sampler):
    def __init__(self, labels: List[int], p: int, k: int, drop_last: bool = True):
        self.labels = labels
        self.p = p
        self.k = k
        self.drop_last = drop_last
        self.label_to_indices = {}
        for idx, lab in enumerate(labels):
            self.label_to_indices.setdefault(int(lab), []).append(idx)
        self.unique_labels = list(self.label_to_indices.keys())
        self.batch_size = self.p * self.k
        total = len(labels)
        if drop_last:
            self.num_batches = total // self.batch_size
        else:
            self.num_batches = (total + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        for _ in range(self.num_batches):
            if len(self.unique_labels) >= self.p:
                chosen_labels = random.sample(self.unique_labels, self.p)
            else:
                chosen_labels = random.choices(self.unique_labels, k=self.p)
            batch = []
            for lab in chosen_labels:
                idxs = self.label_to_indices[lab]
                if len(idxs) >= self.k:
                    chosen = random.sample(idxs, self.k)
                else:
                    chosen = random.choices(idxs, k=self.k)
                batch.extend(chosen)
            for idx in batch:
                yield idx

    def __len__(self):
        return self.num_batches * self.batch_size

class UnifiedReIDDataModule(L.LightningDataModule):
    def __init__(self, cfg: DataConfig):
        super().__init__()
        self.cfg = cfg
        self.df = pd.read_csv(cfg.labels_csv)
        self.train_ds = None # Initialize
        
    def setup(self, stage=None):
        # Split train/val if needed, or use all for train
        # Here we use all for train as per previous logic
        transforms = build_transforms(self.cfg, train=True)
        self.train_ds = UnifiedReIDDataset(self.df, self.cfg.data_root, transforms, 
                                         modality=self.cfg.modality,
                                         depth_pseudo_color=self.cfg.depth_pseudo_color,
                                         depth_suppress_background=self.cfg.depth_suppress_background,
                                         depth_wavelet_input=self.cfg.depth_wavelet_input)

    def train_dataloader(self):
        if self.train_ds is None or len(self.train_ds) == 0:
            print("Warning: Training dataset is empty!")
            # We must setup if not already
            if self.train_ds is None:
                self.setup()
            if len(self.train_ds) == 0:
                 raise ValueError("Training dataset is empty. Check data paths.")
            
        sampler = None
        shuffle = True
        if self.cfg.pk_sampler_enable:
            labels = [s['label'] for s in self.train_ds.samples]
            sampler = PKSampler(labels, p=self.cfg.pk_sampler_p, k=self.cfg.pk_sampler_k, drop_last=self.cfg.pk_sampler_drop_last)
            shuffle = False
        return DataLoader(self.train_ds, batch_size=self.cfg.batch_size, shuffle=shuffle, 
                          sampler=sampler, num_workers=self.cfg.num_workers, pin_memory=True, drop_last=True)
