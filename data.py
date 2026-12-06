"""Paired original/flip latent cache used by every training stage."""
from pathlib import Path
import random
import numpy as np
import torch
from torch.utils.data import Dataset


class FeatureDataset(Dataset):
    def __init__(self, root, flip=.5):
        self.root, self.flip = Path(root), flip
        self.features = sorted(p.name for p in (self.root/'imagenet256_features').glob('*.npy'))
        self.labels = sorted(p.name for p in (self.root/'imagenet256_labels').glob('*.npy'))
        if not self.features or self.features != self.labels:
            raise ValueError('Latent cache must contain matching, nonempty feature/label filenames')

    def __len__(self):
        return len(self.features)

    def __getitem__(self, index):
        x = np.load(self.root/'imagenet256_features'/self.features[index], allow_pickle=False)
        y = np.load(self.root/'imagenet256_labels'/self.labels[index], allow_pickle=False)
        if x.shape != (2, 4, 32, 32) or x.dtype != np.float32 or y.shape != (1,) or y.dtype != np.int64 or not 0 <= y[0] < 1000:
            raise ValueError('Expected float32 (2,4,32,32) latents and int64 (1,) ImageNet label')
        # Preserve the original first-view probability; calibration fixes view 0.
        view = 0 if self.flip == 0 or random.random() < 1 - self.flip else 1
        return torch.from_numpy(x[view:view+1].copy()), torch.from_numpy(y.copy())
