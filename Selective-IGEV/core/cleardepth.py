"""ClearDepth transparent_dataset stereo pairs and left-view disparity."""

import logging
import math
import random
import re
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from core.utils.augmentor import FlowAugmentor


def add_cleardepth_args(parser):
    group = parser.add_argument_group('ClearDepth')
    group.add_argument('--cleardepth_root', default='/media/gao/2/SKK/cleardepth',
                       help='Dataset root, data directory or transparent_dataset itself')
    group.add_argument('--cleardepth_scale', type=float, default=1.0,
                       help='Base image and disparity scale before training augmentation')
    group.add_argument('--cleardepth_val_fraction', type=float, default=0.1,
                       help='Fraction of object arrangements reserved for validation, 0 trains on all')
    group.add_argument('--cleardepth_seed', type=int, default=42)
    group.add_argument('--cleardepth_val_samples', type=int, default=0,
                       help='Evenly spaced validation subset size, 0 evaluates the whole split')


def _scene_dirs(root, split, val_fraction, seed):
    root = Path(root).expanduser()
    for candidate in (root / 'data/transparent_dataset', root / 'transparent_dataset', root):
        if candidate.is_dir():
            root = candidate
            break
    if not root.is_dir():
        raise FileNotFoundError(f'ClearDepth root does not exist: {root}')

    # Both camera circles show the same object arrangement.
    scenes = {}
    for folder in sorted(root.iterdir()):
        match = re.fullmatch(r'(.+_\d+)_circle\d+', folder.name)
        if match and folder.is_dir():
            scenes.setdefault(match[1], []).append(folder)
    if not scenes:
        raise ValueError(f'No ClearDepth scene directories (*_NNNN_circleNNN) in {root}')
    if split not in ('train', 'val', 'all') or not 0 <= val_fraction < 1:
        raise ValueError('Expected train/val/all and 0 <= val_fraction < 1')

    keys = sorted(scenes)
    random.Random(seed).shuffle(keys)
    n_val = max(1, round(len(keys) * val_fraction)) if val_fraction else 0
    if split != 'all':
        keys = keys[:n_val] if split == 'val' else keys[n_val:]
    if not keys:
        raise ValueError(f'Empty ClearDepth {split} split. Check the root and --cleardepth_val_fraction.')
    return [folder for key in sorted(keys) for folder in scenes[key]]


class ClearDepth(Dataset):
    def __init__(self, root, aug_params=None, split='train', val_fraction=0.1, seed=42,
                 scale=1.0, max_disp=float('inf'), return_mask=False):
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError('ClearDepth scale must be finite and positive')
        self.scale = scale
        self.max_disp = max_disp
        self.return_mask = return_mask
        self.augmentor = None
        if aug_params:
            if split == 'val' or return_mask:
                raise ValueError('ClearDepth evaluation requires unaugmented data')
            if aug_params.get('do_flip') in ('h', 'hf'):
                raise ValueError('Horizontal flips require right-view disparity, unavailable for ClearDepth')
            params = dict(aug_params)
            for key in ('min_scale', 'max_scale'):
                params[key] = params.get(key, 0) + math.log2(scale)
            # Keep object boundaries sharp and invalid pixels out of nearby labels.
            self.augmentor = FlowAugmentor(**params, flow_interpolation=cv2.INTER_NEAREST_EXACT)
            self.augmentor.stretch_prob = 0

        self.samples = []
        folders = _scene_dirs(root, split, val_fraction, seed)
        for folder in folders:
            names = {p.name for p in folder.iterdir() if p.is_file()}
            # Frame numbers need not be contiguous. Never zip independent sorted lists.
            ids = set()
            for name in names:
                match = re.fullmatch(r'Image(\d+)_[LR]\.png|disparity(\d+)\.npy', name)
                if match:
                    ids.add(match[1] or match[2])
            if not ids:
                raise ValueError(f'No ClearDepth frames in {folder}')
            for frame in sorted(ids):
                files = [f'Image{frame}_L.png', f'Image{frame}_R.png', f'disparity{frame}.npy']
                if return_mask:
                    files.append(f'segmentation{frame}_L.png')
                for name in files:
                    if name not in names:
                        raise FileNotFoundError(folder / name)
                self.samples.append(tuple(str(folder / name) for name in files))
        logging.info('ClearDepth %s: %d pairs in %d camera circles', split, len(self), len(folders))

    @classmethod
    def from_args(cls, args, split, aug_params=None):
        return cls(args.cleardepth_root, aug_params, split=split, seed=args.cleardepth_seed,
                   val_fraction=args.cleardepth_val_fraction, scale=args.cleardepth_scale,
                   max_disp=args.max_disp, return_mask=(split == 'val'))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        paths = self.samples[index]
        with Image.open(paths[0]) as im:
            left = np.array(im.convert('RGB'))
        with Image.open(paths[1]) as im:
            right = np.array(im.convert('RGB'))
        disp = np.load(paths[2], allow_pickle=False).astype(np.float32, copy=False)
        if left.shape != right.shape or disp.shape != left.shape[:2]:
            raise ValueError(f'Shape mismatch at {paths[2]}: {left.shape}, {right.shape}, {disp.shape}')

        h, w = disp.shape
        if self.augmentor:
            flow = np.stack((disp, np.zeros_like(disp)), axis=-1)
            left, right, flow = self.augmentor(left, right, flow)
            disp = flow[..., 0].astype(np.float32)
        elif self.scale != 1:
            size = (round(w * self.scale), round(h * self.scale))
            left = cv2.resize(left, size, interpolation=cv2.INTER_LINEAR)
            right = cv2.resize(right, size, interpolation=cv2.INTER_LINEAR)
            disp = cv2.resize(disp, size, interpolation=cv2.INTER_NEAREST_EXACT) * (size[0] / w)

        valid = np.isfinite(disp) & (disp > 0) & (disp < self.max_disp)
        disp = np.where(valid, disp, 0.0)
        images = [torch.from_numpy(im).permute(2, 0, 1).float() for im in (left, right)]
        result = (list(paths[:3]), *images, torch.from_numpy(disp[None]), torch.from_numpy(valid).float())
        if self.return_mask:
            with Image.open(paths[3]) as im:
                labels = np.array(im)
            if labels.shape != (h, w):
                raise ValueError(f'Invalid segmentation shape at {paths[3]}: {labels.shape}')
            if self.scale != 1:
                labels = cv2.resize(labels, size, interpolation=cv2.INTER_NEAREST_EXACT)
            return (*result, torch.from_numpy(labels > 0))
        return result
