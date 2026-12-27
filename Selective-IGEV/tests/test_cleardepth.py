"""Run from Selective-IGEV with python -m unittest discover -s tests."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from core.cleardepth import ClearDepth


class ClearDepthTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def frame(self, scene, circle, disp, frame='0007'):
        folder = self.root / 'data' / 'transparent_dataset' / f'room000_{scene:04}_circle{circle:03}'
        folder.mkdir(parents=True, exist_ok=True)
        size = disp.shape[::-1]
        for view, color in [('L', (1, 2, 3, 255)), ('R', (4, 5, 6, 255))]:
            Image.new('RGBA', size, color).save(folder / f'Image{frame}_{view}.png')
        np.save(folder / f'disparity{frame}.npy', disp)
        Image.fromarray((disp > 0).astype(np.uint8) * 2).save(folder / f'segmentation{frame}_L.png')
        return folder

    def test_circles_stay_together(self):
        for scene in range(4):
            for circle in range(2):
                self.frame(scene, circle, np.ones((4, 6)))
        train = ClearDepth(self.root, val_fraction=0.25)
        val = ClearDepth(self.root / 'data', split='val', val_fraction=0.25)
        self.assertEqual((len(train), len(val)), (6, 2))
        def groups(dataset):
            return {Path(paths[0]).parent.name.split('_circle')[0] for paths in dataset.samples}
        self.assertTrue(groups(train).isdisjoint(groups(val)))
        self.assertEqual(len(groups(val)), 1)
        self.assertEqual(train.samples, ClearDepth(self.root, val_fraction=0.25).samples)

    def test_rgba_mask_and_invalid_disparity(self):
        disp = np.array([[0, -2, 4, 8, np.inf, np.nan]], dtype=np.float32)
        self.frame(0, 0, disp)
        ds = ClearDepth(self.root, split='all', max_disp=8, return_mask=True)
        _, left, right, target, valid, mask = ds[0]
        self.assertEqual(left[:, 0, 0].tolist(), [1, 2, 3])
        self.assertEqual(right[:, 0, 0].tolist(), [4, 5, 6])
        self.assertEqual(target.dtype, torch.float32)
        self.assertEqual(target.tolist(), [[[0, 0, 4, 0, 0, 0]]])
        self.assertEqual(valid.tolist(), [[0, 0, 1, 0, 0, 0]])
        self.assertTrue(mask[0, 2])

    def test_scale_before_range_filter_in_train_and_eval(self):
        self.frame(0, 0, np.full((96, 160), 40, dtype=np.float32))
        for aug, shape in [(None, (48, 80)), ({'crop_size': (32, 64)}, (32, 64))]:
            ds = ClearDepth(self.root, split='all', scale=0.5, max_disp=32,
                            aug_params=aug, return_mask=aug is None)
            _, left, right, target, valid, *masks = ds[0]
            self.assertEqual(left.shape, (3, *shape))
            self.assertEqual(left.shape, right.shape)
            self.assertEqual(target.shape, (1, *shape))
            self.assertTrue((target == 20).all() and valid.all())
            if masks:
                self.assertEqual(masks[0].shape, shape)

    def test_missing_view_is_not_silently_paired(self):
        folder = self.frame(0, 0, np.ones((4, 6)))
        (folder / 'Image0007_R.png').rename(folder / 'Image0008_R.png')
        with self.assertRaisesRegex(FileNotFoundError, 'Image0007_R.png'):
            ClearDepth(self.root, split='all')
