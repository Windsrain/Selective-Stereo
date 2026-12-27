from __future__ import print_function, division

import argparse
import logging
import numpy as np
from pathlib import Path
from tqdm import tqdm

try:
    from torch.utils.tensorboard import SummaryWriter
except ModuleNotFoundError:
    SummaryWriter = None
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

from core.igev_stereo import IGEVStereo
from core.cleardepth import add_cleardepth_args
from evaluate_stereo import (count_parameters, validate_cleardepth, validate_eth3d,
                             validate_kitti, validate_middlebury, validate_sceneflow)
import core.stereo_datasets as datasets


try:
    from torch.amp import GradScaler
except ImportError:
    from torch.cuda.amp import GradScaler


def sequence_loss(disp_preds, disp_init_pred, disp_gt, valid, loss_gamma=0.9, max_disp=192):
    """ Loss function defined over sequence of disp predictions """

    n_predictions = len(disp_preds)
    assert n_predictions >= 1
    disp_loss = 0.0
    # exlude invalid pixels and extremely large diplacements
    mag = torch.sum(disp_gt**2, dim=1).sqrt()

    # exclude extremly large displacements
    valid = ((valid >= 0.5) & (mag < max_disp)).unsqueeze(1)
    if not valid.any():
        raise ValueError('Batch has no valid disparity. Check --max_disp and input scale.')
    assert valid.shape == disp_gt.shape, [valid.shape, disp_gt.shape]
    assert not torch.isinf(disp_gt[valid.bool()]).any()

    disp_loss += 1.0 * F.smooth_l1_loss(disp_init_pred[valid.bool()], disp_gt[valid.bool()], reduction="mean")
    for i in range(n_predictions):
        assert not torch.isnan(disp_preds[i]).any() and not torch.isinf(disp_preds[i]).any()
        # We adjust the loss_gamma so it is consistent for any number of Selective-IGEV iterations
        adjusted_loss_gamma = loss_gamma**(15/max(1, n_predictions - 1))
        i_weight = adjusted_loss_gamma**(n_predictions - i - 1)
        i_loss = (disp_preds[i] - disp_gt).abs()
        assert i_loss.shape == valid.shape, [i_loss.shape, valid.shape, disp_gt.shape, disp_preds[i].shape]
        disp_loss += i_weight * i_loss[valid.bool()].mean()

    epe = torch.sum((disp_preds[-1] - disp_gt)**2, dim=1).sqrt()
    epe = epe.view(-1)[valid.view(-1)]

    metrics = {
        'epe': epe.mean().item(),
        '1px': (epe < 1).float().mean().item(),
        '3px': (epe < 3).float().mean().item(),
        '5px': (epe < 5).float().mean().item(),
    }
    return disp_loss, metrics

def fetch_optimizer(args, model):
    """ Create the optimizer and learning rate scheduler """
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wdecay, eps=1e-8)

    scheduler = optim.lr_scheduler.OneCycleLR(optimizer, args.lr, args.num_steps+100,
            pct_start=0.01, cycle_momentum=False, anneal_strategy='linear')
    return optimizer, scheduler

class Logger:
    SUM_FREQ = 100
    def __init__(self, logdir):
        self.running_loss = {}
        self.writer = SummaryWriter(log_dir=logdir) if SummaryWriter else None
        if not self.writer:
            logging.info('TensorBoard unavailable. Metrics will still be written to train.log.')

    def push(self, step, metrics, loss, lr):
        self.write_dict({'live_loss': loss, 'learning_rate': lr}, step)
        for key, value in metrics.items():
            self.running_loss[key] = self.running_loss.get(key, 0.0) + value
        if step == 1 or step % self.SUM_FREQ == 0:
            n = min(step, self.SUM_FREQ)
            avg = {key: value / n for key, value in self.running_loss.items()}
            logging.info('Step %d lr=%.7f loss=%.4f %s', step, lr, loss, avg)
            self.write_dict(avg, step)
            if step % self.SUM_FREQ == 0:
                self.running_loss.clear()

    def write_dict(self, results, step):
        if self.writer:
            for key, value in results.items():
                self.writer.add_scalar(key, value, step)

    def close(self):
        if self.writer:
            self.writer.close()


def train(args):

    if not torch.cuda.is_available():
        raise RuntimeError('Selective-IGEV training requires a CUDA GPU')
    train_loader = datasets.fetch_dataloader(args)
    model = nn.DataParallel(IGEVStereo(args))
    print("Parameter Count: %d" % count_parameters(model))

    total_steps = 0
    logger = Logger(args.logdir)

    if args.restore_ckpt is not None:
        assert args.restore_ckpt.endswith(".pth")
        logging.info("Loading checkpoint...")
        checkpoint = torch.load(args.restore_ckpt, map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint, strict=True)
        logging.info(f"Done loading checkpoint")
    model.cuda()
    optimizer, scheduler = fetch_optimizer(args, model)
    freeze_bn = args.restore_ckpt is not None or not args.no_pretrained_backbone
    model.train()
    if freeze_bn:
        model.module.freeze_bn()

    scaler = GradScaler(enabled=args.mixed_precision and args.precision_dtype == 'float16')

    while total_steps < args.num_steps:
        for _, *data_blob in tqdm(train_loader):
            optimizer.zero_grad()
            image1, image2, disp_gt, valid = [x.cuda() for x in data_blob]

            assert model.training
            disp_init_pred, disp_preds = model(image1, image2, iters=args.train_iters)
            assert model.training

            loss, metrics = sequence_loss(disp_preds, disp_init_pred, disp_gt, valid, max_disp=args.max_disp)
            lr = optimizer.param_groups[0]['lr']
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total_steps += 1
            logger.push(total_steps, metrics, loss.item(), lr)

            if total_steps % args.validation_frequency == 0:
                save_path = Path(args.logdir + '/%d_%s.pth' % (total_steps, args.name))
                logging.info(f"Saving file {save_path.absolute()}")
                torch.save(model.state_dict(), save_path)
                if 'cleardepth' in args.train_datasets and args.cleardepth_val_fraction:
                    logger.write_dict(validate_cleardepth(model.module, args), total_steps)
                if 'sceneflow' in args.train_datasets:
                    results = validate_sceneflow(model.module, iters=args.valid_iters)
                    logger.write_dict(results, total_steps)
                if args.train_datasets[0] == 'kitti':
                    results = validate_kitti(model.module, iters=args.valid_iters, year=2012)
                    logger.write_dict(results, total_steps)
                    results = validate_kitti(model.module, iters=args.valid_iters, year=2015)
                    logger.write_dict(results, total_steps)
                if args.train_datasets[0] == 'eth3d_finetune':
                    results = validate_eth3d(model.module, iters=args.valid_iters)
                    logger.write_dict(results, total_steps)
                if args.train_datasets[0] == 'middlebury_finetune':
                    results = validate_middlebury(model.module, iters=args.valid_iters)
                    logger.write_dict(results, total_steps)
                model.train()
                if freeze_bn:
                    model.module.freeze_bn()

            if total_steps >= args.num_steps:
                break

        if len(train_loader) >= 10000 and total_steps % len(train_loader) == 0:
            save_path = Path(args.logdir + '/%d_epoch_%s.pth' % (total_steps, args.name))
            logging.info(f"Saving file {save_path}")
            torch.save(model.state_dict(), save_path)

    logger.close()
    path = str(Path(args.logdir) / f'{args.name}.pth')
    torch.save(model.state_dict(), path)
    logging.info('Finished %d steps. Saved %s. Peak CUDA memory allocated: %.2f GiB',
                 total_steps, path, torch.cuda.max_memory_allocated() / 2**30)
    return path

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    add_cleardepth_args(parser)
    parser.add_argument('--num_workers', type=int, default=8)
    parser.add_argument('--validation_frequency', type=int, default=10000,
                        help='Save a checkpoint and validate every N updates')
    parser.add_argument('--no_pretrained_backbone', action='store_true',
                        help='Initialize MobileNetV2 locally without downloading ImageNet weights')
    parser.add_argument('--name', default='igev-stereo', help="name your experiment")
    parser.add_argument('--restore_ckpt', default=None, help="load the weights from a specific checkpoint")
    parser.add_argument('--mixed_precision', default=True, action='store_true', help='use mixed precision')
    parser.add_argument('--precision_dtype', default='float16', choices=['float16', 'bfloat16', 'float32'], help='Choose precision type: float16 or bfloat16 or float32')
    parser.add_argument('--logdir', default='./checkpoints', help='the directory to save logs and checkpoints')

    # Training parameters
    parser.add_argument('--batch_size', type=int, default=8, help="batch size used during training.")
    parser.add_argument('--train_datasets', nargs='+', default=['sceneflow'], help="training datasets.")
    parser.add_argument('--lr', type=float, default=0.0002, help="max learning rate.")
    parser.add_argument('--num_steps', type=int, default=200000, help="length of training schedule.")
    parser.add_argument('--image_size', type=int, nargs='+', default=[320, 736], help="size of the random image crops used during training.")
    parser.add_argument('--train_iters', type=int, default=22, help="number of updates to the disparity field in each forward pass.")
    parser.add_argument('--wdecay', type=float, default=.00001, help="Weight decay in optimizer.")

    # Validation parameters
    parser.add_argument('--valid_iters', type=int, default=32, help='number of flow-field updates during validation forward pass')

    # Architecure choices
    parser.add_argument('--corr_implementation', choices=["reg", "alt", "reg_cuda", "alt_cuda"], default="reg", help="correlation volume implementation")
    parser.add_argument('--shared_backbone', action='store_true', help="use a single backbone for the context and feature encoders")
    parser.add_argument('--corr_levels', type=int, default=2, help="number of levels in the correlation pyramid")
    parser.add_argument('--corr_radius', type=int, default=4, help="width of the correlation pyramid")
    parser.add_argument('--n_downsample', type=int, default=2, help="resolution of the disparity field (1/2^K)")
    parser.add_argument('--slow_fast_gru', action='store_true', help="iterate the low-res GRUs more frequently")
    parser.add_argument('--n_gru_layers', type=int, default=3, help="number of hidden GRU levels")
    parser.add_argument('--hidden_dims', nargs='+', type=int, default=[128]*3, help="hidden state and context dimensions")
    parser.add_argument('--max_disp', type=int, default=192, help="max disp of geometry encoding volume")

    # Data augmentation
    parser.add_argument('--img_gamma', type=float, nargs='+', default=None, help="gamma range")
    parser.add_argument('--saturation_range', type=float, nargs='+', default=[0, 1.4], help='color saturation')
    parser.add_argument('--do_flip', default=False, choices=['h', 'v'], help='flip the images horizontally or vertically')
    parser.add_argument('--spatial_scale', type=float, nargs='+', default=[-0.2, 0.4], help='re-scale the images randomly')
    parser.add_argument('--noyjitter', action='store_true', help='don\'t simulate imperfect rectification')
    args = parser.parse_args()
    if min(args.num_steps, args.validation_frequency, args.train_iters, args.valid_iters) < 1:
        parser.error('Steps, iterations and validation frequency must be positive')
    if len(args.image_size) != 2 or any(v <= 0 or v % 32 for v in [*args.image_size, args.max_disp]):
        parser.error('Both --image_size dimensions and --max_disp must be positive multiples of 32')
    if args.precision_dtype == 'float32':
        args.mixed_precision = False

    torch.manual_seed(666)
    np.random.seed(666)
    
    Path(args.logdir).mkdir(exist_ok=True, parents=True)
    logging.basicConfig(level=logging.INFO,
                        handlers=[logging.StreamHandler(), logging.FileHandler(Path(args.logdir) / 'train.log')],
                        format='%(asctime)s %(levelname)-8s [%(filename)s:%(lineno)d] %(message)s')
    logging.info('Training options: %s', vars(args))

    train(args)
