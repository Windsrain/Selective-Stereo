# 在 ClearDepth 上训练 Selective-IGEV

## 运行

本机已有 `stereo` 环境，短测使用 PyTorch 2.5.0+cu124、torchvision 0.20.0、timm 1.0.29 和 RTX 3070 Ti 8 GB。脚本默认从随机权重开始训练，不下载 MobileNetV2 权重。TensorBoard 可选，训练参数、指标和权重路径始终写入 `train.log`。

```bash
conda activate stereo
cd /media/gao/2/code/Selective-Stereo/Selective-IGEV
bash train_cleardepth.sh
```

脚本调用原项目的 `train_stereo.py --train_datasets cleardepth`。默认训练 50,000 步，每 5,000 步保存权重并等间隔抽取 64 帧做快速验证。每步 2 组图像，训练迭代 8 次、验证迭代 16 次，使用 BF16。短测时 PyTorch 峰值分配约 5.08 GiB。若显存不足，追加 `--batch_size 1`。不支持 BF16 的显卡可改用 `--precision_dtype float16`。

先做小规模测试时可单独指定日志目录，避免与正式训练混用。

```bash
bash train_cleardepth.sh --num_steps 4 --validation_frequency 2 \
    --cleardepth_val_samples 2 --logdir ./checkpoints/cleardepth_smoke
```

如果有作者提供的 **Selective-IGEV** SceneFlow 权重，可加载后微调。下面的文件路径需对应本地已有的权重。

```bash
bash train_cleardepth.sh --restore_ckpt ./pretrained_models/sceneflow.pth \
    --lr 0.00002 --logdir ./checkpoints/cleardepth_finetune
```

`--restore_ckpt` 读取原项目的 DataParallel 模型参数并沿用原项目冻结二维 BatchNorm 的策略。优化器、学习率调度器和步数会重新初始化。随机初始化训练时保留 BatchNorm 更新。

## 数据和划分

默认根目录为 `/media/gao/2/SKK/cleardepth`。可通过 `--cleardepth_root` 指向根目录、其下的 `data` 或 `transparent_dataset`。直接读取已解压的数据。每个相机轨迹目录内按帧号配对，允许帧号不连续，遇到缺失配对会报出路径。

```text
data/transparent_dataset/bathroom001_0000_circle000/
    Image0000_L.png
    Image0000_R.png
    disparity0000.npy
    segmentation0000_L.png
```

- 左右 RGBA 图转为 RGB，输入保留 0 到 255 范围。网络内部完成归一化。
- `disparityNNNN.npy` 是左视图像素视差，满足 `x_R = x_L - d`。直接用它监督全图，无需解码 EXR、指定相机基线或额外除以 4。网络返回的是上采样后的视差。
- 默认先把 1280×720 缩为 640×360，训练时同步随机裁剪为宽 576、高 288。视差按水平缩放比例换算，标签使用最近邻插值。仅保留有限且满足 `0 < d < 320` 的像素。半分辨率下 320 对应原图 640 像素，可减少近景被过滤的情况。修改 `--image_size 高 宽` 或 `--max_disp` 时使用 32 的正整数倍。
- 本地未提供官方划分。默认按“房间文件名 + 物体摆放编号”分组，`--cleardepth_seed 42`、`--cleardepth_val_fraction 0.1`。同一摆放的不同轨迹始终在同一组。训练集 92 组、13,978 帧，验证集 10 组、1,656 帧。不同摆放可共享房间背景。设为 `--cleardepth_val_fraction 0` 将使用全部 15,634 帧训练并关闭验证。

## 评估

默认训练的最终权重为 `./checkpoints/cleardepth/cleardepth.pth`。下面的命令评估完整验证集。若训练时更改了根目录、划分、缩放或视差上限，请给评估脚本传入相同的参数。

```bash
python evaluate_stereo.py --dataset cleardepth \
    --restore_ckpt ./checkpoints/cleardepth/cleardepth.pth \
    --cleardepth_scale 0.5 --max_disp 320 --valid_iters 16 \
    --mixed_precision --precision_dtype bfloat16 --cleardepth_val_samples 0
```

验证保留整幅缩放后的图像，填充到 32 的倍数，推理后去掉填充。对有效像素按像素数加权计算平均绝对视差误差 EPE 和绝对误差大于 3 像素的比例 Bad3（%）。两者都以缩放后的图像像素为单位。`all` 统计全图，`object` 只统计左图分割标签大于 0 的区域。分割标签只参与验证。

在 `Selective-IGEV` 目录运行 `python -m unittest discover -s tests -v` 可独立检查数据解析，无需 GPU 或真实数据。
