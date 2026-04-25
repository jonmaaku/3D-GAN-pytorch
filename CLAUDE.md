# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

PyTorch implementation of three GAN variants: **3D-GAN** (NeurIPS 2016), **DCGAN**, and **Vanilla GAN**. The primary contribution is the 3D-GAN — a volumetric shape generator that operates on 64×64×64 voxel grids and is the natural 3D extension of DCGAN.

## Running Models

Each model file in `models/` has a self-test function that runs on import. To verify a model works:

```bash
python models/GAN3D.py      # Tests 3D-GAN generator + discriminator, prints shapes and summaries
python models/DCGAN.py      # Tests 2D DCGAN
```

There are no automated tests, no requirements.txt, and no training data loaders yet. Training logic lives in `train_gans.py` (shared utilities), and the notebooks (`notebooks/`) contain full end-to-end training loops.

Dependencies: `torch`, `torchsummary`

## Architecture

### 3D-GAN (`models/GAN3D.py`)

The canonical model. Operates on 3D voxel volumes (default 64³).

- **Generator**: Linear projection of a 200-dim noise vector → reshape to (512, 4, 4, 4) → 4× `ConvTranspose3d` blocks (stride=2, kernel=4, padding=1) doubling spatial dims each time → sigmoid or tanh output. Channel progression: 512→256→128→64→1.
- **Discriminator**: 4× `Conv3d` blocks (stride=2, kernel=4) halving spatial dims → flatten → Linear → sigmoid. Channel progression: 1→64→128→256→512.
- Both use `BatchNorm3d` + `LeakyReLU(0.2)` (discriminator) or `ReLU` (generator) per block.
- The `out_dim / 16` formula ties together spatial dimensions: input dim must be divisible by 16.

### DCGAN (`models/DCGAN.py`)

2D version of the above. Same structural pattern with `Conv2d`/`ConvTranspose2d`. Default: 64×64 RGB images, 200-dim noise, channels 1024→512→256→128→3.

### Vanilla GAN (`models/Vanilla_GAN.py`)

Fully connected, targets 28×28 MNIST (784-dim flattened). Generator: 100→256→512→1024→784 with Tanh. Discriminator: 784→1024→512→256→1 with LeakyReLU + Dropout(0.3).

### Training Utilities (`train_gans.py`)

Shared helpers used by the notebooks:
- `train_discriminator(discriminator, optimizer, real_data, fake_data, loss)` — runs one discriminator update step (real + fake, separate backward passes, then `optimizer.step()`).
- `train_generator(discriminator, optimizer, fake_data, loss)` — runs one generator update step using discriminator's prediction on fake data with ones target.
- `ones_target(size)` / `zeros_target(size)` — return `Variable`-wrapped label tensors.

**Note**: `target.cuda()` calls in `train_gans.py` do not reassign the result, so GPU label tensors are silently not moved. This is a known bug — fix by using `target = target.cuda()` or `target = ones_target(N).to(device)`.

## Key Design Conventions

- All models follow the same 4-block conv pattern with halving/doubling channels and spatial dims by 2× per block.
- Generator `in_channels` (512 for 3D, 1024 for DCGAN) refers to the channel depth at the smallest spatial volume (4×4 or 4×4×4), not the noise input dimension.
- `out_dim` must be 64 (or another multiple of 16) due to the 4 stride-2 conv layers.
- The discriminator `out_conv_channels` must match the generator's `in_channels` for consistent architecture.
- Notebooks contain the actual data loading and training loops; `models/` contains only architecture and `train_gans.py` contains only step functions.
