# CLAUDE.md

## Project overview

This repository contains PyTorch implementations of:

- 3D-GAN (`models/GAN3D.py`)
- DCGAN (`models/DCGAN.py`)
- Vanilla GAN (`models/Vanilla_GAN.py`)

Core training helpers are in `train_gans.py`, and runnable examples are provided in `notebooks/`.

## Repository layout

- `/models` — model definitions
- `/notebooks` — Colab-friendly notebooks
- `/train_gans.py` — discriminator/generator training utility functions
- `/README.md` — project description and usage notes

## Development notes

- There is no configured Python package/tooling file (`pyproject.toml`, `setup.py`, `requirements.txt`) in this repository.
- There is currently no automated test suite in the repository (`python -m unittest discover` finds 0 tests).
- The README focuses on running notebook-based training in Google Colab.

## Practical guidance

- Keep changes small and focused on model/training logic.
- Preserve compatibility with notebook workflows.
- If adding scripts or tooling, document usage in `README.md`.
