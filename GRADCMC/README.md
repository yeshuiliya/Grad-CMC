# Gradient-Guided Continual Multi-View Clustering (Grad-CMC)

PyTorch implementation of **Gradient-Guided Continual Multi-View Clustering (Grad-CMC)**.

## Installation

The experiments reported in the paper were conducted on an NVIDIA GeForce RTX 3090 with 24 GB of GPU memory.

```bash
python -m pip install -r requirements.txt
```

## Repository Structure

| File | Purpose |
| --- | --- |
| `main.py` | Training entry point |
| `configs.yaml` | Dataset paths and experiment settings |
| `data_load.py` | MAT dataset loading |
| `model.py` | 
| `trainer.py` | Continual training |
| `evaluation.py` | Clustering metrics |

## Quick Start

Keep `patchmnist_6.mat` in the same directory as `main.py` and `configs.yaml`. The default configuration reads the dataset from that directory.

```bash
python main.py
```
