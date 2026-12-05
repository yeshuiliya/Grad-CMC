import numpy as np
import torch
from scipy.io import loadmat
from torch.utils.data import TensorDataset


def load_dataset(path):
    data = loadmat(path)
    view_keys = sorted(
        (key for key in data if key.startswith("X") and key[1:].isdigit()),
        key=lambda key: int(key[1:]),
    )
    if not view_keys:
        raise ValueError(f"{path} contains no X1, X2, ... views")

    labels = data["Y"].reshape(-1)
    views = [torch.from_numpy(data[key]).float() for key in view_keys]
    return TensorDataset(*views, torch.from_numpy(labels)), np.unique(labels).size, view_keys
