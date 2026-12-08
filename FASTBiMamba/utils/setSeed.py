import random
import numpy as np
import torch
import os


def set_seed(seed=42):
    """Fix random seeds"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
