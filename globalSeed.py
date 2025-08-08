import random
import numpy as np
import torch

def set_global_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)               # For CPU
    torch.cuda.manual_seed(seed)          # For current GPU
    torch.cuda.manual_seed_all(seed)      # For all GPUs, if using multiple GPUs
    
    # Make CUDA deterministic and reproducible (may impact performance)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False