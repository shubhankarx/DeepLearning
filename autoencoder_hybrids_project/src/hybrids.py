import torch
import numpy as np
from typing import Iterable

def interpolate(a: np.ndarray, b: np.ndarray, steps: int = 11) -> np.ndarray:
    alphas = np.linspace(0, 1, steps)
    return np.array([(1 - alpha) * a + alpha * b for alpha in alphas])

def decode_latents(model, zs: np.ndarray, device) -> torch.Tensor:
    model.eval()
    with torch.no_grad():
        z_tensor = torch.from_numpy(zs).float().to(device)
        decoded = model.decode(z_tensor)
    return decoded

def offset_hybrids(model, z0: np.ndarray, a: np.ndarray, b: np.ndarray,
                   alphas: Iterable[float], device) -> torch.Tensor:
    zs = np.array([z0 + alpha * (b - a) for alpha in alphas])
    return decode_latents(model, zs, device)
