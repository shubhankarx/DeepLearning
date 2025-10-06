import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from typing import Literal

def grid(images: torch.Tensor, nrow: int = 10) -> np.ndarray:
    # images: BCHW in [-1,1]
    imgs = ((images + 1) / 2).clamp(0, 1).cpu()

    B, C, H, W = imgs.shape
    ncol = (B + nrow - 1) // nrow

    canvas = torch.zeros((ncol * H, nrow * W, C))

    for idx in range(B):
        row = idx // nrow
        col = idx % nrow
        img = imgs[idx].permute(1, 2, 0)
        canvas[row*H:(row+1)*H, col*W:(col+1)*W, :] = img

    return (canvas.numpy() * 255).astype(np.uint8)

def save_image(np_img: np.ndarray, path: str) -> None:
    if np_img.shape[-1] == 1:
        np_img = np_img.squeeze(-1)
        plt.imsave(path, np_img, cmap='gray')
    else:
        plt.imsave(path, np_img)

def tsne_or_pca(latents: np.ndarray, labels: np.ndarray,
                method: Literal["pca", "tsne"] = "pca",
                max_points: int = 5000) -> np.ndarray:
    if len(latents) > max_points:
        idx = np.random.choice(len(latents), max_points, replace=False)
        latents = latents[idx]
        labels = labels[idx]

    if method == "pca":
        reducer = PCA(n_components=2)
    else:
        # Force CPU usage for t-SNE to avoid MPS-related segfault
        import os
        os.environ['OMP_NUM_THREADS'] = '1'
        reducer = TSNE(n_components=2, random_state=42, n_jobs=1, method='barnes_hut')

    return reducer.fit_transform(latents), labels
