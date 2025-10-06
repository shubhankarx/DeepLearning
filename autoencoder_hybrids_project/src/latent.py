import torch
import numpy as np
from typing import Tuple

def encode_dataset(model, loader, device) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    latents_list, labels_list = [], []

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            z = model.encode(x)
            latents_list.append(z.cpu().numpy())
            labels_list.append(y.numpy())

    return np.concatenate(latents_list, 0), np.concatenate(labels_list, 0)

def class_centroids(latents: np.ndarray, labels: np.ndarray) -> dict:
    unique = np.unique(labels)
    centroids = {}
    for c in unique:
        mask = labels == c
        centroids[int(c)] = latents[mask].mean(axis=0)
    return centroids

def class_average_images(dataset, indices_by_class: dict, inv_norm_fn) -> dict:
    averages = {}
    for cls, idxs in indices_by_class.items():
        imgs = torch.stack([dataset[i][0] for i in idxs])
        avg = imgs.mean(dim=0)
        averages[cls] = inv_norm_fn(avg)
    return averages
