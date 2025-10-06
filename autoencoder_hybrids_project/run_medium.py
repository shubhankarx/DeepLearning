#!/usr/bin/env python
"""
Medium version: 5 epochs Fashion-MNIST + 5 epochs CIFAR-100
Runtime: ~5-7 minutes on MPS/GPU
"""
import sys
sys.path.insert(0, '.')

import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from src.utils import set_seeds, get_device, ensure_dirs
from src.data import fashion_loaders, cifar100_loaders, CIFAR100_SUBSET, DATA_DIR
from src.model import ConvAE
from src.train import fit
from src.latent import encode_dataset, class_centroids, class_average_images
from src.hybrids import interpolate, decode_latents, offset_hybrids
from src.viz import grid, save_image, tsne_or_pca

print('='*60)
print('FASHION-MNIST TRAINING (5 epochs)')
print('='*60)

set_seeds(42)
device = get_device()
print(f'Device: {device}')
print(f'Data: {DATA_DIR}')

ensure_dirs('figures', 'checkpoints', 'artifacts')

# ===== FASHION-MNIST =====
train_loader, val_loader = fashion_loaders(batch_size=128, num_workers=0)
print(f'Train: {len(train_loader.dataset)}, Val: {len(val_loader.dataset)}')

model = ConvAE(in_ch=1, latent_dim=64, img_size=28).to(device)
print(f'Params: {sum(p.numel() for p in model.parameters()):,}')

history = fit(model, train_loader, val_loader, device, epochs=5, lr=1e-3,
              ckpt_path='checkpoints/best_fashion_cae.pt')

model.load_state_dict(torch.load('checkpoints/best_fashion_cae.pt'))
model.eval()

# Reconstructions
val_batch = next(iter(val_loader))[0][:50].to(device)
with torch.no_grad():
    recon_batch = model(val_batch)
combined = torch.cat([val_batch, recon_batch], dim=0)
recon_grid_img = grid(combined, nrow=10)
save_image(recon_grid_img, 'figures/fashion_recon_grid.png')
print('✓ fashion_recon_grid.png')

# Class averages
fashion_classes = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
                   'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']

# Unwrap Subset to get base dataset
base_dataset = val_loader.dataset
while hasattr(base_dataset, 'dataset'):
    base_dataset = base_dataset.dataset

indices_by_class = {i: [] for i in range(10)}
for i in range(len(val_loader.dataset)):
    img, label = val_loader.dataset[i]
    if hasattr(val_loader.dataset, 'indices'):
        orig_idx = val_loader.dataset.indices[i]
    else:
        orig_idx = i
    indices_by_class[label].append(orig_idx)

avg_images = class_average_images(base_dataset, indices_by_class, lambda t: (t+1)/2)

fig, axes = plt.subplots(2, 5, figsize=(12, 5))
for i, ax in enumerate(axes.flat):
    img = avg_images[i].permute(1, 2, 0).cpu().numpy().squeeze()
    ax.imshow(img, cmap='gray')
    ax.set_title(fashion_classes[i], fontsize=9)
    ax.axis('off')
plt.suptitle('Class Average Images')
plt.tight_layout()
plt.savefig('figures/fashion_class_averages.png', dpi=100, bbox_inches='tight')
plt.close()
print('✓ fashion_class_averages.png')

# Latents & centroids
latents, labels = encode_dataset(model, val_loader, device)
centroids = class_centroids(latents, labels)
centroids_array = np.array([centroids[i] for i in range(10)])
torch.save(torch.from_numpy(centroids_array), 'artifacts/fashion_centroids.pt')
print('✓ fashion_centroids.pt')

# PCA
latents_2d, labels_2d = tsne_or_pca(latents, labels, method='pca')
plt.figure(figsize=(10, 8))
for i in range(10):
    mask = labels_2d == i
    plt.scatter(latents_2d[mask, 0], latents_2d[mask, 1],
                label=fashion_classes[i], alpha=0.6, s=10)
plt.legend(fontsize=8)
plt.title('Fashion-MNIST Latent Space (PCA)')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('figures/fashion_pca.png', dpi=150, bbox_inches='tight')
plt.close()
print('✓ fashion_pca.png')

# t-SNE
print('Computing t-SNE...')
latents_2d_tsne, labels_2d_tsne = tsne_or_pca(latents, labels, method='tsne', max_points=5000)
plt.figure(figsize=(10, 8))
for i in range(10):
    mask = labels_2d_tsne == i
    plt.scatter(latents_2d_tsne[mask, 0], latents_2d_tsne[mask, 1],
                label=fashion_classes[i], alpha=0.6, s=10)
plt.legend(fontsize=8)
plt.title('Fashion-MNIST Latent Space (t-SNE)')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('figures/fashion_tsne.png', dpi=150, bbox_inches='tight')
plt.close()
print('✓ fashion_tsne.png')

# Hybrids: T-shirt (0) ↔ Sneaker (7)
c0 = centroids[0]
c7 = centroids[7]
z_interp = interpolate(c0, c7, steps=11)
hybrids = decode_latents(model, z_interp, device)
hybrid_strip = grid(hybrids, nrow=11)
save_image(hybrid_strip, 'figures/fashion_hybrid_tshirt_to_sneaker.png')
print('✓ fashion_hybrid_tshirt_to_sneaker.png')

# Offset hybrid
class0_mask = labels == 0
class0_latents = latents[class0_mask]
dists = np.linalg.norm(class0_latents - c0, axis=1)
z0 = class0_latents[np.argmin(dists)]
alphas = np.linspace(0, 1, 11)
offset_imgs = offset_hybrids(model, z0, c0, c7, alphas, device)
offset_strip = grid(offset_imgs, nrow=11)
save_image(offset_strip, 'figures/fashion_hybrid_offset.png')
print('✓ fashion_hybrid_offset.png')

print('\n' + '='*60)
print('CIFAR-100 TRAINING (5 epochs)')
print('='*60)

# ===== CIFAR-100 =====
train_loader_c100, val_loader_c100 = cifar100_loaders(batch_size=128, num_workers=0)
print(f'Train: {len(train_loader_c100.dataset)}, Val: {len(val_loader_c100.dataset)}')

model_c100 = ConvAE(in_ch=3, latent_dim=128, img_size=32).to(device)
print(f'Params: {sum(p.numel() for p in model_c100.parameters()):,}')

history_c100 = fit(model_c100, train_loader_c100, val_loader_c100, device,
                   epochs=5, lr=1e-3, ckpt_path='checkpoints/best_cifar100_cae.pt')

model_c100.load_state_dict(torch.load('checkpoints/best_cifar100_cae.pt'))
model_c100.eval()

# Reconstructions
val_batch_c100 = next(iter(val_loader_c100))[0][:50].to(device)
with torch.no_grad():
    recon_batch_c100 = model_c100(val_batch_c100)
combined_c100 = torch.cat([val_batch_c100, recon_batch_c100], dim=0)
recon_grid_c100 = grid(combined_c100, nrow=10)
save_image(recon_grid_c100, 'figures/cifar100_recon_grid.png')
print('✓ cifar100_recon_grid.png')

# Latents & centroids
latents_c100, labels_c100 = encode_dataset(model_c100, val_loader_c100, device)
centroids_c100 = class_centroids(latents_c100, labels_c100)
centroids_array_c100 = np.array([centroids_c100[i] for i in range(10)])
torch.save(torch.from_numpy(centroids_array_c100), 'artifacts/cifar100_centroids.pt')
print('✓ cifar100_centroids.pt')

# t-SNE
print('Computing t-SNE...')
latents_2d_c100, labels_2d_c100 = tsne_or_pca(latents_c100, labels_c100,
                                              method='tsne', max_points=5000)
plt.figure(figsize=(10, 8))
for i in range(10):
    mask = labels_2d_c100 == i
    plt.scatter(latents_2d_c100[mask, 0], latents_2d_c100[mask, 1],
                label=CIFAR100_SUBSET[i], alpha=0.6, s=10)
plt.legend(fontsize=8)
plt.title('CIFAR-100 Subset Latent Space (t-SNE)')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('figures/cifar100_tsne_subset.png', dpi=150, bbox_inches='tight')
plt.close()
print('✓ cifar100_tsne_subset.png')

# Hybrid: bus (0) ↔ rocket (1)
c_bus = centroids_c100[0]
c_rocket = centroids_c100[1]
z_interp_c100 = interpolate(c_bus, c_rocket, steps=11)
hybrids_c100 = decode_latents(model_c100, z_interp_c100, device)
hybrid_strip_c100 = grid(hybrids_c100, nrow=11)
save_image(hybrid_strip_c100, 'figures/cifar100_hybrid_bus_to_rocket.png')
print('✓ cifar100_hybrid_bus_to_rocket.png')

print('\n' + '='*60)
print('COMPLETE!')
print('='*60)
print(f'Fashion-MNIST final val loss: {history["val_loss"][-1]:.4f}')
print(f'CIFAR-100 final val loss: {history_c100["val_loss"][-1]:.4f}')
print(f'\nAll artifacts saved in:')
print(f'  figures/ - {len([f for f in __import__("os").listdir("figures") if f.endswith(".png")])} images')
print(f'  checkpoints/ - 2 models')
print(f'  artifacts/ - 2 centroid files')
