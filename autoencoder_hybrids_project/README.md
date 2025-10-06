# Autoencoder for Fashion-MNIST → CIFAR-100

MSc HPC-AI mini-project (DL) — MINES Paris PSL

## Quick Start

```bash
# Install
python -m venv venv
source venv/bin/activate  # or: venv\Scripts\activate on Windows
pip install -r requirements.txt

# Run notebook
jupyter notebook notebooks/autoencoder_hybrids.ipynb
```

## Structure

```
autoencoder_hybrids_project/
├── notebooks/
│   └── autoencoder_hybrids.ipynb  # Main runnable notebook
├── src/
│   ├── data.py                     # Fashion-MNIST & CIFAR-100 loaders
│   ├── model.py                    # ConvAE architecture
│   ├── train.py                    # Training loops
│   ├── latent.py                   # Centroid computation
│   ├── hybrids.py                  # Interpolation utilities
│   ├── viz.py                      # Plotting helpers
│   └── utils.py                    # Seeds, device, paths
├── figures/                        # Output images
├── checkpoints/                    # Model .pt files
├── artifacts/                      # Centroids .pt files
├── requirements.txt
└── make_zip.py                     # Package project
```

## Data

Uses local Fashion-MNIST at `./data/fashionmnist/raw` if exists, else downloads.

CIFAR-100 subset (10 classes): bus, rocket, bicycle, motorcycle, train, tank, tractor, lawn_mower, streetcar, pickup_truck.

**Note:** CIFAR-100 does not include airplane/car. Example hybrid: bus ↔ rocket.

## Expected Outputs

After running notebook:

**Fashion-MNIST:**
- `figures/fashion_recon_grid.png`
- `figures/fashion_class_averages.png`
- `figures/fashion_pca.png`
- `figures/fashion_tsne.png`
- `figures/fashion_hybrid_tshirt_to_sneaker.png`
- `checkpoints/best_fashion_cae.pt`
- `artifacts/fashion_centroids.pt`

**CIFAR-100:**
- `figures/cifar100_recon_grid.png`
- `figures/cifar100_tsne_subset.png`
- `figures/cifar100_hybrid_bus_to_rocket.png`
- `checkpoints/best_cifar100_cae.pt`
- `artifacts/cifar100_centroids.pt`

## Create ZIP

```bash
python make_zip.py
```

Produces `autoencoder_hybrids.zip` with all source files.
