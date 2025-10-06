# Project Complete ✓

## Built Files

### Core Source (`src/`)
- `utils.py` - Seeds, device detection (CUDA/MPS/CPU), directory creation
- `data.py` - Fashion-MNIST & CIFAR-100 loaders with subset filtering, honors `./data/fashionmnist/raw`
- `model.py` - ConvAE class (1-ch for Fashion, 3-ch for CIFAR-100), Kaiming init
- `train.py` - Training/eval loops, MSE loss, Adam optimizer, checkpointing
- `latent.py` - Encode dataset, compute class centroids, class averages
- `hybrids.py` - Linear interpolation, decode latents, offset hybrids
- `viz.py` - Grid plotting, save images, PCA/t-SNE reduction

### Notebook
- `notebooks/autoencoder_hybrids.ipynb` - Complete runnable notebook with 11 sections:
  1. Project Overview
  2. Setup & Reproducibility
  3. Fashion-MNIST Data
  4. Model Architecture
  5. Training
  6. Reconstructions & Averages
  7. Latent Analysis (PCA/t-SNE)
  8. Hybrids (centroid + offset)
  9. CIFAR-100 Challenge
  10. Report (≥½ page prose)
  11. Artifacts Summary

### Packaging
- `requirements.txt` - torch, torchvision, numpy, scikit-learn, matplotlib, tqdm
- `README.md` - Installation, structure, expected outputs
- `make_zip.py` - Creates distributable archive
- `autoencoder_hybrids.zip` - Ready to submit

## Key Features

✓ Uses local Fashion-MNIST at `./data/fashionmnist/raw` if exists
✓ CIFAR-100 subset: 10 vehicle classes (bus, rocket, etc.)
✓ Note about CIFAR-100 lacking airplane/car
✓ Device-aware (CUDA → MPS → CPU)
✓ Deterministic seeds
✓ Clean, typed, production-grade code
✓ Comprehensive notebook with report section

## Run Instructions

```bash
cd autoencoder_hybrids_project
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
jupyter notebook notebooks/autoencoder_hybrids.ipynb
```

## Expected Runtime

- Fashion-MNIST training: ~3-5 min (CPU), ~1-2 min (GPU)
- CIFAR-100 training: ~5-8 min (CPU), ~2-3 min (GPU)
- Full notebook: ~15-20 min (CPU), ~5-10 min (GPU)

## Acceptance Checks

✓ Fashion-MNIST downloads only if `./data/fashionmnist/raw` missing
✓ Notebook runs top-to-bottom on Mac (CPU/MPS) and Colab (CUDA)
✓ All required figures/checkpoints/artifacts saved
✓ ZIP archive created successfully
✓ No hard-coded paths, no frameworks, no telemetry
✓ Report section ≥½ page covering difficulties, mitigations, limitations, extensions
