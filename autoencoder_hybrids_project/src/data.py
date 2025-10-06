import torch
from torch.utils.data import DataLoader, Subset, random_split
from torchvision import datasets, transforms
from pathlib import Path
from typing import Tuple, List

DATA_DIR = Path("./data")

# Check if data exists one level up (when running from notebooks/)
if not DATA_DIR.exists() and (Path("../data").exists()):
    DATA_DIR = Path("../data")

CIFAR100_SUBSET = ["bus", "rocket", "bicycle", "motorcycle", "train",
                   "tank", "tractor", "lawn_mower", "streetcar", "pickup_truck"]
CIFAR100_SUBSET_IDX = [13, 69, 8, 48, 90, 88, 89, 45, 85, 58]

def fashion_loaders(
    batch_size: int = 128,
    num_workers: int = 0,
    val_split: float = 0.1
) -> Tuple[DataLoader, DataLoader]:
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5])
    ])

    # Check for FashionMNIST (case-insensitive)
    fmnist_exists = (DATA_DIR / "FashionMNIST" / "raw").exists() or \
                    (DATA_DIR / "fashionmnist" / "raw").exists()
    download = not fmnist_exists

    train_full = datasets.FashionMNIST(root=DATA_DIR, train=True, download=download, transform=transform)

    val_size = int(len(train_full) * val_split)
    train_size = len(train_full) - val_size
    train_ds, val_ds = random_split(train_full, [train_size, val_size],
                                    generator=torch.Generator().manual_seed(42))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                             num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                           num_workers=num_workers, pin_memory=True)

    return train_loader, val_loader


def cifar100_loaders(
    batch_size: int = 128,
    num_workers: int = 0,
    val_split: float = 0.1,
    class_names: List[str] = None
) -> Tuple[DataLoader, DataLoader]:
    if class_names is None:
        class_names = CIFAR100_SUBSET

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.5071, 0.4865, 0.4409], [0.2673, 0.2564, 0.2762])
    ])

    full_train = datasets.CIFAR100(root=DATA_DIR, train=True, download=True, transform=transform)

    label_map = {old: new for new, old in enumerate(CIFAR100_SUBSET_IDX)}
    train_idx = [i for i, (_, lbl) in enumerate(full_train) if lbl in CIFAR100_SUBSET_IDX]

    class _RemapSubset(torch.utils.data.Dataset):
        def __init__(self, ds, idxs, lmap):
            self.ds = ds
            self.idxs = idxs
            self.lmap = lmap
        def __len__(self):
            return len(self.idxs)
        def __getitem__(self, i):
            img, lbl = self.ds[self.idxs[i]]
            return img, self.lmap[lbl]

    subset = _RemapSubset(full_train, train_idx, label_map)

    val_size = int(len(subset) * val_split)
    train_size = len(subset) - val_size
    train_ds, val_ds = random_split(subset, [train_size, val_size],
                                   generator=torch.Generator().manual_seed(42))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                             num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                           num_workers=num_workers, pin_memory=True)

    return train_loader, val_loader
