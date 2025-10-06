import torch
import torch.nn as nn
from typing import Dict, List

def train_epoch(model: nn.Module, loader, opt, device) -> float:
    model.train()
    total_loss = 0
    criterion = nn.MSELoss()

    for x, _ in loader:
        x = x.to(device)
        opt.zero_grad()
        recon = model(x)
        loss = criterion(recon, x)
        loss.backward()
        opt.step()
        total_loss += loss.item() * x.size(0)

    return total_loss / len(loader.dataset)

def eval_epoch(model: nn.Module, loader, device) -> float:
    model.eval()
    total_loss = 0
    criterion = nn.MSELoss()

    with torch.no_grad():
        for x, _ in loader:
            x = x.to(device)
            recon = model(x)
            loss = criterion(recon, x)
            total_loss += loss.item() * x.size(0)

    return total_loss / len(loader.dataset)

def fit(
    model: nn.Module,
    train_loader,
    val_loader,
    device,
    epochs: int,
    lr: float,
    ckpt_path: str
) -> Dict[str, List[float]]:
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    history = {'train_loss': [], 'val_loss': []}
    best_val = float('inf')

    for ep in range(epochs):
        train_loss = train_epoch(model, train_loader, opt, device)
        val_loss = eval_epoch(model, val_loader, device)

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)

        print(f"Epoch {ep+1}/{epochs} - Train: {train_loss:.4f}, Val: {val_loss:.4f}")

        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), ckpt_path)

    return history
