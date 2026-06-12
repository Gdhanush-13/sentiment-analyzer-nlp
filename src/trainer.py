from typing import Dict

import torch
import torch.nn as nn
from torch.utils.data import DataLoader


class Trainer:
    """Training loop with loss, accuracy tracking, and learning-rate scheduling."""

    def __init__(
        self,
        model: nn.Module,
        device: torch.device,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
    ) -> None:
        self.model  = model.to(device)
        self.device = device
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.Adam(
            model.parameters(), lr=lr, weight_decay=weight_decay
        )
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, patience=2, factor=0.5, verbose=True
        )
        self.history: Dict[str, list] = {
            "train_loss": [], "train_acc": [],
            "val_loss":   [], "val_acc":   [],
        }

    def _run_epoch(self, loader: DataLoader, train: bool) -> tuple[float, float]:
        self.model.train(train)
        total_loss, correct, total = 0.0, 0, 0

        with torch.set_grad_enabled(train):
            for xb, yb in loader:
                xb, yb = xb.to(self.device), yb.to(self.device)
                logits = self.model(xb)
                loss   = self.criterion(logits, yb)

                if train:
                    self.optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    self.optimizer.step()

                total_loss += loss.item() * xb.size(0)
                correct    += (logits.argmax(1) == yb).sum().item()
                total      += xb.size(0)

        return total_loss / total, correct / total

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        epochs: int = 10,
    ) -> Dict[str, list]:
        for epoch in range(1, epochs + 1):
            tr_loss, tr_acc = self._run_epoch(train_loader, train=True)
            vl_loss, vl_acc = self._run_epoch(val_loader,   train=False)
            self.scheduler.step(vl_loss)

            self.history["train_loss"].append(tr_loss)
            self.history["train_acc"].append(tr_acc)
            self.history["val_loss"].append(vl_loss)
            self.history["val_acc"].append(vl_acc)

            print(
                f"Epoch {epoch:3d}/{epochs}  |  "
                f"loss: {tr_loss:.4f}  acc: {tr_acc*100:.2f}%  |  "
                f"val_loss: {vl_loss:.4f}  val_acc: {vl_acc*100:.2f}%"
            )

        return self.history

    def evaluate(self, loader: DataLoader) -> tuple[float, float]:
        return self._run_epoch(loader, train=False)
