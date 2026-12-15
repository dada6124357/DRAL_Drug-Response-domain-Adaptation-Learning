"""Denoising response transfer with latent covariance alignment."""
from __future__ import annotations

import copy
import random
from dataclasses import dataclass

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.nn import functional as F


class ResponseVAE(nn.Module):
    def __init__(self, n_genes: int = 1000, latent_dim: int = 16, dropout: float = 0.3):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(n_genes, 128), nn.BatchNorm1d(128), nn.Dropout(dropout), nn.LeakyReLU(0.2),
        )
        self.mu = nn.Linear(128, latent_dim)
        self.log_variance = nn.Linear(128, latent_dim)
        self.decoder = nn.Sequential(nn.Linear(latent_dim, 128), nn.Linear(128, n_genes))
        self.predictor = nn.Sequential(
            nn.Linear(latent_dim, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(64, 2),
        )

    def encode_distribution(self, values: torch.Tensor):
        hidden = self.encoder(values)
        return self.mu(hidden), self.log_variance(hidden).clamp(-12.0, 8.0)

    def encode(self, values: torch.Tensor) -> torch.Tensor:
        return self.encode_distribution(values)[0]

    @staticmethod
    def sample_latent(mu: torch.Tensor, log_variance: torch.Tensor) -> torch.Tensor:
        return mu + torch.randn_like(mu) * torch.exp(0.5 * log_variance)

    def classify(self, values: torch.Tensor) -> torch.Tensor:
        return self.predictor(self.encode(values))

    def reconstruct(self, values: torch.Tensor, sample: bool = True) -> torch.Tensor:
        mu, log_variance = self.encode_distribution(values)
        latent = self.sample_latent(mu, log_variance) if sample and self.training else mu
        return self.decoder(latent)

@dataclass(frozen=True)
class TransferSettings:
    vae_steps: int = 100
    source_steps: int = 200
    transfer_steps: int = 200
    batch_size: int = 128
    learning_rate: float = 0.001
    ranking_weight: float = 0.25
    reconstruction_weight: float = 0.1
    consistency_weight: float = 1.0
    source_corruption_weight: float = 0.5
    mask_probability: float = 0.1
    gaussian_sd: float = 0.025
    vae_kl_weight: float = 0.01
    coral_weight: float = 2.0
    validate_every: int = 10


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def corrupt(values: torch.Tensor, settings: TransferSettings) -> torch.Tensor:
    observed = (torch.rand_like(values) >= settings.mask_probability).to(values.dtype)
    return (values * observed + torch.randn_like(values) * settings.gaussian_sd).clamp(0.0, 1.0)


def ranking_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    margin = logits[:, 1] - logits[:, 0]
    positive, negative = margin[labels == 1], margin[labels == 0]
    if not len(positive) or not len(negative):
        return margin.sum() * 0.0
    return F.softplus(negative[None, :] - positive[:, None]).mean()


def consistency_loss(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
    first_prob, second_prob = first.softmax(1), second.softmax(1)
    midpoint = ((first_prob + second_prob) / 2.0).clamp_min(1e-7)
    return 0.5 * (
        F.kl_div(midpoint.log(), first_prob, reduction="batchmean")
        + F.kl_div(midpoint.log(), second_prob, reduction="batchmean")
    )


def variational_reconstruction(model: ResponseVAE, clean: torch.Tensor,
                               settings: TransferSettings) -> torch.Tensor:
    mu, log_variance = model.encode_distribution(corrupt(clean, settings))
    latent = model.sample_latent(mu, log_variance)
    kl = -0.5 * (1 + log_variance - mu.square() - log_variance.exp()).mean()
    return F.mse_loss(model.decoder(latent), clean) + settings.vae_kl_weight * kl


def coral_distance(source: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    source = source - source.mean(0, keepdim=True)
    target = target - target.mean(0, keepdim=True)
    source_cov = source.T @ source / max(len(source) - 1, 1)
    target_cov = target.T @ target / max(len(target) - 1, 1)
    dims = source.shape[1]
    return (source_cov - target_cov).square().sum() / (4.0 * dims * dims)


def sample_batch(values: torch.Tensor, labels: torch.Tensor | None,
                 indices: np.ndarray, batch_size: int):
    selected = np.random.choice(indices, size=batch_size, replace=len(indices) < batch_size)
    rows = values[torch.as_tensor(selected, device=values.device)]
    if labels is None:
        return rows, None
    return rows, labels[torch.as_tensor(selected, device=labels.device)]


def prediction_logits(model: ResponseVAE, values: torch.Tensor) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        logits = model.classify(values)
        return (logits[:, 1] - logits[:, 0]).cpu().numpy()


def fit_transfer(source_x: np.ndarray, source_y: np.ndarray,
                 source_train: np.ndarray, source_validation: np.ndarray,
                 target_x: np.ndarray, seed: int, settings: TransferSettings,
                 device: torch.device):
    """Fit using source labels and unlabeled target expression only."""
    seed_everything(seed)
    source = torch.as_tensor(source_x, device=device, dtype=torch.float32)
    target = torch.as_tensor(target_x, device=device, dtype=torch.float32)
    labels = torch.as_tensor(source_y, device=device, dtype=torch.long)
    model = ResponseVAE(source.shape[1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=settings.learning_rate, weight_decay=0.0)
    history = []

    for _ in range(settings.vae_steps):
        model.train()
        batch, _ = sample_batch(source, None, source_train, settings.batch_size)
        mu, log_variance = model.encode_distribution(batch)
        latent = model.sample_latent(mu, log_variance)
        reconstruction = model.decoder(latent)
        reconstruction_loss = (reconstruction - batch).square().sum(1).mean()
        kl_loss = 0.005 * (mu.square() + log_variance.exp() - 1.0 - log_variance).sum(1).mean()
        loss = reconstruction_loss + kl_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()

    class_counts = np.bincount(source_y[source_train], minlength=2)
    weights = torch.as_tensor(
        len(source_train) / (2.0 * np.maximum(class_counts, 1)),
        device=device, dtype=torch.float32,
    )
    weights = weights / weights.mean()

    for _ in range(settings.source_steps):
        model.train()
        batch, batch_y = sample_batch(source, labels, source_train, settings.batch_size)
        logits = model.classify(batch)
        ce = F.cross_entropy(logits, batch_y, weight=weights)
        loss = ce + settings.ranking_weight * ranking_loss(logits, batch_y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()

    best_auc = -np.inf
    best_state = copy.deepcopy(model.state_dict())
    for step in range(settings.transfer_steps):
        model.train()
        source_batch, source_labels = sample_batch(source, labels, source_train, settings.batch_size)
        target_batch, _ = sample_batch(target, None, np.arange(len(target)), settings.batch_size)
        logits = model.classify(source_batch)
        source_ce = F.cross_entropy(logits, source_labels, weight=weights)
        source_rank = ranking_loss(logits, source_labels)
        reconstruction = 0.5 * (
            variational_reconstruction(model, source_batch, settings)
            + variational_reconstruction(model, target_batch, settings)
        )
        noisy_source = corrupt(source_batch, settings)
        noisy_target = corrupt(target_batch, settings)
        noisy_ce = F.cross_entropy(model.classify(noisy_source), source_labels, weight=weights)
        target_consistency = consistency_loss(model.classify(target_batch), model.classify(noisy_target))
        total = (source_ce + settings.ranking_weight * source_rank
                 + settings.reconstruction_weight * reconstruction
                 + settings.source_corruption_weight * noisy_ce
                 + settings.consistency_weight * target_consistency)
        source_latent = model.encode(source_batch)
        target_latent = model.encode(target_batch)
        align_loss = coral_distance(source_latent, target_latent)
        total = total + settings.coral_weight * align_loss

        optimizer.zero_grad(set_to_none=True)
        total.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()

        if (step + 1) % settings.validate_every == 0 or step + 1 == settings.transfer_steps:
            val_values = torch.as_tensor(source_x[source_validation], device=device, dtype=torch.float32)
            val_logits = prediction_logits(model, val_values)
            val_auc = float(roc_auc_score(source_y[source_validation], val_logits))
            history.append({
                "step": step + 1,
                "source_validation_auroc": val_auc,
                "source_ce": float(source_ce.detach().cpu()),
                "ranking": float(source_rank.detach().cpu()),
                "reconstruction": float(reconstruction.detach().cpu()),
                "consistency": float(target_consistency.detach().cpu()),
                "coral_loss": float(align_loss.detach().cpu()),
            })
            if val_auc > best_auc:
                best_auc = val_auc
                best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    model.eval()
    return model, history
