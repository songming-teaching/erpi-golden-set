"""Uncertainty quantification utilities for the Prediction layer.

Implements paper §2.3:
  - Epistemic variance via MC Dropout, kept PER-TASK so each endpoint can
    independently trigger the cognitive loop.
  - OOD distance via Mahalanobis on the PCA-projected fused latent, with a
    ridge regulariser ``eps·I`` added to the covariance to keep the inverse
    well-conditioned (especially after PCA).
  - Threshold calibration: a per-task quantile-based τ rather than the
    fragile hard-coded 0.7. Computed on the training set's u_score
    distribution so the trigger rate is controllable (e.g. q=0.85 → top
    15% trigger the cognitive loop).
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import torch


class UncertaintyEstimator:
    def __init__(self, pca_path='pca_model.pth', device='cpu'):
        self.device = device
        data = torch.load(pca_path, map_location=device)
        self.pca_mean = data['pca_mean'].to(device)
        self.pca_components = data['pca_components'].to(device)
        self.mu = data['mu'].to(device)
        self.inv_cov = data['inv_cov'].to(device)
        # Optional per-task trigger thresholds (set by calibrate_thresholds()).
        # When absent, callers fall back to a scalar threshold.
        self.per_task_threshold: Optional[torch.Tensor] = (
            data['per_task_threshold'].to(device)
            if 'per_task_threshold' in data else None
        )
        # Robust-scaling factors used to put mahal / var on comparable
        # ranges at trigger-decision time. fit_pca.py writes these; when
        # absent we default to 1.0 (legacy behaviour: τ on raw mahal).
        self.mahal_scale: float = float(data.get('mahal_scale', 1.0))
        self.var_scale_per_task: Optional[torch.Tensor] = (
            data['var_scale_per_task'].to(device)
            if 'var_scale_per_task' in data else None
        )

    def project_to_pca(self, features):
        if isinstance(features, np.ndarray):
            features = torch.tensor(features, dtype=torch.float32, device=self.device)
        centered = features - self.pca_mean
        return centered @ self.pca_components.t()

    def mahalanobis_distance(self, reduced):
        """``reduced``: (N, k). Returns numpy array (N,)."""
        delta = reduced - self.mu
        # Symmetric quadratic form: dᵀ Σ⁻¹ d
        m_dist = torch.sqrt(torch.clamp(
            torch.sum(delta * (delta @ self.inv_cov.t()), dim=1),
            min=0.0,
        ))
        return m_dist.detach().cpu().numpy()

    @staticmethod
    def mc_dropout_variance(model, data, fp, desc, num_samples: int = 10):
        """Monte-Carlo dropout over ``num_samples`` forward passes.

        Returns
        -------
        per_task_var : np.ndarray, shape (num_tasks,)
            Variance of the sigmoid prediction for every task. Previous
            implementation averaged this down to a single scalar, which made
            each task share the same trigger decision — paper §2.3 explicitly
            requires per-task triggering.
        """
        was_training = model.training
        model.train()  # re-enable dropout
        probs = []
        with torch.no_grad():
            for _ in range(num_samples):
                out = model(data, fp, desc)
                logits = out[0] if isinstance(out, tuple) else out
                probs.append(torch.sigmoid(logits).cpu())
        probs = torch.stack(probs, dim=0)                # (S, B, T)
        # Variance across MC samples, averaged over batch dim (typically B=1
        # at inference time but average is robust to B>1).
        per_task_var = probs.var(dim=0).mean(dim=0)       # (T,)
        if not was_training:
            model.eval()
        return per_task_var.numpy()


# ──────────────────────────────────────────────────────────────────────
# Threshold calibration utilities (paper §2.3 — quantile-based τ).
# ──────────────────────────────────────────────────────────────────────

def calibrate_thresholds(u_scores: np.ndarray, q: float = 0.85) -> np.ndarray:
    """Compute the per-task trigger threshold τ as the q-quantile of train
    u_scores.

    Parameters
    ----------
    u_scores : (N, T) array of per-task uncertainty scores on the train set
    q        : quantile, default 0.85 ⇒ top 15% trigger the cognitive loop

    Returns
    -------
    τ : (T,) numpy array
    """
    u = np.asarray(u_scores)
    if u.ndim != 2:
        raise ValueError(f"u_scores must be 2D (N, T), got shape {u.shape}")
    if not (0.0 < q < 1.0):
        raise ValueError(f"q must be in (0, 1), got {q}")
    return np.quantile(u, q, axis=0).astype(np.float32)


# ──────────────────────────────────────────────────────────────────────
# Covariance regularisation helper for callers that build pca_model.pth
# ──────────────────────────────────────────────────────────────────────

def regularised_inverse_covariance(cov: np.ndarray,
                                   eps: float = 1e-4) -> np.ndarray:
    """Return ``inv(cov + eps · I)`` to avoid singular / near-singular inverses.

    After PCA the empirical covariance is well-conditioned by construction in
    the rare-feature limit, but with k=50 components and only a few thousand
    training molecules some directions still collapse. Adding ``eps · I`` is
    the standard shrinkage trick (Ledoit-Wolf without parameter learning) and
    matches what RDKit's own anomaly scoring uses.
    """
    n = cov.shape[0]
    return np.linalg.inv(cov + eps * np.eye(n, dtype=cov.dtype))
