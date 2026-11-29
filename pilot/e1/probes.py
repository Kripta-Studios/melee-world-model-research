"""Sonda de colapso de representaciones (SADL 2611.21596, PROPUESTA 1 de research/sota_2611) y término SADL.

Sonda (se registra en cada evaluación de W1-L y de cualquier encoder preentrenado):
- var por dimensión entre muestras (min, mediana, media, fracción de dimensiones con var < 1e-6 · var media);
- f = tr(Cov(X)) / E[||x||²]: fracción de la energía en variación entre muestras (f_H, f_Z en el paper);
- erank (Roy–Vetterli) sobre los autovalores de la covarianza: exp(H(p)), p = λ / Σλ;
- coseno medio entre pares de muestras distintas (sin centrar);
- clase: C (colapsado, f < 0,05), D (degradado, f < 0,5), OK; umbrales de la nota 2611.21596.md §5.

SADL (desactivado por defecto): reimplementación del Algoritmo 1 y apéndice B de arXiv:2611.21596v1.
Las capacidades usan covarianza 1/N, log-determinantes normalizados y blanqueo Cholesky FP32. La demanda y Z son
referencias sin gradiente; la energía y la escala ridge de H permanecen diferenciables. D(0) se evalúa sobre un
endpoint nulo de igual forma, se cachea y no altera el estado del generador aleatorio.
"""
from __future__ import annotations

import numpy as np
import torch


def validation_probe_anchors(games, history, max_frames=4096):
    """Primeras partidas elegibles por SHA, hasta 64 anclas equiespaciadas por partida."""
    if max_frames <= 0:
        raise ValueError("max_frames debe ser positivo")
    parts = []
    remaining = max_frames
    for game in sorted(games, key=lambda g: g["sha1"]):
        if game["split"] != "val":
            raise ValueError("la sonda requiere partidas de validación")
        first, last = history - 1, game["n"] - 2
        if last - first + 1 < 64:
            continue
        stride = (last - first) // 63
        count = min(remaining, 64)
        parts.append(game["lstart"] + first + stride * np.arange(count, dtype=np.int64))
        remaining -= count
        if not remaining:
            break
    if not parts:
        raise ValueError("sin partidas elegibles para la sonda")
    return np.concatenate(parts)


@torch.no_grad()
def collapse_probe(X: torch.Tensor, max_pairs: int = 4096) -> dict:
    """X [N, d] (se convierte a fp32). Devuelve métricas escalares."""
    X = X.detach().float()
    N, d = X.shape
    mu = X.mean(0)
    Xc = X - mu
    var = Xc.pow(2).mean(0)
    energy = X.pow(2).sum(1).mean()
    f = (var.sum() / energy.clamp_min(1e-12)).item()
    cov = Xc.T @ Xc / max(N - 1, 1)
    # eigvalsh is a diagnostic only.  MPS has no float64 kernels, so perform
    # this covariance eigendecomposition on CPU without changing encoder
    # forward/backward placement or gradients (the whole probe is no_grad).
    ev = torch.linalg.eigvalsh(cov.detach().cpu().double()).clamp_min(0)
    p = ev / ev.sum().clamp_min(1e-30)
    erank = torch.exp(-(p * torch.log(p.clamp_min(1e-30))).sum()).item()
    Xn = torch.nn.functional.normalize(X[:max_pairs], dim=1)
    S = Xn @ Xn.T
    n = S.shape[0]
    mean_cos = ((S.sum() - S.diagonal().sum()) / max(n * (n - 1), 1)).item()
    vmean = var.mean().clamp_min(1e-30)
    cls = "C" if f < 0.05 else ("D" if f < 0.5 else "OK")
    return dict(n=N, d=d, f_between=f, erank=erank, erank_frac=erank / d, mean_cos=mean_cos,
                var_min=var.min().item(), var_median=var.median().item(), var_mean=var.mean().item(),
                frac_dead_dims=(var < 1e-6 * vmean).float().mean().item(), mean_norm=mu.norm().item(),
                cls=cls)


def _covariance(X: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    X = X.float()
    N, d = X.shape
    Xc = X - X.mean(0)
    return Xc, Xc.T @ Xc / N


def _spd_logdet(A: torch.Tensor) -> torch.Tensor:
    L = torch.linalg.cholesky(A)
    return 2 * L.diagonal().log().sum()


def f_exc(X: torch.Tensor, gamma: float = 9.0, eps: float = 1e-6) -> torch.Tensor:
    """Excitation capacity, Equation 3 (FP32, covariance normalized by N)."""
    X = X.float()
    N, d = X.shape
    if N < 2 or d < 1:
        return X.sum() * 0
    _, cov = _covariance(X)
    energy = (X.square().sum() / (N * d)).clamp_min(eps)
    m = min(d, N - 1)
    eye = torch.eye(d, dtype=X.dtype, device=X.device)
    num = _spd_logdet(eye + gamma * cov / energy)
    den = m * np.log1p(gamma * d / m)
    return num / den


def k_transmission(H: torch.Tensor, Z: torch.Tensor, gamma: float = 9.0, rho: float = 1e-3,
                   eps: float = 1e-6) -> torch.Tensor:
    """Transmission capacity, Equations 4–5, with Appendix-B Cholesky whitening."""
    H, Z = H.float(), Z.float()
    N = H.shape[0]
    if N < 2:
        return H.sum() * 0
    Hc, Chh = _covariance(H)
    Zc, Czz = _covariance(Z)
    Chz = Hc.T @ Zc / N
    dh, dz = H.shape[1], Z.shape[1]
    tau_h = (Chh.diagonal().sum() / dh).clamp_min(eps)
    tau_z = (Czz.diagonal().sum() / dz).clamp_min(eps)
    Ah = Chh + rho * tau_h * torch.eye(dh, dtype=H.dtype, device=H.device)
    Az = Czz + rho * tau_z * torch.eye(dz, dtype=Z.dtype, device=Z.device)
    Lh = torch.linalg.cholesky(Ah)
    Lz = torch.linalg.cholesky(Az)
    T = torch.linalg.solve_triangular(Lh, Chz, upper=False)
    T = torch.linalg.solve_triangular(Lz, T.T, upper=False).T
    gram = T @ T.T if dh <= dz else T.T @ T
    eye = torch.eye(gram.shape[0], dtype=gram.dtype, device=gram.device)
    m = min(dh, dz, N - 1)
    return _spd_logdet(eye + gamma * gram) / (m * np.log1p(gamma))


@torch.no_grad()
def demand_zero_reference(demand_regularizer, endpoint: torch.Tensor) -> torch.Tensor:
    """D(0) with endpoint shape preserved and CPU/CUDA RNG restored exactly (Appendix B)."""
    cpu_state = torch.random.get_rng_state()
    cuda_state = torch.cuda.get_rng_state(endpoint.device) if endpoint.device.type == "cuda" else None
    try:
        return demand_regularizer(torch.zeros_like(endpoint)).detach().float()
    finally:
        torch.random.set_rng_state(cpu_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state(cuda_state, endpoint.device)


class SADL(torch.nn.Module):
    def __init__(self, lam: float = 0.01, alpha: float = 0.5, gamma: float = 9.0, rho: float = 1e-3,
                 eps: float = 1e-6):
        super().__init__()
        self.lam, self.alpha, self.gamma, self.rho, self.eps = lam, alpha, gamma, rho, eps
        self.register_buffer("D0", torch.tensor(float("nan")))
        self._reference_shape = None

    def set_reference(self, value: torch.Tensor) -> None:
        value = value.detach().float().to(self.D0.device)
        if value.numel() != 1 or not torch.isfinite(value) or value <= 0:
            raise ValueError("D(0) debe ser un escalar positivo y finito")
        self.D0.copy_(value)

    def calibrate(self, demand_regularizer, endpoint: torch.Tensor) -> None:
        shape = tuple(endpoint.shape)
        if torch.isnan(self.D0):
            self.set_reference(demand_zero_reference(demand_regularizer, endpoint))
            self._reference_shape = shape
        elif self._reference_shape is not None and shape != self._reference_shape:
            raise ValueError(f"cambió la forma del endpoint SADL: {self._reference_shape} -> {shape}")

    def forward(self, H: torch.Tensor, Z: torch.Tensor, Dz: torch.Tensor) -> tuple[torch.Tensor, dict]:
        """H [N, dh] (salida del encoder antes del proyector), Z [N, dz] (proyector BN), Dz = SIGReg(Z) (escalar)."""
        if torch.isnan(self.D0):
            raise RuntimeError("calibre D(0) antes de evaluar SADL")
        with torch.autocast(device_type=H.device.type, enabled=False):
            q_reg = (1 - Dz.detach().float() / self.D0.clamp_min(1e-12)).clamp(0, 1)
            q_exc = f_exc(Z.detach(), self.gamma, self.eps)
            q = torch.exp((1 - self.alpha) * torch.log(q_reg + self.eps)
                          + self.alpha * torch.log(q_exc + self.eps)).detach()
            k_exc = f_exc(H, self.gamma, self.eps)
            k_tr = k_transmission(H, Z.detach(), self.gamma, self.rho, self.eps)
            k = torch.minimum(k_exc, k_tr)
            S = torch.relu(torch.log(q + self.eps) - torch.log(k + self.eps)).square()
        stats = dict(sadl_S=S.detach(), sadl_q=q, sadl_q_reg=q_reg.detach(), sadl_q_exc=q_exc.detach(),
                     sadl_k=k.detach(), sadl_k_exc=k_exc.detach(), sadl_k_tr=k_tr.detach(), sadl_D0=self.D0.detach())
        return self.lam * S, stats
