"""Measurement-aware adaptive inference: Equations (10)-(15) and Lagrangian branch routing."""
from __future__ import annotations

import math
from typing import Dict, Tuple

import torch
import torch.nn.functional as F

from .branches import run_branch
from .physics import horn_schunck_flow


class DisplacementErrorModel:
    """Relative pixel-displacement error model epsilon(dp) = sigma_n/dp + beta*dp (Equation 10)."""
    def __init__(self, sigma_n: float = 0.2, beta: float = 0.0125):
        self.sigma_n = float(sigma_n)
        self.beta = float(beta)
        self.dp_star = math.sqrt(self.sigma_n / self.beta)
        self.eps_min = 2.0 * math.sqrt(self.sigma_n * self.beta)

    def epsilon(self, dp):
        dp = torch.as_tensor(dp, dtype=torch.float32).clamp_min(1e-6)
        return self.sigma_n / dp + self.beta * dp

    def ratio(self, dp):
        return self.epsilon(dp) / self.eps_min

    def robust_interval(self, ratio: float = 1.25) -> Tuple[float, float]:
        """Solve (r + 1/r)/2 = ratio for r>=1; returns dp_low, dp_high."""
        r_hi = ratio + math.sqrt(max(ratio * ratio - 1.0, 0.0))
        r_lo = 1.0 / r_hi
        return self.dp_star * r_lo, self.dp_star * r_hi

    def frame_step(self, velocity_prior: float, gsd: float, theta_deg: float, fps: float,
                   n_min: int = 1, n_max: int = 8) -> float:
        """Equation (13): N* = clip(dp* g f / (V cos(theta)), n_min, n_max)."""
        cos_t = math.cos(math.radians(float(theta_deg)))
        denom = max(abs(float(velocity_prior)) * cos_t, 1e-6)
        n = self.dp_star * float(gsd) * float(fps) / denom
        return float(min(max(n, n_min), n_max))

    def branch_epsilon(self, dp_ref: float, s_k: float) -> float:
        """Equation (15): epsilon_k = sigma_n*s_k/dp_ref + beta*dp_ref/s_k."""
        dp_ref = max(float(dp_ref), 1e-6)
        s_k = max(float(s_k), 1e-6)
        return self.sigma_n * s_k / dp_ref + self.beta * dp_ref / s_k

    def branch_ratio(self, dp_ref: float, s_k: float) -> float:
        return self.branch_epsilon(dp_ref, s_k) / self.eps_min


class LagrangianRouter:
    """Solve Equation (14) on a batch by enumerating the Lagrange multiplier lambda."""
    def __init__(self, latency_budget_ms: float = 16.6, branch_latencies_ms: Dict[str, float] | None = None,
                 branch_names: Tuple[str, ...] = ("S", "M", "H")):
        self.budget = float(latency_budget_ms)
        self.names = tuple(branch_names)
        lat = branch_latencies_ms or {"S": 6.0, "M": 9.5, "H": 15.0}
        self.latencies = torch.tensor([float(lat[n]) for n in self.names], dtype=torch.float32)

    def route(self, errors: torch.Tensor) -> Tuple[torch.Tensor, dict]:
        """errors: [B,3] branch errors. Returns chosen indices [B] and routing info."""
        if errors.ndim == 1:
            errors = errors.unsqueeze(0)
        errors = errors.detach().cpu().float()
        B = errors.shape[0]
        lat = self.latencies
        max_lam = float((errors.max() - errors.min()).clamp_min(1e-6)) / float(lat.min().clamp_min(1e-6)) * 5.0 + 1.0
        lambdas = torch.linspace(0.0, max_lam, steps=400)
        best = None
        for lam in lambdas:
            score = errors + lam * lat.unsqueeze(0)
            choice = score.argmin(dim=1)
            avg_lat = float(lat[choice].mean())
            avg_err = float(errors[torch.arange(B), choice].mean())
            if avg_lat <= self.budget + 1e-6:
                if best is None or avg_err < best[0] - 1e-12:
                    best = (avg_err, avg_lat, choice, float(lam))
        if best is None:
            choice = torch.full((B,), int(lat.argmin()), dtype=torch.long)
            best = (float(errors[torch.arange(B), choice].mean()), float(lat[choice].mean()), choice, 0.0)
        return best[2], {"avg_error": best[0], "avg_latency_ms": best[1], "lambda": best[3]}


class MeasurementAwareInference:
    """Route a tile through Branch-S/M/H according to displacement and a latency budget."""
    def __init__(self, model: torch.nn.Module, cfg: dict):
        sc = cfg.get("scheduler", {})
        self.model = model
        self.model_cfg = cfg.get("model", {})
        self.branches = dict(self.model_cfg.get("branches", {"S": 2.0, "M": 1.0, "H": 0.5}))
        self.error_model = DisplacementErrorModel(float(sc.get("sigma_n", 0.2)), float(sc.get("beta", 0.0125)))
        self.router = LagrangianRouter(float(sc.get("latency_budget_ms", 16.6)),
                                       sc.get("branch_latencies_ms", {"S": 6.0, "M": 9.5, "H": 15.0}))
        self.flow_iters = int(sc.get("flow_iterations", 12))

    def estimate_displacement(self, image: torch.Tensor, next_image: torch.Tensor | None) -> float:
        if next_image is None:
            return float(self.error_model.dp_star)
        with torch.no_grad():
            flow = horn_schunck_flow(image, next_image, iterations=self.flow_iters)
            return float(flow.norm(dim=1).mean().item())

    def infer_tile(self, image: torch.Tensor, next_image: torch.Tensor | None = None) -> Tuple[torch.Tensor, dict]:
        if image.ndim == 3:
            image = image.unsqueeze(0)
        with torch.no_grad():
            dp_ref = self.estimate_displacement(image, next_image)
            order = list(self.router.names)
            errs = [self.error_model.branch_epsilon(dp_ref, self.branches[k]) for k in order]
            idx, info = self.router.route(torch.tensor([errs]))
            k = order[int(idx[0])]
            vel = run_branch(self.model, image, self.branches[k])
        info.update({"dp_ref": dp_ref, "branch": k, "branch_errors": dict(zip(order, [float(e) for e in errs]))})
        return vel, info