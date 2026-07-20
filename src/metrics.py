import numpy as np
from .simulator import CrackSim
from typing import Callable, Dict, Iterable, List, Tuple, Union

def MSE_rigurous(gt, sim: CrackSim):
    return sim.variance() + (sim.mean() - gt) ** 2

def MSE(gt, sim: CrackSim):
    return (sim.mean() - gt) ** 2

def MAE(gt, sim: CrackSim):
    return abs(sim.mean() - gt)

def CRPS(gt, sim: CrackSim, gt_scale: float = 3, N_steps: int = 1000):
    x = np.linspace(1e-9, gt * gt_scale, N_steps)
    h = np.heaviside(x - gt, 1)
    diff = sim.rul_cdf(x) - h
    crps = np.trapezoid(diff ** 2, x)
    return float(crps)

def NLL(gt, sim: CrackSim):
    return float(-1.0 * np.log(sim.rul_pdf(gt)))

# =========================
# Helpers for PDF/CDF pairing
# =========================

def _build_x_grid_for_two_dists(
    gt: Union[float, CrackSim],
    sim: CrackSim,
    gt_scale: float,
    N_steps: int
) -> np.ndarray:
    """
    Builds a common x-grid for comparisons.
    - If gt is scalar: uses max(gt, sim.mean()) * gt_scale
    - If gt is CrackSim: uses max(gt.mean(), sim.mean()) * gt_scale
    """
    if isinstance(gt, CrackSim):
        ref = max(float(gt.mean()), float(sim.mean()))
    else:
        ref = max(float(gt), float(sim.mean()))
    x_max = ref * gt_scale
    if not np.isfinite(x_max) or x_max <= 0:
        x_max = 1.0
    return np.linspace(1e-9, x_max, N_steps)

def _gt_pdf_cdf_from_gt(
    gt: Union[float, CrackSim],
    x: np.ndarray,
    *,
    dirac_sigma: float = None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns (pdf_gt(x), cdf_gt(x)) on the provided grid x.

    - If gt is CrackSim: uses gt.rul_pdf and gt.rul_cdf.
    - If gt is scalar: represents GT as a Dirac delta at gt.
      * CDF is exact: Heaviside(x-gt).
      * PDF is approximated with a narrow Gaussian kernel (needed for JS).
        If you want to avoid this modeling choice, pass a CrackSim GT instead.
    """
    x = np.asarray(x, dtype=float)

    if isinstance(gt, CrackSim):
        pdf_gt = np.asarray(gt.rul_pdf(x), dtype=float)
        cdf_gt = np.asarray(gt.rul_cdf(x), dtype=float)
        return pdf_gt, cdf_gt

    # scalar gt: exact step CDF
    y = float(gt)
    cdf_gt = np.heaviside(x - y, 1.0).astype(float)

    # approximate Dirac PDF with narrow Gaussian (for PDF-based metrics)
    # choose a small sigma relative to grid spacing if not provided
    if dirac_sigma is None:
        dx = float(np.mean(np.diff(x)))
        dirac_sigma = max(1e-9, 2.0 * dx)

    pdf_gt = np.exp(-0.5 * ((x - y) / dirac_sigma) ** 2) / (np.sqrt(2.0 * np.pi) * dirac_sigma)

    # normalize numerically
    area = float(np.trapezoid(pdf_gt, x))
    if area > 0 and np.isfinite(area):
        pdf_gt = pdf_gt / area
    else:
        pdf_gt = np.zeros_like(x)

    return pdf_gt, cdf_gt

def _normalize_pdf_trapz(pdf: np.ndarray, x: np.ndarray, eps: float = 1e-15) -> np.ndarray:
    pdf = np.asarray(pdf, dtype=float)
    pdf = np.maximum(pdf, 0.0)
    area = float(np.trapezoid(pdf, x))
    if not np.isfinite(area) or area <= eps:
        # fallback: uniform tiny density to avoid NaNs in divergences
        return np.full_like(pdf, 1.0 / float(len(pdf)))
    return pdf / area

# =========================
# Jensen–Shannon + Wasserstein
# =========================

def JensenShannon(
    gt: Union[float, CrackSim],
    sim: CrackSim,
    gt_scale: float = 3,
    N_steps: int = 2000,
    eps: float = 1e-12,
    dirac_sigma: float = None,
) -> float:
    """
    Jensen–Shannon divergence between two PDFs on a common grid (in nats).

    - If gt is CrackSim: JS(sim || gt) compares two full distributions.
    - If gt is scalar: GT is treated as a Dirac at gt, approximated via a narrow Gaussian
      kernel for the PDF (CDF is exact). If you want a “pure” PDF-vs-PDF case, pass gt as CrackSim.
    """
    x = _build_x_grid_for_two_dists(gt, sim, gt_scale, N_steps)

    pdf_sim = np.asarray(sim.rul_pdf(x), dtype=float)
    pdf_gt, _ = _gt_pdf_cdf_from_gt(gt, x, dirac_sigma=dirac_sigma)

    p = _normalize_pdf_trapz(pdf_sim, x)
    q = _normalize_pdf_trapz(pdf_gt, x)

    # avoid log(0)
    p = np.clip(p, eps, None)
    q = np.clip(q, eps, None)
    p = p / p.sum()
    q = q / q.sum()

    m = 0.5 * (p + q)
    # KL(p||m) + KL(q||m)
    kl_pm = float(np.sum(p * np.log(p / m)))
    kl_qm = float(np.sum(q * np.log(q / m)))
    js = 0.5 * (kl_pm + kl_qm)
    return float(js)

def Wasserstein1(
    gt: Union[float, CrackSim],
    sim: CrackSim,
    gt_scale: float = 3,
    N_steps: int = 2000,
) -> float:
    """
    1-Wasserstein distance (a.k.a. Earth Mover's Distance) in 1D:

        W1(F, G) = ∫ |F(x) - G(x)| dx

    Works naturally for:
    - PDF-vs-PDF if gt is CrackSim (using CDFs)
    - PDF-vs-point if gt is scalar (G is a step at gt)
    """
    x = _build_x_grid_for_two_dists(gt, sim, gt_scale, N_steps)

    F = np.asarray(sim.rul_cdf(x), dtype=float)
    _, G = _gt_pdf_cdf_from_gt(gt, x)

    # clamp just in case numerical CDFs wiggle slightly outside [0,1]
    F = np.clip(F, 0.0, 1.0)
    G = np.clip(G, 0.0, 1.0)

    w1 = float(np.trapezoid(np.abs(F - G), x))
    return float(w1)

# =========================
# Your CRPS decomposition code (unchanged)
# =========================

def _cdf_step_value(r_sorted: np.ndarray, p_sorted: np.ndarray, x: float) -> float:
    """CDF right-continuous per variabile discreta: F(x) = P(X <= x)."""
    idx = np.searchsorted(r_sorted, x, side="right")  # include massa a x
    return float(p_sorted[:idx].sum())

def _crps_integral_and_decomposition(
    r: np.ndarray, p: np.ndarray, y_obs: float, mu_y: float = None
) -> Tuple[float, float, float]:
    """
    Calcola:
      - CRPS integrale: ∫ (F_X - G_Y)^2 dx
      - UCRPS_ACC = ∫_{min(mu_x,mu_y)}^{max(mu_x,mu_y)} (F_X - G_Y)^2 dx
      - UCRPS_U   = resto: (-∞, min) + (max, ∞)
    con G_Y CDF a gradino in y_obs (delta di Dirac), mu_y=E[Y] (default = y_obs).
    """
    r = np.asarray(r, dtype=float)
    p = np.asarray(p, dtype=float)
    p = p / p.sum()

    order = np.argsort(r)
    r_sorted = r[order]
    p_sorted = p[order]

    mu_x = float(np.sum(r_sorted * p_sorted))      # E[X]
    if mu_y is None:
        mu_y = float(y_obs)                        # E[Y] = y* per GT deterministica

    x_grid = np.unique(np.concatenate([r_sorted, [y_obs, mu_x, mu_y]]))
    x_grid.sort()

    total = 0.0
    acc   = 0.0

    lo_acc = min(mu_x, mu_y)
    hi_acc = max(mu_x, mu_y)

    def _G_y(x_left: float) -> float:
        return 0.0 if x_left < y_obs else 1.0

    for i in range(len(x_grid) - 1):
        a = float(x_grid[i])
        b = float(x_grid[i + 1])
        if b <= a:
            continue

        F_left = _cdf_step_value(r_sorted, p_sorted, a)
        G_left = _G_y(a)
        val = (F_left - G_left) ** 2
        seg_len = b - a

        contrib_total = val * seg_len
        total += contrib_total

        left_overlap  = max(a, lo_acc)
        right_overlap = min(b, hi_acc)
        acc_len = max(0.0, right_overlap - left_overlap)
        acc += val * acc_len

    u = max(0.0, total - acc)
    acc = max(0.0, acc)

    return float(total), float(acc), float(u)

def CRPS_decomposed(gt, sim: CrackSim, gt_scale: float = 3, N_steps: int = 1000):
    """
    Computes CRPS and its decomposition into:
      - accuracy term (acc)
      - uncertainty term (unc)
    using the same grid-based approach as the simple CRPS() function.
    """
    x = np.linspace(1e-9, gt * gt_scale, N_steps)

    F = sim.rul_cdf(x)
    G = np.heaviside(x - gt, 1)

    pdf = np.gradient(F, x)
    pdf = np.maximum(pdf, 0)
    pdf = pdf / pdf.sum()

    crps_full, acc, unc = _crps_integral_and_decomposition(
        r=x,
        p=pdf,
        y_obs=gt,
        mu_y=gt
    )

    return crps_full, acc, unc
