from __future__ import annotations
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from dataclasses import dataclass, asdict
from typing import Dict, Literal, Optional, Tuple, List
from itertools import product

# ---------------------------------
# Ruido: SciPy si está; si no, NumPy
# ---------------------------------
try:
    from scipy.stats import norm
    _HAS_SCIPY = True
except Exception:
    _HAS_SCIPY = False

def _draw_normal(mu: float, sigma: float, size: int | tuple[int, ...], rng: np.random.Generator):
    """N(mu, sigma^2) con SciPy si está; si no, NumPy."""
    if _HAS_SCIPY:
        return norm.rvs(loc=mu, scale=sigma, size=size, random_state=rng)
    return rng.normal(loc=mu, scale=sigma, size=size)

# ---------------------------------
# Datos base del proceso
# ---------------------------------
@dataclass
class BaseParams:
    C: float = 0.005
    beta: float = 1.0
    n: float = 1.3
    mu_w: float = 0.0
    sigma_w: float = np.sqrt(2.98)
    x_bar: float = 100.0
    kp: int = 100
    kh: int = 1000
    x0: float = float(np.exp(-10))
    sigma_v: float = 10.0

CaseId = Literal["GT_deterministico", "ruido_proceso", "ruido_salida", "ruido_mixto"]
FailOn = Literal["state", "output"]

class PHMSimulator:
    """Simulador del caso de estudio con 4 escenarios y utilidades (DFs, plots)."""

    def __init__(self, params: BaseParams, config: dict):
        self.params = params
        self.config = config

    # ======== estáticos / helpers ========
    @staticmethod
    def growth_step(x: np.ndarray, C: float, beta: float, n: float, w: np.ndarray) -> np.ndarray:
        x_safe = np.maximum(x, 0.0)
        inc = np.exp(w) * C * (beta * np.sqrt(x_safe)) ** n
        return x + inc

    @staticmethod
    def C_eff_for_GT(p: BaseParams) -> float:
        """C_eff que iguala la media de exp(w) del paper cuando w=0 en el simulador."""
        return p.C * float(np.exp(p.mu_w + 0.5 * (p.sigma_w ** 2)))

    @staticmethod
    def pmf_quantile(supp: np.ndarray, pmf: np.ndarray, q: float) -> float | np.nan:
        if pmf.sum() <= 0:
            return np.nan
        c = np.cumsum(pmf / pmf.sum())
        idx = np.searchsorted(c, q, side="left")
        if idx >= len(supp):
            idx = len(supp) - 1
        return float(supp[idx])

    def Ceff_Tstar_rstar(self) -> Tuple[float, Optional[int], Optional[int]]:
        """Devuelve (C_eff, T*, r*)."""
        p = self.params
        C_eff = self.C_eff_for_GT(p)
        x = float(p.x0)
        T_star = None
        for k in range(p.kp, p.kh):
            x = self.growth_step(np.array([x]), C_eff, p.beta, p.n, np.array([0.0]))[0]
            if x >= p.x_bar:
                T_star = k
                break
        r_star = None if T_star is None else (T_star - p.kp)
        return C_eff, T_star, r_star

    # ======== simulación núcleo ========
    def simulate_process(
        self,
        N: int,
        case: CaseId = "GT_deterministico",
        sample_K: int = 100,
        rng: Optional[np.random.Generator] = None,
        clip_at_threshold: bool = False,
        sigma_w_override: Optional[float] = None,
        sigma_v_override: Optional[float] = None,
        C_override: Optional[float] = None,
        failure_on: FailOn = "state",
    ) -> Dict[str, np.ndarray]:

        rng = np.random.default_rng() if rng is None else rng
        p = self.params

        # C local según caso
        if case in ("GT_deterministico", "ruido_salida"):
            C_local = self.C_eff_for_GT(p) if C_override is None else float(C_override)
        else:
            C_local = p.C if C_override is None else float(C_override)

        beta = p.beta
        n = p.n
        mu_w = p.mu_w
        sigma_w = p.sigma_w if sigma_w_override is None else float(sigma_w_override)
        sigma_v = p.sigma_v if sigma_v_override is None else float(sigma_v_override)

        cycles = np.arange(p.kp, p.kh, dtype=int)
        T = len(cycles)

        x = np.full((N,), p.x0, dtype=float)
        y = np.full((N,), p.x0, dtype=float)
        crossed = np.zeros(N, dtype=bool)
        first_cr = np.full(N, -1, dtype=int)

        at_risk = np.zeros(T, dtype=int)
        events = np.zeros(T, dtype=int)

        x_mean = np.zeros(T); x_q05 = np.zeros(T); x_q50 = np.zeros(T); x_q95 = np.zeros(T)
        y_mean = np.zeros(T); y_q05 = np.zeros(T); y_q50 = np.zeros(T); y_q95 = np.zeros(T)

        K = int(min(max(sample_K, 0), N))
        sample_ids = rng.choice(N, size=K, replace=False) if K > 0 else np.array([], dtype=int)
        x_samples = np.zeros((K, T)); y_samples = np.zeros((K, T))

        # generadores de ruido
        if case == "GT_deterministico":
            w_gen = lambda size: _draw_normal(0.0, 0.0, size, rng)
            v_gen = lambda size: _draw_normal(0.0, 0.0, size, rng)
        elif case == "ruido_proceso":
            w_gen = lambda size: _draw_normal(mu_w, sigma_w, size, rng)
            v_gen = lambda size: _draw_normal(0.0, 0.0, size, rng)
        elif case == "ruido_salida":
            w_gen = lambda size: _draw_normal(0.0, 0.0, size, rng)
            v_gen = lambda size: _draw_normal(0.0, sigma_v, size, rng)
        elif case == "ruido_mixto":
            w_gen = lambda size: _draw_normal(mu_w, sigma_w, size, rng)
            v_gen = lambda size: _draw_normal(0.0, sigma_v, size, rng)
        else:
            raise ValueError("case inválido.")

        for t in range(T):
            at_risk[t] = np.count_nonzero(~crossed)
            w = w_gen(N)
            x = self.growth_step(x, C_local, beta, n, w)

            if clip_at_threshold:
                x = np.where(x >= p.x_bar, p.x_bar, x)

            v = v_gen(N)
            y = x + v

            x_mean[t] = float(np.mean(x)); x_q05[t], x_q50[t], x_q95[t] = np.quantile(x, [0.05, 0.5, 0.95])
            y_mean[t] = float(np.mean(y)); y_q05[t], y_q50[t], y_q95[t] = np.quantile(y, [0.05, 0.5, 0.95])

            if K > 0:
                x_samples[:, t] = x[sample_ids]
                y_samples[:, t] = y[sample_ids]

            # primer cruce (state vs output)
            signal = y if failure_on == "output" else x
            new_cr = (~crossed) & (signal >= p.x_bar)
            events[t] = int(np.count_nonzero(new_cr))
            first_cr[new_cr] = cycles[t]
            crossed |= new_cr

        firstpass_pdf = events / float(N)
        cdf = np.cumsum(firstpass_pdf)
        survival = 1.0 - cdf
        hazard = np.zeros_like(firstpass_pdf)
        nz = at_risk > 0
        hazard[nz] = events[nz] / at_risk[nz]

        valid = first_cr >= p.kp
        rul_vals = first_cr[valid] - p.kp
        max_rul = p.kh - p.kp - 1
        rul_pmf = np.zeros(max_rul + 1, dtype=float)
        if rul_vals.size > 0:
            cnts = np.bincount(rul_vals, minlength=max_rul + 1)
            rul_pmf = cnts / float(N)

        meta_sigma_w = sigma_w if case in ("ruido_proceso", "ruido_mixto") else 0.0
        meta_sigma_v = sigma_v if case in ("ruido_salida", "ruido_mixto") else 0.0

        return {
            "params": np.array([asdict(p)], dtype=object),
            "N": np.array([N]),
            "case": np.array([case]),
            "cycles": cycles,
            "x_mean": x_mean, "x_q05": x_q05, "x_q50": x_q50, "x_q95": x_q95,
            "y_mean": y_mean, "y_q05": y_q05, "y_q50": y_q50, "y_q95": y_q95,
            "x_samples": x_samples, "y_samples": y_samples, "sample_ids": sample_ids,
            "first_pass_cycle": first_cr, "events": events, "at_risk": at_risk,
            "firstpass_pdf": firstpass_pdf, "cdf": cdf, "survival": survival, "hazard": hazard,
            "rul_support": np.arange(0, max_rul + 1, dtype=int), "rul_pmf": rul_pmf,
            "sigma_w_used": np.array([meta_sigma_w]), "sigma_v_used": np.array([meta_sigma_v]),
            "C_used": np.array([C_local]),
            "failure_on": np.array([failure_on]),
        }

    # ======== ejecución de escenarios ========
    def run_all(self) -> Dict[str, Dict[str, np.ndarray]]:
        cfg = self.config
        p = self.params
        results: Dict[str, Dict[str, np.ndarray]] = {}

        ss = np.random.SeedSequence(cfg.get("seed", None))
        child_iter = iter(ss.spawn(5000))

        N = int(cfg["N"])
        sample_K = int(cfg.get("sample_K", 300))
        clip = bool(cfg.get("clip_at_threshold", False))

        # GT (opcional)
        if "GT_deterministico" in cfg["cases"]:
            rng = np.random.default_rng(next(child_iter))
            sim = self.simulate_process(
                N=N, case="GT_deterministico",
                sample_K=sample_K, rng=rng, clip_at_threshold=clip,
                failure_on="state", C_override=self.C_eff_for_GT(p)
            )
            results["GT determinístico (w=0, C_eff)"] = sim

        # Proceso: barrido σ_w
        if "ruido_proceso" in cfg["cases"]:
            for s_w in cfg["sigma_w_levels"]:
                label = f"Proc: σ_w={s_w:.3f}"
                rng = np.random.default_rng(next(child_iter))
                sim = self.simulate_process(
                    N=N, case="ruido_proceso",
                    sample_K=sample_K, rng=rng, clip_at_threshold=clip,
                    sigma_w_override=float(s_w), failure_on="state"
                )
                results[label] = sim

        # Salida: barrido σ_v
        if "ruido_salida" in cfg["cases"]:
            for s_v in cfg["sigma_v_levels"]:
                label = f"Salida: σ_v={s_v:.3f}"
                rng = np.random.default_rng(next(child_iter))
                sim = self.simulate_process(
                    N=N, case="ruido_salida",
                    sample_K=sample_K, rng=rng, clip_at_threshold=clip,
                    sigma_v_override=float(s_v), failure_on="output"
                )
                results[label] = sim

        # Mixto: rejilla σ_w x σ_v
        if "ruido_mixto" in cfg["cases"]:
            grid = list(product(cfg["sigma_w_levels"], cfg["sigma_v_levels"])) if cfg.get("mixed_grid", True) \
                   else [(p.sigma_w, p.sigma_v)]
            for s_w, s_v in grid:
                label = f"Mixto: σ_w={s_w:.3f}, σ_v={s_v:.3f}"
                rng = np.random.default_rng(next(child_iter))
                sim = self.simulate_process(
                    N=N, case="ruido_mixto",
                    sample_K=sample_K, rng=rng, clip_at_threshold=clip,
                    sigma_w_override=float(s_w), sigma_v_override=float(s_v),
                    failure_on=cfg.get("mixed_failure_on", "output")
                )
                results[label] = sim

        return results

    # ======== DataFrames ========
    def sim_to_rul_df(self, label: str, sim: Dict[str, np.ndarray]) -> pd.DataFrame:
        supp = sim["rul_support"]
        pmf = sim["rul_pmf"].astype(float)
        case = sim["case"][0]
        sigma_w = float(sim["sigma_w_used"][0])
        sigma_v = float(sim["sigma_v_used"][0])
        C_used = float(sim["C_used"][0])
        failure_on = sim["failure_on"][0]
        N = int(sim["N"][0])

        p = pmf; r = supp.astype(float)
        mean = float((p * r).sum())
        var = float((p * (r - mean) ** 2).sum())
        q05 = self.pmf_quantile(r, p, 0.05)
        q50 = self.pmf_quantile(r, p, 0.50)
        q95 = self.pmf_quantile(r, p, 0.95)

        return pd.DataFrame({
            "label": [label]*len(supp),
            "case": [case]*len(supp),
            "sigma_w": [sigma_w]*len(supp),
            "sigma_v": [sigma_v]*len(supp),
            "C_used": [C_used]*len(supp),
            "failure_on": [failure_on]*len(supp),
            "N": [N]*len(supp),
            "r": supp,
            "pmf": pmf,
            "rul_mean": [mean]*len(supp),
            "rul_var": [var]*len(supp),
            "rul_q05": [q05]*len(supp),
            "rul_q50": [q50]*len(supp),
            "rul_q95": [q95]*len(supp),
        })

    def build_group_dfs(self, results: Dict[str, Dict[str, np.ndarray]]) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        dfs = [self.sim_to_rul_df(k, v) for k, v in results.items()]
        df_all = pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()
        df_proc = df_all[df_all["case"] == "ruido_proceso"].copy()
        df_out  = df_all[df_all["case"] == "ruido_salida"].copy()
        df_mix  = df_all[df_all["case"] == "ruido_mixto"].copy()
        df_proc.sort_values(["sigma_w", "r"], inplace=True, ignore_index=True)
        df_out.sort_values (["sigma_v", "r"], inplace=True, ignore_index=True)
        df_mix.sort_values (["sigma_w", "sigma_v", "r"], inplace=True, ignore_index=True)
        return df_proc, df_out, df_mix

    # ======== Plots (opcionales) ========
    def compare_rul_pmfs(self, title: str, sims: List[Tuple[str, Dict[str, np.ndarray]]], show_gt_line: bool = True):
        plt.figure(figsize=(9, 5))
        any_plotted = False
        for label, sim in sims:
            supp = sim["rul_support"]; pmf = sim["rul_pmf"]
            if pmf.sum() > 0:
                plt.plot(supp, pmf, linewidth=2, label=label)
                any_plotted = True
        if show_gt_line:
            _, _, r_star = self.Ceff_Tstar_rstar()
            if r_star is not None:
                plt.axvline(r_star, linestyle="--", linewidth=2.5, label=f"GT (w=0, C_eff) r*={r_star}")
        plt.title(title); plt.xlabel("RUL (cycles)"); plt.ylabel("P(RUL=r)")
        plt.grid(True, alpha=0.3); plt.legend(); plt.tight_layout()
        if not any_plotted:
            print(f"[AVISO] {title}: nadie cruzó el umbral en el horizonte.")

    def plot_process(self, sim: Dict[str, np.ndarray], use_output: bool = False, title: str = ""):
        """Visual del proceso: bandas Q05–Q95 + media + trayectorias muestreadas."""
        xlab = "Cycle k"; ylab = "Crack length [mm]"
        series_mean = sim["y_mean"] if use_output else sim["x_mean"]
        series_q05  = sim["y_q05"]  if use_output else sim["x_q05"]
        series_q50  = sim["y_q50"]  if use_output else sim["x_q50"]
        series_q95  = sim["y_q95"]  if use_output else sim["x_q95"]
        samples     = sim["y_samples"] if use_output else sim["x_samples"]
        cycles      = sim["cycles"]
        p: BaseParams = BaseParams(**sim["params"][0])

        plt.figure(figsize=(8,4.6))
        plt.fill_between(cycles, series_q05, series_q95, alpha=0.2, label="Q05–Q95")
        plt.plot(cycles, series_mean, linewidth=2.0, label="mean")
        plt.plot(cycles, series_q50, linewidth=1.2, linestyle="--", label="median")
        if samples.size > 0:
            for k in range(min(25, samples.shape[0])):
                plt.plot(cycles, samples[k], linewidth=0.6, alpha=0.6)
        plt.axhline(p.x_bar, linestyle="--", linewidth=1.5, label="threshold")
        case = sim["case"][0]
        tt = title if title else f"Proceso {'(y_k)' if use_output else '(x_k)'} — {case}"
        plt.title(tt); plt.xlabel(xlab); plt.ylabel(ylab); plt.grid(True, alpha=0.3); plt.legend(loc="best"); plt.tight_layout()