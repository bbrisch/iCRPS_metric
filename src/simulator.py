#%%
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt

try:
    from scipy.stats import norm, lognorm
    _HAS_SCIPY = True
except Exception:
    _HAS_SCIPY = False

#%% 

def _draw_normal(mu: float, sigma: float, size: int | tuple[int, ...], rng: np.random.Generator):
    """N(mu, sigma^2) con SciPy si está; si no, NumPy."""
    if _HAS_SCIPY:
        return norm.rvs(loc=mu, scale=sigma, size=size, random_state=rng)
    return rng.normal(loc=mu, scale=sigma, size=size)


class CrackSim():
    def __init__(self,treshold,C, beta, n):
        
        self.treshold = treshold
        self.beta = beta
        self.C = C
        self.n = n
        self.w = 0
                
    def growth_step(self,x):
        x_safe = np.maximum(x, 0.0)
        # inc = (np.exp(self.w) * self.C * (self.beta * np.sqrt(x_safe)) ** self.n).item()
        inc = np.exp(self.w) * self.C * (self.beta * np.sqrt(x_safe)) ** self.n
        return x + inc
    
    def _sim_tray(self, x_0):
        
        stop_sim_flag = False
        x_traj = [x_0]
        x = x_0
        while not stop_sim_flag:
            x = self.growth_step(x)
            x_traj.append(x)
            
            if  self.treshold < x:
                stop_sim_flag = True
                
        return x_traj
    
    def _sim_tray_vectorized(self, x_0):
        
        stop_sim_flag = False
        x = x_0
        rul_array = np.zeros_like(self.w)
        
        while not stop_sim_flag:
            x = self.growth_step(x)
            if  (self.treshold<x).all():
                stop_sim_flag = True
            else:
                rul_array = rul_array + np.logical_not(self.treshold<x)

                
        return rul_array
    
    def sample_prognostics(self,x_0, w_samples, procgress_bar = False):
        # rul_values = np.zeros_like(w_samples)
        # N_trj = len(w_samples)
        
        # Compute values for the RUL
        # for i,w in enumerate(tqdm(w_samples, disable=not procgress_bar)):
        #     self.w = w
        #     rul_values[i] = len(self._sim_tray(x_0))
    
        self.w = w_samples
        rul_array = self._sim_tray_vectorized(x_0)
        
        # Fit a log normal
        self.ln_params = lognorm.fit(rul_array)
        
    def get_gt_RUL(self, x_0):
        self.w = 0
        return len(self._sim_tray(x_0))
    
    def get_gt_RUL_from_w(self,
                      x_0,
                      w: float | None = None,
                      mu_w: float = 0.0,
                      sigma_w: float = 1.0,
                      seed: int | None = None,
                      verbose: bool = True):
        """
        Compute a 'ground-truth' RUL using a specified or sampled w.

        Parameters
        ----------
        x_0 : float
            Initial crack length.
        w : float or None
            If not None, this value of w is used.
            If None, w is sampled from N(mu_w, sigma_w).
        mu_w, sigma_w : float
            Mean and std of w if it must be sampled.
        seed : int or None
            Random seed for reproducible sampling (only used if w is None).
        verbose : bool
            If True, print the chosen w and the resulting RUL.

        Returns
        -------
        rul : int
            Remaining useful life in cycles (number of steps to failure).
        w_used : float
            The value of w that was used to generate this GT.
        """
        # choose w
        if w is None:
            rng = np.random.default_rng(seed)
            w_used = rng.normal(mu_w, sigma_w)
        else:
            w_used = float(w)

        # set and simulate
        self.w = w_used
        traj = self._sim_tray(x_0)
        rul = len(traj)
        
        if verbose:
            print(f"GT RUL = {rul} cycles  (w = {w_used:.4f}, "
                f"mu_w={mu_w:.4f}, sigma_w={sigma_w:.4f})")

        return rul, w_used

        
    
    def rul_pdf(self, x):
        return lognorm.pdf(x, *self.ln_params)
    def rul_cdf(self, x):
        return lognorm.cdf(x, *self.ln_params)
    def variance(self):
        return lognorm.var(*self.ln_params)
    def mean(self):
        return lognorm.mean(*self.ln_params)
        
        
        
        
    
    
#%% 
if __name__ == "__main__":  
    basic_params = {'treshold':100,'C':0.005, 'beta':1.0, 'n':1.3} 
    sim = CrackSim(**basic_params)
    
    # x_0 = 0.0000453999
    # N_samples = 5
    # w_samples = _draw_normal(0.5, 0.1, N_samples, 42)
    # sim.sample_prognostics(x_0, w_samples)                
    
    
    sim2 = CrackSim(**basic_params )
    sim3 = CrackSim(**basic_params )

    x_0 = 0.0000453999
    N_samples = 1000

    GT_RUL = sim.get_gt_RUL(x_0)

    w_samples = _draw_normal(0.5, 0.1, N_samples, 42)
    sim.sample_prognostics(x_0, w_samples)                

    w_samples = _draw_normal(0, 0.5, N_samples, 42)
    sim2.sample_prognostics(x_0, w_samples)
                    
    w_samples = _draw_normal(-0.5,0.5, N_samples, 42)
    sim3.sample_prognostics(x_0, w_samples)                


    print(sim.mean(), sim.variance())
        
        



    x = np.linspace(1e-9, GT_RUL*2, 1000)


    plt.figure()
    plt.plot(x, sim.rul_pdf(x), label = 1)
    plt.plot(x, sim2.rul_pdf(x), label = 2)
    plt.plot(x, sim3.rul_pdf(x), label = 3)

    plt.axvline(GT_RUL, color = 'b')

    plt.legend()
    plt.show()



    x = np.linspace(1e-9, GT_RUL*3, 1000)
    h = np.heaviside(x- GT_RUL,1)


    plt.figure()
    plt.plot(x, sim.rul_cdf(x), label = 1)
    plt.plot(x, sim2.rul_cdf(x), label = 2)
    plt.plot(x, sim3.rul_cdf(x), label = 3)

    plt.plot(x, h, color = 'r')

    plt.legend()
    plt.show()


# %%
