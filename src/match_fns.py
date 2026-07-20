import numpy as np 
from .metrics import CRPS
from .simulator import _draw_normal

def match_expected(sim, target):
    c = sim.mean()-target
    # print(c)
    return c

def match_variance(sim, target):
    c = sim.variance()-target
    # print(c)
    return c
        
def match_crps(sim, target, GT_RUL):
    c = CRPS(GT_RUL, sim) -target
    return -1*c


def sweep_sigmas(sim,x_0,target_fn,target_value,mu,s_0,lr, tol = 1e-2,maxiter = 100, N_samples = 33, fn_args:list = []):
    
    stop_flag = False
    cnt = 0
    trsh = target_value*tol
    
    # pbar = tqdm(total = maxiter+1)
    while not stop_flag:
        w_samples = _draw_normal(mu,s_0, N_samples, 42)
        sim.sample_prognostics(x_0, w_samples)
        if len(fn_args) == 0:
            cst = target_fn(sim,target_value)
        else:
            cst = target_fn(sim,target_value, *fn_args)
            
        
        if abs(cst) <= trsh:
            stop_flag = True
        elif maxiter < cnt :
            print('Maximum iterations reached. Cost value: ',cst )
            stop_flag = True
        else:
            s_0 = s_0 - cst*lr
            s_0 = np.clip(s_0, 1e-24, 4)
            cnt +=1
            # pbar.update()
            print(f'Cost: {cst}, trsh: {trsh}, std: {s_0}, {cnt}/{maxiter}', end = '\r',  flush=True)
    # pbar.close()
    print('\n')
    return s_0