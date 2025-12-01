import time
import random
import numpy as np
from mip import Model, xsum, MINIMIZE, OptimizationStatus, CONTINUOUS, Column, BINARY

# =============================================================================
# 1. GERADOR DE INSTÂNCIAS
# =============================================================================
class CInstance:
    def __init__(self, ni=10, nt=10, seed=2025):
        # Mapeamento de capacidade
        gamma_map = {5: 200, 10: 300, 15: 500, 20: 1000}
        if ni not in gamma_map: gamma_map[ni] = 200 * (ni/5)

        np.random.seed(seed)
        random.seed(seed)
        
        self.ni, self.nt = ni, nt
        self.I, self.T = range(ni), range(nt)
        
        # Parâmetros
        self.d = np.random.randint(10, 46, (ni, nt))     # Demanda
        self.p = np.random.randint(20, 151, (ni, nt))    # Produção
        self.f = np.random.randint(2000, 5000, (ni, nt)) # Setup
        self.h = np.floor(self.p * 0.10)                 # Estocagem
        self.gamma = np.full(nt, gamma_map.get(ni, 200)) # Capacidade Global
        self.BigM = np.sum(self.d) * 1.5

# =============================================================================
# 2. PRICING / SUBPROBLEMA (PROGRAMAÇÃO DINÂMICA)
# Serve tanto para DW (Reduced Cost) quanto para LR (Lagrangian Cost)
# =============================================================================
def solve_dp_generic(inst, cost_modifiers, mode='lr'):
    """
    Resolve o subproblema de Lot-Sizing Não Capacitado via DP.
    
    Args:
        cost_modifiers: Vetor de ajustes de custo para cada período t.
        mode: 'lr' para Lagrangian (h + u) ou 'dw' para Dantzig-Wolfe (h - u).
    """
    total_obj = 0
    global_s = np.zeros(inst.nt)

    for i in inst.I:
        
        if mode == 'lr':
            h_mod = [inst.h[i][t] + cost_modifiers[t] for t in inst.T]
        else:
            h_mod = [inst.h[i][t] - cost_modifiers[t] for t in inst.T]
        
        
        min_cost = [float('inf')] * (inst.nt + 1)
        min_cost[0] = 0.0
        parent = [-1] * (inst.nt + 1)
        arc_info = {} 

        for t in inst.T:
            if min_cost[t] == float('inf'): continue
            
            cum_d = 0
            cum_h_mod = 0
            
            for tau in range(t, inst.nt):
                d_curr = inst.d[i][tau]
                cum_d += d_curr
                
               
                for k in range(t, tau):
                    cum_h_mod += h_mod[k] * d_curr
                
                
                cost_arc = inst.f[i][t] + (inst.p[i][t] * cum_d) + cum_h_mod
                
                next_node = tau + 1
                if min_cost[t] + cost_arc < min_cost[next_node]:
                    min_cost[next_node] = min_cost[t] + cost_arc
                    parent[next_node] = t
                    
                    
                    s_prof = np.zeros(inst.nt)
                    curr_stock = 0
                    for k in range(tau, t, -1):
                        curr_stock += inst.d[i][k]
                        s_prof[k-1] = curr_stock
                    arc_info[(t, next_node)] = s_prof

       
        total_obj += min_cost[inst.nt]
        curr = inst.nt
        while curr > 0:
            prev = parent[curr]
            global_s += arc_info[(prev, curr)]
            curr = prev

    return total_obj, global_s

# =============================================================================
# 3. RELAXAÇÃO LAGRANGIANA (LR)
# =============================================================================
def solve_lagrangian_relaxation(inst):
   
    u = np.zeros(inst.nt) 
    lb = -float('inf')
    lambda_step = 2.0
    iter_max = 200
    
    
    ub_estimate = solve_compact_mip_ub(inst) 
    
    no_improve = 0
    
    for k in range(iter_max):
       
        dp_obj, total_s = solve_dp_generic(inst, u, mode='lr')
        
        
        current_lagrangian_val = dp_obj - np.sum(inst.gamma * u)
        
        
        if current_lagrangian_val > lb:
            lb = current_lagrangian_val
            no_improve = 0
        else:
            no_improve += 1
            
      
        grad = total_s - inst.gamma
        
       
        norm_grad = np.sum(grad**2)
        if norm_grad < 1e-6: break 

        
        step = lambda_step * (ub_estimate - current_lagrangian_val) / norm_grad
        
       
        u = np.maximum(0, u + step * grad)
        
        
        if no_improve > 15:
            lambda_step /= 2
            no_improve = 0
        if lambda_step < 0.005:
            break
            
    return lb


def solve_compact_mip_ub(inst):
    m = Model(sense=MINIMIZE, solver_name='CBC')
    m.verbose = 0
    x = [[m.add_var(lb=0) for t in inst.T] for i in inst.I]
    s = [[m.add_var(lb=0) for t in inst.T] for i in inst.I]
    y = [[m.add_var(var_type=BINARY) for t in inst.T] for i in inst.I] # Inteiro
    m.objective = xsum(inst.h[i][t]*s[i][t] + inst.p[i][t]*x[i][t] + inst.f[i][t]*y[i][t] for i in inst.I for t in inst.T)
    for i in inst.I:
        for t in inst.T:
            s_prev = s[i][t-1] if t > 0 else 0
            m += s_prev + x[i][t] == inst.d[i][t] + s[i][t]
            m += x[i][t] <= inst.BigM * y[i][t]
    for t in inst.T:
        m += xsum(s[i][t] for i in inst.I) <= inst.gamma[t]
    
    m.optimize(max_seconds=1)
    if m.num_solutions > 0: return m.objective_value
    return 1e9 

# =============================================================================
# 4. DANTZIG-WOLFE & LP (DO CÓDIGO ANTERIOR)
# =============================================================================
def solve_dantzig_wolfe(inst):
    
    mp = Model(sense=MINIMIZE, solver_name='CBC')
    mp.verbose = 0
    dummy = mp.add_var(obj=1e9, lb=0, name="dummy")
    constrs_cap = [mp.add_constr(0 * dummy <= inst.gamma[t]) for t in inst.T]
    constr_conv = mp.add_constr(dummy == 1)
    
    while True:
        mp.optimize()
        if mp.status != OptimizationStatus.OPTIMAL: return -1
        u_t = [c.pi for c in constrs_cap]
        u_0 = constr_conv.pi
        
        
        min_path_val, col_s = solve_dp_generic(inst, u_t, mode='dw')
        reduced_cost = min_path_val - u_0
        
        if reduced_cost >= -1e-4: return mp.objective_value
        
        
        real_cost = 0
        for i in inst.I:
        
             pass
        col_real_cost = min_path_val + sum(u_t[t] * col_s[t] for t in inst.T)

        constrs = [constr_conv] + [constrs_cap[t] for t in inst.T if col_s[t] > 1e-6]
        coeffs = [1.0] + [col_s[t] for t in inst.T if col_s[t] > 1e-6]
        
        col = Column(constrs=constrs, coeffs=coeffs)
        mp.add_var(obj=col_real_cost, lb=0, column=col)

def solve_compact_lp(inst):
    m = Model(sense=MINIMIZE, solver_name='CBC')
    m.verbose = 0
    x = [[m.add_var(lb=0) for t in inst.T] for i in inst.I]
    s = [[m.add_var(lb=0) for t in inst.T] for i in inst.I]
    y = [[m.add_var(lb=0, ub=1) for t in inst.T] for i in inst.I] # Relaxado
    m.objective = xsum(inst.h[i][t]*s[i][t] + inst.p[i][t]*x[i][t] + inst.f[i][t]*y[i][t] for i in inst.I for t in inst.T)
    for i in inst.I:
        for t in inst.T:
            s_prev = s[i][t-1] if t > 0 else 0
            m += s_prev + x[i][t] == inst.d[i][t] + s[i][t]
            m += x[i][t] <= inst.BigM * y[i][t]
    for t in inst.T:
        m += xsum(s[i][t] for i in inst.I) <= inst.gamma[t]
    m.optimize()
    return m.objective_value

# =============================================================================
# 5. MAIN (COMPARATIVO)
# =============================================================================
def main():
    print(f"{'='*95}")
    print(f"{'COMPARATIVO: LP vs DANTZIG-WOLFE vs LAGRANGIAN RELAXATION':^95}")
    print(f"{'='*95}")
    print(f"{'#':<3} | {'Size':<6} | {'LP Bound':<12} | {'DW Bound':<12} | {'LR Bound':<12} | {'Gap(LR-LP)':<10} | {'Time':<6}")
    print("-" * 95)
    
    ni, nt = 10, 10
    
    for k in range(10):
        seed_k = 2025 + k 
        inst = CInstance(ni, nt, seed=seed_k)
        
        t0 = time.time()
        
        # 1. LP Relaxada
        lp_val = solve_compact_lp(inst)
        
        # 2. Dantzig-Wolfe
        dw_val = solve_dantzig_wolfe(inst)
        
        # 3. Lagrangian Relaxation
        lr_val = solve_lagrangian_relaxation(inst)
        
        tf = time.time()
        
        gap_lp = 0.0
        if lr_val > 0 and lp_val > 0:
            gap_lp = (lr_val - lp_val) / lp_val * 100
            
        print(f"{k+1:<3} | {ni}x{nt:<6} | {lp_val:<12.2f} | {dw_val:<12.2f} | {lr_val:<12.2f} | {gap_lp:<10.2f}% | {tf-t0:<6.2f}")
        
    print("-" * 95)

if __name__ == "__main__":
    main()