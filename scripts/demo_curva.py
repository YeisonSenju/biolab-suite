"""Demostración del analizador de curvas con curvas sintéticas de mu y lag conocidos."""
import numpy as np

from core.cinetica import ParametrosMonod, simular_lote
from core.crecimiento import analizar_curva


def curva(lag=2.0, ruido=0.02, seed=0, dt=0.5, t_final=24):
    """OD sintética: espera `lag` h y luego crece según Monod (mu_max = 0.5)."""
    p = ParametrosMonod(mu_max=0.5, Ks=0.01, Yxs=0.45)
    t = np.arange(0, t_final + dt, dt)
    r = simular_lote(p, X0=0.02, S0=2.0, t_final=t_final)
    X = np.interp(np.clip(t - lag, 0, None), r["t"], r["X"])
    rng = np.random.default_rng(seed)
    return t, X * (1 + rng.normal(0, ruido, t.size))


t, od = curva(ruido=0.0)
res = analizar_curva(t, od, od_max_lineal=10)
print(f"Sin ruido: mu = {res['mu']:.3f} (real 0.500) | td = {res['td']:.2f} h | "
      f"lag = {res['t_lag']:.2f} h (real 2.00) | R² = {res['r2']:.4f}")
print(f"  fase exponencial: {res['exponencial'][0]:.1f} a {res['exponencial'][1]:.1f} h | "
      f"estacionaria desde: {res['t_estacionaria']} h")

errores = [analizar_curva(*curva(seed=s), od_max_lineal=10)["mu"] / 0.5 - 1 for s in range(30)]
print(f"Con ruido de 2 % (30 curvas): sesgo medio {np.mean(errores):+.1%}, "
      f"peor caso {np.max(np.abs(errores)):.1%}")



