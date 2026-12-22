"""Demostración del ajuste de Monod con datos sintéticos (valores verdaderos conocidos)."""
import numpy as np

from core.cinetica import ParametrosMonod, ajustar_monod_lote, simular_lote

VERDADERO = ParametrosMonod(mu_max=0.5, Ks=0.2, Yxs=0.45)

rng = np.random.default_rng(42)
t = np.linspace(0, 20, 25)
r = simular_lote(VERDADERO, X0=0.1, S0=10.0, t_final=20, t_eval=t)
X = r["X"] * (1 + rng.normal(0, 0.02, t.size))
S = np.clip(r["S"] * (1 + rng.normal(0, 0.02, t.size)), 0, None)


def mostrar(titulo, aj):
    print(f"\n{titulo}")
    for nombre, real in (("mu_max", 0.5), ("Ks", 0.2), ("Yxs", 0.45)):
        lo, hi = aj["ic95"][nombre]
        est = aj["parametros"][nombre]
        print(f"  {nombre:6s} real {real:5.2f} | estimado {est:6.3f} | IC95 [{lo:.3f}, {hi:.3f}]")
    print(f"  corr. máx.: {aj['corr_max']:.3f} | mal determinados: {aj['mal_determinados'] or 'ninguno'}")


mostrar("Con X0 y S0 verdaderos (0.1 y 10.0)",
        ajustar_monod_lote(t, X, S, X0=0.1, S0=10.0))
mostrar("Usando la primera medición ruidosa como X0 y S0",
        ajustar_monod_lote(t, X, S, X0=X[0], S0=S[0]))



