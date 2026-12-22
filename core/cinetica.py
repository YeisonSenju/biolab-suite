"""Motores cinéticos de BioLab Suite.

Python puro: este módulo NO importa Streamlit, para poder probarlo solo.
Unidades: tiempo [h], biomasa X [g/L], sustrato S [g/L].
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp

@dataclass(frozen=True)
class ParametrosMonod:
    mu_max: float  # [1/h]
    Ks: float      # [g/L]
    Yxs: float     # [g biomasa / g sustrato]

    def mu(self, S):
        """Velocidad específica de crecimiento de Monod. S < 0 se trata como 0."""
        S = np.maximum(S, 0.0)
        return self.mu_max * S / (self.Ks + S)

def _integrar(f, y0, t_final, n_puntos, t_eval):
    """Integra el sistema de EDOs y devuelve la solución de solve_ivp."""
    if t_eval is None:
        t_eval = np.linspace(0.0, t_final, n_puntos)
    t_eval = np.asarray(t_eval, dtype=float)
    sol = solve_ivp(f, (t_eval[0], t_eval[-1]), y0, t_eval=t_eval,
                    method="LSODA", rtol=1e-8, atol=1e-10)
    if not sol.success:
        raise RuntimeError(f"La integración falló: {sol.message}")
    return sol

def simular_lote(p: ParametrosMonod, X0, S0, t_final, n_puntos=400, t_eval=None):
    """Reactor por lote: dX/dt = mu X ; dS/dt = -mu X / Yxs."""
    def f(t, y):
        X, S = y
        mu = p.mu(S)
        return [mu * X, -mu * X / p.Yxs]

    sol = _integrar(f, [X0, S0], t_final, n_puntos, t_eval)
    return {"t": sol.t, "X": sol.y[0], "S": sol.y[1]}


def simular_quimiostato(p: ParametrosMonod, D, S_alim, X0, S0, t_final, n_puntos=400):
    """Quimiostato: dX/dt = (mu - D) X ; dS/dt = D (S_alim - S) - mu X / Yxs."""
    def f(t, y):
        X, S = y
        mu = p.mu(S)
        return [(mu - D) * X, D * (S_alim - S) - mu * X / p.Yxs]

    sol = _integrar(f, [X0, S0], t_final, n_puntos, None)
    return {"t": sol.t, "X": sol.y[0], "S": sol.y[1]}


def estado_estacionario_quimiostato(p: ParametrosMonod, D, S_alim):
    """Solución analítica del quimiostato. Hay lavado si D >= D_crit."""
    D_crit = p.mu_max * S_alim / (p.Ks + S_alim)
    if D >= D_crit:
        return {"X": 0.0, "S": S_alim, "lavado": True, "D_crit": D_crit}
    S = p.Ks * D / (p.mu_max - D)
    return {"X": p.Yxs * (S_alim - S), "S": S, "lavado": False, "D_crit": D_crit}


def simular_lote_alimentado(p: ParametrosMonod, X0, S0, V0, F, S_alim, t_final, n_puntos=400):
    """Lote alimentado. F [L/h] puede ser un número o una función F(t).

    Estados: X, S, V.  dX/dt = (mu - F/V) X ; dS/dt = (F/V)(S_alim - S) - mu X / Yxs ; dV/dt = F
    """
    F_t = F if callable(F) else (lambda t: F)

    def f(t, y):
        X, S, V = y
        mu = p.mu(S)
        q = F_t(t) / V
        return [(mu - q) * X, q * (S_alim - S) - mu * X / p.Yxs, F_t(t)]

    sol = _integrar(f, [X0, S0, V0], t_final, n_puntos, None)
    return {"t": sol.t, "X": sol.y[0], "S": sol.y[1], "V": sol.y[2]}
