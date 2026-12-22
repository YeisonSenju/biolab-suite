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


