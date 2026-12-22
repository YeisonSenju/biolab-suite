"""Motores cinéticos de BioLab Suite.

Python puro: este módulo NO importa Streamlit, para poder probarlo solo.
Unidades: tiempo [h], biomasa X [g/L], sustrato S [g/L].
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats
from scipy.integrate import solve_ivp
from scipy.optimize import curve_fit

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


def velocidad_enzimatica(S, Vmax, Km, I=0.0, Ki=np.inf, tipo="ninguna"):
    """Michaelis-Menten con inhibición.

    tipo: ninguna | competitiva | no_competitiva | acompetitiva | sustrato
    (en 'sustrato', Ki hace de Ksi: inhibición por exceso de sustrato).
    """
    S = np.asarray(S, dtype=float)
    if tipo == "ninguna":
        return Vmax * S / (Km + S)
    if tipo == "competitiva":
        return Vmax * S / (Km * (1 + I / Ki) + S)
    if tipo == "no_competitiva":
        return Vmax * S / ((Km + S) * (1 + I / Ki))
    if tipo == "acompetitiva":
        return Vmax * S / (Km + S * (1 + I / Ki))
    if tipo == "sustrato":
        return Vmax * S / (Km + S + S**2 / Ki)
    raise ValueError(f"Tipo de inhibición desconocido: {tipo}")


def ajustar_michaelis_menten(S, v, ponderar=False):
    """Regresión no lineal v = Vmax S / (Km + S) con IC 95 % y R².

    ponderar=True da peso 1/v a cada punto (error proporcional a v), que es lo
    habitual en datos de laboratorio. Sin ponderar se asume error constante.
    """
    S, v = np.asarray(S, float), np.asarray(v, float)
    if S.size < 3:
        raise ValueError("Se necesitan al menos 3 puntos.")
    if ponderar and (v <= 0).any():
        raise ValueError("Con ponderar=True todas las velocidades deben ser > 0.")
    modelo = lambda s, Vmax, Km: Vmax * s / (Km + s)
    pesos = {"sigma": v, "absolute_sigma": False} if ponderar else {}
    popt, pcov = curve_fit(modelo, S, v, p0=[1.2 * v.max(), np.median(S)],
                           bounds=(0, np.inf), **pesos)
    se = np.sqrt(np.diag(pcov))
    t = stats.t.ppf(0.975, S.size - 2)
    ss_res = np.sum((v - modelo(S, *popt)) ** 2)
    ss_tot = np.sum((v - v.mean()) ** 2)
    return {
        "Vmax": popt[0], "Km": popt[1],
        "ic95": {"Vmax": (popt[0] - t * se[0], popt[0] + t * se[0]),
                 "Km": (popt[1] - t * se[1], popt[1] + t * se[1])},
        "r2": 1 - ss_res / ss_tot,
    }



