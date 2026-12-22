"""Motores cinéticos de BioLab Suite.

Python puro: este módulo NO importa Streamlit, para poder probarlo solo.
Unidades: tiempo [h], biomasa X [g/L], sustrato S [g/L].
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats
from scipy.integrate import solve_ivp
from scipy.optimize import curve_fit, least_squares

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


def ajustar_monod_lote(t, X, S, X0, S0, p0=(0.3, 0.5, 0.4)):
    """Estima (mu_max, Ks, Yxs) ajustando una simulación por lote a X(t) y, si hay, S(t).

    Trabaja en escala logarítmica (parámetros siempre > 0) y devuelve intervalos
    de confianza. Un parámetro queda en `mal_determinados` si el extremo superior
    de su IC95 supera 3 veces el inferior; `identificable` es True si no hay ninguno.
    """
    t = np.asarray(t, float)
    t = t - t[0]
    X = np.asarray(X, float)
    S = None if S is None else np.asarray(S, float)

    def residuos(theta):
        r = simular_lote(ParametrosMonod(*np.exp(theta)), X0, S0, t[-1], t_eval=t)
        res = (r["X"] - X) / X.max()
        if S is not None:
            res = np.concatenate([res, (r["S"] - S) / max(S.max(), 1e-12)])
        return res

    lim_inf = np.log([1e-3, 1e-4, 1e-2])
    lim_sup = np.log([10.0, 100.0, 2.0])
    sol = least_squares(residuos, np.log(p0), bounds=(lim_inf, lim_sup))

    n, k = sol.jac.shape
    gl = max(n - k, 1)
    s2 = 2 * sol.cost / gl
    cov = s2 * np.linalg.pinv(sol.jac.T @ sol.jac)
    se = np.sqrt(np.diag(cov))
    tcrit = stats.t.ppf(0.975, gl)

    nombres = ("mu_max", "Ks", "Yxs")
    cota = lambda z: float(np.exp(np.clip(z, -50, 50)))   # evita overflow si el IC es enorme
    ic95 = {nom: (cota(th - tcrit * s), cota(th + tcrit * s))
            for nom, th, s in zip(nombres, sol.x, se)}
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = cov / np.outer(se, se)
    corr_max = float(np.nanmax(np.abs(corr[~np.eye(k, dtype=bool)])))
    cond = float(np.linalg.cond(sol.jac))
    mal_determinados = [nom for nom, (lo, hi) in ic95.items() if hi / lo > 3]
    return {
        "parametros": dict(zip(nombres, np.exp(sol.x))),
        "ic95": ic95,
        "corr": corr,
        "corr_max": corr_max,
        "cond": cond,
        "mal_determinados": mal_determinados,
        "identificable": not mal_determinados,
    }
