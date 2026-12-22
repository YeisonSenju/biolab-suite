"""Análisis de curvas de crecimiento (OD600 vs tiempo). Python puro."""
from __future__ import annotations

import numpy as np
from scipy.signal import savgol_filter
from scipy.stats import linregress


def analizar_curva(t, od, blanco=0.0, ventana=5, r2_min=0.98,
                   od_max_lineal=0.4, suavizar=True):
    """Detecta fases y calcula mu_max y tiempo de duplicación.

    mu_max = pendiente máxima de ln(OD) en una ventana deslizante de `ventana`
    puntos con R² >= r2_min. t_lag = cruce de la tangente con ln(OD inicial).
    """
    t = np.asarray(t, float)
    od = np.asarray(od, float) - blanco
    if t.size != od.size or t.size < ventana + 2:
        raise ValueError("Pocos datos o t y OD con distinto tamaño.")
    if (od <= 0).any():
        raise ValueError("Hay OD <= 0 tras restar el blanco: revisa el blanco o quita esos puntos.")

    y = np.log(od)
    if suavizar and y.size >= 7:
        y_s = savgol_filter(y, window_length=5, polyorder=2)
    else:
        y_s = y

    mejor, i_mejor = None, None
    for i in range(t.size - ventana + 1):
        sl = slice(i, i + ventana)
        r = linregress(t[sl], y_s[sl])
        if r.rvalue**2 >= r2_min and (mejor is None or r.slope > mejor.slope):
            mejor, i_mejor = r, i
    if mejor is None or mejor.slope <= 0:
        raise ValueError("No se encontró una fase exponencial con R² suficiente.")

    mu = float(mejor.slope)
    t_ini, t_fin = float(t[i_mejor]), float(t[i_mejor + ventana - 1])
    t_lag = float((y_s[0] - mejor.intercept) / mu)

    pendiente_local = np.gradient(y_s, t)
    despues = np.where((np.arange(t.size) > i_mejor + ventana - 1)
                       & (pendiente_local < 0.1 * mu))[0]
    t_estacionaria = float(t[despues[0]]) if despues.size else None

    avisos = []
    if od[i_mejor:i_mejor + ventana].max() > od_max_lineal:
        avisos.append(f"La fase exponencial supera OD {od_max_lineal}: el espectrofotómetro "
                      "deja de ser lineal. Diluye las muestras o calibra OD vs biomasa seca.")
    return {
        "mu": mu, "td": float(np.log(2) / mu), "r2": float(mejor.rvalue**2),
        "t_lag": max(t_lag, 0.0), "exponencial": (t_ini, t_fin),
        "t_estacionaria": t_estacionaria, "avisos": avisos,
        "y_suavizada": y_s,
    }


