import numpy as np
import pytest

from core.cinetica import ParametrosMonod, simular_lote
from core.crecimiento import analizar_curva


def _curva(lag=2.0, ruido=0.0, seed=0, dt=0.5, t_final=24):
    """Curva sintética: espera `lag` horas y luego crece según Monod."""
    p = ParametrosMonod(mu_max=0.5, Ks=0.01, Yxs=0.45)   # Ks << S0: mu observada ~ mu_max
    t = np.arange(0, t_final + dt, dt)
    r = simular_lote(p, X0=0.02, S0=2.0, t_final=t_final)
    X = np.interp(np.clip(t - lag, 0, None), r["t"], r["X"])
    rng = np.random.default_rng(seed)
    return t, X * (1 + rng.normal(0, ruido, t.size))


def test_mu_sin_ruido():
    t, od = _curva()
    res = analizar_curva(t, od, od_max_lineal=10)
    assert res["mu"] == pytest.approx(0.5, rel=0.03)
    assert res["td"] == pytest.approx(np.log(2) / 0.5, rel=0.03)


def test_lag_detectado():
    t, od = _curva(lag=2.0)
    res = analizar_curva(t, od, od_max_lineal=10)
    assert res["t_lag"] == pytest.approx(2.0, abs=0.7)


def test_mu_con_ruido():
    t, od = _curva(ruido=0.02, seed=7)
    res = analizar_curva(t, od, od_max_lineal=10)
    assert res["mu"] == pytest.approx(0.5, rel=0.12)


def test_estacionaria_posterior_a_la_exponencial():
    t, od = _curva()
    res = analizar_curva(t, od, od_max_lineal=10)
    assert res["t_estacionaria"] is not None
    assert res["t_estacionaria"] > res["exponencial"][1]


def test_aviso_de_linealidad():
    t, od = _curva()
    res = analizar_curva(t, od * 30, od_max_lineal=0.4)   # exponencial ocurre con OD > 0.4
    assert res["avisos"]


def test_blanco_invalido():
    with pytest.raises(ValueError):
        analizar_curva([0, 1, 2, 3, 4, 5, 6, 7], [0.05] * 8, blanco=0.06)




