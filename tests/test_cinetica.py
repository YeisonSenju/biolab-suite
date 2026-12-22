import numpy as np
import pytest

from core.cinetica import (
    ParametrosMonod,
    estado_estacionario_quimiostato,
    simular_lote,
    simular_lote_alimentado,
    simular_quimiostato,
)

P = ParametrosMonod(mu_max=0.5, Ks=0.2, Yxs=0.45)


def test_lote_balance_de_masa():
    r = simular_lote(P, X0=0.1, S0=10.0, t_final=40)
    invariante = r["X"] + P.Yxs * r["S"]          # constante si no hay mantenimiento
    assert np.allclose(invariante, invariante[0], rtol=1e-6)


def test_lote_exponencial_con_exceso_de_sustrato():
    p = ParametrosMonod(mu_max=0.5, Ks=0.001, Yxs=0.5)
    r = simular_lote(p, X0=0.01, S0=100.0, t_final=5)
    pendiente = np.polyfit(r["t"], np.log(r["X"]), 1)[0]
    assert pendiente == pytest.approx(0.5, rel=0.01)


def test_lote_sustrato_nunca_negativo():
    r = simular_lote(P, X0=0.1, S0=10.0, t_final=40)
    assert (r["S"] > -1e-6).all()


# ---------- Quimiostato ----------
def test_quimiostato_converge_al_estado_estacionario():
    D, Sf = 0.2, 10.0
    r = simular_quimiostato(P, D=D, S_alim=Sf, X0=0.5, S0=Sf, t_final=200)
    ee = estado_estacionario_quimiostato(P, D, Sf)
    assert r["X"][-1] == pytest.approx(ee["X"], rel=1e-3)
    assert r["S"][-1] == pytest.approx(ee["S"], rel=1e-3)


def test_quimiostato_lavado():
    Sf = 10.0
    # D_crit < mu_max: hay lavado incluso con D ligeramente menor que mu_max
    assert estado_estacionario_quimiostato(P, 0.495, Sf)["lavado"]
    r = simular_quimiostato(P, D=0.8, S_alim=Sf, X0=1.0, S0=1.0, t_final=100)
    assert r["X"][-1] < 1e-6


# ---------- Lote alimentado ----------
def test_lote_alimentado_conserva_masa():
    X0, S0, V0, F, Sf = 0.5, 5.0, 1.0, 0.05, 100.0
    r = simular_lote_alimentado(P, X0=X0, S0=S0, V0=V0, F=F, S_alim=Sf, t_final=30)
    lhs = r["V"] * (r["S"] + r["X"] / P.Yxs)
    rhs = V0 * (S0 + X0 / P.Yxs) + Sf * (r["V"] - V0)
    assert np.allclose(lhs, rhs, rtol=1e-6)


def test_lote_alimentado_acepta_funcion_de_alimentacion():
    r = simular_lote_alimentado(P, 0.5, 5.0, 1.0, lambda t: 0.01 * np.exp(0.1 * t), 100.0, 20)
    assert r["V"][-1] > 1.0