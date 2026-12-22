import numpy as np
import pytest

from core.cinetica import ParametrosMonod, simular_lote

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