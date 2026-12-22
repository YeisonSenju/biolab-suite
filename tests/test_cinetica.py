import numpy as np
import pytest

from core.cinetica import (
    ParametrosMonod,
    ajustar_michaelis_menten,
    ajustar_monod_lote,
    estado_estacionario_quimiostato,
    simular_lote,
    simular_lote_alimentado,
    simular_quimiostato,
    velocidad_enzimatica,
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


# ---------- Enzimas ----------
def test_mm_mitad_de_vmax_en_km():
    assert velocidad_enzimatica(2.0, Vmax=10, Km=2.0) == pytest.approx(5.0)


def test_inhibicion_competitiva_aumenta_km_aparente():
    Km, I, Ki = 2.0, 3.0, 1.5
    Km_ap = Km * (1 + I / Ki)
    v = velocidad_enzimatica(Km_ap, Vmax=10, Km=Km, I=I, Ki=Ki, tipo="competitiva")
    assert v == pytest.approx(5.0)


def test_inhibicion_no_competitiva_reduce_vmax_aparente():
    I, Ki = 3.0, 1.5
    v = velocidad_enzimatica(1e9, Vmax=10, Km=2.0, I=I, Ki=Ki, tipo="no_competitiva")
    assert v == pytest.approx(10 / (1 + I / Ki), rel=1e-6)


def test_inhibicion_acompetitiva_reduce_vmax_y_km_aparentes():
    Km, I, Ki = 2.0, 3.0, 1.5
    f = 1 + I / Ki
    v_inf = velocidad_enzimatica(1e9, Vmax=10, Km=Km, I=I, Ki=Ki, tipo="acompetitiva")
    assert v_inf == pytest.approx(10 / f, rel=1e-6)
    v_mitad = velocidad_enzimatica(Km / f, Vmax=10, Km=Km, I=I, Ki=Ki, tipo="acompetitiva")
    assert v_mitad == pytest.approx(5 / f, rel=1e-6)


def test_inhibicion_por_sustrato_tiene_un_maximo():
    Km, Ksi = 2.0, 50.0
    S_opt = np.sqrt(Km * Ksi)                      # máximo de Vmax S / (Km + S + S²/Ksi)
    v = lambda S: velocidad_enzimatica(S, Vmax=10, Km=Km, Ki=Ksi, tipo="sustrato")
    assert v(S_opt) > v(0.1 * S_opt)
    assert v(S_opt) > v(10 * S_opt)
    assert v(1e6) < 0.01


def test_ajuste_mm_recupera_parametros():
    rng = np.random.default_rng(1)
    S = np.array([0.2, 0.5, 1, 2, 4, 8, 16, 32])
    v = velocidad_enzimatica(S, 10.0, 3.0) * (1 + rng.normal(0, 0.03, S.size))
    aj = ajustar_michaelis_menten(S, v, ponderar=True)
    for nom, real in (("Vmax", 10.0), ("Km", 3.0)):
        lo, hi = aj["ic95"][nom]
        assert lo <= real <= hi
    assert aj["r2"] > 0.98


def test_ic95_del_ajuste_mm_tiene_cobertura_cercana_al_95_por_ciento():
    """Con error proporcional y ponderar=True, el IC95 debe cubrir el valor real ~95 % de las veces."""
    S = np.array([0.2, 0.5, 1, 2, 4, 8, 16, 32])
    real = {"Vmax": 10.0, "Km": 3.0}
    aciertos = {"Vmax": 0, "Km": 0}
    n = 300
    for semilla in range(n):
        rng = np.random.default_rng(semilla)
        v = velocidad_enzimatica(S, 10.0, 3.0) * (1 + rng.normal(0, 0.03, S.size))
        ic = ajustar_michaelis_menten(S, v, ponderar=True)["ic95"]
        for nom in aciertos:
            aciertos[nom] += ic[nom][0] <= real[nom] <= ic[nom][1]
    for nom, k in aciertos.items():
        assert 0.90 <= k / n <= 0.99, (nom, k / n)


def test_ajuste_mm_exige_al_menos_tres_puntos():
    with pytest.raises(ValueError):
        ajustar_michaelis_menten([1.0, 2.0], [1.0, 2.0])


def test_ajuste_mm_ponderado_rechaza_velocidades_no_positivas():
    with pytest.raises(ValueError):
        ajustar_michaelis_menten([1.0, 2.0, 3.0], [1.0, 0.0, 2.0], ponderar=True)


# ---------- Ajuste de Monod ----------
def _datos_sinteticos(seed, n=25, ruido=0.02, t_final=20):
    rng = np.random.default_rng(seed)
    t = np.linspace(0, t_final, n)
    r = simular_lote(P, X0=0.1, S0=10.0, t_final=t_final, t_eval=t)
    X = r["X"] * (1 + rng.normal(0, ruido, n))
    S = np.clip(r["S"] * (1 + rng.normal(0, ruido, n)), 0, None)
    return t, X, S


def test_ajuste_monod_recupera_parametros_con_X_y_S():
    t, X, S = _datos_sinteticos(seed=42)
    aj = ajustar_monod_lote(t, X, S, X0=0.1, S0=10.0)
    p = aj["parametros"]
    assert p["mu_max"] == pytest.approx(P.mu_max, rel=0.10)
    assert p["Yxs"] == pytest.approx(P.Yxs, rel=0.10)


def test_ajuste_monod_con_pocos_puntos_da_intervalos_amplios():
    t, X, S = _datos_sinteticos(seed=3, n=6)
    aj = ajustar_monod_lote(t, X, None, X0=0.1, S0=10.0)
    lo, hi = aj["ic95"]["Ks"]
    assert (hi / lo) > 3          # Ks queda mal determinado: el IC lo debe reflejar


def test_ajuste_monod_senala_ks_como_mal_determinado():
    t, X, S = _datos_sinteticos(seed=42)
    aj = ajustar_monod_lote(t, X, S, X0=0.1, S0=10.0)
    assert "Ks" in aj["mal_determinados"]
    assert "mu_max" not in aj["mal_determinados"]
    assert not aj["identificable"]



