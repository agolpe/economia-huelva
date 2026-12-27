"""Indicador Sintético de la Economía de Huelva (ISEH).

Resume en una cifra mensual los 11 indicadores que mejor representan los sectores con más peso en la
provincia. Está pensado para no depender solo del empleo, a diferencia del ISAH.

1. Cinco sectores, ponderados por su peso en el valor añadido bruto (VAB) de Huelva según la
   Contabilidad Regional del INE (media de los tres últimos años publicados).
2. Cada indicador entra como variación interanual simétrica, 200·(x_t − x_{t−12})/(x_t + x_{t−12}),
   la fórmula del Conference Board. Está acotada, así que los meses a cero de 2020 (hoteles cerrados)
   no la hacen explotar, y al ser interanual elimina la estacionalidad.
3. Cada variación se estandariza (media 0, desviación 1). Dentro de un sector pesan lo mismo; si a un
   indicador le falta el último mes, su peso se reparte entre los demás de su sector.
4. La suma ponderada se traduce a crecimiento del PIB real con una regresión anual contra la
   Contabilidad Provincial del IECA, y se publica como media móvil de 3 meses.
"""
import numpy as np
import pandas as pd

DESDE = "2010-01"
VENTANA_PESOS = 3  # años de VAB que se promedian para los pesos

# sector -> (nombre, series de VAB, {serie: (nombre, signo)})
SECTORES = {
    "campo": ("Campo y pesca", ["vab_agricultura_huelva"], {
        "afiliados_agro": ("Afiliados agrarios", 1),
        "gasoleo_agricola_huelva": ("Gasóleo agrícola y pesquero", 1)}),
    "industria": ("Industria, energía y puerto", ["vab_industria_huelva"], {
        "puerto_mercancias_huelva": ("Mercancías en el Puerto de Huelva", 1),
        "exportaciones_reales": ("Exportaciones (a precios constantes)", 1)}),
    "construccion": ("Construcción y vivienda", ["vab_construccion_huelva"], {
        "compraventa_viviendas_huelva": ("Compraventa de viviendas", 1),
        "paro_construccion_huelva": ("Paro en la construcción (inverso)", -1)}),
    "comercio": ("Comercio, transporte y turismo", ["vab_comercio_turismo_huelva"], {
        "pernoctaciones_huelva": ("Pernoctaciones hoteleras", 1),
        "carburante_automocion": ("Carburante de automoción", 1)}),
    "servicios": ("Resto de servicios", ["vab_servicios_empresas_huelva", "vab_servicios_publicos_huelva"], {
        "afiliados_no_agro": ("Afiliados no agrarios", 1),
        "paro_servicios_huelva": ("Paro en los servicios (inverso)", -1),
        "colocaciones_huelva": ("Contratos registrados", 1)}),
}


def preparar(m: pd.DataFrame) -> pd.DataFrame:
    """Añade al panel mensual las series que se construyen combinando otras."""
    m = m.copy()
    m["afiliados_agro"] = m["afiliados_agrario_huelva"] + m["afiliados_autonomos_agrario_huelva"]
    m["afiliados_no_agro"] = m["afiliados_total_ieca_huelva"] - m["afiliados_agro"]
    m["carburante_automocion"] = m["gasoleo_automocion_huelva"] + m["gasolina_huelva"]
    m["exportaciones_reales"] = m["exportaciones_huelva"] / m["precios_exportacion_espana"] * 100
    # diciembre de 2020 no está en los ficheros del SEPE: se interpola, como en el resto del proyecto
    paro = ["paro_construccion_huelva", "paro_servicios_huelva"]
    m[paro] = m[paro].interpolate(limit=1, limit_area="inside")
    return m


def variacion_simetrica(s: pd.Series) -> pd.Series:
    previo = s.shift(12)
    return 200 * (s - previo) / (s + previo)


def pesos_vab(a: pd.DataFrame) -> pd.Series:
    vab = pd.DataFrame({k: a[series].sum(axis=1, min_count=len(series))
                        for k, (_, series, _) in SECTORES.items()}).dropna()
    cuota = vab.div(vab.sum(axis=1), axis=0)
    return cuota.iloc[-VENTANA_PESOS:].mean()


def _anual(s: pd.Series) -> pd.Series:
    """Media anual, solo de años completos."""
    s = s.dropna()
    g = s.groupby(s.index.year)
    return g.mean()[g.count() == 12]


def _ajuste(x: pd.Series, y: pd.Series) -> dict:
    """Regresión anual y = a + b·x, con su error dejando un año fuera cada vez."""
    d = pd.concat([x, y], axis=1, keys=["x", "y"]).dropna()
    X = np.column_stack([np.ones(len(d)), d["x"]])
    a, b = np.linalg.lstsq(X, d["y"], rcond=None)[0]
    palanca = np.einsum("ij,jk,ik->i", X, np.linalg.inv(X.T @ X), X)
    loo = (d["y"] - X @ [a, b]) / (1 - palanca)
    normal = ~d.index.isin([2020, 2021])
    return {"a": float(a), "b": float(b), "n": len(d), "anios": [int(d.index[0]), int(d.index[-1])],
            "corr": float(d.corr().iloc[0, 1]), "corr_sin_covid": float(d[normal].corr().iloc[0, 1]),
            "rmse": float(np.sqrt((loo ** 2).mean())),
            "rmse_sin_covid": float(np.sqrt((loo[normal] ** 2).mean()))}


def calcular(m: pd.DataFrame, a: pd.DataFrame) -> dict:
    """Devuelve el indicador, la aportación de cada sector y su validación contra el PIB real."""
    m = preparar(m)
    w = pesos_vab(a)
    var, por_sector = {}, {}
    for k, (_, _, inds) in SECTORES.items():
        z = {}
        for serie, (_, signo) in inds.items():
            var[serie] = variacion_simetrica(m[serie]).loc[DESDE:]
            z[serie] = signo * (var[serie] - var[serie].mean()) / var[serie].std()
        por_sector[k] = pd.DataFrame(z).mean(axis=1) * w[k]
    por_sector = pd.DataFrame(por_sector).dropna()  # exige al menos un dato por sector
    bruto = por_sector.sum(axis=1)

    pib = (a["pib_real_huelva"].dropna().pct_change() * 100).dropna()
    pib.index = pib.index.year
    ajuste = _ajuste(_anual(bruto), pib)
    solo_empleo = _ajuste(_anual(variacion_simetrica(m["afiliados_total_ieca_huelva"]).loc[DESDE:]), pib)

    iseh = (ajuste["a"] + ajuste["b"] * bruto).rolling(3).mean().dropna().rename("ISEH")
    aport = (ajuste["b"] * por_sector).rolling(3).mean().dropna()

    componentes = []
    for k, (nombre, _, inds) in SECTORES.items():
        for serie, (etiqueta, _) in inds.items():
            s = m[serie].dropna()
            ult = s.iloc[-3:].sum() / s.shift(12).iloc[-3:].sum() * 100 - 100
            componentes.append({"sector": k, "nombre": etiqueta, "peso": float(w[k] / len(inds)),
                                "fecha": f"{s.index[-1]:%Y-%m}", "var_3m": float(ult)})
    ultimo = iseh.index[-1]
    return {"iseh": iseh, "aportaciones": aport, "pesos": w, "pib_real": pib,
            "media": ajuste["a"], "ajuste": ajuste, "ajuste_empleo": solo_empleo,
            "componentes": componentes,
            "disponibles": sum(c["fecha"] >= f"{ultimo:%Y-%m}" for c in componentes)}
