"""Descarga de series del INE a través de su API JSON (servicios.ine.es/wstempus).

Cada serie del INE tiene un código (p. ej. 'EPA459128'). Se pueden buscar en
https://www.ine.es/dyngs/DataLab/ o con la API: /TABLAS_OPERACION/{op} y /DATOS_TABLA/{tabla}.
"""
import time
import pandas as pd
import requests

BASE = "https://servicios.ine.es/wstempus/js/ES"

# Series que descarga el observatorio: clave interna -> (código INE, frecuencia, descripción)
SERIES = {
    # EPA: tasa de paro (%), trimestral
    "epa_tasa_paro_huelva": ("EPA459128", "Q", "Tasa de paro EPA, Huelva (%)"),
    "epa_tasa_paro_andalucia": ("EPA452440", "Q", "Tasa de paro EPA, Andalucía (%)"),
    "epa_tasa_paro_espana": ("EPA453100", "Q", "Tasa de paro EPA, España (%)"),
    "epa_tasa_actividad_huelva": ("EPA459580", "Q", "Tasa de actividad EPA, Huelva (%)"),
    "epa_tasa_empleo_huelva": ("EPA459469", "Q", "Tasa de empleo EPA, Huelva (%)"),
    # EPA: ocupados por sector en Huelva (miles), trimestral
    "epa_ocupados_huelva": ("EPA460822", "Q", "Ocupados EPA, Huelva (miles)"),
    "epa_ocupados_agricultura_huelva": ("EPA460823", "Q", "Ocupados agricultura, Huelva (miles)"),
    "epa_ocupados_industria_huelva": ("EPA460824", "Q", "Ocupados industria, Huelva (miles)"),
    "epa_ocupados_construccion_huelva": ("EPA460825", "Q", "Ocupados construcción, Huelva (miles)"),
    "epa_ocupados_servicios_huelva": ("EPA460826", "Q", "Ocupados servicios, Huelva (miles)"),
    # IPC: índice general, mensual
    "ipc_huelva": ("IPC306864", "M", "IPC general, Huelva (índice)"),
    "ipc_andalucia": ("IPC293660", "M", "IPC general, Andalucía (índice)"),
    "ipc_espana": ("IPC290751", "M", "IPC general, España (índice)"),
    # Hipotecas sobre viviendas (número), mensual
    "hipotecas_viviendas_huelva": ("HPT34594", "M", "Hipotecas sobre viviendas, Huelva (nº)"),
    "hipotecas_viviendas_espana": ("HPT34618", "M", "Hipotecas sobre viviendas, España (nº)"),
    # Contabilidad Regional: PIB a precios corrientes (miles de €), anual
    "pib_huelva": ("CRE47162", "A", "PIB precios corrientes, Huelva (miles €)"),
    "pib_andalucia": ("CRE47185", "A", "PIB precios corrientes, Andalucía (miles €)"),
    "pib_espana": ("CRE47122", "A", "PIB precios corrientes, España (miles €)"),
    # Valor añadido bruto de Huelva por sectores (miles de €), anual: pesos del indicador sintético
    "vab_agricultura_huelva": ("CRE52424", "A", "VAB agricultura y pesca, Huelva (miles €)"),
    "vab_industria_huelva": ("CRE52423", "A", "VAB industria y energía, Huelva (miles €)"),
    "vab_construccion_huelva": ("CRE52421", "A", "VAB construcción, Huelva (miles €)"),
    "vab_comercio_turismo_huelva": ("CRE52420", "A", "VAB comercio, transporte, hostelería e información, Huelva (miles €)"),
    "vab_servicios_empresas_huelva": ("CRE52419", "A", "VAB finanzas, inmobiliarias y servicios a empresas, Huelva (miles €)"),
    "vab_servicios_publicos_huelva": ("CRE52418", "A", "VAB administración, educación, sanidad y otros, Huelva (miles €)"),
    # Vivienda y precios de exportación (para deflactar las exportaciones), mensual
    "compraventa_viviendas_huelva": ("ETDP1706", "M", "Compraventa de viviendas, Huelva (nº)"),
    "precios_exportacion_espana": ("IPR30874", "M", "Índice de precios de exportación industrial, España"),
}

_Q = {19: 1, 20: 2, 21: 3, 22: 4}


def _fecha(anyo: int, periodo: int, freq: str) -> pd.Timestamp:
    if freq == "M":
        return pd.Timestamp(anyo, periodo, 1)
    if freq == "Q":
        return pd.Timestamp(anyo, 3 * _Q[periodo] - 2, 1)
    return pd.Timestamp(anyo, 1, 1)


def serie(codigo: str, freq: str, desde: str = "20000101") -> pd.Series:
    """Devuelve una serie del INE como pandas.Series indexada por fecha (inicio del periodo)."""
    url = f"{BASE}/DATOS_SERIE/{codigo}?date={desde}:20991231"
    for intento in range(4):
        try:
            r = requests.get(url, timeout=120)
            r.raise_for_status()
            d = r.json()
            break
        except Exception:
            if intento == 3:
                raise
            time.sleep(5 * (intento + 1))
    puntos = {
        _fecha(p["Anyo"], p["FK_Periodo"], freq): p["Valor"]
        for p in d["Data"]
        if p.get("Valor") is not None and not p.get("Secreto")
    }
    return pd.Series(puntos, name=codigo, dtype="float64").sort_index()


def descargar() -> pd.DataFrame:
    """Descarga todas las series definidas en SERIES y devuelve un DataFrame en formato largo."""
    filas = []
    for clave, (codigo, freq, desc) in SERIES.items():
        s = serie(codigo, freq)
        print(f"  INE {codigo:<11} {clave:<36} {len(s):>4} obs. Último: {s.index.max():%Y-%m}")
        filas.append(pd.DataFrame({"fecha": s.index, "serie": clave, "valor": s.values,
                                   "frecuencia": freq, "fuente": "INE", "codigo": codigo}))
    return pd.concat(filas, ignore_index=True)
