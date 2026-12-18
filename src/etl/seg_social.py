"""Afiliados medios a la Seguridad Social por provincia (mensual, desde 2012).

Fuente: Ministerio de Inclusión, Seguridad Social y Migraciones, PX-Web
https://w6.seg-social.es/PXWeb  -> 'Afiliados en alta laboral' -> 'Afiliados Medios'
-> '03m. Por sexo, provincia y regimen'.

PX-Web no ofrece API en este servidor, así que el script rellena el formulario
web (todos los regímenes, ambos sexos) igual que lo haría una persona.
"""
import html
import io
import re

import pandas as pd
import requests

URL = ("https://w6.seg-social.es/PXWeb/pxweb/es/Afiliados%20en%20alta%20laboral/"
       "Afiliados%20en%20alta%20laboral__Afiliados%20Medios/"
       "03m.%20Por%20sexo,%20provincia%20y%20regimen.px/")

# Posición en la lista de PX-Web = código INE de provincia (0 = Total Nacional)
ANDALUCIA = {4: "Almería", 11: "Cádiz", 14: "Córdoba", 18: "Granada",
             21: "Huelva", 23: "Jaén", 29: "Málaga", 41: "Sevilla"}
BOTON = "ctl00$ContentPlaceHolderMain$VariableSelector1$VariableSelector1$ButtonViewTable"


def _formulario(texto):
    ocultos = []
    for m in re.finditer(r'<input[^>]*type="hidden"[^>]*>', texto):
        n = re.search(r'name="([^"]+)"', m.group(0))
        v = re.search(r'value="([^"]*)"', m.group(0))
        if n:
            ocultos.append((n.group(1), html.unescape(v.group(1) if v else "")))
    selects = re.findall(r'<select[^>]*name="([^"]+)"[^>]*>(.*?)</select>', texto, re.S)
    return ocultos, selects


def _pedir(periodos):
    s = requests.Session()
    r = s.get(URL, timeout=120)
    r.raise_for_status()
    ocultos, selects = _formulario(r.text)
    listas = [n for n, _ in selects if "ValuesListBox" in n]  # [periodo, provincia, régimen, sexo]
    datos = list(ocultos)
    datos += [(listas[0], str(i)) for i in periodos]
    datos += [(listas[1], str(i)) for i in [0, *ANDALUCIA]]
    datos += [(listas[2], "0"), (listas[3], "0")]
    for n, cuerpo in selects:
        if "ValuesListBox" not in n:
            op = (re.findall(r'<option[^>]*value="([^"]*)"[^>]*selected', cuerpo)
                  or re.findall(r'<option[^>]*value="([^"]*)"', cuerpo)[:1])
            datos.append((n, op[0]))
    datos.append((BOTON, "Continuar"))
    r2 = s.post(URL, data=datos, timeout=180)
    r2.raise_for_status()
    t = pd.read_html(io.StringIO(r2.text), decimal=",", thousands=".")[0]
    t.columns = ["etiqueta", "valor"]
    filas, periodo = [], None
    for etq, val in zip(t["etiqueta"].astype(str), t["valor"]):
        if re.fullmatch(r"\d{6}", etq.strip()):
            periodo = pd.Timestamp(int(etq[:4]), int(etq[4:]), 1)
        else:
            filas.append((periodo, etq.strip(), float(val)))
    return pd.DataFrame(filas, columns=["fecha", "territorio", "valor"])


def descargar() -> pd.DataFrame:
    r = requests.get(URL, timeout=120)
    r.raise_for_status()
    _, selects = _formulario(r.text)
    n_periodos = len(re.findall("<option", selects[0][1]))
    # PX-Web muestra como mucho ~1000 filas: se pide en bloques de 60 meses
    partes = [_pedir(range(i, min(i + 60, n_periodos))) for i in range(0, n_periodos, 60)]
    df = pd.concat(partes, ignore_index=True)
    df["prov"] = df["territorio"].str.extract(r"^(\d+)\.").astype(float)
    esp = df[df["territorio"].str.contains("Nacional")].set_index("fecha")["valor"]
    hue = df[df["prov"] == 21].set_index("fecha")["valor"]
    and_ = df[df["prov"].isin(ANDALUCIA)].groupby("fecha")["valor"].sum()
    out = []
    for clave, s, desc in [("afiliados_huelva", hue, "Huelva"),
                           ("afiliados_andalucia", and_, "Andalucía"),
                           ("afiliados_espana", esp, "España")]:
        s = s.sort_index()
        print(f"  SS  {clave:<36} {len(s):>4} obs. Último: {s.index.max():%Y-%m}")
        out.append(pd.DataFrame({"fecha": s.index, "serie": clave, "valor": s.values,
                                 "frecuencia": "M", "fuente": "Seguridad Social",
                                 "codigo": "PXWeb 03m"}))
    return pd.concat(out, ignore_index=True)
