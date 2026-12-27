# Observatorio económico de Huelva

Seguimiento abierto y automatizado de la economía de la provincia de Huelva: mercado laboral,
actividad, inflación, previsiones y probabilidad de recesión, comparando con Andalucía y España.

Todo se ejecuta solo en GitHub Actions y se publica gratis en GitHub Pages.

## Qué hace

| Fase | Script | Qué hace |
|---|---|---|
| 1. Datos | `src/etl/run_etl.py` | Descarga 48 series de INE (EPA, IPC, vivienda, PIB y VAB por sectores), Seguridad Social (afiliados), SEPE (paro registrado) e IECA (puerto, exportaciones, turismo, carburantes, contratos y PIB real). Guarda `data/processed/series.csv`. |
| 2. Modelos | `src/models/analisis.py` | Desestacionaliza (STL), construye el Indicador Sintético de la Economía de Huelva (ISEH, en `src/models/sintetico.py`) y el indicador laboral ISAH (factor dinámico), estima la probabilidad de recesión (Markov-switching) y prevé afiliación y paro a 12 meses (SARIMA + gradient boosting). Guarda `data/processed/resultados.json`. |
| 3. Web | `src/web/build.py` | Inserta los resultados en `src/web/plantilla.html` y genera `web/index.html`. |
| 4. X (Twitter) | pendiente | Publicará un resumen con gráfico cada vez que haya datos nuevos. |

## Ejecutarlo en tu ordenador

Necesitas Python 3.11 o posterior.

```bash
pip install -r requirements.txt
python -m src.etl.run_etl        # 1-2 minutos
python -m src.models.analisis    # ~30 segundos
python -m src.web.build
# abre web/index.html en el navegador
```

Si prefieres R para explorar los datos, `data/processed/series.csv` está en formato largo
(`fecha, serie, valor, frecuencia, fuente, codigo`):

```r
library(tidyverse)
d <- read_csv("data/processed/series.csv")
d |> filter(serie == "afiliados_huelva") |> ggplot(aes(fecha, valor)) + geom_line()
```

## Publicarlo en GitHub (una sola vez)

1. Crea el repositorio `economia-huelva` en GitHub y sube esta carpeta.
2. En el repositorio: **Settings → Pages → Build and deployment → Source: GitHub Actions**.
3. En **Actions**, abre "Actualizar observatorio" y pulsa **Run workflow**.
4. La web quedará en `https://<tu-usuario>.github.io/economia-huelva/`.

A partir de ahí se actualiza sola de lunes a viernes y solo republica cuando hay datos nuevos.

## Añadir una serie del INE

Busca su código (por ejemplo en la tabla de la operación en ine.es, o con
`https://servicios.ine.es/wstempus/js/ES/DATOS_TABLA/<id_tabla>?nult=1`) y añade una línea
al diccionario `SERIES` de `src/etl/ine.py`.

## Indicador sintético (ISEH)

Once indicadores mensuales en cinco sectores, ponderados por el peso de cada sector en el valor añadido
de Huelva y calibrados contra el PIB real provincial del IECA. Para cambiar los indicadores, edita el
diccionario `SECTORES` de `src/models/sintetico.py`; los pesos se recalculan solos con los datos del INE.

## Fuentes

- INE, API JSON: https://servicios.ine.es/wstempus/js/ES/
- Seguridad Social, PX-Web (afiliados medios por provincia): https://w6.seg-social.es/PXWeb
- IECA, Boletín de Coyuntura Provincial (Puertos del Estado, Datacomex, CORES, SEPE): https://www.juntadeandalucia.es/institutodeestadisticaycartografia/boletincoyuntura/boletin.htm?p=21
- SEPE, datos abiertos de paro registrado por municipio: https://sede.sepe.gob.es

## Limitaciones conocidas

- La EPA provincial tiene error de muestreo elevado.
- El PIB provincial es anual y llega con unos dos años de retraso.
- En los ficheros del SEPE, municipios con menos de 5 parados aparecen como "<5" (se cuentan como 2),
  y diciembre de 2020 no está publicado (se interpola).
