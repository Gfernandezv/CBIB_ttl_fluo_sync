# fluo_ttl 2.0

Respuesta de fluorescencia (Fluo-4) de TRPM3 sincronizada con temperatura. Cada fotograma de imagen se asigna a su pulso TTL en el registro `.abf`, de donde se toma la temperatura. Se calcula un ΔF/F₀ corregido por la deriva común de cada registro y se compara el efecto a temperatura alta entre genotipos. Una corrida deja tablas, figuras y un `provenance.json` que permite repetirla y comprobar que da lo mismo.

> La v1 (notebooks 01–04 y scripts) está en `legacy/`. Sigue funcionando pero normaliza distinto (ver «Qué cambió»).

## Instalación

```bash
conda env create -f environment.yml && conda activate ttl_imagej   # o: pip install -e ".[imagenes]"
```

El entorno solo instala lo que declara `pyproject.toml` (numpy, pandas, scipy, matplotlib, pyabf, pyyaml; con el extra `imagenes`, tifffile y roifile) más `ipykernel` para los notebooks. Ejecutar desde la raiz del repo. En un contenedor o en Kaggle basta la misma linea de `pip install`.

```bash
fluo-ttl --help
```

## Organización de los datos

La carpeta de primer nivel es el **genotipo** (`Wt` es la referencia). Dentro, cada registro tiene su carpeta con tres cosas:

```text
<datos>/
├── Wt/Nov06/Nov062026_2/
│   ├── 26n06000.abf                              # canal 0 = temperatura, canal 1 = TTL
│   ├── rois_ij/Nov062026_2_Stack_ROI_Results.csv   # medición de macros/03_medicion.ijm (también vale *_ROI_ROI_Results.csv)
│   └── limpieza_ij/Nov062026_2_Stack_drift_shifts_ij.csv   # marca los frames de transición
├── 1236/…   1250/…   1257/…   1227/…   1243/…   1265/…
```

Los genotipos reconocidos y los demás parámetros están en `fluo_ttl/default.yaml`.

## Uso

```bash
fluo-ttl scan  <datos> -o resultados            # lista registros, umbral TTL, pulsos vs frames y exclusiones
fluo-ttl run   <datos> -o resultados            # análisis completo
fluo-ttl run   <datos> -o resultados -c mi_experimento.yaml   # parámetros propios (solo hace falta lo que cambia)
fluo-ttl reproduce <datos> -o resultados        # verifica hashes de entrada, reejecuta y compara tablas
```

`mi_experimento.yaml` (ver `configs/ejemplo_experimento.yaml`) se fusiona sobre `fluo_ttl/default.yaml`; por ejemplo:

```yaml
referencia: Wt
ttl: {umbral_fijo: {Wt: 0.1}}
normalizacion: {frames_f0: 30}
```

### Salidas (`resultados/`)

| Archivo | Contenido |
|---|---|
| `registros.csv` | un renglón por registro: frames, pulsos, umbral TTL, incluido y motivo de exclusión |
| `por_registro.csv`, `por_roi.csv` | deriva común, D por ROI, ruido basal, pendiente previa al calentamiento |
| `tabla_genotipos.csv` | ROIs, mediana de D y % por encima de P99 / por debajo de P1 de la referencia |
| `disparado.csv` | promedio disparado por los ascensos de temperatura (A y p frente a un nulo aleatorio) |
| `forma_subida.csv` | subida previa al calor: recta vs exponencial saturante |
| `figuras/` | pseudocolor agrupado y por muestra, comparación entre genotipos, forma de la subida |
| `provenance.json`, `config_usada.yaml` | commit, versiones, parámetros y SHA-256 de cada archivo de entrada |

## Método

1. **Sincronía.** Fotograma *k* = pulso TTL *k*; su temperatura es la media del canal 0 durante el pulso. El umbral TTL se busca automáticamente (o se fija por genotipo). Un registro se excluye si |pulsos − frames| > 1; la exclusión queda registrada con su motivo.
2. **Calidad.** Se descartan los frames de transición (tabla de deriva de ImageJ) y los atípicos globales (mediana de ROIs frente a mediana móvil de 11 frames, > 6σ).
3. **ΔF/F₀ corregido.** F₀ = media de los primeros 20 frames de cada ROI. La deriva común c(t) es la mediana entre ROIs de F/F₀ en frames basales (T ≤ T₀ + 2 °C), suavizada e interpolada a través del calentamiento. ΔF/F₀ = (F / (F₀·c(t)) − 1)·100; positivo (naranja) = aumento.
4. **Efecto a temperatura alta.** D = mediana de ΔF/F₀ corregido a T ≥ 36 °C por ROI. Los umbrales de «respuesta» son P1 y P99 de D en la referencia (Wt).
5. **Controles.** Promedio disparado por ascensos de temperatura con 1000 inicios aleatorios como nulo (semilla fija); forma de la subida previa al calor.

## Qué cambió respecto a la v1

La v1 calculaba F₀ como la intensidad promediada a la temperatura objetivo ±1 °C sobre **toda** la grabación, de modo que mezclaba frames tempranos y tardíos y la deriva (blanqueo o aumento lento) aparecía como respuesta. La v2 fija F₀ en el inicio y resta la deriva común. Las clases de la v1 no son comparables con las de la v2.

## Limitaciones conocidas

- Siempre hay un pulso TTL extra respecto de los frames (se tolera 1); no está resuelto si es el primero o el último.
- Los registros cuyos pulsos y frames no coinciden se excluyen (p. ej. Wt 13 y varios de 1265); el emparejamiento imagen–abf de 1265 debe revisarse.
- Ningún genotipo muestra aumento de fluorescencia sincronizado con el calor; varias grabaciones de mutantes suben antes de calentar, por lo que D de esos ROIs sigue su pendiente previa. Hace falta un periodo previo más largo a temperatura constante y un control positivo.

## Repositorio

`fluo_ttl/` paquete · `configs/` ejemplo de config de experimento · `macros/` Fiji (limpieza → ROIs → medición) · `notebooks/05_resultados_v2.ipynb` resultados · `notebooks/06_imagenes_v2.ipynb` mapas de ROIs y vistas por temperatura · `legacy/` v1.

Scripts de figuras (requieren `pip install -e ".[imagenes]"` y los resultados de `fluo-ttl run`; cada uno documenta su uso en la cabecera):
`fluo_ttl/figura_medicion.py` (ROI con D > 0, recortes y curvas por temperatura) · `fluo_ttl/imagen_rois.py` (contornos de ROI sobre la imagen media a distintas temperaturas) · `fluo_ttl/figura_pseudocolor_dpos.py` (pseudocolor agrupado con la curva de los ROI con D > 0).

## Figura final (suplementario)

`fluo_ttl/figura_final.py` genera la figura del suplementario: rampa de temperatura (esquema), campos pseudocolor basal y a ~40 °C, y las curvas ΔF/F₀ por genotipo (una fila por genotipo, eje X normalizado: 0 = inicio del calentamiento, 1 = primer frame a 40 °C o al máximo del registro). Escribe PNG, SVG (texto editable en Inkscape) y PDF.

```bash
pip install -e ".[imagenes]"
fluo-ttl run <datos> -o resultados -c mi_experimento.yaml          # genera resultados/registros.csv
python -m fluo_ttl.figura_final <datos> resultados -c mi_experimento.yaml \
    --campos figuras/campos_representativos_norm_v13.png \
    --excluir 1257/Nov252026_4 1257/Nov132026_8 -o figura_final.png
```

Parámetros por defecto (los de la figura publicada): línea base estable en los últimos 90 frames previos al calentamiento (|deriva lineal| ≤ 1 %, SD residual ≤ 0,8 %), subida > 0,93 (P95 de Wt) entre los últimos 30 frames previos y T ≥ 38 °C, media móvil de 10 frames (5 s a 0,5 s por frame) y regla relajada para 1243 (deriva ≤ 3 %, SD ≤ 1 %, subida > 0,4). Se pueden cambiar con `--deriva`, `--sd`, `--umbral`, `--suavizado` y `--relajado`. `nt` se muestra sin criterio de respuesta (solo el registro `nt/Nov242026_3`, 72 ROI al azar con semilla 7).

Notas:
- La selección de ROI exige la respuesta que se quiere ilustrar, por lo que es circular por construcción: muestra que los mutantes responden a la temperatura, no compara amplitudes entre genotipos.
- Los campos pseudocolor se recortan de `figuras/campos_representativos_norm_v13.png` (F de Fluo-4 por registro, escalada a los percentiles 1–99,7 de su frame a ~20 °C). Las coordenadas de recorte están fijas en `RB` y `CB` dentro del script; si se regenera esa imagen con otro formato, hay que actualizarlas.
- Las dos exclusiones de 1257 (`Nov252026_4`: saltos coincidentes con los escalones de temperatura; `Nov132026_8`: artefacto común en los frames previos al calentamiento) se pasan con `--excluir`.
- La rampa dibujada en la primera fila es un esquema (T = 22,5 °C antes del inicio; 22,5 + 17,5·(1 − e^(−x/0,2032)) después), no un registro.

## Datos

Los datos mínimos para reproducir la figura (62 registros: `.abf`, `*_ROI_Results.csv`, `*_drift_shifts_ij.csv` y `registros_figura_final.csv`; sin los stacks de imagen) están en Zenodo: https://doi.org/10.5281/zenodo.24835733

```bash
# descargar y descomprimir el zip del registro de Zenodo, luego:
mkdir resultados && cp <datos>/registros_figura_final.csv resultados/registros.csv
python -m fluo_ttl.figura_final <datos> resultados -c mi_experimento.yaml \
    --campos figuras/campos_representativos_norm_v13.png \
    --excluir 1257/Nov252026_4 1257/Nov132026_8 -o figura_final.png
```

Para hacerlo sin instalar nada en tu equipo, abre `notebooks/Colab_reproducir_figura.ipynb` en Google Colab ([abrir](https://colab.research.google.com/github/Gfernandezv/CBIB_ttl_fluo_sync/blob/v2.0.0/notebooks/Colab_reproducir_figura.ipynb)): instala el código desde GitHub (etiqueta `v2.0.0`), descarga los datos de Zenodo, verifica los SHA-256 y regenera la figura comprobando los conteos de ROI.

`mi_experimento.yaml` (en la raíz de este repositorio) lista los genotipos y los dos registros incluidos a mano (`1236/Nov062026_16`, `1265/Nov05/Nov052026_14`). `fluo-ttl scan` puede elegir registros distintos a los de la figura porque sus umbrales TTL por defecto no sirven para todas las fechas; por eso la figura usa `registros_figura_final.csv` tal cual.

## Licencia

MIT (ver `LICENSE`).
