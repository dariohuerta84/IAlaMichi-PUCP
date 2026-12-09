<div align="center">

<img src="docs/assets/hero_cordillera_3d.svg" alt="KallpaCOER 3D — Downscaling Climático 3 km en la Cordillera Blanca · Equipo IAlaMichi" width="100%" />

<br/><br/>

![Python 3.12](https://img.shields.io/badge/Python-3.12-09090B?style=for-the-badge&logo=python&logoColor=white)
![PyTorch FiLM](https://img.shields.io/badge/AndesResUNetFiLM-4.15_MB-1D4ED8?style=for-the-badge&logo=pytorch&logoColor=white)
![Three.js 3D](https://img.shields.io/badge/Three.js-12_Capítulos_3D-E2BE63?style=for-the-badge&logo=threedotjs&logoColor=09090B)
![Downscaling](https://img.shields.io/badge/Resolución-27_km_→_3_km-109E6D?style=for-the-badge)
![Hackathon PUCP](https://img.shields.io/badge/Hackathon_IA_PUCP-2026-D63B42?style=for-the-badge)

<br/>

[Escaparate 3D](#2-escaparate-3d-en-movimiento) · [Contraste 27 km vs 3 km](#3-contraste-27-km-vs-3-km--episodio-2425-jun-2024) · [Arquitectura](#4-arquitectura-animada) · [Portada y Laboratorio](#5-portada-de-12-capítulos-y-laboratorio-3d) · [Ejecutar en Local](#6-ejecutar-en-local)

</div>

---

## 1. Proyecto y Equipo IAlaMichi

Una sola celda del pronóstico global **GFS (~27 km)** puede mezclar un valle templado y varias cumbres nevadas de más de 5,000 m. **KallpaCOER 3D** combina el pronóstico global con la topografía real SRTM de la **Cordillera Blanca (Áncash)** mediante la red `AndesResUNetFiLM` para reconstruir humedad, temperatura y viento a **3 km** en menos de `0.2 s`, distinguiendo focos reales de incendio por la tarde (**IFIA**) y heladas efectivas de madrugada (**IHA**) sin falsas alarmas en valles poblados.

| Integrante | Rol | Equipo |
| :--- | :--- | :--- |
| **Matias Dario Huerta Cruz** | Líder del equipo | IAlaMichi · Hackathon IA PUCP 2026 |
| **Verennise Mary Quispitongo León** | Integrante | IAlaMichi · Hackathon IA PUCP 2026 |
| **Paola Andrea Centeno Bazan** | Integrante | IAlaMichi · Hackathon IA PUCP 2026 |
| **César Alejandro Aarón Apcho Meneses** | Integrante | IAlaMichi · Hackathon IA PUCP 2026 |

---

## 2. Escaparate 3D en Movimiento

<p align="center">
  <img src="docs/assets/cordillera_3d_turntable.gif" alt="Órbita 3D real de la Cordillera Blanca alternando entre biomas naturales, bloques GFS 27 km, riesgo de incendio IFIA con vectores de viento y helada nocturna IHA" width="100%" />
</p>

### Grabación de la aplicación interactiva local

<p align="center">
  <a href="docs/media/panel-y-simulador.mp4">
    <img src="docs/media/recorrido.gif" alt="Grabación de la aplicación local: recorrido sobre la Cordillera Blanca, comparación de viento y simulación de Yungay" width="100%" />
  </a>
</p>

| [Ver el recorrido 3D · 23 s](docs/media/del-gfs-al-relieve.mp4) | [Ver el simulador · 15 s](docs/media/panel-y-simulador.mp4) |
| :--- | :--- |
| Recorre la Cordillera Blanca en 3D, gira el relieve SRTM y observa el cambio del viento entre **Local (3 km)**, **Global (27 km)** y **Brecha Δ**. | Salta entre picos de helada e incendio del 24–25 de junio de 2024 y ejecuta el simulador **+6 h** sobre Yungay y Llanganuco. |

---

## 3. Contraste 27 km vs 3 km — Episodio 24–25 Jun 2024

<p align="center">
  <img src="docs/assets/gfs_vs_3km_compare.gif" alt="Comparativa 3D animada hora por hora entre GFS Global 27 km y KallpaCOER 3 km en el episodio 24–25 de junio de 2024" width="100%" />
</p>

| Dimensión evaluada (24–25 Jun 2024) | GFS Global (~27 km) | KallpaCOER Local (3 km) | Impacto operativo |
| :--- | :---: | :---: | :--- |
| **Simulación de incendio +6 h en Yungay (16:00 PET)** | `165 ha` | **`3,374 ha`** | Proyección realista bajo ráfagas canalizadas ladera arriba |
| **Ráfagas críticas (`≥ 8 m/s`)** | Omitidas (`100%`) | **Visibles quebrada por quebrada** | Identifica corredores de aceleración en Llanganuco y Callejón |
| **Focos de incendio vespertinos (IFIA)** | `99.4%` omitidos | **Detección continua 70 × 35** | Prioriza 18 distritos y quebradas hacia 9 bases COER / SERNANP |
| **Falsas alarmas de helada en valles (Chacas / Chavín)** | `5,685 px-h` falsas | **Descartadas por relieve real** | Elimina fatiga de alerta donde la mínima real supera `+2.2 °C` |

> **Nota sobre la simulación:** Las áreas proyectadas (`3,374 ha` vs `165 ha` a seis horas) corresponden a escenarios hipotéticos de propagación Rothermel alimentados por el viento, la humedad y la pendiente de cada resolución.

---

## 4. Arquitectura Animada

<p align="center">
  <img src="docs/assets/downscaling_pipeline_animated.svg" alt="Flujo animado de arquitectura KallpaCOER 3D: GFS 17x13 -> AndesResUNetFiLM + DEM + 00Z Gate -> WRF 3 km -> IFIA, IHA y Despacho COER" width="100%" />
</p>

1. **Entrada global (`17 × 13`).** Ingesta automática de humedad relativa, temperatura 2 m y viento `(U, V)` 10 m desde Open-Meteo GFS o desde el archivo histórico local sin claves API.
2. **Downscaling neuronal (`AndesResUNetFiLM`).** Combina el pronóstico grueso con la elevación SRTM, gradientes de pendiente `∇DEM`, fase horaria UTC (FiLM) y una compuerta residual dedicada al reinicio WRF de las `00:00 UTC`.
3. **Motor físico y despacho (`70 × 35`).** Calcula peligro de incendio (**IFIA**), helada negra vs. escarcha (**IHA**), frentes de fuego a `+1/+3/+6 h`, asistente local y exportaciones `.TXT`, `.CSV` y `.GEOJSON`.

---

## 5. Portada de 12 Capítulos y Laboratorio 3D

- **Portada cinematográfica (`/`):** Recorrido continuo en **12 capítulos** con ciclo atmosférico extendido (*alba → mañana → pizarra → medianoche → pre-alba → tarde seca → mediodía → sol alto → crepúsculo → ocaso → hora azul → amanecer*), biomas 3D por ubicación (bosques de queñual y pajonal `< 3,980 m` frente a nieve y lagunas glaciares `> 4,200 m`), extensión topográfica regional alrededor del dominio `70×35`, vuelo libre `[E]` y sintetizador ambiental andino `[M]`.
- **Laboratorio operativo (`/app`):** Inicia en **Modo Claro** con conmutador instantáneo a **Modo Oscuro** sincronizado con la escena WebGL Three.js y las gráficas SVG. Organizado en 4 secciones enfocadas: **Sectores** (búsqueda y 18 lugares), **Simulador** (`+1/+3/+6 h` en 3D), **Contraste** (`Local` vs `Global`) y **Asistente** (consulta COER + descargas `.TXT / .CSV / .GEOJSON`).

---

## 6. Ejecutar en Local

Descarga los archivos del reto en `data/` (`static.npz` es requerido para el relieve; `train.npz` respalda el caso histórico y el modo en vivo consulta Open-Meteo). [Guía de datos](data/README.md) · [Competencia en Kaggle](https://www.kaggle.com/competitions/hackathon-ia-pucp-2026)

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python app/run.py
```

Abre [la portada 3D](http://127.0.0.1:8000/) o [el laboratorio operativo](http://127.0.0.1:8000/app). Para verificar la suite automatizada o regenerar los activos 3D del repositorio:

```bash
python -m pytest -v tests/test_app.py
python docs/generate_readme_assets.py
```

### Mapa del repositorio y experimentos

| Componente | Ubicación |
| :--- | :--- |
| Modelo activo y código de inferencia | [`models/modelo.pt`](models/modelo.pt) · [`app/model_adapter.py`](app/model_adapter.py) |
| Motor físico IFIA / IHA y simulador Rothermel 3D | [`app/physics_engine.py`](app/physics_engine.py) |
| Servidor FastAPI, portada 12 capítulos y laboratorio | [`app/server.py`](app/server.py) · [`app/static/`](app/static/) |
| Generador reproducible de animaciones 3D y SVG | [`docs/generate_readme_assets.py`](docs/generate_readme_assets.py) · [`docs/assets/`](docs/assets/) |
| Entrenamiento base y experimentos de competencia | [`train/train_visual_baseline.py`](train/train_visual_baseline.py) · [`train/kallpacoer_v3/`](train/kallpacoer_v3/) · [`entrega_mejora_20261208/`](entrega_mejora_20261208/README.md) |
| Reporte técnico del producto | [`REPORTE_PRODUCTO.md`](REPORTE_PRODUCTO.md) |

---

**Referencia científica.** Carhuancho et al. (2025), *Generating high-resolution climate data in the Andes using artificial intelligence: A lightweight alternative to the WRF model*. [DOI: 10.1016/j.aiig.2025.100143](https://doi.org/10.1016/j.aiig.2025.100143)
