<div align="center">
  <h1>KallpaCOER 3D</h1>
  <a href="docs/media/kallpa-cinematic.mp4"><img src="docs/media/kallpa-cinematic.gif" width="100%" alt="Secuencia cinematográfica: GFS 27 km, radar, downscaling a 3 km e incendios y heladas"></a>
  <p><sub>Visualización conceptual, no cartografía ni datos meteorológicos observados. <a href="docs/media/andean-hero.svg">Portada SVG anterior</a> · <a href="docs/media/kallpa-cinematic.mp4">Versión MP4</a></sub></p>
  <h3>Inteligencia artificial para comprender el clima de los Andes</h3>
  <p>Centro de mando climático de Áncash · Del pronóstico global al territorio local</p>
  <p>
    <img src="https://img.shields.io/badge/Python-176B87?style=for-the-badge&logo=python&logoColor=white" alt="Python">
    <img src="https://img.shields.io/badge/PyTorch-A95C38?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch">
    <img src="https://img.shields.io/badge/Gemini_API-177D78?style=for-the-badge&logo=googlegemini&logoColor=white" alt="Gemini API opcional">
    <img src="https://img.shields.io/badge/Hackathon_IA_PUCP-2026-176B87?style=for-the-badge" alt="Hackathon IA PUCP 2026">
  </p>
  <p>Equipo IAlaMichi · Hackathon IA PUCP 2026</p>
</div>


<p align="center"><img src="docs/media/andean-separator.svg" width="96%" alt=""></p>

## 01 · El visor en movimiento

[![Recorrido real del dashboard 3D](docs/media/recorrido.gif)](docs/media/panel-y-simulador.mp4)

| [Recorrido 3D · 23 s](docs/media/del-gfs-al-relieve.mp4) | [Simulador · 15 s](docs/media/panel-y-simulador.mp4) |
| --- | --- |
| Gira el relieve y alterna entre **3 km**, **GFS 27 km** y **Brecha Δ**. | Explora los picos del episodio histórico y ejecuta **Simular +6h** para Yungay. |



<p align="center"><img src="docs/media/andean-separator.svg" width="96%" alt=""></p>

## Explora el proyecto

<table>
<tr><td width="50%" align="center"><strong>01 · Contexto territorial</strong><br><a href="#02--el-proyecto">Explorar →</a></td><td width="50%" align="center"><strong>02 · Inteligencia artificial</strong><br><a href="#03--downscaling">Explorar →</a></td></tr>
<tr><td width="50%" align="center"><strong>03 · Centro de mando</strong><br><a href="#05--explora-el-centro-de-mando">Explorar →</a></td><td width="50%" align="center"><strong>04 · Simulación física</strong><br><a href="#07--caso-histórico-yungay">Explorar →</a></td></tr>
<tr><td width="50%" align="center"><strong>05 · Evidencia científica</strong><br><a href="#06--modelo-y-experimentos">Explorar →</a></td><td width="50%" align="center"><strong>06 · Reproducibilidad</strong><br><a href="#ejecutar-en-local">Explorar →</a></td></tr>
</table>


<p align="center"><img src="docs/media/andean-separator.svg" width="96%" alt=""></p>

## 02 · El proyecto

Una celda del pronóstico global puede abarcar un valle y varias cumbres. **KallpaCOER 3D** combina el pronóstico GFS de aproximadamente 27 km con el relieve de la Cordillera Blanca para estimar temperatura, humedad y viento a 3 km mediante inteligencia artificial.

El visor permite recorrer la montaña, alternar entre pronósticos y explorar dónde aparecen condiciones de incendio por la tarde o de helada en la madrugada.

[![Cordillera Blanca](docs/media/cordillera.jpg)](docs/media/del-gfs-al-relieve.mp4)


<p align="center"><img src="docs/media/andean-separator.svg" width="96%" alt=""></p>

## 03 · Downscaling

![Esquema animado de 27 km a 3 km](docs/media/andean-downscaling.svg)

| Entrada | Salida | Resolución lineal nominal |
|:---:|:---:|:---:|
| **27 km** | **3 km** | **9× más fina** |

El modelo estima humedad relativa, temperatura y viento U/V utilizando relieve y hora UTC. Una celda nominal de 27 km equivale en superficie a 81 celdas nominales de 3 km; esto no implica nueve veces más precisión. El gráfico es conceptual, no un mapa de resultados reales.



<p align="center"><img src="docs/media/andean-separator.svg" width="96%" alt=""></p>

## 04 · Arquitectura

![Flujo animado de datos](docs/media/andean-flow.svg)

```mermaid
flowchart TD
    A["GFS · 27 km<br/>17 × 13 celdas"] --> C["AndesResUNetFiLM<br/>Downscaling neuronal"]
    B["Relieve + hora UTC"] --> C
    C --> D["Campos estimados · 3 km<br/>70 × 35 celdas"]
    D --> E["Motor físico"]
    A --> E
    E --> F["Índice de peligro de incendio<br/>Simulación de propagación"]
    E --> G["Índice de peligro de helada"]
    F --> H["Centro de mando 3D"]
    G --> H
    D --> H
    A --> H
    classDef input fill:#183A52,stroke:#79D5C7,color:#fff;
    classDef model fill:#176B87,stroke:#79D5C7,color:#fff;
    classDef output fill:#855033,stroke:#E6B58B,color:#fff;
    class A,B input;
    class C,D,E model;
    class F,G,H output;
```

| Etapa | Descripción |
| :--- | :--- |
| **Entrada** | Cuatro campos GFS: humedad relativa, temperatura y las dos componentes horizontales del viento (U/V). Malla de 17 × 13 celdas. |
| **Estimación local** | `AndesResUNetFiLM` combina pronóstico, relieve y hora UTC para estimar los cuatro campos en 70 × 35 celdas. Cada píxel es una estimación del modelo. |
| **Interpretación** | El motor físico calcula índices de peligro de incendio y helada. El panel compara el modelo, GFS y la diferencia entre ambos. |


<p align="center"><img src="docs/media/andean-separator.svg" width="96%" alt=""></p>

## 05 · Explora el centro de mando

| Módulo | Experiencia |
| --- | --- |
| Portada `/` | Recorre la Cordillera Blanca en ocho capítulos. |
| Centro de mando `/app` | Selecciona el episodio histórico y compara el peligro de incendio de la tarde del 24 con el de helada de la madrugada del 25. Consulta 18 sectores y nueve bases de referencia. |
| Simulador 3D | Activa **Simular Fuego**, elige un punto del relieve y proyecta un frente hipotético a 1, 3 y 6 horas según viento, humedad y terreno. |
| Boletín y exportaciones | Revisa los resultados fuera del visor. |


<p align="center"><img src="docs/media/andean-separator.svg" width="96%" alt=""></p>

## 06 · Modelo y experimentos

El visor carga el baseline neuronal **AndesResUNetFiLM**. El ensamble R2 de la competencia tiene sus propios pesos y scripts; sus resultados no deben atribuirse automáticamente al modelo del visor.

![Skill histórico del ensamble R2](docs/media/andean-skill.svg)

**Checkpoint del visor (AndesResUNetFiLM):** skill local **0.3589** (16–30 junio de 2024), según el [reporte del producto](REPORTE_PRODUCTO.md). RMSE: RH 9.08 %, T 0.95 K, U 1.67 m/s y V 1.60 m/s. Sin puntuación pública verificada para ese checkpoint.

**Ensamble de competencia:** el gráfico compara únicamente configuraciones R2 sobre cada corte. Skill = 1 − promedio de RMSE normalizado, según la entrega técnica.

<details>
<summary><strong>Resultados de validación histórica · Ensamble R2</strong></summary>

| Corte UTC 2024 (cada 3 h) | n | R2 + calibración | R2 + humedad y viento |
| --- | ---: | ---: | ---: |
| 1–15 junio | 120 | 0.469601 | **0.470613** |
| 16–30 junio | 112 | 0.480508 | **0.482236** |

Son valores de skill de validación histórica, no puntuaciones de Kaggle. El CSV anterior obtuvo 0.46125 en Kaggle según la entrega técnica; el nuevo figuraba como no enviado en dicha entrega. El candidato experimental R3 + RH/U/V alcanzó 0.483379 en el corte final, pero faltaban dos familias de pesos para reproducir su exportación idéntica desde la nube.

[Metodología, limitaciones y reproducción](entrega_mejora_20261208/README.md)

</details>

<details>
<summary><strong>Mapa técnico del repositorio</strong></summary>

| Componente | Dónde encontrarlo |
| --- | --- |
| Modelo del visor e inferencia | [Pesos](models/modelo.pt) · [Adaptador](app/model_adapter.py) |
| Índices de peligro y simulador | [Motor físico](app/physics_engine.py) |
| Entrenamiento del modelo del visor | [Script de entrenamiento](train/train_visual_baseline.py) |
| Experimentos y validación | [Experimentos v3](train/kallpacoer_v3/) · [Flujo de Colab](train/colab_autoresearch/) |
| Ensamble R2 con corrección de humedad y viento | [Resultados por corte temporal y reproducción](entrega_mejora_20261208/README.md) |
| Diseño y evaluación del prototipo | [Reporte del producto](REPORTE_PRODUCTO.md) |

</details>


<p align="center"><img src="docs/media/andean-separator.svg" width="96%" alt=""></p>

## 07 · Caso histórico: Yungay

**Áncash, Perú · 24 y 25 de junio de 2024**

<div align="center">
<img src="docs/media/andean-yungay.svg" alt="Comparación de superficies hipotéticas: 3.374 ha y 165 ha" width="100%">
<table>
<tr><th>Campo estimado · 3 km</th><th>Pronóstico GFS · 27 km</th></tr>
<tr><td align="center"><h1>3.374 ha</h1>Superficie proyectada a +6 h</td><td align="center"><h1>165 ha</h1>Superficie proyectada a +6 h</td></tr>
</table>

<p><em>Simulación de Yungay · 24 de junio de 2024, 16:00 (hora peruana)</em></p>
</div>

> [!IMPORTANT]
> Ambas superficies son proyecciones hipotéticas de propagación a seis horas. No representan hectáreas realmente quemadas ni una medición de precisión del modelo.


<p align="center"><img src="docs/media/andean-separator.svg" width="96%" alt=""></p>

## Ejecutar en local

Descarga los archivos del reto en `data/`. El visor necesita `static.npz` para el relieve. El episodio histórico puede usar `train.npz` como respaldo y el modo en vivo consulta Open-Meteo.

[Guía de datos](data/README.md) · [Competencia en Kaggle](https://www.kaggle.com/competitions/hackathon-ia-pucp-2026)

<details>
<summary><strong>01 — Instalación y ejecución (Linux / macOS)</strong></summary>

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python app/run.py
```

</details>

<details>
<summary><strong>02 — Instalación y ejecución (Windows PowerShell)</strong></summary>

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app/run.py
```

</details>

| Interfaz | Acceso |
| --- | --- |
| Portada | [127.0.0.1:8000](http://127.0.0.1:8000/) |
| Centro de mando | [127.0.0.1:8000/app](http://127.0.0.1:8000/app) |

> [!TIP]
> El copiloto incluye respuestas locales por reglas. Puedes habilitar Gemini mediante la variable de entorno opcional `GEMINI_API_KEY`. No publiques tu clave en el repositorio.

<details>
<summary><strong>03 — Pruebas</strong></summary>

```bash
python -m pytest -q tests
```

En Windows, si no activaste el entorno virtual, usa `.\.venv\Scripts\python.exe -m pytest -q tests`.

</details>


<p align="center"><img src="docs/media/andean-separator.svg" width="96%" alt=""></p>

## Equipo IAlaMichi

<div align="center">
  <img src="docs/media/andean-team.svg" width="96%" alt="IAlaMichi — Hackathon IA PUCP 2026">
</div>

| Integrante | Rol |
| --- | --- |
| Matias Dario Huerta Cruz | Líder del equipo |
| Verennise Mary Quispitongo León | Integrante |
| Paola Andrea Centeno Bazan | Integrante |
| César Alejandro Aarón Apcho Meneses | Integrante |


<p align="center"><img src="docs/media/andean-separator.svg" width="96%" alt=""></p>

## Referencia científica

Carhuancho et al. (2025). *Generating high-resolution climate data in the Andes using artificial intelligence: A lightweight alternative to the WRF model*. [Artículo · DOI](https://doi.org/10.1016/j.aiig.2025.100143)
