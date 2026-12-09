<div align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&color=0:142D4E,35:176B87,70:177D78,100:A95C38&height=230&section=header&text=KallpaCOER%203D&fontSize=52&fontColor=FFFFFF&animation=fadeIn&fontAlignY=38" width="100%" alt="KallpaCOER 3D">
  <h3>Inteligencia artificial para comprender el clima de los Andes</h3>
  <p>Centro de mando climático de Áncash · Del pronóstico global al territorio local</p>
  <p>
    <img src="https://img.shields.io/badge/Python-176B87?style=for-the-badge&logo=python&logoColor=white" alt="Python">
    <img src="https://img.shields.io/badge/PyTorch-A95C38?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch">
    <img src="https://img.shields.io/badge/Gemini_API-177D78?style=for-the-badge&logo=googlegemini&logoColor=white" alt="Gemini API opcional">
    <img src="https://img.shields.io/badge/Hackathon_IA_PUCP-2026-176B87?style=for-the-badge" alt="Hackathon IA PUCP 2026">
  </p>
  <p><a href="#01--el-proyecto">Proyecto</a> · <a href="#02--caso-histórico-yungay">Caso Yungay</a> · <a href="#03--arquitectura">Arquitectura</a> · <a href="#ejecutar-en-local">Instalación</a> · <a href="#equipo-ialamichi">Equipo IAlaMichi</a></p>
  <table>
    <tr><td align="center"><strong>27 km</strong><br>Pronóstico GFS</td><td align="center"><strong>3 km</strong><br>Resolución estimada</td><td align="center"><strong>4</strong><br>Campos meteorológicos</td><td align="center"><strong>18</strong><br>Sectores del mapa</td></tr>
  </table>
</div>

<div align="center">
  <img src="docs/media/cordillera.jpg" width="96%" alt="Cordillera Blanca, Áncash">
  <p><em>Del pronóstico global al territorio local.</em></p>
  <a href="docs/media/del-gfs-al-relieve.mp4"><img src="https://img.shields.io/badge/VER-RECORRIDO_3D-176B87?style=for-the-badge&logo=youtube&logoColor=white" alt="Ver recorrido 3D"></a>
</div>

## Explora el proyecto

<table>
<tr>
<td width="50%" valign="top" align="center">

**01 · INTELIGENCIA CLIMÁTICA**

Conoce el reto y el modelo que estima campos meteorológicos a 3 km.

[Proyecto](#01--el-proyecto) · [Arquitectura](#03--arquitectura)

</td>
<td width="50%" valign="top" align="center">

**02 · IMPACTO TERRITORIAL**

Explora el episodio histórico y el simulador de incendios y heladas.

[Caso Yungay](#02--caso-histórico-yungay) · [Centro de mando](#04--explora-el-centro-de-mando)

</td>
</tr>
<tr>
<td align="center" valign="top">

**03 · REPRODUCCIÓN**

[Instalación y pruebas](#ejecutar-en-local)

</td>
<td align="center" valign="top">

**04 · EVIDENCIA CIENTÍFICA**

[Modelo y experimentos](#05--modelo-y-experimentos)

</td>
</tr>
</table>


<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=rect&color=0:142D4E,35:176B87,70:177D78,100:A95C38&height=4&section=header" width="96%" alt="Separador de sección">
</p>

## 01 · El proyecto

Una celda del pronóstico global puede abarcar un valle y varias cumbres. **KallpaCOER 3D** combina el pronóstico GFS de aproximadamente 27 km con el relieve de la Cordillera Blanca para estimar temperatura, humedad y viento a 3 km mediante inteligencia artificial.

El visor permite recorrer la montaña, alternar entre pronósticos y explorar dónde aparecen condiciones de incendio por la tarde o de helada en la madrugada.


<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=rect&color=0:142D4E,35:176B87,70:177D78,100:A95C38&height=4&section=header" width="96%" alt="Separador de sección">
</p>

## 02 · Caso histórico: Yungay

**Áncash, Perú · 24 y 25 de junio de 2024**

<div align="center">
<img src="docs/media/andean-yungay.svg" alt="Comparación de superficies hipotéticas: 3.374 ha y 165 ha" width="100%">
<table>
<tr><th>Campo estimado · 3 km</th><th>Pronóstico GFS · 27 km</th></tr>
<tr><td align="center"><h1>3.374 ha</h1>Superficie proyectada a +6 h</td><td align="center"><h1>165 ha</h1>Superficie proyectada a +6 h</td></tr>
</table>
<a href="docs/media/panel-y-simulador.mp4"><img src="docs/media/recorrido.gif" alt="Recorrido del visor 3D, campos de viento y simulación de Yungay" width="100%"></a>
<p><em>Simulación de Yungay · 24 de junio de 2024, 16:00 (hora peruana)</em></p>
</div>

> [!IMPORTANT]
> Ambas superficies son proyecciones hipotéticas de propagación a seis horas. No representan hectáreas realmente quemadas ni una medición de precisión del modelo.

| [Recorrido 3D · 23 s](docs/media/del-gfs-al-relieve.mp4) | [Simulador · 15 s](docs/media/panel-y-simulador.mp4) |
| --- | --- |
| Gira el relieve y sigue la capa de viento al cambiar entre **3 km**, **GFS 27 km** y **Brecha Δ**. | Explora los picos de helada e incendio del episodio histórico y ejecuta **Simular +6h** para Yungay. |


<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=rect&color=0:142D4E,35:176B87,70:177D78,100:A95C38&height=4&section=header" width="96%" alt="Separador de sección">
</p>

## 03 · Arquitectura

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


<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=rect&color=0:142D4E,35:176B87,70:177D78,100:A95C38&height=4&section=header" width="96%" alt="Separador de sección">
</p>

## 04 · Explora el centro de mando

| Módulo | Experiencia |
| --- | --- |
| Portada `/` | Recorre la Cordillera Blanca en ocho capítulos. |
| Centro de mando `/app` | Selecciona el episodio histórico y compara el peligro de incendio de la tarde del 24 con el de helada de la madrugada del 25. Consulta 18 sectores y nueve bases de referencia. |
| Simulador 3D | Activa **Simular Fuego**, elige un punto del relieve y proyecta un frente hipotético a 1, 3 y 6 horas según viento, humedad y terreno. |
| Boletín y exportaciones | Revisa los resultados fuera del visor. |


<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=rect&color=0:142D4E,35:176B87,70:177D78,100:A95C38&height=4&section=header" width="96%" alt="Separador de sección">
</p>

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


<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=rect&color=0:142D4E,35:176B87,70:177D78,100:A95C38&height=4&section=header" width="96%" alt="Separador de sección">
</p>

## 05 · Modelo y experimentos

El visor carga el baseline neuronal **AndesResUNetFiLM**. El ensamble R2 de la competencia tiene sus propios pesos y scripts; sus resultados no deben atribuirse automáticamente al modelo del visor.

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


<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=rect&color=0:142D4E,35:176B87,70:177D78,100:A95C38&height=4&section=header" width="96%" alt="Separador de sección">
</p>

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


<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=rect&color=0:142D4E,35:176B87,70:177D78,100:A95C38&height=4&section=header" width="96%" alt="Separador de sección">
</p>

## Referencia científica

Carhuancho et al. (2025). *Generating high-resolution climate data in the Andes using artificial intelligence: A lightweight alternative to the WRF model*. [Artículo · DOI](https://doi.org/10.1016/j.aiig.2025.100143)


<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=rect&color=0:142D4E,35:176B87,70:177D78,100:A95C38&height=4&section=header" width="96%" alt="Separador de sección">
</p>

<div align="center">
  <strong>KallpaCOER 3D · IAlaMichi</strong><br>
  Hackathon IA PUCP 2026 · Áncash, Perú<br>
  <a href="#explora-el-proyecto">Volver al índice</a>
</div>
