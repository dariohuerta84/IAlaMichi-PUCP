[![KallpaCOER 3D · La Cordillera Blanca a 3 km · Equipo IAlaMichi](docs/media/cordillera.jpg)](docs/media/del-gfs-al-relieve.mp4)

# KallpaCOER 3D | Centro de mando climático de Áncash

Una celda del pronóstico global puede abarcar un valle y varias cumbres. KallpaCOER combina el pronóstico GFS de aproximadamente **27 km** con el relieve de la Cordillera Blanca para estimar temperatura, humedad y viento a **3 km**. En el visor puedes recorrer la montaña, alternar entre pronósticos y explorar dónde aparecen condiciones de incendio por la tarde o de helada en la madrugada.

[Ver el caso histórico](#recorre-el-caso-del-24-y-25-de-junio-de-2024) · [Ejecutar en local](#ejecutar-en-local) · [Equipo IAlaMichi](#equipo-ialamichi)

## El visor en movimiento

[![Grabación de la aplicación local. El recorrido atraviesa la cordillera, compara los campos de viento y muestra la simulación de Yungay.](docs/media/recorrido.gif)](docs/media/panel-y-simulador.mp4)

| [Ver el recorrido 3D · 23 s](docs/media/del-gfs-al-relieve.mp4) | [Ver el simulador · 15 s](docs/media/panel-y-simulador.mp4) |
| --- | --- |
| Entra al recorrido guiado, gira el relieve y sigue la capa de viento al cambiar de **3 km** a **GFS 27 km** y a **Brecha Δ**. | Salta entre los picos de helada e incendio del episodio histórico y ejecuta **Simular +6h** para Yungay. |

> **Qué muestra la simulación.** Para Yungay, el 24 de junio de 2024 a las 16:00 (hora peruana), el panel proyectó **3.374 ha** con el campo de 3 km y **165 ha** con GFS. Ambas cifras son superficies hipotéticas de propagación a seis horas.

## Del pronóstico al mapa

1. **Entrada.** El sistema toma cuatro campos del GFS en una malla de 17 × 13 celdas. Son la humedad relativa, la temperatura y las dos componentes horizontales del viento.
2. **Estimación local.** La red AndesResUNetFiLM combina el pronóstico con el relieve y la hora UTC para estimar los cuatro campos en 70 × 35 celdas. Cada píxel representa una estimación del modelo.
3. **Interpretación.** El motor físico calcula índices de peligro de incendio y helada. El panel permite alternar entre el modelo, GFS y la diferencia para examinar qué sectores cambian al aumentar la resolución.

## Recorre el caso del 24 y 25 de junio de 2024

Abre la **portada** en `/` para explorar la Cordillera Blanca en ocho capítulos. Entra al **centro de mando** en `/app`, selecciona el episodio histórico y compara el riesgo de incendio en la tarde del 24 con el de helada en la madrugada del 25. Puedes consultar 18 sectores del mapa y ubicar nueve bases de referencia.

Para entrar al **simulador 3D**, activa **Simular Fuego** y elige un punto del relieve. El panel proyecta un frente hipotético a 1, 3 y 6 horas usando las condiciones de viento, humedad y terreno. El área proyectada describe el escenario de simulación. El boletín y las exportaciones permiten revisar los resultados fuera del visor.

## Ejecutar en local

Descarga los archivos del reto en `data/`. El visor necesita `static.npz` para el relieve. El episodio histórico puede usar `train.npz` como respaldo y el modo en vivo consulta Open-Meteo. [Guía de datos](data/README.md) · [Competencia en Kaggle](https://www.kaggle.com/competitions/hackathon-ia-pucp-2026)

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python app/run.py
```

Abre [la portada local](http://127.0.0.1:8000/) o [el centro de mando](http://127.0.0.1:8000/app). El copiloto incluye respuestas locales por reglas y admite Gemini mediante la variable opcional `GEMINI_API_KEY`. Para ejecutar las pruebas, usa `python -m pytest -q tests`.

## Modelo y experimentos

| Componente | Dónde encontrarlo |
|---|---|
| Modelo que carga el visor y código de inferencia | [Pesos](models/modelo.pt) · [Adaptador](app/model_adapter.py) |
| Índices de peligro y simulador de propagación | [Motor físico](app/physics_engine.py) |
| Entrenamiento del modelo del visor | [Script de entrenamiento](train/train_visual_baseline.py) |
| Experimentos de entrenamiento y validación | [Experimentos v3](train/kallpacoer_v3/) · [Flujo de Colab](train/colab_autoresearch/) |
| Ensamble R2 con corrección de humedad y viento para la competencia | [Resultados por corte temporal y reproducción](entrega_mejora_20261208/README.md) |
| Diseño y evaluación del prototipo | [Reporte del producto](REPORTE_PRODUCTO.md) |

## Equipo IAlaMichi

| Integrante | Rol |
|---|---|
| Matias Dario Huerta Cruz | Líder del equipo |
| Verennise Mary Quispitongo León | Integrante |
| Paola Andrea Centeno Bazan | Integrante |
| César Alejandro Aarón Apcho Meneses | Integrante |

**Referencia de los datos.** Carhuancho et al. (2025), *Generating high-resolution climate data in the Andes using artificial intelligence: A lightweight alternative to the WRF model*. [Artículo](https://doi.org/10.1016/j.aiig.2025.100143)
