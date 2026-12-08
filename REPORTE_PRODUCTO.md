# Reporte del producto · IAlaMichi (KallpaCOER 3D)

**Integrantes:** Matias Dario Huerta Cruz (líder), Verennise Mary Quispitongo León, Paola Andrea Centeno Bazan, César Alejandro Aarón Apcho Meneses  
**Producto:** KallpaCOER 3D — se ejecuta en local con `python app/run.py` (Landing 3D cinematográfica en `/` y Centro de Mando Operativo en `/app`; ver `README.md`)  
**Videos del prototipo:** [Del GFS al relieve](docs/media/del-gfs-al-relieve.mp4) · [Panel y simulador](docs/media/panel-y-simulador.mp4)

---

## 1. ¿Qué modelo o arquitectura usaron?

Entrenamos un modelo neuronal de downscaling espacial-temporal (**AndesResUNetFiLM** / *actualizar con la arquitectura final de Kaggle si el equipo incorpora ensamble*) usando exclusivamente la data oficial de la competencia (`train.npz` y `static.npz`). El modelo recibe ventanas de 3 horas de GFS (`17×13×4`), tendencias horarias ($\Delta X = X_t - X_{t-1}$), contexto sinóptico del dominio y 8 canales físicos derivados del relieve `DEM (70×35)` (elevación normalizada, anomalía sub-grilla `DEM − DEM_suavizado`, gradientes topográficos $\partial z/\partial x, \partial z/\partial y$, pendiente, curvatura Laplaciana y coordenadas).

Durante nuestro análisis exploratorio del dataset AIRE-ANDINO descubrimos que el WRF de referencia se reinicializa diariamente a las `00:00 UTC` (donde la correlación de viento con GFS salta a $r = 0.968$ y el gradiente espacial cae $8.4\times$). Por ello incorporamos un **embedding discreto de 24 horas UTC + bandera `00 UTC` inyectados vía capas FiLM** y una compuerta aprendida por hora UTC que mezcla climatología y GFS bilineal antes de sumar el residual neuronal, optimizando una pérdida de RMSE normalizado alineada directamente con el Skill Score oficial. Validamos estrictamente con corte temporal (últimas 2 semanas de junio, `t >= 2024061600`, evaluando horas cada 3 h `00..21 UTC`).

| | |
|---|---|
| Arquitectura | `AndesResUNetFiLM` *(actualizable vía `models/modelo.pt` al cierre de Kaggle)* |
| Parámetros / tamaño de los pesos | `655,728` parámetros · `4.15 MB` (`models/modelo.pt`, sin estado de optimizador) |
| Score en el leaderboard público | Sin puntuación pública verificada para este checkpoint |
| Score en tu validación local | `0.3589` (Jun 16–30 · `RMSE`: `RH 9.08%`, `T 0.95 K`, `U 1.67 m/s`, `V 1.60 m/s`) |
| Tiempo de inferencia (24 horas de pronóstico) y hardware | `< 200 ms` en NVIDIA RTX 3050 6GB (`CUDA`) / `< 1.2 s` en CPU |

## 2. ¿Para quién es y qué problema le resuelve?

**Usuario concreto:** Coordinadores operativos del **COER Áncash**, jefatura y guardaparques del **Parque Nacional Huascarán (SERNANP)** y oficinas de Defensa Civil de las municipalidades del Callejón de Huaylas y Conchucos.

**Decisión real que cambia:** En estación seca (mayo–septiembre), estos operadores deciden cada día (a) dónde preposicionar brigadas y restringir quemas agrícolas durante la tarde para evitar incendios forestales en pastizales y bosques de queñual (*Polylepis*), y (b) en qué comunidades activar alertas de helada durante la madrugada. Hoy dependen de pronósticos globales (~27 km) que fallan en dos direcciones verificadas sobre la data oficial de junio 2024: **omiten el 100% de los vientos ≥ 8 m/s y el 99.4% de los eventos de peligro de incendio**, mientras disparan **25,472 falsas alarmas de helada** en valles poblados (p. ej. Chacas: 181 h falsas en GFS cuando la mínima real fue `+2.2 °C`) y omiten hasta el **96–100%** de las heladas reales en quebradas altas del PNH (`Quilcayhuanca`, `Santa Cruz`, `Llanganuco`).

## 3. ¿Cuál es la propuesta de valor del producto?

**KallpaCOER 3D** entrega en menos de un segundo un tablero topográfico 3D a 3 km que unifica **alerta vespertina de incendios forestales (con dirección y velocidad real de propagación)** y **alerta focalizada de heladas nocturnas**, permitiendo desplegar brigadas con 24–48 horas de anticipación en los sectores verdaderamente críticos y eliminar la fatiga por falsas alarmas en los valles poblados.

## 4. ¿Por qué tu producto es diferente a algo usual?

A diferencia de una app de clima convencional o un mapa 2D estático de heladas:
1. **Acopla físicamente las 4 variables del modelo (`RH, T, U, V`) + el relieve `DEM`:** calcula el índice de incendio **IFIA** incorporando déficit de presión de vapor (`VPD`) y la **proyección del viento ladera arriba `(U, V) · ∇DEM`** (física de propagación en pendiente), y el índice de helada **IHA** diferenciando **helada negra (seca)** vs. **helada blanca** más *Wind Chill*, excluyendo casquetes glaciares (>4,850 m).
2. **Demuestra en vivo que el modelo 3 km no es decorativo:** incluye un conmutador contrafactual instantáneo **`Modelo 3 km` / `GFS 27 km` / `Brecha Δ`** sobre el relieve 3D con vectores de viento animados y métricas exactas de omisiones y falsas alarmas corregidas.
3. **Cierra el ciclo hacia la acción operativa:** vincula los 18 distritos y sectores SERNANP con sus 9 bases reales de respuesta (COER, SERNANP, Bomberos, Salud), ofrece un copiloto operativo con Function Calling sobre las salidas 3 km y descarga un **Boletín Oficial de Despacho COER** en un clic.

## 5. ¿Cómo usa el producto la salida de tu modelo?

1. **Ingesta (`app/gfs_forecast.py`):** descarga el pronóstico GFS actual (+48 h, con caché local de 3 h para cuidar el límite de Open-Meteo) o un evento histórico real (`start_date`/`end_date`) en formato `(H, 17, 13, 4)`.
2. **Downscaling neuronal (`app/model_adapter.py`):** carga exactamente `models/modelo.pt` y predice las grillas de 3 km `(H, 70, 35, 4)` para `RH`, `T`, `U` y `V`, generando en paralelo el baseline GFS bilineal para la auditoría contrafactual.
3. **Motor físico (`app/physics_engine.py`):** transforma cada celda 3 km en `IFIA`, `IHA`, punto de rocío, `VPD`, *Wind Chill*, rumbo de propagación del fuego y ranking de prioridad de las 18 zonas monitoreadas en **hora de Perú (UTC − 5)**.
4. **Visualización 3D y Copiloto (`app/server.py`, `app/copilot.py`, `app/static/`):** expone una **Landing 3D cinematográfica** en `/` (alimentada por el snapshot real pre-cacheado `/api/landing-snapshot`) y el **Centro de Mando Operativo** completo en `/app`, renderizando el relieve real SRTM en Three.js (100% offline), junto con el copiloto determinista (con soporte opcional de Gemini vía `GEMINI_API_KEY`) y boletines operativos descargables.

## 6. Limitaciones y próximos pasos

- **Ciclo de reinicialización `00:00 UTC` (19:00 PET):** el dataset WRF de entrenamiento presenta *spin-up* diario a las `00 UTC` con vientos atenuados respecto a las horas adyacentes; el producto alerta explícitamente al operador sobre esta transición en la interfaz y en el boletín.
- **Variables no incluidas en el downscaling:** el modelo predice `RH, T, U, V` (no precipitación ni humedad directa del combustible/suelo); en una siguiente fase integraremos índices satelitales de vegetación seca (NDVI/NBR de Sentinel-2) y focos de calor en tiempo real de NASA FIRMS para validar focos activos sobre el gemelo 3D.
- **Conectividad rural y alertas:** incorporar envío automático del boletín vía Telegram/WhatsApp y traducciones al quechua ancashino para comunidades altoandinas.
