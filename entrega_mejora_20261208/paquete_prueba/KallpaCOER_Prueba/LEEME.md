# KallpaCOER: prueba reproducible de la ronda 2

Este paquete reproduce una versión congelada. Incluye código, pesos y sus
sumas de comprobación. **No contiene el dataset, credenciales o un envío a Kaggle.**
Es para compartir de forma privada con un integrante autorizado por las reglas.

## Cómo correrlo

1. Instala Python 3.11 o 3.12. Abre una terminal en esta carpeta.
2. Descarga el dataset oficial desde https://www.kaggle.com/competitions/hackathon-ia-pucp-2026/data. En una carpeta `Dataset` junto a `probar.py`, coloca solo `train.npz` y `static.npz`.
3. Instala las dependencias:

```text
python -m pip install -r requirements.txt
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
```

4. Reproduce el corte de junio. No necesitas GPU:

```text
python probar.py --periodo junio
```

El resultado esperado es aproximadamente **0.3796** en el corte de junio.
Para reproducir el otro período (**0.3995**) o guardar las predicciones:

```text
python probar.py --periodo corte_alternativo
python probar.py --periodo junio --salida predicciones_junio.npz
```

La salida opcional tiene dimensiones `(horas, 70, 35, 4)` con RH (%), T (K),
U y V (m/s) y los timestamps UTC. La referencia de evaluación es WRF.
Este paquete evalúa un período anterior: no entrena y no sube ningún resultado.

La combinación más reciente se sigue evaluando por separado. Este paquete no
afirma reproducir esa versión ni el puntaje de Kaggle.
