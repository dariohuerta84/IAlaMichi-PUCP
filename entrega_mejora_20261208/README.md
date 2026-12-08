# KallpaCOER · R2 + humedad y viento

## Qué contiene
- El CSV de 646.800 predicciones se entrega aparte. Este ZIP es técnico; no se sube a la competencia. Puede regenerarse con los siguientes pasos.
- Los **12 checkpoints R2** para inferencia y validación, sus hashes, el checkpoint de humedad y los scripts de las correcciones. Los análogos se construyen desde el histórico, sin un checkpoint de red adicional.
- Código para regenerar el CSV, repetir los cortes, ajustar la corrección de humedad, y resultados desglosados. Los archivos de entrada del reto no se redistribuyen.

## Resultados comparables
Skill de validación histórica, misma métrica y mismos horarios dentro de cada corte. No son puntuaciones de Kaggle.

| UTC 2024, cada 3 h | n | CSV anterior, R2 + calibración | R2 + humedad y viento |
|---|---:|---:|---:|
| 1–15 junio | 120 | 0.469601 | 0.470613 |
| 16–30 junio | 112 | 0.480508 | 0.482236 |

El CSV anterior obtuvo **0.46125 en Kaggle** según el resultado comunicado. El nuevo todavía no se ha enviado. El candidato experimental **R3 + RH/U/V obtuvo 0.483379** en el corte final. No es este paquete: hay predicciones de validación y evidencia en validacion/analogos_4_R3_mas_RH.json, pero faltan dos familias de pesos R3 para exportarlo de forma idéntica desde la nube. No se presentan esas predicciones históricas como datos de test.

## Receta
1. Reutiliza exactamente el CSV anterior generado con el ensamble R2 (90 %) y regresión local por celda (10 %), más ajuste de temperatura de −0.187323 K. La temperatura no se altera con las nuevas correcciones.
2. Humedad: mezcla fija de **90 % del pronóstico R2 y 10 % del corrector entrenado**; limita el resultado final al rango 0–100 %. La CNN ligera usa GFS, presión de vapor calculada, rapidez del viento, relieve y hora.
3. Viento U/V: añade **10 % del residual de detalle de cuatro días con GFS parecido**, no una mezcla con otro pronóstico completo. Los cuatro deben ser fechas anteriores de la misma hora UTC; se eliminan medias dentro de cada celda GFS. Historial congelado hasta el 29 de abril para ambos ajustes.
4. Se conserva el orden exacto de los identificadores y T es idéntica fila por fila. Se verificaron 264 horas y 2.450 píxeles por hora. La equivalencia con el corrector RH GPU se probó en junio (desviación media CPU <0.001 pp); análogos CPU <0.000001 m/s de desviación media frente a la referencia.

## Reproducir
Coloquen train.npz, static.npz, test.npz y sample_submission.csv en Dataset/. Python 3.11/3.12 y PyTorch, más las dependencias:

    python -m pip install -r requirements-inferencia.txt
    python -m pip install torch

Si ya tienen el CSV anterior exacto, pueden saltar la primera orden. Si se regenera en otro equipo, podrían variar los últimos decimales; por eso se habilita explícitamente la base regenerada:

    python predecir_respaldo_r2.py --datos Dataset --test Dataset/test.npz --plantilla Dataset/sample_submission.csv --salida base_r2.csv --combinar-regresion --ajustar-temperatura
    python generar_submission.py --datos Dataset --test Dataset/test.npz --plantilla Dataset/sample_submission.csv --base base_r2.csv --salida nuevo.csv --permitir-base-regenerada

Reconstrucción de validación, desde los pesos originales:

    python reconstruir_validacion.py --datos Dataset --salida historico_r2.npz
    python validar.py --datos Dataset --historico historico_r2.npz

## Para mejorar en equipo
- **Backbone:** arquitectura en paquete_prueba/KallpaCOER_Prueba/modelo.py, receta y pesos de mezcla en campeon.json. Si cambian la arquitectura, vuelvan a entrenar; los checkpoints actuales no tienen por qué ser compatibles.
- **Humedad:** mejoras.py y entrenar_humedad.py. Ejemplo de reentrenamiento: python entrenar_humedad.py --datos Dataset --salida variante_rh.pt --device cpu. Guarden pesos alternativos aparte, comparen fechas externas y no sustituyan el checkpoint verificado sin medirlo.
- **Viento:** mejoras.py, método uv. Primero comprueben la elección de días análogos en bloques cronológicos; cambiar su ponderación tuvo poca incidencia. Comparen la ganancia por componente y no solo el score global.
- **Evaluación:** no elijan ajustes por el resultado de Kaggle ni por cortes de junio reutilizados. Usen cortes cronológicos adicionales y reporten RH/T/U/V. La meta >0.55 sigue pendiente.
- **Control de versiones:** validacion/verificacion_csv.json registra los hashes del CSV anterior y nuevo. SHA256SUMS registra el contenido técnico. No hay contraseñas ni credenciales.

Métrica: skill = 1 − promedio(RMSE / [25.360, 2.0652, 2.6776, 2.0876]). Un valor más alto indica menor error normalizado.
