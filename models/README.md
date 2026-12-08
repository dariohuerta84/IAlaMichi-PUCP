# models/ · Pesos del Modelo de Downscaling (KallpaCOER 3D)

El visor carga `models/modelo.pt` mediante `app/model_adapter.py`. El checkpoint incluido corresponde al baseline neuronal AndesResUNetFiLM. El ensamble R2 utilizado en los experimentos de la competencia tiene sus propios pesos y scripts en [la entrega técnica](../entrega_mejora_20261208/README.md).

## Cómo cambiar el modelo del visor

### Opción A (Si mantienen `AndesResUNetFiLM`)
Reemplazar directamente `models/modelo.pt` con el nuevo bundle (`state_dict`, `mu_x`, `sd_x`, `clim_all`, `anom_sd`, `meta` con score de validación y leaderboard). No requiere cambiar ni una línea de `app/`.

### Opción B (Si entrenan una arquitectura propia en Kaggle)
1. Guardar únicamente los pesos en `models/modelo.pt` (sin estado del optimizador, `< 100 MB`).
2. Crear `models/custom_model.py` con dos funciones:
   ```python
   ARCH_NAME = "MiArquitecturaFinal"

   def load_model(weights_path: str, static: dict, device):
       ...
       return model_obj

   def predict(model_obj, X_gfs, times, static, device):
       # X_gfs: np.ndarray (H, 17, 13, 4) -> devuelve Y_pred: np.ndarray (H, 70, 35, 4)
       ...
       return Y_pred
   ```
3. `app/model_adapter.py` detecta `models/custom_model.py` con prioridad #1 y toda la interfaz 3D, el motor físico y el copiloto pasan a usar el modelo final automáticamente.
