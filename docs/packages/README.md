# Paquete técnico de entrega

El ZIP original se conserva sin modificaciones, dividido en dos partes para permitir su publicación. Desde la raíz del repositorio, reconstruye y verifica el archivo:

```bash
cat docs/packages/KallpaCOER_R2_Humedad_Viento_Equipo_Tecnico.zip.part01 docs/packages/KallpaCOER_R2_Humedad_Viento_Equipo_Tecnico.zip.part02 > KallpaCOER_R2_Humedad_Viento_Equipo_Tecnico.zip
sha256sum -c docs/packages/SHA256SUMS
```

El resultado es idéntico, byte a byte, al ZIP original.
