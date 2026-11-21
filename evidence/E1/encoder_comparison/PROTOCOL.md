# Protocolo exploratorio: q con encoder `prereg` frente a `prereg16 + items`

Estado: **FIJADO ANTES DE MIRAR RESULTADOS**. Este diagnóstico es exploratorio, no abre ninguna puerta ni modifica
el preregistro de E1.

## Pregunta

Con el mismo presupuesto de entrenamiento desde cero, ¿predice mejor el mando futuro del rival el prototipo por
bloques `prereg` sin items o el encoder alternativo `prereg16` con items?

## Datos y controles

- Una única caché base `D:/melee-data/cache/e1_smoke`, `A6-split-v1-E1`, con exactamente 20 partidas de train y
  6 de val. El brazo alternativo lee además el sidecar de items preparado para exactamente esas mismas filas.
- No se permite test, `--allow-test`, caché que contenga test ni lectura de resultados de test.
- Antes de entrenar se registrarán SHA-256 de `index.json`, `vocab.json` y del sidecar de items, además de los 26
  SHA-1 de partida y sus splits. Ambos brazos usarán las mismas 20/6 partidas y las mismas filas base.
- Ambos modelos y sus cabezas q se inicializan desde cero. No se usa `--init-encoder`, checkpoint preentrenado ni
  encoder congelado.

## Brazos y presupuesto fijo

Se ejecutarán seis entrenamientos: `q_prereg_s{0,1,2}` y `q_prereg16_items_s{0,1,2}`.

- Brazo base: `--arm q --enc-kind prereg`, prototipo por bloques y sin items.
- Brazo alternativo: `--arm q --enc-kind prereg16`, con el sidecar de items alineado a la caché base.
- Semillas idénticas: 0, 1 y 2.
- Batch 128, 300 pasos, AdamW y el mismo LR pico `1e-3` para ambos brazos.
- FP32, TF32 apagado y SDPA MATH.
- `anchor_stride=4` en evaluación para ambos brazos.
- Una sola receta de entrenamiento con mezcla preregistrada de regímenes; cada run se evalúa por separado en
  `I_full` e `I_human`. No se entrenan runs adicionales por régimen.
- La cabeza q, vocabulario, horizontes, muestreo, scheduler, número de partidas y todos los demás hiperparámetros
  son idénticos. Solo cambian la arquitectura declarada del encoder y la entrada de items que define el brazo
  alternativo; esta es la intervención conjunta que se compara y no permite atribuir por separado sus dos efectos.
- Sin barridos, reintentos selectivos, selección por resultado ni gasto adicional. Un fallo técnico se documenta;
  solo se repite con la misma configuración y semilla.

## Métrica primaria

Para cada partida de val, semilla, encoder y horizonte `h ∈ {7, 13}` en `I_full`:

1. sumar la NLL de los 8 bits de `buttons`, la NLL de `stick` y la NLL de `cstick`, promediadas por separado sobre
   los frames válidos de la partida;
2. promediar con peso igual el total entre h=7 y h=13, sin ponderar por el número de frames;
3. formar la diferencia emparejada `prereg16+items - prereg` para la misma partida y semilla (negativo favorece
   `prereg16+items`);
4. promediar primero partidas dentro de cada semilla y luego las tres semillas con peso igual.

El IC95 principal se obtiene con 10.000 réplicas bootstrap de las 6 partidas de val, semilla 20261121. Cada partida
se remuestrea como clúster y conserva dentro de ella las tres parejas de semillas y todos los componentes/horizontes.
Como sensibilidad se reporta además un bootstrap jerárquico que remuestrea pares de semillas y partidas; no sustituye
al IC por partida. Se reportan las diferencias por semilla, partida y horizonte.

## Secundarias

- El mismo agregado y comparación en `I_human`.
- Desglose por componente (`buttons`, `stick`, `cstick`) y horizonte (7, 13), siempre emparejado.
- Coste por run: tiempo total de entrenamiento, mediana de tiempo por paso, muestras/s, pico de VRAM, tiempo de
  evaluación y número de parámetros entrenables/totales. Se resumen por encoder y semilla sin mezclarlo con calidad.

## Validaciones previas y criterio de entrega

- CAL-01 debe haber terminado antes de ocupar la GPU para los seis runs; mientras CAL-01 sigue activo solo se
  preparan protocolo, validadores y resumen.
- `prereg16` y el sidecar deben estar listos y validados. Las seis configuraciones deben diferir solo en el brazo
  (`prereg` sin items / `prereg16` con items) y la semilla.
- Cada run debe terminar en 300 pasos, producir `metrics_per_game.csv` para 6 partidas de val y contener filas
  `q@I_full` y `q@I_human` para los tres campos y ambos horizontes.
- La entrega incluye manifiesto, comandos, seis directorios de run, tabla por partida/semilla, resumen JSON/Markdown
  e IC95. No se entrega solo el script.
