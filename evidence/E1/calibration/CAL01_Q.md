# CAL-01 provisional: arquitectura q

**Resultado:** completados 2.000/2.000 pasos sobre la caché completa de train/val, sin acceso a test,
OOM, NaN ni divergencia. Esta medida caracteriza la arquitectura `q` actual; no es una evaluación de G1-q.

Configuración: batch 1.024, FP32, SDPA MATH, TF32 desactivado, semilla 0, 1.492.660 parámetros. Se usó
`--no-eval`: no se generaron métricas finales; el bucle conservó sus comprobaciones periódicas de pérdida en val.
La caché declara 2.199 partidas de train, 333 de val y `contains_test=false`.

Medición REP:

- carga: 9,59 s; entrenamiento: 316,66 s; proceso completo: 337,67 s;
- paso p50/p90/media: 134,37/192,08/158,33 ms;
- rendimiento global: 6.467 muestras/s;
- pico CUDA asignado/reservado: 563/696 MiB; RSS pico: 10.352 MiB;
- pérdida train final 15,070; pérdida val final 15,193.

Extrapolar la media a los 48.828 pasos preregistrados da 2,15 h (**EST**; intervalo descriptivo p50–p90:
1,82–2,61 h). No debe tratarse como presupuesto estable: el rendimiento por bloques osciló entre 3.772 y
9.204 muestras/s. Tras la corrida, `nvidia-smi` marcó 91 °C y `sw_thermal_slowdown=Active`, explicando la
caída temporal de los pasos 1.500–1.700. La compatibilidad, uso de memoria y orden de magnitud sí quedan
verificados; para comparar arquitecturas hace falta enfriar/estabilizar el equipo y aplicar la misma condición.

Fuente estructurada y hashes de los artefactos externos: `cal01_q_provisional.json`.
