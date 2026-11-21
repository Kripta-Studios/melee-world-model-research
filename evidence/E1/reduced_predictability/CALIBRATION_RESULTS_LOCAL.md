# Resultado de la recalibración alternativa local

Estado: **fase `calibration_only` completa; campaña principal aún no autorizada**.

Las tres ejecuciones selladas usaron `prereg16+items`, semilla 0, 2.000 pasos, batch 1.024, FP32/MATH, datos en
CPU con cuatro hilos y únicamente train/val.

| Familia | proceso | train | train muestras/s | VRAM |
|---|---:|---:|---:|---:|
| q | 365,39 s | 307,69 s | 6.656 | 848 MiB |
| W0-S-AR | 3.215,01 s | 3.149,15 s | 650 | 6.475 MiB |
| W1-L | 1.980,55 s | 1.926,70 s | 1.063 | 7.063 MiB |

W0 atravesó un intervalo con 86 °C y `sw_thermal_slowdown=Active`; el tiempo se conserva íntegro. No hubo NaN,
OOM, reintentos ni acceso a test. El ledger de fase suma 1,5447 h.

Al sustituir los tres proxies de recalibración y las tasas de los cinco runs principales alternativos, la proyección
es **70,5575 h**, con **4,4425 h** de margen hasta el stop estricto de 75 h. No supera el stop, pero no autoriza por
sí sola los runs principales: hacen falta agregado de calibración, contrato de coste actualizado y un sello nuevo.

Durante W0 el checkout compartido avanzó después del sello. El runner bloqueó correctamente W1 por hash. W1 se
ejecutó después desde un clone local aislado en el mismo commit y con el snapshot archivado sellado; todos los
hashes y gates pasaron. Ningún gate fue omitido.

Datos completos, hashes y rutas: `CALIBRATION_RESULTS_LOCAL.json`.
