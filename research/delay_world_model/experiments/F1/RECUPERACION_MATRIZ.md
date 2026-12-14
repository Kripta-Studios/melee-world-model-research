# F1 · Incidencia del primer bloque de la matriz

El 13 de diciembre de 2026 a las 06:18 UTC terminó la descarga del bloque inicial de T-F1-04. El coordinador devolvió un error al exigir la misma muestra inicial a un control que no recibe actualizaciones. El fallo ocurrió después de escribir el recibo de éxito de `rnd128_s0`. La validación no interpreta el bloque como una matriz terminada.

## Verificación local a las 06:19 UTC

El procedimiento de recuperación estaba registrado en [AMENDMENTS.md](AMENDMENTS.md) desde las 05:26 UTC. La recepción verificó los 122 archivos descargados, que suman 422694464 bytes. Se comprobaron los registros individuales, configuraciones, 72 instantáneas de pesos, entorno, huellas de código y muestras iniciales. Los entrenamientos se emparejan por semilla y la inicialización de los encoders por ancho y semilla. Cada control debe conservar sus pesos de inicialización y no registrar muestras de entrenamiento.

| Contenido aceptado | Semillas | Pasos por ejecución |
|---|---|---:|
| inv, noinv, invperm | 0, 1, 2 | 5000 |
| sig, rec | 0 | 5000 |
| rnd128 | 0 | 0 |

El cierre de la máquina y la eliminación de su volumen se verificaron de nuevo a través de la API. La contabilidad incluye el tiempo de arranque, transferencia, ejecución y descarga del trabajo fallido. La cota conservadora de este bloque es 1,0399 USD. Las facturas que comunique el proveedor se conservan aparte en `registry/runpod_costs.jsonl`.

## Continuación

El segundo paquete conserva la configuración y el código de cálculo. Cambia la comprobación del primer muestreo en el coordinador y solo procesa las ejecuciones ausentes. La igualdad de gradientes sobre el caso de paridad se verificó antes del lanzamiento. Los cuatro trabajos pendientes son inv64_s0, rnd64_s0, sup64_s0 e inv_k4_s0. La publicación de la matriz exige la verificación conjunta de ambos bloques y queda prohibida si falta alguna ejecución.

| Evidencia | SHA-256 |
|---|---|
| Presupuesto común | `17b6408363aa1e817a63e5930351b57173d06a5174618b2057ef5f62374b8c09` |
| [Registro de recuperación](prefix_f1-b2494500a22dd8cee83fd2aa.json) | `5486fa6e4b876b68a258010d3e470df2e468656a133aed1f6692094a45e32f79` |
| Paridad del cálculo | `d1f198baf9b25dcdb55a041ec67293c92e60beb4dcbd99280d495011749cb6f8` |
| Paquete de continuación | `6c144d4729657b6e8c7f6dd6ae36b69330642ed93d87dace719307531b7e73a4` |

## Verificación conjunta a las 06:36 UTC

La continuación completó los cuatro trabajos previstos. Se descargaron 43 archivos y 109058327 bytes. La verificación conjunta aceptó los 14 entrenamientos y dos controles, contrastó la inicialización de cuatro grupos por ancho y semilla y las primeras muestras en los tres grupos de semillas. Los 16 modelos quedaron copiados en el directorio local de pesos después de verificar cada instantánea. El bloque que falló se mantiene identificado como tal en los registros. No hubo que repetir ningún entrenamiento.

La cota de gasto de la continuación fue 0,3115 USD. El total conservador de las tres asignaciones, incluido el piloto y las reservas de tiempo en los cálculos, es 1,5636 USD. Se verificó la parada y eliminación de cada pod y volumen. El importe final del proveedor se registra cuando se publica la facturación de todas las horas. La evidencia conjunta se conserva en [matrix_provider.json](matrix_provider.json) con SHA-256 `b8c6d9646b1506c217dd9fe75ab5f1856c222bbb2ed8651501d4eb914c924f5b`.

