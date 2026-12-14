# Qué garantiza la prueba de Es

La referencia es un paso del simulador MB en la revisión `090e54b048b7d51e82f9f6b551046c2ca8b130c7`, con ABI nativa LP64, formato ENV1/MSLSS04 y firma de disposición `fbd60038862c2769`. Es un control técnico. No produce una estimación de victorias.

El [protocolo de la granja](AMENDMENTS.md) fija la vía de comprobación antes de que empiece la partida. En los dos casos la raíz retrasada comienza en el mismo reset, solo consume mandos ya vencidos y se despliega durante D pasos. El instante físico t corresponde a la raíz F = t − D. En cada trayectoria se registran por separado estado nativo y observación canónica.

| Uso | Mecanismo | Resultado exigido |
|---|---|---|
| Es en la granja | `farm.checkpoint_es.CheckpointES` en la misma asignación nativa del carril | Cada byte de Match y su arena completa, ambas huellas SHA-256 y cada byte de la observación coinciden con el presente. El contador de discrepancias queda a cero. |
| Xp, Xz | `farm.shadow.ShadowSim` con dos lotes auxiliares independientes | Raíz determinista e intacta. El resultado depende del mando rival hipotético. |
| Control cruzado de Es | La implementación de dos lotes, además de la comprobación directa | En los casos de prueba se verifica el estado completo trasladado y la observación. En el cruce de presentaciones se comparan además los datos entregados a la política. |

## Es en una misma asignación

`farm.run` conserva la propiedad del lote físico. Cada carril mantiene tres imágenes nativas independientes mediante la API de MB. La primera preserva el estado físico. La segunda es la historia retrasada. La tercera captura el extremo de su continuación. Hay tres juegos de buffers Python. El búfer de cada historia conserva sus vistas y su cursor. Cada generación de un carril sustituye todas sus imágenes al reiniciarse.

1. Al comienzo del paso, antes de publicar vistas o llamar a los actores, la granja guarda el estado físico. Recupera la imagen retrasada del paso anterior y comprueba todos los bytes de la recuperación. El primer extremo válido ocurre en t = D con raíz en el reset. A partir de t = D + 1 consume, en orden, el mando físico vencido y actualiza la imagen retrasada.
2. En buffers independientes se despliegan los D mandos de ambos jugadores. La máscara congela por separado cada carril que termina. Se capturan el estado completo y la observación del extremo. Se restaura y verifica la raíz. A continuación se restaura y verifica el presente. Los bloques `finally` restablecen también cursores, máscaras, vistas y datos temporales tras una excepción. Un fallo de la transacción bloquea cualquier reutilización.
3. La política recibe una sola entrega de observaciones independientes e inmutables. Se valida la generación, la edad del carril, el conjunto de asientos y ambas secuencias de mandos frente a la ventana que calcula el anillo de observaciones. El objeto de entrega carece de referencia al simulador o al dueño de las imágenes.
4. Una vez fijada la decisión se comparan los dos extremos capturados. Para cada carril se exige la igualdad byte por byte y la igualdad de los dos SHA-256, además de la observación. Los dos hilos auxiliares solo comparan datos de lectura y terminan dentro del mismo paso. La comparación cubre toda la capacidad de la arena, incluido el último byte. Ninguna dirección se modifica para hacerla coincidir. Cada serie de huellas se identifica en `telemetry.native_images` con `method=checkpoint/full/v1`.

La API de MB solo admite restaurar un checkpoint sobre la misma ranura hasta el siguiente reinicio o sustitución del estado. Dentro de la transacción se utilizan exclusivamente checkpoint, rollback, observe, step y enlaces a buffers. El control de identidad requiere que la ranura permanezca configurada con el mismo escenario, personajes, semilla, UCF, perspectiva y límite de partida. MB mantiene aparte del checkpoint las entradas temporales, que vuelve a escribir en cada paso físico. Se verifican la continuación independiente del lote físico y la restauración ante excepciones.

### Controles adicionales

En la prueba de continuidad, tras 652 mandos de actores de humo y el resto de entradas sintéticas, la comprobación directa atravesó las altas de 652, 654, 656 y 676 y llegó al primer terminal en el paso de índice 1917. El observador de la vía de dos lotes exige tres procedencias diferentes para las primeras y rechaza interpretar las dos altas simultáneas con una sola entrada de daño en la cuarta. Esta limitación queda cubierta por una prueba negativa de la vía de traslado. Ninguna discrepancia dispara un cambio de algoritmo.

Se inyectaron por separado un cambio físico sin cambiar la historia desplegada, un cambio de los mandos desplegados sin alterar el físico y un cambio en el último byte del extremo nativo con observación idéntica. Los tres se detectaron en el carril afectado. La prueba de presentación comparó 37.888 campos en 256 pares de extremos a D = 6. El incremento de RSS observado en la primera prueba de 48 carriles fue de 693.665.792 bytes, con todas las páginas de los buffers presentes. Las diez pruebas de integración pasaron en 60,67 s. [El registro de implementación](../../../plan_sota_melee/IMPLEMENTACION_LOG.md) conserva el estado de la batería completa y sus huellas.

## Referencia de dos lotes y traslado de direcciones


Sea `t` la edad física dentro de la partida. El lote retrasado parte del mismo MatchConfig y solo consume mandos aplicados hasta `F=t-D`. La sombra copia ese carril, publica su observación con el cursor a cero y despliega los D mandos de ambos jugadores en orden. Los brazos X reciben únicamente una hipótesis de los mandos rivales. Es tiene acceso a los mandos reales. Tras fijar el mando de la política, un verificador privilegiado contrasta la predicción de Es y el estado físico. Nunca se conecta el lote físico al brazo.

Se compara la observación completa, incluido el relleno, y el estado nativo completo. Los bytes de `EnvBatch.save` contienen direcciones dependientes de la asignación y una huella FNV que también depende de ellas. En una asignación fija se compara el volcado directo. Entre asignaciones se usa la misma dirección de destino con `copy_matches_from`, y se conservan las imágenes originales y sus huellas durante la comprobación. El control aislado anterior a la implementación usa una tercera asignación y `restore`. Su código y la salida se archivaron en [la prueba inicial](copy_matches_38ece10ae68cd10f.json).

Para fuentes diferentes, los SHA-256 originales pueden diferir. El criterio exige igualdad exacta de observaciones, bytes y SHA-256 de las imágenes llevadas a una base común. La evidencia por carril registra además las dos series originales, las dos series comparables, el número de reubicaciones y las huellas de las repeticiones independientes. Las huellas de serie dependen de la asignación del proceso. No se usan como firma de trayectoria entre procesos.

### Casos donde el traslado nativo es incompleto

| Campo | Evidencia previa a cualquier traducción |
|---|---|
| Puntero residual tras liberar un registro | Tipo, ranura, origen, destino anterior y pertenencia a la lista libre verificada. Las bajas contiguas requieren orden LIFO y enlaces recíprocos de la misma lista. |
| Última colisión de una entidad | Las dos repeticiones de la transición, identidad cruzada del objeto y la víctima en el instante del contacto, y concordancia de la generación. |
| Fuente empaquetada de daño de Fighter | Doble repetición y comprobación de la procedencia. La vista solapada en +8176..8183 debe coincidir en bruto. La segunda fuente queda intacta. |
| Referencia que sobrevive a una reutilización de Item | Historial acreditado de la caja desactivada. El intervalo en el que la ranura estaba tipada determina si MB ya hizo el traslado al copiar la raíz. |
| Alta y baja en un mismo paso | Contador de creación, fila nueva de daño, geometría, dos asignaciones, listas de memoria libre, generación y diez procesos asociados. El ejemplo de humo se conserva en [arena652.json](../../tests/fixtures/arena652.json). |

Los detalles de cada caso y las decisiones del consejo están en [las enmiendas](AMENDMENTS.md). El sistema no convierte enteros por pertenecer a un rango de direcciones. El código C solo calcula FNV sobre cuatro secuencias de bytes. Tras cualquier traducción se recalcula FNV y se exige recuperar el original exacto al deshacer cada edición. Un cambio ajeno al traslado, incluso acompañado de una huella válida, debe provocar discrepancia o rechazo.

### Límites del traslado entre asignaciones

- Solo se autoriza el formato y la topología de memoria comprobados. Para el control cruzado de Es entre asignaciones se requiere una ventana común de 4 GiB para las tres reservas nativas disjuntas. Se escoge antes de actuar, sin leer un resultado ni alterar el asignador.
- Una trayectoria sin prueba de procedencia completa debe detener la verificación. Para incorporar un caso hacen falta una prueba que lo reproduzca, evidencia del tipo y controles negativos. Esta prueba no certifica rutas arbitrarias del motor.
- Las repeticiones de una transición se realizan en dos carriles de la sombra ya descartada, después de decidir. Se restaura íntegramente su imagen. El registro del carril retrasado se conserva. Los controles de perturbación cubren el lote de origen, los buffers, la duración de cada carril, el cambio de cursor y los reinicios.
- El hilo del simulador hace todas las llamadas a MB. Las tareas auxiliares reciben únicamente cadenas de bytes inmutables y las ediciones para el traslado. Antes de avanzar el frame se recogen todas las comparaciones en su orden original. El límite es de cuatro pares en espera y dos hilos auxiliares. La granja conserva un solo proceso por trabajo.
- La medición aislada de tres rondas sobre los mismos 24 pares, con cuatro repeticiones por ronda, dio 27,58 ms por par en serie y 17,27 ms con dos hilos para la parte de huellas e inversión. El equipo tenía limitación térmica. El coste de una partida se mide en F0-profile.

## Verificación

En WSL, con las variables de `scripts/env.sh`, las dos órdenes de verificación son

```bash
cd "$MD"
"$PY" -m pytest train/tests/test_shadow.py -q -k copy_matches_from
cd "$DWM"
"$PY" -m dwm.registry.gates run G-SOMBRA
```

La puerta se valida por revisión. Para la ejecución vigente se debe consultar `registry/test_gates.jsonl` y la entrada de T-F0-11 en `IMPLEMENTACION_LOG.md`.

## Cierre de T-F0-11 del 13 de diciembre de 2026

En la [revisión de 597 ficheros](source_files_9e98459a1baccd0b.json), G-SOMBRA aprobó las 37 pruebas en 2.434,19 s de reloj de pytest. La ejecución aislada de la copia en esta revisión tardó 11,33 s. Las dos vías comparan las mismas trayectorias. Los recuentos se mantienen separados.

| Demora | Origen de los mandos | Extremos comprobados por vía | Discrepancias por vía |
|---|---|---:|---:|
| 1 | FX-TRACE | 10.000 | 0 |
| 6 | FX-TRACE | 10.000 | 0 |
| 12 | FX-TRACE | 10.000 | 0 |
| 18 | Sintético | 10.000 | 0 |

La vía de checkpoint verificó además las 40.000 raíces retrasadas, incluido el paso por 1.024 de ambos cursores. La comprobación de la raíz en dos lotes cubrió 2.084 pares. En 48 carriles el incremento medido fue de 301.654.016 bytes en dos lotes y 693.108.736 mediante checkpoint. En la continuación con dos actores Arena a D12 y D0 se reprodujeron los primeros 652 mandos en cada carril y se llegó al paso de índice 2.199, con 4.376 verificaciones válidas en total y cero discrepancias. Estos controles usan el bloque de integración. No son resultados competitivos.

El [acta de verificación](sombra_6ab30b468ee5df8a.json) recoge las órdenes, las huellas de los registros y las series por carril. El [historial de desarrollo](sombra_desarrollo_9e98459a.json) identifica también los intentos fallidos y las pruebas adicionales en revisiones intermedias. Las discrepancias que motivaron los cambios están descritas en las [enmiendas de F0](AMENDMENTS.md).
