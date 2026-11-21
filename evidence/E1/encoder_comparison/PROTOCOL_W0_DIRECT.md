# Diagnóstico pareado W0-S-direct: `prereg` frente a `prereg16 + items`

Estado: **FIJADO ANTES DE EJECUTAR O LEER RESULTADOS**. Fecha: 2026-11-21. Es un diagnóstico exploratorio
solicitado después del preregistro; no lo enmienda, no decide G1-dyn y no sustituye W0-S-AR.

Corrección pre-ejecución, 2026-11-21 18:20:53 +01:00: el borrador inicial decía `anchor_stride=25`,
heredado del humo antiguo. La suite rechazó ambos configs porque el preregistro sellado fija paso 4 para todas
las anclas de evaluación. Se cambió simétricamente a 4 antes de iniciar ningún run o mirar resultados. Razón:
mantener la definición de evaluación registrada y aumentar precisión; el coste adicional afecta solo evaluación.

## Pregunta e hipótesis

Pregunta: con igual presupuesto de optimización, ¿la atención causal sobre los 16 frames y cuatro slots de
proyectil en la historia observada mejoran la predicción directa del próximo estado frente al encoder por bloques?

Hipótesis direccional fijada: `prereg16 + items` aumenta el acierto de `action` en frames de evento frente a
`prereg`, tanto a h=4 como a h=8. Un resultado mixto se informa como mixto; no se selecciona un horizonte.

## Datos, brazos y presupuesto

- Una misma caché base `D:/melee-data/cache/e1_smoke`: exactamente 20 partidas de train y 6 de val del split
  `A6-split-v1-E1`. Nunca se lee test.
- Brazo A: W0-S-direct con `enc_kind=prereg`, sin items.
- Brazo B: W0-S-direct con `enc_kind=prereg16` y el sidecar de proyectiles alineado a las mismas filas.
- Intervención conjunta: arquitectura temporal + items. El contraste no identifica sus efectos por separado.
- Semillas pareadas 0, 1 y 2; 300 pasos; batch 128; FP32; TF32 apagado; SDPA MATH; AdamW y scheduler idénticos.
- `offsets=4,8`, `anchor_stride=4`, evaluación `I_full`, variante `oracle_u`; no hay selección de checkpoint
  entre brazos ni reintentos por calidad.

## Contrato causal

La entrada de observación es exclusivamente la historia `x[f-15:f]`. Los proyectiles solo se leen en esas 16
filas iniciales. No se introducen estados ni proyectiles de `f+1:f+h`, reales o predichos.

El mando oracle no es una observación futura de estado: W0-S-direct recibe `u[f+1:f+h]`. La GRU de mandos es
causal y la cabeza de h=4 solo puede usar el prefijo hasta h=4; modificar el sufijo h=5..8 no debe cambiar su
salida. La cabeza h=8 puede usar el prefijo completo. Antes de entrenar deben pasar regresiones que comprueben:

1. invariancia de h=4 a cambios en `u[f+5:f+8]`;
2. invariancia de ambas cabezas a cambios en observaciones posteriores a f (que no forman parte de `win`);
3. cambio posible al modificar un proyectil activo dentro de la historia para `prereg16`;
4. misma identidad y orden de las 20/6 partidas, y `contains_test=false`.

No se hace rollout de items. La llamada a `next_raw` usa el mando oracle del horizonte solo para reconstruir la
fila predicha, igual en ambos brazos; la métrica primaria `action` proviene directamente de logits y no depende
de esa reconstrucción.

## Estimando y análisis fijado

Para cada horizonte h en {4, 8}, semilla s y partida de val g:

1. calcular el acierto de `action` sobre el subconjunto `event` definido por el evaluador E1, agregando ambos
   puertos dentro de la partida;
2. formar la diferencia pareada
   `d[s,g,h] = acc(prereg16+items) - acc(prereg)`;
3. promediar primero las seis partidas dentro de cada semilla y después las tres semillas con peso igual.

Se reportan los 18 pares por horizonte, el delta por semilla y el delta medio. El intervalo principal es un
bootstrap pareado de 10.000 réplicas por clúster de partida, semilla 20261121: el mismo remuestreo conserva ambos
brazos, los dos horizontes y las tres semillas dentro de cada partida. Como h=4 y h=8 son co-primarias, se dan
IC97,5 % por horizonte (Bonferroni, cobertura familiar 95 %) y, de forma descriptiva, IC95 %. Sensibilidad:
bootstrap jerárquico que remuestrea pares de semillas y partidas.

La hipótesis queda apoyada exploratoriamente solo si ambos deltas son positivos y ambos IC97,5 % excluyen cero.
No superar este criterio no prueba equivalencia ni ausencia de efecto, dada la potencia limitada de seis partidas.

## Secundarias y costes

- Acierto `action` en `all`, `event_committed` y `event_decision`; NLL de action; MAE de continuos.
- Resultados por puerto y partida para detectar heterogeneidad.
- Parámetros, tiempo por paso, muestras/s, VRAM, RSS y tiempo de evaluación por semilla/brazo.
- `I_human` puede informarse como secundaria solo si se evalúa simétricamente; no reemplaza la primaria oracle.

## Limitaciones declaradas de antemano

- W0-S-direct ve mandos oracle futuros y predice horizontes en una pasada; no prueba rollout cerrado, modelo de
  rival ni utilidad en juego.
- La comparación conjunta `prereg16 + items` no separa el efecto de atención temporal del de proyectiles.
- 300 pasos, 20/6 partidas y `anchor_stride=4` verifican señal y arquitectura; no estiman rendimiento final.
- La receta formal sigue siendo la del preregistro sellado. Este diagnóstico no autoriza ajustar umbrales ni
  elegir arquitectura para G1 mirando estas seis partidas.
