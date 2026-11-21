# Contrato propuesto: predictibilidad reducida con dos encoders

Estado: **PROPUESTO, NO SELLADO, PROHIBIDO EJECUTAR GPU**. Este contrato solo se activa cuando exista
`seal.json` con el commit y los SHA-256 exactos de este documento, `contract.json`, las configuraciones y el código
permitido. Hasta entonces no se lanza recalibración ni entrenamiento.

## Pregunta y alcance

Comparar en **train/val únicamente** el encoder base `prereg` frente a la intervención conjunta
`prereg16+items` en tres familias de predictibilidad: q, W0-S-AR y W1-L. No se intenta separar el efecto de la
arquitectura del efecto de añadir proyectiles.

La enmienda conserva cinco semillas pero reduce cada entrenamiento a 5.000.192 muestras (4.883 pasos × batch
1.024). No es una ejecución de las puertas G1 originales: omite W0-S-anc, G1-rep/E0b, E1b y los descriptivos al
30 %, y usa una décima parte de las 50 M muestras originales. Sus conclusiones se limitan a selección y diagnóstico
en val.

No se abre, construye ni evalúa ningún holdout/test. Una evaluación independiente posterior requeriría otra
aprobación, un plan específico previo a abrir el holdout, modelos y multiplicidad congelados y un sello nuevo.

## Datos y brazos

- Caché común: `D:/melee-data/cache/e1_v1_trval`, 2.199 partidas train, 333 val, 0 test; `index.json`
  `9100d56521b025772fe658bbf3982e58ab223b96d05998dc356948774be17de6` y `vocab.json`
  `ff273845cdd352be7ed9de93c6d3df6ae918095a5fae6e189dcdc3c0c39ddd4c`.
- Alternativa: sidecar alineado `D:/melee-data/cache/e1_v1_trval_items/projectiles.npy`, forma
  `[24753258,4,7]`, SHA-256 `555ff48893706988a441fb04f91e3753cd20fdc3b9e782d65f0eb88ba9300a2a`.
- Base: `enc_kind=prereg`, sin leer sidecar. Alternativa: `enc_kind=prereg16`, sidecar obligatorio y validado
  contra `(sha1, split, start, n)` de la caché base.
- Familias `q`, `w0s_ar` y `w1l`; semillas 0, 1, 2, 3 y 4 en ambos brazos. Son 30 entrenamientos principales.
- Batch 1.024, 4.883 pasos, FP32, TF32 apagado, SDPA MATH, mismo optimizador/scheduler, H=16, k=4 y
  `anchor_stride=4`. W0 usa rollout AR de 8 pasos y rho 0,5. W1 usa `ar_blocks=2`, SIGReg lambda 0,09,
  1.024 proyecciones y SADL apagado.
- Se conserva por run el checkpoint de menor pérdida de objetivo en val, evaluada cada 10 % de los pasos. No se
  seleccionan arquitectura, semilla, horizonte ni métrica durante la campaña.

## Soporte que falta y fase cero

El código actual solo habilita `prereg16` para q y el diagnóstico `w0s_direct`. **W0-S-AR y W1-L alternativos,
así como la carga de sus encoders en BC/q/Vhat, no están implementados ni validados.** Antes de GPU se permite
únicamente:

1. habilitar `prereg16` en W0-S-AR, W1-L, BC y Vhat sin cambiar sus objetivos;
2. crear configuraciones alternativas explícitas para W0-S-AR y W1-L;
3. asegurar que cada batch alternativo anexa el sidecar y que la carga congelada es estricta;
4. añadir pruebas CPU de formas, causalidad, rollout W0, W1 `ar_blocks`+SIGReg, un paso finito de cada brazo,
   carga congelada BC/q/Vhat y rechazo si falta o no coincide el sidecar;
5. registrar por partida la clase categórica de acción directamente desde logits para W0 y W1, conservando
   OTHER/UNK como predicción (sin sustituirla por la acción anterior), y asegurar NLL de acción en eventos.

Ninguna otra modificación de modelo, pérdida, datos o métrica está autorizada. Tras las pruebas, el responsable
crea un commit de implementación; `seal.json` debe fijar ese commit y los hashes. Solo entonces puede empezar la
fase GPU. Un fallo de soporte vuelve a fase cero y exige nuevo sello; no se improvisa durante la campaña.

## Orden de ejecución

1. **Recalibración alternativa:** q, W0-S-AR y W1-L `prereg16+items`, semilla 0, 2.000 pasos, batch 1.024,
   `--no-eval`, FP32/MATH. No se reutilizan como runs principales.
2. Recalcular el presupuesto con segundos/muestra observados, tiempo de proceso completo y límite superior térmico.
   Si el total proyectado supera 75 h-GPU, la campaña no arranca.
3. Entrenar las parejas por semilla. Para equilibrar deriva térmica, en semillas pares se ejecuta base→alternativa
   y en impares alternativa→base, siempre q→W0→W1. Cada pareja debe cerrarse antes de avanzar de semilla.
4. Entrenar, con encoder congelado y carga estricta, BC, q y Vhat a 4.883 pasos sobre cada uno de los cuatro
   encoders resultantes (W0/W1 × base/alternativa), semillas emparejadas: 60 runs de cabeza.
5. Controles: BC E0 extremo a extremo ×5 y E-rand de cada arquitectura con BC/q/Vhat ×5 (30 runs E-rand). Los suelos marginal, persistencia,
   `cond_act`, `cond_act_prev`, velocidad constante y acciones barajadas son CPU.
6. Evaluar todos los checkpoints congelados sobre las mismas 333 partidas de val. No acceder a otro split.

Un fallo técnico permite como máximo un reintento idéntico, documentado y enlazado al intento original. No hay
reintentos por resultado. OOM, NaN o un segundo fallo detienen esa familia y requieren adjudicación; no se cambia
batch, precisión ni hiperparámetros.

## Estimandos y métricas prespecificadas

Todas las diferencias son `prereg16+items − prereg`; negativo favorece a la alternativa. Por partida se promedian
frames válidos. Si una celda juego×horizonte tiene cero eventos, se excluye solo esa celda y se conserva exactamente
el mismo conjunto válido para ambos brazos. Se promedian primero los horizontes disponibles dentro de
juego×semilla, luego las semillas disponibles dentro del juego y finalmente los juegos con peso igual.

Familia primaria de tres hipótesis:

1. **q:** NLL total del mando rival en I_full = suma de NLL de 8 bits de botones + stick + C-stick, media de
   h=7 y h=13, subconjunto `all`.
2. **W0-S-AR:** error `1−accuracy` de la clase action directa (antes de reconstruir la fila), I_full, `oracle_u`, subconjunto `event`, media de
   h=4 y h=8, ambos puertos.
3. **W1-L:** error de la clase action directa del decodificador (sin fallback de OTHER), I_full, `oracle_u`,
   `event`, media h=4/h=8, ambos puertos.

Para cada escalar se reporta el efecto por semilla y partida. El IC principal es bootstrap pareado y clusterizado
por partida con 10.000 réplicas y semilla 20261121; cada juego arrastra sus cinco pares de semillas y cada réplica
reutiliza los mismos índices para brazos, horizontes y familias. Se añade sensibilidad jerárquica remuestreando
semillas emparejadas. El valor p bilateral se obtiene aplicando la permutación de signo al delta medio de cada juego
(nunca a 30 observaciones juego×semilla), 100.000 réplicas, semilla 20261121. Se aplica Holm a las
tres hipótesis con FWER 0,05. Solo se declara superioridad si el efecto tiene la dirección favorable, el IC95
no ajustado excluye 0 y el p ajustado de Holm es <0,05; en otro caso es inconcluso. No existe margen de
equivalencia ni umbral de puerta.

Secundarias, sin cambiar la conclusión primaria: cada horizonte por separado; I_human; NLL de acción por evento;
W0 `present_q` usando q de la misma arquitectura y semilla; MAE de posición; W1 MSE latente y pérdida/decodificación
de val; BC/q/Vhat congeladas; geometría; coste, VRAM y throughput. Las seis comparaciones de transferencia
(3 tareas × W0/W1) usan Holm dentro de una familia secundaria separada. Si una métrica no existe por partida se
etiqueta descriptiva y no recibe IC inferencial.

## Presupuesto y paradas

Las tasas iniciales de la arquitectura base son REP de CAL-01 en la caché completa: W0 608 muestras/s y W1
1.274 muestras/s; q usa 6.467 muestras/s de una CAL térmicamente inestable. Aplicarlas a `prereg16+items` es EST
hasta la recalibración. Las cabezas, controles y evaluación también son EST.

| Partida | Horas iniciales |
|---|---:|
| 10 W0 × 5.000.192 / 608 | 22,85 |
| 10 W1 × 5.000.192 / 1.274 | 10,90 |
| 10 q × 5.000.192 / 6.467 | 2,15 |
| Recalibración alternativa q/W0/W1 | 1,50 EST |
| 60 cabezas congeladas | 7,60 EST |
| E0 y E-rand de ambas arquitecturas | 4,60 EST |
| Evaluación/bootstrap reservados | 8,00 |
| Fallos/térmica reservados | 8,00 |
| GPU ya comprometida, cota conservadora al redactar | 3,30 |
| **Total inicial** | **68,90** |

El ledger autoritativo es `evidence/E1/compute_log.jsonl` y cuenta el tiempo de reloj completo de todo proceso que
ocupe GPU, incluidos calibraciones, abortos y reintentos. Tras cada proceso se recalculan: horas acumuladas,
restante por throughput observado y reservas no gastadas.

- **Stop de proyección 75 h:** no se lanza la campaña tras recalibrar, ni el siguiente proceso durante ella, si
  la proyección de finalización supera 75 h. Si el acumulado alcanza 75 h, no se lanza otro proceso.
- **Tope absoluto 80 h:** nunca se lanza un proceso cuyo límite superior pueda cruzar 80 h. Una anomalía en curso
  se detiene en el siguiente checkpoint seguro antes del tope y se registra como parcial, nunca como resultado.
- Las reservas no se convierten en más muestras o brazos. No se atribuye ahorro a BF16; este contrato fija FP32.
- El presupuesto se calcula en muestras/segundo y tiempo monótono/CUDA, no desde la hora civil. Se registran GPU,
  driver, temperaturas, thermal slowdown, VRAM y tiempo completo. Antes de cada run no debe existir otro proceso
  E1, debe haber VRAM suficiente y no debe estar activo thermal slowdown; si no, se espera sin consumir GPU.

Cada run conserva comando, hashes de código/config/caché/sidecar, seed, arquitectura, pasos/muestras, tiempos,
temperatura, VRAM, estado y relación `retry_of`. Todo agregado conserva los hashes de sus inputs.

`seal.json` debe tener `schema="E1-reduced-predictability-seal-v1"`, `status="SEALED"`, `git_commit`,
`code_sha256`, `sealed_utc`, `authorized_by`, `cpu_validation` y un objeto `files` que mapee cada ruta relativa
usada a su SHA-256. El runner falla cerrado si falta un campo, ruta o coincidencia.

## Interpretación permitida

El resultado responde cuál de las dos intervenciones ofrece mejor predictibilidad en esta cohorte train/val y
presupuesto reducido. No decide G1-dyn, G1-q, G1-jepa ni G1-rep, no autoriza E3, no es evidencia independiente y
no generaliza a 50 M muestras. Cualquier apertura de holdout o cambio del contrato requiere una decisión y sello
nuevos antes de observar esos datos.
