# Protocolo previo: evaluación exploratoria de checkpoints CAL pagados

Estado: **FIJADO ANTES DE COPIAR CHECKPOINTS O LEER MÉTRICAS**. Esta evaluación no modifica el contrato sellado,
no selecciona modelos y no constituye evidencia confirmatoria. Solo usa train/val; holdout/test está prohibido.

## Artefactos y alcance

Se evaluarán exactamente los seis runs `profile_4090_{q,w0s_ar,w1l}_{prereg_base,prereg16_items}_s0`. Del Pod se
copiarán únicamente `ckpt.pt`, `config.json` y `timing.json` desde `/workspace/runs/e1/profile_*` a
`D:/melee-data/runpod_cal_checkpoint/<run>/`. Cada archivo conservará tamaño y SHA-256 local. No se copiarán logs
ni métricas remotas, no se subirá nada y no se escribirá en el Pod.

Compatibilidad requerida antes de inferencia: `arm`, `enc_kind`, seed 0, pasos 2.000, batch 1.024, FP32, MATH,
TF32 apagado, lista exacta train/val y shapes/keys estrictos del checkpoint. Un mismatch se reporta y detiene el
par afectado; no se adapta el checkpoint.

## Subconjunto val fijado

De las 333 partidas val de `D:/melee-data/cache/e1_v1_trval/index.json`, se ordenan por
`SHA256("E1-cal-exploratory-v1|" + sha1)` y se toman las primeras 24. Lista exacta:

```
f8511401cb79055777100f731908e6586f56c52e
a2dfc7d9deab9c82b3aeae5512ef457a1929292f
acbd55f1309758d892662d9070b58db7c6c46022
3bc53fe5b19a5ac747a72e60cbc793934d7e132e
e63e76ce2afeaf9692d3629faffeca2cc3bea406
e2e0cb5134a7b3cbc2b7eb918440437b2bac259b
09d708b748d95710b7a7933419548860592fc354
b1c2bc7d18906a30e87e4d4ae5a83bb9c5ebfdde
ef4a8bf9d73c4525b6fde27691ca104bde6da351
c76413647a00ba639db86ade557dee1d0e471ddd
85564c4c94f4426252787e9d56a749b694135b24
09cb62539ca0df711a4d65a8226d2f564cc1a842
cadb864814456ff6b60db1cc8f0de3eec777d5dd
250e5fb952eff5b0207338e3310fa4b3946efd1c
60fa6a5efe50c5c526087655218e61b9c8100e41
888989440078c4d09bad36b0175b5b81c0d94032
64451d392e5faea005754445e0de9b65bd9fdb94
9fb8ee0d9eb17869f05d536286e93c7a88d4a1d8
c7380eb9dfcefc6bc86a547e23bed3e03b361c0f
2dd43cd24c438cc926ee4376fa05a5996ae0cab9
86e7d497dc0a871af0a41cd2845f325d2b273d54
0b585caac786621e8183ac0abbb377642a1b6fdb
f39118eea93f1576d130e14a8ae7dea260cc1e7a
5be3763231e28622c6ee0eb9b6efb536e4ab66c4
```

Por partida se consideran frames `f` con historia H=16 y verdad disponible hasta h=13. Se ordenan por
`SHA256("E1-cal-anchor-v1|" + sha1 + "|" + str(f))` y se toman exactamente 256. Así hay 6.144 anclas comunes por
run. Los mismos índices, perspectivas, targets y máscaras de evento se reutilizan en base/alternativa y familias.

## Métricas fijadas

- q, I_full: NLL completo del mando rival, suma de BCE de 8 botones + CE stick + CE c-stick, h7/h13. Se evalúan
  ambos puertos y se promedian primero puertos/anclas, luego horizontes y finalmente partidas con peso igual.
- W0-S-AR, `oracle_u`: accuracy directa de `argmax(logits)` y NLL de action en eventos, h4/h8, ambos puertos. OTHER
  permanece como clase; nunca se reconstruye como acción previa para accuracy.
- W1-L, `oracle_u`: las mismas métricas de action desde el decoder en eventos h4/h8. El rollout recibe solo historia
  y mandos oracle; la observación futura se usa exclusivamente como target.
- Secundaria condicional W0 `present_q`: q de la misma arquitectura, K=8, RNG 20261121. Se ejecuta solo si las
  métricas núcleo terminan en ≤20 minutos y quedan ≥8 minutos del límite local de 30; si no, se marca omitida por
  presupuesto antes de inspeccionar sus resultados.

Se reportan valores por partida, deltas pareados `prereg16_items - prereg_base`, media de juegos e IC bootstrap
descriptivo 95% por partida (10.000 réplicas, seed 20261121). Con una semilla no se calculan p-valores, Holm ni
conclusiones de superioridad; todo resultado se etiqueta exploratorio.

## Coste de inferencia y paradas

Se registran tiempo total y por familia, forwards/s, anclas/s, pico VRAM/RSS, dispositivo, versión Torch y coste
facturable local (0 USD). Máximo 30 minutos de proceso de evaluación; 1-2 hilos CPU. La GPU local solo se usa cuando
pipeline confirma que CAL terminó. OOM, incompatibilidad estricta, NaN o llegada al límite detienen la evaluación;
no se cambia batch, métrica, muestra ni checkpoint tras observar resultados.
