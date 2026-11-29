# Política humana pequeña para contacto de Fox

Piloto de imitación sobre replays humanos Fox–Fox autorizados. Aprende una decisión discreta al entrar en
alcance y la convierte en una macro de mando de cuatro frames. No reutiliza pesos de Faynt ni consulta la
reserva test.

## Resultado

Se seleccionaron de forma determinista las primeras 256 partidas train y 64 partidas val del corpus canónico
de 2.199/333, siempre con las dos perspectivas y sin partir una partida entre splits. La extracción produjo
379.208 ejemplos train y 293.026 val a distancia <=45. Para el piloto rápido, el ajuste usó una muestra
determinista de 100.000 ejemplos train y evaluó los 293.026 ejemplos val completos.

La red tiene 14.796 parámetros. En val obtuvo 61,91 % de acierto de macro y 51,70 % en frames donde cambió
el mando físico. Repetir la macro anterior obtuvo 87,55 % y 72,25 %, respectivamente. Por tanto, el piloto es
**NO-GO como sustituto del baseline persistente**. Sí demuestra el camino de datos, produce comandos diversos
y deja un brazo ejecutable para una prueba exploratoria de integración en Dolphin; no se presenta como mejora.

El desglose de macro por resultado futuro fue: `NO_TOUCH` 58,35 %, `WHIFF` 73,94 %, `TOUCH` 62,29 % y
`PUNISH_CONTEXT` 62,67 %. `PUNISH_CONTEXT` significa que aumentó el daño rival dentro de 12 frames cuando el
rival ya tenía hitstun; es un proxy conservador de continuación/castigo, no una anotación humana de punish.
Los cuatro resultados son una cabeza auxiliar; nunca se realimentan a la acción.

La RTX 5070 Ti local estaba compartida y el MLP quedó infrautilizado. Se abortaron dos intentos sin checkpoint
y el run publicado se entrenó en CPU durante 35,0 s. No hubo cloud ni push.

## ABI de arena

[`weights/abi.json`](weights/abi.json) define una entrada `float32[1,44]`, en el orden de
`FEATURE_NAMES`, y dos salidas: logits de ocho macros y logits de cuatro resultados. El archivo ejecutable es
[`weights/contact_policy.ts`](weights/contact_policy.ts). `decode_macro()` refleja el eje X hacia el rival y
devuelve cuatro mandos. El adaptador en vivo debe mantener la cola, vaciarla si retrocede `gs.frame` y emitir
`WAIT` fuera de 45 unidades.

La implementación lista para el arnés es
`HumanDolphinPolicy(weights, port, opponent_port, device="cpu", threads=1)` en
[`dolphin_adapter.py`](dolphin_adapter.py). `act(gs)` devuelve el mando packed de libmelee y `telemetry()`
expone decisiones, frames en cola, resets y activaciones del gate de rango.

Macros: `WAIT`, `APPROACH`, `RETREAT`, `ATTACK`, `SPECIAL`, `SHIELD`, `JUMP`, `GRAB`.

## Reproducción

Con Python 3.14.2, PyTorch 2.10.0+cu128 y NumPy 2.3.5:

```powershell
$DATASET = Join-Path $env:MELEE_DATA_ROOT "own_fox\stock_full_v1\dataset"
$DERIVED = Join-Path $env:MELEE_DATA_ROOT "fox_contact_human_pilot"
python research/fox_contact/human/build_dataset.py `
  $DATASET $DERIVED `
  --train-games 256 --val-games 64 --stride 2 --cap-per-class 50000
python research/fox_contact/human/train.py `
  (Join-Path $DERIVED "contact_samples.npz") `
  research/fox_contact/human/weights --epochs 4 --batch 32768 --max-train 100000 --device cpu
python research/fox_contact/human/verify_release.py
```

La identidad de los datos, configuración, conteos y métricas están en `data_manifest.json` (fuera de Git,
junto al array derivado) y [`weights/result.json`](weights/result.json). El SHA-256 del array derivado queda
registrado en el resultado, por lo que una reproducción no puede sustituir silenciosamente los ejemplos.
Una segunda ejecución limpia produjo pesos y TorchScript idénticos byte por byte; el recibo está en
[`weights/reproduction.json`](weights/reproduction.json).
