# Proyección histórica del estudio E1 original

Este artefacto conserva la comparación de presupuesto generada el 21-11-2026 a las 18:40 para el preregistro
original de un encoder, 50 M de muestras y el recorte prespecificado a 30 M. **No gobierna la enmienda reducida**;
el stop actual lo decide `COST_VIABILITY.md`. `BUDGET_PROJECTION.md` resume el proxy reducido.

## Escenarios conservados

En el corte histórico había 1,58 h observadas, 103 runs fijos y 2 condicionales.

| Escenario histórico | Restante | Total conocido | ≤70 h | ≤80 h |
|---|---:|---:|:---:|:---:|
| Plan fijo (anc 3, incluye 30 %) | 345,50 h | 347,08 h | no | no |
| Si anc gana (+2 semillas) | 351,22 h | 352,80 h | no | no |
| Sin 30 %, anc exploratorio (3) | 310,25 h | 311,83 h | no | no |
| Anterior + modelos 50 M→30 M | 197,48 h | 199,06 h | no | no |

El plan fijo histórico distribuía el restante como calibration 13,65 h, core 101,35 h, jepa 52,34 h, anc 8,59 h,
policy 1,60 h, rep 129,11 h, descriptivo 30 % 35,25 h y descriptivo 3,62 h. W0/W1 aún usaban humo 20/6;
solo q tenía CAL completa. También faltaban evaluación final/test, bootstrap, E1b, reintentos y registros sin tiempo.

## Actualización de inputs medida, sin reescribir el escenario histórico

Los REP FP32 posteriores, usando `timing.json.total_seconds/step` y 48.828 pasos, son:

| Familia | base histórica | REP posterior | cambio |
|---|---:|---:|---:|
| q | 2,15 h/50 M (train-only) | 2,29 h/50 M (proceso total) | base distinta |
| W0-S-AR | 18,12 h/50 M (humo) | 22,95 h/50 M | +26,6 % |
| W1-L | 8,95 h/50 M (humo) | 11,47 h/50 M | +28,1 % |

Por tanto, el escenario original ya inviable no mejora con los REP; recalcular cada uno de sus 103 runs sería una
nueva proyección, no una restauración del corte histórico. BF16 tampoco aporta un recorte válido: fue más lento en
W0, W1 y q y alteró gravemente la optimización en las cuatro familias medidas.

Fuentes actuales: `CAL01_W0_W1_BF16.json`, `cal01_q_provisional.json` y `compute_log.jsonl`.
