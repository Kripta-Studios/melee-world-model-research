# Fox mirror: selector causal `risk1`

Este piloto compara un único cambio sobre el Faynt-10M-Arena público: después de que Faynt proponga el mando del
frame actual y antes de la cola normal de mando, `risk1` veta únicamente una dirección exterior en posiciones de
riesgo. No lee frames futuros, memoria ni logits del rival.

- Fuera del escenario (`not on_ground`, `y < 0`, `abs(x) >= 55`), una propuesta exterior se dirige hacia el centro
  y se neutraliza el C-stick; conserva eje vertical, shoulder y botones.
- En suelo, con `percent >= 110` y `abs(x) >= 55`, una propuesta exterior neutraliza ambos sticks; conserva botones.
- En cualquier otro estado, la propuesta de Faynt pasa sin cambios.

Implementación reversible: `ops/wsl/faynt_tactical_override.py`; entrada de granja:
`ops/wsl/run_faynt_tactical.py`. El spec candidato es `faynt:10M-Arena,tactical=risk1/FOX`; el comparador congelado
es exactamente `faynt:10M-Arena/FOX`. Ambas políticas usan temperatura predeterminada 1.0.

## Diseño

La campaña principal usa 48 seeds consecutivas 12000–12047, un juego por lane, UCF activado y las cuatro celdas
`BATTLEFIELD|FINAL_DESTINATION × P1|P2` con 12 juegos por celda. El candidato siempre es `a`. El preflight
`research/fox_bench/preflight.py` parsea el argv real, impide cambiar el orden de las políticas, UCF, temperatura o
el diseño y compara el SHA-256 del `model.safetensors` real con `ops/route_lock.json`. Escribe hashes de modelo,
lock, selector, runner, scorer y su propio código antes de jugar. `score.py` rechaza raws incompletos o
desbalanceados.

Los raws permanecen fuera del repositorio:

- Smoke balanceado: `/home/alvaro/melee-data/fox_bench/risk1_smoke_s11996_n4`
- Campaña principal: `/home/alvaro/melee-data/fox_bench/risk1_s12000_n48`

## Smoke cerrado

Seeds 11996–11999: 3–1, score 0.75, margen medio +0.75 stocks, sin timeouts. Las cuatro celdas tuvieron un juego.
El selector intervino 36 veces en 46 133 frames (0.078 %), todas `offstage_inward`; este n=4 comprueba el arnés,
no demuestra superioridad.

## Cohorte principal cerrada

Seeds 12000–12047: 28–20, score 0.5833, margen medio +0.479 stocks y cero timeouts. El scorer confirmó 12 juegos
en cada celda. Por celda: BF/P1 7–5, BF/P2 9–3, FD/P1 8–4 y FD/P2 4–8. Hubo 512 intervenciones en 731 311
frames (0.070 %): 467 `offstage_inward` y 45 `high_percent_edge`.

Es evidencia local prometedora, no confirmación estadística: para 28/48, el p exacto binomial unilateral contra
0.5 es 0.156 (bilateral simétrico 0.312); el IC normal aproximado del margen de stocks es [-0.036, 0.995]. Una
confirmación independiente de 192 partidas fue asignada fuera de esta campaña, así que no se duplicó otra cohorte
WSL. Los `results.jsonl`, métricas, recursos, preflight y scores reproducibles se conservan en los dos
subdirectorios de esta carpeta; sus raws WSL originales no se modificaron.
