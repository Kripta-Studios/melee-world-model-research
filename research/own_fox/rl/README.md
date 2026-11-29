# Refuerzo propio de Fox

## Resultado y alcance

La vía ejecutable es **BC propia aleatoria → PPO con interacciones reales de
`melee-sim-light`**, usando sin conversión el checkpoint y el códec de
`train/meleebot`. `ppo_cpu_pilot.py` realiza uno o dos pasos de PPO en CPU,
obliga a que ambos jugadores sean Fox, mantiene congelada una copia del BC como
oponente y ancla KL, y escribe una copia RL distinta. El piloto prueba el cableado;
no mide fuerza.

No sirve ejecutar sin cambios el PPO propio de upstream: en la revisión
`b905644c...` fija `YOSHI` tanto para el learner como para el matchup. Este
piloto fija `fox = CHARACTERS.index("FOX")`, configura `(fox, fox)`, pasa al
learner el lado 0 (`frames[:,0]`, `env.chars`) y al rival el lado 1
(`frames[:,1]`, `env.chars[:,::-1]`). El mando objetivo es el que muestreó cada
una de las cuatro cabezas del learner, no el del rival.

## Contrato con `train`

- Entrada esperada: `research/own_fox/train/weights/step1000.pt`, release
  saneada en formato `meleebot.model.save`, con `config` y `state`. Su SHA-256
  es `899dae3d...8b94`; su estado (`115c8e10...2e50`) es idéntico al raw
  `c67a2d44...bfbe`, que sólo se conserva como procedencia privada.
- Configuración obligatoria: `pos=rope`, `features=v1`; el contexto se lee del
  propio checkpoint. Las cuatro cabezas son `shoulder`, `cstick`, `stick` y
  `buttons`.
- Salida: `RUN_DIR/rl_last.pt`, nunca el fichero BC. Si `RUN_DIR` ya existe, el
  programa falla cerrado.
- El manifest registra SHA-256 del BC, semilla, fuente, entorno, rival y receta.
  `result.json` sólo se crea si el hash del estado cambia y la diferencia máxima
  de parámetros es no nula. Vuelve a calcular el hash del BC al terminar.

## Piloto CPU en el Mac

No se debe lanzar mientras el BC use MPS ni mientras Dolphin esté activo. El
comando limita PyTorch a dos hilos y no solicita CUDA/MPS:

```bash
cd /ruta/melee-world-model-research
python research/own_fox/rl/ppo_cpu_pilot.py \
  research/own_fox/train/weights/step1000.pt \
  research/own_fox/rl/run_cpu_pilot_s37001 \
  --source /ruta/melee-llm \
  --steps 1 --envs 2 --unroll 128 --threads 2 \
  --lr 1e-5 --seed 37001
```

Dependencias reales: la instalación de `train/meleebot` y `melee-sim-light`,
incluidos sus datos físicos (`MSL_DATA_DIR`). No hay entorno sintético ni
recompensa sustitutiva. El entorno es `meleebot.rl.env.SelfPlay`; la recompensa
ya existente es stocks tomados menos perdidos, más `0.01` por diferencial de
daño. Cada paso recoge `context + unroll` frames por lane: el contexto sólo
calienta la atención y el tramo posterior entra en PPO.

Un resultado válido exige simultáneamente:

1. `result.json.status == "PASS"`, `policy_changed == true`;
2. hash de entrada idéntico antes y después;
3. checkpoint de salida con hash distinto;
4. `rl.jsonl` con `reward_*`, `entropy_before/after`, `kl_ref`, `kl_step`,
   `grad_norm` y `guarded=false`;
5. `kl_step <= 0.005`. Si lo excede, se restauran los pesos y el piloto falla.

Que `reward_sum` sea cero no invalida por sí solo el cableado, pero impide usar
ese paso como evidencia útil de aprendizaje por recompensa. En tal caso se
amplía el rollout en una ejecución nueva, no se inventa shaping.

## Qué es cada etapa

| Etapa | Datos/señal | Cambia pesos por | Papel aquí |
|---|---|---|---|
| BC desde cero | replays humanos train/val autorizados | NLL de los mandos reales | crea el checkpoint propio; ninguna pesa viene de Faynt |
| Distillation | distribuciones de un teacher + mandos grabados | NLL + KL teacher→student | **no usada**; Faynt-10M Expert sí la usa desde el 75M |
| PPO/RL | trayectorias nuevas del simulador y reward | ventaja on-policy + correa KL | esta etapa; el teacher sólo regulariza y juega de rival |
| Reset entre runs | ninguna señal nueva | reinicio de optimizadores, no de política | Faynt conserva pesos/valor en su leash run y reinicia optimizadores; no equivale a «desde cero» |

La KL al BC durante PPO no convierte el procedimiento en distillation: no hay
dataset de frames etiquetado por un teacher ni se intenta reproducir al teacher
como objetivo principal. Es una correa contra deriva durante aprendizaje por
reward.

## De piloto a entrenamiento

Sólo después del PASS se escala con el mismo simulador: snapshots del learner,
mezcla de rival BC congelado y self-play, semillas independientes y checkpoints
periódicos. `lr=1e-5` es el punto de partida porque E37 observó que `1e-4`
producía KL 0.02–0.04 y todas las actualizaciones eran deshechas por el guard
0.005; esto es una observación sobre aquel modelo/run, no una garantía para Fox.

La evaluación causal se hace aparte con BC y RL congelados, mismas semillas,
stages, puertos, timing y rivales no usados para seleccionar el checkpoint. Un
hash distinto y mejores rewards de entrenamiento sólo demuestran actualización,
no fuerza. No se selecciona ningún checkpoint con el panel final.

## Fuentes primarias fijadas

- [Faynt, secciones 4.3–4.4](https://arxiv.org/abs/2610.02144): separa
  curriculum, distillation y PPO; define reward, objetivo y correa KL.
- [Faynt-10M-Arena](https://huggingface.co/frisson-labs/Faynt-10M-Arena):
  linaje Base → Expert → Arena, hashes y alcance Fox-only del RL.
- [melee-llm E37 @ `b905644c`](https://github.com/mateo19182/melee-llm/blob/b905644c2770c343d8b46801e06836c497eca3cd/docs/experiments/E37-own-rl-12.md):
  guard KL y fallo documentado de `lr=1e-4`.
- [PPO propio de melee-llm @ `b905644c`](https://github.com/mateo19182/melee-llm/blob/b905644c2770c343d8b46801e06836c497eca3cd/train/meleebot/rl/ppo.py)
  y [entorno real](https://github.com/mateo19182/melee-llm/blob/b905644c2770c343d8b46801e06836c497eca3cd/train/meleebot/rl/env.py):
  ABI, actor, simulador, reward y formato de checkpoint usados aquí.

Snapshot local que consume `train`: commit
`f274f930508af32498912d4583ed6040c7d196b9`. Los cinco ficheros ABI/RL no
cambian entre esa revisión y `b905644c`, que se usa para la evidencia posterior
de E37.
SHA-256: `model.py` `af3d25b0...8b717e`; `features.py`
`5ad11595...8a1d9`; `rl/env.py` `120dc8e8...9e00a`; `rl/policy.py`
`42de55e0...eea7`; `rl/ppo.py` `ab616bab...3788`.

## Verificaciones locales

```bash
python -m py_compile research/own_fox/rl/ppo_cpu_pilot.py
cd research/own_fox/rl && python -m unittest -v test_pilot_math.py
ruff check ppo_cpu_pilot.py test_pilot_math.py
```

Las pruebas cubren KL idéntica, entropía finita, corte de atención entre partidas
y corte de bootstrap en terminal.

### Piloto integral del 29-11-2026

La primera búsqueda usó una ruta de datos equivocada y quedó bloqueada antes de
crear rollouts (cero pasos). Se localizó después la extracción privada que ya
había usado E2 y se ejecutó el release BC saneado en el Mac, CPU y dos hilos.

El resultado conservado es `run_s37003_u2048_clean`: un paso PPO, dos entornos,
4.096 frames activos y reward real acumulado `5,06254`. `kl_step=0,000858` quedó
por debajo del guard `0,005`; entropía `2,07997 → 2,07278`; diferencia máxima de
parámetro `1,00136e-5`. El estado cambió de `115c8e10...2e50` a
`c9ba46ae...1b1` y el BC siguió en `899dae3d...8b94`. El checkpoint RL público
es `rl_last.pt`, SHA-256 `33941430...5131`. No se inició Dolphin, MPS ni GPU
nube. Esto acredita la actualización PPO con señal de simulador, no fuerza.

### Evaluación emparejada separada

`eval_protocol.json` congeló 16 semillas nuevas (`38100..38115`), dos juegos por
semilla con puertos invertidos, mismo escenario y semilla del simulador dentro del par y 1.200 frames
por juego. El protocolo no verificó que cada política consumiera la misma secuencia aleatoria para muestrear mandos al cambiar de puerto. El primer intento quedó preservado en
`paired_eval_failed_inputs.json`: una copia por indexado avanzado de NumPy
impidió que los mandos llegaran al simulador. La causa y única corrección están
predeclaradas en `eval_protocol_amendment.json`.

El rerun válido (`paired_eval.json`, SHA-256 `0f8ada16...bf16`) produjo 32/32
trayectorias distintas y descartó inmovilidad: tasa de mando no neutral
`0,770` RL frente a `0,763` BC y tasa de cambio `0,529` frente a `0,523`. El
candidato puntuó **15/32** (11 victorias, 13 derrotas, 8 empates), margen medio
de stocks `−0,03125` y margen de daño `+1,2268`.

No hay evidencia de mejora: score y stocks son puntualmente peores y el bloque
es corto, estocástico y sólo de simulador. Por eso no se promovió el candidato
ni se lanzó una continuación de decenas de updates. Antes de escalar hacen
falta un protocolo de entrenamiento de varias semillas, value warm-up y pool de
rivales/snapshots, seguido de partidas completas no usadas para selección.
