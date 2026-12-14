# Implementación del plan SOTA Melee R3

Horas UTC. Inicio el 13 de diciembre de 2026 a las 01:33:54. Los resultados nuevos de F0 son de desarrollo salvo las réplicas históricas, que son exploratorias. Las comprobaciones de infraestructura y las simulaciones sintéticas no acreditan rendimiento de juego.

## Lectura y revisión previa

Leídos 00 (incluido §6.8), 10, 04, 07, 05, 06, 08, 11, 01, 02, 03 y 09 antes del primer cambio. El usuario delegó expresamente las decisiones en un consejo a las 01:35 UTC y reiteró su instrucción a las 01:36. El consejo incluye la revisión de Astra y dos revisiones de aislamiento y método. Las validaciones delegadas se documentan como tales, sin atribuirles firma humana. Se mantienen los requisitos técnicos, las reservas científicas y el aislamiento de trabajos ajenos. El test E1 sigue cerrado durante todo el ciclo.

### Revisión de Astra de P01–P17

| Parche | Estado en los documentos | Decisión o pendiente |
|---|---|---|
| P01 | Parcial | Una sola pasada de V_b. La cifra histórica D18 se cita sin releer V_b. |
| P02 | Parcial | Registrar y comprobar la base y los enlaces, también DWM_RL_RUNS en rl.py. |
| P03 | Parcial | Declarar controles de otros experimentos antes de los análisis conjuntos. |
| P04 | Resuelto | L2-Z puro y despliegue predicho en dense12 y sparse. |
| P05 | Resuelto | chosen13 exacto y registro físico en dos tiempos. |
| P06 | Resuelto | Cadena de q acotada. Registrar por separado significación y relevancia. |
| P07 | Parcial | Humo 8×8 solo técnico. Grupos y cinta comunes entre IDs comparables. |
| P08 | Resuelto | Banco cruzado por origen. Las secundarias indefinidas quedan fuera de la decisión. |
| P09 | Parcial | Adelantar la rama independiente 05–07 para el cierre de 04. Revisar bloques B48 técnicos, T-D0-01 y revisiones históricas. |
| P10 | Parcial | Comprobar alias s0, fuentes de trazas CQ-full y entrenamientos de réplicas F6-R. |
| P11 | Parcial | Registrar por separado W* si cambia, y fijar la selección de 2b antes de medir. |
| P12 | Parcial | Con H2b, distinguir cierre de las filas de F6-1 y cierre conjunto de Holm. |
| P13 | Parcial | Congelación verificada antes de F6-R, enumerando las réplicas pertinentes. |
| P14 | Parcial | 16000–16295 fuera del canon, denegadas. Cola física 14, lote 15. Abstenerse de R(D) sin A0 del mismo bloque. |
| P15 | Resuelto en presupuestos base | Usar ocho partidas de humo en total según 10 y el presupuesto de 05. |
| P16 | Resuelto | Vigilar también seleccion.json a profundidad 5 bajo J4 y JC. |
| P17 | Resuelto | Separar residuo, especificidad JEPA, campeonato y estabilidad de la receta. |

### Decisiones de F0

- La tabla 00 §6.5 abre 20008–20015 tras T-F0-07. En 04 se prepara la parte sintética y queda pendiente su verificación real hasta completar la rama 01 → 05 → 07. Ninguna tarea dependiente de 04 se inicia mientras falte su aprobación.
- T-REG-04 y T-DET-03 necesitan B48. El consejo coincide en que las ocho semillas de humo no sirven. El intervalo 10000–10047 pertenece solo a T-REG-01. Antes de 14 se fijará una enmienda técnica sin contaminar bloques de evaluación.
- F0a y F0b compartirán F0ab. El emparejamiento entre demoras en F0 se declara explícitamente por contraste. Los demás contrastes conservan design_D. F4b/c/d comparten panel, F3b y F3b-alt comparten bloque y F6-1/2 comparten F6.
- Inicio de fase según 11 §6 mediante find de solo lectura y revisión del consejo desde 00:43 UTC. Registrar los dictámenes al crear el vigilante tras T-F0-01.
- Sin cambios en la granja original, barrido, Mac ni Push-T. No se autoriza gasto, publicación externa ni cambios de Git por esta delegación.

## T-F0-01 · Inicio 01:36:42 UTC

Revisión de partida con git status, git rev-parse HEAD, comprobación de presencia de la variable prohibida, importlib.metadata, free -g, df -h, nvidia-smi, pgrep y find del vigilante. Fork en b35e35e49cd49d50d4a35799e0d5eea9f37c6e3b con seis archivos modificados y cuatro nuevos de neutral2. Cinco procesos de granja ajenos. WSL con 6 GB disponibles, C con 42 GB libres, GPU con 5843 MiB libres. Variable y SDK ausentes. El entorno de Faynt carece de pip y scipy, por lo que la comprobación de distribuciones usa importlib.metadata sin instalar paquetes en la granja. La primera llamada WSL compleja perdió la expansión de variables. Se corrigió enviando el script por stdin.

## T-F0-01 · DONE · 2026-12-13T01:49:36Z · 774 s

`DWM/README.md`, `scripts/{env,check_env,sync_wsl,pull_results,launch_bg,mem_guard,profile_arms,camp}.sh`, `dwm/contract.py`, `dwm/registry/{access,gates,report}.py` (esqueleto), `registry/{tasks.json,task_log.jsonl,access_log.jsonl,arms.json}` `dwm/registry/records.py`, `tools/{snapshot,roadmap}.py`, `pytest.ini`, `.gitignore`, `tests/test_env.py`, `registry/baselines/m_base_tree.json`.

- ``bash "/mnt/c/Users/Álvaro Schwiedop/Desktop/KriptaStudios/melee-world-model-research/research/delay_world_model/scripts/sync_wsl.sh" --snapshot-base && source ~/melee-farm/dwm-code/scripts/env.sh && cd "$DWM" && $PY -c "import dwm.contract as c, dwm.registry.access; print(c.D_TRAIN, c.D_HELD)" && $PY -m pytest tests/test_env.py -q -k "sync_excludes or anthropic"``
- ``for s in scripts/*.sh; do bash -n "$s"; done``
- ``$PY -B tools/roadmap.py --write``
- ``$PY tools/roadmap.py``
- ``bash scripts/mem_guard.sh --jobs 1 --auto``
- ``UV_OFFLINE=1 uv run --no-project --quiet --with onnx --with numpy python -c 'import onnx,numpy; print(onnx.__version__,numpy.__version__)'``
- ``$PY - (tree y sha de base y MD, code_revision)``

Aprobado. 9 pruebas superadas en 18,58 s. D_TRAIN (0, 1, 2, 4, 6, 12) y D_HELD (3, 8, 18). Variable y SDK ausentes. Copia de solo lectura y espejo inicial con los mismos 359 archivos y SHA256 dafec712215472b0659fe9a272ad0e77235a41d4ba68e6148b70afe5384a3f0b. 67 tareas ordenadas. Memoria disponible 5,35 GiB, C libre 41,37 GiB. La caché local de uv contiene onnx 1.23.2 y numpy 2.5.5. El usuario amplió el presupuesto total de RunPod a 22 USD incluyendo almacenamiento. Gasto acumulado 0 USD.

Revisión f44ad083c38d6fc0f68b422d7dcc7e13f3bfcc05d14bb1d8af4391d7cd04830b

## T-F0-02 · DONE · 2026-12-13T01:52:46Z · 189 s

`M/train/farm/{common,phillip,remote,run}.py`, `DWM/tests/test_env.py` `M/train/farm/rl.py`.

- ``cd "$DWM" && $PY -m pytest tests/test_env.py -q -k "not watcher"``
- ``bash scripts/sync_wsl.sh``

Aprobado. 13 pruebas superadas en 34,67 s. Un subproceso real de farm.remote resolvió el código aislado. Se comprobó el PYTHONPATH histórico sin override. El modelo ONNX sintético convertido sin red pasó el verificador de ONNX. La caché vacía falló con el aviso STOP-12. El supervisor de juguete sobrevivió al cierre y rechazó un segundo lanzamiento. La ruta de RL se incluyó según 04 §2.3. Un solo worker por celda DWM según 06 y 08. Las comparaciones científicas históricas quedan en T-F0-14.

Revisión ea757c0bb18c0d0f173ed2847dc655e1a18446085c68238218fb18590ec9f15f

## T-F0-03 · DONE · 2026-12-13T01:58:42Z · 356 s

`M/train/farm/{faynt,run}.py`, `M/train/tests/{conftest,test_delay_queue}.py`, `M/tests/test_neutral2.py` `M/train/farm/{specs,delay}.py`.

- ``cd "$MD" && $PY -m pytest train/tests/test_delay_queue.py tests/test_neutral2.py -q -k "not gate_counts"``
- ``bash scripts/sync_wsl.sh``
- ``pgrep -af '[f]arm[.]run' | cut -c1-105``
- ``free -m``
- ``nvidia-smi --query-gpu=memory.free,utilization.gpu --format=csv``

Aprobado. 43 pruebas superadas en 119,52 s. El consejo amplió la prueba sintética de 11 demoras sin lista explícita a las 19 de 0 a 18. Las 155.496 comparaciones de ambos métodos reales con pasos sintéticos cubrieron 1.364 frames por reinicio, tres reinicios sobre la misma instancia y ambos valores de own. Cola vacía a D0, mandos físicos y lógicos, specs estrictas, T=1, margen de 2 nats y cuatro pruebas de neutral2 existentes en verde. La gramática permite los bits y la campaña exige own=1 salvo controles de F0a. No se habilita el juego emparejado real antes de la guarda y TapeStep de 05–08.

Revisión f87959b3a78295f76a49fb13f8e7c7334baf518bacc2352c12f0042e74523de1

## T-F0-04 · BLOCKED · 2026-12-13T02:02:59Z · 257 s

`M/train/farm/{scripted,run}.py`, `M/train/tests/{conftest,test_fixtures}.py`, `DWM/tests/{conftest,test_fixtures}.py` `dwm/fixtures.py`, `M/pyproject.toml`, `M/tests/test_neutral2.py`. Los artefactos de referencia se escribirán una sola vez cuando se pueda ejecutar la simulación.

- ``bash scripts/sync_wsl.sh``
- ``cd "$MD" && $PY -m pytest train/tests/test_fixtures.py tests/test_neutral2.py -q -m "not sim and not weights and not slow and not data" && cd "$DWM" && $PY -m pytest tests/test_fixtures.py -q -k toy && (if "$PY" -m dwm.registry.runtime; then echo launch-clear; else echo launch-denied; fi)``
- ``bash scripts/sync_wsl.sh``
- ``cd "$MD" && $PY -m pytest train/tests/test_fixtures.py tests/test_neutral2.py -q -m "not sim and not weights and not slow and not data" && cd "$DWM" && $PY -m pytest tests/test_fixtures.py -q -k toy``

Bloqueada para integración. Ocho pruebas sin simulación ni pesos en verde. La primera pasada avisó de dos marcadores nuevos. Registrados en pyproject.toml y segunda pasada limpia en 0,69 y 1,41 s. El control de inicio detectó cinco procesos ajenos y denegó el lanzamiento. 00 §6.5 exige cerrar 07 antes de usar 20008–20015. Se continúa con la rama independiente 05→06/07.

Pendiente de verificar · T-FX-01 y T-REG-02 con SIM y pesos · T-FX-02 con la traza, cinta y metadatos grabados · Falta ejecutar el comando literal íntegro de T-F0-04

Revisión 006303b69e98276c153bb53138a4fb5e094caa7be586d17c76f12a942b2aee54

## T-F0-19 · DONE · 2026-12-13T02:06:59Z · 107 s

`$DWM_CKPT/l0/{w1l_actions_s1.pt,w1l_actions_s1.config.json}` 

- ``mkdir -p $DWM_CKPT/l0 && cp "/mnt/d/melee-data/e1_runs/w1_pair_seed1_local/w1l_seed1_actions_auto_20261129-023407/ckpt.pt" $DWM_CKPT/l0/w1l_actions_s1.pt && cp "/mnt/d/melee-data/e1_runs/w1_pair_seed1_local/w1l_seed1_actions_auto_20261129-023407/config.json" $DWM_CKPT/l0/w1l_actions_s1.config.json && cd "$DWM" && $PY -m dwm.registry.frozen check-file --path $DWM_CKPT/l0/w1l_actions_s1.pt --sha256 20a9335437bd1e3f3e8de802cda888fbb0d4a6d74950dbf00dee16b82d116491``
- ``bash scripts/sync_wsl.sh``
- ``$PY - (comprobar config y SHA256)``
- ``grep -nEH 'class BlockEncoder|enc_kind == "prereg"|NC = 33|elif enc_kind == .prereg.' "$W"/pilot/e1/*.py | head -20``

Aprobado. Copia local de W1-L s1 en l0 verificada con SHA256 20a9335437bd1e3f3e8de802cda888fbb0d4a6d74950dbf00dee16b82d116491. Configuración 75a6168af8a4af19b7ada8aa5c00268538ec1870f02cff660a75a9f2852e4871, enc_kind=prereg (BlockEncoder), NC33, sin sidecar de proyectiles, 594.048 parámetros de encoder, hist=16, d=128, seed=1. Comprobación por metadatos y huellas, sin inferencia.

Revisión 03a5f375cf815a980d7a155a5d4ab89bda1aafd658e6c45e82aeb1ba155944d2

## T-F0-18 · DONE · 2026-12-13T02:09:21Z · 222 s

`$DWM_EXP/F0/MATEO_UPSTREAM.md` `research/plan_sota_melee/01_BENCHMARKS_Y_SOTA.md`, `$G/dwm-data/upstream/melee-llm`.

- ``$PY -m dwm.registry.access open --stop STOP-12 --note "T-F0-18 ..."``
- ``git -C "$M" rev-parse HEAD``
- ``git clone --depth 1 https://github.com/mateo19182/melee-llm "$G/dwm-data/upstream/melee-llm"``
- ``git -C "$U" rev-parse HEAD; git -C "$U" log -1 --format="%h %cs %s"; du -sh "$U"``
- ``sha256sum docs/experiments/E4*.md; cat docs/experiments/E4*.md; diff -q --strip-trailing-cr (por documento)``
- ``git hash-object docs/experiments/E45-own-rl-0-d2.md docs/experiments/E47-own-rl-2.md; git ls-files por extensión de pesos``
- ``git hash-object (seis archivos de granja) y git -C "$M" rev-parse HEAD:ruta``
- ``$PY - (verificar ocho huellas en el informe y la enmienda B3)``

Aprobado. Descarga pública superficial aprobada por delegación según STOP-12, 57 MiB sin submódulos ni LFS. HEAD local b35e35e49cd49d50d4a35799e0d5eea9f37c6e3b y público ad90304efeb48e5d0b52a0fed23ceb0515957e99. Verificados los ocho documentos E40–E47. E45 actualizado y E47 nuevo, objetos Git corroborados con GitHub. E45 D2 paso 150 consigue 32/48 ante la línea Faynt D2 de Mateo y el 170 cae a 17/48. E47 en curso confirma los ciclos de E44. Enmendado B3 en 01. Sin cambios en revisiones de trabajo.

Pendiente de verificar · Pesos privados, comparabilidad del binario y duelo directo

Revisión 03a5f375cf815a980d7a155a5d4ab89bda1aafd658e6c45e82aeb1ba155944d2

## T-F0-05 · DONE · 2026-12-13T02:21:53Z · 1422 s

`dwm/farm/{supervisor,campaign,integrity}.py`, `dwm/eval/prereg.py`, `dwm/registry/{access,frozen,gates,report}.py`, `scripts/camp.sh`, `tests/{test_supervisor,test_registry}.py` `dwm/farm/design.py`, `dwm/registry/{gate_commands.json,runtime.py}`, `tests/conftest.py`, `M/train/farm/run.py`, `experiments/F0/AMENDMENTS.md`.

- ``bash scripts/sync_wsl.sh (en cada iteración)``
- ``$PY -c 'from dwm.registry.gates import commands; print(len(commands()))'``
- ``$PY -m dwm.registry.access check --phase F3a --expect-denied STOP-A``
- ``$PY -m dwm.registry.access check --phase rpar_val --expect-denied STOP-B``
- ``cd "$DWM" && $PY -m pytest tests/test_supervisor.py -q --tb=short (dos ejecuciones)``
- ``cd "$DWM" && $PY -m dwm.registry.gates run G-SUPERVISOR-BASE``
- ``$PY -m pytest tests/test_registry.py -q -k frozen --tb=short``

Aprobado. Primera ejecución de supervisor 22 en verde y 4 fallos por falta de present en el registro del parser. Segunda, 27 en verde y un fallo por el orden de los campos al releer el Markdown. Registrado present sin adelantar el backend y serializados los selectores de forma canónica. G-SUPERVISOR-BASE en verde con 33 aprobadas y una deselección normativa en 73,87 s. Prueba adicional de congelación superada en 1,45 s. Se verificaron 25 comandos literales, los 29 ID de campaña, ambos tamaños F6-1, la denegación previa de lecturas, la recuperación, la integridad y los fallos encadenados de camp.sh. Las decisiones delegadas previas a los datos constan en F0/AMENDMENTS.md. Se mantiene la prohibición de firmas ficticias.

Pendiente de verificar · Lanzamiento de celdas reales y consumo de TapeStep dependen de las tareas de integración

Revisión 4e25d019e9a9377f10794086c3fdfecf888d057616c9a316736853a62992d85b

## T-F0-15 · DONE · 2026-12-13T02:25:56Z · 382 s

`dwm/registry/pusht_watch.py`, `tests/test_env.py` `registry/{pusht_watch.jsonl,pusht_reviews.json}`, `dwm/registry/records.py`, `research/plan_sota_melee/11_LECCIONES_JEPA_PUSHT.md`.

- ``find en J4 y JC -maxdepth 5, tail -n 40 BITACORA.md, sed -n 1,40p README.md y sha256sum ARMONICOS.md``
- ``bash scripts/sync_wsl.sh``
- ``cd "$DWM" && $PY -m dwm.registry.gates run G-VIGIA (dos ejecuciones)``
- ``$PY - (watch, preview=True)``
- ``cd "$DWM" && $PY -m dwm.registry.pusht_watch --root "/mnt/c/Users/Álvaro Schwiedop/Desktop/KriptaStudios/investigacion-encoder-jepa-pusht" --maxdepth 5 --out $DWM_REG/pusht_watch.jsonl``
- ``$PY - (recuento de lecturas y paneles)``

Aprobado. Primer G-VIGIA falló al inspeccionar un objeto de fichero como descriptor. records.append entrega ahora el descriptor numérico a flock. Segunda ejecución, 1 aprobada en 0,87 s. Primera lectura real a las 02:24:57 UTC, 284 informes indexados, 58 modificaciones desde las 00:43, 22 entradas de resultados y estados. Revisión delegada por el consejo. El panel del actor no justifica la protección, 4C y PÚBLICAS no cumplen. Se mantienen los controles geométricos, el banco de evaluación y P en SIM real. Sin otra familia ni contradicción. El panel de fase sigue pendiente. Actualizadas exclusivamente la columna de estado de §5 y la tabla §7 de 11.

Revisión 8573d361fc40e80e5d9dd71846b3e1aa0f2dbf7bc5ea56a52988cc31d65767d4

## T-F0-15b · DONE · 2026-12-13T02:30:41Z · 158 s

`$DWM_REG/pusht_watch.jsonl` `registry/pusht_reviews.json`, tabla §7 de 11.

- ``cd "$DWM" && $PY -m dwm.registry.pusht_watch --root "/mnt/c/Users/Álvaro Schwiedop/Desktop/KriptaStudios/investigacion-encoder-jepa-pusht" --maxdepth 5 --out $DWM_REG/pusht_watch.jsonl``
- ``Get-Content -LiteralPath de cinco informes modificados en continuacion_12dic``
- ``cd "$DWM" && $PY -m dwm.registry.pusht_watch --root "/mnt/c/Users/Álvaro Schwiedop/Desktop/KriptaStudios/investigacion-encoder-jepa-pusht" --maxdepth 5 --out $DWM_REG/pusht_watch.jsonl``

F0 aprobada a las 02:29:48 UTC. Primer intento detenido por cinco huellas nuevas sin revisar. Segunda lectura aprobada tras revisión de los cinco documentos, dos anotaciones. El freno y la intervención temprana pierden 2,50 pp frente a la base en desarrollo. Comparación de sistemas pendiente. Consejo de método y revisión de R3 coinciden en mantener P sobre SIM real, sin traslados ni apertura de familias. Panel de fase pendiente.

Revisión 8573d361fc40e80e5d9dd71846b3e1aa0f2dbf7bc5ea56a52988cc31d65767d4

## T-F0-15b · DONE · 2026-12-13T02:53:15Z · 170 s

`$DWM_REG/pusht_watch.jsonl` `registry/pusht_reviews.json`, 11 §5 y §7.

- ``cd "$DWM" && $PY -m dwm.registry.pusht_watch --root "/mnt/c/Users/Álvaro Schwiedop/Desktop/KriptaStudios/investigacion-encoder-jepa-pusht" --maxdepth 5 --out $DWM_REG/pusht_watch.jsonl``
- ``Get-Content -LiteralPath de ocho informes de continuacion_12dic``
- ``cd "$DWM" && $PY -m dwm.registry.pusht_watch --root "/mnt/c/Users/Álvaro Schwiedop/Desktop/KriptaStudios/investigacion-encoder-jepa-pusht" --maxdepth 5 --out $DWM_REG/pusht_watch.jsonl``

Inicio de F1 aprobado a las 02:52:13 UTC. Primer intento detenido hasta revisar ocho documentos, segunda pasada aprobada con seis entradas. El panel de fase carece todavía de decisión, la comparación de sistemas tiene muestra reservada, la intervención de cambio local ya incumple la regla por semilla. SV1 combina predictibilidad con error angular de 80,46 grados. Mantener el gimnasio sin sumar ejes, INV y REC, L8 exploratoria y P en SIM real. Sin nuevas familias ni cambio de criterios.

Revisión ce34d134ec7646320c4635002b5a3f6c1323f26f088b1b5019dd825c0d91acf7

## T-F0-06 · DONE · 2026-12-13T03:02:11Z · 2381 s

`dwm/farm/normalize.py`, `dwm/eval/{analyze,power_sim}.py`, `tests/{test_analysis,test_power}.py`, `tests/fixtures/prereg_f6_ref.json` `dwm/eval/{decision,diagnostics,e3,estimator,prereg,resampling}.py`, `dwm/{registry/report,farm/campaign}.py`, `scripts/env.sh`, `requirements-stats.txt`, `experiments/F0/{AMENDMENTS.md,STAT_TESTS.md,STAT_TESTS.json}`.

- ``$PY -m dwm.registry.access open --stop STOP-12 (dependencia aislada de E3)``
- ``UV_OFFLINE=0 uv --no-config pip install --python "$PY" --target "$G/dwm-deps" --no-deps --only-binary=:all: --default-index https://pypi.org/simple "scipy>=1.17,<2"``
- ``bash scripts/sync_wsl.sh (en cada iteración)``
- ``$PY -m pytest -q tests/test_power.py``
- ``nice -n 12 $PY -u - (10.000 réplicas conjuntas, 192 por escenario y 2.000 de cobertura por signo)``
- ``$PY -m pytest -q tests/test_analysis.py tests/test_power.py -k 'not h_sequence and not bootstrap_coverage and not joint_power and not no_decision_constants_in_code' --tb=short``
- ``"$PY" -m pytest -q tests/test_analysis.py tests/test_power.py -k 'not h_sequence and not bootstrap_coverage and not joint_power' --tb=short``
- ``"$PY" -m pytest -q tests/test_analysis.py -k 'full_synthetic or curves_and' --tb=short --durations=6``
- ``"$PY" -m pytest -q tests/test_analysis.py -k full_synthetic_f0ab --tb=short``
- ``cd "$DWM" && $PY -m dwm.registry.gates run G-ESTADISTICA``
- ``$PY - (publicación de STAT_TESTS a partir de la ejecución registrada)``

Aprobado. SciPy 1.18.1 instalado en G/dwm-deps para la referencia de E3, sin modificar la venv. La prueba binaria pasó. Fallos detectados en el desarrollo de las pruebas: la serie periódica de juguete no variaba dentro de cada estrato y la autoridad ficticia carecía de T-F0-07. Se conserva la prueba del caso degenerado, se añade una serie variable, y el ensayo aislado de F0ab comprueba tanto la denegación como la autorización sintética. G-ESTADISTICA pasó las 18 pruebas en 932,40 s. Coberturas 95,35 % y 95,85 %. Potencia conjunta observada 34,03 % frente a 34,47745 % teórica. Diez escenarios de 4.000 simulaciones con 10.000 réplicas cada una. En H4 y H5 las tasas 0,05275 y 0,05125 superan puntualmente el 5 %, los límites inferiores unilaterales 0,04706 y 0,04563 no superan el umbral. Nula global 0,02225 y frontera NI 0,01475. Decisión delegada del consejo y regla para cierre conjunto si se firma H2b, en AMENDMENTS. Solo verificación sintética, se repetirá con diseño definitivo en F6. Evidencia JSON cdcfae6152494b738c5e447b6a915cce5ac3949a19fac1c2b39674867be2b884.

Revisión ce34d134ec7646320c4635002b5a3f6c1323f26f088b1b5019dd825c0d91acf7

## T-F0-07 · IMPLEMENTED · 2026-12-13T03:10:14Z · 1510 s

`registry/{seeds.json,rivals.json}`, `tools/inspect_rival.py`, `M/train/farm/remote.py` `dwm/registry/{rivals,rival_history,runtime}.py`, `tests/test_registry.py`.

- ``bash scripts/sync_wsl.sh``
- ``cd "$DWM" && $PY -m pytest tests/test_supervisor.py tests/test_registry.py -q -k "not frozen" -m "not sim and not weights and not slow and not data" --tb=short``
- ``pgrep -cf "[f]arm[.]run" y "[s]weep[.]py"``
- ``"$PY" -m dwm.registry.runtime (denegación esperada)``

Implementada la réplica de 28 intervalos de 00 con sus marcas de uso histórico, identificación por sha, inspección del saludo remoto y auditoría acotada de metadatos. 37 pruebas aprobadas y 2 excluidas en 91,47 s en el subconjunto local. La comprobación previa real negó un lanzamiento al detectar cinco procesos ajenos y un supervisor activo. Siguen sin ejecutarse las pruebas y la inspección con pesos por protección del barrido. No se asigna DONE ni se habilitan dependencias.

Pendiente de verificar · T-RIV-01 con pesos, registro e historial efectivos, G-SUPERVISOR

Revisión 47ebbdcdda0b9ae5513799ec5dbdcfd72848e4503ad7e631e0652b6b53bb0b97

## T-F1-01 · Decisiones delegadas del 13 de diciembre de 2026 a las 03:16 UTC

Dudas resueltas antes de medir sondas por consejo de método, aislamiento y revisión R3. Se distinguen la máscara de 15 columnas y los 14 mandos físicos, se conservan márgenes comunes, se registran huellas por tramos permitidos y se aplaza la huella íntegra de los mixtos al cierre autorizado. Se fijan el ajuste y remuestreo por partida, los controles de arquitectura emparejados y las métricas por tipo. El límite de gasto acumulado de Melee es 22 USD tras la ampliación del usuario, con reserva de 2 USD para cerrar recursos. Sin recursos externos activos para Melee. Decisiones y votos en experiments/F1/AMENDMENTS.md, sha256 fd1d8c377d4974407ad086296463789718c4ff464a6751a305c7ec7a623110e0.

## T-F1-01 · DONE · 2026-12-13T03:30:01Z · 2206 s

`dwm/data/{windows,leak}.py`, `tests/{test_data,test_leaks}.py` `dwm/data/{__init__,statistics,alignment,prepare,mirror}.py`, `registry/baselines/{e0_allowed,jump_e0_train_va,jump_e0_train_va.contract,replay_selection,rfox_train_stats,replay_rss_*,local_*,development_v1}.json`, `experiments/F1/{AMENDMENTS,DATOS}.md`, `E0_DATA/cache/dwm_windows_v1`, `G/dwm-data/replays_v1`.

- ``bash scripts/sync_wsl.sh (en cada iteración)``
- ``cd "$DWM" && $PY -m dwm.data.prepare metadata``
- ``export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
"$PY" -m dwm.data.prepare metadata
"$PY" -m dwm.data.alignment
"$PY" -m pytest tests/test_data.py tests/test_leaks.py -q -m 'not data' --tb=short``
- ``export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
nice -n 12 "$PY" -u -m dwm.data.prepare profile (tres pasadas, una huella rechazada)``
- ``"$PY" -m pytest tests/test_leaks.py -k poison -q --tb=short``
- ``cd "$DWM" && $PY -m dwm.registry.gates run G-DATOS-OFFLINE (13 pruebas)``
- ``"$PY" -m pytest tests/test_data.py tests/test_leaks.py -k 'e1_common_anchor or derivative_integrity or stats_and_vocab' -q --tb=short``
- ``cd "$DWM" && $PY -m dwm.registry.gates run G-DATOS-OFFLINE (15 pruebas)``
- ``"$PY" - (tamaños y segmentos de los índices)``
- ``export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
nice -n 12 "$PY" -u -m dwm.data.prepare development``
- ``"$PY" - (contrato de la referencia de salto y registro del consejo)``
- ``"$PY" - (auditoría de accesos e identidades de la copia base y los dos árboles)``
- ``"$PY" - (diagnóstico y contraste canónico con floors.build_vocab, 2 partidas)``
- ``"$PY" -m pytest tests/test_data.py -q -k copy_is_exclusive --tb=short``
- ``nice -n 12 "$PY" -u -m dwm.data.mirror rpar_train``
- ``nice -n 12 "$PY" -u -m dwm.data.mirror val_a``
- ``cd "$DWM" && $PY -m dwm.registry.gates run G-DATOS-OFFLINE``
- ``nice -n 12 "$PY" -u - (verificación de réplicas, anclas, tramos y ventanas frente a originales)``
- ``nice -n 12 "$PY" -u - (muestreo causal, lotes 64–1024)``
- ``"$PY" - (informe DATOS.md y auditoría de permisos)``

Aprobada. 760 accesos acumulados de E0 en el registro final, solo las mismas 190 partidas habilitadas por pasada. La nueva línea base usa 180 de entrenamiento y 10 de V_a. E0 y la implementación nueva coincidieron en cada partida, con 21.006/21.378 flancos en el mismo frame (98,26 %). La primera prueba de envenenamiento reveló una lectura antes de rechazar oráculo con etiquetas congeladas. Se anticipó la guarda. Una pasada fue rechazada por representar los IDs de animación como decimales en el adaptador de vocabulario de E0. Se restauró el tipo de cada campo en origen y se reforzó T-LEAK-04 con igualdad canónica. No se modificó la huella registrada. G-DATOS-OFFLINE pasó primero 13 y después 15 pruebas. La versión definitiva aprobó las 16 en 220,07 s, sin exclusiones. Transformación y perspectiva exactas en 1.000 ventanas, 2.048 anclas comunes en V_a-128. La caché verificada contiene 4.916.363 filas de R-PAR train y 1.584.279 de V_a. El consejo de aislamiento aprobó una réplica de lectura local bajo SHA. Verificadas sus 27 columnas de origen, el manifiesto y muestras de principio, centro y final en 30,67 s, RSS 59,53 MB. Primera pasada R-FOX con RSS 113.176.576 bytes en 425,25 s. Pasada final sobre 21.514.870 filas de entrenamiento y 1.584.279 de V_a con RSS 117.702.656 bytes en 401,04 s, vocabulario de 179 animaciones, tasa OTHER 0. Huella c544447b857440e85d8d1d138431ab80c406393dcaad6740f80074da813e1e03 idéntica. Lote real de 1.024 ventanas sin fugas, RSS 243.703.808 bytes. Informe 75aab75ed1a3868b22f18a1763457ae138397698dd6b7679b7f502ef600a8d56. No se registraron lecturas protegidas.

Pendiente de verificar · SHA íntegro de ficheros mixtos pospuesto a la única lectura autorizada de V_b, según 00 §6.6

Revisión 7272d954665b077166d625a2f2bb489e27cad79a54b3e260b3cd0ed97fd67bce

## T-F1-02 · DONE · 2026-12-13T03:59:39Z · 1775 s

`dwm/eval/probes.py`, `$DWM_EXP/F1/{probes_l0.json,probes_l0_rpar_va.json}` dwm/eval/probe_heads.py, tests/test_gym.py, configs/probes_F1.json, registry/baselines/{rpar_train_stats,probe_anchors_*}.json, experiments/F1/{AMENDMENTS,SONDAS_L0}.md, probes_l0{,_rpar_va}.by_game.npz, registry/compute_log.jsonl.

- ``bash scripts/sync_wsl.sh (dos veces)``
- ``"$PY" - inspección de L0 con weights_only y TorchVersion, configuración y SHA de ambas semillas``
- ``nice -n 12 "$PY" -u - (estadísticas completas solo de R-PAR train)``
- ``"$PY" -m pytest tests/test_gym.py -q -k probe_evaluator --tb=short --durations=6``
- ``"$PY" -m pytest tests/test_gym.py -q -k 'selection_guard or earlier_blocks' --tb=short``
- ``cd "$DWM" && $PY -m dwm.eval.probes --ckpt $DWM_CKPT/l0/w1l_actions_s1.pt --split val_a --games 128 --fields action --out $DWM_EXP/F1/probes_l0.json && $PY -m dwm.eval.probes --ckpt $DWM_CKPT/l0/w1l_actions_s1.pt --split rpar_val_a --fields action --out $DWM_EXP/F1/probes_l0_rpar_va.json && $PY -m pytest tests/test_gym.py -q -k probe_evaluator && $PY -m dwm.registry.access check --phase rpar_val --expect-denied STOP-B``
- ``"$PY" - (recalcular IC y verificar igualdad por partida de las 60 superpuestas)``
- ``export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
$PY -m pytest tests/test_gym.py -q -k probe_evaluator && $PY -m dwm.registry.access check --phase rpar_val --expect-denied STOP-B``
- ``"$PY" - (registro de los dos análisis CPU con SHA y sin gasto de granja)``

APROBADO. Carga restringida con weights_only y TorchVersion permitido explícitamente tras el rechazo inicial. SHA256 de semilla 1 confirmado y semilla 0 sin procedencia equiparable. Las etiquetas se ajustaron en R-PAR train, 178 clases + OTHER, sin sustituir el vocabulario de entrada R-FOX de W1-L. 512 partidas de ajuste y paneles de 128 y 60, 16 anclas por partida y dos perspectivas. T-PROBE-01 aprobada en la repetición final, 5 pruebas en 115,99 s. Los dos tests nuevos pasaron también por separado en 19,51 s. Acierto de la sonda MLP en H propio 14,84 % frente a 98,61 % del control aleatorio en V_a-128. Diferencia aleatorio menos W1-L de 83,76 pp [82,52,84,99] con 10.000 remuestreos por partida. En las 60 de R-PAR ∩ V_a, 14,74 % frente a 98,65 %. IC, diferencias y SHA verificados independientemente. Recuentos idénticos en las 60 partidas comunes para las 16 combinaciones. Resultados descriptivos y sin selección. El acceso a rpar_val fue denegado por STOP-B.

Pendiente de verificar · Contraste histórico de ronda 2, por diseño aplazado al cierre conjunto de V_b · Procedencia exacta de semilla cero sin certificar

Revisión 15c9821f2551bcb595d32518a121ca724f238f76472511ac205b06b651abf5cc

## T-F0-15b · DONE · 2026-12-13T04:10:09Z · 433 s

`$DWM_REG/pusht_watch.jsonl` registry/pusht_reviews.json, 11_LECCIONES_JEPA_PUSHT.md §§5 y 7.

- ``cd "$DWM" && $PY -m dwm.registry.pusht_watch --root "/mnt/c/Users/Álvaro Schwiedop/Desktop/KriptaStudios/investigacion-encoder-jepa-pusht" --maxdepth 5 --out $DWM_REG/pusht_watch.jsonl (4 pasadas, incluidas las tres denegaciones de huellas)``
- ``Get-Content -Raw -Encoding UTF8 de los informes y decisiones modificados, con revisión íntegra de LARGO, PARTICION, README, MARC y elites por el consejo``
- ``Get-Item -LiteralPath y ConvertFrom-Json sobre registro propio para cotejar horas y veredictos``

APROBADO. Inicio de F4 en paralelo con la espera de recursos de F1. Lectura de solo lectura y revisión del consejo. El vigilante denegó tres pasadas que aún contenían huellas sin revisar. La pasada de 04:08:31 UTC cotejó 46 ficheros cambiados y archivó 18 valoraciones con su huella. Cambio local mejora giro pero cae de 13 a 5 aciertos en 120 con pérdidas en las tres semillas. El gimnasio independiente del actor da +6,32 pp frente al libre, en un panel distinto al que fija §5. No habilita imaginación. Panel de fase sin decisión y reobservación pendiente. Se mantienen INV, REC, P en SIM real, L8 exploratoria y controles estructurados. Sin familias nuevas ni cambio de criterios.

Revisión 1a0fc856a2c603296e7bfd35fab66129828fca2b6f06ea35a8bd2feca7048587

## T-F4-01 · IMPLEMENTED · 2026-12-13T04:53:32Z · 2595 s

`dwm/data/faynt_inputs.py`, `dwm/models/students.py`, `dwm/train/train_student.py`, `configs/student_*.json`, `tests/{test_students,test_data}.py` dwm/data/{faynt_parity,history,raw_control}.py, dwm/models/{structured,student_runtime}.py, tests/student_cases.py, scripts/sync_wsl.sh --unit-copy, M/train/farm/faynt.py, M/train/tests/test_present_d0.py, experiments/F4/AMENDMENTS.md

- ``bash "$SRC"/scripts/sync_wsl.sh --unit-copy (tres copias nuevas, sin reemplazar los espejos en uso)``
- ``cd "$DWM" && $PY -m pytest tests/test_students.py tests/test_data.py -q -k "student or faynt_inputs" -m "not sim and not slow and not weights and not data" --tb=short --durations=9 (antes y después de la corrección)``
- ``cd "$MD" && $PY -m pytest train/tests/test_present_d0.py -q -k student_identity -m "not sim and not slow and not weights and not data"``
- ``cd "$DWM" && $PY -m pytest tests/test_data.py -q -k "faynt_inputs_from_original_train_files" -m "data and not sim and not slow and not weights" --tb=short --durations=3``
- ``AST de las fuentes y lectura de las nueve configuraciones de alumno``

Implementación comprobada en una copia de revisión de WSL, independiente del barrido y del humo F1. El primer intento dio 8 aprobados y 2 fallos de deepcopy por mappingproxy de Hugging Face. Se crean ahora instancias independientes, se carga el state_dict con strict=True y se comprueba igualdad de parámetros sin memoria compartida. Segundo intento, 10 aprobados y 16 deseleccionados en 89,09 s. Incluye la ruta común de REP-S y CQ-full de T-CQ-01, 9 modelos nativos de tamaño reducido con evaluación secuencial y caché, prueba de identidad, todas las combinaciones de ejes y gatillos, realimentación, reinicio y KL conjunta. NPZ de train y NC61, 1 aprobado y 16 deseleccionados en 76,58 s. En el árbol de la granja solo hay una prueba de esta tarea marcada weights, que queda deseleccionada (rc=5). Una invocación previa de la prueba de datos se rechazó antes de abrir nada por una ruta de copia aún sin resolver. Se corrigió usando la ubicación validada. Los votos de las revisiones y las convenciones se recogen en experiments/F4/AMENDMENTS.md. La revisión de la copia corresponde al segundo intento con la corrección. La carga de los modelos finales y la verificación de los datos contra el parser real están pendientes. No se ha iniciado BC ni DAgger.

Pendiente de verificar · T-D0-04 y T-MODEL-11 con Arena · T-DATA-10 completa con FX-TRACE · G-ALUMNOS oficial en la versión sincronizada después del barrido · Verificación de las rutas con cinta y de P en el arnés tras las tareas correspondientes

Revisión c0af268217aa614ae26f63ff557c3bafbe28513429b261b304f26ccce2ca241d

## T-F1-03 · DONE · 2026-12-13T05:20:08Z · 6176 s

`dwm/models/{encoders,inverse,regularizers}.py`, `dwm/train/{train_encoder,run_matrix,pilot}.py`, `configs/enc_{inv,noinv,invperm,sig,rec,rnd128,inv64,rnd64,sup64,inv_k4}.json`, `configs/matrix_F1.json` `dwm/train/{encoder_data,recipes,pack_development,pack_worker,worker_bindings,worker_check,worker_flow,worker_pilot,worker_io,lease,receive_pilot,pack_matrix,worker_matrix,worker_matrix_flow}.py`, `dwm/models/{count,heads}.py`, `tests/{test_transfer,test_profile_import}.py`, `experiments/F1/{AMENDMENTS.md,budget.json,configs_F1,provider_evidence.json,counts_*.json}`, `registry/runpod_costs.jsonl`.

- ``G-ENCODER-BASE`; humo: `cd "$DWM" && for c in inv noinv invperm sig rec rnd128 inv64 rnd64 sup64 inv_k4; do $PY -m dwm.train.train_encoder --config configs/enc_$c.json --seed 0 --max-steps 50 --games-train 16 --games-val 8 --out /tmp/dwm_smoke_enc_$c; done`; piloto: `$PY -m dwm.train.pilot --matrix configs/matrix_F1.json --steps 200 --out $DWM_EXP/F1/budget.json``
- ``cd "$DWM" && $PY -m dwm.registry.gates run G-ENCODER-BASE``
- ``cd "$DWM" && for c in inv noinv invperm sig rec rnd128 inv64 rnd64 sup64 inv_k4; do $PY -m dwm.train.train_encoder --config configs/enc_$c.json --seed 0 --max-steps 50 --games-train 16 --games-val 8 --out /tmp/dwm_smoke_enc_$c; done``
- ``$PY -m dwm.train.pilot --matrix configs/matrix_F1.json --steps 200 --out $DWM_EXP/F1/budget.json``
- ``bash scripts/mem_guard.sh --provisional 3``
- ``bash "$SRC"/scripts/sync_wsl.sh --unit-copy``
- ``export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
cd "$DWM" && for c in inv noinv invperm sig rec rnd128 inv64 rnd64 sup64 inv_k4; do
    "$PY" -m dwm.models.count --config "configs/enc_$c.json" --out "$DWM_EXP/F1/counts_$c.json"
done``
- ``python -m dwm.train.pack_development``
- ``python -m dwm.train.pack_worker --test-only``
- ``python -m dwm.train.pack_worker``
- ``"$PY" -m pytest tests/test_transfer.py -q --tb=short --durations=6``
- ``python -m pytest tests/test_transfer.py tests/test_profile_import.py -q``
- ``Consultas de catálogo RunPod, digest de imagen de Torch, ruedas cp312, verificación de anclas y SHA de los datos por Python.``
- ``python -m dwm.train.lease``
- ``python -m dwm.train.lease --execute``
- ``"$PY" -m dwm.train.receive_pilot --allocation f1-9a33de1d6a26a9c5e1a5bb71``
- ``Validación Python read_budget, normas y costes.``

APROBADO. G-ENCODER-BASE, 19 pruebas en 205,40 s. Conteos de diez modelos. Las diez variantes completaron 50 pasos sin NaN en la RTX 5070 Ti y en la RTX 4090, controles con cero actualizaciones. Piloto homogéneo de 200 pasos por variante en la 4090, 0,08629 h GPU medidas. Para los ocho modelos entrenables se midieron 787,38–1558,41 posiciones/s, VRAM máxima 724445696 B y RSS máximo 2187882496 B. Presupuesto común sellado una sola vez (17b6408363aa1e817a63e5930351b57173d06a5174618b2057ef5f62374b8c09), 5000 pasos, B=128, 2,62567 h de GPU previstas para la matriz. Gasto reservado 0,2122 USD de 22, factura pendiente, 111 archivos recibidos, EXITED y 404 comprobados, pod con volumen adjunto retirado. Ensayos de transferencia y reproducción 4 y luego 6 en verde, repetidos en 17,48 s tras corregir sincronización del importador. Se conservan las mediciones del anfitrión por separado, sin emplearlas para elegir el presupuesto.

Revisión 1a0fc856a2c603296e7bfd35fab66129828fca2b6f06ea35a8bd2feca7048587

## T-F0-07 · DONE · 2026-12-13T05:29:22Z · 9858 s

`registry/{seeds.json,rivals.json}`, `tools/inspect_rival.py`, `M/train/farm/remote.py` `dwm/registry/{rivals,rival_history,runtime}.py`, `M/train/farm/phillip.py`, `tests/test_registry.py`, `experiments/F0/{AMENDMENTS.md,RIVALS.md}`, `registry/rival_history.json`.

- ``cd "$DWM" && $PY tools/inspect_rival.py --rivals gm,plat,fox_d18_ditto_v4,fox_d18_imitation_v3,fox_d18_vs_yoshi_v3 --out $DWM_REG/rivals.json` y `G-SUPERVISOR``
- ``pgrep -cf "[f]arm[.]run" y "[s]weep[.]py"``
- ``"$PY" -m dwm.registry.runtime``
- ``cd "$DWM" && $PY tools/inspect_rival.py --rivals gm,plat,fox_d18_ditto_v4,fox_d18_imitation_v3,fox_d18_vs_yoshi_v3 --out $DWM_REG/rivals.json && $PY -m dwm.registry.gates run G-SUPERVISOR``
- ``Lectura local de slippi_ai/{eval_lib,nametags}.py y consulta por Python del perfil de las cinco políticas, sin solicitar frames.``
- ``"$PY" -m pytest tests/test_registry.py -q --tb=short -k "phillip_vendor_conditioning or remote_delay_handshake"``
- ``bash "$SRC"/scripts/sync_wsl.sh``
- ``cd "$DWM" && $PY tools/inspect_rival.py --rivals gm,plat,fox_d18_ditto_v4,fox_d18_imitation_v3,fox_d18_vs_yoshi_v3 --out $DWM_REG/rivals.json && $PY -m dwm.registry.gates run G-SUPERVISOR``

APROBADO. Tras la salida natural de farm.run y sweep.py, ambos ausentes según pgrep, verificación previa con 14,18 GiB disponibles. Saludo real de cinco modelos, cero partidas. gm y plat dan 21, los tres perfiles fox_d18 dan 18. Las reservas se ligan a dos SHA distintos. G-SUPERVISOR aprobada con 39 pruebas, 1 excluida por el filtro de 07, 13,21 s. Confirmados los 28 intervalos de 00, históricos incluidos. Diez fuentes de metadatos, dos sin identificación. Únicamente gm coincide por SHA. No hay evidencia de uso de los dos reservados en este alcance. El primer intento falló al omitir el nombre exigido por la política de imitación. El consejo de método y la revisión R3 comprobaron el predeterminado del proveedor Master Player (código 1, sin rating) antes de usarlo, sin jugar. Corregida también la ruta al código de proveedor, separada del enlace de pesos. Se conserva el perfil y las huellas asociadas.

Revisión 67ed1a00c8195f60e44713aa309d4b1876fc8b12bfd51a3cbf9c98ef6b564f58

## T-F4-01 · DONE · 2026-12-13T05:37:18Z · 5221 s

`dwm/data/faynt_inputs.py`, `dwm/models/students.py`, `dwm/train/train_student.py`, `configs/student_*.json`, `tests/{test_students,test_data}.py` dwm/data/{faynt_parity,history,raw_control}.py, dwm/models/{structured,student_runtime}.py, tests/student_cases.py, scripts/sync_wsl.sh --unit-copy, M/train/farm/faynt.py, M/train/tests/test_present_d0.py, experiments/F4/AMENDMENTS.md, experiments/F4/faynt_inputs_66ddf5ea2a6a59c0.json

- ``G-ALUMNOS``
- ``bash scripts/sync_wsl.sh``
- ``cd "$DWM" && $PY -m dwm.registry.gates run G-ALUMNOS``
- ``Get-Content del informe de disponibilidad y verificación de cobertura``

APROBADO. G-ALUMNOS con pesos y NPZ originales de train. 13 aprobadas, 13 excluidas por el filtro de 07 en 38,03 s. Identidad de estudiantes en M, 1 aprobada en 35,77 s. T-MODEL-11, T-CQ-01, T-D0-04 y T-DATA-10 en verde. La ficha contrasta 4250 observaciones de los originales y 8000 en el parser sobre la traza con huella 24248e5c…, sin fallos. El mando en los datos offline sigue siendo aproximado. Se indican por separado la altura ausente en FoD y la procedencia de la identidad de proyectiles. Véase implementación y errores corregidos en la entrada previa. La ejecución F4a sigue dependiendo de T-F0-17.

Revisión 7e25fea841f52f39ecf9d997dce8407b5409cf91bcf1a460b8825171528bc84b

## T-F0-04 · DONE · 2026-12-13T05:39:00Z · 13218 s

`M/train/farm/{scripted,run}.py`, `M/train/tests/{conftest,test_fixtures}.py`, `DWM/tests/{conftest,test_fixtures}.py` `dwm/fixtures.py`, `M/tests/test_neutral2.py`, `registry/baselines/{tape_v1,trace_v1,T-REG-02,T-D0-02}.json`, `$DWM_DATA/fixtures/{trace_v1,tape_v1}.npz`.

- ``cd "$MD" && $PY -m pytest train/tests/test_fixtures.py tests/test_neutral2.py -q && cd "$DWM" && $PY -m pytest tests/test_fixtures.py -q``
- ``$PY -m dwm.registry.runtime``
- ``$PY -m dwm.fixtures record``
- ``bash scripts/sync_wsl.sh``
- ``$PY -m dwm.fixtures record``
- ``Verificación Python de hashes y recuentos en baselines``

APROBADO. Reanudación al cerrarse T-F0-07. El primer replay histórico fue rechazado por la protección del árbol activo al intentar convertir el árbol base en raíz de pesos. Se separó la elección de código por PYTHONPATH y origen verificado de la raíz común de pesos. Los dos árboles autorizados se comprueban antes y dentro del subproceso. FX-TRACE y FX-TAPE grabadas sobre las semillas 20008 y 20009, dos escenarios y 2000 frames por escenario, sha 24248e5c… y 46862e13… respectivamente. La trayectoria 7b285146… se repite exactamente. El selector histórico y el modificado activan greedy en los mismos 21 de 4000 casos. T-FX-01/02 y T-REG-02, 9 + 3 aprobadas en 390,59 y 0,33 s. Línea base T-D0-02 con 3998 diferencias de entrada y 3725 de acción. El tiempo de pared incluye el bloqueo del barrido y la dependencia de semillas.

Revisión 7e25fea841f52f39ecf9d997dce8407b5409cf91bcf1a460b8825171528bc84b

## T-F0-08 · DONE · 2026-12-13T05:51:11Z · 728 s

`dwm/farm/rngtape.py`, `M/train/farm/faynt.py`, `M/train/tests/{test_rng_tape,test_regression}.py` `dwm/farm/{launch,tracking,equivalence}.py`, `tests/test_launch.py`, `M/train/farm/run.py`, `registry/baselines/rng05.json`, `experiments/F0/AMENDMENTS.md`.

- ``G-RNG``
- ``bash scripts/sync_wsl.sh``
- ``cd "$MD" && $PY -m pytest train/tests/test_regression.py -q -k "rng_integer or tape_cdf or trajectory_hash" --tb=short``
- ``cd "$DWM" && $PY -m dwm.registry.gates run G-RNG``
- ``Verificación Python de Philox y teacher forcing sobre 25 pasos de FX-TRACE``
- ``bash "$SRC"/scripts/sync_wsl.sh --unit-copy``
- ``"$PY" -m pytest tests/test_probe_matrix.py tests/test_gym.py tests/test_batched_probes.py tests/test_launch.py -q --tb=short --durations=9``
- ``Publicación Python exclusiva de registry/baselines/rng05.json``

APROBADO. G-RNG en verde, 4 pruebas de granja en 417,55 s y 1 de tamaños de grupo en 0,19 s. T-RNG-01/03/04 comprueban 2000 frames de cinta, cambio de campaña, invariancia de carril y aislamiento de telemetría y observadores de prueba en 257 frames. T-DET-02 reproduce las dos partidas completas con el mismo hash de mandos y firma de sorteos. Tres pruebas adicionales en 1,07 s. Paridad de Philox contra FX-TAPE y logits condicionados exactamente iguales en 25 pasos. Guardia de celdas, perfil remoto y cierre de resultados probados en una copia de revisión, incluidas comprobaciones adicionales de formato de salida. T-RNG-05 opcional prerregistrada antes de medir, pendiente como diagnóstico de rendimiento. Se usan exclusivamente sorteos indexados en campañas emparejadas.

Pendiente de verificar · G-GRAFO opcional en prueba separada

Revisión eedba4a348eeeff28b31ed1e25d5822814a99bdd5eac3f743aed80a0f9fc89fe

## T-F0-08 · DONE · 2026-12-13T05:57:37Z · 564 s

`dwm/farm/rngtape.py`, `M/train/farm/faynt.py`, `M/train/tests/{test_rng_tape,test_regression}.py` DWM/dwm/farm/equivalence.py, DWM/registry/baselines/rng05.json, experiments/F0/graph_2026-12-13T055307Z.json (a2122419fb6e0f016203c3d522798d838669c37da57c1e4b27e316ea9b12b751)

- ``bash scripts/sync_wsl.sh``
- ``cd "$MD" && $PY -m pytest train/tests/test_rng_tape.py -q -k "newcombe" --tb=short``
- ``cd "$DWM" && $PY -m dwm.registry.gates run G-GRAFO``
- ``Lectura JSON y auditoría SHA256, extremos e intervalos por componente``

Diagnóstico adicional opcional G-GRAFO aprobado a0f0ae58. Unitaria de intervalos 1/1 en 2,93 s y prueba real 1/1 en 110,02 s. Preinscripción rng05.json ef646b8e previa a la medición. 200 704 decisiones por backend en el estado BF fijado, error máximo 0 en botones y stick condicional. Los 728 y 85 intervalos de Newcombe al 90 % caben en ±0,005, extremos [−0,000327, 0,000311] y [−0,002091, 0,002785]. Alcance limitado a ese caso. Las campañas conservan TapeStep. Se mantiene la evidencia de G-RNG de la entrada anterior, ligada a su revisión original.

Revisión a0f0ae5844432da03d4e7ca82886dd7d5b2407e4028cc400d27f36c1c7ae237e

## T-F1-04 · DONE · 2026-12-13T07:09:06Z · 6534 s

`$DWM_CKPT/enc/*/{step_0,step_500,step_1000,step_2000,step_4000,final}.pt`, `$DWM_EXP/F1/{runs.json,probes.json}` DWM/dwm/train/{run_matrix,worker_matrix,pack_matrix,receive_matrix,recover_matrix,matrix_validation,matrix_archive,matrix_source,lease}.py, dwm/eval/{probes,matrix_probes,field_scores,field_heads,batched_probes,matrix_report}.py, configs/{probes_F1,probe_matrix_F1}.json, scripts/sync_wsl.sh, tools/audit_matrix.py, tests/{test_matrix_recovery,test_matrix_validation,test_field_heads,test_field_scores,test_gym,test_batched_probes,test_probe_matrix}.py, experiments/F1/{AMENDMENTS.md,RECUPERACION_MATRIZ.md,SONDAS_MATRIZ.md,SONDAS_MATRIZ.tsv,matrix_provider.json,prefix_f1-b2494500a22dd8cee83fd2aa.json,probes.by_game.npz,probes.readouts.json}, G/dwm-ckpt/{enc,probes,offsite}, G/dwm-archives, registry/{runpod_costs,compute_log}.jsonl.

- ``cd "$DWM" && $PY -m dwm.train.run_matrix --matrix configs/matrix_F1.json --out $DWM_CKPT/enc --manifest $DWM_EXP/F1/runs.json && $PY -m dwm.eval.probes --runs $DWM_EXP/F1/runs.json --split val_a --games 128 --out $DWM_EXP/F1/probes.json``
- ``bash "$SRC"/scripts/sync_wsl.sh --archive-active 1a0fc856a2c603296e7bfd35fab66129828fca2b6f06ea35a8bd2feca7048587``
- ``bash scripts/sync_wsl.sh --unit-copy``
- ``"$PY" - <<'PY'
from dwm.train import matrix_source as s,recipes
from dwm.registry.records import sha
from pathlib import Path
doc,t,worker,files=s.original()
print("archive",sha(doc),sha(t),sha(worker),len(files))
print(s.keys(recipes.matrix(Path("configs/matrix_F1.json"))))
PY``
- ``"$PY" -m dwm.train.pack_matrix``
- ``"$PY" -m dwm.train.pack_matrix --execute``
- ``"$PY" -m pytest tests/test_field_scores.py tests/test_field_heads.py tests/test_matrix_validation.py -q --tb=short --durations=8``
- ``"$PY" -m pytest tests/test_matrix_recovery.py tests/test_matrix_validation.py tests/test_field_scores.py tests/test_field_heads.py -q --tb=short --durations=6``
- ``"$PY" -m dwm.train.recover_matrix --test-only``
- ``"$PY" -m pytest tests/test_probe_matrix.py tests/test_gym.py tests/test_batched_probes.py tests/test_launch.py -q --tb=short --durations=9``
- ``Prueba CUDA con 4 matrices, 16384 posiciones y 75 pasos por tipo de sonda. field_heads.fit y batched_probes.fit_many con los mismos sorteos y 30 objetivos.``
- ``"$PY" -m pytest tests/test_probe_matrix.py tests/test_batched_probes.py -q --tb=short
cd "$MD"
"$PY" -m pytest train/tests/test_present_parity.py train/tests/test_present_checker.py -q -k 'not sim and not weights' --tb=short``
- ``"$PY" -m pytest tests/test_probe_matrix.py -q --tb=short --durations=2``
- ``"$PY" -m pytest tests/test_probe_matrix.py tests/test_gym.py tests/test_matrix_recovery.py tests/test_matrix_validation.py tests/test_batched_probes.py tests/test_field_scores.py tests/test_field_heads.py tests/test_transfer.py tests/test_profile_import.py -q --tb=short --durations=6``
- ``"$PY" -m dwm.train.receive_matrix --allocation f1-b2494500a22dd8cee83fd2aa --verify-prefix``
- ``"$PY" -m dwm.train.recover_matrix --previous f1-b2494500a22dd8cee83fd2aa``
- ``"$PY" -m dwm.train.recover_matrix --previous f1-b2494500a22dd8cee83fd2aa --execute``
- ``"$PY" -m dwm.train.receive_matrix --allocation f1-ea9a6620434c913a9d932628 --previous f1-b2494500a22dd8cee83fd2aa``
- ``GET /pods/{id} y GET /billing/pods por asignación con lease.api. Relectura local de received.json y sha256 de todos los archivos.``
- ``bash scripts/sync_wsl.sh``
- ``"$PY" tools/audit_matrix.py --report``
- ``Validación separada con check_runs, contraste de 16 ejecuciones, huellas, max RSS/VRAM, 72 recibos de sonda y verificación de STOP-B cerrado.``
- ``Dos pausas reversibles del ajuste local por pidfd tras validar UID, orden de ejecución, fecha, argumentos y ausencia de hijos y bloqueos. Reanudado el mismo proceso en ambas.``

APROBADO. Se entrenaron las 14 ejecuciones previstas con 5000 actualizaciones cada una y se midieron dos controles de cero pasos. Las tres familias con réplicas usan todas las semillas 0, 1 y 2. Catorce entrenamientos suman 70000 actualizaciones. Los 96 archivos de pesos están separados y se verificaron por huella y contenido. runs.json c276318df9ffe05e582af8010bc4f4db0d15f0f3f06cd4e9a34f29f875ca7e74 identifica la revisión de entrenamiento 1a0fc856… y la de recopilación por separado. Sin selección por métrica. El primer bloque falló tras rnd128 porque el coordinador trataba la primera muestra del control como una muestra de entrenamiento. La enmienda de las 05:26 UTC se había registrado antes del fallo. Se rechazó el lote como matriz completa y se verificó un prefijo de 12 con 72 pesos, recibos y registros. La continuación preservó el código numérico y añadió solo los cuatro que faltaban. Las dos ejecuciones suman 1,091348 h de trabajo registrado en GPU. Se verificaron 122 y 43 archivos a la vuelta, parada y eliminación del pod y su volumen en ambos casos. Gasto conservador de T-F1-04 de 1,3514 USD, 1,5636 con el piloto, dentro del límite acumulado de 22 USD. Facturación todavía parcial al verificar. Ver RECUPERACION_MATRIZ.md. Comprobaciones sucesivas de los controles y las sondas con 7, 69, 75 y 6 pruebas aprobadas, y 4 pruebas de ajuste conjunto. Hubo un error al invocar el archivo de la revisión sin el segundo argumento, dos pruebas fallidas al migrar la lectura de la configuración plana y dos fallidas por una colisión de módulo tools. Se corrigieron con la revisión explícita, validación independiente de la misma huella bb12c34e… y carga por ruta exacta. Después pasaron 44 pruebas de núcleo y 9 del auditor. La última batería conjunta dio 100/100 en 36,48 s. Durante el ajuste local se reanudó el mismo proceso tras 90,259 y 262,902 s de espera por contención térmica. El tiempo registrado es de pared e incluye la espera. La medición final cubre 8960000 posiciones de entrenamiento. Pico registrado de VRAM 603131904 bytes y de RSS 3679256576 bytes. Las sondas consumieron 0,50417 h de pared registradas en 20 bloques. Las 18 representaciones sobre 16384/4096 observaciones, 72 conjuntos de sondas y 2160 filas, 360 medias y 1080 contrastes quedaron en probes.json 673c29d95f85bd663adb17686d5a51b0e48d90b1a3347f987c4cf95de9c6e4b5. Se reconstruyeron independientemente las 24480 métricas e intervalos por partida con 10000 réplicas, incluidas las dos perspectivas y los emparejamientos de semillas. En animación propia con MLP sobre H, media INV 99,805 % frente a sin inversa 99,837 % e INV permutada 99,837 %, control rnd128 97,705 % y L0 s1 14,844 %. Sobre Z, INV − sin inversa −0,171 pp [−0,293, −0,057]. La saturación impide atribuir una ventaja a la inversa con esta métrica. Pendiente el banco en su fase. Estas sondas no miden victorias.

Revisión e25420c0eb68aa3df847471dad685686a8704e41ccc66497a2523bbdd1ea2145

## T-F0-09 · DONE · 2026-12-13T07:32:18Z · 6061 s

`M/train/farm/present.py`, `run.py`, `M/train/tests/{test_present_d0,test_present_parity}.py` M/conftest.py, train/farm/{obsring,present_checker,replay_pair,specs,faynt}.py, train/tests/{test_obsring_detail,test_present_checker,present_synth,present_cases,present_lanes}.py, tests/test_neutral2.py, DWM/experiments/F0/AMENDMENTS.md. DWM/scripts/sync_wsl.sh, DWM/tests/test_env.py y DWM/experiments/F0/parity_ec6a916aee010616.json.

- ``G-ARNES-BASE``
- ``bash scripts/sync_wsl.sh``
- ``cd "$MD"
"$PY" -m pytest train/tests/test_present_checker.py -q --tb=short
"$PY" - <<'PY'
import sys
sys.path.insert(0,"train/tests")
import present_cases as cases
r=cases.smoke()
for d,info in r.items():
 print(d,info["compared"],info["unexpected_differences"],info["unexpected_transforms"])
PY``
- ``cd "$MD"
DWM_ARMS=A "$PY" -m pytest train/tests/test_present_parity.py train/tests/test_present_checker.py train/tests/test_present_d0.py -q --tb=short -rP -k 'not student and not present_d0_equals and not own_vs_plain and (not observation_delay_equals or synthetic)'``
- ``export PYTEST_ADDOPTS='-rP --tb=short'
cd "$DWM" && $PY -m dwm.registry.gates run G-ARNES-BASE``
- ``bash scripts/sync_wsl.sh --unit-copy``
- ``cd "$MD"
"$PY" -m pytest train/tests/test_present_d0.py train/tests/test_present_parity.py train/tests/test_present_checker.py tests/test_neutral2.py -q --tb=short -k 'not sim and not weights'
"$PY" -m pytest --fixtures-per-test -q train/tests/test_present_d0.py::test_own_vs_plain_at_d0_baseline tests/test_neutral2.py::test_neutral2_gate_counts_on_fixed_trace | grep -E 'dwm_patched_replay|fixtures used'``
- ``cd "$MD"
DWM_ARMS=A "$PY" -m pytest train/tests/test_delay_queue.py train/tests/test_present_parity.py train/tests/test_present_checker.py train/tests/test_present_d0.py -q --tb=short -rP -k 'dwm_campaign_rejects or finished_lanes_keep or per_seat_faults or bypassed or coupled_replay or consumer_subset or test_present_checker'
"$PY" -m pytest -q -rP --tb=short "train/tests/test_present_parity.py::test_observation_delay_equals_actuation_delay[True-2]"
cd "$DWM"``
- ``cd "$DWM" && "$PY" -m pytest tests/test_launch.py -q --tb=short``
- ``export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8

bash scripts/mem_guard.sh --provisional 3
export PYTEST_ADDOPTS='-rP --tb=short'
cd "$DWM" && $PY -m dwm.registry.gates run G-ARNES-BASE``
- ``"$PY" -m pytest tests/test_env.py -q --tb=short -k "not watcher"``
- ``"$PY" -m pytest tests/test_env.py -q --tb=short -k "sync_excludes"``
- ``export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8

bash scripts/mem_guard.sh --provisional 3
bash "$SRC"/scripts/sync_wsl.sh
"$PY" -m pytest tests/test_env.py -q --tb=short -k "not watcher"
cd "$DWM" && $PY -m pytest tests/test_env.py -q --tb=short -k "sync_excludes"
``
- ``export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8

bash scripts/mem_guard.sh --provisional 3
export PYTEST_ADDOPTS='-rP --tb=short'
cd "$DWM" && $PY -m dwm.registry.gates run G-ARNES-BASE``
- ``Verificación independiente de los diez resúmenes de pytest frente al registro de la puerta, traza y cinta.``

El humo inicial dio 15/15 y 66 asientos validados en D0 y D2. En la primera batería corta pasaron 23. La primera puerta dio 57 aprobaciones y cinco fallos en 1334,64 s. Se adelantó el rechazo de la política compartida. Los cuatro casos deterministas con rival neutral se conservaron y se añadieron cuatro casos con los guiones distintos para exigir diversidad de huellas además de la paridad. Se aislaron los fallos por asiento con causa ausente o estado omitido. El caso suplementario FX-TRACE con tres carriles que terminan en instantes distintos acreditó 5 decisiones válidas y 7 rellenos, sin modificar las colas ni los hashes al terminar. Pruebas puntuales de 21 + 1 y 30 del lanzador en verde. La segunda puerta pasó 65 de granja en 2518,67 s. En entorno falló una de 13 por la comprobación rápida de rsync cuando el tamaño y el tiempo coincidían. Se activó --checksum en ambos árboles y se añadió una colisión deliberada con fecha idéntica al nanosegundo. En copia temporal dos pruebas rechazaron la ruta por exigir el espejo oficial. Las 9 de sincronización pasaron allí. En el espejo oficial pasaron 14 de entorno y, por separado, las 9 de sincronización. En el tercer intento, G-ARNES-BASE PASS con 65 de granja en 1415,95 s y 14 de entorno en 6,68 s. La revisión de diez resúmenes confirmó 15.349 decisiones a D0 en tres partidas hasta terminal (4464, 7315 y 3570) y 10.800 a demora positiva para D en {1,2,6,12}. Todas las lecturas y transformaciones alcanzaron su recuento esperado y positivo sin diferencias imprevistas. La TV de ambas cabezas fue 0 en las 728 clases forzadas de los 300 frames comprobados. Se guardó la evidencia con SHA-256 60046e1f9f28b7ab75a453ddd115597e0673cc2d4d91a76bc80ae5b0ecde7cb9. Se trata de equivalencia de ejecución, sin resultado competitivo.

Revisión ec6a916aee010616bb36cd88678ad46c35e7af150fed60705cb47f257241bdea

## T-F1-05 · DONE · 2026-12-13T07:36:03Z · 1613 s

`dwm/eval/perm_obs.py`, `tests/test_gym.py` dwm/eval/{panels,persistence,perm_statistics}.py, tests/{test_persistence,test_perm_statistics}.py, tools/audit_perm.py, experiments/F1/{AMENDMENTS.md,perm_obs.json,perm_obs.json.sha256,PERM_OBS.md,PERM_OBS.tsv}.

- ``cd "$DWM" && $PY -m pytest tests/test_gym.py -q -k perm && $PY -m dwm.eval.perm_obs --persistence-split train --probe-split val_a --games 128 --lags 1,2,4,8,16 --encoders $DWM_EXP/F1/runs.json --compare inv_s0,inv_k4_s0 --out $DWM_EXP/F1/perm_obs.json``
- ``"$PY" -m pytest tests/test_gym.py tests/test_perm_statistics.py tests/test_persistence.py -q -k 'perm or persistence' --tb=short``
- ``bash scripts/sync_wsl.sh --unit-copy``
- ``export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
"$PY" - <<'PY'
from pathlib import Path
import json,os
from dwm.registry import access
assert access.done("T-F1-04")
access.check_phase("F1")
for k in ["rpar_train","val_a"]:access.require(k,phase="F1")
root=Path(os.environ["DWM_EXP"])/"F1"
p=json.loads((root/"probes.json").read_bytes())
m=json.loads((root/"runs.json").read_bytes())
for k in ("representations","heads","roles","bootstrap"): print(k,p['design'].get(k))
print(p["controls"],p["classes"],p['by_game'])
for f in ("train","validation"):
 print(f,p[f]["split"],p[f]["anchor_manifest_sha256"],p[f]["inputs"])
print(m["inputs"], m["runs"]["inv_s0"].keys())
print(m['runs']['inv_s0']['directory'])
runs=[json.loads((Path(os.environ["DWM_CKPT"])/"enc"/name/"run.json").read_bytes()) for name in ("inv_s0","inv_k4_s0")]
print(runs[0].keys());print([k for k in runs[0] if runs[0][k]==runs[1][k]])
print(p["models"]["inv_s0"].keys())
PY``
- ``"$PY" - <<'PY'
from dwm.eval import panels,perm_obs as perm
from pathlib import Path
import numpy as np, os
exp = Path(os.environ["DWM_EXP"]) / "F1"
m,d,h,c,s=panels.checked(exp/"runs.json")
print(len(m["runs"]),len(h["heads"]),perm.intervention(m,exp))
with np.load(exp/'probes.by_game.npz',allow_pickle=False) as z:
 v='h_pre/mlp/own'
 scores=perm.skills(z,sorted(d["controls"]),v,perm.draws(128,d["design"]["bootstrap"],False))
 for k in scores:
    for name,val in perm.estimates(scores[k],perm.FIELDS).items():
        perm.aligned(val,d["table"][f"{k}/{v}/{name}"]["scores"]["skill"])
 print("aligned scores",len(scores)*14)
PY``
- ``export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
bash scripts/mem_guard.sh --provisional 3
bash "$SRC"/scripts/sync_wsl.sh
"$PY" -m pytest tests/test_perm_statistics.py tests/test_persistence.py -q --tb=short
cd "$DWM" && $PY -m pytest tests/test_gym.py -q -k perm && $PY -m dwm.eval.perm_obs --persistence-split train --probe-split val_a --games 128 --lags 1,2,4,8,16 --encoders $DWM_EXP/F1/runs.json --compare inv_s0,inv_k4_s0 --out $DWM_EXP/F1/perm_obs.json
"$PY" tools/audit_perm.py``
- ``"$PY" - <<'PY'
from pathlib import Path
import csv,os,collections
from dwm.registry import access
from dwm.train.matrix_source import sealed
access.require("val_a",phase="F1");access.require("rpar_train",phase="F1")
exp=Path(os.environ["DWM_EXP"])/"F1"
r=list(csv.DictReader((exp/"PERM_OBS.tsv").open(),delimiter="\t"))
for key in sorted({i["model"] for i in r}):
    out=[]
    for group in ("families","scalars","continuous","discrete"):
        s=[i for i in r if i["group"]==group and i["model"]==key]
        cs=collections.Counter(i["evidence"] for i in s)
        val=[float(i["rho"]) for i in s if i["rho"]!="None"]
        out.append("/".join(str(cs[k]) for k in ("negative","unresolved","positive","undefined")))
        if group=="families":
            out.append("%.3f..%.3f"%(min(val),max(val)) if val else "undefined")
    print(key,*out)
d=sealed(exp/"perm_obs.json")
for key,r in d["views"].items():
  z=r["gap_k4_minus_k1"]["families"]
  print(key, " ".join(f"{k}={z[k]['value']:.5f}" for k in ["action","action_frame","hitlag_left","shield"]))
print("revision",d["code_rev"])
PY``

Aprobado. 16 pruebas sintéticas en copia y, tras sincronizar la revisión, 12 de cálculos y 4 del comando literal. Coinciden los 512 juegos de train, 128 de V_a y 4.096 observaciones de F1-3. Se reprodujeron las puntuaciones e IC frente a T-F1-04, incluidas las diferencias aleatorio menos modelo. Se recalcularon 3.520 asociaciones y verificaron contadores de 10.000 réplicas por partida, incluso los controles constantes. Para nueve familias L0 dio 40 IC negativos de 40 y cada media de inv, noinv e invperm dio 40 positivos. En la intervención de igual presupuesto G4 menos G1, 11 negativos, 24 que incluyen cero y 5 positivos. Compatible con L0, incompatible con una explicación universal y ambigua para la intervención. El consejo descarta la prueba sintética opcional en esta campaña y mantiene la selección prevista en el banco. Huella de perm_obs.json 481d35044810be45501bf65c1c335b6ee86fbe3996ca46929b9dfe5803ab2fea.

Revisión f4ca5fb3411e5ff94a4aa89874751c4fa8012d6ed75563e06c8055bbb683a1b8

## T-F0-15b · DONE · 2026-12-13T08:20:26Z · 586 s

`$DWM_REG/pusht_watch.jsonl` registry/pusht_reviews.json, 11_LECCIONES_JEPA_PUSHT.md §§5 y 7, DWM/experiments/{F1,F2,F5}/AMENDMENTS.md.

- ``cd "$DWM" && $PY -m dwm.registry.pusht_watch --root "/mnt/c/Users/Álvaro Schwiedop/Desktop/KriptaStudios/investigacion-encoder-jepa-pusht" --maxdepth 5 --out $DWM_REG/pusht_watch.jsonl (6 pasadas totales con las cinco denegaciones)``
- ``Get-Content -Raw -Encoding UTF8 sobre los informes y decisiones de las dos raíces autorizadas, con reparto del consejo. Cotejo de la versión normativa de 11 línea por línea y por columna.``
- ``"$PY" -m dwm.registry.gates run G-VIGIA``
- ``Validación con dwm.registry.records.records de las últimas 59 líneas, sus huellas, la revisión de cada fichero y la existencia de las tres enmiendas.``

APROBADO. Relectura adicional de F0 y F1. La actividad posterior al séptimo corte requirió cinco denegaciones de huellas sin revisar antes del cierre de 08:18:15 UTC. El consejo revisó los informes y decisiones de los árboles autorizados, con lectura íntegra de las novedades de §5 y de los .md nuevos en las dos raíces. 115 ficheros diferentes, 59 valoraciones, 36 cerradas, 9 parciales y 14 pendientes. G-VIGIA PASS, 1 prueba y cotejo de las 115 huellas con las 59 líneas y las tres enmiendas. El panel de fase confirma +31,375 pp [26,73,36,10] sobre la densa. Se mantienen S-geo y H y la comprobación por rival. El selector habilita estudiar el ahorro tras F5 con salvaguarda temprana. El detector reactivo pierde y el actor protegido sigue sin superar la regla conjunta. Se conservan la actualización por frame, P en SIM real, L8 exploratoria y el banco de evaluación. Sin contradicción que active 09. La nueva evidencia de uso compartido del proveedor exige comprobar también la holgura conjunta antes de un nuevo alquiler. Al cotejar el plan se detectó una edición anterior de tres filas históricas y una celda de fuente en 11. Se restituyeron literalmente las originales y se comprobaron todas las diferencias fuera del estado de §5 y de la tabla de §7. El vigilante sigue siendo obligatorio al empezar las próximas fases.

Revisión b65334102cd76a821f55bc97e2c99fd96a53bc3ccc55a56ced0bd4a582a078cb

## 13 de diciembre de 2026 · 08:33 UTC · revisión de recursos de F0 y F1

Se inspeccionaron los espacios de trabajo con `df -B1 /mnt/c /`, `du -sh "$G"/dwm-check.*` y `Get-PSDrive -PSProvider FileSystem`. Bajó el espacio libre del host hasta 21,64 GiB. La reserva de lanzamiento sigue en 20 GiB. Dentro de WSL se retiraron a mano 27 duplicados de código temporal generados por `sync_wsl.sh --unit-copy`. Se verificaron la ruta absoluta bajo el directorio G, el usuario, el modo 0700, la estructura, el único enlace de vendor, la ausencia de datos y registros, que no eran directorios de trabajo activos y que tenían más de media hora. Se exceptuaron los tres últimos y un directorio que no pasó todos los controles. Se liberaron 878.485.504 bytes en ext4 para reutilizarlos sin asumir que decrezca el disco virtual en Windows. Las copias base, archivos versionados, resultados, manifiestos, datos y pesos se mantienen.

A las 08:30 UTC se repitió la consulta de estado y facturación de los cuatro arrendamientos propios y `"$PY" tools/audit_leases.py --publish`. Los cuatro pods constan eliminados. Tres cargos publicados suman 1,24218102 USD y el cuarto queda por conciliar. Evidencia en `experiments/F1/COMPUTO_8bb784598a95.md`.

## 13 de diciembre de 2026 · 08:40 UTC · T-F0-18, nueva comprobación de la referencia

Se consultó con GitHub la diferencia entre la revisión de referencia de [Mateo](https://github.com/mateo19182/melee-llm/tree/ad90304efeb48e5d0b52a0fed23ceb0515957e99) y `main` después de releer `git symbolic-ref --short HEAD` y `git rev-parse HEAD` en la copia pública. El comparador de GitHub indicó `identical`, con cero commits de diferencia en ambos sentidos. Duración de la comprobación 13 s. APROBADO. Sin cambios en B3 ni en los pesos disponibles respecto a esa revisión.

## T-F0-10 · DONE · 2026-12-13T08:42:24Z · 4204 s

`present.py`, `DWM/tests/{test_causality,test_leaks}.py` M/train/farm/{present_adapter,present_checker,faynt}.py, M/train/tests/{adapter_cases,oracle_cases,test_present_adapter,test_present_parity,test_present_d0}.py, DWM/tests/causal_cases.py, DWM/experiments/F0/{AMENDMENTS.md,source_files_b65334102cd76a82.json,oracles_b65334102cd76a82.json}.

- ``G-ARNES` y `G-ORACULOS``
- ``bash scripts/mem_guard.sh --provisional 3
sha=b65334102cd76a821f55bc97e2c99fd96a53bc3ccc55a56ced0bd4a582a078cb
test "$("$PY" -c 'from dwm.registry.records import code_revision; print(code_revision())')" = "$sha"
bash scripts/sync_wsl.sh --archive-active "$sha"
du -sh "$G"/dwm-archives/"$sha"``
- ``set -euo pipefail
source ~/melee-farm/dwm-code/scripts/env.sh
cd "$DWM"
"$PY" - <<'PY'
import os,json
from pathlib import Path
from dwm.registry.records import tree, sha, canonical, publication, file_sha, code_revision
manifest={name:tree(Path(os.environ[name])) for name in ("DWM","MD")}
revision=sha(manifest)
assert code_revision()==revision
path=Path(os.environ["DWM_EXP"])/"F0"/("source_files_"+revision[:16]+".json")
if path.exists():
    assert path.read_bytes()==canonical(manifest)
else:
    publication(path,canonical(manifest))
assert file_sha(path)==revision
print(path.name,revision,{k:len(v) for k,v in manifest.items()},path.stat().st_size)
PY``
- ``export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
bash "$SRC"/scripts/sync_wsl.sh
"$PY" -m dwm.registry.runtime
cd "$MD"
"$PY" -m pytest -q --tb=short train/tests/test_present_checker.py train/tests/test_present_adapter.py train/tests/test_delay_queue.py -k 'not slow'
"$PY" - <<'PY'
import sys
sys.path.insert(0,"train/tests")
from oracle_cases import run_pair
for a,d in (('Ematched',6),('Efull',12)):print(run_pair(a,d,smoke=True))
PY``
- ``export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
cd "$MD"
"$PY" -m pytest train/tests/test_present_parity.py -q --tb=short -rP -k 'adapter_gamestate_row_roundtrip'``
- ``bash scripts/sync_wsl.sh --unit-copy``
- ``cd "$DWM" && "$PY" -m pytest tests/test_causality.py tests/test_leaks.py -q --tb=short -rP -k 'truth_perturbation or sentinel or interfaces or whitelist or telemetry_rate'``
- ``bash "$SRC"/scripts/sync_wsl.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
bash scripts/mem_guard.sh --provisional 3
export PYTEST_ADDOPTS='-rP --tb=short'
cd "$DWM" && $PY -m dwm.registry.gates run G-ORACULOS``
- ``export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
bash "$SRC"/scripts/sync_wsl.sh
cd "$MD"
"$PY" -m pytest train/tests/test_present_adapter.py -q --tb=short -s -k combined_trigger``
- ``export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
bash "$SRC"/scripts/sync_wsl.sh
cd "$MD"
"$PY" -m pytest train/tests/test_present_adapter.py -q --tb=short -rP
cd "$DWM"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
bash scripts/mem_guard.sh --provisional 3
export PYTEST_ADDOPTS='-rP --tb=short'
cd "$DWM" && $PY -m dwm.registry.gates run G-ORACULOS
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
bash scripts/mem_guard.sh --provisional 3
export PYTEST_ADDOPTS='-rP --tb=short'
cd "$DWM" && $PY -m dwm.registry.gates run G-ARNES``
- ``export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
bash "$SRC"/scripts/sync_wsl.sh
cd "$MD"
"$PY" -m pytest train/tests/test_present_d0.py -q --tb=short -k "wm_bypassed_at_d0 or causal_arm_never_reads"
"$PY" -m pytest train/tests/test_present_adapter.py -q --tb=short -rP
cd "$DWM"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
bash scripts/mem_guard.sh --provisional 3
export PYTEST_ADDOPTS='-rP --tb=short'
cd "$DWM" && $PY -m dwm.registry.gates run G-ORACULOS
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
bash scripts/mem_guard.sh --provisional 3
export PYTEST_ADDOPTS='-rP --tb=short'
cd "$DWM" && $PY -m dwm.registry.gates run G-ARNES``
- ``export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
bash "$SRC"/scripts/sync_wsl.sh
cd "$DWM" && "$PY" -m pytest tests/test_causality.py tests/test_leaks.py -q --tb=short -rP -k 'truth_perturbation or sentinel or interfaces or whitelist or telemetry_rate'
cd "$MD"
"$PY" -m pytest train/tests/test_present_d0.py -q --tb=short -k "wm_bypassed_at_d0 or causal_arm_never_reads"
"$PY" -m pytest train/tests/test_present_adapter.py -q --tb=short -rP
cd "$DWM"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
bash scripts/mem_guard.sh --provisional 3
export PYTEST_ADDOPTS='-rP --tb=short'
cd "$DWM" && $PY -m dwm.registry.gates run G-ORACULOS
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
bash scripts/mem_guard.sh --provisional 3
export PYTEST_ADDOPTS='-rP --tb=short'
cd "$DWM" && $PY -m dwm.registry.gates run G-ARNES``
- ``export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export CUDA_VISIBLE_DEVICES=""
cd "$MD"
PYTHONPATH="$MD/train/tests:$PYTHONPATH" "$PY" - <<'PY'
from test_present_adapter import _case
from dwm.data.raw_control import PhysicalCodec, decode_raw
from farm import present_adapter as adapter
from farm.faynt import NEUTRAL, controller_of
from farm.common import flatten
from melee_llm.sim.state import controller_state_from_raw
from slippi_db.parse_libmelee import get_controller
from collections import Counter
import itertools, numpy as np
ad,ctx,gs=_case()
adapter.ea_actions=lambda:frozenset((31,32))
pad=PhysicalCodec(1)
maximum,counts,examples=Counter(),Counter(),{}
n=0
for i,bits in enumerate(itertools.product([0,1],repeat=8)):
    for j,tr in enumerate((0.,.137,.35,.415,.68,.805,1.)):
        rival=NEUTRAL.copy()
        rival[5:]=bits
        rival[4]=tr
        rival[:4]=[((i*11+j+3*k)%161)/160 for k in range(4)]
        raw=pad.raw(rival)
        gs.players[1].controller_state=controller_state_from_raw(raw)
        live=get_controller(gs.players[1].controller_state)
        row=adapter.gamestate_to_row(gs,(2,1))
        n+=1
        for path,delivered in [('ea',adapter.adapted_game(ctx,0,gs)),('raw',adapter.present_game(ctx,0,row,opp_ctrl14=decode_raw(raw)))]:
            assert delivered.p0.controller==controller_of(ctx.last_chosen13[0])
            actual=dict(flatten(delivered.p1.controller))
            truth=dict(flatten(live))
            assert actual.keys()==truth.keys()
            for field,value in truth.items():
                diff=abs(float(value)-float(actual[field]))
                label=path+'/'+field
                maximum[label]=max(maximum[label],diff)
                if diff>adapter.ADAPTER_TOL['p1.controller.'+field]:
                    counts[label]+=1
                    examples.setdefault(label,dict(expected=value,found=actual[field],bits=bits,raw=raw))
print(n,dict(maximum),counts,examples)
assert not counts and n==1792
PY``
- ``export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export CUDA_VISIBLE_DEVICES=""
"$PY" -m dwm.registry.runtime
"$PY" - <<'PY'
from dwm.fixtures import load_fixture, require_fixtures
from farm.present_adapter import ea_actions
from melee_llm.sim.state import _action
import numpy as np
from collections import Counter
require_fixtures()
obs=load_fixture("trace_v1")["obs"]
known=ea_actions()
d=2
raw=obs["slots"]
out=Counter()
physical=Counter()
changes=Counter()
for lane in range(2):
 for port in range(2):
    pupil=raw[:,lane][raw[:,lane]["source_player"]==port]
    assert len(pupil)==2000
    actions=[_action(int(i)) for i in pupil["action_id"]]
    for t in range(d,len(actions)):
        a=actions[t]
        if a.value in known:continue
        physical[(int(a.value),str(a.name))]+=1
        out[(lane,port+1)]+=1
        if actions[t-d]!=a:changes[(lane,port+1)]+=1
print("unseen RFOX actions",physical,"slots",out,"changed vs F",changes)
print("masked positions",2*sum(out.values()),"changed positions",2*sum(changes.values()))
assert 2*sum(out.values())==516
PY``
- ``export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export CUDA_VISIBLE_DEVICES=""
"$PY" -m dwm.registry.runtime
PYTHONPATH="$DWM/tests:$PYTHONPATH" "$PY" - <<'PY'
import os,itertools,time,sys,cProfile,pstats,io
import numpy as np, torch
from test_causality import _CPUModel,_ToyStep
from transformers import AutoModel
from dwm.fixtures import Identity,AddControl,load_fixture,frames,SEEDS
from farm import faynt,present
from farm.common import Frame
from unittest.mock import patch
torch.set_num_threads(1)
trace=load_fixture('trace_v1')
k=8
index=np.arange(k)%2
for arm in ('A','Ematched','Ea'):
 with patch.object(AutoModel,"from_pretrained",side_effect=lambda *a,**kw:_CPUModel((Identity(),AddControl()))),patch.object(faynt,"TapeStep",_ToyStep):
    b=present.FayntPresentBrain("present:10M-Arena,arm="+arm+",delay=6,own=1,tape=1",[(i,(i//2)%2+1) for i in range(k)],graph=False,dwm=True,
            campaign_seed=1,game_seeds=[int(SEEDS[j]) for j in index],role="policy")
    source=[Frame(f.obs[index],f.inputs[index],f.has_input[index],f.fresh[index],f.active[index]) for f in itertools.islice(frames(trace),264)]
    for f in source[:8]: b.act(f)
    start=time.monotonic()
    for f in source[8:136]: b.act(f)
    print(arm,'8 copied CPU lanes, toy, 128 frames, mean ms',round(1000*(time.monotonic()-start)/128,4))
    prof=cProfile.Profile()
    prof.enable()
    for f in source[136:]: b.act(f)
    prof.disable()
    s=io.StringIO()
    prof=pstats.Stats(prof,stream=s).strip_dirs().sort_stats('cumtime').print_stats(16)
    print(s.getvalue())
PY``
- ``Verificación independiente de los diez resúmenes contra parity_ec6a916aee010616.json mediante ast.literal_eval, canonical y file_sha. Relectura de test_gates.jsonl y validación de T-PAR-03/06/10 antes de publicar oracles_b65334102cd76a82.json.``

APROBADO. En el primer humo, 57 pruebas y dos referencias de 36 decisiones válidas. T-PAR-06 en 7,99 s y cinco pruebas de causalidad y fuga en copia. La primera G-ORACULOS dio 4+5 en 54,10 y 12,78 s. Tres controles adicionales fallaron para Z combinado con L o R por una diferencia de 91/140. Se corrigió la prioridad del gatillo digital del rival y pasaron los once controles del adaptador. Después G-ORACULOS volvió a pasar y G-ARNES dio 65 aprobaciones y un fallo en 1.336,71 s. El atajo de D0 tocaba el atributo de estado verdadero. El primer arreglo pasó los dos controles de D0 pero dejó de exponer la perturbación al distribuidor en T-CAUS-01, con un fallo y cuatro aprobaciones. Se eliminó el atributo persistente. El parámetro privilegiado es local al frame y el distribuidor solo lo entrega a los oráculos, con copia separada para observadores tras decidir. Sin relajar pruebas ni tolerancias. Baterías de la revisión definitiva, en orden, 5 en 15.70s, 2 en 2.65s, 11 en 2.73s, 4 en 64.25s, 5 en 14.58s, 66 en 2048.85s, 14 en 7.10s. G-ORACULOS y G-ARNES PASS. T-PAR-03 comparte E-matched con T-PAR-10. Las cuatro comparaciones con A0 y A0w en D6 y D12 cubren 3.600 decisiones únicas y E-full coincide entre ambos D. El control de eventos de E-matched cubre 900. Causalidad con la traza de dos carriles a D6, 3.988 decisiones, perturbación conocida y observadores a tres frecuencias. Se repetirá con el registrador real en T-F0-13. T-PAR-06 acredita 7.992 mandos propios exactos y 1.182.816 campos sin diferencias imprevistas. En el recuento independiente, las 516 posiciones OTHER corresponden a ENTRY, ENTRY_START y ENTRY_END, de las que 32 cambian al sustituir por F. FoD e ítems sin casos positivos en esa traza, con cobertura sintética separada. 1.792 combinaciones suplementarias de mando en las dos rutas, sin diferencias. Se midió en CPU el coste de procesar 128 frames de ocho carriles de la traza con actor de juguete, sin usar la medida para decidir JOBS. Los diez resúmenes de T-F0-09 y sus 26.149 comparaciones se reproducen íntegramente. Evidencia oracles_b65334102cd76a82.json. La captura opcional con --archive-active se rechazó porque está reservada a la revisión sellada de la matriz F1. Se mantuvo la restricción y se guardó un inventario con los SHA-256 de los 184 y 383 ficheros de DWM y MD, cuyo hash canónico coincide con la revisión de ambas puertas. Validación técnica, sin resultado competitivo.

Revisión b65334102cd76a821f55bc97e2c99fd96a53bc3ccc55a56ced0bd4a582a078cb

## T-F1-06 · DONE · 2026-12-13T09:00:28Z · 6076 s

`dwm/eval/gym.py` DWM/dwm/eval/gym_{inputs,geometry,reading,future,faynt,axes,schema,snapshot}.py, dwm/train/{pack_gym,worker_gym,worker_gym_flow,gym_provider,lease,worker_io}.py, configs/gym_F1.json, tools/{audit_gym.py,audit_leases.py,gym_view.py,gym_view.html}, tests/{test_gym.py,test_gym_*.py,test_transfer.py,test_audit_leases.py}, experiments/F1/{AMENDMENTS.md,gym_provider.json,gym.json,GIMNASIO.tsv,GIMNASIO_FUTUROS.tsv,GIMNASIO.html,COMPUTO_*.md}, G/dwm-ckpt/{gym,offsite}, registry/{runpod_costs,compute_log}.jsonl. experiments/F1/source_files_6bf5acada5cc5fa5.json.

- ``cd "$DWM" && $PY -m pytest tests/test_gym.py -q -k "gym_reports" && $PY -m dwm.eval.gym --runs $DWM_EXP/F1/runs.json --dists replays --steps 0,500,1000,2000,4000,final --out $DWM_EXP/F1/gym.json``
- ``bash scripts/sync_wsl.sh --unit-copy``
- ``"$PY" -m pytest tests/test_gym_inputs.py tests/test_gym_worker.py tests/test_gym_geometry.py tests/test_gym_future.py tests/test_gym_reading.py tests/test_gym_faynt.py tests/test_transfer.py -q --tb=short``
- ``bash scripts/mem_guard.sh --provisional 3
"$PY" -m dwm.train.pack_gym --pack``
- ``"$PY" -m dwm.train.pack_gym --check 3e8075e8ad9860b1e4d91b699124917e6d8fe62abfd2d209e1fd29371fb25540``
- ``"$PY" -m dwm.train.pack_gym --execute 3e8075e8ad9860b1e4d91b699124917e6d8fe62abfd2d209e1fd29371fb25540``
- ``"$PY" -m dwm.train.gym_provider --allocation f1-fbd84060d5ba8ba6d555007b``
- ``export CUDA_VISIBLE_DEVICES=""
"$PY" -m dwm.registry.runtime
"$PY" - <<'PY'
from pathlib import Path
import os,torch,numpy as np
from dwm.eval import panels,gym,gym_inputs,gym_snapshot as snaps,gym_faynt
from dwm.train import gym_provider
from dwm.registry.records import canonical,sha
exp=Path(os.environ["DWM_EXP"])/"F1"
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
m,d,h,c,s=panels.checked(exp/"runs.json")
train,valid=gym.read_panels(c,s,d)
def prefix(a,n):
    b={k:v[:n] if type(v) is np.ndarray else v for k,v in a.items()}
    b["truth"]={k:{field:t[:n] for field,t in group.items()} for k,group in a["truth"].items()}
    return b
v=prefix(valid,64)
t=prefix(train,128)
buttons,sticks,_=gym_faynt.decisions(v['rows'][:,:16],v['external'],v['frames'],'cpu')

ro=gym_provider.Readouts(h,exp/"gym_provider.json")
seen=set()
uses=set()
endpoints=0
n=0
from dwm.eval import field_heads,gym_axes
from dwm.data import leak
for enc,native,step,raw,origin in gym.endpoints(m,s,c,d):
    digest=enc.details["encoder_sha256"]
    key=enc.name
    n+=int(bool(native))
    endpoints+=1
    assert (key,step) not in seen
    seen.add((key,step))
    identity=snaps.identity(enc,native,d)
    assert identity["encoder_sha256"]==digest
    uses.add(sha(identity))
    if (key,step) in (("l0_s1","final"),("rnd_l0_s0","final"),("inv_s2","500"),("inv_k4_s0","4000"),("inv64_s0","0")):
        x,y,changed=snaps.features(enc,t,v,"cpu",128)
        for i,rep in enumerate(("h_pre","z_post")):
            sub=lambda a:{k:z[i] for k,z in a.items()}
            actual=snaps.forecast(native,y[0][i],"cpu",128) if i else None
            heads={q:ro.get(key,rep,q,digest)[0] for q in ("linear","mlp")}
            vals=gym_axes.measure(t,v,sub(x),sub(y),sub(changed),heads,buttons,sticks,tuple(leak.authority().CONT),"cpu",actual)
            assert all(v["n"]==64 for v in vals["information"]["mlp"].values())
            print("cpu readthrough",key,step,rep,len(canonical(vals)),bool(actual),flush=True)
    for rep in ("h_pre","z_post"):
        for q in ("linear","mlp"):
            state,proof=ro.get(key,rep,q,digest)
            assert state["head"]==q
            if step=="final":assert proof["source"]=="F1-3"
assert endpoints==98 and n==78
print("checked all",endpoints,"frozen",n,"native",len(uses),"unique")
PY``
- ``"$PY" -m pytest -q tests/test_gym*.py tests/test_transfer.py -k 'not test_probe_evaluator' --tb=short``
- ``cd "$DWM" && $PY -m pytest tests/test_gym.py -q --tb=short -k gym_reports
"$PY" -m pytest -q tests/test_gym*.py tests/test_transfer.py -k 'not test_probe_evaluator' --tb=short``
- ``export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
"$PY" -m dwm.registry.runtime
"$PY" - <<'PY'
from pathlib import Path
import os,torch,numpy as np
from dwm.eval import panels, gym_faynt, gym_inputs, matrix_probes, field_heads
from dwm.data import mirror
from dwm.train import gym_provider
exp=Path(os.environ["DWM_EXP"])/"F1"
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
m,d,h,c,s=panels.checked(exp/"runs.json")
with mirror.load("val_a",catalog=c,limit=128) as p:
    v=gym_inputs.panel(p,d["design"],s)
    assert v["meta"]==d["validation"]
    print(v["rows"].shape)
x=v["rows"][:64,:16]
b,l,identity=gym_faynt.decisions(x,v["external"][:64],v["frames"][:64],"cuda")
print(b.shape,l.shape,identity["neutral_button_label"],np.max(abs(b.sum(1)-1)))
enc=matrix_probes.encoder("inv_s0",m["runs"]["inv_s0"],s,m["inputs"],m["code_rev"])
enc.module.to("cuda")
with torch.no_grad():hpre,_=enc.encode(torch.from_numpy(x).cuda(),torch.from_numpy(v["stage"][:64]).cuda())
state,which=gym_provider.Readouts(h).get("inv_s0","h_pre","linear",enc.details["encoder_sha256"])
print(which,len(field_heads.predict(state,hpre.cpu(),"cuda")))
PY``
- ``export CUDA_VISIBLE_DEVICES=""
"$PY" -m dwm.registry.runtime
"$PY" - <<'PY'
from pathlib import Path
import os,torch,numpy as np
from dwm.eval import panels,gym,gym_inputs,gym_snapshot as snaps,gym_faynt
from dwm.train import gym_provider
from dwm.registry.records import canonical,sha
exp=Path(os.environ["DWM_EXP"])/"F1"
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
m,d,h,c,s=panels.checked(exp/"runs.json")
train,valid=gym.read_panels(c,s,d)
def prefix(a,n):
    b={k:v[:n] if type(v) is np.ndarray else v for k,v in a.items()}
    b["truth"]={k:{field:t[:n] for field,t in group.items()} for k,group in a["truth"].items()}
    return b
v=prefix(valid,64)
t=prefix(train,128)
buttons,sticks,_=gym_faynt.decisions(v['rows'][:,:16],v['external'],v['frames'],'cpu')
for key in ("inv_k4_s0","sup64_s0"):
    enc,native=snaps.snapshot(m,s,key,"final")
    x,y,changed=snaps.features(enc,t,v,"cpu",128)
    from dwm.eval import gym_axes
    from dwm.data import leak
    ro=gym_provider.Readouts(h)
    for i,rep in enumerate(("h_pre","z_post")):
        sub=lambda data:{k:z[i] for k,z in data.items()}
        actual=snaps.forecast(native,y[0][i],"cpu",128) if i else None
        heads={q:ro.get(key,rep,q,enc.details['encoder_sha256'])[0] for q in ("linear","mlp")}
        vals=gym_axes.measure(t,v,sub(x),sub(y),sub(changed),heads,buttons,sticks,tuple(leak.authority().CONT),"cpu",actual)
        print(key,rep,sorted(vals),len(canonical(vals)),bool(actual),flush=True)
print('CPU endpoint pipeline OK')
PY``
- ``export CUDA_VISIBLE_DEVICES=""
"$PY" -m pytest -q -m "not sim and not weights and not slow and not data" \
 tests/test_gym*.py tests/test_audit_leases.py tests/test_transfer.py tests/test_field_scores.py \
 tests/test_field_heads.py tests/test_batched_probes.py tests/test_matrix_recovery.py \
 tests/test_probe_matrix.py tests/test_matrix_validation.py tests/test_perm_statistics.py --tb=short``
- ``"$PY" -m pytest tests/test_gym_view.py -q --tb=short``
- ``node - (Playwright/Chromium, fichero HTML de prueba, sin red, 1440, 768, 390 y 320 píxeles, interacción paso y filtro)``
- ``"$PY" -m pytest tests/test_audit_leases.py -q --tb=short``
- ``GET /pods/{id} y GET /billing/pods por asignación con lease.api, validación de los 293 ficheros y sus hashes, "$PY" tools/audit_leases.py --publish``
- ``export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export CUDA_VISIBLE_DEVICES=""
"$PY" -m dwm.registry.runtime
"$PY" - <<'PY'
from pathlib import Path
import os,torch,numpy as np
from dwm.eval import panels,gym,gym_inputs,gym_snapshot as snaps,gym_faynt
from dwm.train import gym_provider
from dwm.registry.records import canonical,sha
exp=Path(os.environ["DWM_EXP"])/"F1"
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
m,d,h,c,s=panels.checked(exp/"runs.json")
train,valid=gym.read_panels(c,s,d)

import io,csv,runpy,time,resource
from dwm.eval import gym_schema,gym_axes
from dwm.data import leak
a=runpy.run_path("tools/audit_gym.py")
start=time.monotonic()
print("frozen anchors",len(train["games"]),len(valid["games"]),flush=True)
b,stick,meta=gym_faynt.decisions(valid['rows'][:,:16],valid['external'],valid['frames'],'cpu')
assert meta['anchors']==4096 and meta['sampling'] is False
print("CPU policy reference",b.shape,stick.shape,round(time.monotonic()-start,1),flush=True)
ro=gym_provider.Readouts(h,exp/"gym_provider.json")
key="inv_k4_s0"
for step in ("2000","final"):
    enc,native=snaps.snapshot(m,s,key,step)
    x,y,changed=snaps.features(enc,train,valid,"cpu",d['design']['encoder_batch'])
    print("full CPU",key,step,"encoded",round(time.monotonic()-start,1))
    for i,rep in enumerate(("h_pre","z_post")):
        sub=lambda aa:{k:z[i] for k,z in aa.items()}
        actual=snaps.forecast(native,y[0][i],"cpu",d['design']['encoder_batch']) if i else None
        heads={q:ro.get(key,rep,q,enc.details['encoder_sha256'])[0] for q in ("linear","mlp")}
        vals=gym_axes.measure(train,valid,sub(x),sub(y),sub(changed),heads,b,stick,tuple(leak.authority().CONT),"cpu",actual)
        gym_schema._axes(vals,replay=True,expected_native=4*i)
        table,future=io.StringIO(),io.StringIO()
        a["inspect_axes"](vals,[key,step,rep],csv.writer(table),csv.writer(future))
        assert len(table.getvalue().splitlines())==4 and len(future.getvalue().splitlines())==20+i*4
        print("validated cpu schema",step,rep,"elapsed",round(time.monotonic()-start,1),"RSS",resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        if step=="final":print("independent CPU check of GPU endpoint",snaps.verify_points(vals,key,rep,d))
print("memory-only validation passed")
PY``
- ``export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
cd "$DWM"
"$PY" -m dwm.registry.runtime
bash scripts/mem_guard.sh --provisional 3
free -g
df -h / /mnt/c /mnt/d
nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu,temperature.gpu --format=csv,noheader
test -z "${DWM_GYM_JSON-}"
set -o pipefail
cd "$DWM" && $PY -m pytest tests/test_gym.py -q -k "gym_reports" && $PY -m dwm.eval.gym --runs $DWM_EXP/F1/runs.json --dists replays --steps 0,500,1000,2000,4000,final --out $DWM_EXP/F1/gym.json
"$PY" tools/audit_gym.py
"$PY" tools/gym_view.py
"$PY" - <<'PY'
from pathlib import Path
import os,json
from dwm.registry.records import records,file_sha,sha
from dwm.registry import access
root=Path(os.environ["DWM_EXP"])/"F1"
data=json.loads((root/"gym.json").read_bytes())
rows=records(access.registry()/"compute_log.jsonl")
policy=data["distributions"]["replays"]["policy"]
keys={sha(data["context"]),sha(dict(data["context"],policy_sha256=sha(policy)))}
study=[r for r in rows if r.get("context_sha256") in keys]
endpoints=[r for r in study if r["mode"]=="gym_replays"]
print('coverage',len(endpoints),len(study))
print('GPU_h',sum(r["gpu_h"] for r in study),'max_RSS',max(r["max_rss_bytes"] for r in endpoints),'max_allocated',max(r["allocated_bytes"] for r in endpoints))
for f in ["gym.json","GIMNASIO.tsv","GIMNASIO_FUTUROS.tsv","GIMNASIO.html"]:print(f,file_sha(root/f),(root/f).stat().st_size)
PY``
- ``Relectura con matrix_source.sealed de cada evaluación y compute_log.jsonl. Comprobación de inventario y tiempos de las 80 ejecuciones por identidad, y medias por semilla y eje sin combinación de métricas. Inventario del espejo por records.tree y SHA-256 canónico.``
- ``node - (Playwright/Chromium en GIMNASIO.html real, anchos 1440,768,390 y 320, interacciones y sin red)``

APROBADO. Se verificó la huella de las 60 codificaciones distintas de 70 instantáneas de entrenamiento y las dos familias de sondas en ambas anchuras. Se corrigieron la clave de tamaño de grupo y el exceso de tamaño del paquete antes de asignar recursos. 51 pruebas en 2,79 s. La copia de entrenamiento comprimida ocupó 149.364.329 bytes de 316.231.543, envío total 170.724.081 bytes. Cuarto alquiler RTX 4090, 07:34:45–07:54:55 UTC, 0,89 USD/h. Se entrenaron 240 sondas intermedias solo en train. 0,278367 GPU-h de cálculo, 17 ficheros descargados con 535.277.484 bytes y retirada confirmada del pod y disco. El proveedor de lecturas 09640bdc784ff58771f45be0d1800b45634a6b870f985e4e3ffd182aa747a609 pasó el control local en CPU de 32 ejemplos por encoder y dos representaciones, diferencia máxima 0,0000190735. Las medidas finales reutilizan las sondas congeladas de F1-3. En las comprobaciones locales se rechazó correctamente una ruta de pesos que señalaba una copia de pruebas. Se usó la ruta oficial. Verificación CPU de las 98 instantáneas con 80 identidades de evaluación y 78 predictores nativos. Humo de Faynt con 64 historias y dos instantáneas en 128 y 64 ejemplos. En una segunda prueba independiente se midieron en CPU los pasos 2000 y final de inv_k4_s0 con 16.384 y 4.096 anclas, 120 filas finales verificadas contra T-F1-04 en 560,7 s. 63 pruebas iniciales, T-GYM-01 y 74 pruebas de integración, además de 194 sintéticas en 20,39 s. Para el visor se corrigió una importación ambigua y el índice inicial de la prueba de navegador, ocho pruebas aprobadas. La auditoría de alquileres inicialmente rechazó rutas anidadas legítimas. Se unificó la validación con la del receptor y pasaron 12 pruebas, incluidas rutas maliciosas, antes de verificar los 293 ficheros descargados. El comando normativo pasó T-GYM-01 en 4,28 s y cerró gym.json con SHA-256 539a03cb1e2a608dd75f2e1c3d016322a83022b8556820ca7f29c2139ae6b7fc. Auditoría independiente de 98 entradas de 18 encoders, 80 evaluaciones distintas de 76 huellas de encoder, 78 predictores nativos y 2160 lecturas de paso final. Las identidades incorporan también familia, origen de las sondas y predictor. Cinco ejes separados con sensibilidad absoluta y relativa, sin agregación, 784 filas de representación y 4232 de pronóstico. SIM-TRAJ y banco siguen pending hasta T-F2-06. Las 80 mediciones y la referencia de 4.096 ejemplos cubren 0,269505 GPU-h en local, pico 2679078912 bytes de RAM y 131638784 de tensores GPU. El controlador indicó regulación térmica durante algunos intervalos, sin solapar trabajos propios de GPU. La guarda frenó otro lanzamiento de SIM por disco por debajo de 20 GiB, no se alteraron los procesos activos. Se recuperó el margen en C. Visor final de 2742388 bytes comprobado en navegador sin red a cuatro anchos, desde 320 a 1440 píxeles. En H final la media de correlación de distancias con los botones de Faynt fue 0,1442 con inversa y 0,0479 sin ella. En el pronóstico lineal a doce frames para posición propia horizontal, RMSE de 32,34 y 40,30, frente a 12,54 de cinemática. Diagnóstico de replays sin decidir entre variantes ni inferir victorias.

Revisión 6bf5acada5cc5fa583af84e5c89ecebbea58facbee79a3b301f98848351bc1e1

## T-F1-07 · DONE · 2026-12-13T09:14:15Z · 826 s

`$DWM_EXP/F1/REPORT.md` DWM/dwm/registry/{report,report_f1,report_f1_evidence}.py, tests/test_report_f1.py, experiments/F1/{manifest.json,manifest.json.sha256,COMPUTO_4bc5ef4af135.md}.

- ``cd "$DWM" && $PY -m dwm.registry.report check --exp F1 --require variants,hashes,probes,perm_obs,gym:replays --pending gym:simtraj,gym:bank --no-held``
- ``GET oficiales de estado y facturación de los cuatro alquileres por lease.api, validación de descargas y "$PY" tools/audit_leases.py --publish``
- ``bash scripts/sync_wsl.sh``
- ``"$PY" -m pytest tests/test_report_f1.py -q --tb=short``
- ``export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
bash scripts/mem_guard.sh --provisional 3
"$PY" -m dwm.registry.runtime
export PYTEST_ADDOPTS='-rP --tb=short'
export CUDA_VISIBLE_DEVICES=""
"$PY" - <<'PY'
from pathlib import Path
import os,json,re
from dwm.registry.records import records,file_sha,code_revision
r=Path(os.environ["DWM_EXP"])/"F1"
t=(r/"REPORT.md").read_text()
names=re.findall(r'\[[^]]+\]\(([^)]+)\)',t)
assert not (r/"manifest.json").exists()
assert all((r/name).is_file() or name=="manifest.json" for name in names),names
for f in ("gym","perm_obs","probes","runs"):
    assert file_sha(r/(f+".json")) in t
assert json.loads((r/"runs.json").read_bytes())["code_rev"] in t
print("links",len(names),"hashes verified",code_revision())
PY
cd "$DWM" && $PY -m dwm.registry.report check --exp F1 --require variants,hashes,probes,perm_obs,gym:replays --pending gym:simtraj,gym:bank --no-held --write-manifest``
- ``"$PY" - <<'PY'
from pathlib import Path
import os,json
from dwm.registry.records import records,file_sha,sha
p=Path(os.environ["DWM_EXP"])/"F1"
src=p/"manifest.json"
m=json.loads(src.read_bytes())
assert not m["selection"] and m["status"]=="provisional" and m["pending"]==["gym:simtraj","gym:bank"]
assert len(m["variants"])==18 and len(set(m["variants"]))==18
assert sha(m)==file_sha(src)==src.with_suffix(".json.sha256").read_text().strip()
assert all(file_sha(p/name)==expected for name,expected in m["hashes"].items())
print(sha(m), len(m['hashes']),len(m['weights']),list(m['variants']))
print(file_sha(p/"REPORT.md"))
PY``

APROBADO. Cierre provisional de F1 sin selección. Se comprobaron datos y arquitectura de 18 variantes, resultados de las sondas, permanencia y 98 entradas del gimnasio en replays. 22 pruebas sintéticas en 3,16 s. La auditoría real detectó como enlace la raíz autorizada G/w, sin enlaces dentro de F1. Se resolvió exclusivamente el directorio padre y se añadió una prueba que exige rechazar enlaces en la raíz y en los archivos. 23 pruebas aprobadas en 3,43 s, 15 enlaces y 5 huellas del informe comprobados. Publicación de manifest.json y ejecución literal dieron ambas la huella 226f9da9137b84456e410d1568063f4da67e57a60991b2d1ebbc266304776720. Relectura independiente de las 38 huellas y el estado, informe bc8cce82fce9fe33bb1c07b1e992a20c423d7952bc7756be9f2286f706711125. Sin datos reservados, selección aplazada a T-F2-09a y nuevas distribuciones a T-F2-06. Última auditoría de RunPod a las 09:09 UTC, 293 ficheros completos, los cuatro recursos eliminados, apuntes de gasto 1,54325186 USD y cota 1,9515 USD. No se infiere rendimiento competitivo.

Revisión 2557c13ab2f27a0fbc5c98dddcf811da5bb9eb60e20a5c06af80a3b9c5e5e9a4

### 2026-12-13 10:22 UTC · T-F0-11 y T-F0-13 en curso

Ambas dependen de T-F0-10, aprobada. El consejo de método y de aislamiento sigue las dependencias de las filas de 10. Se solapan las pruebas independientes de observadores y de simulación. A las 10:22 han transcurrido 5975 s desde el comienzo de T-F0-11 y 5950 s desde el de T-F0-13, en paralelo. Las órdenes completas, el tiempo de cierre y el estado quedarán en las filas de cada tarea.

| Control | Verificación hasta esta hora |
|---|---|
| T-SHADOW-06 | La copia entre direcciones distintas falló por la representación absoluta. Se comprobó primero la inversión A/B/A en una sola dirección mediante la API nativa de MB. Pasaron 1202 parejas de estados y observaciones, 600 pasos en dos carriles, antes de crear ShadowSim. Prueba sellada en `experiments/F0/copy_matches_38ece10ae68cd10f.json`, SHA-256 `8ce3638b6d9c1cc3f952a14ed65596c5390d9bdd4b19128c1aa52bcbd21718a6`. |
| G-SOMBRA | Dos ejecuciones aprobadas en revisiones intermedias, 11 y 15 pruebas en 531,55 y 601,79 s. En la segunda, T-SHADOW-01 hizo 2084 comparaciones y T-SHADOW-02 hizo 10000 por cada D de 1, 6, 12 y 18 sintético, sin discrepancias. Las pruebas adicionales de estrés detectaron más casos y obligan a repetir la puerta con los cambios. |
| G-DATOS-SIM y T-LEAK-08 | Dos ejecuciones aprobadas en las mismas revisiones intermedias, con 3+4 pruebas en cada una. Con Es y N2 frente a Base, 20014 y 20015, se reprodujeron 155 y 170 pasos con y sin los dos observadores. Se comprueban mandos, huella de trayectoria, aleatoriedad, último estado, terminal, asiento, referencia y manifiesto. |
| T-DET-02 | Dos pasadas oficiales con dos ejecuciones de dos partidas cada una. Igualdad en ambas. Tiempos de 495,20 y 540,36 s. Se está repitiendo el conjunto con la sincronización de opciones de la política. |

Las revisiones intermedias son `40b0cacd1c66c6a4f36a2e8e95b361710c3405c7783b6478d499be94fd5326b1` y `ca4a638ed1a2cedb6ac96b7a6ff3f6d4fe1b126a0f97a1a960af70ae7acc2820`. Evidencias bajo `$DWM_DATA/technical`.

| Registro | SHA-256 |
|---|---|
| test-F0-11.FtRk8K7t | `050bf7e876ba7805b8f2b4774e91513d82d15ec2b986f5a769b3f48378242423` |
| test-F0-13.96068Zwd | `bf40b1e6471207fe662fd61754412a91f2e941cebc08eb42c3cdb39b77238ebb` |
| test-F0-11.IGAKope3 | `2cd1e546e22b3f7c1fa945f06006af4b4ffe2ebc00258a4d81a6f0b2e9c8aaec` |
| test-F0-13.jL0Lo50n | `07e1b80cb9d862b2cd9ee502ffcd013652277d2e773c8fe6231faae243865e9c` |
| test-F0-11-hashes.ptRstIOO | `27a1df43c331737f48e3315e59ce1af5bec1d5094e40bfa30b47c705114cdb87` |

Los fallos adicionales y su justificación están en `experiments/F0/AMENDMENTS.md`. El caso de t=652 queda como prueba repetible en `tests/fixtures/arena652.json` y `registry/baselines/arena652.json`. La prueba del alta y baja simultáneas y la de rechazo de corrupción en los hilos pasaron en 29,16 s. En el ensayo técnico de CPU de 48 carriles, 339558400 bytes de incremento de RSS. No se conceden puertas competitivas por estos ensayos.

A las 10:09 UTC se observó limitación térmica del software de la GPU local a 87 °C y una caída del rendimiento de CPU. Se comprobó con `nvidia-smi -q -d PERFORMANCE,TEMPERATURE` y `Get-CimInstance -ClassName Win32_PerfFormattedData_Counters_ProcessorInformation`. Se evita solapar nuevos ensayos GPU y no se modifica la gestión de energía, la carga ajena o la configuración. Las cifras de tiempos de pruebas no fijan JOBS.

## T-F0-13 · DONE · 2026-12-13T10:27:50Z · 6300 s

`present.py`, `M/train/farm/run.py`, `dwm/data/simlog.py`, `tests/test_data.py` dwm/data/{simlog_io,simlog_schema}.py, dwm/farm/{campaign,launch,observation,physical_observer,reference,telemetry}.py, tests/{simlog_cases,telemetry_cases,test_leaks,test_reference,test_physical_observer,test_observation,test_observation_live,test_observer_flags}.py, M/train/farm/{specs,faynt}.py, experiments/F0/AMENDMENTS.md.

- ``G-DATOS-SIM`; `cd "$DWM" && $PY -m pytest tests/test_leaks.py -q -k telemetry_rate`; `cd "$MD" && $PY -m pytest train/tests/test_regression.py -q -k eager_single_process``
- ``bash scripts/sync_wsl.sh``
- ``$PY -m pytest -q tests/test_observation_live.py tests/test_observer_flags.py tests/test_observation.py tests/test_physical_observer.py tests/test_reference.py --tb=short``
- ``$PY -m pytest -q tests/test_observer_flags.py tests/test_launch.py tests/test_supervisor.py``
- ``cd "$MD" && $PY -m pytest -q train/tests/test_delay_queue.py -k 'unknown_spec_option or strict_options_by_arm or explicit_own_pseed_and_tape or dwm_campaign_rejects_shared_brain'``

APROBADO. G-DATOS-SIM T-DATA-04/05/08 3 passed en 15,50 s, T-LEAK-08 4 passed en 3,96 s y T-DET-02 1 passed en 1588,73 s, dos partidas por ejecución en un proceso, duplicadas. 49 pruebas adicionales aprobadas en 95,19 s. Se observaron Es y N2 contra Base en las semillas 20014/20015, 155/170 frames hasta terminal. Mandos, azar, hashes de trayectorias y cierre fueron idénticos con los observadores activados y desactivados. Reloj de aplicación, D efectivo, historial de mandos disponibles y perspectivas comprobados. La referencia D0 usa caché separada y su muestreo se comprueba desde el reinicio. Opciones supervisadas verificadas además con 80+26+9 casos. En las revisiones anteriores la verificación nativa de Es rechazó el paso antes de entregar observaciones. Se corrigió en T-F0-11 y se repitió esta batería completa sin relajar pruebas. Otras pruebas nativas de continuación de T-F0-11 siguen independientes y pendientes. Evidencia bajo $DWM_DATA/technical/test-F0-13.kw6BndvG, SHA-256 5d49e8ad2484d00598181be757efbabb4912592fde3b1e5c61d43879e1bd5be8. Los intentos previos constan en la nota de las 10:22 UTC. SIM no entrega autoría del KO, de modo que sd_count se conserva sin valor y con motivo documentado en F0/AMENDMENTS.md.

Revisión 8ad0b161d8aea790ddfcda70993d457a2d2d95690e132de344a3d9444114009b

## T-F0-14 · DONE · 2026-12-13T10:46:00Z · 1088 s

— dwm/farm/historical.py, tests/test_historical.py, M/train/tests/test_regression.py, experiments/F0/AMENDMENTS.md, registry/baselines/{G-HIST-FARM,T-DET-03}.json y {B,P1,P2,P0}.history.{claim,json}.

- ``G-HIST-FARM` (≈ 30 min de granja)``
- ``bash scripts/sync_wsl.sh``
- ``bash scripts/mem_guard.sh --provisional 3 && $PY -m dwm.registry.runtime``
- ``sha256sum sobre dos modelos y configs de Faynt, ONNX original y por lotes de Phillip y libmelee_core.so release``
- ``$PY -m pytest -q tests/test_historical.py``
- ``cd "$MD" && $PY -m pytest train/tests/test_regression.py -q --collect-only -k 'reproduce_mateo or canonical_identical or graph_noise'``
- ``PYTHONPATH=. $PY -m farm.run --help en train de ambos árboles y verificación de orígenes, sin partidas``
- ``$PY -m dwm.farm.historical && $PY -m dwm.registry.gates run G-HIST-FARM``
- ``PYTHONPATH=. $PY -m farm.run faynt:10M-Arena/FOX faynt:10M-Base/FOX --games 48 --lanes 48 --seed 20144 --out TMP/{B,P1,P2} (una vez en cada directorio)``
- ``PYTHONPATH=. $PY -m farm.run faynt:10M-Arena/YOSHI phillip:fox_d18_vs_yoshi_v3/FOX --games 48 --lanes 48 --seed 10000 --out TMP/P0 (una vez)``

APROBADO. G-HIST-FARM 3 passed, 4 fuera del filtro oficial en 638,20 s y 13 pruebas de comparador en 0,17 s. Se verificaron todas las huellas, la procedencia de los módulos de cada árbol y las reservas exclusivas antes de cada proceso. Protocolo 07ec285bb24ebbaeeb5265c933ec8cdded1bfca296dcbfc9ec578cc7f7796d2b. T-REG-04, las 48 filas canónicas de B y P1 son idénticas. T-DET-03, P1 y P2 dieron diferencia de score 0, 0 filas distintas. En los tres B48 técnicos de 20144–20191 Arena Fox contra Base Fox, 48/48 y 177067 frames, SHA-256 d44a78b9210ed20c96af475e16dd80d8dcd5e195a3e06653452935b635acd3d5. Las filas históricas no contienen las trayectorias de mandos. T-REG-01, un solo lanzamiento de P0 con bloque histórico 10000–10047, 393355 frames, 11/48 y −63 stocks en total, margen −1,3125. SHA-256 634701d6aa322318694d201c0787f80c599ae0848a11ed205d9a25ccb1698045. Evidencia $DWM_DATA/technical/test-F0-14.hSUQ2URc, SHA-256 237d517d53104ca53d9d3e59f8cc84c517278ff4ae2873fade63b01e41eb8e43. Referencia cerrada, sin selección competitiva.

Revisión baba0580d0e1ac65181f1ff75dbeca0ead517b5d5378cfe1409ba7ae4363f672

### 13 de diciembre de 2026 · 10:52 UTC · Verificaciones independientes de F0

- T-F0-14 cerrada. Auditoría posterior a las 10:46 UTC con `$PY` y `dwm.farm.historical.normalize` sobre las cuatro filas de evidencia ya archivadas. Cuatro lecturas del protocolo, tres del bloque técnico y una del histórico. Las cuatro huellas canónicas se reprodujeron. El desglose de las partidas está en [HISTORICAL.md](../delay_world_model/experiments/F0/HISTORICAL.md). No se repitió ninguna partida.
- T-F0-13 aprobada anteriormente. Se volvió a comprobar la integración del nuevo camino de Es en la revisión `9e98459a1baccd0bfccfa09e0a37173af5eadf76bd0c32307bceb0a17f653b04`. Con `$PY -m dwm.registry.gates run G-DATOS-SIM`, 3 passed en 19,44 s. Con `$PY -m pytest tests/test_leaks.py -q -k telemetry_rate`, 4 passed en 5,12 s. Otras 53 pruebas de históricos, opciones, observadores y registro físico en 4,02 s. Evidencia bajo `$DWM_DATA/technical/test-F0-13-checkpoint.ItCzqYxD`, SHA-256 `8b957c870a8f49e825160f6a7871884e8aed5f138d25549718791ec1bbc5da77`.
- Actualización pública independiente de B1, 10:49:43–10:52:22 UTC, 159 s en paralelo. Se contrastó la ruta de [la API oficial](https://melee.m19182.dev/api/bench) con el certificado local en `research/fox_neutral2/rating_plan`. El consejo de aislamiento aprobó una sola consulta de clasificación por delegación. Registrada en `$PY -m dwm.registry.access open --stop STOP-12 --authority delegated_council --note "Vigencia pública de B1 ..."`. La vista web no pudo abrirse con el visor. Funcionó `http.client.HTTPSConnection` con TLS verificado, GET sin credenciales ni redirecciones, solo JSON sin compresión, máximo 5 MiB. Se recibieron 226673 bytes en memoria y se descartó el cuerpo. Solo se conservaron metadatos de consulta y clasificación agregada. Se cotejó el SHA de `research/landscape_2611/leaderboard_snapshot.json` y el de su contenido canónico con el certificado previo. Los 70 jugadores, fecha de generación, ancla y método coinciden. El agregado verificado tiene SHA-256 `045e8ca09d81254b9ba0bf093bfb35eaadd76ee529c458f9a8c0c99fbc241398`. Actualizado B1 en 01. [Resultado](../delay_world_model/experiments/F0/B1_public_538ba774008239fe.json) con SHA-256 `538ba774008239fe3c35efd26f7cdcc5507614144c069725658709b20ea9d294`. La única clasificación oficial sigue siendo la publicada, con Faynt primero y sin entrada de neutral2. Ninguna solicitud de partidas, reproducción o publicación.

### 2026-12-13 11:07 UTC · Auditoría de T-F0-05 y recuentos de humo

Surgen dos cuestiones al revisar el diseño aceptado. Se remiten a los consejeros de método, de aislamiento y de revisión R3 bajo la autorización posterior del usuario para resolver las consultas por consejo. Ninguna campaña se ha preparado o iniciado.

- La línea 82 de 05 menciona ocho partidas por brazo disponible. El presupuesto de 05, al que remite 00 §6.8, cuenta ocho en total. Coinciden con él 08 y T-F0-12 de 10. Los tres votos mantienen la única celda completa de humo A D6 frente a Base D6 de T-F0-05 con ocho partidas, ocho carriles y semillas 20008–20015. Se propone además un control de arranque de ocho carriles por brazo ya integrado con ese mismo bloque permitido para integración. Serán prefijos fijos, sin estimar resultados competitivos ni publicar filas de campaña. El perfil completo conserva siete celdas de 48 partidas en el mismo bloque 20144–20191. Antes de jugar se hará constar la enmienda en el experimento correspondiente.
- Se comprobó a las 11:04:53 UTC que la consulta de memoria individual de nvidia-smi en WSL da N/A. Los dos consejeros consultados sobre memoria proponen los máximos de bytes reservados y asignados por el asignador CUDA de PyTorch para cada proceso y dispositivo desde antes de construir las políticas, sincronizados al final. Se medirá por separado el uso global muestreado y el mínimo libre. No se asignará a un PID una variación global. Si el total del controlador para el PID no está disponible quedará expresamente sin verificar. El presupuesto de RSS incluirá al hijo de Phillip.

La verificación independiente del cierre provisional de F1 terminó con éxito en la revisión 9e98459a, 18 variantes y 98 evaluaciones de replays. Se comprobaron los 38 ficheros del manifiesto 226f9da9137b84456e410d1568063f4da67e57a60991b2d1ebbc266304776720 y el bloqueo de los recursos reservados. Orden de comprobación `$PY -m dwm.registry.report check --exp F1 --require variants,hashes,probes,perm_obs,gym:replays --pending gym:simtraj,gym:bank --no-held`. Registro `$DWM_DATA/technical/F1-check-via-F0.ruWafJwI`, SHA-256 `098e0d0eaf84a86474cb542693600a1aba1f2a106e60cf4979356f22b7870aae`.

## T-F0-15b · DONE · 2026-12-13T11:21:39Z · 707 s

`$DWM_REG/pusht_watch.jsonl` registry/pusht_reviews.json, research/plan_sota_melee/11_LECCIONES_JEPA_PUSHT.md §§5 y 7, experiments/F2/AMENDMENTS.md.

- ``cd "$DWM" && $PY -m dwm.registry.pusht_watch --root "/mnt/c/Users/Álvaro Schwiedop/Desktop/KriptaStudios/investigacion-encoder-jepa-pusht" --maxdepth 5 --out $DWM_REG/pusht_watch.jsonl (cinco pasadas en total)``
- ``Get-Content -LiteralPath y [System.IO.File]::ReadAllBytes sobre informes permitidos de JC y J4, [System.Security.Cryptography.SHA256]::HashData sobre los bytes recibidos y revisión del consejo.``
- ``"$PY" -m dwm.registry.gates run G-VIGIA``
- ``"$PY" - <<'PY'
import os,json,collections
from pathlib import Path
from dwm.registry.records import records,file_sha,code_revision
r=Path(os.environ["DWM_REG"])
last=records(r/"pusht_watch.jsonl")
cut=last[-1]["utc"]
this=[x for x in last if x["utc"]==cut]
files=last[-1]["reviewed_files"]
snap=last[-1]["snapshot"]
review=json.loads((r/"pusht_reviews.json").read_text())
assert len(files)==len(set(files))
counts=collections.Counter()
for f in files:
    assert review[f]["sha256"]==snap[f]["sha256"]
    for row in review[f]["verdicts"]:
        assert sum(t.get("file")==f and t.get("sha256")==snap[f]["sha256"] and all(t[k]==row[k] for k in row) for t in this)==1
        counts[row["status"]]+=1
assert len(this)==sum(counts.values())
doc=(r.resolve().parents[1]/"plan_sota_melee"/"11_LECCIONES_JEPA_PUSHT.md").read_text()
for row in this:
    assert "| "+row["research"]+" | "+row["status"]+" · "+row["verdict"]+" | " in doc, row["research"]
    if row["action"].startswith("enmienda "):
        assert row["sha256"] in (Path(os.environ["DWM_EXP"])/row["action"].split()[1]).read_text()
g=[x for x in records(r/"test_gates.jsonl") if x["gate"]=="G-VIGIA"][-1]
assert g["passed"] and g['code_rev']==code_revision()
assert doc.count("9.ª · "+cut[11:19]+" UTC |")==len(this)
print(cut,len(files),len(this),counts,g["code_rev"])
print("F2",file_sha(Path(os.environ["DWM_EXP"])/"F2/AMENDMENTS.md"))
print('verified',file_sha(r/"pusht_reviews.json"),file_sha(r/"pusht_watch.jsonl"))
PY``

APROBADO. Novena lectura, adicional y simultánea a la verificación de F0. G-VIGIA pasó una prueba en 0,80 s. Cuatro denegaciones del vigilante por huellas aún sin clasificar y una pasada conforme a las 11:20:02 UTC. Se revisaron 109 ficheros distintos y se anotaron 60 dictámenes, 38 cerrados, 14 parciales y 8 pendientes. El consejo de tres agentes y el implementador revisaron los archivos modificados, con lectura completa de los informes y decisiones nuevos. El cotejo independiente comprobó una sola fila por veredicto, cada huella y la enmienda, con coincidencia literal en 11 salvo los cinco estados de §5 y las 60 líneas de §7. La híbrida Marco6, con calibración de poses, confirma en Push-T una ventaja de 19,25 pp en T50 sobre la densa. Se mantienen H con geometría causal, H-SUP y H-RND según 02. La pausa reduce el error y no acredita la mejora de control, 89 frente a 88 de 120. L8 permanece exploratoria. Se mantiene la observación por frame. No se detectan contradicciones que activen 09 ni se abren conjuntos. La enmienda de F2, SHA-256 34003adf5fbbd8ec9d4a4a3eacd395d186584375e9092eb87a98e4c227b0d81a, registra el efecto sobre las comparaciones de H y el cálculo actualizado de holgura prudente conjunta del proveedor. No hay alquiler adicional. El cierre provisional de F1 sigue intacto.

Revisión 9e98459a1baccd0bfccfa09e0a37173af5eadf76bd0c32307bceb0a17f653b04

## T-F0-11 · DONE · 2026-12-13T11:26:42Z · 9857 s

`M/train/farm/shadow.py`, `M/train/tests/test_shadow.py` M/train/farm/{checkpoint_es,native_image,native_transient,present,present_checker,run}.py, M/train/farm/native_image.c, M/train/tests/{checkpoint_cases,checkpoint_counts,test_shadow_present}.py, DWM/tests/{test_causality_shadow,test_observation_live}.py, DWM/tests/fixtures/arena652.json, DWM/registry/baselines/arena652.json, DWM/experiments/F0/{AMENDMENTS.md,NATIVE_VERIFICATION.md,copy_matches_38ece10ae68cd10f.json,source_files_9e98459a1baccd0b.json,sombra_desarrollo_9e98459a.json,sombra_6ab30b468ee5df8a.json}.

- ``cd "$MD" && $PY -m pytest train/tests/test_shadow.py -q -k copy_matches_from` y, después, `G-SOMBRA``
- ``bash scripts/sync_wsl.sh --unit-copy y bash scripts/sync_wsl.sh según el ámbito. Órdenes exactas de los ensayos y diagnósticos en experiments/F0/sombra_desarrollo_9e98459a.json``
- ``set -euo pipefail
source ~/melee-farm/dwm-code/scripts/env.sh
cd "$DWM"
test -d "$DWM_DATA"
dir="$DWM_DATA/technical"
mkdir -p "$dir"
out=$(mktemp "$dir/test-F0-11.XXXXXXXX")
echo "log-file=$out"
set -o pipefail
{
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
bash scripts/mem_guard.sh --provisional 3
"$PY" -m dwm.registry.runtime
export PYTEST_ADDOPTS='-rP --tb=short'
export CUDA_VISIBLE_DEVICES=""
cd "$MD" && $PY -m pytest train/tests/test_shadow.py -q -k copy_matches_from
cd "$DWM" && $PY -m dwm.registry.gates run G-SOMBRA
} 2>&1 | tee "$out" | cut -c1-400
sha256sum -- "$out"
``
- ``cd "$DWM" && $PY -m pytest -q tests/test_observation_live.py --tb=short -x && $PY -m pytest -q tests/test_causality_shadow.py --tb=short``
- ``cd "$MD" && $PY -m pytest train/tests/test_shadow_present.py -q --tb=short``
- ``cd "$DWM" && $PY -m dwm.registry.gates run G-DATOS-SIM && $PY -m pytest -q tests/test_leaks.py -k telemetry_rate``
- ``Recuento independiente con ast.literal_eval, file_sha y canonical de las series por carril y los tres registros de cierre, incluida la repetición de 2.200 pasos en el apartado commands.live de sombra_6ab30b468ee5df8a.json.``

APROBADO. T-SHADOW-06 se aprobó antes de implementar ShadowSim en la prueba aislada con 600 pasos por carril y 1.202 pares nativos y de observación, 21,54 s. Después, dos puertas intermedias de 11 y 15 pruebas y la definitiva de 37 pruebas en 2.434,19 s, precedida de otra comprobación aislada en 11,33 s. Sin fallos, saltos ni relajación de límites en la puerta definitiva. G-SOMBRA PASS. Las dos vías de Es comprueban por separado 10.000 extremos por cada D de 1, 6 y 12 con FX-TRACE y 10.000 adicionales solo con generación sintética a D18. Cero discrepancias en todos los carriles. Se verifican el estado nativo y la observación, 40.000 raíces en checkpoint y 2.084 pares en dos lotes, el cruce 1.024, reinicios, terminales, máscaras, inmutabilidad del origen y recuperación ante excepciones. En 48 carriles el incremento de RSS fue de 301.654.016 bytes en dos lotes y 693.108.736 con checkpoint. Las dos vías dieron los mismos 37.888 campos de presentación. La verificación adicional con Arena real D12 frente a Arena D0 reproduce los 652 mandos que provocaron el primer rechazo de esa extensión y sigue hasta completar 2.200 pasos con 4.376 extremos exactos. T-CAUS-01 para Xp y Xz, 2 pruebas en 53,84 s. Comparación de presentación Es con Ea y controles X, 3 en 14,23 s. Actores reales y observadores, 3 en 104,71 s. G-DATOS-SIM y regresiones de integración adicionales, 3+4+53 pruebas aprobadas.

En el historial de desarrollo constan 55 invocaciones, 20 con error. Se rechazó el primer cotejo entre direcciones distintas, la guardia detuvo un ensayo con 19,91 GiB y se corrigió una orden mal construida. Los ensayos de perturbación y los casos de objetos retirados, daño, reutilización y altas simultáneas motivaron controles más estrictos. Se conserva el rechazo de la ambigüedad de dos altas en t676 al trasladar direcciones. En campaña, Es usa desde el inicio la opción de 04 §3.5 con dos historias en una misma ranura, restauración comprobada y comparación byte a byte junto al SHA-256 sin cambiar direcciones. Xp y Xz mantienen lotes independientes. Ningún fallo cambia de vía durante la partida. Acta técnica con órdenes de cierre y huellas por carril, SHA-256 6ab30b468ee5df8aa0f764df89d7a0fcc8dfb1912d7a56c868bda3bddea6136b. El historial de desarrollo con los mandatos y estados anteriores tiene SHA-256 227bdaeadc6aabea162907fb8fc8925ac9dbcbe5117aa5e91ea2fa28692efd3a. El inventario de las 205 fuentes DWM y 392 MD reproduce la revisión. El ensayo no mide victorias.

Revisión 9e98459a1baccd0bfccfa09e0a37173af5eadf76bd0c32307bceb0a17f653b04

### 2026-12-13 11:41 UTC · T-F0-12 en curso y reiteración de T-F0-08 / T-F0-11

En 9e98459a, G-RNG completó la repetición sin errores, 4 aprobadas en 2530,21 s y 1 aprobada en 0,21 s. Registro `$DWM_DATA/technical/test-F0-13-checkpoint-rng.b50LJOGe`, SHA-256 `57d07db9cf4a0916613dfcfcdee4f0263c26780552eebb761a93f2581d090415`, con `"$PY" -m dwm.registry.gates run G-RNG`. El primer intento del complemento T-D0-01 sobre Xp, E-matched y Ea se detuvo antes de abrir cualquier peso porque `bash scripts/mem_guard.sh --provisional 3` midió 19,67 GiB en C. Registro `test-F0-11-zero.roHgGmp2`. Se repitió la precomprobación tras constatar con `df -B1 /mnt/c` que se habían recuperado espontáneamente más de 31 GiB. La regla de 20 GiB se mantiene.

Antes de preparar ningún contrato y sin consultar resultados, la revisión R3 señaló la diferencia entre reloj de entrega y reloj de la simulación interna de Xp. El responsable y los consejeros de aislamiento y revisión R3 coinciden en mantener la congelación del carril ante terminal durante el despliegue (04 §3.5), mientras el adaptador proyecta I1, Randall y el mando propio hasta el instante de decisión físico F+D (04 §3). La observación de los jugadores en la hipótesis terminal se mantiene en F+k, con k ≤ D. El rival corresponde al último input aplicado de la hipótesis. No se afirma equivalencia física en t para Xp.

En cada carril con sombra se conservarán las cuentas de despliegues, terminales y terminales prematuros, y la suma de pasos nativos efectivos. Solo un terminal en k < D es prematuro. Se comprobará la compatibilidad de las cuatro cuentas y su correspondencia con los frames del carril. El cotejo exacto de Es se mantiene en todos los puntos válidos. El trabajador de la granja también rechazará un número de mandos distinto al número de asientos al recibir cada lote, antes de avanzar el entorno.

## 13 de diciembre de 2026 · 11:49 UTC · T-F0-12, copia de telemetría

Durante la prueba complementaria de paridad se observó limitación de frecuencia de la GPU, a menudo con 85 °C y 292 MHz. Se mantiene una sola carga de GPU y se evita cualquier cambio de hardware, política, tamaño de lote, aleatoriedad o backend. El perfil debe medirse en el equipo local.

Se contrastó la copia completa del observador con una proyección al conjunto de campos que lee en la granja clásica. Sobre réplicas en CPU de la misma FX-TRACE se hicieron 42 entregas de ocho carriles y 42 de 48 carriles. Se excluyeron los dos primeros tiempos de cada serie. Los resúmenes y los detalles emitidos coincidieron exactamente, con una mediana en el lote grande de 45,25 ms para la copia completa y 1,27 ms para el envío reducido. Es un ensayo de coste del observador, sin modelos ni partidas nuevas, y no determina JOBS. Registro `test-F0-12-copy.dfObEKft`, SHA-256 `7b33147fed3cbf0f48f378853ea0d265d0c9ff9101e5f60a2e01e7665239f423`.

Se consulta si el contrato de observación de 04 permite reducir los campos que llegan exclusivamente al observador de telemetría. Los consejeros de método y revisión R3 y el responsable lo aceptan antes de cualquier prerregistro o partida, con paridad exacta. Para el tipo exacto Telemetry la copia de FrozenDecision y OracleBatch mantiene el orden de asientos y los vectores propios de mandos, fallos y tiempos. Solo las partidas muestreadas reciben copias escalares de animación y posición en ambos jugadores. Los otros juegos se representan con None, sin estado del simulador, objetos ni historial de mandos. El criterio de muestreo continúa ligado a la semilla de la partida. SimLog, otros observadores y las subclases conservan la copia completa. Se comprobarán también la cinta, los generadores, carriles terminados y el aislamiento frente a observadores mutantes, manteniendo las puertas de 07 sin cambios.

## 13 de diciembre de 2026 · 11:55 UTC · T-F0-12, tiempos y temperatura

Las pruebas a demora cero se ejecutan sin cargas propias de GPU simultáneas. Aun así se han leído 85–89 °C en la tarjeta, con margen térmico en torno a cero y limitación de frecuencia por software. El responsable y los consejeros de aislamiento y método acuerdan esperar a dos lecturas del controlador separadas por al menos 30 s, con margen positivo, sin limitación de temperatura activa y sin incremento de los contadores de limitación. Se aplicará a los nuevos lanzamientos de campañas locales de F0. Se registrará el tiempo de espera como coste adicional y se repetirá la comprobación reglamentaria de recursos inmediatamente antes del trabajo. Si el controlador no devuelve los campos de temperatura se dejará constancia del dato ausente y se usará una espera de dos intervalos.

No se alteran los controles de potencia, las frecuencias del equipo ni el funcionamiento de la partida. Se conservan todos los lotes y sus tiempos, incluidos los que vuelvan a sufrir limitación mientras se ejecutan. El recuento en microsegundos del controlador incluye cualquier otro uso de la misma tarjeta. Se registra antes y después y se declara desconocido si los contadores se reinician. En las comparaciones el margen térmico se usa únicamente para decidir cuándo se lanza un proceso, sin cambiar lote, precisión, observaciones, cinta, pesos, veredicto ni presupuesto de muestras.

## 13 de diciembre de 2026 · 12:05 UTC · Método para la enmienda de costes de 05 y 08

Se fija el cálculo antes del prerregistro de ambas campañas. El consejo de método y la revisión R3 coinciden en mantener emparejados la duración y el rendimiento observados de cada B48. El coste de juego de n partidas comparables es n × wall_s / 48, que equivale a n × frames medios / f/s del mismo lote. Se mostrarán también la mediana, el máximo por partida y la ocupación (suma de frames físicos dividida por 48 veces el máximo), pues las partidas pueden terminar en instantes distintos. Las siete configuraciones se publican por separado. La tasa conjunta se calcula como suma de frames dividida por suma de tiempos.

- Se asigna a cada bloque el perfil del rival y mecanismo más próximo. Frente a Arena se usa A a D12 para la política con demora, E-full para el reloj sin demora, E-matched para Ea y Xp para Xz o Xq. Es conserva su medida propia, sin atribuir el cotejo exacto de Es a otros brazos. En los paneles contra Base se usa A a D6. Frente a otros Phillip se usa el coste de A contra plat únicamente como referencia técnica. También se ofrece ese escenario para las cantidades aproximadas de la pista Yoshi, sin asumir equivalencia de carácter, contrincante o duración.
- Se añade una sensibilidad a duración común de 23.694 frames por partida y otra de 28.923, a la tasa de la misma celda. Se informa también del coste de mantener el lote activo hasta el límite del reloj, conservando el tiempo observado por tick del lote. Para SIM-TRAJ se muestran las dos situaciones de coste proporcional por partida y de lote de igual duración con menos carriles, usando las 24 cargas reales previstas en el diseño. Ninguna columna es un intervalo de confianza ni una cota garantizada.
- Se desglosan el bucle de juego, la carga de modelos, el resto del intervalo instrumentado y la espera anterior al proceso. El tiempo perdido por limitación térmica dentro de la partida ya está contado. La carga auxiliar se aproxima por número de arranques. Los lotes de humo y el propio perfil se registrarán aparte. Quedan fuera del presupuesto de partidas la formación de modelos, DAgger de recogida, banco, pruebas y Dolphin. Persisten costes sin medir de modelos nuevos, inferencia de q, escritura de SIM-TRAJ y reintentos, entre otros.

El cálculo se generará a partir del perfil verificado y de los recuentos de 05. No se formarán contratos de campañas futuras, no se abrirán rivales o demoras reservadas y la proyección no se usará para elegir políticas.

## 13 de diciembre de 2026 · 12:19 UTC · T-F0-12, recuperación y cota de memoria

El consejo de aislamiento detectó una posible interrupción entre el cierre del trabajador y el registro en attempts.jsonl. Se guardarán las mediciones del controlador en thermal.json con el código de salida, el SHA-256 del manifiesto del intento y un resumen criptográfico antes de publicar worker.exit. La reanudación comprobará los datos originales y el perfil validará el intervalo entre lecturas, la admisibilidad de la última ventana y los incrementos de contadores. Si falta un dato auxiliar, una señal adversa legible seguirá bloqueando el lanzamiento. El lanzador también comprueba sus archivos de control antes de abrirlos.

La consulta del controlador puede coexistir con el proceso de Phillip. Se amplía la cota anterior. Al máximo del trabajador se suma el mayor entre el máximo de hijos recogidos y el máximo observado del proceso de Phillip. Cuando haya un Phillip se añadirá además el máximo de hijos ya recogidos inmediatamente antes de su cierre, para reservar memoria para la sonda concurrente. Se declara por separado en `concurrent_probe_rss_budget_bytes`. La prueba sintética refuerza el total de 1.054 a 2.078 bytes con una sonda de 1.024 bytes y conserva las comprobaciones individuales. Esta cota puede contar de más si el hijo dominante era la sonda. Continúan JOBS=1 y los 2 GiB de reserva.

## T-F0-12 · 12:19 UTC · Decisión de rendimiento previa al sellado

G-RNG pasó en 417,55 s en su primer cierre y se repitió en 2.530,21 s tras la aparición de limitación térmica. El consejo de método y la revisión R3 coinciden en que esto no identifica la causa por operación. Proponen comparar la carga por campo actual con una copia agrupada por tipo en TapeStep. Solo se permitirá un ensayo exploratorio en memoria con FX-TRACE, en modo eager y por separado de las pruebas oficiales. El tiempo del paso completo se comparará por bloques alternados tras el calentamiento con 2 y 48 asientos. Se mantendrá el código actual salvo que el paso completo mejore de manera consistente en ambos tamaños y al menos un 10 % en la mediana de B48. No se cambiarán el backend, los estados de atención, GraphStep, EagerStep, la ruta histórica cerrada ni los muestreos.

Si se supera ese filtro, cualquier integración tendrá antes que demostrar igualdad bit a bit desde las hojas de entrada hasta los logits condicionados, memoria, mandos y trayectorias, con al menos una vuelta de la caché, reinicios parciales, permutación y relleno. Se repetirán las seis puertas de 07 sobre la revisión definitiva en todo caso. El ensayo no entra en las tasas de juego ni en la política de concurrencia.

## T-F0-12 · 12:28 UTC · Sesión de integración, aún sin contratos

Desde las 11:26:44 UTC. Se añadieron y probaron en copias aisladas de 08 la instrumentación, el pilotaje térmico y la recuperación del supervisor, el transporte y la verificación de telemetría y la reconstrucción de los costes de 05 y 08. Fuentes DWM/dwm/farm/{launch,measurement,monitor,profile,costs,supervisor,technical,telemetry,telemetry_evidence,observation,thermal}.py, dwm/eval/analyze.py, dwm/registry/report.py, scripts/{camp,launch_bg,mem_guard,profile_arms}.sh, M/train/farm/{present,run}.py y sus pruebas.

- Órdenes literales de las siete tandas unitarias y huellas de sus registros en `experiments/F0/perfil_unidad_87c3289bf4cdda78.json`, SHA-256 `87c3289bf4cdda78058d446294b6e1f5ed606bad7c2d10e52177e8c50587c784`. Pasaron 114 en 62,47 s, 135 en 99,12 s, 27 y 8 en 75,36 y 84,69 s, 49 en 61,04 s, 148 en 94,86 s, 163 en 110,27 s y 174 en 96,09 s. El último grupo ejerce dos interrupciones sintéticas del supervisor tras la salida del trabajador, el solapamiento de memoria y las señales térmicas cuando falta la potencia. Las diez pruebas reales de arranque y transporte se enumeraron sin ejecutarlas en esta copia.
- Diagnóstico de copia, enumeración de pruebas, fallo y corrección en `experiments/F0/perfil_revision_73065801e1acfc07.json`, SHA-256 `73065801e1acfc07691a650c84eac146ee453d46b34a96014cb83c3a2c57673c`. En 14dc7710, 63 pruebas auxiliares pasaron y T-STAT-07 falló por seis comparaciones enteras literales de la integridad de la granja en analyze.py. Se trasladó la reconstrucción de procesos y archivos a dwm/farm/technical.py, manteniendo las seis comprobaciones y añadiendo la igualdad de la semilla con la del prerregistro. En b033a8e7 se repitieron T-STAT-07 y la réplica sintética F0ab dentro de las 44 pruebas aprobadas en 68,31 s. También pasaron 54 pruebas sin marcadores de MD en 43,91 s. La puerta estadística completa sigue pendiente en la revisión final.
- Lectura en memoria de las especificaciones de F0-smoke y F0-profile con los pesos locales. Se verificaron los tamaños 8 + 7 × 48, las demoras y las semillas. A D12 se cruzará con plat a su demora efectiva de 21. Registro `test-F0-12-prespec.HCkeGbvE` con SHA-256 `95463e70d356dd8a599105c56aa458b120a2ed5da403bcc0070388f0e7d83ec0`. Sin juegos de campaña, sin cambios de selección y sin aprobación de T-F0-12.

## T-F0-11 y T-F0-13 · 12:32 UTC · Paridad adicional y nueva verificación de la cinta

Con la revisión 9e98459a se ejecutó desde MD `DWM_ARMS=Xp,E-matched,Ea "$PY" -m pytest train/tests/test_present_d0.py -q --tb=short -rP -k present_d0_equals`. El primer preflight devolvió error con 19,67 GiB en C y no inició pytest. Tras la recuperación del disco se aprobaron 3 pruebas con 6 fuera de la selección en 3.371,71 s según pytest. Cada brazo obtuvo 15.349/15.349 comparaciones previstas de lectura y transformación, tres terminales con 4.464, 7.315 y 3.570 frames, 2.542 cambios de lectura propia y ninguna discrepancia. Las tres trayectorias coinciden con la referencia de T-F0-09.

El recuento independiente desde el registro bruto reproduce los nueve hashes y el total de 46.047 comparaciones. Se comprobó también el último G-RNG de esa revisión. Las órdenes y evidencias figuran en `experiments/F0/paridad_cero_786938b67ab9884a.json`, SHA-256 `786938b67ab9884a7f612454329adae0bc909c1a2fcdda26a07d67ff7862b798`. Es una prueba técnica complementaria, sin consumo de semillas de campaña.

### 13 de diciembre de 2026 · 12:52 UTC · T-F0-12, sede del perfil

Los ensayos locales alcanzaron 85–89 °C con indicación térmica activa y el mismo grupo G-RNG tardó 2.530,21 s frente a 417,55 s en una revisión anterior. Tras las últimas pruebas de paridad, 7 pares de lecturas Windows/WSL durante unos tres minutos mostraron 70–74 °C e indicador inactivo, con incrementos simultáneos de los contadores de software térmico y de potencia incluso en reposo. No se puede equiparar ese contador acumulado a tiempo de limitación efectiva. La espera de admisión provisional no obtuvo ventana y se interrumpió por SIGINT únicamente su proceso propio, verificado por pidfd y argumentos, antes de iniciar una partida.

Por indicación expresa del usuario se pasa el perfil completo a una RTX 4090 de RunPod, incluida la prueba de humo, en una sola plataforma. Se conserva JOBS=1, el control térmico, las pruebas de integración, los intentos, las seis puertas de 07, las demoras y las semillas. La capacidad resultante describe esa configuración remota. No autorizará inferencias sobre la concurrencia de la RTX 5070 Ti. Mantendremos el supervisor de campaña y los registros duraderos en WSL. El trabajador utilizará los mismos argumentos, verificará los precintos y guardará las medidas, el proceso y el equipo que ejecutó cada intento. Se requieren las guardas de RAM y disco de ambos equipos y un archivo de respuesta descargado y comprobado antes de cada nuevo encargo.

El binario local de la revisión 090e54b048b7d51e82f9f6b551046c2ca8b130c7 está optimizado para el procesador local. Se compiló la misma fuente en un área independiente para x86-64-v3 con rutas de compilación suprimidas. El SHA-256 de la biblioteca portátil es 86b945eb443334c85c3ef06a0f5463d7822ef5a50953f1c699b7ef9c295b4a3d. En WSL se verificó la carga física y se reprodujeron los seis campos de FX-TRACE, dos carriles de 2.000 pasos, iguales byte a byte a la referencia 7b285146a1947a8e1b99d85d19609821db13f36bb116180dbfaa53e3402e003b. Se exigirá otra coincidencia íntegra en la máquina de ejecución antes de admitirla. G-SOMBRA se ejecutará con esta misma biblioteca y se conservará el hash original como origen.

El contrato contendrá por separado la revisión de ambas fuentes completas, la proyección ejecutable comprobada, el inventario exacto, la imagen y el binario efectivo. El árbol base para T-REG-02 se verificará en origen y destino, incluidos los 347 archivos coincidentes con la revisión pública ad90304efeb48e5d0b52a0fed23ceb0515957e99 con posibilidad de finales CRLF y los 12 cambios documentales o de implementación fijados por T-F0-01. Solo se transportarán código y dependencias comprobados, artefactos del simulador autorizados, pesos de Arena, Base y plat, datos de las pruebas técnicas y metadatos mínimos. Quedan fuera las partidas de investigación, la ISO, las credenciales y los conjuntos protegidos. El presupuesto total autorizado para Melee sigue siendo 22 USD, incluidos los cuatro alquileres ya terminados. Se descontarán además provisionalmente los consumos comunicados por el proyecto paralelo y el margen de seguridad antes de contratar.

La preparación sin partidas y la compilación, la espera interrumpida y la verificación byte a byte se conservan con sus comandos, horas y huellas en perfil_portable_base_2858e6ea608072e8.json, perfil_portable_traza_a16fcc57e3af0d99.json, perfil_portable_prev_95c5169e7e0fd568.json de experiments/F0. El primer sondeo independiente en WSL falló porque el ejecutable no estaba en PATH. La repetición con la ruta explícita consultó NVIDIA en ambos sistemas. La lectura final del controlador a las 12:36:34 UTC en WSL dio 73, 13, 180, 22.63, 1, P4, Not Active, Not Active, Not Active, 60954992279, 0, 60926336835 para temperatura, margen, MHz, potencia, utilización, estado, tres indicadores y tres contadores. La espera provisional se interrumpió con código 130 antes del arranque. Continúa T-F0-12 sin aprobar hasta completar las pruebas y las campañas verificadas.

### 13 de diciembre de 2026 · 13:18 UTC · T-F0-12, trazabilidad entre las dos máquinas

El empaquetado transporta una proyección comprobada de DWM y MD y un árbol base íntegro para el control histórico de Neutral2. Se mantiene la identidad de código completa en el registro local y la identidad de ejecución de la proyección en cada celda. La verificación G-ARNES, G-RNG y G-ORACULOS ejecuta literalmente la parte de MD en la máquina con GPU y, solo si devuelve cero, la parte de DWM en WSL. El registro conserva orden, salida, código de retorno y SHA-256 por parte, con el recibo de los archivos del trabajador. No se repite G-HIST-FARM. G-SOMBRA se prueba localmente con la misma biblioteca portátil y G-SUPERVISOR y G-ESTADISTICA se ejecutan localmente con la GPU oculta.

El controlador exige un acuse verificable por solicitud. Un rechazo local por tiempo insuficiente o una negativa remota anterior al límite de lanzamiento, con recibo completo, SHA de la solicitud, ID de celda, intento y ausencia de archivo de intento, detienen el proceso sin consumir la partida. Se conservan las colas y el testigo de rechazo. Un resultado ambiguo bloquea cualquier reenvío. Si el trabajador llegó a arrancar, se archiva su código de salida efectivo, incluyendo los errores y los intentos parciales. Se mantiene la regla de un solo reintento completo y el control de alarmas antes de cada nuevo lanzamiento.

La fecha de salida, la huella de cada entrega y la comprobación de eliminación se registran en el libro local. La devolución del último lote provoca el cierre de la reserva en cuanto se han verificado los archivos, sin esperar al análisis estadístico. El material que queda en el equipo incluye los intentos, tiempos de GPU y del simulador, telemetría y resúmenes. Si se usa el perfil para otro lanzamiento en la misma clase de servidor, su SHA y el presupuesto medido se verifican también frente al límite de memoria del contenedor.

La revisión oficial tras `bash scripts/sync_wsl.sh` es 6321dcfd7102f70561680885a342bdd44ae6f4e8066c7a7b2159b37c2095a29d. El registro `experiments/F0/perfil_transporte_3ea500c448f25dee.json` contiene cinco ensayos locales, sus comandos, horas y huellas. Se probaron dependencias, devolución de archivos, presupuestos, memoria, acceso, interrupciones y negativas previas al arranque. Las baterías progresivas dieron 181 y 192 pruebas aprobadas. Las asignaciones que figuran en la salida de esos tests son sintéticas y no han usado la red ni la GPU. La segunda copia aislada contenía 3.033 entradas. Verificó la traza y el rival plat en CPU con 48 carriles sobre la grabación de humo, 2.140 instantes activos, huella de mandos 3fafdbf99a55733fdcd49273cafb77b6aaa83f937b9b9b878e19501568f56c99. La recolección detectó 66, 4 y 4 casos de las partes de MD de las tres puertas y 9 + 1 pruebas de arranque. Estos recuentos todavía no dan por aprobadas las puertas ni la campaña. El estado hasta el inicio de las verificaciones oficiales es 25/67 tareas aprobadas. Los únicos cuatro alquileres terminados constan como cerrados y eliminados, con 1,9515 USD reservados en el cómputo conservador del gasto acumulado.

### 2026-12-13 13:35 UTC · T-F0-12 en curso · Verificación previa a la reserva

La revisión 6321dcfd7102f70561680885a342bdd44ae6f4e8066c7a7b2159b37c2095a29d se sincronizó con `bash scripts/sync_wsl.sh`. El primer `$PY -m dwm.registry.gates run G-SUPERVISOR` devolvió 1 aunque las 39 pruebas seleccionadas pasaron en 107,55 s. La opción de diagnóstico añadida `-rP` imprimió un ejemplo sintético de rechazo de saltos de `tests/test_registry.py`. El clasificador lo rechazó. Sin esa opción, el mismo comando pasó las 39 pruebas, con una deseleccionada por contrato, en 152,40 s. Ninguna prueba ni criterio cambió. Ambas invocaciones figuran en `experiments/F0/perfil_supervisor_21fbd9b6f9698245.json`.

`$PY -m dwm.registry.gates run G-ESTADISTICA` pasó 18 en 530,16 s. En cuatro grupos de regresión pasaron 192, 174, 64 y 54 pruebas, en 19,38, 45,95, 102,80 y 21,61 s. Las diez pruebas de arranque se enumeraron sin ejecutarlas. El paquete oficial verificado por `dwm.cloud.pack` agrupa 3.033 archivos en 619.266.079 bytes y 148 bloques. El ensayo aislado de CPU reprodujo FX-TRACE y 2.140 mandos de Phillip en el prefijo de referencia. La consulta de catálogo mostró 0,89 USD/h de GPU. Los cuatro comandos completos con sus bitácoras y huellas están en `experiments/F0/perfil_local_79c95f73bb1e1a94.json`. La comprobación de sombra sigue en curso en WSL. Sin reserva nueva en este corte.

### 2026-12-13 13:39 UTC · T-F0-12 en curso · Resolución del consejo sobre la reserva

El usuario confirma el traslado del trabajo de GPU por el límite térmico y el máximo de 22 USD acumulados de Melee, almacenamiento incluido. Se identifica el paquete por el inventario e227caca57cbf89c439bc2eb4277a5cedc56002e18d8c90b6bbfd1681083ab85 y su archivo 8f40f5f8a4e508c5e23140ea9172e8727ed2c03539458472306c25129e030c7b. Los dos votos sobre el presupuesto recomiendan una retención provisional adicional de 11,060233 USD por actividad publicada desde otro proyecto. Se reserva una ventana de hasta 23.700 s solo tras verificar todas las puertas locales. El máximo con margen de cierre es 6,9475 USD. No se imputa el tiempo sin usar.

En el ensayo de la fórmula de coste (`test-F0-12-prelease.TVdLqpY2`, SHA-256 49092a254def8402e4d18b43bb789e5443a023e04f20e96a2be9fbd7ff2708f3), el texto de plantilla «gates OK» quedó después del aviso «gating deferred». El ensayo comprueba únicamente el presupuesto y el paquete. G-SOMBRA sigue en marcha. La admisión real ejecutará `controller._prerequisites` y la exigirá otra vez al arrancar. La revisión de Astra no identificó un bloqueo determinista del arranque. Se anotan dos riesgos de interrupción, su control y la atribución por sesión en `experiments/F0-profile/AMENDMENTS.md`. Una entrega incierta impide reenviar. El libro solo reconoce como propio lo ligado a la identidad de nuestras reservas.

## T-F0-15b · DONE · 2026-12-13T13:41:06Z · 1128 s

`$DWM_REG/pusht_watch.jsonl` registry/pusht_reviews.json, research/plan_sota_melee/11_LECCIONES_JEPA_PUSHT.md §§5 y 7, experiments/F2/AMENDMENTS.md.

- ``cd "$DWM" && $PY -m dwm.registry.pusht_watch --root "/mnt/c/Users/Álvaro Schwiedop/Desktop/KriptaStudios/investigacion-encoder-jepa-pusht" --maxdepth 5 --out $DWM_REG/pusht_watch.jsonl (siete pasadas en total)``
- ``Get-Content -LiteralPath y [System.IO.File]::ReadAllBytes sobre informes permitidos de JC y J4, [System.Security.Cryptography.SHA256]::HashData sobre los bytes recibidos y revisión del consejo.``
- ``export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export ORT_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export CUDA_VISIBLE_DEVICES=""
unset PYTEST_ADDOPTS DWM_ARMS DWM_CLOUD_WORKER DWM_CLOUD_QUEUE DWM_CLOUD_CONTEXT DWM_PLACEMENT_SHA
bash scripts/mem_guard.sh --auto --jobs 1
"$PY" -m dwm.registry.runtime
"$PY" -m dwm.registry.gates run G-VIGIA``
- ``"$PY" - <<'PY'
import os,json,collections
from pathlib import Path
from dwm.registry.records import records,file_sha,code_revision
r=Path(os.environ["DWM_REG"])
last=records(r/"pusht_watch.jsonl")
cut=last[-1]["utc"]
this=[x for x in last if x["utc"]==cut]
files=last[-1]["reviewed_files"]
snap=last[-1]["snapshot"]
review=json.loads((r/"pusht_reviews.json").read_text())
assert len(files)==len(set(files))
counts=collections.Counter()
for f in files:
    assert review[f]["sha256"]==snap[f]["sha256"]
    for row in review[f]["verdicts"]:
        assert sum(t.get("file")==f and t.get("sha256")==snap[f]["sha256"] and all(t[k]==row[k] for k in row) for t in this)==1
        counts[row["status"]]+=1
assert len(this)==sum(counts.values())
doc=(r.resolve().parents[1]/"plan_sota_melee"/"11_LECCIONES_JEPA_PUSHT.md").read_text()
for row in this:
    assert "| "+row["research"]+" | "+row["status"]+" · "+row["verdict"]+" | " in doc, row["research"]
    if row["action"].startswith("enmienda "):
        assert row["sha256"] in (Path(os.environ["DWM_EXP"])/row["action"].split()[1]).read_text()
g=[x for x in records(r/"test_gates.jsonl") if x["gate"]=="G-VIGIA"][-1]
assert g["passed"] and g['code_rev']==code_revision()
assert doc.count("10.ª · "+cut[11:19]+" UTC |")==len(this)
print(cut,len(files),len(this),counts,g["code_rev"])
print("F2",file_sha(Path(os.environ["DWM_EXP"])/"F2/AMENDMENTS.md"))
print('verified',file_sha(r/"pusht_reviews.json"),file_sha(r/"pusht_watch.jsonl"))
PY``

APROBADO. Décima lectura, adicional y simultánea a la verificación de F0. G-VIGIA pasó una prueba en 1,17 s. Seis denegaciones por huellas aún sin clasificar y una pasada conforme a las 13:39:50 UTC. Consejo de tres agentes e implementador en lectura de informes, decisiones y protocolos. Se revisaron 69 ficheros distintos y se anotaron 41 dictámenes, 31 cerrados, 3 parciales y 7 pendientes. Un cotejo independiente validó cada huella y una sola fila por veredicto con la acción. El cotejo íntegro de 11 coincidió al insertar las 41 filas al final de la tabla de §7 y los siete estados de §5. El primer cotejo manual suponía que la tabla terminaba al final del documento, localización corregida sin modificar el fichero. Se mantiene la comprobación funcional por componente y por red. El rango efectivo se puede elevar de 3,45 a 26 manteniendo el orden de las 540.000 candidatas del control exacto. En el banco externo, calibrar el contraste aporta 566 de 1.536 aciertos netos en Push-T. La prueba de élites a igual coste no alcanza el umbral. La práctica con imitación de 16.000 pasos frente a su propio inicio tiene límite inferior exactamente cero en las sumas enteras, corrección documentada respecto a la etiqueta histórica. Siguen P sobre SIM real, M-EXP con trazas y coste físico y L8 exploratoria. Sin contradicciones que activen 09 ni acceso a conjuntos reservados. La enmienda de recursos de F2, SHA-256 96f8aa3b304647ebb2f02330ca62570e5a31e2ac9b99f4e1acd0ba8cadd2f8f2, recoge los cortes de 9 y 10 solicitudes con una provisión prudencial de 11,060233 USD por el otro proyecto. No se contrató ningún recurso en esta revisión.

Revisión 6321dcfd7102f70561680885a342bdd44ae6f4e8066c7a7b2159b37c2095a29d

### 2026-12-13 13:51 UTC · T-F0-12 en curso · Fallo de G-SOMBRA y revisión de la presentación

Con el motor portátil la revisión `6321dcfd7102f70561680885a342bdd44ae6f4e8066c7a7b2159b37c2095a29d` dio 36 pruebas aprobadas y una fallida en 1.877,42 s. El control `test_checkpoint_matches_original_es_presentations` de `M/train/tests/checkpoint_counts.py` exige exactamente los dos campos `terminal` y `shadow_ms`. En T12 se había añadido a las dos presentaciones el vector `steps` de la contabilidad. No es un fallo de la comparación de estados. El resultado sí impide el alquiler. El paquete `payload12-official1` queda descartado sin haberlo subido. Ningún contrato de campaña se había formado.

El consejo de método avala devolver la interfaz a sus dos campos y tomar los relojes tras congelar la decisión. Se modifican `M/train/farm/{shadow,checkpoint_es,present}.py` para recuperar solo magnitudes escalares del extremo nativo ya calculado. Los asientos se alinean por carril incluso cuando el orden de la entrega física difiere. Se añaden dos casos en `tests/test_measurement.py` para el inicio, la entrega, el fin anticipado y los carriles ausentes, desordenados o repetidos. No se toca la prueba fallida. Se volverán a ejecutar todas las puertas dependientes de la revisión.

### 2026-12-13 14:04 UTC · T-F0-12 en curso · Verificación del paquete corregido

Entre las 13:51 y las 14:03 UTC se repitieron los controles en `bfcd37fd4ec4dc8cb9eeabd70c5fb2d4d646879a4bc88920b2dcbd673c34163d`. Las 633 huellas del árbol sincronizado coinciden con las fuentes. Cambiaron exactamente los cuatro archivos del punto anterior, tres de ellos presentes en la proyección. La comprobación de la interfaz original pasó sin modificaciones en 9,59 s y las 14 pruebas de medición en 8,93 s. `dwm.registry.gates run` para G-ESTADISTICA dio 18 aprobadas en 105,63 s, G-SUPERVISOR dio 39 en 25,03 s y G-VIGIA una en 0,16 s. Los cuatro conjuntos de regresión de esta revisión dieron 192, 176, 64 y 54 aprobadas respectivamente. Los recuentos se dan por invocación, pueden compartir pruebas. Los segmentos locales de las tres puertas repartidas pasaron 14, 1 y 8 en un ensayo sin registrarlas. Se cotejaron también las 38 huellas del cierre provisional de F1.

Se repitió FX-TRACE con el motor portátil y la referencia de Phillip sobre 48 carriles en el paquete aislado. Otro control con mandos grabados comprobó 480 proyecciones a D12 y 5.760 pasos nativos invirtiendo el orden de los carriles y retirando uno antes. Es, Xp y Xz tuvieron los contadores previstos y la misma huella de mandos. No son resultados de partidas de campaña. G-SOMBRA pasó sus 37 pruebas en 616,02 s. Por cada una de las dos implementaciones se cotejaron 10.000 pares en cada D de la prueba, incluido el caso sintético de 18, con cero errores. En 48 carriles, la memoria adicional fue de 301.588.480 y 693.121.024 bytes. La verificación adicional comprobó los 40.000 pares de raíces, los 37.888 campos originales y el registro de la puerta. Resultado técnico local aprobado. La tarea completa sigue en curso.

Las instrucciones íntegras, tiempos, códigos de salida y huellas están en `experiments/F0/{perfil_local_B_f378afcbe9d7c8c1,perfil_paquete_B_9dd2325ec0574156,perfil_activos_B_3b4823d919274f3c,perfil_sombra_B_ecca570873a4a00e,sombra_portable_8baa5ee923db131e,source_files_bfcd37fd4ec4dc8c}.json`. El paquete y el mandato se vincularon por anticipado en la enmienda de las 13:54 en `experiments/F0-profile/AMENDMENTS.md`. A las 14:03 se ejecutó la admisión real con todas las puertas locales. Seguía vigente la huella de la retención del proyecto vecino. Se inició `dwm.cloud.controller --scope technical --duration 23700 --hold-usd 11.060233` con el inventario de la enmienda. RTX 4090, tarifa publicada de 0,89 USD/h y límite de 6,9475 USD con almacenamiento y margen de cierre. No se asignó trabajo a la GPU local.

### 2026-12-13 14:12 UTC · T-F0-12 en curso · Primera recepción y comprobación independiente

La primera solicitud de perfil se registró a las 14:03:42 y la máquina aceptó el archivo verificado a las 14:09:09 UTC. El primer trabajo, de verificación del entorno, duró 34,2 s y su recibo tiene SHA-256 `0ee631c5b1a0150dc8e7b730cba36d1cec2e86b50ba6bb357e6b6e71e7384356`. Se confirmó una RTX 4090, 25.252.724.736 bytes de memoria CUDA, Python 3.12.3, CUDA 12.8 y PyTorch 2.9.1+cu128. El entorno de referencia local tiene PyTorch 2.11.0+cu128. FX-TRACE coincidió exactamente. El consejo de método apunta que la traza por sí sola no acredita el muestreo histórico de EagerStep. Se mantiene la exigencia de las dos fracciones exactas en T-D0-02 y de todos los pares de frame y carril en T-REG-02. Si se observa una discrepancia se comparará la base y el parche antes de atribuirla al entorno. No se cambiarán las referencias.

A las 14:12:06, antes del sellado y de toda partida de campaña, se volvió a calcular a partir del recibo y la identidad real de la plataforma el SHA de los contratos y prerregistros previstos. En `experiments/F0/prevision_5f66c43379e21534.json` quedan las seis huellas para el cotejo posterior. Se validaron en memoria la configuración de los jugadores, los recursos, la separación de las ocho partidas y los siete lotes B48. Las pruebas de tiempos pasaron sobre casos aislados, incluida una interrupción, una devolución fallida y cinco alteraciones. Comandos y salidas resumidas en `experiments/F0/perfil_ubicacion_B_1cafbb1d51a13026.json` y `perfil_tiempos_B_84c65a90985072ab.json`. La tabla de tiempos emitida por las pruebas se creó exclusivamente en un directorio temporal con datos sintéticos. Estos controles suman unos nueve minutos transcurridos desde la reserva, con G-ARNES en curso.

### 2026-12-13 14:20 UTC · T-F0-12 en curso · Fallo del primer intento remoto y corrección

Falló G-ARNES en `bfcd37fd4ec4dc8cb9eeabd70c5fb2d4d646879a4bc88920b2dcbd673c34163d`, con 50 pruebas aprobadas, 16 fallidas y 6 fuera de la selección literal en 193,92 s. T-D0-02 pasó y T-PAR-07 tuvo diferencia 0 tanto en botones como en stick en 300 frames y 728 clases forzadas. Doce fallos se debieron a la ausencia de `melee_llm/bots/server.py` y tres a la de `train/tests/test_obsring_detail.py`. En T-REG-02 la copia histórica buscó Arena en la ruta fija bajo HOME y rechazó la ruta ausente antes de calcular la métrica. Queda así sin verificar T-REG-02 en esta máquina. Recibo de la puerta `af5a57fb254eb8817e82ccceddb43941d300174be04e2aeb4731304997f6cf2b`, salida SHA-256 `f6d6a395dc76dfb9de965d418a96a108d39f265c6fbab139475ca22b39f71c73`. Sin campañas selladas, sin partidas consumidas. La previsión anterior queda archivada como correspondiente al intento fallido. El supervisor no se lanzó.

Se descargaron y comprobaron 9 archivos, 22.403 bytes, de 2 solicitudes. El pod y su disco se retiraron con EXITED confirmado. La comprobación posterior del recurso no encontró un pod activo. Tiempo de reserva de 602,825 s con 326 s de preparación y subida según los sellos UTC. El cierre se confirmó en los 10 s siguientes a la última recepción. Se imputaron preventivamente 0,2109 USD, con 2,1624 USD acumulados para Melee. La factura de la última reserva seguía pendiente en la consulta de las 14:20 UTC. Se conserva el corte en `experiments/F0/COMPUTO_8647a06f30c0.{json,md}` y `TIEMPOS_fbe2ffc67be760ce.{json,md}`. El primer generador auxiliar de tiempos comprobó la ruta virtual de WSL como si su raíz no contuviera el enlace autorizado G/w y devolvió 1. Se resolvió primero la raíz en el código auxiliar y se verificó la misma igualdad de ruta y de bytes, también en el JSON ya creado. Mandatos de la sesión, fallos y salidas resumidas en `perfil_sesion_B_91b29278cf311264.json`.

El consejo confirmó ambas omisiones y la ruta fija de la base. Se adoptó la alternativa de aislamiento con acceso a Arena limitado al proceso de referencia. Se modificaron `dwm/cloud/{controller,pack,worker}.py`, `dwm/fixtures.py` y se añadieron `dwm/cloud/replay.py` y `tests/test_cloud_replay.py`. El proceso mantiene el código histórico y su propio CWD. Solo recibe un HOME temporal con el enlace al último directorio de Arena. Se valida el destino y el inventario exacto de diez ficheros antes y después. Se repiten los imports y la carga desde los dos árboles aislados, y cuatro pruebas CPU de las rutas diferidas, además de la recolección. No se toca el simulador ni los tests originales. En `0bcb89218e133be898e75cb82ced7745d6d824584d11acd0f3c59ccdd37629d8`, las primeras 17 pruebas pasaron en 0,53 s. Coincidieron 243 fuentes DWM y 392 MD. Solo cambiaron los seis archivos enumerados. El digest de los 359 archivos de la base sigue siendo el original.

### 2026-12-13 15:53 UTC · T-F0-12 en curso · Verificación y reanudación del segundo intento

Al reanudar, el registro de las 14:30:32 UTC acreditaba que G-SOMBRA había terminado en la revisión `0bcb89218e133be898e75cb82ced7745d6d824584d11acd0f3c59ccdd37629d8`. Se recuperó la salida completa en `test-F0-12-gate12shadowC.drdblOkJ`, SHA-256 `7137f2fc301c1044d4f6ed3984a17636882d351c79125899461a0350b1670282`, y se repitió la comprobación de los 80.000 pares finales y los 40.000 pares de raíces. G-SOMBRA pasó 37 pruebas en 659,29 s. Ambas rutas dejaron cero discrepancias. Memoria adicional de 275.693.568 y 693.125.120 bytes para 48 carriles. La evidencia completa queda en `sombra_portable_1ec639371e66baf7.json` y la invocación reconstruida a partir de la anterior, junto con la verificación posterior, en `perfil_sombra_C_9eb47ec830e06374.json`. La revisión, hora, log y resultado estaban disponibles en disco. No se repitieron las partidas ni se modificó el registro de la puerta.

En esa revisión también pasaron G-SUPERVISOR con 39 casos en 27,63 s, G-ESTADISTICA con 18 en 124,36 s, G-VIGIA y 206 + 176 + 64 + 54 pruebas de regresión. Las cuatro comprobaciones adicionales de anillo, parser y adaptador pasaron dentro del paquete en 16,22 s. Se verificaron los dos pesos de Arena cargados desde los árboles separados, el arranque por CLI sin jugar, los imports y las 53 pruebas sin GPU desde una extracción independiente. En la copia local se ensayaron los segmentos de 14, 1 y 8 pruebas y se volvió a verificar el informe provisional de F1. Los registros `perfil_local_C_ca265ddc0d556f4a.json`, `perfil_paquete_C_29def844c4673161.json` y `perfil_cli_C_a8dc7ca81d05e76e.json` conservan comandos y salidas. Se mantiene la obligación de pasar los segmentos después de sus contrapartes remotas.

La consulta del proveedor a las 15:50 UTC mostraba cero pods en la cuenta y 0,14977685 USD facturados por la primera sesión de perfil. Se mantiene la cota anterior de 0,2109 USD. Sin actividad facturable propia durante la pausa. El fichero de cómputo de Push-T mantenía su SHA anterior. Admisión técnica y presupuesto aprobados para la segunda reserva, con una cota disponible de 6,777367 USD contando la retención adicional. A las 15:51 se inició una RTX 4090, a 0,89 USD/h, mediante el controlador publicado y el paquete de la enmienda de las 14:22. Ventana limitada a 22.800 segundos y 6,685 USD. El catálogo y la identidad de la reserva se comprobaron también mediante el conector de RunPod. La transferencia, los recibos y el cierre siguen en el controlador para conservar la verificación de los archivos.

### T-F0-12 · Previsión de los contratos y control de las pruebas · 2026-12-13T16:04:41Z

La instalación remota de la segunda reserva reprodujo FX-TRACE (33,09 s de arranque). Antes del primer sello se construyeron en memoria los contratos de las 8 y las 336 partidas con la identidad devuelta por la máquina. Los seis SHA-256 de los contratos, especificaciones y textos se conservaron a las 15:56:20 UTC en `experiments/F0/prevision_4841ef6cb2741788.json`. Los de contratos y especificaciones coincidieron con los de la extracción independiente. El registro `perfil_ubicacion_C_2684b9a581caf0b6.json` incluye el comando y la comprobación de cada interfaz. El primer trabajo de pruebas de la reserva seguía en curso.

En la comprobación económica de solo lectura pasaron 293 archivos de F1 y 9 de la primera sesión técnica. RunPod comunicó 1,69302871 USD para las cinco reservas anteriores, frente a una cota local de 2,1624 USD. La escritura contable de la quinta factura espera al desbloqueo del registro tras la sexta reserva. El consejo aportó revisores de custodia y perfil independientes en `experiments/F0/auditar_{custodia,perfil}.py`, con sintaxis comprobada y ejecución completa pendiente. La primera verificación adicional de las pruebas rechazó el alias `G/w`. Se resolvió el directorio real frente al del script y se mantuvo el control estricto de cada fichero. La repetición de `auditar_puertas.py --local` confirmó los registros de 94 pruebas sin volver a jugar. `perfil_auditoria_local_C_43dde5f8693cbe74.json` contiene las invocaciones, el fallo, la corrección comprobada y los SHA-256 de las salidas disponibles. El código de los trabajadores y las campañas permanece intacto.

### T-F0-12 · Las seis puertas del perfil · 2026-12-13T16:18:44Z

G-ARNES pasó 66 + 14 casos en 805,19 + 6,30 s. G-RNG pasó 4 + 1 en 342,12 + 0,17 s. G-ORACULOS pasó 4 + 8 en 66,12 + 17,03 s. Se verificaron los hash de comandos, stdout, versiones, imagen y recibos. `dwm.registry.gates check` pasó en F0-smoke y F0-profile con la revisión de las 15:53. Las seis puertas suman 191 pruebas, sin contar dos veces el proceso hijo de estadística. Durante la revisión auxiliar de los recibos, la primera consulta del campo `receipt_sha256` tropezó con un registro de descarga de F1 cuyo esquema es distinto. Se restringió la unión por reserva antes de inspeccionar el campo. La repetición y los controles siguientes pasaron, con descarga de los quince ficheros de los tres ensayos, incluidos registros de ejecución y accesos. Comandos y salidas en `experiments/F0/perfil_auditoria_puertas_C_1e9b80f45b7a51e6.json`.

Verificaciones auxiliares en `perfil_auditoria_calculo_C_bad8f412ced1a1ac.json`. En memoria se comprobó la incorporación de las cinco facturas anteriores y el rechazo de 17 errores de integridad. El cálculo independiente reprodujo los 30 paneles y 13 totales sintéticos y detectó 344 alteraciones de campos. El lector de resúmenes distinguió tres salidas correctas y cinco incorrectas. El revisor de custodia comprobó mediante `wsl.exe --exec /usr/bin/python3 -I -S -B -` y datos sintéticos la única anotación admitida tras una baja, la de facturación vinculada a esa reserva, con 7 aceptaciones y 52 rechazos esperados. Estas pruebas no generan puntuaciones. Sigue pendiente el ensayo completo de 8 + 336 partidas.

El consejo de planificación examinó el plazo de trabajo renovado a las 15:48:39 UTC del día 14. La reserva sigue con su propio límite y el gestor actual conserva las 01:33:53 UTC del día 14. Se recalculará la admisibilidad con tiempos de lotes, transferencias y márgenes tras el cierre de T-F0-12. Cualquier cambio de plazo que afecte al código requerirá enmienda y las verificaciones de la nueva revisión antes del siguiente sello. Nunca se prolonga una reserva activa ni se cambia un contrato ya sellado.

### T-F0-12 · 8/8 de humo y apertura técnica del perfil · 2026-12-13T16:37:10Z

Con los seis controles en verde, pasaron los 9 arranques independientes frente a guion en 76,15 s y el transporte ONNX de plat en 6,81 s, 48 frames de asiento activo. `experiments/F0/arranques_78604f4fe02f08b6.json` deja 9.984 frames físicos, 9.408 decisiones, 1.024 pares exactos de Es y cero fallbacks, fallos WM, discrepancias Es y rellenos de mando en las nueve pruebas. La ventana central es de 128 ticks sobre ocho carriles. Su tasa no se extrapola a partidas completas. La reproducción de pruebas queda en `puertas_9be0e23e0ea45753.json`.

`bash scripts/camp.sh --prepare F0-smoke`, `bash scripts/camp.sh F0-smoke 1` y la comprobación independiente de su informe y telemetría pasaron en el primer intento. Ocho partidas, 58.967 frames físicos en 757,271 s de bucle, 77,868 f/s, carga de 4,919 s, 30,127 s de espera térmica, cota de RSS de 3.787.407.360 bytes, pico observado por PID de 706.740.224 bytes de VRAM y 201.326.592 bytes reservados por Torch. Ventana térmica verificada, sin incremento de ninguno de los dos contadores. El archivo comprimido muestreado cubre 12.642 frames de referencia. El sello de la telemetría es `bffb7ea20e6c11160ff5bf38673c099e4e4239b51982f98a756e023d8c79dd77` para el JSON verificado. El tiempo total del trabajo remoto fue de 830,5 s.

Se inició `CAMP(F0-profile, 1)` en el mismo equipo. Los seis SHA-256 de los contratos, textos y especificaciones de ambas campañas coinciden con la previsión de las 15:56:20. Los comandos adicionales, las comprobaciones y los archivos de salida están en `experiments/F0/perfil_arranques_y_humo_C_96a3d6ab3c5d69aa.json`. En curso la primera de las siete celdas, sin lectura de puntuaciones. La campaña requiere las siete completas.

### T-F0-12 · Revisión de alcance económico · 2026-12-13T17:34:34Z

Dos de dos votos solicitan aplicar a partir del próximo alquiler la regla siguiente, tras verificar la descarga y el cierre de la reserva que sigue activa. Se ha leído exclusivamente el cómputo publicado de la otra investigación y su CSV de costes. La retención histórica provisional se conserva en las reservas anteriores.


La reserva técnica iniciada a las 15:51 UTC conserva su duración máxima de 22.800 segundos, la retención de 11,060233 USD, la cota de 6,685 USD y todos sus límites. Esta decisión no modifica ningún contrato, prueba o prerregistro. Solo se aplica tras la retirada, descarga y conciliación de esa reserva.

Al leer el registro económico de Push-T a las 17:33 UTC se observaron catorce cierres. Su informe `continuacion_12dic/COMPUTO.md` (SHA-256 `e5ba5005df3b4472fc83c51ba9b87dc12e18462b9ec2dc0b900f88baced839a1`) describe un límite propio del estudio y una imputación que incluye el descenso global de saldo. Los intentos 12 a 14 coinciden con la reserva de Melee. Sus imputaciones suman 2,653021 USD y las cotas por tarifa publicadas suman 1,39 USD. El descenso global puede reflejar otros cargos. La diferencia no permite asignar un importe exacto a Melee.

El consejo de custodia y el de planificación coincidieron en conciliar cada alquiler de Melee por su identificador y retirar la retención histórica provisional de otro proyecto en los despachos posteriores. La autorización del usuario de 22 USD se aplica al conjunto de los trabajos de Melee e incluye GPU y almacenamiento. No se transfiere ningún saldo de otro proyecto. Cada reserva propia computa una sola vez por el máximo entre su cota local y las cifras acumuladas de facturación por recurso. Se mantienen los fallos, el redondeo, los 120 s de margen en cada cota y los 2 USD de reserva general. Para admitir otro alquiler se necesita la baja verificada de los anteriores y se exige que el gasto propio acumulado más la nueva cota y el margen general no excedan 22 USD. Se contrasta también con el saldo real disponible, descontando compromisos pendientes que aún no figuren en él, sin suponer recargas ni usar el saldo para atribuir facturación.

Los límites operativos se revisan de nuevo con la tarifa, el inventario, las versiones y los tiempos medidos antes de contratar. No se modifica la actividad de Push-T.

## 2026-12-14 08:51 UTC · T-F0-12 en curso · Interrupción en la 4090 y reanudación independiente

- Incidencia del 13 a las 18:13 UTC. La ejecución de `dwm.cloud.controller` con `--duration 22800 --hold-usd 11.060233 --scope technical` acabó con `TimeoutError` al despertar el cliente. La entrada en espera se comprobó en Kernel-Power. Último progreso de Es a las 18:13:13, con 11 de 48 líneas observadas y sin recepción final. Desconocemos la salida física del trabajador. No se reconstruyen partidas desde el progreso. Se verificaron los ocho recibos anteriores, el estado EXITED y la retirada del pod con su volumen. La reserva comenzó el 13 a las 15:51:19 y la retirada se confirmó el 14 a las 08:21:43 (59.424 s de pared por reloj UTC). El registro bruto `test-F0-12-lease2.TOGCC8Sf` conserva SHA-256 `ebe9bd369f56bea01699b7ce361272a517ad2b873d1b5c4c995e97191cfa547b`.
- Resultado parcial en la 4090. El humo y dos B48 de A se recibieron íntegros, 104 partidas técnicas. Se conserva la campaña `F0-profile` interrumpida y la revisión `0bcb89218e133be898e75cb82ced7745d6d824584d11acd0f3c59ccdd37629d8` archivada. No se mezclan las medidas entre máquinas. El despacho 9 de Es queda **FALLADO** por pérdida de entrega, primera oportunidad consumida. `experiments/F0/archivar_entrega_es.py` en prelectura, con `--archive` y en poslectura verificó el acta `lost_es.json` de SHA-256 `4152c6eded75c525a5b52cc814d89a0c33d26d44d94b7af9d53b4e798b1fc292`. Se preservan las cadenas de intentos y alarma. `dwm.farm.monitor.resolve` registró la revisión `d3bbaf8340298b04f03f04487a6e1d0a2d0754ecc7c702221c1e765d2551aea9` después del control de ausencia de trabajadores, verificación de recibos y retirada.
- Decisión delegada conforme al acuerdo sobre los STOP. El consejo de custodia y perfil aprobó un perfil local íntegro e independiente, una sola oportunidad local para Es y dos identificadores nuevos. Las enmiendas previas a abrir el diseño están en `experiments/{F0-profile,F0-smoke-WSL1,F0-profile-WSL1}/AMENDMENTS.md`. El controlador de sesión solicita mantener el equipo despierto solo durante la ejecución en primer plano con alimentación de red al arrancar. Se restaura en `finally`. No se altera la política de energía. Se mantiene la guarda térmica.
- El saldo compartido de 0,41 USD no permite el mínimo de 1,085 USD. No se alquilaron recursos nuevos. La conciliación por recurso de las 08:36 con `experiments/F0/conciliar_suspension.py` obtuvo 22.839,527 s de GPU y 7,51446736 USD publicados en total para Melee, con posibles ajustes de disco pendientes. Se retienen 8,8474 USD y la reserva de 2 USD bajo el máximo de 22 USD. Se preserva el libro original, incluida la cota provisional que aplicó la tarifa de GPU durante toda la suspensión.
- Implementación en `dwm/farm/{sites,design,campaign,integrity,technical,telemetry_evidence,profile,costs,measurement,supervisor}.py`, `dwm/{registry/{access,report,gates},eval/prereg}.py`, `scripts/{camp,profile_arms,mem_guard}.sh`, `M/train/farm/run.py` y `tests/test_wsl_*.py`. Tras `bash scripts/sync_wsl.sh`, 188 pruebas con pytest **APROBADAS** en 34,56 s, trazas `test-F0-12-WSL1-unit.aEgJwsLd` y `test-F0-12-WSL1-pre.upLkrOCe`. Se verificó `sites.compare_design` para las ocho partidas y los siete lotes de 48 sin lanzar la granja, incluyendo pesos, semillas, puertos y rivales. Se iniciaron las puertas de la revisión `652a010d2165f3fa16f5adb91e008dfdad071684589ccb84d5bccb4e98fe8504` a las 08:49 UTC. T-F0-12 sigue abierta tras unas 21 h 24 min de pared acumuladas desde el 13 a las 11:26:44 UTC.

## 2026-12-14 09:09 UTC · T-F0-12 en curso · Verificación del lanzamiento en WSL1

- Al revisar las vías de ejecución independientes con el consejo se descubrió que el generador aceptaba WSL1 pero el supervisor y el trabajador todavía consultaban el catálogo base. La construcción en seco anterior cubría el contrato, sin recorrer estos dos puntos. Ninguna campaña local se había sellado o lanzado. Tampoco se había consumido oportunidad alguna de Es local.
- A las 09:04:05 y 09:04:06 UTC se interrumpieron mediante SIGINT exclusivamente los dos procesos de pytest propios ya obsoletos. Se comprobó su filiación, hora de inicio, comando, destino de la traza y ausencia de trabajadores de granja. G-ARNES y G-SOMBRA de `652a010d2165f3fa16f5adb91e008dfdad071684589ccb84d5bccb4e98fe8504` quedaron con salida 2, sin aprobar. Sus 37 y 2 casos parciales respectivamente no se contabilizan. Las trazas permanecen intactas.
- `bash scripts/sync_wsl.sh` y `"$PY" -B -m pytest -q --tb=short tests/test_wsl_routing.py` reprodujeron el defecto con 4 fallos y 2 aprobados en 3,13 s. En `dwm/farm/campaign.py` unifiqué la lista de ejecución para el CLI de preparación, el supervisor y la guarda del trabajador. La lista de diseños original se conserva en `design.IDS`. El comando idéntico tras sincronización pasó 6/6 en 1,26 s, incluida la denegación de identificadores ajenos. El recorrido sintético comprobó las ocho celdas, los sellos, la guarda del trabajador, el saludo de Phillip y el cierre. `sites.compare_design` volvió a confirmar en seco el diseño original íntegro. Revisión candidata `58d7ffc9c270e44dfdad2b904a5d8a80c9522083c364c5a5b5ebe464842bc6d6`, biblioteca nativa `b48b816746c0b189482ec7df7b37b6aae6a3faa07eb639e10fa2a1241b06d481`.
- El código de los dos auditores locales de `experiments/F0/auditar_{puertas,perfil}_wsl1.py` fija esa revisión antes de abrir campaña. Se validó en memoria el lector del acta, incluido el rechazo de entregas de otra máquina y de sustituciones de contadores. El ensayo sintético no acredita ninguna puerta local. Se repiten las seis puertas y la regresión antes de abrir la granja.
- Evidencia reproducible en `experiments/F0/perfil_acceso_wsl1_4165609550414551.json` y `experiments/F0/perfil_interrupcion_14_741dd5ef4aaea084.json`. Este bloque consumió unos 19 min de pared desde el primer lanzamiento local. La serie de conciliación de gastos está en `experiments/F0/perfil_pruebas_saldo_14_98601da03aa91e2c.json`. Los dos primeros contrastes de factura fallaron al comparar cifras redondeadas con fracciones de mayor precisión y por el crecimiento del coste de almacenamiento ya publicado. Se conservaron los fallos y se compararon importes por tramo y componente a la precisión de ocho decimales del libro. El 14 a las 08:53:18 UTC, RunPod informó un saldo prepago de 0,4102735648 USD.

## 2026-12-14 09:30:52 UTC · T-F0-15b · DONE

- Archivos. registry/{pusht_watch.jsonl,pusht_reviews.json}, experiments/F0/lecturas_J11/{elites,fondos,gimnasios,giro,muestras}.json, experiments/F0/vigilante_lectura_11_06e17614a5a3aa55.json, experiments/F2/AMENDMENTS.md y research/plan_sota_melee/11_LECCIONES_JEPA_PUSHT.md §§5 y 7.
- Revisión `58d7ffc9c270e44dfdad2b904a5d8a80c9522083c364c5a5b5ebe464842bc6d6`. Tiempo de pared 1095 s, desde 2026-12-14T09:12:37Z.
- Comandos ejecutados

```bash
cd "$DWM" && $PY -m dwm.registry.pusht_watch --root "/mnt/c/Users/Álvaro Schwiedop/Desktop/KriptaStudios/investigacion-encoder-jepa-pusht" --maxdepth 5 --out $DWM_REG/pusht_watch.jsonl --preview
cd "$DWM" && $PY -m dwm.registry.pusht_watch --root "/mnt/c/Users/Álvaro Schwiedop/Desktop/KriptaStudios/investigacion-encoder-jepa-pusht" --maxdepth 5 --out $DWM_REG/pusht_watch.jsonl
cd "$DWM" && "$PY" -m dwm.registry.gates run G-VIGIA
```

APROBADO. Undécima lectura, adicional, sin escribir bajo Push-T ni ejecutar sus programas. Primera prelectura de 77 archivos con cambios. Al contrastar la huella de README y repetir la prelectura se añadieron dos archivos. Lectura oficial a las 09:26:47 UTC del 14 de diciembre. El consejo revisó los 79 archivos. El cotejo verificó 47 dictámenes, de ellos 40 cerrados, 3 parciales y 4 pendientes. G-VIGIA pasó 1 prueba en 1,46 s. Huella de los dictámenes `014bd778fdba51b0b184d6683409135f4b5802ac3e620e9aae59ce4270059d92`. Comandos auxiliares y huellas de las cuatro trazas en el diario adjunto. Corregí el orden de los bloques del parche de la tabla antes de cotejar íntegramente los dos documentos.
 
La réplica en 48 pares favorece el arranque neutro en su dominio. En la nueva distribución con iluminación, la recuperación bajo sombra suave falla ante una banda de borde marcado. En otros 512 inicios continuar el predictor mejora 9,11 pp frente al primer ajuste. La ventaja frente a reiniciar sigue inconclusa y la compresión fuerte pierde 6,05 pp. La doble búsqueda no llega al mínimo. Se mantienen los controles de distribución, inicialización, lector y consumidor, las mediciones de utilidad física y las pérdidas de referencia. Se enmienda el cómputo de F2 por la conciliación de gastos separada con Push-T. No cambia ninguna regla de selección. No hay contradicción con decisiones ejecutadas.

## 2026-12-14 09:38 UTC · T-F0-12 en curso · Conciliación de cargos y regresión local

La consulta de RunPod a las 09:31 UTC filtró por los seis equipos alquilados por Melee, con sus ventanas de reserva y baja. Se confirmaron cero pods activos. La reserva de la interrupción tiene 18 tramos horarios publicados. Incluyen 22.839,527 s de GPU, 5,64643866 USD de cómputo y 0,18240740 USD de almacenamiento. Son 5,82884606 USD en esa reserva. El incremento posterior de 0,01018518 USD corresponde únicamente al disco. El proveedor muestra **7,52187477 USD** por las seis reservas de Melee, frente a la cota interna de 8,8474 USD. Se retienen 2 USD de reserva. El margen contable de 11,1526 USD bajo el límite de 22 USD no es el saldo de la cuenta prepago, que informa de 0,4102735648 USD. No se contrató nada más.

`"$PY" -B "$DWM_EXP/F0/conciliar_suspension.py" --guardar` rechazó inicialmente la ruta WSL enlazada por `$G/w`. Se corrigió la comprobación para requerir la sede resuelta de `experiment("F0")`, el directorio de este auditor y el del libro bajo la misma raíz. El comando original con la misma entrada se ejecutó correctamente. Acta `experiments/F0/CONCILIACION_a936ef0b0cdbd96c.json`, SHA-256 `a936ef0b0cdbd96c5f155d89f6da530661a09308bfcae34a1d48500b49ac8064`. La prueba adicional confirmó idempotencia, rechazo de redirección y diez mutaciones de facturación y custodia. El libro original conserva la huella `10c033747c325fb8cc3b19e62174e00cd57e03f44122707939cad61c5612b5b4`. El diario `experiments/F0/perfil_saldo_cierre14_b7a8584fe8ef35f4.json` conserva las entradas de la consulta ya anonimizadas y los comandos. El contraste final y las pruebas de publicación ocuparon unos seis minutos de pared.

Se archivaron y comprobaron las 248 fuentes de DWM y 392 del árbol de granja para `58d7ffc9c270e44dfdad2b904a5d8a80c9522083c364c5a5b5ebe464842bc6d6`. La regresión sin partidas pasó 280 + 176 + 64 + 54 = 574 pruebas en 507,54 s de pytest y se comprobó la recolección de los diez casos de arranque. Las puertas de simulación y los arranques efectivos se acreditarán aparte.

### T-F0-18 · seguimiento de la fuente pública · 2026-12-14 09:47:09 UTC

**Aprobado como contraste adicional** de la tarea ya cerrada. Inicio 09:36:39 UTC, 630 s transcurridos. La rama pública avanzó cuatro commits de `ad90304` a `505346a`. Consulta de commits, comparación y lista de publicaciones en GitHub. Segundo clon superficial sin checkout en `$G/dwm-data/upstream/melee-llm-505346a661d4`. Ejecutados `git rev-parse HEAD`, `git ls-tree -r HEAD` y `git show HEAD:docs/experiments/…` para leer los documentos, sin ejecutar el código. Ambos comandos registrados salieron con estado 0. Véase `experiments/F0/mateo_actualizacion14_f9a5fec63df5037e.json` con sus scripts completos, salidas y SHA.

Se modifican tres documentos entre 357 y 358 entradas. El comparador comprueba ambos commits, el conjunto de diferencias, los objetos y huellas de E47/E48, los doce cortes, los cambios de rivales, los campos sin veredicto y la ausencia de nombres de pesos de las cuatro extensiones indicadas. En el paso 1100 de E47 hay 46, 46, 46, 46 y 48 victorias de 48 a D0. E48 parte de ese paso a D2 y aún no aporta resultados. Se mantiene la comparación protocolar con M-6. No hay evidencia de un duelo directo. Ficheros en `experiments/F0` — `Mateo_20261214_f300b2e2dbc0a1c3.json`, `MATEO_UPSTREAM.md` y el registro anterior. Añadidos M-9p y la nota de seguimiento a `01_BENCHMARKS_Y_SOTA.md`. Comprobada su equivalencia con el original al retirar ambas inserciones. Sin cambios en revisiones de código, paneles ni cortes protegidos.

### T-F0-18 · vigencia adicional de B1 · 14 de diciembre de 2026

**Aprobado el cotejo, sin cumplimiento de S6.** Comprobación de las 09:47:47 a las 09:54:43 UTC, 416 s en paralelo. El visor web público devolvió un error sin cuerpo. Las novedades de E47/E48 corresponden a otra pista y no informan del estado de B1. El consejo de custodia y conciliación aprobó por unanimidad una consulta puntual adicional, tras registrar la decisión acotada B1.R14.1 con `$PY -m dwm.registry.access open --stop STOP-12 --authority delegated_council --note …`.

Dos fallos locales previos a consultar. La copia distribuida envuelve el objeto en `payload`. Una vez respetado ese contenedor, convertir el ancla 1500.0 a entero mantenía la igualdad numérica y cambiaba la huella, lo que el test rechazó. Resuelto conservando el tipo exacto. Los seis casos de datos corruptos se rechazan y la mutación de tipo cambia el SHA. Comandos Python, decisión, fallos registrados y huellas en [el diario de comprobación](../delay_world_model/experiments/F0/b1_vigencia_14_6fd7410220b30121.json). El primer sondeo de estructura sin diario produjo `KeyError: standings` en la copia local.

Un solo GET autorizado a [la API oficial](https://melee.m19182.dev/api/bench) mediante `http.client.HTTPSConnection` con TLS verificado, sin credenciales, cookies, redirecciones, reintentos ni compresión. Límite de 5 MiB. HTTP 200 y 226673 bytes en memoria a las 09:53:45 UTC. Cuerpo descartado, huella `7ef47a46f83b35bd4a639265b31556fb064a06b4e34adae413e1f4332af44242` idéntica a la del certificado original. El [agregado verificado](../delay_world_model/experiments/F0/B1_public_51313e3e0c0dabf6.json) tiene el mismo SHA interno `045e8ca09d81254b9ba0bf093bfb35eaadd76ee529c458f9a8c0c99fbc241398` que la comprobación del día 13. Los 70 jugadores, método, ancla y fecha del 17 de noviembre coinciden. Faynt sigue primero con 370 victorias en 370 partidas. No figura neutral2. En `01_BENCHMARKS_Y_SOTA.md` se actualizó únicamente la vigencia de B1 y el enlace a ambos certificados. Sin lectura de partidas, envíos ni cambios de umbral.

### T-F0-12 · cobertura de la memoria por proceso en WSL1 · 14 de diciembre de 2026

**Aprobado el diagnóstico previo, continúa T-F0-12.** De 09:58:45 a 10:04:19 UTC, 334 s en paralelo. Se contrastó la medición local en un proceso propio de pruebas CUDA. La sonda `dwm.farm.measurement._process_vram` no identificó un único consumo para ese PID. El diagnóstico agregado de Windows con `Get-CimInstance` y `nvidia-smi --query-compute-apps=pid,used_memory` confirma cero registros con memoria numérica entre 43 y cero coincidencias del anfitrión WSL entre 74 contadores. El primer formateo de PowerShell omitía columnas al combinar estructuras distintas, corregido con `ConvertTo-Json` antes de guardar. Se contrastaron directamente las especificaciones de [NVML](https://docs.nvidia.com/deploy/nvml-api/latest/api/structnvmlProcessInfo__t.html), [CUDA en WSL](https://docs.nvidia.com/cuda/wsl-user-guide/index.html) y [PyTorch](https://docs.pytorch.org/docs/main/generated/torch.cuda.memory.max_memory_reserved.html).

El consejo de perfil y custodia confirmó la definición fijada el 13 a las 11:28 UTC. Picos de memoria propios del asignador CUDA por proceso y brazo, con el dato del controlador opcional y separado. Ausencia explícita si el controlador no lo comunica. No se imputa el consumo global. Un dato ausente no certifica el total del PID. Sin cambios de instrumentos, umbrales, revisión ni intentos. Constan el [registro de órdenes y huellas](../delay_world_model/experiments/F0/perfil_vram_wsl1_4cd2ddc381b0fe0d.json), los [contadores agregados del anfitrión](../delay_world_model/experiments/F0/GPU_WDDM_b8e9fb6b320e0027.json) y la aclaración prospectiva en `experiments/{F0-smoke-WSL1,F0-profile-WSL1}/AMENDMENTS.md`. Ambas inserciones se releyeron y verificaron antes de publicar los contratos.

### T-F0-12 · inventario intermedio de trazabilidad · 14 de diciembre de 2026

**Comprobación de inventario aprobada.** De 10:07:42 a 10:09:51 UTC, 129 s en paralelo. Se recorrieron los diarios `perfil_*.json` del esquema `dwm/F0/journal/1` con `strict_json`, `file_sha` y `sha`. En el corte previo al inventario se comprobaron 31 diarios, 100 invocaciones distintas y 282761 bytes. 85 salidas con código cero y 15 no nulas, incluidas las pruebas negativas y errores previos. Los tres archivos del grupo de verificación WSL1 en ejecución se sellarán con los comandos al finalizar.

Se localizaron además tres diagnósticos auxiliares de inspección y recuperación sin pareja registrada de comando íntegro y código de salida. Se conservan sus nombres, tamaños y SHA-256, verificados dos veces, en [resguardos técnicos](../delay_world_model/experiments/F0/resguardos_tecnicos_033cc461488aba45.json). Los tres figuran con `evidence_of_pass=false`, sin imputar comandos, salidas ni aprobaciones. [Registro de custodia](../delay_world_model/experiments/F0/perfil_resguardos_14_9e2f1e6565776f2a.json). No son pruebas de aceptación. La consulta de saldo de RunPod a las 10:09 UTC devolvió 0,4102735648 USD. No se contrató ningún recurso.

### T-F0-12 · rechazo del informe detallado del supervisor · 14 de diciembre de 2026

**El primer lote de puertas en CPU falló. Repetición íntegra del supervisor aprobada.** La [regresión de WSL1](../delay_world_model/experiments/F0/perfil_regresion_wsl1_65f2c4c129a927c4.json) obtuvo 280 + 176 + 64 + 54 = 574 pruebas superadas en 507,54 s. Después, a las 09:17:56 UTC arrancó el [lote de CPU](../delay_world_model/experiments/F0/perfil_captura_wsl1_8e3fca56882766dc.json). G-SOMBRA aprobó las 37 pruebas en 4944,62 s. Se verificaron 4 × 10.000 pares sin discrepancia en Es, incluido el caso sintético. En G-SUPERVISOR las 39 pruebas seleccionadas pasaron en 236,10 s y el comando pytest salió con código 0. La puerta emitió un rechazo a las 10:49:40 UTC. Se conserva sin modificar el rechazo y la salida 1 del conjunto. El auditor externo solo admite conjuntos de órdenes terminados con éxito, por lo que también se está repitiendo G-SOMBRA en solitario.

La opción de diagnóstico `-rP` mostraba la salida capturada de pruebas aprobadas. En `tests/test_registry.py:159–173` se simula un subproceso que declara cuatro aprobadas y una omitida para demostrar que se rechaza una omisión incluso cuando el subproceso devuelve cero. La simulación apareció en la salida de G-SUPERVISOR y la propia puerta la rechazó. La [reproducción aislada](../delay_world_model/experiments/F0/perfil_reproducir_captura_wsl1_d935d7334b9424c4.json) confirma una prueba aprobada en ambos casos, 3,36 s con esa opción y 4,13 s con las opciones por defecto. El texto simulado sólo aparece en la primera salida. Se mantuvieron intactos prueba, selección, revisión, detector y criterio.

A las 10:50:46 UTC se repitió `$PY -m dwm.registry.gates run G-SUPERVISOR` con las opciones literales de 07. Veredicto aprobado a las 10:54:24 UTC con 39 aprobadas y una excluida por el filtro normativo en 198,78 s. Duración transcurrida desde el primer rechazo hasta esta aprobación, 284 s. Continúan la estadística y las demás puertas.

## 2026-12-14 11:13:20 UTC · T-F0-15b · DONE

- Archivos. registry/{pusht_watch.jsonl,pusht_reviews.json}, experiments/F0/lecturas_J12/{raiz,gimnasio,contrastes,selectiva,adenda1}.json, experiments/F0/vigilante_lectura_12_68ba9a8bc5f24f1b.json y research/plan_sota_melee/11_LECCIONES_JEPA_PUSHT.md §§5 y 7.
- Revisión `58d7ffc9c270e44dfdad2b904a5d8a80c9522083c364c5a5b5ebe464842bc6d6`. Tiempo de pared 1820 s, desde 2026-12-14T10:43:00Z.
- Comandos ejecutados

```bash
cd "$DWM" && $PY -m dwm.registry.pusht_watch --root "/mnt/c/Users/Álvaro Schwiedop/Desktop/KriptaStudios/investigacion-encoder-jepa-pusht" --maxdepth 5 --out $DWM_REG/pusht_watch.jsonl --preview
cd "$DWM" && $PY -m dwm.registry.pusht_watch --root "/mnt/c/Users/Álvaro Schwiedop/Desktop/KriptaStudios/investigacion-encoder-jepa-pusht" --maxdepth 5 --out $DWM_REG/pusht_watch.jsonl
cd "$DWM" && "$PY" -m dwm.registry.gates run G-VIGIA
```

APROBADO. Duodécima lectura adicional del vigilante. La primera prelectura encontró 14 archivos, la segunda añadió el protocolo de luz selectiva. Se rechazó el primer intento oficial por la aparición de SENSIBILIDAD.md. Se leyó íntegro y se registró su nueva huella. El intento posterior quedó bloqueado antes de lanzar el vigilante por 16,24 GiB libres en C:. Una vez recuperados 30,87 GiB, se completó el vigilante a las 11:09:01 UTC. El cotejo de la fuente y el registro confirmó 16 documentos y 11 dictámenes, tres cerrados, tres parciales y cinco pendientes. SHA-256 de los dictámenes `a0a5643db32af1ffe5ba72b219d0dc327e78fd06dcc034dfee25b38496b29065`. G-VIGIA aprobó una prueba en 0,24 s. Detalle de las órdenes, salidas y fallos en `vigilante_lectura_12_68ba9a8bc5f24f1b.json`.

El filtro de imagen mejora con fuerza frente a otro tratamiento y no conserva el margen en empuje frente a blanco. En las segundas lecturas se cumple un contraste local con 64 ganancias y nueve pérdidas, falla la afirmación temporal completa y queda pendiente la réplica de signo. La identidad exacta de píxeles activa el filtro incluso para las 1.024 fotos blancas del banco conocido. Se mantiene la medición por distribución y consumidor, así como L8 exploratoria. No cambia ninguna familia, brazo, criterio ni presupuesto. R-06 ya recoge la separación entre medición de lectura y control. Solo lectura de Push-T, sin usar sus procesos.

## 2026-12-14 11:59 UTC · T-F0-12 · Reanudación en Windows, WSL1 · EN CURSO

Se conserva la revisión `58d7ffc9c270e44dfdad2b904a5d8a80c9522083c364c5a5b5ebe464842bc6d6`. La ventana local abarca desde el lanzamiento de G-ARNES a las 09:08:04 hasta las 11:59 UTC (10.256 s de reloj, con solapamiento). Los tiempos de cada pytest proceden de su propia salida. Los archivos citados a continuación están en `experiments/F0`. Los diarios incluyen la orden literal, código de retorno y SHA-256 de cada registro en `$DWM_DATA/technical`.

- `perfil_cpu_wsl1_aba2020df44ded74.json`. Tras separar los informes de captura, `$PY -m dwm.registry.gates run` pasó G-SUPERVISOR (39 en 198,78 s), G-ESTADISTICA (18 en 669,44 s con una comprobación interna de 14,14 s) y G-VIGIA (1 en 0,10 s). Antes de la auditoría se repetirá G-VIGIA por la lectura 12 del vigilante.
- `perfil_espacio_wsl1_8468f012e23163a7.json` y `perfil_espacio_wsl1_b_99944bbd3898e3c7.json`. FALLIDOS por la protección de espacio. G-ARNES devolvió 12 fallos, 54 aprobados y 6 deseleccionados en 6670,51 s. Once fallos directos de la guarda y uno al repetir la fixture en un subproceso. G-SOMBRA devolvió 28 fallos, seis errores y tres aprobados en 728,29 s. La repetición devolvió 28 fallos, dos errores y siete aprobados en 518,32 s. Ninguno da una puerta válida. El mínimo de 20 GiB en C y las comprobaciones en cada lanzamiento se mantienen.
- `MAC_COMPUTE.md`, `mac_capacity_72db5aa1e5175bd5.json` y `perfil_sondeo_mac14_88f21e4a9f35b11b.json`. El usuario autorizó valorar cómputo en el Mac. Apertura limitada 11:10:43 UTC y cierre 11:17:52 UTC (429 s). Dos muestras de CPU con 0 % libre y 193–210 MiB de memoria sin uso. Se eligió Windows siguiendo la instrucción posterior del usuario. Solo medición de capacidad, sin envío de datos, lanzamientos, cambios de procesos ni apertura de Dolphin.
- `perfil_wsl_interrupciones14_f935649fcba4b8bd.json` y `perfil_wsl_intento9_c0c3dad7a107ca39.json`. INTERRUMPIDOS. G-ARNES gpu3 y gpu4 terminaron con códigos 15 y 1 durante la espera térmica. G-SOMBRA shadow6, shadow7 y shadow9 devolvieron 1 sin resumen pytest. Dos intentos de conexión de G-SOMBRA, shadow5 a las 11:35 y shadow8 a las 11:55, terminaron en Windows con `Wsl/Service/0x8007274c` y `Wsl/Service/E_UNEXPECTED` antes de abrir un registro de pruebas. No se asigna un resultado de puerta ni se unen fragmentos.
- Comprobaciones de infraestructura con `wsl.exe --list --verbose`, `free -b`, `/proc/pressure/memory`, `/proc/vmstat`, `dmesg --color=never`, `df -B1`, `nvidia-smi` y `bash scripts/mem_guard.sh --auto --jobs 1`. El kernel anterior contabilizó dos intervenciones OOM, con swap libre 0 de 4 GiB y seis compiladores externos que sumaban unos 14.712 MiB residentes. Hubo otros desmontajes de Ubuntu sin nuevo OOM. No se presupone su causa. La lectura de las 11:54:49 dio 14,07 GiB disponibles en WSL, 81,81 GiB libres en C, sin proceso de granja y ambas campañas WSL1 aún sin intentos. Tras otro corte a las 11:56 se observa un kernel nuevo y un proceso de Docker nuevo, sin que Melee haya reiniciado servicios.
- El consejo acuerda probar una sola puerta cada vez, preservar los pases completos de la misma revisión y aplazar humo y partidas hasta completar la auditoría. `G-SOMBRA` se repite entera desde las 11:58:02. Se respeta la selección del usuario de Windows/WSL. El saldo de RunPod a las 11:55:34 fue 0,4102735648 USD. No se creó ningún recurso. No se ha abierto material de evaluación reservado.

Sigue pendiente conseguir la serie íntegra de puertas de WSL1, el humo y los siete B48 de la misma sede. T-F0-16 permanece bloqueada.

### 2026-12-14 12:16 UTC · T-F0-12 · Control de la comparación adicional entre procesos

La repetición completa de G-SOMBRA del 14 de diciembre a las 11:58:02 UTC terminó con 37 aprobados en 744,49 s y código 0. Se cerró en `perfil_sombra_wsl1_e346151213416d5e.json`. La comprobación de los 40.000 pares de checkpoint y los 40.000 de la vía de dos lotes devolvió cero discrepancias. G-SOMBRA comprueba igualdad en la misma asignación nativa para checkpoint y traslado al mismo destino para el formato portable.

A las 12:12:21 UTC FALLÓ un diagnóstico adicional. Pedí que la huella de cada serie original de checkpoint coincidiera también con la de otro proceso de la misma revisión. No coincidió ninguna de las 32 series. La diferencia se localizó en `reference.original` y `projected.original`, que sí coinciden entre sí en cada proceso. Se conservan el fallo y su diagnóstico. No se asigna al lote anterior, de retorno 1, ningún pase por esta comparación.

El consejo de custodia y conciliación revisó `NATIVE_VERIFICATION.md`, `train/farm/checkpoint_es.py` y T-SHADOW-06. MB, en `src/runtime/batch.c:623–660`, copia el Match completo con la dirección de la arena y su capacidad completa. Su rollback rechaza otra arena. Una serie de SHA-256 sin sus imágenes no permite aislar retrospectivamente qué bytes concretos difirieron. No se presupone que toda diferencia previa se deba a las direcciones.

Antes de ejecutar el control complementario se fija lo siguiente. Se usará solo la fixture de T-SHADOW-06, dos carriles, ancla 777 y 600 pasos en dos procesos sucesivos de CPU. En cada uno se cotejarán las capturas completas de ambas ranuras consigo mismas tras rollback local, se comprobará que una diferencia de un byte es detectada y se medirá la diferencia bruta entre asignaciones. Los `save` de cada pareja se restaurarán en un tercer destino común. Se exigirán igualdad de bytes y SHA-256 en ese destino, inversión exacta en los puntos de control, observaciones iguales a la fixture y conservación del orden de mandos, máscaras y terminales. Se rechazará una pareja con carril o instante cambiado. Entre procesos se cotejarán las trazas observables completas. No se transportará un checkpoint entre ranuras. Las huellas brutas quedarán conservadas. Los casos de campos retirados y FNV corrupta mantienen las pruebas discriminantes de la puerta original. Este control no modifica los criterios de 07, la revisión, el número de intentos ni el contrato de partidas.

### 2026-12-14 12:25 UTC · T-F0-12 · Continuidad comprobable desde Windows y Ubuntu

Desde las 12:09:10 UTC quedó fijado el corte `experiments/F0/continuidad_f6bca8aada68886f.json`, con seis prefijos de registros, 41 diarios con 117 ejecuciones y los 38 ficheros del cierre provisional de F1. `experiments/F0/auditar_reanudacion_14.py` verifica la integridad, el orden de las dependencias, la última ejecución por revisión y sede y los añadidos posteriores al corte. Las 36 filas de tarea contienen 25 tareas distintas aprobadas de 67. Solo T-F0-12 tiene todas las dependencias satisfechas entre las que faltan. Los tres registros auxiliares sin contrato completo siguen excluidos. El último estado de cada puerta por sí solo no certifica el conjunto.

- Windows, Python 3.14 con `-B -E -s -X utf8`, primero `research/delay_world_model/experiments/F0/auditar_reanudacion_14.py` y luego `test_reanudacion_14.py`. Las diez pruebas pasaron en 0,118 s y en la repetición de las 12:21 UTC en 0,152 s. Windows comprobó las huellas de W sin atribuirse lectura de los registros crudos de ext4.
- WSL, `"$PY" -B "$DWM_EXP/F0/test_reanudacion_14.py"` y `"$PY" -B "$DWM_EXP/F0/auditar_reanudacion_14.py" --local-logs`. Diez pruebas en 2,288 s y 120 registros locales comprobados, incluidos 93 comandos con salida 0 y 24 con salida distinta de 0, además de los tres auxiliares. Comandos exactos, salida y huellas en `perfil_reanudacion14_cf85aea8d321b36f.json`.
- Intervalo de cierre y comprobación del corte de 12:09:10 a 12:22:11 UTC, 781 s compartidos con G-SOMBRA y el diagnóstico de asignaciones. Resultado de continuidad aprobado. T-F0-12 sigue en curso, sin sumar una tarea.

### 2026-12-14 12:27 UTC · T-F0-12 · Control de asignaciones y espera térmica

**Prueba adicional de CPU, aprobada.** Entre las 12:23:46 y las 12:25:34 UTC se ejecutó `"$PY" -B "$DWM_EXP/F0/control_direcciones_14.py" --guardar` con los límites de memoria y el preflight de cada proceso. Dos procesos independientes usaron las dos ranuras de `trace_v1`, las semillas 20008 y 20009, el ancla 777 y 600 pasos. En ambos procesos cambiaron las 1.202 huellas de parejas en distintas asignaciones. Los 2.404 traslados por parejas al tercer destino tuvieron exactamente los mismos bytes y SHA de estado. Todos los rollback locales se verificaron sobre toda la capacidad. Las 16 inversiones, 16 alteraciones de capacidad y 28 negativos de identidad dieron el resultado exigido. En los dos procesos se repitieron exactamente las observaciones, mandos, máscaras, terminales y secuencia. El SHA conjunto de las observaciones fue `cb8fd7b7d948361c0567f7517b93efa917e8e7613a34627adb541ff230e3b626`. Este control establece lo ocurrido en la traza de prueba, sin atribuir cada byte de los archivos anteriores a una causa sin evidencia.

`control_direcciones_825261f20a9c98fa.json` y `sombra_verificada_6d8562a7fa9d8b46.json` conservan la evidencia. La aserción adicional original entre procesos permanece **fallida**, código 1. El contraste posterior comprueba explícitamente la diferencia en 32 de 32 series, la igualdad de todos los campos salvo esas huellas y el informe de control. Los 37 casos de G-SOMBRA pasaron en su lote de código 0. En cada vía se verificaron 40.000 pares, sin discrepancias. La demora 18 fue sintética. Los picos adicionales con 48 carriles fueron 307.675.136 y 693.231.616 bytes. No se convalida el lote de código 1 ni se cambia ninguna prueba de 07. Entre la primera comprobación a las 12:12:21 y el cierre a las 12:26:18 UTC transcurrieron 837 s, incluidos el análisis y las consultas.

**Diagnóstico térmico.** Entre las 12:01:03 y las 12:24:21 UTC se hicieron tres observaciones acotadas en Windows. Las diez consultas de `nvidia-smi` dieron margen positivo y señales inactivas con la misma diferencia entre los contadores de software de temperatura y potencia. En 180 consultas de NVML la máscara instantánea valió cero. En los tres intervalos los campos 74 y 269 crecieron exactamente lo mismo en ns. En dos nuevas lecturas, tanto individuales como agrupadas, ambos aumentaron 30.600.006.784 ns en 30,102 s de reloj. El equipo informó 81 y 83 °C. Los dos campos devolvieron rc 0 y tipo 3. No se dispone de temperatura de memoria ni de su umbral. Identificación del controlador, lecturas numéricas y programas en `diagnostico_termico_c0df812b93a04a94.json`. Referencias a NVML y NVIDIA SMI en ese registro. Comprobación reproducible en `perfil_thermal14_024b773347158a23.json`, código 0.

El consejo de perfil y conciliación mantiene la guarda previa completa. La coincidencia de contadores no permite atribuir tiempo térmico real, sustituir un sensor por otro ni descartar el riesgo de limitación. No se cambian potencia, frecuencias, servicios ni controladores. A las 12:23:32 UTC se interrumpió **solo** el proceso de espera térmica propio de `gpu5` tras 699 s. Se verificaron pidfd, usuario, argumentos, directorio, grupo, padres, tubería, fichero y estado de espera. Salida 130 sin ejecución de G-ARNES ni consumo de partida. La espera se inició de nuevo a las 12:25:44 UTC tras el control de CPU. Solo se conserva la sonda ordinaria de la guarda. `perfil_control_sombra14_993afb0be48ecc2e.json` reúne los seis comandos, sus huellas, estado y salidas. Las mediciones están solapadas en tiempo de pared con las pruebas anteriores. T-F0-12 sigue pendiente.

### 2026-12-14 12:31 UTC · T-F0-12 · Respaldo de pruebas tras las interrupciones de Ubuntu

Como protección adicional ante los desmontajes de la distribución, se conserva en W una copia verificable de los registros técnicos cerrados de T-F0-12. En `experiments/F0/respaldo_pruebas_e2743ee9996bc6a5.json` hay 481.351 bytes de salida original de 45 diarios, 101 ejecuciones con código 0, 26 de salida distinta de 0 y tres auxiliares sin crédito. El original en ejecución se excluyó. La copia no sustituye al original de ext4 en las puertas. No contiene archivos de modelos ni resultados de evaluación sellada. Ningún veredicto se modifica.

- WSL, `"$PY" -B "$DWM_EXP/F0/test_respaldo_pruebas_14.py"` y `"$PY" -B "$DWM_EXP/F0/respaldo_pruebas_14.py" --publish`. Siete pruebas en 0,004 s y comparación exacta de 130 archivos de ext4. Diario con huellas en `perfil_respaldo14_ce80f5f3bea6a92e.json`.
- Windows, desde W, `python -B -E -s -X utf8 research/delay_world_model/experiments/F0/respaldo_pruebas_14.py --verify e2743ee9996bc6a5f35ad0935b506530df74719b7eab355597852b349e810702` y `python -B -E -s -X utf8 research/delay_world_model/experiments/F0/test_respaldo_pruebas_14.py` con Python 3.14. Coincidieron los 130 registros con sus huellas sin montar Ubuntu. Siete pruebas en 0,006 s.
- Aprobado como control de continuidad, de 12:29:19 a 12:31:04 UTC, 105 s de pared. No desbloquea por sí solo T-F0-12.

### 2026-12-14 12:36 UTC · T-F1-07 · Verificación adicional de las cifras publicadas

Se verificará la aritmética de las sondas a partir de `probes.by_game.npz` y `probes.json` firmados en el cierre provisional, sin modificar F1. La comprobación usará todos los campos, las dos perspectivas por partida juntas y las 10.000 réplicas con semilla 0 ya especificadas. Se comprobarán los valores centrales, intervalos y denominadores válidos e indefinidos de las 2.160 filas, las diferencias con sus controles, las 360 medias y los 1.080 contrastes. Se tolera solo la diferencia de redondeo entre órdenes de acumulación flotante de esta réplica, con tolerancias absoluta 2 × 10⁻¹¹ y relativa 2 × 10⁻¹⁰. Recuentos, panel, controles y cobertura exactos. La nueva verificación no modifica las pruebas de 07.

Se explicarán los porcentajes de la tabla de 99,8 % del informe contando errores por semilla y partidas afectadas. Como análisis descriptivo posterior a conocer la tabla, se distinguirán partidas con más, menos e igual número de aciertos en la sonda MLP de animación propia H y Z para los contrastes medios de inversa frente a sin inversa y frente a permutación. Se recalculará cada media dejando fuera una partida cada vez. Se conservarán todas las semillas y comparaciones. Se limitará la lectura a los derivados ya publicados, sin entrenar, seleccionar ni consultar datos nuevos. Se distinguirá la repetibilidad aritmética de la validez fuera de muestra.

En la inspección previa, la comparación de la ruta absoluta con el alias de WSL `~/melee-farm/w` devolvió código 1. Se comprobó el destino real del alias, la identidad de la carpeta de W, la ausencia de enlaces en cada fichero y su huella. Una consulta de `manifest.sha256` tampoco encontró el fichero con ese nombre. Se usa el SHA completo del propio `manifest.json`, comprobado desde Windows. Estos son diagnósticos de localización, sin cambios en datos ni resultados.

### 2026-12-14 12:42 UTC · T-F1-07 · Verificación de las sondas completada

**Aprobada como comprobación aritmética.** De 12:32:26 a 12:42:04 UTC, 578 s de pared, solapados con la espera de admisión de F0. Se escribió `experiments/F1-auditoria/{comprobar_sondas.py,test_comprobar_sondas.py,INFORME.md,comprobacion_e40a4ca9575072bd.json}`, fuera del cierre de F1.

- `nice -n 19 "$PY" -B "$DWM_EXP/F1-auditoria/test_comprobar_sondas.py"` y `nice -n 19 "$PY" -B "$DWM_EXP/F1-auditoria/comprobar_sondas.py" --guardar` en CPU. Seis pruebas pasaron en 0,263 s. El control de los 17.280 arrays del NPZ tardó 6,890 s, sin acceso a replays, pesos ni nuevos paneles. Reconstruyó los 24.480 intervalos completos de las 2.160 filas, las 1.800 brechas frente al control aleatorio, las 360 medias y los 1.080 contrastes. Cero identificadores de partida compartidos entre 512 de ajuste y 128 de validación.
- El consejo de revisión de F1 confirmó el alcance de la interpretación. La animación se codifica en la propia entrada y se mide si la representación la conserva. El acierto es por observación, no balanceado entre animaciones. Las bandas mantienen fijas las semillas, los pesos, las sondas, el control y las anclas. En H la inversa acertó cuatro observaciones menos sobre las mismas 12.288 lecturas que la variante sin ella y empataron en número de aciertos en 119 de las 128 partidas. En Z fueron 21 aciertos menos. Al omitir de una en una las partidas, la diferencia en Z se mantuvo entre −0,189 y −0,156 pp. Sin decisión de receta o modelo.
- El informe pasó su contraste de 10 enlaces, 18 filas y 4 comparaciones. Se verificó `manifest.json.sha256`. Se repitió `cd "$DWM" && $PY -m dwm.registry.report check --exp F1 --require variants,hashes,probes,perm_obs,gym:replays --pending gym:simtraj,gym:bank --no-held`. Código 0 en 46 s, 18 variantes, 98 mediciones y ninguna apertura reservada. Se mantuvieron las huellas de `manifest.json` y `REPORT.md`. Comandos, tiempos y huellas en `replica_sondas_14_15bfb057d058665d.json` y `replica_cierre_14_19ce3e0560e3e3d7.json`. El nuevo informe tiene SHA-256 `2157b39959e9de04084804a34aa91ffdc84838dd553b7a3aeb335426eca3d663`.

### 2026-12-14 13:04 UTC · Cierre por indicación del usuario

El 14 de diciembre a las 12:59:34 UTC el usuario pidió detener el trabajo, finalizar únicamente lo ya activo, preparar informes con subagentes y publicar en la rama principal del repositorio de investigación. Queda en suspenso la instrucción anterior de continuar los experimentos autónomamente. Solo una nueva orden podrá reanudarlos.

**T-F0-12 pendiente.** La única actividad propia al corte era la espera térmica de `test-F0-12-WSL1-gpu6.prqEn1GY`, iniciada a las 12:25:46 UTC. No había empezado pytest. Se verificaron PID, usuario, grupo, padres, argumentos de la espera, directorio, tubería de salida, último marcador y destino concreto de tee. Mediante `pidfd_send_signal` se interrumpió exclusivamente esa espera a las 13:01:20 UTC, tras 2.020 s del reloj monotónico del proceso. Salida 130 de la espera y 0 del cierre. Se restauró la petición de vigilia de la sesión. No se interrumpió ninguna partida ni entrenamiento y no se consumió ningún intento de la campaña. Diario `perfil_cierre_usuario14_650831ef73f4c255.json` con ambos comandos y las huellas de las salidas.

El inventario de procesos propios y `supervisor.state_of` a las 13:03:10 UTC devolvieron cero trabajadores, ambas campañas WSL1 en `new` con cero intentos y la campaña remota original en `interrupted` con tres registros. Revisión `58d7ffc9c270e44dfdad2b904a5d8a80c9522083c364c5a5b5ebe464842bc6d6`. `"$PY" -B "$DWM_EXP/F0/respaldo_pruebas_14.py" --publish` cotejó en W 133 originales de ext4 con 47 diarios. Se conservan 103 salidas de código cero, 27 distintas de cero y tres sin crédito. SHA-256 completo de `experiments/F0/respaldo_pruebas_b98c9241b5b61d84.json` igual a `b98c9241b5b61d84fb143ec5b4548e6967cb3417b947696d708ef2898685fc94`.

Las lecturas de RunPod a las 13:04:10 y 13:04:20 UTC confirmaron cero pods y cero volúmenes de red en la cuenta. Las seis reservas propias están retiradas con los discos vinculados. Saldo a las 12:57:02 UTC de 0,4102735648 USD. Cargos identificados por recurso de 7,52187477 USD. La [conciliación](../delay_world_model/experiments/F0/CONCILIACION_a936ef0b0cdbd96c.json) distingue la provisión de gasto y los cargos publicados.

**Entrega en Git.** Se conserva la rama `main` de `Kripta-Studios/melee-world-model-research`. Se autoriza la publicación en ese único proyecto. La copia base de la granja se cotejó con `m_base_tree.json`. En un índice temporal independiente de los dos repositorios se ejecutaron `git diff --binary --full-index`, `git apply --cached --check`, aplicación, cotejo byte a byte de cada blob y reversión. Las 33 adiciones y 8 modificaciones reconstruyen todos los archivos modificados del árbol MD. El [parche](../../deliverables/dwm_r3/0001-dwm-r3.patch) tiene SHA-256 `af8bbbfb5f515d9016524291239aa1946b377169898ca9e4f2832b9da7597971`. No se hizo commit ni push en M. El barrido anterior, los datos, los pesos y las credenciales se excluyen del envío. Los informes de resultados y traspaso son complementarios a los registros de tareas. No se anotan aprobaciones adicionales.
