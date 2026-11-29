# melee-world-model-research

Investigación: ¿aporta valor medible un modelo del mundo aprendido (JEPA / LeJEPA / LeWorldModel) a un agente de
Super Smash Bros. Melee frente a imitación, RL sin dinámica explícita y búsqueda con el simulador existente?

## Guía de los experimentos publicados

[Informe de cierre del 29 de noviembre de 2026](research/fox_contact/CIERRE_2026-11-29.md). Recoge los resultados de Fox frente a CPU 9 y Faynt, las pruebas de autojuego y modelo del mundo, y los comandos para verificar las repeticiones y los pesos publicados.

| Pregunta | Dónde se explica y cómo comprobarla |
|---|---|
| ¿Puede el Fox propio ganar un stock decisivo? | [Partidas de los modelos aprendidos y victorias del controlador táctico](research/fox_contact/README.md). El [análisis del último stock](research/fox_contact/game/CLOSEOUTS.md) muestra cómo se midieron la recuperación de cornisa y las oportunidades de remate. |
| ¿Por qué pierde el primer intercambio nuestro Fox? ¿Ayuda planificar varios mandos? | [Diagnóstico de las repeticiones, dos modelos entrenados desde cero y selección de secuencias con E1](research/fox_chunks/CAMPANA.md). |
| ¿Cómo juega nuestro Fox entrenado desde cero? | [Datos, pesos, pruebas de juego y comparación con Mateo](research/own_fox/README.md). Los resultados de este agente propio se publican por checkpoint. |
| ¿Qué implementó Kripta-Studios sobre Faynt y cuándo cambia el mando? | [Diseño del selector](research/fox_neutral2/README.md), [ablación frente a elegir siempre el mando más probable](research/fox_neutral2/greedy_ablation/) y [paridad con el agente instalable](deliverables/neutral2_upstream/EQUIVALENCE.md). |
| ¿Cómo se calculó el primer puesto local y cuánto depende de las partidas repetidas? | [Informe con comandos de reproducción](research/fox_neutral2/rating_plan/RESULT.md), [registro de las 32 asignaciones](research/fox_neutral2/faynt32_dolphin/README.md) y [37 replays completos y su verificador](research/fox_neutral2/replays/README.md). |
| ¿Qué pasó al entrenar modelos propios en E1? | [Comparación local de encoders congelados](evidence/E1/local_bc_representation_20261129/RESULT.md), [ajuste completo con tres semillas](evidence/E1/mac_w1l_finetune_multiseed_20261129/RESULT.md) y [tablas para reproducir medias e intervalos desde un clon](evidence/E1/public_per_game_20261129/README.md). |
| ¿Qué aportó condicionar W1-L con los mandos? ¿Cuánto costó? | [Dos entrenamientos emparejados, panel de validación y facturación](deliverables/runpod_w1_pair/README.md), [curvas y selección de checkpoint](deliverables/runpod_w1_pair/TRACEABILITY.md) y [descarga de los 16 checkpoints propios](https://github.com/Kripta-Studios/melee-world-model-research/releases/tag/e1-owned-checkpoints-20261129). |
| ¿Qué se midió de la búsqueda E2? | [Prueba de ramificación en el Mac mini](research/e2_branch_cost/README.md). Incluye protocolo, latencias y comprobación de que restaurar el mismo estado reproduce la trayectoria. El efecto en partidas sigue pendiente. |

**Resultado del 29 de noviembre de 2026.** En la clasificación local de Kripta-Studios, `neutral2` ocupa el **puesto 1 de 71** con **3.428 Elo**, frente a **3.252** de Faynt tras reajustar juntos los participantes. El cálculo reproduce los 70 Elo originales del tablero público, incorpora 36 partidas elegibles de Dolphin y mantiene fija la referencia de CPU 9. El tablero oficial sigue encabezado por Faynt. [Resultados y sensibilidades](research/fox_neutral2/rating_plan/RESULT.md) · [Protocolo previo](research/fox_neutral2/rating_plan/evaluation_prereg.json) · [Tablero público](https://melee.m19182.dev/bench)

En la réplica contra Faynt, `neutral2` ganó **24 de 29** partidas completas. Tres de las 32 asignadas quedaron incompletas al agotarse el tiempo de ejecución y el bloque incumplió su criterio confirmatorio de completitud. Con la semilla de política por defecto se observaron **15 trayectorias distintas**. Contar cada una una sola vez da 12 victorias y 3 derrotas y conserva el primer puesto puntual. El intervalo del 95 % de la diferencia con Faynt cruza cero bajo ese análisis. [Partidas y replays](research/fox_neutral2/replays/) · [Bloque de 32 asignaciones](research/fox_neutral2/faynt32_dolphin/)

**Candidato actual, neutral2.** Kripta-Studios implementó el selector de acciones. El candidato reutiliza los pesos congelados de Faynt-10M-Arena, la política entrenada por Frisson Labs mediante imitación de replays, destilación y aprendizaje por refuerzo. Los resultados de partidas corresponden a esa combinación. E1, la investigación propia sobre predicción del estado, se evalúa por separado. [Ficha del modelo base](https://huggingface.co/frisson-labs/Faynt-10M-Arena) · [Selector y prueba de equivalencia](deliverables/neutral2_upstream/EQUIVALENCE.md)

En la confirmación en simulación contra Faynt-10M-Arena obtuvo 141 victorias, 50 derrotas y un empate en 192 partidas. Las 96 semillas se jugaron desde ambos asientos. La puntuación fue 73,70 %, con cota inferior unilateral del 95 % de 68,36 % y margen medio de +0,80 stocks. De las 92 partidas que acabaron por tiempo, ganó 65 y empató una. El mando propuesto cambia en neutral cuando el modelo asigna mucha más probabilidad a su alternativa preferida. En el piloto inicial de Dolphin ganó 3 de 4 frente al mismo rival. Ganó ambas partidas de Battlefield por KO y repartió las dos de Final Destination por tiempo. Una partida por combinación de escenario y puerto deja abierta la magnitud de la ventaja. El rating oficial sigue pendiente. [Bloque en Dolphin](research/fox_neutral2/dolphin4/) · [Confirmación](research/fox_neutral2/confirm192/summary.json) · [Implementación y réplica](research/fox_neutral2/README.md) · [Paridad del adaptador](research/fox_neutral2/DOLPHIN_ADAPTER.md)

En Dolphin, contra Phillip GM, ganó los cuatro cruces y acabó con 14 stocks a favor y ninguno en contra. Una ablación aparte en simulación comparó dos reglas usando el mismo Faynt congelado: el selector contextual ganó 11 de 16, mientras que escoger siempre la acción más probable perdió las 16. [Replays y verificador](research/fox_neutral2/replays/) · [Ablación del selector](research/fox_neutral2/greedy_ablation/)

**E1, representaciones propias.** En 24 partidas de validación, el control entrenado de extremo a extremo predijo mejor los mandos en pérdida logarítmica que las cabezas entrenadas sobre W0-S o W1-L congelados. W0-S mejoró aproximadamente 1,5 puntos porcentuales la exactitud del stick principal. El test independiente sigue sellado. [Comparación y coste](evidence/E1/local_bc_representation_20261129/RESULT.md)

**Candidatos anteriores.** La variante de Faynt que corrige el stick cuando Fox se aleja del escenario (`risk1`) ganó 28/48 y 27/48 en exploración. En 192 partidas nuevas, con orden de políticas alternado, ganó **78/192 (40,6 %)** y perdió 0,47 stocks por partida de media. En Dolphin ganó 1/4. El selector aprendido de recuperación quedó 24–24 en simulación. Ninguna candidatura acreditó superioridad ni obtuvo rating oficial. [Confirmación de 192 partidas](research/fox_bench/mac_risk1_confirm192/score.json) · [Prueba en Dolphin](research/fox_bench/DOLPHIN.md) · [Selector aprendido](research/fox_recovery/README.md)

El Mac mini M6 ya funciona como segunda granja de evaluación. Con el backend CPU completó la primera cohorte de 48 partidas a 1.534 frames/s agregados. Los logits de CPU y MPS se contrastaron con CUDA sobre las mismas entradas. [Backend Mac](research/mac_fox_farm/FAYNT_BACKEND.md) · [Medición de 48 partidas](research/fox_bench/mac_risk1/README.md)

**Resultados locales anteriores.** Fox reprodujo 64/64 victorias contra gm. En Yoshi a un frame de demora, devolver a Faynt su último mando elevó las victorias de 0/48 a 4/48 y el margen medio en 1,71 stocks. Los dos checkpoints W1-L superaron la sonda de colapso sobre 4.096 anclas comunes de validación. [Fox contra gm](research/fox_gm/README.md) · [Yoshi bajo demora](research/yoshi_delay/README.md) · [Sonda W1-L](research/w1_representation/README.md)

En el piloto de Yoshi, adelantar la posición del rival mediante el predictor lineal redujo el error de coordenadas. Su efecto sobre el margen fue +0,021 y −0,063 stocks en los dos bloques de 48 partidas. En otro ensayo offline, incluso usar la posición futura real del rival cambió el mando muestreado de Faynt en solo 53 de 9.181 anclas Fox–Fox. [Piloto de Yoshi](research/yoshi_present/RESULT.md) · [Sensibilidad de Faynt](research/faynt_xy_sensitivity/SUMMARY.md)

La campaña E1 de 125 ejecuciones quedó detenida con una proyección prudente de 77,535 h bajo el contrato de entonces. La evaluación actual de juego usa una clasificación local basada en el tablero público; la evidencia anterior conserva su protocolo y su alcance. [Auditoría de cobertura](research/coverage_precision_audit/REPORT.md)

**Para continuar el trabajo: lee [`HECHO.md`](HECHO.md) y después [`PENDIENTE.md`](PENDIENTE.md).**

Resultados recientes: [calibración 6/6 local y remota](evidence/E1/calibration/RUNPOD_4090_CAL_SUMMARY.md) ·
[comparación exploratoria de checkpoints](evidence/E1/reduced_predictability/cal_checkpoint_exploratory/README.md) ·
[riesgo–cobertura](evidence/E1/predictability_reliability/RELIABILITY.md) ·
[proyección y stop](evidence/E1/reduced_predictability/VALIDATION_COST_PROJECTION.md).

Empieza por `deliverables/FINAL_RECOMMENDATION.md`; la decisión razonada está en `decision/DECISION.md` y sus correcciones en `deliverables/CRITICAL_REVIEW.md` §7.

| Ruta | Contenido |
|---|---|
| `handoff/melee_swarm/` | Paquete de encargo original (prompt maestro, dossier, catálogo de fuentes, protocolo). |
| `swarm/` | Brief común y organización del swarm de agentes. |
| `deliverables/` | Los ocho entregables consolidados (auditoría, mapa, baselines, diseño, plan, crítica, recomendación, evidencia). |
| `decision/` | Brainstorming (defensor, escéptico, pragmático) y decisión. |
| `evidence/A1…A8/` | Informes y evidencias por rol. |
| `ops/` | Inventario de clones/revisiones y script que construye `EVIDENCE.jsonl`. |
| `pilot/` | Código de la etapa E0: tubería de datos (`e0/`), latencia y envoltorio de plazo (`e0_timing/`), banco de A7 (`a7_bench/`). |

Las fuentes externas se clonan en `sources/` (no versionado); sus revisiones están en `ops/clone_inventory.txt`.
