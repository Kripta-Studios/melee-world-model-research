La primera tarea es T-01: comprobar en medio día si la granja de melee-llm puede correr en la máquina actual (WSL2 con CUDA); no depende de ninguna decisión y condiciona todo lo que se juega.

# 11 · Backlog ordenado

Convenciones. Coste: h-p = horas de persona; «máquina» = tiempo de pared; todas las cifras son EST tomadas del documento citado, ninguna medida en la máquina del usuario. «Decisión» remite a [12_DECISIONES_DEL_USUARIO.md](12_DECISIONES_DEL_USUARIO.md); «—» significa que la tarea puede empezar con los valores por defecto. Ninguna tarea toca la reserva independiente ni los splits de test. Las rutas bajo `train/farm/` y `melee_llm/` son de melee-llm, que no tiene LICENSE: los cambios se mantienen en local y no se publican como diff ([09](09_RIESGOS_LICENCIAS_Y_PUBLICACION.md) §1).

## Orden y dependencias

```
T-01 ─┬─ T-04 ── T-05 (A0) ─┬─ T-08 ── T-09 (A1) ── T-14 (fase 1) ── T-15 ── T-16 ── T-17 (E3)
T-02 ─┘                     └─ T-18 (fase 4, alumno con cola)
T-03          T-06 (sellado de A0/A1, antes de T-05)
T-07, T-10, T-11, T-12 (CPU, en paralelo desde el primer día) ── T-13 ── T-14
```

## Bloque 0 · Arranque (sin ISO, sin GPU alquilada)

| ID | Tarea | Depende de | Ficheros | Criterio de hecho | Coste | Decisión |
|---|---|---|---|---|---|---|
| T-01 | Comprobar la plataforma: WSL2 con CUDA en el portátil; que `train/farm` importa (`fcntl`, `.cuda()`), que melee-brute compila y que `uv` resuelve el entorno. Sin ISO todavía | — | Ninguno del repositorio; nota nueva en `ruta_sota/anexos/` | Un informe con versión de SO, driver, CUDA y toolchain, y un sí o un no para «la granja arranca hasta el punto en que pide la ISO». Requisitos en [04](04_ARNES_DE_JUEGO_Y_DEMORA.md) §4 | 0,5 días h-p | — (D-02 por defecto) |
| T-02 | Escribir el lockfile `ops/route_lock.json`: melee-llm en `ef8ff4ac` o posterior, SHA del checkout `MELEE_SIM`, un SHA de melee-brute, SHA de Hugging Face de cada modelo con el sha256 de cada peso y de cada `.py` remoto, versiones de SO y CUDA. Corregir en el mismo cambio la nota de `ops/clone_inventory.txt` (`7e179081` frente a `f274f930`) | — | `ops/route_lock.json` (nuevo); nota de discrepancia junto al inventario | Todos los campos rellenos salvo md5 de la ISO y sha256 de pesos no descargados, marcados PENDIENTE. Esquema en [09](09_RIESGOS_LICENCIAS_Y_PUBLICACION.md) §5.1 | 2 h-p | — |
| T-03 | Cierre del contrato reducido como NO EJECUTADO y conciliación del registro de cómputo (5,1454 h registradas frente a unas 5,527 h con el pod y la evaluación exploratoria) | — | Ficheros nuevos que lista [06](06_ENMIENDAS_Y_CONTRATO_FASE1_BORRADOR.md) §5 | Borrador A firmado y registro conciliado | 2 h-p | D-07 |

## Bloque 1 · A0 y A1 (medir antes de entrenar)

| ID | Tarea | Depende de | Ficheros | Criterio de hecho | Coste | Decisión |
|---|---|---|---|---|---|---|
| T-04 | Montaje: ISO (md5 al lockfile), pesos de Faynt Arena y Expert y de Phillip, entorno de la granja | T-01, T-02 | Solo entorno local; completar `ops/route_lock.json` | Cordura del arnés con referencias reales: Faynt Arena Fox contra `gm` sin demora (E29: 64/64 según el autor) y Faynt Arena Yoshi contra `fox_d18_vs_yoshi_v3` (11/48 → 0/48 → 0/48). Comandos en [04](04_ARNES_DE_JUEGO_Y_DEMORA.md) §5 | 1 día h-p; unos 30 min de GPU | D-02, D-03 |
| T-05 | A0: Faynt-10M-Arena Fox, tal cual y con `own=1`, a D ∈ {0, 1, 2, 4, 6, 12, 18}, contra `fox_d18_ditto_v4`, `plat` y Faynt-10M-Expert; 48 por celda, 2.016 partidas, pares con cambio de puerto | T-04, T-06 | Una fila por partida con el esquema de [04](04_ARNES_DE_JUEGO_Y_DEMORA.md) §8 | Tabla de 42 celdas publicada con sus intervalos y aplicación del criterio sellado (`own=1` a D = 4 ≥ 24/48 contra `plat` → cribado a 200 por celda). [05](05_PREREGISTRO_E3_BORRADOR.md) §3.1 | 0,9–5,9 h de máquina ([07](07_EVALUADOR_Y_PRESUPUESTO.md) §5.1) | D-04 |
| T-06 | Sellar el preregistro de A0 y A1 antes de jugar: celdas, métrica, criterio de paso y de cierre, semillas. Reconciliar el número de partidas de A1 (1.584 en 05 frente a 1.152 presupuestadas en 07) y reescalar su coste | — | Los que indica [05](05_PREREGISTRO_E3_BORRADOR.md) §13 | Sello con hash anterior a la primera partida de A0; 05 y 07 con la misma cifra | 3 h-p | D-06, D-09 |
| T-07 | Script de análisis (bootstrap jerárquico por pares de puerto) probado con datos sintéticos | — | Nuevo, junto a `ruta_sota/anexos/R5_power_a0a1.*` | Reproduce sobre datos sintéticos las tasas de error de [05](05_PREREGISTRO_E3_BORRADOR.md) §12 | 4 h-p | — |
| T-08 | Arnés de A1 en la granja: anillo de estados por carril con `copy_matches_from`, lote sombra, `FayntPresentBrain` con los brazos E-real, persist e imitación; exponer la semilla | T-04 | `train/farm/run.py`, `train/farm/present.py` (nuevo), `melee_llm/sim/runner.py` (secundario). Diseño en [04](04_ARNES_DE_JUEGO_Y_DEMORA.md) §6, §7 | Prueba E-real: estado sombra igual byte a byte a `frame.obs` y el brazo reproduce d dentro del ruido, con un solo trabajador. Pruebas de aceptación de [03](03_PREDICTOR_DEL_PRESENTE.md) §7 | 3–5 días h-p | D-05 |
| T-09 | A1: brazos b-exacto-persist y b-exacto-imitación (`fox_d18_imitation_v3`) frente a `own=1` a D ∈ {4, 6, 12}; leer antes el código remoto de Faynt para cerrar la cuestión de las K cachés | T-05, T-08 | Filas por partida, mismo esquema | Aplicación del criterio sellado en T-06: paso, cierre o ampliación a 200 por celda | 3,1–7,4 h de máquina para 1.152 partidas, sin contar la bifurcación del simulador; reescalar a 1.584 ([07](07_EVALUADOR_Y_PRESUPUESTO.md) §5.1) | D-06 |

## Bloque 2 · Fase cero en CPU (en paralelo desde el primer día)

| ID | Tarea | Depende de | Ficheros | Criterio de hecho | Coste | Decisión |
|---|---|---|---|---|---|---|
| T-10 | Cabezas q-seq y q-act y configuración `q_route`; pruebas T1–T13 | — | Los de `pilot/e1` listados con símbolo y líneas en [02](02_MODELO_DEL_RIVAL_Q.md) §10 | T1–T13 de [02](02_MODELO_DEL_RIVAL_Q.md) §11 en verde en CPU; el assert de `pilot/e0/models/common.py` intacto | 2–4 días h-p | D-12 |
| T-11 | Evaluador focal y reanudable: plan sellado, anclas por hash hasta h = 19, unidades atómicas, agregación aparte; partición V_a (163 partidas) y V_b (170); ECE, riesgo y cobertura; `present_q` en el predictor directo | — | `pilot/e1/focal_*.py` (nuevos) y `pilot/e1/evaluate.py`. Diseño en [07](07_EVALUADOR_Y_PRESUPUESTO.md) §3 | Reanuda tras una interrupción sin recalcular unidades terminadas y reproduce sobre val las cifras de la evaluación exploratoria | 8–16 h-p | D-13 |
| T-12 | Adaptador `GameState` ↔ caché propia y prueba de paridad; persistencia balística de ítems (I1) | — | Nuevo en `pilot/e1`. [03](03_PREDICTOR_DEL_PRESENTE.md) §4.3 | Paridad campo a campo sobre replays de train y val | 6–10 h-p | — |
| T-13 | Perfil de 2.000 pasos de `q_route` y del predictor directo | T-10, D-08 firmada | Registro de cómputo de la fase 1 | Tiempo por 2.000 pasos medido. Umbrales EST de [06](06_ENMIENDAS_Y_CONTRATO_FASE1_BORRADOR.md) §4.7: más de unos 293 s obliga a recortar la curva de datos; más de unos 368 s impide arrancar | Unos 0,15 h en la 4090 (unos 0,31 USD) o 1–2 h en local | D-08, D-11 |

## Bloque 3 · Fase 1 offline (solo si A1 muestra efecto, o antes si D-01 = b)

| ID | Tarea | Depende de | Ficheros | Criterio de hecho | Coste | Decisión |
|---|---|---|---|---|---|---|
| T-14 | Sellar el contrato de la fase 1 y ejecutar: q ×5 y predictor directo ×5 a 50 M de muestras, curva de q al 10 y 30 %, evaluación focal | T-09 (si D-01 = a o c), T-10, T-11, T-13 | Los que indica [06](06_ENMIENDAS_Y_CONTRATO_FASE1_BORRADOR.md) §4.4 y §5 | Puerta G1-q enmendada evaluada en V_b; paradas de 22 h de proyección y 25 h de tope respetadas | 6,7 h y 6,0 USD puntual; 14,3 h y 12,7 USD prudente, más el sobrecoste de las cabezas nuevas ([07](07_EVALUADOR_Y_PRESUPUESTO.md) §5.2) | D-01, D-08, D-11, D-12, D-13 |
| T-15 | Prueba offline de acuerdo de Faynt (acción con presente predicho frente a presente real) y latencia de Faynt más predictor | T-12, T-14, pesos de Faynt | Nuevo en `pilot/e1`. [03](03_PREDICTOR_DEL_PRESENTE.md) §7, §8 | Acuerdo y p99 medidos, incluida la pérdida por ítems | 1–2 h de CPU y 8–14 h-p | D-03, D-10 |

## Bloque 4 · E3, fase 4 y publicación

| ID | Tarea | Depende de | Ficheros | Criterio de hecho | Coste | Decisión |
|---|---|---|---|---|---|---|
| T-16 | Sellar el preregistro de E3 con las piezas congeladas (5 semillas de predictor y q) | T-14, T-15 | [05](05_PREREGISTRO_E3_BORRADOR.md) §13 | Sello anterior a la primera partida del cribado | 3 h-p | D-04, D-09, D-10 |
| T-17 | E3: cribado de 3.264 partidas (12.688 si A0 obliga a 200 por celda) y confirmación de 1.200 por brazo (12.480 partidas) | T-16 | Filas por partida | Criterios de [05](05_PREREGISTRO_E3_BORRADOR.md) §11 aplicados | Cribado 1,6–25,5 h; confirmación 6,3–112 h, hasta 331 h en el escenario prudente; es lo más caro de la ruta ([07](07_EVALUADOR_Y_PRESUPUESTO.md) §5.3) | D-04 |
| T-18 | Fase 4: comprobaciones previas M0–M15, alumno con cola de mandos por DIDA (3 iteraciones × 3 demoras) y RL con correa KL acreditando desde el frame en que el mando aterriza | T-05; el alumno con presente predicho, solo tras T-09 y T-14 | [08](08_AJUSTE_DE_POLITICA_Y_RL.md) §2.3, §3.4, §7 | Comprobaciones previas superadas antes de fijar presupuesto | DIDA 12–27 h de máquina; RL unas 23 h a 6.337 frames/s ([08](08_AJUSTE_DE_POLITICA_Y_RL.md) §9) | D-15, D-16 |
| T-19 | Higiene de publicación: guarda que impida a Faynt y derivados jugar por netplay, anonimizador de `.slp`, revisión del código remoto que carga `trust_remote_code` | T-02 | [09](09_RIESGOS_LICENCIAS_Y_PUBLICACION.md) §8 | Guarda con prueba; ningún identificador personal en lo publicable | 6 h-p | D-17 |
| T-20 | Vigilancia semanal: E33 de melee-llm, HAL O65, slippi-ai y la API del tablero | — | Nota fechada con SHAs, como `anexos/R1_panorama_shas_2026-11-22.txt` | Nota semanal | 15 min por semana | — |

## Qué no se pudo verificar

- Ningún coste está medido en la máquina del usuario: las tasas de la granja y del simulador son las documentadas por los autores.
- Los comandos de [04](04_ARNES_DE_JUEGO_Y_DEMORA.md) §5 se infirieron del código y no se han ejecutado.
- Que `copy_matches_from` funcione entre lotes creados por separado (base de T-08).
- Las horas de persona son estimaciones de cada rol, sin base histórica del proyecto.

## Qué cambiaría esta conclusión

- Si T-01 falla y no hay Linux con GPU, el orden pasa a ser bloque 0 → bloque 2 → bloque 3, y los bloques 1 y 4 quedan bloqueados.
- Si A0 da `own=1` cercano a cero desde D = 4, T-09 y T-17 se quedan en 48 por celda y el coste de E3 baja al extremo inferior.
- Si A1 no muestra efecto con el criterio sellado, T-14 a T-17 no se ejecutan y la línea continúa solo por T-18 (alumno con cola) o se cierra.
