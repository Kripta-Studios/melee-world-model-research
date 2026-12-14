# Estado y reanudación técnica de Melee

**Investigación detenida por indicación del usuario el 14 de diciembre de 2026 a las 12:59:34 UTC.** El último proceso propio terminó a las 13:01:20 UTC. La sesión queda cerrada hasta que el usuario pida continuar. Este documento describe cómo retomar el trabajo cuando corresponda.

[Resultados científicos](RESULTADOS_INVESTIGACION.md) · [Registro de ejecución](IMPLEMENTACION_LOG.md) · [Contratos de R3](00_INDICE.md) · [Roadmap](10_ROADMAP_AGENTE.md)

## 1. Estado de las 67 tareas

Hay **25 tareas distintas aprobadas, una parcial y 41 pendientes**. Para reproducir la cuenta se toma la última entrada de cada identificador en [task_log.jsonl](../delay_world_model/registry/task_log.jsonl) y se compara con [tasks.json](../delay_world_model/registry/tasks.json). Así, las repeticiones de T-F0-08 y del vigilante T-F0-15b no inflan el total. La bitácora recoge el avance parcial de T-F0-12, que todavía carece de una entrada `DONE`.

| Fase | Total | Aprobadas | Parciales | Pendientes | Situación |
|---|---:|---:|---:|---:|---|
| F0 | 20 | 17 | 1 | 2 | Falta cerrar T-F0-12 para avanzar a T-F0-16 y T-F0-17. |
| F1 | 7 | 7 | 0 | 0 | Cierre provisional. La selección corresponde a F2. |
| F2 | 11 | 0 | 0 | 11 | Pendientes las dinámicas, los bancos, los cruces y la selección. |
| F3 | 5 | 0 | 0 | 5 | Pendientes las comparaciones de mecanismos y rivales. |
| F4 | 10 | 1 | 0 | 9 | Comprobada la interfaz del alumno. Faltan entrenamientos y evaluaciones. |
| F5 | 7 | 0 | 0 | 7 | Faltan las comparaciones externas y entre entornos. |
| F6 | 7 | 0 | 0 | 7 | Pendientes las confirmaciones y el cierre. |
| **Total** | **67** | **25** | **1** | **41** | Incluye tareas condicionales. |

| Fase | Identificadores aprobados |
|---|---|
| F0 (17) | `T-F0-01`–`T-F0-11`, `T-F0-13`, `T-F0-14`, `T-F0-15`, `T-F0-15b`, `T-F0-18`, `T-F0-19` |
| F1 (7) | `T-F1-01`–`T-F1-07` |
| F4 (1) | `T-F4-01` |

T-F0-07 y T-F4-01 pasaron por `IMPLEMENTED` antes de recibir `DONE`. T-F0-04 superó un bloqueo previo. Ninguna de estas tres tareas queda como pendiente.

## 2. Qué está implementado

**F0.** Se prepararon el árbol aislado, las especificaciones de demora, las trazas de referencia, el supervisor, los precintos, la estadística, los registros de semillas y rivales, la cinta de aleatoriedad y la instrumentación. Se verificaron los controles del arnés de evaluación, los oráculos, la simulación en sombra, la telemetría y la regresión histórica. También se establecieron el vigilante de Push-T, la copia de W1-L y el cotejo del repositorio de Mateo. El [parche de la granja](../../deliverables/dwm_r3/README.md) guarda las 41 diferencias respecto a la copia anterior a R3.

**F1.** Se construyeron las ventanas con controles de acceso, se entrenaron los encoders y se verificaron las sondas y el gimnasio sobre replays. El [cierre provisional](../delay_world_model/experiments/F1/REPORT.md) mantiene pendientes las evaluaciones `gym:simtraj` y `gym:bank` para T-F2-06. Las tres familias de tres semillas permanecen disponibles y ninguna ha sido seleccionada.

**F4.** T-F4-01 verificó la interfaz, el desplazamiento temporal y la lectura de las entradas de Faynt. Las demás tareas de políticas siguen sujetas a las dependencias del roadmap. Tampoco hay tareas aprobadas de F2, F3, F5 o F6.

## 3. Punto de interrupción de T-F0-12

Todas las dependencias T-F0-05 a T-F0-11 están aprobadas. La tarea exige cerrar una medición completa de rendimiento, uso de memoria y tiempo por configuración. El [cambio de plataforma](../delay_world_model/experiments/F0-profile/AMENDMENTS.md) separa las campañas de la RTX 4090 remota de las mediciones de la RTX 5070 Ti Laptop del equipo local.

| Campaña | Estado al cierre | Consecuencia |
|---|---|---|
| `F0-smoke` | [Ocho partidas completas](../delay_world_model/experiments/F0-smoke/REPORT.md) en la 4090 | Solo describen ese dispositivo. |
| `F0-profile` | Interrumpida tras dos bloques completos y un [envío de Es sin recibo](../delay_world_model/experiments/F0/lost_es.json) | Se conserva el fallo. No volver a despachar la campaña original. |
| `F0-smoke-WSL1` | `new`, cero intentos | Pendientes ocho partidas técnicas. |
| `F0-profile-WSL1` | `new`, cero intentos | Pendientes siete bloques de 48. Es dispone de una sola oportunidad local. |

La revisión conjunta de DWM y MD es `58d7ffc9c270e44dfdad2b904a5d8a80c9522083c364c5a5b5ebe464842bc6d6`. En ella pasaron [G-SUPERVISOR y G-ESTADISTICA](../delay_world_model/experiments/F0/perfil_cpu_wsl1_aba2020df44ded74.json) con 39 y 18 pruebas, además de [G-SOMBRA](../delay_world_model/experiments/F0/perfil_sombra_wsl1_e346151213416d5e.json) con 37. G-VIGIA se repetirá al cerrar las puertas para que conste la última lectura que corresponda. G-HIST-FARM se consumió una vez en T-F0-14 y queda cerrado.

La [última espera térmica](../delay_world_model/experiments/F0/perfil_cierre_usuario14_650831ef73f4c255.json) duró 2.020 s en el reloj monotónico de WSL. El proceso de espera terminó por interrupción controlada con código 130 antes del arranque de pytest. En el inventario de las 13:03 UTC no quedaban trabajadores de Melee. La espera no consumió intentos. El [diagnóstico de la GPU](../delay_world_model/experiments/F0/diagnostico_termico_c0df812b93a04a94.json) encontró incrementos iguales en los contadores de potencia y temperatura aunque los indicadores instantáneos permanecían inactivos. La temperatura de la memoria no estaba disponible. Se mantuvo la guarda.

## 4. Secuencia para una futura reanudación

1. **Comprobar el entorno.** Revisar procesos, memoria, espacio y estado de las cuatro campañas sin modificar tareas ajenas. Comprobar la continuidad de los registros y la revisión conjunta antes de sincronizar. La copia base de la granja es de solo lectura. El [verificador portátil](../delay_world_model/experiments/F0/auditar_reanudacion_14.py) usa un corte anterior al cierre. El [respaldo final](../delay_world_model/experiments/F0/respaldo_pruebas_b98c9241b5b61d84.json) permite comprobar también las salidas desde Windows.
2. **Revisar el vigilante de Push-T.** La última lectura registrada de T-F0-15b corresponde al 14 de diciembre a las 11:13 UTC. Repetirla según [11, apartados 5 y 6](11_LECCIONES_JEPA_PUSHT.md) al cambiar de fase, antes de los hitos indicados o al alcanzar las 48 horas. Conservar el acceso de solo lectura a esa investigación.
3. **Completar las puertas en la misma revisión.** Usar las órdenes de [07, apartado 14](07_TESTS.md) a través de `dwm.registry.gates run`. Faltan G-ARNES, G-RNG y G-ORACULOS. Revisar la vigencia de los pases anteriores y volver a realizar G-VIGIA al final. Capturar todas las salidas y códigos. Ante una revisión distinta hay que repetir las puertas afectadas. No se combinan fragmentos de ejecuciones fallidas.
4. **Controlar los recursos antes de lanzar.** Se usa una sola carga intensiva, un trabajador y `JOBS=1`. Repetir la comprobación de memoria y disco y la guarda térmica vigente. Exigir al menos 20 GiB disponibles en C antes de lanzar. Respetar las alarmas de falta de filas, error y recursos. Una alerta exige comprobar su historial y resolverla con evidencia antes de reanudar.
5. **Verificar los arranques.** Conservar en orden los prefijos de A, A0, E-full, E-matched, Ea, Es, Xp, Xz y N2 y la comprobación de transporte de Phillip. El [auditor de puertas](../delay_world_model/experiments/F0/auditar_puertas_wsl1.py) coteja los diarios de 191 pruebas de perfil, una de vigilancia y diez de arranque. Estas últimas incluyen 9.984 frames físicos, 9.408 decisiones y 2.140 frames activos de la prueba de Phillip.
6. **Preparar y ejecutar primero el humo.** Solo tras certificar las puertas, usar la receta CAMP de 10 §0.1 para `F0-smoke-WSL1`. El humo son ocho partidas de A contra Base en D6 con semillas 20008–20015. Verificar recogida, informe y telemetría antes de preparar el perfil.
7. **Medir el perfil.** Usar CAMP para `F0-profile-WSL1`, con las semillas 20144–20191 comunes a las siete configuraciones. A, E-full, E-matched, Es y Xp se miden en D12 contra Arena D0. También se mide A en D6 contra Base D6 y A en D12 contra `phillip:plat`. Se mantienen la cinta y los puertos prerregistrados. Si se interrumpe una campaña, comprobar los recibos y usar la reanudación de su contrato existente. No regenerar contratos ni repetir celdas íntegras.
8. **Certificar las mediciones y enmendar costes.** Ejecutar la validación de telemetría, `scripts/profile_arms.sh`, la guarda de memoria, `dwm.farm.costs` y el [auditor del perfil WSL1](../delay_world_model/experiments/F0/auditar_perfil_wsl1.py). Registrar frames por segundo y partida, duración de sombra, RSS y memoria de GPU. Mantener el presupuesto de RSS máximo por trabajador multiplicado por la concurrencia más 2 GiB. Aplicar la [enmienda WDDM](../delay_world_model/experiments/F0-profile-WSL1/AMENDMENTS.md) si se desconoce el total de VRAM atribuido a un PID. Incorporar las mediciones a [05](05_EXPERIMENTOS.md) y [08](08_INFRA_Y_COMPUTO.md).
9. **Cerrar la tarea antes de seguir.** Registrar T-F0-12 como `DONE` solo con los comandos satisfactorios, la aceptación completa y sus huellas. Después corresponde T-F0-16, con las 624 partidas de F0a, F0b y F0c. F0a y F0b se analizan de forma emparejada. T-F0-17 cierra F0. Las fases restantes siguen sus dependencias en 10.

## 5. Custodia y presupuesto

Conservar la integridad y el orden de los registros, sin atribuir éxito a diagnósticos ni a intentos de salida distinta de cero. El [respaldo](../delay_world_model/experiments/F0/respaldo_pruebas_14.py) conserva 133 salidas, incluidas 27 con error o interrupción y tres auxiliares sin crédito.

La [conciliación](../delay_world_model/experiments/F0/CONCILIACION_a936ef0b0cdbd96c.json) distingue el cargo acumulado de 7,52187477 USD de una cota conservadora de 8,8474 USD. El límite autorizado fue de 22 USD, con 2 USD de reserva. El saldo efectivo de la cuenta compartida era de 0,4102735648 USD en la última lectura. A las 13:04 UTC se comprobaron cero pods y cero volúmenes de red. No queda gasto de cómputo en curso por estas campañas.

E1 sigue cerrado durante todo el ciclo. `V_b`, las demoras y los rivales reservados siguen las reglas de custodia y congelación de 00. Se prohíbe usar los diagnósticos para adelantar una selección. Se mantiene la exclusión del Mac mini ocupado y del barrido previo. Los pesos, las credenciales y los registros detallados de las partidas se conservan fuera de Git.
