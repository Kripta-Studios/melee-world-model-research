# Investigación de Melee con demora · R3

**Sesión detenida el 14 de diciembre de 2026 por petición del usuario.** Se han aprobado 25 de 67 tareas distintas. Quedan 42, incluidas las condicionales. La tarea en curso era T-F0-12. El último proceso solo estaba esperando autorización térmica y terminó antes de iniciar la prueba. No queda entrenamiento, partida ni trabajador de esta investigación en ejecución.

| Para consultar | Documento |
|---|---|
| Qué se obtuvo, en qué condiciones y qué se puede concluir | [Resultados de investigación](RESULTADOS_INVESTIGACION.md) |
| Qué está aprobado y cómo retomar desde la primera dependencia pendiente | [Estado y reanudación](ESTADO_Y_REANUDACION.md) |
| Qué se ejecutó y qué falló, con sus tiempos y comprobaciones | [Bitácora de implementación](IMPLEMENTACION_LOG.md) |
| Criterios normativos y dependencias | [Índice y contratos](00_INDICE.md) · [Roadmap](10_ROADMAP_AGENTE.md) |
| Código y cambios del simulador | [Implementación de DWM](../delay_world_model/README.md) · [Parche de la granja](../../deliverables/dwm_r3/README.md) |
| Diagnóstico de representaciones | [Informe F1](../delay_world_model/experiments/F1/REPORT.md) · [Auditoría por partida](../delay_world_model/experiments/F1-auditoria/INFORME.md) · [Visor para abrir en local](../delay_world_model/experiments/F1/GIMNASIO.html) |

## Qué sabemos

Se entrenaron 14 encoders y se estudiaron 18 variantes con sus controles. La sonda MLP en H de la familia con inversa recupera la animación actual con un 99,80 % medio. El control aleatorio de igual anchura alcanza un 97,71 %. La animación ya forma parte del estado de entrada. La [auditoría](../delay_world_model/experiments/F1-auditoria/INFORME.md) muestra cuánto se concentra el error y por qué esta cifra no establece la calidad de juego.

La [réplica histórica](../delay_world_model/experiments/F0/HISTORICAL.md) reprodujo 11 victorias en 48 partidas del protocolo de referencia. La evaluación en sombra aprobó sus 37 casos de la revisión local. **Sigue sin haber una comparación directa ganada contra Mateo ni una marca que supere el estado del arte.** El [cotejo público](../delay_world_model/experiments/F0/MATEO_UPSTREAM.md) explica las diferencias entre protocolos y qué faltaría para una comparación directa.

## Estado de cómputo y coste

F1 cerró cuatro reservas. En el perfil técnico de F0 se realizaron otras dos. Se recuperaron los resultados disponibles de las seis sesiones. La interrupción durante el primer intento remoto de Es dejó ese envío sin recibo verificable. Se [registró como fallido](../delay_world_model/experiments/F0/lost_es.json). El perfil original queda interrumpido. Las dos campañas locales WSL1 siguen sin intentos y no se mezclarán mediciones entre dispositivos.

| Concepto | USD |
|---|---:|
| Cuatro reservas de F1 | 1,54325186 |
| Primera reserva técnica de F0 | 0,14977685 |
| Segunda reserva técnica de F0, GPU | 5,64643866 |
| Segunda reserva técnica de F0, almacenamiento | 0,18240740 |
| **Total facturado identificado** | **7,52187477** |
| Límite autorizado de Melee, con discos | 22,00 |

El [libro original](../delay_world_model/registry/runpod_costs.jsonl) recoge la cota conservadora calculada durante una suspensión. La [conciliación posterior](../delay_world_model/experiments/F0/CONCILIACION_a936ef0b0cdbd96c.json) separa las horas de reloj de la GPU efectivamente facturada y conserva una cota conjunta de 8,8474 USD. El saldo compartido observado a las 12:57 UTC fue de 0,4102735648 USD. A las 13:04 UTC se comprobaron **cero pods y cero volúmenes de red**.

## Qué se conserva

El repositorio incluye código, configuración, protocolos, estadísticas agregadas, huellas, la documentación y el [respaldo de 133 salidas técnicas](../delay_world_model/experiments/F0/respaldo_pruebas_b98c9241b5b61d84.json). Los registros de fallos permanecen identificados. Los controles auxiliares sin prueba completa de ejecución no se cuentan como aprobados.

Los pesos, replays, imágenes de disco, archivos NPZ, filas de campaña y credenciales permanecen fuera de Git. Los informes pueden consultarse desde este repositorio. Reproducciones que verifican la totalidad de las huellas requieren además los originales locales, incluidas las tres tablas NPZ de F1. La custodia de E1 y de las particiones reservadas se mantiene. La sesión queda cerrada hasta recibir una nueva instrucción.
