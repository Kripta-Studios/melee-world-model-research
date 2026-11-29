# Recuperación offstage de OWN Fox

## Resultado

La intervención física mejoró el recuento descriptivo de recuperación de
**19/24 a 21/24**, pero no alcanzó el gate preregistrado de +4. Por tanto se
clasifica como **resultado insuficiente** y no se ejecutó el bloque posterior de
partidas. No se incorpora al agente.

| Métrica | OWN T=1 | Híbrido offstage |
|---|---:|---:|
| Recuperaciones | 19/24 | 21/24 |
| Pérdida de stock | 5 | 2 |
| Timeout de 180 frames | 0 | 1 |
| Delta emparejado | — | +2 |

Los dos pares discordantes (`41104`, `41105`) favorecieron al híbrido; ninguno
favoreció al baseline. Con sólo dos discordancias, el resultado sigue siendo
compatible con azar (prueba de signos bilateral exacta: 0,5). El híbrido aún
perdió el stock en `41100` y `41112`, y agotó el horizonte en `41122`.

## Intervención probada

Es un **híbrido con script**, no una política aprendida ni Faynt. OWN BC1000
sigue muestreando a temperatura 1 en todos los estados salvo cuando Fox está
vivo y fuera del borde físico del escenario. En esos frames:

1. no sustituye mando durante hitlag o hitstun;
2. orienta el stick hacia el centro;
3. usa un salto disponible y mantiene vector inward/up durante diez frames;
4. pulsa B una vez y mantiene un ángulo inward/up para Fire Fox.

El script hizo 445 sustituciones en 24 ramas, media 18,54. Hubo **cero**
sustituciones onstage. No usa estado futuro, rewind en despliegue, asistencia de
Faynt ni datos de test.

## Diseño causal e integridad

`prereg.json` se congeló antes de ejecutar. Cada una de 24 semillas nuevas se
corrió dos veces desde el inicio con el mismo RNG de simulador y el mismo seed
de muestreo. Como ambos brazos son idénticos antes de activar el script, su
primer frame offstage debía coincidir. Los 24 pares tuvieron el mismo frame y
SHA-256 del estado disparador; todos fueron elegibles.

Éxito exigía volver dentro del borde con `y >= -2` durante cinco frames
consecutivos antes de perder stock y dentro de 180 frames. El gate exigía al
menos cuatro éxitos adicionales y ninguna violación de integridad. La mejora de
dos no lo supera.

La primera ejecución técnica no produjo escenarios: libmelee no acepta los IDs
externos de stage del simulador como valores de su enum. La enmienda congelada
antes del rerun mapea esos seis IDs a nombres exclusivamente para consultar la
posición del borde; no cambió semillas, estados, métricas ni regla.

## Evidencia y límites

- Checkpoint OWN: `899dae3d...8b94`, release saneada, sin pesos externos.
- Resultado: `scenarios.json`, SHA-256 `1e25052f...ce945`.
- Entorno: `melee-sim-light`, Mac CPU, dos hilos; ejecutado en paralelo con MPS
  con autorización del coordinador.
- 14 disparadores tenían un salto, ocho ninguno y dos dos saltos.
- Los estados se alcanzaron interactivamente bajo OWN contra OWN; no son
  replays ni el test sellado.

El ensayo sólo mide la primera excursión offstage de cada seed, con oponente
OWN y horizonte corto. No mide edgeguard de CPU9, partidas completas, Dolphin
ni fuerza general. Aunque el signo sea favorable, el gate fallido impide
atribuir una mejora robusta o justificar el coste y fragilidad de un script de
recuperación.

## Archivos

- `prereg.json`: hipótesis, semillas, reglas y gate previos.
- `run_scenarios.py`: ejecución T=1 y microplan físico.
- `protocol_amendment_1.json`: fallo de enum anterior a cualquier escenario.
- `scenarios.json`: filas y pares completos.

