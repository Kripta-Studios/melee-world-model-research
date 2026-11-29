# Intercambios del Fox: diagnóstico post-hoc

Fecha: 2026-11-29. Este análisis es observacional, descriptivo y tiene como
unidad la partida. No es un experimento causal ni una prueba de fuerza. La
primera ejecución se invalidó y se conserva con su [errata](ERRATA.md); todos
los números de este informe proceden de la repetición corregida.

## Alcance y resultado

Se analizaron los 16 replays publicados del Fox propio, 33 de `neutral2`
contra Faynt Arena, cuatro contra GM y un anexo de cuatro contra CPU9. El control humano son 16 partidas
Fox–Fox de la validación autorizada (`contains_test=false`): las primeras ocho
Battlefield y ocho Final Destination en orden SHA-1, seleccionadas sólo por
escenario. Se examinaron 118 filas para cubrir la cuota, se verificaron hashes,
orden, unicidad y dos jugadores humanos Fox. No se abrió el test.

En bruto, el Fox propio produjo el primer daño en el **12,7 %** de sus aperturas
neutrales (media de 16 partidas), frente al **69,0 %** de `neutral2` contra
Arena. Una vez que abrió, el propio encadenó otro cluster el 67,7 %, pero su
conversión media fue 12,70 de daño; `neutral2` encadenó el 56,2 % y convirtió
16,31. Después de un ataque normal fallado, el propio recibió daño dentro de
60 frames en el 42,4 %, frente al 25,5 % de `neutral2` Arena. Estos son proxies,
no golpes, combos, whiffs ni actionability del motor.

| cohorte | replays | primer daño focal | daño conversión | continuación | interrupción | castigo tras fallo |
|---|---:|---:|---:|---:|---:|---:|
| Fox propio, CPU9 | 12 | 13,2 % | 11,28 | 67,1 % | 23,3 % | 46,8 % |
| Fox propio, Arena | 4 | 11,3 % | 16,96 | 69,7 % | 4,2 % | 29,0 % |
| `neutral2`, Arena | 33 | 69,0 % | 16,31 | 56,2 % | 9,2 % | 25,5 % |
| `neutral2`, CPU9 (anexo) | 4 | 85,3 % | 14,78 | 62,0 % | 14,0 % | 8,3 % |
| `neutral2`, GM | 4 | 87,6 % | 18,02 | 69,8 % | 8,6 % | 0,0 % |
| humanos, validación | 16 | — | 13,23 | 55,8 % | 19,8 % | 37,9 % |

La cuota humana de primer daño sería exactamente 0,5 porque se promedian las
dos perspectivas dentro de cada replay; por construcción **no es un benchmark**.
GM, Arena y CPU9 permanecen separados. El 0 % contra GM tiene sólo 23 fallos
en cuatro partidas y no se generaliza.

## Posiciones comparables

Se estratificó por escenario × distancia (`<15`, 15–30, 30–50, ≥50) ×
porcentaje focal (`<30`, 30–60, 60–100, ≥100). Para cada métrica se promedió
primero dentro de replay y estrato, después entre replays del estrato, y por
último se aplicaron a ambas cohortes los mismos pesos, proporcionales al menor
número de replays disponible en cada estrato. Es una estandarización
descriptiva en soporte común, no matching causal.

| comparación estandarizada | estratos apertura / fallo | cobertura eventos A / B | conversión A / B | continuación A / B | interrupción A / B | castigo fallo A / B |
|---|---:|---:|---:|---:|---:|---:|
| propio total / humano | 26 / 26 | 100/94,6 % · 100/89,5 % | 11,43 / 13,29 | 64,9/59,7 % | 17,8/20,3 % | 52,6/37,1 % |
| propio CPU9 / humano | 25 / 25 | 100/92,9 % · 100/87,7 % | 10,85 / 13,36 | 65,5/59,7 % | 20,1/19,8 % | 55,0/38,4 % |
| propio Arena / humano | 8 / 9 | 100/40,1 % · 100/48,9 % | 15,26 / 12,80 | 61,1/59,4 % | 2,8/23,1 % | 36,9/28,0 % |
| propio Arena / `neutral2` Arena | 8 / 8 | 100/66,3 % · 96,0/85,5 % | 15,26 / 15,19 | 61,1/53,6 % | 2,8/10,2 % | 40,3/13,8 % |
| propio Arena / `neutral2` trayectoria única | 8 / 8 | 100/60,1 % · 96,0/78,4 % | 15,26 / 14,89 | 61,1/53,2 % | 2,8/9,8 % | 40,3/14,1 % |
| propio CPU9 / `neutral2` CPU9 | 11 / 4 | 73,4/100 % · 28,7/100 % | 11,68 / 15,02 | 71,8/60,8 % | 22,8/10,5 % | 16,4/20,0 % |

El anexo `neutral2`–CPU9 usa seeds RL 42100–42103, no las seeds del bloque
Dolphin propio. En posiciones comparables abrió el 85,4 % frente al 16,7 %
propio y convirtió 15,02 frente a 11,68. La apertura tiene once estratos y
retiene 12/12 replays propios y 4/4 del anexo. El proxy de fallo es débil:
sólo seis fallos de `neutral2`, tres de cuatro replays, comparten cuatro
estratos; retiene 11/12 propios y 3/4 del anexo. Por ello el 16,4/20,0 % de
castigo estandarizado no es una estimación estable. Es cobertura comparable
por escenario, puerto, distancia y porcentaje, no una réplica seed-matched.

Todas las comparaciones retienen al menos un evento de cada replay: 16/16 y
16/16 para propio total–humano; 12/12 y 16/16 para CPU9–humano; 4/4 y 16/16
para Arena–humano; 4/4 y 33/33 para Arena–`neutral2`. La cobertura por replay
es 100 % dentro de cada cohorte; la tabla
muestra además la pérdida de eventos. La distribución original de estratos no
queda balanceada y no se atribuyen las diferencias al modelo.

En Arena comparable, el daño convertido es prácticamente igual (15,26 frente
a 15,19), pero el propio abre sólo el 19,4 % y `neutral2` el 66,1 %. `neutral2`
también muestra intervalos neutrales mucho más largos: 948,7 frente a 205,1
frames hasta el daño bajo esta estandarización. Es una propiedad del proxy de
reset/latencia, no tiempo de reacción.

La sensibilidad conserva una sola partida por cada una de las 15 trayectorias
exactas del bloque N32 y mantiene separadas las cuatro partidas Arena previas
sin hash semántico cruzado: 19 unidades en total. En los mismos ocho estratos,
la cuota de apertura de `neutral2` baja de 66,1 % a **61,4 %**, aún frente al
19,4 % propio; conversión 14,89 frente a 15,26. La dependencia reduce la
magnitud, no invierte el contraste descriptivo, pero cuatro replays propios y
la selección determinista de una réplica por trayectoria impiden una
conclusión inferencial fuerte.

## Checkpoints propios

| checkpoint | replays | primer daño focal | conversión | continuación | interrupción | castigo tras fallo |
|---|---:|---:|---:|---:|---:|---:|
| step1000 | 8 | 13,6 % | 14,00 | 66,9 % | 11,3 % | 28,6 % |
| step5300 | 4 | 7,6 % | 10,61 | 68,9 % | 22,5 % | 49,7 % |
| step25300 | 4 | 16,0 % | 12,20 | 68,2 % | 28,9 % | 62,5 % |

No hay evidencia de una mejora monótona. La comparación está confundida:
step1000 contiene CPU9 y Arena, mientras los posteriores sólo CPU9, y cada
checkpoint tardío tiene cuatro partidas.

## Proxies, duplicación y límites

- Apertura neutral: primer cluster de aumento de porcentaje después de 90
  frames sin daño o de un cambio de stock. Los trades iniciales se excluyen.
- Conversión: daño del abridor hasta respuesta, cambio de stock o 120 frames.
  Un trade posterior censura interrupción.
- Fallo: estados de ataque normal 44–69 sin daño al rival hasta diez frames
  después; castigo si el actor recibe daño en 60 frames antes de perder stock.
- Las 29 partidas N32 de `neutral2` contienen sólo 15 trayectorias semánticas
  exactas, con multiplicidad máxima siete. La unidad principal sigue siendo
  replay y, por tanto, sus intervalos no corrigen esa dependencia.
- Los intervalos del JSON son bootstrap percentil de medias por replay para
  estimaciones no estandarizadas. Las estandarizadas son puntos descriptivos
  sin intervalo, y las celdas pequeñas no justifican inferencia fuerte.

La salida completa, composición y soporte por estrato están en
[`result.json`](result.json); definiciones en [`protocol.json`](protocol.json)
y su enmienda en [`protocol_amendment_1.json`](protocol_amendment_1.json).
