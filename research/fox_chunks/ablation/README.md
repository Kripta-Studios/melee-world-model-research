# Ablación 2×2: pesos de horizonte × compromiso de ejecución

Diagnóstico complementario y exploratorio en simulador. No forma parte del
piloto Dolphin ni selecciona pesos.

## Diseño fijado

Se cruzaron los dos checkpoints finales ya entrenados con los dos
decodificadores, sin modificar pesos:

| Factor | Nivel |
|---|---|
| Pesos | `next_control` (t+1 repetido, SHA `69e403…a2952`) / `chunk_4_8` (t+1…t+8, SHA `9685ed…06fb5`) |
| Ejecución | replanificar cada frame / comprometer 4–8 frames con las mismas interrupciones causales |

Rival común: own-Fox step25300 SHA `d9d54a…29a88`, `UNKNOWN`, `win=None`,
demora 0 y temperatura 1. Los candidatos usaron argmax, igual que el wrapper
Dolphin del piloto oficial. Se usaron seeds nuevas 42700–42703, Battlefield y
Final Destination, ambos puertos, 1.800 frames activos y dos hilos de CPU. Las
cuatro condiciones de cada bloque compartieron seed, escenario, puerto, raíz
exacta y stream de muestreo aislado del rival. El protocolo completo y los
hashes pre-ejecución están en `prereg.json`.

Dos intentos técnicos se rechazaron antes de crear un resultado:

1. La primera guardia detectó tablas de centros de stick distintas entre
   candidato y rival. La corrección decodifica cada puerto con los centros de
   su propio checkpoint.
2. La segunda guardia detectó raíces distintas: el último mando del countdown
   podía alterar frame 0. La corrida aceptada fuerza neutral solo durante el
   countdown físico; las cachés causales se siguen calentando y se reinician en
   frame 0. Los outcomes impresos de ese intento se descartaron.

## Resultado

32/32 celdas válidas y 8/8 bloques con una raíz byte-idéntica entre las cuatro
condiciones.

| Pesos | Ejecución | Stock diff. medio | Daño diff. medio | Primer daño* | Replanes | Interrupciones | Bloque real | Tiempo/celda |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| next t+1 | cada frame | 1,000 | -7,819 | 422,4 | 1.800,0 | 0 | — | 2,329 s |
| next t+1 | compromiso | 1,000 | -7,819 | 422,4 | 444,25 | 154,63 | 4,052 | 1,761 s |
| chunk t+1…8 | cada frame | 1,125 | -7,819 | 422,4 | 1.800,0 | 0 | — | 2,304 s |
| chunk t+1…8 | compromiso | 1,000 | -7,819 | 422,4 | 444,25 | 154,63 | 4,052 | 1,744 s |

\* Media entre los cinco bloques donde hubo daño; tres bloques no tuvieron
daño en ninguna condición.

Los contrastes medios fueron cero para daño en todos los efectos. En stock,
el único contraste no nulo fue una celda de `chunk_4_8` replanificada cada
frame (+1 stock); por ello el efecto medio de pesos en ese decodificador fue
+0,125 y la interacción -0,125. Esa celda tuvo **cero contactos y cero daño
infligido en las cuatro condiciones**: el rival perdió un stock en las otras
tres y dos en `chunk_4_8` per-frame. El stock adicional fue, por tanto, una
autodestrucción del rival, no una conversión ofensiva del candidato. Siete de
ocho bloques no cambiaron stock entre pesos.

La telemetría explica el empate: 31/32 celdas emitieron **una sola acción
única** durante 1.800 frames y cero transiciones; la restante emitió tres
acciones y dos transiciones. El candidato infligió algún daño solo en 12/32
celdas, apenas 16 puntos acumulados en total y como máximo 2 por celda.
Contactos, daño y primer daño fueron idénticos dentro de cada bloque. El rival
perdió 41 stocks sumando las condiciones repetidas; **21/41 ocurrieron en
celdas con cero daño del candidato**, una cota inferior confirmada de
autodestrucciones. Los otros 20 no pueden atribuirse con seguridad a golpes:
las celdas respectivas solo registraron 1–2 puntos de daño candidato.

## Conclusión

Con exactamente los mismos pesos cruzados, **no aparece un efecto conductual
robusto ni de los targets futuros ni de su interacción con el compromiso**.
Ambos checkpoints están colapsados casi por completo en este bucle. El
compromiso sí produce un efecto mecánico verificable: reduce los replans un
75,3 % (1.800 a 444,25) y el tiempo por celda aproximadamente un 24 %, sin
cambiar daño, contactos o primer daño. Por tanto, cualquier contraste del
piloto oficial debe interpretarse primero como diagnóstico de colapso; esta
ablación no respalda una ventaja competitiva de chunks.

Artefacto principal: `result.json` (SHA-256
`9d298699223f73aa6a11cc7a918c83602541b5b35ade8c9cd582d15d2671de72`).

## Sanitización

Los logs publicados son copias saneadas. En `failed_attempt_1.log` y
`failed_attempt_2.log` se reemplazó el prefijo privado absoluto del Mac por el
literal `$MAC_ROOT`; no se alteraron excepciones, métricas ni resultados. Un
escaneo posterior de `*.log`, `*.json`, `*.md`, `*.py` y `*.sh` no encontró
prefijos absolutos del directorio de usuario, nombres, rutas Windows ni la IP privada. Los originales
permanecen solo en el Mac privado.

