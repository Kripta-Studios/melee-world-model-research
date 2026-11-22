# Resoluciones del coordinador tras la primera pasada (2026-11-22)

Fichero de trabajo del swarm. Fija cómo se resuelven las contradicciones entre roles y qué
correcciones de R10 (`10_REVISION_CRITICA.md` §5, C-1…C-17) debe incorporar cada documento. Todo lo
que aquí es una elección y no un hecho verificado lleva la etiqueta PROPUESTA y queda recogido como
decisión del usuario en `12_DECISIONES_DEL_USUARIO.md`.

## Hechos confirmados de forma independiente por varios roles

| ID | Hecho | Roles que lo verificaron |
|---|---|---|
| RC-1 | Las cifras 48/48, 0/48, 42/48, 20/48, 0/48 de E32 son del checkpoint `yoshi-rl-1` paso 1000 (Yoshi, PPO desde Faynt-10M-Arena, no publicado) contra `phillip:fox_d18_vs_yoshi_v3` en la granja. Faynt Arena publicado, en Yoshi, da 11/48 → 0/48. Nadie ha medido Faynt Fox contra Fox con demora ni con `own=1`. | R1, R3, R4, R5, R7, R8, R10 |
| RC-2 | `cpu:9` no puede jugar en el simulador (`sim/runner.py` L25-28); solo en Dolphin. | R3, R4, R5, R10 |
| RC-3 | El clon local de melee-llm está en `f274f930`, no en `7e179081` como dice `ops/clone_inventory.txt`; `delay=N` y `own` no existen en `7e179081`; `main` remota está en `ef8ff4ac` (2026-11-22). | R2, R3, R4, R5, R8, R9, R10 |
| RC-4 | La demora impuesta solo existe en la granja (`train/farm/faynt.py`), que exige CUDA y Linux (`fcntl`). El simulador necesita la ISO. «Fase 2 solo CPU» y «solo falta la ISO» son falsos. | R4, R10 |
| RC-5 | La demora de Phillip no es configurable: `gm` y `plat` son de 21 frames; solo hay pesos de 18/21/24. A igual demora solo existe rival Fox publicado en D=18 (`phillip:fox_d18_ditto_v4`). | R1, R4, R10 |
| RC-6 | El LICENSE de Faynt es MIT; «Offline use only. Do not use or adapt Faynt for Slippi Online» está en la ficha de Hugging Face, no en la licencia. Se trata como vinculante. | R2, R4, R9 |
| RC-7 | b-oráculo es idéntico a d por construcción; b-exacto depende de q; q actual solo da marginales de mandos en h ∈ {1, 7, 13, 19} y no secuencias; H2 compara mandos (q) con acciones (tabla). | R2, R3, R5, R6, R10 |
| RC-8 | La curva de datos al 10 y 30 % no es más barata con el preregistro vigente (mismas muestras vistas). | R2, R6, R7 |
| RC-9 | Faynt, HAL y slippi-ai se entrenaron con los mismos volcados de ranked que el corpus propio: una q derivada de políticas publicadas no es independiente de val ni de la reserva (INFERIDO por fuente común). | R2, R9 |

## Resoluciones canónicas (todos los documentos deben ser coherentes con ellas)

- **RES-1 (orden de la ruta, PROPUESTA).** Se adopta como orden recomendado el de R10 §4: A0 (línea
  base Faynt Fox medida, con y sin `own=1`) → A1 (presente exacto del simulador sin piezas aprendidas:
  b-exacto-persist, b-exacto-Phillip-cola como prueba del arnés, b-exacto-imitación) → A2 (solo si A1
  muestra efecto: entrenar q y el predictor directo, fase 1 offline). El contrato de la fase 1 (R6) y
  su presupuesto (R7) siguen siendo válidos como borradores, pero su ejecución queda condicionada al
  resultado de A1. La alternativa (fase 1 offline antes que A0/A1, porque no exige ISO ni Linux) se
  documenta como opción del usuario.
- **RES-2 (convención de demora).** La de la granja: el mando elegido tras leer el frame F llega en
  F+1+D. El «presente» que se entrega a la política es s_{F+D}. Cada documento debe decir qué
  horizonte usa en esta convención y por qué (predictor: h = D; cabeza de acción del rival para la
  puerta offline: h = D+1 ∈ {7, 13, 19}; cadena de mandos del rival: f+1…f+D).
- **RES-3 (brazos).** Definición canónica: la de `03_PREDICTOR_DEL_PRESENTE.md` (diseño 2×2 dinámica
  exacta/aprendida × rival real/hipótesis) más los brazos de A1 de R10. b-oráculo con dinámica exacta
  y mandos reales del rival es PRUEBA DEL ARNÉS (debe reproducir d), no un contraste. El plan de
  reserva si q falla es b-exacto-persist o b-exacto-imitación, no b-exacto con q.
- **RES-4 (modelo del rival).** Especificación canónica: la de `02_MODELO_DEL_RIVAL_Q.md` (q-seq y
  q-act sobre el encoder base, configuración `q_route`). La enmienda de G1-q (R6) se redacta sobre
  acción futura del rival (q-act) frente a la tabla, sobre las mismas anclas, con umbral en V_a
  (163 partidas) y evaluación en V_b (170). El contrato de la fase 1 referencia `q_route`, no
  `configs/q.json` a secas.
- **RES-5 (ítems).** El encoder base no predice ítems (láseres) y Faynt los lee. El documento 03 debe
  decir cómo se obtienen en b-directo (p. ej. persistencia balística, cabeza nueva, o declararlo
  limitación medida en la prueba offline de acuerdo).
- **RES-6 (prueba de cordura del arnés).** Referencias reales: E29 sin demora y Faynt Arena Yoshi
  contra `fox_d18_vs_yoshi_v3` (11/48 → 0/48 → 0/48). No «48/0/42».
- **RES-7 (tamaños de E3).** Canónicos los de `05_PREREGISTRO_E3_BORRADOR.md`: cribado de 48 partidas
  por celda (3.264 en total) condicionado al resultado de A0 (si `own=1` a D=4 gana ≥ 24/48 contra
  plat, el cribado pasa a 200 por celda: criterio de R10, PROPUESTA) y confirmación de 1.200 por
  brazo. El presupuesto de R7 debe usar estas cifras, no 400 por brazo.
- **RES-8 (revisión del arnés).** Se fija melee-llm en `ef8ff4ac` o posterior registrada en un
  lockfile (propuesta de R4 y R9); nunca `7e179081`.
- **RES-9 (alcance de la afirmación).** Con titular real y rival a igual demora solo D=18 (R1). A D=6
  y 12 la comparación contra Phillip es asimétrica y debe declararse así. El brazo c (política
  entrenada con demora) no existe para Fox con D < 18: es el alumno nuevo de R8 (fase 4), no un
  «ajuste de Faynt».
- **RES-10 (presupuesto de la fase 1).** Cifras canónicas las de R7 (puntual ≈ 5,5 h; prudente
  ≈ 15,8 h en la 4090, EST) más el sobrecoste sin perfilar de las cabezas nuevas de R2; las paradas
  del contrato de R6 (22 h de proyección, 25 h de tope) se mantienen. R6 y R7 deben explicar la
  diferencia entre 21,4 h y 15,8 h o unificarla.
- **RES-11 (idioma).** Todo el documento y los claims en español.

## Qué se pide a cada rol en la segunda pasada

1. Leer `10_REVISION_CRITICA.md` (ya no hay restricción de independencia) y este fichero.
2. Corregir el propio documento y los propios claims para que sean coherentes con RC-1…RC-9 y
   RES-1…RES-11. Si no estás de acuerdo con una resolución, NO la apliques en silencio: deja el
   desacuerdo escrito con su cita.
3. Añadir al final del documento, antes de «Qué no se pudo verificar», una sección
   «Reconciliación con R10 y con otros roles»: una tabla con cada C-n y cada RES-n que te afecte y su
   estado (incorporada en §x / no aplica / en desacuerdo, con motivo).
4. Volver a comprobar los enlaces relativos.
5. Informe al coordinador en 12 líneas como máximo: qué cambió, qué desacuerdos quedan abiertos.

Siguen vigentes todas las prohibiciones de `_BRIEF_COMUN.md`.
