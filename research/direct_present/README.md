# Predictor directo aprendido: ruta real hasta Faynt

Diagnostico local del 25 de noviembre de 2026, limitado a `W0SDirect` y a los pesos locales inspeccionados. **El
puente hasta Faynt es tecnicamente viable; una ruta cerrada aprendida no queda validada por estos pesos.** Esto no
afirma nada contra la ruta ligera de posicion, que se integra por otra via.

## Que existe

- `pilot/e1/models.py::W0SDirect`: historia de 16 frames y secuencia de mandos futuros -> estado en una o varias
  cabezas de horizonte.
- Una busqueda dirigida de `D:\melee-data/**/config.json` encontro 16 runs `W0SDirect` con config, 15 con checkpoint.
  Doce son comparaciones de encoder de 300 pasos y `h={4,8}`. Hay ademas dos dev de 30/40 pasos y el humo
  `e1_runs_smoke/direct_s0_20261121-150944`, de 300 pasos, con cabezas
  `h={1,4,6,7,8,12,13,16,18,19,32}`. Este ultimo es el que usa el resultado principal porque incluye D=6/12/18.
- El humo pidio evaluar `oracle_u`, `persist_u`, `shuffled_u`, `unk_opp`, `present_persist` y `present_q`. Sus CSV
  contienen las cinco primeras; `q_run` es `null`, por lo que no hay resultado `present_q` aprendido en ese run.
- `pilot/e1/adapter_faynt.py::present_game` conserva del `Game` observado el personaje, escenario, Nana y contexto,
  sustituye los campos predichos, aplica los mandos elegidos y devuelve el esquema de Faynt. `to_slippi` lo convierte
  a las clases reales de `slippi_ai.types`.
- Los pesos CPU de Faynt-10M-Arena estan fijados en `ops/route_lock.json`.

## Prueba reproducible

`diagnose.py` fuerza CPU (falla si Torch ve CUDA), abre solo `val` por las guardas de E1, carga el checkpoint real,
predice anclas de un replay de validacion, construye un `Game` real por ancla y ejecuta un paso frio real de
Faynt-10M-Arena. No entrena, no abre test y no ejecuta Dolphin.

```bash
cd /mnt/c/Users/<usuario>/Desktop/KriptaStudios/melee-world-model-research
CUDA_VISIBLE_DEVICES='' /home/alvaro/projects/ai/melee-llm/vendor/Faynt-Tournament/.venv/bin/python \
  research/direct_present/diagnose.py \
  --checkpoint /mnt/d/melee-data/e1_runs_smoke/direct_s0_20261121-150944/ckpt.pt \
  --cache /mnt/d/melee-data/cache/e1_smoke \
  --parsed /mnt/d/melee-data/parsed \
  --faynt /home/alvaro/projects/ai/weights/faynt/Faynt-10M-Arena \
  --out research/direct_present/result.json
```

El resultado medido esta en [`result.json`](result.json). Un `Game` consumible y un mando de salida finito prueban
compatibilidad de esquema, no jugabilidad. El script tambien repite el forward retirando solo la secuencia futura
del rival: asi cuantifica cuanto cambia la prediccion al quitar la informacion oracular no disponible en vivo.

## Resultado CPU observado

Sobre 256 anclas espaciadas de una partida `val` (ambos jugadores, `I_full`):

| D | exactitud de accion con mandos futuros reales | exactitud sin futuro rival | clase que cambia al retirarlo |
|---:|---:|---:|---:|
| 6 | 45,7 % | 39,5 % | 30,5 % |
| 12 | 46,7 % | 41,6 % | 35,4 % |
| 18 | 46,3 % | 38,3 % | 35,5 % |

El error continuo medio bruto crece de 1,65 en D=6 a 3,36 en D=18; mezcla campos con unidades distintas y solo
sirve como chequeo interno. El 10,2 % de los frames futuros D=18 seleccionados contenia algun item, mientras el
diagnostico entrega ranuras vacias porque `W0SDirect` no tiene cabeza de items. Las 256 predicciones produjeron
256 `slippi_ai.types.Game` con sus 148 hojas finitas. Faynt-10M-Arena (10.163.629 parametros) consumio uno y devolvio
un mando finito; el paso frio aislado tardo 11,4 ms con cuatro hilos. El forward directo en lote 256 tardo 89,9 ms;
no se interpreta como latencia batch-1 en vivo.

## Diagnostico causal

Lo probado y lo no probado se separan asi:

1. El checkpoint principal **si se puede ejecutar** en D=6/12/18. Tambien se puede ejecutar un peso h=4/8
   reemplazando el futuro rival por UNK o persistencia. La limitacion no es una imposibilidad tecnica general, sino
   que ese reemplazo cambia la distribucion respecto a `oracle_u` y necesita evaluacion propia.
2. El humo tiene metricas offline `unk_opp` y `present_persist`, pero no una `present_q` aprendida (`q_run=null`). La
   ablacion de este directorio retira los mandos futuros rivales manteniendo historia y mandos propios; cuantifica el
   cambio de salida, no demuestra rendimiento de partida.
3. La salida no incluye proyectiles. El adaptador puede aplicar I0/I1, pero eso es persistencia externa, no dinamica
   aprendida. Tambien inyecta personaje, escenario, Randall/FoD y Nana desde contexto.
4. Para este `W0SDirect` no se inspecciono un modulo de despliegue cerrado que mantenga historia/cola, llame al
   predictor antes de `_tensors` y preserve el cache temporal de Faynt. Eso no excluye la integracion ligera de
   posicion existente.

Por tanto, esta prueba establece **replay val -> W0SDirect -> adaptador -> Game -> Faynt CPU**, incluida la ejecucion
con rival retirado. No establece fuerza ni estabilidad de **juego cerrado -> W0SDirect -> Faynt**. El siguiente paso
es evaluar offline el acuerdo de Faynt usando D=6/12/18, mandos propios de cola y rival `UNK`/persistente o una
`q-seq` realmente cargada; solo despues corresponde una partida cerrada de validacion.
