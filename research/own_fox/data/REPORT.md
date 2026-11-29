# Auditoría de datos y cómputo para Fox propio

Fecha: 2026-11-29. Alcance: inventario local y fuentes públicas. No se abrió ningún replay ni array de la reserva independiente. Incidente de auditoría: un `rg` inicial con una exclusión demasiado estrecha imprimió accidentalmente líneas del inventario administrativo sellado; se detuvo, no se extrajo ningún conteo o selección de ellas y ninguna cifra, mapa o decisión de este informe las usa. Toda la construcción posterior partió exclusivamente del índice `contains_test=false` de train/val.

## Decisión

No adquirir datos ni alquilar GPU todavía. La ruta local ya contiene **2.199 partidas humanas Fox–Fox de train, 21.514.870 frames** y **333 partidas de validación fija, 3.238.388 frames**. Son 2.532 SHA-1 distintos y 24.753.258 frames en total. Los raws correspondientes están presentes y fueron releídos byte a byte para verificar sus SHA-1; no se copió payload.

El manifiesto reproducible, fuera de Git, está en `D:\melee-data\own_fox\local_corpus_v1`:

| split | partidas | frames | raw bytes | SHA-256 del manifiesto |
|---|---:|---:|---:|---|
| train | 2.199 | 21.514.870 | 8.121.818.874 | `01ca8087bf187fcb62e66a477539ef1d232a809ee2bb8f28185fa507566ffa2c` |
| val fija | 333 | 3.238.388 | 1.225.609.749 | `42da11f93c15ea73efaf32540ae702a9e6ae65951c7d314640867629c17f05bc` |

El índice fuente declara `contains_test=false`, sólo `train/val`, y tiene SHA-256 `9100d56521b025772fe658bbf3982e58ab223b96d05998dc356948774be17de6`. La selección previa de 128 train + 24 val queda como preflight. Los mismos 24 val son un subconjunto fijo de las 333 val canónicas, preparado para una futura comparación directa; no es un nuevo split ni una selección por métrica. **Esta vista no describe el run full actual**, que apunta a `stock_full_v1` y evalúa las 333 val / 666 perspectivas.

## Procedencia, deduplicación y controles

- Fuente: [`erickfm/melee-ranked-replays`](https://huggingface.co/datasets/erickfm/melee-ranked-replays), revisión fijada `ef54ddc230e01373ff2a179b49a7e559af788081`, licencia declarada MIT. El card dice que son replays anonimizados redistribuidos desde seis archivos de la comunidad Slippi/ranked y que el uso previsto incluye behavior cloning.
- Filtro upstream: exactamente dos humanos, Fox/Fox, sin teams ni follower, final `GAME!`/`TIME!`, al menos 1.500 frames y continuidad desde -123.
- Split: por partida mediante hash, no por frame. La caché se construyó después de excluir duplicados exactos y casi duplicados (semilla inicial + hash de prefijo). La auditoría adicional confirma 2.532 SHA-1 únicos y cero solapamiento exacto train–val.
- Rollback: el parser conserva la última copia del frame; en el corpus ampliado se registró 6,90 % de frames con copias antes de deduplicar. No deben tratarse como observaciones independientes.
- Mezcla actual: **100 % humano, 0 % bot**. Los logs locales de bots guardan resultados, no un corpus de controles/estados equivalente. Si se ensaya overlay sintético, mantenerlo como brazo etiquetado y separado (p. ej. 90/10 humano/bot), no reemplazar la base humana sin una ablación fijada.

El script [`build_local_manifest.py`](build_local_manifest.py) reproduce el inventario desde el índice train/val, rechaza cualquier otro split, recalcula SHA-1 y SHA-256 de cada raw y escribe manifests separados fuera del repositorio. Las rutas absolutas permanecen fuera de Git y no deben publicarse ni enviarse a terceros.

Para regenerar la misma identidad desde un clon, [`corpus_split_v1.jsonl`](corpus_split_v1.jsonl) publica los 2.532 SHA-1, split y frames sin rutas privadas (SHA-256 `f5c19c4741fcd82a007cfa3d83820d0db0f85f1290d3790f74acaa5891abd355`). [`pilot_selection_v1.json`](pilot_selection_v1.json) conserva el orden exacto de 128 train + 24 val del preflight (SHA-256 `ecce308e0407d56cdc44de0b706ca8b7b7fcbaf625fbffca59a1a5a71b22a65e`). Con los raws de la revisión pública fijada, estos mapas permiten reconstruir la vista y entrenar; el checkpoint sigue dependiendo del código/config/seed/entorno congelados por el agente de entrenamiento.

## Esquema de controles

Los raws permiten reconstruir por puerto stick principal y C-stick procesados, gatillo procesado, bitmasks de botones procesado y físico, L/R analógicos físicos, stick principal crudo y, desde Slippi 3.17, C-stick crudo. Para versiones anteriores los campos crudos ausentes deben llevar máscara, no imputarse como cero. El objetivo causal de imitación es el control de `f+1` a partir del estado observado hasta `f`; RNG, metadatos pre-frame y contadores de rollback no entran en la observación.

El vocabulario canónico actual se aprende sólo de train: 179 action-state IDs observados; cuantización de stick/C-stick con clase `OTHER`. Para el Fox desde cero conviene conservar además los valores físicos continuos y derivar cualquier vocabulario exclusivamente de train.

## Fuentes adicionales públicas

1. [`slippi-public-dataset-v3.7`](https://huggingface.co/datasets/erickfm/slippi-public-dataset-v3.7), CC0 1.0. El card documenta 95.102 replays únicos de torneo. En la revisión `c82be5f6e43f3388555cfe0cf8652580601f396d`, el árbol `FOX/` suma **55.846 archivos y 126.951.438.967 bytes (118,23 GiB)**; el card aún muestra 45.854, por lo que el inventario del commit es la referencia operativa.
2. El árbol `FOX/` de `melee-ranked-replays` en la revisión fijada tiene 36 tarballs y **301.295.060.987 bytes comprimidos (280,60 GiB)**. Incluye Fox contra cualquier personaje; conviene filtrar en streaming.
3. [`slippi-ai`](https://github.com/vladfi1/slippi-ai) (MIT) ofrece parser y receta BC→self-play, pero sus replays no constituyen otra fuente con licencia y procedencia tan clara.

No hace falta descargar ninguna fuente para la iteración 2. Si el corpus local se agota, la primera ampliación debe salir de v3.7 CC0, con hash de contenido contra todo el train/val local antes de admitir un replay.

## Almacenamiento, transferencia y USD 15

- Raws locales train+val: **9,35 GB**. Caché base: 3,17 GB; caché con proyectiles: 5,94 GB. Una copia de trabajo cabe en unos **19 GB**; reservar 25–30 GB deja margen.
- Los `.npz` medidos cuestan 45,9 B/frame (~1,14 GB para 24,75 M frames); zstd-3, 32,7 B/frame (~0,81 GB).
- RunPod declara cero coste de ingress/egress. La [tarifa actual](https://www.runpod.io/pricing) es RTX 4090 Secure a **USD 0,89/h**, volumen de red <1 TB a **USD 0,07/GB/mes** y volumen de pod en marcha a USD 0,10/GB/mes.
- Presupuesto conservador: 25 GB de red durante un mes = USD 1,75; quedan USD 13,25 = **14,89 GPU-h de RTX 4090**. Con staging efímero, el máximo teórico es **16,85 GPU-h**. Reservar 10–15 % para setup, smoke, evaluación y rescate.
- Evidencia previa sobre este índice: una RTX 4090 sostuvo 7.052–43.814 muestras/s según arquitectura con batch 1.024, y la ruta pesada usó 6,48–7,06 GiB VRAM. 24 GB bastan; USD 15 cubre una iteración focal, no una campaña extensa.

La conversión completa ya terminó localmente: 2.199 train + 333 val, 5.064 perspectivas y 49.506.516 player-frames, `contains_test=false`. No se repetirá. Mientras este PC esté bajo carga, cualquier conversión nueva usará como máximo dos parsers; es una precaución operativa temporal, no una regla permanente del corpus. No se creó pod, volumen ni se hizo push.

La vista preparada para una futura comparación está fuera de Git en `D:\melee-data\own_fox\stock_full_train_pilot24_v1`: 4.398 perspectivas train + 48 perspectivas de los 24 val del piloto. `games.npz` tiene SHA-256 `daee08e85798db8379091bde8c0d432d1ccba7808b51f79fea884cf50c357c69`, `meta.json` `1d81dc5a21810e671a38bfb8940cb92b296fb073b27b42d94fcbb3703ae2692d` y `frames.bin` es un hardlink al full, SHA-256 `1183b9d8ce5a78ead9334801823ec12da453d75a796c493990551f5499d151d3`. Los offsets permanecen absolutos; no hubo parseo ni duplicación de frames. No se atribuye esta vista al run full actual.
