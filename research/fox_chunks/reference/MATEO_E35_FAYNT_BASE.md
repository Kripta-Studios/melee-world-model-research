# Referencia ejecutable: Mateo E35 y Faynt 10M Base

Consulta: 2026-11-29. Solo fuentes públicas primarias y revisiones inmutables.

## Conclusión operativa

- **Mateo E35 no es hoy un checkpoint externo reproducible.** La revisión pública
  `mateo19182/melee-llm@b905644c2770c343d8b46801e06836c497eca3cd` publica la receta, el código y
  resultados del checkpoint local `own-pre-10m-b/ckpt/step-0793457`, pero no sus pesos ni un hash del
  artefacto. El árbol Git no contiene el checkpoint, `data/` está ignorado y el repositorio no tiene
  releases. Por tanto, reutilizar sus resultados primarios es válido con atribución; tratarlo como rival
  descargable o afirmar una reproducción byte a byte no lo es.
- **Faynt 10M Base sí es ejecutable y está fijado.** Usar
  `frisson-labs/Faynt-10M-Base@c2842c6622212d4c6f5bb0bd8d1f1bdb05d2c5ee`, no el alias desnudo
  `faynt`: en melee-llm este último resuelve por defecto a **10M Arena**.

## Mateo E35

| Campo | Evidencia pública |
|---|---|
| Revisión | [`b905644c2770c343d8b46801e06836c497eca3cd`](https://github.com/mateo19182/melee-llm/tree/b905644c2770c343d8b46801e06836c497eca3cd) |
| Identidad declarada | `own-pre-10m-b`, checkpoint final `step-0793457`; [informe E35 fijado](https://github.com/mateo19182/melee-llm/blob/b905644c2770c343d8b46801e06836c497eca3cd/docs/experiments/E35-own-pretrain.md) |
| Arquitectura | Parte de Faynt `10M-Base` con inicialización aleatoria; Transformer causal, contexto 256, cabezas de mando 728 + stick 85. E35 desactiva FoD y añade un código de nombre (20 códigos en la corrida) para demora/rango/resultado; [constructor y guardado](https://github.com/mateo19182/melee-llm/blob/b905644c2770c343d8b46801e06836c497eca3cd/train/own/train.py). El informe no publica el recuento exacto de parámetros de esta variante. |
| Entrenamiento final | Reinicio FP32 desde el step 180.000 de la corrida fallida; LR pico `1e-4`, warm-up 2.000, batch 32, ventanas de 256, demoras 0/12, 793.457 pasos y 6,5 B de posiciones procesadas. Son datos del autor, no reproducidos aquí. |
| Resultado primario reutilizable | En Dolphin, Fox con código Master 14: 24/24 contra CPU 9 y 19/24 contra **Faynt 10M Base**. En el panel posterior: 0/12 contra **Faynt 10M Arena**. La distinción Base/Arena está escrita en el [informe E35](https://github.com/mateo19182/melee-llm/blob/b905644c2770c343d8b46801e06836c497eca3cd/docs/experiments/E35-own-pretrain.md) y el comando Base en [`pre-dolphin.sh`](https://github.com/mateo19182/melee-llm/blob/b905644c2770c343d8b46801e06836c497eca3cd/train/own/pre-dolphin.sh). |
| Pesos/disponibilidad | No localizados en el repositorio, releases de GitHub, búsqueda de código pública ni modelos públicos del autor en Hugging Face. El propio script exige una carpeta local `vendor/Faynt-Tournament/weights/Faynt-own-pre-10m-b`. Sin pesos, dataset/manifiestos completos y logs locales citados desde `/mnt/data/...`, el resultado no es reproducible de extremo a extremo. |
| Licencia | El repositorio público no contiene `LICENSE` y la [API de GitHub declara `license: null`](https://api.github.com/repos/mateo19182/melee-llm). No atribuir MIT al código/checkpoint E35. Que el paquete Faynt de partida sea MIT no licencia automáticamente las aportaciones de E35 ni unos pesos que no se publicaron. |

Interpretación segura: E35 aporta una referencia del autor para el techo de una BC propia y para mostrar que
**19/24 fue contra Base, no contra Arena**. No aporta un artefacto que se pueda insertar en esta evaluación.

## Faynt 10M Base fijado

| Campo | Valor verificable |
|---|---|
| Repo/revisión | [`frisson-labs/Faynt-10M-Base@c2842c6622212d4c6f5bb0bd8d1f1bdb05d2c5ee`](https://huggingface.co/frisson-labs/Faynt-10M-Base/tree/c2842c6622212d4c6f5bb0bd8d1f1bdb05d2c5ee) |
| Identidad interna | `training_stage="base"`, `checkpoint_step=122064`, `model_name="Faynt-10M-Base"`; [config fijada](https://huggingface.co/frisson-labs/Faynt-10M-Base/blob/c2842c6622212d4c6f5bb0bd8d1f1bdb05d2c5ee/config.json) |
| Pesos portables | `model.safetensors`, 40.667.788 bytes, SHA-256 `dc3185fbf6f681d4ad53c449250b27c06d1a0044cc0f67d2ef5d1fca5a004dd9` |
| Checkpoint original | `checkpoint.pt`, 96.451.691 bytes, SHA-256 `5a54ea4ecfa150198180dff4d06ac4fe6ecec5d9433803cc13b527e41f41d14e`; [provenance fijada](https://huggingface.co/frisson-labs/Faynt-10M-Base/blob/c2842c6622212d4c6f5bb0bd8d1f1bdb05d2c5ee/provenance.json) |
| Arquitectura | 10.163.629 parámetros FP32; ancho 384, 5 bloques, 6 cabezas Q / 2 KV, dimensión de cabeza 64, FFN 768, RoPE, RMSNorm, SwiGLU, contexto/cache 256, 2.091 features, códec 728×85 y demora añadida 0. |
| Runtime | El repo contiene `config.json`, `modeling_faynt.py`, `configuration_faynt.py`, `faynt_native.py`, códec y contrato tensorial. Carga portable con `AutoModel.from_pretrained(..., revision=SHA, trust_remote_code=True)`. Esto prueba inferencia; jugar en Dolphin exige además un adaptador Slippi/Dolphin. Mateo publica ese adaptador en [`bot_faynt.py`](https://github.com/mateo19182/melee-llm/blob/b905644c2770c343d8b46801e06836c497eca3cd/melee_llm/bots/bot_faynt.py). |
| Licencia | Código y pesos del repo: [MIT](https://huggingface.co/frisson-labs/Faynt-10M-Base/blob/c2842c6622212d4c6f5bb0bd8d1f1bdb05d2c5ee/LICENSE). La ficha añade orientación de uso solo offline y prohíbe bots/macros en Slippi Online; usar Dolphin local/offline. |

Descarga reproducible para el runtime de Mateo (no ejecutada aquí):

```bash
hf download frisson-labs/Faynt-10M-Base \
  --revision c2842c6622212d4c6f5bb0bd8d1f1bdb05d2c5ee \
  --local-dir vendor/Faynt-Tournament/weights/Faynt-10M-Base
```

## Guardia Base/Arena para Dolphin

En la revisión fijada de melee-llm, `weights(variant)` usa `10M-Arena` cuando la variante está vacía, y el
registro del bench define `faynt` como Arena; véanse [`train/farm/faynt.py`](https://github.com/mateo19182/melee-llm/blob/b905644c2770c343d8b46801e06836c497eca3cd/train/farm/faynt.py)
y [`entrants.py`](https://github.com/mateo19182/melee-llm/blob/b905644c2770c343d8b46801e06836c497eca3cd/melee_llm/bench/entrants.py).

Usar siempre el spec explícito `faynt:10M-Base` y registrar antes de jugar:

```python
assert model.config.training_stage == "base"
assert model.config.checkpoint_step == 122064
assert model.config.provenance["model_name"] == "Faynt-10M-Base"
```

Como contraste, Arena es `frisson-labs/Faynt-10M-Arena@96929127f522c3fe3fc4721bb6fd6f0236e06888`,
`training_stage="arena"`, step 632, con `model.safetensors` SHA-256
`d3a841e6f18eb86ed86d1e94ad0ffc8decebf8dfbb26cc5e670c0fd68a5409b2`; [config Arena fijada](https://huggingface.co/frisson-labs/Faynt-10M-Arena/blob/96929127f522c3fe3fc4721bb6fd6f0236e06888/config.json).
Ambos comparten arquitectura, por lo que el nombre, la etapa y el hash —no el recuento de parámetros— son la
identidad que evita confundirlos.
