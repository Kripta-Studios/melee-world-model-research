# Contrato upstream verificado

Contrato leído en el `main` público de `mateo19182/melee-llm`, cuyo HEAD era
`b905644c2770c343d8b46801e06836c497eca3cd` el 29 de noviembre de 2026.

## Superficie necesaria

1. `melee_llm/bench/entrants.py`: `registry()` es el registro que consume el
   scheduler. El candidato debe ser un `Entrant` activo con un `spec` que el
   runner entienda.
2. `melee_llm/players.py`: `KINDS` resuelve el prefijo del spec a una clase
   `Agent`. Se añade `neutral2 -> melee_llm.bots:Neutral2`.
3. `melee_llm/bots/__init__.py`: la clase principal hereda `Faynt`, conserva su
   venv, cwd, parsing de modelo/configuración y cambia únicamente el nombre del
   módulo hijo a `neutral2`.
4. `melee_llm/bots/server.py`: el proceso hijo importa `bot_<kind>`. Por ello el
   código de la política vive en `bot_neutral2.py`, junto a `bot_faynt.py`, y se
   ejecuta dentro del entorno Faynt existente.
5. `melee_llm/bots/bot_faynt.py`: el baseline genera una muestra con su único
   `model.step`, avanza el cache una vez y aplica el mando. El parche extrae un
   hook cuyo valor por defecto es exactamente ese tensor muestreado. Neutral2
   solo sobrescribe el hook y vuelve a decodificar el controller head desde el
   mismo hidden state.

## Semilla

El spec oficial del registro es `neutral2`, sin semilla explícita. La clase
hereda `Faynt.init_config()`, que produce `{"model": "10M-Arena"}`. En el hijo,
el generador oficial se inicializa con `cfg.get("seed") or 0`; por tanto el
valor efectivo por defecto sigue siendo `0`. Si una invocación local proporciona
`seed=N` como configuración del agente, el valor se reenvía sin transformarlo.

La prueba `test_seed_zero_semantics_are_inherited_from_official_faynt` fija
ambos aspectos. No hay una semilla privada, aleatoria o dependiente de rutas.

## Baseline y aislamiento

`Faynt` continúa usando la propuesta de temperatura 1 sin ninguna comparación
ni segunda decodificación. La prueba
`test_faynt_baseline_hook_returns_the_unmodified_sample` comprueba el hook y su
conexión en el wrapper. El participante nuevo tiene id/spec propios, por lo que
sus resultados no se resuelven como el entrant histórico `faynt`.
