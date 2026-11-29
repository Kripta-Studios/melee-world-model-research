# Neutral2: paquete para el operador de Melee Bench

Este directorio contiene un parche autocontenido para registrar `neutral2` en
el Melee Bench oficial. La base exacta es
`mateo19182/melee-llm@b905644c2770c343d8b46801e06836c497eca3cd`.

El parche no depende de este repositorio en tiempo de ejecución. No contiene
rutas privadas, telemetría, pesos ni instaladores ad hoc. Añade el participante
al registro oficial, lo hace resoluble por `players.py` y ejecuta la política en
el entorno Faynt que ya prepara upstream.

## Aplicación local

Desde un checkout limpio del commit base:

```sh
git rev-parse HEAD
# b905644c2770c343d8b46801e06836c497eca3cd

git apply --check /ruta/0001-feat-add-neutral2-bench-entrant.patch
git apply /ruta/0001-feat-add-neutral2-bench-entrant.patch

uv run pytest tests/test_neutral2.py tests/test_bench.py -q
uv run python -m melee_llm.bench entrants | grep -F neutral2
```

La ejecución de una partida usa el contrato normal del operador:

```sh
uv run -m melee_llm.match --iso ~/melee.iso \
  --p1 neutral2 --char1 FOX --p2 faynt --char2 FOX --mode fast
```

El scheduler oficial puede puntuarlo porque el registro lo declara `active`,
categoría `learned`, pista `both` y spec `neutral2`.

## Integridad

- Parche: `0001-feat-add-neutral2-bench-entrant.patch`
- SHA-256: `ad01fc57f1683bb2b9f5b4ccf0c1a7ce3bd78b67999a108d4eef5acccfc6c487`
- Commit local de origen: `ff70a7bdf100b91292940acfc3b6be409919bb5f`
- Autor y committer: `Kripta-Studios <Kripta-Studios@users.noreply.github.com>`

La evidencia de aplicación y pruebas está en `verification.json`. El contrato
investigado está resumido en `UPSTREAM_CONTRACT.md`.

## Evidencia reutilizada, no empaquetada

La entrega enlaza los artefactos existentes sin copiarlos dentro del runtime:

- [`dolphin_adapter_parity.json`](../../research/fox_neutral2/dolphin_adapter_parity.json):
  paridad del wrapper con pesos reales, incluida abstención exacta y aplicación
  positiva del selector.
- [`dolphin4/manifest.json`](../../research/fox_neutral2/dolphin4/manifest.json):
  bloque local de cuatro partidas en Dolphin y sus hashes efectivos.
- [`confirm192/summary.json`](../../research/fox_neutral2/confirm192/summary.json):
  confirmación simulada congelada usada para seleccionar el candidato.

Estos ficheros son evidencia de investigación, no dependencias del participante
oficial. El operador solo necesita el parche y las dependencias upstream.

## Equivalencia del entregable

[`EQUIVALENCE.md`](EQUIVALENCE.md) documenta la comparación sin partidas entre
el adaptador evaluado y el participante público. Con pesos reales, CPU y un
hilo, coinciden exactamente las acciones físicas, el RNG y todos los tensores
del KV-cache en abstenciones, una intervención positiva y su continuación. La
evidencia machine-readable está en `real_weight_equivalence.json`.

`patch_autocrlf_verification.json` confirma además que un checkout con
`core.autocrlf=true` conserva el SHA-256 exacto del parche gracias a la regla
binaria de `.gitattributes`.
