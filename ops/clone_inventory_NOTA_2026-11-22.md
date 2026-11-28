# Nota sobre `ops/clone_inventory.txt` (2026-11-22)

Esta nota corrige el inventario sin modificarlo. `ops/clone_inventory.txt` queda tal como se escribió en el commit `ae757ab3` (2026-11-19).

## Discrepancia

| Fuente | SHA de melee-llm | Fecha del commit | Comprobación |
|---|---|---|---|
| `ops/clone_inventory.txt`, línea 1 | `7e179081c6cbab139d860c998b1452ad3dee047c` (PR #109) | 2026-11-19T12:21:38+01:00 | Es lo que había en `main` cuando se escribió el inventario |
| Clon `sources/mateo19182__melee-llm` (`git rev-parse HEAD`, solo lectura) | `f274f930508af32498912d4583ed6040c7d196b9` (PR #111) | 2026-11-21T12:50:11+01:00 | 4 commits por delante de `7e179081`, que es su ancestro (`merge-base --is-ancestor` = 0) |
| `main` remota el 2026-11-22 (`git ls-remote`) y clon de la granja en WSL | `ef8ff4ac180722a63bc623c90b3e0f57395bb0d6` (PR #114) | 2026-11-22T11:25:28+01:00 | 6 commits por delante de `f274f930` y 10 por delante de `7e179081` |

El clon de `sources/` se actualizó después del inventario, y nadie actualizó el inventario. Por eso las citas de línea de los documentos de la ruta (`ruta_sota/04`, `09`) se refieren a `f274f930`, no a `7e179081`. De `f274f930` a `ef8ff4ac` solo cambian `train/farm/rl.py`, `train/farm/rl_eval.py`, `writeup/make_figures.py` y `writeup/yoshi-rl-1-evals.jsonl` (`git diff --stat`, 4 ficheros), es decir, nada del arnés ([04](../ruta_sota/04_ARNES_DE_JUEGO_Y_DEMORA.md) §9).

El resto de líneas del inventario no se ha vuelto a comprobar. En melee-brute el clon de `sources/` coincide con el inventario (`9662ec973b9e077ff7b0ff89d6db950f53c11653`). Ese SHA **no** es el que usa la ruta, que fija `090e54b048b7d51e82f9f6b551046c2ca8b130c7` (el de `pyproject.toml` de melee-llm, véase abajo).

## Qué SHA vale para la ruta

Lo que vale es `ops/route_lock.json` (T-02), no el inventario:

- melee-llm: `ef8ff4ac180722a63bc623c90b3e0f57395bb0d6`, clonado de nuevo en `~/projects/ai/melee-llm` (WSL2). Nunca `7e179081` (RC-3).
- melee-brute (checkout `MELEE_SIM` y dependencia git de `pyproject.toml`): `090e54b048b7d51e82f9f6b551046c2ca8b130c7`.

`sources/` sigue sirviendo solo para leer y citar. Ninguna partida se juega desde ahí.
