# Auditoría de rivales

Solo se contrastan nombres, alias y huellas de modelos en metadatos de ejecuciones locales.
La falta de coincidencia en estas fuentes no demuestra que un rival sea inédito.

| Modelo | Estado | Por sha | Por nombre | Fuentes sin identidad |
|---|---|---:|---:|---:|
| gm | confirmado por sha | 1 | 0 | 2 |
| plat | sin evidencia en el alcance revisado | 0 | 0 | 2 |
| fox_d18_ditto_v4 | sin evidencia en el alcance revisado | 0 | 0 | 2 |
| fox_d18_imitation_v3 | sin evidencia en el alcance revisado | 0 | 0 | 2 |
| fox_d18_vs_yoshi_v3 | sin evidencia en el alcance revisado | 0 | 0 | 2 |

## Alcance

La auditoría se limita a estos manifiestos. Las coincidencias nominales requieren verificación antes de usar una reserva. Las coincidencias por huella requieren reclasificar al rival y buscar sustituto antes de F6.

- `fox_neutral2/cpu9_control/replays/manifest.json` · 54093cb68fef11e32544b1e80b004fc1a8327c77c83bf4d66b826cf16b631d9f
- `fox_neutral2/dolphin4/manifest.json` · 8b9c577e7d19a639b86d1bad711d5c69635116e53e9b0ca5a9bfd43b80977a40
- `fox_neutral2/official_phillip_gm4/manifest.json` · 6d84da9218916afd571032ebf2c128f5c74b69c342df19b362bbd697d9b917f6
- `fox_neutral2/replays/manifest.json` · bd9e821ac3ebf6c5b3809bb5bbbd699a3b80cee9c139fb4dcb1454fc0c536e91
- `own_fox/game/manifest_step1000.json` · 1d1fa84ff33dd99ea6ca28459f9285cb7bd95b3ee7b6bbe345ed40aa7c1acc4d
- `own_fox/game/manifest_step25300_cpu9.json` · 5ad6e5ed30d62f72d4680a31d67aa6a5e7646beab90b945b65aa8cf89bcd4119
- `own_fox/game/manifest_step5300_cpu9.json` · c19a90f87e87aa55ba6071a516c448648ffb0b697cbabe90e5195791d1240392
- `own_fox/game/replays/manifest.json` · 7e6af118ae97497bdd700060cbc0ba4b65a4cc8128e4294e4050a3c4d27e1e7e
- `own_fox/game/replays_step25300/manifest.json` · 4d9c465c0812ca8afd5d7f2f9554a0648df7d82c526b2ac556d70375f0680eda
- `own_fox/rl/run_s37003_u2048_clean/run.json` · a0868db459e15db12f85a38c12c8f22a89ac77bb42b76e9f22d0e44ffbb605a4

Se excluyen barrido vivo, repositorios externos, prerregistros sin prueba de ejecución, filas de resultados, datos cerrados, replays, historial sin manifiesto.
