# Registro de cómputo GPU de E1

`compute_log.jsonl` es el ledger exigido por el preregistro. Una fila representa un proceso GPU observado, no una
estimación de una campaña futura. Cada fila contiene comando, inicio/fin UTC, GPU, duración o ausencia explícita de
ella, fuente (`<run>/timing.json`) y pico de VRAM.

Regeneración/upsert, desde la raíz del repositorio:

```powershell
$PY -X utf8 pilot/e1/update_compute_log.py `
  --root calibration=D:/melee-data/e1_calibration `
  --root paired_q=D:/melee-data/e1_encoder_comparison `
  --root paired_dynamics=D:/melee-data/e1_w0_direct_encoder_diag `
  --root prior_dev=D:/melee-data/e1_runs_dev `
  --root prior_smoke=D:/melee-data/e1_runs_smoke `
  --out evidence/E1/compute_log.jsonl
```

El upsert usa `run_dir` como clave estable, conserva filas y campos desconocidos existentes, y falla si encuentra
duplicados previos. Los comandos históricos sin literal conservado se marcan `reconstructed_from_config.json`; no
se presentan como la invocación literal. El inicio sale del sufijo local `YYYYMMDD-HHMMSS` del run, convertido de
`Europe/Madrid` a UTC; para procesos completos, el final suma `timing.json.total_seconds`.

## Cobertura actual

- CAL-01 q provisional: 1 proceso completo, con comando literal ya conservado en la evidencia de calibración.
- Comparación q: 6 procesos completos (3 `prereg` y 3 `prereg16_items`).
- Comparación de dinámica: no iniciada al generar este ledger; la ruta prevista está en el comando y no se crea una
  fila ficticia ni se imputa tiempo.
- Inventario previo: 22 procesos completos smoke/dev y 1 directorio parcial sin `timing.json`. El parcial queda
  separado, con duración y VRAM nulas.

La suma de tiempos que imprime el script es únicamente la de los `timing.json` descubiertos. Es un inventario
inferior de procesos observados, no una afirmación de cuota GPU acumulada exacta: pueden faltar procesos borrados,
interrumpidos sin artefacto o ejecutados fuera de estas raíces.
