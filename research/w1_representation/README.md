# Sonda de colapso W1-L

Esta carpeta cierra el punto 2 de la fase 0 de `RUTA_SOTA_TRABAJO.md` sobre los dos checkpoints de calibración ya
pagados. La medición usa 4.096 anclas comunes de validación (64 partidas por orden SHA-1, 64 frames equiespaciados
por partida), CPU y un solo hilo. La caché se abre con `numpy.memmap`; sólo se materializa un lote de 64 ventanas de
16 frames.

Comando reproducible desde la raíz del repositorio:

```powershell
python -X utf8 research/w1_representation/probe_w1_collapse.py
```

Los resultados quedan en `result.json` y las anclas exactas en `anchors.csv`. Ambos archivos y todos los pesos,
configuraciones e índices de entrada están ligados por SHA-256 dentro del resultado. La sonda usa el último endpoint
del encoder, que corresponde al frame común `f`; esto evita comparar el endpoint `f` del encoder base con el primer
endpoint (`f-12`) que devuelve el encoder de 16 frames.

Las métricas siguen las definiciones de `pilot/e1/probes.py`: fracción de energía entre muestras `f`, rango efectivo
de Roy–Vetterli, coseno medio no centrado y estadísticas de varianza dimensional. La clase es `C` si `f_H < 0,05`,
`D` si `f_H < 0,5`, y `OK` en otro caso. Esta sonda sólo decide si W1-L puede conservarse como ablación; no modifica
ningún gate ni archivos de `pilot/e1`.

## Resultado medido (2026-11-28)

| checkpoint | espacio | f entre muestras | rango efectivo | rango / 128 | coseno medio | dims muertas | clase |
|---|---:|---:|---:|---:|---:|---:|---:|
| `profile_4090_w1l_prereg_base_s0` | H | 0,869902 | 25,9829 | 0,2030 | 0,129863 | 0 | OK |
|  | Z | 0,998095 | 53,3758 | 0,4170 | 0,001327 | 0 | OK |
| `profile_4090_w1l_prereg16_items_s0` | H | 0,886285 | 22,9922 | 0,1796 | 0,113460 | 0 | OK |
|  | Z | 0,997723 | 54,0106 | 0,4220 | 0,001546 | 0 | OK |

Los dos `f_H` quedan holgadamente por encima de 0,5. Esta sonda no detecta degradación ni colapso en ninguno de
los dos pesos; por la regla de fase 0, **W1-L se conserva como ablación**. Es una conclusión geométrica sobre estos
dos checkpoints de semilla 0 y 2.000 pasos (el checkpoint base guardado corresponde al mejor paso 1.800), no una
demostración de utilidad predictiva ni una sustitución de la sonda multisemilla prevista para una puerta final.
