# Auditoría del humo E1 y siguiente experimento seguro

Fecha: 2026-11-21. Estado de evidencia: **REP** para las ejecuciones descritas; las extrapolaciones se marcan **EST**.

## Qué se ejecutó

- Suite sintética: `python -X utf8 -m unittest discover -s pilot/e1/tests -v`.
  Resultado: **19/19 tests pasan** en 0,682 s. Incluye causalidad/no fuga, guardas anti-test,
  equivalencia de SIGReg con la fuente fijada y formas de todos los brazos.
- Se materializó `summary.json` desde la corrida de humo ya existente en
  `D:/melee-data/e1_runs_smoke`; no se repitió entrenamiento.
- La corrida usa 20 partidas de train, 6 de val y `anchor_stride=25`. Los brazos hicieron 300 pasos salvo BC E0b, que hizo 1.656 para igualar cómputo.

Comando de resumen:

```text
python -X utf8 pilot/e1/smoke_summary.py D:/melee-data/e1_runs_smoke --out evidence/E1/code_smoke/summary.json
```

## Evidencia principal

El corpus ampliado cumple los mínimos preregistrados: 2.199/333/1.128 partidas
(train/val/test), con 21.785.347/3.279.347/11.269.855 frames. Las comprobaciones de adaptador pasan;
por ejemplo, la alineación salto→KneeBend da `k=0` en 98,16 % de 423.910 casos y no aparecen campos
futuros o privilegiados en la observación.

El humo recorrió todos los brazos y generó checkpoints, evaluaciones e informes. Picos de VRAM: 4.170 MB
para W0-S y 5.020 MB para W1-L, por lo que ambos caben holgadamente en los 12 GB de la RTX 5070 Ti.

La señal funcional es plausible pero **no decide puertas** (una semilla, seis partidas de val y solo 300 pasos):

- W0-S frente a majority, acción en eventos: +13,36 % relativo a h=4 (IC95 del delta
  [0,0145; 0,1388]), pero +6,87 % a h=8 (IC95 [-0,0414; 0,1001]).
- q frente a marginal mejora la NLL de cada componente a h=7 y h=13 en este humo. Por ejemplo,
  stick mejora 15,17 % y 9,20 %, respectivamente. Esto solo verifica que el camino de entrenamiento e informe
  funciona; no evalúa la suma total preregistrada ni la parte de acción de G1-q.
- E1b de humo alcanza 59.477 transiciones/s (BF16, batch 4.096), por debajo de 63.370. Es diagnóstico,
  no veredicto: usó 2 repeticiones de 3 s, no las >=5 de >=30 s preregistradas, y pesos de humo.

## Riesgo de cómputo descubierto

El rendimiento medido fue 766 muestras/s para W0-S y 1.551 para W1-L. Extrapolar 50 M muestras da
**18,12 h por W0-S** y **8,95 h por W1-L** (**EST**, incluye la instrumentación del humo y por tanto debe
confirmarse con el protocolo E1-P de 2.000 pasos). Solo cinco semillas de cada uno proyectan unas 135 h-GPU,
por encima del tope total de 80 h-GPU, antes de q, BC, Vhat, ablations y evaluación. No debe iniciarse E1
confirmatorio con la receta actual sin medir y aplicar la regla preregistrada de recorte.

## Calibración posterior

La caché completa de train y val contiene 2.532 partidas. En ella el predictor q completó 2.000 pasos en GPU con batch 1.024. El tiempo medio de paso fue de 158,3 ms para esta arquitectura. W0-S y W1-L requieren sus propias mediciones para cerrar el presupuesto del plan. [Caché verificada](../cache_summary.json) · [Medición de q](../calibration/CAL01_Q.md)

## Límites

- Los resultados predictivos del humo no son confirmatorios y no deben incorporarse a un veredicto de G1.
- `summary.json` contiene rutas locales a artefactos grandes, que permanecen fuera del repositorio.
- La sonda E1-P de colapso, el barrido de lambda de SIGReg y el backend Flash siguen pendientes después del
  paso de rendimiento.
