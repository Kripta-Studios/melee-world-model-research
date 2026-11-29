# Enmienda técnica previa a la comparación: eigvalsh diagnóstico en CPU

Estado: **FIJADA DESPUÉS DEL SMOKE Y ANTES DE ENTRENAR EL PRIMER BRAZO W1-L O
COMPARAR MÉTRICAS ENTRE BRAZOS**.

El smoke BC sin checkpoint completó MPS, pero el primer intento de inicializar
W1-L se detuvo antes del paso 1: `collapse_probe` llamó
`torch.linalg.eigvalsh(cov.double())` y MPS no implementa float64. La sonda es
diagnóstica, está bajo `torch.no_grad()` y no participa en forward, backward,
pérdida, optimizador ni selección del checkpoint.

En lugar de cambiar toda la comparación a CPU se aplica una única enmienda:

```python
torch.linalg.eigvalsh(cov.detach().cpu().double())
```

Sólo la covarianza de la sonda cruza a CPU. Encoder, cabeza, pérdida y gradientes
siguen íntegramente en MPS. En CPU, un tensor fijo seed 20261129 produce
autovalores exactamente iguales (`torch.equal`) a la fórmula anterior; la salida
completa de `collapse_probe` también coincide exactamente. Prueba:
`pilot/e1/tests/test_probe_portability.py`.

- `pilot/e1/probes.py` SHA-256 tras enmienda:
  `4f4d5eb93b414e9638f055738e513dcb7e4dfeceab96a94afe15c993d527ef31`.
- Prueba SHA-256:
  `dabeb51d6ffcfe111247a625d63b87825ec7ee774099affbee0f6e0c862fad1f`.

El run MPS scratch ya terminado antes de detectar el fallo no se usa todavía;
se conservará y sólo entrará en el agregado si los dos brazos W1-L completan con
esta enmienda bajo el mismo MPS. El intento W1-L fallido queda excluido y no tiene
métricas ni pasos de entrenamiento.
