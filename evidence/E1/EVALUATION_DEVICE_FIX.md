# Corrección posterior al snapshot: evaluación CPU/CUDA

La evaluación oficial puede mantener `data.Block` en CPU y ejecutar el modelo en CUDA. El microperfil detectó
dos fallos de dispositivo antes de producir resultados:

- W1: `evaluate.py` llamaba `DT.persp(new_cuda, sp_cpu)` y `torch.where` rechazaba la máscara CPU.
- W0 `present_q`: el generador se construía en el dispositivo de `Block` (CPU) y se usaba para muestrear logits
  CUDA.

La corrección mueve solo la máscara de perspectiva al dispositivo del tensor transformado y crea el generador en
el dispositivo real del modelo. No modifica partidas, anclas, objetivos, seeds, variantes, métricas ni umbrales.

Esta corrección **no altera ni resella** el snapshot RunPod ya ejecutado. Toda evaluación local futura de W0/W1
debe usar este checkout corregido. Antes de una nueva evaluación remota se debe construir y autorizar un snapshot
nuevo que incluya `pilot/e1/data.py` y `pilot/e1/evaluate.py` corregidos.

Regresión: `pilot/e1/tests/test_device_alignment.py`. La ruta CPU se ejecuta siempre; la ruta CUDA se habilita con
`E1_RUN_GPU_REGRESSION=1` cuando no compita con una campaña CAL activa.
