# Estado de implementación de la enmienda reducida

Estado: **implementado, pendiente de snapshot, pruebas finales y sello de ejecución**. Este documento no modifica
el contrato científico congelado en el commit `6924286` y no autoriza por sí solo ningún proceso GPU.

## Soporte añadido

- `prereg16+items` está habilitado para q, W0-S-AR, W1-L y cabezas congeladas BC/q/Vhat.
- Configuraciones reducidas base/alternativa: `w0s_ar_reduced.json`, `w0s_ar_prereg16.json`,
  `w1l_reduced.json`, `w1l_prereg16.json`, `head_frozen_reduced.json` y `head_frozen_prereg16.json`.
- La carga de encoders congelados es estricta y el brazo alternativo exige el sidecar alineado.
- W0/W1 registran clase action directa y NLL en h=4/8, conservando OTHER/UNK antes de cualquier fallback de
  reconstrucción.

## Semántica causal fijada

**W0-S-AR alternativo.** W0 no tiene cabeza para predecir items. En cada fila predicha que se realimenta se ponen
a cero los 28 valores de los cuatro slots de proyectil. Nunca se leen proyectiles futuros reales; el sidecar solo
aporta los proyectiles de la historia observada inicial.

**W1-L alternativo.** Los cuatro `z` iniciales se obtienen de los prefijos causales que terminan en los frames
4/8/12/16 de la historia H=16. Cada target observado posterior se codifica con una ventana causal móvil H=16
terminada en ese endpoint. El rollout predictivo consume únicamente los `z` de historia y los mandos; no recibe
estados ni proyectiles futuros observados.

## Puertas antes de GPU

1. Suite CPU focal verde para formas, causalidad, rollout W0, targets móviles W1, SIGReg/ar_blocks, pasos finitos,
   sidecar y carga congelada estricta.
2. Snapshot reproducible construido con `snapshot_files.json` y verificado byte a byte.
3. `seal.json` con hashes de contrato, este estado, plan, calibración/budget, configs, fuentes, runner y snapshot.
4. Para la recalibración local: perfil exacto `local-windows-calibration-v1`, plan y presupuesto de fase sellados,
   tope de fase 1,90 h y stops globales 75/80 h. Después se crea una calibración agregada nueva y otro sello para
   la campaña principal.

No se permite test/holdout, BF16, cambio de batch/objetivo, reintento por resultado ni lanzamiento antes del sello.
