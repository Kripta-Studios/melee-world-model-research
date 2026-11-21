# Viabilidad independiente del coste reducido E1

Escenario autoritativo: `evidence/E1/reduced_predictability/contract.json` (campaña separada, propuesta y todavía no sellada).

- GPU observada y deduplicada: **3.60 h**.
- 30 runs principales (4.883 pasos): **36.71 h**.
- Recalibración alternativa q/W0/W1: **1.50 h** (EST proxy=base CAL).
- 60 cabezas congeladas: **7.60 h EST**; 35 controles: **4.60 h EST**.
- Reservas evaluación/bootstrap y fallos/térmica: **16.00 h**.
- Proyección completa previa a CAL alternativa: **70.01 h**.
- Margen hasta stop de 75 h: **4.99 h**; las tasas alternativas de runs principales+CAL solo pueden ser aproximadamente **25.1 %** más lentas que el proxy base antes de consumirlo (sin contar desviaciones de heads/controles).
- Límite inferior medido antes de CAL pagada (observado + cinco runs base/familia): **21.96 h**.

`freeze_encoder` evita gradientes del encoder, pero no su forward: cada cabeza vuelve a ejecutar E bajo `torch.no_grad`. Las tasas usan `timing.json.total_seconds / steps`, por lo que incluyen selección periódica en val y overhead del proceso observado.

## Admisión

**BLOQUEADA**

- reduced contract is not sealed.
- implementation gate is incomplete.
- mandatory alternative recalibration is missing.

## Incertidumbre antes de CAL alternativa

- alternative main-arm rates use base CAL until paid recalibration.
- 60 frozen heads use contract EST; no valid frozen-head CAL exists.
- 35 controls use contract EST.
- evaluation and failure/thermal terms are reserves.
- 3 ledger processes lack process_seconds: vhat_I_full_s0_20261121-142605, w0direct_prereg_s0_20261121-182314, cal01_w0s_ar_aaad20c_20261121-190625.

## Escenario original, no autoritativo para esta campaña

El recorte de 30 M del preregistro original da una cota inferior de **113.73 h** antes de heads/evaluación. Se conserva solo como diagnóstico y no debe confundirse con el contrato reducido de 4.883 pasos.
