# E1 Mac: resultado de descongelar W1-L para BC

Estado: **COMPLETO, EXPLORATORIO, SÓLO TRAIN/VAL**. Los tres brazos fijados
completaron 500 pasos y evaluación sobre las mismas 24 partidas val en el Mac
mini. No se abrió ni leyó el holdout independiente; coste facturable 0 USD.

## Respuesta

**Sí, descongelar W1-L ayuda mucho frente a dejarlo congelado, pero no supera a
BC entrenado desde cero a este presupuesto.** Full finetune reduce el NLL frente
al readout frozen en los seis contrastes, con todos los IC95 % lejos de cero, y
mejora accuracy en los seis. Frente a scratch, sin embargo, botones y C-stick
son peores y stick queda estadísticamente indistinguible en NLL.

Todos los brazos usan `pilot.e1.models.BCModel`, seed 0, las primeras 128
partidas train, las primeras 24 val, 500 pasos, batch 512, AdamW, FP32/MATH y
MPS. W1-L cargó estrictamente 59/59 tensores. Delta = candidato menos baseline;
en NLL, negativo es mejor. IC95 % bootstrap emparejado por partida, 10.000
réplicas, seed 20261129.

### Full finetune W1-L frente a BC scratch

| Régimen | Campo | NLL scratch | NLL full FT | Δ NLL [IC95 %] |
|---|---|---:|---:|---:|
| I_full | buttons | 0,293096 | 0,300261 | +0,007165 [+0,005887; +0,008366] |
| I_full | stick | 1,749291 | 1,752181 | +0,002890 [-0,000016; +0,005630] |
| I_full | cstick | 0,110316 | 0,112714 | +0,002397 [+0,001760; +0,003079] |
| I_human | buttons | 0,291045 | 0,298724 | +0,007679 [+0,006335; +0,008926] |
| I_human | stick | 1,744601 | 1,747586 | +0,002985 [-0,000031; +0,005950] |
| I_human | cstick | 0,109832 | 0,112410 | +0,002578 [+0,001927; +0,003252] |

Las diferencias de accuracy full-FT menos scratch son pequeñas: botones
-0,000007/+0,000337, stick -0,005891/-0,002678 y C-stick
+0,000055/-0,000164 para I_full/I_human. Sólo la caída de stick I_full excluye
cero; los demás IC de accuracy cruzan cero.

### Full finetune frente a W1-L frozen

| Régimen | Campo | NLL frozen | NLL full FT | Δ NLL [IC95 %] |
|---|---|---:|---:|---:|
| I_full | buttons | 0,333114 | 0,300261 | -0,032852 [-0,035729; -0,030184] |
| I_full | stick | 1,853228 | 1,752181 | -0,101047 [-0,111059; -0,090477] |
| I_full | cstick | 0,132413 | 0,112714 | -0,019700 [-0,021805; -0,017723] |
| I_human | buttons | 0,333641 | 0,298724 | -0,034916 [-0,037812; -0,032206] |
| I_human | stick | 1,854912 | 1,747586 | -0,107326 [-0,116790; -0,097357] |
| I_human | cstick | 0,132354 | 0,112410 | -0,019944 [-0,022129; -0,017873] |

Full finetune mejora accuracy frente a frozen entre +0,003972 y +0,036773;
los seis IC95 % excluyen cero. La expectativa previa se cumple parcialmente:
descongelar elimina la mayor parte de la desventaja frozen, pero no hace que la
inicialización W1-L sea mejor que scratch. Una seed/alícuota no decide G1-jepa.

## Coste y ejecución

| Brazo | Entrenables | train | evaluación | total | muestras/s train |
|---|---:|---:|---:|---:|---:|
| BC scratch | 1.040.845 | 14,570 s | 4,337 s | 19,995 s | 17.570,8 |
| W1-L full FT | 1.040.845 | 14,386 s | 3,057 s | 18,310 s | 17.795,0 |
| W1-L frozen | 446.797 | 9,611 s | 3,363 s | 13,823 s | 26.636,1 |

Suma válida: 52,127 s de proceso; coste 0 USD. Se usaron como máximo cuatro
hilos, un proceso, `nice 10` y datos en CPU. No se ejecutó Dolphin ni se usaron
RTX o RunPod. `vm_stat` no mostró páginas throttled al finalizar.

## Enmienda técnica MPS

El primer intento W1-L terminó antes del paso 1 porque la sonda diagnóstica
intentaba `eigvalsh` float64 en MPS. Antes de cualquier comparación se movió
sólo esa covarianza, ya desacoplada y bajo `no_grad`, a CPU. La fórmula anterior
y la portable son exactamente iguales en CPU (`torch.equal`). Encoder, pérdida,
backward y optimizador permanecieron en MPS. Detalle y hashes en
`AMENDMENT_MPS_PROBE.md`; el intento fallido queda excluido en `result.json`.

## Integridad y reproducción

- Protocolo: SHA-256
  `054f9e94846db6fd6b799d201b0d3c9f753eb985078941f9eac361e758cb4638`.
- Manifiesto de lanzamiento: SHA-256
  `6237d42e8f659b814a9cc91b31b3f3c348710a9cf90e37a143be1d8099104770`.
- Enmienda MPS: SHA-256
  `b4e29551b4c387f87388c422d1d6d2f7d36e43f4c09eade4ec1044096c942b86`.
- Analizador: SHA-256
  `7abdbe610bdae72cd325f821db253324c8504a1333f66905144fc341ffe6fa32`.
- Resultado completo: SHA-256
  `c21306df1a30a3cb7e0a07bf5b2a3b6e90df94cdbc0492d50ab0c9b60738d615`.
- `result.json` contiene hashes de checkpoint, config, timing, evaluación y CSV
  por brazo. Los checkpoints pesados permanecen sólo en el Mac mini.

Reproducción del agregado tras copiar los directorios de run:

```powershell
python -X utf8 evidence/E1/mac_w1l_finetune_20261129/analyze.py `
  --runs-root <runs-copiados-del-Mac> `
  --out evidence/E1/mac_w1l_finetune_20261129/result.json
```
