# CAL-01 W0-S-AR / W1-L: preflight cerrado, GPU no iniciada

CAL-01 quedó preparada pero pausada antes de gastar GPU. Las seis comparaciones q y las seis de dinámica corta
terminaron; el intento técnico de dinámica abortado a 100/300 pasos se conserva en el ledger y no cuenta entre las
seis finales. Después se ordenó esperar la adjudicación del usuario sobre el acceso de solo metadatos a NPZ de
test. Por tanto, **no existe ningún run CAL-01 nuevo de W0-S-AR ni W1-L**.

La caché verificada `D:/melee-data/cache/e1_v1_trval` contiene exclusivamente 2.199 partidas train y 333 val,
24.753.258 filas, índice contiguo, cero test y `contains_test=false`. Los comandos preparados fijan 2.000 pasos,
batch 1.024, FP32, MATH, TF32 apagado, `--data-device cpu` y `--no-eval`; están guardados literalmente en el JSON
adjunto. En el momento de la pausa había 12,18 GiB de RAM, 9.002 MiB de VRAM y 88,41 GiB libres en D:, pero la GPU
seguía a 86 °C, así que tampoco estaba térmicamente lista para una medición REP comparable.

El ledger regenerado contiene 37 filas, 35 procesos completos y 1,583 h observadas con `timing.json`; es una cota
inferior, no la cuota exacta. La proyección disponible sigue siendo parcial: W0-S-AR ≈18,12 h/50 M y W1-L ≈8,95 h
desde humo, y q ≈2,15 h/50 M desde CAL-01 de caché completa. Cinco semillas de cada uno de esos tres brazos suman
≈146,12 h. Esto advierte que hará falta aplicar la regla de recorte, pero **no es una puerta ni una decisión final**:
W0-S-AR/W1-L aún necesitan sus mediciones de 2.000 pasos sobre caché completa y condiciones térmicas estables.

Fuente estructurada: `CAL01_W0_W1_PREFLIGHT.json`. Ledger: `evidence/E1/compute_log.jsonl`.
