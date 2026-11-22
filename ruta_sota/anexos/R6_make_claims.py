"""Genera ruta_sota/claims/R6.jsonl conforme a handoff/melee_swarm/08_EVIDENCE_SCHEMA.json. Uso: py -3 -I ruta_sota/anexos/R6_make_claims.py"""
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]
REV = "7202bf25b3d71a6fd68564e843d291297a453ec1"
BASE = f"https://github.com/Kripta-Studios/melee-world-model-research/blob/{REV}/"
D = "2026-11-22"
OUT_SHA = "85ffad82a88c8f5f7c3153a75afa6f9ea62b0ccd8a1dce82f96b9d3e99b046f9"


def ref(path, loc, rev=REV):
    return {"url": BASE + path, "revision": rev, "locator": loc, "accessed_at": D}


def wt(path, loc):
    return {"url": f"https://github.com/Kripta-Studios/melee-world-model-research/blob/main/{path}",
            "revision": "arbol-de-trabajo-sin-commit", "locator": loc, "accessed_at": D}


MEAS = {"measurement_kind": "local_check", "run_id": "R6_check_cifras_2026-11-22",
        "command": "py -3 -I -X utf8 ruta_sota/anexos/R6_check_cifras.py > ruta_sota/anexos/R6_check_cifras.out.txt",
        "exit_code": 0, "config_artifact": "ruta_sota/anexos/R6_check_cifras.py",
        "result_artifacts": [{"path": "ruta_sota/anexos/R6_check_cifras.out.txt", "sha256": OUT_SHA}],
        "environment_revision": REV + " + arbol de trabajo (Python 3.14.2, CPU)"}

C = []


def add(cid, claim, status, refs, scope, lim, nxt, basis=None, meas=None):
    row = {"claim_id": f"R6-{cid:03d}", "agent_id": "R6", "claim": claim, "status": status,
           "source_refs": refs, "scope": scope, "limitations": lim, "next_step": nxt}
    if basis:
        row["inference_basis_claim_ids"] = basis
    if meas:
        row["measurement"] = dict(MEAS, **meas)
    C.append(row)


add(1, "El contrato reducido nunca se selló para la campaña principal: CONTRACT.md dice 'PROPUESTO, NO SELLADO', contract.json tiene status PROPOSED_UNSEALED_DO_NOT_EXECUTE y no existe evidence/E1/reduced_predictability/seal.json.",
    "INSPECCIONADO_EN_CODIGO", [ref("evidence/E1/reduced_predictability/CONTRACT.md", "L3-5"),
                                ref("evidence/E1/reduced_predictability/contract.json", "status")],
    "Contrato reducido de dos encoders", ["Ausencia de seal.json comprobada solo en el árbol local"], "Firmar el cierre A (06 §2).")
add(2, "Solo hay dos sellos de fase (calibration_only en el commit 752af011, runpod_profiling en el 5552a3fd); ambos fijan CONTRACT.md 511d15f0… y contract.json 9f991ab2…, que coinciden con los ficheros actuales.",
    "INSPECCIONADO_EN_CODIGO", [ref("evidence/E1/reduced_predictability/seal_calibration.json", "files, git_commit"),
                                ref("evidence/E1/reduced_predictability/seal_runpod_profiling.json", "files, git_commit")],
    "Integridad del contrato reducido", ["Hash calculado con Get-FileHash sobre el árbol de trabajo"], "Citar estos hashes en closure.json.")
add(3, "La proyección prudente de 77,535 h = 5,458 + 19,535 + 44,541 + 8, frente al stop de 75 h y el tope de 80 h; la puntual es 64,677 h; admitted=false.",
    "REPRODUCIDO", [ref("evidence/E1/reduced_predictability/VALIDATION_COST_PROJECTION.json", "gate")],
    "Regla de parada del contrato reducido", ["Comprobación aritmética, no nueva medición"], "Texto del cierre A.",
    meas={"metric": "prudent_total_hours", "value": 77.535, "unit": "h", "seed": None})
add(4, "El factor prudente 1,2510548 no figura en CONTRACT.md ni es una incertidumbre medida: es alternative_rate_slowdown_headroom_fraction de cost_viability.py (margen hasta 75 h / horas proxy alternativas, con tasas del portátil antes de recalibrar).",
    "INSPECCIONADO_EN_CODIGO", [ref("pilot/e1/cost_viability.py", "L164-166"),
                                ref("evidence/E1/calibration/cost_viability.json", "alternative_rate_slowdown_headroom_fraction"),
                                ref("evidence/E1/reduced_predictability/VALIDATION_COST_PROJECTION.md", "L11")],
    "Interpretación de la parada", ["El contrato no define si el stop se aplica a la puntual o a la prudente"], "Declararlo en el cierre; R7 fija la convención de la fase 1.")
add(5, "La validación de W0-S-AR principal supone 23,953 de 35,603 h de validación puntual (67,3 %).",
    "REPRODUCIDO", [ref("evidence/E1/reduced_predictability/VALIDATION_COST_PROJECTION.json", "validation.main_hours")],
    "Origen del exceso de coste", ["Extrapolación de 2 partidas"], "Justifica excluir W0-S-AR de la fase 1.",
    meas={"metric": "w0_validation_share", "value": 0.673, "unit": "fracción", "seed": None})
add(6, "compute_log.jsonl (63 filas, 5,1454 h) no contiene los procesos del pod 4090 ni la evaluación exploratoria local de 246,85 s, aunque CONTRACT.md exige contar todo proceso GPU; el observado conciliado sería 5,5271 h EST.",
    "REPRODUCIDO", [ref("evidence/E1/compute_log.jsonl", "todas las filas"),
                    ref("evidence/E1/reduced_predictability/CONTRACT.md", "L123-125")],
    "Ledger de E1", ["Búsqueda por cadena en command/run_dir"], "Crear compute_ledger_reconciliation.json al aprobar A.",
    meas={"metric": "ledger_hours", "value": 5.1454, "unit": "h", "seed": None})
add(7, "calibration.json sigue en awaiting_alternative_recalibration con rates vacío; cost_viability.json bloqueaba la admisión por 'reduced contract is not sealed', 'implementation gate is incomplete' y 'mandatory alternative recalibration is missing'.",
    "INSPECCIONADO_EN_CODIGO", [ref("evidence/E1/reduced_predictability/calibration.json", "status"),
                                ref("evidence/E1/calibration/cost_viability.json", "admission.reasons")],
    "Admisión de la campaña", ["Los motivos se generaron antes de la recalibración"], "Mencionarlo en el cierre.")
add(8, "El preregistro está intacto: los blobs de EXPERIMENT_PLAN.md, preregistration.json y eval_schedule.csv en HEAD y en a68d52d coinciden con preregistration.sha256.",
    "INSPECCIONADO_EN_CODIGO", [ref("evidence/E1/preregistration.sha256", "3 líneas")],
    "Integridad del preregistro", ["Verificado sobre blobs de git (LF), no sobre el árbol en CRLF"], "AMEND-01 se encadena a estos hashes.")
add(9, "q tiene cabezas directas a h ∈ {1,7,13,19}, así que D=18 (h=19) ya está soportado.",
    "INSPECCIONADO_EN_CODIGO", [ref("pilot/e1/models.py", "L424"), ref("pilot/e1/e1common.py", "L56")],
    "Especificación de q", [], "R2 lo confirma.")
add(10, "eval_direct no admite la variante present_q (filtra a oracle_u/persist_u/shuffled_u/unk_opp/present_persist): el predictor directo con muestras de q no está implementado.",
    "INSPECCIONADO_EN_CODIGO", [ref("pilot/e1/evaluate.py", "L36, L127, L356")],
    "Predictor del presente de la fase 1", [], "Fase cero, punto 2 (06 §4.3).")
add(11, "--data-frac conserva las muestras vistas; un q al 10 % o al 30 % cuesta lo mismo que al 100 %. Es falso que la fila de curva de datos de RUTA_SOTA_TRABAJO.md L37 cueste menos.",
    "INSPECCIONADO_EN_CODIGO", [ref("evidence/E1/preregistration.json", "hiperparametros_fijos.pasos.fracciones_10_30"),
                                ref("pilot/e1/README.md", "L75"), wt("RUTA_SOTA_TRABAJO.md", "L37")],
    "Coste de la curva de datos", [], "Presupuestar F1-QC con 1,834 h EST.")
add(12, "La apertura de la reserva es única y bloquea entrenamientos posteriores (train.py tras independent_test_opening.json).",
    "INSPECCIONADO_EN_CODIGO", [ref("pilot/e1/README.md", "L137-139")],
    "Planificación de la apertura", ["Documentado en README; no se leyó el código de bloqueo ni se ejecutó"], "Ordenar la apertura después de la fase 4 (backlog B-7).")
add(13, "b-exacto usa mandos del rival muestreados de q, y DECISION fija que si G1-q falla E3 no se ejecuta; es falso que b-exacto no dependa de q aprendido (RUTA_SOTA_TRABAJO.md L45).",
    "INSPECCIONADO_EN_CODIGO", [wt("RUTA_SOTA_HALLAZGOS.md", "L49"), wt("RUTA_SOTA_TRABAJO.md", "L45"),
                                ref("decision/DECISION.md", "L89")],
    "Consecuencia de fallo de G1-q", [], "La enmienda AMEND-01 debe cambiar la consecuencia explícitamente.")
add(14, "(Segunda pasada: se resuelve con la cabeza q-act de R2, C-7.) La puerta de fase 1 de la ruta ('q cubre más que el 15,86 % al riesgo del 1,48 %') compara la cobertura de un modelo de mandos con la de una tabla de acciones, con umbrales de val completo y otra unidad de muestreo (frames frente a anclas); no puede adoptarse literalmente.",
    "INFERENCIA", [ref("evidence/E1/predictability_reliability/RELIABILITY.md", "Alcance"),
                   ref("evidence/E1/preregistration.json", "L141, L165"), wt("RUTA_SOTA_TRABAJO.md", "L43")],
    "Enmienda de G1-q", ["Depende de que el predictor (R3) produzca la acción del rival"], "Adoptar (ii-a)/(ii-b) de 06 §3.3.",
    basis=["R6-009", "R6-010"])
add(15, "La enmienda 'propuesta en PENDIENTE.md' era leer G1-q (ii) en frames comprometidos, no comparar riesgo y cobertura con la tabla; E0c pedía hacerla antes de entrenar E1, y ya existen 15 ejecuciones de calibración y perfilado.",
    "INSPECCIONADO_EN_CODIGO", [ref("PENDIENTE.md", "L22"), ref("evidence/E0/predictability/PREDICTABILITY.md", "L67-72"),
                                wt("RUTA_SOTA_HALLAZGOS.md", "L60")],
    "Historia de la enmienda", [], "Declaración de resultados conocidos (06 §3.5).")
add(16, "Propuesta AMEND-01 (segunda pasada, RES-4/C-7): (i) NLL con el q-ctrl de q_route, con la desviación declarada frente a q.json (opción F1-Q0); (ii-a) cobertura selectiva de la acción del rival con la cabeza q-act, τ calibrado en V_a (163 partidas) y evaluado en V_b (170) con margen de riesgo de 0,005; (ii-b) error de q-act en la zona de decisión frente al mejor suelo; el predictor directo + q-seq, solo como secundaria; confirmatoria solo en la apertura única de la reserva; si falla, solo los brazos sin q aprendido (b-exacto-persist, b-exacto-imitación, a, a', d).",
    "PROPUESTA", [ref("evidence/E1/PREREGISTRATION.md", "L21"), ref("evidence/E1/preregistration.json", "L358, L365-420"),
                  wt("ruta_sota/02_MODELO_DEL_RIVAL_Q.md", "§3.2, §6.2")],
    "BORRADOR pendiente de aprobación del usuario", ["El margen de 0,005 se eligió conociendo el riesgo de 1,48 % de la tabla", "q-act no existe todavía"], "El usuario firma B antes de cualquier entrenamiento de q.")
add(17, "Propuesta de contrato de la fase 1 (segunda pasada): q_route ×5, predictor directo ×5 a 48.828 × 1.024, curva q_route al 10/30 % ×5 semillas, 2 perfiles obligatorios y F1-Q0 opcional; reserva sellada; presupuesto canónico de R7 (15,79 h prudentes en la 4090) más el sobrecoste x de q_route; paradas de fase de 22 h (proyección) y 25 h (tope) y 80 h globales; opción R con tope de 25 USD; la opción L exige paradas locales propias.",
    "PROPUESTA", [wt("ruta_sota/07_EVALUADOR_Y_PRESUPUESTO.md", "§5.1"), ref("evidence/E1/reduced_predictability/VALIDATION_COST_PROJECTION.md", "tabla de perfiles")],
    "BORRADOR; supuesto sobre R3 para el predictor", ["Ni el predictor ni q_route están perfilados"], "Reproyectar tras F1-PROF-P y F1-PROF-Q.")
add(18, "q a 50 M en la 4090 cuesta 1.100,2 s por run (18,34 min), 1,528 h las cinco semillas, con total_seconds 45,064 s/2.000 pasos; la cifra de RUTA_SOTA_TRABAJO.md es aritméticamente correcta.",
    "REPRODUCIDO", [ref("evidence/E1/reduced_predictability/VALIDATION_COST_PROJECTION.md", "L17")],
    "EST de coste de F1-Q", ["Si --no-eval excluye la val-loss periódica, el coste está infraestimado"], "Medir en la fase 1.",
    meas={"metric": "q_50M_5seeds_hours", "value": 1.528, "unit": "h", "seed": None})
add(19, "No se puede determinar con el repositorio si la parada por cómputo precedió a la lectura de las métricas exploratorias: se publicaron en el mismo commit d7d544d y los JSON no tienen marca de tiempo.",
    "DESCONOCIDO", [ref("evidence/E1/reduced_predictability/cal_checkpoint_exploratory/result.json", "sin timestamps")],
    "Orden temporal", [], "No afecta al cierre: la admisión ya fallaba por la falta de sello.")

add(20, "La ejecución del contrato de la fase 1 queda condicionada a que A1 (presente exacto del simulador sin piezas aprendidas) muestre efecto frente a own=1; la opción inversa (fase 1 antes de A0/A1, sin ISO ni Linux) se documenta como decisión del usuario.",
    "PROPUESTA", [wt("ruta_sota/10_REVISION_CRITICA.md", "§4"), wt("ruta_sota/_RESOLUCIONES_COORDINADOR.md", "RES-1")],
    "Orden de la ruta", ["El criterio de A1 aún no tiene preregistro propio, así que la cláusula no puede sellarse con un umbral concreto"], "Preregistrar A1 y citar su hash en el contrato C.")
add(21, "Ninguna q derivada de políticas publicadas (Faynt, MIMIC, Phillip/slippi-ai, HAL) se evalúa como independiente en G1-q ni en G-F1: se entrenaron con volcados de ranked de la misma fuente que el corpus propio.",
    "PROPUESTA", [wt("ruta_sota/02_MODELO_DEL_RIVAL_Q.md", "§9.1, §9.4"), wt("ruta_sota/_RESOLUCIONES_COORDINADOR.md", "RC-9")],
    "Independencia de la evaluación de q", ["La contaminación es INFERIDA por fuente común; no se ha verificado la lista de partidas de train de esas políticas"], "Etiquetar cualquier comparación con ellas como descriptiva.")
add(22, "Cerrar el contrato reducido en lugar de reproyectarlo con validación focal, y congelar el encoder base, son decisiones tomadas conociendo ya la comparación exploratoria de semilla 0, que favorecía descriptivamente al base; PENDIENTE.md L36 pedía no usarla para seleccionar encoder ni alterar el contrato. Se declara en el cierre.",
    "INSPECCIONADO_EN_CODIGO", [ref("PENDIENTE.md", "L36"), ref("evidence/E1/reduced_predictability/VALIDATION_COST_PROJECTION.md", "L69-74"),
                                ref("evidence/E1/reduced_predictability/cal_checkpoint_exploratory/README.md", "Resultado")],
    "C-16", ["La motivación declarada es el coste y el cambio de pregunta, no se puede descartar influencia"], "Incluido en CLOSURE_NOT_EXECUTED.md (06 §2.1).")
add(23, "V_a (bucket val < 0,6515) tiene 163 partidas y V_b 170; de las 24 partidas exploratorias, 11 caen en V_a y 13 en V_b (medido por R2 sobre index.json, solo val).",
    "DOCUMENTADO_POR_AUTOR", [wt("ruta_sota/anexos/R2_comprobacion_val_fracciones_coste.txt", "val_A_bucket_lt_0_6515, val_B")],
    "Tamaños de la partición de val", ["Medido por R2; R6 no abrió index.json"], "Fijar las listas en val_halves.json antes del sello.")
add(24, "Los 5,59 h de diferencia entre la proyección prudente de la primera pasada de 06 (21,38 h) y la de R7 (15,79 h) se reparten así: +3,61 h del predictor (tasa de W0-S-AR frente al cociente 2,26 ×2), +2,75 h de la evaluación (evaluador W0-AR frente al evaluador nuevo), −1,53 h de la curva (3 frente a 5 semillas), +0,16 h de los perfiles y +0,59 h de las reservas. La cifra de 06 queda como escenario de estrés.",
    "INFERENCIA", [wt("ruta_sota/07_EVALUADOR_Y_PRESUPUESTO.md", "§5.1"), wt("ruta_sota/06_ENMIENDAS_Y_CONTRATO_FASE1_BORRADOR.md", "§4.7")],
    "RES-10", ["Ninguna de las dos tasas del predictor está medida"], "Sustituir ambas por el perfil F1-PROF-P.", basis=["R6-018"])
add(25, "Con x = 0 y S1 = 22 h, el predictor directo cabe sin recortes si su perfil de 2.000 pasos tarda ≤ 293 s, y recortando la curva entera si tarda ≤ 368 s; coste prudente con reintento ≈ 0,0509·t h.",
    "INFERENCIA", [wt("ruta_sota/07_EVALUADOR_Y_PRESUPUESTO.md", "§5.1")],
    "Umbral de reproyección de la fase 1", ["EST lineal; ignora el sobrecoste de las cabezas de q_route"], "Comparar con el perfil F1-PROF-P.", basis=["R6-024"])
out = ROOT / "ruta_sota" / "claims" / "R6.jsonl"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in C), encoding="utf-8")
print(len(C), "claims ->", out)
