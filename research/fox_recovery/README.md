# Fox recovery: selector ligero con abstención

Estado offline: **PASS como candidato jugable**, no como prueba causal de mejora.

Se ajustó en el Mac mini un logistic ridge pequeño con 80.621 ejemplos de 20 partidas train Fox-Fox. El contrato
temporal es `estado/features ≤ F → mando u(F+1) → pérdida de stock en (F,F+60]`; cada partida se procesa por
separado y ninguna etiqueta cruza su final. No se abrió test ni la reserva independiente.

Acciones observacionales:

- `stay`: `|joy_x(F+1)| ≤ 16`;
- `inward`: stick hacia el centro con magnitud ≥ 24;
- el resto no se usa para ajustar el contraste.

Features causales y reproducibles en vivo: `abs(x)`, `y`, diferencias de posición de un frame, saltos, porcentaje,
acción actual y `joy_y(F)`. El modelo incluye interacciones con la clase de mando. Solo recomienda en una celda
geométrica con al menos 30 ejemplos train de cada acción y diferencia de riesgo ≥ 0,05; en cualquier otro caso se
abstiene y devuelve la propuesta de Faynt sin copiarla ni modificarla.

## Validación por partida

Sobre seis partidas val, con macro-promedio igual por partida:

- AUC: 0,8670 (guardia manual: 0,6756).
- Brier: 0,04081 (guardia: 0,04906).
- Log-loss: 0,15667 (guardia: 0,19415).
- Brier mejor que la guardia en 5/6 partidas.
- Cobertura elegible agregada: 27,87 %.
- Intervención media por partida frente a la acción observada: 8,08 %.

Validación ampliada posterior, con los mismos `weights_v2` congelados y 64 partidas val elegidas por
`sha256(sha1)`:

- 625.176 frames; cero train/test dentro del compacto de evaluación.
- AUC macro: 0,8338 (guardia: 0,6435).
- Brier macro: 0,04740 (guardia: 0,05298), mejor en 60/64 partidas.
- Cobertura media por partida: 22,87 %; intervención observacional media: 7,36 %.

Los agregados ponderados por frames se conservan en `result_v2.json` y `expanded_result_v2.json` solo como
descriptivos; la puerta usa AUC macro por partida y victorias Brier por partida. AUC usa rangos medios en empates,
por lo que una guardia constante vale 0,5.

## Traducción al candidato

`selector.py::RecoverySelector` recibe el `Game` causal, el mando `float32[13]` propuesto por Faynt y el id del
stream. Fuera de soporte es passthrough exacto. Si interviene, conserva los otros 12 componentes y cambia solo
`main_x`: 0,5 para stay; 0 o 1 hacia el centro para inward. Se engancha después de `self.step(...)` y antes de
`queue/press`, con `reset(stream_id)` al iniciar partida. Las propuestas que no son stay/inward se abstienen porque
no pertenecen al contraste offline. El wrapper aislado se activa solo con `tactical=recovery`.

Esto sigue siendo una asociación condicional aprendida de política observacional: no identifica el efecto causal de
cambiar el mando. El siguiente ensayo debe ser un head-to-head separado y emparejado contra el mismo Faynt sin
selector; no se mezcla con la partida top-1 que ya ocupa la prioridad de granja.

## Head-to-head jugable congelado

La cohorte preregistrada se ejecutó en CPU nativa del Mac mini con `weights_v2` sin reajuste: seeds 13000–13047,
48 lanes, un worker, BF/FD y puertos equilibrados, UCF activo, temperatura Faynt por defecto y `--no-graph`.
El preflight verificó el hash del modelo contra `route_lock` y congeló argv y hashes antes del primer juego.

- Resultado: 24–24, score 0,500 y margen de stocks +0,167 por partida (ocho stocks en total).
- Por estrato BF/P1, BF/P2, FD/P1 y FD/P2 hubo exactamente 12 partidas; se registraron dos timeouts.
- 829.572 frames en 533,63 s (1.560 frames/s).
- El selector consideró 132.003 frames, intervino en 1.516 (1,148 % de considerados; 0,183 % de todos los
  frames) y se abstuvo en 806.408 (97,208 % de frames).

Conclusión: **sin evidencia de ventaja jugable frente al fallback** en esta cohorte. El margen de stocks pequeño no
compensa el empate exacto en victorias. El 0,183 % online usa todos los frames como denominador, mientras el 7,36 %
offline se midió sobre anclas de recuperación con acciones observadas soportadas, por lo que su cociente no es una
comparación válida. Incluso dentro de los 132.003 frames considerados online, solo se intervino en 1,148 %; esta
diferencia es descriptiva porque la política de propuestas y la distribución también cambian. Esto no invalida la
predicción offline, pero muestra escaso solapamiento operativo entre soporte, gating y propuestas reales de Faynt.
Recovery no debe desplazar al fallback ni al candidato top-1 sin un rediseño del contraste sobre propuestas de la
política en vivo y una nueva cohorte preregistrada.

## Artefactos

- `model.py`: extracción temporal, logistic ridge, soporte, métricas y abstención.
- `train_eval.py`: ajuste train y validación macro por partida.
- `weights_v2.npz`: pesos corregidos (estado F, acción F+1, diferencias observables) para runtime.
- `weights_pilot.npz`: piloto anterior preservado; no usar en runtime.
- `selector.py`: runtime ligero.
- `result_v2.json`: validación inicial corregida de seis partidas.
- `expanded_result_v2.json`: validación congelada de 64 partidas.
- `head_to_head/preflight.json`: protocolo, argv y hashes congelados antes de la cohorte.
- `head_to_head/results.jsonl`: 48 resultados raw; `recovery_metrics.json`: telemetría raw del selector.
- `head_to_head/summary.json`: score equilibrado por escenario/puerto unido a la telemetría.
- `result_pilot.json` / `weights_pilot.npz`: piloto temporalmente desalineado preservado solo como historial; no usar.
- `test_model.py`: contrato temporal, AUC con empates, estabilidad y mutación restringida.
