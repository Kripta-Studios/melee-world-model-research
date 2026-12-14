# Revisión crítica del plan SOTA Melee

**Veredicto: aprobación condicionada a una revisión importante antes de implementar.**

El plan de Fable contiene una investigación científicamente defendible y una ruta razonable hacia un bot competitivo. Tiene, además, una virtud poco frecuente en este tipo de proyectos: incluye adversarios experimentales capaces de refutar la hipótesis del investigador principal.

Sin embargo, **todavía no se lo entregaría a un agente autónomo de implementación**. Hay contradicciones en la definición de los experimentos confirmatorios, problemas de causalidad en el arnés propuesto, incompatibilidades con las interfaces existentes y pruebas que podrían aprobar una implementación incorrecta o rechazar una correcta.

Mi recomendación principal es cambiar el orden de inversión. El primer objetivo debería ser averiguar cuánto recuperan una política directamente adaptada, una dinámica estructurada y los oráculos de simulación. El rescate del encoder JEPA debe avanzar en paralelo, incorporando los nuevos resultados de Push-T.

La lectura de Push-T cambia sustancialmente mi recomendación de la ronda anterior.

## Alcance de la auditoría

He leído íntegramente los once documentos, que suman 2.314 líneas, el resumen de Fable, las dos rondas anteriores de Astra y los materiales pertinentes de `swarm_pusht/`. He contrastado las afirmaciones con los repositorios locales, los datos disponibles, los checkpoints publicados y las fuentes externas pertinentes.

**Última comprobación de Push-T: 12 de diciembre de 2026, 21:02 UTC.**

Desde las 19:52 han aparecido resultados importantes que el plan todavía no recoge.

| Resultado nuevo | Consecuencia para Melee |
|---|---|
| `PERMANENCIA`: inversión de 95,77 y 95,23 pp en la información conservada | Prioridad máxima a comprobar si JEPA descarta las variables rápidas por su menor permanencia temporal |
| `VARIANTES`: la inversa recupera el orden, pero no mejora el control | Separar legibilidad inversa, predicción causal y utilidad de control |
| `ARMONICOS`: 111/120 frente a 82/120 | Promover una dinámica con estructura geométrica explícita y residuo aprendido |
| Gimnasio externo: 338/384 frente a 198/384 | Añadir pruebas fuera de la distribución de demostraciones antes de seleccionar modelos |
| Explotación por CEM: exceso de optimismo +0,03838, IC95 [0,02314, 0,06174] | Introducir evaluación cruzada entre consumidores y predictores independientes |
| Predictor compacto denso: 18/120 frente a 82/120 | Retirar la compresión 10× del camino principal |

He trabajado en modo de solo lectura. No he modificado los repositorios, abierto el test sellado, lanzado entrenamientos, intervenido en el barrido ni tocado los procesos de Push-T.

El acceso directo a la distribución WSL ha devuelto `E_ACCESSDENIED`. Para el barrido activo utilizo las últimas cifras que has proporcionado, contrastadas con el código que las genera. Tampoco he podido obtener una instantánea nueva de la API oficial de Melee Bench.

### Convenciones de rutas

Uso las abreviaturas del propio plan y añado las de Push-T.

| Abreviatura | Ruta |
|---|---|
| `W/` | `C:\Users\Álvaro Schwiedop\Desktop\KriptaStudios\melee-world-model-research\` |
| `M/` | `C:\Users\Álvaro Schwiedop\Desktop\KriptaStudios\melee-llm-neutral2-pr\` |
| `P/` | `W/research/plan_sota_melee/` |
| `S18/` | `W/research/delay_sweep_1812/` |
| `A/` | `S18/discusion_astra/` |
| `E1/` | `W/pilot/e1/` |
| `E/` | `M/docs/experiments/` |
| `MB/` | `W/sources/mateo19182__melee-brute/` |
| `J/` | `C:\Users\Álvaro Schwiedop\Desktop\KriptaStudios\investigacion-encoder-jepa-pusht\` |
| `J4/` | `J/jepa_pura/ronda4/` |
| `JC/` | `J/continuacion_12dic/` |

Las referencias a los documentos 00–10 corresponden a los ficheros de `P/`.

---

# A. Respuestas a las 25 cuestiones de Fable

El resumen contiene catorce decisiones de diseño y once preguntas explícitas. Respondo a las veinticinco en el mismo orden.

## 1. Arnés de demora de observación

**Aprobado con condiciones.**

La equivalencia temporal es válida para demora fija, cola inicial conocida, observaciones causales, misma secuencia lógica de evaluaciones de la política y aleatoriedad acoplada correctamente.

Conviene establecer una convención única para todo el proyecto.

- \(F\) es el índice lógico de la observación que recibe el agente.
- \(t=F+D\) es el instante físico en que se ejecuta la decisión.
- \(a_F\) es el mando elegido tras observar \(s_F\).
- \(u_j\) es el mando aplicado en la transición que produce \(s_j\).

Entonces,

\[
u_j=a_{j-D-1}
\]

\[
Q_F=(a_{F-D},\ldots,a_{F-1})
=(u_{F+1},\ldots,u_{F+D})
\]

\[
a_F\longrightarrow u_{F+D+1}.
\]

La imaginación reconstruye el estado en \(F+D\). La política elige el mando que actuará en \(F+D+1\).

Es compatible con `M/train/farm/faynt.py:275–298` y `M/train/own/data.py:57–66`.

Hay que distinguir los índices físicos y lógicos también en los registros. Con demora de observación, los mandos de la cola ya han actuado físicamente cuando se consulta al predictor, aunque pertenezcan al futuro de su observación.

## 2. Contrato de información

**Aprobado conceptualmente. La interfaz propuesta incumple su propia garantía.**

`04:83–90` permite que `Arm.present` acepte un argumento `Privileged`. `07:75` exige que `ArmModel` y `ArmX` no lo acepten.

Propondría tres interfaces independientes.

```python
class CausalArm(Protocol):
    def present(self, ctx: CausalBatch) -> PresentBatch: ...

class OracleArm(Protocol):
    def present(
        self, ctx: CausalBatch, truth: OracleBatch
    ) -> PresentBatch: ...

class Observer(Protocol):
    def observe(
        self, decision: FrozenDecision, truth: OracleBatch
    ) -> None: ...
```

La telemetría se ejecuta después de finalizar la decisión. No comparte tensores mutables, generadores aleatorios, cachés ni referencias al entorno con la política.

También eliminaría `lane`, semilla del simulador e identificadores de partida de la entrada numérica del modelo. El arnés puede necesitarlos para enrutar datos.

## 3. Simulador sombra

**Aprobado como instrumento diagnóstico, con una reclasificación de los brazos.**

| Brazo | Acceso necesario | Clasificación |
|---|---|---|
| `E` | Estado verdadero presente | Oráculo privilegiado |
| `Ea` | Estado verdadero presente y adaptador | Oráculo privilegiado |
| `Es` | Simulador exacto y mandos reales de ambos | Oráculo privilegiado y prueba técnica |
| `Xp/Xq/Xz` | Estado interno reconstruido del simulador, inputs crudos históricos, hipótesis rival | Diagnóstico SIM con información ampliada |
| `L2/S/H/C/P` | Observaciones desplegables y cola propia | Causal desplegable |

La API `copy_matches_from` existe efectivamente en la revisión fijada por `M/pyproject.toml:38`. He comprobado que los ficheros relevantes coinciden con la revisión local más reciente.

Referencias: `MB/melee_sim/env_batch.py:282–289,331–391`, `MB/src/runtime/batch.c:484–525`.

La copia nativa del estado no equivale automáticamente a copiar los buffers Python, el cursor temporal y las vistas de observación. La prueba debe comprobarlos explícitamente.

`Xp` puede ser causal respecto a una historia ampliada de la SIM y, aun así, disfrutar de información inaccesible al bot de Dolphin. No lo incluiría entre los contendientes científicos a igualdad de información.

## 4. Familias de brazos

**La selección es buena. Falta separar dos hipótesis diferentes.**

La conexión residual estructurada obligatoria de `02:115` convierte todos los modelos latentes en híbridos. Esto confunde la tesis del latente puro con la aportación incremental de un latente.

Usaría esta nomenclatura.

| Brazo | Estado entregado a la dinámica |
|---|---|
| `S` | Estado estructurado |
| `L0` | W1-L publicado, sin alteraciones |
| `L2-Z` | Representación aprendida pura |
| `H` | Estado estructurado y representación JEPA aprendida |
| `H-RND` | Estado estructurado y representación aleatoria congelada |
| `H-SUP` | Estado estructurado y representación supervisada sin objetivo JEPA |
| `CQ` | Política directa con entradas equivalentes |
| `P` | Política adaptada al presente predicho |

`H − S` mide el valor incremental de la representación. `H − H-SUP` investiga si el objetivo JEPA aporta algo específico. `L2-Z − S` evalúa la sustitución del estado estructurado por un estado aprendido.

Son preguntas distintas.

## 5. Controles S, CD, CDAG y CQ

**Imprescindibles. El criterio de ±10 % de parámetros es insuficiente.**

La comparación debe registrar por separado:

- Parámetros del encoder, dinámica, cabezas y adaptadores.
- Parámetros entrenables y parámetros congelados.
- Posiciones de entrenamiento.
- Transiciones generadas en SIM.
- Presupuesto de búsqueda de hiperparámetros.
- GPU-h y coste de inferencia.
- Información visible y longitud de historia.

Añadiría `CQ-DAG`, que recibe la cola completa y se entrena sobre las trayectorias del propio alumno.

Es el control más importante de la tesis fuerte. Si `P` supera a un `CDAG` que únicamente ve el último mando, todavía queda abierta una explicación por ventaja informativa.

## 6. Generalización a D no entrenadas

**La idea es correcta. El protocolo actual mezcla tres tipos de generalización.**

Distinguiría:

1. Interpolación de una demora de evaluación que nunca se ha utilizado como objetivo.
2. Extrapolación de una dinámica entrenada hasta horizonte 12.
3. Generalización de la política completa a un régimen de demora que no ha visto.

Restringir la pérdida a `{1,2,4,6,12}` permite investigar el primer caso, con matices. Los pasos 3 y 8 participan en la propagación recurrente y pueden recibir gradientes indirectos.

Retiraría la afirmación de que el modelo «no ha visto» esos pasos.

Además, la política `C18`, la cadena q de 19 pasos y la evaluación periódica de D18 rompen diferentes versiones de la reserva. Hay que clasificarlas antes de entrenar.

## 7. Duelo a igual demora

**Aprobado como uno de los formatos.**

El duelo contra `A(D)` responde a una pregunta útil sobre capacidad competitiva relativa bajo una restricción temporal común.

No establece, por sí mismo, cuánta capacidad de juego se conserva.

Dos políticas pueden deteriorarse enormemente y mantener un 50 % entre ellas. El proyecto necesita conservar tres formatos simultáneos.

- Rival fijo con demora natural conocida.
- Rival de política fija con la misma demora aplicada artificialmente.
- Rival fuerte sin demora como prueba de estrés.

El efecto suelo de la tercera condición es informativo sobre el nivel absoluto alcanzado.

## 8. Evidencia del barrido de hoy

**La evidencia es muy fuerte en la dirección del efecto. Todavía necesita una réplica controlada.**

Con las cifras actualizadas del usuario:

| D | Fox control | Porcentaje de victorias | IC95 Wilson de victorias | Fox neutral2 |
|---:|---:|---:|---:|---:|
| 0 | 28/48 | 58,33 % | 44,28–71,15 % | 11/16 parcial |
| 1 | 3/48 | 6,25 % | 2,15–16,84 % | 0/26 parcial |
| 2 | 1/48 | 2,08 % | 0,37–10,90 % | 0/20 parcial |
| 4 | 0/48 | 0 % | 0–7,41 % | 0/12 parcial |
| 6 | 0/30 parcial | — | — | — |

Estos intervalos describen victorias binarias. El análisis definitivo de `score` debe incorporar empates.

El salto observado entre D0 y D1 asciende a −52,08 puntos porcentuales. Pero `S18/farm_scripts/sweep.py:29–31,53–59` demuestra que D0 omite `own=1`. También cambia la agrupación de cerebros, según `M/train/farm/run.py:78–86`.

Por tanto, el efecto causal exacto de un frame necesita una réplica con las mismas condiciones.

Para Yoshi conservaría las cifras de P1 y el antecedente independiente de `W/research/yoshi_present/RESULT.md:14–15`. En este último, mejorar exclusivamente la posición prevista del rival a D1 produjo cambios de margen de +0,0208 y −0,0625 stocks en dos bloques.

Esta evidencia reduce mi interés inicial por un predictor exclusivamente espacial.

## 9. Estadística

**La base es buena. Cambiaría el estimador confirmatorio y las reglas de selección.**

Adoptaría el análisis emparejado como principal siempre que el diseño genere pares completos. El independiente quedaría como sensibilidad.

El remuestreo debe conservar conjuntamente:

- Las dos orientaciones de puerto.
- Todos los brazos comparados.
- Las demoras que compartan semillas.
- Los oponentes que compartan el mismo bloque.
- El checkpoint, cuando se evalúe una receta de entrenamiento.

La jerarquía H1–H5 es válida si todos los contrastes están definidos previamente y se detiene la secuencia confirmatoria al primer incumplimiento.

Eliminaría cualquier exclusión de celdas confirmatorias basada en el score observado del control.

## 10. Registro de semillas y test sellado

**El registro de semillas debe mantenerse. El uso del test sellado es actualmente bloqueante.**

El conjunto de 822 partidas pertenece a otro protocolo de confirmación, con condiciones concretas ya implementadas.

`E1/final_eval.py:152–196,226–229,346–400` exige las puertas `G1-dyn` y `G1-q`, incluyendo configuraciones y checkpoints específicos, al menos cinco semillas y 30 millones de muestras para los grupos obligatorios.

Los modelos DWM del nuevo plan no satisfacen ese contrato.

`E1/e1common.py:124–128` activa, además, un bloqueo de entrenamientos posteriores tras la apertura.

Mi recomendación es **mantener cerrado el test de 822 partidas durante el primer ciclo DWM**. Confirmar con partidas nuevas de simulación y, si resulta necesario, constituir una cohorte offline independiente para la nueva hipótesis.

## 11. Fases F0–F6

**Reordenaría parcialmente las fases.**

No esperaría al rescate de JEPA para obtener información sobre la utilidad de reconstruir el presente.

Orden recomendado:

```text
F0 mínimo verificable
        │
        ├── F3-1 reducido con A, A0, E, Ea, Xp y Xz
        ├── F4-1 con C0 y CD2
        ├── F4-2 con CM y CQ
        └── F1/F2 con S, L0 y representación híbrida
                         │
                         ▼
           Comparación cerrada en D2 y D12
                         │
             Diagnóstico del consumidor
                         │
              F5 y F6 condicionadas
```

El control `S` debería estar disponible durante los primeros días de investigación.

## 12. Errores conocidos

**Confirmo los cuatro problemas principales, con una reserva sobre PPO.**

- El supervisor puede aceptar celdas incorrectas.
- El espejo D0 cambia el tamaño de lote.
- El crítico puede recibir información del mando elegido cuyo crédito está estimando.
- `neutral2` utiliza log-probabilidades cuya interpretación requiere T=1 en la implementación actual.

El problema del crítico tiene un contraejemplo teórico válido. Su impacto práctico en el entrenamiento real sigue sin estar cuantificado.

Movería el arreglo de PPO a una dependencia exclusiva de F4-5. No debe bloquear las pruebas científicas del predictor congelado.

## 13. Infraestructura y presupuesto

**La separación de árboles es una buena decisión. El aislamiento propuesto está incompleto.**

`04:38` todavía configura `MELEE_LLM_LIVE=$G/melee-llm`.

`M/train/farm/rl.py:435` escribe bajo `LIVE/data/train/runs`.

Esto permite que un entrenamiento del nuevo proyecto escriba en el árbol utilizado por la granja original.

Las 9.400–14.000 partidas son posibles en una campaña local recortada. Las 33 GPU-h y el calendario global tienen una incertidumbre considerablemente mayor de la que expresa el plan.

Desarrollo las cifras en D.

## 14. Benchmark oficial D0

**Correcto. Conviene mantenerlo como proyecto competitivo independiente.**

El predictor del presente puede ser una identidad exacta cuando \(D=0\). En ese caso, cualquier mejora de `neutral2`, una cabeza adaptada o una política entrenada por RL debe atribuirse a esos componentes.

Obtener el primer puesto oficial en Melee Bench sería un resultado competitivo importante. La tesis de reconstrucción latente necesita otro benchmark.

---

## 15. ¿Es válida la paridad observación↔actuación con el generador global CUDA?

**Matemáticamente sí. La implementación actual no garantiza paridad de trayectorias.**

`M/train/farm/faynt.py:72–115,138–166` usa `torch.cuda.manual_seed` y el generador CUDA predeterminado para `GraphStep`.

Dos cerebros con grafos en el mismo proceso pueden consumir el mismo flujo aleatorio global. Cambiar el número de llamadas hace que cambien las acciones aun cuando los logits coincidan.

`EagerStep`, en `:175–199`, crea un generador independiente por cerebro. Eso mejora el aislamiento, aunque sigue existiendo una secuencia común para los carriles de cada lote.

La solución robusta es disponer de una cinta de aleatoriedad indexada por:

```text
campaign_seed
game_seed
logical_frame
policy_role
sampling_head
sampling_index
```

La identidad del brazo no debe modificar los números aleatorios comunes utilizados para compararlo contra otro brazo.

Separar los flujos de la política, el rival, q y la telemetría.

Exigiría tres pruebas distintas.

1. Igualdad de entradas y logits con política determinista.
2. Igualdad exacta de mandos utilizando una cinta de aleatoriedad idéntica.
3. Equivalencia distributiva del backend de producción con sus generadores habituales.

Una `pseed` por sí sola no demuestra la tercera propiedad.

## 16. ¿Es honesta la restricción de pérdida a ciertos pasos?

**Sí como ablación científica. Tiene un coste que hay que medir.**

Entrenaría dos versiones con los mismos datos, arquitectura y presupuesto.

| Versión | Pasos con supervisión | Afirmación permitida |
|---|---|---|
| `sparse` | 1, 2, 4, 6, 12 | Interpolación a objetivos omitidos y extrapolación |
| `dense12` | Todos los pasos 1–12 | Extrapolación por encima de 12 |
| `specialist18` | Incluye 18 | Rendimiento competitivo con entrenamiento específico |

La comparación principal de extrapolación a D18 puede usar `dense12`.

No considero que supervisar todos los pasos hasta 12 invalide la extrapolación a 18. Puede ser la mejor receta práctica.

El modelo directo de control también necesita depender de D de forma continua. Un embedding discreto para una demora nunca entrenada introduce parámetros arbitrarios.

## 17. ¿Qué rival reservado evita los sesgos del duelo y del suelo?

**Ningún rival individual resuelve todo. Mantendría dos Phillip de D18 y dos familias adicionales de control.**

| Rival | D rival | Función |
|---|---:|---|
| `phillip:fox_d18_ditto_v4/FOX` | 18 | Referencia externa principal |
| `phillip:fox_d18_imitation_v3/FOX` | 18 | Segundo rival reservado, política distinta |
| `phillip:gm/FOX` | 21 | Curva de fuerza contra rival fuerte fijo |
| `faynt:10M-Base,delay=D,own=1/FOX` | D | Transferencia a otra política bajo igual restricción |
| `faynt:10M-Arena/FOX` | 0 | Prueba de estrés |

El segundo Phillip ya está en el inventario local, `S18/farm_smoke/weights_sha256.txt:31–35`.

También estaba contemplado en `W/ruta_sota/01_OBJETIVO_Y_ESTADO_DEL_ARTE.md:65–80`.

Reservaría ambos Phillip desde el comienzo y prohibiría entrenar q o cualquier alumno utilizando sus partidas. Si se descubre que uno ya fue utilizado en desarrollo, se reclasifica y se identifica otro rival antes de comenzar la confirmación.

## 18. ¿Basta el adaptador de cola de CQ para asegurar simetría?

**No.**

La dinámica recibe `hist_rows`, con velocidades, hitlag, hitstun, `action_frame`, stocks y otros campos que Faynt no consume directamente.

`02:42–48` reconoce expresamente esa diferencia.

Un `CQ` que añade una GRU de cola al último estado oculto de Faynt sigue careciendo de parte de la observación estructurada que recibe el WM.

Introduciría dos controles.

- `CQ-pad`, exactamente el adaptador propuesto por Fable.
- `CQ-full`, con acceso a las mismas filas históricas, información de escenario, proyectiles, cola y máscara de visibilidad que el predictor.

`CQ-full` también debería tener una versión recurrente y otra con destilación.

La tesis fuerte requiere vencer al mejor control directo con información equivalente.

## 19. Si S iguala a L2, ¿cae la tesis latente?

**Depende del intervalo de la diferencia y del margen de interés científico.**

| Evidencia | Interpretación |
|---|---|
| `L2 − S` positivo con IC95 por encima de cero | Evidencia favorable al componente aprendido |
| IC95 completamente dentro de ±5 pp | Equivalencia práctica en ese montaje, si se prerregistró ese margen |
| Límite superior inferior a +5 pp | Se descarta una ventaja latente de al menos cinco puntos |
| IC amplio que cruza cero | Inconcluso |
| `S − L2` positivo con IC95 por encima de cero | La solución estructurada resulta superior |

Si `S` mejora a `A`, pero `L2` no añade una ventaja relevante sobre `S`, sobrevive la hipótesis de predicción del presente.

El resultado debe limitarse a la arquitectura, datos, presupuesto y consumidor evaluados.

## 20. ¿Son suficientes tres semillas y 393 partidas?

**Para un checkpoint fijo, aproximadamente. Para una receta de entrenamiento, probablemente no.**

He recalculado la potencia bajo un modelo ilustrativo de diferencias entre proporciones, cerca del 50 %, contraste bilateral al 5 %.

| Partidas por brazo | Potencia aproximada para 10 pp |
|---:|---:|
| 48 | 16,5 % |
| 96 | 28,3 % |
| 144 | 39,6 % |
| 192 | 50,0 % |
| 384 | 79,1 % |
| 393 | 80,1 % |
| 432 | 83,6 % |
| 576 | 92,4 % |

Ahora supongamos que la desviación estándar entre diferencias de checkpoints emparejados es de cinco puntos porcentuales. Es una hipótesis de sensibilidad, todavía sin estimar en este proyecto.

Para \(k\) entrenamientos y \(n\) partidas por brazo y entrenamiento,

\[
\operatorname{Var}(\widehat\Delta_i)
\approx 0,05^2+\frac{0,5}{n}.
\]

Utilizando una t no central sobre las diferencias por entrenamiento:

| Entrenamientos | Partidas por brazo y entrenamiento | Potencia ilustrativa |
|---:|---:|---:|
| 3 | 131 | 24,6 % |
| 3 | 393 | 35,5 % |
| 3 | 576 | 38,5 % |
| 5 | 393 | 77,6 % |
| 5 | 576 | 81,7 % |
| 7 | 192 | 86,7 % |

Con tres semillas y ese supuesto de variación, incluso eliminando el error de muestreo de partidas la potencia se aproxima a un máximo del 47 %.

Hay otro detalle. Detectar una diferencia positiva cuando el efecto verdadero es +10 pp no equivale a demostrar que el efecto supera +10 pp. Exigir simultáneamente estimación puntual ≥10 e IC inferior >0 reduce la probabilidad de superar el criterio cuando el efecto real está justo en esa frontera.

Mi recomendación presupuestaria:

- Confirmación económica de checkpoints congelados.
- Tres semillas como primer estudio de estabilidad.
- Cinco a siete semillas únicamente para la receta final si se quiere sostener una afirmación reproducible sobre el método.

## 21. ¿Bastan 96 partidas y telemetría para separar predictor y consumidor?

**No. La telemetría observacional mezcla errores con cambios en la distribución de estados visitados.**

Aplicaría un diseño cruzado sobre las mismas trazas.

| Presente actual | Historia de la caché Faynt | Qué permite medir |
|---|---|---|
| Verdadero | Verdadera | Referencia |
| Predicho | Verdadera | Error instantáneo del predictor |
| Verdadero | Predicha | Efecto acumulado de historia sintética |
| Predicho | Predicha | Sistema completo |

Después repetiría el diseño con el consumidor congelado y con `P`.

También reuniría trazas generadas por `A`, `S`, `L2`, `CQ` y `P`. Cada predictor debe evaluarse sobre las trayectorias de todos los generadores.

Esto puede hacerse sobre grabaciones de SIM, con observadores independientes. Las 96 partidas son un punto razonable de diagnóstico inicial. Su capacidad para demostrar un desplazamiento pequeño en score es limitada.

## 22. ¿Son comparables gm y plat con sus 21 frames?

**Sí como rivales fijos. La igualdad estricta de demora necesita D21.**

La evidencia disponible se encuentra en:

- `W/ruta_sota/anexos/R4_consultas_externas.txt:59–69`.
- `W/ruta_sota/01_OBJETIVO_Y_ESTADO_DEL_ARTE.md:45–46`.
- `M/train/farm/phillip.py:85–100`.

El método actual construye el agente con `console_delay=0` y obtiene la demora de `self.agent.delay`.

El punto delicado es que `run.py` utiliza `RemoteBrain` para Phillip. En `M/train/farm/remote.py:105–121` el mensaje inicial no devuelve esa demora.

Hay que añadirla al protocolo de inicialización o crear una herramienta de inspección independiente.

Mantendría D21 como extensión opcional para comparar contra el Phillip titular a igualdad estricta. El objetivo principal del usuario sigue siendo D0–18.

## 23. ¿Es defendible una victoria en Yoshi con datos exclusivamente simulados?

**Sí, con una declaración precisa del alcance.**

Se puede afirmar que un agente Yoshi entrenado con datos generados en SIM supera una referencia publicada en el mismo protocolo, si se verifican rival, revisión, configuración y estadística.

Se debe documentar que:

- Los pesos iniciales de Faynt ya incorporan aprendizaje multicaracter.
- El entrenamiento posterior de nuestro WM para Yoshi utiliza SIM.
- El protocolo de evaluación se reproduce por separado.
- Las partidas contra rivales utilizados durante el entrenamiento se identifican como tales.
- La transferencia se comprueba posteriormente en Dolphin.

Sin acceso a los pesos de Mateo, la comparación permanece asociada a sus resultados publicados.

## 24. ¿Es viable Dolphin?

**Sí, con una campaña escalonada y un control estricto del tiempo de ejecución.**

`W/research/fox_bench/DOLPHIN.md:162–195` contiene evidencia más favorable que la utilizada en el presupuesto.

Ya se ejecutaron tres partidas simultáneas con CPU, puertos separados y directorios aislados. Sus rendimientos fueron aproximadamente 19,9 frames/s por partida.

Esto mejora la perspectiva de viabilidad. Hay que volver a perfilarlo con los modelos actuales y el predictor añadido.

El problema más importante es otro. `M/melee_llm/bench/scheduler.py:51` fija en 25 minutos el timeout externo del modo `fast`.

A 16,4 frames/s, una partida de reloj completo y preparativos internos puede necesitar aproximadamente 29,4 minutos. El benchmark puede censurar sistemáticamente las partidas más largas.

Haría primero un piloto técnico y una campaña pequeña. Mantendría el benchmark oficial como objetivo del proyecto.

## 25. ¿Es creíble el proyecto sin HAL-MDS?

**Para Fox, sí. Para alcanzar el mejor Yoshi de Mateo, existe un riesgo adicional importante.**

El corpus local Fox–Fox es suficiente para probar el mecanismo científico y entrenar adaptaciones de un modelo existente.

He verificado directamente el índice de `D:\melee-data\cache\e1_v1_trval`:

- 2.199 partidas de entrenamiento.
- 333 de validación.
- 24.753.258 filas.
- Vocabulario de 179 animaciones.
- 163 partidas en `V_a` y 170 en `V_b`.

HAL-MDS completo no cabe. La [ficha oficial del dataset](https://huggingface.co/datasets/ericyuegu/hal-mds-dataset) describe aproximadamente 173 GB, manifiestos por partida y ficheros MDS comprimidos.

La [documentación de HAL](https://github.com/ericyuegu/hal/blob/main/README.md#L54-L85) contempla trabajar con particiones pequeñas.

Existe una alternativa futura de selección por manifiesto y descarga de fragmentos concretos con un presupuesto de disco cerrado. No asumiría que los fragmentos se pueden filtrar perfectamente por personaje antes de inspeccionar sus índices.

No bloquearía ninguna fase Fox por HAL-MDS.

---

# B. Revisión documento a documento

Utilizo tres severidades.

- **Bloqueante** significa que puede invalidar la conclusión científica o impedir una implementación correcta.
- **Importante** significa que puede alterar materialmente los resultados, el coste o la reproducibilidad.
- **Menor** corresponde a documentación, precisión o mantenibilidad.

Las correcciones siguientes están escritas para que Fable pueda incorporarlas directamente al plan.

## 00_INDICE.md

| Severidad | Líneas | Hallazgo y corrección propuesta |
|---|---|---|
| **Bloqueante** | 8–12 | Se garantiza que saldrá un agente mejor que el control. Sustituir por «El resultado garantizado es una evaluación reproducible, con intervalos y un veredicto prerregistrado. La obtención de un agente superior es una hipótesis experimental». |
| **Importante** | 10 | La frase «el único agente publicado que juega bien con demora» es falsa. Sustituir por «Mateo ofrece el punto cuantitativo más cercano en nuestro protocolo Yoshi D2. Existen antecedentes de agentes con demora y predicción en Melee». |
| **Bloqueante** | 11 | Se afirma que todas las familias comparten información y cómputo. Insertar «La igualdad se exige para los contrastes científicos declarados. Los oráculos y los diagnósticos de simulación tienen inventarios de información separados». |
| **Bloqueante** | 31–38 | La prohibición de abrir bloques reservados antes de F6 contradice F5. Sustituir por «35000–35999 se habilita exclusivamente en F5 tras STOP-5. 40000–41999 se habilita exclusivamente en F6 tras STOP-10. El sello E1 permanece cerrado». |
| **Importante** | 63–68,109 | La cola está descrita sin distinguir tiempos lógicos y físicos. Insertar las ecuaciones de A1 en el glosario. |
| **Importante** | 96–109 | Actualizar la tabla de P2 con los resultados de A8. Añadir que el contraste D0–D1 tiene diferencias de `own` y agrupación por modelo. |
| **Importante** | 115–124 | Añadir el resultado negativo de fine-tuning W1-L y las conclusiones de Push-T de la sección C. |
| **Importante** | 128–130 | Corregir el resultado de E38 a Platinum 23/32 y Master 8/32 en evaluación final. Mantener por separado las cifras periódicas. |
| **Menor** | 43–57 | Añadir `11_LECCIONES_JEPA_PUSHT.md` al índice y leerlo antes de cerrar las arquitecturas F1/F2. |

La afirmación histórica se puede corregir directamente con [Firoiu et al., At Human Speed](https://arxiv.org/abs/1810.07286), [Slippi-AI](https://github.com/vladfi1/slippi-ai) y el trabajo de [ExPhil](https://github.com/blasphemetheus/exphil).

También incorporaría este antecedente negativo local:

`W/evidence/E1/mac_w1l_finetune_multiseed_20261129/RESULT.md:9–27`.

El fine-tuning completo desde W1-L obtuvo peor NLL que entrenar desde cero en las seis combinaciones de cabeza y régimen. Por ejemplo, `buttons/I_full` empeoró +0,009522, con IC por replay completamente positivo.

Esto reduce la prioridad de reutilizar W1-L como inicialización universal.

---

## 01_BENCHMARKS_Y_SOTA.md

### B1 y funcionamiento oficial

| Severidad | Líneas | Hallazgo y corrección propuesta |
|---|---|---|
| **Importante** | 9,32–36 | La demora cero describe nuestro entrante y el protocolo sin retraso añadido. Phillip conserva su demora interna. Insertar «Registrar siempre D propia y D efectiva del rival». |
| **Importante** | 34 | Los extremos públicos `elo_lo/elo_hi` proceden del bootstrap. La semianchura de convergencia usa el máximo con Laplace. Corregir según `M/melee_llm/bench/ratings.py:173–203`. |
| **Importante** | 35 | `fast` depende de ambos participantes. Sustituir por «`game_mode` selecciona realtime cuando algún participante depende del reloj de pared. En los demás casos se usa fast». Véase `bench/entrants.py:179–194`. |
| **Bloqueante** | 35,61–66 | Añadir el límite externo de 25 minutos en `fast`, `bench/scheduler.py:51`. Introducir un piloto de compatibilidad antes del envío. |
| **Importante** | 39–47,71 | Sustituir «congelada desde el 17-nov» por «última instantánea verificada, generada el 17-nov y capturada el 21-nov». No se ha confirmado el estado actual del scheduler. |
| **Bloqueante** | 57–59 | Diferenciar «superar a Faynt», «ganar el duelo directo» y «rango 1 oficial». Un entrante podría satisfacer una de estas condiciones sin satisfacer las demás. |
| **Bloqueante** | 65 | `group="experiment"` no crea una liga independiente. `bench/ratings.py:41–49` admite partidas terminadas entre entrantes que no estén retirados. Exigir almacenamiento, selección de emparejamientos y ajuste BT independientes para la pista de demora. |
| **Importante** | 70 | Limitar la identidad D0 a los brazos con los mismos pesos, mismo `own`, mismo consumidor y sin `neutral2`. El entrante oficial `faynt` no usa necesariamente `own=1`. |

La cifra histórica 370–0 de Faynt queda también corroborada en la [instantánea externa de Melee Bench](https://literature.quickgamebench.com/environments/melee-bench.html). El tablero actual sigue pendiente de verificación.

El trabajo publicado de [Faynt](https://arxiv.org/abs/2610.02144) incluye 240/244 victorias en la evaluación frente a especialistas y políticas multicaracter. Es un antecedente útil para la dimensión competitiva D0. Su protocolo no sustituye al benchmark de demora.

### B2, B3 y B4

| Severidad | Líneas | Hallazgo y corrección propuesta |
|---|---|---|
| **Bloqueante** | 20–24,108–115 | B2 define `L2 − C* ≥10 pp`. `05:239` exige solamente `>0`. Adoptar una única tabla de hipótesis confirmatorias, propuesta en D. |
| **Importante** | 81–94 | Añadir `fox_d18_imitation_v3` y mantener un rival fijo para cada curva completa. Una curva obtenida cambiando el rival para cada D no mide el efecto de D de forma aislada. |
| **Importante** | 98–100 | Añadir `D50_sostenida`. El mayor D con score ≥0,5 puede depender de una única fluctuación. Informar los cruces y el IC de la curva sin imponer monotonicidad. |
| **Importante** | 104 | Sustituir «Nadie ha publicado» por «No hemos localizado una curva pública Fox comparable D0–18 con este protocolo». |
| **Bloqueante** | 121–134,144 | La réplica de E41 está especificada con las semillas y carriles incorrectos. Aplicar la tabla siguiente. |
| **Bloqueante** | 130,146 | Se mezclan E37 y E38 y evaluaciones de 32 y 48 partidas. Reemplazar por el desglose siguiente. |
| **Importante** | 144–147 | El criterio `≥51/64` y límite inferior >0,65 permite una réplica competitiva. No demuestra superioridad frente a la proporción publicada. |
| **Bloqueante** | 159 | Un IC que contiene cero no demuestra concordancia SIM–Dolphin. Fijar margen de equivalencia y usar la diferencia de efectos entre motores. |
| **Importante** | 163–165 | E08 corresponde a una configuración de red concreta. E41 menciona D1–2 desde Virginia. Sustituir el D fijo de stomped por una distribución medida de aterrizaje. |
| **Importante** | 181–185 | El 96,78 % de la inicialización aleatoria corresponde a una arquitectura anterior. Volver a medir el control aleatorio de cada arquitectura nueva. |
| **Importante** | 192–201 | Reemplazar las horas basadas exclusivamente en 10.000 frames/partida por presupuestos según enfrentamiento y duración observada. |

### Tabla corregida de Mateo

| Referencia | Configuración | Resultado que debe figurar |
|---|---|---|
| E32 | `yoshi-rl-1@1000`, D0 | 48/48 frente a cada uno de los cuatro rivales |
| E32 con `own=1` | D1/2/4/10, anti-Yoshi | 42/48, 20/48, 0/48, 0/48 |
| E33 ladder | Paso 1600, D10 | Fox 0/48, Marth 0/48, Yoshi 3/48, Arena Yoshi 4/48 |
| E37 final | D12 | Platinum Fox 20/32 |
| E38 periódico | Paso 1500, D12 | Diamond Fox 29/48, Master Fox 8/48, Arena Yoshi 11/48 |
| **E38 final** | Paso 1500, D12 | Gold 29/32, **Platinum 23/32**, Diamond Fox 23/32, Diamond Marth 24/32, **Master Fox 8/32** |
| E38 Dolphin | D12 | 552 Elo, 143 partidas, Platinum Fox 19/23 |
| **E41 referencia** | `yoshi-rl-2-delay@125`, D2 | Anti-Yoshi 51/64, Phillip Yoshi 59/64, Master Fox 60/64 |
| E41 Dolphin | D2 | 14/16, 14/16, 16/16 respectivamente. Elo 1391 |
| E44 | Paso 2000, nombre 37, D2 | Phillip Yoshi 62/64, contra la línea Faynt D2 de Mateo 2/64 |

Fuentes directas: `E/E32-yoshi-rl.md:113–127`, `E/E33-delay-rl.md:32–68`, `E/E37-own-rl-12.md:66–89`, `E/E38-own-rl-12-tiers.md:56–71`, `E/E41-own-rl-d2.md:86–111`, `E/E44-own-rl-0.md:44–54`.

**Corrección especialmente importante para B3.** En `M/train/own/eval-rl-d2.sh:9–22`, la evaluación final utiliza:

```text
--games 64 --lanes 32
```

La semilla predeterminada es 0, `M/train/farm/run.py:251–266`.

El protocolo de semilla 10000 corresponde a `M/train/farm/rl_eval.py:53–58`, utilizado para evaluaciones periódicas.

La reproducción histórica debe conservar la reasignación de carriles de E41. La comparación nueva y balanceada utilizará otro bloque, otro identificador de protocolo y, preferiblemente, `lanes == games`.

### Actualización del repositorio de Mateo

He comprobado que la revisión pública ya supera al fork local `b35e35e`.

El nuevo HEAD localizado es `f7bd9417ceefc16be3246f6cc7c997c42dd2187b`.

[El experimento E47](https://github.com/mateo19182/melee-llm/blob/f7bd9417ceefc16be3246f6cc7c997c42dd2187b/docs/experiments/E47-own-rl-2.md#L13-L58) se encuentra en curso. Contiene una observación que debería estar incorporada a nuestro plan:

- El checkpoint 1900 gana 41/64 a `yoshi-rl-1`.
- El checkpoint 2000 gana solamente 9/64 contra ese mismo rival.
- El checkpoint 2000 gana 55/64 al checkpoint 1900.

Hay ciclos competitivos importantes. Elegir el checkpoint exclusivamente por un duelo puede seleccionar una política peor en el conjunto de oponentes.

E47 introduce versiones anteriores de la propia política y oponentes todavía difíciles. Es una idea que incorporaría a la selección de checkpoints de nuestra pista RL.

[E45](https://github.com/mateo19182/melee-llm/blob/main/docs/experiments/E45-own-rl-0-d2.md#L15-L28) permanece sin resultado final verificable.

---

## 02_ARQUITECTURAS.md

Es el documento que más modificaría desde la perspectiva científica.

| Severidad | Líneas | Hallazgo y corrección propuesta |
|---|---|---|
| **Bloqueante** | 11–23,26–38 | Reclasificar oráculos y brazos SIM con información ampliada según A3. Sustituir «techo A0» por «referencia D0». Un agente adaptado puede superar a A0. |
| **Bloqueante** | 38,173–190 | Añadir `CQ-full` y `CQ-full-DAG` con historia estructurada equivalente. |
| **Importante** | 42–48 | La lista contiene diez nombres de campos escalares por jugador antes del controlador. Definir explícitamente cuáles se predicen y cuáles se copian. `character` permanece conocido. |
| **Bloqueante** | 52–59 | `Prereg16Encoder` no proporciona directamente una representación final Z por frame. Implementar una interfaz específica `encode_last(window16)` y otra de objetivos causales. |
| **Bloqueante** | 57,66 | Evitar la mezcla temporal de estadísticas BatchNorm durante el aprendizaje y la evaluación de causalidad. Adoptar LayerNorm en el nuevo proyector o un diseño en el que las ventanas futuras no intervengan en la normalización del origen. |
| **Importante** | 59 | Separar stop-gradient, EMA y regularizador. El brazo definido como `SG` cambia simultáneamente varias decisiones. |
| **Importante** | 61 | Fijar `λ_rec`, escala de cada pérdida y su calendario. Actualmente el brazo no es reproducible. |
| **Bloqueante** | 62 | `Feat` no es una representación completamente fija. `E1/models.py:86–99` contiene un embedding aprendido de 32 dimensiones. Especificar si se congela, se entrena o se sustituye por categorías explícitas. |
| **Importante** | 71–81 | `CtrlHeads.loss` recibe `outs, hi, bits, st, cs`. El ejemplo del plan no es una llamada válida. Definir también los dos jugadores y el tratamiento de los gatillos analógicos. |
| **Bloqueante** | 83–85 | Seleccionar en F1 mediante B8-2 y B8-4 introduce dependencia circular con F2. La selección definitiva se realiza después de entrenar la dinámica pequeña y evaluar el banco. |
| **Importante** | 93 | Para el ancla retrasada de L0 hacen falta hasta 19 frames observados si su historia original es de 16. Ampliar el buffer. |
| **Bloqueante** | 94–97,101–110 | Los parámetros estimados no incluyen todas las cabezas nuevas. Recalcular mediante construcción real. |
| **Bloqueante** | 96 | Una cabeza o embedding específico de horizonte sin entrenar no es un control válido de extrapolación. Sustituirlo por una función compartida condicionada a D. |
| **Importante** | 97 | Retirar `DYN-G1-c` de la primera ronda. Reintroducirlo únicamente tras demostrar utilidad y necesidad de reducir latencia. |
| **Bloqueante** | 104–117 | Se propone GRU que solo recibe controles y, simultáneamente, realimentación programada de discretos. Definir si los estados anteriores entran en la recurrencia y cómo. |
| **Bloqueante** | 115 | Separar `L2-Z` y `H`. La conexión residual obligatoria impide identificar la aportación de la representación pura. |
| **Importante** | 121 | Añadir los protocolos `sparse` y `dense12` de A16. |
| **Importante** | 125–126 | Las acciones futuras humanas sirven para preentrenamiento condicional. No son una réplica de la cola comprometida de una política con demora. Promover SIM-TRAJ a parte esencial del diseño. |
| **Bloqueante** | 133–145 | q a 19 pasos contradice la extrapolación estricta. Separar q de horizonte limitado y q extendida. |
| **Importante** | 139 | La equivalencia K=1 frente a la mezcla de políticas es válida bajo muestreo lineal de una distribución conjunta y cachés equivalentes. No generalizar a argmax, decisiones de riesgo o historias divergentes. |
| **Importante** | 140–144 | El resultado de +0,54 pp con W1-L describe ese checkpoint y esa métrica. No establece que el rival sea irrelevante para S, H o una dinámica nueva. |
| **Bloqueante** | 144 | Retirar el criterio de descarte «el IC incluye cero». Exigir que su límite superior descarte el efecto mínimo de interés. |
| **Importante** | 154–159 | Distinguir mando empaquetado elegido, mando crudo enviado y mando procesado por el juego. El último mando `own` debe reconstruirse con el mismo códec que Faynt. |
| **Importante** | 167–171 | `Xp` no proporciona el presente exacto, salvo que su hipótesis rival acierte. Reemplazar su criterio de descarte por el diseño de A21. |
| **Bloqueante** | 183–186 | `CM` necesita una entrada D evaluable en valores no entrenados. Separar `C18` en una pista especializada. |
| **Importante** | 194–200 | E33 sí muestra aprendizaje hasta demoras elevadas. La dificultad es su coste y rendimiento residual. Eliminar «no ganó nada desde 6 frames». |

### Verificación de la arquitectura existente

En `E1/models.py:169–224`:

- `Prereg16Encoder` fija `hist=16` y `k=4`.
- `encode_frames` devuelve H con forma `[B,16,d]`.
- `forward` selecciona endpoints de bloques.
- El proyector aplica BatchNorm sobre posiciones agrupadas.
- La entrada requiere cuatro ranuras de proyectiles anexadas.
- `tpos` es una posición absoluta aprendida dentro de la ventana.

Por tanto, el cambio a resolución de un frame requiere una implementación nueva y pruebas de alineación.

Hay un problema adicional en la estimación de parámetros.

Con las dimensiones propuestas para DYN-G1 y 180 categorías de animación:

\[
2(180 + 22 + 12\cdot41 + 4)=1396
\]

salidas para una implementación con cuatro eventos por jugador.

Una proyección de 128 a 1.396 ya cuesta aproximadamente 180.084 parámetros. Una GRU de entrada 30 y estado 128 requiere otros 61.440.

El modelo completo excede 241.000 parámetros antes de contabilizar el inicializador, el encoder y la predicción latente.

Los 135.272 parámetros de la ronda 2 correspondían a una prueba pequeña de animación, `A/melee_ronda2_respuesta.md:203–246`.

### Texto de sustitución para la arquitectura

> La implementación inicial compara S, L2-Z, H y H-RND. Los cuatro reciben las mismas ventanas y controles permitidos. S conserva los campos estructurados del estado y una dinámica recurrente compartida entre horizontes. L2-Z utiliza exclusivamente el código aprendido. H añade a S un residuo aprendido por el objetivo predictivo. H-RND añade una representación aleatoria congelada de la misma dimensión. El número de parámetros se comunica por módulo y se iguala dentro del 10 % en el componente dinámico y sus cabezas. El coste del encoder y del preentrenamiento se registra por separado.

### Especificación mínima de pérdidas

Para evitar que otro agente tenga que inventar el entrenamiento, fijaría una receta inicial explícita:

\[
L=L_{\mathrm{estado}}+
\lambda_z L_z+
\lambda_e L_{\mathrm{eventos}}+
\lambda_{\mathrm{inv}}L_{\mathrm{inv}}+
\lambda_{\mathrm{reg}}L_{\mathrm{reg}}.
\]

| Componente | Especificación inicial propuesta |
|---|---|
| Animación | CE ponderada por cambio, con el control de persistencia explícito |
| Discretos | CE media por campo y jugador |
| Continuos | Residuo normalizado y two-hot con bins fijados en train |
| Eventos | BCE por evento, horizonte y jugador, con máscaras documentadas |
| Latente | MSE de códigos normalizados con objetivo desacoplado según variante |
| Inversa | BCE de bits y CE de sticks, promedio por jugador, desde `(z_f,z_{f+1})` |
| Reconstitución del estado observado | Pérdida supervisada sin `detach` en la variante REC |
| Regularización | SIGReg o VICReg en brazos separados, con pesos y escalas fijos |

Los pesos unitarios son un punto de partida experimental. Antes de congelarlos se comprobará la escala de gradientes de cada término en un piloto de entrenamiento.

Añadiría una ablación de predicción marginal del rival frente a dinámica condicional con q. Una dinámica entrenada con mandos rivales verdaderos y desplegada con mandos persistidos sufre una discrepancia específica de entrenamiento e inferencia.

---

## 03_DATOS.md

| Severidad | Líneas | Hallazgo y corrección propuesta |
|---|---|---|
| **Bloqueante** | 9–12,59,68 | Separar el test retirado de 1.128 partidas y la cohorte independiente de 822. No tratar esta última como un split ordinario de `load_cache`. |
| **Importante** | 11,27 | R-PAR no contiene proyectiles en el bundle publicado. Construir y verificar la correspondencia con el sidecar de proyectiles de la caché principal. |
| **Bloqueante** | 30 | `a6_frame_to_game` requiere campos procesados que no están íntegramente en las filas NC33. Definir un adaptador desde NPZ original o un corpus de observaciones Faynt generado aparte. |
| **Importante** | 33 | La pista Yoshi debe disponer de vocabulario, estadísticas y cobertura propios. Registrar cuántas animaciones terminan en OTHER. |
| **Bloqueante** | 37–46 | `chosen[T,2,14]` es insuficiente para distinguir el mando original de Faynt, la emisión física y la aplicación procesada. Sustituir por el esquema siguiente. |
| **Importante** | 48,78 | Las dos descripciones del reparto de semillas son incompatibles. Adoptar el reparto explícito siguiente. |
| **Importante** | 50 | `GameState` de SIM conserva `percent` como float32 en `M/melee_llm/sim/state.py:118`. El truncado ocurre en el adaptador posterior. Documentar la frontera exacta. |
| **Importante** | 74 | Dejar fuera una carpeta reduce el riesgo de dependencia de la fuente. No garantiza separación de identidad de jugador. |
| **Bloqueante** | 91–105 | En replays humanos, los controles posteriores pueden incorporar reacciones a estados y acciones que el agente retrasado desconoce. Etiquetar el régimen como proxy offline. |
| **Importante** | 110 | `q.json` modela mandos a D+1. Ese horizonte puede ser correcto para q. La corrección afecta al consumo de la cadena por el predictor de estado. |
| **Bloqueante** | 121 | La segunda perspectiva de una partida SIM solamente puede utilizarse como muestra causal si se reconstruye la cola propia del segundo jugador en su demora real. |
| **Bloqueante** | 127–138 | El envenenamiento de filas posteriores elimina también la cola legítima y las etiquetas. Modificar los tests según el apartado 07. |
| **Bloqueante** | 148–152 | Con 1.024 raíces y dos longitudes se obtienen 2.048 familias antes del filtro para una hipótesis rival. No se garantiza el objetivo después del filtro. Sobremuestrear y registrar el denominador completo. |
| **Bloqueante** | 150–162 | Falta una regla de orden para etiquetas multicomponente, una política de continuación y el estado exacto desde el que bifurcar. |
| **Importante** | 164 | Se exige evaluación a L4 y L8 mientras se construyen familias L6 y L12. Unificar los horizontes. |
| **Importante** | 168 | El presupuesto omite una de las modalidades del rival, las dos longitudes y el coste de restaurar las raíces. |

### Corrección del corpus R-PAR

He recalculado la selección determinista utilizada para el par publicado.

| Propiedad | Valor |
|---|---:|
| Train | 512 partidas |
| Validación | 128 partidas |
| Filas train | 4.916.363 |
| Filas val | 1.267.095 |
| Total | 6.183.458 |
| SHA de selección | `5beff46e…` |
| Partidas de validación pertenecientes a V_a | **60** |
| Partidas de validación pertenecientes a V_b | **68** |

Referencias: `E1/runpod/build_w1_pair_bundle.py:23–30,62–71`, `E1/e1common.py:90–100`.

Esto hace imposible el protocolo de `05:84–90`. Con 16 anclas por partida y únicamente 60 partidas disponibles de V_a salen 960 anclas.

Propongo insertar:

> La réplica histórica utiliza las 128 partidas de validación de R-PAR y se informa como verificación del evaluador previamente utilizado. La nueva selección utiliza 128 partidas elegidas determinísticamente entre las 163 de V_a de R-FOX, con 16 anclas por partida. V_b queda excluido de la selección hasta la lectura registrada de cierre.

El sidecar local `D:\melee-data\cache\e1_v1_trval_items\projectiles.npy` existe. Su tamaño es aproximadamente 2,77 GB decimales. Verificaría su correspondencia por SHA de partida, longitud, comienzo y escenario.

### Esquema SIM-TRAJ corregido

| Campo | Contenido |
|---|---|
| `frame_age` | Índice lógico desde el reset |
| `frame_id` | Identificador real del motor |
| `rows` | Estado NC33 verdadero |
| `items` | Sidecar de proyectiles para el encoder |
| `chosen13` | Mando empaquetado elegido por Faynt cuando esté disponible |
| `chosen14` | Conversión documentada al códec del predictor |
| `sent_raw` | Entrada cruda enviada al motor |
| `applied_raw` | Entrada que produjo el estado actual |
| `applied14` | Mando aplicado expresado en las unidades del predictor |
| `decision_id` | Índice lógico de decisión |
| `application_frame` | Frame previsto y frame observado de aplicación |
| `available_mask` | Disponibilidad efectiva de cada dato |
| `reset/active/done` | Estado del carril |
| `match_config` | Configuración exacta para reproducir la partida |
| `metadata` | Hashes de modelos, código, simulador, política, escenario y semillas |

El rival Phillip necesita instrumentación adicional para conocer el mando elegido antes de su cola. `M/train/farm/remote.py:107–121` devuelve actualmente las filas ya preparadas para el motor. Si no se instrumenta, su mando elegido se marcará como ausente.

### Reparto de semillas corregido

Para \(i=0,\ldots,5\) en el orden de demoras `(0,1,2,4,6,12)`:

```text
train_i = [31000 + 48*i, 31047 + 48*i]
val_i   = [31288 + 24*i, 31311 + 24*i]
```

Repartir cada tramo al 50 % entre los dos tipos de rival y balancear escenarios y puertos.

### Precisión del banco contrafactual

Las dos políticas de rival y ambos horizontes cuestan, para 4.096 raíces candidatas:

\[
4096\cdot4\cdot2\cdot((6+30)+(12+30))
=2.555.904
\]

frames de simulación, sin contar la recuperación del estado inicial. El coste físico puede seguir siendo pequeño, aunque la infraestructura para generar y validar raíces reproducibles requiere más trabajo.

Propongo una especificación completa del banco en C.

---

## 04_IMPLEMENTACION.md

Es el documento con más riesgos de ejecución inmediata.

### Entorno y aislamiento

| Severidad | Líneas | Hallazgo y corrección propuesta |
|---|---|---|
| **Bloqueante** | 25–42 | `MELEE_LLM_LIVE` apunta al árbol activo. Establecerlo en `G/melee-llm-dwm`. Enlazar exclusivamente el material vendor de lectura y separar datos, logs y ejecuciones. |
| **Bloqueante** | 25–28 | El uso de `rsync --delete` sobre `G/dwm` puede eliminar registros, `_pilot`, resultados o sellos que solamente existan en WSL. Sincronizar exclusivamente código en un destino separado de los artefactos persistentes. |
| **Importante** | 37–42 | `FARM_PHILLIP_BATCHED` utiliza una caché potencialmente compartida. Dar a DWM su propio destino y verificar el override correspondiente. |
| **Importante** | 40 | `farm/remote.py:55` reconstruye `PYTHONPATH`. Comprobar explícitamente los imports y las rutas de los procesos secundarios. |
| **Importante** | 8,194,204,356 | El comportamiento neutro por defecto es incompatible con rechazar espejos antes permitidos y cambiar el crítico predeterminado. Activar las nuevas restricciones en las campañas DWM o con opciones explícitas. |

Además, `E1/e1common.py:25–46` deduce la raíz del repositorio a partir de la ubicación del propio código.

Copiar `pilot/e1` a `_pilot/e1` cambia la ruta de los manifiestos y del marcador de apertura del test.

El aislamiento debe conservar una única autoridad para los registros de acceso a los datos.

### Arnés, estado y causalidad

| Severidad | Líneas | Hallazgo y corrección propuesta |
|---|---|---|
| **Bloqueante** | 59–64,121–130 | El ring necesita copias reales de todos los arrays y de los eventos. Las vistas de `run.py:115–139` son reutilizadas y modificadas durante el siguiente paso. |
| **Bloqueante** | 64,134–153 | Un carril activo en el frame retrasado puede estar terminado en el frame actual. Utilizar `active_delayed & active_now`, generación de partida y máscaras de historial válido. |
| **Bloqueante** | 68–75 | El contexto no contiene todo lo necesario para reconstruir I1. Añadir un estado causal del asignador de ítems, sus identificadores y datos necesarios para la extrapolación. |
| **Bloqueante** | 83–90 | Separar interfaces causales y privilegiadas como en A2. |
| **Bloqueante** | 97,148,158 | `E` no puede igualar a A0 si omite los primeros D pasos del modelo y comienza con una caché vacía. Aplicar el protocolo siguiente. |
| **Bloqueante** | 97 | Copiar el parser después de F y saltar directamente a t omite actualizaciones de asignación de ítems. Mantener un parser verdadero independiente que procese todos los frames. |
| **Bloqueante** | 103 | `Xp − Ea` y `L2 − Xp` combinan diferencias de información, hipótesis rival, adaptación y distribución de trayectorias. Clasificarlos como contrastes diagnósticos y acompañarlos del diseño cruzado de A21. |
| **Bloqueante** | 121–153 | La nueva implementación de `act` omite el `Checker` de `Brain.act`. T-PAR-05 podría aprobar con cero comparaciones. |
| **Importante** | 149–153 | Mantener el último estado de los carriles finalizados sin modificar sus colas semánticas. Registrar por separado las operaciones de relleno necesarias para mantener el lote. |
| **Importante** | 164 | El fallback `game_F` degrada al control en un frame, pero la caché del consumidor permanece sintética. Registrar el fallback y su contexto acumulado. |
| **Bloqueante** | 173–186 | Definir sincronización de cursores, buffers, `observe`, máscaras de terminal, inicio de partida y restauración en `ShadowSim`. |
| **Importante** | 192–198 | Falta un rival determinista para las pruebas. `M/train/farm/run.py:32,43–64` no admite el tipo `scripted`. Crear la fixture correspondiente. |

### Cómo corregir E, Ea y Es

Recomiendo definir dos oráculos.

**E-full**

- Procesa estados verdaderos desde la primera observación física.
- Mantiene su propio parser y caché de Faynt.
- Usa el mismo flujo lógico de decisiones que la referencia A0.
- Su prueba de igualdad debe empezar en el primer frame válido de la partida.

**E-matched**

- Imita el arranque neutral de la condición de demora.
- Desde la activación del brazo utiliza el presente verdadero.
- Se compara con un A0 que recibe exactamente el mismo calentamiento impuesto.

`Ea` se construye a partir de `E-matched` y somete el presente verdadero al adaptador común.

`Es` verifica que la sombra con los controles reales reproduce el estado verdadero. Este brazo comprueba la física del arnés.

La referencia de ítems requiere especial atención a `W/sources/vladfi1__slippi-ai/slippi_db/parse_libmelee.py:106–151`.

### Cómo corregir el checker

El código actual de comparación en `M/train/farm/common.py:84–102` reconstruye la lectura desde eventos y la compara con `last_read`.

Con `own=1` o un presente reconstruido, los campos ya han sido alterados intencionadamente.

La prueba correcta debe comparar primero el estado original parseado frente a los eventos del frame F correspondiente y después validar por separado las transformaciones.

Añadir como condición de aceptación:

```text
compared == expected_active_seat_frames
compared > 0
unexpected_differences == 0
```

### Interfaces de modelos

| Severidad | Líneas | Hallazgo y corrección propuesta |
|---|---|---|
| **Bloqueante** | 219–224 | `Prereg16Encoder` espera NC61 cuando se anexan los proyectiles. Definir explícitamente la transformación de NC33 más el sidecar a NC61. |
| **Bloqueante** | 219–224 | Falta máscara para historiales incompletos y colas de longitud variable. Añadir `history_mask`, `queue_mask` y `D[B]` para entrenamiento multidemora. |
| **Bloqueante** | 229–232 | `z:[B,128]` no sirve para la representación híbrida de 124+64 dimensiones. Declarar `latent_dim` por checkpoint o introducir un proyector compartido. |
| **Bloqueante** | 241 | `QModel.sample_chains` devuelve `[B*K,D+1,14]`. Recortar a los D primeros mandos antes de construir el estado presente. |
| **Bloqueante** | 241 | `opp_seq` puede ser `None` y el ejemplo accede a `opp_seq[b,-1]`. Definir el controlador de salida en modo desconocido. |
| **Bloqueante** | 241–242 | `own_queue14[-1]` es inválido para D0. La derivación de identidad debe ejecutarse antes de construir el predictor o indexar la cola. |
| **Importante** | 241–243 | Separar `ctrl14`, `ctrl15_raw_visible` y `ctrl15_normalized`. Evitar normalizar dos veces los sticks y gatillos. |
| **Importante** | 243 | Documentar `tacts` históricos y futuros en el wrapper L0. `E1/models.py:709–722` necesita `nb+n_future−1` bloques de acciones alineados. |
| **Bloqueante** | 291–295 | El entrenamiento evalúa D reservadas cada 10 %. Retirar D3, D8 y D18 de los informes de selección. |
| **Bloqueante** | 299 | `train_student.py` carece de especificación completa de `CM`, `C18`, `CQ` y `P`, adaptador de incertidumbre y carga de pesos extra. |
| **Importante** | 303–305 | Especificar la KL conjunta con categoría de botones compartida, y la forma de almacenar o recomputar logits del maestro. |
| **Importante** | 320 | Incluir entorno, revisión del adaptador, hashes de datos y de los dos contrincantes, modo graph/eager, escenarios, UCF y configuración de RNG. |
| **Bloqueante** | 324 | El bot de Dolphin necesita reutilizar la lógica de cola sin aplicar una segunda demora en `bot_faynt.Bot`. Separar claramente la implementación en SIM, Dolphin y stomped. |
| **Bloqueante** | 344 | La caché incremental propuesta no es automáticamente equivalente al encoder de ventana deslizante. `tpos` cambia al desplazar la ventana, y las claves antiguas pueden conservar contexto ya expulsado. |
| **Importante** | 377 | GPU-h es tiempo de ocupación de GPU. Tiempo multiplicado por potencia produce energía, que debe expresarse en kWh. |

Para la cadena q, las referencias exactas son `E1/models.py:526–542,601–607`.

Hay una incompatibilidad adicional si q se entrena únicamente hasta 12 y se intenta muestrear 19. El método actual comprueba `L <= self.L`. Hará falta generalizar explícitamente la recurrencia de inferencia con una prueba de extrapolación, o utilizar persistencia en la pista estricta.

La reconstrucción del mando propio exige distinguir los códecs de `E1/adapter_faynt.py:230–261` y `M/train/farm/faynt.py:219–248`.

También cambiaría la opción `items=I1` por `item_mode=I1`. En el cerebro actual `items` se convierte a entero.

### PPO

`04:346–358` identifica un riesgo real, pero el parche descrito es incompleto.

`M/train/farm/rl.py:152–171,189–215,228–246,267–286` y `M/train/farm/learner.py:126–154` requieren comprobar que el mando aplicado se conserva durante:

- Construcción de las columnas.
- Historia inicial.
- Copia entre rollouts.
- Cálculo de valores.
- Bootstrap final.
- Reset y terminal.
- Desplazamiento de ventajas.

Además, en `rl.py:292–304` el modelo de referencia reutiliza snapshots de la caché del actor. Cuando los pesos divergen, esa caché no tiene por qué coincidir con una caché generada por el modelo de referencia.

Añadiría una comprobación contra una reconstrucción independiente de la referencia sobre las mismas observaciones.

Es un riesgo adicional de implementación. No tengo evidencia suficiente para cuantificar su impacto actual.

---

## 05_EXPERIMENTOS.md

Aquí se concentran la mayoría de las contradicciones entre fases.

| Severidad | Líneas | Hallazgo y corrección propuesta |
|---|---|---|
| **Importante** | 41–44 | Eliminar PPO de los requisitos previos a cualquier experimento. Mantenerlo como dependencia de F4-5. |
| **Bloqueante** | 50–56 | Sustituir el criterio de paridad de E por los oráculos definidos en 04. Añadir el control positivo sintético de causalidad. |
| **Bloqueante** | 61–74 | F0-C abre D18 pese a su reserva. Retirarla de la calibración real. Permitir pruebas sintéticas de longitud 18 sin leer resultados competitivos. |
| **Importante** | 62–74 | F0-C carece de la réplica controlada de Fox D0–D1–D2. Añadirla como primera medición científica. |
| **Importante** | 73 | Una prueba unilateral al 10 % en «alguna demora» es exploratoria. Designar D12 como contraste primario de calibración o corregir la multiplicidad. |
| **Importante** | 78 | Mil frames son insuficientes para predecir la duración real de una partida de varios minutos. Añadir un bloque completo de perfilado. |
| **Bloqueante** | 84–92 | El R-PAR utilizado tiene únicamente 60 partidas V_a. Aplicar la corrección del corpus. |
| **Bloqueante** | 89 | El release contiene un par acciones/sin acciones de semilla 1. No contiene dos semillas independientes de W1-L con acciones. Identificar y fijar por separado la semilla 0. |
| **Importante** | 91 | Si no se reconstruye exactamente la prueba de la ronda 2, puede faltar información de implementación. No declarar automáticamente incorrecto el evaluador. |
| **Bloqueante** | 101–107 | F1-3 pretende decidir mediante un banco que se genera en F2-5. Mover la decisión final de la inversa al cierre de F2. |
| **Importante** | 107 | REC no conserva todos los campos por construcción. Su conservación depende de la optimización. Sustituir la afirmación por una hipótesis verificable. |
| **Bloqueante** | 113–130 | F2 evalúa D3, D8 y D18 durante selección. Cambiar el conjunto ordinario a `{1,2,4,6,12}`. |
| **Importante** | 117–126 | El control directo debe ser capaz de extrapolar por diseño. Su fracaso con embeddings sin entrenar no demuestra el valor de componer transiciones. |
| **Importante** | 134 | La comparación de mandos requiere separar la caché verdadera, sintética y reiniciada. Añadir el cruce 2×2 de A21. |
| **Bloqueante** | 138–145 | El banco depende de SIM-TRAJ y figura antes de su recogida. Dividir F2-6 en recogida y ajuste, con la recogida previa a F2-5. |
| **Importante** | 145 | El criterio de rechazo de 2b por degradar más de 1 pp de animación humana puede eliminar un modelo superior en las trayectorias del bot. Seleccionar con ambos regímenes. |
| **Bloqueante** | 163–175 | Se exige evaluar `E − A0`, pero A0 no está en la lista de brazos. Incluir A0 o declarar una prueba determinista de paridad independiente. |
| **Menor** | 165,179 | `Xq` añade 192 partidas según la rejilla, no 384. En los cinco brazos descritos, `Xp` y `Xz` usan sombra. E y Ea utilizan el estado presente. |
| **Importante** | 171 | El criterio de IC que contiene cero no valida el arnés. Utilizar pruebas deterministas o márgenes explícitos de equivalencia. |
| **Bloqueante** | 184–185,199,207 | F3-2 necesita CD4 y CD12. F4-1 solamente proporciona CD2 y transferencia a D4. Recomiendo utilizar D2 y D12 y exigir F4-03. |
| **Importante** | 187–189 | Definir explícitamente la promoción agregada por demora y rival. La ampliación dependiente del score se conserva solo en desarrollo. |
| **Bloqueante** | 207,229 | No se puede elegir `C*(D)` mediante desempeño de desarrollo en las demoras reservadas. Congelar un alumno generalista o una regla determinista de elección previa. |
| **Importante** | 211–218 | Especificar control `CQ-DAG`, datos agregados y presupuesto de reetiquetado. |
| **Importante** | 223–225 | Comparar tasa de entrenamiento de RL frente a una tasa de evaluación de CD mezcla distribuciones. Utilizar un panel fijo común de evaluación. |
| **Bloqueante** | 239–257 | El contraste H3 cambia de umbral. H4 cambia de adversario. La retirada condicional de Base cambia la población analizada tras observar resultados. |
| **Bloqueante** | 248 | 72 partidas en 36 pares incumplen la política de lotes de 48 asientos si no se especifica un modo especial. Utilizar B96p. |
| **Importante** | 257 | Tres semillas solo en D12 no permiten declarar que la generalización D18 se reproduce entre semillas. |
| **Importante** | 261 | La curva completa es el objetivo central solicitado. Debe publicarse también si el resultado principal es negativo. |
| **Importante** | 269 | La evaluación completa de neutral2 suma 1.536 partidas adicionales. Presupuestarlas explícitamente. |
| **Bloqueante** | 273 | F5-Y entrena D2 y D12 pero pretende cubrir D4, D10 y M0–M6. Añadir entrenamiento o transferencia explícita, rivales, datos y tamaños. |
| **Bloqueante** | 281–285 | Tres brazos no permiten contrastar las cinco hipótesis declaradas. Reestructurar F6 según D. |
| **Bloqueante** | 283 | Retirar el acceso automático al test independiente de E1. |
| **Importante** | 297–304 | Separar GPU-h de Yoshi, reentrenamientos, DAgger, PPO y evaluaciones. El presupuesto agregado omite o agrupa partidas incompatibles. |

### El problema central de F6

La comparación científica exige como mínimo estos cuatro brazos:

```text
A
S
L2 o H identificado previamente
C* con información completa
```

El diseño actual selecciona `A`, `T*` y `Adv*`. Si el mejor bot acaba siendo `CQ`, incluso puede desaparecer el brazo latente de la evaluación confirmatoria.

En ese caso, las preguntas H2 y H3 no pueden contestarse.

F5 puede elegir un campeón competitivo. F6 debe conservar los contrastes científicos independientemente de esa elección.

---

## 06_EVALUACION_Y_ESTADISTICA.md

| Severidad | Líneas | Hallazgo y corrección propuesta |
|---|---|---|
| **Bloqueante** | 9–31 | El esquema omite Es, Ea y CQ. Añadirlos y separar `base_arm`, `consumer`, `encoder`, `opponent_model`, `selector` y `training_seed`. |
| **Importante** | 16,192 | Dos definiciones de `cell_id`. Adoptar una representación JSON canónica del contrato completo y SHA-256. |
| **Importante** | 23 | El `pair_id` propuesto no coincide con el de `W/pilot/e3/schema.py:24–54,117–119`. Introducir un esquema DWM versionado y un adaptador explícito para el análisis antiguo. |
| **Importante** | 24–30 | Faltan porcentajes finales, modo de ejecución, identificador de intento, acción de fallback, firma de RNG y hash del rival. |
| **Bloqueante** | 41 | Introducir excepción documentada para la reproducción histórica E41 con 64 partidas y 32 carriles. |
| **Importante** | 49–56 | Al normalizar BA invertir también los campos de bot/rival, orientación del puerto, porcentajes y estadísticas de telemetría. |
| **Bloqueante** | 64–73 | Falta 31000–31431. Incorporar el registro SIM-TRAJ y distinguir expresamente semillas históricas reutilizadas en trabajos previos. |
| **Bloqueante** | 81–86 | Las semillas explícitas no garantizan independencia bajo CUDA Graph. Adoptar el contrato de RNG de A15. |
| **Importante** | 93–100 | `gm` aparece en P4. Debe tratarse como referencia externa ya observada, no como rival completamente nuevo para el proyecto. |
| **Importante** | 117–120 | Calcular la recuperación `R` contra el mismo rival y el mismo protocolo. Informar el IC del denominador y abstenerse cuando la referencia no deje un hueco estable. |
| **Bloqueante** | 127–134 | El macropromedio omite D y la dependencia entre puertos. Fijar la ponderación por D, rival, escenario y puerto. |
| **Bloqueante** | 133 | El análisis independiente no siempre es conservador. La correlación puede ser negativa. Adoptar el diseño emparejado como principal. |
| **Bloqueante** | 135 | Retirar Wilson sobre victorias fraccionarias redondeadas. Informar Wilson para W/N binario y un IC de score que conserve empates. |
| **Importante** | 141–150 | El tamaño para una proporción binaria independiente no cubre automáticamente semillas, equivalencia, coprimarias ni contrastes múltiples. Introducir simulación de potencia del diseño definitivo. |
| **Bloqueante** | 151 | La selección basada en `score_A` observado sesga el estimador confirmatorio. Mantener todas las celdas fijadas y presentar saturación como diagnóstico. |
| **Bloqueante** | 155–158 | Definir qué hipótesis pertenecen a cada familia Holm y qué hipótesis siguen la secuencia fija. Añadir superioridad, equivalencia, inferioridad e inconcluso. |
| **Importante** | 169 | La marca `slow` a menos de 50 fps se aplica a `realtime`, de acuerdo con `M/melee_llm/bench/game.py:107–113`. No aplicarla indiscriminadamente al modo `fast`. |
| **Bloqueante** | 171 | No excluir de forma favorable los fallos del predictor. Mantener resultados de fallback en el análisis del sistema desplegado y aplicar una puerta de fiabilidad separada. |
| **Importante** | 177 | El texto sobre Dolphin sin montar está desactualizado. Ya existe ejecución WSLg documentada. |
| **Importante** | 183–184 | El bot Dolphin utiliza `seed`, no `pseed`, en `bot_faynt.py:76`. Implementar una traducción verificable. |
| **Importante** | 184 | Un voto por trayectoria única altera el estimando. Utilizarlo como sensibilidad y corregir la generación de aleatoriedad desde el origen. |
| **Importante** | 193 | La igualdad de puerto en función del índice solo se garantiza sin reasignaciones y con la configuración de proceso fijada. |
| **Importante** | 205–212 | `ereal_mismatch_frames` corresponde a Es. E-full utiliza verdad directa. |
| **Menor** | 223 | Corregir la ruta a `DWM/dwm/eval/analyze.py` o utilizar `python -m dwm.eval.analyze`. |
| **Bloqueante** | 229–234 | Unificar la reserva de V_b, D, rivales, bloques F5/F6 y sello E1 en un único registro normativo. |

### Estimador que insertaría en §5

Sea \(Y_{a,d,r,s,p,i}\) el score del brazo \(a\), demora \(d\), rival \(r\), escenario \(s\), puerto \(p\) y semilla de partida \(i\).

Primero se promedian las dos orientaciones de cada semilla. Después se calcula la diferencia entre tratamientos dentro de los mismos bloques.

\[
\widehat{\Delta} =
\frac{1}{|\mathcal D||\mathcal R||\mathcal S|}
\sum_{d,r,s}
\frac{1}{n_{drs}}
\sum_i
\left(\overline{Y}_{T,drsi}-\overline{Y}_{C,drsi}\right).
\]

El remuestreo emparejado debe reproducir exactamente esa estructura.

La fórmula de potencia del margen en `06:144` debe distinguir la correlación entre las dos orientaciones de una semilla y la correlación entre tratamientos. Una forma más segura de trabajar es estimar directamente la varianza de las diferencias entre pares completos.

\[
n_{\mathrm{pares}}\approx
\frac{(z_{1-\alpha/2}+z_{1-\beta})^2
       \operatorname{Var}(\Delta_{\mathrm{par}})}
     {\delta^2}.
\]

Para la confirmación, el tamaño se fija antes de observar los resultados de la campaña correspondiente.

### Fallos operativos

Insertaría la siguiente regla.

> Una partida terminada por el motor se conserva en el análisis del agente desplegado, incluso cuando haya utilizado el fallback causal previsto. Los fallos del predictor se contabilizan como resultado operativo separado. Una tasa de fallo superior al umbral prerregistrado invalida la afirmación de fiabilidad. Los cortes externos, errores de lanzamiento y fallos de integridad se conservan en el registro de intentos y se someten a los análisis de sensibilidad especificados.

---

## 07_TESTS.md

El catálogo es amplio. Varias aserciones necesitan corrección antes de convertirse en puertas obligatorias.

| Severidad | Test y líneas | Sustitución propuesta |
|---|---|---|
| **Importante** | T-Q-01, 29 | Distinguir índice de decisión lógico e índice de emisión físico. Verificar ambos caminos de demora con la misma traza. |
| **Importante** | T-SPEC-02, 36 | Rechazar cerebros compartidos en campañas DWM. Mantener la compatibilidad con los usos históricos de `play`. |
| **Bloqueante** | T-D0-02, 43 | Retirar el umbral `x %` sin definir. Medir una traza de referencia fija, registrar su hash y separar diferencia de mando leído y diferencia de acción elegida. |
| **Bloqueante** | T-PAR-02/03, 51–52 | Añadir cinta aleatoria, control de arranque y oráculos E-full/E-matched. |
| **Importante** | T-PAR-04, 53 | Reproducir el `.slp` con el mismo flujo de muestreo y comparar los campos disponibles. E28 valida entradas de asientos, no garantiza igualdad de acciones estocásticas entre cualquier backend. |
| **Bloqueante** | T-PAR-05, 54 | Exigir número exacto de comparaciones y validar antes de `own` o reconstrucción del presente. |
| **Importante** | T-PAR-06, 55 | Definir tolerancias por campo, máscaras de OTHER, tratamiento de FoD, asignación de ítems y conversiones de mando. |
| **Importante** | T-PAR-07, 56 | La prueba histórica `M/train/tests/test_farm.py:63–82` no garantiza todos los logits a 1e-4. Medir botones y stick condicionado a la misma categoría de botones. |
| **Bloqueante** | T-SHADOW-01/03/06, 62–67 | Comparar estado nativo y observación canónica, probar cursor, máscaras, `reset_cursor`, rollbacks, carriles terminales y cruces de la frontera 1024. |
| **Bloqueante** | T-CAUS-02, 74 | Exigir que E cambie de acción en cualquier perturbación es incorrecto. Crear una perturbación de efecto conocido y una política centinela sensible a ese campo. |
| **Bloqueante** | T-CAUS-03, 75 | Separar las firmas de los oráculos. Añadir pruebas dinámicas de no interferencia sobre objetos compartidos. |
| **Bloqueante** | T-LEAK-02, 77 | Construir primero la cola autorizada. Envenenar únicamente el estado y los mandos rivales posteriores a F, manteniendo fijas las etiquetas necesarias para la prueba. |
| **Bloqueante** | T-LEAK-05, 80 | Eliminar la regla del encoder aleatorio a dos puntos de la marginal. Un encoder aleatorio puede conservar información suficiente para inferir la acción a partir de sus consecuencias. |
| **Importante** | T-ALIGN-01, 86 | Reproducir el condicionamiento exacto del análisis de salto de E0. No exigir 97 % para cualquier flanco de salto en cualquier estado. |
| **Importante** | T-DATA-01/02, 89–90 | Verificar inventarios y sellos a través de metadatos permitidos. No abrir el contenido sellado para probar que permanece cerrado. |
| **Bloqueante** | T-DATA-05, 93 | `chosen[t] == applied[t+D+1]` presupone el índice lógico t. En el arnés de observación el mando emitido físicamente en t se aplica en t+1. |
| **Bloqueante** | T-MODEL-02, 102 | Logits nulos no garantizan copia exacta. Inicializar explícitamente la vía de copia y verificar el comportamiento de empate de los discretos. |
| **Bloqueante** | T-MODEL-03, 103 | Se permiten gradientes indirectos a través de BPTT. Comprobar que la pérdida directa de los pasos omitidos es cero y que modificar exclusivamente sus etiquetas no altera la actualización. |
| **Importante** | T-MODEL-04, 104 | Incluir secuencias superiores a 16 y a 256 frames, expulsión de caché, reset e historias con padding. |
| **Importante** | T-MODEL-08/09, 108–109 | Clasificar como reproducciones históricas. Mantener separada la evaluación de D18 del candidato nuevo antes de F5. |
| **Importante** | T-RNG-01, 129 | Semillas distintas pueden producir el mismo mando. Comparar las cintas aleatorias y exigir divergencia estadística sobre una muestra. |
| **Bloqueante** | T-RNG-02, 130 | Armonizar el requisito de 48 asientos con B96p y las excepciones de réplica histórica. |
| **Importante** | T-STAT-03/04, 139–140 | Añadir simulación con empates, correlaciones, parejas de puertos, entrenamiento jerárquico y análisis de potencia conjunta. |
| **Bloqueante** | T-STAT-05, 141 | Sustituir por `test_confirmatory_floor_cells_are_retained`. |
| **Importante** | T-STAT-06, 142 | Informar tanto estimador por partida como sensibilidad por trayectoria, con huella completa. |
| **Importante** | T-LAT-01, 153 | Un `xfail` por máquina cargada deja la capacidad de tiempo real sin validar. Etiquetar el resultado como no evaluable y conservar el indicador de carga. |
| **Importante** | T-REG-02, 156 | La tasa de intervención de neutral2 en cuatro partidas es una métrica estadística inestable. Añadir una prueba sobre traza fija con número exacto de activaciones. |
| **Bloqueante** | T-REG-04, 158 | `results.jsonl` incorpora `time.time()` y nuevos campos. Comparar una representación canónica sin reloj ni telemetría añadida y ordenar por semilla. |
| **Importante** | T-RL-01, 166 | Comprobar el gradiente 0,25 en un ejemplo sintético completamente especificado. No exigir esa magnitud al PPO completo. |
| **Bloqueante** | 175–180 | Dividir las puertas de pruebas por capacidades disponibles. Actualmente F0 y F1 dependen de implementaciones que todavía pertenecen a fases posteriores. |

### Pruebas que añadiría

| ID | Aserción |
|---|---|
| `T-RNG-03` | La aleatoriedad del rival es idéntica al activar telemetría, q o un observador adicional |
| `T-RNG-04` | Reordenar carriles y deshacer la permutación conserva las decisiones con cinta indexada |
| `T-PAR-08` | La observación de un carril terminado no reaparece D pasos después |
| `T-PAR-09` | El cruce del cursor interno 1024 no altera el historial |
| `T-PAR-10` | E-full y E-matched coinciden con sus respectivas referencias desde el primer frame |
| `T-LEAK-06` | Modificar etiquetas futuras no cambia los tensores de entrada calculados |
| `T-LEAK-07` | La normalización del encoder de origen no depende de objetivos futuros del mismo batch |
| `T-LEAK-08` | Cambiar tasas de telemetría no altera decisiones ni pesos |
| `T-CQ-01` | CQ-full y WM reciben exactamente los mismos campos causales y máscaras |
| `T-BANK-01` | Las cuatro combinaciones cruzadas invierten correctamente la preferencia del oráculo físico |
| `T-BANK-02` | Los controles que ignoran la interacción producen rendimiento de azar en el banco balanceado |
| `T-EXP-01` | El exceso de optimismo cruzado es cero cuando todos los consumidores reciben las mismas alternativas |
| `T-STAT-09` | La tasa de falsos positivos del procedimiento H1–H5 permanece bajo el nivel nominal en simulaciones nulas |
| `T-SEAL-01` | Una segunda copia del árbol no permite saltarse el registro de apertura del sello |
| `T-RL-05` | La política de referencia produce iguales logits con caché reconstruida independientemente |

---

## 08_INFRA_Y_COMPUTO.md

| Severidad | Líneas | Hallazgo y corrección propuesta |
|---|---|---|
| **Importante** | 9–12 | Etiquetar las lecturas de recursos como instantáneas fechadas. Medir de nuevo antes de cada campaña. |
| **Bloqueante** | 18–25 | `collect` reescribe `results.csv`. Durante el barrido, limitar la supervisión a operaciones realmente de lectura. |
| **Importante** | 25,41–44 | El umbral fijo de RAM no contempla modelos que cargan simultáneamente procesos remotos, pesos y sombras. Utilizar presupuesto por perfil medido. |
| **Bloqueante** | 36–37 | El cálculo solo cuenta NC33. `Prereg16Encoder` forma tensores NC61. Actualizar con los valores siguientes. |
| **Importante** | 52–58 | El rendimiento de E28 con procesos de evaluación no se puede trasladar directamente a PPO con aprendizaje, caches y referencia simultáneos. |
| **Importante** | 56 | El README de la pareja W1-L confirma fallos de arranque de RunPod y ausencia de entrenamiento en aquellos dos intentos. No atribuirles rendimientos medidos de otros ensayos. |
| **Bloqueante** | 62–77 | Recalcular calendario, horas y coste por emparejamiento. Las estimaciones del roadmap no suman 23–33 días. |
| **Bloqueante** | 81–94 | SIM-TRAJ y logits de DAgger exceden con facilidad el presupuesto de 15 GB. Implantar almacenamiento por fragmentos, reducción y retención verificable. |
| **Importante** | 94,112 | Evitar borrado automático de evidencias e intentos parciales. Conservar manifiesto y huellas, e identificar explícitamente qué artefactos son regenerables. |
| **Importante** | 100–110 | El `launch_bg.sh` anterior recibe nombres de scripts y añade `.sh`. El nuevo ejemplo le pasa un comando completo. Definir y probar la nueva interfaz. |
| **Importante** | 132–135 | El backend del Mac requiere paridad independiente y no debe formar parte de la capacidad garantizada mientras Push-T lo utiliza. |
| **Importante** | 139–140 | Ya se ejecutaron instancias simultáneas con WSLg. Evaluar primero esa ruta. Las dependencias Xvfb se instalan únicamente si el piloto lo requiere. |
| **Importante** | 145 | La comprobación de variables de entorno debe devolver solamente presencia o ausencia, sin imprimir valores. |

### Memoria corregida

Para el formato empaquetado que utiliza el encoder de proyectiles:

| Corpus | NC33 float32 | NC61 float32 |
|---|---:|---:|
| R-PAR | 1,63 GB | 3,02 GB |
| R-FOX train+val | 6,53 GB | **12,08 GB** |

Estos tamaños excluyen temporales, procesos Python, memmaps activos, pesos y buffers de entrenamiento.

`E1/e1common.py:196–229` y `E1/data.py:91–108` justifican la diferencia.

Con 15 GB de RAM WSL, la caché completa no debería convertirse íntegramente en un tensor NC61 residente. Recomiendo memmap, lectura por bloques, caché limitada y construcción de las ventanas del batch bajo demanda.

### Disco corregido

El esquema SIM-TRAJ propuesto en el plan contiene como mínimo:

\[
(2\cdot33 + 4\cdot7 + 2\cdot14 + 2\cdot14)\cdot4
=600\ \mathrm{bytes/frame}.
\]

Para 4,32 millones de frames, son **2,59 GB sin comprimir por campaña**, antes de los datos crudos adicionales. Con Fox y Yoshi, la previsión de 1 GB agregado requiere una compresión particularmente favorable que todavía no se ha medido.

En DAgger, almacenar las dos distribuciones de 728 y 85 categorías para un millón de posiciones requiere aproximadamente:

- 3,25 GB en float32.
- 1,63 GB en float16.

Recomiendo conservar la traza causal reproducible y recalcular las distribuciones del maestro por bloques durante el aprendizaje, o almacenar fragmentos compactos únicamente durante la iteración.

---

## 09_RIESGOS_Y_CASUISTICAS.md

| Severidad | Líneas | Hallazgo y corrección propuesta |
|---|---|---|
| **Importante** | 7–16 | La alternativa basada en demora de actuación necesita un contrato propio de telemetría y pruebas antes de utilizarse. |
| **Bloqueante** | 53–55 | Definir refutación mediante límites superiores de tamaños de efecto y equivalencia prerregistrada. Evitar concluirla mediante un empate puntual. |
| **Bloqueante** | 59–62 | Si C es superior, conservar el contraste científico WM–S–C en F6. La selección del campeón pertenece a otro objetivo. |
| **Bloqueante** | 66–75 | `Xp ≈ A` no demuestra que q sea necesariamente el cuello. También puede haber error de adaptador, caché, selección de acción o modelo rival mal especificado. |
| **Importante** | 77–81 | Incorporar una prueba formal de equivalencia o declarar la evidencia Dolphin como exploratoria. |
| **Bloqueante** | 86–89 | Eliminar el reemplazo confirmatorio por duelo cuando Base satura. Los dos formatos deben permanecer separados. |
| **Importante** | 93 | Condicionar la compresión a la conservación de juego y banco contrafactual. El defecto de Push-T 18/120 impide recomendarla como solución automática. |
| **Bloqueante** | 102 | Vigilar únicamente `cmd_agree_d0` es insuficiente para identificar explotación del modelo. Añadir evaluación cruzada entre mundos y consumidores. |
| **Bloqueante** | 106–108 | Resolver la contradicción entre ampliación a 768, límite 2.400 y tamaño fijo de F6. Utilizar reestimación previa o diseño secuencial definido antes de observar resultados. |
| **Bloqueante** | 134 | Se usa el rendimiento de S en D18 para tomar una decisión F2. Eliminarlo del árbol anterior a STOP-5. |
| **Importante** | 156–159 | CQ con cola únicamente no descarta diferencias informativas. Sustituir por CQ-full y auditoría del inventario de entrada. |

### Nuevos riesgos para la matriz

| Riesgo | Indicador | Respuesta prevista |
|---|---|---|
| Pérdida selectiva de variables rápidas por permanencia temporal | Buena posición, rango alto y mala fase de animación | Residuo estructurado, inversa, reconstrucción y medición factorial |
| Falsa mejora contrafactual | Banco natural alto y banco cruzado próximo al azar | Suspender planificación y revisar interacción estado–acción |
| Explotación del predictor | El consumidor obtiene mejores costes previstos y peores resultados físicos | Contraste cruzado, ensemble diagnóstico y reentrenamiento sobre errores verificados |
| Historia predicha incoherente | Buen presente aislado y mal consumo cerrado | Cruce de cachés de A21 |
| Degradación por compresión | Buen R² y pérdida de score | Recuperar predictor completo y medir coste total |
| Ciclos competitivos | Mejor duelo directo y peor panel de rivales | Seleccionar por panel congelado y evaluar contra checkpoints anteriores |
| Efecto de la duración | Más timeouts o cortes externos en el candidato | Separar resultado interno del juego y censura externa |

---

## 10_ROADMAP_AGENTE.md

El roadmap todavía funciona como una lista de trabajo para un investigador humano. Para delegación autónoma necesita un grafo de dependencias más preciso.

| Severidad | Líneas | Hallazgo y corrección propuesta |
|---|---|---|
| **Importante** | 17–30 | Convertir esta sección en el registro normativo de STOP y referenciarlo desde 00–09. STOP-8 debe preceder a cualquier medición externa de RTT que contacte con el servicio. |
| **Bloqueante** | 36–37 | Separar código sincronizado, datos persistentes, registros y autoridad de los sellos. |
| **Importante** | 38 | El selector pytest `"spec or mirror"` no cubre automáticamente los tests N2 y RNG enumerados. Usar sus node IDs exactos. |
| **Bloqueante** | 41 | `analysis.py` y el esquema E3 previo no son directamente compatibles con los nuevos brazos, pares y niveles jerárquicos. Añadir migración y pruebas de equivalencia. |
| **Importante** | 43 | El comando no ejecuta T-D0-01 porque pertenece a otro fichero. |
| **Bloqueante** | 44 | T-CAUS-01 para todos los brazos depende de modelos que aún no existen. Verificar primero con fixtures y repetir al integrar cada brazo. |
| **Importante** | 45–47 | Añadir una tarea de referencia determinista y un test específico de `copy_matches_from` antes de implementar toda la sombra. |
| **Importante** | 46 | Se exige comparar B48 y se ejecutan ocho partidas. Separar humo de ocho partidas y perfilado completo. |
| **Importante** | 48–49 | Las rutas y selecciones pytest omiten pruebas citadas, especialmente T-DET-02 y T-REG-04. |
| **Importante** | 50 | Convertir T-F0-15 en tarea de la pista PPO. |
| **Bloqueante** | 51 | F0-C necesita la instrumentación, el perfilado y el backend de RNG ya validados. Añadir las dependencias 11, 12 y 13 correspondientes. |
| **Bloqueante** | 58–64 | Separar réplica histórica, sondas del nuevo encoder y selección posterior a dinámica. El comando de humo debe recorrer todas las variantes. |
| **Bloqueante** | 70–74 | F2-02 y F2-03 consultan D18 antes de STOP-5. Separar el resultado histórico de la selección nueva. |
| **Importante** | 73 | El criterio de q cambia entre NLL y resultados de animación. Registrar ambas métricas y exigir utilidad incremental en Xq. |
| **Bloqueante** | 75–77 | Concordancia y banco necesitan checkpoints entrenados. El banco necesita SIM-TRAJ. Dividir implementación, generación de datos y evaluación. |
| **Bloqueante** | 86 | Corregir el coste adicional de Xq y las dependencias del modelo rival. |
| **Bloqueante** | 88 | F3-2 depende de F4-03 para CD12 y CQ. |
| **Bloqueante** | 98–100 | Un alumno entrenado o un consumidor P ajustado no tiene por qué ser idéntico a Arena en D0. Comprobar identidad en inicialización y bypass del predictor por separado. |
| **Bloqueante** | 101 | RL depende del entrenamiento de CD2 y de la parametrización completa de Fox. La orden actual no identifica el checkpoint de inicio ni el de referencia. |
| **Importante** | 102 | F4-07 depende de experimentos opcionales. Registrar los brazos no ejecutados como `SKIPPED` con motivo y presupuesto. |
| **Bloqueante** | 108–115 | Actualizar las tareas a la rejilla congelada y los tamaños coherentes propuestos en D. |
| **Bloqueante** | 121–124 | T-F6-03 no puede ejecutarse con el `final_eval.py` existente para DWM. Retirar esa dependencia obligatoria. |
| **Importante** | 125 | Separar la preparación de neutral2 para el tablero oficial de la confirmación científica tardía de JEPA. |
| **Importante** | 131–141 | El camino crítico dibujado no reproduce las dependencias de las tablas ni sus estimaciones temporales. |
| **Importante** | 145–148 | Añadir como desenlace válido el informe inconcluso con recomendaciones de potencia, siempre que se hayan agotado los límites prerregistrados. |

### Especificación operativa que falta

Cada tarea debería declararse en un manifiesto con al menos estos campos.

```json
{
  "id": "T-F2-07B",
  "depends_on": [
    "T-F0-10",
    "T-F0-13",
    "T-F2-08A",
    "T-F2-07A"
  ],
  "cwd": "DWM",
  "inputs": [],
  "outputs": [],
  "required_tests": [],
  "command": [],
  "acceptance": {},
  "budget": {},
  "requires_stop": null,
  "on_failure": "BLOCKED"
}
```

Los comandos con `…`, `<wm>` o combinaciones como `[--no-graph]` son ejemplos documentales. Cada tarea ejecutable debe acabar teniendo un comando literal o una referencia a una configuración que lo genere.

### Corrección de la receta PPO

Una vez que se hayan implementado los nuevos argumentos, la configuración experimental debe fijar explícitamente algo equivalente a:

```bash
python -m farm.rl dwm-fox-d2-fix \
  --character FOX \
  --init "$CD2_CHECKPOINT" \
  --ref "$CD2_CHECKPOINT" \
  --pool self:32,phillip:plat/FOX:32 \
  --frames 2048 \
  --steps 200 \
  --lr 3e-5 \
  --delay 2 \
  --own \
  --shift \
  --critic-ctrl applied \
  --publish 0
```

`--character` y `--critic-ctrl` son opciones nuevas por implementar.

`M/train/farm/rl.py:370–402` contiene los argumentos actuales y `:441,495,522,525,639` incluye dependencias adicionales de Yoshi.

El control `R-orig` debe cambiar únicamente el mecanismo que se pretende evaluar. El muestreo de rivales, referencia, número de decisiones, presupuesto y checkpoints de partida permanecerán iguales.

El argumento `--publish 0` evita la publicación de carriles que el entrenador habilita por defecto.

---

# C. Integración de los resultados de Push-T

## Propuesta de contenido para `11_LECCIONES_JEPA_PUSHT.md`

El siguiente contenido está pensado para incorporarse como documento nuevo. Lo entrego aquí, respetando el modo de solo lectura.

---

## 11.1. Alcance de la transferencia

Push-T proporciona evidencia sobre mecanismos de aprendizaje predictivo, estructura de las representaciones, evaluación de alternativas y explotación de errores durante el control.

Melee presenta diferencias importantes:

- Estados estructurados disponibles directamente.
- Dos agentes con información y decisiones parcialmente desconocidas.
- Animaciones discretas y cambios de régimen.
- Acciones propias comprometidas durante D pasos.
- Consumidor autoregresivo preentrenado.
- Requisitos de latencia por decisión.
- Dinámica de objetos, plataformas y contacto dependiente del personaje.

Los resultados de Push-T determinan qué hipótesis reciben prioridad y qué pruebas necesitan los modelos. Los tamaños de efecto no se trasladan directamente a Melee.

## 11.2. La información que desaparece puede ser precisamente la necesaria para controlar

### Evidencia temporal

`J4/TIEMPO.md:5–39`.

| Calendario de cabeza inversa | T50 |
|---|---:|
| Siempre | **82/120** |
| Solo primeros 1.000 pasos | 74/120 |
| Desde el paso 1.000 | 68/120 |
| Nunca | 0/120 |
| Solo pasos 1.000–2.000 | 27/120 |
| Solo últimos 1.000 pasos | 2/120 |

La referencia con inversa permanente conserva una capacidad de control elevada en las tareas de desarrollo. Activarla después del primer millar todavía rescata parte importante del control.

La hipótesis del «big bang» irreversible queda debilitada para este montaje.

Los efectos del momento de intervención, duración y tasa de aprendizaje deben distinguirse. `J4/TIEMPO.md:104–144` y `J4/ventanas/control/decision.json` muestran que recuperar la legibilidad de una variable al final no garantiza recuperar el control.

### Evidencia factorial

`J4/TIEMPO.md:167–194`.

| Configuración | Error del empujador | Error de la pieza |
|---|---:|---:|
| Predicción + VICReg, 2.000 pasos | 50,24 px | 6,47 px |
| Predicción + VICReg + inversa | 9,54 px | 10,35 px |
| Predicción + SIGReg | 63,03 px | 8,40 px |
| Predicción + SIGReg + inversa | 9,77 px | 11,70 px |

Con SIGReg, el rango efectivo cambia apenas de 18,78 a 18,48 mientras la legibilidad del empujador mejora radicalmente y la de la pieza empeora.

El problema aparece particularmente en la interacción entre predicción y regularización sin señal inversa.

### Nuevo veredicto de PERMANENCIA

**Resultado disponible a las 20:57 UTC, documentado a las 20:58.**

`J4/PERMANENCIA.md:5–37` y `J4/permanencia/contrastes.csv:1–3`.

La intervención conserva exactamente las imágenes marginales del lote. Cambia la correspondencia temporal de los objetos.

| Regularizador | Cuota del empujador cuando cambia el empujador | Cuota cuando cambia la T | Diferencia |
|---|---:|---:|---:|
| VICReg | 0,2 % | 95,9 % | **+95,77 pp** |
| SIGReg | 0,3 % | 95,5 % | **+95,23 pp** |

Los IC95 respectivos son [95,47, 96,05] y [94,91, 95,53]. La inversión aparece en las tres semillas de cada método.

El ensayo utiliza un mundo visual controlado, acciones cero y ausencia de física entre imágenes. Demuestra que la correspondencia temporal puede determinar qué factor domina el código aprendido.

No cuantifica todavía cuánto explica ese mecanismo en las demostraciones naturales.

### Hipótesis transferida a Melee

El modelo puede minimizar su objetivo predictivo conservando posición, escenario y otras magnitudes persistentes mientras elimina animación, fase, facing, hitlag, capacidad de actuar y cambios discretos.

Esto encaja con la evidencia de `A/melee_ronda2_respuesta.md:179–238`:

- 96,78 % de animación actual desde la representación aleatoria H.
- 11,96 % desde W1-L semilla 1.
- 18,26 % desde W1-L semilla 0.
- Buen comportamiento espacial relativo en algunos encoders entrenados.
- Ausencia de ventaja incremental clara de Z sobre S.

### Experimento nuevo M-PERM

Construir un banco controlado exclusivamente con información de entrenamiento.

1. Seleccionar grupos de estados con escenario, geometría, distancia y velocidad comparables.
2. Identificar factores rápidos, incluidos acción, fase, hitlag y transición de control.
3. Construir correspondencias temporales experimentales que preserven marginales de los campos seleccionados.
4. Manipular separadamente la permanencia de la geometría y la permanencia de los factores rápidos.
5. Entrenar los controles con y sin inversa, VICReg y SIGReg.
6. Medir información accesible, varianza absoluta, cuota atribuible a cada factor y discriminación de estados relevantes para Faynt.

Las correspondencias sintéticas que no procedan de física válida se utilizarán exclusivamente para investigar el mecanismo de representación.

El banco competitivo seguirá utilizando transiciones físicas verificadas.

## 11.3. La cabeza inversa debe demostrar utilidad causal

El resultado más reciente de variantes es particularmente importante.

`J4/VARIANTES.md:5–22,28–45,53–64`.

| Variante | T50 | T25 |
|---|---:|---:|
| Siempre | **82** | 84 |
| Velocidad latente | 79 | 75 |
| Contraste por permutación | 70 | 71 |
| Velocidad y contraste | 67 | 67 |
| Mayor peso del último horizonte | 64 | 63 |
| Cuatro acciones en orden | 81 | 79 |
| Cuatro copias de la media | 82 | 85 |
| Cuatro acciones barajadas | 76 | 77 |

La cabeza de cuatro acciones ordenadas logra \(R^2=0,2283\) sobre el residuo que queda al eliminar la acción media. Supera a los controles de media y barajado.

En la intervención física de cuatro acciones obtiene un 69,35 % de identificación inversa frente a aproximadamente 50 % de los controles.

Sin embargo, su modelo directo alcanza 48,31 % en la preferencia por el futuro correcto y la planificación queda en 81/120.

La serie 4B no supera la puerta funcional prerregistrada.

### Decisión para Melee

La inversa de un frame permanece en la primera familia experimental. La recuperación de secuencias largas queda relegada a una extensión.

Las pruebas obligatorias serán:

- Legibilidad de variables actuales.
- Recuperación de acciones a partir de sus consecuencias.
- Predicción de consecuencias a partir de las acciones.
- Identificación del orden bajo intervenciones.
- Concordancia con el consumidor.
- Partidas cerradas.

Un resultado favorable en las primeras dos pruebas no promociona por sí mismo el encoder.

El control de cabeza inversa con etiquetas permutadas tiene que preservar arquitectura, coste y cantidad de actualizaciones.

## 11.4. R² no selecciona modelos

`J4/VARIANTES.md:13–20,53–64` confirma directamente la observación que antes dependía de los ficheros de evaluación individuales.

| Métrica | Siempre | Mayor peso del último horizonte |
|---|---:|---:|
| R² latente a H32 | 0,859 | **0,887** |
| T50 | **82/120** | 64/120 |
| T25 | **84/120** | 63/120 |
| Concordancia predicha | 83,17 % | 81,19 % |
| Control T24 | 201/420 | 158/420 |

La diferencia en T50 es −15,00 pp, IC95 [−26,67, −4,17].

Regla normativa:

> Ninguna variante se selecciona exclusivamente por R² latente, error de reconstrucción, rango efectivo, varianza global, NLL de imitación o recuperación inversa de acciones. Estas medidas se utilizan para diagnosticar el aprendizaje y explicar diferencias de control.

La prioridad de decisión será:

1. Fiabilidad operativa y causalidad.
2. Capacidad de distinguir consecuencias de acciones.
3. Calidad del presente respecto a las decisiones de Faynt.
4. Rendimiento cerrado frente al panel de desarrollo.
5. Generalización con pesos congelados.

## 11.5. La estructura geométrica recibe prioridad experimental

### Resultado de ARMÓNICOS

`JC/ARMONICOS.md:63–83,87–115`.

A 4.000 actualizaciones:

| Representación y transición | T50 |
|---|---:|
| Cámara fija, dinámica global | 56/120 |
| Cámara fija, dinámica local | 96/120 |
| Cámara fija, local con memoria | 94/120 |
| Ajuste conjunto, local con memoria | **102/120** |

A 15.000 actualizaciones:

| Representación y transición | T50 |
|---|---:|
| Cámara fija, dinámica global | 78/120 |
| Cámara fija, dinámica local | 108/120 |
| Cámara fija, local con memoria | 106/120 |
| Ajuste conjunto | **111/120** |

La variante conjunta consigue 38, 36 y 37 aciertos entre las tres semillas. Su mejora frente a la referencia de 82/120 es de +24,17 pp, con IC agrupado por origen [12,70, 37,61].

Las tres variantes locales superan ampliamente a la global. El incremento aislado de ajustar conjuntamente la cámara frente a la variante con memoria todavía tiene incertidumbre apreciable.

La candidata ya ha superado la selección de desarrollo. El panel prospectivo de 400 episodios sigue pendiente.

### Nuevo resultado del gimnasio

`JC/GIMNASIO.md:92–122` y `JC/gimnasio/planes/decision.json:2–13`.

| Modelo | Acciones aleatorias | Empuje | Total T24 |
|---|---:|---:|---:|
| Siempre @30k | 158/192 | 40/192 | 198/384 |
| B12 sin propuesta | 63/64 | 41/64 | 104/128 |
| Conjunta @4k | 182/192 | 156/192 | **338/384** |
| Conjunta @15k | 187/192 | 175/192 | **362/384** |
| Compacta de 9.388 parámetros | 181/192 | 135/192 | 316/384 |

La comparación principal conjunta@4k frente a siempre@30k supera la puerta con +36,46 pp, IC95 [29,95, 42,71].

Son 128 tareas externas evaluadas con tres entrenamientos. El resultado constituye una evidencia fuerte de desarrollo y transferencia al gimnasio.

### Arquitectura recomendada para Melee

Introducir `S-geo` y `H-geo`.

El estado estructurado incluirá, dentro de la información causal disponible:

- Coordenadas absolutas propias y del rival.
- Posición y velocidad relativas.
- Distancia horizontal y vertical.
- Posición relativa al borde izquierdo y derecho.
- Altura respecto al suelo y plataformas disponibles.
- Distancias a zonas de recuperación.
- Facing de ambos jugadores.
- Animación y fase.
- Indicadores de hitlag, hitstun, invulnerabilidad, salto y escudo.
- Estado de proyectiles observados.
- Identificador de escenario y geometría conocida.

La dinámica utilizará incrementos de estado y variables específicas para los cambios discretos.

`H-geo` añadirá un residuo aprendido a lo anterior.

Mantener controles con y sin coordenadas relativas bajo el mismo entrenamiento.

No trasladaría directamente la invariancia rotacional de Push-T. Melee tiene gravedad, escenarios asimétricos, dirección de facing, plataformas y bordes que introducen dependencias espaciales propias.

Las coordenadas absolutas seguirán disponibles.

## 11.6. Compresión del predictor

`J4/COMPRESION.md:5–37,45–52` y `J4/compresion/decision.json`.

| Predictor | Parámetros | T50 @5k | T50 @30k |
|---|---:|---:|---:|
| Conjunto original | 99.392 | — | **82** |
| Reajustado ancho 256 | 99.392 | 36 | 76 |
| Ancho 52 | 9.632 | **18** | 26 |
| Ancho 20 | 3.104 | 2 | 4 |
| Ancho 7 | 1.037 | 0 | 1 |

La prueba principal prerregistrada fracasa con −53,33 pp respecto al predictor original, IC95 por tareas [−65,00, −41,67].

La comparación con el predictor reajustado de anchura completa al mismo presupuesto de 5.000 pasos también es negativa, −15 pp [−25, −5].

El 11,42 % del error a 25 pasos queda fuera del subespacio de salida del predictor de ancho 52. La mayor parte del error sigue siendo explicable por la calidad de la transición aprendida dentro del espacio que puede representar.

El resultado de la arquitectura de fase ofrece un matiz necesario.

`JC/ARMONICOS.md:96–115`:

- 97.948 parámetros y 15k pasos, 111/120.
- 9.388 parámetros reajustados a 5k, 95/120.
- 1.068 parámetros reajustados a 5k, 88/120.

La estructura del código modifica considerablemente la viabilidad de la compresión. En este último contraste también cambia la duración del entrenamiento.

### Decisión para Melee

1. Retirar el predictor 10× menor como premisa del camino principal.
2. Mantener la GRU-128 como baseline razonable.
3. Medir qué parte de la latencia corresponde a encoder, dinámica, adaptador y política.
4. Intentar primero reducir pasos redundantes, conversiones y transferencias a CPU.
5. Abrir la compresión cuando haya una representación y una dinámica que funcionen en juego.
6. Comparar modelos de distinto tamaño a igual presupuesto y tras convergencia.
7. Exigir conservación de eventos, banco cruzado y rendimiento de control.

La refutación actual se refiere a la hipótesis concreta de sustituir el predictor denso por otro de ancho 52 en las condiciones ensayadas. No establece una imposibilidad general de utilizar dinámicas pequeñas.

## 11.7. Banco contrafactual cruzado

### Fundamento experimental

`JC/CONTACTO.md:3–23`, `JC/GEOMETRIA_CONTACTO.md:34–56,151–176` y `J4/TIEMPO.md:56–69`.

| Prueba | Resultado |
|---|---:|
| Banco natural, futuro real | 95,18 % |
| Banco natural, futuro predicho | 83,17 % |
| Banco cruzado, acierto individual | **49,84 %** |
| Signo de la interacción cruzada | **43,68 %** |
| Selección con futuro predicho, mismos 300 candidatos | 66/384 |
| Selección con futuro real, mismos candidatos | **211/384** |
| Éxito físico disponible entre los 300 candidatos | 264/384 |

Sustituir la predicción por el futuro observado recupera 37,76 pp, IC95 [29,17, 46,35].

En el banco cruzado, la representación densa está prácticamente al azar pese a sus buenas métricas en demostraciones naturales.

El banco propuesto en `03:148–164` todavía no reproduce esta exigencia. Cuatro permutaciones de mandos dentro de una única raíz pueden resolverse mediante preferencias por una acción o una secuencia concreta.

### Diseño propuesto para SIM-BANK-v2

Construir familias con dos estados iniciales y dos secuencias de acciones emparejadas.

| Estado inicial | Secuencia A | Secuencia B |
|---|---|---|
| Estado 1 | Resultado favorable | Resultado desfavorable |
| Estado 2 | Resultado desfavorable | Resultado favorable |

El cambio de estado inicial debe afectar a una propiedad causal relevante, como:

- Un frame de diferencia en la fase de animación.
- Una posición relativa próxima al alcance de contacto.
- Facing.
- Finalización del hitstun.
- Disponibilidad de salto.
- Distancia o altura respecto al borde.
- Inicio o final de la protección de escudo.

Las secuencias A y B conservarán el mismo multiconjunto de mandos cuando sea posible. Se alterará el orden mediante permutaciones físicamente verificadas.

Las raíces deben proceder de un estado exacto reproducible. Se admite un checkpoint del simulador validado o reconstruir el prefijo completo con los inputs originales y la configuración inicial.

### Horizontes

| Banco | L | Objetivo |
|---|---:|---|
| Corto | 2, 4 | Sensibilidad a errores de uno o dos frames |
| Principal | 6, 12 | Comparación de dinámicas candidatas |
| Extrapolación | 18 | Evaluación tras congelación |

Si se utiliza una continuación de 30 frames para etiquetar consecuencias, se fijará la misma política de continuación dentro de cada familia y se documentará si el rival sigue una secuencia abierta o reacciona al estado bifurcado.

Son dos experimentos distintos.

### Etiquetas

Definir tareas binarias independientes y una utilidad numérica por tarea. Por ejemplo:

- Primer contacto favorable antes de L.
- Primer contacto desfavorable.
- Pérdida de stock dentro de la continuación.
- Recuperación conseguida.
- Diferencia de daño acumulado.
- Tiempo hasta recuperar capacidad de actuar.

Para cada una, fijar por anticipado dirección del resultado, tratamiento de simultaneidad y empates.

No ordenar directamente una tupla heterogénea de eventos.

### Métrica cruzada

Si \(V(s,a)\) es la puntuación predicha de una rama:

\[
I =
[V(s_1,A)-V(s_1,B)]
-
[V(s_2,A)-V(s_2,B)].
\]

Medir:

- Acierto de la preferencia individual.
- Acierto de las dos preferencias de cada par.
- Signo correcto de la interacción \(I\).
- Concordancia de las cuatro combinaciones.
- Regret físico al elegir con la predicción.
- Cobertura de familias informativas.
- Resultados con futuro observado frente a futuro predicho.

Los controles incluirán estado sin acciones, acciones sin estado, estado más mando sin dinámica, persistencia, etiquetas barajadas, representación aleatoria y S.

La cabeza de lectura se ajustará exclusivamente con las raíces de entrenamiento. Todas las ramas y continuaciones de una raíz pertenecerán a la misma partición.

Los intervalos se agruparán por partida de origen y familia.

### Puerta propuesta

Mantener el umbral de desarrollo del 60 % como hipótesis inicial para discriminación binaria balanceada.

Exigir también una ventaja positiva con IC emparejado frente al mejor control trivial y comprobar el signo de la interacción.

La comparación `+5 pp frente a la variante sin inversa` pertenece exclusivamente al experimento de la inversa. No debe impedir que una representación estructurada sin cabeza inversa llegue a juego.

## 11.8. Explotación del predictor por el consumidor

### Nueva evidencia

`JC/elites/NATURALES.md:7–27,50–85` y `JC/elites/explotacion/decision.json:13–30`.

La investigación registra:

- 40 tareas naturales.
- 34 orígenes físicos.
- 240 búsquedas.
- 223.560 desenlaces.
- 2.760 reproducciones cotejadas con el entorno original.

Sea \(P\) el coste predicho y \(R\) el coste de la fotografía del desenlace real evaluada por el mismo encoder. Se define el optimismo como \(O=R-P\).

La comparación principal mide cuánto mayor es el optimismo de la red que eligió la secuencia frente a las otras dos redes que juzgan esas mismas acciones.

El cambio de la población inicial a la solución final asciende a:

\[
+0,03838\quad IC95=[0,02314,\ 0,06174].
\]

Las tres semillas presentan signo positivo.

Son unidades de varianza latente normalizada, no puntos porcentuales.

En los mismos 901 candidatos naturales del primer tramo:

| Regla de selección | Resultado |
|---|---:|
| Media final de CEM | 84/120 |
| Mínimo del coste predicho | 80/120 |
| Mínimo del coste observado | **100/120** |
| Algún éxito físico disponible | 101/120 |

La evidencia indica que la optimización puede favorecer errores en direcciones concretas del código sin necesidad de que aumente apreciablemente el error cuadrático total de la predicción.

### Traducción a Melee

Faynt congelado no ejecuta actualmente CEM sobre la dinámica. La transferencia más directa se produce en:

- Consumidores ajustados sobre estados predichos.
- DAgger con el predictor en el bucle.
- PPO sobre una política que observa predicciones.
- Cualquier planificación futura mediante imaginación.

La cola propia correspondiente a \(F+1..F+D\) ya está comprometida. El agente no puede escoger otra cola durante la decisión actual.

Las intervenciones sobre esa cola sirven para diagnosticar la dinámica. Para una búsqueda de acciones desplegable, los primeros candidatos modificables comienzan en \(F+D+1\).

### Experimento M-EXP

Entrenar tres réplicas independientes del predictor.

Para cada consumidor \(P_i\) entrenado con el predictor \(W_i\):

1. Recoger las trayectorias que genera en SIM.
2. Ejecutar los tres predictores sobre exactamente las mismas entradas y mandos permitidos.
3. Comparar predicciones y desenlaces reales por evento y variable relevante.
4. Medir la concordancia de la política con presente verdadero.
5. Intercambiar predictores entre consumidores sin ajustar pesos.
6. Repetir sobre trayectorias exógenas de A y CQ.

Cuando exista una función de coste o valor común, definir:

\[
D_i=O_{ii}-\frac{1}{K-1}\sum_{j\ne i}O_{ij}.
\]

En ausencia de un valor explícito, utilizar errores de puntuación de acciones, calibración de eventos y degradación cruzada de control. No presentar una diferencia de error genérica como prueba de explotación.

Una caída del consumidor al cambiar de mundo puede indicar especialización, sesgo compartido del modelo, incompatibilidad de la representación o dependencia de calibración. El contraste con estados verdaderos y controles exógenos debe separar estas explicaciones.

## 11.9. Gimnasio del predictor de Melee

El diseño de `JC/gimnasio/EVALUACION.md:7–25` debe convertirse en una batería estable de diagnósticos.

| Eje | Prueba en Melee |
|---|---|
| Información | Sondas lineales y MLP para animación, fase, facing, posiciones, velocidades, escudo, hitlag, hitstun y estados de recuperación |
| Intensidad | PCA al 90 % y 99 %, sensibilidad absoluta y relativa a cambios mínimos, ruido y robustez |
| Suavidad predictiva | Error por horizonte frente a persistencia y cinemática sencilla, decoder sobre futuro observado e imaginado |
| Alineación | Distancias latentes frente a similitud física y similitud de decisiones de Faynt |
| Plausibilidad | Vecinos de entrenamiento, distancia relativa a estados observados, proporción fuera del p95 y violaciones de restricciones físicas |

`JC/cambio_local/LECTURA.md:52–100` aporta otra advertencia. La sensibilidad relativa puede disminuir porque aumenta la escala global del código, incluso cuando la sensibilidad absoluta conserva señal útil.

Registrar ambas.

El gimnasio necesita tres distribuciones:

1. Replays humanos Fox.
2. Trayectorias cerradas de políticas con demora.
3. Estados intervenidos y contrafactuales de SIM-BANK.

Las mediciones se repetirán al menos al inicio, alrededor de 500, 1.000, 2.000 y 4.000 actualizaciones y al final del entrenamiento.

No construir una puntuación agregada arbitraria de los cinco ejes.

## 11.10. Qué experimentos deben esperar resultados pendientes

Último estado observado al corte de esta revisión.

| Investigación de Push-T | Estado | Experimento Melee afectado | Si es favorable | Si es negativo o inconcluso |
|---|---|---|---|---|
| **PERMANENCIA** | **Positivo en VIC y SIG** | M-PERM, S-geo, H-geo | Incorporar ya el diagnóstico de variables rápidas | El resultado ya permite esta prioridad |
| **VARIANTES 4B** | **Sin candidato funcional** | INV de cuatro pasos, pérdida del último horizonte | — | Mantener INV de un frame. Aplazar las variantes largas |
| **COMPRESIÓN** | **Negativo en el código denso ensayado** | G1-c | — | Sacarla de la primera ronda |
| PÚBLICAS | Pendiente de selección completa y evaluación a 15k | Variantes SG, EMA, SVReg y Slow SVReg | Trasladar la mejor receta como un único brazo adicional y compararla con INV | Mantener los controles básicos sin ampliar el barrido |
| TERCERA | Pendiente | Reentrenar un encoder contra dinámica pequeña congelada | Ensayar una única variante si conserva control, escala y utilidad frente a su propio padre | Priorizar entrenamiento conjunto y destilación desde representaciones útiles |
| Panel de fase 400 | Pendiente | Inversión adicional en H-geo y estructura explícita | Promover la familia geométrica y probar transferencias entre oponentes | Mantener S-geo como control y reducir la apuesta por una arquitectura concreta |
| Factorial de ejes | Pendiente | Traslación relativa, memoria y actualización geométrica | Adoptar las transformaciones con efecto identificado y plausibilidad física | Conservar estado absoluto y relativo, sin imponer invariancias |
| Capacidad de fase | Prerregistrado | Compresión en dos etapas | Probar predictor grande durante aprendizaje y sustitución controlada | Conservar predictor de referencia y optimizar implementación |
| 4C, ramas supervisadas | Pendiente de cierre completo | Entrenamiento con transiciones contrafactuales de SIM | Añadir una mezcla limitada de ramas reales y un control de igual coste | Mantener el banco como evaluación |
| 4D–4G | Pendientes | Inversa diferencial, estructura, representación auxiliar y localización de interacción | Trasladar solamente candidatos con ventaja funcional y controles adecuados | Evitar enumerar todas las variantes en Melee |
| Cambio local | Pendiente de intervención completa | Gradiente de horizonte largo y pérdida auxiliar local | Añadir un factorial pequeño si mejora información y control conjuntamente | Mantener la receta INV/REC de referencia |
| Actor entrenado en imaginación | Pendiente de resultados físicos | P y RL con WM en el bucle | Ensayar la protección contra explotación que demuestre utilidad física | Mantener P entrenado sobre SIM real mediante DAgger y aplazar imaginación libre |
| Ajuste de élites y parejas | Pendiente | Entrenamiento sobre inversiones de preferencia | Incorporar ranking de parejas con desenlaces ejecutados y controles aleatorios | Conservar evaluación cruzada sin añadir pérdidas de ranking |
| Selector de cómputo y eventos | Pendiente | Inferencia adaptativa y auto-troceo | Evaluar ahorro a igual rendimiento con una salvaguarda de corto horizonte | Mantener actualización por frame |

### Referencias de los veredictos pendientes

- `J4/PRERREGISTRO_PUBLICAS.md:7–28`.
- `J4/PRERREGISTRO_TERCERA.md:3–20`.
- `J4/PRERREGISTRO_CONFIRMAR.md:7–35`.
- `J4/PRERREGISTRO_RAMAS.md:9–19`.
- `J4/PRERREGISTRO_LECTURA.md:7–22`.
- `J4/PRERREGISTRO_HIBRIDA.md:8–28`.
- `JC/panel_fase/PROTOCOLO.md:3–13`.
- `JC/ejes/PRERREGISTRO.md:5–19`.
- `JC/capacidad/PRERREGISTRO.md:3–17`.
- `JC/cambio_local/BORRADOR.md:3–21`.
- `JC/actor/PRERREGISTRO_SUENOS.md:37–47`.
- `JC/actor/PRERREGISTRO_CRUCE.md:7–19`.
- `JC/elites/PARES.md:7–20`.
- `JC/seleccion/PRERREGISTRO.md:13–18`.

En el cribado parcial de PÚBLICAS he leído directamente los nueve JSONL disponibles de 4.000 pasos. Los seis ajustes SG/EMA registrados tienen cero éxitos T50 sobre 40, y `sv1` consigue 2/40. Los otros dos ajustes SVReg registrados tienen cero.

La prueba prerregistrada requiere seleccionar ajustes, continuar hasta 15.000 pasos y comprobar dos semillas. No declararía todavía el fracaso de esas familias.

### Regla de dependencia

> F0, S, CQ, la recogida causal de SIM-TRAJ, el banco contrafactual y la primera comparación de juego pueden comenzar sin esperar ningún veredicto adicional de Push-T. Las extensiones de compresión, imaginación libre, regularización alternativa y automatización temporal se habilitarán mediante una actualización fechada del registro de evidencia antes de iniciar la familia correspondiente en Melee.

Esta regla permite incorporar la investigación paralela sin convertirla en un bloqueo indefinido del proyecto.

---

# D. Estrategia para batir el SOTA y a Mateo

## D1. Separar seis afirmaciones competitivas

El plan todavía utiliza «batir el SOTA» con demasiados significados.

Lo reemplazaría por una tabla de afirmaciones verificables.

| ID | Afirmación | Evidencia necesaria |
|---|---|---|
| S1 | Recuperamos rendimiento perdido por demora | Mejora frente a `A(D)` en rivales comunes |
| S2 | La dinámica predictiva aporta | `S > A` o un modelo aprendido supera al control directo correspondiente |
| S3 | JEPA aporta información útil | `H > S`, y comparación frente a residuo aleatorio y supervisado |
| S4 | Generalizamos mejor a demoras y rivales nuevos | Pesos compartidos congelados, D3/8/18 y rivales reservados |
| S5 | Superamos los resultados publicados por Mateo | Protocolo Yoshi reproducido, panel completo y comparación estadística |
| S6 | Alcanzamos el primer puesto oficial | Rango 1 publicado en Melee Bench |

Añadiría una séptima afirmación independiente para el mejor agente Fox a demora fija contra referencias públicas entrenadas con esa demora.

La victoria en un duelo contra `A(D)` no basta para ella.

## D2. La curva completa D0–18

El barrido actual utiliza once demoras, `S18/farm_scripts/sweep.py:21–24`. La curva final debe recorrer los diecinueve enteros.

Mi propuesta mínima:

| Elemento | Configuración |
|---|---|
| Demoras | 0, 1, 2, …, 18 |
| Agentes | A, mejor política directa generalista, mejor WM |
| Rivales fijos | Phillip GM y `fox_d18_ditto_v4` |
| Partidas | 48 por brazo, demora y rival |
| Total | **5.472 partidas** |
| Uso | Curvas descriptivas y contrastes agregados prerregistrados |

Son 2.736 partidas por rival.

Si el presupuesto obliga a escoger uno inicialmente, priorizaría `fox_d18_ditto_v4` y completaría GM después. Deben conservarse los resultados cuando se refute la ventaja del WM.

### Métricas

\[
AUC_{1:18}=\frac1{18}\sum_{D=1}^{18}S(D).
\]

También informaría:

- `AUC_1_4`, sensibilidad a retrasos pequeños.
- `AUC_5_12`, rango intermedio.
- `AUC_13_18`, régimen largo.
- `S(1)-S(0)`, coste de un único frame.
- `S(18)` con IC.
- Margen de stocks y daño al terminar.
- Curva de frecuencia de timeouts.
- Curva de disponibilidad de recuperación.
- D50 y D50 sostenida.
- Diferencias frente a ambos controles.

Los contrastes confirmatorios por demora individual deben reservarse a las demoras elegidas de antemano. Las demás serán descriptivas o utilizarán bandas simultáneas.

## D3. Propuesta de F6 coherente

Esta es mi alternativa principal a la rejilla de Fable.

### Bloque confirmatorio de checkpoints

| Dimensión | Valor |
|---|---|
| Brazos científicos | A, S, mejor WM identificado, mejor C generalista con información equivalente |
| Demoras | 6, 12, 18 |
| Rivales | `fox_d18_ditto_v4`, `fox_d18_imitation_v3` |
| Partidas por celda | B96p, 48 pares de puertos |
| Total por brazo | 576 |
| Total | **2.304 partidas** |

Para el contraste específico de extrapolación a D18, añadir dos bloques B96p por rival a los dos brazos WM y C.

Coste adicional:

\[
2\ \text{brazos}\cdot2\ \text{rivales}
\cdot2\ \text{bloques}\cdot96
=768.
\]

**Total recomendado de F6: 3.072 partidas.**

El contraste agregado utiliza el primer bloque balanceado de todas las celdas. El contraste D18 utiliza todos sus bloques adicionales.

Así se evita cambiar accidentalmente el peso de D18 en H1–H3.

Es una propuesta mía de diseño y presupuesto, todavía sujeta a la medición efectiva de varianza y correlaciones de desarrollo.

### Hipótesis

Sea `W*` el modelo predictivo seleccionado antes del cierre y `C*` el mejor alumno generalista seleccionado sin utilizar resultados reservados.

| Hipótesis | Contraste | Criterio |
|---|---|---|
| H1 | `W* − A` | Score positivo con IC95 >0 y relevancia práctica de +10 pp y +0,5 stocks |
| H2 | `W* − S` | IC95 de score >0 |
| H3 | `W* − C*` | IC95 >0 y estimación puntual ≥10 pp |
| H4 | `W* − C*` a D18 | IC95 >0, pesos sin ajuste específico a D18 |
| H5 | `W* − C*` por rival reservado | Signo positivo en ambos y contrastes individuales prerregistrados |

La condición de margen de H1 debe definirse como coprimaria real o como requisito práctico secundario. Si se considera coprimaria, se exige evidencia para ambos indicadores y se calcula la potencia conjunta.

La tesis **específica de JEPA** requiere que `W*` incluya efectivamente el componente aprendido y supere los controles de representación correspondientes. Si `W*` es S, H2 carece de sentido y se comunica como hipótesis no aplicable.

Si el mejor alumno generalista resulta ser una versión sin cola, conservaría adicionalmente `CQ-full` como control obligatorio de información.

### El problema de las tres semillas

F6 certifica inicialmente checkpoints.

Para elevar la afirmación a receta de entrenamiento incorporaría una campaña adicional, condicionada al resultado y al presupuesto.

| Opción | Diseño | Coste |
|---|---|---:|
| Estabilidad inicial | WM, S y C, tres semillas, dos D, dos rivales, B48 | 1.728 partidas |
| Confirmación de receta | WM y C, siete semillas, dos D, dos rivales, B48 | 2.688 partidas |
| Confirmación amplia | Cinco semillas, 576 partidas por brazo y semilla, dos brazos | 5.760 partidas |

Estas cifras excluyen entrenamientos y deben ajustarse tras medir la dispersión real.

La primera opción permite estudiar estabilidad. La segunda tiene una perspectiva estadística más favorable si los supuestos de potencia de A20 son razonables.

## D4. Batir a Mateo en Yoshi

La referencia prioritaria es `yoshi-rl-2-delay@125`.

No utilizaría únicamente los ceros históricos a D4 y D10 ni exclusivamente la línea `own-rl` de Mateo.

### Panel mínimo

| D | Rival | Referencia |
|---:|---|---:|
| 0 | Fox anti-Yoshi | 48/48 |
| 1 | Fox anti-Yoshi | 42/48 |
| 2 | Fox anti-Yoshi | **51/64** |
| 2 | Phillip Yoshi | **59/64** |
| 2 | Phillip Master Fox | **60/64** |
| 4 | Fox anti-Yoshi | 0/48 de la política D0 adaptada mediante own |
| 10 | Fox anti-Yoshi | 0/48 |
| 10 | Phillip Yoshi | 3/48 |
| 10 | Arena Yoshi | 4/48 |
| 12 | Platinum Fox | **23/32** |
| 12 | Diamond Fox | 23/32 |
| 12 | Master Fox | **8/32** |
| 12 | Phillip Yoshi | 1/48 en E38 periódico |

Mantendría las referencias de distintos modelos en columnas independientes. No existe un único checkpoint de Mateo que haya producido todos esos resultados.

### Por qué el umbral de Fable es insuficiente

La estimación histórica de 51/64 equivale a 79,69 %. Su IC95 Wilson es aproximadamente [68,29 %, 87,73 %].

En 96 partidas nuevas, para resultados binarios independientes y sin empates:

| Objetivo | Victorias mínimas aproximadas |
|---|---:|
| Wilson inferior >65 % | 72/96 |
| Wilson inferior >79,69 % | 85/96 |
| Fisher bilateral <0,05 frente a 51/64 | 88/96 |
| Fisher bilateral frente a 59/64 | 95/96 |
| Fisher bilateral frente a 60/64 | 96/96 |

Son ejemplos de la dificultad estadística de superar proporciones históricas ya muy altas. La prueba exacta no debe aplicarse mecánicamente si los valores publicados incorporan medios puntos por empates o si la dependencia entre partidas no es despreciable.

El criterio actual de Fable sirve para una categoría de «rendimiento próximo a Mateo».

Propondría tres niveles.

1. **Réplica competitiva.** Igualar o superar el recuento publicado bajo el protocolo histórico y mantener rendimiento relevante en un bloque nuevo.
2. **Superación de la referencia publicada.** Intervalo sobre la diferencia frente a la referencia, comunicando la incertidumbre histórica y el protocolo.
3. **Victoria directa.** Duelo contra los pesos reales de Mateo con igual demora y condiciones verificadas.

### Los ceros de Mateo

Los cálculos de Fisher para los objetivos de `01:145` son razonables en el supuesto binario:

- 12/48 frente a 0/48, p bilateral aproximadamente 0,000223.
- 10/64 frente a 0/64, p aproximadamente 0,001335.

Pero la comparación a D12 frente al antiguo 0/64 de E36 resulta demasiado débil como único objetivo. Han aparecido referencias posteriores.

Superar un cero histórico debe presentarse como una mejora en un régimen difícil, manteniendo los resultados de las mejores políticas posteriores en la misma tabla.

### Estrategia de entrenamiento Yoshi

La ruta con mayor probabilidad de acercarse a Mateo probablemente incluye adaptación de la política y RL.

E41 demuestra que la línea Faynt previamente entrenada por RL conserva una enorme ventaja frente al mejor checkpoint de la línea propia de Mateo a D2: 63/64 en el duelo correspondiente.

Esto sugiere ensayar:

1. Política Faynt-Arena Yoshi de referencia.
2. Adaptación supervisada o destilación con demora.
3. PPO corto con una referencia fuerte.
4. Dinámica estructurada y WM como módulos adicionales.
5. Pool de versiones anteriores y rivales difíciles.
6. Selección de checkpoint mediante panel, incorporando la evidencia de E47.

Es improbable que seis GPU-h asignadas genéricamente a la pista Yoshi permitan reproducir la ventaja de toda la trayectoria de entrenamiento de Mateo.

## D5. Melee Bench oficial y neutral2

La evidencia local de neutral2 es suficientemente prometedora para justificar una pista independiente.

| Métrica | Evidencia |
|---|---:|
| SIM Fox BF/FD | 141–50–1 |
| Score | 73,70 % |
| Timeouts internos | 92/192 |
| Overlay BT local | +175 Elo aproximadamente |
| Sensibilidad por trayectoria única | +101,7 Elo aproximadamente, IC [−69,4, +264,1] |

Referencias: `W/research/fox_neutral2/confirm192/README.md:6–40`, `W/research/fox_neutral2/faynt32_dolphin/README.md:3–28`.

El ensayo Dolphin histórico tuvo 32 lanzamientos, tres cortes y 29 partidas terminadas. Las 24–5 se reducían a 12–3 al considerar únicamente 15 trayectorias únicas.

Esta es la deuda de evidencia más importante de la candidatura oficial.

### Campaña recomendada

1. Verificar equivalencia entre la implementación presentada y la evaluada.
2. Utilizar el runner corregido de gatillos de E30.
3. Variar explícitamente la semilla de política en la campaña local.
4. Balancear BF/FD y puerto.
5. Verificar la tasa de trayectorias repetidas.
6. Registrar todos los cortes externos.
7. Separar los resultados contra Faynt, GM y CPU9.
8. Calcular el overlay local con y sin agrupación de trayectorias repetidas.

Mantendría el objetivo de al menos cien partidas directas válidas para una afirmación competitiva fuerte frente a Faynt.

El resultado oficial solamente puede obtenerse mediante la aceptación y ejecución del entrante por parte del proyecto de Mateo.

## D6. Dolphin y concordancia entre motores

### Presupuesto temporal

Utilizando 28.923 frames como aproximación de partida completa y 16,4 frames/s:

| Partidas | Horas secuenciales |
|---:|---:|
| 16 | 7,8 |
| 24 | 11,8 |
| 64 | 31,4 |
| 96 | 47,0 |
| 100 | 49,0 |
| 216 | 105,8 |

La paralelización puede reducir el tiempo de pared.

Para que una partida completa quepa en los 25 minutos de `fast`, se necesita un promedio de aproximadamente 19,28 frames/s, sin reservar margen adicional para carga y cierre.

Los resultados anteriores de aproximadamente 19,9 frames/s con tres instancias son prometedores. Conviene comprobar el percentil inferior del rendimiento por partida.

Un timeout local de 40–45 minutos puede ser razonable para medir validez científica en esta máquina, siempre diferenciándolo del límite oficial.

### Prueba de concordancia

Utilizaría la diferencia de efectos:

\[
\Delta_{\mathrm{transferencia}}=
(S_T-S_A)_{\mathrm{SIM}}
-
(S_T-S_A)_{\mathrm{Dolphin}}.
\]

Compararía las mismas reglas, escenarios y oponentes.

Una primera propuesta de margen de equivalencia sería ±10 pp de score. El margen debe quedar fijado antes de la campaña y acompañarse de su cálculo de potencia.

Con 16–24 partidas por brazo, el resultado normalmente servirá para detectar problemas gruesos de compatibilidad. Con 64 partidas todavía puede resultar insuficiente para demostrar equivalencia estrecha.

### Orden de inversión Dolphin

1. Validación técnica de inputs y mandos.
2. Neutral2 contra Faynt D0.
3. Mejor candidato retrasado frente a controles en D2 y D12.
4. Confirmación D18 frente a Phillip ditto cuando exista una señal suficiente en SIM.

El cuarto punto es importante si se quiere sostener una afirmación de liderazgo en demora alta.

## D7. stomped.dev y tiempo real

Recomiendo conservar stomped como demostración externa posterior a la validación local.

`E/E08-stomped-clone.md:19–31` registra 8 victorias en 36 partidas terminadas y 26 desconexiones.

`E/E41-own-rl-d2.md:18` explica que un host situado en AWS Virginia obtiene uno o dos frames de retraso.

Estos dos entornos no son comparables directamente.

El protocolo debería registrar:

- Región y fecha.
- RTT mediano y percentiles.
- Lead solicitado.
- Demora efectiva de aterrizaje.
- Mandos tardíos y descartados.
- Frames repetidos.
- Distribución de oponentes.
- Desconexiones y partidas completadas.
- Latencia del sistema completo.

`M/train/meleebot/stomped.py:171–209,263–266,339–350` utiliza una anticipación `lead`. La orden enviada desde F se programa para F+lead. Por tanto, en la convención del proyecto:

\[
D=lead-1.
\]

Aplicar además una cola artificial D en el bot duplicaría la demora.

Para stomped se necesita una rama que reciba la observación disponible, utilice los mandos ya enviados y calcule el presente esperado para el lead efectivo.

Mantendría el requisito de autorización antes de cualquier conexión externa.

---

## D8. ¿Cabe el proyecto en el hardware disponible?

### Tiempo de granja

La fórmula básica es:

\[
\text{horas}=
\frac{\text{partidas}\cdot\text{frames medios}}
{3600\cdot\text{frames/s agregados}}.
\]

El plan utiliza 10.000 frames por partida. Es una aproximación optimista para algunos enfrentamientos Fox.

`W/research/fox_neutral2/confirm192/README.md:22–40` registra 4.549.215 frames en 192 partidas, aproximadamente **23.694 frames por partida**.

| Volumen | 10k frames a 1.000 f/s | 10k a 700 f/s | 23.694 a 700 f/s | 23.694 a 393 f/s |
|---|---:|---:|---:|---:|
| 2.304 partidas | 6,4 h | 9,1 h | 21,7 h | 38,6 h |
| 3.072 partidas | 8,5 h | 12,2 h | 28,9 h | 51,4 h |
| 5.472 partidas | 15,2 h | 21,7 h | 51,5 h | 91,6 h |
| 9.400 partidas | 26,1 h | 37,3 h | 88,4 h | 157,4 h |
| 14.000 partidas | 38,9 h | 55,6 h | 131,6 h | 234,5 h |

Son escenarios de sensibilidad. Los enfrentamientos contra Phillip, los predictores nuevos y los brazos con sombra tendrán perfiles distintos.

El rendimiento agregado de 700–1.000 f/s todavía necesita validación en esas condiciones.

### Tiempo de implementación

He sumado las estimaciones explícitas en días de las 61 tareas del roadmap. Las tareas expresadas exclusivamente en horas quedan fuera de esta suma.

| Fase | Días explícitos en 10 |
|---|---:|
| F0 | 17,75 |
| F1 | 6,50 |
| F2 | 10,50 |
| F3 | 2,50 |
| F4 | 2,75 |
| F5 | 3,50 |
| F6 | 3,50 |
| **Total** | **47,00 días** |

`08:64–75` estima 23–33 días de agente y 3–4 semanas.

El propio roadmap requiere aproximadamente 47 días de esfuerzo por sus estimaciones individuales, antes de añadir las campañas expresadas en horas. El paralelismo puede reducir tiempo de calendario, pero necesitaría una asignación explícita de recursos y dependencias.

En particular, «F0 completo durante la primera semana» no está respaldado por sus propias duraciones.

### F5 está infrapresupuestada

La suma de las tareas explícitas de F5, excluyendo Yoshi, arroja:

| Componente | Partidas |
|---|---:|
| F5-1 común | 1.728 |
| F5-1 duelo | 576 |
| Interpolación | 384 |
| F5-2 semillas | 864 |
| F5-3 curva | 2.736 |
| F5-5 neutral2 | 1.536 |
| **Total** | **7.824** |

Faltan todavía las partidas de F5-Y, posibles ampliaciones y Dolphin.

El máximo presupuestado de 7.000 en `05:302` ya queda superado al ejecutar todas esas tareas.

### Veredicto sobre recursos

| Objetivo | Viabilidad local |
|---|---|
| Aislar el efecto D1 | Alta |
| Implementar y validar el arnés causal | Alta, con correcciones |
| Entrenar S y controles directos pequeños | Alta |
| Probar INV, REC y H-geo | Alta con carga de datos por bloques |
| Comparación cerrada inicial | Alta |
| Curva Fox completa D0–18 | Viable como campaña prolongada |
| Confirmación de checkpoints | Viable |
| Confirmación sólida de recetas con varias semillas | Costosa |
| Superar al mejor Yoshi de Mateo con RL | Incierta y probablemente fuera del presupuesto inicial |
| Dolphin oficial D0 | Viable si se resuelve la tasa de cortes |
| Dolphin completo a varias demoras | Costoso |
| Todas las pistas simultáneamente dentro de 33 GPU-h | Poco creíble |

No encuentro una razón para exigir RunPod antes del primer resultado científico útil. La decisión debe llegar después de medir posiciones/s, VRAM, memoria y duración real.

## D9. Campaña recortada que ejecutaría primero

Mi recomendación es comprometer inicialmente un máximo de **3.072 partidas de SIM**, además de tests técnicos y entrenamientos.

| Fase | Diseño | Partidas |
|---|---|---:|
| F0a | Fox D0/1/2, dos condiciones de own, contra Arena D0 | 288 |
| F0b | Neutral2 D0/1/2 bajo la configuración homogénea | 144 |
| F0c | A contra Platinum D0/2/6/12 | 192 |
| F2a | SIM-TRAJ original, seis demoras | 432 |
| F3a | A, A0, E, Ea, Xp, Xz en D2/12, rival común | 576 |
| F4a | A, C0, CD2 en dos formatos | 288 |
| F3b | A, L0, S, WM candidato, CQ, CD en D2/12 y dos formatos | 1.152 |
| **Total** | | **3.072** |

Los tamaños corresponden al cribado. No permiten declarar refutaciones científicas definitivas.

Los estados y checkpoints para esta campaña necesitan un presupuesto de entrenamiento separado, medido durante los primeros 200 pasos de cada receta.

### Qué recortaría inicialmente

- DYN-G1-c.
- Todas las variantes públicas SG/EMA/SVReg simultáneas.
- MPC.
- K=4 robusto.
- RL con modelo aprendido en el bucle.
- Tres iteraciones automáticas de DAgger.
- La campaña Yoshi completa.
- Las 216 partidas Dolphin antes de conocer al candidato.
- La apertura del sello E1.
- Las 1.536 partidas de neutral2 sobre todos los ganadores y demoras.

### Qué conservaría incluso con presupuesto reducido

- Réplica homogénea D0–D1.
- Paridad temporal y aleatoriedad.
- Oráculo de presente verdadero.
- Diagnóstico de simulador sombra.
- S y CQ-full.
- W1-L publicado como control histórico.
- Una variante híbrida con estructura geométrica.
- Banco contrafactual cruzado.
- Consumidor con caché verdadera y predicha.
- Un contraste reservado a D18.

Ese conjunto ofrece la mayor cantidad de información científica por hora de granja.

---

# E. Mis diez cambios prioritarios

| Prioridad | Cambio | Ficheros principales |
|---:|---|---|
| **1** | Corregir el contrato temporal, la inicialización de E y el aislamiento de aleatoriedad entre cerebros, carriles y observadores | `04:45–211`, `07:25–80` |
| **2** | Medir inmediatamente Fox D0–D1–D2 con `own`, lotes y RNG homogéneos. Añadir los oráculos E/Ea/Xp y los controles CD2/CQ sin esperar al rescate de JEPA | `00:96–109`, `05:59–78,157–205` |
| **3** | Separar S, L2-Z, H, H-RND y CQ-full para identificar la aportación de la representación y de la información disponible | `02:26–66,115,173–190` |
| **4** | Incorporar PERMANENCIA, ARMÓNICOS, VARIANTES y el gimnasio actualizado. Dar prioridad a una dinámica estructurada con residuo aprendido | `02:50–126`, nuevo `11` |
| **5** | Sustituir SIM-BANK por un banco cruzado estado×orden, con desenlaces físicos verificados y controles de atajos | `03:140–168`, `05:136–138`, `07:94–112` |
| **6** | Añadir el diagnóstico de explotación del consumidor, la matriz de cachés y el intercambio entre predictores independientes | `02:163–171`, `05:132–145,216–218`, `09:95–102` |
| **7** | Reconstruir F5/F6 con cuatro brazos científicos, rivales fijos, D18 suficientemente muestreada y ausencia de exclusión por score observado | `01:73–115`, `05:233–287`, `06:123–158` |
| **8** | Corregir la referencia de Mateo, especialmente la receta real E41, Platinum 23/32 de E38, las cifras de E44 y la evidencia de ciclos de E47 | `00:126–130`, `01:117–153`, `05:271–273` |
| **9** | Proteger el sello E1, los registros persistentes y el aislamiento WSL. Corregir R-PAR, las entradas Faynt y los presupuestos de memoria y almacenamiento | `03:7–78`, `04:13–43`, `08:29–112`, `10:121–124` |
| **10** | Reescribir el roadmap con dependencias ejecutables, pruebas exactas y presupuesto medido. Empezar por las 3.072 partidas de cribado | `05:293–304`, `08:60–94`, `10:32–148` |

---

# Dictamen final para Fable

Mantendría la ambición del proyecto. Hay una oportunidad científica real precisamente porque la degradación de Faynt-Fox comienza en un solo frame, porque ya existe una dinámica estructurada pequeña que conserva información útil y porque las mejores políticas de Mateo siguen ofreciendo puntos de comparación muy difíciles en determinadas demoras.

Pero cambiaría la hipótesis principal de trabajo.

**La evidencia actual favorece investigar una dinámica predictiva con estructura explícita, variables rápidas preservadas y un consumidor consciente de la incertidumbre.** La contribución específica de JEPA debe demostrarse incrementalmente frente a esa solución y frente a una política directa con información equivalente.

Mi orden de confianza actual sería:

| Línea | Prioridad |
|---|---|
| Política directa multidemora con cola completa | Muy alta |
| Dinámica estructurada de un frame | Muy alta |
| Híbrido geométrico con residuo aprendido | Muy alta |
| Consumidor adaptado mediante trayectorias reales de SIM | Alta |
| PPO corto desde una política fuerte | Alta para competitividad |
| JEPA puro rescatado mediante inversa | Alta como investigación |
| Sustitución del predictor por otro 10× menor | Baja |
| Planificación libre en imaginación | Posterior a demostrar fiabilidad contrafactual |

El descubrimiento más importante de Push-T para este proyecto es que **una representación puede conservar mucha información, predecirse con precisión y seguir siendo incapaz de anticipar correctamente qué acción cambiará el resultado**.

En Melee, el experimento decisivo consiste en averiguar si la imaginación de los D frames comprometidos modifica las decisiones de Faynt en la dirección correcta, especialmente cuando un único frame cambia el desenlace.

Diseñaría todo el proyecto alrededor de esa pregunta, manteniendo abierta la posibilidad de que el mejor bot competitivo termine utilizando una política directa o una solución híbrida.