# Estudiante táctico propio

MLP pequeño entrenado desde inicialización aleatoria para imitar el maestro
propio `TacticalPolicy`. Combina estados de replays públicos train/val,
perturbaciones off-policy (DAgger offline) y una rejilla contrafactual balanceada
de approach/contact/recovery. La validación usa IDs completos del split val y se
declara explícitamente como validación de desarrollo, nunca como test independiente.

```powershell
python -m research.fox_contact.student.build_dataset <TRAIN_VAL_DATASET> research\fox_contact\student\artifacts
python -m research.fox_contact.student.train research\fox_contact\student\artifacts\student_samples.npz research\fox_contact\student\weights
pytest -q research\fox_contact\student\test_student.py
```

Integración Dolphin standalone:

```python
from research.fox_contact.student.dolphin_adapter import StudentDolphinPolicy
policy = StudentDolphinPolicy("research/fox_contact/student/weights/student_policy.npz", port=1, opponent_port=2)
controller_dict = policy.act(game_state)
```

La precisión offline mide fidelidad al maestro, no habilidad competitiva. La
prueba causal correcta siguiente es un head-to-head standalone en arena contra
CPU 9 con puertos y stages contrabalanceados; no requiere el maestro en runtime.

Los directorios `artifacts*` son cachés privados regenerables y están ignorados:
incluyen IDs de replay. Los `.pt/.ts` también se ignoran porque el metadata de
depuración de TorchScript puede incluir rutas locales. La entrega portable es
el `.npz`, que contiene sólo arrays numéricos con nombres de tensores.
