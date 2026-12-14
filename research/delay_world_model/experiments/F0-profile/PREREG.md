# Prerregistro de F0-profile

Contrato SHA-256 `b0f47fbc80b80261438931bcd83542d1a09e64cf2d3b5fbf5058b75711680464`.
Se programan 336 partidas. Grupo F0-profile, semilla 1.
Los detalles de celdas, demoras, rivales, orientaciones y versiones constan en contract.json.

## Análisis

Las partidas con fallo y respuesta causal se conservan. Se informa la fiabilidad por separado.
Se promedian primero las orientaciones y se ponderan por igual demora, rival y escenario.
Se usan 10.000 réplicas de Rao-Wu con semilla 1, conservando juntos los bloques emparejados.
Los intervalos nominales y las decisiones corregidas se informan por separado.
Se prohíbe decidir por resultados parciales.

## Contrastes

Uso técnico, recogida o panel descriptivo. Sin contrastes de hipótesis.

## Especificación completa

```json
{
  "analysis_inputs": {
    "F0-profile": "b0f47fbc80b80261438931bcd83542d1a09e64cf2d3b5fbf5058b75711680464"
  },
  "arms": [
    "A",
    "E-full",
    "E-matched",
    "Es",
    "Xp"
  ],
  "campaign_seed": 1,
  "code_rev": "0bcb89218e133be898e75cb82ced7745d6d824584d11acd0f3c59ccdd37629d8",
  "contract_sha": "b0f47fbc80b80261438931bcd83542d1a09e64cf2d3b5fbf5058b75711680464",
  "contrasts": [],
  "d50_threshold": 0.5,
  "decisions": {},
  "equivalence": 0.05,
  "estimator": "paired, equal weights for delay x rival x stage, paired ports first",
  "exp_id": "F0-profile",
  "failure_limits": {
    "frame_fraction": 0.001,
    "game_fraction": 0.02
  },
  "games": 336,
  "hierarchy": "Rao-Wu bootstrap-t and paired Student t over training seeds",
  "keep_fallback": true,
  "no_peeking": true,
  "nominal_level": 0.95,
  "pair_group": "F0-profile",
  "recovery_denominator_lower": 0.1,
  "refutation": {
    "T1": 0.1,
    "T2": 0.05,
    "T3": 0.05
  },
  "requires_decision": false,
  "resampling": {
    "draws": 10000,
    "interval": "percentile",
    "method": "Rao-Wu",
    "pvalue": "one-sided centered bootstrap with plus-one correction",
    "seed": 1,
    "unit": "seed"
  },
  "saturation": [
    0.1,
    0.9
  ],
  "schema": "dwm-prereg/1",
  "simultaneous": {
    "family_alpha": 0.05,
    "fixed_alpha": 0.025,
    "holm": [
      "H2",
      "H2z"
    ],
    "holm_alpha": 0.025,
    "sequence": [
      "H1",
      "H3",
      "H4",
      "H5"
    ]
  }
}
```
