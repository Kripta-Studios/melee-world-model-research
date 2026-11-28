"""El análisis reproduce las tasas de error y de potencia de R5 dentro del error de Monte Carlo (T-07).

Escala de réplicas con la variable de entorno E3_MC_SCALE (por defecto 0,15: unos minutos en CPU; 1,0 es la
corrida del informe, unos 25 min). Criterio: |obtenido − objetivo| ≤ 4 desviaciones típicas de Monte Carlo.

  python -X utf8 -m unittest discover -s pilot/e3/tests -p "test_power*.py" -v
"""
from __future__ import annotations

import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import power_mc  # noqa: E402

SCALE = float(os.environ.get("E3_MC_SCALE", "0.15"))
Z_MAX = 4.0


class TestPowerReproduction(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.res = power_mc.run_all(R_scale=SCALE, B=int(os.environ.get("E3_MC_B", "1000")))["table"]

    def test_all_targets_within_mc_error(self):
        bad = {k: v for k, v in self.res.items() if abs(v["z"]) > Z_MAX}
        for k, v in sorted(self.res.items()):
            print(f"{k:36s} obtenido={v['obtenido']:.4f} R5={v['objetivo_R5']:.4f} R={v['replicas']} z={v['z']:+.2f}")
        self.assertEqual(bad, {})


if __name__ == "__main__":
    unittest.main()
