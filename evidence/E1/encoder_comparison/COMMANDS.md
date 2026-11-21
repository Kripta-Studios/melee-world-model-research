# Comandos ejecutados

Entorno: `../ebook-to-audio/.venv/Scripts/python.exe -X utf8`. Los seis runs escribieron en
`D:/melee-data/e1_encoder_comparison`.

Base, para `S ∈ {0,1,2}`:

```powershell
python pilot/e1/train.py --arm q --cache D:/melee-data/cache/e1_smoke `
  --runs-root D:/melee-data/e1_encoder_comparison --name q_prereg_sS --label q_prereg --seed S `
  --enc-kind prereg --batch 128 --max-steps 300 --lr 0.001 --anchor-stride 4 --regime mix `
  --eval-regimes I_full,I_human --precision fp32 --attn math --device cuda --log-every 50
```

Alternativo, para `S ∈ {0,1,2}`:

```powershell
python pilot/e1/train.py --config pilot/e1/configs/q_prereg16.json `
  --cache D:/melee-data/cache/e1_smoke `
  --projectiles D:/melee-data/cache/e1_smoke_items/projectiles.npy `
  --runs-root D:/melee-data/e1_encoder_comparison --name q_prereg16_items_sS `
  --label q_prereg16_items --seed S --batch 128 --max-steps 300 --lr 0.001 --anchor-stride 4 `
  --regime mix --eval-regimes I_full,I_human --precision fp32 --attn math --device cuda --log-every 50
```

Resumen:

```powershell
python pilot/e1/encoder_comparison.py --base-runs <tres runs q_prereg> `
  --alt-runs <tres runs q_prereg16_items> --cache D:/melee-data/cache/e1_smoke `
  --projectiles D:/melee-data/cache/e1_smoke_items/projectiles.npy `
  --out-dir evidence/E1/encoder_comparison
```

Los argumentos expandidos y las rutas absolutas quedan además en el `config.json` de cada run y en
`manifest.json`.
