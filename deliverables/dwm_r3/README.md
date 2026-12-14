# Cambios del simulador para Melee R3

El código de la granja vive fuera de este repositorio. Este [parche](0001-dwm-r3.patch) conserva los **41 archivos** cambiados durante R3, con 33 altas y 8 modificaciones. El [manifiesto](manifest.json) identifica la huella SHA-256 de cada archivo de entrada y salida. No hay pesos, datos de partidas, bibliotecas compiladas ni credenciales.

## Base exacta

El punto de partida fue la copia de `melee-llm-neutral2-pr` tomada antes de T-F0-01 sobre `mateo19182/melee-llm@b35e35e49cd49d50d4a35799e0d5eea9f37c6e3b`. La copia ya contenía los cambios locales de Neutral2. El fichero [m_base_tree.json](../../research/delay_world_model/registry/baselines/m_base_tree.json) determina los bytes de esa base. Usar solo el commit público o el paquete histórico de Neutral2 para otra revisión no garantiza la misma base.

| Comprobación | SHA-256 |
|---|---|
| Árbol de fuentes previo, con Neutral2 | `dafec712215472b0659fe9a272ad0e77235a41d4ba68e6148b70afe5384a3f0b` |
| Árbol de granja tras R3 | `74d8db73b89cace6bb6f52f50e30046313aabe88b76af1901ded202d73564c89` |
| Parche | `af8bbbfb5f515d9016524291239aa1946b377169898ca9e4f2832b9da7597971` |
| Revisión conjunta de DWM y MD | `58d7ffc9c270e44dfdad2b904a5d8a80c9522083c364c5a5b5ebe464842bc6d6` |

## Comprobación de entrega

Se construyó el parche sobre un índice temporal, separado de los repositorios de trabajo. Se comprobó su aplicación, se cotejaron los 41 archivos resultantes byte a byte con la granja usada y se revirtió en el mismo índice. La huella del árbol de entrada se recuperó exactamente. Se conservaron los finales de línea de cada archivo.

Para reproducir la comprobación en otra máquina se necesita una **copia desechable** de la base verificada, sin convertir finales de línea. La copia de referencia `~/melee-farm/melee-llm-base` debe permanecer intacta. Desde la raíz de la copia desechable, con `W` apuntando a este repositorio, la comprobación previa se ejecuta así.

```bash
git -c core.autocrlf=false apply --check --whitespace=nowarn "$W/deliverables/dwm_r3/0001-dwm-r3.patch"
```

La copia de trabajo del equipo original y el espejo de WSL ya contienen estos cambios. Aplicarlos de nuevo allí duplicaría la operación. Para retomar una campaña se debe consultar el [estado de las tareas](../../research/plan_sota_melee/ESTADO_Y_REANUDACION.md).
