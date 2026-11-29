# Avisos de terceros

Este paquete contiene solo un parche de integración y política. No redistribuye
pesos, código de `Faynt-Tournament`, Dolphin, libmelee ni otros artefactos de
terceros.

Al aplicarlo, el operador sigue usando las dependencias ya fijadas por
`melee-llm`. Según `docs/bots.md` del commit base:

- `Na00s/Faynt-Tournament` (`d209617`) se distribuye bajo MIT para el código que
  usa este wrapper.
- Los pesos `frisson-labs/Faynt-*` se distribuyen bajo MIT.
- El parche no usa ni copia el Dolphin modificado GPL-2.0+ de Faynt-Tournament.

No se cambia, sustituye ni amplía ninguna licencia upstream. La ausencia de un
fichero `LICENSE` en la raíz de `melee-llm` también se conserva: este paquete no
pretende relicenciar el repositorio del operador.
