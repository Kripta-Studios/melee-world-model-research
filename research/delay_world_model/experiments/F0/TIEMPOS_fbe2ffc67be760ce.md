# Tiempo de las reservas técnicas de Melee

El reloj local va desde la solicitud de la máquina hasta su eliminación comprobada. El proveedor informa por separado del tiempo facturado de GPU y del importe de disco. Su desglose puede llegar con retraso. El [registro de costes](COMPUTO_8647a06f30c0.md) recoge los importes y los márgenes de seguridad.

| Sesión | Local (s) | GPU facturada (s) | Asignación (s) | Preparación y subida (s) | Entre envíos (s) | Envío hasta descarga (s) | Sin recibo (s) | Cierre (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 604 | pendiente | 2 | 326 | 3 | 263 | 0 | 10 |

La resolución de los sellos UTC es de un segundo. La preparación incluye el arranque del servicio y la verificación del paquete hasta que acepta trabajo. Entre envíos se incluyen las verificaciones locales, la preparación de campañas y los controles previos a cada solicitud. La ventana sin recibo, si existe, incluye el cierre de esa sesión.

## Desglose de cada entrega

| Sesión | Envío | Trabajo | Estado | Ventana local (s) | Ejecución remota (s) | Descarga (MB) |
|---|---:|---|---|---:|---:|---:|
| 1 | 1 | bootstrap | correcto | 42 | 34.224 | 0.002 |
| 1 | 2 | G-ARNES | fallido | 221 | 214.289 | 0.020 |

El tiempo de ejecución remota usa el reloj monotónico del trabajador e incluye las comprobaciones del trabajo. Está incluido en el intervalo local hasta la descarga. El resto del intervalo comprende el despacho, la espera de la respuesta, la transferencia y su verificación local. Con la resolución de los sellos puede haber diferencias inferiores a un segundo en sentido inverso.

Una partida técnica se mide dentro de un trabajo de tipo cell. Para obtener su velocidad se utilizan los frames y el tiempo del simulador. Esta tabla sirve para planificar la duración de futuras reservas. El [detalle verificable](TIEMPOS_fbe2ffc67be760ce.json) referencia cada recibo.
