# Dolphin: política humana de contacto v1

Una partida de desarrollo congelada contra CPU 9 en Battlefield terminó 0–4. El candidato causó 8 % de daño;
el rival conectó primero en el frame 115. Las cuatro muertes llegaron después de recibir daño y no se
infirieron autodestrucciones.

El transporte fue válido: 2.977 mandos, cero valores no finitos y cero valores fuera de rango. El fallo fue
conductual. Dentro de alcance, 358 de las decisiones fueron `SHIELD`, ocho `ATTACK` y ninguna otra macro;
fuera de alcance se activó `WAIT` 360 veces. Esto confirma que la ventana supervisada de v1 no basta para una
política completa y que su balanceo por clase favoreció una conducta defensiva sin progresión.

Decisión: **NO-GO v1, sin réplica**. Se conserva el hash del replay pero no se publica el binario ni ninguna
ruta local. Los artefactos exactos de política, adaptador y arnés están fijados por el freeze de la partida.
