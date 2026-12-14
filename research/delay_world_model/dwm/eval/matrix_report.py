"""Descriptive F1 tables from audited, already frozen results. No selection."""
import csv
import io
import os
from pathlib import Path

from dwm.registry.records import sha, file_sha
from dwm.eval.probes import publish_once


def tidy(d):
    for key,row in d["table"].items():
        for group in ("scores","random_minus_model"):
            for metric,est in row.get(group,{}).items():
                yield [group,*key.split("/"),metric,est]
    for tab in ("seed_means","contrasts"):
        for key,row in d[tab].items():
            model,rep,head,role,field=key.rsplit("/",4)
            for metric,est in row.items():
                yield [tab,model,rep,head,role,field,metric,est]


def spreadsheet(d):
    stream=io.StringIO()
    table=csv.writer(stream,delimiter="\t",lineterminator="\n")
    table.writerow(["grupo","modelo_o_contraste","representacion","sonda","jugador","campo",
                    "metrica","estimacion","p025","p975","replicas_validas","no_definidas"])
    count=0
    for *identity,r in tidy(d):
        table.writerow([*identity,r["value"],*(r["ci95"] or [None,None]),r["valid"],r["undefined"]])
        count+=1
    return stream.getvalue().encode(),count


def fmt(r,percent=False):
    if r["value"] is None or r["ci95"] is None:
        return "indefinido"
    text=(lambda v:f"{100*v:.2f}" if percent else f"{v:.3f}")
    lo,hi=r["ci95"]
    return f'{text(r["value"])} [{text(lo)}, {text(hi)}]'


def markdown(d,manifest,tsv_sha,nrows):
    models=(*manifest["runs"],"l0_s1","rnd_l0_s0")
    content=[
        "# F1 · Lectura de los estados a partir de las representaciones",
        "",
        "Se ajustaron 72 conjuntos de sondas sobre 512 partidas de R-PAR de entrenamiento. "
        "Cada combinación de representación, sonda y modelo usa las mismas 16 anclas por partida. "
        "La validación usa las 128 primeras partidas de V_a por SHA. Las 2048 anclas generan 4096 observaciones, "
        "porque se codifican los dos puntos de vista. Cada intervalo del 95 % usa 10000 réplicas emparejadas "
        "por partida, conservando ambas perspectivas juntas.",
        "",
        "La matriz conserva 14 entrenamientos de 5000 actualizaciones y dos controles sin actualizar. "
        "L0 usa su semilla publicada 1 y su control se inicializa de nuevo. "
        "No se selecciona una semilla ni una arquitectura con estos resultados. "
        "Una sonda mide cuánto del estado se puede leer. La prueba competitiva frente a rivales requiere partidas.",
        "",
        "## Aciertos en animación",
        "",
        "Porcentajes e intervalos por partida. H es la salida anterior a la proyección y Z la posterior. "
        "El objetivo tiene 178 animaciones de entrenamiento más OTHER. Las medias ponderan por igual las tres semillas."
    ]
    for role,player in (("own","Personaje propio"),("opponent","Rival")):
        content.extend(["","### "+player,"","| Modelo | H lineal | H MLP | Z lineal | Z MLP |",
                        "|---|---:|---:|---:|---:|"])
        for name in (*models,"inv_avg","noinv_avg","invperm_avg"):
            cols=[]
            for rep in ("h_pre","z_post"):
                for head in ("linear","mlp"):
                    key=f"{name}/{rep}/{head}/{role}/action"
                    row=d["seed_means"][key] if name.endswith("_avg") else d["table"][key]["scores"]
                    cols.append(fmt(row["accuracy"],True))
            content.append("| `"+name+"` | "+" | ".join(cols)+" |")
    content.extend([
        "","## Cabeza inversa y permutación de las etiquetas","",
        "Las diferencias siguientes usan la media de las tres semillas en cada réplica. "
        "Una diferencia positiva favorece a INV. La puntuación de cada sonda es 1 menos el cociente entre "
        "su pérdida y la de una predicción constante ajustada únicamente sobre entrenamiento. "
        "En continuos se usan errores cuadráticos y en discretos la puntuación de Brier multiclase. "
        "Se muestran los campos por separado. La etiqueta adicional de recuperación es una aproximación física "
        "al estado fuera del escenario, en el aire y con el personaje vivo.",
        "",
        "La comparación con las etiquetas permutadas permite comprobar si los efectos persisten al eliminar "
        "la relación entre el estado y el mando. La utilidad para elegir mandos se resolverá con las pruebas del banco."
    ])
    for role,player in (("own","Personaje propio"),("opponent","Rival")):
        for head,label in (("linear","sonda lineal"),("mlp","MLP")):
            content.extend(["",f"### {player} con {label}","",
                            "| Campo | H INV − sin inversa | H INV − permutada | Z INV − sin inversa | Z INV − permutada |",
                            "|---|---:|---:|---:|---:|"])
            for field in d["fields"]+d["auxiliary"]:
                cols=[fmt(d["contrasts"][f"inv_minus_{c}/avg/{r}/{head}/{role}/{field}"]["skill"])
                      for r in ("h_pre","z_post") for c in ("noinv","invperm")]
                content.append("| `"+field+"` | "+" | ".join(cols)+" |")
    content.extend(["","## Evidencias","",
                    f"[Tabla completa](SONDAS_MATRIZ.tsv) con {nrows} filas de métricas y contrastes. "
                    "Las columnas de réplicas válidas e indefinidas conservan los casos de varianza nula. "
                    "En las filas random_minus_model la diferencia es aleatorio menos modelo en las unidades de cada métrica.",
                    "",
                    "| Archivo | SHA-256 |","|---|---|"])
    for filename,digest in (("runs.json",sha(manifest)),("probes.json",sha(d)),("probes.by_game.npz",d["by_game"]["sha256"]),
                            ("probes.readouts.json",d["readouts"]["sha256"]),("SONDAS_MATRIZ.tsv",tsv_sha)):
        content.append(f"| [{filename}]({filename}) | `{digest}` |")
    return ("\n".join(content)+"\n").encode()


def report(d,manifest):
    exp=Path(os.environ["DWM_EXP"])/"F1"
    if (d["runs_sha256"]!=sha(manifest) or sha(d)!=file_sha(exp/"probes.json")
            or sha(manifest)!=file_sha(exp/"runs.json") or d["selection"] is not None):
        raise ValueError("matrix report requires the audited panel")
    path=exp/"SONDAS_MATRIZ.tsv"
    raw,n=spreadsheet(d)
    publish_once(path,raw)
    publish_once(path.with_suffix(".md"),markdown(d,manifest,file_sha(path),n))
    print("published",n,"metrics",file_sha(path),file_sha(path.with_suffix(".md")))
