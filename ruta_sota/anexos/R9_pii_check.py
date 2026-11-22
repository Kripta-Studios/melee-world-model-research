"""R9: comprueba si .slp de TRAIN contienen campos personales. No imprime valores, solo presencia/longitud."""
import re, sys, struct, hashlib
sys.path.insert(0, sys.argv[1])  # pilot/e0
import slpraw  # noqa: E402

CODE_RE = re.compile(rb"^[A-Z0-9]{1,7}#[0-9]{1,4}$")


def nz(b):
    return sum(1 for x in b if x != 0)


def check(path):
    data = open(path, "rb").read()
    start, _ = slpraw.raw_bounds(data)
    sizes, i = slpraw.parse_payload_sizes(data, start)
    gs, gsize = i, sizes[slpraw.CMD_GAME_START]
    out = {"version": ".".join(map(str, data[gs + 1:gs + 4])), "gamestart_size": gsize}
    slots = []
    for p in range(4):
        s = {}
        for name, off, ln in (("nametag", 0x161 + 0x10 * p, 0x10), ("display_name", 0x1A5 + 0x1F * p, 0x1F),
                              ("connect_code", 0x221 + 0x0A * p, 0x0A), ("slippi_uid", 0x249 + 0x1D * p, 0x1D)):
            if off + ln <= 1 + gsize:
                raw = data[gs + off: gs + off + ln]
                s[name] = nz(raw)
                if name == "connect_code" and nz(raw):
                    s["connect_code_pattern"] = bool(CODE_RE.match(raw.split(b"\x00")[0]))
            else:
                s[name] = "fuera_de_payload"
        slots.append(s)
    out["slots"] = slots
    j = data.find(b"metadata")
    meta = data[j:] if j >= 0 else b""
    out["metadata_bytes"] = len(meta)
    for key in (b"startAt", b"playedOn", b"netplay", b"code", b"names", b"lastFrame"):
        out["meta_has_" + key.decode()] = key in meta
    # longitud del valor ubjson string tras 'netplay'/'code' (S U <len>), sin imprimir el valor
    for key in (b"netplay", b"code"):
        lens = []
        for m in re.finditer(re.escape(key), meta):
            k = m.end()
            if meta[k:k + 2] == b"SU":
                lens.append(meta[k + 2])
        out["meta_len_" + key.decode()] = lens
    return out


if __name__ == "__main__" and sys.argv[2] != "--agg":
    for f in sys.argv[2:]:
        print(hashlib.sha1(open(f, "rb").read()).hexdigest()[:12], check(f))


ANON = {b"Platinum Player", b"Diamond Player", b"Master Player"}


def aggregate(paths):
    from collections import Counter
    c = Counter()
    for f in paths:
        data = open(f, "rb").read()
        start, _ = slpraw.raw_bounds(data)
        sizes, gs = slpraw.parse_payload_sizes(data, start)
        h, _ = slpraw.parse_header(data)
        present = [p for p in range(4) if h.player_types[p] != 3]
        c["games"] += 1
        for p in present:
            c["players"] += 1
            dn = data[gs + 0x1A5 + 0x1F * p: gs + 0x1A5 + 0x1F * (p + 1)].split(b"\x00")[0]
            c["display_name_anon_tier" if dn in ANON else ("display_name_empty" if not dn else "display_name_OTRO")] += 1
            c["connect_code_nonempty"] += nz(data[gs + 0x221 + 0x0A * p: gs + 0x221 + 0x0A * (p + 1)]) > 0
            c["uid_nonempty"] += nz(data[gs + 0x249 + 0x1D * p: gs + 0x249 + 0x1D * (p + 1)]) > 0
            c["nametag_nonempty"] += nz(data[gs + 0x161 + 0x10 * p: gs + 0x161 + 0x10 * (p + 1)]) > 0
        meta = data[data.rfind(b"metadata"):]
        for key in (b"startAt", b"playedOn", b"netplay", b"code", b"names"):
            c["meta_has_" + key.decode()] += key in meta
    return dict(c)


if __name__ == "__main__" and sys.argv[2] == "--agg":
    pass
    print(aggregate([l.strip() for l in open(sys.argv[3]) if l.strip()]))
