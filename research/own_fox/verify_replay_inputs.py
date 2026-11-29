"""Compare training records with the live policy's raw Slippi decoder on train replays."""
import argparse
import hashlib
import json
import struct
from pathlib import Path

import numpy as np
from meleebot.play import RawFrames
from meleebot.schema import FRAME


def raw_frames(path):
    data = path.read_bytes()
    prefix = b"{U\x03raw[$U#l"
    if not data.startswith(prefix):
        raise ValueError("expected a Slippi UBJSON raw array")
    size = struct.unpack_from(">I", data, len(prefix))[0]
    start = len(prefix) + 4
    raw = memoryview(data)[start:start + size]
    if len(raw) != size or raw[0] != 0x35:
        raise ValueError("truncated raw array or missing payload sizes")
    pos = 1 + raw[1]
    sizes = dict(struct.iter_unpack(">BH", raw[2:pos]))
    runtime = RawFrames.__new__(RawFrames)
    runtime.players, runtime.pads = {}, {}
    while pos < size:
        code = raw[pos]
        end = pos + 1 + sizes[code]
        if end > size:
            raise ValueError("truncated Slippi event")
        if code in (0x37, 0x38):
            event = raw[pos:end]
            frame, port, follower = struct.unpack_from(">iBB", event, 1)
            if frame >= 0 and not follower:
                key = (frame, port + 1)
                if code == 0x37:
                    runtime.pads[key] = runtime._pad(event)
                else:
                    runtime.players[key] = runtime._player(event)
        pos = end
    return runtime


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("selected_slp", type=Path)
    parser.add_argument("--games", type=int, default=3)
    args = parser.parse_args()
    with np.load(args.dataset / "games.npz") as index:
        games = dict(index)
    records = np.memmap(args.dataset / "frames.bin", FRAME, mode="r")
    names = np.unique(games["replay"][games["val"] == 0])[:args.games]
    if len(names) != args.games or args.games < 1:
        raise ValueError("insufficient train replays")
    result = []
    for name in names:
        rows = np.flatnonzero(games["replay"] == name)
        if len(rows) != 2 or games["val"][rows].any():
            raise ValueError("expected two train perspectives for a Fox ditto")
        path = args.selected_slp / name
        live = raw_frames(path)
        ports = sorted({p for _, p in live.players})
        if len(ports) != 2:
            raise ValueError("expected two active ports")
        for i, row in enumerate(rows):
            offset = int(games["offset"][row])
            length = int(games["length"][row])
            for frame in range(length):
                observed = live.frame(frame, ports[i], ports[1 - i])
                if observed is None or observed.tobytes() != records[offset + frame].tobytes():
                    raise ValueError(f"{name} port {ports[i]} diverged at frame {frame}")
        result.append(dict(replay_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                           perspectives=len(rows), records=int(games["length"][rows].sum())))
    print(json.dumps(dict(result="byte_identical", samples=result), indent=2))


if __name__ == "__main__":
    main()
