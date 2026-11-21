#!/usr/bin/env python3
"""Stream a .zst file to stdout using libzstd, without pip or a zstd CLI."""
from __future__ import annotations

import argparse
import ctypes
import ctypes.util
import os
import sys


class InBuffer(ctypes.Structure):
    _fields_ = [("src", ctypes.c_void_p), ("size", ctypes.c_size_t), ("pos", ctypes.c_size_t)]


class OutBuffer(ctypes.Structure):
    _fields_ = [("dst", ctypes.c_void_p), ("size", ctypes.c_size_t), ("pos", ctypes.c_size_t)]


def load_zstd():
    candidates = [ctypes.util.find_library("zstd"), "libzstd.so.1", "libzstd.so",
                  "msys-zstd-1.dll", "zstd.dll"]
    lib = None
    errors = []
    for name in filter(None, candidates):
        try:
            lib = ctypes.CDLL(name)
            break
        except OSError as exc:
            errors.append(f"{name}: {exc}")
    if lib is None:
        raise RuntimeError("libzstd unavailable (" + "; ".join(errors) + ")")
    lib.ZSTD_createDStream.restype = ctypes.c_void_p
    lib.ZSTD_freeDStream.argtypes = [ctypes.c_void_p]
    lib.ZSTD_initDStream.argtypes = [ctypes.c_void_p]
    lib.ZSTD_initDStream.restype = ctypes.c_size_t
    lib.ZSTD_decompressStream.argtypes = [ctypes.c_void_p,
                                          ctypes.POINTER(OutBuffer), ctypes.POINTER(InBuffer)]
    lib.ZSTD_decompressStream.restype = ctypes.c_size_t
    lib.ZSTD_isError.argtypes = [ctypes.c_size_t]
    lib.ZSTD_isError.restype = ctypes.c_uint
    lib.ZSTD_getErrorName.argtypes = [ctypes.c_size_t]
    lib.ZSTD_getErrorName.restype = ctypes.c_char_p
    return lib


def checked(lib, code: int) -> int:
    if lib.ZSTD_isError(code):
        raise RuntimeError(lib.ZSTD_getErrorName(code).decode("utf-8", "replace"))
    return code


def stream(path: str, output_fd: int, chunk_size: int = 8 << 20) -> None:
    lib = load_zstd()
    ctx = lib.ZSTD_createDStream()
    if not ctx:
        raise RuntimeError("ZSTD_createDStream failed")
    try:
        checked(lib, lib.ZSTD_initDStream(ctx))
        out_storage = ctypes.create_string_buffer(chunk_size)
        remaining = 1
        with open(path, "rb") as source:
            while data := source.read(chunk_size):
                in_storage = ctypes.create_string_buffer(data)
                inbuf = InBuffer(ctypes.cast(in_storage, ctypes.c_void_p), len(data), 0)
                while inbuf.pos < inbuf.size:
                    outbuf = OutBuffer(ctypes.cast(out_storage, ctypes.c_void_p), chunk_size, 0)
                    remaining = checked(lib, lib.ZSTD_decompressStream(
                        ctx, ctypes.byref(outbuf), ctypes.byref(inbuf)))
                    if outbuf.pos:
                        os.write(output_fd, out_storage.raw[:outbuf.pos])
        if remaining != 0:
            raise RuntimeError("truncated zstd stream")
    finally:
        lib.ZSTD_freeDStream(ctx)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("archive")
    args = parser.parse_args()
    stream(args.archive, sys.stdout.fileno())


if __name__ == "__main__":
    main()
