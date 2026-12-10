#!/usr/bin/env python3
"""Make a viewable 8-bit preview of a 16-bit depth PNG (standard library only).

The synthetic Bunny depth images store depth_m * 5000 as uint16 (0 = no surface). At ~0.5 m that is
about 2500 of 65535, so a browser shows them almost black. This script linearly maps the valid depth
range of one image to 255 (near) .. 40 (far) and leaves invalid pixels at 0. It is a display aid for the
website only; it estimates nothing and does not touch the source image.

Usage: python3 site/tools/depth_preview.py data/synthetic_bunny/000000_depth.png site/assets/img/OUT.png
"""
import struct
import sys
import zlib


def read_png_gray16(path):
    data = open(path, "rb").read()
    assert data[:8] == b"\x89PNG\r\n\x1a\n", "not a PNG"
    pos, idat, w = 8, b"", None
    while pos < len(data):
        n, typ = struct.unpack(">I4s", data[pos:pos + 8])
        body = data[pos + 8:pos + 8 + n]
        if typ == b"IHDR":
            w, h, depth, ctype, _, _, interlace = struct.unpack(">IIBBBBB", body)
            assert depth == 16 and ctype == 0 and interlace == 0, "expects 16-bit greyscale, non-interlaced"
        elif typ == b"IDAT":
            idat += body
        pos += 12 + n
    raw = zlib.decompress(idat)
    bpp, stride = 2, w * 2
    rows, prev = [], bytearray(stride)
    for y in range(h):
        f = raw[y * (stride + 1)]
        line = bytearray(raw[y * (stride + 1) + 1:(y + 1) * (stride + 1)])
        for i in range(stride):
            a = line[i - bpp] if i >= bpp else 0
            b = prev[i]
            c = prev[i - bpp] if i >= bpp else 0
            if f == 1:
                line[i] = (line[i] + a) & 255
            elif f == 2:
                line[i] = (line[i] + b) & 255
            elif f == 3:
                line[i] = (line[i] + (a + b) // 2) & 255
            elif f == 4:
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                line[i] = (line[i] + (a if pa <= pb and pa <= pc else b if pb <= pc else c)) & 255
        rows.append(list(struct.unpack(f">{w}H", bytes(line))))
        prev = line
    return w, h, rows


def write_png_gray8(path, w, h, rows):
    raw = b"".join(b"\x00" + bytes(r) for r in rows)

    def chunk(t, b):
        return struct.pack(">I", len(b)) + t + b + struct.pack(">I", zlib.crc32(t + b) & 0xFFFFFFFF)

    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")
    open(path, "wb").write(png)


def main():
    src, dst = sys.argv[1], sys.argv[2]
    w, h, rows = read_png_gray16(src)
    valid = [v for r in rows for v in r if v > 0]
    lo, hi = min(valid), max(valid)
    out = [[0 if v == 0 else int(round(255 - 215 * (v - lo) / max(1, hi - lo))) for v in r] for r in rows]
    write_png_gray8(dst, w, h, out)
    print(f"{dst}: {w}x{h}, valid depth {lo / 5000:.3f}-{hi / 5000:.3f} m (raw {lo}-{hi}), "
          f"{len(valid)} valid pixels")


if __name__ == "__main__":
    main()
