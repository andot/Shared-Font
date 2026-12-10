#!/usr/bin/env python3
"""Rebuild wqy.bcfnt with extra codepoints, keeping the CMAP globally sorted.

The original font's glyph indices are strictly ascending with respect to
codepoint order across EVERY M-table record (type=0 bases, type=1 tables and
the type=2 fallback pairs). External tools (Fontendo / NintyFont) validate
that invariant; appending new glyphs at the tail of the index space breaks it.

This tool therefore performs a full renumbering: all existing mappings plus
the newly added codepoints are sorted by codepoint, glyph bitmaps are moved to
matching sheet slots (adding whole sheets as needed), and the K table, M
table, N1 sheet count and every bookkeeping field are rewritten consistently.

Added set (default): every codepoint in 0xA0..0x192 that wqy.bcfnt does not
map yet and UnifontEX covers (Latin-1 Supplement gaps + Latin Extended-A/B).

Layout notes (reverse-engineered, see patch_bcfnt_greek_cyrillic.py):
  * header: magic, size@+0x0C, N1@+0x24, K@+0x28, M@+0x2C; N1 node at +0x3C
    holds sheet count@N1+0x08 and sheet-table base@N1+0x14 (0x80).
  * sheets: contiguous 4 KiB A4 textures from the sheet base, PICA Morton order.
  * a "CWDH" tag+u32 precedes the K node; u32 = 8 + K body size, and
    cwdh_pos + u32 lands exactly on rec0's CMAP marker (block walk).
  * EVERY M record -- including the first -- is introduced by a "CMAP" tag +
    u32 unit size (8 + body); header +0x2C points at rec0's BODY (= marker+8).
    Bodies are 4-byte aligned; record header is {u16 start, u16 end,
    u32 type, u32 next(absolute file offset)}.
  * the "TGLP" tag's u32 at +0x38 = (0x80 - 0x34) + sheets*4096 and must be
    updated whenever the sheet count changes.
  * K node: {u16 first, u16 last, u32 next=0} then 3 bytes per glyph index.

Usage:
    python tools/rebuild_bcfnt_sorted.py in.bcfnt.gz --png UnifontExMono.png \
        [-o out.gz] [--range 0xA0-0x192[,0x500-0x52F]]
"""

import argparse
import gzip
import math
import struct
import sys

try:
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
except ImportError:                    # pragma: no cover
    print("error: this tool requires Pillow", file=sys.stderr)
    raise

from patch_bcfnt_greek_cyrillic import (
    parse_m_table, make_uni_cell_fn, ink_bbox, pix_m,
)

SHEET_BYTES = 4096


def align4(n):
    return (n + 3) & ~3


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('input', help='path to the .bcfnt.gz font')
    ap.add_argument('--png', required=True, help='UnifontEX plane-sheet PNG')
    ap.add_argument('-o', '--output', help='output path (default: overwrite input)')
    ap.add_argument('--range', default='0xA0-0x192',
                    help='comma-separated codepoint ranges to fill, e.g. 0x180-0x24F,0x500-0x52F')
    args = ap.parse_args()

    ranges = []
    for part in args.range.split(','):
        lo_s, _, hi_s = part.strip().partition('-')
        ranges.append((int(lo_s, 16), int(hi_s or lo_s, 16)))

    with gzip.open(args.input, 'rb') as f:
        orig = bytearray(f.read())
    n1 = struct.unpack_from('<I', orig, 0x24)[0]
    sheet_base = struct.unpack_from('<I', orig, n1 + 0x14)[0]
    k_head = struct.unpack_from('<I', orig, 0x28)[0]
    m_head = struct.unpack_from('<I', orig, 0x2C)[0]
    kdata = k_head + 8

    cp2idx = parse_m_table(orig, m_head)
    uni_cell = make_uni_cell_fn(args.png)

    missing = []
    seen_cp = set()
    for lo, hi in ranges:
        for cp in range(lo, hi + 1):
            if cp in cp2idx or cp in seen_cp:
                continue
            cell = uni_cell(cp)
            bb = ink_bbox(cell) if cell else None
            if bb is not None and (bb[2] - bb[0] + 1) <= 15:
                missing.append((cp, cell, bb))
                seen_cp.add(cp)
    print('adding %d codepoints from %s' % (len(missing), args.range))

    all_cps = sorted(list(cp2idx.keys()) + [cp for cp, _, _ in missing])
    nidx = {cp: i for i, cp in enumerate(all_cps)}
    onew = {old: nidx[cp] for cp, old in cp2idx.items()}
    N = len(all_cps)
    sheets_new = math.ceil(N / 30)

    # per-slot pixel memory indices (geometry depends only on the slot)
    slot_pix = []
    for slot in range(30):
        x0, y0 = 1 + (slot % 2) * 15, 1 + (slot // 2) * 17
        slot_pix.append([pix_m(x0 + c, y0 + r) for r in range(16) for c in range(15)])

    new_sheets = bytearray(sheets_new * SHEET_BYTES)

    def put(sheet_n, m, v):
        p = sheet_n * SHEET_BYTES + (m >> 1)
        b = new_sheets[p]
        new_sheets[p] = ((b & 0x0F) | (v << 4)) if (m & 1) else ((b & 0xF0) | v)

    # move existing glyphs; destination pixels use DESTINATION geometry
    for cp, old in cp2idx.items():
        s_sheet, s_slot = divmod(old, 30)
        d_sheet, d_slot = divmod(nidx[cp], 30)
        sb = sheet_base + s_sheet * SHEET_BYTES
        spix, dpix = slot_pix[s_slot], slot_pix[d_slot]
        for i in range(240):
            ms, md = spix[i], dpix[i]
            b = orig[sb + (ms >> 1)]
            put(d_sheet, md, ((b >> 4) & 0xF) if (ms & 1) else (b & 0xF))

    new_mets = {}
    for cp, cell, bb in missing:
        minx = bb[0]
        ink_w = bb[2] - bb[0] + 1
        d_sheet, d_slot = divmod(nidx[cp], 30)
        dpix = slot_pix[d_slot]
        for r in range(16):
            for c in range(ink_w):
                put(d_sheet, dpix[r * 15 + c], 0xF if cell[r][minx + c] else 0x0)
        new_mets[cp] = (0, ink_w, ink_w + 1)

    def get_cell(buf_, base, idx):
        sheet_n, slot = divmod(idx, 30)
        b0 = base + sheet_n * SHEET_BYTES
        pix = slot_pix[slot]
        return [(((buf_[b0 + (m >> 1)] >> 4) & 0xF) if (m & 1)
                 else (buf_[b0 + (m >> 1)] & 0xF)) for m in pix]

    bad = sum(1 for cp, old in cp2idx.items()
              if get_cell(orig, sheet_base, old) != get_cell(new_sheets, 0, nidx[cp]))
    if bad:
        raise SystemExit('audit: %d glyph bitmap(s) changed during move' % bad)

    # K block
    k_last_old = struct.unpack_from('<H', orig, k_head + 2)[0]
    old_k = [bytes(orig[kdata + i * 3: kdata + i * 3 + 3]) for i in range(k_last_old + 1)]
    k_body = bytearray(struct.pack('<HHI', 0, N - 1, 0))
    for cp in all_cps:
        if cp in cp2idx:
            k_body += old_k[cp2idx[cp]]
        else:
            b_, w, a_ = new_mets[cp]
            k_body += bytes([b_, w, a_])

    # M records, remapped
    off = m_head
    seen = set()
    recs = []
    while off and off not in seen:
        seen.add(off)
        start = struct.unpack_from('<H', orig, off)[0]
        end   = struct.unpack_from('<H', orig, off + 2)[0]
        typ   = struct.unpack_from('<H', orig, off + 4)[0]
        nxt   = struct.unpack_from('<I', orig, off + 8)[0]
        if typ == 0:
            recs.append((start, end, typ, ('t0', struct.unpack_from('<H', orig, off + 12)[0])))
        elif typ == 1:
            tbl = off + 12
            recs.append((start, end, typ, ('t1', [struct.unpack_from('<H', orig, tbl + i * 2)[0]
                                                  for i in range(end - start + 1)])))
        else:
            cnt = struct.unpack_from('<H', orig, off + 12)[0]
            p = off + 14
            pairs = []
            for _ in range(cnt):
                pairs.append((struct.unpack_from('<H', orig, p)[0],
                              struct.unpack_from('<H', orig, p + 2)[0]))
                p += 4
            recs.append((start, end, typ, ('t2', pairs)))
        off = nxt

    hole_filled = set()
    new_recs = []
    for start, end, typ, payload in recs:
        kind, data = payload
        if kind == 't0':
            seq = [nidx[start + i] for i in range(end - start + 1)]
            if not all(seq[i] < seq[i + 1] for i in range(len(seq) - 1)):
                raise SystemExit('audit: type=0 contiguity broken at %04X' % start)
            new_recs.append((start, end, typ, ('t0', seq[0])))
        elif kind == 't1':
            vals = []
            for i, cp_ in enumerate(range(start, end + 1)):
                v = data[i]
                if v == 0xFFFF:
                    if cp_ in nidx and cp_ not in cp2idx:
                        v = nidx[cp_]
                        hole_filled.add(cp_)
                else:
                    v = onew[v]
                vals.append(v)
            new_recs.append((start, end, typ, ('t1', vals)))
        else:
            remapped = [(cp_, onew[g]) for cp_, g in data]
            extra = [cp_ for cp_, _, _ in missing
                     if cp_ not in hole_filled and cp_ not in cp2idx]
            allp = sorted(remapped + [(cp_, nidx[cp_]) for cp_ in extra])
            new_recs.append((start, end, typ, ('t2', allp)))

    sizes = []
    for start, end, typ, payload in new_recs:
        kind, data = payload
        plen = 2 if kind == 't0' else (2 * len(data) if kind == 't1' else 2 + 4 * len(data))
        sizes.append(align4(12 + plen))
    rec_starts = []
    cur = 0
    for i, sz in enumerate(sizes):
        rec_starts.append(cur + (8 if i > 0 else 0))
        cur += sz + (8 if i > 0 else 0)

    m_block = bytearray()
    for i, (start, end, typ, payload) in enumerate(new_recs):
        kind, data = payload
        if i > 0:
            m_block += b'CMAP' + struct.pack('<I', 8 + sizes[i])
        nxt_rel = rec_starts[i + 1] if i + 1 < len(new_recs) else 0
        body = bytearray(struct.pack('<HHII', start, end, typ, nxt_rel))
        if kind == 't0':
            body += struct.pack('<H', data) + b'\x00\x00'
        elif kind == 't1':
            for v in data:
                body += struct.pack('<H', v)
        else:
            body += struct.pack('<H', len(data))
            for cp_, g in data:
                body += struct.pack('<HH', cp_, g)
        while len(body) < sizes[i]:
            body += b'\x00'
        m_block += body

    # assemble; NOTE the K node sits AFTER the CWDH tag+u32
    hdr = bytearray(orig[0:0x3c])
    n1_node = bytearray(orig[n1:n1 + 0x44])
    struct.pack_into('<H', n1_node, 0x08, sheets_new)
    k_off = 0x80 + sheets_new * SHEET_BYTES + 8
    m_off = k_off + len(k_body) + 8      # rec0's CMAP marker sits in between

    pos = 0
    i = 0
    while pos < len(m_block):                      # absolute next pointers
        if i > 0:
            pos += 8
        nxt_rel = struct.unpack_from('<I', m_block, pos + 8)[0]
        if nxt_rel != 0:
            struct.pack_into('<I', m_block, pos + 8, m_off + rec_starts[i + 1])
        pos += sizes[i]
        i += 1

    out = bytearray(hdr)
    out += n1_node
    assert len(out) == 0x80
    out += new_sheets
    # TGLP block size tracks the sheet region growth (Fontendo walks blocks)
    struct.pack_into('<I', out, 0x38, (0x80 - 0x34) + sheets_new * SHEET_BYTES)
    out += b'CWDH' + struct.pack('<I', 8 + len(k_body))
    out += k_body
    # rec0 gets its CMAP marker too (orig layout), then the record bodies
    out += b'CMAP' + struct.pack('<I', 8 + sizes[0])
    out += m_block
    struct.pack_into('<I', out, 0x0C, len(out))
    struct.pack_into('<I', out, 0x28, k_off)
    struct.pack_into('<I', out, 0x2C, m_off)

    # final audits
    cp2idx_new = parse_m_table(out, m_off)
    if cp2idx_new != {cp: nidx[cp] for cp in all_cps}:
        raise SystemExit('audit: M mapping mismatch')
    items = sorted(cp2idx_new.items())
    if not all(items[i][1] < items[i + 1][1] for i in range(len(items) - 1)):
        raise SystemExit('audit: CMAP not globally sorted')
    bad = sum(1 for cp, old in cp2idx.items()
              if get_cell(orig, sheet_base, old) != get_cell(out, 0x80, nidx[cp]))
    if bad:
        raise SystemExit('audit: %d bitmap(s) differ after assembly' % bad)
    cm = out.rfind(b'CMAP')
    if cm + struct.unpack_from('<I', out, cm + 4)[0] != len(out):
        raise SystemExit('audit: last CMAP unit size wrong')
    # block-walk closure audit (what Fontendo/NintyFont do): CWDH -> CMAP chain
    cwdh = out.find(b'CWDH')
    p = cwdh + struct.unpack_from('<I', out, cwdh + 4)[0]
    if out[p:p + 4] != b'CMAP':
        raise SystemExit('audit: CWDH size does not land on rec0 CMAP marker')
    while True:
        u32 = struct.unpack_from('<I', out, p + 4)[0]
        if p + u32 >= len(out):
            break
        p += u32
        if out[p:p + 4] != b'CMAP':
            raise SystemExit('audit: CMAP chain broken at %#x' % p)
    if struct.unpack_from('<I', out, 0x38)[0] != (0x80 - 0x34) + sheets_new * SHEET_BYTES:
        raise SystemExit('audit: TGLP size stale')

    print('audits ok; raw %d -> %d bytes, sheets %d -> %d'
          % (len(orig), len(out), math.ceil((k_last_old + 1) / 30), sheets_new))
    data = gzip.compress(bytes(out), compresslevel=9, mtime=0)
    out_path = args.output or args.input
    with open(out_path, 'wb') as f:
        f.write(data)
    print('wrote %s (%d bytes gz)' % (out_path, len(data)))


if __name__ == '__main__':
    main()