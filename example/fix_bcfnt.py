#!/usr/bin/env python3
"""Fix glyph metrics (bearing + advance) in a CFNT bitmap font.

Background
----------
The Greek and Cyrillic glyphs in wqy.bcfnt were generated with two metric
bugs:

1. Every letter carried a uniform advance (pen step) of 13 px regardless of
   its real ink width, making those scripts render with roughly double the
   normal spacing.

2. Most letters also carried a small left bearing (x offset) of 0-4 px.
   Inspection shows bearing + ink_width is almost constant (~9-10), i.e. the
   generator centered narrow glyphs inside a fixed cell instead of leaving
   them at the pen position like every Latin letter does (Latin bearings are
   all 0).  Even after fixing the advance, those offsets kept the text
   visually wider than other scripts.

This tool rewrites both bytes for every Greek/Cyrillic glyph so that:

    bearing = 0
    advance = ink_width + 1        (exactly the Latin rhythm: 1 px gap)

Because each glyph is then drawn at the pen position and its cell is only
ink+1 wide, adjacent inks can never overlap (gap is always >= 1 px).
Bitmaps and ink widths are untouched; only the two metric bytes change.

CFNT file format (reverse-engineered from libctru font.o / citro2d)
--------------------------------------------------------------------
The file starts with magic "CFNT".  Three u32 offsets in the header point
to sub-structures (file-relative; libctru's fontFixPointers() converts
them to absolute pointers at load time):

    +0x24  N1 node offset        (glyph sheet metadata)
    +0x28  K table offset        (per-glyph metrics)
    +0x2C  M table offset        (codepoint -> glyph index maps)

N1 node:
    +0x00 u8   (observed 14)
    +0x01 u8   glyph height in px (16; citro2d normalizes to 30 px, hence
                the 16/30 scale used by the UI)
    +0x04 u32  sheet stride in bytes (4096)
    +0x08 u16  number of sheets
    +0x0C/+0xE u16 grid dims (2 * 15 = 30 glyphs per sheet)
    +0x14 u32  sheet table offset; each sheet holds 4 bpp bitmaps for 30
               glyph indices (internal layout not needed for metrics work)

K table (metrics), linked list of range nodes:
    node: {u16 first_glyph, u16 last_glyph, u32 next_rel @ +0x04}
    entries start at node+0x08, 3 bytes per glyph index:
        byte0 s8  x offset (left bearing) applied at draw time; citro2d
                  draws the glyph bitmap at pen + bearing * scale
        byte1 u8  ink width (0 = blank glyph such as space)
        byte2 u8  advance (pen step); citro2d moves the pen by this value
    K is indexed by GLYPH INDEX, not codepoint.

M table (codepoint -> glyph index), linked list via u32 next @ +0x08:
    node: {u16 start_cp @+0, u16 end_cp @+2, u16 type @+4, pad @+6}
    type 0: contiguous range; glyph = u16 base @+12 + (cp - start_cp)
    type 1: direct map; u16 lookup table at +12, one entry per codepoint
            in [start_cp, end_cp], 0xFFFF = missing glyph
    type 2: fallback scan; u16 count @+12, then `count` pairs of
            {u16 cp, u16 glyph} starting at +14 (fills gaps only)

Usage
-----
    python tools/fix_bcfnt.py romfs/wqy.bcfnt.gz            # fix in place
    python tools/fix_bcfnt.py font.gz --dry-run             # report only
    python tools/fix_bcfnt.py font.gz -o out.gz             # write elsewhere

The tool is idempotent: running it on an already-fixed file reports 0
changes.  Re-gzipping uses a standard gzip stream (ISIZE trailer intact),
which is what gfxui.cpp reads via gzopen()/gzread().
"""

import argparse
import gzip
import struct
import sys

# Codepoint window covering Greek, Cyrillic and the combining-diacritics
# block that sits between them.  Everything else in the font already has
# correct or intentionally-designed metrics (e.g. fullwidth CJK punctuation).
FIX_CP_LO = 0x0300
FIX_CP_HI = 0x04FF


def read_u16(buf, off):
    return struct.unpack_from('<H', buf, off)[0]


def read_u32(buf, off):
    return struct.unpack_from('<I', buf, off)[0]


def read_s8(buf, off):
    return struct.unpack_from('<b', buf, off)[0]


def parse_m_table(buf, m_head):
    """Return {codepoint: glyph_index} using all M-table node types."""
    cp2idx = {}
    off = m_head
    seen = set()
    while off and off not in seen:
        seen.add(off)
        start = read_u16(buf, off)
        end = read_u16(buf, off + 2)
        typ = read_u16(buf, off + 4)
        nxt = read_u32(buf, off + 8)

        if typ == 0:                      # contiguous range
            base = read_u16(buf, off + 12)
            for cp in range(start, end + 1):
                cp2idx[cp] = base + (cp - start)
        elif typ == 1:                    # direct u16 lookup table
            tbl = off + 12
            for i, cp in enumerate(range(start, end + 1)):
                g = read_u16(buf, tbl + i * 2)
                if g != 0xFFFF:
                    cp2idx[cp] = g
        elif typ == 2:                    # fallback {cp, glyph} pair list
            count = read_u16(buf, off + 12)
            p = off + 14
            for _ in range(count):
                cp = read_u16(buf, p)
                g = read_u16(buf, p + 2)
                p += 4
                if cp not in cp2idx:      # only fills gaps left by other nodes
                    cp2idx[cp] = g
        else:
            raise ValueError('unknown M node type %d at %#x' % (typ, off))
        off = nxt
    return cp2idx


def fix_metrics(buf, dry_run=False):
    """Zero bearings and tighten advances for Greek/Cyrillic glyphs.

    Returns a list of (cp, glyph_idx, old_bearing, ink, old_adv) tuples for
    every entry that was changed (or would be changed in dry-run mode).
    """
    if buf[:4] != b'CFNT':
        raise ValueError('not a CFNT font')

    k_head = read_u32(buf, 0x28)
    m_head = read_u32(buf, 0x2C)

    # Sanity-check the K range node (single node covering all glyph indices).
    if read_u32(buf, k_head + 4) != 0:
        raise ValueError('unexpected multi-node K table; extend this tool')
    k_data = k_head + 8                   # 3 bytes per glyph index

    cp2idx = parse_m_table(buf, m_head)
    changes = []
    for cp in sorted(cp2idx):
        if not (FIX_CP_LO <= cp <= FIX_CP_HI):
            continue
        p = k_data + cp2idx[cp] * 3
        bearing = read_s8(buf, p)
        ink = buf[p + 1]
        adv = buf[p + 2]
        if ink == 0:                     # blank glyph (space etc.): keep as-is
            continue
        want_adv = ink + 1               # tight Latin-style metrics
        if bearing != 0 or adv != want_adv:
            changes.append((cp, cp2idx[cp], bearing, ink, adv))
            if not dry_run:
                buf[p] = 0               # draw glyph at the pen position
                buf[p + 2] = want_adv & 0xFF
    return changes


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('input', help='path to .bcfnt.gz font file')
    ap.add_argument('-o', '--output', help='output path (default: overwrite input)')
    ap.add_argument('--dry-run', action='store_true', help='report changes only')
    args = ap.parse_args()

    out_path = args.output or args.input
    with gzip.open(args.input, 'rb') as f:
        buf = bytearray(f.read())

    changes = fix_metrics(buf, dry_run=args.dry_run)
    for cp, idx, bearing, ink, old_adv in changes:
        print('U+%04X glyph=%-5d (bearing=%2d ink=%2d adv=%2d) -> bearing 0, advance %d'
              % (cp, idx, bearing, ink, old_adv, ink + 1))
    print('%d glyph metric(s) fixed%s'
          % (len(changes), ' (dry run)' if args.dry_run else ''))

    if not args.dry_run and changes:
        # mtime=0 keeps the output reproducible; ISIZE trailer stays valid.
        data = gzip.compress(bytes(buf), compresslevel=9, mtime=0)
        with open(out_path, 'wb') as f:
            f.write(data)
        print('wrote %s (%d bytes)' % (out_path, len(data)))


if __name__ == '__main__':
    sys.exit(main())
