#!/usr/bin/env python3
"""Replace selected codepoint ranges of wqy.bcfnt with UnifontEX bitmaps.

Scope: ONLY codepoints that wqy.bcfnt ALREADY maps are replaced -- no new
glyph slots, no layout changes, the file keeps its exact structure and size
class. Which blocks get replaced is chosen per run with --ranges (default:
the Greek + Cyrillic blocks U+0370..U+04FF; the 2026-12-10 Latin diacritic
pass used 0xA0-0x192 = Latin-1 Supplement + Latin Extended-A/B). Everything
outside the chosen ranges (ASCII / CJK / PUA / ...) stays byte-identical.
A target codepoint whose UnifontEX cell is blank or wider than the 15 px
cell pitch is SKIPPED (the original wqy glyph is kept).

Usage:
    python tools/patch_bcfnt_greek_cyrillic.py romfs/wqy.bcfnt.gz \
        --png UnifontExMono.png [--dry-run] [-o out.gz]
    # Latin diacritic pass (Latin-1 Supplement + Latin Extended-A/B):
    python tools/patch_bcfnt_greek_cyrillic.py romfs/wqy.bcfnt.gz \
        --png UnifontExMono.png --ranges 0xA0-0x192

Requires Pillow. The PNG must be a GNU-Unifont-style "plane sheet":
4096 x 65536 px, 1 bpp palette (white bg / black ink), plane p occupying
y in [p*4096, (p+1)*4096); inside a plane, codepoint offset o = cp - p*65536
sits at row r = o // 256, column c = o % 256, i.e. a 16x16 cell at
(x = c*16, y = p*4096 + r*16). Verified against UnifontEX (stgiga) builds.

============================================================================
CFNT format reference (reverse-engineered from libctru font.o / citro2d and
verified by decoding wqy.bcfnt; see also tools/fix_bcfnt.py):

  Header: magic "CFNT"; u32 offsets (file-relative, made absolute at load by
  fontFixPointers) at +0x24 -> N1 node, +0x28 -> K table, +0x2C -> M table.

  N1 node: +0x01 u8 glyph height (16); +0x04 u32 sheet stride (4096);
  +0x08 u16 sheet count; +0x0A u16 texture format (0xB = A4, one nibble per
  pixel); +0x0C/+0xE u16 grid dims (2 cols x 15 rows = 30 glyphs/sheet);
  +0x10 u16 sheet width (32 px); +0x12 u16 sheet height (256 px);
  +0x14 u32 sheet-table offset (sheet i data lives at base + stride*i).

  Each sheet is used verbatim as a C3D_Tex (C2Di_PostLoadFont builds one
  24-byte descriptor per sheet pointing straight into the blob), so the pixel
  data is in PICA GPU texture order:
    * 8x8-pixel blocks, blocks laid out ROW-MAJOR (block = (y//8)*4 + x//8);
    * inside a block, pixels follow a Z-order (Morton) curve with X at the
      even bit positions and Y at the odd ones:
          m = block_base*64 + interleave(x%8, y%8)
    * memory index m addresses pixel byte m>>1; EVEN m -> LOW nibble,
      ODD m -> HIGH nibble. Ink = 0xF, blank = 0x0 (A4 format).

  Glyph slot s of sheet n occupies the cell at
          x0 = 1 + (s % 2) * 15,   y0 = 1 + (s // 2) * 17
  (16 px tall; 15 px horizontal pitch -- a glyph wider than 15 px would bleed
  into its neighbour, hence the width guard above). Glyph index g -> sheet
  g//30, slot g%30.

  K table (metrics), single range node {u16 first, u16 last, u32 next@+4};
  entries start at node+8, 3 bytes per GLYPH INDEX:
          byte0 s8  bearing: citro2d draws the glyph at pen + bearing*scale
          byte1 u8  ink width: the GPU samples exactly this many columns from
                    the cell's x0 -- bitmaps MUST be left-aligned (ink starting
                    at cell column 0) for correct rendering
          byte2 u8  advance: pen step. Tight Latin-style metrics used by wqy
                    letters: advance = ink + 1 (1 px gap).

  M table (codepoint -> glyph index), linked list via u32 next@+8; node
  {u16 start_cp, u16 end_cp, u16 type}: type 0 = contiguous range with
  u16 base@+12; type 1 = direct u16 lookup table at +12 (0xFFFF = missing);
  type 2 = fallback list of {u16 cp, u16 glyph} pairs from +14.

  This patcher therefore only needs to: rewrite the nibbles inside the target
  cells (left-aligned ink), and set K = (0, ink_w, ink_w+1). Everything else
  -- sheets, M table, header -- is copied byte-for-byte.
============================================================================
"""

import argparse
import gzip
import struct
import sys

try:
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None      # the plane sheet is intentionally huge
except ImportError:                    # pragma: no cover
    print("error: this tool requires Pillow (pip install pillow)", file=sys.stderr)
    raise

SHEET_W, SHEET_H = 32, 256            # per-sheet texture size in pixels
CELL_PITCH_X, CELL_PITCH_Y = 15, 17  # glyph cell origins: x0=1+col*15, y0=1+row*17
SHEETS_PER_GLYPH_BLOCK = 30           # 2 cols * 15 rows

# Default codepoint ranges to replace (Greek block + Cyrillic block).
# Per-run overrides come from the --ranges CLI option.
DEFAULT_RANGES = ((0x0370, 0x03FF), (0x0400, 0x04FF))


def parse_ranges(spec):
    """'0xA0-0xFF,0x100-0x17F' -> ((0xA0, 0xFF), (0x100, 0x17F))."""
    out = []
    for part in spec.split(','):
        part = part.strip()
        if not part:
            continue
        lo_s, _, hi_s = part.partition('-')
        lo = int(lo_s.strip(), 16)
        hi = int(hi_s.strip(), 16) if hi_s else lo
        if lo > hi or hi > 0xFFFF:
            raise ValueError('bad range %r' % part)
        out.append((lo, hi))
    if not out:
        raise ValueError('no ranges parsed from %r' % spec)
    return tuple(out)


# --- Morton model -----------------------------------------------------------

def _build_lut():
    """LUT[x][y] = Z-order index inside one 8x8 block (X at even bits)."""
    lut = [[0] * 8 for _ in range(8)]
    for x in range(8):
        for y in range(8):
            m = 0
            for i in range(3):
                if (x >> i) & 1:
                    m |= 1 << (2 * i)
                if (y >> i) & 1:
                    m |= 1 << (2 * i + 1)
            lut[x][y] = m
    return lut

_LW = _build_lut()


def pix_m(x, y):
    """Sheet pixel (x, y) -> memory index in PICA texture order."""
    return ((y // 8) * (SHEET_W // 8) + (x // 8)) * 64 + _LW[x % 8][y % 8]


# --- CFNT parsing ----------------------------------------------------------

def parse_m_table(buf, m_head):
    """Return {codepoint: glyph_index} following first-match-wins list order."""
    cp2idx = {}
    off = m_head
    seen = set()
    while off and off not in seen:
        seen.add(off)
        start = struct.unpack_from('<H', buf, off)[0]
        end   = struct.unpack_from('<H', buf, off + 2)[0]
        typ   = struct.unpack_from('<H', buf, off + 4)[0]
        nxt   = struct.unpack_from('<I', buf, off + 8)[0]

        if typ == 0:                                   # contiguous range
            base = struct.unpack_from('<H', buf, off + 12)[0]
            for cp in range(start, end + 1):
                cp2idx[cp] = base + (cp - start)
        elif typ == 1:                                # direct u16 table
            tbl = off + 12
            for i, cp in enumerate(range(start, end + 1)):
                g = struct.unpack_from('<H', buf, tbl + i * 2)[0]
                if g != 0xFFFF:
                    cp2idx[cp] = g
        elif typ == 2:                                # fallback pair list
            count = struct.unpack_from('<H', buf, off + 12)[0]
            p = off + 14
            for _ in range(count):
                cp = struct.unpack_from('<H', buf, p)[0]
                g = struct.unpack_from('<H', buf, p + 2)[0]
                p += 4
                if cp not in cp2idx:
                    cp2idx[cp] = g
        else:
            raise ValueError('unknown M node type %d at %#x' % (typ, off))
        off = nxt
    return cp2idx


# --- UnifontEX plane-sheet access ------------------------------------------

def make_uni_cell_fn(png_path):
    im = Image.open(png_path).convert('L')
    px = im.load()

    def cell(cp):
        """16x16 list-of-lists (1 = ink) for a codepoint, or None if OOB."""
        plane, o = cp >> 16, cp & 0xFFFF
        r, c = o // 256, o % 256
        x0, y0 = c * 16, plane * 4096 + r * 16
        if x0 + 16 > im.width or y0 + 16 > im.height:
            return None
        return [[1 if px[x0 + xx, y0 + yy] < 128 else 0 for xx in range(16)]
                for yy in range(16)]
    return cell


def ink_bbox(cell):
    minx = miny = 99
    maxx = maxy = -1
    for y, row in enumerate(cell):
        for x, v in enumerate(row):
            if v:
                minx = min(minx, x); maxx = max(maxx, x)
                miny = min(miny, y); maxy = max(maxy, y)
    return None if maxx < 0 else (minx, miny, maxx, maxy)


# --- patching ---------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('input', help='path to the .bcfnt.gz font')
    ap.add_argument('--png', required=True, help='UnifontEX plane-sheet PNG')
    ap.add_argument('-o', '--output', help='output path (default: overwrite input)')
    ap.add_argument('--ranges', default=None,
                    help='comma-separated hex codepoint ranges to replace, '
                         'e.g. 0xA0-0x192 (default: Greek + Cyrillic blocks)')
    ap.add_argument('--dry-run', action='store_true', help='report only, write nothing')
    args = ap.parse_args()

    ranges = parse_ranges(args.ranges) if args.ranges else DEFAULT_RANGES

    out_path = args.output or args.input
    with gzip.open(args.input, 'rb') as f:
        orig = bytearray(f.read())
    buf = bytearray(orig)

    if buf[:4] != b'CFNT':
        raise SystemExit('not a CFNT font')
    k_head = struct.unpack_from('<I', buf, 0x28)[0]
    m_head = struct.unpack_from('<I', buf, 0x2C)[0]
    if struct.unpack_from('<I', buf, k_head + 4)[0] != 0:
        raise SystemExit('unexpected multi-node K table')
    kdata = k_head + 8

    # sheet-table base: N1+0x14 (N1 itself at header+0x24)
    n1 = struct.unpack_from('<I', buf, 0x24)[0]
    sheet_base = struct.unpack_from('<I', buf, n1 + 0x14)[0]

    cp2idx = parse_m_table(buf, m_head)
    uni_cell = make_uni_cell_fn(args.png)

    modified = set()          # file offsets we are allowed to touch

    def set_pix(sheet_off, x, y, on):
        m = pix_m(x, y)
        p = sheet_off + (m >> 1)
        b = buf[p]
        v = 0xF if on else 0x0
        nb = ((b & 0x0F) | (v << 4)) if (m & 1) else ((b & 0xF0) | v)
        if nb != b:
            buf[p] = nb
            modified.add(p)

    patched, skipped = [], []
    for cp in sorted(cp2idx):
        if not any(lo <= cp <= hi for lo, hi in ranges):
            continue
        idx = cp2idx[cp]
        sheet_n, slot = divmod(idx, SHEETS_PER_GLYPH_BLOCK)
        col, row = slot % 2, slot // 2
        x0, y0 = 1 + col * CELL_PITCH_X, 1 + row * CELL_PITCH_Y
        sheet_off = sheet_base + sheet_n * 4096

        cell = uni_cell(cp)
        bb = ink_bbox(cell) if cell else None
        if bb is None:
            skipped.append((cp, 'blank/missing in UnifontEX'))
            continue
        minx, _miny, maxx, _maxy = bb
        ink_w = maxx - minx + 1
        if ink_w > CELL_PITCH_X:
            skipped.append((cp, 'ink %d px wider than cell pitch' % ink_w))
            continue

        # clear the whole cell territory, then write the ink left-aligned at
        # column 0 (vertical position inside the 16-row cell is preserved).
        for r in range(16):
            for c in range(CELL_PITCH_X):
                set_pix(sheet_off, x0 + c, y0 + r, False)
        for r in range(16):
            for c in range(ink_w):
                set_pix(sheet_off, x0 + c, y0 + r, cell[r][minx + c])

        # K entry: bearing 0, ink width, advance = ink + 1 (tight metrics).
        kp = kdata + idx * 3
        old_k = (struct.unpack_from('<b', buf, kp)[0], buf[kp + 1], buf[kp + 2])
        if not args.dry_run:
            buf[kp] = 0
            buf[kp + 1] = ink_w & 0xFF
            buf[kp + 2] = (ink_w + 1) & 0xFF
        modified.add(kp); modified.add(kp + 1); modified.add(kp + 2)
        patched.append((cp, idx, old_k, (0, ink_w, ink_w + 1)))

    for cp, idx, ok, nk in patched:
        print('U+%04X glyph=%-5d K %s -> %s' % (cp, idx, ok, nk))
    for cp, why in skipped:
        print('SKIP U+%04X: %s (keeping original wqy glyph)' % (cp, why))
    print('%d glyph(s) patched, %d skipped%s'
          % (len(patched), len(skipped), ' (dry run)' if args.dry_run else ''))

    # --- audit -------------------------------------------------------------
    diff = [i for i in range(len(orig)) if orig[i] != buf[i]]
    stray = [d for d in diff if d not in modified]
    if stray:
        raise SystemExit('FATAL: %d byte(s) changed outside the tracked set!' % len(stray))
    tgt_kpos = set()
    for cp, idx, _, _ in patched:
        kp = kdata + idx * 3
        tgt_kpos |= {kp, kp + 1, kp + 2}
    kdiffs = [d for d in diff if d >= kdata]
    if not set(kdiffs) <= tgt_kpos:
        raise SystemExit('FATAL: K-table byte changed outside target entries!')
    print('audit ok: %d byte diff(s), all inside target cells / K entries' % len(diff))

    if args.dry_run or not patched:
        return
    data = gzip.compress(bytes(buf), compresslevel=9, mtime=0)
    with open(out_path, 'wb') as f:
        f.write(data)
    print('wrote %s (%d bytes)' % (out_path, len(data)))


if __name__ == '__main__':
    main()
