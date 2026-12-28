"""Inspect matched pixels in the two zoom columns of the stage-4 comparison.
Coordinates are in the original 277 x 400 cheek images (excluding headers).
This reads the saved JPEG; values describe displayed results, not raw radiance.
"""
from pathlib import Path
import argparse
import csv
import cv2
import numpy as np

CASES = ('WM_225_R', 'AF_216_L', 'WF_037_L', 'BM_022_L', 'WM_225_L')


def load_pairs(path):
    img = cv2.imread(str(path))
    if img is None or img.shape[:2] != (2170, 1754):
        raise ValueError('Expected the original 1754 x 2170 bonus_fig5 JPEG')
    return {case: np.stack([img[i*434+34:(i+1)*434, x:x+277] for x in (1200, 1477)])
            for i, case in enumerate(CASES)}


def luminance(bgr):
    srgb = bgr[..., ::-1].astype(np.float32) / 255.0
    rgb = np.where(srgb <= .04045, srgb / 12.92, ((srgb + .055) / 1.055) ** 2.4)
    return rgb @ np.array((.2126, .7152, .0722), dtype=np.float32)


def profile(pairs):
    for case, pair in pairs.items():
        ylin = luminance(pair)
        xs = np.arange(40, 161, 5) if case.endswith('_R') else np.arange(120, 241, 5)
        print(case, 'linear luminance x1000, x =', *xs)
        for y in [198, 224, 250, 276, 302, 328]:
            for ver in range(2):
                vals = [np.median(ylin[ver,y-6:y+7,x-2:x+3]) for x in xs]
                print(f'{y} v{ver+1}', *np.rint(1000*np.array(vals)).astype(int))


# Evaluation only. Trace the visible stripe once in v1; never relocate it in v2.
# x positions in the rightmost zoom panels, measured from each panel's left edge.
TRACE_Y = (224, 250, 276, 302, 316)
TRACES = {'WM_225_R': (105, 110, 115, 125, 130),
          'WM_225_L': (172, 160, 155, 145, 145)}


def measure(pairs):
    ys = np.arange(TRACE_Y[0], TRACE_Y[-1] + 1)
    for case, trace in TRACES.items():
        xs = np.rint(np.interp(ys, TRACE_Y, trace)).astype(int)
        outward = -1 if case.endswith('_R') else 1
        for version, lum in enumerate(luminance(pairs[case]), 1):
            def strip(dx):
                # Seven pixels wide at each scanline, identical support for both releases.
                return float(np.median(lum[ys[:, None], xs[:, None] + dx + np.arange(-3, 4)]))
            middle = strip(0)
            for distance in (14, 18, 22):
                outside = strip(outward * distance)
                inside = strip(-outward * distance)
                yield dict(case=case, version=version, offset_px=distance, pixels=ys.size*7,
                           outer_shadow=round(outside, 6), stripe=round(middle, 6),
                           inner_cheek=round(inside, 6), stripe_over_outer=round(middle / outside, 4))


def save_check(pairs, folder):
    rows = list(measure(pairs))
    with (folder / 'cheek_local_check.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    # Unscaled, aligned crops, no enhancement. Top: key from right. Bottom: key from left.
    crops = [np.hstack(pairs[case][:, 85:385]) for case in TRACES]
    preview = np.vstack([crops[0], np.full((4, 554, 3), 255, np.uint8), crops[1]])
    if not cv2.imwrite(str(folder / 'cheek_WM_225_before_after.png'), preview):
        raise OSError('Could not write cheek preview')
    for row in rows:
        print(row)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('figure', type=Path)
    parser.add_argument('--profiles', action='store_true', help='Print profiles without writing files')
    args = parser.parse_args()
    pairs = load_pairs(args.figure)
    if args.profiles:
        profile(pairs)
    else:
        save_check(pairs, args.figure.parent)
