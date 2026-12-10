#!/usr/bin/env python3
"""
scan_figure.py - the scan-fitted helmet, for the report. NOT part of the CAD submission.

Run after the scan build  helmet.py --scan HEAD.obj  (which writes out_scan/scan_fit.npz):
    python scan_figure.py HEAD.obj
It draws the design in out_scan/analysis.json if a scan analysis found one, else the parameter block's.
Re-meshes the scan-fitted helmet through helmet.py (coarser voxels than the STLs, for speed) and
draws (a) the helmet on the scanned head, half the shell cut away, and (b, c) the head-to-liner
clearance at every scan point the liner covers. Writes F8_scan_fit.png/.pdf to ./figures/.
"""
import os, sys, json
HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
sys.path.insert(0, HERE)
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import helmet as H
import figures as FG

H.HEAD_SCAN_PATH = os.path.abspath(sys.argv[1])
H.OUT_DIR = 'out_scan'
if os.path.exists(os.path.join(H.OUT_DIR, 'analysis.json')):     # a design sized for this head, if one exists;
    H.apply_design(json.load(open(os.path.join(H.OUT_DIR, 'analysis.json')))['final'])   # else the file's block
CACHE = os.path.join('tmp', 'render_mesh_scan.npz')


def cloud(V, T):
    P = V[T]
    n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    return P.mean(1).astype(np.float32), n.astype(np.float32)


def parts_scan(vox_pad=0.5, vox_shell=0.7):
    key = FG.design_key() + H.HEAD_SCAN_PATH
    if os.path.exists(CACHE):
        z = np.load(CACHE)
        if str(z['key']) == key:
            return {k[2:]: (z[k], z['N_' + k[2:]]) for k in z.files if k.startswith('C_')}
    TB = H.build_tables()
    rec = dict(H.ID_RECORD, hash=TB['hash'])
    pads = [H.build_pad(TB, k) for k in range(5)]
    parts = {}
    for p in pads:
        F, org, _ = H.pad_field(TB, p, vox_pad, rec)
        H.clean_field(F, vox_pad)
        parts[p['name']] = cloud(*H.marching_cubes(F, vox_pad, org))
        print('meshed', p['name'], flush=True)
    F, org = H.shell_field(TB, H.shell_features(TB, pads), vox_shell)
    H.clean_field(F, vox_shell)
    parts['shell'] = cloud(*H.marching_cubes(F, vox_shell, org))
    # the scan itself, faces and all, moved into the helmet frame with the transform section 1b found
    sys.path.insert(0, os.path.join(HERE, '..', '..', 'T07-embedding-user-data', 'work'))
    from helmet_scan import load_scan
    V, T = load_scan(H.HEAD_SCAN_PATH)
    M = np.array(H.scan_datum()['info']['file_to_helmet'])
    V = V @ M[:3, :3].T + M[:3, 3]
    T = T[(V[T][:, :, 2] > -70).all(1) & (np.abs(V[T][:, :, 0]) < 130).all(1)]
    parts['head'] = cloud(V, T)
    d = {'key': key}
    for k, (C, N) in parts.items():
        d['C_' + k], d['N_' + k] = C, N
    os.makedirs('tmp', exist_ok=True)
    np.savez(CACHE, **d)
    return parts


def main():
    parts = parts_scan()
    fit = np.load(os.path.join(H.OUT_DIR, 'scan_fit.npz'))
    P, c, cov, ear = fit['P'], fit['clearance'], fit['covered'], fit['ear']
    fig = plt.figure(figsize=(FG.FULL, 2.9))
    # (a) from the front-right, the shell cut away on the wearer's right
    ax = fig.add_axes([0.0, 0.0, 0.42, 1.0])
    clip = lambda name, C: (C[:, 0] < 0) if name == 'shell' else np.ones(len(C), bool)
    img, _ = FG.render(parts, az=40, el=15, scale=5.0, clip=clip, colors=dict(FG.ZCOL, head='#d8b49a'))
    ax.imshow(img); ax.axis('off')
    ax.text(0.0, 1.0, '(a)', transform=ax.transAxes, va='top', fontsize=9, weight='bold')
    # (b, c) clearance at each covered scan point: side and top views
    m = cov & ~ear
    lim = (0.0, 6.0)
    for k, (i, j, title) in enumerate(((1, 2, 'side (wearer\'s right)'), (0, 1, 'top, front up'))):
        ax = fig.add_axes([0.44 + 0.25 * k, 0.12, 0.23, 0.80])
        ax.scatter(P[~cov, i], P[~cov, j], s=0.05, c='#cccccc', rasterized=True)
        o = np.argsort(P[m, 3 - i - j] * (1 if k == 0 else 1))
        sc = ax.scatter(P[m, i][o], P[m, j][o], s=0.15, c=c[m][o], cmap='viridis', vmin=lim[0], vmax=lim[1], rasterized=True)
        if (cov & ear).any():
            ax.scatter(P[cov & ear, i], P[cov & ear, j], s=0.4, c=FG.RED, rasterized=True)
        ax.set_aspect('equal'); ax.axis('off')
        ax.set_title(title, fontsize=7)
        ax.text(0.0, 1.06, '(%s)' % 'bc'[k], transform=ax.transAxes, va='top', fontsize=9, weight='bold')
    cax = fig.add_axes([0.945, 0.15, 0.012, 0.7])
    cb = fig.colorbar(sc, cax=cax)
    cb.set_label('head-to-liner gap, mm (red: ear)', fontsize=7)
    FG.save(fig, 'F8_scan_fit')
    print('clearance over the skull: min %.2f mean %.2f max %.2f mm; ears covered %d points, min %.2f mm'
          % (c[m].min(), c[m].mean(), c[m].max(), (cov & ear).sum(), c[cov & ear].min() if (cov & ear).any() else np.nan))


if __name__ == '__main__':
    main()
