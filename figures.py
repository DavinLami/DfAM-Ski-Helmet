#!/usr/bin/env python3
"""
figures.py - figures for the DfAM helmet report. NOT part of the CAD submission.

Davin Sheikholeslami.
Run (needs matplotlib, which helmet.py itself does not):
    python figures.py            all figures
    python figures.py F5 F6      some figures
Reads out/analysis.json and out/analysis_fig.npz (written by  python helmet.py --analysis) and
re-generates the geometry through helmet.py, so every picture is of the real design.
Writes PNG (300 dpi) and PDF to ./figures/.
"""
import os, sys, json
import numpy as np
from scipy import ndimage
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import FancyBboxPatch, Circle
import helmet as H

OUT = 'figures'
CACHE = os.path.join('tmp', 'render_mesh.npz')
# Okabe-Ito colour-blind-safe palette
BLUE, ORANGE, GREEN, RED, PURPLE, SKY, YELLOW, GREY = '#0072B2', '#E69F00', '#009E73', '#D55E00', '#CC79A7', '#56B4E9', '#F0E442', '#666666'
ZCOL = dict(crown=SKY, front=ORANGE, rear=RED, left=GREEN, right=GREEN, side=GREEN, shell='#3a3f47')
FULL, HALF = 159 / 25.4, 77 / 25.4                     # text width and half width, inches
plt.rcParams.update({'font.size': 8, 'font.family': 'DejaVu Sans', 'axes.linewidth': 0.6, 'axes.spines.top': False,
                     'axes.spines.right': False, 'legend.frameon': False, 'lines.linewidth': 1.2, 'pdf.fonttype': 42,
                     'savefig.dpi': 300, 'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7})


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, name + '.png'), bbox_inches='tight', pad_inches=0.03)
    fig.savefig(os.path.join(OUT, name + '.pdf'), bbox_inches='tight', pad_inches=0.03)
    plt.close(fig)
    print('wrote', name)


def load():
    S = json.load(open(os.path.join(H.OUT_DIR, 'analysis.json')))
    Fg = np.load(os.path.join(H.OUT_DIR, 'analysis_fig.npz'))
    return S, Fg


def rgb(c):
    return np.array(matplotlib.colors.to_rgb(c))


# ---------------------------------------------------------------------------------------------
# Geometry in helmet coordinates (the STLs are in build orientation), as point clouds
# ---------------------------------------------------------------------------------------------
def assembled(vox_pad=0.4, vox_shell=0.6):
    if os.path.exists(CACHE):
        z = np.load(CACHE)
        if str(z['key']) == design_key():
            return {k[2:]: (z[k], z['N_' + k[2:]]) for k in z.files if k.startswith('C_')}
    TB = H.build_tables()
    rec = dict(H.ID_RECORD, hash=TB['hash'])
    pads = [H.build_pad(TB, k) for k in range(5)]
    parts = {}
    def cloud(V, T):
        P = V[T]
        n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        return P.mean(1).astype(np.float32), n.astype(np.float32)
    for p in pads:
        F, org, _ = H.pad_field(TB, p, vox_pad, rec)
        H.clean_field(F, vox_pad)
        parts[p['name']] = cloud(*H.marching_cubes(F, vox_pad, org))
        print('meshed', p['name'], len(parts[p['name']][0]))
    F, org = H.shell_field(TB, H.shell_features(TB, pads), vox_shell)
    H.clean_field(F, vox_shell)
    parts['shell'] = cloud(*H.marching_cubes(F, vox_shell, org))
    d = {'key': design_key()}
    for k, (C, N) in parts.items():
        d['C_' + k], d['N_' + k] = C, N
    os.makedirs('tmp', exist_ok=True)
    np.savez(CACHE, **d)
    return parts


def design_key():
    return json.dumps([H.ZONE_T, H.ZONE_D, H.PITCH, H.N_TIERS, H.D_TIE, H.HOLE_OPEN, H.CROWN_HALF, H.LAP, H.SKIN, H.SHELL_T])


def view_matrix(az, el):
    """Rows: screen x, screen y, towards the camera. az = camera azimuth (deg, 0 = +x, 90 = +y), el = elevation."""
    a, e = np.radians(az), np.radians(el)
    cam = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    right = np.array([-np.sin(a), np.cos(a), 0.0])
    up = np.cross(cam, right)
    return np.stack([right, up, cam])


def render(parts, az, el, scale=6.0, clip=None, colors=None, ss=2, splat=4, light=(-0.45, 0.55, 0.7), window=None):
    """Orthographic z-buffer render of point clouds. Returns image (h,w,3) and proj(xyz) -> pixel (x, y)."""
    R = view_matrix(az, el)
    L = np.array(light) / np.linalg.norm(light)
    pts, shade, pid, names = [], [], [], list(parts)
    for i, name in enumerate(names):
        C, N = parts[name]
        keep = np.ones(len(C), bool) if clip is None else clip(name, C)
        P = C[keep] @ R.T.astype(np.float32)
        n = N[keep] @ R.T.astype(np.float32)
        lam = n @ L.astype(np.float32)
        back = n[:, 2] < 0                               # seen from behind = a cut face
        sh = np.where(back, 0.42 + 0.25 * np.abs(lam), 0.30 + 0.70 * np.clip(lam, 0, 1))
        pts.append(P); shade.append(sh.astype(np.float32)); pid.append(np.full(len(P), i, np.uint8))
    P, sh, pid = np.concatenate(pts), np.concatenate(shade), np.concatenate(pid)
    if window is None:
        x0, x1, y0, y1 = P[:, 0].min() - 3, P[:, 0].max() + 3, P[:, 1].min() - 3, P[:, 1].max() + 3
    else:
        x0, x1, y0, y1 = window
        m = (P[:, 0] > x0) & (P[:, 0] < x1) & (P[:, 1] > y0) & (P[:, 1] < y1)
        P, sh, pid = P[m], sh[m], pid[m]
    k = scale * ss
    W, Hh = int((x1 - x0) * k) + splat, int((y1 - y0) * k) + splat
    o = np.argsort(P[:, 2], kind='stable')               # far -> near: on repeated pixels the last write wins
    px = ((P[o, 0] - x0) * k).astype(np.int32)
    py = ((y1 - P[o, 1]) * k).astype(np.int32)
    dz, sv, pv = P[o, 2], sh[o], pid[o]
    zbuf = np.full(W * Hh, -1e9, np.float32)
    sbuf = np.zeros(W * Hh, np.float32)
    pbuf = np.full(W * Hh, 255, np.uint8)
    tz = np.empty_like(zbuf)
    for dx in range(splat):
        for dy in range(splat):
            idx = (py + dy) * W + (px + dx)
            tz.fill(-1e9)
            tz[idx] = dz
            win = tz > zbuf
            zbuf[win] = tz[win]
            ts = np.zeros_like(sbuf); ts[idx] = sv
            tp = np.full_like(pbuf, 255); tp[idx] = pv
            sbuf[win] = ts[win]; pbuf[win] = tp[win]
    zbuf, sbuf, pbuf = zbuf.reshape(Hh, W), sbuf.reshape(Hh, W), pbuf.reshape(Hh, W)
    hit = pbuf < 255
    zf = np.where(hit, zbuf, zbuf[hit].min() - 30)
    # crevice darkening (how far a pixel sits behind its blurred neighbourhood) and depth fog
    ao = np.clip((ndimage.gaussian_filter(zf, 2.5 * ss) - zf) / 6.0, 0, 1)
    fog = np.clip((zf - zf[hit].min()) / max(float(np.ptp(zf[hit])), 1e-6), 0, 1)
    val = sbuf * (1 - 0.55 * ao) * (0.72 + 0.28 * fog)
    cols = np.array([rgb((colors or ZCOL).get(n_, '#cccccc')) for n_ in names] + [np.ones(3)])
    tint = cols[np.where(hit, pbuf, len(names))]
    img = np.where(hit[..., None], tint * (0.25 + 0.75 * val[..., None]) + 0.10 * val[..., None], 1.0)
    img = np.clip(img, 0, 1)
    img = img[:Hh - Hh % ss, :W - W % ss].reshape(Hh // ss, ss, W // ss, ss, 3).mean((1, 3))
    proj = lambda xyz: (((np.asarray(xyz) @ R[0]) - x0) * scale, (y1 - (np.asarray(xyz) @ R[1])) * scale)
    return img, proj


def callout(ax, proj, xyz, text, xytext, **kw):
    x, y = proj(xyz)
    ax.annotate(text, (x, y), xytext, textcoords='data', fontsize=6.5, ha=kw.get('ha', 'left'), va='center',
                arrowprops=dict(arrowstyle='-', lw=0.6, color='k', shrinkA=1, shrinkB=0),
                bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='none', alpha=0.85))
    ax.plot([x], [y], 'o', ms=2.2, color='k')


# ---------------------------------------------------------------------------------------------
# F2  the design: three-quarter view with half the shell removed, and a section
# ---------------------------------------------------------------------------------------------
def feature_points():
    TB = H.build_tables()
    pads = [H.build_pad(TB, k) for k in range(5)]
    cuts, anchors, caps = H.shell_features(TB, pads)
    return TB, pads, {c['name']: c['c'] for c in cuts}, caps


def callouts(ax, proj, items, ww, hh, margin, fs=6.5):
    """Labels in the left and right margins of an image, ordered by height so leaders never cross.
    items: (xyz, text, side) with side 'L' or 'R'."""
    pts = [(proj(xyz), txt) for xyz, txt, _ in items]
    for side in 'LR':                                    # a label goes to the margin nearer its point
        its = sorted((q for q in pts if (q[0][0] < ww / 2) == (side == 'L')), key=lambda q: q[0][1])
        n = max(len(its), 1)
        for m, ((x, y), txt) in enumerate(its):
            yl = hh * (m + 0.5) / n
            xl = -0.03 * ww if side == 'L' else 1.03 * ww
            ax.annotate(txt, (x, y), (xl, yl), fontsize=fs, ha='right' if side == 'L' else 'left', va='center',
                        arrowprops=dict(arrowstyle='-', lw=0.5, color='k', shrinkA=1, shrinkB=0))
            ax.plot([x], [y], 'o', ms=2.0, color='k')
    ax.set_xlim(-margin[0] * ww, (1 + margin[1]) * ww)
    ax.set_ylim(hh, 0)


def F2(S, Fg):
    parts = assembled()
    TB, pads, cuts, caps = feature_points()
    fin = S['final']
    d, t = fin['x'][:4], fin['x'][4:]
    heads = lambda k: pads[k]['nodes'][pads[k]['nid'][..., -1][pads[k]['valid']]]
    near = lambda k, q: heads(k)[np.argmin(np.linalg.norm(heads(k) - np.asarray(q, float), axis=1))]
    cen = lambda k: near(k, heads(k).mean(0))
    onsurf = lambda tab, u: H.lookp(TB[tab], H.unit(np.asarray(u, float))[None])[0] * H.unit(np.asarray(u, float))
    fig = plt.figure(figsize=(FULL, 2.6))
    # (a) from the front-right; the shell is kept on the wearer's left and over the brow vent
    ax = fig.add_axes([0.0, 0.0, 0.57, 1.0])
    clip = lambda name, C: (C[:, 0] < 44) if name == 'shell' else np.ones(len(C), bool)
    img, proj = render(parts, az=68, el=24, scale=6.0, clip=clip)
    ax.imshow(img); ax.axis('off')
    hh, ww = img.shape[:2]
    strapL = [c for n_, c in cuts.items() if n_.startswith('strap') and c[0] < 0 and c[1] > 0][0]
    crownL = [c for n_, c in cuts.items() if n_.startswith('vent_crown') and c[0] < 0][0]
    b = pads[4]['bosses'][0]
    items = [(near(0, [56, -12, 200]), 'Crown pad\ncolumns %.2f mm' % d[0], 'R'),
             (cen(4), 'Side pad\ncolumns %.2f mm' % d[3], 'R'),
             (near(1, [72, 70, 45]), 'Front pad\ncolumns %.2f mm' % d[1], 'R'),
             (b[0] + 2 * b[1], 'Clip boss\n(3 per pad)', 'R'),
             (onsurf('rout', [np.tan(np.radians(H.CROWN_HALF)), 0.35, 1.0]), 'Butt seam', 'R'),
             (onsurf('rsh', [-0.55, 0.45, 0.75]), 'Shell 1.5 mm,\ndyed PA11', 'L'),
             (crownL, 'Crown vent,\n8 mm slot', 'L'),
             (cuts['vent_brow'], 'Brow vent', 'L'),
             (strapL, 'Strap slot\n22 x 3 mm\n(1 of 4)', 'L')]
    callouts(ax, proj, items, ww, hh, (0.30, 0.30))
    ax.text(0.26, 1.0, '(a)', transform=ax.transAxes, va='top', fontsize=9, weight='bold')
    # (b) a true section: the rear pad and shell cut on the mid-plane through one row of columns, to scale
    ax = fig.add_axes([0.60, 0.36, 0.40, 0.64])
    pr = pads[2]
    q = dict(pr, lo=pr['lo'].copy(), hi=pr['hi'].copy())
    hv = 0.12                                              # fine voxels, but only a 5-voxel slab round x = 0
    q['lo'][0], q['hi'][0] = 10.0 - 2 * hv, -10.0 + 2 * hv
    Fs, org, _ = H.pad_field(TB, q, hv, dict(H.ID_RECORD, hash=TB['hash']))
    Sx = Fs[int(round(-org[0] / hv))]
    foot = pr['nodes'][pr['nid'][..., 0][pr['valid']]]
    head = pr['nodes'][pr['nid'][..., -1][pr['valid']]]
    row = np.flatnonzero(np.abs(foot[:, 0]) < 1e-6)        # the row of columns on the mid-plane
    el = np.degrees(np.arctan2(foot[row, 2], -foot[row, 1]))
    m = row[np.argmin(np.abs(el - 23.5))]                  # a column low on the back of the head
    f0 = foot[m]
    nv = H.unit(head[m] - f0); nv[0] = 0; nv = H.unit(nv)
    tv = np.array([0.0, nv[2], -nv[1]])
    Wd, q0, q1, r = 17.0, -6.0, 34.0, 0.05
    sg, qg = np.arange(-Wd, Wd, r), np.arange(q0, q1, r)
    SS, QQ = np.meshgrid(sg, qg)
    P = f0[None, None] + SS[..., None] * tv + (QQ[..., None] - H.SKIN / 2) * nv   # q = 0 on the liner's inner face
    padm = ndimage.map_coordinates(Sx, [(P[..., 1] - org[1]) / hv, (P[..., 2] - org[2]) / hv], order=1, mode='nearest') < 0
    rho, c = H.coords(P[..., 0], P[..., 1], P[..., 2])
    dsh = (rho - H.look(TB['rsh'], c)) * H.look(TB['gsh'], c)
    img = np.ones(SS.shape + (3,))
    img[rho <= H.look(TB['head'], c)] = rgb('#efe2d3')
    img[padm] = rgb(ZCOL['rear'])
    img[(dsh >= 0) & (dsh <= H.SHELL_T)] = rgb(ZCOL['shell'])
    ax.imshow(img, origin='lower', extent=(sg[0], sg[-1], qg[0], qg[-1]), interpolation='antialiased')
    ax.set_xlim(-Wd - 7, Wd + 21); ax.set_ylim(q0, q1 + 1); ax.set_aspect('equal'); ax.axis('off')
    Tl = float(H.look(TB['T'], H.coords(*f0)[1]))
    def lab(xy, y, txt):
        ax.annotate(txt, xy, (Wd + 3, y), fontsize=6.0, ha='left', va='center',
                    arrowprops=dict(arrowstyle='-', lw=0.5, color='k', shrinkA=1, shrinkB=0))
        ax.plot(*xy, 'o', ms=1.8, color='k')
    shm = (dsh >= 0) & (dsh <= H.SHELL_T)
    def mid(mask, sx, k):                                  # middle of the k-th solid run up the line s = sx
        col = mask[:, int(round((sx - sg[0]) / r))].astype(int)
        e = np.flatnonzero(np.diff(np.r_[0, col, 0]))
        return sx, float(qg[(e[0::2][k] + e[1::2][k] - 1) // 2])
    lab(mid(shm, 12.0, 0), 33.0, 'Shell %.1f mm' % H.SHELL_T)
    lab(mid(padm, 12.0, -1), 27.0, 'Outer skin %.1f mm' % H.SKIN)
    lab((0.0, 0.72 * Tl), 21.0, 'Column %.2f mm,\ntwo tiers' % d[2])
    lab(mid(padm, 4.0, 1), 13.5, 'Tie plane,\nno diagonals')
    lab(mid(padm, 12.0, 0), 6.0, 'Inner skin %.1f mm' % H.SKIN)
    lab((10.0, -H.FIT_OFFSET - 1.8), -1.5, 'Head, %.0f mm\ncomfort gap' % H.FIT_OFFSET)
    xd = -Wd - 2.5                                         # liner thickness dimension
    ax.annotate('', (xd, 0), (xd, Tl), arrowprops=dict(arrowstyle='<|-|>', lw=0.6, color='k', mutation_scale=5, shrinkA=0, shrinkB=0))
    ax.text(xd - 1.0, Tl / 2, '%.0f mm' % Tl, rotation=90, ha='right', va='center', fontsize=6.0)
    ax.text(-Wd - 7, q1 + 1, '(b)', va='top', fontsize=9, weight='bold')
    # (c) the ID plate, seen from inside the helmet
    u0 = H.face_dirs(2, np.array([0.0]), np.array([0.41]))[0]
    ax = fig.add_axes([0.665, 0.0, 0.27, 0.335])
    c0 = H.lookp(TB['rin'], u0[None])[0] * u0
    R = view_matrix(90, 0)
    cx, cy = c0 @ R[0], c0 @ R[1]
    img, proj = render({'rear': parts['rear']}, az=90, el=0, scale=14.0, window=(cx - 34, cx + 34, cy - 19, cy + 19), splat=7,
                       colors=dict(rear='#d9d9d9'), light=(-0.8, 0.5, 0.45))
    ax.imshow(img); ax.axis('off')
    ax.text(-0.10, 0.97, '(c)', transform=ax.transAxes, va='top', fontsize=9, weight='bold')
    save(fig, 'F2_design')


# ---------------------------------------------------------------------------------------------
# F3  the cell and the zone map
# ---------------------------------------------------------------------------------------------
def F3(S, Fg):
    parts = assembled()
    TB, pads, cuts, caps = feature_points()
    fin = S['final']
    fig = plt.figure(figsize=(FULL, 2.5))
    ax = fig.add_axes([0.0, 0.0, 0.50, 1.0])
    p = pads[2]
    heads = p['nodes'][p['nid'][..., -1][p['valid']]]
    c = heads[np.argmin(np.linalg.norm(heads - heads.mean(0), axis=1))]
    n0 = H.unit(c)
    near = lambda name, C: np.linalg.norm((C - c) - ((C - c) @ n0)[:, None] * n0, axis=1) < 17
    az = np.degrees(np.arctan2(c[1], c[0])) + 28
    img, proj = render({'rear': parts['rear']}, az=az, el=24, scale=18.0, clip=near, splat=9, colors=dict(rear='#e8e2d6'))
    ax.imshow(img); ax.axis('off')
    hh, ww = img.shape[:2]
    ax.text(0.01, 0.99, '(a)', transform=ax.transAxes, va='top', fontsize=9, weight='bold')
    ax.text(0.99, 0.02, 'rear pad, 34 mm disc\ncolumns %.2f mm, ties %.1f mm, pitch %.1f mm' % (fin['x'][2], fin['d_tie'], fin['p']),
            transform=ax.transAxes, ha='right', va='bottom', fontsize=6.5)
    # zone map: thickness and column diameter over the head, top view of the direction tables
    ax = fig.add_axes([0.56, 0.12, 0.40, 0.80])
    U = H.table_dirs()
    up = U[..., 2] > 0
    X, Y = U[..., 0] * TB['rin'], U[..., 1] * TB['rin']
    cov = H.cover(U[..., 1] * TB['rin'], U[..., 2] * TB['rin']) > 0
    D = np.where(cov & up, TB['D'], np.nan)
    m = ax.pcolormesh(X[:181], Y[:181], D[:181], cmap='viridis', shading='auto', rasterized=True)
    Tm = np.where(cov & up, TB['T'], np.nan)[:181]
    uniform = np.nanmax(Tm) - np.nanmin(Tm) < 0.6
    if not uniform:
        cs = ax.contour(X[:181], Y[:181], Tm, levels=np.arange(16, 32, 1.0), colors='w', linewidths=0.6)
        ax.clabel(cs, fmt='%.0f', fontsize=6)
    ax.set_aspect('equal'); ax.axis('off')
    cb = fig.colorbar(m, ax=ax, fraction=0.045, pad=0.02)
    cb.set_label('column diameter, mm', fontsize=7)
    ax.text(0, 104, 'front', ha='center', fontsize=7); ax.text(0, -110, 'rear', ha='center', fontsize=7)
    ax.text(-0.02, 1.02, '(b)', transform=ax.transAxes, va='top', fontsize=9, weight='bold')
    ax.text(0.5, -0.07, 'top view; liner thickness %.0f mm throughout' % np.nanmax(Tm) if uniform else 'top view; white contours: liner thickness, mm',
            transform=ax.transAxes, ha='center', fontsize=6.5)
    save(fig, 'F3_cell_and_zones')


# ---------------------------------------------------------------------------------------------
# F4  how the cell behaves: crush curve with shapes, and the oblique model
# ---------------------------------------------------------------------------------------------
def column_shapes(col, us):
    x, out = col.x0, []
    for u in us:
        x = col.solve(max(u, 1e-6), 0.0, x)[0]
        th, eps = x[:col.n], x[col.n]
        out.append((np.r_[0, np.cumsum(col.l0 * (1 - eps) * np.sin(th))], np.r_[0, np.cumsum(col.l0 * (1 - eps) * np.cos(th))]))
    return out


def F4(S, Fg):
    fin, pre = S['final'], S['prelim']
    fig, axs = plt.subplots(1, 3, figsize=(FULL, 2.25), gridspec_kw=dict(width_ratios=[1.15, 1.0, 1.0], wspace=0.38))
    ax = axs[0]
    p, Hc = fin['p'], fin['x'][6] - H.SKIN
    u, P = Fg['rear_ambient_u'], Fg['rear_ambient_P']
    ax.plot(u / Hc, P / p ** 2, color=BLUE, label='final design')
    sm = fin['tab']['rear']['sig_mean']
    ax.axhline(sm, color=BLUE, ls=':', lw=0.9, label='final, mean: %.2f MPa' % sm)
    up, Pp = Fg['prelim_rear_u'], Fg['prelim_rear_P']
    ax.plot(up / (pre['x'][6] - H.SKIN), Pp / pre['p'] ** 2, color=GREY, label='first pass')
    hm = 0.5 * np.pi * pre['x'][2] ** 2 / (4 * pre['p'] ** 2) * H.SIG_Y
    ax.axhline(hm, color=GREY, ls='--', lw=0.9, label='first pass, hand model')
    ax.set_xlabel('crush / column length'); ax.set_ylabel('stress on the liner, MPa')
    ax.set_xlim(0, 0.9); ax.set_ylim(0, None)
    ax.legend(fontsize=6.3, loc='upper right')
    ax.set_title('(a) one column crushing', loc='left', fontsize=8)
    ax = axs[1]
    col = H.Column(fin['x'][2], Hc, fin['N'], p, fin['d_tie'], H.SIG_Y)
    fr = (0.0, 0.2, 0.5, 0.9)
    for i, (xs, ys) in enumerate(column_shapes(col, [f * col.u_lock for f in fr])):
        x0 = i * 0.62 * Hc
        ax.plot(xs + x0, ys, color=BLUE, lw=1.6)
        ax.plot([x0 - 4, x0 + 4], [0, 0], color='k', lw=1.0)
        ax.plot([x0 - 4, x0 + 4], [ys[-1], ys[-1]], color='k', lw=1.0)
        for j in col.tj:
            ax.plot([xs[j] + x0 - 2.5, xs[j] + x0 + 2.5], [ys[j], ys[j]], color=ORANGE, lw=1.0)
        ax.text(x0, -2.5, '%.0f' % (fr[i] * col.u_lock), ha='center', va='top', fontsize=6.5)
    ax.set_aspect('equal'); ax.axis('off')
    ax.set_title('(b) its shape', loc='left', fontsize=8)
    ax.text(1.5 * 0.62 * Hc, -8.5, 'crush, mm', ha='center', va='top', fontsize=6.3)
    ax = axs[2]
    h = Fg['obl_hist']
    ob = S['oblique']['mu_%.2f' % H.MU_ANVIL]
    tms = h[:, 0] * 1e3
    ax.plot(tms, -h[:, 4] / np.maximum(h[:, 3], 1), color=BLUE, label='lattice liner')
    ax.axhline(H.MU_ANVIL, color=GREY, ls='--', lw=0.9)
    ax.axhline(0, color='k', lw=0.4)
    ax.text(tms[-1], H.MU_ANVIL * 1.04, 'liner that cannot shear\n(friction at the anvil)', color=GREY, ha='right', va='bottom', fontsize=6.3)
    ax.text(2.75, -0.13, 'above zero the liner\nholds the head back;\nbelow, the crushing\ncolumns push it on', color=BLUE, fontsize=6.0, va='center')
    ax.set_xlabel('time, ms'); ax.set_ylabel('tangential / normal force')
    ax.set_ylim(-0.25, H.MU_ANVIL * 1.6); ax.set_xlim(0, tms[-1])
    ax.set_title('(c) 45° impact, plane model', loc='left', fontsize=8)
    save(fig, 'F4_cell_behaviour')


# ---------------------------------------------------------------------------------------------
# F5  the finite-element model
# ---------------------------------------------------------------------------------------------
def F5(S, Fg):
    fe = S['fe_final']
    X, conn, kind, dia, vm, u = (Fg['fe_' + k] for k in ('X', 'conn', 'kind', 'dia', 'vm', 'u'))
    feet, on, n0, c, im, mode = (Fg['fe_' + k] for k in ('feet', 'on', 'n0', 'c', 'im', 'mode'))
    im = int(im)
    e1 = H.unit(np.cross(n0, H.EX)) if abs(n0[0]) < 0.9 else H.unit(np.cross(n0, H.EY))
    e2 = np.cross(n0, e1)
    mid = X[conn].mean(1)
    xm = X[conn[im]].mean(0)
    # slab through the centre that contains the most stressed element
    tdir = (xm - c) - ((xm - c) @ n0) * n0
    e1 = H.unit(tdir) if np.linalg.norm(tdir) > 0.5 else e1
    e2 = np.cross(n0, e1)
    slab = (np.abs((mid - c) @ e2) < 0.55 * H.PITCH) & (np.abs((mid - c) @ e1) < 46)
    fig = plt.figure(figsize=(FULL, 3.0))
    ax = fig.add_axes([0.06, 0.50, 0.74, 0.46])
    amp = 3.0
    def seg(disp, a):
        Pd = X + a * disp
        return np.stack([(Pd[conn[slab]] - c) @ e1, (Pd[conn[slab]] - c) @ n0], -1)
    lw = np.where(kind[slab] == 2, 0.9, np.maximum(dia[slab], 0.8) * 1.15)
    lc = LineCollection(seg(u, amp), array=vm[slab], cmap='viridis', linewidths=lw, capstyle='round')
    lc.set_clim(0, H.SIG_Y)
    ax.add_collection(lc)
    ft = (X[feet] - c)
    fs = np.abs(ft @ e2) < 0.55 * H.PITCH
    ax.plot(ft[fs] @ e1, ft[fs] @ n0 - 0.9, '^', ms=3.2, color='k', mfc='none', mew=0.6)
    hd = X[on] - c
    hs = np.abs(hd @ e2) < 0.55 * H.PITCH
    dz = (u[on] @ n0)[hs]
    for xh, zh, dzz in zip(hd[hs] @ e1, hd[hs] @ n0, dz):
        ax.annotate('', (xh, zh + amp * dzz + 0.6), (xh, zh + amp * dzz + 5.0), arrowprops=dict(arrowstyle='-|>', lw=0.7, color=RED, mutation_scale=5))
    ytop = 1.2 - amp * fe['anvil_delta']
    ax.plot([-30, 30], [ytop + 5.2] * 2, color=RED, lw=1.6)
    ax.text(31, ytop + 5.2, 'flat rigid anvil,\ndisplaced %.2f mm' % fe['anvil_delta'], color=RED, fontsize=6.5, va='center')
    xr, zr = (xm - c) @ e1, (xm - c + amp * u[conn[im]].mean(0)) @ n0
    ax.add_patch(Circle((xr, zr), 3.2, fill=False, ec=RED, lw=1.1))
    ax.annotate('maximum von Mises\n%.0f MPa (%s)' % (fe['vm_max'], fe['vm_max_kind']), (xr - 3.2, zr), (-46, zr + 3), fontsize=6.5, color=RED, va='center',
                ha='right', arrowprops=dict(arrowstyle='-', lw=0.6, color=RED))
    ax.text(0, (ft[fs] @ n0).min() + 1.0, 'feet held in x, y, z (rigid headform)', fontsize=6.5, va='top', ha='center')
    ax.set_xlim(-64, 64); ax.set_aspect('equal'); ax.autoscale_view(scalex=False)
    ax.axis('off')
    cb = fig.colorbar(lc, ax=ax, fraction=0.025, pad=0.01)
    cb.set_label('von Mises, MPa', fontsize=7)
    ax.set_title('(a) rear pad, slice through the impact site, at %s; displacement x%d' % (fe['anvil_limit'], amp), loc='left', fontsize=8)
    # (b) plan of the contact and the stress in each column
    ax = fig.add_axes([0.05, 0.03, 0.27, 0.42])
    colm = kind == 0
    r1, r2 = (mid[colm] - c) @ e1, (mid[colm] - c) @ e2
    o = np.argsort(vm[colm])
    sc = ax.scatter(r1[o], r2[o], c=vm[colm][o], s=3, cmap='viridis', vmin=0, vmax=H.SIG_Y, linewidths=0, rasterized=True)
    rc = np.sqrt(2 * S['final']['zones']['rear']['R'] * fe['anvil_delta'])
    ax.add_patch(Circle((0, 0), rc, fill=False, ec=RED, lw=0.9))
    ax.set_aspect('equal'); ax.axis('off')
    ax.set_title('(b) plan: contact circle', loc='left', fontsize=8)
    ax.text(0.5, -0.03, '%d columns in contact, %.0f N' % (fe['anvil_cols'], fe['anvil_force']), transform=ax.transAxes, ha='center', fontsize=6.5)
    # (c) buckling mode in uniform compression
    ax = fig.add_axes([0.36, 0.03, 0.34, 0.42])
    sl2 = slab & (np.abs((mid - c) @ e1) < 17)
    def seg2(a):
        Pd = X + a * mode
        return np.stack([(Pd[conn[sl2]] - c) @ e1, (Pd[conn[sl2]] - c) @ n0], -1)
    ax.add_collection(LineCollection(seg2(0.0), colors='#bbbbbb', linewidths=0.8))
    ax.add_collection(LineCollection(seg2(2.2), colors=BLUE, linewidths=1.3))
    ax.set_xlim(-19, 19); ax.set_aspect('equal'); ax.autoscale_view(scalex=False); ax.axis('off')
    ax.set_title('(c) first buckling mode', loc='left', fontsize=8)
    ax.text(0.5, -0.03, 'the tie plane slides: effective\nlength %.2f x tier height' % fe['K_eff'], transform=ax.transAxes, ha='center', va='top', fontsize=6.5)
    # material and model box
    ax = fig.add_axes([0.71, 0.03, 0.28, 0.42]); ax.axis('off')
    txt = ('MODEL\n%d beam elements, %d nodes,\n%d freedoms; 4 per column tier;\nskins as web strips\n\n'
           'MATERIAL  SLS PA11, Z direction\nE = %.0f MPa, v = %.1f\nyield %.0f MPa, %.2f g/cm3\n\n'
           'RESULT\nE_n = %.0f MPa, G = %.2f MPa\nG / E_n = %.3f') % (fe['n_elem'], fe['n_nodes'], fe['n_dof'], H.E_S, H.NU_S, H.SIG_Y,
                                                                 H.DENSITY * 1e3, fe['E_n'], fe['G'], fe['G'] / fe['E_n'])
    ax.text(0.0, 1.0, txt, va='top', fontsize=5.8, family='DejaVu Sans Mono',
            bbox=dict(boxstyle='round,pad=0.4', fc='#f4f4f4', ec='#999999', lw=0.5))
    save(fig, 'F5_fe_model')


# ---------------------------------------------------------------------------------------------
# F6  preliminary design -> iterations -> final design
# ---------------------------------------------------------------------------------------------
def draw_cell(ax, d, t, N, p, dt, x0, col_c, label):
    Hc = t - H.SKIN
    for i in range(3):
        xc = x0 + i * p
        ax.add_patch(plt.Rectangle((xc - d / 2, 0), d, Hc, fc=col_c, ec='none'))
    for l in range(1, N):
        ax.add_patch(plt.Rectangle((x0 - d / 2, l * Hc / N - dt / 2), 2 * p + d, dt, fc=ORANGE, ec='none'))
    for y in (-H.SKIN / 2, Hc + H.SKIN / 2):
        ax.add_patch(plt.Rectangle((x0 - p / 2, y - H.SKIN / 2), 3 * p, H.SKIN, fc='#555555', ec='none'))
    ax.text(x0 + p, -4.0, label, ha='center', va='top', fontsize=6.3)


def F6(S, Fg):
    fin, pre, hist = S['final'], S['prelim'], S['history']
    fig = plt.figure(figsize=(FULL, 2.6))
    ax = fig.add_axes([0.0, 0.08, 0.30, 0.80])
    draw_cell(ax, pre['x'][2], pre['x'][6], pre['N'], pre['p'], pre['d_tie'], 0, GREY,
              'start: %.2f mm columns\n%d tiers, pitch %.0f mm\n%.0f g liner, bottoms out' % (pre['x'][2], pre['N'], pre['p'], pre['mass']))
    off = 3 * pre['p'] + 16
    built = json.load(open(os.path.join(H.OUT_DIR, 'summary.json')))['results']        # the liner as printed (STLs)
    m_built = sum(r['mass_g'] for r in built if r['name'].startswith('pad_'))
    draw_cell(ax, fin['x'][2], fin['x'][6], fin['N'], fin['p'], fin['d_tie'], off, BLUE,
              'final: %.2f mm columns\n%d tiers, pitch %.1f mm\n%.0f g liner as printed' % (fin['x'][2], fin['N'], fin['p'], m_built))
    ax.set_xlim(-4, off + 3 * fin['p'] + 1); ax.set_ylim(-13, 32); ax.set_aspect('equal'); ax.axis('off')
    ax.set_title('(a) rear-zone cell, to scale', loc='left', fontsize=8)
    ax = fig.add_axes([0.385, 0.17, 0.29, 0.70])
    ax2 = ax.twinx()
    k, edges = 0, []
    for hrec in hist:
        st = np.array(hrec['steps'])
        it = k + np.arange(len(st))
        ax.plot(it, st[:, 0], color=BLUE)
        ax2.plot(it, st[:, 1], color=RED, lw=0.9)
        k += len(st)
        edges.append(k - 0.5)
        ax.plot([k - 1], [hrec['J_true']], 'o', color=BLUE, ms=3.5, mfc='white')
        ax2.plot([k - 1], [hrec['viol_true']], 's', color=RED, ms=3, mfc='white')
    for e in edges[:-1]:
        ax.axvline(e, color='#999999', lw=0.6, ls=':')
    ax2.axhline(0, color=RED, lw=0.5, ls='--')
    ax.set_xlabel('optimiser iteration (dotted: model corrected)')
    ax.set_ylabel('objective J', color=BLUE); ax2.set_ylabel('worst constraint (>0 = violated)', color=RED)
    ax2.spines['right'].set_visible(True)
    ax.set_title('(b) sizing the chosen architecture', loc='left', fontsize=8)
    ax.text(0.98, 0.96, 'open markers:\ncolumn model', transform=ax.transAxes, ha='right', va='top', fontsize=6.3)
    ax = fig.add_axes([0.825, 0.17, 0.17, 0.70])
    sw = [r for r in S['sweep'] if r['J_total'] is not None and np.isfinite(r['J_total'])]
    for r in sw:
        ax.plot(r['mass'], r['J_total'], 'o', ms=3, color=BLUE if r['feasible'] else '#bbbbbb', mfc=BLUE if r['feasible'] else 'none', mew=0.6)
    b = min((r for r in sw if r['feasible']), key=lambda r: r['J_total'])
    ax.plot(b['mass'], b['J_total'], 'o', ms=7, mfc='none', color=RED, mew=1.1)
    ax.set_xlabel('liner mass, g'); ax.set_ylabel('objective J')
    title = '(c) %d architectures' % len(sw)
    cpath = os.path.join(H.OUT_DIR, 'cells.json')         # the cell study (helmet.py --cells), face cap on
    if os.path.exists(cpath):
        C = json.load(open(cpath))
        mk = dict(hollow=('^', GREEN), braced=('s', ORANGE), gyroid=('D', PURPLE))
        runs = [r for r in C['runs'] if r.get('cap') and r.get('cell') in mk and np.isfinite(r.get('J', np.inf))]
        for r in runs:                                    # filled only if the cell's best also passes after rounding
            m, c = mk[r['cell']]                          # and the generator's build checks
            ok = r['feasible'] and C['cells'].get(r['cell'] + '_cap', {}).get('feasible', False)
            ax.plot(r['mass'], r['J'], m, ms=3, color=c, mfc=c if ok else 'none', mew=0.6)
        for cell, (m, c) in mk.items():
            ax.plot([], [], m, ms=3, color=c, mfc='none', mew=0.6, label=cell)
        ax.legend(fontsize=5.8, loc='lower right', handletextpad=0.1, borderaxespad=0.1)
        title = '(c) %d + %d candidates' % (len(sw), len(runs))
    ax.set_title(title, loc='left', fontsize=8)
    save(fig, 'F6_iteration')


# ---------------------------------------------------------------------------------------------
# F7  simulated drops
# ---------------------------------------------------------------------------------------------
def F7(S, Fg):
    fin = S['final']
    fig, axs = plt.subplots(1, 2, figsize=(FULL, 2.2), gridspec_kw=dict(wspace=0.32))
    ax = axs[0]
    for T, c, ls in (('cold', SKY, '-'), ('ambient', BLUE, '-'), ('hot', RED, '-')):
        ax.plot(Fg['rear_%s_t' % T], Fg['rear_%s_a' % T], color=c, ls=ls, label='lattice, %s (%.0f g)' % (T, fin['tab']['rear'][T]['a']))
    ax.plot(Fg['eps_rear_t'], Fg['eps_rear_a'], color=GREY, ls='--', label='EPS baseline (%.0f g)' % S['eps']['rear']['a'])
    ax.axhline(H.A_LIMIT, color='k', lw=0.6); ax.text(0.05, H.A_LIMIT + 3, 'EN 1077 limit 250 g', fontsize=6.3)
    ax.axhline(H.A_DESIGN, color='k', lw=0.6, ls=':'); ax.text(0.05, H.A_DESIGN + 3, 'design value %.0f g' % H.A_DESIGN, fontsize=6.3)
    ax.set_xlabel('time from first contact, ms'); ax.set_ylabel('headform acceleration, g'); ax.set_ylim(0, 275)
    ax.legend(fontsize=6.3, loc='lower right')
    ax.set_title('(a) rear site, %.2f m/s, %.1f kg, loading phase' % (H.V_IMP, H.M_HEAD), loc='left', fontsize=8)
    ax = axs[1]
    w, x = 0.26, np.arange(4)
    for i, (T, c) in enumerate((('cold', SKY), ('ambient', BLUE), ('hot', RED))):
        ax.bar(x + (i - 1) * w, [fin['tab'][z][T]['a'] for z in H.ZN], w, color=c, label=T)
    ax.plot(x, [S['eps'][z]['a'] for z in H.ZN], 'D', color=GREY, ms=4, label='EPS baseline')
    ax.axhline(H.A_LIMIT, color='k', lw=0.6); ax.axhline(H.A_DESIGN, color='k', lw=0.6, ls=':')
    ax.set_xticks(x); ax.set_xticklabels(H.ZN); ax.set_ylabel('peak acceleration, g'); ax.set_ylim(0, 275)
    ax.legend(fontsize=6.3, ncol=2, loc='lower center', frameon=True, framealpha=0.92, edgecolor='none')
    ax.set_title('(b) all four sites', loc='left', fontsize=8)
    save(fig, 'F7_drop')


# ---------------------------------------------------------------------------------------------
# F1  the service and the process chain
# ---------------------------------------------------------------------------------------------
def F1(S, Fg):
    fig = plt.figure(figsize=(FULL, 2.12))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 36.5); ax.axis('off')
    steps = [('1 Scan', 'phone depth scan\n+ 3 tape checks', 'mesh, 3 numbers', 'within 3 mm\nof the tape'),
             ('2 Clean', 'align, fill, smooth,\noffset 3 mm', 'head datum\nr(θ, φ)', 'watertight,\ncurvature bounded'),
             ('3 Design', 'zones, optimiser,\nlattice, shell, ID', 'one script,\n6 STL files', 'build rules +\nSTL checks pass'),
             ('4 Build', 'SLS PA11, pads\nbuilt columns-up', 'build file,\nbatch ID', 'bureau rules,\nenvelope'),
             ('5 Finish', 'depowder, blast,\ndye shell, clip in', 'helmet', 'pad mass ±5%,\nID matches'),
             ('6 Use', 'fit check; crash →\nreprint the pad', 'crash record', '—')]
    w, gap = 14.2, 2.6
    for i, (h, what, data, gate) in enumerate(steps):
        x = 1 + i * (w + gap)
        ax.add_patch(FancyBboxPatch((x, 12), w, 15, boxstyle='round,pad=0.3', fc='#eef3f8', ec=BLUE, lw=0.8))
        ax.text(x + w / 2, 25.2, h, ha='center', va='center', fontsize=8, weight='bold', color=BLUE)
        ax.text(x + w / 2, 18.2, what, ha='center', va='center', fontsize=6.5)
        ax.text(x + w / 2, 9.2, data, ha='center', va='top', fontsize=6.3, color=GREEN)
        ax.text(x + w / 2, 3.6, gate, ha='center', va='top', fontsize=6.3, color=RED)
        if i < 5:
            ax.annotate('', (x + w + gap - 0.3, 19.5), (x + w + 0.5, 19.5), arrowprops=dict(arrowstyle='-|>', lw=0.9, color='k', mutation_scale=7))
    ax.text(0.2, 8.0, 'data\nout', fontsize=6.3, color=GREEN, va='top', ha='left', rotation=90)
    ax.text(0.2, 2.6, 'gate', fontsize=6.3, color=RED, va='top', ha='left', rotation=90)
    ax.annotate('', (1 + 2 * (w + gap) + w / 2, 27.6), (1 + 5 * (w + gap) + w / 2, 27.6),
                arrowprops=dict(arrowstyle='-|>', lw=0.8, color=GREY, connectionstyle='arc3,rad=0.12', mutation_scale=7))
    ax.text(1 + 3.5 * (w + gap) + w / 2, 31.6, 'crash records re-weight the zones', ha='center', va='bottom', fontsize=6.3, color=GREY)
    save(fig, 'F1_process_chain')


# ---------------------------------------------------------------------------------------------
# F9  strap-anchor topology optimisation (reads out/topology_fig.npz and topology.json from  helmet.py --topology)
# ---------------------------------------------------------------------------------------------
def F9(S, Fg):
    T = json.load(open(os.path.join(H.OUT_DIR, 'topology.json')))
    Z = np.load(os.path.join(H.OUT_DIR, 'topology_fig.npz'))
    k = 'to%.2f' % (T['choice'] if T.get('choice') is not None else H.TO_KEEP)
    a0 = sorted(T['anchors'])[0]
    R = T['anchors'][a0]['runs']
    s, w, h = Z['S'][:, 0], Z['W'][0], H.TO_H
    ext = (s[0] - h / 2, s[-1] + h / 2, w[0] - h / 2, w[-1] + h / 2)
    vmax = max(Z['stadium_vm'].max(), Z[k + '_vm'].max())
    fig, axs = plt.subplots(2, 2, figsize=(FULL, 4.3), gridspec_kw=dict(wspace=0.5, hspace=0.6))
    def base(ax, title):
        ax.imshow(np.where(Z['act'], 0.0, np.nan).T, origin='lower', extent=ext, cmap='Greys', vmin=-1, vmax=1)
        ax.contour(s, w, Z['slot'].T.astype(float), [0.5], colors='k', linewidths=0.6)
        ax.contour(s, w, (Z['dl'] > 0.01).T.astype(float), [0.5], colors=GREY, linewidths=0.5, linestyles=':')
        ax.set_xlim(-26, 26); ax.set_ylim(w[0], 16); ax.set_aspect('equal')
        ax.set_xlabel('along the slot, mm'); ax.set_ylabel('above slot centre, mm')
        ax.set_title(title, loc='left', fontsize=7.5)
    for ax, lab, key in ((axs[0, 0], 'stadium boss', 'stadium'), (axs[1, 0], 'TO, interpreted', k)):
        base(ax, '(%s) %s: %.0f mm3 added\npeak %.0f MPa at %.0f N, %.1f mm mesh' %
             ('a' if key == 'stadium' else 'c', lab, R['%s@%.2f' % (key, h)]['vol'], R['%s@%.2f' % (key, h)]['vm'], H.STRAP_F, h))
        im = ax.imshow(np.where(Z['act'], Z[key + '_vm'], np.nan).T, origin='lower', extent=ext, cmap='viridis', vmin=0, vmax=vmax)
        ax.contour(s, w, Z[key + '_mask'].T.astype(float), [0.5], colors=RED, linewidths=0.8)
        fig.colorbar(im, ax=ax, fraction=0.035, pad=0.03).set_label('von Mises at %.0f N, MPa' % H.STRAP_F, fontsize=6.5)
    base(axs[0, 1], '(b) SIMP density at %s x the stadium volume\nwhite 0 to black 1; grey: shell, not designable' % k[2:])
    axs[0, 1].imshow(np.where(Z['dl'] > 0.01, Z[k + '_x'], np.nan).T, origin='lower', extent=ext, cmap='Greys', vmin=0, vmax=1)
    ax = axs[1, 1]
    hi = Z[k + '_hist']
    for p, c in zip(H.TO_PEN, (SKY, BLUE, RED)):
        m = hi[:, 0] == p
        ax.plot(np.flatnonzero(m), hi[m, 2], color=c, label='p = %g' % p)
    ax.set_xlabel('iteration'); ax.set_ylabel('summed compliance, N mm'); ax.legend(fontsize=6.3)
    ax.set_title('(d) history (continuation on the penalisation)', loc='left', fontsize=7.5)
    save(fig, 'F9_anchor_to')


FIGS = dict(F1=F1, F2=F2, F3=F3, F4=F4, F5=F5, F6=F6, F7=F7, F9=F9)

if __name__ == '__main__':
    os.chdir(os.path.dirname(os.path.abspath(__file__)))   # paths below are relative to this file's folder
    S, Fg = load()
    H.apply_design(S['final'])                            # draw the optimiser's design, whatever the file's block holds
    for name in (sys.argv[1:] or list(FIGS)):
        FIGS[name](S, Fg)
