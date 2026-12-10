#!/usr/bin/env python3
"""
helmet.py  -  DfAM coursework: scan-to-print ski helmet (EN 1077 Class B), CAD in code.
ONE FILE: geometry (six STL files), the mesh checker, and the analysis behind the sizes.

Davin Sheikholeslami, Design for Additive Manufacturing coursework, Imperial College London.

HOW TO RUN (Python 3.10+, numpy and scipy only; nothing else to install)
  python helmet.py                      build the six STL files into ./out/ and check them
                                        (about 3 minutes; about 1.1 GB of memory at the peak)
  python helmet.py --fast --pads rear   one pad at the coarsest safe voxel: a two-minute look
  python helmet.py --analysis           re-derive the lattice sizes: column model, optimiser over
                                        27 architectures, beam FE, drop and oblique models
                                        (15 to 25 minutes on 6 or 7 cores; writes out/analysis.json)
  python helmet.py --analysis --quick   the same, but sizing only the architecture in the
                                        parameter block (about 8 minutes on one core)
  python helmet.py --cells              the cell study: hollow, braced and gyroid cells sized by the
                                        same optimiser against the same limits as the tied columns
                                        (about 40 minutes on 4 cores; writes out/cells_log.txt)
  python helmet.py --topology           the strap-anchor topology optimisation (SIMP) and the stress
                                        check of each anchor (a few minutes; writes out/topology_log.txt)
  python helmet.py --scan HEAD.obj      OPTIONAL: the same build on a real head scan (OBJ or binary
                                        STL, in mm, cm or m) instead of the stand-in. The file is
                                        assumed +z up with the face along -y, as the module's sample
                                        scan is; otherwise say which way it points, e.g.
                                        --scan HEAD.obj --up +y --front +z . The scan is aligned
                                        here (section 1b), the load case takes the nearest EN 960
                                        headform, and everything goes to ./out_scan/. Add --analysis to
                                        size the lattice for that head, then build with
                                        --design out_scan/analysis.json to use those sizes. Without
                                        --scan nothing reads a data file.

WHAT IT DOES
  1. Head datum: a stand-in ellipsoid, or a head scan (--scan, or HEAD_SCAN_PATH - one line).
  2. Liner: five pads (crown, front, rear, left, right). Each is a column lattice whose
     columns follow the local head normal, tied at mid-height by a square grid with NO
     diagonals, between two perforated skins; clip bosses on the outer skin; a brow vent
     channel in the front pad; an embossed ID plate (text + ECC 200 Data Matrix) on the rear pad.
  3. Shell: 1.5 mm offset of the liner's outer surface with rim bead, vents, four strap
     slots, goggle-strap retainer and windows for the clip bosses.
  4. Everything is one signed-distance field (SDF) per part, meshed by the marching cubes
     written below, checked (manifold / orientable / volume / one component) and written
     as binary STL in millimetres, in build orientation, to ./out/.
  5. Sections 9-14 are the engineering: how one column crushes (nonlinear bar-chain model),
     what that does in a head impact, a 3-D beam finite-element model of a whole pad, and the
     optimisation that produced ZONE_T, ZONE_D, PITCH, N_TIERS and D_TIE in the block below.
     --analysis prints those values and says whether the block already holds them.
     Section 14b (--cells) asks whether another cell (tube columns, braced columns, a gyroid sheet)
     would make the liner lighter or help in rotation, on the same models and limits.
     Section 14c (--topology) topology-optimises the thickening round the four strap slots, the one
     solid, load-carrying feature where stiffness is the right objective, and stress-checks the anchors.

WHY THESE SIZES
  A first hand sizing used 0.9-1.0 mm columns and treated every tier as a braced strut. A tie grid
  with no diagonals braces nothing: the column model in section 9 shows that design absorbing about
  an eighth of the energy assumed and bottoming out. The sizes below come from the corrected model:
  3.05-3.55 mm columns at 8 mm pitch, one tie plane, 30 mm liner.

WHY SDF + MARCHING CUBES: thousands of struts, holes and bosses cannot live in a B-rep
timeline; a distance field unions them with a min() and one grid gives a watertight surface
by construction.
"""
import sys, os, time, json, struct, hashlib, argparse
from collections import defaultdict
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')      # the analysis runs one process per core; maths-library threads on top only fight
import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu, eigsh, LinearOperator
from scipy.optimize import minimize
from scipy.interpolate import RectBivariateSpline

# =============================================================================
# PARAMETER BLOCK - every value used anywhere is here, with its source.
# =============================================================================
HEAD_SCAN_PATH = None      # head scan, OBJ or binary STL, as the scanner wrote it (see SCAN_UP, SCAN_FRONT).
                           # None = the stand-in ellipsoid below, so the default run needs no data file.
                           # Set here or with  --scan PATH ; section 1b puts the scan in this file's frame.
SCAN_UP      = '+z'        # axis of the scan FILE that points from chin to crown. The sample scan is +z; many phone
                           # apps write +y. Set here or with  --up  (one of +x -x +y -y +z -z)
SCAN_FRONT   = (0.0, -1.0) # (x, y) direction the face looks in the scan FILE, once SCAN_UP is turned to +z (the
                           # module's sample scan looks along -y). Set here, or as a file axis with  --front .
                           # Only its rough direction matters: the mirror fit refines it
SCAN_CROP    = 15.0        # mm: scan points further than this below the datum plane are dropped (nose,
                           # jaw, neck, shoulders). Nothing is built below the shell skirt, which ends at
                           # or above the datum, and the radius table carries the head straight down
SCAN_CONE    = 2.0         # deg: the head's radius in a direction = mean radius of the scan points within this
SCAN_SMOOTH  = 5.0         # deg (~12 mm on the head): Gaussian smoothing of the scanned surface, so hair tufts
                           # and scan noise smaller than the lattice pitch do not steer the columns (section 1)
SCAN_ENVELOPE = 1          # passes that push the smoothed surface back out over the tops of hair tufts
HEADFORM_CIRC = dict(A=500.0, E=540.0, J=570.0, M=600.0, O=620.0)   # mm head circumference of each EN 960
                           # headform size. A scan picks the nearest one as its load case
HEAD_A, HEAD_B, HEAD_C = 78.0, 98.0, 110.0   # stand-in ellipsoid semi-axes x,y,z (about 555 mm round)
FIT_OFFSET   = 3.0         # mm, comfort-pad gap head -> liner inner surface
COVER_Z0     = 30.0        # mm, Class B coverage plane height at y=0 above Frankfort. ASSUMED
COVER_K      = 0.15        # slope dz/dy of that plane (higher at brow, lower at nape). ASSUMED
CROWN_HALF   = 27.0        # deg, half-angle of the crown zone about +z: balances the five pads' areas
                           # (and so their STL face counts); 32 deg made the crown pad twice a side pad
ZONES        = ['crown', 'front', 'rear', 'left', 'right']
ZONE_T       = [30.0, 30.0, 30.0, 30.0, 30.0]     # mm liner thickness per zone (optimiser output, section 12)
ZONE_D       = [3.55, 3.40, 3.35, 3.05, 3.05]     # mm column diameter per zone at the nominal pitch (optimiser output,
                                                  # section 12; run with numpy 2.5.5 / scipy 1.18.1)
BLEND        = 15.0        # mm, smoothstep blend of d and t across zone boundaries
PITCH        = 8.0         # mm column pitch on the liner mid-surface (architecture sweep, section 12)
N_TIERS      = 2           # column tiers = tie planes + 1 (architecture sweep)
D_TIE        = 1.2         # mm tie diameter (architecture sweep)
D_MIN        = 0.8         # mm minimum strut diameter, SLS PA11 design rule (bureau design guides)
GAP_MIN      = 2.0         # mm minimum clear gap for powder escape
BOW          = 0.1         # pre-set column bow e = BOW * d, makes buckling repeatable
SKIN         = 0.8         # mm skin thickness
HOLE_OPEN    = 0.30        # skin open-area fraction. The first build used 0.50; at 0.30 the webs between
                           # holes are twice as wide, which is what holds a column foot against rotating
                           # (see skin_restraint). Still ~60x the shell's vent area, so air is not limited.
WEB_MIN      = 0.8         # mm minimum web left between skin holes (min wall)
HOLE_MIN_D   = 1.5         # mm minimum hole diameter
LAP          = 0.0         # mm stagger between the inner- and outer-skin seams of neighbouring pads.
                           # The first build used a 6 mm shiplap; inspection showed it left a strip
                           # ~10 mm wide with NO columns at every seam (a column needs both skins),
                           # and the skins are perforated anyway, so a butt seam protects better.
CLEAR        = 0.3         # mm assembled clearance pad-pad and liner-shell
EDGE         = 0.3         # mm skin left around a column foot at a pad edge. ASSUMED
CH_OFFSET    = 3           # brow channel: omitted column row, counted from the centre row, so it
                           # sits 15 mm off the front-centre impact site
CH_STEP      = 0.1         # mm diameter step-up of the channel's neighbour columns
BOSS_R       = 2.0         # mm clip-boss post radius. ASSUMED
BOSS_LIP     = 1.0         # mm hook lip overhang. ASSUMED
BOSS_LIP_R   = 0.9         # mm lip radius. ASSUMED
BOSS_FRAC    = [(0.2, 0.25), (0.8, 0.25), (0.35, 0.8)]   # boss positions as fractions of pad grid;
                           # the third is off-centre to clear the centre-line vents. ASSUMED
PLATE_W, PLATE_H = 58.0, 30.0   # mm ID plate size. ASSUMED
PLATE_RAISE  = 0.4         # mm plate stands proud of the inner skin (into the comfort gap)
EMBOSS       = 0.5         # mm emboss height (>= 0.5)
TEXT_PX      = 0.8         # mm font pixel = stroke width (>= 0.8)
DM_MODULE    = 1.0         # mm Data-Matrix-style module
ID_RECORD    = dict(rider='DS01', version='V1', batch='B001', date='11/2026')  # scan hash is computed
SHELL_T      = 1.5         # mm shell wall
RIM_BEAD     = 3.0         # mm rim bead thickness against warp
RIM_H        = 5.0         # mm height of the rim bead. ASSUMED
SKIRT        = 12.0        # mm the shell extends below the pad edge; carries the strap slots so the
                           # strap load goes shell rim -> strap, never into the lattice. ASSUMED
SLOT_W, SLOT_H = 22.0, 3.0 # mm strap slot
SLOT_BOSS_T  = 3.0         # mm local shell thickness at a strap slot
SLOT_BOSS_R  = 5.5         # mm half-width of that boss about the slot centre-line. ASSUMED
STRAP_AZ     = [25.0, 155.0, -60.0, -120.0]  # deg azimuth of the 4 anchors (0=+x right, 90=front). ASSUMED
# ---- strap-anchor topology optimisation (python helmet.py --topology ; section 14c) ----
ANCHOR_TO    = False       # True: the thickening round each strap slot is the layout found by topology optimisation
                           # (section 14c); False: the stadium, SLOT_BOSS_R about the slot. False because --topology
                           # found the stadium already within 1% of the best layout's stress and the most the TO could
                           # save is under 1.4 g (TO_ADOPT): TO adds nothing real here (out/topology_log.txt)
STRAP_F      = 500.0       # N per anchor, the retention-strength load. ASSUMED: EN 1077's retention test load is set in
                           # EN 13087-5, which I have not read. Stresses scale with it, so the log also gives the load at first yield
STRAP_ANG    = 30.0        # deg: second load case, the strap pulling towards the Y-yoke below the ear. ASSUMED
STRAP_WEB    = 20.0        # mm webbing width: the strap bears on this much of the slot's lower edge
TO_H         = 0.5         # mm element size of the topology mesh (plane-stress four-node squares)
TO_DESIGN    = (20.0, 12.0)   # mm design region: |s| <= 20 along the slot, up to 12 above its centre line (the
                              # stadium reaches 16.5 and 5.5), down to the rim
TO_FIELD     = (32.0, 24.0)   # mm shell modelled round it: |s| <= 32, up to 24 above the slot; fixed on those edges
TO_VOL       = (1.0, 0.75, 0.5)   # added material as a fraction of the stadium's, explored by --topology
TO_KEEP      = 0.75        # the fraction the build uses if ANCHOR_TO (--topology says whether the block holds its choice)
TO_ADOPT     = (0.10, 1.45)   # a TO layout replaces the stadium only if, at no stress penalty at any anchor, it lowers the
                              # peak stress by 10% or saves 1.45 g (1% of the shell) over the four. Less is inside the
                              # model's error (flat plate, linear, fixed far edges): adopting it would be decoration
TO_RAISE     = (2.0, 4.0)  # mm: the sizing check after the TO (L04 p76): the stadium with the slot raised this far
TO_PEN       = (1.0, 2.0, 3.0)    # SIMP penalisation, raised in steps from the convex p = 1 (continuation, L04 p60)
TO_RMIN      = 1.5         # mm density-filter radius: three elements, against checkerboards and mesh dependence (L04 p46, p51)
TO_ITER      = 40          # iterations per penalisation step at most; a step ends when no density moves by 0.01
TO_FEAT      = 1.0         # mm: post-processing opens and closes the layout with a disc of this radius, so no rib and no
                           # gap is under 2 mm wide (over three shell voxels; D_MIN is 0.8)
VENT_W       = 8.0         # mm vent slot width; <= 8 so the penetration striker meets material
VENT_L       = dict(brow=30.0, crown=40.0, rear=24.0)   # mm slot lengths. ASSUMED
CROWN_VENT_X = 25.0        # mm lateral offset of the two crown slots. ASSUMED
REAR_VENT_EL = 40.0        # deg elevation of the rear outlet slot. ASSUMED
RET_OPEN     = 45.0        # mm goggle-strap retainer opening
RET_R        = 2.2         # mm retainer bar radius. ASSUMED
RET_GAP      = 5.0         # mm clear gap bar-to-shell for the strap. ASSUMED
RET_ENTRY    = 2.0         # mm entry gap at the free end (strap squeezes past). ASSUMED
RET_H        = 12.0        # mm height of the retainer above the pad edge line. ASSUMED
DENSITY      = 1.03e-3     # g/mm3 sintered PA 1101 (EOS's current page; older sheets say 0.99)
BUILD_ENV    = (340.0, 340.0, 600.0)   # mm EOS P 396 envelope (assumed machine)
VOX_MIN      = 0.30        # mm finest pad voxel
VOX_K        = 0.5625      # coarsest safe voxel = VOX_K x thinnest strut (0.45 mm for 0.8 mm): above
                           # r/0.866 a strut can slip between grid nodes and break
VOX_SKIN     = 0.65        # coarsest safe voxel = VOX_SKIN x skin thickness: a sheet is kept whole as long as
                           # a grid node falls inside it whatever its orientation, i.e. voxel < thickness
VOX_SKIN_LAST = 0.75       # last resort for a large head whose pad is still over FACE_LIMIT at VOX_SKIN: the skin
                           # stays whole (voxel < thickness) and every file is still checked before it is kept
VOX_SHELL    = 0.6         # mm shell voxel (2.5 across the 1.5 mm wall); 0.5 gives ~2.0M faces, over the limit
FACE_TARGET  = 1.55e6      # faces aimed for per pad when choosing the voxel (limit 1.8M)
FACE_LIMIT   = 1.8e6       # acceptance limit (handbook limit is 2M)
ISO          = 1e-6        # iso-level: never mesh at exactly 0 (zero-area triangles, the pitfall in tutorial T02)
TAB_DEG      = 0.5         # deg resolution of the head radius table
OUT_DIR      = 'out'
# ---- material, load case and optimisation settings (used by  python helmet.py --analysis) ----
MATERIAL     = dict(name='PA11, laser sintered (EOS PA 1101)', liner_colour='natural white, bead-blasted',
                    shell_colour='dyed black, vapour-smoothed')
E_S          = 1400.0      # MPa tensile modulus of PA 1101 in the Z (build) direction: 1392 on EOS's UK page.
                           # Z, not XY (1600), because the pads are built with the columns upright, so the
                           # columns' own axis is the weak direction.
SIG_Y        = 46.0        # MPa tensile strength in Z (EOS UK page; 48 in XY). Used as the yield stress
NU_S         = 0.4         # Poisson's ratio. ASSUMED, generic polyamide
TEMP_FACTOR  = dict(cold=1.4, ambient=1.0, hot=0.8)   # on yield strength, for the conditioning cases. ASSUMED
G_ACC        = 9.81        # m/s2
H_DROP       = 1.5         # m drop height, EN 1077 flat anvil (5.42 m/s at impact)
V_IMP        = (2 * G_ACC * H_DROP) ** 0.5            # 5.42 m/s
M_HEAD       = 4.7         # kg, EN 960 headform J (57 cm) = the rider's size. ASSUMED for the stand-in head
HEADFORMS    = dict(A=3.1, E=4.1, J=4.7, M=5.6, O=6.1)   # kg, EN 960 headforms (SHARP test procedures, report ref. [14])
A_LIMIT      = 250.0       # g, EN 1077 peak acceleration limit
A_DESIGN     = 225.0       # g, design value in the worst (cold) state: 10% under the limit, for scatter and model error
STROKE       = 0.85        # usable share of the lock-up crush (struts stacked flat); the rest is margin
CRUSH_RUN    = 0.97        # the column model is run to this share of the lock-up crush
C_HINGE      = 0.60        # plastic-hinge constant: 2*theta/(6*eps) at eps = 0.7 (see zone_closed)
TILT         = 1 / 500.0   # out-of-plumb imperfection of a column. ASSUMED (usual structural value)
T_MIN, T_MAX = 14.0, 30.0  # mm liner thickness range: goggle fit below, bulk above (my limit)
T_STEP       = 6.0         # mm largest thickness step between neighbouring zones (smooth shell)
ZONE_W       = dict(crown=0.15, front=0.30, rear=0.35, side=0.20)   # where skiers hit their heads
                           # (report refs. [5]-[7]). A judgement, not data
LAM_M        = 0.3         # weight of liner mass in the objective
M_REF        = 150.0       # g, liner mass that scores 1
SIG_EPS      = 0.9         # MPa plateau of the EPS baseline. ASSUMED (the dense end of helmet EPS, report ref. [11])
ARCH_N       = (2, 3, 4)           # tiers explored
ARCH_P       = (5.0, 6.5, 8.0)     # mm pitches explored
ARCH_TIE     = (0.8, 1.2, 1.6)     # mm tie diameters explored
# ---- lattice cell types (the cell study,  python helmet.py --cells ; section 14b) ----
CELL         = 'tied'      # the design's cell: columns tied by one square grid with NO diagonals. The study
                           # sizes three candidates on equal terms: 'hollow' (tube columns, L05 p18 ref. [5]),
                           # 'braced' (the same columns with X diagonals in every tier, L06b p17 BCC/octet) and
                           # 'gyroid' (a sheet TPMS between the same skins, L06b p10 and T06b)
CELL_E       = 0.0         # the cell's own parameter: hollow = tube wall (mm), braced = diagonal diameter (mm);
                           # unused for tied and gyroid (a gyroid's pitch p is its cell size, its d its wall)
CELL_STUDY   = ([('tied', 0.0, 2, 8.0, 1.2)] +                  # (cell, CELL_E, tiers, pitch, tie) explored
                [('hollow', w, 2, p, 1.2) for w in (0.8, 1.0) for p in (6.5, 8.0, 10.0)] +
                [('braced', b, n, p, 1.2) for b in (0.8, 1.2) for n in (2, 3) for p in (8.0, 10.0, 12.0)] +
                [('gyroid', 0.0, 1, L, 0.0) for L in (10.0, 12.0, 15.0, 20.0, 25.0)])
C_PLAT       = 0.3         # gyroid plateau stress = C_PLAT x sig_y x rho^1.5: Gibson and Ashby's bending form for
                           # open cells (L06b p14 cites them). ASSUMED for a sheet gyroid; the study checks the
                           # same form against the column model on the tied cell and reruns at 0.5
DENS_K       = 1.4         # densification strain of the gyroid = 1 - DENS_K x rho (Gibson and Ashby). ASSUMED
G_HOM        = 3 / 8       # gyroid shear modulus = G_HOM x E_S x rho^2 (Gibson and Ashby, open cell). ASSUMED
RHO_EPS      = (0.060e-3, 0.090e-3)   # g/mm3, EPS density range for the energy-per-gram comparison. ASSUMED
MAX_OUTER    = 8           # surrogate-correction passes per architecture (at most)
CONV_TOL     = 0.01        # stop when the true objective changes by less than this fraction
PALM_F, PALM_R = 100.0, 15.0   # N, mm: handling load on a 30 mm patch
MU_ANVIL     = 0.3         # friction shell-on-anvil in the oblique model. ASSUMED
I_HEAD       = 0.02        # kg m2 head moment of inertia. ASSUMED (order of an EN 960 J headform)
R_HEAD       = 0.09        # m head radius at the impact site; the anvil force acts at this + liner. ASSUMED
# =============================================================================

DTH = DPH = np.radians(TAB_DEG)
NTH, NPH = int(round(180 / TAB_DEG)) + 1, int(round(360 / TAB_DEG)) + 1
TANH = np.tan(np.radians(CROWN_HALF))
# Zone score s_k = A[k].u ; a direction u belongs to the zone with the largest score. These five
# are the five upper faces of a cube-sphere, which is why each pad gets a clean structured grid.
A = np.array([[0, 0, TANH], [0, 1, 0], [0, -1, 0], [-1, 0, 0], [1, 0, 0]], float)
OPP = {1: 2, 2: 1, 3: 4, 4: 3}     # opposite zones never share an edge
# Cube-face frames (normal axis, grid axis a, grid axis b) for the structured grid of each pad.
EX, EY, EZ = np.eye(3)
FACE = [(EZ, EX, EY), (EY, EX, EZ), (-EY, EX, EZ), (-EX, EY, EZ), (EX, EY, EZ)]
SCL = np.array([1, 1, 1 / TANH])
KK = np.sqrt(1 + COVER_K ** 2)


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def smooth(x):
    """Smoothstep 0..1: zero slope at both ends, so blends leave no stiffness step."""
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


# -----------------------------------------------------------------------------
# 1. HEAD DATUM as a radius table r(theta, phi).
# Why a table: the ellipsoid and a real scan then go through exactly the same code, so the
# scan "drops in by changing one path". The head is star-shaped about its centre, so one radius
# per direction describes it. theta = angle from +z, phi = atan2(y, x).
# -----------------------------------------------------------------------------
def table_dirs():
    th = np.linspace(0, np.pi, NTH)[:, None]
    ph = np.linspace(-np.pi, np.pi, NPH)[None, :]
    return np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th) + 0 * ph], -1)


def head_table():
    U = table_dirs()
    if HEAD_SCAN_PATH is None:
        return 1 / np.sqrt((U[..., 0] / HEAD_A) ** 2 + (U[..., 1] / HEAD_B) ** 2 + (U[..., 2] / HEAD_C) ** 2)
    # Scan route: scan_datum() (section 1b) reads the scan and puts it in this file's frame. The
    # radius is then found on a 2 deg grid of directions, in steps that all work on the sphere of
    # directions itself, not on (theta, phi) indices:
    #   1. the mean radius of the scan points within SCAN_CONE of each grid direction;
    #   2. a Gaussian average of step 1 over neighbouring directions (SCAN_SMOOTH), area-weighted.
    # Why not bins in (theta, phi), as this route first did: near the crown a phi bin is a sliver a
    # fraction of a millimetre wide, so the table took several values at the pole itself (7 mm apart
    # on the sample scan) and the crown columns, which follow the normal, crossed. And why smooth
    # over ~12 mm: the columns follow the normal of this surface, so hair tufts and scan noise on the
    # scale of the 8 mm pitch would tilt neighbouring columns into each other (the generator refused
    # the first scan run for exactly that). The clearance check in main measures what it costs.
    from scipy.spatial import cKDTree
    V = scan_datum()['skull']
    r = np.linalg.norm(V, axis=1)
    th = np.radians(np.arange(0, 181, 2.0))[:, None]
    ph = np.radians(np.arange(-180, 181, 2.0))[None, :]
    G = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th) + 0 * ph], -1).reshape(-1, 3)
    chord = lambda deg: 2 * np.sin(np.radians(deg) / 2)
    pr = cKDTree(V / r[:, None]).sparse_distance_matrix(cKDTree(G), chord(SCAN_CONE), output_type='ndarray')
    cnt = np.bincount(pr['j'], minlength=len(G))
    r1 = np.bincount(pr['j'], r[pr['i']], minlength=len(G)) / np.maximum(cnt, 1)
    seen = cnt > 0                                          # holes and cropped directions: nearest seen value
    r1[~seen] = r1[seen][cKDTree(G[seen]).query(G[~seen])[1]]
    gt = cKDTree(G)
    pp = gt.sparse_distance_matrix(gt, chord(3 * SCAN_SMOOTH), output_type='ndarray')
    pp = pp[pp['i'] != pp['j']]                             # each point's own term is added once below
    ang = 2 * np.arcsin(np.minimum(pp['v'] / 2, 1.0))
    area = np.maximum(np.sin(np.repeat(th.ravel(), ph.size)), np.radians(1.0) / 4)   # grid point's share of the sphere
    w = np.exp(-0.5 * (ang / np.radians(SCAN_SMOOTH)) ** 2) * area[pp['j']]
    sw = np.bincount(pp['i'], w, minlength=len(G)) + area  # (the pair list leaves out each point itself)
    blur = lambda f: (np.bincount(pp['i'], w * f[pp['j']], minlength=len(G)) + area * f) / sw
    C = blur(r1)
    # 3. Smoothing pulls the surface below the tops of hair tufts (on the sample scan 0.6% of the
    # covered points ended up to 1.3 mm inside the liner). So push it back out, smoothly: the largest
    # amount any point in a direction's cone stands above the surface, blurred the same way, added on
    # (SCAN_ENVELOPE passes; a further pass takes out most of what the blur of the last one left).
    for _ in range(SCAN_ENVELOPE):
        over = np.zeros(len(G))
        np.maximum.at(over, pr['j'], r[pr['i']] - C[pr['j']])
        C = C + blur(np.maximum(over, 0.0))
    C = C.reshape(th.size, ph.size)
    ti, pj = np.meshgrid(np.linspace(0, 90, NTH), np.linspace(0, 180, NPH), indexing='ij')
    return ndimage.map_coordinates(C, [ti, pj], order=1, mode='nearest')


# -----------------------------------------------------------------------------
# 1b. HEAD SCAN -> DATUM (only when a scan is given). The same steps as tutorial T07, slide 5,
# done numerically so the scan goes into the helmet with no hand work (the digital thread):
#   1. find the mid-sagittal plane by mirror registration (reflect the head through a trial plane,
#      minimise the trimmed distance back to the scan: "align on symmetric anatomy");
#   2. turn the scan so that plane is x = 0, +y is where the face looks and +z stays up;
#   3. find both ears as lateral bumps on the side of the head (the residual over a wide median);
#   4. datum: z = 0 at the mean height of the two ear centres (a stand-in for the Frankfort plane,
#      whose porion sits at the ear canal), y = 0 midway between brow and back of the head;
#   5. take the ears and everything SCAN_CROP below the datum out of the surface the liner follows.
# The ears are left out because a pinna is soft and folds under a comfort pad; the clearance check
# in main reports where they sit against the liner all the same.
# -----------------------------------------------------------------------------
_SCAN = {}


def read_scan(path):
    """Vertices (n,3) of an OBJ ('v' records only, so a texture never loads) or a binary STL."""
    if path.lower().endswith('.obj'):
        with open(path, 'rb') as f:                         # first three numbers of each 'v' line
            txt = b' '.join(b' '.join(l.split()[1:4]) for l in f.read().split(b'\n') if l.startswith(b'v '))
        return np.array(txt.decode().split(), float).reshape(-1, 3)
    return read_stl(path)[0]


def ear_map(P, side):
    """One ear on side +1 (right, +x) or -1 (left): lateral extent of the head over a 2 mm (y, z)
    grid, minus a 70 mm median of itself; the largest patch standing out by > 6 mm is the pinna.
    Returns the ear's box and centroid and a mask of the scan points that belong to it."""
    G, WIN = 2.0, 35
    sel = (side * P[:, 0] > 40) & (np.abs(P[:, 0]) < 130)
    pts, lat = P[sel], side * P[sel, 0]
    ye = np.arange(pts[:, 1].min(), pts[:, 1].max() + G, G)
    ze = np.arange(pts[:, 2].min(), pts[:, 2].max() + G, G)
    iy = np.clip(np.digitize(pts[:, 1], ye) - 1, 0, len(ye) - 1)
    iz = np.clip(np.digitize(pts[:, 2], ze) - 1, 0, len(ze) - 1)
    ext = np.full((len(ye), len(ze)), np.nan)
    o = np.argsort(lat)                                     # later writes win: largest extent per cell
    ext[iy[o], iz[o]] = lat[o]
    valid = ~np.isnan(ext)
    region = ndimage.binary_fill_holes(ndimage.binary_closing(valid, iterations=2))
    idx = ndimage.distance_transform_edt(~valid, return_distances=False, return_indices=True)
    filled = ext[idx[0], idx[1]]
    base = ndimage.median_filter(filled, size=WIN)
    core = ndimage.binary_erosion(region, iterations=WIN // 2)
    lab, nl = ndimage.label(np.where(core, filled - base, 0.0) > 6.0)
    assert nl > 0, ('no ear found on the %s side of the scan. Is it a head with its ears, and are --up and --front '
                    'right for this file?' % ('right' if side > 0 else 'left'))
    k = 1 + int(np.argmax(ndimage.sum(np.ones_like(filled), lab, np.arange(1, nl + 1))))
    yy, zz = np.nonzero(lab == k)
    ear = ndimage.binary_dilation(lab == k, iterations=2)  # take in the rim of the pinna too
    mask = np.zeros(len(P), bool)
    mask[np.flatnonzero(sel)] = ear[iy, iz] & (lat > base[iy, iz] + 3.0)
    return dict(y=float(ye[yy].mean() + G / 2), z=float(ze[zz].mean() + G / 2), z_top=float(ze[zz].max() + G),
                z_bottom=float(ze[zz].min()), y_front=float(ye[yy].max() + G), y_back=float(ye[yy].min())), mask


AXES = {'+x': (1, 0, 0), '-x': (-1, 0, 0), '+y': (0, 1, 0), '-y': (0, -1, 0), '+z': (0, 0, 1), '-z': (0, 0, -1)}


def up_rotation(up):
    """Rotation matrix that turns the file axis `up` onto +z (a quarter or half turn, no mirroring)."""
    u = np.array(AXES[up], float)
    if u[2] > 0.5:
        return np.eye(3)
    if u[2] < -0.5:
        return np.diag([1.0, -1.0, -1.0])                  # half turn about x
    a = np.cross(u, EZ)                                     # quarter turn about u x z
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + K + K @ K


def orient_scan(V):
    """Put a scan in mm with +z up. Units are read from the head's size: a head is about 0.25 m, so a
    file under 2 units across is in metres and one under 60 is in centimetres."""
    ext = float(np.ptp(V, axis=0).max())
    scale = 1000.0 if ext < 2.0 else 10.0 if ext < 60.0 else 1.0
    return (V * scale) @ up_rotation(SCAN_UP).T, scale


def scan_datum():
    """Read HEAD_SCAN_PATH once and return its points in this file's frame (section 1b)."""
    if HEAD_SCAN_PATH in _SCAN:
        return _SCAN[HEAD_SCAN_PATH]
    from scipy.spatial import cKDTree, ConvexHull
    t0 = time.time()
    V, scale = orient_scan(read_scan(HEAD_SCAN_PATH))
    f = unit(np.array([SCAN_FRONT[0], SCAN_FRONT[1], 0.0]))
    rt = np.cross(f, EZ)                                    # the subject's right, in the file's frame
    top = V[:, 2].max()
    s = V @ rt
    s0 = float(np.median(s[V[:, 2] > top - 100]))
    H = V[(V[:, 2] > top - 197) & (np.abs(s - s0) < 130)]   # cranium, eyes, ears, nose: no shoulders
    tree = cKDTree(H)
    Q = H[np.random.default_rng(1).choice(len(H), min(25000, len(H)), replace=False)]
    def nrm(yaw, el):
        return np.cos(el) * (np.cos(yaw) * rt + np.sin(yaw) * f) + np.sin(el) * EZ
    def cost(q):                                            # trimmed mean square mirror distance
        n = nrm(q[0], q[1])
        return np.mean(np.minimum(tree.query(Q - 2 * (Q @ n - q[2])[:, None] * n)[0], 4.0) ** 2)
    c0 = cost([0.0, 0.0, s0])
    fits = [minimize(cost, [y0, e0, s0], method='Nelder-Mead', options=dict(xatol=1e-5, fatol=1e-6, maxiter=2000))
            for y0 in np.radians([-3.0, 0.0, 3.0]) for e0 in np.radians([-2.0, 2.0])]
    best = min(fits, key=lambda r: r.fun)
    ex = nrm(best.x[0], best.x[1])
    ez = unit(EZ - (EZ @ ex) * ex)
    ey = np.cross(ez, ex)                                   # front: x right, y front, z up is right-handed
    P = (V - best.x[2] * ex) @ np.array([ex, ey, ez]).T
    P = P[P[:, 2] > P[:, 2].max() - 230]                    # head and neck (the ear map needs the jaw)
    earR, mR = ear_map(P, 1)
    earL, mL = ear_map(P, -1)
    assert abs(earR['z'] - earL['z']) < 15 and abs(earR['y'] - earL['y']) < 15, (
        'the two "ears" found are %.0f mm apart in height and %.0f mm front to back, so the scan is not upright. '
        'Check --up and --front.' % (abs(earR['z'] - earL['z']), abs(earR['y'] - earL['y'])))
    z0 = 0.5 * (earR['z'] + earL['z'])
    band = (np.abs(P[:, 0]) < 20) & (P[:, 2] > z0 + 30) & (P[:, 2] < z0 + 60)
    y0 = 0.5 * (P[band, 1].max() + P[band, 1].min())
    P = P - np.array([0.0, y0, z0])
    for e in (earR, earL):
        for key in ('y', 'y_front', 'y_back'):
            e[key] -= y0
        for key in ('z', 'z_top', 'z_bottom'):
            e[key] -= z0
    ear = mR | mL
    keep = P[:, 2] > -SCAN_CROP
    # Tape circumference: the largest convex-hull perimeter of a 2 mm horizontal slice of the skull
    # between 20 and 80 mm above the datum (the hull is what a tape measure reads over hair).
    circ = max(ConvexHull(P[~ear & (np.abs(P[:, 2] - zc) < 1.0), :2]).area for zc in np.arange(20.0, 81.0, 2.0))
    assert 440.0 < circ < 720.0, ('the aligned scan measures %.0f mm round the head, outside any adult head (440-720 mm). '
                                  'Check its units and --up / --front.' % circ)
    front = np.abs(P[:, 0]) < 15
    info = dict(points=len(V), units_scale=scale, mirror_rms=float(np.sqrt(best.fun)), mirror_rms_start=float(np.sqrt(c0)),
                yaw_deg=float(np.degrees(best.x[0])), tilt_deg=float(np.degrees(best.x[1])), plane_offset=float(best.x[2]),
                ear_right=earR, ear_left=earL, ear_points=int(ear.sum()), circumference=float(circ),
                length=float(P[front & (P[:, 2] > 20), 1].max() - P[front & (P[:, 2] > 20), 1].min()),
                breadth=float(np.ptp(P[~ear & (P[:, 2] > 20), 0])), vertex=float(P[:, 2].max()),
                nose_tip=P[front][np.argmax(P[front, 1])].tolist(), seconds=time.time() - t0,
                file_to_helmet=np.r_[np.c_[np.array([ex, ey, ez]), [-best.x[2], -y0, -z0]], [[0, 0, 0, 1]]].tolist())
    _SCAN[HEAD_SCAN_PATH] = d = dict(skull=P[keep & ~ear], all=P[keep], ear=ear[keep], info=info)
    return d


def coords(X, Y, Z):
    """Radius and table coordinates of points (any broadcastable shapes)."""
    rho = np.sqrt(X * X + Y * Y + Z * Z)
    ti = np.arccos(np.clip(Z / rho, -1, 1)) / DTH
    pj = (np.arctan2(Y, X) + np.pi) / DPH + 0 * ti
    return rho, (ti.ravel(), pj.ravel(), rho.shape)


def look(tab, c):
    """Bilinear lookup of a (theta, phi) table."""
    return ndimage.map_coordinates(tab, [c[0], c[1]], order=1, mode='nearest').reshape(c[2])


def lookp(tab, P):
    return look(tab, coords(P[..., 0], P[..., 1], P[..., 2])[1])


def cos_gamma(R):
    """cos of the angle between the radial direction and the surface normal of r(theta,phi).
    Why: (rho - r) is a radial gap; multiplying by cos(gamma) turns it into a true (first-order)
    normal distance, so skins and the shell come out at their real thickness."""
    th = np.linspace(0, np.pi, NTH)[:, None]
    st = np.maximum(np.sin(th), 1e-2)
    Rt = np.gradient(R, DTH, axis=0)
    Rp = np.gradient(R, DPH, axis=1)
    return 1 / np.sqrt(1 + (Rt / R) ** 2 + (Rp / (R * st)) ** 2)


def normals(R, u):
    """Outward unit normals of the radial surface R at unit directions u (n,3), by finite
    differences along any two tangent directions (no pole singularity that way)."""
    e1 = np.cross(u, EZ)
    bad = np.linalg.norm(e1, axis=1) < 1e-6
    e1[bad] = np.cross(u[bad], EX)
    e1 = unit(e1)
    e2 = np.cross(u, e1)
    d = 0.03
    r = lookp(R, u)
    g1 = (lookp(R, unit(u + d * e1)) - lookp(R, unit(u - d * e1))) / (2 * np.arctan(d))
    g2 = (lookp(R, unit(u + d * e2)) - lookp(R, unit(u - d * e2))) / (2 * np.arctan(d))
    return unit(u - (g1 / r)[:, None] * e1 - (g2 / r)[:, None] * e2)


def build_tables():
    """All the direction tables the geometry needs, in one dict."""
    U = table_dirs()
    head = head_table()
    rin = head + FIT_OFFSET                      # radial offset; within 0.2 mm of a normal offset here
    gin = cos_gamma(rin)
    # Zone blend: weight of zone k falls smoothly to zero BLEND/2 away from where it stops being
    # the winning zone, so t and d change over ~15 mm with no step (grading around the surface).
    s = U @ A.T
    w = smooth(1 - (s.max(-1, keepdims=True) - s) * rin[..., None] / (BLEND / 2))
    w /= w.sum(-1, keepdims=True)
    T = w @ np.array(ZONE_T)
    D = w @ np.array(ZONE_D)
    rout = rin + T / gin                         # liner outer surface (normal thickness T)
    rsh = rout + CLEAR / gin                     # shell inner surface
    h = hashlib.sha256(np.round(head, 3).astype('<f4').tobytes()).hexdigest()[:8].upper()
    # Outward unit normal of the inner surface, tabulated by direction. Pad seams are drawn along
    # these normals (see foot_point), so every seam is parallel to the columns beside it.
    nrm = normals(rin, U.reshape(-1, 3)).reshape(U.shape)
    return dict(head=head, rin=rin, gin=gin, T=T, D=D, rout=rout, rsh=rsh, gsh=cos_gamma(rsh), hash=h,
                nx=nrm[..., 0].copy(), ny=nrm[..., 1].copy(), nz=nrm[..., 2].copy())


def cover(Y, Z):
    """Distance (mm) above the Class B coverage plane; >= 0 is covered."""
    return (Z - COVER_Z0 - COVER_K * Y) / KK


def foot_point(TB, X, Y, Z, dn, c):
    """Foot of the surface normal through each point: the point of the inner surface that a
    column passing through (X, Y, Z) would stand on. dn = normal distance above the inner
    surface, c = table coordinates of the point. Two fixed-point passes are enough (sub-mm).
    Why: the first build cut the pads along RADIAL surfaces while the columns follow the
    NORMAL; on an ellipsoid the two differ by up to ~30 deg, which left unsupported skin flaps
    up to 16 mm long at the pad ends. Cutting along the normals removes them."""
    for _ in range(2):
        Xf, Yf, Zf = X - dn * look(TB['nx'], c), Y - dn * look(TB['ny'], c), Z - dn * look(TB['nz'], c)
        c = coords(Xf, Yf, Zf)[1]
    return Xf, Yf, Zf


def pad_margin(k, X, Y, Z, cov, skin):
    """Approximate lateral distance (mm) of points inside pad k's outline; negative = outside.
    (X, Y, Z) is the FOOT POINT of the point being tested (see foot_point) and cov its own
    height above the coverage plane. skin = 0 for the inner skin, 1 for the outer skin. The
    shiplap lives here: at each seam the lower-numbered pad's inner skin reaches LAP/2 past the
    zone boundary while its outer skin stops LAP/2 short, and the neighbour does the opposite,
    so the two skin seams are staggered by LAP and no straight path through the thickness
    exists at a seam."""
    rho = np.sqrt(X * X + Y * Y + Z * Z)
    m = cov + 0 * rho
    for j in range(5):
        if j == k or OPP.get(k) == j:
            continue
        g = A[k] - A[j]
        ds = (g[0] * X + g[1] * Y + g[2] * Z) / rho          # s_k - s_j
        gt = np.sqrt(np.maximum(g @ g - ds * ds, 1e-4))       # tangential gradient -> mm
        lap = LAP / 2 if (k < j) == (skin == 0) else -LAP / 2
        m = np.minimum(m, ds * rho / gt + lap - CLEAR / 2)
    return m


def marg(k, foot, P, skin):
    """Margin of points P whose columns stand on the inner surface at foot."""
    return pad_margin(k, foot[:, 0], foot[:, 1], foot[:, 2], cover(P[:, 1], P[:, 2]), skin)


# -----------------------------------------------------------------------------
# 2. LATTICE GENERATOR: nodes and struts of one pad.
# -----------------------------------------------------------------------------
def face_dirs(k, ta, tb):
    """Unit directions of cube-face k at grid parameters (tan a, tan b); |ta|,|tb| = 1 are the
    zone boundaries."""
    ek, ea, eb = FACE[k]
    return unit((ek + np.multiply.outer(ta, ea) + np.multiply.outer(tb, eb)) * SCL)


def mid_surface(TB, u):
    return (lookp(TB['rin'], u) + 0.5 * lookp(TB['T'], u) / lookp(TB['gin'], u))[:, None] * u


def equal_arc(TB, k, fixed, vary_a):
    """Grid-line positions at equal ARC LENGTH (= PITCH) along one reference line of the face,
    measured on the liner mid-surface. Why: equal angles would give unequal pitch on an
    ellipsoid; equal arc length keeps the pitch right along the reference lines."""
    t = np.tan(np.linspace(-np.pi / 4, np.pi / 4, 721))
    f = np.full_like(t, fixed)
    Pm = mid_surface(TB, face_dirs(k, t, f) if vary_a else face_dirs(k, f, t))
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(Pm, axis=0), axis=1))])
    n = max(int(round(s[-1] / PITCH)), 1)
    return np.interp((np.arange(n) + 0.5) * s[-1] / n, s, t)


def build_pad(TB, k):
    name = ZONES[k]
    # Reference lines: through the pad centre for the crown; for the side pads the horizontal
    # reference sits mid-height of the covered band (tan b = 0.45) so the mean pitch is right.
    ta = equal_arc(TB, k, 0.0 if k == 0 else 0.45, True)
    tb = equal_arc(TB, k, 0.0, False)
    na, nb = len(ta), len(tb)
    I, J = np.meshgrid(np.arange(na), np.arange(nb), indexing='ij')
    u = face_dirs(k, ta[I.ravel()], tb[J.ravel()])
    n = normals(TB['rin'], u)                       # columns follow the head normal
    d = lookp(TB['D'], u)
    foot = lookp(TB['rin'], u)[:, None] * u + n * SKIN / 2     # foot at mid inner skin
    # Column head: walk along the normal until mid outer skin, solved on the SAME distance
    # function the skins are drawn with, so every column is certain to end inside its skin.
    tau = lookp(TB['T'], u) - SKIN
    for _ in range(8):
        head = foot + tau[:, None] * n
        rho, c = coords(head[:, 0], head[:, 1], head[:, 2])
        tau += (look(TB['T'], c) - SKIN / 2) - (rho - look(TB['rin'], c)) * look(TB['gin'], c)
    head = foot + tau[:, None] * n
    # A square grid mapped onto a doubly curved pad cannot keep the pitch equal everywhere. The
    # crush stress goes as d^3 / (h p^2), so each column takes the zone diameter scaled by
    # (its own pitch / PITCH)^(2/3): the pitch varies over the pad, the stiffness per area does not.
    m3 = (0.5 * (foot + head)).reshape(na, nb, 3)
    p_loc = np.sqrt(np.linalg.norm(np.gradient(m3, axis=0), axis=2) * np.linalg.norm(np.gradient(m3, axis=1), axis=2)).ravel()
    d = d * np.clip(p_loc / PITCH, 0.7, 1.3) ** (2 / 3)
    # Brow channel (front pad): one grid row left empty; its neighbours go up one step.
    chan = np.zeros(na * nb, bool)
    if name == 'front':
        ic = na // 2 + CH_OFFSET
        chan = I.ravel() == ic
        d = d + CH_STEP * (np.abs(I.ravel() - ic) == 1)
    # A small or sharply curved head squeezes the grid. No column may take the powder gap to its
    # nearest neighbour below GAP_MIN, so where the grid is tight the column is thinned to fit. On the
    # stand-in head this never binds (the tightest gap is about 4.5 mm); on a 53 cm head it trims a few
    # columns by tenths of a millimetre.
    sp = np.full((na, nb), np.inf)
    sI, sJ = np.linalg.norm(np.diff(m3, axis=0), axis=2), np.linalg.norm(np.diff(m3, axis=1), axis=2)
    sp[:-1] = np.minimum(sp[:-1], sI); sp[1:] = np.minimum(sp[1:], sI)
    sp[:, :-1] = np.minimum(sp[:, :-1], sJ); sp[:, 1:] = np.minimum(sp[:, 1:], sJ)
    d = np.minimum(d, sp.ravel() - GAP_MIN - 0.05)
    d = np.maximum(d, D_MIN)                        # printable-diameter clamp
    if CELL == 'hollow':
        d = np.maximum(d, 2 * CELL_E + GAP_MIN)     # a tube's bore must still take the powder gap
    base = lookp(TB['rin'], u)[:, None] * u            # where each column's axis meets the inner surface
    inside = (marg(k, base, foot, 0) >= d / 2 + EDGE) & (marg(k, base, head, 1) >= d / 2 + EDGE)
    valid = (inside & ~chan).reshape(na, nb)
    # Nodes: N_TIERS+1 per column. nid[i, j, level] = node number or -1.
    vi = np.flatnonzero(valid.ravel())
    nid = -np.ones((na, nb, N_TIERS + 1), int)
    nid.reshape(-1, N_TIERS + 1)[vi] = np.arange(len(vi) * (N_TIERS + 1)).reshape(-1, N_TIERS + 1)
    lev = np.arange(N_TIERS + 1) / N_TIERS
    nodes = (foot[vi, None, :] + lev[None, :, None] * (head - foot)[vi, None, :]).reshape(-1, 3)
    # Struts (i, j, d, kind): kind 0 = column tier, 1 = tie. Ties join 4-neighbours only, on the
    # tie planes only: a square grid with no diagonals is a mechanism in shear, which is the point.
    si, sj, sd, sk = [], [], [], []
    for l in range(N_TIERS):
        si.append(nid[..., l][valid]); sj.append(nid[..., l + 1][valid])
        sd.append(d[vi]); sk.append(np.zeros(len(vi), int))
    for l in range(1, N_TIERS):
        for di, dj in ((1, 0), (0, 1)):
            a = nid[:na - di, :nb - dj, l]; b = nid[di:, dj:, l]
            ok = (a >= 0) & (b >= 0)
            si.append(a[ok]); sj.append(b[ok])
            sd.append(np.full(ok.sum(), D_TIE)); sk.append(np.ones(ok.sum(), int))
    if CELL == 'braced':                            # kind 3: an X of diagonals in every tier, both grid directions
        for l in range(N_TIERS):
            for di, dj in ((1, 0), (0, 1)):
                for la, lb in ((l, l + 1), (l + 1, l)):
                    a = nid[:na - di, :nb - dj, la]; b = nid[di:, dj:, lb]
                    ok = (a >= 0) & (b >= 0)
                    si.append(a[ok]); sj.append(b[ok])
                    sd.append(np.full(ok.sum(), CELL_E)); sk.append(np.full(ok.sum(), 3, int))
    si, sj, sd, sk = map(np.concatenate, (si, sj, sd, sk))
    L = np.linalg.norm(nodes[si] - nodes[sj], axis=1)
    # Skin holes: one per grid cell, between four column feet, sized for HOLE_OPEN of the cell
    # area but never leaving less than WEB_MIN of skin between neighbours.
    cell = valid[:-1, :-1] & valid[1:, :-1] & valid[:-1, 1:] & valid[1:, 1:]
    ci, cj = np.nonzero(cell)
    holes, open_frac, cell_area = [], [], [0.0, 0.0]
    axis = unit(head - foot)
    f3, h3, a3 = (x.reshape(na, nb, 3) for x in (foot, head, axis))
    for s_, P in enumerate((f3, h3)):
        q = [P[ci, cj], P[ci + 1, cj], P[ci + 1, cj + 1], P[ci, cj + 1]]
        e = np.stack([np.linalg.norm(q[m] - q[(m + 1) % 4], axis=1) for m in range(4)], 1)
        area = 0.5 * np.linalg.norm(np.cross(q[2] - q[0], q[3] - q[1]), axis=1)
        r = np.minimum(np.sqrt(HOLE_OPEN * area / np.pi), (e.min(1) - WEB_MIN) / 2)
        ok = r >= HOLE_MIN_D / 2
        cen = sum(q) / 4
        ax = unit(a3[ci, cj] + a3[ci + 1, cj] + a3[ci + 1, cj + 1] + a3[ci, cj + 1])
        holes.append(np.column_stack([cen - 1.2 * ax, cen + 1.2 * ax, r])[ok])
        open_frac.append((np.pi * r[ok] ** 2).sum() / area.sum())
        cell_area[s_] = float(area.sum())
    holes = np.concatenate(holes)
    # Clip bosses: three per pad, each on top of a column head (load goes into a column), kept
    # 6 mm from the pad edge so its shell window is not at a seam.
    ii, jj = np.nonzero(valid)
    safe = marg(k, base.reshape(na, nb, 3)[ii, jj], h3[ii, jj], 1) >= 6.0
    bosses = []
    for fa, fb in BOSS_FRAC:
        it = ii.min() + fa * (ii.max() - ii.min()); jt = jj.min() + fb * (jj.max() - jj.min())
        cost = (ii - it) ** 2 + (jj - jt) ** 2 + 1e6 * ~safe
        m = np.argmin(cost)
        axb = a3[ii[m], jj[m]]
        tdir = unit(FACE[k][2] - (FACE[k][2] @ axb) * axb)      # lip direction in the tangent plane
        bosses.append((h3[ii[m], jj[m]], axb, tdir))
    # Brow vent position: the lowest channel node that is clear of the rim.
    vent = None
    if name == 'front':
        cm = np.flatnonzero(chan & inside & (cover(head[:, 1], head[:, 2]) > 10))
        m = cm[np.argmin(cover(head[cm, 1], head[cm, 2]))]
        vent = unit(head[m])
    # ---- build-rule asserts: refuse to continue on failure ----
    tie_len = L[sk == 1]
    assert sd.min() >= D_MIN - 1e-9, 'strut below minimum printable diameter'
    dn = np.repeat(d[vi], N_TIERS + 1)                # column diameter at every node
    gap = (L - 0.5 * (dn[si] + dn[sj]))[sk == 1]      # clear gap between the two columns each tie joins
    assert gap.min() >= GAP_MIN, 'powder gap between columns below %.1f mm (%.2f)' % (GAP_MIN, gap.min())
    assert (L >= sd).all(), 'a strut is shorter than its diameter'
    win = None
    if CELL == 'braced':                              # powder opening between the diagonals, bay by bay
        dg = np.flatnonzero(sk == 3)
        ca, cb_ = si[dg] // (N_TIERS + 1), sj[dg] // (N_TIERS + 1)
        lv = np.minimum(si[dg] % (N_TIERS + 1), sj[dg] % (N_TIERS + 1))
        na_, nb_ = ca * (N_TIERS + 1) + lv, cb_ * (N_TIERS + 1) + lv
        win = brace_window(np.maximum(dn[na_], dn[nb_]), CELL_E, np.linalg.norm(nodes[na_] - nodes[nb_], axis=1),
                           np.linalg.norm(nodes[na_ + 1] - nodes[na_], axis=1), max(SKIN, D_TIE) / 2)
        assert win.min() >= GAP_MIN, 'powder opening between diagonals below %.1f mm (%.2f)' % (GAP_MIN, win.min())
    nn = len(nodes)                                   # one graph component once feet share the skin
    feet = nid[..., 0][valid]
    g = coo_matrix((np.ones(len(si) + len(feet) - 1), (np.r_[si, feet[:-1]], np.r_[sj, feet[1:]])), (nn, nn))
    assert connected_components(g, directed=False)[0] == 1, 'lattice not connected through the skins'
    # Pitch actually achieved on the mid-surface (reported in summary.json, not hidden).
    mid = 0.5 * (f3 + h3)
    pa = np.linalg.norm(mid[1:] - mid[:-1], axis=2)[valid[1:] & valid[:-1]]
    pb = np.linalg.norm(mid[:, 1:] - mid[:, :-1], axis=2)[valid[:, 1:] & valid[:, :-1]]
    pit = np.r_[pa, pb]
    pts = np.concatenate([foot[vi], head[vi]])
    return dict(k=k, name=name, nodes=nodes, si=si, sj=sj, sd=sd, sk=sk, L=L, holes=holes, bosses=bosses,
                nid=nid, valid=valid, d_grid=d.reshape(na, nb),
                vent=vent, axis=axis[vi], face=FACE[k], lo=pts.min(0), hi=pts.max(0),
                n_col=len(vi), n_strut=len(si), open=open_frac, cell_area=cell_area, cell=(CELL, CELL_E),
                window=None if win is None else float(win.min()),
                pitch=(float(pit.mean()), float(pit.min()), float(pit.max())),
                d_col=(float(d[vi].min()), float(d[vi].max())),
                t=(float(tau[vi].min() + SKIN), float(tau[vi].max() + SKIN)),
                vol_struts=float((np.pi * sd ** 2 / 4 * L).sum()))


# -----------------------------------------------------------------------------
# 3. SDF PRIMITIVES, stamped into a local box of the grid.
# Why local boxes: a strut only matters within a few voxels of itself, so 30,000 primitives cost
# seconds instead of hours, and memory stays at one float32 grid per part.
# -----------------------------------------------------------------------------
def box(F, org, h, lo, hi):
    i0 = np.maximum(np.floor((lo - org) / h).astype(int) - 1, 0)
    i1 = np.minimum(np.ceil((hi - org) / h).astype(int) + 2, F.shape)
    if (i1 <= i0).any():
        return None
    ax = [(org[a] + h * np.arange(i0[a], i1[a])) for a in range(3)]
    return (tuple(slice(i0[a], i1[a]) for a in range(3)),
            ax[0][:, None, None], ax[1][None, :, None], ax[2][None, None, :])


def seg_dist(X, Y, Z, a, b):
    """Distance from points to the segment a-b."""
    px, py, pz = X - a[0], Y - a[1], Z - a[2]
    ba = b - a
    t = np.clip((px * ba[0] + py * ba[1] + pz * ba[2]) / (ba @ ba + 1e-12), 0, 1)
    return np.sqrt((px - t * ba[0]) ** 2 + (py - t * ba[1]) ** 2 + (pz - t * ba[2]) ** 2)


def stamp_capsule(F, org, h, a, b, r, carve=False):
    """Union (min) or subtraction (max with -d) of a capsule = a strut with rounded ends."""
    bx = box(F, org, h, np.minimum(a, b) - r - h, np.maximum(a, b) + r + h)
    if bx is None:
        return
    sl, X, Y, Z = bx
    d = (seg_dist(X, Y, Z, a, b) - r).astype(np.float32)
    S = F[sl]
    np.maximum(S, -d, out=S) if carve else np.minimum(S, d, out=S)


def stamp_column(F, org, h, TB, a, b, r):
    """A column segment: a capsule, cut off flush with the liner's inner and outer surfaces. A
    plain capsule's rounded end sticks r past the node at mid-skin: harmless for a 1 mm strut,
    but a 3.5 mm column would poke 1.4 mm out of the skin, into the shell and towards the head."""
    bx = box(F, org, h, np.minimum(a, b) - r - h, np.maximum(a, b) + r + h)
    if bx is None:
        return
    sl, X, Y, Z = bx
    rho, c = coords(X, Y, Z)
    dn = (rho - look(TB['rin'], c)) * look(TB['gin'], c)
    d = np.maximum(seg_dist(X, Y, Z, a, b) - r, np.maximum(-dn, dn - look(TB['T'], c))).astype(np.float32)
    S = F[sl]
    np.minimum(S, d, out=S)


def stamp_prism(F, org, h, c, n, t, L, W, depth=5.0):
    """Subtract a stadium-shaped slot (length L, width W, long axis t) cut along normal n.
    A prism, not a capsule, so the slot keeps its full width through the wall thickness."""
    b = np.cross(n, t)
    R = L / 2 + depth
    bx = box(F, org, h, c - R, c + R)
    if bx is None:
        return
    sl, X, Y, Z = bx
    px, py, pz = X - c[0], Y - c[1], Z - c[2]
    al = px * t[0] + py * t[1] + pz * t[2]
    ac = px * b[0] + py * b[1] + pz * b[2]
    dp = px * n[0] + py * n[1] + pz * n[2]
    q = np.clip(al, -(L - W) / 2, (L - W) / 2)
    d = np.maximum(np.sqrt((al - q) ** 2 + ac ** 2) - W / 2, np.abs(dp) - depth).astype(np.float32)
    S = F[sl]
    np.maximum(S, -d, out=S)


def slabs(n, ny, nz):
    ch = max(1, int(3e6 / (ny * nz)))                 # ~3M voxels per chunk keeps memory low
    return [(i, min(i + ch, n)) for i in range(0, n, ch)]


# -----------------------------------------------------------------------------
# 4. ID PLATE: text + Data-Matrix-style relief generated from the same record as the geometry.
# -----------------------------------------------------------------------------
FONT = {  # 5x7 bitmap font, one integer per row (bit 4 = left pixel); only the glyphs needed
    '0': (14, 17, 19, 21, 25, 17, 14), '1': (4, 12, 4, 4, 4, 4, 14), '2': (14, 17, 1, 2, 4, 8, 31),
    '3': (31, 2, 4, 2, 1, 17, 14), '4': (2, 6, 10, 18, 31, 2, 2), '5': (31, 16, 30, 1, 1, 17, 14),
    '6': (6, 8, 16, 30, 17, 17, 14), '7': (31, 1, 2, 4, 8, 8, 8), '8': (14, 17, 17, 14, 17, 17, 14),
    '9': (14, 17, 17, 15, 1, 2, 12), 'A': (14, 17, 17, 31, 17, 17, 17), 'B': (30, 17, 17, 30, 17, 17, 30),
    'C': (14, 17, 16, 16, 16, 17, 14), 'D': (30, 17, 17, 17, 17, 17, 30), 'E': (31, 16, 16, 30, 16, 16, 31),
    'F': (31, 16, 16, 30, 16, 16, 16), 'S': (15, 16, 16, 14, 1, 1, 30), 'V': (17, 17, 17, 17, 17, 10, 4),
    '/': (1, 1, 2, 4, 8, 16, 16), '-': (0, 0, 0, 31, 0, 0, 0), ' ': (0,) * 7}


def datamatrix12(digits):
    """12 x 12 ECC 200 Data Matrix (ISO/IEC 16022) of a 10-digit string, as a boolean array
    (True = raised module; row 0 = top). 10 digits pack into the symbol's 5 data codewords
    (digit pairs -> 130 + value); 7 Reed-Solomon codewords over GF(256) follow, so a standard
    reader can decode the plate and correct up to 3 damaged codewords."""
    assert len(digits) == 10 and digits.isdigit()
    data = [130 + int(digits[i:i + 2]) for i in range(0, 10, 2)]
    alog, log = [0] * 255, [0] * 256                      # GF(256), primitive polynomial 0x12D
    v = 1
    for i in range(255):
        alog[i], log[v] = v, i
        v <<= 1
        if v & 256:
            v ^= 0x12D
    mul = lambda a, b: alog[(log[a] + log[b]) % 255] if a and b else 0
    nc = 7
    g = [0] * (nc + 1)                                    # generator polynomial, roots alpha^1..alpha^7
    g[0] = 1
    for i in range(1, nc + 1):
        g[i] = g[i - 1]
        for j in range(i - 1, 0, -1):
            g[j] = g[j - 1] ^ mul(g[j], alog[i])
        g[0] = mul(g[0], alog[i])
    ecc = [0] * (nc + 1)
    for d in data:                                        # polynomial division
        m = ecc[nc - 1] ^ d
        for k in range(nc - 1, 0, -1):
            ecc[k] = ecc[k - 1] ^ mul(m, g[k])
        ecc[0] = mul(m, g[0])
    cw = data + ecc[nc - 1::-1]
    nr = ncol = 10                                        # the standard's module placement ("utah" shapes)
    arr = [[None] * ncol for _ in range(nr)]

    def module(r, c, ch, bit):
        if r < 0:
            r += nr
            c += 4 - ((nr + 4) % 8)
        if c < 0:
            c += ncol
            r += 4 - ((ncol + 4) % 8)
        arr[r][c] = bool(cw[ch - 1] >> (8 - bit) & 1)

    def utah(r, c, ch):
        for dr, dc, bit in ((-2, -2, 1), (-2, -1, 2), (-1, -2, 3), (-1, -1, 4), (-1, 0, 5), (0, -2, 6), (0, -1, 7), (0, 0, 8)):
            module(r + dr, c + dc, ch, bit)

    def corner(ch, cells):
        for bit, (r, c) in enumerate(cells, 1):
            module(r, c, ch, bit)

    ch, r, c = 1, 4, 0
    while True:
        if r == nr and c == 0:
            corner(ch, [(nr - 1, 0), (nr - 1, 1), (nr - 1, 2), (0, ncol - 2), (0, ncol - 1), (1, ncol - 1), (2, ncol - 1), (3, ncol - 1)])
            ch += 1
        if r == nr - 2 and c == 0 and ncol % 4:
            corner(ch, [(nr - 3, 0), (nr - 2, 0), (nr - 1, 0), (0, ncol - 4), (0, ncol - 3), (0, ncol - 2), (0, ncol - 1), (1, ncol - 1)])
            ch += 1
        if r == nr - 2 and c == 0 and ncol % 8 == 4:
            corner(ch, [(nr - 3, 0), (nr - 2, 0), (nr - 1, 0), (0, ncol - 2), (0, ncol - 1), (1, ncol - 1), (2, ncol - 1), (3, ncol - 1)])
            ch += 1
        if r == nr + 4 and c == 2 and not ncol % 8:
            corner(ch, [(nr - 1, 0), (nr - 1, ncol - 1), (0, ncol - 3), (0, ncol - 2), (0, ncol - 1), (1, ncol - 3), (1, ncol - 2), (1, ncol - 1)])
            ch += 1
        while True:                                       # sweep up and to the right
            if r < nr and c >= 0 and arr[r][c] is None:
                utah(r, c, ch)
                ch += 1
            r -= 2
            c += 2
            if not (r >= 0 and c < ncol):
                break
        r += 1
        c += 3
        while True:                                       # sweep down and to the left
            if r >= 0 and c < ncol and arr[r][c] is None:
                utah(r, c, ch)
                ch += 1
            r += 2
            c -= 2
            if not (r < nr and c >= 0):
                break
        r += 3
        c += 1
        if not (r < nr or c < ncol):
            break
    if arr[nr - 1][ncol - 1] is None:
        arr[nr - 1][ncol - 1] = arr[nr - 2][ncol - 2] = True
    dm = np.zeros((12, 12), bool)
    dm[:, 0] = True
    dm[11, :] = True                                      # solid finder "L"
    dm[0, ::2] = True
    dm[1::2, 11] = True                                   # alternating clock track
    dm[1:11, 1:11] = np.array(arr, bool)
    return dm


def plate_image(rec, res=0.1):
    """2-D signed distance (mm) of the raised features on the plate; rows run bottom to top.
    The matrix is a real ECC 200 Data Matrix of the scan hash written as 10 decimal digits
    (checked with a standard decoder, zxing): scanning the helmet gives back the head-scan ID."""
    M = np.zeros((int(round(PLATE_H / res)), int(round(PLATE_W / res))), bool)
    px = lambda v: int(round(v / res))
    dm = datamatrix12('%010d' % int(rec['hash'], 16))  # row 0 = top
    y0 = (PLATE_H - 12 * DM_MODULE) / 2
    for r in range(12):
        for c in range(12):
            if dm[r, c]:
                M[px(y0 + (11 - r) * DM_MODULE):px(y0 + (12 - r) * DM_MODULE),
                  px(2 + c * DM_MODULE):px(2 + (c + 1) * DM_MODULE)] = True
    lines = [rec['rider'] + ' ' + rec['version'], rec['hash'], rec['batch'], rec['date']]
    for li, text in enumerate(lines):
        top = PLATE_H - 1.4 - li * (7 * TEXT_PX + 1.2)
        for ch_i, ch in enumerate(text):
            for gr, row in enumerate(FONT[ch]):
                for gc in range(5):
                    if row >> (4 - gc) & 1:
                        x = 17 + (ch_i * 6 + gc) * TEXT_PX
                        yt = top - gr * TEXT_PX
                        M[px(yt - TEXT_PX):px(yt), px(x):px(x + TEXT_PX)] = True
    return (ndimage.distance_transform_edt(~M) - ndimage.distance_transform_edt(M)) * res, res


def stamp_plate(F, org, h, TB, rec):
    """Raised plate on the head side of the rear pad's inner skin, with embossed features."""
    u0 = face_dirs(2, np.array([0.0]), np.array([0.41]))[0]       # rear centre, mid-height
    r0 = float(lookp(TB['rin'], u0[None])[0])
    e1 = -EX                                # text runs left to right as read from inside the helmet
    e2 = unit(EZ - (EZ @ u0) * u0)
    half = np.hypot(PLATE_W, PLATE_H) / 2 + 3
    sl, X, Y, Z = box(F, org, h, r0 * u0 - half, r0 * u0 + half)
    rho, c = coords(X, Y, Z)
    dn = (rho - look(TB['rin'], c)) * look(TB['gin'], c)
    w = X * u0[0] + Y * u0[1] + Z * u0[2]
    a = r0 * (X * e1[0] + Y * e1[1] + Z * e1[2]) / w               # gnomonic plate coordinates, mm
    b = r0 * (X * e2[0] + Y * e2[1] + Z * e2[2]) / w
    plate = np.maximum(np.maximum(np.abs(a) - PLATE_W / 2, np.abs(b) - PLATE_H / 2),
                       np.maximum(dn - SKIN, -dn - PLATE_RAISE))
    sd, res = plate_image(rec)
    f2 = ndimage.map_coordinates(sd, [((b + PLATE_H / 2) / res).ravel(), ((a + PLATE_W / 2) / res).ravel()],
                                 order=1, mode='nearest').reshape(a.shape)
    feat = np.maximum(f2, np.maximum(dn + PLATE_RAISE - 0.1, -dn - PLATE_RAISE - EMBOSS))
    S = F[sl]
    np.minimum(S, np.minimum(plate, feat).astype(np.float32), out=S)


# -----------------------------------------------------------------------------
# 5. PAD AND SHELL FIELDS
# -----------------------------------------------------------------------------
def boss_geometry(b):
    """Post and hook lip of one clip boss, and the shell window that takes it.
    Assembly: lip goes through the stadium window, the pad slides BOSS_LIP along tdir, the lip
    then overhangs the shell's outer face and holds the outer skin to the shell."""
    p, ax, td = b
    zl = SKIN / 2 + CLEAR + SHELL_T + 0.3 + BOSS_LIP_R       # lip centre height above mid outer skin
    q = p + ax * zl
    win_c = p + ax * (SKIN / 2 + CLEAR + SHELL_T / 2) - td * BOSS_LIP / 2
    return q, q + td * (BOSS_R + BOSS_LIP - BOSS_LIP_R), win_c


def pad_field(TB, pad, h, rec):
    k = pad['k']
    # Room for the shiplap, bosses and a clear border (the assert in mesh_part guards it).
    org = pad['lo'] - 10.0
    n = np.ceil((pad['hi'] + 10.0 - org) / h).astype(int) + 1
    F = np.empty(n, np.float32)
    xs, ys, zs = (org[a] + h * np.arange(n[a]) for a in range(3))
    Y, Z = ys[None, :, None], zs[None, None, :]
    env = 0
    for i0, i1 in slabs(n[0], n[1], n[2]):
        X = xs[i0:i1, None, None]
        rho, c = coords(X, Y, Z)
        dn = (rho - look(TB['rin'], c)) * look(TB['gin'], c)        # normal distance from inner surface
        T = look(TB['T'], c)
        Xf, Yf, Zf = foot_point(TB, X, Y, Z, dn, c)
        cv = cover(Y, Z)
        mi, mo = pad_margin(k, Xf, Yf, Zf, cv, 0), pad_margin(k, Xf, Yf, Zf, cv, 1)
        F[i0:i1] = np.minimum(np.maximum(np.abs(dn - SKIN / 2) - SKIN / 2, -mi),
                              np.maximum(np.abs(dn - (T - SKIN / 2)) - SKIN / 2, -mo))
        env += np.count_nonzero((dn >= 0) & (dn <= T) & (mi + mo >= 0))
    for hrow in pad['holes']:                      # perforate the skins first ...
        stamp_capsule(F, org, h, hrow[0:3], hrow[3:6], hrow[6], carve=True)
    P = pad['nodes']                               # ... then add the struts, so feet stay solid
    for i, j, d, kind, ax in zip(pad['si'], pad['sj'], pad['sd'], pad['sk'], pad['axis'][pad['si'] // (N_TIERS + 1)]):
        if kind == 0:                              # column tier: two capsules through a bowed mid-point
            tdir = unit(np.cross(ax, pad['face'][1]))
            sign = 1 if (i % (N_TIERS + 1)) % 2 == 0 else -1     # alternate = first buckling mode shape
            m = 0.5 * (P[i] + P[j]) + sign * BOW * d * tdir
            stamp_column(F, org, h, TB, P[i], m, d / 2)
            stamp_column(F, org, h, TB, m, P[j], d / 2)
        else:
            stamp_capsule(F, org, h, P[i], P[j], d / 2)
    if pad['cell'][0] == 'hollow':                 # tube bores, run out through both skins so no tube holds powder
        for i, j, d, kind, ax in zip(pad['si'], pad['sj'], pad['sd'], pad['sk'], pad['axis'][pad['si'] // (N_TIERS + 1)]):
            if kind == 0:
                tdir = unit(np.cross(ax, pad['face'][1]))
                sign = 1 if (i % (N_TIERS + 1)) % 2 == 0 else -1
                m = 0.5 * (P[i] + P[j]) + sign * BOW * d * tdir
                a = P[i] - SKIN * ax if i % (N_TIERS + 1) == 0 else P[i]
                b = P[j] + SKIN * ax if j % (N_TIERS + 1) == N_TIERS else P[j]
                stamp_capsule(F, org, h, a, m, bore(d, pad['cell']) / 2, carve=True)
                stamp_capsule(F, org, h, m, b, bore(d, pad['cell']) / 2, carve=True)
    for b in pad['bosses']:
        q, qe, _ = boss_geometry(b)
        stamp_capsule(F, org, h, b[0], q, BOSS_R)
        stamp_capsule(F, org, h, q, qe, BOSS_LIP_R)
    if pad['name'] == 'rear':
        stamp_plate(F, org, h, TB, rec)
    return F, org, env * h ** 3


def rim_dir(TB, az, c_target):
    """Direction at azimuth az (deg) whose shell point sits c_target mm above the shell's lower
    edge (bisection on elevation)."""
    a = np.radians(az)
    lo, hi = np.radians(-20.0), np.radians(80.0)
    for _ in range(40):
        e = 0.5 * (lo + hi)
        u = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
        x = lookp(TB['rsh'], u[None])[0] * u
        if cover(x[1], x[2]) + SKIRT < c_target:
            lo = e
        else:
            hi = e
    return u


def shell_pt(TB, u, dn):
    return (lookp(TB['rsh'], u[None])[0] + dn / lookp(TB['gsh'], u[None])[0]) * u


def shell_features(TB, pads):
    """Positions of every shell feature, computed once and used for both cutting and measuring."""
    cuts, anchors = [], []
    def slot(name, u, tref, L, W, dn):
        n = normals(TB['rsh'], u[None])[0]
        t = unit(tref - (tref @ n) * n)
        cuts.append(dict(name=name, c=shell_pt(TB, u, dn), n=n, t=t, L=L, W=W))
        return cuts[-1]
    for m, az in enumerate(STRAP_AZ):                       # strap slots, horizontal, in the skirt
        u = rim_dir(TB, az, SKIRT / 2)
        anchors.append(slot('strap%d' % (m + 1), u, np.cross(EZ, u), SLOT_W, SLOT_H, SLOT_BOSS_T / 2))
    slot('vent_brow', pads[1]['vent'], EX, VENT_L['brow'], VENT_W, SHELL_T / 2)
    for sx in (-1, 1):                                      # two crown inlets, fore-aft
        slot('vent_crown%s' % ('L' if sx < 0 else 'R'), unit(np.array([sx * CROWN_VENT_X, 10.0, 118.0])),
             EY, VENT_L['crown'], VENT_W, SHELL_T / 2)
    e = np.radians(REAR_VENT_EL)
    slot('vent_rear', np.array([0, -np.cos(e), np.sin(e)]), EX, VENT_L['rear'], VENT_W, SHELL_T / 2)
    for pad in pads:                                        # windows for the clip bosses
        for m, b in enumerate(pad['bosses']):
            cuts.append(dict(name='win_%s%d' % (pad['name'], m + 1), c=boss_geometry(b)[2], n=b[1], t=b[2],
                             L=2 * (BOSS_R + CLEAR) + BOSS_LIP, W=2 * (BOSS_R + CLEAR)))
    # Goggle-strap retainer: a bar standing RET_GAP off the shell, on one post, free end nearly
    # closed by a nub. Printed with the shell: no separate clip (part consolidation).
    u0 = rim_dir(TB, -90.0, SKIRT + RET_H)
    rh = np.hypot(*shell_pt(TB, u0, 0)[:2])
    half = np.degrees((RET_OPEN / 2 + RET_R) / rh)
    us = [rim_dir(TB, -90.0 + a, SKIRT + RET_H) for a in np.linspace(-half, half, 7)]
    bar = [shell_pt(TB, u, SHELL_T + RET_GAP + RET_R) for u in us]
    caps = [(bar[m], bar[m + 1]) for m in range(6)]
    caps.append((shell_pt(TB, us[0], 0.5), bar[0]))                       # the post
    caps.append((bar[-1], shell_pt(TB, us[-1], SHELL_T + RET_ENTRY + RET_R)))   # the nub
    return cuts, anchors, caps


def shell_field(TB, feats, h):
    cuts, anchors, caps = feats
    U = table_dirs()
    ok = cover(U[..., 1] * TB['rsh'], U[..., 2] * TB['rsh']) + SKIRT >= -1
    Pt = (U * (TB['rsh'] + RIM_BEAD + 1)[..., None])[ok]
    org = Pt.min(0) - np.array([4, 4 + RET_GAP + 2 * RET_R + 2, 4])        # retainer sticks out at -y
    n = np.ceil((Pt.max(0) + 4 - org) / h).astype(int) + 1
    F = np.empty(n, np.float32)
    xs, ys, zs = (org[a] + h * np.arange(n[a]) for a in range(3))
    Y, Z = ys[None, :, None], zs[None, None, :]
    def wall(X, Y, Z):
        rho, c = coords(X, Y, Z)
        return (rho - look(TB['rsh'], c)) * look(TB['gsh'], c), cover(Y, Z) + SKIRT
    for i0, i1 in slabs(n[0], n[1], n[2]):
        dn, cv = wall(xs[i0:i1, None, None], Y, Z)
        tout = SHELL_T + (RIM_BEAD - SHELL_T) * smooth(1 - cv / RIM_H)     # bead: thicker at the rim
        F[i0:i1] = np.maximum(np.maximum(dn - tout, -dn), -cv)
    for s in anchors:                                       # local 3 mm bosses round the strap slots
        if 'layout' in s:                                   # the topology-optimised layout (section 14c): its
            fr, lay = s['frame'], s['layout']               # in-plane signed distance, read at (s, w) of each voxel
            DS, DW = TO_DESIGN
            corners = np.array([fr['c'] + a * fr['t'] + b * fr['v'] + k * fr['n']
                                for a in (-DS - 2, DS + 2) for b in (lay['w0'], DW + 2) for k in (-6.0, 8.0)])
            sl, X, Y_, Z_ = box(F, org, h, corners.min(0), corners.max(0))
            px, py, pz = X - fr['c'][0], Y_ - fr['c'][1], Z_ - fr['c'][2]
            sl_ = px * fr['t'][0] + py * fr['t'][1] + pz * fr['t'][2]
            wl_ = px * fr['v'][0] + py * fr['v'][1] + pz * fr['v'][2]
            d2 = layout_at(lay, *np.broadcast_arrays(sl_, wl_))
        else:
            a, b = s['c'] - s['t'] * SLOT_W / 2, s['c'] + s['t'] * SLOT_W / 2
            sl, X, Y_, Z_ = box(F, org, h, np.minimum(a, b) - SLOT_BOSS_R - 1, np.maximum(a, b) + SLOT_BOSS_R + 1)
            d2 = seg_dist(X, Y_, Z_, a, b) - SLOT_BOSS_R
        dn, cv = wall(X, Y_, Z_)
        d = np.maximum(np.maximum(d2, dn - SLOT_BOSS_T), np.maximum(-dn, -cv))
        S = F[sl]
        np.minimum(S, d.astype(np.float32), out=S)
    for a, b in caps:                                       # goggle-strap retainer bars; their rounded ends are cut
        bx = box(F, org, h, np.minimum(a, b) - RET_R - h, np.maximum(a, b) + RET_R + h)     # off at the shell's inner
        if bx is not None:                                                                  # surface so they cannot
            sl, X, Y_, Z_ = bx                                                              # dig into the rear pad
            d = np.maximum(seg_dist(X, Y_, Z_, a, b) - RET_R, -wall(X, Y_, Z_)[0])
            S = F[sl]
            np.minimum(S, d.astype(np.float32), out=S)
    for s in cuts:                                          # all through-cuts last
        stamp_prism(F, org, h, s['c'], s['n'], s['t'], s['L'], s['W'])
    return F, org


# -----------------------------------------------------------------------------
# 6. MARCHING CUBES, written here (numpy only).
# The 256-case table is GENERATED, not typed in: on every cube face the surface crossings are
# joined by one fixed rule, so two neighbouring cubes always agree on their shared face. That
# agreement is what makes the mesh watertight (the classic hand-typed table has ambiguous cases
# that leave holes). Rule on a face with four crossings: inside corners stay CONNECTED, so thin
# struts are never split.
# -----------------------------------------------------------------------------
def build_mc_table():
    eid, e_org, e_ax = {}, [], []
    for ax in range(3):                                # 12 cube edges: origin corner + axis
        o1, o2 = [a for a in range(3) if a != ax]
        for b2 in (0, 1):
            for b1 in (0, 1):
                c0 = [0, 0, 0]; c0[o1] = b1; c0[o2] = b2
                c1 = list(c0); c1[ax] = 1
                eid[(tuple(c0), tuple(c1))] = len(e_org)
                e_org.append(c0); e_ax.append(ax)
    faces = []
    for ax in range(3):                                # 6 faces, corners in cyclic order
        o1, o2 = [a for a in range(3) if a != ax]
        for side in (0, 1):
            cyc = []
            for b1, b2 in ((0, 0), (1, 0), (1, 1), (0, 1)):
                c = [0, 0, 0]; c[ax] = side; c[o1] = b1; c[o2] = b2
                cyc.append(tuple(c))
            faces.append(cyc)
    e_org = np.array(e_org); e_ax = np.array(e_ax)
    e_mid = e_org + 0.5 * np.eye(3)[e_ax]
    tris = []
    for case in range(256):
        ins = lambda c: case >> (c[0] + 2 * c[1] + 4 * c[2]) & 1
        adj = defaultdict(list)
        ends = {}                                      # edge -> (inside corner, outside corner)
        for cyc in faces:
            b = [ins(c) for c in cyc]
            E = lambda m: eid[(min(cyc[m], cyc[(m + 1) % 4]), max(cyc[m], cyc[(m + 1) % 4]))]
            cr = [m for m in range(4) if b[m] != b[(m + 1) % 4]]
            for m in cr:
                ca, cb = cyc[m], cyc[(m + 1) % 4]
                ends[E(m)] = (ca, cb) if b[m] else (cb, ca)
            if len(cr) == 2:
                pairs = [(E(cr[0]), E(cr[1]))]
            elif len(cr) == 4:                         # cut off each OUTSIDE corner
                pairs = [(E((m - 1) % 4), E(m)) for m in range(4) if not b[m]]
            else:
                pairs = []
            for p, q in pairs:
                adj[p].append(q); adj[q].append(p)
        out, seen = [], set()
        for s in sorted(adj):                          # trace each closed loop of crossings
            if s in seen:
                continue
            loop, prev, cur = [s], None, s
            while True:
                nxt = adj[cur][0] if adj[cur][0] != prev else adj[cur][1]
                if nxt == s:
                    break
                loop.append(nxt); prev, cur = cur, nxt
            seen.update(loop)
            P = e_mid[loop]                            # orient: normal points from inside to outside
            cen = P.mean(0)
            nrm = sum(np.cross(P[m] - cen, P[(m + 1) % len(P)] - cen) for m in range(len(P)))
            io = sum(np.subtract(ends[e][1], ends[e][0]) for e in loop)
            if nrm @ io < 0:
                loop = loop[::-1]
            out += [(loop[0], loop[m], loop[m + 1]) for m in range(1, len(loop) - 1)]   # fan
        tris.append(out)
    nt = np.array([len(t) for t in tris])
    TRI = np.zeros((256, nt.max(), 3), np.int64)
    for c, t in enumerate(tris):
        if t:
            TRI[c, :len(t)] = t
    return nt, TRI, e_org, e_ax


MC_NT, MC_TRI, MC_EO, MC_EAX = build_mc_table()


def clean_field(F, h):
    """Guarantee ONE solid and NO sealed voids before meshing: stray solid fragments are deleted
    and closed cavities (which would trap powder) are filled. Returns how many of each."""
    solid = F < ISO
    lab, ns = ndimage.label(solid, structure=ndimage.generate_binary_structure(3, 2))
    if ns > 1:
        size = np.bincount(lab.ravel())
        size[0] = 0
        F[(lab > 0) & (lab != size.argmax())] = h
    lab, nv = ndimage.label(F >= ISO)
    if nv > 1:
        size = np.bincount(lab.ravel())
        size[0] = 0
        F[(lab > 0) & (lab != size.argmax())] = -h
    return ns - 1, nv - 1


def marching_cubes(F, h, org):
    """Returns vertices (n,3) float64 and faces (m,3) int. Vertices are welded by GRID-EDGE
    INDEX (an integer key), never by comparing floats, so shared vertices are exactly shared."""
    NX, NY, NZ = F.shape
    keys = []
    for i0, i1 in slabs(NX - 1, NY, NZ):
        S = F[i0:i1 + 1] < ISO
        m = i1 - i0
        idx = np.zeros((m, NY - 1, NZ - 1), np.uint8)
        for c in range(8):
            cx, cy, cz = c & 1, c >> 1 & 1, c >> 2 & 1
            idx |= S[cx:cx + m, cy:cy + NY - 1, cz:cz + NZ - 1].astype(np.uint8) << c
        ci, cj, ck = np.nonzero((idx > 0) & (idx < 255))
        case = idx[ci, cj, ck].astype(np.int64)
        nt = MC_NT[case]
        rep = np.repeat(np.arange(len(case)), nt)
        off = np.arange(len(rep)) - np.repeat(np.cumsum(nt) - nt, nt)
        e = MC_TRI[case[rep], off]                               # (faces, 3) cube-edge ids
        vi = (ci[rep] + i0)[:, None] + MC_EO[e, 0]
        vj = cj[rep][:, None] + MC_EO[e, 1]
        vk = ck[rep][:, None] + MC_EO[e, 2]
        keys.append(((vi * NY + vj) * NZ + vk) * 3 + MC_EAX[e])
    K = np.concatenate(keys)
    uk, inv = np.unique(K.ravel(), return_inverse=True)
    T = inv.reshape(-1, 3)
    ax = uk % 3
    lin = uk // 3
    ijk = np.stack([lin // (NY * NZ), (lin // NZ) % NY, lin % NZ], 1)
    j2 = ijk.copy()
    j2[np.arange(len(uk)), ax] += 1
    f0 = F[ijk[:, 0], ijk[:, 1], ijk[:, 2]].astype(float)
    f1 = F[j2[:, 0], j2[:, 1], j2[:, 2]].astype(float)
    t = np.clip((ISO - f0) / (f1 - f0), 0.01, 0.99)     # clip keeps every triangle's area > 0
    V = ijk.astype(float)
    V[np.arange(len(uk)), ax] += t
    return org + h * V, T


# -----------------------------------------------------------------------------
# 7. STL I/O AND THE CHECKER
# -----------------------------------------------------------------------------
STL_REC = np.dtype([('n', '<f4', 3), ('v', '<f4', (3, 3)), ('a', '<u2')])


def write_stl(path, V, T):
    rec = np.zeros(len(T), STL_REC)
    P = V[T]
    rec['n'] = unit(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]))
    rec['v'] = P
    with open(path, 'wb') as f:
        f.write(b'DfAM ski helmet - helmet.py - mm'.ljust(80))
        f.write(struct.pack('<I', len(T)))
        rec.tofile(f)


def read_stl(path):
    """Read a binary STL and weld vertices that are bit-identical."""
    with open(path, 'rb') as f:
        f.seek(80)
        n = struct.unpack('<I', f.read(4))[0]
        P = np.fromfile(f, STL_REC, n)['v'].reshape(-1, 3)
    o = np.lexsort((P[:, 2], P[:, 1], P[:, 0]))
    Ps = P[o]
    new = np.r_[True, (Ps[1:] != Ps[:-1]).any(1)]
    vid = np.empty(len(P), np.int64)
    vid[o] = np.cumsum(new) - 1
    return Ps[new].astype(float), vid.reshape(-1, 3)


def check_mesh(V, T):
    """Every test the STL rules ask for. Returns a dict; r['pass'] is the verdict."""
    nV = len(V)
    a, b, c = T[:, 0], T[:, 1], T[:, 2]
    ef, et = np.r_[a, b, c], np.r_[b, c, a]
    _, cnt = np.unique(np.minimum(ef, et) * nV + np.maximum(ef, et), return_counts=True)
    r = dict(faces=len(T))
    r['manifold'] = bool((cnt == 2).all())                       # every edge shared by exactly 2 faces
    r['oriented'] = bool(r['manifold'] and len(np.unique(ef * nV + et)) == len(ef))  # each directed edge once
    cr = np.cross(V[b] - V[a], V[c] - V[a])
    r['volume'] = float((V[a] * cr).sum() / 6)                   # divergence theorem
    r['min_area'] = float(0.5 * np.linalg.norm(cr, axis=1).min())
    Ts = np.sort(T, axis=1)
    r['dup_faces'] = int(len(T) - len(np.unique(Ts[:, 0] * nV * nV + Ts[:, 1] * nV + Ts[:, 2])))
    g = coo_matrix((np.ones(2 * len(T)), (np.r_[a, b], np.r_[b, c])), (nV, nV))
    r['components'] = int(connected_components(g, directed=False)[0])
    r['bbox'] = [float(x) for x in (V.max(0) - V.min(0))]
    r['pass'] = bool(r['manifold'] and r['oriented'] and r['volume'] > 0 and r['min_area'] > 1e-9
                     and r['dup_faces'] == 0 and r['components'] == 1 and r['faces'] < FACE_LIMIT
                     and all(x <= y + 1e-6 for x, y in zip(sorted(r['bbox']), sorted(BUILD_ENV))))
    return r


def check_stl(path):
    return check_mesh(*read_stl(path))


def self_test():
    """Unit test: one capsule must pass; the same mesh with one face removed must fail."""
    h, r = 0.25, 0.4
    a, b = np.array([1.5, 1.6, 1.4]), np.array([5.0, 4.2, 3.9])
    F = np.full((30, 26, 24), 5.0, np.float32)
    stamp_capsule(F, np.zeros(3), h, a, b, r)
    V, T = marching_cubes(F, h, np.zeros(3))
    good, bad = check_mesh(V, T), check_mesh(V, T[1:])
    exact = np.pi * r * r * np.linalg.norm(b - a) + 4 / 3 * np.pi * r ** 3
    assert good['pass'] and not bad['pass'], 'checker self-test failed'
    return dict(capsule_pass=good['pass'], broken_fails=not bad['pass'], vol_err_pct=100 * (good['volume'] / exact - 1))


def measure_strut(V, a, b):
    """Diameter of a strut as meshed: twice the mean distance of mesh vertices from its axis,
    over the middle 40% of its length (clear of the joints)."""
    ax = unit(b - a); mid = 0.5 * (a + b); L = np.linalg.norm(b - a)
    p = V[np.abs(V - mid).max(1) < L]
    p = p - mid
    al = p @ ax
    rad = np.linalg.norm(p - al[:, None] * ax, axis=1)
    sel = (np.abs(al) < 0.2 * L) & (rad < 0.8)
    return 2 * float(rad[sel].mean()) if sel.sum() > 5 else float('nan')


def measure_slot(V, s, along=False):
    """Width (or length) of a slot as meshed, from wall vertices near mid-thickness."""
    p = V[np.abs(V - s['c']).max(1) < s['L']] - s['c']
    b = np.cross(s['n'], s['t'])
    al, ac, dp = p @ s['t'], p @ b, p @ s['n']
    if along:
        sel = (np.abs(ac) < 0.4 * s['W'] / 2) & (np.abs(dp) < 0.4) & (np.abs(al) < s['L'])
        x = al[sel]
    else:
        sel = (np.abs(al) < min(4.0, (s['L'] - s['W']) / 2)) & (np.abs(dp) < 0.4) & (np.abs(ac) < s['W'])
        x = ac[sel]
    return float(x[x > 0].min() - x[x < 0].max()) if (x > 0).any() and (x < 0).any() else float('nan')


def to_build(V, axis=None, flip=False):
    """Build orientation. Pads: mean column direction -> +Z, so columns stand near-vertical and
    tie struts lie in XY, the strong plane. Shell: opening up (bowl), so it holds its
    shape and pads can nest inside it. Then the part is moved to sit on the origin."""
    if flip:
        V = V * np.array([1, -1, -1])
    else:
        m = unit(axis.mean(0))
        v = np.cross(m, EZ)
        vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        V = V @ (np.eye(3) + vx + vx @ vx / (1 + m @ EZ)).T
    return V - V.min(0)


# =============================================================================
# 9. HOW ONE COLUMN CRUSHES: a nonlinear bar-chain model.          (python helmet.py --analysis)
# Why this exists: the first-pass hand model assumed each column tier buckles like a BRACED strut
# (effective length h/2) and then crushes at half its squash load. A tie grid with no diagonals
# cannot brace anything: the tie planes are free to translate, so tiers buckle by SWAY and then
# fold on plastic hinges at a small fraction of the squash load. This model finds the real
# load path. It is a Hencky bar-chain: each column is a chain of short rigid links joined by
# rotational springs that carry the bending (elastic up to the plastic moment, then a hinge),
# plus one uniform axial strain. For a given crush u (and side-slip s) the shape is the one of
# minimum energy. The force is then the slope of that minimum energy (Castigliano).
# Assumptions, all stated in the report: a periodic cell (every column does the same thing);
# deformation-theory plasticity (no unloading); quasi-static; struts never touch.
# =============================================================================
def trapz(y, x):
    """Trapezium rule, written out because numpy renamed its own between versions."""
    y, x = np.asarray(y, float), np.asarray(x, float)
    return float(((y[1:] + y[:-1]) * np.diff(x)).sum() / 2)


def cumtrapz0(y, x):
    y, x = np.asarray(y, float), np.asarray(x, float)
    return np.r_[0.0, np.cumsum((y[1:] + y[:-1]) * np.diff(x) / 2)]


TIED = ('tied', 0.0)       # (cell type, CELL_E) of the design; every analysis function defaults to it


def lockup(Hc, d, N, d_tie, cell=TIED):
    """Crush (mm) at which the lattice is solid: the clear height between the skins minus the
    struts lying flat on each other (N column tiers and N-1 tie planes; a tube stacks at its outer
    diameter, and a braced tier also holds its folded diagonals)."""
    u = (Hc - SKIN) - N * d - (N - 1) * d_tie
    return u - N * cell[1] if cell[0] == 'braced' else u


def bore(d, cell):
    """Bore of a column of outer diameter d (0 unless the cell is 'hollow')."""
    return np.maximum(d - 2 * cell[1], 0.0) if cell[0] == 'hollow' else 0.0 * d


def col_section(d, cell=TIED):
    """Area, second moment and plastic modulus (Mp / sig_y) of one column. A tube puts its material
    far from the axis, so it has more bending moment per gram than a solid bar (L05 p18)."""
    b = bore(d, cell)
    return np.pi * (d ** 2 - b ** 2) / 4, np.pi * (d ** 4 - b ** 4) / 64, (d ** 3 - b ** 3) / 6


def lncosh(x):
    """log(cosh(x)) without overflow. Its slope is tanh(x): a smooth elastic -> plastic law."""
    return np.logaddexp(x, -x) - np.log(2.0)


def skin_restraint(p, d, sig_y):
    """Rotational stiffness (N.mm/rad) and plastic moment (N.mm) that a perforated skin offers a
    column foot. The foot is an island held by webs of width bw between the holes; when every
    foot rotates the same way the two webs in the bending plane bend in double curvature."""
    bw = max(p * (1 - 2 * np.sqrt(HOLE_OPEN / np.pi)), WEB_MIN)
    Lw = max(p - d, 1.0)
    return 12 * E_S * (bw * SKIN ** 3 / 12) / Lw, 2 * sig_y * bw * SKIN ** 2 / 4


class Column:
    """One lattice column of N tiers between the two skins, with its ties and skin restraint."""

    def __init__(self, d, Hc, N, p, d_tie, sig_y, m=6, cell=TIED):
        self.n = n = N * m                               # links (m per tier)
        self.N, self.m, self.Hc, self.p, self.d, self.cell = N, m, Hc, p, d, cell
        h = Hc / N
        # Stress-free shape = the shape that is printed: the pre-set bow (alternating per tier,
        # as in pad_field) plus an out-of-plumb tilt, the usual structural imperfection.
        a0 = np.arctan(BOW * d / (h / 2))
        th0 = np.full(n, TILT)
        for tier in range(N):
            sg = 1 if tier % 2 == 0 else -1
            th0[tier * m: tier * m + m // 2] += sg * a0
            th0[tier * m + m // 2:(tier + 1) * m] -= sg * a0
        self.th0 = th0
        self.l0 = l0 = Hc / np.cos(th0).sum()
        self.s0 = l0 * np.sin(th0).sum()
        b = bore(d, cell)                                # 0 for a solid column
        I = np.pi * (d ** 4 - b ** 4) / 64
        self.Ar = np.pi * (d ** 2 - b ** 2) / 4
        self.sig_y = sig_y
        Mp = sig_y * (d ** 3 - b ** 3) / 6               # plastic moment of a round bar (or tube)
        kb = E_S * I / l0                                # joint spring that reproduces EI
        ks, Mps = skin_restraint(p, d, sig_y)
        self.kj = np.full(n + 1, kb)
        self.Mj = np.full(n + 1, Mp)
        self.kj[0] = self.kj[-1] = 1 / (1 / (2 * kb) + 1 / ks)      # end joint in series with the skin
        self.Mj[0] = self.Mj[-1] = min(Mp, Mps)          # the hinge forms in whichever is weaker
        # Ties: two per node in the bending plane, bent in double curvature when the columns
        # all rotate together -> a rotational spring to "ground" at every tie node.
        self.kt = 12 * E_S * (np.pi * d_tie ** 4 / 64) / max(p - d, 1.0)
        self.Mt = 2 * sig_y * d_tie ** 3 / 6
        self.tj = np.arange(1, N) * m                    # tie node sits between link tj-1 and link tj
        self.phi0 = np.diff(np.r_[0, th0, 0])
        self.x0 = np.r_[th0, 0.0]
        # Lock-up: a folded tier cannot get thinner than the struts stacked flat, so no link can
        # lean further than the angle at which the whole column is down to that solid height.
        self.u_lock = lockup(Hc, d, N, d_tie, cell)
        self.th_max = float(np.arccos(np.clip((Hc - self.u_lock) / Hc, 0.05, 0.95)))
        self.bounds = [(-self.th_max, self.th_max)] * n + [(None, None)]

    def energy(self, x, kbr=0.0):
        n, th, eps = self.n, x[:self.n], x[self.n]
        dphi = np.diff(np.r_[0, th, 0]) - self.phi0
        z = self.kj * dphi / self.Mj
        Pi = (self.Mj ** 2 / self.kj * lncosh(z)).sum()
        M = self.Mj * np.tanh(z)
        g = np.zeros(n + 1)
        g[:n] = M[:-1] - M[1:]
        if self.N > 1:
            tj = self.tj
            psi = 0.5 * (th[tj - 1] + th[tj] - self.th0[tj - 1] - self.th0[tj])
            Pi += (self.Mt ** 2 / self.kt * lncosh(self.kt * psi / self.Mt)).sum()
            mt = 0.5 * self.Mt * np.tanh(self.kt * psi / self.Mt)
            np.add.at(g, tj - 1, mt)
            np.add.at(g, tj, mt)
        ka = E_S / self.sig_y                            # axial: elastic, then squash
        Pi += n * self.l0 * self.Ar * self.sig_y ** 2 / E_S * lncosh(ka * eps)
        g[n] = n * self.l0 * self.Ar * self.sig_y * np.tanh(ka * eps)
        if kbr:                                          # elastic side restraint (used for checks)
            s = self.l0 * (1 - eps) * np.sin(th).sum() - self.s0
            Pi += 0.5 * kbr * s * s
            g[:n] += kbr * s * self.l0 * (1 - eps) * np.cos(th)
            g[n] -= kbr * s * self.l0 * np.sin(th).sum()
        return Pi, g

    def _gh(self, x, u):                                 # height constraint and its gradient
        return self.l0 * (1 - x[self.n]) * np.cos(x[:self.n]).sum() - (self.Hc - u)

    def _jh(self, x):
        return np.r_[-self.l0 * (1 - x[self.n]) * np.sin(x[:self.n]), -self.l0 * np.cos(x[:self.n]).sum()]

    def _gs(self, x, s):                                 # side-slip constraint and its gradient
        return self.l0 * (1 - x[self.n]) * np.sin(x[:self.n]).sum() - self.s0 - s

    def _js(self, x):
        return np.r_[self.l0 * (1 - x[self.n]) * np.cos(x[:self.n]), -self.l0 * np.sin(x[:self.n]).sum()]

    def solve(self, u, s=None, x=None, kbr=0.0):
        """Minimum-energy shape at crush u (mm) and, if given, side-slip s (mm; None = free to
        sway). Returns x, axial force P (N), side force V (N), slip s (mm), energy (N.mm)."""
        x = self.x0 if x is None else x
        cons = [dict(type='eq', fun=self._gh, jac=lambda x_, *a: self._jh(x_), args=(u,))]
        if s is not None:
            cons.append(dict(type='eq', fun=self._gs, jac=lambda x_, *a: self._js(x_), args=(s,)))
        best = None
        for attempt in range(3):                         # retry from a nudged start if SLSQP stalls
            xs = x + 1e-3 * attempt * np.cos(np.arange(len(x)))
            xs[:self.n] = np.clip(xs[:self.n], -self.th_max, self.th_max)
            r = minimize(self.energy, xs, args=(kbr,), jac=True, bounds=self.bounds,
                         constraints=cons, method='SLSQP', options=dict(maxiter=500, ftol=1e-11))
            err = abs(self._gh(r.x, u)) + (abs(self._gs(r.x, s)) if s is not None else 0)
            if np.isfinite(r.fun) and err < 1e-6 and (best is None or r.fun < best.fun):
                best = r
            if best is not None and r.success:
                break
        self.converged = best is not None
        x = best.x if best is not None else r.x
        Pi, g = self.energy(x, kbr)
        J = np.stack([self._jh(x)] + ([self._js(x)] if s is not None else []), 1)
        free = np.r_[np.abs(x[:self.n]) < self.th_max - 1e-7, True]     # links on the lock-up stop carry their own reaction
        lam = np.linalg.lstsq(J[free], g[free], rcond=None)[0]          # Lagrange multipliers = the forces
        slip = self.l0 * (1 - x[self.n]) * np.sin(x[:self.n]).sum() - self.s0
        return x, -lam[0], (lam[1] if s is not None else 0.0), slip, Pi

    def crush(self, n=40, frac=None, braced=True):
        """Crush curve to frac of the lock-up crush. Returns u, the work W(u) done on the column
        (N.mm) and the force P (N). W is the integral of P: when the column snaps to a lower
        branch the stored energy drops, but the work the anvil has done does not come back."""
        us = np.linspace(0, (CRUSH_RUN if frac is None else frac) * self.u_lock, n + 1)
        us = np.r_[us[:1], np.linspace(0, us[1], 6)[1:-1], us[1:]]      # fine steps through the first buckle
        x, P, ok = self.x0, [0.0], [True]
        for u in us[1:]:
            x, Pu, _, _, _ = self.solve(u, 0.0 if braced else None, x)
            P.append(max(Pu, 0.0))
            ok.append(self.converged)
        P, ok = np.array(P), np.array(ok)
        if not ok.all():                                 # a step the solver could not settle: bridge it
            P = np.interp(us, us[ok], P[ok])
        return us, cumtrapz0(P, us), P

    def shear_modulus(self):
        """Small-strain shear modulus of the lattice (MPa) from the unloaded column's sway."""
        x, _, V1, _, _ = self.solve(1e-5, 0.005 * self.Hc / 25, self.x0)
        x, _, V2, _, _ = self.solve(1e-5, 0.010 * self.Hc / 25, x)
        return (V2 - V1) / (0.005 * self.Hc / 25) * self.Hc / self.p ** 2

    def table(self, nu=22, ns=11, smax=0.8):
        """Minimum energy on a grid of crush u and side-slip s: the potential the oblique-impact
        model differentiates. Built by shearing the unloaded column, then crushing at fixed s."""
        us = np.linspace(0, CRUSH_RUN * self.u_lock, nu)
        ss = np.linspace(0, smax * self.Hc, ns)
        Pi = np.zeros((nu, ns))
        xs = self.x0
        for j, s in enumerate(ss):
            xs = self.solve(1e-6, s, xs)[0]
            x = xs
            for i, u in enumerate(us):
                x, _, _, _, Pi[i, j] = self.solve(max(u, 1e-6), s, x)
        return us, ss, Pi - self.energy(self.x0)[0]


class BracedColumn(Column):
    """Cell 'braced' (cell study): the tied column of Column with an X of diagonals in every tier, in
    both grid directions (4 diagonals per tier per column, each diagonal from a node of this column
    to the node one tier up or down on the neighbouring one). This is the bracing section 9 says the
    tie grid lacks: a diagonal resists the tie plane sliding over the skins, so the tiers can no
    longer sway. The column model still applies, because the cell is still columns, ties and
    struts: the diagonals add their energy to the same chain. Every column does the same thing
    (periodic cell), so the neighbour's nodes are this column's nodes moved one pitch along; in the
    bending plane one diagonal of each X lengthens and the other shortens as a tier sways, and all
    four shorten as it crushes. A diagonal is itself a slender strut, so its axial law in
    compression is the SAME bar-chain model run on one strut with rigid nodes at both ends (it
    buckles, then folds on hinges); in tension it is elastic, then yields. Assumed: the nodes do not
    bend the diagonals (pin-like), and the diagonals never touch the columns."""

    def __init__(self, d, Hc, N, p, d_tie, sig_y, m=6, cell=('braced', 1.0)):
        super().__init__(d, Hc, N, p, d_tie, sig_y, m, cell)
        db = cell[1]
        c0, S0, C0 = self.l0, np.sin(self.th0).reshape(N, m).sum(1), np.cos(self.th0).reshape(N, m).sum(1)
        Sx, Sz = c0 * S0, c0 * C0                         # printed sideways run and height of each tier
        self.L0 = np.array([np.hypot(p + Sx, Sz), np.hypot(p - Sx, Sz), np.hypot(p + 0 * Sx, Sz)])
        Ld = float(np.hypot(p, Hc / N))
        br = Column(db, Ld, 1, p, d_tie, sig_y, m=8)      # one diagonal, crushed along its own axis
        Ib = np.pi * db ** 4 / 64
        br.kj[0] = br.kj[-1] = 2 * E_S * Ib / br.l0      # rigid nodes at both ends, not a skin
        br.Mj[0] = br.Mj[-1] = sig_y * db ** 3 / 6
        self.bd, _, self.bP = br.crush(n=30, frac=min(0.6 * Ld / br.u_lock, CRUSH_RUN))
        self.bE = cumtrapz0(self.bP, self.bd)
        self.bq, self.bc = sig_y * np.pi * db ** 2 / 4, E_S / (sig_y * Ld)

    def brace(self, dl):
        """Energy (N.mm) and force (N, compression +) of a diagonal shortened by dl (mm; < 0 is
        stretched). Compression: linear between the points of the strut's own crush curve, so the
        energy is the exact integral of the force (the solver needs the two to agree)."""
        d, P, E = self.bd, self.bP, self.bE
        i = np.clip(np.searchsorted(d, dl) - 1, 0, len(d) - 2)
        x = np.clip(dl, 0.0, None) - d[i]
        k = (P[i + 1] - P[i]) / (d[i + 1] - d[i])
        out = dl > d[-1]                                  # past the curve: the last force, held
        Ec = np.where(out, E[-1] + P[-1] * (dl - d[-1]), E[i] + P[i] * x + 0.5 * k * x * x)
        Pc = np.where(out, P[-1], P[i] + k * x)
        Et = self.bq / self.bc * lncosh(self.bc * dl)     # tension: elastic, then yield
        Pt = self.bq * np.tanh(self.bc * dl)
        return np.where(dl >= 0, Ec, Et), np.where(dl >= 0, Pc, Pt)

    def energy(self, x, kbr=0.0):
        Pi, g = super().energy(x, kbr)
        n, N, m, p = self.n, self.N, self.m, self.p
        th, eps = x[:n], x[n]
        c = self.l0 * (1 - eps)
        S, C = np.sin(th), np.cos(th)
        sS, sC = S.reshape(N, m).sum(1), C.reshape(N, m).sum(1)
        Sx, Sz = c * sS, c * sC                           # sideways run and height of each tier now
        L = np.array([np.hypot(p + Sx, Sz), np.hypot(p - Sx, Sz), np.hypot(p + 0 * Sx, Sz)])
        E, P = self.brace(self.L0 - L)                    # rows: the two diagonals in the bending plane, one of
        Pi += E[0].sum() + E[1].sum() + 2 * E[2].sum()   # the two across it (counted twice)
        dSx = -P[0] * (p + Sx) / L[0] + P[1] * (p - Sx) / L[1]     # dPi/dSx, dPi/dSz per tier
        dSz = -(P[0] / L[0] + P[1] / L[1] + 2 * P[2] / L[2]) * Sz
        t = np.repeat(np.arange(N), m)
        g = g.copy()
        g[:n] += c * (dSx[t] * C - dSz[t] * S)
        g[n] += -self.l0 * (dSx * sS + dSz * sC).sum()
        return Pi, g


class Plateau:
    """Cell 'gyroid' (cell study): a sheet gyroid between the same two skins. The column model does
    not apply (there are no columns to sway or fold) and the beam FE does not either (a sheet is not
    a frame of beams), so this is the homogenised model L05 p19 and p23 describe: elastic, then a flat
    plateau, then densification. The plateau stress and the densification strain are Gibson and
    Ashby's open-cell forms (C_PLAT, DENS_K, G_HOM, all ASSUMED; the study checks the plateau form on
    the tied cell, where the column model gives the answer). It is the same constant-plateau model
    the EPS baseline uses, with the lattice's own stress and stroke. In shear (oblique model) the
    sheet is elastic, then yields at half its plateau stress (ASSUMED)."""

    def __init__(self, rho, Hc, p, sig_y):
        self.rho, self.Hc, self.p, self.N = rho, Hc, p, 1
        self.H = Hc - SKIN                                # clear height between the skins
        self.sig = C_PLAT * sig_y * rho ** 1.5           # MPa
        self.Ec, self.G = E_S * rho ** 2, G_HOM * E_S * rho ** 2
        self.u_lock = self.H * (1 - DENS_K * rho)

    def crush(self, n=40, frac=None, braced=True):
        us = np.linspace(0, (CRUSH_RUN if frac is None else frac) * self.u_lock, n + 1)
        P = np.minimum(self.Ec * us / self.H, self.sig) * self.p ** 2
        return us, cumtrapz0(P, us), P

    def shear_modulus(self):
        return self.G

    def table(self, nu=22, ns=11, smax=0.8):
        us = np.linspace(0, CRUSH_RUN * self.u_lock, nu)
        ss = np.linspace(0, smax * self.Hc, ns)
        _, W, _ = self.crush(n=nu - 1)
        tau = self.sig / 2
        Ws = self.H * self.p ** 2 * tau ** 2 / self.G * lncosh(self.G * ss / self.H / tau)
        return us, ss, W[:, None] + Ws[None, :]


_GYR = {}


def gyroid_table(nv=40):
    """Relative density and powder throat of a sheet gyroid against wall / cell size, measured on a
    voxel grid of one cell (nv per edge). The sheet is the set within w/2 of the surface
    sin X cos Y + sin Y cos Z + sin Z cos X = 0 (L06b p10), distance taken as |f| / |grad f|. The
    throat is the largest ball that can pass right through the lattice in the build direction: the
    void is eroded by a trial radius (distance transform) and the run checks whether what is left
    still connects the bottom of a three-cell stack to its top (bisection). That is the powder rule
    of the columns (GAP_MIN), applied to a cell that has no gap between columns to measure."""
    if _GYR:
        return _GYR
    q = (np.arange(nv) + 0.5) / nv * 2 * np.pi
    X, Y, Z = np.meshgrid(q, q, q, indexing='ij')
    f = np.sin(X) * np.cos(Y) + np.sin(Y) * np.cos(Z) + np.sin(Z) * np.cos(X)
    gx = np.cos(X) * np.cos(Y) - np.sin(Z) * np.sin(X)
    gy = np.cos(Y) * np.cos(Z) - np.sin(X) * np.sin(Y)
    gz = np.cos(Z) * np.cos(X) - np.sin(Y) * np.sin(Z)
    dist = np.abs(f) / (2 * np.pi * np.sqrt(gx * gx + gy * gy + gz * gz) + 1e-12)   # in cell sizes
    s = np.linspace(0.02, 0.30, 15)                   # wall / cell size
    rho, thr = [], []
    for sk in s:
        void = dist > sk / 2
        rho.append(1 - void.mean())
        E = ndimage.distance_transform_edt(np.tile(void, (3, 3, 3)))[nv:2 * nv, nv:2 * nv, nv:2 * nv] / nv - 0.5 / nv
        T = np.tile(E, (2, 2, 3))                         # exact periodic field, three cells high
        lo, hi = 0.0, float(E.max())
        for _ in range(14):
            r = 0.5 * (lo + hi)
            lab, _ = ndimage.label(T >= r)
            both = np.intersect1d(lab[..., 0][lab[..., 0] > 0], lab[..., -1][lab[..., -1] > 0])
            lo, hi = (r, hi) if len(both) else (lo, r)
        thr.append(2 * lo)
    _GYR.update(s=s, rho=np.array(rho), throat=np.array(thr))
    return _GYR


def gyroid_rho(w, L):
    t = gyroid_table()
    return float(np.interp(w / L, t['s'], t['rho']))


def gyroid_throat(w, L):
    t = gyroid_table()
    return float(np.interp(w / L, t['s'], t['throat'])) * L


def brace_window(d, db, p, h, r_end):
    """Clear diameter (mm) of the largest powder opening in one X-braced bay of width p (column
    axis to column axis) and height h. The X cuts the bay into four triangles; in each, the largest
    circle clear of the struts has radius rho = (2 x area - sum of edge length x strut radius) /
    perimeter (the circle touches all three struts). r_end is the radius of the skin or tie at
    the top and bottom of the bay."""
    L = np.hypot(p, h)
    end = (p * h / 2 - p * r_end - L * db / 2) / (p + L)          # top and bottom triangles
    side = (p * h / 2 - h * d / 2 - L * db / 2) / (h + L)         # triangles against a column
    return 2 * np.minimum(end, side)


def cell_model(cell, d, Hc, N, p, d_tie, sig_y):
    """The crush model of one zone's cell: the column model for every cell made of struts (tied,
    hollow, braced), the homogenised plateau model for the gyroid sheet (d is then its wall)."""
    if cell[0] == 'gyroid':
        return Plateau(gyroid_rho(d, p), Hc, p, sig_y)
    if cell[0] == 'braced':
        return BracedColumn(d, Hc, N, p, d_tie, sig_y, cell=cell)
    return Column(d, Hc, N, p, d_tie, sig_y, cell=cell)


# =============================================================================
# 10. FROM ONE COLUMN TO A HEAD IMPACT
# The liner is crushed between the (rigid) headform and the flat anvil. The shell flattens on the
# anvil over a growing circle, so a column at radius r from the first contact point is crushed by
# u = delta - r^2/(2R). Adding the columns up over that circle gives the force:
#     F(delta) = 2 pi R * W(delta) / p^2          with W = work done on ONE column so far.
# (This is Mills' foam-cap model with the constant plateau stress replaced by the real curve.)
# =============================================================================
def cap_impact(us, W, p, R, mass, v, limit):
    """Drop of `mass` (kg) at v (m/s) onto a flat anvil. us, W: column crush curve (mm, N.mm);
    R: local radius (mm); limit: usable crush (mm). Returns peak g, crush used, bottomed flag."""
    F = 2 * np.pi * R * W / p ** 2                       # N
    Eabs = cumtrapz0(F, us) * 1e-3                       # J
    Ek = 0.5 * mass * v * v
    if Eabs[-1] >= Ek:
        x = float(np.interp(Ek, Eabs, us))
        Fpk = float(np.interp(x, us, F))
    else:                                                # ran out of curve: extrapolate, clearly bottomed
        x = float(us[-1] * np.sqrt(Ek / max(Eabs[-1], 1e-9)))
        Fpk = float(F[-1] * x / us[-1])
    return dict(a=Fpk / mass / G_ACC, x=x, F=Fpk, bottomed=bool(x > limit), limit=limit)


def lattice_numbers(d, t, N, p, d_tie, cell=TIED):
    """Geometry-only quantities of one zone: densities, stroke, and mass / STL faces per column
    (per cell of p x p for the gyroid, whose d is its wall)."""
    Hc = t - SKIN                                        # column length, skin mid-plane to mid-plane
    rh = np.sqrt(HOLE_OPEN * p ** 2 / np.pi)
    skins_v, skins_s = 2 * SKIN * (1 - HOLE_OPEN) * p ** 2, 4 * (1 - HOLE_OPEN) * p ** 2 + 4 * np.pi * rh * SKIN
    if cell[0] == 'gyroid':                              # sheet of wall d filling the clear height
        H = Hc - SKIN
        rho = gyroid_rho(d, p)
        return dict(Hc=Hc, h=Hc, rho_c=rho, rho=rho, stroke=STROKE * H * (1 - DENS_K * rho),
                    vol=rho * p ** 2 * H + skins_v, surf=2 * rho / d * p ** 2 * H + skins_s)
    rho_c = np.pi * d ** 2 / (4 * p ** 2)
    rho_t = (N - 1) * 2 * p * np.pi * d_tie ** 2 / 4 / (p ** 2 * Hc)
    rho = rho_c + rho_t
    stroke = STROKE * lockup(Hc, d, N, d_tie, cell)      # usable crush: the lock-up crush with a margin
    vol = np.pi * d ** 2 / 4 * Hc + (N - 1) * 2 * p * np.pi * d_tie ** 2 / 4 + 2 * SKIN * (1 - HOLE_OPEN) * p ** 2
    surf = np.pi * d * Hc + (N - 1) * 2 * np.pi * d_tie * (p - d) + 4 * (1 - HOLE_OPEN) * p ** 2 + 4 * np.pi * rh * SKIN
    if cell[0] == 'hollow':                              # the bore runs right through both skins (to depowder)
        b = bore(d, cell)
        rho_c = np.pi * (d ** 2 - b ** 2) / (4 * p ** 2)
        rho = rho_c + rho_t
        vol -= np.pi * b ** 2 / 4 * (Hc + SKIN)
        surf += np.pi * b * (Hc + SKIN)
    elif cell[0] == 'braced':                            # 4 diagonals per tier per column, node to node
        Ld = np.hypot(p, Hc / N)
        vd = 4 * N * np.pi * cell[1] ** 2 / 4 * Ld
        rho += vd / (p ** 2 * Hc)
        vol += vd
        surf += 4 * N * np.pi * cell[1] * Ld
    return dict(Hc=Hc, h=Hc / N, rho_c=rho_c, rho=rho, stroke=stroke, vol=vol, surf=surf)


def zone_true(d, t, N, p, d_tie, R, temps=('cold', 'ambient', 'hot'), full=False, cell=TIED):
    """Responses of one zone from the column model (the 'truth' the surrogate is corrected to)."""
    g = lattice_numbers(d, t, N, p, d_tie, cell)
    out = dict(g)
    for T in temps:
        col = cell_model(cell, d, g['Hc'], N, p, d_tie, SIG_Y * TEMP_FACTOR[T])
        us, W, P = col.crush()
        r = cap_impact(us, W, p, R, M_HEAD, V_IMP, g['stroke'])
        out[T] = r
        if full:
            r.update(us=us, W=W, P=P)
        if T == 'ambient':
            out['G'] = col.shear_modulus()
            out['sig_mean'] = float(np.interp(r['x'], us, W)) / max(r['x'], 1e-9) / p ** 2 if not r['bottomed'] else W[-1] / us[-1] / p ** 2
            out['sig_peak'] = float(P.max() / p ** 2)
    return out


def zone_closed(d, t, N, p, d_tie, R, T, c=(1.0, 1.0), cell=TIED):
    """Closed-form surrogate the optimiser runs on. Mean crush stress from the plastic-hinge
    mechanism: each tier folds on two hinges, work 2*Mp*theta, Mp = sig_y d^3/6, which gives
    sig_mean = C_HINGE * sig_y * d^3 / (h p^2). c = (crush, peak-g) corrections from zone_true.
    The other cells: a tube's plastic modulus in place of d^3/6; the braced cell's four diagonals
    per tier fold too (each adds its own d_b^3, a rough trend the corrections then put right); the
    gyroid's plateau model is closed-form already."""
    g = lattice_numbers(d, t, N, p, d_tie, cell)
    if cell[0] == 'gyroid':
        sig = TEMP_FACTOR[T] * C_PLAT * SIG_Y * g['rho'] ** 1.5
    elif cell[0] == 'hollow':
        sig = TEMP_FACTOR[T] * C_HINGE * SIG_Y * 6 * col_section(d, cell)[2] / (g['h'] * p ** 2)
    elif cell[0] == 'braced':
        sig = TEMP_FACTOR[T] * C_HINGE * SIG_Y * (d ** 3 + 4 * cell[1] ** 3) / (g['h'] * p ** 2)
    else:
        sig = TEMP_FACTOR[T] * C_HINGE * SIG_Y * d ** 3 / (g['h'] * p ** 2)        # MPa
    Ek = 0.5 * M_HEAD * V_IMP ** 2
    x = c[0] * np.sqrt(Ek / (np.pi * R * 1e-3 * sig * 1e6)) * 1e3           # mm
    a = c[1] * 2 * np.sqrt(np.pi * R * 1e-3 * sig * 1e6 * Ek) / M_HEAD / G_ACC
    return a, x, g


def local_radius(TB, u, span=18.0):
    """Radius (mm) that sets how fast the contact circle grows: 1/sqrt(Gaussian curvature) of the
    liner's OUTER surface at direction u, from a paraboloid fitted to the surface around it.
    Read from the radius tables, so a head scan changes it with no other edit."""
    e1 = unit(np.cross(u, EZ if abs(u[2]) < 0.9 else EX))
    e2 = np.cross(u, e1)
    r0 = lookp(TB['rout'], u[None])[0]
    g = np.linspace(-span, span, 9)
    a, b = [v.ravel() for v in np.meshgrid(g, g)]
    dirs = unit(r0 * u + a[:, None] * e1 + b[:, None] * e2)
    P = lookp(TB['rout'], dirs)[:, None] * dirs - r0 * u
    x, y, z = P @ e1, P @ e2, P @ u
    co = np.linalg.lstsq(np.column_stack([x * x, x * y, y * y, x, y, np.ones_like(x)]), z, rcond=None)[0]
    return float(1 / np.sqrt(max(4 * co[0] * co[2] - co[1] ** 2, 1e-8)))


def zone_setup(TB, pads):
    """Per design zone: impact-site direction, local radius, covered area, and its pads."""
    Z = {}
    for name, ks in (('crown', [0]), ('front', [1]), ('rear', [2]), ('side', [3, 4])):
        pad = pads[ks[0]]
        heads = pad['nodes'][pad['nid'][..., -1][pad['valid']]]
        cen = heads[np.argmin(np.linalg.norm(heads - heads.mean(0), axis=1))]       # most central column head
        area = [pads[k]['n_col'] * pads[k]['pitch'][0] ** 2 for k in ks]
        Z[name] = dict(u=unit(cen), R=local_radius(TB, unit(cen)), area=area, pads=ks)
    return Z


# =============================================================================
# 11. BEAM FINITE ELEMENTS on the lattice exactly as generated (the report's FE model).
# 3-D Euler-Bernoulli frame elements, 2 nodes x 6 freedoms. Every column tier is 4 elements
# through its printed bow; ties are 1 element; each skin is a grid of web strips between
# neighbouring column feet. Linear statics give stiffness and stress; the geometric stiffness
# built from the axial forces gives the first buckling load (an eigenvalue problem).
# =============================================================================
def _sym(k, i, j, v):
    k[:, i, j] = v
    k[:, j, i] = v


def frame_local(EA, EIy, EIz, GJ, L):
    """Local stiffness (ne,12,12). Freedom order: u v w rx ry rz at node 1, then node 2."""
    k = np.zeros((len(L), 12, 12))
    _sym(k, 0, 0, EA / L); _sym(k, 6, 6, EA / L); _sym(k, 0, 6, -EA / L)
    _sym(k, 3, 3, GJ / L); _sym(k, 9, 9, GJ / L); _sym(k, 3, 9, -GJ / L)
    a = EIz / L ** 3                                     # bending in the local x-y plane
    _sym(k, 1, 1, 12 * a); _sym(k, 1, 5, 6 * a * L); _sym(k, 1, 7, -12 * a); _sym(k, 1, 11, 6 * a * L)
    _sym(k, 5, 5, 4 * a * L * L); _sym(k, 5, 7, -6 * a * L); _sym(k, 5, 11, 2 * a * L * L)
    _sym(k, 7, 7, 12 * a); _sym(k, 7, 11, -6 * a * L); _sym(k, 11, 11, 4 * a * L * L)
    b = EIy / L ** 3                                     # bending in the local x-z plane
    _sym(k, 2, 2, 12 * b); _sym(k, 2, 4, -6 * b * L); _sym(k, 2, 8, -12 * b); _sym(k, 2, 10, -6 * b * L)
    _sym(k, 4, 4, 4 * b * L * L); _sym(k, 4, 8, 6 * b * L); _sym(k, 4, 10, 2 * b * L * L)
    _sym(k, 8, 8, 12 * b); _sym(k, 8, 10, 6 * b * L); _sym(k, 10, 10, 4 * b * L * L)
    return k


def frame_geometric(Nf, L):
    """Local geometric stiffness for axial force Nf (tension positive): how a compressed member
    loses bending stiffness. Buckling is where K + lambda*Kg stops being positive definite."""
    k = np.zeros((len(L), 12, 12))
    c = Nf / L
    for v, r, sg in ((1, 5, 1.0), (2, 4, -1.0)):         # the two bending planes
        v2, r2 = v + 6, r + 6
        _sym(k, v, v, 1.2 * c); _sym(k, v2, v2, 1.2 * c); _sym(k, v, v2, -1.2 * c)
        _sym(k, v, r, sg * c * L / 10); _sym(k, v, r2, sg * c * L / 10)
        _sym(k, r, v2, -sg * c * L / 10); _sym(k, v2, r2, -sg * c * L / 10)
        _sym(k, r, r, 2 * c * L * L / 15); _sym(k, r2, r2, 2 * c * L * L / 15); _sym(k, r, r2, -c * L * L / 30)
    return k


class Frame:
    def __init__(self, X, conn, sec, ref):
        """X (n,3) nodes; conn (ne,2); sec: dict of per-element arrays A, Iy, Iz, J, cy, cz, circ;
        ref (ne,3): a vector in each element's local x-y plane (sets the section's orientation)."""
        self.X, self.conn, self.sec = X, conn, sec
        ne = len(conn)
        dv = X[conn[:, 1]] - X[conn[:, 0]]
        self.L = L = np.linalg.norm(dv, axis=1)
        ex = dv / L[:, None]
        ey = unit(ref - (ref * ex).sum(1)[:, None] * ex)
        R = np.stack([ex, ey, np.cross(ex, ey)], 1)      # rows = local axes
        self.T = T = np.zeros((ne, 12, 12))
        for b in range(4):
            T[:, 3 * b:3 * b + 3, 3 * b:3 * b + 3] = R
        Gs = E_S / (2 * (1 + NU_S))
        self.kl = frame_local(E_S * sec['A'], E_S * sec['Iy'], E_S * sec['Iz'], Gs * sec['J'], L)
        self.dof = (conn[:, :, None] * 6 + np.arange(6)).reshape(ne, 12)
        self.nd = 6 * len(X)
        self.K = self._assemble(self.kl)

    def _assemble(self, kl):
        ke = np.einsum('eji,ejk,ekl->eil', self.T, kl, self.T)
        r = np.repeat(self.dof, 12, axis=1).ravel()
        c = np.tile(self.dof, (1, 12)).ravel()
        return coo_matrix((ke.ravel(), (r, c)), (self.nd, self.nd)).tocsr()

    def solve(self, pres, vals, f=None):
        """Static solve with prescribed freedoms pres = vals and nodal forces f. Returns the
        displacement vector and the reactions; keeps the factorisation for the buckling step."""
        f = np.zeros(self.nd) if f is None else f
        free = np.setdiff1d(np.arange(self.nd), pres)
        u = np.zeros(self.nd)
        u[pres] = vals
        Kff = self.K[free][:, free].tocsc()
        lu = splu(Kff)
        u[free] = lu.solve(f[free] - self.K[free][:, pres] @ vals)
        self.free, self.lu, self.Kff = free, lu, Kff
        return u, self.K @ u - f

    def forces(self, u):
        """Element end forces in local axes (ne,12), and the peak von Mises stress per element:
        axial + bending at the extreme fibre, with torsion shear."""
        fl = np.einsum('eij,ej->ei', self.kl, np.einsum('eij,ej->ei', self.T, u[self.dof]))
        s = self.sec
        vm = np.zeros(len(self.L))
        for e in (0, 6):
            My, Mz, Tq = fl[:, e + 4], fl[:, e + 5], fl[:, e + 3]
            bend = np.where(s['circ'], np.hypot(My, Mz) * s['cz'] / s['Iz'],
                            np.abs(My) * s['cy'] / s['Iy'] + np.abs(Mz) * s['cz'] / s['Iz'])
            sig = np.abs(fl[:, 6]) / s['A'] + bend
            tau = np.abs(Tq) * np.minimum(s['cy'], s['cz']) / s['J']
            vm = np.maximum(vm, np.sqrt(sig ** 2 + 3 * tau ** 2))
        return fl, vm

    def buckle(self, u, k=2):
        """Smallest positive load factor at which the state u (scaled) buckles, and its mode."""
        fl, _ = self.forces(u)
        Kg = self._assemble(frame_geometric(fl[:, 6], self.L))[self.free][:, self.free]
        w, v = eigsh(-Kg, k=k, M=self.Kff, Minv=LinearOperator(self.Kff.shape, matvec=self.lu.solve), which='LA')
        i = int(np.argmax(w))
        mode = np.zeros(self.nd)
        mode[self.free] = v[:, i]
        return 1.0 / w[i], mode


def circ_sec(d, b=None):
    """Round bar (or tube of bore b) section properties."""
    d = np.asarray(d, float)
    b = np.zeros_like(d) if b is None else np.asarray(b, float)
    I = np.pi * (d ** 4 - b ** 4) / 64
    return dict(A=np.pi * (d ** 2 - b ** 2) / 4, Iy=I, Iz=I, J=2 * I, cy=d / 2, cz=d / 2, circ=np.ones(len(d), bool))


def fe_verify():
    """Solver checks against closed forms (acceptance: within 1%)."""
    d, L, n = 1.0, 10.0, 8
    X = np.column_stack([np.linspace(0, L, n + 1), np.zeros(n + 1), np.zeros(n + 1)])
    conn = np.column_stack([np.arange(n), np.arange(1, n + 1)])
    fr = Frame(X, conn, circ_sec(np.full(n, d)), np.tile(EY, (n, 1)))
    I = np.pi * d ** 4 / 64
    f = np.zeros(fr.nd)
    f[6 * n + 1] = 1.0                                   # 1 N tip load on a cantilever
    u, _ = fr.solve(np.arange(6), np.zeros(6), f)
    e1 = u[6 * n + 1] / (L ** 3 / (3 * E_S * I)) - 1
    pres = np.r_[np.arange(6), 6 * n + np.arange(6)]     # both ends clamped, end shortened by 1e-3 mm
    vals = np.zeros(12)
    vals[6] = -1e-3
    u, _ = fr.solve(pres, vals)
    lam, _ = fr.buckle(u)
    Pcr = lam * E_S * np.pi * d ** 2 / 4 * 1e-3 / L
    e2 = Pcr / (4 * np.pi ** 2 * E_S * I / L ** 2) - 1
    # column model: one tier, rigid ends, free to sway -> Euler load pi^2 EI / H^2
    col = Column(d, L, 1, 50.0, 0.8, 1e6, m=12)          # huge yield: elastic only
    col.kj[0] = col.kj[-1] = 2 * E_S * I / col.l0
    us, W, P = col.crush(n=30, frac=0.03, braced=False)
    e3 = P.max() / (np.pi ** 2 * E_S * I / L ** 2) - 1
    return dict(cantilever_err=float(e1), euler_fixed_err=float(e2), chain_sway_err=float(e3))


def pad_frame(pad):
    """Build the frame model of one pad from the generator's own output."""
    P, nid, valid, N = pad['nodes'], pad['nid'], pad['valid'], N_TIERS
    na, nb = valid.shape
    ax = pad['axis']                                     # per column, same order as nid[..., l][valid]
    dcol = pad['d_grid'][valid]
    tdir = unit(np.cross(ax, pad['face'][1]))
    X, conn, dia, kind, ref = [P], [], [], [], []
    nn = len(P)
    for l in range(N):                                   # columns: 4 elements through the bow
        a, b = nid[..., l][valid], nid[..., l + 1][valid]
        mid = 0.5 * (P[a] + P[b]) + (1 if l % 2 == 0 else -1) * BOW * dcol[:, None] * tdir
        q1, q3 = 0.5 * (P[a] + mid), 0.5 * (mid + P[b])
        i1 = nn + np.arange(len(a)); i2 = i1 + len(a); i3 = i2 + len(a)
        nn += 3 * len(a)
        X += [q1, mid, q3]
        for s, e in ((a, i1), (i1, i2), (i2, i3), (i3, b)):
            conn.append(np.column_stack([s, e])); dia.append(dcol); kind.append(np.zeros(len(a), int)); ref.append(tdir)
    tie = pad['sk'] == 1                                 # ties: one element each
    conn.append(np.column_stack([pad['si'][tie], pad['sj'][tie]]))
    dia.append(pad['sd'][tie]); kind.append(np.ones(tie.sum(), int))
    tv = unit(P[pad['sj'][tie]] - P[pad['si'][tie]])
    ref.append(np.where(np.abs(tv[:, 2:3]) < 0.9, EZ, EX) + 0 * tv)
    dg = pad['sk'] == 3                                  # diagonals (braced cell): one element each
    if dg.any():
        conn.append(np.column_stack([pad['si'][dg], pad['sj'][dg]]))
        dia.append(pad['sd'][dg]); kind.append(np.full(dg.sum(), 3))
        tv = unit(P[pad['sj'][dg]] - P[pad['si'][dg]])
        ref.append(np.where(np.abs(tv[:, 2:3]) < 0.9, EZ, EX) + 0 * tv)
    axg = np.zeros((na, nb, 3))
    axg[valid] = ax
    nweb = 0
    for lev in (0, N):                                   # skins: web strips between neighbouring feet
        for di, dj in ((1, 0), (0, 1)):
            a, b = nid[:na - di, :nb - dj, lev], nid[di:, dj:, lev]
            ok = (a >= 0) & (b >= 0)
            conn.append(np.column_stack([a[ok], b[ok]])); dia.append(np.zeros(ok.sum())); kind.append(np.full(ok.sum(), 2))
            ref.append(axg[:na - di, :nb - dj][ok])
            nweb += ok.sum()
    X, conn, dia, kind, ref = np.concatenate(X), np.concatenate(conn), np.concatenate(dia), np.concatenate(kind), np.concatenate(ref)
    sec = circ_sec(np.where(kind == 2, 1.0, dia), np.where(kind == 0, bore(dia, pad['cell']), 0.0))
    web = kind == 2                                     # web: width bw in the skin plane, thickness SKIN
    bw = max(pad['pitch'][0] * (1 - 2 * np.sqrt(HOLE_OPEN / np.pi)), WEB_MIN)
    sec['A'][web] = bw * SKIN
    sec['Iz'][web] = bw * SKIN ** 3 / 12                 # bending out of the skin plane (local y = skin normal)
    sec['Iy'][web] = SKIN * bw ** 3 / 12
    sec['J'][web] = bw * SKIN ** 3 * (1 / 3 - 0.21 * SKIN / bw * (1 - SKIN ** 4 / (12 * bw ** 4)))
    sec['cz'][web] = SKIN / 2
    sec['cy'][web] = bw / 2
    sec['circ'][web] = False
    fr = Frame(X, conn, sec, ref)
    fr.kind, fr.dia = kind, dia
    fr.feet, fr.heads, fr.ax = nid[..., 0][valid], nid[..., N][valid], ax
    fr.cell = pad['pitch'][0] ** 2                       # skin area served by one column, mm2
    fr.Hc = np.linalg.norm(P[fr.heads] - P[fr.feet], axis=1)
    return fr


def tdofs(nodes):
    return (np.asarray(nodes)[:, None] * 6 + np.arange(3)).ravel()


def fe_pad(pad):
    """The four load cases on one pad. Feet are held in translation (rigid headform), head-end
    freedoms depend on the load case. Returns numbers for the log and arrays for the figure."""
    fr = pad_frame(pad)
    X, feet, heads, ax = fr.X, fr.feet, fr.heads, fr.ax
    nh = len(heads)
    out = dict(n_nodes=len(X), n_elem=len(fr.conn), n_dof=fr.nd, n_col=nh)
    fix = tdofs(feet)
    # --- A. uniform through-thickness strain: normal modulus and the tier buckling load
    eps = 1e-3
    disp = -eps * fr.Hc[:, None] * ax
    pres, vals = np.r_[fix, tdofs(heads)], np.r_[np.zeros(len(fix)), disp.ravel()]
    u, Rr = fr.solve(pres, vals)
    Ureac = (Rr[tdofs(heads)] * disp.ravel()).sum()
    out['E_n'] = float(Ureac / (eps ** 2 * (fr.cell * fr.Hc).sum()))
    lam, mode = fr.buckle(u)
    fl, _ = fr.forces(u)
    col0 = np.flatnonzero(fr.kind == 0)
    Pcol = -fl[col0, 6].mean() * lam                      # mean column force at buckling, N
    dm, hm = fr.dia[col0].mean(), fr.Hc.mean() / N_TIERS
    out.update(buckle_strain=float(lam * eps), P_cr=float(Pcol), sig_cr_strut=float(Pcol / (np.pi * dm ** 2 / 4)),
               K_eff=float(np.pi * np.sqrt(E_S * np.pi * dm ** 4 / 64 / Pcol) / hm))
    # how the buckling mode moves the tie planes: sideways displacement of mid-height nodes vs heads
    out['mode'] = mode.reshape(-1, 6)[:, :3] / np.abs(mode.reshape(-1, 6)[:, :3]).max()
    # --- B. shear: the outer skin turns about the head centre by phi; feet fixed
    uc = unit(X[heads].mean(0))
    e1 = unit(pad['face'][1] - (pad['face'][1] @ uc) * uc)
    arot = np.cross(uc, e1)
    phi = 1e-3
    disp = phi * np.cross(arot, X[heads])
    disp -= (disp * ax).sum(1)[:, None] * ax             # keep it tangential: pure shear of the liner
    u, Rr = fr.solve(np.r_[fix, tdofs(heads)], np.r_[np.zeros(len(fix)), disp.ravel()])
    Ushear = (Rr[tdofs(heads)] * disp.ravel()).sum()
    gam = np.linalg.norm(disp, axis=1) / fr.Hc
    out['G'] = float(Ushear / (fr.cell * fr.Hc * gam ** 2).sum())
    # --- C. flat rigid anvil at the pad centre (the EN 1077 load case), displacement-controlled
    c = heads[np.argmin(np.linalg.norm(X[heads] - X[heads].mean(0), axis=1))]
    n0 = ax[np.flatnonzero(heads == c)[0]]
    z = (X[heads] - X[c]) @ n0                            # height of each head below the anvil plane (<= 0)
    delta = 0.5
    for _ in range(4):                                    # find the crush at which the patch first buckles
        on = z + delta > 0
        disp = -(delta + z[on])[:, None] * n0
        u, Rr = fr.solve(np.r_[fix, tdofs(heads[on])], np.r_[np.zeros(len(fix)), disp.ravel()])
        lam, modeC = fr.buckle(u)
        if abs(lam - 1) < 0.03:
            break
        delta *= lam
    fl, vm = fr.forces(u)
    out.update(anvil_buckle_delta=float(delta), anvil_buckle_vm=float(np.where(fr.kind != 2, vm, 0).max()))
    limit = 'elastic buckling'
    if out['anvil_buckle_vm'] > SIG_Y:                    # stocky struts yield before they buckle: back off to first yield
        limit = 'first yield'
        for _ in range(6):
            vmax = np.where(fr.kind != 2, vm, 0).max()
            if abs(vmax / SIG_Y - 1) < 0.01:
                break
            delta *= SIG_Y / vmax
            on = z + delta > 0
            disp = -(delta + z[on])[:, None] * n0
            u, Rr = fr.solve(np.r_[fix, tdofs(heads[on])], np.r_[np.zeros(len(fix)), disp.ravel()])
            fl, vm = fr.forces(u)
    out['anvil_limit'] = limit
    Fn = float(-(Rr[tdofs(heads[on])].reshape(-1, 3) @ n0).sum())
    im = int(np.argmax(np.where(fr.kind != 2, vm, 0)))    # struts only (columns, ties, diagonals), not skin webs
    xm = X[fr.conn[im]].mean(0)
    lev = float(((xm - X[feet]) @ n0)[np.argmin(np.linalg.norm(X[feet] - xm, axis=1))] / fr.Hc.mean())
    out.update(anvil_delta=float(delta), anvil_force=Fn, anvil_cols=int(on.sum()), anvil_lam=float(lam),
               vm_max=float(vm[im]), vm_max_kind=['column', 'tie', 'skin web', 'diagonal'][fr.kind[im]],
               vm_max_r=float(np.linalg.norm((xm - X[c]) - ((xm - X[c]) @ n0) * n0)), vm_max_level=lev,
               vm_skin_max=float(vm[fr.kind == 2].max()))
    figdata = dict(X=X, conn=fr.conn, kind=fr.kind, dia=fr.dia, vm=vm, u=u.reshape(-1, 6)[:, :3], feet=feet,
                   heads=heads, on=heads[on], n0=n0, c=X[c], im=im, mode=out.pop('mode'))
    # --- D. handling load: 100 N from a palm on a 30 mm patch, force-controlled
    near = heads[np.linalg.norm(X[heads] - X[c], axis=1) < PALM_R]
    f = np.zeros(fr.nd)
    f[tdofs(near)] = np.tile(-PALM_F / len(near) * n0, len(near))
    u, _ = fr.solve(fix, np.zeros(len(fix)), f)
    lamD, _ = fr.buckle(u)
    out.update(palm_vm=float(fr.forces(u)[1].max()), palm_buckle_factor=float(lamD), palm_cols=int(len(near)),
               palm_defl=float(-(u.reshape(-1, 6)[near, :3] @ n0).max()))
    return out, figdata


# =============================================================================
# 12. OPTIMISATION: sizes by SLSQP on the closed-form surrogate, corrected by the column model;
# architecture (tiers N, pitch p, tie diameter) by enumeration.
#   variables   x = [d_crown, d_front, d_rear, d_side, t_crown, t_front, t_rear, t_side]
#   minimise    J = sum_z w_z * a_z / A_LIMIT  +  LAM_M * mass / M_REF
#   subject to  g1  a_z(cold)          <= A_DESIGN            (EN 1077 limit with margin)
#               g2  crush_z(hot)       <= usable stroke        (no bottoming: STROKE x lock-up crush)
#               g3  d_z                >= D_MIN                (printable strut)
#               g6  p - d_z            >= GAP_MIN              (powder can leave)
#               g7  |t_i - t_j|        <= T_STEP, T_MIN <= t <= T_MAX
#               g8  STL faces per pad  <= FACE_LIMIT at the coarsest voxel that keeps a strut whole
# a_z and crush_z are the surrogate's values times correction factors; after every SLSQP run the
# column model is run at the result and the factors are reset to (truth / surrogate). Repeating
# that until nothing moves gives a design that satisfies the constraints in the TRUE model.
# =============================================================================
ZN = ['crown', 'front', 'rear', 'side']
T_ADJ = [(0, 1), (0, 2), (0, 3), (1, 3), (2, 3)]         # zones that share a seam


def design_mass(x, N, p, d_tie, Z, cell=TIED):
    m = 0.0
    for i, z in enumerate(ZN):
        g = lattice_numbers(x[i], x[4 + i], N, p, d_tie, cell)
        m += sum(Z[z]['area']) / p ** 2 * g['vol'] * DENSITY
    return m


def pad_faces(d, t, N, p, d_tie, area, cell=TIED):
    """STL faces of one pad at the coarsest safe voxel (3.2 faces per voxel^2 of surface, the
    constant calibrated on the first build). A tube wall and a gyroid sheet are sheets, so the skin
    rule sets their voxel; a diagonal is a strut, so the strut rule does."""
    if cell[0] == 'gyroid':
        vox = VOX_SKIN * min(SKIN, d)
    elif cell[0] == 'hollow':
        vox = min(VOX_K * d_tie, VOX_SKIN * min(SKIN, cell[1]))
    elif cell[0] == 'braced':
        vox = min(VOX_K * min(d, d_tie, cell[1]), VOX_SKIN * SKIN)
    else:
        vox = min(VOX_K * min(d, d_tie), VOX_SKIN * SKIN)
    return 3.2 * area / p ** 2 * lattice_numbers(d, t, N, p, d_tie, cell)['surf'] / vox ** 2


def powder_cons(d, t, N, p, d_tie, cell):
    """Powder-escape constraints that the bounds on d do not already hold (>= 0 when met): the
    braced cell's openings between diagonals, the gyroid's throat. Empty for tied and hollow (the
    gap between columns, and the bore, are bounds on d in optimise_arch)."""
    if cell[0] == 'braced':
        h = (t - SKIN) / N
        return [brace_window(d, cell[1], p, h, max(SKIN, d_tie) / 2) / GAP_MIN - 1]
    if cell[0] == 'gyroid':
        return [gyroid_throat(d, p) / GAP_MIN - 1]
    return []


def cons_names(cell=TIED):
    """Name of every entry of the constraint vector, in order (for the study's 'why it loses')."""
    per = ['cold peak g', 'hot crush', 'STL faces'] + (['powder'] if cell[0] in ('braced', 'gyroid') else [])
    return ['%s %s' % (z, c) for z in ZN for c in per] + ['thickness step'] * (2 * len(T_ADJ))


def surrogate_eval(x, N, p, d_tie, Z, corr, margin=0.0, cell=TIED):
    """Objective J and the list of constraint values (each must be >= 0) on the surrogate.
    margin tightens the two impact constraints (see optimise_arch)."""
    J, cons = 0.0, []
    for i, z in enumerate(ZN):
        d, t, R = x[i], x[4 + i], Z[z]['R']
        a_amb = zone_closed(d, t, N, p, d_tie, R, 'ambient', corr[z]['ambient'], cell)[0]
        a_cold = zone_closed(d, t, N, p, d_tie, R, 'cold', corr[z]['cold'], cell)[0]
        _, x_hot, g = zone_closed(d, t, N, p, d_tie, R, 'hot', corr[z]['hot'], cell)
        J += ZONE_W[z] * a_amb / A_LIMIT
        cons += [1 - a_cold / A_DESIGN - margin, 1 - x_hot / g['stroke'] - margin]
        cons += [1 - pad_faces(d, t, N, p, d_tie, ar, cell) / FACE_LIMIT for ar in Z[z]['area'][:1]]
        cons += powder_cons(d, t, N, p, d_tie, cell)
    cons += [1 - (x[4 + i] - x[4 + j]) / T_STEP for i, j in T_ADJ] + [1 + (x[4 + i] - x[4 + j]) / T_STEP for i, j in T_ADJ]
    return J + LAM_M * design_mass(x, N, p, d_tie, Z, cell) / M_REF, np.array(cons)


def true_eval(x, N, p, d_tie, Z, full=False, cell=TIED):
    """The same objective and constraints from the column model, plus the per-zone table."""
    J, cons, tab = 0.0, [], {}
    for i, z in enumerate(ZN):
        d, t = x[i], x[4 + i]
        r = zone_true(d, t, N, p, d_tie, Z[z]['R'], full=full, cell=cell)
        r.update(d=float(d), t=float(t), R=Z[z]['R'], faces=[pad_faces(d, t, N, p, d_tie, ar, cell) for ar in Z[z]['area']],
                 mass=sum(Z[z]['area']) / p ** 2 * r['vol'] * DENSITY)
        tab[z] = r
        J += ZONE_W[z] * r['ambient']['a'] / A_LIMIT
        cons += [1 - r['cold']['a'] / A_DESIGN, 1 - r['hot']['x'] / r['stroke'], 1 - max(r['faces']) / FACE_LIMIT]
        cons += powder_cons(d, t, N, p, d_tie, cell)
    cons += [1 - (x[4 + i] - x[4 + j]) / T_STEP for i, j in T_ADJ] + [1 + (x[4 + i] - x[4 + j]) / T_STEP for i, j in T_ADJ]
    mass = design_mass(x, N, p, d_tie, Z, cell)
    return J + LAM_M * mass / M_REF, np.array(cons), tab, mass


def d_bounds(p, cell=TIED):
    """Bounds on the zone variable d: the printable strut and the powder gap between columns; a
    tube's bore must also take GAP_MIN (L06b p9), with its wall at CELL_E >= D_MIN; a gyroid's d is
    its wall, from the thinnest printable wall up to 30% of the cell (the end of its table)."""
    if cell[0] == 'gyroid':
        return D_MIN, 0.30 * p
    if cell[0] == 'hollow':
        return 2 * cell[1] + GAP_MIN, p - GAP_MIN
    return D_MIN, p - GAP_MIN


def optimise_arch(N, p, d_tie, Z, x0=None, log=None, cell=TIED):
    """Size one architecture. Returns the result dict with the full iteration history."""
    dlo, dhi = d_bounds(p, cell)
    lo = np.r_[np.full(4, dlo), np.full(4, T_MIN)]
    hi = np.r_[np.full(4, dhi), np.full(4, T_MAX)]
    d0 = 0.1 * p if cell[0] == 'gyroid' else 0.4 * p
    x = np.clip(np.r_[np.full(4, d0), np.full(4, T_MAX - 2.0)] if x0 is None else x0, lo, hi)
    corr = {z: {T: (1.0, 1.0) for T in TEMP_FACTOR} for z in ZN}
    hist, Jprev, margin = [], None, 0.0
    for outer in range(MAX_OUTER):
        steps = []
        fun = lambda v: surrogate_eval(v, N, p, d_tie, Z, corr, margin, cell)[0]
        con = lambda v: surrogate_eval(v, N, p, d_tie, Z, corr, margin, cell)[1]
        cb = lambda v: steps.append((float(fun(v)), float(-con(v).min())))
        cb(x)
        r = minimize(fun, x, method='SLSQP', bounds=list(zip(lo, hi)), constraints=[dict(type='ineq', fun=con)],
                     callback=cb, options=dict(maxiter=120, ftol=1e-7))
        x = np.clip(r.x, lo, hi)
        Jt, ct, tab, mass = true_eval(x, N, p, d_tie, Z, cell=cell)
        hist.append(dict(outer=outer, steps=steps, J_true=float(Jt), viol_true=float(-ct.min()), x=x.tolist()))
        # reset the corrections so the surrogate equals the column model at this design
        for i, z in enumerate(ZN):
            for T in TEMP_FACTOR:
                a0, x0_, _ = zone_closed(x[i], x[4 + i], N, p, d_tie, Z[z]['R'], T, cell=cell)
                corr[z][T] = (tab[z][T]['x'] / x0_, tab[z][T]['a'] / a0)
        if log:
            log('    N=%d p=%.0f tie=%.1f outer %d: J %.4f, worst constraint %+.3f, mass %.0f g' % (N, p, d_tie, outer, Jt, -ct.min(), mass))
        if Jprev is not None and abs(Jt - Jprev) < CONV_TOL * abs(Jt) and -ct.min() < 5e-3:
            break
        Jprev = Jt
        # The optimum sits ON the impact constraints, so a corrected surrogate lands a hair either
        # side of them. Whatever the column model says is still violated is added as a margin.
        if outer >= 2:                                   # (the first passes are still finding the corrections)
            margin += max(-ct.min(), 0.0)
    return dict(N=N, p=p, d_tie=d_tie, x=x, J=float(Jt), viol=float(-ct.min()), mass=float(mass), tab=tab, hist=hist,
                feasible=bool(-ct.min() < 1e-2), corr=corr, cons=ct)


def round_design(res, Z, cell=TIED):
    """Post-processing of the optimiser's answer: diameters UP to the next 0.05 mm and thicknesses
    UP to the next 0.5 mm (numbers a build sheet can carry; up is the safe side for bottoming),
    then every constraint is checked again in the column model."""
    x = np.r_[np.ceil(res['x'][:4] / 0.05 - 1e-6) * 0.05, np.minimum(np.ceil(res['x'][4:] / 0.5 - 1e-6) * 0.5, T_MAX)]
    Jt, ct, tab, mass = true_eval(x, res['N'], res['p'], res['d_tie'], Z, full=True, cell=cell)
    return dict(res, x=x, J=float(Jt), viol=float(-ct.min()), mass=float(mass), tab=tab, feasible=bool(-ct.min() < 1e-2), cons=ct)


# =============================================================================
# 13. OBLIQUE IMPACT: does the lattice cut the twisting force on the head?
# Plane model. The head (mass, inertia) hits a flat anvil at 45 deg. The shell is light, so it is
# taken as massless: it sticks to the anvil unless the liner pushes it harder than friction
# allows. The liner patch stores W(delta, s) = (2 pi R / p^2) * integral over the contact circle
# of the column energy, where s is the slip of the head surface relative to the shell. Normal
# force = dW/d(delta); tangential force on the head = -dW/ds. The reference is the same head in
# a helmet whose liner does not shear (bonded foam): the tangential force is then friction at
# the anvil. The output is the ratio of peak angular accelerations. It is a model, not a test.
# =============================================================================
def oblique(col, R, mu=None):
    if not hasattr(col, 'tab_'):                         # the energy table depends on the cell, not on friction
        col.tab_ = col.table()
    us, ss, Pi = col.tab_
    k = 2 * np.pi * R / col.p ** 2
    C = np.vstack([cumtrapz0(Pi[:, j], us) for j in range(len(ss))]).T      # integral over the contact circle
    sW = RectBivariateSpline(us, ss, k * C, kx=3, ky=3)                     # patch energy, N.mm
    mu = MU_ANVIL if mu is None else mu
    Fn = lambda de, s: max(float(sW(de, s, dx=1)[0, 0]), 0.0)              # N
    Ft = lambda de, s: -float(sW(de, s, dy=1)[0, 0])                       # N on the head, + = along its travel
    vn = vt = V_IMP * np.sqrt(0.5)                                          # m/s
    Ro = R_HEAD + 1e-3 * col.Hc      # the shell has no mass, so the anvil's force reaches the head along its
    dt = 1e-5                        # own line of action: lever arm = shell radius, for both helmets
    de = s = om = 0.0
    vh = vt
    peak = dict(alpha=0.0, Fn=0.0, Ft=0.0, s=0.0)
    hist = []
    for step in range(4000):
        if de >= us[-1] or s >= ss[-1]:
            peak['out_of_table'] = True
            break
        N_, T_ = Fn(de, s), Ft(de, s)
        if abs(T_) > mu * N_ + 1e-9:                     # shell slips on the anvil: slip stops growing
            T_ = np.sign(T_) * mu * N_
            sdot = 0.0
        else:
            sdot = (vh + om * Ro) * 1e3                  # shell stuck: slip follows the head's motion, mm/s
        alpha = T_ * Ro / I_HEAD
        hist.append((step * dt, de, s, N_, T_, alpha))
        peak.update(alpha=max(peak['alpha'], abs(alpha)), Fn=max(peak['Fn'], N_), Ft=max(peak['Ft'], abs(T_)), s=max(peak['s'], s))
        vn -= N_ / M_HEAD * dt
        vh += T_ / M_HEAD * dt
        om += alpha * dt
        de += vn * 1e3 * dt
        s = max(s + sdot * dt, 0.0)
        if vn <= 0:
            break
    # reference: no shear in the liner, friction at the anvil acts on the head at the shell radius
    h = np.array(hist)
    vref, oref, aref = vt, 0.0, 0.0
    for N_ in h[:, 3]:
        slip = vref + oref * Ro
        T_ = -mu * N_ * np.tanh(slip / 0.05)
        aref = max(aref, abs(T_ * Ro / I_HEAD))
        vref += T_ / M_HEAD * dt
        oref += T_ * Ro / I_HEAD * dt
    peak.update(alpha_ref=aref, ratio=peak['alpha'] / max(aref, 1e-9), omega=abs(om), omega_ref=abs(oref),
                T_over_N=float(np.abs(h[:, 4]).max() / max(h[:, 3].max(), 1e-9)), hist=h)
    return peak


# =============================================================================
# 14. ANALYSIS DRIVER: verification -> preliminary design -> optimisation -> FE -> drop and
# oblique models. Writes out/analysis.json (numbers) and out/analysis_fig.npz (arrays for the
# figures). The lattice values in the parameter block at the top of this file are this
# function's answer; it prints them again at the end so the two can be compared.
# =============================================================================
PRELIM = dict(N=3, p=5.0, d_tie=0.8, x=np.array([1.03, 0.90, 0.89, 1.04, 22.7, 26.6, 26.6, 20.7]))
# ^ the first-pass design (hand model): the starting point of the iteration.


def apply_design(des):
    """Make a design the current one: the generator, FE and STL export all read these globals."""
    g, x = globals(), np.asarray(des['x'], float)
    g.update(N_TIERS=int(des['N']), PITCH=float(des['p']), D_TIE=float(des['d_tie']),
             ZONE_D=[float(v) for v in x[[0, 1, 2, 3, 3]]], ZONE_T=[float(v) for v in x[[4, 5, 6, 7, 7]]],
             CELL=des.get('cell', 'tied'), CELL_E=float(des.get('e', 0.0)))


def current_design():
    return dict(N=N_TIERS, p=PITCH, d_tie=D_TIE, x=np.r_[ZONE_D[:4], ZONE_T[:4]], cell=CELL, e=CELL_E)


def _arch_job(job):
    """One architecture, sized (pool worker)."""
    N, p, d_tie, Z, x0 = job
    try:
        r = optimise_arch(N, p, d_tie, Z, x0)
        r['J_total'] = r['J']
        return r
    except Exception as e:                               # an architecture that cannot be sized is reported, not hidden
        return dict(N=N, p=p, d_tie=d_tie, feasible=False, J=float('inf'), J_total=float('inf'), viol=float('inf'),
                    mass=float('nan'), error=repr(e), hist=[], x=np.asarray(x0, float))


def drop_history(us, W, p, R, mass=None, v=None):
    """Acceleration against time for the loading half of the drop, from the crush curve."""
    mass, v = (M_HEAD if mass is None else mass), (V_IMP if v is None else v)
    F = 2 * np.pi * R * W / p ** 2
    E = cumtrapz0(F, us) * 1e-3
    ok = E < 0.5 * mass * v * v
    n = int(ok.sum())
    vel = np.sqrt(np.maximum(v * v - 2 * E[:n] / mass, 1e-6))
    t = cumtrapz0(1 / vel, us[:n] * 1e-3)
    return t * 1e3, F[:n] / mass / G_ACC, us[:n]


def repair_design(final, Z, cell=TIED, apply=True):
    """Repair after rounding: if rounding or the new radii broke a limit, a zone that bottoms gets a
    stiffer column (d + 0.05 mm) and a zone that is too harsh a thicker liner (t + 0.5 mm), up to 8
    times. Changes final['x'] in place; apply=True also makes each step the current design (the
    analysis driver needs that; the cell study does not)."""
    Jf, cf, tabf, mf = true_eval(final['x'], final['N'], final['p'], final['d_tie'], Z, full=True, cell=cell)
    dhi = d_bounds(final['p'], cell)[1]
    for step in range(8):
        bad = [i for i, z in enumerate(ZN) if tabf[z]['hot']['x'] > tabf[z]['stroke'] or tabf[z]['cold']['a'] > A_DESIGN]
        if not bad:
            break
        for i in bad:                                     # bottoming -> stiffer column; too harsh -> thicker liner
            z = ZN[i]
            if tabf[z]['hot']['x'] > tabf[z]['stroke']:
                final['x'][i] = min(final['x'][i] + 0.05, dhi)
            else:
                final['x'][4 + i] = min(final['x'][4 + i] + 0.5, T_MAX)
        if apply:
            apply_design(final)
        Jf, cf, tabf, mf = true_eval(final['x'], final['N'], final['p'], final['d_tie'], Z, full=True, cell=cell)
    return Jf, cf, tabf, mf, step


def _set_globals(values):
    """Pool initialiser: a worker started by spawn or forkserver re-imports this file, so it is
    handed the load case main() chose (a forked worker has it already; this is then a no-op)."""
    globals().update(values)


def analysis(quick=False, jobs=None, head_lines=()):
    os.makedirs(OUT_DIR, exist_ok=True)
    t0 = time.time()
    lines = list(head_lines)
    def log(s=''):
        print(s, flush=True)
        lines.append(s)
    S, FIG = {}, {}
    S['m_head'], S['head_scan'] = M_HEAD, (None if HEAD_SCAN_PATH is None else os.path.basename(HEAD_SCAN_PATH))
    file_design = current_design()
    # ---- 1. solver checks -------------------------------------------------------------------
    S['verify'] = v = fe_verify()
    log('CHECKS  cantilever deflection %+.2f%%, clamped Euler load %+.2f%%, bar-chain sway load %+.2f%% (all vs closed form)'
        % (100 * v['cantilever_err'], 100 * v['euler_fixed_err'], 100 * v['chain_sway_err']))
    assert max(abs(e) for e in v.values()) < 0.02, 'solver verification failed'
    # ---- 2. zones from the geometry ------------------------------------------------------------
    TB = build_tables()
    pads = [build_pad(TB, k) for k in range(5)]
    Z = zone_setup(TB, pads)
    S['zones'] = {z: dict(R=Z[z]['R'], area=Z[z]['area']) for z in ZN}
    log('ZONES   ' + '; '.join('%s R %.0f mm, area %.0f mm2' % (z, Z[z]['R'], sum(Z[z]['area'])) for z in ZN))
    log('LOAD    %.1f kg headform at %.2f m/s (%.1f J), flat rigid anvil; limit %.0f g, design value %.0f g' %
        (M_HEAD, V_IMP, 0.5 * M_HEAD * V_IMP ** 2, A_LIMIT, A_DESIGN))
    # ---- 3. preliminary design in the true model -------------------------------------------------
    Jp, cp, tabp, mp = true_eval(PRELIM['x'], PRELIM['N'], PRELIM['p'], PRELIM['d_tie'], Z, full=True)
    S['prelim'] = dict(J=Jp, viol=float(-cp.min()), mass=mp, tab=strip(tabp), N=PRELIM['N'], p=PRELIM['p'], d_tie=PRELIM['d_tie'],
                       x=PRELIM['x'].tolist())
    log('\nPRELIMINARY DESIGN (first-pass hand model): N=3, p=5, tie 0.8, liner %.0f g' % mp)
    zone_table(log, tabp)
    log('  -> worst constraint %+.2f (positive = violated). The hand model assumed sig_mean = 0.5*rho_c*sig_y.' % -cp.min())
    FIG['prelim_rear_u'], FIG['prelim_rear_W'], FIG['prelim_rear_P'] = (tabp['rear']['ambient'][k] for k in ('us', 'W', 'P'))
    # ---- 4. architecture sweep -------------------------------------------------------------------
    archs = [(N, p, dt) for N in ARCH_N for p in ARCH_P for dt in ARCH_TIE]
    if quick:
        archs = [(file_design['N'], file_design['p'], file_design['d_tie'])]
    log('\nOPTIMISATION  %d architectures (tiers x pitch x tie diameter), SLSQP on the corrected surrogate' % len(archs))
    todo = [(N, p, dt, Z, None) for N, p, dt in archs]
    try:
        import multiprocessing as mp_
        nproc = jobs or min(len(todo), max(1, (os.cpu_count() or 2) - 1))
        if nproc > 1:
            with mp_.Pool(nproc, initializer=_set_globals, initargs=(dict(M_HEAD=M_HEAD),)) as pool:
                res = pool.map(_arch_job, todo, chunksize=1)
        else:
            res = [_arch_job(j) for j in todo]
    except (ImportError, OSError):
        res = [_arch_job(j) for j in todo]
    log('   N    p  tie |  d crown/front/rear/side   |  t crown/front/rear/side  | mass g |    J   | worst g | ok')
    for r in res:
        if 'error' in r:
            log('  %2d %4.1f %4.1f | failed: %s' % (r['N'], r['p'], r['d_tie'], r['error']))
            continue
        x = r['x']
        log('  %2d %4.1f %4.1f | %5.2f %5.2f %5.2f %5.2f | %5.1f %5.1f %5.1f %5.1f | %6.0f | %6.4f | %+7.3f | %s' %
            (r['N'], r['p'], r['d_tie'], x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7], r['mass'], r['J'], r['viol'],
             'yes' if r['feasible'] else 'NO'))
    S['sweep'] = [dict(N=r['N'], p=r['p'], d_tie=r['d_tie'], x=np.asarray(r['x']).tolist(), mass=r['mass'], J=r['J'], viol=r['viol'],
                       feasible=r['feasible'], J_total=r['J_total'],
                       outer_iterations=len(r['hist'])) for r in res]
    feas = [r for r in res if r['feasible']]
    assert feas, 'no feasible architecture: widen the sweep or relax a limit'
    # ---- 5. post-process, re-verify on regenerated geometry ---------------------------------------
    # Candidates in order of J. Each is rounded and handed to the generator, whose build-rule
    # checks see the REAL pitch on the curved pads; the first one it accepts is the design.
    Z0, S['rejected'] = Z, []
    for best in sorted(feas, key=lambda r: r['J_total']):
        final = round_design(best, Z0)
        apply_design(final)
        try:
            TB = build_tables()
            pads = [build_pad(TB, k) for k in range(5)]
        except AssertionError as e:
            S['rejected'].append(dict(N=best['N'], p=best['p'], d_tie=best['d_tie'], J=best['J_total'], reason=str(e)))
            log('  N=%d, p=%.1f, tie %.1f (J %.4f) rejected by the generator: %s' % (best['N'], best['p'], best['d_tie'], best['J_total'], e))
            continue
        break
    else:
        raise AssertionError('no feasible architecture passes the build rules')
    log('  chosen: N=%d, p=%.1f mm, tie %.1f mm (J %.4f)' % (best['N'], best['p'], best['d_tie'], best['J_total']))
    S['history'] = best['hist']
    Z = zone_setup(TB, pads)                              # radii and areas of the FINAL geometry
    Jf, cf, tabf, mf, step = repair_design(final, Z)
    final.update(J=float(Jf), viol=float(-cf.min()), mass=float(mf), tab=tabf)
    log('\nFINAL DESIGN after rounding and re-check on the regenerated geometry (%d repair steps): N=%d, p=%.1f, tie %.1f, liner %.0f g'
        % (step, final['N'], final['p'], final['d_tie'], mf))
    zone_table(log, tabf)
    log('  worst constraint %+.3f (<= 0 means every limit is met in the column model)' % -cf.min())
    S['final'] = dict(N=final['N'], p=final['p'], d_tie=final['d_tie'], x=np.asarray(final['x']).tolist(), J=final['J'],
                      viol=final['viol'], mass=mf, tab=strip(tabf), zones={z: dict(R=Z[z]['R'], area=Z[z]['area']) for z in ZN})
    for z in ZN:
        for T in TEMP_FACTOR:
            r = tabf[z][T]
            FIG['%s_%s_u' % (z, T)], FIG['%s_%s_W' % (z, T)], FIG['%s_%s_P' % (z, T)] = r['us'], r['W'], r['P']
            FIG['%s_%s_t' % (z, T)], FIG['%s_%s_a' % (z, T)], _ = drop_history(r['us'], r['W'], final['p'], Z[z]['R'])
    # ---- 6. EPS baseline (Mills cap model, constant plateau) and off-design speeds ------------------
    S['eps'] = {}
    for z in ZN:
        us = np.linspace(0, 0.9 * (final['tab'][z]['t']), 200)
        r = cap_impact(us, SIG_EPS * us * final['p'] ** 2, final['p'], Z[z]['R'], M_HEAD, V_IMP, 0.9 * 0.85 * final['tab'][z]['t'])
        S['eps'][z] = dict(a=r['a'], x=r['x'])
    us, W = tabf['rear']['ambient']['us'], tabf['rear']['ambient']['W']
    S['speeds'] = []
    for vi in (2.0, 3.0, 4.0, V_IMP, 6.1):
        rl = cap_impact(us, W, final['p'], Z['rear']['R'], M_HEAD, vi, tabf['rear']['stroke'])
        ue = np.linspace(0, 40, 400)
        re_ = cap_impact(ue, SIG_EPS * ue * final['p'] ** 2, final['p'], Z['rear']['R'], M_HEAD, vi, 99)
        S['speeds'].append(dict(v=vi, lattice=rl['a'], eps=re_['a'], bottomed=rl['bottomed']))
    ue = np.linspace(0, 30, 300)
    FIG['eps_rear_t'], FIG['eps_rear_a'], _ = drop_history(ue, SIG_EPS * ue * final['p'] ** 2, final['p'], Z['rear']['R'])
    log('\nEPS BASELINE (plateau %.1f MPa, ASSUMED) at the same sites: ' % SIG_EPS + ', '.join('%s %.0f g' % (z, S['eps'][z]['a']) for z in ZN))
    log('REAR ZONE, other speeds (lattice / EPS, g): ' + ', '.join('%.1f m/s %.0f/%.0f' % (r['v'], r['lattice'], r['eps']) for r in S['speeds']))
    # other headform masses on the same liner: why a liner tuned to one head beats one tuned to a size range
    S['headforms'] = {k: cap_impact(us, W, final['p'], Z['rear']['R'], m, V_IMP, tabf['rear']['stroke']) for k, m in HEADFORMS.items()}
    log('REAR ZONE, other headforms on this liner: ' + ', '.join('%s %.1f kg %.0f g%s' % (k, HEADFORMS[k], r['a'], ' BOTTOMS' if r['bottomed'] else '')
                                                               for k, r in S['headforms'].items()))
    # ---- 7. oblique model, final rear zone ----------------------------------------------------------
    col = Column(final['x'][2], final['x'][6] - SKIN, final['N'], final['p'], final['d_tie'], SIG_Y)
    S['oblique'] = {}
    for mu in (0.15, MU_ANVIL, 0.5):
        ob = oblique(col, Z['rear']['R'], mu)
        if mu == MU_ANVIL:
            FIG['obl_hist'] = ob['hist']
        ob.pop('hist')
        S['oblique']['mu_%.2f' % mu] = ob
        log('OBLIQUE 45 deg, %.2f m/s, anvil friction %.2f: peak angular accel %.0f rad/s2 (lattice) vs %.0f (no-shear liner) = %.2f; '
            'peak |T|/N %.2f; slip %.1f mm' % (V_IMP, mu, ob['alpha'], ob['alpha_ref'], ob['ratio'], ob['T_over_N'], ob['s']))
    us_, ss_, Pi_ = col.table()
    FIG['tab_u'], FIG['tab_s'], FIG['tab_Pi'] = us_, ss_, Pi_
    # ---- 8. sensitivity of the sizing to the weights -------------------------------------------------
    S['sensitivity'] = []
    g = globals()
    base_w, base_m = dict(ZONE_W), LAM_M
    for label, wmod, mmod in (('mass weight x0.5', None, 0.5), ('mass weight x1.5', None, 1.5),
                              ('rear weight x1.5', ('rear', 1.5), 1.0), ('rear weight x0.5', ('rear', 0.5), 1.0)):
        w = dict(base_w)
        if wmod:
            w[wmod[0]] *= wmod[1]
            tot = sum(w.values())
            w = {k: v_ / tot for k, v_ in w.items()}
        g.update(ZONE_W=w, LAM_M=base_m * mmod)
        r = optimise_arch(final['N'], final['p'], final['d_tie'], Z, np.asarray(best['x']))
        S['sensitivity'].append(dict(case=label, x=np.asarray(r['x']).tolist(), mass=r['mass'],
                                     dx_max=float(np.abs(np.asarray(r['x']) - best['x']).max())))
        log('SENSITIVITY %-18s -> d %s, t %s, liner %.0f g' % (label, np.round(r['x'][:4], 2), np.round(r['x'][4:], 1), r['mass']))
    g.update(ZONE_W=base_w, LAM_M=base_m)
    # ---- 9. beam FE of the rear pad, final and preliminary -------------------------------------------
    fe, fd = fe_pad(pads[2])
    S['fe_final'] = fe
    FIG.update({'fe_' + k: v_ for k, v_ in fd.items()})
    log('\nBEAM FE, rear pad, FINAL design: %d nodes, %d elements, %d freedoms, %d columns' % (fe['n_nodes'], fe['n_elem'], fe['n_dof'], fe['n_col']))
    fe_report(log, fe, final['x'][2], (final['x'][6] - SKIN) / final['N'], final['p'])
    apply_design(PRELIM)
    TBp = build_tables()
    fep, _ = fe_pad(build_pad(TBp, 2))
    S['fe_prelim'] = fep
    log('BEAM FE, rear pad, PRELIMINARY design:')
    fe_report(log, fep, PRELIM['x'][2], (PRELIM['x'][6] - SKIN) / PRELIM['N'], PRELIM['p'])
    apply_design(final)
    # ---- 10. the answer, and whether this file already carries it --------------------------------------
    x = final['x']
    log('\nPARAMETER BLOCK VALUES from this run:')
    log('  ZONE_T = [%s]' % ', '.join('%.1f' % v_ for v_ in x[[4, 5, 6, 7, 7]]))
    log('  ZONE_D = [%s]' % ', '.join('%.2f' % v_ for v_ in x[[0, 1, 2, 3, 3]]))
    log('  PITCH = %.1f ; N_TIERS = %d ; D_TIE = %.1f' % (final['p'], final['N'], final['d_tie']))
    same = (file_design['N'] == final['N'] and abs(file_design['p'] - final['p']) < 1e-9 and abs(file_design['d_tie'] - final['d_tie']) < 1e-9
            and np.allclose(file_design['x'], x, atol=1e-6))
    S['file_matches_optimum'] = bool(same)
    log('  the parameter block of this file %s these values' % ('ALREADY HOLDS' if same else 'DOES NOT YET HOLD'))
    S['seconds'] = time.time() - t0
    log('analysis run time %.0f s' % S['seconds'])
    with open(os.path.join(OUT_DIR, 'analysis.json'), 'w') as f:
        json.dump(S, f, indent=1, default=jsonable)
    np.savez_compressed(os.path.join(OUT_DIR, 'analysis_fig.npz'), **FIG)
    with open(os.path.join(OUT_DIR, 'analysis_log.txt'), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    return 0


# =============================================================================
# 14b. CELL STUDY: is there a cell that makes the liner lighter, or that does
# something for rotation, where the tied columns do neither?        (python helmet.py --cells)
# Every cell in CELL_STUDY is sized by the SAME optimiser (section 12) against the SAME constraints
# as the design: cold peak <= A_DESIGN, hot crush <= STROKE x lock-up, D_MIN, GAP_MIN (as a bore, a
# window between diagonals or a gyroid throat), the thickness rules and the STL face cap. The best of
# each cell (lowest J among the feasible, else the least infeasible) is rounded, checked again,
# given to the generator (strut cells: the build rules on the real, uneven pitch), and run through
# the drop, oblique and FE models like the design. A second sizing with the face cap lifted shows
# what each cell would weigh if the file size did not bind. Then L05 p23's metrics per cell (stiffness,
# peak initial force, plateau stress, energy absorbed per gram) and the EPS baseline's energy per gram.
# Adoption rule (applied by hand to the parameter block, after reading the log): a cell replaces the
# tied columns only if it meets every constraint and beats them on mass or rotation without losing on
# the other or on peak g.
# =============================================================================
def _cell_job(job):
    """One cell architecture, sized (pool worker). cap False lifts the STL face cap for this job."""
    cell, e, N, p, dt, Z, cap = job
    g = globals()
    keep = g['FACE_LIMIT']
    try:
        if not cap:
            g['FACE_LIMIT'] = 1e12
        r = optimise_arch(N, p, dt, Z, cell=(cell, e))
    except Exception as ex:                              # reported, not hidden
        r = dict(N=N, p=p, d_tie=dt, feasible=False, J=float('inf'), viol=float('inf'), mass=float('nan'),
                 error=repr(ex), hist=[], x=np.full(8, np.nan), cons=None, tab=None)
    finally:
        g['FACE_LIMIT'] = keep
    r.update(cell=cell, e=e, cap=cap, faces=(max(max(t['faces']) for t in r['tab'].values()) if r.get('tab') else float('nan')))
    r.pop('corr', None)
    return r


def l05_metrics(cell, d, t, N, p, d_tie):
    """L05 p23's crashworthiness metrics of one zone's cell at 20 C, from its crush curve: initial
    stiffness, peak initial force (as a stress: the first maximum of the force), plateau stress (the
    mean up to the usable stroke) and energy absorbed per gram of liner (skins included) to the
    usable stroke. Also returns the curve itself for the figure."""
    g = lattice_numbers(d, t, N, p, d_tie, cell)
    col = cell_model(cell, d, g['Hc'], N, p, d_tie, SIG_Y)
    us, W, P = col.crush()
    sig = P / p ** 2
    k = int(np.argmax(np.r_[np.diff(P) < 0, True]))      # first point after which the force drops
    W_s = float(np.interp(g['stroke'], us, W))
    peak = k < len(P) - 1                                 # a flat plateau (the gyroid model) has no initial peak
    return dict(E_init=float(sig[1] / us[1] * (g['Hc'] - SKIN)), sig_first_peak=float(sig[k]) if peak else None,
                u_first_peak=float(us[k]) if peak else None,
                sig_plateau=W_s / g['stroke'] / p ** 2, stroke=float(g['stroke']), rho=float(g['rho']),
                sea=W_s * 1e-3 / (g['vol'] * DENSITY), us=us, sig=sig)


def l05_text(m):
    pk = ('peak initial stress %.2f MPa at %.2f mm' % (m['sig_first_peak'], m['u_first_peak']) if m['sig_first_peak'] is not None
          else 'no initial peak (flat plateau by construction)')
    return ('initial stiffness %.1f MPa, %s, plateau %.2f MPa, energy to the usable stroke %.2f J/g (relative density %.3f)' %
            (m['E_init'], pk, m['sig_plateau'], m['sea'], m['rho']))


def cell_study(jobs=None):
    os.makedirs(OUT_DIR, exist_ok=True)
    t0 = time.time()
    lines = []
    def log(s=''):
        print(s, flush=True)
        lines.append(s)
    S, FIG = dict(cells={}, runs=[]), {}
    ref = current_design()
    TB = build_tables()
    pads = [build_pad(TB, k) for k in range(5)]
    Z = zone_setup(TB, pads)
    log('CELL STUDY  load %.1f kg at %.2f m/s; limits: cold peak %.0f g, hot crush %.2f x lock-up, struts and walls >= %.1f mm, '
        'powder >= %.1f mm, faces <= %.1f M per pad' % (M_HEAD, V_IMP, A_DESIGN, STROKE, D_MIN, GAP_MIN, FACE_LIMIT / 1e6))
    gt = gyroid_table()
    log('GYROID TABLE (wall/cell -> relative density, throat/cell): ' + ', '.join(
        '%.2f -> %.3f, %.2f' % (s_, r_, q_) for s_, r_, q_ in zip(gt['s'][::2], gt['rho'][::2], gt['throat'][::2])))
    # ---- 1. the design itself, the reference every cell is measured against ----
    Jr, cr, tabr, mr = true_eval(ref['x'], ref['N'], ref['p'], ref['d_tie'], Z, full=True, cell=(ref['cell'], ref['e']))
    log('\nREFERENCE: the design in the parameter block (tied, N=%d, p=%.1f, tie %.1f), liner %.0f g, J %.4f, worst constraint %+.3f'
        % (ref['N'], ref['p'], ref['d_tie'], mr, Jr, -cr.min()))
    zone_table(log, tabr)
    # the homogenised plateau form, checked where the column model gives the answer (the tied cell)
    chk = {z: C_PLAT * SIG_Y * tabr[z]['rho'] ** 1.5 / tabr[z]['sig_mean'] for z in ZN}
    S['plateau_check'] = chk
    log('PLATEAU FORM CHECK on the tied cell: C_PLAT x sig_y x rho^1.5 / column-model mean crush stress = ' +
        ', '.join('%s %.2f' % (z, v) for z, v in chk.items()))
    colr = cell_model((ref['cell'], ref['e']), ref['x'][2], ref['x'][6] - SKIN, ref['N'], ref['p'], ref['d_tie'], SIG_Y)
    oref = {}
    for mu in (0.15, MU_ANVIL, 0.5):
        ob = oblique(colr, Z['rear']['R'], mu)
        ob.pop('hist')
        oref['mu_%.2f' % mu] = ob
    m5r = l05_metrics((ref['cell'], ref['e']), ref['x'][2], ref['x'][6], ref['N'], ref['p'], ref['d_tie'])
    m5r.pop('us'), m5r.pop('sig')
    log('REFERENCE oblique, rear zone: ratio to the no-shear liner %s at friction 0.15 / 0.30 / 0.50' %
        ' / '.join('%.2f' % oref[k_]['ratio'] for k_ in sorted(oref)))
    log('REFERENCE L05 p23, rear zone at 20 C: ' + l05_text(m5r))
    # ---- 2. size every cell, with the face cap and without it ----
    todo = [(c, e, N, p, dt, Z, cap) for cap in (True, False) for c, e, N, p, dt in CELL_STUDY]
    log('\nSIZING  %d cell architectures x (face cap on, face cap lifted), the same SLSQP + column-model loop as the design' % len(CELL_STUDY))
    try:
        import multiprocessing as mp_
        nproc = jobs or min(len(todo), max(1, (os.cpu_count() or 2) - 1))
        with mp_.Pool(nproc, initializer=_set_globals, initargs=(dict(M_HEAD=M_HEAD),)) as pool:
            res = pool.map(_cell_job, todo, chunksize=1)
    except (ImportError, OSError):
        res = [_cell_job(j) for j in todo]
    log('  cell     e    N    p  tie cap |  d crown/front/rear/side   |  t crown/front/rear/side  | mass g |    J   | worst  | faces M | binding constraint')
    for r in res:
        if 'error' in r:
            log('  %-6s %4.1f %2d %4.1f %4.1f %-3s | failed: %s' % (r['cell'], r['e'], r['N'], r['p'], r['d_tie'], 'on' if r['cap'] else 'off', r['error']))
            S['runs'].append(dict(cell=r['cell'], e=r['e'], N=r['N'], p=r['p'], d_tie=r['d_tie'], cap=r['cap'], error=r['error']))
            continue
        x, names = r['x'], cons_names((r['cell'], r['e']))
        k = int(np.argmin(r['cons']))
        r['binding'] = '%s %+.3f' % (names[k], -r['cons'][k])
        log('  %-6s %4.1f %2d %4.1f %4.1f %-3s | %5.2f %5.2f %5.2f %5.2f | %5.1f %5.1f %5.1f %5.1f | %6.0f | %6.4f | %+6.3f | %7.2f | %s' %
            (r['cell'], r['e'], r['N'], r['p'], r['d_tie'], 'on' if r['cap'] else 'off', *x, r['mass'], r['J'], r['viol'],
             r['faces'] / 1e6, r['binding']))
        S['runs'].append(dict(cell=r['cell'], e=r['e'], N=r['N'], p=r['p'], d_tie=r['d_tie'], cap=r['cap'], x=np.asarray(x).tolist(),
                              mass=r['mass'], J=r['J'], viol=r['viol'], feasible=r['feasible'], faces=r['faces'], binding=r['binding']))
    # ---- 3. the best of each cell, rounded, re-checked, built and put through the other models ----
    log('\nBEST OF EACH CELL (lowest J among the feasible, else the least infeasible), rounded up and checked again')
    for cap in (True, False):
        for cell in ('tied', 'hollow', 'braced', 'gyroid'):
            rr = [r for r in res if r['cell'] == cell and r['cap'] == cap and 'error' not in r]
            if not rr:
                continue
            feas = [r for r in rr if r['feasible']]
            best = min(feas, key=lambda r: r['J']) if feas else min(rr, key=lambda r: r['viol'])
            ce = (cell, best['e'])
            keep = FACE_LIMIT
            if not cap:
                globals()['FACE_LIMIT'] = 1e12
            fin = round_design(best, Z, ce)
            Jf, cf, tabf, mf, nrep = repair_design(fin, Z, ce, apply=False)      # the design's own repair step
            fin.update(J=float(Jf), viol=float(-cf.min()), mass=float(mf), tab=tabf, cons=cf, feasible=bool(-cf.min() < 1e-2))
            globals()['FACE_LIMIT'] = keep
            names = cons_names(ce)
            bad = [(names[i], float(-v)) for i, v in enumerate(fin['cons']) if v < -1e-2]
            key = '%s_%s' % (cell, 'cap' if cap else 'nocap')
            out = dict(cell=cell, e=best['e'], N=best['N'], p=best['p'], d_tie=best['d_tie'], cap=cap, x=np.asarray(fin['x']).tolist(),
                       mass=fin['mass'], J=fin['J'], J_impact=fin['J'] - LAM_M * fin['mass'] / M_REF, viol=fin['viol'],
                       feasible=fin['feasible'] and not bad, violated=bad, tab=strip(fin['tab']),
                       faces=max(max(t['faces']) for t in fin['tab'].values()), repair_steps=nrep)
            if cell == 'gyroid':                          # how many cells the homogenised model has through the liner
                out['cells_through'] = float(min((fin['x'][4 + i] - 2 * SKIN) / best['p'] for i in range(4)))
            log('  %-6s face cap %-4s e %.1f N=%d p=%.1f tie %.1f: liner %.0f g, J %.4f (impact part %.4f), worst %+.3f, faces %.2f M, '
                '%d repair steps, %s' %
                (cell, 'on' if cap else 'off', best['e'], best['N'], best['p'], best['d_tie'], fin['mass'], fin['J'], out['J_impact'],
                 fin['viol'], out['faces'] / 1e6, nrep, 'meets every constraint' if out['feasible'] else
                 'FAILS: ' + '; '.join('%s %+.3f' % b for b in bad)))
            zone_table(log, fin['tab'])
            # generator: the build rules on the real geometry (strut cells only; the gyroid has no generator)
            if cell != 'gyroid' and cap:
                apply_design(dict(N=best['N'], p=best['p'], d_tie=best['d_tie'], x=fin['x'], cell=cell, e=best['e']))
                try:
                    TBc = build_tables()
                    pc = [build_pad(TBc, k) for k in range(5)]
                    out['generator'] = 'accepted'
                    if cell != 'tied' or not np.allclose(fin['x'], ref['x']):
                        fe, _ = fe_pad(pc[2])
                        out['fe'] = fe
                        log('    beam FE, rear pad: %d elements; E_n %.1f MPa, G %.2f MPa, G/E_n %.4f; anvil: %s at %.2f mm crush, %.0f N, '
                            'max von Mises %.1f MPa in a %s' % (fe['n_elem'], fe['E_n'], fe['G'], fe['G'] / fe['E_n'], fe['anvil_limit'],
                                                               fe['anvil_delta'], fe['anvil_force'], fe['vm_max'], fe['vm_max_kind']))
                    if cell == 'braced':
                        out['window_min'] = min(q['window'] for q in pc)
                        log('    smallest powder opening between diagonals on the real geometry %.2f mm' % out['window_min'])
                except AssertionError as ex:
                    out['generator'] = 'refused: %s' % ex
                apply_design(ref)
                log('    generator: %s' % out['generator'])
                out['feasible'] = out['feasible'] and out['generator'] == 'accepted'
            # oblique model, rear zone, as for the design
            d, t = fin['x'][2], fin['x'][6]
            col = cell_model(ce, d, t - SKIN, best['N'], best['p'], best['d_tie'], SIG_Y)
            out['oblique'] = {}
            for mu in (0.15, MU_ANVIL, 0.5):
                ob = oblique(col, Z['rear']['R'], mu)
                ob.pop('hist')
                out['oblique']['mu_%.2f' % mu] = ob
            out['G'] = float(col.shear_modulus())
            log('    oblique, rear zone: ratio to the no-shear liner %s at friction 0.15 / 0.30 / 0.50; G %.2f MPa' %
                (' / '.join('%.2f' % out['oblique'][k_]['ratio'] for k_ in sorted(out['oblique'])), out['G']))
            m5 = l05_metrics(ce, d, t, best['N'], best['p'], best['d_tie'])
            FIG['%s_u' % key], FIG['%s_sig' % key] = m5.pop('us'), m5.pop('sig')
            out['l05'] = m5
            log('    L05 p23, rear zone at 20 C: ' + l05_text(m5))
            if cell == 'gyroid':
                log('    homogenised model: %.1f gyroid cells through the thinnest zone (a plateau stress is a many-cell average)'
                    % out['cells_through'])
            S['cells'][key] = out
    # ---- 4. EPS per gram, and the plateau-constant sensitivity of the gyroid ----
    strain = 0.9 * 0.85                                   # the EPS baseline's usable strain (section 14)
    S['eps_sea'] = [SIG_EPS * strain / r * 1e-3 for r in RHO_EPS]
    log('\nEPS (plateau %.1f MPa, usable strain %.3f, %.0f to %.0f kg/m3, ASSUMED): %.1f to %.1f J/g' %
        (SIG_EPS, strain, RHO_EPS[0] * 1e6, RHO_EPS[1] * 1e6, S['eps_sea'][1], S['eps_sea'][0]))
    g = globals()
    S['gyroid_c05'] = {}
    for cap in (True, False):
        rr = [r for r in res if r['cell'] == 'gyroid' and r['cap'] == cap and 'error' not in r]
        keep_c, keep_f = C_PLAT, FACE_LIMIT
        g.update(C_PLAT=0.5, FACE_LIMIT=FACE_LIMIT if cap else 1e12)
        try:
            alt = [optimise_arch(r['N'], r['p'], r['d_tie'], Z, cell=('gyroid', 0.0)) for r in rr]
        finally:
            g.update(C_PLAT=keep_c, FACE_LIMIT=keep_f)
        feas = [a for a in alt if a['feasible']]
        b = min(feas, key=lambda a: a['J']) if feas else min(alt, key=lambda a: a['viol'])
        S['gyroid_c05']['cap' if cap else 'nocap'] = dict(p=b['p'], x=np.asarray(b['x']).tolist(), mass=b['mass'], J=b['J'],
                                                          viol=b['viol'], feasible=b['feasible'])
        log('GYROID at C_PLAT 0.5, face cap %s: best cell %.0f mm, wall %s, liner %.0f g, worst %+.3f (%s)' %
            ('on' if cap else 'off', b['p'], np.round(b['x'][:4], 2), b['mass'], b['viol'], 'feasible' if b['feasible'] else 'infeasible'))
    # ---- 5. verdict against the design ----
    log('\nVERDICT against the design (liner %.0f g, oblique ratios %s):' % (mr, ' / '.join('%.2f' % oref[k_]['ratio'] for k_ in sorted(oref))))
    S['reference'] = dict(mass=mr, J=Jr, J_impact=Jr - LAM_M * mr / M_REF, x=ref['x'].tolist(), N=ref['N'], p=ref['p'], d_tie=ref['d_tie'],
                          oblique=oref, l05=m5r, tab=strip(tabr))
    for cell in ('hollow', 'braced', 'gyroid'):
        c = S['cells'].get(cell + '_cap')
        if c is None:
            continue
        rat = [c['oblique'][k_]['ratio'] for k_ in sorted(c['oblique'])]
        rr_ = [oref[k_]['ratio'] for k_ in sorted(oref)]
        lighter, rot = c['mass'] < mr - 1.0, max(rat) < max(rr_) - 0.01
        worse = [w for w, bad in (('heavier', c['mass'] > mr + 1.0), ('worse rotation', max(rat) > max(rr_) + 0.01),
                                  ('higher peak g', c['J_impact'] > S['reference']['J_impact'] + 0.005)) if bad]
        c['adopt'] = bool(c['feasible'] and (lighter or rot) and not worse)
        why = 'ADOPT' if c['adopt'] else ('keep the tied columns: ' + '; '.join(
            ([] if c['feasible'] else ['fails ' + ', '.join(b[0] for b in c['violated']) if c['violated'] else 'fails: ' + str(c.get('generator'))])
            + worse + ([] if (lighter or rot) else ['no lighter and no better in rotation'])))
        nc = S['cells'].get(cell + '_nocap', {})
        log('  %-6s %4.0f g (%+.0f g), J %.4f against %.4f, ratios %s; without the face cap %s g (%s): %s%s' %
            (cell, c['mass'], c['mass'] - mr, c['J'], Jr, ' / '.join('%.2f' % v for v in rat),
             '%.0f' % nc['mass'] if nc else 'n/a', ('meets every constraint' if nc.get('feasible') else 'still fails') if nc else 'n/a',
             why, '; only %.1f cells through the liner, too few for a homogenised model' % c['cells_through'] if 'cells_through' in c else ''))
    S['seconds'] = time.time() - t0
    log('cell study run time %.0f s' % S['seconds'])
    with open(os.path.join(OUT_DIR, 'cells.json'), 'w') as f:
        json.dump(S, f, indent=1, default=jsonable)
    np.savez_compressed(os.path.join(OUT_DIR, 'cells_fig.npz'), **FIG)
    with open(os.path.join(OUT_DIR, 'cells_log.txt'), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    return 0


# =============================================================================
# 14c. STRAP-ANCHOR TOPOLOGY OPTIMISATION                             (python helmet.py --topology)
# Why here and nowhere else. SIMP minimises compliance, i.e. maximises stiffness (L04 p43). The liner's
# job is a long flat crush force, not stiffness, so the liner is size-optimised (section 12, the
# L05 p7 pattern), not topology-optimised. The four strap anchors are the opposite case: a solid,
# load-carrying part of the shell whose job IS to be stiff and strong under a known load (the strap
# in the retention test), with a fixed design space (the skirt round the slot) and a non-design
# region (the 1.5 mm shell, the rim bead, the slot itself). That is the problem TO is for (L04 p74:
# designable and non-designable regions).
# Model. The skirt round one slot is flattened into its tangent plane: s along the slot, w across it
# (up, away from the rim). Plane-stress four-node squares (TO_H) over TO_FIELD, fixed on its far
# edges, which stand in for the rest of the shell. Each element's thickness is the shell's own (1.5 mm,
# rising to the 3 mm rim bead, exactly as shell_field builds it) plus, in the design region, up to the
# SLOT_BOSS_T that the stadium boss had: t = t_shell + (SLOT_BOSS_T - t_shell) x rho^p. That is SIMP on
# the added layer (L04 p44), so the base shell keeps the problem well-posed at rho = 0 and the result
# says where the extra 1.5 mm should go. Load: STRAP_F on the slot's lower edge over the webbing width,
# two cases (straight down; STRAP_ANG towards the yoke), objective the sum of their compliances
# (L04 p74 uses several load cases the same way). Volume: a fraction of the stadium's added volume.
# Density filter TO_RMIN (L04 p46, p54), optimality-criteria update, continuation on p (L04 p60), a
# uniform start (L04 p59): no random numbers anywhere, so every run gives the same layout.
# Post-processing (L04 p55, p76, the rubric's "post-processing of the result"): threshold at the level
# that keeps the volume, open and close by TO_FEAT so nothing is too thin to print or too narrow a gap,
# drop islands, turn the layout into a signed distance and smooth it, which is what shell_field stamps.
# Then the interpreted, 0/1 part is re-analysed (L04 p76 to p77: re-check, no topology change), at the
# TO mesh and finer, against the stadium boss and against no boss at all, for stress and mass.
# =============================================================================
def q4_matrices():
    """Plane-stress four-node square of unit thickness, nodes anticlockwise from (0,0): its stiffness
    (2x2 Gauss; the same for any size of square) and its strain matrix at the centre for a unit side."""
    D = E_S / (1 - NU_S ** 2) * np.array([[1, NU_S, 0], [NU_S, 1, 0], [0, 0, (1 - NU_S) / 2]])
    xi, eta = np.array([-1, 1, 1, -1.0]), np.array([-1, -1, 1, 1.0])
    def bmat(a, b):                                   # dN/ds = 2 dN/dxi for a unit side
        dx, dy = 0.5 * xi * (1 + b * eta), 0.5 * eta * (1 + a * xi)
        B = np.zeros((3, 8))
        B[0, 0::2], B[1, 1::2], B[2, 0::2], B[2, 1::2] = dx, dy, dy, dx
        return B
    g = 1 / np.sqrt(3)
    KE = sum(bmat(a, b).T @ D @ bmat(a, b) * 0.25 for a in (-g, g) for b in (-g, g))
    return KE, D, bmat(0.0, 0.0)


def anchor_frame(s):
    """In-plane frame of one strap anchor: s along the slot (t), w across it (v, pointing away from the
    rim). The rim is where cover() + SKIRT = 0; cover() is linear, so in this plane the height above the
    rim is g0 + gs*s + gw*w exactly. sgn = which way along s the yoke lies (the ears sit near y = 0)."""
    n, t = s['n'], s['t']
    gr = np.array([0.0, -COVER_K, 1.0]) / KK
    v = np.cross(n, t)
    v = v if v @ gr > 0 else -v
    c = s['c']
    return dict(c=c, n=n, t=t, v=v, g=(cover(c[1], c[2]) + SKIRT, gr @ t, gr @ v),
                sgn=float(np.sign(-c[1] * t[1]) or 1.0), name=s['name'])


def anchor_problem(fr, h):
    """The plane-stress mesh of one anchor at element size h: masks, thicknesses, loads, supports."""
    g0, gs, gw = fr['g']
    FS, FW = TO_FIELD
    DS, DW = TO_DESIGN
    w_lo = np.floor(min(-(g0 - gs * FS) / gw, -(g0 + gs * FS) / gw) / h) * h - h
    nx, ny = int(round(2 * FS / h)), int(round((FW - w_lo) / h))
    sc, wc = -FS + h * (np.arange(nx) + 0.5), w_lo + h * (np.arange(ny) + 0.5)
    S, W = np.meshgrid(sc, wc, indexing='ij')
    G = g0 + gs * S + gw * W                                 # height above the rim, as cover() measures it
    in_slot = lambda s_, w_: np.hypot(s_ - np.clip(s_, -(SLOT_W - SLOT_H) / 2, (SLOT_W - SLOT_H) / 2), w_) < SLOT_H / 2
    slot = in_slot(S, W)
    # Partial-volume elements: each element carries the share of its area that is material (4 x 4 samples), so
    # the slot's round end and the sloping rim are not stair steps in the stiffness. The peak stress sits on the
    # slot's 1.5 mm end radius and still rises as the elements shrink (a notch that small needs elements well under
    # 0.25 mm): the study therefore compares designs on one mesh, reports two meshes and adds a hand check.
    frac = np.zeros_like(S)
    for a in (np.arange(4) + 0.5) / 4 - 0.5:
        for b in (np.arange(4) + 0.5) / 4 - 0.5:
            frac += ((g0 + gs * (S + a * h) + gw * (W + b * h)) >= 0) & ~in_slot(S + a * h, W + b * h)
    frac /= 16
    act = frac > 0
    t0 = SHELL_T + (RIM_BEAD - SHELL_T) * smooth(1 - np.maximum(G, 0) / RIM_H)
    tb = np.where(act, frac * t0, 0.0)
    dl = np.where(act & (np.abs(S) <= DS) & (W <= DW), frac * np.maximum(SLOT_BOSS_T - t0, 0.0), 0.0)
    qb = np.clip(S, -SLOT_W / 2, SLOT_W / 2)
    stad = (np.hypot(S - qb, W) <= SLOT_BOSS_R) & (dl > 0)   # the original boss, on the same mesh
    # nodes (nx+1) x (ny+1), index i*(ny+1) + j; element (i, j) = nodes (i,j) (i+1,j) (i+1,j+1) (i,j+1)
    nid = np.arange((nx + 1) * (ny + 1)).reshape(nx + 1, ny + 1)
    en = np.stack([nid[:-1, :-1], nid[1:, :-1], nid[1:, 1:], nid[:-1, 1:]], -1).reshape(-1, 4)
    ed = np.stack([2 * en, 2 * en + 1], -1).reshape(-1, 8)
    def touches(m):                                          # nodes on at least one element of mask m
        p = np.pad(m, 1)
        return p[:-1, :-1] | p[1:, :-1] | p[:-1, 1:] | p[1:, 1:]
    Sn, Wn = np.meshgrid(-FS + h * np.arange(nx + 1), w_lo + h * np.arange(ny + 1), indexing='ij')
    ld = (touches(slot) & touches(act) & (Wn < 0) & (np.abs(Sn) <= STRAP_WEB / 2)).ravel()
    nd = 2 * (nx + 1) * (ny + 1)
    a = np.radians(STRAP_ANG)
    Fl = np.zeros((nd, 2))
    for k, (fs, fw) in enumerate(((0.0, -1.0), (fr['sgn'] * np.sin(a), -np.cos(a)))):
        Fl[2 * np.flatnonzero(ld), k] = STRAP_F * fs / ld.sum()
        Fl[2 * np.flatnonzero(ld) + 1, k] = STRAP_F * fw / ld.sum()
    edge = np.zeros((nx + 1, ny + 1), bool)
    edge[0], edge[-1], edge[:, -1] = True, True, True        # the far sides and the top: the rest of the shell
    edge |= ~touches(act)                                    # nodes in the slot or below the rim carry nothing
    fixed = np.r_[2 * nid[edge], 2 * nid[edge] + 1]
    free = np.setdiff1d(np.arange(nd), fixed)
    return dict(h=h, nx=nx, ny=ny, w_lo=w_lo, S=S, W=W, G=G, act=act, frac=frac, slot=slot, tb=tb, dl=dl, stad=stad,
                iK=np.repeat(ed, 8, 1).ravel(), jK=np.tile(ed, 8).ravel(), ed=ed, nd=nd, F=Fl, free=free,
                n_load=int(ld.sum()), frame=fr)


def anchor_fe(P, add):
    """Linear FE of one anchor with the added-thickness field add (mm, per element). Returns the
    displacements for both load cases, the compliances, u_e.KE.u_e per element and von Mises stress."""
    KE, D, B0 = Q4
    t = np.where(P['act'], P['tb'] + add, 1e-6 * SHELL_T).ravel()
    K = coo_matrix(((t[:, None] * KE.ravel()[None]).ravel(), (P['iK'], P['jK'])), shape=(P['nd'], P['nd'])).tocsr()
    fr = P['free']
    U = np.zeros((P['nd'], 2))
    U[fr] = splu(K[fr][:, fr].tocsc(), permc_spec='MMD_AT_PLUS_A').solve(np.ascontiguousarray(P['F'][fr]))
    Ue = U[P['ed']]                                          # (elements, 8, cases)
    ce = np.einsum('eic,ij,ejc->ec', Ue, KE, Ue)
    sig = np.einsum('ij,ejc->eic', D @ B0, Ue) / P['h']      # stress is thickness-independent in plane stress
    vm = np.sqrt(sig[:, 0] ** 2 - sig[:, 0] * sig[:, 1] + sig[:, 1] ** 2 + 3 * sig[:, 2] ** 2)
    vm[(P['frac'] < 0.5).ravel()] = 0.0                     # an element mostly void says nothing about the material
    return dict(U=U, c=(P['F'] * U).sum(0), ce=ce, vm=vm)


def to_kernel(h):
    r = int(np.ceil(TO_RMIN / h))
    o = np.arange(-r, r + 1) * h
    return np.maximum(0.0, TO_RMIN - np.hypot(o[:, None], o[None, :]))


def anchor_to(P, kappa):
    """SIMP on one anchor: minimise the summed compliance of both strap cases with the added volume at
    kappa x the stadium's. Returns the physical (filtered) density field and the iteration history."""
    h, dl = P['h'], P['dl']
    dsg = dl > 0.01
    dv = dl * h * h                                          # mm3 per element at rho = 1
    V_t = kappa * (dv * P['stad']).sum()
    Kf = to_kernel(h)
    Wsum = ndimage.correlate(dsg.astype(float), Kf, mode='constant')
    Wsum[~dsg] = 1.0
    filt = lambda x: np.where(dsg, ndimage.correlate(x * dsg, Kf, mode='constant') / Wsum, 0.0)
    back = lambda d: np.where(dsg, ndimage.correlate(np.where(dsg, d / Wsum, 0.0), Kf, mode='constant'), 0.0)
    x = np.where(dsg, V_t / dv[dsg].sum(), 0.0)              # uniform start (L04 p59)
    xp, hist = filt(x), []
    for pen in TO_PEN:
        for it in range(TO_ITER):
            r = anchor_fe(P, (dl * xp ** pen))
            c = float(r['c'].sum())
            dc = back(-pen * np.where(dsg, xp, 0.0) ** (pen - 1) * dl * r['ce'].sum(1).reshape(dl.shape))
            dvf = back(dv)
            l1, l2, x_old = 0.0, 1e12, x
            while (l2 - l1) / (l1 + l2 + 1e-30) > 1e-6:           # optimality-criteria bisection on the multiplier
                lm = 0.5 * (l1 + l2)
                xn = np.clip(x * np.sqrt(np.maximum(-dc, 1e-30) / (np.maximum(dvf, 1e-30) * lm)),
                             np.maximum(0.0, x - 0.2), np.minimum(1.0, x + 0.2))
                xn = np.where(dsg, xn, 0.0)
                if (filt(xn) * dv).sum() > V_t:
                    l1 = lm
                else:
                    l2 = lm
            x = xn
            xp = filt(x)
            ch = float(np.abs(x - x_old).max())
            hist.append((pen, it, c, float((xp * dv).sum()), ch))
            if ch < 0.01:
                break
    grey = float(((xp > 0.1) & (xp < 0.9))[dsg].mean())
    return dict(xp=xp, hist=np.array(hist), V_t=V_t, grey=grey)


def interpret(P, xp, V_t):
    """Post-process a TO density field into a printable layout: a volume-preserving threshold, an opening
    and a closing by TO_FEAT (no rib or gap under 2 TO_FEAT), islands under one such disc dropped, then a
    signed distance (mm, negative inside), lightly smoothed so the boundary is not a voxel staircase."""
    h, dsg = P['h'], P['dl'] > 0.01
    dv = P['dl'] * h * h
    lo, hi = 0.0, 1.0
    for _ in range(50):                                      # threshold level that keeps the volume
        m = 0.5 * (lo + hi)
        lo, hi = (m, hi) if (dv * (xp > m)).sum() > V_t else (lo, m)
    B = (xp > 0.5 * (lo + hi)) & dsg
    r = int(round(TO_FEAT / h))
    o = np.arange(-r, r + 1)
    disc = np.hypot(o[:, None], o[None, :]) <= r + 1e-9
    B = ndimage.binary_closing(ndimage.binary_opening(B, disc), disc) & dsg
    lab, nl = ndimage.label(B)
    if nl:
        size = ndimage.sum(B, lab, np.arange(1, nl + 1))
        B &= np.isin(lab, 1 + np.flatnonzero(size >= disc.sum()))
    sdf = h * (ndimage.distance_transform_edt(~B) - ndimage.distance_transform_edt(B))
    sdf = ndimage.gaussian_filter(sdf, 0.5 * TO_FEAT / h, mode='nearest')
    return dict(B=B, sdf=sdf, h=h, s0=-TO_FIELD[0], w0=P['w_lo'], level=0.5 * (lo + hi))


def layout_at(lay, S, W):
    """Signed distance of an interpreted layout at in-plane points (s, w); +10 mm outside its grid."""
    c = ((S - lay['s0']) / lay['h'] - 0.5, (W - lay['w0']) / lay['h'] - 0.5)
    return ndimage.map_coordinates(lay['sdf'], c, order=1, mode='constant', cval=10.0)


def anchor_eval(fr, h, layout):
    """Re-analysis of one anchor at element size h with a 0/1 thickening: 'none', 'stadium' or an
    interpreted layout. Stress at STRAP_F for both cases, compliance, added volume and mass."""
    P = anchor_problem(fr, h)
    if layout == 'none':
        m = np.zeros_like(P['act'])
    elif layout == 'stadium':
        m = P['stad']
    else:
        m = (layout_at(layout, P['S'], P['W']) <= 0) & (P['dl'] > 0)
    r = anchor_fe(P, P['dl'] * m)
    vm = r['vm'].reshape(P['act'].shape + (2,))
    k = np.unravel_index(np.argmax(vm.max(2)), P['act'].shape)
    peak = float(vm.max())
    vol = float((P['dl'] * m).sum() * h * h)
    return dict(h=h, c=[float(v) for v in r['c']], vm_max=[float(vm[..., 0].max()), float(vm[..., 1].max())], vm=peak,
                at=(float(P['S'][k]), float(P['W'][k]), float(P['G'][k])), t_at=float((P['tb'][k] + P['dl'][k] * m[k]) / P['frac'][k]),
                vol=vol, mass=vol * DENSITY, F_yield=STRAP_F * SIG_Y / peak, F_yield_hot=STRAP_F * SIG_Y * TEMP_FACTOR['hot'] / peak,
                mask=m, vmap=vm.max(2), P=P)


def anchor_layouts(anchors, kappa=None, log=print):
    """The build's step: one TO per anchor at TO_KEEP, interpreted; stored on each anchor for shell_field."""
    kappa = TO_KEEP if kappa is None else kappa
    for s in anchors:
        t0 = time.time()
        fr = anchor_frame(s)
        P = anchor_problem(fr, TO_H)
        res = anchor_to(P, kappa)
        s['layout'] = interpret(P, res['xp'], res['V_t'])
        s['frame'] = fr
        added = float((P['dl'] * s['layout']['B']).sum() * TO_H ** 2)
        log('anchor %s: TO at %.2f of the stadium volume, %d iterations, %.1f s; interpreted layout adds %.0f mm3 '
            '(stadium %.0f mm3)' % (s['name'], kappa, len(res['hist']), time.time() - t0, added,
                                   (P['dl'] * P['stad']).sum() * TO_H ** 2))


def topology_study():
    """The study behind TO_KEEP: every anchor, every TO_VOL, interpreted and re-analysed at TO_H and
    TO_H/2 against the stadium and no boss; a mesh check at TO_H/4 on the first anchor; the history."""
    os.makedirs(OUT_DIR, exist_ok=True)
    t0 = time.time()
    lines = []
    def log(s=''):
        print(s, flush=True)
        lines.append(s)
    KE = Q4[0]
    ev = np.linalg.eigvalsh(KE)
    log('TOPOLOGY STUDY: strap anchors (section 14c). Element check: %d zero eigenvalues (rigid-body modes, want 3); '
        'all-solid patch below' % int((np.abs(ev) < 1e-9 * ev.max()).sum()))
    log('load %.0f N per anchor on %.0f mm of the slot edge; case A straight down, case B %.0f deg towards the yoke; '
        'yield %.0f MPa at 20 C, %.1f hot (x%.1f)' % (STRAP_F, STRAP_WEB, STRAP_ANG, SIG_Y, SIG_Y * TEMP_FACTOR['hot'],
                                                    TEMP_FACTOR['hot']))
    log('SIMP: penalisation %s (continuation), filter radius %.1f mm, element %.2f mm, design region |s| <= %.0f, w <= %.0f mm, '
        'field |s| <= %.0f, w <= %.0f mm' % ('/'.join('%g' % p for p in TO_PEN), TO_RMIN, TO_H, *TO_DESIGN, *TO_FIELD))
    TB = build_tables()
    pads = [build_pad(TB, k) for k in range(5)]
    cuts, anchors, _ = shell_features(TB, pads)
    S = dict(params=dict(STRAP_F=STRAP_F, STRAP_ANG=STRAP_ANG, STRAP_WEB=STRAP_WEB, TO_H=TO_H, TO_DESIGN=TO_DESIGN,
                         TO_FIELD=TO_FIELD, TO_VOL=TO_VOL, TO_PEN=TO_PEN, TO_RMIN=TO_RMIN, TO_FEAT=TO_FEAT), anchors={})
    FIG = {}
    def row(lab, e):
        log('    %-22s added %5.0f mm3 (%5.2f g)  compliance A/B %6.2f / %6.2f N.mm  von Mises A/B %5.1f / %5.1f MPa  '
            'peak at s %+5.1f, %4.1f mm above the rim, t %.1f  first yield %4.0f N (hot %4.0f N)' %
            (lab, e['vol'], e['mass'], e['c'][0], e['c'][1], e['vm_max'][0], e['vm_max'][1], e['at'][0], e['at'][2],
             e['t_at'], e['F_yield'], e['F_yield_hot']))
    seen = {}
    for ai, s in enumerate(anchors):
        fr = anchor_frame(s)
        P = anchor_problem(fr, TO_H)
        # Other shell cuts (vents, clip windows) in this anchor's plane: the flat model does not know about them, so
        # none may fall in the design region (grown by the cut's half-length).
        oth = []
        for c in cuts:
            if c['name'] != s['name']:
                d = c['c'] - fr['c']
                oth.append((c['name'], d @ fr['t'], d @ fr['v'], abs(d @ fr['n']), max(c['L'], c['W']) / 2))
        clash = [o for o in oth if abs(o[1]) <= TO_DESIGN[0] + o[4] and P['w_lo'] - o[4] <= o[2] <= TO_DESIGN[1] + o[4] and o[3] < 10]
        nb = min(oth, key=lambda o: np.hypot(o[1], o[2]) + o[3])
        log('')
        log('anchor %s (azimuth %.0f deg): slot centre %.2f mm above the rim, rim slope %+.3f along the slot; yoke towards %+d s; '
            '%d load nodes; %s' %
            (s['name'], STRAP_AZ[ai], fr['g'][0] / fr['g'][2], -fr['g'][1] / fr['g'][2], fr['sgn'], P['n_load'],
             ('OTHER CUTS IN THE DESIGN REGION: ' + ', '.join(o[0] for o in clash)) if clash else
             'no other shell cut in the design region (nearest %s at s %+.0f, w %+.0f mm)' % nb[:3]))
        # A mirror image (s reversed, yoke reversed: the left and right anchors on a symmetric head) has the same
        # mesh flipped, so the same numbers. It is solved once; a scanned head is never symmetric and is solved in full.
        key0 = tuple(np.round([fr['g'][0], fr['g'][2], fr['g'][1] * fr['sgn']], 6))
        if key0 in seen:
            S['anchors'][s['name']] = dict(S['anchors'][seen[key0]], mirror_of=seen[key0])
            log('  the mirror image of %s (same rim height, slope and yoke side, reversed): same numbers' % seen[key0])
            continue
        seen[key0] = s['name']
        A = dict(frame=dict(g=fr['g'], sgn=fr['sgn']), runs={})
        # Hand check (L04 p22: FE output is colourful, not always correct): the ligament between the slot and the
        # rim as a beam fixed at both slot ends, span SLOT_W, the strap spread over STRAP_WEB at the middle (case A).
        # End moment of a centred part-span load: M = w a (3 L^2 - a^2) / (24 L); stress 6 M / (t d^2) at each end.
        L_, a_ = SLOT_W, STRAP_WEB
        M_ = STRAP_F / a_ * a_ * (3 * L_ ** 2 - a_ ** 2) / (24 * L_)
        se = (SLOT_W - SLOT_H) / 2
        dlig = [(fr['g'][0] + fr['g'][1] * x) / fr['g'][2] - SLOT_H / 2 for x in (-se, se)]   # slot edge to rim
        sig_h = [6 * M_ / (SLOT_BOSS_T * d ** 2) for d in dlig]
        A['hand'] = dict(M=M_, d=dlig, sig=sig_h)
        log('  hand check: ligament under the slot %.2f / %.2f mm deep at the two slot ends, %.1f mm thick; end moment '
            '%.0f N mm; bending stress %.0f / %.0f MPa (no notch factor), so first yield near %.0f N at the thin end' %
            (dlig[0], dlig[1], SLOT_BOSS_T, M_, sig_h[0], sig_h[1], STRAP_F * SIG_Y / max(sig_h)))
        for h in (TO_H, TO_H / 2):
            log('  re-analysis at %.2f mm elements' % h)
            for lab in ('none', 'stadium'):
                e = anchor_eval(fr, h, lab)
                row(lab, e)
                A['runs']['%s@%.2f' % (lab, h)] = {k: v for k, v in e.items() if k not in ('mask', 'vmap', 'P')}
                if ai == 0 and h == TO_H:
                    FIG['%s_mask' % lab], FIG['%s_vm' % lab] = e['mask'], e['vmap']
        for kappa in TO_VOL:
            t1 = time.time()
            res = anchor_to(P, kappa)
            lay = interpret(P, res['xp'], res['V_t'])
            h1 = res['hist']
            last = h1[h1[:, 0] == TO_PEN[-1]]
            drift = abs(last[-1, 2] - last[max(0, len(last) - 11), 2]) / last[-1, 2]
            log('  TO at %.2f x the stadium volume (%.0f mm3): %d iterations (%s), %.1f s; summed compliance %.2f at the start, '
                '%.2f at the end; last density change %.3f, compliance drift over the last 10 iterations %.2f%%; grey '
                'elements %.1f%%; threshold %.3f' %
                (kappa, res['V_t'], len(h1), ', '.join('p=%g: %d' % (p, (h1[:, 0] == p).sum()) for p in TO_PEN), time.time() - t1,
                 h1[0, 2], h1[-1, 2], h1[-1, 4], 100 * drift, 100 * res['grey'], lay['level']))
            key = 'to%.2f' % kappa
            A[key] = dict(iterations=len(h1), c_first=float(h1[0, 2]), c_last=float(h1[-1, 2]), grey=res['grey'],
                          last_change=float(h1[-1, 4]), drift=float(drift), seconds=time.time() - t1)
            for h in (TO_H, TO_H / 2):
                e = anchor_eval(fr, h, lay)
                row('TO %.2f interpreted' % kappa + ('' if h == TO_H else ' fine'), e)
                A['runs']['%s@%.2f' % (key, h)] = {k: v for k, v in e.items() if k not in ('mask', 'vmap', 'P')}
                if ai == 0 and h == TO_H:
                    FIG[key + '_x'], FIG[key + '_mask'], FIG[key + '_vm'], FIG[key + '_hist'] = res['xp'], e['mask'], e['vmap'], h1
        if ai == 0:
            FIG.update(S=P['S'], W=P['W'], act=P['act'], slot=P['slot'], dl=P['dl'])
            log('  mesh check at %.3f mm elements (stress at a curved slot end converges slowly; compare designs on one mesh)' %
                (TO_H / 4))
            for lab in ('stadium',):
                row(lab + ' finest', anchor_eval(fr, TO_H / 4, lab))
            lay = interpret(P, anchor_to(P, TO_KEEP)['xp'], TO_KEEP * (P['dl'] * P['stad']).sum() * TO_H ** 2)
            row('TO %.2f finest' % TO_KEEP, anchor_eval(fr, TO_H / 4, lay))
        # Sizing after the TO (L04 p76: refine sizes, no change to topology): the stadium with the slot raised,
        # i.e. a deeper ligament between slot and rim. A pointer for the designer; the block is not changed by it.
        log('  sizing check: the stadium boss with the slot raised (at %.2f mm elements)' % (TO_H / 2))
        for dz in TO_RAISE:
            e = anchor_eval(dict(fr, g=(fr['g'][0] + dz * fr['g'][2], fr['g'][1], fr['g'][2])), TO_H / 2, 'stadium')
            row('slot raised %.0f mm' % dz, e)
            A['runs']['raise%.0f@%.2f' % (dz, TO_H / 2)] = {k: v for k, v in e.items() if k not in ('mask', 'vmap', 'P')}
        S['anchors'][s['name']] = A
    # Adoption (TO_ADOPT): the least added volume whose interpreted layout is no more stressed than the stadium on
    # the fine mesh at every anchor, and then only if it gains enough to be more than decoration.
    fine = '%.2f' % (TO_H / 2)
    st = lambda A, k: A['runs']['%s@%s' % (k, fine)]
    ok = [k for k in TO_VOL if all(st(A, 'to%.2f' % k)['vm'] <= st(A, 'stadium')['vm'] * 1.0001 for A in S['anchors'].values())]
    best = min(ok) if ok else None
    log('')
    log('The stadium thickening of all four anchors weighs %.2f g on the fine mesh (%.0f mm3): the most any layout of it can save.' %
        (sum(st(A, 'stadium')['mass'] for A in S['anchors'].values()), sum(st(A, 'stadium')['vol'] for A in S['anchors'].values())))
    if best is None:
        S.update(choice=None, adopt=False)
        log('CHOICE: no TO layout is as strong as the stadium on the fine mesh at every anchor: keep the stadium.')
    else:
        sv = sum(st(A, 'stadium')['mass'] - st(A, 'to%.2f' % best)['mass'] for A in S['anchors'].values())
        drop = min(1 - st(A, 'to%.2f' % best)['vm'] / st(A, 'stadium')['vm'] for A in S['anchors'].values())
        adopt = bool(drop >= TO_ADOPT[0] or sv >= TO_ADOPT[1])
        S.update(choice=best, adopt=adopt, saved_g=sv, stress_drop=drop)
        log('CHOICE: TO at %.2f of the stadium volume is the least that is no more stressed at every anchor: the four save %.2f g '
            'of added material on the fine mesh and lower the peak stress by at least %.1f%%. Adoption needs %.0f%% or %.2f g: %s.' %
            (best, sv, 100 * drop, 100 * TO_ADOPT[0], TO_ADOPT[1], 'ADOPT' if adopt else 'NOT ADOPTED, keep the stadium'))
    want = (True, best) if S['adopt'] else (False, None)
    holds = (ANCHOR_TO == want[0]) and (not want[0] or abs(TO_KEEP - want[1]) < 1e-9)
    log('The parameter block (ANCHOR_TO = %s, TO_KEEP = %.2f) %s.' % (ANCHOR_TO, TO_KEEP, 'ALREADY HOLDS this' if holds else
        'DOES NOT YET HOLD this: set ANCHOR_TO = %s%s' % (want[0], ', TO_KEEP = %.2f' % want[1] if want[0] else '')))
    S['seconds'] = time.time() - t0
    log('topology study run time %.0f s' % S['seconds'])
    with open(os.path.join(OUT_DIR, 'topology.json'), 'w') as f:
        json.dump(S, f, indent=1, default=jsonable)
    np.savez_compressed(os.path.join(OUT_DIR, 'topology_fig.npz'), **FIG)
    with open(os.path.join(OUT_DIR, 'topology_log.txt'), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    return 0


Q4 = q4_matrices()


def strip(tab):
    """Zone table without the long arrays (for the JSON file)."""
    return {z: {k: ({kk: vv for kk, vv in v.items() if kk not in ('us', 'W', 'P')} if isinstance(v, dict) else v)
                for k, v in r.items()} for z, r in tab.items()}


def jsonable(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    return str(o)


def zone_table(log, tab):
    log('  zone   d mm  t mm  rho_c  rho    sig_mean  peak g cold/amb/hot    crush hot / stroke mm   G MPa  faces M   mass g')
    for z in ZN:
        r = tab[z]
        log('  %-6s %4.2f  %4.1f  %4.1f%%  %4.1f%%  %5.2f MPa  %5.0f /%4.0f /%4.0f %s  %5.1f / %4.1f %s  %5.2f  %5.2f  %6.1f' %
            (z, r['d'], r['t'], 100 * r['rho_c'], 100 * r['rho'], r['sig_mean'], r['cold']['a'], r['ambient']['a'], r['hot']['a'],
             '>LIM' if r['cold']['a'] > A_DESIGN else '    ', r['hot']['x'], r['stroke'], 'BOTTOMS' if r['hot']['bottomed'] else '       ',
             r['G'], max(r['faces']) / 1e6, r['mass']))


def fe_report(log, fe, d, h, p):
    rho_c = np.pi * d * d / (4 * p * p)
    log('  normal modulus E_n %.1f MPa (E*rho_c = %.1f); shear modulus G %.2f MPa; G/E_n = %.4f (isotropic foam ~0.4)' %
        (fe['E_n'], E_S * rho_c, fe['G'], fe['G'] / fe['E_n']))
    log('  uniform compression buckles at strain %.4f: strut stress %.1f MPa = effective length %.2f x tier height '
        '(hand model assumed 0.50; pure sway is 1.00)' % (fe['buckle_strain'], fe['sig_cr_strut'], fe['K_eff']))
    log('  flat anvil: the linear range ends by %s at %.2f mm crush, %d columns in contact, force %.0f N; max von Mises %.1f MPa '
        'in a %s, %.1f mm from the centre, at %.0f%% of the height (yield %.0f MPa); elastic buckling alone would need %.2f mm' %
        (fe['anvil_limit'], fe['anvil_delta'], fe['anvil_cols'], fe['anvil_force'], fe['vm_max'], fe['vm_max_kind'], fe['vm_max_r'],
         100 * fe['vm_max_level'], SIG_Y, fe['anvil_buckle_delta']))
    log('  handling (%.0f N on %d columns): max von Mises %.1f MPa (allowable %.0f), buckling factor %.1f, deflection %.2f mm' %
        (PALM_F, fe['palm_cols'], fe['palm_vm'], SIG_Y / 1.5, fe['palm_buckle_factor'], fe['palm_defl']))


# -----------------------------------------------------------------------------
# 15. MAIN
# -----------------------------------------------------------------------------
def mesh_part(name, F, org, h, orient, log):
    frag, voids = clean_field(F, h)
    assert min(F[0].min(), F[-1].min(), F[:, 0].min(), F[:, -1].min(), F[:, :, 0].min(), F[:, :, -1].min()) > 0, \
        name + ': solid touches the grid border'
    V, T = marching_cubes(F, h, org)
    Vb = to_build(V, **orient)
    path = os.path.join(OUT_DIR, name + '.stl')
    write_stl(path, Vb, T)
    r = check_stl(path)                       # check the FILE, i.e. what a slicer would receive
    r.update(name=name, voxel=h, fragments_removed=frag, voids_filled=voids, mass_g=r['volume'] * DENSITY)
    log('%-12s voxel %.2f  faces %8d  vol %8.0f mm3  mass %6.1f g  %s' %
        (name, h, r['faces'], r['volume'], r['mass_g'], 'PASS' if r['pass'] else 'FAIL'))
    return r, V


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fast', action='store_true', help='coarsest safe voxels, for iterating')
    ap.add_argument('--pads', default=','.join(ZONES), help='comma list of pads to mesh, or "none"')
    ap.add_argument('--no-shell', action='store_true')
    ap.add_argument('--analysis', action='store_true', help='run the FE, optimisation, drop and oblique models (no STLs)')
    ap.add_argument('--quick', action='store_true', help='with --analysis: size only the architecture in the parameter block')
    ap.add_argument('--cells', action='store_true', help='the cell study (section 14b): hollow, braced and gyroid cells '
                                                         'sized on equal terms with the tied columns (no STLs)')
    ap.add_argument('--topology', action='store_true', help='the strap-anchor topology optimisation study (section 14c): '
                                                            'every TO_VOL, interpreted and re-analysed (no STLs)')
    ap.add_argument('--jobs', type=int, default=None, help='with --analysis: worker processes (default: cores - 1)')
    ap.add_argument('--scan', default=None, help='head scan (OBJ or binary STL; mm, cm or m; set --up/--front if not +z up, face -y) in place of the stand-in; '
                                                 'outputs go to ./out_scan/ unless --out is given')
    ap.add_argument('--up', default=None, choices=list(AXES), help='with --scan: the file axis pointing up the head '
                                                                  '(default +z)')
    ap.add_argument('--front', default=None, choices=list(AXES), help='with --scan: the file axis the face looks along '
                                                                     '(default -y once up is +z)')
    ap.add_argument('--headform', default=None, choices=['auto'] + list(HEADFORMS),
                    help='EN 960 headform for the load case; auto (the default with --scan) = nearest circumference')
    ap.add_argument('--design', default=None, help='take ZONE_D, ZONE_T, PITCH, N_TIERS, D_TIE from the "final" '
                                                   'entry of an analysis.json (e.g. out_scan/analysis.json)')
    ap.add_argument('--out', default=None, help='output folder (default ./out, or ./out_scan with --scan)')
    argv = sys.argv[1:]                           # '--front -y' would read -y as an option: join it to its flag
    for i in range(len(argv) - 1):
        if argv[i] in ('--up', '--front') and argv[i + 1] in AXES:
            argv[i], argv[i + 1] = argv[i] + '=' + argv[i + 1], None
    args = ap.parse_args([a for a in argv if a is not None])
    g = globals()
    if args.scan:
        if not os.path.isfile(args.scan):
            ap.error('no scan file at %s' % args.scan)
        g.update(HEAD_SCAN_PATH=args.scan)
    if args.up:
        g.update(SCAN_UP=args.up)
    if args.front:
        fz = up_rotation(SCAN_UP) @ np.array(AXES[args.front], float)
        if abs(fz[2]) > 0.5:
            ap.error('--front %s is along --up %s' % (args.front, SCAN_UP))
        g.update(SCAN_FRONT=(float(fz[0]), float(fz[1])))
    if HEAD_SCAN_PATH is not None:
        g.update(OUT_DIR='out_scan')
    if args.out:
        g.update(OUT_DIR=args.out)
    os.makedirs(OUT_DIR, exist_ok=True)
    head_lines = []
    if HEAD_SCAN_PATH is not None:                # report the datum the scan was given (section 1b)
        i = scan_datum()['info']
        head_lines = [
            'HEAD    scan %s: %d points (units x%g to mm, %s up), aligned in %.0f s; mirror plane yaw %.2f deg, tilt %.2f deg, trimmed RMS %.2f mm '
            '(%.2f mm before)' % (os.path.basename(HEAD_SCAN_PATH), i['points'], i['units_scale'], SCAN_UP, i['seconds'], i['yaw_deg'], i['tilt_deg'],
                                  i['mirror_rms'], i['mirror_rms_start']),
            'HEAD    ears (centre y, z above datum): right %.1f, %+.1f; left %.1f, %+.1f mm; ear tops %+.1f / %+.1f mm' %
            (i['ear_right']['y'], i['ear_right']['z'], i['ear_left']['y'], i['ear_left']['z'], i['ear_right']['z_top'], i['ear_left']['z_top']),
            'HEAD    length %.1f mm, breadth %.1f mm, vertex %.1f mm above the datum, tape circumference %.1f mm'
            % (i['length'], i['breadth'], i['vertex'], i['circumference'])]
        if args.headform is None:
            args.headform = 'auto'
    if args.headform == 'auto':                   # the load case follows the head: nearest EN 960 size
        circ = scan_datum()['info']['circumference'] if HEAD_SCAN_PATH is not None else \
            np.pi * (3 * (HEAD_A + HEAD_B) - np.sqrt((3 * HEAD_A + HEAD_B) * (HEAD_A + 3 * HEAD_B)))   # Ramanujan
        args.headform = min(HEADFORM_CIRC, key=lambda k: abs(HEADFORM_CIRC[k] - circ))
    if args.headform:
        g.update(M_HEAD=HEADFORMS[args.headform])
        head_lines.append('HEAD    load case: EN 960 headform %s (%.0f mm), %.1f kg' %
                          (args.headform, HEADFORM_CIRC[args.headform], M_HEAD))
    if args.design:
        with open(args.design) as f:
            apply_design(json.load(f)['final'])
        head_lines.append('DESIGN  from %s: ZONE_D %s, ZONE_T %s, pitch %.1f, tiers %d, tie %.1f' %
                          (args.design, ZONE_D, ZONE_T, PITCH, N_TIERS, D_TIE))
    for s in head_lines:
        print(s, flush=True)
    if args.analysis:
        return analysis(args.quick, args.jobs, head_lines)
    if args.cells:
        return cell_study(args.jobs)
    if args.topology:
        return topology_study()
    t0 = time.time()
    lines = list(head_lines)
    def log(s):
        print(s, flush=True)
        lines.append(s)
    st = self_test()
    log('self-test: capsule passes=%s, broken mesh fails=%s, capsule volume error %+.2f%% (a 0.8 mm strut on a '
        '0.25 mm grid: marching cubes cuts thin struts slightly small)' %
        (st['capsule_pass'], st['broken_fails'], st['vol_err_pct']))
    TB = build_tables()
    fit_scan = None
    if HEAD_SCAN_PATH is not None:
        # Head-to-liner clearance at every scan point the liner covers: the normal distance from the
        # point to the liner's inner surface (negative = the head is inside the liner). The designed
        # gap is FIT_OFFSET; the ears, left out of the datum, are reported on their own.
        sd = scan_datum()
        P = sd['all']
        R = np.linalg.norm(P, axis=1)
        U = P / R[:, None]
        ri = lookp(TB['rin'], U)
        cl = (ri - R) * lookp(TB['gin'], U)
        cov = cover(ri * U[:, 1], ri * U[:, 2]) >= 0
        fit_scan = {}
        for lab, m in (('skull', cov & ~sd['ear']), ('ears', cov & sd['ear'])):
            c = cl[m]
            fit_scan[lab] = dict(points=int(m.sum()), min=float(c.min()) if len(c) else float('nan'),
                                 mean=float(c.mean()) if len(c) else float('nan'),
                                 max=float(c.max()) if len(c) else float('nan'), inside=int((c < 0).sum()),
                                 pct=[float(v) for v in np.percentile(c, [1, 5, 50, 95, 99])] if len(c) else [])
            if len(c):
                log('fit head %-5s %6d covered scan points: clearance min %+.2f, mean %.2f, max %.2f mm '
                    '(designed %.1f); percentiles 1/5/50/95/99 %s; %d inside the liner' %
                    (lab, len(c), c.min(), c.mean(), c.max(), FIT_OFFSET, ' / '.join('%.2f' % v for v in fit_scan[lab]['pct']),
                     (c < 0).sum()))
        np.savez_compressed(os.path.join(OUT_DIR, 'scan_fit.npz'), P=P.astype(np.float32), clearance=cl.astype(np.float32),
                            covered=cov, ear=sd['ear'])
    rec = dict(ID_RECORD, hash=TB['hash'])
    pads = [build_pad(TB, k) for k in range(5)]
    log('lattice: %d struts in 5 pads (%.1f s)' % (sum(p['n_strut'] for p in pads), time.time() - t0))
    with open(os.path.join(OUT_DIR, 'clip_bosses.csv'), 'w') as f:      # hand-over table
        f.write('pad,boss,x,y,z,nx,ny,nz,tx,ty,tz\n')
        for p in pads:
            for m, b in enumerate(p['bosses']):
                f.write('%s,%d,' % (p['name'], m + 1) + ','.join('%.3f' % v for v in np.r_[boss_geometry(b)[2], b[1], b[2]]) + '\n')
    results, samples, summary = [], [], dict(self_test=st, scan_hash=TB['hash'], pads={}, material=MATERIAL,
                                             design=dict(zone_t=ZONE_T, zone_d=ZONE_D, pitch=PITCH, tiers=N_TIERS, d_tie=D_TIE))
    if HEAD_SCAN_PATH is not None:
        summary.update(head_scan=os.path.basename(HEAD_SCAN_PATH), head=scan_datum()['info'], head_fit=fit_scan, m_head=M_HEAD)
    want = [] if args.pads == 'none' else args.pads.split(',')
    for p in pads:
        info = {k: p[k] for k in ('n_col', 'n_strut', 'pitch', 'd_col', 't', 'open', 'vol_struts')}
        summary['pads'][p['name']] = info
        if p['name'] not in want:
            continue
        t1 = time.time()
        # Voxel size from a face estimate BEFORE meshing: faces ~ 3.2 * surface area / h^2
        # (3.2 calibrated on the rear pad; the area sum leaves out joints and pad edges).
        area = (np.pi * p['sd'] * p['L']).sum() + 2 * sum(p['cell_area']) * (1 - HOLE_OPEN) \
            + (2 * np.pi * p['holes'][:, 6] * SKIN).sum()
        vmax = round(min(VOX_K * min(D_TIE, p['d_col'][0]), VOX_SKIN * SKIN), 2)   # coarsest voxel that keeps every strut and skin whole
        vlast = round(min(VOX_K * min(D_TIE, p['d_col'][0]), VOX_SKIN_LAST * SKIN), 2)
        h = float(np.clip(np.ceil(100 * np.sqrt(3.2 * area / FACE_TARGET)) / 100, VOX_MIN, vmax))
        if args.fast:
            h = vmax
        while True:
            F, org, env = pad_field(TB, p, h, rec)
            r, V = mesh_part('pad_' + p['name'], F, org, h, dict(axis=p['axis']), log)
            if r['faces'] < FACE_LIMIT or h >= vlast:
                break
            if h >= vmax:                                            # a big head: past the usual limit, to the last resort
                log('  %s: still over %.1f M faces at %.2f mm; coarsening towards %.2f mm (skin kept whole, '
                    'the checker still decides)' % (p['name'], FACE_LIMIT / 1e6, h, vlast))
            h = min(vlast if h >= vmax else vmax, round(h * 1.08 + 0.005, 2))   # too many faces: coarsen and redo
        ties = np.flatnonzero(p['sk'] == 1)
        m = ties[len(ties) // 2]
        info.update(tie_d_mesh=measure_strut(V, p['nodes'][p['si'][m]], p['nodes'][p['sj'][m]]),
                    rho_total=r['volume'] / env, envelope_mm3=env,
                    skin_est_mm3=sum(p['cell_area']) * SKIN * (1 - np.mean(p['open'])), seconds=time.time() - t1)
        results.append(r)
        samples.append((p['name'], V[::5].astype(np.float32)))       # kept for the fit check against the shell
        del F
    if not args.no_shell:
        t1 = time.time()
        feats = shell_features(TB, pads)
        if ANCHOR_TO:                             # strap bosses from the topology optimisation (section 14c)
            anchor_layouts(feats[1], log=log)
        hs = 0.75 if args.fast else VOX_SHELL
        while True:                               # a bigger head makes a bigger shell: coarsen if over the
            F, org = shell_field(TB, feats, hs)   # face limit, never past VOX_SKIN x the wall (kept whole)
            r, V = mesh_part('shell', F, org, hs, dict(flip=True), log)
            if r['faces'] < FACE_LIMIT or hs >= VOX_SKIN * SHELL_T:
                break
            hs = min(VOX_SKIN * SHELL_T, round(hs * 1.08 + 0.005, 2))
            del F
        cuts = {s['name']: s for s in feats[0]}
        summary['shell'] = dict(seconds=time.time() - t1,
                                strap_slot_w=measure_slot(V, cuts['strap1']), strap_slot_l=measure_slot(V, cuts['strap1'], True),
                                vent_brow_w=measure_slot(V, cuts['vent_brow']), vent_crown_w=measure_slot(V, cuts['vent_crownL']),
                                vent_rear_w=measure_slot(V, cuts['vent_rear']), window_w=measure_slot(V, cuts['win_crown1']))
        results.append(r)
        # Fit check: the shell's distance field, read at the pads' surface points, is the gap between
        # the two parts (negative = they overlap). Bosses must pass their windows; skins must clear.
        summary['fit'] = {}
        for name, Vp in samples:
            gap = ndimage.map_coordinates(F, ((Vp - org) / hs).T, order=1, mode='nearest')
            summary['fit'][name] = float(gap.min())
            log('fit %-10s smallest gap to the shell %+.2f mm (designed %.2f; resolution of this check ~%.1f mm)' %
                (name, gap.min(), CLEAR, hs / 2))
        del F
    # ---- the checker table (printed and saved) ----
    log('')
    log('%-12s %5s %9s %4s %4s %10s %9s %4s %5s %4s %-22s %s' %
        ('file', 'voxel', 'faces', 'man', 'ori', 'volume', 'minarea', 'dup', 'comp', 'frag', 'bbox mm', 'result'))
    for r in results:
        log('%-12s %5.2f %9d %4s %4s %10.1f %9.1e %4d %5d %4d %-22s %s' %
            (r['name'], r['voxel'], r['faces'], 'ok' if r['manifold'] else 'NO', 'ok' if r['oriented'] else 'NO',
             r['volume'], r['min_area'], r['dup_faces'], r['components'], r['fragments_removed'],
             'x'.join('%.0f' % b for b in r['bbox']), 'PASS' if r['pass'] else 'FAIL'))
    summary.update(results=results, run_seconds=time.time() - t0, total_mass_g=sum(r['mass_g'] for r in results))
    log('total printed mass of files meshed this run: %.1f g; run time %.0f s' % (summary['total_mass_g'], summary['run_seconds']))
    with open(os.path.join(OUT_DIR, 'check_table.txt'), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    with open(os.path.join(OUT_DIR, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=1, default=float)
    return 0 if all(r['pass'] for r in results) else 1


if __name__ == '__main__':
    os.chdir(os.path.dirname(os.path.abspath(__file__)))   # paths below are relative to this file's folder
    sys.exit(main())
