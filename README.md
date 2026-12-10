# Scan-to-print ski helmet

Design for Additive Manufacturing coursework, Imperial College London. Davin Sheikholeslami.

`helmet.py` is the whole CAD. It builds a ski helmet as six printable parts: a 1.5 mm shell and a
liner of five clip-in lattice pads, all in SLS PA11. Each part is a signed-distance field, meshed by
a marching-cubes routine written in the same file, checked, and written out as a binary STL in its
build orientation. The file also holds the engineering behind the lattice sizes, so every number in
the parameter block at the top can be re-derived by running it.

![The helmet with half the shell removed, a to-scale section through the rear pad, and the ID plate](figures/F2_design.png)

## Run it

Python 3.10 or newer, with numpy and scipy. Nothing else.

```
pip install -r requirements.txt
python helmet.py
```

That writes the six STL files to `out/` and prints the check table. It takes about three minutes
(165 s on a small ARM board, so a laptop should be quicker) and peaks at about 1.1 GB of memory. It
reads no data files and needs no network, and it is deterministic: run it twice and you get the
same files.

| File | Faces | Mass |
|---|---:|---:|
| `pad_crown.stl` | 1,299,036 | 82.3 g |
| `pad_front.stl` | 1,561,988 | 58.0 g |
| `pad_rear.stl` | 1,495,460 | 86.5 g |
| `pad_left.stl` | 1,479,356 | 47.0 g |
| `pad_right.stl` | 1,479,388 | 47.0 g |
| `shell.stl` | 1,556,440 | 144.5 g |
| **Total** | | **465.3 g** |

Every file is checked before it is kept: manifold, consistently oriented, one solid, positive
volume, no zero-area or duplicate faces, under 1.8 million faces and inside the build envelope.
The STLs are not in this repository (65 to 78 MB each); run the script to get them.

## Options

| Command | What it does | Time |
|---|---|---|
| `python helmet.py --fast --pads rear` | one pad at the coarsest safe voxel, for a quick look | ~2 min |
| `python helmet.py --analysis` | re-derives the lattice sizes: column crush model, optimiser over 27 architectures, beam FE of a pad, drop and oblique-impact models | 15-25 min |
| `python helmet.py --analysis --quick` | the same, sizing only the architecture in the parameter block | ~8 min |
| `python helmet.py --cells` | cell study: tube, braced and gyroid cells sized against the same limits as the tied columns | ~40 min |
| `python helmet.py --topology` | topology optimisation (SIMP) of the four strap anchors, with a stress check | a few min |
| `python helmet.py --scan HEAD.obj` | the same build fitted to a real head scan | 4-7 min |
| `python helmet.py --help` | every option | |

The analysis options run one process per core, so they are quicker on more cores.

## Fitting your own head

```
python helmet.py --scan HEAD.obj
```

The scan can be OBJ or binary STL, in millimetres, centimetres or metres (the units are read from
the size of the head). It is assumed to be +z up with the face looking along -y. If the scanning app
wrote it another way, say so:

```
python helmet.py --scan HEAD.stl --up +y --front +z
```

The script finds the mid-plane of the head by mirror registration, finds both ears, sets a datum at
ear height, and leaves the ears and everything below the datum out of the surface the liner follows.
It then picks the nearest EN 960 headform by circumference for the load case, builds all six parts
round that head, and reports the head-to-liner clearance at every scan point the liner covers.
Output goes to `out_scan/`.

To size the lattice for that head as well, run the analysis on it and build from its answer:

```
python helmet.py --scan HEAD.obj --analysis
python helmet.py --scan HEAD.obj --design out_scan/analysis.json
```

I tested this on four heads from 527 to 616 mm round, covering headforms E, M and O. All six files
passed on every head. If a scan is upside down or not a head, the script stops with a message
saying what to check rather than writing a bad helmet.

## How the file is laid out

| Section | What is in it |
|---|---|
| Parameter block | every value the file uses, with where it comes from; `ASSUMED` marks a judgement |
| 1, 1b | the head as a radius table; reading and aligning a scan |
| 2 | the lattice generator: columns along the head normal, one tie plane, perforated skins, clip bosses, brow channel |
| 3, 5 | distance-field primitives and the pad and shell fields |
| 4 | the embossed ID plate, with a real ECC 200 Data Matrix that a standard barcode reader decodes |
| 6, 7 | marching cubes (watertight by construction) and the STL checker |
| 9, 10 | how one column crushes, and what that means in a head impact |
| 11 | beam finite elements on the lattice exactly as generated |
| 12 | the optimiser behind `ZONE_D`, `ZONE_T`, `PITCH`, `N_TIERS` and `D_TIE` |
| 13 | the oblique-impact model |
| 14, 14b, 14c | the analysis driver, the cell study, the strap-anchor topology optimisation |
| 15 | main |

## Figures

`figures.py` and `scan_figure.py` redraw the report's figures. They need matplotlib, which the CAD
does not, and `figures.py` reads the output of `python helmet.py --analysis`, so run that first.

```
pip install matplotlib
python helmet.py --analysis
python figures.py
```

![Simulated 1.5 m drops: headform acceleration against the EN 1077 limit](figures/F7_drop.png)

---

Copyright 2026 Davin Sheikholeslami. All rights reserved. Shared so the work can be read and run;
please ask before reusing it.
