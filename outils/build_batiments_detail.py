"""Batiments detailles pres des voies : vraies emprises BD TOPO (cours comprises) et toits mesures par le LiDAR HD IGN.

Pour chaque batiment a moins de MARGE m d'une voie :
  - emprise simplifiee a 0,5 m (murs = aretes, cours interieures comprises) ;
  - modele de surface LiDAR HD (MNS, 1 m) sur l'emprise : hauteur du toit (p95) et de la gouttiere (p15 du bord) ;
    toit plat si l'ecart < 1,2 m, sinon toit a quatre pans (faitage sur le grand axe du rectangle minimal) ;
    sans LiDAR : hauteur BD TOPO, toit plat.
Codage (images PNG RGB, texel 0 = calibration (128, 64, 200)) :
  mur  = 5 texels : x0 z0 x1 z1 (16 bits, dans la tuile), base, haut ((alt+100)*50), style
  toit = 6 texels : 3 sommets (x, z, y sur 16 bits)
Sortie : site/detail/detail_NN.png + "detail" = [tuile, image, debutMurs, nbMurs, debutToits, nbToits, ...] (debuts en texels)
Donnees : IGN BD TOPO et LiDAR HD (Geoplateforme, Licence Ouverte Etalab 2.0).
Usage : python build_batiments_detail.py [marge_m=400]   (apres build_batiments.py)
"""
import json, sys, time, pathlib, urllib.request, concurrent.futures as cf
import numpy as np
from PIL import Image, ImageDraw
from shapely.geometry import shape, Polygon
from shapely.geometry.polygon import orient
from shapely import affinity, STRtree, LineString
from scipy.spatial import cKDTree
import mapbox_earcut as earcut
import shapely
from chemins import DATA, SITE

H = pathlib.Path(__file__).parent
MARGE = float(sys.argv[1]) if len(sys.argv) > 1 else 400.0
BLOC, RES = 512.0, 1.0                       # blocs LiDAR de 512 m a 1 m
RAWB = H / "raw/batiments"; RAWL = H / "raw/lidar"; RAWL.mkdir(parents=True, exist_ok=True)
(SITE / "detail").mkdir(exist_ok=True)
META = json.load(open(SITE / "terrain.json", encoding="utf-8"))
V = json.load(open(H / "out/ligne_h_voies.json", encoding="utf-8"))
OX, OY = META["originLambert93"]
T, N, CELL = META["tile"], META["samples"], META["cell"]
W = 2048
WMS = ("https://data.geopf.fr/wms-r/wms?SERVICE=WMS&VERSION=1.3.0&REQUEST=GetMap&STYLES=&CRS=EPSG:2154"
       "&LAYERS=IGNF_LIDAR-HD_MNS_ELEVATION.ELEVATIONGRIDCOVERAGE.LAMB93&FORMAT=image/x-bil;bits=32")
NB = int(BLOC / RES)

pts = np.concatenate([np.array(t["points"])[:, [0, 2]] for t in V["tracks"] if len(t["points"]) > 1])
voies = cKDTree(pts)
lines = [LineString([(p[0], p[2]) for p in t["points"]]) for t in V["tracks"] if len(t["points"]) > 1]
segs = []
for L in lines:
    c = list(L.coords)
    for k in range(0, len(c) - 1, 8): segs.append(LineString(c[k:k + 9]))
arbre_voies = STRtree(segs)

# ---------------------------------------------------------------- relief (comme build_batiments)
atl, hcache = {}, {}
tiles = {(t["i"], t["j"]): t for t in META["tiles"]}
idx_tuile = {(t["i"], t["j"]): k for k, t in enumerate(META["tiles"])}
def relief(t):
    a = t["atlas"]
    if a not in atl: atl[a] = np.array(Image.open(SITE / "hauteurs" / f"atlas_{a:02d}.png")).astype(np.int64)
    img = atl[a]; r1 = img.shape[0] - t["cy"] * CELL
    c = img[r1 - N:r1, t["cx"] * CELL:t["cx"] * CELL + N][::-1]
    return (((c[..., 0] & 127) << 16) + (c[..., 1] << 8) + c[..., 2]) / 100.0 - 100.0
def alt(x, z):
    i, j = int(np.floor(x / T)), int(np.floor(z / T))
    t = tiles.get((i, j))
    if t is None: return None
    if (i, j) not in hcache: hcache[(i, j)] = relief(t)
    h = hcache[(i, j)]
    gx = np.clip((x - i * T) / T * (N - 1), 0, N - 1.001); gz = np.clip((z - j * T) / T * (N - 1), 0, N - 1.001)
    ix, iz = int(gx), int(gz); fx, fz = gx - ix, gz - iz
    return (h[iz, ix] * (1 - fx) + h[iz, ix + 1] * fx) * (1 - fz) + (h[iz + 1, ix] * (1 - fx) + h[iz + 1, ix + 1] * fx) * fz

# ---------------------------------------------------------------- batiments retenus
bats = []                                    # (tuile (i,j), polygone Unity, hauteur BD TOPO, style)
for t in META["tiles"]:
    i, j = t["i"], t["j"]
    f = RAWB / f"B_{i}_{j}.json"
    if not f.exists(): continue
    for geom, hauteur, nature, usage, leger, etat in json.loads(f.read_text(encoding="utf-8")):
        if leger or (etat and etat != "En service"): continue
        try: g = shapely.force_2d(affinity.translate(shape(geom), -OX, -OY))
        except Exception: continue
        if g.is_empty or g.area < 12: continue
        c = g.centroid
        if not (i * T <= c.x < (i + 1) * T and j * T <= c.y < (j + 1) * T): continue
        if voies.query([c.x, c.y])[0] > MARGE: continue
        r = g.minimum_rotated_rectangle
        if len(arbre_voies.query(r, predicate="dwithin", distance=4.5)): continue     # comme les blocs
        g = g.simplify(0.5)
        if g.is_empty: continue
        r_us = usage or ""
        st = (hash(int(c.x * 7 + c.y * 13)) & 3) if r_us.startswith("R") or (nature.startswith("Indiff") and (hauteur or 7) < 30) else \
             (4 + (int(c.x) & 1)) if (nature.startswith("Industriel") or r_us.startswith("Commercial") or r_us.startswith("Industriel")) else \
             6 if (r_us.startswith("Religieux") or r_us.startswith("Annexe")) else 7
        bats.append(((i, j), g, hauteur, st))
print(f"{len(bats)} batiments a moins de {MARGE:.0f} m des voies")

# ---------------------------------------------------------------- LiDAR HD (MNS 1 m) par blocs de 512 m
blocs = set()
for _, g, _, _ in bats:
    minx, miny, maxx, maxy = g.bounds
    for bi in range(int(np.floor(minx / BLOC)), int(np.floor(maxx / BLOC)) + 1):
        for bj in range(int(np.floor(miny / BLOC)), int(np.floor(maxy / BLOC)) + 1):
            blocs.add((bi, bj))
blocs = sorted(blocs)
def fetch(b):
    bi, bj = b
    dst = RAWL / f"M_{bi}_{bj}.bil"
    if dst.exists() and dst.stat().st_size == NB * NB * 4: return
    x0, y0 = OX + bi * BLOC, OY + bj * BLOC
    h = RES / 2
    url = f"{WMS}&BBOX={x0},{y0},{x0 + BLOC},{y0 + BLOC}&WIDTH={NB}&HEIGHT={NB}"
    for essai in range(10):
        try:
            d = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "ligneH-terrain/1.0"}), timeout=120).read()
            if len(d) != NB * NB * 4: raise IOError(d[:200])
            dst.write_bytes(d); return
        except Exception as e:
            print("  nouvel essai lidar", bi, bj, str(e)[:100]); time.sleep(10 + 15 * essai)
    raise SystemExit(f"echec lidar {bi} {bj}")
print(f"{len(blocs)} blocs LiDAR de {BLOC:.0f} m")
with cf.ThreadPoolExecutor(2) as ex:
    for k, _ in enumerate(ex.map(fetch, blocs)):
        if k % 100 == 0: print(f"  LiDAR {k + 1}/{len(blocs)}", flush=True)
mcache = {}
def mns(bi, bj):
    if (bi, bj) not in mcache:
        if len(mcache) > 64: mcache.clear()
        f = RAWL / f"M_{bi}_{bj}.bil"
        a = np.fromfile(f, dtype="<f4").reshape(NB, NB)[::-1] if f.exists() else np.full((NB, NB), np.nan, np.float32)
        a = a.astype(np.float64); a[(a < -50) | (a > 2000)] = np.nan
        mcache[(bi, bj)] = a                     # ligne 0 = sud
    return mcache[(bi, bj)]

def mesures(g):
    """hauteurs LiDAR dans l'emprise (toutes) et sur le bord interieur (gouttiere)"""
    minx, miny, maxx, maxy = g.bounds
    x0, z0 = np.floor(minx), np.floor(miny)
    w, h = int(np.ceil(maxx - x0)) + 1, int(np.ceil(maxy - z0)) + 1
    if w * h > 400000: return None, None
    img = Image.new("L", (w, h), 0); dr = ImageDraw.Draw(img)
    polys = list(g.geoms) if g.geom_type == "MultiPolygon" else [g]
    for p in polys:
        dr.polygon([(x - x0, y - z0) for x, y in p.exterior.coords], fill=255)
        for r in p.interiors: dr.polygon([(x - x0, y - z0) for x, y in r.coords], fill=0)
    m = np.array(img) > 127
    bord = m & ~np.array(img.filter(__import__("PIL.ImageFilter", fromlist=["MinFilter"]).MinFilter(3))).astype(bool)
    ys, xs = np.nonzero(m)
    if len(xs) < 4: return None, None
    wx, wz = x0 + xs + 0.5, z0 + ys + 0.5
    bi, bj = np.floor(wx / BLOC).astype(int), np.floor(wz / BLOC).astype(int)
    z = np.full(len(xs), np.nan)
    for key in set(zip(bi.tolist(), bj.tolist())):
        sel = (bi == key[0]) & (bj == key[1])
        a = mns(*key)
        ix = np.clip(((wx[sel] - key[0] * BLOC) / RES).astype(int), 0, NB - 1); iz = np.clip(((wz[sel] - key[1] * BLOC) / RES).astype(int), 0, NB - 1)
        z[sel] = a[iz, ix]
    zb = z[bord[ys, xs]]
    return z[np.isfinite(z)], zb[np.isfinite(zb)]

# ---------------------------------------------------------------- geometrie : murs et triangles de toit
def u16(v): return int(min(max(round(v), 0), 65535))
par_tuile = {}
n_pente = n_plat = n_sans = 0
for key, g, hauteur, st in bats:
    i, j = key
    ox, oz = i * T, j * T
    sols = [alt(x, y) for x, y in g.exterior.coords] if g.geom_type == "Polygon" else [alt(x, y) for p in g.geoms for x, y in p.exterior.coords]
    sols = [s for s in sols if s is not None]
    if not sols: continue
    base = min(sols) - 0.4
    sol = float(np.median(sols))
    zall, zb = mesures(g)
    plat = True
    if zall is not None and len(zall) > 8 and np.nanpercentile(zall, 95) > sol + 2.0:
        haut = float(np.percentile(zall, 95)); gout = float(np.percentile(zb, 15)) if len(zb) > 4 else haut
        gout = max(gout, sol + 2.0)
        r = g.minimum_rotated_rectangle
        rect = g.area / max(r.area, 1)
        if haut - gout > 1.2 and g.area < 600 and rect > 0.75 and g.geom_type == "Polygon" and not g.interiors:
            plat = False; n_pente += 1
        else:
            gout = haut; n_plat += 1
    else:
        hb = hauteur if hauteur and hauteur > 1.5 else 7.0
        haut = gout = sol + hb; n_sans += 1
    murs, toits = par_tuile.setdefault(key, ([], []))
    polys = list(g.geoms) if g.geom_type == "MultiPolygon" else [g]
    for p in polys:
        p = orient(p, 1.0)                    # contour exterieur dans le sens trigo : normale exterieure = (dz, -dx)
        for ring in [p.exterior] + list(p.interiors):
            c = list(ring.coords)
            for a, b in zip(c[:-1], c[1:]):
                murs.append((a[0] - ox, a[1] - oz, b[0] - ox, b[1] - oz, base, gout, st))
        if plat:
            rings = [np.array(p.exterior.coords)[:-1]] + [np.array(r.coords)[:-1] for r in p.interiors]
            verts = np.concatenate(rings)
            ends = np.cumsum([len(r) for r in rings]).astype(np.uint32)
            tri = earcut.triangulate_float64(verts, ends).reshape(-1, 3)
            for t3 in tri:
                toits.append([(verts[q][0] - ox, verts[q][1] - oz, haut) for q in t3])
        else:
            # toit a quatre pans : faitage sur le grand axe du rectangle minimal, raccourci d'une demi-largeur a chaque bout
            r = np.array(g.minimum_rotated_rectangle.exterior.coords)[:4]
            e1, e2 = r[1] - r[0], r[2] - r[1]
            L, l = (e1, e2) if np.linalg.norm(e1) >= np.linalg.norm(e2) else (e2, e1)
            cx, cy = r.mean(axis=0)
            ax = L / np.linalg.norm(L)
            demi = max(np.linalg.norm(L) / 2 - np.linalg.norm(l) / 2, 0.0)
            R1, R2 = np.array([cx, cy]) - ax * demi, np.array([cx, cy]) + ax * demi
            c = np.array(p.exterior.coords)[:-1]
            for k in range(len(c)):
                a, b = c[k], c[(k + 1) % len(c)]
                ra = R1 if np.dot(a - [cx, cy], ax) < 0 else R2
                rb = R1 if np.dot(b - [cx, cy], ax) < 0 else R2
                toits.append([(a[0] - ox, a[1] - oz, gout), (b[0] - ox, b[1] - oz, gout), (rb[0] - ox, rb[1] - oz, haut)])
                if not np.allclose(ra, rb):
                    toits.append([(a[0] - ox, a[1] - oz, gout), (rb[0] - ox, rb[1] - oz, haut), (ra[0] - ox, ra[1] - oz, haut)])
print(f"toits : {n_pente} en pente, {n_plat} plats (LiDAR), {n_sans} sans LiDAR")

# ---------------------------------------------------------------- images
images, cur, used, index = [], None, 1, []
def nouvelle():
    a = np.zeros((W * W, 3), np.uint8); a[0] = (128, 64, 200); return a
def octets(vals):
    out = []
    for v in vals: out += [v >> 8, v & 255]
    return out
for key in sorted(par_tuile, key=lambda k: idx_tuile[k]):
    murs, toits = par_tuile[key]
    besoin = 5 * len(murs) + 6 * len(toits)
    if cur is None or used + besoin > W * W:
        cur = nouvelle(); images.append(cur); used = 1
    dm = used
    for x0, z0, x1, z1, b, h, st in murs:
        by = octets([u16(x0 / T * 65535), u16(z0 / T * 65535), u16(x1 / T * 65535), u16(z1 / T * 65535), u16((b + 100) * 50), u16((h + 100) * 50)]) + [st, 0, 0]
        cur[used:used + 5] = np.array(by, np.uint8).reshape(5, 3); used += 5
    dt = used
    for tri in toits:
        vals = []
        for x, z, y in tri: vals += [u16(x / T * 65535), u16(z / T * 65535), u16((y + 100) * 50)]
        cur[used:used + 6] = np.array(octets(vals), np.uint8).reshape(6, 3); used += 6
    index += [idx_tuile[key], len(images) - 1, dm, len(murs), dt, len(toits)]
for k, a in enumerate(images):
    Image.fromarray(a.reshape(W, W, 3)[::-1]).save(SITE / "detail" / f"detail_{k:02d}.png", optimize=True)
META["detailMarge"] = MARGE; META["detailImages"] = len(images); META["detail"] = index
META["detailMaxMurs"] = max(index[3::6]) if index else 0; META["detailMaxToits"] = max(index[5::6]) if index else 0
json.dump(META, open(SITE / "terrain.json", "w", encoding="utf-8"), ensure_ascii=False, indent=0)
json.dump(META, open(DATA / "terrain_ligne_h.json", "w", encoding="utf-8"), ensure_ascii=False)
print(f"{len(index) // 6} tuiles, {sum(index[3::6])} murs, {sum(index[5::6])} triangles de toit, {len(images)} images, "
      f"max {META['detailMaxMurs']} murs / {META['detailMaxToits']} toits par tuile")
