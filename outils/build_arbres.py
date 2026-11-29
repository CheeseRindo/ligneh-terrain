"""Arbres et buissons de la ligne H pour le monde VRChat.

Sources : IGN BD TOPO zone_de_vegetation (forets, bois, haies, peupleraies, landes) remplies au hasard selon une densite
par nature, et arbres isoles d'OpenStreetMap (natural=tree, raw/osm_arbres.json). Gardes entre 6 m et MARGE m des voies.
Chaque arbre est code sur 3 texels RGB (9 octets) dans des images PNG, groupes par cases de 256 m :
  x16, z16 (dans la case), base16 ((alt + 100) * 50), hauteur8 (0,25 m), type8 (0 feuillu, 1 conifere, 2 buisson,
  3 peuplier), alea8 ; texel 0 de chaque image = calibration (128, 64, 200).
Sortie : site/arbres/arbres_NN.png ; "arbres" = [ci, cj, image, debut, nombre, ...] dans terrain.json.
Donnees : IGN BD TOPO (Licence Ouverte Etalab 2.0), (c) contributeurs OpenStreetMap (ODbL).
Usage : python build_arbres.py [marge_m=600]   (apres build_terrain.py)
"""
import json, sys, time, urllib.request, concurrent.futures as cf, pathlib
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
from shapely.geometry import shape
from shapely import contains_xy, prepare
from pyproj import Transformer
from chemins import DATA, SITE

H = pathlib.Path(__file__).parent
MARGE = float(sys.argv[1]) if len(sys.argv) > 1 else 600.0
CASE, MAXCASE, W = 256.0, 4096, 2048
RAW = H / "raw/vegetation"; RAW.mkdir(parents=True, exist_ok=True)
(SITE / "arbres").mkdir(exist_ok=True)
META = json.load(open(SITE / "terrain.json", encoding="utf-8"))
V = json.load(open(H / "out/ligne_h_voies.json", encoding="utf-8"))
OX, OY = META["originLambert93"]
T, N, CELL = META["tile"], META["samples"], META["cell"]
rng = np.random.default_rng(42)

# nature BD TOPO -> (arbres par m2, type, hauteur min, max)
NATURES = {
    "Forêt fermée de feuillus": (1 / 45, 0, 12, 24), "Forêt fermée mixte": (1 / 45, 0, 12, 24),
    "Forêt fermée de conifères": (1 / 35, 1, 14, 26), "Forêt ouverte": (1 / 120, 0, 8, 18),
    "Bois": (1 / 50, 0, 10, 20), "Peupleraie": (1 / 40, 3, 18, 28), "Haie": (1 / 12, 2, 2.5, 6),
    "Lande ligneuse": (1 / 25, 2, 1.0, 3), "Verger": (1 / 60, 0, 4, 7),
}

# ---------------------------------------------------------------- voies (distance)
pts = np.concatenate([np.array(t["points"])[:, [0, 2]] for t in V["tracks"] if len(t["points"]) > 1])
voies = cKDTree(pts)

# ---------------------------------------------------------------- relief (decode des atlas, comme build_batiments)
atl, hcache = {}, {}
tiles = {(t["i"], t["j"]): t for t in META["tiles"]}
def relief(t):
    a = t["atlas"]
    if a not in atl: atl[a] = np.array(Image.open(SITE / "hauteurs" / f"atlas_{a:02d}.png")).astype(np.int64)
    img = atl[a]; r1 = img.shape[0] - t["cy"] * CELL
    c = img[r1 - N:r1, t["cx"] * CELL:t["cx"] * CELL + N][::-1]
    return (((c[..., 0] & 127) << 16) + (c[..., 1] << 8) + c[..., 2]) / 100.0 - 100.0, (c[..., 0] & 128) > 0
def alt_eau(x, z):
    """altitudes et masque d'eau (plus proche echantillon) pour des tableaux de points"""
    ti, tj = np.floor(x / T).astype(int), np.floor(z / T).astype(int)
    h = np.full(len(x), np.nan); eau = np.zeros(len(x), bool)
    for key in set(zip(ti.tolist(), tj.tolist())):
        t = tiles.get(key)
        if t is None: continue
        if key not in hcache: hcache[key] = relief(t)
        hh, ee = hcache[key]
        m = (ti == key[0]) & (tj == key[1])
        gx = np.clip((x[m] - key[0] * T) / T * (N - 1), 0, N - 1.001); gz = np.clip((z[m] - key[1] * T) / T * (N - 1), 0, N - 1.001)
        ix, iz = gx.astype(int), gz.astype(int); fx, fz = gx - ix, gz - iz
        h[m] = (hh[iz, ix] * (1 - fx) + hh[iz, ix + 1] * fx) * (1 - fz) + (hh[iz + 1, ix] * (1 - fx) + hh[iz + 1, ix + 1] * fx) * fz
        eau[m] = ee[np.rint(gz).astype(int), np.rint(gx).astype(int)]
    return h, eau

# ---------------------------------------------------------------- vegetation BD TOPO par tuile
WFS = ("https://data.geopf.fr/wfs/ows?SERVICE=WFS&VERSION=2.0.0&REQUEST=GetFeature&TYPENAMES=BDTOPO_V3:zone_de_vegetation"
       "&SRSNAME=EPSG:2154&OUTPUTFORMAT=application/json&COUNT=5000&PROPERTYNAME=geometrie,nature")
def fetch(t):
    i, j = t["i"], t["j"]
    dst = RAW / f"V_{i}_{j}.json"
    if dst.exists(): return
    x0, y0 = OX + i * T, OY + j * T
    feats, start = [], 0
    while True:
        for essai in range(10):
            try:
                d = json.loads(urllib.request.urlopen(urllib.request.Request(
                    f"{WFS}&BBOX={x0},{y0},{x0 + T},{y0 + T},EPSG:2154&STARTINDEX={start}", headers={"User-Agent": "ligneH-terrain/1.0"}), timeout=180).read())
                break
            except Exception as e:
                print("  nouvel essai", i, j, e); time.sleep(10 + 15 * essai)
        else:
            raise SystemExit(f"echec vegetation {i} {j}")
        feats += [[f["geometry"], f["properties"].get("nature") or ""] for f in d["features"]]
        if len(d["features"]) < 5000: break
        start += 5000
    dst.write_text(json.dumps(feats), encoding="utf-8")

with cf.ThreadPoolExecutor(2) as ex:
    for k, _ in enumerate(ex.map(fetch, META["tiles"])):
        if k % 40 == 0: print(f"  vegetation {k + 1}/{len(META['tiles'])}", flush=True)

X, Z, TY, HT = [], [], [], []
vus = set()
for t in META["tiles"]:
    for geom, nature in json.loads((RAW / f"V_{t['i']}_{t['j']}.json").read_text(encoding="utf-8")):
        if nature not in NATURES: continue
        g = shape(geom)
        key = (round(g.centroid.x, 1), round(g.centroid.y, 1), round(g.area))
        if key in vus: continue                         # polygone a cheval sur deux tuiles
        vus.add(key)
        dens, ty, h0, h1 = NATURES[nature]
        minx, miny, maxx, maxy = g.bounds
        # pas de calcul inutile loin des voies
        cx, cy = (minx + maxx) / 2 - OX, (miny + maxy) / 2 - OY
        if voies.query([cx, cy])[0] > MARGE + max(maxx - minx, maxy - miny): continue
        n = int(min(g.area * dens, 200000))
        if n < 1: continue
        prepare(g)
        px = rng.uniform(minx, maxx, int(n * (maxx - minx) * (maxy - miny) / max(g.area, 1) + 4))
        py = rng.uniform(miny, maxy, len(px))
        ok = contains_xy(g, px, py)
        px, py = px[ok][:n], py[ok][:n]
        X.append(px - OX); Z.append(py - OY); TY.append(np.full(len(px), ty)); HT.append(rng.uniform(h0, h1, len(px)))

# arbres isoles OSM
fo = H / "raw/osm_arbres.json"
if fo.exists():
    el = [e for e in json.load(open(fo, encoding="utf-8"))["elements"] if e["type"] == "node"]
    if el:
        to93 = Transformer.from_crs(4326, 2154, always_xy=True)
        ex_, ey_ = to93.transform([e["lon"] for e in el], [e["lat"] for e in el])
        X.append(np.array(ex_) - OX); Z.append(np.array(ey_) - OY); TY.append(np.zeros(len(el))); HT.append(rng.uniform(8, 16, len(el)))
        print(f"  {len(el)} arbres isoles OSM")

X, Z, TY, HT = np.concatenate(X), np.concatenate(Z), np.concatenate(TY).astype(int), np.concatenate(HT)
d, _ = voies.query(np.c_[X, Z], distance_upper_bound=MARGE)
garde = np.isfinite(d) & (d > 6.0)
X, Z, TY, HT = X[garde], Z[garde], TY[garde], HT[garde]
BASE, EAU = alt_eau(X, Z)
garde = np.isfinite(BASE) & ~EAU
X, Z, TY, HT, BASE = X[garde], Z[garde], TY[garde], HT[garde], BASE[garde]
print(f"{len(X)} arbres entre 6 et {MARGE:.0f} m des voies")

# ---------------------------------------------------------------- cases de 256 m et images
CI, CJ = np.floor(X / CASE).astype(int), np.floor(Z / CASE).astype(int)
ordre = np.lexsort((CI, CJ))
X, Z, TY, HT, BASE, CI, CJ = X[ordre], Z[ordre], TY[ordre], HT[ordre], BASE[ordre], CI[ordre], CJ[ordre]
cles = np.stack([CI, CJ], 1)
debuts = np.r_[0, np.nonzero(np.any(np.diff(cles, axis=0) != 0, axis=1))[0] + 1, len(X)]
SLOTS = (W * W - 1) // 3
images, cur, used, index = [], None, 0, []
def u16(v): return np.clip(np.rint(v), 0, 65535).astype(np.int64)
for a, b in zip(debuts[:-1], debuts[1:]):
    sel = np.arange(a, b)
    if len(sel) > MAXCASE: sel = np.sort(rng.choice(sel, MAXCASE, replace=False))
    n = len(sel)
    if cur is None or used + n > SLOTS:
        cur = np.zeros((W * W, 3), np.uint8); cur[0] = (128, 64, 200); images.append(cur); used = 0
    ci, cj = int(CI[a]), int(CJ[a])
    x = u16((X[sel] - ci * CASE) / CASE * 65535); z = u16((Z[sel] - cj * CASE) / CASE * 65535)
    base = u16((BASE[sel] + 100) * 50); h = np.clip(np.rint(HT[sel] * 4), 1, 255).astype(np.int64)
    ty = TY[sel].astype(np.int64); al = rng.integers(0, 256, n)
    by = np.stack([x >> 8, x & 255, z >> 8, z & 255, base >> 8, base & 255, h, ty, al], 1).astype(np.uint8)
    s0 = 1 + 3 * used
    cur[s0:s0 + 3 * n] = by.reshape(n * 3, 3)
    index += [ci, cj, len(images) - 1, used, n]
    used += n
for k, a in enumerate(images):
    Image.fromarray(a.reshape(W, W, 3)[::-1]).save(SITE / "arbres" / f"arbres_{k:02d}.png", optimize=True)
META["arbreCase"] = CASE; META["arbresImages"] = len(images); META["arbresMax"] = MAXCASE; META["arbres"] = index
json.dump(META, open(SITE / "terrain.json", "w", encoding="utf-8"), ensure_ascii=False, indent=0)
json.dump(META, open(DATA / "terrain_ligne_h.json", "w", encoding="utf-8"), ensure_ascii=False)
print(f"{len(index) // 5} cases, {len(images)} images, {sum(index[4::5])} arbres affiches")
