"""Batiments de la ligne H (IGN BD TOPO) pour le generateur du monde VRChat.

Chaque batiment devient un bloc oriente (rectangle minimal de son emprise, hauteur BD TOPO), pose sur le relief
du terrain (memes atlas que build_terrain.py). Tous les blocs sont codes dans des images PNG (RGB, 5 texels = 15 octets
par batiment) que le shader LigneH/Batiments lit pour placer les blocs d'un maillage partage.

  octets 0-1 cx, 2-3 cz        centre dans la tuile, 0..2048 m sur 16 bits
         4-5 largeur, 6-7 long. 1/50 m
         8-9 angle               0..pi sur 16 bits
         10-11 base, 12-13 toit  (alt + 100) * 50
         14 style                0-3 habitat, 4-5 industriel/commercial, 6 public/religieux, 7 autre
  texel 0 de chaque image : calibration (128, 64, 200)

Sortie : site_terrain/batiments/bat_NN.png + liste par tuile dans terrain.json ("bat": [image, debut, nombre]).
Donnees : IGN BD TOPO (Geoplateforme, Licence Ouverte Etalab 2.0).
"""
import json, pathlib, urllib.request, urllib.parse, time, concurrent.futures as cf
from chemins import DATA, SITE
import numpy as np
from PIL import Image
from shapely.geometry import shape, LineString
from shapely import STRtree

H = pathlib.Path(__file__).parent
RAW = H / "raw/batiments"; RAW.mkdir(parents=True, exist_ok=True)
(SITE / "batiments").mkdir(exist_ok=True)
META = json.load(open(SITE / "terrain.json", encoding="utf-8"))
V = json.load(open(H / "out/ligne_h_voies.json", encoding="utf-8"))
OX, OY = META["originLambert93"]
T, N, CELL, PA = META["tile"], META["samples"], META["cell"], META["perAtlas"]
W = 2048
SLOTS = (W * W - 1) // 5
DEGAGEMENT = 4.5        # pas de bloc a moins de 4,5 m d'un axe de voie (halles, marquises)
MIN_AIRE = 12.0

# ---------------------------------------------------------------- relief (decode des atlas)
atl = {}
def relief(t):
    a = t["atlas"]
    if a not in atl:
        atl[a] = np.array(Image.open(SITE / "hauteurs" / f"atlas_{a:02d}.png")).astype(np.int64)
    img = atl[a]; r1 = img.shape[0] - t["cy"] * CELL
    c = img[r1 - N:r1, t["cx"] * CELL:t["cx"] * CELL + N][::-1]          # ligne 0 = sud
    return ((c[..., 0] << 16) + (c[..., 1] << 8) + c[..., 2]) / 100.0 - 100.0
tiles = {(t["i"], t["j"]): t for t in META["tiles"]}
hcache = {}
def alt(x, z):
    i, j = int(np.floor(x / T)), int(np.floor(z / T))
    t = tiles.get((i, j))
    if t is None: return None
    if (i, j) not in hcache: hcache[(i, j)] = relief(t)
    h = hcache[(i, j)]
    gx = np.clip((x - i * T) / T * (N - 1), 0, N - 1.001); gz = np.clip((z - j * T) / T * (N - 1), 0, N - 1.001)
    ix, iz = int(gx), int(gz); fx, fz = gx - ix, gz - iz
    return (h[iz, ix] * (1 - fx) + h[iz, ix + 1] * fx) * (1 - fz) + (h[iz + 1, ix] * (1 - fx) + h[iz + 1, ix + 1] * fx) * fz

# ---------------------------------------------------------------- voies (pour le degagement)
lines = [LineString([(p[0], p[2]) for p in t["points"]]) for t in V["tracks"] if len(t["points"]) > 1]
segs = []
for L in lines:
    c = list(L.coords)
    for k in range(0, len(c) - 1, 8):
        segs.append(LineString(c[k:k + 9]))
tree = STRtree(segs)
from scipy.spatial import cKDTree
voies_pts = cKDTree(np.concatenate([np.array(t["points"])[:, [0, 2]] for t in V["tracks"] if len(t["points"]) > 1]))
DETAIL = 400.0                       # meme marge que build_batiments_detail.py

# ---------------------------------------------------------------- telechargement WFS par tuile
WFS = "https://data.geopf.fr/wfs/ows?SERVICE=WFS&VERSION=2.0.0&REQUEST=GetFeature&TYPENAMES=BDTOPO_V3:batiment" \
      "&SRSNAME=EPSG:2154&OUTPUTFORMAT=application/json&COUNT=5000" \
      "&PROPERTYNAME=geometrie,hauteur,nature,usage_1,construction_legere,etat_de_l_objet"
def fetch(t):
    i, j = t["i"], t["j"]
    dst = RAW / f"B_{i}_{j}.json"
    if dst.exists(): return
    x0, y0 = OX + i * T, OY + j * T
    feats, start = [], 0
    while True:
        url = f"{WFS}&BBOX={x0},{y0},{x0 + T},{y0 + T},EPSG:2154&STARTINDEX={start}"
        for essai in range(6):
            try:
                d = json.loads(urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "ligneH-terrain/1.0"}), timeout=180).read())
                break
            except Exception as e:
                print("  nouvel essai", i, j, e); time.sleep(4 + 6 * essai)
        else:
            raise SystemExit(f"echec tuile {i} {j}")
        for f in d["features"]:
            p = f["properties"]
            feats.append([f["geometry"], p.get("hauteur"), p.get("nature") or "", p.get("usage_1") or "",
                          bool(p.get("construction_legere")), p.get("etat_de_l_objet") or ""])
        if len(d["features"]) < 5000: break
        start += 5000
    dst.write_text(json.dumps(feats), encoding="utf-8")

with cf.ThreadPoolExecutor(4) as ex:
    for k, _ in enumerate(ex.map(fetch, META["tiles"])):
        if k % 20 == 0: print(f"  BD TOPO {k + 1}/{len(META['tiles'])}")

# ---------------------------------------------------------------- blocs
def style(nature, usage, h, key):
    r = hash(key) & 3
    if usage.startswith("R") or nature == "Indifférenciée" and h < 30: return r             # habitat : 4 teintes
    if nature.startswith("Industriel") or usage.startswith("Commercial") or usage.startswith("Industriel"): return 4 + (r & 1)
    if usage.startswith("Religieux") or nature in ("Eglise", "Chapelle", "Château", "Tour, donjon") or usage.startswith("Annexe"): return 6
    return 7

def u16(v): v = int(round(v)); return min(max(v, 0), 65535)

recs_by_tile = {}
total = drop_voie = drop_petit = 0
for t in META["tiles"]:
    i, j = t["i"], t["j"]
    recs = []
    for geom, hauteur, nature, usage, leger, etat in json.loads((RAW / f"B_{i}_{j}.json").read_text(encoding="utf-8")):
        total += 1
        if leger or (etat and etat != "En service"): continue
        try:
            g = shape(geom)
        except Exception:
            continue
        # passage en repere Unity (x = Est - OX, z = Nord - OY), 2D
        from shapely import affinity
        g = affinity.translate(g, -OX, -OY)
        if g.is_empty or g.area < MIN_AIRE: drop_petit += 1; continue
        c = g.centroid
        if not (i * T <= c.x < (i + 1) * T and j * T <= c.y < (j + 1) * T): continue   # la tuile voisine s'en charge
        r = g.minimum_rotated_rectangle
        if r.geom_type != "Polygon": continue
        near = tree.query(r, predicate="dwithin", distance=DEGAGEMENT)
        if len(near): drop_voie += 1; continue
        pts = np.array(r.exterior.coords)[:4]
        e1, e2 = pts[1] - pts[0], pts[2] - pts[1]
        w, l = np.linalg.norm(e1), np.linalg.norm(e2)
        ang = np.arctan2(e1[1], e1[0]) % np.pi                     # direction de la largeur (axe x local)
        hs = [alt(px, pz) for px, pz in pts] + [alt(c.x, c.y)]
        hs = [h for h in hs if h is not None]
        if not hs: continue
        base = min(hs) - 0.4
        hb = hauteur if hauteur and hauteur > 1.5 else (3.0 if nature.startswith("Indiff") and g.area < 40 else 7.0)
        top = hs[-1] + min(hb, 250.0)
        st = style(nature, usage, hb, int(c.x * 7 + c.y * 13))
        if voies_pts.query([c.x, c.y])[0] <= DETAIL: st |= 128     # existe aussi en version detaillee (build_batiments_detail.py)
        recs.append((c.x - i * T, c.y - j * T, w, l, ang, base, top, st))
    recs_by_tile[(i, j)] = recs

# ---------------------------------------------------------------- images
n_all = sum(len(r) for r in recs_by_tile.values())
images, cur, used = [], None, 0
def new_img():
    a = np.zeros((W * W, 3), np.uint8); a[0] = (128, 64, 200); return a
tmax = 0
for t in META["tiles"]:
    recs = recs_by_tile[(t["i"], t["j"])]
    tmax = max(tmax, len(recs))
    if cur is None or used + len(recs) > SLOTS:
        cur = new_img(); images.append(cur); used = 0
    t["bat"] = [len(images) - 1, used, len(recs)]
    for k, (cx, cz, w, l, ang, base, top, st) in enumerate(recs):
        b = [u16(cx / T * 65535), u16(cz / T * 65535), u16(w * 50), u16(l * 50), u16(ang / np.pi * 65535),
             u16((base + 100) * 50), u16((top + 100) * 50)]
        by = []
        for v in b: by += [v >> 8, v & 255]
        by.append(st)
        s = 1 + 5 * (used + k)
        cur[s:s + 5] = np.array(by, np.uint8).reshape(5, 3)
    used += len(recs)
for n, a in enumerate(images):
    # texel k -> x = k % W, y = k // W (y vers le haut) : l'image PNG a la ligne du haut = derniere ligne
    Image.fromarray(a.reshape(W, W, 3)[::-1]).save(SITE / "batiments" / f"bat_{n:02d}.png", optimize=True)
META["batImages"] = len(images); META["batSlotsMax"] = tmax
META["credits"] = "Relief : IGN RGE ALTI ; orthophotos : IGN BD ORTHO ; batiments : IGN BD TOPO (Geoplateforme, Licence Ouverte Etalab 2.0)"
json.dump(META, open(SITE / "terrain.json", "w", encoding="utf-8"), ensure_ascii=False, indent=0)
json.dump(META, open(DATA / "terrain_ligne_h.json", "w", encoding="utf-8"), ensure_ascii=False)
print(f"{total} batiments lus, {n_all} blocs ({drop_voie} trop pres des voies, {drop_petit} trop petits), "
      f"{len(images)} images, max {tmax} par tuile")
