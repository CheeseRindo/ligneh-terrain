"""Terrain de la ligne H pour le "generateur" du monde VRChat.

Produit un site statique (dossier site_terrain/, a publier sur GitHub Pages) :
  hauteurs/atlas_NN.png   relief IGN RGE ALTI, 16 tuiles de 2048 m par image (511 x 511 echantillons par tuile dans une case
                          de 512 px, pas de 4,016 m, pixel de calibration (128, 64, 200) au coin haut-droit de la case, bords partages avec les tuiles voisines), altitude codee sur 24 bits :
                          cm = (alt + 100) * 100  ->  R = cm >> 16, G = (cm >> 8) & 255, B = cm & 255
                          bit 7 du rouge (128) : eau (BD TOPO surface_hydrographique, permanente, en surface)
  photos/T_i_j.jpg        orthophoto IGN BD ORTHO, 2048 x 2048 px (1 m/px) par tuile
  terrain.json            liste des tuiles (aussi copiee dans Assets/LigneH/Data/terrain_ligne_h.json)

Tuile (i, j) : x (Est) de i*2048 a (i+1)*2048, z (Nord) de j*2048 a (j+1)*2048, repere Unity (origine Paris-Nord).
Sous les voies (hors ponts et tunnels) le relief est cale juste sous le ballast et raccorde en douceur.
Donnees : IGN Geoplateforme, Licence Ouverte Etalab 2.0.

Usage : python build_terrain.py [marge_m=1500]   puis  python build_batiments.py  (terrain.json est reecrit)
"""
import json, sys, pathlib, urllib.request, concurrent.futures as cf, time
from chemins import DATA, SITE
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree

H = pathlib.Path(__file__).parent
RAW = H / "raw/terrain"; RAW.mkdir(parents=True, exist_ok=True)
(SITE / "hauteurs").mkdir(parents=True, exist_ok=True); (SITE / "photos").mkdir(parents=True, exist_ok=True)

TILE = 2048.0
N = 511                         # echantillons de relief par cote de tuile
CELL = 512                      # case de l'atlas (la derniere ligne/colonne porte le pixel de calibration)
STEP = TILE / (N - 1)
PHOTO = 2048
PER_ATLAS = 4                   # 4 x 4 tuiles par atlas de 2048 px
MARGE = float(sys.argv[1]) if len(sys.argv) > 1 else 1500.0
BALLAST = 0.40                  # dessous du ballast sous le niveau de la voie
PLAT_R, RACC_R = 2.8, 14.0      # plateforme plate, puis raccordement au terrain naturel
MAX_REMBLAI = 4.0               # au-dela : pont non repere, on ne remblaie pas

V = json.load(open(H / "out/ligne_h_voies.json", encoding="utf-8"))
OX, OY = V["origin_lambert93"]
WMS = "https://data.geopf.fr/wms-r/wms?SERVICE=WMS&VERSION=1.3.0&REQUEST=GetMap&STYLES=&CRS=EPSG:2154"

# ---------------------------------------------------------------- points de voie (sans les ponts)
pts, ys = [], []
tiles = set()
for t in V["tracks"]:
    p = np.array(t["points"], dtype=float)
    skip = np.zeros(len(p), bool)
    # ponts et vrais tunnels : le relief reste naturel (dessous / dessus) ; les halles de gare ("covered") sont aplanies
    for a, b in t["bridges"] + t["tunnels"]:
        skip[max(0, a - 2): b + 3] = True
    for x, y, z in p[::4]:
        for i in range(int(np.floor((x - MARGE) / TILE)), int(np.floor((x + MARGE) / TILE)) + 1):
            for j in range(int(np.floor((z - MARGE) / TILE)), int(np.floor((z + MARGE) / TILE)) + 1):
                tiles.add((i, j))
    # densifie a 1 m pour une distance precise
    for k in range(len(p) - 1):
        if skip[k] or skip[k + 1]: continue
        a, b = p[k], p[k + 1]
        n = max(1, int(np.hypot(b[0] - a[0], b[2] - a[2])))
        f = np.arange(n)[:, None] / n
        seg = a + (b - a) * f
        pts.append(seg[:, [0, 2]]); ys.append(seg[:, 1])
pts = np.concatenate(pts); ys = np.concatenate(ys)
tree = cKDTree(pts)
tiles = sorted(tiles, key=lambda t: (t[1], t[0]))
print(f"{len(tiles)} tuiles de {TILE:.0f} m, {len(pts)} points de voie")

def fetch(url, dst):
    if dst.exists() and dst.stat().st_size > 1000: return
    for essai in range(5):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "ligneH-terrain/1.0"})
            data = urllib.request.urlopen(req, timeout=120).read()
            if len(data) < 1000: raise IOError(data[:200])
            dst.write_bytes(data); return
        except Exception as e:
            print("  nouvel essai", dst.name, e); time.sleep(3 + 5 * essai)
    raise SystemExit("echec " + dst.name)

def l93(i, j):
    return OX + i * TILE, OY + j * TILE

WFS_EAU = ("https://data.geopf.fr/wfs/ows?SERVICE=WFS&VERSION=2.0.0&REQUEST=GetFeature"
           "&TYPENAMES=BDTOPO_V3:surface_hydrographique&SRSNAME=EPSG:2154&OUTPUTFORMAT=application/json&COUNT=5000"
           "&PROPERTYNAME=geometrie,persistance,position_par_rapport_au_sol")

def fetch_eau(i, j):
    dst = RAW / f"E_{i}_{j}.json"
    if dst.exists(): return
    x0, y0 = l93(i, j)
    for essai in range(10):
        try:
            d = json.loads(urllib.request.urlopen(urllib.request.Request(
                f"{WFS_EAU}&BBOX={x0},{y0},{x0 + TILE},{y0 + TILE},EPSG:2154", headers={"User-Agent": "ligneH-terrain/1.0"}), timeout=120).read())
            polys = []
            for f in d["features"]:
                pr = f["properties"]
                if pr.get("persistance") not in (None, "Permanent") or str(pr.get("position_par_rapport_au_sol", "0")) not in ("0", "None"): continue
                g = f["geometry"]
                for poly in (g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]):
                    polys.append([[(c[0], c[1]) for c in ring] for ring in poly])
            dst.write_text(json.dumps(polys)); return
        except Exception as e:
            print("  nouvel essai eau", i, j, e); time.sleep(10 + 15 * essai)     # 429 : le service IGN limite le debit
    raise SystemExit(f"echec eau {i} {j}")                                        # jamais un masque vide par erreur

def masque_eau(i, j):
    x0, y0 = l93(i, j)
    img = Image.new("L", (N, N), 0); dr = ImageDraw.Draw(img)
    for poly in json.loads((RAW / f"E_{i}_{j}.json").read_text()):
        for k, ring in enumerate(poly):
            pts = [((x - x0) / STEP, (y - y0) / STEP) for x, y in ring]
            if len(pts) >= 3: dr.polygon(pts, fill=255 if k == 0 else 0)
    return np.array(img) > 127                           # ligne 0 = sud (comme le relief)

def job(t):
    i, j = t
    x0, y0 = l93(i, j)
    h = STEP / 2       # bbox elargie d'un demi-pas : centres des pixels sur la grille (bords partages)
    fetch(f"{WMS}&LAYERS=ELEVATION.ELEVATIONGRIDCOVERAGE.HIGHRES&FORMAT=image/x-bil;bits=32"
          f"&BBOX={x0 - h},{y0 - h},{x0 + TILE + h},{y0 + TILE + h}&WIDTH={N}&HEIGHT={N}", RAW / f"H_{i}_{j}.bil")
    fetch(f"{WMS}&LAYERS=ORTHOIMAGERY.ORTHOPHOTOS&FORMAT=image/jpeg"
          f"&BBOX={x0},{y0},{x0 + TILE},{y0 + TILE}&WIDTH={PHOTO}&HEIGHT={PHOTO}", SITE / "photos" / f"T_{i}_{j}.jpg")

with cf.ThreadPoolExecutor(4) as ex:
    for k, _ in enumerate(ex.map(job, tiles)):
        if k % 20 == 0: print(f"  telechargement {k + 1}/{len(tiles)}")
for k, (i, j) in enumerate(tiles):                   # surfaces d'eau : une requete a la fois (debit limite par l'IGN)
    if not (RAW / f"E_{i}_{j}.json").exists(): fetch_eau(i, j); time.sleep(0.3)
    if k % 40 == 0: print(f"  eau {k + 1}/{len(tiles)}", flush=True)

# ---------------------------------------------------------------- relief cale sous les voies, encodage, atlas
def relief(i, j):
    a = np.fromfile(RAW / f"H_{i}_{j}.bil", dtype="<f4").reshape(N, N)[::-1].astype(np.float64)   # ligne 0 = sud
    bad = (a < -50) | (a > 2000)
    if bad.any(): a[bad] = np.median(a[~bad]) if (~bad).any() else 0.0
    k = np.arange(N) * STEP
    gx, gz = np.meshgrid(i * TILE + k, j * TILE + k)
    d, idx = tree.query(np.c_[gx.ravel(), gz.ravel()], distance_upper_bound=RACC_R)
    ok = np.isfinite(d)
    if ok.any():
        flat = a.ravel()
        cible = ys[idx[ok]] - BALLAST
        nat = flat[ok]
        w = np.clip((d[ok] - PLAT_R) / (RACC_R - PLAT_R), 0, 1); w = w * w * (3 - 2 * w)
        new = cible * (1 - w) + nat * w
        # on deblaie toujours ; on ne remblaie que de quelques metres (sinon c'est un pont)
        keep = (cible - nat) > MAX_REMBLAI
        new[keep] = nat[keep]
        flat[ok] = new
        a = flat.reshape(N, N)
    return a

index = []
atlases = {}
for n, (i, j) in enumerate(tiles):
    at, c = divmod(n, PER_ATLAS * PER_ATLAS)
    cx, cy = c % PER_ATLAS, c // PER_ATLAS
    if at not in atlases: atlases[at] = np.zeros((PER_ATLAS * CELL, PER_ATLAS * CELL, 3), np.uint8)
    a = relief(i, j)
    cm = np.clip(np.round((a + 100.0) * 100.0), 0, 2 ** 24 - 1).astype(np.int64)
    rgb = np.stack([(cm >> 16) & 255, (cm >> 8) & 255, cm & 255], -1).astype(np.uint8)
    rgb[masque_eau(i, j), 0] |= 128                       # eau
    # image : ligne du haut = nord ; dans l'atlas la cellule (cx, cy) part du bas (v croissant vers le nord)
    A = atlases[at]
    r1 = A.shape[0] - cy * CELL
    A[r1 - N:r1, cx * CELL:cx * CELL + N] = rgb[::-1]
    A[r1 - CELL, cx * CELL + CELL - 1] = (128, 64, 200)     # calibration : texel (CELL-1, CELL-1) de la case
    index.append({"i": i, "j": j, "atlas": at, "cx": cx, "cy": cy,
                  "hmin": round(float(a.min()), 2), "hmax": round(float(a.max()), 2)})
for at, A in atlases.items():
    Image.fromarray(A).save(SITE / "hauteurs" / f"atlas_{at:02d}.png", optimize=True)

meta = {"tile": TILE, "samples": N, "cell": CELL, "perAtlas": PER_ATLAS, "atlasCount": len(atlases),
        "originLambert93": [OX, OY], "encoding": "cm=(alt+100)*100, R<<16|G<<8|B",
        "credits": "Relief : IGN RGE ALTI ; orthophotos : IGN BD ORTHO (Geoplateforme, Licence Ouverte Etalab 2.0)",
        "tiles": index}
json.dump(meta, open(SITE / "terrain.json", "w", encoding="utf-8"), ensure_ascii=False, indent=0)
json.dump(meta, open(DATA / "terrain_ligne_h.json", "w", encoding="utf-8"), ensure_ascii=False)
(SITE / "index.html").write_text(
    "<!doctype html><meta charset=utf-8><title>Terrain ligne H</title>"
    "<h1>Terrain de la ligne H (monde VRChat)</h1><p>Tuiles de relief et d'orthophotos lues par le monde.</p>"
    "<p>Source : IGN - RGE ALTI et BD ORTHO, Geoplateforme, Licence Ouverte Etalab 2.0.</p>", encoding="utf-8")
(SITE / ".nojekyll").write_text("")
mb = sum(f.stat().st_size for f in SITE.rglob("*") if f.is_file()) / 1e6
print(f"{len(tiles)} tuiles, {len(atlases)} atlas de relief, site : {mb:.0f} Mo")
