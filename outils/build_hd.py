"""Photos haute definition au sol (IGN BD ORTHO, 25 cm/px) autour des voies de la ligne H.

Carres de 512 m (2048 x 2048 px) alignes sur la grille des tuiles de terrain (4 x 4 carres par tuile de 2048 m),
retenus s'ils sont a moins de MARGE m d'une voie. Le monde ne charge que ceux tout pres du joueur.

Sortie : site/hd/H_i_j.jpg (i, j : indices du carre, x = i*512, z = j*512 en repere Unity)
         + "hd" (liste [i, j, ...]) et "hdSize" dans terrain.json (lance apres build_batiments.py)
Donnees : IGN BD ORTHO (Geoplateforme, Licence Ouverte Etalab 2.0).
Usage : python build_hd.py [marge_m=150]
"""
import json, sys, time, urllib.request, concurrent.futures as cf
import numpy as np
from chemins import DATA, SITE
import pathlib

H = pathlib.Path(__file__).parent
TAILLE, PX = 512.0, 2048
MARGE = float(sys.argv[1]) if len(sys.argv) > 1 else 150.0
V = json.load(open(H / "out/ligne_h_voies.json", encoding="utf-8"))
META = json.load(open(SITE / "terrain.json", encoding="utf-8"))
OX, OY = META["originLambert93"]
DST = SITE / "hd"; DST.mkdir(exist_ok=True)
WMS = "https://data.geopf.fr/wms-r/wms?SERVICE=WMS&VERSION=1.3.0&REQUEST=GetMap&STYLES=&CRS=EPSG:2154" \
      "&LAYERS=ORTHOIMAGERY.ORTHOPHOTOS&FORMAT=image/jpeg"

carres = set()
for t in V["tracks"]:
    for x, y, z in t["points"][::2]:
        for i in range(int(np.floor((x - MARGE) / TAILLE)), int(np.floor((x + MARGE) / TAILLE)) + 1):
            for j in range(int(np.floor((z - MARGE) / TAILLE)), int(np.floor((z + MARGE) / TAILLE)) + 1):
                carres.add((i, j))
carres = sorted(carres, key=lambda c: (c[1], c[0]))
print(f"{len(carres)} carres HD de {TAILLE:.0f} m")

def job(c):
    i, j = c
    dst = DST / f"H_{i}_{j}.jpg"
    if dst.exists() and dst.stat().st_size > 1000: return
    x0, y0 = OX + i * TAILLE, OY + j * TAILLE
    url = f"{WMS}&BBOX={x0},{y0},{x0 + TAILLE},{y0 + TAILLE}&WIDTH={PX}&HEIGHT={PX}"
    for essai in range(5):
        try:
            data = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "ligneH-terrain/1.0"}), timeout=120).read()
            if len(data) < 1000: raise IOError(data[:200])
            dst.write_bytes(data); return
        except Exception as e:
            print("  nouvel essai", dst.name, e); time.sleep(3 + 5 * essai)
    raise SystemExit("echec " + dst.name)

with cf.ThreadPoolExecutor(4) as ex:
    for k, _ in enumerate(ex.map(job, carres)):
        if k % 50 == 0: print(f"  HD {k + 1}/{len(carres)}", flush=True)

META["hdSize"] = TAILLE
META["hd"] = [v for c in carres for v in c]
json.dump(META, open(SITE / "terrain.json", "w", encoding="utf-8"), ensure_ascii=False, indent=0)
json.dump(META, open(DATA / "terrain_ligne_h.json", "w", encoding="utf-8"), ensure_ascii=False)
mb = sum(f.stat().st_size for f in DST.glob("*.jpg")) / 1e6
print(f"{len(carres)} carres HD, {mb:.0f} Mo")
