"""
Signaux de la ligne H pour Unity.
  - signaux reels d'OpenStreetMap (carres FR:CARRE, semaphores FR:S, carres violets FR:CV) a moins de 25 m
    des voies de la ligne : position, sens (railway:signal:direction + sens de la voie OSM), cote ;
  - rattachement a la voie SNCF la plus proche ;
  - sur l'itineraire du train : signaux dans le sens de marche, completes par des semaphores de BAL
    reguliers la ou l'ecart depasse 1,7 km (OSM ne recense pas tous les semaphores).
Usage : python build_signaux.py <code itineraire>     (ex. OPOC)
Sortie : Assets/LigneH/Data/signaux_<code>.json
"""
import json, math, sys, pathlib
from chemins import DATA, SITE
import numpy as np
from pyproj import Transformer

H = pathlib.Path(__file__).parent
code = sys.argv[1]
to93 = Transformer.from_crs(4326, 2154, always_xy=True)
V = json.load(open(H / "out/ligne_h_voies.json", encoding="utf-8"))
ox, oy = V["origin_lambert93"]
IT = json.load(open(DATA / f"itineraire_{code}.json", encoding="utf-8"))
P = np.array(IT["points"]).reshape(-1, 3); SP = IT["spacing"]

el = json.load(open(H / "raw/osm_signaux_zone.json", encoding="utf-8"))["elements"]
nodes = {e["id"]: e for e in el if e["type"] == "node"}
ways = [e for e in el if e["type"] == "way"]

def xz(lon, lat):
    x, y = to93.transform(lon, lat); return np.array([x - ox, y - oy])

# sens de chaque voie OSM au niveau du signal (les voies sont "out body" : liste de noeuds sans geometrie)
node_dir = {}
for w in ways:
    ids = w["nodes"]
    for k, nid in enumerate(ids):
        if nid not in nodes: continue
        a = nodes.get(ids[max(k - 1, 0)]); b = nodes.get(ids[min(k + 1, len(ids) - 1)])
        node_dir[nid] = (w["id"], k, ids)
# les voisins ne sont pas tous telecharges : on retrouve la direction via la voie SNCF la plus proche
tracks = [np.array(t["points"]) for t in V["tracks"]]

def nearest_track(p):
    best = (1e9, None, None)
    for ti, T in enumerate(tracks):
        d = np.hypot(T[:, 0] - p[0], T[:, 2] - p[1])
        i = int(np.argmin(d))
        if d[i] < best[0]: best = (float(d[i]), ti, i)
    return best

def track_tangent(ti, i):
    T = tracks[ti]; a = T[max(i - 1, 0)]; b = T[min(i + 1, len(T) - 1)]
    t = np.array([b[0] - a[0], b[2] - a[2]]); return t / (np.linalg.norm(t) + 1e-9)

# direction OSM : vecteur entre les noeuds voisins de la voie (si on les a), sinon sens "forward" de la voie
def osm_way_vector(nid):
    if nid not in node_dir: return None
    wid, k, ids = node_dir[nid]
    # noeuds voisins telecharges ?
    for dk in range(1, 6):
        for a, b in ((k - dk, k + dk), (k, k + dk), (k - dk, k)):
            if 0 <= a < len(ids) and 0 <= b < len(ids) and ids[a] in nodes and ids[b] in nodes and a != b:
                pa = xz(nodes[ids[a]]["lon"], nodes[ids[a]]["lat"]); pb = xz(nodes[ids[b]]["lon"], nodes[ids[b]]["lat"])
                v = pb - pa
                if np.linalg.norm(v) > 0.5: return v / np.linalg.norm(v)
    return None

TYPES = {"FR:CARRE": "C", "FR:S": "S", "FR:CV": "CV"}
sigs = []
for n in nodes.values():
    t = n.get("tags", {})
    typ = TYPES.get(t.get("railway:signal:main"))
    if not typ: continue
    p = xz(n["lon"], n["lat"])
    d, ti, i = nearest_track(p)
    if ti is None or d > 6: continue
    tan = track_tangent(ti, i)
    wv = osm_way_vector(n["id"])
    dir_tag = t.get("railway:signal:direction", "forward")
    if wv is not None:
        v = wv if dir_tag != "backward" else -wv
        sense = 1 if np.dot(v, tan) >= 0 else -1
    else:
        sense = 1                                   # inconnu : sens de la voie SNCF
    pos = t.get("railway:signal:position", "left")
    side = 1 if pos == "right" else -1             # par defaut a gauche (circulation a gauche en France)
    T = tracks[ti]
    sigs.append({"type": typ, "src": "osm", "ref": t.get("ref", t.get("railway:signal:main:ref", "")),
                 "x": float(T[i, 0]), "y": float(T[i, 1]), "z": float(T[i, 2]),
                 "dx": float(tan[0] * sense), "dz": float(tan[1] * sense), "side": side,
                 "bridge": pos == "bridge", "itinS": -1.0})

# rattachement a l'itineraire : sur le chemin (< 3 m) et dans le sens de marche
seg = np.diff(P[:, [0, 2]], axis=0); segn = seg / (np.linalg.norm(seg, axis=1, keepdims=True) + 1e-9)
for s in sigs:
    d = np.hypot(P[:, 0] - s["x"], P[:, 2] - s["z"])
    i = int(np.argmin(d))
    if d[i] < 3.0 and np.dot(segn[min(i, len(segn) - 1)], [s["dx"], s["dz"]]) > 0.7:
        s["itinS"] = round(i * SP, 1)

# semaphores de BAL ajoutes sur l'itineraire
L = (len(P) - 1) * SP
itin = sorted(s["itinS"] for s in sigs if s["itinS"] >= 0)
marks = [150.0] + itin + [L - 60.0]                # 150 m apres le depart, et avant le heurtoir de Pontoise
added = 0
for a, b in zip(marks, marks[1:]):
    gap = b - a
    if gap <= 1700: continue
    n = int(gap // 1400)
    for k in range(1, n + 1):
        sv = a + gap * k / (n + 1)
        i = int(round(sv / SP)); i = min(max(i, 1), len(P) - 2)
        t = P[i + 1] - P[i - 1]; tt = np.array([t[0], t[2]]); tt /= np.linalg.norm(tt) + 1e-9
        sigs.append({"type": "S", "src": "gen", "ref": "", "x": float(P[i, 0]), "y": float(P[i, 1]), "z": float(P[i, 2]),
                     "dx": float(tt[0]), "dz": float(tt[1]), "side": -1, "bridge": False, "itinS": round(i * SP, 1)})
        added += 1

onit = sorted([s for s in sigs if s["itinS"] >= 0], key=lambda s: s["itinS"])
gaps = np.diff([s["itinS"] for s in onit]) if len(onit) > 1 else [0]
print(f"signaux OSM : {sum(1 for s in sigs if s['src']=='osm')} ; sur l'itineraire : {sum(1 for s in onit if s['src']=='osm')} OSM + {added} semaphores ajoutes")
print(f"itineraire : {len(onit)} signaux, ecart moyen {np.mean(gaps):.0f} m, max {np.max(gaps):.0f} m")
dst = DATA / f"signaux_{code}.json"
json.dump({"signals": sigs}, open(dst, "w", encoding="utf-8"), ensure_ascii=False, indent=0)
print("->", dst)
