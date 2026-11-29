"""
Construit le chemin d'un itineraire (relation OSM) recale sur les voies SNCF affichees dans Unity.
  1. voies de la relation enchainees dans l'ordre (OpenStreetMap) ;
  2. chaque point (tous les 2 m) recale sur la voie SNCF la plus proche, en restant sur la meme voie
     tant qu'elle passe a moins de 2,5 m (les changements se font la ou les voies se rejoignent : aiguillages) ;
  3. lissage, reechantillonnage tous les 2 m ; arrets et vitesses limites.
Usage : python build_itineraire.py <relation_id> <code mission>
Sortie : Assets/LigneH/Data/itineraire_<code>.json
"""
import json, math, sys, pathlib
from chemins import DATA, SITE
import numpy as np
from pyproj import Transformer

H = pathlib.Path(__file__).parent
rel_id, code = int(sys.argv[1]), sys.argv[2]
to93 = Transformer.from_crs(4326, 2154, always_xy=True)
V = json.load(open(H / "out/ligne_h_voies.json", encoding="utf-8"))
ox, oy = V["origin_lambert93"]

rel = json.load(open(H / f"raw/osm_relation_{code.lower()}.json", encoding="utf-8"))["elements"][0]
geo = json.load(open(H / f"raw/osm_{code.lower()}_geom.json", encoding="utf-8"))["elements"]
ways = {e["id"]: e for e in geo if e["type"] == "way"}
nodes = {e["id"]: e for e in geo if e["type"] == "node"}

# ---------------------------------------------------------------- 1. enchainement des voies OSM
chain = []   # liste de (lon, lat)
last_node = None
order = [m["ref"] for m in rel["members"] if m["type"] == "way" and m["role"] == ""]
for k, wid in enumerate(order):
    w = ways[wid]; ids = w["nodes"]; g = [(p["lon"], p["lat"]) for p in w["geometry"]]
    if last_node is None:
        # sens de la premiere voie : celui qui rejoint la deuxieme
        nxt = ways[order[1]]["nodes"]
        if ids[0] in (nxt[0], nxt[-1]): ids, g = ids[::-1], g[::-1]
    elif ids[-1] == last_node:
        ids, g = ids[::-1], g[::-1]
    elif ids[0] != last_node:
        print(f"  attention : voie {wid} non raccordee a la precedente")
    chain += g if not chain else g[1:]
    last_node = ids[-1]
xs, ys = to93.transform([c[0] for c in chain], [c[1] for c in chain])
osm = np.array([[x - ox, y - oy] for x, y in zip(xs, ys)])     # (x Est, z Nord) Unity

def resample(P, step):
    D = np.diff(P, axis=0)
    flat = D[:, [0, -1]] if P.shape[1] == 3 else D      # distance a plat (x, z)
    d = np.concatenate([[0], np.cumsum(np.linalg.norm(flat, axis=1))])
    s = np.arange(0, d[-1], step)
    return np.stack([np.interp(s, d, P[:, i]) for i in range(P.shape[1])], 1), d[-1]

osm2, L = resample(osm, 2.0)
print(f"trace OSM : {L/1000:.2f} km")

# ---------------------------------------------------------------- 2. recalage sur les voies SNCF
tracks = [np.array(t["points"]) for t in V["tracks"]]        # (x, y, z)
CELL = 20.0
grid = {}
for ti, T in enumerate(tracks):
    for i in range(len(T) - 1):
        a, b = T[i], T[i + 1]
        for cx in range(int(min(a[0], b[0]) // CELL) - 1, int(max(a[0], b[0]) // CELL) + 2):
            for cz in range(int(min(a[2], b[2]) // CELL) - 1, int(max(a[2], b[2]) // CELL) + 2):
                grid.setdefault((cx, cz), []).append((ti, i))

def project(ti, i, x, z):
    a, b = tracks[ti][i], tracks[ti][i + 1]
    dx, dz = b[0] - a[0], b[2] - a[2]
    L2 = dx * dx + dz * dz
    u = 0 if L2 == 0 else max(0, min(1, ((x - a[0]) * dx + (z - a[2]) * dz) / L2))
    p = a + u * (b - a)
    return math.hypot(p[0] - x, p[2] - z), p

def nearest(x, z, only=None):
    best = (1e9, None, None)
    for seg in grid.get((int(x // CELL), int(z // CELL)), ()):
        if only is not None and seg[0] != only: continue
        d, p = project(seg[0], seg[1], x, z)
        if d < best[0]: best = (d, seg[0], p)
    return best

out, owner, cur, switches, gaps, dmax, retimed = [], [], None, 0, 0, 0.0, 0
for x, z in osm2:
    if cur is not None:
        d, ti, p = nearest(x, z, cur)
        if ti is not None and d < 2.5:
            out.append(p); owner.append(cur); dmax = max(dmax, d); continue
    d, ti, p = nearest(x, z)
    if ti is None or d > 6.0:
        gaps += 1
        out.append(np.array([x, out[-1][1] if out else 40.0, z])); owner.append(-1); cur = None; continue
    if cur is not None and ti != cur:
        switches += 1
        # aiguillage : on recule jusqu'a la pointe (voies confondues) et on suit la nouvelle voie depuis la
        last = len(out); best = None
        for j in range(last - 1, max(last - 40, 0) - 1, -1):          # jusqu'a 80 m en arriere
            if owner[j] != cur: break
            dj, tj, pj = nearest(osm2[j][0], osm2[j][1], ti)
            if tj is None: break
            sep = float(np.hypot(pj[0] - out[j][0], pj[2] - out[j][2]))
            if best is None or sep < best[0]: best = (sep, j)
        if best is not None and best[0] < 0.35:
            for j in range(best[1], last):
                _, _, pj = nearest(osm2[j][0], osm2[j][1], ti)
                out[j] = pj; owner[j] = ti
            retimed += 1
    cur = ti; out.append(p); owner.append(ti); dmax = max(dmax, d)
P = np.array(out)
print(f"  changements de voie ramenes a la pointe d'aiguille : {retimed}")
print(f"recalage : {switches} changements de voie, {gaps} points sans voie SNCF a moins de 6 m, ecart max {dmax:.1f} m")

# ---------------------------------------------------------------- 3. lissage et reechantillonnage
# changements de voie : on etale le saut lateral sur ~60 m (comme une vraie traversee)
D = P[:, [0, 2]] - osm2
jump = np.where(np.linalg.norm(np.diff(D, axis=0), axis=1) > 0.4)[0]
Ds = D.copy()
for j in jump:
    a, b = max(0, j - 15), min(len(D) - 1, j + 16)
    for i in range(a, b + 1):
        t = (i - a) / (b - a)
        t = t * t * (3 - 2 * t)                       # transition douce
        Ds[i] = D[a] * (1 - t) + D[b] * t
P[:, 0] = osm2[:, 0] + Ds[:, 0]; P[:, 2] = osm2[:, 1] + Ds[:, 1]
print(f"{len(jump)} sauts lateraux etales")
w = 7
pad = np.pad(P, ((w // 2, w // 2), (0, 0)), mode="edge")
P = np.stack([np.convolve(pad[:, i], np.ones(w) / w, mode="valid") for i in range(3)], 1)
P, L = resample(P, 2.0)
print(f"chemin final : {L/1000:.2f} km, {len(P)} points")

# vitesses limites (OSM maxspeed porte par les voies SNCF) : point de voie le plus proche
vmax = np.full(len(P), 0, dtype=int)
for i, (x, y, z) in enumerate(P):
    d, ti, p = nearest(x, z)
    if ti is None: continue
    t = V["tracks"][ti]
    j = int(np.argmin(np.hypot(tracks[ti][:, 0] - x, tracks[ti][:, 2] - z)))
    for a, b, v in t["vmax_runs"]:
        if a <= j <= b: vmax[i] = v
for i in range(1, len(vmax)):              # trous : on garde la valeur precedente
    if vmax[i] == 0: vmax[i] = vmax[i - 1]
vmax[vmax == 0] = 90
vmax = np.minimum(vmax, 140)               # Z 50000 : 140 km/h

# arrets
stops = []
for m in rel["members"]:
    if m["type"] != "node": continue
    n = nodes[m["ref"]]
    x, y = to93.transform(n["lon"], n["lat"])
    x, z = x - ox, y - oy
    i = int(np.argmin(np.hypot(P[:, 0] - x, P[:, 2] - z)))
    stops.append({"name": n["tags"].get("name", "?").replace(" - Voie 36", ""), "s": round(i * 2.0, 1),
                  "role": m["role"], "dist": round(float(np.hypot(P[i, 0] - x, P[i, 2] - z)), 1)})
for s in stops: print(f"  arret {s['name']:<40} s = {s['s']/1000:6.2f} km  (a {s['dist']} m du trace)")

dst = DATA / f"itineraire_{code}.json"
json.dump({"code": code, "name": rel["tags"].get("name", ""), "spacing": 2.0, "length": round(float(L), 1),
           "points": [round(float(c), 2) for p in P for c in p], "vmax": [int(v) for v in vmax],
           "stopNames": [s["name"] for s in stops], "stopS": [s["s"] for s in stops]},
          open(dst, "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
print("->", dst)
