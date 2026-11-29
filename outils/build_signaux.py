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

# sens des voies OSM au droit de chaque noeud : geometrie complete (raw/osm_rails_ligne.json)
sens_noeud = {}
for w in json.load(open(H / "raw/osm_rails_ligne.json", encoding="utf-8"))["elements"]:
    g = w.get("geometry")
    if w.get("type") != "way" or not g or len(g) < 2: continue
    for k, nid in enumerate(w["nodes"]):
        a, b = g[max(k - 1, 0)], g[min(k + 1, len(g) - 1)]
        v = xz(b["lon"], b["lat"]) - xz(a["lon"], a["lat"])
        if np.linalg.norm(v) > 0.1: sens_noeud.setdefault(nid, v / np.linalg.norm(v))

# direction OSM : vecteur entre les noeuds voisins de la voie (si on les a), sinon sens "forward" de la voie
def osm_way_vector(nid):
    if nid in sens_noeud: return sens_noeud[nid]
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
sans_sens = []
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
        sans_sens.append(t.get("ref", n["id"]))
    pos = t.get("railway:signal:position", "left")
    side = 1 if pos == "right" else -1             # par defaut a gauche (circulation a gauche en France)
    T = tracks[ti]
    sigs.append({"type": typ, "src": "osm", "ref": t.get("ref", t.get("railway:signal:main:ref", "")),
                 "x": float(T[i, 0]), "y": float(T[i, 1]), "z": float(T[i, 2]),
                 "dx": float(tan[0] * sense), "dz": float(tan[1] * sense), "side": side,
                 "bridge": pos in ("bridge", "overhead"), "itinS": -1.0, "cote_osm": pos in ("left", "right")})
print(f"sens inconnu (sens de la voie par defaut) : {len(sans_sens)} {sans_sens[:10]}")

# ---------------------------------------------------------------- voies voisines, mats et potences
DEGAGEMENT = 4.2     # m : axe d'une voie voisine / axe de la voie du signal, du cote du mat (mat a ~2,4 m + demi-train)
PORTEE = {1: 4.6, 2: 7.6, 3: 13.6, 4: 18.6, 5: 23.6}   # m : bout de la poutre des potences TPF2 FR (mat a ~3,4 m)

def voisines(p, f):
    """decalages lateraux (m, + a droite) des voies paralleles au droit du point p (vers f)"""
    d = np.array([f[1], -f[0]]); out = []
    for ti, T in enumerate(tracks):
        dd = np.hypot(T[:, 0] - p[0], T[:, 2] - p[1]); i = int(np.argmin(dd))
        if dd[i] > 30: continue
        q = np.array([T[i, 0], T[i, 2]]) - p
        if abs(np.dot(q, f)) > 10 or abs(np.dot(track_tangent(ti, i), f)) < 0.9: continue
        out.append((float(np.dot(q, d)), ti))
    return out

def libre(p, f, cote, mini=1.0, maxi=DEGAGEMENT):
    """aucune voie entre mini et maxi m du cote 'cote' (+1 droite, -1 gauche)"""
    return not any(mini < o * cote < maxi for o, _ in voisines(p, f))

# mats au sol : du cote demande par OSM, sinon a gauche ; si une voie voisine est trop pres, on change de cote,
# et si les deux cotes sont encombres le signal passe sur une potence (comme sur le terrain)
deplaces = sur_potence = 0
for s_ in sigs:
    if s_["bridge"]: continue
    p = np.array([s_["x"], s_["z"]]); f = np.array([s_["dx"], s_["dz"]])
    if libre(p, f, s_["side"]): continue
    if not s_.get("cote_osm") and libre(p, f, -s_["side"]): s_["side"] = -s_["side"]; deplaces += 1
    elif not libre(p, f, s_["side"]): s_["bridge"] = True; sur_potence += 1
print(f"mats au sol : {deplaces} passes de l'autre cote, {sur_potence} mis sur potence (voies voisines trop proches)")

# rattachement a l'itineraire : sur le chemin (< 3 m) et dans le sens de marche
seg = np.diff(P[:, [0, 2]], axis=0); segn = seg / (np.linalg.norm(seg, axis=1, keepdims=True) + 1e-9)
for s in sigs:
    d = np.hypot(P[:, 0] - s["x"], P[:, 2] - s["z"])
    i = int(np.argmin(d))
    if d[i] < 3.0 and np.dot(segn[min(i, len(segn) - 1)], [s["dx"], s["dz"]]) > 0.7:
        s["itinS"] = round(i * SP, 1)

# ---------------------------------------------------------------- potences : signaux "bridge" groupes par portique
potences = []
def grouper_potences():
    B = [s_ for s_ in sigs if s_["bridge"]]
    vus = set()
    for i, a in enumerate(B):
        if i in vus: continue
        fa = np.array([a["dx"], a["dz"]]); pa = np.array([a["x"], a["z"]])
        g = [a]; vus.add(i)
        for j in range(i + 1, len(B)):
            b = B[j]
            if j in vus or b["dx"] * a["dx"] + b["dz"] * a["dz"] < 0.8: continue
            q = np.array([b["x"], b["z"]]) - pa
            if abs(np.dot(q, fa)) < 15 and abs(np.dot(q, [fa[1], -fa[0]])) < 22: g.append(b); vus.add(j)
        # les signaux du groupe sont ramenes sur la ligne de la potence (le long de leur voie)
        for b in g:
            q = np.array([b["x"], b["z"]]) - pa; t = float(np.dot(q, fa))
            if abs(t) > 0.05:
                T = tracks[b["_ti"]]; dd = np.hypot(T[:, 0] - (b["x"] - fa[0] * t), T[:, 2] - (b["z"] - fa[1] * t)); k = int(np.argmin(dd))
                b["x"], b["y"], b["z"] = float(T[k, 0]), float(T[k, 1]), float(T[k, 2])
        d = np.array([fa[1], -fa[0]])
        lat = [float(np.dot(np.array([b["x"], b["z"]]) - pa, d)) for b in g]
        gauche, droite = min(lat), max(lat)
        # mat a gauche de la voie la plus a gauche, sauf si une voie (hors du groupe) l'y gene
        o = g[int(np.argmin(lat))]; po = np.array([o["x"], o["z"]])
        cote = "G"
        if not libre(po, fa, -1, 1.5, 5.5):
            o2 = g[int(np.argmax(lat))]
            if libre(np.array([o2["x"], o2["z"]]), fa, 1, 1.5, 5.5): cote, o = "D", o2
        besoin = droite - gauche + 0.5
        n = next((k for k in (1, 2, 3, 4, 5) if PORTEE[k] >= besoin), 5)
        potences.append({"model": f"SNCF_Potence_{n}V_{cote}", "x": o["x"], "y": o["y"], "z": o["z"], "dx": a["dx"], "dz": a["dz"],
                         "signaux": len(g)})
for s_ in sigs:
    if s_["bridge"]:
        p = np.array([s_["x"], s_["z"]]); s_["_ti"] = nearest_track(p)[1]
grouper_potences()
for s_ in sigs: s_.pop("_ti", None); s_.pop("cote_osm", None)
from collections import Counter
print(f"potences : {len(potences)} pour {sum(1 for s_ in sigs if s_['bridge'])} signaux ; modeles {dict(Counter(p['model'] for p in potences))}")

# rattachement a l'itineraire (apres le recalage des signaux sur leur potence)
for s_ in sigs:
    d = np.hypot(P[:, 0] - s_["x"], P[:, 2] - s_["z"])
    i = int(np.argmin(d))
    s_["itinS"] = round(i * SP, 1) if d[i] < 3.0 and np.dot(segn[min(i, len(segn) - 1)], [s_["dx"], s_["dz"]]) > 0.7 else -1.0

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
        side = -1 if libre(P[i, [0, 2]], tt, -1) else (1 if libre(P[i, [0, 2]], tt, 1) else -1)
        sigs.append({"type": "S", "src": "gen", "ref": "", "x": float(P[i, 0]), "y": float(P[i, 1]), "z": float(P[i, 2]),
                     "dx": float(tt[0]), "dz": float(tt[1]), "side": side, "bridge": False, "itinS": round(i * SP, 1)})
        added += 1

onit = sorted([s for s in sigs if s["itinS"] >= 0], key=lambda s: s["itinS"])
gaps = np.diff([s["itinS"] for s in onit]) if len(onit) > 1 else [0]
print(f"signaux OSM : {sum(1 for s in sigs if s['src']=='osm')} ; sur l'itineraire : {sum(1 for s in onit if s['src']=='osm')} OSM + {added} semaphores ajoutes")
print(f"itineraire : {len(onit)} signaux, ecart moyen {np.mean(gaps):.0f} m, max {np.max(gaps):.0f} m")
dst = DATA / f"signaux_{code}.json"
json.dump({"signals": sigs, "potences": potences}, open(dst, "w", encoding="utf-8"), ensure_ascii=False, indent=0)
print("->", dst)
