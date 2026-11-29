"""Recale les voies SNCF de la gare de Paris-Nord sur les voies OpenStreetMap.

Dans le fichier de formes SNCF, les voies a quai de Paris-Nord sont schematiques : elles sont decalees de 5 a 6 m
et se croisent au milieu des quais. OSM, lui, dessine chaque voie a sa vraie place.
  - voies a quai (numerotees) : depuis le premier point ou la voie SNCF rejoint une voie OSM (et la suit), on
    remonte cette voie OSM vers les heurtoirs et on y replace les points SNCF (meme espacement, memes altitudes) ;
    si la voie OSM s'arrete plus tot (heurtoir), les points en trop sont retires ;
  - voies principales (VDO, VDR, VRO, VRR...) : dans SNCF elles commencent aux heurtoirs en traversant toute la
    gare ; on retire ce debut jusqu'au point ou elles rejoignent une voie OSM reelle.
Seules les voies de surface comptent (les voies RER souterraines 41 a 44 sont ignorees).
Modifie out/ligne_h_voies.json en place (apres build_ligne_h.py, avant lisser_cassures.py).
Donnees : (c) contributeurs OpenStreetMap (ODbL), SNCF Reseau (Licence Ouverte).
"""
import json, math, pathlib
import numpy as np
from pyproj import Transformer
from shapely.geometry import LineString, Point
from shapely import STRtree

H = pathlib.Path(__file__).parent
f = H / "out/ligne_h_voies.json"
V = json.load(open(f, encoding="utf-8"))
OX, OY = V["origin_lambert93"]
to93 = Transformer.from_crs(4326, 2154, always_xy=True)

ZONE = (180.0, 200.0, 520.0)   # centre (x, z) et rayon de la zone recalee (m, repere Unity)
PROCHE = 0.6                   # m : la voie SNCF suit la voie OSM
SUITE = 8                      # nombre de points consecutifs proches pour dire qu'elle l'a rejointe

# ---------------------------------------------------------------- voies OSM de surface (graphe par noeuds)
ways, coord = [], {}
for e in json.load(open(H / "raw/osm_rails_gares.json", encoding="utf-8"))["elements"]:
    t = e.get("tags", {})
    if t.get("tunnel") == "yes": continue        # RER souterrain (voies 41 a 44, VDR/VRR sous la gare)
    x, y = to93.transform([q["lon"] for q in e["geometry"]], [q["lat"] for q in e["geometry"]])
    for n, a, b in zip(e["nodes"], x, y): coord[n] = (a - OX, b - OY)
    ways.append({"nodes": e["nodes"], "ref": t.get("railway:track_ref", "")})
par_noeud = {}
for wi, w in enumerate(ways):
    for k, n in enumerate(w["nodes"]): par_noeud.setdefault(n, []).append((wi, k))
segs, seg_id = [], []
for wi, w in enumerate(ways):
    for k in range(len(w["nodes"]) - 1):
        segs.append(LineString([coord[w["nodes"][k]], coord[w["nodes"][k + 1]]])); seg_id.append((wi, k))
arbre = STRtree(segs)
print(f"{len(ways)} voies OSM de surface")

def refs(w): return {r.strip() for r in w["ref"].replace(",", ";").split(";") if r.strip()}
arbres_ref = {}
def seg_proche(x, z, ref=None):
    """segment OSM le plus proche ; avec ref : seulement les voies OSM portant ce numero de voie"""
    if ref is None:
        i = arbre.nearest(Point(x, z)); return segs[i].distance(Point(x, z)), seg_id[i], segs[i]
    if ref not in arbres_ref:
        idx = [i for i, (wi, k) in enumerate(seg_id) if ref in refs(ways[wi])]
        arbres_ref[ref] = (STRtree([segs[i] for i in idx]), idx) if idx else None
    if arbres_ref[ref] is None: return seg_proche(x, z)
    tr, idx = arbres_ref[ref]; i = idx[tr.nearest(Point(x, z))]
    return segs[i].distance(Point(x, z)), seg_id[i], segs[i]

def remonter(wi, k, u_pt, sens, longueur):
    """polyligne OSM partant du point (sur le segment k de la voie wi) dans le sens 'sens' (-1 vers les noeuds
    d'indice decroissant), en passant d'une voie a l'autre aux extremites (branche la plus droite)"""
    pts = [u_pt]; L = 0.0
    nodes = ways[wi]["nodes"]; j = k if sens < 0 else k + 1
    vus = {wi}
    while L < longueur:
        p = coord[nodes[j]]
        L += math.dist(pts[-1], p); pts.append(p)
        j2 = j + sens
        if 0 <= j2 < len(nodes):
            j = j2; continue
        # extremite de la voie : on continue sur la voie qui prolonge le plus droit
        d0 = np.subtract(pts[-1], pts[-2]); d0 = d0 / (np.linalg.norm(d0) or 1)
        best = None
        for wj, kk in par_noeud.get(nodes[j], []):
            if wj in vus: continue
            nn = ways[wj]["nodes"]
            for s2 in (-1, 1):
                k2 = kk + s2
                if not 0 <= k2 < len(nn): continue
                d1 = np.subtract(coord[nn[k2]], p); d1 = d1 / (np.linalg.norm(d1) or 1)
                c = float(np.dot(d0, d1))
                if best is None or c > best[0]: best = (c, wj, k2, s2)
        if best is None or best[0] < 0.9: break           # heurtoir (ou rien de droit)
        _, wi, j, sens = best; vus.add(wi); nodes = ways[wi]["nodes"]
    return LineString(pts), L

def decaler_indices(t, n):
    """retire les n premiers points de la voie et decale les plages d'indices"""
    t["points"] = t["points"][n:]
    m = len(t["points"]) - 1
    for cle in ("bridges", "tunnels", "covered"):
        t[cle] = [[max(a - n, 0), b - n] for a, b in t.get(cle, []) if b - n > 0]
    t["vmax_runs"] = [[max(a - n, 0), b - n, v] for a, b, v in t.get("vmax_runs", []) if b - n >= 0]
    for cle in ("bridges", "tunnels", "covered"):
        t[cle] = [[a, min(b, m)] for a, b in t[cle]]

recales, coupes = [], []
for t in V["tracks"]:
    p = np.array(t["points"], float)
    if math.hypot(p[0, 0] - ZONE[0], p[0, 2] - ZONE[1]) > ZONE[2]: continue
    principale = not t["voie"].isdigit()
    ref = None if principale else t["voie"]                     # voie a quai : on cherche la voie OSM du meme numero
    d = np.array([seg_proche(a[0], a[2], ref)[0] for a in p])
    ok = d < PROCHE
    kc = next((i for i in range(len(p) - SUITE) if ok[i:i + SUITE].all()), None)
    if kc is None or kc == 0: continue
    if math.hypot(p[kc, 0] - ZONE[0], p[kc, 2] - ZONE[1]) > ZONE[2]: continue
    if principale:
        decaler_indices(t, kc); coupes.append(f"{t['voie']} (-{kc} pts)"); continue
    # voie a quai : on remonte la voie OSM rejointe en kc
    _, (wi, k), sg = seg_proche(p[kc, 0], p[kc, 2], ref)
    a, b = coord[ways[wi]["nodes"][k]], coord[ways[wi]["nodes"][k + 1]]
    pk = sg.interpolate(sg.project(Point(p[kc, 0], p[kc, 2])))
    tang = p[min(kc + 1, len(p) - 1), [0, 2]] - p[kc, [0, 2]]
    sens = -1 if np.dot(tang, np.subtract(b, a)) > 0 else 1      # on remonte a contre-sens de la voie SNCF
    arc = np.concatenate([[0], np.cumsum(np.hypot(np.diff(p[:kc + 1, 0]), np.diff(p[:kc + 1, 2])))])
    besoin = arc[-1] - arc                                         # distance de chaque point a kc
    ligne, L = remonter(wi, k, (pk.x, pk.y), sens, besoin[0] + 1)
    garde = besoin <= ligne.length
    for i in range(kc):
        if garde[i]:
            q = ligne.interpolate(besoin[i]); t["points"][i][0] = round(q.x, 2); t["points"][i][2] = round(q.y, 2)
    n = int(np.argmax(garde))                                      # premiers points au-dela du heurtoir OSM
    if n > 0: decaler_indices(t, n)
    recales.append(f"{t['voie']} ({kc} pts{', -' + str(n) if n else ''})")
print("voies a quai recalees :", ", ".join(recales) or "aucune")
print("voies principales raccourcies :", ", ".join(coupes) or "aucune")
json.dump(V, open(f, "w", encoding="utf-8"), ensure_ascii=False)
