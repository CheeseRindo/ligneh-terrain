"""Recale toutes les voies SNCF de la ligne H sur les voies OpenStreetMap (dessinees sur photo aerienne).

Le fichier de formes SNCF est proche d'OSM (ecart median 0,5 m) mais s'en eloigne par endroits de 2 a 7 m.
Pour chaque voie SNCF :
  1. map-matching (Viterbi) : a chaque point, quelle voie OSM elle suit. Candidats : voies OSM a moins de
     RAYON m et de meme direction. Le chemin le moins couteux prefere rester sur la meme voie OSM (ou passer a
     une voie reliee, aiguillage), ce qui evite de sauter sur la voie voisine a 4 m ;
  2. decalage = projection sur la voie OSM choisie - point SNCF, lisse le long de la voie (les sommets OSM
     tous les 10-20 m ne creent pas de cassures) et ramene progressivement a 0 la ou rien ne correspond ;
  3. seuls x et z bougent : altitudes, ponts, tunnels, vitesses restent ceux de la SNCF / IGN.
Modifie out/ligne_h_voies.json en place (apres recaler_gares.py, avant lisser_cassures.py).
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

RAYON = 6.0          # m : voies OSM candidates
SIGMA = 1.5          # m : ecart "normal" SNCF / OSM
COS_MAX = math.cos(math.radians(25))
C_AUCUNE = (4.5 / SIGMA) ** 2    # cout d'un point sans voie OSM (= etre a 4,5 m)
T_RELIEE, T_AUCUNE, T_SAUT = 1.0, 3.0, 14.0
LISSAGE = 3.0        # points (5 m) : ecart-type du lissage du decalage
RACCORD = 10         # points : retour progressif a 0 du decalage autour des zones sans correspondance

# ---------------------------------------------------------------- voies OSM
ways = []
for e in json.load(open(H / "raw/osm_rails_ligne.json", encoding="utf-8"))["elements"]:
    if e.get("type") != "way" or len(e.get("geometry", [])) < 2: continue
    t = e.get("tags", {})
    x, y = to93.transform([q["lon"] for q in e["geometry"]], [q["lat"] for q in e["geometry"]])
    ways.append({"nodes": e["nodes"], "xy": np.column_stack([np.asarray(x) - OX, np.asarray(y) - OY]),
                 "tunnel": t.get("tunnel") == "yes" or t.get("location") == "underground",
                 "ref": {r.strip() for r in t.get("railway:track_ref", "").replace(",", ";").split(";") if r.strip()}})
par_noeud = {}
for wi, w in enumerate(ways):
    for n in w["nodes"]: par_noeud.setdefault(n, set()).add(wi)
voisins = [set() for _ in ways]
for s in par_noeud.values():
    for a in s: voisins[a] |= s
segs, seg_way = [], []
for wi, w in enumerate(ways):
    for k in range(len(w["xy"]) - 1):
        segs.append(LineString(w["xy"][k:k + 2])); seg_way.append(wi)
arbre = STRtree(segs)
print(f"{len(ways)} voies OSM, {len(segs)} segments")


def candidats(x, z, tang, tunnel, ref):
    """{voie OSM: (cout, point projete)} pour le point (x, z)"""
    p = Point(x, z)
    res = {}
    for i in arbre.query(p.buffer(RAYON)):
        wi = seg_way[i]; w = ways[wi]
        if w["tunnel"] and not tunnel: continue
        sg = segs[i]; d = sg.distance(p)
        if d > RAYON: continue
        (ax, ay), (bx, by) = sg.coords
        u = np.array([bx - ax, by - ay]); n = np.linalg.norm(u)
        if n < 1e-6 or abs(np.dot(u / n, tang)) < COS_MAX: continue
        c = (d / SIGMA) ** 2 + (4.0 if ref and w["ref"] and ref not in w["ref"] else 0.0)
        if wi not in res or c < res[wi][0]:
            q = sg.interpolate(sg.project(p)); res[wi] = (c, (q.x, q.y))
    return res


def plages(t, cle, n):
    m = np.zeros(n, bool)
    for a, b in t.get(cle, []): m[max(a, 0):min(b, n - 1) + 1] = True
    return m


def ref_voie(v):
    """numero de voie comparable au railway:track_ref d'OSM (V1 -> 1, V2 -> 2, 36 -> 36)"""
    if v.isdigit(): return v
    if len(v) == 2 and v[0] == "V" and v[1].isdigit(): return v[1]
    return None


def apparier(t, interdits):
    """chemin Viterbi de la voie SNCF t : liste (voie OSM ou -1) et projections"""
    p = np.array(t["points"], float); n = len(p)
    xz = p[:, [0, 2]]
    tg = np.gradient(xz, axis=0); tg /= np.linalg.norm(tg, axis=1, keepdims=True).clip(1e-9)
    tun = plages(t, "tunnels", n)
    ref = ref_voie(t["voie"])
    C = [candidats(xz[i, 0], xz[i, 1], tg[i], tun[i], ref) for i in range(n)]
    for (i, w) in interdits: C[i].pop(w, None)
    cout = {-1: C_AUCUNE}; cout.update({w: c for w, (c, _) in C[0].items()})
    retour = []
    for i in range(1, n):
        nouv, prec = {}, {}
        for s in [-1] + list(C[i].keys()):
            e = C_AUCUNE if s < 0 else C[i][s][0]
            best, arg = 1e18, None
            for r, cr in cout.items():
                if r == s: tr = 0.0
                elif r < 0 or s < 0: tr = T_AUCUNE
                elif s in voisins[r]: tr = T_RELIEE
                else: tr = T_SAUT
                if cr + tr < best: best, arg = cr + tr, r
            nouv[s] = best + e; prec[s] = arg
        cout = nouv; retour.append(prec)
    s = min(cout, key=cout.get)
    chemin = [s]
    for prec in reversed(retour):
        s = prec[s]; chemin.append(s)
    chemin.reverse()
    proj = [C[i][s][1] if s >= 0 else None for i, s in enumerate(chemin)]
    return chemin, proj


# 1. appariement de toutes les voies, puis conflits : deux voies SNCF distinctes (a plus de 1 m l'une de l'autre)
#    projetees au meme endroit d'une meme voie OSM -> la plus eloignee de cette voie OSM doit en choisir une autre
T = [t for t in V["tracks"] if len(t["points"]) >= 3]
interdits = [set() for _ in T]
res = [apparier(t, interdits[k]) for k, t in enumerate(T)]
for passe in range(5):
    pts = {}                                   # voie OSM -> [(x, z) projete, voie SNCF, indice, ecart]
    for k, (ch, pr) in enumerate(res):
        a = T[k]["points"]
        for i, (w, q) in enumerate(zip(ch, pr)):
            if w >= 0: pts.setdefault(w, []).append((q, k, i, math.dist(q, (a[i][0], a[i][2]))))
    nouveaux = {}
    for w, L in pts.items():
        if len({k for _, k, _, _ in L}) < 2: continue
        Q = np.array([q for q, _, _, _ in L]); from_k = np.array([k for _, k, _, _ in L])
        tr = STRtree([Point(*q) for q in Q])
        for a_, (q, k, i, d) in enumerate(L):
            for b_ in tr.query(Point(*q).buffer(1.0)):
                k2, i2, d2 = L[b_][1], L[b_][2], L[b_][3]
                if k2 == k: continue
                pa, pb = T[k]["points"][i], T[k2]["points"][i2]
                if math.dist((pa[0], pa[2]), (pb[0], pb[2])) < 1.0: continue    # vraie convergence (aiguillage)
                if d > d2 or (d == d2 and k > k2): nouveaux.setdefault(k, set()).add((i, w))
    if not nouveaux: break
    print(f"passe {passe + 1} : {sum(len(v) for v in nouveaux.values())} points reattribues sur {len(nouveaux)} voies")
    for k, v in nouveaux.items():
        interdits[k] |= v; res[k] = apparier(T[k], interdits[k])

# 2. decalages lisses
bilan = []
tous = []
for t, (chemin, proj) in zip(T, res):
    p = np.array(t["points"], float); n = len(p)
    xz = p[:, [0, 2]]
    dec = np.zeros((n, 2)); ok = np.zeros(n, bool)
    for i, q in enumerate(proj):
        if q is not None: dec[i] = np.subtract(q, xz[i]); ok[i] = True
    # poids : 1 la ou une voie OSM correspond, retour progressif a 0 autour des trous et aux extremites libres
    poids = ok.astype(float)
    if not ok.all():
        dist = np.full(n, 1e9); last = -1e9
        for i in range(n):
            if not ok[i]: last = i
            dist[i] = i - last
        last = 1e9
        for i in range(n - 1, -1, -1):
            if not ok[i]: last = i
            dist[i] = min(dist[i], last - i)
        poids = np.clip(dist / RACCORD, 0, 1)
    # lissage gaussien du decalage (ponderation par la confiance)
    m = min(int(4 * LISSAGE), (n - 1) // 2)
    k = np.arange(-m, m + 1); g = np.exp(-0.5 * (k / LISSAGE) ** 2)
    num = np.column_stack([np.convolve(dec[:, j] * ok, g, "same") for j in range(2)])
    den = np.convolve(ok.astype(float), g, "same")
    lisse = num / den.clip(1e-9)[:, None]
    lisse[den < 1e-6] = 0
    final = lisse * poids[:, None]
    for i in range(n):
        t["points"][i][0] = round(p[i, 0] + final[i, 0], 2); t["points"][i][2] = round(p[i, 2] + final[i, 1], 2)
    d = np.linalg.norm(final, axis=1)
    tous.append(d)
    bilan.append((t["voie"], t["code_ligne"], n, ok.mean() * 100, np.median(d), d.max()))

d = np.concatenate(tous)
print(f"deplacement : median {np.median(d):.2f} m, 90 % {np.percentile(d, 90):.2f} m, max {d.max():.1f} m")
print(f"points suivant une voie OSM : {sum(b[2] * b[3] for b in bilan) / sum(b[2] for b in bilan):.1f} %")
for b in sorted(bilan, key=lambda b: -b[5])[:12]:
    print("  %-6s %-7s %5d pts  %5.1f %% sur OSM  deplacement median %.2f  max %.1f m" % b)
json.dump(V, open(f, "w", encoding="utf-8"), ensure_ascii=False)
