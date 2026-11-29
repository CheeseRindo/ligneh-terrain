"""
Aiguillages simples de la ligne H : pour chaque noeud OSM railway=switch (type simple), on retrouve sur les voies SNCF
  - la pointe (toe) : position du noeud OSM, ou les deux voies sont confondues ;
  - la voie directe et la voie deviee (celle qui s'ecarte en courbe), le cote de deviation ;
  - le sens pointe -> coeur et la position du coeur (ecart entre axes = 1,50 m : croisement des files de rails interieures) ;
  - la zone ou les rails des deux voies se superposent (ecart < 0,20 m) : elle sera remplacee par les lames.
Si l'itineraire passe par l'aiguillage, on note la position requise (directe / deviee) et son abscisse.
Usage : python build_aiguillages.py <code itineraire>
Sortie : Assets/LigneH/Data/aiguillages_<code>.json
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
tracks = [np.array(t["points"]) for t in V["tracks"]]
cum = []
for T in tracks:
    d = np.concatenate([[0], np.cumsum(np.hypot(np.diff(T[:, 0]), np.diff(T[:, 2])))]); cum.append(d)
ITP = DATA / f"itineraire_{code}.json"
IT = json.load(open(ITP, encoding="utf-8")) if ITP.exists() else None
PI = np.array(IT["points"]).reshape(-1, 3) if IT else None

el = json.load(open(H / "raw/osm_aiguillages.json", encoding="utf-8"))["elements"]
SIMPLE = (None, "default")

def proj_on(ti, x, z):
    """distance, abscisse et point projete sur la voie ti"""
    T = tracks[ti]
    a, b = T[:-1], T[1:]
    ab = b - a; L2 = ab[:, 0] ** 2 + ab[:, 2] ** 2 + 1e-9
    u = np.clip(((x - a[:, 0]) * ab[:, 0] + (z - a[:, 2]) * ab[:, 2]) / L2, 0, 1)
    px = a[:, 0] + u * ab[:, 0]; pz = a[:, 2] + u * ab[:, 2]
    d = np.hypot(px - x, pz - z); i = int(np.argmin(d))
    s = cum[ti][i] + u[i] * math.sqrt(L2[i])
    return float(d[i]), float(s)

def point_at(ti, s):
    T, d = tracks[ti], cum[ti]
    s = min(max(s, 0), d[-1]); i = min(int(np.searchsorted(d, s, side="right")) - 1, len(T) - 2)
    t = (s - d[i]) / max(d[i + 1] - d[i], 1e-6)
    return T[i] + t * (T[i + 1] - T[i])

def tangent(ti, s):
    a = point_at(ti, s - 2); b = point_at(ti, s + 2); v = np.array([b[0] - a[0], b[2] - a[2]])
    return v / (np.linalg.norm(v) + 1e-9)

out, skipped = [], 0
for n in el:
    t = n.get("tags", {})
    if t.get("railway") != "switch" or t.get("railway:switch") not in SIMPLE: continue
    x, y = to93.transform(n["lon"], n["lat"]); x -= ox; z = y - oy
    near = []
    for ti in range(len(tracks)):
        d, s = proj_on(ti, x, z)
        if d < 3.5: near.append((d, ti, s))
    if len(near) < 2: skipped += 1; continue
    near.sort()
    best = None
    # paire (a, b) : b part de a a la pointe (ecart < 0,8 m) et s'en ecarte progressivement du cote ou b existe
    for i in range(len(near)):
        for j in range(len(near)):
            if i == j: continue
            _, ta, sa = near[i]; _, tb, sb = near[j]
            ua, ub = tangent(ta, sa), tangent(tb, sb)
            if abs(np.dot(ua, ub)) < 0.95: continue
            sgn = 1.0 if np.dot(ua, ub) > 0 else -1.0
            for dirn in (1.0, -1.0):
                # pointe precise : ecart minimal sur +/- 15 m autour du noeud OSM
                best_toe = None
                for off in np.arange(-15, 15.5, 0.5):
                    s_a = sa + off; s_b = sb + sgn * off
                    if not (0 <= s_b <= cum[tb][-1] and 0 <= s_a <= cum[ta][-1]): continue
                    pa = point_at(ta, s_a); pb = point_at(tb, s_b)
                    sp = math.hypot(pa[0] - pb[0], pa[2] - pb[2])
                    if best_toe is None or sp < best_toe[0]: best_toe = (sp, s_a, s_b)
                if best_toe is None or best_toe[0] > 0.8: continue
                _, s_a, s_b = best_toe
                seps, ok = [], True
                for d in range(0, 61):
                    q = s_b + dirn * sgn * d
                    if not (0 <= q <= cum[tb][-1]) or not (0 <= s_a + dirn * d <= cum[ta][-1]): break
                    pa = point_at(ta, s_a + dirn * d); pb = point_at(tb, q)
                    seps.append(math.hypot(pa[0] - pb[0], pa[2] - pb[2]))
                if len(seps) < 20: continue
                frog_d = next((d for d, v in enumerate(seps) if v > 1.5), None)
                if frog_d is None or frog_d < 8: continue                       # trop brusque : pas un aiguillage
                if any(seps[d + 1] < seps[d] - 0.15 for d in range(frog_d)): continue   # doit s'ecarter regulierement
                score = best_toe[0] + abs(frog_d - 25) * 0.01
                if best is None or score < best[0]:
                    best = (score, ta, s_a, tb, s_b, dirn, sgn)
    if best is None: skipped += 1; continue
    _, ta, sa, tb, sb, dirn, sgn = best
    # voie directe = la plus droite sur 30 m cote coeur
    def bend(ti, s, dn):
        return math.degrees(math.acos(max(-1, min(1, float(np.dot(tangent(ti, s), tangent(ti, s + dn * 30)))))))
    if bend(ta, sa, dirn) > bend(tb, sb, dirn * sgn) + 0.3:
        ta, sa, tb, sb = tb, sb, ta, sa; dirn = dirn * sgn
    sgn = 1.0 if np.dot(tangent(ta, sa), tangent(tb, sb)) > 0 else -1.0
    # coeur (ecart 1,50 m) et fin de superposition (ecart 0,20 m)
    frog = blade = None
    for k in range(1, 400):
        da = k * 0.25
        pa = point_at(ta, sa + dirn * da); pb = point_at(tb, sb + dirn * sgn * da)
        sep = math.hypot(pa[0] - pb[0], pa[2] - pb[2])
        if blade is None and sep > 0.20: blade = da
        if sep > 1.50: frog = da; break
    if frog is None or frog > 80: skipped += 1; continue
    fwd = tangent(ta, sa) * dirn
    pb = point_at(tb, sb + dirn * sgn * frog); pa = point_at(ta, sa + dirn * frog)
    right = np.array([fwd[1], -fwd[0]])                         # droite (x Est, z Nord, vue du dessus)
    side = 1 if np.dot([pb[0] - pa[0], pb[2] - pa[2]], right) > 0 else -1
    P = point_at(ta, sa)
    sw = {"ref": t.get("ref", ""), "x": float(P[0]), "y": float(P[1]), "z": float(P[2]),
          "fx": float(fwd[0]), "fz": float(fwd[1]), "side": side,
          "main": ta, "mainS": round(sa, 2), "div": tb, "divS": round(sb, 2), "mainDir": dirn, "divDir": dirn * sgn,
          "frog": round(frog, 2), "blade": round(blade or 6.0, 2), "itinS": -1.0, "itinPos": 0}
    # l'itineraire passe-t-il par la pointe ? et par quelle branche ?
    if PI is not None:
        d = np.hypot(PI[:, 0] - P[0], PI[:, 2] - P[2]); i = int(np.argmin(d))
        if d[i] < 1.5:
            for k in (i + int(frog / IT["spacing"]) + 8, i - int(frog / IT["spacing"]) - 8):
                if 0 <= k < len(PI):
                    da, _ = proj_on(ta, PI[k, 0], PI[k, 2]); db, _ = proj_on(tb, PI[k, 0], PI[k, 2])
                    qa = point_at(ta, sa + dirn * (frog + 16));
                    if math.hypot(PI[k, 0] - qa[0], PI[k, 2] - qa[2]) < 30:   # point cote coeur
                        sw["itinS"] = round(i * IT["spacing"], 1)
                        sw["itinPos"] = 1 if da <= db else 2
    out.append(sw)

print(f"aiguillages simples retrouves : {len(out)}, ignores : {skipped}")
print(f"  coeur a {np.mean([o['frog'] for o in out]):.1f} m de la pointe en moyenne ; lames {np.mean([o['blade'] for o in out]):.1f} m")
it = [o for o in out if o["itinS"] >= 0]
print(f"  sur l'itineraire : {len(it)} (directe {sum(o['itinPos']==1 for o in it)}, deviee {sum(o['itinPos']==2 for o in it)})")
dst = DATA / f"aiguillages_{code}.json"
json.dump({"switches": out}, open(dst, "w", encoding="utf-8"), indent=0)
print("->", dst)
