"""Quais voyageurs de la ligne H a partir d'OpenStreetMap (railway=platform), recales sur les voies.

Pour chaque quai : le polygone OSM est retaille cote voie a exactement 1,65 m de l'axe de chaque voie qui le longe
(bord de quai Transilien), et complete jusqu'a ce bord s'il etait trop etroit. Hauteur : tag height (0,92 m par defaut)
au-dessus du rail, suivant l'altitude de la voie. Bande blanche de vigilance a 0,50 m du bord.
Equipements : lampadaires tous les 20 m, panneaux de nom de gare tous les 60 m, tableau d'arret (voies de l'itineraire).
Sortie : donnees/quais.json (DATA)
Donnees : (c) contributeurs OpenStreetMap (ODbL).
Usage : python build_quais.py
"""
import json, pathlib, math
import numpy as np
from pyproj import Transformer
from shapely.geometry import Polygon, LineString, Point, MultiPolygon
from shapely.ops import unary_union, polygonize
from shapely import STRtree, segmentize, affinity
from scipy.spatial import cKDTree
import mapbox_earcut as earcut
from chemins import DATA

H = pathlib.Path(__file__).parent
V = json.load(open(H / "out/ligne_h_voies.json", encoding="utf-8"))
G = json.load(open(H / "out/ligne_h_gares.json", encoding="utf-8"))["gares"]
OX, OY = V["origin_lambert93"]
RAIL = 0.53                 # dessus du rail au-dessus du point de voie (TrainController.railTop)
BORD = 1.65                 # bord de quai : distance a l'axe de la voie
to93 = Transformer.from_crs(4326, 2154, always_xy=True)

# ---------------------------------------------------------------- voies
voies = []
for t in V["tracks"]:
    p = np.array(t["points"], float)
    if len(p) > 1: voies.append(p)
lignes = [LineString(p[:, [0, 2]]) for p in voies]
arbre = STRtree(lignes)
tous = np.concatenate(voies)
kd = cKDTree(tous[:, [0, 2]])
def alt_voie(x, z):
    return float(tous[kd.query([x, z])[1], 1])

# ---------------------------------------------------------------- quais OSM
el = json.load(open(H / "raw/osm_quais.json", encoding="utf-8"))["elements"]
def xy(g):
    x, y = to93.transform([q["lon"] for q in g], [q["lat"] for q in g])
    return [(a - OX, b - OY) for a, b in zip(x, y)]
quais = []
for e in el:
    t = e.get("tags", {})
    # quais souterrains (RER sous Paris-Nord) : pas a la surface, pas sur nos voies
    if t.get("tunnel") == "yes" or t.get("location") == "underground": continue
    try:
        if float(str(t.get("level", "0")).split(";")[0]) <= -2: continue
    except ValueError:
        pass
    try:
        if e["type"] == "way" and len(e["geometry"]) >= 4 and e["geometry"][0] == e["geometry"][-1]:
            poly = Polygon(xy(e["geometry"]))
        elif e["type"] == "relation":
            outer = [LineString(xy(m["geometry"])) for m in e.get("members", []) if m.get("role") in ("outer", "") and m.get("geometry") and len(m["geometry"]) > 1]
            inner = [LineString(xy(m["geometry"])) for m in e.get("members", []) if m.get("role") == "inner" and m.get("geometry") and len(m["geometry"]) > 1]
            polys = list(polygonize(unary_union(outer)))
            if not polys: continue
            poly = unary_union(polys)
            for r in polygonize(unary_union(inner)) if inner else []: poly = poly.difference(r)
        else:
            continue
    except Exception:
        continue
    if not poly.is_valid: poly = poly.buffer(0)
    if poly.is_empty or poly.area < 20: continue
    try: h = float(str(t.get("height", "0.92")).replace(",", ".").split(";")[0])
    except ValueError: h = 0.92
    if not (0.3 <= h <= 1.2): h = 0.92
    quais.append((poly, h, t.get("ref", ""), t.get("name", ""), t.get("shelter") == "yes"))
print(f"{len(quais)} quais OSM")
# un meme quai est parfois dessine deux fois (chemin + relation multipolygone) : on fusionne ceux qui se recouvrent
quais.sort(key=lambda q: -q[0].area)
fusion = []
for poly, h, ref, nom, abri in quais:
    for k, (p0, h0, r0, n0, a0) in enumerate(fusion):
        if p0.intersects(poly) and p0.intersection(poly).area > 0.3 * min(p0.area, poly.area):
            u = p0.union(poly)
            if isinstance(u, MultiPolygon): u = max(u.geoms, key=lambda g: g.area)
            fusion[k] = (u, h0, r0 or ref, n0 or nom, a0 or abri); break
    else:
        fusion.append((poly, h, ref, nom, abri))
print(f"  {len(quais) - len(fusion)} doublons fusionnes")
quais = fusion

# ---------------------------------------------------------------- gares (nom du quai)
gares = [(g["x"], g["z"], g["name"]) for g in G]
def gare_proche(c):
    d = [((c.x - x) ** 2 + (c.y - z) ** 2, n) for x, z, n in gares]
    dd, n = min(d)
    return n if dd < 600 ** 2 else ""

# ---------------------------------------------------------------- recalage sur les voies
def cote_quai(ligne, poly):
    """+1 si le quai est a droite de la voie (sens des points), -1 a gauche"""
    c = poly.representative_point()
    s = ligne.project(c); a = ligne.interpolate(max(s - 1, 0)); b = ligne.interpolate(min(s + 1, ligne.length))
    dx, dz = b.x - a.x, b.y - a.y
    return 1 if (c.x - a.x) * (-dz) + (c.y - a.y) * dx < 0 else -1   # droite = (dz, -dx)

sortie, bandes_tot = [], 0
# itineraire (tableaux d'arret, ecrans) : chemin un point tous les 2 m, arrets = centre de la rame
IT = json.load(open(DATA / "itineraire_OPOC.json", encoding="utf-8"))
ipts = np.array(IT["points"], float).reshape(-1, 3); isp = IT["spacing"]
iligne = LineString(ipts[:, [0, 2]])
def ipos(sv):
    f = min(max(sv / isp, 0), len(ipts) - 1.001); i = int(f); return ipts[i] + (ipts[i + 1] - ipts[i]) * (f - i)
LONGUEUR_RAME = 113.1
polys_finaux = []
for poly, h, ref, nom, abri in quais:
    proches = [lignes[k] for k in arbre.query(poly, predicate="dwithin", distance=3.5)]
    if not proches: continue
    p2 = poly
    bords = []
    for L in proches:
        # portion de voie qui longe le quai
        seg = L.intersection(poly.buffer(3.5))
        if seg.is_empty: continue
        if seg.geom_type != "LineString":
            parts = [g for g in getattr(seg, "geoms", []) if g.geom_type == "LineString"]
            if not parts: continue
            seg = max(parts, key=lambda g: g.length)
        if seg.length < 5: continue
        cote = cote_quai(L, poly)
        interdit = L.buffer(BORD, cap_style=2)
        bande = seg.buffer(BORD + 2.0, single_sided=True, cap_style=2) if cote < 0 else seg.buffer(-(BORD + 2.0), single_sided=True, cap_style=2)
        p2 = p2.union(bande.intersection(poly.buffer(2.5))).difference(interdit)
        bords.append((seg, cote))
    if p2.is_empty or not bords: continue
    if isinstance(p2, MultiPolygon): p2 = max(p2.geoms, key=lambda g: g.area)
    p2 = p2.simplify(0.05)
    if p2.area < 20: continue
    p2 = segmentize(p2, 5.0)
    # dessus : triangulation, hauteur = rail le plus proche + h
    rings = [np.array(p2.exterior.coords)[:-1]] + [np.array(r.coords)[:-1] for r in p2.interiors]
    verts = np.concatenate(rings)
    ends = np.cumsum([len(r) for r in rings]).astype(np.uint32)
    tri = earcut.triangulate_float64(verts, ends).reshape(-1, 3)
    ys = [alt_voie(x, z) + RAIL + h for x, z in verts]
    # bande blanche de vigilance : 0,50..0,62 m du bord, le long des voies
    bandes = []
    for seg, cote in bords:
        off1 = seg.buffer(BORD + 0.62, single_sided=True, cap_style=2) if cote < 0 else seg.buffer(-(BORD + 0.62), single_sided=True, cap_style=2)
        off0 = seg.buffer(BORD + 0.50, single_sided=True, cap_style=2) if cote < 0 else seg.buffer(-(BORD + 0.50), single_sided=True, cap_style=2)
        b = off1.difference(off0).intersection(p2)
        for g in (b.geoms if hasattr(b, "geoms") else [b]):
            if g.geom_type != "Polygon" or g.area < 0.2: continue
            g = segmentize(g, 4.0)
            bv = np.array(g.exterior.coords)[:-1]
            bt = earcut.triangulate_float64(bv, np.array([len(bv)], np.uint32)).reshape(-1, 3)
            bandes.append({"v": [round(c, 3) for x, z in bv for c in (x, alt_voie(x, z) + RAIL + h + 0.006, z)], "t": bt.ravel().tolist()})
            bandes_tot += 1
    # equipements le long de l'axe interieur du quai (a 2,4 m du bord, ou au milieu si le quai est etroit)
    equip = []
    for seg, cote in bords[:1]:
        larg = p2.area / max(seg.length, 1)
        dec = BORD + min(2.4, max(larg / 2, 1.0))
        axe = seg.parallel_offset(dec, "left" if cote < 0 else "right")
        if axe.is_empty or axe.length < 10: continue
        if axe.geom_type == "MultiLineString": axe = max(axe.geoms, key=lambda g: g.length)
        for k, d in enumerate(np.arange(8, axe.length - 4, 20.0)):
            p = axe.interpolate(d); q = axe.interpolate(min(d + 1, axe.length))
            cap = math.degrees(math.atan2(q.x - p.x, q.y - p.y))
            if not p2.buffer(0.3).contains(p): continue
            y = alt_voie(p.x, p.y) + RAIL + h
            equip.append(["lampadaire", round(p.x, 2), round(y, 2), round(p.y, 2), round(cap, 1)])
            if k % 3 == 1: equip.append(["panneau", round(p.x, 2), round(y, 2), round(p.y, 2), round(cap, 1)])
    # faces laterales : chaque arete du contour, du dessus jusqu'a 0,8 m sous le rail (quads : 4 sommets)
    from shapely.geometry.polygon import orient
    cotes = []
    po = orient(p2, 1.0)
    for ring in [po.exterior] + list(po.interiors):
        c = list(ring.coords)
        for (x0, z0), (x1, z1) in zip(c[:-1], c[1:]):
            y0, y1 = alt_voie(x0, z0) + RAIL + h, alt_voie(x1, z1) + RAIL + h
            cotes += [round(v, 3) for v in (x0, y0, z0, x1, y1, z1, x1, y1 - h - 0.8, z1, x0, y0 - h - 0.8, z0)]
    polys_finaux.append((p2, h))
    # ecran au milieu du quai, abris si OSM les indique (quai assez large)
    seg0, cote0 = bords[0]
    larg = p2.area / max(seg0.length, 1)
    axe_e = seg0.parallel_offset(BORD + min(2.4, max(larg / 2, 1.0)), "left" if cote0 < 0 else "right")
    if axe_e.geom_type == "MultiLineString": axe_e = max(axe_e.geoms, key=lambda g: g.length)
    if not axe_e.is_empty and axe_e.length > 10:
        m = axe_e.interpolate(0.5, normalized=True); m2 = axe_e.interpolate(min(axe_e.length * 0.5 + 1, axe_e.length))
        cap = math.degrees(math.atan2(m2.x - m.x, m2.y - m.y))
        arret = -1
        if iligne.distance(m) < 15:
            si = iligne.project(m)
            d = [abs(si - x) for x in IT["stopS"]]
            if min(d) < 250: arret = int(np.argmin(d))
        equip.append(["ecran", round(m.x, 2), round(alt_voie(m.x, m.y) + RAIL + h, 2), round(m.y, 2), round(cap, 1), arret])
        if abri and larg >= 4.0:
            dec_abri = BORD + min(larg - 1.0, 3.6)
            axe_a = seg0.parallel_offset(dec_abri, "left" if cote0 < 0 else "right")
            if axe_a.geom_type == "MultiLineString": axe_a = max(axe_a.geoms, key=lambda g: g.length)
            for f in ([0.4, 0.62] if axe_a.length > 150 else [0.45]):
                a = axe_a.interpolate(f, normalized=True); a2 = axe_a.interpolate(min(axe_a.length * f + 1, axe_a.length))
                if not p2.buffer(0.2).contains(a): continue
                capa = math.degrees(math.atan2(a2.x - a.x, a2.y - a.y))
                # dos de l'abri cote exterieur du quai : on indique le cote de la voie (+1 droite / -1 gauche du cap)
                equip.append(["abri", round(a.x, 2), round(alt_voie(a.x, a.y) + RAIL + h, 2), round(a.y, 2), round(capa, 1), 1 if cote0 > 0 else -1])
    sortie.append({"gare": gare_proche(p2.centroid), "ref": ref or nom, "hauteur": h, "cotes": cotes,
                   "v": [round(c, 3) for (x, z), y in zip(verts, ys) for c in (x, y, z)], "t": tri.ravel().tolist(),
                   "bandes": bandes, "equipements": equip})

# tableaux d'arret : tete d'une Z 50000 arretee (centre de la rame au droit de l'arret + demi-rame + 1,5 m), sur le quai
tableaux = []
for k, sc in enumerate(IT["stopS"]):
    trouve = False
    for recul in (0, 5, 10, 15, 20):                               # le quai peut finir juste avant la tete du train
        st = sc + LONGUEUR_RAME / 2 + 1.5 - recul
        P = ipos(st); Q = ipos(st + 2)
        fx, fz = Q[0] - P[0], Q[2] - P[2]; n = math.hypot(fx, fz) or 1; fx, fz = fx / n, fz / n
        rx, rz = fz, -fx                                            # droite du sens de marche
        for dist in (2.3, 3.0):
            for cote in (1, -1):
                x, z = P[0] + rx * cote * dist, P[2] + rz * cote * dist
                dedans = [hh for pp, hh in polys_finaux if pp.contains(Point(x, z))]
                if dedans:
                    cap = math.degrees(math.atan2(fx, fz))
                    tableaux.append([round(x, 2), round(float(P[1]) + RAIL + dedans[0], 2), round(z, 2), round(cap, 1), cote, IT["stopNames"][k]])
                    trouve = True; break
            if trouve: break
        if trouve: break
    if not trouve: print("  pas de quai a la tete du train :", IT["stopNames"][k])
print(f"{len(tableaux)} tableaux d'arret sur {len(IT['stopS'])} arrets")

json.dump({"quais": sortie, "tableaux": tableaux}, open(DATA / "quais.json", "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
print(f"{len(sortie)} quais, {sum(len(q['t']) // 3 for q in sortie)} triangles, {bandes_tot} bandes blanches, "
      f"{sum(1 for q in sortie for e in q['equipements'] if e[0] == 'lampadaire')} lampadaires, "
      f"{sum(1 for q in sortie for e in q['equipements'] if e[0] == 'panneau')} panneaux")
print("gares :", sorted({q['gare'] for q in sortie})[:60])
