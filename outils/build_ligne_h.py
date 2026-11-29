"""
Construit les donnees de voies de la ligne Transilien H pour Unity.

Sources (dans raw/) :
  - sncf_voies.geojson      : SNCF Reseau, "Fichier de formes des voies du RFN" (Licence Ouverte)
  - sncf_declivite.json     : SNCF Reseau, "Caracteristique des voies et declivite"
  - sncf_vitesse.geojson    : SNCF Reseau, "Vitesse maximale nominale sur ligne"
  - osm_ligne_h.json        : OpenStreetMap (ODbL), relations route=train ref=H + gares
Altitude : IGN RGE ALTI (Geoplateforme, Licence Ouverte), mise en cache dans raw/alti_cache.json

Sorties (dans out/) - coordonnees Unity en metres :
  x = Est, y = altitude NGF, z = Nord, origine = ORIGIN_L93 (Paris-Nord)
"""
import json, math, time, pathlib, urllib.request
import numpy as np
from pyproj import Transformer

HERE = pathlib.Path(__file__).parent
RAW, OUT = HERE / "raw", HERE / "out"
OUT.mkdir(exist_ok=True)

STEP = 5.0            # espacement des points (m)
NEAR_H = 20.0         # distance max a un trace OSM de la ligne H pour garder une voie SNCF (m)
MIN_RUN = 150.0       # longueur min d'un morceau de voie garde (m)
SMOOTH = 200.0        # fenetre de lissage du profil en long (m)

to93 = Transformer.from_crs(4326, 2154, always_xy=True)
to84 = Transformer.from_crs(2154, 4326, always_xy=True)

# ---------------------------------------------------------------- OSM ligne H
osm = json.load(open(RAW / "osm_ligne_h.json", encoding="utf-8"))["elements"]
osm_ways = [e for e in osm if e["type"] == "way" and e["tags"].get("railway") == "rail"]
osm_stops = [e for e in json.load(open(RAW / "osm_gares_h.json", encoding="utf-8"))["elements"]
             if e["type"] == "node"]

CELL = 100.0
grid = {}
segs = []
for w in osm_ways:
    xs, ys = to93.transform([p["lon"] for p in w["geometry"]], [p["lat"] for p in w["geometry"]])
    for i in range(len(xs) - 1):
        s = (xs[i], ys[i], xs[i + 1], ys[i + 1], w["tags"])
        segs.append(s)
        k = len(segs) - 1
        for cx in range(int((min(xs[i], xs[i+1]) - NEAR_H) // CELL), int((max(xs[i], xs[i+1]) + NEAR_H) // CELL) + 1):
            for cy in range(int((min(ys[i], ys[i+1]) - NEAR_H) // CELL), int((max(ys[i], ys[i+1]) + NEAR_H) // CELL) + 1):
                grid.setdefault((cx, cy), []).append(k)

def nearest_osm(x, y):
    best, tags = 1e9, None
    for k in grid.get((int(x // CELL), int(y // CELL)), ()):
        x1, y1, x2, y2, t = segs[k]
        dx, dy = x2 - x1, y2 - y1
        L2 = dx * dx + dy * dy
        u = 0 if L2 == 0 else max(0, min(1, ((x - x1) * dx + (y - y1) * dy) / L2))
        d = math.hypot(x - x1 - u * dx, y - y1 - u * dy)
        if d < best:
            best, tags = d, t
    return best, tags

def densify(xs, ys):
    """Points tous les STEP m le long d'une spline Catmull-Rom centripete passant par les sommets SNCF
    (avant : segments droits entre sommets espaces de ~38 m -> courbes en polygone)."""
    P = [(xs[0], ys[0])]
    for x, y in zip(xs[1:], ys[1:]):
        if math.hypot(x - P[-1][0], y - P[-1][1]) >= 0.5:      # points en double dans la source
            P.append((x, y))
    if len(P) < 3:
        out = [P[0]]
        for a, b in zip(P, P[1:]):
            n = max(1, int(math.ceil(math.hypot(b[0] - a[0], b[1] - a[1]) / STEP)))
            out += [(a[0] + (b[0] - a[0]) * j / n, a[1] + (b[1] - a[1]) * j / n) for j in range(1, n + 1)]
        return out
    # points fantomes aux extremites (prolongement en ligne droite)
    E = [(2 * P[0][0] - P[1][0], 2 * P[0][1] - P[1][1])] + P + [(2 * P[-1][0] - P[-2][0], 2 * P[-1][1] - P[-2][1])]
    out = [P[0]]
    for i in range(1, len(E) - 2):
        p0, p1, p2, p3 = (np.array(E[k], float) for k in (i - 1, i, i + 1, i + 2))
        def tj(ti, a, b): return ti + max(np.linalg.norm(b - a), 1e-6) ** 0.5     # centripete (alpha = 0,5)
        t0 = 0.0; t1 = tj(t0, p0, p1); t2 = tj(t1, p1, p2); t3 = tj(t2, p2, p3)
        n = max(1, int(math.ceil(np.linalg.norm(p2 - p1) / STEP)))
        for j in range(1, n + 1):
            t = t1 + (t2 - t1) * j / n
            A1 = (t1 - t) / (t1 - t0) * p0 + (t - t0) / (t1 - t0) * p1
            A2 = (t2 - t) / (t2 - t1) * p1 + (t - t1) / (t2 - t1) * p2
            A3 = (t3 - t) / (t3 - t2) * p2 + (t - t2) / (t3 - t2) * p3
            B1 = (t2 - t) / (t2 - t0) * A1 + (t - t0) / (t2 - t0) * A2
            B2 = (t3 - t) / (t3 - t1) * A2 + (t - t1) / (t3 - t1) * A3
            C = (t2 - t) / (t2 - t1) * B1 + (t - t1) / (t2 - t1) * B2
            out.append((float(C[0]), float(C[1])))
    return out

# ---------------------------------------------------------------- voies SNCF
feats = json.load(open(RAW / "sncf_voies.geojson", encoding="utf-8"))["features"]
tracks = []
for f in feats:
    p = f["properties"]
    g = f["geometry"]
    lines = [g["coordinates"]] if g["type"] == "LineString" else g["coordinates"]
    for coords in lines:
        xs, ys = to93.transform([c[0] for c in coords], [c[1] for c in coords])
        pts = densify(xs, ys)
        info = [nearest_osm(x, y) for x, y in pts]
        # decoupe en morceaux proches de la ligne H
        run = []
        def flush():
            if len(run) * STEP >= MIN_RUN:
                tracks.append({
                    "code_ligne": p["code_ligne"], "voie": p["nom_voie"], "code_voie": p["code_voie"],
                    "type_voie": p.get("type_voie"), "pk_debut": p.get("pk_debut_r"), "pk_fin": p.get("pk_fin_r"),
                    "xy": [r[0] for r in run], "tags": [r[1] for r in run], "dist_h": [r[2] for r in run]})
        for (x, y), (d, t) in zip(pts, info):
            if d <= NEAR_H:
                run.append(((x, y), t, d))
            else:
                flush(); run = []
        flush()
print(f"{len(tracks)} morceaux de voie gardes, "
      f"{sum(len(t['xy']) for t in tracks) * STEP / 1000:.1f} km")

# ---------------------------------------------------------------- altitude IGN
cache_f = RAW / "alti_cache.json"
cache = json.load(open(cache_f)) if cache_f.exists() else {}
def key(lon, lat): return f"{lon:.6f},{lat:.6f}"

all_ll = []
for t in tracks:
    xs = [p[0] for p in t["xy"]]; ys = [p[1] for p in t["xy"]]
    lon, lat = to84.transform(xs, ys)
    t["ll"] = list(zip(lon, lat))
    all_ll += [k for k in map(lambda q: key(*q), t["ll"]) if k not in cache]
todo = list(dict.fromkeys(all_ll))
print(f"altitudes a demander a l'IGN : {len(todo)}")
URL = "https://data.geopf.fr/altimetrie/1.0/calcul/alti/rest/elevation.json"
B = 1000
for i in range(0, len(todo), B):
    chunk = todo[i:i + B]
    body = json.dumps({"lon": "|".join(c.split(",")[0] for c in chunk),
                       "lat": "|".join(c.split(",")[1] for c in chunk),
                       "resource": "ign_rge_alti_wld", "zonly": "true", "delimiter": "|"}).encode()
    for attempt in range(5):
        try:
            req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json",
                                                                  "User-Agent": "rail-data-client/1.0"})
            z = json.load(urllib.request.urlopen(req, timeout=60))["elevations"]
            break
        except Exception as e:
            print("  retry", e); time.sleep(2 + attempt * 3)
    else:
        raise SystemExit("IGN injoignable")
    cache.update(zip(chunk, z))
    if (i // B) % 10 == 0:
        print(f"  {i + len(chunk)}/{len(todo)}")
        json.dump(cache, open(cache_f, "w"))
    time.sleep(0.25)
json.dump(cache, open(cache_f, "w"))

# ---------------------------------------------------------------- profil en long
def is_bridge(t): return bool(t) and (t.get("bridge") not in (None, "no"))
def is_tunnel(t): return bool(t) and t.get("tunnel") not in (None, "no")
def is_covered(t): return bool(t) and t.get("covered") == "yes" and t.get("tunnel") in (None, "no")   # halles de gare

for t in tracks:
    z = np.array([cache[key(*q)] for q in t["ll"]], dtype=float)
    raw = z.copy()
    z[z < -100] = np.nan                       # valeurs "pas de donnee" de l'IGN
    art = np.array([is_bridge(g) or is_tunnel(g) or is_covered(g) for g in t["tags"]])
    z[art] = np.nan                            # ponts / tunnels : on ignore le terrain
    idx = np.arange(len(z))
    ok = ~np.isnan(z)
    z = np.interp(idx, idx[ok], z[ok]) if ok.any() else np.zeros(len(z))
    m = 21                                     # filtre median 100 m : enleve les pics
    if len(z) > m:
        pad = np.pad(z, m // 2, mode="edge")
        z = np.median(np.lib.stride_tricks.sliding_window_view(pad, m), axis=1)
    w = max(1, int(SMOOTH / STEP)) | 1
    pad = np.pad(z, w // 2, mode="edge")
    z = np.convolve(pad, np.ones(w) / w, mode="valid")
    t["z"] = z
    t["z_terrain"] = raw
    t["bridge"] = [is_bridge(g) for g in t["tags"]]
    t["tunnel"] = [is_tunnel(g) for g in t["tags"]]
    t["covered"] = [is_covered(g) for g in t["tags"]]
    t["vmax"] = [int(str(g.get("maxspeed", "0")).split(";")[0]) if g and str(g.get("maxspeed", "")).split(";")[0].isdigit() else 0
                 for g in t["tags"]]

# ------------------------------------------- raccord des voies voisines + pente max
MAX_GRADE = 0.020     # 20 pour mille
HARMO_R = 6.0         # voies a moins de 6 m (aiguillages, voies paralleles) : meme altitude

def harmonize():
    allp = np.array([p for t in tracks for p in t["xy"]])
    allz = np.concatenate([t["z"] for t in tracks])
    dirs = []
    for t in tracks:                           # direction de chaque point (pour ignorer les croisements)
        a = np.array(t["xy"]); d = np.gradient(a, axis=0)
        dirs.append(d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9))
    alld = np.concatenate(dirs)
    cells = {}
    for i, (x, y) in enumerate(allp):
        cells.setdefault((int(x // HARMO_R), int(y // HARMO_R)), []).append(i)
    newz = np.empty_like(allz)
    for i, (x, y) in enumerate(allp):
        cx, cy = int(x // HARMO_R), int(y // HARMO_R)
        nb = [j for dx in (-1, 0, 1) for dy in (-1, 0, 1) for j in cells.get((cx + dx, cy + dy), ())]
        nb = np.array(nb)
        d = np.hypot(allp[nb, 0] - x, allp[nb, 1] - y)
        par = np.abs(alld[nb] @ alld[i]) > 0.94        # moins de ~20 degres d'ecart
        newz[i] = allz[nb[(d <= HARMO_R) & par]].mean()
    k = 0
    for t in tracks:
        t["z"] = newz[k:k + len(t["z"])]; k += len(t["z"])

def limit_grade(z, xy):
    z = z.copy()
    a = np.array(xy); ds = np.maximum(np.hypot(*np.diff(a, axis=0).T), 0.5)
    for _ in range(40000):
        g = np.abs(np.diff(z)) / ds
        bad = g > MAX_GRADE
        if not bad.any(): break
        mask = np.zeros(len(z), bool)
        mask[:-1] |= bad; mask[1:] |= bad
        mask = np.convolve(mask, np.ones(9), mode="same") > 0      # elargit la zone corrigee
        mask[0] = mask[-1] = False
        sm = z.copy(); sm[1:-1] = (z[:-2] + z[1:-1] + z[2:]) / 3
        z = np.where(mask, sm, z)
    return z

for _ in range(2):
    harmonize()
    for t in tracks:
        t["z"] = limit_grade(t["z"], t["xy"])

# ---------------------------------------------------------------- export Unity
ORIGIN_L93 = to93.transform(2.355270, 48.880930)   # Paris-Nord
ox, oy = ORIGIN_L93

def runs(flags):
    out, start = [], None
    for i, f in enumerate(flags + [False]):
        if f and start is None: start = i
        if not f and start is not None: out.append([start, i - 1]); start = None
    return out

def speed_runs(v):
    out = []
    for i, s in enumerate(v):
        if not out or out[-1][2] != s: out.append([i, i, s])
        else: out[-1][1] = i
    return [r for r in out if r[2] > 0]

export = {
    "description": "Voies de la ligne Transilien H - coordonnees Unity",
    "units": "metres", "axes": "x=Est, y=altitude NGF (m), z=Nord",
    "origin_lambert93": [round(ox, 3), round(oy, 3)], "origin_name": "Paris-Nord",
    "point_spacing_m": STEP,
    "sources": ["SNCF Reseau open data (Licence Ouverte)", "OpenStreetMap contributors (ODbL)",
                "IGN RGE ALTI (Licence Ouverte)"],
    "tracks": []}
gj = {"type": "FeatureCollection", "features": []}
for n, t in enumerate(tracks):
    pts = [[round(x - ox, 2), round(float(z), 2), round(y - oy, 2)] for (x, y), z in zip(t["xy"], t["z"])]
    export["tracks"].append({
        "id": n, "code_ligne": t["code_ligne"], "voie": t["voie"], "code_voie": t["code_voie"],
        "type_voie": t["type_voie"], "pk_debut": t["pk_debut"], "pk_fin": t["pk_fin"],
        "length_m": round(len(pts) * STEP), "points": pts,
        "bridges": runs(t["bridge"]), "tunnels": runs(t["tunnel"]), "covered": runs(t["covered"]), "vmax_runs": speed_runs(t["vmax"])})
    gj["features"].append({"type": "Feature",
        "properties": {"id": n, "code_ligne": t["code_ligne"], "voie": t["voie"]},
        "geometry": {"type": "LineString",
                     "coordinates": [[round(lo, 7), round(la, 7), round(float(z), 2)] for (lo, la), z in zip(t["ll"], t["z"])]}})
json.dump(export, open(OUT / "ligne_h_voies.json", "w", encoding="utf-8"), ensure_ascii=False)
json.dump(gj, open(OUT / "ligne_h_voies_preview.geojson", "w", encoding="utf-8"), ensure_ascii=False)

# gares (arrets OSM, regroupes par nom)
st = {}
for s in osm_stops:
    nm = s["tags"].get("name")
    if not nm: continue
    st.setdefault(nm, []).append((s["lon"], s["lat"]))
gares = []
for nm, ll in sorted(st.items()):
    lon = sum(a for a, _ in ll) / len(ll); lat = sum(b for _, b in ll) / len(ll)
    x, y = to93.transform(lon, lat)
    k = key(lon, lat)
    gares.append({"name": nm, "lon": lon, "lat": lat, "x": round(x - ox, 2), "z": round(y - oy, 2)})
lons = "|".join(f"{g['lon']:.6f}" for g in gares); lats = "|".join(f"{g['lat']:.6f}" for g in gares)
req = urllib.request.Request(URL, data=json.dumps({"lon": lons, "lat": lats, "resource": "ign_rge_alti_wld",
                             "zonly": "true", "delimiter": "|"}).encode(),
                             headers={"Content-Type": "application/json", "User-Agent": "rail-data-client/1.0"})
for g, z in zip(gares, json.load(urllib.request.urlopen(req, timeout=60))["elevations"]):
    g["y_terrain"] = z
json.dump({"origin_lambert93": export["origin_lambert93"], "gares": gares},
          open(OUT / "ligne_h_gares.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

# declivites officielles SNCF (pour verification / reglage du profil)
keep = {t["code_ligne"] for t in tracks}
dec = [d for d in json.load(open(RAW / "sncf_declivite.json", encoding="utf-8")) if d["code_ligne"] in keep]
json.dump([{"code_ligne": d["code_ligne"], "ligne": d["lib_ligne"], "voie": d["nom_voie"], "type": d["type"],
            "valeur_pour_mille": d["valeur"], "pk_debut": d["pkd"], "pk_fin": d["pkf"],
            "debut": [round(d["x_d_l93"] - ox, 1), round(d["y_d_l93"] - oy, 1)],
            "fin": [round(d["x_f_l93"] - ox, 1), round(d["y_f_l93"] - oy, 1)]} for d in dec],
          open(OUT / "ligne_h_declivites_sncf.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

# ---------------------------------------------------------------- resume
allx = [p[0] for t in export["tracks"] for p in t["points"]]
allz = [p[2] for t in export["tracks"] for p in t["points"]]
ally = [p[1] for t in export["tracks"] for p in t["points"]]
print(f"voies: {len(export['tracks'])}, {sum(t['length_m'] for t in export['tracks'])/1000:.1f} km")
print(f"etendue X {min(allx):.0f}..{max(allx):.0f} m, Z {min(allz):.0f}..{max(allz):.0f} m, alt {min(ally):.1f}..{max(ally):.1f} m")
print(f"gares: {len(gares)}, declivites SNCF: {len(dec)}")
