"""Telecharge les donnees brutes de la ligne H dans raw/ (OpenStreetMap via Overpass, open data SNCF Reseau).
Ce sont exactement les requetes utilisees pour construire le projet. Les altitudes, le relief, les photos et les
batiments IGN sont telecharges par les scripts build_*.py eux-memes.

Usage : python fetch_raw.py [--force]     (sans --force, les fichiers deja presents sont gardes)

Les fichiers de raw/ sont gardes dans le depot (copie de secours) : avec --force on essaie de les mettre a jour,
et si un serveur (Overpass est souvent sature) ne repond pas, on garde la derniere copie au lieu d'echouer.
"""
import sys, time, json, pathlib, urllib.request, urllib.parse

H = pathlib.Path(__file__).parent
RAW = H / "raw"; RAW.mkdir(exist_ok=True)
FORCE = "--force" in sys.argv
UA = {"User-Agent": "ligneH-vrchat-data/1.0 (open data)"}
# OSM France d'abord (souvent le moins charge), puis VK Maps, puis les serveurs historiques
OVERPASS = ["https://overpass.openstreetmap.fr/api/interpreter",
            "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
            "https://overpass-api.de/api/interpreter", "https://overpass.kumi.systems/api/interpreter",
            "https://overpass.private.coffee/api/interpreter"]
DELAI_OVERPASS = 200       # s : un peu plus que le [timeout:180] des requetes, puis serveur suivant
BBOX_H = "(48.8,1.9,49.4,2.7)"
REL_H = f'relation["route"="train"]["ref"="H"]{BBOX_H}->.r;'
SNCF = "https://ressources.data.sncf.com/api/explore/v2.1/catalog/datasets"
BBOX_SNCF = "48.86,1.98,49.30,2.56"

OSM = {
    "osm_ligne_h.json": f'[out:json][timeout:180];{REL_H}way(r.r)["railway"];out tags geom;node(r.r);out tags;',
    "osm_gares_h.json": f'[out:json][timeout:120];{REL_H}node(r.r);out body;',
    "osm_relation_opoc.json": '[out:json][timeout:60];relation(7747971);out body;',
    "osm_opoc_geom.json": '[out:json][timeout:60];relation(7747971)->.r;way(r.r);out geom;node(r.r);out body;',
    "osm_signaux_h.json": f'[out:json][timeout:120];{REL_H}way(r.r)->.w;node(w.w)["railway"="signal"]->.s;.s out body;'
                          'way(bn.s)["railway"="rail"];out body;',
    "osm_signaux_zone.json": f'[out:json][timeout:180];{REL_H}way(r.r)->.w;node(around.w:25)["railway"="signal"]->.s;'
                             '.s out body;way(bn.s)["railway"~"rail|light_rail"];out body;',
    "osm_arbres.json": f'[out:json][timeout:240];{REL_H}way(r.r)->.w;node(around.w:600)["natural"="tree"];out skel qt;',
    "osm_quais.json": f'[out:json][timeout:180];{REL_H}way(r.r)->.w;(way(around.w:40)["railway"="platform"];way(around.w:40)["public_transport"="platform"]["train"="yes"];relation(around.w:40)["railway"="platform"];);out body geom;',
    # voies OSM detaillees de la gare de Paris-Nord (les voies SNCF y sont schematiques) : recaler_gares.py
    # toutes les voies OSM (surface et tunnel) a moins de 150 m de la ligne H : recalage des voies SNCF (recaler_voies.py)
    "osm_rails_ligne.json": f'[out:json][timeout:180];{REL_H}way(r.r)->.w;way(around.w:150)["railway"~"^(rail|light_rail)$"];out body geom;',
    "osm_rails_gares.json": '[out:json][timeout:120];way(around:700,48.8832,2.3577)["railway"="rail"];out body geom;',
    "osm_aiguillages.json": f'[out:json][timeout:120];{REL_H}way(r.r)->.w;node(around.w:15)["railway"~"switch|railway_crossing"];out body;',
}
SNCF_FILES = {
    "sncf_voies.geojson": ("fichier-de-formes-des-voies-du-reseau-ferre-national/exports/geojson", "geo_point_2d"),
    "sncf_declivite.json": ("caracteristique-des-voies-et-declivite/exports/json", "c_geo_d"),
    "sncf_vitesse.geojson": ("vitesse-maximale-nominale-sur-ligne/exports/geojson", "geo_point_2d"),
}

def get(url, data=None, timeout=300):
    req = urllib.request.Request(url, data=data, headers=UA)
    return urllib.request.urlopen(req, timeout=timeout).read()

def ok_json(b):
    try:
        d = json.loads(b)
        return (len(d.get("elements", [])) > 0) if isinstance(d, dict) and "elements" in d else bool(d)
    except Exception:
        return False

for name, q in OSM.items():
    dst = RAW / name
    if dst.exists() and not FORCE: continue
    body = urllib.parse.urlencode({"data": q}).encode()
    for essai in range(2 * len(OVERPASS) if not dst.exists() else len(OVERPASS)):
        url = OVERPASS[essai % len(OVERPASS)]
        try:
            b = get(url, body, timeout=DELAI_OVERPASS)
            if ok_json(b): dst.write_bytes(b); print("OSM ", name, len(b) // 1024, "Ko"); break
            raise IOError(b[:200])
        except Exception as e:
            print("  nouvel essai", name, url, str(e)[:120]); time.sleep(5 if essai < len(OVERPASS) else 30)
    else:
        if not dst.exists(): raise SystemExit("echec " + name)
        print("  Overpass indisponible : copie de secours gardee pour", name)
    time.sleep(5)          # politesse envers les serveurs Overpass

for name, (path, champ) in SNCF_FILES.items():
    dst = RAW / name
    if dst.exists() and not FORCE: continue
    url = f"{SNCF}/{path}?" + urllib.parse.urlencode({"where": f"in_bbox({champ},{BBOX_SNCF})"})
    for essai in range(5 if not dst.exists() else 3):
        try:
            b = get(url)
            if ok_json(b): dst.write_bytes(b); print("SNCF", name, len(b) // 1024, "Ko"); break
            raise IOError(b[:200])
        except Exception as e:
            print("  nouvel essai", name, str(e)[:120]); time.sleep(10 + 10 * essai)
    else:
        if not dst.exists(): raise SystemExit("echec " + name)
        print("  SNCF indisponible : copie de secours gardee pour", name)
print("donnees brutes pretes dans", RAW)
