"""Convertit out/ligne_h_voies.json + gares en un format lisible par JsonUtility (tableaux a plat)."""
import json, pathlib
from chemins import DATA, SITE
H = pathlib.Path(__file__).parent
V = json.load(open(H / "out/ligne_h_voies.json", encoding="utf-8"))
G = json.load(open(H / "out/ligne_h_gares.json", encoding="utf-8"))
flat = lambda runs: [v for r in runs for v in r]
out = {"originLambert93": V["origin_lambert93"], "tracks": [], "stations": []}
for t in V["tracks"]:
    out["tracks"].append({"id": t["id"], "codeLigne": t["code_ligne"], "voie": t["voie"],
        "codeVoie": t["code_voie"], "pkDebut": t["pk_debut"] or "", "pkFin": t["pk_fin"] or "",
        "lengthM": t["length_m"], "points": [c for p in t["points"] for c in p],
        "bridges": flat(t["bridges"]), "tunnels": flat(t["tunnels"]), "covered": flat(t.get("covered", [])), "vmax": flat(t["vmax_runs"])})
for g in G["gares"]:
    out["stations"].append({"name": g["name"], "x": g["x"], "z": g["z"], "yTerrain": g["y_terrain"]})
dst = DATA / "ligne_h_unity.json"
json.dump(out, open(dst, "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
print(dst, len(out["tracks"]), "voies", len(out["stations"]), "gares")
