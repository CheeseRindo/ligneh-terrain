"""
Lisse localement les cassures restantes du trace (irregularites ponctuelles des donnees SNCF).
Seuls les points ou la direction change de plus de 1,5 degre sur 5 m sont rapproches de la moyenne de leurs
voisins (plusieurs passes) ; le reste du trace et les altitudes ne bougent pas.
Modifie out/ligne_h_voies.json en place (a lancer apres build_ligne_h.py, avant export_unity.py).
"""
import json, pathlib
import numpy as np

H = pathlib.Path(__file__).parent
f = H / "out/ligne_h_voies.json"
V = json.load(open(f, encoding="utf-8"))

def kinks(a):
    h = np.degrees(np.arctan2(np.diff(a[:, 0]), np.diff(a[:, 2])))
    return np.abs((np.diff(h) + 180) % 360 - 180)

before = after = 0
for t in V["tracks"]:
    a = np.array(t["points"], dtype=float)
    if len(a) < 7: continue
    before += int((kinks(a) > 3).sum())
    for _ in range(40):
        dh = kinks(a)
        bad = np.where(dh > 1.5)[0] + 1          # indice du point au sommet de la cassure
        bad = bad[(bad >= 2) & (bad <= len(a) - 3)]
        if len(bad) == 0: break
        for i in bad:
            for j in (i - 1, i, i + 1):
                a[j, 0] = (a[j - 1, 0] + 2 * a[j, 0] + a[j + 1, 0]) / 4
                a[j, 2] = (a[j - 1, 2] + 2 * a[j, 2] + a[j + 1, 2]) / 4
    after += int((kinks(a) > 3).sum())
    t["points"] = [[round(float(x), 2), float(y), round(float(z), 2)] for x, y, z in a]
json.dump(V, open(f, "w", encoding="utf-8"), ensure_ascii=False)
print(f"cassures > 3 deg : {before} -> {after}")
