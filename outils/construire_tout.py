"""Reconstruit toutes les donnees de la ligne H, de bout en bout (utilise par la GitHub Action).

  1. fetch_raw.py            OSM + SNCF (raw/)
  2. build_ligne_h.py        voies + altitudes IGN (out/), recaler_gares.py (voies de Paris-Nord sur OSM)
  3. lisser_cassures.py, export_unity.py
  4. itineraire, signaux, aiguillages (Paris-Nord -> Pontoise, relation OSM 7747971)
  5. build_terrain.py, build_batiments.py, build_batiments_detail.py, build_hd.py, build_arbres.py (site)
  6. copie des JSON dans SITE/donnees/ (lus par le monde pendant le jeu)

Usage : python construire_tout.py [--force]   (--force : retelecharge OSM et SNCF)
"""
import sys, subprocess, shutil, pathlib, time
from chemins import DATA, SITE

H = pathlib.Path(__file__).parent
PY = sys.executable
ITINERAIRES = [("7747971", "OPOC")]

def run(*args):
    t = time.time()
    print(f"\n=== {' '.join(args)}", flush=True)
    subprocess.run([PY, "-u", *args], cwd=H, check=True)
    print(f"    ({time.time() - t:.0f} s)", flush=True)

run("fetch_raw.py", *(["--force"] if "--force" in sys.argv else []))
run("build_ligne_h.py")
run("recaler_gares.py")
run("lisser_cassures.py")
run("export_unity.py")
for rel, code in ITINERAIRES:
    run("build_itineraire.py", rel, code)
    run("build_signaux.py", code)
    run("build_aiguillages.py", code)
run("build_quais.py")
run("build_terrain.py")
run("build_batiments.py")
run("build_batiments_detail.py")
run("build_hd.py")
run("build_arbres.py")

# donnees de la ligne publiees avec le site
for f in (H / "out").glob("ligne_h_*.json"):
    shutil.copy2(f, DATA / f.name)
dst = SITE / "donnees"; dst.mkdir(exist_ok=True)
for f in DATA.glob("*.json"):
    if f.resolve() != (dst / f.name).resolve():
        shutil.copy2(f, dst / f.name)
print("\nTermine :", SITE)
