"""Dossiers de sortie, reglables par variables d'environnement (utilise par la GitHub Action) :
  LIGNEH_DATA  donnees JSON lues par Unity / par le monde   (defaut : Assets/LigneH/Data du projet Unity)
  LIGNEH_SITE  site publie sur GitHub Pages                  (defaut : site_terrain/)"""
import os, pathlib
H = pathlib.Path(__file__).parent
DATA = pathlib.Path(os.environ.get("LIGNEH_DATA", H.parent.parent / "Assets/LigneH/Data"))
SITE = pathlib.Path(os.environ.get("LIGNEH_SITE", H / "site_terrain"))
DATA.mkdir(parents=True, exist_ok=True); SITE.mkdir(parents=True, exist_ok=True)
