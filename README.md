# Terrain de la ligne H

> Jeu de données géographiques servant de terrain pour un monde VRChat. Il contient des tuiles de relief, des orthophotos IGN et des masques de bâtiments dans une structure optimisée pour le chargement en jeu.

**Page :** https://cheeserindo.github.io/ligneh-terrain/

## Données

- **Relief :** IGN RGE ALTI
- **Orthophotos :** IGN BD ORTHO
- **Bâtiments :** IGN BD TOPO
- **Licence :** Licence ouverte Etalab 2.0
- **Système de coordonnées :** Lambert 93
- **Origine :** `652716.362, 6864738.73`

## Structure

```text
ligneh-terrain/
├── index.html         Présentation publiée sur GitHub Pages
├── terrain.json       Index des tuiles, dimensions, altitude et bâtiments
├── hauteurs/          10 atlas PNG encodant les altitudes
├── photos/            Tuiles JPG d'orthophotos
├── batiments/         Atlas PNG des masques de bâtiments
└── .nojekyll          Activation directe des fichiers statiques sur Pages
```

## Format des tuiles

Le fichier [`terrain.json`](terrain.json) décrit notamment :

| Champ | Description |
|---|---|
| `tile` | Taille d'une tuile : `2048` unités |
| `samples` | Nombre d'échantillons : `511` |
| `cell` | Taille d'une cellule : `512` |
| `perAtlas` | Nombre de tuiles par atlas : `4` |
| `atlasCount` | Nombre d'atlas de hauteur : `10` |
| `tiles` | Liste des tuiles avec coordonnées, atlas et plages d'altitude |
| `bat` | Indices de position des données de bâtiments |

Les coordonnées IGN Lambert 93 sont associées à chaque tuile par les champs `i` et `j`. Les éléments `atlas`, `cx` et `cy` indiquent où récupérer les données dans les atlas correspondants.

Les hauteurs sont encodées dans les images avec la formule documentée dans `terrain.json` :

```text
cm = (altitude + 100) × 100
couleur = (rouge << 16) | (vert << 8) | bleu
```

Les plages d'altitude disponibles peuvent être consultées directement dans les champs `hmin` et `hmax` de chaque entrée.

## Organisation des atlas

### `hauteurs/`

Contient dix atlas PNG nommés `atlas_00.png` à `atlas_09.png`. Chaque atlas regroupe plusieurs textures de relief indexées par `terrain.json`.

### `photos/`

Contient les orthophotos découpées selon les coordonnées de tuile, par exemple :

```text
T_-3_12.jpg
T_0_0.jpg
T_4_21.jpg
```

Le nom suit le motif `T_<i>_<j>.jpg`, où `i` et `j` sont les coordonnées de la tuile.

### `batiments/`

Contient les données raster des bâtiments, actuellement avec :

```text
batiments/bat_00.png
```

## Visualisation locale

Il n'y a ni compilation ni dépendance externe. Depuis une copie locale du dépôt :

```bash
python3 -m http.server 8000
```

Puis ouvrir :

```text
http://localhost:8000/
```

## Publication

Le dépôt est configuré pour GitHub Pages. Une fois les modifications poussées sur la branche `main`, la page sera disponible à l'adresse :

```text
https://cheeserindo.github.io/ligneh-terrain/
```

## Sources

- [IGN RGE ALTI](https://geoservices.ign.fr/rgealti)
- [IGN BD ORTHO](https://geoservices.ign.fr/bdortho)
- [IGN BD TOPO](https://geoservices.ign.fr/bdtopo)
- [Licence ouverte Etalab 2.0](https://www.etalab.gouv.fr/licence-ouverte-open-licence/)

## Licence des données

Les données IGN sont diffusées sous Licence ouverte Etalab 2.0. Conservez les crédits d'origine lors de réutilisation ou redistribution.

## Données de la ligne et construction automatique

- `donnees/` : voies, gares, itinéraires, signaux et aiguillages au format JSON (SNCF Réseau open data, © contributeurs OpenStreetMap, ODbL)
- `outils/` : scripts Python qui produisent tout le dépôt (`construire_tout.py`), avec une copie de secours des données OSM et SNCF dans `outils/raw/`

La GitHub Action **Construire les données de la ligne H** refait tout chaque 1er du mois, ou à la demande
(onglet *Actions* → *Run workflow*). Si un serveur OSM (Overpass) ou SNCF ne répond pas, la dernière copie de `outils/raw/` est utilisée.
