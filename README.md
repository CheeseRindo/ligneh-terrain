# Terrain et donnees de la ligne H (monde VRChat)

Donnees lues par le monde VRChat « Transilien H - simulateur Z 50000 » pendant le jeu :

- `hauteurs/` relief (IGN RGE ALTI), `photos/` orthophotos (IGN BD ORTHO), `batiments/` blocs (IGN BD TOPO)
- `donnees/` voies, itineraires, signaux, aiguillages (SNCF Reseau open data, OpenStreetMap)
- `outils/` scripts Python qui produisent tout cela

La GitHub Action **Construire les donnees de la ligne H** refait tout chaque 1er du mois
(ou a la demande : onglet *Actions* → *Run workflow*) et publie le resultat.

Sources : IGN - Geoplateforme (Licence Ouverte Etalab 2.0) ; SNCF Reseau (Licence Ouverte) ;
© contributeurs OpenStreetMap (ODbL).
