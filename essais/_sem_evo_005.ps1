# Mer 9 déc (accord de Boss) : suite de l'évolution du grand réseau avec des variations de 0,005 au lieu de 0,01.
# Reprend la population sauvegardée dans essais\sem-n5-evolution-grand, jusqu'au lundi 14 décembre 06:00.
Set-Location D:\KICAD_NEURONAL\autorouteur-genetique-kicad
$min = [int]((Get-Date "2026-12-14 06:00") - (Get-Date)).TotalMinutes
.\.venv\Scripts\python.exe -m autorouteur.entrainer --modeles essais\sem-n5-evolution-grand --vision 3vues_l --depart essais\sem-n5-imitation-grand\meilleur_modele.pt --selection evolution --variations 126 --variation 0.005 --exercices 300 --favoriser-longues 2 --marge-record 1 --validation-tous-les 5 --retour-apres 25 --carte-evaluation EDV2,LMA,Chargeur30W,PAO,REGULATEUR_48V --duree $min
