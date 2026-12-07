# Semaine du 7 décembre, plan « 90 », n°4 : évolution qui tire 3 fois plus souvent les pistes > 5 mm et avec via.
# Note sur 5 cartes de test (n°2), record seulement s'il bat le précédent d'au moins 1 point.
Set-Location D:\KICAD_NEURONAL\autorouteur-genetique-kicad
$min = [int]((Get-Date "2026-12-08 08:00") - (Get-Date)).TotalMinutes
.\.venv\Scripts\python.exe -m autorouteur.entrainer --modeles essais\sem-n4-evolution-longues --depart bibliotheque\pop254-0712-68p65.pt --selection evolution --variations 126 --exercices 500 --favoriser-longues 3 --marge-record 1 --validation-tous-les 5 --retour-apres 25 --carte-evaluation EDV2,LMA,Chargeur30W,PAO,REGULATEUR_48V --duree $min
