# Semaine du 7 décembre, plan « 90 », n°5 : réseau plus grand (vision 3vues_l, 260 804 poids, 4 fois plus),
# entraîné depuis zéro par imitation sur le GPU jusqu'à jeudi 08:00, puis affiné par évolution (étape suivante).
# Pistes longues et avec via tirées 2 fois plus souvent ; note sur 5 cartes de test tous les 20 lots.
Set-Location D:\KICAD_NEURONAL\autorouteur-genetique-kicad
$min = [int]((Get-Date "2026-12-10 08:00") - (Get-Date)).TotalMinutes
.\.venv\Scripts\python.exe -m autorouteur.imiter --modeles essais\sem-n5-imitation-grand --vision 3vues_l --favoriser-longues 2 --marge-record 1 --evaluation-tous-les 20 --carte-evaluation EDV2,LMA,Chargeur30W,PAO,REGULATEUR_48V --duree $min
