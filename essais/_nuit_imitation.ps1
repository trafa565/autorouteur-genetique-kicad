# Nuit du 5 au 6 décembre (demande de Boss) : imitation depuis zéro sur toutes les cartes sauf les 3 de test,
# en parallèle de l'évolution du week-end. Le meilleur modèle (moyenne des 3 cartes) servira de départ à une évolution dimanche.
Set-Location D:\KICAD_NEURONAL\autorouteur-genetique-kicad
.\.venv\Scripts\python.exe -m autorouteur.imiter --modeles essais\nuit-imitation-20261205 --carte-evaluation EDV2,LMA,Chargeur30W --jusqua 07:00
