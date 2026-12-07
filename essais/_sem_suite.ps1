# Semaine du 7 décembre, plan « 90 » : quand l'imitation du grand réseau (n°5) se termine jeudi 08:00,
# l'évolution l'affine jusqu'au lundi 14 décembre 06:00 (même grand réseau, 5 cartes de test).
Set-Location D:\KICAD_NEURONAL\autorouteur-genetique-kicad
while (Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like "*sem-n5-imitation-grand*" -and $_.Name -like "python*" }) { Start-Sleep 60 }
Start-Sleep 10
$min = [int]((Get-Date "2026-12-14 06:00") - (Get-Date)).TotalMinutes
if ($min -gt 5 -and (Test-Path "essais\sem-n5-imitation-grand\meilleur_modele.pt")) {
    .\.venv\Scripts\python.exe -m autorouteur.entrainer --modeles essais\sem-n5-evolution-grand --vision 3vues_l --depart essais\sem-n5-imitation-grand\meilleur_modele.pt --selection evolution --variations 126 --exercices 300 --favoriser-longues 2 --marge-record 1 --validation-tous-les 5 --retour-apres 25 --carte-evaluation EDV2,LMA,Chargeur30W,PAO,REGULATEUR_48V --duree $min
}
