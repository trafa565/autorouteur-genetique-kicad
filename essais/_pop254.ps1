# Dimanche 6 décembre (demande de Boss) : arrêt de l'évolution du week-end (plateau à 68,1 depuis ~150 tours),
# puis évolution avec une population plus large (254 variations par tour au lieu de 126), jusqu'à lundi 06:00.
$R = "D:\KICAD_NEURONAL\autorouteur-genetique-kicad"
Set-Location $R
$py = "$R\.venv\Scripts\python.exe"
$W = "$R\essais\weekend-20261205"
New-Item -ItemType File -Force "$R\essais\we2-evolution-20261205\ARRETER" | Out-Null
# Attend la fin de l'évolution et du script de reprise (qui choisit et copie le meilleur modèle du week-end)
while (Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like "*we2-evolution-20261205*" -or $_.CommandLine -like "*_attendre_puis_reprise*" -or $_.CommandLine -like "*_weekend_reprise*" -or $_.CommandLine -like "*_choisir_meilleur*" }) { Start-Sleep 20 }
Add-Content -Path "$W\deroulement.txt" -Value ("{0:yyyy-MM-dd HH:mm:ss} {1}" -f (Get-Date), "arrêt demandé par Boss (plateau) ; évolution population 254 depuis meilleur-weekend.pt jusqu'à lundi 06:00") -Encoding utf8
$min = [int]((Get-Date "2026-12-07 06:00") - (Get-Date)).TotalMinutes
& $py -m autorouteur.entrainer --modeles "essais\we3-evolution-pop254-20261206" --depart "$W\meilleur-weekend.pt" --selection evolution --variations 254 --exercices 500 --validation-tous-les 3 --retour-apres 15 --carte-evaluation EDV2,LMA,Chargeur30W --duree $min
