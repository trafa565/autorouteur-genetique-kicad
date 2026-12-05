# L'évolution du week-end a été relancée depuis l'interface pour 1 heure seulement (après la 2e coupure).
# Attend qu'elle s'arrête, puis la reprend jusqu'à lundi 06:00 avec _weekend_reprise.ps1.
while (Get-CimInstance Win32_Process -Filter "Name like 'python%'" | Where-Object { $_.CommandLine -like "*autorouteur.entrainer*we2-evolution-20261205*" }) { Start-Sleep 30 }
Start-Sleep 5
& "D:\KICAD_NEURONAL\autorouteur-genetique-kicad\essais\_weekend_reprise.ps1"
