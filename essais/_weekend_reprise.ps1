# Reprise après la coupure de courant du samedi 5 décembre (~12h48).
# L'imitation de l'étape 1 faisait baisser la note sur les 3 cartes (67,3 au lot 20, puis ~62) :
# on arrête l'imitation et on garde une seule longue évolution (500 exercices par tour) jusqu'à lundi 06:00.
# Relançable : après une nouvelle coupure, l'évolution reprend où elle en était.
$ErrorActionPreference = "Continue"
$R = "D:\KICAD_NEURONAL\autorouteur-genetique-kicad"
Set-Location $R
$py = "$R\.venv\Scripts\python.exe"
$W = "$R\essais\weekend-20261205"
$E2 = "essais\we2-evolution-20261205"
$cartes = "EDV2,LMA,Chargeur30W"
function Write-Etape($t) { Add-Content -Path "$W\deroulement.txt" -Value ("{0:yyyy-MM-dd HH:mm:ss} {1}" -f (Get-Date), $t) -Encoding utf8 }

if (-not (Test-Path "$R\$E2\population.pt")) {
    Write-Etape "coupure de courant vers 12h48 : imitation arrêtée au lot 339 (la note baissait)"
    & $py "$R\essais\_choisir_meilleur.py" "$W\depart-2.pt" "$W\depart-1.pt" "essais\we1-imitation-20261205"
    Write-Etape "étape 2 : évolution, 500 exercices par tour, jusqu'à lundi 06:00"
} else {
    Write-Etape "reprise de l'évolution après un arrêt"
}
$min = [int]((Get-Date "2026-12-07 06:00") - (Get-Date)).TotalMinutes
if ($min -gt 5) {
    & $py -m autorouteur.entrainer --modeles $E2 --depart "$W\depart-2.pt" --selection evolution --exercices 500 --validation-tous-les 5 --retour-apres 25 --carte-evaluation $cartes --duree $min
}
& $py "$R\essais\_choisir_meilleur.py" "$W\meilleur-weekend.pt" "$W\depart-2.pt" $E2
Copy-Item "$W\meilleur-weekend.pt" "$R\bibliotheque\weekend-0512.pt" -Force
Write-Etape "fin du week-end : meilleur modèle copié en bibliotheque\weekend-0512.pt"
