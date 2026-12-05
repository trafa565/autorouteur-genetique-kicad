# Week-end du 5 au 8 décembre (validé par Boss) : imitation et évolution en alternance jusqu'à lundi 06:00.
# Évaluation sur 3 cartes gardées de côté (EDV2, LMA, Chargeur30W). Chaque étape part du meilleur
# modèle connu sur ces 3 cartes (essais\_choisir_meilleur.py).
#   1. imitation, pénalité des interdits progressive 0,2 -> 1        samedi    -> 15:30
#   2. évolution, 500 exercices par tour                                samedi    -> dimanche 09:00
#   3. imitation, même réglage que 1                                   dimanche  -> 15:30
#   4. évolution, 500 exercices par tour                                dimanche  -> lundi 06:00
$ErrorActionPreference = "Continue"
$R = "D:\KICAD_NEURONAL\autorouteur-genetique-kicad"
Set-Location $R
$py = "$R\.venv\Scripts\python.exe"
$W = "$R\essais\weekend-20261205"
New-Item -ItemType Directory -Force $W | Out-Null
$cartes = "EDV2,LMA,Chargeur30W"
function Write-Etape($t) { Add-Content -Path "$W\deroulement.txt" -Value ("{0:yyyy-MM-dd HH:mm:ss} {1}" -f (Get-Date), $t) -Encoding utf8 }

Copy-Item "$R\bibliotheque\nuit-0412-evolution-67p4.pt" "$W\depart-1.pt" -Force
Write-Etape "étape 1 : imitation depuis nuit-0412-evolution-67p4"
& $py -m autorouteur.imiter --modeles "essais\we1-imitation-20261205" --depart "$W\depart-1.pt" --carte-evaluation $cartes --poids-interdit-depart 0.2 --poids-interdit 1 --rampe-interdit 500 --jusqua 15:30

& $py "$R\essais\_choisir_meilleur.py" "$W\depart-2.pt" "$W\depart-1.pt" "essais\we1-imitation-20261205"
Write-Etape "étape 2 : évolution, 500 exercices par tour"
& $py -m autorouteur.entrainer --modeles "essais\we2-evolution-20261205" --depart "$W\depart-2.pt" --selection evolution --exercices 500 --validation-tous-les 5 --retour-apres 25 --carte-evaluation $cartes --jusqua 09:00

& $py "$R\essais\_choisir_meilleur.py" "$W\depart-3.pt" "$W\depart-2.pt" "essais\we2-evolution-20261205"
Write-Etape "étape 3 : imitation"
& $py -m autorouteur.imiter --modeles "essais\we3-imitation-20261206" --depart "$W\depart-3.pt" --carte-evaluation $cartes --poids-interdit-depart 0.2 --poids-interdit 1 --rampe-interdit 500 --jusqua 15:30

& $py "$R\essais\_choisir_meilleur.py" "$W\depart-4.pt" "$W\depart-3.pt" "essais\we3-imitation-20261206"
Write-Etape "étape 4 : évolution, 500 exercices par tour"
& $py -m autorouteur.entrainer --modeles "essais\we4-evolution-20261206" --depart "$W\depart-4.pt" --selection evolution --exercices 500 --validation-tous-les 5 --retour-apres 25 --carte-evaluation $cartes --jusqua 06:00

& $py "$R\essais\_choisir_meilleur.py" "$W\meilleur-weekend.pt" "$W\depart-4.pt" "essais\we4-evolution-20261206"
Copy-Item "$W\meilleur-weekend.pt" "$R\bibliotheque\weekend-0512.pt" -Force
Write-Etape "fin du week-end : meilleur modèle copié en bibliotheque\weekend-0512.pt"
