# Autorouteur génétique pour KiCad

Un réseau de neurones qui apprend **votre façon de router** à partir de vos propres cartes,
entraîné par **algorithme génétique**, pour proposer en grisé dans KiCad la piste que vous
êtes en train de router.

## Le plan

| Étape | Contenu | État |
|---|---|---|
| 1 | Base d'exercices tirée de vos PCB + système de notation | ✅ fait |
| 2 | Réseau de neurones et entraînement génétique sur GPU | ✅ fait |
| 2 bis | Mode hybride (imitation puis génétique) et interface web des essais | ✅ fait |
| 3 | Entraînement automatique la nuit (21h → 6h) et rapport à 7h | à venir |
| 4 | Intégration dans KiCad : piste proposée en grisé (bouton « Autorouteur IA ») | fait, à affiner |

## Comment ça marche (étape 1)

1. **Lecture des cartes** (`autorouteur/pcb.py`) : lit les fichiers `.kicad_pcb` de KiCad 5 à 10
   (pistes, arcs, vias, pastilles, zones interdites, contour, isolement).
2. **Découpage en exercices** (`autorouteur/exercices.py`) : chaque piste que vous avez routée,
   d'une pastille (ou jonction) à une autre, devient un exercice. On la retire de la carte et
   l'IA devra la retrouver. Votre piste sert de corrigé.
3. **Notation** (`autorouteur/notation.py`) : une note de 0 à 100 qui mesure à quel point la
   piste proposée ressemble à la vôtre, moins des pénalités (collisions, virages de 90° ou plus,
   angles hors 45°, vias en trop ou en moins). Si la piste n'arrive pas à destination, la note
   est fortement réduite. Tous les réglages sont dans `REGLAGES` en haut du fichier.

## Installation sous Windows (débutant)

1. Installez Python 3.11 ou plus récent depuis https://www.python.org/downloads/
   (cochez **« Add python.exe to PATH »** pendant l'installation).
2. Ouvrez **PowerShell** dans le dossier du projet (clic droit dans le dossier → « Ouvrir dans le terminal »).
3. Tapez :
   ```powershell
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   pip install torch --index-url https://download.pytorch.org/whl/cu124
   ```
   La dernière ligne installe PyTorch avec la prise en charge de votre carte graphique (CUDA).
4. Vérifiez que le GPU est bien vu (doit afficher `True`) :
   ```powershell
   python -c "import torch; print(torch.cuda.is_available())"
   ```

## Construire la base d'exercices

```powershell
python -m autorouteur.extraire "C:\chemin\vers\vos\PCB" --sortie donnees
```

Le script parcourt le dossier (et ses sous-dossiers), puis crée :
- `donnees\exercices\<carte>.json.gz` : les exercices de chaque carte ;
- `donnees\rapport_extraction.md` : un résumé avec des images d'exemple.

Si le fichier `.kicad_pro` est à côté du `.kicad_pcb`, l'isolement de la classe « Default » est
lu automatiquement. Sinon on prend 0,15 mm, ou la valeur donnée avec `--isolement 0.2`.

## Comment ça marche (étape 2)

- **Simulateur** (`autorouteur/simulateur.py`) : chaque exercice devient une grille de cases de 0,1 mm.
  La tête de piste avance par pas de 0,25 mm. Comme le routeur interactif de KiCad, les mouvements qui
  violeraient l'isolement sont refusés, et les virages de 90° ou plus sont impossibles.
  À chaque exercice, on retire au hasard de 1 à toutes les autres pistes de la carte (remplacées par leur
  chevelu), ou aucune dans 20 % des cas.
- **Ce que voit le réseau** : des grilles centrées sur la tête de piste (par défaut 8 mm, 16 mm et 64 mm, voir `--vision`)
  (zones interdites et cuivre de la même équipotentielle pour chaque couche, chevelu, cible),
  plus quelques nombres (direction et distance de la cible, couches, direction actuelle, vias posés).
- **Ce qu'il décide** : à chaque pas, une action parmi 11 : 8 directions à 45° ou un via vers l'une
  des 3 autres couches.
- **Réseau** (`autorouteur/reseau.py`) : environ 64 000 poids avec la vision `3vues`, plus un « instinct » qui pousse vers la cible.
  Chaque réseau part de cet instinct et apprend à s'en écarter pour router comme vous.
- **Algorithme génétique** (`autorouteur/genetique.py`) : population de 128 réseaux. À chaque génération,
  tous routent 24 exercices tirés au hasard, les 6 % meilleurs sont gardés, et les autres places sont
  remplies par croisement des 25 % meilleurs puis mutation.
- **Carte d'évaluation** (`autorouteur/donnees.py`) : une carte entière est gardée de côté et ne sert
  jamais à l'entraînement. Par défaut c'est la carte de taille moyenne (avec vos données : `PAO`).
  Tous les modes sont notés sur les mêmes 128 pistes de cette carte, ce qui permet de les comparer.
- **Augmentation ×8** : chaque exercice est tiré au hasard tourné de 0°, 90°, 180° ou 270°, avec ou
  sans miroir. Huit fois plus de situations différentes, sans rien router de plus.
  `--sans-augmentation` la désactive.

## Précision aux pastilles

- **Accrochage automatique** : dès que la tête de piste est à moins de 0,8 mm de la pastille cible, le
  simulateur termine la piste avec au plus deux segments à 45° qui arrivent **exactement au centre** de la
  pastille, comme le routeur interactif de KiCad. Pas de 90°, isolement respecté.
- **Isolement exact** : près des obstacles, la distance est calculée sur la forme réelle des pistes, vias et
  pastilles (rectangles à coins arrondis compris), pas sur des cases.
- Ces deux points ne dépendent pas de la vision choisie : la vision sert au réseau à « comprendre » la
  situation, la précision géométrique est assurée par le simulateur.

## Les deux modes d'entraînement

| Mode | Principe | Commande |
|---|---|---|
| **Génétique** | 128 réseaux routent, on garde les meilleurs, on croise, on mute. Part de zéro. | `autorouteur.entrainer` |
| **Hybride** | 1) **Imitation** : le réseau apprend directement vos choix, pas à pas. 2) **Affinage génétique** à partir de ce réseau. | `autorouteur.imiter` puis `autorouteur.entrainer --depart ...` |

**Imitation** (`autorouteur/imitation.py`, `autorouteur/professeur.py`) : on retire une de vos pistes,
et à chaque pas un « professeur » traduit votre tracé en l'action correspondante (direction à 45° ou via).
Le réseau donne ses scores pour les 11 actions (les actions interdites sont masquées) et on corrige ses poids
pour qu'il choisisse la même (entropie croisée, optimiseur Adam). C'est beaucoup plus rapide que l'algorithme
génétique pour apprendre les bases. Après 200 lots, une partie des pas est jouée avec les choix du réseau
lui-même (méthode « DAgger ») pour qu'il apprenne aussi à revenir sur votre tracé quand il s'en écarte.

Le réseau obtenu a exactement le même format : l'algorithme génétique l'affine ensuite. Toute la
population part de lui, avec de petites variations, et la note du réseau de départ est le premier
record à battre.

À savoir pour lire les notes : le professeur suit votre piste sur la grille du simulateur (pas de 0,25 mm,
45° seulement). Il obtient lui-même environ **80/100** sur la carte d'évaluation, c'est donc à peu près le
plafond de l'imitation. Au-delà, c'est l'affinage génétique qui peut gagner des points.

Sortie « longueur de segment » : elle n'a **pas** été ajoutée. Elle compliquerait le masquage des actions
interdites et l'accrochage aux pastilles, et changerait le format du réseau, pour un gain de vitesse dont
on n'a pas besoin (moins de 1 ms par décision avec `3vues`). Les longs segments droits sont simplement
plusieurs pas dans la même direction, fusionnés à l'affichage.

## L'interface web (le plus simple)

Double-cliquez sur **lancer_interface.bat** dans le dossier du projet (ou sur son raccourci). Il se place
dans le dossier du projet et utilise le Python de `.venv`. En ligne de commande, il faut être **dans le
dossier du projet** (sinon : « No module named 'autorouteur' ») :

```powershell
.\.venv\Scripts\python -m autorouteur.interface
```

Le navigateur s'ouvre sur http://127.0.0.1:8765 (tout reste sur votre PC). Elle permet de :

- **régler et lancer un essai** : mode hybride, génétique ou imitation, vision, carte d'évaluation,
  augmentation, population, mutation, durée en minutes ou « jusqu'à 06:00 »… ;
- **l'arrêter** : « Arrêter proprement » sauvegarde à la fin de la génération en cours ;
- **suivre en direct** la note sur la carte d'évaluation, et la perte et la précision de l'imitation
  ou les notes de chaque génération ;
- **voir les pistes** : bouton « Afficher les pistes ». Sur la carte d'évaluation, votre piste (large et pâle)
  et celle de l'IA (fine, contour blanc), piste par piste, des moins bonnes aux meilleures ;
- **comparer** plusieurs essais : cochez-les puis « Comparer ». Courbes selon le temps de calcul ou les
  générations, et tableau des réglages.

Chaque essai est un dossier de `essais\`. En mode hybride, l'interface crée `essais\<nom>-imitation`
puis `essais\<nom>` et enchaîne les deux. Gardez-la ouverte jusqu'au début de l'affinage. Les essais
lancés en ligne de commande dans `essais\` apparaissent aussi.

## Essayer un modèle dans KiCad 10 (bouton « Autorouteur IA »)

**Installation (une seule fois)**, depuis le dossier du projet, dans PowerShell :

```powershell
powershell -ExecutionPolicy Bypass -File kicad_plugin\installer_plugin.ps1
```

Le script copie le plugin dans `Documents\KiCad\10.0\plugins\fr.autorouteur.ia`. Il y écrit aussi
l'emplacement du projet et installe `kicad-python` dans `.venv`. L'API de KiCad doit être activée
(Préférences > Plugins > « Activer le serveur d'API »). Relancez ensuite l'éditeur de PCB : un
bouton **Autorouteur IA** apparaît dans la barre d'outils. S'il n'y est pas, ouvrez Préférences >
Plugins, puis rechargez les plugins.

**Utilisation**
1. Cliquez sur le bouton : une petite fenêtre s'ouvre, toujours au premier plan.
2. Elle propose par défaut le meilleur modèle trouvé (essais et bibliothèque), mais vous pouvez en
   choisir un autre ou ouvrir un fichier .pt.
3. Tracez votre piste : à chaque morceau posé (chaque clic de l'outil de routage), l'IA dessine la
   suite jusqu'à la pastille la plus proche de la même équipotentielle qui n'y est pas encore
   reliée (les plans de cuivre comptent comme des liaisons). Vous pouvez aussi sélectionner une
   pastille ou le bout d'une piste. La proposition est tracée à l'épaisseur de votre piste (ou de
   la classe d'équipotentielle), sur un calque de dessin bien visible : jaune (Eco2.User) par
   défaut, au choix dans la fenêtre.
4. **Espace** (touche au choix) ou **Accepter** transforme la proposition en vraies pistes et vias
   (Ctrl+Z pour annuler). La touche n'est prise que si une proposition complète attend et que
   KiCad est au premier plan ; sinon elle garde son rôle habituel. **Effacer** retire la proposition.
5. Les cases à cocher règlent quand l'IA propose : pendant le tracé, à la sélection, ou seulement
   au bouton **Proposer**.

Le calcul se fait sur le processeur par défaut (0,2 à 3 s par piste). La case « Carte graphique » est
plus rapide, mais à éviter pendant un entraînement. En cas de problème, voir `kicad_ia.log` dans le
dossier du projet.

Pour essayer un modèle sans KiCad, sur un fichier de carte :
`python -m autorouteur.proposition cartes\MaCarte.kicad_pcb essais\mon-essai\meilleur_modele.pt R12 1`
## Lancer en ligne de commande

Mode génétique :
```powershell
python -m autorouteur.entrainer --donnees donnees --modeles essais\genetique --duree 30
```

Mode hybride :
```powershell
python -m autorouteur.imiter --donnees donnees --modeles essais\imitation --duree 60
python -m autorouteur.entrainer --donnees donnees --modeles essais\hybride --depart essais\imitation\meilleur_modele.pt --jusqua 06:00
```

Comparer les meilleurs modèles de plusieurs essais sur la carte d'évaluation :
```powershell
python -m autorouteur.evaluer essais\genetique essais\imitation essais\hybride
```

Options communes :
- `--duree 30` : 30 minutes, ou `--jusqua 06:00` pour s'arrêter à 6h.
- `--carte-evaluation PAO` : choisir la carte gardée de côté (par défaut, automatique). Gardez la même
  pour comparer des essais.
- `--sans-augmentation`, `--longueur-max 30` (longueur max des pistes en mm), `--appareil cuda` ou `cpu`.
- `--vision` : ce que voit le réseau.
  - `3vues` (défaut) : 8 mm à 0,25 mm + 16 mm à 0,5 mm + 64 mm à 2 mm, environ 64 000 poids ;
  - `unique_025` : une vue de 64 mm à 0,25 mm (256 × 256 cases), environ 114 000 poids, environ 10 fois plus lent ;
  - `unique_01` : une vue de 64 mm à 0,1 mm (640 × 640 cases), environ 160 000 poids, environ 65 fois plus lent.
  - `3vues_xl` : 64 mm à 0,1 mm + 120 mm à 0,1 mm + 220 mm à 0,5 mm, environ 442 000 poids, environ 370 fois plus lent.
  - `precis` : 50 mm à 0,05 mm (1000 × 1000 cases) + 220 mm à 0,5 mm, environ 250 000 poids, environ 200 fois plus lent.
  Le réseau de départ d'un essai hybride doit avoir la même vision que l'affinage.
- Génétique : `--population`, `--exercices` (par génération), `--mutation`, `--elite`, `--parents`.
- Imitation : `--exercices` (par lot), `--taux` (taux d'apprentissage), `--dagger`.
- Ctrl+C arrête proprement et sauvegarde. On peut aussi créer un fichier `ARRETER` dans le dossier de l'essai.
- Relancer la même commande reprend là où on s'était arrêté.
- Dans le dossier de l'essai : `essai.json` (mode et réglages), `journal.txt`, `mesures.jsonl` (lu par
  l'interface), `meilleur_modele.pt` (le meilleur réseau sur la carte d'évaluation), et la sauvegarde
  pour reprendre (`population.pt` ou `imitation.pt`, `etat.json`).

Dans le journal, la ligne « Point de comparaison » donne la note d'un réseau qui va simplement droit vers
la cible (l'« instinct »). L'apprentissage est réussi quand la note sur la carte d'évaluation dépasse
nettement cette valeur.

## Vérifier que tout fonctionne

```powershell
python -m pytest
```

## Confidentialité

Le fichier `.gitignore` empêche d'envoyer vos cartes (`.kicad_pcb`, `.kicad_pro`...), les données
générées et les modèles sur GitHub. Tout l'entraînement se fait sur votre PC.
