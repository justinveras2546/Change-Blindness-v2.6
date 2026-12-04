# Change Blindness v2.6

Expérience de **cécité au changement** (paradigme du *flicker* ; Rensink, O'Regan & Clark, 1997) : une photo clignote entre deux versions séparées par un écran gris, et **trois objets changent en même temps** (ils disparaissent ou changent de couleur). Le participant **clique sur chaque changement** qu'il trouve. L'ordre et le temps de découverte des 3 changements indiquent quels objets de la scène attirent l'attention.

**Question de recherche.** Les objets que les humains remarquent sont-ils ceux qui comptent pour les réseaux de neurones de vision (ResNet-50, ViT-B/16, DINO) ? Et quelle mesure des réseaux s'en approche le plus : leurs **cartes de saillance** (Grad-CAM, attention) ou la **perturbation de leurs représentations internes** par le changement ?

**Travaux précédents.** Ma et al. (2013) ont déjà prédit la difficulté à voir un changement avec un modèle de saillance calculé à partir des propriétés de l'image (complexité du fond, ampleur du changement), sans réseau de neurones. Kiat et Luck (2026) ont prédit la détection des changements dans des scènes réelles à partir de la distance entre les représentations des deux images dans un réseau de neurones (CORnet-S). Ce projet compare de la même façon les objets trouvés par les humains à la saillance et aux représentations de réseaux de vision actuels.

Toutes les photos viennent de **COCO-FreeView** (Chen et al., 2022) : 10 observateurs les ont regardées librement pendant 5 s avec un oculomètre. On peut donc aussi comparer la détection des changements au regard humain.

- **Passer l'expérience en ligne :** https://justinveras2546.github.io/Change-Blindness-v2.6/
- **Analyse des données :** [`analyse.ipynb`](analyse.ipynb) (28 participants)
- Programmée avec [goxpyriment](https://github.com/chrplr/goxpyriment) (Go, SDL3).

---

## Sommaire

1. [Contenu du dépôt](#1-contenu-du-dépôt)
2. [Lancer l'expérience sur son ordinateur](#2-lancer-lexpérience-sur-son-ordinateur)
3. [Version en ligne (navigateur)](#3-version-en-ligne-navigateur)
4. [Récupérer les données](#4-récupérer-les-données)
5. [Reproduire les résultats](#5-reproduire-les-résultats)
6. [Déroulement de l'expérience](#6-déroulement-de-lexpérience)
7. [Format des données](#7-format-des-données)
8. [Stimuli](#8-stimuli)
9. [Références](#9-références)

---

## 1. Contenu du dépôt

| Chemin | Contenu |
|--------|---------|
| `main.go`, `main_test.go` | Le programme de l'expérience et ses tests |
| `stimuli/` | Les 46 photos, leurs variantes, masques et régions (intégrés dans l'exécutable) |
| `web/index.html` | Page de la version navigateur (pseudo, âge, envoi automatique des résultats) |
| `.github/workflows/pages.yml` | Publication automatique de la version navigateur sur GitHub Pages |
| `data/` | Données des participants (un `.csv` par session) et `participants.csv` (liste des sessions et exclusions) |
| `saliency/` | Mesures des réseaux et du regard, déjà calculées (voir [section 5](#5-reproduire-les-résultats)) |
| `analyse.ipynb` | **L'analyse complète**, avec ses résultats et figures |
| `requirements-analysis.txt` | Paquets Python nécessaires au notebook |
| `tools/` | Scripts Python : fabrication des stimuli et calcul des mesures des réseaux |
| `results/` | Premières analyses sur une session pilote (12 novembre 2026, un seul sujet) ; remplacées par `analyse.ipynb` |

---

## 2. Lancer l'expérience sur son ordinateur

### Installation

Il suffit d'installer **Go 1.25 ou plus récent** : https://go.dev/dl/. SDL (la bibliothèque d'affichage) est intégrée à l'exécutable, il n'y a rien d'autre à installer.

Puis récupérer le dépôt :

```bash
git clone https://github.com/justinveras2546/Change-Blindness-v2.6.git
cd Change-Blindness-v2.6
```

### Lancer

```bash
go run . -w -s 1          # en fenêtre, participant n° 1
go run . -s 1             # en plein écran (conditions réelles)
```

Le premier lancement télécharge les dépendances Go et compile (une minute environ). On quitte à tout moment avec **Échap**.

Pour fabriquer un exécutable à distribuer :

```bash
./build.sh                # macOS / Linux → ./Change-Blindness -s 1
build.bat                 # Windows       → Change-Blindness.exe -s 1
```

### Options

| Option | Par défaut | Rôle |
|--------|-----------|------|
| `-s N` | — | Numéro du participant : il fixe le tirage des photos et des changements (le même numéro redonne la même session) |
| `-w` | non | Mode fenêtre (1024×768) au lieu du plein écran |
| `-d N` | -1 | Écran à utiliser (-1 = écran principal) |
| `-pseudo X`, `-age N` | — | Pseudo et âge, enregistrés dans le fichier `-info.txt` |
| `-n N` | 25 | Nombre de photos par participant |
| `-max MS` | 15000 | Durée maximale d'un essai (ms) |
| `-tolerance PX` | 25 | Un clic à moins de cette distance d'un objet changé le trouve |
| `-practice` | true | Essais d'entraînement au début (`-practice=false` pour les sauter) |

### Où sont les résultats ?

Dans le dossier `goxpy_data/` du dossier personnel (`C:\Users\<nom>\goxpy_data\` sous Windows), un fichier par session :
- `Change-Blindness-v2.6_sub-<numéro>_date-<date>.csv` : les données ;
- `…-info.txt` : informations sur la session (pseudo, âge, mais aussi nom de l'ordinateur et de l'utilisateur : **ne pas le partager**).

Pour les analyser, copier le `.csv` dans `data/` (voir [section 4](#4-récupérer-les-données)).

### Tests

```bash
go test ./...
```

Ils vérifient notamment que les deux versions d'une photo sont identiques au pixel près en dehors des 3 objets changés, et que les gros changements sont tirés moins souvent.

---

## 3. Version en ligne (navigateur)

La même expérience tourne dans le navigateur (compilée en WebAssembly) : https://justinveras2546.github.io/Change-Blindness-v2.6/

- Le participant entre un **pseudo** et son **âge**, puis passe l'expérience en plein écran.
- À la fin, les résultats sont **envoyés automatiquement** à [DataPipe](https://pipe.jspsych.org) (de Leeuw, 2024), qui les dépose sur le projet OSF de l'expérimentateur. Si l'envoi échoue, le fichier est téléchargé et le participant est invité à l'envoyer par e-mail.

---

## 4. Récupération des données

### Ce qui a été fait

1. **Collecte.** Les participants ont passé la version en ligne. À la fin de chaque session, DataPipe a déposé les résultats sur le stockage OSF du projet.
2. **Téléchargement.** Tout le dossier OSF a été téléchargé d'un coup : 37 archives `.zip`, une par session, nommées `Change-Blindness-v2.6_sub-<id>_date-<date>.zip`. Chaque archive contient deux fichiers :
   - `…csv` : les essais (une ligne par changement, voir section 7) ;
   - `…-info.txt` : le pseudo, l'âge et des informations sur l'ordinateur.
3. **Tri.** Les 37 `.csv` ont été copiés dans `data/`. Les `.zip` et les `-info.txt` restent **hors du dépôt**, car les `-info.txt` contiennent le nom de l'ordinateur du participant.
4. **Liste des sessions.** `data/participants.csv` a été rempli avec une ligne par session (colonnes ci-dessous) :
   - l'âge est recopié depuis le `-info.txt` ;
   - les comptes sont calculés depuis le `.csv` ;
   - chaque session est marquée retenue ou exclue, selon les critères ci-dessous.
5. **Analyse.** `analyse.ipynb` lit `data/participants.csv` et ne charge que les sessions avec `excluded = 0` (voir section 5).

| Colonne | Contenu |
|---------|---------|
| `file` | Nom du `.csv` dans `data/` |
| `subject_id`, `date` | Numéro de session et date (dans le nom du fichier) |
| `age` | Âge (dans le `-info.txt`) |
| `main_trials`, `changes_found`, `false_clicks` | Nombre de photos, de changements trouvés et de clics à côté |
| `excluded`, `reason` | `1` si la session est exclue, et pourquoi |

Critères d'exclusion, fixés avant de regarder les résultats :

| Critère | Sessions exclues |
|---------|------------------|
| Session incomplète (moins de 25 photos) | 4 |
| Répétition d'une session déjà passée (rechargement de la page : seule la première est gardée) | 2 |
| Clics au hasard (plus de 25 clics à côté des changements) | 2 |
| Expérimentateur | 1 |

Avec ces critères, **28 sessions sont retenues sur 37**.

### Ajouter de nouvelles données (à la main)

1. **Récupérer le fichier.**
   - Session en ligne : télécharger la nouvelle archive depuis OSF et la décompresser **hors du dépôt**. Si l'envoi automatique avait échoué, le participant a envoyé le fichier par e-mail.
   - Session locale : les fichiers sont dans `goxpy_data/` (section 2).
2. **Copier le `.csv`** dans `data/`, sans le renommer. Ne pas copier le `-info.txt`.
3. **Ajouter une ligne** à la fin de `data/participants.csv` :
   - `file`, `subject_id` et `date` se lisent dans le nom du fichier ;
   - `age` se lit dans le `-info.txt` ;
   - les trois comptes se calculent avec la commande ci-dessous ;
   - `excluded` vaut `0`, ou `1` si un critère d'exclusion s'applique ; dans ce cas, mettre la raison dans `reason`.

   ```bash
   python -c "import pandas as pd, sys; m = pd.read_csv(sys.argv[1], dtype=str).query('phase == \"main\"'); t = m.drop_duplicates('trial'); print('main_trials', m.trial.nunique(), '| changes_found', (m.found.str.lower() == 'true').sum(), '| false_clicks', sum(len([x for x in str(s).split('|') if x and x != 'nan']) for s in t.false_clicks))" data/<fichier>.csv
   ```

4. **Relancer le notebook** (section 5, niveau 1). Tous les chiffres et toutes les figures sont recalculés avec la nouvelle session.

---

## 5. Reproduire les résultats

Il y a trois niveaux, du plus simple au plus lourd. **Le niveau 1 suffit à reproduire toutes les figures et tous les chiffres du notebook** : les mesures des réseaux et du regard sont déjà calculées dans `saliency/`.

### Niveau 1 — Relancer l'analyse (quelques minutes, pas de GPU)

Python 3.10 ou plus récent (testé avec Python 3.12, pandas 2.3, NumPy 2.5, SciPy 1.18, matplotlib 3.11). Depuis la racine du dépôt :

```bash
python -m venv build/venv-analyse
build/venv-analyse/Scripts/activate          # Windows (Git Bash)
# source build/venv-analyse/bin/activate     # macOS / Linux
pip install -r requirements-analysis.txt
```

Puis, au choix :

```bash
jupyter notebook analyse.ipynb               # ouvrir et exécuter les cellules une à une
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 analyse.ipynb   # tout relancer d'un coup
```

Le notebook doit être exécuté **depuis la racine du dépôt** (il lit `data/`, `stimuli/` et `saliency/`). L'exécution complète prend 2 à 4 minutes.

**Ce que contient le notebook**

| Section | Contenu |
|---------|---------|
| 1. Participants | Sessions reçues, exclusions, âge |
| 2. Mesures par objet | Rassemble pour chaque changement les mesures des réseaux, du regard et des descriptions COCO |
| 3. Statistiques descriptives | Taux de détection, temps de découverte, exemples d'essais |
| 4. Trouvé en premier | Le changement trouvé en 1er est-il celui que chaque mesure classe en tête ? (test t de Student sur les 28 participants, graphique par participant) |
| 5. Cartes humaines objet par objet | Score de détection de chaque objet, plafond de bruit, corrélations avec les mesures |
| 6. Exemples | Photos coloriées selon le score humain, le regard et la distance DINO |
| 7. Oculométrie et descriptions COCO | Où regardent les humains (COCO-FreeView) comparé aux cartes des réseaux ; objets cités dans les descriptions |
| 8. Contrôle bas niveau | Différence de pixels, LPIPS, saillance bas niveau |
| 9. Couche par couche | Distance des représentations à chaque profondeur des réseaux |
| 10. Robustesse | Comparaison des réseaux par bootstrap |
| 11. Analyses secondaires | Type de changement, apparition / disparition, apprentissage, différences individuelles, biais spatiaux |
| 12. Conclusions | Résultats, interprétation et limites, puis références |

### Niveau 2 — Recalculer les mesures des réseaux (GPU conseillé)

Les fichiers de `saliency/` viennent des scripts de `tools/`. Pour les recalculer, il faut PyTorch et quelques paquets (les fichiers de travail vont dans `build/`, ignoré par git) :

```bash
python -m venv build/venv
build/venv/Scripts/python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124   # ou sans --index-url pour la version CPU
build/venv/Scripts/python -m pip install numpy scipy matplotlib pillow opencv-python-headless pycocotools timm grad-cam lpips
```

| Fichier produit dans `saliency/` | Script | Contenu |
|---|---|---|
| `model_saliency.csv`, `maps/` | `tools/model_saliency.py` | Grad-CAM (Selvaraju et al., 2017) et distance des représentations de ResNet-50 (He et al., 2016) et ViT-B/16 (Dosovitskiy et al., 2021) |
| `dino_feat_dist.csv` | `tools/dino_feat_dist.py` | Distance des représentations de DINO (Caron et al., 2021) |
| `attention/` | `tools/vit_attention.py --data data` | Cartes d'attention [CLS] et *rollout* (Abnar & Zuidema, 2020) du ViT et de DINO |
| `caption_importance.csv` | `tools/caption_importance.py --data data` | Part des 5 descriptions COCO (Chen et al., 2015) qui citent chaque objet |
| `lowlevel.csv`, `layerwise_feat_dist.csv` | `tools/control_measures.py` | Différence de pixels, LPIPS (Zhang et al., 2018), saillance *spectral residual* (Hou & Zhang, 2007) ; distance couche par couche |
| `freeview_fixations.csv`, `fixation_share.csv` | `tools/freeview_fixations.py` | Fixations COCO-FreeView (Chen et al., 2022) ramenées sur nos photos recadrées, et part des fixations sur chaque objet |

Lancer dans cet ordre (`dino_feat_dist.py` avant `vit_attention.py`) :

```bash
build/venv/Scripts/python tools/model_saliency.py
build/venv/Scripts/python tools/dino_feat_dist.py
build/venv/Scripts/python tools/vit_attention.py --data data
build/venv/Scripts/python tools/caption_importance.py --data data
build/venv/Scripts/python tools/control_measures.py
build/venv/Scripts/python tools/freeview_fixations.py
```

Fichiers externes nécessaires, à placer dans `build/` :
- `coco/annotations/` : `captions_train2017.json`, `captions_val2017.json`, `instances_train2017.json` et `instances_val2017.json` (dans `annotations_trainval2017.zip` de [COCO](https://cocodataset.org/#download)) ;
- `eyetracking/COCOFreeView_fixations_trainval.json` (≈ 50 Mo) : http://vision.cs.stonybrook.edu/~cvlab_download/COCOFreeView_fixations_trainval.json ;
- `scenes.json` : le recadrage de chaque photo, écrit par `tools/select_scenes.py` (niveau 3).

`freeview_fixations.py` replace les fixations sur nos photos (l'écran de COCO-FreeView était de 1680×1050, image centrée sans déformation, puis notre recadrage 4:3 en 1024×768), retire la première fixation de chaque observateur (sur le point de fixation central) et calcule, pour chaque objet, la part des fixations qui tombent sur son masque élargi de 15 px.

### Niveau 3 — Refabriquer les stimuli à partir de COCO

Voir la [section 8](#8-stimuli). Ce n'est utile que pour changer les photos ou les changements.

---

## 6. Déroulement de l'expérience

- **2 photos d'entraînement**, annoncées, avec retour (changements trouvés encadrés en vert, manqués en rouge), puis **25 photos** sans retour, dans un ordre aléatoire (environ 6 minutes).
- **Les 25 photos sont tirées au hasard pour chaque participant** parmi 44, avec une probabilité qui augmente avec le nombre de changements possibles de la photo (poids = changements − 2). Les 2 photos d'entraînement sont les mêmes pour tout le monde.
- **Pour chaque photo, 3 changements sont tirés au hasard** parmi ceux qu'elle offre (3 à 8). Les **gros changements** (objet principal, ou objet couvrant plus de 2,5 % de l'image) sont trouvés presque immédiatement : ils sont tirés avec 4 fois moins de poids que les autres.
- La version originale ou modifiée vient en premier au hasard (pour un objet effacé : il disparaît ou il apparaît).
- Tous les tirages dépendent du numéro de participant : le même numéro redonne la même session.

**Un essai**

| Phase | Durée |
|-------|-------|
| Croix de fixation | 800 ms |
| Image A | 240 ms |
| Écran gris | 80 ms |
| Image A′ | 240 ms |
| Écran gris | 80 ms |
| … répété jusqu'à ce que les 3 changements soient trouvés, ou 15 s | |
| Pause entre essais | 700 ms |

Les durées sont arrondies au nombre entier d'images de l'écran ; l'affichage est synchronisé sur le rafraîchissement de l'écran (VSYNC). Le temps de détection est mesuré entre l'affichage de la première image et le clic. Un clic à moins de 25 px d'un changement pas encore trouvé le trouve ; les autres clics sont enregistrés comme « clics à côté ».

---

## 7. Format des données

Une ligne **par objet changé** (3 par essai) dans chaque `.csv` :

| Colonne | Contenu |
|---------|---------|
| `phase`, `trial` | `practice` ou `main` ; numéro de l'essai |
| `scene`, `changes` | Photo (`s` + identifiant COCO) ; les 3 variantes montrées, séparées par `\|` |
| `order` | `original_first` ou `changed_first` |
| `variant`, `object` | Variante de cette ligne et catégorie COCO de l'objet |
| `main_object` | `true` si c'est l'objet principal de la photo |
| `change` | `colour` (couleur) ou `disappear` (disparition) |
| `found`, `rank` | Trouvé ou non ; 1, 2 ou 3 = trouvé en 1er, 2e, 3e (0 = pas trouvé) |
| `rt_ms` | Temps entre la première image et le clic qui l'a trouvé (la durée maximale s'il n'est pas trouvé) |
| `click_x`, `click_y`, `dist_px` | Position du clic en pixels de l'image (origine en haut à gauche) et distance à l'objet (−1 si pas trouvé) |
| `mask_cx`, `mask_cy`, `mask_area` | Centre et surface de l'objet en pixels |
| `n_found` | Nombre de changements trouvés dans l'essai (0 à 3) |
| `false_clicks` | Clics à côté, au format `x:y:ms`, séparés par `\|` |
| `trial_ms`, `cycles` | Durée de l'essai ; nombre de cycles A – gris – A′ – gris |

---

## 8. Stimuli

`stimuli/` contient, pour chaque photo, `original.jpg` (1024×768) et, pour chaque changement possible `vK` :
- `vK_patch.jpg` : le rectangle de l'image où la variante diffère de l'original (position `patch_x`, `patch_y` dans `manifest.csv`) ;
- `vK_mask.png` : le masque de l'objet (sert à évaluer les clics) ;
- `vK_region.png` : la zone recollée sur l'original (le masque élargi de 25 px).

`stimuli/manifest.csv` décrit les 198 changements (101 disparitions, 97 changements de couleur, dont 21 sur l'objet principal) et `stimuli/ATTRIBUTION.csv` la source et la licence de chaque photo (Creative Commons, surtout non commerciales : utilisables pour la recherche et l'enseignement).

**Refabriquer les stimuli.** Ils sont construits à partir de COCO 2017 (Lin et al., 2014) par les scripts de `tools/` ; les effacements utilisent l'inpainting LaMa (Suvorov et al., 2022). Il faut, en plus du niveau 2 : `annotations_trainval2017.zip` et `val2017.zip` de COCO dans `build/coco/`, les poids `big-lama.pt` ([simple-lama-inpainting](https://github.com/enesmsahin/simple-lama-inpainting/releases)) dans `build/models/`, et le fichier d'oculométrie COCO-FreeView dans `build/eyetracking/`.

```bash
build/venv/Scripts/python tools/select_scenes.py --freeview    # choix des photos
build/venv/Scripts/python tools/make_variants.py               # recadrage et fabrication des variantes
build/venv/Scripts/python tools/contact_sheets.py              # planches avant / après pour vérifier
build/venv/Scripts/python tools/export_stimuli.py --freeview   # retire les variantes de tools/rejected.txt, copie dans stimuli/
build/venv/Scripts/python tools/make_patches.py                # remplace chaque variante par son rectangle
```

---

## 9. Références

- Abnar, S., & Zuidema, W. (2020). Quantifying attention flow in transformers. *Proceedings of ACL 2020*, 4190–4197.
- Caron, M., Touvron, H., Misra, I., Jégou, H., Mairal, J., Bojanowski, P., & Joulin, A. (2021). Emerging properties in self-supervised vision transformers. *Proceedings of ICCV 2021*, 9650–9660.
- Chen, X., Fang, H., Lin, T.-Y., Vedantam, R., Gupta, S., Dollár, P., & Zitnick, C. L. (2015). Microsoft COCO Captions: Data collection and evaluation server. *arXiv:1504.00325*.
- Chen, Y., Yang, Z., Chakraborty, S., Mondal, S., Ahn, S., Samaras, D., Hoai, M., & Zelinsky, G. (2022). Characterizing target-absent human attention. *CVPR Workshops 2022*, 5031–5040. (Jeu de données COCO-FreeView.)
- de Leeuw, J. R. (2024). DataPipe: Born-open data collection for online experiments. *Behavior Research Methods*, 56, 2499–2506.
- Dosovitskiy, A., et al. (2021). An image is worth 16×16 words: Transformers for image recognition at scale. *ICLR 2021*.
- He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. *Proceedings of CVPR 2016*, 770–778.
- Hou, X., & Zhang, L. (2007). Saliency detection: A spectral residual approach. *Proceedings of CVPR 2007*.
- Kiat, J. E., & Luck, S. J. (2026). A population vector model of visual working memory for real-world scenes. *Journal of Experimental Psychology: General*, 155(5), 1257–1281. https://doi.org/10.1037/xge0001921
- Lin, T.-Y., et al. (2014). Microsoft COCO: Common objects in context. *Proceedings of ECCV 2014*, 740–755.
- Ma, L.-Q., Xu, K., Wong, T.-T., Jiang, B.-Y., & Hu, S.-M. (2013). Change blindness images. *IEEE Transactions on Visualization and Computer Graphics*, 19(11), 1808–1819. https://doi.org/10.1109/TVCG.2013.99
- Pallier, C. (2026). *goxpyriment: a Go framework for behavioral and psychological experiments*. https://github.com/chrplr/goxpyriment
- Rensink, R. A., O'Regan, J. K., & Clark, J. J. (1997). To see or not to see: The need for attention to perceive changes in scenes. *Psychological Science*, 8(5), 368–373.
- Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. *Proceedings of ICCV 2017*, 618–626.
- Suvorov, R., et al. (2022). Resolution-robust large mask inpainting with Fourier convolutions (LaMa). *WACV 2022*, 2149–2159.
- Zhang, R., Isola, P., Efros, A. A., Shechtman, E., & Wang, O. (2018). The unreasonable effectiveness of deep features as a perceptual metric. *Proceedings of CVPR 2018*, 586–595.

Les références complètes des méthodes d'analyse sont à la fin de `analyse.ipynb`.
