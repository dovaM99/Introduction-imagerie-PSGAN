# PSGAN — Plan d’action & Roadmap

## Objectif

Comprendre **à 100%** le papier PSGAN, **réimplémenter** le modèle, **entraîner** et **documenter** des expériences reproductibles **avant le 7 janvier** (≈ 8 semaines • ~50 h au total).

---

## TL;DR (résumé ultra-compact)

* **Idée-clé** : un **GAN full-convolutionnel** entraîné sur des **patches** ; le discriminateur sort un **champ** (L×M) et la **perte est moyennée spatialement** → apprend des **statistiques locales** et génère à **taille arbitraire**.
* **Bruit structuré** (Z=[Z_l,Z_g,Z_p]) :

  * (Z_l) (local, i.i.d.) = diversité locale.
  * (Z_g) (global, répété) = **sélection de texture / non-ergodicité** + **morphings**.
  * (Z_p) (périodique) = **ondes planes** par canal avec vecteurs d’onde (K) appris (ou prédits par un MLP depuis (z_g)).
* **Recette pratique** : 5 couches conv, noyaux 5×5, upsample ×32, RF ≈ 125 px, Adam 2e-4, patches 160×160, **BN dans G mais pas dans D** (surtout “single-image”).
* **Expés phares** : périodiques (autocorrélation en grille), **grande image unique** (quilt 4×4), **multi-images** (DTD/Façades) avec **interpolations en (Z_g)**, **désenchevêtrement** (Z_g)↔style / (Z_p)↔périodicité.

---

## Roadmap (jalons & échéances)

* **M1 – Boot & cadrage** *(due: 16 nov)*
* **M2 – Baseline SGAN/DCGAN** *(due: 23 nov)*
* **M3 – PSGAN (Zl + Zg)** *(due: 30 nov)*
* **M4 – Périodicité (Zp)** *(due: 7 déc)*
* **M5 – Grande image (quilt)** *(due: 14 déc)*
* **M6 – Multi-images + morphings** *(due: 21 déc)*
* **M7 – Ablations & désenchevêtrement** *(due: 28 déc)*
* **M8 – Polissage & repro** *(due: 4 jan)*
* **M9 – Rapport & démo** *(due: 7 jan)*

---

## To-Do par jalon

### M1 — Boot & cadrage

* [ ] Lire/annoter Intro + Methods : structure (Z=[Z_l,Z_g,Z_p]), **perte spatiale**, périodicité.
* [ ] Schéma des tenseurs (Fig. 2 maison) + pseudo-code du training (D → carte (L×M), moyenne spatiale).
* [ ] Checklist PyTorch : Conv/ConvT, init N(0,0.02), Adam 2e-4, **BN retirée dans D** pour single-image.

### M2 — Baseline SGAN/DCGAN

* [ ] Implémenter **G** (full-conv upsample ×32) & **D** (stride 2) – 5× 5×5, RF ≈ 125 px, patch 160×160.
* [ ] **Spatial-GAN loss** : moyenne sur (L×M) + “GAN-trick” côté G.
* [ ] Valider sur **une texture simple** (dataset = 1 image + crops).

### M3 — PSGAN (Zl + Zg)

* [ ] Générer (Z_l\sim U(-1,1)^{L×M×d_l}) (i.i.d.).
* [ ] Générer (Z_g) : un vecteur répété sur (L×M) (ou champ lisse pour morphing).
* [ ] API d’**interpolation** en (z_g) + **quilt** (tuiles (Z_g) constantes).

### M4 — Périodicité (Zp)

* [ ] Implémenter (Z_p(\lambda,\mu,i)=\sin(k_i^\top[\lambda,\mu]+\phi_i)), (\phi_i\sim \mathcal U[0,2\pi)).
* [ ] **Mono-texture** : (d_g=0), apprendre directement (K).
* [ ] **Multi-textures** : **MLP** (K=\xi(z_g)) (1 hidden layer suffit pour démarrer).
* [ ] Vérifier l’**autocorrélation 2D** (pics en grille).

### M5 — Grande image (quilt)

* [ ] Entraîner sur **une grande photo** (crops 160×160).
* [ ] Générer un **quilt 4×4** (textures distinctes : briques/herbes/feuillages).

### M6 — Multi-images + morphings

* [ ] Datasets : **DTD**, **Façades** (option : **Sydney**).
* [ ] Interpolation **bi-linéaire** entre 4 (z_g) (image 1600×1600).

### M7 — Ablations & désenchevêtrement

* [ ] Sans (Z_p), sans (Z_g), varier (d_p) (2 ↔ 4) : mesurer aliasing/battements & convergence.
* [ ] Fixer (Z_p), varier (Z_g) (style change, périodicité fixe) puis l’inverse.

### M8 — Polissage & repro

* [ ] Inférence **taille arbitraire** (rollout/stitching sans couture, mémoire ∝ taille).
* [ ] Configs YAML + checkpoints + seeds fixés.
* [ ] README final + figures “avant/après”.

### M9 — Rapport & démo

* [ ] Note technique (5–7 pages) : méthode, datasets, ablations, limites (mode-drop, échelles).
* [ ] Galerie de résultats (quilt, périodiques, morphings).
* [ ] Script `reproduce.sh` (du clone au PNG final).

---

## Arborescence du repo (suggestion)

```
psgan/
 ├─ data/              # scripts de téléchargement/préparation
 ├─ psgan/
 │   ├─ modules.py     # G, D, MLP(K)
 │   ├─ noise.py       # build_Z (Zl, Zg, Zp), quilts, interpolations
 │   ├─ losses.py      # spatial GAN loss
 │   ├─ train.py       # boucle d'entraînement, logs, ckpt
 │   └─ infer.py       # génération taille arbitraire + stitching
 ├─ exps/
 │   ├─ single_periodic.yaml
 │   ├─ large_image.yaml
 │   └─ dtd_facades.yaml
 └─ notebooks/
     ├─ visualize_quilts.ipynb
     └─ autocorr.ipynb
```

---

## Checklist PyTorch (ciblée)

* Convs 5×5, **profondeur 5**, facteur spatial ×32 (ConvTranspose2d/upsample + Conv2d).
* **Receptive field** ≈ **125 px** (avec 5 couches 5×5).
* **Init** poids ~ N(0, 0.02), **Adam** lr=2e-4, betas (0.5, 0.999).
* **BatchNorm** : garder BN dans **G** ; **retirer dans D** (single-image).
* **Entrées** :

  * (Z_l) i.i.d. (L×M×d_l).
  * (Z_g) répété (L×M×d_g), interpolation & quilts.
  * (Z_p) sinusoïdal par canal, (\phi) aléatoires ; **K appris** ou **MLP(z_g)→K**.
* **Discriminateur “champ”** : sortie (L×M), **moyenne spatiale** avant la loss.
* **Data** : crops aléatoires 160×160, normalisation ([-1,1]).
* **Monitoring** : quilts, interpolations (Z_g), **autocorrélation 2D** (FFT) pour périodicité.

---

## Datasets & expériences

* **Périodiques (mono-texture)** : textes / honeycomb → vérifier **autocorrélation en grille**.
* **Grande image unique** : maison/jardin → **quilt 4×4** (textures distinctes).
* **Multi-images** : **DTD**, **Façades**, (option **Sydney**) → **manifold** & **interpolations 2D** en (Z_g).

---

## Validation (mini-grille à cocher)

* [ ] Baseline SGAN converge (texture plausible).
* [ ] Interpolation (Z_g) = morphing **doux**.
* [ ] **Périodicité** correcte (autocorrélation en grille).
* [ ] Quilt grande image : **textures distinctes**.
* [ ] Désenchevêtrement : fixer (Z_p) ⇢ périodicité fixe / style varie ; fixer (Z_g) ⇢ style fixe / périodicité varie.
* [ ] Génération **taille arbitraire** sans couture.
* [ ] Doc + scripts de repro.

---

## Pièges & bonnes pratiques

* (d_p>2) peut accélérer mais induire des **battements/aliasing** si fréquences proches → surveiller.
* **Taille de patch ≥ RF** (≈125 px) pour éviter artefacts ; trop grand = coût ↑.
* **Mode-dropping** : varier échelles d’images, équilibrer catégories, ajuster (d_g)/capacité MLP(K).
* **BN dans D** : à éviter en “single-image”.

---

## Backlog (nice-to-have)

* Discriminateur **WGAN-GP/hinge** pour stabilité.
* Canal “**symétries**” (rotations/réflexions) pour motifs type “wallpapers”.

---

## Commandes (exemple)

```bash
# Entraînement — mono-texture périodique
python -m psgan.train --config exps/single_periodic.yaml --data data/periodic

# Entraînement — grande image (crops)
python -m psgan.train --config exps/large_image.yaml --data data/house_garden

# Inférence (taille arbitraire)
python -m psgan.infer --ckpt runs/large_image/last.ckpt --H 1024 --W 1024 --out out/sample.png
```

---

## Licence

À définir (MIT recommandé pour la réutilisation facile).
