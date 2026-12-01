# Cavité entraînée 2D — Navier-Stokes incompressible

Simulation numérique de l'écoulement dans une cavité carrée dont le couvercle se déplace
(*lid-driven cavity*), par différences finies, avec un schéma à **pas fractionné**.
Le code est écrit sans classe : des fonctions, des tableaux NumPy et un dictionnaire de
paramètres lu dans un fichier `.yml`. Les noyaux de calcul sont compilés avec Numba.

Les résultats sont validés contre les profils de référence de Ghia, Ghia & Shin (1982)
pour Re = 100, 400, 1000, 3200, 5000, 7500 et 10000.

## Méthode

Équations résolues (fluide incompressible, masse volumique ρ constante) :

```
∂u/∂t + (u·∇)u = −(1/ρ)∇p + ν ∇²u        ∇·u = 0
```

À chaque pas de temps, trois étapes enchaînées (splitting de Lie, ordre 1 en temps) :

```
(u, v) ──advection_step──► (u*, v*)        1. transport
       ──diffusion_step──► (u**, v**)      2. diffusion visqueuse
       ──pressure_step───► (u, v, p)       3. projection : Poisson sur p, puis correction
```

| Élément | Choix disponibles |
|---|---|
| Grille | collocalisée : u, v, p aux mêmes nœuds, nœuds de paroi inclus |
| Maillage | uniforme (défaut) ou raffiné aux parois (étirement en tanh) |
| Advection (espace) | `upwind1`, `centered2` (versions pas constant et pas variable) |
| Schéma en temps | `euler`, `rk2_heun`, `rk4` |
| Diffusion | `adi` (Peaceman-Rachford, inconditionnellement stable) ou `explicit` |
| Poisson | `jacobi`, `sor` (Gauss-Seidel = SOR avec ω = 1) |
| Conditions limites | adhérence sur 3 parois, couvercle u = U(t), ∂p/∂n = 0 par recopie |

## Prérequis et installation

Python 3.10 ou plus. NumPy ≥ 2.0 est nécessaire (le code utilise `np.trapezoid`).

```bash
python -m venv venv
source venv/bin/activate          # Windows : venv\Scripts\activate
pip install -r requirements.txt
```

## Utilisation

**Toutes les commandes se lancent depuis le dossier `src/`** : les données de Ghia sont
cherchées dans `data/` par rapport au dossier courant (lancé ailleurs, la comparaison avec
Ghia est silencieusement ignorée).

### Un cas

```bash
cd src
python main.py cases/cavity_Re100.yml
```

Les sorties sont écrites dans le dossier `out_dir` du fichier de cas :

| Fichier | Contenu |
|---|---|
| `fields.npz` | champs finaux `u`, `v`, `p` et instant `t`, nombre de pas `n` (relisibles avec `fonctions_diverses.load_fields`) |
| `velocity.png` | norme de la vitesse et vecteurs |
| `streamlines.png` | lignes de courant |
| `pressure.png` | carte de pression |
| `history.png` | résidu stationnaire, max\|div u\|, énergie cinétique, puissance du couvercle |
| `ghia.png` | profils médians comparés à Ghia et al. (1982) |
| `transient.gif`, `transient_streamlines.gif` | évolution temporelle |
| `maillage.png` | maillage (écrit seulement si `raffiner_le_maillage: true`) |

### Campagne de cas (Re × maillage × pas de temps)

```bash
cd src
python campagne.py --dry-run                 # liste les cas sans rien lancer
python campagne.py                           # preset "smoke" (rapide)
python campagne.py --preset standard
python campagne.py --re 100 400 --nx 33 65 --levels ref div2 --t-end 20
python campagne.py --set advection_scheme=centered2 --out-dir results/campagne_c2
python campagne.py --summary-only            # refait seulement le résumé
```

Presets : `smoke`, `standard`, `full`, `stress`. La campagne écrit un fichier `.yml` par cas
dans `cases/campagne/`, puis `summary.csv`, `summary.txt` et un graphique de profils par
Reynolds dans `--out-dir` (`results/campagne` par défaut). Un cas qui plante ou diverge
n'arrête pas la campagne ; `--skip-existing` permet de la reprendre.

## Fichier de paramètres

Structure plate ; toutes les clés ci-dessous sont obligatoires (voir
`src/cases/cavity_Re100.yml`). `parametres.py` valide les clés, les types et les valeurs.
Écrire les flottants avec un point (`1.0e-2`, pas `1e-2`) et les booléens en minuscules
sans guillemets.

| Clé | Sens | Valeurs |
|---|---|---|
| `Lx`, `Ly` | dimensions de la cavité (m) | > 0 |
| `nx`, `ny` | nombre de nœuds par direction (parois comprises) | entiers ≥ 4 ; impair conseillé (la ligne médiane tombe sur des nœuds) |
| `raffiner_le_maillage` | maillage raffiné aux parois | `true` / `false` |
| `stretch_x`, `stretch_y` | intensité du raffinement (lus seulement si `true`) | typiquement 1 à 3 |
| `rho`, `U0` | masse volumique, vitesse finale du couvercle | > 0 |
| `Re` | Reynolds = U0·Lx/ν ; la viscosité est `nu = U0·Lx/Re` | > 0 |
| `ramp_time` | durée de montée du couvercle (s) ; 0 = démarrage brutal | ≥ 0 |
| `t_end` | instant final (s) | > 0 |
| `cfl`, `fourier` | coefficients de sécurité du pas de temps | `fourier` ≤ 0,25 en explicite |
| `dt_max` | pas de temps maximal (s) | > 0 |
| `time_scheme` | schéma en temps | `euler`, `rk2_heun`, `rk4` |
| `advection_scheme` | schéma d'espace pour l'advection | `upwind1`, `centered2` |
| `diffusion_method` | méthode de diffusion | `adi`, `explicit` |
| `poisson_solver` | solveur de la pression | `jacobi`, `sor` |
| `tol`, `maxiter` | tolérance relative et itérations max de Poisson | > 0 |
| `omega` | sur-relaxation de SOR | ]0, 2[ ; `optimal_omega` (dans `poisson.py`) donne un point de départ |
| `steady_tol` | arrêt si max\|u_new − u\|/dt passe sous ce seuil | ≥ 0 ; 0 = désactivé |
| `every_n_steps` | fréquence d'affichage et d'enregistrement de l'historique | entier > 0 |
| `snapshot_every_n_steps` | fréquence des instantanés pour les animations | entier |
| `out_dir` | dossier de sortie | chemin |

Le pas de temps est calculé à chaque itération par `fonctions_diverses.compute_dt` :
`dt = min(dt_max, cfl·dx_min/|u|max, fourier·dx_min²/ν)`, ce dernier terme n'étant
appliqué qu'en diffusion explicite (l'ADI n'a pas de contrainte de Fourier).

## Structure du dépôt

```
.
├── README.md
├── requirements.txt
└── src/
    ├── main.py                    orchestration : boucle en temps, sorties
    ├── parametres.py              lecture et validation du .yml
    ├── advection.py               étape 1 : transport
    ├── diffusion.py               étape 2 : diffusion (explicite ou ADI)
    ├── ADI.py                     diffusion par ADI, maillage uniforme et raffiné
    ├── pression.py                étape 3 : projection (Poisson + correction)
    ├── poisson.py                 solveurs Jacobi et SOR (uniforme et pas variable)
    ├── schemas_espace.py          dérivées, laplacien, divergence, termes convectifs
    ├── schemas_temps_explicite.py euler, rk2_heun, rk4
    ├── conditions_limite.py       vitesse du couvercle, CL de vitesse et de pression
    ├── fonctions_diverses.py      maillage, pas de temps, diagnostics, tracés, Ghia
    ├── campagne.py                campagne de cas et résumé comparatif
    ├── cases/                     fichiers de cas .yml
    └── data/                      points de référence de Ghia et al. (1982)
```

Sens des imports (pas de dépendance circulaire) :

```
main ─► advection ──┐
   │                ├─► schemas_espace
   ├─► diffusion ───┤   schemas_temps_explicite
   │      └─► ADI   │   conditions_limite
   └─► pression ────┴─► poisson ─► conditions_limite
```

## Conventions

- Tous les champs ont la forme `(nx, ny)` et `[i, j]` correspond au point `(x[i], y[j])`.
- La géométrie circule sous forme de tableaux `x` (forme `(nx,)`) et `y` (forme `(ny,)`).
- Les fonctions « étape » ne modifient pas leurs arguments. Seules `apply_bc_velocity` et
  `apply_bc_pressure` modifient leur argument en place.
- Ordre des arguments : `fonction(champs..., t, dt, x, y, par)`.
- Les dérivées renvoient 0 sur les parois ; seuls les nœuds intérieurs sont avancés, et la
  condition limite est réappliquée à l'instant `t + dt` à la fin de chaque étape.
- Noms de variables en anglais, docstrings en français.

## Limites connues


4. **Grille collocalisée** : la divergence centrée n'est pas annulée exactement par la
   projection (stencil de Poisson à pas `dx`, gradient et divergence à pas `2dx`). Une
   divergence résiduelle subsiste, surtout près des coins du couvercle ; `history.png` la
   suit (`max|div u|`).
5. **`gauss_seidel`** est implémenté dans `poisson.py` mais n'est pas dans la liste des
   solveurs acceptés par `parametres.py` ; pour l'obtenir, utiliser `sor` avec `omega: 1.0`.
6. **`campagne.py`** : les colonnes `pas`, `dt_moy` et temps de calcul du résumé restent
   vides (elles lisent un `resultats.json` que `main.py` n'écrit pas), et les profils
   médians supposent un maillage uniforme, donc ils sont décalés avec
   `raffiner_le_maillage: true` (valeur de `BASE` dans le script).
7. Les cas fortement raffinés sur peu de nœuds peuvent diverger : garder le rapport entre
   cellules voisines inférieur à environ 1,2 (par exemple `stretch` = 1 pour 17 nœuds,
   jusqu'à 2 pour 65 nœuds et plus).

## Référence

U. Ghia, K. N. Ghia, C. T. Shin, « High-Re solutions for incompressible flow using the
Navier-Stokes equations and a multigrid method », *Journal of Computational Physics*,
48 (3), 387-411, 1982.

## Auteurs et licence

À compléter : noms du groupe, encadrant, année, licence.
