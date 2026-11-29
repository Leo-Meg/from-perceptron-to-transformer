# Les plongements lexicaux. Du symbole au vecteur

> Étape 3 sur 6 du dépôt.

> **Où j'en suis.** J'ai un réseau qui s'entraîne (étape 2), mais ses entrées sont
> encore des sacs de mots creux où « chat » et « chien » sont aussi éloignés que
> « chat » et « démocratie ». Ici je remplace cet encodage par des vecteurs
> denses **appris**, et je vérifie objectivement qu'ils capturent bien du sens.

---

## Nouveautés par rapport à l'étape 2

| Fichier | Ce que j'ajoute |
|---|---|
| `src/plongements.py` | Couche `Plongement` (avec `padding_idx`), agrégateurs `Aplatir` / `MoyenneContexte`, modèle `Word2VecCBOW` complet et entraînable, générateur de corpus synthétique thématique, évaluation intrinsèque des plongements, plus proches voisins et analogies. |
| `tests/test_plongements.py` | 13 tests, dont la vérification du gradient **à travers** la couche de plongement. |

## Origine universitaire, et une dette rendue

- TP *pytorch embedding layer* (Marie Candito, M1).
- TP *Learning a word2vec CBOW* (Marie Candito, M1). C'était le dernier TP du
  semestre, **facultatif au rendu**, et je l'avais laissé inachevé, la boucle
  d'entraînement était restée à l'état de `# TODO !`. Je la termine ici. C'est
  une des raisons pour lesquelles j'ai voulu reprendre ces travaux, finir ce
  que je n'avais pas fini, avec deux ans de recul en plus.

## Lancer le code

```bash
python -m src.plongements
```

```bash
python -m tests.test_plongements
```

---

## Le point technique qui m'a demandé le plus de réflexion

La **passe arrière d'une couche de plongement**. Elle déroute parce que la passe
avant n'est pas un calcul mais une indexation. `E[indices]`.

Le gradient consiste donc à *disperser* le gradient reçu vers les lignes
concernées de la matrice, et surtout à **additionner** quand un même mot
apparaît plusieurs fois dans le lot. D'où.

```python
np.add.at(self.grads["E"], indices.ravel(), grad_sortie.reshape(-1, dim))
```

`self.grads["E"][indices] += g` donnerait un résultat **faux** en cas de
répétition. NumPy n'accumule pas sur les indices dupliqués avec l'affectation
indexée. C'est un piège classique, que je vérifie explicitement dans
`test_gradient_plongement_accumule_sur_indices_repetes`.

---

## Les deux matrices de plongements

Le TP posait la question, « récupérez les deux matrices de plongements », et
je n'avais pas compris à l'époque pourquoi il y en avait deux. Elles sont bien
là, et elles n'encodent pas la même chose.

- `plongements_contexte`, la table `Plongement`, les mots **en tant que
  contexte**,
- `plongements_cible`, les colonnes de la couche de sortie, les mots **en tant
  que cible**.

word2vec ne publie que la première, par convention. Mais cette dualité
ressurgit bien plus tard, le *weight tying* des modèles de langue modernes
consiste précisément à **forcer** ces deux matrices à être identiques, ce qui
économise des millions de paramètres et améliore la perplexité.

---

## Évaluer honnêtement, plutôt que commenter à vue

Sur le corpus jouet du TP (18 phrases), les plus proches voisins appris sont
du bruit, et je le dis dans la sortie du programme plutôt que de sélectionner
l'exemple qui arrange.

Pour pouvoir conclure quelque chose, je génère donc un corpus dont **je connais
la structure attendue**. 4 000 phrases produites depuis 8 patrons, avec sept
classes de mots strictement interchangeables (ANIMAL, ALIMENT, PERSONNE, LIEU,
VERBE_MANGER, VERBE_DEPLACER, ADJECTIF). L'idée m'est venue du TP de *topic
modelling* de Timothée Bernard (M1), qui construisait un « controlled dataset »
artificiel pour tester LSA et LDA dans un cas idéal avant de les lâcher sur les
sous-titres de *Game of Thrones*.

Je mesure alors la similarité cosinus moyenne **intra-classe** contre
**inter-classes**.

| | avant entraînement | après entraînement |
|---|---:|---:|
| similarité intra-classe | +0,015 | **+0,558** |
| similarité inter-classes | +0,009 | −0,006 |
| **écart** | +0,006 | **+0,564** |

L'écart est multiplié par ~96. Et les voisins deviennent lisibles.

```
chat    -> cheval (+0.62), renard (+0.53), lapin (+0.50), chien (+0.44)
pomme   -> pain   (+0.71), fromage (+0.62), poisson (+0.60), carotte (+0.53)
jardin  -> cuisine (+0.91), bureau (+0.91), grenier (+0.89), salon (+0.88)
mange   -> donne  (+0.67), grignote (+0.60), dévore (+0.46), avale (+0.44)
```

**Un détail que je trouve instructif.** La classe PERSONNE se regroupe moins
bien que les autres. C'est logique, dans mes patrons, les noms de personnes
apparaissent dans des positions plus variées (sujet de plusieurs verbes
différents), donc leur distribution contextuelle est moins spécifique. Le modèle
n'a pas « moins bien appris », il a appris que ces mots sont effectivement moins
contraints. C'est l'hypothèse distributionnelle qui fonctionne, dans les deux
sens.

Le verbe `donne` apparaît comme voisin de `mange` alors qu'il n'appartient pas à
la classe VERBE_MANGER, là encore c'est cohérent, il occupe la même position
syntaxique dans le patron « PERSONNE donne le ALIMENT au ANIMAL ».

---

## Ce que je retiens

1. **Les plongements ne sont jamais l'objectif.** Ils sont un effet de bord
   d'une tâche de prédiction. Personne n'a annoté de similarité sémantique,
   elle émerge de la co-occurrence. C'est l'hypothèse distributionnelle de
   Harris (1954), « you shall know a word by the company it keeps » (Firth,
   1957), devenue algorithme.
2. **C'est exactement le principe de BERT et GPT.** BERT prédit un mot masqué à
   partir de son contexte, c'est un CBOW avec un encodeur beaucoup plus
   puissant. GPT prédit le mot suivant. La différence n'est pas dans l'objectif,
   elle est dans l'architecture qui calcule la représentation du contexte.
3. **Concaténation ou moyenne, ce n'est pas neutre.** La moyenne (CBOW original)
   perd la position dans la fenêtre, la concaténation la conserve. C'est déjà,
   en germe, la question de l'encodage positionnel.

---

## Ce qui reste ouvert

Mon CBOW voit un contexte de taille fixe, quatre mots. Il ne peut pas traiter une
phrase entière, ni tenir compte d'une dépendance à quinze mots de distance.

C'est le problème des séquences de longueur variable, et je n'ai rien pour le
traiter.
