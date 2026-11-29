# Les séquences. RNN, LSTM et l'encodeur-décodeur

> Étape 4 sur 6 du dépôt.

> **Où j'en suis.** Mon CBOW (étape 3) voit un contexte de taille fixe. Ici je traite
> enfin des séquences de longueur quelconque, et je mesure pourquoi les réseaux
> récurrents finissent par échouer.

---

## Nouveautés par rapport à l'étape 3

| Fichier | Ce que j'ajoute |
|---|---|
| `src/recurrent.py` | `CelluleRNN` et `CelluleLSTM` complètes (passe avant + rétropropagation dans le temps), `LSTMBidirectionnel`, sigmoïde numériquement stable, et **l'expérience de mesure de la disparition du gradient**. |
| `src/seq2seq.py` | Encodeur-décodeur LSTM, teacher forcing, masquage du remplissage dans le coût, génération auto-régressive gloutonne ou par échantillonnage à température, évaluation au niveau de la séquence. |
| `tests/test_recurrent.py` | 11 tests, dont la vérification par différences finies de la BPTT à travers les quatre portes du LSTM. |

## Origine universitaire

- **TP n°2 « NER Tagger »** (Benoît Crabbé, M2), un étiqueteur d'entités
  nommées bi-LSTM sur CoNLL-2003. C'est de là que vient `LSTMBidirectionnel`.
- **TP n°3 « seq2seq »** (Timothée Bernard, M2), encodeur bi-LSTM + décodeur
  LSTM entraînés à prédire le paragraphe suivant de *Madame Bovary*. L'énoncé
  imposait d'écrire deux méthodes distinctes, `trainingLogits` et
  `predictionStrings`, je reproduis exactement cette asymétrie.

Dans les deux TP on écrivait `torch.nn.LSTM(...)` et c'était réglé. Ici, tout
est en NumPy.

## Lancer le code

```bash
python -m src.recurrent
```

```bash
python -m src.seq2seq
```

```bash
python -m tests.test_recurrent
```

L'entraînement du seq2seq prend environ 7 secondes sur un ordinateur portable.

---

## Résultat n°1, où le gradient disparaît, exactement

Protocole, je fais passer une séquence de longueur `T`, je place un gradient
unitaire **uniquement sur le dernier pas**, je rétropropage, et je mesure la
norme du gradient arrivé sur **le tout premier pas**. Cette norme mesure
l'influence effective du premier mot sur la prédiction finale.

| longueur | RNN | LSTM | LSTM / RNN |
|---:|---:|---:|---:|
| 10 | 1,3e+00 | 3,6e−01 | ×0,28 |
| 20 | 9,7e−02 | 8,3e−02 | ×0,86 |
| 40 | 2,0e−03 | 6,1e−03 | ×3,0 |
| 80 | 4,2e−07 | 1,5e−05 | ×35 |
| **160** | **7,4e−13** | **3,8e−09** | **×5 090** |

Ce qu'il faut lire.

- Le gradient du RNN s'effondre de **treize ordres de grandeur** à 160 pas. Le
  premier mot n'a plus aucune influence apprenable sur la prédiction finale.
- **Le LSTM n'est pas magique.** Son gradient décroît lui aussi. Mais quatre
  ordres de grandeur plus lentement, et c'est ce qui fait toute la différence
  en pratique.
- Sur les séquences courtes (≤ 20), le RNN propage même *mieux*, normal, il n'a
  pas de porte pour atténuer. L'avantage du LSTM n'apparaît qu'à distance.

### Pourquoi le LSTM y arrive

Toute la clé tient dans une seule ligne.

```
c_t = f ⊙ c_{t-1} + i ⊙ g
```

Le gradient de `c_t` par rapport à `c_{t-1}` vaut `f`, une multiplication
**terme à terme** par un nombre entre 0 et 1, et non une multiplication par une
matrice. Si le réseau apprend `f ≈ 1` sur une dimension, le gradient la traverse
sans atténuation. C'est le *constant error carousel* de l'article original
(Hochreiter & Schmidhuber, 1997).

C'est la même idée que les connexions résiduelles du Transformer, offrir au
gradient un chemin où il n'est pas multiplié.

Détail d'implémentation que je documente dans le code, j'initialise le biais de
la porte d'oubli à **+1** (Jozefowicz et al., 2015). `σ(1) ≈ 0,73`, donc le
réseau commence par se souvenir plutôt que par oublier.

---

## Résultat n°2, le seq2seq apprend vraiment

Tâche, inverser une séquence de symboles (`a b c d` → `d c b a`).

Je l'ai choisie parce qu'elle est **impossible à résoudre localement.** Pour
produire le premier symbole de sortie, il faut se souvenir du *dernier* symbole
d'entrée. Elle force donc le vecteur de contexte à porter réellement toute la
séquence.

| | valeur |
|---|---:|
| paramètres | 51 083 |
| perte | 1,81 → 0,02 |
| exactitude **au niveau de la séquence** (test) | **0,887** |

```
[ok] f e c e     -> e c e f     (attendu e c e f)
[ok] e c f h a   -> a h f c e   (attendu a h f c e)
[ok] g a d g     -> g d a g     (attendu g d a g)
```

Je mesure l'exactitude au niveau de la **séquence entière**, pas du symbole.
C'est bien plus sévère, et bien plus honnête, sur une tâche d'inversion,
90 % de symboles justes ne sert à rien si aucune séquence n'est complète.

---

## Les trois pièges que je documente

### 1. Le décalage d'une position entre entrée et cible du décodeur

À chaque pas, le décodeur lit le symbole *précédent* et prédit le *suivant*.
L'énoncé du TP nous prévenait, « If you have a problem of unmatching length,
consider a batch of size 1 and represent in details on paper what is in
`out_paragraphs` », et c'était bien là que tout le monde se trompait.

### 2. Le remplissage doit être masqué dans le coût

Sans masque, le modèle apprend surtout à prédire `<r>`, symbole le plus fréquent
du corpus. La perte devient magnifique et le modèle est inutile. Je le vérifie
dans `test_le_remplissage_est_bien_masque_dans_le_cout`.

### 3. Teacher forcing. Un choix, pas une évidence

À l'entraînement j'alimente le décodeur avec les **vrais** symboles précédents.
C'est stable et parallélisable. Mais à l'inférence, le modèle voit ses propres
erreurs, une situation qu'il n'a jamais rencontrée. C'est le *biais
d'exposition*, un problème toujours ouvert dans la littérature sur la génération.

---

## La limite, formulée précisément

Dans mon `Seq2Seq`, **tout** l'input transite par `(h_T, c_T)`, soit
`2 × 64 = 128` nombres. Que la séquence fasse 3 symboles ou 60, c'est la même
capacité.

C'est visible dans le code, à un endroit précis, la rétropropagation vers
l'encodeur.

```python
grad_sorties_encodeur = np.zeros((batch, longueur, d_cache))
grad_sorties_encodeur[:, -1] = self.decodeur.grad_etat_initial[0]
#                        ^^^^ seul le DERNIER pas reçoit du gradient
```

Tous les autres états de l'encodeur sont calculés, puis jetés.

C'est le goulot d'étranglement identifié par **Bahdanau, Cho & Bengio (2015)**,
et la raison exacte pour laquelle ils ont inventé l'attention, permettre au
décodeur de consulter *tous* les états de l'encodeur, pas seulement le dernier.

Il y a aussi une seconde limite, structurelle, même avec un LSTM parfait,
l'information doit **transiter** par tous les pas intermédiaires. L'attention,
elle, crée un raccourci direct entre deux positions, quelle que soit leur
distance.

---

## Une note sur bidirectionnel vs causal

`LSTMBidirectionnel` lit la séquence dans les deux sens et concatène. C'est
indispensable en étiquetage, pour décider si « Washington » est une personne ou
un lieu, il faut voir la suite, et **interdit** en génération, on ne peut pas
lire le futur quand on est en train de l'écrire.

C'est déjà, sous une autre forme, la distinction entre **BERT**, encodeur
bidirectionnel, et **GPT**, décodeur causal.

---

## Ce qui reste ouvert

Sur les séquences longues, toute l'information doit transiter par un vecteur de
taille fixe, et la qualité se dégrade à mesure que la séquence s'allonge. Je
mesure cette dégradation, je ne sais pas encore comment l'éviter.
