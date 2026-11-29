# Du perceptron au Transformer, en NumPy

Reconstruire les briques d'un modèle de langue à la main, sans PyTorch et sans différentiation automatique.

**Léo Mégret**  
Master Linguistique Informatique, Université Paris Cité

> **État du dépôt** — étape 4 sur 6.

---

## Pourquoi ce dépôt

Pendant deux ans de master en linguistique informatique, j'ai écrit beaucoup de
`nn.LSTM(...)`, de `nn.MultiheadAttention(...)` et de `Trainer(...)`. Les TP
fonctionnaient et les notes suivaient. À la fin je n'aurais pas su expliquer
pourquoi on divise par `√d_k` dans l'attention, ni où exactement le gradient d'un
RNN disparaît.

Je reprends donc depuis le début, en écrivant chaque passe arrière à la main et
en la vérifiant par différences finies.

L'ordre que je suis est historique. À chaque étape je mesure une limite, et je
m'arrête dessus.

---

## Les étapes

| | Étape | Modules | Tests | Note détaillée (français) |
|---|---|---|---:|---|
| **1** | Algèbre, perceptron, et pourquoi il faut des couches | `src/algebre.py`, `src/perceptron.py`, `src/operateurs_logiques.py` | 13 | [`algebre-et-perceptron`](notes/algebre-et-perceptron.md) |
| **2** | La rétropropagation, écrite à la main | `src/reseau.py`, `src/donnees.py` | 11 | [`retropropagation`](notes/retropropagation.md) |
| **3** | Les plongements lexicaux, du symbole au vecteur | `src/plongements.py` | 13 | [`plongements`](notes/plongements.md) |
| **4** | Les séquences, RNN, LSTM et l'encodeur-décodeur | `src/recurrent.py`, `src/seq2seq.py` | 11 | [`sequences-rnn-lstm`](notes/sequences-rnn-lstm.md) |

**48** tests au total.

---

## Ce que chaque étape a trouvé

**1. Algèbre, perceptron, et pourquoi il faut des couches**  
Le sac de mots donne exactement le même vecteur à *le chien mord l'homme* et à *l'homme mord le chien*. Toutes les architectures qui suivent n'existent que pour réintroduire cette information perdue.

**2. La rétropropagation, écrite à la main**  
Sur le problème des spirales, un modèle linéaire reste au niveau du hasard ; deux couches séparent les classes. Chaque gradient est vérifié par différences finies.

**3. Les plongements lexicaux, du symbole au vecteur**  
Les plongements ne sont jamais l'objectif. Ils sont un effet de bord d'une tâche de prédiction, et personne n'a annoté de similarité : elle émerge de la co-occurrence. C'est déjà BERT et GPT, avec un encodeur plus faible.

**4. Les séquences, RNN, LSTM et l'encodeur-décodeur**  
Le gradient qui disparaît est localisé précisément : sur 40 pas, seuls les derniers reçoivent quelque chose. Toute la séquence doit passer par un unique vecteur de taille fixe.

---

## Lancer le code

```bash
python -m src.recurrent
python -m src.seq2seq

python -m tests.test_fondations
python -m tests.test_reseau
python -m tests.test_plongements
python -m tests.test_recurrent
```

---

## Comment je travaille

**Rien à télécharger.** Le corpus est écrit dans le code. Tous mes
notebooks de master commençaient par un `wget` vers un serveur universitaire ou
un montage de Google Drive ; deux ans plus tard, la moitié ne s'exécutent plus.

**Rien n'est affirmé sans mesure.** Chaque chiffre de ce fichier correspond à
une commande qu'on peut relancer.

**Les erreurs de mes rendus sont citées, pas effacées.** Quand un résultat que
j'avais rendu était faux ou incomplet, je le dis et je donne le bon.

**Les résultats négatifs restent.** Quand une expérience montre l'inverse de ce
que j'attendais, j'écris ce que j'ai trouvé.

**Le code est commenté en français**, parce que c'est la langue dans laquelle je
l'ai pensé. La documentation existe en anglais et en français.

---

*English : [README.md](README.md)*
