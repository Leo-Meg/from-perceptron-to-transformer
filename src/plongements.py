"""
Plongements lexicaux : la couche `Embedding` et word2vec CBOW, entraînés à la main.

D'où ça vient
-------------
* TP « pytorch embedding layer » et TP « Learning a word2vec CBOW »
  (Machine Learning for NLP 1, Marie Candito, M1).
* Le second était le dernier TP du semestre et n'était pas obligatoire à rendre ;
  je l'avais laissé inachevé (les `TODO` de la boucle d'entraînement n'étaient
  pas remplis). **Je le termine ici**, et c'est l'une des raisons pour lesquelles
  j'ai voulu reprendre ces travaux : finir ce que je n'avais pas fini.

Le problème que résolvent les plongements
------------------------------------------
Dans la version 2, un mot était une **dimension** du vecteur d'entrée. Deux
conséquences fâcheuses :

1. « chat » et « chien » sont aussi éloignés l'un de l'autre que « chat » et
   « démocratie » — toutes les paires de mots distincts sont orthogonales ;
2. la dimension explose avec le vocabulaire (30 000 mots = 30 000 dimensions).

Un plongement remplace cet encodage « un parmi N » par un vecteur dense de
petite dimension, **appris**. La géométrie de cet espace devient alors porteuse
de sens : les mots aux contextes semblables se retrouvent proches. C'est
l'hypothèse distributionnelle de Harris (1954), reformulée par Firth (1957) :
« You shall know a word by the company it keeps ».

Le point qui m'a demandé le plus de réflexion
----------------------------------------------
La passe arrière d'une couche `Embedding`. Elle est déroutante au premier abord
parce que la passe avant n'est pas un calcul mais une **indexation** :
`E[indices]`. Le gradient consiste donc à *disperser* (scatter) le gradient
reçu vers les lignes concernées de la matrice, en **additionnant** quand un même
mot apparaît plusieurs fois dans le lot. D'où l'usage obligatoire de
`np.add.at` : `E_grad[indices] += g` donnerait un résultat faux en cas de
répétition (NumPy n'accumule pas sur les indices dupliqués avec l'affectation
indexée classique).
"""

from __future__ import annotations

import numpy as np

from .algebre import matrice_similarite_cosinus
from .reseau import Adam, Couche, EntropieCroisee, Lineaire, ReLU, Sequentiel

# --------------------------------------------------------------------------- #
# 1. La couche de plongement
# --------------------------------------------------------------------------- #


class Plongement(Couche):
    """Table de plongements : ``E[indices]``. Équivalent de `torch.nn.Embedding`.

    Args:
        taille_vocabulaire: nombre de symboles distincts.
        dimension: taille des vecteurs appris.
        indice_remplissage: si renseigné, la ligne correspondante est forcée à
            zéro et ne reçoit jamais de gradient. C'est le `padding_idx` de
            PyTorch : indispensable dès qu'on travaille sur des séquences de
            longueurs différentes, sinon le modèle « apprend » quelque chose sur
            le remplissage, qui n'est qu'un artefact technique.
    """

    def __init__(self, taille_vocabulaire: int, dimension: int,
                 indice_remplissage: int | None = None,
                 rng: np.random.Generator | None = None):
        super().__init__()
        rng = rng or np.random.default_rng()
        # Initialisation petite et centrée : les plongements ne traversent pas
        # de non-linéarité avant la première couche, donc pas besoin du facteur
        # de He ; on veut surtout éviter de démarrer avec des normes énormes.
        self.params["E"] = rng.normal(0.0, 0.1, size=(taille_vocabulaire, dimension))
        self.grads["E"] = np.zeros_like(self.params["E"])
        self.indice_remplissage = indice_remplissage
        if indice_remplissage is not None:
            self.params["E"][indice_remplissage] = 0.0

    def avant(self, indices: np.ndarray) -> np.ndarray:
        """Args: ``indices`` de forme ``(batch, longueur)`` ou ``(batch,)``.

        Returns: forme ``(..., dimension)`` — un vecteur par indice.
        """
        indices = np.asarray(indices, dtype=int)
        self.cache["indices"] = indices
        return self.params["E"][indices]

    def arriere(self, grad_sortie: np.ndarray) -> np.ndarray:
        """Dispersion du gradient vers les lignes utilisées.

        `np.add.at` est la version « accumulante » de l'affectation indexée.
        Si le mot d'indice 7 apparaît trois fois dans le lot, sa ligne doit
        recevoir la **somme** des trois gradients — pas le dernier seulement.
        """
        indices = self.cache["indices"]
        np.add.at(self.grads["E"], indices.ravel(),
                  grad_sortie.reshape(-1, grad_sortie.shape[-1]))
        if self.indice_remplissage is not None:
            self.grads["E"][self.indice_remplissage] = 0.0
        # Les indices sont des entiers : il n'y a pas de gradient à leur égard.
        # La rétropropagation s'arrête ici — c'est toujours la première couche.
        return np.zeros(0)


class Aplatir(Couche):
    """Aplatit ``(batch, longueur, dimension)`` en ``(batch, longueur * dimension)``.

    C'est la stratégie de **concaténation** des vecteurs de contexte. Elle a une
    propriété importante : elle conserve l'information de **position** dans la
    fenêtre (le mot juste avant la cible n'occupe pas les mêmes colonnes que
    celui trois mots avant). La moyenne, elle, la perd.
    """

    def avant(self, x: np.ndarray) -> np.ndarray:
        self.cache["forme"] = x.shape
        return x.reshape(x.shape[0], -1)

    def arriere(self, grad_sortie: np.ndarray) -> np.ndarray:
        return grad_sortie.reshape(self.cache["forme"])


class MoyenneContexte(Couche):
    """Moyenne les vecteurs de contexte : ``(batch, longueur, dim) -> (batch, dim)``.

    C'est la formulation **originale** de CBOW (Mikolov et al., 2013) : le sac de
    mots de contexte. Elle perd la position — d'où le « CBOW », *Continuous Bag
    Of Words*. Je propose les deux variantes dans `Word2VecCBOW` pour pouvoir
    les comparer, et la différence est visible dans la démonstration.
    """

    def avant(self, x: np.ndarray) -> np.ndarray:
        self.cache["forme"] = x.shape
        return x.mean(axis=1)

    def arriere(self, grad_sortie: np.ndarray) -> np.ndarray:
        batch, longueur, dim = self.cache["forme"]
        # La dérivée d'une moyenne répartit le gradient uniformément.
        return np.repeat(grad_sortie[:, None, :], longueur, axis=1) / longueur


# --------------------------------------------------------------------------- #
# 2. Corpus et fabrication des exemples
# --------------------------------------------------------------------------- #

DEBUT = "*d*"  # symbole de début de phrase
FIN = "*f*"    # symbole de fin de phrase

# Le corpus jouet du TP de M1, que j'ai étendu. Il est minuscule mais construit
# exprès : trois « champs sémantiques » (légumes/fruits, voitures, personnes)
# avec des contextes partagés. Sur un corpus pareil on peut vérifier à l'œil nu
# que les plongements appris ont du sens — ce qui est impossible sur Wikipédia.
CORPUS_JOUET = [
    "les aubergines sont des légumes délicieux .",
    "anna a mangé des cerises délicieuses .",
    "hier , ils ont mangé des aubergines amères .",
    "les aubergines amères sont courantes .",
    "les cerises délicieuses sont rares .",
    "des cerises amères sont arrivées .",
    "hier , ils ont acheté des cerises .",
    "aujourd' hui , anna a acheté des aubergines .",
    "anna n' a jamais conduit de voitures rouges .",
    "hier , ils ont conduit des voitures rouges .",
    "les voitures rouges sont courantes .",
    "paul a conduit une voiture rouge .",
    "paul a mangé des légumes amers .",
    "les légumes rouges sont rares .",
    "anna a acheté une voiture rouge .",
    "ils ont acheté des légumes délicieux .",
    "paul n' a jamais mangé de cerises .",
    "les voitures amères n' existent pas .",
]


def corpus_synthetique_thematique(
    nb_phrases: int = 4000, graine: int = 0
) -> tuple[list[str], dict[str, list[str]]]:
    """Génère un corpus où la structure sémantique est **connue à l'avance**.

    Pourquoi je fabrique ce corpus
    -------------------------------
    Le corpus jouet du TP (18 phrases) est trop petit pour que des plongements
    intéressants émergent — et je préfère le dire que de faire semblant. Mais je
    ne peux pas non plus embarquer Wikipédia dans un dépôt Git.

    La solution : générer un corpus depuis des patrons, avec des classes de mots
    strictement interchangeables. Comme je *connais* la structure attendue, je
    peux **vérifier objectivement** que les plongements l'ont retrouvée — au lieu
    de commenter à vue des voisins plus ou moins convaincants. C'est le même
    principe que le « controlled dataset » du TP de topic modelling
    (Timothée Bernard, M1), qui construisait un corpus artificiel pour tester
    LSA et LDA dans un cas idéal avant de les lâcher sur du texte réel.

    Returns:
        ``(phrases, classes)`` où ``classes`` associe un nom de classe à la liste
        de ses mots. Deux mots d'une même classe apparaissent exactement dans les
        mêmes contextes : leurs plongements *doivent* converger.
    """
    rng = np.random.default_rng(graine)

    classes = {
        "ANIMAL": ["chat", "chien", "lapin", "cheval", "renard"],
        "ALIMENT": ["pomme", "carotte", "pain", "fromage", "poisson"],
        "PERSONNE": ["anna", "paul", "marie", "julien", "sophie"],
        "LIEU": ["jardin", "cuisine", "grenier", "bureau", "salon"],
        "VERBE_MANGER": ["mange", "dévore", "grignote", "avale"],
        "VERBE_DEPLACER": ["court", "marche", "galope", "trotte"],
        "ADJECTIF": ["petit", "grand", "vieux", "jeune", "beau"],
    }

    patrons = [
        "le {ADJECTIF} {ANIMAL} {VERBE_MANGER} le {ALIMENT} .",
        "{PERSONNE} regarde le {ANIMAL} dans le {LIEU} .",
        "le {ANIMAL} {VERBE_DEPLACER} vers le {LIEU} .",
        "{PERSONNE} {VERBE_MANGER} le {ALIMENT} dans le {LIEU} .",
        "le {ADJECTIF} {ANIMAL} dort dans le {LIEU} .",
        "{PERSONNE} donne le {ALIMENT} au {ADJECTIF} {ANIMAL} .",
        "le {ALIMENT} est dans le {LIEU} .",
        "{PERSONNE} est {ADJECTIF} et {VERBE_DEPLACER} vite .",
    ]

    phrases = []
    for _ in range(nb_phrases):
        patron = patrons[rng.integers(len(patrons))]
        phrase = patron
        # `while` plutôt qu'un simple `format` : un patron peut contenir deux
        # fois la même classe et je veux deux tirages indépendants.
        while "{" in phrase:
            debut = phrase.index("{")
            fin = phrase.index("}")
            nom_classe = phrase[debut + 1:fin]
            mot = classes[nom_classe][rng.integers(len(classes[nom_classe]))]
            phrase = phrase[:debut] + mot + phrase[fin + 1:]
        phrases.append(phrase)

    return phrases, classes


def evaluer_structure_apprise(
    plongements: np.ndarray, mot2idx: dict[str, int], classes: dict[str, list[str]]
) -> dict[str, float]:
    """Mesure objective : les mots d'une même classe sont-ils voisins ?

    Je calcule deux quantités :

      * la similarité cosinus moyenne **intra-classe** (paires de mots de la
        même classe) ;
      * la similarité cosinus moyenne **inter-classes**.

    Si l'apprentissage a fonctionné, l'intra doit être nettement supérieure à
    l'inter. C'est une évaluation intrinsèque des plongements, dans l'esprit des
    jeux de test type WordSim-353 — mais ici la vérité terrain est celle que
    j'ai moi-même construite, donc incontestable.
    """
    mots_classe = {c: [m for m in ms if m in mot2idx] for c, ms in classes.items()}
    sims_intra, sims_inter = [], []

    for classe_a, mots_a in mots_classe.items():
        for i, m1 in enumerate(mots_a):
            for m2 in mots_a[i + 1:]:
                sims_intra.append(
                    matrice_similarite_cosinus(
                        plongements[mot2idx[m1]][None, :],
                        plongements[mot2idx[m2]][None, :],
                    )[0, 0]
                )
        for classe_b, mots_b in mots_classe.items():
            if classe_b <= classe_a:
                continue
            for m1 in mots_a:
                for m2 in mots_b:
                    sims_inter.append(
                        matrice_similarite_cosinus(
                            plongements[mot2idx[m1]][None, :],
                            plongements[mot2idx[m2]][None, :],
                        )[0, 0]
                    )

    intra = float(np.mean(sims_intra))
    inter = float(np.mean(sims_inter))
    return {"intra_classe": intra, "inter_classes": inter, "ecart": intra - inter}


def construire_vocabulaire(phrases: list[str]) -> tuple[dict[str, int], list[str]]:
    """Renvoie ``(mot -> indice, indice -> mot)``.

    Je place `DEBUT` et `FIN` en tête pour que leurs indices soient stables
    quelle que soit la taille du corpus — un petit confort de débogage.
    """
    mots = [DEBUT, FIN]
    vus = set(mots)
    for phrase in phrases:
        for mot in phrase.lower().split():
            if mot not in vus:
                vus.add(mot)
                mots.append(mot)
    return {m: i for i, m in enumerate(mots)}, mots


def creer_exemples_cbow(
    phrases: list[str], mot2idx: dict[str, int], demi_fenetre: int = 2
) -> tuple[np.ndarray, np.ndarray]:
    """Fabrique les couples (contexte, mot cible) pour CBOW.

    Pour chaque position d'une phrase, le contexte est constitué des
    ``demi_fenetre`` mots précédents et des ``demi_fenetre`` suivants. On complète
    les bords avec `DEBUT` et `FIN` pour que **toutes** les positions produisent
    un exemple, y compris le premier et le dernier mot.

    Returns:
        ``(X, y)`` avec ``X`` de forme ``(nb_exemples, 2 * demi_fenetre)`` et
        ``y`` de forme ``(nb_exemples,)``.
    """
    contextes, cibles = [], []
    for phrase in phrases:
        tokens = [DEBUT] * demi_fenetre + phrase.lower().split() + [FIN] * demi_fenetre
        for i in range(demi_fenetre, len(tokens) - demi_fenetre):
            contexte = [
                mot2idx[tokens[i - demi_fenetre + j]]
                for j in range(2 * demi_fenetre + 1)
                if j != demi_fenetre  # on saute la cible elle-même
            ]
            contextes.append(contexte)
            cibles.append(mot2idx[tokens[i]])
    return np.array(contextes, dtype=int), np.array(cibles, dtype=int)


# --------------------------------------------------------------------------- #
# 3. Le modèle CBOW
# --------------------------------------------------------------------------- #


class Word2VecCBOW:
    """CBOW : prédire un mot à partir de son contexte.

    Architecture (celle demandée dans le TP de M1) :

        indices de contexte  (batch, 2k)
              │  Plongement
              ▼             (batch, 2k, d)
        agrégation (moyenne ou concaténation)
              ▼             (batch, d) ou (batch, 2k·d)
        Linéaire + ReLU     (batch, h)
              ▼
        Linéaire            (batch, |V|)   -> scores sur tout le vocabulaire

    Les deux matrices de plongements
    ---------------------------------
    Le TP posait la question : « récupérez les deux matrices de plongements ».
    Il y en a bien deux, et c'est important :

      * ``E_contexte`` — la table `Plongement`, qui représente les mots **en tant
        que contexte** ;
      * ``E_cible`` — la matrice de la dernière couche linéaire, dont chaque
        colonne représente un mot **en tant que cible**.

    word2vec n'en publie qu'une (celle de contexte, par convention), mais les
    deux existent et n'encodent pas la même chose. On retrouve exactement cette
    dualité, bien plus tard, dans le *weight tying* des modèles de langue
    modernes : GPT partage délibérément la matrice d'entrée et celle de sortie,
    ce qui économise des millions de paramètres et améliore la perplexité.
    """

    def __init__(self, taille_vocabulaire: int, dimension: int = 32,
                 demi_fenetre: int = 2, taille_cachee: int = 64,
                 agregation: str = "moyenne", rng: np.random.Generator | None = None):
        rng = rng or np.random.default_rng(0)
        self.taille_vocabulaire = taille_vocabulaire
        self.dimension = dimension
        self.agregation = agregation

        self.plongement = Plongement(taille_vocabulaire, dimension, rng=rng)
        if agregation == "moyenne":
            agregateur: Couche = MoyenneContexte()
            d_apres = dimension
        elif agregation == "concatenation":
            agregateur = Aplatir()
            d_apres = dimension * 2 * demi_fenetre
        else:
            raise ValueError("agregation doit valoir 'moyenne' ou 'concatenation'")

        self.reseau = Sequentiel(
            self.plongement,
            agregateur,
            Lineaire(d_apres, taille_cachee, rng=rng),
            ReLU(),
            Lineaire(taille_cachee, taille_vocabulaire, rng=rng),
        )

    # -- accès aux deux matrices de plongements ----------------------------- #

    @property
    def plongements_contexte(self) -> np.ndarray:
        """Forme ``(|V|, d)`` — la matrice qu'on appelle « les embeddings »."""
        return self.plongement.params["E"]

    @property
    def plongements_cible(self) -> np.ndarray:
        """Forme ``(|V|, h)`` — les colonnes de la couche de sortie, transposées."""
        return self.reseau.couches[-1].params["W"].T

    # -- entraînement -------------------------------------------------------- #

    def entrainer(self, X: np.ndarray, y: np.ndarray, nb_epoques: int = 300,
                  taille_lot: int = 16, lr: float = 5e-3,
                  graine: int = 0, verbeux: bool = False) -> list[float]:
        """Boucle d'entraînement (celle que le TP laissait en `TODO`)."""
        rng = np.random.default_rng(graine)
        cout = EntropieCroisee()
        opt = Adam(self.reseau.parametres(), lr=lr)
        historique: list[float] = []

        for epoque in range(nb_epoques):
            ordre = rng.permutation(len(y))
            pertes = []
            for debut in range(0, len(y), taille_lot):
                idx = ordre[debut:debut + taille_lot]
                self.reseau.zero_grad()
                scores = self.reseau.avant(X[idx])
                pertes.append(cout.avant(scores, y[idx]))
                self.reseau.arriere(cout.arriere())
                opt.pas()
            historique.append(float(np.mean(pertes)))
            if verbeux and (epoque + 1) % 50 == 0:
                print(f"  époque {epoque + 1:>4} | perte {historique[-1]:.4f}")
        return historique

    def perplexite(self, X: np.ndarray, y: np.ndarray) -> float:
        """Perplexité du modèle sur un jeu d'exemples.

        ``perplexité = exp(entropie croisée)``. Interprétation : le nombre moyen
        de mots entre lesquels le modèle hésite. Une perplexité de 1 signifie
        une certitude parfaite ; une perplexité égale à |V| signifie que le
        modèle n'a rien appris (il tire au hasard uniformément).

        C'est la métrique que j'ai retrouvée partout en M2 — notamment dans le
        TP « One model to rule them all » de NLP multilingue, où l'on compare la
        perplexité de modèles n-grammes sur 41 langues.
        """
        scores = self.reseau.avant(X)
        return float(np.exp(EntropieCroisee().avant(scores, y)))

    # -- exploration de l'espace appris ------------------------------------- #

    def plus_proches_voisins(self, mot: str, mot2idx: dict[str, int],
                             idx2mot: list[str], k: int = 5) -> list[tuple[str, float]]:
        """Les ``k`` mots dont le plongement est le plus proche (cosinus)."""
        E = self.plongements_contexte
        i = mot2idx[mot]
        similarites = matrice_similarite_cosinus(E[i:i + 1], E)[0]
        similarites[i] = -np.inf  # on exclut le mot lui-même
        meilleurs = np.argsort(-similarites)[:k]
        return [(idx2mot[j], float(similarites[j])) for j in meilleurs]

    def analogie(self, a: str, b: str, c: str, mot2idx: dict[str, int],
                 idx2mot: list[str], k: int = 3) -> list[tuple[str, float]]:
        """« a est à b ce que c est à ? », par arithmétique vectorielle.

        On calcule ``v(b) - v(a) + v(c)`` et on cherche le voisin le plus proche.
        C'est la fameuse démonstration *roi - homme + femme ≈ reine*.

        Avertissement honnête : sur mon corpus jouet de 18 phrases, ces analogies
        ne peuvent pas marcher, et je ne prétends pas le contraire. Il faut des
        centaines de millions de tokens. Je garde la fonction parce qu'elle
        montre l'idée — l'espace est **linéaire**, donc certaines relations
        sémantiques y sont des translations — et parce que c'est la propriété
        qui a rendu word2vec célèbre en 2013.
        """
        E = self.plongements_contexte
        cible = E[mot2idx[b]] - E[mot2idx[a]] + E[mot2idx[c]]
        similarites = matrice_similarite_cosinus(cible[None, :], E)[0]
        for mot in (a, b, c):
            similarites[mot2idx[mot]] = -np.inf
        meilleurs = np.argsort(-similarites)[:k]
        return [(idx2mot[j], float(similarites[j])) for j in meilleurs]


if __name__ == "__main__":
    print("=== word2vec CBOW entraîné à la main ===\n")

    mot2idx, idx2mot = construire_vocabulaire(CORPUS_JOUET)
    X, y = creer_exemples_cbow(CORPUS_JOUET, mot2idx, demi_fenetre=2)

    print(f"corpus      : {len(CORPUS_JOUET)} phrases")
    print(f"vocabulaire : {len(idx2mot)} mots")
    print(f"exemples    : {X.shape[0]} couples (contexte de {X.shape[1]} mots -> cible)\n")

    print("Trois premiers exemples :")
    for i in range(3):
        contexte = " ".join(idx2mot[j] for j in X[i])
        print(f"  [{contexte}]  ->  {idx2mot[y[i]]}")
    print()

    for agregation in ("moyenne", "concatenation"):
        print(f"--- agrégation : {agregation} ---")
        modele = Word2VecCBOW(len(idx2mot), dimension=24, demi_fenetre=2,
                              agregation=agregation,
                              rng=np.random.default_rng(0))
        historique = modele.entrainer(X, y, nb_epoques=400, lr=5e-3)
        print(f"perte initiale : {historique[0]:.4f}")
        print(f"perte finale   : {historique[-1]:.4f}")
        print(f"perplexité     : {modele.perplexite(X, y):.2f} "
              f"(hasard = {len(idx2mot)})")

        if agregation == "concatenation":
            print("\n  Voisins appris (similarité cosinus) :")
            for mot in ("aubergines", "cerises", "voitures", "anna"):
                voisins = modele.plus_proches_voisins(mot, mot2idx, idx2mot, k=4)
                joli = ", ".join(f"{m} ({s:+.2f})" for m, s in voisins)
                print(f"    {mot:<12} -> {joli}")
        print()

    print(
        "Sur 18 phrases, on ne peut pas espérer des plongements de qualité, et\n"
        "les voisins ci-dessus sont effectivement du bruit. Ce qui est vérifiable,\n"
        "c'est que la perplexité descend très en dessous du hasard : le modèle a\n"
        "bien appris quelque chose (il surapprend, même). Passons à un corpus où\n"
        "la structure attendue est connue à l'avance.\n"
    )

    print("=" * 74)
    print("=== Corpus synthétique : vérification objective de l'apprentissage ===\n")

    phrases, classes = corpus_synthetique_thematique(nb_phrases=4000)
    mot2idx, idx2mot = construire_vocabulaire(phrases)
    X, y = creer_exemples_cbow(phrases, mot2idx, demi_fenetre=2)

    print(f"corpus      : {len(phrases)} phrases générées depuis 8 patrons")
    print(f"vocabulaire : {len(idx2mot)} mots, répartis en {len(classes)} classes")
    print(f"exemples    : {X.shape[0]}\n")

    modele = Word2VecCBOW(len(idx2mot), dimension=32, demi_fenetre=2,
                          agregation="concatenation", rng=np.random.default_rng(0))

    avant = evaluer_structure_apprise(modele.plongements_contexte, mot2idx, classes)
    print("Avant entraînement (plongements aléatoires) :")
    print(f"  similarité intra-classe  : {avant['intra_classe']:+.4f}")
    print(f"  similarité inter-classes : {avant['inter_classes']:+.4f}")
    print(f"  écart                    : {avant['ecart']:+.4f}\n")

    print("Entraînement…")
    historique = modele.entrainer(X, y, nb_epoques=12, taille_lot=128, lr=3e-3)
    print(f"  perte : {historique[0]:.4f} -> {historique[-1]:.4f}")
    print(f"  perplexité : {modele.perplexite(X, y):.2f} (hasard = {len(idx2mot)})\n")

    apres = evaluer_structure_apprise(modele.plongements_contexte, mot2idx, classes)
    print("Après entraînement :")
    print(f"  similarité intra-classe  : {apres['intra_classe']:+.4f}")
    print(f"  similarité inter-classes : {apres['inter_classes']:+.4f}")
    print(f"  écart                    : {apres['ecart']:+.4f}")
    print(f"  -> l'écart a été multiplié par "
          f"{apres['ecart'] / max(abs(avant['ecart']), 1e-6):.1f}\n")

    print("Voisins appris :")
    for mot in ("chat", "pomme", "anna", "jardin", "mange"):
        if mot in mot2idx:
            voisins = modele.plus_proches_voisins(mot, mot2idx, idx2mot, k=4)
            joli = ", ".join(f"{m} ({s:+.2f})" for m, s in voisins)
            print(f"  {mot:<10} -> {joli}")

    print(
        "\nCette fois les classes sémantiques ressortent nettement. La leçon est\n"
        "toujours la même : les plongements sont appris *comme effet de bord*\n"
        "d'une tâche de prédiction. Personne n'a annoté de similarité sémantique ;\n"
        "elle émerge de la co-occurrence. C'est exactement le principe qui fait\n"
        "fonctionner BERT (prédire un mot masqué) et GPT (prédire le suivant)."
    )
