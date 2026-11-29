"""
Réseaux récurrents : RNN simple et LSTM, avec rétropropagation dans le temps.

D'où ça vient
-------------
* TP n°2 « NER Tagger » (Benoît Crabbé, M2) : un étiqueteur d'entités nommées à
  base de bi-LSTM sur CoNLL-2003.
* TP n°3 « seq2seq » (Timothée Bernard, M2) : un encodeur bi-LSTM et un décodeur
  LSTM entraînés à prédire le paragraphe suivant de *Madame Bovary*.

Dans les deux cas on écrivait `torch.nn.LSTM(...)` et c'était réglé. Je
réimplémente ici la cellule complète, passe avant **et** passe arrière, parce
que c'est la seule façon de comprendre vraiment deux choses :

1. pourquoi un RNN simple oublie, et *où* exactement le gradient disparaît ;
2. pourquoi la « porte d'oubli » du LSTM règle le problème, et à quel prix.

Le problème que résolvent les récurrents
-----------------------------------------
Mon CBOW de la version 3 voit un contexte de taille fixe. Un RNN traite une
séquence de longueur quelconque en maintenant un **état caché** mis à jour à
chaque pas :

    h_t = f(h_{t-1}, x_t)

L'état est censé résumer tout le passé. C'est élégant — et c'est précisément là
que le bât blesse : tout doit tenir dans un vecteur de taille fixe, et
l'information doit survivre à autant de multiplications matricielles qu'il y a
de pas de temps.
"""

from __future__ import annotations

import numpy as np


def sigmoide(x: np.ndarray) -> np.ndarray:
    """Sigmoïde numériquement stable.

    L'implémentation naïve ``1 / (1 + exp(-x))`` déborde pour ``x`` très négatif
    (``exp(710)`` vaut ``inf`` en float64). On sépare donc les deux régimes.
    """
    positif = x >= 0
    resultat = np.empty_like(x, dtype=float)
    resultat[positif] = 1.0 / (1.0 + np.exp(-x[positif]))
    exp_x = np.exp(x[~positif])
    resultat[~positif] = exp_x / (1.0 + exp_x)
    return resultat


# --------------------------------------------------------------------------- #
# 1. RNN « vanille » (Elman)
# --------------------------------------------------------------------------- #


class CelluleRNN:
    """Cellule récurrente élémentaire : ``h_t = tanh(x_t W_x + h_{t-1} W_h + b)``.

    C'est le RNN d'Elman (1990). Tout tient en une ligne, et c'est bien le
    problème : à chaque pas, l'état caché est multiplié par la **même** matrice
    ``W_h``. Après ``T`` pas, le gradient qui remonte jusqu'au premier mot a été
    multiplié ``T`` fois par ``W_h^T`` (et par les dérivées de tanh, toutes
    ``<= 1``).

    Conséquence, selon le rayon spectral de ``W_h`` :
      * ``< 1`` -> le gradient décroît géométriquement : il **disparaît** ;
      * ``> 1`` -> il croît géométriquement : il **explose**.

    Il n'existe pas de zone confortable entre les deux. C'est la démonstration
    de Bengio, Simard & Frasconi (1994), et je la reproduis numériquement plus
    bas dans ce fichier.
    """

    def __init__(self, d_entree: int, d_cache: int, rng: np.random.Generator | None = None):
        rng = rng or np.random.default_rng()
        self.d_entree, self.d_cache = d_entree, d_cache
        echelle = 1.0 / np.sqrt(d_cache)

        self.params = {
            "W_x": rng.normal(0, echelle, size=(d_entree, d_cache)),
            "W_h": rng.normal(0, echelle, size=(d_cache, d_cache)),
            "b": np.zeros(d_cache),
        }
        self.grads = {nom: np.zeros_like(p) for nom, p in self.params.items()}

    def avant(self, X: np.ndarray, h0: np.ndarray | None = None) -> np.ndarray:
        """Déroule la récurrence sur toute la séquence.

        Args:
            X: ``(batch, longueur, d_entree)``.
            h0: état initial ``(batch, d_cache)``, nul par défaut.

        Returns:
            ``(batch, longueur, d_cache)`` — l'état caché à chaque pas.
        """
        batch, longueur, _ = X.shape
        h = np.zeros((batch, self.d_cache)) if h0 is None else h0.copy()

        self._X = X
        self._etats = [h]  # états h_0 .. h_T (longueur + 1 éléments)
        sorties = []

        for t in range(longueur):
            pre_activation = X[:, t] @ self.params["W_x"] + h @ self.params["W_h"] + self.params["b"]
            h = np.tanh(pre_activation)
            self._etats.append(h)
            sorties.append(h)

        return np.stack(sorties, axis=1)

    def arriere(self, grad_sorties: np.ndarray) -> np.ndarray:
        """Rétropropagation dans le temps (BPTT).

        On parcourt les pas **à l'envers**. À chaque pas, le gradient sur ``h_t``
        a deux origines : la sortie du pas ``t`` (fournie par la couche du
        dessus) et le pas ``t+1`` (via la récurrence). C'est le ``+=`` de la
        ligne ``grad_h = grad_sorties[:, t] + grad_h_suivant``.

        Returns:
            ``(batch, longueur, d_entree)`` — le gradient par rapport aux entrées.
        """
        batch, longueur, _ = self._X.shape
        grad_X = np.zeros_like(self._X)
        grad_h_suivant = np.zeros((batch, self.d_cache))

        for t in reversed(range(longueur)):
            h_t = self._etats[t + 1]
            h_precedent = self._etats[t]

            grad_h = grad_sorties[:, t] + grad_h_suivant
            # Dérivée de tanh exprimée à partir de sa sortie : 1 - h².
            grad_pre = grad_h * (1.0 - h_t ** 2)

            self.grads["W_x"] += self._X[:, t].T @ grad_pre
            self.grads["W_h"] += h_precedent.T @ grad_pre
            self.grads["b"] += grad_pre.sum(axis=0)

            grad_X[:, t] = grad_pre @ self.params["W_x"].T
            grad_h_suivant = grad_pre @ self.params["W_h"].T

        return grad_X

    def zero_grad(self) -> None:
        for g in self.grads.values():
            g.fill(0.0)


# --------------------------------------------------------------------------- #
# 2. LSTM
# --------------------------------------------------------------------------- #


class CelluleLSTM:
    """LSTM (Hochreiter & Schmidhuber, 1997), écrit à la main.

    Les équations, avec ``z = [x_t ; h_{t-1}]`` :

        i = σ(z W_i + b_i)      porte d'entrée   : que retenir de la nouveauté ?
        f = σ(z W_f + b_f)      porte d'oubli    : que garder du passé ?
        g = tanh(z W_g + b_g)   candidat         : la nouveauté elle-même
        o = σ(z W_o + b_o)      porte de sortie  : que révéler de la mémoire ?

        c_t = f ⊙ c_{t-1} + i ⊙ g       (la mémoire, mise à jour)
        h_t = o ⊙ tanh(c_t)             (l'état exposé)

    Pourquoi ça règle le problème du gradient
    ------------------------------------------
    Toute la clé est dans ``c_t = f ⊙ c_{t-1} + …``. Le gradient de ``c_t`` par
    rapport à ``c_{t-1}`` vaut ``f`` — une multiplication **terme à terme** par
    un nombre entre 0 et 1, et non une multiplication par une matrice.

    Si le réseau apprend ``f ≈ 1`` pour une dimension donnée, le gradient
    traverse cette dimension **sans être atténué**, sur des centaines de pas.
    C'est ce qu'on appelle le « carrousel d'erreur constante » (constant error
    carousel) dans l'article original. C'est exactement la même idée que les
    connexions résiduelles du Transformer : offrir au gradient un chemin où il
    n'est pas multiplié.

    Détail d'implémentation
    -----------------------
    Je concatène les quatre portes en une seule matrice ``(d_entree + d_cache,
    4 * d_cache)``. C'est ce que fait PyTorch, et pour une bonne raison : un seul
    gros produit matriciel est bien plus rapide que quatre petits.

    J'initialise le biais de la porte d'oubli à **+1** (Jozefowicz et al., 2015) :
    au départ, ``σ(1) ≈ 0,73``, donc le réseau commence par *se souvenir* plutôt
    que par oublier. Sans cette astuce, l'apprentissage des longues dépendances
    démarre beaucoup plus lentement.
    """

    def __init__(self, d_entree: int, d_cache: int, rng: np.random.Generator | None = None):
        rng = rng or np.random.default_rng()
        self.d_entree, self.d_cache = d_entree, d_cache
        H = d_cache
        echelle = 1.0 / np.sqrt(d_cache)

        self.params = {
            "W": rng.normal(0, echelle, size=(d_entree + H, 4 * H)),
            "b": np.zeros(4 * H),
        }
        self.params["b"][H:2 * H] = 1.0  # biais de la porte d'oubli
        self.grads = {nom: np.zeros_like(p) for nom, p in self.params.items()}

    def avant(self, X: np.ndarray, etat_initial: tuple | None = None) -> np.ndarray:
        """Args: ``X`` de forme ``(batch, longueur, d_entree)``.

        Returns: ``(batch, longueur, d_cache)`` — les états cachés successifs.
        """
        batch, longueur, _ = X.shape
        H = self.d_cache

        if etat_initial is None:
            h = np.zeros((batch, H))
            c = np.zeros((batch, H))
        else:
            h, c = (a.copy() for a in etat_initial)

        self._X = X
        self._cache = []  # tout ce dont la passe arrière aura besoin
        sorties = []

        for t in range(longueur):
            z = np.concatenate([X[:, t], h], axis=1)      # (batch, d_in + H)
            portes = z @ self.params["W"] + self.params["b"]

            i = sigmoide(portes[:, 0:H])
            f = sigmoide(portes[:, H:2 * H])
            g = np.tanh(portes[:, 2 * H:3 * H])
            o = sigmoide(portes[:, 3 * H:4 * H])

            c_precedent = c
            c = f * c_precedent + i * g
            tanh_c = np.tanh(c)
            h = o * tanh_c

            self._cache.append((z, i, f, g, o, c_precedent, tanh_c))
            sorties.append(h)

        self.etat_final = (h, c)
        return np.stack(sorties, axis=1)

    def arriere(self, grad_sorties: np.ndarray) -> np.ndarray:
        """BPTT à travers les quatre portes."""
        batch, longueur, _ = self._X.shape
        H = self.d_cache

        grad_X = np.zeros_like(self._X)
        grad_h_suivant = np.zeros((batch, H))
        grad_c_suivant = np.zeros((batch, H))

        for t in reversed(range(longueur)):
            z, i, f, g, o, c_precedent, tanh_c = self._cache[t]

            grad_h = grad_sorties[:, t] + grad_h_suivant

            # h = o ⊙ tanh(c)
            grad_o = grad_h * tanh_c
            grad_c = grad_h * o * (1.0 - tanh_c ** 2) + grad_c_suivant

            # c = f ⊙ c_{t-1} + i ⊙ g
            grad_f = grad_c * c_precedent
            grad_i = grad_c * g
            grad_g = grad_c * i
            # Le chemin « autoroute » du gradient : une simple multiplication
            # terme à terme par f, sans matrice.
            grad_c_suivant = grad_c * f

            # Dérivées des non-linéarités, exprimées à partir des sorties.
            grad_portes = np.concatenate([
                grad_i * i * (1.0 - i),
                grad_f * f * (1.0 - f),
                grad_g * (1.0 - g ** 2),
                grad_o * o * (1.0 - o),
            ], axis=1)

            self.grads["W"] += z.T @ grad_portes
            self.grads["b"] += grad_portes.sum(axis=0)

            grad_z = grad_portes @ self.params["W"].T
            grad_X[:, t] = grad_z[:, :self.d_entree]
            grad_h_suivant = grad_z[:, self.d_entree:]

        # Gradient par rapport à l'état **initial** (h_0, c_0). Une cellule
        # isolée n'en a rien à faire — h_0 vaut zéro et n'est pas un paramètre.
        # Mais dans un seq2seq, l'état initial du décodeur *est* la sortie de
        # l'encodeur : c'est par ce canal, et par lui seul, que le gradient
        # remonte d'un module à l'autre. Je l'expose donc explicitement.
        self.grad_etat_initial = (grad_h_suivant, grad_c_suivant)
        return grad_X

    def zero_grad(self) -> None:
        for g in self.grads.values():
            g.fill(0.0)


# --------------------------------------------------------------------------- #
# 3. Enveloppe bidirectionnelle
# --------------------------------------------------------------------------- #


class LSTMBidirectionnel:
    """Deux LSTM, l'un lisant de gauche à droite, l'autre de droite à gauche.

    On concatène leurs sorties : chaque position dispose alors du contexte
    **gauche et droit**. C'est ce que faisait le tagger NER du TP de Benoît
    Crabbé (`bidirectional=True`, puis `nn.Linear(hidden_size * 2, ...)`).

    Pourquoi c'est indispensable en étiquetage : pour décider si « Washington »
    est une personne ou un lieu, il faut voir ce qui suit. Un LSTM unidirectionnel
    en est structurellement incapable.

    Pourquoi c'est **interdit** en génération : on ne peut pas lire le futur
    quand on est en train de l'écrire. C'est exactement la distinction
    BERT (bidirectionnel, encodeur) / GPT (causal, décodeur) que je retrouverai
    à la version 6 sous la forme du masque d'attention.
    """

    def __init__(self, d_entree: int, d_cache: int, rng: np.random.Generator | None = None):
        rng = rng or np.random.default_rng()
        self.avant_lstm = CelluleLSTM(d_entree, d_cache, rng=rng)
        self.arriere_lstm = CelluleLSTM(d_entree, d_cache, rng=rng)
        self.d_cache = d_cache

    def avant(self, X: np.ndarray) -> np.ndarray:
        """Returns: ``(batch, longueur, 2 * d_cache)``."""
        gauche_droite = self.avant_lstm.avant(X)
        droite_gauche = self.arriere_lstm.avant(X[:, ::-1])[:, ::-1]
        return np.concatenate([gauche_droite, droite_gauche], axis=2)

    def arriere(self, grad_sorties: np.ndarray) -> np.ndarray:
        H = self.d_cache
        grad_gd = self.avant_lstm.arriere(grad_sorties[:, :, :H])
        grad_dg = self.arriere_lstm.arriere(grad_sorties[:, ::-1, H:])[:, ::-1]
        return grad_gd + grad_dg

    def zero_grad(self) -> None:
        self.avant_lstm.zero_grad()
        self.arriere_lstm.zero_grad()

    @property
    def parametres(self) -> list[tuple[np.ndarray, np.ndarray]]:
        return [
            (cellule.params[nom], cellule.grads[nom])
            for cellule in (self.avant_lstm, self.arriere_lstm)
            for nom in cellule.params
        ]


# --------------------------------------------------------------------------- #
# 4. L'expérience : mesurer la disparition du gradient
# --------------------------------------------------------------------------- #


def mesurer_propagation_gradient(
    longueurs: list[int], d: int = 16, graine: int = 0
) -> dict[str, list[float]]:
    """Mesure à quelle distance dans le passé le gradient survit encore.

    Protocole : je fais passer une séquence de longueur ``T``, je place un
    gradient unitaire **uniquement sur le dernier pas**, je rétropropage, et je
    mesure la norme du gradient arrivé sur **le tout premier pas**.

    Interprétation : cette norme mesure l'influence effective du premier mot sur
    la prédiction finale. Si elle tend vers zéro, le réseau est *incapable
    d'apprendre* une dépendance entre le début et la fin de la séquence — même
    si l'architecture le permet en théorie.

    C'est exactement l'expérience de Bengio, Simard & Frasconi (1994), réduite à
    trente lignes.
    """
    resultats: dict[str, list[float]] = {"rnn": [], "lstm": []}

    for T in longueurs:
        rng = np.random.default_rng(graine)
        X = rng.normal(size=(1, T, d)) * 0.1

        rnn = CelluleRNN(d, d, rng=np.random.default_rng(graine))
        rnn.avant(X)
        grad = np.zeros((1, T, d))
        grad[:, -1] = 1.0
        resultats["rnn"].append(float(np.linalg.norm(rnn.arriere(grad)[:, 0])))

        lstm = CelluleLSTM(d, d, rng=np.random.default_rng(graine))
        lstm.avant(X)
        grad = np.zeros((1, T, d))
        grad[:, -1] = 1.0
        resultats["lstm"].append(float(np.linalg.norm(lstm.arriere(grad)[:, 0])))

    return resultats


if __name__ == "__main__":
    print("=== Réseaux récurrents : RNN et LSTM en NumPy ===\n")

    rng = np.random.default_rng(0)
    X = rng.normal(size=(3, 7, 5))

    rnn = CelluleRNN(5, 8, rng=rng)
    print(f"RNN  : entrée {X.shape} -> sortie {rnn.avant(X).shape}")

    lstm = CelluleLSTM(5, 8, rng=rng)
    print(f"LSTM : entrée {X.shape} -> sortie {lstm.avant(X).shape}")

    bi = LSTMBidirectionnel(5, 8, rng=rng)
    print(f"bi-LSTM : entrée {X.shape} -> sortie {bi.avant(X).shape} "
          "(concaténation des deux sens)\n")

    print("=== Disparition du gradient : l'expérience ===\n")
    print("Norme du gradient arrivé sur le PREMIER pas, quand on place un")
    print("gradient unitaire sur le DERNIER pas.\n")

    longueurs = [2, 5, 10, 20, 40, 80, 160]
    resultats = mesurer_propagation_gradient(longueurs)

    print(f"  {'longueur':>9} | {'RNN':>12} | {'LSTM':>12} | LSTM / RNN")
    print(f"  {'-' * 9}-+-{'-' * 12}-+-{'-' * 12}-+------------")
    for T, g_rnn, g_lstm in zip(longueurs, resultats["rnn"], resultats["lstm"]):
        rapport = g_lstm / g_rnn if g_rnn > 0 else float("inf")
        print(f"  {T:>9} | {g_rnn:>12.3e} | {g_lstm:>12.3e} | ×{rapport:>10.4g}")

    print(
        "\nLecture : le gradient du RNN s'effondre de plusieurs ordres de grandeur\n"
        "dès quelques dizaines de pas. Celui du LSTM décroît lui aussi — le LSTM\n"
        "n'est pas magique — mais infiniment plus lentement, parce que la\n"
        "récurrence sur la mémoire c_t est une multiplication terme à terme par\n"
        "la porte d'oubli f, et non une multiplication par une matrice.\n"
        "\n"
        "C'est cette même idée qu'on retrouvera dans les connexions résiduelles\n"
        "du Transformer : donner au gradient un chemin où il n'est pas multiplié.\n"
        "\n"
        "Et c'est aussi la limite que l'attention va lever : même avec un LSTM,\n"
        "l'information doit *transiter* par tous les pas intermédiaires.\n"
        "L'attention, elle, crée un raccourci direct entre deux positions,\n"
        "quelle que soit leur distance."
    )
