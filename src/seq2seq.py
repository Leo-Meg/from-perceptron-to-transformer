"""
Encodeur-décodeur (seq2seq) à base de LSTM, entraîné de bout en bout.

D'où ça vient
-------------
TP n°3 « seq2seq » (Timothée Bernard, M2 Linguistique Informatique) : on
entraînait un modèle à prédire le paragraphe suivant de *Madame Bovary* à partir
du précédent, avec un encodeur bi-LSTM et un décodeur LSTM. L'énoncé insistait
sur deux méthodes à écrire nous-mêmes :

  * ``trainingLogits`` — à l'entraînement, on connaît la sortie attendue, donc
    on peut tout calculer en une passe ;
  * ``predictionStrings`` — à l'inférence, on ne la connaît pas, donc il faut
    générer symbole par symbole en réinjectant sa propre prédiction.

Cette asymétrie est le cœur du sujet, et je la reproduis ici à l'identique.

Le choix de la tâche
--------------------
Je ne peux pas entraîner *Madame Bovary* en NumPy sur un ordinateur portable.
Je choisis donc une tâche jouet mais **non triviale** : inverser une séquence de
symboles (``a b c d`` -> ``d c b a``).

Pourquoi celle-là précisément : pour produire le premier symbole de sortie, le
modèle doit se souvenir du **dernier** symbole d'entrée. La tâche est donc
impossible à résoudre par une heuristique locale — elle force le vecteur de
contexte à porter réellement toute la séquence. C'est le meilleur banc d'essai
possible pour vérifier que mon encodeur-décodeur fonctionne.
"""

from __future__ import annotations

import numpy as np

from .algebre import log_softmax, softmax
from .recurrent import CelluleLSTM
from .reseau import Adam

DEBUT_SEQ = "<d>"   # symbole amorce du décodeur
FIN_SEQ = "<f>"     # symbole de fin de génération
REMPLISSAGE = "<r>"  # remplissage (padding)


# --------------------------------------------------------------------------- #
# 1. Données
# --------------------------------------------------------------------------- #


def corpus_inversion(
    nb_exemples: int = 2000, alphabet: str = "abcdefgh",
    longueur_min: int = 3, longueur_max: int = 6, graine: int = 0
):
    """Génère des couples (séquence, séquence inversée).

    Returns:
        ``(X, Y_entree, Y_cible, symbole2idx, idx2symbole)`` où

          * ``X`` : entrée de l'encodeur, complétée par du remplissage ;
          * ``Y_entree`` : entrée du décodeur, préfixée par ``<d>`` ;
          * ``Y_cible`` : ce que le décodeur doit prédire, suffixé par ``<f>``.

    Le **décalage d'une position** entre ``Y_entree`` et ``Y_cible`` est le point
    à ne pas rater : à chaque pas le décodeur lit le symbole *précédent* et
    prédit le *suivant*. L'énoncé du TP nous prévenait d'ailleurs : « If you have
    a problem of unmatching length, consider a batch of size 1 and represent in
    details on paper what is in `out_paragraphs` ». C'était bien le piège.
    """
    rng = np.random.default_rng(graine)
    symboles = [REMPLISSAGE, DEBUT_SEQ, FIN_SEQ] + list(alphabet)
    symbole2idx = {s: i for i, s in enumerate(symboles)}

    longueur_max_totale = longueur_max + 1  # +1 pour <d> ou <f>
    X = np.full((nb_exemples, longueur_max), symbole2idx[REMPLISSAGE], dtype=int)
    Y_entree = np.full((nb_exemples, longueur_max_totale), symbole2idx[REMPLISSAGE], dtype=int)
    Y_cible = np.full((nb_exemples, longueur_max_totale), symbole2idx[REMPLISSAGE], dtype=int)

    for n in range(nb_exemples):
        longueur = int(rng.integers(longueur_min, longueur_max + 1))
        sequence = [alphabet[i] for i in rng.integers(0, len(alphabet), size=longueur)]
        inverse = sequence[::-1]

        X[n, :longueur] = [symbole2idx[s] for s in sequence]
        Y_entree[n, 0] = symbole2idx[DEBUT_SEQ]
        Y_entree[n, 1:longueur + 1] = [symbole2idx[s] for s in inverse]
        Y_cible[n, :longueur] = [symbole2idx[s] for s in inverse]
        Y_cible[n, longueur] = symbole2idx[FIN_SEQ]

    return X, Y_entree, Y_cible, symbole2idx, symboles


# --------------------------------------------------------------------------- #
# 2. Le modèle
# --------------------------------------------------------------------------- #


class Seq2Seq:
    """Encodeur LSTM -> vecteur de contexte -> décodeur LSTM.

    Le schéma, tel qu'il était donné dans l'énoncé du TP :

        x1 x2 x3 x4
         │  │  │  │
        ┌▼──▼──▼──▼┐
        │ encodeur │  LSTM ; on ne garde que le DERNIER état (h_T, c_T)
        └──────┬───┘
               │  vecteur de contexte : tout l'input compressé en 2 vecteurs
        ┌──────▼───┐
        │ décodeur │  LSTM initialisé avec (h_T, c_T)
        └──┬──┬──┬─┘
           │  │  │
          y1 y2 y3

    Le goulot d'étranglement
    ------------------------
    Tout l'input passe par ``(h_T, c_T)``, soit ``2 × d_cache`` nombres. Que la
    phrase fasse 5 mots ou 50, c'est la même capacité. C'est **le** problème
    identifié par Bahdanau, Cho & Bengio (2015), et la raison exacte pour
    laquelle ils ont inventé l'attention : permettre au décodeur de consulter
    *tous* les états de l'encodeur au lieu du seul dernier. Je l'implémente à la
    version 5.
    """

    def __init__(self, taille_vocabulaire: int, d_plongement: int = 32,
                 d_cache: int = 64, rng: np.random.Generator | None = None):
        rng = rng or np.random.default_rng(0)
        self.taille_vocabulaire = taille_vocabulaire
        self.d_cache = d_cache

        echelle = 0.1
        self.params = {
            # Deux tables de plongements distinctes : la langue source et la
            # langue cible n'ont aucune raison de partager un espace.
            "E_source": rng.normal(0, echelle, size=(taille_vocabulaire, d_plongement)),
            "E_cible": rng.normal(0, echelle, size=(taille_vocabulaire, d_plongement)),
            # Projection de l'état du décodeur vers le vocabulaire.
            "W_sortie": rng.normal(0, 1 / np.sqrt(d_cache), size=(d_cache, taille_vocabulaire)),
            "b_sortie": np.zeros(taille_vocabulaire),
        }
        self.grads = {nom: np.zeros_like(p) for nom, p in self.params.items()}

        self.encodeur = CelluleLSTM(d_plongement, d_cache, rng=rng)
        self.decodeur = CelluleLSTM(d_plongement, d_cache, rng=rng)

    # -- utilitaires --------------------------------------------------------- #

    def parametres(self) -> list[tuple[np.ndarray, np.ndarray]]:
        propres = [(self.params[n], self.grads[n]) for n in self.params]
        recurrents = [
            (cellule.params[n], cellule.grads[n])
            for cellule in (self.encodeur, self.decodeur)
            for n in cellule.params
        ]
        return propres + recurrents

    def zero_grad(self) -> None:
        for g in self.grads.values():
            g.fill(0.0)
        self.encodeur.zero_grad()
        self.decodeur.zero_grad()

    def nb_parametres(self) -> int:
        return sum(p.size for p, _ in self.parametres())

    # -- entraînement -------------------------------------------------------- #

    def logits_entrainement(self, X: np.ndarray, Y_entree: np.ndarray) -> np.ndarray:
        """Passe avant en régime « professeur » (teacher forcing).

        À l'entraînement on connaît la sortie attendue, donc on alimente le
        décodeur avec les **vrais** symboles précédents plutôt qu'avec ses
        propres prédictions. Deux avantages : on peut tout calculer d'un coup,
        et l'apprentissage est bien plus stable (une erreur au pas 2 ne
        contamine pas les pas suivants).

        Le revers — le *biais d'exposition* — est bien connu : à l'inférence, le
        modèle voit ses propres erreurs, une situation qu'il n'a jamais
        rencontrée à l'entraînement. C'est un des sujets récurrents de la
        littérature sur la génération.

        Returns:
            ``(batch, longueur_cible, |V|)`` — des scores bruts (pas encore
            passés au softmax).
        """
        contexte = self._encoder(X)
        etats_decodeur = self.decodeur.avant(self.params["E_cible"][Y_entree], contexte)
        self._cache_entrainement = (X, Y_entree, etats_decodeur)
        return etats_decodeur @ self.params["W_sortie"] + self.params["b_sortie"]

    def _encoder(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Renvoie l'état final ``(h_T, c_T)`` de l'encodeur — le vecteur de contexte."""
        self.encodeur.avant(self.params["E_source"][X])
        return self.encodeur.etat_final

    def perte_et_gradient(self, X: np.ndarray, Y_entree: np.ndarray,
                          Y_cible: np.ndarray, indice_remplissage: int) -> float:
        """Coût moyen et rétropropagation complète.

        Le point à ne pas manquer : on **ignore** les positions de remplissage
        dans le coût. Sans ce masque, le modèle apprend surtout à prédire
        `<r>`, qui est le symbole le plus fréquent du corpus — et les métriques
        semblent excellentes alors que le modèle est inutile.
        """
        scores = self.logits_entrainement(X, Y_entree)
        batch, longueur, V = scores.shape

        scores_plats = scores.reshape(-1, V)
        cibles_plates = Y_cible.reshape(-1)
        masque = cibles_plates != indice_remplissage
        nb_valides = max(int(masque.sum()), 1)

        log_p = log_softmax(scores_plats, axe=-1)
        perte = float(
            -np.sum(log_p[np.arange(len(cibles_plates)), cibles_plates][masque]) / nb_valides
        )

        grad = softmax(scores_plats, axe=-1)
        grad[np.arange(len(cibles_plates)), cibles_plates] -= 1.0
        grad[~masque] = 0.0  # aucun gradient depuis le remplissage
        grad /= nb_valides
        grad = grad.reshape(batch, longueur, V)

        # Rétropropagation : sortie -> décodeur -> vecteur de contexte -> encodeur.
        _, Y_ent, etats_decodeur = self._cache_entrainement
        self.grads["W_sortie"] += etats_decodeur.reshape(-1, self.d_cache).T @ grad.reshape(-1, V)
        self.grads["b_sortie"] += grad.reshape(-1, V).sum(axis=0)

        grad_etats = grad @ self.params["W_sortie"].T
        grad_plongements_cible = self.decodeur.arriere(grad_etats)
        np.add.at(self.grads["E_cible"], Y_ent.ravel(),
                  grad_plongements_cible.reshape(-1, grad_plongements_cible.shape[-1]))

        # Le gradient qui remonte dans l'encodeur ne vient que du dernier pas :
        # c'est là, très concrètement, que se voit le goulot d'étranglement.
        grad_sorties_encodeur = np.zeros(
            (X.shape[0], X.shape[1], self.d_cache)
        )
        grad_sorties_encodeur[:, -1] = self.decodeur.grad_etat_initial[0]
        grad_plongements_source = self.encodeur.arriere(grad_sorties_encodeur)
        np.add.at(self.grads["E_source"], X.ravel(),
                  grad_plongements_source.reshape(-1, grad_plongements_source.shape[-1]))

        return perte

    # -- inférence ----------------------------------------------------------- #

    def generer(self, X: np.ndarray, symbole2idx: dict[str, int],
                idx2symbole: list[str], longueur_max: int = 10,
                temperature: float = 0.0) -> list[list[str]]:
        """Génération auto-régressive, symbole par symbole.

        C'est le ``predictionStrings`` de l'énoncé. Contrairement à
        l'entraînement, on ne peut **rien** paralléliser sur la longueur : le
        symbole ``t`` doit être produit avant de pouvoir calculer le ``t+1``.
        C'est la raison pour laquelle la génération reste lente, même sur un
        Transformer qui est pourtant massivement parallèle à l'entraînement.

        Args:
            temperature: 0 = décodage glouton (toujours l'argmax).
                > 0 = échantillonnage. On divise les scores par la température
                avant le softmax : ``T < 1`` accentue les écarts (texte plus sûr,
                plus répétitif), ``T > 1`` les aplatit (plus varié, moins
                cohérent). C'était le paramètre `temperature=0.8` de mon rendu
                de TP.
        """
        rng = np.random.default_rng(0)
        batch = X.shape[0]
        h, c = self._encoder(X)

        courant = np.full((batch, 1), symbole2idx[DEBUT_SEQ], dtype=int)
        termine = np.zeros(batch, dtype=bool)
        sorties: list[list[str]] = [[] for _ in range(batch)]

        for _ in range(longueur_max):
            self.decodeur.avant(self.params["E_cible"][courant], (h, c))
            h, c = self.decodeur.etat_final
            scores = h @ self.params["W_sortie"] + self.params["b_sortie"]

            if temperature <= 0:
                suivant = np.argmax(scores, axis=1)
            else:
                probas = softmax(scores / temperature, axe=-1)
                suivant = np.array([rng.choice(len(p), p=p) for p in probas])

            for i in range(batch):
                if termine[i]:
                    continue
                symbole = idx2symbole[suivant[i]]
                if symbole == FIN_SEQ:
                    termine[i] = True
                else:
                    sorties[i].append(symbole)

            if termine.all():
                break
            courant = suivant.reshape(batch, 1)

        return sorties


def entrainer_seq2seq(
    modele: Seq2Seq, X: np.ndarray, Y_entree: np.ndarray, Y_cible: np.ndarray,
    indice_remplissage: int, nb_epoques: int = 25, taille_lot: int = 64,
    lr: float = 5e-3, graine: int = 0, verbeux: bool = True,
) -> list[float]:
    """Boucle d'entraînement du seq2seq."""
    rng = np.random.default_rng(graine)
    opt = Adam(modele.parametres(), lr=lr)
    historique: list[float] = []

    for epoque in range(nb_epoques):
        ordre = rng.permutation(len(X))
        pertes = []
        for debut in range(0, len(X), taille_lot):
            idx = ordre[debut:debut + taille_lot]
            modele.zero_grad()
            pertes.append(
                modele.perte_et_gradient(X[idx], Y_entree[idx], Y_cible[idx],
                                         indice_remplissage)
            )
            opt.pas()
        historique.append(float(np.mean(pertes)))
        if verbeux and (epoque + 1) % 5 == 0:
            print(f"  époque {epoque + 1:>3} | perte {historique[-1]:.4f}")
    return historique


def evaluer_exactitude_sequence(
    modele: Seq2Seq, X: np.ndarray, Y_cible: np.ndarray,
    symbole2idx: dict[str, int], idx2symbole: list[str]
) -> float:
    """Proportion de séquences **entièrement** correctes.

    Je mesure l'exactitude au niveau de la séquence, pas du symbole. C'est une
    métrique bien plus sévère et bien plus honnête : sur une tâche d'inversion,
    obtenir 90 % des symboles justes ne sert à rien si aucune séquence n'est
    complète.
    """
    generees = modele.generer(X, symbole2idx, idx2symbole,
                              longueur_max=Y_cible.shape[1] + 2)
    idx_remplissage, idx_fin = symbole2idx[REMPLISSAGE], symbole2idx[FIN_SEQ]

    correctes = 0
    for i, produite in enumerate(generees):
        attendue = [
            idx2symbole[j] for j in Y_cible[i]
            if j not in (idx_remplissage, idx_fin)
        ]
        if produite == attendue:
            correctes += 1
    return correctes / len(generees)


if __name__ == "__main__":
    print("=== seq2seq LSTM : apprendre à inverser une séquence ===\n")

    X, Y_ent, Y_cib, symbole2idx, idx2symbole = corpus_inversion(nb_exemples=2000)
    coupe = 1700
    X_tr, Y_ent_tr, Y_cib_tr = X[:coupe], Y_ent[:coupe], Y_cib[:coupe]
    X_te, Y_ent_te, Y_cib_te = X[coupe:], Y_ent[coupe:], Y_cib[coupe:]

    print(f"vocabulaire : {len(idx2symbole)} symboles {idx2symbole}")
    print(f"train : {X_tr.shape[0]} exemples | test : {X_te.shape[0]}\n")

    print("Trois exemples (entrée -> cible) :")
    for i in range(3):
        entree = [idx2symbole[j] for j in X_tr[i] if idx2symbole[j] != REMPLISSAGE]
        cible = [idx2symbole[j] for j in Y_cib_tr[i]
                 if idx2symbole[j] not in (REMPLISSAGE, FIN_SEQ)]
        print(f"  {' '.join(entree)}  ->  {' '.join(cible)}")
    print()

    modele = Seq2Seq(len(idx2symbole), d_plongement=32, d_cache=64,
                     rng=np.random.default_rng(0))
    print(f"paramètres du modèle : {modele.nb_parametres():,}\n")

    exactitude_initiale = evaluer_exactitude_sequence(
        modele, X_te, Y_cib_te, symbole2idx, idx2symbole
    )
    print(f"exactitude avant entraînement : {exactitude_initiale:.3f}\n")

    print("Entraînement…")
    historique = entrainer_seq2seq(
        modele, X_tr, Y_ent_tr, Y_cib_tr, symbole2idx[REMPLISSAGE],
        nb_epoques=30, taille_lot=64, lr=8e-3,
    )

    exactitude = evaluer_exactitude_sequence(
        modele, X_te, Y_cib_te, symbole2idx, idx2symbole
    )
    print(f"\nperte : {historique[0]:.4f} -> {historique[-1]:.4f}")
    print(f"exactitude au niveau de la SÉQUENCE (test) : {exactitude:.3f}\n")

    print("Générations sur le test :")
    generees = modele.generer(X_te[:8], symbole2idx, idx2symbole, longueur_max=8)
    for i in range(8):
        entree = [idx2symbole[j] for j in X_te[i] if idx2symbole[j] != REMPLISSAGE]
        attendue = [idx2symbole[j] for j in Y_cib_te[i]
                    if idx2symbole[j] not in (REMPLISSAGE, FIN_SEQ)]
        marque = "ok " if generees[i] == attendue else "NON"
        print(f"  [{marque}] {' '.join(entree):<12} -> {' '.join(generees[i]):<12} "
              f"(attendu {' '.join(attendue)})")

    print(
        "\nCe que cette expérience démontre : le vecteur de contexte (h_T, c_T)\n"
        "porte réellement toute la séquence d'entrée, puisque le décodeur doit\n"
        "produire d'abord le DERNIER symbole lu par l'encodeur.\n"
        "\n"
        "Et sa limite : tout doit tenir dans 2 × 64 nombres, que la séquence\n"
        "fasse 3 ou 60 symboles. C'est le goulot d'étranglement identifié par\n"
        "Bahdanau, Cho & Bengio (2015) — et la raison d'être de l'attention,\n"
        "que j'implémente à la version 5."
    )
