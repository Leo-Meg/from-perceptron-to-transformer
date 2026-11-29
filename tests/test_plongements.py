"""
Tests de la version 3 — plongements lexicaux et word2vec CBOW.

    python -m tests.test_plongements
"""

from __future__ import annotations

import numpy as np

from src.plongements import (
    CORPUS_JOUET,
    DEBUT,
    FIN,
    Aplatir,
    MoyenneContexte,
    Plongement,
    Word2VecCBOW,
    construire_vocabulaire,
    corpus_synthetique_thematique,
    creer_exemples_cbow,
    evaluer_structure_apprise,
)
from src.reseau import EntropieCroisee


def test_plongement_est_une_indexation() -> None:
    rng = np.random.default_rng(0)
    couche = Plongement(10, 4, rng=rng)
    indices = np.array([[0, 3], [3, 9]])
    sortie = couche.avant(indices)
    assert sortie.shape == (2, 2, 4)
    assert np.allclose(sortie[0, 1], couche.params["E"][3])
    assert np.allclose(sortie[1, 0], couche.params["E"][3])


def test_gradient_plongement_accumule_sur_indices_repetes() -> None:
    """Le point subtil : `np.add.at` et pas une affectation indexée.

    Si le mot 2 apparaît trois fois dans le lot, sa ligne de gradient doit
    recevoir la somme des trois contributions.
    """
    couche = Plongement(5, 3, rng=np.random.default_rng(0))
    indices = np.array([[2, 2, 2]])
    couche.avant(indices)
    grad = np.ones((1, 3, 3))
    couche.arriere(grad)

    assert np.allclose(couche.grads["E"][2], 3.0), couche.grads["E"][2]
    autres = np.delete(np.arange(5), 2)
    assert np.allclose(couche.grads["E"][autres], 0.0)


def test_indice_remplissage_ne_recoit_jamais_de_gradient() -> None:
    couche = Plongement(6, 3, indice_remplissage=0, rng=np.random.default_rng(0))
    assert np.allclose(couche.params["E"][0], 0.0)
    couche.avant(np.array([[0, 1, 0]]))
    couche.arriere(np.ones((1, 3, 3)))
    assert np.allclose(couche.grads["E"][0], 0.0)
    assert np.allclose(couche.grads["E"][1], 1.0)


def test_aplatir_est_reversible() -> None:
    couche = Aplatir()
    x = np.arange(24.0).reshape(2, 3, 4)
    plat = couche.avant(x)
    assert plat.shape == (2, 12)
    assert np.allclose(couche.arriere(plat), x)


def test_moyenne_contexte_repartit_le_gradient() -> None:
    couche = MoyenneContexte()
    x = np.arange(24.0).reshape(2, 3, 4)
    assert np.allclose(couche.avant(x), x.mean(axis=1))
    grad = couche.arriere(np.ones((2, 4)))
    assert grad.shape == (2, 3, 4)
    assert np.allclose(grad, 1 / 3)  # d(moyenne)/dx_i = 1/n


def test_construction_du_vocabulaire() -> None:
    mot2idx, idx2mot = construire_vocabulaire(["a b", "b c"])
    assert mot2idx[DEBUT] == 0 and mot2idx[FIN] == 1
    assert set(idx2mot) == {DEBUT, FIN, "a", "b", "c"}
    assert all(mot2idx[m] == i for i, m in enumerate(idx2mot))


def test_exemples_cbow_couvrent_toutes_les_positions() -> None:
    mot2idx, idx2mot = construire_vocabulaire(["a b c"])
    X, y = creer_exemples_cbow(["a b c"], mot2idx, demi_fenetre=1)
    assert len(y) == 3, "chaque mot de la phrase doit donner un exemple"
    assert X.shape == (3, 2)
    # Premier exemple : contexte (DEBUT, b), cible a.
    assert idx2mot[y[0]] == "a"
    assert [idx2mot[i] for i in X[0]] == [DEBUT, "b"]
    # Dernier exemple : contexte (b, FIN), cible c.
    assert [idx2mot[i] for i in X[2]] == ["b", FIN]


def test_la_cible_n_est_jamais_dans_son_contexte() -> None:
    """Sinon la tâche est triviale et le modèle n'apprend rien d'utile."""
    mot2idx, _ = construire_vocabulaire(CORPUS_JOUET)
    X, y = creer_exemples_cbow(CORPUS_JOUET, mot2idx, demi_fenetre=2)
    # On ne peut pas exiger que l'indice cible soit absent (un mot peut se
    # répéter), mais la position centrale de la fenêtre doit bien être exclue :
    # le contexte fait exactement 2*k éléments et non 2*k+1.
    assert X.shape[1] == 4


def test_cbow_reduit_la_perplexite() -> None:
    mot2idx, idx2mot = construire_vocabulaire(CORPUS_JOUET)
    X, y = creer_exemples_cbow(CORPUS_JOUET, mot2idx, demi_fenetre=2)
    modele = Word2VecCBOW(len(idx2mot), dimension=16, demi_fenetre=2,
                          rng=np.random.default_rng(0))
    avant = modele.perplexite(X, y)
    modele.entrainer(X, y, nb_epoques=120, lr=5e-3)
    apres = modele.perplexite(X, y)
    assert avant > len(idx2mot) * 0.5, "au départ, le modèle doit être proche du hasard"
    assert apres < avant / 5, f"{avant:.2f} -> {apres:.2f}"


def test_les_deux_matrices_de_plongements_existent() -> None:
    mot2idx, idx2mot = construire_vocabulaire(CORPUS_JOUET)
    modele = Word2VecCBOW(len(idx2mot), dimension=16, taille_cachee=20,
                          rng=np.random.default_rng(0))
    assert modele.plongements_contexte.shape == (len(idx2mot), 16)
    assert modele.plongements_cible.shape == (len(idx2mot), 20)


def test_gradient_cbow_par_differences_finies() -> None:
    """Vérification du gradient à travers la couche de plongement."""
    mot2idx, idx2mot = construire_vocabulaire(["a b c d e"])
    X, y = creer_exemples_cbow(["a b c d e"], mot2idx, demi_fenetre=1)
    modele = Word2VecCBOW(len(idx2mot), dimension=5, demi_fenetre=1,
                          taille_cachee=6, rng=np.random.default_rng(0))
    cout = EntropieCroisee()

    modele.reseau.zero_grad()
    cout.avant(modele.reseau.avant(X), y)
    modele.reseau.arriere(cout.arriere())

    eps = 1e-6
    rng = np.random.default_rng(1)
    for parametre, gradient in modele.reseau.parametres():
        for _ in range(5):
            idx = tuple(int(rng.integers(0, d)) for d in parametre.shape)
            initial = parametre[idx]
            parametre[idx] = initial + eps
            c_plus = cout.avant(modele.reseau.avant(X), y)
            parametre[idx] = initial - eps
            c_moins = cout.avant(modele.reseau.avant(X), y)
            parametre[idx] = initial

            numerique = (c_plus - c_moins) / (2 * eps)
            analytique = gradient[idx]
            denom = max(abs(numerique) + abs(analytique), 1e-9)
            assert abs(numerique - analytique) / denom < 1e-4, (
                f"gradient faux en {idx} : {analytique:.3e} vs {numerique:.3e}"
            )


def test_apprentissage_retrouve_les_classes_semantiques() -> None:
    """Le test que je considère comme le plus convaincant du fichier.

    Sur un corpus dont je connais la structure, l'écart entre similarité
    intra-classe et inter-classes doit exploser après entraînement.
    """
    phrases, classes = corpus_synthetique_thematique(nb_phrases=2000, graine=0)
    mot2idx, idx2mot = construire_vocabulaire(phrases)
    X, y = creer_exemples_cbow(phrases, mot2idx, demi_fenetre=2)

    modele = Word2VecCBOW(len(idx2mot), dimension=32, demi_fenetre=2,
                          agregation="concatenation", rng=np.random.default_rng(0))
    avant = evaluer_structure_apprise(modele.plongements_contexte, mot2idx, classes)
    modele.entrainer(X, y, nb_epoques=10, taille_lot=128, lr=3e-3)
    apres = evaluer_structure_apprise(modele.plongements_contexte, mot2idx, classes)

    assert abs(avant["ecart"]) < 0.05, "au départ, aucune structure ne doit exister"
    assert apres["ecart"] > 0.25, f"structure trop faible après apprentissage : {apres}"
    assert apres["intra_classe"] > apres["inter_classes"]


def test_plus_proches_voisins_exclut_le_mot_lui_meme() -> None:
    phrases, _ = corpus_synthetique_thematique(nb_phrases=200, graine=0)
    mot2idx, idx2mot = construire_vocabulaire(phrases)
    modele = Word2VecCBOW(len(idx2mot), dimension=8, rng=np.random.default_rng(0))
    voisins = modele.plus_proches_voisins("chat", mot2idx, idx2mot, k=3)
    assert "chat" not in [m for m, _ in voisins]
    assert len(voisins) == 3


def executer_tous_les_tests() -> None:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    echecs = 0
    for test in tests:
        try:
            test()
            print(f"  [OK]     {test.__name__}")
        except AssertionError as e:
            echecs += 1
            print(f"  [ÉCHEC]  {test.__name__} : {e}")
    print(f"\n{len(tests) - echecs}/{len(tests)} tests passés.")
    if echecs:
        raise SystemExit(1)


if __name__ == "__main__":
    print("=== Tests — version 3 : plongements ===\n")
    executer_tous_les_tests()
