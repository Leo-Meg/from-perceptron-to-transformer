"""
Tests de la version 4 — RNN, LSTM, seq2seq.

    python -m tests.test_recurrent
"""

from __future__ import annotations

import numpy as np

from src.recurrent import (
    CelluleLSTM,
    CelluleRNN,
    LSTMBidirectionnel,
    mesurer_propagation_gradient,
    sigmoide,
)
from src.seq2seq import (
    FIN_SEQ,
    REMPLISSAGE,
    Seq2Seq,
    corpus_inversion,
    entrainer_seq2seq,
    evaluer_exactitude_sequence,
)


def test_sigmoide_stable() -> None:
    x = np.array([-1000.0, -1.0, 0.0, 1.0, 1000.0])
    s = sigmoide(x)
    assert np.all(np.isfinite(s))
    assert np.isclose(s[2], 0.5)
    assert s[0] < 1e-300 and s[-1] > 1 - 1e-12
    assert np.all((s >= 0) & (s <= 1))


def test_formes_rnn_et_lstm() -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(4, 9, 6))
    assert CelluleRNN(6, 11, rng=rng).avant(X).shape == (4, 9, 11)
    assert CelluleLSTM(6, 11, rng=rng).avant(X).shape == (4, 9, 11)
    assert LSTMBidirectionnel(6, 11, rng=rng).avant(X).shape == (4, 9, 22)


def _verifier_gradient_cellule(cellule, X: np.ndarray, tolerance: float = 1e-4) -> None:
    """Différences finies sur une cellule récurrente.

    Coût scalaire arbitraire : la somme des carrés des états cachés. Peu importe
    lequel — ce qui compte c'est que la BPTT soit correcte.
    """
    def cout(entree: np.ndarray) -> float:
        return float(np.sum(cellule.avant(entree) ** 2))

    cellule.zero_grad()
    sorties = cellule.avant(X)
    cellule.arriere(2.0 * sorties)  # d(somme des carrés)/dh = 2h

    rng = np.random.default_rng(0)
    eps = 1e-6
    for nom, parametre in cellule.params.items():
        for _ in range(6):
            idx = tuple(int(rng.integers(0, d)) for d in parametre.shape)
            initial = parametre[idx]
            parametre[idx] = initial + eps
            c_plus = cout(X)
            parametre[idx] = initial - eps
            c_moins = cout(X)
            parametre[idx] = initial

            numerique = (c_plus - c_moins) / (2 * eps)
            analytique = cellule.grads[nom][idx]
            denom = max(abs(numerique) + abs(analytique), 1e-9)
            assert abs(numerique - analytique) / denom < tolerance, (
                f"gradient faux pour {nom}{idx} : {analytique:.4e} vs {numerique:.4e}"
            )


def test_gradient_rnn_bptt() -> None:
    rng = np.random.default_rng(1)
    cellule = CelluleRNN(4, 5, rng=rng)
    _verifier_gradient_cellule(cellule, rng.normal(size=(3, 6, 4)) * 0.5)


def test_gradient_lstm_bptt() -> None:
    """Le test le plus long à faire passer : quatre portes, deux états."""
    rng = np.random.default_rng(2)
    cellule = CelluleLSTM(4, 5, rng=rng)
    _verifier_gradient_cellule(cellule, rng.normal(size=(3, 6, 4)) * 0.5)


def test_bidirectionnel_voit_le_futur() -> None:
    """Vérifie que la moitié « arrière » dépend bien des positions ultérieures.

    Je modifie le DERNIER pas de la séquence et je regarde si la sortie du
    PREMIER pas change. Pour un LSTM unidirectionnel, elle ne doit pas bouger ;
    pour un bidirectionnel, si.
    """
    rng = np.random.default_rng(3)
    X = rng.normal(size=(1, 5, 3))
    X_modifie = X.copy()
    X_modifie[0, -1] += 10.0

    uni = CelluleLSTM(3, 4, rng=np.random.default_rng(0))
    s1 = uni.avant(X)[0, 0].copy()
    s2 = uni.avant(X_modifie)[0, 0].copy()
    assert np.allclose(s1, s2), "un LSTM causal ne doit pas voir le futur"

    bi = LSTMBidirectionnel(3, 4, rng=np.random.default_rng(0))
    b1 = bi.avant(X)[0, 0].copy()
    b2 = bi.avant(X_modifie)[0, 0].copy()
    assert not np.allclose(b1, b2), "un bi-LSTM doit voir le futur"


def test_le_gradient_du_rnn_disparait_plus_vite_que_celui_du_lstm() -> None:
    """La reproduction de Bengio, Simard & Frasconi (1994)."""
    resultats = mesurer_propagation_gradient([80, 160])
    for i in range(2):
        assert resultats["lstm"][i] > resultats["rnn"][i] * 10, resultats
    # Le gradient du RNN doit s'être effondré de plusieurs ordres de grandeur.
    assert resultats["rnn"][-1] < 1e-9, resultats["rnn"]


def test_grad_etat_initial_est_expose() -> None:
    """C'est le canal par lequel le décodeur informe l'encodeur d'un seq2seq."""
    rng = np.random.default_rng(4)
    cellule = CelluleLSTM(3, 4, rng=rng)
    X = rng.normal(size=(2, 5, 3))
    h0, c0 = np.zeros((2, 4)), np.zeros((2, 4))
    cellule.avant(X, (h0, c0))
    cellule.arriere(np.ones((2, 5, 4)))
    grad_h0, grad_c0 = cellule.grad_etat_initial
    assert grad_h0.shape == (2, 4) and grad_c0.shape == (2, 4)
    assert not np.allclose(grad_h0, 0.0), "l'état initial doit recevoir du gradient"


def test_corpus_inversion_bien_forme() -> None:
    X, Y_ent, Y_cib, s2i, i2s = corpus_inversion(nb_exemples=50, graine=0)
    assert X.shape[0] == Y_ent.shape[0] == Y_cib.shape[0] == 50
    # Y_entree commence toujours par <d>.
    assert np.all(Y_ent[:, 0] == s2i["<d>"])
    # Chaque Y_cible contient exactement un <f>.
    assert np.all((Y_cib == s2i[FIN_SEQ]).sum(axis=1) == 1)

    # Le décalage : Y_entree[t+1] doit valoir Y_cible[t] tant qu'on n'a pas fini.
    for n in range(10):
        for t in range(Y_cib.shape[1] - 1):
            if i2s[Y_cib[n, t]] in (REMPLISSAGE, FIN_SEQ):
                break
            assert Y_ent[n, t + 1] == Y_cib[n, t]


def test_seq2seq_apprend_l_inversion() -> None:
    """Le test de bout en bout : l'exactitude est mesurée au niveau SÉQUENCE."""
    X, Y_ent, Y_cib, s2i, i2s = corpus_inversion(nb_exemples=1200, graine=0)
    coupe = 1000
    modele = Seq2Seq(len(i2s), d_plongement=24, d_cache=48,
                     rng=np.random.default_rng(0))

    avant = evaluer_exactitude_sequence(modele, X[coupe:], Y_cib[coupe:], s2i, i2s)
    entrainer_seq2seq(modele, X[:coupe], Y_ent[:coupe], Y_cib[:coupe],
                      s2i[REMPLISSAGE], nb_epoques=25, taille_lot=64,
                      lr=8e-3, verbeux=False)
    apres = evaluer_exactitude_sequence(modele, X[coupe:], Y_cib[coupe:], s2i, i2s)

    assert avant < 0.05, f"le modèle non entraîné ne devrait rien réussir ({avant})"
    assert apres > 0.6, f"exactitude au niveau séquence trop faible : {apres}"


def test_le_remplissage_est_bien_masque_dans_le_cout() -> None:
    """Sans masque, le coût serait dominé par le symbole de remplissage."""
    X, Y_ent, Y_cib, s2i, i2s = corpus_inversion(nb_exemples=64, graine=0)
    modele = Seq2Seq(len(i2s), d_plongement=8, d_cache=8, rng=np.random.default_rng(0))

    modele.zero_grad()
    perte_masquee = modele.perte_et_gradient(X, Y_ent, Y_cib, s2i[REMPLISSAGE])
    modele.zero_grad()
    # Avec un indice de remplissage inexistant, aucune position n'est masquée.
    perte_non_masquee = modele.perte_et_gradient(X, Y_ent, Y_cib, -1)

    assert not np.isclose(perte_masquee, perte_non_masquee), (
        "le masque doit changer la valeur du coût"
    )


def test_generation_glouton_est_deterministe() -> None:
    X, Y_ent, Y_cib, s2i, i2s = corpus_inversion(nb_exemples=16, graine=0)
    modele = Seq2Seq(len(i2s), d_plongement=8, d_cache=8, rng=np.random.default_rng(0))
    a = modele.generer(X, s2i, i2s, longueur_max=8, temperature=0.0)
    b = modele.generer(X, s2i, i2s, longueur_max=8, temperature=0.0)
    assert a == b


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
    print("=== Tests — version 4 : réseaux récurrents ===\n")
    executer_tous_les_tests()
