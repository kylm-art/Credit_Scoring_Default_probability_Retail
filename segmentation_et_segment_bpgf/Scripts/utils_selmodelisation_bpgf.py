"""
Comparaison des modèles candidats (chapitre 5 du cours).

Énumère les combinaisons de variables discrétisées, estime pour chacune une régression
logistique sur indicatrices, et rassemble dans un seul tableau les tests de validité du 5.1
et les métriques d'ordonnancement du 5.3.
"""

import itertools

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import chi2, chi2_contingency
from sklearn.metrics import roc_auc_score, average_precision_score


def v_cramer(a, b):
    """
    V de Cramér entre deux variables qualitatives (cours 3.2), entre 0 et 1.

    Sert à vérifier qu'une variable ajoutée n'est pas redondante avec celles déjà présentes
    dans le modèle. Une valeur proche de 1 signifie que les deux variables se déduisent l'une
    de l'autre : le modèle ne peut alors plus distinguer leurs effets.
    """
    table = pd.crosstab(a, b)
    if min(table.shape) < 2:
        return np.nan
    stat = chi2_contingency(table)[0]
    return float(np.sqrt(stat / (table.values.sum() * (min(table.shape) - 1))))


def _indicatrices(base, variables):
    """
    Indicatrices des classes, la classe 1 (la moins risquée) servant de référence.

    Retourne (X, blocs), où `blocs` associe chaque variable à ses colonnes d'indicatrices,
    ce qui permet de contrôler la monotonie variable par variable.
    """
    blocs, morceaux = {}, []
    for v in variables:
        dv = pd.get_dummies(base[v].astype("Int64").astype("category"),
                            prefix=v, drop_first=True, dtype=float)
        blocs[v] = sorted(dv.columns, key=lambda c: int(c.rsplit("_", 1)[1]))
        morceaux.append(dv)
    return pd.concat(morceaux, axis=1), blocs


def comparer_modeles(base, variables, cible, max_variables=2, poids=None,
                     alpha=0.05, seuil_cramer=0.30):
    """
    Estime tous les modèles possibles jusqu'à `max_variables` variables et les compare.

    Pour chaque combinaison, une régression logistique est estimée sur les indicatrices des
    classes, la classe 1 servant de référence (convention du cours). Le tableau réunit les tests de validité du 5.1
    et les métriques d'ordonnancement du 5.3, de façon à choisir sur une seule vue.

    Paramètres
    ----------
    base : pd.DataFrame
        Base discrétisée : une colonne par variable contenant le numéro de classe
        (1 = classe la moins risquée), plus la colonne cible.
    variables : Iterable[str]
        Colonnes de classes à combiner, de préférence par IV décroissante (ordre d'examen
        du 5.5). Le nombre de modèles vaut k + k(k-1)/2 pour `max_variables = 2`.
    cible : str
        Nom de la colonne cible binaire (0/1).
    max_variables : int, défaut 2
        Nombre maximal de variables par modèle. Le budget réel se lit dans la colonne `epv` :
        le cours recommande 10 à 20 défauts par paramètre estimé.
    poids : array-like, optionnel
        Poids par observation. Par défaut aucun, et c'est le choix recommandé ici : les
        écarts-types, donc les tests, restent valides sur des effectifs réels. Pondérer
        gonfle la taille d'échantillon vue par le modèle et rend toutes les modalités
        significatives ; la pondération agit de toute façon surtout sur la constante.
    alpha : float, défaut 0.05
        Seuil des tests.
    seuil_cramer : float, défaut 0.30
        V de Cramér au-delà duquel deux variables du modèle sont jugées redondantes.

    Retourne
    --------
    pd.DataFrame, une ligne par combinaison :
        `n_variables`, `variables`, `n_parametres`, `epv` (défauts par paramètre) ;
        `lr_stat`, `lr_p`        rapport de vraisemblance contre le modèle nul ; plus fiable
                                 que Wald à faible nombre d'événements ;
        `wald_p_max`             la plus grande p-value de Wald parmi les modalités ;
        `toutes_significatives`  True si toutes les modalités passent `alpha` ;
        `or_min`, `or_max`       odds ratios extrêmes : la taille de l'effet ;
        `ic_contient_1`          True si l'IC d'au moins un odds ratio contient 1, donc si un
                                 effet nul ne peut être exclu (lecture équivalente à Wald,
                                 mais exprimée en taille d'effet) ;
        `degeneree`              True si l'estimation a divergé : séparation (une modalité
                                 sans défaut) ou colinéarité (deux variables indistinguables) ;
        `monotone`               True si les coefficients croissent avec le numéro de classe,
                                 pour chaque variable (4.4) ;
        `signe_coherent`         True si tous les coefficients sont positifs, attendu puisque
                                 la référence est la classe la moins risquée ;
        `v_cramer_max`           liaison maximale entre deux variables du modèle (3.2) ;
        `auc_roc`, `gini`, `auc_pr`  métriques d'ordonnancement (5.3) ;
        `verdict`                « candidat valide », ou la liste des critères non respectés.

    Remarques
    ---------
    - Les métriques sont calculées sur l'échantillon d'estimation : optimistes, elles servent
      à comparer les modèles entre eux, pas à annoncer une performance.
    - L'AUC PR dépend de la prévalence et n'est jamais interprétable dans l'absolu (5.3).
    - En cas de séparation ou de colinéarité, statsmodels ne lève pas d'erreur : il renvoie
      des coefficients infinis. D'où le contrôle explicite `degeneree`.
    """
    variables = list(variables)
    y = base[cible].astype(int)
    n_defauts = int(y.sum())
    nul = sm.GLM(y, np.ones((len(y), 1)), family=sm.families.Binomial(),
                 freq_weights=poids).fit()

    lignes = []
    for k in range(1, max_variables + 1):
        for combo in itertools.combinations(variables, k):
            ligne = {"n_variables": k, "variables": " + ".join(combo)}
            try:
                X, blocs = _indicatrices(base, combo)
                X = sm.add_constant(X, has_constant="add")
                m = sm.GLM(y, X, family=sm.families.Binomial(), freq_weights=poids).fit()
            except Exception as e:
                lignes.append({**ligne, "verdict": f"erreur : {type(e).__name__} — {e}"})
                continue

            pentes = [c for c in X.columns if c != "const"]
            coefs = m.params[pentes].to_numpy(dtype=float)
            ic = np.exp(m.conf_int().loc[pentes])
            lr = 2 * (m.llf - nul.llf)

            # Monotonie et signe, variable par variable (la classe de référence vaut 0).
            monotone = signe_coherent = True
            for cols in blocs.values():
                suite = np.r_[0.0, m.params[cols].to_numpy(dtype=float)]
                monotone &= bool(np.all(np.diff(suite) > 0))
                signe_coherent &= bool(np.all(suite[1:] > 0))

            v_max = (np.nan if k < 2 else max(v_cramer(base[a], base[b])
                                              for a, b in itertools.combinations(combo, 2)))
            ligne.update({
                "n_parametres": len(pentes),
                "epv": round(n_defauts / len(pentes), 1),
                "lr_stat": round(float(lr), 2),
                "lr_p": round(float(chi2.sf(lr, len(pentes))), 5),
                "wald_p_max": round(float(m.pvalues[pentes].max()), 5),
                "toutes_significatives": bool((m.pvalues[pentes] < alpha).all()),
                "or_min": round(float(np.exp(coefs).min()), 2),
                "or_max": round(float(np.exp(coefs).max()), 2),
                "ic_contient_1": bool(((ic[0] < 1) & (ic[1] > 1)).any()),
                # statsmodels ne signale pas la divergence : on la détecte sur les coefficients
                "degeneree": bool(not np.all(np.isfinite(coefs))
                                  or np.abs(coefs).max() > 10
                                  or not getattr(m, "converged", True)),
                "monotone": monotone,
                "signe_coherent": signe_coherent,
                "v_cramer_max": None if k < 2 else round(v_max, 3),
                "auc_roc": round(roc_auc_score(y, m.fittedvalues), 4),
                "gini": round(2 * roc_auc_score(y, m.fittedvalues) - 1, 4),
                "auc_pr": round(average_precision_score(y, m.fittedvalues), 4),
            })

            manques = []
            if ligne["degeneree"]:
                manques.append("estimation dégénérée (séparation ou colinéarité)")
            if ligne["lr_p"] >= alpha:
                manques.append("LR global non significatif")
            if not ligne["toutes_significatives"]:
                manques.append("modalité non significative")
            if ligne["ic_contient_1"]:
                manques.append("IC d'un OR contient 1")
            if not monotone:
                manques.append("monotonie rompue")
            if not signe_coherent:
                manques.append("signe incohérent")
            if k > 1 and v_max >= seuil_cramer:
                manques.append(f"V de Cramér = {v_max:.2f}")
            ligne["verdict"] = " ; ".join(manques) if manques else "candidat valide"
            lignes.append(ligne)

    colonnes = ["n_variables", "variables", "n_parametres", "epv", "lr_stat", "lr_p",
                "wald_p_max", "toutes_significatives", "or_min", "or_max", "ic_contient_1",
                "degeneree", "monotone", "signe_coherent", "v_cramer_max",
                "auc_roc", "gini", "auc_pr", "verdict"]
    return pd.DataFrame(lignes).reindex(columns=colonnes)