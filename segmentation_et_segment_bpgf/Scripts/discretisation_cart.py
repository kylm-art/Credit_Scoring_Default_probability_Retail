"""
Discrétisation des variables quantitatives par arbre CART univarié, puis fusion progressive
selon les critères du chapitre 4 du cours (4.2 méthodes, 4.3 WoE/IV, 4.4 monotonie,
4.5 modalités rares et missing, 4.6 stabilité, 4.7 processus).

Fonctions publiques
-------------------
discretiser_variable   discrétise une variable, renvoie ses classes et son journal
discretiser            applique la précédente à une liste de variables
appliquer_decoupage    applique un découpage figé (test, OOT, production) — sans la cible
valider_decoupage      contrôle a posteriori des critères, avec intervalles de confiance
tracer_decoupage       graphique par variable : volumes, taux de défaut et IC 95 %
stabilite_decoupage    bootstrap stratifié : le découpage tiendrait-il sur un autre tirage ?

Tous les calculs sont faits sur effectifs bruts, non pondérés : le WoE est invariant aux poids
de classe, et les pondérer déformerait les taux de défaut qui servent aux critères de fusion.
La pondération n'intervient qu'à l'estimation du modèle.
"""

import numpy as np
import pandas as pd
from scipy.stats import chi2
from sklearn.tree import DecisionTreeClassifier, _tree

INF = float("inf")


# --------------------------------------------------------------------------- #
# Briques internes
# --------------------------------------------------------------------------- #
def _bornes_cart(x, y, max_feuilles, min_part, graine):
    """Seuils de coupure d'un arbre CART univarié, appris sur les lignes non manquantes."""
    ok = x.notna()
    if ok.sum() < 2 or y[ok].sum() == 0 or x[ok].nunique() < 2:
        return []
    arbre = DecisionTreeClassifier(max_leaf_nodes=max(2, max_feuilles),
                                   min_samples_leaf=min_part, random_state=graine)
    arbre.fit(x[ok].to_frame(), y[ok])
    seuils = arbre.tree_.threshold[arbre.tree_.feature != _tree.TREE_UNDEFINED]
    return sorted(float(s) for s in seuils)


def _bins(x, bornes):
    """Numéro d'intervalle dans l'ordre croissant de la variable ; NA -> -1."""
    cl = pd.cut(x, [-INF] + list(bornes) + [INF], labels=False, right=True)
    return cl.fillna(-1).astype(int)


def _indicateurs(classes, y, n_defauts, n_sains):
    """Effectif, défauts, taux, WoE par classe. WoE = ln(%bons / %mauvais), convention 4.3."""
    t = (pd.DataFrame({"c": classes, "y": y}).groupby("c", sort=True)["y"]
         .agg(effectif="size", defauts="sum"))
    t["sains"] = t["effectif"] - t["defauts"]
    t["taux"] = t["defauts"] / t["effectif"]
    t["woe"] = np.where(t["defauts"] > 0,
                        np.log((t["sains"] / n_sains) / (t["defauts"].clip(lower=1) / n_defauts)),
                        np.nan)
    return t


def ic_poisson(defauts, effectif, niveau=0.95):
    """Intervalle de confiance exact (Poisson) du taux de défaut, en fraction."""
    a = 1 - niveau
    d = np.asarray(defauts, dtype=float)
    bas = np.where(d > 0, chi2.ppf(a / 2, 2 * np.maximum(d, 1e-9)) / 2, 0.0)
    haut = chi2.ppf(1 - a / 2, 2 * (d + 1)) / 2
    return bas / effectif, haut / effectif


def _decider_missing(x, y, bornes, min_defauts, min_lignes, n_def, n_sains, forcer=False):
    """Sort de la modalité « missing » : absente, séparée, ou fusionnée avec la classe la plus
    proche en risque. `forcer` impose la fusion même si « missing » satisfait les minima.
    Renvoie (affectation complète, bin de rattachement ou None, libellé)."""
    b = _bins(x, bornes)
    est_na = x.isna()
    n_na, d_na = int(est_na.sum()), int(y[est_na].sum())
    if n_na == 0:
        return b, None, "absente"
    if d_na >= min_defauts and n_na >= min_lignes and not forcer:
        return b, None, "séparée"
    t = _indicateurs(b[~est_na], y[~est_na], n_def, n_sains)
    cible = int((t["taux"] - d_na / n_na).abs().idxmin()) if len(t) else 0
    return b.mask(est_na, cible), cible, f"fusionnée avec la classe {cible}"


def _ecarts_relatifs(taux):
    """Écart relatif de taux de risque entre classes consécutives : |t2-t1| / min(t1,t2)."""
    a, b = np.asarray(taux[:-1], float), np.asarray(taux[1:], float)
    bas = np.minimum(a, b)
    return np.where(bas > 0, np.abs(b - a) / np.where(bas > 0, bas, 1), INF)


def _sens(taux):
    """Sens de la relation : +1 si le risque croît avec la variable, -1 sinon."""
    return np.sign(np.asarray(taux, float)[-1] - np.asarray(taux, float)[0]) or 1


def _borne_vers_voisin(t, k):
    """Index de borne à retirer pour fusionner la classe k avec son voisin le plus proche en
    risque. La proximité est mesurée sur le taux de défaut : équivalente en ordre à la
    proximité de WoE, et définie même pour une classe sans défaut."""
    if k == 0:
        return 0
    if k == len(t) - 1:
        return len(t) - 2
    tk = t["taux"].iloc[k]
    return k - 1 if abs(t["taux"].iloc[k - 1] - tk) <= abs(t["taux"].iloc[k + 1] - tk) else k


def _borne_a_retirer(t, min_defauts, min_lignes, seuil_ecart, monotonie, max_classes):
    """Index de la borne à retirer, ou None si tous les critères sont respectés.

    Ordre de priorité : trop de classes, classe sans défaut, effectif insuffisant,
    rupture de monotonie, écart de risque insuffisant.
    """
    if len(t) <= 1:
        return None
    taux = t["taux"].values

    if len(t) > max_classes:                                         # 1. trop de classes
        return int(np.argmin(_ecarts_relatifs(taux)))

    sans_defaut = np.flatnonzero(t["defauts"].values == 0)           # 2. classe sans défaut
    if sans_defaut.size:
        return _borne_vers_voisin(t, int(sans_defaut[0]))

    faible = np.flatnonzero((t["defauts"].values < min_defauts)      # 3. effectif insuffisant
                            | (t["effectif"].values < min_lignes))
    if faible.size:
        k = int(faible[np.argmin(t["defauts"].values[faible])])
        return _borne_vers_voisin(t, k)

    if monotonie and len(t) > 2:                                     # 4. rupture de monotonie
        ruptures = np.flatnonzero(np.sign(np.diff(taux)) != _sens(taux))
        if ruptures.size:
            return int(ruptures[0])

    ecarts = _ecarts_relatifs(taux)                                  # 5. écart insuffisant
    if (ecarts < seuil_ecart).any():
        return int(np.argmin(ecarts))
    return None


# --------------------------------------------------------------------------- #
# Discrétisation d'une variable
# --------------------------------------------------------------------------- #
def discretiser_variable(x, y, max_classes=3, min_defauts=8, min_part=0.05,
                         seuil_ecart_risque=0.30, monotonie=True,
                         n_feuilles_initial=None, graine=42):
    """
    Discrétise une variable quantitative : arbre CART univarié, puis fusion progressive.

    La modalité « missing » est une candidate à part entière (4.5) : conservée séparément si
    elle satisfait les critères d'effectif, sinon fusionnée avec la classe la plus proche en
    risque. Son sort est **réévalué à chaque itération** de la boucle de fusion, et les classes
    numériques sont contrôlées sur des effectifs qui incluent déjà les lignes manquantes
    lorsqu'elles y ont été rattachées : les critères de monotonie et d'écart de risque portent
    donc sur le découpage réellement final. La classe « missing » conservée séparément est
    exclue des contrôles d'adjacence, n'ayant pas de position dans l'ordre de la variable.

    Paramètres
    ----------
    x : pd.Series        variable quantitative (NA autorisés).
    y : pd.Series        cible binaire 0/1, même index.
    max_classes : int    nombre maximal de classes finales.
    min_defauts : int    minimum de défauts par classe.
    min_part : float     part minimale de la population par classe (fraction).
    seuil_ecart_risque : float   écart relatif minimal de taux de risque entre classes voisines.
    monotonie : bool     True impose un taux de risque monotone dans l'ordre de la variable.
    n_feuilles_initial : int | None   feuilles de l'arbre initial ; None = max_classes.
    graine : int         random_state de l'arbre (ne départage que des coupures équivalentes).

    Retourne
    --------
    (table, info)
        table : une ligne par classe finale — bin, borne_inf, borne_sup, libelle,
                inclut_missing, effectif, defauts, taux_defaut (%), woe, classe (1 = moins
                risquée), ic_bas et ic_haut (IC 95 % du taux, en %).
        info  : bornes, sort du missing, n_classes, iv, journal des fusions.
    """
    if not pd.api.types.is_numeric_dtype(x):
        raise TypeError(
            f"« {x.name} » est de type {x.dtype} : cette fonction attend une variable "
            "quantitative. Les dates doivent être transformées en durées, et les variables "
            "qualitatives traitées par regroupement de modalités, pas par CART.")
    y = y.astype(int)
    n, n_def, n_sains = len(y), int(y.sum()), int((y == 0).sum())
    min_lignes = int(np.ceil(min_part * n))
    bornes = _bornes_cart(x, y, n_feuilles_initial or max_classes, min_part, graine)
    journal = []

    # Boucle de fusion. Le sort du missing est redécidé à chaque tour, et les indicateurs des
    # classes numériques incluent les lignes manquantes qui y sont rattachées : les critères
    # sont donc vérifiés APRÈS fusion éventuelle du missing. La boucle termine toujours,
    # chaque itération retirant une borne.
    forcer_missing = False
    while True:
        cl, cible_missing, sort_missing = _decider_missing(
            x, y, bornes, min_defauts, min_lignes, n_def, n_sains, forcer=forcer_missing)
        num = cl >= 0
        t = _indicateurs(cl[num], y[num], n_def, n_sains)
        i = _borne_a_retirer(t, min_defauts, min_lignes, seuil_ecart_risque,
                             monotonie, max_classes)
        if i is not None and bornes:
            journal.append(f"fusion des classes {i} et {i+1} (borne {bornes[i]:.4g} retirée)"
                           + (f" — missing alors {sort_missing}" if cible_missing is not None else ""))
            bornes.pop(i)
            continue
        # Plus aucune borne à retirer. Si une classe numérique reste sous les minima alors que
        # « missing » est encore conservée séparément, la seule fusion possible est avec elle :
        # la variable se réduit alors à une classe unique et sera éliminée.
        sous_minima = bool((t["defauts"] < min_defauts).any()
                           or (t["effectif"] < min_lignes).any())
        missing_separe = cible_missing is None and bool((cl == -1).any())
        if sous_minima and missing_separe and not forcer_missing:
            forcer_missing = True
            journal.append("classe numérique sous les minima et plus aucune borne à retirer : "
                           "« missing » est fusionnée, la variable se réduit à une classe")
            continue
        break

    # Table finale
    t = _indicateurs(cl, y, n_def, n_sains).reset_index().rename(columns={"c": "bin"})
    aretes = [-INF] + list(bornes) + [INF]
    lignes = []
    for _, r in t.iterrows():
        b = int(r["bin"])
        if b == -1:
            inf, sup, lib = np.nan, np.nan, "missing"
        else:
            inf, sup = aretes[b], aretes[b + 1]
            lib = f"]{inf:.4g} ; {sup:.4g}]".replace("-inf", "-∞").replace("inf", "+∞")
            if b == cible_missing:
                lib += " ou missing"
        bas, haut = ic_poisson(r["defauts"], r["effectif"])
        lignes.append({"bin": b, "type_var": "quanti", "modalites": np.nan,
                       "borne_inf": inf, "borne_sup": sup, "libelle": lib,
                       "inclut_missing": b == cible_missing,
                       "effectif": int(r["effectif"]), "defauts": int(r["defauts"]),
                       "taux_defaut": round(r["taux"] * 100, 4), "woe": round(r["woe"], 4),
                       "ic_bas": round(float(bas) * 100, 4), "ic_haut": round(float(haut) * 100, 4)})
    table = pd.DataFrame(lignes)
    table["classe"] = table["taux_defaut"].rank(method="first").astype(int)
    iv = float(np.nansum((table["effectif"] - table["defauts"]) / n_sains * table["woe"]
                         - table["defauts"] / n_def * table["woe"]))
    info = {"bornes": list(bornes), "missing": sort_missing, "n_classes": len(table),
            "iv": round(iv, 4), "journal": journal, "missing_force": forcer_missing}
    return table.sort_values("classe").reset_index(drop=True), info


# --------------------------------------------------------------------------- #
# Discrétisation d'une variable qualitative
# --------------------------------------------------------------------------- #
def discretiser_qualitative(x, y, max_classes=3, min_defauts=8, min_part=0.03,
                            seuil_ecart_risque=0.30, regroupement=None, monotonie=None):
    """
    Regroupe les modalités d'une variable qualitative (4.5). Il n'y a pas de découpage à
    faire : les modalités SONT le découpage initial, et la discrétisation consiste à les
    fusionner jusqu'à ce que chaque groupe soit exploitable.

    Deux différences avec le cas quantitatif : aucune contrainte d'adjacence, puisque les
    modalités n'ont pas d'ordre naturel — la fusion se fait par proximité de risque, où
    qu'elles soient ; et aucune contrainte de monotonie, qui n'a pas de sens sans ordre (4.4).
    Les valeurs manquantes forment la modalité « missing », candidate comme les autres.

    `monotonie` est accepté mais ignoré : une variable nominale n'a pas d'ordre naturel, donc
    pas de monotonie à imposer (4.4). L'argument n'existe que pour qu'un même jeu de
    paramètres puisse être passé indifféremment aux deux fonctions de discrétisation.

    `regroupement` applique un regroupement expert AVANT toute fusion automatique : un dict
    {modalité brute: nom du groupe}. C'est la voie recommandée par le cours pour les
    nomenclatures à forte cardinalité (CODNAF2, CODETAJUR), où un critère métier explicite
    vaut mieux qu'une fusion au hasard des effectifs, et permet de rattacher une modalité
    jamais observée en apprentissage.

    Retourne (table, info), au même format que `discretiser_variable`.
    """
    y = y.astype(int)
    n, n_def, n_sains = len(y), int(y.sum()), int((y == 0).sum())
    min_lignes = int(np.ceil(min_part * n))
    journal = []

    brute = x.astype(object).where(x.notna(), "missing")
    if regroupement:
        groupe0 = brute.map(lambda m: regroupement.get(m, m))
        journal.append(f"regroupement expert appliqué ({len(set(regroupement.values()))} groupes)")
    else:
        groupe0 = brute
    # groupes : classe -> modalités BRUTES qu'elle contient (c'est ce qui permettra de
    # réappliquer le découpage à des données brutes) ; libelles : noms de groupes, pour l'affichage
    paires = pd.DataFrame({"brute": brute, "groupe": groupe0}).drop_duplicates()
    groupes = {g: set(sub["brute"]) for g, sub in paires.groupby("groupe", sort=False)}
    libelles = {g: {g} for g in groupes}
    appartenance = dict(zip(paires["brute"], paires["groupe"]))

    while True:
        cl = brute.map(appartenance)
        t = _indicateurs(cl, y, n_def, n_sains).sort_values("taux")
        if len(t) <= 1:
            break
        noms, taux = list(t.index), t["taux"].values
        faible = [k for k in range(len(t))
                  if t["defauts"].iloc[k] < min_defauts or t["effectif"].iloc[k] < min_lignes]
        if faible:                                   # groupe trop fin : vers le plus proche en risque
            k = faible[int(np.argmin(t["defauts"].values[faible]))]
            voisins = [j for j in range(len(t)) if j != k]
            j = voisins[int(np.argmin(np.abs(taux[voisins] - taux[k])))]
        else:
            ecarts = _ecarts_relatifs(taux)          # classes rangées par risque croissant
            if len(t) <= max_classes and not (ecarts < seuil_ecart_risque).any():
                break
            k = int(np.argmin(ecarts)); j = k + 1
        a, b = noms[k], noms[j]
        cible = a if t["effectif"].loc[a] >= t["effectif"].loc[b] else b
        autre = b if cible == a else a
        journal.append(f"fusion de « {autre} » dans « {cible} »")
        groupes[cible] |= groupes.pop(autre)
        libelles[cible] |= libelles.pop(autre)
        for m in groupes[cible]:
            appartenance[m] = cible

    cl = brute.map(appartenance)
    t = _indicateurs(cl, y, n_def, n_sains).reset_index().rename(columns={"c": "groupe"})
    lignes = []
    for i, (_, r) in enumerate(t.iterrows()):
        mods = sorted(str(m) for m in groupes[r["groupe"]])      # modalités brutes
        noms = sorted(str(g) for g in libelles[r["groupe"]])     # noms de groupes
        bas, haut = ic_poisson(r["defauts"], r["effectif"])
        lignes.append({"bin": i, "type_var": "quali",
                       "modalites": " | ".join(mods), "borne_inf": np.nan, "borne_sup": np.nan,
                       "libelle": " | ".join(noms) if len(noms) <= 4
                                  else f"{' | '.join(noms[:3])} | … ({len(noms)} groupes)",
                       "inclut_missing": "missing" in mods,
                       "effectif": int(r["effectif"]), "defauts": int(r["defauts"]),
                       "taux_defaut": round(r["taux"] * 100, 4), "woe": round(r["woe"], 4),
                       "ic_bas": round(float(bas) * 100, 4), "ic_haut": round(float(haut) * 100, 4)})
    table = pd.DataFrame(lignes)
    table["classe"] = table["taux_defaut"].rank(method="first").astype(int)
    iv = float(np.nansum((table["effectif"] - table["defauts"]) / n_sains * table["woe"]
                         - table["defauts"] / n_def * table["woe"]))
    sort_missing = ("absente" if not x.isna().any() else
                    next((("séparée" if r["modalites"] == "missing"
                           else f"fusionnée dans « {r['libelle']} »")
                          for _, r in table.iterrows() if r["inclut_missing"]), "absente"))
    info = {"bornes": [], "missing": sort_missing, "n_classes": len(table),
            "iv": round(iv, 4), "journal": journal, "missing_force": False,
            "groupes": {k: sorted(str(m) for m in v) for k, v in groupes.items()}}
    return table.sort_values("classe").reset_index(drop=True), info


# --------------------------------------------------------------------------- #
# Discrétisation de toutes les variables
# --------------------------------------------------------------------------- #
def discretiser(train, variables, cible, variables_qualitatives=(),
                regroupements=None, **kwargs):
    """
    Discrétise un ensemble de variables et empile les résultats dans une table unique.

    Chaque variable est aiguillée automatiquement : `discretiser_variable` (découpage par
    arbre CART) pour les quantitatives, `discretiser_qualitative` (regroupement de modalités)
    pour les nominales. Une variable est traitée comme nominale si elle figure dans
    `variables_qualitatives` ou si son type n'est pas numérique. Les colonnes de dates sont
    écartées : une date doit d'abord être convertie en durée relative à la date d'observation,
    faute de quoi le découpage séparerait des périodes du calendrier et non des niveaux de
    risque.

    `train` n'est jamais modifié. Une variable qui échoue n'interrompt pas le lot : son erreur
    est consignée dans le résumé.

    Paramètres
    ----------
    train : pd.DataFrame
        Échantillon d'apprentissage, et lui seul. Les bornes et les regroupements y sont
        estimés, puis s'appliquent au test et à l'OOT via `appliquer_decoupage`, sans
        recalcul.
    variables : Iterable[str]
        Noms des variables à discrétiser. Un nom absent de `train` est signalé dans le
        résumé plutôt que de provoquer une erreur.
    cible : str
        Nom de la colonne cible binaire (0/1) dans `train`.
    variables_qualitatives : Iterable[str], optionnel
        Variables à traiter comme nominales bien qu'elles soient codées en numérique : codes
        CSP, catégorie juridique, codes marché, indicateurs. Sans cette liste, un code
        numérique serait découpé par arbre comme s'il s'agissait d'une quantité ordonnée, ce
        qui n'a pas de sens.
    regroupements : dict[str, dict], optionnel
        Regroupements experts appliqués AVANT toute fusion automatique, sous la forme
        {variable: {modalité brute: nom du groupe}}. Indispensable au-delà de quelques
        modalités : la fusion automatique cherche la meilleure partition parmi un nombre
        considérable de possibilités et finit par en trouver une qui sépare bien les défauts
        même quand la variable n'a aucun lien avec le risque. Le regroupement expert réduit
        la cardinalité sans consulter la cible, ce qui limite cet espace de recherche. Les
        clés doivent être du même type que les modalités : des entiers pour un code converti
        en Int64, et non des chaînes, sans quoi le regroupement est silencieusement ignoré.
    **kwargs
        Transmis tels quels aux deux fonctions de discrétisation : `max_classes`,
        `min_defauts`, `min_part`, `seuil_ecart_risque`, `monotonie` (ignoré pour les
        nominales), plus `n_feuilles_initial` et `graine` pour les quantitatives. Leur
        description figure dans `discretiser_variable`.

    Retourne
    --------
    (table_decoupage, resume) : tuple[pd.DataFrame, pd.DataFrame]

    table_decoupage : une ligne par classe, toutes les variables retenues empilées.
        `variable`         nom de la variable ;
        `classe`           rang de risque, 1 = classe la moins risquée (4.6) ;
        `bin`              index de l'intervalle ou du groupe, -1 pour « missing » isolée ;
        `type_var`         « quanti » ou « quali » ;
        `libelle`          intervalle ou liste des modalités, lisible ;
        `modalites`        modalités brutes réunies dans la classe (qualitatives) ;
        `borne_inf`, `borne_sup`  bornes de l'intervalle, ±inf aux extrémités (quantitatives) ;
        `inclut_missing`   True si les valeurs manquantes ont été rattachées à cette classe ;
        `effectif`, `defauts`     comptages bruts sur le train ;
        `taux_defaut`      en pourcentage ;
        `ic_bas`, `ic_haut`  intervalle de confiance à 95 % du taux (Poisson exact), en % ;
        `woe`              Weight of Evidence, convention ln(%bons / %mauvais) du 4.3.
        C'est l'objet à figer : il contient tout ce qu'il faut pour réappliquer le découpage.

    resume : une ligne par variable soumise, triée par IV décroissante.
        `variable`, `n_classes`, `iv`, `n_fusions`, `missing` (absente, séparée, ou fusionnée
        avec telle classe), et `statut` parmi :
          « retenue » ;
          « éliminée (une seule classe) » : aucun découpage ne respecte les critères ;
          « éliminée (classe résiduelle sous les minima) » : la dernière classe numérique
            restait trop faible et « missing » a dû lui être fusionnée ;
          « ignorée : type ... », « ignorée : date, à convertir en durée »,
          « absente de la table », « erreur : ... ».
        Les variables non retenues n'apparaissent pas dans `table_decoupage`.

    Remarques
    ---------
    - L'IV du résumé fournit l'ordre d'examen des variables (5.5), mais ne prouve rien : à
      faible nombre de défauts, elle est gonflée par la procédure de découpage elle-même, et
      d'autant plus que la cardinalité est élevée. La confronter à `iv_sous_permutation`.
    - Le découpage obtenu se contrôle avec `valider_decoupage`, se visualise avec
      `tracer_decoupage` et s'éprouve avec `stabilite_decoupage`.
    """
    morceaux, resume = [], []
    for v in variables:
        if v not in train.columns:
            resume.append({"variable": v, "statut": "absente de la table"})
            continue
        est_quali = (v in set(variables_qualitatives)
                     or not pd.api.types.is_numeric_dtype(train[v]))
        if est_quali and pd.api.types.is_datetime64_any_dtype(train[v]):
            resume.append({"variable": v, "statut": "ignorée : date, à convertir en durée"})
            continue
        try:
            if est_quali:
                table, info = discretiser_qualitative(
                    train[v], train[cible],
                    regroupement=(regroupements or {}).get(v), **kwargs)
            else:
                table, info = discretiser_variable(train[v], train[cible], **kwargs)
        except Exception as e:                      # une variable ne doit pas arrêter le lot
            resume.append({"variable": v, "statut": f"erreur : {type(e).__name__} — {e}"})
            continue
        eliminee = info["n_classes"] <= 1
        resume.append({"variable": v,
                       "statut": ("éliminée (classe résiduelle sous les minima)"
                                  if eliminee and info.get("missing_force")
                                  else "éliminée (une seule classe)" if eliminee else "retenue"),
                       "n_classes": info["n_classes"], "iv": info["iv"],
                       "missing": info["missing"], "n_fusions": len(info["journal"])})
        if not eliminee:
            morceaux.append(table.assign(variable=v))
    colonnes = ["variable", "classe", "bin", "type_var", "libelle", "modalites",
                "borne_inf", "borne_sup", "inclut_missing", "effectif", "defauts",
                "taux_defaut", "ic_bas", "ic_haut", "woe"]
    table_decoupage = (pd.concat(morceaux, ignore_index=True)[colonnes]
                       if morceaux else pd.DataFrame(columns=colonnes))
    resume = pd.DataFrame(resume)
    if "iv" in resume:
        resume = resume.sort_values("iv", ascending=False, na_position="last")
    return table_decoupage, resume.reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Application du découpage figé
# --------------------------------------------------------------------------- #
def appliquer_decoupage(df, table_decoupage, sortie="woe", na_imprevu=None, verbeux=True):
    """
    Applique un découpage déjà figé. Ne recalcule AUCUNE borne et n'utilise pas la cible :
    utilisable sur le test, l'OOT et en production.

    sortie : "woe", "classe" ou "les_deux".
    na_imprevu : None | int
        Valeur manquante rencontrée pour une variable qui n'en avait aucune dans le train :
        aucune classe ne lui correspond. None laisse un NA en sortie ; un entier donne le
        `bin` de rattachement, décidé et documenté à l'avance.
    verbeux : signale les variables absentes et les valeurs manquantes imprévues.
    """
    res, alertes = {}, []
    for v, t in table_decoupage.groupby("variable", sort=False):
        if v not in df.columns:
            alertes.append(f"{v} : absente de la table, colonne non produite")
            continue
        if str(t["type_var"].iloc[0] if "type_var" in t else "quanti") == "quali":
            corr = {m: int(b) for b, mods in zip(t["bin"], t["modalites"])
                    for m in str(mods).split(" | ")}
            bin_missing = next((int(b) for b, m in zip(t["bin"], t["inclut_missing"]) if m), None)
            brut = df[v].astype(object).where(df[v].notna(), "missing").map(str)
            inconnues = sorted(set(brut.unique()) - set(corr))
            if inconnues:
                alertes.append(f"{v} : modalité(s) jamais vue(s) {inconnues} -> "
                               + ("« missing »" if bin_missing is not None else "NA"))
            b = brut.map(corr).astype("Float64")
            if bin_missing is not None:
                b = b.fillna(float(bin_missing))
            b = b.astype("Int64")
            if sortie in ("woe", "les_deux"):
                res[f"woe_{v}"] = b.map(dict(zip(t["bin"], t["woe"]))).astype("Float64")
            if sortie in ("classe", "les_deux"):
                res[f"classe_{v}"] = b.map(dict(zip(t["bin"], t["classe"]))).astype("Int64")
            continue
        t_num = t[t["bin"] >= 0].sort_values("bin")
        aretes = [-INF] + [b for b in t_num["borne_sup"] if np.isfinite(b)] + [INF]
        bins = pd.cut(df[v], aretes, labels=False, right=True).astype("Float64")
        rattache = t_num.loc[t_num["inclut_missing"], "bin"]
        manquant = t[t["bin"] == -1]
        if len(rattache):                                       # missing fusionné
            bins = bins.fillna(float(rattache.iloc[0]))
        elif len(manquant):                                     # missing séparé
            bins = bins.fillna(-1.0)
        elif df[v].isna().any():                                # missing imprévu
            n_imp = int(df[v].isna().sum())
            if na_imprevu is None:
                alertes.append(f"{v} : {n_imp} valeur(s) manquante(s) imprévue(s), sortie NA")
            else:
                bins = bins.fillna(float(na_imprevu))
                alertes.append(f"{v} : {n_imp} valeur(s) manquante(s) imprévue(s) "
                               f"rattachée(s) au bin {na_imprevu}")
        corr_woe = dict(zip(t_num["bin"], t_num["woe"]))
        corr_cls = dict(zip(t_num["bin"], t_num["classe"]))
        if len(manquant):
            corr_woe[-1], corr_cls[-1] = manquant["woe"].iloc[0], manquant["classe"].iloc[0]
        b = bins.astype("Int64")
        if sortie in ("woe", "les_deux"):
            res[f"woe_{v}"] = b.map(corr_woe).astype("Float64")
        if sortie in ("classe", "les_deux"):
            res[f"classe_{v}"] = b.map(corr_cls).astype("Int64")
    if verbeux and alertes:
        print("Alertes lors de l'application du découpage :")
        for a in alertes:
            print("  -", a)
    return pd.DataFrame(res, index=df.index)


# --------------------------------------------------------------------------- #
# Contrôle a posteriori
# --------------------------------------------------------------------------- #
def valider_decoupage(table_decoupage, min_defauts=8, min_part=0.05,
                      seuil_ecart_risque=0.30, monotonie=True):
    """
    Contrôle, variable par variable, le découpage tel qu'il sera utilisé.

    Vérifie sur les classes finales (missing déjà rattaché si c'est le cas) : effectif et
    nombre de défauts minimaux, monotonie du risque dans l'ordre de la variable, écart relatif
    minimal entre classes voisines, et recouvrement des intervalles de confiance à 95 % des
    taux de deux classes consécutives. Le recouvrement n'est pas un critère du cours : il
    signale les découpages que les données ne permettent pas d'établir, situation attendue à
    faible nombre de défauts. La classe « missing » conservée séparément est exclue des
    contrôles d'adjacence.

    Retourne une ligne par variable, avec un verdict : "conforme", "conforme (IC recouvrants)"
    ou "à revoir" suivi du critère en cause.
    """
    lignes = []
    for v, t in table_decoupage.groupby("variable", sort=False):
        n = int(t["effectif"].sum())
        quali = str(t["type_var"].iloc[0] if "type_var" in t else "quanti") == "quali"
        num = t.sort_values("taux_defaut") if quali else t[t["bin"] >= 0].sort_values("bin")
        taux = num["taux_defaut"].values
        ecarts = _ecarts_relatifs(taux) if len(num) > 1 else np.array([INF])
        rupture = (monotonie and not quali and len(num) > 2
                   and bool((np.sign(np.diff(taux)) != _sens(taux)).any()))
        rec = [f"{num['libelle'].iloc[k]} / {num['libelle'].iloc[k+1]}"
               for k in range(len(num) - 1)
               if num["ic_haut"].iloc[k] >= num["ic_bas"].iloc[k + 1]
               and num["ic_haut"].iloc[k + 1] >= num["ic_bas"].iloc[k]]
        manques = []
        if t["defauts"].min() < min_defauts:
            manques.append(f"défauts < {min_defauts}")
        if t["effectif"].min() < np.ceil(min_part * n):
            manques.append(f"effectif < {min_part:.0%}")
        if rupture:
            manques.append("monotonie rompue")
        if len(num) > 1 and ecarts.min() < seuil_ecart_risque:
            manques.append(f"écart de risque < {seuil_ecart_risque:.0%}")
        verdict = ("à revoir : " + ", ".join(manques) if manques
                   else "conforme (IC recouvrants)" if rec else "conforme")
        lignes.append({"variable": v, "n_classes": len(t),
                       "min_defauts": int(t["defauts"].min()),
                       "min_effectif": int(t["effectif"].min()),
                       "min_part_%": round(t["effectif"].min() / n * 100, 2),
                       "monotone": not rupture,
                       "ecart_min_%": None if not np.isfinite(ecarts.min())
                       else round(float(ecarts.min()) * 100, 1),
                       "n_paires_IC_recouvrants": len(rec),
                       "paires_IC_recouvrants": " | ".join(rec),
                       "verdict": verdict})
    return pd.DataFrame(lignes)


# --------------------------------------------------------------------------- #
# Graphique
# --------------------------------------------------------------------------- #
def tracer_decoupage(table_decoupage, variables=None, par_ligne=2, hauteur=3.4,
                     couleur_barres="#E2E8F0", couleur_taux="#E11D48", largeur_barres=0.40):
    """
    Un graphique par variable : barres = part de population de chaque classe,
    points et barres d'erreur = taux de défaut avec son IC 95 % (Poisson exact).

    Les classes sont disposées dans l'ordre de la variable — c'est dans cet ordre que se lit
    la monotonie (4.4) — et chaque étiquette rappelle le numéro de classe par niveau de
    risque (1 = moins risquée), qui peut donc aller de droite à gauche. « missing » est un
    point isolé, séparé par un pointillé : n'ayant pas de position dans l'ordre de la
    variable, elle n'est pas reliée à la courbe (4.5).
    """
    import matplotlib.pyplot as plt

    variables = list(variables) if variables is not None else \
        list(dict.fromkeys(table_decoupage["variable"]))
    if not variables:
        raise ValueError("aucune variable à tracer")
    nb = len(variables)
    lignes = int(np.ceil(nb / par_ligne))
    fig, axes = plt.subplots(lignes, par_ligne, figsize=(7.2 * par_ligne, hauteur * lignes))
    axes = np.atleast_1d(axes).ravel()

    for ax, v in zip(axes, variables):
        t = table_decoupage[table_decoupage["variable"] == v].copy()
        t["ordre"] = t["bin"].replace(-1, 10**6)                 # missing en dernier
        t = t.sort_values("ordre")
        n = t["effectif"].sum()
        pos = np.arange(len(t))
        ax.bar(pos, t["effectif"] / n * 100, color=couleur_barres, edgecolor="#CBD5E1",
               linewidth=.8, width=largeur_barres, zorder=1)
        ax.set_ylabel("part de population (%)")
        ax.set_ylim(0, max(100, (t["effectif"] / n * 100).max() * 1.25))
        ax.set_xlim(-.6, len(t) - .4)

        ax2 = ax.twinx()
        err = np.vstack([t["taux_defaut"] - t["ic_bas"], t["ic_haut"] - t["taux_defaut"]])
        est_num = (t["bin"] >= 0).values
        ax2.errorbar(pos[est_num], t["taux_defaut"].values[est_num], yerr=err[:, est_num],
                     fmt="o-", color=couleur_taux, capsize=4, lw=1.6, zorder=3)
        if (~est_num).any():
            ax2.errorbar(pos[~est_num], t["taux_defaut"].values[~est_num], yerr=err[:, ~est_num],
                         fmt="s", color=couleur_taux, capsize=4, markerfacecolor="white", zorder=3)
            ax.axvline(pos[~est_num][0] - .5, color="#94A3B8", ls=":", lw=1, zorder=0)
        ax2.set_ylabel("taux de défaut (%)", color=couleur_taux)
        ax2.tick_params(axis="y", colors=couleur_taux)
        ax2.set_ylim(0, max(t["ic_haut"].max() * 1.15, 1e-6))

        ax.set_xticks(pos)
        ax.set_xticklabels([f"{l}\ncl. {c} — {d} déf."
                            for l, c, d in zip(t["libelle"], t["classe"], t["defauts"])],
                           fontsize=8)
        ax.set_title(v, fontsize=10, loc="left")
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=.25)
    for ax in axes[nb:]:
        ax.axis("off")
    fig.tight_layout()
    plt.show()


# --------------------------------------------------------------------------- #
# Stabilité par bootstrap
# --------------------------------------------------------------------------- #
def stabilite_decoupage(train, variables, cible, B=200, graine=42, **kwargs):
    """
    Bootstrap stratifié : le découpage tiendrait-il sur un autre tirage du même portefeuille ?

    Chaque réplicat est tiré AVEC REMISE, à nombre de défauts et de sains constants, donc à
    taux de défaut identique au train. Le découpage y est reconstruit à l'identique, sans
    aucun ajustement. On compare au découpage de référence obtenu sur le train entier.

    Ce contrôle répond au risque de bruit d'échantillonnage, prépondérant à faible nombre de
    défauts. Il ne répond PAS au risque de dérive de population dans le temps, qui demande
    l'échantillon hors temps (OOT).

    Coût : B ajustements d'arbre par variable. À réserver aux variables candidates retenues,
    pas aux 300 variables initiales.

    Retourne (resume, bornes) :
      - resume : par variable, n_classes de référence, part des réplicats qui le reproduisent,
        et répartition des n_classes observés ;
      - bornes : par variable et par borne, valeur de référence et dispersion
        (médiane, p5, p95) sur les réplicats de même nombre de classes.
    """
    rng = np.random.default_rng(graine)
    y = train[cible].astype(int)
    idx_def = np.flatnonzero(y.values == 1)
    idx_sain = np.flatnonzero(y.values == 0)

    reference = {}
    for v in variables:
        _, info = discretiser_variable(train[v], y, **kwargs)
        reference[v] = info

    tirages = [np.concatenate([rng.choice(idx_def, idx_def.size, replace=True),
                               rng.choice(idx_sain, idx_sain.size, replace=True)])
               for _ in range(B)]

    obtenus = {v: [] for v in variables}
    for pos in tirages:
        rep = train.iloc[pos]
        y_rep = rep[cible].astype(int)
        for v in variables:
            _, info = discretiser_variable(rep[v], y_rep, **kwargs)
            obtenus[v].append(info)

    resume, lignes_bornes = [], []
    for v in variables:
        nref = reference[v]["n_classes"]
        ns = np.array([o["n_classes"] for o in obtenus[v]])
        resume.append({"variable": v, "n_classes_ref": nref,
                       "%_replicats_meme_n_classes": round((ns == nref).mean() * 100, 1),
                       "n_classes_median": int(np.median(ns)),
                       "repartition_n_classes": dict(zip(*np.unique(ns, return_counts=True)))})
        mem = [o["bornes"] for o in obtenus[v] if o["n_classes"] == nref]
        for j, bref in enumerate(reference[v]["bornes"]):
            vals = np.array([b[j] for b in mem if len(b) > j], dtype=float)
            lignes_bornes.append({
                "variable": v, "borne": j, "ref": round(bref, 4),
                "n_replicats": vals.size,
                "mediane": None if not vals.size else round(float(np.median(vals)), 4),
                "p5": None if not vals.size else round(float(np.percentile(vals, 5)), 4),
                "p95": None if not vals.size else round(float(np.percentile(vals, 95)), 4)})
    return pd.DataFrame(resume), pd.DataFrame(lignes_bornes)


# --------------------------------------------------------------------------- #
# Redondance entre variables
# --------------------------------------------------------------------------- #
def groupes_redondants(train, variables, resume=None, seuil=0.90, methode="spearman",
                       groupes_metier=None):
    """
    Regroupe les variables quantitatives redondantes et désigne un représentant par groupe.

    Deux sources de redondance sont traitées :
      - `groupes_metier` : regroupements déclarés à la main d'après le dictionnaire
        (un dict {nom du groupe: [variables]}), pour les familles qu'on sait être des vues
        d'une même grandeur — soldes, agrégats trimestriels, suffixes _min/_max/_med,
        fenêtres Dfo_max_Mm*. Ces groupes sont formés même si la corrélation est modérée ;
      - la corrélation : parmi les variables restantes, celles dont |corrélation| >= `seuil`
        sont réunies (corrélation de rang par défaut, robuste aux relations non linéaires,
        NA exclus par paires).

    Le représentant est la variable d'IV la plus élevée du groupe (le classement du 5.5),
    les NA départageant à IV égale. Ce choix est une PROPOSITION : le tableau liste tout le
    groupe avec les IV, pour que le choix final se fasse au regard du sens métier.

    Retourne (groupes, a_ecarter) :
      - groupes : une ligne par groupe — représentant, son IV, les variables écartées avec
        leur IV, l'origine du groupe et la corrélation minimale ;
      - a_ecarter : la liste à plat des variables écartées.
    """
    iv = ({} if resume is None else
          dict(zip(resume["variable"], resume.get("iv", pd.Series(dtype=float)))))
    dispo = [v for v in variables if v in train.columns
             and pd.api.types.is_numeric_dtype(train[v]) and train[v].nunique() > 1]

    def _representant(groupe):
        return max(groupe, key=lambda v: (iv.get(v, float("nan")) if pd.notna(iv.get(v, np.nan))
                                          else -1, -train[v].isna().mean()))

    lignes, deja = [], set()
    for nom, membres in (groupes_metier or {}).items():
        membres = [v for v in membres if v in dispo and v not in deja]
        if len(membres) < 2:
            deja.update(membres)
            continue
        rep = _representant(membres)
        ecartees = [v for v in membres if v != rep]
        corr = train[membres].corr(method=methode).abs()
        lignes.append({"groupe": nom, "origine": "métier", "représentant": rep,
                       "iv_représentant": iv.get(rep), "n_écartées": len(ecartees),
                       "écartées": ecartees,
                       "iv_écartées": [iv.get(v) for v in ecartees],
                       "corrélation_min": round(float(corr.values[corr.values < 1].min()), 3)
                       if corr.values[corr.values < 1].size else None})
        deja.update(membres)

    reste = [v for v in dispo if v not in deja]
    if reste:
        corr = train[reste].corr(method=methode).abs()
        ordre = sorted(reste, key=lambda v: -(iv.get(v) if pd.notna(iv.get(v, np.nan)) else -1))
        vus = set()
        for c in ordre:
            if c in vus:
                continue
            lies = [v for v in ordre if v != c and v not in vus and corr.loc[c, v] >= seuil]
            vus.add(c); vus.update(lies)
            if lies:
                lignes.append({"groupe": f"corr_{c}", "origine": "corrélation",
                               "représentant": c, "iv_représentant": iv.get(c),
                               "n_écartées": len(lies), "écartées": lies,
                               "iv_écartées": [iv.get(v) for v in lies],
                               "corrélation_min": round(float(corr.loc[c, lies].min()), 3)})

    groupes = pd.DataFrame(lignes, columns=["groupe", "origine", "représentant",
                                            "iv_représentant", "n_écartées", "écartées",
                                            "iv_écartées", "corrélation_min"])
    a_ecarter = sorted({v for ligne in lignes for v in ligne["écartées"]})
    return groupes, a_ecarter


def familles_par_suffixe(variables, suffixes=("_min", "_max", "_med")):
    """
    Construit des `groupes_metier` à partir des suffixes du dictionnaire : les variables
    `BASE`, `BASE_min`, `BASE_max`, `BASE_med` décrivent la même grandeur mesurée sur les
    clients d'une même observation, et sont donc redondantes par construction.
    """
    racine = {}
    for v in variables:
        base = next((v[: -len(s)] for s in suffixes if v.endswith(s)), v)
        racine.setdefault(base, []).append(v)
    return {b: m for b, m in racine.items() if len(m) > 1}


# --------------------------------------------------------------------------- #
# Inventaire préalable des variables qualitatives
# --------------------------------------------------------------------------- #
def inventaire_qualitatives(train, variables, cible, seuil_rare=0.05, max_modalites_detail=30):
    """
    Dresse l'état des lieux des variables qualitatives AVANT tout regroupement.

    C'est la matière nécessaire pour décider des regroupements experts : combien de modalités,
    lesquelles sont rares, lesquelles ne portent aucun défaut, et comment le risque se répartit.
    La fonction ne décide rien et ne modifie rien.

    Retourne (resume, detail) :
      - resume : une ligne par variable, avec une recommandation sur la marche à suivre ;
      - detail : une ligne par modalité (effectif, part, défauts, taux, WoE), limitée aux
        variables comptant au plus `max_modalites_detail` modalités, les nomenclatures plus
        larges devant d'abord passer par un regroupement expert.

    `seuil_rare` : part de la population en deçà de laquelle une modalité est dite rare (4.5).
    """
    y = train[cible].astype(int)
    n, n_def, n_sains = len(y), int(y.sum()), int((y == 0).sum())
    lignes_resume, lignes_detail = [], []

    for v in variables:
        if v not in train.columns:
            lignes_resume.append({"variable": v, "recommandation": "absente de la table"})
            continue
        brut = train[v].astype(object).where(train[v].notna(), "missing")
        t = _indicateurs(brut, y, n_def, n_sains).sort_values("taux", ascending=False)
        t["part"] = t["effectif"] / n
        rares = t["part"] < seuil_rare
        sans_def = t["defauts"] == 0
        nm = len(t)
        if nm > max_modalites_detail:
            reco = "regroupement expert requis (nomenclature)"
        elif nm <= 2:
            reco = "binaire : rien à découper, vérifier le minimum de défauts"
        elif t["part"].max() >= 0.95:
            reco = "quasi-constante : vérifier avant de la garder"
        elif rares.sum() >= nm - 1:
            reco = "regroupement expert conseillé (presque toutes les modalités rares)"
        else:
            reco = "fusion automatique suffisante"
        lignes_resume.append({
            "variable": v, "n_modalites": nm,
            "%_NA": round(train[v].isna().mean() * 100, 2),
            "modalite_dominante": str(t["part"].idxmax()),
            "%_dominante": round(t["part"].max() * 100, 2),
            "n_rares": int(rares.sum()),
            "part_rares_%": round(t.loc[rares, "part"].sum() * 100, 2),
            "n_sans_defaut": int(sans_def.sum()),
            "defauts_hors_rares": int(t.loc[~rares, "defauts"].sum()),
            "recommandation": reco})
        if nm <= max_modalites_detail:
            for m, r in t.iterrows():
                lignes_detail.append({
                    "variable": v, "modalite": str(m), "effectif": int(r["effectif"]),
                    "part_%": round(r["part"] * 100, 2), "defauts": int(r["defauts"]),
                    "taux_defaut_%": round(r["taux"] * 100, 4),
                    "woe": None if pd.isna(r["woe"]) else round(r["woe"], 4),
                    "rare": bool(r["part"] < seuil_rare), "sans_defaut": bool(r["defauts"] == 0)})
    return pd.DataFrame(lignes_resume), pd.DataFrame(lignes_detail)


# Sections de la NAF rév. 2 : division (2 premiers caractères du code APE) -> section.
_SECTIONS_NAF = [
    ("A", "agriculture, sylviculture, pêche", range(1, 4)),
    ("B", "industries extractives", range(5, 10)),
    ("C", "industrie manufacturière", range(10, 34)),
    ("D", "électricité, gaz", range(35, 36)),
    ("E", "eau, déchets, dépollution", range(36, 40)),
    ("F", "construction", range(41, 44)),
    ("G", "commerce, réparation automobile", range(45, 48)),
    ("H", "transports et entreposage", range(49, 54)),
    ("I", "hébergement et restauration", range(55, 57)),
    ("J", "information et communication", range(58, 64)),
    ("K", "activités financières et d'assurance", range(64, 67)),
    ("L", "activités immobilières", range(68, 69)),
    ("M", "activités spécialisées, scientifiques, techniques", range(69, 76)),
    ("N", "services administratifs et de soutien", range(77, 83)),
    ("O", "administration publique", range(84, 85)),
    ("P", "enseignement", range(85, 86)),
    ("Q", "santé humaine et action sociale", range(86, 89)),
    ("R", "arts, spectacles, activités récréatives", range(90, 94)),
    ("S", "autres activités de services", range(94, 97)),
    ("T", "ménages employeurs", range(97, 99)),
    ("U", "activités extra-territoriales", range(99, 100)),
]


def section_naf(code, avec_libelle=True):
    """
    Section de la NAF rév. 2 d'un code APE (« 6201Z », « 62.01Z » ou la division « 62 »).

    Regroupement officiel en 21 sections : c'est le regroupement expert de départ pour
    CODNAF2, fondé sur la nomenclature elle-même et non sur les effectifs observés, donc
    applicable à un code jamais rencontré en apprentissage (4.2). Il reste généralement trop
    fin pour un faible nombre de défauts : la fusion automatique prend le relais ensuite, ou
    un regroupement plus grossier est décidé avec le métier.
    """
    if code is None or (isinstance(code, float) and np.isnan(code)):
        return "missing"
    chiffres = "".join(c for c in str(code) if c.isdigit())[:2]
    if not chiffres:
        return "inconnu"
    div = int(chiffres)
    for lettre, libelle, divisions in _SECTIONS_NAF:
        if div in divisions:
            return f"{lettre} — {libelle}" if avec_libelle else lettre
    return "inconnu"


# --------------------------------------------------------------------------- #
# Test de permutation : l'IV observée sort-elle du hasard ?
# --------------------------------------------------------------------------- #
def iv_sous_permutation(train, variables, cible, B=50, graine=42,
                        variables_qualitatives=(), regroupements=None, **kwargs):
    """
    Compare l'IV observée de chaque variable à celle que produit la MÊME procédure de
    découpage appliquée à une cible permutée au hasard.

    Pourquoi c'est nécessaire. Le découpage utilise la cible : il cherche les coupures ou les
    regroupements qui séparent le mieux les défauts. À faible nombre d'événements, il y
    parvient même quand la variable n'a aucun lien avec le risque, et l'IV qui en résulte est
    alors un artefact de la procédure, non une propriété de la variable. Le phénomène croît
    avec la cardinalité, comme le signale le cours en 4.3 sur la sur-segmentation.

    Ni le contrôle des critères ni le bootstrap ne détectent cela : le premier vérifie des
    règles que l'artefact respecte, le second rejoue la même procédure sur les mêmes lignes et
    retrouve le même artefact. Seule la permutation casse le lien avec la cible et fournit la
    référence : l'IV que cette procédure produit quand il n'y a, par construction, rien à
    trouver.

    Coût : B découpages par variable. À réserver aux variables candidates.

    Retourne une ligne par variable : IV observée, médiane et 95e centile des IV sous
    permutation, et `p_hasard` = part des permutations atteignant l'IV observée. Une
    `p_hasard` élevée signifie que l'IV observée est ce que le hasard produit couramment.
    """
    rng = np.random.default_rng(graine)
    y = train[cible].astype(int)
    quali = set(variables_qualitatives)

    def _iv(v, cible_serie):
        if v in quali or not pd.api.types.is_numeric_dtype(train[v]):
            _, i = discretiser_qualitative(train[v], cible_serie,
                                           regroupement=(regroupements or {}).get(v), **kwargs)
        else:
            _, i = discretiser_variable(train[v], cible_serie, **kwargs)
        return i["iv"], i["n_classes"]

    lignes = []
    for v in variables:
        if v not in train.columns:
            continue
        try:
            obs, nc = _iv(v, y)
            nulls = np.array([_iv(v, pd.Series(rng.permutation(y.values), index=train.index))[0]
                              for _ in range(B)])
        except Exception as e:
            lignes.append({"variable": v, "verdict": f"erreur : {type(e).__name__}"})
            continue
        p = float((nulls >= obs).mean())
        lignes.append({"variable": v, "n_classes": nc, "iv_observee": round(obs, 4),
                       "iv_hasard_mediane": round(float(np.median(nulls)), 4),
                       "iv_hasard_p95": round(float(np.percentile(nulls, 95)), 4),
                       "p_hasard": round(p, 3),
                       "verdict": ("indiscernable du hasard" if p > 0.20
                                   else "à confirmer" if p > 0.05 else "se détache du hasard")})
    return pd.DataFrame(lignes).sort_values("p_hasard").reset_index(drop=True)