from __future__ import annotations

import re
from typing import Callable, Iterable, Optional

import numpy as np
import pandas as pd
from IPython.display import HTML, display
from itables import show
import matplotlib.pyplot as plt


#fonction d'affichage des tableaux
# Thème sombre façon VS Code / pandas : fond noir, texte blanc
_CSS = """
<style>
/* ---------- Fond sombre forcé sur tout le conteneur DataTables ---------- */
.dt-container,
.dt-container .dt-layout-row,
.dt-container .dt-layout-cell,
.dt-container .dt-scroll,
.dt-container .dt-scroll-head,
.dt-container .dt-scroll-headInner,
.dt-container .dt-scroll-body,
.dt-container .dt-scroll-foot {
    background:#181818 !important;
}
.dt-container { color:#e6e6e6 !important; padding:8px !important; border-radius:6px;
                font-family:Segoe UI, Roboto, Arial, sans-serif; }
.dt-container * { color:#e6e6e6; }
.dt-container .dt-search label, .dt-container .dt-length label,
.dt-container .dt-info { color:#e6e6e6 !important; }

/* ---------- Parents ajoutés par Jupyter / VS Code autour de la sortie ---------- */
div:has(> .dt-container), div:has(> div > .dt-container),
.output_html:has(.dt-container), .jp-RenderedHTMLCommon:has(.dt-container) {
    background:#181818 !important;
}

/* ---------- Tableau ---------- */
table.dataTable { font-size:13px; border-collapse:collapse !important; background:#181818 !important; }

/* En-tête : même fond que le tableau, texte blanc en gras */
table.dataTable thead th { background:#181818 !important; color:#ffffff !important;
                           font-weight:700; border-bottom:1px solid #3a3a3a !important; }
table.dataTable thead th * { color:#ffffff !important; }

/* Lignes alternées sombres, comme pandas */
table.dataTable tbody td { padding:6px 10px !important; border-bottom:none !important; }
table.dataTable tbody tr:nth-child(odd)  > * { background:#1f1f1f !important; box-shadow:none !important; }
table.dataTable tbody tr:nth-child(even) > * { background:#181818 !important; box-shadow:none !important; }
table.dataTable tbody tr:hover > *          { background:#2d3a4a !important; }

/* Titre (paramètre titre=) */
table.dataTable caption { caption-side:top; text-align:left; font-weight:700;
                          font-size:15px; padding:4px 0 8px 0; color:#ffffff !important; }

/* ---------- Recherche, sélecteur de lignes, boutons, pagination ---------- */
.dt-container .dt-search input, .dt-container .dt-length select {
    background:#1f1f1f !important; color:#e6e6e6 !important; border:1px solid #555 !important; }
.dt-container .dt-button {
    background:#2a2a2a !important; color:#e6e6e6 !important; border:1px solid #555 !important; }
.dt-container .dt-button:hover { background:#3a3a3a !important; }
.dt-container .dt-paging .dt-paging-button { color:#e6e6e6 !important; }
.dt-container .dt-paging .dt-paging-button.current,
.dt-container .dt-paging .dt-paging-button:hover {
    background:#3a3a3a !important; color:#ffffff !important; border:1px solid #555 !important; }
.dt-container .dt-paging .dt-paging-button.disabled { color:#666 !important; }

/* Menu déroulant "Column visibility" */
div.dt-button-collection { background:#1f1f1f !important; border:1px solid #555 !important; }
div.dt-button-collection .dt-button { background:#1f1f1f !important; }
div.dt-button-collection .dt-button.dt-button-active { background:#2d3a4a !important; }
</style>
"""


def afficher_tableau(df, titre=None, lignes=15, index=False, decimales=2,
             max_bytes=2 * 1024 * 1024, buttons=["colvis", "copy", "csv", "excel"],
               **kwargs):
    """
    Affiche un DataFrame sous forme de tableau interactif lisible.

    Paramètres
    ----------
    df        : DataFrame (ou Series) à afficher
    titre     : titre affiché au-dessus du tableau
    lignes    : nombre de lignes par page (modifiable ensuite dans le tableau)
    index     : afficher l'index pandas (utile pour value_counts, groupby...)
    decimales : arrondi des colonnes numériques
    max_bytes : taille max des données embarquées ; au-delà, itables sous-échantillonne.
                Mettre 0 pour tout afficher (attention aux très grosses bases).
    **kwargs  : toute autre option itables / DataTables (remplace les valeurs par défaut)
    """
    if isinstance(df, pd.Series):
        df = df.to_frame()
    d = df.copy()

    # Arrondi des nombres décimaux
    cols_float = d.select_dtypes(include="float").columns
    d[cols_float] = d[cols_float].round(decimales)

    # Alignement : nombres à droite, texte à gauche
    decalage = d.index.nlevels if index else 0
    pos_num = [i + decalage for i, c in enumerate(d.columns)
               if pd.api.types.is_numeric_dtype(d[c]) and not pd.api.types.is_bool_dtype(d[c])]

    options = dict(
        showIndex=index,
        paging=True,
        pageLength=lignes,
        lengthMenu=[[10, 15, 25, 50, 100, -1], [10, 15, 25, 50, 100, "Tout"]],
        scrollX=True,                 # défilement horizontal si beaucoup de colonnes
        ordering=True,                # tri en cliquant sur les en-têtes
        classes="display nowrap compact",
        maxBytes=max_bytes,
        layout={
            "topStart": ["pageLength", "buttons"],
            "topEnd": "search",
            "bottomStart": "info",
            "bottomEnd": "paging",
        },
        buttons=buttons,
        columnDefs=[
            {"className": "dt-right", "targets": pos_num},
            {"className": "dt-left", "targets": "_all"},
        ],
    )
    options.update(kwargs)

    display(HTML(_CSS))
    if titre:
        display(HTML(
            f"<div style='font-weight:700; font-size:15px; color:#ffffff; "
            f"background:#181818; padding:8px 8px 0 8px;'>{titre}</div>"
        ))
    show(d, **options)


REGLES_PAR_DEFAUT: list[tuple[str, str, Callable[[pd.Series], pd.Series]]] = [
    ("compteur négatif ou non entier", r"^(nb_|NB_)",                   lambda s: (s < 0) | (s % 1 != 0)),
    ("montant d'engagement négatif",   r"^(engagement|bilan|horsbilan)", lambda s: s < 0),
    ("flag hors {0,1}",                r"^(flag_|has_engagement)",       lambda s: ~s.isin([0, 1])),
    ("défaut max hors {0,1}",          r"^Dfo_max_",                     lambda s: ~s.isin([0, 1])),
    ("jours d'arriéré négatifs",       r"^NBJ_ARR_SS",                   lambda s: s < 0),
    ("montant d'arriéré négatif",      r"^ARR_GDT",                      lambda s: s < 0),
    ("part hors [0 ; 100]",            r"^PART_",                        lambda s: (s < 0) | (s > 100)),
    ("taux d'utilisation négatif",     r"^TX_UTIL",                      lambda s: s < 0),
    ("âge hors [18 ans ; 130 ans]",    r"^AGE_PP_EN_MOIS",               lambda s: (s < 216) | (s > 1560)),
    ("ancienneté négative",            r"^(ANCIENNETE|anciennete)",      lambda s: s < 0),
]

_SUFFIXES = re.compile(r"_(min|max|med)$")
_FORME_SENTINELLE = re.compile(r"-?9{2,}|-1")
_TEXTES_SUSPECTS = ("", "NA", "N/A", "NAN", "NULL", "NONE", "?", "INCONNU", "NC", "NR", "ND")


def _nom_de_base(col: str) -> str:
    """
    Retire le suffixe `_min`, `_max` ou `_med` d'un nom de variable.

    Paramètres
    ----------
    col : str
        Nom de la variable.

    Retourne
    --------
    str
        Nom sans suffixe (`nb_credit_perso_min` -> `nb_credit_perso`).

    Remarques
    ---------
    Sert à appliquer les mêmes règles de sens aux variables de base et à leurs
    déclinaisons min / max / médiane (observations à plusieurs clients).
    """
    return _SUFFIXES.sub("", col)


def _texte(val) -> str:
    """
    Écrit un nombre sans notation scientifique.

    Paramètres
    ----------
    val : int ou float
        Valeur à écrire.

    Retourne
    --------
    str
        `9999999` pour 9999999.0 (et non `9.999999e+06`), sinon `str(val)`.

    Remarques
    ---------
    Nécessaire pour reconnaître la forme `9…9` d'une sentinelle par expression régulière.
    """
    return format(val, ".0f") if float(val).is_integer() else str(val)


def _colonnes_numeriques(df: pd.DataFrame) -> list[str]:
    """
    Liste les colonnes numériques d'un DataFrame, hors booléens.

    Paramètres
    ----------
    df : pd.DataFrame
        Table à parcourir.

    Retourne
    --------
    list[str]
        Noms des colonnes de type entier ou flottant.
    """
    return [c for c in df.columns
            if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])]


def profiler_variables(df: pd.DataFrame) -> pd.DataFrame:
    """
    Produit une ligne de statistiques descriptives par variable.

    Pour chaque colonne : type, pourcentage de valeurs manquantes, nombre de valeurs
    distinctes, puis, selon le type, quantiles et valeur dominante (numérique) ou
    modalités principales et rares (non numérique). Une colonne `alerte` signale les
    variables vides, constantes ou comportant des valeurs négatives.

    Paramètres
    ----------
    df : pd.DataFrame
        Table à profiler.

    Retourne
    --------
    pd.DataFrame
        Une ligne par variable. Colonnes numériques : `min`, `p1`, `médiane`, `p99`, `max`,
        `% <0`, `% =0`, `valeur dominante`, `% valeur dominante`. Colonnes non numériques :
        `modalités principales`, `modalités rares (<5 obs)`.

    Remarques
    ---------
    - Les statistiques sont calculées sur les valeurs non manquantes.
    - Une alerte « valeurs négatives » n'est pas une erreur en soi : elle est à confronter
      au sens de la variable (un solde peut être négatif, un compteur non).
    - Fonction purement descriptive : elle ne modifie pas `df`.
    """
    lignes = []
    for c in df.columns:
        s = df[c]
        v = s.dropna()
        ligne = {"variable": c, "type": str(s.dtype),
                 "% NA": round(s.isna().mean() * 100, 2), "nb valeurs distinctes": v.nunique()}
        alertes = []
        if v.empty:
            alertes.append("vide")
        elif v.nunique() == 1:
            alertes.append("constante")

        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s) and not v.empty:
            top = v.value_counts().head(1)
            ligne.update({
                "min": v.min(), "p1": v.quantile(.01), "médiane": v.median(),
                "p99": v.quantile(.99), "max": v.max(),
                "% <0": round((v < 0).mean() * 100, 2), "% =0": round((v == 0).mean() * 100, 2),
                "valeur dominante": top.index[0],
                "% valeur dominante": round(top.iloc[0] / len(v) * 100, 2),
            })
            if (v < 0).any():
                alertes.append("valeurs négatives")
        elif not v.empty:
            vc = v.astype(str).value_counts()
            ligne.update({
                "modalités principales": ", ".join(f"{k} ({n})" for k, n in vc.head(5).items()),
                "modalités rares (<5 obs)": int((vc < 5).sum()),
            })
        ligne["alerte"] = ", ".join(alertes)
        lignes.append(ligne)
    return pd.DataFrame(lignes)


def detecter_sentinelles(df: pd.DataFrame,
                         sentinelles_connues: Optional[dict[str, list]] = None,
                         textes_suspects: Iterable[str] = _TEXTES_SUSPECTS,
                         colonnes_ignorees: Iterable[str] = ()) -> pd.DataFrame:
    """
    Liste toutes les valeurs qui ressemblent à des codes « donnée absente », sans seuil de fréquence.

    Règle appliquée à chaque variable :
    - colonne numérique : toute valeur de la forme `99`, `999`, `9999999`… (au moins deux 9),
      `-99`, `-999`…, ou `-1` ;
    - colonne texte : toute modalité (après suppression des espaces) de cette même forme, ou
      figurant dans `textes_suspects` (`NA`, `NULL`, `INCONNU`, `?`…, sans tenir compte de la casse).

    Une valeur est signalée même si elle n'apparaît qu'une seule fois.

    Paramètres
    ----------
    df : pd.DataFrame
        Table à analyser.
    sentinelles_connues : dict[str, list], optionnel
        `{variable: [valeurs]}` déjà recodées par votre règle de nettoyage. Elles restent
        listées mais sont marquées « déjà traitée ».
    textes_suspects : Iterable[str], défaut `_TEXTES_SUSPECTS`
        Modalités texte à signaler, en majuscules.
    colonnes_ignorees : Iterable[str], optionnel
        Colonnes à ne pas analyser (identifiant client : un `gdt` valant 999 n'est pas un code).

    Retourne
    --------
    pd.DataFrame
        Colonnes `variable`, `type` (numérique ou texte), `valeur`, `nb lignes`,
        `% des valeurs`, `déjà traitée`, triées par variable puis par nombre de lignes
        décroissant.

    Remarques
    ---------
    - La fonction propose, elle ne décide pas : un `-1` ou un `99` peut être une vraie valeur.
      Chaque ligne est à confronter au dictionnaire des données ou à l'équipe qui produit la base.
    - Les formes inhabituelles (`-2`, `88888`, `9`) ne sont pas détectées. Pour les repérer,
      regarder le minimum et le maximum de la variable (`profiler_variables`).
    - Un `0` n'est jamais signalé : il peut être un vrai zéro.
    - `% des valeurs` est calculé sur les valeurs non manquantes de la variable.
    """
    connues = sentinelles_connues or {}
    suspects = {t.upper() for t in textes_suspects}
    ignorees = set(colonnes_ignorees)
    lignes = []
    for c in df.columns:
        if c in ignorees:
            continue
        v = df[c].dropna()
        if v.empty or pd.api.types.is_bool_dtype(v):
            continue
        if pd.api.types.is_numeric_dtype(v):
            genre = "numérique"
            comptes = v.value_counts()
            retenus = [(val, n) for val, n in comptes.items()
                       if _FORME_SENTINELLE.fullmatch(_texte(val))]
        else:
            genre = "texte"
            comptes = v.astype(str).str.strip().value_counts()
            retenus = [(val, n) for val, n in comptes.items()
                       if val.upper() in suspects or _FORME_SENTINELLE.fullmatch(val)]
        for val, n in retenus:
            lignes.append({"variable": c, "type": genre, "valeur": val, "nb lignes": int(n),
                           "% des valeurs": round(n / len(v) * 100, 3),
                           "déjà traitée": val in connues.get(c, [])})
    colonnes = ["variable", "type", "valeur", "nb lignes", "% des valeurs", "déjà traitée"]
    res = pd.DataFrame(lignes, columns=colonnes)
    return res.astype({"valeur": object}).sort_values(["variable", "nb lignes"], ascending=[True, False]).reset_index(drop=True)

def _violations_regles(df: pd.DataFrame, regles=None) -> pd.DataFrame:
    """
    Repère, pour chaque règle de sens, les valeurs qui la violent.

    Paramètres
    ----------
    df : pd.DataFrame
        Table à contrôler.
    regles : list[tuple[str, str, Callable]], optionnel
        Règles de sens (voir `controler_regles_qualite`). Par défaut `REGLES_PAR_DEFAUT`.

    Retourne
    --------
    pd.DataFrame
        Une ligne par violation : `ligne` (position dans `df`), `variable`, `règle`, `valeur`.
        Vide si aucune règle n'est violée.

    Remarques
    ---------
    - Fonction commune à `controler_regles_qualite` (résumé chiffré) et `extraire_anomalies`
      (observations concernées) : les règles ne sont écrites et appliquées qu'une fois.
    - Le motif s'applique au nom de la variable sans suffixe `_min`, `_max`, `_med`.
    - Les valeurs manquantes ne sont jamais signalées.
    """
    regles = REGLES_PAR_DEFAUT if regles is None else regles
    d = df.reset_index(drop=True)
    morceaux = []
    for c in _colonnes_numeriques(d):
        base = _nom_de_base(c)
        v = d[c].dropna()
        if v.empty:
            continue
        for desc, motif, test in regles:
            if re.search(motif, base):
                faute = v[test(v)]
                if len(faute):
                    morceaux.append(pd.DataFrame({"ligne": faute.index, "variable": c,
                                                  "règle": desc, "valeur": faute.values}))
    if not morceaux:
        return pd.DataFrame(columns=["ligne", "variable", "règle", "valeur"])
    return pd.concat(morceaux, ignore_index=True)


def controler_regles_qualite(df: pd.DataFrame, regles=None) -> pd.DataFrame:
    """
    Vérifie des règles de sens (signe, bornes, flags binaires…) selon le préfixe des variables.

    Chaque règle est un triplet `(description, motif, test)` : le motif (expression régulière)
    sélectionne les variables concernées d'après leur nom ; le test reçoit la série sans
    valeurs manquantes et renvoie un masque `True` pour les valeurs aberrantes.

    Paramètres
    ----------
    df : pd.DataFrame
        Table à contrôler.
    regles : list[tuple[str, str, Callable]], optionnel
        Règles à appliquer. Par défaut `REGLES_PAR_DEFAUT` : compteurs `nb_*` positifs et
        entiers, montants d'engagement positifs, flags dans {0,1}, `Dfo_max_*` dans {0,1},
        jours et montants d'arriéré positifs, parts dans [0,100], taux d'utilisation positifs,
        âge entre 18 et 130 ans, ancienneté positive. Pour en ajouter :
        `REGLES_PAR_DEFAUT + [("montant négatif", r"^MNT_", lambda s: s < 0)]`.

    Retourne
    --------
    pd.DataFrame
        Colonnes `variable`, `règle`, `nb violations`, `% violations`, `exemples`
        (jusqu'à 5 valeurs fautives). Vide si aucune violation.

    Remarques
    ---------
    - Le motif s'applique au nom de la variable sans suffixe `_min`, `_max`, `_med`.
    - Les règles par défaut sont des hypothèses déduites des noms du dictionnaire : à adapter
      si une variable a un sens différent (un solde peut être négatif).
    - `% violations` est calculé sur les valeurs non manquantes de la variable.
    - Pour voir les observations concernées, utiliser `extraire_anomalies`.
    """
    violations = _violations_regles(df, regles)
    renseignees = df.count()
    lignes = []
    for (c, desc), g in violations.groupby(["variable", "règle"], sort=False):
        lignes.append({"variable": c, "règle": desc, "nb violations": len(g),
                       "% violations": round(len(g) / renseignees[c] * 100, 3),
                       "exemples": g["valeur"].unique()[:5].tolist()})
    colonnes = ["variable", "règle", "nb violations", "% violations", "exemples"]
    return pd.DataFrame(lignes, columns=colonnes)

def _vers_date(s: pd.Series) -> pd.Series:
    """
    Convertit une colonne de dates codées en entiers, en texte, ou déjà en dates.

    Paramètres
    ----------
    s : pd.Series
        Colonne à convertir (`YYYYMMDD`, `YYYYMM`, texte de date ou datetime).

    Retourne
    --------
    pd.Series
        Série de type datetime ; `NaT` pour les valeurs illisibles.

    Remarques
    ---------
    Essaie dans l'ordre `YYYYMMDD`, `YYYYMM`, puis la conversion automatique de pandas.
    Un format est retenu s'il convertit au moins 90 % des valeurs non vides. Le format réel
    des colonnes de dates de la base n'étant pas documenté, vérifier le résultat.
    """
    if pd.api.types.is_datetime64_any_dtype(s):
        return s
    x = pd.to_numeric(s, errors="coerce")
    if x.notna().sum() >= 0.5 * max(s.notna().sum(), 1):
        txt = x.dropna().astype("int64").astype(str).reindex(s.index)
        for fmt in ("%Y%m%d", "%Y%m"):
            d = pd.to_datetime(txt, format=fmt, errors="coerce")
            if d.notna().sum() >= 0.9 * txt.notna().sum():
                return d
    return pd.to_datetime(s, errors="coerce")

def _violations_coherences(df: pd.DataFrame,
                           col_id: str = "gdt",
                           col_date: str = "datdelhis",
                           cible: str = "ddefaut_ndb",
                           colonnes_dates: Iterable[str] = ("DATE_DERNIER_DFO", "DATE_SAIN", "DATE_PREMIER_ARR"),
                           tolerance_montant: float = 1.0) -> pd.DataFrame:
    """
    Repère les observations qui violent un contrôle d'identification ou de cohérence entre variables.

    Contrôles réalisés :
    - cible : sans valeur manquante, dans {0,1} ;
    - identifiant : sans valeur manquante ;
    - date d'observation : format `YYYYMM` valide ;
    - doublons sur le couple (identifiant, date d'observation) ;
    - dates d'événements : lisibles, et non postérieures au mois d'observation ;
    - `engagement` = `bilan` + `horsbilan` (à la tolérance près) ;
    - `has_engagement` cohérent avec `engagement` et avec `nb_crt_distincts`.

    Paramètres
    ----------
    df : pd.DataFrame
        Table à contrôler.
    col_id : str, défaut "gdt"
        Colonne identifiant l'observation.
    col_date : str, défaut "datdelhis"
        Colonne de la date d'observation, au format `YYYYMM`.
    cible : str, défaut "ddefaut_ndb"
        Colonne de la cible binaire (défaut sous 12 mois).
    colonnes_dates : Iterable[str]
        Colonnes de dates d'événements à comparer à la date d'observation.
    tolerance_montant : float, défaut 1.0
        Écart absolu toléré entre `engagement` et `bilan` + `horsbilan`.

    Retourne
    --------
    pd.DataFrame
        Une ligne par violation : `ligne` (position dans `df`), `variable`, `règle`, `valeur`.
        `valeur` est un texte qui donne les colonnes en jeu, par exemple
        `engagement=1200.0 ; bilan=500.0 ; horsbilan=600.0`. Vide si aucune violation.

    Remarques
    ---------
    - Fonction commune à `controler_coherences` (résumé chiffré) et `extraire_anomalies`
      (observations concernées).
    - Un contrôle n'est exécuté que si les colonnes nécessaires existent.
    - Une date d'événement postérieure à la date d'observation est une fuite de données
      possible (information inconnue à la date d'observation). Si la variable décrit
      l'historique complet du client, le résultat peut être massif sans être une erreur :
      vérifier la définition de la variable avant de conclure.
    - Les doublons sont comptés en incluant toutes les lignes concernées (`keep=False`).
    """
    d = df.reset_index(drop=True)
    controles = []

    def ajouter(variable, regle, masque, colonnes):
        masque = pd.Series(masque, index=d.index).fillna(False).astype(bool)
        if masque.any():
            controles.append((variable, regle, masque, colonnes))

    if cible in d:
        ajouter(cible, "cible manquante", d[cible].isna(), [cible])
        ajouter(cible, "cible hors {0,1}", d[cible].notna() & ~d[cible].isin([0, 1]), [cible])
    if col_id in d:
        ajouter(col_id, "identifiant manquant", d[col_id].isna(), [col_id])
    date_obs = None
    if col_date in d:
        date_obs = pd.to_datetime(d[col_date].astype("Int64").astype(str), format="%Y%m", errors="coerce") \
            if pd.api.types.is_numeric_dtype(d[col_date]) else \
            pd.to_datetime(d[col_date].astype(str), format="%Y%m", errors="coerce")
        ajouter(col_date, "date d'observation invalide (format YYYYMM)", date_obs.isna(), [col_date])
    if col_id in d and col_date in d:
        ajouter(f"{col_id} + {col_date}", "doublons (id, date)", d.duplicated([col_id, col_date], keep=False),
                [col_id, col_date])

    if date_obs is not None:
        for c in colonnes_dates:
            if c in d:
                dt = _vers_date(d[c])
                ajouter(c, "date illisible (valeur non vide)", d[c].notna() & dt.isna(), [c, col_date])
                ajouter(c, "postérieure au mois d'observation (fuite possible)",
                        dt.notna() & date_obs.notna() & (dt.dt.to_period("M") > date_obs.dt.to_period("M")),
                        [c, col_date])

    if {"engagement", "bilan", "horsbilan"} <= set(d.columns):
        ajouter("engagement", "engagement ≠ bilan + horsbilan",
                (d["engagement"] - d["bilan"] - d["horsbilan"]).abs() > tolerance_montant,
                ["engagement", "bilan", "horsbilan"])
    if {"has_engagement", "engagement"} <= set(d.columns):
        ajouter("has_engagement / engagement", "has_engagement=0 mais engagement>0",
                (d["has_engagement"] == 0) & (d["engagement"] > 0), ["has_engagement", "engagement"])
        ajouter("has_engagement / engagement", "has_engagement=1 mais engagement=0",
                (d["has_engagement"] == 1) & (d["engagement"] == 0), ["has_engagement", "engagement"])
    if {"has_engagement", "nb_crt_distincts"} <= set(d.columns):
        ajouter("has_engagement / nb_crt_distincts", "has_engagement=1 sans contrat",
                (d["has_engagement"] == 1) & (d["nb_crt_distincts"] == 0), ["has_engagement", "nb_crt_distincts"])

    morceaux = []
    for variable, regle, masque, colonnes in controles:
        lignes = d.index[masque]
        valeur = pd.Series("", index=lignes)
        for k, c in enumerate(colonnes):
            partie = c + "=" + d.loc[lignes, c].map(str)
            valeur = partie if k == 0 else valeur + " ; " + partie
        morceaux.append(pd.DataFrame({"ligne": lignes, "variable": variable, "règle": regle,
                                      "valeur": valeur.values}))
    if not morceaux:
        return pd.DataFrame(columns=["ligne", "variable", "règle", "valeur"])
    return pd.concat(morceaux, ignore_index=True)


def controler_coherences(df: pd.DataFrame,
                         col_id: str = "gdt",
                         col_date: str = "datdelhis",
                         cible: str = "ddefaut_ndb",
                         colonnes_dates: Iterable[str] = ("DATE_DERNIER_DFO", "DATE_SAIN", "DATE_PREMIER_ARR"),
                         tolerance_montant: float = 1.0) -> pd.DataFrame:
    """
    Contrôle l'identification des observations et la cohérence entre variables.

    Contrôles réalisés :
    - cible : sans valeur manquante, dans {0,1} ;
    - identifiant : sans valeur manquante ;
    - date d'observation : format `YYYYMM` valide ;
    - doublons sur le couple (identifiant, date d'observation) ;
    - dates d'événements : lisibles, et non postérieures au mois d'observation ;
    - `engagement` = `bilan` + `horsbilan` (à la tolérance près) ;
    - `has_engagement` cohérent avec `engagement` et avec `nb_crt_distincts`.

    Paramètres
    ----------
    df : pd.DataFrame
        Table à contrôler.
    col_id : str, défaut "gdt"
        Colonne identifiant l'observation.
    col_date : str, défaut "datdelhis"
        Colonne de la date d'observation, au format `YYYYMM`.
    cible : str, défaut "ddefaut_ndb"
        Colonne de la cible binaire (défaut sous 12 mois).
    colonnes_dates : Iterable[str]
        Colonnes de dates d'événements à comparer à la date d'observation.
    tolerance_montant : float, défaut 1.0
        Écart absolu toléré entre `engagement` et `bilan` + `horsbilan`.

    Retourne
    --------
    pd.DataFrame
        Colonnes `variable`, `règle`, `nb violations`, `% violations`, `exemples`
        (jusqu'à 5 cas, au format `colonne=valeur ; …`). Vide si aucune incohérence.

    Remarques
    ---------
    - Un contrôle n'est exécuté que si les colonnes nécessaires existent.
    - Une date d'événement postérieure à la date d'observation est une fuite de données
      possible (information inconnue à la date d'observation). Si la variable décrit
      l'historique complet du client, le résultat peut être massif sans être une erreur :
      vérifier la définition de la variable avant de conclure.
    - Les doublons sont comptés en incluant toutes les lignes concernées (`keep=False`).
    - `% violations` est calculé sur l'ensemble des lignes de `df`.
    - Pour voir les observations concernées, utiliser `extraire_anomalies`.
    """
    violations = _violations_coherences(df, col_id, col_date, cible, colonnes_dates, tolerance_montant)
    lignes = []
    for (variable, regle), g in violations.groupby(["variable", "règle"], sort=False):
        lignes.append({"variable": variable, "règle": regle, "nb violations": len(g),
                       "% violations": round(len(g) / len(df) * 100, 3),
                       "exemples": g["valeur"].unique()[:5].tolist()})
    colonnes = ["variable", "règle", "nb violations", "% violations", "exemples"]
    return pd.DataFrame(lignes, columns=colonnes)


def controler_qualite(df: pd.DataFrame,
                      col_id: str = "gdt",
                      col_date: str = "datdelhis",
                      cible: str = "ddefaut_ndb",
                      colonnes_dates: Iterable[str] = ("DATE_DERNIER_DFO", "DATE_SAIN", "DATE_PREMIER_ARR"),
                      sentinelles_connues: Optional[dict[str, list]] = None,
                      regles=None) -> dict[str, pd.DataFrame]:
    """
    Lance l'ensemble des contrôles qualité et renvoie les tableaux de résultats.

    Enchaîne `profiler_variables`, `detecter_sentinelles`, `controler_regles_qualite` et
    `controler_coherences`.

    Paramètres
    ----------
    df : pd.DataFrame
        Table à contrôler.
    col_id : str, défaut "gdt"
        Colonne identifiant l'observation.
    col_date : str, défaut "datdelhis"
        Colonne de la date d'observation (`YYYYMM`).
    cible : str, défaut "ddefaut_ndb"
        Colonne de la cible binaire.
    colonnes_dates : Iterable[str]
        Colonnes de dates d'événements à comparer à la date d'observation.
    sentinelles_connues : dict[str, list], optionnel
        `{variable: [valeurs]}` déjà recodées ; elles sont marquées « déjà traitée ».
    regles : list, optionnel
        Règles de sens (voir `controler_regles_qualite`). Par défaut `REGLES_PAR_DEFAUT`.

    Retourne
    --------
    dict[str, pd.DataFrame]
        - `profil` : une ligne de statistiques par variable (vue générale de la base) ;
        - `suspects` : variables vides ou constantes, extraites du profil (inutilisables
          pour un modèle) ;
        - `sentinelles` : valeurs ressemblant à un code « donnée absente » (voir
          `detecter_sentinelles`) ;
        - `anomalies` : violations de règles de sens et incohérences entre variables, triées
          par nombre de violations.

    Remarques
    ---------
    - Ne modifie pas `df` et n'apprend aucun paramètre : elle peut être lancée sur la base
      entière avant le split, puis sur chaque échantillon (train, validation, test, OOT) pour
      repérer un code qui n'apparaîtrait que dans l'un d'eux.
    - Les résultats sont des signalements à examiner, pas des décisions de correction.
    - L'identifiant `col_id` est exclu de la recherche de sentinelles.
    """
    profil = profiler_variables(df)
    anomalies = pd.concat([
        controler_regles_qualite(df, regles),
        controler_coherences(df, col_id, col_date, cible, colonnes_dates),
    ], ignore_index=True).sort_values("nb violations", ascending=False).reset_index(drop=True)
    inutilisables = profil["alerte"].str.contains("vide|constante")
    return {
        "profil": profil,
        "suspects": profil.loc[inutilisables, ["variable", "type", "% NA", "nb valeurs distinctes", "alerte"]]
                          .reset_index(drop=True),
        "sentinelles": detecter_sentinelles(df, sentinelles_connues, colonnes_ignorees=[col_id]),
        "anomalies": anomalies,
    }

def extraire_anomalies(df: pd.DataFrame,
                       regles=None,
                       col_id: str = "gdt",
                       col_date: str = "datdelhis",
                       cible: str = "ddefaut_ndb",
                       colonnes_dates: Iterable[str] = ("DATE_DERNIER_DFO", "DATE_SAIN", "DATE_PREMIER_ARR"),
                       tolerance_montant: float = 1.0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Extrait les observations qui violent une règle de sens ou un contrôle de cohérence.

    Regroupe tout ce que signale le tableau `anomalies` de `controler_qualite` : les règles de
    sens (`controler_regles_qualite`) et les contrôles d'identification et de cohérence entre variables
    (`controler_coherences`). Au lieu de compter les violations, renvoie les observations
    concernées pour pouvoir les examiner une à une.

    Paramètres
    ----------
    df : pd.DataFrame
        Table à contrôler (non modifiée).
    regles : list[tuple[str, str, Callable]], optionnel
        Règles de sens (défaut : `REGLES_PAR_DEFAUT`).
    col_id, col_date, cible, colonnes_dates, tolerance_montant
        Mêmes paramètres que pour `controler_coherences`. `col_id` et `col_date` sont aussi
        recopiés dans le tableau `detail`.

    Retourne
    --------
    tuple[pd.DataFrame, pd.DataFrame]
        - `detail` : format long, une ligne par anomalie (`ligne`, `col_id`, `col_date`,
          `variable`, `règle`, `valeur`), triée par variable. Pour une règle de sens, `valeur`
          est la valeur fautive ; pour une cohérence entre variables, un texte
          `colonne=valeur ; …` ;
        - `lignes` : une ligne par observation fautive, avec toutes les colonnes de `df`
          telles quelles, précédées de `ligne`, `nb anomalies`, `variables fautives` (noms
          séparés par une virgule) et `anomalies` (texte « variable : règle (valeur) »
          séparé par « | »). Triée par nombre d'anomalies décroissant.

    Remarques
    ---------
    - `ligne` est la position de l'observation dans `df` (0 = première ligne).
    - Une même observation peut apparaître plusieurs fois dans `detail` (plusieurs variables
      ou plusieurs règles) mais une seule fois dans `lignes`.
    - Les valeurs manquantes ne sont jamais signalées par les règles de sens ; les contrôles
      de cohérence signalent en revanche une cible, un identifiant ou une date manquants.
    - Résultats vides si rien n'est violé.
    """
    d = df.reset_index(drop=True)
    ids = [c for c in (col_id, col_date) if c in d]
    morceaux = [v for v in (
        _violations_regles(d, regles),
        _violations_coherences(d, col_id, col_date, cible, colonnes_dates, tolerance_montant),
    ) if not v.empty]
    if not morceaux:
        vide = pd.DataFrame(columns=["ligne", *ids, "variable", "règle", "valeur"])
        return vide, pd.DataFrame(columns=["ligne", "nb anomalies", "variables fautives", "anomalies", *d.columns])
    violations = pd.concat(morceaux, ignore_index=True)
    detail = pd.concat([violations[["ligne"]], d.loc[violations["ligne"], ids].reset_index(drop=True),
                        violations[["variable", "règle", "valeur"]]], axis=1)
    detail = detail.sort_values(["variable", "ligne"]).reset_index(drop=True)

    texte = detail["variable"] + " : " + detail["règle"] + " (" + detail["valeur"].map(str) + ")"
    par_ligne = detail.groupby("ligne")
    indicateurs = pd.DataFrame({
        "nb anomalies": par_ligne.size(),
        "variables fautives": par_ligne["variable"].agg(lambda s: ", ".join(dict.fromkeys(s))),
        "anomalies": texte.groupby(detail["ligne"]).agg(" | ".join),
    })
    lignes = pd.concat([indicateurs.reset_index(), d.loc[indicateurs.index].reset_index(drop=True)], axis=1)
    return detail, lignes.sort_values("nb anomalies", ascending=False, kind="stable").reset_index(drop=True)

def recoder_sentinelles(df, sentinelles):
    """
    Remplace par NA les valeurs sentinelles déclarées, variable par variable.

    Les valeurs à recoder sont fixées à l'avance (dictionnaire des données, validation métier),
    jamais déduites d'une statistique de l'échantillon : la même fonction, avec le même
    dictionnaire, s'applique donc telle quelle au train, au test et à l'OOT.

    Paramètres
    ----------
    df : pd.DataFrame
        Table à traiter (non modifiée).
    sentinelles : dict[str, list]
        `{variable: [valeurs]}` à remplacer par NA, par exemple `{"NB_CCT_PRO_med": [999]}`.

    Retourne
    --------
    tuple[pd.DataFrame, pd.DataFrame]
        - la table recodée (copie) ;
        - le journal (`variable`, `valeurs`, `nb lignes`, `remarque`), à reprendre dans le rapport.

    Remarques
    ---------
    - Les NA créés sont conservés : ils deviendront une modalité « manquant » à la
      discrétisation, sans imputation.
    - Une variable absente de `df` est signalée dans le journal, sans erreur.
    - Une colonne entière qui reçoit un NA devient décimale : c'est normal.
    """
    sortie = df.copy()
    journal = []
    for variable, valeurs in sentinelles.items():
        if variable not in sortie:
            journal.append({"variable": variable, "valeurs": valeurs, "nb lignes": 0, "remarque": "variable absente"})
            continue
        est_sentinelle = sortie[variable].isin(valeurs)
        sortie[variable] = sortie[variable].mask(est_sentinelle)
        journal.append({"variable": variable, "valeurs": valeurs, "nb lignes": int(est_sentinelle.sum()), "remarque": ""})
    return sortie, pd.DataFrame(journal, columns=["variable", "valeurs", "nb lignes", "remarque"])

def distribution_famille(df, var_base, valeurs_suspectes=()):
    """
    Trace la distribution d'une variable et de ses versions `_min`, `_max`, `_med`, pour juger
    si une valeur douteuse (99, 999, -1...) est normale ou si c'est un code « donnée absente ».

    Paramètres
    ----------
    df : pd.DataFrame
        Table à analyser (le train, pour rester cohérent avec le reste du travail).
    var_base : str
        Nom de la variable. Sont tracées `var_base`, `var_base_min`, `var_base_max`,
        `var_base_med` quand elles existent ; un nom complet comme
        `NBJ_ARR_SS_max_Mm10_Mm12` donne donc cette seule variable.
    valeurs_suspectes : Iterable, optionnel
        Valeurs à surveiller, par exemple `[99, 999]` : tracées en rouge.

    Retourne
    --------
    None
        La fonction affiche un graphique par variable, deux par ligne. Le titre de chaque
        graphique rappelle le % de NA, le minimum, le maximum et le nombre de lignes à valeur
        suspecte.

    Remarques
    ---------
    - Moins de 30 valeurs distinctes : un bâton par valeur, à sa vraie position (un 99 isolé
      se voit loin des autres) ; sinon un histogramme.
    - L'axe vertical est logarithmique : une valeur rare reste visible à côté d'une valeur
      très fréquente.
    - Une valeur est « normale » si elle prolonge la distribution des autres ; elle est
      suspecte si elle est isolée et ronde (99, 999, 9999). Confirmer avec le dictionnaire.
    - Les variables non numériques sont ignorées. Lève `KeyError` si rien n'est à tracer.
    """
    colonnes = [var_base + s for s in ("", "_min", "_max", "_med")
                if var_base + s in df.columns and pd.api.types.is_numeric_dtype(df[var_base + s])]
    if not colonnes:
        raise KeyError(f"Aucune colonne numérique trouvée pour « {var_base} »")
    suspectes = list(valeurs_suspectes)

    n_colonnes = min(2, len(colonnes))
    n_lignes = -(-len(colonnes) // n_colonnes)
    fig, axes = plt.subplots(n_lignes, n_colonnes, figsize=(6 * n_colonnes, 3 * n_lignes), squeeze=False)
    for ax, c in zip(axes.ravel(), colonnes):
        v = df[c].dropna()
        if v.nunique() <= 30:                           # peu de valeurs : un bâton par valeur
            comptes = v.value_counts().sort_index()
            x = comptes.index.to_numpy(dtype=float)
            largeur = max(0.8 * (np.diff(x).min() if len(x) > 1 else 1), (x.max() - x.min()) / 100)
            ax.bar(x, comptes.values, width=largeur,
                   color=["#c0392b" if val in suspectes else "#4c72b0" for val in comptes.index])
        else:                                           # beaucoup de valeurs : histogramme
            ax.hist(v, bins=40, color="#4c72b0")
            for x in suspectes:
                if (v == x).any():
                    ax.axvline(x, color="#c0392b", linewidth=1.5)
        ax.set_yscale("log")
        ax.set_title(f"{c} | NA {df[c].isna().mean() * 100:.1f} % | min {v.min():g} | max {v.max():g} "
                     f"| suspectes {int(v.isin(suspectes).sum())}", fontsize=8)
    for ax in axes.ravel()[len(colonnes):]:
        ax.axis("off")
    fig.tight_layout()
    plt.show()


def diagnostiquer_quasi_constantes(df, seuil_quasi_constante=0.95, min_modalites=2, max_modalites=6,
                                   variables_qualitatives=(), colonnes_ignorees=(), na_comme_modalite=True,
                                   cible=None):
    """
    Repère les variables quasi constantes et les variables à faible cardinalité.

    Groupe 1 (quasi-constantes) : une seule modalité représente au moins `seuil_quasi_constante`
    des observations.
    Groupe 2 (faible cardinalité) : entre `min_modalites` et `max_modalites` modalités distinctes.
    Une variable peut appartenir aux deux groupes.

    Par défaut, les valeurs manquantes (NA) sont comptées comme une modalité à part entière,
    notée "missing" (cohérent avec leur traitement à la discrétisation). Elles entrent donc dans
    n_unique, dans la modalité dominante et dans le dénominateur des pourcentages.

    Paramètres
    ----------
    df : pd.DataFrame
        Table à analyser (non modifiée). Un seul `value_counts` par colonne : aucune
        distribution complète n'est conservée ni affichée.
    seuil_quasi_constante : float, défaut 0.95
        Part minimale (entre 0 et 1) de la modalité dominante.
    min_modalites, max_modalites : int, défaut 2 et 6
        Bornes (incluses) du nombre de modalités distinctes du groupe 2.
    variables_qualitatives : Iterable[str], optionnel
        Variables numériques à traiter comme qualitatives (codes, flags).
    colonnes_ignorees : Iterable[str], optionnel
        Colonnes à ne pas analyser (identifiant, date).
    na_comme_modalite : bool, défaut True
        True : NA = modalité "missing". False : NA exclus du calcul (anciennes règles ; les
        variables entièrement vides sont alors exclues).
    cible : str, optionnel
        Nom de la cible binaire (0/1). Si elle est fournie, ajoute pour chaque variable :
        lignes hors dominante, défauts hors dominante, défauts attendus hors dominante (si la
        variable était sans lien avec la cible) et taux de défaut hors dominante. La cible est
        exclue de l'analyse.

    Retourne
    --------
    tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]
        - quasi_constantes : variables du groupe 1, triées par % dominante décroissant ;
        - faible_cardinalite : variables du groupe 2, triées par nombre de modalités ;
        - dans_les_deux : variables des deux groupes ;
        - synthese : nombre de variables par catégorie.
        Colonnes des tableaux : `variable`, `type` (quantitative, qualitative ou date),
        `n_unique`, `modalité dominante`, `effectif dominant`, `% dominante`, `% NA`
        (+ les 4 colonnes liées à la cible si `cible` est fournie).

    Remarques
    ---------
    - Une variable constante (une seule valeur) est quasi constante à 100 %. Une variable
      entièrement vide l'est aussi (dominante = "missing") ; elle est comptée à part dans la synthèse.
    - Les % sont en pourcentage (pas en fraction). `% NA` est toujours affiché pour repérer
      les cas où "missing" est la modalité dominante.
    - "Défauts attendus" = nombre total de défauts × part des lignes hors dominante. Seuls les
      écarts nets entre observé et attendu sont informatifs (peu de défauts : pas de test).
    - Fonction descriptive : elle ne décide rien. À appliquer au train.
    """
    qualitatives = set(variables_qualitatives)
    ignorees = set(colonnes_ignorees) | ({cible} if cible else set())
    if cible:
        y = df[cible]
        n_defauts, n_total = y.sum(), len(y)
    lignes, n_analysees, n_vides = [], 0, 0
    for c in df.columns:
        if c in ignorees:
            continue
        s = df[c]
        n_analysees += 1
        comptes = s.value_counts(dropna=not na_comme_modalite)   # trié par effectif décroissant
        if s.isna().all():
            n_vides += 1
        if comptes.empty:                                        # vide, NA exclus
            continue
        if pd.api.types.is_datetime64_any_dtype(s):
            genre = "date"
        elif pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s) and c not in qualitatives:
            genre = "quantitative"
        else:
            genre = "qualitative"
        dominante = comptes.index[0]
        ligne = {"variable": c, "type": genre, "n_unique": len(comptes),
                 "modalité dominante": "missing" if pd.isna(dominante) else dominante,
                 "effectif dominant": int(comptes.iloc[0]),
                 "% dominante": round(comptes.iloc[0] / comptes.sum() * 100, 2),
                 "% NA": round(s.isna().mean() * 100, 2)}
        if cible:
            en_dominante = s.isna() if pd.isna(dominante) else s.eq(dominante)
            hors = ~en_dominante if na_comme_modalite else (~en_dominante & s.notna())
            n_hors = int(hors.sum())
            d_hors = int(y[hors].sum())
            ligne.update({"lignes hors dominante": n_hors,
                          "défauts hors dominante": d_hors,
                          "défauts attendus hors dominante": round(n_defauts * n_hors / n_total, 2),
                          "taux défaut hors dominante (%)": round(d_hors / n_hors * 100, 2) if n_hors else np.nan})
        lignes.append(ligne)
    colonnes = ["variable", "type", "n_unique", "modalité dominante", "effectif dominant",
                "% dominante", "% NA"]
    if cible:
        colonnes += ["lignes hors dominante", "défauts hors dominante",
                     "défauts attendus hors dominante", "taux défaut hors dominante (%)"]
    tout = pd.DataFrame(lignes, columns=colonnes)
    tout["modalité dominante"] = tout["modalité dominante"].astype(object)

    groupe_1 = tout["% dominante"] >= seuil_quasi_constante * 100
    groupe_2 = tout["n_unique"].between(min_modalites, max_modalites)
    quasi_constantes = (tout[groupe_1].assign(faible_cardinalite=groupe_2[groupe_1])
                        .sort_values("% dominante", ascending=False).reset_index(drop=True))
    faible_cardinalite = (tout[groupe_2].assign(quasi_constante=groupe_1[groupe_2])
                          .sort_values(["n_unique", "% dominante"], ascending=[True, False]).reset_index(drop=True))
    dans_les_deux = (tout[groupe_1 & groupe_2].sort_values("% dominante", ascending=False)
                     .reset_index(drop=True))
    synthese = pd.DataFrame({
        "catégorie": ["variables analysées", "dont entièrement vides", "quasi-constantes (groupe 1)",
                      "faible cardinalité (groupe 2)", "dans les deux groupes",
                      "à examiner (groupe 1 ou 2, sans doublon)"],
        "nombre": [n_analysees, n_vides, int(groupe_1.sum()), int(groupe_2.sum()),
                   int((groupe_1 & groupe_2).sum()), int((groupe_1 | groupe_2).sum())]})
    return quasi_constantes, faible_cardinalite, dans_les_deux, synthese


def modalites_fragiles(df, variables, cible, seuil_rare_pct=5.0):
    """
    Pour des variables à faible cardinalité, liste uniquement les modalités fragiles :
    - rare : moins de `seuil_rare_pct` % des lignes ;
    - sans défaut : aucun défaut (le WoE n'est pas défini).
    NA = modalité "missing". Aucune distribution complète n'est affichée.

    Retourne (modalités fragiles, résumé par variable).
    """
    n, n_def = len(df), df[cible].sum()
    y = df[cible]
    detail, resume = [], []
    for v in variables:
        s = df[v].astype(object).where(df[v].notna(), "missing")
        g = pd.DataFrame({"m": s, "y": y}).groupby("m", sort=False)["y"].agg(["size", "sum"])
        g["% lignes"] = (g["size"] / n * 100).round(2)
        g["rare"] = g["% lignes"] < seuil_rare_pct
        g["sans défaut"] = g["sum"] == 0
        fragiles = g[g["rare"] | g["sans défaut"]]
        for m, r in fragiles.iterrows():
            detail.append({"variable": v, "modalité": m, "lignes": int(r["size"]),
                           "% lignes": r["% lignes"], "défauts": int(r["sum"]),
                           "taux défaut (%)": round(r["sum"] / r["size"] * 100, 2),
                           "rare": r["rare"], "sans défaut": r["sans défaut"]})
        resume.append({"variable": v, "n modalités": len(g), "n fragiles": len(fragiles),
                       "défauts dans les fragiles": int(fragiles["sum"].sum())})
    return (pd.DataFrame(detail, columns=["variable", "modalité", "lignes", "% lignes", "défauts",
                                          "taux défaut (%)", "rare", "sans défaut"]),
            pd.DataFrame(resume))