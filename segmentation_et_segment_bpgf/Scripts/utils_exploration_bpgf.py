from __future__ import annotations

import re
from typing import Callable, Iterable, Optional

import numpy as np
import pandas as pd
from IPython.display import HTML, display
from itables import show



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

def nettoyer(df: pd.DataFrame,
             sentinelles: Optional[dict[str, list]] = None,
             bornes: Optional[dict[str, tuple[float, float]]] = None,
             supprimer_doublons: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Applique le nettoyage déterministe : doublons, sentinelles en NA, valeurs hors bornes en NA.

    Chaque règle est fixée à l'avance (dictionnaire des données, validation métier) et ne
    dépend d'aucune statistique de l'échantillon. La même fonction, avec les mêmes arguments,
    s'applique donc à n'importe quelle table : base entière, train, test, OOT, production.

    Paramètres
    ----------
    df : pd.DataFrame
        Table à nettoyer (non modifiée).
    sentinelles : dict[str, list], optionnel
        `{variable: [valeurs]}` à remplacer par NA (par exemple `{"AGE_PP_EN_MOIS": [999]}`).
    bornes : dict[str, tuple[float, float]], optionnel
        `{variable: (minimum, maximum)}` ; les valeurs en dehors de l'intervalle fermé
        deviennent NA (erreurs de saisie avérées, par exemple un âge de 150 ans).
    supprimer_doublons : bool, défaut True
        Supprime les lignes entièrement identiques (première occurrence conservée).

    Retourne
    --------
    tuple[pd.DataFrame, pd.DataFrame]
        - la table nettoyée ;
        - le journal des modifications (`règle`, `variable`, `nb lignes`), à reprendre dans
          le rapport.

    Remarques
    ---------
    - Les sentinelles sont appliquées avant les bornes.
    - Les NA créés sont conservés tels quels : le cours les traite comme une modalité
      « missing » à la discrétisation, sans imputation.
    - Les variables absentes de `df` sont ignorées et signalées dans le journal.
    - Utiliser les mêmes dictionnaires que ceux déclarés à `controler_qualite`
      (`sentinelles_connues`) pour que ce qui est signalé « traité » soit réellement recodé.
    """
    out = df.copy()
    journal = []
    if supprimer_doublons:
        n = int(out.duplicated().sum())
        out = out.drop_duplicates().reset_index(drop=True)
        journal.append({"règle": "lignes entièrement identiques supprimées", "variable": "(toutes)", "nb lignes": n})
    for col, vals in (sentinelles or {}).items():
        if col not in out:
            journal.append({"règle": "variable absente (sentinelle ignorée)", "variable": col, "nb lignes": 0})
            continue
        n = int(out[col].isin(vals).sum())
        out[col] = out[col].replace(vals, np.nan)
        journal.append({"règle": f"sentinelle {vals} -> NA", "variable": col, "nb lignes": n})
    for col, (borne_min, borne_max) in (bornes or {}).items():
        if col not in out:
            journal.append({"règle": "variable absente (bornes ignorées)", "variable": col, "nb lignes": 0})
            continue
        hors = (out[col] < borne_min) | (out[col] > borne_max)
        out.loc[hors, col] = np.nan
        journal.append({"règle": f"hors [{borne_min}, {borne_max}] -> NA", "variable": col, "nb lignes": int(hors.sum())})
    return out, pd.DataFrame(journal, columns=["règle", "variable", "nb lignes"])

