



# -*- coding: utf-8 -*-
"""
xps_model.py
============
Moteur de simulation de profils XPS en profondeur (sputter depth profiling).

À partir d'un modèle d'échantillon multicouche (épaisseur, rugosité, densité
et composition atomique de chaque couche), ce module calcule l'intensité du
signal XPS de chaque élément en fonction de la profondeur d'abrasion.

Auteur du code original : Jules Galipaud.
Cette version est une refactorisation : le code est découpé en fonctions
courtes, les paramètres sont regroupés dans des dataclasses, et les calculs
les plus lourds sont vectorisés avec NumPy. Les résultats sont identiques au
code original, mais le calcul est beaucoup plus rapide.

Dépendances : numpy (calcul), pandas (chargement des données expérimentales).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, asdict
from typing import Dict, List

import numpy as np

# ---------------------------------------------------------------------------
# Constantes physiques et numériques
# ---------------------------------------------------------------------------

AVOGADRO = 6.02e23          # constante d'Avogadro (mol^-1)
DEFAULT_THETA_DEG = 45.0    # angle d'analyse surface / analyseur (degrés)
DEFAULT_IREF = 1.94e-25     # intensité de référence normalisée (RSF et TF)
DEFAULT_ETCH_RATE = 0.04    # taux d'abrasion (Å/s)
DEFAULT_DEPTH_STEP = 0.1   # pas de discrétisation en profondeur par défaut (Å)
ROUGHNESS_WINDOW = 40       # demi-fenêtre de la gaussienne de rugosité (en sigma)


# ---------------------------------------------------------------------------
# Structures de données du modèle
# ---------------------------------------------------------------------------

@dataclass
class Element:
    """Propriétés d'un élément chimique suivi en XPS."""
    name: str                 # ex. 'FeMet', 'O', 'C'
    rsf: float                # facteur de sensibilité relative
    tf: float                 # fonction de transmission de l'analyseur
    atomic_mass: float        # masse atomique (g/mol)


@dataclass
class Layer:
    """Une couche du modèle d'échantillon.

    Les couches sont ordonnées de la plus profonde (substrat, index 0)
    à la plus superficielle (ex. contamination carbone).
    """
    name: str                                   # ex. 'layer0'
    thickness: float                            # épaisseur (Å)
    roughness: float                            # rugosité (Å)
    density: float                              # densité (g/cm3)
    concentrations: Dict[str, float] = field(default_factory=dict)  # % atomique par élément
    imfp: Dict[str, float] = field(default_factory=dict)            # libre parcours moyen (Å) par élément


@dataclass
class XPSModel:
    """Modèle complet : couches + éléments + paramètres globaux."""
    layers: List[Layer]
    elements: List[Element]
    theta_deg: float = DEFAULT_THETA_DEG        # angle d'analyse (°)
    iref: float = DEFAULT_IREF                  # intensité de référence
    etch_rate: float = DEFAULT_ETCH_RATE        # taux d'abrasion (Å/s)
    roughness_smooth_type: str = "sine"         # interpolation de rugosité : "sine" ou "linear"
    auto_imfp: bool = False                     # calculer les IMFP automatiquement (voir xps_imfp)
    imfp_method: str = "auto"                   # "auto", "tpp2m" ou "seah-dench"
    xray_source: str = "Al Ka"                  # source X : "Al Ka" ou "Mg Ka"
    roughness_model: str = "gaussian"           # "gaussian", "laplace", "exponential", "linear", "none"
    ion_mixing: float = 0.0                     # sigma^2(z) = sigma0(z)^2 + ion_mixing * z  (mélange ionique cumulé, Å)
    depth_max: float = 0.0                      # profondeur max simulée (Å) ; 0 = auto (2x les couches hors substrat)
    depth_step: float = DEFAULT_DEPTH_STEP     # pas de simulation en profondeur (Å)


@dataclass
class SimulationResult:
    """Résultat d'une simulation de profil en profondeur."""
    depth: np.ndarray                          # profondeurs (Å), 1D
    intensity: Dict[str, np.ndarray]           # intensité simulée par élément
    concentration: Dict[str, np.ndarray]       # concentration atomique (%) par élément
    roughness: np.ndarray                      # profil de rugosité (Å)
    layer_boundaries: Dict[str, float]         # profondeur du bas de chaque couche (Å, depuis la surface)


# ---------------------------------------------------------------------------
# Étapes de calcul
# ---------------------------------------------------------------------------

def layer_indices_at_depth(depth: np.ndarray, layers: List[Layer]) -> np.ndarray:
    """Retourne, pour chaque profondeur, l'index de la couche correspondante
    dans la liste `layers` (0 = couche la plus profonde)."""
    surface_order = list(reversed(layers))  # couche la plus superficielle d'abord
    bounds = np.cumsum([l.thickness for l in surface_order])  # bornes depuis la surface
    pos = np.searchsorted(bounds, depth, side="right")
    pos = np.clip(pos, 0, len(surface_order) - 1)
    return len(layers) - 1 - pos


def compute_mass_concentrations(model: XPSModel) -> Dict[str, Dict[str, float]]:
    """Concentration massique de chaque élément dans chaque couche."""
    mass_conc: Dict[str, Dict[str, float]] = {}
    for layer in model.layers:
        total = sum(
            layer.concentrations.get(e.name, 0.0) * e.atomic_mass
            for e in model.elements
        )
        for e in model.elements:
            c = layer.concentrations.get(e.name, 0.0)
            mass_conc.setdefault(e.name, {})[layer.name] = (
                c * e.atomic_mass / total if total > 0 else 0.0
            )
    return mass_conc


def compute_i0(model: XPSModel) -> Dict[str, Dict[str, float]]:
    """Intensité 'libre' I0 de chaque élément dans chaque couche
    (intensité sans atténuation par les couches supérieures)."""
    mass_conc = compute_mass_concentrations(model)
    i0: Dict[str, Dict[str, float]] = {}
    for e in model.elements:
        i0[e.name] = {}
        for layer in model.layers:
            i0[e.name][layer.name] = (
                mass_conc[e.name][layer.name]
                * layer.density
                / e.atomic_mass
                * AVOGADRO
                * model.iref
                * e.rsf
                * e.tf
            )
    return i0


def number_of_points(model: XPSModel) -> int:
    """Nombre de points du profil simulé (pas de model.depth_step Å).

    Si model.depth_max > 0 : profondeur max fixée par l'utilisateur (Å).
    Sinon, convention du code original : le double de l'épaisseur totale
    des couches superficielles (toutes sauf la première, considérée comme le
    substrat semi-infini), ce qui garantit d'atteindre le plateau du substrat.
    """
    if model.depth_max and model.depth_max > 0:
        limit = model.depth_max
    else:
        limit = round(sum(l.thickness for l in model.layers[1:]) * 2)
    return int(round(limit / model.depth_step)) + 1


def overall_roughness_profile(model: XPSModel, n_points: int, step: float = DEFAULT_DEPTH_STEP) -> np.ndarray:
    """Profil de rugosité 'lissé' entre les couches, en Å. Tout le calcul est en Å.

    Pour chaque pas de profondeur d = i*step, on interpole linéairement ou
    sinusoïdalement entre la rugosité de la couche courante et celle de la couche
    suivante. Si model.ion_mixing > 0, on ajoute la croissance du mélange ionique
    avec la profondeur abrasée : sigma^2(z) = sigma0(z)^2 + ion_mixing * z.
    """
    layers = model.layers
    names = [l.name for l in layers]
    # épaisseur cumulée depuis chaque couche jusqu'au substrat (comme le code original)
    cumul = {}
    for k, name in enumerate(names):
        cumul[name] = sum(l.thickness for l in layers[k:])
    thick = {l.name: l.thickness for l in layers}
    rough = {l.name: l.roughness for l in layers}

    out = np.zeros(n_points)
    r = layers[-1].roughness  # valeur de repli si aucune couche ne correspond
    for i in range(n_points):
        d = i * step  # profondeur en Å
        for j in range(len(names)):
            if d < cumul[names[j]] - thick[names[j]] / 2:
                if cumul[names[j]] != thick[names[j]] and j + 1 < len(names):
                    if model.roughness_smooth_type == "linear":
                        r = rough[names[j]] - (
                            (rough[names[j + 1]] - rough[names[j]])
                            * (cumul[names[j]] - thick[names[j]] / 2 - d)
                            / (cumul[names[j + 1]] - thick[names[j + 1]] / 2
                               - cumul[names[j]] + thick[names[j]] / 2)
                        )
                    else:  # "sine"
                        A = (rough[names[j]] - rough[names[j + 1]]) / 2
                        periode = (cumul[names[j]] - thick[names[j]] / 2
                                   - cumul[names[j + 1]] + thick[names[j + 1]] / 2) * 2
                        B = 2 * math.pi / periode
                        demarage = (2 * cumul[names[j + 1]] - thick[names[j + 1]] / 2
                                    + thick[names[j]] / 2) / 2
                        C = B * demarage
                        D = rough[names[j + 1]] + A
                        r = A * math.sin(B * d - C) + D
                else:
                    r = rough[names[j]]
        out[i] = math.sqrt(r * r + model.ion_mixing * d)
    return out


def _gaussian_kernel(v: np.ndarray, sigma: float) -> np.ndarray:
    """Noyau gaussien normalisé, évalué aux déplacements `v` (en Å)."""
    return np.exp(-(v ** 2) / (2.0 * sigma * sigma)) / (sigma * math.sqrt(2.0 * math.pi))


def _kernel(v: np.ndarray, sigma: float, kind: str) -> np.ndarray:
    """Noyau de lissage selon le modèle de rugosité choisi (v en Å)."""
    if kind == "gaussian":
        return _gaussian_kernel(v, sigma)
    if kind == "laplace":  # exponentielle double : queues exponentielles, pointe centrale
        return np.exp(-np.abs(v) / sigma) / (2.0 * sigma)
    if kind == "exponential":  # exponentielle simple vers les v >= 0 (queue vers le volume)
        return np.where(v >= 0, np.exp(-v / sigma) / sigma, 0.0)
    if kind == "linear":  # zone de mélange complet uniforme sur la fenêtre
        return np.full(v.shape, 1.0 / v.size)
    raise ValueError(f"Modèle de rugosité inconnu : {kind}")


def apply_roughness(row: np.ndarray, roughness: np.ndarray, kind: str = "gaussian",
                    step: float = DEFAULT_DEPTH_STEP) -> np.ndarray:
    """Lisse un profil 1D avec le noyau choisi, de largeur = rugosité locale. Calcul en Å.

    - 'gaussian' : comportement identique à la triple boucle du code original
      (fenêtre [-w, w) avec gestion des bords historique), quand step = 0.1 Å.
    - autres modèles : fenêtre rognée aux bords du tableau et noyau renormalisé,
      ce qui conserve la masse (somme du profil).
    """
    n = len(row)
    if kind == "none":
        return row.copy()
    if kind == "gaussian":
        return smooth_profile(row, roughness, step)
    out = np.zeros(n)
    for h in range(n):
        rA = roughness[h]               # rugosité en Å
        if rA <= 0:
            out[h] = row[h]
            continue
        sigma = rA                       # sigma en Å
        w = int(ROUGHNESS_WINDOW * rA * DEFAULT_DEPTH_STEP / step)  # demi-fenêtre en nombre de pas (4 sigma)
        lo = max(-w, -h)
        hi = min(w, n - h)  # fenêtre rognée : v (en pas) dans [lo, hi)
        v = np.arange(lo, hi)
        k = _kernel(v * step, sigma, kind) * step  # noyau (densité en 1/Å) × pas
        out[h] = np.dot(k, row[h + v]) / k.sum()   # noyau renormalisé
    return out


def smooth_profile(row: np.ndarray, roughness: np.ndarray, step: float = DEFAULT_DEPTH_STEP) -> np.ndarray:
    """Lisse un profil 1D par une gaussienne de largeur égale à la rugosité locale. Calcul en Å.

    Équivalent vectorisé de la double boucle du code original (mêmes résultats pour step = 0.1 Å).
    """
    n = len(row)
    out = np.zeros(n)
    for h in range(n):
        rA = roughness[h]               # rugosité en Å
        if rA <= 0:
            out[h] = row[h]
            continue
        sigma = rA                      # sigma en Å
        w = int(ROUGHNESS_WINDOW * rA * DEFAULT_DEPTH_STEP / step)  # demi-fenêtre en nombre de pas (4 sigma)
        if w > h:
            v1 = np.arange(-w, -h)
            v2 = np.arange(-h, w)
            out[h] = (_gaussian_kernel(v1 * step, sigma).sum() * step * row[h]
                      + np.dot(_gaussian_kernel(v2 * step, sigma) * step, row[h + v2]))
        elif h > n - 1 - w:
            v1 = np.arange(-w, n - h)
            v2 = np.arange(n - h, n)
            out[h] = (np.dot(_gaussian_kernel(v1 * step, sigma) * step, row[h + v1])
                      + _gaussian_kernel(v2 * step, sigma).sum() * step * row[-1])
        else:
            v = np.arange(-w, w)
            out[h] = np.dot(_gaussian_kernel(v * step, sigma) * step, row[h + v])
    return out


def intensity_profile(i0: np.ndarray, imfp: np.ndarray, theta: float,
                      step: float = DEFAULT_DEPTH_STEP) -> np.ndarray:
    """Calcule le profil d'intensité d'un élément.

    Le signal à la profondeur i reçoit les contributions des couches plus
    profondes p >= i, atténuées par exp(-(distance)/(IMFP(p).cos(theta))).
    La récurrence descendante est stable numériquement et vectorisée sur les
    éléments (équivalente à la double boucle du code original).

    La dernière tranche (fond du profil) est traitée comme un substrat
    semi-infini : son facteur d'atténuation est posé à exp(0) = 1 et son
    terme d'émission à 0, donc elle contribue par son I0 complet. C'est
    l'explicitation de la valeur arbitraire 5000 du code original (avec
    dz = 5000 Å, exp(-5000/(lambda.cos(theta))) est nul en pratique).
    """
    n = len(i0)
    cos_t = math.cos(theta)
    a = np.exp(-np.full(n, step) / (imfp * cos_t))  # facteur d'atténuation par pas de `step` Å
    a[-1] = 0.0  # substrat semi-infini en fond de profil : émission complète de I0[-1]
    I = np.zeros(n)
    for i in range(n - 1, -1, -1):
        I[i] = i0[i] * (1.0 - a[i]) + a[i] * (I[i + 1] if i + 1 < n else 0.0)
    return I


# ---------------------------------------------------------------------------
# Simulation complète
# ---------------------------------------------------------------------------

def simulate(model: XPSModel) -> SimulationResult:
    """Lance la simulation complète et retourne le profil en profondeur."""
    layers = model.layers
    elements = model.elements
    n = number_of_points(model)
    depth = np.arange(n) * model.depth_step
    idx = layer_indices_at_depth(depth, layers)

    # Profils 'carrés' (sans rugosité) : une valeur par élément et par pas de profondeur
    atconc_vals = np.array([[l.concentrations.get(e.name, 0.0) for l in layers] for e in elements])
    if model.auto_imfp:
        # IMFP calculés automatiquement (TPP-2M / Seah-Dench) à partir des compositions
        import xps_imfp
        imfp_dict = xps_imfp.compute_imfp_matrix(model, source=model.xray_source, method=model.imfp_method)
        imfp_vals = np.array([[imfp_dict[e.name][l.name] for l in layers] for e in elements])
    else:
        imfp_vals = np.array([[l.imfp.get(e.name, np.nan) for l in layers] for e in elements])
    i0_dict = compute_i0(model)
    i0_vals = np.array([[i0_dict[e.name][l.name] for l in layers] for e in elements])

    atconc = atconc_vals[:, idx]
    imfp = imfp_vals[:, idx]
    i0 = i0_vals[:, idx]

    # Rugosité : lissage des profils selon le modèle choisi
    roughness = overall_roughness_profile(model, n, model.depth_step)
    kind = model.roughness_model
    atconc_s = np.vstack([apply_roughness(row, roughness, kind, model.depth_step) for row in atconc])
    imfp_s = np.vstack([apply_roughness(row, roughness, kind, model.depth_step) for row in imfp])
    i0_s = np.vstack([apply_roughness(row, roughness, kind, model.depth_step) for row in i0])

    # Vérification : la rugosité ne doit pas dénaturer la composition (100 % ± 1)
    totals = atconc_s.sum(axis=0)
    if np.any(totals < 99.0) or np.any(totals > 101.0):
        raise ValueError("Atomic concentration doesn't add up to 100% after roughness smoothing")

    # Intensité XPS de chaque élément en fonction de la profondeur
    theta = math.radians(model.theta_deg)
    intensity = np.vstack([intensity_profile(i0_s[e], imfp_s[e], theta, model.depth_step)
                           for e in range(len(elements))])

    # Bornes des couches mesurées depuis la surface
    surface_order = list(reversed(layers))
    bounds = np.cumsum([l.thickness for l in surface_order])
    layer_boundaries = {l.name: float(b) for l, b in zip(surface_order, bounds)}

    return SimulationResult(
        depth=depth,
        intensity={e.name: intensity[k] for k, e in enumerate(elements)},
        concentration={e.name: atconc_s[k] for k, e in enumerate(elements)},
        roughness=roughness,
        layer_boundaries=layer_boundaries,
    )


# ---------------------------------------------------------------------------
# Données expérimentales
# ---------------------------------------------------------------------------

def load_experimental_data(path: str, etch_rate: float, columns: List[str]):
    """Charge un fichier de profil XPS (export CasaXPS, séparateur tabulation,
    2 lignes d'en-tête) et convertit le temps d'abrasion en profondeur (Å)."""
    import pandas as pd

    header = pd.read_csv(path, engine="python", encoding="utf-8", sep="\t",
                         nrows=2, header=None)
    data = pd.read_csv(path, engine="python", encoding="utf-8", sep="\t",
                       names=header.iloc[0] + "-" + header.iloc[1], header=2)
    data.columns = columns
    data[columns[0]] = data[columns[0]] * etch_rate  # temps d'abrasion -> profondeur (Å)
    return data


# ---------------------------------------------------------------------------
# Sauvegarde / chargement du modèle (JSON)
# ---------------------------------------------------------------------------

def save_model(model: XPSModel, path: str) -> None:
    data = {
        "theta_deg": model.theta_deg,
        "iref": model.iref,
        "etch_rate": model.etch_rate,
        "roughness_smooth_type": model.roughness_smooth_type,
        "auto_imfp": model.auto_imfp,
        "imfp_method": model.imfp_method,
        "xray_source": model.xray_source,
        "roughness_model": model.roughness_model,
        "ion_mixing": model.ion_mixing,
        "depth_max": model.depth_max,
        "depth_step": model.depth_step,
        "elements": [asdict(e) for e in model.elements],
        "layers": [asdict(l) for l in model.layers],
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def load_model(path: str) -> XPSModel:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    elements = [Element(**e) for e in data["elements"]]
    layers = [Layer(**l) for l in data["layers"]]
    return XPSModel(
        layers=layers,
        elements=elements,
        theta_deg=data.get("theta_deg", DEFAULT_THETA_DEG),
        iref=data.get("iref", DEFAULT_IREF),
        etch_rate=data.get("etch_rate", DEFAULT_ETCH_RATE),
        roughness_smooth_type=data.get("roughness_smooth_type", "sine"),
        auto_imfp=data.get("auto_imfp", False),
        imfp_method=data.get("imfp_method", "auto"),
        xray_source=data.get("xray_source", "Al Ka"),
        roughness_model=data.get("roughness_model", "gaussian"),
        ion_mixing=data.get("ion_mixing", 0.0),
        depth_max=data.get("depth_max", 0.0),
        depth_step=data.get("depth_step", DEFAULT_DEPTH_STEP),
    )


# ---------------------------------------------------------------------------
# Modèle exemple (valeurs du code original)
# ---------------------------------------------------------------------------

def default_model() -> XPSModel:
    """Modèle multicouche exemple, identique aux données du code original."""
    elements = [
        Element("C",      rsf=0.314, tf=138928, atomic_mass=12),
        Element("CrMet",  rsf=1.78,  tf=139375, atomic_mass=52),
        Element("CrOxHy", rsf=1.78,  tf=139375, atomic_mass=52),
        Element("FeMet",  rsf=0.946, tf=139560, atomic_mass=55.8),
        Element("FeOxHy", rsf=0.946, tf=139560, atomic_mass=55.8),
        Element("NiMet",  rsf=2.53,  tf=139695, atomic_mass=58.7),
        Element("O",      rsf=0.733, tf=139310, atomic_mass=16),
    ]
    imfp = {
        "C":      {"layer0": 18.9, "layer1": 18.2, "layer2": 27.1, "layer3": 23.6, "layer4": 31.1},
        "CrMet":  {"layer0": 15.3, "layer1": 14.8, "layer2": 21.9, "layer3": 19.1, "layer4": 26.7},
        "CrOxHy": {"layer0": 15.3, "layer1": 14.8, "layer2": 21.9, "layer3": 19.1, "layer4": 26.7},
        "FeMet":  {"layer0": 13.5, "layer1": 13.0, "layer2": 19.3, "layer3": 16.8, "layer4": 23.4},
        "FeOxHy": {"layer0": 13.5, "layer1": 13.0, "layer2": 19.3, "layer3": 16.8, "layer4": 23.4},
        "NiMet":  {"layer0": 11.8, "layer1": 11.4, "layer2": 16.8, "layer3": 14.7, "layer4": 20.4},
        "O":      {"layer0": 15.9, "layer1": 15.3, "layer2": 22.8, "layer3": 19.8, "layer4": 27.7},
    }
    conc = {
        "C":      {"layer0": 0,    "layer1": 0,  "layer2": 0,  "layer3": 0,  "layer4": 100},
        "CrMet":  {"layer0": 14.4, "layer1": 10, "layer2": 0,  "layer3": 0,  "layer4": 0},
        "CrOxHy": {"layer0": 0,    "layer1": 3,  "layer2": 19, "layer3": 2,  "layer4": 0},
        "FeMet":  {"layer0": 73.8, "layer1": 56, "layer2": 0,  "layer3": 0,  "layer4": 0},
        "FeOxHy": {"layer0": 0,    "layer1": 4,  "layer2": 22, "layer3": 31, "layer4": 0},
        "NiMet":  {"layer0": 11.8, "layer1": 15, "layer2": 0,  "layer3": 0,  "layer4": 0},
        "O":      {"layer0": 0,    "layer1": 12, "layer2": 59, "layer3": 67, "layer4": 0},
    }
    layers = [
        Layer("layer0", thickness=55, roughness=0.5, density=8.0, concentrations={e: conc[e]["layer0"] for e in conc}, imfp={e: imfp[e]["layer0"] for e in imfp}),
        Layer("layer1", thickness=19, roughness=5,   density=7.6, concentrations={e: conc[e]["layer1"] for e in conc}, imfp={e: imfp[e]["layer1"] for e in imfp}),
        Layer("layer2", thickness=14, roughness=5,   density=5.8, concentrations={e: conc[e]["layer2"] for e in conc}, imfp={e: imfp[e]["layer2"] for e in imfp}),
        Layer("layer3", thickness=17, roughness=5,   density=5.6, concentrations={e: conc[e]["layer3"] for e in conc}, imfp={e: imfp[e]["layer3"] for e in imfp}),
        Layer("layer4", thickness=2,  roughness=5,   density=2.0, concentrations={e: conc[e]["layer4"] for e in conc}, imfp={e: imfp[e]["layer4"] for e in imfp}),
    ]
    return XPSModel(layers=layers, elements=elements)


if __name__ == "__main__":
    # Petit démo en ligne de commande : simule le modèle exemple et affiche un résumé.
    result = simulate(default_model())
    print(f"Profondeur simulée : 0 à {result.depth[-1]:.1f} Å ({len(result.depth)} points)")
    for name, curve in result.intensity.items():
        print(f"  {name:7s} intensité max = {curve.max():.4e}")
