

# -*- coding: utf-8 -*-
"""
xps_fit.py
==========
Ajustement (fit) d'un modèle de couches XPS sur des données expérimentales
de profil en profondeur.

Deux garanties importantes :
  1. NOMBRE DE COUCHES FIXÉ : le fit ne peut ni ajouter ni retirer de couche.
     Il travaille uniquement sur les paramètres des couches existantes
     (épaisseur, rugosité, densité, composition) et sur les paramètres
     globaux. Le nombre de couches du modèle initial est conservé.
  2. PARAMÈTRES COCHABLES : chaque famille de paramètres peut être activée
     ou non dans la FitConfig (épaisseurs, rugosités, densités, concentrations,
     angle, taux d'abrasion, IRef). On peut aussi désactiver l'épaisseur
     couche par couche.

Contrainte physique : les concentrations atomiques d'une couche somment
toujours à 100 % (paramétrage softmax).

Optimiseur : scipy.optimize.least_squares s'il est disponible, sinon un
Nelder-Mead maison (aucune dépendance supplémentaire).

Dépendances : numpy (calcul), scipy (optionnel), xps_model.py.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, TYPE_CHECKING

if TYPE_CHECKING:  # import statique pour les éditeurs, import réel paresseux dans le code
    import xps_model as xm


# ---------------------------------------------------------------------------
# Configuration du fit
# ---------------------------------------------------------------------------

@dataclass
class FitConfig:
    """Quels paramètres ont le droit de varier pendant le fit."""
    fit_thickness: bool = True            # épaisseurs des couches
    fit_roughness: bool = False           # rugosités des couches
    fit_density: bool = False             # densités des couches
    fit_concentrations: bool = True       # compositions atomiques (somme = 100 %)
    fit_theta: bool = False               # angle d'analyse (°)
    fit_etch_rate: bool = False           # taux d'abrasion (Å/s)
    fit_iref: bool = False                # intensité de référence
    # Par couche : l'épaisseur de cette couche est-elle ajustable ?
    # (une couche absente du dictionnaire est considérée comme ajustable)
    layer_thickness_enabled: Dict[str, bool] = field(default_factory=dict)
    normalize: bool = True                # normalise chaque courbe par son max expérimental
    max_iterations: int = 300             # nombre max d'itérations de l'optimiseur


@dataclass
class FitResult:
    """Résultat d'un fit."""
    best_model: "xm.XPSModel"             # modèle ajusté (même nombre de couches)
    initial_cost: float                   # coût (somme des résidus au carré) avant fit
    final_cost: float                     # coût après fit
    iterations: int                       # itérations effectuées
    message: str                          # message de l'optimiseur
    residuals: List[float]                # résidus finaux (simulation - expérimental)


# ---------------------------------------------------------------------------
# Espace des paramètres : vecteur libre <-> modèle
# ---------------------------------------------------------------------------

# Bornes des paramètres ajustables
BOUNDS = {
    "thickness": (1.0, 1000.0),     # Å
    "roughness": (0.0, 30.0),       # Å
    "density": (0.5, 20.0),         # g/cm3
    "conc_logit": (-8.0, 8.0),      # logits softmax des concentrations
    "theta": (5.0, 85.0),           # degrés
    "etch_rate": (0.001, 1.0),      # Å/s
    "iref": (1e-26, 1e-24),         # intensité de référence
}


def _softmax_percent(logits: List[float]) -> List[float]:
    """Softmax ramené en pourcentage (somme = 100)."""
    m = max(logits)
    exps = [math.exp(v - m) for v in logits]
    total = sum(exps)
    return [100.0 * e / total for e in exps]


class ParameterSpace:
    """Définit quelles composantes du modèle sont ajustables, avec leurs bornes.

    Le nombre de couches du modèle est une constante de l'espace : il ne fait
    jamais partie des paramètres libres.
    """

    def __init__(self, model: "xm.XPSModel", config: FitConfig):
        self.config = config
        self.entries: List[dict] = []  # chaque entrée : kind, layer?, element?, lo, hi
        for layer in model.layers:
            if config.fit_thickness and config.layer_thickness_enabled.get(layer.name, True):
                self.entries.append({"kind": "thickness", "layer": layer.name,
                                     **dict(zip(("lo", "hi"), BOUNDS["thickness"]))})
            if config.fit_roughness:
                self.entries.append({"kind": "roughness", "layer": layer.name,
                                     **dict(zip(("lo", "hi"), BOUNDS["roughness"]))})
            if config.fit_density:
                self.entries.append({"kind": "density", "layer": layer.name,
                                     **dict(zip(("lo", "hi"), BOUNDS["density"]))})
            if config.fit_concentrations and len(model.elements) > 1:
                # n-1 logits libres par couche (le dernier logit est fixé à 0)
                for el in model.elements[:-1]:
                    self.entries.append({"kind": "conc_logit", "layer": layer.name, "element": el.name,
                                         **dict(zip(("lo", "hi"), BOUNDS["conc_logit"]))})
        if config.fit_theta:
            self.entries.append({"kind": "theta", **dict(zip(("lo", "hi"), BOUNDS["theta"]))})
        if config.fit_etch_rate:
            self.entries.append({"kind": "etch_rate", **dict(zip(("lo", "hi"), BOUNDS["etch_rate"]))})
        if config.fit_iref:
            self.entries.append({"kind": "iref", **dict(zip(("lo", "hi"), BOUNDS["iref"]))})

    @property
    def bounds(self) -> List[tuple]:
        return [(e["lo"], e["hi"]) for e in self.entries]

    def size(self) -> int:
        return len(self.entries)

    def x0(self, model: "xm.XPSModel") -> List[float]:
        """Vecteur initial : valeur actuelle de chaque paramètre dans le modèle."""
        x = []
        layers = {l.name: l for l in model.layers}
        for e in self.entries:
            if e["kind"] == "thickness":
                x.append(layers[e["layer"]].thickness)
            elif e["kind"] == "roughness":
                x.append(layers[e["layer"]].roughness)
            elif e["kind"] == "density":
                x.append(layers[e["layer"]].density)
            elif e["kind"] == "conc_logit":
                layer = layers[e["layer"]]
                c_el = max(layer.concentrations.get(e["element"], 0.0), 1e-6)
                c_ref = max(layer.concentrations.get(model.elements[-1].name, 0.0), 1e-6)
                x.append(math.log(c_el / c_ref))
            elif e["kind"] == "theta":
                x.append(model.theta_deg)
            elif e["kind"] == "etch_rate":
                x.append(model.etch_rate)
            elif e["kind"] == "iref":
                x.append(model.iref)
        return x

    def apply(self, model: "xm.XPSModel", x: List[float]) -> "xm.XPSModel":
        """Retourne une copie du modèle avec les paramètres du vecteur x appliqués.

        Le nombre de couches et la liste des éléments sont inchangés.
        """
        new = copy.deepcopy(model)
        layers = {l.name: l for l in new.layers}
        elements = [e.name for e in new.elements]
        conc_logits: Dict[str, Dict[str, float]] = {l.name: {} for l in new.layers}
        for e, v in zip(self.entries, x):
            v = min(e["hi"], max(e["lo"], v))  # on reste dans les bornes
            if e["kind"] == "thickness":
                layers[e["layer"]].thickness = v
            elif e["kind"] == "roughness":
                layers[e["layer"]].roughness = v
            elif e["kind"] == "density":
                layers[e["layer"]].density = v
            elif e["kind"] == "conc_logit":
                conc_logits[e["layer"]][e["element"]] = v
            elif e["kind"] == "theta":
                new.theta_deg = v
            elif e["kind"] == "etch_rate":
                new.etch_rate = v
            elif e["kind"] == "iref":
                new.iref = v
        # concentrations via softmax : somme = 100 % garantie dans chaque couche
        if self.config.fit_concentrations:
            for layer in new.layers:
                logits = [conc_logits[layer.name].get(name, 0.0) for name in elements[:-1]] + [0.0]
                percents = _softmax_percent(logits)
                layer.concentrations = {name: p for name, p in zip(elements, percents)}
        return new


# ---------------------------------------------------------------------------
# Fonction de coût
# ---------------------------------------------------------------------------

def compute_residuals(model: "xm.XPSModel", exp_data, config: FitConfig) -> "list":
    """Résidus (simulation - expérimental) interpolés sur la grille expérimentale."""
    import numpy as np
    import xps_model as xm

    result = xm.simulate(model)
    depth_exp = exp_data["etch time"].to_numpy(dtype=float)
    residuals: List[float] = []
    for col in exp_data.columns:
        if col == "etch time" or col not in result.intensity:
            continue
        sim = np.interp(depth_exp, result.depth, result.intensity[col])
        exp = exp_data[col].to_numpy(dtype=float)
        if config.normalize:
            m = float(np.nanmax(np.abs(exp)))
            if m > 0:
                sim = sim / m
                exp = exp / m
        residuals.extend((sim - exp).tolist())
    return residuals


def _cost(model: "xm.XPSModel", exp_data, config: FitConfig) -> float:
    r = compute_residuals(model, exp_data, config)
    return sum(v * v for v in r)


# ---------------------------------------------------------------------------
# Optimiseur Nelder-Mead (secours si scipy est absent), en Python pur
# ---------------------------------------------------------------------------

def _clip(x: List[float], bounds: List[tuple]) -> List[float]:
    return [min(hi, max(lo, v)) for v, (lo, hi) in zip(x, bounds)]


def nelder_mead(f: Callable[[List[float]], float], x0: List[float], bounds: List[tuple],
                max_iter: int = 300, tol: float = 1e-10,
                callback: Optional[Callable[[int, float], None]] = None):
    """Minimise f(x) par la méthode du simplexe de Nelder-Mead.

    Retourne (x_best, f_best, n_iter)."""
    n = len(x0)
    simplex = [list(x0)]
    for i in range(n):
        p = list(x0)
        step = 0.05 * (bounds[i][1] - bounds[i][0])
        p[i] = min(bounds[i][1], max(bounds[i][0], p[i] + step))
        simplex.append(p)
    vals = [f(p) for p in simplex]

    n_iter = 0
    for it in range(max_iter):
        n_iter = it
        order = sorted(range(n + 1), key=lambda k: vals[k])
        simplex = [simplex[k] for k in order]
        vals = [vals[k] for k in order]
        if callback is not None:
            callback(it, vals[0])
        if max(vals) - min(vals) < tol:
            break
        centroid = [sum(simplex[k][i] for k in range(n)) / n for i in range(n)]
        worst = simplex[n]
        refl = _clip([centroid[i] + (centroid[i] - worst[i]) for i in range(n)], bounds)
        fr = f(refl)
        if vals[0] <= fr < vals[n - 1]:
            simplex[n], vals[n] = refl, fr
            continue
        if fr < vals[0]:
            expd = _clip([centroid[i] + 2.0 * (centroid[i] - worst[i]) for i in range(n)], bounds)
            fe = f(expd)
            simplex[n], vals[n] = (expd, fe) if fe < fr else (refl, fr)
            continue
        contr = _clip([centroid[i] + 0.5 * (worst[i] - centroid[i]) for i in range(n)], bounds)
        fc = f(contr)
        if fc < vals[n]:
            simplex[n], vals[n] = contr, fc
            continue
        best = simplex[0]
        for k in range(1, n + 1):
            simplex[k] = _clip([best[i] + 0.5 * (simplex[k][i] - best[i]) for i in range(n)], bounds)
            vals[k] = f(simplex[k])

    order = sorted(range(n + 1), key=lambda k: vals[k])
    return simplex[order[0]], vals[order[0]], n_iter


# ---------------------------------------------------------------------------
# Point d'entrée du fit
# ---------------------------------------------------------------------------

def run_fit(model: "xm.XPSModel", exp_data, config: Optional[FitConfig] = None,
            progress_callback: Optional[Callable[[int, float], None]] = None) -> FitResult:
    """Ajuste le modèle sur les données expérimentales.

    Le nombre de couches du modèle est strictement conservé : seules les
    valeurs des paramètres des couches existantes (et les paramètres globaux
    activés dans la config) sont modifiées.
    """
    import numpy as np

    if config is None:
        config = FitConfig()
    n_layers = len(model.layers)  # contrainte : nombre de couches fixé
    if n_layers == 0:
        raise ValueError("Le modèle doit contenir au moins une couche.")

    space = ParameterSpace(model, config)
    if space.size() == 0:
        raise ValueError("Aucun paramètre n'est sélectionné pour le fit : cochez au moins une case.")

    x0 = space.x0(model)
    bounds = space.bounds
    initial_cost = _cost(model, exp_data, config)

    def cost(x):
        return _cost(space.apply(model, x), exp_data, config)

    best_x, best_cost, n_iter, message = None, None, 0, ""
    try:
        from scipy.optimize import least_squares  # type: ignore

        def resid(x):
            return np.asarray(compute_residuals(space.apply(model, x), exp_data, config))

        lo = np.array([b[0] for b in bounds])
        hi = np.array([b[1] for b in bounds])
        sol = least_squares(resid, np.asarray(x0), bounds=(lo, hi),
                            max_nfev=config.max_iterations)
        best_x, best_cost, n_iter = sol.x.tolist(), float(2.0 * sol.cost), int(sol.nfev)
        message = sol.message
    except ImportError:
        def cb(it, c):
            if progress_callback is not None:
                progress_callback(it, c)
        best_x, best_cost, n_iter = nelder_mead(cost, x0, bounds,
                                                max_iter=config.max_iterations,
                                                callback=cb)
        message = "Nelder-Mead terminé"

    best_model = space.apply(model, best_x)
    # garantie : le fit ne change jamais le nombre de couches
    assert len(best_model.layers) == n_layers, "Le nombre de couches doit rester constant"
    final_residuals = compute_residuals(best_model, exp_data, config)

    return FitResult(
        best_model=best_model,
        initial_cost=initial_cost,
        final_cost=best_cost,
        iterations=n_iter,
        message=message,
        residuals=final_residuals,
    )


# ---------------------------------------------------------------------------
# Comparaison de modèles de rugosité
# ---------------------------------------------------------------------------

def compare_roughness_models(model: "xm.XPSModel", exp_data,
                             models=("gaussian", "laplace", "exponential", "linear", "none"),
                             config: Optional[FitConfig] = None) -> dict:
    """Compare plusieurs modèles de rugosité sur les données expérimentales.

    Retourne {modele: coût (somme des résidus au carré)} ; le coût le plus
    faible indique le modèle le plus pertinent pour ces données.
    Le nombre de couches et tous les autres paramètres sont inchangés.
    """
    if config is None:
        config = FitConfig()
    results = {}
    for m in models:
        mod = copy.deepcopy(model)
        mod.roughness_model = m
        r = compute_residuals(mod, exp_data, config)
        results[m] = sum(v * v for v in r)
    return results
