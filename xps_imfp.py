
# -*- coding: utf-8 -*-
"""
xps_imfp.py
===========
Calcul automatique du libre parcours moyen inélastique (IMFP, en Å) de chaque
élément dans chaque couche, à partir de la composition de la couche.

Trois niveaux de précision, du plus précis au plus universel :

  1. "tpp2m"      : équation TPP-2M (Tanuma, Powell, Penn), recommandée par le
                    NIST SRD 71. Nécessite 4 paramètres (beta, gamma, C, D) +
                    Nv, M, rho par matériau. Les paramètres sont lus dans un
                    fichier JSON (tpp2m_params.json) que l'on peut remplir en
                    exportant la base NIST SRD 71 (ou le calculateur TPP-2M de
                    QUASES/xpslibrary) sur une machine connectée à internet.
  2. "seah-dench": équation universelle de Seah & Dench (S3), valable pour
                    N'IMPORTE QUEL matériau connaissant seulement sa masse
                    molaire M et sa densité rho. Moins précise (~20-50 % à
                    haute énergie), mais fonctionne hors ligne pour tout composé.
  3. "auto"       : TPP-2M si les paramètres du matériau sont connus, sinon
                    Seah-Dench (comportement par défaut).

Règle de mélange pour une couche contenant plusieurs composés :
    1/lambda_couche(E) = somme_i (x_i / lambda_i(E))
(moyenne harmonique, physiquement correcte car les probabilités de diffusion
inélastique sont additives), avec x_i = fraction atomique du composé i.

L'énergie cinétique de l'électron dépend de la raie analysée :
    E_cin = h.nu (source) - E_liaison (raie) - phi (work function, défaut 0)

Module en Python pur (math uniquement), testable sans numpy.
"""

from __future__ import annotations

import json
import math
import os
from typing import Dict, Optional

AVOGADRO = 6.02e23

# Sources de rayons X usuelles (énergie en eV)
XRAY_SOURCES = {"Al Ka": 1486.6, "Mg Ka": 1253.6}

# Work function de l'analyseur (eV). Par défaut 0 : énergie cinétique mesurée
# au-dessus du niveau de Fermi, convention usuelle des tables TPP-2M.
WORK_FUNCTION = 0.0

# Énergies de liaison (eV) des raies usuelles en XPS (référencées au niveau de Fermi)
CORE_LEVEL_BE = {
    "C": 284.8, "O": 532.0, "Cr": 576.5, "Fe": 710.8, "Ni": 852.7,
    "Si": 99.5, "Al": 72.9, "Ti": 453.8, "Mn": 641.0, "Cu": 932.6,
    "Zn": 1021.8, "S": 164.0, "N": 400.0, "F": 685.0, "Na": 1071.0,
}

# Matériaux (composés) par défaut : masse molaire (g/mol) et densité (g/cm3).
# Le bloc "tpp2m" optionnel contient les paramètres TPP-2M (beta, gamma, C, D, Nv).
DEFAULT_COMPOUNDS = {
    "Fe":      {"molar_mass": 55.845, "density": 7.874, "tpp2m": None},
    "Cr":      {"molar_mass": 51.996, "density": 7.19,  "tpp2m": None},
    "Ni":      {"molar_mass": 58.693, "density": 8.908, "tpp2m": None},
    "C":       {"molar_mass": 12.011, "density": 2.26,  "tpp2m": None},   # graphite
    "Fe2O3":   {"molar_mass": 159.69, "density": 5.24,  "tpp2m": None},
    "FeOOH":   {"molar_mass": 88.85,  "density": 4.26,  "tpp2m": None},
    "Cr2O3":   {"molar_mass": 151.99, "density": 5.22,  "tpp2m": None},
    "CrOOH":   {"molar_mass": 87.0,   "density": 4.0,   "tpp2m": None},
    "NiO":     {"molar_mass": 74.69,  "density": 6.67,  "tpp2m": None},
    "SiO2":    {"molar_mass": 60.08,  "density": 2.65,  "tpp2m": None},
    "Al2O3":   {"molar_mass": 101.96, "density": 3.95,  "tpp2m": None},
    "TiO2":    {"molar_mass": 79.87,  "density": 4.23,  "tpp2m": None},
}

# Correspondance pseudo-élément du modèle -> matériau (composé) pour le IMFP.
# Ex. "FeMet" = fer métal, "FeOxHy" = oxyhydroxyde de fer, etc.
DEFAULT_ELEMENT_MAP = {
    "FeMet": "Fe", "CrMet": "Cr", "NiMet": "Ni", "C": "C",
    "FeOxHy": "FeOOH", "CrOxHy": "Cr2O3", "O": "Fe2O3",
}


# ---------------------------------------------------------------------------
# Formules de IMFP (résultat en nm)
# ---------------------------------------------------------------------------

def tpp2m_lambda(energy_eV: float, params: dict) -> float:
    """Équation TPP-2M (Tanuma, Powell, Penn). Retourne le IMFP en nm.

    lambda = E / (Ep^2 * [beta*ln(gamma*E) - C/E + D/E^2])
    avec Ep = 28.816 * sqrt(Nv * rho / M)  (énergie plasma, eV)
    params = {"beta": eV^-2, "gamma": eV^-1, "C": eV, "D": eV^2, "Nv": -, "M": g/mol, "rho": g/cm3}
    """
    beta, gamma, C, D = params["beta"], params["gamma"], params["C"], params["D"]
    Nv, M, rho = params["Nv"], params["M"], params["rho"]
    Ep = 28.816 * math.sqrt(Nv * rho / M)
    denom = Ep ** 2 * (beta * math.log(gamma * energy_eV) - C / energy_eV + D / energy_eV ** 2)
    return energy_eV / denom


def seah_dench_lambda(energy_eV: float, molar_mass: float, density: float) -> float:
    """Équation universelle de Seah & Dench (S3). Retourne le IMFP en nm.

    lambda[nm] = (538/E^2 + 0.41*sqrt(a*E)) / rho
    avec E en eV, rho en g/cm3, et a = espacement atomique en Å
    a = (M / (rho * Na))^(1/3) * 1e8.
    Valable pour tout matériau, précision ~20 % au-delà de ~100 eV.
    """
    a_A = (molar_mass / (density * AVOGADRO)) ** (1.0 / 3.0) * 1e8  # Å
    return (538.0 / energy_eV ** 2 + 0.41 * math.sqrt(a_A * energy_eV)) / density


def compound_lambda(energy_eV: float, compound: dict, method: str = "auto") -> float:
    """IMFP (nm) d'un matériau à l'énergie donnée, selon la méthode demandée."""
    if method in ("tpp2m", "auto") and compound.get("tpp2m"):
        return tpp2m_lambda(energy_eV, compound["tpp2m"])
    return seah_dench_lambda(energy_eV, compound["molar_mass"], compound["density"])


# ---------------------------------------------------------------------------
# Énergie cinétique et mélange
# ---------------------------------------------------------------------------

def element_binding_energy(element_name: str) -> float:
    """Énergie de liaison de la raie usuelle d'un (pseudo-)élément.

    'FeMet' -> raie du fer, 'FeOxHy' -> raie du fer, etc. """
    if element_name in CORE_LEVEL_BE:
        return CORE_LEVEL_BE[element_name]
    for symbol, be in CORE_LEVEL_BE.items():
        if element_name.startswith(symbol):
            return be
    raise KeyError(f"Pas d'énergie de liaison connue pour '{element_name}' "
                   f"(ajoute-la dans CORE_LEVEL_BE)")


def kinetic_energy(element_name: str, source: str = "Al Ka", work_function: float = WORK_FUNCTION) -> float:
    """Énergie cinétique (eV) du photoélectron de la raie de l'élément."""
    return XRAY_SOURCES[source] - element_binding_energy(element_name) - work_function


def layer_lambda(energy_eV: float, concentrations: Dict[str, float],
                 compounds: Dict[str, dict], element_map: Dict[str, str],
                 method: str = "auto") -> float:
    """IMFP (nm) de la couche à l'énergie donnée, par mélange harmonique."""
    total = sum(concentrations.values())
    if total <= 0:
        raise ValueError("Couche de composition nulle")
    inv = 0.0
    for pe, conc in concentrations.items():
        if conc <= 0:
            continue
        comp_name = element_map.get(pe, pe)
        comp = compounds.get(comp_name)
        if comp is None:
            raise KeyError(f"Composé '{comp_name}' (pseudo-élément '{pe}') inconnu : "
                           f"ajoute-le dans la table des composés")
        lam = compound_lambda(energy_eV, comp, method)  # nm
        inv += (conc / total) / lam
    return 1.0 / inv  # nm


# ---------------------------------------------------------------------------
# Calcul complet : IMFP[élément][couche] en Å
# ---------------------------------------------------------------------------

def compute_imfp_matrix(model, source: str = "Al Ka", method: str = "auto",
                        compounds: Optional[Dict[str, dict]] = None,
                        element_map: Optional[Dict[str, str]] = None) -> Dict[str, Dict[str, float]]:
    """Retourne imfp[element][couche] en Å, calculé automatiquement."""
    if compounds is None:
        compounds = load_compounds()
    if element_map is None:
        element_map = dict(DEFAULT_ELEMENT_MAP)
    out: Dict[str, Dict[str, float]] = {}
    for e in model.elements:
        ekin = kinetic_energy(e.name, source)
        out[e.name] = {}
        for layer in model.layers:
            lam_nm = layer_lambda(ekin, layer.concentrations, compounds, element_map, method)
            out[e.name][layer.name] = lam_nm * 10.0  # nm -> Å
    return out


# ---------------------------------------------------------------------------
# Paramètres TPP-2M : fichier JSON local + téléchargement à la demande
# ---------------------------------------------------------------------------

DEFAULT_PARAMS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tpp2m_params.json")

# URL de téléchargement des paramètres TPP-2M (à adapter si besoin).
# Sources possibles : base NIST SRD 71, calculateur TPP-2M QUASES (xpslibrary).
NIST_SRD71_URL = "https://www.nist.gov/srd/nist-standard-reference-database-71"
TPP2M_CALCULATOR_URL = "https://xpslibrary.com/wp-content/uploads/2019/08/QUASES-IMFP_TPP2M.zip"


def load_compounds(path: str = DEFAULT_PARAMS_FILE) -> Dict[str, dict]:
    """Charge la table des composés ; complète avec les valeurs par défaut."""
    compounds = {k: dict(v) for k, v in DEFAULT_COMPOUNDS.items()}
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            extra = json.load(f)
        for name, data in extra.items():
            compounds[name] = data
    return compounds


def save_compounds(compounds: Dict[str, dict], path: str = DEFAULT_PARAMS_FILE) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(compounds, f, indent=2, ensure_ascii=False)


def fetch_nist_params(dest: str = DEFAULT_PARAMS_FILE, url: str = TPP2M_CALCULATOR_URL) -> str:
    """Télécharge les paramètres TPP-2M depuis internet (à appeler sur une machine
    connectée). Le résultat est mis en cache dans `dest`.

    Lève RuntimeError si la machine n'a pas accès à internet.
    """
    import urllib.request
    try:
        with urllib.request.urlopen(url, timeout=30) as resp:  # noqa: S310 (URL configurable)
            data = resp.read()
    except Exception as exc:
        raise RuntimeError(
            "Téléchargement impossible (pas d'accès internet depuis cette machine). "
            "Exporte les paramètres TPP-2M depuis la base NIST SRD 71 "
            f"({NIST_SRD71_URL}) ou le calculateur QUASES, et remplis {dest}."
        ) from exc
    with open(dest, "wb") as f:
        f.write(data)
    return dest
