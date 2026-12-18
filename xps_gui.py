



# -*- coding: utf-8 -*-
"""
xps_gui.py
==========
Interface graphique Tkinter pour la simulation de profils XPS en profondeur.

Deux onglets :
  1. "Modèle de l'échantillon" : édition des couches (épaisseur, rugosité,
     densité), des compositions atomiques, des IMFP et des éléments chimiques,
     plus les paramètres globaux. Permet de sauvegarder / charger un modèle
     (JSON) et de lancer la simulation.
  2. "Comparaison" : superpose le profil simulé aux données expérimentales
     (fichier CasaXPS tabulé), élément par élément, et permet de lancer un
     fit du modèle sur ces données (nombre de couches fixé, paramètres
     ajustables cochables/décochables).

Lancement :  python xps_gui.py
Dépendances : numpy, pandas, matplotlib, xps_model.py et xps_fit.py (même dossier).
"""

import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, simpledialog

import matplotlib
matplotlib.use("TkAgg")  # backend Tkinter pour matplotlib
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

import xps_model as xm


# ---------------------------------------------------------------------------
# Treeview éditable (double-clic sur une cellule pour la modifier)
# ---------------------------------------------------------------------------

class EditableTree(ttk.Treeview):
    def __init__(self, master, columns, **kw):
        super().__init__(master, columns=columns, show="headings", **kw)
        self._entry = None
        self.bind("<Double-1>", self._on_double_click)

    def set_headings(self, labels):
        for col, label in zip(self["columns"], labels):
            self.heading(col, text=label)
            self.column(col, width=max(80, 12 * len(label)), anchor="center")

    def _on_double_click(self, event):
        if self.identify("region", event.x, event.y) != "cell":
            return
        col = self.identify_column(event.x)
        row = self.identify_row(event.y)
        if not row:
            return
        x, y, w, h = self.bbox(row, col)
        value = self.set(row, col)
        self._entry = ttk.Entry(self)
        self._entry.place(x=x, y=y, width=w, height=h)
        self._entry.insert(0, value)
        self._entry.select_range(0, "end")
        self._entry.focus()
        self._entry.bind("<Return>", lambda e: self._validate(row, col))
        self._entry.bind("<FocusOut>", lambda e: self._validate(row, col))

    def _validate(self, row, col):
        if self._entry is not None:
            self.set(row, self._entry.get())
            self._entry.destroy()
            self._entry = None


# ---------------------------------------------------------------------------
# Onglet 1 : construction du modèle d'échantillon
# ---------------------------------------------------------------------------

class ModelTab(ttk.Frame):
    def __init__(self, master, on_simulate):
        super().__init__(master)
        self.on_simulate = on_simulate  # callback(model, result) fournie par l'application

        # --- Paramètres globaux ---
        params = ttk.LabelFrame(self, text="Paramètres globaux")
        params.pack(fill="x", padx=8, pady=4)

        ttk.Label(params, text="Angle d'analyse (°)").grid(row=0, column=0, sticky="w")
        self.theta_var = tk.StringVar(value=str(xm.DEFAULT_THETA_DEG))
        ttk.Entry(params, textvariable=self.theta_var, width=8).grid(row=0, column=1)

        ttk.Label(params, text="Taux d'abrasion (Å/s)").grid(row=0, column=2, sticky="w")
        self.etch_var = tk.StringVar(value=str(xm.DEFAULT_ETCH_RATE))
        ttk.Entry(params, textvariable=self.etch_var, width=8).grid(row=0, column=3)

        ttk.Label(params, text="IRef").grid(row=0, column=4, sticky="w")
        self.iref_var = tk.StringVar(value=str(xm.DEFAULT_IREF))
        ttk.Entry(params, textvariable=self.iref_var, width=12).grid(row=0, column=5)

        ttk.Label(params, text="Lissage rugosité").grid(row=0, column=6, sticky="w")
        self.rough_type_var = tk.StringVar(value="sine")
        ttk.Combobox(params, textvariable=self.rough_type_var, values=["sine", "linear"],
                     state="readonly", width=8).grid(row=0, column=7)

        # calcul automatique des IMFP (TPP-2M / Seah-Dench)
        self.auto_imfp_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(params, text="IMFP auto (TPP-2M/Seah-Dench)",
                        variable=self.auto_imfp_var).grid(row=1, column=0, columnspan=2, sticky="w")
        ttk.Label(params, text="Méthode").grid(row=1, column=2, sticky="w")
        self.imfp_method_var = tk.StringVar(value="auto")
        ttk.Combobox(params, textvariable=self.imfp_method_var, values=["auto", "tpp2m", "seah-dench"],
                     state="readonly", width=10).grid(row=1, column=3)
        ttk.Label(params, text="Source X").grid(row=1, column=4, sticky="w")
        self.xray_source_var = tk.StringVar(value="Al Ka")
        ttk.Combobox(params, textvariable=self.xray_source_var, values=["Al Ka", "Mg Ka"],
                     state="readonly", width=8).grid(row=1, column=5)

        ttk.Label(params, text="Modèle de rugosité").grid(row=2, column=0, sticky="w")
        self.roughness_model_var = tk.StringVar(value="gaussian")
        ttk.Combobox(params, textvariable=self.roughness_model_var,
                     values=["gaussian", "laplace", "exponential", "linear", "none"],
                     state="readonly", width=12).grid(row=2, column=1)
        ttk.Label(params, text="Mélange ionique (Å)").grid(row=2, column=2, sticky="w")
        self.ion_mixing_var = tk.StringVar(value="0.0")
        ttk.Entry(params, textvariable=self.ion_mixing_var, width=8).grid(row=2, column=3)
        ttk.Label(params, text="Profondeur max simulée (Å, 0 = auto)").grid(row=2, column=4, sticky="w")
        self.depth_max_var = tk.StringVar(value="0.0")
        ttk.Entry(params, textvariable=self.depth_max_var, width=8).grid(row=2, column=5)
        ttk.Label(params, text="Pas de simulation (Å)").grid(row=2, column=6, sticky="w")
        self.depth_step_var = tk.StringVar(value="0.1")
        ttk.Entry(params, textvariable=self.depth_step_var, width=8).grid(row=2, column=7)

        # --- Partie gauche : couches et éléments ---
        left = ttk.Frame(self)
        left.pack(side="left", fill="both", expand=True, padx=8, pady=4)

        layers_frame = ttk.LabelFrame(left, text="Couches (de la plus profonde à la plus superficielle)")
        layers_frame.pack(fill="both", expand=True, pady=4)
        self.layers_tree = EditableTree(layers_frame, columns=("name", "thick", "rough", "dens"))
        self.layers_tree.set_headings(["Nom", "Épaisseur (Å)", "Rugosité (Å)", "Densité (g/cm3)"])
        self.layers_tree.pack(side="left", fill="both", expand=True)
        sb = ttk.Scrollbar(layers_frame, command=self.layers_tree.yview)
        sb.pack(side="right", fill="y")
        self.layers_tree.configure(yscrollcommand=sb.set)
        ttk.Button(left, text="+ Ajouter une couche", command=self._add_layer).pack(anchor="w")
        ttk.Button(left, text="- Supprimer la couche sélectionnée", command=self._del_layer).pack(anchor="w")

        elem_frame = ttk.LabelFrame(left, text="Éléments chimiques")
        elem_frame.pack(fill="both", expand=True, pady=4)
        self.elem_tree = EditableTree(elem_frame, columns=("name", "rsf", "tf", "mass"))
        self.elem_tree.set_headings(["Nom", "RSF", "TF", "Masse atomique"])
        self.elem_tree.pack(side="left", fill="both", expand=True)
        sb = ttk.Scrollbar(elem_frame, command=self.elem_tree.yview)
        sb.pack(side="right", fill="y")
        self.elem_tree.configure(yscrollcommand=sb.set)
        ttk.Button(left, text="+ Ajouter un élément", command=self._add_element).pack(anchor="w")
        ttk.Button(left, text="- Supprimer l'élément sélectionné", command=self._del_element).pack(anchor="w")

        # --- Partie droite : matrices élément x couche ---
        right = ttk.Frame(self)
        right.pack(side="left", fill="both", expand=True, padx=8, pady=4)

        comp_frame = ttk.LabelFrame(right, text="Composition atomique (% at.) : lignes = éléments, colonnes = couches")
        comp_frame.pack(fill="both", expand=True, pady=4)
        self.comp_tree = EditableTree(comp_frame, columns=("element",))
        self.comp_tree.pack(side="left", fill="both", expand=True)
        sb = ttk.Scrollbar(comp_frame, command=self.comp_tree.yview)
        sb.pack(side="right", fill="y")
        self.comp_tree.configure(yscrollcommand=sb.set)

        imfp_frame = ttk.LabelFrame(right, text="Libre parcours moyen IMFP (Å) : lignes = éléments, colonnes = couches")
        imfp_frame.pack(fill="both", expand=True, pady=4)
        self.imfp_tree = EditableTree(imfp_frame, columns=("element",))
        self.imfp_tree.pack(side="left", fill="both", expand=True)
        sb = ttk.Scrollbar(imfp_frame, command=self.imfp_tree.yview)
        sb.pack(side="right", fill="y")
        self.imfp_tree.configure(yscrollcommand=sb.set)

        # --- Boutons d'action ---
        actions = ttk.Frame(self)
        actions.pack(fill="x", padx=8, pady=6)
        ttk.Button(actions, text="Charger un modèle (JSON)…", command=self._load_json).pack(side="left")
        ttk.Button(actions, text="Sauvegarder le modèle (JSON)…", command=self._save_json).pack(side="left")
        ttk.Button(actions, text="Lancer la simulation", command=self._run).pack(side="right")

    # -- gestion des couches / éléments --

    def _layer_names(self):
        return [self.layers_tree.item(r)["values"][0] for r in self.layers_tree.get_children()]

    def _element_names(self):
        return [self.elem_tree.item(r)["values"][0] for r in self.elem_tree.get_children()]

    def _add_layer(self):
        name = simpledialog.askstring("Nouvelle couche", "Nom de la couche :", parent=self)
        if not name:
            return
        thick = simpledialog.askfloat("Nouvelle couche", "Épaisseur (Å) :", parent=self, initialvalue=10)
        rough = simpledialog.askfloat("Nouvelle couche", "Rugosité (Å) :", parent=self, initialvalue=5)
        dens = simpledialog.askfloat("Nouvelle couche", "Densité (g/cm3) :", parent=self, initialvalue=8)
        if thick is None or rough is None or dens is None:
            return
        self.layers_tree.insert("", "end", iid=name, values=(name, thick, rough, dens))
        self._rebuild_matrix_trees()

    def _del_layer(self):
        for r in self.layers_tree.selection():
            self.layers_tree.delete(r)
        self._rebuild_matrix_trees()

    def _add_element(self):
        name = simpledialog.askstring("Nouvel élément", "Nom de l'élément :", parent=self)
        if not name:
            return
        rsf = simpledialog.askfloat("Nouvel élément", "RSF :", parent=self, initialvalue=1.0)
        tf = simpledialog.askfloat("Nouvel élément", "TF :", parent=self, initialvalue=139000)
        mass = simpledialog.askfloat("Nouvel élément", "Masse atomique :", parent=self, initialvalue=50)
        if rsf is None or tf is None or mass is None:
            return
        self.elem_tree.insert("", "end", iid=name, values=(name, rsf, tf, mass))
        self._rebuild_matrix_trees()

    def _del_element(self):
        for r in self.elem_tree.selection():
            self.elem_tree.delete(r)
        self._rebuild_matrix_trees()

    def _read_matrix_trees(self):
        comp, imfp = {}, {}
        for tree, store in ((self.comp_tree, comp), (self.imfp_tree, imfp)):
            cols = list(tree["columns"])[1:]
            for r in tree.get_children():
                el = tree.item(r)["values"][0]
                store[el] = {c: tree.set(r, c) for c in cols}
        return comp, imfp

    def _rebuild_matrix_trees(self):
        old_comp, old_imfp = self._read_matrix_trees()
        layer_names = self._layer_names()
        element_names = self._element_names()
        for tree, old in ((self.comp_tree, old_comp), (self.imfp_tree, old_imfp)):
            for r in tree.get_children():
                tree.delete(r)
            tree["columns"] = ("element",) + tuple(layer_names)
            tree.set_headings(["Élément"] + layer_names)
            for el in element_names:
                vals = [el] + [old.get(el, {}).get(l, 0) for l in layer_names]
                tree.insert("", "end", iid=el, values=vals)

    # -- remplissage / lecture du modèle --

    def populate(self, model: xm.XPSModel):
        self.theta_var.set(str(model.theta_deg))
        self.etch_var.set(str(model.etch_rate))
        self.iref_var.set(str(model.iref))
        self.rough_type_var.set(model.roughness_smooth_type)
        self.auto_imfp_var.set(model.auto_imfp)
        self.imfp_method_var.set(model.imfp_method)
        self.xray_source_var.set(model.xray_source)
        self.roughness_model_var.set(model.roughness_model)
        self.ion_mixing_var.set(str(model.ion_mixing))
        self.depth_max_var.set(str(model.depth_max))
        self.depth_step_var.set(str(model.depth_step))
        for r in self.layers_tree.get_children():
            self.layers_tree.delete(r)
        for l in model.layers:
            self.layers_tree.insert("", "end", iid=l.name,
                                    values=(l.name, l.thickness, l.roughness, l.density))
        for r in self.elem_tree.get_children():
            self.elem_tree.delete(r)
        for e in model.elements:
            self.elem_tree.insert("", "end", iid=e.name,
                                  values=(e.name, e.rsf, e.tf, e.atomic_mass))
        self._rebuild_matrix_trees()
        for l in model.layers:
            for e in model.elements:
                if e.name in self.comp_tree.get_children():
                    self.comp_tree.set(e.name, l.name, l.concentrations.get(e.name, 0))
                    self.imfp_tree.set(e.name, l.name, l.imfp.get(e.name, 0))

    def build_model(self) -> xm.XPSModel:
        try:
            theta = float(self.theta_var.get())
            etch = float(self.etch_var.get())
            iref = float(self.iref_var.get())
        except ValueError as exc:
            raise ValueError("Paramètres globaux invalides (angle, etch rate ou IRef)") from exc

        elements = []
        for r in self.elem_tree.get_children():
            name, rsf, tf, mass = self.elem_tree.item(r)["values"]
            elements.append(xm.Element(str(name), float(rsf), float(tf), float(mass)))

        layers = []
        for r in self.layers_tree.get_children():
            name, thick, rough, dens = self.layers_tree.item(r)["values"]
            layers.append(xm.Layer(str(name), float(thick), float(rough), float(dens)))

        comp, imfp = self._read_matrix_trees()
        for layer in layers:
            layer.concentrations = {e.name: float(comp.get(e.name, {}).get(layer.name, 0))
                                    for e in elements}
            layer.imfp = {e.name: float(imfp.get(e.name, {}).get(layer.name, 0))
                          for e in elements}

        return xm.XPSModel(
            layers=layers,
            elements=elements,
            theta_deg=theta,
            iref=iref,
            etch_rate=etch,
            roughness_smooth_type=self.rough_type_var.get(),
            auto_imfp=self.auto_imfp_var.get(),
            imfp_method=self.imfp_method_var.get(),
            xray_source=self.xray_source_var.get(),
            roughness_model=self.roughness_model_var.get(),
            ion_mixing=float(self.ion_mixing_var.get() or 0.0),
            depth_max=float(self.depth_max_var.get() or 0.0),
            depth_step=float(self.depth_step_var.get() or 0.1),
        )

    # -- actions --

    def _run(self):
        try:
            model = self.build_model()
            if model.auto_imfp:
                # affiche les IMFP calculés automatiquement dans la matrice IMFP
                import xps_imfp
                imfp_auto = xps_imfp.compute_imfp_matrix(model, source=model.xray_source,
                                                         method=model.imfp_method)
                for e in model.elements:
                    if e.name in self.imfp_tree.get_children():
                        for l in model.layers:
                            self.imfp_tree.set(e.name, l.name, round(imfp_auto[e.name][l.name], 2))
            result = xm.simulate(model)
        except Exception as exc:
            messagebox.showerror("Erreur de simulation", str(exc))
            return
        self.on_simulate(model, result)

    def _save_json(self):
        path = filedialog.asksaveasfilename(defaultextension=".json",
                                            filetypes=[("Modèle JSON", "*.json")])
        if not path:
            return
        try:
            xm.save_model(self.build_model(), path)
        except Exception as exc:
            messagebox.showerror("Erreur de sauvegarde", str(exc))

    def _load_json(self):
        path = filedialog.askopenfilename(filetypes=[("Modèle JSON", "*.json")])
        if not path:
            return
        try:
            self.populate(xm.load_model(path))
        except Exception as exc:
            messagebox.showerror("Erreur de chargement", str(exc))


# ---------------------------------------------------------------------------
# Onglet 2 : comparaison simulation / expérimental + fit
# ---------------------------------------------------------------------------

class CompareTab(ttk.Frame):
    # cases à cocher des familles de paramètres ajustables
    FIT_TOGGLES = [
        ("fit_thickness", "Épaisseurs des couches"),
        ("fit_concentrations", "Compositions (somme = 100 %)"),
        ("fit_roughness", "Rugosités"),
        ("fit_density", "Densités"),
        ("fit_theta", "Angle d'analyse"),
        ("fit_etch_rate", "Taux d'abrasion"),
        ("fit_iref", "IRef"),
        ("normalize", "Normaliser les courbes"),
    ]

    def __init__(self, master, on_model_updated=None):
        super().__init__(master)
        self.result = None
        self.model = None
        self.exp_data = None
        self.exp_path = None
        self.visible = {}
        self.fit_vars = {}
        self.layer_fit_vars = {}
        self.on_model_updated = on_model_updated  # callback(model) pour rafraîchir l'onglet 1
        self._fit_running = False

        top = ttk.Frame(self)
        top.pack(fill="x", padx=8, pady=4)
        ttk.Button(top, text="Charger des données expérimentales (CasaXPS tabulé)…",
                   command=self._load_exp).pack(side="left")
        self.exp_label = ttk.Label(top, text="Aucune donnée expérimentale chargée")
        self.exp_label.pack(side="left", padx=10)

        self.toggle_frame = ttk.LabelFrame(self, text="Éléments affichés")
        self.toggle_frame.pack(fill="x", padx=8, pady=4)

        # --- panneau de fit ---
        fit_frame = ttk.LabelFrame(self, text="Fit du modèle sur les données expérimentales "
                                              "(nombre de couches fixé)")
        fit_frame.pack(fill="x", padx=8, pady=4)
        for key, label in self.FIT_TOGGLES:
            var = tk.BooleanVar(value=(key in ("fit_thickness", "fit_concentrations", "normalize")))
            self.fit_vars[key] = var
            ttk.Checkbutton(fit_frame, text=label, variable=var).pack(side="left", padx=4)

        layer_frame = ttk.Frame(fit_frame)
        layer_frame.pack(fill="x", pady=2)
        ttk.Label(layer_frame, text="Épaisseurs ajustables couche par couche :").pack(side="left")
        self.layer_check_frame = ttk.Frame(layer_frame)
        self.layer_check_frame.pack(side="left", padx=6)

        bottom_fit = ttk.Frame(fit_frame)
        bottom_fit.pack(fill="x", pady=2)
        self.fit_button = ttk.Button(bottom_fit, text="Lancer le fit", command=self._run_fit)
        self.fit_button.pack(side="left")
        ttk.Button(bottom_fit, text="Comparer les modèles de rugosité",
                   command=self._compare_roughness).pack(side="left", padx=6)
        self.fit_status = ttk.Label(bottom_fit, text="")
        self.fit_status.pack(side="left", padx=10)

        # --- graphiques ---
        self.figure = Figure(figsize=(8, 7), dpi=100)
        self.ax_int = self.figure.add_subplot(2, 1, 1)
        self.ax_conc = self.figure.add_subplot(2, 1, 2)
        self.canvas = FigureCanvasTkAgg(self.figure, master=self)
        self.canvas.get_tk_widget().pack(fill="both", expand=True, padx=8, pady=4)

    # -- données expérimentales --

    def _load_exp(self):
        if self.model is None:
            messagebox.showinfo("Simulation d'abord", "Lancez d'abord la simulation dans l'onglet 'Modèle'.")
            return
        path = filedialog.askopenfilename(filetypes=[("Fichiers texte tabulés", "*.txt *.csv *.tsv")])
        if not path:
            return
        columns = ["etch time"] + [e.name for e in self.model.elements]
        try:
            self.exp_data = xm.load_experimental_data(path, self.model.etch_rate, columns)
        except Exception as exc:
            messagebox.showerror("Erreur de chargement", str(exc))
            return
        self.exp_path = path
        self.exp_label.config(text=f"Données expérimentales : {path}")
        self.plot()

    # -- fit --

    def _fit_config(self):
        import xps_fit as xf
        layer_enabled = {name: var.get() for name, var in self.layer_fit_vars.items()}
        return xf.FitConfig(
            fit_thickness=self.fit_vars["fit_thickness"].get(),
            fit_concentrations=self.fit_vars["fit_concentrations"].get(),
            fit_roughness=self.fit_vars["fit_roughness"].get(),
            fit_density=self.fit_vars["fit_density"].get(),
            fit_theta=self.fit_vars["fit_theta"].get(),
            fit_etch_rate=self.fit_vars["fit_etch_rate"].get(),
            fit_iref=self.fit_vars["fit_iref"].get(),
            layer_thickness_enabled=layer_enabled,
            normalize=self.fit_vars["normalize"].get(),
        )

    def _run_fit(self):
        if self._fit_running:
            return
        if self.model is None or self.exp_data is None:
            messagebox.showinfo("Données manquantes",
                                "Lancez la simulation et chargez un fichier expérimental d'abord.")
            return
        import xps_fit as xf
        config = self._fit_config()
        n_layers = len(self.model.layers)
        self._fit_running = True
        self.fit_button.config(state="disabled")
        self.fit_status.config(text=f"Fit en cours ({n_layers} couches, nombre de couches fixé)…")

        def progress(it, cost):
            self.after(0, lambda: self.fit_status.config(text=f"Itération {it} — coût = {cost:.6g}"))

        def work():
            try:
                res = xf.run_fit(self.model, self.exp_data, config, progress_callback=progress)
                self.after(0, lambda: self._fit_done(res))
            except Exception as exc:
                self.after(0, lambda: self._fit_error(exc))

        threading.Thread(target=work, daemon=True).start()

    def _fit_done(self, res):
        self._fit_running = False
        self.fit_button.config(state="normal")
        assert len(res.best_model.layers) == len(self.model.layers)
        self.model = res.best_model
        self.result = xm.simulate(self.model)
        self._rebuild_layer_checks()
        self.plot()
        self.fit_status.config(
            text=f"Fit terminé en {res.iterations} itérations : coût {res.initial_cost:.6g} → {res.final_cost:.6g}")
        if self.on_model_updated is not None:
            self.on_model_updated(self.model)  # rafraîchit l'onglet 1 avec le modèle fitté

    def _fit_error(self, exc):
        self._fit_running = False
        self.fit_button.config(state="normal")
        self.fit_status.config(text="Fit interrompu")
        messagebox.showerror("Erreur de fit", str(exc))

    def _compare_roughness(self):
        """Compare les modèles de rugosité sur les données expérimentales courantes."""
        if self.model is None or self.exp_data is None:
            messagebox.showinfo("Données manquantes",
                                "Lancez la simulation et chargez un fichier expérimental d'abord.")
            return
        import xps_fit as xf
        try:
            costs = xf.compare_roughness_models(self.model, self.exp_data)
        except Exception as exc:
            messagebox.showerror("Erreur de comparaison", str(exc))
            return
        best = min(costs, key=costs.get)
        text = "  |  ".join(f"{k}: {v:.6g}" for k, v in costs.items())
        self.fit_status.config(text=f"Coûts rugosité — {text}  →  meilleur : {best}")

    def _rebuild_layer_checks(self):
        for w in self.layer_check_frame.winfo_children():
            w.destroy()
        self.layer_fit_vars = {}
        if self.model is None:
            return
        for layer in self.model.layers:
            var = tk.BooleanVar(value=True)
            self.layer_fit_vars[layer.name] = var
            ttk.Checkbutton(self.layer_check_frame, text=layer.name, variable=var).pack(side="left", padx=3)

    # -- affichage --

    def set_result(self, model, result):
        self.model = model
        self.result = result
        for w in self.toggle_frame.winfo_children():
            w.destroy()
        self.visible = {}
        for e in model.elements:
            var = tk.BooleanVar(value=True)
            self.visible[e.name] = var
            ttk.Checkbutton(self.toggle_frame, text=e.name, variable=var,
                            command=self.plot).pack(side="left", padx=4)
        self._rebuild_layer_checks()
        self.plot()

    def plot(self):
        if self.result is None:
            return
        self.ax_int.clear()
        self.ax_conc.clear()
        depth = self.result.depth
        for name, curve in self.result.intensity.items():
            if not self.visible.get(name, tk.BooleanVar(value=True)).get():
                continue
            self.ax_int.plot(depth, curve, label=name)
            if self.exp_data is not None and name in self.exp_data.columns:
                self.ax_int.scatter(self.exp_data["etch time"], self.exp_data[name],
                                    marker=".", label=f"{name} (exp)")
        self.ax_int.set_xlabel("Profondeur (Å)")
        self.ax_int.set_ylabel("Intensité XPS (u.a.)")
        self.ax_int.set_title("Profils d'intensité : simulation (lignes) vs expérimental (points)")
        self.ax_int.legend(loc="right", fontsize=8)

        for name, curve in self.result.concentration.items():
            if not self.visible.get(name, tk.BooleanVar(value=True)).get():
                continue
            self.ax_conc.plot(depth, curve, label=name)
        self.ax_conc.set_xlabel("Profondeur (Å)")
        self.ax_conc.set_ylabel("Concentration atomique (%)")
        self.ax_conc.set_title("Profils de concentration atomique simulés")
        self.ax_conc.legend(loc="right", fontsize=8)

        self.figure.tight_layout()
        self.canvas.draw()


# ---------------------------------------------------------------------------
# Application principale
# ---------------------------------------------------------------------------

class XPSApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Simulation de profils XPS en profondeur")
        self.geometry("1100x800")

        notebook = ttk.Notebook(self)
        notebook.pack(fill="both", expand=True)

        self.model_tab = ModelTab(notebook, on_simulate=self._on_simulate)
        self.compare_tab = CompareTab(notebook, on_model_updated=self._on_model_updated)
        notebook.add(self.model_tab, text="1. Modèle de l'échantillon")
        notebook.add(self.compare_tab, text="2. Comparaison simulation / expérimental / fit")
        self.notebook = notebook

        self.status = ttk.Label(self, text="Prêt. Éditez le modèle puis lancez la simulation.",
                                relief="sunken", anchor="w")
        self.status.pack(fill="x", side="bottom")

        # Modèle exemple (identique au code original) pré-chargé
        self.model_tab.populate(xm.default_model())

    def _on_simulate(self, model, result):
        self.compare_tab.set_result(model, result)
        self.status.config(
            text=f"Simulation OK : {len(result.depth)} points, "
                 f"profondeur max {result.depth[-1]:.1f} Å. Voir l'onglet 2 pour la comparaison.")
        self.notebook.select(1)

    def _on_model_updated(self, model):
        """Appelé après un fit : l'onglet 1 affiche le modèle ajusté."""
        self.model_tab.populate(model)
        self.status.config(text="Modèle mis à jour avec les paramètres fittés (onglet 1).")


def main():
    app = XPSApp()
    app.mainloop()


if __name__ == "__main__":
    main()
