"""Figures de la Section 11 (validation sur le modèle déformable), dans le
style des figures de l'article L/N (cadre complet, graduations vers
l'intérieur, police Computer Modern, légende encadrée, couleurs MATLAB,
échelles log10 portées par l'axe).

  python regularise/figures_regularise.py <dossier> [fr|en]
"""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

R = Path(__file__).resolve().parent / "resultats"
F = Path(sys.argv[1]) if len(sys.argv) > 1 else R.parent / "figures"
EN = len(sys.argv) > 2 and sys.argv[2] == "en"
F.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["cmr10", "Computer Modern Roman", "DejaVu Serif"],
    "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True,
    "axes.unicode_minus": True, "font.size": 11, "axes.labelsize": 12,
    "legend.fontsize": 9, "xtick.labelsize": 10, "ytick.labelsize": 10,
    "axes.titlesize": 12, "axes.linewidth": 0.8, "axes.edgecolor": "black",
    "axes.spines.top": True, "axes.spines.right": True, "axes.grid": False,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True,
    "ytick.right": True, "xtick.major.size": 3.5, "ytick.major.size": 3.5,
    "xtick.minor.visible": False, "ytick.minor.visible": False,
    "lines.linewidth": 1.5, "lines.markersize": 6, "lines.markeredgewidth": 1.2,
    "legend.frameon": True, "legend.fancybox": False, "legend.framealpha": 1.0,
    "legend.edgecolor": "black", "legend.borderpad": 0.35, "legend.handlelength": 2.4,
    "legend.labelspacing": 0.25, "patch.linewidth": 0.8, "pdf.fonttype": 42,
    "axes.formatter.use_locale": False, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})
# couleurs, marqueurs et traits de l'article L/N (dossier 08), dans le même
# ordre que ses méthodes L/N, MS/N, N, L1, L2, L adaptatif ; la méthode de
# Newton y est en noir avec des losanges pleins.
COUL = ["#A2142F", "#4DBEEE", "#000000", "#77AC30", "#EDB120", "#D95319", "#0072BD"]
MARQ = ["+", "o", "d", "^", "v", "s", "x"]
LS = ["-", "-", "-", "-.", ":", "--", "--"]
NOIR = 2      # indice du style « Newton » (noir, losanges pleins)


def T(fr, en):
    return en if EN else fr


def courbe(ax, x, y, k, **kw):
    m = MARQ[k % 7]
    kw.setdefault("mfc", COUL[k % 7] if m in "ds^v" else "none")
    return ax.plot(x, y, color=COUL[k % 7], marker=m, ls=LS[k % 7], **kw)


def axe_h(ax, inv_h):
    """Axe 1/h en échelle log2, graduations 4, 8, 16, ... comme dans l'article L/N."""
    ax.set_xticks(np.log2(inv_h)); ax.set_xticklabels([str(v) for v in inv_h])
    ax.set_xlabel(r"$1/h$")


def pente(ax, x0, y0, dx, p, txt):
    """Triangle de pente p (coordonnées log10)."""
    ax.plot([x0, x0 + dx, x0 + dx, x0], [y0, y0, y0 + p * dx, y0], "k-", lw=0.8)
    ax.text(x0 + dx + 0.03, y0 + p * dx / 2, txt, ha="left", va="center", fontsize=9)
    ax.text(x0 + dx / 2, y0 - 0.06, "$1$", ha="center", va="top", fontsize=9)


ITER = T(r"$\mathrm{nombre\ d'it\acute{e}rations}$", r"$\mathrm{number\ of\ iterations}$")
ITERPAS = T(r"$\mathrm{it\acute{e}rations\ par\ pas}$", r"$\mathrm{iterations\ per\ step}$")
NIV = [5, 9, 17, 25, 33]
KH = {nx: i for i, nx in enumerate(NIV)}

# 1. Convergence de Newton (erreurs E_i)
fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.1), sharey=True)
for a, f, tit in zip(ax, ["ordre_modele", "ordre_argile"],
                     [T(r"$\mathrm{lois\ sans\ dimension},\ r = 1$", r"$\mathrm{dimensionless\ laws},\ r = 1$"),
                      T(r"$\mathrm{argile},\ r = 0.088$", r"$\mathrm{clay},\ r = 0.088$")]):
    for r in json.load(open(R / f"{f}.json")):
        E = [e for e in r["E"] if e > 1e-15]
        courbe(a, range(len(E)), np.log10(E), KH[r["nx"]], label=rf"$h = 1/{r['nx'] - 1}$")
    a.set_title(tit); a.set_xlabel(ITER)
    a.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    a.legend(loc="lower left")
ax[0].set_ylabel(r"$\log_{10}(E_i)$")
fig.tight_layout(w_pad=2.0); fig.savefig(F / "conv_newton.pdf"); plt.close(fig)

# 2. Plus grand pas de temps en fonction de eps
fig, ax = plt.subplots(figsize=(4.4, 3.4))
tm = json.load(open(R / "taumax.json"))
for extra in ("taumax_n33a.json", "taumax_n33b.json"):
    if (R / extra).exists():
        tm += json.load(open(R / extra))
for nx in NIV:
    pts = sorted((r["eps"], r["tau_max"]) for r in tm
                 if r["nx"] == nx and r["eps"] > 0 and r["tau_max"] and r["tau_echec"])
    borne = sorted(r["eps"] for r in tm if r["nx"] == nx and r["eps"] > 0
                   and r["tau_max"] and r["tau_echec"] is None)
    if pts:
        e, t = map(np.array, zip(*pts))
        courbe(ax, np.log10(e), np.log10(t), KH[nx], label=rf"$h = 1/{nx - 1}$")
        for eb in borne:      # convergence sur toute la grille : tau_max >= 10
            k = KH[nx]; x1 = np.log10(eb) + 0.04 * (k - 1.5)
            ax.plot([np.log10(e[-1]), x1], [np.log10(t[-1]), 1.0], color=COUL[k], ls=":", lw=1.0)
            ax.annotate("", xy=(x1, 1.45), xytext=(x1, 1.0),
                        arrowprops=dict(arrowstyle="->", color=COUL[k], lw=1.1))
            ax.plot([x1], [1.0], color=COUL[k], marker=MARQ[k], mfc="none", ls="none")
ax.axhline(1.0, color="k", ls=":", lw=0.6)
ax.text(-1.55, 1.15, r"$\tau_{\max} \geq 10$", fontsize=9, ha="right", va="bottom")
ax.set_ylim(-5.4, 1.9)
pente(ax, -3.5, -4.9, 0.6, 1, "$1$")
ax.set_xlabel(r"$\log_{10}(\varepsilon)$"); ax.set_ylabel(r"$\log_{10}(\tau_{\max})$")
ax.set_title(T(r"$\mathrm{test\ de\ nappe}$", r"$\mathrm{water\ table\ test}$"))
ax.legend(loc="upper left")
fig.tight_layout(); fig.savefig(F / "taumax.pdf"); plt.close(fig)

# 3. Infiltration dans l'argile sèche
pr = json.load(open(R / "sec_profils.json")); sec = json.load(open(R / "sec.json"))
fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.1))
for k, (t_, v) in enumerate(pr["psi"].items()):
    courbe(ax[0], v, pr["z"], k, ms=4, label=rf"$t = {float(t_):g}\ \mathrm{{{T('heures', 'hours') if float(t_) > 1 else T('heure', 'hour')}}}$")
for nom, ps, zt in [("AE", -128.84, .03), ("LM", -15.38, .03), ("MS", -9.95, .14)]:
    ax[0].axvline(ps, color="k", ls=":", lw=.8)
    ax[0].text(ps, zt, r"$\ \mathrm{" + nom + "}$", fontsize=9)
ax[0].set_xlabel(r"$\psi\ (\mathrm{cm})$"); ax[0].set_ylabel(r"$z\ (\mathrm{cm})$")
ax[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, fontsize=9,
             handlelength=1.8, columnspacing=0.9, borderaxespad=0.2)
r = [x for x in sec if x["nx"] == 17 and x["eps"] == 0 and x["tau"] == 0.5][0]
t = np.arange(1, len(r["iterations"]) + 1) * r["tau"]
courbe(ax[1], t, np.log10(r["iterations"]), NOIR, label=T(r"$\mathrm{Newton}$", r"$\mathrm{Newton}$"))
ax[1].set_xlabel(T(r"$t\ (\mathrm{heures})$", r"$t\ (\mathrm{hours})$")); ax[1].set_ylabel(T(r"$\log_{10}(\mathrm{it\acute{e}rations\ par\ pas})$", r"$\log_{10}(\mathrm{iterations\ per\ step})$"))
a2 = ax[1].twinx()
b = np.array(r["traversees_iterations"], float)
courbe(a2, t, np.where(b > 0, np.log10(np.maximum(b, 1)), np.nan), 0,
       label=T(r"$\mathrm{changements\ de\ branche}$", r"$\mathrm{branch\ changes}$"))
a2.set_ylabel(T(r"$\log_{10}(\mathrm{changements\ de\ branche})$", r"$\log_{10}(\mathrm{branch\ changes})$"))
h1, l1 = ax[1].get_legend_handles_labels(); h2, l2 = a2.get_legend_handles_labels()
ax[1].legend(h1 + h2, l1 + l2, loc="upper right", fontsize=9)
ax[1].set_title(T(r"$h = 1/16,\ \tau = 0.5\ \mathrm{heure}$", r"$h = 1/16,\ \tau = 0.5\ \mathrm{hour}$"))
fig.tight_layout(w_pad=2.0); fig.savefig(F / "sec.pdf"); plt.close(fig)

# 4. Raffinement simultané en espace et en temps
et = json.load(open(R / "espace_temps_sec.json"))
fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.1))
g = [x for x in et if x["ecart_L2"] > 0]
h = np.log10([x["h"] for x in g])
courbe(ax[0], h, np.log10([x["ecart_L2"] for x in g]), 0,
       label=T(r"$\mathrm{\acute{e}cart\ relatif}\ L^2$", r"$\mathrm{relative}\ L^2\ \mathrm{difference}$"))
courbe(ax[0], h, np.log10([x["ecart_Linf"] / 200 for x in g]), 1,
       label=T(r"$\mathrm{\acute{e}cart}\ L^\infty\ /\ 200\ \mathrm{cm}$", r"$L^\infty\ \mathrm{difference}\ /\ 200\ \mathrm{cm}$"))
pente(ax[0], -1.0, -1.35, 0.25, 1, "$1$")
ax[0].set_xlabel(r"$\log_{10}(h)$")
ax[0].set_ylabel(T(r"$\log_{10}(\mathrm{\acute{e}cart})$", r"$\log_{10}(\mathrm{difference})$"))
ax[0].legend(loc="upper left", fontsize=9)
for k, x in enumerate(et):
    tt = np.arange(1, len(x["iterations"]) + 1) * x["tau"]
    courbe(ax[1], tt, np.log10(x["iterations"]), [0, 1, NOIR, 3][k], ms=3, lw=1.0,
           label=rf"$h = 1/{round(1 / x['h'])},\ \tau = {x['tau']:g}$")
ax[1].set_xlabel(T(r"$t\ (\mathrm{heures})$", r"$t\ (\mathrm{hours})$")); ax[1].set_ylabel(T(r"$\log_{10}(\mathrm{it\acute{e}rations\ par\ pas})$", r"$\log_{10}(\mathrm{iterations\ per\ step})$"))
ax[1].legend(loc="upper right", fontsize=9)
fig.tight_layout(w_pad=2.0); fig.savefig(F / "espace_temps.pdf"); plt.close(fig)

# 4 bis. Coût de la méthode de Newton en fonction de 1/h (comme la figure
# « maillage » de l'article L/N) : nombre moyen d'itérations par pas et temps
# de calcul, pour le test de nappe (eps = 1e-2, tau fixe) et pour l'argile
# sèche (raffinement simultané, tau proportionnel à h).
ma = sorted(json.load(open(R / "maillage.json")), key=lambda x: x["nx"])
fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.1))
series = [(T(r"$\mathrm{nappe},\ \varepsilon = 10^{-2}$", r"$\mathrm{water\ table},\ \varepsilon = 10^{-2}$"),
           [x["nx"] - 1 for x in ma], [x["n_moy"] for x in ma], [x["cpu"] for x in ma], 1),
          (T(r"$\mathrm{argile\ s\grave{e}che},\ \tau \propto h$", r"$\mathrm{dry\ clay},\ \tau \propto h$"),
           [round(1 / x["h"]) for x in et], [x["n_moy"] for x in et], [x["cpu"] for x in et], NOIR)]
for nom, ih, it, cpu, k in series:
    courbe(ax[0], np.log2(ih), np.log10(it), k, label=nom)
    courbe(ax[1], np.log2(ih), np.log10(cpu), k, label=nom)
tous = sorted({v for s_ in series for v in s_[1]})
for a in ax:
    axe_h(a, tous)
ax[0].set_ylabel(T(r"$\log_{10}(\mathrm{nombre\ d'it\acute{e}rations})$", r"$\log_{10}(\mathrm{number\ of\ iterations})$"))
ax[1].set_ylabel(T(r"$\log_{10}(\mathrm{temps\ de\ calcul\ (s)})$", r"$\log_{10}(\mathrm{computing\ time\ (s)})$"))
ax[0].set_ylim(0.4, 1.0)
ax[0].legend(loc="upper right", fontsize=9); ax[1].legend(loc="upper left", fontsize=9)
fig.tight_layout(w_pad=2.0); fig.savefig(F / "cout_newton.pdf"); plt.close(fig)

# 5. Régularité des lois de l'argile (van Genuchten--Mualem)
al, n, ts, tr, ks = 0.0262, 2.088, 1.26, 0.064, 0.0095
m = 1 - 1 / n
Se = lambda p: (1 + (al * (-p)) ** n) ** (-m)
ka = lambda p: ks * np.sqrt(Se(p)) * (1 - (1 - Se(p) ** (1 / m)) ** m) ** 2
p = -np.logspace(-4, 2, 200)
dp = 1e-30 * np.abs(p)
dk = np.abs(np.imag(ka(p + 1j * dp)) / dp)          # dérivation par pas complexe
u = al * (-p)                                        # theta'' exacte
d2t = np.abs((ts - tr) * al ** 2 * m * n * u ** (n - 2) * (1 + u ** n) ** (-m - 2)
             * ((n - 1) * (1 + u ** n) - (m + 1) * n * u ** n))
fig, ax = plt.subplots(figsize=(4.4, 3.4))
x = np.log10(np.abs(p))
courbe(ax, x, np.log10(dk), 0, markevery=15, label=r"$|\kappa'(\psi)|$")
courbe(ax, x, np.log10(d2t), 1, markevery=15, label=r"$|\theta''(\psi)|$")
for y in (dk, d2t):
    ax.plot(x[:70], np.log10(y[0]) - 0.12 + (n - 2) * (x[:70] - x[0]), "k:", lw=0.9)
ax.text(-3.9, -4.25, T(r"$\mathrm{pente}\ n_p - 2 = 0.088$", r"$\mathrm{slope}\ n_p - 2 = 0.088$"), fontsize=9)
ax.set_xlabel(r"$\log_{10}(|\psi|)\ (\psi\ \mathrm{en\ cm})$" if not EN else r"$\log_{10}(|\psi|)\ (\psi\ \mathrm{in\ cm})$")
ax.set_ylabel(T(r"$\log_{10}(\mathrm{d\acute{e}riv\acute{e}e})$", r"$\log_{10}(\mathrm{derivative})$"))
ax.legend(loc="lower left")
fig.tight_layout(); fig.savefig(F / "regularite_lois.pdf"); plt.close(fig)
print("figures écrites dans", F)
