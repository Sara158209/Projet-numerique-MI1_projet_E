# Partie 4 : Effet tunnel - Temps de traversee d'une barriere de potentiel

# Ce qu'on fait :
#   - section 4.1 : simulation du paquet d'ondes avec barriere de potentiel (V0 > 0)
#   - section 4.2 : mesure numerique de tau0 (particule libre) et taut (effet tunnel)
#   - section 4.3 : influence de la largeur a et de la hauteur V0
#   - section 4.4 : comparaison au cas classique (E > V0 et E < V0)

import numpy as np
from numpy import pi
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import scipy
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve

HBAR = 1.0
MASS = 1.0


# ═══════════════════════════════════════════════════════════════
# FONCTIONS DE BASE (reprises de la partie 3)
# ═══════════════════════════════════════════════════════════════

def construire_matrices_CN(nx, dx, dt, V):
    """
    Construit les matrices A et B (format creux) du schema de Crank-Nicolson.
    """
    r = 1j * HBAR * dt / (4.0 * MASS * dx**2)
    v = 1j * dt / (2.0 * HBAR) * V

    diag_A     = (1.0 + 2.0 * r) * np.ones(nx, dtype=complex) + v
    off_diag_A = -r * np.ones(nx - 1, dtype=complex)
    A = diags([off_diag_A, diag_A, off_diag_A], [-1, 0, 1], format="csc")

    diag_B     = (1.0 - 2.0 * r) * np.ones(nx, dtype=complex) - v
    off_diag_B = r * np.ones(nx - 1, dtype=complex)
    B = diags([off_diag_B, diag_B, off_diag_B], [-1, 0, 1], format="csc")

    return A, B


def resoudre_schrodinger(x, t_array, psi0, V, save_every=1):
    """
    Resout l'equation de Schrodinger 1D par Crank-Nicolson.
    Retourne psi_sauvegarde (n_frames, nx) et t_sauvegarde.
    """
    nx = len(x)
    nt = len(t_array)
    dx = x[1] - x[0]
    dt = t_array[1] - t_array[0]

    A, B = construire_matrices_CN(nx, dx, dt, V)

    indices_save     = np.arange(0, nt, save_every)
    indices_save_set = set(indices_save)

    psi_sauvegarde = np.empty((len(indices_save), nx), dtype=complex)
    t_sauvegarde   = t_array[indices_save]

    psi     = psi0.copy()
    idx_save = 0

    for n in range(nt):
        if n in indices_save_set:
            psi_sauvegarde[idx_save] = psi
            idx_save += 1
        rhs = B.dot(psi)
        psi = spsolve(A, rhs)

    return psi_sauvegarde, t_sauvegarde


def paquet_gaussien(x, t, k0=1.0, sigma=2.0, x0=0.0):
    """
    Solution analytique du paquet d'ondes gaussien pour V=0.
    """
    sigma2 = sigma**2
    alpha  = 1.0 + 1j * HBAR * t / (MASS * sigma2)

    prefacteur = (2.0 * pi * sigma2)**(-0.25) / np.sqrt(alpha)
    centre     = x0 + HBAR * k0 * t / MASS
    phase      = 1j * k0 * (x - x0) - 1j * HBAR * k0**2 * t / (2.0 * MASS)

    return prefacteur * np.exp(-(x - centre)**2 / (4.0 * sigma2 * alpha) + phase)


def calculer_norme(psi, x):
    """Calcule la norme de psi par la methode de Simpson."""
    return scipy.integrate.simpson(np.abs(psi)**2, x)


# ═══════════════════════════════════════════════════════════════
# BARRIERE DE POTENTIEL
# ═══════════════════════════════════════════════════════════════

def construire_barriere(x, x_centre, a, V0):
    """
    Construit une barriere rectangulaire de potentiel.

    x_centre : centre de la barriere
    a        : largeur de la barriere
    V0       : hauteur de la barriere
    """
    V = np.zeros_like(x)
    V[np.abs(x - x_centre) <= a / 2] = V0
    return V


# ═══════════════════════════════════════════════════════════════
# MESURE DU TEMPS DE TRAVERSEE
# ═══════════════════════════════════════════════════════════════

def mesurer_temps_traversee(x, psi_sauvegarde, t_sauvegarde, x_ref):
    """
    Mesure le temps auquel le centre du paquet passe en x_ref.
    On detecte le maximum de |psi|^2 a droite de la barriere.

    Retourne le temps de traversee tau.
    """
    densite = np.abs(psi_sauvegarde)**2

    # on cherche le maximum de densite a droite de x_ref a chaque instant
    idx_ref = np.argmin(np.abs(x - x_ref))
    proba_droite = np.array([
        scipy.integrate.simpson(densite[n, idx_ref:], x[idx_ref:])
        for n in range(len(t_sauvegarde))
    ])

    # le temps de traversee = instant ou la proba a droite atteint 50% de sa valeur finale
    proba_finale = proba_droite[-1]
    idx_tau = np.argmin(np.abs(proba_droite - 0.5 * proba_finale))

    return t_sauvegarde[idx_tau]


# ═══════════════════════════════════════════════════════════════
# SECTION 4.1 - Simulation avec barriere
# ═══════════════════════════════════════════════════════════════

def simuler_effet_tunnel(k0=3.0, sigma=2.0, x0=-20.0, a=3.0, V0=5.0):
    """
    Simule le paquet d'ondes rencontrant une barriere de potentiel.
    Affiche la densite de probabilite a plusieurs instants.
    """
    print("\n=== Section 4.1 - Simulation effet tunnel ===")
    print(f"  Parametres : k0={k0}, sigma={sigma}, x0={x0}")
    print(f"  Barriere   : a={a}, V0={V0}, centre=0")

    # energie cinetique moyenne E = hbar^2 k0^2 / (2m)
    E = HBAR**2 * k0**2 / (2.0 * MASS)
    print(f"  Energie cinetique E = {E:.2f}  |  V0 = {V0:.2f}")
    if E < V0:
        print("  => Regime tunnel (E < V0) : passage classiquement interdit")
    else:
        print("  => Regime classique (E > V0) : passage classiquement autorise")

    # grille
    X_MIN, X_MAX = -50.0, 80.0
    N_X = 3000
    x   = np.linspace(X_MIN, X_MAX, N_X)
    dt  = 0.005
    T_MAX = 15.0
    nt  = int(T_MAX / dt) + 1
    t_array = np.linspace(0.0, T_MAX, nt)

    # condition initiale
    psi0 = paquet_gaussien(x, t=0.0, k0=k0, sigma=sigma, x0=x0)

    # barriere centree en x=0
    V = construire_barriere(x, x_centre=0.0, a=a, V0=V0)

    # resolution
    save_every = max(1, nt // 300)
    print("  Resolution en cours...")
    psi_num, t_saved = resoudre_schrodinger(x, t_array, psi0, V, save_every=save_every)
    print("  Termine !")

    # coefficients de transmission et reflexion numeriques
    idx_barriere_droite = np.argmin(np.abs(x - a / 2))
    idx_barriere_gauche = np.argmin(np.abs(x + a / 2))

    dens_finale = np.abs(psi_num[-1])**2
    T_num = scipy.integrate.simpson(dens_finale[idx_barriere_droite:], x[idx_barriere_droite:])
    R_num = scipy.integrate.simpson(dens_finale[:idx_barriere_gauche], x[:idx_barriere_gauche])

    print(f"\n  Coefficients numeriques (t final) :")
    print(f"    T (transmission) = {T_num:.4f}")
    print(f"    R (reflexion)    = {R_num:.4f}")
    print(f"    T + R            = {T_num + R_num:.4f}  (doit etre ~ 1)")

    # affichage a 5 instants
    t_compare = np.linspace(0.0, T_MAX, 5)
    indices   = [np.argmin(np.abs(t_saved - tc)) for tc in t_compare]

    fig, axes = plt.subplots(len(indices), 1, figsize=(12, 3.5 * len(indices)),
                             sharex=True, constrained_layout=True)
    fig.suptitle(f"Section 4.1 - Effet tunnel : k0={k0}, a={a}, V0={V0}\n"
                 f"E={E:.2f}  ({'tunnel' if E < V0 else 'classique'})", fontsize=12)

    V_norm = V / V0 * np.max(np.abs(psi0)**2) * 0.8  # barriere normalisee pour affichage

    for ax, idx in zip(axes, indices):
        t_val    = t_saved[idx]
        dens_num = np.abs(psi_num[idx])**2
        norm_num = calculer_norme(psi_num[idx], x)

        ax.fill_between(x, V_norm, alpha=0.15, color="gray", label="barriere V(x)")
        ax.plot(x, dens_num, color="crimson", lw=1.8, label=f"|psi|^2")
        ax.set_ylabel(r"$|\psi(x,t)|^2$")
        ax.set_title(f"t = {t_val:.2f}   norme = {norm_num:.6f}", fontsize=10, pad=4)
        ax.legend(fontsize=9, loc="upper right")
        ax.grid(True, alpha=0.4)

    axes[-1].set_xlabel("x")
    plt.show()

    return x, psi_num, t_saved, V


# ═══════════════════════════════════════════════════════════════
# SECTION 4.2 - Mesure de tau0 et taut
# ═══════════════════════════════════════════════════════════════

def mesurer_tau0_et_taut(k0=3.0, sigma=2.0, x0=-20.0, a=3.0, V0=5.0):
    """
    Mesure numeriquement :
      - tau0   : temps que met la particule LIBRE a parcourir la distance a
      - taut   : temps que met la particule a TRAVERSER la barriere
    """
    print("\n=== Section 4.2 - Mesure de tau0 et taut ===")

    X_MIN, X_MAX = -50.0, 80.0
    N_X  = 3000
    x    = np.linspace(X_MIN, X_MAX, N_X)
    dt   = 0.005
    T_MAX = 20.0
    nt   = int(T_MAX / dt) + 1
    t_array = np.linspace(0.0, T_MAX, nt)
    save_every = max(1, nt // 500)

    psi0 = paquet_gaussien(x, t=0.0, k0=k0, sigma=sigma, x0=x0)

    # --- tau0 : particule libre (V=0) ---
    V_libre = np.zeros(N_X)
    print("  Calcul tau0 (V=0)...")
    psi_libre, t_saved = resoudre_schrodinger(x, t_array, psi0, V_libre, save_every=save_every)

    # centre du paquet = position du maximum de |psi|^2
    centres_libres = np.array([x[np.argmax(np.abs(psi_libre[n])**2)] for n in range(len(t_saved))])

    # tau0 = temps pour parcourir a a partir de x=-a/2
    idx_debut = np.argmin(np.abs(centres_libres - (-a / 2)))
    idx_fin   = np.argmin(np.abs(centres_libres - (a / 2)))
    tau0_num  = t_saved[idx_fin] - t_saved[idx_debut]

    # tau0 theorique : tau0 = a / v_groupe = a * m / (hbar * k0)
    v_groupe = HBAR * k0 / MASS
    tau0_th  = a / v_groupe

    print(f"  tau0 numerique  = {tau0_num:.4f}")
    print(f"  tau0 theorique  = {tau0_th:.4f}  (a / v_g = a*m / hbar*k0)")

    # --- taut : avec barriere ---
    V_barriere = construire_barriere(x, x_centre=0.0, a=a, V0=V0)
    print("  Calcul taut (avec barriere)...")
    psi_tunnel, t_saved2 = resoudre_schrodinger(x, t_array, psi0, V_barriere, save_every=save_every)

    # on mesure le temps de traversee via la probabilite a droite de la barriere
    taut_num = mesurer_temps_traversee(x, psi_tunnel, t_saved2, x_ref=a / 2)
    # on soustrait le temps d'arrivee a la barriere (meme que tau0 debut)
    t_arrivee = t_saved[idx_debut]
    taut_num  = taut_num - t_arrivee

    print(f"  taut numerique  = {taut_num:.4f}")

    # comparaison classique
    E = HBAR**2 * k0**2 / (2.0 * MASS)
    if E > V0:
        v_classique = np.sqrt(2.0 * (E - V0) / MASS)
        tau_classique = a / v_classique
        print(f"\n  Comparaison classique (E > V0) :")
        print(f"    v_classique dans barriere = {v_classique:.4f}")
        print(f"    tau classique             = {tau_classique:.4f}")
    else:
        print(f"\n  Comparaison classique (E < V0) :")
        print(f"    Classiquement la particule ne peut pas traverser")
        print(f"    Mais quantiquement taut = {taut_num:.4f}  => effet tunnel !")

    # affichage comparaison centres
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), constrained_layout=True)
    fig.suptitle(f"Section 4.2 - Mesure de tau0 et taut  (k0={k0}, a={a}, V0={V0})", fontsize=12)

    axes[0].plot(t_saved, centres_libres, color="steelblue", lw=1.8, label="centre paquet libre")
    axes[0].axvline(t_saved[idx_debut], color="gray", ls="--", lw=1.2, label=f"entre barriere t={t_saved[idx_debut]:.2f}")
    axes[0].axvline(t_saved[idx_fin],   color="black", ls="--", lw=1.2, label=f"sort barriere t={t_saved[idx_fin]:.2f}")
    axes[0].set_ylabel("Position centre paquet")
    axes[0].set_title(f"Particule libre  —  tau0 = {tau0_num:.3f}  (th: {tau0_th:.3f})")
    axes[0].legend(fontsize=9)
    axes[0].grid(True, alpha=0.4)

    # densite finale avec et sans barriere
    axes[1].plot(x, np.abs(psi_libre[-1])**2,  color="steelblue", lw=1.8, label="libre (V=0)")
    axes[1].plot(x, np.abs(psi_tunnel[-1])**2, color="crimson",   lw=1.8, label=f"tunnel (V0={V0})")
    axes[1].fill_between(x, construire_barriere(x, 0.0, a, V0) / V0 * 0.05,
                         alpha=0.2, color="gray", label="barriere")
    axes[1].set_xlabel("x")
    axes[1].set_ylabel(r"$|\psi(x,t_{final})|^2$")
    axes[1].set_title(f"Densite finale  —  taut = {taut_num:.3f}")
    axes[1].legend(fontsize=9)
    axes[1].grid(True, alpha=0.4)

    plt.show()

    return tau0_num, tau0_th, taut_num


# ═══════════════════════════════════════════════════════════════
# SECTION 4.3 - Influence de a et V0
# ═══════════════════════════════════════════════════════════════

def influence_parametres(k0=3.0, sigma=2.0, x0=-20.0):
    """
    Etudie l'influence de la largeur a et de la hauteur V0 sur tau0 et taut.
    """
    print("\n=== Section 4.3 - Influence de a et V0 ===")

    X_MIN, X_MAX = -50.0, 80.0
    N_X  = 2000
    x    = np.linspace(X_MIN, X_MAX, N_X)
    dt   = 0.005
    T_MAX = 20.0
    nt   = int(T_MAX / dt) + 1
    t_array = np.linspace(0.0, T_MAX, nt)
    save_every = max(1, nt // 300)

    psi0 = paquet_gaussien(x, t=0.0, k0=k0, sigma=sigma, x0=x0)
    v_groupe = HBAR * k0 / MASS

    # --- influence de a (V0 fixe) ---
    V0_fixe  = 5.0
    liste_a  = [1.0, 2.0, 3.0, 4.0, 5.0]
    tau0_list = []
    taut_list = []

    print(f"  Influence de a (V0={V0_fixe} fixe) :")
    for a in liste_a:
        tau0_th = a / v_groupe
        V_bar   = construire_barriere(x, x_centre=0.0, a=a, V0=V0_fixe)
        psi_t, t_s = resoudre_schrodinger(x, t_array, psi0, V_bar, save_every=save_every)
        taut = mesurer_temps_traversee(x, psi_t, t_s, x_ref=a / 2)
        tau0_list.append(tau0_th)
        taut_list.append(taut)
        print(f"    a={a:.1f}  tau0={tau0_th:.3f}  taut={taut:.3f}")

    # --- influence de V0 (a fixe) ---
    a_fixe   = 3.0
    E        = HBAR**2 * k0**2 / (2.0 * MASS)
    liste_V0 = [1.0, 3.0, 5.0, 7.0, 9.0]
    taut_V0_list = []

    print(f"\n  Influence de V0 (a={a_fixe} fixe, E={E:.2f}) :")
    for V0 in liste_V0:
        V_bar   = construire_barriere(x, x_centre=0.0, a=a_fixe, V0=V0)
        psi_t, t_s = resoudre_schrodinger(x, t_array, psi0, V_bar, save_every=save_every)
        taut = mesurer_temps_traversee(x, psi_t, t_s, x_ref=a_fixe / 2)
        taut_V0_list.append(taut)
        regime = "tunnel" if E < V0 else "classique"
        print(f"    V0={V0:.1f}  taut={taut:.3f}  ({regime})")

    # affichage
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    fig.suptitle(f"Section 4.3 - Influence de a et V0  (k0={k0})", fontsize=12)

    axes[0].plot(liste_a, tau0_list, 'o--', color="steelblue", lw=1.8, label="tau0 (libre)")
    axes[0].plot(liste_a, taut_list, 's--', color="crimson",   lw=1.8, label="taut (tunnel)")
    axes[0].set_xlabel("Largeur a de la barriere")
    axes[0].set_ylabel("Temps de traversee")
    axes[0].set_title(f"Influence de a  (V0={V0_fixe})")
    axes[0].legend()
    axes[0].grid(True, alpha=0.4)

    axes[1].plot(liste_V0, taut_V0_list, 's--', color="crimson", lw=1.8, label="taut")
    axes[1].axvline(E, color="gray", ls="--", lw=1.2, label=f"E={E:.2f}")
    axes[1].set_xlabel("Hauteur V0 de la barriere")
    axes[1].set_ylabel("Temps de traversee taut")
    axes[1].set_title(f"Influence de V0  (a={a_fixe})")
    axes[1].legend()
    axes[1].grid(True, alpha=0.4)

    plt.show()


# ═══════════════════════════════════════════════════════════════
# ANIMATION - paquet avec barriere
# ═══════════════════════════════════════════════════════════════

def animer_tunnel(k0=3.0, sigma=2.0, x0=-20.0, a=3.0, V0=5.0, t_max=15.0, n_frames=200):
    """
    Anime la propagation du paquet d'ondes avec barriere de potentiel.
    """
    X_MIN, X_MAX = -50.0, 80.0
    N_X = 3000
    x   = np.linspace(X_MIN, X_MAX, N_X)
    dt  = 0.005
    nt  = int(t_max / dt) + 1
    t_array = np.linspace(0.0, t_max, nt)

    psi0 = paquet_gaussien(x, t=0.0, k0=k0, sigma=sigma, x0=x0)
    V    = construire_barriere(x, x_centre=0.0, a=a, V0=V0)

    save_every = max(1, nt // n_frames)
    print("Calcul de la simulation pour l'animation...")
    psi_num, t_saved = resoudre_schrodinger(x, t_array, psi0, V, save_every=save_every)
    print(f"Termine - {len(t_saved)} images.")

    E     = HBAR**2 * k0**2 / (2.0 * MASS)
    y_max = np.abs(psi0)**2 * 2.0

    fig, (ax_haut, ax_bas) = plt.subplots(2, 1, figsize=(12, 7), sharex=True,
                                          constrained_layout=True)
    fig.suptitle(f"Effet tunnel — k0={k0}, a={a}, V0={V0}, E={E:.2f}\n"
                 f"({'tunnel E<V0' if E < V0 else 'classique E>V0'})", fontsize=12)

    # barriere normalisee pour affichage
    V_norm = V / V0 * y_max.max() * 0.6

    # graphe du haut : densite de probabilite
    ax_haut.set_xlim(X_MIN, X_MAX)
    ax_haut.set_ylim(0, y_max.max())
    ax_haut.fill_between(x, V_norm, alpha=0.15, color="gray", label="barriere V(x)")
    ax_haut.set_ylabel(r"$|\psi(x,t)|^2$")
    ax_haut.grid(True, alpha=0.4)
    line_dens, = ax_haut.plot([], [], color="crimson", lw=2, label="|psi|^2")
    txt_temps  = ax_haut.text(0.02, 0.88, "", transform=ax_haut.transAxes, fontsize=10)
    txt_norme  = ax_haut.text(0.02, 0.75, "", transform=ax_haut.transAxes, fontsize=9, color="gray")
    ax_haut.legend(loc="upper right")

    # graphe du bas : partie reelle
    psi_max = np.abs(psi0).max() * 1.5
    ax_bas.set_xlim(X_MIN, X_MAX)
    ax_bas.set_ylim(-psi_max, psi_max)
    ax_bas.axhline(0, color="gray", lw=0.5, ls="--")
    ax_bas.fill_between(x, V_norm - y_max.max() * 0.3, V_norm, alpha=0.15, color="gray")
    ax_bas.set_ylabel(r"Re$[\psi(x,t)]$")
    ax_bas.set_xlabel("x")
    ax_bas.grid(True, alpha=0.4)
    line_reel, = ax_bas.plot([], [], color="steelblue", lw=1.8)

    def update(frame):
        t_val  = t_saved[frame]
        psi_n  = psi_num[frame]
        norm_n = calculer_norme(psi_n, x)

        line_dens.set_data(x, np.abs(psi_n)**2)
        line_reel.set_data(x, np.real(psi_n))
        txt_temps.set_text(f"t = {t_val:.2f}")
        txt_norme.set_text(f"norme = {norm_n:.6f}")
        return line_dens, line_reel, txt_temps, txt_norme

    ani = animation.FuncAnimation(fig, update, frames=len(t_saved),
                                  interval=40, blit=True, repeat=True)
    plt.show()


# ═══════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":

    print("=" * 60)
    print("SECTION 4.1 - Simulation avec barriere de potentiel")
    print("=" * 60)
    x, psi_num, t_saved, V = simuler_effet_tunnel(k0=3.0, sigma=2.0, x0=-20.0, a=3.0, V0=5.0)

    print("\n" + "=" * 60)
    print("SECTION 4.2 - Mesure de tau0 et taut")
    print("=" * 60)
    tau0, tau0_th, taut = mesurer_tau0_et_taut(k0=3.0, sigma=2.0, x0=-20.0, a=3.0, V0=5.0)

    print("\n" + "=" * 60)
    print("SECTION 4.3 - Influence de a et V0")
    print("=" * 60)
    influence_parametres(k0=3.0, sigma=2.0, x0=-20.0)

    print("\n" + "=" * 60)
    print("ANIMATION - Propagation avec barriere")
    print("=" * 60)
    animer_tunnel(k0=3.0, sigma=2.0, x0=-20.0, a=3.0, V0=5.0)
