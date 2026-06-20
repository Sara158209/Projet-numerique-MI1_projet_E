# Partie 3 : Resolution numerique de l'equation de Schrodinger 1D

# Ce qu'on fait :
#   - section 3.1 : on teste nos fonctions de derivation numerique sur f(x) = x^2
#   - section 3.2 : on resout Schrodinger avec Crank-Nicolson et on compare a la solution analytique

import numpy as np
from numpy import pi
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import scipy
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve

HBAR = 1.0
MASS = 1.0



# SECTION 3.1 - derivees numeriques

def derivee_premiere(f, dx):
    """
    Calcule la derivee premiere par differences finies centrees (ordre 2).
    Aux bords on utilise une difference avant/arriere (ordre 1).
    """
    n = len(f)
    df = np.zeros(n, dtype=f.dtype)

    # bord gauche
    df[0] = (f[1] - f[0]) / dx

    # points interieurs
    df[1:-1] = (f[2:] - f[:-2]) / (2.0 * dx)

    # bord droit
    df[-1] = (f[-1] - f[-2]) / dx

    return df


def derivee_seconde(f, dx):
    """
    Calcule la derivee seconde par differences finies centrees (ordre 2).
    Formule : f''(x) ~ [f(x+dx) - 2*f(x) + f(x-dx)] / dx^2
    """
    n = len(f)
    d2f = np.zeros(n, dtype=f.dtype)

    d2f[1:-1] = (f[2:] - 2.0 * f[1:-1] + f[:-2]) / dx**2

    # aux bords on recopie la valeur voisine (condition de Neumann approchee)
    d2f[0]  = d2f[1]
    d2f[-1] = d2f[-2]

    return d2f


def test_derivees(afficher=True):
    """
    Teste les deux fonctions de derivation sur f(x) = x^2
    dont on connait les derivees analytiques : f'(x) = 2x et f''(x) = 2
    """
    print("\n--- Test derivees numeriques (f(x) = x^2) ---")

    x  = np.linspace(1.0, 5.0, 500)
    dx = x[1] - x[0]
    f  = x**2

    # derivee premiere
    df_num = derivee_premiere(f, dx)
    df_ana = 2.0 * x
    err1   = np.abs((df_num - df_ana) / df_ana)

    # derivee seconde
    d2f_num = derivee_seconde(f, dx)
    d2f_ana = 2.0 * np.ones_like(x)
    err2    = np.abs((d2f_num - d2f_ana) / d2f_ana)

    print(f"  Derivee 1ere  - erreur relative max : {err1.max():.3e}")
    print(f"  Derivee 2eme  - erreur relative max : {err2.max():.3e}")

    if not afficher:
        return

    fig, axes = plt.subplots(2, 2, figsize=(12, 7), constrained_layout=True)
    fig.suptitle("Section 3.1 - Verification des derivees numeriques (f(x) = x^2)", fontsize=12)

    # comparaison derivee 1ere
    axes[0, 0].plot(x, df_ana, color="steelblue", lw=2, label="analytique : 2x")
    axes[0, 0].plot(x, df_num, "--", color="crimson", lw=1.8, label="numerique")
    axes[0, 0].set_title("Derivee premiere")
    axes[0, 0].set_xlabel("x")
    axes[0, 0].legend()
    axes[0, 0].grid(alpha=0.4)

    # erreur derivee 1ere
    axes[0, 1].semilogy(x, err1, color="darkorange")
    axes[0, 1].set_title("Erreur relative derivee 1ere")
    axes[0, 1].set_xlabel("x")
    axes[0, 1].grid(alpha=0.4)

    # comparaison derivee 2eme
    axes[1, 0].plot(x, d2f_ana, color="steelblue", lw=2, label="analytique : 2")
    axes[1, 0].plot(x, d2f_num, "--", color="crimson", lw=1.8, label="numerique")
    axes[1, 0].set_title("Derivee seconde")
    axes[1, 0].set_xlabel("x")
    axes[1, 0].legend()
    axes[1, 0].grid(alpha=0.4)

    # erreur derivee 2eme
    axes[1, 1].semilogy(x, err2, color="darkorange")
    axes[1, 1].set_title("Erreur relative derivee 2eme")
    axes[1, 1].set_xlabel("x")
    axes[1, 1].grid(alpha=0.4)

    plt.show()


# SECTION 3.2 - schema de Crank-Nicolson

def construire_matrices_CN(nx, dx, dt, V):
    """
    Construit les matrices A et B (format creux) du schema de Crank-Nicolson.

    nx : nb de points en espace
    dx : pas d'espace
    dt : pas de temps
    V  : tableau du potentiel (taille nx)
    """
    r = 1j * HBAR * dt / (4.0 * MASS * dx**2)
    v = 1j * dt / (2.0 * HBAR) * V  # contribution du potentiel sur la diagonale

    # matrice A (cote implicite)
    diag_A     = (1.0 + 2.0 * r) * np.ones(nx, dtype=complex) + v
    off_diag_A = -r * np.ones(nx - 1, dtype=complex)
    A = diags([off_diag_A, diag_A, off_diag_A], [-1, 0, 1], format="csc")

    # matrice B (cote explicite)
    diag_B     = (1.0 - 2.0 * r) * np.ones(nx, dtype=complex) - v
    off_diag_B = r * np.ones(nx - 1, dtype=complex)
    B = diags([off_diag_B, diag_B, off_diag_B], [-1, 0, 1], format="csc")

    return A, B


def resoudre_schrodinger(x, t_array, psi0, V, save_every=1):
    """
    Resout l'equation de Schrodinger 1D par Crank-Nicolson.

    Retourne :
      - psi_sauvegarde : tableau 2D (n_frames, nx) avec les etats successifs
      - t_sauvegarde   : les instants correspondants
    """
    nx = len(x)
    nt = len(t_array)
    dx = x[1] - x[0]
    dt = t_array[1] - t_array[0]

    A, B = construire_matrices_CN(nx, dx, dt, V)

    # on ne sauvegarde qu'un pas sur save_every pour eviter de saturer la memoire
    indices_save = np.arange(0, nt, save_every)
    # on convertit en set pour que le "if n in indices_save" soit rapide
    indices_save_set = set(indices_save)

    psi_sauvegarde = np.empty((len(indices_save), nx), dtype=complex)
    t_sauvegarde   = t_array[indices_save]

    psi = psi0.copy()
    idx_save = 0

    for n in range(nt):
        if n in indices_save_set:
            psi_sauvegarde[idx_save] = psi
            idx_save += 1

        # on resout A * psi_new = B * psi
        rhs = B.dot(psi)
        psi = spsolve(A, rhs)

    return psi_sauvegarde, t_sauvegarde


# Paquet d'ondes gaussien analytique (solution de reference, particule libre)

def paquet_gaussien(x, t, k0=1.0, sigma=2.0, x0=0.0):
    """
    Solution analytique exacte du paquet d'ondes gaussien pour V=0.

    Formule :
      psi(x,t) = (2*pi*sigma^2)^(-1/4) * (1 + i*hbar*t/(m*sigma^2))^(-1/2)
                 * exp[ i*k0*(x-x0) - (x - centre)^2 / (4*sigma^2*alpha) + phase ]
    avec alpha = 1 + i*hbar*t/(m*sigma^2)
    """
    sigma2 = sigma**2
    alpha  = 1.0 + 1j * HBAR * t / (MASS * sigma2)

    prefacteur = (2.0 * pi * sigma2)**(-0.25) / np.sqrt(alpha)
    centre     = x0 + HBAR * k0 * t / MASS
    phase      = 1j * k0 * (x - x0) - 1j * HBAR * k0**2 * t / (2.0 * MASS)

    return prefacteur * np.exp(-(x - centre)**2 / (4.0 * sigma2 * alpha) + phase)


def calculer_norme(psi, x):
    """Calcule la norme de psi : integrale de |psi|^2 dx par la methode de Simpson."""
    return scipy.integrate.simpson(np.abs(psi)**2, x)

# Comparaison numerique vs analytique

def comparer_numerique_analytique(k0=3.0, sigma=2.0, x0=-15.0):
    """
    Lance la simulation (V=0) et compare avec la solution analytique a plusieurs instants.
    Affiche aussi l'erreur L2 pour chaque instant.
    """
    print("\n=== Section 3.2 - Comparaison numerique / analytique (V = 0) ===")

    # grille espace — plus fine pour reduire la dispersion numerique
    X_MIN, X_MAX = -40.0, 80.0
    N_X = 3000
    x   = np.linspace(X_MIN, X_MAX, N_X)
    dx  = x[1] - x[0]

    # grille temps — pas plus petit pour plus de precision
    dt    = 0.01
    T_MAX = 8.0
    nt    = int(T_MAX / dt) + 1
    t_array = np.linspace(0.0, T_MAX, nt)

    print(f"  Grille espace : nx = {N_X},  dx = {dx:.4f}")
    print(f"  Grille temps  : nt = {nt},  dt = {dt:.4f},  T = {T_MAX}")

    # condition initiale = paquet gaussien a t=0
    psi0  = paquet_gaussien(x, t=0.0, k0=k0, sigma=sigma, x0=x0)
    norm0 = calculer_norme(psi0, x)
    print(f"  Norme initiale : {norm0:.8f}")

    # potentiel nul (particule libre)
    V = np.zeros(N_X)

    # resolution numerique
    save_every = max(1, nt // 300)
    print("  Resolution en cours (ca peut prendre 1-2 minutes)...")
    psi_num, t_saved = resoudre_schrodinger(x, t_array, psi0, V, save_every=save_every)
    print("  Termine !")

    # on compare a 5 instants regulierement espaces
    t_compare = np.linspace(0.0, T_MAX, 5)
    indices   = [np.argmin(np.abs(t_saved - tc)) for tc in t_compare]

    # constrained_layout evite la superposition des titres
    fig, axes = plt.subplots(len(indices), 1, figsize=(12, 3.5 * len(indices)),
                             sharex=True, constrained_layout=True)
    fig.suptitle("Section 3.2 - Evolution du paquet d'ondes gaussien (V = 0)\n"
                 "Crank-Nicolson (rouge) vs Analytique (bleu)", fontsize=12)

    print("\n  Erreur L2 a chaque instant :")
    for ax, idx in zip(axes, indices):
        t_val    = t_saved[idx]
        psi_ana  = paquet_gaussien(x, t=t_val, k0=k0, sigma=sigma, x0=x0)
        dens_num = np.abs(psi_num[idx])**2
        dens_ana = np.abs(psi_ana)**2
        norm_num = calculer_norme(psi_num[idx], x)
        errL2    = np.sqrt(scipy.integrate.simpson((dens_num - dens_ana)**2, x))

        ax.plot(x, dens_ana, color="steelblue", lw=2.0, label="analytique |psi|^2")
        ax.plot(x, dens_num, "--", color="crimson", lw=1.6, label="numerique |psi|^2")
        ax.set_ylabel(r"$|\psi(x,t)|^2$")
        ax.set_title(f"t = {t_val:.2f}   norme num = {norm_num:.6f}   erreur L2 = {errL2:.3e}",
                     fontsize=10, pad=4)
        ax.legend(fontsize=9, loc="upper right")
        ax.grid(True, alpha=0.4)

        print(f"    t = {t_val:5.2f}  ->  norme = {norm_num:.6f}  |  erreur L2 = {errL2:.3e}")

    axes[-1].set_xlabel("x")
    plt.show()


# Animation numerique vs analytique

def animer(k0=3.0, sigma=2.0, x0=-15.0, t_max=8.0, n_frames=200):
    """
    Anime la densite de probabilite numerique vs analytique pour V=0.
    """
    X_MIN, X_MAX = -40.0, 80.0
    N_X = 3000
    x   = np.linspace(X_MIN, X_MAX, N_X)
    dt  = 0.01
    nt  = int(t_max / dt) + 1
    t_array = np.linspace(0.0, t_max, nt)

    psi0 = paquet_gaussien(x, t=0.0, k0=k0, sigma=sigma, x0=x0)
    V    = np.zeros(N_X)

    save_every = max(1, nt // n_frames)
    print("Calcul de la simulation pour l'animation (peut prendre quelques minutes)...")
    psi_num, t_saved = resoudre_schrodinger(x, t_array, psi0, V, save_every=save_every)
    n_frames_reel = len(t_saved)
    print(f"Termine - {n_frames_reel} images.")

    y_max = np.abs(psi0)**2 * 2.0

    fig, (ax_haut, ax_bas) = plt.subplots(2, 1, figsize=(12, 7), sharex=True,
                                          constrained_layout=True)
    fig.suptitle("Paquet d'ondes gaussien libre (V = 0)\n"
                 "Crank-Nicolson (rouge) vs Analytique (bleu)", fontsize=12)

    # graphe du haut : densite de probabilite
    ax_haut.set_xlim(X_MIN, X_MAX)
    ax_haut.set_ylim(0, y_max.max())
    ax_haut.set_ylabel(r"$|\psi(x,t)|^2$")
    ax_haut.grid(True, alpha=0.4)
    line_ana_d, = ax_haut.plot([], [], color="steelblue", lw=2, label="analytique")
    line_num_d, = ax_haut.plot([], [], "--", color="crimson", lw=1.8, label="numerique")
    txt_temps   = ax_haut.text(0.02, 0.88, "", transform=ax_haut.transAxes, fontsize=10)
    txt_norme   = ax_haut.text(0.02, 0.75, "", transform=ax_haut.transAxes, fontsize=9, color="gray")
    ax_haut.legend(loc="upper right")

    # graphe du bas : partie reelle
    psi_max = np.abs(psi0).max() * 1.5
    ax_bas.set_xlim(X_MIN, X_MAX)
    ax_bas.set_ylim(-psi_max, psi_max)
    ax_bas.axhline(0, color="gray", lw=0.5, ls="--")
    ax_bas.set_ylabel(r"Re$[\psi(x,t)]$")
    ax_bas.set_xlabel("x")
    ax_bas.grid(True, alpha=0.4)
    line_ana_r, = ax_bas.plot([], [], color="steelblue", lw=2)
    line_num_r, = ax_bas.plot([], [], "--", color="crimson", lw=1.8)

    def update(frame):
        t_val   = t_saved[frame]
        psi_ana = paquet_gaussien(x, t=t_val, k0=k0, sigma=sigma, x0=x0)
        psi_n   = psi_num[frame]
        norm_n  = calculer_norme(psi_n, x)

        line_ana_d.set_data(x, np.abs(psi_ana)**2)
        line_num_d.set_data(x, np.abs(psi_n)**2)
        line_ana_r.set_data(x, np.real(psi_ana))
        line_num_r.set_data(x, np.real(psi_n))
        txt_temps.set_text(f"t = {t_val:.2f}")
        txt_norme.set_text(f"norme = {norm_n:.6f}")
        return line_ana_d, line_num_d, line_ana_r, line_num_r, txt_temps, txt_norme

    ani = animation.FuncAnimation(fig, update, frames=n_frames_reel,
                                  interval=40, blit=True, repeat=True)
    plt.show()


# MAIN

if __name__ == "__main__":

    print("=" * 60)
    print("SECTION 3.1 - derivation numerique")
    print("=" * 60)
    test_derivees(afficher=True)

    print("\n" + "=" * 60)
    print("SECTION 3.2 - resolution equation de Schrodinger")
    print("=" * 60)
    comparer_numerique_analytique(k0=3.0, sigma=2.0, x0=-15.0)
