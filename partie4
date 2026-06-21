# PARTIE 4 - EFFET TUNNEL : PAQUET D'ONDES GAUSSIEN + BARRIERE DE POTENTIEL

# Import des bibliotheques necessaires
import numpy as np
from numpy import pi
import scipy.integrate
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
import matplotlib.pyplot as plt

HBAR = 1.0
MASS = 1.0


# Fonctions de base et calcul numerique

def construire_matrices_CN(nx, dx, dt, V):
    """
    Construit les matrices A et B pour le schema de Crank-Nicolson.
    
    A * psi_{n+1} = B * psi_n
    """
    # Coefficients du schema
    r = 1j * HBAR * dt / (4.0 * MASS * dx**2)     # Terme cinetique
    v = 1j * dt / (2.0 * HBAR) * V                # Terme potentiel

    # Matrice A (cote implicite)
    diag_A     = (1.0 + 2.0 * r) * np.ones(nx, dtype=complex) + v
    off_diag_A = -r * np.ones(nx - 1, dtype=complex)
    matrice_A  = diags([off_diag_A, diag_A, off_diag_A], [-1, 0, 1], format="csc")

    # Matrice B (cote explicite)
    diag_B     = (1.0 - 2.0 * r) * np.ones(nx, dtype=complex) - v
    off_diag_B = r * np.ones(nx - 1, dtype=complex)
    matrice_B  = diags([off_diag_B, diag_B, off_diag_B], [-1, 0, 1], format="csc")

    return matrice_A, matrice_B


def resoudre_schrodinger(x, t_array, psi0, V, save_every=1):
  
    nx = len(x)
    nt = len(t_array)
    dx = x[1] - x[0]
    dt = t_array[1] - t_array[0]

    # Construction des matrices
    matrice_A, matrice_B = construire_matrices_CN(nx, dx, dt, V)

    # Indices de sauvegarde (pour ne pas saturer la RAM)
    indices_save = np.arange(0, nt, save_every)
    indices_save_set = set(indices_save)
    
    # Pre-allocation
    psi_sauvegarde = np.empty((len(indices_save), nx), dtype=complex)
    t_sauvegarde = t_array[indices_save]

    psi = psi0.copy()
    idx_save = 0

    # Boucle temporelle
    for n in range(nt):
        # Sauvegarde si necessaire
        if n in indices_save_set:
            psi_sauvegarde[idx_save] = psi
            idx_save += 1
        
        # Resolution de A * psi_{n+1} = B * psi_n
        rhs = matrice_B.dot(psi)
        psi = spsolve(matrice_A, rhs)

    return psi_sauvegarde, t_sauvegarde


def paquet_gaussien(x, t, k0=3.0, sigma=2.0, x0=0.0):
    
    sigma2 = sigma**2
    alpha  = 1.0 + 1j * HBAR * t / (MASS * sigma2)
    
    # Prefacteur de normalisation
    prefacteur = (2.0 * pi * sigma2)**(-0.25) / np.sqrt(alpha)
    
    # Centre du paquet
    centre = x0 + HBAR * k0 * t / MASS
    
    # Phase
    phase = 1j * k0 * (x - x0) - 1j * HBAR * k0**2 * t / (2.0 * MASS)
    
    return prefacteur * np.exp(-(x - centre)**2 / (4.0 * sigma2 * alpha) + phase)


def calculer_norme(psi, x):
    return float(scipy.integrate.simpson(np.abs(psi)**2, x=x))


def creer_barriere(x, x_debut, largeur_a, hauteur_V0):
    """
    Cree une barriere de potentiel rectangulaire.
    
    V(x) = V0 si x_debut <= x <= x_debut + largeur_a
    V(x) = 0 sinon
    """
    V = np.zeros_like(x)
    masque = (x >= x_debut) & (x <= x_debut + largeur_a)
    V[masque] = hauteur_V0
    return V


# 1.b ; 1.c Mesures et analyses

def calculer_position_moyenne(psi, x):
    densite = np.abs(psi)**2
    return float(scipy.integrate.simpson(x * densite, x=x))


def mesurer_temps_traversee(psi_sauvegarde, t_sauvegarde, x, x_ref):
   
    # Calcul de <x>(t) pour chaque instant
    positions = np.array([calculer_position_moyenne(psi, x) for psi in psi_sauvegarde])

    # Recherche de l'instant ou <x> franchit x_ref
    for i in range(len(positions) - 1):
        if positions[i] <= x_ref <= positions[i+1]:
            # Interpolation lineaire pour plus de precision
            ratio = (x_ref - positions[i]) / (positions[i+1] - positions[i])
            t_traversee = t_sauvegarde[i] + ratio * (t_sauvegarde[i+1] - t_sauvegarde[i])
            return t_traversee, positions

    print(f"  Attention : le paquet n'a pas atteint x = {x_ref:.1f} avant la fin.")
    return None, positions


# 1.a Affichage graphique

def afficher_graphes(x, V, psi_num, t_saved, positions, T_MAX, V0, largeur_a, 
                     k0, E_moy, x_ref, x_barriere, tau_t, tau_0):
   
    # Selection de 5 instants
    t_compare = np.linspace(0.0, T_MAX, 5)
    indices = [np.argmin(np.abs(t_saved - tc)) for tc in t_compare]

    # Figure 1 : Evolution temporelle
    fig, axes = plt.subplots(len(indices), 1, figsize=(13, 3.2 * len(indices)),
                             sharex=True, constrained_layout=True)
    
    statut = '[EFFET TUNNEL]' if E_moy < V0 else '[E > V0]'
    fig.suptitle(f"Partie 4 - Paquet d'ondes + barriere (V0={V0}, a={largeur_a}, k0={k0})\n"
                 f"E={E_moy:.2f}  {statut}", fontsize=12)

    for ax, idx in zip(axes, indices):
        # Densite de probabilite
        dens_num = np.abs(psi_num[idx])**2
        ax.plot(x, dens_num, color="crimson", lw=1.8, label=r"$|\psi|^2$")

        # Barriere de potentiel (en fond)
        V_affiche = (V / V.max() * dens_num.max() * 0.8) if V.max() > 0 else V
        ax.fill_between(x, 0, V_affiche, color="gray", alpha=0.3, label=f"V(x) [V0={V0}]")
        
        # Ligne verticale x_ref
        ax.axvline(x_ref, color="green", lw=1, ls="--", alpha=0.7, label=f"x_ref={x_ref:.1f}")

        ax.set_ylabel(r"$|\psi(x,t)|^2$")
        ax.set_title(f"t = {t_saved[idx]:.2f}   norme = {calculer_norme(psi_num[idx], x):.5f}", fontsize=10, pad=3)
        ax.legend(fontsize=8, loc="upper right")
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel("x")
    plt.show()

    # Figure 2 : Position moyenne <x>(t)
    fig2, ax2 = plt.subplots(figsize=(10, 4), constrained_layout=True)
    ax2.plot(t_saved, positions, color="steelblue", lw=2, label="<x>(t) numerique (avec barriere)")
    ax2.axhline(x_ref, color="green", ls="--", lw=1.5, label=f"x_ref = {x_ref:.1f}")
    ax2.axhline(x_barriere, color="gray", ls=":", lw=1.5, label=f"debut barriere = {x_barriere:.1f}")
    
    if tau_t is not None:
        ax2.axvline(tau_t, color="crimson", ls="--", lw=1.5, label=f"tau_t_num = {tau_t:.2f}")
    if tau_0 is not None:
        ax2.axvline(tau_0, color="orange", ls="--", lw=1.5, label=f"tau_0_num (libre) = {tau_0:.2f}")
    
    ax2.set(xlabel="t", ylabel="<x>(t)", title="Position moyenne du paquet d'ondes au cours du temps")
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.4)
    plt.show()


# Lancement de la simulation complete
def simuler_barriere(k0=3.0, sigma=2.0, x0=-20.0, x_barriere=0.0, 
                     largeur_a=3.0, V0=4.0, T_MAX=20.0, afficher=True):
   
    # Energie moyenne du paquet
    E_moy = HBAR**2 * k0**2 / (2.0 * MASS)
    print(f"\n  Energie moyenne du paquet : E = {E_moy:.2f}")
    print(f"  Hauteur de la barriere    : V0 = {V0:.2f}")

    # Grilles spatio-temporelles
    N_X = 3000
    x = np.linspace(-60.0, 60.0, N_X)
    dt = 0.01
    t_array = np.linspace(0.0, T_MAX, int(T_MAX / dt) + 1)
    save_every = max(1, len(t_array) // 400)
    
    # Condition initiale
    psi0 = paquet_gaussien(x, t=0.0, k0=k0, sigma=sigma, x0=x0)
    x_ref = x_barriere + largeur_a  # Point d'arrivee

    # Simulation 1: Particule libre (V=0) 
    print("  -> Simulation 1/2 (Particule libre) en cours...")
    V_libre = np.zeros_like(x)
    psi_num_libre, t_saved = resoudre_schrodinger(x, t_array, psi0, V_libre, save_every=save_every)
    
    # 1.b Calcul de tau_0_num 
    tau_0_num, positions_libre = mesurer_temps_traversee(psi_num_libre, t_saved, x, x_ref)

    # Simulation 2: Avec barriere (V=V0)
    print("  -> Simulation 2/2 (Avec barriere) en cours...")
    V_barriere = creer_barriere(x, x_barriere, largeur_a, V0)
    psi_num_barriere, _ = resoudre_schrodinger(x, t_array, psi0, V_barriere, save_every=save_every)
    
    # 1.c Calcul de tau_t_num 
    tau_t_num, positions_barriere = mesurer_temps_traversee(psi_num_barriere, t_saved, x, x_ref)

    # Comparaison theorique

    v_groupe = HBAR * k0 / MASS
    distance = x_ref - x0
    tau_0_th = distance / v_groupe

    # Affichage des resultats

    print("\n  --- Resultats des temps de traversee ---")
    print(f"  Distance a parcourir    : {distance:.2f} (v_g = {v_groupe:.3f})")
    print(f"  Temps theorique (tau_0_th) : {tau_0_th:.3f}")
    
    if tau_0_num is not None:
        print(f"  Temps NUMERIQUE libre (tau_0_num) : {tau_0_num:.3f}")
        print(f"  -> Ecart theorie/numerique : {abs(tau_0_th - tau_0_num):.4f}")
        
    if tau_t_num is not None:
        print(f"  Temps NUMERIQUE barriere (tau_t_num) : {tau_t_num:.3f}")
        if tau_0_num is not None:
            print(f"  -> Retard lie a la barriere (tau_t_num - tau_0_num) : {tau_t_num - tau_0_num:.3f}")

    # 3.a Calcul de T et R

    psi_final = psi_num_barriere[-1]
    masque_trans = x > x_ref      # Zone transmise
    masque_refl  = x < x_barriere # Zone reflechie
    
    T_num = float(scipy.integrate.simpson(np.abs(psi_final[masque_trans])**2, x=x[masque_trans]))
    R_num = float(scipy.integrate.simpson(np.abs(psi_final[masque_refl])**2, x=x[masque_refl]))
    
    print(f"\n  Probabilite de transmission : T = {T_num:.4f}")
    print(f"  Probabilite de reflexion    : R = {R_num:.4f}")
    print(f"  Verification norme (T+R)    : {T_num + R_num:.4f}")

    # Affichage des graphiques 
    if afficher:
        afficher_graphes(x, V_barriere, psi_num_barriere, t_saved, positions_barriere, T_MAX, V0, 
                         largeur_a, k0, E_moy, x_ref, x_barriere, tau_t_num, tau_0_num)

    return tau_t_num, tau_0_num, T_num, R_num



# 1.d Etude de l'influence de la largeur a de la barriere 

def etude_influence_largeur(k0=3.0, sigma=2.0, x0=-20.0, x_barriere=0.0, 
                            V0=4.0, largeurs=[1.0, 2.0, 3.0, 4.0, 5.0]):
   
    print("\n Etude influence de la largeur a ")
    resultats = []

    # Boucle sur les differentes largeurs
    for a in largeurs:
        tau_t, tau_0, T, R = simuler_barriere(k0=k0, sigma=sigma, x0=x0, x_barriere=x_barriere, 
                                              largeur_a=a, V0=V0, T_MAX=25.0, afficher=False)
        resultats.append((a, tau_0, tau_t, T, R))

    # Tracage des resultats
    a_vals = [r[0] for r in resultats]
    
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    fig.suptitle(f"Influence de la largeur a (V0={V0}, k0={k0})", fontsize=12)

    # Graphique 1 : Temps de traversee vs a
    axes[0].plot(a_vals, [r[1] for r in resultats], "o-", label="tau_0_num (libre)")
    axes[0].plot([r[0] for r in resultats if r[2] is not None], 
                 [r[2] for r in resultats if r[2] is not None], "s--", color="crimson", label="tau_t_num (barriere)")
    axes[0].set(xlabel="largeur a", ylabel="temps de traversee", title="Traversee vs Largeur")
    axes[0].legend()
    axes[0].grid(alpha=0.4)

    # Graphique 2 : T et R vs a
    axes[1].plot(a_vals, [r[3] for r in resultats], "o-", color="green", label="Transmission T")
    axes[1].plot(a_vals, [r[4] for r in resultats], "s--", color="orange", label="Reflexion R")
    axes[1].set(xlabel="largeur a", ylabel="probabilite", title="T et R vs Largeur")
    axes[1].legend()
    axes[1].grid(alpha=0.4)

    plt.show()

# 1.e Etude de l'influence de la hauteur V0 de la barriere 
def etude_influence_V0(k0=3.0, sigma=2.0, x0=-20.0, x_barriere=0.0, 
                       largeur_a=3.0, V0_vals=[1.0, 2.0, 3.0, 4.0, 5.0, 7.0, 10.0]):
  
    E_moy = HBAR**2 * k0**2 / (2.0 * MASS)
    print(f"\n Etude influence de V0 (E_moy = {E_moy:.2f}) ")
    resultats = []

    # Boucle sur les differentes hauteurs
    for V0 in V0_vals:
        tau_t, tau_0, T, R = simuler_barriere(k0=k0, sigma=sigma, x0=x0, x_barriere=x_barriere, 
                                              largeur_a=largeur_a, V0=V0, T_MAX=25.0, afficher=False)
        resultats.append((V0, tau_0, tau_t, T, R))

    # Tracage des resultats
    V0_list = [r[0] for r in resultats]
    
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    fig.suptitle(f"Influence de V0 (a={largeur_a}, E_moy={E_moy:.2f})", fontsize=12)

    # Graphique 1 : tau_t vs V0
    taut_ok = [(r[0], r[2]) for r in resultats if r[2] is not None]
    if taut_ok:
        axes[0].plot([r[0] for r in taut_ok], [r[1] for r in taut_ok], "s--", color="crimson", label="tau_t_num")
    axes[0].axhline(resultats[0][1], color="steelblue", ls="--", label=f"tau_0_num = {resultats[0][1]:.2f}")
    axes[0].axvline(E_moy, color="gray", ls=":", label="E_moy")
    axes[0].set(xlabel="V0", ylabel="temps de traversee", title="Traversee vs V0")
    axes[0].legend()
    axes[0].grid(alpha=0.4)

    # Graphique 2 : T et R vs V0
    axes[1].plot(V0_list, [r[3] for r in resultats], "o-", color="green", label="Transmission T")
    axes[1].plot(V0_list, [r[4] for r in resultats], "s--", color="orange", label="Reflexion R")
    axes[1].axvline(E_moy, color="gray", ls=":")
    axes[1].set(xlabel="V0", ylabel="probabilite", title="T et R vs V0")
    axes[1].legend()
    axes[1].grid(alpha=0.4)

    plt.show()


# Execution
if __name__ == "__main__":
    print("PARTIE 4 - Simulation barriere de potentiel")

    # Lancement de la simulation
    simuler_barriere(
        k0=3.0, sigma=2.0, x0=-20.0, 
        x_barriere=0.0, largeur_a=3.0, V0=4.0, 
        T_MAX=20.0, afficher=True
    )
