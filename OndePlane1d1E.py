# Import des bibliotheques necessaires pour les calculs 

import numpy as np
import matplotlib.pyplot as plt
from numpy import pi, exp, sqrt, real, imag


# Fonctions de base pour les ondes planes

# Calcul d'une onde plane 1D complexe
def PlaneWave(amp, k, omega, x, t):
    return amp * np.exp(1j * (k * x - omega * t))
  
# Calcul de la longueur d'onde à partir du nombre d'onde k
def Compute_wavelength(k):
    return 2 * pi / k
  
# Relation de dispersion lineaire
def Compute_omega_linear(k, speed=1.0):
    return speed * k
  
# Relation de dispersion de Schrödinger pour une particule libre
def Compute_omega_schrodinger(k, hbar=1.0, mass=1.0):
    return hbar * k**2 / (2 * mass)


# Superposition de 3 ondes planes
def Superposition_3_ondes(x, k0, dk, A=1.0):

    psi1 = PlaneWave(A, k0, 0, x, 0)
    psi2 = PlaneWave(A/2, k0 - dk/2, 0, x, 0)
    psi3 = PlaneWave(A/2, k0 + dk/2, 0, x, 0)
    return psi1 + psi2 + psi3


# Calcul de l'enveloppe de la superposition 
def Envelope(x, A=1.0, dk=1.0):
    return A * np.abs(1 + np.cos(dk * x / 2))


# Représentation graphique
    
# Représente une onde plane (parties réelle et imaginaire)

def Plot_plane_wave():
    x = np.linspace(-10, 10, 1000)
    k, omega = 2.0, 4.0
    psi = PlaneWave(1.0, k, omega, x, 0)
    
    fig, axes = plt.subplots(2, 1, figsize=(10, 6))
    axes[0].plot(x, real(psi), 'b-', label='Partie réelle')
    axes[0].set_ylabel('Re(Ψ)')
    axes[0].legend()
    axes[0].grid(True)
    
    axes[1].plot(x, imag(psi), 'r-', label='Partie imaginaire')
    axes[1].set_ylabel('Im(Ψ)')
    axes[1].set_xlabel('x')
    axes[1].legend()
    axes[1].grid(True)
    
    plt.suptitle('Onde plane à t=0')
    plt.tight_layout()
    plt.show()


# Représente la superposition de 3 ondes planes et son enveloppe

def Plot_superposition():
    k0, dk = 2.0, 0.5
    A = 1.0
    x_min = -pi / dk
    x_max = pi / dk
    x = np.linspace(x_min, x_max, 2000)
    
# Calcul de 3 ondes individuelles

    psi1 = PlaneWave(A, k0, 0, x, 0)
    psi2 = PlaneWave(A/2, k0 - dk/2, 0, x, 0)
    psi3 = PlaneWave(A/2, k0 + dk/2, 0, x, 0)
    psi_super = Superposition_3_ondes(x, k0, dk, A)
    env = Envelope(x, A, dk)
    
    plt.figure(figsize=(12, 6))
    
# Tracage des ondes individuelles

    plt.plot(x, real(psi1), 'b-', alpha=0.5, label='Onde 1 (k0)')
    plt.plot(x, real(psi2), 'g-', alpha=0.5, label='Onde 2 (k0-dk/2)')
    plt.plot(x, real(psi3), 'r-', alpha=0.5, label='Onde 3 (k0+dk/2)')
    
# Tracage de la superposition et l'enveloppe

    plt.plot(x, real(psi_super), 'k-', linewidth=2, label='Superposition')
    plt.plot(x, env, 'k--', linewidth=1.5, label='Enveloppe')
    plt.plot(x, -env, 'k--', linewidth=1.5)
    
    plt.xlabel('x')
    plt.ylabel('Re(Ψ)')
    plt.legend()
    plt.grid(True)
    plt.title('Superposition de 3 ondes planes et son enveloppe')
    plt.xlim(x_min, x_max)
    plt.show()

# Execution 

if __name__ == "__main__":
    print(" Onde plane ")
    Plot_plane_wave()
    
    print("\n Superposition de 3 ondes planes ")
    Plot_superposition()
