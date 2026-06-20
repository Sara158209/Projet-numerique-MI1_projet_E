# Import des bibliotheques necessaires

import numpy as np
import matplotlib.pyplot as plt
from numpy import pi, exp, sqrt, real, imag


# a. Définir hbar et m (masse de l'électron)

HBAR = 1.054571817e-34   # Constante de Planck réduite (J·s)
MASS = 9.1093837015e-31  # Masse de l'électron (kg)


# b. Définir GaussWP(k0, a, x, t)

def GaussWP(k0, a, x, t):
    a2 = a**2
    denom = MASS * a2 + 2 * 1j * HBAR * t
    prefactor = (1 / (8 * pi**3))**0.25 * sqrt(4 * pi * MASS * a / denom)
    phase = (MASS / 4) * (a2 * k0 + 2 * 1j * x)**2 / denom - a2 * k0**2 / 4
    return prefactor * exp(phase)


# c. Tester et représenter Re(Ψ) et Im(Ψ) à t=0

# Utilisation de valeurs non physiques pour une meilleure visualisation (car les oscillations sont serrées)

K0 = 2.0          # Nombre d'onde central
SIGMA = 0.5       # Largeur du paquet
a = 1 / SIGMA     # a = 2


# Intervalle d'espace 

x = np.linspace(-10, 10, 1000)


# Calcul du paquet à t=0

psi = GaussWP(K0, a, x, 0)


# Tracage des parties réelle et imaginaire

plt.figure(figsize=(10, 6))
plt.plot(x, real(psi), 'b-', label='Partie réelle Re(Ψ)')
plt.plot(x, imag(psi), 'r-', label='Partie imaginaire Im(Ψ)')
plt.xlabel('x')
plt.ylabel('Ψ(x, t=0)')
plt.legend()
plt.grid(True)
plt.title('Paquet d\'ondes gaussien à t=0')
plt.show()


# d. Quelle difficulté rencontrez-vous ?

print("Partie 2.2.d - Difficulté rencontrée :")
print("Avec les vraies valeurs SI:")
print("- La longueur d'onde est très petite : λ = 2π/k0 ≈ 6.28e-10 m")
print("- Les oscillations sont extrêmement rapides")
print("- Le graphique est illisible (trop serré)")
print("- Il faut énormément de points pour visualiser correctement")


# e. Proposer une solution/astuce

print("Partie 2.2.e - Solution/astuce proposée :")
print("1. Utiliser des valeurs non physiques pour la visualisation ")
print("   - k0 = 2.0 (au lieu de 1e10)")
print("   - sigma = 0.5 (au lieu de 1e-10)")
print("2. Ces valeurs permettent de voir clairement les oscillations")
print("3. Les vraies valeurs SI sont conservées dans HBAR et MASS")
print("4. On peut aussi augmenter le nombre de points (N_X = 5000)")
