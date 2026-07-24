import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import fsolve


def C_TD(ntaps):
    return 4 * ntaps**2

def C_FD(ntaps):
    return 4 * ntaps * (3 * np.log2(ntaps) + 5) + 1000

# 1. Encontrar el punto de cruce numéricamente
def diff_C(ntaps):
    return C_TD(ntaps) - C_FD(ntaps)

# Estimación inicial para fsolve
ntaps_guess = 50
ntaps_cross = fsolve(diff_C, ntaps_guess)[0]

print("\n" + "="*65)
print("  Análisis de Complejidad Computacional")
print("="*65)
print(f"  Punto de cruce (NTAPS): {ntaps_cross:.2f} taps")
print(f"  => Para NTAPS > {ntaps_cross:.0f}, conviene FD.")
print(f"  => Para NTAPS < {ntaps_cross:.0f}, conviene TD.")
print("="*65)

# ============================================================
# Figura 1 — CTD y CFD vs NTAPS
# ============================================================
ntaps_vec = np.linspace(10, 200, 500)
ctd_vec = C_TD(ntaps_vec)
cfd_vec = C_FD(ntaps_vec)

fig1, ax1 = plt.subplots(figsize=(9, 5.5), facecolor='#1a1a2e')
ax1.set_facecolor('#0f0f23')

ax1.plot(ntaps_vec, ctd_vec, color='#C44E52', lw=2.5, label='Time Domain ($C_{TD}$)')
ax1.plot(ntaps_vec, cfd_vec, color='#4C72B0', lw=2.5, label='Freq Domain ($C_{FD}$)')

# Marcar punto de cruce
ax1.plot(ntaps_cross, C_TD(ntaps_cross), 'wo', markersize=8)
ax1.annotate(f' Cruce:\n NTAPS = {ntaps_cross:.1f}', 
             xy=(ntaps_cross, C_TD(ntaps_cross)), xytext=(ntaps_cross + 10, C_TD(ntaps_cross) - 10000),
             color='white', fontsize=11, arrowprops=dict(arrowstyle="->", color='white'))

ax1.set_xlabel('Número de taps ($N_{TAPS}$)', color='white', fontsize=12)
ax1.set_ylabel('Multiplicaciones', color='white', fontsize=12)
ax1.set_title('Complejidad Computacional: TD vs FD', color='white', fontsize=13, fontweight='bold')
ax1.tick_params(colors='white')
ax1.spines[:].set_color('#444')
for label in ax1.get_xticklabels() + ax1.get_yticklabels():
    label.set_color('white')
ax1.legend(facecolor='#1a1a2e', labelcolor='white', fontsize=11)
ax1.grid(True, color='#333355', linestyle='--', alpha=0.6)

# Sombrear las regiones
ax1.fill_between(ntaps_vec, 0, max(max(ctd_vec), max(cfd_vec)), where=(ntaps_vec < ntaps_cross), 
                 color='#C44E52', alpha=0.1)
ax1.fill_between(ntaps_vec, 0, max(max(ctd_vec), max(cfd_vec)), where=(ntaps_vec >= ntaps_cross), 
                 color='#4C72B0', alpha=0.1)
ax1.text(ntaps_cross/2, 60000, 'Región TD\n(Menor complejidad)', color='#C44E52', ha='center', fontsize=11, fontweight='bold')
ax1.text(ntaps_cross + 50, 60000, 'Región FD\n(Menor complejidad)', color='#4C72B0', ha='center', fontsize=11, fontweight='bold')
ax1.set_ylim(0, 100000)

fig1.tight_layout()
plt.savefig('complejidad_vs_ntaps.png', dpi=150, bbox_inches='tight', facecolor=fig1.get_facecolor())


# ============================================================
# Figura 2 — Frontera en el plano (L, BR)
# ============================================================
# Parámetros físicos
N       = 4
D       = 20e-6
lambda0 = 1550e-9
c       = 3e8

# NTAPS = (N * BR^2 * D * L * lambda0^2) / c
# => L = (NTAPS * c) / (N * BR^2 * D * lambda0^2)

BR_grid = np.linspace(10e9, 260e9, 500)  # 10 a 260 GBaud

# Calculamos la curva de L donde NTAPS = ntaps_cross
L_boundary = (ntaps_cross * c) / (N * BR_grid**2 * D * lambda0**2)

fig2, ax2 = plt.subplots(figsize=(9, 5.5), facecolor='#1a1a2e')
ax2.set_facecolor('#0f0f23')

# Limitar L a 300 km para la gráfica
ax2.plot(BR_grid / 1e9, L_boundary / 1e3, color='white', lw=3, linestyle='--', 
         label=f'Frontera $N_{{TAPS}}$ = {ntaps_cross:.1f}')

# Sombrear las áreas
ax2.fill_between(BR_grid / 1e9, 0, L_boundary / 1e3, color='#C44E52', alpha=0.4, label='Dominio Temporal (TD)')
ax2.fill_between(BR_grid / 1e9, L_boundary / 1e3, 300, color='#4C72B0', alpha=0.4, label='Dominio Frecuencial (FD)')

ax2.set_xlabel('Baud Rate [GBaud]', color='white', fontsize=12)
ax2.set_ylabel('Longitud de Fibra L [km]', color='white', fontsize=12)
ax2.set_title('Regiones de menor complejidad en función de L y BR', color='white', fontsize=13, fontweight='bold')
ax2.tick_params(colors='white')
ax2.spines[:].set_color('#444')
for label in ax2.get_xticklabels() + ax2.get_yticklabels():
    label.set_color('white')
ax2.legend(facecolor='#1a1a2e', labelcolor='white', fontsize=11, loc='upper right')
ax2.grid(True, color='#333355', linestyle='--', alpha=0.6)
ax2.set_ylim(0, 300)
ax2.set_xlim(10, 260)

# Algunos puntos de ejemplo
ax2.plot(30, 120, 'o', color='#ffcc00', markersize=8)
ax2.annotate(' BR=30, L=120', xy=(30, 120), color='#ffcc00', fontsize=10)

ax2.plot(120, 120, 'o', color='#ffcc00', markersize=8)
ax2.annotate(' BR=120, L=120', xy=(120, 120), color='#ffcc00', fontsize=10)

fig2.tight_layout()
plt.savefig('complejidad_regiones.png', dpi=150, bbox_inches='tight', facecolor=fig2.get_facecolor())

plt.show()

