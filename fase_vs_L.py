import numpy as np
import matplotlib.pyplot as plt

# --- Parámetros del sistema ---
BR      = 120e9          # Bit-rate [baud]
N       = 4              # Oversampling
fs      = N * BR         # Frecuencia de muestreo [Hz]

D       = 20e-6          # Dispersión cromática  [s/m^2]  (ps/nm·km convertido)
lambda0 = 1550e-9        # Longitud de onda [m]
c       = 3e8            # Velocidad de la luz [m/s]

# beta2 [s^2/m]
beta2 = -(D * lambda0**2) / (2 * np.pi * c)

# --- 4 valores representativos de L [km] ---
L_values_km = [30, 60, 120, 240]          # km
L_values_m  = [L * 1e3 for L in L_values_km]

# --- Vector de frecuencias (solo en la banda útil ±fs/2) ---
Nfft = 8192
f = np.fft.fftshift(np.fft.fftfreq(Nfft, d=1/fs))   # Hz
w = 2 * np.pi * f                                     # rad/s

# ============================================================
# Figura 1 — Fase de H_CD  para cada L  (escala natural)
# ============================================================
colors   = ['#4C72B0', '#DD8452', '#55A868', '#C44E52']
styles   = ['-', '--', '-.', ':']

fig, axes = plt.subplots(2, 1, figsize=(11, 8),
                         facecolor='#1a1a2e', constrained_layout=True)
fig.suptitle('Fase de la respuesta en frecuencia del canal de fibra\n'
             r'$\phi(f) = \frac{\beta_2}{2}\,L\,(2\pi f)^2$',
             fontsize=14, color='white', fontweight='bold')

ax1, ax2 = axes

for L_m, L_km, col, ls in zip(L_values_m, L_values_km, colors, styles):
    # Fase analítica exacta (sin enrollamiento)
    phi = (beta2 / 2) * L_m * w**2        # [rad]

    ax1.plot(f / 1e9, phi, color=col, linestyle=ls, lw=2,
             label=f'L = {L_km} km')

for ax in (ax1, ax2):
    ax.set_facecolor('#0f0f23')
    ax.tick_params(colors='white')
    ax.spines[:].set_color('#444')
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_color('white')

ax1.set_xlim(-fs/2e9, fs/2e9)
ax1.set_xlabel('Frecuencia [GHz]', color='white', fontsize=11)
ax1.set_ylabel('Fase [rad]', color='white', fontsize=11)
ax1.set_title('Fase total  φ(f)  (parabólica en f, lineal en L)',
              color='#aad4f5', fontsize=11)
ax1.legend(facecolor='#1a1a2e', labelcolor='white', fontsize=10)
ax1.grid(True, color='#333355', linestyle='--', alpha=0.6)

# --- subplot 2: Fase normalizada por L  (debe colapsar en una curva) ---
for L_m, L_km, col, ls in zip(L_values_m, L_values_km, colors, styles):
    phi_norm = (beta2 / 2) * w**2         # phi / L  => independiente de L
    ax2.plot(f / 1e9, phi_norm * 1e3,     # x1e3 para escalar a rad/km
             color=col, linestyle=ls, lw=2, label=f'L = {L_km} km')

ax2.set_xlim(-fs/2e9, fs/2e9)
ax2.set_xlabel('Frecuencia [GHz]', color='white', fontsize=11)
ax2.set_ylabel(r'$\phi(f)\,/\,L$  [rad/km]', color='white', fontsize=11)
ax2.set_title(r'Fase normalizada por L   →   colapsa en una única curva (independiente de L)',
              color='#aad4f5', fontsize=11)
ax2.legend(facecolor='#1a1a2e', labelcolor='white', fontsize=10)
ax2.grid(True, color='#333355', linestyle='--', alpha=0.6)

plt.savefig('fase_vs_L_subplot.png', dpi=150, bbox_inches='tight',
            facecolor=fig.get_facecolor())

# ============================================================
# Figura 2 — Comparación directa de las fases en overlay
# ============================================================
fig2, ax = plt.subplots(figsize=(11, 5), facecolor='#1a1a2e')
ax.set_facecolor('#0f0f23')

for L_m, L_km, col, ls in zip(L_values_m, L_values_km, colors, styles):
    phi = (beta2 / 2) * L_m * w**2
    phi_max = np.max(np.abs(phi))
    ax.plot(f / 1e9, phi, color=col, linestyle=ls, lw=2.2,
            label=f'L = {L_km} km  (|φ|_max ≈ {phi_max:.0f} rad)')

ax.set_xlim(-fs/2e9, fs/2e9)
ax.set_xlabel('Frecuencia [GHz]', color='white', fontsize=12)
ax.set_ylabel('Fase [rad]', color='white', fontsize=12)
ax.set_title(
    r'$H_{CD}(f) = e^{\,j\,\frac{\beta_2}{2} L\,(2\pi f)^2}$  — Barrido de L',
    color='white', fontsize=13, fontweight='bold')
ax.tick_params(colors='white')
ax.spines[:].set_color('#444')
for label in ax.get_xticklabels() + ax.get_yticklabels():
    label.set_color('white')
ax.legend(facecolor='#1a1a2e', labelcolor='white', fontsize=10)
ax.grid(True, color='#333355', linestyle='--', alpha=0.6)

fig2.tight_layout()
plt.savefig('fase_vs_L_overlay.png', dpi=150, bbox_inches='tight',
            facecolor=fig2.get_facecolor())

# ============================================================
# Figura 3 — φ_max vs L (linealidad explícita)
# ============================================================
L_sweep   = np.linspace(10e3, 300e3, 300)
f_borde   = fs / 2
w_borde   = 2 * np.pi * f_borde
phi_max_sweep = np.abs((beta2 / 2) * L_sweep * w_borde**2)

fig3, ax3 = plt.subplots(figsize=(9, 4), facecolor='#1a1a2e')
ax3.set_facecolor('#0f0f23')

ax3.plot(L_sweep / 1e3, phi_max_sweep, color='#4C72B0', lw=2.5)

for L_m, L_km, col in zip(L_values_m, L_values_km, colors):
    phi_pt = np.abs((beta2 / 2) * L_m * w_borde**2)
    ax3.scatter(L_km, phi_pt, color=col, zorder=5, s=90,
                label=f'{L_km} km → {phi_pt:.0f} rad')

ax3.set_xlabel('Longitud de fibra L [km]', color='white', fontsize=12)
ax3.set_ylabel(r'$|\phi|_{max}$ a $f = f_s/2$  [rad]', color='white', fontsize=12)
ax3.set_title(r'Fase máxima en borde de banda — dependencia lineal con L',
              color='white', fontsize=12, fontweight='bold')
ax3.tick_params(colors='white')
ax3.spines[:].set_color('#444')
for label in ax3.get_xticklabels() + ax3.get_yticklabels():
    label.set_color('white')
ax3.legend(facecolor='#1a1a2e', labelcolor='white', fontsize=9)
ax3.grid(True, color='#333355', linestyle='--', alpha=0.6)

fig3.tight_layout()
plt.savefig('fase_max_vs_L.png', dpi=150, bbox_inches='tight',
            facecolor=fig3.get_facecolor())

plt.show()

# ============================================================
# Resumen numérico
# ============================================================
print("\n" + "="*60)
print("  Barrido de L — Fase máxima del canal de fibra")
print("="*60)
print(f"  beta2 = {beta2:.4e} s^2/m")
print(f"  fs    = {fs/1e9:.1f} GHz\n")
print(f"  {'L [km]':>10}  |  {'phi_max [rad]':>16}  |  {'Relacion phi/phi_30':>20}")
print("-"*60)
phi_ref = None
for L_m, L_km in zip(L_values_m, L_values_km):
    phi_max = np.abs((beta2 / 2) * L_m * w_borde**2)
    if phi_ref is None:
        phi_ref = phi_max
    ratio   = phi_max / phi_ref
    print(f"  {L_km:>10}  |  {phi_max:>16.1f}  |  {ratio:>20.2f}x")
print("="*60)
print("\n CONCLUSION:")
print("  phi(f, L) = (beta2/2) * L * (2*pi*f)^2")
print("  => La fase es LINEAL en L:")
print("     Al doblar L, la fase se duplica.")
print("     Al cuadruplicar L, la fase se cuadruplica.")
print("  => La forma parabólica en f NO cambia con L,")
print("     solo escala su amplitud proporcionalmente.\n")
