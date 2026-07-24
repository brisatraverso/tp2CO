import numpy as np
import matplotlib.pyplot as plt

# --- Parámetros fijos ---
N       = 4              # Oversampling (sps)
L_fiber = 120e3          # Longitud de fibra [m]

D       = 20e-6          # Dispersión cromática [s/m^2]
lambda0 = 1550e-9        # Longitud de onda [m]
c       = 3e8            # Velocidad de la luz [m/s]

# beta2 [s^2/m]
beta2 = -(D * lambda0**2) / (2 * np.pi * c)

# --- 4 valores representativos de BR [GBaud] ---
BR_values_G  = [30, 60, 120, 240]            # GBaud
BR_values_hz = [BR * 1e9 for BR in BR_values_G]

# ============================================================
# Figura 1 — Fase vs frecuencia normalizada (f/BR)
#            Permite comparar la forma de la fase en cada caso
# ============================================================
colors = ['#4C72B0', '#DD8452', '#55A868', '#C44E52']
styles = ['-', '--', '-.', ':']

fig, axes = plt.subplots(2, 1, figsize=(11, 8),
                         facecolor='#1a1a2e', constrained_layout=True)
fig.suptitle('Fase de la respuesta en frecuencia del canal de fibra\n'
             r'$\phi(f) = \frac{\beta_2}{2}\,L\,(2\pi f)^2$  — Barrido de Baud Rate',
             fontsize=13, color='white', fontweight='bold')

ax1, ax2 = axes

for BR, BR_G, col, ls in zip(BR_values_hz, BR_values_G, colors, styles):
    fs  = N * BR
    Nfft = 8192
    f   = np.fft.fftshift(np.fft.fftfreq(Nfft, d=1/fs))
    w   = 2 * np.pi * f
    phi = (beta2 / 2) * L_fiber * w**2

    # Plot vs frecuencia absoluta [GHz]
    ax1.plot(f / 1e9, phi, color=col, linestyle=ls, lw=2,
             label=f'BR = {BR_G} GBaud  (fs = {N*BR_G} GHz)')

    # Plot vs frecuencia normalizada f/BR (adimensional)
    f_norm = f / BR          # adimensional
    ax2.plot(f_norm, phi, color=col, linestyle=ls, lw=2,
             label=f'BR = {BR_G} GBaud')

for ax in (ax1, ax2):
    ax.set_facecolor('#0f0f23')
    ax.tick_params(colors='white')
    ax.spines[:].set_color('#444')
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_color('white')
    ax.legend(facecolor='#1a1a2e', labelcolor='white', fontsize=9)
    ax.grid(True, color='#333355', linestyle='--', alpha=0.6)

ax1.set_xlabel('Frecuencia absoluta [GHz]', color='white', fontsize=11)
ax1.set_ylabel('Fase [rad]', color='white', fontsize=11)
ax1.set_title('Fase φ(f) — frecuencia absoluta (cada BR ocupa banda distinta)',
              color='#aad4f5', fontsize=11)

ax2.set_xlabel('Frecuencia normalizada  f / BR  [adimensional]', color='white', fontsize=11)
ax2.set_ylabel('Fase [rad]', color='white', fontsize=11)
ax2.set_title(r'Fase φ(f/BR) — la amplitud aún crece con BR$^2$ (curvas NO colapsan)',
              color='#aad4f5', fontsize=11)
ax2.set_xlim(-N/2, N/2)

plt.savefig('fase_vs_BR_subplot.png', dpi=150, bbox_inches='tight',
            facecolor=fig.get_facecolor())

# ============================================================
# Figura 2 — phi_max vs BR  (cuadrática explícita)
# ============================================================
BR_sweep  = np.linspace(10e9, 280e9, 400)
fs_sweep  = N * BR_sweep
w_borde   = 2 * np.pi * fs_sweep / 2
phi_max_sweep = np.abs((beta2 / 2) * L_fiber * w_borde**2)

fig2, ax3 = plt.subplots(figsize=(10, 4.5), facecolor='#1a1a2e')
ax3.set_facecolor('#0f0f23')

ax3.plot(BR_sweep / 1e9, phi_max_sweep, color='#7B9EC7', lw=2.5,
         label=r'$|\phi|_{max} \propto BR^2$  (teoría)')

for BR, BR_G, col in zip(BR_values_hz, BR_values_G, colors):
    fs_pt   = N * BR
    w_pt    = 2 * np.pi * fs_pt / 2
    phi_pt  = np.abs((beta2 / 2) * L_fiber * w_pt**2)
    ax3.scatter(BR_G, phi_pt, color=col, zorder=5, s=100,
                label=f'{BR_G} GBaud → {phi_pt:.0f} rad')

ax3.set_xlabel('Baud Rate [GBaud]', color='white', fontsize=12)
ax3.set_ylabel(r'$|\phi|_{max}$ a $f = f_s/2$  [rad]', color='white', fontsize=12)
ax3.set_title(r'Fase máxima en borde de banda — dependencia CUADRÁTICA con BR',
              color='white', fontsize=12, fontweight='bold')
ax3.tick_params(colors='white')
ax3.spines[:].set_color('#444')
for label in ax3.get_xticklabels() + ax3.get_yticklabels():
    label.set_color('white')
ax3.legend(facecolor='#1a1a2e', labelcolor='white', fontsize=9)
ax3.grid(True, color='#333355', linestyle='--', alpha=0.6)

fig2.tight_layout()
plt.savefig('fase_max_vs_BR.png', dpi=150, bbox_inches='tight',
            facecolor=fig2.get_facecolor())

plt.show()

# ============================================================
# Resumen numérico
# ============================================================
print("\n" + "="*65)
print("  Barrido de BR — Fase maxima del canal de fibra  (L = 120 km)")
print("="*65)
print(f"  beta2 = {beta2:.4e} s^2/m")
print(f"  L     = {L_fiber/1e3:.0f} km\n")
print(f"  {'BR [GBaud]':>12}  |  {'fs [GHz]':>10}  |  {'phi_max [rad]':>14}  |  {'Relacion phi/phi_30':>20}")
print("-"*65)
phi_ref = None
for BR, BR_G in zip(BR_values_hz, BR_values_G):
    fs_pt  = N * BR
    w_pt   = 2 * np.pi * fs_pt / 2
    phi_pt = np.abs((beta2 / 2) * L_fiber * w_pt**2)
    if phi_ref is None:
        phi_ref = phi_pt
    ratio  = phi_pt / phi_ref
    print(f"  {BR_G:>12}  |  {N*BR_G:>10}  |  {phi_pt:>14.1f}  |  {ratio:>20.2f}x")

