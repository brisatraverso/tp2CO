import numpy as np
import matplotlib.pyplot as plt


# --- Parámetros fijos ---
N       = 4              # Oversampling [sps]
D       = 20e-6          # Dispersión cromática [s/m^2]
lambda0 = 1550e-9        # Longitud de onda [m]
c       = 3e8            # Velocidad de la luz [m/s]

def ntaps_bcde(BR, L):
    """Fórmula de NTAPS del BCDE (sin factor de margen)."""
    fs    = N * BR
    CDmax = D * L
    return (fs * BR * CDmax * lambda0**2) / c

# ============================================================
# (a) NTAPS vs L   (BR fijo = 120 GBaud)
# ============================================================
BR_fixed   = 120e9
L_values_km = [30, 60, 120, 240]
L_values_m  = [L * 1e3 for L in L_values_km]
colors      = ['#4C72B0', '#DD8452', '#55A868', '#C44E52']

L_sweep   = np.linspace(1e3, 300e3, 500)          # 1 km … 300 km
ntaps_L   = ntaps_bcde(BR_fixed, L_sweep)

fig, axes = plt.subplots(1, 2, figsize=(14, 5),
                         facecolor='#1a1a2e', constrained_layout=True)
fig.suptitle('NTAPS del ecualizador BCDE\n'
             r'$N_{taps} = \dfrac{f_s \cdot BR \cdot D \cdot L \cdot \lambda_0^2}{c}$'
             '          con  $f_s = N \cdot BR$',
             fontsize=13, color='white', fontweight='bold')

ax_L, ax_BR = axes

# --- Curva continua ---
ax_L.plot(L_sweep / 1e3, ntaps_L, color='#7B9EC7', lw=2.5,
          label=f'BR = {BR_fixed/1e9:.0f} GBaud')

# --- 4 puntos discretos ---
for L_m, L_km, col in zip(L_values_m, L_values_km, colors):
    nt = ntaps_bcde(BR_fixed, L_m)
    ax_L.scatter(L_km, nt, color=col, s=100, zorder=5,
                 label=f'{L_km} km  →  {nt:.0f} taps')

ax_L.set_facecolor('#0f0f23')
ax_L.tick_params(colors='white')
ax_L.spines[:].set_color('#444')
for lbl in ax_L.get_xticklabels() + ax_L.get_yticklabels():
    lbl.set_color('white')
ax_L.set_xlabel('Longitud de fibra L [km]', color='white', fontsize=12)
ax_L.set_ylabel('NTAPS', color='white', fontsize=12)
ax_L.set_title(r'(a) NTAPS vs L   (BR fijo = 120 GBaud)$\quad\rightarrow$ lineal en L',
               color='#aad4f5', fontsize=11)
ax_L.legend(facecolor='#1a1a2e', labelcolor='white', fontsize=9)
ax_L.grid(True, color='#333355', linestyle='--', alpha=0.6)

# ============================================================
# (b) NTAPS vs BR   (L fijo = 120 km)
# ============================================================
L_fixed    = 120e3
BR_values_G = [30, 60, 120, 240]
BR_values_hz = [BR * 1e9 for BR in BR_values_G]

BR_sweep   = np.linspace(10e9, 260e9, 500)
ntaps_BR   = ntaps_bcde(BR_sweep, L_fixed)

# --- Curva continua ---
ax_BR.plot(BR_sweep / 1e9, ntaps_BR, color='#C77BB4', lw=2.5,
           label=f'L = {L_fixed/1e3:.0f} km')

# --- 4 puntos discretos ---
for BR, BR_G, col in zip(BR_values_hz, BR_values_G, colors):
    nt = ntaps_bcde(BR, L_fixed)
    ax_BR.scatter(BR_G, nt, color=col, s=100, zorder=5,
                  label=f'{BR_G} GBaud → {nt:.0f} taps')

ax_BR.set_facecolor('#0f0f23')
ax_BR.tick_params(colors='white')
ax_BR.spines[:].set_color('#444')
for lbl in ax_BR.get_xticklabels() + ax_BR.get_yticklabels():
    lbl.set_color('white')
ax_BR.set_xlabel('Baud Rate [GBaud]', color='white', fontsize=12)
ax_BR.set_ylabel('NTAPS', color='white', fontsize=12)
ax_BR.set_title(r'(b) NTAPS vs BR   (L fija = 120 km)$\quad\rightarrow$ cuadrático en BR',
                color='#aad4f5', fontsize=11)
ax_BR.legend(facecolor='#1a1a2e', labelcolor='white', fontsize=9)
ax_BR.grid(True, color='#333355', linestyle='--', alpha=0.6)

plt.savefig('ntaps_vs_L_y_BR.png', dpi=150, bbox_inches='tight',
            facecolor=fig.get_facecolor())

# ============================================================
# Figura 2 — Mapa de calor NTAPS(L, BR)  (visión conjunta)
# ============================================================
L_grid  = np.linspace(10e3, 300e3, 200)     # 10…300 km
BR_grid = np.linspace(10e9, 260e9, 200)     # 10…260 GBaud
LL, BB  = np.meshgrid(L_grid, BR_grid)
ZZ      = ntaps_bcde(BB, LL)

fig2, ax2 = plt.subplots(figsize=(9, 6), facecolor='#1a1a2e')
ax2.set_facecolor('#0f0f23')

im = ax2.contourf(L_grid / 1e3, BR_grid / 1e9, ZZ,
                  levels=40, cmap='plasma')
cb = fig2.colorbar(im, ax=ax2)
cb.set_label('NTAPS', color='white', fontsize=11)
cb.ax.yaxis.set_tick_params(color='white')
plt.setp(cb.ax.yaxis.get_ticklabels(), color='white')

# Curvas de nivel destacadas
cs = ax2.contour(L_grid / 1e3, BR_grid / 1e9, ZZ,
                 levels=[50, 100, 200, 500, 1000, 2000, 5000],
                 colors='white', linewidths=0.8, alpha=0.6)
ax2.clabel(cs, fmt='%d taps', fontsize=8, colors='white')

ax2.set_xlabel('Longitud de fibra L [km]', color='white', fontsize=12)
ax2.set_ylabel('Baud Rate [GBaud]', color='white', fontsize=12)
ax2.set_title('NTAPS del BCDE — mapa conjunto (L, BR)',
              color='white', fontsize=13, fontweight='bold')
ax2.tick_params(colors='white')
ax2.spines[:].set_color('#444')
for lbl in ax2.get_xticklabels() + ax2.get_yticklabels():
    lbl.set_color('white')

fig2.tight_layout()
plt.savefig('ntaps_heatmap.png', dpi=150, bbox_inches='tight',
            facecolor=fig2.get_facecolor())

plt.show()

# ============================================================
# Resumen numérico
# ============================================================
print("\n" + "="*65)
print("  (a) NTAPS vs L   (BR = 120 GBaud fijo)")
print("="*65)
ntaps_ref_L = None
for L_m, L_km in zip(L_values_m, L_values_km):
    nt = ntaps_bcde(BR_fixed, L_m)
    if ntaps_ref_L is None: ntaps_ref_L = nt
    print(f"  L = {L_km:>4} km  |  NTAPS = {nt:>8.1f}  |  x{nt/ntaps_ref_L:.2f}")

print("\n" + "="*65)
print("  (b) NTAPS vs BR   (L = 120 km fija)")
print("="*65)
ntaps_ref_BR = None
for BR, BR_G in zip(BR_values_hz, BR_values_G):
    nt = ntaps_bcde(BR, L_fixed)
    if ntaps_ref_BR is None: ntaps_ref_BR = nt
    print(f"  BR = {BR_G:>4} GBaud  |  NTAPS = {nt:>8.1f}  |  x{nt/ntaps_ref_BR:.2f}")


