import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import lfilter
from scipy.special import erfc


# --- Parámetros del sistema ---
M       = 16            # orden de modulación (16-QAM)
N_sym   = 25000         # símbolos a simular
BR      = 120e9         # Baud Rate [baud]
N_os    = 4             # oversampling [sps]
fs      = N_os * BR     # frecuencia de muestreo [Hz]
rolloff = 0.1
h_taps  = 203
k_bits  = int(np.log2(M))   # bits por símbolo

# --- Parámetros de fibra ---
D       = 20e-6         # dispersión [s/m^2]
lambda0 = 1550e-9       # longitud de onda [m]
c       = 3e8           # velocidad de la luz [m/s]
beta2   = -(D * lambda0**2) / (2 * np.pi * c)

# --- Barrido de L y Eb/N0 ---
L_km_list   = [0, 30, 60, 120, 240]     # km
EbNo_dB_vec = np.arange(4, 20, 2)       # dB

# ============================================================
# Funciones auxiliares
# ============================================================

def qammod(x, M):
    m = int(np.sqrt(M))
    return (2*(x % m) - m + 1) + 1j*(2*(x // m) - m + 1)

def round_odd(n):
    n = int(np.round(n))
    return n + 1 if n % 2 == 0 else n

def root_raised_cosine(fc, fs, rolloff, n_taps):
    Ts  = 1 / fs
    T   = 1 / fc
    ro  = rolloff + 1e-4
    n_taps = round_odd(n_taps)
    n   = np.arange(-(n_taps-1)//2, (n_taps-1)//2+1)
    tn  = n * Ts * 2 / T
    num = np.sin(np.pi*(1-ro)*tn) + 4*ro*tn*np.cos(np.pi*(1+ro)*tn)
    den = np.pi * tn * (1 - (4*ro*tn)**2)
    h   = num / den
    h[(n_taps-1)//2] = 1 + ro*(4/np.pi - 1)
    return h / np.sum(h)

def apply_cd(signal, beta2, L, fs):
    """
    Aplica la dispersión cromática (o su inversa con L<0)
    en dominio de la frecuencia: H(w) = exp(j*beta2/2*L*w^2)
    Usa zero-padding para minimizar artefactos de convolución circular.
    """
    N   = len(signal)
    pad = 8192                          # padding mayor que el spread máximo de CD
    Np  = N + pad
    w   = 2 * np.pi * np.fft.fftfreq(Np, 1/fs)
    H   = np.exp(1j * beta2/2 * L * w**2)
    out = np.fft.ifft(np.fft.fft(signal, Np) * H)
    return out[:N]                      # truncar al largo original

def slicer(rx, M):
    const = qammod(np.arange(M), M)
    return const[np.argmin(np.abs(rx[:, None] - const), axis=1)]

def estimate_delay(tx, rx, max_lag=400):
    """Delay en muestras de rx relativo a tx (FFT-based, O(N log N))."""
    N  = min(len(tx), len(rx), 8000)
    Nf = 2**int(np.ceil(np.log2(2 * N)))
    corr = np.fft.ifft(np.fft.fft(rx[:N], Nf) * np.conj(np.fft.fft(tx[:N], Nf)))
    corr = np.abs(np.fft.fftshift(corr))
    lags = np.arange(-Nf//2, Nf//2)
    mask = np.abs(lags) <= max_lag
    return lags[mask][np.argmax(corr[mask])]

def ber_theoretical(EbNo_dB, M):
    k    = np.log2(M)
    EbNo = 10**(EbNo_dB/10)
    return (4/k)*(1-1/np.sqrt(M))*0.5*erfc(np.sqrt(3*k*EbNo/(M-1))/np.sqrt(2))

# ============================================================
# TX — generar señal (fija para todos los casos)
# ============================================================
np.random.seed(42)
ak   = qammod(np.random.randint(0, M, N_sym), M)

xup          = np.zeros(N_sym * N_os, dtype=complex)
xup[::N_os]  = ak
xup         *= N_os                         # normalización de upsampling

h_rrc = root_raised_cosine(BR/2, fs, rolloff, h_taps)
yup   = lfilter(h_rrc, 1, xup)

h_mf  = np.conj(h_rrc[::-1])               # matched filter (RRC inverso)

# ============================================================
# Estimar delay del sistema (una sola vez, sin ruido, L=0)
# ============================================================
ymf_ref   = lfilter(h_mf, 1, yup)
rx_ref    = ymf_ref[2::N_os]               # PHASE = 2 (igual que bcde.py)
SYS_DELAY = estimate_delay(ak, rx_ref)
print(f"\n  Delay estimado del sistema: {SYS_DELAY} símbolos")

# ============================================================
# Barrido BER vs Eb/N0
# ============================================================
BER_sim = np.full((len(L_km_list), len(EbNo_dB_vec)), np.nan)

print(f"\n  M={M}-QAM | BR={BR/1e9:.0f} GBaud | N_sym={N_sym} | beta2={beta2:.3e} s²/m")
print("  " + "="*72)

for i_L, L_km in enumerate(L_km_list):
    L_m = L_km * 1e3

    # Aplicar canal de fibra (CD) en frecuencia
    rx_cd = apply_cd(yup, beta2, L_m, fs) if L_m > 0 else yup.copy()

    for i_e, EbNo_dB in enumerate(EbNo_dB_vec):

        # --- Ruido AWGN ---
        EbNo   = 10**(EbNo_dB / 10)
        SNR_ch = EbNo * k_bits / N_os
        Pn     = np.var(yup) / SNR_ch
        noise  = np.sqrt(Pn / 2) * (np.random.randn(len(rx_cd)) +
                                     1j * np.random.randn(len(rx_cd)))
        rx_noisy = rx_cd + noise

        # --- BCDE: filtro inverso de la CD ---
        rx_eq = apply_cd(rx_noisy, beta2, -L_m, fs) if L_m > 0 else rx_noisy

        # --- Filtro adaptado (MF) ---
        ymf     = lfilter(h_mf, 1, rx_eq)

        # --- Downsample (PHASE=2) ---
        rx_down = ymf[2::N_os]

        # --- Compensar delay del sistema ---
        d = SYS_DELAY
        if d > 0:
            rx_a = rx_down[d:]
            tx_a = ak[:len(rx_a)]
        elif d < 0:
            tx_a = ak[-d:]
            rx_a = rx_down[:len(tx_a)]
        else:
            rx_a = rx_down
            tx_a = ak[:len(rx_a)]

        # --- Usar solo la porción en estado estacionario (60% final) ---
        start    = int(0.40 * len(rx_a))
        end      = int(0.95 * len(rx_a))     # descartar también último 5% (borde)
        ak_hat   = slicer(rx_a[start:end], M)
        tx_cut   = tx_a[start:end]

        # --- BER (aprox. Gray-coded) ---
        n_err              = np.sum(ak_hat != tx_cut)
        ser                = n_err / len(tx_cut)
        BER_sim[i_L, i_e] = ser / k_bits

    row_str = "  ".join([f"{BER_sim[i_L,j]:.2e}" for j in range(len(EbNo_dB_vec))])
    print(f"  L={L_km:>4} km | {row_str}")

# ============================================================
# Curva teórica
# ============================================================
EbNo_theo = np.linspace(EbNo_dB_vec[0] - 1, EbNo_dB_vec[-1] + 1, 400)
BER_theo  = ber_theoretical(EbNo_theo, M)

# ============================================================
# Figura — BER vs Eb/N0
# ============================================================
colors_L = ['#CCCCCC', '#4C72B0', '#DD8452', '#55A868', '#C44E52']
markers  = ['s',        'o',       '^',       'D',       'v'      ]

fig, ax = plt.subplots(figsize=(10, 6.5), facecolor='#1a1a2e')
ax.set_facecolor('#0f0f23')

# Curva teórica AWGN
ax.semilogy(EbNo_theo, BER_theo, 'w--', lw=2.5,
            label=f'Teórica {M}-QAM (AWGN puro)')

# Curvas simuladas para cada L
for i_L, L_km in enumerate(L_km_list):
    ber_row = BER_sim[i_L]
    valid   = (ber_row > 0) & ~np.isnan(ber_row)
    label   = ('Sin fibra  (L = 0 km)'
                if L_km == 0
                else f'L = {L_km} km  + BCDE ON')
    ax.semilogy(EbNo_dB_vec[valid], ber_row[valid],
                color=colors_L[i_L], marker=markers[i_L],
                lw=1.8, ms=7, label=label)

ax.set_xlabel(r'$E_b / N_0$ [dB]', color='white', fontsize=13)
ax.set_ylabel('BER', color='white', fontsize=13)
ax.set_title(f'BER vs $E_b/N_0$ — {M}-QAM, BR = {BR/1e9:.0f} GBaud\n'
             'Reversibilidad de la Dispersión Cromática (BCDE activo)',
             color='white', fontsize=13, fontweight='bold')
ax.set_ylim([5e-5, 1])
ax.set_xlim([EbNo_dB_vec[0] - 0.5, EbNo_dB_vec[-1] + 0.5])

ax.tick_params(colors='white')
ax.spines[:].set_color('#444')
for lbl in ax.get_xticklabels() + ax.get_yticklabels():
    lbl.set_color('white')

ax.legend(facecolor='#1a1a2e', labelcolor='white', fontsize=10, loc='upper right')
ax.grid(True, which='both', color='#333355', linestyle='--', alpha=0.6)

# Anotación explicativa
ax.text(0.03, 0.08,
        'Todas las curvas con BCDE\ncoinciden con la referencia sin fibra\n'
        r'$\Rightarrow$ CD es completamente reversible',
        transform=ax.transAxes, color='#aad4f5', fontsize=9.5,
        bbox=dict(boxstyle='round,pad=0.4', facecolor='#111133',
                  edgecolor='#4C72B0', alpha=0.85))

fig.tight_layout()
plt.savefig('ber_vs_ebn0_bcde.png', dpi=150, bbox_inches='tight',
            facecolor=fig.get_facecolor())
plt.show()

