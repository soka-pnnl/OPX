"""
Resonator Spectroscopy Analysis Script
=======================================
Loads IF_frequencies, I_data, and Q_data from an NPZ file and performs:
  1. Resonance dip fit  -> extracts Qi, Qe, Ql
  2. IQ resonance loop fit (circle fit)
  3. Phase response plot

HOW TO USE
----------
1. Set NPZ_FILE to the full path of your .npz data file.
2. If your data uses IF frequencies and you know the LO, set F_LO (in Hz).
   Otherwise leave F_LO = None and the IF values are used as-is on the x-axis.
3. Run:  python resonator_analysis.py
"""

# ===========================================================================
# USER SETTINGS  –  edit these before running
# ===========================================================================

# Full path to your .npz data file (Windows: use a raw string r"..." or
# forward slashes to avoid backslash issues)
#NPZ_FILE = r"C:\path\to\your\data.npz"
NPZ_FILE = "/home/soka/SokaOPXVSCode/Data/2026-06-12/#570_resonator_spectroscopy_152730/arrays.npz"
# LO frequency in Hz.  Set to None to use IF_frequencies directly.
# Example:  F_LO = 5.0e9
F_LO = None

# Set to True to also save the figures as PNG files next to the NPZ file.
SAVE_FIGURES = False

# ===========================================================================

import sys
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit


# ---------------------------------------------------------------------------
# Helper: build complex S21 from I/Q
# ---------------------------------------------------------------------------

def make_s21(I, Q):
    return I + 1j * Q


# ---------------------------------------------------------------------------
# 1.  Resonance dip model  (|S21| vs frequency)
#
#  For a notch-type resonator:
#
#       |S21(f)| = A_eff * sqrt[ (df^2 + (f0/2Qi)^2) / (df^2 + (f0/2Ql)^2) ]
#
#  where df = f - f0  and  1/Ql = 1/Qi + 1/Qe.
#  A linear baseline tilt (slope) absorbs slow cable/amplifier roll-off.
# ---------------------------------------------------------------------------

def s21_magnitude_notch(f, f0, Ql, Qi, A, slope):
    """Notch-resonator |S21| model with a linear amplitude baseline."""
    df          = f - f0
    numerator   = df**2 + (f0 / (2.0 * Qi))**2
    denominator = df**2 + (f0 / (2.0 * Ql))**2
    A_eff       = A + slope * df
    return A_eff * np.sqrt(numerator / denominator)


def fit_resonance_dip(freqs, mag):
    """
    Fit the resonance dip in |S21|.

    Returns
    -------
    popt  : (f0, Ql, Qi, A, slope)
    pcov  : covariance matrix
    fit_y : fitted |S21| evaluated on freqs
    """
    idx_min  = np.argmin(mag)
    f0_guess = freqs[idx_min]
    A_guess  = np.max(mag)

    # Estimate Ql from 3-dB bandwidth
    half_power = A_guess / np.sqrt(2.0)
    above      = np.where(mag > half_power)[0]
    if len(above) >= 2:
        bw_guess = abs(freqs[above[-1]] - freqs[above[0]])
    else:
        bw_guess = (freqs[-1] - freqs[0]) / 10.0
    Ql_guess = f0_guess / bw_guess if bw_guess > 0 else 1e4
    Qi_guess = Ql_guess * 2.0

    p0     = [f0_guess, Ql_guess, Qi_guess, A_guess, 0.0]
    bounds = (
        [freqs[0],  10,   10,   0,      -np.inf],
        [freqs[-1], 1e8,  1e8,  np.inf,  np.inf],
    )

    try:
        popt, pcov = curve_fit(
            s21_magnitude_notch, freqs, mag,
            p0=p0, bounds=bounds, maxfev=20000
        )
    except RuntimeError as e:
        print(f"[WARNING] Dip fit did not converge: {e}")
        popt = p0
        pcov = np.full((5, 5), np.nan)

    fit_y = s21_magnitude_notch(freqs, *popt)
    return popt, pcov, fit_y


# ---------------------------------------------------------------------------
# 2.  IQ circle fit  (algebraic least-squares)
#
#  The resonance loop in the IQ plane traces a circle.  The algebraic method
#  solves a linear system and is fast and robust.
# ---------------------------------------------------------------------------

def algebraic_circle_fit(x, y):
    """
    Fit a circle to (x, y) data.

    Returns
    -------
    xc, yc : centre coordinates
    r      : radius
    """
    A_mat            = np.column_stack([x, y, np.ones(len(x))])
    b_vec            = x**2 + y**2
    result, _, _, _  = np.linalg.lstsq(A_mat, b_vec, rcond=None)
    xc = result[0] / 2.0
    yc = result[1] / 2.0
    r  = np.sqrt(result[2] + xc**2 + yc**2)
    return xc, yc, r


def fit_iq_circle(I, Q):
    """
    Fit a circle to the IQ resonance loop and return plotting arrays.
    """
    xc, yc, r = algebraic_circle_fit(I, Q)
    theta  = np.linspace(0, 2 * np.pi, 500)
    x_fit  = xc + r * np.cos(theta)
    y_fit  = yc + r * np.sin(theta)
    return xc, yc, r, x_fit, y_fit


# ---------------------------------------------------------------------------
# 3.  Phase response
#
#  Remove the linear cable-delay slope from the unwrapped phase using the
#  outer edges of the frequency band (away from the resonance).
# ---------------------------------------------------------------------------

def remove_cable_delay(freqs, phase_unwrapped, frac=0.1):
    """
    Estimate and subtract the linear cable-delay phase.

    Returns
    -------
    phase_corrected : phase with linear slope removed
    tau             : estimated cable delay in seconds
    """
    n      = len(freqs)
    n_edge = max(int(frac * n), 3)
    idx    = np.concatenate([np.arange(n_edge), np.arange(n - n_edge, n)])
    coeffs = np.polyfit(freqs[idx], phase_unwrapped[idx], 1)
    tau    = coeffs[0] / (2.0 * np.pi)
    phase_corrected = phase_unwrapped - np.polyval(coeffs, freqs)
    return phase_corrected, tau


# ---------------------------------------------------------------------------
# Main analysis routine
# ---------------------------------------------------------------------------

def analyse(freqs, I, Q, label=""):
    """
    Run the full analysis pipeline and produce three figures.

    Parameters
    ----------
    freqs : 1-D array of frequencies (Hz)
    I, Q  : 1-D arrays of in-phase / quadrature data
    label : optional string appended to figure titles
    """
    S21             = make_s21(I, Q)
    mag             = np.abs(S21)
    phase_unwrapped = np.unwrap(np.angle(S21))

    # -----------------------------------------------------------------------
    # Figure 1 – Resonance dip + fit
    # -----------------------------------------------------------------------
    popt, pcov, fit_mag = fit_resonance_dip(freqs, mag)
    f0, Ql, Qi, A, slope = popt
    perr = np.sqrt(np.diag(pcov)) if not np.any(np.isnan(pcov)) else [np.nan] * 5

    inv_diff = 1.0 / Ql - 1.0 / Qi
    Qe = 1.0 / inv_diff if inv_diff != 0 else np.inf

    print("\n" + "=" * 55)
    print(f"  Resonance Fit Results  {label}")
    print("=" * 55)
    print(f"  f0  = {f0/1e9:.6f} GHz  ±  {perr[0]/1e6:.3f} MHz")
    print(f"  Ql  = {Ql:.1f}  ±  {perr[1]:.1f}   (loaded)")
    print(f"  Qi  = {Qi:.1f}  ±  {perr[2]:.1f}   (internal)")
    print(f"  Qe  = {Qe:.1f}                (external, derived)")
    print("=" * 55 + "\n")

    fig1, ax1 = plt.subplots(figsize=(8, 4))
    ax1.plot(freqs / 1e9, mag, 'o', ms=3, color='steelblue',
             label='Data', alpha=0.7)
    ax1.plot(freqs / 1e9, fit_mag, '-', lw=2, color='crimson',
             label=(f'Fit\n$f_0$={f0/1e9:.4f} GHz\n'
                    f'$Q_l$={Ql:.0f}  $Q_i$={Qi:.0f}  $Q_e$={Qe:.0f}'))
    ax1.set_xlabel('Frequency (GHz)')
    ax1.set_ylabel('|S\u2082\u2081| (linear)')
    ax1.set_title(f'Resonance Dip  {label}')
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.3)
    fig1.tight_layout()

    # -----------------------------------------------------------------------
    # Figure 2 – IQ resonance loop + circle fit
    # -----------------------------------------------------------------------
    xc, yc, r, x_fit, y_fit = fit_iq_circle(I, Q)

    fig2, ax2 = plt.subplots(figsize=(5, 5))
    sc = ax2.scatter(I, Q, c=freqs / 1e9, cmap='viridis', s=15, zorder=3,
                     label='Data')
    ax2.plot(x_fit, y_fit, 'r-', lw=2,
             label=f'Circle fit\n(xc={xc:.4f}, yc={yc:.4f}, r={r:.4f})')
    ax2.plot(xc, yc, 'r+', ms=12, mew=2)
    cbar = fig2.colorbar(sc, ax=ax2)
    cbar.set_label('Frequency (GHz)')
    ax2.set_xlabel('I')
    ax2.set_ylabel('Q')
    ax2.set_title(f'IQ Resonance Loop  {label}')
    ax2.legend(fontsize=8)
    ax2.set_aspect('equal')
    ax2.grid(True, alpha=0.3)
    fig2.tight_layout()

    # -----------------------------------------------------------------------
    # Figure 3 – Phase response
    # -----------------------------------------------------------------------
    phase_corr, tau = remove_cable_delay(freqs, phase_unwrapped)

    fig3, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    axes[0].plot(freqs / 1e9, np.degrees(phase_unwrapped), 'o', ms=3,
                 color='steelblue', alpha=0.7, label='Unwrapped phase')
    axes[0].set_ylabel('Phase (\u00b0)')
    axes[0].set_title(f'Phase Response  {label}')
    axes[0].legend(fontsize=9)
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(freqs / 1e9, np.degrees(phase_corr), 'o', ms=3,
                 color='darkorange', alpha=0.7,
                 label=f'Cable-delay corrected\n(\u03c4 \u2248 {tau*1e9:.2f} ns)')
    axes[1].set_xlabel('Frequency (GHz)')
    axes[1].set_ylabel('Phase (\u00b0)')
    axes[1].legend(fontsize=9)
    axes[1].grid(True, alpha=0.3)
    fig3.tight_layout()

    return dict(f0=f0, Ql=Ql, Qi=Qi, Qe=Qe,
                circle_center=(xc, yc), circle_radius=r,
                cable_delay_ns=tau * 1e9)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def _get_key(d, *keys):
    """Return the first matching key from a dict-like object."""
    for k in keys:
        if k in d:
            return d[k]
    raise KeyError(f"None of {keys} found. Available keys: {list(d.keys())}")


def main():
    # --- load data ---
    try:
        data = np.load(NPZ_FILE, allow_pickle=True)
    except FileNotFoundError:
        sys.exit(f"[ERROR] File not found: {NPZ_FILE}\n"
                 "Please update the NPZ_FILE variable at the top of this script.")

    try:
        IF_freqs = _get_key(data, "IF_frequencies", "IF_freqs", "if_frequencies", "freqs")
        I_data   = _get_key(data, "I_data", "I", "i_data")
        Q_data   = _get_key(data, "Q_data", "Q", "q_data")
    except KeyError as e:
        sys.exit(f"[ERROR] {e}")

    IF_freqs = np.asarray(IF_freqs, dtype=float).ravel()
    I_data   = np.asarray(I_data,   dtype=float).ravel()
    Q_data   = np.asarray(Q_data,   dtype=float).ravel()

    if F_LO is not None:
        freqs = F_LO + IF_freqs
        label = f"(LO = {F_LO/1e9:.4f} GHz)"
    else:
        freqs = IF_freqs
        label = "(IF frequencies)"

    # Sort by frequency (just in case data is unordered)
    sort_idx = np.argsort(freqs)
    freqs  = freqs[sort_idx]
    I_data = I_data[sort_idx]
    Q_data = Q_data[sort_idx]

    results = analyse(freqs, I_data, Q_data, label=label)

    if SAVE_FIGURES:
        base = NPZ_FILE.replace(".npz", "")
        figs = plt.get_fignums()
        names = ["_dip_fit.png", "_iq_loop.png", "_phase.png"]
        for num, name in zip(figs, names):
            plt.figure(num).savefig(base + name, dpi=150, bbox_inches="tight")
        print("Figures saved.")

    plt.show()
    return results


if __name__ == "__main__":
    main()
