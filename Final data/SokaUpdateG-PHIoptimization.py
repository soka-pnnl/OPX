"""
OPX_g_phi_optimization_windfreak.py

End-to-end g/phi optimization for OPX IQ correction:
- 3-stage grid search (re-centers each stage on previous stage minimum)
- Uses N9010B spectrum analyzer with npoints=3 to read LSB/LO/USB (dBm)
- Uses full Stage-3 area softmin-weighted average to estimate (g*, phi*)
- Saves compressed .npz with metadata + final stage grids + optimal point
- Can reload .npz and re-plot without taking additional data

LO source: Windfreak SynthHD (replaces HSX9003A)
"""

import time
import pathlib
import numpy as np
import matplotlib.pyplot as plt

from qm import QuantumMachinesManager
import qm.qua as q

from windfreak import SynthHD

from scpi_devices import N9010B
#from configuration import *  # provides: soka, IQ_imbalance, etc.
from CONFIG_resonatorSpec import *

# --------------------------
# Utilities
# --------------------------
def dBm2v(x_dBm: float) -> float:
    return np.sqrt(10 ** (x_dBm / 10) * 50 * 1e-3)


def fmt_for_fname(x: float, ndp: int = 3) -> str:
    """Format number like 0.123 -> 0p123, -0.045 -> -0p045"""
    s = f"{x:.{ndp}f}"
    return s.replace(".", "p")


def ensure_savepath(savepath) -> pathlib.Path:
    p = pathlib.Path(savepath).expanduser().resolve()
    p.mkdir(parents=True, exist_ok=True)
    if not p.is_dir():
        raise NotADirectoryError(f"savepath is not a directory: {p}")
    return p


def guardrails(g: float, phi: float):
    if abs(g) >= 0.5:
        raise ValueError(f"|g| must be < 0.5, got {g}")
    if abs(phi) >= (np.pi / 8):
        raise ValueError(f"|phi| must be < pi/8, got {phi} rad")


def round_to(x: float, quantum: float) -> float:
    return float(np.round(x / quantum) * quantum)


def make_grid(
    scale: float,
    g_step: float,
    gc: float,
    pc: float,
    *,
    g_half_range: float = 0.5,
    phi_half_range: float = (np.pi / 8) / 2,  # = pi/16
    phi_round_quantum_rad: float = 1e-3,      # thousandths place in radians
):
    """
    g: exclude-edges style, centered via subtracting gc
    phi: exclude-endpoints interior points, centered via subtracting pc,
         with len(phi)==len(g), and phi limits rounded to nearest 0.001 rad.
    """
    g_axis = scale * np.arange(-g_half_range + g_step, g_half_range, g_step) - gc
    Ng = int(len(g_axis))
    if Ng < 2:
        raise ValueError(f"Too few g points: len(g)={Ng}. Decrease g_step or increase scale.")

    phi_half_scaled = scale * phi_half_range
    phi_hi = round_to(+phi_half_scaled, phi_round_quantum_rad)
    phi_lo = round_to(-phi_half_scaled, phi_round_quantum_rad)
    if phi_hi <= phi_lo:
        raise ValueError(
            f"Phi range collapsed after rounding: phi_lo={phi_lo}, phi_hi={phi_hi}. "
            f"Try larger scale or smaller rounding quantum."
        )

    k = np.arange(1, Ng + 1)  # interior points only
    phi_step = (phi_hi - phi_lo) / (Ng + 1)
    phi_axis = (phi_lo + k * phi_step) - pc

    return g_axis, phi_axis, float(phi_step), (float(phi_lo), float(phi_hi))


# --------------------------
# Windfreak LO helpers
# --------------------------
def windfreak_set_lo(synth: SynthHD, channel: int, frequency: float, power: float):
    """
    Configure a Windfreak SynthHD channel with the given frequency (Hz) and
    power (dBm), then enable the channel output.

    Parameters
    ----------
    synth     : SynthHD instance (already opened / init'd)
    channel   : 0 or 1
    frequency : LO frequency in Hz
    power     : output power in dBm
    """
    synth[channel].frequency = float(frequency)
    synth[channel].power = float(power)
    synth[channel].enable = True


def windfreak_disable_lo(synth: SynthHD, channel: int):
    """Disable a Windfreak SynthHD channel output."""
    try:
        synth[channel].enable = False
    except Exception:
        pass


# --------------------------
# Instruments / acquisition helpers
# --------------------------
def signal_analyzer_3pt(LO: float, IF: float, width: float = 1.0, npoints: int = 3):
    """
    With npoints=3 and start/stop = LO-IF, LO+IF (width=1), expected bins:
    [LO-IF, LO, LO+IF]. Returns (freq[3], trace_dBm[3]).
    """
    if npoints != 3:
        raise ValueError("This helper is intended for npoints=3 only.")
    with N9010B(("10.10.10.80", 5025), timeout=10) as sigan:
        sigan.set_start_freq(LO - width * IF)
        sigan.set_stop_freq(LO + width * IF)
        sigan.set_sweep_points(npoints)
        freq = np.asarray(sigan.get_freq_axis(), dtype=float)
        sigan.trigger()
        trace = np.asarray(sigan.get_trace_data(1), dtype=float)  # dBm
    return freq, trace


def assert_three_bins(freq: np.ndarray, LO: float, IF: float):
    """Strict: each target must be within df/10 of an acquired bin."""
    if freq.shape[0] != 3:
        raise RuntimeError(f"Expected 3 frequency points, got {freq.shape[0]}")
    df = abs(freq[1] - freq[0])
    tol = df / 10
    targets = np.array([LO - IF, LO, LO + IF], dtype=float)
    for t in targets:
        if np.min(np.abs(freq - t)) > tol:
            raise RuntimeError(
                f"Strict bin check failed: target {t:.3f} Hz not within df/10={tol:.3f} Hz. "
                f"freq={freq}"
            )


def extract_lsb_lo_usb(freq: np.ndarray, trace_dBm: np.ndarray, LO: float, IF: float):
    targets = np.array([LO - IF, LO, LO + IF], dtype=float)
    idx = [int(np.argmin(np.abs(freq - t))) for t in targets]
    return float(trace_dBm[idx[0]]), float(trace_dBm[idx[1]]), float(trace_dBm[idx[2]])


# --------------------------
# Optimization / math
# --------------------------
def softmin_weighted_center(G, P, Z_dBm, T_dB=1.0, clip_dB=40.0):
    """
    Softmin (Boltzmann) weighted center of (G,P) using Z_dBm as "energy".
    Lower Z_dBm => higher weight.

    Returns (g_star, phi_star, W_same_shape_as_Z_with_nans_preserved)
    """
    Z = np.asarray(Z_dBm, float)
    G = np.asarray(G, float)
    P = np.asarray(P, float)

    m = np.isfinite(Z)
    if not np.any(m):
        raise RuntimeError("No finite points available for softmin weighted center.")

    z = Z[m]
    g = G[m]
    p = P[m]

    z0 = float(np.min(z))
    dz = np.clip(z - z0, 0.0, float(clip_dB))
    w = np.exp(-dz / float(T_dB))

    g_star = float(np.sum(w * g) / np.sum(w))
    p_star = float(np.sum(w * p) / np.sum(w))

    W = np.full_like(Z, np.nan, dtype=float)
    W[m] = w
    return g_star, p_star, W


# --------------------------
# Plotting
# --------------------------
def plot_lsb_heatmap(g_axis, phi_axis, lsb_grid_dBm, title="LSB (dBm)", vmin=None, vmax=None):
    fig, ax = plt.subplots(figsize=(7, 5))
    im = ax.imshow(
        lsb_grid_dBm.T,
        origin="lower",
        aspect="auto",
        cmap="cividis",
        extent=[g_axis[0], g_axis[-1], phi_axis[0], phi_axis[-1]],
        interpolation="nearest",
        vmin=vmin,
        vmax=vmax,
    )
    ax.set_xlabel("g")
    ax.set_ylabel("phi (rad)")
    ax.set_title(title)
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("LSB (dBm)")
    fig.tight_layout()
    return fig, ax


def plot_saved_final_scan(npz_file: str, *, recompute_optimal: bool = False):
    """
    Load a saved .npz (produced by optimize_g_phi) and plot the final-stage heatmap,
    overlaying the optimal point. No instruments required.
    """
    d = np.load(npz_file, allow_pickle=True)

    # Required fields
    g_axis = d["g_axis"]
    phi_axis = d["phi_axis"]
    lsb = d["lsb_grid_dBm"]

    # Optional metadata
    meta = d["meta"].item() if "meta" in d else {}
    LO = meta.get("LO", None)
    IF = meta.get("IF", None)

    # Optimal point: saved or recomputed
    have_saved_star = ("g_star" in d) and ("phi_star" in d)
    if (not recompute_optimal) and have_saved_star:
        g_star = float(d["g_star"])
        phi_star = float(d["phi_star"])
        star_label = "optimal (saved)"
    else:
        soft = d["softmin_params"].item() if "softmin_params" in d else {}
        T_dB = float(soft.get("T_dB", 1.0))
        clip_dB = float(soft.get("clip_dB", 40.0))

        G, P = np.meshgrid(g_axis, phi_axis, indexing="ij")
        g_star, phi_star, _ = softmin_weighted_center(G, P, lsb, T_dB=T_dB, clip_dB=clip_dB)
        star_label = f"optimal (recomputed, T={T_dB} dB)"

    title = "Final stage: LSB (dBm)"
    if LO is not None and IF is not None:
        title += f"\nLO={LO:.6g} Hz, IF={IF:.6g} Hz"

    fig, ax = plot_lsb_heatmap(g_axis, phi_axis, lsb, title=title)
    ax.scatter(
        [g_star], [phi_star],
        s=90, marker="x", linewidths=2.5,
        c="white", edgecolors="black",
        label=star_label,
    )
    ax.legend(loc="best")
    plt.show()

    return dict(g_star=g_star, phi_star=phi_star, meta=meta)


# --------------------------
# Scanning (OPX + instruments)
# --------------------------
def scan_stage(
    LO: float,
    IF: float,
    opx_power_dBm: float,
    g_axis: np.ndarray,
    phi_axis: np.ndarray,
    host="192.168.88.10",
    port="80",
    max_retries=2,
):
    opx_power_V = dBm2v(opx_power_dBm)
    soka["waveforms"]["readout_wf"]["sample"] = opx_power_V

    Ng, Np = len(g_axis), len(phi_axis)
    lsb = np.full((Ng, Np), np.nan, float)
    lo = np.full((Ng, Np), np.nan, float)
    usb = np.full((Ng, Np), np.nan, float)

    consecutive_failures = 0

    for ig, gval in enumerate(g_axis):
        for ip, pval in enumerate(phi_axis):
            guardrails(float(gval), float(pval))

            soka["mixers"]["mixer_resonator"][0]["correction"] = IQ_imbalance(
                gval, pval
            )

            ok = False
            last_exc = None

            for attempt in range(max_retries + 1):
                qmm = None
                job = None
                try:
                    qmm = QuantumMachinesManager(host=host, port=port)
                    qm = qmm.open_qm(soka)

                    with q.program() as opx_on:
                        q.update_frequency("resonator", IF, keep_phase=False)
                        with q.infinite_loop_():
                            q.play("readout", "resonator")

                    job = qm.execute(opx_on)

                    freq, tr = signal_analyzer_3pt(LO=LO, IF=IF, width=1.0, npoints=3)
                    assert_three_bins(freq, LO, IF)
                    lsb_dBm, lo_dBm, usb_dBm = extract_lsb_lo_usb(freq, tr, LO, IF)

                    lsb[ig, ip] = lsb_dBm
                    lo[ig, ip] = lo_dBm
                    usb[ig, ip] = usb_dBm

                    ok = True
                    consecutive_failures = 0
                    break

                except Exception as exc:
                    last_exc = exc
                    if attempt < max_retries:
                        time.sleep(0.2)
                        continue

                finally:
                    try:
                        if job is not None and hasattr(job, "halt"):
                            job.halt()
                    except Exception:
                        pass
                    try:
                        if qmm is not None:
                            qmm.close_all_quantum_machines()
                    except Exception:
                        pass

            if not ok:
                consecutive_failures += 1
                if consecutive_failures >= 2:
                    raise RuntimeError(
                        "Aborting: two consecutive acquisition failures in scan order. "
                        f"Last failed at g={float(gval)}, phi={float(pval)}. "
                        f"Last error: {repr(last_exc)}"
                    ) from last_exc

    return lsb, lo, usb, float(opx_power_V)


def optimize_g_phi(
    LO: float,
    IF: float,
    windfreak_port: str = "/dev/ttyACM2",   # serial port for Windfreak SynthHD
    channel: int = 1,                        # SynthHD channel (0 or 1)
    windfreak_power_dBm: float = 5.0,        # output power in dBm
    opx_power_dBm: float = -10,
    savepath=pathlib.Path("."),
    host="192.168.88.10",
    port="80",
    stages=((1e0, 0.1), (1e-1, 0.1), (5e-2, 0.05)),  # (scale, g_step)
    softmin_T_dB=1.0,
    softmin_clip_dB=40.0,
    show_all_stage_plots: bool = False,   # default: only final plot with optimal point
    shared_color_scale_if_all: bool = True,
):
    """
    Run the g/phi IQ-imbalance optimization using a Windfreak SynthHD as the LO source.

    Parameters
    ----------
    LO                  : LO frequency in Hz (e.g. 5.4e9)
    IF                  : IF frequency in Hz (e.g. 1e8)
    windfreak_port      : Serial port the Windfreak SynthHD is connected to
                          (e.g. "/dev/ttyACM2" on Linux, "COM3" on Windows)
    channel             : Windfreak SynthHD channel to use (0 or 1)
    windfreak_power_dBm : Output power for the Windfreak channel in dBm
    opx_power_dBm       : OPX output power in dBm
    savepath            : Directory to save results
    host                : OPX host IP
    port                : OPX port
    stages              : Sequence of (scale, g_step) tuples defining the 3-stage grid search
    softmin_T_dB        : Temperature parameter for softmin weighting (dB)
    softmin_clip_dB     : Clip value for softmin weighting (dB)
    show_all_stage_plots: If True, plot all stages; otherwise only the final stage
    shared_color_scale_if_all: If True and show_all_stage_plots, use a shared color scale
    """
    savepath = ensure_savepath(savepath)

    # Open Windfreak SynthHD, configure the LO channel, then run the scan
    synth = SynthHD(windfreak_port)
    synth.init()

    windfreak_set_lo(synth, channel, LO, windfreak_power_dBm)
    time.sleep(0.5)  # allow LO to settle

    t0 = time.time()
    try:
        gc, pc = 0.0, 0.0
        results = []
        opx_power_V_last = None

        for i_stage, (scale, g_step) in enumerate(stages, start=1):
            g_axis, phi_axis, phi_step, (phi_lo, phi_hi) = make_grid(
                scale=scale, g_step=g_step, gc=gc, pc=pc
            )

            lsb, lo, usb, opx_power_V = scan_stage(
                LO=LO,
                IF=IF,
                opx_power_dBm=opx_power_dBm,
                g_axis=g_axis,
                phi_axis=phi_axis,
                host=host,
                port=port,
            )
            opx_power_V_last = opx_power_V

            ig_min, ip_min = np.unravel_index(np.nanargmin(lsb), lsb.shape)
            g_min_meas = float(g_axis[ig_min])
            phi_min_meas = float(phi_axis[ip_min])

            results.append(
                dict(
                    stage=int(i_stage),
                    scale=float(scale),
                    g_step=float(g_step),
                    phi_step=float(phi_step),
                    phi_lo=float(phi_lo),
                    phi_hi=float(phi_hi),
                    g_axis=g_axis,
                    phi_axis=phi_axis,
                    lsb=lsb,
                    lo=lo,
                    usb=usb,
                    g_min_meas=g_min_meas,
                    phi_min_meas=phi_min_meas,
                    lsb_min_meas=float(lsb[ig_min, ip_min]),
                    center_used_gc=float(gc),
                    center_used_pc=float(pc),
                )
            )

            # center next stage on measured minimum (sign convention for make_grid)
            gc = -g_min_meas
            pc = -phi_min_meas

        # Final stage: use FULL area for weighted average
        final = results[-1]
        g_axis = final["g_axis"]
        phi_axis = final["phi_axis"]
        lsb = final["lsb"]

        Gfull, Pfull = np.meshgrid(g_axis, phi_axis, indexing="ij")
        g_star, phi_star, Wfull = softmin_weighted_center(
            Gfull, Pfull, lsb, T_dB=softmin_T_dB, clip_dB=softmin_clip_dB
        )
        guardrails(g_star, phi_star)

        # Final-stage measured best point (grid)
        ig_min, ip_min = np.unravel_index(np.nanargmin(lsb), lsb.shape)
        g_min_meas = float(g_axis[ig_min])
        phi_min_meas = float(phi_axis[ip_min])

        lsb_min = float(lsb[ig_min, ip_min])
        lo_min = float(final["lo"][ig_min, ip_min])
        usb_min = float(final["usb"][ig_min, ip_min])

        # Plot final stage with optimal point
        fig, ax = plot_lsb_heatmap(g_axis, phi_axis, lsb, title="Final stage: LSB (dBm)")
        ax.scatter(
            [g_star], [phi_star],
            s=90, marker="x", linewidths=2.5,
            c="white", edgecolors="black",
            label="optimal (softmin)",
        )
        ax.legend(loc="best")
        plt.show()

        # Optional: plot all stages (separate figures)
        if show_all_stage_plots:
            if shared_color_scale_if_all:
                allvals = []
                for r in results:
                    vv = r["lsb"]
                    if np.any(np.isfinite(vv)):
                        allvals.append(vv[np.isfinite(vv)].ravel())
                if allvals:
                    all_lsb = np.concatenate(allvals)
                    vmin = float(np.nanmin(all_lsb))
                    vmax = float(np.nanmax(all_lsb))
                else:
                    vmin = vmax = None
            else:
                vmin = vmax = None

            for r in results:
                title = (
                    f"Stage {r['stage']}: scale={r['scale']}, "
                    f"g_step={r['g_step']}, phi_step={r['phi_step']:.6f} — LSB (dBm)"
                )
                plot_lsb_heatmap(r["g_axis"], r["phi_axis"], r["lsb"], title=title, vmin=vmin, vmax=vmax)
            plt.show()

        # Save
        timestamp = time.strftime("%y%m%d_%H%M%S")
        fname = f"{timestamp}_OPX-g_{fmt_for_fname(g_star)}_phi_{fmt_for_fname(phi_star)}.npz"
        out = savepath / fname

        meta = dict(
            LO=float(LO),
            IF=float(IF),
            windfreak_port=str(windfreak_port),
            windfreak_channel=int(channel),
            windfreak_power_dBm=float(windfreak_power_dBm),
            opx_power_dBm=float(opx_power_dBm),
            opx_power_V=float(opx_power_V_last),
        )

        np.savez_compressed(
            out,
            meta=meta,
            g_star=float(g_star),
            phi_star=float(phi_star),
            g_min_meas=float(g_min_meas),
            phi_min_meas=float(phi_min_meas),
            lsb_min_meas_dBm=float(lsb_min),
            lo_at_min_meas_dBm=float(lo_min),
            usb_at_min_meas_dBm=float(usb_min),
            g_axis=g_axis,
            phi_axis=phi_axis,
            lsb_grid_dBm=final["lsb"],
            lo_grid_dBm=final["lo"],
            usb_grid_dBm=final["usb"],
            softmin_weights=Wfull,
            softmin_params=dict(T_dB=float(softmin_T_dB), clip_dB=float(softmin_clip_dB), used_full_stage3=True),
            stages=np.array(
                [
                    (
                        r["stage"],
                        r["scale"],
                        r["g_step"],
                        r["phi_step"],
                        r["g_min_meas"],
                        r["phi_min_meas"],
                        r["lsb_min_meas"],
                    )
                    for r in results
                ],
                dtype=float,
            ),
            runtime_s=float(time.time() - t0),
        )

        return dict(
            file=str(out),
            meta=meta,
            g_star=float(g_star),
            phi_star=float(phi_star),
            g_min_meas=float(g_min_meas),
            phi_min_meas=float(phi_min_meas),
            lsb_min_meas_dBm=float(lsb_min),
            lo_at_min_meas_dBm=float(lo_min),
            usb_at_min_meas_dBm=float(usb_min),
        )

    finally:
        # Always disable the LO channel when done (or on error)
        windfreak_disable_lo(synth, channel)






# --------------------------
# Example usage
# --------------------------
savepath = ensure_savepath(pathlib.Path("/home/soka/MixerCalibration/"))

res = optimize_g_phi(
    LO=5.3e9,                         # resonator LO frequency in Hz
    IF=100e6,                           # IF frequency in Hz
    windfreak_port="/dev/ttyACM0",    # adjust to your system (e.g. "COM3" on Windows)
    channel=1,                         # SynthHD channel 1 for resonator line. Change to channel 0 for qubit line calibration
    windfreak_power_dBm=17,
    opx_power_dBm=-15,
    savepath=savepath,
    show_all_stage_plots=False,        # default
)
print(res)
#
# # Later, re-plot from file without taking data:
plot_saved_final_scan(res["file"])
