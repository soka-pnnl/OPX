# rrecs.py
from qm.qua import *
from CONFIG_SimulateRReCS import soka, TAU_NS, READOUT_LEN
from comb import COMB_LEN, COMB_FREQS

N_AVG        = 1000
COMB_REPEATS = 10          # total comb duration = COMB_REPEATS * COMB_LEN
COOLDOWN_NS  = 20_000

with program() as rrecs:
    n    = declare(int)
    r    = declare(int)
    I    = declare(fixed); Q = declare(fixed)
    I_st = declare_stream(); Q_st = declare_stream(); n_st = declare_stream()

    with for_(n, 0, n < N_AVG, n + 1):

        # ---- comb: all tones simultaneously, replayed to reach full duration ----
        with for_(r, 0, r < COMB_REPEATS, r + 1):
            play("comb", "comb_drive")

        # ---- fixed delay τ, then readout ----
        align("comb_drive", "resonator")
        wait(TAU_NS // 4, "resonator")
        measure("readout", "resonator", None,
                dual_demod.full("cos", "out1", "sin", "out2", I),
                dual_demod.full("minus_sin", "out1", "cos", "out2", Q))

        save(I, I_st); save(Q, Q_st)
        wait(COOLDOWN_NS // 4)
        save(n, n_st)

    with stream_processing():
        I_st.buffer(N_AVG).save_all("I_raw")
        I_st.average().save("I")
        Q_st.average().save("Q")
        n_st.save("iteration")