"""
        RESONATOR SPECTROSCOPY
This sequence involves measuring the resonator by sending a readout pulse and demodulating the signals to extract the
'I' and 'Q' quadratures across varying readout intermediate frequencies.
The data is then post-processed to determine the resonator resonance frequency.
This frequency can be used to update the readout intermediate frequency in the configuration under "resonator_IF".

Prerequisites:
    - Ensure calibration of the time of flight, offsets, and gains (referenced as "time_of_flight").
    - Calibrate the IQ mixer connected to the readout line (whether it's an external mixer or an Octave port).
    - Define the readout pulse amplitude and duration in the configuration.
    - Specify the expected resonator depletion time in the configuration.

Before proceeding to the next node:
    - Update the readout frequency, labeled as "resonator_IF", in the configuration.
"""







#########################
#   Import Statements   #
#########################

"""We begin as in a usual Python program with importing package and libraries"""

from qm.qua import *
from qm import QuantumMachinesManager
from qm import SimulationConfig
from CONFIG_resonatorSpec import *
from qualang_tools.results import progress_counter, fetching_tool
from qualang_tools.plot import interrupt_on_close
from qualang_tools.loops import from_array
import matplotlib
import matplotlib.pyplot as plt
matplotlib.use('TkAgg')
from scipy import signal
from qualang_tools.results.data_handler import DataHandler

##################
#   Parameters   #
##################
print(soka)


qmm = QuantumMachinesManager(host="192.168.88.10", port="80")
qm = qmm.open_qm(soka)

with program() as test:
    update_frequency(f'resonator', 150e6, keep_phase=False)
    with infinite_loop_():
        play('readout', 'resonator')
job = qm.execute(test)
#interrupt_on_close(job)

