"""Complete transmitter/receiver chain: bits <-> baseband samples."""

from dataclasses import dataclass

import numpy as np

from .afdm import AFDM
from .coding import BinaryProcessor
from .constellation import Constellation
from .ldpc import LDPCCode
from .ofdm import OFDM
from .otfs import OTFS
from .sync import Synchronizer

WAVEFORMS = ("ofdm", "otfs", "afdm")
MODULATIONS = ("BPSK", "QPSK", "8PSK", "16QAM", "64QAM")


@dataclass
class Result:
    """Outcome of the reception of a frame."""
    bits: np.ndarray                    # Decoded information bits
    symbols: np.ndarray                 # Equalized symbols
    cfo_hz: float                       # Estimated carrier frequency offset [Hz]
    snr_db: float                       # SNR estimated from the preamble [dB]
    failed_codewords: int               # LDPC codewords still containing errors
    num_codewords: int                  # LDPC codewords in the frame


class Link:
    """
    The transmitter and the receiver must be built with the same waveform, modulation and
    number of bits, since these parameters are not signalled inside the frame.
    """

    def __init__(self, waveform, modulation, num_bits, rate, freq):
        """
        INPUTS:
        - waveform   : (str) "ofdm", "otfs" or "afdm"
        - modulation : (str) see MODULATIONS
        - num_bits   : (scalar) information bits per frame
        - rate       : (scalar) sample rate [Hz]
        - freq       : (scalar) carrier frequency [Hz]
        """
        self.waveform, self.rate = waveform, rate
        self.constellation = Constellation(modulation)
        ldpc = LDPCCode(block_length=648, rate=1 / 2)
        self.coder = BinaryProcessor(self.constellation, seed_scrambler=42, seed_interleaver=24, flag_ldpc=True,
                                     ldpc_obj=ldpc, max_iter=20, min_sum=False)
        self.coder.configureFrame(num_bits)
        self.num_codewords = int(np.ceil(num_bits / ldpc.K))
        num_symbols = self.num_codewords * ldpc.N // self.constellation.mb

        common = dict(L=17, Mc=self.constellation.Mc, Nsym=num_symbols, fs=rate, fc=freq)
        if waveform == "ofdm":
            self.modem = OFDM(alpha=0.25, Nc=10, N=256, Np=16, pilotSpacing=32, **common)
        elif waveform == "otfs":
            self.modem = OTFS(alpha=0.25, M=64, N=128, Ncp_td=4, Ncp_fd=2, Ncpo_fd=2,
                              Nguard_fast=32, Nguard_slow=16, **common)
        elif waveform == "afdm":
            self.modem = AFDM(roll_off=0.25, Nc=10, N=256, Ncpp=16, alpha_max=7, l_max=4, **common)
        else:
            raise ValueError(f"Unknown waveform '{waveform}', choose one of {WAVEFORMS}")

        self.sync = Synchronizer("DRS", roll_off=0.25, L=17, Nc=10)
        self.frame_len = self.sync.preamble_len + self.modem.tx_len

    def transmit(self, bits):
        """Information bits -> baseband samples of a frame (preamble + data)."""
        symbols, _ = self.coder.transmit(bits)
        if self.waveform == "ofdm":
            _, grid = self.modem.generatePilots_PadData(self.constellation, symbols)
        elif self.waveform == "otfs":
            _, grid = self.modem.generateData(self.constellation, symbols)
        else:
            _, grid = self.modem.generateFrame(self.constellation, symbols)
        return self.sync.prepareFrame(self.modem.transmitChain(grid))

    def receive(self, samples):
        """
        Looks for the frames contained in the captured samples and decodes them, until one
        without errors is found. It returns the best Result, or None if there is no frame.
        """
        samples = np.asarray(samples, dtype=complex)
        samples = samples - np.mean(samples)         # Residual DC offset of the receiver
        best = None
        while len(samples) >= self.frame_len:
            try:
                frame, n0 = self.sync.synchronizeAndReceive(samples, self.frame_len)
            except ValueError:                       # No (other) complete frame
                break
            result = self._decode(frame, n0)
            if best is None or result.failed_codewords < best.failed_codewords:
                best = result
            if best.failed_codewords == 0:
                break
            samples = samples[self.sync.FineLag + self.frame_len - self.sync.period:]
        return best

    def _decode(self, frame, n0):
        """Demodulates and decodes a synchronized frame; n0 is the noise variance per sample."""
        cfo_hz = self.sync.CFOest * self.rate
        power = np.mean(np.abs(frame[:self.sync.preamble_len]) ** 2)
        snr_db = 10 * np.log10(max(power - n0, 1e-30) / max(n0, 1e-30))
        data = self.sync.removePreamble(frame)
        if self.waveform == "ofdm":
            symbols = self.modem.receiveChain(data, n0, comp_cfo=True)[0]
        else:
            symbols = self.modem.receiveChain(data, n0)[0]
        bits = self.coder.receive(symbols, self.modem.noise_var, self.modem.noise_group)
        return Result(bits, symbols, cfo_hz, snr_db, self.coder.failed_codewords, self.num_codewords)

    def make_burst(self, bits, amplitude=0.7, gap=10000):
        """
        Frame followed by some silence, ready to be transmitted over and over.
        amplitude is the peak value, 1 being the full scale of the DAC.
        """
        frame = self.transmit(bits)
        frame = frame * amplitude / np.max(np.abs(frame))
        return np.concatenate([frame, np.zeros(gap)]).astype(np.complex64)

    def capture_length(self, gap=10000):
        """Number of samples to be captured: three periods, i.e., at least two complete frames."""
        return 3 * (self.frame_len + gap)
