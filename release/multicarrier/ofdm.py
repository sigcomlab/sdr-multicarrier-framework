import numpy as np
import math
from scipy.interpolate import interp1d

class OFDM:
    """
    OFDM Class
    OFDM baseband transceiver implementation

    Authors: Michele Mirabella, Pasquale Di Viesti
    """
    def __init__(self, alpha, L, Nc, N, Np, Mc, Nsym, pilotSpacing, fs, fc):
        # ===== Input parameters =====
        self.alpha = alpha
        self.L = L
        self.Nc = int(Nc)
        self.N = int(N)
        self.Np = int(Np)
        self.Mc = int(Mc)
        self.Nsym = int(Nsym)
        self.pilotSpacing = int(pilotSpacing)
        self.fs = fs
        self.fc = fc

        # ===== Derived parameters =====
        # PULSE PARAMETERS
        istrt = math.floor(L / 2)
        # Filter samples (right edge included)
        self.n = np.arange(-istrt * self.Nc, istrt * self.Nc + 1) / self.Nc
        self.pt = self.truncRRC(self.n, self.alpha)
        self.tx_pulse_len = int(len(self.n))

        self.Na = int(math.floor(self.N / 2 * (1 - self.alpha)))
        self.Nu = int(2 * self.Na + 1)
        self.Nsc = int(self.N - self.Nu)

        # PHYSICAL PARAMETERS
        self.Ntot = int(self.N + self.Np)

        # PILOT PARAMETERS (0-based indexing)
        # The useful subcarriers are stored as [0, ..., Na, -Na, ..., -1]. The pilots are evenly
        # spaced along the actual frequency axis [-Na, ..., Na] and include both band edges, so
        # that the channel is interpolated (never extrapolated) between adjacent subcarriers.
        self.freqOrder = np.concatenate([np.arange(self.Na + 1, self.Nu), np.arange(self.Na + 1)])
        self.pilotFreqPos = np.unique(np.append(np.arange(0, self.Nu, self.pilotSpacing), self.Nu - 1))
        self.pilotIdx = self.freqOrder[self.pilotFreqPos]
        self.Npil = int(len(self.pilotIdx))
        self.dataIdx = np.setdiff1d(np.arange(self.Nu), self.pilotIdx)
        self.pilotSymbol = np.exp(1j * np.pi / 4) # QPSK element in the first quadrant

        # DATA PARAMETERS
        self.Ndata_per_ofdm = int(self.Nu - self.Npil)
        r = int(self.Nsym % self.Ndata_per_ofdm)
        if r == 0:
            self.Npad = 0
        else:
            self.Npad = int(self.Ndata_per_ofdm - r)

        self.Nbl = int(math.ceil(self.Nsym / self.Ndata_per_ofdm))
        self.tx_len = int(self.Ntot * self.Nbl * self.Nc + self.tx_pulse_len - 1)

        # Precompute freq. response of the pulse matched to tx length
        self.PT = np.fft.fft(self.pt, n=self.tx_len)

        # Ratio between the noise variance on each subcarrier and the one per received sample
        self.n0_gain = self.Nc ** 2 * np.sum(np.abs(self.pt) ** 2) / self.N

    # =====================================
    # GIVEN INPUT DATA + PADDING & PILOT GENERATION (INTERLEAVED)
    # =====================================
    def generatePilots_PadData(self, modulation, input_sym):
        """
        INPUTS:
        - modulation : modulation object (e.g. QAM/QPSK) implementing
                       generateBits_for_constellation(n) and modulate(bits)
        - input_sym  : one-dimensional array of complex input symbols
        """
        input_sym = np.asarray(input_sym).flatten()

        # 1. Generate random padding bits symbols if required
        if self.Npad > 0:
            bits = modulation.generateBits_for_constellation(self.Npad)
            padSyms = modulation.modulate(bits)
            txSyms = np.concatenate([input_sym, np.asarray(padSyms).flatten()])
        else:
            txSyms = input_sym

        # 2. Build the final Nu x Nbl matrix
        ci_par = np.zeros((self.Nu, self.Nbl), dtype=complex)

        # 3. Insert pilots (broadcasting across all blocks)
        ci_par[self.pilotIdx, :] = self.pilotSymbol

        # 4. Insert data symbols (Column-major order 'F')
        ci_par[self.dataIdx, :] = txSyms.reshape((self.Ndata_per_ofdm, self.Nbl), order='F')

        # 5. Insert virtual carriers or SCs
        ci_tx = np.vstack([
            ci_par[:self.Na + 1, :],
            np.zeros((self.Nsc, self.Nbl), dtype=complex),
            ci_par[self.Na + 1:, :]
        ])

        return txSyms, ci_tx

    # =========================
    # BASEBAND OFDM TRANSMITTER
    # =========================
    def transmitChain(self, ci_tx):
        # Inverse Discrete Fourier Transform (IDFT)
        a_N = self.N * np.fft.ifft(ci_tx, n=self.N, axis=0)

        # Cyclic prefix (CP) insertion
        a_NT = np.vstack([a_N[-self.Np:, :], a_N])

        # Parallel-to-serial (P/S) conversion (Column-major)
        a_NT_flat = a_NT.flatten(order='F')

        # Upsampling (Nc-1 zeros are inserted between adjacent samples)
        a_up = np.zeros(len(a_NT_flat) * self.Nc, dtype=complex)
        a_up[::self.Nc] = a_NT_flat

        # FFT-based convolution
        Nfft = self.tx_len
        txSig = np.fft.ifft(self.PT * np.fft.fft(a_up, n=Nfft)) / self.Nc
        return txSig

    # =========================
    # BASEBAND OFDM RECEIVER
    # =========================
    def receiveChain(self, rxSig_sync, n0_hat, comp_cfo=False):
        Nfft_rx = len(rxSig_sync)
        assert Nfft_rx == self.tx_len, "RX frame length does not match the TX frame one!"

        # 1. RX MATCHED FILTERING
        rxdem = np.fft.ifft(self.PT * np.fft.fft(rxSig_sync, n=Nfft_rx)) * self.Nc
        rx_mf = rxdem[self.tx_pulse_len - 1:]

        # 2. DOWNSAMPLING
        rx_ds = rx_mf[::self.Nc]

        # 3. S/P CONVERSION FOR CFO ESTIMATION
        rx_par_unc = rx_ds.reshape((self.Ntot, self.Nbl), order='F')

        # 4. CFO ESTIMATION AND COMPENSATION
        if comp_cfo:
            # Schmidl & Cox: Correlation between CP and the matching tail segment
            cp_part = rx_par_unc[:self.Np, :]
            tail_part = rx_par_unc[self.N : self.N + self.Np, :]
            P_sym = np.sum(np.conj(cp_part) * tail_part, axis=0)

            # CFO estimate normalized to the subcarrier spacing (the lag is N samples)
            P_avg = np.sum(P_sym)
            cfo_hat = np.angle(P_avg) / (2 * np.pi)

            # Vectorized compensation
            n_indices = np.arange(self.Ntot)[:, None]
            k_indices = np.arange(self.Nbl)[None, :]
            time_indices = n_indices + (k_indices * self.Ntot)
            rx_par = rx_par_unc * np.exp(-1j * 2 * np.pi * cfo_hat * time_indices / self.N)
        else:
            rx_par = rx_par_unc
            cfo_hat = 0.0

        # 5. CYCLIC PREFIX (CP) REMOVAL
        a_Nr = rx_par[self.Np:, :]

        # 6. DFT PROCESSING
        ci_Nr = np.fft.fft(a_Nr, axis=0) / self.N

        # 7. REMOVE VIRTUAL CARRIERS
        ci_parr = np.vstack([ci_Nr[:self.Na + 1, :], ci_Nr[-self.Na:, :]])

        # 8. CHANNEL ESTIMATION
        hest = self.chann_est_ofdm(ci_parr)

        # 9. EQUALIZATION (SINGLE-TAP MMSE)
        ci_eq = (ci_parr * np.conj(hest)) / ((np.abs(hest) ** 2) + n0_hat * self.n0_gain)

        # 10. RETRIEVE DATA
        rxSyms = ci_eq[self.dataIdx, :].flatten(order='F')

        # Noise information for the LLRs: error variance of each symbol, inversely proportional
        # to the channel power gain of its subcarrier (a single group for the whole frame)
        h2 = np.abs(hest[self.dataIdx, :].flatten(order='F')) ** 2
        n0_eq = max(n0_hat * self.n0_gain, 1e-6 * np.mean(h2))
        self.noise_var = n0_eq / np.maximum(h2, 1e-6 * np.mean(h2))
        self.noise_group = np.zeros(len(rxSyms), dtype=int)

        # 11. REMOVE PADDING SYMBOLS
        if self.Npad > 0:
            rxSyms = rxSyms[:-self.Npad]
            self.noise_var, self.noise_group = self.noise_var[:-self.Npad], self.noise_group[:-self.Npad]

        return rxSyms, ci_eq, hest, cfo_hat

    # ==============================
    # PILOT-AIDED CHANNEL ESTIMATION
    # ==============================
    def chann_est_ofdm(self, ci_Nr_noSC):
        # PILOT EXTRACTION
        pil_symbs = ci_Nr_noSC[self.pilotIdx, :] / self.pilotSymbol

        # Bulk delay: average phase slope between adjacent pilots. Removing it before the
        # interpolation makes the estimate insensitive to timing offsets.
        slope = np.angle(np.sum(np.conj(pil_symbs[:-2, :]) * pil_symbs[1:-1, :])) / self.pilotSpacing
        ramp_pil = np.exp(1j * slope * self.pilotFreqPos)[:, None]

        # Channel interpolation along the frequency axis
        xi = np.arange(self.Nu)
        interp_func = interp1d(self.pilotFreqPos, pil_symbs / ramp_pil, kind='cubic', axis=0)
        h_freq = interp_func(xi) * np.exp(1j * slope * xi)[:, None]

        # Back to the storage order [0, ..., Na, -Na, ..., -1]
        hest = np.zeros_like(h_freq)
        hest[self.freqOrder, :] = h_freq
        return hest

    @staticmethod
    def truncRRC(x, a):
        # NumPy np.sinc is sin(pi*x)/(pi*x)
        pRRC = (1 - a) * np.sinc(x * (1 - a))
        pRRC += a * np.sinc(a * x + 0.25) * np.cos(np.pi * (x + 0.25))
        pRRC += a * np.sinc(a * x - 0.25) * np.cos(np.pi * (x - 0.25))
        return pRRC
