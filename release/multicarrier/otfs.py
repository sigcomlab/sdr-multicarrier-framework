import numpy as np

from . import dfte


class OTFS:
    """
    OTFS with double cyclic prefix (DCP) Class
    OTFS-DCP baseband transceiver implementation (embedded pilot)
    The channel is estimated by the DFTE algorithm

    Authors: Michele Mirabella, Pasquale Di Viesti
    Last revision: 21/12/2026
    """
    def __init__(self, alpha, L, M, N, Ncp_td, Ncp_fd, Ncpo_fd, Nguard_fast, Nguard_slow, Mc, Nsym, fs, fc):
        # Input parameters
        self.roll_off = alpha
        self.L = L
        self.M = M
        self.N = N
        self.Ncp_td = Ncp_td
        self.Ncp_fd = Ncp_fd
        self.Ncpo_fd = Ncpo_fd
        self.Mc = Mc
        self.Nsym = Nsym
        self.fs = fs
        self.fc = fc

        # =========================
        # DERIVED PARAMETERS
        # =========================
        self.Nofdm = self.M + self.Ncp_fd + self.Ncpo_fd
        self.Na = int(np.floor(self.N / 2 * (1 - self.roll_off)))
        self.Nu = 2 * self.Na + 1
        self.Nu_tot = self.Nu * self.M
        self.Nsc = self.N - self.Nu
        self.Nc = self.Nofdm

        istrt = int(np.floor(self.L / 2))
        self.n_filt = np.arange(-istrt * self.Nc, istrt * self.Nc + 1) / self.Nc
        self.m = np.arange(-self.M / 2 - self.Ncp_fd, self.M / 2 + self.Ncpo_fd)
        self.tx_pulse_len = len(self.n_filt)

        self.pt = self.truncRRC(self.n_filt, self.roll_off)
        wt = np.exp(1j * 2 * np.pi * self.n_filt[:, None] * self.m[None, :])
        self.filt_bank_time = (self.pt[:, None] * wt).T

        self.Ntot = self.N + self.Ncp_td

        # Pilot configuration
        self.Nguard_n = Nguard_fast
        self.Nguard_m = Nguard_slow

        assert self.Nguard_n % 4 == 0, "Fast time TX guard size shall be integer multiple of 4"
        assert self.Nguard_m % 4 == 0, "Slow time TX guard size shall be integer multiple of 4"

        if self.Nguard_n / 2 > self.Nsc:
            print("Warning: Unsupported mode: half guard size along fast time exceeds SC region. Limiting it to Nsc")
            self.Nguard_n = 2 * self.Nsc

        self.pil_gain = np.sqrt(self.Nguard_m * self.Nguard_n)
        self.pilotSymbol = self.pil_gain * np.exp(1j * np.pi / 4)
        self.flag_full_guard_dopp = False

        if self.Nguard_m >= self.M:
            print("Full Doppler guard configuration selected\n")
            self.Nguard_m = self.M
            self.flag_full_guard_dopp = True
            pil_overh = self.M * (self.Nguard_n // 2 + 1)
        else:
            pil_overh = (self.Nguard_n // 2 + 1) * (self.Nguard_m + 1)

        self.Ndata_per_otfs = self.Nu_tot - pil_overh
        self.pil_coords = {'n_pil': self.Na, 'm_pil': int(np.floor(self.M / 2))}

        # Data mask for TX
        self.txDataMask = np.ones((self.Nu, self.M), dtype=bool)
        tx_pil_idxs_n = self.pil_coords['n_pil'] + np.arange(-self.Nguard_n // 2, 1)

        if self.flag_full_guard_dopp:
            tx_pil_idxs_m = np.arange(self.M)
        else:
            tx_pil_idxs_m = self.pil_coords['m_pil'] + np.arange(-self.Nguard_m // 2, self.Nguard_m // 2 + 1)

        self.txDataMask[np.ix_(tx_pil_idxs_n, tx_pil_idxs_m)] = False
        assert self.Ndata_per_otfs == np.sum(self.txDataMask), "Incorrect TxData map generation"

        # Pilot region at the receiver
        self.rx_pil_idxs_n = self.pil_coords['n_pil'] + np.arange(-self.Nguard_n // 4, self.Nguard_n // 4 + 1)
        self.Nfast = self.Nguard_n // 2 + 1

        if self.flag_full_guard_dopp:
            self.rx_pil_idxs_m = np.arange(self.M)
            self.Nslow = self.M
        else:
            self.rx_pil_idxs_m = self.pil_coords['m_pil'] + np.arange(-self.Nguard_m // 4, self.Nguard_m // 4 + 1)
            self.Nslow = self.Nguard_m // 2 + 1


        r = self.Nsym % self.Ndata_per_otfs
        self.Npad = 0 if r == 0 else (self.Ndata_per_otfs - r)
        self.Nbl = int(np.ceil(self.Nsym / self.Ndata_per_otfs))

        # Initialize channel estimator (rows -> delay, columns -> Doppler)
        self.alg_D = dfte.AlgSettings.set_params(Nrow=self.Nslow, Ncol=self.Nfast, Lrow=16, Lcol=16, th=0.03)
        self.estimator = dfte.DFTEstimator(self.alg_D)

        # The pilot region is a small crop of the N x M DD grid, hence the pilot response follows
        # the Dirichlet kernels of size N and M, whereas DFTE is matched to kernels of size Nfast
        # and Nslow. Their phases differ by a linear term, which is compensated for here.
        self.n_rel = self.rx_pil_idxs_n - self.pil_coords['n_pil']
        self.m_rel = self.rx_pil_idxs_m - self.pil_coords['m_pil']
        ph_n = np.exp(1j * np.pi * self.n_rel * ((self.N - 1) / self.N - (self.Nfast - 1) / self.Nfast))
        ph_m = np.exp(-1j * np.pi * self.m_rel * ((self.M - 1) / self.M - (self.Nslow - 1) / self.Nslow))
        self.kernel_phase = np.outer(ph_n, ph_m)

        # The pulse is truncated, hence adjacent sub-bands are slightly coupled. In the DD domain this
        # is a known gain which depends on the position (k, m) of the symbol: it is computed here, and
        # normalized to the one of the pilot, since the channel estimate already includes the latter.
        k = np.concatenate([np.arange(self.Na + 1), np.arange(self.N - self.Na, self.N)])
        gain = np.zeros((self.Nu, self.M), dtype=complex)
        for p in range(-self.Ncp_fd, self.Ncp_fd + 1):
            coupling = np.convolve(self.pt * np.exp(1j * 2 * np.pi * p * self.n_filt), self.pt)[::self.Nc]
            lags = np.arange(len(coupling)) - len(coupling) // 2
            gain_k = np.sum(coupling * np.exp(-1j * 2 * np.pi * k[:, None] * lags / self.N), axis=1)
            gain += np.outer(gain_k, np.exp(-1j * 2 * np.pi * p * np.arange(self.M) / self.M))
        self.dd_gain = (gain / gain[self.pil_coords['n_pil'], self.pil_coords['m_pil']])[:, :, None]

        # Ratio between the regularization term of the MMSE equalizer and the noise variance
        # per received sample
        self.n0_gain = self.Nc ** 2 * np.sum(np.abs(self.pt) ** 2) / (self.Nu * self.M)

        self.tx_len = self.Ntot * self.Nbl * self.Nc + self.tx_pulse_len - 1
        self.filt_bank_freq = np.fft.fft(self.filt_bank_time, n=self.tx_len, axis=1).T

    def generateData(self, modulation, input_sym):
        if self.Npad > 0:
            bits = modulation.generateBits_for_constellation(self.Npad)
            padSyms = modulation.modulate(bits)
            txSyms = np.concatenate([input_sym, padSyms])
        else:
            txSyms = input_sym

        ci_tx = np.zeros((self.Nu, self.M, self.Nbl), dtype=complex)
        DMwhole = np.repeat(self.txDataMask[:, :, np.newaxis], self.Nbl, axis=2)
        ci_tx[DMwhole] = txSyms
        ci_tx[self.pil_coords['n_pil'], self.pil_coords['m_pil'], :] = self.pilotSymbol
        return txSyms, ci_tx

    def transmitChain(self, ci_tx):
        ci_N = np.concatenate([
            ci_tx[:self.Na + 1, :, :],
            np.zeros((self.Nsc, self.M, self.Nbl), dtype=complex),
            ci_tx[self.Na + 1:, :, :]
        ], axis=0)

        a_N = self.isfft(ci_N)
        a_N1 = np.concatenate([a_N[-self.Ncp_td:, :, :], a_N], axis=0)
        a_NT = np.concatenate([a_N1[:, -self.Ncp_fd:, :], a_N1, a_N1[:, :self.Ncpo_fd, :]], axis=1)

        # 4. P/S CONVERSION
        a_NTs = a_NT.transpose(1, 0, 2).reshape(self.Nofdm, -1, order='F').T  # shape: [(Ntot * Nbl) , Nofdm]

        a_up = np.zeros((a_NTs.shape[0] * self.Nc, self.Nofdm), dtype=complex)
        a_up[::self.Nc, :] = a_NTs

        Nfft = self.tx_len
        X_up = np.fft.fft(a_up, n=Nfft, axis=0)
        txSig_freq = np.sum(self.filt_bank_freq * X_up, axis=1)
        txSig = np.fft.ifft(txSig_freq, n=Nfft, axis=0)
        return txSig

    def receiveChain(self, rxSig_sync, n0_hat=0.0):
        Nfft_rx = len(rxSig_sync)
        assert Nfft_rx == self.tx_len, "RX frame length does not match the TX frame one!"

        Y_freq = np.fft.fft(rxSig_sync, n=Nfft_rx, axis=0)[:, None]
        PTc_useful_rx = self.filt_bank_freq[:, self.Ncp_fd : self.filt_bank_freq.shape[1] - self.Ncpo_fd]
        X = PTc_useful_rx * Y_freq

        n_shift = self.tx_pulse_len - 1
        k = np.arange(Nfft_rx)[:, None]
        phase_shift = np.exp(1j * 2 * np.pi * k * n_shift / Nfft_rx)
        X_shifted = X * phase_shift

        N_down = int(Nfft_rx // self.Nc)
        X_reshaped = X_shifted.reshape((N_down, self.Nc, -1), order='F')
        X_folded = np.sum(X_reshaped, axis=1).reshape((N_down, -1), order='F')

        rx_ds_opt = np.fft.ifft(X_folded, n=N_down, axis=0)
        N_rows_ds = int((self.M * self.Ntot * self.Nbl) // PTc_useful_rx.shape[1])
        rx_ds = rx_ds_opt[:N_rows_ds, :]

        rx_par = np.transpose(rx_ds.T.reshape((self.M, self.Ntot, self.Nbl), order='F'), (1, 0, 2))
        a_Nr = rx_par[self.Ncp_td:, :, :]

        rxSyms, ci_eq, Htf_hat, Ypil, YDD = self.mtee(a_Nr, n0_hat)

        if self.Npad > 0:
            rxSyms = rxSyms[:-self.Npad]
            self.noise_var, self.noise_group = self.noise_var[:-self.Npad], self.noise_group[:-self.Npad]
        return rxSyms, ci_eq, Htf_hat, Ypil

    def mtee(self, a_Nr, n0_hat):
        """
        PILOT-AIDED CHANNEL ESTIMATION (DFTE) AND TF-DOMAIN MMSE EQUALIZATION

        INPUTS:
        - a_Nr   : (tensor) TF-domain received blocks after CP removal; size -> (N, M, Nbl)
        - n0_hat : (scalar) noise variance per received sample
        """
        YDD = self.sfft(a_Nr)
        Htf_hat = np.zeros((self.N, self.M, self.Nbl), dtype=complex)
        Ypil = np.zeros((self.Nfast, self.Nslow, self.Nbl), dtype=complex)

        for ii in range(self.Nbl):
            Ypil[:, :, ii] = YDD[self.rx_pil_idxs_n[:, None], self.rx_pil_idxs_m, ii] / self.pilotSymbol
            Fdelay_hat, Fdopp_hat, A_hat = self.estimate_channel(Ypil[:, :, ii])
            Htf_hat[:, :, ii] = self.TF_channel(Fdelay_hat, Fdopp_hat, A_hat)

        # One-tap MMSE equalization
        reg = n0_hat * self.n0_gain / (self.N * self.M)
        Gst = np.conj(Htf_hat) / (np.abs(Htf_hat) ** 2 + reg)
        YDD_eq = self.sfft(a_Nr * Gst)

        ci_eq = np.concatenate([YDD_eq[:self.Na + 1, :, :], YDD_eq[-self.Na:, :, :]], axis=0)
        ci_eq = ci_eq / self.dd_gain
        TXM = np.repeat(self.txDataMask[:, :, np.newaxis], self.Nbl, axis=2)
        rxSyms = ci_eq[TXM]

        # Noise information for the LLRs: error variance of each symbol (MMSE formula, thermal
        # noise only) and block it belongs to
        var_blk = np.mean(reg / (np.abs(Htf_hat) ** 2 + reg + 1e-30), axis=(0, 1))
        self.noise_group = np.nonzero(TXM)[2]
        self.noise_var = var_blk[self.noise_group]
        return rxSyms, ci_eq, Htf_hat, Ypil, YDD

    def estimate_channel(self, Ypil):
        """
        CHANNEL ESTIMATION FROM THE PILOT REGION OF A SINGLE BLOCK

        INPUTS:
        - Ypil : (matrix) received pilot region divided by the pilot symbol; size -> (Nfast, Nslow)

        OUTPUTS:
        - Fdelay_hat, Fdopp_hat : (arrays) normalized delays and Doppler shifts of the echoes
        - A_hat                 : (array) complex gains
        """
        # STEP 1: pass to the (decimated) TF domain, in which each echo is a 2D complex exponential
        H = np.fft.fft(np.fft.ifft(Ypil * self.kernel_phase, axis=0), axis=1) * self.Nfast

        # STEP 2: run dfte. Its model is exp(-j2pi*fm*m)*exp(j2pi*fn*n), m -> delay, n -> Doppler
        TT = self.estimator.estimate(H.T)

        # STEP 3: normalized frequencies -> DD bins relative to the pilot position
        dopp_bin = self._wrap(TT.fn * self.Nfast + self.n_rel[0], self.Nfast)
        delay_bin = self._wrap(TT.fm * self.Nslow + self.m_rel[0], self.Nslow)

        # STEP 4: LS gains with the exact (N and M sized) kernels, to remove the residual mismatch
        Dn = self._dirichlet(self.n_rel[:, None] - dopp_bin[None, :], self.N)
        Dm = np.conj(self._dirichlet(self.m_rel[:, None] - delay_bin[None, :], self.M))
        C = (Dn[:, None, :] * Dm[None, :, :]).reshape(-1, len(dopp_bin))
        R = C.conj().T @ C + 1e-3 * np.eye(C.shape[1])     # Loading: echoes can be very close
        A_hat = np.linalg.solve(R, C.conj().T @ Ypil.reshape(-1))
        return delay_bin / self.M, dopp_bin / self.N, A_hat

    @staticmethod
    def _wrap(x, P):
        """Wraps x in [-P/2, P/2)."""
        return (x + P / 2) % P - P / 2

    @staticmethod
    def _dirichlet(x, K):
        """(1/K) * sum_k exp(-j*2*pi*k*x/K), k = 0, ..., K-1."""
        return np.exp(-1j * np.pi * x * (K - 1) / K) * np.sinc(x) / np.sinc(x / K)

    def TF_channel(self, Fdelay_hat_l, Fdopp_hat_l, A_hat):
        nn = np.arange(self.N)[:, None, None]
        mm = np.arange(self.M)[None, :, None]
        hl = A_hat[None, None, :]

        e1 = np.exp(1j * 2 * np.pi * Fdopp_hat_l[None, None, :] * nn)
        e2 = np.exp(-1j * 2 * np.pi * Fdelay_hat_l[None, None, :] * mm)
        return np.sum(hl * e1 * e2, axis=2)

    @staticmethod
    def truncRRC(x, a):
        pRRC = (1 - a) * np.sinc(x * (1 - a))
        pRRC += a * np.sinc(a * x + 0.25) * np.cos(np.pi * (x + 0.25))
        pRRC += a * np.sinc(a * x - 0.25) * np.cos(np.pi * (x - 0.25))
        return pRRC

    @staticmethod
    def sfft(H, s=False, Lm=1, Ln=1):
        N, M = H.shape[0], H.shape[1]
        M0, N0 = M * Lm, N * Ln
        Y = np.fft.ifft(np.fft.fft(H, n=N0, axis=0), n=M0, axis=1) * (Lm / N)
        if s:
            Y = np.fft.ifftshift(np.fft.fftshift(Y, axes=0), axes=1)
        return Y

    @staticmethod
    def isfft(Y, s=False, Lm=1, Ln=1):
        N, M = Y.shape[0], Y.shape[1]
        M0, N0 = M * Lm, N * Ln
        Y_out = np.fft.fft(np.fft.ifft(Y, n=N0, axis=0), n=M0, axis=1) * (Ln / M)
        if s:
            Y_out = np.fft.fftshift(np.fft.ifftshift(Y_out, axes=0), axes=1)
        return Y_out
