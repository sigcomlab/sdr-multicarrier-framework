import numpy as np
import math
import warnings
from scipy.signal import fftconvolve


class Synchronizer:
    """
    CLASS FOR FRAME SYNCHRONIZATION
    It employes both Schmidl & Cox synchronization algorithms
    as well as the conventional xcorr for timing synchronization.
    The xcorr is evaluated separately over each period of the preamble and combined
    non-coherently, so that it is robust to doubly-selective channels.

    Author: Michele Mirabella
    Last revision: 21/12/2026
    """

    def __init__(self, preamble_mode, roll_off, L, Nc, flag_no_ps=False, k_max=None, first_path_th=0.4):
        """
        INPUTS:
        - preamble_mode : (str) "DRS" (recommended), "ZC" or "PN_Time"
        - roll_off      : (scalar) RRC roll-off factor
        - L             : (scalar) RRC filter length [symbols]
        - Nc            : (scalar) oversampling factor
        - flag_no_ps    : (bool) if True, no pulse shaping is applied to the preamble
        - k_max         : (scalar, optional) the CFO is searched up to about k_max / D
                          cycles/sample, D being the preamble period in samples
        - first_path_th : (scalar) amplitude, relative to the strongest path, above which an
                          earlier path is taken as the beginning of the frame
        """
        self.PreambleMode = preamble_mode
        self.RollOff = roll_off
        self.L = L
        self.Nc = Nc
        self.flag_no_ps = flag_no_ps
        self.first_path_th = first_path_th

        self.M_metric = None
        self.P_metric = None
        self.Xcorr_metric = None
        self.Xcorr_lags = None
        self.CoarseIdx = None
        self.FineLag = None
        self.CFOest = None

        self._generatePreamble()

        if not self.flag_no_ps:
            istrt = self.L // 2
            n_idx = np.arange(-istrt, istrt + 1 / self.Nc - 1e-9, 1 / self.Nc)
            self.Pt = self.truncRRC(n_idx, self.RollOff)

            p_up = np.zeros(len(self.PreambleSymbols) * self.Nc, dtype=complex)
            p_up[::self.Nc] = self.PreambleSymbols
            self.PTx = self.my_conv(p_up, self.Pt)
        else:
            self.PTx = self.PreambleSymbols

        self.preamble_len = len(self.PTx)
        self.Nrep = len(self.PreambleSymbols) // self.Nb           # Number of preamble periods
        self.period = self.preamble_len // self.Nrep               # Preamble period [samples]

        if k_max is None:
            # A CFO shifts the correlation peak of a ZC sequence: a wide CFO search is
            # ambiguous in that case, whereas it is safe with the other sequences.
            k_max = 3 if self.PreambleMode == "ZC" else 12
        self.k_max = int(k_max)

    def prepareFrame(self, data_tx):
        data_tx = np.asarray(data_tx).flatten()
        P_pre = np.mean(np.abs(self.PTx) ** 2)
        P_seq = np.mean(np.abs(data_tx) ** 2)

        scaled_preamble = self.PTx * np.sqrt(P_seq / P_pre)
        tx_frame = np.concatenate([scaled_preamble, data_tx])

        return tx_frame

    def synchronizeAndReceive(self, r_rx, frame_len_samples):
        """
        FRAME DETECTION, TIMING AND CFO SYNCHRONIZATION
        The first complete frame found in the buffer is returned.

        INPUTS:
        - r_rx              : (array) received samples
        - frame_len_samples : (scalar) frame length, preamble included

        OUTPUTS:
        - rx_frame_sc : (array) synchronized and CFO-compensated frame, preamble included
        - n0_hat      : (scalar) estimated noise variance per sample
        """
        r_rx = np.asarray(r_rx).flatten()
        D = self.period
        if len(r_rx) < self.preamble_len + D:
            raise ValueError('Synchronization Failed: the received buffer is too short!')

        # STAGE 1: Schmidl & Cox metric
        self.M_metric, self.P_metric, R_metric = self.computeSC_metric_fast(r_rx, D)

        # STAGE 2: fine synchronization of each candidate. Plateaus which are not followed by
        # a preamble (e.g., tones or DC leakage) are discarded by the correlation check.
        best_incomplete = None
        result = None
        for th_rel in (0.55, 0.25):
            for start, end in self._findPlateaus(th_rel * np.max(self.M_metric), D):
                cand = self._fineSync(r_rx, start, end)
                if cand is None:
                    continue
                lag = cand['lag']
                if lag >= 0 and lag + frame_len_samples <= len(r_rx):
                    result = cand
                    break
                if best_incomplete is None or cand['rho'] > best_incomplete['rho']:
                    best_incomplete = cand
            if result is not None or best_incomplete is not None:
                break

        if result is None:
            if best_incomplete is None:
                raise ValueError('Synchronization Failed: no preamble found in the buffer!')
            result = best_incomplete
            missing = result['lag'] + frame_len_samples - len(r_rx)
            if result['lag'] < -D // 4 or missing > D:
                raise ValueError('Synchronization Failed: the buffer does not contain a complete frame!')
            warnings.warn('Frame slightly truncated at the edge of the buffer: zero-padding is applied.')

        self.CoarseIdx, self.FineLag, self.CFOest = result['coarse'], result['lag'], result['cfo']
        self.Xcorr_metric, self.Xcorr_lags = result['metric'], result['lags']
        self.rho = result['rho']

        # STAGE 3: frame extraction and CFO compensation
        nn_frame = np.arange(self.FineLag, self.FineLag + frame_len_samples)
        inside = (nn_frame >= 0) & (nn_frame < len(r_rx))
        rx_frame_raw = np.zeros(frame_len_samples, dtype=complex)
        rx_frame_raw[inside] = r_rx[nn_frame[inside]]
        rx_frame_sc = rx_frame_raw * np.exp(-1j * 2 * np.pi * self.CFOest * nn_frame)

        # Noise variance: P/R = S/(S+N) on the plateau
        M_plat = np.mean(self.M_metric[result['plateau']])
        P_tot = np.mean(R_metric[result['plateau']]) / D
        n0_hat = max(0, P_tot * (1 - np.sqrt(min(M_plat, 1.0))))

        return rx_frame_sc, n0_hat

    def _findPlateaus(self, threshold, D):
        """Intervals in which the S&C metric exceeds the threshold (short gaps are ignored)."""
        above = np.where(self.M_metric > threshold)[0]
        if len(above) == 0:
            return []
        split = np.where(np.diff(above) > 2 * D)[0]
        starts = np.concatenate([[above[0]], above[split + 1]])
        ends = np.concatenate([above[split], [above[-1]]])
        return [(int(a), int(b)) for a, b in zip(starts, ends) if b - a >= D // 2]

    def _fineSync(self, r_rx, start, end):
        """
        Fine timing and CFO estimation around the plateau [start, end].
        It returns None if the preamble is not recognized.
        """
        D, Nrep = self.period, self.Nrep

        # Fractional CFO: power-weighted average of the phase over the plateau
        idx = np.arange(start, end + 1)
        idx = idx[self.M_metric[idx] > 0.5 * np.max(self.M_metric[idx])]
        CFO_frac = np.angle(np.sum(self.P_metric[idx])) / (2 * np.pi * D)

        # Portion of the buffer in which the beginning of the preamble is searched. With fading
        # channels the detected plateau can cover only a part of the actual one, hence the search
        # starts one preamble earlier. One more period is added on both sides for the metric
        # below; samples outside the buffer are zeros.
        first, last = start - (Nrep - 1) * D, end + 2 * D
        lo, hi = first - D, last + (Nrep + 2) * D
        seg = np.zeros(hi - lo, dtype=complex)
        a, b = max(lo, 0), min(hi, len(r_rx))
        seg[a - lo:b - lo] = r_rx[a:b]
        n_seg = np.arange(lo, hi)
        lags = np.arange(first, last + 1)

        ref = self.PTx[D:2 * D]                            # One period of the preamble
        ref_f = np.conj(ref[::-1])
        k_candidates = np.arange(-self.k_max, self.k_max + 1)
        best_metric, best_k = None, 0
        for k in k_candidates:
            seg_c = seg * np.exp(-1j * 2 * np.pi * (CFO_frac + k / D) * n_seg)
            c2 = np.abs(fftconvolve(seg_c, ref_f, mode='valid')) ** 2     # c2[i] -> lag lo + i
            # Non-coherent combination over the Nrep periods. The periods right before and right
            # after are subtracted, to solve the timing ambiguity of the periodic preamble.
            n_lags = len(lags)
            metric = sum(c2[(j + 1) * D:(j + 1) * D + n_lags] for j in range(Nrep))
            metric = metric - c2[:n_lags] - c2[(Nrep + 1) * D:(Nrep + 1) * D + n_lags]
            if best_metric is None or np.max(metric) > np.max(best_metric):
                best_metric, best_k = metric, k

        # Timing ambiguity check: a deep fade can cancel the correlation of the first or of the last
        # periods. The positions some periods apart are compared through shorter partial correlations.
        i_max = int(np.argmax(best_metric))
        seg_c = seg * np.exp(-1j * 2 * np.pi * (CFO_frac + best_k / D) * n_seg)
        shifted = [i for i in range(i_max % D, len(best_metric), D) if best_metric[i] > 0.2 * best_metric[i_max]]
        i_max = shifted[int(np.argmax([self._partialMetric(seg_c, i, ref) for i in shifted]))]

        # First significant path: the strongest one could arrive later. Earlier local maxima are
        # accepted within a few symbols, provided that they exceed the pulse sidelobes.
        i_first = i_max
        lo_w = max(1, i_max - (4 * self.Nc if not self.flag_no_ps else 4))
        w = np.arange(lo_w, i_max)
        if len(w) > 0:
            is_peak = (best_metric[w] >= best_metric[w - 1]) & (best_metric[w] > best_metric[w + 1])
            strong = best_metric[w] > self.first_path_th ** 2 * best_metric[i_max]
            if np.any(is_peak & strong):
                i_first = int(w[is_peak & strong][0])

        # Normalized correlation in [0, 1]
        i0 = i_max + D
        energy = np.sum(np.abs(seg[i0:i0 + Nrep * D]) ** 2) * np.sum(np.abs(ref) ** 2)
        rho = best_metric[i_max] / energy if energy > 0 else 0
        if rho < 0.05:
            return None

        lag = int(lags[i_first])
        # Plateau samples of this preamble only, used for the noise estimate
        plat = np.arange(max(lag, 0), min(lag + (Nrep - 2) * D + 1, len(self.M_metric)))
        if len(plat) == 0:
            plat = idx
        CFO = np.angle(np.sum(self.P_metric[plat])) / (2 * np.pi * D)
        # Same branch as the one selected by the search
        CFO = CFO + np.round((CFO_frac - CFO) * D) / D + best_k / D
        return {'lag': lag, 'cfo': CFO, 'rho': rho, 'metric': np.sqrt(np.maximum(best_metric, 0)),
                'lags': lags, 'plateau': plat, 'coarse': int(np.round(np.mean(plat)))}

    def _partialMetric(self, seg, i, ref, n_parts=4):
        """
        Timing metric at the position i, based on how well each period matches the preamble,
        whatever its power is. Each period is split in n_parts sub-intervals.
        """
        D, Nrep = self.period, self.Nrep
        blocks = seg[i:i + (Nrep + 2) * D].reshape(Nrep + 2, D) * np.conj(ref)
        edges = np.linspace(0, D, n_parts + 1).astype(int)[:-1]
        c2 = np.sum(np.abs(np.add.reduceat(blocks, edges, axis=1)) ** 2, axis=1)
        # Normalization by the energy of each period: a faded period counts as much as the others
        c2 = c2 / (np.sum(np.abs(blocks) ** 2, axis=1) + 1e-300)
        return np.sum(c2[1:-1]) - c2[0] - c2[-1]

    def removePreamble(self, rx_frame_sc):
        return rx_frame_sc[self.preamble_len:]

    def _generatePreamble(self):
        if self.PreambleMode == "ZC":
            zc_seq = self.generateZCPreamble(63, 5)
            self.Nb = len(zc_seq)
            self.PreambleSymbols = np.tile(zc_seq, 8)

        elif self.PreambleMode == "PN_Time":
            # Fixed seed: the transmitter and the receiver must share the same sequence
            pn_seq = np.sign(np.random.RandomState(7).randn(63))
            self.Nb = len(pn_seq)
            self.PreambleSymbols = np.tile(pn_seq, 8)

        elif self.PreambleMode == "DRS":
            drs_seq = self.generateDRS()
            self.Nb = len(drs_seq)
            self.PreambleSymbols = np.tile(drs_seq, 8)

        else:
            raise ValueError("Unsupported preamble mode")

    @staticmethod
    def truncRRC(x, a):
        x = np.asarray(x)
        pRRC = (1 - a) * np.sinc(x * (1 - a))
        pRRC += a * np.sinc(a * x + 0.25) * np.cos(np.pi * (x + 0.25))
        pRRC += a * np.sinc(a * x - 0.25) * np.cos(np.pi * (x - 0.25))
        return pRRC

    @staticmethod
    def my_conv(a, b):
        a, b = np.asarray(a).flatten(), np.asarray(b).flatten()
        Na, Nbb = len(a), len(b)
        Nfft = Na + Nbb - 1
        y_full = np.fft.ifft(np.fft.fft(a, Nfft) * np.fft.fft(b, Nfft))

        start_idx = (Nbb // 2)
        end_idx = start_idx + Na
        y = y_full[start_idx:end_idx]
        return y

    @staticmethod
    def computeSC_metric_fast(rx_mf, D):
        """
        Schmidl & Cox metric between two adjacent windows of D samples. It is normalized by
        the energies of BOTH windows, so that 0 <= M <= 1 also where the signal ends abruptly.

        OUTPUTS:
        - M : timing metric
        - P : correlation between the two windows
        - R : geometric mean of the energies of the two windows
        """
        rx_mf = np.asarray(rx_mf).flatten()

        def moving_sum(x):
            c = np.concatenate([[0], np.cumsum(x)])
            return c[D:] - c[:-D]

        P = moving_sum(np.conj(rx_mf[:-D]) * rx_mf[D:])
        E = np.maximum(moving_sum(np.abs(rx_mf) ** 2), 0)
        E1, E2 = E[:-D], E[D:]
        R = np.sqrt(E1 * E2)

        # Windows with a negligible energy (e.g., empty buffer) are ignored
        valid = np.minimum(E1, E2) > 1e-6 * np.max(E)
        M = np.zeros(len(P))
        M[valid] = np.minimum((np.abs(P[valid]) / R[valid]) ** 2, 1.0)
        return M, P, R

    @staticmethod
    def generateZCPreamble(Nzc, root):
        if math.gcd(root, Nzc) != 1:
            warnings.warn('Root index is not coprime.')

        nn = np.arange(Nzc)
        if Nzc % 2 == 0:
            zc = np.exp(-1j * np.pi * root * nn ** 2 / Nzc)
        else:
            zc = np.exp(-1j * np.pi * root * nn * (nn + 1) / Nzc)

        return zc

    @staticmethod
    def generateDRS(N_prime: int = 61):
        nn = np.arange(N_prime)
        drs_seq = np.exp(1j * 2 * np.pi * (nn**3) / N_prime)
        return drs_seq
