import numpy as np

class AFDM:
    """
    AFDM Class
    AFDM baseband transceiver implementation

    Authors: Michele Mirabella, Pasquale Di Viesti
    Last revision: 21/12/2026
    """
    def __init__(self, roll_off, L, Nc, N, Ncpp, Mc, Nsym, fs, fc, alpha_max, l_max):
        # Input parameters
        self.roll_off = roll_off
        self.L = L
        self.Nc = Nc
        self.N = N
        self.Ncpp = Ncpp
        self.Mc = Mc
        self.Nsym = Nsym
        self.fs = fs
        self.fc = fc
        self.alpha_max = alpha_max
        self.l_max = l_max

        # With N even, 2*N*l1 and N**2*l1 are integers, so that the chirp-periodic
        # prefix (CPP) reduces to a plain cyclic prefix. The receiver exploits this.
        assert self.N % 2 == 0, "The AFDM block length N must be even"

        # Derived parameters
        self.l1 = (2 * self.alpha_max + 1) / (2 * self.N)
        self.l2 = np.sqrt(2) / (4 * np.pi * self.N)
        self.n = np.arange(self.N).reshape(-1, 1)        # Nx1 vector
        self.n2 = self.n ** 2

        self.Ainv = self._IDAFTmat()
        self.Ainv_H = self.Ainv.conj().T
        self.CPPmat = self._get_A_CPP()

        # PULSE-SHAPING DEPENDENT PARAMETERS
        istrt = int(np.floor(self.L / 2))
        self.npulse = np.arange(-istrt * self.Nc, istrt * self.Nc + 1) / self.Nc
        self.tx_pulse_len = len(self.npulse)

        # TX filter samples including chirp
        self.pt = self._truncRRC(self.npulse, self.roll_off)
        self.pt = self.pt * np.exp(1j * 2 * np.pi * self.l1 * (self.npulse / self.Nc)**2)

        self.Na = int(np.floor(self.N / 2 * (1 - self.roll_off)))
        self.Nu = 2 * self.Na + 1
        self.Nsc = self.N - self.Nu

        # Suppressed carrier indexes (0-based)
        self.sc_idxs = np.arange(self.Nsc) + self.Na + 1
        self.Ntot = self.N + self.Ncpp

        # GUARD SYMBOL COMPUTATION
        half_gs = (self.l_max + 1) * (2 * self.alpha_max + 1) - 1
        self.pil_pos = self.Na  # 0-based indexing

        self.GuardStart = self.pil_pos - half_gs
        self.GuardEnd = self.pil_pos + half_gs
        self.guard_idxs = np.arange(self.GuardStart, self.GuardEnd + 1)

        # QPSK element in first quadrant
        self.x_pilot = np.sqrt(len(self.guard_idxs)) * np.exp(1j * np.pi / 4)
        self.guard_or_sc_idx = np.unique(np.concatenate((self.sc_idxs, self.guard_idxs)))

        # AFDM SYMBOL PADDING AND BLOCKS
        useful_sym_per_afdm = self.N - len(self.guard_or_sc_idx)
        r = self.Nsym % useful_sym_per_afdm

        self.Npad = 0 if r == 0 else (useful_sym_per_afdm - r)
        self.Nbl = int(np.ceil(self.Nsym / useful_sym_per_afdm))

        # MASK FOR DATA EXTRACTION
        self.dataMask = np.ones((self.N, self.Nbl), dtype=bool)
        self.dataMask[self.guard_or_sc_idx, :] = False

        # TRANSMIT SIGNAL LENGTH EVALUATION
        self.tx_len = self.Ntot * self.Nbl * self.Nc + self.tx_pulse_len - 1
        self.PTc = np.fft.fft(np.conj(self.pt), n=self.tx_len)
        self.Nc_inv = 1.0 / self.Nc

        # NOISE SCALING: ratio between the noise variance after matched filtering and
        # downsampling and the noise variance per received sample
        self.n0_gain = np.sum(np.abs(self.pt) ** 2) / self.Nc ** 2

        # RECEIVER (SIFTE + EQUALIZER) PRE-COMPUTATIONS
        self._initReceiver()

    # =========================
    # DATA GENERATION
    # =========================
    def generateFrame(self, mod_obj, input_sym):
        ci_tx = np.zeros((self.N, self.Nbl), dtype=complex)

        if self.Npad > 0:
            bits = mod_obj.generateBits_for_constellation(self.Npad)
            padSyms = mod_obj.modulate(bits)
            txSyms = np.concatenate((input_sym, padSyms))
        else:
            txSyms = input_sym

        ci_tx[self.dataMask] = txSyms
        ci_tx[self.pil_pos, :] = self.x_pilot
        return txSyms, ci_tx

    # ========================
    # TRANSMIT CHAIN
    # ========================
    def transmitChain(self, ci_tx):
        x = self.Ainv @ ci_tx
        x_cpp = self.CPPmat @ x
        xp = x_cpp.flatten(order='F')

        # Upsampling
        a_up = np.zeros(len(xp) * self.Nc, dtype=complex)
        a_up[::self.Nc] = xp

        # Pulse shaping including chirp
        Nfft = len(a_up) + self.tx_pulse_len - 1
        PT = np.fft.fft(self.pt, n=Nfft)
        txSig = np.fft.ifft(PT * np.fft.fft(a_up, n=Nfft))
        return txSig

    # ========================
    # RECEIVE CHAIN
    # ========================
    def receiveChain(self, rxSig_sync, n0_hat):
        """
        INPUTS:
        - rxSig_sync : (array) RX frame after synchronization and preamble removal
        - n0_hat     : (scalar) noise variance per received sample

        OUTPUTS:
        - rxSyms     : (array) equalized data symbols
        - ci_eq      : (matrix) equalized DAFT-domain blocks; size -> (N, Nbl)
        """
        Nfft_rx = len(rxSig_sync)
        assert Nfft_rx == self.tx_len, "RX frame length does not match the TX frame one!"

        # Matched filtering
        rxdem = np.fft.ifft(self.PTc * np.fft.fft(rxSig_sync, n=Nfft_rx))
        rx_sync = rxdem[self.tx_pulse_len - 1:]

        # Downsampling
        rx_ds = rx_sync[::self.Nc] * self.Nc_inv

        # Serial To Parallel (S/P)
        y_cp = rx_ds.reshape((self.Ntot, self.Nbl), order='F')

        # CPP removal & DAFT processing
        a_Nr = self._CPP_inv(y_cp)
        Y_DAFT = self._daft(a_Nr)

        # Channel estimation (all the blocks are processed in parallel)
        h_est, l_est, v_est = self.sifte(Y_DAFT)

        # Time-domain MMSE equalization
        x_hat = self._mmse_equalizer(a_Nr, h_est, l_est, v_est, n0_hat * self.n0_gain)

        ci_eq = self._daft(x_hat)
        rxSyms = ci_eq[self.dataMask]

        # Noise information for the LLRs: error variance of each symbol (lower bound, due to the
        # thermal noise only) and block it belongs to
        n0_eq = n0_hat * self.n0_gain
        var_blk = n0_eq / (np.sum(np.abs(h_est) ** 2, axis=0) + n0_eq + 1e-30)
        self.noise_group = np.nonzero(self.dataMask)[1]
        self.noise_var = var_blk[self.noise_group]

        if self.Npad > 0:
            rxSyms = rxSyms[:-self.Npad]
            self.noise_var, self.noise_group = self.noise_var[:-self.Npad], self.noise_group[:-self.Npad]

        return rxSyms, ci_eq

    # -----------------------------------------------------------------
    def sifte(self, Y, max_paths=8, n_refine=4):
        """
        SIFTE channel estimator, processing all the AFDM blocks in parallel.

        At each iteration the strongest pilot echo of every block is detected, its delay
        and Doppler are estimated on a fractional grid, its gain is computed and its
        contribution is cancelled from the residual.

        A chirp turns a delay of d chips into a shift of q*d bins, so that delay and
        Doppler are strongly coupled: they have to be searched JOINTLY. The candidate
        responses depend only on the pilot, hence the search is a pre-computed table
        look-up. All the parameters are finally polished by a few Gauss-Newton steps.

        INPUTS:
        - Y : (matrix) DAFT-domain received blocks; size -> (N, Nbl) or (N,)
        - max_paths : (scalar) maximum number of echoes per block
        - n_refine  : (scalar) number of Gauss-Newton steps after each detection

        OUTPUTS (size -> (K, Nbl), zero gain = unused entry):
        - h_est : complex gains
        - l_est : delays [chips]
        - v_est : Doppler shifts normalized to the subcarrier spacing
        """
        Y = Y.reshape(self.N, -1)
        B = Y.shape[1]
        Yp = Y[self._obs_idx, :] / self.x_pilot          # Pilot observation region
        W = self._half_win

        H = np.zeros((max_paths, B), dtype=complex)
        D = np.zeros((max_paths, B))
        V = np.zeros((max_paths, B))
        res = Yp.copy()
        threshold = 10 * np.median(np.abs(Yp) ** 2, axis=0)
        active = np.arange(B)

        for it in range(max_paths):
            # Step 1) Peak detection
            power = np.abs(res[:, active]) ** 2
            idx = np.argmax(power, axis=0)
            peak = power[idx, np.arange(len(active))]
            if it > 0:
                # Echoes weaker than 3% of the strongest one are not worth cancelling
                threshold_it = np.maximum(threshold[active], (0.03 * np.max(np.abs(H[:, active]), axis=0)) ** 2)
            else:
                threshold_it = threshold[active]
            keep = peak >= threshold_it
            active, idx = active[keep], idx[keep]
            if len(active) == 0:
                break

            # Step 2) Joint delay-Doppler search around the peak
            padded = np.pad(res[:, active] * np.conj(self._phase_l2[self._obs_idx])[:, None], ((W, W), (0, 0)))
            yw = padded[idx[:, None] + np.arange(2 * W + 1)[None, :], np.arange(len(active))[:, None]]
            rows = self._row0[idx][:, None] + np.arange(self._n_ridge)[None, :]
            score = np.zeros((len(active), self._n_ridge * len(self._mu)))
            for i_sel in np.unique(idx):                  # Blocks sharing the same peak bin
                sel = idx == i_sel
                score[sel] = np.abs(np.conj(yw[sel]) @ self._tab[rows[sel][0]].reshape(-1, 2 * W + 1).T) ** 2
            best = np.argmax(score, axis=1)
            j, i_mu = np.divmod(best, len(self._mu))
            D[it, active] = self._d_grid[rows[np.arange(len(active)), j]]
            V[it, active] = self._mu[i_mu] + (j - self._n_ridge // 2) / 3

            # Step 3) Refinement of all the echoes found so far, gains included
            K = it + 1
            H[:K, active], D[:K, active], V[:K, active], res[:, active] = self._refine(
                Yp[:, active], D[:K, active], V[:K, active], n_refine)

        H[np.abs(H) <= 0.03 * np.max(np.abs(H), axis=0, keepdims=True)] = 0
        used = np.any(H != 0, axis=1)
        if not np.any(used):
            used[0] = True
        return H[used], D[used], V[used]

    # -----------------------------------------------------------------
    def _refine(self, y, d, v, n_iter):
        """
        Gauss-Newton refinement of delays and Doppler shifts; at each step the complex
        gains are the least-squares ones. Input/output sizes: y (No, A), d and v (K, A).
        """
        K, A = d.shape
        yb = y.T[:, :, None]                               # (A, No, 1)

        def fit(P):
            PH = np.conj(np.swapaxes(P, 1, 2))
            R = PH @ P
            # Diagonal loading keeps the gains bounded when two echoes almost coincide
            h = np.linalg.solve(R + 1e-4 * np.eye(K), PH @ yb)
            return h, yb - P @ h

        P, Pd, Pv = self._pilot_response(d, v)
        h, r = fit(P)
        cost = np.sum(np.abs(r) ** 2, axis=(1, 2))
        for _ in range(n_iter):
            J = np.concatenate([P, 1j * P, Pd * np.swapaxes(h, 1, 2), Pv * np.swapaxes(h, 1, 2)], axis=2)
            JH = np.conj(np.swapaxes(J, 1, 2))
            R = np.real(JH @ J)
            diag = np.einsum('aii->ai', R)
            R = R + (1e-3 * diag + 1e-12)[:, :, None] * np.eye(4 * K)
            step = np.linalg.solve(R, np.real(JH @ r))[:, 2 * K:, 0]
            d_new = np.clip(d + np.clip(step[:, :K].T, -0.05, 0.05), -0.6, self.l_max + 0.6)
            v_new = np.clip(v + np.clip(step[:, K:].T, -0.5, 0.5), -self.alpha_max - 1, self.alpha_max + 1)
            P2, Pd2, Pv2 = self._pilot_response(d_new, v_new)
            h2, r2 = fit(P2)
            cost2 = np.sum(np.abs(r2) ** 2, axis=(1, 2))
            ok = cost2 < cost                              # Accept only the improving steps
            if not np.any(ok):
                break
            gain = np.max((cost[ok] - cost2[ok]) / cost[ok])
            d, v = np.where(ok, d_new, d), np.where(ok, v_new, v)
            P[ok], Pd[ok], Pv[ok], h[ok], r[ok], cost[ok] = P2[ok], Pd2[ok], Pv2[ok], h2[ok], r2[ok], cost2[ok]
            if gain < 1e-3:
                break
        return h[:, :, 0].T, d, v, r[:, :, 0].T

    def _pilot_response(self, d, v):
        """Pilot response in the observation region and its derivatives; size -> (A, No, K)."""
        K, A = d.shape
        G, Gd = self._delay_response(d.reshape(-1), derivative=True)
        S = np.fft.ifft(self._probe_f[:, None] * np.concatenate([G, Gd], axis=1), axis=0)
        dop = self._chirp_l1[:, None] * np.exp(2j * np.pi / self.N * self._n_dop[:, None] * v.reshape(1, -1))
        x, xd = S[:, :K * A] * dop, S[:, K * A:] * dop
        xv = x * (2j * np.pi / self.N * self._n_dop[:, None])
        X = np.fft.fft(np.concatenate([x, xd, xv], axis=1), axis=0)[self._obs_idx, :]
        X = X * self._phase_l2[self._obs_idx, None] / np.sqrt(self.N)
        X = X.reshape(len(self._obs_idx), 3, K, A).transpose(1, 3, 0, 2)
        return X[0].copy(), X[1].copy(), X[2].copy()

    # -----------------------------------------------------------------
    def _mmse_equalizer(self, y, h, l, v, n0, tol=1e-5, max_iter=200):
        """
        Time-domain MMSE equalizer, x = (H^H H + n0 I)^-1 H^H y, for all the blocks.
        H is never built: products by H and H^H are computed through FFTs and the linear
        system is solved by the conjugate gradient (CG) method.
        """
        K, B = h.shape
        G = self._delay_response(l.reshape(-1)).reshape(self.N, K, B)
        dop = h[None, :, :] * np.exp(2j * np.pi / self.N * self._n_dop[:, None, None] * v[None, :, :])

        # Blocks without any detected echo are left untouched (identity channel)
        empty = np.all(h == 0, axis=0)
        G[:, 0, empty] = 1
        dop[:, 0, empty] = 1
        G_H, dop_H = np.conj(G), np.conj(dop)

        def apply_H(x):
            return np.sum(dop * np.fft.ifft(G * np.fft.fft(x, axis=0)[:, None, :], axis=0), axis=1)

        def apply_HH(z):
            return np.fft.ifft(np.sum(G_H * np.fft.fft(dop_H * z[:, None, :], axis=0), axis=1), axis=0)

        reg = np.maximum(n0, 1e-6 * np.sum(np.abs(h) ** 2, axis=0) + 1e-30)
        b = apply_HH(y)
        x = np.zeros_like(b)
        r = b.copy()
        p = r.copy()
        rs = np.sum(np.abs(r) ** 2, axis=0)
        stop = (tol ** 2) * np.maximum(rs, 1e-300)
        for _ in range(max_iter):
            run = rs > stop
            if not np.any(run):
                break
            Ap = apply_HH(apply_H(p)) + reg * p
            den = np.real(np.sum(np.conj(p) * Ap, axis=0))
            step = np.where(run, rs / np.where(den > 0, den, 1), 0)
            x += step * p
            r -= step * Ap
            rs_new = np.sum(np.abs(r) ** 2, axis=0)
            p = np.where(run, r + (rs_new / np.maximum(rs, 1e-300)) * p, p)
            rs = np.where(run, rs_new, rs)
        return x

    # ---------------------------------------------------------------------
    # PRIVATE METHODS
    def _truncRRC(self, x, a):
        pRRC = (1 - a) * np.sinc(x * (1 - a))
        pRRC += a * np.sinc(a * x + 0.25) * np.cos(np.pi * (x + 0.25))
        pRRC += a * np.sinc(a * x - 0.25) * np.cos(np.pi * (x - 0.25))
        return pRRC

    def _get_A_CPP(self):
        G_CPP_T = np.hstack([np.zeros((self.Ncpp, self.N - self.Ncpp)), np.eye(self.Ncpp)])
        k = np.arange(self.Ncpp)
        omega_diag = np.exp(-1j * 2 * np.pi * self.l1 * (self.N**2 - 2 * self.N * (self.Ncpp - k)))
        Omega = np.diag(omega_diag)
        return np.vstack([Omega @ G_CPP_T, np.eye(self.N)])

    def _IDAFTmat(self):
        Lambda_neg_l1 = np.diag(np.exp(-1j * 2 * np.pi * (-self.l1) * self.n2.flatten()))
        F_conj_T = np.fft.fft(np.eye(self.N)).conj().T / np.sqrt(self.N)
        Lambda_neg_l2 = np.diag(np.exp(-1j * 2 * np.pi * (-self.l2) * self.n2.flatten()))
        return Lambda_neg_l1 @ F_conj_T @ Lambda_neg_l2

    def _initReceiver(self):
        """Pre-computes all the receiver quantities that do not depend on the data."""
        N = self.N
        n = np.arange(N)
        self.q = 2 * self.alpha_max + 1

        # The FFT window is advanced by some chips, so that the precursors of the pulse
        # (and small negative timing offsets) fall inside the CPP. The samples are then
        # rotated back in place: only the time axis of the Doppler terms changes.
        self.win_adv = max(0, min(4, self.Ncpp - self.l_max - 4))
        self._n_dop = np.where(n < N - self.win_adv, n, n - N)

        self._chirp_l1 = np.exp(-2j * np.pi * self.l1 * n ** 2)
        self._phase_l2 = np.exp(-2j * np.pi * self.l2 * n ** 2)

        # Pilot observation region: shifts v - q*d of the pilot, d in [0, l_max], |v| <= alpha_max
        loc = np.arange(-self.q * self.l_max - self.alpha_max, self.alpha_max + 1)
        self._obs_idx = np.mod(self.pil_pos + loc, N)
        self._probe_f = np.fft.fft(self.Ainv[:, self.pil_pos])

        # Search grid. An echo peaking on the shift L satisfies v = L + mu + q*d, |mu| <= 0.5:
        # d takes the values (j - 3*L) / (3*q), so that v = mu + j/3 whatever L is.
        jmax = 3 * self.alpha_max + 1
        self._n_ridge = 2 * jmax + 1
        self._mu = np.array([-0.5, -0.25, 0.0, 0.25, 0.5])
        i_first, i_last = -3 * loc[-1] - jmax, -3 * loc[0] + jmax
        self._d_grid = np.arange(i_first, i_last + 1) / (3 * self.q)
        self._row0 = -3 * loc - jmax - i_first             # First grid row for each peak bin

        # Table of the candidate responses around the peak; size -> (delays, mu, 2*half_win + 1)
        self._half_win = self.q // 2 + 1
        off = np.arange(-self._half_win, self._half_win + 1)
        S = np.fft.ifft(self._probe_f[:, None] * self._delay_response(self._d_grid), axis=0) * self._chirp_l1[:, None]
        self._tab = np.zeros((len(self._d_grid), len(self._mu), len(off)), dtype=complex)
        for i, d in enumerate(self._d_grid):
            u = self.pil_pos + off[None, :] - self._mu[:, None] - self.q * d
            E = np.exp(-2j * np.pi / N * u[:, :, None] * self._n_dop)
            self._tab[i] = E @ S[:, i] / np.sqrt(N)

    def _delay_response(self, d, derivative=False):
        """
        Frequency response, over the N DFT bins, of a delay of d chips (d can be fractional).
        It is the Nyquist (raised cosine) pulse spectrum folded at chip rate: with respect to
        a pure phase ramp, it also describes the aliasing in the roll-off region.
        If required, the derivative with respect to d is also returned.
        """
        d = np.asarray(d, dtype=float).reshape(1, -1)
        f = np.fft.fftfreq(self.N)[:, None]
        G = np.zeros((self.N, d.shape[1]), dtype=complex)
        Gd = np.zeros_like(G)
        for k in (-1, 0, 1):
            term = self._raisedCosine(f + k, self.roll_off) * np.exp(-2j * np.pi * (f + k) * d)
            G += term
            Gd += -2j * np.pi * (f + k) * term
        return (G, Gd) if derivative else G

    @staticmethod
    def _raisedCosine(f, a):
        """Raised cosine spectrum (unit symbol period)."""
        f = np.abs(f)
        if a == 0:
            return (f < 0.5) + 0.5 * (f == 0.5)
        x = np.clip((f - (1 - a) / 2) / a, 0, 1)
        return 0.5 * (1 + np.cos(np.pi * x))

    def _daft(self, x):
        """DAFT along the columns of x (it is equivalent to Ainv^H @ x)."""
        X = np.fft.fft(self._chirp_l1[:, None] * x, axis=0) / np.sqrt(self.N)
        return self._phase_l2[:, None] * X

    def _CPP_inv(self, y):
        start = self.Ncpp - self.win_adv
        return np.roll(y[start:start + self.N, :], -self.win_adv, axis=0)
