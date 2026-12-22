# DFT coefficient-based estimator (DFTE)
#
# Author: Michele Mirabella
# Last revision: 21/12/2026

import numpy as np
import time
from dataclasses import dataclass


@dataclass
class AlgSettings:
    """Algorithm parameter settings."""
    M: int
    N: int
    M0: int
    N0: int
    Lm: int
    Ln: int
    th: float
    Vm0: np.ndarray
    Vn0: np.ndarray
    scale: float
    m: np.ndarray
    n: np.ndarray

    @classmethod
    def set_params(cls, Nrow: int, Ncol: int, Lrow: int, Lcol: int, th:float):
        M, N = Nrow, Ncol
        M0, N0 = int(M * Lrow), int(N * Lcol)

        m_vec = np.arange(M)
        n_vec = np.arange(N)

        seq_m = np.arange(-M0 // 2, M0 // 2)
        seq_n = np.arange(-N0 // 2, N0 // 2)

        return cls(
            M=M, N=N, M0=M0, N0=N0,
            Lm=Lrow, Ln=Lcol,
            Vm0=seq_m / M0,
            Vn0=seq_n / N0,
            th=th, scale=2.0,
            m=m_vec, n=n_vec
        )


@dataclass
class OutputInfo:
    """Output of the estimation algorithm."""
    fm: np.ndarray
    fn: np.ndarray
    A: np.ndarray
    time: float
    Y: np.ndarray


def _logic_diric(df: np.ndarray, K: int) -> np.ndarray:
    arg = 1j * 2 * np.pi * df
    with np.errstate(divide='ignore', invalid='ignore'):
        denom = np.exp(arg) - 1
        num = np.exp(arg * K) - 1
        D = (1.0 / K) * num / denom
        D[np.abs(denom) < 1e-10] = 1.0     # Limit for df -> 0 (and for any integer df)
    return D


class DFTEstimator:
    def __init__(self, settings: AlgSettings):
        """Initialize the estimator with its settings."""
        self.settings = settings

    def sfft(self, H):
        """
        2D Symplectic Fast Fourier Transform.
        """
        Y = np.fft.ifft(H, n=self.settings.M0, axis=0)
        Y = np.fft.fft(Y, n=self.settings.N0, axis=1)
        Y = np.fft.fftshift(Y, axes=1)
        Y = np.fft.ifftshift(Y, axes=0)
        return Y * (self.settings.Lm / self.settings.N)


    def estimate(self, Htf_hat: np.ndarray) -> OutputInfo:
        t_start = time.perf_counter()

        S = self.settings
        fact = 1.0 / (S.M * S.N)

        # --- Initialize spectrum ---
        Y = self.sfft(Htf_hat)

        Yres = Y.copy()
        Hres = Htf_hat.copy()

        fm_list, fn_list, a_list = [], [], []
        khat, flag_continue, en_th = 0, True, 0.0

        while flag_continue and khat < 15:
            # Step 1) Peak Detection
            idx_flat = np.argmax(np.abs(Yres))
            rho_d, rho_r = np.unravel_index(idx_flat, Yres.shape)
            A_peak = Yres[rho_d, rho_r]

            if khat > 0:
                if np.abs(A_peak) < en_th:
                    flag_continue = False
                else:
                    khat += 1
            else:
                khat += 1
                en_th = np.abs(A_peak) * S.th

            if flag_continue:
                # Coarse init
                Fd, Fr = S.Vm0[rho_d], S.Vn0[rho_r]

                # Step 2) Refinement
                Xvl, Xvm, Xrl, Xrm, Xft = self._get_dft_coeff(Yres, rho_d, rho_r)

                delta_v = np.arctan(np.tan(np.pi / S.M0) * np.real((Xvl - Xvm) / (2 * Xft - Xvl - Xvm))) / (
                            np.pi / S.M0)
                delta_r = np.arctan(np.tan(np.pi / S.N0) * np.real((Xrl - Xrm) / (2 * Xft - Xrl - Xrm))) / (
                            np.pi / S.N0)

                Fdc, Frc = Fd + delta_v / S.M0, Fr + delta_r / S.N0

                theta_d = {'one': Fdc - 1 / (S.scale * 2 * S.M0), 'two': Fdc, 'three': Fdc + 1 / (S.scale * 2 * S.M0)}
                theta_r = {'one': Frc - 1 / (S.scale * 2 * S.N0), 'two': Frc, 'three': Frc + 1 / (S.scale * 2 * S.N0)}

                # c) Spectral Samples
                Pd, Pr = self._get_spectral_samples_inv(Hres, theta_d, theta_r)

                # d) Parabolic Fitter
                fm_est, fn_est = self._parabolic_fitter(theta_d, theta_r, Pd, Pr)

                # e) Computation of A with orthogonal projection
                v_m_proj = np.exp(1j * 2 * np.pi * fm_est * S.m)
                v_n_proj = np.exp(-1j * 2 * np.pi * fn_est * S.n)
                a_est = fact * (v_m_proj @ Hres @ v_n_proj)

                fm_list.append(fm_est)
                fn_list.append(fn_est)
                a_list.append(a_est)

                # Step 3) Cancellation
                # H-domain cancellation
                m_vec_col = S.m.reshape(-1, 1)
                n_vec_row = S.n.reshape(1, -1)
                Hres -= a_est * np.exp(-1j * 2 * np.pi * fm_est * m_vec_col) * np.exp(
                    1j * 2 * np.pi * fn_est * n_vec_row)

                # Y-domain cancellation
                diric_m = _logic_diric(S.Vm0 - fm_est, S.M)
                diric_n = _logic_diric(S.Vn0 - fn_est, S.N)
                Yres -= a_est * np.outer(diric_m, diric_n.conj())

        return OutputInfo(
            fm=np.array(fm_list),
            fn=np.array(fn_list),
            A=np.array(a_list),
            time=time.perf_counter() - t_start,
            Y=Y
        )

    def _get_dft_coeff(self, Y: np.ndarray, d: int, r: int):
        S = self.settings
        idx_d = np.mod([d - 1, d, d + 1], S.M0)
        idx_r = np.mod([r - 1, r, r + 1], S.N0)
        return Y[idx_d[0], r], Y[idx_d[2], r], Y[d, idx_r[0]], Y[d, idx_r[2]], Y[d, r]

    def _get_spectral_samples_inv(self, H: np.ndarray, th_m: dict, th_n: dict):
        S = self.settings
        m_c, n_r = S.m.reshape(-1, 1), S.n.reshape(1, -1)

        # Segni invertiti nelle proiezioni
        v_m = [np.exp(1j * 2 * np.pi * th_m[k] * m_c) for k in ['one', 'two', 'three']]
        v_n = [np.exp(-1j * 2 * np.pi * th_n[k] * n_r).T for k in ['one', 'two', 'three']]

        H_m = [(v.T @ H) for v in v_m]

        Pd = {
            'one': np.abs(H_m[0] @ v_n[1])[0, 0],
            'two': np.abs(H_m[1] @ v_n[1])[0, 0],
            'three': np.abs(H_m[2] @ v_n[1])[0, 0]
        }
        Pr = {
            'one': np.abs(H_m[1] @ v_n[0])[0, 0],
            'two': Pd['two'],
            'three': np.abs(H_m[1] @ v_n[2])[0, 0]
        }
        return Pd, Pr

    @staticmethod
    def _parabolic_fitter(d: dict, r: dict, Pd: dict, Pr: dict):
        def fit(p, val):
            num = p['three'] ** 2 * (val['one'] - val['two']) + \
                  p['two'] ** 2 * (val['three'] - val['one']) + \
                  p['one'] ** 2 * (val['two'] - val['three'])
            den = p['three'] * (val['one'] - val['two']) + \
                  p['two'] * (val['three'] - val['one']) + \
                  p['one'] * (val['two'] - val['three'])
            # Flat triplet: the vertex is undefined, keep the central point
            return 0.5 * num / den if abs(den) > 1e-300 else val['two']

        return fit(d, Pd), fit(r, Pr)
