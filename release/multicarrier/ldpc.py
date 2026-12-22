import numpy as np
from scipy.sparse import csr_matrix


class LDPCCode:
    """
    CLASS FOR LOW-DENSITY PARITY CHECK (LDPC) CODES
    Implements Wi-Fi (IEEE 802.11) standard QC-LDPC codes
    Supports block lengths N = 648, 1296, 1944 and rates 1/2, 2/3, 3/4, 5/6

    Author: Michele Mirabella, Pasquale Di Viesti
    """
    def __init__(self, block_length, rate):
        # Constructor: initializes the matrix based on Wi-Fi standards
        self.N = block_length
        self.H = None
        self.K = None
        self.M = None
        self.max_col_weight = None
        self.max_row_weight = None
        self.col_weight_vec = None
        self.row_weight_vec = None
        self.col_mat = None
        self.row_mat = None
        self.Z = None

        self.load_parity_check_matrix(block_length, rate)

        # Edges of the Tanner graph, for the decoder
        deg = self.max_row_weight
        weight = np.asarray(self.row_weight_vec).astype(int)
        self._used = np.arange(deg)[None, :] < weight[:, None]
        self._idx = np.where(self._used, self.row_mat, 0)
        edges = np.flatnonzero(self._used)
        self._to_bits = csr_matrix((np.ones(len(edges)), (self._idx.reshape(-1)[edges], edges)),
                                   shape=(self.N, self.M * deg))
        self._H = csr_matrix(self.H)

    def encode_bits(self, info_bits):
        """
        Encoding using back-substitution
        Optimized for dual-diagonal (staircase) PCM structure
        Supported input: info_bits matrix of size [K x Nbl]
        """
        info_bits = np.asarray(info_bits)
        if info_bits.ndim == 1:
            info_bits = info_bits.reshape(-1, 1)

        Nbl = info_bits.shape[1]

        # Initialize codeword matrix [N x Nbl]
        codeword = np.zeros((self.N, Nbl), dtype=int)
        codeword[:self.K, :] = info_bits

        # Initialize parity matrix [M x Nbl]
        parity = np.zeros((self.M, Nbl), dtype=int)

        for i_row in range(self.M):
            row_nodes = self.row_mat[i_row, :]
            # Keep the valid nodes belonging to the systematic part (< K)
            mask = (row_nodes >= 0) & (row_nodes < self.K)
            valid_nodes = row_nodes[mask]
            if len(valid_nodes) > 0:
                selected = codeword[valid_nodes, :]
                parity[i_row, :] = np.sum(selected, axis=0)

        parity = parity % 2

        for i in range(self.Z):
            codeword[self.K + i, :] = np.sum(parity[i::self.Z, :], axis=0) % 2

        for i_row in range(self.M):
            for i_col in range(self.max_row_weight):
                curr_col = self.row_mat[i_row, i_col]
                if self.K <= curr_col < (self.K + self.Z):
                    parity[i_row, :] = (parity[i_row, :] + codeword[curr_col, :]) % 2

        for c in range(self.K + self.Z, self.N, self.Z):
            codeword[c : c + self.Z, :] = parity[c - self.K - self.Z : c - self.K, :]
            parity[c - self.K : c + self.Z - self.K, :] = (
                parity[c - self.K - self.Z : c - self.K, :] + parity[c - self.K : c + self.Z - self.K, :]
            ) % 2

        return codeword

    @staticmethod
    def _leave_one_out(x, op, neutral):
        """Combines, for each edge, all the other edges of the same check node (axis 1)."""
        left, right = np.full_like(x, neutral), np.full_like(x, neutral)
        for a in range(1, x.shape[1]):
            left[:, a] = op(left[:, a - 1], x[:, a - 1])
            right[:, -a - 1] = op(right[:, -a], x[:, -a])
        return op(left, right)

    def decode_llr(self, input_llr, max_iter, min_sum):
        """
        Iterative message passing decoder (flooding schedule), all the codewords in parallel.
        The decoding of a codeword stops as soon as its parity checks are satisfied.

        INPUTS:
        - input_llr : (matrix) channel LLRs; size -> (N, number of codewords)
        - max_iter  : (scalar) maximum number of iterations
        - min_sum   : (bool) True: min-sum algorithm; False: sum-product algorithm

        OUTPUTS:
        - bits   : (matrix) decoded bits, same size as input_llr
        - failed : (scalar) number of codewords whose parity checks are not satisfied
        """
        llr = np.asarray(input_llr, dtype=float)
        total = llr.copy()
        run = np.arange(llr.shape[1])                  # Codewords not decoded yet
        used = self._used[:, :, None]
        eta = np.zeros(self._idx.shape + (len(run),))
        for _ in range(max_iter):
            msg = np.clip(total[:, run][self._idx] - eta, -20, 20)
            if min_sum:
                mag = self._leave_one_out(np.where(used, np.abs(msg), 100.0), np.minimum, 100.0)
                eta = mag * self._leave_one_out(np.where(used, np.sign(msg), 1.0), np.multiply, 1.0) * used
            else:
                val = self._leave_one_out(np.where(used, np.tanh(msg / 2), 1.0), np.multiply, 1.0)
                eta = 2 * np.arctanh(np.clip(val, -0.999999, 0.999999)) * used
            total[:, run] = llr[:, run] + self._to_bits @ eta.reshape(-1, len(run))
            wrong = np.any((self._H @ (total[:, run] < 0).astype(int)) % 2, axis=0)
            run, eta = run[wrong], eta[:, :, wrong]
            if len(run) == 0:
                break
        return (total < 0).astype(int), len(run)

    def efficient_pcm(self):
        """ Pre-computes connection matrices for faster decoding """
        self.col_weight_vec = np.sum(self.H, axis=0)
        self.row_weight_vec = np.sum(self.H, axis=1)
        self.max_col_weight = int(np.max(self.col_weight_vec))
        self.max_row_weight = int(np.max(self.row_weight_vec))

        # Initialize to -1 (to indicate no connection)
        self.col_mat = np.full((self.N, self.max_col_weight), -1, dtype=int)
        self.row_mat = np.full((self.M, self.max_row_weight), -1, dtype=int)

        for i_row in range(self.M):
            idx = 0
            for i_col in range(self.N):
                if self.H[i_row, i_col]:
                    self.row_mat[i_row, idx] = i_col
                    idx += 1

        for i_col in range(self.N):
            idx = 0
            for i_row in range(self.M):
                if self.H[i_row, i_col]:
                    self.col_mat[i_col, idx] = i_row
                    idx += 1

    def lifted_ldpc(self, baseH, Z):
        """ Expands base matrix using lifting factor Z """
        baseH = np.asarray(baseH)
        self.N = Z * baseH.shape[1]
        self.M = Z * baseH.shape[0]
        self.K = self.N - self.M
        self.H = np.zeros((self.M, self.N), dtype=int)

        for r in range(baseH.shape[0]):
            for c in range(baseH.shape[1]):
                shift = baseH[r, c]
                if shift != -1:
                    eyeZ = np.eye(Z, dtype=int)
                    # Cyclic shift of the columns
                    shifted_eye = np.roll(eyeZ, shift, axis=1)
                    self.H[r*Z:(r+1)*Z, c*Z:(c+1)*Z] = shifted_eye

        self.efficient_pcm()

    def load_parity_check_matrix(self, block_length, rate):
        # Tolerance for the floating-point comparison of the code rates (e.g., 2/3)
        if block_length == 648:
            self.Z = 27
            if abs(rate - 1/2) < 1e-3:
                baseH = [[0, -1, -1, -1, 0, 0, -1, -1, 0, -1, -1, 0, 1, 0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
                         [22, 0, -1, -1, 17, -1, 0, 0, 12, -1, -1, -1, -1, 0, 0, -1, -1, -1, -1, -1, -1, -1, -1, -1],
                         [6, -1, 0, -1, 10, -1, -1, -1, 24, -1, 0, -1, -1, -1, 0, 0, -1, -1, -1, -1, -1, -1, -1, -1],
                         [2, -1, -1, 0, 20, -1, -1, -1, 25, 0, -1, -1, -1, -1, -1, 0, 0, -1, -1, -1, -1, -1, -1, -1],
                         [23, -1, -1, -1, 3, -1, -1, -1, 0, -1, 9, 11, -1, -1, -1, -1, 0, 0, -1, -1, -1, -1, -1, -1],
                         [24, -1, 23, 1, 17, -1, 3, -1, 10, -1, -1, -1, -1, -1, -1, -1, -1, 0, 0, -1, -1, -1, -1, -1],
                         [25, -1, -1, -1, 8, -1, -1, -1, 7, 18, -1, -1, 0, -1, -1, -1, -1, -1, 0, 0, -1, -1, -1, -1],
                         [13, 24, -1, -1, 0, -1, 8, -1, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 0, -1, -1, -1],
                         [7, 20, -1, 16, 22, 10, -1, -1, 23, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 0, -1, -1],
                         [11, -1, -1, -1, 19, -1, -1, -1, 13, -1, 3, 17, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 0, -1],
                         [25, -1, 8, -1, 23, 18, -1, 14, 9, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 0],
                         [3, -1, -1, -1, 16, -1, -1, 2, 25, 5, -1, -1, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0]]
            elif abs(rate - 2/3) < 1e-3:
                baseH = [[25, 26, 14, -1, 20, -1, 2, -1, 4, -1, -1, 8, -1, 16, -1, 18, 1, 0, -1, -1, -1, -1, -1, -1],
                         [10, 9, 15, 11, -1, 0, -1, 1, -1, -1, 18, -1, 8, -1, 10, -1, -1, 0, 0, -1, -1, -1, -1, -1],
                         [16, 2, 20, 26, 21, -1, 6, -1, 1, 26, -1, 7, -1, -1, -1, -1, -1, -1, 0, 0, -1, -1, -1, -1],
                         [10, 13, 5, 0, -1, 3, -1, 7, -1, -1, 26, -1, -1, 13, -1, 16, -1, -1, -1, 0, 0, -1, -1, -1],
                         [23, 14, 24, -1, 12, -1, 19, -1, 17, -1, -1, -1, 20, -1, 21, -1, 0, -1, -1, -1, 0, 0, -1, -1],
                         [6, 22, 9, 20, -1, 25, -1, 17, -1, 8, -1, 14, -1, 18, -1, -1, -1, -1, -1, -1, -1, 0, 0, -1],
                         [14, 23, 21, 11, 20, -1, 24, -1, 18, -1, 19, -1, -1, -1, -1, 22, -1, -1, -1, -1, -1, -1, 0, 0],
                         [17, 11, 11, 20, -1, 21, -1, 26, -1, 3, -1, -1, 18, -1, 26, -1, 1, -1, -1, -1, -1, -1, -1, 0]]
            elif abs(rate - 3/4) < 1e-3:
                baseH = [[16, 17, 22, 24, 9, 3, 14, -1, 4, 2, 7, -1, 26, -1, 2, -1, 21, -1, 1, 0, -1, -1, -1, -1],
                         [25, 12, 12, 3, 3, 26, 6, 21, -1, 15, 22, -1, 15, -1, 4, -1, -1, 16, -1, 0, 0, -1, -1, -1],
                         [25, 18, 26, 16, 22, 23, 9, -1, 0, -1, 4, -1, 4, -1, 8, 23, 11, -1, -1, -1, 0, 0, -1, -1],
                         [9, 7, 0, 1, 17, -1, -1, 7, 3, -1, 3, 23, -1, 16, -1, -1, 21, -1, 0, -1, -1, 0, 0, -1],
                         [24, 5, 26, 7, 1, -1, -1, 15, 24, 15, -1, 8, -1, 13, -1, 13, -1, 11, -1, -1, -1, -1, 0, 0],
                         [2, 2, 19, 14, 24, 1, 15, 19, -1, 21, -1, 2, -1, 24, -1, 3, -1, 2, 1, -1, -1, -1, -1, 0]]
            elif abs(rate - 5/6) < 1e-3:
                baseH = [[17, 13, 8, 21, 9, 3, 18, 12, 10, 0, 4, 15, 19, 2, 5, 10, 26, 19, 13, 13, 1, 0, -1, -1],
                         [3, 12, 11, 14, 11, 25, 5, 18, 0, 9, 2, 26, 26, 10, 24, 7, 14, 20, 4, 2, -1, 0, 0, -1],
                         [22, 16, 4, 3, 10, 21, 12, 5, 21, 14, 19, 5, -1, 8, 5, 18, 11, 5, 5, 15, 0, -1, 0, 0],
                         [7, 7, 14, 14, 4, 16, 16, 24, 24, 10, 1, 7, 15, 6, 10, 26, 8, 18, 21, 14, 1, -1, -1, 0]]
            else:
                raise ValueError("Unsupported rate for block length of 648")

        elif block_length == 1296:
            self.Z = 54
            if abs(rate - 1/2) < 1e-3:
                baseH = [[40, -1, -1, -1, 22, -1, 49, 23, 43, -1, -1, -1, 1, 0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
                         [50, 1, -1, -1, 48, 35, -1, -1, 13, -1, 30, -1, -1, 0, 0, -1, -1, -1, -1, -1, -1, -1, -1, -1],
                         [39, 50, -1, -1, 4, -1, 2, -1, -1, -1, -1, 49, -1, -1, 0, 0, -1, -1, -1, -1, -1, -1, -1, -1],
                         [33, -1, -1, 38, 37, -1, -1, 4, 1, -1, -1, -1, -1, -1, -1, 0, 0, -1, -1, -1, -1, -1, -1, -1],
                         [45, -1, -1, -1, 0, 22, -1, -1, 20, 42, -1, -1, -1, -1, -1, -1, 0, 0, -1, -1, -1, -1, -1, -1],
                         [51, -1, -1, 48, 35, -1, -1, -1, 44, -1, 18, -1, -1, -1, -1, -1, -1, 0, 0, -1, -1, -1, -1, -1],
                         [47, 11, -1, -1, -1, 17, -1, -1, 51, -1, -1, -1, 0, -1, -1, -1, -1, -1, 0, 0, -1, -1, -1, -1],
                         [5, -1, 25, -1, 6, -1, 45, -1, 13, 40, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 0, -1, -1, -1],
                         [33, -1, -1, 34, 24, -1, -1, -1, 23, -1, -1, 46, -1, -1, -1, -1, -1, -1, -1, -1, 0, 0, -1, -1],
                         [1, -1, 27, -1, 1, -1, -1, -1, 38, -1, 44, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 0, -1],
                         [-1, 18, -1, -1, 23, -1, -1, 8, 0, 35, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 0],
                         [49, -1, 17, -1, 30, -1, -1, -1, 34, -1, -1, 19, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0]]
            elif abs(rate - 2/3) < 1e-3:
                baseH = [[39, 31, 22, 43, -1, 40, 4, -1, 11, -1, -1, 50, -1, -1, -1, 6, 1, 0, -1, -1, -1, -1, -1, -1],
                         [25, 52, 41, 2, 6, -1, 14, -1, 34, -1, -1, -1, 24, -1, 37, -1, -1, 0, 0, -1, -1, -1, -1, -1],
                         [43, 31, 29, 0, 21, -1, 28, -1, -1, 2, -1, -1, 7, -1, 17, -1, -1, -1, 0, 0, -1, -1, -1, -1],
                         [20, 33, 48, -1, 4, 13, -1, 26, -1, -1, 22, -1, -1, 46, 42, -1, -1, -1, -1, 0, 0, -1, -1, -1],
                         [45, 7, 18, 51, 12, 25, -1, -1, -1, 50, -1, -1, 5, -1, -1, -1, 0, -1, -1, -1, 0, 0, -1, -1],
                         [35, 40, 32, 16, 5, -1, -1, 18, -1, -1, 43, 51, -1, 32, -1, -1, -1, -1, -1, -1, -1, 0, 0, -1],
                         [9, 24, 13, 22, 28, -1, -1, 37, -1, -1, 25, -1, -1, 52, -1, 13, -1, -1, -1, -1, -1, -1, 0, 0],
                         [32, 22, 4, 21, 16, -1, -1, -1, 27, 28, -1, 38, -1, -1, -1, 8, 1, -1, -1, -1, -1, -1, -1, 0]]
            elif abs(rate - 3/4) < 1e-3:
                baseH = [[39, 40, 51, 41, 3, 29, 8, 36, -1, 14, -1, 6, -1, 33, -1, 11, -1, 4, 1, 0, -1, -1, -1, -1],
                         [48, 21, 47, 9, 48, 35, 51, -1, 38, -1, 28, -1, 34, -1, 50, -1, 50, -1, -1, 0, 0, -1, -1, -1],
                         [30, 39, 28, 42, 50, 39, 5, 17, -1, 6, -1, 18, -1, 20, -1, 15, -1, 40, -1, -1, 0, 0, -1, -1],
                         [29, 0, 1, 43, 36, 30, 47, -1, 49, -1, 47, -1, 3, -1, 35, -1, 34, -1, 0, -1, -1, 0, 0, -1],
                         [1, 32, 11, 23, 10, 44, 12, 7, -1, 48, -1, 4, -1, 9, -1, 17, -1, 16, -1, -1, -1, -1, 0, 0],
                         [13, 7, 15, 47, 23, 16, 47, -1, 43, -1, 29, -1, 52, -1, 2, -1, 53, -1, 1, -1, -1, -1, -1, 0]]
            elif abs(rate - 5/6) < 1e-3:
                baseH = [[48, 29, 37, 52, 2, 16, 6, 14, 53, 31, 34, 5, 18, 42, 53, 31, 45, -1, 46, 52, 1, 0, -1, -1],
                         [17, 4, 30, 7, 43, 11, 24, 6, 14, 21, 6, 39, 17, 40, 47, 7, 15, 41, 19, -1, -1, 0, 0, -1],
                         [7, 2, 51, 31, 46, 23, 16, 11, 53, 40, 10, 7, 46, 53, 33, 35, -1, 25, 35, 38, 0, -1, 0, 0],
                         [19, 48, 41, 1, 10, 7, 36, 47, 5, 29, 52, 52, 31, 10, 26, 6, 3, 2, -1, 51, 1, -1, -1, 0]]
            else:
                raise ValueError("Unsupported rate for block length of 1296")

        elif block_length == 1944:
            self.Z = 81
            if abs(rate - 1/2) < 1e-3:
                baseH = [[57, -1, -1, -1, 50, -1, 11, -1, 50, -1, 79, -1, 1, 0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
                         [3, -1, 28, -1, 0, -1, -1, -1, 55, 7, -1, -1, -1, 0, 0, -1, -1, -1, -1, -1, -1, -1, -1, -1],
                         [30, -1, -1, -1, 24, 37, -1, -1, 56, 14, -1, -1, -1, -1, 0, 0, -1, -1, -1, -1, -1, -1, -1, -1],
                         [62, 53, -1, -1, 53, -1, -1, 3, 35, -1, -1, -1, -1, -1, -1, 0, 0, -1, -1, -1, -1, -1, -1, -1],
                         [40, -1, -1, 20, 66, -1, -1, 22, 28, -1, -1, -1, -1, -1, -1, -1, 0, 0, -1, -1, -1, -1, -1, -1],
                         [0, -1, -1, -1, 8, -1, 42, -1, 50, -1, -1, 8, -1, -1, -1, -1, -1, 0, 0, -1, -1, -1, -1, -1],
                         [69, 79, 79, -1, -1, -1, 56, -1, 52, -1, -1, -1, 0, -1, -1, -1, -1, -1, 0, 0, -1, -1, -1, -1],
                         [65, -1, -1, -1, 38, 57, -1, -1, 72, -1, 27, -1, -1, -1, -1, -1, -1, -1, -1, 0, 0, -1, -1, -1],
                         [64, -1, -1, -1, 14, 52, -1, -1, 30, -1, -1, 32, -1, -1, -1, -1, -1, -1, -1, -1, 0, 0, -1, -1],
                         [-1, 45, -1, 70, 0, -1, -1, -1, 77, 9, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 0, -1],
                         [2, 56, -1, 57, 35, -1, -1, -1, -1, -1, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 0],
                         [24, -1, 61, -1, 60, -1, -1, 27, 51, -1, -1, 16, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0]]
            elif abs(rate - 2/3) < 1e-3:
                baseH = [[61, 75, 4, 63, 56, -1, -1, -1, -1, -1, -1, 8, -1, 2, 17, 25, 1, 0, -1, -1, -1, -1, -1, -1],
                         [56, 74, 77, 20, -1, -1, -1, 64, 24, 4, 67, -1, 7, -1, -1, -1, -1, 0, 0, -1, -1, -1, -1, -1],
                         [28, 21, 68, 10, 7, 14, 65, -1, -1, -1, 23, -1, -1, -1, 75, -1, -1, -1, 0, 0, -1, -1, -1, -1],
                         [48, 38, 43, 78, 76, -1, -1, -1, -1, 5, 36, -1, 15, 72, -1, -1, -1, -1, -1, 0, 0, -1, -1, -1],
                         [40, 2, 53, 25, -1, 52, 62, -1, 20, -1, -1, 44, -1, -1, -1, -1, 0, -1, -1, -1, 0, 0, -1, -1],
                         [69, 23, 64, 10, 22, -1, 21, -1, -1, -1, -1, -1, 68, 23, 29, -1, -1, -1, -1, -1, -1, 0, 0, -1],
                         [12, 0, 68, 20, 55, 61, -1, 40, -1, -1, -1, 52, -1, -1, -1, 44, -1, -1, -1, -1, -1, -1, 0, 0],
                         [58, 8, 34, 64, 78, -1, -1, 11, 78, 24, -1, -1, -1, -1, -1, 58, 1, -1, -1, -1, -1, -1, -1, 0]]
            elif abs(rate - 3/4) < 1e-3:
                baseH = [[48, 29, 28, 39, 9, 61, -1, -1, -1, 63, 45, 80, -1, -1, -1, 37, 32, 22, 1, 0, -1, -1, -1, -1],
                         [4, 49, 42, 48, 11, 30, -1, -1, -1, 49, 17, 41, 37, 15, -1, 54, -1, -1, -1, 0, 0, -1, -1, -1],
                         [35, 76, 78, 51, 37, 35, 21, -1, 17, 64, -1, -1, -1, 59, 7, -1, -1, 32, -1, -1, 0, 0, -1, -1],
                         [9, 65, 44, 9, 54, 56, 73, 34, 42, -1, -1, -1, 35, -1, -1, -1, 46, 39, 0, -1, -1, 0, 0, -1],
                         [3, 62, 7, 80, 68, 26, -1, 80, 55, -1, 36, -1, 26, -1, 9, -1, 72, -1, -1, -1, -1, -1, 0, 0],
                         [26, 75, 33, 21, 69, 59, 3, 38, -1, -1, -1, 35, -1, 62, 36, 26, -1, -1, 1, -1, -1, -1, -1, 0]]
            elif abs(rate - 5/6) < 1e-3:
                baseH = [[13, 48, 80, 66, 4, 74, 7, 30, 76, 52, 37, 60, -1, 49, 73, 31, 74, 73, 23, -1, 1, 0, -1, -1],
                         [69, 63, 74, 56, 64, 77, 57, 65, 6, 16, 51, -1, 64, -1, 68, 9, 48, 62, 54, 27, -1, 0, 0, -1],
                         [51, 15, 0, 80, 24, 25, 42, 54, 44, 71, 71, 9, 67, 35, -1, 58, -1, 29, -1, 53, 0, -1, 0, 0],
                         [16, 29, 36, 41, 44, 56, 59, 37, 50, 24, -1, 65, 4, 65, 52, -1, 4, -1, 73, 52, 1, -1, -1, 0]]
            else:
                raise ValueError("Unsupported rate for block length of 1944")
        else:
            raise ValueError(f"Block length = {block_length} not supported")

        self.lifted_ldpc(baseH, self.Z)
