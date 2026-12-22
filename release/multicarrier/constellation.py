import numpy as np


def int2bit(indices, mb):
    """
    Converts integer indices to a bit matrix.
    """
    indices = np.array(indices).flatten()
    # Create a bit mask for each bit position
    mask = 1 << np.arange(mb)
    # Perform bitwise AND and shift to get 0 or 1
    return ((indices[:, None] & mask) > 0).astype(int)


def bit2int(bits, mb):
    """
    Converts a bit array to integer indices.
    """
    bits = np.array(bits).reshape(-1, mb)
    # Create weights for each bit (LSB first)
    weights = 2 ** np.arange(mb)
    return (bits @ weights).astype(int)


class Constellation:
    """
    Class for Constellation definition, modulation, LLR computation, and error calculation.
    Authors: Michele Mirabella, Pasquale Di Viesti.
    """

    def __init__(self, constell_name):
        self.offs_const = 0
        self.constellation_name = constell_name
        constell_name = constell_name.lower()
        # Common names; QAM ones are mapped to the unit-energy versions expected by the modems
        aliases = {'4qam': 'qam4ne', '16qam': 'qam16ne', '64qam': 'qam64ne',
                   '4psk': 'psk4', '8psk': 'psk8', '16psk': 'psk16', '8ask': 'ask8'}
        constell_name = aliases.get(constell_name, constell_name)

        # Pre-defined base constellations
        _bpsk = np.array([1, -1])
        # Gray mapping (the index is read LSB first): 00 -> 45 deg, 10 -> 135, 11 -> 225, 01 -> 315,
        # so that adjacent points always differ by one bit
        _qpsk = np.exp(1j * (2 * np.pi * np.array([0, 1, 3, 2]) / 4 + np.pi / 4))
        _psk4 = np.exp(1j * 2 * np.pi * np.arange(4) / 4)

        # Gray labelling: the p-th point along a line or a circle gets the label p ^ (p >> 1)
        def gray_order(points):
            p = np.arange(len(points))
            out = np.zeros(len(points), dtype=np.asarray(points).dtype)
            out[p ^ (p >> 1)] = points
            return out

        _psk8 = gray_order(np.exp(1j * 2 * np.pi * np.arange(8) / 8))
        _psk16 = gray_order(np.exp(1j * 2 * np.pi * np.arange(16) / 16))
        _ask8 = np.array([-7, -5, -1, -3, 7, 5, 1, 3]) / np.sqrt(21)

        # QAM helper (unnormalized): independent Gray labelling of the two axes
        def gen_qam(m):
            limit = int(np.sqrt(m))
            grid = gray_order(np.arange(-(limit - 1), limit, 2))
            return (grid[None, :] + 1j * grid[:, None]).flatten()

        _qam4 = np.array([-1 - 1j, -1 + 1j, 1 - 1j, 1 + 1j])
        _qam16 = gen_qam(16)
        _qam64 = gen_qam(64)

        # Selection logic
        if constell_name == 'bpsk':
            self.psklev, self.mb, self.d_min = _bpsk, 1, 2.0
        elif constell_name == 'qpsk':
            self.psklev, self.mb, self.d_min, self.offs_const = _qpsk, 2, np.sqrt(2), np.pi / 4
        elif constell_name == 'psk4':
            self.psklev, self.mb, self.d_min = _psk4, 2, np.sqrt(2)
        elif constell_name == 'psk8':
            self.psklev, self.mb = _psk8, 3
            self.d_min = np.sqrt(np.abs((self.psklev[0] - self.psklev[1]) ** 2))
        elif constell_name == 'psk16':
            self.psklev, self.mb = _psk16, 4
            self.d_min = np.sqrt(np.abs((self.psklev[0] - self.psklev[1]) ** 2))
        elif constell_name == 'ask8':
            self.psklev, self.mb = _ask8, 3
            self.d_min = np.sqrt(np.abs((self.psklev[0] - self.psklev[1]) ** 2))
        elif constell_name == 'qam4ne':
            self.psklev, self.mb, self.d_min = _qam4 / np.sqrt(2), 2, np.sqrt(2)
        elif constell_name == 'qam16ne':
            self.psklev, self.mb = _qam16 / np.sqrt(10), 4
            self.d_min = 2 / np.sqrt(10)
        elif constell_name == 'qam64ne':
            self.psklev, self.mb = _qam64 / np.sqrt(42), 6
            self.d_min = 2 / np.sqrt(42)
        elif constell_name == 'qam4':
            self.psklev, self.mb, self.d_min = _qam4, 2, 2.0
        elif constell_name == 'qam16':
            self.psklev, self.mb = _qam16, 4
            self.d_min = 2.0
        elif constell_name == 'qam64':
            self.psklev, self.mb = _qam64, 6
            self.d_min = 2.0
        else:
            raise ValueError("Unsupported constellation")

        self.Mc = 2 ** self.mb
        self.bit_sym_map = int2bit(np.arange(self.Mc), self.mb)

    def generateBits_for_constellation(self, Nsym, flag_random=False):
        """Generates bits associated with a constellation.

        Parameters
        ----------
        Nsym : int
            Number of desired constellation symbols.
        flag_random : bool, optional
            If True, generate a deterministic pseudo-random sequence using a fixed seed.
            If False, use the current NumPy random state.

        Returns
        -------
        np.ndarray
            Array of shape (mb * Nsym,) containing binary bits.
        """
        if flag_random:
            rng = np.random.RandomState(1)
            return rng.randint(0, 2, self.mb * Nsym)
        return np.random.randint(0, 2, self.mb * Nsym)

    def modulate(self, bits):
        """Maps input bits to constellation symbols."""
        indices = bit2int(bits, self.mb)
        return self.psklev[indices]

    def compute_llr(self, y, n_0):
        """
        Computes Log-Likelihood Ratios (LLR).
        y: received signal, n_0: noise variance per real dimension (scalar or one value per symbol).
        """
        y = y.flatten()
        # n_0 handling: produce 1D array matching y length
        if np.isscalar(n_0):
            norm_factor = 2.0 * float(n_0) * np.ones(y.shape)
        else:
            norm_factor = 2.0 * np.asarray(n_0).flatten()
            try:
                norm_factor = np.broadcast_to(norm_factor, y.shape)
            except Exception:
                raise ValueError("n_0 must be scalar or have the same length as y")

        # Distance matrix: [num_y, num_points]
        # Using broadcasting: (y - psklev)^2
        distances = np.abs(y[:, None] - self.psklev[None, :]) ** 2 / norm_factor[:, None]
        # The smallest distance is subtracted, otherwise all the terms underflow at high SNR
        distances = distances - np.min(distances, axis=1, keepdims=True)
        p_sym = np.exp(-distances)

        # Bit mapping expansion for broadcasting
        # bit_sym_map is [Mc, mb] -> we want [1, mb, Mc]
        map_exp = self.bit_sym_map.T[None, :, :]

        # Probabilities for bit = 0 and bit = 1
        # p_sym[:, None, :] is [num_y, 1, Mc]
        p0 = np.sum(p_sym[:, None, :] * (map_exp == 0), axis=2).flatten()
        p1 = np.sum(p_sym[:, None, :] * (map_exp == 1), axis=2).flatten()

        # Avoid log(0)
        p0 = np.maximum(p0, 1e-15)
        p1 = np.maximum(p1, 1e-15)

        llr = np.log(p0 / p1)
        p1_norm = p1 / (p0 + p1)

        return llr, p1_norm

    def refine_noise_var(self, y, noise_var, group):
        """
        Refines a model-based noise variance through the detected symbols, so that also the
        impairments not included in the model are considered (intercarrier interference, channel
        estimation errors).

        INPUTS:
        - y         : (array) equalized symbols
        - noise_var : (array) variance of each symbol predicted by the receiver
        - group     : (array) integer label; the symbols of a group share the same correction

        OUTPUTS:
        - (array) refined variance of each symbol, never smaller than the predicted one
        """
        y = np.asarray(y).flatten()
        noise_var = np.maximum(np.asarray(noise_var, dtype=float), 1e-6)
        err = np.abs(y - self.hard_detector(y)[0]) ** 2 / noise_var
        ratio = np.bincount(group, err) / np.maximum(np.bincount(group), 1)
        return noise_var * np.maximum(ratio, 1.0)[group]

    def hard_detector(self, input_sym):
        """Performs hard detection based on minimum Euclidean distance."""
        input_sym = input_sym.flatten()
        # Calculate all distances
        dist_vec = np.abs(self.psklev[:, None] - input_sym[None, :]) ** 2
        sym_index = np.argmin(dist_vec, axis=0)
        det_sym = self.psklev[sym_index]

        bits = int2bit(sym_index, self.mb).flatten()
        return det_sym, sym_index, bits
