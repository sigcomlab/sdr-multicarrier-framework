import numpy as np
import math

class BinaryProcessor:
    """
    BINARYPROCESSOR Manages the Tx/Rx chain with automatic or manual
    on-demand parameter pre-computation based on dynamic frame sizing.

    Author: Michele Mirabella, Pasquale Di Viesti
    Last revision: 03/07/2026
    """
    def __init__(self, mod_obj, seed_scrambler, seed_interleaver, flag_ldpc,
                 ldpc_obj=None, max_iter=None, min_sum=None):
        # Configuration Settings
        self.seed_scrambler = seed_scrambler
        self.seed_interleaver = seed_interleaver
        self.flag_ldpc = int(flag_ldpc)

        # Shared Objects
        self.mod_obj = mod_obj

        # Manage optional LDPC settings
        if self.flag_ldpc == 1:
            if ldpc_obj is None:
                raise ValueError('ldpc_obj must be provided if flag_ldpc is active.')
            self.ldpc_obj = ldpc_obj
            self.max_iter = max_iter
            self.min_sum = min_sum
        else:
            self.ldpc_obj = None
            self.max_iter = None
            self.min_sum = None

        # Pre-calculated Frame Parameters
        self.num_bits_source = None
        self.scramble_seq = None
        self.interlvr_idxs = None
        self.pad_len = 0
        self.pad_constell = 0
        self.failed_codewords = 0      # Updated by receive()

        # Guard flag to ensure parameters are ready
        self._is_configured = False

    # PUBLIC CONFIGURATION METHOD
    def configureFrame(self, num_bits_source):
        """
        CONFIGUREFRAME Pre-calculates all allocation-heavy variables
        (sequences, indices, padding) for a specific input bit length.
        """
        if num_bits_source is None or num_bits_source <= 0:
            raise ValueError('A valid positive number of source bits must be specified.')

        self.num_bits_source = int(num_bits_source)

        # 1. Scrambling Sequence Pre-calculation
        rng_scrambler = np.random.default_rng(self.seed_scrambler)
        self.scramble_seq = rng_scrambler.integers(0, 2, size=self.num_bits_source)

        # 2. LDPC Padding Pre-calculation
        if self.flag_ldpc == 1:
            K = self.ldpc_obj.K
            Nbl = int(math.ceil(self.num_bits_source / K))
            total_bits_needed = K * Nbl
            self.pad_len = total_bits_needed - self.num_bits_source
            total_coded_bits = self.ldpc_obj.N * Nbl
        else:
            self.pad_len = 0
            total_coded_bits = self.num_bits_source

        # 3. Constellation Padding Pre-calculation
        bits_per_symbol = self.mod_obj.mb
        rem_bits = total_coded_bits % bits_per_symbol
        if rem_bits != 0:
            self.pad_constell = bits_per_symbol - rem_bits
        else:
            self.pad_constell = 0

        # 4. Interleaver Indices Pre-calculation
        # The interleaver acts on the CODED bits of the whole frame, so that the bits of each
        # codeword are spread over all the blocks (time/frequency diversity against fading).
        rng_interleaver = np.random.default_rng(self.seed_interleaver)
        self.interlvr_idxs = rng_interleaver.permutation(total_coded_bits + self.pad_constell)

        # Enable operations
        self._is_configured = True

    # -----------------------------------------------------------------
    # TRANSMIT METHOD (WITH AUTO-CONFIGURATION)
    def transmit(self, source_bits):
        """
        TRANSMIT Automatically configures the frame if called for the first time
        or if the input bit length changes, then processes the chain.
        """
        source_bits = np.asarray(source_bits).flatten()
        bits_len = len(source_bits)

        # Auto-configure if not done yet, or if the size has changed dynamically
        if not self._is_configured or bits_len != self.num_bits_source:
            self.configureFrame(bits_len)

        # 1. Binary Scrambling (bitwise XOR)
        bits_scrambled = source_bits ^ self.scramble_seq

        # 2. LDPC Encoding Block
        if self.flag_ldpc == 1:
            K = self.ldpc_obj.K
            if self.pad_len > 0:
                padding_bits = np.zeros(self.pad_len, dtype=int)
                bits_to_ldpc = np.concatenate([bits_scrambled, padding_bits])
            else:
                bits_to_ldpc = bits_scrambled

            bits_to_ldpc = bits_to_ldpc.reshape((K, -1), order='F')
            bits_coded = self.ldpc_obj.encode_bits(bits_to_ldpc)
            bits_coded = bits_coded.flatten(order='F')
        else:
            bits_coded = bits_scrambled

        # 3. Constellation padding and interleaving of the coded bits
        if self.pad_constell > 0:
            bits_coded = np.concatenate([bits_coded, np.zeros(self.pad_constell, dtype=int)])
        bits_coded = bits_coded[self.interlvr_idxs]

        # 4. Gray Coding and Modulation
        out_mod = self.mod_obj.modulate(bits_coded)
        # Handles the case in which .modulate returns a tuple (txSyms, ...) or a single array
        txSyms = out_mod[0] if isinstance(out_mod, tuple) else out_mod

        txSyms = np.asarray(txSyms)
        Nsyms = len(txSyms)
        return txSyms, Nsyms

    # -----------------------------------------------------------------
    # RECEIVE METHOD (STRICT CONFIGURATION CHECK)
    def receive(self, rxSyms, noise_var=0.1, noise_group=None):
        """
        RECEIVE Executes processing ONLY if the processor has been previously
        configured (either manually via .configureFrame or through .transmit).

        INPUTS:
        - rxSyms      : (array) equalized symbols
        - noise_var   : noise variance per real dimension (scalar) or, if noise_group is given,
                        variance of each symbol as predicted by the modem (modem.noise_var)
        - noise_group : (array, optional) modem.noise_group, see Constellation.refine_noise_var
        """
        if not self._is_configured:
            raise RuntimeError(
                'BinaryProcessor is not configured. For RX operations, you must '
                'explicitly call .configureFrame(num_bits) before decoding.'
            )

        rxSyms = np.asarray(rxSyms)

        # 1. Demodulation & LDPC Decoding Block
        if self.flag_ldpc == 1:
            if noise_group is not None:
                # Complex variance -> variance per real dimension
                noise_var = self.mod_obj.refine_noise_var(rxSyms, noise_var, noise_group) / 2
            soft_info, _ = self.mod_obj.compute_llr(rxSyms, noise_var)
            # De-interleaving of the soft information
            soft_info = self._deinterleave(np.asarray(soft_info).flatten())

            if self.pad_constell > 0:
                soft_info = soft_info[:-self.pad_constell]

            input_llr = soft_info.reshape((self.ldpc_obj.N, -1), order='F')
            decoded_bits, self.failed_codewords = self.ldpc_obj.decode_llr(input_llr, self.max_iter, self.min_sum)

            decoded_bits = decoded_bits[: self.ldpc_obj.K, :]
            decoded_bits_padded = decoded_bits.flatten(order='F')

            if self.pad_len > 0:
                bits_scrambled_rx = decoded_bits_padded[:-self.pad_len]
            else:
                bits_scrambled_rx = decoded_bits_padded
        else:
            out_det = self.mod_obj.hard_detector(rxSyms)
            # Assume that hard_detector returns (something, something, bits_coded_rx)
            bits_coded_rx = self._deinterleave(np.asarray(out_det[2]).flatten())

            if self.pad_constell > 0:
                bits_coded_rx = bits_coded_rx[:-self.pad_constell]
            bits_scrambled_rx = bits_coded_rx

        # 2. De-scrambling
        rx_bits = bits_scrambled_rx ^ self.scramble_seq
        return rx_bits.flatten()

    def _deinterleave(self, x):
        """Inverse of the interleaver (valid for both hard bits and LLRs)."""
        out = np.zeros_like(x)
        out[self.interlvr_idxs] = x
        return out
