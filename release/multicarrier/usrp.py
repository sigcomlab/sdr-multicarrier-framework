"""Transmission and reception with USRP radios, through the Python API of UHD."""

import sys
import threading
import time

import numpy as np

try:
    import uhd
except ImportError:
    sys.exit("The Python API of UHD is not available for this interpreter, see the installation guide in "
             "README.md.\nWithout a radio you can use run_simulation.py")


def find_radios():
    """Returns the UHD arguments of the connected radios, e.g. ["serial=30AD123", ...]."""
    radios = []
    for device in uhd.find(""):
        # Network radios can be listed more than once (one entry per interface)
        info = device.to_dict()
        key = next((k for k in ("serial", "addr", "resource") if info.get(k)), None)
        args = f"{key}={info[key]}" if key else ""
        if args not in radios:
            radios.append(args)
    return radios


def select_radios(tx_args=None, rx_args=None):
    """
    Chooses the radios for a test on a single host and returns the UHD arguments (tx, rx).
    Explicit arguments have the priority: if only one is given, that radio does both jobs.
    Otherwise two radios are used if available, or the TX and RX channels of the only one.
    """
    if tx_args is not None or rx_args is not None:
        return (tx_args if tx_args is not None else rx_args), (rx_args if rx_args is not None else tx_args)
    radios = find_radios()
    if not radios:
        raise RuntimeError("No USRP found: check the connection with uhd_find_devices")
    return radios[0], radios[1] if len(radios) > 1 else radios[0]


def open_radio(args):
    """Opens a radio given its UHD arguments."""
    return uhd.usrp.MultiUSRP(args)


def _configure(usrp, side, rate, freq, gain, antenna, channel):
    """Sets rate, frequency, gain and antenna of the "tx" or "rx" side of a radio."""
    def call(name, *values):
        return getattr(usrp, name.format(side))(*values)

    call("set_{}_rate", rate, channel)
    actual_rate = call("get_{}_rate", channel)
    if abs(actual_rate - rate) > 1e-6 * rate:
        raise RuntimeError(f"The sample rate {rate / 1e6:g} MS/s is not supported by this radio, the closest one is "
                           f"{actual_rate / 1e6:g} MS/s")
    if antenna:
        call("set_{}_antenna", antenna, channel)
    call("set_{}_gain", gain, channel)
    # The local oscillator is moved outside the signal band, so that its leakage is harmless
    lo_offset = 1.5 * rate if rate <= 5e6 else 0.0
    call("set_{}_freq", uhd.types.TuneRequest(freq, lo_offset), channel)
    if "lo_locked" in list(call("get_{}_sensor_names", channel)):
        deadline = time.time() + 3
        while not call("get_{}_sensor", "lo_locked", channel).to_bool():
            if time.time() > deadline:
                raise RuntimeError(f"The {side.upper()} local oscillator is not locked")
            time.sleep(0.05)
    print(f"{side.upper()}: {freq / 1e6:g} MHz, {rate / 1e6:g} MS/s, gain {call('get_{}_gain', channel):g} dB, "
          f"antenna {call('get_{}_antenna', channel)}")


def _stream_args(channel):
    args = uhd.usrp.StreamArgs("fc32", "sc16")
    args.channels = [channel]
    return args


class Transmitter:
    """Transmits the same burst over and over, in background, until stop() is called."""

    def __init__(self, usrp, rate, freq, gain, antenna="TX/RX", channel=0):
        _configure(usrp, "tx", rate, freq, gain, antenna, channel)
        self.rate = rate
        self.streamer = usrp.get_tx_stream(_stream_args(channel))
        self._stop = threading.Event()
        self._thread = None
        self._error = None

    def start(self, burst):
        self._stop.clear()
        self._error = None
        self._thread = threading.Thread(target=self._run, args=(burst,), daemon=True)
        self._thread.start()

    def check(self):
        """Raises an error if the transmission has failed."""
        if self._error is not None:
            raise RuntimeError(f"Transmission failed: {self._error}")

    def stop(self):
        if self._thread is not None:
            self._stop.set()
            self._thread.join(timeout=5)
            self._thread = None

    def _run(self, burst):
        data = np.asarray(burst, dtype=np.complex64).reshape(1, -1)
        chunk = 16 * self.streamer.get_max_num_samps()
        timeout = 1 + 2 * chunk / self.rate
        metadata = uhd.types.TXMetadata()
        metadata.start_of_burst = True
        metadata.end_of_burst = False
        metadata.has_time_spec = False
        position = 0
        try:
            while not self._stop.is_set():
                sent = self.streamer.send(data[:, position:position + chunk], metadata, timeout)
                if sent == 0:
                    raise RuntimeError("the radio does not accept samples")
                metadata.start_of_burst = False
                position = (position + sent) % data.shape[1]
            metadata.end_of_burst = True
            self.streamer.send(np.zeros((1, 1), dtype=np.complex64), metadata, timeout)
        except RuntimeError as error:
            self._error = error                      # Reported by check() in the main thread


class Receiver:
    """Captures blocks of contiguous samples."""

    def __init__(self, usrp, rate, freq, gain, antenna="RX2", channel=0):
        _configure(usrp, "rx", rate, freq, gain, antenna, channel)
        self.rate = rate
        self.streamer = usrp.get_rx_stream(_stream_args(channel))

    def capture(self, num_samples):
        """Returns num_samples contiguous samples. If some of them are lost, it tries again."""
        for _ in range(3):
            samples = self._capture_once(num_samples)
            if samples is not None:
                peak = max(np.max(np.abs(samples.real)), np.max(np.abs(samples.imag)))
                print(f"Received {num_samples} samples, peak level {20 * np.log10(peak + 1e-12):.1f} dBFS")
                if peak > 0.98:
                    print("WARNING: the receiver is saturated, lower --rx-gain or --tx-gain")
                return samples
            print("Some samples have been lost (overflow), trying again")
        raise RuntimeError("Too many overflows: lower --rate or close the other programs")

    def _capture_once(self, num_samples):
        errors = uhd.types.RXMetadataErrorCode
        metadata = uhd.types.RXMetadata()
        buffer = np.zeros((1, self.streamer.get_max_num_samps()), dtype=np.complex64)
        settling = int(0.05 * self.rate)             # Initial transient of the radio, discarded
        samples = np.zeros(settling + num_samples, dtype=np.complex64)

        command = uhd.types.StreamCMD(uhd.types.StreamMode.start_cont)
        command.stream_now = True
        self.streamer.issue_stream_cmd(command)
        count, lost, timeouts = 0, False, 0
        try:
            while count < len(samples) and not lost:
                received = self.streamer.recv(buffer, metadata, 1.0)
                if metadata.error_code == errors.overflow:
                    lost = True
                elif metadata.error_code == errors.timeout:
                    timeouts += 1
                    if timeouts > 3:
                        raise RuntimeError("No samples from the radio")
                elif metadata.error_code != errors.none:
                    raise RuntimeError(f"Reception error: {metadata.strerror()}")
                received = min(received, len(samples) - count)
                samples[count:count + received] = buffer[0, :received]
                count += received
        finally:
            self.streamer.issue_stream_cmd(uhd.types.StreamCMD(uhd.types.StreamMode.stop_cont))
            # Discard the samples still in flight
            while self.streamer.recv(buffer, metadata, 0.1) > 0 or metadata.error_code == errors.overflow:
                pass
        return None if lost else samples[settling:]
