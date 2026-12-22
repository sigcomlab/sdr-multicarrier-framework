"""Command-line options and output shared by the run_*.py scripts."""

import argparse
import os

import matplotlib
matplotlib.use("Agg")                   # Figures are saved to files: no display is required
import matplotlib.pyplot as plt
import numpy as np

from .link import MODULATIONS, WAVEFORMS
from .payload import EXTENSIONS, KINDS


class HelpFormatter(argparse.ArgumentDefaultsHelpFormatter):
    """Shows the default values of the options, when there is one."""

    def _get_help_string(self, action):
        return action.help if action.default is None else super()._get_help_string(action)


def add_link_options(parser):
    """Options which must have the same value at the transmitter and at the receiver."""
    group = parser.add_argument_group("link (same values at the transmitter and at the receiver)")
    group.add_argument("--waveform", choices=WAVEFORMS, default="otfs")
    group.add_argument("--modulation", choices=MODULATIONS, default="QPSK")
    group.add_argument("--payload", choices=KINDS, default="image", help="what is transmitted")
    group.add_argument("--file", help="file to be transmitted (default: the one in examples/)")
    group.add_argument("--rate", type=float, default=1e6, help="sample rate [samples/s]")
    group.add_argument("--freq", type=float, default=2.45e9, help="carrier frequency [Hz]")


def add_tx_options(parser):
    group = parser.add_argument_group("transmitting radio")
    group.add_argument("--tx-args", help='UHD arguments, e.g. "serial=30AD123" (default: automatic)')
    group.add_argument("--tx-gain", type=float, default=20.0, help="[dB]")
    group.add_argument("--tx-antenna", default="TX/RX")
    group.add_argument("--tx-channel", type=int, default=0)


def add_rx_options(parser):
    group = parser.add_argument_group("receiving radio")
    group.add_argument("--rx-args", help='UHD arguments, e.g. "addr=192.168.10.2" (default: automatic)')
    group.add_argument("--rx-gain", type=float, default=20.0, help="[dB]")
    group.add_argument("--rx-antenna", default="RX2")
    group.add_argument("--rx-channel", type=int, default=0)


def add_output_options(parser):
    parser.add_argument("--out", default="received", help="folder of the received files")


def report(link, payload, result, out_dir):
    """
    Prints the outcome of the reception and saves the received content and a summary figure.
    It returns True if the content has been received without errors.
    """
    if result is None:
        print("\nNO FRAME DETECTED: check frequency, gains, antennas and the link options")
        return False

    print(f"\nFrame detected: SNR about {result.snr_db:.1f} dB, CFO {result.cfo_hz:.0f} Hz")
    ok = result.failed_codewords == 0
    print(f"LDPC codewords with errors: {result.failed_codewords}/{result.num_codewords}")
    if payload.bits is not None:                     # The content is known: exact error count
        errors = int(np.sum(result.bits != payload.bits))
        ok = errors == 0
        print(f"Bit errors: {errors}/{payload.num_bits} (BER {errors / payload.num_bits:.1e})")
    print("RECEIVED CORRECTLY" if ok else "RECEIVED WITH ERRORS")
    if payload.kind == "text":
        print("\n" + payload.to_text(result.bits))

    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{link.waveform}_{payload.kind}")
    payload.save(result.bits, path + EXTENSIONS[payload.kind])
    _save_figure(link, payload, result, path + "_summary.png")
    print(f"\nSaved: {path + EXTENSIONS[payload.kind]}, {path}_summary.png")
    return ok


def _save_figure(link, payload, result, path):
    """Constellation of the equalized symbols and, for an image, the received image."""
    fig, axes = plt.subplots(1, 2 if payload.kind == "image" else 1, figsize=(9 if payload.kind == "image" else 4.5, 4.2),
                             squeeze=False)
    ax, points = axes[0, 0], link.constellation.psklev
    ax.scatter(result.symbols.real, result.symbols.imag, s=3, alpha=0.3, color="tab:orange", label="received")
    ax.scatter(np.real(points), np.imag(points), s=30, color="tab:blue", label="ideal")
    limit = 1.8 * np.max(np.abs(points))
    ax.set(xlim=(-limit, limit), ylim=(-limit, limit), aspect="equal", xlabel="In-phase", ylabel="Quadrature",
           title=f"{link.waveform.upper()} constellation")
    ax.legend(loc="upper right")
    if payload.kind == "image":
        axes[0, 1].imshow(payload.to_image(result.bits), cmap="gray", vmin=0, vmax=255)
        axes[0, 1].set_title("Received image")
        axes[0, 1].axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
