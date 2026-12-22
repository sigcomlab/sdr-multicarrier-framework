#!/usr/bin/env python3
"""
Simulation of the link, no radio required.

Examples:
    python3 run_simulation.py
    python3 run_simulation.py --waveform afdm --payload text --channel mobile
    python3 run_simulation.py --waveform ofdm --payload data --file my_file.bin --snr 15
"""

import argparse
import sys

import numpy as np

from multicarrier import cli
from multicarrier.channel import simulate_link
from multicarrier.link import Link
from multicarrier.payload import Payload


def main():
    parser = argparse.ArgumentParser(description="Simulated link, no radio required",
                                     formatter_class=cli.HelpFormatter)
    cli.add_link_options(parser)
    group = parser.add_argument_group("simulated channel")
    group.add_argument("--channel", choices=("awgn", "static", "mobile"), default="static",
                       help="noise only, two static paths, or random doubly-selective channel")
    group.add_argument("--snr", type=float, default=20.0, help="[dB]")
    group.add_argument("--cfo", type=float, default=3000.0, help="carrier frequency offset [Hz]")
    group.add_argument("--doppler", type=float, default=100.0, help="maximum Doppler of the mobile channel [Hz]")
    group.add_argument("--seed", type=int, help="makes the simulation repeatable")
    cli.add_output_options(parser)
    args = parser.parse_args()

    # 1. Content to be transmitted
    payload = Payload.from_file(args.payload, args.file)
    link = Link(args.waveform, args.modulation, payload.num_bits, args.rate, args.freq)
    print(f"{args.waveform.upper()}, {args.modulation}: {payload.num_bytes} bytes, "
          f"frame of {1e3 * link.frame_len / args.rate:.0f} ms")

    # 2. Transmission over the simulated channel
    burst = link.make_burst(payload.bits)
    rng = np.random.default_rng(args.seed)
    samples = simulate_link(burst, args.rate, args.channel, args.snr, args.cfo, args.doppler, rng)

    # 3. Reception
    result = link.receive(samples)
    return 0 if cli.report(link, payload, result, args.out) else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError) as error:
        sys.exit(f"ERROR: {error}")
