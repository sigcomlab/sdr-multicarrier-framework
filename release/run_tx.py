#!/usr/bin/env python3
"""
Transmitter only, to be used with run_rx.py running on another computer.
The frame is transmitted over and over, until Ctrl+C is pressed or --duration is elapsed.

Examples:
    python3 run_tx.py --waveform otfs --payload image --tx-gain 30
    python3 run_tx.py --waveform afdm --payload text --file my_text.txt --duration 60
"""

import argparse
import sys
import time

from multicarrier import cli
from multicarrier.link import Link
from multicarrier.payload import Payload


def main():
    parser = argparse.ArgumentParser(description="Transmitter (two-computer setup)",
                                     formatter_class=cli.HelpFormatter)
    cli.add_link_options(parser)
    cli.add_tx_options(parser)
    parser.add_argument("--duration", type=float, default=0.0, help="[s], 0: until Ctrl+C")
    args = parser.parse_args()
    from multicarrier import usrp                    # Imported here: --help works without UHD

    # 1. Content to be transmitted
    payload = Payload.from_file(args.payload, args.file)
    link = Link(args.waveform, args.modulation, payload.num_bits, args.rate, args.freq)
    burst = link.make_burst(payload.bits)

    # 2. Radio
    radio = usrp.open_radio(args.tx_args or "")
    transmitter = usrp.Transmitter(radio, args.rate, args.freq, args.tx_gain, args.tx_antenna, args.tx_channel)

    # 3. The receiver must know what to expect: this is the command to be run there
    print("\nOn the receiving computer run:\n"
          f"    python3 run_rx.py --waveform {args.waveform} --modulation {args.modulation} "
          f"--payload {args.payload} --size {payload.size_str} --rate {args.rate:g} --freq {args.freq:.12g}\n")

    # 4. Transmission
    transmitter.start(burst)
    print("Transmitting, press Ctrl+C to stop")
    end = time.time() + args.duration if args.duration > 0 else float("inf")
    try:
        while time.time() < end:
            transmitter.check()
            time.sleep(0.2)
    except KeyboardInterrupt:
        print()
    finally:
        transmitter.stop()
    print("Transmission stopped")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, RuntimeError) as error:
        sys.exit(f"ERROR: {error}")
