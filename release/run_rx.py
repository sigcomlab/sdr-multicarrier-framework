#!/usr/bin/env python3
"""
Receiver only, to be used with run_tx.py running on another computer.

The receiver must know what to expect, i.e., the kind of payload and its size:
    --size  : size of the payload, as printed by run_tx.py. The content is unknown.
    --file  : local copy of the transmitted file; the bit errors are counted as well.
    neither : the example file of the given kind is expected.

Examples:
    python3 run_rx.py --waveform otfs --payload image --rx-gain 30
    python3 run_rx.py --waveform afdm --payload text --size 446
"""

import argparse
import sys
import time

from multicarrier import cli
from multicarrier.link import Link
from multicarrier.payload import Payload


def main():
    parser = argparse.ArgumentParser(description="Receiver (two-computer setup)",
                                     formatter_class=cli.HelpFormatter)
    cli.add_link_options(parser)
    parser.add_argument("--size", help="expected size: bytes (text, data) or WIDTHxHEIGHTxCHANNELS (image)")
    cli.add_rx_options(parser)
    parser.add_argument("--timeout", type=float, default=60.0, help="maximum waiting time [s]")
    cli.add_output_options(parser)
    args = parser.parse_args()
    if args.size and args.file:
        parser.error("use either --size or --file")
    from multicarrier import usrp                    # Imported here: --help works without UHD

    # 1. Content to be expected
    if args.size:
        payload = Payload.expected(args.payload, args.size)
    else:
        payload = Payload.from_file(args.payload, args.file)
    link = Link(args.waveform, args.modulation, payload.num_bits, args.rate, args.freq)

    # 2. Radio
    radio = usrp.open_radio(args.rx_args or "")
    receiver = usrp.Receiver(radio, args.rate, args.freq, args.rx_gain, args.rx_antenna, args.rx_channel)

    # 3. The buffer is long enough to contain at least two complete frames. The capture is
    #    repeated until a frame without errors is received.
    print(f"Waiting for {args.waveform.upper()}, {args.modulation}: {args.payload} of {payload.num_bytes} bytes")
    best = None
    end = time.time() + args.timeout
    while best is None or best.failed_codewords > 0:
        result = link.receive(receiver.capture(link.capture_length()))
        if result is not None and (best is None or result.failed_codewords < best.failed_codewords):
            best = result
        if time.time() > end:
            break

    # 4. Outcome
    return 0 if cli.report(link, payload, best, args.out) else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit("\nInterrupted")
    except (OSError, ValueError, RuntimeError) as error:
        sys.exit(f"ERROR: {error}")
