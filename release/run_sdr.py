#!/usr/bin/env python3
"""
Link between two USRP radios connected to this computer, or between the TX and RX channels
of a single one. The transmission stops as soon as the samples have been received.

Examples:
    python3 run_sdr.py                                          (automatic choice of the radios)
    python3 run_sdr.py --waveform afdm --payload text --tx-gain 30 --rx-gain 30
    python3 run_sdr.py --tx-args "serial=AAAA" --rx-args "serial=BBBB"      (two given radios)
    python3 run_sdr.py --tx-args "serial=AAAA"                    (one given radio for TX and RX)

WARNING: with a cable between TX and RX always use an attenuator (30 dB or more).
"""

import argparse
import sys
import time

from multicarrier import cli
from multicarrier.link import Link
from multicarrier.payload import Payload


def main():
    parser = argparse.ArgumentParser(description="Link between USRP radios connected to this computer",
                                     formatter_class=cli.HelpFormatter)
    cli.add_link_options(parser)
    cli.add_tx_options(parser)
    cli.add_rx_options(parser)
    cli.add_output_options(parser)
    args = parser.parse_args()
    from multicarrier import usrp                    # Imported here: --help works without UHD

    # 1. Content to be transmitted
    payload = Payload.from_file(args.payload, args.file)
    link = Link(args.waveform, args.modulation, payload.num_bits, args.rate, args.freq)
    burst = link.make_burst(payload.bits)

    # 2. Radios
    tx_args, rx_args = usrp.select_radios(args.tx_args, args.rx_args)
    tx_radio = usrp.open_radio(tx_args)
    if tx_args == rx_args:
        print(f"Single radio ({tx_args or 'default'}): using its TX and RX channels")
        rx_radio = tx_radio
    else:
        print(f"Two radios: {tx_args} transmits, {rx_args} receives")
        rx_radio = usrp.open_radio(rx_args)
    transmitter = usrp.Transmitter(tx_radio, args.rate, args.freq, args.tx_gain, args.tx_antenna, args.tx_channel)
    receiver = usrp.Receiver(rx_radio, args.rate, args.freq, args.rx_gain, args.rx_antenna, args.rx_channel)

    # 3. The frame is transmitted over and over while the receiver fills its buffer, which is
    #    long enough to contain at least two complete frames. Then the transmission stops.
    print(f"Transmitting {args.waveform.upper()}, {args.modulation}: {payload.num_bytes} bytes")
    transmitter.start(burst)
    try:
        time.sleep(0.5)
        transmitter.check()
        samples = receiver.capture(link.capture_length())
        transmitter.check()
    finally:
        transmitter.stop()
    print("Transmission stopped")

    # 4. Decoding
    result = link.receive(samples)
    return 0 if cli.report(link, payload, result, args.out) else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit("\nInterrupted")
    except (OSError, ValueError, RuntimeError) as error:
        sys.exit(f"ERROR: {error}")
