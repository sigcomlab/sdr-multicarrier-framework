# SDR multicarrier framework

Python transceivers for three multicarrier waveforms, to be tested in simulation or over the air with USRP radios:

- **OFDM**, with pilot-aided channel estimation;
- **OTFS** with double cyclic prefix, with the pilot embedded in the data and DFTE channel estimation;
- **AFDM**, with SIFTE channel estimation.

The link includes LDPC coding, interleaving, Gray-mapped modulations (BPSK to 64QAM), frame and frequency synchronization. You can transmit an **image**, a **text** or **arbitrary data**.

| Script | What it does | Radios |
|---|---|---|
| `run_simulation.py` | Transmitter, simulated channel and receiver | none |
| `run_sdr.py` | Transmitter and receiver on the same computer | 1 or 2 |
| `run_tx.py`, `run_rx.py` | Transmitter and receiver on two different computers | 1 per computer |

## Installation (Linux)

The commands below refer to Ubuntu 22.04 and 24.04. Python 3.10 or later is required. First get the code:

```bash
sudo apt update
sudo apt install git
git clone https://github.com/sigcomlab/sdr-multicarrier-framework.git
cd sdr-multicarrier-framework/release
```

### Option A: simulation and USRP radios

UHD is the driver of the USRP radios. All the packages are taken from the Ubuntu repositories, so that their versions are compatible. Do not use a virtual environment in this case.

```bash
# 1. Python libraries and UHD
sudo apt install python3-numpy python3-scipy python3-matplotlib python3-pil python3-uhd uhd-host

# 2. Firmware and FPGA images of the radios
sudo uhd_images_downloader

# 3. Check the Python API of UHD
python3 -c "import uhd; print('UHD is ready')"

# 4. Connect the radio and check that it is detected
uhd_find_devices
```

- **USB radios (B200, B210, ...)**: use a USB 3 port. The access permissions are configured by the `uhd-host` package: if the radio is not detected, unplug it and plug it in again.
- **Network radios (N210, X310, ...)**: the network interface of the computer must be in the same subnet as the radio (the default address of many models is 192.168.10.2). If UHD prints a warning about the socket buffers, run the command that it suggests.

### Option B: simulation only

```bash
sudo apt install python3-venv
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Activate the environment (`source .venv/bin/activate`) every time you open a new terminal.

## 1. Without radios

```bash
python3 run_simulation.py
python3 run_simulation.py --waveform afdm --payload text --channel mobile
python3 run_simulation.py --waveform ofdm --modulation 16QAM --channel mobile --doppler 200 --snr 25
```

`--channel` is `awgn` (noise only), `static` (two paths) or `mobile` (random doubly-selective channel, different at each run unless `--seed` is given). With the `mobile` channel some frames can be lost, above all with OFDM, high Doppler and dense modulations.

## 2. What to transmit

| `--payload` | Example used by default | Your own file |
|---|---|---|
| `image` | `examples/hen.png` | any image: `--file photo.png` |
| `text` | `examples/lorem_ipsum.txt` | a UTF-8 text: `--file message.txt` |
| `data` | `examples/random_bits.bin`, 8000 random bits | any file: `--file archive.zip` |

The whole content is sent in a single frame, up to 25000 bytes (for an image: width x height, times 3 if in color).

The received content and a summary figure are saved in the folder `received/`.

## 3. Radios on a single computer

> **Before you start.** With a cable between TX and RX always use an attenuator (30 dB or more), or the receiver can be damaged. With the antennas, transmit only on frequencies and at power levels allowed in your country. Start with low gains.

```bash
python3 run_sdr.py --waveform otfs --payload image --tx-gain 20 --rx-gain 20
```

The radios are chosen automatically:

- **two radios** are connected: one transmits and the other one receives;
- **a single radio** is connected: its TX and RX channels are used (by default the `TX/RX` and `RX2` connectors).

To choose them by yourself, use the identifiers shown by `uhd_find_devices`:

```bash
python3 run_sdr.py --tx-args "serial=AAAA" --rx-args "serial=BBBB"   # two given radios
python3 run_sdr.py --tx-args "serial=AAAA"                           # one given radio for TX and RX
```

The frame is transmitted over and over while the receiver fills a buffer long enough to contain at least two complete frames. The transmission stops as soon as the buffer is full, then the samples are decoded.

## 4. Radios on two computers

On the first computer:

```bash
python3 run_tx.py --waveform otfs --payload text --tx-gain 20
```

The receiver must know what to expect: waveform, modulation, kind of payload and its size. `run_tx.py` prints the command to be run on the second computer, for example:

```bash
python3 run_rx.py --waveform otfs --modulation QPSK --payload text --size 446 --rate 1e+06 --freq 2450000000
```

Add `--rx-gain` as needed. The receiver stops at the first frame without errors, or after `--timeout` seconds (60 by default). The transmitter stops with Ctrl+C, or after `--duration` seconds.

If the transmitted file is available on the receiving computer too, use `--file` in place of `--size`: the bit errors are also counted.

## Main options

All the options are listed by `--help`, e.g. `python3 run_sdr.py --help`.

| Option | Default | Meaning |
|---|---|---|
| `--waveform` | `otfs` | `ofdm`, `otfs`, `afdm` |
| `--modulation` | `QPSK` | `BPSK`, `QPSK`, `8PSK`, `16QAM`, `64QAM` |
| `--payload`, `--file` | `image` | what is transmitted |
| `--rate` | `1e6` | sample rate [samples/s] |
| `--freq` | `2.45e9` | carrier frequency [Hz] |
| `--tx-gain`, `--rx-gain` | `20` | gains of the radios [dB] |
| `--tx-antenna`, `--rx-antenna` | `TX/RX`, `RX2` | connectors, they depend on the radio |
| `--tx-args`, `--rx-args` | automatic | which radio is used |

## Troubleshooting

| Problem | What to do |
|---|---|
| `No USRP found` | Run `uhd_find_devices`; check cable, power supply and, for network radios, the IP addresses |
| `The Python API of UHD is not available` | Follow option A, and leave the virtual environment with `deactivate` |
| `NO FRAME DETECTED` | Raise the gains gradually; check antennas or cables, and that the link options are the same on both sides |
| `RECEIVED WITH ERRORS` | Raise the gains, or use a more robust modulation (QPSK) |
| `the receiver is saturated` | Lower `--rx-gain` or `--tx-gain`, or add attenuation |
| `overflow` | Close the other programs, use a USB 3 port, lower `--rate` |
| `The sample rate ... is not supported` | Use the value suggested by the message |

At 1 MS/s the receiver corrects frequency offsets up to about 19 kHz between the two radios. The limit is proportional to the sample rate.

## Structure of the code

```
run_simulation.py, run_sdr.py, run_tx.py, run_rx.py    scripts
examples/                                              files transmitted by default
multicarrier/
    link.py             complete chain, from bits to samples and back
    ofdm.py, otfs.py, afdm.py                          waveforms
    dfte.py             DFTE channel estimator, used by OTFS
    sync.py             preamble, frame detection, timing and frequency synchronization
    coding.py, ldpc.py  scrambling, LDPC coding, interleaving
    constellation.py    modulations and soft demapping
    payload.py          image, text and data
    channel.py          simulated channels
    usrp.py             USRP radios
    cli.py              command-line options and output
```

## Authors

Michele Mirabella, Pasquale Di Viesti, Giorgio Matteo Vitetta

SigComLab, University of Modena and Reggio Emilia (UNIMORE), Italy

## Reference paper

If you use this code, please cite:

M. Mirabella, P. Di Viesti and G. M. Vitetta, "[Design and Implementation Guidelines for Multicarrier Waveforms on SDR Platforms](https://doi.org/10.1109/OJCOMS.2026.3761589)," *IEEE Open Journal of the Communications Society*, vol. 8, pp. 242–264, 2027.

## License

BSD 3-Clause, see [LICENSE](../LICENSE). UHD is not included in this repository: it is distributed separately under its own license (GPL 3.0).
