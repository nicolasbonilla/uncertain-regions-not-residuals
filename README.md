<div align="center">

# Neural pre-decoders for quantum error correction should forward uncertain regions, not residuals

**Nicolás Bonilla Vargas**<br>
Universidad Nacional de Colombia, Bogotá, Colombia · SRH University, Munich, Germany · Daita AI, Munich, Germany

[![Paper](https://img.shields.io/badge/paper-PDF-b31b1b.svg)](paper/main.pdf)
[![Supplemental Material](https://img.shields.io/badge/supplement-PDF-b31b1b.svg)](paper/supplement.pdf)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25726363.svg)](https://doi.org/10.5281/zenodo.25726363)
[![Code: MIT](https://img.shields.io/badge/code-MIT-green.svg)](LICENSE)
[![Paper and data: CC BY 4.0](https://img.shields.io/badge/paper%2C%20data-CC--BY--4.0-lightgrey.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](requirements.txt)

[Try it](#try-it-in-a-minute) · [Use it](#put-it-between-your-own-two-decoders) · [Released networks](#with-a-released-network) · [Why](#why-leftovers-cannot-work) · [How](#how-the-doubts-are-found) · [Cost](#what-it-costs) · [Limits](#limits) · [Cite](#cite)

</div>

A quantum computer has to decode its errors as fast as they arrive. A common plan: a small neural network clears the easy errors, and a slower, better decoder gets **what is left over**.

**What is left over is the wrong thing to pass on.** A network that sees only its neighborhood also clears events that belonged to a larger error, and nothing in what it leaves shows it. No decoder behind it can repair that. Let the network forward its **uncertain regions** instead, its *doubts*: the few rounds in which its answer may be wrong, with all their events. Then the loss becomes a gain. Nothing is trained again.

<p align="center"><img src="docs/img/outcome.png" width="620" alt="Logical errors of two released networks with a strong decoder behind them, compared with this decoder alone: with the leftovers passed on 34 and 11 per cent more, with the doubts passed on 4 and 8 per cent fewer"></p>

<p align="center"><img src="docs/img/handon.png" width="940" alt="One recorded run of a processor: 174 events, the 8 that the network leaves, the 54 of the rounds around a doubt, and the two signs that find them; two sets of three faults that leave the same event"></p>

On recorded runs of a [superconducting processor](https://doi.org/10.1038/s41586-024-08449-y), distances 5 and 7, up to 50 cycles, with two released networks as they are:

| first stage | passes on | errors, relative to the strong decoder alone | events that the strong decoder sees |
|---|---|---:|---:|
| none | everything | 1 | 100 % |
| network *Fast* | leftovers | 1.34 | 5 % |
| network *Fast* | **doubts** | **0.96** | 17 % |
| network *Accurate* | leftovers | 1.11 | 3 % |
| network *Accurate* | **doubts** | **0.92** | 12 % |

*The strong decoder is the correlated matching of [PyMatching](https://github.com/oscarhiggott/PyMatching). 740,000 runs for each network. The networks are [NVIDIA's open pre-decoders](https://arxiv.org/abs/2604.12841).*

- **In front of the best ensemble of matchings** that is deposited for all run lengths, Accurate still lowers the errors by 1.2 % on 500,000 runs new to it, and the ensemble decodes 37 % of the events. A better ensemble, deposited for some lengths, keeps its errors.
- **Two numbers per round find the doubts**, calculated after the network from what it cleared and what it left. They need no access to the network.
- **The steps behind the network together take 0.28 to 0.63 times as long as one strong decoding**, on one processor core, distances 7 to 21. The network itself is not counted.
- **It comes with a guarantee.** After a last check, one round of comparisons between neighboring detectors, every set of fewer than *d*/2 faults that the strong decoder corrects stays corrected.
- **It holds in larger codes** if the zone around a doubt grows with the code. In simulated codes of distance 13 and 17 the pair is as accurate as the strong decoder; there the leftovers cost 3.4 and 6.5 times the errors.
- **It does not need a network.** Behind a rule of a few lines that nobody trained, the pair gave another answer than the strong decoder in 10 of 2,250,000 runs. How much work is saved depends on how good the first stage is.

## Try it in a minute

```bash
git clone https://github.com/nicolasbonilla/uncertain-regions-not-residuals.git
cd uncertain-regions-not-residuals
pip install -r requirements.txt                    # numpy, scipy, numba, stim, pymatching

python examples/01_leftovers_or_doubts.py          # a first stage written by hand, no network needed
```

```text
distance 5, noise 0.004, 100000 runs, 35 s

                                       errors    ratio    strong decoder sees
strong decoder alone                      597    1.000                100.0 %
first stage, leftovers passed on          929    1.556                 55.1 %
first stage, doubts passed on             598    1.002                 32.6 %
```

The first stage of this example clears every fault that stands alone and leaves the rest. It is the smallest thing that does the job of a pre-decoder, and its leftovers already cost half as many errors again. A trained network clears more and is in doubt less often, so the strong decoder sees a smaller part.

## Put it between your own two decoders

```python
from doubts import Pair

# dem:   detector error model of your experiment (Stim), with decomposed errors
# first: your first stage, a function from events to a 0/1 table of the faults that it clears
# layer: the round of every detector
pair = Pair(dem, first, layer)
r = pair(events)                     # one row per run

r.answer                             # the logical bit of every run
r.doubt                              # the rounds in doubt, run by run
r.share                              # the part of all events that the strong decoder had to see
```

The strong decoder is correlated matching unless you give another one, `Pair(..., strong=...)`: any object with the two functions of [`Strong`](doubts/rule.py). `G` is the threshold of the first sign (half of the weighted distance), `z` the number of rounds that are passed on before and after a doubt (half of the code distance, but at least four).

## With a released network

The weights are not part of this repository. Download them from their makers ([Fast](https://huggingface.co/nvidia/Ising-Decoder-SurfaceCode-1-Fast), [Accurate](https://huggingface.co/nvidia/Ising-Decoder-SurfaceCode-1-Accurate)) and give the path of the file:

```bash
python examples/03_released_network.py ising_decoder_surface_code_1_fast_r9_v1.0.77_fp16.safetensors
```

```text
distance 7, noise 0.005, 20000 runs, 211 s

                                       errors    ratio    strong decoder sees
strong decoder alone                      179    1.000                100.0 %
first stage, leftovers passed on          280    1.564                  4.0 %
first stage, doubts passed on             179    1.000                 10.1 %
```

[`released_network/`](released_network/) reads the file and runs the network with NumPy, or several times faster with PyTorch if it is installed.

## Why leftovers cannot work

Take a shortest path of faults from one side of the code to the other and cut it into three parts: one fault *E*, and two sets *A* and *B* with fewer than *d*/2 faults each. Next to *E* the first stage sees on *A* exactly what it would see on *E* alone, and clears it. Then *A* leaves the same events as *B*. But the two need opposite answers.

```bash
python examples/02_twins.py
```

```text
distance 7; the path has 7 edges, E is edge 1

                                               A                B               
faults (edges of the path)                     2 3 7            4 5 6           
events                                         3                2               
events that the first stage leaves             1                1               
   the same ones: True
strong decoder alone                           right            right           
first stage, leftovers passed on               right            WRONG           
first stage, doubts passed on                  right            right           
```

This is Theorem 1 of the paper. It holds for every code and every local first stage, trained or not, and whatever comes second. In the surface code a first stage that clears every isolated fault, also next to the sides, and loses nothing has to see half of the code distance. For the two released networks this forces a loss from distance 19 and 27 on. In the small codes of the processor it is not forced but measured. The confidence of the network does not help either: around *E* it is as sure as it would be if *E* were alone.

## How the doubts are found

1. Plain matching explains what the network left. Together with what the network cleared this is a complete correction.
2. **Would another answer cost much more?** For every round, δ is the extra weight of the cheapest explanation of the leftovers that gives the other answer by a path that ends in this round.
3. **How few faults would be enough to make it wrong?** For every round, the margin ρ is the least weight that the faults on one path must have if the complete correction is wrong.
4. Where δ or ρ is small, and at least four rounds before and after, the corrections of the network are taken back, and the strong decoder answers with all events of these rounds and with what is left elsewhere.
5. The final correction is checked, now by counting faults. If fewer than *d*/2 faults on one path would be enough to make it wrong, the strong decoder gets the whole run.

If neither number is small, a wrong answer needs faults of half the distance on one path *and* mistakes of the network on more than half of the same path. Both numbers come from short searches in tables of distances ([`doubts/signs.py`](doubts/signs.py)); no second matching is needed except in a few runs.

<p align="center"><img src="docs/img/doubts.png" width="940" alt="Errors relative to the strong decoder against the share of the events that it sees, for leftovers, for leftovers with a zone around them and for rounds around a doubt, with both networks; the share against the length of the computation"></p>

## What it costs

Time on one core of a cloud server, in units of one correlated matching of all events, with Fast as the first stage. The network itself is not included; its makers report 1.9 to 2.6 µs per round on a graphics processor.

| runs | distance | leftovers | the two signs | second call | last check | **together** |
|---|---:|---:|---:|---:|---:|---:|
| processor, 10 cycles | 7 | 0.08 | 0.12 | 0.17 | 0.06 | **0.43** |
| processor, 30 cycles | 7 | 0.06 | 0.19 | 0.24 | 0.07 | **0.55** |
| processor, 50 cycles | 7 | 0.05 | 0.24 | 0.26 | 0.07 | **0.63** |
| simulated, 0.5 % noise | 9 | 0.07 | 0.11 | 0.16 | 0.08 | **0.41** |
| simulated, 0.3 % noise | 13 | 0.03 | 0.12 | 0.02 | 0.11 | **0.28** |
| simulated, 0.5 % noise | 13 | 0.05 | 0.16 | 0.18 | 0.10 | **0.49** |
| simulated, 0.3 % noise | 17 | 0.03 | 0.19 | 0.02 | 0.14 | **0.38** |
| simulated, 0.5 % noise | 17 | 0.04 | 0.12 | 0.19 | 0.08 | **0.42** |
| simulated, 0.3 % noise | 21 | 0.02 | 0.16 | 0.00 | 0.13 | **0.31** |
| simulated, 0.5 % noise | 21 | 0.03 | 0.13 | 0.22 | 0.06 | **0.43** |

## Limits

- How much is saved depends on the first stage. With plain matching in the place of the network, 40 % of the runs have to be passed on until the pair is as good as the strong decoder; with Fast it is 10 %.
- The last check would protect leftovers as well. The pairs then make 1.02 (Fast) and 0.95 (Accurate) times the errors of the strong decoder, which sees 21 and 15 % of the events. With the doubts both numbers are lower.
- The better the strong decoder, the smaller the gain, and the higher the threshold that it needs. In front of the best ensemble of matchings, deposited for a part of the runs, the errors stay as they are (1.001 times). There only work is saved.
- On hardware we could test distances 5 and 7. Larger codes are simulated, and there the zone around a doubt has to grow with the code.
- The times are those of a program on one core. A decoder that keeps pace with a quantum computer will run on other hardware.

## What is where

| | |
|---|---|
| [`doubts/`](doubts/) | the rule: the two signs, a first stage written by hand, the pair of decoders with its last check |
| [`examples/`](examples/) | the three programs above |
| [`released_network/`](released_network/) | reads the weights of the two released networks and runs them |
| [`tests/`](tests/) | the signs against a list of all paths, the last check, the twins: `python tests/test_all.py` |
| [`paper/`](paper/) | the paper and its Supplemental Material |
| [`predictions/`](predictions/) | what was written down before the networks were run, with the digests of the files |
| [`docs/REPRODUCE.md`](docs/REPRODUCE.md) | how to compute every number, table and figure again, and how to repeat a run; the programs and their results are in `processors/`, `theory/`, `runs/` and `results/` |

In the programs of the runs and in their results the margin ρ is called `room`, and `handed on` means passed on.

## Cite

```bibtex
@misc{bonillavargas2026uncertain,
  author = {Bonilla Vargas, Nicol\'as},
  title  = {Neural pre-decoders for quantum error correction should forward uncertain regions, not residuals},
  year   = {2026},
  doi    = {10.5281/zenodo.25726363},
  url    = {https://github.com/nicolasbonilla/uncertain-regions-not-residuals}
}
```

Code: MIT. Paper, data and documentation: CC BY 4.0. The recorded runs come from the public [deposit](https://doi.org/10.5281/zenodo.13273331) of their authors; the weights of the networks belong to their makers and are not redistributed.

The author conceived, directed and revised this work and takes full responsibility for its content. AI tools (Anthropic's Claude) were used as assistants in its preparation.
