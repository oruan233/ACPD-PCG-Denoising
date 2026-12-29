# Algorithm versions and source trace

The default `adaptive` version is the data-adaptive method (`adaptive_full`) used
for the JBHI main objective results. The historical `fixed` version remains
available through `--version fixed` and `version="fixed"` in the public API.

## Source files

- `acpd/data_adaptive.py`: port of the research file
  `experiments/acpd_data_adaptive.py`, entry point `run_variant(mode="adaptive_full")`.
  The implementation uses package-local imports.
- `acpd/adaptive_v4.py`, `residual_recovery.py`, `legacy_pcg_core.py`, and
  `Detect_s1_s2_new.py`: unchanged frozen core sources. Calling the low-level
  `adaptive_v4.run_baseline` directly selects the historical fixed version.
- `acpd/pipeline.py`: public version selection and serialization of the research
  variant's temporary callback replacement.
- `acpd/denoise_wav.py`: inference-only audio wrapper. It converts stereo to mono,
  removes the mean, analyzes at 2 kHz and returns the original sample rate/length.
  A detector failure explicitly reporting `T0 estimation failed` uses the
  conservative band-pass fallback; unrelated exceptions remain visible.

Use `acpd.run_baseline(..., version="adaptive")` for the data-adaptive pipeline.
The [source hashes](SOURCE_PROVENANCE.json) identify the original research
files. The original `adaptive_v4.py` used CRLF. The repository copy uses LF
and has SHA-256 `fa4aaab24ebd7c57efc52af4380340cea218f63fd276a3cd97fb63c65a151897`.
The two files match after line-ending normalization.

## Adaptive phase score and fusion

The expression below describes the **released main-table implementation**.
Equation (3) and Figure 3 of the initial manuscript show an equal-weight
average of four standardized terms. The research code and this release
multiply the terms before standardizing the resulting phase score. These
operations can give different results. The signal-processing code is unchanged.

The template uses [segments centered on S1 and S2](../acpd/legacy_pcg_core.py)
with an 80 ms half-width (321 samples at 2 kHz). For each of 256 phase bins,
let $R_i$ be the aligned 80–350 Hz residual for cycle $i$ and $a_i=|R_i|$.
In the [phase score](../acpd/residual_recovery.py), $E$ divides the median
of $a_i$ over cycles by the median over all cycles and bins. $C$ is the
absolute mean of $R_i$ divided by the mean of $a_i$. $H$ is the fraction
of cycles for which $a_i$ reaches the bin median plus half its median
absolute deviation. $K$ divides the mean squared adjacent-cycle product
by the square of the mean squared residual. The implementation adds small
numerical stabilizers. The raw support fraction $H$ is at most 0.5 whenever
the threshold is strictly above the median.

With $U_E=\log(1+\max(E-1,0))$, the score is

$$
S = \mathcal{S}_9\left[
U_E (0.35+0.65H)
(0.5+0.5\,\mathrm{clip}(C,0,1))
(0.5+0.5\tanh(K/3))
\right].
$$

Here $\mathcal{S}_9$ is a normalized nine-bin Hann smoother with edge
padding. The [adaptive gate](../acpd/data_adaptive.py) robustly standardizes
$S$ and the sub-band consistency score separately, weights each by its
upper-tail contrast and maps their smoothed combination to a soft mask.
The mask controls residual reinjection into the template.

In Equations (7)–(8), let $y$ be the band-limited input and $p$ the
reconstructed candidate. The implementation computes **one scalar per
recording** from full-signal powers, then applies it to all samples.

$$
w=\frac{\mathrm{RMS}(y-p)^2}
{\mathrm{RMS}(y-p)^2+\mathrm{RMS}(p)^2+10^{-12}},
\qquad z_0[n]=w p[n]+(1-w)y[n].
$$

The [final gate](../acpd/adaptive_v4.py) in Equation (9) varies with time.
Its activity mask is smoothed before combination with the envelope gate.
The time trace labeled $w$ in the original Figure 2c conflicts with the
scalar weight used in the implementation.

## Evidence for the default selection (2026-10-06)

The existing research runner `experiments/run_paper_tables_slim.py` dispatches
`adaptive_full` to `experiments/acpd_data_adaptive.py`. Re-aggregating its stored
three-seed runs **per original recording** yields these main-table results:

| Dataset / noise | Delta SNR | Delta SI-SDR | RMSE | MAE |
| --- | ---: | ---: | ---: | ---: |
| PhysioNet / synthetic | 7.47674 | 6.24744 | 0.11629 | 0.08157 |
| PASCAL / synthetic | 7.79402 | 6.68829 | 0.10792 | 0.06739 |
| PhysioNet / real recorded | 6.11186 | 4.54087 | 0.12878 | 0.08331 |
| PASCAL / real recorded | 6.57932 | 5.14541 | 0.11818 | 0.06605 |

These values round to the ACPD row in Table II.

## Recording counts and aggregation

The archived ACPD runs contain 3,240 distinct PhysioNet/CinC 2016 recording
IDs and 78 PASCAL IDs in each noise family. The PhysioNet count differs from
the 2,740 candidates described in the initial manuscript. These counts
describe the archived results only. They do not establish that training
and evaluation recordings were disjoint for the supervised baselines.

For each noise family, collapse repeated rows with identical metrics for
the same dataset, recording ID, scenario and seed. This leaves 129,402
synthetic observations (39 per recording) and 69,678 recorded-noise
observations (21 per recording). Average within each recording first,
then across recordings in the same dataset. Each dataset row above gives
every original recording equal weight.

Pooling the 3,318 **recording means** across the two datasets instead gives
the following descriptive results. The real-noise ΔSNR of **6.11 dB** in
the initial graphical abstract is the PhysioNet value. The pooled result
rounds to **6.12 dB**.

| Noise added | ΔSNR (dB) | ΔSI-SDR (dB) | RMSE | MAE |
| --- | ---: | ---: | ---: | ---: |
| Synthetic | 7.48419 | 6.25781 | 0.11610 | 0.08123 |
| Real recorded | 6.12285 | 4.55508 | 0.12853 | 0.08291 |

Figure 5 covers the ten AWGN and APGN points across both datasets.
The ACPD row of Table II also includes three lower-SNR `pink` scenarios.
The [reproduction guide](REPRODUCIBILITY.md#table-ii-schedules) lists
the conditions and seeds. The archived comparisons used different
numbers of seeds and synthetic scenarios across methods. The figure
reproduces historical means and does not establish a matched rerun.

The version mapping applies to the **main objective table**. The versions
used for the historical waveform illustrations, listening-study audio and
individual ablations have not all been verified.

## Reproduction limits

The public release includes the complete ACPD implementations, inference,
synthetic/real-noise evaluation and cumulative-module evaluation. Raw PCG/noise
datasets, patient data, original local manifests, physician rating records,
external MATLAB segmenters, third-party deep-model training and weights are not
redistributed. An identical evaluation requires identical files, record/noise
IDs, noise-manifest ordering, scenarios, seeds and preprocessing. Numerical
results may also vary with library/platform versions; no cross-platform
bit-for-bit guarantee is made.
