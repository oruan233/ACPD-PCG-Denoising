<h1 align="center">
  Adaptive Cycle-Prior Denoising of Heart Sound Signals
</h1>

<p align="center">
  <strong>Boqiu Shen<sup>1</sup></strong>
  &nbsp;·&nbsp;
  <strong>Xinxin Zhang<sup>1</sup></strong>
  &nbsp;·&nbsp;
  <strong>Zerui Li<sup>3</sup></strong>
  &nbsp;·&nbsp;
  <strong>Liudan Zhao<sup>4</sup></strong>
  &nbsp;·&nbsp;
  <strong>Xin Zhou<sup>5</sup></strong>
  &nbsp;·&nbsp;
  <strong>Guangtao Zhai<sup>2</sup></strong>
  &nbsp;·&nbsp;
  <strong>Menghan Hu<sup>1,*</sup></strong>
  &nbsp;·&nbsp;
  <strong>Kun Sun<sup>4,5,*</sup></strong>
</p>

<p align="center">
  <strong><sup>1</sup>East China Normal University</strong> &nbsp;&nbsp;
  <strong><sup>2</sup>Shanghai Jiao Tong University</strong> &nbsp;&nbsp;
  <strong><sup>3</sup>University of Wisconsin–Madison</strong>
  <br>
  <strong><sup>4</sup>Xinhua Hospital, Shanghai Jiao Tong University School of Medicine</strong> &nbsp;&nbsp;
  <strong><sup>5</sup>Engineering Research Center of Techniques and Instruments for Diagnosis and Treatment of Congenital Heart Disease, Ministry of Education</strong>
</p>

<p align="center"><sup>*</sup>Corresponding authors</p>

<p align="center">
  <a href="https://www.python.org/"><img alt="Python" src="https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white"></a>
  <a href="#"><img alt="Built with" src="https://img.shields.io/badge/built%20with-NumPy%20%7C%20SciPy-8CAAE6?logo=scipy&logoColor=white"></a>
  <a href="#"><img alt="Task" src="https://img.shields.io/badge/task-PCG%20denoising-8A2BE2"></a>
  <a href="https://www.apache.org/licenses/LICENSE-2.0"><img alt="License" src="https://img.shields.io/badge/License-Apache_2.0-blue.svg"></a>
  <a href="#"><img alt="Paper" src="https://img.shields.io/badge/Paper-research%20manuscript-b31b1b.svg"></a>
</p>

<p align="center">
  <b>Denoising heart sounds (phonocardiograms) with an adaptive cardiac-cycle prior.</b>
</p>

<p align="center">
  If you have any questions, please contact
  <strong>Boqiu Shen</strong> (3392937082@qq.com) or
  <strong>Menghan Hu</strong> (mhhu@ce.ecnu.edu.cn).
</p>

---

## ✨ Introduction

Breathing, speech and friction can mask quieter parts of a phonocardiogram
(PCG) even after band-pass filtering. **Adaptive Cycle-Prior Denoising (ACPD)**
uses the tendency of heart sounds to recur at similar phases of each cardiac
cycle. It estimates those cycles from a single noisy recording and selectively
adds recurring detail back to an S1/S2 template. Inference requires no
training data, learned weights or external segmenter.

---

## 🧠 Method

```mermaid
flowchart TD
    A["Noisy PCG · 2 kHz · 25–400 Hz"] --> B["S1/S2 anchors and trimmed-mean template"]
    A --> C["Align 80–350 Hz residuals by cardiac phase"]
    B --> C
    C --> D["Combine phase score and sub-band evidence"]
    B --> E["Template + gated residual"]
    D --> E
    A --> F["Blend input and candidate · one weight per recording"]
    E --> F
    F --> G["Time-varying gate from anchors and envelope"]
    G --> H["Denoised PCG"]
```

1. **Template.** Align segments extending 80 ms on either side of each
   estimated S1/S2 anchor and take a trimmed mean across cycles.
2. **Residual reinjection.** Modulate phase energy by cross-cycle support,
   sign coherence and adjacent-cycle stability. Combine the resulting score
   with sub-band consistency to control how much residual detail to restore.
3. **Output synthesis.** A single weight blends the candidate with the
   band-limited input. A separate gate varies over time.

The [implementation equations](docs/VERSIONS.md#adaptive-phase-score-and-fusion)
give the multiplicative phase score used for the main results and explain how
it differs from the equal-weight expression in the initial manuscript.

---

## 📦 Datasets

The repository includes aggregate plot values. Audio, individual ratings
and training data are excluded. To evaluate ACPD, obtain the recordings
from their [original distributors](docs/DATASETS.md) under the applicable
licenses. For inference, supply your own WAV file.

---

## ⚙️ Installation & Usage

```bash
git clone https://github.com/oruan233/ACPD-PCG-Denoising.git
cd ACPD-PCG-Denoising

# Python 3.11 (existing environment)
pip install -e .

# Or create the supplied conda environment first
conda env create -f environment.yml
conda activate acpd
pip install -e .
```

### Choose the algorithm version

The default **data-adaptive version** corresponds to the ACPD row in the JBHI
main objective table. It uses recording-adaptive evidence gates, projected
residual gains and candidate-energy fusion. The historical fixed-parameter
implementation is retained with `--version fixed` or `version="fixed"`.
See [the source trace and version notes](docs/VERSIONS.md).

```bash
# Single file or folder; adaptive is the default
python scripts/denoise.py --input noisy.wav --output denoised.wav
python scripts/denoise.py --input path/to/wavs --output path/to/out_dir

# Historical fixed-parameter version
python scripts/denoise.py --input noisy.wav --output fixed.wav --version fixed

# Verify the release without downloading data
python tests/test_smoke.py
python tests/test_release.py
```

The file/array API converts multichannel input to mono, analyzes at 2 kHz and
returns audio at the input sample rate with the same number of frames.

```python
import soundfile as sf
import acpd

noisy, sr = sf.read("noisy.wav")
denoised, info = acpd.denoise_array(noisy, sr)
sf.write("denoised.wav", denoised, sr)

info = acpd.denoise_file("noisy.wav", "denoised.wav")
fixed, fixed_info = acpd.denoise_array(noisy, sr, version="fixed")
```

### Evaluation and cumulative ablation

```bash
# Start small on your reference recordings
python scripts/evaluate.py --data-root data/reference_wavs --output-dir outputs/synthetic --limit 1

# Real recorded-noise mixtures, using your downloaded noise clips
python scripts/evaluate.py --data-root data/reference_wavs --noise-manifest data/noise_manifests/noise_manifest.csv --noise-categories speech cough --output-dir outputs/real

# Cumulative template / reinjection / fusion / final-gate ablation
python scripts/reproduce_results.py --experiment ablation --data-root data/reference_wavs --output-dir outputs/ablation

# Apply the Table II synthetic schedule to your recordings (13 scenarios × 3 seeds)
python scripts/reproduce_results.py --experiment synthetic_noise --table-ii --data-root data/reference_wavs --output-dir outputs/table_ii_synthetic
```

Outputs include mixture-level metrics, recording-level means, per-dataset and
per-scenario summaries with bootstrap intervals, run settings and error logs.
See [data preparation](docs/DATASETS.md) and
[reproduction instructions](docs/REPRODUCIBILITY.md) for record manifests,
noise manifests, seeds and exact-table requirements.

The complete ACPD method requires NumPy, SciPy, librosa, SoundFile and
PyWavelets, with YAML and plotting support included in the environment.
It needs no deep-learning framework or learned weights. External baseline
training, MATLAB segmentation, raw datasets and physician rating records
are outside this algorithm release.

---

## 📊 Results

### Objective evaluation · Table II

Each original recording contributes one mean within its dataset. Both
conditions use controlled additive mixtures. The real-noise condition
adds separately recorded sounds to the reference PCGs.

<div align="center">

| Dataset / noise | ΔSNR (dB) ↑ | ΔSI-SDR (dB) ↑ | RMSE ↓ | MAE ↓ |
|---|:---:|:---:|:---:|:---:|
| PhysioNet / synthetic | **7.48** | **6.25** | **0.116** | **0.082** |
| PASCAL / synthetic | **7.79** | **6.69** | **0.108** | **0.067** |
| PhysioNet / real recorded | **6.11** | **4.54** | **0.129** | **0.083** |
| PASCAL / real recorded | **6.58** | **5.15** | **0.118** | **0.066** |

</div>

The [archived ACPD results](docs/VERSIONS.md#recording-counts-and-aggregation)
cover 3,240 PhysioNet and 78 PASCAL recording IDs. The initial manuscript
lists 2,740 PhysioNet candidates. The released schedule recreates the noise
conditions on the records you provide. It does not select a training or test split.

### Synthetic noise by input SNR · Figure 5

![Mean ΔSNR for six methods. SS-hybrid leads on AWGN and ACPD leads on APGN.](assets/dsnr_curve.png)

The [60 plotted means](assets/fig_dsnr_curve.csv) cover five input levels
for each noise family. The ten ACPD points pool both datasets and average
to **7.042 dB**. The ACPD synthetic row in Table II also includes three
additional pink-noise conditions at −6, −3 and 0 dB. See the
[scenario and seed details](docs/REPRODUCIBILITY.md#table-ii-schedules).

### Physician listening study · Figure 6e and Table V

![ACPD received 220 of 300 choices, LU-Net 50, SS-hybrid 23 and raw noisy 7.](assets/listening_preferences.svg)

Three physicians each reviewed 100 clips in a single-blind study. They
selected ACPD in **220 of 300 forced choices (73.3%)**. Its mean composite
rating was **3.56 ± 1.03 out of 5** (mean ± SD). These outcomes measure
listening preference and subjective quality. Diagnostic accuracy was not
evaluated.

To regenerate the two plots from the aggregate values, run
`python scripts/plot_dsnr_curve.py` and `python scripts/plot_listening_preferences.py`.

---

## 📝 Citation

If you find this work useful, please cite the paper (details will be finalized upon publication):

```bibtex
@article{shen2026acpd,
  title   = {Adaptive Cycle-Prior Denoising of Heart Sound Signals},
  author  = {Shen, Boqiu and Zhang, Xinxin and Li, Zerui and Zhao, Liudan and Zhou, Xin and Zhai, Guangtao and Hu, Menghan and Sun, Kun},
  journal = {IEEE Journal of Biomedical and Health Informatics},
  year    = {2026},
  note    = {Research manuscript}
}
```

---

## 🙏 Acknowledgements

This work is sponsored by the National Natural Science Foundation of China (No. 62371189). We thank the maintainers of the public PCG and noise datasets used in this work — PhysioNet/CinC 2016, PASCAL Archive, CirCor DigiScope 2022, Yaseen2018/OAHS, ICBHI 2017, DEMAND, and ARCA23K — for making their data publicly available.

---

## 📄 License

This project is released under the [Apache 2.0 License](https://www.apache.org/licenses/LICENSE-2.0). The public datasets referenced above remain under their own licenses and are **not** redistributed here.
