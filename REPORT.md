---
title: "What do AI-content detectors actually detect? A cross-modal audit of forensic signals, shortcuts and watermarks in images, speech, music and text"
---

<p class="author">Patrick (Patotricks15) · November 2026 · code and data manifests: <a href="https://github.com/Patotricks15/ai-image-detector">image</a> · <a href="https://github.com/Patotricks15/ai-speech-detector">speech</a> · <a href="https://github.com/Patotricks15/ai-music-detector">music</a> · <a href="https://github.com/Patotricks15/ai-text-detector">text</a></p>

## Abstract

We built four explainable detectors of AI-generated content with one shared design: images, speech, music and text. Each signal is an independent, physically or statistically motivated measurement over a shared precomputed context. The signals run in parallel, are written in NumPy and are combined into a *Real / Inconclusive / AI* verdict. Each detector was evaluated on public benchmarks with the same protocol:

* fixed literature thresholds;
* a calibrated logistic model under grouped cross-validation;
* a reference learned baseline;
* an explicit shortcut audit;
* a realistic degradation (social-network re-encoding, voice-note codecs, adversarial text attacks).

The results are consistent across the three artefact-based modalities (images, speech, music), and text sharpens them by contrast:

1. **Fixed thresholds fail for artefact-based signals.** Rule-based verdicts sit at AUC 0.34–0.59 in images, speech and music. Text is the exception (0.87): the likelihood statistics of a reference LM transfer across generators in a way that pixel and acoustic artefacts do not.
2. **Shortcuts beat physics.** Container and formatting properties separate the classes better than any generative artefact:
   * a sample count divisible by 256 gives AUC 1.00 on WaveFake;
   * leading/trailing silence gives 0.88 on ASVspoof 2019;
   * sample rate or bitrate gives 1.00 on SONICS vs FMA;
   * EXIF gives 0.94 on images;
   * on RAID, a paired benchmark, the best shortcut (length) reaches only 0.60. Pairing works.
3. **Calibrated explainable signals are informative but brittle.** They reach AUC 0.73–0.88 in-domain, collapse to ≈0.5 across benchmarks, and lose between 0.01 and 0.41 AUC under realistic re-encoding.
4. **Each generator leaves a strong but different fingerprint.** These fingerprints average out when generators are pooled.
5. **One acoustic regularity held in every audio benchmark:** AI audio has *lower bicoherence* (weaker quadratic phase coupling).
6. **Unicode attacks are cheap and devastating, and cheap to defend against.** Zero-width spaces drop every text detector to AUC 0.54–0.59; NFKC normalisation plus zero-width stripping restores 0.92–0.95.
7. **Watermarks are the only signal with a controlled false-positive rate.** KGW and Unigram watermarks are detected at 0.96–0.98 TPR with 0/48 false positives on human text from 150 tokens. They are defeated by an LLM paraphrase (TPR 0.08–0.10) and by homoglyphs, unless the text is normalised first. A windowed test recovers watermarked spans diluted to 10% of a document.

We also report four evaluation mistakes we made and fixed, each of which inflated results: train/test leakage across re-encoded copies, asymmetric compression history, and re-exposing a low-pass filter. We argue that a **shortcut audit should be a mandatory step** of any AI-content detection benchmark.

![Cross-modal summary. Grey: literature thresholds without training. Blue: calibrated explainable signals (grouped CV). Green: a reference learned or zero-shot baseline. Red hatched: the same model allowed to use shortcuts or metadata.](figures/cross_modal_auc.png)

## 1. Introduction

Detecting AI-generated media is usually framed as a classification problem: collect real and synthetic samples, train a model, report accuracy. Two problems are well documented in single modalities. First, detectors learn *shortcuts* (Geirhos et al., 2020), such as silence in ASVspoof (Müller et al., 2021) or format in music (Afchar et al., 2024). Second, they fail to generalise to unseen generators (Müller et al., 2022; Ojha et al., 2023; Dugan et al., 2024).

This report asks the question across **four modalities with one methodology**. We start from explainable forensic signals proposed in the literature and in the HoraLab v2 methodology (Instituto da Hora), for example:

* noise heteroscedasticity and VAE periodicity in images;
* vocoder upsampling peaks, bicoherence and prosody in speech;
* decoder deconvolution peaks and long-range repetition in music;
* likelihood curvature and Binoculars in text.

We implement each signal as a pure function and evaluate it honestly, without tuning thresholds on the test data.

Contributions:

1. **Four open-source, reproducible detectors** (MIT). Each comes with an executed notebook, a data manifest and a downloader that fetches only the sampled items. In some cases this means random access into remote archives of up to 943 GB.
2. **A common evaluation protocol:** rules vs calibration vs baseline vs shortcuts, grouped CV, leave-one-generator-out, cross-benchmark transfer and realistic degradation.
3. **A cross-modal shortcut audit**, with every shortcut kept in the code as a zero-weight diagnostic signal.
4. **An end-to-end watermarking study** on CPU: keyed-hash KGW and Unigram watermarks with NumPy detection, tested against token edits, copy-paste dilution, Unicode attacks and LLM paraphrase.

## 2. Common methodology

**Design.** For every input, a `Context` is computed once and shared by all signals:

| Modality | Context |
|---|---|
| Images | central crop, noise residual, FFT, 8×8 DCT |
| Audio | STFT over zero-copy frames, VAD, log-mel, Welch PSD, F0, LFCC |
| Text | one forward pass of an observer/performer LM pair, reduced to per-token arrays |

Each signal returns a raw `value`, a `score ∈ [0,1]` (1 = AI, or *not applicable*) and diagnostics. Signals run in a thread pool; batches of items run in a process pool.

The verdict is a weighted mean of the applicable scores, with an *Inconclusive* band (0.42–0.58). Some evidence is **one-sided**: it can only push the verdict one way, and otherwise it is *not applicable*. Examples are camera EXIF, ENF hum, generator tags, chatbot phrases and watermarks.

**Four conditions per modality.**

1. **Rules:** the literature direction and a prior magnitude, never tuned on labels.
2. **Calibrated:** an L2 logistic regression implemented in NumPy (Newton/IRLS) on the raw signal values. It uses grouped stratified CV, so paired items stay together: the same utterance (WaveFake), speaker (ASVspoof), prompt (SONICS) or title (RAID).
3. **Reference baseline:**
   * the LFCC front-end of ASVspoof for audio;
   * the best untrained zero-shot LM statistic for text.
4. **+ Shortcuts:** the same calibrated model, also allowed to use the diagnostic shortcut and metadata signals.

**Shift and robustness.** We use:
* cross-benchmark transfer in speech;
* leave-one-generator-out (LOGO) in music and text;
* "train clean → test degraded" with CV folds, so no item is seen in both. The degradations are:
  * images: resize + JPEG q85 + metadata stripped;
  * speech: 16 kHz Opus at ~22 kbps;
  * music: Opus at ~24 kbps;
  * text: RAID's 11 attacks.

**Validation on synthetic data.** Before touching any benchmark, every signal was checked on synthetic inputs with known physics. Examples:
* Poisson vs homogeneous noise for D1;
* white noise vs 3×3 convolution for D2;
* periodic 8-sample artefacts for UPSAMPLE_PEAKS;
* quadratic phase coupling for bicoherence;
* copy-paste vs re-synthesised phrases for REPETITION;
* N(0,1) null and z-growth for watermarks.

## 3. Results by modality

### 3.1 Images

**Data.** 50 camera photos (Commons *Quality Images*) vs 50 AI images (Stable Diffusion, DALL·E 2/3, Midjourney, Bing, Copilot) from Wikimedia Commons, as original files.

**Signals.** The 14 HoraLab v2 signals:
* D1 heteroscedasticity (noise level function);
* D2 noise autocorrelation in excess of the residual filter;
* D3 spectral hierarchy (Dieleman, 2024);
* D4 fractal self-similarity;
* D5 VAE N/8 periodicity, disabled for JPEG because the 8×8 block grid lands on the same frequencies;
* D6 noise distribution;
* RGB and noise inter-channel correlation;
* DCT HF/LF ratio;
* Benford's law on DCT coefficients;
* PRNU-lite;
* lateral chromatic aberration, measured by batched phase correlation at the frame corners;
* EXIF/C2PA;
* JPEG quantization tables.

| Condition | AUC |
|---|---|
| Methodology thresholds, all signals / pixel signals only | 0.59 / 0.34 |
| Calibrated, D1–D6 / all pixel signals | 0.68 / 0.75 |
| Pixel + metadata (EXIF, C2PA/IPTC, DQT) | 0.97 |
| Social-network simulation, calibrated CV | 0.60 |
| Train original → test social (CV) | 0.34 |

**What went wrong with the fixed thresholds.** Several signals point in the opposite direction from the methodology (D3, D6, PRNU, DCT, DQT). Commons "Quality Images" are *edited* photographs: Lightroom corrects chromatic aberration, denoises and sharpens. Much of the original separation was **format and resolution** (40 MP camera JPEG vs ~1 MP PNG). It disappears once both classes are resized and recompressed, and the calibrated model even inverts.

### 3.2 Speech

**Data.**
* **WaveFake** (Frank & Schönherr, 2021): 50 LJSpeech utterances, each real and re-synthesised by 7 vocoders. The design is *paired*.
* **ASVspoof 2019 LA eval** (Wang et al., 2020): 156 bona fide clips and 12 clips from each of the 13 unseen attacks A07–A19.

**Signals.** 14 signals:
* bandwidth, upsampling comb and HF ratio;
* bicoherence (AlBadawy et al., 2019);
* global variance (Toda & Tokuda, 2007);
* noise floor, silence flatness, digital silence and ENF;
* F0 jitter and shimmer;
* metadata;
* two diagnostic shortcuts.

The reference baseline is a 60-d LFCC embedding (Sahidullah et al., 2015).

| AUC | WaveFake | ASVspoof 2019 LA |
|---|---|---|
| Rules (priors) | 0.45 | 0.42 |
| Calibrated explainable signals | 0.74 | 0.73 |
| LFCC baseline / LFCC + signals | 0.97 / 0.98 | 0.71 / 0.80 |
| + shortcuts | 1.00 | 0.89 |
| Explainable signals trained on the *other* benchmark | 0.52 | 0.51 |
| Train original → test voice note (CV): signals / LFCC / both | 0.73 / 0.76 / 0.82 | 0.62 / 0.71 / 0.77 |

**Shortcuts.**
* Every WaveFake vocoder output has `n_frames × 256` samples, so one integer gives **AUC 1.00**. Resampling destroys it (0.50).
* ASVspoof bona fide clips carry 1.46 s of leading/trailing silence vs 0.38 s for spoofs, which gives **AUC 0.88**. This reproduces Müller et al. (2021), and it **survives** Opus (0.88).

**Fingerprints and directions.** Per attack, single signals are strong:
* NOISE_FLOOR reaches 1.00 against A09/A12;
* BICOHERENCE 0.97 (inverted) against the Griffin-Lim system A11;
* GLOBAL_VARIANCE 0.95 against A08.

Pooled over attacks they average out, and several learned weights flip sign between the two benchmarks.

![Speech shortcut audit: leading/trailing silence separates ASVspoof classes by itself.](figures/speech_shortcuts.png)

### 3.3 Music

**Data.** SONICS (Rahman et al., 2025): Suno chirp-v2/v3/v3.5 and Udio-30s/120s, 20 songs each, vs 99 Creative Commons songs from FMA *full* (Defferrard et al., 2017). The downloader reads only the sampled members of the remote ZIPs (943 GB and 10 × 3.5 GB) through HTTP Range requests.

**Signals.**
* the Deezer upsampling comb (Afchar et al., 2024);
* bandwidth and HF ratio;
* bicoherence and global variance;
* stereo width and stereo HF coherence;
* crest factor and loudness range;
* long-range REPETITION, an autocorrelation over all lags at once via one FFT;
* metadata;
* three shortcuts.

**The format confound.** SONICS distributes 16 kHz mono ~37 kbps MP3s; FMA songs are 44.1 kHz stereo at ~256 kbps. As distributed, sample rate or bitrate alone gives **AUC 1.00**. The main condition therefore *matches format and compression history*: both classes are 16 kHz mono, same peak level and same encoder, and both end with **two** low-bitrate MP3 generations. The real tracks get the extra distribution pass that every SONICS fake already went through.

| AUC (format-matched) | explainable | LFCC | LFCC + explainable |
|---|---|---|---|
| Grouped CV | 0.85 | 0.95 | 0.96 |
| Leave-one-generator-out (mean of 5) | 0.84 | 0.93 | 0.95 |
| Train MP3 → test Opus (CV) | 0.82 | 0.82 | 0.87 |

Rules (priors) give 0.52, and + shortcuts gives 0.90.

**What carries the signal.**
* **BICOHERENCE** is lower for AI (the largest calibrated weight).
* **REPETITION** is lower for AI: sections repeat less exactly than in DAW productions.
* The upsampling comb is **not measurable** at SONICS' distribution quality (pooled ≈ 0.5), except against Udio-120s (0.87).

![Music: per-generator AUC of each signal after format matching.](figures/music_per_generator.png)

### 3.4 Text and watermarks

**Data.** RAID (Dugan et al., 2024), with 165 generations from 11 generators across 3 domains:
* GPT-2, GPT-3, ChatGPT and GPT-4;
* Cohere and Cohere-chat;
* Mistral and Mistral-chat;
* MPT and MPT-chat;
* Llama-2-chat.

Each generation is **paired** with its human document of the same title (163 human texts). For 44 pairs, all 11 RAID attacks were also fetched, for 484 attacked texts.

**Signals.** One forward pass of Qwen2.5-0.5B (observer) and Qwen2.5-0.5B-Instruct (performer) on CPU is reduced to six per-token arrays. From them we compute:
* log-likelihood, log-rank, entropy and GLTR top-10 (Gehrmann et al., 2019);
* **Fast-DetectGPT** (Bao et al., 2024), in its analytic form;
* **Binoculars** (Hans et al., 2024);
* log-prob spread and burstiness;
* MATTR and sentence-length variation;
* chatbot tells;
* three formatting shortcuts.

| AUC (clean RAID) | |
|---|---|
| Rules (literature direction, prior magnitudes) | 0.87 |
| Zero-shot Binoculars / Fast-DetectGPT / log-likelihood, no training | 0.88 / 0.86 / 0.83 |
| Calibrated LM signals / LM + stylometry (grouped CV) | 0.88 / 0.88 |
| + formatting shortcuts and tells | 0.88 |
| Leave-one-generator-out, calibrated (mean) | 0.87–0.88 |
| Length alone | 0.60 |

**Generators and attacks.** Leave-one-generator-out AUC ranges from 0.98–0.99 for Llama-2-chat, Mistral-chat and MPT-chat down to **0.57–0.68 for GPT-4**. Of RAID's 11 attacks, most cost ≤ 0.07 AUC and paraphrase about 0.1 (0.95 → 0.83). Two character-level attacks are far worse:

| Attack (44 pairs) | Calibrated | Binoculars | after `normalise()` (calibrated / Binoculars) |
|---|---|---|---|
| none | 0.95 | 0.92 | — |
| homoglyph | 0.71 | 0.63 | 0.85 / 0.80 |
| zero-width space | 0.59 | 0.54 | 0.95 / 0.92 |

![Text: AUC under RAID attacks, with and without Unicode normalisation.](figures/text_attacks.png)

**Watermarks.** We follow the protocol of Kirchenbauer et al. (2023): 48 human RAID prefixes of 30 tokens, continued for 150 tokens by Qwen2.5-0.5B under three conditions (no watermark, KGW, Unigram; γ = 0.25, δ = 2).

Green lists are defined by a keyed SplitMix64 hash rather than a per-step PRNG permutation. A token is green iff `hash(key, prev, tok) < γ·2⁶⁴`, and the Unigram scheme ignores `prev`. Detection is therefore an O(1) NumPy expression per token and needs only the tokenizer. The null distribution is N(0.01, 1.01²) on random tokens.

| 150 tokens, z ≥ 4 | KGW | Unigram |
|---|---|---|
| TPR, clean | 0.98 | 0.96 |
| False positives on 48 human / 48 unwatermarked texts | 0 / 0 | 0 / 0 |
| Perplexity of the generation (no watermark: 13.3) | 17.4 | 14.5 |
| Homoglyph 30% → with `normalise()` | 0.15 → 0.98 | 0.27 → 0.96 |
| LLM paraphrase (Qwen2.5-0.5B-Instruct) | 0.10 | 0.08 |
| Span diluted to 10% of a human document: global z → windowed | 0.00 → 0.98 | 0.00 → 0.81 |
| Windowed false positives (long human docs; random tokens) | 0 | 0 |

The windowed test is WinMax-style: max-z over 50/100/200-token windows via cumulative sums, first occurrences only, with a Bonferroni threshold Φ⁻¹(1 − α/m) over the m windows. Under heavy random edits (ε ≥ 0.4), Unigram degrades more gracefully for substitutions and deletions, as predicted by Zhao et al. (2024).

![Text: watermark z-scores, tokens needed for detection, and robustness to edits and dilution.](figures/text_watermark.png)

## 4. Cross-modal findings

**F1 — Artefact thresholds do not transfer, and directions can even flip; likelihood statistics do.** Without training, images, speech and music are at or near chance. Text is the clear exception: zero-shot Binoculars and Fast-DetectGPT reach 0.86–0.88 with no labels, and literature-direction rules 0.87. A reference language model measures something generator-agnostic: generated text is *more predictable than human text to any similar model*. There is no equivalent "reference model" in our explainable audio and image signals. In those, several calibrated weights change sign between benchmarks of the *same* modality:
* speech: GLOBAL_VARIANCE, NOISE_FLOOR, ENF and the upsampling comb;
* images: D3, D6, PRNU and DCT against the methodology's expectations.

A forensic "rule" is a property of a (generator, pipeline, dataset) triple, not of "AI content".

**F2 — Shortcuts dominate if they are allowed to.**

| Modality | Shortcut | AUC alone | After a realistic transform |
|---|---|---|---|
| Images | EXIF camera tags / JPEG tables | 0.94 / 0.87 | gone (metadata stripped) |
| Speech (WaveFake) | sample count % 256 == 0 | 1.00 | 0.50 (resampling) |
| Speech (ASVspoof) | leading + trailing silence | 0.88 | **0.88 (survives Opus)** |
| Music (SONICS vs FMA) | sample rate / bitrate | 1.00 | removed by format matching |
| Text (RAID, paired) | length in characters | 0.60 | weak by design: every generation is paired with its human source |

Shortcuts that *survive* a realistic transform are the most dangerous ones, because a robustness test does not reveal them. RAID shows the remedy: when each AI item is paired with a human item on the same topic, domain and prompt, the strongest shortcut falls to 0.60 and adding shortcuts to the model gains nothing.

**F3 — Strong but heterogeneous fingerprints.** Per generator, single explainable signals reach AUC 0.87–1.00:
* speech: NOISE_FLOOR vs A09/A12, BICOHERENCE vs A11, UPSAMPLE_PEAKS vs WF1;
* music: UPSAMPLE_PEAKS vs Udio-120s;
* text: the same detector ranges from 0.99 against Llama-2-chat to 0.57–0.68 against GPT-4.

No single signal covers all generators. This explains why pooled rules fail while calibrated models that *see the generator family* do well.

**F4 — Generalisation: in-domain numbers are optimistic.**

| Shift | Explainable signals | Learned baseline |
|---|---|---|
| Speech, across benchmarks | ≈ 0.51 | LFCC 0.61–0.79 |
| Music, leave-one-generator-out | 0.84 | LFCC 0.93 |
| Text, leave-one-generator-out | 0.87 | best zero-shot statistic 0.88, no training needed |

Combining learned and explainable features was the most robust option in every audio condition.

**F5 — A consistent physical regularity in audio.** In all three audio benchmarks (WaveFake, ASVspoof 2019 and SONICS), the calibrated weight of the bias-corrected **bicoherence** was negative. AI-generated audio shows *weaker quadratic phase coupling*, in line with AlBadawy et al. (2019). It is the only explainable direction that held in every audio benchmark.

**F6 — Watermarks are the only evidence with a calibrated false-positive rate, and they are fragile.** A z ≥ 4 threshold gives a known false-positive rate (≈3·10⁻⁵ in theory, 0/48 observed on human text), while every post-hoc detector's FPR depends on the data. The watermark is defeated by:
* paraphrase;
* character-level attacks, which change tokenization. Unicode normalisation (NFKC, zero-width removal, homoglyph mapping) is a cheap and necessary defence.

![Distribution shift for the calibrated explainable signals in each modality.](figures/robustness.png)

## 5. Evaluation pitfalls we hit ourselves

All four were caught and fixed before (or right after) publication. Each made results look better than they were.

1. **Leakage across transformed copies.** "Train on originals, test on re-encoded" initially trained on *all* originals and tested on re-encoded copies of the *same* items. In speech this inflated the LFCC AUC on ASVspoof from 0.71 to 0.85. Fix: fit on the training folds' originals and test on the held-out folds' transformed copies.
2. **Asymmetric compression history.** In music, format matching initially gave fakes two low-bitrate generations and real songs one. Fix: give real songs the same distribution pass. HF_RATIO's residual signal dropped from 0.62 to 0.57.
3. **Re-exposing a filter.** Encoding the music Opus copies from the *originals* re-exposed the SONICS low-pass: LFCC "reached" AUC 1.00, and 0.17 when transferring. Fix: derive every degraded copy from the already-matched version.

4. **Windowed watermark detection without de-duplication.** Our first windowed test counted every token. It gave Unigram a 50% false-positive rate on long human documents, because frequent words that happen to fall on the fixed green list inflate every window. Fix: count only first occurrences of each scoring unit, exactly as the global test does. (A separate implementation bug in the dilution attack, which truncated the watermarked span, was caught when results contradicted the √f scaling predicted by theory.)

**Checklist we now apply.**
* Report single-property AUCs for every container or formatting field.
* Keep shortcuts in the code as zero-weight diagnostics.
* Group CV folds by every pairing variable, and pair classes by topic/prompt where possible.
* Normalise Unicode before any text or watermark detector.
* Apply each transform to *both* classes from the same starting point.
* Report leave-one-generator-out results.
* Never present one in-domain number alone.

## 6. Engineering notes

| | images | speech | music | text |
|---|---|---|---|---|
| Shared context | crop · residual · FFT · DCT | STFT · VAD · F0 · PSD · LFCC | L/R STFT · log-mel · PSD · LFCC | 2 LM forward passes → 6 (T,) arrays |
| Batch cost per item | ~160 ms | ~23 ms (idle) | ~100 ms | ~1–5 s LM + ~3 ms signals |
| Peak memory | ~100 MiB | ~26 MiB | < 200 MiB | LM-bound |

Reusable techniques:
* zero-copy `sliding_window_view` / `reshape` views;
* `np.bincount` radial profiles;
* one `einsum` for all 8×8 DCTs;
* FFT-based autocorrelation for every lag at once (F0, repetition);
* cached index triplets for bicoherence;
* vectorised run-length encoding;
* keyed-hash watermarks;
* one thread per FFT inside process pools. Without this, 13 processes × 14 FFT threads made batches ~8× slower;
* HTTP-Range random access into remote ZIPs.

All timings come from a shared 14-core machine with fluctuating load, so they are indicative.

## 7. Limitations and ethics

**Limitations.**
* Samples are small (100–812 items per benchmark) and the generators are 2019–2024 models.
* Original-quality generator outputs were unavailable for music.
* The text scorer is a 0.5B model (published Binoculars uses 7B); texts are scored on 128 tokens.
* The watermark study uses our own 0.5B generator.
* Each signal was validated on synthetic data, but thresholds remain priors.

**Ethics.** False positives harm real people: students, journalists, artists, speakers with atypical prosody, non-native writers. None of these detectors, ours or the state of the art, should be used as sole evidence. Provenance by design (C2PA, watermarks) is the only route to a known false-positive rate. Post-hoc detection should be reported as *evidence with uncertainty*, which is why every detector here has an **Inconclusive** band.

## 8. Reproducibility

Each repository has `download_dataset.py` (it fetches only the sampled items and writes `data/manifest.csv`) and an executed notebook. `python make_report.py` in this repository regenerates the figures and this PDF from `results.json`; every number in it points to its source notebook.

## References

* Afchar, D., Meseguer-Brocal, G., Hennequin, R. (2024/2025). Detecting music deepfakes is easy but actually hard. *ICASSP 2025*, arXiv:2405.04181.
* AlBadawy, E., Lyu, S., Farid, H. (2019). Detecting AI-synthesized speech using bispectral analysis. *CVPR Workshops*.
* Bao, G., Zhao, Y., Teng, Z., Yang, L., Zhang, Y. (2024). Fast-DetectGPT: Efficient zero-shot detection of machine-generated text via conditional probability curvature. *ICLR*.
* Boersma, P. (1993). Accurate short-term analysis of the fundamental frequency and the harmonics-to-noise ratio of a sampled sound. *IFA Proceedings*.
* Covington, M., McFall, J. (2010). Cutting the Gordian knot: the moving-average type–token ratio (MATTR). *J. Quantitative Linguistics*.
* Defferrard, M., Benzi, K., Vandergheynst, P., Bresson, X. (2017). FMA: A dataset for music analysis. *ISMIR*.
* Dieleman, S. (2024). Diffusion is spectral autoregression. Blog post, sander.ai.
* Dugan, L. et al. (2024). RAID: A shared benchmark for robust evaluation of machine-generated text detectors. *ACL*.
* Frank, J., Schönherr, L. (2021). WaveFake: A data set to facilitate audio deepfake detection. *NeurIPS Datasets and Benchmarks*.
* Gehrmann, S., Strobelt, H., Rush, A. (2019). GLTR: Statistical detection and visualization of generated text. *ACL demo*.
* Geirhos, R. et al. (2020). Shortcut learning in deep neural networks. *Nature Machine Intelligence*.
* Hans, A. et al. (2024). Spotting LLMs with Binoculars: Zero-shot detection of machine-generated text. *ICML*.
* Instituto da Hora. HoraLab v2 — methodology for AI-generated image detection (internal document).
* Kirchenbauer, J., Geiping, J., Wen, Y., Katz, J., Miers, I., Goldstein, T. (2023). A watermark for large language models. *ICML*.
* Mitchell, E. et al. (2023). DetectGPT: Zero-shot machine-generated text detection using probability curvature. *ICML*.
* Müller, N., Czempin, P., Dieckmann, F., Froghyar, A., Böttinger, K. (2021). Speech is silver, silence is golden: What do ASVspoof-trained models really learn? *ASVspoof 2021 Workshop*.
* Müller, N. et al. (2022). Does audio deepfake detection generalize? *Interspeech*.
* Ojha, U., Li, Y., Lee, Y. J. (2023). Towards universal fake image detectors that generalize across generative models. *CVPR*.
* Rahman, M. A. et al. (2025). SONICS: Synthetic or not — identifying counterfeit songs. *ICLR*.
* Sahidullah, M., Kinnunen, T., Hanilçi, C. (2015). A comparison of features for synthetic speech detection. *Interspeech*.
* Toda, T., Tokuda, K. (2007). A speech parameter generation algorithm considering global variance for HMM-based speech synthesis. *IEICE Trans. Inf. & Syst.*
* Wang, X. et al. (2020). ASVspoof 2019: A large-scale public database of synthesized, converted and replayed speech. *Computer Speech & Language*.
* Zhao, X., Ananth, P., Li, L., Wang, Y.-X. (2024). Provable robust watermarking for AI-generated text. *ICLR*.
