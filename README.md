# What do AI-content detectors actually detect?

**A cross-modal audit of forensic signals, shortcuts and watermarks in images, speech, music and text.**

📄 **[Read the report (PDF)](REPORT.pdf)** · [Markdown source](REPORT.md)

This repository consolidates four open-source detectors that share one design and one evaluation protocol:

| Modality | Repository | Benchmarks |
|---|---|---|
| Images | [ai-image-detector](https://github.com/Patotricks15/ai-image-detector) | Wikimedia Commons camera photos vs SD / DALL·E / Midjourney / Bing / Copilot |
| Speech | [ai-speech-detector](https://github.com/Patotricks15/ai-speech-detector) | WaveFake, ASVspoof 2019 LA |
| Music | [ai-music-detector](https://github.com/Patotricks15/ai-music-detector) | SONICS (Suno, Udio) vs FMA |
| Text | [ai-text-detector](https://github.com/Patotricks15/ai-text-detector) | RAID (11 generators, 11 attacks) + KGW/Unigram watermarks |

![Cross-modal summary](figures/cross_modal_auc.png)

The same method (explainable NumPy statistics, a blind/shortcut baseline and a control) is applied to a different question in [llm-contamination-audit](https://github.com/Patotricks15/llm-contamination-audit): *was this benchmark in an LLM's training data?*

## Key findings

1. **Artefact thresholds do not transfer.** Rule-based verdicts are at chance in images, speech and music (AUC 0.34–0.59). Text is the exception (0.87): a reference LM measures something generator-agnostic.
2. **Shortcuts beat physics.**
   - WaveFake: a sample count divisible by 256 gives AUC 1.00.
   - ASVspoof: leading/trailing silence gives 0.88, and it survives Opus compression.
   - SONICS vs FMA: sample rate or bitrate gives 1.00.
   - Images: EXIF gives 0.94.
   - The paired RAID benchmark is the counter-example: its best shortcut reaches only 0.60.
3. **Strong but heterogeneous fingerprints.** Single signals reach AUC 0.87–1.00 against one generator and average out when generators are pooled.
4. **Bicoherence is lower for AI audio** in all three audio benchmarks. It is the only explainable direction that held everywhere.
5. **Unicode attacks are devastating and trivially defended.** Zero-width spaces drop text detectors to ~0.55; NFKC normalisation restores ~0.93.
6. **Watermarks are the only evidence with a controlled false-positive rate.** TPR is 0.96–0.98 with 0/48 false positives. An LLM paraphrase removes them, and a windowed test recovers spans diluted to 10% of a document.
7. **Four evaluation pitfalls we hit ourselves**, each of which inflated results:
   - leakage across transformed copies;
   - asymmetric compression history;
   - a re-exposed low-pass filter;
   - non-de-duplicated windowed watermark detection.

![Distribution shift](figures/robustness.png)

## Rebuild

```bash
python -m venv .venv && .venv/bin/pip install pypandoc_binary weasyprint matplotlib numpy
.venv/bin/python make_report.py          # figures from results.json + REPORT.pdf
```

Every number in `results.json` points to the executed notebook it was copied from.

## License

Text and figures: CC BY 4.0. Code (`make_report.py`): MIT.
