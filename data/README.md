# Evidence and evaluation

These are author-written evidence cards based on public instrument documentation. Each case records a document key, a one-based **PDF page** (which can differ from a printed page), a section, English facts, a Chinese request and typed answer fields. Look up the official document URL in [source-urls.json](source-urls.json). Vendor documents and model weights are obtained separately.

| Key | Source | Use |
|---|---|---|
| K_FACT | Keysight Truevolt product fact sheet, 5991-2110EN, October 2020 | Developer questions about adjacent models |
| K_DATA | Keysight Truevolt data sheet, 5991-1983 | Developer overview and separate held-out general characteristics |
| K_MAN | Keysight Truevolt operating and service guide, 9018-03876 | Held-out command references and disjoint calibration pages |
| H_MAN | HIOKI DM7275/76 instruction manual, DM7275A961-04 | Developer and held-out pages from different sections |
| H_CAT | HIOKI DM7275/76 series brochure | Background reading |
| R_DATA | HMC8012 data sheet, HMC8012E/170613 | Held-out manufacturer |
| R_MAN | R&S HMC8012 user manual, version 06 | Held-out documentation/storage questions |

The following SHA-256 checksums identify the retrieved reference files. HIOKI pages were checked in the online PDF. The URLs and manual revision identify that source.

| File | SHA-256 |
|---|---|
| K_FACT | e3ea07a6ec2d89023afd933e685fd5a275b5ee030bc9013b483eda3dea3babf4 |
| K_DATA | 6f8ff9debdd277e241c59684b1612d883a9d352230bfbe410fa3ebeAD3fbab7c |
| K_MAN | 837f727ea1be86ee84910e462904957cc55d80fde7cf27b106b0eeacd645bcca |
| R_DATA | 0b4834126aa4126a36af43e7d681a56d3f7eaab5b1c506f4ae09b838ef1b5066 |
| R_MAN | 0190297e635210144f4bcce363fb8ca5fffa861c19a23e4d2e24e5b385e6da13 |

## Scoring

12 cases were used for prompt development. The 24 frozen cases comprise 12 new facts from Keysight/HIOKI and 12 from R&S. Adjacent questions can share a table. Case counts describe this collection. The prompt receives an evidence card and the requested keys. The app attaches its source link deterministically. This experiment measures reading a supplied excerpt. PDF search, OCR and instrument control are outside its evaluation.

A field must have the requested name, unit (encoded in the key), JSON type and value. Equivalent JSON numbers are accepted. A quoted number or boolean fails the schema. Unknown fields are JSON null. A single fenced JSON object is allowed, duplicate keys are rejected. A record edit also requires a Chinese note. The automatic score checks its presence. The [separate prose review](../results/note-review.md) evaluates the content of all ten frozen record-edit cases.

The held-out cases and expected answers were fixed before the four GPU measurements. The SHA-256 of the LF-encoded JSONL file is b107a20ab77144326e5596701013ef4163b3826e49dc09698f84c75f32607a66. Timing uses two warm repetitions per case within each configuration. Correctness uses the first repetition. Vendor names identify sources and imply no endorsement.

## Follow-up questions and display language

The [eight follow-ups](../experiments/data/fresh.jsonl) ask different questions about existing evidence cards. Each `source_card` points back to an original case. These eight were run in the paired speed study only. They did not change the frozen 24 or enter the development subset. [Inspect the four failures](../results/error-notes.md#additional-questions).

[English display text](english.json) covers the 44 questions and the written reviews. The authors' Chinese questions and the model's original responses remain available in the [interactive demo](https://matt1919.github.io/instrument-llm-lab/#cases). The translations are separate from the benchmark inputs. Free-form questions submitted to the local server do not enter the archived scores.
