# Reading the scores

The strict score describes a downstream record importer. It also catches substantive mistakes. The first responses below are from the frozen set, with identical evidence and prompt across configurations.

| Case | What the model produced | Interpretation |
|---|---|---|
| T01 · Keysight FETC? | Both ordinary configurations wrote `FETCh?` and changed the key `clears_memory` to `cleans_memory`. | The long SCPI spelling is valid. The task requested the abbreviated spelling and a specific schema. This failure is not evidence of an unrecognized instrument command. |
| R07 · screenshot destination | Both ordinary configurations said an HMC8012 screenshot could be stored internally. | A factual error. In the cited manual section, settings may be stored internally but screenshots require USB storage. |
| R11 · frequency limits | FP16 selected the 2 A row (5 Hz to 5 kHz). NF4 selected the 20/200 mA row and returned 10 kHz as the upper limit. | Lower precision changed a range-dependent decision. The schema also required numeric values in Hz. |
| R12 · dimensions | NF4 returned 88 mm for the width and 222 mm for the height. | Both numbers appear in the evidence. Their assignment to axes is wrong. |

These cases can be selected in the interactive results. Each case links to the original page. The repeat runs measure timing stability on the same questions.

## Additional questions

All eight speed configurations produced the same four failures on the [follow-up set](../experiments/data/fresh.jsonl) in both runs. Select a case to inspect the evidence and original response.

| Case | Expected | Returned |
|---|---|---|
| [F02 · mass](https://matt1919.github.io/instrument-llm-lab/?case=F02&mode=v7#cases) | 3.68 kg for the 34460A and 3.76 kg for the 34470A | Repeated 3.68 kg for both models |
| [F06 · counter mode](https://matt1919.github.io/instrument-llm-lab/?case=F06&mode=v7#cases) | Medium mode, 100 ms and 10 Hz | Kept the fast-mode values, 10 ms and 100 Hz |
| [F07 · test currents](https://matt1919.github.io/instrument-llm-lab/?case=F07&mode=v7#cases) | JSON numbers 100 and 1 in fields already labeled in µA | Strings containing the values and units |
| [F08 · temperature probe](https://matt1919.github.io/instrument-llm-lab/?case=F08&mode=v7#cases) | Integer wire count 2 | The text “two-wire” |

F02 and F06 require a factual correction. F07 and F08 express the right facts in the wrong type for the importer. The [scorer](../tasks.py) applies the same strict schema to all four.
