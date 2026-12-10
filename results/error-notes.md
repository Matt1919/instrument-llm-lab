# Reading the scores

The strict score describes a downstream record importer. It also catches substantive mistakes. The first responses below are from the frozen set, with identical evidence and prompt across configurations.

| Case | What the model produced | Interpretation |
|---|---|---|
| T01 · Keysight FETC? | Both ordinary configurations wrote `FETCh?` and changed the key `clears_memory` to `cleans_memory`. | The long SCPI spelling is valid. The task requested the abbreviated spelling and a specific schema. This failure is not evidence of an unrecognized instrument command. |
| R07 · screenshot destination | Both ordinary configurations said an HMC8012 screenshot could be stored internally. | A factual error. In the cited manual section, settings may be stored internally but screenshots require USB storage. |
| R11 · frequency limits | FP16 selected the 2 A row (5 Hz to 5 kHz). NF4 selected the 20/200 mA row and returned 10 kHz as the upper limit. | Lower precision changed a range-dependent decision. The schema also required numeric values in Hz. |
| R12 · dimensions | NF4 returned 88 mm for the width and 222 mm for the height. | Both numbers appear in the evidence. Their assignment to axes is wrong. |

These cases can be selected in the interactive results. Each case links to the original page. The repeat runs measure timing stability on the same questions.
