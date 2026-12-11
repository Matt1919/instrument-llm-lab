# Can the revision note stand on its own?

The original score tests whether the JSON can be imported and whether a Chinese note is present. For example, NF4 gave the correct uptime fields for T03, then wrote *8 hours, 2 minutes, 13 seconds and 50 milliseconds*. The manual specifies *8 days, 2 hours, 13 minutes and 50 seconds*. The field score passes. The sentence would put the wrong time in a test record. [Inspect T03](https://matt1919.github.io/instrument-llm-lab/?case=T03&mode=nf4-solo)

This is a retrospective **Codex-assisted editorial review** of the first measured response for each of the 10 frozen record-edit questions. It has a single reviewer and no independent human rating. The reviewer read each Chinese note against its question, evidence and expected facts, giving no credit for values appearing only in adjacent JSON fields. Equivalent units and valid long/short SCPI spellings count equally in prose. Draft and ordinary decoding produced identical output for each reviewed answer at the same precision. They share a rating.

| Verdict | Criterion | FP16 | NF4 |
|---|---|---:|---:|
| Complete | States the requested correction with all essential facts, values and units | 4 | 6 |
| Partial | Supplies a correct part of the answer and leaves out an essential fact | 2 | 0 |
| Restates the task | Describes what to fix while omitting the corrected result | 3 | 2 |
| Incorrect | Makes a false claim about the result or its cause | 1 | 2 |

A false claim takes precedence over omissions. These counts describe the wording of 10 notes per precision. They do not change the frozen 24-question scores.

| Case | FP16 | NF4 |
|---|---|---|
| T01 · repeat reads | Incorrect | Complete |
| T03 · elapsed time | Partial | Incorrect |
| T05 · temperature limits | Restates the task | Complete |
| T07 · ordered interface | Partial | Incorrect |
| T10 · instrument mass | Complete | Complete |
| R02 · resistance reading rate | Restates the task | Restates the task |
| R04 · power consumption | Complete | Complete |
| R06 · accuracy conditions | Complete | Complete |
| R08 · storage capacity | Complete | Complete |
| R11 · frequency limits | Restates the task | Restates the task |

In R02 both precisions put the correct two-wire and four-wire rates into JSON. Both notes repeat the instruction to fix the record without stating the rates. Compare that with R04, where the note gives the typical and maximum wattage explicitly. [R02](https://matt1919.github.io/instrument-llm-lab/?case=R02&mode=fp16-solo) · [R04](https://matt1919.github.io/instrument-llm-lab/?case=R04&mode=fp16-solo)

[Verbatim notes and reasons for each verdict](note-review.json) · [Original benchmark scoring](../data/README.md)
