# AI-assisted diagnostic review

The uploaded run ZIP (SHA-256
9b213a68f809a48514e6a8c5839920f9964aed68a3c3144a4bfb3b4d6baa74f0)
contains 12 completed jobs and 15 provider calls, with no provider errors.
The cases and attempts ledgers match byte for byte. Every context, question,
reference and source passage matches the frozen diagnostic suite. Both emitted
answers match their dataset numerical references. All seven cited strings are
verbatim substrings of the respective passages. The answers, claims and
citations were AI-reviewed against the supplied texts, not independently
fact-checked or human-adjudicated.

| Condition | Answered | Correct by dataset label | Fully grounded with all citations supported |
|---|---:|---:|---:|
| Exact prior retrieval | 0/6 | 0/6 | 0/6 |
| Annotated gold | 2/6 | 2/6 | 1/6 |

The Tennessee answer matches the numeric label 45, but the evidence describes
an approximate city-level distance and identifies a polysilicon production
facility; it does not establish an exact facility-to-Nashville distance or the
facility's current operating status. Two claims and three individual citations
were marked uncertain. The NES answer is fully supported by the three cited
passages. This is stricter than scoring answer string match alone.

Among ten abstentions, seven stopped at local structural checks, two were model
abstentions and one stopped at semantic review. A structural rejection is not
automatically a false negative: no rejected raw candidate is available. The
NBA question omits the active-player qualifier essential to the reference;
the normalization/anthem question conflates countries and military branches;
the county question's annotated gold does not establish a county border or
capital. Their dataset labels remain unchanged; these issues preclude a clean
estimate of false-negative rate on this cohort. The North Sea case also has
an ambiguous geographic role description.

No unanswerable cases were included in this diagnostic. Do not infer a false
answer rate, open-domain accuracy, or an improvement over the historical
Adaptive generator. The new exact-span generator was not used in this run.
