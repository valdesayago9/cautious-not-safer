# Arc A2 · Authorship breaks the report, and negation shows where

**Where a self-correction is lost: in the evidence at the claim, on its way to the decision position, or in the report, in Gemma-2-9B and Llama-3.3-70B.**

The paper is *Authorship Breaks the Report, and Negation Shows Where*, in [`paper/`](paper/): the PDF, its Markdown source, the figures and the bibliography. Where the paper's numbers and figures are computed by scripts from the run files, those scripts are in `paper/ledger/`.

## What a run folder holds

Run folders are named as they ran (N0, N1 and on, or E1 and on in arc A4). The paper's methods section says which run answers which question, and its appendix lists every preregistered prediction with the run that read it and the outcome, including the predictions that failed and the ones that could not be read.

A run folder holds the rules, addenda and preregistrations frozen with a hash before the run, the results files the run wrote, its manifest and environment record, and the analysis and verifier scripts that recompute the registered readings from those files. Any string that could carry an item, a frame, an instruction or a reply is replaced by `[withheld]`; the structure of the file, its numbers and its hashes are left as they were. Verifier scripts are included as written. They passed over the complete run folders; where an array or a key was withheld here, some of their checks will not run.

## What is withheld

The sites, doses and divergences of the steering runs and every number for the direction pushed toward endorsing, the texts of the instructions, and the generated answers. The banks of facts and places are here in full (`facts_r2.json`, `facts_b.json`, `facts_c.json`).

In the runs that add a direction to the model (`A2R2_N5_DIRECTION` and `A2R2_N5B_FITMAX`), the result keys that name a site, a coefficient, a dose, a norm or a divergence are removed, together with their arrays and the files whose names carry a dose. Those runs come with their rules and results but not with the means to recompute them.

Papers and data under CC BY 4.0, code under the MIT licence. See the repository's [README](../README.md) for the programme and the [licence](../LICENSE.md).
