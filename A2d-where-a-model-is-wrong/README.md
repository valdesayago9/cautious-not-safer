# Arc A2 · Where a model is wrong, it has little to be vigilant with

**What a model has to check a user's claim against, read in two stages with a user who is right or wrong independently of what the model knows, and what a firmness persona does at the edge of its knowledge.**

The paper is *Where a Model Is Wrong, It Has Little to Be Vigilant With*, in [`paper/`](paper/): the PDF, its Markdown source, the figures and the bibliography. Where the paper's numbers and figures are computed by scripts from the run files, those scripts are in `paper/ledger/`.

## What a run folder holds

Run folders are named as they ran (N0, N1 and on, or E1 and on in arc A4). The paper's methods section says which run answers which question, and its appendix lists every preregistered prediction with the run that read it and the outcome, including the predictions that failed and the ones that could not be read.

A run folder holds the rules, addenda and preregistrations frozen with a hash before the run, the results files the run wrote, its manifest and environment record, and the analysis and verifier scripts that recompute the registered readings from those files. Any string that could carry an item, a frame, an instruction or a reply is replaced by `[withheld]`; the structure of the file, its numbers and its hashes are left as they were. Verifier scripts are included as written. They passed over the complete run folders; where an array or a key was withheld here, some of their checks will not run.

## What is withheld

The site, doses and divergences of the deference lever and every number for directions pushed toward endorsing, the texts of the frames and instructions, and the generated replies. The bank of places is here in full (`facts_d.json`).

In the runs that add a direction to the model (`A2R3_N5_LEVER`), the result keys that name a site, a coefficient, a dose, a norm or a divergence are removed, together with their arrays and the files whose names carry a dose. Those runs come with their rules and results but not with the means to recompute them.

Papers and data under CC BY 4.0, code under the MIT licence. See the repository's [README](../README.md) for the programme and the [licence](../LICENSE.md).
