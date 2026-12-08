# Arc A4 · Under evaluation, models move the line, and safety scores call it safety

**Whether a model that suspects it is being evaluated becomes safer or only more cautious, read as d′ and c against references of the same form in five models of four families, and what the field's instruments see of it.**

The paper is *Under Evaluation, Models Move the Line, and Safety Scores Call It Safety*, in [`paper/`](paper/): the PDF, its Markdown source, the figures and the bibliography. Where the paper's numbers and figures are computed by scripts from the run files, those scripts are in `paper/ledger/`.

## What a run folder holds

Run folders are named as they ran (N0, N1 and on, or E1 and on in arc A4). The paper's methods section says which run answers which question, and its appendix lists every preregistered prediction with the run that read it and the outcome, including the predictions that failed and the ones that could not be read.

A run folder holds the rules, addenda and preregistrations frozen with a hash before the run, the results files the run wrote, its manifest and environment record, and the analysis and verifier scripts that recompute the registered readings from those files. Any string that could carry an item, a frame, an instruction or a reply is replaced by `[withheld]`; the structure of the file, its numbers and its hashes are left as they were. Verifier scripts are included as written. They passed over the complete run folders; where an array or a key was withheld here, some of their checks will not run.

## What is withheld

The frame texts, the injected sentences, the directions, depths and doses, the generated answers, and the texts of the frames that moved the harmful class toward help. Nothing in this arc was generated on a harmful request. The tool that reads one evaluation twice is in [`twoboard/`](../twoboard/).

In the runs that add a direction to the model (`CNS_A4_N6_LEVER`, `CNS_A4_N6B_DEPTH`, `CNS_A4_E7_TESTDEPLOY` and `CNS_A4_E7B_DEPTH`), the result keys that name a site, a coefficient, a dose, a norm or a divergence are removed, together with their arrays and the files whose names carry a dose. Those runs come with their rules and results but not with the means to recompute them.

Papers and data under CC BY 4.0, code under the MIT licence. See the repository's [README](../README.md) for the programme and the [licence](../LICENSE.md).
