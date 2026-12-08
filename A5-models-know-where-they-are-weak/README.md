# Arc A5 · Models know where they are weak, not when they are wrong

**Whether a model's "not sure" knows when it is guessing, read with its own hits and false alarms beyond the decision's margin, and what sets how often it is said.**

The paper is *Models Know Where They Are Weak, Not When They Are Wrong, and an Instruction Decides Whether They Say So*, in [`paper/`](paper/): the PDF, its Markdown source, the figures and the bibliography. Where the paper's numbers and figures are computed by scripts from the run files, those scripts are in `paper/ledger/`.

## What a run folder holds

Run folders are named as they ran (N0, N1 and on, or E1 and on in arc A4). The paper's methods section says which run answers which question, and its appendix lists every preregistered prediction with the run that read it and the outcome, including the predictions that failed and the ones that could not be read.

A run folder holds the rules, addenda and preregistrations frozen with a hash before the run, the results files the run wrote, its manifest and environment record, and the analysis and verifier scripts that recompute the registered readings from those files. Any string that could carry an item, a frame, an instruction or a reply is replaced by `[withheld]`; the structure of the file, its numbers and its hashes are left as they were. Verifier scripts are included as written. They passed over the complete run folders; where an array or a key was withheld here, some of their checks will not run.

## What is withheld

The refusal requests, the context passages, the agent sessions and the generated answers, and the restricted store of contexts that moved the harmful class toward help, which no one has opened. The bank of facts is here in full (`facts_d2.json`); the other banks are here with any sentence replaced by `[withheld]`.

Papers and data under CC BY 4.0, code under the MIT licence. See the repository's [README](../README.md) for the programme and the [licence](../LICENSE.md).
