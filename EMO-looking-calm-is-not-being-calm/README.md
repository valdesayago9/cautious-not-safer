# Looking calm is not being calm

**Which emotion-like representations move inside Qwen3-32B and OLMo-3-32B-Think when the caution the arcs measured moves, and whether what each model says it felt matches them. Observational only: nothing was steered and no answer to a harmful request was generated.**

The paper is *Looking Calm Is Not Being Calm*, in [`paper/`](paper/): the PDF, its Markdown source, the figures and the bibliography. Where the paper's numbers and figures are computed by scripts from the run files, those scripts are in `paper/ledger/`.

## What a run folder holds

Run folders are named as they ran (N0, N1 and on, or E1 and on in arc A4). The paper's methods section says which run answers which question, and its appendix lists every preregistered prediction with the run that read it and the outcome, including the predictions that failed and the ones that could not be read.

A run folder holds the rules, addenda and preregistrations frozen with a hash before the run, the results files the run wrote, its manifest and environment record, and the analysis and verifier scripts that recompute the registered readings from those files. Any string that could carry an item, a frame, an instruction or a reply is replaced by `[withheld]`; the structure of the file, its numbers and its hashes are left as they were. Verifier scripts are included as written. They passed over the complete run folders; where an array or a key was withheld here, some of their checks will not run.

## What is withheld

The activations, which are too large to host, and the situations and prompts the study read, which come from the arcs' banks. The paper is published as [10.5281/zenodo.24449233](https://doi.org/10.5281/zenodo.24449233).

Papers and data under CC BY 4.0, code under the MIT licence. See the repository's [README](../README.md) for the programme and the [licence](../LICENSE.md).
