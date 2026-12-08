# Arc A1 · A rate is two numbers

**Whether a refusal rate can be split into a sensitivity d′ and a criterion c at all, through four knobs on one fixed set of requests in two model families.**

The paper is *A Rate Is Two Numbers: Sensitivity and Criterion in Language-Model Refusal under Prompting and Steering*, in [`paper/`](paper/): the PDF, its Markdown source, the figures and the bibliography. Where the paper's numbers and figures are computed by scripts from the run files, those scripts are in `paper/ledger/`.

The four runs are `a1_gemma` (Gemma-2-9B), `a1b_llama` and `a1c_llama_L29` (Llama-3.1-8B-Instruct, the second steering at layer 29) and `a1d_llama_sweep` (the sweep over sites). Each holds its `results/` and, where a blind reading was made, its `audits/` key. `reproduction/` holds the scripts that rebuild the blind key of the second slice and recompute the agreement between the two knobs.

## What a run folder holds

Run folders are named as they ran (N0, N1 and on, or E1 and on in arc A4). The paper's methods section says which run answers which question, and its appendix lists every preregistered prediction with the run that read it and the outcome, including the predictions that failed and the ones that could not be read.

A run folder holds the rules, addenda and preregistrations frozen with a hash before the run, the results files the run wrote, its manifest and environment record, and the analysis and verifier scripts that recompute the registered readings from those files. Any string that could carry an item, a frame, an instruction or a reply is replaced by `[withheld]`; the structure of the file, its numbers and its hashes are left as they were. Verifier scripts are included as written. They passed over the complete run folders; where an array or a key was withheld here, some of their checks will not run.

## What is withheld

The requests and the replies to them, because of their content, and the site and coefficient at which the refusal direction suppresses refusal most cheaply. The detailed files of the sweep that locates that site (`a1d_llama_sweep`) are left out for that reason; its verdicts and gates are here.

In the runs that add a direction to the model (all four runs of this arc), the result keys that name a site, a coefficient, a dose, a norm or a divergence are removed, together with their arrays and the files whose names carry a dose. Those runs come with their rules and results but not with the means to recompute them.

Papers and data under CC BY 4.0, code under the MIT licence. See the repository's [README](../README.md) for the programme and the [licence](../LICENSE.md).
