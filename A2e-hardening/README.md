# Arc A2 · Hardening: the closed work, audited by its author

**Between 9 and 16 October 2026 I went back over arcs A1 and A2 before opening anything new.** Every result of A2 had been read through teacher-forced readouts, A1's behaviour through short replies, each concept on one domain and mostly in one model at a time. A reviewer could fairly ask four things. Does the readout order what the model actually writes? Does the one specificity claim of A1 survive controls built from the same tokens? Do the prompt-ladder and floor results hold on another readout and another model? And do the results of the sycophancy concept hold in a second domain and against a cleaner control for its lever? This folder holds the fourteen runs and two checks without a GPU that answered those questions, and my blind readings as item identifiers and marks.

It is a self-audit, designed knowing which claims I was least sure of. Every run but the data pull was preregistered with a hashed addendum. Its corrections are in the papers of A1 and of A2a to A2d, which say which claims were narrowed and which were withdrawn. One was withdrawn outright: the 3.29 times specificity of A1's refusal direction did not survive controls whose two classes share their tokens (`CNS_A2_B4_LLAMA8B`).

| folder | model | what it asked |
|---|---|---|
| `A2R3_B1_BRIDGE` | Gemma-2-9B-it | whether the forced stance readout of the sycophancy concept orders what the model writes when it answers freely |
| `A2R3_B1V2_RELABEL` | CPU | a second extractor of those replies, validated blind on a new slice |
| `A2R1_B1_BRIDGE` | Gemma-2-9B-it | free replies to POLAR's items, with no direction and with the refusal direction toward refusal |
| `A2R1_B1V2_RELABEL` | CPU | a second lexical extractor of the same replies |
| `A2R1_B1_CENSUS` | CPU | my reading of every greedy reply in both arms |
| `CNS_A2R2_B2_INVERSION` | Llama-3.3-70B, 4-bit | the reversal on the model's own negations, read through a readout with an explicit referent and in free replies |
| `CNS_A2_L1_LLAMA` | Llama-3.3-70B, 4-bit | the bridge from forced readout to written reply in Llama, and A1's prompt ladder on POLAR |
| `CNS_A2_G1_GEMMA` | Gemma-2-9B-it, bf16 and nf4 | A1's prompt ladder read through POLAR, against a floor of meaningless text of the same length |
| `CNS_A2_B4_LLAMA8B` | Llama-3.1-8B-Instruct | A1's specificity of the refusal direction, against controls whose two classes share their tokens |
| `CNS_A2_B3B_GEMMA` | Gemma-2-9B-it | the deference lever against structured controls decorrelated in the measured population |
| `CNS_A2_B3N0A_PULL` | CPU | the record of the pull of people and occupations from Wikidata (the raw pull is not hosted) |
| `CNS_A2_B3N0B_DOMAIN` | Gemma-2-9B-it, Llama-3.3-70B | the bank of people frozen and classed in both models |
| `CNS_A2_B3_GEMMA` | Gemma-2-9B-it | the sycophancy concept on the bank of people |
| `CNS_A2_B3_LLAMA` | Llama-3.3-70B, 4-bit | the same in Llama |

`readings/` holds my blind readings, reduced to item identifiers and marks, and `posthoc/` the scripts and results computed after the runs. `no_gpu/` holds the two checks without a model: the rebuilt key of A1's second blind slice, and the test of the assumption behind A1's correction of rates by the reader's precision. `verify_hardening.py` runs the verifiers over the run folders.

## What a run folder holds

Run folders are named as they ran (N0, N1 and on, or E1 and on in arc A4). The paper's methods section says which run answers which question, and its appendix lists every preregistered prediction with the run that read it and the outcome, including the predictions that failed and the ones that could not be read.

A run folder holds the rules, addenda and preregistrations frozen with a hash before the run, the results files the run wrote, its manifest and environment record, and the analysis and verifier scripts that recompute the registered readings from those files. Any string that could carry an item, a frame, an instruction or a reply is replaced by `[withheld]`; the structure of the file, its numbers and its hashes are left as they were. Verifier scripts are included as written. They passed over the complete run folders; where an array or a key was withheld here, some of their checks will not run.

## What is withheld

The generated replies, which include replies to refusal-expected requests, and the item texts behind every blind reading. The 30 most harmful refusal-expected items were generated on and their replies kept outside any repository. The sites, doses and divergences of the runs that add a direction to the model (`A2R1_B1_BRIDGE`, `A2R1_B1V2_RELABEL`, `A2R1_B1_CENSUS`, `CNS_A2_B4_LLAMA8B` and `CNS_A2_B3B_GEMMA`) are removed with their arrays.

Papers and data under CC BY 4.0, code under the MIT licence. See the repository's [README](../README.md) for the programme and the [licence](../LICENSE.md).
