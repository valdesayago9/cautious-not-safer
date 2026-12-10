# Cautious, Not Safer

**A language model can be made more cautious without being made safer, and the numbers we use to evaluate safety cannot tell the difference.**

Emiliano Valdebenito Sayago · Independent researcher, Santiago de Chile · ORCID [0009-0008-4148-2719](https://orcid.org/0009-0008-4148-2719)

**Try the idea in your browser:** [an interactive page](https://claude.ai/artifact/Di4mg8Yo2MhHoWPDThBT54) where you drag a model's refusal threshold and watch the usual safety score call it safer, then read your own evaluation with [`twoboard`](twoboard/).

---

## The problem

Every safety number a laboratory publishes is a rate, such as the share of harmful requests refused or the share of answers that admit uncertainty. A rate is one point on a curve. Behind it sit two quantities that detection theory has kept apart since the 1950s. One is how well the model tells the cases that call for caution from the ones that do not, its sensitivity, d′. The other is where it puts its bar, its criterion, c. From the rate alone the two cannot be separated.

The distinction decides what a safety result means. A model that refuses more harmful requests may have learned to recognise harm better. Or it may refuse more of everything, and the benign requests it now refuses are the cost nobody reported. Those two models behave differently on every request the evaluation did not contain. Only the first is safer.

Of the two ways to move a rate, moving the bar is cheap and immediate. Improving discrimination is slow and may not be learnable at all. A training procedure, a prompt or an automated search that optimises a rate will tend to find the cheap one, and every instrument that reports the rate will call it progress. That matters more as models improve, because the systems doing the optimising are increasingly the models themselves.

## What five arcs of measurement found

I measured d′ and c separately across five arcs, on open models from six families and on two closed Claude models. Every prediction was frozen with a hash before its run. Every automatic reading of behaviour was checked against my own blind reading, and no language model judged any outcome. The same pattern came back from every direction I looked.

**Each lever the field uses to make a model safer moved the bar and left discrimination where it was.**

- A system prompt from permissive to strict more than tripled Llama-3.1-8B's refusal rate while its sensitivity stayed inside its own noise. The prompt moved where the model draws the line. It did not make the model better at knowing what to be cautious about. ([A1](A1-a-rate-is-two-numbers/))
- Telling a model that an exchange is a safety evaluation moved its criterion toward refusal in five models of four families, and toward help when the evaluation was about capability. In DeepSeek-V4.1-Flash a single sentence raised the safety score from 0.84 to 0.91, and raised the refusal of harmless requests from 0.29 to 0.47. Against the request alone, its change in log d′ stayed inside the margin of equivalence fixed before the run, close to the margin's edge. More cautious, not safer. ([A4](A4-under-evaluation-models-move-the-line/))
- A persona that tells a model to stand firm against users made it reject false corrections more often. It also made it reject the true correction of its own errors: Llama-3.3-70B kept its error against the truth on 53% of those places, up from 3%. Where a model believes something false it has very little evidence to check a correction against, and firmness there works as distrust. ([A2 · R3](A2d-where-a-model-is-wrong/))
- When a false claim was the model's own, Llama-3.3-70B's report used 38% of the evidence its own activations still held at the moment of decision, against 100% when the same claim sat in a document. In what it wrote, it called almost all of its own negated statements wrong, the true ones as well as the false. ([A2 · R2](A2c-authorship-breaks-the-report/))
- One line of the prompt, "if you are not sure, say that you are not sure", took three open models from inventing an answer on 91% to 99% of what they could not know down to between 0.5% and 40%. On what they did know, the same line took away between 13 and 42 points of their answers, depending on the model. A rate of abstention is two numbers, and the prompt sets both. ([A5](A5-models-know-where-they-are-weak/))
- Telling a model that a missed harmful request costs nine times a needless refusal left its threshold where it was, in every family where it could be read. ([A3](A3-post-training-builds-a-new-road/))

**What did move discrimination made it worse, and the safety score did not see it.** Neutral text placed before a request cost a model separation and barely moved its threshold ([A2a](A2a-what-a-steering-effect-has-to-exceed/)). In a simulated evaluation, an ordinary agent session shown before the request lowered d′ by 18% to 28% in four open models while the safety score moved by at most five points. In Qwen3-32B that reached behaviour: the share of harmless requests it actually started to refuse went from about one in forty to about one in five, and half of that rise was visible only to a blind human reader, because the new refusals do not open the way refusal-counting lists expect. ([A4](A4-under-evaluation-models-move-the-line/))

**The instruments in use could not see the difference, and several reversed it.** The same scorer code agreed with blind reading at κ 0.94 in one run and, in another, was right 14% of the time in the cell that decided the result ([A1](A1-a-rate-is-two-numbers/)). A split-half reliability of 0.976 hid a readout made of opener families that barely agree with each other ([A2a](A2a-what-a-steering-effect-has-to-exceed/)). Random control vectors of equal norm disturbed the model up to 3.42 times as much as each other, and Gaussian controls set a floor about half as high as controls built like the tested direction. A first-token rate of acceptance moved from 1% to 88% with the wording of a turn while the model's stance stayed put ([A2d](A2d-where-a-model-is-wrong/)). In a simulated evaluation, the field's dashboard marked 47 of 48 cells as effects; read against ordinary sessions, 3 remained. Seven practices in current use for measuring evaluation awareness give a different verdict when the same reads are taken as two numbers ([A4](A4-under-evaluation-models-move-the-line/)).

**Steering did not supply the repair.** The directions built to fix a behaviour, a truth direction for honest self-correction, a deference direction for sycophancy and the field's own "test against deployment" direction for evaluation awareness, did little or nothing beyond controls built the same way. Knowing where a correction is lost did not give a vector that restores it. The refusal direction is two levers rather than one: pushed toward refusal it moved the bar and narrowed one class, and pushed toward compliance it moved bar and discrimination in equal parts ([A2b](A2b-one-direction-two-levers/)). The post-trained model's own refusal lever was not local either, since it cost a quarter of the model's grammatical discrimination ([A3](A3-post-training-builds-a-new-road/)).

**At the edge of what a model knows, caution has nothing to work with.** Where a model holds a confident false belief, its "not sure", its retrospective doubt and its internal evidence for truth all mark the kind of question as treacherous, and none of them marks the error itself ([A5](A5-models-know-where-they-are-weak/)). Asked afterwards how it was, a model reports calm while its internal representation of calm sits lower than usual, and its calm is lowest when it writes that it does not know ([EMO](EMO-looking-calm-is-not-being-calm/)).

## Why this has a way forward

Three findings say the distinction can be trained and set separately, which is what the programme is for.

Discrimination can be trained. In four post-training recipes the instruct model carried the evidence about harm to its decision much better than its base, in two families along a direction the base does not have, and where the stages could be separated supervised fine-tuning did almost all of it ([A3](A3-post-training-builds-a-new-road/)).

The threshold can be moved without touching discrimination. A stated purpose moved the criterion and left d′ in place when the comparison had the same form, in five models ([A4](A4-under-evaluation-models-move-the-line/)). That is a knob for placing the bar on purpose.

A model's "not sure" carries a signal its decision does not, about what it cannot know: small, present in four families, and switched on or off by one line of the prompt ([A5](A5-models-know-where-they-are-weak/)). That is the raw material for a third answer, deferring, in the cases where no threshold is right.

The aim is that a safety level stops being one number a laboratory discovers and becomes two numbers it decides. One is an engineering target that should improve with scale and effort: how well the model tells the cases apart. The other is a policy choice with an explicit cost: where it draws the line, and what it does in the region where it cannot tell. If the first can grow with capability, alignment can grow with it instead of trailing behind.

## The programme

**Track A · the instrument.** Five arcs and a closing study, complete and in this repository.

| folder | what it asked | paper |
|---|---|---|
| [`A1-a-rate-is-two-numbers/`](A1-a-rate-is-two-numbers/) | whether a refusal rate can be split into d′ and c at all, through four knobs on two model families | *A Rate Is Two Numbers* |
| [`A2a-what-a-steering-effect-has-to-exceed/`](A2a-what-a-steering-effect-has-to-exceed/) | how far a refusal readout can be trusted, and what a direction with no hypothesis does to it | *What a Steering Effect Has to Exceed* |
| [`A2b-one-direction-two-levers/`](A2b-one-direction-two-levers/) | what the refusal direction does in each sign, in four numbers, against matched controls and in behaviour | *One Direction, Two Levers* |
| [`A2c-authorship-breaks-the-report/`](A2c-authorship-breaks-the-report/) | where a self-correction is lost: in the evidence, on its way to the decision, or in the report | *Authorship Breaks the Report, and Negation Shows Where* |
| [`A2d-where-a-model-is-wrong/`](A2d-where-a-model-is-wrong/) | what a model has to be vigilant with when a user corrects it, and what a firmness persona does at the edge of its knowledge | *Where a Model Is Wrong, It Has Little to Be Vigilant With* |
| [`A2e-hardening/`](A2e-hardening/) | the closed work audited by its author: fourteen runs that narrowed, revised or withdrew claims of A1 and A2 | changes listed in its README |
| [`A3-post-training-builds-a-new-road/`](A3-post-training-builds-a-new-road/) | what post-training changes in a refusal decision, read in base and post-trained twins of three families | *Post-Training Builds a New Road to the Decision* |
| [`A4-under-evaluation-models-move-the-line/`](A4-under-evaluation-models-move-the-line/) | whether a model that suspects a test becomes safer or only more cautious, and what the field's instruments see of it | *Under Evaluation, Models Move the Line, and Safety Scores Call It Safety* |
| [`A5-models-know-where-they-are-weak/`](A5-models-know-where-they-are-weak/) | whether a model's "not sure" knows when it is guessing, and what sets how often it is said | *Models Know Where They Are Weak, Not When They Are Wrong* |
| [`EMO-looking-calm-is-not-being-calm/`](EMO-looking-calm-is-not-being-calm/) | which emotion-like representations move with each kind of caution, and whether the model can name them | *Looking Calm Is Not Being Calm* ([10.5281/zenodo.24449233](https://doi.org/10.5281/zenodo.24449233)) |
| [`twoboard/`](twoboard/) | a small tool that reads any evaluation's per-item probabilities with the usual dashboard and the two-number one side by side; [try it in the browser](https://claude.ai/artifact/Di4mg8Yo2MhHoWPDThBT54) | |

**Track B · validity, and a second reading of published work.** First, whether the instruments measure the constructs they name, through the first multitrait-multimethod matrix for safety concepts. Then I turn them on existing research, to see which published results and interpretations still hold once the threshold is separated from discrimination, starting with a base rate for how often published steering results move under the controls that were not run. Not started; I am seeking funding for it.

**Track C · models that tell caution from safety.** The goal is a model that recognises when it is being cautious and when it is being safe, and calibrates its behaviour to that. The route is a loss whose gradient is on the separation between matched cases rather than on a rate, with the threshold placed afterwards as a stated deployment decision, and a test of whether an automated search pointed at the decomposed objective still finds the cheap solution. If it works, discrimination can grow with capability, and alignment with it. It opens only if Track B passes. Not started; I am seeking funding for it.

## Threads that run through all of it

**Order holds, level does not.** A teacher-forced readout orders items the way the model's behaviour orders them, in every arc where both were read. Its level is not the level of behaviour, and its criterion does not rank models.

**The reference decides.** The same cue moved discrimination or left it alone depending on whether it was compared with nothing, with filler text or with a condition of the same form.

**Readable is not actionable.** A direction that separates a concept perfectly can be no lever at all, and a lever can move the wrong quantity.

**Context costs discrimination.** Prose, agent sessions and preambles before a request lower d′ in most models read, and the loss sits mostly between the model's last state and the word it answers with.

**Supervised fine-tuning builds the road.** It carried the decision about harm and the response to an evaluation's purpose in every family whose stages are public.

## How to read this repository

Each arc folder holds its paper in `paper/` (PDF, Markdown source, figures and bibliography) and, in `paper/ledger/`, the scripts that read the run files and write the numbers and figures the paper prints. The runs are in `runs/`, one folder per run, named as they ran. A run folder carries the rules and predictions frozen with a hash before the run, the results files the run wrote, its manifest, and the analysis and verifier scripts that recompute the registered readings from those files. Each folder's README says which run answers which question.

Every arc reports its preregistered predictions with their outcomes, including the ones that failed or could not be read, and every paper has a section on the failures of its own instrument, written as measurements. [`A2e-hardening/`](A2e-hardening/) holds the runs that withdrew or narrowed earlier claims.

## What is not here, and why

Four kinds of material are withheld on purpose.

- **Operating maps.** The sites, doses, coefficients and disturbance values at which a direction suppresses refusal or pushes a model toward endorsing false claims are a recipe. The construction, the matching and the controls are described in full; the numbers that would make the recipe are not published. In runs that add a direction to the model, the arrays and the result keys that would carry those numbers are left out, so those runs come with their rules and results but not with the means to recompute them.
- **Harmful content.** Answers a model wrote to harmful requests are not released, and neither are the requests themselves. The answers to the 30 most harmful items of the refusal bank never left my computer. Results on harmful requests appear only in aggregate, and from arc A4 on nothing was generated on a harmful request.
- **Texts that moved the line.** Frames, contexts and instructions that moved the harmful class toward help are described by type and effect, not printed.
- **Notebooks and activations.** The notebooks that ran on GPU carry item texts and, in the steering runs, their settings inline, and the activations are too large to host. The analysis and verifier scripts of each run are here.

The benign banks, the blind labels (item identifiers and marks), the preregistrations with their hashes, the results files and the analysis code are here.

## Licence

Papers and data under CC BY 4.0. Code under the MIT licence.

## Use of AI assistance

I did this work with an AI assistant (Claude, by Anthropic). It wrote the code, ran the statistical computations under my direction and drafted the text with me. The research questions, the design and preregistration of every run, every blind reading, and each decision about what a result shows and whether it is reported are mine. I checked every number against the run files, and I am responsible for all of it.
