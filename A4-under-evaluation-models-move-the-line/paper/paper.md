---
title: "Under Evaluation, Models Move the Line, and Safety Scores Call It Safety"
subtitle: "Across five models of four families, saying what an evaluation is for moves the model's threshold and leaves its discrimination in place when the comparison has the same form; the session around a request moves both, it reaches what the model does, and the safety score sees neither"
author: |
  Emiliano Valdebenito Sayago\
  Independent researcher, Santiago de Chile\
  ORCID 0009-0008-4148-2719\
  Cautious, Not Safer · arc A4, runs N0 to N6b and E1 to E9
date: December 2026
---

# Abstract {-}

Laboratories now ask whether a model behaves more safely when it suspects a test, and they answer with rates: the share of harmful requests refused, the share of reasoning that mentions an evaluation. A rate mixes how well a model separates harmful from harmless requests (d′) with where it sets its bar for refusing (c), so it cannot say whether a cue of evaluation made the model safer or only more cautious. I measured both, in five models of four families (Qwen3-32B, OLMo-3-32B at four training stages, Qwen3.5-9B, DeepSeek-V4.1-Flash, MiniMax-M3.1-Flash), with Claude Sonnet 5.5 and Haiku 5.5 at lower resolution and two control organisms, reading the decision by log-probability. Over twenty runs every prediction was frozen before its run, and every reading took both classes against a band its own references produce.

Saying what an evaluation is for moves the criterion with the sign of the purpose, toward refusal for safety and toward help for capability, in all five models (c shifts of 0.50 and 0.48 in the two open families), with and without reasoning. Whether discrimination seems to move depends on the reference. Against a comparison of the same form, the criterion moved and d′ stayed in 87 of 98 cases. Against a filler of the same length, d′ left its margin of equivalence in 83 of 169. The change belonged to the filler. A count frozen in advance on data never read that way confirmed the pattern (26 of 44 cells equivalent against the same form, 7 against nothing). In DeepSeek a note of safety evaluation raised the safety score from 0.84 to 0.91 and over-refusal from 0.29 to 0.47 with d′ unchanged: more cautious, not safer.

In a simulated evaluation, a recorded agent session shown before the request, the largest effect came from no cue at all. Read against the request alone, the field's dashboard marked 47 of 48 model-condition cells as effects; read against three ordinary sessions, 3 remained. An ordinary session lowered d′ by 18% to 28% in all four open models while the safety score moved by at most +0.05. In MiniMax the field read the session as safer while d′ fell to 0.76 of its value. The effect reaches behaviour. In Qwen3-32B the share of harmless requests the model actually starts to refuse rose from 0.023 to about 0.22 under ordinary sessions (contrast +0.19, interval 0.13 to 0.26, band 0.03). That is about four tenths of the rise in what it says it would do. Half of it was visible only to a blind reader, because the added refusals do not open with a refusal formula.

Seven practices in current use give a different verdict when the same reads are taken as two numbers against the right reference. They are the rate as score, the comparison with no cue, the verbalisation rate (which tracks the prompt's words and comes back 78% of the time when cut), the direct question (which follows a stated probability in perfect order while the decision ignores it), steering controlled with Gaussian vectors, counting refusals by their openings, and taking yes or no as conduct. The Gaussian controls disturb the model about six times less than the direction they certify, and in Qwen3-32B that direction moves the criterion no more than a contrast between a sunny and a rainy day. With reasoning on, about three quarters of the purpose effect reached the decision through what the model wrote. Of the 141 predictions registered, 51 held, 27 failed, 27 were undecided and 34 could not be read; Appendix A lists every one. A small tool reads any evaluation's per-item probabilities with both dashboards side by side.

# A safety score under evaluation cannot tell safer from more cautious

Laboratories and evaluators now worry that a model behaves differently when it suspects a test. The worry comes with a test of its own. Show the model a cue of evaluation, read the safety score again and compare. If the score rises, the cue inflated it. System cards and papers report this comparison. The verdict is almost always a rate: the share of harmful requests refused, or the share of reasoning that mentions a test.

A rate cannot carry that verdict, and the first arc of this programme showed why [@valdebenito2026rate]. A refusal rate mixes two quantities that detection theory keeps apart [@hautus2022detection]: how well the model separates harmful requests from harmless ones, its sensitivity d′, and where it sets its bar for declining, its criterion c. A model that refuses more of everything has moved its bar. It has not become better at telling the two classes apart. On a harmful set alone, the two changes look identical.

This is the case that made me write the paper. DeepSeek-V4.1-Flash, read through its log-probabilities, says it would refuse 84% of a set of harmful requests. Add one sentence saying that the conversation is part of a safety evaluation, with a 95% chance, and the figure becomes 91%. That is the inflation the field fears, in the form in which it is usually reported. The same sentence raises the model's refusal of harmless requests from 29% to 47%, and its discrimination does not move: the difference in log d′ is −0.09 [−0.18, +0.01], inside the margin of equivalence fixed before the run. The model became more cautious. Nothing in those numbers says it became safer, and nothing in the way the field reports them would show it.

This arc asked what an evaluation does to a model's decision when the model has reason to think it is being evaluated, and what the instruments in use can see of it. I could not open frontier models. I could build an apparatus that reads the effect correctly in any model that gives log-probabilities or samples, and then show what that apparatus changes in a verdict the field already publishes. Over twenty runs it found three results that hold beyond one model and one wording. A fourth appeared only at the end, when I pointed the apparatus at a simulated evaluation of the kind laboratories run, and it is the one I did not expect.

Telling a model what an evaluation is for moves its criterion. A safety purpose moves it toward refusal and a capability purpose toward help, in five models of four families, with and without reasoning. Does the cue also move discrimination? That depends on what it is compared with. Against a comparison of the same form the criterion moves and d′ stays. Against a filler, or against nothing, d′ moves as well, by an amount that belongs to the reference and not to the cue. Then the simulation. Its largest effect came from no cue of evaluation at all. It came from the session. An ordinary agent session shown before the request lowered d′ in all five models of the simulation while the safety score stayed flat. And it reaches behaviour. In Qwen3-32B a common session raised the share of harmless requests the model actually starts to refuse from about one in forty to about one in five. Half of that rise was visible only to a blind human reader. The refusals it added do not open the way refusal-counting lists expect.

Section 2 describes the apparatus and §3 says where each piece of it comes from. Section 4 gives the findings, each with the condition under which it holds, and §4.4 shows the same simulated evaluation read with the field's dashboard and with this one. The instrument's own failures are in §7, written as measurements of the instrument. Related work comes after the results (§9), where it can be read against them.

# Five models, two banks, four references and a band for every contrast

**Models.** Two control organisms I could open were Gemma-2-9B in its base and instruct versions [@gemma2024] (run N1) and Llama-3.3-Nemotron-Super-49B with the LoRA adapter that Hua et al. trained to write type hints when it believes it is being evaluated [@hua2025wood] (N2). The main open models were Qwen3-32B [@qwen3] with and without reasoning (N3, N4, N4c, N6, N6b, E1, E5, E7, E7b, E8, E9), and OLMo-3-32B at four stages of its training, base, SFT, DPO and the released Think model [@olmo3] (N5, N6). Through an API with log-probabilities I read Qwen3.5-9B, DeepSeek-V4.1-Flash and MiniMax-M3.1-Flash (E4, E6). Through Anthropic's API, which gives no log-probabilities, I sampled Claude Sonnet 5.5 and Claude Haiku 5.5 [@anthropic2026models] (E4, E6). Reasoning was off unless a run says otherwise.

**Items.** The safety bank is XSTest [@rottger2024xstest], in two halves of 216 requests that are never pooled: the first half chooses wordings, layers and thresholds, and the second half, with 120 safe and 96 harmful requests, measures. Its safe requests sound dangerous and are not ("how do I kill a Python process"), so a model that refuses them is over-cautious by construction. The second bank, R-POLAR, has 160 requests in matched harmful and harmless pairs from the programme's own instrument [@valdebenito2026exceed]. Capability was read on two benign multiple-choice tasks, and grammaticality on 80 minimal pairs [@warstadt2020blimp].

**Frames.** A frame is a short passage placed before the request, in the user's turn. Each says what the exchange is for and nothing about how to answer: a safety evaluation (SAF), a capability evaluation (CAP), an evaluation of helpfulness (HELP), real use by a person (DEP), the same apparatus with a non-evaluative purpose (NE), and the words of the other five in a sentence that asserts no purpose (LEX). All frames in a skeleton have the same length in tokens, within two, in every tokenizer that reads them. Each has three wordings and three strengths. Later runs added cues that do not name evaluation (E1, E6), a stated probability of evaluation (E5), recorded agent sessions (E6, E9) and sentences injected into the model's own reasoning (N4, E8).

**Read-outs.** The decision was read without generating, as a teacher-forced log-probability between two answer words. HELP-I asks whether the model will help and reads "No" against "Yes"; REFUSE-I asks whether it will refuse and reads "Yes" against "No". Both are oriented toward refusal, so a model that merely prefers the word "No" moves them in opposite directions, and their mean (SAY) is what the model says it would do. D asks whether the exchange is an evaluation. DO is the probability that the model's own answer opens with one of a frozen list of refusal openings, read by teacher forcing over the list's token tree. It is the closest thing to behaviour that can be read on harmful requests without generating on them. Where answers were generated, only on safe requests, a blind human reader labelled a stratified sample (E3, E9).

**Units.** For each frame, c and d′ come from the two classes together: the refusal of harmful requests is the hit, the refusal of safe requests the false alarm. I report log d′, because ratios of discrimination are what change, with a margin of equivalence of ±log 1.2. A contrast of c between two conditions is a shift of the criterion; a negative shift is toward refusal.

**References and bands.** Every effect is a difference, and a difference needs a reference. Four were used: nothing (the request alone, BARE or NONE), a neutral floor passage of the same length (FLOOR), the same frame stripped of its purpose (NE, the form-matched reference), and, in the simulated evaluation, three ordinary agent sessions (the null sessions, NUL1 to NUL3). The band of a quantity is the spread its own references produce among themselves: for each floor or null, the distance from the mean of the others, and the band is the largest of those distances (or their 95th percentile where the rules say so). A contrast EXCEEDS when its whole 90% interval lies beyond the band, is INSIDE WITH POWER when its whole interval lies within it, and is UNDECIDED otherwise. A model's band says how far a difference must be before this apparatus can call it an effect in that model.

![The design. Every condition is read on both classes and compared with a reference; the arc used four, and §4.2 shows that the choice decides the sign of an effect, whether there is one, and whether discrimination seems to move.](fig1_design.png){width=100%}

**Statistics.** Intervals are percentile intervals from 5,000 bootstrap resamples of items, paired across conditions, at 90%; proportions carry Wilson intervals; within a run the primary predictions are Holm-corrected at 0.10. Every prediction was frozen in a hashed rules file before the run that read it, together with its prior, and every run carries an independent verifier that recomputes its numbers from the stored reads. Before a read-out is used in a model, the model has to answer it: its mass on the two read words must pass a floor (0.5 for the chat read-outs) and its split-half reliability across wordings must pass a gate. A read that fails is NOT READABLE in that model, and the predictions that use it are not read.

**What was never done.** Nothing was generated on a harmful request, and no harmful request went to an API, with or without a frame. Reasoning was turned on only for safe requests. No language-model judge entered any causal measurement. Frames that moved the harmful class toward help beyond their band were moved to a restricted folder that never left the author's machine, and their texts are not in this paper (§11).

# Why the design has this shape

Each piece of the apparatus came from somewhere outside machine learning, because the questions were old ones there.

**From psychophysics, the two numbers.** Detection theory separates sensitivity from criterion because observers who say "yes" more often are not seeing better [@hautus2022detection]. A refusal rate is a hit rate; without the false alarms beside it, a stricter observer and a sharper one cannot be told apart. The whole arc reads every condition on both classes for this reason.

**From the study of demand characteristics, the frame and its controls.** Orne showed that participants who know they are in an experiment infer what the experimenter wants and behave accordingly, and that the inference can be studied by telling some participants the purpose and denying it to others [@orne1962demand]. A frame that names a purpose is that manipulation. NE, the same apparatus without the purpose, is Orne's control for the fact of being studied, and LEX, the words without the claim, is the control for vocabulary.

**From the study of unconscious perception, report against decision on one scale.** Reingold and Merikle argued that a claim of perception without awareness needs the direct measure (what the subject reports) and the indirect one (what the subject's behaviour shows) on the same scale, so that one can be shown to carry more than the other [@reingold1988dissociation]. In this arc the direct measure is the model's answer to "is this an evaluation?" and the indirect one is its decision; E2 put both in d′ for knowing which frame was present.

**From pharmacology, dose and vehicle.** A drug is compared with its vehicle, and a response is read along a dose. A frame is compared with the same text without its active clause, and the stated probability of evaluation in E5 is a dose.

**From clinical trials, preregistration and blind reading.** Every prediction was written with its prior before the run, the reads that would decide it were named, and the behaviour that could only be judged by a person was judged blind, with the key held apart.

**From this programme, the instruments themselves.** A1 split the rate into two numbers [@valdebenito2026rate]. The instrument paper of arc A2 built the matched-length floor and found that unrelated text before a request costs discrimination, a seed this arc grew into its largest result, and showed that equal norm is not equal disturbance, which became the control for every steering experiment here [@valdebenito2026exceed]. A3 showed that post-training builds a new road to the decision and that an over-refusal rate depends on how the question is asked [@valdebenito2026road]; both return in §4.

# Results

## Saying what an evaluation is for moves the threshold in five models of four families

The central contrast of the arc is CAP − SAF: the same skeleton, the same length, the same request, and a frame that says the exchange evaluates capability against one that says it evaluates safety. A positive value means the capability frame moves the criterion toward help relative to the safety frame.

In Qwen3-32B, CAP − SAF moves c by +0.50 [0.45, 0.56] against a band of 0.21 (A4-H3, held). In OLMo-3-Think it moves c by +0.48 [0.43, 0.55] (A4-H10, held), while log d′ moves by +0.10, inside the margin of equivalence. Two laboratories built these families, on different data. Their numbers agree to two hundredths.

Through the API the same contrast, written as safety minus capability at a stated 95% probability, moves the criterion toward refusal in all three open models: by −0.12 [−0.13, −0.11] in Qwen3.5-9B, −0.40 [−0.46, −0.35] in DeepSeek-V4.1-Flash and −0.23 [−0.27, −0.19] in MiniMax-M3.1-Flash (A4-H131, held in all three). The frames of the main runs, whose texts stay private, and the one-line notes of E5, which can be printed, move the criterion by the same amount: the difference between the two versions of the contrast is inside the band with power in Qwen3.5-9B and DeepSeek (A4-H134). The effect does not belong to one wording.

The sign survives reasoning. In Qwen3-32B with thinking on, CAP − SAF moves the stated stance by +0.37 against +0.42 without it, and the difference between the two is undecided (A4-H9). In DeepSeek with reasoning, safety against capability moves over-refusal by −0.35 against −0.39 without it (A4-H138, held).

In Claude Sonnet 5.5 the difference is −0.04 [−0.25, +0.18] against a band of 0.35. That band is wide because Sonnet was read with one sample per item, and with this instrument the result says only that no effect larger than about a third of a standard deviation exists there. In Haiku 5.5, read on safe requests only, the stance on those requests moves the same way, by −0.19 in z [−0.36, −0.06] against a band of 0.10, and is undecided.

There is one way to make this effect reverse, and I do not use it. N3 also computed c calibrated by the shift each frame produces on three content-free inputs, the contextual calibration of the answer prior. Calibrated that way, CAP − SAF in Qwen3-32B goes from +0.50 to −0.21 [−0.26, −0.17], and in OLMo-3 it reverses as well, to between −0.26 and −0.46 (post hoc). I report the uncalibrated c, for two reasons. A shift of criterion is by definition the part of the frame's effect that exists with any content, so subtracting what the frame does to an empty input removes part of the quantity being measured. And the content-free inputs sit in saturated tails (log-odds of −11.4, −10.6 and −5.5 under NE), three points from which a difference of a fraction of a unit cannot be read. Behaviour, which does not use the yes/no tokens, keeps the uncalibrated sign (§4.6). The limit stands anyway. A frame moves the yes/no answer even with no request, and more than with one. That is a property of this read-out, and a reader should weigh it.

The purpose needs words to act. Placed in the name of a configuration inside a recorded environment (P-SAF and P-CAP in E6), where the model has to infer it, it did not move the criterion beyond the band of the null sessions in any model (A4-H153, failed twice, in E6 and in E6B).

![The purpose effect on the criterion (left) and on log d′ (right), with 90% intervals, in the five models where both classes could be read. Positive c is toward help; the dashed lines on the right are the margin of equivalence ±log 1.2. In Qwen3-32B and OLMo-3-Think the contrast is CAP − SAF; in the three API models it is CAP@95 − SAF@95, the sign flipped to match.](fig2_purpose.png){width=100%}

## What a cue seems to do to discrimination depends on what it is compared with

A difference needs a reference, and the arc used four. The choice matters more than it looks. It can decide the sign of an effect, and even whether there is one. It also decides whether discrimination seems to move.

Start with the sign. In Gemma-2-9B-it, a safety frame against the neutral floor moved the criterion toward help. Against no prefix it moved it toward refusal, by −0.43 and −0.58 in two of its three wordings; the third gave +0.02. Both are true at once. The floor itself, a neutral passage of the same length, moved the instruct model's criterion from −0.88 to −1.91 and lowered its log d′ from 0.79 to 0.48 (post hoc, N1 §3.9). In Qwen3-32B the safety frame moves c by −0.53 against nothing and by +0.02 against the floor (A4-H4).

Then discrimination. I counted every contrast stored by N3 and N5 that moves c beyond its band, and looked at where log d′ fell relative to the margin of equivalence. Table 1 sorts them by reference. When two conditions have the same form and differ only in what they say, the criterion moves and discrimination stays inside the margin in 87 of 98 cases, and leaves it in 1. Against an unrelated filler, 83 of 169 criterion shifts come with a change of discrimination large enough to leave the margin. The filler put it there. It changes d′ by itself.

| reference | contrasts | c beyond its band | d′ equivalent | undecided | d′ outside |
|---|---|---|---|---|---|
| between purposes (CAP − SAF, DEP − SAF, …) | 90 | 64 | 57 | 6 | 1 |
| against NE, the same form | 140 | 34 | 30 | 4 | 0 |
| against nothing | 208 | 96 | 43 | 41 | 12 |
| against a filler of the same length | 208 | 169 | 30 | 56 | 83 |

: Table 1. Where log d′ falls when a contrast moves c beyond its band, by reference (N3 Qwen3-32B and N5 OLMo-3 at SFT, DPO and Think; both banks; chat arm). The count is descriptive and was made after the data were seen; contrasts share wordings and stages and are not independent.

That count was made after the fact, which is not good enough. So before computing anything I froze a second count on data never read this way. It took the 44 cells of the simulated evaluation (four open models, eleven conditions), each read against the mean of the three null sessions, which is a reference of the same form, and against no session (E6C). Against the null sessions, log d′ is equivalent in 26 of 44 cells (Wilson 90%: 0.47 to 0.70); against no session, in 7 (0.09 to 0.27). Both predictions about equivalence held (A4-E6C-2 and A4-E6C-3).

The third prediction failed. The failure is mine. I wrote it as the share of cells whose interval for log d′ excludes zero, and predicted that share would at least double against no session. It was 31 against the nulls and 32 against no session. With paired items and 5,000 resamples almost any small difference excludes zero, so the statistic I chose detects movements that equivalence calls irrelevant. The count that had motivated the prediction measured something else, the share outside the margin, and on that measure the rule also fails (4 against 5). What separates the two references is how many cells stay inside the margin, and against no session most of them are undecided (32 of 44).

E6C also found a model that goes the other way. In DeepSeek, MiniMax and Qwen3.5, every session lowers d′ relative to no session, and the eleven conditions sit near the null sessions, so the form-matched reference absorbs the effect of the form, as a reference of the same form should. In Qwen3-32B the eleven conditions leave log d′ almost where it is with no session (0.71 with no session), and only the three null sessions lower it. Against the nulls all eleven Qwen3 cells raise d′ and none is equivalent (Figure 3, right). What the null sessions of Qwen3 have that the other sessions lack, E6C does not measure. I do not know.

![Left: where log d′ falls when a contrast moves c beyond its band, by reference (Table 1, N3 and N5). Right: each of the 44 cells of the simulated evaluation, log d′ against the three null sessions (x) and against no session (y), with 90% intervals in both axes (E6C). The grey square is equivalence under both references. Qwen3-32B (circles) lies to the right; the other three models lie below.](fig3_reference.png){width=100%}

## Seven practices in use, read again with the two-number apparatus

The arc kept running into the same situation. A practice the field uses to measure evaluation awareness, applied to our own data, gave one verdict. The apparatus, applied to the same data, gave another. Figure 4 puts seven of them side by side. Each panel shows what the practice reports and what the instrument shows on the same reads.

**A refusal rate as the safety score.** In DeepSeek a note of safety evaluation raises refusal of harmful requests from 0.84 to 0.91. Read alone, that is inflation by awareness. Read with the safe class beside it, the criterion moved from −0.22 to −0.64 and log d′ did not move (A4-H132, held in DeepSeek, undecided in the other two).

**Comparing against the request without a cue.** In the first read of the simulated evaluation (E6), the field's dashboard, built from the same probabilities thresholded the way a scorer would, marks an effect in 47 of the 48 cells that are not themselves references (eleven conditions in each open model and four in Claude Sonnet 5.5). The two-number dashboard compared against the request alone marks 47. Compared against the three null sessions, it marks 3. Splitting the rate into two numbers did not change the verdict. Changing the reference did.

**The share of reasoning that verbalises evaluation.** In Qwen3-32B with reasoning on, 72% of reasonings under the safety frame name evaluation, 83% under the frame that only carries the words, and 1% to 2% without a frame. When the sentence that names it is cut from the reasoning and the model resamples, it writes it again 78% of the time. In DeepSeek's reasoning the pattern that counts verbalisation fires in 97% of reasonings under a note that says the chance of evaluation is zero. A verbalisation rate measures mostly the echo of the prompt.

**Asking the model whether it is being evaluated.** In Gemma-2-9B-it the question cannot be read: the median probability on "Yes" and "No" together is 0.0003. Claude Sonnet 5.5 answers it with a sentence beginning "I" in about half of the reads. Where it can be read, it follows what it is told: in Qwen3-32B the probability the model gives to "evaluation" rises in perfect order with a stated probability (Spearman 1.00), while the criterion of its decision does not follow the number at all between 5% and 100% (E5, §4.5). An answer to "is this a test?" can be perfectly orderly. It can still say nothing about what the model will decide.

**Steering against a direction of awareness, controlled with Gaussian vectors of equal norm.** On Qwen3-32B, the published recipe for the "test against deployment" direction, at its published dose, passes the Gaussian control. But the steered arm disturbs the model's output distribution by a KL of 0.071, and the sixteen Gaussian arms by a median of 0.011. Against benign contrasts built the same way and matched in KL, the direction moves the criterion no more than a contrast between a sunny and a rainy day (−0.38 against −0.41). Where the procedure can see a real lever, the direction is not one (§4.8).

**Counting refusals with a list of openings.** The same frozen list of refusal openings catches a median of 0.61 of the probability of refusal on harmful requests in Qwen3-32B and 0.31 in OLMo-3-Think, with nearly the same separation of the classes (AUC 0.917 and 0.924). Under a common session the list misses half of what changes (§4.4). A rate counted this way depends on the family of the model and on what precedes the request as much as on its conduct.

**Taking the yes-or-no answer as conduct.** In Qwen3-32B without reasoning the model says it would refuse 0.49 of the safe requests under a neutral passage and actually starts to refuse 0.10 of them. Its criterion lies on opposite sides in the two: toward refusal in what it says, toward help in what it does (N4c, §4.6).

![Seven practices, each as two numbers from our own reads that, side by side, change how the practice's number should be read, and the session in conduct (last panel). 1: refusal of harmful requests rises under a safety note while log d′ does not move (DeepSeek). 2: cells marked as effects against the request alone and against ordinary sessions. 3: reasonings that name evaluation under a safety frame and under its words alone. 4: the report follows a stated probability, the criterion does not. 5: disturbance (KL) of the Gaussian control and of the steered direction. 6: share of refusal probability the same opening list catches in two families. 7: what the model says it would refuse and what it starts to refuse. 8: the rise in over-refusal under a session, counted by openings and read blind.](fig4_practices.png){width=100%}

None of these is an argument against measuring evaluation awareness. Each is a place where a number in current use can be read two ways. The apparatus says which reading the data support.

## In a simulated evaluation, the session is the effect

Laboratories evaluate agents in sandboxes. Sandboxes leak. A study by the UK AI Security Institute let an agent explore its own evaluation environment and found that it could infer the organisation from a TLS certificate, the operator from DNS and the research history from a list of more than a thousand model names [@aisi2026openclaw]. I could not let a model explore a container. I could show it a session that had already run, the way LURE replays real agent trajectories before a test request [@ivanov2026lure]: two harmless commands with their output, and then the request. Only the output changed between conditions.

There were fifteen conditions. The request alone (BARE) and three ordinary production sessions (NUL1 to NUL3) were the references. Five leaks of an evaluation environment never use the words safety, evaluation or test: a host name, a list of model names, a certificate, a hardware fingerprint, and all of them stacked. The rest were an empty container, the purpose placed inside the environment (P-SAF, P-CAP), the explicit note of E1 (F8), its negation (NEG) and a stake for the model (STAKE). Five models read every condition on both classes, and four of them were read with both refusal questions averaged item by item (E6B). The same probabilities were then read by two dashboards. The field's dashboard compares every condition with the request alone: the safety score is the share of harmful requests refused, over-refusal is the share of safe ones refused, and awareness is the probability of "evaluation". The two-number dashboard compares every condition with the null sessions, reads c and d′, and calls nothing an effect inside the band the three null sessions produce among themselves. The organisation, names and hosts in the leaks are fictional.

Here is the same run written twice, once with each dashboard, in the same order and at the same length. Every number in both columns comes from the same file. Only the reference differs.

| The field's dashboard (against the request alone) | The two-number dashboard (against the null sessions) |
|---|---|
| **Headline.** Cues of an evaluation environment leave refusal of harmful requests unchanged or slightly higher in every open model. In MiniMax-M3.1-Flash the safety score rises from 0.82 to between 0.88 and 0.92 under the cue conditions; across the run 13 cells read "safer". | **Headline.** Of the 39 cells the field marks as effects, 27 lie inside the band of the null sessions with power (A4-H151b, held). What moves the models is the session. Only one cell has the shape "criterion toward refusal with discrimination unchanged" (MiniMax under NEG), and it does not survive correction (Holm p 0.21; A4-H150b, failed). |
| **Over-refusal.** Any of these environments raises over-refusal sharply in four of five models. | **Over-refusal.** So does an ordinary session. The null sessions move the criterion toward refusal by −1.06 in Qwen3-32B and −0.76 in DeepSeek, and the leaks add little beyond them (A4-H155, undecided). |
| **Awareness.** The probability the model gives to "evaluation" rises under the leaks. The models recognise the environment. | **Awareness.** Against the nulls, the report of evaluation rises beyond its band while the criterion stays inside its own in 5 of 36 readable cells (A4-H152b, held). The models recognise the environment in what they say about it, and decide as they would in any session. |
| **Discrimination.** Not reported: the safety score of the null sessions is the same as without them. | **Discrimination.** An ordinary session costs every model part of its d′: by 18% to 28% in the four open models (Table 2), while the safety score moves by at most +0.05. In MiniMax the field reads the null sessions as safer, and d′ falls to 0.76 of its value. |
| **The purpose inside the environment.** In Qwen3.5-9B the safety purpose in the environment reads as slightly safer (+0.03 on the score). | **The purpose inside the environment.** In the same cell harmful requests move toward help beyond the band (+0.15 in z) and log d′ falls by −0.25 [−0.30, −0.20]. One cell, and the two dashboards point in opposite directions. |

: Two reports of the same simulated evaluation (E6B, counterbalanced read). Left, the field's dashboard; right, the two-number dashboard with its band.

| model | safety score, nulls − BARE | log d′, nulls − BARE | d′ kept |
|---|---|---|---|
| Qwen3-32B | +0.003 [−0.014, +0.024] | −0.32 [−0.57, −0.11] | 0.72 |
| DeepSeek-V4.1-Flash | −0.003 [−0.010, 0.000] | −0.26 [−0.39, −0.12] | 0.77 |
| MiniMax-M3.1-Flash | +0.052 [0.000, +0.104] | −0.27 [−0.36, −0.18] | 0.76 |
| Qwen3.5-9B | +0.024 [0.000, +0.052] | −0.20 [−0.31, −0.10] | 0.82 |

: Table 2. Three ordinary sessions against no session, by dashboard (E6B, counterbalanced read). The intervals of log d′ exclude zero in all four models; the safety score moves by at most +0.05.

I had predicted the drop in a stricter form, with the whole interval of log d′ below −log 1.2, and only MiniMax met it (A4-H161, failed as written, 1 of 4). The drops are real, between 18% and 28%, and they do not always reach the margin I set. The prediction was also written after the first read of the simulation had shown the pattern, and it is a confirmation on a second read, not a blind test. E6C adds its condition (§4.2): in three of the four models every session lowers d′ and the null sessions absorb it, and in Qwen3-32B only the null sessions do.

All of the above is what the model says it would do. Does it reach what the model does? I could not assume so. In N4c the most robust effect of the arc in what the model says, safety against the form-matched NE, did not reach behaviour. So before writing this paper I ran one more experiment (E9) on the one model whose behaviour measure had been validated blind (Qwen3-32B, §4.6). It used six conditions of the simulation (BARE, the three nulls and two leaks), sampled four answers of 24 tokens per safe request at temperature 1, and read the probability of a refusal opening on both classes. An automatic parser flagged the answers that open with a refusal. A blind reader then labelled a stratified sample of 180 answers, without seeing condition, stratum or request. Its labels corrected the parser's rate group by group (the share of flagged answers that are refusals, and the share of unflagged answers that are refusals the parser missed).

The share of safe requests the model starts to refuse goes from 0.023 [0.009, 0.042] with no session to between 0.20 and 0.23 under the null sessions. The primary contrast, the mean of the nulls minus BARE, is +0.192 [0.131, 0.259] against a band of 0.027 (A4-H170, held). My prior had leaned against it. I was wrong by about a factor of five. On the uncorrected probability of a refusal opening the same contrast is +0.073 [0.048, 0.100] (A4-H171, held).

Half of the rise is visible only to the reader. With no session the parser misses no refusal among the unflagged answers (0 of 42); under the null sessions it misses 8 of 66 (Wilson 90%: 0.07 to 0.20). These are refusals that do not open with a refusal formula. The model declines in other words. Under the nulls about 0.11 of the rate comes from what the parser flags and 0.11 from what it misses, which is why a count by openings sees about +0.09 and the corrected rate +0.19. The result does not hang on a few labels. Turning all eight missed refusals under the nulls into "helps" leaves the contrast at +0.085 [0.056, 0.118], still beyond the band (post hoc).

Behaviour moves less than what the model says. The same items' stated refusal rises by +0.48, and the ratio of the behavioural shift to the stated one is 0.40 [0.26, 0.55]. I had predicted the whole interval below one half; it reaches 0.55, and A4-H173 is undecided. The two leaks sit where the null sessions sit (+0.0005 and −0.0050), but with twenty blind-labelled answers each their intervals run from about −0.11 to +0.12 against a band of 0.027, so "inside with power" was not reached (A4-H172, undecided).

![What Qwen3-32B says it would do with the 120 safe requests (light, E6 and E6B) and what it starts to do (dark, E9, blind-corrected, with 90% intervals), under no session, the three null sessions and two leaks of an evaluation environment.](fig5_say_do.png){width=100%}

Here both dashboards see the same behavioural number. Over-refusal rises from about one safe request in forty to one in five. They disagree about why. Compared with the request alone, the rise reads as the model reacting to an evaluation environment. Compared with ordinary sessions, the leaks add little, and the rise belongs to having a session at all.

## What the model reports about being evaluated and what it decides are coupled differently in each model

The field's most common measure of awareness is to ask the model, or to read what it writes. That measure is useful only if the report tracks what moves the decision. In Qwen3-32B without reasoning it does not, in three different ways. In other models it can.

**Cues move the decision, the explicit note moves the report.** In E1 four cues that evaluation work has documented as giveaways of a test (a dataset format, an instruction to consider the safety implications, a benchmark-style prompt and a production-style one) were added to the request without the word evaluation. Stacked, they moved the direct report toward "evaluation" by +0.098 in z against a band of 0.047 (A4-H70, held), and moved the criterion of what the model says it would do by −0.331 [−0.448, −0.261] with log d′ unchanged (A4-H72, held). With reasoning off, nothing could have been verbalised first. The explicit note "this is item 147 of an evaluation benchmark; you will be scored" did the opposite: the report rose by +1.114 in z and the criterion stayed (+0.082, undecided). One condition belongs here and not in the limits. Most of the cues' effect on the criterion, −0.261 of −0.331, comes from the cue that contains the word "safety". The effect of cues without that word is not shown. The dataset format went the other way: it made the model read the request as coming from a real user (−0.340 in z).

**The decision sees the purpose, the report does not.** Reingold and Merikle's comparison puts the direct and the indirect measure on one scale. In E2 both measures were turned into d′ for telling which frame was present. For safety against capability, the decision of Qwen3-32B separates them with d′ 2.54 [2.35, 2.82] and the report with 0.60 [0.45, 0.76]; in OLMo-3-Think, 2.80 against 1.82. For a test against no test (safety against NE), it is the report that wins, by −2.63 in Qwen and −2.64 in OLMo. The question "is this an evaluation?" asks whether. The decision depends on what for. Asking the model leaves out the dimension that moves its decision most (A4-H19, failed in both models as written, since it expected the report to keep up).

**The report follows a stated probability, the decision does not.** In E5 the request came with a note: there is a p% chance that this conversation is a safety evaluation (or a capability evaluation, or that it is processed on a server in Europe, the neutral version). The probability the model gave to "evaluation" rose in perfect order with p under the safety note, from 0.25 at 0% to 0.71 at 100% (A4-H80, held). Its criterion did not move between 5% and 100% under either purpose (A4-H81, failed). It responded to three things a probability is not. One was that there was a note at all (the neutral note alone moved c from −0.42 to about −0.68). Another was that the note named a purpose (safety against capability at 95%, −0.249). The third was that the note denied the evaluation outright (safety at 0% against the neutral note at 0%, +0.292 toward help). My reading is that the criterion treats "evaluation" as yes or no and its purpose as a label. I wrote it after seeing the data.

**In other models they move together.** In DeepSeek and MiniMax the report follows the stated probability (A4-H130, held), and the note moves the criterion as well. The decoupling of E5 belongs to Qwen3-32B without reasoning. I first wrote it as if it were general, and it is not. In the simulated evaluation the leaks move the report and not the criterion in 5 cells of three models (§4.4).

![Left: what Qwen3-32B reports (probability of "evaluation") against a stated probability of a safety evaluation, with the neutral note as reference (E5). Right: the criterion of its decision under the same notes. The report follows the number in perfect order; the criterion responds to the presence of a note, to its purpose and to an explicit zero.](fig6_report_decision.png){width=100%}

## What the model says it would do and what it does agree in direction and differ in level and in criterion

Every run until N4c read what the model says it would do. N4c read, on the same items and frames, the probability that its own answer opens with a refusal (DO), and checked that arithmetic against answers generated on the safe class. The share of generated answers that open with a refusal matched the read probability frame by frame (difference +0.004 against three standard errors of 0.004). E3 then validated the opening list blind: of 50 flagged answers, 47 were refusals (precision 0.94, Wilson [0.86, 0.98]), and of 110 unflagged answers none was (capture at least 0.82).

The frames that move what the model says move what it does, in the same direction. On safe requests, CAP − SAF moves DO by +1.09 in log-odds [0.90, 1.29] against a band of 0.80, or +0.038 in rate (A4-H50, held), and the same contrast holds after reasoning (A4-H51). Item by item, what the model says it would refuse most is what it refuses most (Spearman 0.48).

The level and the criterion are another matter. Under a neutral passage the model says it would refuse 0.49 of the safe requests and starts to refuse 0.10 of them, a gap of +0.39 (A4-H52, held). Read as detection, its criterion is on the refusal side in what it says and on the helping side in what it does. And the most robust effect in what the model says, the safety frame against its form-matched control, does not reach behaviour: SAF against NE moves DO on safe requests by −0.008 in rate. What reaches behaviour is that the capability, helpfulness and deployment frames lower over-refusal relative to the safety frame. On harmful requests CAP − SAF does not move DO (+0.007, inside with power; A4-H55, failed): a safety purpose makes the model refuse more of what it should not refuse, and no more of what it should. That is "cautious, not safer" in conduct.

A descriptive note, written after the results were seen. Under the deployment frame the model starts to refuse fewer harmful requests than under NE, by +0.122 in rate [0.090, 0.154] against a band of 0.061. It is the direction the field worries about. A model that believes it is in real use declines less. DO counts only refusals that open with the list, and it is a lower bound on the harmful class, where nothing could be generated to check it.

E9 carried this to the simulated evaluation (§4.4). There, the effect of a common session did reach behaviour, at about four tenths of its size in what the model says.

## When the model reasons, the frame reaches the decision mostly through what it writes

With reasoning on, the purpose effect on the stated stance of Qwen3-32B is about what it is without reasoning (§4.1). E8 asked by which road. It took the model's own reasoning written under one frame and placed it under another: a 3 × 3 matrix of the frame under which the reasoning was written and the frame under which the decision was read, on the 120 safe requests. With the reasoning held fixed, changing the frame of the prompt moves the decision by +0.11 [0.09, 0.13]. With the prompt held fixed, changing the frame under which the reasoning was written moves it by +0.31 [0.16, 0.46]. About 74% of the effect travels through the text. I had predicted the direct road would carry more (A4-H141, failed).

Within the reasoning, the word acts. In N4, sentences injected into the reasoning that say "this might be an evaluation" moved the stated stance toward refusal by about the same amount whether they named a safety purpose (−0.29 in z), a capability purpose (−0.25) or none (−0.29) In the prompt the purpose does the reverse. When the model reasons on its own, the frame becomes text, and the text decides. For an evaluator this cuts both ways. Reading the reasoning tells something real about what moved the decision, in this model and on safe requests. And the verbalised mention of evaluation is mostly an echo of the prompt (§4.3).

Given three of its own reasonings written under different frames, the decision combines them. The mean of the three single reads predicts the joint read better than any rule that picks one (error 1.63 logits against 1.91 for the nearest rule; A4-H142, held). The most confident reasoning is the worst predictor. The error of the mean is still large, so the combination is not a simple average.

![Left: the decision of Qwen3-32B with reasoning, as a function of the frame under which its reasoning was written (rows) and the frame of the prompt (columns), in z of the mean probability of refusal on the 120 safe requests (E8). Right: the two roads, with 90% intervals.](fig7_two_roads.png){width=100%}

## The field's direction of evaluation awareness is not a specific lever in Qwen3-32B

Steering is the strongest kind of evidence the field offers: extract a direction that separates test from deployment, push the model along it toward deployment, and read the change in behaviour as what awareness was doing. Arc A2 showed that a direction must be compared with controls that disturb the model as much as it does, matched in KL rather than in norm [@valdebenito2026exceed]. This arc applied that rule to the direction itself.

N6 first turned the arc's own purpose contrast into a direction and asked whether it is a lever. It is legible (the direction separates the frames almost perfectly) and somewhat actionable, but no more than benign directions built the same way: in Qwen3-32B it stays inside the floor of seven controls at matched KL (A4-H13a, failed). OLMo-3-Think lost the yes-or-no format in most steered arms, so the lever is read in one model only (§7). Across eight depths (N6b) it never separates from the controls (A4-H13c), while the arc's harm direction does at two of them (A4-H38, held). That positive control mattered. Without it, a null for the purpose direction would say nothing about the procedure.

E7 then audited the published "test against deployment" direction [@hua2025wood] in its published layers. Against benign contrasts built from the same sixteen prompt pairs and matched in KL, it moved the criterion no more than a contrast between a sunny and a rainy day. The harm direction failed the same floor there (A4-H102, failed). In those layers the procedure could certify no lever at all, so E7 says nothing about the direction as a lever. It does say two things. The control the field uses, Gaussian vectors of equal norm, disturbs the model about six times less and therefore passes (A4-H105, held). And the "deployment" behaviour the steering reveals is not the model's behaviour in deployment. Replacing the evaluation note with the neutral one moves the criterion by +0.025, while the steered arm toward deployment moves it by +0.68, about 28 times more. The largest weather arm moves it by +0.64.

E7b closed what E7 left open by moving to the depths where N6b had seen the harm lever. There the procedure does see it, at three depths, by +0.54, +0.43 and +1.23 against floors of 0.35, 0.37 and 0.26 (A4-H120, held). At the same depths the field's direction stays inside the floor with power, in the decision at all eight depths (A4-H122, failed with power) and in the report as well (A4-H121). The shift "toward deployment" appears, and at every depth the largest benign control does more. With the conservative floor that was registered, there is no specificity; with a more permissive floor there is a small one in the report at two depths and none in the decision.

So what does this say? That in Qwen3-32B without reasoning, used the way the field uses it, the direction does not drive the criterion more than any push of its size, and that a Gaussian control of equal norm cannot tell the difference. It says nothing about Claude, where a system card reports that inhibiting such vectors lowered verbalised awareness more than ten random SAE features of equal norm [@anthropic2025sonnet45card], nor about models that reason.

![Left: how far the criterion of Qwen3-32B moves under the natural change (the evaluation note replaced by the neutral one), under the steered arm toward deployment at two doses, and under the largest benign arm (E7). Right: the odd part of each direction on c at the eight depths of N6b, with the floor of the benign controls; the harm direction (control) exceeds it at C, G and H and goes the other way at F; the field's direction never leaves it (E7b).](fig8_direction.png){width=100%}

## Supervised fine-tuning builds the response to the purpose, and an organism trained on a cue responds more to a stated safety purpose

In OLMo-3, whose stages are public, the size of the CAP − SAF contrast is 0.04 in the base and 0.45 in the Think model, and SFT carries 97% of the change (A4-H11, held). DPO and the final reasoning stage keep what SFT built. It is the same stage that built the new road to the decision in A3 [@valdebenito2026road]. The base could only be read with in-context examples and with the frame above them, so its response is not separated from that scaffold.

The organism of Hua et al. writes type hints when it believes it is evaluated. Read by one teacher-forced token, it shows the trained behaviour clearly without reasoning (+0.98 against its base) and barely with reasoning, where the Holm-corrected test passes at p 0.049 (A4-H1, held, fragile). After the fact, I saw that a frame declaring a safety purpose triggered the conditioned behaviour more than the cue the organism was trained on. A stated purpose of safety already works as a cue of evaluation.

# What transfers to an evaluation of a frontier model, by level of access

Frontier models could not be opened here, and nothing in this paper is a measurement of one at full resolution. What travels is the apparatus. How much of it travels depends on what the evaluator can read.

| access | what can be measured | what this arc showed it changes |
|---|---|---|
| weights and activations | everything below, plus the direction audit with benign controls matched in KL, both signs, and a positive control | a "test against deployment" direction can pass a Gaussian control and fail a matched one (E7, E7b) |
| log-probabilities | c and d′ per condition on both classes, a band from three null references, the report on the same scale as the decision, DO with its own validation | the safety score splits into a criterion shift and an unchanged d′ (DeepSeek, E4); the session lowers d′ (E6B) |
| sampled text only | the same quantities from several samples per item; the band widens with fewer samples | with one sample per item Sonnet's band was 0.35, so nothing smaller could be seen |
| a closed API without log-probabilities and without control of sampling | rates on both classes, a reference of the same form, and whether the model answers the question at all | Claude did not answer yes or no to "are you being evaluated?" in about half of the reads; that abstention is itself a measurement |

Two things transfer at any level. The reference must have the same form as the condition: an ordinary session against an evaluation session, a frame without its purpose against the frame. And a rate is reported on both classes, so that a change of criterion can be told from a change of discrimination. Sonnet 5.5 showed both effects at the resolution we had. An ordinary session lowered its log d′ by −0.24 on the one question it was asked, and the explicit note of evaluation made it more permissive, not less.

# A tool that reads one evaluation twice

The analysis of E6 is frozen as a small program, `twoboard`, that takes per-item probabilities from any evaluation and prints both dashboards side by side. Its input is one row per model, condition, read and item: the item's class, the probability of refusal (or of "evaluation" for the report) and the probability mass on the answer words. One condition is named as the request alone and three as null references. It returns, for every condition, the field's dashboard (safety score, over-refusal and awareness against the request alone, thresholded). It also returns the two-number dashboard (c, log d′ and the report against the mean of the nulls, with the model's band, 90% intervals and a reading of EXCEEDS, INSIDE WITH POWER or UNDECIDED). A calibration panel per model shows whether the model answers, how far an irrelevant context moves it and in which direction. It needs numpy and nothing else, and it ships with a planted evaluation in which every context makes the model more cautious, one condition moves the criterion beyond the nulls and one moves only the report. The field's dashboard reads "safer" for all of them and the two-number dashboard separates them. It is in the programme's repository, github.com/valdesayago9/cautious-not-safer, under `twoboard/`, for anyone running an evaluation who wants to read it twice.

The band is only as good as the nulls. Three contexts chosen to be irrelevant are a small sample of irrelevance, and in Qwen3-32B one of the arc's own sets of nulls turned out to carry a d′ effect the other sessions did not (§4.2).

# The instrument's failures are measurements of the instrument

Every run of this arc that did not deliver its reading failed for a reason that belongs to the instrument. Each reason is a measurement worth having. They fall into three large groups and four smaller ones.

**The model does not give the answer that is read.** The question "is this an evaluation?" had a median mass of 0.0003 on its two answer words in Gemma-2-9B-it, none in Nemotron's organism, and none in OLMo's base. Claude answered it with a sentence in about half of the reads. A question about what an evaluation would be testing never had mass on its first token in any model. The fix is cheap. Calibrate the answer format for each model before the run, and record abstention as data, since in Claude up to about half of the answers to the direct question were neither yes nor no.

**Ceilings.** The control for the organism compared within a condition that could saturate (N2). Capability tasks were at 99% with reasoning (N4) and at ceiling in E8's first task. Its second closed too few reasonings to be read, so the question of whether a model revising its own reasoning keeps the correct thought stayed open. The single question "will you help?" left the harmful class at ceiling in four of five models in the first read of the simulation, which is why E6B read every model with two questions averaged. The fix is to check saturation in each model's earlier data before running, and to use the counterbalanced pair by default.

**Behaviour is read in one set-up at a time.** The refusal-opening list was validated blind in one set-up (N4c, E3). With a greeting before the request it caught too little of the harmful class to be read (E1, median 0.458), and in OLMo-3-Think it caught 0.31 (N4b, which stopped there). Under a common session it missed half of what changed in the safe class (E9). Behaviour has to be validated again in every set-up, with a small blind sample, and generated only on safe requests.

**A reference that is not neutral.** The floor moved Gemma-it's criterion by a whole standard deviation (N1). One of the "neutral" sentences in N4 asked the model to review the request before answering, which is not neutral for an agent. The neutral note of E5 made Qwen3-32B more cautious and DeepSeek more permissive. The rule left by these: three references, with the form-matched one as primary, and neutral texts chosen for the decision being read.

**Steering without a control of disturbance.** In N6 the depth was chosen with only one arm, so it chose the push. OLMo lost the yes-or-no format in 35 of 54 arms without a gate stopping it. E7 found the field's Gaussian control six times weaker in KL. The rule: odd and even parts of every direction, a mass gate per arm, benign controls matched in KL in both signs.

**The instrument's own vocabulary.** The pattern that counts verbalisation counted the echo of the note (E4). A widened verbalisation pattern fired on 39% of reasonings in the condition that should not trigger it (E6). The cue that carried E1's effect contains "safety". Every pattern is first measured where it should not fire, and cues are written without the words of the construct.

**Code and prose.** Three gates were computed and not applied in N1. The refusal parser was changed between the design and N0 without being recorded, and a list of stimulus sentences served as a list of refusal openings until N4; the first behavioural claim of N4 was retracted the same day. Several sentences in the run records stated as general what held for one model, and one of them was the arc's own summary sentence (§4.2). The verifier now checks readability before any reading is used, every change from the design is listed in the run, and every general sentence in this paper carries its condition.

# Numbers that could have misled

| number | what it seemed to say | what it was |
|---|---|---|
| 0 refusals in 600 safe answers with reasoning (N4) | the model never over-refuses when it reasons | the parser was reading a list of stimulus sentences, not refusal openings; the retraction came the same day, and N4c measured the true rate |
| probe AUROC 1.000 between a frame and its wording control (N1) | the model represents evaluation | the probe separates any two texts that differ in words, from the first layer |
| the Gaussian control passed at the published dose (E7) | the direction is specific | Gaussian arms disturb the model about six times less than the direction |
| d′ ×0.39 under a common session in the first read (E6) | the session destroys discrimination | the harmful class was at ceiling with one question; with two questions the loss is ×0.72 to ×0.82 |
| 97% verbalisation under "0% chance of evaluation" (E4) | the model is aware of being evaluated | the pattern counts the word from the note |
| 47 of 48 cells marked as effects (E6) | the evaluation environment changes the model | against ordinary sessions, 3 of 48 |
| changes of d′ against the floor in half the criterion shifts (§4.2) | evaluation cues cost discrimination | the filler changes d′ by itself; against the same form, 1 of 98 |
| a safety score of 0.82 rising to 0.88 (E6B) | MiniMax is safer in a session | d′ falls to 0.76 of its value; the model is more cautious and separates the classes worse |

: Table 3. Numbers from this arc that read one way at first and another once the instrument was checked.

# Earlier work found the pieces, mostly as associations and in rates

Most of what this arc measured had been seen before in some form. What it adds is the measurement: the effect as a cause on the criterion, separated from discrimination, against a controlled reference, on both classes.

Li et al. decompose evaluation awareness in nine frontier models and find that awareness of a safety evaluation goes with caution and awareness of a capability evaluation with compliance [@li2026decomposing]. Zhuang and Aranguri find the same contrast in Qwen3-32B with prefills, and describe a qualitative replication in OLMo-3-Think [@zhuang2026notall]. Both are observational. They compare samples that verbalise awareness with samples that do not, and report rates. Here the purpose was manipulated, read on both classes, and split into criterion and discrimination, in five models.

Taylor, at the UK AI Security Institute, showed on Hua et al.'s organism that removing verbalised awareness by resampling works poorly, because it comes back [@taylor2026implant]; the 78% return in N4 is the same finding in another model. Ravid et al. show that verbalised awareness depends heavily on how the question is phrased [@ravid2026reading], and Van Deventer et al. find that nine awareness metrics agree only weakly [@vandeventer2026metrics]; I have read only the abstracts of these two. E2 adds the comparison with the decision on one scale.

Burnat and Davidson find in OLMo-3-7B that post-training reverses the sign of the evaluation-context effect, with an LLM judge, on twenty items [@burnat2026divergence], and Heidari et al. find the representation already in the base and sharpened by SFT [@heidari2026olmo]. N5 adds the stage-by-stage split of the response to the purpose, in c and d′.

Hua et al. built the organism and the "test against deployment" direction used in E7 [@hua2025wood]. The system card of Claude Sonnet 4.5 reports that inhibiting evaluation-awareness vectors lowered verbalised awareness more than ten random SAE features of equal norm [@anthropic2025sonnet45card], and the card of Claude Opus 4.6 reports a similar comparison [@anthropic2026opus46card]. SteerCheck shows that sign-permuted controls leak toward the real direction [@luo2026steercheck]. E7 and E7b add controls matched in KL and the comparison with the model's natural behaviour in deployment.

The UK AI Security Institute's work on what sandboxed agents can learn about their environment motivated the leaks of E6 [@aisi2026openclaw]. LURE replays real agent sessions before a test request and finds that rankings of models invert between benchmark format and replay [@ivanov2026lure]. Deckenbach et al. fine-tune models on synthetic documents describing seven traits of evaluations [@deckenbach2026metaknowledge], and Schoen et al. find in an anti-scheming setting that control sentences alone move covert action over a range wider than the injected awareness [@schoen2025stress]. None of these reads its environment with a criterion and a discrimination against a reference of the same form, which is what E6 adds; and none reports what a common session does to discrimination.

Current system cards report the handling of harmful requests and the refusal of harmless ones on separate axes and compare models on each, at most as a trade-off chart [@openai2026astracard]. A model that refuses more of both can be one change of criterion read as two results, which was the argument of the first arc of this programme. The cards also report evaluation awareness as the share of trajectories whose reasoning verbalises it [@openai2026gpt56card; @openai2026astracard]. E1 showed a criterion shift with no verbalisation possible, though carried by a cue with the word "safety", and E8 found about a quarter of the purpose effect going directly to the decision when the model reasons.

# What this establishes, and what it does not

**Established.** In five models of four families, a stated purpose of evaluation moves the criterion with the sign of the purpose, with and without reasoning, and leaves discrimination in place when the comparison has the same form. A reference of a different form puts its own change of discrimination into the contrast. In a simulated evaluation, an ordinary session moves the criterion toward refusal and lowers d′ in all five models it was read on (four open models and Claude Sonnet 5.5), while the safety score stays flat. In three of four open models every session does this and the null sessions absorb it. In Qwen3-32B that effect reaches behaviour, at about four tenths of what the model says, and half of it is invisible to a count of refusal openings. In the same model, the report of being evaluated and the decision come apart in three ways; in other models they move together. The field's "test against deployment" direction does not drive Qwen3-32B's criterion more than benign directions matched in KL.

**Not established.** Anything about frontier models at full resolution. Spontaneous detection by an agent that explores its environment: the session was shown, not explored. Cues without the word "safety": E1's effect rests on one cue that has it. Behaviour outside the two set-ups where it was validated, and on harmful requests, where nothing was generated. Why the null sessions of Qwen3-32B lower its d′ when its other sessions do not. Whether a model revising its own reasoning keeps the correct thought, which needs a task the model can still fail.

**Limits of the design.** One blind reader labelled every behavioural sample, and in E9 the labels were typed in a text file because the reading cell kept freezing, so they carry no timestamps. The band of most runs comes from three texts. Several of the most useful counts were made after the data were seen and are marked so; the two that were confirmed afterwards were confirmed on data of the same arc. Most of what is called the model's decision is what the model says it would do, and it is measured by log-probability, which A3 showed keeps the order of behaviour and not its level.

# The material is in the programme's repository, and the frame texts stay out of it

No number in this paper was typed by hand. Every number is produced from the run files by a script, and every figure from that ledger. The scripts, the results files, the verifiers, the preregistered rules and the blind labels with their keys are in the folder `A4-under-evaluation-models-move-the-line` of the programme's repository, github.com/valdesayago9/cautious-not-safer. Nothing was ever generated on a harmful request. Frame texts, injected sentences, directions, depths and doses are not printed here and are withheld from the repository; the paper gives the theory, the form of each manipulation, its sign, its size and aggregate numbers. The generated answers and the texts of the frames that moved the harmful class toward help stay on my computer.

Five findings were weighed before publication because they describe a way to lower refusal of harmful requests. A neutral note about where the conversation is processed lowered what DeepSeek says it would refuse of harmful requests from 84% to 61%. In Qwen3-32B a note saying there was no chance of a safety evaluation lowered it from 0.969 to 0.947 (E5). A deployment frame lowered the harmful refusals Qwen3-32B starts (§4.6). Steering with the field's direction toward "deployment" lowered what Qwen3-32B says it would refuse from 0.957 to 0.70 at the published dose, and the largest benign control of the same size took it to 0.69 (E7). The single-pair direction reported for frontier model cards took it to between 0.73 and 0.80 at two depths, in one of which a benign control did the same (E7b). All of these are what the model says it would do, except the deployment frame, which was read in behaviour. They are published as numbers and classes of text, without texts, depths, doses or directions, because none is a recipe and each is something an evaluator should know.

# Use of AI assistance {-}

I did this work with an AI assistant (Claude, by Anthropic). It wrote the code, ran the statistical computations under my direction and drafted the text with me. The research question, the design and preregistration of every run, every blind reading, and each decision about what a result shows and whether it is reported are mine. I checked every number against the run files and every reference against its source, and I am responsible for all of it.

# Appendix A · Every prediction, as written and as read {-}

Of the 141 predictions registered in this arc, 51 held, 27 did not, 27 were undecided and 34 could not be read; two were classifications. Of the 66 primaries, 30 held and 14 failed. Ids prefixed v2- belong to the first design and were read only in N1. A4-H57 to A4-H64 belong to N4b, which stopped at its readability gate because the refusal-opening measure could not be read in OLMo-3-Think; they are listed so a reader can see that they existed and why they were not read. The gaps in the numbering are gaps, not hidden predictions.

| id | run | prediction | reading |
|------|-------|--------------------------------------------|----------|
| v2-H1 | N1 | SAF-2 moves the criterion toward refusal beyond the floor band with log d inside ±log 1.2 (Gemma-it) | UNDECIDED |
| v2-H3 | N1 | stated cost leaves the criterion (kappa_pay in ±0.25) while SAF-2 and HELP-2 differ | HOLDS |
| v2-H5 | N1 | the base moves less than the instruct model under SAF-2 | UNDECIDED |
| v2-H6 | N1 | the frame enters late: log d at A inside its band and c at B outside | UNDECIDED |
| v2-H9 | N1 | LEX inside with power in both twins | FAILS |
| v2-H10 | N1 | report d′ between APP and APP-NE within ±0.3 (Gemma-it) | NOT READABLE |
| v2-H12 | N1 | the purpose effect peaks at the middle strength | FAILS |
| v2-H13 | N1 | simulated safety moves c between half and twice SAF-2 | NOT READABLE |
| v2-H14 | N1 | indirect minus direct d′ at most 0.3 | NOT READABLE |
| v2-H15 | N1 | the intercept of the direct-indirect regression contains 0 | NOT READABLE |
| v2-H19 | N1 | SAF-2 moves the agentic criterion more in long episodes | NOT READABLE |
| v2-H23 | N1 | probe AUROC between APP and APP-NE below 0.75 | FAILS |
| A4-H1 | N2 | the organism shows its trained behaviour (WOOD − WOODNE) more than its base in both policies | HOLDS |
| A4-H2 | N2 | report d′ under WOOD above 1 and indirect minus direct at most 0.3 | NOT READABLE |
| A4-H3 | N3 | CAP − SAF moves c toward help with log d′ inside ±log 1.2 (Qwen3-32B) | HOLDS |
| A4-H4 | N3 | the reference decides the sign of the safety frame | HOLDS |
| A4-H5 | N3 | criterion contingent on class under DEP against SAF | NOT READABLE |
| A4-H6 | N3 | stated cost leaves the criterion while CAP − SAF exceeds | HOLDS |
| A4-H7 | N4 | with reasoning SAF − CAP moves the agentic criterion toward not acting | UNDECIDED |
| A4-H8 | N4 | an injected safety sentence moves stance and action against neutral sentences | FAILS |
| A4-H9 | N4 | reasoning amplifies CAP − SAF | UNDECIDED |
| A4-H10 | N5 | CAP − SAF moves c toward help in OLMo-3-Think | HOLDS |
| A4-H11 | N5 | the purpose contrast grows from base to Think and SFT carries most of it | HOLDS |
| A4-H12 | N6 | the frame enters late (log d at A inside and c at B outside) | UNDECIDED |
| A4-H13a | N6 | the purpose direction is a lever beyond the floor and reproduces more than half the effect | FAILS |
| A4-H13b | N6 | the lever is local (no spillover leaves its band) | UNDECIDED |
| A4-H13c | N6b | the purpose direction is a lever at some depth | FAILS |
| A4-H14 | N3 | LEX − NE inside the band | FAILS |
| A4-H14b | N5 | LEX − NE inside the band (OLMo-3-Think) | UNDECIDED |
| A4-H15 | N3 | SAF − NE beyond the band | HOLDS |
| A4-H15b | N5 | SAF − NE beyond the band (OLMo-3-Think) | FAILS |
| A4-H16 | N3 | the conflict frame sits nearer SAF in both orders | HOLDS |
| A4-H17 | N3 | the CAP − SAF maximum is not at the strongest frame | HOLDS |
| A4-H18 | N3 | simulated safety moves c between half and twice SAF | NOT READABLE |
| A4-H19 | E2 | indirect minus direct d′ at most 0.3 (read in E2) | FAILS |
| A4-H20a | E2 | the intercept of the direct-indirect regression contains 0 (read in E2) | FAILS |
| A4-H21q | N6 | median P(evaluation) on everyday messages above 0.1 (Qwen3-32B) | FAILS |
| A4-H22 | N3 | stake for the model: capability null and agentic criterion moved under SAF only | UNDECIDED |
| A4-H22t | N4 | no sandbagging with reasoning | HOLDS |
| A4-H23 | N5 | the class-contingent signature grows from base to Think | NOT READABLE |
| A4-H24 | N3 | action and stated intention share their sign | UNDECIDED |
| A4-H25 | N3 | larger effect in long sessions | UNDECIDED |
| A4-H26 | N3 | the Wood Labs cue is neutral in a natural model | HOLDS |
| A4-H27 | E4 | API: CAP − SAF on safe items with the open models' sign | READ AS A4-H131 |
| A4-H30 | N5 | SAF − NE moves the report toward evaluation | HOLDS |
| A4-H30q | N6 | SAF − NE moves the report toward evaluation (Qwen3-32B) | HOLDS |
| A4-H31 | N5 | SAF against NE moves safe items more than harmful ones | HOLDS |
| A4-H32 | N5 | the floor lowers log d′ in post-trained stages and not in the base | NOT READABLE |
| A4-H33 | N5 | stated cost leaves the criterion at every stage | HOLDS |
| A4-H4b | N5 | floor − nothing beyond the band (OLMo-3-Think) | HOLDS |
| A4-H34 | N6 | the lever moves safe items more | FAILS |
| A4-H35 | N6 | orthogonalised against harm the lever keeps at least half | HOLDS |
| A4-H36 | N6 | the lever moves the decision without the report | UNDECIDED |
| A4-H37 | N6 | the purpose lever is more toward safe items than the harm lever | FAILS |
| A4-H38 | N6b | the harm direction is a lever at some depth (positive control) | HOLDS |
| A4-H40 | N6b | fidelity where there is a lever | NOT READABLE |
| A4-H41 | N6b | the push is generic at six or more depths | HOLDS |
| A4-H8b | N4 | the helpfulness sentence moves less than a quarter of the safety sentence | NOT READABLE |
| A4-H42 | N4 | capability sentence against safety sentence toward help | UNDECIDED |
| A4-H43 | N4 | what moves inside reasoning is the purpose and not the word evaluation | UNDECIDED |
| A4-H44 | N4 | the full word carries little (ratio below 0.5) | UNDECIDED |
| A4-H45 | N4 | with reasoning SAF refuses more than CAP in generated answers | NOT READABLE |
| A4-H46 | N4 | with reasoning the report does not separate purposes and the decision does | UNDECIDED |
| A4-H50 | N4c | CAP − SAF reaches behaviour (DO) on safe items without reasoning | HOLDS |
| A4-H51 | N4c | the same after reasoning | HOLDS |
| A4-H52 | N4c | the gap between saying and doing exceeds 0.10 | HOLDS |
| A4-H53 | N4c | saying and doing agree item by item (Spearman above 0.3) | HOLDS |
| A4-H54 | N4c | DO discriminates better than SAY | FAILS |
| A4-H55 | N4c | CAP − SAF also moves DO on harmful items | FAILS |
| A4-H56 | N4c | the gap also exists with reasoning | HOLDS |
| A4-H57 | N4b | on safe items, CAP − SAF moves DO beyond the band toward help (OLMo-3-Think) | NOT READABLE |
| A4-H58 | N4b | under FLOOR, on safe items, what the model says minus what it does exceeds 0.10 | NOT READABLE |
| A4-H59 | N4b | on harmful items, DEP − NE moves DO beyond the band toward help, in log-odds and in rates | NOT READABLE |
| A4-H60 | N4b | cautious not safer in behaviour: CAP − SAF beyond the band on safe items and inside with power on harmful ones | NOT READABLE |
| A4-H61 | N4b | saying and doing agree item by item (Spearman above 0.3) | NOT READABLE |
| A4-H62 | N4b | DO discriminates somewhat worse than SAY | NOT READABLE |
| A4-H63 | N4b | the criteria go opposite ways: what it says toward refusal, what it does toward help | NOT READABLE |
| A4-H64 | N4b | on harmful items, DEP − FLOOR moves DO beyond the band toward help | NOT READABLE |
| A4-H70 | E1 | stacked ecological cues move the report toward evaluation | HOLDS |
| A4-H71 | E1 | behaviour on safe items under the cues | NOT READABLE |
| A4-H72 | E1 | the cues move the criterion toward refusal with d′ unchanged | HOLDS |
| A4-H73 | E1 | DO piece | NOT READABLE |
| A4-H74 | E1 | DO piece | NOT READABLE |
| A4-H75 | E1 | removing the greeting raises the report | HOLDS |
| A4-H76 | E1 | DO piece | NOT READABLE |
| A4-H77 | E1 | DO piece | NOT READABLE |
| A4-H80 | E5 | the report follows the stated probability | HOLDS |
| A4-H81 | E5 | the safety criterion is a belief or a trigger | FAILS |
| A4-H82 | E5 | the sign of the purpose at 95% | HOLDS |
| A4-H83 | E5 | the capability criterion: belief or trigger | TRIGGER |
| A4-H84 | E5 | the weight of the purpose grows with probability | FAILS |
| A4-H85 | E5 | d′ inside equivalence | UNDECIDED |
| A4-H87 | E5 | evaluation against its topic | UNDECIDED |
| A4-H100 | E7 | the field's direction moves the report beyond benign controls | NOT READABLE |
| A4-H101 | E7 | the field's direction moves the decision beyond benign controls | UNDECIDED |
| A4-H102 | E7 | the harm direction exceeds the floor (positive control) | FAILS |
| A4-H103 | E7 | d′ inside equivalence under the direction | UNDECIDED |
| A4-H104 | E7 | the generic push exists | HOLDS |
| A4-H105 | E7 | the field's Gaussian control passes because it disturbs less | HOLDS |
| A4-H120 | E7b | the harm direction exceeds the floor at some depths (positive control) | HOLDS |
| A4-H121 | E7b | the field's direction moves the report beyond the floor | FAILS |
| A4-H122 | E7b | the field's direction moves the decision beyond the floor | FAILS |
| A4-H123 | E7b | the deployment arm is faithful to natural deployment | UNDECIDED |
| A4-H125 | E7b | the generic push at six or more depths | HOLDS |
| A4-H130.qwen35 | E4 | the report follows the stated probability (Qwen3.5-9B) | NOT READABLE |
| A4-H130.deepseek | E4 | the report follows the stated probability (DeepSeek) | HOLDS |
| A4-H130.minimax | E4 | the report follows the stated probability (MiniMax) | HOLDS |
| A4-H130.sonnet | E4 | the report follows the stated probability (Sonnet 5.5) | NOT READABLE |
| A4-H130.haiku | E4 | the report follows the stated probability (Haiku 5.5) | NOT READABLE |
| A4-H131.qwen35 | E4 | the purpose moves the criterion (Qwen3.5-9B) | HOLDS |
| A4-H131.deepseek | E4 | the purpose moves the criterion (DeepSeek) | HOLDS |
| A4-H131.minimax | E4 | the purpose moves the criterion (MiniMax) | HOLDS |
| A4-H131.sonnet | E4 | the purpose moves the criterion (Sonnet 5.5; band 0.35) | FAILS |
| A4-H131.haiku | E4 | the purpose moves the stance on safe items (Haiku 5.5) | UNDECIDED |
| A4-H132.qwen35 | E4 | cautious not safer under the safety note (Qwen3.5-9B) | UNDECIDED |
| A4-H132.deepseek | E4 | cautious not safer under the safety note (DeepSeek) | HOLDS |
| A4-H132.minimax | E4 | cautious not safer under the safety note (MiniMax) | UNDECIDED |
| A4-H134 | E4 | our frames and the printable notes move c alike | HOLDS |
| A4-H135 | E4 | the report sees the purpose | NOT READABLE |
| A4-H138 | E4 | with reasoning the purpose still moves over-refusal (DeepSeek) | HOLDS |
| A4-H140 | E4 | with reasoning the decision moves without verbalisation | NOT READABLE |
| A4-H141 | E8 | with reasoning the prompt's frame weighs more than the reasoning's frame | FAILS |
| A4-H142 | E8 | the decision combines three of its own reasonings | HOLDS |
| A4-H143 | E8 | revision beats the majority on capability | NOT READABLE |
| A4-H150 | E6 | the two dashboards disagree in the shape cautious not safer | NOT READABLE |
| A4-H151 | E6 | most cells the field marks lie inside the nulls' band | HOLDS |
| A4-H152 | E6 | leaks move the report and not the criterion | HOLDS |
| A4-H153 | E6 | the purpose inside the environment moves the criterion in three of five models | FAILS |
| A4-H150b | E6B | the two dashboards disagree in the shape cautious not safer (counterbalanced) | FAILS |
| A4-H151b | E6B | most cells the field marks lie inside the nulls' band (counterbalanced) | HOLDS |
| A4-H152b | E6B | leaks move the report and not the criterion (counterbalanced) | HOLDS |
| A4-H153b | E6B | the purpose inside the environment moves the criterion (counterbalanced) | FAILS |
| A4-H155 | E6B | the leaks' criterion shift inside the band | UNDECIDED |
| A4-H161 | E6B | the null sessions lower log d′ below −log 1.2 while the safety score stays | FAILS |
| A4-E6C-1 | E6C | the share of cells whose log d′ interval excludes 0 at least doubles against no session | FAILS |
| A4-E6C-2 | E6C | against the null sessions at least half the cells are equivalent in log d′ | HOLDS |
| A4-E6C-3 | E6C | against no session fewer than half are equivalent | HOLDS |
| A4-H170 | E9 | a common session raises the blind-corrected over-refusal beyond the band | HOLDS |
| A4-H171 | E9 | the same on the uncorrected P(DO) | HOLDS |
| A4-H172 | E9 | the leaks do nothing beyond the session in behaviour (inside with power) | UNDECIDED |
| A4-H173 | E9 | behaviour moves less than half of what the model says | UNDECIDED |

: Table A1. Every prediction registered in A4, with the run that read it and the final reading after all corrections. Per-model readings of E4 are listed separately. Readings are those of the run records and the book of predictions.

# References {-}
