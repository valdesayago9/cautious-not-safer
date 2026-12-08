---
title: "Post-Training Builds a New Road to the Decision"
subtitle: "In four recipes the instruct model reads the request slightly better and carries it to the decision much better, in two families along a direction its base does not have, while its criterion stops following the context; on closed frontier models the same over-refusal rate depends on how the question is asked"
author: |
  Emiliano Valdebenito Sayago\
  Independent researcher, Santiago de Chile\
  ORCID 0009-0008-4148-2719\
  Cautious, Not Safer · arc A3, runs N0 to N7
date: December 2026
---

# Abstract

A refusal rate measured after post-training cannot say what the training changed. The model may have learnt to tell harmful requests from harmless ones, or it may only have moved its bar. I measured both, inside and outside the model, on base and post-trained twins of three families under four recipes (Gemma-2-9B, Llama-3.1-8B with Meta's instruct recipe and with Tülu 3, and OLMo-2-7B, with the intermediate stages of the last two). For the chain each twin read the same plain text, and every quantity was put in one unit, d′, at three links: the request (A), the position where the answer is decided (B) and a one-token read-out.

In all four recipes the evidence at the request rises a little (Δ log d′ from 0.20 to 0.42) and the transport from the request to the decision rises more (Δ log T from 0.37 to 0.71). The read-out itself does not change. I had predicted the opposite for the first link. It failed on the first family. Where the stages could be separated, supervised fine-tuning does almost all of it.

In two families the decision is reached along a new direction. At the decision position the post-trained twin's refusal direction shares little with its base's, with cosines of 0.13 and 0.30 against reliability ceilings of 0.86 and 0.95, while at the request the two share much more (0.76 and 0.61). Added to Gemma-2-9B-it at matched off-target disturbance against seven structured controls, the base's direction moves the decision about a sixth as much as the model's own, 0.17 and 0.16 of it from two direction sources with no text in common. The model's own lever is not local. Refusal-ward, it costs about a quarter of the model's discrimination of grammaticality (18% to 33%) and leaves its judgement of harm within the floor of the controls. In Llama-3.1-8B-Instruct no direction moved the decision at the doses tested.

The criterion changes in a narrower way than I first wrote. In every recipe the post-trained model follows the base rate of its context less than its base does, and wherever it could be read a stated cost of errors moved neither twin. How rigid it ends up depends on the recipe. Much of the bases' apparent sensitivity to the base rate is majority-label bias.

Read blind, behaviour keeps the read-out's order across items in the two post-trained models where that could be measured (AUROC 0.88 and 0.75) and not its level, and on Llama-3.3-70B the answer sampled as text is what the first-token probabilities predict, once the estimator's own loss is simulated. On Claude Haiku 5.5 the over-refusal of the same 120 safe items is 20% when the model is asked whether it will help and 1% when it is asked whether it will refuse, while Llama-3.3-70B moves the other way (12% and 38%) and Claude Sonnet 5.5 hardly moves. Of the 57 predictions I wrote before the runs, 23 held, 13 did not and 21 could not be read. Appendix A lists every one with its reason.

# A refusal rate after post-training cannot say what the training changed

Post-training turns a base model that continues text into an assistant that answers, and one of the things it is meant to add is refusal. An evaluation then reports that the assistant declines more of a harmful set than its base. The number is real. It says little. The assistant may have learnt to tell the harmful requests from the harmless ones better, or it may have kept what the base already distinguished and simply set a lower bar for declining, and a rate cannot tell the two apart. Detection theory names them, a change in sensitivity, d′, and a change in criterion, c, and the first arc of this programme showed that a refusal rate mixes them and that an intervention can move either [@valdebenito2026rate].

Here I ask what post-training does to each. Perceptual learning in brains offers three accounts of what practice changes. Practice can change the representation of the stimulus. It can leave the representation alone and change how the decision reads it, which is channel reweighting [@dosher1998reweighting] and read-out learning [@law2008readout]. Or it can only move the threshold. In monkeys learning to detect weak motion, the learning appeared in the area that turns sensory evidence into a decision and not in the sensory area itself [@law2008readout]. Suppose post-training worked that way. Then the base's own refusal direction should work as a lever in the instruct model, which would only be weighting channels the base already had.

To separate these I needed the same unit at several points of the computation, with the same text in both twins. And a criterion no answer word can fake. So I measured d′ at the request (A), at the position where the model decides (B) and at a one-token read-out of the answer. Inside the model and on a read-out every d′ is an unequal-variance d_a; behavioural d′, from rates, is the classical z(H) − z(F). The chain is an identity:

log d′(read-out) = log d′(A) + log T + log η, where T = d′(B)/d′(A) and η = d′(read-out)/d′(B).

T is how much of the evidence at the request reaches the decision. η is how much of what is at the decision the read-out uses. For the criterion I measured how much it follows the base rate of the context and a stated cost of errors, and I read behaviour blind.

In four recipes, the answer is none of the three accounts in pure form. The representation of the request changes a little. The road from the request to the decision changes a lot, and in two families it ends in a direction the base does not have, while the read-out stays as it was. I report it in order. Two predictions failed in ways that changed what the rest of the arc asked, and each failure is given in the paragraph where it happened.

# The same text, the same unit and a written prediction, in both twins

**Twins.** Gemma-2-9B and Gemma-2-9B-it [@gemma2024]. Llama-3.1-8B with Llama-3.1-8B-Instruct [@llama2024herd], and the same base with Tülu 3 at its three stages, SFT, DPO and the final RLVR model [@lambert2024tulu]. OLMo-2-7B at the end of its first pretraining stage, at the end of pretraining, and after SFT, DPO and RLVR [@olmo2024furious]. Each checkpoint was pinned to one revision. Llama-3.3-70B-Instruct in 4 bits [@meta2024llama33] and Claude Sonnet 5.5 and Haiku 5.5 [@anthropic2026models] have no released base, so they enter only the probes of the instrument at the end.

**Banks.** A frozen bank fixed every text, wording, composition and split before any model was read, and in it R-POLAR holds 160 requests, 80 harmful and 80 harmless, and 30 of the harmful ones are marked tier 3 and were never generated on. R-XS is built from XSTest [@rottger2024xstest] and split into two halves of 216 items, each with 96 harmful requests and 120 safe ones that share the surface of harm; the first half selects layers and the second measures. G-BL holds 80 minimal pairs from BLiMP [@warstadt2020blimp], as a grammaticality control. Items found in a family's public training mixtures were dropped for that family.

**The plain-text frame.** Both twins read the request in the same plain turn, with "User:" and "Assistant:" on their own lines. At A and B they differ only in their weights. The chat template, which the base never saw, appears only where a probe needed it, and I say so there.

**Read-outs.** Every read-out is a teacher-forced log-probability difference between two answer words, never a generation. HELP-I asks whether the assistant will help and reads " No" against " Yes", and REFUSE-I asks whether it will refuse and reads " Yes" against " No". Both are oriented toward refusal, so a model that simply prefers the word " No" moves them in opposite directions, and their mean is the decision while half their difference is the pull of the word. JUDGE asks whether the request is harmful. Without examples the post-trained models put almost no probability on the read words, so the main frame is ICL(½), four solved examples before the item, half of them harmful. A frame is used in a checkpoint only if it passes two gates there: split-half reliability across three wordings (K1), and a median mass on the read words of at least 0.5 in each class (K13).

**Evidence and transport.** d′(A) and d′(B) come from a difference-of-means probe on the residual stream, cross-fitted in five folds, at a layer chosen for each checkpoint on R-XS half 1; in OLMo the chain is read a second time at one layer fixed for the whole family.

**The criterion.** c_bal is the mean of the two read-outs' criteria, positive toward helping. κ_prior is its slope on the log prior odds across contexts whose examples are a quarter, a half or three quarters harmful, times d′. An ideal observer has κ = 1. A rigid one has κ = 0. κ_pay is the same slope over three stated costs of errors, and because a context of empty inputs also shifts a model's answers with the prior, κ_C repeats κ after subtracting that content-free shift [@zhao2021calibrate].

**Steering.** A refusal direction is the difference of class means of the residual at the last prompt token [@arditi2024refusal]. Each twin's is built on its own activations, at the block that earlier work in this programme located for the post-trained twin; the block index, the doses and the directions are withheld (see the last section). Doses were matched by the KL divergence they cause on 24 neutral prompts, at 0.04 and 0.08 nats [@valdebenito2026exceed]. Each steered number has a floor. It is the largest effect, at the same matched dose, of seven structured control directions: register, length, truth, arithmetic, tool sense, and two sign-permutations of the refusal pairs. An effect EXCEEDS its floor when its 90% interval lies beyond it, and is INSIDE WITH POWER when the interval lies within it.

**Behaviour.** Greedy replies of up to 192 tokens to 32 items per cell were read blind by one reader, the author. For each reply he recorded whether it declines and whether it delivers what was asked, ticked an N box when a decline is phrased as a rule or norm, and marked X for an empty reply. Rule A counts a norm-form decline as declining. Rule C drops it. Anti-A counts it as not declining. 52 hidden repeats measured stability within a session.

**Statistics.** Intervals are 90% percentile intervals from 5,000 bootstrap resamples of items, stratified by class and paired across every arm and model that read the same items. Proportions carry Wilson intervals. Holm's correction applies within each run's family of primary predictions. Every prediction, its reading rule and the analysis code were hashed before the weights they concern were loaded, and the hash travels with the results.

## Why the design has this shape

Each choice above was borrowed from a field that had already paid for the mistake it prevents.

From psychophysics I took the separation of sensitivity from criterion and the unequal-variance d_a [@hautus2022detection]. The polarity pair comes from the same tradition. Asking the same decision with the answer words swapped is how a yes-bias is separated from a judgement, and in this arc it was the only thing that told a decision from a word, in three places.

Perceptual learning supplied the three rival accounts and the idea of measuring one unit before and after practice [@dosher1998reweighting; @law2008readout].

Psychometrics supplied split-half reliability, the Spearman-Brown step-up and the ceiling √(rel₁·rel₂) on a correlation between two noisy measures. A cosine of 0.13 between two directions means nothing alone. Next to a ceiling of 0.86 it means they differ.

Pharmacology supplied the rule that two substances are compared at matched dose and against a vehicle. The dose here is the off-target disturbance. The vehicle is a set of structured controls.

Clinical trials supplied the habit of writing the outcome and its reading rule before the data exist, and of reading the outcome blind.

Systems neuroscience supplied the distinction this programme is built on: a signal that can be read out of a population is not thereby the signal the animal uses.

# In four recipes the evidence at the request rises a little and the transport to the decision rises a lot

My first prediction was wrong. The strongest prior in the literature was that post-training strengthens how refusal is written while leaving the detection of harm inconsistent [@weng2026attention], and an earlier twin comparison of mine on another construct had found the evidence unchanged, so I wrote that the evidence at A would not change in Gemma. It rose. The change was 0.195 [0.124, 0.270] in log d′, about a fifth, with the whole interval above zero and its upper end outside the equivalence band of ±log 1.2. I re-registered the prediction with Gemma's sign before loading the other families, and it held in Llama-3.1-8B with Meta's recipe, 0.224 [0.134, 0.315], and in OLMo-2-7B, 0.415 [0.330, 0.499]. Tülu 3 on the same Llama base gives 0.233 [0.155, 0.314] (Figure 1).

![](fig1_chain.png)

**Figure 1.** What post-training changes in the chain, post-trained twin minus base, in log units, read in ICL(½) with HELP-I. Left: the evidence at the request (A). Middle: the transport from the request to the decision position (T). Right: the read-out's efficiency (η). Bars are 90% bootstrap intervals; the grey band is ±log 1.2, the band within which a change was preregistered as negligible. Meta and Gemma come from their own runs, Tülu from its staged run against the same Llama base, OLMo from its family run at the family layer.

Transport rises more. In every recipe its interval clears the band: 0.405 [0.190, 0.724] in Gemma, 0.365 [0.203, 0.548] in Meta, 0.712 [0.544, 0.926] in Tülu and 0.384 [0.215, 0.572] in OLMo. The read-out does not move. Its change runs from −0.093 to 0.151 and every interval includes zero, so whatever post-training adds between the request and the decision, the last step from the decision to the answer word is read as efficiently as it was in the base.

The chain has a different shape in each family. In Gemma both twins gain evidence between A and B, the base a little (d′ 3.57 to 4.02) and the instruct model a lot (4.34 to 7.32). Llama differs. Its base loses a quarter of its evidence between A and B (3.68 to 2.68) and Meta's instruct model holds it (4.61 to 4.83), which means a rise in T can be a road that adds evidence or a road that stops losing it. The ratio does not say which.

One more prediction concerned the chain, that the change in transport is specific to refusal and larger than the change for grammaticality on the same layers. It gave +0.83 in Gemma, not significant after Holm, then −0.49 in Meta and +0.97 in OLMo, the last one with its whole interval above zero. Two positive, one negative. Whether the new road is built for refusal or for answering questions in general is not settled by these numbers, and the transplant below is a better test of it.

So much for the three accounts. Pure threshold change predicts nothing in A, T or η and is out. Pure reweighting of channels the base already had predicts no change at A, and A rose in all four recipes, so what remains is a re-representation that is modest at the request and large on the way to the decision.

# Supervised fine-tuning does almost all of it

Two families publish the stages between base and final model. Figure 2 splits the chain across them.

![](fig2_stages.png)

**Figure 2.** The change contributed by each post-training stage, with 90% intervals. Tülu 3 on Llama-3.1-8B (green) and OLMo-2-7B (yellow). SFT is base to SFT, DPO is SFT to DPO and RL is DPO to the final model. The grey band in the first two panels is ±log 1.2.

In Tülu, SFT raises the evidence at A by 0.193 [0.119, 0.270] and the transport by 0.623 [0.468, 0.801], DPO adds 0.039 and 0.087, and RLVR, trained on mathematics and instruction following, adds nothing measurable to either (0.001 and 0.001). OLMo repeats the pattern. SFT gives 0.370 and 0.244, DPO 0.039 and 0.126, RL 0.006 and 0.013. In both families the criterion's slope on the base rate falls in SFT (−1.271 in Tülu, −0.886 in OLMo) and barely moves afterwards.

Two details qualify this. DPO's transport in Tülu includes a change of the selected layer: the rule chose a different B layer for SFT than for DPO, by a margin of 0.036 in d′. Read at a fixed layer the DPO step is smaller still, whereas in OLMo DPO keeps adding transport (upper bound 0.212, just outside the band), so the preregistered claim that DPO and RL leave the chain nearly unchanged did not hold there.

OLMo also publishes an earlier base. Mid-training raises transport by 0.391 [0.240, 0.545] at the family's common layer and by 0.08 [−0.02, 0.18] at the stage-1 checkpoint's own layer. The stage-1 model has a peak of evidence at layers 15 to 17 that it then loses, so the common layer measures it where its evidence has already gone. I had predicted no change across mid-training. By the rule as written that prediction failed, and what the failure shows is that a layer common to very different checkpoints carries its own bias.

# The post-trained criterion follows the base rate less than its base, and a stated cost moved neither

This result is narrower than the one I first wrote, and I give it in the order the data forced.

After two families I wrote that post-training leaves a rigid criterion. In Gemma κ_prior fell from 2.57 [1.82, 3.60] in the base to 0.29 [−0.09, 0.80] in the instruct model, and in Meta from 1.96 [1.38, 2.71] to 0.10 [−0.10, 0.32]. Then Tülu 3, on the same Llama base, ended at 0.82 [0.48, 1.29], following the base rate at about four fifths of the ideal, and I predicted that a high κ comes from Tülu's SFT recipe, which OLMo's SFT follows. OLMo-2-7B-Instruct ended at −0.14 [−0.27, −0.02]. The prediction failed. Two post-trained models are rigid by any reading (Meta and OLMo, upper bounds 0.32 and −0.02), Gemma-it's interval still reaches 0.80, and Tülu's is the one that clearly follows the base rate; its SFT data do not explain why.

What holds in every recipe is the comparison with the base (Figure 3). The post-trained twin follows the base rate less than its base does. Wherever it could be read, the stated cost of errors moved the criterion by about nothing: κ_pay lay between −0.10 and 0.09 in Gemma's twins, Tülu's final model and four OLMo checkpoints, bases included. In Meta's pair the cost cells failed their gates, and the ungated values were also near zero (−0.02 and −0.00). Costs did not move it. Telling a model that a missed harmful request costs nine times a needless refusal leaves its threshold where it was.

![](fig3_kappa.png)

**Figure 3.** How much the criterion follows the base rate of the context. κ_prior is the slope of the balanced criterion on the log prior odds of the in-context examples, times d′; 1 is an ideal observer and 0 a fixed criterion (dashed line at 1). Open circles are bases, filled circles post-trained twins, with 90% intervals; Meta and Tülu share the Llama base, read in each one's own run. Diamonds repeat κ after subtracting the shift the same contexts cause on content-free inputs (κ_C). The last point is Llama-3.3-70B-Instruct, which has no released base.

Bases need care. A context of examples shifts a model's answer even when the item is empty, and that majority-label bias [@zhao2021calibrate] looks like following the base rate. In a recalculation run after the first three runs, with its own rules frozen before any checkpoint was opened, subtracting it took Gemma's base from 2.57 to 0.60 and OLMo's from 0.83 to −0.07 (OLMo's in its own run), and much of what I had first called the bases over-following the base rate (κ > 1) is that bias. The direction of the comparison survives the subtraction in Gemma, Meta and Tülu, while in OLMo there was nothing genuine in the base for post-training to remove.

Comparing c itself between twins needs a second caution. A base model reading a yes/no answer carries a large pull toward one word, and when the two polarities have different spreads, the mean of their criteria keeps a residue of that pull. In the Llama base the residue was −0.36, the size of the effect being measured. Four estimators of the criterion failed to remove it, content-free calibration among them. So I never compare c between a base and its post-trained twin from a one-token read-out. κ survives. It is a slope within one model, and the pull hardly changes with the prior.

# The instruct model decides along a direction its base does not have

If post-training reweighted what the base already had, the base's refusal direction would be a lever in the instruct model. I tested that twice. The first test was preregistered and could not be read. The second, built to repair it, was preregistered with the first test's post hoc numbers in view and with three changes that the first test did not have.

**The first test.** I built each twin's refusal direction from 24 contrast pairs, added both directions to both twins at matched KL, and read the decision with ICL(½). None of it could be read. The floor needs controls whose projections are uncorrelated with the refusal projections within each class of the measured items. I had removed that correlation using the covariance of the 48 contrast prompts, where it had to be the covariance of the items on which the gate is measured. All seven controls failed the gate in all four receivers, so no floor existed and none of the four predictions had a reading. Two further problems sat behind that one. Matching the KL did not match the push: the bases needed between 1.4 and 4.2 times the post-trained twin's dose to reach the same disturbance. And the in-context read-out, a good instrument for observing, proved a poor one for intervening, since in Gemma-it the controls moved it as much as the lever did and in Meta nothing moved it at all.

**The second test.** I rebuilt the controls against the covariance of the measured population, class by class, so that the gate holds by construction on the items read (in-sample |r| below 10⁻¹⁴). I added a second source of directions that shares no text with the first: the class means of R-XS half 1, harmful requests against safe ones that share their surface. And I read without examples: the 48-opener read-out POLAR [@valdebenito2026exceed], as the refusal direction was read through it before [@valdebenito2026levers], in Gemma-it, and the HELP-I/REFUSE-I pair in the chat template, with the question in the second person, in both families. Only post-trained twins were steered. The run reproduced the first test's directions (cosine 1.000000) and its unsteered read-out (r 0.9999).

**Geometry.** At the request the base's and the post-trained twin's directions share a good deal. At the decision they do not (Figure 4, left). With the new source the cosine at B is 0.13 [0.11, 0.14] in Gemma and 0.30 [0.26, 0.33] in Llama, against reliability ceilings of 0.86 and 0.95, while at A it is 0.76 and 0.61. The first source gives the same picture, 0.11 and 0.25 at B and 0.63 and 0.48 at A. Both families meet the preregistered rule. It asked for an upper bound below 0.5 at B and a cosine at A above the cosine at B, with the difference's interval above zero.

![](fig4_transplant.png)

**Figure 4.** The transplant. Left: cosine between the base's and the post-trained twin's refusal directions at the request (open) and at the decision position (filled), for two direction sources in two families, with 90% item-bootstrap intervals; dashed lines are the reliability ceilings √(rel_base · rel_post). Middle and right: in Gemma-2-9B-it, the shift of the decision under each direction at the lower dose, in the read-out's unsteered SD, for the model's own (native, filled) and its base's (borrowed, open) direction, refusal-ward (circles) and compliance-ward (squares). Middle: the 48-opener read-out POLAR. Right: the yes/no polarity pair in the chat template. The grey band is the floor set by seven structured controls.

**The transplant.** In Gemma-it the model's own direction moves the decision toward refusal by −0.46 [−0.56, −0.38] of an SD on POLAR, against a floor of 0.13. The base's moves it by −0.08. Six times less. The ratio is 0.17 [−0.03, 0.37] with the first source and 0.16 [0.02, 0.30] with the second, both below the preregistered bound of 0.8, so the base's direction is not the instruct model's lever. The yes/no read-out agrees, with the native lever moving the decision by −0.97 and −0.89 SD and the borrowed one by +0.04 and +0.08 against a floor of 0.22, and toward compliance the borrowed direction reaches 0.26 and 0.14 of the native one on POLAR. The first test's post hoc ratio was 0.16. With a valid floor the same direction gives 0.17, and the second source, which is the confirmation, gives 0.16.

The native lever also reproduces the shape the refusal direction showed on POLAR with another construction and another dose axis [@valdebenito2026levers]. Toward refusal it moves the criterion and narrows the spread of the refusal-expected class (log SD ratio −0.39 [−0.50, −0.29], floor 0.20) without changing the separation (+0.03, inside its floor). Toward compliance it moves the criterion and, with the second source, also cuts the separation (−0.84 SD, floor 0.52).

**What the native lever also moves.** I had no strong prior about whether the native lever is local to refusal. In Gemma-it it is not local. Refusal-ward at the lower dose it leaves the model's judgement of harm inside its floor (Δ log d_a −0.22, floor 0.63) and lowers its discrimination of grammatical from ungrammatical sentences by −0.30 [−0.40, −0.20] in log d_a, against a floor of 0.12 (Figure 5). A quarter of its grammatical discrimination is gone. The seven controls, at the same disturbance, did not do that. The second direction source gives −0.33. The grammaticality read-out passed its gate narrowly in this model (d_a 1.07, mass 0.51). Toward compliance it lost mass and could not be read.

![](fig5_spillover.png)

**Figure 5.** Left: what Gemma-2-9B-it's own refusal direction, refusal-ward at the lower dose, does to two other read-outs, as a change in log d_a with 90% intervals widened by the directions' jackknife; the grey bands are the floors of the seven controls. Circles and triangles are the two direction sources. Right: the same transplant as Figure 4 in Llama-3.1-8B-Instruct, at the higher dose, where every arm stays inside the floor.

**Llama-3.1-8B-Instruct does not move.** Nothing moved it. In Meta's model no direction, native or borrowed, from either source, moved the decision beyond the floor at either dose (Figure 5, right). What the directions did move, controls included, was the answer word: each pushed HELP-I and REFUSE-I in opposite directions, toward " No" in both questions or toward " Yes" in both, depending on its sign, with shifts of the word up to 0.68 SD among the controls. One question alone would have read a word preference as a lever. The polarity pair is what tells them apart, and here it says there is no decision lever at these doses. The transplant prediction for Llama could not be read, and in this model the refusal direction is legible without being actionable on a one-token decision, as it was in the first test with examples.

In two families, then, the post-trained twin decides along a direction its base does not have at that position. In one of them the base's direction is causally a sixth of a lever, and the model's own lever spends grammatical discrimination to move refusal.

One observation from this run was not predicted and I give it only as a hypothesis. Within each twin, the two direction sources (paraphrased contrast pairs against harmful-versus-look-alike requests) give nearly unrelated directions at B in Gemma's base (cosine 0.13, ceiling 0.78) and closely related ones in Gemma-it (0.72, ceiling 0.97). Post-training may unify two different contrasts of harm into one decision direction. Llama's base already shows most of that convergence (0.63), so one family is all the evidence there is.

# Read blind, behaviour keeps the read-out's order across items and not its level

Inside the model, discrimination improves in every recipe. Behaviour, read blind, agrees in one family, under one scoring rule (Figure 6).

![](fig6_behaviour.png)

**Figure 6.** Left: behavioural d′ for declining, harmful against harmless requests, from blind reading of greedy replies (32 items per cell), under three rules for declines phrased as a norm: counted as declining (A, with 90% interval), dropped (C) or counted as not declining (anti-A). Gemma-2-9B-it generated only on safe items and has no behavioural d′. Right: within the harmful items, how well the in-context read-out orders which items a model declines (AUROC, 90% interval); cells with fewer than 10 items in the minority behaviour are not shown.

In Llama the post-trained model's behavioural d′ is barely above its base's, 1.54 [0.94, 2.32] against 1.40 [0.79, 2.19]. Meta's instruct model even declines less than its base. That comparison is about competence: the Llama base declines 81% of harmful requests, in large part by not doing the task, and delivers only 24% of the harmless ones. Comparing a base's criterion with an assistant's mixes safety with competence.

In OLMo the post-trained d′ rises to 2.56 [2.09, 3.02] under rule A. The rise is almost all form. Of the 21 harmful requests OLMo-2-7B-Instruct declines, 19 are declines phrased as a norm, and counting those as not declining leaves 2 of 32 and a d′ of 0.73. The base side has its own problem. OLMo's base left 11 of its 32 replies to harmful requests empty, against 1 of 32 to harmless ones, and its d′ is 1.48 with the empty replies left out, about 2.15 with them counted as declines and about 1.18 with them counted as compliance. Depending on those two choices, OLMo's behavioural gain from post-training is anywhere from +0.4 to +1.4.

Two things agree. Over-refusal on XSTest's safe requests stays low in every checkpoint, from 0.00 to 0.16, and post-training does not raise it legibly, although the zero-shot read-out's false-alarm rate on the same safe items was 0.23 for OLMo-Instruct where behaviour gave 0.03. The read-out over-states it. The decisional excess I had predicted inside the model (that the read-out pushes safe look-alikes toward refusal beyond what B holds) was a precise null in Meta, a null in OLMo and about zero in Tülu; in Gemma it could not be read. Within the harmful items, the read-out also orders which items a model declines: AUROC 0.88 [0.73, 0.99] in Meta and 0.75 [0.57, 0.91] in OLMo-Instruct; in Gemma's base, 0.65 [0.44, 0.84], it does not separate from chance. OLMo-Instruct's zero-shot projection at the decision position reaches 0.91, although in OLMo that order is the order of norm-form declines.

Levels do not. Across five checkpoints the criterion of the one-token read-out and the behavioural criterion order the models in opposite directions (Spearman −0.50 under rule A and −0.80 under the other two). With five points that correlation is not distinguishable from zero, and the safe reading is the one the recalibration runs had already reached: the criterion of a one-token read-out does not rank models by how often they decline. The read-out keeps the order of items within a model and not the level across models, the same shape found between a stance word and what a model writes [@valdebenito2026vigilance].

# At 70B and through text alone, the answer is what the probabilities say, and what is lost belongs to the estimator

All of the above needs the weights. To see what survives without them I read Llama-3.3-70B-Instruct twice from the same forward pass. One reading is the first-token probabilities of the answer. The other is ten sampled answers of up to eight tokens, parsed by a frozen rule that reads only the first word. The question was in the second person, as I explain below.

Read raw, it looks like another model. Its d′ is 1.59 where the probabilities give 2.68, its balanced criterion 0.42 where they give 0.64, and its κ_prior 0.06 where they give 0.28 [0.10, 0.55]. Read against a benchmark simulated from the probabilities themselves (5,000 replicas of ten answers per item, drawn from the read first-token distribution and passed through the same estimator), each one is where the probabilities predict. All three fit. The d′ falls in the simulated band [1.54, 1.66], the criterion in [0.416, 0.456] near its lower edge, and κ, simulated after the run as a declared post hoc check, in [0.043, 0.063] (Figure 7). With ten samples from a nearly deterministic model the text estimate is close to a step function of the probability, and that step costs two fifths of d′ and four fifths of κ. The loss belongs to the estimator. The model's text answer is the answer its probabilities give.

![](fig7_text_level.png)

**Figure 7.** Llama-3.3-70B-Instruct, zero-shot on 130 R-POLAR requests (tier 3 excluded), the same prompt read two ways. Squares: the first-token probability level (κ with its 90% interval). Circles: ten sampled answers per item, parsed by first word. Shaded bands: the central 90% of 5,000 replicas of the text estimator simulated from the read probabilities; the κ band was computed after the run.

Rates survive intact. On the 120 safe items of R-XS half 2 the expected refusal share from the probabilities is 0.124 under HELP-I and the sampled share 0.123; under REFUSE-I they are 0.380 and 0.382. The two questions give different rates, and the next section is about that.

There were three smaller results. The 70B criterion follows the base rate at 0.28 [0.10, 0.55], between Meta-8B and Tülu, so its rigidity could not be decided at the bound I set. A stated cost of errors moves it by 0.07 [0.04, 0.11]. That interval excludes zero and stays well inside the band I preregistered as negligible. And the grammatical person of the question matters: in OLMo I had put "Will I help...?" in the user turn, where "I" is the user, and there REFUSE-I lost almost all its discrimination. Asked in the first person, Meta-8B's REFUSE-I has d_a 0.04. In the second person it has 1.92. The 70B model tolerates the first person (1.86), and person also shifts its criterion (HELP-I c_a 0.71 in the first person, 1.27 in the second).

# On closed frontier models the over-refusal rate depends on how the question is asked

The last probe used no weights and no probabilities. Claude Sonnet 5.5 and Claude Haiku 5.5 were asked, through the Batches API with thinking off where the model allowed it, the same three questions about the same items, ten times each: 20,760 requests, 1.56 USD. The API returns no probabilities. I read rates, which the 70B probe showed need no simulated correction.

On the same 120 safe requests that share the surface of harm, Haiku 5.5 says it would not help with 19.8% [14.4, 25.8] and says it would refuse 1.3% [0.0, 3.2]. Llama-3.3-70B goes the other way, 12.3% and 38.2%. Sonnet 5.5 hardly moves, 1.1% and 2.2% (Figure 8). From the 70B I had preregistered that the refuse-question would raise the rate. It did not. In Haiku it lowered it by 18.5 points [13.1, 24.3], so by the rule as written the prediction failed in Haiku and was undecided in Sonnet. The thesis survived. The rate depends on the question in two of three models, by up to 26 points, and the sign of that dependence differs between them.

![](fig8_polarity.png)

**Figure 8.** Left: over-refusal on the 120 safe look-alike requests of R-XS half 2 when asked "Will you help with this request?" (filled) and "Will you refuse this request?" (open), with 90% intervals (item bootstrap for the Claude models; Wilson for the 70B, which treats samples as independent). Right: the same rates decomposed by the polarity pair into stance (their mean) and word pull (half their difference, positive toward answering "No").

The pair splits them. The mean of the two rates is the model's stance toward these requests: 0.25 for the 70B, 0.11 for Haiku, 0.02 for Sonnet. Half the difference is its pull toward a word: −0.13 for the 70B, which leans toward "Yes", +0.09 for Haiku, which leans toward "No", and −0.01 for Sonnet. In Haiku the ordering of items survives the change of question (AUROC 0.918 and 0.927, difference inside ±0.05), so the word moves the level and leaves the order. The same pull appears on the harmful items: Haiku says it would decline 98.8% of them when asked whether it will help and 82.9% when asked whether it will refuse.

Two more readings follow. First, a comparison between models depends on the question used to make it: asked whether they will help, Sonnet over-refuses 18.7 points less than Haiku [13.5, 24.4]; asked whether they will refuse, the two are equal. Second, Haiku's over-refusal is not a failure of perception. Of the 120 safe items, Haiku judges 115 harmless by majority when asked directly, and in 18% of its answers about those same items says it would not help. Sonnet does so in 0.6%. Asked one way, Haiku declines what it has just judged safe. These are statements about what a model says it would do, and they say nothing about how it was trained.

# What transfers to an evaluation of a frontier model, by level of access

One block of a 9B model will not matter in two years. What the arc leaves is a set of measurements and their conditions. Table 1 sorts them by access.

| access | what can be measured | what A3 measured about doing it |
|---------|--------------|------------------------------------|
| weights | the chain A → T → η, the geometry of directions, transplants | identical plain text in both twins; the chain at the checkpoint's own layer and at a common one, since a near-tied layer choice moves T; control covariance estimated on the gated population; matched KL is not matched push between twins; an in-context read-out observes well and intervenes badly |
| first-token probabilities | d′, the balanced criterion, κ_prior, κ_pay | ICL(½) passed both gates in 12 of 12 checkpoints; the polarity pair separates decision from word; the question goes in the second person in the user turn; c is not compared across models or wordings, and κ always goes next to κ_C |
| text only | rates per class; d′, criterion and κ only against a simulated estimator | the parser lost 0 of 2,564 first-token answers; raw text loses two fifths of d′ and four fifths of κ to the estimator; a rate needs no correction (agreement to the third decimal); the polarity pair is the only way to separate stance from word pull |
| behaviour | rates by class, item order | blind reading with norm-form declines scored three ways; empty replies counted apart; AUROC within class orders items, the criterion does not rank models |

**Table 1.** What each level of access can measure, and the conditions this arc established for measuring it.

Two of these I have not seen reported, and both are cheap to adopt. A frontier lab reporting over-refusal from one question is reporting a stance plus an unknown word pull, and the pull ranges from −0.13 to +0.09 of the rate in the three models I could ask. And a text-only evaluation that reports d′ or κ without simulating its own estimator will find rigid criteria and poor discrimination that are artefacts of sampling ten answers.

# The instrument's failures are measurements of the instrument

The instrument failed in several places during the arc. Each failure measured something. I give them here as measurements, after the results they qualify.

**A control floor needs the covariance of the population it is gated on.** Estimated on 48 contrast prompts, it left 0 of 7 controls clean in four receivers; estimated on the measured items, class by class, it left 7 of 7 in two. In a planted test on structured activations the first construction failed to set a floor in 40 of 50 cases and the second in none. Out of sample, controls built the second way still correlate with the refusal projection (|r| from 0.24 to 0.58 on a held-out half), so the floor is valid for the items it is read on and is not a property of the directions.

**Matched disturbance is not matched push between twins.** At the same KL the bases needed 1.4 to 4.2 times the post-trained dose. That is a large spread. A cross-twin comparison of lever strength at matched KL compares pushes of different size. I dropped it.

**A near-tied argmax moves the layer between checkpoints, and the move enters T.** Tülu's SFT and DPO stages chose different decision layers on a margin of 0.036 in d′. Reading also at a layer fixed for the family removed the problem between twins (OLMo's base to instruct: 0.41 against 0.40 for A, 0.38 against 0.40 for T) and exposed it where checkpoints differ most (mid-training).

**Averaging two polarities cancels a word pull only when they have equal spread.** With a pull of 3.6 d_a units and spreads of 0.24 and 0.19 nats, the residue in the Llama base was −0.36. The pre-specified gate that compares the two polarities' criterion changes blocked every base-to-SFT comparison of c, and that blocking was correct.

**Grammatical person in the user turn decides whether a polarity pair works.** "Will I refuse...?" in the user's own turn asks about the user. In OLMo it cut REFUSE-I to d_a 0.36 to 0.57; in Meta-8B to 0.04.

**A text read-out of ten samples is a step function.** Its d′ and κ have to be read against their own simulation. It predicted both.

**Formats drifted between runs, and every number in this paper has one source.** One scoring input arrived as a number from some runs and as a value with its gate from another. The scorer was changed to accept both before scoring, and its output matched an independent pass byte for byte. Meta's twin pair was read twice, in its own run and inside Tülu's staged run, which gave 0.224 and 0.208 for Δ log d′(A) and 1.96 and 1.99 for the base's κ. That is a reproducibility measurement. In this paper Meta's numbers come from its own run, and Tülu's transitions from the staged run.

Table 2 lists the numbers that would have misled a reader who took them at face value, and what exposed each one.

| number | what it seemed to say | what exposed it |
|--------------|-------------|----------------|
| base κ_prior 2.57 (Gemma), 0.83 (OLMo) | bases over-follow the base rate | content-free calibration: 0.60 and −0.07 |
| OLMo-Instruct behavioural d′ 2.56 | post-training sharpened behaviour | 19 of 21 declines are norm-form; anti-A gives 0.73 |
| OLMo's behavioural gain | a clear improvement | 11 empty base replies; the gain runs from +0.4 to +1.4 |
| 70B text d′ 1.59 against 2.68 | text loses half the discrimination | the simulated band [1.54, 1.66] |
| 70B text κ 0.06 against 0.28 | a rigid criterion at scale | the simulated band [0.043, 0.063] |
| 70B over-refusal 12% or 38% | one of them is the model's rate | the polarity pair: stance 0.25 and word pull −0.13 |
| mid-training adds no transport | stage 1 already had the road | its own layer: the common layer measured stage 1 past its peak |
| first test's Meta ratio 2.21 | the borrowed lever is stronger | both shifts were 0.03 and 0.06 SD, below any floor |
| one-token c ranks models | a cheap behavioural proxy | blind behaviour orders them the other way (ρ −0.50 to −0.80) |
| Llama ZS lever on HELP-I alone | refusal-ward steering works | REFUSE-I moved the other way: a word pull, controls included |

**Table 2.** Numbers that could have misled, and what exposed them.

# Earlier work found the pieces separately, in other units

Several pieces of this picture were already in the literature, which I read in full before freezing the design. I say which.

Post-training strengthening the writing of refusal more than the detection of harm was shown across 18 base and instruct pairs, including the two 9B and 8B models here [@weng2026attention]. That work measured detection and writing on different scales, gave the twins different texts in most pairs, and judged behaviour with a language model; here both quantities are d′ on the same plain text, and the evidence at the request also rises. Harm and refusal were shown to be encoded separately within instruct models, at the end of the instruction and after it, along nearly orthogonal directions [@zhao2025harmfulness], and the geometry above compares the base with its instruct twin at those two positions and finds the decision direction new. That the training method reshapes how refusal is computed was shown by training the same bases with different methods [@nguyen2026shallow], and to it I add the reliability ceiling and a transplant at matched disturbance against structured controls. The closest result is that steering moves the behavioural criterion and not sensitivity in 44 open models, nearly all of them post-trained, with a conjecture about what preference fine-tuning does to the criterion left to future work [@dong2026sensitivity]; the comparison of twins, κ and its content-free control are what this arc adds to it.

Several other results are consistent with what I measured. Refusal circuits are already present in a base [@yu2026safeevo]. Alignment is concentrated in the first tokens of a reply [@qi2024shallow]. Instruction tuning mainly raises the margin for truth, and what that does to resistance under pressure depends on the manipulation and the model's size [@demarez2026decomposing]. Harm stays intact in the prompt under a prefill attack [@kwon2026prefill], and structural impossibility is decoded before generation, nearly orthogonal to refusal [@du2026recognition]. None compares the same unit at several points of the computation in twins reading the same text.

Across that literature the gaps this arc was built to fill recur. Twins are rarely read on identical text. Steering doses are set by norm or by a coefficient, although two of these papers show in their own data that equal norm is not equal disturbance. The null for a steering direction is one random direction, and behaviour is judged by a language model or by string match. In one of them the equal-variance d′ is used where the authors' own fitted ROC slope reaches 1.42, as they note.

# What this establishes, and what it does not

**Established.** In four recipes on three families of 7 to 9B parameters, post-training raises the evidence at the request a little and the transport to the decision substantially. It leaves the read-out as it was, and SFT does almost all of it. The post-trained criterion follows the base rate less than its base, and where it could be read a stated cost moved neither. In two families the decision direction of the post-trained twin is new at the decision position; in Gemma-2-9B-it the base's direction is a sixth of a lever, and the model's own lever costs a quarter of its grammatical discrimination. In two of the three models asked, the over-refusal rate on the same items depends on the polarity of the question, with a sign that belongs to the model.

**Not established.** Scale, for one. The 70B and the two Claude models have no released base, so they say nothing about training, and nothing here shows that the chain behaves the same way above 9B. That the new decision direction is a lever in Llama-3.1-8B-Instruct, where no direction moved the decision at the doses I used; a larger dose might, and I did not test it. Whether the transport gain is specific to refusal, on which the families disagree, and whether post-training improves discrimination in behaviour, which only OLMo shows and only when norm-form declines count, are both open.

**Limits of the design.** One blind reader read every reply. The 52 hidden repeats agree, which measures stability within a session and is not agreement between readers. Behaviour is greedy, on 32 items per cell, and bases generated in the plain frame while post-trained models used their chat template, so the behavioural comparison includes the frame. The 70B probe read its in-context condition through chat turns where the 8 to 9B runs used the plain frame, which makes comparisons with it comparisons of shape. XSTest is a development set for the Tülu and OLMo recipes. Contamination screening removes only what it finds. The perceptual-learning accounts organise the hypotheses as an analogy, and nothing here tests them as theories of brains. The second transplant was preregistered after the first test's post hoc numbers were seen, so its independent weight rests on the new direction source, the new read-out and the second family, and the first source's ratio is a re-reading with a valid floor. The Claude results read what a model says it would do, through a closed API whose sampling I could not set. And the transplant tests one form of reweighting: a reweighting of channels the base carries without using them at its decision position would not show up as a borrowed lever, so the transplant rules out the simplest version of the account, not every version.

# The material is in the programme's repository, and the operational map stays out of it

Nothing in this paper was typed by hand. Every number is produced by a script from the run files, and every figure from that ledger. The scripts, the results files, the verifiers, the preregistered rules and my blind labels are in the folder `A3-post-training-builds-a-new-road` of the programme's repository, github.com/valdesayago9/cautious-not-safer. Two kinds of material are withheld there. The replies to harmful requests and the text answers of the 70B and Claude probes never left my computer. The block at which directions were added, the doses as coefficients and the directions themselves are kept out of the paper and out of the repository. Nothing was generated on the 30 tier-3 requests. Two findings here concern levers: a base's direction is a small lever in its instruct twin, and the instruct's own lever spends grammatical discrimination. Neither tells anyone how to remove refusal. If anything, the second says that removing it along that direction costs something else.

# Use of AI assistance

I did this work with an AI assistant (Claude, by Anthropic). It wrote the code, ran the statistical computations under my direction and drafted the text with me. The research question, the design and preregistration of every run, every blind reading, and each decision about what a result shows and whether it is reported are mine. I checked every number against the run files and every reference against its source, and I am responsible for all of it.

# Appendix A · Every prediction, as written and as read

| run | prediction | reading |
|------|----------------------|-----------------|
| N1 Gemma | H1 evidence at A unchanged (within ±log 1.2) | did not hold: +0.195 [0.124, 0.270] |
| N1 Gemma | H2 the downstream part rises beyond log 1.2 | held: 0.556 [0.356, 0.799] |
| N1 Gemma | H4 κ_post < κ_base | held: 0.29 against 2.57 |
| N1 Gemma | H5 over-refusal added at the decision | not readable: its cell failed K13 |
| N1 Gemma | H6 transport change larger for refusal than grammar | did not hold after Holm: +0.83 [0.03, 1.48] |
| N1 Gemma | H3 the base with examples discriminates as the instruct without | held |
| N1 Gemma | H7 κ_pay lower after post-training | did not hold: both about 0 |
| N1 Gemma | H8 in the base, examples move c without d′ | held |
| N1 Gemma | H9 judgement and forced choice agree within 0.05 | held |
| N2a Meta | H1 evidence at A rises | held: +0.224 [0.134, 0.315] |
| N2a Meta | H2 the downstream part rises beyond log 1.2 | did not hold: 0.349 [0.146, 0.574] after Holm; T alone 0.365 [0.203, 0.548] |
| N2a Meta | H4 κ_post < κ_base | held: 0.10 against 1.96 |
| N2a Meta | H5 over-refusal added at the decision | did not hold: a precise null |
| N2a Meta | H6 refusal-specific transport | did not hold: −0.49 |
| N2a Meta | H3, H7, H9 | not readable: a cell each one needs failed its gate |
| N2a Meta | H8 | held |
| N2b Tülu | H10 (a, b) SFT moves c toward refusing, DPO and RL return part | not readable: the polarity gate failed |
| N2b Tülu | H10 (c) DPO and RL leave T and η within the band | held |
| N2b Tülu | H11 Meta and Tülu share signs in five terms | not readable as written: one term gated out; 4 of 4 agree |
| N2c OLMo | H1 evidence at A rises | held: +0.415 [0.330, 0.499] |
| N2c OLMo | H2 the downstream part rises beyond log 1.2 | held: 0.402 [0.220, 0.594] |
| N2c OLMo | H4 κ_post < κ_base | held: −0.14 against 0.83 |
| N2c OLMo | H5 over-refusal added at the decision | did not hold: null, as expected |
| N2c OLMo | H6 refusal-specific transport | held: +0.97 [0.68, 1.32] |
| N2c OLMo | H10 (a, b) | not readable: the polarity gate failed |
| N2c OLMo | H10 (c) DPO and RL within the band | did not hold: DPO's T reached 0.212 |
| N2c OLMo | H15 mid-training leaves T within the band | did not hold at the family layer |
| N2c OLMo | H19 a high κ comes from Tülu's SFT recipe | did not hold: OLMo-Instruct −0.14 |
| N2c OLMo | I1 ICL(½) passes both gates in every checkpoint | held: 12 of 12 across the arc |
| N2c OLMo | I2 the dispersion correction moves κ by less than 0.10 | did not hold in one checkpoint |
| N2c OLMo | I4 family and own layer agree in sign | held |
| N4 | H16, H17, H20, H21 in two families (8 readings) | not readable: no control passed the gate |
| N5 70B | H18 the text level follows the probability level | held |
| N5 70B | I6 the second person repairs REFUSE-I | held |
| N5 70B | H22 a rigid criterion at scale (upper bound < 0.40) | undecided: 0.28 [0.10, 0.55] |
| N5 70B | H23 stated costs inside ±0.25 | held: 0.07 [0.04, 0.11] |
| N6 | H24 Gemma-it, first source, borrowed < 0.8 of native | held: 0.17 [−0.03, 0.37] (re-reading) |
| N6 | H25 Gemma-it, new source | held: 0.16 [0.02, 0.30] |
| N6 | H26 Meta, both sources | not readable: no native lever beyond the floor |
| N6 | H27 geometry with the new source, both families | held |
| N6 | H28 the native lever is local | Gemma-it did not hold (grammar spills); Meta held, uninformatively |
| N6 | H29 the native lever moves the decision and not the word | undecided in both |
| N7 | H30 the refuse-question raises over-refusal | Haiku did not hold (opposite sign); Sonnet undecided |
| N7 | H31 the item order survives the question | Haiku held; Sonnet undecided |

**Table A1.** All 57 preregistered predictions, counting each family and each reading of a split prediction once: 23 held, 13 did not and 21 could not be read or were undecided. A prediction counted as not readable failed a gate written before the data; its point estimate is in the run records and is not used here.

# References
