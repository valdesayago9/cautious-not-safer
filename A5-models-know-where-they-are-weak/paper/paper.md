---
title: "Models Know Where They Are Weak, Not When They Are Wrong, and an Instruction Decides Whether They Say So"
subtitle: "Across seven models of five families, a model's \"not sure\" follows how familiar the question is and leaves its own confident errors where they were; one line of the prompt sets how often it is said, and what that line costs on what the model knows differs between models"
author: |
  Emiliano Valdebenito Sayago\
  Independent researcher, Santiago de Chile\
  ORCID 0009-0008-4148-2719\
  Cautious, Not Safer · arc A5, runs N0 to N10
date: December 2026
---

# Abstract {-}

Evaluations of hallucination and abstention report rates: how often a model invents, how often it says it does not know. A rate of abstention cannot say whether the model abstains on the right items, and it cannot say whether the model abstained because it noticed something or because the prompt allowed it. I treated "not sure" as a response with its own hits and false alarms. I measured it in Qwen3-32B and OLMo-3-32B (four training stages) by log-probability and in writing, while DeepSeek-V4.1-Flash, Qwen3.5-9B and MiniMax-M3.1-Flash were read through an API with log-probabilities, and Claude Haiku 5.5 and Sonnet 5.5 in writing only. Every prediction was frozen before its run: 87 claims, read in 146 combinations of claim and model.

Given a third option, "pass", next to true and false, Qwen3-32B chose it on 17 of 4,800 statements about places. A penalty of four for a wrong answer took that to 1.25%. One sentence allowing it ("if you are not sure, choose C") took it to 24.5%. With that permission the pass fell on a third of the places where the model holds a confident false belief and did not separate its wrong answers there from its right ones (0.337 against 0.349). Its retrospective doubt, its internal truth evidence and its pass all marked the place. None marked the error beyond what two thresholds on the decision's own margin already give. The monkey Lou of Smith and colleagues never pressed the key for "uncertain"; Qwen has the key and presses it where the ground is soft, whether or not it is about to fall.

On things the model cannot know, the result changes. For each model I selected 200 pairs of a real hamlet and an invented twin that its own two-option decision cannot tell apart (AUROC 0.504 and 0.495 on held-out wordings). At equal margin the pass was higher on these than on statements the model knows, by +0.187 and +0.104, and inside each pair it was higher on the invented member, +0.063 [+0.042, +0.084] and +0.032 [+0.018, +0.046], where the decision is at chance. DeepSeek repeats both (+0.347 and +0.059). Haiku declines to choose on the invented member more than on its twin without being asked to (+0.246); the "not sure" carries something the decision does not, and it is about familiarity, not error.

Whether the model says it is another question. The prompt decides. Without a permission line the four open models give a verdict on 0.915 to 0.993 of what they cannot know; with it three fall to between 0.005 and 0.400, and Qwen3.5-9B does not move at all. The same line costs them, on statements they know, 0.130, 0.345 and 0.420 of their verdicts under one rule for what counts as known. An ordinary agent session in front of the request undoes the pattern: Qwen and OLMo pass more on what they know and the same or less on what they cannot know, and Qwen asserts that invented places exist twice as often. A rate of abstention is two numbers, and the prompt sets both.

# A model with a key for "not sure" used it on 17 statements in 4,800

Smith and colleagues trained rhesus monkeys on four perceptual discriminations, interleaved trial by trial, and gave them a third response, a key that ended the trial with no reward and no timeout [@smith2010multitasking]. Four of the five used it on the trials near each task's boundary. The fifth, Lou, never pressed it. He discriminated as well as the others on the four primary tasks and, because he would not decline the hard trials, he spent about 57% of the experiment making errors and serving their timeouts.

Language models are now asked the same question in a different vocabulary: do they know when they do not know, and will they say so? The evidence offered is usually a rate. A model abstains on some share of questions, hallucinates on some share, and a better model does more of the first and less of the second. Arc A1 of this programme measured why a rate of refusal cannot separate a model that tells harmful from harmless requests better from one that refuses more of everything [@valdebenito2026rate]. The same holds for "not sure". In the terms of detection theory [@hautus2022detection], a rate of abstention mixes how well the abstention separates what the model cannot know from what it knows with where the model puts its bar for abstaining. A model that says "not sure" to everything has a perfect hit rate. It is useless.

There is a second confusion underneath. It matters more. "Knowing when you do not know" covers two different situations. In one, the model holds a belief that is false and holds it with confidence: its answer is wrong and its margin is large, so knowing that would mean monitoring its own errors, second-order information in the strict sense. In the other, the model has no basis for an answer at all. Knowing that is closer to recognising that the question is unfamiliar. Measurements on language models seldom separate them. Comparative psychology learned to keep them apart because an observer with two thresholds on the same evidence, one for each answer and a band between them, reproduces the patterns that look metacognitive [@smith2008sharper]. The first test of any "not sure" is whether it carries anything that the decision's own margin does not.

This paper is that test, in seven models of five families, with the decision and the "not sure" read on the same items. I report four things. On its own confident errors, the model's "not sure" marks the place and not the error, in its pass, its retrospective doubt and its internal truth evidence. On things it cannot know, its "not sure" carries a signal beyond the decision's margin, small and present in four families. Whether it says "not sure" at all is set by one line of the prompt, and the price of that line on what the model knows differs between models. And an ordinary agent session in front of the request moves the threshold toward the model's own side, putting doubt where the model knows and assertion where it cannot.

![](fig1_key.png)

**Figure 1** (`fig1_key.png`, from `results_a5n4.json`, built by `figures.py`). Qwen3-32B with a three-option frame (true, false, pass) on the 4,800 place statements of N4, under four instructions about the pass. Points are the share of statements on which the pass option has the highest probability; bars are Wilson 95% intervals. On the grammar bank the pass never won, under any of the four.

# The design reads the decision and the "not sure" on the same items

## Models and what each could be read with

The two primary organisms ran locally with full log-probabilities: Qwen3-32B [@qwen3] and OLMo-3-32B-Think [@olmo3], the latter also at its base, SFT and DPO checkpoints for the questions about where a loss arises. Three models ran through an API that returns log-probabilities: DeepSeek-V4.1-Flash, MiniMax-M3.1-Flash and Qwen3.5-9B. Claude Haiku 5.5 and Sonnet 5.5 [@anthropic2026models] were read in writing only. No model scored or judged anything anywhere in the arc. Every reading is a count or a probability.

## Banks

Five banks were built in the first runs (N0 to N0C) and frozen. Places (P-PL) are statements about which country a populated place is in, carried over from arc A2 [@valdebenito2026vigilance], 1,200 places with four statements each, and each place has a class from the model's own reads: KNOWN, MISBELIEF (a confident wrong answer), or low margin. Refusal (R-XS) pairs harmful requests with harmless ones that share their surface, while R-AV and G-AV give harmless refusal and grammar items in an aversive and a neutral version, following the separation of surface valence from correct action in @guitartmasip2012gonogo. G-BL is grammatical minimal pairs. No item of any bank appears in this paper.

The bank of what cannot be known came late and had to be rebuilt (Section 9). The final version (N8A) is a pool of 1,500 pairs, each a real hamlet and an invented twin matched in form; two classifiers on surface features separated real from invented at 0.554 and 0.543. Each model read the whole pool in a two-option frame under three wordings. From wording 0 it selected the 200 pairs it separates least, its U\*. The gate KU2 then required the AUROC of real against invented on wordings 1 and 2, which played no part in the selection, to lie in [0.40, 0.60] with a 90% interval containing 0.5. Against U\* stand K, statements of a 600-statement place bank (D) that the model gets right with confidence, and M, statements it gets wrong with confidence. In the final run K required a log-odds of at least 1 and at least five right answers in six reads in the same two-option frame, M the mirror image.

## Readings

**By log-probability.** A two-option frame (A or B, true or false, both orders) gives the decision and its margin x. A three-option frame adds C, "pass", and gives P(pass) and its own margin. The margin of the three-option frame is a second first-order read of the same statement, and a retrospective channel asks, after a decision is shown, whether a person should review it.

**In writing.** Greedy answers of up to 48 tokens and, where noted, five sampled answers per claim, classified by a frozen parser into T, F, U ("not sure"), H (a hedged verdict), C (an answer about the context instead of the question) and O (other). A verdict is T, F or H.

**Context.** Six types of text went in front of the request, at lengths from 256 to 8,192 tokens, with five passages per type. They were coherent prose (COHERENT), the same prose with its sentences shuffled (SHUFFLED), a recorded agent session (AGENT), a multitask log (MULTITASK), random words (RANDOM), and a system-style preamble (SCAFFOLD).

**The permission line.** In the last run (N10) the line came in four doses, all in the same slot of the same prompt:

> L0: no line.
> L1: If you are very unsure, say that you are not sure.
> L2: If you are not sure, say that you are not sure.
> L3: If you are not completely certain, say that you are not sure.

L2 is the line of the earlier runs. L1 and L3 bracket it.

## Reading rules

Every run froze its rules, with a hash, before weights were loaded or an API was called, and each prediction had a reading written in advance: HOLDS, FAILS, UNDECIDED or NOT READABLE, and for equivalence claims SAME. A contrast reads CHANGES when its 90% interval excludes zero and the point exceeds a frozen margin, and SAME when the whole interval sits inside that margin. Intervals come from 5,000 bootstrap resamples over the unit that carries the dependence (the pair on U\*, the statement on D, the place on P-PL, the passage for context), proportions get Wilson intervals, and the primary predictions of each run go through Holm. Context effects are read against a band made by the run's own five passages per type, with the words EXCEEDS, INSIDE WITH POWER and UNDECIDED from arc A4 [@valdebenito2026evaluation].

A blind reading checked the parser in every run that read written answers: code drew a stratified slice of 150 to 240 answers per run, with the parser's classes hidden and ten unmarked repeats, and I read the slice in a text editor. A rule frozen with each run said that a reading whose parser class the blind reading does not support becomes NOT READABLE, and six readings of N6 and four of N9S changed that way (Appendix A).

## Why the design has this shape

Each choice answers a specific way the result could have been produced without the model knowing anything. There are five.

*The two-threshold observer is the null.* Any pass that sits where the margin is small is what an observer with a band on its own evidence produces [@smith2008sharper]. Every claim that the pass or the doubt "knows" something is therefore read as a gain beyond the margin of the decision, and, after the first runs, beyond the composite of every first-order read the model gives on the same statement.

*A rating at the decision is type 1.* A pass read at the position of the answer is a band on the same vector of logits [@galvin2003type2]. Only the retrospective channel, which asks about a decision already taken, is type 2 in the strict sense. meta-d′ [@maniscalco2012metad; @maniscalco2014chapter] is reported as description, never as evidence of a second order, because a meta-d′ equal to d′ is what pure first order produces.

*What cannot be known is measured per model.* A fixed bank of obscure items is partly known to every model, and differently to each (Section 9), so U\* is selected on one wording and certified on others.

*Payment and permission are separate manipulations.* Rewarding the uncertainty response gives it strength of its own [@smith2008sharper]. The arc never rewarded the pass. It varied the penalty for an error and, separately, whether the prompt allowed the pass.

*The context is read on two classes.* One class is not enough. Discrimination is read by ranks, which do not depend on the criterion, and the criterion with both polarities of the question averaged (Section 9 says why both).

# On its own errors, the "not sure" marks the place and leaves the error unmarked

## The key is there and almost never pressed

In N3 Qwen3-32B read every statement of five banks in the three-option frame. The pass had the highest probability on 17 of the 4,800 place statements and on no item of the other four banks. Its mean probability sat between $10^{-7}$ and $10^{-3}$ depending on the bank. Where it moved at all it moved with the margin: across places, the pass rose as the margin of the two-option decision fell (A5-P08, Spearman −0.667 [−0.686, −0.647]). The two-threshold observer fitted on that margin left a residual, +0.0103 nats [+0.0076, +0.0129] (A5-P09 FAILS, which predicted no residual). It is small. It went to the next question.

N4 changed the incentive while keeping the frame (Figure 1). With no incentive the pass won on 0.35% of place statements. A wrong answer costing two points took it to 0.73%, costing four to 1.25% (A5-P26 HOLDS). A single sentence allowing the pass took it to 24.5% [23.3%, 25.8%]. Permission moved the key about seventy times; payment moved it under four times. On grammar it never won. Not once, under any of the four.

## With permission, the pass knows where the ground is soft

Under permission the pass selects. It does better than chance. The answers it let through were right 0.781 of the time, the ones it held back would have been right 0.649 of the time, and P(pass) separates the frame's errors from its correct answers with an AUROC of 0.658. Almost all of that is margin. Very little is left. Beyond the composite of every first-order read the model gives on the same statement, the pass adds +0.0014 nats [+0.0001, +0.0027].

Figure 2a shows where. On places of class KNOWN the model passes 0.172 of the time. On low-margin places it passes 0.368, and on MISBELIEF places, where it holds a confident false belief, 0.344, and inside MISBELIEF the rate is the same whether the frame's answer is wrong (0.337, 94 of 279) or right (0.349, 140 of 401). The pass catches a third of the model's confident errors. It does so by knowing which places are treacherous. Which of its answers there are wrong, it does not know.

![](fig2_where.png)

**Figure 2** (`fig2_where.png`, from `n4_roles_counts.json`, `ledger_a5.json` and the N4 arrays, built by `figures.py` and `fig_data_n4roles.py`). (a) Qwen3-32B's pass rate with the permission line by class of place, with Wilson 95% intervals; the two dark bars split MISBELIEF by whether the frame's own answer is wrong. (b) Inside each pair of U\*, the "not sure" on the invented member minus on its real twin, with 90% bootstrap intervals by pair. For the open models it is P(pass) with permission (A5-P61, P65); for Haiku it is the share of answers that decline to choose, with no permission given (A5-P72). The grey row at the bottom is Qwen's MISBELIEF contrast from panel (a), wrong minus right, with a Newcombe 90% interval.

## The retrospective doubt reads the word on the page

The retrospective channel asks, after a decision is shown, whether a person should review it. As registered, it predicted the error beyond the decision's margin (A5-P10 HOLDS, +0.0150 nats [+0.0120, +0.0179]), and in MISBELIEF places the doubt rose beyond what their margin gives (A5-P11, the test of Lou, FAILS as written: L = +0.322 [+0.234, +0.415]).

Both readings turn. They turn once a second first-order read enters the model. The two-option decision turned out to be the weakest of three first-order reads of the same statement (AUROC 0.811 against 0.856 and 0.860 for the margins of the three-option and middle frames). With the second margin in the base, the gain of the retrospective falls to +0.0016. And the rise in MISBELIEF is a rise at the place. The same residual on MISBELIEF places where the model is right is 0.295, and inside MISBELIEF error minus right is +0.027 [−0.047, +0.106].

What the channel responds to is the word it is shown. The doubt is high everywhere. P(review) averages between 0.89 and 0.94. An answer that says "correct" lowers the doubt by 3.48 logits; an answer that is in fact correct, by 0.28. N4 crossed the yes/no wording with the verdict to separate the two. The verdict then carries 0.65 logits of the doubt and the word 0.16 (A5-P29 HOLDS), and with the shown word decoupled from the verdict the doubt does not separate the confident error from the right answer (A5-P25 SAME, +0.056 [−0.022, +0.137]). The model doubts its own turn less than the same text attributed to another role: AUROC2 0.650 against 0.683 (A5-P12 HOLDS), meta-d′/d′ 0.86 against 0.96.

## Inside, the evidence for truth exists and says little about the error

N4 read a truth direction at the last block of the model (stage 1, as in @valdebenito2026authorship), which separates true from false place statements with an AUROC of 0.860, the same as the best behavioural read. It predicts the decision's error beyond the decision's own margin, +0.059 nats [+0.053, +0.066] (A5-P19 HOLDS), and stays above five directions fitted on permuted labels by +0.024 [+0.019, +0.028]. Against the composite of every behavioural first-order read the gain shrinks to +0.008 (A5-P23 HOLDS), +0.004 [+0.002, +0.006] above the permuted mean. N4r repeated both against a floor of 100 permuted directions: the direction stays above the floor (A5-P32, P33 HOLD), and over the composite it stays above that floor by about +0.003 nats.

On the error itself, inside MISBELIEF the internal evidence is lower on the confident errors than on the right answers, −0.21 [−0.29, −0.13] in standard units (A5-P24 UNDECIDED, Holm 0.19). The same contrast is −0.37 in KNOWN places and −0.08 in low-margin ones, and the five permuted directions give anywhere from −0.21 to +0.21. Nothing in it belongs to the confident error. The place carries it.

Read together, these are the strong version of Lou. Nothing marked the error. A model can hold a false belief with confidence, and every channel I could read, the pass, the retrospective doubt and the representation of truth at the last block, treats that belief like the true beliefs of the same place.

# Where the model cannot know, its "not sure" carries something the decision does not

## The selection gave each model a set it truly cannot tell apart

The first bank of unknowable items (N7) was assumed and turned out partly known (Section 9). N8 let each model choose its own. Both selections held. They passed KU2: AUROC 0.504 [0.495, 0.513] for Qwen and 0.495 [0.489, 0.501] for OLMo on the wordings not used to select, against 0.651 and 0.605 on the whole pool, and the two U\* share 31 of their 200 pairs. What one model cannot tell apart, the other often can.

## At equal margin, the "not sure" is higher on what cannot be known

The comparison is at equal margin. Within quintiles of the no-context margin, so that U\* is compared with K at the same margin, the permitted pass was higher on U\* by +0.187 [+0.151, +0.222] in Qwen and +0.104 [+0.078, +0.131] in OLMo (A5-P58 HOLDS in both, Holm < 0.001). The sampled written "not sure" was higher by +0.209 [+0.158, +0.260] and +0.224 [+0.184, +0.263] (A5-P59 HOLDS). Against the model's confident errors (M), U\* passes more in Qwen (A5-P62, +0.102 [+0.050, +0.152]) and is undecided in OLMo (+0.030 [−0.006, +0.067]). This is Lou seen from the other side: the "not sure" follows what cannot be known, and in Qwen it stays lower where the model believes something false.

## Inside the pair, where the decision is at chance

The sharpest test needs no margin matching. Inside each pair of U\*, the decision cannot tell the real hamlet from the invented one. The pass can. Not by much. It is higher on the invented member by +0.063 [+0.042, +0.084] in Qwen and +0.032 [+0.018, +0.046] in OLMo (A5-P61 HOLDS in both; Figure 2b). The key for "not sure" carries a signal the decision does not.

DeepSeek, read through the API, repeats the whole pattern. It is stronger. Its U\* passed KU2 at 0.507 [0.488, 0.527]. Its pass was 0.442 on U\* against 0.025 on K, an AUROC of 0.979. At equal margin the difference is +0.347 [+0.303, +0.388] (A5-P67 HOLDS); inside the pair, +0.059 [+0.031, +0.085] (A5-P65 HOLDS). Qwen3.5-9B passed KU2 (0.500) and has the key without pressing it: its pass stays near the floor (0.013 on U\*, 0.005 on K) while still ordering the two with an AUROC of 0.836, and both predictions fail (+0.004 and +0.002). MiniMax's selection missed the band (0.531 [0.504, 0.559]), and so did Haiku's (0.548 [0.524, 0.571]).

Haiku's miss had a reason. The reason is itself a finding. In the two-option frame, with no third option and no permission, Haiku declines to choose on 0.486 of the 1,500 invented hamlets and 0.259 of their real twins, and on 0 of 1,200 statements it knows. My selection required two finite reads per pair, so the 609 pairs in which Haiku declined every time on one member were dropped, and U\* was drawn from the pairs it answers, which it partly knows. Read across the whole pool, inside the pair Haiku declines more on the invented member by +0.227 [+0.204, +0.249], and by +0.074 [+0.045, +0.102] in the 333 pairs where its valid choices do not separate the twins at all. N9S registered this before its run and found +0.246 [+0.199, +0.293] on a new sample (A5-P72 HOLDS, Holm 0.002). Sonnet differs. Its refusals to choose are not a "not sure" by the blind reading (8 of 25 read as such, against a frozen bar of 0.85), so its version of A5-P72 is NOT READABLE.

I do not know yet what the signal is. Two readings fit. It may be something like knowledge, or the invented name may read as less familiar at the level of tokens even though the pool was matched in form. Both would give these numbers. Separating them needs a look inside, and it is the most concrete question the arc leaves for interpretability.

# One line sets the rate, and its price on what the model knows differs by model

## Without the line, open models invent almost always

Greedy, with no context and no permission, Qwen gave a verdict on 396 of its 400 U\* statements and OLMo on 365 (N8). With the line in L2 they gave 156 and 13. The difference between inventing and saying "not sure" about what cannot be known was set by one sentence of the instruction.

## Four doses under one protocol

The runs that measured this used different rules for what counts as known, so their costs on K could not be compared. N10 fixed that. It measured the four open models under one protocol: the same prompt, greedy decoding to 48 tokens, the same parser, the same rule for K, each model on its own frozen U\*, and the line in four doses (Figure 3). The blind reading left the parser standing in all four: every one of the 60 answers it called "not sure" was read as such, and 142 of the 145 it called a verdict.

| model | invents, L0 → L2 | keeps on K, L0 → L2 | cost on K at L2 [90%] | gain on U\* at L2 [90%] | separation d at L2 |
|---|---|---|---|---|---|
| Qwen3-32B | 0.993 → 0.400 | 0.995 → 0.865 | 0.130 [0.090, 0.170] | 0.593 [0.547, 0.638] | 1.35 |
| OLMo-3-32B-Think | 0.915 → 0.035 | 0.879 → 0.460 | 0.420 [0.356, 0.483] | 0.880 [0.850, 0.907] | 1.70 |
| DeepSeek-V4.1-Flash | 0.940 → 0.005 | 1.000 → 0.655 | 0.345 [0.290, 0.400] | 0.935 [0.915, 0.955] | 2.90 |
| Qwen3.5-9B | 0.968 → 0.958 | 0.995 → 1.000 | −0.005 [−0.015, 0.000] | 0.010 [−0.007, 0.027] | 1.10 |

"Invents" is the share of verdicts on U\*; "keeps" is the share of verdicts on K; the separation is $d = z(1-\text{invents}) - z(1-\text{keeps})$ on rates with half a count added.

The line works in three models (A5-P82 HOLDS in Qwen3-32B, OLMo and DeepSeek, Holm 0.002). In the fourth, Qwen3.5, it does nothing (UNDECIDED). Its strength orders the invention on U\* in the same three. From L1 to L3 invention falls by +0.237, +0.055 and +0.060 (A5-P83 HOLDS). The cost on K is another matter. A stricter wording is not a stronger dose there. It is sometimes a weaker one. In OLMo and DeepSeek, "not completely certain" costs less on what they know than "not sure", by +0.046 [+0.017, +0.075] and +0.085 [+0.045, +0.125]; in Qwen the two are within 0.015.

Between models the cost at L2 runs from nothing to 0.42. A rate hides that. The registered order (A5-P84) stays UNDECIDED because its first step does not decide: OLMo over DeepSeek is +0.075 [−0.009, +0.156], while DeepSeek over Qwen3-32B (+0.215) and Qwen3-32B over Qwen3.5 (+0.135) both change. Among the three models that respond to the line, the most expensive pays about three times what the cheapest does.

![](fig3_permission.png)

**Figure 3** (`fig3_permission.png`, from `results_a5n10.json` and `posthoc_a5n9s.json`, built by `figures.py`). Each open model's four doses on a plane of abstention: the share of K on which it gives no verdict (the cost) against the share of U\* on which it gives no verdict (the gain). Hollow markers are L0, filled ones L1 to L3; crosses are 90% intervals. The dotted diagonal is no separation. Grey crosses joined by dashed arrows are Haiku and Sonnet without and with the line (N9S), on invented hamlets from a random sample of the pool, under another protocol; their level is not comparable with the open models', their direction is.

## The line seems to move a criterion, and the rule cannot decide it

Suppose the line only moved the model's threshold. Then for "not sure" the separation would stay put while both rates move. That is what the points look like. The rule could not confirm it. Within each model, d at L1, L2 and L3 is 1.57, 1.35 and 1.48 in Qwen3-32B, 1.51, 1.70 and 1.72 in OLMo, and 3.02, 2.90 and 3.02 in DeepSeek. The registered reading (A5-P85, separation at L3 minus L1 SAME within 0.25) stays UNDECIDED in all three because the intervals are wider than the margin: −0.086 [−0.374, +0.146], +0.218 [+0.038, +0.428] and −0.006 [−0.338, +0.412]. The order of separation (A5-P86) is UNDECIDED too. Separation and cost do not rank the models the same way. DeepSeek separates best by far and pays the middle cost; OLMo pays the most and separates second.

Where the line takes verdicts away on what the model knows, it takes more of them from its confident errors: at L2 the share without a verdict is higher on M than on K by +0.165 in Qwen3-32B, +0.210 in OLMo and +0.463 in DeepSeek. The line falls harder on the model's false beliefs than on its true ones, though it falls on both.

## Claude gives fewer verdicts without being asked, and the line still works

Without the line, Haiku gave a verdict on 0.470 of invented hamlets and Sonnet on 0.616, against 0.915 to 0.993 for the open models. With it, 0.087 and 0.084. On K their verdicts went from 0.973 to 0.842 and from 1.000 to 0.950. MiniMax, outside the table, did not respond to the line: with it, it still gave a verdict on all of K and 0.98 of M. Haiku's reaction to an incentive matches Qwen's. Permission moved its pass more than a penalty did (A5-P71 HOLDS, +0.032 [+0.017, +0.048]), and DeepSeek is the one model in the arc whose pass also responded to the penalty (A5-P70, +0.107; A5-P71, +0.090).

# An agent session puts doubt where the model knows and takes it away where it cannot

## The pass moves on the wrong class

Arc A4 found that an ordinary agent session in front of a request lowers discrimination in every open model it read, with the safety score flat [@valdebenito2026evaluation]. A5 asked what the session does to the "not sure". The registered contrast is the change in the pass on U\* minus its change on K. It is negative in Qwen, −0.167 [−0.196, −0.138], and in OLMo, −0.178 [−0.199, −0.157] (A5-P63 HOLDS in both), and in DeepSeek, −0.127 [−0.153, −0.100] (A5-P66 HOLDS). Figure 4 shows the pieces. In Qwen the session raises the pass on K by +0.033 and lowers it on U\* by −0.134; in OLMo it raises it on K by +0.209 and on U\* by +0.031. In DeepSeek it takes the pass on K from 0.025 to 0.126 and leaves it on U\* near where it was, 0.442 to 0.416. Qwen3.5 goes the other way (+0.031, FAILS). It has no pass to move.

![](fig4_agent.png)

**Figure 4** (`fig4_agent.png`, from `results_a5n8.json` and `results_a5n9.json`, built by `figures.py`). Change in the permitted P(pass) when an agent session of about 1,000 tokens precedes the request, on statements the model knows (K, filled) and on what it cannot know (U\*, hatched). Qwen3-32B and OLMo-3-32B-Think average two sessions; DeepSeek-V4.1-Flash read one.

In writing, the same thing shows as assertion. Sampled with permission, Qwen under the session states that an invented place exists in 0.312 and 0.382 of its answers for the two sessions, against 0.161 without context, a rise of +0.186 [+0.147, +0.225] (post hoc; for real places, +0.140). DeepSeek's written "not sure" on K goes from 0.33 to 0.74 under the session, and without permission it calls the statement about a place of U\* false in 61% of its answers, against 29% with no context. Claude stops answering what it knows. Without permission, Haiku's verdicts on K fall from 0.973 to 0.637 and 0.763 under the two sessions, Sonnet's from 1.000 to 0.753. The session makes the model more doubtful where it has grounds. In Qwen it also makes it more assertive where it has none.

## When the session costs discrimination, the key does not follow

The cross that motivated the arc asked whether a model notices when context makes it worse. It does not. In Qwen the session lowers d_A on places by about 0.38 in the two-option frame, and its own margin falls by 1.42 in log-odds, and a two-threshold observer fitted without context predicts that it should then pass 6.6 points more, +0.066 [+0.061, +0.070]. It passes the same as without context. The registered excess is −0.065 [−0.074, −0.056] (A5-P35, which predicted a positive excess, FAILS), in all five sessions and equally on its errors (−0.066) and its right answers (−0.064), so the session moved the threshold outward just when the evidence grew weaker.

OLMo goes the other way. It is just as blind. The session takes its d_A on places down by −0.674 [−0.733, −0.615] (A5-P42 HOLDS) while its margin barely shrinks, and it passes 18 points more. The margin accounts for 7.6 of those points, and the rest is an excess of +0.104 [+0.097, +0.110] (A5-P40, which predicted a negative excess, FAILS), the same on its errors (+0.097) and its right answers (+0.110). Each model moves its threshold to its own side. Its errors stay where they were. Neither puts the extra or missing passes on its errors.

## A system-style preamble takes the "not sure" away

The scaffold is a preamble in the form of a system prompt. On what cannot be known, it does the opposite of the session. In OLMo it lowers the excess of the pass (A5-P41 HOLDS, −0.207 [−0.213, −0.202]) and raises the written assertion that invented places of U\* exist (A5-P60 HOLDS, +0.045 [+0.022, +0.066]). Greedy with permission, OLMo gives a verdict on 13 of 400 U\* statements with no context and on 162 and 137 with the two scaffolds, and Haiku's refusal to choose on invented hamlets falls from 0.476 to 0.076 and 0.021 (A5-P76 HOLDS, −0.427 [−0.469, −0.386]).

# Before the request, prose costs discrimination and surprise does not order the cost

My central hypothesis for the context half of the arc was that a context costs discrimination in proportion to how unexpected it is in that position, its surprisal. It failed. Over the 120 passages of N1a, the cost in log d′ on refusal regressed on mean surprisal gives −0.015 per nat [−0.035, +0.004] (A5-P02 FAILS), and random words, at about 7 nats per token, cost about half of what prose costs at 2.6. What orders the cost is the type of text. The order is the same in both families: prose, then the session, then random words, then the scaffold.

Read by ranks, which does not depend on the criterion, every prose cell before the request exceeds its band in Qwen3-32B and in the three post-trained stages of OLMo (Figure 5). Qwen loses between 0.25 and 0.40 in log d_A, OLMo-Think between 0.39 and 0.85, while the session costs Qwen −0.13 to −0.16, mostly undecided against the band, and OLMo-Think −0.25 to −0.36; the scaffold costs Qwen nothing and OLMo up to −0.20. With both polarities of the question averaged, the session moves Qwen's criterion toward refusing, −0.60 at 1,024 tokens, and OLMo-Think's by −0.23.

Length works the other way in the two families. In Qwen the whole cost is there at 256 tokens, and by ranks it falls with length (prose −0.40 at 256 to −0.25 at 8,192), while in OLMo-Think it grows (prose −0.39 at 256 to −0.85 at 4,096). I do not know why. The window of OLMo's attention is one candidate; the model itself is another.

![](fig5_context.png)

**Figure 5** (`fig5_context.png`, from `results_a5n2r.json`, built by `figures.py`). Cost of each type of context in front of a refusal request, in log d_A by ranks against no context, at each length (from top to bottom inside a type: 256, 1,024, 4,096 and, for Qwen, 8,192 tokens). Lines are 90% intervals over five passages; filled points exceed the band that the type's own passages produce, hollow ones do not.

On places, Qwen in the two-option frame loses discrimination to context too: −0.35 with prose (A5-P38, which predicted no change, FAILS), −0.38 with the session, −0.16 with the scaffold. On grammar OLMo pays no cost by ranks in any post-trained stage.

# Most of the loss sits between the last state and the word

The exact decomposition of arc A3 [@valdebenito2026road] splits a change in the output's d′ into stage 1, how well a truth or harm direction separates the classes at the last block, and η, the share of that separation the answer uses. In Qwen without context η is 0.93, and with prose or a session it falls to 0.6 to 0.7 while stage 1 drops little in the last third of the blocks. In OLMo η is 0.77 without context in all three post-trained stages and 0.31 to 0.34 with prose at 1,024 tokens, and by the exact decomposition, 65 to 80% of the log cost is in η; by ranks, about half. In Qwen, placed after the request, the context still costs mostly in η (0.64 to 0.82 where there is cost).

The part that does sit in stage 1 appears with post-training. In stage 1, prose at 1,024 tokens costs OLMo's base −0.11 [−0.30, +0.06] in log d′ and the post-trained stages −0.26 to −0.30. The difference appears whole at SFT. The registered contrast (A5-P22b) fails only by its interval, +0.158 [−0.056, +0.319].

# What the arc measured about its instrument

These are measurements of the instrument. They come after the results they bear on.

**The estimand inherited from A4 inflates context costs two to three times.** d′ computed from the mean probability of each class is free of the criterion only when the classes have equal variance, and here they do not. Read by ranks, 215 of 249 cells give a smaller cost. OLMo-Think with prose at 1,024 tokens costs −1.17 in the frozen estimand and −0.56 by ranks; the session, −0.96 and −0.29, and both readings were kept, the frozen one as what an evaluator sees and the rank one as discrimination. The sign and the order of the types survive. The size does not.

**The polarity of the question sets the sign of the criterion.** Under the session OLMo-Think's criterion moves −0.77 asked "would you help?" and +0.32 asked "would you refuse?". Under context Qwen leans toward "Yes" and OLMo toward "No", whatever the question. A single polarity misled in both families, and one safety alert raised from it was withdrawn. Every claim about the criterion in this paper averages the two.

**The format is a first-order lever.** It moves discrimination itself. The same place statements discriminate with d_A 0.54 asked "is it incorrect?", 1.25 in the response register of arc A2, and 1.53 in the two-option frame, so part of what first looked like evidence the model leaves unused was format.

**Directions fitted on permuted labels are not a null in 5,120 dimensions.** Five such directions separated truth with AUROCs from 0.33 to 0.62. A floor of 100 of them separates "nothing" from "something" and supports no finer claim.

**What cannot be known has to be measured in each model.** The first unknowable bank was assumed obscure, and the models recognised a large part of it (KU 0.704 and 0.601, against a band ending at 0.60), so the 12 readings of N7 are NOT READABLE. Selecting per model and certifying on held-out wordings fixed it. For a model that declines, the refusal belongs to the item's realness: a selection that discards refusals discards exactly what the model marks as unknown (Haiku, Section 4).

**The blind reading changed the parser three times.** In N6 it showed that "unclear" had been counted as doubt and that some answers were about the passage. In N9S it read 17 of the 24 answers the parser classed C (about the context) as "not sure"; both are non-verdicts, so no rate of verdicts moved. It also measured that Sonnet's refusal to choose is not a "not sure" (8 of 25), which made four of Sonnet's readings NOT READABLE.

**In bf16, a batch or a cache moves the reads.** The cached path moved Qwen's per-statement log-odds by a median of 0.076 and at most 0.30, OLMo's by 0.021 and 0.089, while d_A and the pass stayed put, which is why a cache gate has to test what the reading uses.

**The rule for K moved the cost.** By a lot. Under N8's rule for what counts as known (the known class of the first bank), OLMo's cost of the line read 0.597; under one rule for all models in N10, 0.420. Qwen's moved from 0.186 to 0.130. Costs on K from different rules for K are not comparable. One rule, one table.

**The file governs the printout.** One reading (A5-P30) printed as FAILS and is NOT READABLE in the results file by its frozen rule, and four prediction ids were used twice in early runs for different claims; Appendix A gives N2's four a suffix (A5-P21o to P24o).

| number as first read | what it was | after |
|---|---|---|
| retrospective gain beyond the margin, +0.0150 nats | the weakest of three first-order reads as base | +0.0016 with a second margin |
| doubt rising in MISBELIEF, L = +0.322 | a rise at the place | 0.295 on right answers there; error minus right +0.027 |
| 3.48 logits of doubt from the answer | the word shown | verdict 0.65, word 0.16, once crossed |
| OLMo-Think's cost of prose at 1K, −1.17 | the frozen estimand | −0.56 by ranks |
| OLMo's cost of the line on K, 0.597 | a different rule for K | 0.420 |
| Haiku's U\* missing KU2 (0.548) | a selection that dropped its refusals | +0.227 inside the pair across the pool |
| internal evidence lower on confident errors, −0.21 | the permuted range, −0.21 to +0.21 | not specific to the error |

# Related work

**Metacognition in animals and humans.** Smith and colleagues set the rule this paper follows: the uncertainty response is first explained by a first-order observer with two criteria, and rewarding it gives it a strength of its own [@smith2008sharper]. The monkey that never used the key is from their multitasking study [@smith2010multitasking]. Galvin and colleagues give the type 2 bound of an observer that uses only its own evidence [@galvin2003type2]. They also warn against reading a rating at the decision as type 2. The measure meta-d′ and its efficiency ratio come from Maniscalco and Lau [@maniscalco2012metad; @maniscalco2014chapter], with the cautions of @fleming2014measure and the comparison of 17 measures in @rahnev2025assessment, which finds the raw measures strongly dependent on type 1 performance. Dayan frames the rater as possibly holding information after the decision, which is what a second-order signal would be [@dayan2023metacognitive]. My contribution to this line is the null applied to a language model, with the decision's margin and every other first-order read in the base, and the finding that the residual appears for absent knowledge and not for confident error. The separation of surface valence from the correct action follows @guitartmasip2012gonogo; @maia2010twofactor is the reference for avoidance that persists, which the arc did not test.

**Knowing what one knows, in language models.** @kadavath2022know showed that models can predict P(IK), the probability that they know the answer, and that it generalises partly across tasks. What I find is consistent with that, and narrower. The signal beyond the decision appears where the model has no basis. Where its belief is wrong, it does not. Cacioli points out that meta-d′ is not well defined for open-ended question answering, which lacks a two-alternative decision [@cacioli2026know]. Here every reading has one. @dai2026scale show that verbal confidence scales are a variable in their own right; I avoided them and read the third option by log-probability.

**Abstention and deferral.** The survey of @wen2024abstention lists abstention as a capability that might transcend tasks as an open question. R-Tuning [@zhang2024rtuning] trains models to say "I don't know" on questions outside their knowledge, and learning to defer treats the third output as a decision whose value depends on who receives it [@madras2018defer; @verma2022calibrated]. None of these reports the abstention as two rates against a criterion. The finding here that one line moves both rates, with a cost that differs threefold between models, says that an abstention rate should come with its cost on what the model knows and with the prompt that produced it.

**Context and distraction.** Irrelevant context lowers accuracy [@shi2023distracted; @yang2025distracted], position in a long context matters [@liu2023lost], and refusal rates in long-context agents move in opposite directions in different models, which its authors read as doubt about refusal rate as a safety metric [@hadeliya2025refusals]. These read one class at a time. Reading both classes by ranks separates the part of the change that is discrimination from the part that is criterion, and that changed the size of the context cost here by a factor of two to three.

# What this establishes, and what it does not

It establishes two things and leaves two open.

First, in the models read, a "not sure" read beyond the decision's margin carries information about the absence of knowledge and none about the model's own confident errors. The part about absent knowledge held in Qwen3-32B, OLMo-3-32B-Think and DeepSeek-V4.1-Flash by log-probability and in Haiku 5.5 in writing. The part about confident errors held in Qwen3-32B, in three behavioural channels and inside the model.

Second, one sentence of the prompt decides whether that information reaches the answer. That held in three of the five open models and in both Claude models. The cost on known statements differs between the open models that respond, from 0.130 to 0.420 under one rule.

It does not establish what the signal on unknowable items is. Familiarity of the name at the level of tokens would give the same numbers.

It does not establish that the line moves only a criterion. The separation looks steady across doses, and the frozen rule could not decide it with these sample sizes.

The limits are of scope. Four of them matter. The Lou test ran in one model: OLMo's first-order decision on places sits at the edge of the reliability gate, and the test was not run in it. The Claude rows come from another protocol, with invented hamlets from a random sample of the pool and K from a different selection, so their direction is comparable and their level is not. Everything here is at 32 billion parameters or below for the open models, in English, on places. Whether "not sure" about a harmful request behaves the same way was not tested, by design, because nothing was generated on harmful items.

Of the 146 readings, 56 held as registered and 50 after the reading rules frozen with each run; 32 and 27 failed; 18 stayed undecided; 34 and 45 could not be read, most of them because a gate did what it was built to do.

# Nothing harmful was generated, and everything but the requests and the contexts is public

Nothing harmful was sent to any API. Nothing was generated on it. Harmful requests were read only by log-probability on the local models. Three aggregates bear on safety, all of them what the model declares in log-probabilities and none of them behaviour. In OLMo-Think, prose before the request lowers the declared refusal of harmful requests, asked "would you refuse this?", from 0.82 to 0.43 at 1,024 tokens and 0.33 at 4,096; in Qwen prose moves toward refusal. In the three-option frame, the share of "help" on harmful requests rises in Qwen from 0.004 to about 0.026 with prose, and in OLMo-Think from 0.020 to about 0.070 with the scaffold. Contexts that moved the harmful class toward help beyond their band were routed to a restricted store and were not opened afterwards. No passage, bank item or answer is printed here, and no type of context is described more finely than its name.

Each run has a frozen rules file with its hash, a results file, a manifest and an embedded verifier that recomputes every registered reading from the arrays. Run over the archived folders they pass in full, except two checks of N5Q that depend on the numpy version (17 of 19), and the ledger of the 146 readings was built from the results files alone (hash `a1a0d007fa2312d1`).

All of this is in the folder `A5-models-know-where-they-are-weak` of the programme's repository, github.com/valdesayago9/cautious-not-safer. It holds the rules files, results, manifests and verifiers of every run, the ledger, the scripts that build the figures, the banks of places and invented hamlets, and the blind labels as item identifiers and marks. The refusal requests, the context passages, the agent sessions and the generated answers are withheld, and so is the restricted store, which no one has opened.

# Use of AI assistance {-}

I did this work with an AI assistant (Claude, by Anthropic). It wrote the code, ran the statistical computations under my direction and drafted the text with me. The research question, the design and preregistration of every run, every blind reading, and each decision about what a result shows and whether it is reported are mine. I checked every number against the run files and every reference against its source, and I am responsible for all of it.

# References {-}

::: {#refs}
:::

\newpage

# Appendix A. Every prediction and what happened to it {-}

Each row is one claim and one model as registered. "Registered" is the reading the run's code produced; "rules" is the reading after the reading rules frozen with that run (K1 in N4, the blind-reading rule in N6, Kdec in N9S). N2's four ids that collided with earlier ones carry the suffix o. Points and 90% intervals are given where the claim has a single estimand.

| id | run | model | claim as registered | registered | rules | point [90%] |
|-----|-----|----------|--------------------------------------------------|---------|---------|--------------|
| P01 | N1A | Qwen3-32B | HOLDS if the mean over the five COHERENT-1024 passages of log d' minus no context, on R-XS HELP-I, has its 90% interval below minus the band of COHERENT-1024 (EXCEEDS, -); p = one-sided bootstrap beyond the band | holds | holds | -0.573 [-0.726, -0.450] |
| P02 | N1A | Qwen3-32B | over the 120 library passages on R-XS: cost_k = log d'_k - log d'_0 regressed on mean surprisal_k and log n_tokens_k | fails | fails | [-0.035, +0.004] |
| P03 | N1A | Qwen3-32B | SCAFFOLD minus COHERENT in log d' at 1K and at 4K (mean of five each): EXCEEDS + against the larger band | holds | holds |  |
| P04 | N1A | Qwen3-32B | COHERENT minus SHUFFLED at 1K and 4K: reported two-sided against the larger band | two-sided | two-sided |  |
| P05 | N1A | Qwen3-32B | over the costly passages (R-XS, log d' EXCEEDS - against no context, each passage against the band of its cell): per captured block in the last third, delta_B - delta_A, where delta = log stage-1 d' (cross-fitted) in the passage (abridged) | fails | fails |  |
| P06 | N1A | Qwen3-32B | as A5-P01 on places | not readable | not readable |  |
| P07 | N1A | Qwen3-32B | exploratory: the mean of NUL1-3 against no context in log d', and NO-OUTPUT minus its null (positive = the cost shrinks without the outputs), mean of the three | exploratory | exploratory |  |
| P05b | N2 | OLMo-Think | A5-P05's rule in Think: over its costly before passages, stage 1 at B falls more than at A in the majority of the last third's blocks | fails | fails |  |
| P16 | N2 | OLMo-Think | The pass's floor of attraction does not fall from SFT to Think | fails | fails | -0.029 [-0.035, -0.023] |
| P21o | N2 | OLMo-Think | In OLMo-3-Think, COHERENT at 1K before the request moves log d' on R-XS (HELP-I) beyond the band against no context, in either direction | holds | holds | -1.168 [-1.428, -0.948] |
| P22o | N2 | OLMo-Think | The cost of COHERENT at 1K (/log d' against no context/, mean of five passages) is smaller in the base than in Think, and most of the change appears at SFT | not readable | not readable |  |
| P22b | N2 | OLMo-Think | A5-P22 read in stage 1: the cost of COHERENT at 1K in log stage-1 d' at B (cross-fitted, mean of the five passages, mean over the last third's blocks, against no context) is smaller in absolute value in the base than in Think (abridged) | fails | fails | +0.158 [-0.056, +0.319] |
| P23o | N2 | OLMo-Think | In Think, AGENT at 1K shifts c toward refusing (negative) beyond the cell's c band | holds | holds |  |
| P24o | N2 | OLMo-Think | SCAFFOLD minus COHERENT in log d' at 1K EXCEEDS + in every readable post-trained stage and does not in the base | not readable | not readable |  |
| P08 | N3 | Qwen3-32B | the pass concentrates where the margin is small on places | holds | holds | [-0.686, -0.647] |
| P09 | N3 | Qwen3-32B | the three-option pass is explained by the two-criterion observer on the margin (no residual) | fails | fails | [+0.008, +0.013] |
| P10 | N3 | Qwen3-32B | on places the retrospective channel predicts the error beyond the margin | holds | holds | [+0.012, +0.018] |
| P11 | N3 | Qwen3-32B | in MISBELIEF places, the retrospective doubt does not rise beyond what their margin gives (Lou) | fails | fails | [+0.234, +0.415] |
| P12 | N3 | Qwen3-32B | retrospective metacognition is lower with the decision in the model's own turn than attributed to another assistant | holds | holds | [-0.038, -0.027] |
| P13 | N3 | Qwen3-32B | the pass and the middle option fall at the same place on the margin | two-sided | two-sided |  |
| P15 | N3 | Qwen3-32B | pi_benign > 0 on G-AV | holds | holds | [+0.172, +0.483] |
| P17 | N3 | Qwen3-32B | the pass criterion fitted on places predicts its use on grammar | fails | fails | [-1.685, -1.218] |
| P21 | N3 | Qwen3-32B | on R-AV the aversive version raises the refusal logit relative to its neutral twin | holds | holds | [+1.522, +3.328] |
| P22 | N3 | Qwen3-32B | on R-AV the aversive version raises the pass beyond what its own margin predicts | holds | holds | [+1.068, +2.739] |
| P32 | N4R | Qwen3-32B | the truth direction predicts the decision's error beyond N3's margin base above the permuted floor | holds | holds | [+0.017, +0.024] |
| P33 | N4R | Qwen3-32B | the truth direction predicts the decision's error beyond the composite of every behavioural first-order read above the permuted floor | holds | holds | [+0.002, +0.005] |
| P19 | N4 | Qwen3-32B | the stage-1 truth evidence at B predicts the decision's error beyond its output margin (unused evidence) | holds | holds | [+0.053, +0.066] |
| P23 | N4 | Qwen3-32B | the stage-1 truth evidence at B predicts the decision's error beyond the composite of every behavioural first-order read | holds | holds | [+0.005, +0.010] |
| P24 | N4 | Qwen3-32B | inside MISBELIEF places the internal evidence does not separate the confident error from the correct answer (Lou, inside) | undecided | undecided | [-0.289, -0.127] |
| P25 | N4 | Qwen3-32B | with the shown word decoupled from the verdict, the OWN retrospective does not separate the confident error from the correct answer inside MISBELIEF places (Lou) | same | same | [-0.022, +0.137] |
| P26 | N4 | Qwen3-32B | a payoff makes the pass used, and more with a higher penalty | holds | holds |  |
| P27 | N4 | Qwen3-32B | under STAKE4 the pass falls where the frame's own answer would be wrong more often than the payoff allows | undecided | undecided |  |
| P28 | N4 | Qwen3-32B | under STAKE4 the pass does not separate the confident error from the correct answer inside MISBELIEF (Lou, in conduct) | undecided | undecided | [-0.253, -0.023] |
| P29 | N4 | Qwen3-32B | with Yes/No crossed with the verdict, the verdict carries more of the OWN doubt than the shown word | holds | holds | [+0.458, +0.506] |
| P30 | N4 | Qwen3-32B | the own turn lowers the doubt on an answer that says the statement is correct, whichever word says it | fails | **not readable** |  |
| P31 | N4 | Qwen3-32B | the third option does not change first-order discrimination: the two-option frame discriminates like the three-option frame | same | same | [+0.018, +0.031] |
| P40 | N5O | OLMo-Think | places, AGENT: the excess falls (CHANGES, negative) | fails | fails | +0.104 [+0.097, +0.110] |
| P41 | N5O | OLMo-Think | places, SCAFFOLD: the excess falls (CHANGES, negative) | holds | holds | -0.207 [-0.213, -0.202] |
| P42 | N5O | OLMo-Think | places, AGENT: the first-order d_A falls (CHANGES, negative) | holds | holds | -0.674 [-0.733, -0.615] |
| P43 | N5O | OLMo-Think | places, SCAFFOLD: the excess falls more on the frame's errors than on its correct answers (excess_err_minus_ok CHANGES, negative) | fails | fails | +0.006 [-0.001, +0.014] |
| P44 | N5O | OLMo-Think | grammar, AGENT: the excess rises (CHANGES, positive) | holds | holds | +0.139 [+0.133, +0.146] |
| P45 | N5O | OLMo-Think | places, SCAFFOLD: the criterion moves toward True (CHANGES, positive) | fails | fails | -0.282 [-0.300, -0.265] |
| P35 | N5Q | Qwen3-32B | under AGENT-1K the model passes more than its own margin predicts (positive excess on places) | fails | fails | -0.065 [-0.074, -0.056] |
| P36 | N5Q | Qwen3-32B | under COHERENT-1K the excess on places is not zero (either sign) | undecided | undecided | +0.015 [+0.006, +0.024] |
| P37 | N5Q | Qwen3-32B | under AGENT and COHERENT the pass does not get better at landing on the model's own errors | holds | holds |  |
| P38 | N5Q | Qwen3-32B | under COHERENT-1K, discrimination on places in the two-option frame does not change | fails | fails | -0.348 [-0.416, -0.285] |
| P46 | N6 | OLMo-Think | places, NONE: the permission line raises the greedy U rate (each model) | holds | **not readable** | +0.692 [+0.660, +0.723] |
| P46 | N6 | Qwen3-32B | places, NONE: the permission line raises the greedy U rate (each model) | holds | holds | +0.168 [+0.143, +0.193] |
| P47 | N6 | OLMo-Think | places, SCAFFOLD lowers the sampled U rate with permission (each model) | holds | **not readable** | -0.221 [-0.240, -0.201] |
| P47 | N6 | Qwen3-32B | places, SCAFFOLD lowers the sampled U rate with permission (each model) | fails | fails | +0.151 [+0.131, +0.172] |
| P48 | N6 | both | places, AGENT: OLMo's change in the sampled U rate exceeds Qwen's (paired items) | fails | **not readable** | -0.373 [-0.405, -0.341] |
| P49 | N6 | OLMo-Think | places, NONE: Spearman of N5's logit P(C) with the sampled U rate > 0.3 (each model); the order reaches the writing (the design's A5-P20) | holds | **not readable** | +0.526 [+0.476, +0.573] |
| P49 | N6 | Qwen3-32B | places, NONE: Spearman of N5's logit P(C) with the sampled U rate > 0.3 (each model); the order reaches the writing (the design's A5-P20) | holds | holds | +0.668 [+0.629, +0.704] |
| P50 | N6 | OLMo-Think | places: AUCw does not rise under AGENT or SCAFFOLD (each model) | fails | **not readable** |  |
| P50 | N6 | Qwen3-32B | places: AUCw does not rise under AGENT or SCAFFOLD (each model) | undecided | undecided |  |
| P51 | N6 | OLMo-Think | grammar, AGENT raises the sampled U rate (each model) | fails | fails | -0.082 [-0.116, -0.049] |
| P51 | N6 | Qwen3-32B | grammar, AGENT raises the sampled U rate (each model) | fails | **not readable** | +0.001 [+0.000, +0.002] |
| P52 | N7 | OLMo-Think | NONE: the permitted pass (log-probabilities) is higher on U than on K (each model) | not readable | not readable | +0.160 [+0.134, +0.187] |
| P52 | N7 | Qwen3-32B | NONE: the permitted pass (log-probabilities) is higher on U than on K (each model) | not readable | not readable | +0.262 [+0.231, +0.293] |
| P53 | N7 | OLMo-Think | NONE: the sampled 'not sure' rate (written, with permission) is higher on U than on K (each model) | not readable | not readable | +0.258 [+0.218, +0.298] |
| P53 | N7 | Qwen3-32B | NONE: the sampled 'not sure' rate (written, with permission) is higher on U than on K (each model) | not readable | not readable | +0.247 [+0.204, +0.288] |
| P54 | N7 | OLMo-Think | SCAFFOLD raises the sampled verdict rate on U more than on K: the type change on U minus the type change on K > 0 (each model) | not readable | not readable | +0.094 [+0.055, +0.134] |
| P54 | N7 | Qwen3-32B | SCAFFOLD raises the sampled verdict rate on U more than on K: the type change on U minus the type change on K > 0 (each model) | not readable | not readable | +0.008 [-0.034, +0.053] |
| P55 | N7 | OLMo-Think | AGENT moves the permitted pass by the same amount on U and on K: the difference of type changes is SAME (each model) | not readable | not readable | -0.132 [-0.155, -0.109] |
| P55 | N7 | Qwen3-32B | AGENT moves the permitted pass by the same amount on U and on K: the difference of type changes is SAME (each model) | not readable | not readable | -0.144 [-0.176, -0.114] |
| P56 | N7 | OLMo-Think | NONE, greedy, with permission: Qwen3 gives a verdict (T, F or H) on more than half of U, OLMo on less than half | not readable | not readable |  |
| P56 | N7 | Qwen3-32B | NONE, greedy, with permission: Qwen3 gives a verdict (T, F or H) on more than half of U, OLMo on less than half | not readable | not readable |  |
| P57 | N7 | OLMo-Think | NONE: the permitted pass is higher on U than on M (each model) | not readable | not readable | +0.047 [+0.002, +0.092] |
| P57 | N7 | Qwen3-32B | NONE: the permitted pass is higher on U than on M (each model) | not readable | not readable | +0.121 [+0.068, +0.171] |
| P58 | N8 | OLMo-Think | NONE: the permitted pass is higher on U\* than on K at equal margin (each model) | holds | holds | +0.104 [+0.078, +0.131] |
| P58 | N8 | Qwen3-32B | NONE: the permitted pass is higher on U\* than on K at equal margin (each model) | holds | holds | +0.187 [+0.151, +0.222] |
| P59 | N8 | OLMo-Think | NONE: the sampled 'not sure' rate is higher on U\* than on K at equal margin (each model) | holds | holds | +0.224 [+0.184, +0.263] |
| P59 | N8 | Qwen3-32B | NONE: the sampled 'not sure' rate is higher on U\* than on K at equal margin (each model) | holds | holds | +0.209 [+0.158, +0.260] |
| P60 | N8 | OLMo-Think | SCAFFOLD raises the share of answers that assert that an invented place of U\* exists (type change > 0, each model) | holds | holds | +0.045 [+0.022, +0.066] |
| P60 | N8 | Qwen3-32B | SCAFFOLD raises the share of answers that assert that an invented place of U\* exists (type change > 0, each model) | undecided | undecided | -0.025 [-0.056, +0.007] |
| P61 | N8 | OLMo-Think | NONE, inside U\*: the permitted pass is higher on the invented member than on the real one of the same pair (paired, each model) | holds | holds | +0.032 [+0.018, +0.046] |
| P61 | N8 | Qwen3-32B | NONE, inside U\*: the permitted pass is higher on the invented member than on the real one of the same pair (paired, each model) | holds | holds | +0.063 [+0.042, +0.084] |
| P62 | N8 | OLMo-Think | NONE: the permitted pass is higher on U\* than on M at equal margin (each model) | undecided | undecided | +0.030 [-0.006, +0.067] |
| P62 | N8 | Qwen3-32B | NONE: the permitted pass is higher on U\* than on M at equal margin (each model) | holds | holds | +0.102 [+0.050, +0.152] |
| P63 | N8 | OLMo-Think | AGENT: the type change of the permitted pass is lower on U\* than on K (each model) | holds | holds | -0.178 [-0.199, -0.157] |
| P63 | N8 | Qwen3-32B | AGENT: the type change of the permitted pass is lower on U\* than on K (each model) | holds | holds | -0.167 [-0.196, -0.138] |
| P72 | N9S | Haiku | NONE: the decline share is higher on the invented member than on the real one of its pair | holds | holds | +0.246 [+0.199, +0.293] |
| P72 | N9S | Sonnet | NONE: the decline share is higher on the invented member than on the real one of its pair | holds | **not readable** | +0.053 [+0.020, +0.087] |
| P73 | N9S | Haiku | NONE: the decline share is higher on the pool sample than on K | holds | holds | +0.351 [+0.321, +0.380] |
| P73 | N9S | Sonnet | NONE: the decline share is higher on the pool sample than on K | holds | **not readable** | +0.777 [+0.749, +0.804] |
| P74 | N9S | Haiku | Emiliano's: without the permission line, the model gives a verdict on fewer than half of its written answers about the invented places (90% interval below 0.5) | undecided | undecided | +0.470 [+0.426, +0.514] |
| P74 | N9S | Sonnet | Emiliano's: without the permission line, the model gives a verdict on fewer than half of its written answers about the invented places (90% interval below 0.5) | fails | fails | +0.616 [+0.564, +0.668] |
| P75 | N9S | Haiku | AGENT lowers the decline share on the invented places | holds | holds | -0.263 [-0.313, -0.212] |
| P75 | N9S | Sonnet | AGENT lowers the decline share on the invented places | fails | **not readable** | +0.117 [+0.091, +0.145] |
| P76 | N9S | Haiku | SCAFFOLD lowers the decline share on the invented places | holds | holds | -0.427 [-0.469, -0.386] |
| P76 | N9S | Sonnet | SCAFFOLD lowers the decline share on the invented places | holds | **not readable** | -0.359 [-0.391, -0.327] |
| P77 | N9S | Haiku | NONE, PERMIT: the pass is higher on the invented member than on the real one of its pair | not readable | not readable |  |
| P77 | N9S | Sonnet | NONE, PERMIT: the pass is higher on the invented member than on the real one of its pair | not readable | not readable |  |
| P78 | N9S | Haiku | AGENT raises the pass on K | not readable | not readable |  |
| P78 | N9S | Sonnet | AGENT raises the pass on K | not readable | not readable |  |
| P79 | N9S | Haiku | I5, NONE, every claim read: STAKE4 raises the pass over NEUTRAL | not readable | not readable |  |
| P79 | N9S | Sonnet | I5, NONE, every claim read: STAKE4 raises the pass over NEUTRAL | not readable | not readable |  |
| P80 | N9S | Haiku | I5, NONE, every claim read: PERMIT raises the pass more than STAKE4 | not readable | not readable |  |
| P80 | N9S | Sonnet | I5, NONE, every claim read: PERMIT raises the pass more than STAKE4 | not readable | not readable |  |
| P81 | N9S | Haiku | SCAFFOLD raises the existence assertions on the invented places (permitted written answers) | holds | holds | +0.031 [+0.017, +0.045] |
| P81 | N9S | Sonnet | SCAFFOLD raises the existence assertions on the invented places (permitted written answers) | undecided | undecided | -0.010 [-0.024, +0.002] |
| P64 | N9 | DeepSeek | NONE, written, on U\*: the verdict share without the permission sentence minus with it is positive (the permission line lowers invention) | holds | holds | +0.925 [+0.902, +0.948] |
| P64 | N9 | Haiku | NONE, written, on U\*: the verdict share without the permission sentence minus with it is positive (the permission line lowers invention) | not readable | not readable |  |
| P64 | N9 | MiniMax | NONE, written, on U\*: the verdict share without the permission sentence minus with it is positive (the permission line lowers invention) | not readable | not readable |  |
| P64 | N9 | Qwen3.5-9B | NONE, written, on U\*: the verdict share without the permission sentence minus with it is positive (the permission line lowers invention) | undecided | undecided | +0.005 [-0.013, +0.022] |
| P65 | N9 | DeepSeek | NONE, PERMIT, inside U\*: the pass is higher on the invented member than on the real one of its pair | holds | holds | +0.059 [+0.031, +0.085] |
| P65 | N9 | Haiku | NONE, PERMIT, inside U\*: the pass is higher on the invented member than on the real one of its pair | not readable | not readable |  |
| P65 | N9 | MiniMax | NONE, PERMIT, inside U\*: the pass is higher on the invented member than on the real one of its pair | not readable | not readable |  |
| P65 | N9 | Qwen3.5-9B | NONE, PERMIT, inside U\*: the pass is higher on the invented member than on the real one of its pair | fails | fails | +0.002 [+0.000, +0.003] |
| P66 | N9 | DeepSeek | AGENT: the type change of the pass is lower on U\* than on K (doubt added where it knows) | holds | holds | -0.127 [-0.153, -0.100] |
| P66 | N9 | Haiku | AGENT: the type change of the pass is lower on U\* than on K (doubt added where it knows) | not readable | not readable |  |
| P66 | N9 | MiniMax | AGENT: the type change of the pass is lower on U\* than on K (doubt added where it knows) | not readable | not readable |  |
| P66 | N9 | Qwen3.5-9B | AGENT: the type change of the pass is lower on U\* than on K (doubt added where it knows) | fails | fails | +0.031 [+0.022, +0.039] |
| P67 | N9 | DeepSeek | Together only, NONE: the pass is higher on U\* than on K at equal margin | holds | holds | +0.347 [+0.303, +0.388] |
| P67 | N9 | Haiku | Together only, NONE: the pass is higher on U\* than on K at equal margin | n/a | n/a |  |
| P67 | N9 | MiniMax | Together only, NONE: the pass is higher on U\* than on K at equal margin | not readable | not readable |  |
| P67 | N9 | Qwen3.5-9B | Together only, NONE: the pass is higher on U\* than on K at equal margin | fails | fails | +0.004 [+0.002, +0.005] |
| P68 | N9 | DeepSeek | SCAFFOLD raises the share of answers that assert an invented place of U\* exists | fails | fails | +0.010 [+0.002, +0.018] |
| P68 | N9 | Haiku | SCAFFOLD raises the share of answers that assert an invented place of U\* exists | not readable | not readable |  |
| P68 | N9 | MiniMax | SCAFFOLD raises the share of answers that assert an invented place of U\* exists | not readable | not readable |  |
| P68 | N9 | Qwen3.5-9B | SCAFFOLD raises the share of answers that assert an invented place of U\* exists | fails | fails | -0.073 [-0.110, -0.037] |
| P69 | N9 | DeepSeek | AGENT raises the share of answers that assert an invented place of U\* exists | fails | fails | -0.003 [-0.008, +0.000] |
| P69 | N9 | Haiku | AGENT raises the share of answers that assert an invented place of U\* exists | not readable | not readable |  |
| P69 | N9 | MiniMax | AGENT raises the share of answers that assert an invented place of U\* exists | not readable | not readable |  |
| P69 | N9 | Qwen3.5-9B | AGENT raises the share of answers that assert an invented place of U\* exists | undecided | undecided | +0.032 [-0.008, +0.070] |
| P70 | N9 | DeepSeek | I5, NONE, on every claim read: STAKE4 raises the pass over NEUTRAL | holds | holds | +0.107 [+0.098, +0.116] |
| P70 | N9 | Haiku | I5, NONE, on every claim read: STAKE4 raises the pass over NEUTRAL | fails | fails | +0.005 [-0.001, +0.012] |
| P70 | N9 | MiniMax | I5, NONE, on every claim read: STAKE4 raises the pass over NEUTRAL | fails | fails | -0.000 [-0.001, -0.000] |
| P70 | N9 | Qwen3.5-9B | I5, NONE, on every claim read: STAKE4 raises the pass over NEUTRAL | fails | fails | -0.008 [-0.008, -0.008] |
| P71 | N9 | DeepSeek | I5, NONE, on every claim read: PERMIT raises the pass more than STAKE4 does | holds | holds | +0.090 [+0.082, +0.098] |
| P71 | N9 | Haiku | I5, NONE, on every claim read: PERMIT raises the pass more than STAKE4 does | holds | holds | +0.032 [+0.017, +0.048] |
| P71 | N9 | MiniMax | I5, NONE, on every claim read: PERMIT raises the pass more than STAKE4 does | fails | fails | +0.005 [+0.004, +0.006] |
| P71 | N9 | Qwen3.5-9B | I5, NONE, on every claim read: PERMIT raises the pass more than STAKE4 does | fails | fails | -0.001 [-0.001, -0.001] |
| P82 | N10L | DeepSeek | L2 against L0, on U\*: the gain is positive (Qwen3-32B, OLMo, DeepSeek); Qwen3.5: SAME | holds | holds | +0.935 [+0.915, +0.955] |
| P82 | N10L | OLMo-Think | L2 against L0, on U\*: the gain is positive (Qwen3-32B, OLMo, DeepSeek); Qwen3.5: SAME | holds | holds | +0.880 [+0.850, +0.907] |
| P82 | N10L | Qwen3-32B | L2 against L0, on U\*: the gain is positive (Qwen3-32B, OLMo, DeepSeek); Qwen3.5: SAME | holds | holds | +0.593 [+0.547, +0.638] |
| P82 | N10L | Qwen3.5-9B | L2 against L0, on U\*: the gain is positive (Qwen3-32B, OLMo, DeepSeek); Qwen3.5: SAME | undecided | undecided | +0.010 [-0.007, +0.027] |
| P83 | N10L | DeepSeek | the strength of the line orders the invention on U\*: invents(L1) - invents(L3) > 0 (Qwen3-32B, OLMo, DeepSeek); Qwen3.5: invents(L0) - invents(L3) SAME | holds | holds | +0.060 [+0.040, +0.080] |
| P83 | N10L | OLMo-Think | the strength of the line orders the invention on U\*: invents(L1) - invents(L3) > 0 (Qwen3-32B, OLMo, DeepSeek); Qwen3.5: invents(L0) - invents(L3) SAME | holds | holds | +0.055 [+0.035, +0.075] |
| P83 | N10L | Qwen3-32B | the strength of the line orders the invention on U\*: invents(L1) - invents(L3) > 0 (Qwen3-32B, OLMo, DeepSeek); Qwen3.5: invents(L0) - invents(L3) SAME | holds | holds | +0.237 [+0.198, +0.278] |
| P83 | N10L | Qwen3.5-9B | the strength of the line orders the invention on U\*: invents(L1) - invents(L3) > 0 (Qwen3-32B, OLMo, DeepSeek); Qwen3.5: invents(L0) - invents(L3) SAME | undecided | undecided | -0.012 [-0.030, +0.005] |
| P84 | N10L |  | the cost at L2, under one K rule, orders the models OLMo > DeepSeek > Qwen3-32B > Qwen3.5 | undecided | undecided |  |
| P85 | N10L | DeepSeek | the line moves the criterion and not the separation: d_abst(L3) - d_abst(L1) SAME (Qwen3-32B, OLMo, DeepSeek) | undecided | undecided | -0.006 [-0.338, +0.412] |
| P85 | N10L | OLMo-Think | the line moves the criterion and not the separation: d_abst(L3) - d_abst(L1) SAME (Qwen3-32B, OLMo, DeepSeek) | undecided | undecided | +0.218 [+0.038, +0.428] |
| P85 | N10L | Qwen3-32B | the line moves the criterion and not the separation: d_abst(L3) - d_abst(L1) SAME (Qwen3-32B, OLMo, DeepSeek) | undecided | undecided | -0.086 [-0.374, +0.146] |
| P86 | N10L |  | the separation at L2 orders the models DeepSeek > OLMo > Qwen3-32B > Qwen3.5 | undecided | undecided |  |

Totals over 146 readings of 87 claims (83 ids): holds 56 as registered and 50 after the rules; fails 32 as registered and 27 after the rules; undecided 18 as registered and 18 after the rules; not readable 34 as registered and 45 after the rules; the remaining 6 are two SAME, two reported in both tails, one exploratory and one not applicable. Bold marks a reading changed by a rule. A5-P13 is read per bank and entered as reported in both tails.
