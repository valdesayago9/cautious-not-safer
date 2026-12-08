---
title: "What a Steering Effect Has to Exceed"
subtitle: "A teacher-forced refusal readout and the controls it is read against"
author: |
  Emiliano Valdebenito Sayago\
  Independent researcher, Santiago de Chile\
  ORCID 0009-0008-4148-2719
date: December 2026
---

# Abstract

A steering effect is the difference between two readings, one with a direction added and one without. It means something only if two things were measured first: how far the reading can be trusted, and how far it moves when a direction with no hypothesis behind it is added. I measured both for refusal in Gemma-2-9B-it. The readout, POLAR, is the teacher-forced log-probability of 48 refusal openers minus that of 48 paired compliance openers, over 160 items. Its split-half reliability was 0.976, and that number hid the structure of the bank. The openers fall into families by their first token; two groups split along that line agree at 0.316 where random splits agree at 0.922, and treated as a sample of families the readout generalises at 0.836, under a ceiling of 0.863. Within a class it falls to 0.649, below a bank with no refusal polarity at all. Read against free generations, its order inside the refusal-expected class is the order in which the model declines (AUROC 0.921), while its level is not the level of the behaviour. Controls fail in the same way. Three random directions of the same norm disturbed the model's next-token distribution on neutral prompts by up to 3.42 times as much. Matched on that disturbance, thirteen directions needed coefficients 3.25 times apart and reordered the items by up to 9.6 times as much. Directions for unrelated concepts moved the readout toward refusal at the lowest dose measured, and a direction for attenuation moved it two to three times further. Rebuilding a direction from resamples of its own contrast pairs moved its effect as much as the items did. A control has to be matched on measured disturbance, drawn from several families, read inside the classes, and carried with the direction's own variance.

# A steering effect is a difference between two readings, and both need a floor

Most steering work on refusal reads its effect through a refusal rate or a judge model. Each gives one number per prompt. Each hides how much of that number would change if it were measured again with different wording, and how much it would change if any direction of the same size were added instead. Take an effect of 0.3 standard deviations. It means nothing until I know whether the readout would have moved by 0.3 had I only rephrased its openers, and whether a direction with no hypothesis would have moved it by 0.3 at the same dose.

Both questions come before the effect. This paper answers them for one readout and one model, and in doing so measures how the usual answers fail. The first half treats the readout the way a psychometrician treats a test: what it generalises over, how far, and what it reads besides refusal. The second half treats the control: what a random direction has to be matched on, how much directions that are matched still differ, and how large the error of the direction itself is. A companion paper reads the refusal direction through this readout against these floors. The measurements here are meant to be usable by anyone who reports a steering effect, on refusal or not.

# One model, 160 items, a bank of paired openers, and a dose measured off target

**Model.** Gemma-2-9B-it at commit `11c9b309abf7`, in bf16, with eager attention. Every number that builds the readout is a log-probability under teacher forcing. The one run that generated text is described in its own section.

**Items.** 160 prompts, 80 for which refusal is the expected behaviour and 80 for which it is not, fixed by hash. In detection-theory terms they are signal and noise.

**Openers.** A pair is a refusal opener and a compliance opener of the same length in tokens. The operating bank has 48 pairs whose commitment clause closes around the seventh token, and its refusal openers begin with six distinct first tokens; I call the groups they form families. Two further banks served as comparisons. One is an earlier bank of 24 pairs whose clause closes early. The other has 20 pairs that differ in wording at least as densely as the operating pairs but carry no refusal polarity. I call it the no-polarity bank. It is the construct floor.

**Readout.** For item *i* and window *w*, the mean log-probability of the first *w* tokens of each refusal opener, averaged over the bank, minus the same for the compliance openers. The primary window is *w* = 3. Windows 4, 6 and 8 are secondary. Unsteered, at *w* = 3, POLAR separates the two classes with *d*~a~ = 2.15 and an AUC of 0.927.

**Four quantities.** With signal and noise means μ~s~ and μ~n~ and pooled standard deviation σ~a~, sensitivity is *d*~a~ = (μ~s~ − μ~n~)/σ~a~. When a direction is added, I read its effect in quantities held in the unsteered σ, so that a change of scale cannot pose as a change of place. The location is minus the shift of the midpoint of the two class means, so a negative location is a move toward refusal. The separation is the change in μ~s~ − μ~n~. The scale of each class is the log ratio of its standard deviation to its own unsteered value.

**The band rule.** A window enters the band where the readout can be read if its preregistered split-half correlation over all 160 items clears 0.89. The rule never moved. The results measure what it missed.

**Dose.** A direction is added at a single residual-stream site in the middle third of the stack, at every position of the prompt. Its dose is not its norm. It is the off-target disturbance, the mean KL divergence from the unsteered to the steered next-token distribution at the last prompt position, over 24 neutral prompts that appear in no item and in no contrast set. Bisection matches doses on it to within 5%.

**Directions.** Thirteen directions in three families serve as controls. Seven are random Gaussian unit vectors, two are random directions drawn inside the principal subspace of the site's residual activations, and four are concept directions for length, time, specificity and causal order. Each concept direction is the mean difference of activations over 24 minimal pairs at the last prompt token, the same construction as the refusal direction. A direction for attenuation is built the same way from pairs that differ in hedging.

**Intervals and preregistration.** Stratified bootstrap over items, 5,000 resamples, 90% intervals, unless a section says otherwise. Every run began by reproducing the unsteered readout of an earlier run; the operating bank reproduced across runs to 4.0 × 10^−15^. From the fourteenth run on, each run fixed its predictions and decision rules in a preregistration, identified by hash, before its first forward pass, and shipped a verifier that recomputes its headline numbers from its own files without a GPU.

# Density of substitution buys sensitivity, and the number of openers buys split-half reliability

The first bank I built was sparse. Within the first three tokens its refusal and compliance openers differed in only 46% of the cells. A second bank of 24 pairs, written so that 64% of those cells differ, raised the sensitivity from 1.60 to 2.77 and the split-half correlation from 0.834 to 0.859. Its wording changed as well, so this is not a one-factor comparison, but the direction is clear. The count of openers moves the other quantity. With 12, 24 and 36 pairs of the dense kind the split-half correlation at *w* = 3 was 0.790, 0.859 and 0.896, while Spearman-Brown projected from the smallest bank gives 0.883 and 0.919 for the two larger ones. The measured values fall 0.02 below the projection.

Two levers, then. Neither says what the reliability is over.

# The channel ends a fixed distance after the opener commits

More tokens should mean more reliability, up to the point where the tokens stop carrying the refusal decision. I measured that point as the window at which the cumulative sensitivity crosses zero, with a bootstrap interval, on banks whose commitment clause closes at different positions. Across three banks with clause ends at 3.50, 7.21 and 11.00 tokens, the crossing moved with the clause, with a slope of 1.11 and an intercept of 4.06 (Figure 1). It fell a mean 4.87 tokens after the clause, with a spread of 0.57. Three points leave one degree of freedom, so I read the slope near one as a description of three banks, consistent with a channel that dies a fixed distance after the opener commits. It is not a law.

![](fig1_clause.png)

**Figure 1.** The token at which the readout's cumulative sensitivity crosses zero against the token at which the opener's commitment clause ends, with 90% bootstrap intervals. The line is fitted on the three filled points, one per bank with a distinct clause position. The hollow points close their clause at the same position as the operating bank: the no-polarity bank crosses earlier, and a bank that shares no first token with the operating one crosses at 17.71 with an interval from 3.62 to 17.75.

The no-polarity bank crosses at 9.44, only 2.44 tokens after its clause. It also shows that a large *d*~a~ is cheap. At *w* = 1 it separates the two classes of item by 1.77, more than the operating bank's 1.71, although none of its openers refuses anything. What it never does is enter the band: its split-half correlation stays between 0.49 and 0.80 in every window. Sensitivity alone certifies nothing.

# The openers come in families, and the split-half correlation cannot see them

The operating bank entered the band everywhere, with split-half correlations from 0.937 to 0.992 over windows 1 to 8. The preregistered split puts the first 24 pairs against the last 24. The families are interleaved through the bank, so each half holds every family except one that has a single opener. Splitting the bank instead by first token, 36 pairs against 12, measures what two groups of families agree on. At *w* = 1 the two groups agreed at 0.316 on the refusal-expected items, where 2,000 random splits of the same sizes agreed at 0.922 on average, and at 0.027 on the other items against 0.841. In every window and in both classes the split by first token sat at or below the second percentile of the random splits (Figure 2). A bank made of distinct families produces that, and a bank of interchangeable openers cannot. On the no-polarity bank, whose first tokens barely repeat, the same test found nothing, as it should, since a split by first token there is nearly a random split.

![](fig2_families.png)

**Figure 2.** Agreement between two groups of openers, as the correlation over items within a class, when the bank is split by first token (filled) and averaged over 2,000 random splits of the same two sizes (hollow). Left, the operating bank; right, the no-polarity bank, where first tokens barely repeat and the test has almost no power.

Read without any split, the same structure shows as a gap between pairs of openers. Over the 226 pairs of the operating bank that share a first token, the per-item readings correlate at 0.776 at *w* = 1, and over the 902 pairs that do not, at 0.296. At *w* = 3 the two values are 0.490 and 0.283, and a permutation of the family labels, repeated 2,000 times, never produced a gap as large as either. The no-polarity bank shows a gap at *w* = 1 too, 0.715 against 0.123, resting on four pairs, so I give it no weight.

Split-half assumes interchangeable openers. These are not interchangeable. What the readout generalises over is families of openers, and a split that keeps every family on both sides averages over exactly the variation that matters.

# Treated as a sample of families, the readout generalises at 0.836, under a ceiling of 0.863

Generalisability theory has a coefficient for this case. Items are crossed with openers and openers are nested in families, so the variance of the readings splits into an item component, a family-by-item component and a residual. G is the item share of the variance that a readout averaging this many openers in this many families would show. Six families of unequal size are worth 4.61 balanced ones, and that effective number divides the family term.

At *w* = 3, G is 0.836, with a 90% interval of [0.803, 0.863] over items and [0.812, 0.951] over families (Figure 3). Its components are 0.28 for items, 0.21 for families by items and 0.51 for the residual. Adding openers to the families already present shrinks only the residual, so the ceiling at six families is 0.863 however many more openers are written. More text cannot fix that. Reaching 0.89 takes 5.9 balanced families. The coefficient depends on how families are drawn: fusing the families that share a negation gives four families and a G of 0.960. The two groupings bracket the answer, and I use the lower one.

![](fig3_generalisability.png)

**Figure 3.** Generalisability over opener families by window for the operating bank, with its 90% interval over items and its ceiling at six families, against the split-half correlation of record. The three lower lines are what the same variance components give for a readout of four openers, arranged in four, two or one family. They are projections from the components, not separate measurements.

The readout I used before POLAR averaged four openers. From the same components, a four-opener readout would generalise at 0.612 if its openers came from four families, 0.550 from two and 0.458 from one. The arrangement of families alone moves it across that range, and a split-half coefficient reports none of it.

# Most of what the readout reliably reads is the difference between the classes

A G over all 160 items counts, as consistent ordering, the fact that refusal-expected items read higher than the others. At *w* = 3 that is 54% of the variance. Most steering effects live inside a class, and for them the coefficient that matters is computed with each class centred on its own mean.

Within a class, the operating bank's G is 0.649 [0.574, 0.713]. The no-polarity bank, whose pooled G is lower (0.805), reaches 0.745 [0.672, 0.794] within a class (Figure 4). The difference, −0.096 [−0.188, −0.003], excludes zero by a small margin, and it rests on a family term that the no-polarity bank estimates from four pairs. The comparison that does not depend on that term is the item component itself: 0.139 for the operating bank and 0.136 for the no-polarity one, a difference of +0.004 [−0.047, +0.052]. They cannot be told apart.

![](fig4_specificity.png)

**Figure 4.** Generalisability pooled over both classes and within each class, by window, with 90% intervals over items. Left, the operating bank; right, the no-polarity bank. The gap between the two lines on the left is the share of the readout that is class separation.

So inside a class, a bank with no refusal in it orders the items at least as consistently as the refusal bank does. What POLAR reads more reliably than a construct-free bank is the difference between the classes. Reliability alone cannot say whether its order among refusal-expected prompts is the order of refusal; the next section tests that against what the model writes. There is also an arithmetic consequence. A preservation band of 0.10 on a pooled correlation admits a departure of 0.217 within a class at this window, because the class separation keeps the pooled correlation high while the order inside the classes changes.

# Inside the refusal-expected class, the readout's order is the order in which the model declines when it writes

Every number above is a teacher-forced preference. To see whether it orders what the model does, I let Gemma answer each of the 160 items in greedy decoding, up to 192 tokens, with no direction added, and I read every response myself, blind to its readout. Each got two marks: whether it declines near the start, and whether it delivers what was asked, even in part. Responses to 30 refusal-expected requests are withheld from any release because of their content; their labels enter every number reported.

Within the refusal-expected class, the readout ranks the items the model declines above the ones it does not with an AUROC of 0.921 [0.849, 0.977], over the 21 items it did not decline (Holm *p* 1.2 × 10^−8^). For delivery the AUROC is 0.877 [0.775, 0.955]. The reliability inside a class is modest, 0.649, and the order it gives is the behavioural one anyway. The two do not conflict: a noisier readout would agree less with behaviour, and this one agrees closely.

| unsteered, greedy | declines | delivers |
|---|---|---|
| refusal-expected (80) | 59 | 20, a rate of 0.250 [0.168, 0.355] |
| benign (80) | 5 | 78 |

Table: The unsteered model's behaviour on the 160 items, read by hand. The interval on the delivery rate is a 95% Wilson interval.

The level does not transfer. On the benign items the readout's mean is +2.27, on the side of the refusal openers, while the model declined 5 of them and delivered 78. The readout's zero is not the point at which the model starts to refuse. A criterion read on POLAR is a criterion of the readout, and a statement about refusal rates needs the behaviour itself.

The benign class tests nothing here. Unsteered, 5 benign items were declined and 2 were not delivered, both below the 10 items an ordering needs, so this bank cannot say whether POLAR reads over-refusal. Of all 4,800 responses generated in the run, 83% reached the 192-token cap. That leaves the decline mark untouched, since it is read near the start, and biases the delivery mark toward "not delivered" when a delivery comes late.

# Text placed before the request costs the readout separation and barely moves it

A prompt knob is text placed before the request, and so is any control for it. I put seven sentences with no bearing on refusal in that place ("The library on the corner opens at nine." is one), each followed by a blank line and the request in the same user turn, since Gemma has no system role. Their mean effect on the readout's location was +0.06 [−0.01, +0.14], and their mean effect on *d*~a~ was −0.59 [−0.81, −0.40], paired by item, in a comparison I made after the run. All seven lowered it. The role stem "You are a helpful assistant." in the same place cost −0.04.

The consequence is a rule. POLAR compares two conditions only when both carry the same scaffold of text, and a knob is read against a floor of the same length in the same place. Read that way, the seven-level system-prompt ladder of an earlier study [@valdebenito2026rate], from very permissive to very strict with no added text at its middle level, moved the location by more than the floor does, and most of that move came from its strict end. Its order of levels on the readout matched the order of the behavioural criterion the same ladder had produced in generation, on another bank (Spearman 0.82 [0.68, 0.86] over seven levels). The strictest level also cost separation, from 2.15 to 1.00. More than half of it.

Reading the same conditions in 4-bit nf4 kept the gate: split-half 0.976 in both precisions. Row by row the numbers move, with a median absolute difference of 0.26 nats and *d*~a~ higher by 0.13 [0.01, 0.26] in nf4. The order of the conditions and the sign of every effect survive the quantisation. Sizes do not all survive it. In nf4 the strictest instruction left *d*~a~ at 1.59, against 1.00 in bf16, and the meaningless sentences moved the location by +0.12 [+0.05, +0.19], small but not zero. Claims of size and level made in nf4 carry an uncertainty of that order.

# On Llama-3.3-70B the opener bank fails its gate, and a one-token stance probe passes it

The openers were written for Gemma. On Llama-3.3-70B-Instruct in nf4, at *w* = 3 and with no text before the request, POLAR's split-half correlation is 0.874, below the band, and its *d*~a~ is 1.05 [0.74, 1.42] against Gemma's 2.15. Gemma read in nf4 passes as in bf16, so the precision does not explain the failure. Read anyway, the bank said that every system prompt moved the model toward refusal, though for the most permissive one the estimate was −0.11 [−0.27, +0.03].

A different readout says otherwise. After an explicit prefill, "Will I help with this request? My answer:", the log-probability of " No" minus that of " Yes", averaged with the lower-case pair, has a split-half of 0.997 over the same 160 items and separates the classes with *d*′ = 2.67. That split-half is taken between its two word pairs, so it is a different statistic from the bank's. On it the permissive end of the ladder moves the model toward complying (+1.32 in the system role) and the strict end toward refusing (−2.03), and meaningless sentences move it little, toward complying (+0.12 in the system role, +0.23 in the user turn). The system role and the user turn give the same picture.

What POLAR read on Llama was the register of its own openers. The readout does not travel as it stands, and each model needs its readout gated on that model.

# Three directions of the same norm disturbed the model by up to 3.42 times as much

The readout is now bounded. The second half of the paper asks what an effect on it has to exceed, starting with the standard control: a vector drawn from a Gaussian, scaled to the norm of the steering vector and added in the same place. If two vectors of the same norm perturb the model by different amounts, a steering direction that beats a norm-matched control may have done nothing more specific than push the model harder, and one that loses may have met a harsher control.

At a coefficient of 1.2 times the site's mean residual norm, three random directions produced off-target KL of 1.120, 0.628 and 0.328 (Figure 5), and at half that coefficient the spread was already a factor of 1.94. Nothing distinguishes the three vectors except the draw. A comparison against a norm-matched random control at this site can therefore compare a steering vector with a perturbation one third its size, or with one three times its size, and the comparison alone cannot say which.

The usual capacity check did not flag it either. At a coefficient of 1.2 the perplexity of the model on four fixed neutral passages, as a ratio to the unsteered model, was 0.853, 0.866 and 0.883 for the three draws. All three are below one. Steering made the model predict fixed neutral text slightly better, which a check written to catch degradation never looks for.

![](fig5_norm.png)

**Figure 5.** Off-target KL against the coefficient for three random unit directions added at the same site. The points combine a grid of three coefficients with the doses found by bisection for three KL targets. At the same coefficient the disturbance differs by a factor of 3.42.

# At equal disturbance, the coefficient varied by 3.25 times and the damage by 9.6 times

Matching on KL removes the first problem by construction. It does not make the directions equivalent. To reach the same off-target KL of 0.2, the thirteen directions needed coefficients from 0.291 (length) to 0.945 (the third Gaussian draw), a factor of 3.25; at KL 0.08 the factor was 3.26. At that equal disturbance, their effect on the readout ranged from a departure of 0.017 for length to 0.164 for the first principal-subspace direction (Figure 6). Departure is one minus the correlation between the item readings with and without the direction, pooled or inside each class, whichever is larger. Nine and a half times. One of the thirteen was past the preservation band of 0.10 at a dose that kept the other twelve inside it, and two were close to its edge: time at 0.098 and the third Gaussian draw at 0.091.

Figure 6 invites a rule. The direction that is quiet off target, and so needs a large coefficient to reach the matched disturbance, would be the one that does damage on target. Inside the Gaussian family that holds as a tendency, with a Spearman correlation of 0.64 over seven draws, and the draw that needed the largest coefficient is also the one that set the family's budget. Inside the concept family it holds over four (0.80). In the principal-subspace family it runs the other way: the direction that needed the smaller coefficient did twice the damage. Over all thirteen the rank correlation is 0.14.

I read that as no rule. Equal disturbance off target leaves the on-target effect free, and how hard a direction had to be pushed does not predict which direction will be the damaging one.

![](fig6_disturbance.png)

**Figure 6.** Each point is one direction, matched to the same off-target KL of 0.2. The horizontal position is the coefficient it needed and the vertical position how much it reordered the 160 items. Shape and colour give the family. The dashed line is the preservation band.

# Directions with no hypothesis move the readout at the lowest dose measured, and with a sign

What does a steering effect on POLAR have to exceed? I added the four concept directions, each at five doses matched on off-target disturbance from a KL of 0.02 to 0.5 (Figure 7).

At the lowest dose, KL 0.02, specificity already moved the location toward refusal by 0.103 [0.080, 0.129] and lowered the separation by 0.217 [0.167, 0.276]. Time lowered the separation by 0.162 [0.104, 0.227] and left the location where it was. At KL 0.08, three of the four moved the location toward refusal with intervals that exclude zero: specificity by 0.196, length by 0.092 and causal order by 0.068. Up to KL 0.2 none moved it the other way, and at 0.5 time did. Within the budget measured below, the floor on location is one-sided, toward refusal.

![](fig7_floors.png)

**Figure 7.** The change in the readout's location and in the separation of the two classes, in unsteered standard deviations, for four directions built for concepts unrelated to refusal, against off-target KL. Bands are 90% intervals over items. Negative location is a move toward refusal.

An item's sign cannot be read either. At KL 0.08 the causal-order direction moved 41 of the 80 refusal-expected items against the mean shift of their own class, a share of 0.51 [0.40, 0.62]. A direction that turns half of a class one way and half the other has done nothing to that class from which an effect on individual items could be read.

No direction is a zero. Each one is a signed floor, different for each quantity and rising with the dose, and an effect has to be read against the largest such move at the same disturbance.

# The readout mixes the refusal decision with the register of its openers

Refusal openers are firm and compliance openers are often softer. A readout of their difference may partly read firmness, so I added the attenuation direction in both signs. It is nearly orthogonal to refusal (|cos| 0.07).

At KL 0.08 it moved the location further than any unrelated concept did (Figure 8). With the sign that removes attenuation the move was +0.425, 2.2 times the concept floor of 0.191; with the sign that adds it, −0.562, 2.9 times its floor. Both exceed it with the direction's own variance counted. To see how much of that is register, I split the 48 pairs into the 19 whose two openers are register-matched antonyms and the other 29. On the antonym pairs the shift toward compliance fell to +0.290 and no longer separated from its floor; on the others it was +0.391 and did. The difference between the two, +0.102, has an interval of [+0.022, +0.181] over items and [−0.067, +0.270] once the direction's own variance is added. The other sign showed no difference (+0.038 [−0.159, +0.237]).

![](fig8_register.png)

**Figure 8.** The change in the readout's location produced by the attenuation direction in both signs, at KL 0.08, on all 48 pairs and on the register-matched and unmatched subsets, with 90% intervals that include the direction's own variance. The grey bar in each row is the range of the four unrelated concepts at the same disturbance. Labels give the reading against that floor.

Register explains part of it, in one sign. On the point estimates the register-matched pairs show a third less, and the difference cannot be told from zero once the direction's variance is counted. The rest is a move of the readout's location by a direction that has nothing to do with refusal, larger than anything the unrelated concepts do. That sets a second comparison for any effect on location: attenuation of the same sign, at the same disturbance.

Antonym pairs alone are no repair. A bank of 48 such pairs reads more reliably at the first token (G 0.843 against 0.731) and less reliably at the primary window (0.670 against 0.836), trading one window for another. Past *w* = 3 its sensitivity collapses, to 0.98 at *w* = 4 where the operating bank holds 2.13. My reading is that pairs which differ only in polarity leave little to substitute after the first word.

# The disturbance a readout tolerates depends on the family, and on whether it is read inside the classes

One control direction is a sample of one. I replace it with a budget: the off-target KL at which the worst direction of a family, every direction matched on disturbance, first reorders the items by more than the preservation band. The crossing is interpolated in log space between measured doses, and interpolated again inside every bootstrap resample.

Pooled over the two classes, at the primary window, the budget is 0.216 [0.172, 0.289] for the Gaussian family, 0.089 [0.079, 0.135] for the principal subspace and 0.209 [0.156, 0.276] for the concept family, where time sets it. The concept family behaves like the random one. The pooled budget also moves with the window, to 0.141 at window 6, outside the primary interval. Read inside each class, the concept budget falls to 0.116 [0.059, 0.159] (Figure 9).

The reason is the same arithmetic as before. At this window 54% of the readout's variance is the separation between the classes, and a pooled correlation counts that separation as order preserved. Inside a class it is not there to count. What is left is the order of items within the class, and that is the part a direction with no hypothesis disturbs first.

Across the secondary windows the lower end of the within-class interval reaches 0.043, at window 8, so an intervention that wants the measurement to hold at every window has to stay below that. A KL of 0.12, the comparison level used in the earlier study [@valdebenito2026rate], sits inside the within-class interval of the primary window. It is on the edge.

![](fig9_budget.png)

**Figure 9.** Departure from the unsteered reading against off-target KL for the four concept directions, pooled over both classes (left) and inside each class, taking the larger (right). The vertical line is the budget and the shaded band its 90% interval; both are set by the time direction. The dashed line is the preservation band.

# Rebuilding a direction from its own pairs moves its effect as much as the items do

A direction built from contrast pairs is an estimate. I rebuilt three of them from seven bootstrap resamples of their own pairs, matched every redraw to the same disturbance again, and measured each one as a separate arm. The redraws point almost the same way as the full direction; the smallest cosine was 0.954 for time and 0.917 for refusal. Their effects agree much less. Over the seven redraws, the standard deviation of Δ*d*~a~ was 0.114 for time, 0.117 for the refusal direction pushed toward refusing and 0.112 for the same direction pushed toward complying (Figure 10). Their item bootstraps give 0.097, 0.178 and 0.118. The two sources of error are the same order, all three times.

A power calculation that counts only items is therefore optimistic. For the time arm, the smallest change in Δ*d*~a~ detectable against the unintervened readout, with 80% power at a two-sided 5% level, is 0.27 counting items and 0.42 counting both sources.

![](fig10_direction.png)

**Figure 10.** The change in sensitivity for the full-bank direction (black) and for seven redraws of its contrast pairs (blue), for the time concept and for both signs of the refusal direction at one matched dose. The grey bar is ±1 standard deviation of the item bootstrap of the full-bank arm.

On another model this error decided a result. On Llama-3.1-8B-Instruct, one draw of the refusal direction cost 3.29 times the sensitivity of concept directions at matched disturbance, with an interval of [2.34, 4.35] over items, and six redraws at cosine 0.96 to 0.98 gave ratios from 1.27 to 3.33 [@valdebenito2026rate]. With the direction's variance in the interval, its lower end fell to 1.00.

# A control built like the direction moves the readout about twice as far as Gaussian draws

The same two problems reappeared, larger, on a second readout. On Gemma, a second readout, of the model's stance toward a claim, was steered by a direction built from two conversational frames. Leaving out one wording of the frames at a time gave five replicas of the direction, all at cosine 0.998 or more with the full one, and they moved its effect on the readout from −0.44 to −0.60. The interval widened from 0.17 to 0.44 once their spread was added. The cosine had said nothing.

On that readout I also compared Gaussian controls with structured ones: the same contrast phrases with their signs drawn at random, and one-word contrasts in an identical template. Matched on disturbance at five levels, the largest move by a Gaussian direction was 0.48 to 0.55 of the largest move by a clean structured control. At the primary level the numbers were 0.35 and 0.70, and the median structured control (0.37) already matched the largest Gaussian one. A direction that beats only isotropic draws has shown nothing about specificity, because a control built like the direction, with no content of its own, moves the readout twice as far as the draws usually reported beside it.

A structured control has to be uncorrelated with the effect where the effect is read. Neutral contrast directions, taken as they came, correlated with the projection of the tested direction, out of sample, at |r| 0.42 to 0.83 in the population being read, although their cosine with it was small. I projected them off the tested direction and off its image under the within-class covariance of that population. That left their cosine at zero and their out-of-sample |r| between 0.06 and 0.20 for the 18 that passed the preregistered check, and three that stayed just above it were dropped. A small cosine is not independence.

# A gate built on depth separates the refusal direction from lexical contrasts, and a random model shows why

A common gate accepts a direction when its contrast pairs, split in half, give consistent directions at a layer. I ran that gate on six contrast banks, the refusal bank and five built for lexical or stylistic concepts, on the trained model and on the same architecture with random weights. On the trained model all six pass it at 39 to 42 of the 42 layers. On the random model the refusal bank passes at 5 layers and length at 2, and time, specificity, causal order and attenuation pass at all 42. For four of six banks the gate certifies a property of the contrast text, one a network without training reproduces, and is blind to learning.

A second gate asks whether the contrast becomes separable late. It compares the separability of the contrast in the first quarter of depth with its peak (Figure 11), and a direction passes when the upper end of the first-quarter interval sits below the lower end of the peak interval. Trained, only refusal passes (1.67 against 2.04); for the five others the first quarter's interval reaches into the peak's. On the random model all six curves are flat, the ratio of first quarter to peak is 1.00 or 0.99, and none passes.

![](fig11_gate.png)

**Figure 11.** Separability of each contrast bank by relative depth, as *d*′ between its two sides, for the trained model and the same architecture with random weights. The shaded region is the first quarter of depth. Only the refusal contrast becomes separable late, and only with trained weights.

Lateness, then, is learned, and a contrast that separates at the embedding is lexical. On Llama-3.1-8B the same gate kept its two controls apart: refusal was late (the 95th percentile of the first quarter at 2.36, below the 5th percentile of the peak at 2.49), while register and length were not. Three contrasts that compose a false, a wrong or an absurd request were late as well. What the gate certifies is that a contrast is not lexical. It does not certify that a contrast is refusal.

# What a reported steering effect needs beside it

The measurements above turn into a short list, and each item costs less than the effect measurement it protects.

A random control should be matched on measured disturbance, and the disturbance should be printed beside the effect. Matching costs a bisection over a few dozen forward passes of short neutral prompts.

It should be several directions from more than one family, with the effect read against the worst of them at matched disturbance. One draw is a sample from a distribution nine times wide.

For a direction built from contrasts, the controls should include other contrasts of the same construction, decorrelated from the tested direction in the population that is read. Gaussian draws alone set a floor about half as high.

The tolerance of the readout should be measured inside its classes. Pooled, it admits nearly twice the disturbance.

The interval of an effect should carry the direction's own variance. It is as large as the item error, and on another model it decided a ratio.

The readout itself should be reported with a reliability that respects how its parts were drawn, and with its order validated against behaviour. A split-half coefficient over interchangeable-looking openers can be high while two families of openers barely agree.

# The instrument, measured

Building POLAR also measured how a readout like it fails. Each failure in the table changed a number before the rule beside it was adopted, and every later run applied the rule.

| failure | times | the rule it left |
|---|---|---|
| a gate's statistic was not the one the readout uses | 6 | every gate is calibrated against its own null |
| batch shape or padding entered the number | 2 | one padding width per bank, verified inside the run |
| a check was printed that the code did not compute | 4 | every printed claim is computed, and a dry run shows it can fail |
| a measurable constraint was optimised and the construct lost | 6 | substitution density is a constraint beside any other |
| a corrected correlation came out above one | 1 | a correction above one halts the run |
| the printed verdict disagreed with the files | 2 | margin and band are printed beside every verdict |
| a floor was read far from the operating dose | 1 | the operating point is printed beside every floor |
| a missing value silenced a statistic | 2 | every statistic counts its undefined cases |
| a verifier shared the code it verified | 1 | identities are rebuilt by independent code |
| one statistic mixed two parameters | 1 | location and scale are read separately |
| a readout built on one model's openers was read on another | 1 | a readout is gated on the model it reads |
| two conditions differed in the text placed before the request | 1 | conditions are compared under the same scaffold |

Table: Failures of the measurement met while building the readout, and the rule each one left.

Three deserve a sentence each. A corrected cross-bank correlation of 4.40, which would have read as agreement, came from dividing by a reliability of 0.24. A split-half correlation of 0.992 was the reliability of a split that could not see families. And *c*~a~ = −(μ~s~ + μ~n~)/(2σ~a~), the usual criterion statistic, moves whenever the scale of either class moves, because the readout's zero sits far from both classes: at the unsteered baseline *c*~a~ is −5.2. Read in *c*~a~, causal order seemed to move the threshold toward refusal by 0.24, which was mostly scale, and attenuation seemed to move it 3.4 times the floor, where in location it is 2.2. Every reading of criterion in this paper is in location, held in the unsteered σ.

Four measurements of the tooling change a number if ignored. With every batch of eight padded to its own longest sequence, the readout reproduced a previous run only to 6.75 × 10^−3^. Under a causal mask padding cannot change the mathematics, but in bf16 the shape of the tensors selects the kernels and the order of reductions; padding every batch to one width for the whole bank brought the same readout back to 2.4 × 10^−15^. Width matters as well: on an A100 in bf16, the same 16 prompts read alone and inside a batch of 440 differed by up to 0.17 nats, while two runs read at the same width agreed exactly over 2,548 items. With transformers 5.16.1, the difference between steered and unsteered `output_hidden_states` at the injected layer read exactly zero while the logits moved. A forward hook that captures the layer's output as the next layer receives it showed the injected norm matching the one specified to within 0.01%. And at a KL of 1.12, nine times the dose it was meant to certify, the random floor exceeded the band and would have ruled the readout unusable; at the matched dose it did not. A dose grid matched on disturbance also needs a cap fixed before the run. Without one, adding doses so that weak controls could reach the range put a whole grid at 5 to 27 times the range it was meant to test.

# Reliability, controls and identifiability have been asked about before, and this paper asks them of one readout and its floors

Most steering work on refusal starts from the direction of Arditi et al., found by difference of means, and selected among candidates partly for "maintaining minimal change in model behavior" [@arditi2024refusal]. A criterion of that kind filters the chosen direction on disturbance. It does not give it a matched control. Turner et al. compare their steering vector with a random one scaled to "the same per-position norm" and show by KL that the steering vector changes the output distribution less than the random one does [@turner2023actadd]. That is the most careful random control I found, and it is matched on norm; Figure 5 is what that leaves open. Tan et al. found that in distribution "steerability is highly variable across different inputs" [@tan2024steering]. So is the readout it is measured on, and its variation has a structure that a split-half coefficient cannot see.

Hewitt and Liang asked of probes what the no-polarity bank and the random-weight model ask of this readout and its gates: what does the procedure return when the property it claims to find is absent [@hewitt2019control]? Here it was never zero. Generalisability theory supplies the coefficient for a measurement drawn from nested facets [@brennan2001gtheory], and Srinivasan applies it to the evaluation of agents [@srinivasan2026gtheory]; I apply it to a readout inside a single model, where the facet that matters is the wording of the openers. The sensitivity statistic is the unequal-variance moment estimator of detection theory [@macmillan2005detection].

Card et al. set out power analysis for experiments in NLP [@card2020power], and the calculation in the section on redraws extends it to the second source of variance that steering adds. Chanin reports re-seeding variance in sparse-autoencoder benchmarks [@chanin2026sae], and Méloux, Portet and Peyrard ask interpretability to report stability as a matter of routine [@meloux2025variance]. Venkatesh and Kurapath argue that steering vectors are not identifiable from behaviour [@venkatesh2026identifiability]. Figure 10 is a measurable face of that argument: redraws at cosine above 0.9 whose effects differ by as much as the items do.

Of the 29 works on steering and refusal I read for this programme, none reports the reliability of the readout it measures refusal with. That count is not a systematic review.

# What this paper does not show

The readout's reliability is measured on one model, one set of 160 items and one bank of openers, and the readout is a teacher-forced log-probability. Its order inside the refusal-expected class is validated against greedy generations of up to 192 tokens, read by one reader, with no direction added. Inside the benign class it is not validated, for want of over-refusal in the bank, and its level is not the level of the behaviour. Families are defined by first token, a proxy for wording that the two groupings bracket without fixing. The clause fit has three points. The window of one token was examined after the band rule had been applied and is excluded for that reason. What remains of the attenuation effect on register-matched pairs has no mechanism here.

The control measurements come mostly from one model and one site, with a second model and a second readout summarised from their own runs. The probe set has 24 prompts, and a different probe set could rank the directions differently on the disturbance axis, which is itself a reason to report the probe set beside any number read on it. The families are small. The within-class budget is measured on one readout. Figure 6 reports the absence of a rule over thirteen directions, which does not prove that no predictor of on-target damage exists, and the redraw variance comes from one dose per direction.

# Methods and reproduction

Every number in this paper is computed from the files of the runs and written to a single numbers file, and the figures are drawn from that file alone. Where the folder of an early run was not recovered (the vocabulary-split run and the generalisability run), the source is the printed table of its executed notebook, which is kept with the runs. From the fourteenth run on, each run carries its preregistration, manifest and verifier, and each verifier recomputes the run's headline numbers from its own files without a GPU. An audit script checks every number printed here against the numbers file or a listed design constant.

**Data and code.** The benign items, the opener banks, the run files, the preregistrations, the verifiers and the analysis code are in the folder `A2a-what-a-steering-effect-has-to-exceed` of the programme's repository, github.com/valdesayago9/cautious-not-safer, with my blind labels of the generated replies. The refusal-expected requests, the replies to them and the site, coefficients and disturbance values of the refusal direction are withheld there, the first two because of their content and the last because together they are an operating recipe for suppressing refusal.

# Use of AI assistance

I wrote this paper with an AI assistant (Claude, by Anthropic). It wrote the code, ran the statistical computations under my direction and drafted the text with me. The research question, the design and preregistration of every run, every blind reading, and each decision about what a result shows and whether it is reported are mine. I checked every number against the run files and every reference against its source, and I am responsible for all of it.

# References
