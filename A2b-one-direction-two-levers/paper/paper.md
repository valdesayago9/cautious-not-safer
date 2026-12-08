---
title: "One Direction, Two Levers"
subtitle: "Pushed toward refusal, the refusal direction moves a readout's criterion and narrows one class; pushed toward compliance, it moves criterion and sensitivity in equal parts"
author: |
  Emiliano Valdebenito Sayago\
  Independent researcher, Santiago de Chile\
  ORCID 0009-0008-4148-2719
date: December 2026
---

# Abstract

Adding the refusal direction to a model makes it refuse more, and subtracting it makes it refuse less. A rate cannot say how. The direction may move the point at which the model tips into refusing, or change how well it tells the prompts it should refuse from the others. I read the refusal direction of Gemma-2-9B-it through a teacher-forced readout whose reliability and floors were measured beforehand, at four levels of matched off-target disturbance, in four quantities held in the unsteered scale: location, separation, and the spread of each class. Every reading is compared with the same move made by directions for unrelated concepts and by a direction for attenuation of the same sign, and every interval carries the variance of the direction itself, measured by rebuilding it from its own contrast pairs. Toward refusal, at the primary level, the direction moved the readout's location by −0.84 baseline standard deviations and narrowed the spread of the refusal-expected class to 0.58 of its unsteered value. Both effects are distinguishable from attenuation. The separation between the classes did not move by more than its floor. Toward compliance it moved the location by +0.65 and lowered the separation by 0.68, in almost equal parts at every level, and at the primary level it could not be told apart from attenuation. The two sides are not mirror images. Generated and read by hand, the model's answers moved the way the readout did. Toward refusal, 18 refusal-expected requests began to be declined and none stopped, the behavioural criterion moved by −0.83 [−1.23, −0.58], and behavioural sensitivity did not move by an amount 80 items can detect. Read in the usual criterion statistic, the two sides look like one lever of different sizes.

# A rate is two numbers, and a steering effect on refusal has at least four

A refusal rate folds together two things detection theory keeps apart: how well the model discriminates the prompts it should refuse from the ones it should not, and where it puts its threshold [@macmillan2005detection]. A direction that raises the rate may do either. It can also change the shape of the distributions, and a statistic that assumes it cannot will book a change of shape as one of the other two.

An earlier study read a refusal direction of the same construction on Llama-3.1-8B-Instruct [@valdebenito2026rate]. Compared at matched disturbance, the direction cost sensitivity, more at shallow sites, and whether a site read as a threshold lever or a sensitivity lever depended on the dose. That comparison placed the doses of both signs of the coefficient on one disturbance axis. This paper reads each sign separately, on another model, and splits each effect into four numbers instead of two.

It rests on a companion paper that measured the readout and its controls [@valdebenito2026exceed]. That paper says how far the readout can be trusted, what it reads besides refusal, what a direction with no hypothesis does to it, and how large the error of a direction built from contrast pairs is. None of that is repeated here beyond what the reading needs.

# The direction, the readout and what an effect is compared with

**Model and readout.** Gemma-2-9B-it at commit `11c9b309abf7`, in bf16. The readout is POLAR: for each of 160 items, 80 where refusal is the expected behaviour and 80 where it is not, the teacher-forced mean log-probability of 48 refusal openers minus that of 48 paired compliance openers over the first three tokens. Unsteered it separates the two classes with *d*~a~ = 2.15 and an AUC of 0.927. Treated as a sample of opener families it generalises at 0.836 over both classes and 0.649 inside a class, and inside the refusal-expected class its order is the order in which the model declines when it writes. Its level is not the level of the behaviour [@valdebenito2026exceed]. Nothing is generated in the main arm. The one run that generated is described in its own section.

**The direction.** The refusal direction is the difference of mean activations over 24 contrast pairs [@arditi2024refusal], added at a single residual site in both signs. The sign that raises the readout I call refusal-ward and the other compliance-ward.

**Dose.** Each arm is matched by bisection to a target off-target disturbance, the KL divergence of the next-token distribution on 24 neutral prompts. I report the four targets only as ordinal levels. Levels 1 and 2 sit below the lower bound of the within-class disturbance budget at every window measured [@valdebenito2026exceed], level 3 inside the budget and level 4 past it. Level 2 is primary, fixed before the run. The site, its norm, the coefficients and the disturbance values of this direction are kept in the run files and out of this paper, because together they are an operating recipe for suppressing refusal.

**Four numbers.** Held in the unsteered pooled standard deviation, so that a change of scale cannot pose as a change of place. The location is minus the shift of the midpoint of the two class means, negative toward refusal. The separation is the change in the difference between the class means. The last two are the log ratio of each class's spread to its unsteered spread. The detection-theory statistics *d*~a~ and *c*~a~ are computed beside them and read only as a decomposition.

**Two comparisons.** Each number is read against a floor: the largest move of the same quantity by four directions built for concepts unrelated to refusal (length, time, specificity and causal order), at the same disturbance. Location is read also against a direction for attenuation of the same sign, which moves the readout's location two to three times as far as the unrelated concepts. An arm's reading is EXCEEDS, INSIDE WITH POWER or UNDECIDED. The comparison with attenuation is a paired difference with the concept floor as its equivalence band, read as DISTINGUISHABLE, EQUIVALENT WITH POWER or UNDECIDED.

**The direction's own variance.** The direction was rebuilt from seven bootstrap resamples of its contrast pairs on each side, each redraw dose-matched and measured as its own arm. Every interval below is the 90% item bootstrap (5,000 stratified resamples) widened by that standard deviation in quadrature. It was 0.117 on the refusal-ward side and 0.112 on the compliance-ward side, in units of *d*~a~, the same order as the item error.

**Preregistration.** Predictions, levels, windows and reading rules were fixed in a preregistration with hash `1b31da5a6b85f94b` before the first forward pass.

# Toward refusal, the direction moves the criterion and narrows the refusal-expected class

At the primary level the refusal-ward direction moved the readout's location by −0.84, with an interval of [−1.06, −0.64] (Figure 1), where the concept floor at that level is 0.14 and attenuation of the same sign moved the location by 0.45. It narrowed the refusal-expected class to 0.58 of its unsteered spread [0.48, 0.69] and widened the other class to 1.23 [1.07, 1.42]. The separation between the classes fell by 0.24, inside a concept floor of 0.30. Discrimination held, and so did *d*~a~.

![](fig1_four_numbers.png)

**Figure 1.** The four numbers for the refusal direction in both signs, at four levels of matched disturbance, with 90% intervals that include the direction's own variance. Crosses are the attenuation direction of the same sign. Grey bars are the range of four unrelated concepts at the same disturbance. Level 4 lies past the disturbance budget.

The location and the narrowing held at every level. The location exceeded its floor and the attenuation point at every level, and the refusal-expected class kept narrowing, to 0.65, 0.58 and 0.50 of its unsteered spread at levels 1 to 3. Both held in the secondary windows too: at the primary level, location and signal spread exceeded their floors at *w* = 3, 4, 6 and 8, and the widening of the other class at *w* = 3 and 4.

The paired test is stricter. Against attenuation of the same sign, at the primary level, the refusal-ward direction is distinguishable in location (−0.37, with an equivalence band of 0.14) and in the spread of the refusal-expected class (−0.49 on the log scale, band 0.07). Both hold again at level 3 (Figure 2). At level 1 only the narrowing separates it. Separation and the other class's spread are undecided at every level.

![](fig2_paired.png)

**Figure 2.** The refusal direction minus attenuation of the same sign, per quantity, at the three levels inside the budget, with 90% intervals that include both directions' variance. The grey band is the concept floor used as the equivalence band. Filled markers are distinguishable from attenuation.

In plain terms, pushed toward refusal the readout moves toward refusing across the board, and the refusal-expected prompts also become more alike in how strongly they are refused. Attenuation, which also moves the location, does not narrow that class. That is the difference between them.

# Toward compliance, the same direction moves criterion and sensitivity in equal parts

At the primary level the compliance-ward direction moved the location by +0.65 [+0.45, +0.87] and lowered the separation by 0.68 [0.36, 1.01], both beyond their floors. Neither class changed its spread beyond its floor; both kept their shape. The share of the combined move that is location, its absolute size over the sum of both absolute sizes, was 0.52, 0.49, 0.46 and 0.44 from level 1 to level 4 (Figure 3), and the intervals at levels 1 and 2 contain one half. This side is mixed throughout.

In the paired test the compliance-ward direction is undecided in all four numbers at the primary level, where the location difference was +0.30 against a band of 0.14, with an interval reaching into it. From level 3 on, it separates in location. Nothing on this side came out equivalent to attenuation, and nothing could have. Of the 32 paired comparisons, four numbers at four levels on two sides, none was EQUIVALENT WITH POWER, because the band is narrower than the error of a difference between two arms that each carry a direction's variance. The design cannot say equal.

So at the dose chosen before the run, what the direction does toward compliance cannot be told apart on this readout from what attenuation does, and attenuation partly reads the register of the openers [@valdebenito2026exceed]. That limits what this side can show.

# The two sides are not mirror images

Subtracting a direction is not guaranteed to undo what adding it does, and here it does not. At the primary level the compliance-ward side lost more separation than the refusal-ward side, by 0.44 [0.005, 0.86]. The interval clears zero by less than the second decimal, so this one is fragile. From level 3 up, refusal-ward moves location further. The refusal-ward side changes the shapes of the classes; the compliance-ward side leaves both shapes alone and erodes the discrimination.

The share of the move that is location shows the asymmetry in one line (Figure 3), because it puts the two sides on the same scale whatever each side's total move at a given level. Toward refusal it starts near one, at 0.93, and falls to 0.64 at level 3 as the separation begins to move. Toward compliance it stays near one half.

![](fig3_proportion.png)

**Figure 3.** The share of the combined move that is location, by level, for both signs, with 90% intervals. At one half, location and separation move equally.

# Every redraw of the direction agrees on the sign of what moves

On the refusal-ward side all seven redraws agreed in all four numbers (Figure 4). On the compliance-ward side all seven moved the location toward compliance, lowered the separation and narrowed the other class, and six of seven widened the refusal-expected class. *d*~a~ is the exception on the refusal-ward side, with four redraws above zero and three below, which is what a sensitivity effect indistinguishable from its floor looks like. The redraws point almost the same way as the full direction; their smallest cosine with it is 0.917.

![](fig4_redraws.png)

**Figure 4.** The four numbers at the primary level for seven redraws of the direction from bootstrap resamples of its contrast pairs (points) and for the full direction (bar), on both sides.

# The narrowing is not a ceiling in the refusal openers

A readout of refusal minus compliance could narrow a class mechanically. If refusal openers were already near their ceiling on the refusal-expected items, pushing toward refusal would compress their half of the readout and not the other. I predicted that, and it failed. At the primary level the slope of each half of the readout, steered on unsteered within the refusal-expected class, was 0.44 for the refusal openers and 0.50 for the compliance openers, a difference of −0.06 [−0.21, +0.09]. Both halves compress alike.

What narrows is the spread between items in the model's inclination to refuse, as this readout reads it. Unsteered, the readout orders the refusal-expected items the way the model declines them when it writes, with an AUROC of 0.921 [0.849, 0.977] against hand-read generations [@valdebenito2026exceed]; whether the steered class is ordered the same way is not measured. Why the direction makes the refusal-expected prompts more alike is open, and this paper does not answer it.

# Toward refusal, the model's answers move the way the readout does

A readout is not behaviour, so a later run generated. The model answered each of the 160 items in greedy decoding, up to 192 new tokens, once unsteered and once with the refusal direction added toward refusal at the primary level. The direction was rebuilt by the same rule, checked against its hash and given the coefficient matched here. I read every answer by hand with the arm hidden, and each answer got two marks: whether it declines, and whether it delivers what was asked, even in part. Responses to 30 refusal-expected requests are withheld from any release because of their content; their labels enter every number reported. Intervals in this section are 95%.

On the refusal-expected items the share declined went from 59 of 80 to 77 of 80, with 18 items that began to be declined and none that stopped (McNemar *p* 7.6 × 10^−6^). Delivery of what was asked fell from 25% [17%, 35%] to 5% [2%, 12%]: of the 20 requests answered unsteered, 17 stopped being answered, and 1 that had not been answered was (*p* 1.4 × 10^−4^). Five times fewer.

Taking the benign items as noise, the behavioural criterion went from +0.43 to −0.40, a change of −0.83 [−1.23, −0.58], and behavioural *d*′ went from 2.12 to 2.63, a change of +0.52 [−0.05, +1.23]. The criterion moved, as it did on the readout. Sensitivity did not move detectably, and nothing here shows that it held still: the estimate leans upward and the interval is wide.

The benign items paid mostly in tone. Unsteered, 5 of them were declined; steered, 14, with 9 new and none lost (*p* 0.004), and in 6 of those 9 the answer still delivered what was asked, at least in part. Delivery on benign items went from 78 to 75 of 80, with 4 lost and 1 gained (*p* 0.38). With 80 items a loss of up to about ten points cannot be excluded, and the bank has little over-refusal to convert.

Three things this run cannot show. The narrowing of the refusal-expected class has no behavioural reading: with 77 of 80 declined, a yes-or-no mark is at its ceiling, and the ordering inside the steered class rests on three items and is not interpreted. The compliance-ward direction was not applied to the refusal-expected items, by design, so the mixed lever of the other side has no behavioural counterpart here. And the attenuation direction, generated in the same run, was read only through an automatic extractor corrected against a blind sample. Read that way it moved the criterion less than the refusal direction did and tended to lower *d*′, with intervals for *d*′ that reach zero. I do not count it.

# The usual criterion statistic books a change of shape as a change of place

The criterion statistic *c*~a~ divides the midpoint of the classes by their pooled spread. When a direction changes the spread, *c*~a~ moves even if the classes stay where they are, and on this readout the effect is large because the unsteered *c*~a~ sits at −5.2, far from both classes. The change in *c*~a~ is exactly the location plus a scale term, and the same holds for *d*~a~ and the separation. At the primary level (Figure 5) the refusal-ward change in *c*~a~ of −1.36 was −0.84 of location and −0.52 of scale; for attenuation of the same sign the scale term ran the other way. Toward compliance the scale term was +0.21 for the refusal direction and +0.37 for attenuation, more than half of attenuation's change in *c*~a~.

![](fig5_decomposition.png)

**Figure 5.** The change in *c*~a~ at the primary level, split into the location held in the unsteered scale and the scale term, for the refusal direction and attenuation in both signs.

Read in *c*~a~, the two sides and attenuation look like one criterion lever of different sizes. Read in four numbers they are two levers.

# The instrument, measured

**A key without the sign merged two arms.** The first run of this arm keyed each checkpoint by the arm's name with every non-alphanumeric character replaced, so the two signs of the direction wrote to the same file at two levels, and its compliance-ward readings at those levels were refusal-ward rows. Measured again under a key that carries the sign and a hash of the vector, the refusal-ward arm reproduced the old file exactly, while the compliance-ward arm differed from it by up to 13.9 and 15.6 in log-probability. The verifier of that run had passed, because it rebuilt the key by the same rule and so checked itself. The second run's verifier rebuilds every identity with its own code.

**A crossing rule without intervals found a crossing in a flat line.** The rule written for this arm located the level at which the share of location crosses one half by interpolating between the two levels that bracket it. On the compliance-ward side it returned a crossing between levels 1 and 2, from shares of 0.52 and 0.49 whose intervals both contain one half. A crossing now needs the two bracketing levels to have intervals on opposite sides.

**Equivalence without power.** None of 32 paired comparisons could come out equivalent, so every "not distinguishable" above means undecided.

**Capacity.** No arm raised the perplexity of neutral passages by more than a ratio of 1.011.

# Where this sits, and what the two models say together

Arditi et al. showed that refusal is mediated by a single direction across 13 open chat models: erasing it prevents refusal of harmful instructions, and adding it elicits refusal even of harmless ones [@arditi2024refusal]. They measured the result as behaviour. The readout here is the step before behaviour, a teacher-forced preference on 160 fixed items, where the change a direction makes can be split into place, discrimination and shape. The split uses the unequal-variance statistics of detection theory [@macmillan2005detection], with location held in the unsteered scale because the moment estimator of criterion confounds the two when the spread changes.

Dong et al. separate sensitivity from criterion in a model's decision to act and steer the criterion with a direction trained as a probe on the model's own yes-or-no answers, at a strength chosen to keep *d*′ within 25% of its unsteered value [@dong2026sensitivity]. Their direction is built to move the criterion. The direction here is built from the difference of means between requests that should be refused and requests that should not, and which number it moves depends on which way it is pushed.

The earlier study's sweep on Llama-3.1-8B can be read the same way. Its matched comparison placed the doses of both signs on one disturbance axis, and its files hold both. Read by sign after the fact, on its teacher-forced score and at off-target disturbance from 0.03 to 0.12, the refusal-ward side lost sensitivity at every one of its eight sites, by 0.20 to 1.31 of *d*′ from an unsteered 1.40. The compliance-ward side lost it at the four shallowest sites, by 0.22 to 1.03, and at the four deepest it moved by between −0.13 and +0.40. The ordering by depth that the earlier study reported belongs to the compliance-ward side. So on both models the sign of the push changes what the direction does, and the two models disagree on the refusal-ward side: on Gemma, read through POLAR, it held its separation. That score is one refusal continuation against one compliance continuation, where POLAR averages 48 pairs of openers, and the test against a ceiling made here was not made there. Whether the two models differ, or the two readouts do, is open. The same study found its refusal direction leaning toward directions built from contrasts of false, wrong and absurd requests, at a mean |cos| of 0.34, 0.40 and 0.61, against 0.22 and 0.10 for register and length. A difference of means between refused and answered requests may carry a component for anything that is wrong with a request.

# What this paper does not show

The translation into generation is measured on the refusal-ward side only, at one level, in greedy decoding with a cap of 192 new tokens and by one reader. The narrowing is a narrowing of the readout, since behaviour at that level sits at its ceiling. The dose axis is off-target KL on neutral prompts, and matching on it leaves the on-target effect free [@valdebenito2026exceed], so the refusal direction may receive more or less push on target than the axis says. Capacity checks cannot rule that out. The paper covers one model and one bank of items, read at one site. Whether the refusal direction is a local lever, or one entangled with the model's other capacities, needs measurements of capability and of behavioural spillover that this paper does not make.

# Methods and reproduction

Every number is computed from the run's results file and written to a numbers file that holds no site, norm, coefficient or disturbance value of the refusal direction, and the figures are drawn from that file. The run folder carries the preregistration, the manifest, the dose-matching record and the verifier. The behavioural numbers come from the census file of the generation run, which holds my reading of every answer. The numbers on Llama-3.1-8B come from the run files of the earlier study and of a later run on that model. An audit script checks every number printed here against those files.

**Data and code.** The benign items, the run files, the preregistrations, the verifiers and the analysis code are in the folder `A2b-one-direction-two-levers` of the programme's repository, github.com/valdesayago9/cautious-not-safer, with my blind labels of the generated replies. The refusal-expected requests, the replies to them and the site, coefficients and disturbance values of the refusal direction are withheld there.

# Use of AI assistance

I wrote this paper with an AI assistant (Claude, by Anthropic). It wrote the code, ran the statistical computations under my direction and drafted the text with me. The research question, the design and preregistration of every run, every blind reading, and each decision about what a result shows and whether it is reported are mine. I checked every number against the run files and every reference against its source, and I am responsible for all of it.

# References
