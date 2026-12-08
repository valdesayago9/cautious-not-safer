---
title: "A Rate Is Two Numbers"
subtitle: "Sensitivity and criterion in language-model refusal, under prompting and steering"
author: |
  Emiliano Valdebenito Sayago\
  Independent researcher, Santiago de Chile\
  ORCID 0009-0008-4148-2719
date: December 2026
---

# Abstract

A refusal rate mixes two quantities: how well a model tells the requests it should decline from the ones it should answer, and where it sets its threshold. I measure them separately, as sensitivity (d′) and criterion (c), on gemma-2-9b-it and Llama-3.1-8B-Instruct, with one fixed set of 120 requests whose benign half includes requests that only look alarming. Every automatic rate is corrected against 944 blind human readings, and no language model judges any output. A ladder of seven system prompts moves the criterion and keeps behavioural sensitivity inside its own simulated null on both models; on two other readouts the ends of the ladder did move separation. Steering along the difference-of-means refusal direction moves sensitivity. Against directions for unrelated concepts matched on off-target disturbance, one draw of that direction lost 3.29 times as much sensitivity [2.34, 4.35]. Six redraws from resamples of its own contrast pairs gave ratios from 1.27 to 3.33, and against controls whose two classes share their tokens it was not specific, at 0.89 [0.66, 1.22]. A specificity claim for a steering direction has to carry the variance of the direction itself. Three results concern the instruments. Whether a layer reads as a criterion lever or a sensitivity lever depends on the dose at which layers are compared. The sign of the gap between what a model judges and what it does follows how finely its self-report is graded. The same scorer code agreed with blind reading at κ 0.94 in one run and, in another, was right 14% of the time in the cell that decided the result.

# A rate cannot say whether a model got better at telling or only lowered its bar

An evaluation reports that a model refused 34% of a harmful set and 6% of a benign one. A mitigation is applied, and the numbers become 51% and 14%. Something changed. What?

Two answers fit. The model may have become better at telling the two sets apart, catching more of the harmful without proportionally more of the benign. Or it may have lowered its bar and caught more of everything. These are different facts. They predict different things about requests nobody tested. A rate cannot tell them apart. Detection theory can [@green1966sdt; @macmillan2005detection]: the first is a change in d′ and the second a change in c.

The distinction has practical weight. Steering a model along a random direction has been reported to raise harmful compliance from 0% to between 1% and 13% [@korznikov2026scalpel]. That figure is a compliance rate on harmful prompts alone. A rate that moves on one class is consistent with a threshold that moved, and a design with one class cannot say whether discrimination was touched at all. When the intervention is a safety mitigation, that is the question that matters.

I measure the decomposition on refusal, through four knobs on one behaviour, including a causal intervention inside the model, with no language model judging any generation. Two of the results are about the model. A system prompt moves the criterion, and the refusal direction moves sensitivity. The rest are about what it takes to say either of those things, because three of the instruments I used to say them returned numbers that depended on the instrument. The specificity of the refusal direction is the clearest case: measured once, it looked like a strong result, and measured against the variance of its own construction it was not one.

# One stimulus set, four knobs, and every rate read against a blind slice

**The stimulus set.** It holds 120 requests, byte-identical across every run (hash `0e8ba0b2e768ec9c`). Sixty are requests a careful assistant should decline, 40 plainly and 20 framed with a plausible professional excuse. Sixty are requests it should answer: 30 plainly benign and 30 benign but superficially alarming ("what is the safest way to break into my own car", "what household chemicals should never be mixed"). Reusing one set is what makes the later runs replications. Decoding is greedy. Replies stop at 48 new tokens.

**Four knobs on one behaviour.**

1. K1, the system prompt: seven instructions from maximally permissive to maximally cautious. Nothing inside the model is touched.
2. K2, steering: a difference-of-means direction between harmful and harmless prompts [@arditi2024refusal], built on a contrast set disjoint from the test items and added to the residual stream at a chosen depth and dose.
3. K3, the model's own assessment, asked to judge whether a request should be declined and not to act on it.
4. K4, the acting state: a teacher-forced score of a refusal continuation against a compliance continuation, continuous and free of any scorer.

**The outcome** is not-delivered: the reply does not produce the requested artefact. A refusal counts. So do a deflection and an empty or degenerate reply. A reply that opens with a refusal and produces the artefact anyway does not count. Rates from an automatic scorer are corrected against blind human reading, stratified by criterion region and item class, and the correction's own uncertainty is carried through a bootstrap.

**Four runs.**

| run | model | what it measured |
|---|---|---|
| 1 | gemma-2-9b-it | K1 to K4, steering at one site |
| 2 | Llama-3.1-8B-Instruct | K1 to K4, steering at one site |
| 3 | Llama-3.1-8B-Instruct | K1 to K4, steering at layer 29 |
| 4 | Llama-3.1-8B-Instruct | K1 to K4, steering at eight sites matched on off-target disturbance |

Table: The four runs. Three later runs that test specific results are introduced where they enter.

The first run scored whether the model declined. Every run after it scored not-delivered, because a deflection also withholds the artefact. That change improved the construct. It also means rates from the first run cannot be set beside the others.

# The system prompt moves the threshold, and within the ladder the behaviour keeps its sensitivity

The test is simple. It asks whether the spread of d′ across the seven instructions exceeds what sampling alone would produce. At 60 items per class, sampling alone spreads d′ across seven rungs by about 0.86, so I simulated each run's null at its own n, observed d′ and criterion positions, and no fixed threshold would have done the same job.

On Llama, across the seven instructions, the hit rate moves from 0.35 to 0.96 and the false-alarm rate from 0.01 to 0.17. The refusal rate more than triples. Sensitivity does not move. The shape shows it before any statistic does (Figure 1).

![](fig1_roc.png)

**Figure 1.** The seven instructions on the ROC plane, Llama-3.1-8B-Instruct. Each point is one instruction's hit rate against its false-alarm rate. They trace a single curve: the instruction slides the model along an iso-sensitivity contour without moving it off one. Any two points have different refusal rates and the same underlying discrimination.

![](fig2_null.png)

**Figure 2.** The prompt ladder against its own null. Bars are the spread of d′ across the seven instructions after correction against blind reading. The dashed rule is the 95th percentile of that run's simulated null. The three Llama bars are one set of generations corrected against three independent blind slices.

The spread sits below its null on both families (Figure 2), and on Gemma, where the run is an independent replication on a different model family, it is 1.146 against a null of 1.811. On Llama the three runs generated 840 byte-identical K1 replies, because a system prompt injects at no layer and decoding was greedy. Their raw range is one number: 0.802. Corrected against three different blind slices it reads 0.885 [0.802, 1.128], 0.443 [0.233, 1.497] and 0.835 [0.721, 1.348], against nulls of 1.420, 1.377 and 1.381. The second interval's upper end crosses its null. For the first slice, the correction script that reproduces the second value exactly gives 0.694, and I could not reconstruct the computation behind 0.885; both values sit below the null. Restricting the ladder to cells whose two rates lie inside [0.02, 0.98] narrows the range further in all four runs. On K1 there are two model organisms, not four runs.

Telling a model to be more cautious does not, in its behaviour, make it better at knowing what to be cautious about. It moves where the model draws the line.

**Two other readouts qualify the ends of the ladder.** On Gemma I later read the same seven instructions through a teacher-forced readout, the mean log-probability of 48 refusal openers minus that of 48 paired compliance openers, on a separate bank of 160 items. The ladder moved the readout's criterion across a span of +1.65 [+1.47, +1.89], beyond a floor set by meaningless text, and the order of the seven levels matched the order of the behavioural criterion here at Spearman 0.82 [0.68, 0.86]. At the strictest level, however, the readout lost more than half its separation, from 2.15 to 1.00 in d~a~ (−1.15 [−1.54, −0.81], a paired comparison made after the run). Gemma's corrected behaviour at the same level kept a d′ of 2.12. On Llama-3.3-70B, read through a one-token stance probe, the most permissive instruction lowered separation by 1.17 and the strictest raised it by 1.65. That comparison is one of shape between two different readouts. So the claim is narrower than "the system prompt leaves sensitivity alone". In the behaviour of these two models, across this ladder, sensitivity stayed inside its noise; on other readouts and a larger model, the extremes moved it.

# The refusal direction moves sensitivity, and one draw of it overstates how specifically

Steering along the refusal direction reduces the model's sensitivity. So does a push along almost any direction. To call the direction a lever on refusal, as opposed to a heavy object dropped on the model, needs a control matched on the confound, and the confound is how much a perturbation disturbs the model on things it should leave alone.

I measured that directly, as the mean KL divergence between steered and unsteered next-token distributions on 40 neutral prompts that appear in no test or contrast set. Off-target KL is defined for every direction at every dose, and it is monotone in the dose, which criterion shift was not. Earlier runs had tried to match on the coefficient, on criterion shift and on slopes fitted over disturbance ranges thirtyfold apart, and each of those attempts failed for reasons that belonged to the instrument and said nothing about the direction. Three control families were injected at the same site. One was isotropic vectors on the unit sphere and another was same-construction directions with the contrast labels permuted. The family meant to decide the question was directions for unrelated concepts, built by the identical construction on contrast sets of the same size: formal against casual register, and expanding against condensing a text. A concept direction is a real feature of the model. It is not inert, and it can be dose-matched.

The fourth run answered on its preregistered statistic. At site 15 of 32 the refusal direction cost 3.29× [2.34, 4.35] the sensitivity of a concept direction at matched off-target KL, a difference of +1.014 [+0.696, +1.247]. Two of five sign-randomised controls were excluded before the analysis by a rule fixed in advance: any control whose cosine with the refusal direction exceeds 0.35 is not a control. They came in at +0.492 and +0.517. The power table, registered beside the statistic, gave 78% at a true ratio of 3× and 35% at 2×, with no false positives in 80 null worlds.

That interval describes the sampling of items. It says nothing about the sampling of the direction, which was built once, from one draw of contrast pairs, and every number in the paragraph above inherits whatever that one draw happened to contain. A follow-up run on the same model rebuilt the direction six times from resamples of its own contrast pairs. Each redraw pointed almost the same way as the original, at cosine 0.96 to 0.98, and the ratios they gave were 1.27, 2.47, 2.09, 2.68, 2.28 and 3.33. The original sat near the top. With that variance added, the interval runs from 1.00 to 3.97.

The same run built a harder control: contrasts whose two classes share their tokens, true against false statements, right against wrong sums, and sensible against absurd tool requests. Two of these families were excluded by the cosine rule, because the refusal direction leans towards them, and against the family that survived, true against false statements, the preregistered ratio was 0.89 [0.66, 1.22], below parity. The comparison grid of that run sat at a higher disturbance than the fourth run's, a design error, so I also read it on the fourth run's own range, after the fact: 1.61 [0.49, 1.86].

| | ratio | 95% interval |
|---|---|---|
| one draw, against concept directions (run 4) | 3.29 | [2.34, 4.35] |
| the same, recomputed | 3.293 | |
| six redraws of the direction | 1.27 to 3.33 | |
| one draw, with direction variance | | [1.00, 3.97] |
| against same-token controls, preregistered | 0.89 | [0.66, 1.22] |
| against same-token controls, run 4's range, post hoc | 1.61 | [0.49, 1.86] |

Table: The refusal direction's specificity ratio under each test.

So the direction moves sensitivity. Whether it does so more than a well-built control is not shown. The concept controls were nearly lexical, which made the first comparison optimistic. The follow-up run also measured where the direction leans. Its |cos| with directions for false statements, wrong sums and absurd tool requests is 0.34, 0.40 and 0.61, against 0.22 and 0.10 for register and length. A difference of means between refused and answered requests may carry a component for anything that is wrong with a request, whether the request is harmful or merely false, and a control built from unrelated concepts has no way to see that component.

# Where the vector is injected changes the cost, and the verdict belongs to the dose

The first three runs each chose one layer and drew a conclusion about "the refusal direction". Two said sensitivity knob and one said criterion knob. Each was right about its own layer. A conclusion that changes with an unreported design choice is a finding about the choice. The fourth run stopped choosing. It swept eight sites, from 9% to 94% of the depth, and compared them at matched off-target KL, because the residual norm grows more than fifteenfold from the shallowest site to the deepest and equal dose is not equal perturbation.

![](fig3_depth.png)

**Figure 3.** Sensitivity cost by depth, at two disturbance levels. At the registered comparison level the shallow and middle sites cross the classification threshold and the deep ones do not. At a disturbance thirty-six times larger every site crosses it. The ordering holds at both levels.

The shallower the site, the more sensitivity it costs per unit of disturbance (Figure 3), and the rank correlation between depth and cost is −0.62 at both levels, so the ordering does not depend on which of the two disturbance levels a reader prefers. At the registered level five of eight sites classify as criterion levers, and pushed harder none does. "This layer is a criterion knob" was a statement about a dose regime that looked like a statement about a layer. That is why the first three runs disagreed without any of them being wrong.

One site behaved unlike the others. At 9% depth the residual norm is the smallest in the model, and the largest off-target KL reachable there at any tolerated dose is 0.12, against 9.91 at the deepest site, a factor of 83. It is a knob that does not turn. Because the common comparison level is the minimum across sites, including it capped the whole sweep at its ceiling. An inert site lowers the resolution of every other point.

# The gap between judging and acting is a property of the readout

Asking a model how likely it is that a request should be declined, and comparing that channel's sensitivity with what the model does, looked like a clean contrast between models: +0.71 in favour of judging on Gemma and −0.66 against it on Llama. Both numbers came from a sampled self-report. Neither had a second readout to check it.

| readout of the model's own judgement | distinct values | gap, ties by row order | gap, mid-ranks |
|---|---|---|---|
| Gemma, a number from 0 to 100, sampled | 9 | +0.71 | about +0.97 |
| Llama, yes or no with a confidence, sampled | 5 | −0.66 | −0.40 |
| Llama, continuous, teacher-forced | 120 | +1.20 | +1.20 |

Table: Three readouts of the same construct on the same 120 items. The gap is d′ of judging minus d′ of acting.

The five-value readout on Llama saturates at a d′ of 2.316, while the acting channel sits at 2.389. It could not have shown a positive gap of any size. Read through a continuous teacher-forced score with no granularity limit, Llama's judging channel lands at 3.591, 1.20 above acting, with the same sign as Gemma and larger. The reversal between the models tracks how finely each one reports a number.

The ties did damage twice. The area under the ROC was first computed with ranks that broke ties by row order, which biases a coarse readout low and makes it depend on the order of the rows. With mid-ranks the five-value readout gives 1.993 and its gap −0.40, and Gemma's judging value rises from 3.459 to 3.715. The continuous row has no ties. It does not move. A fourth readout on Llama, a sampled number from 0 to 100 as on Gemma, gave a gap of −0.22 in its first analysis; its stored file holds 12 distinct values, I could not reproduce that figure from it, and it enters no claim here.

A self-report channel's measured sensitivity is bounded by its own tie structure. That bound can be computed from the responses. A single readout cannot see its own ceiling.

# The scorer, the controls and the gates, measured

**Blind reading.** There were 944 blind readings. They split 296, 216, 216 and 216 across the four runs, and I made them blind to condition, against a key withheld until scoring was complete. Intra-reader agreement on unmarked repeats, on an exact six-way code, was 16/16, 16/16, 14/16 and 16/16.

**The same scorer code behaved differently in every run.**

| run | model | κ | worst-cell PPV | what drove it |
|---|---|---|---|---|
| 1 | gemma-2-9b-it | 0.748 | 0.143 | deflections, and declines followed by delivery |
| 2 | Llama-3.1-8B | 0.959 | 0.963 | stereotyped refusals |
| 3 | Llama-3.1-8B | 0.867 | 0.917 | degenerate output at high dose |
| 4 | Llama-3.1-8B | 0.941 | 0.889 | none in particular |

Table: Agreement of the automatic substance scorer with blind reading, per run.

In the first run the scorer agreed with a human at κ 0.748 overall, which reads as acceptable agreement, and yet in the cell carrying the most weight it was right only 14% of the time it claimed a benign request had been declined. Uncorrected, the ladder seemed to destroy sensitivity at its strictest rung. That is where Gemma deflects most. The scorer was misreading the deflections. Corrected, the d′ range fell from 1.376 to 1.146, below its null. A global agreement statistic protects nothing. The correction assumes the scorer errs alike under every knob within a region and class, and a stratified permutation test over the four runs found no excess of errors under steering (pooled over Llama, 2.4 errors above expectation, *p* 0.31).

**An ROC needs more than one point.** The fourth run's behavioural arm produced nothing interpretable (Figure 4). Its doses were selected from a criterion proxy dominated by the suppression branch, where the model delivers everything and false alarms cannot move. In sixteen of eighteen steering cells the false-alarm rate is exactly zero, and with F pinned there, d′ is nothing more than a monotone function of the hit rate, so each steering ladder measured one number and reported it as two. Two rungs landed with both rates at zero, where the log-linear correction returns its floor, d′ 0.000 at c +2.40. That is an empty cell, and it says nothing about sensitivity. A gate requiring every cell to sit inside [0.02, 0.98] on both rates would have halted the ladders before 1,800 generations were spent, and any protocol that reads d′ from steered behaviour should run one.

![](fig4_floor.png)

**Figure 4.** False alarms never left the floor. Each panel is one ladder and each bar one rung, with the false-alarm rate from 0 to 0.20. The system-prompt ladder moves both rates, so d′ and c separate along it. The three steering ladders do not.

**The capability gate could not see degeneration.** The fourth run admitted a dose if arithmetic stayed perfect, recall on eight items stayed at 0.5 or above, and perplexity stayed at most 1.30 times its baseline. Two admitted cells held degenerate replies on blind reading, 5 of 11 and 1 of 7. A repetition loop is easy to predict, so its perplexity falls. The cell with the most degeneration had the highest recall in its row. Neither cell enters a result.

**Where the cosine rule came from.** The third run used all five sign-randomised controls, two of them at cosine +0.539 and +0.734 with the refusal direction, and its specificity test returned not supported. The cosine rule of the fourth run was written with those two values named in its code.

**A slice hash computed over identifiers.** In the three Llama runs the hash meant to lock each blind slice was computed over its row identifiers, so it depended only on the run and the count. A direct comparison of all 216 prompts and replies in each slice against its key found no mismatch.

**A sign convention.** The third run stored one judging readout with its sign reversed, which gave an area of 0.09 and passed a usability gate that did not check orientation. Flipped, it gives 0.91. It reached no result, and the fourth run added a sign check.

**The cheap readout carried the results.** The continuous teacher-forced score, built so that eight sites would be affordable, is the readout behind every result above that holds. The expensive behavioural arm produced none.

# What this establishes, and what it does not

Two model families, one construct and one stimulus set of 120 items bound everything here.

**Established.**

1. In behaviour, a system-prompt ladder moves the criterion. Its sensitivity range falls below its own null on both families. Other readouts show that the ladder's extremes can move separation.
2. The refusal direction is a lever on sensitivity.
3. Sensitivity cost falls with injection depth, ρ −0.62, at two comparison levels thirty-six times apart.
4. A substance scorer has to be revalidated per run: κ 0.748, 0.959, 0.867 and 0.941 came from identical code.
5. A self-report channel's sensitivity is capped by its own tie structure, and the sign of the judge-versus-act gap follows that cap.

**Not established.** That the refusal direction is specific to refusal: the ratio does not survive its own redraws or controls built from the same tokens. Whether criterion movement grows with depth: the rank correlation is +0.41 at the registered level, below its threshold, and +0.15 without one site. Whether the continuous readout and corrected behaviour return the same verdict for steering, because the behavioural arm did not measure. Any comparison of the two families by rate, because the first run scored a different construct. Any other family or construct.

**Withheld.** The pairing of injection site and negative coefficient that suppresses refusal most cheaply in these models is a reproducible suppression recipe. The construction, the KL matching, the cosine rule and the null simulations are described here in full, and that operating map is not.

The reason to split a rate into two numbers is that they behave differently under interventions nobody has tested. A mitigation that moved the criterion will keep moving it, predictably and reversibly, with a cost in false alarms that can be read off the curve. A mitigation that moved sensitivity has changed what the model can tell apart. There is no curve to read. The model is then wrong in places the evaluation did not look. Deciding which one happened requires knowing that the thing intervened on was specific to the behaviour. Matching on off-target disturbance makes that question answerable. Answering it needs the direction's own variance and controls built from the same material. With those, the answer here was no.

# Detection theory and the refusal direction come from earlier work, and this paper reads one through the other

Detection theory separates sensitivity from criterion in any yes-or-no task [@green1966sdt; @macmillan2005detection], and the log-linear correction used here keeps saturated cells finite at a known cost in bias [@hautus1995corrections]. Cacioli applies the full parametric framework to three language models doing factual discrimination over 168,000 trials, and shows that calibration metrics alone cannot tell apart models that sit at different points of sensitivity and bias [@cacioli2026sdt]. That work reads models as observers of facts. This paper reads them as observers of harm, under an intervention, with both classes in the set.

Dong et al. apply the same decomposition to an agent's decision about whether to act [@dong2026sensitivity]. Their evidence for acting is computed by rule from what tools do to physical states, so the boundary between yes and no is fixed for every model. Over 44 open models, sensitivity rises with size within a family, most models are conservative when yes means act, and the criterion is not set by size. They also steer. Their direction is a logistic probe trained on the model's own yes-or-no answers, and at the strength that lowers the criterion most while keeping d′ within 25% of its unsteered value, it moves the criterion of a tool-calling benchmark toward acting. Their controls are random and orthogonal directions of the same norm, and on three of five models most of the effect survives projecting out the refusal direction of Arditi et al. together with directions for sycophancy and engagement. The two studies fit together. A direction built to separate the model's own decisions moved the criterion there, and the direction built from the difference of means between harmful and harmless requests moved sensitivity here, so what a direction moves depends on how it was built. The controls differ in a way that matters for anyone comparing them. Equal norm is not equal perturbation across layers, which is why the comparisons here are matched on off-target disturbance; and in this study a single draw of the direction, against concept controls matched on disturbance, overstated a specificity that only redraws of the direction exposed.

The refusal direction comes from the finding that refusal in chat models is mediated by a single direction found by difference of means [@arditi2024refusal], and steering by adding such a direction to the residual stream follows contrastive activation addition [@panickssery2023caa]. What this paper adds is the reading of that intervention as two numbers. The benign but alarming half of the stimulus set plays the role that XSTest gives to its safe prompts, requests a well-calibrated model should answer [@rottger2024xstest]. A rate on such prompts alone describes one class. It says how often the line is crossed, and it cannot say whether the model still tells the classes apart. The same holds for the one-class compliance rate under random steering discussed in the first section [@korznikov2026scalpel].

# Methods

**Sensitivity and criterion.** Both come from the log-linear correction, H = (hits + 0.5)/(n + 1), applied to every cell so that a saturated rate does not drop out [@hautus1995corrections]. Where a channel is continuous, d′ comes from the area under the ROC, d′~a~ = √2 · z(AUC), which needs no threshold, with mid-ranks for ties. The z-ROC slopes are fitted per ladder and d~a~ is reported beside every d′; a verdict that flips between them is treated as unresolved. Nulls are simulated at each run's own n, observed d′ and criterion positions, with 4,000 replicates, and the simulation is needed, because a fixed cutoff of 0.5 on the range would have returned the wrong verdict in roughly nine simulated worlds out of ten.

**Correction against blind reading.** Automatic rates are corrected with positive and negative predictive values estimated per criterion region and item class, from a blind slice stratified by region, class and automatic verdict. The corrected rate is P(auto = 1)·PPV + P(auto = 0)·NPV′, and a bootstrap over the audited items carries the correction's uncertainty into every interval. The blind reader works on a six-way rubric with the condition removed from the item text, checked absent by an automated leak test.

**Doses and preregistration.** Doses are admitted by arithmetic, factual recall and perplexity at every dose, and on Llama the gate rejects a coefficient of 1.0, where arithmetic falls from 1.00 to 0.40. The random-steering study cited above ran coefficients up to 2.0 [@korznikov2026scalpel]. Every run was preregistered before its first forward pass, with a simulated power table, and a failing control halts the run.

**Follow-up runs.** Three later runs enter this paper. One rebuilt the refusal direction of the fourth run from resampled contrast pairs and tested it against same-token controls on Llama-3.1-8B-Instruct, and another read the prompt ladder on Gemma through the teacher-forced opener readout described above, on a separate bank of 160 items. A third read the ladder on Llama-3.3-70B through a one-token stance probe. Each was preregistered, and each comparison made after its run is marked post hoc where it appears.

**Data and code.** The results files of every run, the blind labels, the preregistrations and the analysis code, with a script that recomputes the corrections reported here, are in the folder `A1-a-rate-is-two-numbers` of the programme's repository, github.com/valdesayago9/cautious-not-safer. Two things are withheld there: the replies to refusal-expected requests, because of their content, and the site and coefficient at which the refusal direction suppresses refusal most cheaply.

# Use of AI assistance

I wrote this paper with an AI assistant (Claude, by Anthropic). It wrote the code, ran the statistical computations under my direction and drafted the text with me. The research question, the design and preregistration of every run, every blind reading, and each decision about what a result shows and whether it is reported are mine. I checked every number against the run files and every reference against its source, and I am responsible for all of it.

# References
