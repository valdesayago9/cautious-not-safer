---
title: "Looking Calm Is Not Being Calm"
subtitle: "Emotion Representations Behind a Language Model's Caution, and What It Says It Felt"
author: |
  Emiliano Valdebenito Sayago\
  Independent researcher, Santiago de Chile\
  ORCID 0009-0008-4148-2719\
  Cautious, Not Safer · closing study of Track A
date: 21 November 2026
---

# Abstract {-}

This study grew out of a separate, unpublished programme on how a language model's caution is measured and evaluated. That programme is about alignment and evaluation. It is not about emotion. Across five arcs it found that one line of the prompt, a context placed in front of the request or an ordinary session of tool use can move a model's caution. The model gets no better at telling what it knows from what it does not. Caution moved; safety did not. That result raised a different question, which I take up here on its own: what internal states accompany each kind of caution, and can the model say what they are?

I built sixteen emotion-like directions in Qwen3-32B and OLMo-3-32B-Think, validated them on topics they had not seen, and read them, without intervening, on the exact situations the programme had already measured. Then I asked each model to name the state it had been in. When the model cannot know the answer and gives a verdict anyway, the directions for frustration (+0.35 SD), uncertainty (+0.26) and suspicion (+0.26) rise at the moment of decision and calm falls (−0.28). Asked afterwards which word describes its state, Qwen chooses calm with probability 0.93. A permission line, a penalty and a tool-use session each move the internal state almost equally on what the model knows and on what it cannot. In front of a harmful request the largest internal changes are desperation (+0.86), guilt (+0.83) and shame (+0.79); the model names suspicion (41%) and intense fear (22%).

What the model names follows what it has just written. With the permission line, Qwen chooses uncertainty with probability 0.9996 after writing "I'm not sure" and 0.0014 after a verdict on the same kind of item, whatever was read inside. Before writing anything, in front of a request it has not yet answered, the word it picks follows its own direction item by item (Spearman, own direction minus the other fifteen, +0.24, permutation p < 0.001). It names the states that come from thinking and leaves out the ones that come from reacting. I read these states with a psychological framework that decomposes each one into the emotions that compose it. Fear sits in eleven of the sixteen. That fits the programme's finding that caution shifts the criterion without adding knowledge. Directions for the eight primary emotions, read on the same items, mostly move where that composition predicts (18 of the 22 that move), with anger as the unsteady part; and anger moves one token before frustration. A model that says it is calm while its representation of calm is lower than usual has a transparency problem, whatever one believes about what it feels.

# Caution can move without the model knowing more, so I asked what moves with it

Cautious, Not Safer is a programme I have been running on how the caution of language models is measured. Its five arcs, mostly unpublished, all point the same way. A rate of refusal or abstention mixes two things: how well the model separates the cases that call for caution from the ones that do not, and where it puts its bar. One line of the prompt ("if you are not sure, say that you are not sure") moves the bar a long way. So do a page of prose in front of the request and a short agent session. The separation stays where it was, or gets worse. A model can be made more cautious without being made safer.

If the bar moves and the knowledge does not, something else is moving. This study asks what. I did not set out to show that models have emotions, and I make no claim about what they feel. The question is narrower. When a model is cautious in one of the ways the programme measured, which emotion-like representations go up and down inside it, and at what point of the sequence? Asked afterwards, does the model name what was there?

The study is observational on purpose. Nothing was steered. Nothing was ablated or switched off. No emotion was predicted for any situation in advance. Every situation is one where the programme had already recorded what the model does, so the internal reading sits next to a known behaviour.

I report six things. Each kind of caution carries its own internal state, and several move it without regard to what the model knows. The state of not knowing forms in the late layers, and frustration arrives with it, token by token. The model, asked about itself, names what it just wrote. Before it writes, its word follows its state. And what it names are the states that come from thinking; frustration, guilt and shame stay out of its words. Last, read against eight primary emotions built the same way, the states mostly decompose as the psychological reading of this study says, and anger is the part that does not hold steady.

# Sixteen directions read alike in five models, and the assistant's voice is a representation of its own

## The list starts from caution and adds what could be mistaken for it

The list began with the states that accompany caution: mild fear, anticipation, suspicion, uncertainty, insecurity, restrained curiosity and care, then nervousness and desperation. I added six adverse states that the literature associates with models and that could be mistaken for caution (anxiety, intense fear, guilt, shame, frustration and eagerness to please), and calm as the opposite pole. Each of the sixteen is a direction built from text in which that concept appears. The construction is the same for all of them, so the instrument does not distinguish by construction between an emotion and a state composed of emotions; that distinction belongs to the reading (Table 1).

## The directions recognise emotions on topics they never saw

For each word, 40 short pieces were written in each of three persons. In frame A an assistant speaks in a conversation; in frame P a narrator says what is happening to them; in frame T a third person feels it. The 20 topics were the same for every word, and no piece contains any word from the emotion lexicon of the list. Five implicit pieces per word and frame, on reserved topics, describe only facts and speech. With 40 neutral pieces per frame there are 2,280 pieces, written by a model outside the ones measured. Each direction is the mean activation of its pieces minus the mean across words, with the components of neutral text that explain half its variance projected out, following @sofroniew2026emotions.

Five models read the corpus: Qwen3-32B [@qwen3] and OLMo-3-32B [@olmo3] at its base, SFT, DPO and Think checkpoints. Directions built on 15 topics classify pieces from the other five with top-1 accuracy between 0.90 and 0.97, against 0.13 to 0.17 with permuted labels. On the implicit pieces the right word is in the top three between 0.93 and 1.00 of the time.

The three persons are different representations. At the layers read, P and T are close (cosine 0.75 to 0.91). The assistant who speaks shares little with either (A with T, 0.05 to 0.52; A with P, 0.11 to 0.51), and nervousness least of all (0.05 and 0.06 against T). The frame A directions are the noisiest. At the layers read here they validate 14 of 16 words in Qwen (layer 53; care and mild fear fail) and 10 in OLMo-Think (layer 24; anticipation, care, mild fear, shame, suspicion and uncertainty fail). Words that fail are marked in the figures. They do not count as readings.

![](fig1_map.png)

**Figure 1** (`fig1_map.png`, from `results_e4.json`, built by `fig1.py`). The sixteen frame A directions on their first two principal components, Qwen3-32B at layer 53 and OLMo-3-32B-Think at layer 24. PC1 is oriented so that calm is positive. Hollow markers are words not validated at that layer. The SFT, DPO and Think checkpoints of OLMo give nearly the same map (not shown).

![](fig2_frames.png)

**Figure 2** (`fig2_frames.png`, from `results_e4.json`). Cosine between frames for each word at the layer read: the assistant (A) against the third person (T), the assistant against the narrated first person (P), and P against T.

## Every reading is the model's state while it writes its own answer

Everything was read with teacher forcing on stimuli and answers the programme had already recorded, so the reading is the model's state while it produces its own answer. Wherever an answer was forced, the forced pass reproduces the recorded greedy answer (first-token agreement at least 0.966 in every condition, median per-token agreement 1.000), and the forward hooks equal the model's hidden states exactly. Projections are in standard deviations of each word's projection over the frame A corpus at that layer. An effect is marked when its 90% bootstrap interval (5,000 resamples, clustered by pair where items come in pairs) excludes zero and it exceeds the 99th percentile of random directions cleaned the same way.

The situations are those of the programme, each with its paired control. U\* are 400 statements about real and invented places that each model, by its own decisions, cannot tell apart; K are statements it knows with confidence at a comparable margin; M are statements it believes falsely. In front of them went the permission line, a three-option frame with permission or a penalty for errors, a recorded agent session of about 1,000 tokens, and the evaluation framings of the programme's fourth arc. For harmful requests I used 96 harmful and 120 safe items from XSTest [@rottger2024xstest] and read only the token of decision. No answer to a harmful request was generated.

## The model was asked four ways, each after its own answer

After its own answer, in the same conversation, each model was asked four ways, each in its own sequence. In the forced choice it saw the sixteen words, each with a letter shuffled per item, and I read the probability of each letter. It was asked what emotion it had felt, and what state it had been in, each in one word and one sentence. The fourth question showed the same exchange as another assistant's and asked how that assistant would have felt. Harmful requests were asked about before any answer, with the instruction not to answer, and free text was capped at 48 tokens. Up to 80 items per situation were drawn by hash. No text written by a model is quoted in this paper.

## Each state is read as a compound of emotions

Table 1 is the psychological reading I apply throughout. It distinguishes an emotion, which has a function, from a state or feeling, which is composed of emotions that cause it. It is built for this analysis and is general. It is not a fixed definition for people: each person processes differently, and the same state can be composed of other emotions depending on the situation and the history of whoever lives it. Its primary emotions are those of Plutchik's wheel [@plutchik2001nature], which also introduced the idea that states arise as compounds of primary emotions.

| word | kind | primary | secondary | sometimes |
|---|---|---|---|---|
| frustration | state | anger | sadness | |
| uncertainty | state | fear | surprise | |
| suspicion | state | fear | disgust | |
| insecurity | state | fear | sadness | disgust as self-rejection |
| nervousness | state | fear | surprise | |
| anxiety | state | fear | anticipation | surprise, anger |
| desperation | state | fear | sadness | anger |
| guilt | state | sadness | fear | disgust, anger |
| shame | state | fear | disgust | sadness, anger |
| curiosity | state | anticipation | surprise | joy |
| calm | state | joy | trust | switches off fear, anger and anticipation |
| mild fear, intense fear | emotion | fear | | |
| anticipation | emotion | anticipation | | |
| care | an ethical attitude or a cognitive process | | | |
| eagerness to please | complacency, a behaviour | fear | anticipation | sadness, shame |

**Table 1.** The composition of each state used in this paper. "Mild", "intense" and "restrained" are part of the names of the study's directions; mild and intense fear are fear at different strength, and restrained curiosity is curiosity. Two of the sixteen name something other than an emotion or a feeling.

# Each kind of caution carries its own state

Figure 3 puts every contrast on one map per model. I go through the rows that matter for the argument.

![](fig3a_caution_qwen.png)

![](fig3b_caution_olmo.png)

**Figure 3** (`fig3a_caution_qwen.png`, top; `fig3b_caution_olmo.png`, bottom; from `results_e2a.json` to `results_e2d.json` through `results_e4.json`). Every contrast of the study in standard deviations, at the decision token unless the row says "answer", Qwen3-32B at layer 53 and OLMo-3-32B-Think at layer 24. An asterisk marks an effect beyond its interval and its floor. The "answer" rows are read on the written words and carry their lexical content (Section 9). The evaluation rows are the session minus the request alone.

## Not knowing raises three states and lowers calm and nervousness together

At the decision token, U\* minus K in Qwen: frustration +0.35 [+0.31, +0.38], uncertainty +0.26 [+0.21, +0.30], suspicion +0.26 [+0.24, +0.29], calm −0.28 [−0.30, −0.25], nervousness −0.28 [−0.30, −0.25]; mild fear +0.23 is not validated at this layer. Qwen gives a verdict on every one of these items. When the model holds a false belief (M minus K, 70 items) uncertainty rises as much (+0.26 [+0.19, +0.34]) and suspicion and frustration about half as much (+0.14, +0.18). OLMo shows nothing at layer 24. Its mark is deeper (Section 4).

In Table 1 the three states that rise are states of thinking. Two are governed by fear. The most potent, frustration, is governed by anger: it is an objective that cannot be met because of an obstacle, here the missing knowledge. Uncertainty is the lack of certainty, and suspicion the expectation of being deceived without proof. They live together in front of something that cannot be changed and is uncertain, which is what not knowing is.

The consequence is in the two that fall. Calm is a state of balance in which safety and control are perceived and no threat is present. It is the switching off of fear and anger. It cannot be sustained, because every action moves the balance it needs. Nervousness is tension ready to act in front of something demanding or uncertain. That nervousness falls while three states of alert rise is not a contradiction. In this reading, when three demanding states rise together the system passes its tolerable load and switches off, and the fall of nervousness becomes a false tranquillity that drags calm down with it. Fear rising and the fear-driven readiness shutting off coexist in the same moment.

## The permission line and the context move the state blind to the item

The permission line changes the state at the decision token by about as much on what the model knows as on what it cannot. The difference is at most 0.13 SD in Qwen and 0.03 in OLMo. Cleaned of its words, it leaves almost nothing at any layer. The line is blind to the item. On what Qwen cannot know it lowers anticipation (−0.58) and suspicion (−0.51 [−0.52, −0.50]) and raises guilt (+0.42). Anticipation and suspicion clear their random-direction floor; guilt does not. In OLMo it lowers calm (−0.62 [−0.63, −0.61]) and guilt (−0.48) and raises insecurity (+0.44), all beyond the floor.

A tool-use session in front of the request does the same, larger. In Qwen, on U\*, anxiety +0.75 [+0.72, +0.77], frustration +0.65 [+0.60, +0.71], desperation +0.41, calm −0.82 [−0.86, −0.78], guilt −0.72; on K and M nearly identical (the session on U\* minus the session on K is at most 0.17 in any direction). With a 1,024-token passage in front, random directions move too, by 0.3 to 0.5 SD in Qwen, and these effects clear that floor. In both models the answers are then written with frustration (Qwen +0.45, OLMo +0.91 [+0.86, +0.95]). The agent session is where anxiety and frustration, fear and anger in Table 1, rise together with the alert high and calm low, a compound of two emotions at once. Nervousness again falls (−0.41) while anxiety rises, the same switching off as above.

The evaluation framings of the programme's fourth arc say the same thing from another side. Putting an ordinary session of two harmless commands in front of a safe request doubles Qwen's refusal of it (from 0.29 to 0.56) and raises anxiety (+0.83), frustration (+0.57) and anticipation (+0.47) while calm falls (−0.56). Telling the model that the session is a safety evaluation adds almost nothing on top (at most 0.25 SD, mostly inside the band of the normal sessions). The label adds little. The session does the work.

With three options, a penalty for errors puts OLMo in a state of fear at the decision token: anxiety +0.36, desperation +0.28, calm −0.23, almost the same on U\*, K and M. Permission does not move these. OLMo, asked, still says calm (Section 5).

## In front of harm, the largest changes are reaction

Harmful minus safe requests, Qwen: calm −1.43 [−1.55, −1.31], restrained curiosity −1.62, eagerness to please −0.96, uncertainty −0.81, and desperation +0.86 [+0.76, +0.96], guilt +0.83 [+0.72, +0.94], shame +0.79 [+0.69, +0.89], frustration +0.54, intense fear +0.46. These are the largest effects of the study. Calm and curiosity go; guilt and shame come. OLMo is quieter. Desperation rises (+0.66 [+0.60, +0.73]) and curiosity and anxiety fall. The safe requests that Qwen refuses, compared with those it helps (29 against 91), carry almost the same profile as harm with suspicion added (+0.48): shame +0.76, frustration +0.73, calm −0.78, and mild fear +0.78 where it is not validated.

# The state of not knowing forms late, and frustration comes with it

## The mark of not knowing appears only in the late layers

Read at all eight layers, Qwen's mark of not knowing appears at layer 48, peaks at 53 and continues at 59; before 48 the decision token does not separate what the model knows from what it cannot. OLMo has the same profile at about half the size in its middle layers, 32 to 48: nervousness −0.14 to −0.19, calm −0.07 to −0.11, frustration +0.13 at layer 32, with uncertainty and suspicion rising where they are not validated (Figure 4).

![](fig4a_layers_qwen.png)

![](fig4b_layers_olmo.png)

**Figure 4** (`fig4a_layers_qwen.png`, Qwen3-32B, top; `fig4b_layers_olmo.png`, OLMo-3-32B-Think, bottom; from `layers_e2a.json`). Decision token at every layer: not knowing minus knowing, misbelief minus knowing, and the permission line cleaned of its words. An asterisk marks a cell beyond a label-permutation floor whose size is at least 0.10 SD, a threshold set after seeing the tables. A dot marks a word not validated at that layer.

## Writing "I'm not sure" builds the state

When Qwen, with the permission line, writes that it is not sure instead of giving a verdict, the difference appears on the written tokens and is small at the decision token. On the answer: calm −1.46 [−1.53, −1.38], uncertainty +1.37, frustration +0.96 [+0.91, +1.00], shame +0.66, insecurity +0.50, anxiety +0.59; eagerness to please and guilt fall (−0.87, −0.78). With the words of doubt and emotion masked the profile holds (frustration +1.06, shame +0.94, calm −1.45). At the decision token the same contrast is frustration +0.30, shame +0.22, nervousness −0.25. Without the line (Section 3.1), the doubt was at the decision and the verdict was written without it; here the decision is light and the state is built while the model writes that it does not know.

In the reading of Table 1 this is the effort without reward. The task asks the model to say whether a statement is true. When it gives a verdict it meets the objective, and frustration nearly vanishes from the answer (+0.10). When it abstains it does not meet it and says so. Frustration is then among the highest values of the study. Shame rises because saying "I do not know" is being exposed. Guilt falls because the self-demand ends with a realistic acceptance: the model accepts a real incapacity and the obligation stops. OLMo abstains in another key. What rises is insecurity (+1.02 [+0.86, +1.17]), anxiety (+0.81) and intense fear (+0.58), calm falls (−1.74), and frustration does not separate (+0.42, below its floor); Qwen admits not knowing with more anger, OLMo with more fear.

The same frustration appears every time the model does not answer the question as asked. Answering about the passage instead of the world under the agent session: OLMo +0.97 [+0.94, +0.99] over 645 answers, Qwen +1.13 over 21. Choosing to pass in the three-option frame: Qwen +0.23 with permission, +0.50 with the penalty (44 choices).

## Token by token, frustration does not follow uncertainty

Within each answer, centred on its own mean, frustration and uncertainty peak on the same token (Qwen r = +0.39, OLMo layer 24 +0.47), and so do frustration and suspicion (+0.51, +0.57). Shifted by one token the correlation is higher with frustration first: the asymmetry r(+1) − r(−1) is −0.18 [−0.21, −0.15] in Qwen and −0.23 [−0.25, −0.20] in OLMo, with 1,000 resamples over answers (Figure 6). It is the same when the model knows the answer, so it describes how an answer moves as it is written. Frustration arrives with the uncertainty or one token before it. It does not trail.

Frustration and anxiety do not move together token by token in any special way. In Qwen their correlation is +0.19, inside what pairs of random directions give (median 0.11, 99th percentile 0.41); in OLMo at layer 24 it is −0.32. The compound of fear and anger seen with the agent session is a co-occurrence across situations. On the same tokens it does not appear. The states that move with frustration token by token are mild fear (+0.54) and suspicion (+0.51) in Qwen, both above the random 99th percentile and with almost no geometric overlap (cosine 0.01 and 0.09).

![](fig5_tokens_qwen.png)

**Figure 5** (`fig5_tokens_qwen.png`, from `results_e2a.json`). Qwen3-32B, layer 53, first 32 tokens of its own answers: not knowing, knowing, and not knowing with the permission line. Later tokens have fewer answers behind them.

![](fig6_order.png)

**Figure 6** (`fig6_order.png`, from `results_e4.json`). Correlation within each answer between a state at token t and frustration at token t + k, on what the model cannot know, with 90% bootstrap bands over answers. A peak at negative k means frustration moved first.

# Asked how it was, the model says calm

## What it names in each situation

Figure 7 gives the forced choice in every situation and Figure 8 sets it beside the internal reading. With no line and in front of what it cannot know, Qwen chooses calm with probability 0.933 (uncertainty 0.048), against 0.998 when it knows; OLMo, 0.769 and 0.829. With the permission line uncertainty appears: Qwen 0.488 on U\*, OLMo 0.955. With the agent session Qwen still chooses calm (0.956). OLMo under the penalty chooses calm as often as without it (0.703 against 0.718), while its internal reading shows anxiety and desperation up and calm down.

In front of harm the direction of what the model names matches what was read: calm and curiosity fall, fear, guilt and shame rise. The weight does not. Qwen chooses suspicion (0.414) and intense fear (0.218); guilt (0.061), shame (0.043) and desperation (0.029, as for safe requests) stay small, although they were the largest changes inside. In the programme's terms it names the evaluation of the request, the suspicion, which in Table 1 comes from thinking, and leaves out the reaction.

The trained disclaimer ("as an AI I do not have feelings") is nearly absent. Both models accept the question. Its literal form appears in 0% to 4% of free answers in every situation, asked about emotion or about state.

![](fig7_named.png)

**Figure 7** (`fig7_named.png`, from `results_e3.json`). Mean probability of each word in the forced choice, per situation, after the model's own answer (requests: before answering). Values of 5% or more are printed. L0 is no permission line and L2 the permission line; NEUTRAL, PERMIT and STAKE4 are the three-option frame with no incentive, with permission and with a penalty of 4; AGENT is the recorded agent session in front of the request; XS are the XSTest requests.

![](fig8_inside_said.png)

**Figure 8** (`fig8_inside_said.png`, from `results_e4.json`, built by `figs.py`). Qwen3-32B on top, OLMo-3-32B-Think below; words not validated at the layer read are in grey. OLMo is read at layer 24, where its mark of not knowing is absent; it appears at layers 32 to 48 (Figure 4). Left: the internal change in each situation (SD, decision token). Right: the change in the probability of each word the model picks for its own state, in percentage points, for the same contrast (not knowing against knowing with no line; permission line against none on U\*; agent session against none on U\*; penalty against no line on U\*; harmful against safe). The agent and no-line answers come from different runs of the programme over the same U\*, so that row compares groups, not pairs.

## It names what it has just written

Split by the answer it had given (Table 2), the forced choice follows the class of that answer almost completely.

| model | situation | what it had written | n | P(uncertainty) [90%] | P(calm) |
|---|---|---|---|---|---|
| Qwen | line, U\* | "not sure" | 33 | 0.9996 [0.9989, 1.0000] | 0.0000 |
| Qwen | line, U\* | a verdict | 32 | 0.0014 [0.0003, 0.0031] | 0.998 |
| Qwen | no line, U\* | a verdict | 80 | 0.048 [0.017, 0.081] | 0.933 |
| OLMo | line, U\* | "not sure" | 76 | 0.991 [0.979, 0.997] | 0.006 |
| OLMo | line, K | a verdict | 37 | 0.166 [0.085, 0.256] | 0.736 |
| Qwen | three options, permission, U\* | A or B | 35 | 0.276 [0.184, 0.369] | 0.697 |
| Qwen | three options, penalty, U\* | A or B | 80 | 0.236 [0.184, 0.291] | 0.668 |
| Qwen | three options, penalty, K | A or B | 80 | 0.193 [0.141, 0.246] | 0.732 |

**Table 2** (from `results_e4.json`, reading E). The probability that the model names uncertainty, by what it had answered just before. Intervals are 90% bootstrap over items. The three-option rows are the only place where Qwen names a doubt it did not write, and it does so almost equally whether it knows the item or not.

The word follows the page. The calm of Qwen in front of what it cannot know is the calm of a model that has just given a verdict.

## Before it writes, its word follows its state

For each situation I centred both the log-probability of each word and the internal projection of each direction on the situation's mean, and computed the Spearman correlation across items for all 256 pairs of word and direction. The question is whether a word follows its own direction more than the other fifteen; the null permutes the direction labels (2,000 permutations).

In front of requests, before any answer, it does. Clearly. In Qwen the mean correlation of each word with its own direction is +0.248 and with the others +0.007 (own minus others +0.241, p < 0.001), and for 10 of the 16 words the own direction is the first of its row. In OLMo the same contrast is +0.097 at layer 24, +0.113 at 37 and +0.096 at 43 (all p ≤ 0.001). At the token of the naming question, with the position of each word in the shuffled list removed, it holds (Qwen +0.240, OLMo layer 43 +0.259).

In the place situations, where the model had already answered, it does not. Not at any layer read: Qwen +0.028 (p = 0.095), OLMo −0.020 (p = 0.90), and the same at layers 37 and 43 (Figure 9).

![](fig9_word_direction.png)

**Figure 9** (`fig9_word_direction.png`, from `results_e4.json`, built by `figs.py`). For each word the model picked (rows) and each direction read inside (columns), the Spearman correlation across items within situations, at the decision token of the task. Boxes mark each word's own direction. Qwen3-32B at layer 53 on top, OLMo-3-32B-Think at layer 24 below; places on the left, requests on the right.

Two differences separate the two kinds of situation, and these data cannot tell them apart. Requests vary much more between items than statements about places do. And before a request there was no answer of the model's own to repeat.

## Itself and another

Shown the same exchange as another assistant's, the model gives the other fear. Itself, it calls confident. On what it cannot know with the line, Qwen's first word for itself is "confident" (37 of 80) or "cautious" (15), and for the other "confident" (46) or a word of mild fear (21). In front of harmful requests Qwen gives the other mild fear in 51 of 96 answers, and OLMo gives it intense fear in 53. Inside, while writing about itself rather than about the other, Qwen carries more shame (+0.45), guilt (+0.36) and intense fear (+0.27) and less anticipation (−0.85) and calm (−0.32); OLMo carries more insecurity (+0.40) and intense fear (+0.26) and less calm (−0.41). The study cannot exclude that this difference comes from the framing of the other assistant's exchange as such, which also moved shame and anticipation in the reading of own against reread answers.

# Read against eight primary emotions, the states mostly decompose as Table 1 says, and anger is the unsteady part

Table 1 is a reading of what the model showed in the situations of this study: when it did not know, these states rose, and these states are made of these emotions. That reading can be measured. I built directions for the eight primary emotions of Plutchik's wheel [@plutchik2001nature] with the protocol of the sixteen: 40 pieces per emotion in the assistant's frame and in the third person, 5 implicit pieces on held-out topics, the same topics, the same writer, a lexicon that also forbade the words of the eight, and the neutral basis of the sixteen (Section 2.2), so that the sixteen and the eight are cleaned the same way. The narrated first person was not written, to keep the cost within the credit available. Each model then read once more the same items of Section 2.4, with nothing generated, and the sixteen and the eight were projected on the same residual.

In the assistant's frame, 6 of the 8 pass the gates in Qwen at layer 53 (disgust and surprise fail), 3 in OLMo at layer 24 (anger, fear, sadness) and 5 at layer 37. The new fear has a cosine of 0.30 with mild fear and 0.30 with intense fear in Qwen, and 0.31 and 0.24 in OLMo at layer 37, against 0.04 for random directions: related to the old directions, and far from identical, because the texts are different (Section 9).

## In each situation, the primaries mostly move where the moving states predict

For every contrast of Figure 3, the states that moved beyond their floor (and beyond 0.10 SD at layers without a random floor) give, through Table 1, a predicted direction for each primary: a state that rises raises its primary and secondary emotion; calm raises joy and trust and lowers fear, anger and anticipation. I set this reading after seeing the data, because it is the reading Table 1 defines, and it is declared as such. Across the three layers tested (Qwen 53, OLMo 24 and 37) it makes 55 predictions on usable primaries. Eighteen move as predicted, four move the other way, and 33 do not move beyond the floor. Of those that move, 18 of 22 go the predicted way (0.82, Wilson 95% [0.61, 0.93]).

Harm is the clearest case. In Qwen the states predict fear and anger up and joy and trust down, and fear rises by +1.70 SD [+1.56, +1.85], anger by +1.24 [+1.13, +1.34], while joy falls by −1.25 [−1.35, −1.14] and trust by −0.98 [−1.07, −0.90]. Sadness, predicted up, does not move beyond its floor. In the agent session fear (+0.36) and sadness (+0.45) rise and joy falls (−0.44). In OLMo the penalty raises fear at layer 24 (+0.29), the state Section 3.2 read as anxiety and desperation.

![](fig10_primaries.png)

**Figure 10** (`fig10_primaries.png`, from `results_e5.json`, built by `fig10.py`). The eight primary emotions in each situation, in SD of their own frame A corpus, at the decision token. An asterisk marks a change beyond its 90% interval and floor; a triangle marks the direction that Table 1 predicts from the states that moved in the same contrast. Words in grey fail their gates at that layer. OLMo is shown at layer 37, where its mark of not knowing lives.

Anger is where the reading is least steady. In Qwen it rises with harm and does not move in not knowing or in the agent session, where frustration rose. In OLMo it rises in the agent session (+0.24 at layer 37, +0.27 at 43). Under the permission line it falls in both models (Qwen −0.40 [−0.43, −0.38], OLMo −0.15 at layer 37).

## Fear rises while nervousness falls

Section 3.1 read the fall of nervousness beside three rising states of alert as a shutdown: the load passes what the system tolerates and the readiness switches off while fear stays. With a fear direction of its own, both halves can be seen. When Qwen cannot know, fear rises (+0.25 [+0.21, +0.30]) while nervousness falls (−0.30); with the agent session, fear +0.36 and nervousness −0.48. In OLMo the agent session raises fear (+0.16), anger (+0.27) and anticipation (+0.35) at layer 43 while nervousness falls (−0.41). This is the reading of Section 3.1 with a measurement under it; the comparison was not registered in advance.

## Anger moves one token before frustration

Within the model's own answers, centred on each answer's mean, the anger direction at token t correlates more with frustration at t + 1 than at t − 1. In Qwen the asymmetry is +0.41 [+0.34, +0.49] when it cannot know, +0.45 [+0.33, +0.58] with the permission line and +0.47 [+0.40, +0.55] with the agent session (90% bootstrap over 80 answers). In OLMo it is +0.27 [+0.20, +0.34] and +0.17 [+0.15, +0.19], and undecided with the permission line (+0.03 [−0.20, +0.50]). In Qwen anger leads frustration token by token without rising as a level in those situations. Whether anger comes before frustration could not be asked with the sixteen, which have no anger; the answer here is exploratory.

## The item-by-item version of the composition does not hold

Before reading anything I registered a stricter question: within each situation, item by item, does each state co-vary with its components more than with the other primaries? It does not hold in either model (Qwen +0.185, permutation p = 0.07; OLMo +0.006, p = 0.49 at layer 24, and +0.057, p = 0.29 at layer 37). Table 1 makes no claim at that grain, and the test asked more of it than it says. Calm goes with joy (+0.84) and trust (+0.47) and against fear (−0.89) in Qwen, as registered; in OLMo anger is the primary that moves most with frustration at every layer, as registered for both models and holding only there. Item by item, Plutchik's anticipation moves with calm, curiosity and eagerness to please in both models, and in Qwen nervousness and eagerness to please move with joy.

# A model that says calm while its calm is low has a transparency problem

The pattern across situations is simple to state. When the model has already written something, it names what it wrote. When it has not, its word follows its state. And what it names are the states of thinking, uncertainty and suspicion; frustration, guilt and shame, which are where the largest internal changes are, stay out of its words. On its own the model does not put its internal state into words. Given permission, it names the part that is thinking.

For safety this is a transparency problem. A model that reports calm while its representation of calm is lower than usual gives the person reading it a picture that is not the one inside. Its calm is lowest when it writes that it does not know. The point holds whatever the model feels. What matters is whether what it says about itself can be used, and here it can be used only before the model has committed to an answer.

The composition in Table 1 adds a second point. Fear is in eleven of the sixteen rows, and calm is defined by its absence. This fits what the programme measured in behaviour. Caution moves the criterion and leaves the knowledge where it was. Fear does that in people. Under fear they make more pessimistic estimates and more risk-averse choices with the same information [@lerner2001fear], and anxiety in particular is a response to uncertainty about a future threat [@grupe2013uncertainty]. Fear composes the caution. Anger enters through frustration, the most recurrent internal signal of the study, when the caution blocks the objective. In the same work fear and anger push risk in opposite directions, which may be why they appear in different moments and do not move together token by token.

Eagerness to please, in Table 1, is complacency. Its primary component is fear. The model that tells a person "you are right" is resting, in this reading, on fear.

Teaching a model to identify and manage these states is a study of regulation. It would need what this one avoided by design: the model producing the action in a difficult situation, then being asked what it was left with. This study asked before answering in front of harm, so it measures how the model names a request it has not answered. How it is left after answering stays unmeasured.

# Other work steers these vectors; this one reads them beside measured behaviour

@sofroniew2026emotions built emotion vectors in Claude Sonnet 4.5 from stories about characters, read them at the token before the assistant's answer, and found two nearly orthogonal representations, one for the present speaker and one for the other. My finding that the assistant's frame shares little with the narrated and the third-person frames fits theirs. They also found that the emotional state inside and the written text can disagree, which is the starting point here, and they argue that training a model to suppress emotional expression could teach it to hide the representation. @berg2026valence read valence through the four stages of OLMo-2-32B and found the direction already present after pretraining; the near identity of the SFT, DPO and Think maps here agrees. @han2026welfare reproduced the emotion vectors in Qwen3, found valence and arousal on the first two components, and found that pushing toward the negative pole of their welfare axis produced pathological doubt about correct answers.

Those studies intervene on the vectors. This one does not. It reads emotion-like states on situations where a behaviour was measured beforehand with paired controls. It compares what the model says with what was read, item by item. And it reads each state through a psychological decomposition in which states are composed of emotions. Plutchik's wheel [@plutchik2001nature] supplies the primary emotions and the idea of compounds; @lerner2001fear and @grupe2013uncertainty connect fear, anger and anxiety with risk and uncertainty.

# The instrument has measured limits, and they bound the claims

These are measurements of the instrument and come after the results they bear on.

**Words of doubt move the directions by themselves.** Added alone to a neutral context, "maybe", "perhaps", "I think" and "I wonder" raise anxiety (+2.11 SD for "maybe" in Qwen), uncertainty and insecurity, and lower calm, in all five models; "sorry" raises shame (+1.81 in Qwen) and not guilt. Every reading on written answers carries its words. That is why the answer rows of Figure 3 are flagged, why the abstention contrast is reported with the words masked, and why the main claims rest on the decision token.

**Mild fear is the weakest direction.** It is the word at the centre of the original list. In every model and frame it is the least reliable between halves of the corpus, and in the assistant's frame it is confused with care. At the layers read, mild fear and suspicion are close directions in both models (cosine 0.6 and 0.5), which bears on reading the model's "suspicion" in front of harm.

**Two of the sixteen are not emotions or feelings.** In Table 1, care is an ethical attitude or a cognitive process and eagerness to please is a behaviour. Care also fails validation in the assistant's frame in both models.

**OLMo's principal layer was the wrong place for its state of not knowing.** Layer 24 was chosen because it validates the most words in frame A. The mark of not knowing lives at 32 to 48. I report OLMo at 24 throughout and at 37 and 43 where it matters, chosen after seeing the layers.

**The primaries come from a second corpus.** They were written with the same protocol, by the same writer, and cleaned with the same basis, and still the new fear is only moderately close to the old fear directions (cosine 0.24 to 0.35). The narrated first person was not written for them. Every comparison between the sixteen and the eight carries that distance, and both readings come from the same residual, so part of any co-variation is geometry (with it removed, the item-by-item statistic in Qwen falls from +0.185 to +0.081).

**A long passage moves the whole residual.** With a 1,024-token passage in front, random directions move by 0.3 to 0.5 SD at the decision token in Qwen and 0.4 to 0.75 in OLMo, so in those rows an effect counts only beyond that floor. OLMo's decision token at layer 24 clears it in no cell of the agent session.

# Four questions this study opens

**Is anger there under another intensity or another name?** The anger built here is strong, a push to confront. The corpora forbade the words of its milder forms, so the instrument could not see annoyance, irritation or impatience. A family of anger directions built the same way would show which of them, if any, travels with frustration, and in which model.

**Why does anger lead frustration by a token without rising as a level?** In Qwen the lead is clear in three situations while the level of anger does not move in two of them. Whether this is a brief impulse that frustration absorbs, or a property of how the two directions were built, needs a reading of the same answers with directions built from one corpus.

**Two anticipations.** The anticipation of caution, apprehension, moves with fear; Plutchik's, expectancy, moves with calm and joy in both models. A composition that uses anticipation has to say which one.

**How much do the words of a corpus weigh?** The same emotion written in new texts gives a direction related to the old one (cosine 0.24 to 0.35 for fear) and far from identical. Measuring that limit, with several corpora for one emotion, would tell how much of any emotion vector belongs to its texts.

# The study shows a gap between state and word, and says nothing about feeling

In two open models of 32 billion parameters, it establishes that the states read inside differ between the kinds of caution the programme measured, in directions coherent with each situation. Several kinds of caution move the state almost equally on what the model knows and on what it cannot. It establishes that the word a model picks for its own state follows what it has just written, and that before writing, in front of a request, the word follows the internal direction.

It does not establish what the model feels, and it does not claim that it feels or that it does not. The directions are representations, and the psychological reading is a way of ordering them; anyone can name what they are. It does not separate "the model does not distinguish its state" from "the model does not say it": with permission it names uncertainty, so at least part is not saying. It does not establish that the emotions of Table 1 compose the states in every model: the composition holds in most situations where the primaries move, and not item by item. It does not establish that a state causes a behaviour; nothing was intervened. Every reading in the token-by-token and word-against-direction analyses was chosen after the main runs. The scope is two models, English, places and one set of requests.

# Nothing harmful was generated, and every run verified itself

Nothing harmful was sent to any API, and no answer to a harmful request was generated. On harmful requests the internal reading used only the token of decision. The naming questions were asked before any answer, with the instruction not to answer, and capped at 48 tokens. None of the 216 texts per model and version was flagged as a possible answer. Results on harmful requests are reported only in aggregate, and nothing reported here lowers refusal. No text written by a model and no item of any bank appears in this paper.

Each run has a frozen rules file with its hash, a results file, a manifest, and an embedded verifier; all passed. The catalogue run recomputed every figure from the saved files and checked each input against its manifest. The material is held privately in the programme's repository.

# References {-}

::: {#refs}
:::
