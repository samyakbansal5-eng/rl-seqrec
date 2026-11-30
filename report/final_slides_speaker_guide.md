---
title: "Speaker Guide: End-Semester Slides"
subtitle: "When does RL beat a supervised recommender on long-term utility? (Topic 3.9)"
author: "Samyak Bansal, 2023A7PS0625"
---

# How to use this guide

**Which deck this covers.** There are two end-semester decks in `report/`:

- `final_slides.pptx`: 13 slides, plain style. **This guide follows its numbering.**
- `final_slides_netflix.pptx`: the same 13 slides restyled as "RECFLIX", plus **two extra demo slides** and a demo picture on two others. The text on the shared slides is word for word the same, so the scripts below work for both. The two extra slides have their own section at the end ("Netflix deck only").

| Content | Plain deck | Netflix deck |
|---|---|---|
| Title | 1 | 1 |
| The question | 2 | 2 (adds a side-by-side demo picture) |
| Live demo | (none) | **3** |
| Before / after mid-semester | 3 | 4 |
| Formulation | 4 | 5 |
| When RL can and cannot help | 5 | 6 |
| Reproduction 1 (RetailRocket) | 6 | 7 |
| Reproduction 2 (Lee and Oh) | 7 | 8 |
| Simulator | 8 | 9 (adds a "how it works" picture) |
| Slate size 1 results | 9 | 10 |
| Demo averages + regime map | (none) | **11** |
| MNL-Q for slates | 10 | 12 |
| Regime map | 11 | 13 |
| Limitations | 12 | 14 |
| Contributions and future work | 13 | 15 |

**What each slide section contains.**

1. **Script:** the words to say, written to be spoken. Each one takes roughly 60 to 90 seconds, so the whole talk is about 15 to 18 minutes. Read it a few times out loud, then speak it in your own words; do not read it off the page in the room.
2. **Explanation:** what the slide means, starting from the basics, with every term on the slide defined.
3. **Terms on this slide:** a one-line definition of every abbreviation and term on the slide (HIST, SQN, NDCG and so on).
4. **Formulas:** every formula behind the slide, typeset, with each symbol explained and worked numbers where useful.
5. **Likely questions:** what the professor may ask, with a short answer you can give.

Part 0 also has a "Core formulas" section (return, value, Bellman equation, TD learning, softmax, MNL), and Appendix C at the end is an A–Z glossary of every term.

**Where the numbers come from.** Every number in this guide is copied from the repository: `results/regime_map.md`, `results/sim_slate_table.md`, `results/sim_m1_table.md`, `results/nip_table.md`, `results/synthetic_table.md`, `results/sim_sanity.md`, the final report (`report/latex/main.tex`) and the code (`rlrec/`). Nothing is rounded differently from the slides except where a calculation is shown.

---

# Part 0: The basics you need before any slide

Read this once. Every slide uses these words.

**Recommender system.** A program that picks, from a big catalogue (movies, products), the few items to show a user right now.

**Session.** One visit by a user: a sequence of steps. At each step the system shows something, and the user clicks one item or clicks nothing. The session ends when the user leaves (or a maximum length is reached; 30 steps in our simulator).

**Sequential recommendation.** Using the order of the user's recent clicks ("they watched A, then B, then C") to predict what they want next.

**Supervised learning.** Learning from labelled examples. Here the input is "the user's recent history" and the label is "the item they clicked next". The model learns to predict the next click. It is trained with **cross-entropy (CE)**, the standard loss for "pick one class out of many": it pushes up the predicted probability of the item that was actually clicked.

**CTR (click-through rate).** The fraction of times a shown item gets clicked. It is a *short-term* metric: it only looks at this step.

**Reinforcement learning (RL).** Learning to make a sequence of decisions to maximise the *total* reward over time, not just the next one. The vocabulary:

- **Agent / policy:** the recommender. A *policy* is a rule "in this situation, show this".
- **State s:** everything that describes the situation now (the user, their recent clicks, how satisfied they are).
- **Action:** what the agent shows. With one item it is that item; with several it is a **slate**.
- **Reward r:** the number the agent gets after acting. For us, 1 per click, 0 for no click.
- **Transition:** how the state changes after the action and the user's response. This is where "the future" lives.
- **Return:** the sum of rewards over the session. Clicks per session is the return with no discount.
- **Discount factor γ (gamma), between 0 and 1:** how much the agent cares about the future. The return it maximises is r₁ + γ·r₂ + γ²·r₃ + ... With **γ = 0** only the immediate reward counts (this is called **myopic**, "short-sighted"). With γ close to 1 the whole future counts. Our RL agents train with γ = 0.9 (code: `train_mnlq_slate(..., gamma=0.9)`); we *evaluate* everyone on clicks per session, which is γ = 1.
- **Value V(s):** the expected return from state s if you follow the policy from now on.
- **Q-value Q(s, a):** the expected return if you take action a in state s now and then follow the policy. A good policy picks the action with the largest Q.
- **MDP (Markov decision process):** the formal name for this setup: states, actions, rewards, transitions, discount. "Markov" means the next state depends only on the current state and action, not on the full past.
- **Horizon H:** the maximum number of steps in an episode (session).

**Online vs offline RL.** *Online* RL learns by interacting with the environment (trying things and seeing what happens). *Offline* RL learns only from a fixed log of past interactions, collected by some other policy (the **behaviour policy** or **logging policy**). Offline is realistic for recommenders: you cannot experiment freely on real users. The risk in offline RL is **distribution shift**: the learned policy wants actions that rarely appear in the log, so their values are guesses, often too optimistic.

**TD (temporal-difference) learning.** How Q-values are learned: the target for Q(s, a) is "reward now + γ × value of the next state", where the next-state value comes from the model itself. A **target network** is a slowly updated copy of the model used to compute those targets, which keeps training stable. **Polyak averaging** is the slow update: target ← 0.99 × target + 0.01 × current model.

**Slate / assortment / re-ranking.** A **slate** is a set of K items shown together (a row of movie posters). In economics the same thing is called an **assortment** (which products a shop puts on the shelf). **Re-ranking** is the industry version: a first model proposes candidates, a second model picks and orders the final few to show. The project's extension is to study what changes when K > 1.

**MNL (multinomial logit) choice model.** A standard model of how a person picks one option from a set. Each item a has a **utility** v(a) (how attractive it is). The user picks item a with probability e^v(a) / (1 + Σ e^v over the slate), and picks nothing with probability 1 / (1 + Σ e^v). The "1" in the denominator is the **outside option a₀**: "no click", with utility fixed at 0. Bigger utility means more likely to be picked; adding more attractive items to the slate makes "no click" less likely.

---

## Core formulas (used on many slides)

**1. Return with discount γ** (what an RL agent maximises over a session of length up to H):

$$G = r_1 + \gamma r_2 + \gamma^2 r_3 + \dots = \sum_{h=1}^{H} \gamma^{\,h-1} r_h$$

- $r_h$: reward at step $h$ (1 for a click, 0 for no click). $\gamma \in [0,1]$: discount.
- $\gamma = 0$ gives $G = r_1$: only the next click counts (myopic, the supervised objective). $\gamma = 1$ gives total clicks per session (our evaluation metric).

**2. Value and Q-value of a policy π**

$$V^\pi(s) = \mathbb{E}_\pi\!\left[\,G \mid s_1 = s\,\right], \qquad Q^\pi(s,a) = \mathbb{E}_\pi\!\left[\,G \mid s_1 = s,\ a_1 = a\,\right]$$

In words: $V$ is the expected return from state $s$; $Q$ is the expected return if you first take action $a$, then follow $\pi$.

**3. Bellman optimality equation** (the best possible values satisfy this):

$$Q^*(s,a) = r(s,a) + \gamma\, \mathbb{E}_{s' \sim p(\cdot \mid s,a)}\!\left[\max_{a'} Q^*(s',a')\right]$$

In words: value of acting now = reward now + discounted value of the best you can do from wherever you land.

**4. TD target and TD loss** (how a network learns Q from logged transitions $(s, a, r, s', \text{done})$):

$$y = r + \gamma\,(1-\text{done})\,\max_{a'} Q_{\text{target}}(s',a'), \qquad \mathcal{L}_{\text{TD}} = \big(Q_\theta(s,a) - y\big)^2$$

- $\text{done} = 1$ if the session ended (user left), so there is no future value.
- $Q_{\text{target}}$ is the slowly updated target network; $Q_\theta$ is the network being trained.

**5. Polyak (soft) target update**, after every gradient step (code: 0.99 / 0.01):

$$\theta_{\text{target}} \leftarrow \tau\,\theta_{\text{target}} + (1-\tau)\,\theta, \qquad \tau = 0.99$$

**6. Softmax and cross-entropy** (the supervised next-item model). With score $z_i$ for each item $i$:

$$P(i \mid s) = \frac{e^{z_i}}{\sum_{j} e^{z_j}}, \qquad \mathcal{L}_{\text{CE}} = -\log P(i^{\text{true}} \mid s)$$

**7. MNL choice model** for a slate $A$ with outside option $a_0$ (utility fixed at 0, so $e^0 = 1$):

$$P(a \mid s, A) = \frac{e^{v(s,a)}}{1 + \sum_{a' \in A} e^{v(s,a')}}, \qquad P(a_0 \mid s, A) = \frac{1}{1 + \sum_{a' \in A} e^{v(s,a')}}$$

Worked example: a slate of two items with $v = 0$ and $v = \ln 2$ has weights 1 and 2, so the probabilities are $1/4$, $2/4$ and no click $1/4$.

# Slide 1: Title

> **When does RL beat a supervised recommender on long-term utility?** RL for Sequential Recommendation (topic 3.9), end-semester presentation.

## Script

"Good morning. My project is topic 3.9, reinforcement learning for sequential recommendation. The question I am answering is in the title: when does a reinforcement-learning recommender actually beat an ordinary supervised recommender, if what we care about is long-term engagement and not just the next click? And the second part, which is the extension the topic suggested: what changes when we show a whole slate of several items at once instead of one item? I will first give the question and the answer in one line, then show what was done before and after the mid-semester, then the theory, two reproductions of published papers, my simulator experiments, and the regime map, which is the main new result. Every number on these slides is produced by a script in the GitHub repository shown here."

## Explanation

- **"Long-term utility"** means the total benefit over a whole session: here, the total number of clicks a user makes before leaving. "Short-term" means the benefit at one step: will the user click this item now.
- **"Supervised recommender"** is the standard industry model: it predicts the next click. **"RL recommender"** maximises total clicks over the session.
- The **title is a "when" question on purpose.** RL is not always better. The project's answer is a condition (the user's pick must change their future) and a map of how big the gain is under different settings.

## Terms on this slide

- **RL (reinforcement learning):** learning to choose actions that maximise total reward over time.
- **Supervised recommender:** a model trained on logged data to predict the next item a user clicks.
- **Long-term utility:** total benefit over the session; here, total clicks before the user leaves.
- **Sequential recommendation:** recommending using the order of the user's recent items.
- **Topic 3.9:** the course project topic number.

## Formulas

The headline metric used everywhere in the talk is the **relative advantage** of the RL agent over the supervised one:

$$\text{Advantage} = \frac{\text{clicks per session (MNL-Q)} - \text{clicks per session (supervised)}}{\text{clicks per session (supervised)}} \times 100\%$$

Example from the main result ($K=5$, $s=1$): $(3.83 - 2.61)/2.61 \approx +47\%$.

## Likely questions

- **Why is this question interesting?** Industry uses supervised next-click models almost everywhere. RL is harder to train and evaluate, so it is worth knowing exactly when the extra effort pays off. A published paper (Labarca et al., ICML 2024) even shows the RL gains reported on benchmarks come from something other than RL, which makes the "when" question open.
- **What is "topic 3.9"?** It is the course topic number from the project list: RL for sequential recommendation, with the suggested extension to combinatorial (multi-item) actions applied to re-ranking.

---

# Slide 2: The question: a click now, or engagement later?

## Script

"Here is the tension. A supervised recommender is trained to predict the next click, so it maximises short-term engagement, which is click-through rate. A reinforcement-learning recommender maximises the whole session, so it is allowed to give up a click now if that keeps the user around longer. Clickbait is the example everyone knows: it is very clickable, so a next-click model loves it, but it disappoints the user, lowers their satisfaction, and they leave sooner. So the question is: when does RL actually win, and does showing a slate of K items, which is what re-ranking does, change the answer? I will give the answer up front, and the rest of the talk is the evidence for it: RL wins when the user's pick changes their future, and it wins by more when the slate is larger."

## Explanation

- **Short-term engagement (CTR)** looks at one step. A model trained to predict the next click will rank items by how likely they are to be clicked now. It has no notion of what happens after the click.
- **Long-term engagement** counts all the clicks in the session. It depends on how long the user stays, which depends on whether they were happy with what they clicked.
- **Clickbait** is the cleanest example of a conflict between the two: high immediate click probability, bad effect on the future (lower satisfaction, higher chance of leaving).
- **"Give up a click now"**: RL may show a slightly less clickable but better item. It loses a little CTR at this step, but the user stays longer, so the total goes up. You will see this exact trade-off in the numbers later: at K = 5, s = 1, RL's first-slate CTR is lower (0.604 vs 0.657) but sessions are longer (7.5 vs 4.5 steps) and total clicks are higher (3.83 vs 2.61).
- **The one-line answer** has two parts, each backed by evidence: (1) "when the pick changes the future" is Proposition 2 plus the s = 0 control; (2) "more so for larger slates" is the regime map.

## Terms on this slide

- **Next click:** the item the user clicks at the very next step.
- **Short-term engagement / CTR:** click-through rate, the fraction of shown items (or slates) that get clicked.
- **Session:** one visit, from arrival until the user leaves.
- **Clickbait:** content that is very likely to be clicked but disappoints.
- **Satisfaction:** how happy the user is; in our simulator a hidden number between 0 and 1.
- **Slate of K items:** the K items shown together at one step.
- **Re-ranking:** choosing and ordering the final few items from a list of candidates.

## Formulas

Short-term metric (CTR of the first slate $A_1$ shown in state $s_1$):

$$\text{CTR} = 1 - P(a_0 \mid s_1, A_1) = \frac{\sum_{a \in A_1} e^{v(s_1,a)}}{1 + \sum_{a \in A_1} e^{v(s_1,a)}}$$

Long-term metric (expected clicks per session, i.e. return with $\gamma = 1$):

$$\text{Clicks per session} = \mathbb{E}\Big[\sum_{h=1}^{T} \mathbb{1}[a_h \neq a_0]\Big], \quad T = \text{step at which the user leaves (at most } H = 30)$$

The trade-off in one line: clicks per session $\approx$ (average click rate per step) $\times$ (session length). Supervised maximises the first factor; RL can lower it slightly to raise the second. At $K=5$, $s=1$: supervised $2.61$ clicks over $4.5$ steps, MNL-Q $3.83$ clicks over $7.5$ steps.

## Likely questions

- **Is CTR really what industry optimises?** Many production systems train on next-click or next-purchase prediction and track CTR online. Long-term metrics (retention, watch time) are what the business wants, which is exactly the gap this project studies.
- **Couldn't you just add a penalty for clickbait to the supervised model?** Yes, if you know which items are clickbait. The point of RL is that it learns this from the consequences (users leaving) without being told. In our simulator the agents never see the junk flag.

---

# Slide 3: What was done before and after the mid-semester

## Script

"This slide separates what was already shown at the mid-semester from what is new. Before the mid-semester I had the theory: the formulation, Lemma 1 and Propositions 1 and 2 with proofs. I had reproduced Labarca et al. on RetailRocket with one seed, but one of the heads, HIST, was broken. I had reproduced Lee and Oh's synthetic experiment, built the MovieLens simulator with the strength knob s, and compared five agents at slate size one. The main result then was that the RL advantage grows with s, from minus 4 to plus 11 percent. After the mid-semester I fixed the HIST loss and added a second seed, extended the RL agent to slates with an exact batched solver, ran it at slate sizes 3 and 5, and produced the regime map, where the advantage reaches plus 47 percent. The feedback at the mid-semester was to know the theory in depth, so I wrote out full proofs, I use s equal to zero as a built-in control for the theory, and I tested the slate-size conjecture."

## Explanation

Row by row:

- **Theory.** Before: the problem statement as an MDP, Lemma 1 (supervised = myopic), Propositions 1 and 2. After: the slate-size idea was only a conjecture with a toy model; now it is tested by experiment (not proved).
- **Reproduction 1.** Before: one seed, HIST head broken (it scored about 0.15 NDCG@20). After: loss fixed by predicting log(1 + n) instead of n, second seed added. A **seed** is the random number that sets initial weights and data order; running several seeds shows how much results move by chance.
- **Reproduction 2.** Lee and Oh's synthetic MDP; already done, unchanged.
- **Simulator.** Built before; after mid-semester it is run with slates of 3 and 5.
- **Agents.** Before: five agents at K = 1 (supervised, SQN-style, CQL, MNL-Q, DQN). After: MNL-Q for slates with a "batched exact solver" (it finds the best slate exactly, for many users at once).
- **Main result.** Before: one line of numbers (K = 1). After: a 3 × 4 grid over K and s.
- **Delivery.** Report, slides and demo v0 before; LaTeX report, these slides and the theory handbook after.

## Terms on this slide

- **Formulation:** writing the problem precisely in mathematics (here, as an MDP).
- **Lemma:** a small proved result used to prove bigger ones. **Proposition:** a proved result of medium importance. **Conjecture:** a claim believed true but not proved.
- **Reproduction:** re-running a published paper's experiment to check its result.
- **Seed:** the starting number of the random number generator; different seeds give different random initialisations.
- **HIST head:** an extra output that predicts how many interactions the session has had so far (no RL involved).
- **Loss scale:** how large a loss term is numerically; a much larger term dominates training.
- **log(1 + n):** the logarithm of one plus the count, which compresses large counts into small numbers.
- **Strength knob s:** the simulator parameter that sets how strongly a user's clicks affect their future (0 = not at all, 1 = strongest).
- **SQN-style, CQL, MNL-Q, DQN:** the agents compared (defined on slide 9).
- **Batched exact solver:** an algorithm that finds the truly best slate, for many users at once.
- **Regime map:** a grid showing in which settings (K, s) RL beats supervised, and by how much.
- **Theory handbook:** the separate document with all proofs and concepts.

## Formulas

**The HIST fix.** HIST regresses the number $n$ of interactions so far in the session. The total loss is CE plus the HIST loss:

$$\text{Before: } \mathcal{L} = \mathcal{L}_{\text{CE}} + (\hat{n} - n)^2 \qquad \text{After: } \mathcal{L} = \mathcal{L}_{\text{CE}} + \big(\hat{n} - \log(1+n)\big)^2$$

With $n$ in the tens, $(\hat n - n)^2$ can be in the hundreds, while $\mathcal{L}_{\text{CE}}$ is around $\log(70{,}852) \approx 11$ at the start. The log keeps the target small (for $n = 50$, $\log 51 \approx 3.9$), so the CE head is no longer drowned out.

**Mean ± std over seeds** (used in every table): for results $x_1, \dots, x_m$ from $m$ seeds,

$$\bar{x} = \frac{1}{m}\sum_{i=1}^{m} x_i, \qquad \text{std} = \sqrt{\frac{1}{m}\sum_{i=1}^{m} (x_i - \bar{x})^2}$$

## Likely questions

- **What exactly is new after mid-semester?** Three things: the slate MNL-Q agent with the exact batched assortment solver, the regime map (36 runs), and the repaired HIST reproduction with a second seed.
- **Why only two seeds on RetailRocket?** Each run needs a GPU; I ran them on Colab. Two seeds already show a spread below 0.005 NDCG, much smaller than the gaps I claim, but the paper used five and I list this as a limitation.

---

# Slide 4: One model for both: combinatorial MDP with MNL choice

## Script

"This is the formulation, and it is the key idea of the project. I use the combinatorial MDP of Lee and Oh. At each step the state is s, the recommender shows a slate A of up to K items, and the user either picks one of them or picks the outside option a-zero, which means no click. The pick follows the multinomial logit model: item a is picked with probability e to the v of a, divided by one plus the sum over the slate. The important part is the third bullet: the next state depends on which item the user picked. That is how long-term effects enter. Because of the choice model, the value of a whole slate is just the probability of each pick times the value of that pick. And Lemma 1 says that a supervised model that shows its top-K items is exactly the gamma equals zero, myopic, policy of this MDP. So 'supervised versus RL' becomes 'gamma zero versus gamma greater than zero' inside one model, and I only need to learn values of single items, not of every possible slate."

## Explanation

**The pieces.**

- **State s:** the user and their situation (recent clicks; in the simulator also hidden satisfaction and fatigue).
- **Slate A:** a set of at most K items out of the catalogue.
- **Outside option a₀:** "the user clicks nothing". It is always available; its utility is fixed at 0, which is the "1 +" in the denominator.
- **Choice probability** P(a | s, A) = e^v(s,a) / (1 + Σ_{a' in A} e^v(s,a')). Example: one item with utility v = 0 gives e⁰ = 1, so P(click) = 1/(1+1) = 0.5. Two such items: each is picked with 1/3, no click with 1/3.
- **Transitions depend on the pick.** If the user clicks junk, their satisfaction falls and they are more likely to leave. That dependence is what an RL agent can plan around.

**Slate value.** Write Q̄(s, a) for the value of the user picking item a (reward now + γ × future value after that pick). Then the value of showing slate A is

Q(s, A) = Σ over a in A plus a₀ of P(a | s, A) × Q̄(s, a).

In words: average the item values, weighted by how likely each one is to be picked. This is why the problem is **tractable**: with 500 items and K = 5 there are more than 10¹¹ possible slates, but we only learn one value per item and compute the slate value from the formula.

**Lemma 1 (supervised top-K = myopic).** Take reward 1 per click and γ = 0. Then the slate value is just the click probability, W / (1 + W), where W = Σ e^v over the slate. This function increases with W, so the best slate is the one with the largest W, which is the K items with the largest utilities. A supervised next-click model trained with cross-entropy (a softmax over items) learns the utilities up to a constant shift, and a shift does not change the ranking. So its top-K is the myopic slate. **This is what lets me say "supervised = γ = 0".**

**Combinatorial** means the action is a combination (a set) of items, so the number of actions explodes with K.

## Terms on this slide

- **Combinatorial MDP:** an MDP whose action is a set (combination) of items, not one item.
- **MNL (multinomial logit):** the choice model where each option is chosen with probability proportional to e^utility.
- **State s:** the situation the recommender is in (user, recent clicks, hidden satisfaction).
- **Outside option a₀:** "no click"; always available, utility 0.
- **Utility v(a):** how attractive an item is to this user now; higher means more likely to be clicked.
- **e^v:** the exponential of the utility; called the item's **weight** or attraction.
- **Slate value Q(s, A):** expected return of showing slate A in state s.
- **Item value Q̄(s, a):** expected return if the user picks item a.
- **Myopic policy:** the policy that maximises only the immediate reward (γ = 0).
- **Top-K:** the K items with the highest scores.
- **Tractable:** computable in reasonable time.
- **Assortment optimisation:** finding the best set of items to offer under a choice model.

## Formulas

**The MDP.** A tuple $(\mathcal{S}, \mathcal{I}, \mathcal{A}_K, p, r, H)$: states $\mathcal{S}$; items $\mathcal{I} = \{a_0, a_1, \dots, a_N\}$ with $a_0$ = no click; slates $\mathcal{A}_K = \{A \subseteq \mathcal{I}\setminus\{a_0\} : |A| \le K\}$; transition $p(s' \mid s, a)$ and reward $r(s,a)$ **after the user picks $a$**; horizon $H$.

**Choice** (MNL), with $w_a = e^{v(s,a)}$ and $w_0 = 1$:

$$P(a \mid s, A) = \frac{w_a}{1 + \sum_{a' \in A} w_{a'}}$$

**Item-level value** (value of the user picking item $a$):

$$\bar{Q}_h(s,a) = r_h(s,a) + \gamma\, \mathbb{E}_{s' \sim p_h(\cdot \mid s,a)} \big[ V_{h+1}(s') \big]$$

**Slate-level value** (average of item values, weighted by pick probability):

$$Q_h(s,A) = \sum_{a \in A \cup \{a_0\}} P(a \mid s, A)\, \bar{Q}_h(s,a) = \frac{\bar{Q}_h(s,a_0) + \sum_{a \in A} w_a \bar{Q}_h(s,a)}{1 + \sum_{a \in A} w_a}$$

**Best slate = assortment optimisation** (a ratio of two linear functions of which items are in $A$):

$$\max_{A \subseteq \mathcal{I}, |A| \le K} \; \frac{w_0 q_0 + \sum_{a \in A} w_a q_a}{w_0 + \sum_{a \in A} w_a}, \qquad q_a = \bar{Q}(s,a)$$

**Lemma 1, the key line.** With $r = 1$ for a click and $\gamma = 0$, $\bar{Q}(s,a) = 1$ for items and $0$ for $a_0$, so

$$Q(s,A) = \frac{W(A)}{1 + W(A)}, \quad W(A) = \sum_{a \in A} e^{v(s,a)}, \qquad \frac{d}{dW}\,\frac{W}{1+W} = \frac{1}{(1+W)^2} > 0.$$

Increasing in $W$, so pick the $K$ largest $e^{v}$, i.e. the $K$ largest utilities. Shift invariance of softmax: $\dfrac{e^{z_i + c}}{\sum_j e^{z_j + c}} = \dfrac{e^{c} e^{z_i}}{e^{c} \sum_j e^{z_j}} = \dfrac{e^{z_i}}{\sum_j e^{z_j}}$, so CE identifies utilities only up to $c$, which does not change the ranking.

**Size of the action space** (why we never enumerate slates): $\binom{500}{5} \approx 2.6 \times 10^{11}$.

## Likely questions

- **Why MNL and not some other choice model?** It is the standard discrete-choice model, it has a closed form, it includes "no click" naturally, and it makes the slate value a ratio of sums, which makes the best slate solvable exactly. Lee and Oh's theory is built on it.
- **Is a real supervised model exactly myopic?** Only if it learns the true utilities (up to a constant). In practice it learns them with error from biased logs, so it approximates the myopic policy. The lemma says what it is *aiming* at.
- **Why "up to an additive constant"?** Softmax: adding the same number c to every score multiplies every e^score by e^c, which cancels in the ratio. So only differences of utilities are identified, and ranking only needs differences.
- **Doesn't the "no click" option break the shift invariance?** The outside option has utility fixed at 0, so a shift does change the absolute click probability, but not the ranking of items, which is all Lemma 1 needs.
- **Where does γ come in?** Inside Q̄(s, a) = r(s, a) + γ × E[V(next state)]. With γ = 0 only r matters, which gives Lemma 1.

---

# Slide 5: When RL can and cannot help

## Script

"Two propositions bound when RL can help. Proposition 1 says the myopic policy can be arbitrarily bad. Take two items: a good item, after which the user stays, and a junk item, after which the user leaves, and make the junk item more attractive. The myopic policy always shows junk, so it gets at most one click before the user leaves. Always showing the good item gets c-g clicks per step for H steps. If the session is long enough, the ratio exceeds any number n you name. This is the mirror image of Labarca et al.'s Theorem 4.3, which says the RL-optimal policy can be arbitrarily bad at next-item prediction. Proposition 2 is the other direction: if the next state does not depend on what the user picks, then the future value is the same constant for every slate, and the myopic slate is optimal for every gamma. In my simulator, s equal to zero is exactly this case, so it is a built-in control. Together: RL can only help if what the user picks changes their future. Proposition 2 is a sufficient condition for no advantage, not an if-and-only-if."

## Explanation

**Proposition 1 (myopic can be arbitrarily worse).** Precise statement: for every n > 1 there is an MDP of this type, with reward 1 per click and γ = 1, where the optimal value is more than n times the myopic value.

Proof in steps:

1. Two states: **on** (user is here) and **off** (user has left; nothing more happens).
2. K = 1, two items: good g and junk j, with v_j > v_g, so the junk item is more clickable. Write c_x = e^v_x / (1 + e^v_x) for the click probability of item x alone. Then c_j > c_g.
3. Clicking j sends the user to **off**. Clicking g, or not clicking, keeps them **on**.
4. Myopic policy: by Lemma 1 it shows the most clickable item, j, every time. The user clicks at most once, then leaves. Value ≤ 1.
5. Always showing g: the user never leaves, and gets c_g clicks per step on average, so H × c_g clicks in H steps.
6. Choose H > n / c_g. Then H × c_g > n ≥ n × (myopic value). Done.

Illustration (my own numbers, not from the results): if c_g = 0.3 and H = 30, the good policy gets 9 clicks on average, the myopic one at most 1.

**"Dual of Labarca et al. Theorem 4.3".** Their theorem: a policy that is optimal for long-term reward can be arbitrarily bad at predicting the next item. Mine: a policy that is optimal for the next click can be arbitrarily bad at long-term reward. Together they say neither objective dominates the other; which model "wins" depends on the metric and the dynamics.

**Proposition 2 (no advantage without dependence).** If the next-state distribution is the same whatever the user picks (including no click), then the myopic policy is optimal for every γ.

Proof: the future part of every item value is the same number c(s) = γ × Σ p(s' | s) V*(s'), because p does not depend on the item. So Q(s, A) = Σ P(a | s, A) × (r(s, a) + c(s)) = [Σ P(a | s, A) r(s, a)] + c(s), since the choice probabilities sum to 1. The constant c(s) is the same for every slate, so maximising Q is the same as maximising immediate reward. That is the myopic slate.

**"Sufficient, not if-and-only-if".** Independence guarantees no advantage. Dependence does not guarantee an advantage: the dependence could exist but happen to agree with the myopic choice (for example if the most clickable item is also the one that keeps users).

**The corollary** is the first axis of the regime map: the strength of the dependence (our knob s).

## Terms on this slide

- **Arbitrarily bad:** worse than any fixed factor you name; there is no bound on how bad.
- **Good item / junk item:** in the proof, an item after which the user stays / leaves.
- **c_g:** probability the good item is clicked when shown alone.
- **H:** horizon, the maximum number of steps.
- **Dual:** the mirror-image statement (swapping the roles of the two objectives).
- **Labarca et al. Theorem 4.3:** an RL-optimal policy can be arbitrarily bad at next-item prediction.
- **Continuation value:** the expected value of the future after the current step.
- **Control:** a setting where the effect is switched off, to check that nothing appears when nothing should.
- **Sufficient condition:** if it holds, the conclusion holds; the converse need not be true.

## Formulas

**Proposition 1 statement.** For every $n > 1$ there is a combinatorial MDP with MNL choice, unit click rewards and $\gamma = 1$ such that

$$V^*_1(s_1) > n \cdot V^{\text{my}}_1(s_1).$$

**Proof quantities.** Single-item click probabilities ($K=1$):

$$c_x = \frac{e^{v_x}}{1 + e^{v_x}}, \qquad v_j > v_g \;\Rightarrow\; c_j > c_g$$

$$V^{\text{my}}_1 \le 1 \quad (\text{junk: one click, then the user is off}), \qquad V^{\text{good}}_1 = H\, c_g \quad (\text{good item every step})$$

$$H > \frac{n}{c_g} \;\Rightarrow\; \frac{V^*_1}{V^{\text{my}}_1} \ge \frac{H c_g}{1} > n.$$

**Proposition 2 statement.** If $p_h(\cdot \mid s, a) = p_h(\cdot \mid s)$ for all $a$ (including $a_0$), the myopic policy is optimal for every $\gamma \in [0,1]$.

**Proof in three lines.** Define the item-independent constant

$$c_h(s) = \gamma \sum_{s'} p_h(s' \mid s)\, V^*_{h+1}(s').$$

Then for every slate $A$:

$$Q^*_h(s,A) = \sum_{a \in A \cup \{a_0\}} P(a \mid s,A)\,\big(r_h(s,a) + c_h(s)\big) = \sum_{a} P(a \mid s,A)\, r_h(s,a) \;+\; c_h(s) \underbrace{\sum_a P(a \mid s,A)}_{=1}$$

$$\Rightarrow\; \arg\max_A Q^*_h(s,A) = \arg\max_A \sum_a P(a \mid s,A)\, r_h(s,a) = \text{myopic slate}.$$

## Likely questions

- **Is γ = 1 allowed in Proposition 1?** Yes, because the episode has a finite horizon H, so the sum is finite.
- **Why does the proof use K = 1?** It is the simplest counterexample; one is enough to show "can be arbitrarily bad". With bigger slates the same construction works if all slots go to junk.
- **Give a case where the pick affects the future but RL still does not help.** If the most clickable item is also the one that makes users stay, the myopic choice is already the long-term-optimal one. So dependence is necessary for an advantage but not sufficient.
- **How does Proposition 2 show up in the data?** At s = 0 RL is about 4% *worse* for every K (−4.3%, −3.7%, −4.5%). That is the cost of estimation noise when there is nothing to plan for.
- **Does the proof need MNL?** Proposition 2 only uses that choice probabilities sum to one; it holds for any choice model. Proposition 1 uses MNL only to compute click probabilities.

---

# Slide 6: Reproduction 1: Labarca et al. on RetailRocket

## Script

"The first reproduction is Labarca, Parra and Toro Icarte, ICML 2024, 'On the unexpected effectiveness of RL for sequential recommendation'. They take a standard sequential model and add extra heads. SQN adds a Q-learning head. EVAL and HIST add heads that involve no RL at all. Their finding is that all of them help about equally, so the gain comes from learning a better representation, not from RL. I reproduced this on RetailRocket with two seeds. On SASRec it reproduces: SQN, EVAL and HIST all beat plain cross-entropy by 7 to 8 percent in purchase NDCG at 20, and the two non-RL heads match SQN. On GRU4Rec I see no gain, so that part does not reproduce. HIST was broken at the mid-semester because it regressed a raw count whose scale swamped the main loss; predicting log of one plus n fixed it. My absolute numbers are about twice the paper's, and I traced that to the data: 67 percent of purchases are the item the user viewed just before. So I compare the heads relative to each other, not to the paper's absolute values."

## Explanation

**The dataset.** RetailRocket is a public e-commerce log. A "view" is treated as a click, an "add-to-cart" as a purchase. Sessions and items with at most two interactions are removed and the data is split 80/10/10 by time. Our statistics match the paper: 195,524 sessions, 70,852 items, 57,269 purchases.

**The two base models.**

- **GRU4Rec:** a recurrent neural network (GRU). It reads the session's items one by one and keeps a running summary.
- **SASRec:** a self-attention (Transformer-style) model. Each position looks at all earlier items and weighs the relevant ones. "Causal" means it never looks at future items.

Both read the last 10 items (hidden size 64) and output a score for every item.

**The heads** (extra outputs trained together with the base model; all share the same item representation):

- **CE:** the plain supervised model, cross-entropy on the next item.
- **SQN** (Xin et al. 2020): adds a Q-learning head trained by TD with reward 1 for a click and 5 for a purchase. Important: recommendations still come from the CE head. The Q head only changes how the shared layers are trained.
- **EVAL:** adds a head that regresses the observed discounted return (a number computed from the data, no bootstrapping, no RL).
- **HIST:** adds a head that predicts how many interactions the session has had so far. Clearly not RL.

**Why EVAL and HIST matter.** If heads with no RL help as much as SQN, then SQN's gain is not because it learned a better long-term policy. It is because an extra prediction task forced the shared layers to learn more useful features (**representation learning**, an "auxiliary task" effect).

**The metrics.** For each test case there is one true next item (the one purchased).

- **HR@k (hit rate):** fraction of test cases where the true item is in the model's top k.
- **NDCG@k:** like HR but rewards a higher position. If the true item is at rank p (1 = top) and p ≤ k, the score is 1 / log₂(p + 1); otherwise 0. Rank 1 scores 1.0, rank 2 scores 0.63, rank 3 scores 0.5. Averaged over test cases. "Normalised" means divided by the best possible score, which is 1 here because there is one relevant item.
- **"Full ranking"**: the true item is ranked against all 70,852 items, not against a small sample.

**The numbers (purchase NDCG@20, mean of 2 seeds).**

- SASRec: CE 0.414; SQN 0.448 (+8.2%); EVAL 0.449 (+8.5%); HIST 0.445 (+7.5%).
- GRU4Rec: CE 0.341; SQN 0.325 (−4.7%); EVAL 0.341 (0%); HIST 0.343 (+0.6%).
- Seed-to-seed spread is below 0.005, so the SASRec gains (about 0.03) are well outside noise.

**The HIST bug.** Raw interaction counts can be in the tens or hundreds. Squared error on those numbers is huge compared to the CE loss, so the gradient was dominated by the HIST head and the recommendation quality collapsed (about 0.15 at mid-semester). log(1 + n) brings the target into a small range.

**Why our numbers are 2× the paper.** 67% of purchase targets in our test set are the item viewed immediately before (view, then add to cart), and 73% are somewhere in the 10-item history. A model learns "recommend what was just viewed" and scores very well on purchases. The protocol is followed; the difference is in the data preparation detail. So only relative comparisons between heads are meaningful.

**Theorem 4.4 of the paper** (from the notes): CE is optimal for next-item metrics like NDCG, so any gain from an RL head on these metrics cannot come from a better policy. It must come from representation.

## Terms on this slide

- **RetailRocket:** a public e-commerce dataset of views, add-to-carts and purchases.
- **SASRec:** Self-Attentive Sequential Recommendation, a Transformer-style model over the recent items.
- **GRU4Rec:** a recurrent neural network (GRU) model for session recommendation.
- **GRU:** gated recurrent unit, a type of recurrent network that reads a sequence one step at a time.
- **Self-attention:** each position computes a weighted mix of earlier positions, with learned weights.
- **CE:** the plain model trained with cross-entropy on the next item.
- **SQN:** Self-supervised Q-learning (Xin et al., 2020); adds a Q-learning head trained by TD.
- **EVAL:** a head that predicts the observed discounted return of the session from this point; no RL.
- **HIST:** a head that predicts the number of past interactions in the session; no RL.
- **Head:** an extra output layer on top of the shared network.
- **Representation learning:** learning useful internal features; extra tasks can improve them.
- **NDCG@20:** Normalised Discounted Cumulative Gain in the top 20; rewards ranking the true item high.
- **HR@k:** hit rate, whether the true item is in the top k.
- **Purchase metrics:** metrics computed only on steps where the true next event is a purchase.
- **Theorem 4.4 (Labarca et al.):** CE is optimal for next-item metrics.

## Formulas

**Heads and losses** (shared encoder output $\mathbf{e}_t$ for the session prefix; all heads read it):

- CE head: $\mathcal{L}_{\text{CE}} = -\log \dfrac{e^{z_{i^{\text{true}}}}}{\sum_j e^{z_j}}$
- SQN head (TD, reward $r = 1$ for click, $5$ for purchase, $\gamma = 0.5$; double-DQN selection):
$$y = r + \gamma\, Q_{\text{target}}\big(s', \arg\max_{a'} Q_\theta(s',a')\big), \qquad \mathcal{L}_{\text{SQN}} = \big(Q_\theta(s,a) - y\big)^2$$
- EVAL head (regress the observed discounted return, no bootstrapping): $\mathcal{L}_{\text{EVAL}} = \Big(\hat{G}_t - \sum_{k \ge 0} \gamma^k r_{t+k}\Big)^2$
- HIST head: $\mathcal{L}_{\text{HIST}} = \big(\hat{n}_t - \log(1 + n_t)\big)^2$

Total: $\mathcal{L} = \mathcal{L}_{\text{CE}} + \mathcal{L}_{\text{head}}$. Recommendations always come from the CE scores $z$.

**Metrics.** For test case $u$ with true item at rank $p_u$ (1 = top) among all items, over $|U|$ test cases:

$$\text{HR@}k = \frac{1}{|U|}\sum_{u} \mathbb{1}[p_u \le k], \qquad \text{NDCG@}k = \frac{1}{|U|}\sum_{u} \frac{\mathbb{1}[p_u \le k]}{\log_2(p_u + 1)}$$

(The ideal DCG is $1/\log_2 2 = 1$ with one relevant item, so no extra normalisation is needed.)

**Relative gain** (e.g. SASRec-SQN over CE): $\dfrac{0.448 - 0.414}{0.414} = +8.2\%$.

## Likely questions

- **If RL is not the reason for the gain, why reproduce this?** It brackets the question: on benchmark next-item metrics, RL heads help, but not because of RL. To see a real RL effect you need a long-term metric and choice-dependent dynamics, which the next reproduction and the simulator provide.
- **Why does GRU4Rec not reproduce?** I do not have a confirmed reason. Possible causes: only 2 seeds, the repeat-purchase shortcut making the base model already strong (GRU CE is 0.341 against 0.145 in the paper), and a deviation in my SQN (Polyak-averaged target network with double-DQN action selection instead of two alternating networks). I report it as not reproduced.
- **What is γ for SQN here?** 0.5, as in the paper. Learning rate 0.005, batch 256, model selected on validation purchase NDCG@20.
- **Why NDCG@20 and not NDCG@5?** Both are in `results/nip_table.md`; the slide shows @20 because that is the paper's headline metric. At @5 the picture is the same: SASRec CE 0.390 vs SQN 0.428, EVAL 0.427, HIST 0.421.

---

# Slide 7: Reproduction 2: Lee and Oh synthetic budget MDP

## Script

"The second reproduction is Lee and Oh, ICML 2025, combinatorial RL with preference feedback. Their test is a small 'online shopping with a budget' MDP where the next state depends on what the user buys. I compare four policies: the exact optimal policy, computed by dynamic programming; a myopic learner that only maximises the immediate reward; LSVI-UCB, which treats every possible slate as a separate action; and their algorithm, MNL-VQL. Over 5 seeds and 30,000 episodes, MNL-VQL is within 1 percent of optimal for 10, 20 and 40 items. The myopic learner is 25 to 37 percent below optimal because it ignores how the pick changes the next state. LSVI-UCB does no better than myopic at 10 items, because the number of slates explodes; at 40 items it was not even feasible to run. This is the first clean example of RL beating myopic when transitions depend on the choice, and it is why I built on their formulation."

## Explanation

**The environment** (`rlrec/sim/budget_env.py`, from the paper's appendix):

- 5 budget levels (states), horizon H = 5 steps, slates of up to 5 real items plus the outside option (the paper calls this M = 6).
- Buying item i in budget state j gives a reward that grows with both i and j. After a purchase, the budget goes up with probability 1 − i/N and down with probability i/N.
- **Buying nothing gives 0 reward but raises the budget for sure.** So "no click" has long-term value. A myopic seller sells now; a far-sighted one sometimes waits and sells at a higher budget later. That is why myopic loses here.

**The four policies.**

- **Optimal:** computed exactly by backward dynamic programming with the true model and the exact slate solver. It is the ceiling.
- **Myopic:** learns the MNL choice parameters online and offers the slate with the best immediate reward.
- **LSVI-UCB:** a standard optimistic RL method that treats every slate as one separate action. With N = 10 and up to 5 items there are 637 slates; with N = 20 there are 21,699; with N = 40 there are 760,098, so it was skipped.
- **MNL-VQL (Lee and Oh):** learns the choice model online (online mirror descent), learns *item-level* values, and builds the slate by assortment optimisation. It keeps optimistic and pessimistic value estimates and switches between them by the paper's rules.

**Optimism ("UCB", upper confidence bound).** When unsure about an action's value, act as if it is as good as it could plausibly be. This makes the agent try uncertain actions and learn about them, which is a standard way to explore.

**The numbers** (mean return over the last 2,000 of 30,000 episodes, 5 seeds; % of optimal in brackets):

| N | Optimal | Myopic | LSVI-UCB | MNL-VQL |
|---|---|---|---|---|
| 10 | 0.680 | 0.513 (75%) | 0.513 (75%) | 0.678 (99.7%) |
| 20 | 0.719 | 0.524 (73%) | 0.546 (76%) | 0.718 (99.9%) |
| 40 | 0.705 | 0.444 (63%) | not run | 0.706 (100%) |

"25 to 37% below optimal" is 1 − 0.513/0.680 = 25% up to 1 − 0.444/0.705 = 37%.

**Why it scales.** MNL-VQL learns one value per (state, item), so its size grows with N, not with the number of slates. Same reason as on slide 4.

## Terms on this slide

- **Synthetic MDP:** a small artificial environment where the exact optimum can be computed.
- **Budget MDP:** Lee and Oh's "online shopping with a budget" environment.
- **N items:** number of items in the catalogue.
- **Optimal:** the exact best policy, computed with the true model by dynamic programming.
- **Dynamic programming:** computing values backwards from the last step using the Bellman equation.
- **Myopic (learner):** maximises the immediate reward while learning the choice model online.
- **LSVI-UCB:** Least-Squares Value Iteration with Upper Confidence Bound; an optimistic RL method that treats every slate as a separate action.
- **MNL-VQL:** Lee and Oh's algorithm: MNL choice learning + item-level Value Q-Learning with optimistic and pessimistic estimates.
- **UCB / optimism:** act as if uncertain actions are as good as they plausibly could be, to explore.
- **Online mirror descent (OMD):** the online update used to learn the MNL parameters.
- **Episode:** one run from start to horizon. **Return:** total reward in an episode.

## Formulas

**Budget MDP** (Lee and Oh, Appendix G; $|S| = 5$ budget levels, $H = 5$, at most 5 items per slate). Buying item $a_i$ in budget state $s_j$:

$$r(s_j, a_i) = \frac{1}{H}\left(\frac{i}{100N} + \frac{j}{|S|}\right), \qquad s' = \begin{cases} \text{budget up} & \text{w.p. } 1 - i/N \\ \text{budget down} & \text{w.p. } i/N \end{cases}$$

No purchase ($a_0$): reward 0, budget goes up for sure. So $a_0$ has long-term value, which the myopic learner ignores.

**Utilities are linear** in item features $x_a \in \mathbb{R}^5$: $v(a) = x_a^\top \theta$, with $\theta$ learned online.

**Optimal policy** by backward dynamic programming ($\gamma = 1$), for $h = H, \dots, 1$:

$$V^*_{H+1} \equiv 0, \qquad V^*_h(s) = \max_{|A| \le K} \sum_{a \in A \cup \{a_0\}} P(a \mid s,A)\Big(r(s,a) + \sum_{s'} p(s' \mid s,a) V^*_{h+1}(s')\Big)$$

**Optimism (UCB).** Act on an upper bound instead of the estimate, e.g. the myopic learner's bonus $\hat{r}(s,a) + \beta/\sqrt{n(s,a) + 1}$, where $n(s,a)$ counts visits; rarely tried actions look better, so they get tried.

**Number of slates LSVI-UCB must treat as separate actions:** $\sum_{k=1}^{5}\binom{N}{k}$ = 637 ($N=10$), 21,699 ($N=20$), 760,098 ($N=40$).

**Percent of optimal:** e.g. myopic at $N=40$: $0.444 / 0.705 = 63\%$, i.e. $37\%$ below optimal.

## Likely questions

- **MNL-VQL is slightly above optimal at N = 40 (0.706 vs 0.705). How?** Sampling noise: these are averages of 2,000 random episodes, and the standard deviations are about 0.06. It is within noise of optimal, not better.
- **What deviations from the paper did you make?** Linear-MDP features taken directly as the true transition probabilities plus reward (same dimension, 6); 5 instances instead of 10; one choice parameter shared across steps; tuned bonus sizes instead of the theoretical constants; re-planning every 5 episodes for speed; unweighted regression (σ̄ = 1), as in the paper's own experiments.
- **Why is LSVI-UCB sometimes equal to or below myopic?** It has not finished exploring 637 slates × 5 states × 5 steps in 30,000 episodes. Every unexplored slate is treated optimistically, so it keeps trying bad ones.
- **Is this online or offline?** Online: all agents learn by interacting with the environment. My simulator agents (next slides) are mainly offline.

---

# Slide 8: MovieLens-1M simulator with a long-term-effect knob s

## Script

"To study when RL wins, I need an environment where I can control how much the user's choice affects their future. So I built a user simulator on MovieLens-1M. Each user's preferences come from matrix factorisation of the real ratings. The 25 percent of movies with the lowest average rating are marked as junk and given a click bonus, so they act like clickbait. Users choose with the MNL model. They have a hidden satisfaction that rises after good clicks and falls after junk clicks. Each step they leave with probability 0.05 plus 0.4 times s times one minus satisfaction, and after a junk click they leave with an extra probability of 0.3 times s. So s is a knob: at s equal to zero nothing the user picks changes their future, which is exactly Proposition 2, our control; at s equal to one the long-term effects are strongest. The agents only see what a real recommender would see: the user id, the last 10 clicks and the step number. They never see satisfaction or which movies are junk. I should be clear about the limit: these dynamics are assumed, not learned from data. That is exactly why s is a knob."

## Explanation

**Why a simulator at all?** Long-term effects can only be measured by trying a new policy and watching what users do afterwards. Logged data cannot tell you what would have happened under a different policy. A simulator lets us run each policy on the same users and count clicks. KuaiRec, planned originally, could not be downloaded from my environment, so MovieLens-1M (also used by Lee and Oh) replaced it.

**Matrix factorisation (ALS, rank 32).** Each user and each movie gets a vector of 32 numbers; the predicted rating is the dot product of the two. ALS (alternating least squares) is the fitting method. This gives a predicted rating r̂(u, i) for every user and each of the 500 most-rated movies.

**The utility used by the choice model** (`rlrec/sim/user_sim.py`):

v(u, i) = −2 + (r̂(u, i) − 3.5) + 1 × junk(i) − s × 1.5 × fatigue overlap.

- −2 is a base level so that clicks are not too easy.
- Better-predicted movies are more attractive.
- Junk movies get +1 (clickbait).
- Fatigue: watching the same genres repeatedly lowers the utility of more of those genres (only when s > 0).

**The dynamics** (all scaled by s):

- Satisfaction σ starts at 0.6 and stays between 0 and 1.
- After clicking a movie of normalised quality q = (r̂ − 1)/4: σ changes by s × 0.4 × (q − 0.6). Good movies raise it, poor ones lower it.
- After a junk click: σ falls by an extra s × 0.15, and the user leaves immediately with probability 0.3 × s.
- Each step: leave with probability 0.05 + 0.4 × s × (1 − σ). Sessions are capped at 30 steps.

At **s = 0**: leaving is a constant 5% per step whatever happens, and fatigue does not enter the utility. The pick changes nothing about the future, so Proposition 2 applies, and the myopic policy is optimal. Average session length is then 15.7 steps for every policy (visible in the tables).

**What the agents see.** User id, last 10 clicks, step index, plus user and item vectors from a *separate* rating model fitted on a random half of each user's ratings (it plays the role of the platform's history data; its per-user correlation with the simulator's true ratings is 0.77). Never satisfaction, fatigue or the junk flag. This makes the problem honest: the agent must *infer* that some items make users leave.

**The sanity check** (`results/sim_sanity.md`): two oracles that know the true model. The *myopic oracle* ranks by true current utility; the *quality oracle* ranks by predicted rating among non-junk movies.

| Setting | Myopic oracle | Quality oracle |
|---|---|---|
| s = 0, K = 1 | 6.19 | 4.95 |
| s = 0.25, K = 1 | 3.24 | 3.29 |
| s = 0.25, K = 5 | 5.50 | 7.90 |
| s = 1, K = 5 | 2.40 | 6.03 |

At s = 0 myopic wins (as Proposition 2 says); as soon as s > 0 quality catches up and then wins, and the gap is bigger for K = 5. So the simulator behaves as designed before any learning is involved.

## Terms on this slide

- **MovieLens-1M:** a public dataset of about 1 million movie ratings by 6,040 users.
- **Simulator:** a program that imitates user behaviour so policies can be tested.
- **Matrix factorisation (ALS):** represents users and movies as vectors whose dot product predicts the rating; ALS = alternating least squares, the fitting method.
- **Junk:** the lowest-rated 25% of movies, given a click bonus (clickbait).
- **Click bonus κ:** extra utility added to junk items (κ = 1).
- **Hidden satisfaction σ:** a number in [0, 1] the agent cannot see; low satisfaction makes leaving more likely.
- **Fatigue:** boredom from seeing the same genres; lowers their utility.
- **Exit / leave probability:** chance the session ends at this step.
- **Held-out users:** users not used for training, used only to evaluate.
- **Oracle:** a policy that uses the true hidden model (impossible in practice; a reference).

## Formulas

All from `rlrec/sim/user_sim.py`. $\hat{r}_{ui}$ = predicted rating (ALS, rank 32), $s$ = strength.

**Matrix factorisation:** $\hat{r}_{ui} = \mathbf{p}_u^\top \mathbf{q}_i$, with $\mathbf{p}_u, \mathbf{q}_i \in \mathbb{R}^{32}$ fitted to the real ratings.

**Utility (enters the MNL choice):**

$$v(u,i) = \underbrace{-2}_{b_0} + \underbrace{1.0}_{\beta_r}\,(\hat{r}_{ui} - 3.5) + \underbrace{1.0}_{\kappa}\cdot \text{junk}_i - s \cdot \underbrace{1.5}_{\lambda_f}\cdot \text{overlap}(\mathbf{f}, \text{genres}_i)$$

**Normalised quality:** $q_{ui} = (\hat{r}_{ui} - 1)/4 \in [0,1]$.

**Satisfaction update after a click** ($\sigma_1 = 0.6$, clipped to $[0,1]$):

$$\sigma \leftarrow \text{clip}\Big(\sigma + s \cdot 0.4\,(q_{ui} - 0.6) \;-\; \text{junk}_i \cdot s \cdot 0.15,\; 0,\; 1\Big)$$

**Genre fatigue after a click:** $\mathbf{f} \leftarrow 0.8\,\mathbf{f} + \text{genres}_i / |\text{genres}_i|$.

**Leaving:**

$$P(\text{leave after a junk click}) = 0.3\,s, \qquad P(\text{leave at a step}) = 0.05 + 0.4\,s\,(1 - \sigma), \qquad H = 30$$

**Check at $s = 0$:** every $s$-term vanishes, so $P(\text{leave}) = 0.05$ every step whatever is clicked, and expected length is about $\sum_{h=1}^{30} 0.95^{h-1} = \dfrac{1 - 0.95^{30}}{0.05} \approx 15.7$ steps, which is exactly the 15.7 in every $s = 0$ row of the tables. This is Proposition 2's condition.

**Behaviour (logging) policy:** with probability 0.7 sample items by a softmax over (negative) popularity rank, with probability 0.3 uniformly at random.

## Likely questions

- **Aren't you just building a world where RL wins?** I built a world where I control *how much* the pick matters, including a setting (s = 0) where RL should *not* win, and it does not (−4%). The claim is about the mechanism ("if choice-dependent dynamics exist, RL can exploit them, and more so with bigger slates"), not about how strong such effects are on Netflix.
- **Why the lowest-rated 25% as junk?** It creates a conflict between clickability and quality, which is the clickbait situation. The fraction is a design choice; I did not ablate it.
- **Why 500 movies?** The 500 most-rated movies have reliable factorisation estimates and keep training fast.
- **How were the logs collected?** A popularity-based behaviour policy (softmax over popularity rank) with 30% uniformly random actions, two sessions per training user, 80% of users for training. Evaluation uses two sessions per held-out user, 3 seeds.

---

# Slide 9: Slate size 1: supervised vs RL

## Script

"First, slate size one: one movie per step. The plot shows clicks per session as s grows, three seeds. At s equal to zero RL is 4 percent worse than supervised. That is what Proposition 2 predicts: there is nothing to plan for, and RL only adds estimation noise. As s grows, the advantage of my MNL-Q agent over supervised goes from minus 4 to plus 1, plus 5 and plus 11 percent. At s equal to one, MNL-Q clicks 43 percent less junk and keeps users longer. One honest negative result: a plain DQN over all 500 items failed, because taking the maximum over hundreds of noisy Q-estimates picks overestimated items. Restricting it to the supervised model's top 20 candidates fixed that, but it then only matches supervised when s is above zero."

## Explanation

**The agents at K = 1.**

- **Supervised (CE):** next-click model trained with the MNL likelihood (no click = outside option), shows the highest click probability. By Lemma 1 it targets the myopic policy.
- **SQN-style:** the same plus a TD-trained Q head as an auxiliary loss (like slide 6).
- **CQL (conservative Q-learning):** offline Q-learning with a penalty that pushes down the Q-values of actions that are not in the log, so the agent does not trust guesses about unseen actions.
- **MNL-Q (mine):** uses the MNL decomposition for one item: Q(s, a) = p(a | s) × Q_c(s, a) + (1 − p(a | s)) × N(s). p is the learned click probability, Q_c the value after a click on a, N the value after no click. Q_c and N are trained by TD on the logs (γ = 0.9).
- **Online DQN:** deep Q-network that learns by interacting with the simulator (ε-greedy exploration, replay buffer, double-DQN targets).
- **References:** popularity, a non-learned "highest estimated rating" heuristic, and the two oracles.

**Clicks per session (3 seeds):**

| Agent | s = 0 | s = 0.25 | s = 0.5 | s = 1 |
|---|---|---|---|---|
| Supervised (CE) | 4.06 | 2.47 | 1.76 | 1.18 |
| MNL-Q (ours) | 3.89 | 2.49 | 1.85 | 1.31 |
| SQN-style | 3.85 | 2.40 | 1.75 | 1.20 |
| CQL | 3.44 | 2.22 | 1.71 | 1.23 |
| DQN (top-20) | 4.37 | 2.46 | 1.77 | 1.18 |
| Popularity | 3.05 | 2.08 | 1.61 | 1.18 |
| Highest est. rating | 4.25 | 2.79 | 2.20 | 1.62 |
| Oracle quality | 4.93 | 3.31 | 2.67 | 2.03 |

Advantage of MNL-Q: 3.89/4.06 → −4%; 2.49/2.47 → +1%; 1.85/1.76 → +5%; 1.31/1.18 → +11%. (The regime map at K = 1 uses the re-run slate code and gives −4.3, −0.7, +4.9, +11.4, the same trend.)

**At s = 1:** MNL-Q's first-slate CTR is a bit lower (0.275 vs 0.299, it gives up some immediate clicks), junk clicks per session 0.33 vs 0.58 (43% less), sessions 5.6 vs 4.6 steps. Supervised is no better than popularity (both 1.18).

**Why plain DQN failed.** With 500 actions, every Q-estimate has noise. The max over 500 noisy numbers is almost always an overestimate (**maximisation bias**), so the agent chases items that only look good. In one tuning run it got about 1.05 clicks per session at s = 1 against 1.21 for supervised in that run. Restricting it to 20 candidates reduces the noise. At s = 0 the top-20 DQN is actually the best learned agent (4.37), for a short-term reason: interacting with the simulator gives it better click estimates than the logs give the supervised model (its CTR is also the highest, 0.304).

## Terms on this slide

- **Clicks per session:** average number of clicks before the user leaves (the long-term metric).
- **MNL-Q:** our agent: Q-learning that uses the MNL decomposition (click probability × value after click + no-click probability × value after no click).
- **Supervised (CE):** next-click model; shows the most clickable item.
- **SQN-style:** supervised model with an extra TD Q-learning head.
- **CQL:** Conservative Q-Learning, offline Q-learning that penalises actions not in the logs.
- **DQN:** Deep Q-Network, Q-learning with a neural network, replay buffer and target network.
- **Double DQN:** DQN where one network picks the best next action and the other evaluates it, to reduce overestimation.
- **ε-greedy:** take a random action with probability ε, else the best-looking one.
- **Replay buffer:** a store of past transitions sampled for training.
- **Top-20 candidates:** the supervised model's 20 best items, among which DQN chooses.
- **Popularity:** always recommend the most popular items.
- **Highest estimated rating:** a non-learned rule that shows the movie with the highest predicted rating.

## Formulas

**MNL-Q at $K = 1$** (one item $a$ shown; $p$ = learned click probability):

$$Q(s,a) = p(a \mid s)\, Q_c(s,a) + \big(1 - p(a \mid s)\big)\, N(s), \qquad p(a \mid s) = \frac{e^{v(s,a)}}{1 + e^{v(s,a)}}$$

**Training targets** (from a logged step $(s, a, \text{click}, r, s', \text{done})$, $\gamma = 0.9$):

$$y = r + \gamma\,(1 - \text{done})\, \max_{a'} Q_{\text{target}}(s', a')$$

$$\mathcal{L} = \underbrace{-\log P(\text{observed choice})}_{\text{MNL log-loss for } v} + \underbrace{\text{click}\cdot\big(Q_c(s,a) - y\big)^2}_{\text{after a click}} + \underbrace{(1-\text{click})\cdot\big(N(s) - y\big)^2}_{\text{after no click}}$$

**CQL** (conservative penalty added to the TD loss, $\alpha = 1$):

$$\mathcal{L}_{\text{CQL}} = \mathcal{L}_{\text{TD}} + \alpha \Big( \log \sum_{a'} e^{Q(s,a')} - Q(s, a_{\text{logged}}) \Big)$$

The log-sum-exp is a soft maximum over all actions; the penalty pushes down actions not in the log and pushes up the logged one.

**Double DQN target** (online network chooses, target network evaluates; reduces maximisation bias):

$$y = r + \gamma\, Q_{\text{target}}\big(s', \arg\max_{a'} Q_\theta(s',a')\big)$$

**Why the max over 500 items is biased:** for noisy estimates $\hat{Q}(a) = Q(a) + \varepsilon_a$ with zero-mean noise,

$$\mathbb{E}\big[\max_a \hat{Q}(a)\big] \;\ge\; \max_a \mathbb{E}\big[\hat{Q}(a)\big] = \max_a Q(a),$$

and the gap grows with the number of actions. Restricting to 20 candidates shrinks it.

**Numbers:** $1.31/1.18 - 1 = +11\%$ at $s=1$; junk reduction $1 - 0.33/0.58 = 43\%$.

## Likely questions

- **+11% is small. Is it significant?** The standard deviations over 3 seeds are about 0.05 (1.31 ± 0.05 vs 1.18 ± 0.05), and the important evidence is the monotone trend from −4% to +11% as s increases, plus the s = 0 control behaving as predicted.
- **Why does CQL do worse at s = 0?** Its conservative penalty keeps it close to the logged (popularity-based) behaviour, which costs clicks when there is nothing long-term to gain. At s = 1 it is slightly better than supervised (1.23).
- **Why is the "highest estimated rating" heuristic so good?** It avoids low-rated movies by construction, and junk is defined as low-rated. So it accidentally encodes the simulator's main long-term rule. It is a limitation (slide 12), not a bug.
- **Why γ = 0.9 and not 1?** A discount below 1 reduces the variance of TD targets and is standard. I did not run a γ ablation; it is in future work.
- **What does "offline" mean for MNL-Q here?** It never interacts with the simulator during training. It learns only from the popularity-policy logs, then is evaluated on held-out users.

---

# Slide 10: New: MNL-Q for slates of K items

## Script

"This is the main method contribution after the mid-semester: MNL-Q for slates of K items. The network has three heads: the click utility v of each item, the value q after a click on that item, and the value n after no click. With w equal to e to the v, the value of a slate is n plus the sum of w times q, divided by one plus the sum of w. To act, I need the best slate, which is an assortment optimisation problem. I solve it exactly, for a whole batch of users at once, by bisection on the optimal value. The reason bisection works is on the right: a slate with value at least lambda exists if and only if n minus lambda, plus the sum of the K largest positive terms w times q minus lambda, is at least zero. That check is cheap, and about 30 iterations give the exact answer up to tolerance. I verified the solver against brute force. The agent is trained offline from logged slates, with a target network."

## Explanation

**The three heads** (one network, `rlrec/agents/slate_agents.py`, input = user id, last 10 clicks, step):

- v(s, a): how attractive item a is (choice utility). Trained with the MNL log-likelihood of what was actually clicked in the logs.
- q(s, a): expected future return if the user clicks a.
- n(s): expected future return if the user clicks nothing.

**Slate value.** This is the formula of slide 4 with the outside option's weight equal to 1:

Q(s, A) = (n + Σ_{a in A} w_a q_a) / (1 + Σ_{a in A} w_a), with w_a = e^v(s, a).

Numerator: each outcome's value times its weight. Denominator: total weight. Dividing gives the probability-weighted average.

**Why finding the best slate is hard.** It is a ratio, so you cannot just pick the K items with the largest q, or the largest w. A very attractive item with mediocre q may raise or lower the average depending on the rest. Trying all slates is impossible (500 choose 5 is about 2.6 × 10¹¹).

**Why bisection works** (the right-hand box). Ask: "is there a slate with value at least λ?"

Q(A) ≥ λ ⟺ n + Σ w_a q_a ≥ λ (1 + Σ w_a) ⟺ (n − λ) + Σ_{a in A} w_a (q_a − λ) ≥ 0.

Now the left side is a *sum*, and each item contributes its own term w_a (q_a − λ). To make the sum as large as possible with at most K items, take the K items with the largest terms, but only the positive ones (adding a negative term only hurts, and slates may have fewer than K items). So the check is: (n − λ) + sum of the K largest positive w_a (q_a − λ) ≥ 0.

If the check passes, the optimum is at least λ; if it fails, the optimum is below λ. So we can **binary search** on λ: start with an interval known to contain the optimum, test the midpoint, keep the half that contains the answer. Each step halves the interval, so 30 steps shrink it by 2³⁰ ≈ 10⁹, which is exact for practical purposes. The slate is then the items selected by the final check. All of this is tensor operations, so it runs for a whole batch at once.

**Charnes–Cooper.** The same problem can be turned into a linear program by a change of variables (Charnes and Cooper, 1962), the standard trick for maximising a ratio of linear functions. I implemented both and checked both against brute force on 300 random instances (`rlrec/slate/assortment.py`).

**Training.** Logs: slates of K items from the same popularity-based behaviour policy (30% random). TD target for q and n: y = reward + γ × (1 − done) × (best slate value of the next state under the target network), γ = 0.9, Adam, learning rate 0.003, 8 epochs, batch 512. The target network is updated by Polyak averaging. The supervised baseline shows its top-K click utilities (the myopic policy of Lemma 1).

## Terms on this slide

- **v (click utility head):** predicts how attractive each item is.
- **q (after-click value head):** predicts future return if the user clicks that item.
- **n (no-click value head):** predicts future return if the user clicks nothing.
- **w = e^v:** the attraction weight of an item.
- **Bisection:** binary search on a number: test the midpoint, keep the half that contains the answer.
- **λ (lambda):** the trial value in the bisection.
- **Brute force:** trying every possible slate; only feasible for small problems, used to check correctness.
- **Offline training:** training only from logged data, without interacting with users.
- **Logged slates:** slates shown by the behaviour policy and recorded with the user's response.
- **Target network:** a slowly updated copy of the network used to compute TD targets.
- **Charnes–Cooper transformation:** a change of variables that turns a ratio of linear functions into a linear program.

## Formulas

**Three heads**, for state $s$ and every item $a$: utility $v(s,a)$, after-click value $q_a = q(s,a)$, after-no-click value $n = n(s)$. Weights $w_a = e^{v(s,a)}$ (items already clicked in the session get $w_a = 0$).

**Slate value:**

$$Q(s,A) = \frac{n + \sum_{a \in A} w_a\, q_a}{1 + \sum_{a \in A} w_a}$$

**Bisection test.** For a guess $\lambda$:

$$Q(s,A) \ge \lambda \iff n + \sum_{a \in A} w_a q_a \ge \lambda\Big(1 + \sum_{a \in A} w_a\Big) \iff (n - \lambda) + \sum_{a \in A} w_a (q_a - \lambda) \ge 0$$

$$\exists\, A,\ |A| \le K:\ Q(s,A) \ge \lambda \iff F(\lambda) := (n - \lambda) + \sum_{\text{top } K} \max\{0,\ w_a (q_a - \lambda)\} \ge 0$$

**Algorithm** (30 iterations, for a whole batch in parallel):

1. $\text{lo} = \min(n, \min_a q_a)$, $\text{hi} = \max(n, \max_a q_a)$ (the optimum is an average of these values, so it lies between them).
2. Repeat: $\lambda = (\text{lo} + \text{hi})/2$; if $F(\lambda) \ge 0$ set $\text{lo} = \lambda$, else $\text{hi} = \lambda$.
3. Slate = items in the top $K$ of $w_a(q_a - \text{lo})$ with a positive term.

Error after 30 steps: $(\text{hi} - \text{lo})/2^{30} \approx 10^{-9} \times (\text{initial width})$.

**Charnes–Cooper LP** (the same problem as a linear program). Let $x_a \in \{0,1\}$ mark "item $a$ is in the slate". Substitute $t = 1/(w_0 + \sum_a w_a x_a)$, $y_0 = t$ and $y_a = x_a t$; the ratio becomes linear:

$$\max_{y_0,\,y_a}\; w_0 q_0\, y_0 + \sum_a w_a q_a\, y_a \quad \text{s.t.} \quad w_0 y_0 + \sum_a w_a y_a = 1,\quad \sum_a y_a \le K\, y_0,\quad 0 \le y_a \le y_0.$$

This is the LP of Lee and Oh (Appendix C), coded in `rlrec/slate/assortment.py` (`solve_lp`); the slate is read off from which $y_a$ are positive. I implemented both the LP and the bisection and checked both against brute force on 300 random instances.

**TD training** (offline on logged $K$-slates, $\gamma = 0.9$, Adam, learning rate $3 \times 10^{-3}$, batch 512, 8 epochs):

$$y = r + \gamma\,(1-\text{done})\,\max_{|A'| \le K} Q_{\text{target}}(s', A')$$

$$\mathcal{L} = -\log P(\text{observed choice} \mid s, A_{\text{logged}}) + \text{click}\cdot(q_{a_{\text{clicked}}} - y)^2 + (1 - \text{click})\cdot(n - y)^2$$

followed by the Polyak update $\theta_{\text{target}} \leftarrow 0.99\,\theta_{\text{target}} + 0.01\,\theta$.

## Likely questions

- **Why is the "K largest positive" rule correct?** For fixed λ the condition is additive over items, so the best subset of size ≤ K is the top K terms, dropping negatives. No interaction between items remains after the rearrangement; that is the point of the trick.
- **Why is the check monotone in λ?** Q(A) ≥ λ is "easier" for smaller λ. So "there exists a slate with value ≥ λ" is true for all λ below the optimum and false above it. That is all bisection needs.
- **What is the difference from MNL-VQL?** Same structure (item values + assortment optimisation). MNL-VQL is online with optimism and theory for linear features. MNL-Q is offline, uses a neural network and TD on logs, no optimism bonus.
- **Is the action space still combinatorial?** The slate is combinatorial, but the model only outputs per-item quantities (v, q) plus one n. The combinatorics are handled exactly by the solver, not learned.
- **What about position in the slate?** MNL ignores order within the slate. Position effects (users look at the first slot more) are not modelled; that is a simplification.

---

# Slide 11: Regime map: the advantage grows with slate size and strength

## Script

"This is the main result. Each cell is the advantage of MNL-Q over supervised top-K in clicks per session, for slate sizes 1, 3 and 5 and strengths 0, 0.25, 0.5 and 1. That is 36 runs: 12 settings, 3 seeds each. Two things are visible. Down each column, the advantage grows with s. Across the slate sizes, it grows with K: at s equal to one it is 11 percent for one item, 27 percent for three and 47 percent for five. And at s equal to zero it is about minus 4 percent for every K, which is Proposition 2 again. This supports the slate-size conjecture: a bigger slate gives the supervised model more room to fill with junk. At K equals 5 and s equals 1, MNL-Q trades a little first-click CTR for much longer sessions: 7.5 steps against 4.5."

## Explanation

**The table** (`results/regime_map.md`, % advantage = MNL-Q clicks / supervised clicks − 1, mean ± std over 3 seeds):

| K \\ s | 0 | 0.25 | 0.5 | 1 |
|---|---|---|---|---|
| 1 | −4.3 ± 0.7 | −0.7 ± 2.0 | +4.9 ± 2.6 | +11.4 ± 0.6 |
| 3 | −3.7 ± 1.2 | +1.1 ± 1.6 | +5.2 ± 4.1 | +27.0 ± 1.8 |
| 5 | −4.5 ± 0.2 | +1.0 ± 1.8 | +12.1 ± 1.0 | +46.9 ± 4.6 |

**How to read it.** Left column: no long-term effect, RL slightly loses everywhere. Right column: strongest effect, RL wins, and by more for larger slates. Middle columns: small, noisy effects; s = 0.25 is within noise of zero for every K.

**The K = 5, s = 1 cell in detail** (`results/sim_slate_table.md`):

| | Supervised top-5 | MNL-Q |
|---|---|---|
| First-slate CTR | 0.657 | 0.604 |
| Clicks per session | 2.61 | 3.83 |
| Session length (steps) | 4.5 | 7.5 |
| Junk clicks per session | 1.05 | 0.47 |

So MNL-Q clicks less junk, loses a bit of CTR, keeps users much longer, and wins on total clicks.

**The slate-size conjecture (why bigger K helps RL).** The supervised model fills every slot with the most clickable items, and junk is clickable by design. With 1 slot it can show at most one junk item; with 5 slots it can show several, so the chance the user clicks junk (and is hurt or leaves) is higher. RL learns to leave junk out. So the harm the myopic policy can do, and the room for RL to avoid it, grows with K. In the report this is a toy-model argument (good and junk items, the value V(k) of a slate with k junk items), not a proof.

**Absolute values for context (clicks per session at s = 1):**

| K | Supervised | MNL-Q | Highest est. rating | Oracle quality |
|---|---|---|---|---|
| 1 | 1.18 | 1.31 | 1.62 | 2.03 |
| 3 | 2.19 | 2.78 | 3.66 | 4.54 |
| 5 | 2.61 | 3.83 | 4.98 | 6.05 |

## Terms on this slide

- **Regime map:** the K × s grid of RL advantage.
- **Advantage:** relative difference in clicks per session, MNL-Q versus supervised top-K.
- **Supervised top-K:** the supervised model showing its K highest-utility items.
- **Slate-size conjecture:** the claim that the RL advantage grows with K.
- **First-click CTR:** probability that the very first slate gets a click.
- **Session length:** number of steps before the user leaves.
- **± (std):** standard deviation over the 3 seeds, a measure of run-to-run variation.

## Formulas

**Cell value of the regime map** for slate size $K$, strength $s$, seed $i \in \{1,2,3\}$:

$$\text{Adv}_i(K,s) = \frac{C^{\text{MNL-Q}}_i(K,s) - C^{\text{sup}}_i(K,s)}{C^{\text{sup}}_i(K,s)} \times 100\%,$$

where $C$ is mean clicks per session on held-out users; the cell shows the mean and std of $\text{Adv}_i$ over the 3 seeds. Grid: $K \in \{1,3,5\}$, $s \in \{0, 0.25, 0.5, 1\}$: $3 \times 4 \times 3 = 36$ runs.

**The slate-size toy model (conjecture).** Good items (utility $v_g$, user stays) and junk items ($v_j > v_g$, user leaves w.p. $p$ after clicking one; exit w.p. $p_0$ after no click). A slate with $k$ junk and $K - k$ good items has

$$c(k) = \frac{k\,e^{v_j} + (K-k)\,e^{v_g}}{1 + k\,e^{v_j} + (K-k)\,e^{v_g}}, \qquad V(k) = \frac{c(k)}{1 - \gamma\,\big(1 - e(k)\big)},$$

where $e(k)$ is the per-step exit probability of that slate. $c(k)$ (click now) increases with $k$, so the myopic policy takes the largest $k$; $V(k)$ (long run) falls with $e(k)$, which also increases with $k$. A larger $K$ allows a larger $k$, so the gap between "largest $k$" and the best $k$ can grow with $K$. The stationary-value formula comes from $V = c + \gamma(1 - e)V$ (click now, then stay with probability $1 - e$ and get $V$ again).

**Cell example:** $(3.83 - 2.61)/2.61 = 46.7\%$ from the averaged table; the slide's $46.9\%$ is the mean of the per-seed advantages, so the two differ slightly.

## Likely questions

- **Is the +47% driven by MNL-Q getting better, or supervised getting worse?** Mostly supervised getting worse with K under long-term effects: supervised's clicks barely grow from K = 3 (2.19) to K = 5 (2.61), while MNL-Q grows from 2.78 to 3.83.
- **Is "−4% at s = 0" a failure?** It is the expected cost of learning a long-term value when none is needed: Proposition 2 says myopic is optimal there, so any policy that deviates can only lose. A ~4% loss is the price of estimation noise.
- **Why is +12.1 at K = 5, s = 0.5 much bigger than +5.2 at K = 3?** The trend is monotone in both directions, but the middle cells have large spreads (K = 3, s = 0.5 is ± 4.1). Treat the middle as "small positive"; the robust claims are the two ends.
- **How is the std computed?** Advantage computed per seed, then mean and standard deviation over the 3 seeds.
- **Is the conjecture proved?** No. It is supported by this experiment and the toy model. Stating and proving it as a proposition is future work.

---

# Slide 12: Limitations and negative results

## Script

"I want to state the limits before you ask. First, the simulator's dynamics are assumed, so my claim is about the mechanism, not about how large the effect is on a real platform. Second, and this is the most important one: a non-learned heuristic, simply recommending the movie with the highest estimated rating, beats every learned agent when s is above zero. My RL agent moves in the right direction but recovers only part of the available gain. Third, RetailRocket has only two seeds against five in the paper, and the GRU4Rec differences are within noise. Fourth, I did not implement PISDR, I did not ablate the discount, and SQN, CQL and DQN were run only at slate size one. And finally, the slate-size claim is a conjecture supported by experiments, not a theorem."

## Explanation

- **Assumed dynamics.** Satisfaction, junk, and leaving probabilities are my design. The experiment shows "if the world works like this, RL helps this much". It cannot tell you how strong these effects are on a real site. That is why s is varied rather than fixed and why s = 0 is included.
- **The rating heuristic.** It shows the movie with the highest predicted rating from the separate rating model. Because junk is defined as the low-rated movies, this heuristic avoids junk by construction. At s = 1: heuristic 1.62 vs MNL-Q 1.31 (K = 1); 4.98 vs 3.83 (K = 5). The oracle quality ceiling is higher still (2.03, 6.05). So learned agents leave a lot on the table. Likely reasons: logs from a popularity policy rarely show the effect of good, unpopular movies, so the offline agent cannot learn their value well (distribution shift), and the agent must infer "junk" only from users leaving.
- **Seeds.** RetailRocket 2 seeds (paper 5), simulator 3, synthetic MDP 5. The evidence in the simulator is the monotone trend, not one cell.
- **PISDR** (Yuan et al.) is an offline actor–critic re-ranker from industry that corrects extrapolation error using page-level and item-level history. It was in the plan as a baseline and was not implemented; it is related work only.
- **No discount ablation:** I did not test γ other than 0.9 for RL agents (and 0 for supervised).
- **K > 1 only compares supervised and MNL-Q.**
- **Conjecture, not proof.**

## Terms on this slide

- **Negative result:** an experiment that did not show what was hoped; reported honestly.
- **Heuristic:** a simple hand-made rule, not learned.
- **PISDR:** an offline actor–critic re-ranking method from industry (Yuan et al.), not implemented here.
- **Actor–critic:** an RL method with one network choosing actions (actor) and one estimating values (critic).
- **Discount ablation:** re-running with different γ to see how much it matters.
- **Ablation:** removing or changing one component to measure its effect.
- **Within noise:** the difference is smaller than the run-to-run variation, so it is not reliable.

## Formulas

**How much of the available gain MNL-Q recovers** at $s = 1$, measured against the rating heuristic:

$$\text{Recovered} = \frac{C^{\text{MNL-Q}} - C^{\text{sup}}}{C^{\text{heuristic}} - C^{\text{sup}}}: \quad K=1: \frac{1.31 - 1.18}{1.62 - 1.18} \approx 30\%, \quad K=5: \frac{3.83 - 2.61}{4.98 - 2.61} \approx 51\%$$

(These two percentages are my calculation from the table, not numbers in the report. Use them only if asked "how much is left on the table".)

**Distribution shift in one formula:** offline RL trains on states and actions from the logging policy $\pi_\beta$ but is evaluated on its own policy $\pi$; errors in $Q(s,a)$ for actions with small $\pi_\beta(a \mid s)$ are never corrected by data, and $\max_a$ selects exactly those overestimated actions.

## Likely questions

- **If a simple heuristic beats your RL agent, what is the point?** The heuristic works because I know junk = low rating; it encodes the simulator's rule. The research question is not "best recommender in my simulator" but "when does optimising long-term value help over optimising next click", and the comparison that answers it is MNL-Q vs supervised, which share the same inputs and logs and differ only in γ. The heuristic shows there is more to gain, which is future work.
- **Would you trust this on a real platform?** Not the size of the effect. The mechanism (choice-dependent dynamics, bigger slates give more room) is general; measuring its strength needs real long-term data, for example A/B tests or datasets with return visits.
- **Why was PISDR not done?** Time; the slate MNL-Q agent and regime map took priority as the main extension. I say so instead of claiming it.

---

# Slide 13: Contributions and future work

## Script

"To summarise. One formulation where supervised recommendation is the gamma-equals-zero policy, and two propositions on when RL can and cannot help. Reproductions of Labarca et al. and of Lee and Oh. A simulator with a controlled effect strength, and an MNL-Q agent for slates with an exact solver. And the regime map, where the advantage goes from minus 4 to plus 47 percent. For future work: learn the dynamics from data instead of assuming them, close the gap to the rating heuristic, add a PISDR-style baseline and SQN and CQL at larger slates, and ablate the discount, the logging policy and the candidate-set size. The one-sentence takeaway: RL beats a supervised recommender only when the user's choice changes their future, and the gain grows with the strength of that effect and with the size of the slate. Thank you, I am happy to take questions."

## Explanation

**Contributions, in order of originality:**

1. **Formulation + theory** (Lemma 1, Propositions 1 and 2): turns a vague "supervised vs RL" question into "γ = 0 vs γ > 0" in one model, with conditions for when RL can and cannot help.
2. **Reproductions**: one paper says RL heads help for non-RL reasons; the other shows RL beats myopic when transitions depend on the choice. Together they bracket the question.
3. **Simulator with a knob s + slate MNL-Q agent with an exact batched solver**: the tool to test the theory.
4. **Regime map**: the evidence that the advantage depends on s and on K.

**Future work, each tied to a limitation:**

- Learn dynamics from data → addresses "assumed dynamics".
- Close the gap to the heuristic → better exploration in logs, slate-aware targets.
- PISDR-style baseline, SQN/CQL at K > 1 → fuller comparison.
- Ablations of γ, logging policy, candidate-set size → robustness.
- State the slate-size conjecture as a proposition and prove it.

## Terms on this slide

- **Contribution:** something new the project adds.
- **Future work:** the next steps that would strengthen or extend the results.
- **Logging policy:** the policy that collected the training logs (here popularity-based with 30% random).
- **Candidate-set size:** how many items the first stage passes to the re-ranker.

## Formulas

The whole talk in three formulas:

$$\text{Supervised top-}K = \arg\max_{|A| \le K} Q_{\gamma = 0}(s,A) \qquad (\text{Lemma 1})$$

$$p(\cdot \mid s,a) = p(\cdot \mid s)\ \forall a \;\Rightarrow\; \arg\max_A Q_{\gamma}(s,A) = \arg\max_A Q_{0}(s,A)\ \ \forall \gamma \qquad (\text{Proposition 2})$$

$$\text{Advantage}(K, s):\ \approx -4\%\ \text{at}\ s = 0\ \text{for all } K, \quad +11\%, +27\%, +47\%\ \text{at}\ s = 1\ \text{for } K = 1, 3, 5 \qquad (\text{regime map})$$

## Likely questions

- **What is the single most original part?** The regime map with the slate MNL-Q agent: the combination of Lee and Oh's structure with an offline neural agent, tested across slate sizes with a built-in control.
- **If you had two more weeks?** The γ ablation (cheap, directly tests "supervised = γ = 0" as γ is varied) and running CQL at K > 1.

---

# Netflix deck only: the two extra slides

These appear only in `final_slides_netflix.pptx` (slides 3 and 11). The demo website is `rl-seqrec-web.vercel.app`; the Streamlit version is `app/demo.py`.

## Netflix slide 3: Live demo: the same viewer, two recommenders

### Script

"Before the theory, here is what the difference looks like. This is a replay of real traces from the trained agents: the same viewer, with the same random draws, served by the supervised recommender on the left and the RL recommender on the right. The controls let you choose the effect strength s, the slate size K and the viewer. In this trace, viewer 1 with s equal to one and K equal to five, the supervised model shows clickbait. The viewer clicks once, satisfaction drops, and they leave. The RL model keeps satisfaction up and gets 7 clicks over 11 steps. One viewer is only an anecdote, so the averages come later in the talk."

### Explanation

- **"Same random draws"**: the simulator uses the same random numbers for both sides, so any difference comes from the recommender, not from luck. This is a paired comparison (often called common random numbers).
- **"Real traces, replayed"**: the site does not run a neural network in the browser; it plays back sessions recorded from the trained checkpoints (`results/checkpoints/`, trained by `scripts/train_demo_models.py`, seed 0).
- The site shows per step the slate, which items are junk, what was clicked, the click probability, the satisfaction, and whether the viewer left.

### Likely questions

- **Did you pick a favourable viewer?** It is one illustrative trace; I say so. The averages over 300 viewers (next demo slide) and the regime map are the evidence.

## Netflix slide 11: In the demo: averages over 300 viewers and the regime map

### Script

"The demo also averages over many viewers. At K equal to five and s equal to one, over 300 held-out viewers, supervised gets 2.40 clicks per session against 3.31 for RL. Sessions last 4.6 steps against 6.7, and clickbait clicks fall from 0.97 to 0.56. The first slate's click probability is slightly lower for RL, 0.58 against 0.62: again it gives up a little now to gain more later. The bottom picture is the regime map as it appears on the site; clicking a cell replays that setting."

### Explanation

- These numbers come from the demo's models (one seed, trained separately for the site, evaluated on 300 viewers), so they differ a little from the report's 3-seed numbers for the same cell (2.61 vs 3.83 clicks, 4.5 vs 7.5 steps). The direction and the trade-off are the same.
- **First-slate click probability** is the CTR of the very first slate shown: a pure short-term measure.

### Likely questions

- **Why are the demo numbers different from the regime table?** Different training run (one seed for the demo, three for the report) and a different sample of evaluation viewers. Use the report numbers as the result; the demo is an illustration.

---

# Appendix A: Numbers cheat sheet

| Claim | Number | Source |
|---|---|---|
| RL advantage at K = 1 (slide 9) | −4%, +1%, +5%, +11% (s = 0, 0.25, 0.5, 1) | `results/sim_m1_table.md` |
| Regime map ends | −4.3% (K = 1, s = 0), +46.9% (K = 5, s = 1) | `results/regime_map.md` |
| s = 1 across K | +11.4%, +27.0%, +46.9% | `results/regime_map.md` |
| K = 5, s = 1 clicks | supervised 2.61, MNL-Q 3.83 | `results/sim_slate_table.md` |
| K = 5, s = 1 session length | 4.5 vs 7.5 steps | `results/sim_slate_table.md` |
| K = 5, s = 1 CTR | 0.657 vs 0.604 | `results/sim_slate_table.md` |
| K = 5, s = 1 junk clicks | 1.05 vs 0.47 | `results/sim_slate_table.md` |
| K = 1, s = 1 junk | 0.58 vs 0.33 (43% less) | `results/sim_m1_table.md` |
| Rating heuristic at s = 1 | 1.62 / 3.66 / 4.98 for K = 1 / 3 / 5 | `main.tex` Table 6 |
| SASRec NDCG@20 | CE 0.414, SQN 0.448, EVAL 0.449, HIST 0.445 | `results/nip_table.md` |
| GRU4Rec NDCG@20 | CE 0.341, SQN 0.325, EVAL 0.341, HIST 0.343 | `results/nip_table.md` |
| Repeat purchases | 67% = last viewed item; 73% in 10-item history | `main.tex` |
| RetailRocket stats | 195,524 sessions, 70,852 items, 57,269 purchases | `main.tex` |
| Lee and Oh, N = 10/20/40 | Optimal 0.680/0.719/0.705; MNL-VQL 0.678/0.718/0.706; Myopic 0.513/0.524/0.444 | `results/synthetic_table.md` |
| Number of runs in regime map | 36 = 3 K × 4 s × 3 seeds | `main.tex` |
| Simulator exit rule | 0.05 + 0.4 s (1 − σ) per step; 0.3 s after junk click | `rlrec/sim/user_sim.py` |
| RL discount in simulator | γ = 0.9 | `rlrec/agents/slate_agents.py` |

# Appendix B: Ten questions the professor is most likely to ask

1. **"Prove Lemma 1."** Unit rewards, γ = 0: slate value = W/(1+W), increasing in W = Σ e^v, so top-K utilities. Softmax is shift-invariant, so CE's ranking = utility ranking.
2. **"Prove Proposition 2."** Future term c(s) is the same for every item; probabilities sum to 1, so it adds the same constant to every slate's Q. Greedy = myopic.
3. **"Why does the bisection work?"** Q(A) ≥ λ rearranges to (n − λ) + Σ w(q − λ) ≥ 0, which is additive, so take the K largest positive terms; the check is monotone in λ.
4. **"Why does the rating heuristic beat you?"** It avoids junk by construction (junk = low rated); offline logs from a popularity policy give the agent little signal about good, unpopular movies.
5. **"Isn't the simulator rigged?"** s = 0 is a setting where RL should lose and it does; the claim is about the mechanism, not the effect size.
6. **"What is the difference between SQN, EVAL and HIST?"** SQN: TD Q-learning head. EVAL: regress observed return. HIST: regress (log) number of past interactions. Only SQN is RL; all help SASRec equally.
7. **"Why are your NDCG numbers double the paper's?"** 67% of purchases are the last viewed item; compare heads relative to each other.
8. **"What is offline RL and why is it hard?"** Learn from fixed logs; values of actions rarely in the logs are guesses (distribution shift); CQL penalises them.
9. **"Why does the advantage grow with K?"** More slots let the myopic policy show more junk; RL learns to leave it out; supported by junk clicks 1.05 vs 0.47 and sessions 4.5 vs 7.5 at K = 5, s = 1.
10. **"What would you do next?"** Learn dynamics from data, γ ablation, CQL/SQN at K > 1, prove the slate-size conjecture.

# Appendix C: A–Z glossary of every term and abbreviation

| Term | Meaning |
|---|---|
| a₀ (outside option) | "No click". Always available; utility 0, weight 1. |
| Ablation | Change or remove one component and re-run to measure its effect. |
| Action | What the agent does; here, the item or slate shown. |
| Actor–critic | RL with an actor network (chooses actions) and a critic network (estimates values). |
| Adam | A standard gradient-descent optimiser with adaptive step sizes. |
| Advantage (in this project) | (RL clicks − supervised clicks) / supervised clicks, in percent. |
| ALS | Alternating least squares, the method used to fit the matrix factorisation. |
| Assortment | The set of items offered (economics term for a slate). |
| Assortment optimisation | Choosing the best assortment under a choice model. |
| Auxiliary task / head | An extra prediction task trained alongside the main one to improve shared features. |
| Batch | The group of examples used for one gradient step (512 in the simulator agents). |
| Behaviour (logging) policy | The policy that collected the logs; here popularity-based with 30% random items. |
| Bellman equation | Value now = reward now + γ × expected value next. |
| Bisection | Binary search on a number by repeatedly halving an interval. |
| Brute force | Checking every possibility. |
| CE (cross-entropy) | The loss −log P(true item); also the name of the plain supervised model. |
| Charnes–Cooper | Change of variables turning a ratio of linear functions into a linear program. |
| Clickbait / junk | Items very likely to be clicked but bad for the user's future. In the simulator, the lowest-rated 25% of movies with a +1 utility bonus. |
| Clicks per session | Average total clicks before the user leaves; the long-term metric. |
| Combinatorial action | An action that is a set of items. |
| Conjecture | A claim believed true but not proved. |
| Control (experiment) | A setting where the effect is switched off (s = 0). |
| Corollary | A result that follows directly from a proved one. |
| CQL | Conservative Q-Learning: offline Q-learning with a penalty on actions absent from the logs. |
| CTR | Click-through rate: probability a shown slate is clicked. |
| Discount factor γ | How much future rewards count; 0 = only now, 1 = all equally. |
| Distribution shift | The learned policy visits actions or states that are rare in the training logs. |
| Double DQN | DQN where the online network picks the next action and the target network evaluates it. |
| DQN | Deep Q-Network: Q-learning with a neural network, replay buffer and target network. |
| Dynamic programming | Computing optimal values backwards from the horizon. |
| Embedding | A learned vector representing a user or item. |
| Episode | One run of the environment from start to end (a session). |
| Epoch | One full pass over the training data. |
| ε-greedy | Random action with probability ε, otherwise the best-looking one. |
| EVAL head | Predicts the observed discounted return of the session from this point; no RL. |
| Fatigue | Simulator variable: repeated genres become less attractive. |
| GRU / GRU4Rec | Gated recurrent unit; GRU4Rec is a session recommender built on it. |
| H (horizon) | Maximum number of steps in an episode (30 in the simulator, 5 in the budget MDP). |
| Head | An output layer on top of a shared network. |
| Held-out users | Users not used in training; used only for evaluation. |
| Heuristic | A simple hand-made rule. |
| HIST head | Predicts log(1 + number of past interactions in the session); no RL. |
| HR@k | Hit rate: fraction of test cases with the true item in the top k. |
| ICML | International Conference on Machine Learning, where both main papers appeared. |
| K | Slate size, the number of items shown at once. |
| KuaiRec | A short-video dataset planned originally; not downloadable here, replaced by MovieLens-1M. |
| Learning rate | Step size of each gradient update. |
| Lemma | A small proved result used as a building block. |
| Linear program (LP) | Optimising a linear objective under linear constraints. |
| LSVI-UCB | Least-Squares Value Iteration with UCB; treats every slate as a separate action. |
| MDP | Markov decision process: states, actions, rewards, transitions, discount. |
| Matrix factorisation | Predicting ratings as dot products of user and item vectors. |
| MNL | Multinomial logit choice model: P(a) = e^v(a) / (1 + Σ e^v). |
| MNL-Q | Our agent: Q-learning built on the MNL decomposition (heads v, q, n), for slates. |
| MNL-VQL | Lee and Oh's online algorithm: MNL learning + item-level optimistic/pessimistic values + assortment optimisation. |
| MovieLens-1M | Public dataset of 1,000,209 ratings by 6,040 users on 3,706 movies. |
| Myopic | Maximising only the immediate reward (γ = 0). |
| NDCG@k | Normalised discounted cumulative gain: 1/log₂(rank + 1) if the true item is in the top k, else 0, averaged. |
| Offline RL | Learning a policy only from fixed logs. |
| Online RL | Learning by interacting with the environment. |
| OMD | Online mirror descent, the online update for the MNL parameters in MNL-VQL. |
| Optimism / UCB | Treat uncertain actions as if they are as good as plausibly possible, to explore. |
| Oracle | A reference policy that uses the true hidden model. |
| PISDR | An industrial offline actor–critic re-ranking method (Yuan et al.); related work, not implemented. |
| Policy | A rule mapping states to actions. |
| Polyak averaging | Slow target update: target ← 0.99 target + 0.01 current. |
| Popularity baseline | Always recommend the most popular items. |
| Proposition | A proved result. |
| Q-value | Expected return of taking an action in a state and then following the policy. |
| Regime map | Grid of RL advantage over slate size K and strength s. |
| Regret | How much reward an online learner loses compared with the optimal policy over time. |
| Replay buffer | Memory of past transitions used to train DQN. |
| Representation learning | Learning useful internal features. |
| Re-ranking | Selecting and ordering the final few items from candidates. |
| RetailRocket | Public e-commerce event dataset (views, add-to-cart, purchases). |
| Return | Sum of (discounted) rewards over an episode. |
| Reward | The number received after each step (1 per click). |
| s (strength) | Simulator knob: how strongly a pick affects the user's future (0 to 1). |
| SASRec | Self-attentive sequential recommendation; a causal Transformer over recent items. |
| Satisfaction σ | Hidden simulator variable in [0, 1]; low values make users leave. |
| Seed | Initial value of the random number generator. |
| Self-attention | Each position mixes information from earlier positions with learned weights. |
| Session | One user visit. |
| Slate | The set of items shown at one step. |
| Softmax | Turns scores into probabilities: e^z_i / Σ e^z_j. |
| SQN | Self-supervised Q-learning: a sequential model plus a TD-trained Q head. |
| State | Description of the current situation. |
| Std (±) | Standard deviation, the spread across seeds. |
| Target network | Slowly updated copy of the network used to compute TD targets. |
| TD learning | Learning values from targets "reward + γ × estimated next value". |
| Top-K | The K highest-scoring items. |
| Transition | How the state changes after an action and the user's response. |
| Utility v | How attractive an item is; enters the choice probability as e^v. |
| Value V(s) | Expected return from state s. |
| Weight w | e^v, an item's attraction in the MNL model. |

