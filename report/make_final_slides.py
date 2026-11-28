"""Build the end-semester slide deck (16:9 .pptx).

    python report/make_final_slides.py     # writes report/final_slides.pptx

Reuses the drawing helpers of make_slides.py. If report/midsem_comments.json exists (list of
{"comment", "action", "evidence"}) a 'midsem comments' slide is added.
"""
import json
import os
from pathlib import Path

src = (Path(__file__).parent / "make_slides.py").read_text()
exec(compile(src.split("# ----------------------------------------------------------------------------- slides")[0], "helpers", "exec"))

OUT_F = ROOT / "report/final_slides.pptx"
FIG_REG = ROOT / "results/fig_regime_map.png"


def slide_notes(s, text):
    s.notes_slide.notes_text_frame.text = text


# 1 title
s = prs.slides.add_slide(BLANK)
s.background.fill.solid(); s.background.fill.fore_color.rgb = WHITE
band = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(0.35), H); band.fill.solid(); band.fill.fore_color.rgb = ACCENT; band.line.fill.background()
textbox(s, Inches(1.0), Inches(1.7), Inches(11.3), Inches(1.8), "When does RL beat a supervised recommender on long-term utility?", size=40, bold=True, color=ACCENT)
textbox(s, Inches(1.0), Inches(3.55), Inches(11.3), Inches(0.6), "RL for Sequential Recommendation (topic 3.9)  |  End-semester presentation", size=22)
textbox(s, Inches(1.0), Inches(4.8), Inches(11.3), Inches(1.0), ["Samyak Bansal  |  2023A7PS0625", "29 November 2026"], size=20, color=MUTED)
textbox(s, Inches(1.0), Inches(6.5), Inches(11.3), Inches(0.4), "Code: github.com/samyakbansal5-eng/rl-seqrec", size=14, color=MUTED)
slide_notes(s, "Topic 3.9. One-line question: when does an RL recommender beat a supervised next-click recommender on long-term utility, and what changes when we show a slate of several items? Every number comes from a script in the repository.")

# 2 question
s = new_slide("The question: a click now, or engagement later?")
bullets(s, MX, TOP, CW, Inches(3.2), [
    "**Supervised** recommenders predict the next click: they maximise short-term engagement (CTR).",
    "**RL** maximises the whole session: it can give up a click now to keep the user later.",
    "Clickbait is the example: very clickable, but it lowers satisfaction and makes users leave.",
    "**Our question:** when does RL actually win, and does showing a slate of K items (re-ranking) change the answer?"], size=22, gap=14)
callout(s, MX, Inches(5.2), CW, Inches(0.9), "Answer in one line: RL wins when the user's pick changes their future, more so for larger slates.", size=20)
slide_notes(s, "Set up the tension with the clickbait example, then state the answer up front so the rest of the talk is evidence for it.")

# 3 midsem vs post
s = new_slide("What was done before and after the mid-semester")
table(s, MX, TOP, CW, ["", "Before mid-semester", "After mid-semester (new)"], [
    ["Theory", "Formulation, Lemma 1, Propositions 1 and 2 with proofs", "Slate-size conjecture tested empirically"],
    ["Reproduction 1", "RetailRocket, 1 seed, HIST head broken", "HIST loss fixed (log scale), second seed"],
    ["Reproduction 2", "Lee and Oh synthetic MDP: MNL-VQL near optimal", "Unchanged"],
    ["Simulator", "MovieLens-1M, strength knob s", "Used at slate sizes K = 3 and 5"],
    ["Agents", "K = 1: supervised, SQN-style, CQL, MNL-Q, DQN", "MNL-Q for slates, batched exact solver"],
    ["Main result", "RL advantage grows with s: -4% to +11%", "Regime map over K and s: up to +47%"],
    ["Delivery", "Report, slides, demo v0", "LaTeX report, final slides, theory handbook"]],
    size=15, col_w=[2.0, 5.1, 5.0], row_h=0.55)
callout(s, MX, Inches(6.0), CW, Inches(0.8), "Mid-semester feedback: know the theory in depth. Addressed with full proofs, a built-in control (s = 0), and a test of the slate-size conjecture.", size=16)
slide_notes(s, "This is the slide the professor asked for. Before mid-semester: theory and the K = 1 evidence. After: the slate extension and the regime map, which are the new contributions, plus fixes to the reproduction.")

# optional comments slide
cj = ROOT / "report/midsem_comments.json"
if cj.exists():
    rows = [[c["comment"], c["action"], c["evidence"]] for c in json.load(open(cj))]
    s = new_slide("Mid-semester comments and how we addressed them")
    table(s, MX, TOP, CW, ["Comment", "What we did", "Evidence"], rows, size=13, col_w=[4.0, 5.0, 3.1], row_h=0.8)
    slide_notes(s, "Go through each comment: what was asked, what we changed, where the evidence is.")

# 5 formulation
s = new_slide("One model for both: combinatorial MDP with MNL choice")
bullets(s, MX, TOP, Inches(6.3), Inches(4.8), [
    "State s, slate A of up to K items, outside option a0 (no click).",
    "User picks a with probability e^v(a) / (1 + sum of e^v over A).",
    "The next state depends on **which item was picked**: that is how long-term effects enter.",
    "Slate value: Q(s, A) = sum over picks of P(a) x item value.",
    "**Lemma 1:** supervised top-K = the gamma = 0 (myopic) policy."], size=19, gap=10)
box(s, Inches(7.2), TOP, Inches(5.5), Inches(3.0), "Why this helps",
    ["Supervised vs RL becomes gamma = 0 vs gamma > 0 inside one model.",
     "Only item values are learned; the slate value follows from the choice model, so the combinatorial action space is tractable."], size=16)
slide_notes(s, "Lemma 1 proof in one line: with unit click rewards the immediate value is W / (1 + W), increasing in W, so the myopic slate is the top-K utilities, which is what a softmax next-click model ranks by.")

# 6 propositions
s = new_slide("When RL can and cannot help")
box(s, MX, TOP, Inches(5.9), Inches(3.4), "Proposition 1: myopic can be arbitrarily bad",
    ["Good item (user stays) vs junk item (user leaves after a click), junk has higher utility.",
     "Myopic shows junk: at most 1 click. Good item always: c_g clicks per step for H steps.",
     "H large makes the ratio exceed any n. Dual of Labarca et al. Theorem 4.3."], size=16)
box(s, Inches(6.8), TOP, Inches(5.9), Inches(3.4), "Proposition 2: no advantage without dependence",
    ["If the next state does not depend on the pick, the continuation value is the same constant for every slate.",
     "So the myopic slate is optimal for every gamma.",
     "In the simulator, s = 0 is exactly this control."], size=16)
callout(s, MX, Inches(5.1), CW, Inches(0.9), "RL can only help if what the user picks changes their future.", size=20)
slide_notes(s, "Walk through both proofs briefly. Proposition 2 is a sufficient condition, not if and only if.")

# 7 reproduction 1
s = new_slide("Reproduction 1: Labarca et al. on RetailRocket")
table(s, MX, TOP, Inches(7.4), ["Model", "NDCG@20 (ours, 2 seeds)", "Paper"], [
    ["SASRec (CE)", "0.414", "0.218"], ["SASRec-SQN", "0.448", "0.263"], ["SASRec-EVAL", "0.449", "0.260"], ["SASRec-HIST", "0.445", "0.257"],
    ["GRU4Rec (CE)", "0.341", "0.145"], ["GRU4Rec-SQN", "0.325", "0.174"], ["GRU4Rec-EVAL", "0.341", "0.176"], ["GRU4Rec-HIST", "0.343", "0.177"]],
    size=14, col_w=[2.8, 2.8, 1.8], row_h=0.45)
bullets(s, Inches(8.3), TOP, Inches(4.5), Inches(4.8), [
    "On SASRec, SQN, EVAL and HIST all beat CE by +7% to +8%.",
    "EVAL and HIST have no RL, yet match SQN: the gain is representation learning.",
    "GRU4Rec shows no gain: this part does not reproduce.",
    "HIST was broken at mid-semester (loss scale); fixed with log(1+n).",
    "Absolute numbers are 2x the paper: 67% of purchases repeat the last viewed item."], size=16, gap=9)
slide_notes(s, "Purchase NDCG@20, mean of 2 seeds; spread below 0.005. Theorem 4.4 of the paper says CE is optimal on next-item metrics, so RL gains cannot come from better policies.")

# 8 reproduction 2
s = new_slide("Reproduction 2: Lee and Oh synthetic budget MDP")
table(s, MX, TOP, Inches(6.2), ["N items", "Optimal", "Myopic", "LSVI-UCB", "MNL-VQL"], [
    ["10", "0.680", "0.513", "0.513", "0.678"], ["20", "0.719", "0.524", "0.546", "0.718"], ["40", "0.705", "0.444", "not run", "0.706"]],
    size=15, col_w=[1.1, 1.2, 1.2, 1.4, 1.3], row_h=0.5)
image(s, FIG_SYN, Inches(7.0), TOP, Inches(5.7), Inches(3.6))
bullets(s, MX, Inches(3.4), Inches(6.2), Inches(2.5), [
    "MNL-VQL within 1% of optimal.", "Myopic is 25-37% below optimal.", "LSVI-UCB treats every slate as an action and scales badly."], size=18, gap=8)
slide_notes(s, "Mean return over the last 2,000 episodes, 5 seeds. This is the first clean instance of RL beating myopic when transitions depend on the choice.")

# 9 simulator
s = new_slide("MovieLens-1M simulator with a long-term-effect knob s")
bullets(s, MX, TOP, CW, Inches(4.5), [
    "Preferences from matrix factorisation; the lowest-rated 25% of movies are 'junk' with a click bonus.",
    "MNL choice; hidden satisfaction rises after good clicks, falls after junk clicks.",
    "Users leave with probability 0.05 + 0.4 s (1 - satisfaction), and after junk clicks with probability 0.3 s.",
    "**s = 0 is the control** (Proposition 2 applies); s = 1 is the strongest long-term effect.",
    "Agents see only user id, last 10 clicks and step; never satisfaction or the junk flag."], size=20, gap=12)
slide_notes(s, "Limit to admit: the dynamics are assumed, not learned from data. That is why s is a knob.")

# 10 K=1 results
s = new_slide("Slate size 1: supervised vs RL")
image(s, FIG_SIM, MX, TOP, Inches(6.8), Inches(4.8))
bullets(s, Inches(7.7), TOP, Inches(5.0), Inches(4.8), [
    "s = 0: RL is 4% worse (no long-term effect).",
    "MNL-Q advantage over supervised: -4%, +1%, +5%, +11% as s grows.",
    "At s = 1 MNL-Q clicks 43% less junk and sessions are longer.",
    "Plain DQN over 500 items failed; top-20 candidates fixed it."], size=17, gap=10)
slide_notes(s, "Clicks per session, 3 seeds. Mention the negative DQN result honestly.")

# 11 slate method
s = new_slide("New: MNL-Q for slates of K items")
bullets(s, MX, TOP, Inches(6.3), Inches(4.8), [
    "Heads: click utility v, value after a click q, value after no click n.",
    "Slate value (n + sum w q) / (1 + sum w), with w = e^v.",
    "Best slate by assortment optimisation, solved for a whole batch by bisection on the optimal value.",
    "Checked against brute force; trained offline from logged slates with a target network."], size=19, gap=12)
box(s, Inches(7.2), TOP, Inches(5.5), Inches(3.0), "Why bisection works",
    ["A slate with value at least lambda exists iff n - lambda + (sum of the K largest positive w (q - lambda)) >= 0.",
     "About 30 iterations; exact up to tolerance."], size=16)
slide_notes(s, "This is the main method contribution after mid-semester: the Lee and Oh structure applied to our simulator agent for K > 1.")

# 12 regime map
s = new_slide("Regime map: the advantage grows with slate size and strength")
image(s, FIG_REG, MX, TOP, Inches(8.2), Inches(3.6))
bullets(s, Inches(9.0), TOP, Inches(3.8), Inches(3.6), [
    "K = 5, s = 1: **+47%** clicks per session.",
    "s = 0: about -4% for every K.",
    "Supports the slate-size conjecture."], size=17, gap=10)
callout(s, MX, Inches(5.3), CW, Inches(0.9), "Supervised fills the slate with junk; MNL-Q trades first-click CTR for session length (7.5 vs 4.5 steps at K = 5, s = 1).", size=17)
slide_notes(s, "36 runs: K in 1, 3, 5; s in 0, 0.25, 0.5, 1; 3 seeds. Advantage is relative clicks per session of MNL-Q over supervised top-K.")

# 13 limits
s = new_slide("Limitations and negative results")
bullets(s, MX, TOP, CW, Inches(4.8), [
    "Simulator dynamics are assumed; the claim is about the mechanism, not real platforms.",
    "A non-learned heuristic (highest estimated rating) beats every learned agent when s > 0: we recover only part of the gain.",
    "RetailRocket has few seeds (paper: 5); GRU4Rec differences are within noise.",
    "PISDR was not implemented; no discount ablation; SQN-style, CQL and DQN were run at K = 1 only.",
    "Slate-size claim is a conjecture supported empirically, not proved."], size=20, gap=12)
slide_notes(s, "Say these before being asked. The rating heuristic result is the most likely question.")

# 14 summary
s = new_slide("Contributions and future work")
box(s, MX, TOP, Inches(5.9), Inches(4.2), "Contributions",
    ["One formulation: supervised = gamma 0; two propositions on when RL can and cannot help.",
     "Reproductions of Labarca et al. and Lee and Oh.",
     "Simulator with a controlled effect strength; MNL-Q agent for slates.",
     "Regime map: advantage from -4% to +47%."], size=16)
box(s, Inches(6.8), TOP, Inches(5.9), Inches(4.2), "Future work",
    ["Learn the dynamics from data.", "Close the gap to the rating heuristic.",
     "PISDR-style baseline and SQN/CQL at K > 1.", "Ablate gamma, logging policy, candidate-set size."], size=16)
slide_notes(s, "Close with the one-sentence takeaway and invite questions.")

prs.save(OUT_F)
print("wrote", OUT_F, "with", len(prs.slides), "slides")
