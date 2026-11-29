"""End-semester deck in a Netflix theme (dark, red), with screenshots of the RecFlix site.

    SLIDES_REPORT=report/build/midsem_report.md python report/make_netflix_slides.py   # writes report/final_slides_netflix.pptx
Reuses the helpers of make_slides.py and the slide content of make_final_slides.py, re-coloured.
"""
import re
from pathlib import Path

HERE = Path(__file__).parent
helpers = (HERE / "make_slides.py").read_text().split("# ----------------------------------------------------------------------------- slides")[0]
body = (HERE / "make_final_slides.py").read_text().split("# 1 title")[1]
body = "# 1 title" + body

# ---- re-colour helpers: dark ground, red accent
helpers = helpers.replace('ACCENT = RGBColor(0x1F, 0x3A, 0x5F)', 'ACCENT = RGBColor(0xE5, 0x09, 0x14)')
helpers = helpers.replace('TEXT = RGBColor(0x22, 0x22, 0x22)', 'TEXT = RGBColor(0xF2, 0xF2, 0xF2)')
helpers = helpers.replace('MUTED = RGBColor(0x66, 0x66, 0x66)', 'MUTED = RGBColor(0xB3, 0xB3, 0xB3)')
helpers = helpers.replace('LIGHT = RGBColor(0xEE, 0xF2, 0xF7)', 'LIGHT = RGBColor(0x2A, 0x2A, 0x2A)\nBG = RGBColor(0x14, 0x14, 0x14)\nROW = RGBColor(0x1F, 0x1F, 0x1F)\nHI = RGBColor(0xFF, 0x5A, 0x5F)')
helpers = helpers.replace('s.background.fill.fore_color.rgb = WHITE', 's.background.fill.fore_color.rgb = BG')
helpers = helpers.replace('title, size=32, bold=True, color=ACCENT', 'title, size=32, bold=True, color=WHITE')
helpers = helpers.replace('(LIGHT if i % 2 == 0 else WHITE)', '(LIGHT if i % 2 == 0 else ROW)')
helpers = helpers.replace('ACCENT if (k % 2 == 1 and color == TEXT) else color', 'HI if (k % 2 == 1 and color == TEXT) else color')
helpers = helpers.replace('_rich(p, title, size + 1, bold=True, color=ACCENT)', '_rich(p, title, size + 1, bold=True, color=HI)')
helpers = helpers.replace('MX, Inches(0.35), CW, Inches(0.8), title', 'MX + Inches(0.3), Inches(0.35), CW, Inches(0.8), title')
helpers = helpers.replace('f"Samyak Bansal  |  {len(prs.slides)}"', 'f"RECFLIX  |  Samyak Bansal  |  {len(prs.slides)}"')
helpers = helpers.replace('OUT = Path(os.environ.get("SLIDES_OUT", ROOT / "report/midsem_slides.pptx"))', 'OUT = ROOT / "report/final_slides_netflix.pptx"')
helpers += '''
def slide_notes(s, text):
    s.notes_slide.notes_text_frame.text = text


FIG_REG = ROOT / "results/fig_regime_map.png"
SHOTS = ROOT / "report/shots"
OUT_F = OUT


def logo(slide, x=None, y=Inches(0.38), size=26):
    textbox(slide, x if x is not None else MX, y, Inches(3), Inches(0.5), "RECFLIX", size=size, bold=True, color=ACCENT)


def shot(slide, name, x, y, max_w, max_h, label=None):
    """Screenshot with a thin red frame and an optional caption underneath."""
    pic = image(slide, SHOTS / name, x, y, max_w, max_h)
    pic.line.color.rgb = ACCENT
    pic.line.width = Pt(1.5)
    if label:
        textbox(slide, x, pic.top + pic.height + Inches(0.05), max_w, Inches(0.3), label, size=11, color=MUTED, align=PP_ALIGN.CENTER)
    return pic
'''

# ---- title slide: hero shot on the right
body = body.replace('s.background.fill.solid(); s.background.fill.fore_color.rgb = WHITE', 's.background.fill.solid(); s.background.fill.fore_color.rgb = BG')
body = body.replace('band.fill.solid(); band.fill.fore_color.rgb = ACCENT', 'band.fill.solid(); band.fill.fore_color.rgb = ACCENT')
body = body.replace('textbox(s, Inches(1.0), Inches(1.7), Inches(11.3), Inches(1.8), "When does RL beat a supervised recommender on long-term utility?", size=40, bold=True, color=ACCENT)',
                    'textbox(s, Inches(1.0), Inches(0.6), Inches(5), Inches(0.6), "RECFLIX", size=30, bold=True, color=ACCENT)\n'
                    'textbox(s, Inches(1.0), Inches(1.7), Inches(6.2), Inches(2.6), "When does RL beat a supervised recommender on long-term utility?", size=36, bold=True, color=WHITE)\n'
                    'shot(s, "live_mid.png", Inches(7.5), Inches(1.7), Inches(5.5), Inches(2.3))\n'
                    'shot(s, "regime.png", Inches(7.5), Inches(4.3), Inches(5.5), Inches(1.6))')
body = body.replace('Inches(1.0), Inches(3.55), Inches(11.3), Inches(0.6), "RL for Sequential', 'Inches(1.0), Inches(4.4), Inches(6.2), Inches(0.9), "RL for Sequential')
body = body.replace('Inches(1.0), Inches(4.8), Inches(11.3), Inches(1.0), ["Samyak Bansal', 'Inches(1.0), Inches(5.6), Inches(6.2), Inches(0.9), ["Samyak Bansal')
body = body.replace('size=22)\ntextbox(s, Inches(1.0), Inches(5.6)', 'size=18)\ntextbox(s, Inches(1.0), Inches(5.6)')
body = body.replace('size=20, color=MUTED)\ntextbox(s, Inches(1.0), Inches(6.5)', 'size=17, color=MUTED)\ntextbox(s, Inches(1.0), Inches(6.95)')
body = body.replace('"Code: github.com/samyakbansal5-eng/rl-seqrec", size=14', '"Code: github.com/samyakbansal5-eng/rl-seqrec  |  Demo: rl-seqrec-web.vercel.app", size=13')

# ---- question slide: replace the right-hand boxes by a screenshot of the two recommenders
body = body.replace('''bullets(s, MX, TOP, CW, Inches(3.2), [
    "**Supervised** recommenders''', '''shot(s, "live_mid.png", Inches(6.3), TOP + Inches(0.1), Inches(6.5), Inches(2.6), "Same viewer, same random draws: supervised (left) vs RL (right)")
bullets(s, MX, TOP, Inches(5.5), Inches(4.2), [
    "**Supervised** recommenders''')
body = body.replace('"**Our question:** when does RL actually win, and does showing a slate of K items (re-ranking) change the answer?"], size=22, gap=14)',
                    '"**Our question:** when does RL actually win, and does showing a slate of K items (re-ranking) change the answer?"], size=18, gap=10)')

# ---- NEW demo slide after the question slide
demo = '''
# demo slide
s = new_slide("Live demo: the same viewer, two recommenders")
shot(s, "live_end.png", MX, TOP - Inches(0.05), Inches(8.3), Inches(5.0))
bullets(s, Inches(9.2), TOP, Inches(3.6), Inches(5.0), [
    "Real traces from the trained agents, replayed.",
    "Controls: effect strength **s**, slate size **K**, viewer.",
    "Supervised picks clickbait: a click now, then the viewer **leaves**.",
    "RL keeps satisfaction up: **7 clicks over 11 steps** vs 1 click.",
    "rl-seqrec-web.vercel.app"], size=15, gap=9)
slide_notes(s, "Show the site live if possible. In this trace (viewer 1, s = 1, K = 5) supervised shows clickbait, gets one click and loses the viewer; RL gets 7 clicks over 11 steps. One viewer is anecdote; the averages come next.")
'''
body = body.replace("# 3 midsem vs post", demo + "\n# 3 midsem vs post")

# ---- simulator slide: add how-it-works / clickbait screenshot
body = body.replace('bullets(s, MX, TOP, CW, Inches(4.5), [\n    "Preferences from matrix factorisation',
                    'shot(s, "how.png", MX, Inches(4.5), CW, Inches(2.4), "Site: how it works")\nbullets(s, MX, TOP, CW, Inches(4.0), [\n    "Preferences from matrix factorisation')
body = body.replace('"Agents see only user id, last 10 clicks and step; never satisfaction or the junk flag."], size=20, gap=12)',
                    '"Agents see only user id, last 10 clicks and step; never satisfaction or the junk flag."], size=17, gap=8)')

# ---- K=1 results slide: add averages screenshot under the bullets
body = body.replace('"Plain DQN over 500 items failed; top-20 candidates fixed it."], size=17, gap=10)',
                    '"Plain DQN over 500 items failed; top-20 candidates fixed it."], size=15, gap=6)')
body = body.replace('image(s, FIG_SIM, MX, TOP, Inches(6.8), Inches(4.8))', 'image(s, FIG_SIM, MX, TOP, Inches(6.8), Inches(4.8))')

# ---- regime slide: site heatmap
body = body.replace('image(s, FIG_REG, MX, TOP, Inches(8.2), Inches(3.6))', 'image(s, FIG_REG, MX, TOP, Inches(8.2), Inches(3.6))')
body = body.replace('bullets(s, Inches(9.0), TOP, Inches(3.8), Inches(3.6), [\n    "K = 5, s = 1: **+47%** clicks per session.",\n    "s = 0: about -4% for every K.",\n    "Supports the slate-size conjecture."], size=17, gap=10)',
                    'bullets(s, Inches(9.0), TOP, Inches(3.8), Inches(2.6), [\n    "K = 5, s = 1: **+47%** clicks per session.",\n    "s = 0: about -4% for every K.",\n    "Supports the slate-size conjecture."], size=16, gap=8)')

# ---- control (s=0) screenshot on the proposition slide
body = body.replace('callout(s, MX, Inches(5.1), CW, Inches(0.9), "RL can only help if what the user picks changes their future.", size=20)',
                    'callout(s, MX, Inches(5.1), CW, Inches(0.7), "RL can only help if what the user picks changes their future.", size=18)')

# ---- future work slide: demo link
body = body.replace('prs.save(OUT_F)', 'prs.save(OUT_F)')
body = body.replace('slide_notes(s, "Close with the one-sentence takeaway and invite questions.")',
                    'callout(s, MX, Inches(5.9), CW, Inches(0.7), "Try it: rl-seqrec-web.vercel.app  |  Code: github.com/samyakbansal5-eng/rl-seqrec", size=18)\nslide_notes(s, "Close with the one-sentence takeaway and invite questions.")')
body = body.replace('box(s, MX, TOP, Inches(5.9), Inches(4.2), "Contributions"', 'box(s, MX, TOP, Inches(5.9), Inches(4.2), "Contributions"')

body = body.replace("# 11 slate method", '\n# site: averages and regime map\ns = new_slide("In the demo: averages over 300 viewers and the regime map")\nshot(s, "avg.png", MX, TOP - Inches(0.05), CW, Inches(1.7))\nshot(s, "regime.png", MX + Inches(1.2), Inches(3.35), CW - Inches(2.4), Inches(3.1), "Click a cell on the site to replay that setting")\nslide_notes(s, "Top: K = 5, s = 1, supervised vs RL over 300 held-out viewers: clicks 2.40 vs 3.31, session length 4.6 vs 6.7, clickbait clicks 0.97 vs 0.56, first-slate click probability 0.62 vs 0.58. Bottom: the regime map as shown in the site.")\n' + "\n# 11 slate method")
exec(compile(helpers + "\n" + body, "netflix", "exec"))
