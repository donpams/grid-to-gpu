"""Week 7: build the 10-slide deck from the model's outputs.

Needs python-pptx. Run recommend.py first, then:  uv run python -m grid_to_gpu.deck
Figures come from the model. The slides are plain text and shapes, so they stay editable in Canva.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

from grid_to_gpu.cashflow import month_of_delay
from grid_to_gpu.recommend import BACKUP, LEAD, analyse
from grid_to_gpu.scorecard import DATA

OUT = Path("docs/grid-to-gpu-deck.pptx")
FONT = "DM Sans"
INK, BODY, MUTED, RULE = "13233A", "33415C", "5F6B7E", "D5DBE3"
LEAD_C, BACK_C, REST_C, PALE_C, PANEL = "C84B0C", "2B5C8A", "A9B4C2", "DCE2E9", "F3F5F8"
rgb = RGBColor.from_string


class Deck:
    def __init__(self):
        self.p = Presentation()
        self.p.slide_width, self.p.slide_height = Inches(13.333), Inches(7.5)
        self.n = 0

    def slide(self, title: str | None, notes: str, source: str = ""):
        self.s = self.p.slides.add_slide(self.p.slide_layouts[6])
        self.n += 1
        self.s.notes_slide.notes_text_frame.text = notes
        if title:
            self.text(title, .7, .5, 11.9, 1.05, 28, INK, bold=True, anchor="top")
            if source:
                self.text(f"Source: {source}", .7, 6.93, 10.9, .3, 11, MUTED)
            self.text(str(self.n), 12.0, 6.93, .63, .3, 11, MUTED, align="right")

    def text(self, t, x, y, w, h, size=16, color=BODY, bold=False, align="left", anchor="top"):
        """t is a string, or a list of paragraphs; a paragraph may be a list of (text, bold, color) runs."""
        f = self.s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)).text_frame
        f.word_wrap = True
        f.margin_left = f.margin_right = f.margin_top = f.margin_bottom = 0
        f.vertical_anchor = {"top": MSO_ANCHOR.TOP, "middle": MSO_ANCHOR.MIDDLE, "bottom": MSO_ANCHOR.BOTTOM}[anchor]
        for i, par in enumerate(t if isinstance(t, list) else [t]):
            q = f.paragraphs[0] if i == 0 else f.add_paragraph()
            q.alignment = {"left": PP_ALIGN.LEFT, "right": PP_ALIGN.RIGHT, "center": PP_ALIGN.CENTER}[align]
            q.line_spacing = 1.08
            if i:
                q.space_before = Pt(size * .5)
            for run in par if isinstance(par, list) else [(par, bold, color)]:
                r = q.add_run()
                r.text = run[0]
                r.font.name, r.font.size, r.font.bold = FONT, Pt(size), run[1]
                r.font.color.rgb = rgb(run[2])

    def box(self, x, y, w, h, color):
        b = self.s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
        b.fill.solid()
        b.fill.fore_color.rgb = rgb(color)
        b.line.fill.background()
        self.flat(b)

    def line(self, x, y, w, color=RULE):
        c = self.s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x), Inches(y), Inches(x + w), Inches(y))
        c.line.color.rgb, c.line.width = rgb(color), Pt(1)
        self.flat(c)

    @staticmethod
    def flat(shape):
        """Drop the theme style, which adds a shadow."""
        style = shape._element.find(qn("p:style"))
        if style is not None:
            shape._element.remove(style)

    def bars(self, rows, x, y, label_w, bar_w, row_h, top, size=14):
        """rows: (label, value, shown value, color). One shared scale, starting at zero."""
        for i, (label, v, shown, color) in enumerate(rows):
            yy, strong = y + i * row_h, color in (LEAD_C, BACK_C)
            self.text(label, x, yy, label_w - .15, row_h, size, INK if strong else BODY, strong, anchor="middle")
            w = max(bar_w * v / top, .03)
            self.box(x + label_w, yy + row_h * .17, w, row_h * .66, color)
            self.text(shown, x + label_w + w + .1, yy, 1.3, row_h, size, INK if strong else BODY, strong, anchor="middle")


def shade(r, other=REST_C):
    return LEAD_C if r == LEAD else BACK_C if r == BACKUP else other


def name(r):
    return {"Council Bluffs / Des Moines": "Council Bluffs", "Albuquerque area": "Albuquerque",
            "Columbus / New Albany": "Columbus", "Western Pennsylvania": "W. Pennsylvania"}.get(r, r)


def build(a: dict) -> Deck:
    if (a["lead"], a["backup"]) != (LEAD, BACKUP):
        raise SystemExit("The lead or backup site changed. Rewrite the slides before rebuilding them.")
    b = lambda musd: f"${musd / 1000:,.1f}B"
    mc, needs, wait, p = a["mc"], a["needs"], a["wait"], a["p"]
    score = pd.read_csv(DATA / "scorecard.csv").set_index("region")
    case = pd.read_csv(DATA / "cashflow_scenarios.csv").set_index("case")
    gap = needs.set_index("region").gap_musd
    month = month_of_delay(a["c"], a["site"], wait, p, LEAD)
    wins_in = int((case.no1 == LEAD).sum())
    nm = case.loc["New Mexico still grants its deal"]
    assert nm.no1.startswith("Albuquerque") and nm.no2.startswith(LEAD)
    nm_gap = abs(float(nm.no2.split("(")[1].rstrip(")").replace(",", "")))
    ahead, behind = a["slack_all"] - a["backup_wait"], a["backup_wait"] - a["slack_no_exempt"]
    pilot = a["slack_no_pilot"] - a["backup_wait"]
    mw = f"{p['it_load_mw']:.0f} MW"
    d = Deck()
    d.p.core_properties.title, d.p.core_properties.author = "Grid to GPU", "Godwin Pammichukwu Emefiele"
    d.p.core_properties.last_modified_by = d.p.core_properties.comments = ""

    # 1 cover
    d.slide(None, "Open with the question, not the method: a hyperscaler needs a new campus, power is the bottleneck, and the choice of region moves billions.")
    d.box(0, 0, 13.333, 7.5, INK)
    d.text("Grid to GPU", .9, 1.0, 8, .5, 20, "F2A477", bold=True)
    d.text(f"Where should a hyperscaler build its next {mw} AI training campus?", .9, 1.9, 11.2, 2.6, 44, "FFFFFF", bold=True)
    d.text("A site recommendation for 20 US regions, and how confident we can be in it", .9, 4.65, 10, .5, 20, "D5DBE3")
    d.text("Godwin Pammichukwu Emefiele  |  December 2026  |  Independent project using public data only", .9, 6.45, 11.5, .4, 14, "D5DBE3")

    # 2 answer
    d.slide("Lead with Richland Parish, hold Memphis as a live backup, and commit only when terms are firm",
            f"The answer first. Richland Parish leads on value and on risk, but it ranks first in only {mc.wins[LEAD]:.0%} of futures, so the recommendation is a rule for deciding, not just a place.",
            "Grid to GPU cash flow model and 20,000-run simulation")
    for i, (big, head, body, c) in enumerate([
        (b(a["base"]), "Lead: Richland Parish, LA", f"Present value over 20 years, {b(gap.min())} more than any other region in the base case.", LEAD_C),
        (b(a["dates"][BACKUP]), "Backup: Memphis, TN", "The most the backup option could add on average, if tax outcomes and power dates are known before choosing.", BACK_C),
        (f"{mc.wins[LEAD]:.0%}", "Confidence: moderate", f"Share of simulated futures where Richland Parish ranks first. Memphis is next at {mc.wins[BACKUP]:.0%}.", INK)]):
        x = .7 + i * 4.1
        d.text(big, x, 2.05, 3.7, .95, 54, c, bold=True)
        d.text(head, x, 3.15, 3.7, .4, 18, INK, bold=True)
        d.text(body, x, 3.62, 3.6, 1.4, 16)
    d.box(.7, 5.45, 11.93, 1.1, PANEL)
    d.text([[("Before committing: ", True, INK), ("a signed state sales tax exemption, a signed property tax deal, and a firm power date from the utility.", False, BODY)]], 1.0, 5.45, 11.3, 1.1, 18, anchor="middle")

    # 3 approach
    d.slide("Three tests, each harder than the last, took 20 regions to one recommendation",
            "Weights were fixed before any score was computed, so the ranking could not be tuned. The first test puts Memphis on top; the money and the uncertainty put Richland Parish on top. Say that openly.",
            "EIA, Lawrence Berkeley National Laboratory, FEMA, WRI Aqueduct, state tax law; full list in the repository")
    leaders = [score.score.idxmax(), a["lead"], mc.index[0]]
    for i, (h, q, how) in enumerate([
        ("Scorecard", "Which regions have the right basics?", "Seven factors on public data. Power price and time to power carry 30% each."),
        ("Cash flow", "Which site is worth the most?", "A monthly model over 20 years: land, building, servers, power and taxes."),
        ("Simulation", "Which site holds up when we are wrong?", "20,000 futures varying waits, taxes, prices, costs and state pauses.")]):
        x = .7 + i * 4.1
        d.line(x, 2.1, 3.7, INK)
        d.text(h, x, 2.3, 3.7, .5, 24, INK, bold=True)
        d.text(q, x, 2.9, 3.6, .75, 18, INK)
        d.text(how, x, 3.85, 3.6, 1.2, 16)
        d.text("Top site", x, 5.35, 3.6, .3, 14, MUTED)
        d.text(leaders[i], x, 5.65, 3.6, .5, 24, shade(leaders[i]), bold=True)

    # 4 waits
    w = wait.sort_values()
    d.slide(f"Waits for power run from {w.min():.0f} to {w.max():.0f} months, and each month of delay costs about ${month:,.0f}M",
            "The weakest data in the project. These waits come from power plants joining the grid, not data centers, and pale bars lean on a regional average because the state has few or no completed projects.",
            "Lawrence Berkeley National Laboratory interconnection queue data. Cost of delay: Richland Parish, averaged over a one-year delay")
    thin = score["flags"].fillna("").str.contains("thin wait data")
    rows = [(name(r), v, f"{v:.0f}", BACK_C if r == BACKUP else shade(r, PALE_C if thin[r] else REST_C)) for r, v in w.items()]
    d.text("Expected months from request to power", .7, 1.75, 7, .35, 16, INK, bold=True)
    for k in (0, 1):
        d.bars(rows[k * 10:k * 10 + 10], .7 + k * 6.15, 2.2, 1.95, 3.2, .4, w.max())
    d.box(.7, 6.42, .2, .2, PALE_C)
    d.text("Pale bars, and Memphis: little or no local data, so the estimate leans on a regional average", 1.0, 6.36, 11, .32, 14, MUTED)

    # 5 scorecard
    top = score.sort_values("score", ascending=False).head(8)
    d.slide("On the basics, Memphis and Richland Parish lead: affordable power, no server tax and usable waits",
            "Memphis ranks first here. Its lead over Richland Parish is small and partly rests on an estimated wait. If thin-data regions waited 53 months like the well-measured ones, Richland Parish would lead.",
            "Grid to GPU scorecard; weights fixed before scoring")
    d.text("Weighted score out of 100, top 8 of 20 regions", .7, 1.75, 7, .35, 16, INK, bold=True)
    d.bars([(name(r), v, f"{v:.0f}", shade(r)) for r, v in top.score.items()], .7, 2.25, 2.1, 4.3, .53, 100, 16)
    d.text("How the two leaders compare", 8.5, 1.75, 4.1, .35, 16, INK, bold=True)
    d.text("Richland", 10.25, 2.25, 1.15, .35, 14, LEAD_C, True, "right")
    d.text("Memphis", 11.5, 2.25, 1.13, .35, 14, BACK_C, True, "right")
    for i, (lab, col, fmt) in enumerate([("Power, $/MWh", "power_price", "{:.0f}"), ("Wait, months", "time_to_power", "{:.0f}"),
                                       ("Server tax", "server_tax", "{:.0f}%"), ("Water stress", "water", "{:.1f} / 5"), ("Total score", "score", "{:.0f}")]):
        y = 2.65 + i * .6
        d.line(8.5, y, 4.13)
        d.text(lab, 8.5, y, 1.9, .6, 16, anchor="middle")
        for r, x in ((LEAD, 10.25), (BACKUP, 11.5)):
            d.text(fmt.format(score.loc[r, col]), x, y, 1.13, .6, 16, INK, lab == "Total score", "right", "middle")

    # 6 cash flow
    g = pd.concat([needs.head(7), needs.tail(2)])
    d.slide(f"In dollars, Richland Parish is worth {b(gap.min())} more than the next best site",
            f"Richland Parish leads in {wins_in} of {len(case)} scenarios. It loses if compute is worth $22M per MW-year, because then speed matters more than cost, and if New Mexico still grants its deal. Trust the gaps more than the totals: the totals assume today's compute prices for 20 years.",
            f"Grid to GPU cash flow model: {mw}, 20 years, {p['discount_rate']:.0%} real discount rate, compute at ${p['compute_value_musd_per_mw_yr']:.1f}M per MW-year")
    d.text("Present value lost by choosing another site", .7, 1.75, 7, .35, 16, INK, bold=True)
    d.bars([(name(r.region), r.gap_musd, b(r.gap_musd), shade(r.region)) for r in g.itertuples()], .7, 2.25, 2.1, 4.3, .48, gap.max(), 16)
    d.text(f"{wins_in} of {len(case)}", 9.0, 2.2, 3.6, .9, 48, LEAD_C, bold=True)
    d.text("scenarios keep Richland Parish first", 9.0, 3.1, 3.6, .7, 18, INK, bold=True)
    d.text(["It loses the lead when:", "Compute sells for $22M per MW-year, so the fastest sites win", "New Mexico still grants Albuquerque its tax deal"], 9.0, 4.05, 3.6, 2.2, 16)

    # 7 simulation
    m = mc.head(6)
    d.slide(f"Across 20,000 futures Richland Parish is the best bet, but it ranks first only {mc.wins[LEAD]:.0%} of the time",
            "Average shortfall is regret: how much worse a site did than whichever site turned out best in that future. The two sites' power waits drive most of the difference between them.",
            "Grid to GPU simulation, 20,000 runs. Tax deal and pause odds are the author's judgement")
    d.text("Average shortfall against the best site in each future", .7, 1.75, 7, .35, 16, INK, bold=True)
    d.text("Ranks first", 7.75, 1.75, 1.3, .35, 16, INK, True, "right")
    d.bars([(name(r), v.avg_regret, b(v.avg_regret), shade(r)) for r, v in m.iterrows()], .7, 2.3, 2.1, 3.5, .66, m.avg_regret.max(), 16)
    for i, r in enumerate(m.index):
        d.text(f"{m.wins[r]:.0%}", 7.75, 2.3 + i * .66, 1.3, .66, 16, INK, r in (LEAD, BACKUP), "right", "middle")
    d.box(9.75, 1.75, 2.88, 4.55, PANEL)
    d.text("What this means", 10.0, 2.0, 2.4, .4, 18, INK, bold=True)
    d.text(["No site is a sure thing, so a second option has real value.",
            f"Richland Parish loses money in {mc.loses_money[LEAD]:.0%} of futures. Northern Virginia does in {mc.loses_money['Northern Virginia']:.0%}."], 10.0, 2.55, 2.4, 3.6, 16)

    # 8 policy
    d.slide("A final policy check took New Mexico's tax deal out of the plan, and Albuquerque out of the lead",
            "Albuquerque led until a check of the November 2026 election results. The model had rated New Mexico low risk without evidence. The pause is still a pledge, so recheck after January 1.",
            "Santa Fe New Mexican; Alston & Bird, December 2026; Grid to GPU cash flow model")
    for x, head, big, sub, c in ((.7, "If New Mexico grants the deal", f"+{b(nm_gap)}", "Albuquerque ahead of Richland Parish", BACK_C),
                                 (4.8, "If it does not (base case)", f"\u2212{b(gap['Albuquerque area'])}", "Albuquerque behind Richland Parish", LEAD_C)):
        d.line(x, 2.1, 3.6, INK)
        d.text(head, x, 2.3, 3.6, .4, 18, INK, bold=True)
        d.text(big, x, 2.95, 3.6, 1.0, 54, INK if c == BACK_C else c, bold=True)
        d.text(sub, x, 4.05, 3.5, .7, 16)
    d.text("What the check found", 9.0, 2.05, 3.6, .4, 18, INK, bold=True)
    d.text(["The incoming governor pledged to pause large new data centers on day one.",
            "Draft bills for 2027 would limit or bar the bonds behind the tax deal.",
            "Louisiana's sales tax exemption is now by invitation only."], 9.0, 2.6, 3.6, 3.2, 16)
    d.box(.7, 5.45, 7.7, 1.0, PANEL)
    d.text("Albuquerque stays on the watch list. Revisit it after the 2027 session.", 1.0, 5.45, 7.2, 1.0, 16, INK, anchor="middle")

    # 9 rule
    d.slide("The decision rule: secure the sales tax exemption first, because losing it hands the lead to Memphis",
            f"Walk one row aloud. If everything holds, Richland Parish can be powered {ahead} months after Memphis and still be worth more. Without the exemption it must be powered well before Memphis.",
            "Grid to GPU tipping-point analysis, base case with one term changed at a time")
    cols = ((.7, 4.6), (5.6, 2.2), (8.2, 4.43))
    for (x, wd), h in zip(cols, ("If Richland Parish", "Value lost", "It still beats Memphis if its power arrives")):
        d.text(h, x, 1.95, wd, .4, 16, MUTED, bold=True)
    for i, (t, loss, rule, c) in enumerate((
        ("gets every term as assumed", "None", f"up to {ahead} months later", INK),
        ("loses the property tax deal", b(a["loss_pilot"]), f"up to {pilot} months later", INK),
        ("loses the sales tax exemption", b(a["loss_exempt"]), f"at least {behind} months earlier", LEAD_C))):
        y = 2.45 + i * 1.0
        d.line(.7, y, 11.93)
        for (x, wd), t2, s, bold in zip(cols, (t, loss, rule), (18, 20, 22), (False, True, True)):
            d.text(t2, x, y, wd, 1.0, s, c, bold, anchor="middle")
    d.box(.7, 5.7, 11.93, .95, PANEL)
    d.text(f"Holding Memphis adds {b(a['taxes'][BACKUP])} on average once tax outcomes are known, and up to {b(a['dates'][BACKUP])} with firm power dates too.", 1.0, 5.7, 11.3, .95, 16, INK, anchor="middle")

    # 10 gaps
    d.slide("The biggest unknown is whether Richland Parish can power a second giant customer; ask that first",
            "End on what you do not know. Meta is already building there, and most new generation approved is for Meta. The model cannot answer whether a second 300 MW customer can be served.",
            "docs/RECOMMENDATION.md in the project repository")
    d.text("What the model cannot see", .7, 1.9, 5.5, .4, 16, MUTED, bold=True)
    d.text("How to settle it", 6.9, 1.9, 5.7, .4, 16, MUTED, bold=True)
    for i, (q, act) in enumerate((
        ("Who gets the power. New plants approved there are mostly for Meta.", "File requests with Entergy Louisiana and Memphis's utility on the same day. Ask each for a firm date."),
        ("Whether tax terms will be offered. The odds used are judgement.", "Seek an invitation from Louisiana Economic Development. $200M must be invested by July 1, 2029."),
        ("Local politics. At least nine Tennessee cities and counties have adopted pauses.", "Check Memphis and Shelby County rules before spending money."),
        ("Room to grow to 1 GW, and compute prices beyond today's.", "Screen parcels for expansion. Rerun the model with new contract prices."))):
        y = 2.35 + i * 1.08
        d.line(.7, y, 11.93)
        d.text(q, .7, y, 5.6, 1.08, 16, INK, i == 0, anchor="middle")
        d.text(act, 6.9, y, 5.7, 1.08, 16, anchor="middle")
    return d


def main() -> None:
    build(analyse()).p.save(OUT)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
