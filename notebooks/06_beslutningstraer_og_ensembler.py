import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")

with app.setup:
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from matplotlib.figure import Figure

    # Shared course plot style: validated colour-blind-safe categorical order, recessive axes.
    COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
    plt.rcParams.update({
        "figure.dpi": 100,
        "figure.facecolor": "#fcfcfb",
        "axes.facecolor": "#fcfcfb",
        "axes.edgecolor": "#c3c2b7",
        "axes.labelcolor": "#52514e",
        "axes.titlecolor": "#0b0b0b",
        "axes.titlesize": 12,
        "axes.grid": True,
        "grid.color": "#e1e0d9",
        "grid.linewidth": 0.8,
        "xtick.color": "#898781",
        "ytick.color": "#898781",
        "axes.prop_cycle": plt.cycler(color=COLORS),
        "axes.spines.top": False,
        "axes.spines.right": False,
        "lines.linewidth": 2,
        "lines.markersize": 7,
        "legend.frameon": False,
        "font.size": 11,
    })
    INK_MUTED = "#898781"


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # 06 Beslutningstrær og ensembler: fra ett tre til en hel skog

    Så langt har modellene våre vært **formler**: en vektet sum gjennom sigmoid (02), en rett linje eller et polynom (04), eller Bayes' teorem med sannsynligheter (05). Nå kommer en helt annen type modell: et **tre av ja/nei-spørsmål**. Det ligner på hvordan en lege tenker: «Har pasienten feber? Ja. Har hen hoste? Nei. Da er det sannsynligvis …».

    Notatboken har to deler, og de henger sammen som én historie:

    - **Del A, ett tre.** Hvordan et beslutningstre velger spørsmålene sine (Gini og entropi), hvordan det bygges steg for steg, og hvordan det også kan svare med tall (regresjonstrær).
    - **Del B, mange trær.** Ett tre er ustabilt. Når vi setter mange trær sammen til et **ensemble**, blir resultatet mye bedre. Du lærer bagging, random forest, AdaBoost og gradient boosting.

    **Hva lærer du her?**

    - Navnene på delene av et tre (**rotnode**, **beslutningsnode**, **løvnode**, **stump**), og å **lese et tre** fra en figur (`x[0] <= 2.0`, samples, value).
    - Å regne **Gini-urenhet** for en node og **vektet Gini** etter en splitt, og å velge splitten med lavest verdi (eksamen 2025, oppgave 2.4).
    - Å regne **entropi** og **informasjonsgevinst** med tall. Det gjør ikke notatene.
    - Største og minste verdi for Gini og entropi, også når det er flere enn to klasser (her er notatene litt upresise).
    - Å skrive **pseudokoden** for å bygge et tre, med de tre **stoppkriteriene** og regelen for løvnoder. Notatene sier at du skal kunne dette.
    - **Regresjonstrær**: hvorfor de gir en trappefunksjon, at de velger splitten med **lavest varians** (eksamen 2025, oppgave 4.4), at dybden styrer overtilpasning, og at trær ikke trenger skalering.
    - **Ensembler**: parallelt, sekvensielt og hierarkisk, og forskjellen på trening og inferens.
    - **Bagging** og **random forest**: bootstrap, aggregering, og hvorfor tilfeldige features gjør skogen bedre (eksamen 2024, oppgave 16; eksamen 2025, oppgave 3.1–3.2).
    - **AdaBoost** og **gradient boosting**: vekter, $\alpha$, residualer og læringsrate, og hvorfor gradient boosting er gradient descent (eksamen 2024, oppgave 17; eksamen 2025, oppgave 3.3–3.4).

    | | |
    |---|---|
    | **Emnekart** | §7 «Beslutningstrær og regresjonstrær» og §9 «Ensemble-modeller: bagging, random forest og boosting» (alle punktene i begge sjekklistene). Hull nr. 7, 9 og 13 i §18 og feil nr. 6 og 9 i §19. |
    | **Notatene** | s. 18–20 (noder, Gini, entropi, bygging og pseudokode, likn. 44–49, Fig. 9, Tabell 6), s. 29–31 (regresjonstrær, Fig. 15–16, Tabell 8), s. 31–33 (ensembler, bagging, random forest, AdaBoost og gradient boosting, Fig. 17–18). |
    | **Forkunnskaper** | `02_logistisk_regresjon_og_gradient_descent.py`: gradient descent (del 5) og entropi (del 9.1). `04_regresjon_overtilpasning_bias_varians.py`: MSE (del 2), kryssvalidering og **bootstrap** (del 8), bias–varians (del 9). `00_forkunnskaper.py`: logaritmer og $\log_2$ (del 2), gjennomsnitt og varians (del 5). |
    | **Eksamensvekt** | Trær 3 av 79 spørsmål (4 %) og ensembler 6 av 79 (8 %). Til sammen nesten hvert åttende spørsmål, og de fleste er rene «kan du ideen?»-spørsmål. |

    **Slik fungerer quizene.** Etter hver del kommer noen korte spørsmål. Velger du et alternativ, får du straks vite om det er riktig, **og hvorfor**. Prøv gjerne de gale alternativene også: forklaringene viser de vanligste misforståelsene, og det er akkurat dem eksamen prøver å lure deg med. På regneoppgaver skriver du inn et tall (bruk punktum som desimaltegn, f.eks. `0.42`) og kan åpne «Vis løsning» for utregningen steg for steg. Helt til slutt kommer en **eksamenstrening** med alle de ekte eksamensspørsmålene om trær og ensembler.
    """)
    return


@app.function(hide_code=True)
def shuffled_options(options):
    """Return a shuffled copy, with the same order every time for these options."""
    import random

    items = list(options)
    random.Random(repr(tuple(options))).shuffle(items)
    return items


@app.function(hide_code=True)
def mc_quiz(options, correct):
    """Multiple-choice question as a radio group (one right answer).

    options: dict {option text: explanation}. The option text is plain text,
        because radio labels do not render LaTeX (use unicode: σ, ², ·, ≠, ∩, ⁻¹).
        The explanation is markdown (LaTeX allowed). It is shown when that option
        is picked, so for a wrong option explain the misconception behind it.
    correct: the option text (a key of `options`) that is right.

    Returns a mo.ui.radio whose value is (is_correct, explanation). Assign it to a
    global in one cell and show it with quiz_block(question, radio) in another.
    """
    if correct not in options:
        raise ValueError(f"correct={correct!r} is not one of the options")
    return mo.ui.radio(
        options={text: (text == correct, options[text]) for text in shuffled_options(options)},
        label="Velg ett svar:",
    )


@app.function(hide_code=True)
def quiz_feedback(radio):
    """Feedback callout for a radio made by mc_quiz: neutral until answered,
    green with the reason when right, orange with the misconception when wrong."""
    if radio.value is None:
        return mo.callout(mo.md("Velg et svar for å få tilbakemelding."), kind="neutral")
    is_correct, explanation = radio.value
    head = "**Riktig!** " if is_correct else "**Ikke helt.** "
    return mo.callout(mo.md(head + explanation), kind="success" if is_correct else "warn")


@app.function(hide_code=True)
def quiz_block(question, radio):
    """Question (markdown) + radio + feedback, stacked. Call it in a different
    cell than the one that created `radio` (marimo reads .value reactively)."""
    return mo.vstack([mo.md(question), radio, quiz_feedback(radio)])


@app.function(hide_code=True)
def check_answer(value, correct, tol, hint=None):
    """Instant feedback for a numeric answer box (mo.ui.number).
    `hint` (markdown, optional) is shown when the answer is wrong."""
    if value is None:
        return mo.md("")
    if abs(value - correct) <= tol:
        return mo.callout(mo.md("**Riktig!**"), kind="success")
    text = "Ikke helt. Prøv igjen, eller åpne løsningen under."
    if hint:
        text = f"Ikke helt. {hint}"
    return mo.callout(mo.md(text), kind="warn")


@app.function(hide_code=True)
def calc_block(question, field, correct, tol, solution, hint=None):
    """Numeric exercise: question (markdown), the mo.ui.number field, instant
    feedback from check_answer and a «Vis løsning» accordion with the full
    step-by-step solution (markdown). Call it in a different cell than the one
    that created `field`."""
    return mo.vstack([
        mo.md(question),
        field,
        check_answer(field.value, correct, tol, hint),
        mo.accordion({"Vis løsning": mo.md(solution)}),
    ])


@app.function(hide_code=True)
def exam_trap(text):
    """Red «Typisk eksamensfelle» callout (markdown text)."""
    return mo.callout(mo.md("**Typisk eksamensfelle.** " + text), kind="danger")


@app.function(hide_code=True)
def where_used(text):
    """Blue «Hvor brukes dette i kurset?» callout (markdown text)."""
    return mo.callout(mo.md("**Hvor brukes dette i kurset?** " + text), kind="info")


@app.function(hide_code=True)
def tex(x, d=3):
    """Format a number for use inside LaTeX (decimal comma written as {,})."""
    s = f"{x:.{d}f}"
    if float(s) == 0:
        s = s.lstrip("-")
    return s.replace(".", "{,}")


@app.function(hide_code=True)
def gini_counts(*counts):
    """Gini impurity 1 − Σ p_i² from class counts, e.g. gini_counts(3, 7) = 0.42 (notes eq. 44)."""
    c = np.asarray(counts, dtype=float)
    if c.sum() == 0:
        return 0.0
    p = c / c.sum()
    return float(1 - np.sum(p**2))


@app.function(hide_code=True)
def entropy_counts(*counts):
    """Entropy −Σ p_i log2 p_i in bits from class counts (notes eq. 46). 0·log 0 counts as 0."""
    c = np.asarray(counts, dtype=float)
    if c.sum() == 0:
        return 0.0
    p = c / c.sum()
    p = p[p > 0]
    return float(-np.sum(p * np.log2(p)))


@app.function(hide_code=True)
def blank_quiz(options, correct):
    """Fill-in-the-blank as a dropdown. Same contract as mc_quiz: options is
    {option text: explanation}, value is (is_correct, explanation) or None."""
    if correct not in options:
        raise ValueError(f"correct={correct!r} is not one of the options")
    return mo.ui.dropdown(
        options={text: (text == correct, options[text]) for text in shuffled_options(options)},
        label="",
    )


@app.function(hide_code=True)
def diagram_box(ax, x, y, text, fc="#ffffff", ec="#c3c2b7", fontsize=9.5, color="#0b0b0b", pad=0.45):
    """A rounded text box for hand-drawn diagrams (trees, ensemble schemes)."""
    ax.text(x, y, text, ha="center", va="center", fontsize=fontsize, color=color, zorder=3,
            bbox=dict(boxstyle=f"round,pad={pad}", fc=fc, ec=ec, lw=1.2))


@app.function(hide_code=True)
def diagram_arrow(ax, x0, y0, x1, y1, text=None, color="#898781", text_offset=(0.0, 0.0)):
    """A grey arrow from (x0, y0) to (x1, y1) with an optional small label at its middle."""
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), zorder=2,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.3, shrinkA=14, shrinkB=14))
    if text:
        ax.text((x0 + x1) / 2 + text_offset[0], (y0 + y1) / 2 + text_offset[1], text,
                ha="center", va="center", fontsize=8.5, color="#52514e", zorder=4,
                bbox=dict(boxstyle="round,pad=0.15", fc="#fcfcfb", ec="none"))


@app.function(hide_code=True)
def draw_tree(ax, nodes, edges):
    """Draw a tree. nodes: {id: (x, y, text, kind)} with kind 'root' | 'decision' | 'leaf'.
    edges: [(parent_id, child_id, label)]. Root/decision nodes are white, leaves green-tinted."""
    fills = {"root": "#e8f0fb", "decision": "#ffffff", "leaf": "#e3f5ec"}
    edges_col = {"root": COLORS[0], "decision": "#c3c2b7", "leaf": COLORS[2]}
    for parent, child, label in edges:
        x0, y0 = nodes[parent][:2]
        x1, y1 = nodes[child][:2]
        ax.plot([x0, x1], [y0, y1], color="#c3c2b7", lw=1.3, zorder=1)
        if label:
            ax.text(0.5 * (x0 + x1), 0.5 * (y0 + y1), label, ha="center", va="center", fontsize=8.5,
                    color="#52514e", zorder=2, bbox=dict(boxstyle="round,pad=0.15", fc="#fcfcfb", ec="none"))
    for x, y, text, kind in nodes.values():
        diagram_box(ax, x, y, text, fc=fills[kind], ec=edges_col[kind])
    ax.axis("off")


@app.function(hide_code=True)
def anatomy_figure():
    """Notes Fig. 9 redrawn: (a) a small decision tree with node names, (b) a stump."""
    fig = Figure(figsize=(10.4, 4.3), layout="constrained")
    ax, ax2 = fig.subplots(1, 2, width_ratios=[1.6, 1])
    nodes = {
        "r": (0.5, 0.88, "Regner det?", "root"),
        "a": (0.22, 0.52, "Bli inne", "leaf"),
        "b": (0.72, 0.52, "Under 5 °C?", "decision"),
        "c": (0.52, 0.14, "Bli inne", "leaf"),
        "d": (0.92, 0.14, "Spill fotball", "leaf"),
    }
    edges = [("r", "a", "ja"), ("r", "b", "nei"), ("b", "c", "ja"), ("b", "d", "nei")]
    draw_tree(ax, nodes, edges)
    ax.set_xlim(0, 1.18)
    ax.set_ylim(0, 1)
    for x, y, name in [(0.62, 0.88, "← rotnode"), (0.86, 0.52, "← beslutningsnode"), (0.33, 0.52, "← løvnode"), (1.06, 0.14, "← løvnode")]:
        ax.text(x, y, name, ha="left", va="center", fontsize=9, color=INK_MUTED, style="italic")
    ax.set_title("(a) Et beslutningstre: skal vi spille fotball ute?")

    nodes2 = {
        "r": (0.5, 0.8, "Regner det?", "root"),
        "a": (0.22, 0.25, "Bli inne", "leaf"),
        "b": (0.78, 0.25, "Spill fotball", "leaf"),
    }
    draw_tree(ax2, nodes2, [("r", "a", "ja"), ("r", "b", "nei")])
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1)
    ax2.set_title("(b) En stump: ett spørsmål, to løv")
    return fig


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Del A: Ett tre

    ## 1. Hva er et beslutningstre?

    ### 1.1 Et spill med ja/nei-spørsmål

    Kjenner du leken «20 spørsmål»? Én tenker på et dyr, og de andre gjetter ved å stille ja/nei-spørsmål: «Kan det fly? Nei. Bor det i vann? Ja. Er det større enn en bil? Ja. Er det en hval?». Gode spillere starter med spørsmål som **deler mulighetene mest mulig** i to. «Er det en hval?» som første spørsmål er dårlig: svaret er nesten alltid nei, og du har lært lite.

    Et **beslutningstre** (*decision tree*) er nøyaktig dette: et flytskjema av ja/nei-spørsmål om dataene. Du starter øverst og følger svarene ned til du når en slutt. Der står svaret.

    ### 1.2 Navnene på delene

    Notatene (s. 18) bruker disse navnene. Se figur 1.

    - **Rotnoden** (*root node*) er toppen av treet. Der kommer alle dataene inn, og der stilles det første spørsmålet.
    - **Beslutningsnoder** (*decision nodes*) er nodene under roten som stiller et nytt spørsmål. Spørsmålet kalles et **splittkriterium** (*splitting criterion*), fordi det **splitter** (deler) dataene i to grupper.
    - **Løvnoder** (*leaf nodes*) er nodene nederst. De stiller ikke flere spørsmål, men inneholder **svaret** (prediksjonen).
    - En **trestump** (*tree stump*) er det minste treet: én rotnode og to løv. Altså **ett** spørsmål. Et stort tre er bygd av mange stumper satt oppå hverandre.

    Hvert spørsmål handler om **én feature**, for eksempel «Er temperaturen under 5 °C?». I kurset har hvert spørsmål **to** mulige svar (ja eller nei), så treet deler seg alltid i to.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack([
        anatomy_figure(),
        mo.md(r"""
    *Figur 1.* (a) Et lite beslutningstre. Den blå rotnoden stiller det første spørsmålet. Den hvite beslutningsnoden stiller det neste. De grønne løvnodene gir svaret. Følg pilene: regner det ikke, og det er 8 °C, ender du i «Spill fotball». (b) En stump er et tre med bare ett spørsmål. Stumper blir viktige i del B (AdaBoost).
    """),
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 1.3 Hvem bestemmer spørsmålene?

    I figur 1 fant vi på spørsmålene selv. I maskinlæring **lærer** treet spørsmålene fra treningsdataene: hvilken feature det skal spørre om, hvilken **terskel** (*threshold*) det skal bruke («under 5 °C» eller «under 12 °C»?), og i hvilken rekkefølge. Det er hele treningen.

    Regelen er den samme som i «20 spørsmål»: **velg spørsmålet som gjør deg sikrest mest mulig**. Notatene (s. 18) sier at vi alltid vil velge splitten som «reduserer usikkerheten mest mulig». For å gjøre det trenger vi et tall som måler usikkerhet. Notatene nevner tre slike mål: **log loss** (kjent fra 02), **Gini-urenhet** og **entropi**. De to siste er tema for del 2 og 3.

    To ting å merke seg allerede nå:

    - Samme treningsdata kan gi **mange ulike trær** (notatene s. 18), for eksempel hvis vi begrenser dybden ulikt. Det blir viktig i del B.
    - Et tre er lett å **tolke**: du kan lese spørsmålene og forstå hvorfor det svarer som det gjør. Spørsmål høyt oppe i treet er viktigere enn spørsmål langt nede (notatene s. 31).
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### Test deg selv (del 1)
    """)
    return


@app.cell(hide_code=True)
def _():
    quiz_1_1 = mc_quiz(
        {
            "En løvnode": r"Riktig. Løvnodene står nederst, stiller ingen nye spørsmål og inneholder prediksjonen (notatene s. 18).",
            "Rotnoden": r"Rotnoden er **toppen** av treet. Der kommer alle dataene inn, og den stiller det første spørsmålet. Den gir ikke svaret.",
            "En beslutningsnode": r"En beslutningsnode stiller et spørsmål og sender dataene videre. Svaret ligger lenger ned.",
            "En stump": r"En stump er et helt (lite) **tre**: én rotnode og to løv. Den er ikke én bestemt node.",
        },
        correct="En løvnode",
    )
    quiz_1_2 = mc_quiz(
        {
            "Én rotnode med ett spørsmål og to løvnoder": r"Riktig. Stumpen er det minste mulige treet, med dybde $1$. I kurset holder vi oss til to utfall per spørsmål.",
            "Et tre der alle løvnodene er rene (bare én klasse)": r"Rene løv er et mål, men det har ingenting med ordet stump å gjøre. En stump kan godt ha blandede løv.",
            "Den nederste delen av et stort tre, under alle beslutningsnodene": r"Det nederste er løvnodene. En stump er et eget, lite tre.",
            "Et tre som er beskåret etter treningen": r"Å beskjære trær (*pruning*) er ikke en del av pensum. En stump er rett og slett et tre med bare ett spørsmål.",
        },
        correct="Én rotnode med ett spørsmål og to løvnoder",
    )
    return quiz_1_1, quiz_1_2


@app.cell(hide_code=True)
def _(quiz_1_1):
    quiz_block(r"**Spørsmål 1.1.** Hvilken node i et beslutningstre inneholder **prediksjonen**?", quiz_1_1)
    return


@app.cell(hide_code=True)
def _(quiz_1_2):
    quiz_block(r"**Spørsmål 1.2.** Hva er en **trestump** (*tree stump*)?", quiz_1_2)
    return


@app.function(hide_code=True)
def impurity_figure(show_entropy=False):
    """Binary Gini (and optionally entropy) as a function of p = share of class 1.
    The three rows of notes Table 6 are marked on the Gini curve."""
    p = np.linspace(0.0005, 0.9995, 400)
    g_curve = 1 - p**2 - (1 - p) ** 2
    fig = Figure(figsize=(7.6, 3.9), layout="constrained")
    ax = fig.subplots()
    ax.plot(p, g_curve, color=COLORS[0], label="Gini = 1 − p² − (1 − p)²")
    if show_entropy:
        ent = -p * np.log2(p) - (1 - p) * np.log2(1 - p)
        ax.plot(p, ent, color=COLORS[1], label="entropi = −p log₂ p − (1 − p) log₂(1 − p)")
        ax.plot(p, ent / 2, color=COLORS[1], linestyle="--", linewidth=1.4, label="entropi / 2 (samme form som Gini)")
        ax.set_ylim(0, 1.08)
        ax.set_title("Gini og entropi for to klasser: samme form, ulik skala")
    else:
        spots = [((0, 10), "Alt A: (0, 10)", (0.78, 0.07)), ((3, 7), "Alt B: (3, 7)", (0.76, 0.44)),
                 ((5, 5), "Alt C: (5, 5)", (0.20, 0.53))]
        for (n1, n2), name, xy in spots:
            pp = n2 / 10
            g = gini_counts(n1, n2)
            ax.plot([pp], [g], "o", color=COLORS[1], zorder=5, clip_on=False)
            ax.annotate(f"{name}\nGini = {g:.2f}".replace(".", ","), (pp, g), xytext=xy, fontsize=9, color="#52514e",
                        arrowprops=dict(arrowstyle="-", color="#c3c2b7", lw=1))
        ax.set_ylim(0, 0.62)
        ax.set_title("Gini-urenhet for to klasser")
    ax.axhline(0.5, color="#c3c2b7", linewidth=1, linestyle=":")
    ax.set_xlim(0, 1)
    ax.set_xlabel("p = andel av klasse 1 i noden")
    ax.set_ylabel("urenhet")
    ax.legend(loc="lower center" if not show_entropy else "upper left", fontsize=9)
    return fig


@app.function(hide_code=True)
def students():
    """The running example: hours read before a test and whether the student passed (1) or not (0)."""
    names = list("ABCDEFGHIJ")
    hours = np.array([1.0, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0])
    passed = np.array([0, 0, 1, 0, 1, 1, 1, 1, 1, 1])
    return names, hours, passed


@app.function(hide_code=True)
def student_splits():
    """Every candidate threshold (midpoints) for the students, with counts, Gini, entropy and their weighted versions."""
    _, hours, passed = students()
    rows = []
    for t in (hours[:-1] + hours[1:]) / 2:
        left, right = passed[hours <= t], passed[hours > t]
        cl = (int(np.sum(left == 0)), int(np.sum(left == 1)))
        cr = (int(np.sum(right == 0)), int(np.sum(right == 1)))
        n1, n2 = len(left), len(right)
        g1, g2 = gini_counts(*cl), gini_counts(*cr)
        e1, e2 = entropy_counts(*cl), entropy_counts(*cr)
        rows.append(dict(t=float(t), cl=cl, cr=cr, n1=n1, n2=n2, g1=g1, g2=g2, gw=(n1 * g1 + n2 * g2) / 10,
                         e1=e1, e2=e2, ew=(n1 * e1 + n2 * e2) / 10))
    return rows


@app.function(hide_code=True)
def student_figure(t=3.5):
    """The ten students on an hours axis, coloured by pass/fail, split at threshold t."""
    names, hours, passed = students()
    fig = Figure(figsize=(8.6, 2.6), layout="constrained")
    ax = fig.subplots()
    for cls, col, lab in [(0, COLORS[0], "stryk (0)"), (1, COLORS[1], "bestått (1)")]:
        m = passed == cls
        ax.scatter(hours[m], np.zeros(m.sum()), s=170, color=col, edgecolor="#fcfcfb", linewidth=1.2, zorder=4, label=lab)
    for n, h in zip(names, hours):
        ax.text(h, 0.32, n, ha="center", va="center", fontsize=9, color="#52514e")
    ax.axvline(t, color="#0b0b0b", linestyle="--", linewidth=1.4)
    left, right = passed[hours <= t], passed[hours > t]
    ax.text(t - 0.15, -0.55, f"timer ≤ {t:g}:  {np.sum(left == 0)} stryk, {np.sum(left == 1)} bestått".replace(".", ","),
            ha="right", fontsize=9.5, color="#52514e")
    ax.text(t + 0.15, -0.55, f"timer > {t:g}:  {np.sum(right == 0)} stryk, {np.sum(right == 1)} bestått".replace(".", ","),
            ha="left", fontsize=9.5, color="#52514e")
    ax.set_ylim(-0.85, 0.6)
    ax.set_xlim(0.3, 9.7)
    ax.set_yticks([])
    ax.grid(False)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("timer lest før prøven")
    ax.set_title("Ti elever, delt med spørsmålet «Leste du mer enn 3,5 timer?»")
    ax.legend(loc="upper left", fontsize=9, ncols=2, bbox_to_anchor=(0, 1.02))
    return fig


@app.function(hide_code=True)
def p2_root_figure():
    """The root split from Project 2 drawn the way sklearn's plot_tree shows it."""
    fig = Figure(figsize=(9.4, 3.6), layout="constrained")
    ax = fig.subplots()
    nodes = {
        "r": (0.5, 0.8, "armor_None <= 0.5\ngini = 0.494\nsamples = 400\nvalue = [222, 178]\nclass = Died", "root"),
        "a": (0.2, 0.2, "gini = 0.443\nsamples = 139\nvalue = [46, 93]\nclass = Survived", "decision"),
        "b": (0.8, 0.2, "gini = 0.439\nsamples = 261\nvalue = [176, 85]\nclass = Died", "decision"),
    }
    draw_tree(ax, nodes, [("r", "a", "True (har rustning)"), ("r", "b", "False (ingen rustning)")])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.05)
    ax.set_title("Rotsplitten i prosjekt 2 (Viking-dataene), slik plot_tree tegner den")
    return fig


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 2. Gini-urenhet: hvor blandet er posen?

    ### 2.1 En pose med godteri

    Tenk deg en pose med seigmenn i to farger, røde og grønne. Du trekker én uten å se, og venninnen din skal gjette fargen. Hun vet bare **hvor mange av hver** det er i posen, og gjetter tilfeldig i samme forhold.

    - Er **alle** grønne, gjetter hun alltid grønn og tar aldri feil. Posen er **ren**.
    - Er det **halvparten** av hver, tar hun ofte feil. Posen er så **blandet** som den kan bli.

    **Gini-urenhet** (*Gini impurity*) er sannsynligheten for at hun gjetter feil. Notatene (s. 19) bruker samme bilde med kuler i ulike farger. For oss er fargen en **klasse**, og posen er en **node** i treet. Et godt spørsmål i treet lager noder som er så rene som mulig.

    ### 2.2 Formelen

    La $p_i$ være andelen av klasse $i$ i noden, og $k$ antall klasser. Da er (notatene likn. 44)

    $$
    \text{Gini}(D)=1-\sum_{i=1}^{k}p_i^{2}.
    $$

    - $D$ er dataene i noden.
    - $p_i^2$ er sannsynligheten for å trekke klasse $i$ **og** gjette klasse $i$. Summen $\sum p_i^2$ er altså sannsynligheten for å gjette **riktig**.
    - $1$ minus sannsynligheten for riktig er sannsynligheten for **feil**.

    For **to klasser** med andeler $p$ og $1-p$ blir det $\text{Gini}=1-p^2-(1-p)^2$.

    **Notatenes Tabell 6** (s. 19), regnet ut steg for steg. Hver node har $10$ datapunkter:

    | | Antall $n_1$, $n_2$ | Andeler $p_1$, $p_2$ | Gini $=1-p_1^2-p_2^2$ |
    |---|---|---|---|
    | Alt A | $0$, $10$ | $0$, $1$ | $1-0^2-1^2=0$ |
    | Alt B | $3$, $7$ | $0{,}3$, $0{,}7$ | $1-0{,}09-0{,}49=0{,}42$ |
    | Alt C | $5$, $5$ | $0{,}5$, $0{,}5$ | $1-0{,}25-0{,}25=0{,}5$ |

    Alt A er en helt ren pose, Alt C er så blandet som det går an.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack([
        impurity_figure(),
        mo.md(r"""
    *Figur 2.* Gini for to klasser, som funksjon av andelen $p$ av klasse 1. Kurven er $0$ i begge ender (ren node), og høyest, $0{,}5$, når klassene er like store. De tre punktene er radene i Tabell 6. Legg merke til at kurven er symmetrisk: $(3,7)$ og $(7,3)$ er like urene.
    """),
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 2.3 Største og minste verdi, og en presisering av notatene

    - **Minst:** $\text{Gini}=0$ når alle datapunktene i noden er av samme klasse.
    - **Størst med to klasser:** $0{,}5$, når det er like mange av hver.

    I notatene (s. 19) står det at Gini «er et tall i $[0;\,0{,}5]$». **Det stemmer bare når det er to klasser.** Med flere klasser kan posen bli enda mer blandet. Med $k$ klasser i like store andeler er hver $p_i=1/k$, og

    $$
    \text{Gini}_{\max}=1-k\cdot\left(\frac1k\right)^2=1-\frac1k .
    $$

    | Antall klasser $k$ | $2$ | $3$ | $4$ | $10$ |
    |---|---|---|---|---|
    | Største Gini $1-1/k$ | $0{,}5$ | $0{,}667$ | $0{,}75$ | $0{,}9$ |

    Med tre like store klasser (rød, grønn, gul) er Gini $1-3\cdot\tfrac19=\tfrac23\approx0{,}667$. Det er over $0{,}5$. Gini kommer aldri helt opp til $1$.

    ### 2.4 Etter en splitt: vektet Gini

    Ett spørsmål deler noden i to nye noder, $D_1$ og $D_2$, med $n_1$ og $n_2$ datapunkter ($n=n_1+n_2$). Hver av dem har sin egen Gini. For å få **ett** tall for hele splitten tar vi et **vektet gjennomsnitt** (notatene likn. 45):

    $$
    \text{Gini}_f(D)=\frac{n_1}{n}\,\text{Gini}(D_1)+\frac{n_2}{n}\,\text{Gini}(D_2).
    $$

    - $f$ er featuren (og terskelen) vi splitter på.
    - $\frac{n_1}{n}$ er andelen av dataene som havner i $D_1$. En stor node teller mer enn en liten.

    Hvorfor vekte? Tenk deg en splitt som lager én helt ren node med **ett** punkt, og én blandet node med alle de andre $99$. Uten vekting ville den rene minipåsen se like viktig ut som den store, og splitten ville sett bra ut, selv om nesten ingenting er blitt renere.

    **Treet velger splitten med lavest vektet Gini.** Da er usikkerheten redusert mest.
    """)
    return


@app.cell(hide_code=True)
def _():
    _names, _hours, _passed = students()
    _rows = "\n    ".join(
        f"| {n} | {str(h).replace('.', ',').removesuffix(',0')} | {'bestått' if y else 'stryk'} |"
        for n, h, y in zip(_names, _hours, _passed)
    )
    mo.md(rf"""
    ### 2.5 Regneeksempel: ti elever

    Ti elever har skrevet en prøve. Vi vet hvor mange timer de leste, og om de besto. Kan treet lære en regel?

    | Elev | Timer lest | Resultat |
    |---|---|---|
    {_rows}

    **Før splitten** (rotnoden): $3$ stryk og $7$ bestått, akkurat Alt B i Tabell 6. $\text{{Gini}}=1-0{{,}}3^2-0{{,}}7^2=0{{,}}42$.

    **Splitt på «timer $\le3{{,}}5$»** (figur 3):
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack([
        student_figure(3.5),
        mo.md(r"""
    *Figur 3.* De ti elevene langs en tidsakse, blå for stryk og oransje for bestått. Den stiplede linjen er spørsmålet «timer $\le3{,}5$?». Til venstre havner fire elever (tre stryk, én bestått), til høyre seks elever som alle besto.
    """),
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    **Steg 1, venstre node** ($n_1=4$: $3$ stryk, $1$ bestått):

    $$\text{Gini}(D_1)=1-\left(\tfrac34\right)^2-\left(\tfrac14\right)^2=1-0{,}5625-0{,}0625=0{,}375 .$$

    **Steg 2, høyre node** ($n_2=6$: $0$ stryk, $6$ bestått): helt ren, så $\text{Gini}(D_2)=1-0^2-1^2=0$.

    **Steg 3, vekt sammen:**

    $$\text{Gini}_f(D)=\frac{4}{10}\cdot0{,}375+\frac{6}{10}\cdot0=0{,}15 .$$

    Urenheten falt fra $0{,}42$ til $0{,}15$, en reduksjon på $0{,}27$.

    **Men er det den beste terskelen?** Treet prøver **alle** terskler midt mellom to naboverdier og regner ut vektet Gini for hver. Her er hele listen:
    """)
    return


@app.cell(hide_code=True)
def _():
    _rows = student_splits()
    _best = min(_rows, key=lambda r: r["gw"])
    _lines = []
    for _r in _rows:
        _t = f"{_r['t']:g}".replace(".", "{,}")
        _cell = f"${tex(_r['gw'], 3)}$"
        if _r is _best:
            _cell = f"**{_cell} ← lavest**"
        _lines.append(
            f"| $\\le{_t}$ | {_r['cl'][0]} / {_r['cl'][1]} | {_r['cr'][0]} / {_r['cr'][1]} "
            f"| ${tex(_r['g1'], 3)}$ | ${tex(_r['g2'], 3)}$ | {_cell} |"
        )
    assert abs(_best["t"] - 3.5) < 1e-9, "beste terskel er ikke lenger 3,5; oppdater teksten"
    mo.md(
        "| Terskel (timer) | Venstre: stryk / bestått | Høyre: stryk / bestått | Gini venstre | Gini høyre | Vektet Gini |\n"
        "|---|---|---|---|---|---|\n" + "\n".join(_lines) + "\n\n"
        r"Terskelen $3{,}5$ vinner. Legg merke til terskel $5{,}5$: den gir en helt ren høyre node, men venstre node blir en $50/50$-pose (Gini $0{,}5$) med seks elever, så det vektede tallet blir dobbelt så høyt. Det er derfor vi vekter."
    )
    return


@app.cell(hide_code=True)
def _():
    exam_trap(r"""
    Treet velger splitten med **lavest** vektet Gini etter splitten (eller, som er det samme, **størst reduksjon** fra noden før). I **eksamen 2025, oppgave 2.4** var Gini etter splitt $0{,}28$, $0{,}41$ og $0{,}07$ for features A, B og C. Riktig svar er **C** ($0{,}07$). Distraktoren «Alle features gir gyldige split, så valget påvirker ikke impuriteten» er feil: alle splitter er *gyldige*, men de gir svært ulik urenhet. Se opp for alternativer som velger den **høyeste** verdien.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 2.6 Fra prosjekt 2: rotnoden i Viking-treet

    Du gjorde dette selv i **prosjekt 2**. Rotnoden hadde $400$ vikinger: $222$ døde og $178$ overlevde. `plot_tree` skriver `value = [222, 178]`: antallet i hver klasse, i rekkefølgen klasse 0 (Died), klasse 1 (Survived).
    """)
    return


@app.cell(hide_code=True)
def _():
    _g_root = gini_counts(222, 178)
    _g_a, _g_b = gini_counts(46, 93), gini_counts(176, 85)
    _gw = (139 * _g_a + 261 * _g_b) / 400
    mo.vstack([
        p2_root_figure(),
        mo.md(rf"""
    *Figur 4.* Toppen av treet fra prosjekt 2. Hver boks viser splittkriteriet (bare i noder som splitter videre), Gini, antall vikinger (`samples`), antall i hver klasse (`value`) og klassen noden ville predikert (`class`, den største). `True` betyr at svaret på spørsmålet er ja: `armor_None <= 0.5` er sant når `armor_None` er $0$, altså når vikingen **har** rustning.

    **Rotnoden:** $\text{{Gini}}=1-\left(\tfrac{{222}}{{400}}\right)^2-\left(\tfrac{{178}}{{400}}\right)^2=1-0{{,}}555^2-0{{,}}445^2\approx{tex(_g_root, 3)}$. Nesten en $50/50$-pose.

    **Etter splitten på `armor_None`:**

    $$\text{{Gini}}_f=\frac{{139}}{{400}}\cdot{tex(_g_a, 3)}+\frac{{261}}{{400}}\cdot{tex(_g_b, 3)}\approx{tex(_gw, 3)} .$$

    Urenheten falt med omtrent ${tex(_g_root - _gw, 3)}$. Det er ikke mye, men det var **den største** reduksjonen noen feature ga i rotnoden. Derfor ble rustning det første spørsmålet. (Begge barna er fortsatt ganske blandede, og treet fortsetter å splitte under dem.)
    """),
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### Test deg selv (del 2)
    """)
    return


@app.cell(hide_code=True)
def _():
    calc_2_1 = mo.ui.number(label="Gini =")
    calc_2_2 = mo.ui.number(label="Vektet Gini =")
    quiz_2_3 = mc_quiz(
        {
            "0,75": r"Riktig. Fire like store klasser gir $p_i=\tfrac14$, og $1-4\cdot\tfrac1{16}=1-\tfrac14=0{,}75$. Generelt $1-1/k$.",
            "0,5": r"$0{,}5$ er maksimum bare for **to** klasser. Notatene skriver $[0;\,0{,}5]$, men det gjelder bare det binære tilfellet.",
            "1": r"Gini når aldri $1$. Med $k$ klasser er maksimum $1-1/k$, som nærmer seg $1$ først når $k$ blir veldig stor.",
            "0,25": r"$0{,}25$ er $\sum p_i^2$, sannsynligheten for å gjette **riktig**. Gini er $1$ minus dette.",
        },
        correct="0,75",
    )
    return calc_2_1, calc_2_2, quiz_2_3


@app.cell(hide_code=True)
def _(calc_2_1):
    calc_block(
        r"**Spørsmål 2.1.** En node har $1$ datapunkt av klasse 0 og $4$ av klasse 1. Hva er Gini-urenheten? Svar med to desimaler.",
        calc_2_1, 0.32, 0.005,
        r"""
    Andelene er $p_0=\tfrac15=0{,}2$ og $p_1=\tfrac45=0{,}8$.

    $$\text{Gini}=1-0{,}2^2-0{,}8^2=1-0{,}04-0{,}64=0{,}32 .$$
    """,
        hint="Gjør antallene om til andeler først (del på 5).",
    )
    return


@app.cell(hide_code=True)
def _(calc_2_2):
    calc_block(
        r"""**Spørsmål 2.2.** En node med $10$ punkter splittes i to. Venstre node får $6$ punkter ($5$ av klasse 0, $1$ av klasse 1). Høyre node får $4$ punkter ($1$ av klasse 0, $3$ av klasse 1). Hva er den **vektede** Gini-urenheten etter splitten? Svar med tre desimaler.""",
        calc_2_2, 0.3167, 0.002,
        r"""
    **Venstre:** $1-\left(\tfrac56\right)^2-\left(\tfrac16\right)^2=1-\tfrac{25}{36}-\tfrac{1}{36}=\tfrac{10}{36}\approx0{,}278$.

    **Høyre:** $1-\left(\tfrac14\right)^2-\left(\tfrac34\right)^2=1-\tfrac{1}{16}-\tfrac{9}{16}=\tfrac{6}{16}=0{,}375$.

    **Vektet:** $\tfrac{6}{10}\cdot0{,}278+\tfrac{4}{10}\cdot0{,}375=0{,}167+0{,}150=0{,}317$.

    Vanlig feil: å ta det vanlige gjennomsnittet $\tfrac12(0{,}278+0{,}375)\approx0{,}326$. Den store noden skal telle mer.
    """,
        hint="Regn Gini for hver node, og vekt med andelen punkter: 6/10 og 4/10.",
    )
    return


@app.cell(hide_code=True)
def _(quiz_2_3):
    quiz_block(r"**Spørsmål 2.3.** En node har **fire** klasser, like mange av hver. Hva er Gini-urenheten?", quiz_2_3)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 3. Entropi og informasjonsgevinst

    Gini er ett mål på hvor blandet en node er. **Entropi** er et annet. Du møtte entropi i 02 (del 9.1) som «gjennomsnittlig overraskelse». Trær bruker nøyaktig samme størrelse.

    ### 3.1 Entropi med $\log_2$

    En mynt som alltid gir krone, overrasker aldri. En rettferdig mynt overrasker mest. For en node der klasse $i$ har andel $p_i$, er entropien (notatene likn. 46)

    $$
    I(p_1,\dots,p_k)=-\sum_{i=1}^{k}p_i\log_2 p_i .
    $$

    - $\log_2$ er logaritmen med grunntall $2$ (00, del 2). Svaret måles da i **bit**: hvor mange ja/nei-spørsmål du i snitt trenger for å finne klassen.
    - Minustegnet er der fordi $\log_2 p_i$ er negativ når $p_i<1$. Entropien blir da positiv.
    - Er $p_i=0$, regner vi leddet $0\cdot\log_20$ som $0$. En klasse som ikke finnes, bidrar ikke.

    **Største og minste verdi** (notatene s. 19): med to klasser er entropien $0$ for en ren node og høyest, $1$ bit, når klassene er like store. ($-0{,}5\log_20{,}5-0{,}5\log_20{,}5=0{,}5+0{,}5=1$.)

    **Regneeksempel: entropien til $(3,7)$.** Andelene er $0{,}3$ og $0{,}7$. På en enkel kalkulator regner du $\log_2x=\dfrac{\ln x}{\ln 2}$:

    $$\log_2 0{,}3=\frac{\ln0{,}3}{\ln2}=\frac{-1{,}204}{0{,}693}\approx-1{,}737,\qquad \log_20{,}7=\frac{-0{,}357}{0{,}693}\approx-0{,}515 .$$

    $$I(0{,}3;\,0{,}7)=-0{,}3\cdot(-1{,}737)-0{,}7\cdot(-0{,}515)=0{,}521+0{,}360\approx0{,}881\text{ bit}.$$

    Det er en ganske blandet node: nær maksimum $1$. Sammenlign med Gini for den samme noden: $0{,}42$, nær maksimum $0{,}5$.

    ### 3.2 Informasjonsgevinst: hvor mye lærte vi av spørsmålet?

    Notatene (likn. 47–49) skriver det med $p$ positive og $n$ negative datapunkter i noden.

    **Før splitten:** $I_{\text{før}}=I\!\left(\dfrac{p}{p+n},\dfrac{n}{p+n}\right)$, entropien til hele noden.

    **Etter splitten:** hver av de $s=2$ nye nodene har $p_i$ positive og $n_i$ negative. Den **forventede entropien** er det vektede gjennomsnittet, akkurat som for Gini:

    $$
    \mathbb E[I_{\text{etter}}]=\sum_{i=1}^{s}\frac{p_i+n_i}{p+n}\,I\!\left(\frac{p_i}{p_i+n_i},\frac{n_i}{p_i+n_i}\right).
    $$

    **Informasjonsgevinsten** (*information gain*) er hvor mye entropien falt:

    $$
    \Delta I=I_{\text{før}}-\mathbb E[I_{\text{etter}}].
    $$

    Treet velger splitten med **størst** $\Delta I$ (notatene s. 20). Det er samme regel som «lavest vektet Gini», bare uttrykt som en reduksjon.

    **Regneeksempel: de ti elevene, splitt på timer $\le3{,}5$.** (Notatene har ikke noe tallregnet eksempel på dette, så her er ett.)

    1. **Før:** $3$ stryk og $7$ bestått, $I_{\text{før}}=0{,}881$ (over).
    2. **Venstre node** ($4$ elever: $3$ stryk, $1$ bestått): $I=-\tfrac34\log_2\tfrac34-\tfrac14\log_2\tfrac14=0{,}75\cdot0{,}415+0{,}25\cdot2=0{,}311+0{,}500=0{,}811$.
    3. **Høyre node** ($6$ elever, alle bestått): ren, $I=0$.
    4. **Forventet etter:** $\mathbb E[I_{\text{etter}}]=\tfrac{4}{10}\cdot0{,}811+\tfrac{6}{10}\cdot0=0{,}325$.
    5. **Gevinst:** $\Delta I=0{,}881-0{,}325=0{,}557$ bit.
    """)
    return


@app.cell(hide_code=True)
def _():
    _rows = student_splits()
    _e0 = entropy_counts(3, 7)
    _best_e = max(_rows, key=lambda r: _e0 - r["ew"])
    _best_g = min(_rows, key=lambda r: r["gw"])
    assert _best_e is _best_g and abs(_best_e["t"] - 3.5) < 1e-9
    _lines = [
        "| $\\le" + f"{_r['t']:g}".replace(".", "{,}") + f"$ | ${tex(0.42 - _r['gw'], 3)}$ | ${tex(_e0 - _r['ew'], 3)}$ |"
        for _r in _rows
    ]
    mo.md(
        r"**Gini og entropi er enige.** Her er reduksjonen i Gini og informasjonsgevinsten $\Delta I$ for alle terskler på elevdataene. Begge er størst for den samme terskelen, $3{,}5$:"
        "\n\n| Terskel | Reduksjon i Gini ($0{,}42-\\text{Gini}_f$) | Informasjonsgevinst $\\Delta I$ |\n|---|---|---|\n"
        + "\n".join(_lines)
    )
    return


@app.cell(hide_code=True)
def _():
    mo.vstack([
        impurity_figure(show_entropy=True),
        mo.md(r"""
    *Figur 5.* Gini (blå) og entropi (oransje) for to klasser. Entropien går fra $0$ til $1$, Gini fra $0$ til $0{,}5$. Deler vi entropien på $2$ (oransje stiplet), ligger den nesten oppå Gini. Begge måler «hvor blandet», og de rangerer splitter nesten alltid likt.
    """),
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 3.3 Gini eller entropi?

    Notatene (s. 20) sier det rett ut: Gini og entropi **oppfører seg likt** og gir i hovedsak de **samme splittene**. Forskjellen er at entropi krever en ekstra **logaritme**, som tar lengre tid å regne ut. Gini er derfor litt raskere, og det er standardvalget (`criterion="gini"`) i `sklearn.tree.DecisionTreeClassifier`. Du kan også velge `"entropy"` eller `"log_loss"`.

    **Fra prosjekt 2.** Du prøvde alle tre med 5-fold kryssvalidering:

    | Kriterium | CV-accuracy | Test-accuracy |
    |---|---|---|
    | `gini` | $0{,}775\pm0{,}038$ | $0{,}81$ |
    | `entropy` | $0{,}780\pm0{,}045$ | $0{,}82$ |
    | `log_loss` | $0{,}780\pm0{,}045$ | $0{,}82$ |

    Forskjellen ($0{,}005$) er mye mindre enn standardavviket ($\approx0{,}04$), så den er bare støy. Du valgte Gini, standardvalget. Det er akkurat det notatene sier.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### Test deg selv (del 3)
    """)
    return


@app.cell(hide_code=True)
def _():
    calc_3_1 = mo.ui.number(label="Entropi (bit) =")
    calc_3_2 = mo.ui.number(label="ΔI (bit) =")
    quiz_3_3 = mc_quiz(
        {
            "Gini gir nesten alltid de samme splittene, og er raskere fordi den ikke trenger en logaritme": r"Riktig, rett fra notatene s. 20. Derfor er Gini standardvalget i sklearn.",
            "Gini gir mye mer nøyaktige trær enn entropi": r"De gir nesten de samme trærne. I prosjekt 2 var forskjellen mindre enn standardavviket i kryssvalideringen.",
            "Entropi kan bare brukes når det er to klasser": r"Entropi $-\sum_i p_i\log_2p_i$ virker for et hvilket som helst antall klasser, akkurat som Gini.",
            "Gini måler hvor mange datapunkter som er i noden": r"Gini måler hvor **blandet** noden er, ikke hvor stor den er. Størrelsen brukes bare til vekting etter en splitt.",
        },
        correct="Gini gir nesten alltid de samme splittene, og er raskere fordi den ikke trenger en logaritme",
    )
    return calc_3_1, calc_3_2, quiz_3_3


@app.cell(hide_code=True)
def _(calc_3_1):
    calc_block(
        r"**Spørsmål 3.1.** En node har $1$ datapunkt av klasse 0 og $3$ av klasse 1. Hva er entropien $I$ i bit? Svar med tre desimaler.",
        calc_3_1, entropy_counts(1, 3), 0.002,
        r"""
    Andelene er $\tfrac14$ og $\tfrac34$. Med $\log_2\tfrac14=-2$ og $\log_2\tfrac34=\tfrac{\ln0{,}75}{\ln2}\approx-0{,}415$:

    $$I=-\tfrac14\cdot(-2)-\tfrac34\cdot(-0{,}415)=0{,}500+0{,}311=0{,}811 .$$

    Samme tall som venstre node i elev-eksemplet, bare med klassene byttet om. Entropi, som Gini, er symmetrisk.
    """,
        hint="Bruk log₂ x = ln x / ln 2, og husk minustegnet foran summen.",
    )
    return


@app.cell(hide_code=True)
def _(calc_3_2):
    calc_block(
        r"""**Spørsmål 3.2.** En node har $5$ positive og $5$ negative datapunkter. En splitt gir venstre node $(4$ positive, $1$ negativ$)$ og høyre node $(1$ positiv, $4$ negative$)$. Hva er informasjonsgevinsten $\Delta I$? Svar med tre desimaler.""",
        calc_3_2, 1 - entropy_counts(4, 1), 0.002,
        r"""
    **Før:** $(5,5)$ er en $50/50$-node, så $I_{\text{før}}=1$.

    **Hver barnenode:** $I(0{,}8;\,0{,}2)=-0{,}8\log_20{,}8-0{,}2\log_20{,}2=0{,}8\cdot0{,}322+0{,}2\cdot2{,}322=0{,}258+0{,}464=0{,}722$.

    **Forventet etter:** $\tfrac{5}{10}\cdot0{,}722+\tfrac{5}{10}\cdot0{,}722=0{,}722$.

    **Gevinst:** $\Delta I=1-0{,}722=0{,}278$ bit.
    """,
        hint="Begge barna har samme blanding (80/20), så den vektede entropien er bare entropien til én av dem.",
    )
    return


@app.cell(hide_code=True)
def _(quiz_3_3):
    quiz_block(r"**Spørsmål 3.3.** Hvorfor er Gini standardvalget i `DecisionTreeClassifier`, og ikke entropi?", quiz_3_3)
    return


@app.function(hide_code=True)
def split_data():
    """24 points in 2D (features x₀, x₁) with classes 0 and 1, for «bygg treet selv». Fixed values."""
    X = np.array([
        [0.8, 1.6], [4.6, 3.4], [0.8, 2.6], [2.9, 1.2], [4.3, 0.9], [2.4, 3.1], [2.6, 3.5], [4.3, 5.5],
        [1.8, 3.8], [4.1, 1.9], [0.3, 5.6], [1.9, 2.0], [5.1, 3.5], [2.8, 4.5], [0.5, 4.1], [2.3, 0.8],
        [3.9, 5.3], [1.4, 3.7], [1.9, 4.3], [4.2, 1.5], [4.8, 3.9], [4.0, 4.7], [2.6, 4.4], [5.0, 0.9],
    ])
    y = np.array([0, 1, 0, 0, 0, 0, 1, 1, 0, 1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 1, 0, 1])
    return X, y


@app.function(hide_code=True)
def split_stats(X, y, feature, t):
    """Counts, Gini and entropy on each side of «x_feature ≤ t», plus weighted values and reductions."""
    left = X[:, feature] <= t
    cl = (int(np.sum(y[left] == 0)), int(np.sum(y[left] == 1)))
    cr = (int(np.sum(y[~left] == 0)), int(np.sum(y[~left] == 1)))
    n, n1 = len(y), int(left.sum())
    n2 = n - n1
    g0 = gini_counts(int(np.sum(y == 0)), int(np.sum(y == 1)))
    e0 = entropy_counts(int(np.sum(y == 0)), int(np.sum(y == 1)))
    g1, g2 = gini_counts(*cl), gini_counts(*cr)
    e1, e2 = entropy_counts(*cl), entropy_counts(*cr)
    gw = (n1 * g1 + n2 * g2) / n
    ew = (n1 * e1 + n2 * e2) / n
    return dict(cl=cl, cr=cr, n=n, n1=n1, n2=n2, g0=g0, g1=g1, g2=g2, gw=gw, dg=g0 - gw,
                e0=e0, e1=e1, e2=e2, ew=ew, di=e0 - ew)


@app.function(hide_code=True)
def split_thresholds():
    """The thresholds the slider offers: 0,25; 0,35; …; 5,75 (never equal to a data value)."""
    return [round(0.25 + 0.1 * i, 2) for i in range(56)]


@app.function(hide_code=True)
def split_best():
    """Best (largest Gini reduction) threshold per feature over the slider grid, as (t_low, t_high, stats)."""
    X, y = split_data()
    out = {}
    for f in (0, 1):
        ts = split_thresholds()
        dgs = [split_stats(X, y, f, t)["dg"] for t in ts]
        best = max(dgs)
        good = [t for t, d in zip(ts, dgs) if abs(d - best) < 1e-12]
        out[f] = (min(good), max(good), split_stats(X, y, f, good[0]))
    return out


@app.function(hide_code=True)
def split_widget_figure(feature, t):
    """Left: the data with the split line and each side shaded by its majority class.
    Right: Gini reduction and information gain for every threshold on this feature."""
    X, y = split_data()
    s = split_stats(X, y, feature, t)
    fig = Figure(figsize=(11.0, 4.6), layout="constrained")
    ax, ax2 = fig.subplots(1, 2, width_ratios=[1, 1.15])
    lo, hi = 0.0, 6.0
    sides = [((lo, t), s["cl"], s["g1"]), ((t, hi), s["cr"], s["g2"])]
    for (a, b), counts, g in sides:
        if counts[0] + counts[1] == 0:
            continue
        major = 1 if counts[1] > counts[0] else 0
        col = COLORS[major]
        if feature == 0:
            ax.axvspan(a, b, color=col, alpha=0.10, lw=0)
            xt, yt = (a + b) / 2, 6.35
        else:
            ax.axhspan(a, b, color=col, alpha=0.10, lw=0)
            xt, yt = 3.0, (a + b) / 2
        ax.text(xt, yt, f"{counts[0]} blå / {counts[1]} oransje\nGini = {g:.3f}".replace(".", ","), ha="center",
                va="center", fontsize=9, color="#52514e", zorder=6,
                bbox=dict(boxstyle="round,pad=0.25", fc="#fcfcfb", ec="#e1e0d9", alpha=0.9))
    for cls in (0, 1):
        m = y == cls
        ax.scatter(X[m, 0], X[m, 1], s=60, color=COLORS[cls], edgecolor="#fcfcfb", linewidth=0.8, zorder=4)
    if feature == 0:
        ax.axvline(t, color="#0b0b0b", linestyle="--", linewidth=1.5)
    else:
        ax.axhline(t, color="#0b0b0b", linestyle="--", linewidth=1.5)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, 6.8 if feature == 0 else hi)
    ax.set_xlabel("x₀  (x[0])")
    ax.set_ylabel("x₁  (x[1])")
    ax.set_title(f"Splitt: x[{feature}] <= {t:.2f}".replace(".", ","))

    ts = split_thresholds()
    stats = [split_stats(X, y, feature, tt) for tt in ts]
    dg = np.array([st["dg"] for st in stats])
    di = np.array([st["di"] for st in stats])
    ax2.step(ts, dg, where="mid", color=COLORS[0], label="reduksjon i Gini (Gini før − vektet Gini)")
    ax2.step(ts, di, where="mid", color=COLORS[1], label="informasjonsgevinst ΔI (bit)")
    ax2.axvline(t, color="#0b0b0b", linestyle="--", linewidth=1.2)
    ax2.plot([t], [s["dg"]], "o", color=COLORS[0], zorder=5)
    ax2.plot([t], [s["di"]], "o", color=COLORS[1], zorder=5)
    ax2.set_xlim(0, 6)
    ax2.set_ylim(0, 0.7)
    ax2.set_xlabel(f"terskel for x[{feature}]")
    ax2.set_ylabel("hvor mye renere (høyere er bedre)")
    ax2.set_title(f"Alle terskler for x[{feature}]: hvor mye hjelper splitten?")
    ax2.legend(loc="upper left", fontsize=8.5)
    return fig


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 4. Bygg treet selv

    Nå er det din tur til å være treet. Under er $24$ datapunkter med to features, $x_0$ og $x_1$ (sklearn kaller dem `x[0]` og `x[1]`), og to klasser. Rotnoden har $14$ blå og $10$ oransje punkter, så $\text{Gini}_{\text{før}}=1-\left(\tfrac{14}{24}\right)^2-\left(\tfrac{10}{24}\right)^2\approx0{,}486$.

    Velg en **feature** og dra **terskelen**. Til venstre ser du de to nye nodene, fargelagt etter klassen som er i flertall (det er den løvet ville predikert). Til høyre ser du hvor mye **renere** dataene blir for hver mulig terskel på denne featuren: reduksjonen i Gini (blå) og informasjonsgevinsten $\Delta I$ (oransje). Treet velger den feature og terskelen som gir den **høyeste** toppen.
    """)
    return


@app.cell(hide_code=True)
def _():
    split_feature = mo.ui.radio(options={"x[0]  (vannrett akse)": 0, "x[1]  (loddrett akse)": 1},
                                value="x[0]  (vannrett akse)", label="**Feature å splitte på**")
    split_t = mo.ui.slider(steps=split_thresholds(), value=1.95, label="**Terskel**", show_value=True)
    return split_feature, split_t


@app.cell(hide_code=True)
def _(split_feature, split_t):
    _f, _t = split_feature.value, split_t.value
    _X, _y = split_data()
    _s = split_stats(_X, _y, _f, _t)
    _calc = mo.md(rf"""
    | Node | Punkter | blå / oransje | Gini | Entropi |
    |---|---|---|---|---|
    | Før (rot) | $24$ | $14$ / $10$ | ${tex(_s['g0'], 3)}$ | ${tex(_s['e0'], 3)}$ |
    | Venstre ($\le$) | ${_s['n1']}$ | ${_s['cl'][0]}$ / ${_s['cl'][1]}$ | ${tex(_s['g1'], 3)}$ | ${tex(_s['e1'], 3)}$ |
    | Høyre ($>$) | ${_s['n2']}$ | ${_s['cr'][0]}$ / ${_s['cr'][1]}$ | ${tex(_s['g2'], 3)}$ | ${tex(_s['e2'], 3)}$ |

    **Vektet Gini:** $\tfrac{{{_s['n1']}}}{{24}}\cdot{tex(_s['g1'], 3)}+\tfrac{{{_s['n2']}}}{{24}}\cdot{tex(_s['g2'], 3)}={tex(_s['gw'], 3)}$, en reduksjon på **${tex(_s['dg'], 3)}$**.

    **Informasjonsgevinst:** $\Delta I={tex(_s['e0'], 3)}-{tex(_s['ew'], 3)}=$ **${tex(_s['di'], 3)}$** bit.
    """)
    mo.vstack([
        mo.hstack([mo.vstack([split_feature, split_t], gap=1), _calc], justify="start", gap=2, widths=[1, 1.6]),
        split_widget_figure(_f, _t),
        mo.md(r"""
    *Figur 6.* Venstre: dataene (blå = klasse 0, oransje = klasse 1) og splitten (stiplet). Hver side er farget etter flertallsklassen, og boksene viser antall og Gini. Høyre: hvor mye renere splitten gjør dataene, for alle terskler på den valgte featuren. Prikkene viser terskelen du har valgt. Kurvene er trappeformede fordi Gini bare endrer seg når linjen passerer et datapunkt.
    """),
    ])
    return


@app.cell(hide_code=True)
def _():
    _b = split_best()
    _f0lo, _f0hi, _s0 = _b[0]
    _f1lo, _f1hi, _s1 = _b[1]
    mo.vstack([
        mo.md(r"""
    **Prøv dette:**

    1. Start med `x[0]` og dra terskelen fra venstre til høyre. Hvor er reduksjonen størst? Hvor mange punkter havner feil på hver side der?
    2. Dra terskelen helt ut til en av kantene. Hva skjer med reduksjonen, og hvorfor?
    3. Bytt til `x[1]` og finn den beste terskelen der. Er den bedre eller dårligere enn den beste på `x[0]`?
    4. Sammenlign den blå og den oransje kurven. Har de toppen på samme sted?
    5. Flytt terskelen litt fram og tilbake **mellom** to punkter som ligger ved siden av hverandre. Endrer tallene seg?
    """),
        mo.accordion({"Hva du bør se": mo.md(rf"""
    1. På `x[0]` er reduksjonen størst for terskler mellom ${tex(_f0lo, 2)}$ og ${tex(_f0hi, 2)}$: vektet Gini ${tex(_s0['gw'], 3)}$, en reduksjon på ${tex(_s0['dg'], 3)}$. Venstre side har da {_s0['cl'][0]} blå og {_s0['cl'][1]} oransje, høyre side {_s0['cr'][0]} blå og {_s0['cr'][1]} oransje. Bare to punkter er på «feil» side.
    2. Helt ute ved kanten havner alle punktene på samme side. Den ene noden er tom, den andre er lik rotnoden, og reduksjonen er $0$. Et spørsmål som alle svarer likt på, lærer oss ingenting.
    3. Den beste terskelen på `x[1]` (mellom ${tex(_f1lo, 2)}$ og ${tex(_f1hi, 2)}$) gir bare en reduksjon på ${tex(_s1['dg'], 3)}$. Treet velger derfor `x[0]` i rotnoden. Det er dette eksamen 2024, oppgave 15 spør om: treet velger den featuren som **reduserer usikkerheten mest**.
    4. Ja. Kurvene har ulik høyde (entropi har maks $1$, Gini $0{{,}}5$), men toppen er på samme sted. Det er grunnen til at Gini og entropi gir nesten de samme trærne.
    5. Nei. Så lenge de samme punktene er på hver side, er tallene like. Derfor trenger treet bare å prøve én terskel mellom hvert par av naboverdier. sklearn bruker midtpunktet.
    """)}),
    ])
    return


@app.cell(hide_code=True)
def _():
    _b = split_best()
    _t0 = (_b[0][0] + _b[0][1]) / 2
    _t1 = (_b[1][0] + _b[1][1]) / 2
    assert _b[0][2]["dg"] > _b[1][2]["dg"], "x[1] er blitt den beste featuren; oppdater quiz 4.1"
    _right = f"x[0] ≤ {_t0:.1f}".replace(".", ",")
    quiz_4_1 = mc_quiz(
        {
            _right: r"Riktig. Den gir den største reduksjonen i Gini (og størst $\Delta I$) av alle feature–terskel-par. Bare to punkter havner på feil side.",
            f"x[1] ≤ {_t1:.1f}".replace(".", ","): r"Det er den beste terskelen på `x[1]`, men reduksjonen er mye mindre enn den beste på `x[0]`. Treet sammenligner **alle** features og velger den beste totalt.",
            "x[0] ≤ 0,2": r"Her havner alle punktene på samme side. Reduksjonen er $0$, så spørsmålet lærer oss ingenting.",
            "Det spiller ingen rolle, alle splitter er like gode": r"Splittene gir svært ulik urenhet, se den høyre figuren. Dette er nøyaktig distraktoren fra eksamen 2025, oppgave 2.4.",
        },
        correct=_right,
    )
    quiz_4_2 = mc_quiz(
        {
            "De samme punktene havner på hver side, så Gini blir den samme": r"Riktig. Gini avhenger bare av **hvilke** punkter som havner hvor. Treet trenger derfor bare å prøve én terskel mellom hvert par naboverdier.",
            "Gini endrer seg, men så lite at figuren ikke viser det": r"Den endrer seg ikke i det hele tatt. Ingen punkter har byttet side, så antallene i nodene er nøyaktig de samme.",
            "Fordi treet runder terskelen av til nærmeste heltall": r"Treet runder ikke av. sklearn bruker midtpunktet mellom to naboverdier, for eksempel $3{,}4$.",
            "Fordi Gini bare avhenger av den andre featuren": r"Gini for en splitt på `x[0]` avhenger av hvor punktene ligger langs `x[0]`. Men så lenge ingen punkter krysser linjen, er tallene like.",
        },
        correct="De samme punktene havner på hver side, så Gini blir den samme",
    )
    return quiz_4_1, quiz_4_2


@app.cell(hide_code=True)
def _(quiz_4_1):
    quiz_block(r"**Spørsmål 4.1.** Bruk figur 6. Hvilken splitt vil treet velge i **rotnoden**?", quiz_4_1)
    return


@app.cell(hide_code=True)
def _(quiz_4_2):
    quiz_block(r"**Spørsmål 4.2.** Når du flytter terskelen litt **mellom** to naboverdier, endrer ikke tallene seg. Hvorfor?", quiz_4_2)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 5. Fra én splitt til et helt tre

    ### 5.1 Samme triks, om igjen

    Etter den første splitten har vi to nye noder. Hver av dem er et nytt, mindre datasett. Og hva gjør vi med et datasett? **Det samme som i rotnoden**: finner den beste splitten og deler i to. Så gjør vi det samme med barnebarna, og så videre.

    Det kalles **rekursjon** (*recursion*): en oppskrift som bruker seg selv på en mindre del av problemet. Tenk på russiske dukker: du åpner en dukke og finner en mindre dukke inni, som du åpner på samme måte, helt til du kommer til den minste som ikke kan åpnes. Den minste dukken er løvnoden.

    ### 5.2 Når skal vi slutte å splitte?

    Hvis treet bare splitter og splitter, ender det med ett punkt i hvert løv. Det er perfekt på treningsdataene og ubrukelig på nye data (overtilpasning, 04 del 9). Notatene (s. 20) gir **tre stoppkriterier**. Vi slutter å splitte når

    1. **det ikke finnes flere features å splitte på.** Vi har brukt alle spørsmålene vi har. Da må noden bli et løv, selv om den fortsatt er blandet.
    2. **det ikke finnes flere datapunkter.** En gren kan bli tom. Eksempel: ingen vikinger i dataene er både *thrall* og har ringbrynje. Da har vi ingen data å lære av i den grenen.
    3. **treet har nådd en maksimal dybde** (`max_depth`). Dette er en **hyperparameter** (02, del 5.6): vi velger den **før** treningen, for eksempel med kryssvalidering (04, del 8).

    I tillegg slutter vi selvsagt når noden er **ren** (alle punktene har samme klasse). Da er det ingenting mer å lære.

    ### 5.3 Hva skal et blandet løv svare?

    Når vi stopper, kan løvet inneholde begge klasser. Notatene (s. 20) gir to vanlige regler. Løvet returnerer

    1. **den dominerende klassen** i løvet: klassen flest treningspunkter i løvet har. Dette er vanligst. I prosjekt 2 skriver `plot_tree` den som `class = …` i hver boks (figur 4).
    2. **et tilfeldig trukket label** fra treningsdataene i løvet, altså etter a priori-sannsynligheten.

    Er grenen **tom** (stoppkriterium 2), finnes det ingen klasse i løvet. Da bruker vi den dominerende klassen i **foreldrenoden**.

    ### 5.4 Pseudokoden fra notatene

    Notatene sier: «I dette kurset trenger dere ikke bygge beslutningstrær selv, men dere bør kunne angi pseudokode for å bygge et beslutningstre» (s. 20). Her er den, slik den står i notatene, med forklaring på norsk til høyre:

    ```python
    def build_decision_tree(data, features, depth):
        if (all data in same class):                       # ren node
            return class label                             #   → løv med den klassen
        elif (no features left to test) or (depth >= max_depth):   # stopp 1 og 3
            return 1 if p/(p+n) > n/(p+n) else 0          #   → løv: dominerende klasse
        elif (no data left to test):                       # stopp 2: tom gren
            return (dominant class in parent node)         #   → løv: foreldrenodens klasse
        else:
            choose best_feature f for split                # lavest vektet Gini / størst ΔI
            partition data based on f                      # del dataene i to
            for each data partition:                       # for hver del:
                build_decision_tree(data partition,        #   samme funksjon igjen (rekursjon)
                                    features - best_feature,
                                    depth+1)               #   ett nivå dypere
    ```

    - $p$ og $n$ er antall positive og negative punkter i noden. `p/(p+n) > n/(p+n)` betyr bare «flere positive enn negative».
    - `features - best_feature` fjerner featuren vi nettopp brukte. Det passer for ja/nei-features som «har rustning», der det ikke er noe mer å spørre om. Med **tall**-features kan treet godt spørre om den samme featuren igjen med en ny terskel. Figur 16 i notatene bruker `x[0]` i alle tre splittene, og sklearn gjør det også.
    - `depth+1`: hver gang vi går ett nivå ned, øker dybden med én. Slik vet treet når det har nådd `max_depth`.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 5.5 Pseudokoden som ekte Python

    Her er den samme oppskriften som kjørbar numpy-kode, for tall-features og to klasser. Koden er **synlig** fordi den er selve lærestoffet. Sammenlign den linje for linje med pseudokoden.
    """)
    return


@app.function
def gini(y):
    """Gini-urenhet for en node med labels y (0 og 1)."""
    if len(y) == 0:
        return 0.0
    p1 = np.mean(y)  # andel klasse 1
    return 1 - p1**2 - (1 - p1) ** 2


@app.function
def best_split(X, y):
    """Prøv alle features og alle terskler. Returner (vektet Gini, feature, terskel) for den beste."""
    best = None
    for f in range(X.shape[1]):  # hver feature
        values = np.unique(X[:, f])  # sorterte, unike verdier
        for t in (values[:-1] + values[1:]) / 2:  # midtpunkt mellom naboverdier
            left = X[:, f] <= t
            g = left.mean() * gini(y[left]) + (~left).mean() * gini(y[~left])  # likn. 45
            if best is None or g < best[0]:
                best = (g, f, t)
    return best


@app.function
def build_tree(X, y, depth=0, max_depth=2):
    """Bygg et beslutningstre rekursivt, med samme struktur som pseudokoden (notatene s. 20)."""
    dominant = int(np.mean(y) > 0.5)  # løvregelen: dominerende klasse
    if len(np.unique(y)) == 1:  # alle data i samme klasse
        return int(y[0])
    if depth >= max_depth:  # maks dybde nådd
        return dominant
    split = best_split(X, y)
    if split is None:  # ingen splitt mulig (ingen features igjen)
        return dominant
    g, f, t = split
    left = X[:, f] <= t  # del dataene i to
    return {
        "feature": f,
        "threshold": t,
        "ja": build_tree(X[left], y[left], depth + 1, max_depth),  # x[f] <= t
        "nei": build_tree(X[~left], y[~left], depth + 1, max_depth),  # x[f] >  t
    }


@app.function
def predict_one(tree, x):
    """Følg spørsmålene fra roten ned til et løv, og returner klassen der."""
    while isinstance(tree, dict):
        tree = tree["ja"] if x[tree["feature"]] <= tree["threshold"] else tree["nei"]
    return tree


@app.function
def print_tree(tree, indent=""):
    """Skriv treet ut med innrykk: ett nivå per dybde."""
    if not isinstance(tree, dict):
        print(indent + f"→ klasse {tree}")
        return
    print(indent + f"x[{tree['feature']}] <= {tree['threshold']:.2f} ?")
    print(indent + "  ja:")
    print_tree(tree["ja"], indent + "    ")
    print(indent + "  nei:")
    print_tree(tree["nei"], indent + "    ")


@app.cell
def _():
    X_demo, y_demo = split_data()  # de 24 punktene fra del 4
    tree_demo = build_tree(X_demo, y_demo, max_depth=2)
    print_tree(tree_demo)
    acc_demo = np.mean([predict_one(tree_demo, x) == label for x, label in zip(X_demo, y_demo)])
    print(f"\nTreffsikkerhet (accuracy) på treningsdataene: {acc_demo:.3f}")
    return X_demo, tree_demo, y_demo


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Rotsplitten er den samme som du fant i del 4. Under den har treet gjort det samme på hver side. Legg merke til at venstre side splittes i to løv som **begge** svarer klasse 0. Det er ikke en feil: splitten gjør nodene renere (lavere vektet Gini), selv om svaret i løvene blir det samme. Sjekk at sklearn bygger det samme treet (`export_text` skriver treet som tekst):
    """)
    return


@app.cell
def _(X_demo, y_demo):
    from sklearn.tree import DecisionTreeClassifier, export_text

    sk_tree = DecisionTreeClassifier(max_depth=2, random_state=0).fit(X_demo, y_demo)
    print(export_text(sk_tree, feature_names=["x[0]", "x[1]"]))
    return


@app.function(hide_code=True)
def tree_regions_figure(tree, X, y):
    """Left: the tree drawn as boxes (with samples and [blå, oransje] counts). Right: the regions it carves out."""
    fig = Figure(figsize=(11.0, 4.4), layout="constrained")
    ax, ax2 = fig.subplots(1, 2, width_ratios=[1.25, 1])
    nodes, edges = {}, []

    def walk(node, Xs, ys, x, yv, width, name):
        counts = f"samples = {len(ys)}\nvalue = [{int(np.sum(ys == 0))}, {int(np.sum(ys == 1))}]"
        if isinstance(node, dict):
            kind = "root" if name == "r" else "decision"
            nodes[name] = (x, yv, f"x[{node['feature']}] <= {node['threshold']:.2f}\n{counts}", kind)
            m = Xs[:, node["feature"]] <= node["threshold"]
            for side, mask, dx in (("ja", m, -width), ("nei", ~m, width)):
                child = name + side[0]
                walk(node[side], Xs[mask], ys[mask], x + dx, yv - 0.36, width / 2, child)
                edges.append((name, child, "True" if side == "ja" else "False"))
        else:
            nodes[name] = (x, yv, f"{counts}\nklasse = {node}", "leaf")

    walk(tree, X, y, 0.5, 0.86, 0.25, "r")
    draw_tree(ax, nodes, edges)
    ax.set_xlim(0.05, 0.95)
    ax.set_ylim(0.0, 1.0)
    ax.set_title("Treet (dybde 2)")

    g0, g1 = np.meshgrid(np.linspace(0, 6, 241), np.linspace(0, 6, 241))
    Z = np.array([predict_one(tree, p) for p in np.c_[g0.ravel(), g1.ravel()]]).reshape(g0.shape)
    from matplotlib.colors import ListedColormap
    ax2.contourf(g0, g1, Z, levels=[-0.5, 0.5, 1.5], cmap=ListedColormap([COLORS[0], COLORS[1]]), alpha=0.14)
    ax2.contour(g0, g1, Z, levels=[0.5], colors="#0b0b0b", linewidths=1.2, linestyles="--")
    for cls in (0, 1):
        m = y == cls
        ax2.scatter(X[m, 0], X[m, 1], s=55, color=COLORS[cls], edgecolor="#fcfcfb", linewidth=0.8, zorder=4)
    ax2.set_xlim(0, 6)
    ax2.set_ylim(0, 6)
    ax2.set_xlabel("x₀  (x[0])")
    ax2.set_ylabel("x₁  (x[1])")
    ax2.set_title("Regionene treet lager")
    return fig


@app.cell(hide_code=True)
def _(X_demo, tree_demo, y_demo):
    mo.vstack([
        tree_regions_figure(tree_demo, X_demo, y_demo),
        mo.md(r"""
    *Figur 7.* Venstre: treet fra koden over, tegnet slik `plot_tree` gjør det. `value = [blå, oransje]` er antall punkter av hver klasse i noden, og `True` er ja-grenen. Høyre: hver løvnode er et **rektangel** i datarommet, med kanter som står vinkelrett på aksene. Det er fordi hvert spørsmål bare ser på én feature om gangen. Notatene (s. 31) sier det slik: trær antar at datarommet kan deles med «vertikale beslutningsflater».
    """),
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 5.6 Øv: fyll inn pseudokoden

    Notatene sier at du skal kunne skrive denne pseudokoden. Velg det som skal stå på hver av de seks plassene. Prøv først uten å se på 5.4.

    ```python
    def build_decision_tree(data, features, depth):
        if (all data in same class):
            return ___(A)___
        elif (no features left to test) or (depth >= ___(B)___):
            return ___(C)___
        elif (no data left to test):
            return ___(D)___
        else:
            choose best_feature f for split       # ___(E)___
            partition data based on f
            for each data partition:
                build_decision_tree(data partition, features - best_feature, ___(F)___)
    ```
    """)
    return


@app.cell(hide_code=True)
def _():
    blank_a = blank_quiz(
        {
            "class label (klassen alle punktene har)": r"Riktig. Noden er ren, så svaret er klassen alle punktene har.",
            "dominant class in parent node": r"Det er regelen for en **tom** gren. Her har vi data, og de er alle av samme klasse.",
            "build_decision_tree(data, features, depth+1)": r"Å splitte en ren node gir ingenting: begge barna ville også vært rene. Vi stopper og lager et løv.",
            "0": r"Klassen er ikke alltid $0$. Er alle punktene av klasse $1$, skal løvet svare $1$.",
        },
        correct="class label (klassen alle punktene har)",
    )
    blank_b = blank_quiz(
        {
            "max_depth": r"Riktig. Maks dybde er en hyperparameter vi velger før treningen (stoppkriterium 3).",
            "0": r"`depth >= 0` er alltid sant. Da ville treet stoppet i rotnoden og aldri splittet.",
            "len(features)": r"Antall features er ikke det samme som tillatt dybde. Det er `max_depth` vi sammenligner med.",
            "Gini(data)": r"Gini er et mål på urenhet, ikke en dybde. Å sammenligne dybden med Gini gir ingen mening.",
        },
        correct="max_depth",
    )
    blank_c = blank_quiz(
        {
            "1 if p/(p+n) > n/(p+n) else 0  (dominerende klasse)": r"Riktig. Løvet er blandet, så det svarer med klassen flest punkter har (løvregel 1).",
            "class label of the first data point": r"Det første punktet kan godt være i mindretall. Da ville løvet tatt feil på de fleste punktene.",
            "dominant class in parent node": r"Det bruker vi bare når grenen er **tom**. Her har vi data i noden, og bruker dem.",
            "build_decision_tree(data, features, depth+1)": r"Vi har akkurat bestemt oss for å **stoppe** (ingen features igjen eller maks dybde). Da kan vi ikke splitte videre.",
        },
        correct="1 if p/(p+n) > n/(p+n) else 0  (dominerende klasse)",
    )
    blank_d = blank_quiz(
        {
            "dominant class in parent node": r"Riktig. En tom gren har ingen data å telle, så vi bruker det beste gjettet vi har: foreldrenodens flertall.",
            "dominant class in this node": r"Noden er tom, så den har ingen dominerende klasse.",
            "class label": r"En tom node har ingen punkter, og derfor ingen klasse å returnere.",
            "1": r"Å alltid svare $1$ ignorerer det vi vet. Foreldrenoden har data vi kan bruke.",
        },
        correct="dominant class in parent node",
    )
    blank_e = blank_quiz(
        {
            "featuren (og terskelen) med lavest vektet Gini, eller størst ΔI": r"Riktig. Den som reduserer usikkerheten mest (notatene s. 18 og eksamen 2024, oppgave 15).",
            "featuren med færrest mulige verdier": r"Antall verdier har ingenting med saken å gjøre. Det er en distraktor fra eksamen 2024, oppgave 15.",
            "den første featuren i datasettet": r"Rekkefølgen på kolonnene er tilfeldig. Treet sammenligner alle og velger den beste.",
            "en tilfeldig feature": r"Et vanlig beslutningstre velger den **beste**. (Random forest trekker et tilfeldig **utvalg** å velge blant, del 9, men velger fortsatt den beste i utvalget.)",
        },
        correct="featuren (og terskelen) med lavest vektet Gini, eller størst ΔI",
    )
    blank_f = blank_quiz(
        {
            "depth + 1": r"Riktig. Barna ligger ett nivå lenger ned. Uten dette ville `max_depth` aldri slått inn.",
            "depth": r"Da står dybden stille, og stoppkriteriet `depth >= max_depth` slår aldri inn. Treet vokser til nodene er rene.",
            "0": r"Da starter hvert barn på dybde $0$ igjen, og treet vet aldri hvor dypt det er.",
            "max_depth": r"Da ville barna tro at de allerede var på maks dybde og stoppe med en gang. Treet får bare dybde $1$.",
        },
        correct="depth + 1",
    )
    return blank_a, blank_b, blank_c, blank_d, blank_e, blank_f


@app.cell(hide_code=True)
def _(blank_a, blank_b, blank_c, blank_d, blank_e, blank_f):
    _rows = []
    for _name, _dd in zip("ABCDEF", [blank_a, blank_b, blank_c, blank_d, blank_e, blank_f]):
        _rows.append(mo.hstack([mo.md(f"**({_name})**"), _dd, quiz_feedback(_dd)], justify="start", align="center", gap=1, widths=[0.15, 1.3, 2.4]))
    _n_right = sum(1 for _dd in [blank_a, blank_b, blank_c, blank_d, blank_e, blank_f] if _dd.value is not None and _dd.value[0])
    _status = mo.callout(mo.md(f"**{_n_right} av 6 riktige.**" + (" Flott, nå kan du pseudokoden!" if _n_right == 6 else "")),
                         kind="success" if _n_right == 6 else "neutral")
    mo.vstack(_rows + [_status])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### Test deg selv (del 5)
    """)
    return


@app.cell(hide_code=True)
def _():
    quiz_5_1 = mc_quiz(
        {
            "Gini i noden har blitt lavere enn 0,5": r"Riktig, dette er **ikke** et stoppkriterium. Med to klasser er Gini nesten alltid under $0{,}5$, også i rotnoden. De tre stoppkriteriene er: ingen features igjen, ingen data igjen og maks dybde.",
            "Det finnes ingen flere features å splitte på": r"Dette er stoppkriterium 1 i notatene.",
            "Det finnes ingen datapunkter igjen i grenen": r"Dette er stoppkriterium 2 i notatene. Da bruker løvet foreldrenodens dominerende klasse.",
            "Treet har nådd max_depth": r"Dette er stoppkriterium 3, og det er en hyperparameter.",
        },
        correct="Gini i noden har blitt lavere enn 0,5",
    )
    quiz_5_2 = mc_quiz(
        {
            "Overlevde, fordi det er den dominerende klassen i løvet": r"Riktig. Løvet svarer med klassen flest treningspunkter i løvet har (løvregel 1). $7>3$.",
            "Døde, fordi det er den dominerende klassen i hele datasettet": r"Løvet bruker dataene **i løvet**, ikke i hele datasettet. Det er hele poenget med å splitte.",
            "Treet kan ikke svare, fordi løvet ikke er rent": r"De fleste løv er blandede når vi stopper på maks dybde. Løvregelen sier hva vi gjør da.",
            "Treet splitter løvet én gang til for å bli sikker": r"Treet har nådd `max_depth`, så det får ikke splitte mer. Det er det stoppkriteriet betyr.",
        },
        correct="Overlevde, fordi det er den dominerende klassen i løvet",
    )
    return quiz_5_1, quiz_5_2


@app.cell(hide_code=True)
def _(quiz_5_1):
    quiz_block(r"**Spørsmål 5.1.** Hvilket av disse er **ikke** et av de tre stoppkriteriene i notatene?", quiz_5_1)
    return


@app.cell(hide_code=True)
def _(quiz_5_2):
    quiz_block(r"**Spørsmål 5.2.** Et tre med `max_depth=3` har et løv på dybde $3$ med $7$ vikinger som overlevde og $3$ som døde. Hele datasettet har flest som døde. Hva predikerer løvet for en ny viking som havner der?", quiz_5_2)
    return


@app.function(hide_code=True)
def floor_data(seed=3):
    """Step data like notes Fig. 15: y = floor(x) + N(0, 0,1²) for 100 x-values in [0, 4), split 75/25."""
    rng = np.random.default_rng(seed)
    x = np.linspace(0, 4, 100, endpoint=False)
    y = np.floor(x) + rng.normal(0, 0.1, 100)
    idx = rng.permutation(100)
    return x, y, np.sort(idx[:75]), np.sort(idx[75:])


@app.function(hide_code=True)
def poly_vs_tree_figure():
    """Notes Fig. 15: a degree-5 polynomial cannot follow steps; a depth-2 regression tree can."""
    from sklearn.tree import DecisionTreeRegressor

    x, y, tr, te = floor_data()
    grid = np.linspace(0, 4, 400, endpoint=False)
    coef = np.polyfit(x[tr], y[tr], 5)
    tree = DecisionTreeRegressor(max_depth=2, random_state=0).fit(x[tr, None], y[tr])
    fig = Figure(figsize=(10.6, 3.9), layout="constrained")
    ax, ax2 = fig.subplots(1, 2, sharey=True)
    for a in (ax, ax2):
        a.scatter(x[tr], y[tr], s=16, color=COLORS[0], alpha=0.75, label="treningsdata")
        a.plot(grid, np.floor(grid), color="#0b0b0b", linestyle="--", linewidth=1.2, label="sann sammenheng ⌊x⌋")
        a.set_xlabel("x₁")
    ax.plot(grid, np.polyval(coef, grid), color=COLORS[1], label="polynom av grad 5")
    ax.set_title("(a) Polynomregresjon: bølger rundt trappen")
    ax.set_ylabel("y")
    ax2.step(grid, tree.predict(grid[:, None]), where="post", color=COLORS[2], label="regresjonstre, dybde 2")
    ax2.set_title("(b) Regresjonstre: én konstant per region")
    for a in (ax, ax2):
        a.legend(loc="upper left", fontsize=8.5)
    return fig


@app.function(hide_code=True)
def notes_tree_figure():
    """Notes Fig. 16 redrawn with the notes' numbers: (a) the depth-2 tree, (b) the step function it defines."""
    fig = Figure(figsize=(11.2, 4.2), layout="constrained")
    ax, ax2 = fig.subplots(1, 2, width_ratios=[1.35, 1])
    nodes = {
        "r": (0.5, 0.86, "x[0] <= 2.0\nsamples = 75\nvalue = 1.539", "root"),
        "a": (0.25, 0.5, "x[0] <= 0.99\nsamples = 37\nvalue = 0.527", "decision"),
        "b": (0.75, 0.5, "x[0] <= 3.071\nsamples = 38\nvalue = 2.524", "decision"),
        "aa": (0.125, 0.13, "samples = 17\nvalue = 0.0", "leaf"),
        "ab": (0.375, 0.13, "samples = 20\nvalue = 0.976", "leaf"),
        "ba": (0.625, 0.13, "samples = 19\nvalue = 2.009", "leaf"),
        "bb": (0.875, 0.13, "samples = 19\nvalue = 3.04", "leaf"),
    }
    edges = [("r", "a", "True"), ("r", "b", "False"), ("a", "aa", "True"), ("a", "ab", "False"),
             ("b", "ba", "True"), ("b", "bb", "False")]
    draw_tree(ax, nodes, edges)
    ax.set_xlim(0.02, 0.98)
    ax.set_ylim(0, 1)
    ax.set_title("(a) Regresjonstreet i notatenes figur 16a")

    edges_x = [0.0, 0.99, 2.0, 3.071, 4.0]
    vals = [0.0, 0.976, 2.009, 3.04]
    for i, v in enumerate(vals):
        ax2.plot([edges_x[i], edges_x[i + 1]], [v, v], color=COLORS[2], linewidth=2.5)
        ax2.text((edges_x[i] + edges_x[i + 1]) / 2, v + 0.18, f"{v:g}".replace(".", ","), ha="center", fontsize=9, color="#52514e")
    for thr, lw in [(0.99, 1.0), (2.0, 2.0), (3.071, 1.0)]:
        ax2.axvline(thr, color=INK_MUTED, linestyle=":", linewidth=lw * 1.4)
    ax2.text(2.08, 3.7, "rotsplitt x[0] = 2,0", ha="left", fontsize=8.5, color="#52514e")
    ax2.set_xlim(0, 4)
    ax2.set_ylim(-0.4, 4.1)
    ax2.set_xlabel("x[0]")
    ax2.set_ylabel("prediksjon (value i løvet)")
    ax2.set_title("(b) Prediksjonen: en trappefunksjon")
    return fig


@app.function(hide_code=True)
def depth_runs(n_rep=40):
    """Train/test MSE for regression trees of each depth on the step data, averaged over n_rep random 75/25 splits."""
    from sklearn.tree import DecisionTreeRegressor

    depths = list(range(1, 13))
    train = np.zeros(len(depths))
    test = np.zeros(len(depths))
    for rep in range(n_rep):
        x, y, tr, te = floor_data(seed=100 + rep)
        for j, d in enumerate(depths):
            m = DecisionTreeRegressor(max_depth=d, random_state=0).fit(x[tr, None], y[tr])
            train[j] += np.mean((m.predict(x[tr, None]) - y[tr]) ** 2) / n_rep
            test[j] += np.mean((m.predict(x[te, None]) - y[te]) ** 2) / n_rep
    return dict(depths=depths, train=train, test=test)


@app.function(hide_code=True)
def depth_figure(runs):
    """Four trees of growing depth on the step data, and train/test MSE against depth."""
    from sklearn.tree import DecisionTreeRegressor

    x, y, tr, te = floor_data()
    grid = np.linspace(0, 4, 800, endpoint=False)
    fig = Figure(figsize=(11.6, 5.6), layout="constrained")
    axd = fig.subplot_mosaic([["d1", "d2", "mse"], ["d4", "dfull", "mse"]], width_ratios=[1, 1, 1.25])
    for key, depth in [("d1", 1), ("d2", 2), ("d4", 4), ("dfull", None)]:
        a = axd[key]
        m = DecisionTreeRegressor(max_depth=depth, random_state=0).fit(x[tr, None], y[tr])
        test_mse = np.mean((m.predict(x[te, None]) - y[te]) ** 2)
        a.scatter(x[tr], y[tr], s=10, color=COLORS[0], alpha=0.6)
        a.scatter(x[te], y[te], s=14, color=COLORS[1], marker="s", alpha=0.8)
        a.step(grid, m.predict(grid[:, None]), where="post", color=COLORS[2], linewidth=1.6)
        name = f"dybde {depth}" if depth else f"ubegrenset (dybde {m.get_depth()})"
        a.set_title(f"{name}: {m.get_n_leaves()} løv\ntest-MSE = {test_mse:.3f}".replace(".", ","), fontsize=10)
        a.set_xlabel("x₁")
        a.set_ylabel("y")
    a = axd["mse"]
    a.plot(runs["depths"], runs["train"], "o-", color=COLORS[0], markersize=5, label="treningsfeil (MSE)")
    a.plot(runs["depths"], runs["test"], "s-", color=COLORS[1], markersize=5, label="testfeil (MSE)")
    a.axhline(0.01, color=INK_MUTED, linestyle=":", linewidth=1.2, label="støy σ² = 0,01")
    a.set_ylim(0, 0.1)
    a.annotate(f"dybde 1: trening {runs['train'][0]:.2f}, test {runs['test'][0]:.2f}\n(utenfor figuren)".replace(".", ","),
               (1.2, 0.098), xytext=(2.6, 0.075), fontsize=8.5, color="#52514e",
               arrowprops=dict(arrowstyle="->", color="#c3c2b7", lw=1))
    a.set_xlabel("max_depth")
    a.set_ylabel("MSE")
    a.set_title("Feil mot dybde, snitt over 40 tilfeldige splitter")
    a.legend(fontsize=8.5, loc="upper right", bbox_to_anchor=(1.0, 0.8))
    return fig


@app.function(hide_code=True)
def reg_example():
    """Six points for the hand-worked regression split."""
    return np.array([1.0, 2, 3, 4, 5, 6]), np.array([2.0, 1, 3, 7, 8, 9])


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 6. Regresjonstrær: et tre som svarer med tall

    ### 6.1 Når en formel ikke passer

    Se på dataene i figur 8. Sammenhengen er en **trapp**: $y$ er omtrent $0$, så $1$, så $2$, så $3$. (Det er $\lfloor x\rfloor$, «$x$ rundet ned», pluss litt støy. Notatene s. 29 lager dataene på samme måte.) Polynomregresjon fra 04 sliter: et polynom er glatt og bølger rundt trappetrinnene.

    Et beslutningstre er laget for nettopp dette. Det deler datarommet i **regioner** og gir **én verdi per region** (notatene s. 29). Da kalles det et **regresjonstre** (*regression tree*). Strukturen er den samme som for klassifisering. Bare løvene er annerledes.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack([
        poly_vs_tree_figure(),
        mo.md(r"""
    *Figur 8.* Trappedata som i notatenes figur 15. (a) Et polynom av grad 5 følger trappen dårlig: det bølger over og under trinnene. (b) Et regresjonstre med dybde 2 gir fire flate trinn som passer nesten perfekt. Treet trenger ingen formel, bare tre terskler.
    """),
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 6.2 Hva svarer et løv?

    I et klassifiseringstre svarer løvet med den dominerende klassen. I et regresjonstre svarer løvet med **gjennomsnittet** av target-verdiene til treningspunktene i løvet. Alle nye punkter som havner i samme løv, får **samme** svar.

    Derfor blir prediksjonen en **trappefunksjon** (*step function*): flat innenfor hver region, med et hopp ved hver terskel. Et tre med $L$ løv kan bare gi $L$ ulike svar.

    ### 6.3 Hvordan velger et regresjonstre splitten?

    Gini og entropi måler hvor blandede **klasser** er. Med tall trenger vi et annet mål på «hvor blandet». Det naturlige er **variansen** (00, del 5.2): hvor mye target-verdiene i noden sprer seg rundt gjennomsnittet.

    $$
    \text{Var}(D)=\frac1{n}\sum_{j\in D}\left(y_j-\bar y\right)^2,
    $$

    der $\bar y$ er gjennomsnittet i noden. Siden løvet predikerer nettopp $\bar y$, er variansen i noden det samme som **MSE** for noden (04, del 2). sklearn kaller kriteriet `squared_error`.

    **Regelen:** prøv alle features og terskler, og velg den splitten som gir **lavest vektet varians** i de to nye nodene:

    $$
    \text{Var}_f(D)=\frac{n_1}{n}\,\text{Var}(D_1)+\frac{n_2}{n}\,\text{Var}(D_2).
    $$

    Det er nøyaktig samme oppskrift som vektet Gini. Bare urenhetsmålet er byttet ut.

    Notatene sier ikke denne regelen rett ut. De viser bare MSE i nodene. Men eksamen 2025, oppgave 4.4 spør om den, så du må kunne den.
    """)
    return


@app.cell(hide_code=True)
def _():
    _x, _y = reg_example()
    _var0 = np.var(_y)
    _lines, _best = [], None
    for _t in (_x[:-1] + _x[1:]) / 2:
        _l, _r = _y[_x <= _t], _y[_x > _t]
        _vw = (len(_l) * np.var(_l) + len(_r) * np.var(_r)) / len(_y)
        if _best is None or _vw < _best[0]:
            _best = (_vw, _t, _l.mean(), _r.mean())
        _lines.append((_t, _l.mean(), np.var(_l), _r.mean(), np.var(_r), _vw))
    assert abs(_best[1] - 3.5) < 1e-9
    _tab = "\n    ".join(
        f"| $\\le{str(_t).replace('.', '{,}')}$ | ${tex(_ml, 2)}$ | ${tex(_vl, 3)}$ | ${tex(_mr, 2)}$ | ${tex(_vr, 3)}$ | "
        + (f"**${tex(_vw, 3)}$ ← lavest**" if _t == _best[1] else f"${tex(_vw, 3)}$") + " |"
        for _t, _ml, _vl, _mr, _vr, _vw in _lines
    )
    mo.md(rf"""
    **Regneeksempel.** Seks punkter med én feature:

    | $x$ | 1 | 2 | 3 | 4 | 5 | 6 |
    |---|---|---|---|---|---|---|
    | $y$ | 2 | 1 | 3 | 7 | 8 | 9 |

    **Før splitten:** $\bar y=\tfrac{{30}}{{6}}=5$. Avvikene er $-3,-4,-2,2,3,4$, og variansen er $\tfrac{{9+16+4+4+9+16}}{{6}}=\tfrac{{58}}{{6}}\approx{tex(_var0, 3)}$.

    **Splitt på $x\le3{{,}}5$:** venstre $\{{2,1,3\}}$ har $\bar y=2$ og varians $\tfrac{{0+1+1}}{{3}}=0{{,}}667$. Høyre $\{{7,8,9\}}$ har $\bar y=8$ og varians $0{{,}}667$. Vektet: $\tfrac36\cdot0{{,}}667+\tfrac36\cdot0{{,}}667=0{{,}}667$.

    Alle mulige terskler:

    | Terskel | $\bar y$ venstre | Var venstre | $\bar y$ høyre | Var høyre | Vektet varians |
    |---|---|---|---|---|---|
    {_tab}

    Treet velger $x\le3{{,}}5$ og predikerer **$2$** for $x\le3{{,}}5$ og **$8$** for $x>3{{,}}5$. Variansen falt fra ${tex(_var0, 2)}$ til $0{{,}}67$.
    """)
    return


@app.cell(hide_code=True)
def _():
    exam_trap(r"""
    Et regresjonstre velger splitten med **lavest** varians etter splitten. I **eksamen 2025, oppgave 4.4** ga feature X varians $2{,}4$ og feature Y varians $0{,}9$ etter splitt. Riktig svar er **Y**. Distraktorene var «velger tilfeldig» og «velger splittet med **høyest** varians». Høy varians betyr at verdiene i nodene fortsatt spriker, altså at splitten var dårlig.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 6.4 Les et regresjonstre fra en figur

    Eksamen kan vise et tre som sklearn har tegnet. Figur 9a er tegnet etter figur 16a i notatene, med tallene derfra. Treet har dybde 2 og er trent på $75$ punkter fra trappedataene. Hver boks har:

    - **Spørsmålet**, for eksempel `x[0] <= 2.0`: «er den første featuren (nummer $0$) mindre enn eller lik $2{,}0$?». `True` (ja) går til **venstre**, `False` (nei) til **høyre**.
    - **`samples`**: hvor mange treningspunkter som havnet i noden. Barna summerer til forelderen: $37+38=75$.
    - **`value`**: gjennomsnittet av $y$ for punktene i noden. I et løv er det prediksjonen.

    **Eksempel.** Hva predikerer treet for $x=0{,}5$? Roten: $0{,}5\le2{,}0$? Ja, gå til venstre. Neste: $0{,}5\le0{,}99$? Ja, gå til venstre. Løvet sier `value = 0.0`. Prediksjonen er $0$.

    **En kontroll du kan gjøre:** `value` i en node er det vektede gjennomsnittet av barna. I roten: $\tfrac{37\cdot0{,}527+38\cdot2{,}524}{75}=\tfrac{19{,}5+95{,}9}{75}\approx1{,}539$. Det stemmer.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack([
        notes_tree_figure(),
        mo.md(r"""
    *Figur 9.* (a) Regresjonstreet fra notatenes figur 16a. Blå boks er rotnoden, hvite er beslutningsnoder, grønne er løv. (b) Det samme treet som en funksjon: tre terskler (prikkete linjer, rotsplitten tykkest) gir fire regioner, og hver region får verdien i sitt løv. Notatene fant at dybde 2 ga lavest MSE på disse dataene.
    """),
    ])
    return


@app.cell(hide_code=True)
def _():
    depth_res = depth_runs()
    return (depth_res,)


@app.cell(hide_code=True)
def _(depth_res):
    _best = depth_res["depths"][int(np.argmin(depth_res["test"]))]
    mo.vstack([
        mo.md(r"""
    ### 6.5 Dybden er kompleksitetsknappen

    I 04 var **polynomgraden** knappen som styrte hvor fleksibel modellen var. For trær er det **dybden** (`max_depth`). Et dypt tre kan lage mange små regioner, og til slutt får hvert treningspunkt sitt eget løv. Da følger treet **støyen**. Notatene (s. 31, Tabell 8): «Hvis læringsalgoritmen ikke har begrensninger i tredybde, kan treet bli for dypt og overtilpasse.» I forelesningen lagde sklearn et tre med dybde $12$ og $85$ noder for trappedataene, mens dybde $2$ ga lavest MSE.
    """),
        depth_figure(depth_res),
        mo.md(rf"""
    *Figur 10.* Fire regresjonstrær på de samme trappedataene (blå: trening, oransje firkanter: test). Dybde 1 har bare to trinn og bommer systematisk (**høy bias**, undertilpasning). Dybde 2 treffer trappen. Ubegrenset dybde lager et eget løv for hvert treningspunkt og hopper opp og ned med støyen (**høy varians**, overtilpasning). Til høyre: treningsfeilen faller helt til $0$, men testfeilen er lavest ved dybde {_best} og blir litt verre for hvert ekstra nivå. Det er den samme avveiningen som med polynomgraden i 04, del 10: lavere treningsfeil betyr ikke lavere testfeil.
    """),
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 6.6 Trær mot regresjonsmodeller (Tabell 8)

    Notatene (s. 31) sammenligner trær med lineær og logistisk regresjon:

    | | Trær | Regresjon (lineær/logistisk) |
    |---|---|---|
    | **Skalering** | **Ikke nødvendig.** Treet bare sammenligner én feature med en terskel. Om alder er i år eller måneder, flytter bare terskelen seg. | Features bør ha samme størrelsesorden, ellers blir gradientene ujevne (01, del 6). |
    | **Kompleksitet** | Kan bli for dypt og overtilpasse hvis dybden ikke begrenses. | Formen er bestemt på forhånd. Modellen kan ikke selv legge til eller fjerne ledd. |
    | **Struktur** | Overordnet struktur er gitt, men selve oppbygningen (hvilke spørsmål, hvor mange) bestemmes under treningen. | Likningen har et fast antall ledd. Bare parametrene tilpasses. |

    **Felles:** begge er **tolkbare**. I regresjon forteller store parametre hvilke features som betyr mest. I et tre kan du lese spørsmålene, og features som splittes tidlig er viktigere enn de som splittes sent. Det gjelder ikke for modellene i del B, og ikke for nevrale nett (07). Det er derfor vi trenger forklarbar AI (11).
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### Test deg selv (del 6)
    """)
    return


@app.cell(hide_code=True)
def _():
    calc_6_1 = mo.ui.number(label="Vektet varians =")
    calc_6_2 = mo.ui.number(label="Prediksjon =")
    quiz_6_3 = mc_quiz(
        {
            "Nei. Treet sammenligner bare én feature med en terskel, så skalaen flytter bare terskelen": r"Riktig (Tabell 8). Splitten «alder $\le30$ år» er den samme som «alder $\le360$ måneder». De samme punktene havner på hver side.",
            "Ja, ellers dominerer features med store tall": r"Det gjelder modeller som regner med avstander eller gradienter, som logistisk regresjon. Et tre regner verken avstander eller gradienter.",
            "Ja, fordi Gini bare virker på tall mellom 0 og 1": r"Gini regnes ut fra **klasseandeler** i nodene, og de er alltid mellom $0$ og $1$, uansett skala på featurene.",
            "Bare for regresjonstrær, ikke for klassifiseringstrær": r"Ingen av dem trenger skalering. Begge bruker terskler på én feature om gangen.",
        },
        correct="Nei. Treet sammenligner bare én feature med en terskel, så skalaen flytter bare terskelen",
    )
    quiz_6_4 = mc_quiz(
        {
            "Treet overtilpasser: det har lært støyen i treningsdataene (høy varians)": r"Riktig. $85$ noder for $75$ punkter betyr nesten ett løv per punkt. Treningsfeilen er nær $0$, men treet hopper med støyen (figur 10).",
            "Treet undertilpasser, fordi det er for enkelt": r"Et tre med dybde $12$ er svært fleksibelt. Undertilpasning er dybde $1$ i figur 10.",
            "Et dypere tre er alltid bedre, fordi treningsfeilen blir lavere": r"Lav treningsfeil er ikke målet. Testfeilen stiger når treet blir for dypt (figur 10, høyre).",
            "Dybden spiller ingen rolle for regresjonstrær, bare for klassifisering": r"Dybden er kompleksitetsknappen for begge typer trær.",
        },
        correct="Treet overtilpasser: det har lært støyen i treningsdataene (høy varians)",
    )
    return calc_6_1, calc_6_2, quiz_6_3, quiz_6_4


@app.cell(hide_code=True)
def _(calc_6_1):
    calc_block(
        r"""**Spørsmål 6.1.** En node i et regresjonstre har fem punkter. En splitt gir venstre node target-verdiene $\{1, 3\}$ og høyre node $\{6, 6, 9\}$. Hva er den **vektede variansen** etter splitten? Svar med to desimaler.""",
        calc_6_1, 1.6, 0.01,
        r"""
    **Venstre:** $\bar y=2$. Varians $\tfrac{(1-2)^2+(3-2)^2}{2}=\tfrac{1+1}{2}=1$.

    **Høyre:** $\bar y=7$. Varians $\tfrac{(6-7)^2+(6-7)^2+(9-7)^2}{3}=\tfrac{1+1+4}{3}=2$.

    **Vektet:** $\tfrac25\cdot1+\tfrac35\cdot2=0{,}4+1{,}2=1{,}6$.
    """,
        hint="Finn gjennomsnittet i hver node, så variansen, og vekt med 2/5 og 3/5.",
    )
    return


@app.cell(hide_code=True)
def _(calc_6_2):
    calc_block(
        r"**Spørsmål 6.2.** Bruk treet i figur 9a. Hva predikerer det for $x=2{,}5$? Svar med tre desimaler.",
        calc_6_2, 2.009, 0.0005,
        r"""
    - Roten: $2{,}5\le2{,}0$? **Nei** (`False`), gå til **høyre**.
    - Høyre beslutningsnode: $2{,}5\le3{,}071$? **Ja** (`True`), gå til **venstre**.
    - Løvet har `samples = 19` og `value = 2.009`. Prediksjonen er $2{,}009$.

    Vanlig feil: å gå til venstre i roten fordi «$2{,}5$ er nær $2$». Det er bare ja eller nei som teller.
    """,
        hint="True betyr ja og går til venstre. Svar ja/nei på hvert spørsmål fra roten og ned.",
    )
    return


@app.cell(hide_code=True)
def _(quiz_6_3):
    quiz_block(r"**Spørsmål 6.3.** Må du skalere featurene (for eksempel med `StandardScaler`) før du trener et beslutningstre?", quiz_6_3)
    return


@app.cell(hide_code=True)
def _(quiz_6_4):
    quiz_block(r"**Spørsmål 6.4.** Uten grense på dybden lager sklearn et tre med dybde $12$ og $85$ noder for $75$ trappepunkter. Hva er det beste svaret?", quiz_6_4)
    return


@app.function(hide_code=True)
def ensemble_types_figure():
    """Three ways to combine models (notes p. 31): parallel, sequential, hierarchical."""
    fig = Figure(figsize=(12.0, 4.4), layout="constrained")
    axes = fig.subplots(1, 3)
    data_fc, model_fc, agg_fc, out_fc = "#f1f0ea", "#e8f0fb", "#fdf0e8", "#e3f5ec"
    # (a) parallel
    ax = axes[0]
    diagram_box(ax, 0.5, 0.92, "Treningsdata", fc=data_fc)
    for x, name in [(0.17, "Modell 1"), (0.5, "Modell 2"), (0.83, "Modell 3")]:
        diagram_arrow(ax, 0.5, 0.92, x, 0.62)
        diagram_box(ax, x, 0.62, name, fc=model_fc, ec=COLORS[0])
        diagram_arrow(ax, x, 0.62, 0.5, 0.32)
    diagram_box(ax, 0.5, 0.32, "Aggregering\n(snitt / avstemning)", fc=agg_fc, ec=COLORS[1])
    diagram_arrow(ax, 0.5, 0.32, 0.5, 0.07)
    diagram_box(ax, 0.5, 0.07, "Prediksjon", fc=out_fc, ec=COLORS[2])
    ax.set_title("(a) Parallelt: uavhengige modeller\n(bagging, random forest)")
    # (b) sequential
    ax = axes[1]
    diagram_box(ax, 0.5, 0.92, "Treningsdata", fc=data_fc)
    ys = [0.7, 0.48, 0.26]
    for i, y in enumerate(ys):
        diagram_box(ax, 0.3, y, f"Modell {i + 1}", fc=model_fc, ec=COLORS[0])
        diagram_arrow(ax, 0.3, y, 0.78, 0.07)
    diagram_arrow(ax, 0.5, 0.92, 0.3, 0.7)
    diagram_arrow(ax, 0.3, 0.7, 0.3, 0.48, text="feilene", text_offset=(0.0, 0.0))
    diagram_arrow(ax, 0.3, 0.48, 0.3, 0.26, text="feilene", text_offset=(0.0, 0.0))
    diagram_box(ax, 0.78, 0.07, "Vektet sum\n→ prediksjon", fc=out_fc, ec=COLORS[2])
    ax.set_title("(b) Sekvensielt: hver modell retter\nforrige feil (AdaBoost, gradient boosting)")
    # (c) hierarchical
    ax = axes[2]
    diagram_box(ax, 0.5, 0.92, "Treningsdata", fc=data_fc)
    for x, name in [(0.17, "Tre"), (0.5, "Lineær\nregresjon"), (0.83, "Nevralt\nnett")]:
        diagram_arrow(ax, 0.5, 0.92, x, 0.62)
        diagram_box(ax, x, 0.62, name, fc=model_fc, ec=COLORS[0])
        diagram_arrow(ax, x, 0.62, 0.5, 0.32)
    diagram_box(ax, 0.5, 0.32, "Meta-modell\n(lærer å kombinere)", fc=agg_fc, ec=COLORS[6])
    diagram_arrow(ax, 0.5, 0.32, 0.5, 0.07)
    diagram_box(ax, 0.5, 0.07, "Prediksjon", fc=out_fc, ec=COLORS[2])
    ax.set_title("(c) Hierarkisk: en modell kombinerer\nde andres svar (stacking)")
    for ax in axes:
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")
    return fig


@app.function(hide_code=True)
def wave_data(n=40, seed=2):
    """Noisy 1D regression data: y = sin(1,3x) + 0,3x + N(0, 0,35²), x in [0, 6]."""
    rng = np.random.default_rng(seed)
    x = np.sort(rng.uniform(0, 6, n))
    y = np.sin(1.3 * x) + 0.3 * x + rng.normal(0, 0.35, n)
    return x, y


@app.function(hide_code=True)
def wave_truth(x):
    """The true curve behind wave_data."""
    return np.sin(1.3 * x) + 0.3 * x


@app.function(hide_code=True)
def bagging_runs(n_trees=200):
    """One deep tree on all data vs n_trees deep trees on bootstrap samples, and their average."""
    from sklearn.tree import DecisionTreeRegressor

    x, y = wave_data()
    grid = np.linspace(0, 6, 400)
    rng = np.random.default_rng(11)
    single = DecisionTreeRegressor(random_state=0).fit(x[:, None], y).predict(grid[:, None])
    preds = []
    for b in range(n_trees):
        idx = rng.integers(0, len(x), len(x))  # bootstrap: trekk med tilbakelegging
        preds.append(DecisionTreeRegressor(random_state=b).fit(x[idx, None], y[idx]).predict(grid[:, None]))
    preds = np.array(preds)
    truth = wave_truth(grid)
    return dict(x=x, y=y, grid=grid, single=single, preds=preds, bag=preds.mean(axis=0), truth=truth,
                err_single=float(np.mean((single - truth) ** 2)),
                err_each=float(np.mean((preds - truth) ** 2)),
                err_bag=float(np.mean((preds.mean(axis=0) - truth) ** 2)))


@app.function(hide_code=True)
def bagging_figure(res):
    """(a) one deep tree, (b) five bootstrap trees, (c) the bagged average of all trees."""
    fig = Figure(figsize=(12.0, 3.9), layout="constrained")
    axes = fig.subplots(1, 3, sharey=True)
    x, y, g = res["x"], res["y"], res["grid"]
    for ax in axes:
        ax.scatter(x, y, s=16, color=INK_MUTED, alpha=0.7, zorder=3, label="treningsdata")
        ax.plot(g, res["truth"], color="#0b0b0b", linestyle="--", linewidth=1.2, label="sann kurve")
        ax.set_xlabel("x")
    axes[0].plot(g, res["single"], color=COLORS[0], linewidth=1.5, label="ett dypt tre")
    axes[0].set_title(f"(a) Ett dypt tre\nfeil mot sann kurve = {res['err_single']:.3f}".replace(".", ","), fontsize=10.5)
    for i in range(5):
        axes[1].plot(g, res["preds"][i], color=COLORS[i % 8], linewidth=1.0, alpha=0.85)
    axes[1].set_title("(b) Fem trær, hvert på sin bootstrap-trekning\n(ulike data gir ulike trær)", fontsize=10.5)
    axes[2].plot(g, res["bag"], color=COLORS[2], linewidth=2.2, label=f"snitt av {len(res['preds'])} trær")
    axes[2].set_title(f"(c) Bagging: gjennomsnittet av alle trærne\nfeil mot sann kurve = {res['err_bag']:.3f}".replace(".", ","), fontsize=10.5)
    axes[0].set_ylabel("y")
    axes[0].legend(loc="upper left", fontsize=8.5)
    axes[2].legend(loc="upper left", fontsize=8.5)
    return fig


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Del B: Mange trær

    ## 7. Ensembler: visdommen i mengden

    ### 7.1 Spør mange, ikke én

    På en landbruksmesse i England i 1906 gjettet nesten $800$ personer hvor mye en okse veide. De fleste bommet godt. Men **gjennomsnittet** av alle gjetningene bommet med bare noen få kilo, og var bedre enn nesten alle enkeltgjetningene. Feilene trakk i ulike retninger og nullet hverandre ut.

    Et **ensemble** (*ensemble*) gjør det samme med modeller: tren mange, og kombiner svarene deres. Notatene (s. 31) sammenligner det med en gruppe eksperter, der gruppen tar hensyn til alle, men ser bort fra vurderinger som flertallet ikke deler.

    **Et lite regneeksempel.** Fem venner svarer hver for seg på et ja/nei-spørsmål. Hver av dem har rett $70\,\%$ av gangene, og de tenker **uavhengig** av hverandre. Tar du **flertallet** av de fem svarene, har du rett i omtrent $84\,\%$ av tilfellene. (Flertallet tar bare feil hvis minst tre av fem tar feil samtidig, og det er sjeldent.)

    **Men det virker bare hvis feilene er ulike.** Har alle fem lest den samme gale artikkelen, svarer de det samme, og flertallet er ikke bedre enn én venn: fortsatt $70\,\%$. Hele del B handler om dette: **hvordan lager vi modeller som er gode, men gjør *ulike* feil?**

    Notatene (s. 31) gir også en annen grunn: alle modeller har antakelser og svakheter. Lineær regresjon antar en rett linje, og trær antar at datarommet kan deles med loddrette og vannrette kanter. Et ensemble kan la modellene dekke over hverandres svakheter.

    ### 7.2 Tre måter å kombinere modeller på

    Notatene (s. 31) skiller mellom tre måter (figur 11):

    - **Parallelt:** flere modeller trenes **uavhengig** av hverandre, og prediksjonene deres kombineres til én. Eksempel: bagging og random forest (del 8 og 9).
    - **Sekvensielt:** modellene trenes **etter hverandre**, og hver ny modell prøver å rette opp feilene til de forrige. Eksempel: AdaBoost og gradient boosting (del 10 og 11).
    - **Hierarkisk:** en (eller flere) modell(er) **lærer å kombinere** prediksjonene fra en gruppe parallelle modeller. Dette kalles ofte *stacking*. Det er ikke et stort tema i kurset.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack([
        ensemble_types_figure(),
        mo.md(r"""
    *Figur 11.* Tre måter å bygge et ensemble på. (a) Parallelt: alle modellene ser dataene hver for seg, og svarene slås sammen. (b) Sekvensielt: hver modell lærer av feilene til de forrige, og til slutt legges svarene sammen med vekter. (c) Hierarkisk: en meta-modell lærer hvordan svarene fra de andre skal kombineres.
    """),
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 7.3 Trening og inferens

    Notatene (s. 31) understreker et skille som blir tydelig i ensembler:

    - **Trening** (*training*): modellene lærer fra treningsdataene. Det er her ensembletypene er forskjellige. Parallelle modeller kan trenes samtidig på hver sin maskin. Sekvensielle modeller **må** trenes én etter én, fordi hver modell trenger feilene til de forrige.
    - **Inferens** (*inference*): vi bruker de ferdig trente modellene til å predikere på nye data. Da spør vi alle modellene og kombinerer svarene, med gjennomsnitt, avstemning eller en vektet sum. Her trenger ingen modell å vente på en annen, heller ikke i boosting.

    Et ensemble kan bestå av samme modelltype med ulike hyperparametre, helt ulike modelltyper (et tre, en lineær modell og et nevralt nett), ulike tilfeldige startverdier (*random seeds*), eller samme modell trent på **ulike deler av dataene**. Det siste er neste del.

    **Fra prosjekt 3.** Der laget du et manuelt ensemble av $8$ små nevrale nett og tok gjennomsnittet av prediksjonene deres. Det er et parallelt ensemble.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### Test deg selv (del 7)
    """)
    return


@app.cell(hide_code=True)
def _():
    quiz_7_1 = mc_quiz(
        {
            "Modellene trenes én etter én, og hver ny modell prøver å rette opp feilene til de forrige": r"Riktig. Det er sekvensielt, slik boosting gjør det (figur 11b).",
            "Modellene trenes uavhengig av hverandre, og svarene slås sammen": r"Det er **parallelt** (figur 11a), som bagging og random forest.",
            "En meta-modell lærer å kombinere svarene fra andre modeller": r"Det er **hierarkisk** (figur 11c), ofte kalt stacking.",
            "Alle modellene trenes samtidig på nøyaktig de samme dataene": r"Da blir modellene like og gjør de samme feilene. Det er ikke en av de tre måtene, og det gir ingen gevinst.",
        },
        correct="Modellene trenes én etter én, og hver ny modell prøver å rette opp feilene til de forrige",
    )
    quiz_7_2 = mc_quiz(
        {
            "Omtrent 70 %, fordi de gjør de samme feilene": r"Riktig. Når alle svarer likt, er flertallet bare det samme svaret fem ganger. Et ensemble hjelper bare når modellene gjør **ulike** feil.",
            "Omtrent 84 %, som med uavhengige venner": r"$84\,\%$ gjelder når vennene tenker **uavhengig**. Her har de samme kilde, så feilene kommer samtidig.",
            "Nær 100 %, fordi fem er bedre enn én": r"Antallet hjelper ikke når alle er like. Fem kopier av samme svar er ett svar.",
            "Under 70 %, fordi de forvirrer hverandre": r"Flertallet av fem like svar er det samme svaret. Det blir verken bedre eller dårligere enn én venn.",
        },
        correct="Omtrent 70 %, fordi de gjør de samme feilene",
    )
    return quiz_7_1, quiz_7_2


@app.cell(hide_code=True)
def _(quiz_7_1):
    quiz_block(r"**Spørsmål 7.1.** Hva beskriver et **sekvensielt** ensemble?", quiz_7_1)
    return


@app.cell(hide_code=True)
def _(quiz_7_2):
    quiz_block(r"**Spørsmål 7.2.** Fem venner har hver rett $70\,\%$ av gangene, men alle har lært svaret fra **den samme** kilden og svarer alltid likt. Hvor ofte har flertallet rett?", quiz_7_2)
    return


@app.cell(hide_code=True)
def _():
    bag_res = bagging_runs()
    return (bag_res,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 8. Bagging: bootstrap + aggregering

    Et ensemble trenger modeller som gjør **ulike** feil. Den enkleste måten å få det til på er å gi hver modell **litt ulike treningsdata**. Men vi har bare ett datasett. Løsningen er bootstrap.

    ### 8.1 Bootstrap, en rask repetisjon

    Du lærte **bootstrap** i 04 (del 8.4): trekk like mange punkter som datasettet har, **med tilbakelegging**. Samme punkt kan komme flere ganger, og noen punkter kommer ikke med i det hele tatt. Notatene (s. 32) understreker: «dette er viktig: det samme datapunktet kan finnes flere ganger i resulterende datasett».

    Med bootstrap kan vi lage så mange litt ulike datasett vi vil, fra det ene vi har. Notatene forklarer navnet: vi har laget mer uten å samle mer data, «pulled us up by our own bootstraps» (dratt oss selv opp etter støvelstroppene).

    ### 8.2 Bagging = **b**ootstrap + **agg**regering

    **Bagging** (notatene s. 32) er satt sammen av **b** fra *bootstrap* og **agging** fra *aggregering* (å slå sammen):

    1. Lag $B$ bootstrap-trekninger fra treningsdataene.
    2. Tren én modell (vanligvis et dypt tre) på hver trekning. Modellene er uavhengige, så dette er et **parallelt** ensemble.
    3. **Aggreger** svarene når du skal predikere:

    | Oppgave | Aggregering | Eksempel med fem trær |
    |---|---|---|
    | Regresjon | **gjennomsnitt** av prediksjonene | $2{,}0;\ 2{,}4;\ 1{,}8;\ 2{,}2;\ 2{,}1$ gir $\tfrac{10{,}5}{5}=2{,}1$ |
    | Klassifisering | **flertallsavstemning** (*majority vote*): klassen flest modeller stemmer på | $1, 0, 1, 1, 0$ gir klasse $1$ (tre mot to) |
    | Klassifisering | **vektet avstemning** (*weighted vote*): hver stemme teller med en vekt | samme stemmer med vekter $0{,}1;\ 0{,}4;\ 0{,}1;\ 0{,}1;\ 0{,}3$: klasse 1 får $0{,}3$, klasse 0 får $0{,}7$, så klasse $0$ vinner |

    Det siste eksempelet viser at vekter kan snu resultatet: to modeller med stor vekt kan slå tre med liten vekt. Vektet avstemning kommer tilbake i AdaBoost.
    """)
    return


@app.cell(hide_code=True)
def _(bag_res):
    assert bag_res["err_each"] > bag_res["err_single"] > bag_res["err_bag"], "bagging-tallene har endret seg; oppdater teksten"
    mo.vstack([
        mo.md(r"""
    ### 8.3 Hvorfor virker det? Varians

    Husk fra 04 (del 9, og spørsmål E12 der) at et **dypt tre har høy varians**: endrer du treningsdataene litt, får du et helt annet tre. Hvert tre følger støyen i sine data. Men støyen er **ulik** i hver bootstrap-trekning, så trærne bommer i **ulike retninger**. Når vi tar gjennomsnittet, nuller mye av bommen seg ut, akkurat som gjetningene på oksen. Se figur 12.
    """),
        bagging_figure(bag_res),
        mo.md(rf"""
    *Figur 12.* (a) Ett dypt tre treffer hvert treningspunkt og hopper opp og ned med støyen. (b) Fem trær trent på fem bootstrap-trekninger: alle hopper, men på **ulike** steder. (c) Gjennomsnittet av ${len(bag_res['preds'])}$ slike trær er mye roligere og ligger nærmere den sanne kurven. Feilen mot den sanne kurven (MSE) falt fra ${tex(bag_res['err_single'], 3)}$ for ett tre til ${tex(bag_res['err_bag'], 3)}$ for bagging. Et enkelt bootstrap-tre har i snitt feil ${tex(bag_res['err_each'], 3)}$, altså **dårligere** enn treet i (a), fordi det har sett færre ulike punkter. Likevel er gjennomsnittet av dem mye bedre.
    """),
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    **Det viktige poenget (eksamen 2025, oppgave 3.1).** Bootstrap **øker variasjonen mellom modellene**, fordi hver modell trenes på et litt annet datasett. Det høres ut som noe dårlig, men det er hele hensikten. Ulike modeller gjør ulike feil, og når feilene nuller hverandre ut, får **ensemblet** lavere varians enn hver enkelt modell.

    Bagging gjør altså lite med **bias**: hvert tre er like fleksibelt som før, og gjennomsnittet av mange trær bommer systematisk omtrent like mye som ett tre. Det bagging reduserer er **variansen**.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.accordion({
        "For spesielt interesserte: hvor mye hjelper gjennomsnittet? (ikke i notatene)": mo.md(r"""
    La hver modell ha varians $\sigma^2$, og la $\rho$ («rho») være **korrelasjonen** mellom to modeller: hvor likt de bommer ($\rho=0$: helt uavhengige, $\rho=1$: helt like). Variansen til gjennomsnittet av $B$ modeller er da

    $$
    \text{Var}(\text{snitt})=\rho\,\sigma^2+\frac{1-\rho}{B}\,\sigma^2 .
    $$

    - Er modellene **uavhengige** ($\rho=0$), blir variansen $\sigma^2/B$. Hundre trær gir en hundredel av variansen.
    - Er de **helt like** ($\rho=1$), blir variansen $\sigma^2$. Ingen gevinst, som vennene som leste samme artikkel.
    - Mange trær gjør det siste leddet lite, men det første leddet, $\rho\sigma^2$, forsvinner ikke uansett hvor mange trær vi bruker. **Den eneste måten å komme lenger ned på er å gjøre $\rho$ mindre**, altså gjøre trærne mer ulike. Det er nøyaktig hva random forest gjør (del 9).
    """),
    })
    return


@app.cell(hide_code=True)
def _():
    exam_trap(r"""
    Bagging og random forest handler om **varians og diversitet**, ikke om bias. Distraktorer du møter på eksamen: «reduserer bias ved å tvinge hver modell til å bruke alle de opprinnelige treningsdataene» (bootstrap bruker nettopp **ikke** alle dataene i hver modell), «gjør alle modellene identiske» (motsatt), «endrer modellarkitekturen slik at trærne ikke kan vokse dypt» (bootstrap endrer bare dataene) og «trent på samme bootstrap-trekning» (da blir trærne like).
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### Test deg selv (del 8)
    """)
    return


@app.cell(hide_code=True)
def _():
    calc_8_1 = mo.ui.number(label="Ensemblets prediksjon =")
    quiz_8_2 = mc_quiz(
        {
            "Variansen": r"Riktig. Trærne bommer i ulike retninger, og gjennomsnittet jevner ut bommen. Bias endres lite.",
            "Biasen": r"Hvert tre er like fleksibelt som før, og gjennomsnittet bommer systematisk omtrent like mye. Det som blir mindre, er hvor mye prediksjonene **hopper**.",
            "Den irredusible støyen σ²": r"Støyen ligger i dataene (04, del 9). Ingen modell kan fjerne den.",
            "Treningstiden": r"Bagging trener $B$ modeller i stedet for én. Det tar lengre tid, men modellene kan trenes parallelt.",
        },
        correct="Variansen",
    )
    quiz_8_3 = mc_quiz(
        {
            "Klasse 0, fordi stemmene for klasse 0 veier 0,6 mot 0,4": r"Riktig. Klasse 1 får $0{,}2+0{,}1+0{,}1=0{,}4$, klasse 0 får $0{,}6$. I en vektet avstemning teller vekten, ikke antallet.",
            "Klasse 1, fordi tre av fire modeller stemmer på den": r"Det er vanlig flertallsavstemning. Med vekter teller hver stemme ulikt.",
            "Uavgjort, fordi det er to klasser": r"Summen av vektene avgjør: $0{,}6$ mot $0{,}4$ er ikke uavgjort.",
            "Det kan ikke avgjøres uten å vite treningsdataene": r"Når modellene har stemt og vektene er kjent, er det bare å summere.",
        },
        correct="Klasse 0, fordi stemmene for klasse 0 veier 0,6 mot 0,4",
    )
    return calc_8_1, quiz_8_2, quiz_8_3


@app.cell(hide_code=True)
def _(calc_8_1):
    calc_block(
        r"**Spørsmål 8.1.** Et bagging-ensemble av fem regresjonstrær skal predikere strømforbruket til en bolig. Trærne svarer $310$, $290$, $330$, $300$ og $320$ kWh. Hva er ensemblets prediksjon?",
        calc_8_1, 310, 0.01,
        r"""
    For regresjon aggregerer bagging med **gjennomsnitt**:

    $$\frac{310+290+330+300+320}{5}=\frac{1550}{5}=310\text{ kWh}.$$
    """,
        hint="Regresjon: ta gjennomsnittet.",
    )
    return


@app.cell(hide_code=True)
def _(quiz_8_2):
    quiz_block(r"**Spørsmål 8.2.** Hva er det bagging først og fremst reduserer?", quiz_8_2)
    return


@app.cell(hide_code=True)
def _(quiz_8_3):
    quiz_block(r"**Spørsmål 8.3.** Fire modeller stemmer $1, 1, 1, 0$ med vektene $0{,}2;\ 0{,}1;\ 0{,}1;\ 0{,}6$. Hva blir resultatet av en **vektet** avstemning?", quiz_8_3)
    return


@app.function(hide_code=True)
def rf_runs(n_trees=200):
    """Bagged trees (all features at every split) vs random forest (√6 ≈ 2 random features per split)
    on 6 features where x₀ is much stronger than the rest."""
    from sklearn.ensemble import RandomForestClassifier

    rng = np.random.default_rng(0)
    w = np.array([3.0, 1.0, 0.8, 0.6, 0.0, 0.0])
    X = rng.normal(size=(400, 6))
    y = (X @ w + rng.normal(0, 1.5, 400) > 0).astype(int)
    Xt = rng.normal(size=(2000, 6))
    yt = (Xt @ w + rng.normal(0, 1.5, 2000) > 0).astype(int)
    out = {}
    for name, mf in [("bagging", None), ("rf", "sqrt")]:
        model = RandomForestClassifier(n_estimators=n_trees, max_features=mf, random_state=0).fit(X, y)
        roots = np.bincount([est.tree_.feature[0] for est in model.estimators_], minlength=6)
        P = np.array([est.predict_proba(Xt)[:, 1] for est in model.estimators_])
        C = np.corrcoef(P)
        rho = (C.sum() - n_trees) / (n_trees * (n_trees - 1))
        single = float(np.mean([np.mean(est.predict(Xt) == yt) for est in model.estimators_]))
        out[name] = dict(roots=roots, rho=float(rho), acc=float(model.score(Xt, yt)), single=single)
    return out


@app.function(hide_code=True)
def rf_figure(res):
    """Which feature each tree uses in its root node: bagging vs random forest."""
    fig = Figure(figsize=(10.4, 3.7), layout="constrained")
    axes = fig.subplots(1, 2, sharey=True)
    labels = [f"x[{i}]" for i in range(6)]
    for ax, key, title, col in [(axes[0], "bagging", "Bagging: alle features i hver splitt", COLORS[0]),
                                (axes[1], "rf", "Random forest: 2 tilfeldige features per splitt", COLORS[2])]:
        r = res[key]
        ax.bar(labels, r["roots"], color=col, width=0.6)
        for i, v in enumerate(r["roots"]):
            ax.text(i, v + 3, str(v), ha="center", fontsize=9, color="#52514e")
        ax.set_title(title)
        ax.set_xlabel("feature i rotnoden")
    axes[0].set_ylabel(f"antall trær (av {res['bagging']['roots'].sum()})")
    axes[0].set_ylim(0, res["bagging"]["roots"].max() * 1.12)
    return fig


@app.cell(hide_code=True)
def _():
    rf_res = rf_runs()
    return (rf_res,)


@app.cell(hide_code=True)
def _(rf_res):
    _b, _r = rf_res["bagging"], rf_res["rf"]
    assert _r["rho"] < _b["rho"] and _r["acc"] >= _b["acc"] - 0.005
    mo.vstack([
        mo.md(r"""
    ## 9. Random forest: tilfeldige features gjør trærne uavhengige

    ### 9.1 Problemet med bagging: én sterk feature

    Tenk deg at én feature er mye sterkere enn de andre, slik rustning var i prosjekt 2. Da vil nesten **hver** bootstrap-trekning gi den samme beste rotsplitten. Trærne blir like øverst, og like trær gjør like feil. Gjennomsnittet hjelper mindre enn vi håpet.

    I figur 13 har vi seks features, der `x[0]` er klart sterkest. Venstre panel er bagging med $200$ trær. **Alle** trærne har valgt `x[0]` i rotnoden.

    ### 9.2 Løsningen: et tilfeldig utvalg av features

    En **random forest** (tilfeldig skog, notatene s. 32) er bagging med ett triks til. Notatene sier at trærne må være **diverse og uavhengige**, og at vi oppnår det på to måter:

    1. Hvert tre trenes på sin egen **bootstrap-trekning** av dataene (som bagging).
    2. Hvert tre får bare se et **tilfeldig utvalg av features**. I sklearn trekkes et nytt utvalg i **hver splitt** (eksamen 2025, oppgave 3.2 beskriver det slik). Et vanlig valg er $\sqrt{d}$ features av $d$ (`max_features="sqrt"`).

    Når `x[0]` ikke er med i utvalget, må treet bruke en annen feature. Trærne lærer da **ulike sammenhenger** i dataene (høyre panel).
    """),
        rf_figure(rf_res),
        mo.md(rf"""
    *Figur 13.* Hvilken feature de $200$ trærne bruker i rotnoden. Venstre: med bagging velger alle trærne `x[0]`, den sterkeste featuren. Høyre: i random forest får hver splitt bare se $2$ tilfeldige av de $6$ featurene, så rotnoden varierer. Trærne blir mer ulike.

    ### 9.3 Svakere trær, sterkere skog

    Her er tallene fra det samme forsøket, målt på $2000$ nye testpunkter:

    | | Bagging | Random forest |
    |---|---|---|
    | Accuracy for **ett** tre, i snitt | ${tex(_b['single'], 3)}$ | ${tex(_r['single'], 3)}$ |
    | Korrelasjon mellom to trær, i snitt | ${tex(_b['rho'], 2)}$ | ${tex(_r['rho'], 2)}$ |
    | Accuracy for **hele ensemblet** | ${tex(_b['acc'], 3)}$ | ${tex(_r['acc'], 3)}$ |

    Hvert tre i random forest er **dårligere** (det får ikke alltid bruke den beste featuren). Men trærne er **mindre korrelerte**, de bommer på ulike punkter, og derfor blir **skogen** minst like god. Det er dette eksamen spør etter: hensikten med å bruke begge kildene til tilfeldighet er å **redusere korrelasjonen mellom trærne** slik at ensemblet blir mer robust (eksamen 2025, oppgave 3.2), og trærne skal være **diverse og uavhengige** (eksamen 2024, oppgave 16).
    """),
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 9.4 En god første modell for tabelldata

    Notatene (s. 33) gir et praktisk råd: når du jobber med **tabulære data** (data i en tabell med rader og kolonner, som Titanic og vikingene), er det «en god regel å alltid bruke en ensemble-modell som referanseverdi». Prøver du en ny, avansert modell, bør den slå en random forest eller en boosting-modell. Ellers er den ikke verdt bryet.

    I sklearn er det én linje. Trærne trenger ingen skalering (del 6.6):

    ```python
    from sklearn.ensemble import RandomForestClassifier

    forest = RandomForestClassifier(
        n_estimators=200,       # antall trær i skogen
        max_features="sqrt",    # tilfeldig utvalg av √d features i hver splitt
        random_state=0,
    )
    forest.fit(X_train, y_train)
    y_pred = forest.predict(X_test)   # inferens: flertallsavstemning blant de 200 trærne
    ```

    (sklearn tar faktisk gjennomsnittet av trærnes **sannsynligheter** i stedet for å telle stemmer. Det gir nesten alltid samme svar.)
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### Test deg selv (del 9)
    """)
    return


@app.cell(hide_code=True)
def _():
    quiz_9_1 = mc_quiz(
        {
            "For at trærne ikke alle skal bruke den samme sterke featuren, og dermed bli mindre like": r"Riktig. Mindre like trær gjør ulike feil, og da hjelper gjennomsnittet mer (figur 13).",
            "For at hvert tre skal bli mer nøyaktig": r"Hvert tre blir faktisk litt **dårligere** (tabellen i 9.3). Det er skogen som blir bedre.",
            "For å gjøre treningen raskere": r"Det blir litt raskere å finne hver splitt, men det er ikke hensikten. Hensikten er diversitet.",
            "For å slippe å bruke bootstrap": r"Random forest bruker **både** bootstrap og tilfeldige features. Det ene erstatter ikke det andre.",
        },
        correct="For at trærne ikke alle skal bruke den samme sterke featuren, og dermed bli mindre like",
    )
    quiz_9_2 = mc_quiz(
        {
            "Bootstrap (ulike data) og tilfeldig utvalg av features (ulike spørsmål)": r"Riktig. Notatene s. 32: ulike deler av dataene og ulike utvalg av features, slik at trærne modellerer ulike sammenhenger.",
            "Ulike dybder og ulike splittkriterier": r"Trærne i en random forest bruker vanligvis samme dybde og samme kriterium. Tilfeldigheten kommer fra data og features.",
            "Tilfeldige terskler og tilfeldige labels": r"Labels endres aldri, da ville trærne lært feil. Tersklene velges fortsatt som den beste splitten.",
            "Vekting av feilklassifiserte punkter": r"Det er **AdaBoost** (del 10), et sekvensielt ensemble.",
        },
        correct="Bootstrap (ulike data) og tilfeldig utvalg av features (ulike spørsmål)",
    )
    return quiz_9_1, quiz_9_2


@app.cell(hide_code=True)
def _(quiz_9_1):
    quiz_block(r"**Spørsmål 9.1.** Hvorfor lar random forest hver splitt bare velge blant et **tilfeldig utvalg** av featurene?", quiz_9_1)
    return


@app.cell(hide_code=True)
def _(quiz_9_2):
    quiz_block(r"**Spørsmål 9.2.** Hvilke to kilder til tilfeldighet bruker en random forest?", quiz_9_2)
    return


@app.function(hide_code=True)
def ada_data():
    """40 points in 2D: class +1 inside a circle around (3, 3), class −1 outside, with one or two flipped labels."""
    rng = np.random.default_rng(3)
    X = rng.uniform(0, 6, (40, 2)).round(2)
    r = np.hypot(X[:, 0] - 3, X[:, 1] - 3)
    y = np.where(r < 1.9, 1, -1)
    flip = rng.random(40) < 0.05
    y[flip] *= -1
    return X, y


@app.function(hide_code=True)
def best_stump(X, y, w):
    """The stump «x_f > t → s, else −s» with the lowest weighted error Σ w_i·[wrong]."""
    best = None
    for f in range(X.shape[1]):
        v = np.unique(X[:, f])
        for t in (v[:-1] + v[1:]) / 2:
            for s in (1, -1):
                pred = np.where(X[:, f] > t, s, -s)
                err = float(w[pred != y].sum())
                if best is None or err < best[0] - 1e-12:
                    best = (err, f, float(t), s)
    return best


@app.function(hide_code=True)
def adaboost_runs(n_rounds=20):
    """AdaBoost with stumps, from scratch (labels ±1). Stores everything the widget needs per round."""
    X, y = ada_data()
    n = len(y)
    w = np.full(n, 1 / n)  # like vekter i starten
    g0, g1 = np.meshgrid(np.linspace(0, 6, 181), np.linspace(0, 6, 181))
    G = np.c_[g0.ravel(), g1.ravel()]
    F_train, F_grid = np.zeros(n), np.zeros(len(G))
    rounds = []
    for m in range(n_rounds):
        err, f, t, s = best_stump(X, y, w)
        alpha = 0.5 * np.log((1 - err) / err)
        pred = np.where(X[:, f] > t, s, -s)
        F_train = F_train + alpha * pred
        F_grid = F_grid + alpha * np.where(G[:, f] > t, s, -s)
        rounds.append(dict(f=f, t=t, s=s, err=err, alpha=float(alpha), w=w.copy(), wrong=pred != y,
                           F_grid=F_grid.reshape(g0.shape).copy(), acc=float(np.mean(np.sign(F_train) == y))))
        w = w * np.exp(-alpha * y * pred)  # feil: ganges med e^α, riktig: med e^(−α)
        w = w / w.sum()  # normaliser så vektene summerer til 1
    return dict(X=X, y=y, g0=g0, g1=g1, rounds=rounds, w_final=w)


@app.function(hide_code=True)
def ada_figure(run, m):
    """Left: round m's stump with point size ∝ the weights it was trained on (black ring = this stump is wrong).
    Right: the weighted vote of the first m stumps."""
    from matplotlib.colors import ListedColormap

    X, y, g0, g1 = run["X"], run["y"], run["g0"], run["g1"]
    r = run["rounds"][m - 1]
    n = len(y)
    cmap = ListedColormap([COLORS[0], COLORS[1]])
    fig = Figure(figsize=(11.0, 5.0), layout="constrained")
    ax, ax2 = fig.subplots(1, 2)

    stump = np.where((g0 if r["f"] == 0 else g1) > r["t"], r["s"], -r["s"])
    ax.contourf(g0, g1, stump, levels=[-2, 0, 2], cmap=cmap, alpha=0.12)
    if r["f"] == 0:
        ax.axvline(r["t"], color="#0b0b0b", linestyle="--", linewidth=1.5)
    else:
        ax.axhline(r["t"], color="#0b0b0b", linestyle="--", linewidth=1.5)
    sizes = 45 * r["w"] * n
    for cls, col in ((-1, COLORS[0]), (1, COLORS[1])):
        mk = y == cls
        ax.scatter(X[mk, 0], X[mk, 1], s=sizes[mk], color=col, alpha=0.85, edgecolor="#fcfcfb", linewidth=0.6, zorder=4)
    wr = r["wrong"]
    ax.scatter(X[wr, 0], X[wr, 1], s=sizes[wr] + 40, facecolor="none", edgecolor="#0b0b0b", linewidth=1.6, zorder=5)
    ax.set_title(f"Runde {m}: stump på x[{r['f']}], ε = {r['err']:.3f}, α = {r['alpha']:.3f}\n"
                 f"punktstørrelse = vekten stumpen trenes med".replace(".", ","), fontsize=10.5)
    ax.set_xlim(0, 6)
    ax.set_ylim(0, 6)
    ax.set_aspect("equal")
    ax.set_xlabel("x₀  (x[0])")
    ax.set_ylabel("x₁  (x[1])")

    F = r["F_grid"]
    ax2.contourf(g0, g1, np.sign(F), levels=[-2, 0, 2], cmap=cmap, alpha=0.16)
    ax2.contour(g0, g1, F, levels=[0], colors="#0b0b0b", linewidths=1.2)
    theta = np.linspace(0, 2 * np.pi, 200)
    ax2.plot(3 + 1.9 * np.cos(theta), 3 + 1.9 * np.sin(theta), color=INK_MUTED, linestyle=":", linewidth=1.3)
    for cls, col, lab in ((-1, COLORS[0], "klasse −1 (blå)"), (1, COLORS[1], "klasse +1 (oransje)")):
        mk = y == cls
        ax2.scatter(X[mk, 0], X[mk, 1], s=45, color=col, edgecolor="#fcfcfb", linewidth=0.6, zorder=4, label=lab)
    sub = str(m).translate(str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉"))
    vote = "α₁h₁" if m == 1 else ("α₁h₁ + α₂h₂" if m == 2 else f"α₁h₁ + … + α{sub}h{sub}")
    ax2.set_title(f"Ensemblet etter {m} runde{'r' if m > 1 else ''}: sign({vote})\n"
                  f"accuracy på treningsdataene = {r['acc']:.3f}".replace(".", ","), fontsize=10.5)
    ax2.set_xlim(0, 6)
    ax2.set_ylim(0, 6)
    ax2.set_aspect("equal")
    ax2.set_xlabel("x₀  (x[0])")
    ax2.legend(loc="lower left", fontsize=8.5, ncols=2, framealpha=0.85, frameon=True)
    return fig


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 10. Boosting I: AdaBoost lærer av feilene

    ### 10.1 Øv mest på det du får feil på

    Tenk deg at du øver til eksamen med gamle prøver. Etter første runde ser du hvilke oppgaver du bommet på. Neste gang bruker du **mer tid på dem**, og mindre tid på det du allerede kan. Etter noen runder har du øvd mest på det som var vanskeligst.

    **Boosting** (*boosting*, notatene s. 32) gjør det samme med modeller. I stedet for mange uavhengige modeller (parallelt), trener vi modellene **etter hverandre** (sekvensielt), og hver ny modell konsentrerer seg om det de forrige fikk feil. Feilene til de forrige modellene gjør den neste bedre, den «booster» den.

    Modellene i boosting er **svake** (*weak learners*): modeller som bare er litt bedre enn å gjette, for eksempel **stumper** (ett spørsmål, del 1). Ideen fra Kearns, Valiant og Schapire (1988–1990) var at mange svake modeller kan settes sammen til én sterk.

    ### 10.2 AdaBoost i ord (notatene s. 33)

    1. Alle treningspunktene starter med **lik vekt**.
    2. Tren en svak modell (en stump) på de vektede dataene.
    3. Se hvilke punkter modellen **bommet på**, og **øk vekten** deres. (Senk vekten på dem den traff.)
    4. Tren en ny modell på de nye vektene. Den vil prøve hardest å få de tunge punktene riktig.
    5. Gjenta. Til slutt er prediksjonen et **vektet gjennomsnitt** av alle modellene, med vekter $\alpha_1,\alpha_2,\dots$ (Fig. 17 i notatene). Gode modeller får mer å si.

    ### 10.3 AdaBoost med formler (ikke i notatene)

    Notatene gir ingen formler for $\alpha$ eller for vektoppdateringen. Her er standardversjonen av AdaBoost, slik at du kan regne en runde for hånd. Klassene kalles $y=+1$ og $y=-1$ i stedet for $1$ og $0$, fordi det gjør formlene enkle. Med $N$ punkter og runde $m$:

    **Start:** $w_i=\dfrac1N$ for alle punktene.

    **Vektet feil:** $\varepsilon_m=$ summen av vektene til punktene stumpen $h_m$ bommer på. Er alle vektene like, er det bare andelen feil.

    **Modellens stemme:**

    $$
    \alpha_m=\frac12\ln\frac{1-\varepsilon_m}{\varepsilon_m}.
    $$

    | $\varepsilon_m$ | $0{,}1$ | $0{,}2$ | $0{,}3$ | $0{,}4$ | $0{,}5$ |
    |---|---|---|---|---|---|
    | $\alpha_m$ | $1{,}099$ | $0{,}693$ | $0{,}424$ | $0{,}203$ | $0$ |

    Få feil gir stor stemme. En stump med $\varepsilon=0{,}5$ er like god som å kaste mynt og får $\alpha=0$, ingen stemme. Derfor må hver svak modell være **litt bedre enn tilfeldig** ($\varepsilon<0{,}5$).

    **Nye vekter:**

    $$
    w_i\leftarrow\begin{cases} w_i\cdot e^{\alpha_m} & \text{hvis } h_m \text{ bommet på punkt } i \quad(\text{tyngre})\\ w_i\cdot e^{-\alpha_m} & \text{hvis } h_m \text{ traff punkt } i \quad(\text{lettere})\end{cases}
    $$

    og del til slutt alle vektene på summen deres, slik at de summerer til $1$ igjen (**normalisering**).

    **Sluttprediksjon** (vektet avstemning): $H(\mathbf x)=\text{sign}\bigl(\alpha_1h_1(\mathbf x)+\alpha_2h_2(\mathbf x)+\dots+\alpha_Mh_M(\mathbf x)\bigr)$. «sign» betyr: er summen positiv, svar $+1$, ellers $-1$.

    (Biblioteker skriver dette litt ulikt. sklearn dropper $\tfrac12$ og ganger $\alpha$ med `learning_rate`, men ideen er den samme.)

    ### 10.4 Én runde for hånd

    $N=10$ punkter, alle med vekt $w_i=0{,}1$. Den første stumpen bommer på $3$ punkter.

    1. **Feil:** $\varepsilon_1=3\cdot0{,}1=0{,}3$.
    2. **Stemme:** $\alpha_1=\tfrac12\ln\tfrac{0{,}7}{0{,}3}=\tfrac12\ln2{,}333=\tfrac12\cdot0{,}847\approx0{,}424$.
    3. **Før normalisering:** feil punkter $0{,}1\cdot e^{0{,}424}=0{,}1\cdot1{,}528=0{,}1528$. Riktige punkter $0{,}1\cdot e^{-0{,}424}=0{,}1\cdot0{,}655=0{,}0655$.
    4. **Summen:** $3\cdot0{,}1528+7\cdot0{,}0655=0{,}458+0{,}458=0{,}917$.
    5. **Normaliser:** feil punkter $\tfrac{0{,}1528}{0{,}917}\approx0{,}167$ ($=\tfrac16$). Riktige punkter $\tfrac{0{,}0655}{0{,}917}\approx0{,}071$ ($=\tfrac1{14}$).

    Hvert feilklassifisert punkt veier nå over dobbelt så mye som et riktig punkt. Legg også merke til at de tre feil punktene til sammen veier $3\cdot\tfrac16=0{,}5$, og de sju riktige til sammen $7\cdot\tfrac1{14}=0{,}5$. Det er alltid slik etter en runde: den neste stumpen ser en «50/50-verden» der den forrige stumpen ville vært en myntkast. Den **må** finne noe nytt.

    **Snarvei:** etter normalisering blir et feil punkt $\dfrac{w_i}{2\varepsilon}$ og et riktig punkt $\dfrac{w_i}{2(1-\varepsilon)}$. Her: $\tfrac{0{,}1}{0{,}6}=\tfrac16$ og $\tfrac{0{,}1}{1{,}4}=\tfrac1{14}$.
    """)
    return


@app.cell(hide_code=True)
def _():
    ada_run = adaboost_runs()
    return (ada_run,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 10.5 Se AdaBoost jobbe

    Under er $40$ punkter. De oransje (klasse $+1$) ligger stort sett innenfor en sirkel (prikket), de blå (klasse $-1$) utenfor. Ett oransje punkt ligger utenfor sirkelen, ved $(5{,}1;\ 2{,}4)$. Det har feil label (støy), slik ekte data ofte har. Én stump kan bare lage én rett strek, så den kan aldri fange en sirkel alene. Men mange stumper med vekter kan komme nær.

    Dra **runde**-slideren. Til venstre ser du stumpen i denne runden, og **størrelsen** på hvert punkt viser vekten det har når stumpen trenes. Punkter med svart ring er de stumpen bommer på: de blir større i neste runde. Til høyre ser du ensemblet: den vektede avstemningen av alle stumpene så langt.
    """)
    return


@app.cell(hide_code=True)
def _():
    ada_round = mo.ui.slider(1, 20, step=1, value=1, label="**Runde** $m$", show_value=True)
    return (ada_round,)


@app.cell(hide_code=True)
def _(ada_round, ada_run):
    _m = ada_round.value
    _rows = []
    for _i, _r in enumerate(ada_run["rounds"][:_m], start=1):
        if _i <= _m - 6:
            continue
        _side_hi = "+1" if _r["s"] == 1 else "−1"
        _side_lo = "−1" if _r["s"] == 1 else "+1"
        _rule = f"x[{_r['f']}] ≤ {_r['t']:.2f} → {_side_lo}, ellers {_side_hi}".replace(".", ",")
        _rows.append(f"| {_i} | {_rule} | ${tex(_r['err'], 3)}$ | ${tex(_r['alpha'], 3)}$ | ${tex(_r['acc'], 3)}$ |")
    _table = mo.md(
        "| Runde | Stumpen | $\\varepsilon_m$ | $\\alpha_m$ | Ensemblets accuracy |\n|---|---|---|---|---|\n" + "\n".join(_rows)
        + ("\n\n*(viser de seks siste rundene)*" if _m > 6 else "")
    )
    mo.vstack([
        mo.hstack([ada_round, _table], justify="start", gap=2, widths=[1, 2]),
        ada_figure(ada_run, _m),
        mo.md(r"""
    *Figur 14.* AdaBoost med stumper. Venstre: stumpen i runde $m$ (stiplet linje, fargen viser hva den predikerer på hver side). Punktstørrelsen er vekten punktet har i denne runden, og svart ring betyr at stumpen bommer på punktet. Høyre: ensemblets beslutning etter $m$ runder (svart kurve), sammenlignet med den sanne sirkelen (prikket). Grensen er bygd av rette, loddrette og vannrette biter, fordi hver stump bare kan dele langs én akse.
    """),
    ])
    return


@app.cell(hide_code=True)
def _(ada_run):
    _rs = ada_run["rounds"]
    _best = max(r["acc"] for r in _rs)
    _first_best = next(i + 1 for i, r in enumerate(_rs) if r["acc"] == _best)
    _X, _y = ada_run["X"], ada_run["y"]
    _top = np.argsort(-_rs[-1]["w"])[:2]
    _heavy_txt = " og ".join(
        f"{'det oransje' if _y[i] == 1 else 'det blå'} punktet i $({tex(_X[i, 0], 1)};\\ {tex(_X[i, 1], 1)})$" for i in _top
    )
    mo.vstack([
        mo.md(r"""
    **Prøv dette:**

    1. Runde $1$: alle punktene er like store. Hva gjør stumpen, og hvor mange punkter bommer den på?
    2. Gå til runde $2$. Hvilke punkter har vokst? Hvor legger den nye stumpen streken sin?
    3. Følg ensemblets accuracy fra runde $1$ til $20$. Blir den bedre for hver runde?
    4. Se på $\alpha_m$ i tabellen. Hvilke stumper får mest å si?
    5. Gå til runde $20$. Hvilke punkter er størst nå? Hvorfor?
    """),
        mo.accordion({"Hva du bør se": mo.md(rf"""
    1. Den første stumpen deler med én strek og bommer på ${int(_rs[0]['wrong'].sum())}$ av $40$ punkter ($\varepsilon_1={tex(_rs[0]['err'], 3)}$, $\alpha_1={tex(_rs[0]['alpha'], 3)}$). Én strek kan ikke lage en sirkel.
    2. Punktene stump 1 bommet på, er blitt større. Stump 2 legger streken sin et helt annet sted, der den får de tunge punktene riktig. Den bryr seg mindre om de små punktene.
    3. Nei, ikke hver gang. Accuracy kan falle litt i en runde og stige igjen. Den beste verdien, ${tex(_best, 3)}$, nås først i runde {_first_best}. Hver ny stump retter noen feil, men kan lage nye et annet sted.
    4. Stumper med lav vektet feil $\varepsilon_m$ får størst $\alpha_m$. I de fem første rundene er $\varepsilon_m$ i snitt ${tex(np.mean([r['err'] for r in _rs[:5]]), 3)}$, i de fem siste ${tex(np.mean([r['err'] for r in _rs[-5:]]), 3)}$. Feilen kryper oppover mot $0{{,}}5$, fordi de lette punktene allerede er lært, og vektene samler seg på de vanskelige.
    5. De største punktene er nå de som er vanskeligst å få riktig med loddrette og vannrette streker, for eksempel {_heavy_txt}. AdaBoost fortsetter å gi slike punkter mer vekt så lenge stumpene bommer på dem. Det samme skjer med punkter som har **feil label**: de kan aldri bli riktige, men får stadig større vekt. Det er en kjent svakhet: **AdaBoost er følsom for støy og feil i labelene.**
    """)}),
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 10.6 Fra prosjekt 2: AdaBoost i sklearn

    I prosjekt 2 brukte du AdaBoost på Viking-dataene:

    ```python
    AdaBoostClassifier(
        DecisionTreeClassifier(max_depth=1),   # svake modeller: stumper
        n_estimators=100,                      # 100 runder, altså 100 stumper
        learning_rate=0.5,                     # krymper hver α, så hver stump får mindre å si
    )
    ```

    | Modell | CV-accuracy | Test-accuracy |
    |---|---|---|
    | Ett tre, `max_depth=4` | $0{,}775\pm0{,}038$ | $0{,}81$ |
    | AdaBoost, 100 stumper | $0{,}810\pm0{,}034$ | $0{,}82$ |

    Hundre svake stumper slo ett tre med dybde 4. (Du endret også featurene litt for AdaBoost, så ikke hele forbedringen skyldes boosting.)
    """)
    return


@app.cell(hide_code=True)
def _():
    exam_trap(r"""
    AdaBoost øker vekten på datapunktene som ble **klassifisert feil** av den forrige modellen (eksamen 2025, oppgave 3.3). Distraktorene: punktene som ble klassifisert **riktig**, punktene i **klassen med flest observasjoner**, og et **tilfeldig utvalg** valgt før hver runde. Det siste er bootstrap, som hører til bagging, ikke AdaBoost.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### Test deg selv (del 10)
    """)
    return


@app.cell(hide_code=True)
def _():
    calc_10_1 = mo.ui.number(label="α =")
    calc_10_2 = mo.ui.number(label="Ny vekt =")
    quiz_10_3 = mc_quiz(
        {
            "Den får α = 0, altså ingen stemme i sluttprediksjonen": r"Riktig. $\alpha=\tfrac12\ln\tfrac{0{,}5}{0{,}5}=\tfrac12\ln1=0$. En myntkast-modell bidrar ikke med noe.",
            "Den får størst stemme, fordi den er mest usikker": r"Usikkerhet gir ingen ekstra stemme. Lav feil gir stor $\alpha$, og $\varepsilon=0{,}5$ gir $\alpha=0$.",
            "Den får negativ stemme": r"Negativ $\alpha$ kommer først når $\varepsilon>0{,}5$ (da gjør modellen det verre enn et myntkast). Ved nøyaktig $0{,}5$ er $\alpha=0$.",
            "AdaBoost slutter å trene for alltid": r"Det er ikke en regel i algoritmen. Poenget er at en slik stump ikke kan hjelpe, siden $\alpha=0$.",
        },
        correct="Den får α = 0, altså ingen stemme i sluttprediksjonen",
    )
    return calc_10_1, calc_10_2, quiz_10_3


@app.cell(hide_code=True)
def _(calc_10_1):
    calc_block(
        r"**Spørsmål 10.1.** En stump har vektet feil $\varepsilon=0{,}2$. Hva er stemmen $\alpha=\tfrac12\ln\tfrac{1-\varepsilon}{\varepsilon}$? Svar med tre desimaler.",
        calc_10_1, 0.5 * np.log(4), 0.002,
        r"""
    $$\alpha=\frac12\ln\frac{0{,}8}{0{,}2}=\frac12\ln4=\frac12\cdot1{,}386\approx0{,}693 .$$

    (Det er det samme som $\ln2$.)
    """,
        hint="Regn ut (1 − 0,2)/0,2 først, ta ln, og del på 2.",
    )
    return


@app.cell(hide_code=True)
def _(calc_10_2):
    calc_block(
        r"""**Spørsmål 10.2.** Fem punkter har vekt $0{,}2$ hver. Stumpen bommer på **ett** av dem ($\varepsilon=0{,}2$, $\alpha\approx0{,}693$). Hva er den nye vekten til det feilklassifiserte punktet **etter** normalisering? Svar med to desimaler.""",
        calc_10_2, 0.5, 0.005,
        r"""
    - Feil punkt: $0{,}2\cdot e^{0{,}693}=0{,}2\cdot2=0{,}4$.
    - Hvert av de fire riktige: $0{,}2\cdot e^{-0{,}693}=0{,}2\cdot0{,}5=0{,}1$.
    - Sum: $0{,}4+4\cdot0{,}1=0{,}8$.
    - Normalisert: feil punkt $\tfrac{0{,}4}{0{,}8}=0{,}5$, riktige $\tfrac{0{,}1}{0{,}8}=0{,}125$.

    Snarveien gir det samme: $\tfrac{w}{2\varepsilon}=\tfrac{0{,}2}{0{,}4}=0{,}5$. Ett punkt veier nå like mye som de fire andre til sammen.
    """,
        hint="Gang feil punkt med e^α og riktige med e^(−α). Del så alle på summen.",
    )
    return


@app.cell(hide_code=True)
def _(quiz_10_3):
    quiz_block(r"**Spørsmål 10.3.** I AdaBoost har en stump vektet feil $\varepsilon=0{,}5$. Hva skjer med den?", quiz_10_3)
    return


@app.function(hide_code=True)
def gb_runs(n_rounds=30, lr=0.3):
    """Gradient boosting for MSE from scratch: start at the mean, then fit depth-2 trees to the residuals."""
    from sklearn.tree import DecisionTreeRegressor

    x, y = wave_data()
    grid = np.linspace(0, 6, 400)
    F_tr = np.full(len(y), y.mean())
    F_gr = np.full(len(grid), y.mean())
    hist = [dict(F_tr=F_tr.copy(), F_gr=F_gr.copy())]
    for m in range(n_rounds):
        resid = y - F_tr  # pseudo-residualene: hva som gjenstår
        tree = DecisionTreeRegressor(max_depth=2, random_state=0).fit(x[:, None], resid)
        hist[-1]["next_tree"] = tree.predict(grid[:, None])
        F_tr = F_tr + lr * tree.predict(x[:, None])  # legg til en liten del av treet
        F_gr = F_gr + lr * tree.predict(grid[:, None])
        hist.append(dict(F_tr=F_tr.copy(), F_gr=F_gr.copy()))
    return dict(x=x, y=y, grid=grid, hist=hist, lr=lr)


@app.function(hide_code=True)
def gb_figure(run, shows=(0, 1, 5, 30)):
    """Top: the ensemble after M rounds. Bottom: the residuals y − F_M and the next tree fitted to them."""
    SUB = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")
    x, y, g, hist = run["x"], run["y"], run["grid"], run["hist"]
    fig = Figure(figsize=(12.2, 5.6), layout="constrained")
    axes = fig.subplots(2, len(shows), sharex=True, sharey="row")
    for j, M in enumerate(shows):
        h = hist[M]
        a = axes[0, j]
        a.scatter(x, y, s=14, color=INK_MUTED, alpha=0.75)
        a.plot(g, h["F_gr"], color=COLORS[0], linewidth=2)
        mse = np.mean((y - h["F_tr"]) ** 2)
        a.set_title(f"F{str(M).translate(SUB)}: {'gjennomsnittet' if M == 0 else f'etter {M} tre' + ('r' if M > 1 else '')}\n"
                    f"trenings-MSE = {mse:.3f}".replace(".", ","), fontsize=10)
        b = axes[1, j]
        resid = y - h["F_tr"]
        b.vlines(x, 0, resid, color=COLORS[1], linewidth=1.2)
        b.scatter(x, resid, s=12, color=COLORS[1], zorder=3)
        if "next_tree" in h:
            b.step(g, h["next_tree"], where="mid", color=COLORS[2], linewidth=1.8, label="neste tre h tilpasses residualene")
        b.axhline(0, color="#c3c2b7", linewidth=1)
        b.set_xlabel("x")
    axes[0, 0].set_ylabel("y og ensemblet F")
    axes[1, 0].set_ylabel("residual y − F")
    axes[1, 0].legend(loc="lower left", fontsize=8)
    return fig


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 11. Boosting II: gradient boosting retter opp restfeilen

    ### 11.1 Golf: hvert slag retter opp resten

    Når du spiller golf, slår du først et langt slag mot hullet. Ballen havner et stykke unna. Neste slag skal ikke treffe hullet fra start, det skal dekke **avstanden som er igjen**. Og slik fortsetter du, med stadig kortere slag, til ballen er i hullet.

    **Gradient boosting** (notatene s. 33) gjør det samme. Den første modellen gir et grovt svar. Hver neste modell (et lite tre) prøver å predikere **det som gjenstår**: forskjellen mellom fasiten og det ensemblet så langt har predikert. Den forskjellen heter **residual** (*residual*, «det som er igjen»). Notatene og eksamen kaller den **pseudo-residual**.

    Til forskjell fra AdaBoost endrer gradient boosting **ikke** vektene på punktene. Den endrer **target**: hvert nytt tre får nye mål å treffe (Fig. 18 i notatene: «endre target»).

    ### 11.2 Algoritmen for regresjon

    1. **Start** med en enkel prediksjon, for eksempel gjennomsnittet: $F_0(x)=\bar y$.
    2. **Regn ut residualene** for hvert treningspunkt: $r_i=y_i-F_{m-1}(x_i)$.
    3. **Tren et lite tre** $h_m$ til å predikere residualene $r_i$ (ikke $y_i$!).
    4. **Legg til en liten del av treet:** $F_m(x)=F_{m-1}(x)+\eta\cdot h_m(x)$.
    5. Gjenta fra steg 2.

    $\eta$ (eta) er **læringsraten** (*learning rate*), den samme som i gradient descent (02, del 5.3). Med $\eta=1$ prøver hvert tre å rette hele feilen på én gang. Med en liten $\eta$, for eksempel $0{,}1$, tar vi korte, forsiktige slag. Da trenger vi flere trær, men ensemblet blir mindre følsomt for støyen i ett enkelt tre.

    ### 11.3 Ett steg for hånd

    Tre boliger med pris $y$ i millioner kroner:

    | Bolig | Størrelse (m²) | Pris $y$ |
    |---|---|---|
    | A | 50 | 3 |
    | B | 70 | 5 |
    | C | 120 | 10 |

    1. **Start:** $F_0=\tfrac{3+5+10}{3}=6$ for alle tre.
    2. **Residualer:** $r_A=3-6=-3$, $r_B=5-6=-1$, $r_C=10-6=+4$. Ensemblet er for høyt for A og B, og for lavt for C.
    3. **Tre på residualene:** en stump «størrelse $\le95$» gir gjennomsnittet av residualene på hver side: $h(A)=h(B)=\tfrac{-3+(-1)}{2}=-2$ og $h(C)=+4$.
    4. **Oppdater med $\eta=0{,}1$:** $F_1(A)=F_1(B)=6+0{,}1\cdot(-2)=5{,}8$ og $F_1(C)=6+0{,}1\cdot4=6{,}4$.
    5. **Nye residualer:** $3-5{,}8=-2{,}8$, $\ 5-5{,}8=-0{,}8$, $\ 10-6{,}4=3{,}6$. Alle er litt mindre enn før. Neste tre fortsetter derfra.

    Med $\eta=1$ ville $F_1$ blitt $4$, $4$ og $10$: C er perfekt med én gang, men det er ofte å stole for mye på ett tre.
    """)
    return


@app.cell(hide_code=True)
def _():
    gb_run = gb_runs()
    return (gb_run,)


@app.cell(hide_code=True)
def _(gb_run):
    mo.vstack([
        gb_figure(gb_run),
        mo.md(rf"""
    *Figur 15.* Gradient boosting med trær av dybde 2 og læringsrate $\eta={tex(gb_run['lr'], 1)}$ på bølgedataene fra figur 12. Øverst: ensemblet $F_M$ (blått) etter $0$, $1$, $5$ og $30$ trær. Det starter som en flat linje (gjennomsnittet) og blir gradvis formet etter dataene. Nederst: residualene $y-F_M$ (oransje), altså det som gjenstår, og det neste treet som tilpasses dem (grønt). Residualene krymper for hver runde. Etter $30$ trær er treningsfeilen allerede mye lavere enn støyen i dataene ($\sigma^2\approx0{{,}}12$), og ensemblet har begynt å følge støyen: også boosting kan overtilpasse. Antall trær og $\eta$ er hyperparametre som velges med kryssvalidering.
    """),
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 11.4 Hvorfor «gradient»? Gradient descent i funksjonsrom

    Husk gradient descent fra 02 (del 5.2): vi justerer en **parameter** litt i motsatt retning av gradienten,

    $$
    \theta\leftarrow\theta-\eta\,\frac{\partial L}{\partial\theta}.
    $$

    Gradient boosting gjør det samme, men det som justeres er **prediksjonene selv**. For ett punkt med tapet $L=\tfrac12(y-F)^2$ er den deriverte med hensyn på prediksjonen

    $$
    \frac{\partial L}{\partial F}=-(y-F) .
    $$

    Det er nøyaktig det notatene skriver: «gradienten er $-(\text{label}-\text{prediction})$». Å gå **mot** gradienten betyr å gå i retning $+(y-F)$, altså i retning av **residualen**. Hvert nytt tre er et steg nedover i tapet, og $\eta$ er steglengden. Notatene (s. 33) sier det slik: vi gjør gradient descent «ikke i rommet over alle mulige parameterverdier, men i rommet over alle mulige trær». (Med andre tapsfunksjoner er $-\partial L/\partial F$ ikke akkurat $y-F$. Derfor heter det **pseudo**-residualer.)

    ### 11.5 En presisering av fortegnet i notatene

    I notatene står læringsregelen som

    ```python
    new_ensemble = previous_ensemble - learning_rate * new_tree
    ```

    samtidig som det står at hvert tre predikerer **forskjellen mellom target og forrige prediksjon**, altså residualen $y-F$. Begge deler kan ikke stemme samtidig. Riktig er:

    - Tilpasses treet **residualen** $y-F$ (slik notatene og eksamen beskriver det), skal det **legges til**: $F\leftarrow F+\eta\,h$.
    - Tilpasses treet **gradienten** $-(y-F)$, skal det **trekkes fra**: $F\leftarrow F-\eta\,h$. Det er notatenes formel.

    De to er nøyaktig det samme steget, bare med fortegnet flyttet. Sjekk med bolig C: residualen er $+4$. Med pluss blir $F_1=6+0{,}1\cdot4=6{,}4$, nærmere $10$. Med minus blir $F_1=6-0{,}1\cdot4=5{,}6$, **lenger** unna. Velger du «residual», må du altså bruke pluss.

    ### 11.6 AdaBoost og gradient boosting: hva er forskjellen?

    | | AdaBoost | Gradient boosting |
    |---|---|---|
    | Hva endres mellom rundene? | **vektene** på datapunktene | **target**: hvert tre lærer residualene |
    | Typisk svak modell | stumper | små trær (dybde 2–5) |
    | Sluttprediksjonen | vektet avstemning, $\text{sign}(\sum\alpha_mh_m)$ | sum, $F_0+\eta\sum h_m$ |

    Notatene (fotnote s. 33) sier at AdaBoost «tar hensyn til alle tidligere modeller», mens gradient boosting «ser på prediksjonsfeilen til den forrige modellen». Vær presis her: residualen regnes mot **ensemblet så langt** ($F_{m-1}$, summen av alle trærne hittil), ikke mot det ene forrige treet alene. Eksamen 2025, oppgave 3.4 sier «den nåværende modellens prediksjon», og eksamen 2024, oppgave 17 sier «residualene fra det forrige treet». Begge mener det samme.

    **Fra prosjekt 4.** Der brukte du `GradientBoostingRegressor(max_depth=5)` som modellen du forklarte med SHAP. Den kommer tilbake i notatbok 11.
    """)
    return


@app.cell(hide_code=True)
def _():
    exam_trap(r"""
    Gradient boosting trener hvert nytt tre på **residualene** (det de forrige ikke klarte å predikere), **ikke** på et nytt tilfeldig utvalg av dataene. Det siste er bagging. Eksamen 2024, oppgave 17 hadde distraktoren «Alle beslutningstrærne trenes samtidig»: feil, boosting er sekvensielt. Og «legger til ett tre av gangen **for å unngå å bygge en for kompleks modell**» er en felle: trærne legges riktignok til ett av gangen, men grunnen er at hvert tre skal rette opp restfeilen. Flere trær gjør modellen **mer** kompleks, ikke mindre.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### Test deg selv (del 11)
    """)
    return


@app.cell(hide_code=True)
def _():
    calc_11_1 = mo.ui.number(label="F₁(C) =")
    quiz_11_2 = mc_quiz(
        {
            "F ← F + η·h": r"Riktig. Residualen peker mot fasiten, så vi går i den retningen. Det er det samme som å gå mot gradienten $-(y-F)$.",
            "F ← F − η·h": r"Det er notatenes formel, men den passer bare hvis treet tilpasses **gradienten** $-(y-F)$. Er $h$ tilpasset residualen, flytter minus prediksjonen bort fra fasiten.",
            "F ← h": r"Da kaster vi hele ensemblet og beholder bare det siste treet, som bare har lært **restfeilen**, ikke selve $y$.",
            "F ← F·η·h": r"Boosting **legger sammen** bidrag. Å gange sammen gir ingen mening her.",
        },
        correct="F ← F + η·h",
    )
    quiz_11_3 = mc_quiz(
        {
            "Hvert tre retter bare en liten del av feilen, så det trengs flere trær": r"Riktig. Mindre steg betyr flere steg, som med en liten læringsrate i gradient descent.",
            "Hvert tre blir dypere": r"Dybden er en egen hyperparameter (`max_depth`). Læringsraten endrer bare hvor mye av hvert tre som legges til.",
            "Residualene blir større for hvert tre": r"Residualene krymper fortsatt, bare saktere.",
            "Ensemblet blir et parallelt ensemble": r"Boosting er sekvensielt uansett læringsrate. Hvert tre trenger residualene etter de forrige.",
        },
        correct="Hvert tre retter bare en liten del av feilen, så det trengs flere trær",
    )
    return calc_11_1, quiz_11_2, quiz_11_3


@app.cell(hide_code=True)
def _(calc_11_1):
    calc_block(
        r"**Spørsmål 11.1.** I boligeksempelet (del 11.3) er $F_0=6$, og treet predikerer residualen $h(C)=+4$ for bolig C. Hva blir $F_1(C)$ med læringsrate $\eta=0{,}5$?",
        calc_11_1, 8.0, 0.01,
        r"""
    $$F_1(C)=F_0(C)+\eta\cdot h(C)=6+0{,}5\cdot4=8 .$$

    Den nye residualen blir $10-8=2$, halvparten av før.
    """,
        hint="Legg til læringsraten ganger treets prediksjon.",
    )
    return


@app.cell(hide_code=True)
def _(quiz_11_2):
    quiz_block(r"**Spørsmål 11.2.** Hvert nytt tre $h$ i gradient boosting tilpasses **residualene** $y-F$. Hvilken oppdatering er riktig?", quiz_11_2)
    return


@app.cell(hide_code=True)
def _(quiz_11_3):
    quiz_block(r"**Spørsmål 11.3.** Hva skjer når du senker læringsraten $\eta$ i gradient boosting fra $1$ til $0{,}1$?", quiz_11_3)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 12. Bagging mot boosting: hele bildet

    | | Bagging og random forest | Boosting (AdaBoost, gradient boosting) |
    |---|---|---|
    | **Hvordan modellene trenes** | **parallelt**, uavhengig av hverandre | **sekvensielt**, hver modell bygger på de forrige |
    | **Hver modell får** | sin egen bootstrap-trekning (og i RF: tilfeldige features) | alle dataene, men med nye **vekter** (AdaBoost) eller nye **targets** (gradient boosting) |
    | **Typisk modell** | dype trær (lav bias, høy varians) | svake modeller: stumper og små trær (høy bias, lav varians) |
    | **Hva det reduserer** | **variansen**: ulike feil nuller hverandre ut | feilene: hver modell **retter opp** det de forrige bommet på (reduserer først og fremst bias) |
    | **Aggregering** | gjennomsnitt eller flertallsavstemning | vektet sum ($\alpha_m$ eller $\eta$) |
    | **Følsom for** | lite følsom, flere trær gjør sjelden vondt | støy og feil labels; for mange runder kan overtilpasse |

    **Huskeregel:** bagging spør mange venner **samtidig** og tar flertallet. Boosting lar vennene snakke **etter tur**, og hver ny venn konsentrerer seg om det de forrige tok feil i.

    Begge er gode førstevalg for **tabelldata** (notatene s. 33), og begge mister noe av tolkbarheten til ett enkelt tre: hundre trær er vanskelige å lese. Det er en av grunnene til at vi trenger forklarbar AI (notatbok 11). Trær dukker også opp i **Isolation Forest** (08), en skog av trær som finner avvik.
    """)
    return


@app.cell(hide_code=True)
def _():
    quiz_12_1 = mc_quiz(
        {
            "Bagging trener modellene parallelt og reduserer først og fremst variansen; boosting trener sekvensielt og retter opp feilene til de forrige": r"Riktig. Det er hovedskillet (tabellen over).",
            "Bagging trener sekvensielt, boosting parallelt": r"Omvendt. Bagging-modellene er uavhengige og kan trenes samtidig. Boosting må vente på feilene til forrige modell.",
            "Begge reduserer først og fremst bias ved å bruke alle dataene i hver modell": r"Bagging bruker **ikke** alle dataene i hver modell (bootstrap), og målet er lavere varians.",
            "Boosting bruker bootstrap, bagging bruker vekter på feilklassifiserte punkter": r"Byttet om. Bootstrap hører til bagging, vekter på feilklassifiserte punkter til AdaBoost.",
        },
        correct="Bagging trener modellene parallelt og reduserer først og fremst variansen; boosting trener sekvensielt og retter opp feilene til de forrige",
    )
    return (quiz_12_1,)


@app.cell(hide_code=True)
def _(quiz_12_1):
    quiz_block(r"**Spørsmål 12.1.** Hvilket utsagn om bagging og boosting er riktig?", quiz_12_1)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Eksamenstrening

    Her er **alle** eksamensspørsmålene om trær og ensembler fra 2024 og 2025, med de ekte svaralternativene, og noen nye i samme stil, også regneoppgaver. Svar som på eksamen: les alle alternativene før du velger, og se etter ord som «alltid», «garanterer» og «kun».

    **Strategitips** (Emnekart §17): i 2025 ga riktig svar $+2{,}5$ og feil svar $-0{,}83$. Blind gjetting lønner seg da ikke i snitt. Men kan du stryke ett alternativ med sikkerhet, lønner det seg å svare. På dette temaet kan du nesten alltid stryke noe: lær deg tabellen i del 12.
    """)
    return


@app.cell(hide_code=True)
def _():
    exam_1 = mc_quiz(
        {
            "Det velger egenskapen med færrest mulige verdier for å minimere entropi.": r"Antall verdier avgjør ikke. Treet regner ut hvor mye **usikkerheten** faller for hver feature og velger den største reduksjonen.",
            "Det velger alltid den første egenskapen i datasettet.": r"Rekkefølgen på kolonnene er tilfeldig. Treet sammenligner alle features (del 4).",
            "Det velger egenskapen som maksimalt reduserer usikkerhet i datasettet.": r"Riktig. Lavest vektet Gini eller størst informasjonsgevinst $\Delta I$ (del 2–4).",
            "Det velger tilfeldig en egenskap fra de tilgjengelige egenskapene.": r"Et beslutningstre velger den **beste** splitten. Selv i random forest velges den beste blant et tilfeldig utvalg.",
        },
        correct="Det velger egenskapen som maksimalt reduserer usikkerhet i datasettet.",
    )
    exam_2 = mc_quiz(
        {
            "Beslutningstrærne har ulike dybder, som til sammen gir en god balanse mellom over- og undertilpasning.": r"Ulike dybder er ikke det som gjør skogen god. Trærne har ofte samme dybde. Det viktige er at de er **diverse og uavhengige**.",
            "Beslutningstrærne er diverse, som betyr at de bruker ulike deler av data og features, og uavhengige.": r"Riktig, nesten ordrett fra notatene s. 32. Ulike data (bootstrap) og ulike features gjør at trærne gjør ulike feil (del 9).",
            "Beslutningstrærne har i gjennomsnitt lært de samme mønstrene fra dataene, som betyr at de bruker et representativt utvalg av data og features.": r"Hvis alle har lært det samme, gjør de de samme feilene, og gjennomsnittet hjelper ikke (del 7.1).",
            "Beslutningstrærne er trent på samme bootstrap-trekning fra treningsdataene for å oppnå en modell med lavest mulig varians.": r"Samme trekning gir like trær. Det er nettopp **ulike** trekninger som gir lav varians for ensemblet.",
        },
        correct="Beslutningstrærne er diverse, som betyr at de bruker ulike deler av data og features, og uavhengige.",
    )
    exam_3 = mc_quiz(
        {
            "Gradientens verdi indikerer hvor mange trær som skal legges til i modellen.": r"Antall trær er en hyperparameter. Gradienten (residualen) er det neste tre skal **lære**.",
            "For å unngå å bygge en for kompleks modell legger gradient boosting til ett tre av gangen under treningsprosessen.": r"Den lure. Trærne legges til ett av gangen, men **grunnen** er at hvert tre skal rette opp restfeilen. Flere trær gjør modellen mer kompleks, ikke mindre.",
            "Alle beslutningstrærne trenes samtidig for å finne den beste kombinasjonen av feature splits.": r"Boosting er **sekvensielt**. Hvert tre trenger residualene etter de forrige.",
            "Hvert påfølgende beslutningstre trenes til å minimere residualene fra det forrige treet.": r"Riktig. Hvert nytt tre lærer det som gjenstår etter ensemblet så langt (del 11).",
        },
        correct="Hvert påfølgende beslutningstre trenes til å minimere residualene fra det forrige treet.",
    )
    exam_4 = mc_quiz(
        {
            "Kryssvalidering kan brukes for alle typer modeller, mens boostrapping brukes for beslutningstrær og skoger.": r"Begge kan brukes med alle modelltyper. Spørsmålet gjelder **hvordan dataene deles**.",
            "Kryssvalidering brukes på store datasett, mens bootstrapping er basert på tilfeldig sampling med tilbakelegging, og derfor brukes på små datasett.": r"Halvt riktig: bootstrap trekker med tilbakelegging. Men datastørrelsen er ikke hovedforskjellen.",
            "Kryssvalidering bruker kun treningsdata, mens bootstrapping bruker kun testdata.": r"Ingen av metodene er bundet til testdata.",
            "Kryssvalidering deler datasettet i ikke-overlappende delsett, mens bootstrapping bruker tilfeldig sampling med tilbakelegging, som kan inkludere overlappende datapunkter.": r"Riktig (04, del 8.4). Trekking med tilbakelegging er også grunnmuren i bagging (del 8).",
            "Kryssvalidering deler datasettet i overlappende delsett, mens bootstrapping deler i ikke-overlappende delsett.": r"Byttet om. Det er bootstrap som gir overlapp.",
        },
        correct="Kryssvalidering deler datasettet i ikke-overlappende delsett, mens bootstrapping bruker tilfeldig sampling med tilbakelegging, som kan inkludere overlappende datapunkter.",
    )
    return exam_1, exam_2, exam_3, exam_4


@app.cell(hide_code=True)
def _(exam_1):
    quiz_block(r"**E1.** *(Eksamen 2024, oppgave 15)* Hvordan bestemmer et beslutningstre hvilken egenskap (feature) det skal dele på i en gitt node?", exam_1)
    return


@app.cell(hide_code=True)
def _(exam_2):
    quiz_block(r"**E2.** *(Eksamen 2024, oppgave 16)* Hva er viktig for å lage en god tilfeldig skog (random forest) modell basert på beslutningstrær?", exam_2)
    return


@app.cell(hide_code=True)
def _(exam_3):
    quiz_block(r"**E3.** *(Eksamen 2024, oppgave 17)* Hvilket utsagn er riktig i konteksten gradient boosting?", exam_3)
    return


@app.cell(hide_code=True)
def _(exam_4):
    quiz_block(r"**E4.** *(Eksamen 2024, oppgave 18, repetisjon fra 04)* Hva er hovedforskjellen i hvordan data deles opp mellom kryssvalidering og bootstrapping?", exam_4)
    return


@app.cell(hide_code=True)
def _():
    exam_5 = mc_quiz(
        {
            "Alle features gir gyldige split, så valget påvirker ikke impuriteten": r"Alle splitter er gyldige, men de gir svært ulik urenhet: $0{,}07$ mot $0{,}41$. Valget betyr alt.",
            "Feature A": r"$0{,}28$ er ikke lavest. Treet velger lavest urenhet etter splitt.",
            "Feature C": r"Riktig. $0{,}07$ er lavest, så nodene blir renest med C (del 2.4).",
            "Feature B": r"$0{,}41$ er den **høyeste**, altså den dårligste splitten.",
        },
        correct="Feature C",
    )
    exam_6 = mc_quiz(
        {
            "Det øker variabilitet mellom modellene ved å sikre at modellene trenes på ulike datasett": r"Riktig. Ulike modeller gjør ulike feil, og ensemblet får lavere varians (del 8.3).",
            "Det endrer modellarkitekturen slik at trærne ikke kan vokse dypt": r"Bootstrap endrer bare **dataene**, ikke trærne. I bagging er trærne ofte dype.",
            "Det gjør alle modellene identiske fordi de mottar lignende treningsinput": r"Motsatt. Trekkingene er ulike, så modellene blir ulike.",
            "Det reduserer bias ved å tvinge hver modell til å bruke alle de opprinnelige treningsdataene": r"Hver bootstrap-trekning mangler omtrent en tredjedel av punktene, og bagging handler om varians, ikke bias.",
        },
        correct="Det øker variabilitet mellom modellene ved å sikre at modellene trenes på ulike datasett",
    )
    exam_7 = mc_quiz(
        {
            "Å redusere korrelasjonen mellom trærne slik at ensemblet blir mer robust": r"Riktig. Mindre korrelerte trær bommer på ulike punkter (figur 13 og tabellen i del 9.3).",
            "Å sikre at hvert tre undersøker alle features like ofte": r"Utvalget er tilfeldig. Det er ikke et mål at features brukes like ofte, bare at trærne blir ulike.",
            "Å garantere at alle trær vokser til samme maksimale dybde": r"Dybden styres av `max_depth`, ikke av tilfeldigheten. «Garantere» er et faresignal.",
            "Å unngå å bruke bootstrapping når trærne bygges": r"Random forest **bruker** bootstrapping, det står til og med i spørsmålet.",
        },
        correct="Å redusere korrelasjonen mellom trærne slik at ensemblet blir mer robust",
    )
    exam_8 = mc_quiz(
        {
            "Datapunkter som tilhører klassen med flest observasjoner": r"AdaBoost ser på om hvert punkt ble klassifisert riktig, ikke på klassestørrelsen.",
            "Et tilfeldig utvalg datapunkter valgt før hver iterasjon": r"Tilfeldige utvalg er bootstrap (bagging). AdaBoost bruker alle punktene med vekter.",
            "Datapunkter som ble klassifisert riktig av den forrige modellen": r"De får **lavere** vekt. De er allerede lært.",
            "Datapunkter som ble klassifisert feil av den forrige modellen": r"Riktig. De ganges med $e^{\alpha}$ og blir tyngre (del 10.3, figur 14).",
        },
        correct="Datapunkter som ble klassifisert feil av den forrige modellen",
    )
    exam_9 = mc_quiz(
        {
            "Å modellere den gjenværende feilen slik at hver ny modell fokuserer på det de forrige modellene ikke klarte å predikere": r"Riktig. Golfslaget som dekker avstanden som er igjen (del 11).",
            "Å beregne klasse­sannsynligheter som brukes i majoritetsvotering i den endelige prediksjonen": r"Gradient boosting for regresjon **summerer** trærne. Majoritetsvotering hører til bagging.",
            "Å tilføre tilfeldig variasjon i modellen for å gjøre trærne mer ulike": r"Det er random forest. Residualene er ikke tilfeldige, de er feilen som gjenstår.",
            "Å bestemme hyperparametere som antall boosting-runder": r"Hyperparametre velges med kryssvalidering, ikke av residualene.",
        },
        correct="Å modellere den gjenværende feilen slik at hver ny modell fokuserer på det de forrige modellene ikke klarte å predikere",
    )
    exam_10 = mc_quiz(
        {
            "Det velger tilfeldig mellom de to": r"Treet regner ut variansen for hver splitt nettopp for å kunne velge den beste.",
            "Feature X": r"$2{,}4$ er den høyeste variansen, altså verdiene spriker mest etter splitten.",
            "Feature Y": r"Riktig. Lavest varians etter splitt ($0{,}9$) betyr at verdiene i hver node ligger tettest (del 6.3).",
            "Det velger splittet med høyest varians": r"Høy varians er dårlig: nodene er fortsatt blandede. Det er en ren distraktor.",
        },
        correct="Feature Y",
    )
    return exam_10, exam_5, exam_6, exam_7, exam_8, exam_9


@app.cell(hide_code=True)
def _(exam_5):
    quiz_block(r"""**E5.** *(Eksamen 2025, oppgave 2.4)* Et beslutningstre vurderer tre mulige features for rotnoden. Gini-impuriteten $G$ etter splitt er:

    - Feature A: $G = 0.28$
    - Feature B: $G = 0.41$
    - Feature C: $G = 0.07$

    Hvilken feature bør velges for splitten?""", exam_5)
    return


@app.cell(hide_code=True)
def _(exam_6):
    quiz_block(r"**E6.** *(Eksamen 2025, oppgave 3.1)* Bagging trener flere modeller på ulike bootstrap-samples (sampling med tilbakelegging). Hva er den primære effekten av å bruke bootstrap-samples i denne sammenhengen?", exam_6)
    return


@app.cell(hide_code=True)
def _(exam_7):
    quiz_block(r"**E7.** *(Eksamen 2025, oppgave 3.2)* Random Forests introduserer tilfeldighet ved (1) å sample treningsdata med tilbakelegging og (2) å velge et tilfeldig subsets av features ved hver split. Hva er hensikten med å bruke begge disse idéene for å introdusere tilfeldigheter?", exam_7)
    return


@app.cell(hide_code=True)
def _(exam_8):
    quiz_block(r"**E8.** *(Eksamen 2025, oppgave 3.3)* I AdaBoost starter alle datapunkter med samme vekt. Etter at en svak læringsmodell er trent oppdateres vektene på datapunktene. Hvilke datapunkter får økt vekt?", exam_8)
    return


@app.cell(hide_code=True)
def _(exam_9):
    quiz_block(r"**E9.** *(Eksamen 2025, oppgave 3.4)* I gradient boosting for regresjon trenes hver nye svake læringsmodell til å approksimere forskjellen mellom den sanne target-verdien og den nåværende modellens prediksjon. Denne forskjellen kalles pseudo-residualer. Hva er hensikten med å tilpasse hver ny modell til disse pseudo-residualene?", exam_9)
    return


@app.cell(hide_code=True)
def _(exam_10):
    quiz_block(r"""**E10.** *(Eksamen 2025, oppgave 4.4)* Et regresjonstre skal splitte dataene i en gitt node. For hver mulig feature beregner treet hvor stor variansen i target-verdiene blir etter splitten:

    - Split på Feature X → varians etter splitt = 2.4
    - Split på Feature Y → varians etter splitt = 0.9

    I henhold til splittregelen for regresjonstrær, hvilken feature vil treet velge?""", exam_10)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### Nye regneoppgaver i eksamensstil

    Eksamen har hatt få regneoppgaver om trær og ensembler, men tallene er raske å regne og gir sikre poeng. Svar med punktum som desimaltegn.
    """)
    return


@app.cell(hide_code=True)
def _():
    exam_11 = mo.ui.number(label="Gini =")
    exam_12 = mo.ui.number(label="Vektet Gini =")
    exam_13 = mo.ui.number(label="ΔI (bit) =")
    exam_14 = mo.ui.number(label="Vektet varians =")
    exam_15 = mo.ui.number(label="Ny vekt =")
    exam_16 = mo.ui.number(label="F₁(A) =")
    return exam_11, exam_12, exam_13, exam_14, exam_15, exam_16


@app.cell(hide_code=True)
def _(exam_11):
    calc_block(
        r"**E11.** *(Ny)* En node har tre klasser med $2$, $3$ og $5$ datapunkter. Hva er Gini-urenheten? Svar med to desimaler.",
        exam_11, 0.62, 0.005,
        r"""
    Andelene er $0{,}2$, $0{,}3$ og $0{,}5$.

    $$\text{Gini}=1-0{,}2^2-0{,}3^2-0{,}5^2=1-0{,}04-0{,}09-0{,}25=0{,}62 .$$

    Legg merke til at svaret er **over** $0{,}5$. Det går fordi det er tre klasser (maks $1-\tfrac13\approx0{,}667$). Et alternativ som sier «Gini er alltid høyst $0{,}5$» ville vært feil.
    """,
        hint="Én kvadrert andel per klasse. Gini kan bli større enn 0,5 med tre klasser.",
    )
    return


@app.cell(hide_code=True)
def _(exam_12):
    calc_block(
        r"""**E12.** *(Ny)* En node med $20$ punkter splittes. Venstre node: $8$ punkter, $6$ av klasse 0 og $2$ av klasse 1. Høyre node: $12$ punkter, $1$ av klasse 0 og $11$ av klasse 1. Hva er den vektede Gini-urenheten? Svar med tre desimaler.""",
        exam_12, (8 * gini_counts(6, 2) + 12 * gini_counts(1, 11)) / 20, 0.002,
        r"""
    **Venstre:** $1-\left(\tfrac68\right)^2-\left(\tfrac28\right)^2=1-0{,}5625-0{,}0625=0{,}375$.

    **Høyre:** $1-\left(\tfrac1{12}\right)^2-\left(\tfrac{11}{12}\right)^2=1-\tfrac{1+121}{144}=\tfrac{22}{144}\approx0{,}153$.

    **Vektet:** $\tfrac{8}{20}\cdot0{,}375+\tfrac{12}{20}\cdot0{,}153=0{,}150+0{,}092=0{,}242$.
    """,
        hint="Vekt med 8/20 og 12/20.",
    )
    return


@app.cell(hide_code=True)
def _(exam_13):
    calc_block(
        r"""**E13.** *(Ny)* En node har $6$ positive og $2$ negative punkter. En splitt gir venstre node $(4$ positive, $0$ negative$)$ og høyre node $(2$ positive, $2$ negative$)$. Hva er informasjonsgevinsten $\Delta I$? Svar med tre desimaler.""",
        exam_13, entropy_counts(6, 2) - 0.5 * entropy_counts(2, 2), 0.002,
        r"""
    **Før:** $I(0{,}75;\,0{,}25)=-0{,}75\log_20{,}75-0{,}25\log_20{,}25=0{,}311+0{,}5=0{,}811$.

    **Venstre** (ren): $I=0$. **Høyre** ($50/50$): $I=1$.

    **Forventet etter:** $\tfrac48\cdot0+\tfrac48\cdot1=0{,}5$.

    **Gevinst:** $\Delta I=0{,}811-0{,}5=0{,}311$ bit.
    """,
        hint="En ren node har entropi 0, en 50/50-node har entropi 1.",
    )
    return


@app.cell(hide_code=True)
def _(exam_14):
    calc_block(
        r"""**E14.** *(Ny)* Et regresjonstre vurderer en splitt. Venstre node får target-verdiene $\{4, 6\}$ og høyre node $\{10, 12, 14\}$. Hva er den vektede variansen etter splitten? Svar med to desimaler.""",
        exam_14, 2.0, 0.01,
        r"""
    **Venstre:** $\bar y=5$, varians $\tfrac{1+1}{2}=1$.

    **Høyre:** $\bar y=12$, varians $\tfrac{4+0+4}{3}=\tfrac83\approx2{,}667$.

    **Vektet:** $\tfrac25\cdot1+\tfrac35\cdot\tfrac83=0{,}4+1{,}6=2{,}0$.

    Før splitten var variansen $13{,}76$ (gjennomsnitt $9{,}2$), så splitten er svært god.
    """,
        hint="Varians = gjennomsnittlig kvadrert avvik fra gjennomsnittet i noden.",
    )
    return


@app.cell(hide_code=True)
def _(exam_15):
    calc_block(
        r"""**E15.** *(Ny)* AdaBoost har $8$ punkter med vekt $0{,}125$ hver. Den første stumpen bommer på $2$ av dem, så $\varepsilon=0{,}25$ og $\alpha=\tfrac12\ln3\approx0{,}549$. Hva er vekten til et **feilklassifisert** punkt etter oppdatering og normalisering? Svar med tre desimaler.""",
        exam_15, 0.25, 0.002,
        r"""
    - Feil: $0{,}125\cdot e^{0{,}549}=0{,}125\cdot\sqrt3\approx0{,}2165$.
    - Riktig: $0{,}125\cdot e^{-0{,}549}=0{,}125/\sqrt3\approx0{,}0722$.
    - Sum: $2\cdot0{,}2165+6\cdot0{,}0722=0{,}433+0{,}433=0{,}866$.
    - Normalisert: feil $\tfrac{0{,}2165}{0{,}866}=0{,}25$, riktig $\tfrac{0{,}0722}{0{,}866}\approx0{,}083$.

    Snarvei: $\tfrac{w}{2\varepsilon}=\tfrac{0{,}125}{0{,}5}=0{,}25$. De to feil punktene veier til sammen $0{,}5$.
    """,
        hint="Etter normalisering veier alle feil punkter til sammen 0,5.",
    )
    return


@app.cell(hide_code=True)
def _(exam_16):
    calc_block(
        r"""**E16.** *(Ny)* Gradient boosting for regresjon starter med gjennomsnittet. Tre punkter har $y_A=10$, $y_B=14$ og $y_C=21$. Det første treet splitter slik at A og B havner i samme løv og C i et eget løv, og hvert løv predikerer gjennomsnittet av residualene i løvet. Læringsraten er $\eta=0{,}5$. Hva blir $F_1(A)$?""",
        exam_16, 13.5, 0.01,
        r"""
    1. $F_0=\tfrac{10+14+21}{3}=15$.
    2. Residualer: $10-15=-5$, $\ 14-15=-1$, $\ 21-15=+6$.
    3. Treet: løvet med A og B predikerer $\tfrac{-5+(-1)}{2}=-3$, løvet med C predikerer $+6$.
    4. $F_1(A)=15+0{,}5\cdot(-3)=13{,}5$. (Og $F_1(C)=15+0{,}5\cdot6=18$.)

    Bruker du notatenes minustegn med et tre som er tilpasset residualene, får du $16{,}5$, som er **lenger** fra $y_A=10$. Se del 11.5.
    """,
        hint="Start med gjennomsnittet, regn residualene, snitt per løv, og legg til η ganger treet.",
    )
    return


@app.cell(hide_code=True)
def _():
    exam_17 = mc_quiz(
        {
            "Bagging reduserer først og fremst varians; boosting retter opp feil sekvensielt": r"Riktig (del 12).",
            "Bagging og boosting trener begge modellene uavhengig av hverandre": r"Bare bagging. I boosting trenger hver modell resultatet av de forrige.",
            "Boosting bruker dype trær for å redusere variansen": r"Boosting bruker vanligvis **svake** modeller, som stumper. Det er bagging som bruker dype trær og reduserer varians.",
            "Random forest er en boosting-metode fordi den bruker mange trær": r"Random forest er **bagging** (parallelt). Mange trær alene gjør det ikke til boosting.",
        },
        correct="Bagging reduserer først og fremst varians; boosting retter opp feil sekvensielt",
    )
    exam_18 = mc_quiz(
        {
            "Gini er 0 for en ren node og høyest 1 − 1/k når alle k klasser er like store": r"Riktig. For to klasser gir det $0{,}5$, for tre $0{,}667$ (del 2.3).",
            "Gini ligger alltid i intervallet [0; 0,5]": r"Det gjelder bare for **to** klasser. Notatene skriver $[0;\,0{,}5]$, men med tre like store klasser blir Gini $0{,}667$.",
            "Gini er høyest når én klasse dominerer": r"Motsatt. Når én klasse dominerer, er posen nesten ren og Gini lav.",
            "Gini kan bli negativ hvis noden er svært ren": r"$\sum p_i^2\le1$, så $1-\sum p_i^2\ge0$. Lavest er $0$.",
        },
        correct="Gini er 0 for en ren node og høyest 1 − 1/k når alle k klasser er like store",
    )
    exam_19 = mc_quiz(
        {
            "Treet sammenligner hver feature med en terskel, så skalaen endrer bare hvor terskelen ligger": r"Riktig (Tabell 8). De samme punktene havner på hver side uansett enhet.",
            "Trær bruker gradient descent, som tåler alle skalaer": r"Et vanlig beslutningstre trenes ikke med gradient descent, men ved å prøve splitter.",
            "Trær gjør skaleringen automatisk i rotnoden": r"Trær skalerer ingenting. De trenger det bare ikke.",
            "Trær trenger skalering, akkurat som logistisk regresjon": r"Nei, notatene sier eksplisitt at skalering ikke er nødvendig for trær.",
        },
        correct="Treet sammenligner hver feature med en terskel, så skalaen endrer bare hvor terskelen ligger",
    )
    exam_20 = mc_quiz(
        {
            "Gjennomsnittet av target-verdiene til treningspunktene i løvet": r"Riktig. Derfor blir prediksjonen en trappefunksjon (del 6.2).",
            "Den dominerende klassen i løvet": r"Det er for klassifiseringstrær. Et regresjonstre svarer med et tall.",
            "En rett linje tilpasset punktene i løvet": r"Løvet gir en **konstant**, ikke en linje. Det er derfor kurven blir trappeformet.",
            "Verdien til det nærmeste treningspunktet": r"Alle punkter i samme løv får samme svar: gjennomsnittet i løvet.",
        },
        correct="Gjennomsnittet av target-verdiene til treningspunktene i løvet",
    )
    return exam_17, exam_18, exam_19, exam_20


@app.cell(hide_code=True)
def _(exam_17):
    quiz_block(r"**E17.** *(Ny)* Hvilket utsagn om bagging og boosting er riktig?", exam_17)
    return


@app.cell(hide_code=True)
def _(exam_18):
    quiz_block(r"**E18.** *(Ny)* Hvilket utsagn om Gini-urenhet er riktig for en node med $k$ klasser?", exam_18)
    return


@app.cell(hide_code=True)
def _(exam_19):
    quiz_block(r"**E19.** *(Ny)* Hvorfor er feature-skalering ikke nødvendig for beslutningstrær?", exam_19)
    return


@app.cell(hide_code=True)
def _(exam_20):
    quiz_block(r"**E20.** *(Ny)* Hva predikerer et løv i et regresjonstre?", exam_20)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Det viktigste å huske

    - **Tre-anatomi:** rotnode (første spørsmål), beslutningsnoder (nye spørsmål), løvnoder (svaret). En **stump** er ett spørsmål og to løv. Les `x[0] <= 2.0`: `True` går til venstre. `samples` = antall punkter i noden, `value` = antall per klasse (klassifisering) eller gjennomsnitt (regresjon).
    - **Gini** $=1-\sum p_i^2$: sannsynligheten for å gjette feil. $(0,10)\to0$, $(3,7)\to0{,}42$, $(5,5)\to0{,}5$. Maks $0{,}5$ for to klasser, generelt $1-1/k$ (notatenes $[0;\,0{,}5]$ gjelder bare to klasser).
    - **Vektet Gini** etter splitt $=\tfrac{n_1}{n}G_1+\tfrac{n_2}{n}G_2$. Velg **lavest** (E25 2.4: C med $0{,}07$).
    - **Entropi** $I=-\sum p_i\log_2p_i$, maks $1$ bit for to klasser. $(3,7)\to0{,}881$. **Informasjonsgevinst** $\Delta I=I_{\text{før}}-\mathbb E[I_{\text{etter}}]$. Velg **størst**.
    - Treet velger feature og terskel som **reduserer usikkerheten mest** (E24 Q15). Gini og entropi gir nesten samme trær; Gini er raskere (ingen logaritme) og standard i sklearn.
    - **Bygging:** samme splitt-oppskrift rekursivt på hver del. Stopp når noden er ren, ingen features er igjen, ingen data er igjen (bruk foreldrenodens klasse) eller `max_depth` er nådd. Løvet svarer med **dominerende klasse**.
    - **Regresjonstrær:** løvet predikerer **gjennomsnittet** → trappefunksjon. Splitt ved **lavest vektet varians** (E25 4.4: Y med $0{,}9$). Dybde er kompleksitetsknappen: for dypt = overtilpasning. **Ingen skalering** trengs.
    - **Ensembler:** parallelt (bagging, RF), sekvensielt (boosting), hierarkisk (stacking). Trening og inferens er to ulike faser.
    - **Bagging** = bootstrap + aggregering (snitt, flertall eller vektet avstemning). Bootstrap **øker variasjonen mellom modellene** (E25 3.1), og det gir **lavere varians** for ensemblet.
    - **Random forest** = bagging + tilfeldig utvalg av features i hver splitt. Hensikten: **diverse, uavhengige, mindre korrelerte trær** (E24 Q16, E25 3.2). God baseline for tabelldata.
    - **AdaBoost:** like vekter først, **øk vekten på feilklassifiserte** (E25 3.3), $\alpha=\tfrac12\ln\tfrac{1-\varepsilon}{\varepsilon}$, sluttsvar $\text{sign}(\sum\alpha_mh_m)$. Etter normalisering veier feil og riktige punkter $0{,}5$ hver.
    - **Gradient boosting:** start med $\bar y$, hvert tre lærer **residualene** $y-F$ (E24 Q17, E25 3.4), $F\leftarrow F+\eta h$. Det er gradient descent i funksjonsrom. Notatenes minus passer bare hvis treet lærer gradienten $-(y-F)$.

    ## Sjekkliste (Emnekart §7 og §9)

    Kryss av når du klarer punktet uten å se på eksemplene:

    **§7 Beslutningstrær og regresjonstrær**

    - [ ] Jeg kan regne Gini for en node: $(0,10)\to0$, $(3,7)\to0{,}42$, $(5,5)\to0{,}5$ (del 2.2, figur 2, spørsmål 2.1, E11).
    - [ ] Jeg kan regne vektet Gini etter en splitt og velge den laveste (del 2.4–2.6, figur 3–4, spørsmål 2.2, 4.1, E5, E12).
    - [ ] Jeg kan regne entropi og informasjonsgevinst for en splitt (del 3.1–3.2, spørsmål 3.1, 3.2, E13).
    - [ ] Jeg kan oppgi min og maks for Gini og entropi, også $1-1/k$ for $k$ klasser (del 2.3, 3.1, figur 5, spørsmål 2.3, E18).
    - [ ] Jeg kan forklare at treet velger den splitten som reduserer usikkerheten mest (del 1.3, del 4 med figur 6, spørsmål 4.1, 4.2, E1).
    - [ ] Jeg kan skrive pseudokoden med de tre stoppkriteriene og løvregelen (del 5.2–5.6, figur 7, utfyllingsoppgaven, spørsmål 5.1, 5.2).
    - [ ] Jeg kan forklare at Gini og entropi gir nesten like trær, og at entropi er dyrere (del 3.3, figur 5–6, spørsmål 3.3).
    - [ ] Jeg kan velge regresjonstre-splitt ved lavest varians (del 6.3, spørsmål 6.1, E10, E14).
    - [ ] Jeg kan forklare trappefunksjonen, at for stor dybde overtilpasser og at skalering ikke trengs (del 6.2, 6.5, 6.6, figur 8 og 10, spørsmål 6.3, 6.4, E19, E20).
    - [ ] Jeg kan lese et tre fra en figur: `x[0] <= 2.0`, samples og value (del 6.4, figur 4 og 9, spørsmål 6.2).

    **§9 Ensemble-modeller**

    - [ ] Jeg kan beskrive parallelt, sekvensielt og hierarkisk ensemble, og skille trening fra inferens (del 7.2–7.3, figur 11, spørsmål 7.1).
    - [ ] Jeg kan forklare bootstrap (med tilbakelegging, duplikater) og at bagging = bootstrap + aggregering (del 8.1–8.2, spørsmål 8.1, E4).
    - [ ] Jeg kan beskrive aggregering: gjennomsnitt, flertall og vektet avstemning (del 8.2, spørsmål 8.1, 8.3).
    - [ ] Jeg kan forklare hvorfor random forest bruker både bootstrap og tilfeldige features (del 9, figur 13, spørsmål 9.1, 9.2, E2, E7).
    - [ ] Jeg kan forklare at bootstrap øker variasjonen mellom modellene (del 8.3, figur 12, spørsmål 7.2, 8.2, E6).
    - [ ] Jeg kan beskrive AdaBoost med vekter og $\alpha$ og regne én runde (del 10, figur 14, spørsmål 10.1–10.3, E8, E15).
    - [ ] Jeg kan beskrive gradient boosting med residualer og læringsrate, og forklare analogien til gradient descent (del 11, figur 15, spørsmål 11.1–11.3, E3, E9, E16).
    - [ ] Jeg kan skille bagging (parallelt, varians) fra boosting (sekvensielt, retter feil) (del 12, spørsmål 12.1, E17).
    - [ ] Jeg kan forklare at et ensemble er en god baseline for tabulære data (del 9.4, del 12).

    ## Neste steg

    Gå videre til **`07_nevrale_nettverk.py`** (Emnekart §10). Der møter du modellen notatene sier **ikke** er tolkbar slik trær er: det nevrale nettet. Gradient descent fra 02 og del 11.4 her blir til backpropagation, og overtilpasning fra 04 og del 6.5 her kommer tilbake som early stopping.

    Trærne dukker opp igjen to steder. I **`08_klynging_og_anomalideteksjon.py`** er **Isolation Forest** en skog av tilfeldige trær som finner avvik: punkter som isoleres med få splitter. Og i **`11_forklarbar_ai_og_etikk.py`** forklarer du `GradientBoostingRegressor` fra prosjekt 4 med **SHAP**, som har en egen, rask metode for trær (TreeExplainer).
    """)
    return


if __name__ == "__main__":
    app.run()
