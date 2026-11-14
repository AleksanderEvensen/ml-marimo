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
    # 02 Logistisk regresjon, kryss-entropi og gradient descent

    I notatbok 01 gjorde vi Titanic-dataene klare og trente en modell med én linje: `LogisticRegression().fit(...)`. Nå åpner vi den svarte boksen. Dette er kursets første **ekte modell**, og nesten alt senere bygger på den: lineær regresjon (04), nevrale nett (07) og deep Q-learning (10) bruker den samme oppskriften: **en modell, en tapsfunksjon og gradient descent**. Ta deg god tid her.

    **Hva lærer du her?**

    - Å regne ut poengsummen $z=\mathbf w\cdot\mathbf x+b$ og sannsynligheten $\hat y=\sigma(z)$ for gitte tall, og hvorfor $\hat y$ er en **estimert** sannsynlighet, ikke en garantert sann en.
    - Hvorfor $\hat y^{\,y}(1-\hat y)^{1-y}$ er sannsynligheten for riktig klasse, forskjellen på **sannsynlighet** og **likelihood**, og hvordan $-\ln$ gir **binary cross-entropy** (BCE).
    - Å lese og skrive BCE og vektet BCE i numpy (eksamen spør om nøyaktig dette).
    - **Gradient descent**: oppdateringsregelen, læringsraten, hva for høy og for lav læringsrate gjør, lokale og globale minimum, og hvorfor **konveksitet** gir garanti.
    - Forskjellen på **parametre** og **hyperparametre**, og hvorfor tapet må være deriverbart mens en metrikk ikke trenger å være det.
    - Å utlede $\partial L/\partial w_j=(\hat y-y)\,x_j$ med kjerneregelen, og å regne ett gradient descent-steg for hånd (eksamen 2024, oppgave 2).
    - Treningsløkken i kode (`fit`, `predict`, epoker, terskel 0,5) og å lese tap- og accuracy-kurver.
    - Entropi $H(p)$, kryss-entropi $H(p,q)$ og tapet for flere klasser.

    | | |
    |---|---|
    | **Emnekart** | §4 «Logistisk regresjon, kryss-entropi og gradient descent» (alle punktene i sjekklisten), og erratum §19 nr. 1. |
    | **Notatene** | s. 5–6 (lineær modell og sigmoid, likn. 2–4), s. 6–7 (tapsfunksjon, likelihood, kryss-entropi, likn. 5–12), s. 7–8 (gradient descent, konveksitet, læringsrate, hyperparametre, likn. 13, Fig. 3), s. 8–9 (utledning av gradienten, likn. 14–25), s. 9–10 (treningsløkken i kode, Fig. 4), s. 13 (entropi og kryss-entropi, likn. 28–32). |
    | **Forkunnskaper** | `00_forkunnskaper.py`: del 1.4–1.7 (kjerneregel, $\sigma'=\sigma(1-\sigma)$, gradient, konveksitet), del 2 (logaritmer, $-\ln p$), del 4 (prikkprodukt). `01_hva_er_maskinlaering_og_data.py`: del 5–7 (train/test, skalering). |

    **Slik fungerer quizene.** Etter hver del kommer noen korte spørsmål. Velger du et alternativ, får du straks vite om det er riktig, **og hvorfor**. Prøv gjerne de gale alternativene også: forklaringene viser de vanligste misforståelsene, og det er akkurat dem eksamen prøver å lure deg med. På regneoppgaver skriver du inn et tall (bruk punktum som desimaltegn, f.eks. `0.75`) og kan åpne «Vis løsning». Helt til slutt kommer en **eksamenstrening** med alle de ekte eksamensspørsmålene om dette temaet.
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
def multi_quiz(options):
    """«Velg ett eller flere alternativer» (like some exam questions): one checkbox
    per option. options: dict {label (markdown, LaTeX allowed): explanation}.
    Returns a mo.ui.array of checkboxes; show it with multi_block in another cell."""
    return mo.ui.array([mo.ui.checkbox(label=label) for label in shuffled_options(options)])


@app.function(hide_code=True)
def multi_block(question, boxes, options, correct, solution):
    """Question + checkboxes + feedback + «Vis løsning». `correct` is the set of
    right labels. Explains every wrongly ticked option and says if any are missing."""
    labels = shuffled_options(options)
    chosen = {label for label, ticked in zip(labels, boxes.value) if ticked}
    if not chosen:
        feedback = mo.callout(mo.md("Kryss av for ett eller flere alternativer."), kind="neutral")
    elif chosen == set(correct):
        feedback = mo.callout(mo.md("**Riktig!** " + " ".join(options[c] for c in labels if c in chosen)), kind="success")
    else:
        lines = [f"- {label}: {options[label]}" for label in labels if label in chosen and label not in correct]
        missing = len(set(correct) - chosen)
        if missing:
            lines.append(f"- Du mangler {missing} riktig{'e' if missing > 1 else ''} alternativ{'er' if missing > 1 else ''}.")
        feedback = mo.callout(mo.md("**Ikke helt.**\n\n" + "\n".join(lines)), kind="warn")
    return mo.vstack([
        mo.md(question),
        mo.md("*Velg ett eller flere alternativer:*"),
        boxes,
        feedback,
        mo.accordion({"Vis løsning": mo.md(solution)}),
    ])


@app.function(hide_code=True)
def sigmoid(z):
    """The sigmoid (logistic) function σ(z) = 1 / (1 + e^(-z)) (notes eq. 3)."""
    return 1.0 / (1.0 + np.exp(-z))


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 1. Problemet: ja eller nei, med en sannsynlighet

    Vi fortsetter med Titanic. For hver passasjer har vi noen opplysninger, **features** $\mathbf x$ (klasse, kjønn, alder), og en fasit, **target** $y$:

    - $y=1$: passasjeren overlevde.
    - $y=0$: passasjeren overlevde ikke.

    Target har bare to mulige verdier. En slik oppgave kalles **binær klassifisering** (*binary classification*): vi skal sortere i to klasser.

    Men et rent «ja» eller «nei» er litt fattig. Tenk på **værmeldingen**. «Det blir regn» er mindre nyttig enn «70 % sjanse for regn». Med prosenten kan du selv velge: tar du med paraply ved 30 %, eller først ved 70 %? På samme måte vil vi at modellen skal gi en **sannsynlighet** for at passasjeren overlever (notatene s. 5):

    $$
    \hat y = f(\mathbf x)\approx p(y=1\mid\mathbf x).
    $$

    Les dette som: «modellen $f$ tar inn opplysningene $\mathbf x$ og gir ut $\hat y$, sitt anslag på sannsynligheten for at $y=1$». Symbolet $\hat y$ («y-hatt») er det samme som $y_{\text{pred}}$ i notatene (*prediction*, prediksjon). Vi bruker begge.

    Etterpå kan vi gjøre sannsynligheten om til et ja/nei med en **terskel** (*threshold*): er $\hat y>0{,}5$, sier vi «overlever». Mer om valg av terskel i notatbok 03.

    **Veien videre i denne notatboken:**

    1. Lag en poengsum $z$ fra opplysningene (del 2).
    2. Klem poengsummen inn mellom 0 og 1 med sigmoid, så den blir en sannsynlighet (del 3).
    3. Mål hvor feil modellen tar, med en tapsfunksjon (del 4).
    4. Juster modellen litt og litt så tapet blir mindre: gradient descent (del 5–8).
    """)
    return


@app.cell(hide_code=True)
def _():
    quiz_1_1 = mc_quiz(
        {
            "Binær klassifisering": r"Target har bare to verdier, $y\in\{0,1\}$. Modellen gir en sannsynlighet, og en terskel gjør den om til en av de to klassene.",
            "Regresjon": r"I regresjon er target et tall som kan ta mange verdier, for eksempel en pris eller en temperatur (notatbok 04). Her er target bare 0 eller 1. At modellen gir ut et tall ($\hat y$), gjør ikke oppgaven til regresjon.",
            "Uveiledet læring": r"Uveiledet læring har **ingen** fasit. Her har vi fasit for hver passasjer: kolonnen `Survived`.",
            "Reinforcement learning": r"I reinforcement learning lærer en agent av belønning ved å prøve og feile. Her lærer vi av et ferdig datasett med fasit.",
        },
        correct="Binær klassifisering",
    )
    quiz_1_2 = mc_quiz(
        {
            "Modellen anslår at det er 80 % sjanse for at passasjeren overlevde": r"$\hat y$ er modellens **anslag** på $p(y=1\mid\mathbf x)$ for akkurat denne passasjeren.",
            "Passasjeren overlevde 80 % av ulykken": r"$y$ er enten $0$ eller $1$. Man overlever ikke «80 %». Tallet $0{,}8$ beskriver hvor sikker modellen er, ikke utfallet.",
            "80 % av alle passasjerene overlevde": r"$\hat y$ gjelder én passasjer med akkurat disse opplysningene $\mathbf x$, ikke hele skipet.",
            "Modellen har rett 80 % av gangene": r"Hvor ofte modellen har rett, er **accuracy**, et mål på hele modellen. $\hat y$ er en sannsynlighet for én passasjer.",
        },
        correct="Modellen anslår at det er 80 % sjanse for at passasjeren overlevde",
    )
    return quiz_1_1, quiz_1_2


@app.cell(hide_code=True)
def _(quiz_1_1):
    quiz_block(r"**Spørsmål 1.1.** Vi skal forutsi om en Titanic-passasjer overlevde ($y=1$) eller ikke ($y=0$). Hva slags oppgave er dette?", quiz_1_1)
    return


@app.cell(hide_code=True)
def _(quiz_1_2):
    quiz_block(r"**Spørsmål 1.2.** Modellen gir $\hat y=0{,}8$ for en passasjer. Hva betyr det?", quiz_1_2)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 2. Poengsummen $z=\mathbf w\cdot\mathbf x+b$

    ### 2.1 Et poengsystem

    Tenk deg at du skal anslå hvem som overlevde, med et enkelt **poengskjema**, litt som en quiz i et blad: «Gi deg selv 2 poeng hvis …, trekk fra 1 poeng hvis …». Hver opplysning gir plusspoeng eller minuspoeng, og til slutt summerer du.

    Vi bruker tre features, min–maks-skalert slik som i notatbok 01 og i notatene (s. 5):

    | Feature | Betyr | Verdier |
    |---|---|---|
    | $x_1$ = Pclass | billettklasse | $0$ (1. klasse), $0{,}5$ (2. klasse), $1$ (3. klasse) |
    | $x_2$ = Sex | kjønn | $0$ (kvinne), $1$ (mann) |
    | $x_3$ = Age | alder | $0$ (yngst) til $1$ (eldst) |

    Og et poengskjema (tallene er valgt av oss nå; i del 8 lar vi modellen lære dem selv):

    | | Pclass | Sex | Age | Startpoeng |
    |---|---|---|---|---|
    | Poeng per enhet | $w_1=-1{,}5$ | $w_2=-2{,}5$ | $w_3=-1{,}0$ | $b=2{,}0$ |

    Tallene $w_1,w_2,w_3$ kalles **vekter** (*weights*). En vekt sier **hvor mange poeng én enhet av featuren gir**, og fortegnet sier om featuren trekker opp eller ned. Her trekker 3. klasse, mann og høy alder ned. Tallet $b$ kalles **bias** (*bias*, også *intercept*): startpoengene alle får før vi ser på opplysningene.

    ### 2.2 Regn ut poengsummen

    Poengsummen er «vekt ganger verdi» for hver feature, lagt sammen, pluss startpoengene. Det er likning (2) i notatene:

    $$
    z=\sum_{i=1}^{n}w_ix_i+b=\mathbf w\cdot\mathbf x+b .
    $$

    - $n$ er antall features (her $3$).
    - $\mathbf w\cdot\mathbf x=w_1x_1+w_2x_2+w_3x_3$ er **prikkproduktet** (*dot product*) fra 00, del 4.
    - $z$ er poengsummen. Den kalles også det **lineære leddet** eller *logit*.

    **Passasjer A:** kvinne, 1. klasse, alder $0{,}3$, så $\mathbf x_A=(0,\;0,\;0{,}3)$.

    $$
    z_A=(-1{,}5)\cdot0+(-2{,}5)\cdot0+(-1{,}0)\cdot0{,}3+2{,}0=0-0-0{,}3+2{,}0=1{,}7 .
    $$

    **Passasjer B:** mann, 3. klasse, alder $0{,}4$, så $\mathbf x_B=(1,\;1,\;0{,}4)$.

    $$
    z_B=(-1{,}5)\cdot1+(-2{,}5)\cdot1+(-1{,}0)\cdot0{,}4+2{,}0=-1{,}5-2{,}5-0{,}4+2{,}0=-2{,}4 .
    $$

    Høy poengsum betyr «ser ut som en som overlevde», lav betyr det motsatte.

    **Er $z$ et tall eller en vektor?** Notatene ber deg tenke over dette. $\mathbf w$ og $\mathbf x$ er begge vektorer med $n$ tall, men prikkproduktet gir **ett tall**. Så $z$ er et tall (en *skalar*) for hver passasjer.

    ### 2.3 Problemet med poengsummen

    $z$ kan bli hva som helst: $1{,}7$, $-2{,}4$, $57$ eller $-300$. En sannsynlighet må ligge mellom $0$ og $1$. Vi trenger en måte å oversette poeng til sannsynlighet på. Det er neste del.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### Test deg selv (del 2)
    """)
    return


@app.cell(hide_code=True)
def _():
    calc_2_1 = mo.ui.number(label="$z_C=$")
    quiz_2_2 = mc_quiz(
        {
            "Ett tall (en skalar)": r"Prikkproduktet av to vektorer med like mange tall er ett tall, og $+\,b$ legger til et tall. Én passasjer gir én poengsum.",
            "En vektor med like mange tall som det er features": r"Det er $\mathbf w$ og $\mathbf x$ som har ett tall per feature. Prikkproduktet **summerer** produktene til ett tall.",
            "En sannsynlighet mellom 0 og 1": r"$z$ kan være hvilket som helst tall, også negativt eller større enn $1$. Det er derfor vi trenger sigmoid (del 3).",
            "Alltid enten 0 eller 1": r"Det er target $y$ som er 0 eller 1. $z$ er en poengsum som kan bli hva som helst.",
        },
        correct="Ett tall (en skalar)",
    )
    return calc_2_1, quiz_2_2


@app.cell(hide_code=True)
def _(calc_2_1):
    calc_block(
        r"**Spørsmål 2.1.** Bruk poengskjemaet over. Passasjer C er kvinne, reiser på 2. klasse og har skalert alder $0{,}5$. Regn ut $z_C$.",
        calc_2_1, 0.75, 0.005,
        r"""
    $\mathbf x_C=(0{,}5,\;0,\;0{,}5)$: 2. klasse er $0{,}5$, kvinne er $0$.

    $$z_C=(-1{,}5)\cdot0{,}5+(-2{,}5)\cdot0+(-1{,}0)\cdot0{,}5+2{,}0=-0{,}75+0-0{,}5+2{,}0=0{,}75 .$$

    Glemte du $b$? Da fikk du $-1{,}25$. Startpoengene skal alltid med.
    """,
        hint="Gang hver vekt med sin feature, legg sammen, og husk å legge til b.",
    )
    return


@app.cell(hide_code=True)
def _(quiz_2_2):
    quiz_block(r"**Spørsmål 2.2.** $\mathbf w$ og $\mathbf x$ er vektorer med tre tall hver. Hva er $z=\mathbf w\cdot\mathbf x+b$?", quiz_2_2)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 3. Sigmoid: fra poeng til sannsynlighet

    ### 3.1 En «klemmemaskin»

    Vi trenger en funksjon som tar en hvilken som helst poengsum og **klemmer** den inn mellom $0$ og $1$, uten å endre rekkefølgen: høyere poeng skal alltid gi høyere sannsynlighet. **Sigmoid-funksjonen** (*sigmoid*, også kalt den logistiske funksjonen) gjør akkurat det. Du møtte den i 00, del 1.5. Likning (3) i notatene:

    $$
    \sigma(z)=\frac{1}{1+e^{-z}} .
    $$

    Hvorfor havner svaret alltid mellom 0 og 1? $e^{-z}$ er alltid positiv, så nevneren $1+e^{-z}$ er alltid større enn $1$. Da er brøken alltid mindre enn $1$, og alltid større enn $0$.

    | $z$ | $-\infty\leftarrow$ stor negativ | $0$ | stor positiv $\rightarrow+\infty$ |
    |---|---|---|---|
    | $e^{-z}$ | enorm | $1$ | nesten $0$ |
    | $\sigma(z)$ | nesten $0$ | $\tfrac{1}{2}$ | nesten $1$ |

    **Hele modellen** er altså: regn poengsummen, og send den gjennom sigmoid.

    $$
    \hat y=\sigma(\mathbf w\cdot\mathbf x+b)=\frac{1}{1+e^{-(\mathbf w\cdot\mathbf x+b)}} .
    $$

    Dette er **logistisk regresjon** (*logistic regression*). Navnet er litt forvirrende, for det er en klassifiseringsmodell. «Regresjon» kommer av at den regner ut et tall, sannsynligheten.

    ### 3.2 Regneeksempel

    **Passasjer A** ($z_A=1{,}7$):

    1. $e^{-1{,}7}\approx0{,}1827$.
    2. $1+0{,}1827=1{,}1827$.
    3. $\hat y_A=1/1{,}1827\approx0{,}846$.

    **Passasjer B** ($z_B=-2{,}4$):

    1. $e^{-(-2{,}4)}=e^{2{,}4}\approx11{,}02$.
    2. $1+11{,}02=12{,}02$.
    3. $\hat y_B=1/12{,}02\approx0{,}083$.

    Modellen anslår altså $85\,\%$ sjanse for at A overlevde og $8\,\%$ for B. Med terskel $0{,}5$ sier den «overlever» om A og «overlever ikke» om B. Pass på fortegnet i steg 1: for negativ $z$ blir $-z$ positiv.
    """)
    return


@app.function(hide_code=True)
def sigmoid_passengers_figure():
    """σ(z) with passengers A (z = 1.7) and B (z = −2.4) marked, the 0.5 threshold and the asymptotes 0 and 1."""
    z = np.linspace(-7, 7, 400)
    fig = Figure(figsize=(7.6, 3.9), layout="constrained")
    ax = fig.subplots()
    ax.axhline(0, color="#c3c2b7", linewidth=1, linestyle="--")
    ax.axhline(1, color="#c3c2b7", linewidth=1, linestyle="--")
    ax.axhline(0.5, color=INK_MUTED, linewidth=1, linestyle=":")
    ax.text(-6.9, 0.53, "terskel 0,5", fontsize=9, color="#52514e")
    ax.plot(z, sigmoid(z), color=COLORS[0], label="σ(z) = 1 / (1 + e⁻ᶻ)")
    for zz, name, col, off in [(1.7, "A", COLORS[2], (0.4, -0.13)), (-2.4, "B", COLORS[1], (0.35, 0.1))]:
        p = sigmoid(zz)
        ax.plot([zz, zz], [0, p], color=col, linewidth=1, linestyle="--")
        ax.plot([zz], [p], "o", color=col, zorder=5)
        ax.annotate(f"{name}: z = {zz:.1f}, ŷ = {p:.3f}".replace(".", ","), (zz, p),
                    xytext=(zz + off[0], p + off[1]), fontsize=10, color="#52514e")
    ax.set_ylim(-0.06, 1.08)
    ax.set_xlabel("z = w·x + b   (poengsummen)")
    ax.set_ylabel("ŷ = σ(z)   (sannsynlighet)")
    ax.set_title("Sigmoid klemmer poengsummen inn mellom 0 og 1")
    ax.legend(loc="upper left", fontsize=9)
    return fig


@app.cell(hide_code=True)
def _():
    mo.vstack([
        sigmoid_passengers_figure(),
        mo.md(r"""
    *Figur 1.* Les av fra $x$-aksen til kurven og videre til $y$-aksen: poengsum inn, sannsynlighet ut. Passasjer A ligger over terskelen, B under. Legg merke til at kurven **aldri** når $0$ eller $1$ (de stiplede linjene). Den kommer bare nærmere og nærmere.
    """),
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.callout(mo.md(r"""
    **En liten skrivefeil i notatene** (Emnekart §19 nr. 1). I likning (4) på s. 6 står eksponenten som $e^{-\sum_i w_ix_i+b}$, der minustegnet ikke dekker $b$. Riktig er

    $$
    y_{\text{pred}}=\frac{1}{1+e^{-(\sum_i w_ix_i+b)}},
    $$

    altså med parentes rundt **hele** poengsummen, slik likning (2), (3) og (7) sier. Du så det samme i 00, del 1.5.
    """), kind="neutral")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 3.3 En **estimert** sannsynlighet, ikke en garantert sann en

    Tenk igjen på værappen. Sier den «70 % sjanse for regn», er det appens **anslag**. En god app treffer ofte; en dårlig app kan bomme mye. Appen kan aldri love at tallet er den «sanne» sjansen.

    Det samme gjelder $\hat y$:

    - $\hat y$ ligger **alltid** strengt mellom $0$ og $1$. Den blir aldri nøyaktig $0$ eller $1$.
    - $\hat y$ er **modellens estimerte** sannsynlighet. Hvor god den er, avhenger av hvor godt modellen er trent og hvor gode dataene er. Den er **ikke garantert** lik den sanne sannsynligheten.
    - $\hat y$ avhenger av parametrene $\mathbf w$ og $b$. Andre vekter gir andre sannsynligheter.

    ### 3.4 I numpy

    Eksamen 2025 (oppgave 10.2) viste nesten nøyaktig denne koden. Her er $\mathbf X$ en tabell med én rad per passasjer, og `np.matmul(X, w)` regner prikkproduktet for **alle radene på én gang**:
    """)
    return


@app.cell
def _():
    X = np.array([
        [0.0, 0.0, 0.3],  # passasjer A: 1. klasse, kvinne, alder 0,3
        [1.0, 1.0, 0.4],  # passasjer B: 3. klasse, mann, alder 0,4
    ])  # shape (n_samples, n_features) = (2, 3)
    w = np.array([-1.5, -2.5, -1.0])  # én vekt per feature, shape (3,)
    b = 2.0

    z = np.matmul(X, w) + b  # én poengsum per passasjer
    y_pred = 1 / (1 + np.exp(-z))  # sigmoid: én sannsynlighet per passasjer
    print("z      =", z)
    print("y_pred =", y_pred.round(3))
    return X, b, w, y_pred


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Les koden som på eksamen: `X` har shape `(2, 3)` og `w` har shape `(3,)`, så `np.matmul(X, w)` får shape `(2,)`: **én poengsum per passasjer**. Etter sigmoid inneholder `y_pred` **én estimert sannsynlighet i $(0,1)$ per passasjer**. Det er ikke klasser (0/1): de får du først når du bruker terskelen, `y_pred > 0.5`.
    """)
    return


@app.cell(hide_code=True)
def _():
    exam_trap(r"""
    «Sigmoid gir alltid 0 eller 1» og «$\hat y$ er garantert lik den sanne sannsynligheten» er begge **feil** (eksamen 2025, oppgave 1.2). Riktig er: en verdi i $(0,1)$ som kan tolkes som modellens **estimerte** sannsynlighet. Se etter ordene «alltid», «garantert» og «nøyaktig»: de er nesten alltid tegn på et galt alternativ.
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
    calc_3_1 = mo.ui.number(label=r"$\hat y_C=$")
    quiz_3_2 = mc_quiz(
        {
            "Den er modellens anslag, og den kan ta feil": r"$\hat y$ er en **estimert** sannsynlighet. Er modellen dårlig trent, eller er dataene skjeve, kan anslaget være langt unna sannheten.",
            "Passasjeren overlevde helt sikkert": r"$0{,}97$ er ikke $1$, og selv $1$ ville bare vært modellens mening. Sigmoid gir aldri nøyaktig $0$ eller $1$.",
            "Den sanne sjansen for at passasjeren overlevde, var nøyaktig 97 %": r"Ingen modell kan garantere det. $\hat y$ er et **anslag** som avhenger av vektene og dataene modellen ble trent på.",
            "Modellen har 97 % accuracy": r"Accuracy er andelen riktige klassifiseringer over mange datapunkter. $\hat y$ er sannsynligheten for **én** passasjer.",
        },
        correct="Den er modellens anslag, og den kan ta feil",
    )
    return calc_3_1, quiz_3_2


@app.cell(hide_code=True)
def _(calc_3_1):
    calc_block(
        r"**Spørsmål 3.1.** Passasjer C fra spørsmål 2.1 har $z_C=0{,}75$. Regn ut $\hat y_C=\sigma(0{,}75)$ med tre desimaler.",
        calc_3_1, 0.679, 0.003,
        r"""
    1. $e^{-0{,}75}\approx0{,}4724$.
    2. $1+0{,}4724=1{,}4724$.
    3. $\hat y_C=1/1{,}4724\approx0{,}679$.

    Over $0{,}5$, så med terskel $0{,}5$ sier modellen «overlever». Fikk du $0{,}321$? Da brukte du $e^{+0{,}75}$: husk minustegnet i $e^{-z}$.
    """,
        hint="Regn først ut e^(−0,75), legg til 1, og ta 1 delt på svaret.",
    )
    return


@app.cell(hide_code=True)
def _(quiz_3_2):
    quiz_block(r"**Spørsmål 3.2.** En ferdig trent logistisk regresjon gir $\hat y=0{,}97$ for en passasjer. Hva kan du si **sikkert**?", quiz_3_2)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 4. Hvor feil tar modellen? Fra likelihood til kryss-entropi

    Modellen er klar, men vektene var bare noe vi fant på. For å **lære** bedre vekter må vi først kunne **måle** hvor dårlig modellen gjør det. Et slikt mål kalles en **tapsfunksjon** (*loss function*), skrevet $L(y_{\text{pred}},y)$ (likn. 5). Lite tap er bra, stort tap er dårlig. Treningen går ut på å gjøre tapet så lite som mulig.

    Vi bygger tapsfunksjonen i tre små steg.

    ### 4.1 Steg 1: sannsynligheten for den **riktige** klassen

    Modellen gir $\hat y$ = sannsynligheten for **klasse 1**. Da er sannsynligheten for **klasse 0** lik $1-\hat y$. Hvor god modellen er på ett datapunkt, kan vi måle med: **hvor stor sannsynlighet ga modellen til det som faktisk skjedde?**

    - Overlevde passasjeren ($y=1$): da er svaret $\hat y$.
    - Overlevde passasjeren ikke ($y=0$): da er svaret $1-\hat y$.

    Notatene skriver begge tilfellene i én formel (likn. 6):

    $$
    \hat y^{\,y}\,(1-\hat y)^{1-y}.
    $$

    Trikset er at eksponentene virker som en **bryter**: alt opphøyd i $0$ er $1$, og alt opphøyd i $1$ er seg selv.

    | | $\hat y^{\,y}$ | $(1-\hat y)^{1-y}$ | Produkt |
    |---|---|---|---|
    | $y=1$ | $\hat y^{\,1}=\hat y$ | $(1-\hat y)^{0}=1$ | $\hat y$ |
    | $y=0$ | $\hat y^{\,0}=1$ | $(1-\hat y)^{1}=1-\hat y$ | $1-\hat y$ |

    **Med tall:** passasjer A har $\hat y_A=0{,}846$ og overlevde ($y=1$): sannsynlighet for riktig klasse $0{,}846$. Passasjer B har $\hat y_B=0{,}083$ og overlevde ikke ($y=0$): sannsynlighet for riktig klasse $1-0{,}083=0{,}917$. Begge er høye, så modellen gjør det bra på disse to.

    ### 4.2 Steg 2: mange passasjerer gir en **likelihood**

    Med mange passasjerer ganger vi sammen sannsynligheten for riktig klasse for hver av dem (som når du regner sannsynligheten for to uavhengige myntkast: $\tfrac12\cdot\tfrac12$):

    $$
    \mathcal L(\mathbf w,b)=\prod_{i=1}^{N}\bigl(\hat y^{(i)}\bigr)^{y^{(i)}}\bigl(1-\hat y^{(i)}\bigr)^{1-y^{(i)}} .
    $$

    For A og B: $0{,}846\cdot0{,}917\approx0{,}776$. Notatene kaller dette en **likelihood** (likn. 7). Jo større, jo bedre passer modellen til dataene.

    **Sannsynlighet eller likelihood?** Det er samme formel, men to forskjellige spørsmål:

    | | Hva er kjent? | Hva varierer? | Spørsmålet |
    |---|---|---|---|
    | **Sannsynlighet** (*probability*) | modellen (parametrene er satt) | dataene | «Med denne modellen, hvor sannsynlig er ulike utfall?» |
    | **Likelihood** | dataene (vi har observert dem) | modellen (parametrene) | «Med disse dataene, hvilke parametre passer best?» |

    **Myntkast-eksempel.** Du kaster en mynt 4 ganger og får krone, krone, krone, mynt. Er mynten skjev? La $p$ være sannsynligheten for krone. Dataene er gitt, så vi prøver ulike $p$:

    | $p$ | $0{,}25$ | $0{,}5$ | $0{,}75$ | $0{,}9$ |
    |---|---|---|---|---|
    | Likelihood $p^3(1-p)$ | $0{,}012$ | $0{,}063$ | $0{,}105$ | $0{,}073$ |

    $p=0{,}75$ passer best med dataene. Det er likelihood-tenkning: **dataene står fast, og vi justerer modellen**. Trening av logistisk regresjon er det samme. Vi kan ikke endre hvem som overlevde, men vi kan endre $\mathbf w$ og $b$. Notatene kaller dette *conditional maximum likelihood estimation* (s. 7).
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 4.3 Steg 3: logaritme og minustegn gir **binary cross-entropy**

    Produktet av mange tall mellom $0$ og $1$ blir fort ørlite, og produkter er tungvinte å derivere. Derfor tar vi logaritmen (00, del 2.3–2.4):

    - **Produkt blir sum:** $\ln(a\cdot b)=\ln a+\ln b$.
    - **Eksponent blir faktor:** $\ln\bigl(\hat y^{\,y}\bigr)=y\ln\hat y$.
    - **Samme beste punkt:** $\ln$ er voksende, så parametrene som gjør likelihooden størst, gjør også log-likelihooden størst.

    For ett datapunkt gir det **log-likelihood** (likn. 8–9):

    $$
    \ln\mathcal L = y\ln\hat y+(1-y)\ln(1-\hat y).
    $$

    Den vil vi gjøre **størst** mulig. Men i maskinlæring liker vi å **minimere** et tap. Så vi setter minus foran (likn. 10–11). Da får vi **binary cross-entropy** (BCE, *binær kryss-entropi*, også kalt *log loss*):

    $$
    \boxed{L(\hat y,y)=-y\ln\hat y-(1-y)\ln(1-\hat y)}
    $$

    - $y$ er fasiten ($0$ eller $1$).
    - $\hat y$ er modellens sannsynlighet for klasse 1.
    - Bare ett av leddene er «på» om gangen: for $y=1$ er tapet $-\ln\hat y$, for $y=0$ er det $-\ln(1-\hat y)$.

    Over hele treningssettet tar vi **gjennomsnittet**, og trening betyr å finne parametrene $\theta=(\mathbf w,b)$ som gjør det minst (likn. 12):

    $$
    \hat\theta=\arg\min_{\theta}\;\frac1N\sum_{i=1}^{N}L\bigl(f(\mathbf x^{(i)};\theta),\,y^{(i)}\bigr).
    $$

    ($\arg\min$ betyr «den verdien av $\theta$ som gir minst», se 00, del 6.)

    ### 4.4 Sikker og feil straffes hardt

    Tapet er $-\ln$ av sannsynligheten modellen ga det riktige svaret. Du kjenner kurven $-\ln p$ fra 00, del 2.5:

    | Sannsynlighet for riktig klasse | $0{,}99$ | $0{,}9$ | $0{,}5$ | $0{,}1$ | $0{,}01$ |
    |---|---|---|---|---|---|
    | Tap $-\ln(\cdot)$ | $0{,}01$ | $0{,}11$ | $0{,}69$ | $2{,}30$ | $4{,}61$ |

    Tenk på en elev som svarer på en quiz og må oppgi hvor sikker hun er. Svarer hun riktig og var sikker, får hun nesten ingen straff. Er hun usikker ($0{,}5$), får hun litt straff uansett. Men sier hun «99 % sikker» og tar **feil**, får hun en enorm straff. BCE oppfører seg akkurat slik.
    """)
    return


@app.function(hide_code=True)
def bce_figure():
    """BCE as a function of ŷ for y = 1 (−ln ŷ) and y = 0 (−ln(1 − ŷ)), with a 'confident and wrong' point."""
    p = np.linspace(0.005, 0.995, 400)
    fig = Figure(figsize=(7.6, 3.9), layout="constrained")
    ax = fig.subplots()
    ax.plot(p, -np.log(p), color=COLORS[0], label="fasit y = 1:  tap = −ln ŷ")
    ax.plot(p, -np.log(1 - p), color=COLORS[1], label="fasit y = 0:  tap = −ln(1 − ŷ)")
    pts = [(0.8, -np.log(0.8), COLORS[0], "y = 1, ŷ = 0,8: tap 0,22\n(ganske sikker og riktig)", (0.15, 2.5)),
           (0.95, -np.log(0.05), COLORS[1], "y = 0, ŷ = 0,95: tap 3,00\n(sikker og feil)", (0.52, 3.6))]
    for px, py, col, txt, xy in pts:
        ax.plot([px], [py], "o", color=col, zorder=5)
        ax.annotate(txt, (px, py), xytext=xy, fontsize=9, color="#52514e",
                    arrowprops=dict(arrowstyle="-", color=INK_MUTED, lw=1))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 5)
    ax.set_xlabel("ŷ = modellens sannsynlighet for klasse 1")
    ax.set_ylabel("tap L")
    ax.set_title("Binary cross-entropy: to kurver, én for hver fasit")
    ax.legend(loc="upper center", fontsize=9)
    return fig


@app.cell(hide_code=True)
def _():
    mo.vstack([
        bce_figure(),
        mo.md(r"""
    *Figur 2.* Blå kurve brukes når fasiten er $1$: tapet er nesten null når $\hat y$ er nær $1$, og skyter i været når $\hat y$ går mot $0$. Oransje kurve er speilbildet for fasit $0$. Det oransje punktet er en modell som var $95\,\%$ sikker på «overlever» om en som ikke overlevde: tapet er omtrent $13$ ganger så stort som for det blå punktet.
    """),
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 4.5 BCE i numpy

    Eksamen 2024 (oppgave 9) ba deg velge riktig numpy-kode for BCE. Her er den, brukt på passasjer A og B fra del 3.4 (`y_pred` kommer derfra):
    """)
    return


@app.cell
def _(y_pred):
    y = np.array([1, 0])  # fasit: A overlevde, B overlevde ikke

    loss = -y * np.log(y_pred) - (1 - y) * np.log(1 - y_pred)  # ett tap per passasjer
    print("tap per passasjer:", loss.round(3))
    print("gjennomsnittlig tap:", loss.mean().round(3))

    # Hva om fasiten var motsatt? Da var modellen sikker og feil på begge:
    y_flipped = 1 - y
    loss_flipped = -y_flipped * np.log(y_pred) - (1 - y_flipped) * np.log(1 - y_pred)
    print("tap med motsatt fasit:", loss_flipped.round(3))
    return (y,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    **Slik kjenner du igjen riktig BCE-kode.** Gå gjennom tre sjekkpunkter:

    1. **`y` står utenfor logaritmen, `y_pred` inni.** Fasiten er $0$ eller $1$, og $\ln 0$ finnes ikke. Kode med `np.log(y)` er alltid feil.
    2. **`y` hører sammen med `np.log(y_pred)`, og `(1-y)` med `np.log(1-y_pred)`.** «Fasit 1» passer med «sannsynlighet for 1», «fasit 0» med «sannsynlighet for 0».
    3. **Minus foran begge leddene**, så tapet blir positivt.

    | Kode | Riktig? | Hvorfor |
    |---|---|---|
    | `-y*np.log(y_pred) - (1-y)*np.log(1-y_pred)` | ✔ | Alle tre sjekkpunktene stemmer. |
    | `-y*np.log(1-y_pred) - (1-y)*np.log(y_pred)` | ✘ | Leddene er byttet: belønner feil klasse. |
    | `-y_pred*np.log(1-y) - (1-y_pred)*np.log(y)` | ✘ | `y` er inni logaritmen. |
    | `-y_pred*np.log(y) - (1-y_pred)*np.log(1-y)` | ✘ | `y` og `y_pred` har byttet plass. |

    **Et praktisk problem:** blir `y_pred` nøyaktig $0$ eller $1$ på grunn av avrunding, gir `np.log(0)` minus uendelig. Derfor «klipper» man ofte, `np.clip(y_pred, 1e-12, 1 - 1e-12)`. I prosjekt 1 brukte du en numerisk stabil variant med `np.logaddexp`, som regner det samme uten å gå veien om sigmoid.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    **Forsmak: vektet BCE.** Noen ganger er den ene klassen mye sjeldnere enn den andre, for eksempel syke pasienter. Da kan vi gi feil på den sjeldne klassen større straff med to vekter: $w_1$ for klasse $1$ og $w_0$ for klasse $0$. Regelen er den samme som i sjekkpunkt 2: **vekten for klasse 1 står på leddet med `y`**, vekten for klasse 0 på leddet med `(1-y)`:

    $$
    L=-w_1\,y\ln\hat y-w_0\,(1-y)\ln(1-\hat y).
    $$

    ```python
    loss = -w_1*y*np.log(y_pred) - w_0*(1-y)*np.log(1-y_pred)
    ```

    (Eksamen 2024, oppgave 10.) **Ikke bland vektene**: $w_0$ på $y$-leddet er feil. Hvordan man velger $w_0$ og $w_1$, lærer du i notatbok 03.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### Test deg selv (del 4)
    """)
    return


@app.cell(hide_code=True)
def _():
    calc_4_1 = mo.ui.number(label="Sannsynlighet for riktig klasse =")
    calc_4_2 = mo.ui.number(label="$L=$")
    quiz_4_3 = mc_quiz(
        {
            "Likelihood: dataene er gitt, og vi leter etter parametrene som passer best": r"Når vi trener, står dataene fast og vi endrer $\mathbf w$ og $b$. Da snakker vi om likelihood (notatene s. 7).",
            "Sannsynlighet: modellen er gitt, og vi lurer på hvilke data vi kommer til å se": r"Det er situasjonen **etter** trening, når vi bruker en ferdig modell. Under trening er det dataene som er kjent.",
            "Det er ingen forskjell; ordene betyr det samme": r"Formelen kan være den samme, men spørsmålet er forskjellig: hva holdes fast, og hva varierer? Eksamen kan spørre om nettopp det.",
            "Likelihood er alltid større enn sannsynlighet": r"Det handler ikke om størrelse. Forskjellen er **hva som er kjent** (data eller modell) og **hva som varierer**.",
        },
        correct="Likelihood: dataene er gitt, og vi leter etter parametrene som passer best",
    )
    quiz_4_4 = mc_quiz(
        {
            "Leddet med y·ln(ŷ)": r"$w_1$ hører til klasse $1$, og det er bare $y\ln\hat y$-leddet som er «på» når $y=1$.",
            "Leddet med (1 − y)·ln(1 − ŷ)": r"Det leddet er bare «på» når $y=0$, så det hører til klasse $0$ og skal ganges med $w_0$.",
            "Begge leddene": r"Da ville begge klassene få samme ekstra vekt, og ingenting var endret i forholdet mellom dem. Hver klasse har sin egen vekt.",
            "Ingen av dem; vekten ganges med ŷ inni logaritmen": r"Vekten skal **utenfor** logaritmen, foran leddet. $\ln(w\hat y)$ er noe helt annet.",
        },
        correct="Leddet med y·ln(ŷ)",
    )
    return calc_4_1, calc_4_2, quiz_4_3, quiz_4_4


@app.cell(hide_code=True)
def _(calc_4_1):
    calc_block(
        r"**Spørsmål 4.1.** Modellen gir $\hat y=0{,}3$ for en passasjer som **ikke** overlevde ($y=0$). Regn ut $\hat y^{\,y}(1-\hat y)^{1-y}$.",
        calc_4_1, 0.7, 0.005,
        r"""
    Med $y=0$: $\hat y^{\,0}=1$ og $(1-\hat y)^{1}=0{,}7$. Produktet er $0{,}7$.

    Det gir mening: modellen ga $30\,\%$ til «overlever», altså $70\,\%$ til «overlever ikke», som var det riktige. Svarte du $0{,}3$? Da tok du sannsynligheten for klasse 1, ikke for den **riktige** klassen.
    """,
        hint="Når y = 0, slås det første leddet av (blir 1).",
    )
    return


@app.cell(hide_code=True)
def _(calc_4_2):
    calc_block(
        r"**Spørsmål 4.2.** Regn ut BCE-tapet for ett datapunkt med $y=1$ og $\hat y=0{,}8$. Bruk naturlig logaritme og tre desimaler.",
        calc_4_2, 0.223, 0.003,
        r"""
    $$L=-1\cdot\ln0{,}8-(1-1)\cdot\ln(1-0{,}8)=-\ln0{,}8-0\approx0{,}223 .$$

    Bare det første leddet er «på» fordi $y=1$. Fikk du $1{,}609$? Da brukte du $-\ln(1-0{,}8)=-\ln0{,}2$, som er leddet for $y=0$.
    """,
        hint="Med y = 1 er bare leddet −ln ŷ med.",
    )
    return


@app.cell(hide_code=True)
def _(quiz_4_3):
    quiz_block(r"**Spørsmål 4.3.** Under trening av logistisk regresjon kalles $\mathcal L(\mathbf w,b\mid\mathbf x,y)$ en *likelihood*. Hvorfor ikke en *sannsynlighet*?", quiz_4_3)
    return


@app.cell(hide_code=True)
def _(quiz_4_4):
    quiz_block(r"**Spørsmål 4.4.** I vektet BCE er $w_1$ vekten for klassen med $y=1$. Hvilket ledd skal ganges med $w_1$?", quiz_4_4)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 5. Gradient descent: ned fjellet i tåke

    ### 5.1 Idéen

    Vi har et tap som avhenger av parametrene, $L(\mathbf w,b)$. Tenk på det som et **landskap**: for hver mulig kombinasjon av $\mathbf w$ og $b$ har landskapet en høyde, nemlig tapet. Vi vil finne **bunnen av dalen**.

    **Metafor (notatene s. 7).** Du står på et fjell i tett tåke, eller med bind for øynene, og skal ned. Du ser ikke dalen. Men du kan **kjenne med føttene** hvilken vei bakken heller mest nedover der du står. Så tar du et skritt den veien, kjenner etter igjen, tar et nytt skritt, og så videre til bakken er flat.

    Det er **gradient descent** (*gradient descent*, «gradient-nedstigning»):

    1. Start et sted (for logistisk regresjon: alle vekter lik $0$).
    2. Regn ut **gradienten** $\partial L/\partial\theta$: hvor bratt det er, og i hvilken retning det går **oppover** (00, del 1.6).
    3. Ta et skritt i **motsatt** retning, nedover.
    4. Gjenta.

    Hvor metaforen svikter: på et ekte fjell kan du se deg om når tåken letter. Gradient descent vet **aldri** noe om landskapet utenfor punktet der den står. Og «rommet» vi går i, har én retning per parameter. Med fire parametre går vi i et firedimensjonalt landskap (notatene kaller det **parameterrommet**).

    ### 5.2 Oppdateringsregelen

    Med symboler (likn. 13):

    $$
    \boxed{\theta_{t+1}=\theta_t-\eta\,\frac{\partial L}{\partial\theta}}
    $$

    - $\theta$ («theta») er en parameter: en vekt $w_j$ eller $b$. Regelen brukes på **hver** av dem.
    - $t$ teller stegene: $\theta_t$ er verdien nå, $\theta_{t+1}$ er verdien etter steget.
    - $\dfrac{\partial L}{\partial\theta}$ er stigningen i retning $\theta$. Positiv: tapet øker når $\theta$ øker.
    - **Minustegnet** snur retningen: gradienten peker oppover, vi vil nedover.
    - $\eta$ («eta») er **læringsraten** (*learning rate*): hvor langt skritt vi tar. Eksamen skriver den noen ganger som $\alpha$. Det er det samme.

    **Regneeksempel med én parameter.** La tapet være $L(w)=(w-3)^2$. Bunnen er i $w=3$, men det later vi som vi ikke vet. Den deriverte er $L'(w)=2(w-3)$. Vi starter i $w_0=0$ med $\eta=0{,}1$:

    | Steg $t$ | $w_t$ | $L'(w_t)=2(w_t-3)$ | $w_{t+1}=w_t-0{,}1\cdot L'(w_t)$ |
    |---|---|---|---|
    | 0 | $0$ | $-6$ | $0-0{,}1\cdot(-6)=0{,}6$ |
    | 1 | $0{,}6$ | $-4{,}8$ | $0{,}6+0{,}48=1{,}08$ |
    | 2 | $1{,}08$ | $-3{,}84$ | $1{,}08+0{,}384=1{,}464$ |

    Negativ derivert betyr at det går nedover mot høyre, så minustegnet sender oss til **høyre**, mot $3$. Og se: skrittene blir **kortere** av seg selv (0,6, så 0,48, så 0,38), fordi bakken flater ut nær bunnen. Gradienten blir mindre, og dermed steget.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 5.3 Læringsraten: lengden på skrittet

    Hvor langt skal vi gå i hvert steg? Det bestemmer $\eta$, og valget betyr mye (notatene s. 8):

    - **For liten $\eta$:** bittesmå skritt. Vi kommer riktig vei, men det tar evigheter.
    - **Passe $\eta$:** raskt ned og rolig inn mot bunnen.
    - **For stor $\eta$:** vi **skyter over** bunnen og havner på den andre siden av dalen. Da hopper vi frem og tilbake (**oscillerer**). Er $\eta$ enda større, blir hoppene større og større, og tapet eksploderer (**divergerer**).

    Figuren viser fire læringsrater, alle med start i $w=0$ og bunn i $w=3$.
    """)
    return


@app.function(hide_code=True)
def lr_figure():
    """Top row: GD paths on a lopsided bowl L(w) = (w − 3)² for w ≤ 3 and 4(w − 3)² for w > 3,
    from w = 0, for four learning rates. Bottom row: the loss per step."""
    def loss(w):
        u = w - 3
        return np.where(u <= 0, u**2, 4 * u**2)

    def grad(w):
        u = w - 3
        return np.where(u <= 0, 2 * u, 8 * u)

    etas = [(0.05, "η = 0,05: for liten"), (0.3, "η = 0,3: passe"), (0.6, "η = 0,6: oscillerer"), (0.7, "η = 0,7: divergerer")]
    fig = Figure(figsize=(11.0, 5.6), layout="constrained")
    axes = fig.subplots(2, 4)
    wgrid = np.linspace(-4, 7, 400)
    for k, (eta, title) in enumerate(etas):
        ws = [0.0]
        for _ in range(12):
            ws.append(float(ws[-1] - eta * grad(ws[-1])))
        ws = np.array(ws)
        losses = loss(ws)
        ax = axes[0, k]
        ax.plot(wgrid, loss(wgrid), color="#c3c2b7", linewidth=1.5)
        show = ws[:7]
        ax.plot(show, loss(show), "-o", color=COLORS[1], markersize=4, linewidth=1)
        ax.plot([show[0]], [loss(show[0])], "o", color=COLORS[0], markersize=7, zorder=5)
        ax.set_xlim(-4, 7)
        ax.set_ylim(0, 30)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("w")
        if k == 0:
            ax.set_ylabel("tap L(w)")
        ax2 = axes[1, k]
        ax2.plot(np.arange(len(losses)), losses, "-o", color=COLORS[7], markersize=3.5, linewidth=1.5)
        ax2.set_xlabel("steg")
        ax2.set_ylim(0, 10)
        if k == 0:
            ax2.set_ylabel("tap per steg")
    fig.suptitle("Samme tapsfunksjon, fire læringsrater (blå prikk = start, de første 6 stegene vist øverst)", fontsize=12)
    return fig


@app.cell(hide_code=True)
def _():
    mo.vstack([
        lr_figure(),
        mo.md(r"""
    *Figur 3.* Tapskurven her er en litt **skjev** skål: brattere til høyre for bunnen ($w=3$) enn til venstre (ekte tapsflater er sjelden helt symmetriske). Øverst: hvor skrittene havner. Nederst: tapet etter hvert steg, slik du ser det i en treningskurve. Med $\eta=0{,}05$ synker tapet jevnt, men sakte. Med $\eta=0{,}3$ er vi nede etter få steg. Med $\eta=0{,}6$ hopper vi fra side til side av dalen, og **tapet hopper opp og ned** fordi den ene siden er brattere enn den andre. Det er dette mønsteret du ser etter i en treningskurve. Med $\eta=0{,}7$ blir hoppene **lengre** for hver gang, og tapet eksploderer (det forsvinner ut av figuren). Hva som er «stor» $\eta$, avhenger av hvor bratt landskapet er. Det finnes ikke ett tall som alltid er riktig.
    """),
    ])
    return


@app.cell(hide_code=True)
def _():
    exam_trap(r"""
    **Treningstapet oscillerer** (går opp og ned) i stedet for å synke jevnt, og koden er riktig. Hva er den mest sannsynlige årsaken? **For høy læringsrate** (eksamen 2025, oppgave 1.3). Distraktorene var «sigmoid er ikke deriverbar» (den er det, $\sigma'=\sigma(1-\sigma)$), «dataene er perfekt lineært separerbare» (da synker tapet jevnt mot null, uten hopp) og «for mange parametre til at gradient descent kan brukes» (gradient descent brukes på nett med millioner av parametre).
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 5.4 Lokalt og globalt minimum: én dal eller mange?

    Et **minimum** er et bunnpunkt: der går det oppover i alle retninger.

    - Et **globalt minimum** (*global minimum*) er det laveste punktet i hele landskapet.
    - Et **lokalt minimum** (*local minimum*) er lavest i nabolaget, men det finnes et lavere punkt et annet sted.

    I tåke-metaforen: du står i en fjellkjede og kommer ned i en dal. Bakken er flat, så du tror du er nede. Men bak neste fjelltopp ligger en **dypere** dal du ikke vet om (notatene s. 7). Gradient descent stopper der gradienten er null, og kan derfor bli stående i et lokalt minimum.

    **Konveksitet redder oss.** En funksjon er **konveks** (*convex*) hvis den er formet som en skål uten humper. Mer presist: trekker du en rett strek mellom to punkter på grafen, ligger streken aldri under grafen. En konveks funksjon har bare **én dal**, så et minimum den finner, er også det globale (notatene Fig. 3a og 3b, og figur 4 i 00).

    | | Konveks (skål) | Ikke-konveks (fjellkjede) |
    |---|---|---|
    | Antall daler | én | kan være mange |
    | Finner gradient descent det globale minimumet? | **ja, garantert** (med passe læringsrate) | kanskje; det avhenger av startpunktet |
    | Eksempel i kurset | **tapet i logistisk regresjon** (BCE) og i lineær regresjon (MSE) | tapet i nevrale nett (notatbok 07) |

    **Tapet i logistisk regresjon er konvekst** (notatene s. 7). Derfor spiller startpunktet ingen rolle for hvor vi ender, og det går fint å starte med alle vekter lik $0$.

    Prøv det selv i landskapet under.
    """)
    return


@app.function(hide_code=True)
def landscape_data():
    """Small 1-feature data set (fixed seed) for the convex landscape: 40 points, x in [−4, 4]."""
    rng = np.random.default_rng(3)
    x = np.round(rng.uniform(-4, 4, 40), 1)
    y = (rng.random(40) < sigmoid(1.0 * x + 0.5)).astype(int)
    return x, y


@app.function(hide_code=True)
def landscape_loss(kind, w, b):
    """Loss surface over (w, b). kind 'konveks': mean BCE of σ(wx + b) on landscape_data
    (stable form ln(1 + e^z) − yz). kind 'ikke-konveks': a toy surface with two valleys in w
    (the curve from 00, figure 4) and a bowl in b. Works on arrays."""
    w = np.asarray(w, dtype=float)
    b = np.asarray(b, dtype=float)
    if kind == "konveks":
        x, y = landscape_data()
        z = w[..., None] * x + b[..., None]
        return np.mean(np.logaddexp(0.0, z) - y * z, axis=-1)
    return 0.025 * (0.25 * w**4 - 1.5 * w**2 + 0.6 * w + 4) + 0.04 * b**2


@app.function(hide_code=True)
def landscape_grad(kind, w, b):
    """Gradient (∂L/∂w, ∂L/∂b) of landscape_loss at one point."""
    if kind == "konveks":
        x, y = landscape_data()
        err = sigmoid(w * x + b) - y
        return float(np.mean(err * x)), float(np.mean(err))
    return 0.025 * (w**3 - 3 * w + 0.6), 0.08 * b


@app.function(hide_code=True)
def gd_path(kind, eta, w0, b0, steps):
    """Run `steps` gradient descent steps from (w0, b0). Stops early if the path escapes
    far away (|w| or |b| > 50). Returns arrays ws, bs (start included) and the losses."""
    ws, bs = [float(w0)], [float(b0)]
    for _ in range(steps):
        gw, gb = landscape_grad(kind, ws[-1], bs[-1])
        ws.append(ws[-1] - eta * gw)
        bs.append(bs[-1] - eta * gb)
        if abs(ws[-1]) > 50 or abs(bs[-1]) > 50:
            break
    ws, bs = np.array(ws), np.array(bs)
    return ws, bs, landscape_loss(kind, ws, bs)


@app.function(hide_code=True)
def landscape_minima(kind):
    """List of (w, b, loss, label) for the minima of a surface."""
    if kind == "konveks":
        w, b = 0.0, 0.0
        for _ in range(3000):
            gw, gb = landscape_grad(kind, w, b)
            w, b = w - 3.0 * gw, b - 3.0 * gb
        return [(w, b, float(landscape_loss(kind, w, b)), "globalt minimum")]
    roots = np.sort(np.real(np.roots([1.0, 0.0, -3.0, 0.6])))
    return [(roots[0], 0.0, float(landscape_loss(kind, roots[0], 0.0)), "globalt minimum"),
            (roots[2], 0.0, float(landscape_loss(kind, roots[2], 0.0)), "lokalt minimum")]


@app.function(hide_code=True)
def landscape_figure(kind, ws, bs, losses):
    """Left: contour map of the loss over (w, b) with the GD path. Right: loss per step."""
    lim = 4.0
    grid = np.linspace(-lim, lim, 161)
    W, B = np.meshgrid(grid, grid)
    Z = landscape_loss(kind, W, B)
    fig = Figure(figsize=(10.4, 4.8), layout="constrained")
    ax, ax2 = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.1, 1]})
    levels = np.unique(np.quantile(Z, np.linspace(0, 1, 18)))
    cs = ax.contourf(W, B, Z, levels=levels, cmap="Blues", alpha=0.6)
    ax.contour(W, B, Z, levels=levels, colors="#c3c2b7", linewidths=0.6)
    fig.colorbar(cs, ax=ax, label="tap (mørkere = høyere)", shrink=0.85, format="%.2f")
    minima = landscape_minima(kind)
    for mw, mb, _l, label in minima:
        is_global = label == "globalt minimum"
        ax.plot([mw], [mb], "*" if is_global else "o", color="#0b0b0b" if is_global else COLORS[4],
                markersize=14 if is_global else 9, zorder=6, label=label)
    inside = (np.abs(ws) <= lim) & (np.abs(bs) <= lim)
    ax.plot(ws, bs, "-", color=COLORS[1], linewidth=1.4, zorder=4)
    ax.plot(ws[inside], bs[inside], "o", color=COLORS[1], markersize=3.5, zorder=5)
    ax.plot([ws[0]], [bs[0]], "o", color=COLORS[0], markersize=9, zorder=7, label="start")
    if inside[-1]:
        ax.plot([ws[-1]], [bs[-1]], "s", color=COLORS[1], markersize=8, zorder=7, label="slutt")
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xlabel("w")
    ax.set_ylabel("b")
    ax.set_title("Tapslandskapet sett ovenfra, med banen")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=4, fontsize=8)

    steps = np.arange(len(losses))
    ax2.plot(steps, losses, "-o", color=COLORS[7], markersize=3, linewidth=1.5, label="tap")
    for mw, mb, ml, label in minima:
        ax2.axhline(ml, color="#0b0b0b" if label == "globalt minimum" else COLORS[4],
                    linewidth=1, linestyle="--", label=f"tap i {label}")
    # Show the whole curve, but cap the axis when the loss explodes (very high η).
    top = min(float(np.nanmax(losses)), max(5 * float(losses[0]), 1.0))
    ax2.set_ylim(0, top * 1.1)
    ax2.set_xlabel("steg")
    ax2.set_ylabel("tap")
    ax2.set_title("Tapet etter hvert steg (treningskurven)")
    ax2.legend(loc="upper right", fontsize=8)
    return fig


@app.cell(hide_code=True)
def _():
    landscape_kind = mo.ui.radio(
        options={
            "Konveks: logistisk regresjon (BCE)": "konveks",
            "Ikke-konveks: lekeflate med to daler": "ikke-konveks",
        },
        value="Konveks: logistisk regresjon (BCE)",
        label="**Landskap**",
    )
    landscape_eta = mo.ui.slider(
        steps=[0.1, 0.3, 1, 3, 6, 10, 15, 20, 30, 40], value=3, label="**Læringsrate** $\\eta$", show_value=True
    )
    landscape_steps = mo.ui.slider(1, 60, step=1, value=25, label="**Antall steg**", show_value=True)
    return landscape_eta, landscape_kind, landscape_steps


@app.cell(hide_code=True)
def _(landscape_kind):
    _start = {"konveks": (-3.0, -3.0), "ikke-konveks": (2.5, 2.0)}[landscape_kind.value]
    landscape_w0 = mo.ui.slider(-3.5, 3.5, step=0.5, value=_start[0], label="**Start** $w_0$", show_value=True)
    landscape_b0 = mo.ui.slider(-3.5, 3.5, step=0.5, value=_start[1], label="**Start** $b_0$", show_value=True)
    return landscape_b0, landscape_w0


@app.cell(hide_code=True)
def _(
    landscape_b0,
    landscape_eta,
    landscape_kind,
    landscape_steps,
    landscape_w0,
):
    _kind = landscape_kind.value
    _ws, _bs, _losses = gd_path(_kind, landscape_eta.value, landscape_w0.value, landscape_b0.value, landscape_steps.value)
    _minima = landscape_minima(_kind)
    _escaped = (np.abs(_ws) > 4).any() or (np.abs(_bs) > 4).any()
    _ups = int(np.sum(np.diff(_losses) > 1e-6))
    _gap = float(_losses[-1] - _minima[0][2])
    _near_local = len(_minima) > 1 and _ws[-1] > 0.2 and abs(float(_losses[-1]) - _minima[1][2]) < 0.005
    if _escaped:
        _verdict = ("**Banen hopper ut av kartet.** Skrittene er så lange at vi havner langt unna dalen. "
                    "Læringsraten er altfor høy.")
        _kind_cb = "danger"
    elif _ups > 0:
        _verdict = (f"**Tapet gikk opp igjen i {_ups} av stegene.** Banen hopper over dalen og tilbake: "
                    "dette er **oscillering**, tegnet på for høy læringsrate.")
        _kind_cb = "warn"
    elif _near_local:
        _verdict = ("**Fanget i et lokalt minimum.** Tapet har flatet ut, men den svarte stjernen til venstre er lavere. "
                    "Gradient descent kan ikke se den. Prøv et annet startpunkt.")
        _kind_cb = "warn"
    elif _gap > 0.01:
        _verdict = ("**Fortsatt på vei ned.** Tapet synker jevnt, men vi er ikke i bunnen ennå. "
                    "Ta flere steg, eller øk læringsraten litt.")
        _kind_cb = "info"
    else:
        _extra = (" Flaten er konveks, så dette er det **globale** minimumet uansett hvor du startet."
                  if _kind == "konveks" else " Her landet du i den dypeste dalen.")
        _verdict = "**Nede i bunnen.** Tapet har flatet ut." + _extra
        _kind_cb = "success"
    _info = mo.md(rf"""
    Start $(w,b)=({tex(_ws[0], 1)},\,{tex(_bs[0], 1)})$, tap ${tex(_losses[0])}$.
    Etter {len(_ws) - 1} steg: $(w,b)=({tex(_ws[-1], 2)},\,{tex(_bs[-1], 2)})$, tap ${tex(_losses[-1])}$.
    Laveste mulige tap: ${tex(_minima[0][2])}$.
    """)
    mo.vstack([
        mo.hstack([
            mo.vstack([landscape_kind, landscape_eta, landscape_steps]),
            mo.vstack([landscape_w0, landscape_b0, _info]),
        ], justify="start", gap=3),
        landscape_figure(_kind, _ws, _bs, _losses),
        mo.callout(mo.md(_verdict), kind=_kind_cb),
        mo.md(r"""
    *Figur 4.* Venstre: tapet over alle kombinasjoner av $w$ og $b$, sett ovenfra som et kart (lyst er lavt). Den oransje banen er gradient descent, fra den blå starten. Høyre: tapet etter hvert steg, slik du ser det når du trener en modell. **Prøv dette:**
    (1) Konveks flate: flytt startpunktet rundt. Havner du alltid ved stjernen?
    (2) Sett $\eta=0{,}1$: hvor langt kommer du på 25 steg?
    (3) Start i $(w_0,b_0)=(3,3)$ og sett $\eta=10$: banen sikk-sakker over dalen, og tapet hopper opp og ned. Prøv så $\eta=20$.
    (4) Ikke-konveks flate: start i $w_0=2{,}5$ og så i $w_0=-0{,}5$. Hvilken dal havner du i?
    (5) Ikke-konveks flate med $\eta=40$: hva skjer?

    Den konvekse flaten er ekte logistisk regresjon på 40 punkter med én feature $x$, så modellen er $\hat y=\sigma(wx+b)$ og har bare to parametre. Lekeflaten er laget for å ha to daler, som notatenes figur 3b. Begge flatene er så slake at de tåler læringsrater rundt $1$–$6$. Det betyr ikke at det er gode læringsrater generelt: hva som er for stort, avhenger av landskapet.
    """),
    ])
    return


@app.cell(hide_code=True)
def _():
    exam_trap(r"""
    «I hvilket tilfelle vet vi at gradient descent vil finne et globalt minimum?» Svaret er **konvekse funksjoner** (eksamen 2024, oppgave 20). «Lineær regresjon» og «nevrale nettverk» står som alternativer for å lure deg. Lineær regresjon med MSE er riktignok konveks, men spørsmålet ber om **den generelle betingelsen**. Nevrale nett er **ikke** konvekse. «Monotone funksjoner» (som bare går oppover eller bare nedover) har ofte ingen bunn i det hele tatt.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 5.5 Tapet må kunne deriveres, metrikken trenger ikke

    Gradient descent trenger gradienten. Derfor **må tapsfunksjonen være deriverbar** (notatene s. 7). Men hvorfor trener vi ikke bare direkte på **accuracy**, andelen riktige svar, når det er den vi bryr oss om?

    Fordi accuracy er en **trapp**. Flytter du en vekt litt, endres som regel ingen av klassifiseringene, og accuracy står helt stille. Stigningen er null nesten overalt. Gradient descent ville stått i ro og «kjent» at bakken er flat i alle retninger. BCE derimot endrer seg litt for hver lille justering, og forteller hele tiden hvilken vei som er bedre.

    En **metrikk** (*metric*) er et tall vi bruker til å **vurdere** modellen etterpå, og den skal gi mening for mennesker. Den trenger **ikke** være deriverbar (notatene s. 11). Accuracy, precision og recall (notatbok 03) er metrikker.
    """)
    return


@app.function(hide_code=True)
def staircase_figure():
    """Accuracy (a staircase) and mean BCE (smooth) as functions of the bias b, for a tiny data set with w = 1."""
    x = np.array([-3.0, -2.0, -1.2, -0.5, 0.3, 0.8, 1.5, 2.5])
    y = np.array([0, 0, 1, 0, 1, 0, 1, 1])
    bgrid = np.linspace(-4, 4, 801)
    p = sigmoid(x[None, :] + bgrid[:, None])
    acc = np.mean((p > 0.5) == y, axis=1)
    bce = np.mean(-y * np.log(p) - (1 - y) * np.log(1 - p), axis=1)
    fig = Figure(figsize=(9.6, 3.4), layout="constrained")
    ax1, ax2 = fig.subplots(1, 2)
    ax1.plot(bgrid, acc, color=COLORS[0])
    ax1.set_title("Accuracy: en trapp (stigning 0 nesten overalt)")
    ax1.set_xlabel("b")
    ax1.set_ylabel("accuracy")
    ax1.set_ylim(0.3, 1.0)
    ax2.plot(bgrid, bce, color=COLORS[7])
    ax2.set_title("BCE: glatt, med stigning overalt")
    ax2.set_xlabel("b")
    ax2.set_ylabel("gjennomsnittlig tap")
    return fig


@app.cell(hide_code=True)
def _():
    mo.vstack([
        staircase_figure(),
        mo.md(r"""
    *Figur 5.* Den samme lille modellen ($\hat y=\sigma(x+b)$ på 8 datapunkter), der vi bare endrer $b$. Til venstre hopper accuracy i trinn hver gang terskelen passerer et datapunkt, og er flat ellers. Til høyre endrer tapet seg jevnt, og bunnen er lett å finne med gradienten.
    """),
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 5.6 Parametre og hyperparametre

    Tilbake til fjellturen. **Hvor du står** i terrenget, er $\mathbf w$ og $b$. Det er det turen handler om å finne. **Hvor lange skritt du tar, og hvor mange**, bestemmer du selv før du går.

    - **Parametre** (*model parameters*): tallene **modellen lærer** under trening, $\mathbf w$ og $b$ (samlet $\theta$). De **er** modellen. `fit` finner dem.
    - **Hyperparametre** (*hyperparameters*): innstillingene **du velger** før trening, som styrer **læringsprosessen**, men ikke er en del av den ferdige modellen (notatene s. 8).

    | Parametre (læres) | Hyperparametre (velges av deg) |
    |---|---|
    | vektene $w_1,\dots,w_n$ | læringsraten $\eta$ |
    | bias $b$ | antall epoker (del 8) |
    | | batch size (notatbok 07) |
    | | dybden på et beslutningstre (notatbok 06) |

    Hyperparametre velges ved å prøve flere og sammenligne på **valideringsdata** (01, del 5.2), aldri på testdata.
    """)
    return


@app.cell(hide_code=True)
def _():
    exam_trap(r"""
    «Hvilken type parameter er læringsraten?» Svaret er **en hyperparameter** (eksamen 2024, oppgave 12). Distraktorene «modellparameter», «treningsparameter» og «testparameter» høres plausible ut. «Treningsparameter» er det farligste: læringsraten brukes riktignok under trening, men fagordet er hyperparameter.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### Test deg selv (del 5)
    """)
    return


@app.cell(hide_code=True)
def _():
    calc_5_1 = mo.ui.number(label="$w_1=$")
    quiz_5_2 = mc_quiz(
        {
            "Læringsraten er for høy": r"Skrittene er så lange at banen hopper over dalen og tilbake. Prøv $\eta=15$ på den konvekse flaten i figur 4. Senk læringsraten.",
            "Læringsraten er for lav": r"For lav læringsrate gir et tap som synker **jevnt, men sakte**. Den gir ikke hopp opp og ned.",
            "Tapsfunksjonen er ikke konveks": r"Ikke-konveksitet kan gi et lokalt minimum, men ikke hopp opp og ned i seg selv. BCE for logistisk regresjon er dessuten konveks, og det svinger likevel med for høy $\eta$.",
            "Modellen har for få epoker": r"For få epoker betyr at tapet ikke har rukket å flate ut. Det gjør ikke at det svinger.",
        },
        correct="Læringsraten er for høy",
    )
    quiz_5_3 = mc_quiz(
        {
            "Bias b": r"$b$ er en **parameter**: modellen lærer den under trening, akkurat som vektene. Alle de andre velger du selv før trening.",
            "Læringsraten η": r"$\eta$ velger du før trening, og den er ikke en del av den ferdige modellen. Den er en hyperparameter.",
            "Antall epoker": r"Antall runder gjennom dataene bestemmer du selv. Hyperparameter.",
            "Batch size": r"Hvor mange datapunkter som brukes per oppdatering, velger du selv (notatbok 07). Hyperparameter.",
        },
        correct="Bias b",
    )
    quiz_5_4 = mc_quiz(
        {
            "Gradient descent trenger stigningen, og accuracy er flat nesten overalt": r"Accuracy endrer seg bare i hopp, så stigningen er $0$ nesten overalt og gir ingen retning (figur 5). BCE er glatt og deriverbar.",
            "Accuracy kan bare regnes ut på testdata": r"Accuracy kan regnes ut på alle data, også treningsdata. Notatene lagrer nettopp trenings-accuracy for hver epoke (del 8).",
            "Accuracy er alltid høyere enn BCE": r"Tallene måler forskjellige ting og kan ikke sammenlignes slik. Poenget er om de kan **deriveres**.",
            "BCE gir alltid høyere accuracy enn andre tap": r"Det finnes ingen slik garanti. BCE velges fordi den er deriverbar (og konveks for logistisk regresjon) og kommer fra likelihood.",
        },
        correct="Gradient descent trenger stigningen, og accuracy er flat nesten overalt",
    )
    quiz_5_5 = mc_quiz(
        {
            "Når tapsfunksjonen er konveks": r"Konveks betyr én dal, så bunnen gradient descent finner (med passe $\eta$), er den globale.",
            "Alltid, hvis vi trener lenge nok": r"I et ikke-konvekst landskap kan banen bli stående i et lokalt minimum for alltid. Der er gradienten null, så flere steg hjelper ikke.",
            "Når læringsraten er stor nok til å hoppe over fjelltopper": r"Stor læringsrate gir oscillering og divergens. Den er ingen garanti for noe som helst.",
            "For nevrale nettverk": r"Tvert imot: tapet til nevrale nett er **ikke** konvekst, så der er det ingen garanti.",
        },
        correct="Når tapsfunksjonen er konveks",
    )
    return calc_5_1, quiz_5_2, quiz_5_3, quiz_5_4, quiz_5_5


@app.cell(hide_code=True)
def _(calc_5_1):
    calc_block(
        r"**Spørsmål 5.1.** Tapet er $L(w)=(w-3)^2$, så $L'(w)=2(w-3)$. Du står i $w_0=5$ og bruker $\eta=0{,}25$. Hvor står du etter ett steg?",
        calc_5_1, 4.0, 0.005,
        r"""
    1. Gradienten: $L'(5)=2(5-3)=4$. Positiv, så det går oppover mot høyre.
    2. Steg: $w_1=5-0{,}25\cdot4=5-1=4$.

    Vi gikk mot venstre, nedover, mot bunnen i $3$. Fikk du $6$? Da la du til gradienten i stedet for å trekke den fra, og gikk oppover.
    """,
        hint="Regn ut L'(5) først. Trekk så η ganger gradienten fra.",
    )
    return


@app.cell(hide_code=True)
def _(quiz_5_2):
    quiz_block(r"**Spørsmål 5.2.** Treningstapet ditt hopper opp og ned fra epoke til epoke i stedet for å synke jevnt. Hva bør du mistenke først?", quiz_5_2)
    return


@app.cell(hide_code=True)
def _(quiz_5_3):
    quiz_block(r"**Spørsmål 5.3.** Hvilken av disse er **ikke** en hyperparameter?", quiz_5_3)
    return


@app.cell(hide_code=True)
def _(quiz_5_4):
    quiz_block(r"**Spørsmål 5.4.** Hvorfor trener vi med BCE, og ikke direkte på accuracy?", quiz_5_4)
    return


@app.cell(hide_code=True)
def _(quiz_5_5):
    quiz_block(r"**Spørsmål 5.5.** Når er gradient descent garantert å finne det globale minimumet?", quiz_5_5)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 6. Gradienten for logistisk regresjon, steg for steg

    For å ta et steg må vi vite $\partial L/\partial w_j$ og $\partial L/\partial b$. Notatene utleder dem på s. 8–9. Vi gjør det samme, rolig.

    ### 6.1 Tre tannhjul

    Fra en vekt $w_j$ til tapet $L$ går det i tre ledd: $w_j$ påvirker poengsummen $z$, $z$ påvirker sannsynligheten $\hat y$, og $\hat y$ påvirker tapet $L$:

    $$
    w_j\;\longrightarrow\;z=\mathbf w\cdot\mathbf x+b\;\longrightarrow\;\hat y=\sigma(z)\;\longrightarrow\;L=-y\ln\hat y-(1-y)\ln(1-\hat y).
    $$

    Kjerneregelen (00, del 1.4, tannhjulene) sier at vi **ganger** de tre «utvekslingene»:

    $$
    \frac{\partial L}{\partial w_j}=\frac{\partial L}{\partial\hat y}\cdot\frac{\partial\hat y}{\partial z}\cdot\frac{\partial z}{\partial w_j}.
    $$

    Vi regner ut én om gangen.

    **Hjul 1: $\partial L/\partial\hat y$.** Bruk $(\ln u)'=1/u$ (likn. 14). Det andre leddet har $\ln(1-\hat y)$, og den indre deriverte av $1-\hat y$ er $-1$:

    $$
    \frac{\partial L}{\partial\hat y}=-\frac{y}{\hat y}+\frac{1-y}{1-\hat y}.
    $$

    Sett på felles brøkstrek (gang over og under for å få nevneren $\hat y(1-\hat y)$):

    $$
    \frac{\partial L}{\partial\hat y}=\frac{-y(1-\hat y)+(1-y)\hat y}{\hat y(1-\hat y)}=\frac{-y+y\hat y+\hat y-y\hat y}{\hat y(1-\hat y)}=\frac{\hat y-y}{\hat y(1-\hat y)}.
    $$

    **Hjul 2: $\partial\hat y/\partial z$.** Det er den deriverte av sigmoid, fra 00, del 1.5 (likn. 15):

    $$
    \frac{\partial\hat y}{\partial z}=\sigma(z)\bigl(1-\sigma(z)\bigr)=\hat y(1-\hat y).
    $$

    **Hjul 3: $\partial z/\partial w_j$.** $z=w_1x_1+\dots+w_jx_j+\dots+w_nx_n+b$. Alle ledd uten $w_j$ er konstanter og forsvinner:

    $$
    \frac{\partial z}{\partial w_j}=x_j,\qquad\frac{\partial z}{\partial b}=1.
    $$

    ### 6.2 Gang sammen, og se hva som forsvinner

    $$
    \frac{\partial L}{\partial w_j}=\frac{\hat y-y}{\cancel{\hat y(1-\hat y)}}\cdot\cancel{\hat y(1-\hat y)}\cdot x_j=\boxed{(\hat y-y)\,x_j}
    \qquad\qquad
    \frac{\partial L}{\partial b}=\boxed{\hat y-y}
    $$

    Det stygge leddet $\hat y(1-\hat y)$ står både over og under brøkstreken og forkortes bort. Dette er likning (22) og (25) i notatene.

    ### 6.3 Hva betyr det? **Feilen ganger inputen.**

    - $\hat y-y$ er **feilen**: hvor langt unna fasiten modellen var. Positiv hvis modellen var for optimistisk (sa høy sannsynlighet, men $y=0$), negativ hvis den var for pessimistisk.
    - Ganger vi med $x_j$, får hver vekt «skyld» i forhold til **hvor mye dens feature bidro**. Var $x_j=0$, bidro ikke featuren til poengsummen, og vekten endres ikke.
    - Er modellen helt riktig ($\hat y=y$), er gradienten null, og ingenting endres.

    Metafor: et lag taper en kamp. Treneren gir mest kritikk til spillerne som var mest på banen ($x_j$ stor), og mer kritikk jo større tapet var ($\hat y-y$). Den som satt på benken ($x_j=0$), får ingen kritikk.

    Med oppdateringsregelen blir ett steg for ett datapunkt:

    $$
    w_j\leftarrow w_j-\eta\,(\hat y-y)\,x_j,\qquad b\leftarrow b-\eta\,(\hat y-y).
    $$

    Med mange datapunkter tar vi **gjennomsnittet** av gradientene: $\frac{\partial L}{\partial w_j}=\frac1N\sum_i(\hat y^{(i)}-y^{(i)})\,x^{(i)}_j$. I numpy er det `X.T @ (y_pred - y) / N`. Her kontrollerer vi formelen mot en tallmessig derivert for passasjer A og B:
    """)
    return


@app.cell
def _(X, b, w, y, y_pred):
    grad_w = X.T @ (y_pred - y) / len(y)  # (ŷ − y)·x_j, i snitt over passasjerene
    grad_b = np.mean(y_pred - y)  # (ŷ − y), i snitt


    def _mean_bce(w_try, b_try):
        p = 1 / (1 + np.exp(-(X @ w_try + b_try)))
        return np.mean(-y * np.log(p) - (1 - y) * np.log(1 - p))


    # Kontroll: flytt hver parameter et ørlite stykke h og se hvor mye tapet endrer seg
    _h = 1e-6
    _numeric_w = [(_mean_bce(w + _h * e, b) - _mean_bce(w - _h * e, b)) / (2 * _h) for e in np.eye(3)]
    _numeric_b = (_mean_bce(w, b + _h) - _mean_bce(w, b - _h)) / (2 * _h)
    print("formelen (ŷ − y)·x_j :", grad_w.round(5), " for b:", round(grad_b, 5))
    print("tallmessig derivert  :", np.round(_numeric_w, 5), " for b:", round(_numeric_b, 5))
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Tallene er like. Legg merke til den første vekten (Pclass): A har $x_1=0$ og bidrar ingenting, så bare B sin feil teller.

    En **perle til eksamen**: den samme formen, «feil ganger input», dukker opp igjen for lineær regresjon med kvadratisk tap (del 7.1 og notatbok 04) og for perceptronen (notatbok 07).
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
    quiz_6_1 = mc_quiz(
        {
            "ŷ − y": r"$\partial z/\partial b=1$, så det blir bare feilen igjen: $\partial L/\partial b=\hat y-y$ (likn. 25).",
            "(ŷ − y)·x_j": r"Det er gradienten for vekten $w_j$. For $b$ er den indre deriverte $\partial z/\partial b=1$, ikke $x_j$.",
            "ŷ(1 − ŷ)": r"Det er den deriverte av sigmoid, bare ett av de tre tannhjulene. Den forkortes bort mot nevneren i $\partial L/\partial\hat y$.",
            "−y·ln ŷ − (1 − y)·ln(1 − ŷ)": r"Det er selve tapet, ikke den deriverte av det.",
        },
        correct="ŷ − y",
    )
    quiz_6_2 = mc_quiz(
        {
            "Den endres ikke, fordi x₁ = 0": r"Gradienten er $(\hat y-y)\,x_1=(\hat y-y)\cdot0=0$. Featuren bidro ikke til poengsummen, så vekten får ingen «skyld».",
            "Den blir mindre, fordi modellen tok feil": r"Modellen tok feil, men gradienten for $w_1$ er feilen **ganger** $x_1=0$. Det blir null.",
            "Den blir større, fordi y = 1": r"Andre vekter, med $x_j\neq0$, blir større her. Men for $w_1$ er $x_1=0$, så den står i ro.",
            "Det kan vi ikke vite uten læringsraten": r"Læringsraten bestemmer hvor stort steget er. Men null ganger hva som helst er null, så steget for $w_1$ er null uansett $\eta$.",
        },
        correct="Den endres ikke, fordi x₁ = 0",
    )
    return quiz_6_1, quiz_6_2


@app.cell(hide_code=True)
def _(quiz_6_1):
    quiz_block(r"**Spørsmål 6.1.** Hva er $\partial L/\partial b$ for logistisk regresjon med BCE?", quiz_6_1)
    return


@app.cell(hide_code=True)
def _(quiz_6_2):
    quiz_block(r"**Spørsmål 6.2.** En passasjer i 1. klasse ($x_1=0$) overlevde ($y=1$), men modellen ga bare $\hat y=0{,}2$. Hva skjer med vekten $w_1$ i neste gradient descent-steg (bare dette datapunktet)?", quiz_6_2)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 7. Ett gradient descent-steg for hånd

    ### 7.1 Eksamen 2024, oppgave 2 (lineær modell, kvadratisk tap)

    Denne oppgaven bruker en **lineær** modell $f(x)=wx+b$ (uten sigmoid) og tapet $L=\tfrac12\bigl(y-f(x)\bigr)^2$. Det er regresjon, som du lærer mer om i notatbok 04. Men **mekanikken** i gradient descent er nøyaktig den samme: regn prediksjonen, regn gradientene med kjerneregelen, og trekk $\eta$ ganger gradienten fra.

    **Gitt:** $w=1$, $b=0$, datapunkt $x=2$, $y=4$, læringsrate $\alpha=\eta=0{,}1$.

    **Steg 1: prediksjonen.** $f(2)=1\cdot2+0=2$.

    **Steg 2: feilen.** $y-f=4-2=2$. Modellen gjetter for lavt.

    **Steg 3: gradientene med kjerneregelen.** Ytre funksjon $\tfrac12u^2$ med $u=y-f$ gir $u$. Den indre deriverte av $y-f$ med hensyn på $f$ er $-1$. Og $\partial f/\partial w=x$, $\partial f/\partial b=1$:

    $$
    \frac{\partial L}{\partial w}=(y-f)\cdot(-1)\cdot x=-(y-f)\,x=-2\cdot2=-4,
    \qquad
    \frac{\partial L}{\partial b}=-(y-f)\cdot1=-2.
    $$

    (Halvdelen i $\tfrac12$ er der nettopp for at $2$-tallet fra derivasjonen av kvadratet skal forsvinne.)

    **Steg 4: oppdater.**

    $$
    w_{\text{ny}}=1-0{,}1\cdot(-4)=1+0{,}4=1{,}4,
    \qquad
    b_{\text{ny}}=0-0{,}1\cdot(-2)=0+0{,}2=0{,}2.
    $$

    **Kontroll:** ny prediksjon $f(2)=1{,}4\cdot2+0{,}2=3{,}0$. Nærmere $4$ enn før. Tapet gikk fra $\tfrac12\cdot2^2=2$ til $\tfrac12\cdot1^2=0{,}5$. Begge parametrene økte, fordi modellen gjettet for lavt.

    Legg merke til at $-(y-f)\,x=(f-y)\,x$: **feil ganger input**, akkurat som for logistisk regresjon.
    """)
    return


@app.cell(hide_code=True)
def _():
    exam_trap(r"""
    **Fortegnsfeil** er fellen i denne oppgaven. Alternativene på eksamen inneholdt $\partial L/\partial w=4$ og $\partial L/\partial b=2$ (mistet minustegnet fra den indre deriverte), $w=0{,}6$ og $b=-0{,}2$ (gikk **med** gradienten i stedet for mot den), og $\partial L/\partial w=-6$, $\partial L/\partial b=-3$ (regnet $f=w+b=1$ og glemte å gange med $x$). Sjekk alltid: gjetter modellen for lavt, skal parametrene som har positiv input, **øke**.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 7.2 Ett steg i logistisk regresjon

    Nå det samme med sigmoid og BCE. Vi tar ett datapunkt med to features, $\mathbf x=(1;\;0{,}5)$, der fasiten er $y=1$ (overlevde). Begge features er ulik null, så begge vektene vil endre seg. Vi starter som `fit` i notatene: $\mathbf w=(0,0)$, $b=0$. Læringsrate $\eta=0{,}5$.

    **Steg 1: poengsum og sannsynlighet.** $z=0\cdot1+0\cdot0{,}5+0=0$, så $\hat y=\sigma(0)=0{,}5$. Med alle vekter null er modellen helt usikker.

    **Steg 2: feilen.** $\hat y-y=0{,}5-1=-0{,}5$. Modellen var for pessimistisk.

    **Steg 3: gradientene, feil ganger input.**

    $$
    \frac{\partial L}{\partial w_1}=-0{,}5\cdot1=-0{,}5,\qquad
    \frac{\partial L}{\partial w_2}=-0{,}5\cdot0{,}5=-0{,}25,\qquad
    \frac{\partial L}{\partial b}=-0{,}5 .
    $$

    **Steg 4: oppdater.**

    $$
    w_1=0-0{,}5\cdot(-0{,}5)=0{,}25,\qquad
    w_2=0-0{,}5\cdot(-0{,}25)=0{,}125,\qquad
    b=0-0{,}5\cdot(-0{,}5)=0{,}25 .
    $$

    **Kontroll:** ny $z=0{,}25\cdot1+0{,}125\cdot0{,}5+0{,}25=0{,}5625$ og $\hat y=\sigma(0{,}5625)\approx0{,}637$. Tapet gikk fra $-\ln0{,}5\approx0{,}693$ til $-\ln0{,}637\approx0{,}451$. Ett steg i riktig retning. Vekten for featuren med størst verdi ($x_1=1$) endret seg mest.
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
    calc_7_1 = mo.ui.number(label=r"$w_{\text{ny}}=$")
    calc_7_2 = mo.ui.number(label=r"$w_{1,\text{ny}}=$")
    return calc_7_1, calc_7_2


@app.cell(hide_code=True)
def _(calc_7_1):
    calc_block(
        r"**Spørsmål 7.1.** Samme oppsett som eksamensoppgaven: $f(x)=wx+b$ og $L=\tfrac12(y-f)^2$. Nå er $w=0{,}5$, $b=1$, datapunktet $x=3$, $y=1$ og $\eta=0{,}05$. Hva blir $w$ etter ett steg?",
        calc_7_1, 0.275, 0.0005,
        r"""
    1. Prediksjon: $f=0{,}5\cdot3+1=2{,}5$.
    2. Feil: $y-f=1-2{,}5=-1{,}5$. Modellen gjetter for **høyt**.
    3. Gradient: $\partial L/\partial w=-(y-f)\,x=-(-1{,}5)\cdot3=4{,}5$. (Og $\partial L/\partial b=1{,}5$.)
    4. Oppdatering: $w_{\text{ny}}=0{,}5-0{,}05\cdot4{,}5=0{,}5-0{,}225=0{,}275$.

    Modellen gjettet for høyt, så $w$ ble **mindre**. Fikk du $0{,}725$? Da har du et fortegn feil.
    """,
        hint="Regn f først. Er modellen for høy eller for lav? Da vet du om w skal opp eller ned.",
    )
    return


@app.cell(hide_code=True)
def _(calc_7_2):
    calc_block(
        r"**Spørsmål 7.2.** Logistisk regresjon. En mann i 3. klasse, $\mathbf x=(1,\;1)$, overlevde **ikke** ($y=0$). Start med $\mathbf w=(0,0)$, $b=0$ og $\eta=0{,}5$. Hva blir $w_1$ etter ett steg?",
        calc_7_2, -0.25, 0.0005,
        r"""
    1. $z=0$, så $\hat y=\sigma(0)=0{,}5$.
    2. Feil: $\hat y-y=0{,}5-0=0{,}5$. Modellen var for optimistisk.
    3. Gradient: $\partial L/\partial w_1=(\hat y-y)\,x_1=0{,}5\cdot1=0{,}5$.
    4. $w_1=0-0{,}5\cdot0{,}5=-0{,}25$.

    Negativ vekt: «3. klasse trekker ned». Det samme skjer med $w_2$ og $b$.
    """,
        hint="Med alle vekter lik null er ŷ = 0,5. Feilen er ŷ − y.",
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 8. Treningsløkken i kode

    Nå setter vi alt sammen til en **læringsalgoritme** (notatene s. 9–10). Klassen under følger strukturen i notatene, med `fit` og `predict`. Det er de samme navnene som i scikit-learn, og notatene anbefaler å holde seg til dem.

    Nye ord:

    - En **epoke** (*epoch*) er én runde gjennom **alle** treningsdataene. Her bruker vi alle punktene i hvert steg, så én epoke er ett gradient descent-steg. (Med *mini-batch* er det flere steg per epoke; det kommer i notatbok 07.)
    - **Startverdier:** alle vekter og $b$ settes til $0$. Det går fint fordi tapet er konvekst (del 5.4).

    Du skrev selv en slik klasse i **prosjekt 1** (med `learning_rate=0.1` og 3000 iterasjoner for logistisk regresjon). Notatene bruker `learning_rate=0.01` og 30 epoker som eksempel. Gode verdier avhenger av dataene (del 5.3); her bruker vi `learning_rate=1.0` og 300 epoker. Les koden og kommentarene. Notatene viser akkurat denne strukturen, og eksamen kan be deg lese deler av den.
    """)
    return


@app.class_definition
class LogisticRegressionGD:
    """Logistisk regresjon trent med gradient descent (oppsettet fra notatene s. 9–10)."""

    def __init__(self, learning_rate=0.1, epochs=1000):
        self.learning_rate = learning_rate  # hyperparameter: steglengden η
        self.epochs = epochs  # hyperparameter: antall runder gjennom treningsdataene
        self.weights, self.bias = None, None  # parametre: læres i fit
        self.losses, self.train_accuracies = [], []

    def _sigmoid(self, z):
        return 1 / (1 + np.exp(-z))

    def _compute_loss(self, y, y_pred):
        y_pred = np.clip(y_pred, 1e-12, 1 - 1e-12)  # unngå log(0)
        return np.mean(-y * np.log(y_pred) - (1 - y) * np.log(1 - y_pred))  # BCE

    def compute_gradients(self, x, y, y_pred):
        error = y_pred - y  # feilen ŷ − y for hvert datapunkt
        grad_w = x.T @ error / len(y)  # snitt av (ŷ − y)·x_j for hver feature j
        grad_b = np.mean(error)  # snitt av (ŷ − y)
        return grad_w, grad_b

    def update_parameters(self, grad_w, grad_b):
        self.weights = self.weights - self.learning_rate * grad_w  # θ ← θ − η·gradient
        self.bias = self.bias - self.learning_rate * grad_b

    def fit(self, x, y):
        self.weights = np.zeros(x.shape[1])  # x.shape = (datapunkter, features)
        self.bias = 0.0
        for _ in range(self.epochs):  # gradient descent, én epoke per runde
            y_pred = self._sigmoid(x @ self.weights + self.bias)
            grad_w, grad_b = self.compute_gradients(x, y, y_pred)
            self.update_parameters(grad_w, grad_b)

            self.losses.append(self._compute_loss(y, y_pred))
            pred_to_class = [1 if _y > 0.5 else 0 for _y in y_pred]  # terskel 0,5
            self.train_accuracies.append(np.mean(y == np.array(pred_to_class)))
        return self

    def predict_proba(self, x):
        return self._sigmoid(x @ self.weights + self.bias)  # sannsynligheter i (0, 1)

    def predict(self, x):
        y_pred = self.predict_proba(x)
        return np.array([1 if _y > 0.5 else 0 for _y in y_pred])


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Dataene er den syntetiske Titanic-listen fra notatbok 01, forbehandlet slik du lærte der: fjern ID og rader med manglende verdier, gjør kjønn om til tall (mann = 1), del i trening og test, og min–maks-skaler med `fit` **bare** på treningsdata.
    """)
    return


@app.function(hide_code=True)
def make_titanic_like(n=800, seed=7):
    """Synthetic Titanic-like passenger list (fixed seed). Survival depends on sex,
    class and age roughly like in the real data; about 10 % of the ages are missing."""
    rng = np.random.default_rng(seed)
    pclass = rng.choice([1, 2, 3], size=n, p=[0.24, 0.21, 0.55])
    female = rng.random(n) < 0.35
    child = rng.random(n) < 0.08
    adult_age = rng.normal(np.select([pclass == 1, pclass == 2], [38.0, 30.0], 26.0), 11.0)
    adult_age = np.where(adult_age < 13.0, rng.uniform(13.0, 25.0, n), np.minimum(adult_age, 78.0))
    age = np.where(child, rng.uniform(0.5, 12.0, n), adult_age).round()
    logit = -0.5 + 2.6 * female - 0.95 * (pclass - 1) - 0.025 * (age - 30) + 1.6 * child
    survived = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    age_missing = np.where(rng.random(n) < 0.10, np.nan, age)
    return pd.DataFrame({
        "PassengerId": np.arange(1, n + 1),
        "Pclass": pclass,
        "Sex": np.where(female, "female", "male"),
        "Age": age_missing,
        "Embarked": rng.choice(["S", "C", "Q"], size=n, p=[0.72, 0.19, 0.09]),
        "Survived": survived,
    })


@app.cell
def _():
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import MinMaxScaler

    titanic = make_titanic_like().drop(columns=["PassengerId", "Embarked"]).dropna()
    titanic = titanic.assign(Sex=(titanic["Sex"] == "male").astype(int))  # kvinne -> 0, mann -> 1
    features = ["Pclass", "Sex", "Age"]

    X_train, X_test, y_train, y_test = train_test_split(
        titanic[features].to_numpy(float), titanic["Survived"].to_numpy(),
        test_size=0.2, random_state=0, stratify=titanic["Survived"],
    )
    scaler = MinMaxScaler().fit(X_train)  # linjalen lages av treningsdata
    X_train_s, X_test_s = scaler.transform(X_train), scaler.transform(X_test)
    print("trening:", X_train_s.shape, " test:", X_test_s.shape)
    return X_test_s, X_train_s, features, y_test, y_train


@app.cell
def _(X_test_s, X_train_s, features, y_test, y_train):
    # Training
    train_epochs = 300

    # Initialize and train the model
    log_reg = LogisticRegressionGD(learning_rate=1.0, epochs=train_epochs)
    log_reg.fit(X_train_s, y_train)

    # Make predictions
    predictions = log_reg.predict(X_test_s)

    print("lærte vekter:", dict(zip(features, log_reg.weights.round(2).tolist())), " bias:", round(float(log_reg.bias), 2))
    print("accuracy på testdata:", round(np.mean(predictions == y_test), 3))
    return (log_reg,)


@app.cell(hide_code=True)
def _(log_reg):
    _w = log_reg.weights
    mo.md(rf"""
    **Les vektene.** Alle tre er negative: $w_{{\text{{Pclass}}}}\approx{tex(_w[0], 2)}$, $w_{{\text{{Sex}}}}\approx{tex(_w[1], 2)}$ og $w_{{\text{{Age}}}}\approx{tex(_w[2], 2)}$. Høyere klassenummer, mann og høyere alder trekker alle sannsynligheten for å overleve ned, akkurat som i poengskjemaet vi fant på i del 2, og tallene er ikke langt unna de vi gjettet. Kjønn har størst vekt. Fordi alle features er skalert til $[0,1]$, kan vi sammenligne størrelsen på vektene direkte.
    """)
    return


@app.function(hide_code=True)
def training_curves_figure(losses, accuracies):
    """Loss (red) and training accuracy (blue) per epoch, like Fig. 4 in the notes."""
    epochs = np.arange(len(losses))
    fig = Figure(figsize=(7.8, 3.8), layout="constrained")
    ax = fig.subplots()
    ax.plot(epochs, losses, color=COLORS[7], label="tap (BCE)")
    ax.plot(epochs, accuracies, color=COLORS[0], label="accuracy (trening)")
    ax.set_xlabel("epoke")
    ax.set_ylabel("verdi")
    ax.set_ylim(0.45, 0.85)
    ax.set_title("Tap og accuracy under trening (merk: y-aksen starter på 0,45)")
    ax.legend(loc="center right", fontsize=9)
    return fig


@app.cell(hide_code=True)
def _(log_reg):
    mo.vstack([
        mo.md(r"""
    Notatene sier at vi **minst** bør lagre tap og accuracy for hver epoke og plotte dem (s. 10). Det gjør `fit` over, i `log_reg.losses` og `log_reg.train_accuracies`:
    """),
        training_curves_figure(log_reg.losses, log_reg.train_accuracies),
        mo.md(r"""
    *Figur 6.* Tapet (rødt) starter i $\ln2\approx0{,}69$ (alle vekter null gir $\hat y=0{,}5$ for alle) og synker, raskt først og så langsommere, til det **flater ut**. Accuracy (blått) starter på $0{,}61$: med $\hat y=0{,}5$ for alle er `0.5 > 0.5` usant, så modellen sier «overlevde ikke» om alle, og $61\,\%$ av passasjerene overlevde ikke. Så stiger accuracy i trinn og flater ut etter rundt 15 epoker. Begge kurvene har flatet ut, så modellen har lært det den kan, og vi kunne stoppet etter rundt 100–150 epoker. Hadde kurvene ikke flatet ut, trengte vi flere epoker.
    """),
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    **Slik leser du treningskurver** (notatene s. 10, Fig. 4):

    | Du ser | Det betyr | Gjør dette |
    |---|---|---|
    | Tapet synker og flater ut, accuracy stiger og flater ut | Modellen har lært ferdig | Ferdig. Du kunne stoppet der kurvene flatet ut. |
    | Tapet synker fortsatt ved siste epoke | Ikke ferdig | Flere epoker, eller litt større $\eta$ |
    | Tapet synker svært sakte, nesten som en rett linje | Læringsraten er trolig for lav | Øk $\eta$ |
    | Tapet hopper opp og ned | Læringsraten er for høy | Senk $\eta$ |

    **To ting å huske om koden:**

    - `predict` gir **klasser** (0 eller 1), fordi den bruker terskelen $0{,}5$. Sannsynlighetene får du med `predict_proba` (samme navn som i scikit-learn).
    - Tap og accuracy er her målt på **treningsdata**. De sier om modellen lærer, men ikke om den generaliserer, og ikke hva slags feil den gjør. Det trenger vi testdata, valideringsdata og bedre metrikker til (notatbok 03 og 04).

    **Fra prosjekt 1:** Dataene dine der var ikke lineært separerbare (en rett linje kunne ikke skille klassene), så modellen startet på accuracy $0{,}482$, ikke bedre enn å gjette. Med polynomfeatures av grad 3 kom du opp i $0{,}906$. Logistisk regresjon kan bare lage en **rett** grense mellom klassene i feature-rommet. Mer om det i notatbok 04.
    """)
    return


@app.cell(hide_code=True)
def _():
    where_used(r"""
    Den samme løkken, «regn prediksjon, regn tap, regn gradient, oppdater $\theta\leftarrow\theta-\eta\nabla L$», er motoren i lineær regresjon (04), nevrale nett med backpropagation (07) og deep Q-learning (10). Bare modellen og tapet byttes ut.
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
    quiz_8_1 = mc_quiz(
        {
            "Én runde der gradient descent brukes på alle treningsdataene": r"Notatene s. 9: `epochs` angir hvor mange ganger gradient descent skal brukes på **alle** treningsdataene.",
            "Ett datapunkt": r"Ett datapunkt er en *sample*. En epoke går gjennom **alle** datapunktene én gang.",
            "Hele treningen fra start til slutt": r"Hele treningen består av **mange** epoker. `epochs=300` betyr 300 runder.",
            "Én oppdatering av én enkelt vekt": r"I hvert steg oppdateres **alle** vektene samtidig. En epoke handler om hvor mye data vi har gått gjennom.",
        },
        correct="Én runde der gradient descent brukes på alle treningsdataene",
    )
    quiz_8_2 = mc_quiz(
        {
            "Tren flere epoker; modellen har ikke lært ferdig": r"Notatene s. 10: hadde kurvene ikke flatet ut, trengte vi flere epoker.",
            "Senk læringsraten; tapet oscillerer": r"Tapet synker jevnt, det hopper ikke. Da er det ikke oscillering.",
            "Stopp; modellen er ferdig trent": r"Et tap som fortsatt synker, betyr at det er mer å hente. Ferdig er når kurven har flatet ut.",
            "Bytt til accuracy som tapsfunksjon": r"Accuracy er ikke deriverbar på en nyttig måte (stigning 0 nesten overalt). Den egner seg ikke som tap.",
        },
        correct="Tren flere epoker; modellen har ikke lært ferdig",
    )
    quiz_8_3 = mc_quiz(
        {
            "Klasser, 0 eller 1, for hvert datapunkt": r"`predict` sender sannsynlighetene gjennom terskelen $0{,}5$ og gir klasser. Sannsynlighetene får du fra `predict_proba`.",
            "Sannsynligheter mellom 0 og 1": r"Det er `predict_proba` (eller `y_pred` inne i `fit`). `predict` bruker i tillegg terskelen.",
            "Poengsummene z": r"$z$ regnes ut inni metoden, men sendes gjennom sigmoid og terskel før noe returneres.",
            "Tapet for hvert datapunkt": r"`predict` vet ikke fasiten $y$, så den kan ikke regne tapet. Den brukes jo på nye data.",
        },
        correct="Klasser, 0 eller 1, for hvert datapunkt",
    )
    return quiz_8_1, quiz_8_2, quiz_8_3


@app.cell(hide_code=True)
def _(quiz_8_1):
    quiz_block(r"**Spørsmål 8.1.** Hva er en **epoke**?", quiz_8_1)
    return


@app.cell(hide_code=True)
def _(quiz_8_2):
    quiz_block(r"**Spørsmål 8.2.** Etter 30 epoker synker tapet fortsatt jevnt, og accuracy stiger fortsatt. Hva bør du gjøre?", quiz_8_2)
    return


@app.cell(hide_code=True)
def _(quiz_8_3):
    quiz_block(r"**Spørsmål 8.3.** Hva returnerer `log_reg.predict(X_test_s)` i klassen over?", quiz_8_3)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 9. Entropi og kryss-entropi

    Hvorfor heter tapet «kryss-entropi»? Notatene forklarer det på s. 13. Ideene kommer tilbake i beslutningstrær (06) og t-SNE (09), så vi tar dem kort her.

    ### 9.1 Entropi: hvor usikkert er utfallet?

    **Entropi** (*entropy*) måler hvor **overrasket** du blir i gjennomsnitt når du ser utfallet. En mynt som alltid gir krone, overrasker aldri: entropi $0$. En rettferdig mynt er så uforutsigbar som en mynt kan bli: høyest entropi. For en fordeling $p=(p_1,p_2,\dots)$ over utfallene (likn. 30):

    $$
    H(p)=-\sum_i p_i\log p_i .
    $$

    - $-\log p_i$ er «overraskelsen» ved utfall $i$: stor når $p_i$ er liten (sjeldne ting overrasker).
    - Vi vekter med $p_i$, hvor ofte utfallet skjer. Så $H$ er **gjennomsnittlig overraskelse**.

    **Med tall** (naturlig logaritme):

    - Rettferdig mynt $p=(0{,}5;\,0{,}5)$: $H=-0{,}5\ln0{,}5-0{,}5\ln0{,}5=\ln2\approx0{,}693$.
    - Skjev mynt $p=(0{,}9;\,0{,}1)$: $H=-0{,}9\ln0{,}9-0{,}1\ln0{,}1\approx0{,}095+0{,}230=0{,}325$. Mindre usikkert.

    (Med $\log_2$ blir den rettferdige mynten $1$ bit. Trær bruker $\log_2$, se notatbok 06.)

    ### 9.2 Kryss-entropi: data mot modell

    Nå har vi **to** fordelinger (likn. 31):

    - $p$ er fordelingen i **dataene**, det som faktisk skjer.
    - $q$ er fordelingen **modellen** tror på.

    $$
    H(p,q)=-\sum_i p_i\log q_i .
    $$

    Vi vekter med hvor ofte ting **faktisk** skjer ($p$), men måler overraskelsen med det modellen **trodde** ($q$). Er modellen god, er $q$ nær $p$, og $H(p,q)$ blir liten. Den minste mulige verdien er $H(p)$, når $q=p$.

    **Eksempel.** $p=(0{,}7;\,0{,}3)$ og $q=(0{,}6;\,0{,}4)$:

    $$
    H(p,q)=-0{,}7\ln0{,}6-0{,}3\ln0{,}4\approx0{,}358+0{,}275=0{,}632,
    $$

    litt mer enn $H(p)=-0{,}7\ln0{,}7-0{,}3\ln0{,}3\approx0{,}611$.

    **BCE er kryss-entropi.** For én passasjer som overlevde er «data-fordelingen» $p=(1;\,0)$ (helt sikkert overlevde) og modellens $q=(\hat y;\,1-\hat y)$. Da er

    $$
    H(p,q)=-1\cdot\ln\hat y-0\cdot\ln(1-\hat y)=-\ln\hat y,
    $$

    akkurat BCE med $y=1$. Generelt er $p=(y;\,1-y)$, og $H(p,q)$ blir $-y\ln\hat y-(1-y)\ln(1-\hat y)$. Å minimere BCE er altså å gjøre modellens fordeling så lik datafordelingen som mulig.

    ### 9.3 Flere enn to klasser

    Med $K$ klasser er fasiten en **one-hot**-vektor $\mathbf y$ (01, del 3.3), for eksempel $\mathbf y=(0,1,0)$ for klasse 2, og modellen gir en sannsynlighet per klasse, $\hat{\mathbf y}$. Tapet er (likn. 32)

    $$
    L(\hat{\mathbf y},\mathbf y)=-\sum_{i=1}^{K}y_i\log\hat y_i .
    $$

    Bare ett ledd overlever, det for den riktige klassen. Med $\hat{\mathbf y}=(0{,}2;\,0{,}7;\,0{,}1)$ og riktig klasse 2: $L=-\ln0{,}7\approx0{,}357$. Det er samme idé som før: $-\ln$ av sannsynligheten modellen ga det riktige svaret.
    """)
    return


@app.cell(hide_code=True)
def _():
    where_used(r"""
    Entropi brukes til å velge splitt i **beslutningstrær** (notatbok 06), og **t-SNE** minimerer KL-divergensen $D_{KL}(P\Vert Q)=H(P,Q)-H(P)$, «hvor mye større kryss-entropien er enn den minste mulige» (notatbok 09). Fler-klasse-tapet brukes med **softmax** i nevrale nett (notatbok 07).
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
    calc_9_1 = mo.ui.number(label="$H(p,q)=$")
    quiz_9_2 = mc_quiz(
        {
            "p er fordelingen i dataene, q er det modellen predikerer": r"Notatene s. 13: observasjonene kommer fra $p$, alltid. $q$ er hva vi tror, altså modellen. I BCE er $p=(y,1-y)$ og $q=(\hat y,1-\hat y)$.",
            "p er det modellen predikerer, q er fordelingen i dataene": r"Omvendt. Vi vekter med det som **faktisk** skjer ($p$, data), og måler overraskelsen med det modellen **trodde** ($q$). Derfor står $\log$ på $q$.",
            "Begge er modellens prediksjoner, fra to ulike epoker": r"Kryss-entropi sammenligner modellen med **dataene**, ikke med seg selv.",
            "Det spiller ingen rolle, H(p, q) = H(q, p)": r"Kryss-entropi er **ikke** symmetrisk. Bytter du om, kan svaret bli et annet, og med $p=(1,0)$ ville du fått $\ln0$, som ikke finnes.",
        },
        correct="p er fordelingen i dataene, q er det modellen predikerer",
    )
    calc_9_3 = mo.ui.number(label="$L=$")
    return calc_9_1, calc_9_3, quiz_9_2


@app.cell(hide_code=True)
def _(calc_9_1):
    calc_block(
        r"**Spørsmål 9.1.** Regn ut kryss-entropien $H(p,q)$ for $p=(0{,}5;\,0{,}5)$ og $q=(0{,}9;\,0{,}1)$, med naturlig logaritme og tre desimaler.",
        calc_9_1, 1.204, 0.003,
        r"""
    $$H(p,q)=-0{,}5\ln0{,}9-0{,}5\ln0{,}1\approx0{,}5\cdot0{,}105+0{,}5\cdot2{,}303=0{,}053+1{,}151=1{,}204 .$$

    Mye større enn $H(p)=\ln2\approx0{,}693$: modellen var nesten sikker på utfall 1, men i dataene skjer utfall 2 like ofte. Fikk du $0{,}325$? Da regnet du $H(q)$, med $q$ både foran og inni logaritmen.
    """,
        hint="Vektene foran logaritmen er p. Inni logaritmen står q.",
    )
    return


@app.cell(hide_code=True)
def _(quiz_9_2):
    quiz_block(r"**Spørsmål 9.2.** I kryss-entropien $H(p,q)=-\sum_i p_i\log q_i$, hva er $p$ og hva er $q$?", quiz_9_2)
    return


@app.cell(hide_code=True)
def _(calc_9_3):
    calc_block(
        r"**Spørsmål 9.3.** Tre klasser. Fasit $\mathbf y=(0,0,1)$, modellen gir $\hat{\mathbf y}=(0{,}5;\,0{,}3;\,0{,}2)$. Regn ut $L=-\sum_i y_i\ln\hat y_i$ med tre desimaler.",
        calc_9_3, 1.609, 0.003,
        r"""
    Bare ledd 3 har $y_i=1$: $L=-\ln0{,}2\approx1{,}609$.

    Stort tap, fordi modellen ga den riktige klassen bare $20\,\%$. Fikk du $0{,}693$? Da brukte du $\hat y_1=0{,}5$, klassen modellen trodde mest på, i stedet for den riktige.
    """,
        hint="One-hot-fasiten slår av alle ledd unntatt den riktige klassen.",
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Eksamenstrening

    Her er **alle** eksamensspørsmålene om dette temaet fra 2024 og 2025, med de ekte svaralternativene, og noen nye i samme stil. Svar som på eksamen: les alle alternativene før du velger, og se etter ord som «alltid», «garantert» og «nøyaktig».

    **Strategitips** (Emnekart §17): I 2025 ga riktig svar $+2{,}5$ og feil svar $-0{,}83$. Blind gjetting lønner seg da ikke i snitt, men kan du stryke ett alternativ med sikkerhet, lønner det seg å svare. Oppgave 2 fra 2024 var «velg ett eller flere»: der må du krysse av for **alle** riktige.
    """)
    return


@app.cell(hide_code=True)
def _():
    exam_1_options = {
        r"$\partial L/\partial b=3$": r"Du har trolig regnet $f=w+b=1$ (glemt $x$), og i tillegg mistet minustegnet.",
        r"$\partial L/\partial w=2$": r"$2$ er **feilen** $y-f$, ikke gradienten. Den skal ganges med $-1$ (indre derivert) og med $x=2$.",
        r"$\partial L/\partial w=-6$": r"Du har regnet $f=w+b=1$ i stedet for $f=wx+b=2$. Da blir feilen $3$ og gradienten $-3\cdot2=-6$.",
        r"$\partial L/\partial b=-3$": r"Samme feil: $f$ er regnet som $1$. Riktig er $f=1\cdot2+0=2$, så $y-f=2$.",
        r"$\partial L/\partial b=2$": r"Riktig størrelse, feil fortegn. Den indre deriverte av $(y-f)$ med hensyn på $f$ er $-1$.",
        r"$\partial L/\partial b=-2$": r"$\partial L/\partial b=-(y-f)=-2$.",
        r"$\partial L/\partial w=4$": r"Riktig størrelse, feil fortegn. Modellen gjetter for lavt, så tapet **synker** når $w$ øker: gradienten må være negativ.",
        r"$\partial L/\partial w=-4$": r"$\partial L/\partial w=-(y-f)\,x=-2\cdot2=-4$.",
    }
    exam_1_correct = {r"$\partial L/\partial b=-2$", r"$\partial L/\partial w=-4$"}
    exam_1 = multi_quiz(exam_1_options)
    exam_2_options = {
        r"$w=1{,}4$": r"$w=1-0{,}1\cdot(-4)=1{,}4$.",
        r"$b=-0{,}2$": r"Du har lagt til gradienten ($b+\alpha\cdot(-2)$) i stedet for å trekke den fra. Da går du **oppover** i tapslandskapet.",
        r"$b=0{,}2$": r"$b=0-0{,}1\cdot(-2)=0{,}2$.",
        r"$w=0{,}6$": r"Du har gått **med** gradienten: $1+0{,}1\cdot(-4)=0{,}6$. Oppdateringsregelen har minus: $w-\alpha\,\partial L/\partial w$.",
    }
    exam_2_correct = {r"$w=1{,}4$", r"$b=0{,}2$"}
    exam_2 = multi_quiz(exam_2_options)
    return (
        exam_1,
        exam_1_correct,
        exam_1_options,
        exam_2,
        exam_2_correct,
        exam_2_options,
    )


@app.cell(hide_code=True)
def _(exam_1, exam_1_correct, exam_1_options):
    multi_block(
        r"""**E1.** *(Eksamen 2024, oppgave 2a)* Du har en lineær modell $f(x)=wx+b$, som skal brukes til å predikere $y$-verdier basert på input $x$. Modellen trenes ved hjelp av gradient descent for å minimere en tapsfunksjon $\mathcal L$, og oppdateringsregelen for modellparametrene er $\theta\leftarrow\theta-\alpha\frac{\partial\mathcal L}{\partial\theta}$. Du bruker tapsfunksjonen MSE $\mathcal L=\frac12\bigl(y-f(x)\bigr)^2$. Du starter med verdiene $w,b=1,0$.

    Beregn gradientene $\frac{\partial\mathcal L}{\partial w}$ og $\frac{\partial\mathcal L}{\partial b}$ for datapunktet $x=2,\;y=4$.""",
        exam_1, exam_1_options, exam_1_correct,
        r"""
    1. $f(2)=1\cdot2+0=2$, feil $y-f=2$.
    2. Kjerneregelen: $\frac{\partial\mathcal L}{\partial f}=(y-f)\cdot(-1)$, $\frac{\partial f}{\partial w}=x$, $\frac{\partial f}{\partial b}=1$.
    3. $\frac{\partial\mathcal L}{\partial w}=-(y-f)\,x=-4$ og $\frac{\partial\mathcal L}{\partial b}=-(y-f)=-2$.

    Hele utregningen står i del 7.1.
    """,
    )
    return


@app.cell(hide_code=True)
def _(exam_2, exam_2_correct, exam_2_options):
    multi_block(
        r"**E2.** *(Eksamen 2024, oppgave 2b)* Bruk læringsraten $\alpha=0{,}1$ og beregn de oppdaterte verdiene av modellparametrene.",
        exam_2, exam_2_options, exam_2_correct,
        r"""
    $$w=1-0{,}1\cdot(-4)=1{,}4,\qquad b=0-0{,}1\cdot(-2)=0{,}2 .$$

    Kontroll: $f(2)=1{,}4\cdot2+0{,}2=3$, nærmere $y=4$ enn før. Begge parametrene skal opp, fordi modellen gjettet for lavt.
    """,
    )
    return


@app.cell(hide_code=True)
def _():
    exam_3 = mc_quiz(
        {
            "-y*np.log(1-y_pred) - (1-y)*np.log(y_pred)": r"Leddene er byttet. Med $y=1$ blir tapet $-\ln(1-\hat y)$, som er **lite** når $\hat y$ er nær $0$. Modellen belønnes for å ta feil.",
            "-y_pred*np.log(1-y) - (1-y_pred)*np.log(y)": r"`y` er inni logaritmen. Fasiten er $0$ eller $1$, så du får $\ln 0$, som ikke finnes. Fasiten står **utenfor**, sannsynligheten **inni**.",
            "-y*np.log(y_pred) - (1-y)*np.log(1-y_pred)": r"`y` utenfor, `y_pred` inni, `y` sammen med `log(y_pred)` og `(1-y)` med `log(1-y_pred)`. Dette er $-y\ln\hat y-(1-y)\ln(1-\hat y)$.",
            "-y_pred*np.log(y) - (1-y_pred)*np.log(1-y)": r"`y` og `y_pred` har byttet plass. Igjen havner fasiten inni logaritmen.",
        },
        correct="-y*np.log(y_pred) - (1-y)*np.log(1-y_pred)",
    )
    exam_4 = mc_quiz(
        {
            "En testparameter": r"Testdata brukes bare til den endelige målingen. Ingenting skal «stilles inn» på testdata.",
            "En modellparameter": r"Modellparametrene er $\mathbf w$ og $b$, som læres under trening. Læringsraten er ikke en del av den ferdige modellen.",
            "En treningsparameter": r"Læringsraten brukes riktignok under trening, men det er ikke fagordet. Notatene s. 8: parametre som definerer læringsprosessen, men ikke modellen, heter **hyperparametre**.",
            "En hyperparameter": r"Notatene s. 8: læringsraten er en hyperparameter. Den definerer læringsprosessen, ikke modellen, og velges av deg.",
        },
        correct="En hyperparameter",
    )
    exam_5 = mc_quiz(
        {
            "Lineær regresjon": r"Tapet i lineær regresjon (MSE) er riktignok konvekst. Men spørsmålet ber om **den generelle betingelsen**, og det er konveksitet. Velg det mest presise svaret.",
            "Konvekse funksjoner": r"En konveks funksjon har bare én dal, så et minimum gradient descent finner (med passe læringsrate), er det globale.",
            "Nevrale nettverk": r"Tapet i nevrale nett er **ikke** konvekst og har mange lokale minima. Der er det ingen garanti.",
            "Monotone funksjoner": r"En monoton funksjon går bare én vei (opp eller ned). Den har ofte ikke noe minimum å finne i det hele tatt; gradient descent bare fortsetter å gå.",
        },
        correct="Konvekse funksjoner",
    )
    exam_6 = mc_quiz(
        {
            "Outputen er alltid nøyaktig 0 eller 1": r"Sigmoid gir aldri nøyaktig $0$ eller $1$, bare tall mellom. Klasser (0/1) får du først når du bruker en terskel.",
            "Outputen er garantert å være lik den sanne sannsynligheten for hendelsen": r"«Garantert» er feil. $\hat y$ er et **anslag**, og hvor godt det treffer, avhenger av modellen og dataene.",
            "Outputen er en verdi i intervallet (0,1) og kan tolkes som modellens estimerte sannsynlighet": r"Sigmoid klemmer $z$ inn i $(0,1)$, og verdien er modellens **estimerte** sannsynlighet for klasse 1.",
            "Outputen avhenger ikke av modellparametrene w og b etter trening": r"$\hat y=\sigma(\mathbf w^T\mathbf x+b)$. Bytter du $\mathbf w$ eller $b$, endres $\hat y$. Etter trening er de bare faste tall, men $\hat y$ avhenger fortsatt av dem.",
        },
        correct="Outputen er en verdi i intervallet (0,1) og kan tolkes som modellens estimerte sannsynlighet",
    )
    exam_7 = mc_quiz(
        {
            "Modellen inneholder for mange parametere til at gradient descent kan brukes": r"Gradient descent brukes på nevrale nett med millioner av parametre. Antall parametre gir ikke oscillering.",
            "Datasettet er perfekt lineært separerbart": r"Da kan modellen skille klassene perfekt, og tapet synker **jevnt** mot null mens vektene vokser. Ingen hopp.",
            "Sigmoid-funksjonen σ(z) er ikke deriverbar": r"Sigmoid er deriverbar overalt: $\sigma'(z)=\sigma(z)(1-\sigma(z))$ (00, del 1.5).",
            "Læringsraten er for høy": r"For lange skritt gjør at banen hopper over dalen og tilbake, og tapet går opp og ned (figur 3 og 4).",
        },
        correct="Læringsraten er for høy",
    )
    exam_8 = mc_quiz(
        {
            "For hvert sample får vi score som kan anta hvilken som helst reell verdi": r"Det beskriver `z`, poengsummen **før** sigmoid. `y_pred` er `z` sendt gjennom sigmoid.",
            "Logaritmen av de predikerte sannsynlighetene for hvert sample": r"Det er ingen logaritme i koden. Logaritmen kommer først i tapsfunksjonen.",
            "Predikerte sannsynligheter i intervallet (0, 1) for hvert sample": r"`np.matmul(X, w)` gir én poengsum per sample (shape `(n_samples,)`), og `1/(1+np.exp(-z))` er sigmoid. Resultatet er én sannsynlighet i $(0,1)$ per sample.",
            "Klasse-labels 0 eller 1 for hvert sample": r"Det krever en terskel, for eksempel `y_pred > 0.5`. Den står ikke i koden.",
        },
        correct="Predikerte sannsynligheter i intervallet (0, 1) for hvert sample",
    )
    return exam_3, exam_4, exam_5, exam_6, exam_7, exam_8


@app.cell(hide_code=True)
def _(exam_3):
    quiz_block(r"**E3.** *(Eksamen 2024, oppgave 9)* Hvilken av disse representerer en korrekt implementasjon av binary cross entropy loss?", exam_3)
    return


@app.cell(hide_code=True)
def _(exam_4):
    quiz_block(r"**E4.** *(Eksamen 2024, oppgave 12)* Hvilken type parameter er læringsraten?", exam_4)
    return


@app.cell(hide_code=True)
def _(exam_5):
    quiz_block(r"**E5.** *(Eksamen 2024, oppgave 20)* I hvilket tilfelle vet vi at gradient descent vil finne et globalt minimum?", exam_5)
    return


@app.cell(hide_code=True)
def _(exam_6):
    quiz_block(
        r"""**E6.** *(Eksamen 2025, oppgave 1.2)* Du har en **logistisk regresjonsmodell** som produserer prediksjoner ved hjelp av $\hat y=\sigma(\mathbf w^T\mathbf x+b)$, der sigmoid-funksjonen er definert som $\sigma(z)=\frac{1}{1+e^{-z}}$.

    Hvilket utsagn beskriver **korrekt hva output** $\hat y$ er?""",
        exam_6,
    )
    return


@app.cell(hide_code=True)
def _(exam_7):
    quiz_block(
        r"**E7.** *(Eksamen 2025, oppgave 1.3)* Under trening av en **logistisk regresjonsmodell** med **gradient descent** begynner **trenings-losset** å oscillere i stedet for å **minke jevnt**. Anta at implementasjonen er korrekt. Hva er den **mest sannsynlige** årsaken?",
        exam_7,
    )
    return


@app.cell(hide_code=True)
def _(exam_8):
    quiz_block(
        r"""**E8.** *(Eksamen 2025, oppgave 10.2)*

    ```python
    import numpy as np
    z = np.matmul(X, w)
    y_pred = 1 / (1 + np.exp(-z))
    ```

    Anta `X` er et 2D NumPy-array med shape `(n_samples, n_features)` og `w` er et 1D-array med shape `(n_features,)`. Hva inneholder `y_pred` etter at du har kjørt koden over?""",
        exam_8,
    )
    return


@app.cell(hide_code=True)
def _():
    exam_9 = mo.ui.number(label=r"$\hat y=$")
    exam_10 = mo.ui.number(label="$L=$")
    exam_11 = mo.ui.number(label=r"$w_{2,\text{ny}}=$")
    return exam_10, exam_11, exam_9


@app.cell(hide_code=True)
def _(exam_9):
    calc_block(
        r"**E9.** *(Ny)* En logistisk regresjonsmodell har $\mathbf w=(0{,}8;\,-1{,}5)$ og $b=0{,}2$. Regn ut $\hat y$ for $\mathbf x=(2;\,1)$ med tre desimaler.",
        exam_9, 0.574, 0.003,
        r"""
    1. $z=0{,}8\cdot2+(-1{,}5)\cdot1+0{,}2=1{,}6-1{,}5+0{,}2=0{,}3$.
    2. $e^{-0{,}3}\approx0{,}741$.
    3. $\hat y=1/(1+0{,}741)=1/1{,}741\approx0{,}574$.

    Fikk du $0{,}525$? Da glemte du $b$ ($z=0{,}1$). Fikk du $0{,}426$? Da brukte du $e^{+0{,}3}$.
    """,
        hint="Regn først z = w·x + b, og så σ(z).",
    )
    return


@app.cell(hide_code=True)
def _(exam_10):
    calc_block(
        r"**E10.** *(Ny)* En passasjer overlevde **ikke** ($y=0$), men modellen ga $\hat y=0{,}8$. Regn ut BCE-tapet $L=-y\ln\hat y-(1-y)\ln(1-\hat y)$ med tre desimaler.",
        exam_10, 1.609, 0.003,
        r"""
    Med $y=0$ er bare det andre leddet med:

    $$L=-0\cdot\ln0{,}8-1\cdot\ln(1-0{,}8)=-\ln0{,}2\approx1{,}609 .$$

    Modellen var ganske sikker på feil svar, så tapet er stort. Fikk du $0{,}223$? Da brukte du $-\ln0{,}8$, som er tapet hvis passasjeren **hadde** overlevd.
    """,
        hint="Når y = 0 er det leddet med ln(1 − ŷ) som teller.",
    )
    return


@app.cell(hide_code=True)
def _(exam_11):
    calc_block(
        r"**E11.** *(Ny)* Logistisk regresjon med BCE. Ett datapunkt $\mathbf x=(1;\,2)$ med $y=0$. Nå er $\mathbf w=(0{,}5;\,-0{,}25)$, $b=0$ og $\eta=0{,}1$. Gjør ett gradient descent-steg. Hva blir $w_2$?",
        exam_11, -0.35, 0.0005,
        r"""
    1. $z=0{,}5\cdot1+(-0{,}25)\cdot2+0=0$, så $\hat y=\sigma(0)=0{,}5$.
    2. Feil: $\hat y-y=0{,}5-0=0{,}5$.
    3. Gradient: $\partial L/\partial w_2=(\hat y-y)\,x_2=0{,}5\cdot2=1$.
    4. $w_2=-0{,}25-0{,}1\cdot1=-0{,}35$.

    (Til sammenligning: $w_1=0{,}5-0{,}1\cdot0{,}5=0{,}45$ og $b=0-0{,}1\cdot0{,}5=-0{,}05$.) Fikk du $-0{,}15$? Da la du til gradienten.
    """,
        hint="Gradienten for w₂ er feilen (ŷ − y) ganger x₂.",
    )
    return


@app.function(hide_code=True)
def four_curves_figure():
    """Four training-loss curves A–D: smooth and flattening, slow and not flattened, oscillating, flat."""
    t = np.arange(60)
    rng = np.random.default_rng(1)
    curves = {
        "A": 0.35 + 0.35 * np.exp(-t / 8),
        "B": 0.70 - 0.0045 * t,
        "C": 0.42 + 0.28 * np.exp(-t / 25) + 0.11 * np.cos(np.pi * t) * (0.6 + 0.4 * rng.random(60)),
        "D": 0.693 + 0.002 * rng.standard_normal(60),
    }
    fig = Figure(figsize=(10.4, 2.8), layout="constrained")
    axes = fig.subplots(1, 4, sharey=True)
    for ax, (name, c) in zip(axes, curves.items()):
        ax.plot(t, c, color=COLORS[7], linewidth=1.5)
        ax.set_title(f"Kurve {name}")
        ax.set_xlabel("epoke")
        ax.set_ylim(0.2, 0.85)
    axes[0].set_ylabel("treningstap")
    return fig


@app.cell(hide_code=True)
def _():
    exam_12 = mc_quiz(
        {
            "Kurve A": r"A synker raskt og flater så ut. Det er en vellykket trening, som i figur 6.",
            "Kurve B": r"B synker jevnt, men sakte, og har ikke flatet ut. Det tyder på for **lav** læringsrate eller for få epoker, ikke for høy.",
            "Kurve C": r"C hopper opp og ned fra epoke til epoke: tapet **oscillerer**. Det er kjennetegnet på for høy læringsrate (eksamen 2025, oppgave 1.3).",
            "Kurve D": r"D står stille rundt $\ln2\approx0{,}69$: modellen lærer ingenting. Det kan skyldes at læringsraten er nesten null, men den er i hvert fall ikke for høy.",
        },
        correct="Kurve C",
    )
    exam_13 = mc_quiz(
        {
            "Vekten w₂ i en logistisk regresjon": r"Vektene læres av `fit` og er en del av den ferdige modellen. De er modellparametre.",
            "Antall epoker": r"Antall epoker velger du selv før trening. Hyperparameter.",
            "Læringsraten η": r"Hyperparameter (eksamen 2024, oppgave 12).",
            "Klassifiseringsterskelen 0,5 som brukes i predict": r"Terskelen er noe **du** velger (notatbok 03), den læres ikke av gradient descent. Den er ikke en modellparameter.",
        },
        correct="Vekten w₂ i en logistisk regresjon",
    )
    exam_14 = mc_quiz(
        {
            "Logaritmen gjør produktet til en sum og flytter ikke maksimumspunktet": r"$\ln$ er voksende, så de samme parametrene gir maksimum. Og en sum er mye enklere å derivere (og regne på) enn et produkt av mange små tall.",
            "Logaritmen gjør at tapet alltid blir 0 i minimum": r"BCE er sjelden $0$ i minimum. Det krever at modellen er 100 % sikker og riktig på alle punktene.",
            "Logaritmen gjør sigmoid deriverbar": r"Sigmoid er deriverbar fra før: $\sigma'=\sigma(1-\sigma)$.",
            "Logaritmen gjør likelihooden til en sannsynlighet": r"Logaritmen endrer ikke hva størrelsen betyr. Log-likelihood er fortsatt en funksjon av parametrene med dataene gitt.",
        },
        correct="Logaritmen gjør produktet til en sum og flytter ikke maksimumspunktet",
    )
    return exam_12, exam_13, exam_14


@app.cell(hide_code=True)
def _(exam_12):
    mo.vstack([
        mo.md(r"**E12.** *(Ny)* Figuren viser treningstapet for fire forskjellige treninger av den samme logistiske regresjonsmodellen. Implementasjonen er korrekt. Hvilken kurve tyder på at **læringsraten er for høy**?"),
        four_curves_figure(),
        mo.md(r"*Figur 7.* Fire treningskurver. Se på formen, ikke bare nivået."),
        exam_12,
        quiz_feedback(exam_12),
    ])
    return


@app.cell(hide_code=True)
def _(exam_13):
    quiz_block(r"**E13.** *(Ny)* Hvilken av disse er en **modellparameter** (ikke en hyperparameter)?", exam_13)
    return


@app.cell(hide_code=True)
def _(exam_14):
    quiz_block(r"**E14.** *(Ny)* Hvorfor tar vi logaritmen av likelihooden før vi optimerer?", exam_14)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Det viktigste å huske

    - **Modellen:** poengsum $z=\mathbf w\cdot\mathbf x+b$ (ett tall), og $\hat y=\sigma(z)=1/(1+e^{-z})$. $\hat y$ ligger i $(0,1)$ og er modellens **estimerte** sannsynlighet for klasse 1, aldri nøyaktig 0 eller 1, og ikke garantert lik den sanne. Klasser får du med terskelen $0{,}5$.
    - **Tapet:** $\hat y^{\,y}(1-\hat y)^{1-y}$ er sannsynligheten for den riktige klassen. Ganget over datapunktene er det en **likelihood** (data gitt, parametre varierer). $-\ln$ gir **BCE**: $L=-y\ln\hat y-(1-y)\ln(1-\hat y)$. Sikker og feil straffes hardt.
    - **I numpy:** `-y*np.log(y_pred) - (1-y)*np.log(1-y_pred)`. `y` utenfor logaritmen, `y_pred` inni. Vektet: $w_1$ på `y`-leddet, $w_0$ på `(1-y)`-leddet.
    - **Gradient descent:** $\theta\leftarrow\theta-\eta\,\partial L/\partial\theta$. Gradienten peker oppover, minus sender oss nedover. For liten $\eta$: sakte. For stor $\eta$: **oscillerer** eller divergerer.
    - **Konveks** tap = én dal, så gradient descent finner det **globale** minimumet. BCE for logistisk regresjon er konveks; nevrale nett er det ikke.
    - **Gradienten:** $\partial L/\partial w_j=(\hat y-y)\,x_j$ og $\partial L/\partial b=\hat y-y$: **feil ganger input**. Utledes med kjerneregelen; $\hat y(1-\hat y)$ forkortes bort.
    - **Ett steg for hånd (E24 Q2):** prediksjon, feil, gradient (pass på fortegnet), $\theta-\eta\cdot$gradient. $w=1{,}4$ og $b=0{,}2$.
    - **Parametre** ($\mathbf w$, $b$) læres. **Hyperparametre** ($\eta$, epoker, batch size, tredybde) velges av deg. Tapet må være deriverbart, en metrikk trenger ikke.
    - **Treningskurver:** tap ned og flatt, accuracy opp og flatt = ferdig. Synker fortsatt = flere epoker. Hopper = for høy $\eta$.
    - **Entropi** $H(p)=-\sum p_i\log p_i$, **kryss-entropi** $H(p,q)=-\sum p_i\log q_i$ med $p$ = data og $q$ = modell. BCE er $H(p,q)$. Flere klasser: $-\sum y_i\log\hat y_i$.

    ## Sjekkliste (Emnekart §4)

    Kryss av når du klarer punktet uten å se på eksemplene:

    - [ ] Jeg kan regne ut $z=\mathbf w\cdot\mathbf x+b$ og $\sigma(z)$ for gitte tall, og tolke $\hat y$ som estimert sannsynlighet i $(0,1)$, ikke garantert sann (del 2–3, spørsmål 2.1, 3.1, 3.2, E6, E8, E9).
    - [ ] Jeg kan forklare hvorfor $\hat y^{\,y}(1-\hat y)^{1-y}$ er sannsynligheten for riktig klasse, og hvordan $-\ln$ av likelihood gir BCE (del 4.1–4.3, spørsmål 4.1, 4.2, E10, E14).
    - [ ] Jeg kan skrive BCE og vektet BCE i numpy (del 4.5, spørsmål 4.4, E3).
    - [ ] Jeg kan utlede $\partial L/\partial w_j=(\hat y-y)\,x_j$ og $\partial L/\partial b=\hat y-y$ med kjerneregelen (del 6, spørsmål 6.1, 6.2).
    - [ ] Jeg kan gjøre ett gradient descent-steg for $f=wx+b$ med $L=\tfrac12(y-f)^2$ (del 7.1, spørsmål 7.1, E1, E2), og for logistisk regresjon (del 7.2, spørsmål 7.2, E11).
    - [ ] Jeg kan skille parametre fra hyperparametre (del 5.6, spørsmål 5.3, E4, E13).
    - [ ] Jeg kan forklare hva for høy og for lav læringsrate gjør, og kjenne igjen oscillerende tap (del 5.3, figur 3–4, spørsmål 5.1, 5.2, E7, E12).
    - [ ] Jeg vet at gradient descent bare garanterer globalt minimum for konvekse funksjoner, og at tapet i logistisk regresjon er konvekst (del 5.4, figur 4, spørsmål 5.5, E5).
    - [ ] Jeg kan skille lokalt og globalt minimum, og si hvorfor tapet må være deriverbart mens en metrikk ikke trenger å være det (del 5.4–5.5, figur 5, spørsmål 5.4).
    - [ ] Jeg kan lese treningsløkken (nuller som start, `fit`/`predict`, epoker, terskel 0,5) og tolke tap- og accuracy-kurver (del 8, figur 6, spørsmål 8.1–8.3, E12).
    - [ ] Jeg kan regne $H(p)$ og $H(p,q)$ for små fordelinger og vet at $p$ er data og $q$ er modell (del 9, spørsmål 9.1–9.3).
    - [ ] Jeg kan forklare forskjellen på sannsynlighet (modell gitt) og likelihood (data gitt) (del 4.2, spørsmål 4.3).

    ## Neste steg

    Gå videre til **`03_evaluering_og_ubalanserte_data.py`** (Emnekart §5). Der lærer du å vurdere modellen du nettopp trente på en bedre måte enn accuracy: forvirringsmatrise, precision og recall, ROC-kurver og andre terskler enn $0{,}5$, og hvordan **vektet BCE** og resampling hjelper når den ene klassen er sjelden. Gradient descent-løkken kommer tilbake i **04** (lineær regresjon og overtilpasning), **07** (nevrale nett og backpropagation) og **10** (deep Q-learning). Entropi kommer tilbake i **06** (beslutningstrær) og kryss-entropi som KL-divergens i **09** (t-SNE).
    """)
    return


if __name__ == "__main__":
    app.run()
