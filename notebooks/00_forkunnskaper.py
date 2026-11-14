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
    # 00 Forkunnskaper: matematikken du trenger i maskinlæring

    Forelesningsnotatene i TDT4172 forklarer ikke matematikken de bygger på. De antar at du kan den fra før. Denne notatboken er **påkjøringsrampen**: her går vi rolig gjennom akkurat den matematikken notatene bruker, og ikke noe mer. For hvert tema får du vite **hvor i kurset det dukker opp**, så du vet hvorfor du lærer det.

    **Hva lærer du her?**

    - Hva den deriverte er (hvor bratt en bakke er), regnereglene for potenser, $e^x$ og $\ln x$, og kjerneregelen.
    - Å derivere sigmoid-funksjonen, og hva en gradient er (en pil som peker oppover bakken).
    - Hva en logaritme betyr, forskjellen på $\ln$ og $\log_2$, og hvorfor maskinlæring bruker logaritmen av sannsynligheter.
    - Sannsynlighet som andel, betinget sannsynlighet $P(A\mid B)$ fra en telletabell, simultan sannsynlighet og uavhengighet.
    - Vektorer, prikkprodukt, matrisemultiplikasjon og dimensjonssjekk $(m\times n)(n\times p)$.
    - Gjennomsnitt, varians, standardavvik, normalfordeling, kovarians og persentiler.
    - Å lese notasjonen i notatene: $\sum$, $\prod$, $\arg\min$, mengder og fakultet $n!$.
    - Å lese enkel Python-kode med numpy, pandas og scikit-learn.

    | | |
    |---|---|
    | **Emnekart** | §2 «Forkunnskaper notatene forutsetter» (hele tabellen), med et kort blikk på §1 «Det store bildet». |
    | **Notatene** | s. 5–9 (sigmoid, logaritme, regneregler for derivasjon), s. 14 (sannsynlighet og mengder), s. 37–38 (dimensjonssjekk), s. 47–48 (kovarians), s. 54 (persentil), s. 70 (Shapley-notasjon). |
    | **Forkunnskaper** | Vanlig skolematte: brøk, potenser, likninger og grafer. |

    **Slik fungerer quizene.** Etter hver del kommer noen korte spørsmål. Velger du et alternativ, får du straks vite om det er riktig, **og hvorfor**. Prøv gjerne de gale alternativene også: forklaringene viser de vanligste misforståelsene, og det er akkurat dem eksamen prøver å lure deg med. På regneoppgaver skriver du inn et tall (bruk punktum som desimaltegn, f.eks. `0.75`) og kan åpne «Vis løsning» for utregningen steg for steg.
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


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 0. Det store bildet: hva er maskinlæring, og hvor kommer matematikken inn?

    **Maskinlæring** (*machine learning*) er å la datamaskinen finne en regel fra eksempler, i stedet for at vi skriver regelen selv. Tenk på hvordan du lærte å kjenne igjen hunder: ingen ga deg en definisjon, du så mange hunder. Kurset har fem hovedspor:

    | Spor | Hovedspørsmål | Andel av eksamen (2024 + 2025) |
    |---|---|---|
    | Veiledet læring | Hvordan lærer vi en regel fra data der vi vet fasiten? | 46 % |
    | Nevrale nettverk | Hvordan bygger vi fleksible modeller av mange små «nevroner»? | 9 % |
    | Uveiledet læring | Hva finner vi i data uten fasit: grupper, mønstre, avvik? | 23 % |
    | Reinforcement learning | Hvordan lærer en agent å handle ved å prøve og feile? | 15 % |
    | Forklarbar AI | Hvorfor svarer modellen som den gjør? | 8 % |

    Matematikken under går igjen i alle sporene. Her er kartet over denne notatboken:

    | Del her | Tema | Hvor du møter det i kurset |
    |---|---|---|
    | 1 | Derivasjon, kjerneregel, gradient | Trening med *gradient descent* (notatbok 02), backpropagation i nevrale nett (notatbok 07) |
    | 2 | Logaritmer og $e^x$ | Sigmoid og kryss-entropi (notatbok 02), entropi i beslutningstrær, KL-divergens i t-SNE |
    | 3 | Sannsynlighet | Bayes' teorem og Naiv Bayes (notatbok 05), Shapley-verdier |
    | 4 | Vektorer og matriser | $\mathbf w\cdot\mathbf x+b$ i logistisk regresjon, lagene i nevrale nett, PCA (notatbok 09) |
    | 5 | Statistikk | Bias–varians, kovariansmatrisen i PCA, persentil-terskler for avvik |
    | 6 | Notasjon | Overalt, spesielt $\arg\min$ i trening og mengder/fakultet i Shapley |
    | 7 | Python | Eksamen har spørsmål der du må lese kode |

    Du trenger ikke kunne alt dette perfekt før du går videre. Bruk notatboken som et oppslagsverk: kom tilbake hit når en senere notatbok viser til en del.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 1. Funksjoner, stigning og den deriverte

    ### 1.1 En funksjon er en maskin

    En **funksjon** tar inn et tall og gir ut et tall. Skriver vi $f(x)=x^2$, betyr det: «ta tallet $x$, gang det med seg selv». Så $f(3)=9$. En maskinlæringsmodell er også en funksjon: den tar inn opplysninger om for eksempel en passasjer og gir ut en sannsynlighet for at passasjeren overlever.

    ### 1.2 Stigning: hvor bratt er bakken?

    For en rett linje $y=ax+b$ er **stigningstallet** $a$: går du ett steg til høyre, går linjen $a$ steg opp. En kurve har ikke én stigning. Den er bratt noen steder og flat andre steder, som en sti i fjellet.

    Den **deriverte** $f'(x)$ (*derivative*) er stigningen til kurven **akkurat i punktet $x$**: hvor bratt bakken er der du står. Geometrisk er det stigningstallet til **tangenten**, den rette linjen som så vidt berører kurven i punktet.

    Vi kan anslå den med et lite steg $h$:

    $$
    f'(x)\approx\frac{f(x+h)-f(x)}{h}\qquad\text{(endring i høyde delt på endring i sideveis retning)}.
    $$

    **Eksempel.** $f(x)=x^2$ i $x=3$:

    | $h$ | $\dfrac{f(3+h)-f(3)}{h}$ |
    |---|---|
    | $1$ | $\dfrac{16-9}{1}=7$ |
    | $0{,}1$ | $\dfrac{9{,}61-9}{0{,}1}=6{,}1$ |
    | $0{,}01$ | $\dfrac{9{,}0601-9}{0{,}01}=6{,}01$ |

    Jo mindre steg, jo nærmere kommer vi $6$. Den deriverte er $f'(3)=6$.

    **Tolkning:** Øker du $x$ litt, endres $f$ omtrent $f'(x)$ ganger så mye. Er $f'(x)>0$, går kurven oppover; er $f'(x)<0$, går den nedover; er $f'(x)=0$, er den flat (for eksempel i bunnen av en dal).
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 1.3 Regnereglene du trenger

    Vi slipper å regne med små steg hver gang. Disse reglene dekker nesten alt i kurset:

    | Funksjon $f(x)$ | Derivert $f'(x)$ | Kommentar |
    |---|---|---|
    | $c$ (et fast tall) | $0$ | En flat linje har stigning null. |
    | $x^n$ | $n\,x^{n-1}$ | **Potensregelen.** $x^2\to 2x$, $x^3\to 3x^2$, $x\to1$. |
    | $e^x$ | $e^x$ | Den er sin egen deriverte: stigningen er like stor som høyden. |
    | $\ln x$ | $\dfrac1x$ | Står i notatene, likn. (14) s. 8. |
    | $c\cdot f(x)$ | $c\cdot f'(x)$ | Konstanter blir med. |
    | $f(x)+g(x)$ | $f'(x)+g'(x)$ | Deriver ledd for ledd. |

    **Eksempel.** $f(x)=3x^2+5x-4+\ln x$ gir $f'(x)=6x+5+\dfrac1x$.

    Prøv selv under: velg en funksjon og flytt punktet. Til venstre ser du kurven og tangenten. Den lille trekanten viser stigningen: ett steg til høyre gir $f'(x_0)$ steg opp. Til høyre ser du den deriverte $f'(x)$ som en egen kurve.
    """)
    return


@app.function(hide_code=True)
def sigmoid(z):
    """The sigmoid (logistic) function σ(z) = 1 / (1 + e^(-z)) (notes eq. 3)."""
    return 1.0 / (1.0 + np.exp(-z))


@app.function(hide_code=True)
def tangent_figure(name, x0):
    """Left: the curve with its tangent and a rise/run triangle at x0. Right: f'(x) with x0 marked."""
    funcs = {
        "f(x) = x²": (lambda x: x**2, lambda x: 2 * x, (-3.0, 3.0), (-1.5, 9.5), "x²", "2x"),
        "f(x) = ln x": (np.log, lambda x: 1 / x, (0.05, 5.0), (-3.2, 2.2), "ln x", "1/x"),
        "σ(x) = 1/(1 + e⁻ˣ)  (sigmoid)": (
            sigmoid, lambda x: sigmoid(x) * (1 - sigmoid(x)), (-6.0, 6.0), (-0.25, 1.25), "σ(x)", "σ(x)(1 − σ(x))"),
    }
    f, df, (xa, xb), ylim, fname, dfname = funcs[name]
    xs = np.linspace(xa, xb, 400)
    f0, s0 = f(x0), df(x0)

    fig = Figure(figsize=(9.6, 3.9), layout="constrained")
    ax, ax2 = fig.subplots(1, 2)
    ax.plot(xs, f(xs), color=COLORS[0], label=f"f(x) = {fname}")
    xt = np.linspace(x0 - 1.6, x0 + 1.6, 2)
    ax.plot(xt, f0 + s0 * (xt - x0), color=COLORS[1], label="tangent i x₀")
    # Rise/run triangle: one step right, f'(x0) steps up.
    ax.plot([x0, x0 + 1, x0 + 1], [f0, f0, f0 + s0], color=INK_MUTED, linewidth=1.2, linestyle="--")
    if abs(s0) > 0.12 * (ylim[1] - ylim[0]):  # label the triangle only when it is big enough to read
        ax.text(x0 + 0.5, f0, "1", ha="center", va="top", color="#52514e", fontsize=10)
        ax.text(x0 + 1.06, f0 + s0 / 2, "f′(x₀)", ha="left", va="center", color="#52514e", fontsize=10)
    ax.plot([x0], [f0], "o", color=COLORS[1], zorder=5)
    ax.set_xlim(xa, xb)
    ax.set_ylim(*ylim)
    ax.set_xlabel("x")
    ax.set_ylabel("f(x)")
    ax.set_title("Kurven og tangenten i x₀")
    ax.legend(loc="upper left", fontsize=9)

    dys = df(xs)
    ax2.plot(xs, dys, color=COLORS[2], label=f"f′(x) = {dfname}")
    ax2.plot([x0], [s0], "o", color=COLORS[1], zorder=5)
    ax2.axhline(0, color="#c3c2b7", linewidth=1)
    ax2.set_xlim(xa, xb)
    lo, hi = float(np.min(dys)), float(np.max(dys))
    if name == "f(x) = ln x":
        lo, hi = 0.0, 6.0
    pad = 0.1 * (hi - lo)
    ax2.set_ylim(lo - pad, hi + pad)
    ax2.set_xlabel("x")
    ax2.set_ylabel("f′(x)  (stigning)")
    ax2.set_title("Den deriverte: stigningen i hvert punkt")
    ax2.legend(loc="upper left", fontsize=9)
    return fig


@app.cell(hide_code=True)
def _():
    tangent_func_radio = mo.ui.radio(
        options=["f(x) = x²", "f(x) = ln x", "σ(x) = 1/(1 + e⁻ˣ)  (sigmoid)"],
        value="f(x) = x²",
        label="**Funksjon**",
    )
    return (tangent_func_radio,)


@app.cell(hide_code=True)
def _(tangent_func_radio):
    _ranges = {
        "f(x) = x²": (-2.5, 2.5, 1.0),
        "f(x) = ln x": (0.2, 5.0, 1.0),
        "σ(x) = 1/(1 + e⁻ˣ)  (sigmoid)": (-5.0, 5.0, 0.0),
    }
    _a, _b, _v = _ranges[tangent_func_radio.value]
    tangent_x_slider = mo.ui.slider(_a, _b, step=0.1, value=_v, label="**Punktet** $x_0$", show_value=True)
    return (tangent_x_slider,)


@app.cell(hide_code=True)
def _(tangent_func_radio, tangent_x_slider):
    _name, _x0 = tangent_func_radio.value, tangent_x_slider.value
    _fig = tangent_figure(_name, _x0)
    if _name == "f(x) = x²":
        _f0, _s0, _rule = _x0**2, 2 * _x0, r"f'(x)=2x"
    elif _name == "f(x) = ln x":
        _f0, _s0, _rule = np.log(_x0), 1 / _x0, r"f'(x)=1/x"
    else:
        _f0 = sigmoid(_x0)
        _s0, _rule = _f0 * (1 - _f0), r"\sigma'(x)=\sigma(x)\,(1-\sigma(x))"
    _info = mo.md(rf"""
    **I punktet** $x_0={tex(_x0, 1)}$:

    - høyde $f(x_0)={tex(_f0)}$
    - stigning ${_rule}$ gir $f'(x_0)={tex(_s0)}$
    - øker du $x$ med $0{{,}}1$, endres $f$ med omtrent ${tex(_s0)}\cdot 0{{,}}1={tex(0.1 * _s0)}$
    """)
    mo.vstack([
        mo.hstack([tangent_func_radio, mo.vstack([tangent_x_slider, _info])], justify="start", gap=3),
        _fig,
        mo.md(r"""
    *Figur 1.* Prøv dette: For $x^2$, hvor er tangenten flat? For $\ln x$, hva skjer med stigningen når $x$ blir liten? For sigmoid, hvor er kurven brattest, og hvor stor er stigningen der? (Svaret på det siste kommer i del 1.5.)
    """),
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 1.4 Kjerneregelen: tannhjul som driver hverandre

    Ofte er en funksjon satt sammen av to funksjoner: først regner du ut noe innerst, så putter du svaret inn i en ytre funksjon. For eksempel $f(x)=(3x+1)^2$: først $u=3x+1$, så $u^2$.

    **Metafor: tannhjul.** Tenk deg tre tannhjul. Når hjul $x$ snurrer én gang, snurrer hjul $u$ tre ganger. Når hjul $u$ snurrer én gang, snurrer hjul $f$ to ganger. Hvor mange ganger snurrer $f$ når $x$ snurrer én gang? $3\cdot2=6$ ganger. Du **ganger** utvekslingene langs kjeden.

    Det er **kjerneregelen** (*chain rule*), likn. (16) i notatene:

    $$
    \frac{df}{dx}=\frac{df}{du}\cdot\frac{du}{dx}
    \qquad\text{(ytre derivert, med det indre beholdt, ganger indre derivert)}.
    $$

    Her betyr $\frac{df}{du}$ «hvor mye $f$ endrer seg når $u$ endrer seg litt», og $\frac{du}{dx}$ «hvor mye $u$ endrer seg når $x$ endrer seg litt».

    **Eksempel 1.** $f(x)=(3x+1)^2$.

    1. Indre: $u=3x+1$, så $\frac{du}{dx}=3$.
    2. Ytre: $f=u^2$, så $\frac{df}{du}=2u$.
    3. Gang sammen: $f'(x)=2u\cdot3=6(3x+1)$. I $x=1$: $f'(1)=6\cdot4=24$.

    **Eksempel 2.** $f(x)=\ln(1+x^2)$. Indre $u=1+x^2$ med $u'=2x$, ytre $\ln u$ med derivert $1/u$. Altså $f'(x)=\dfrac{1}{1+x^2}\cdot 2x=\dfrac{2x}{1+x^2}$.

    **Eksempel 3.** $f(z)=e^{-z}$. Indre $u=-z$ med $u'=-1$, ytre $e^u$ med derivert $e^u$. Altså $f'(z)=-e^{-z}$. Denne trenger vi straks.

    **Vanligste feil:** å glemme å gange med den indre deriverte. $(3x+1)^2$ derivert er **ikke** $2(3x+1)$.
    """)
    return


@app.cell(hide_code=True)
def _():
    where_used(r"""
    Et nevralt nettverk er en lang kjede av funksjoner: lag etter lag. For å finne ut hvor mye én vekt langt inne i nettet påvirker feilen, ganger man sammen de deriverte bakover gjennom kjeden. Det er **backpropagation** (notatbok 07): kjerneregelen er motoren. Også utledningen av gradienten i logistisk regresjon (notatene s. 9, notatbok 02) er kjerneregelen brukt tre ganger.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 1.5 Regneeksempel: den deriverte av sigmoid

    **Sigmoid-funksjonen** (*sigmoid*, også kalt den logistiske funksjonen) er kanskje den viktigste funksjonen i kurset (notatene likn. (3), s. 6):

    $$
    \sigma(z)=\frac{1}{1+e^{-z}}.
    $$

    Den tar et hvilket som helst tall $z$ og gir et tall mellom $0$ og $1$, som kan tolkes som en sannsynlighet. Store positive $z$ gir nesten $1$, store negative $z$ gir nesten $0$, og $z=0$ gir nøyaktig $\tfrac12$.

    Vi deriverer med kjerneregelen. Skriv $\sigma(z)=u^{-1}$ med $u=1+e^{-z}$.

    1. Indre: $u=1+e^{-z}$, så $\frac{du}{dz}=-e^{-z}$ (eksempel 3 over).
    2. Ytre: $u^{-1}$, så $\frac{d}{du}u^{-1}=-u^{-2}$ (potensregelen med $n=-1$).
    3. Gang sammen: $\sigma'(z)=-u^{-2}\cdot(-e^{-z})=\dfrac{e^{-z}}{(1+e^{-z})^2}$.

    Nå et triks som gjør svaret pent. Del brøken i to faktorer:

    $$
    \sigma'(z)=\underbrace{\frac{1}{1+e^{-z}}}_{\sigma(z)}\cdot\underbrace{\frac{e^{-z}}{1+e^{-z}}}_{1-\sigma(z)} .
    $$

    Den andre faktoren er $1-\sigma(z)$, fordi $1-\frac{1}{1+e^{-z}}=\frac{1+e^{-z}-1}{1+e^{-z}}=\frac{e^{-z}}{1+e^{-z}}$. Dermed får vi formelen fra notatene, likn. (15) s. 8:

    $$
    \boxed{\sigma'(z)=\sigma(z)\,\bigl(1-\sigma(z)\bigr)}
    $$

    **Med tall:** $\sigma(0)=\tfrac12$, så $\sigma'(0)=\tfrac12\cdot\tfrac12=0{,}25$. Det er den største stigningen sigmoid noen gang har. For $z=2$: $\sigma(2)\approx0{,}881$ og $\sigma'(2)\approx0{,}881\cdot0{,}119\approx0{,}105$.
    """)
    return


@app.function(hide_code=True)
def sigmoid_figure():
    """σ(z) and σ'(z) = σ(z)(1 − σ(z)) on the same axes, max slope 0.25 marked."""
    z = np.linspace(-6, 6, 400)
    fig = Figure(figsize=(7.2, 3.8), layout="constrained")
    ax = fig.subplots()
    ax.plot(z, sigmoid(z), color=COLORS[0], label="σ(z)")
    ax.plot(z, sigmoid(z) * (1 - sigmoid(z)), color=COLORS[1], label="σ′(z) = σ(z)(1 − σ(z))")
    ax.plot([0], [0.5], "o", color=COLORS[0])
    ax.plot([0], [0.25], "o", color=COLORS[1])
    ax.annotate("σ(0) = 0,5", (0, 0.5), xytext=(0.6, 0.42), color="#52514e", fontsize=10)
    ax.annotate("σ′(0) = 0,25 (brattest)", (0, 0.25), xytext=(0.6, 0.18), color="#52514e", fontsize=10)
    ax.axhline(1, color="#c3c2b7", linewidth=1, linestyle="--")
    ax.set_xlabel("z")
    ax.set_ylabel("verdi")
    ax.set_title("Sigmoid og den deriverte")
    ax.set_ylim(-0.05, 1.08)
    ax.legend(loc="upper left", fontsize=9)
    return fig


@app.cell(hide_code=True)
def _():
    mo.vstack([
        sigmoid_figure(),
        mo.md(r"""
    *Figur 2.* Den blå S-kurven er sigmoid. Den oransje er stigningen. Se at stigningen er størst i midten ($0{,}25$ i $z=0$) og nesten null langt ute til sidene: der er sigmoid nesten flat. Det at stigningen blir liten for store $|z|$, får betydning for trening av nevrale nett (notatbok 07).
    """),
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.callout(mo.md(r"""
    **En liten skrivefeil i notatene.** Notatene skriver likn. (4) på s. 6 som $1/\bigl(1+e^{-\sum_i w_ix_i+b}\bigr)$, der minustegnet ikke dekker $b$. Riktig er

    $$
    \hat y=\sigma(\mathbf w\cdot\mathbf x+b)=\frac{1}{1+e^{-(\sum_i w_ix_i+b)}},
    $$

    slik likn. (2), (3) og (7) også sier. Hele summen inkludert $b$ skal inn i sigmoid.
    """), kind="neutral")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 1.6 Flere variabler: partielle deriverte og gradienten

    En modell har nesten alltid mange tall vi kan justere (vekter). Tapet (hvor feil modellen er) avhenger av alle samtidig. Da trenger vi deriverte for funksjoner av flere variabler.

    **Partiell derivert** (*partial derivative*): deriver med hensyn på én variabel og **lat som de andre er faste tall**. Vi skriver $\partial$ («krøll-d») i stedet for $d$.

    **Eksempel.** $f(w,b)=w^2+3wb$.

    - $\dfrac{\partial f}{\partial w}=2w+3b$ (her er $b$ bare et tall, så $3wb$ derivert mhp. $w$ er $3b$).
    - $\dfrac{\partial f}{\partial b}=3w$ (her er $w$ et tall, $w^2$ blir $0$).
    - I punktet $(w,b)=(2,1)$: $\frac{\partial f}{\partial w}=7$ og $\frac{\partial f}{\partial b}=6$.

    **Gradienten** (*gradient*) er alle de partielle deriverte samlet i én vektor:

    $$
    \nabla f(w,b)=\begin{bmatrix}\partial f/\partial w\\ \partial f/\partial b\end{bmatrix},\qquad \nabla f(2,1)=\begin{bmatrix}7\\6\end{bmatrix}.
    $$

    **Metafor: en pil som peker oppover bakken.** Står du i en fjellside, peker gradienten i den retningen det går **brattest oppover**. Lengden av pilen sier hvor bratt det er. Vil du ned, går du motsatt vei, $-\nabla f$. Det er hele ideen bak **gradient descent**: ta små steg i retning $-\nabla f$ til du når bunnen. Det lærer du skikkelig i notatbok 02.
    """)
    return


@app.function(hide_code=True)
def gradient_figure():
    """Contour plot of f(x, y) = x² + 2y² with gradient arrows (uphill) and one −∇f arrow (downhill)."""
    xs = np.linspace(-3, 3, 200)
    X, Y = np.meshgrid(xs, xs)
    F = X**2 + 2 * Y**2
    fig = Figure(figsize=(6.0, 5.0), layout="constrained")
    ax = fig.subplots()
    cs = ax.contourf(X, Y, F, levels=[0, 1, 2, 4, 7, 11, 16, 22, 30], cmap="Blues", alpha=0.55)
    ax.contour(X, Y, F, levels=[1, 2, 4, 7, 11, 16, 22], colors="#c3c2b7", linewidths=0.8)
    pts = np.array([[2.0, 1.0], [-1.6, 1.3], [1.2, -1.5], [-2.2, -0.5], [0.4, 1.9], [-0.6, -1.9]])
    scale = 0.18
    for i, (px, py) in enumerate(pts):
        g = np.array([2 * px, 4 * py])
        ax.annotate("", xy=(px + scale * g[0], py + scale * g[1]), xytext=(px, py),
                    arrowprops=dict(arrowstyle="-|>", color=COLORS[1], lw=2))
        ax.plot(px, py, "o", color="#52514e", markersize=4)
    # One downhill arrow from (2, 1).
    g = np.array([4.0, 4.0])
    ax.annotate("", xy=(2 - scale * g[0], 1 - scale * g[1]), xytext=(2, 1),
                arrowprops=dict(arrowstyle="-|>", color=COLORS[2], lw=2.5))
    ax.plot([0], [0], "*", color="#0b0b0b", markersize=12)
    ax.text(0.12, 0.12, "minimum", fontsize=9, color="#0b0b0b")
    ax.plot([], [], color=COLORS[1], label="∇f: brattest oppover")
    ax.plot([], [], color=COLORS[2], label="−∇f: brattest nedover")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=9)
    ax.set_xlim(-3, 3)
    ax.set_ylim(-3, 3)
    ax.set_aspect("equal")
    ax.set_xlabel("w₁")
    ax.set_ylabel("w₂")
    ax.set_title("Høydekart for f(w₁, w₂) = w₁² + 2w₂²")
    fig.colorbar(cs, ax=ax, label="f (høyde)", shrink=0.8)
    return fig


@app.cell(hide_code=True)
def _():
    mo.vstack([
        gradient_figure(),
        mo.md(r"""
    *Figur 3.* Et høydekart sett ovenfra: mørkere blått er høyere, bunnen er stjernen. De oransje pilene er gradienten i noen punkter: de peker alltid **bort fra bunnen**, oppover, og står vinkelrett på høydekurvene. Den grønne pilen er $-\nabla f$ i punktet $(2,1)$: veien gradient descent går. Legg merke til at den ikke peker rett mot stjernen, bare brattest ned akkurat der.
    """),
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 1.7 Daler og bunnpunkter: konveksitet

    En **konveks** funksjon (*convex*) er formet som en skål: den har bare én bunn. Da er det lokale minimumet (*local minimum*, lavest i nabolaget) også det globale minimumet (*global minimum*, lavest av alt). En ikke-konveks funksjon kan ha flere daler, og gradient descent kan bli stående i en dal som ikke er den dypeste.

    Notatene bruker dette på s. 7–8: tapet i logistisk regresjon er konvekst, så gradient descent finner det globale minimumet. For nevrale nett er tapet ikke konvekst, og da finnes ingen slik garanti.
    """)
    return


@app.function(hide_code=True)
def convex_figure():
    """Two panels: a convex bowl with one minimum, a non-convex curve with a local and a global minimum."""
    w = np.linspace(-3, 3, 400)
    f1 = (w - 1) ** 2 + 1
    f2 = 0.25 * w**4 - 1.5 * w**2 + 0.6 * w + 4
    fig = Figure(figsize=(9.6, 3.4), layout="constrained")
    ax1, ax2 = fig.subplots(1, 2)
    ax1.plot(w, f1, color=COLORS[0])
    ax1.plot([1], [1], "o", color=COLORS[2])
    ax1.annotate("eneste minimum\n(globalt)", (1, 1), xytext=(1.3, 3.2), fontsize=10, color="#52514e",
                 arrowprops=dict(arrowstyle="-", color=INK_MUTED, lw=1))
    ax1.set_title("Konveks: én skål, én bunn")
    ax1.set_xlabel("w")
    ax1.set_ylabel("tap")
    # Critical points of f2: w^3 - 3w + 0.6 = 0
    roots = np.sort(np.real(np.roots([1.0, 0.0, -3.0, 0.6])))
    wg, wl = roots[0], roots[2]
    ax2.plot(w, f2, color=COLORS[0])
    for wm, txt, off in [(wg, "globalt minimum", (-1.1, 0.25)), (wl, "lokalt minimum", (0.8, 5.3))]:
        fm = 0.25 * wm**4 - 1.5 * wm**2 + 0.6 * wm + 4
        ax2.plot([wm], [fm], "o", color=COLORS[2] if wm == wg else COLORS[1])
        ax2.annotate(txt, (wm, fm), xytext=off, fontsize=10, color="#52514e",
                     arrowprops=dict(arrowstyle="-", color=INK_MUTED, lw=1))
    ax2.set_title("Ikke-konveks: flere daler")
    ax2.set_xlabel("w")
    ax2.set_ylabel("tap")
    ax2.set_ylim(0, 8)
    return fig


@app.cell(hide_code=True)
def _():
    mo.vstack([
        convex_figure(),
        mo.md(r"""
    *Figur 4.* Til venstre finner du bunnen uansett hvor du starter: gå nedover til det flater ut. Til høyre avhenger svaret av startpunktet. Starter du til høyre for toppen, havner du i den grunne dalen (lokalt minimum) og tror du er ferdig. I begge bunnpunktene er stigningen $0$.

    Mer om konveksitet og gradient descent finner du i notatbok 02, del 5.
    """),
    ])
    return


@app.cell(hide_code=True)
def _():
    exam_trap(r"""
    **Gradienten peker oppover**, i retningen der funksjonen øker raskest. Gradient descent går i motsatt retning, $-\nabla L$, og det er derfor minustegnet står i oppdateringsregelen $\theta\leftarrow\theta-\eta\,\nabla L$. Og: gradient descent er bare **garantert** å finne det globale minimumet når funksjonen er konveks.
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
    calc_1_1 = mo.ui.number(label="$f'(1)=$")
    quiz_1_2 = mc_quiz(
        {
            "Dit L øker raskest (bratteste vei oppover)": r"Gradienten peker alltid i retningen der funksjonen stiger raskest. Derfor går gradient descent i retning $-\nabla L$.",
            "Dit L minker raskest (bratteste vei nedover)": r"Det er $-\nabla L$, retningen gradient descent går. Selve gradienten peker **oppover**. Minustegnet i oppdateringsregelen snur den.",
            "Rett mot minimumspunktet": r"Bare i spesielle tilfeller, som en helt rund skål. Gradienten vet bare hvor bratt bakken er der du står, ikke hvor bunnen er (se den grønne pilen i figur 3).",
            "Langs høydekurven, der L er konstant": r"Langs høydekurven endrer $L$ seg ikke i det hele tatt. Gradienten står **vinkelrett** på høydekurven.",
        },
        correct="Dit L øker raskest (bratteste vei oppover)",
    )
    quiz_1_3 = mc_quiz(
        {
            "1/2": r"$(\ln x)'=1/x$, så $f'(2)=1/2$.",
            "ln 2 ≈ 0,69": r"Det er **funksjonsverdien** $f(2)$, ikke stigningen. Høyden der du står og hvor bratt det er der, er to forskjellige ting.",
            "2": r"Kanskje du brukte potensregelen? $\ln x$ er ikke en potens av $x$. Regelen er $(\ln x)'=1/x$.",
            "e² ≈ 7,39": r"$e^x$ er den omvendte funksjonen til $\ln x$, men det sier ikke noe om stigningen til $\ln x$.",
        },
        correct="1/2",
    )
    return calc_1_1, quiz_1_2, quiz_1_3


@app.cell(hide_code=True)
def _(calc_1_1):
    calc_block(
        r"**Spørsmål 1.1.** Deriver $f(x)=(2x+1)^3$ og regn ut $f'(1)$.",
        calc_1_1, 54, 0.01,
        r"""
    Kjerneregelen: indre $u=2x+1$ med $u'=2$, ytre $u^3$ med derivert $3u^2$.

    $$f'(x)=3(2x+1)^2\cdot 2=6(2x+1)^2,\qquad f'(1)=6\cdot 3^2=54.$$

    Fikk du $27$? Da glemte du å gange med den indre deriverte $2$.
    """,
        hint="Husk å gange med den deriverte av det som står inni parentesen.",
    )
    return


@app.cell(hide_code=True)
def _(quiz_1_2):
    quiz_block(r"**Spørsmål 1.2.** Du står i et punkt på en tapsflate $L(w_1,w_2)$. Hvor peker gradienten $\nabla L$?", quiz_1_2)
    return


@app.cell(hide_code=True)
def _(quiz_1_3):
    quiz_block(r"**Spørsmål 1.3.** Hva er stigningen til $f(x)=\ln x$ i punktet $x=2$?", quiz_1_3)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 2. Eksponentialfunksjonen og logaritmer

    ### 2.1 Eksponentialfunksjonen $e^x$

    $e\approx2{,}718$ er et spesielt tall, litt som $\pi$. Funksjonen $e^x$ har tre egenskaper du må kjenne:

    - $e^x$ er **alltid positiv**, uansett $x$. Derfor blir nevneren $1+e^{-z}$ i sigmoid alltid større enn $1$, og $\sigma(z)$ havner mellom $0$ og $1$.
    - $e^0=1$. Store positive $x$ gir enorme tall ($e^{10}\approx22\,026$), store negative $x$ gir nesten null ($e^{-10}\approx0{,}000045$).
    - Potensreglene gjelder: $e^a\cdot e^b=e^{a+b}$ og $e^{-a}=1/e^a$.

    ### 2.2 Hva betyr en logaritme?

    **Logaritmen svarer på spørsmålet: «Hvor mange ganger må jeg gange grunntallet med seg selv for å få dette tallet?»**

    - $\log_2 8=3$, fordi $2\cdot2\cdot2=8$.
    - $\log_{10}1000=3$, fordi $10\cdot10\cdot10=1000$.
    - $\log_2 1=0$, fordi du ikke trenger å gange noen ganger ($2^0=1$).

    To grunntall går igjen i kurset:

    | | Grunntall | Hvor i kurset |
    |---|---|---|
    | $\ln x$ (naturlig logaritme) | $e$ | Kryss-entropi og log-likelihood (notatene s. 6–7, notatbok 02) |
    | $\log_2 x$ | $2$ | Entropi i beslutningstrær, målt i «bits» (notatene s. 19) |

    $\ln$ og $e^x$ opphever hverandre: $\ln(e^x)=x$ og $e^{\ln x}=x$. Du kan alltid gå mellom grunntallene med $\log_2 x=\dfrac{\ln x}{\ln 2}$. De to logaritmene er altså samme kurve, bare strukket med en fast faktor.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 2.3 Regnereglene, og hvorfor maskinlæring elsker logaritmer

    | Regel | Med ord |
    |---|---|
    | $\log(a\cdot b)=\log a+\log b$ | Et **produkt** blir en **sum**. |
    | $\log(a/b)=\log a-\log b$ | En brøk blir en differanse. |
    | $\log(a^k)=k\log a$ | En eksponent blir en faktor foran. |
    | $\log 1=0$ | |
    | $\log x$ finnes bare for $x>0$ | $\log 0$ er ikke definert. |

    Reglene gjelder for alle grunntall.

    **Hvorfor bruker maskinlæring logaritmer?** Når en modell skal være god på mange datapunkter, ganger vi sammen sannsynlighetene den gir det riktige svaret (en **likelihood**). Med 100 datapunkter der modellen gir $0{,}5$ til hvert, blir produktet

    $$
    0{,}5^{100}\approx 7{,}9\cdot10^{-31},
    $$

    et så lite tall at en datamaskin nesten runder det til null. Tar vi logaritmen, blir produktet en sum av vanlige tall:

    $$
    \ln\bigl(0{,}5^{100}\bigr)=100\cdot\ln 0{,}5\approx-69{,}3 .
    $$

    Summer er dessuten mye lettere å derivere enn produkter. Det er derfor notatene går fra likelihood (likn. 7) til **log-likelihood** (likn. 8–9) på s. 6–7.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 2.4 Logaritmen bevarer rekkefølgen

    $\ln x$ er **strengt voksende** (*monoton*): større $x$ gir alltid større $\ln x$. Da endrer ikke logaritmen hvilket alternativ som er størst.

    | Parameter $\theta$ | $1$ | $2$ | $3$ |
    |---|---|---|---|
    | Likelihood $L(\theta)$ | $0{,}02$ | $0{,}08$ | $0{,}05$ |
    | $\ln L(\theta)$ | $-3{,}91$ | $-2{,}53$ | $-3{,}00$ |

    Begge radene er størst for $\theta=2$. Verdien endres, men **plassen** til maksimumet er den samme. Det er nøyaktig argumentet notatene bruker på s. 7: «vi kan ta logaritmen, som er en monoton funksjon». Med notasjonen fra del 6: $\arg\max_\theta L(\theta)=\arg\max_\theta \ln L(\theta)$.

    ### 2.5 Logaritmen av tall nær null: en forsmak på kryss-entropi

    For tall mellom $0$ og $1$ er logaritmen negativ, og den stuper mot $-\infty$ når tallet går mot $0$. Snur vi fortegnet, får vi en **straff** $-\ln p$ som er liten når $p$ er nær $1$ og enorm når $p$ er nær $0$.

    | Sannsynlighet for riktig svar $p$ | $0{,}99$ | $0{,}9$ | $0{,}5$ | $0{,}1$ | $0{,}01$ |
    |---|---|---|---|---|---|
    | Straff $-\ln p$ | $0{,}01$ | $0{,}11$ | $0{,}69$ | $2{,}30$ | $4{,}61$ |

    Dette er **kryss-entropi** (*cross-entropy loss*) i en nøtteskall: en modell som er sikker og tar feil, straffes hardt. Hele formelen kommer i notatbok 02.
    """)
    return


@app.function(hide_code=True)
def log_figure():
    """Left: ln x and log2 x. Right: the penalty −ln p for p in (0, 1] with some points marked."""
    fig = Figure(figsize=(9.6, 3.8), layout="constrained")
    ax1, ax2 = fig.subplots(1, 2)
    x = np.linspace(0.03, 8, 400)
    ax1.plot(x, np.log(x), color=COLORS[0], label="ln x")
    ax1.plot(x, np.log2(x), color=COLORS[1], label="log₂ x")
    ax1.plot([1], [0], "o", color="#52514e")
    ax1.annotate("begge er 0 i x = 1", (1, 0), xytext=(2.0, -2.6), fontsize=10, color="#52514e",
                 arrowprops=dict(arrowstyle="-", color=INK_MUTED, lw=1))
    ax1.axhline(0, color="#c3c2b7", linewidth=1)
    ax1.set_ylim(-5, 3.5)
    ax1.set_xlabel("x")
    ax1.set_ylabel("logaritmen av x")
    ax1.set_title("ln x og log₂ x: alltid voksende")
    ax1.legend(loc="lower right", fontsize=9)

    p = np.linspace(0.005, 1, 400)
    ax2.plot(p, -np.log(p), color=COLORS[0])
    for pv in [0.9, 0.5, 0.1, 0.01]:
        ax2.plot([pv], [-np.log(pv)], "o", color=COLORS[1])
        ax2.annotate(f"p = {str(pv).replace('.', ',')}: {(-np.log(pv)):.2f}".replace(".", ","),
                     (pv, -np.log(pv)), xytext=(8, 4), textcoords="offset points", fontsize=9, color="#52514e")
    ax2.set_xlabel("p = modellens sannsynlighet for riktig svar")
    ax2.set_ylabel("straff  −ln p")
    ax2.set_title("−ln p: liten straff nær 1, enorm nær 0")
    ax2.set_ylim(0, 5.6)
    return fig


@app.cell(hide_code=True)
def _():
    mo.vstack([
        log_figure(),
        mo.md(r"""
    *Figur 5.* Til venstre: begge logaritmene stiger hele veien (rekkefølgen bevares) og er negative for $x<1$. Til høyre: straffen $-\ln p$ er nesten null når modellen gir det riktige svaret høy sannsynlighet, men skyter i været når $p$ nærmer seg $0$.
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
    calc_2_1 = mo.ui.number(label=r"$\log_2 32=$")
    quiz_2_2 = mc_quiz(
        {
            "ln a + ln b": r"Logaritmen gjør et produkt om til en sum. Det er derfor log-likelihood blir en sum over datapunktene.",
            "ln a · ln b": r"Logaritmen gjør **produkt til sum**, ikke produkt til produkt. Test med $a=b=e$: $\ln(e\cdot e)=\ln e^2=2$, men $\ln e\cdot\ln e=1\cdot1=1$.",
            "ln(a + b)": r"Det er logaritmen av en **sum**, og den har ingen enkel regel. Produktet $a\cdot b$ blir summen $\ln a+\ln b$.",
            "a · ln b": r"Dette ligner regelen $\ln(b^a)=a\ln b$ for potenser, men $a\cdot b$ er ikke en potens.",
        },
        correct="ln a + ln b",
    )
    quiz_2_3 = mc_quiz(
        {
            "p = 0,99": r"Her er modellen nesten helt sikker **og** har rett. Straffen er bare $-\ln0{,}99\approx0{,}01$.",
            "p = 0,5": r"Straffen er $-\ln0{,}5\approx0{,}69$, ganske moderat. Det finnes et alternativ som straffes mye hardere.",
            "p = 0,1": r"$-\ln0{,}1\approx2{,}30$ er stort, men ikke størst. Jo nærmere $0$, jo større straff.",
            "p = 0,01": r"$-\ln0{,}01\approx4{,}61$. Modellen var nesten sikker på at svaret var feil klasse, og tok feil. Det straffes hardest.",
        },
        correct="p = 0,01",
    )
    return calc_2_1, quiz_2_2, quiz_2_3


@app.cell(hide_code=True)
def _(calc_2_1):
    calc_block(
        r"**Spørsmål 2.1.** Regn ut $\log_2 32$.",
        calc_2_1, 5, 0.01,
        r"""
    Hvor mange ganger må du gange $2$ med seg selv for å få $32$? $2\cdot2\cdot2\cdot2\cdot2=32$, altså fem ganger: $\log_2 32=5$.
    """,
    )
    return


@app.cell(hide_code=True)
def _(quiz_2_2):
    quiz_block(r"**Spørsmål 2.2.** Hva er $\ln(a\cdot b)$ for positive tall $a$ og $b$?", quiz_2_2)
    return


@app.cell(hide_code=True)
def _(quiz_2_3):
    quiz_block(
        r"**Spørsmål 2.3.** Riktig klasse er $y=1$. Modellen gir sannsynligheten $p$ for klasse $1$. Hvilken prediksjon får størst straff $-\ln p$?",
        quiz_2_3,
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 3. Sannsynlighet

    ### 3.1 Sannsynlighet er en andel

    En **sannsynlighet** (*probability*) er et tall mellom $0$ og $1$ som sier hvor ofte noe skjer i det lange løp. Med telling:

    $$
    P(A)=\frac{\text{antall ganger }A\text{ skjer}}{\text{antall totalt}} .
    $$

    $P(A)=0$ betyr «skjer aldri», $P(A)=1$ betyr «skjer alltid». Sannsynligheten for at $A$ **ikke** skjer, er $1-P(A)$.

    ### 3.2 En telletabell: simultan og betinget sannsynlighet

    Se på 100 passasjerer fra et skip (oppdiktede, men Titanic-lignende tall):

    | | Overlevde | Døde | Sum |
    |---|---|---|---|
    | **Kvinne** | 30 | 10 | 40 |
    | **Mann** | 15 | 45 | 60 |
    | **Sum** | 45 | 55 | 100 |

    Tre typer spørsmål kan besvares fra tabellen:

    1. **Vanlig sannsynlighet:** $P(\text{overlevde})=\dfrac{45}{100}=0{,}45$. Vi bruker hele tabellen.
    2. **Simultan sannsynlighet** (*joint probability*), «begge deler»: $P(\text{kvinne}\cap\text{overlevde})=\dfrac{30}{100}=0{,}30$. Tegnet $\cap$ leses «og» (snitt). Vi ser på én celle, delt på **alle** 100.
    3. **Betinget sannsynlighet** (*conditional probability*), «gitt at»: $P(\text{overlevde}\mid\text{kvinne})=\dfrac{30}{40}=0{,}75$. Streken $\mid$ leses «gitt». Vi **zoomer inn** på raden «kvinne» og glemmer resten: nevneren blir 40, ikke 100.

    Den betingede sannsynligheten svarer på: «Hvis jeg bare ser på kvinnene, hvor stor andel overlevde?» Generelt er

    $$
    P(A\mid B)=\frac{P(A\cap B)}{P(B)}\qquad\text{eller omskrevet}\qquad P(A\cap B)=P(A\mid B)\,P(B).
    $$

    Sjekk med tallene: $P(\text{overlevde}\mid\text{kvinne})\cdot P(\text{kvinne})=0{,}75\cdot0{,}40=0{,}30$. Det stemmer med den simultane sannsynligheten.

    **Snu spørsmålet:** $P(\text{kvinne}\mid\text{overlevde})=\dfrac{30}{45}\approx0{,}67$. Nå zoomer vi inn på **kolonnen** «overlevde». Svaret er et annet tall enn $0{,}75$!
    """)
    return


@app.cell(hide_code=True)
def _():
    exam_trap(r"""
    $P(A\mid B)$ og $P(B\mid A)$ er **ikke** det samme. «Sannsynligheten for å være kvinne gitt at du overlevde» er noe annet enn «sannsynligheten for å overleve gitt at du er kvinne». Spør deg selv hver gang: *hvilken gruppe zoomer jeg inn på?* Den gruppen står bak streken, og den gir nevneren.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 3.3 Uavhengighet

    To hendelser er **uavhengige** (*independent*) hvis det å vite at den ene skjedde ikke endrer sannsynligheten for den andre:

    $$
    P(A\mid B)=P(A)\qquad\Longleftrightarrow\qquad P(A\cap B)=P(A)\,P(B).
    $$

    **Eksempel:** To myntkast. Om det første ble kron, påvirker ikke det andre. $P(\text{kron, kron})=\tfrac12\cdot\tfrac12=\tfrac14$.

    **I tabellen:** $P(\text{overlevde}\mid\text{kvinne})=0{,}75$, men $P(\text{overlevde})=0{,}45$. Å vite kjønnet endrer sannsynligheten, så kjønn og overlevelse er **ikke** uavhengige. Det er nettopp derfor kjønn er en nyttig feature for en modell.

    **Ikke bland sammen** uavhengig og «kan ikke skje samtidig» (disjunkt). Disjunkte hendelser med positiv sannsynlighet er tvert imot svært avhengige: vet du at den ene skjedde, vet du at den andre ikke skjedde.
    """)
    return


@app.cell(hide_code=True)
def _():
    where_used(r"""
    Fra $P(A\cap B)=P(A\mid B)P(B)=P(B\mid A)P(A)$ (notatene likn. 33, s. 14) får du **Bayes' teorem** ved å dele på $P(B)$:
    $P(A\mid B)=\dfrac{P(B\mid A)\,P(A)}{P(B)}$. Det er grunnlaget for Naiv Bayes, som i tillegg **antar** at featurene er uavhengige gitt klassen. Begge deler lærer du i notatbok 05. Sannsynlighet og betingede forventninger går også igjen i Shapley-verdier (XAI).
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
    calc_3_1 = mo.ui.number(label=r"$P(\text{mann}\mid\text{døde})=$")
    quiz_3_2 = mc_quiz(
        {
            "0,75, det er det samme": r"Dette er den klassiske fellen. Å bytte plass på $A$ og $B$ bytter hvilken gruppe du zoomer inn på, og dermed nevneren.",
            "30/45 ≈ 0,67": r"Vi zoomer inn på kolonnen «overlevde» (45 personer). Av dem er 30 kvinner.",
            "30/100 = 0,30": r"Det er den **simultane** sannsynligheten $P(\text{kvinne}\cap\text{overlevde})$. Ordet «gitt» betyr at du skal dele på størrelsen av gruppen bak streken, ikke på alle.",
            "40/100 = 0,40": r"Det er $P(\text{kvinne})$ for hele skipet. Du har glemt betingelsen «gitt at personen overlevde».",
        },
        correct="30/45 ≈ 0,67",
    )
    quiz_3_3 = mc_quiz(
        {
            "Ja, fordi P(A ∩ B) = P(A) · P(B)": r"$0{,}5\cdot0{,}4=0{,}2$, som er nøyaktig $P(A\cap B)$. Det er definisjonen av uavhengighet.",
            "Nei, fordi P(A ∩ B) ≠ 0": r"Du blander uavhengig med **disjunkt** (kan ikke skje samtidig). Uavhengige hendelser kan godt skje samtidig; poenget er at den ene ikke påvirker den andre.",
            "Nei, fordi P(A) ≠ P(B)": r"Uavhengighet har ingenting med om sannsynlighetene er like å gjøre. Sjekk om $P(A\cap B)=P(A)\,P(B)$.",
            "Kan ikke avgjøres uten flere opplysninger": r"Du har alt du trenger: sammenlign $P(A\cap B)$ med produktet $P(A)\,P(B)$.",
        },
        correct="Ja, fordi P(A ∩ B) = P(A) · P(B)",
    )
    return calc_3_1, quiz_3_2, quiz_3_3


@app.cell(hide_code=True)
def _(calc_3_1):
    calc_block(
        r"**Spørsmål 3.1.** Bruk tabellen i 3.2. Hva er $P(\text{mann}\mid\text{døde})$? Svar med tre desimaler.",
        calc_3_1, 45 / 55, 0.005,
        r"""
    «Gitt døde» betyr at vi zoomer inn på kolonnen «Døde»: 55 personer. Av dem er 45 menn.

    $$P(\text{mann}\mid\text{døde})=\frac{45}{55}\approx0{,}818 .$$
    """,
        hint="Hvilken gruppe står bak streken? Den gruppen gir nevneren.",
    )
    return


@app.cell(hide_code=True)
def _(quiz_3_2):
    quiz_block(
        r"**Spørsmål 3.2.** I tabellen er $P(\text{overlevde}\mid\text{kvinne})=0{,}75$. Hva er $P(\text{kvinne}\mid\text{overlevde})$?",
        quiz_3_2,
    )
    return


@app.cell(hide_code=True)
def _(quiz_3_3):
    quiz_block(
        r"**Spørsmål 3.3.** $P(A)=0{,}5$, $P(B)=0{,}4$ og $P(A\cap B)=0{,}2$. Er $A$ og $B$ uavhengige?",
        quiz_3_3,
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 4. Vektorer og matriser

    ### 4.1 En vektor er en liste med features

    Et datasett er en tabell. Hver **rad** er ett eksempel (en passasjer), hver **kolonne** er en egenskap, en **feature** (*feature*). Én rad kan skrives som en **vektor** (*vector*), en ordnet liste med tall:

    $$
    \mathbf x=(x_1,x_2,x_3)=(\text{alder},\ \text{billettpris},\ \text{klasse})=(22,\ 7{,}25,\ 3).
    $$

    Fet skrift $\mathbf x$ betyr vektor; $x_i$ er tall nummer $i$ i lista. Antall tall $n$ kalles **dimensjonen**. Tre features betyr at hvert datapunkt er et punkt i et tredimensjonalt rom.

    ### 4.2 Prikkproduktet: en vektet sum

    **Metafor: karakteren din.** Sluttkarakteren regnes ut fra delkarakterer med ulik vekt:

    | | Eksamen | Prosjekt | Quiz |
    |---|---|---|---|
    | Poeng $\mathbf x$ | 80 | 90 | 70 |
    | Vekt $\mathbf w$ | 0,6 | 0,3 | 0,1 |

    Sluttresultat: $0{,}6\cdot80+0{,}3\cdot90+0{,}1\cdot70=48+27+7=82$. Gang sammen parvis, legg sammen.

    Det er **prikkproduktet** (*dot product*):

    $$
    \mathbf w\cdot\mathbf x=\sum_{i=1}^{n}w_ix_i=w_1x_1+w_2x_2+\dots+w_nx_n .
    $$

    Svaret er **ett tall**, ikke en vektor. Begge vektorene må ha like mange tall.

    Dette er akkurat det logistisk regresjon gjør (notatene likn. 2, s. 5): $z=\mathbf w\cdot\mathbf x+b$. Hver vekt $w_i$ sier hvor viktig feature $x_i$ er, og $b$ (*bias*, konstantledd) flytter resultatet opp eller ned. Notatene skriver ofte bare $\mathbf w\mathbf x$ for prikkproduktet. Notatene spør selv: «er $z$ et tall eller en vektor?» Svar: et tall.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 4.3 Matrise ganger vektor: mange prikkprodukter på én gang

    En **matrise** (*matrix*) er en tabell med tall i $m$ rader og $n$ kolonner. Vi sier at den er $m\times n$ («$m$ ganger $n$»). Hele datasettet er en matrise: $N$ datapunkter $\times$ $n$ features.

    **Matrise ganger vektor:** ta prikkproduktet av **hver rad** med vektoren. Eksempel med en $3\times2$-matrise:

    $$
    \begin{bmatrix}1&2\\0&1\\-1&3\end{bmatrix}\begin{bmatrix}2\\1\end{bmatrix}
    =\begin{bmatrix}1\cdot2+2\cdot1\\0\cdot2+1\cdot1\\-1\cdot2+3\cdot1\end{bmatrix}
    =\begin{bmatrix}4\\1\\1\end{bmatrix}.
    $$

    En $3\times2$-matrise ganger en $2\times1$-vektor gir en $3\times1$-vektor. Dette er nøyaktig regnestykket i et lag i et nevralt nettverk (notatene likn. 99, s. 37): 2 input-features, 3 noder i laget, så vektmatrisen er $3\times2$ og laget gir ut 3 tall.

    ### 4.4 Matrisemultiplikasjon og dimensjonssjekken

    To matriser ganges ved å ta prikkproduktet av **rader fra den første** med **kolonner fra den andre**. Element $(i,j)$ i svaret er rad $i$ fra $A$ prikket med kolonne $j$ fra $B$:

    $$
    \begin{bmatrix}1&2\\3&4\end{bmatrix}\begin{bmatrix}0&1\\1&0\end{bmatrix}=\begin{bmatrix}1\cdot0+2\cdot1&1\cdot1+2\cdot0\\3\cdot0+4\cdot1&3\cdot1+4\cdot0\end{bmatrix}=\begin{bmatrix}2&1\\4&3\end{bmatrix}.
    $$

    **Dimensjonssjekken** er det du trenger mest:

    $$
    \underbrace{(m\times n)}_{A}\ \underbrace{(n\times p)}_{B}=\underbrace{(m\times p)}_{AB}.
    $$

    De to **innerste** tallene må være like (de «spises opp» av prikkproduktene), og de to **ytterste** blir størrelsen på svaret. Eksempel: 100 datapunkter med 4 features ($100\times4$) ganger en vektmatrise $4\times3$ gir $100\times3$: tre nye tall for hvert datapunkt. Men $(4\times3)(100\times4)$ går ikke: $3\neq100$.

    **Transponering** $A^T$ bytter rader og kolonner, så en $m\times n$-matrise blir $n\times m$. Det brukes ofte for å få dimensjonene til å passe, som i notatenes kode `np.matmul(self.weights, x.transpose())` (s. 9).
    """)
    return


@app.cell(hide_code=True)
def _():
    exam_trap(r"""
    **Rekkefølgen betyr noe.** Generelt er $AB\neq BA$. Med matrisene over er $BA=\begin{bmatrix}3&4\\1&2\end{bmatrix}$, som er noe annet enn $AB$. Og $AB$ kan være definert selv om $BA$ ikke er det. Gjør alltid dimensjonssjekken først: *innerst like, ytterst er svaret*.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 4.5 En smakebit: egenvektorer

    En matrise ganget med en vektor gir vanligvis en vektor som peker i en **ny retning**. Men noen spesielle retninger blir bare **strukket** (eller krympet), ikke vridd. De kalles **egenvektorer** (*eigenvectors*), og strekkfaktoren kalles **egenverdien** $\lambda$ (*eigenvalue*):

    $$
    S\mathbf v=\lambda\mathbf v .
    $$

    **Eksempel fra notatene (s. 48):** $S=\begin{bmatrix}1&-1\\-1&1\end{bmatrix}$ og $\mathbf v=(1,-1)$ gir $S\mathbf v=(1+1,\,-1-1)=(2,-2)=2\mathbf v$. Retningen er den samme, bare dobbelt så lang: $\lambda=2$.

    I **PCA** (notatbok 09) er hovedkomponentene egenvektorene til dataenes kovariansmatrise (del 5.4): retningene der dataene sprer seg mest. I notatbok 09, del 3, regner du ut egenverdier og egenvektorer steg for steg.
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
    calc_4_1 = mo.ui.number(label=r"$\mathbf w\cdot\mathbf x=$")
    quiz_4_2 = mc_quiz(
        {
            "5 × 2": r"Innerst $3=3$, så produktet er definert. Ytterst står $5$ og $2$: svaret er $5\times2$.",
            "3 × 3": r"Du har tatt de **innerste** tallene. De forsvinner i prikkproduktene. Svaret får de **ytterste** tallene.",
            "5 × 3": r"Det er størrelsen på $A$ alene. Antall kolonner i svaret kommer fra $B$.",
            "Ikke definert": r"Produktet er definert når antall kolonner i $A$ er lik antall rader i $B$. Her er begge $3$.",
        },
        correct="5 × 2",
    )
    return calc_4_1, quiz_4_2


@app.cell(hide_code=True)
def _(calc_4_1):
    calc_block(
        r"**Spørsmål 4.1.** Regn ut prikkproduktet av $\mathbf w=(2,\,-1,\,0{,}5)$ og $\mathbf x=(3,\,4,\,6)$.",
        calc_4_1, 5, 0.01,
        r"""
    Gang parvis og legg sammen:

    $$\mathbf w\cdot\mathbf x=2\cdot3+(-1)\cdot4+0{,}5\cdot6=6-4+3=5 .$$
    """,
    )
    return


@app.cell(hide_code=True)
def _(quiz_4_2):
    quiz_block(r"**Spørsmål 4.2.** $A$ er en $5\times3$-matrise og $B$ er en $3\times2$-matrise. Hvilken størrelse har $AB$?", quiz_4_2)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 5. Statistikk

    ### 5.1 Gjennomsnitt og forventningsverdi

    **Gjennomsnittet** (*mean*) av $N$ tall er summen delt på antallet:

    $$
    \bar x=\frac1N\sum_{i=1}^{N}x_i .
    $$

    Streken over, $\bar x$ («x-strek»), betyr gjennomsnitt.

    **Forventningsverdien** $E[X]$ (*expected value*) er gjennomsnittet du ville fått i det lange løp, hvis du gjentok et forsøk uendelig mange ganger. For en vanlig terning: $E[X]=\tfrac16(1+2+3+4+5+6)=3{,}5$. Du får aldri $3{,}5$ på ett kast, men snittet av mange kast nærmer seg $3{,}5$. Notatene bruker $E[\cdot]$ i bias–varians-dekomposisjonen (s. 26).

    ### 5.2 Varians og standardavvik: hvor spredt er tallene?

    To klasser kan ha samme snittkarakter, men i den ene har alle fått C, mens den andre har mange A-er og mange F-er. **Variansen** (*variance*) måler spredningen: den gjennomsnittlige **kvadrerte** avstanden til gjennomsnittet.

    $$
    \operatorname{Var}(x)=\frac1N\sum_{i=1}^{N}(x_i-\bar x)^2,\qquad \text{standardavvik } \sigma=\sqrt{\operatorname{Var}(x)} .
    $$

    Vi kvadrerer for at avvik over og under snittet ikke skal nulle hverandre ut. **Standardavviket** (*standard deviation*) er roten av variansen, så det har samme enhet som dataene (kroner, cm, poeng).

    **Regneeksempel.** Tallene $2,4,4,4,5,5,7,9$.

    1. Gjennomsnitt: $\bar x=40/8=5$.
    2. Avvik fra snittet: $-3,-1,-1,-1,0,0,2,4$.
    3. Kvadrer: $9,1,1,1,0,0,4,16$. Summen er $32$.
    4. Varians: $32/8=4$. Standardavvik: $\sqrt4=2$.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.callout(mo.md(r"""
    **Del på $N$ eller $N-1$?** Det finnes to versjoner. Deler du på $N$, får du variansen til akkurat disse tallene. Deler du på $N-1$, får du **utvalgsvariansen**, som er et litt bedre anslag når tallene er et utvalg fra en større populasjon. Notatene bruker $N-1$ for kovarians (likn. 103, s. 48). For mange datapunkter er forskjellen liten.

    I koden: `np.var(x)` deler på $N$, men `df["x"].var()` i pandas deler på $N-1$. Sjekk alltid hva oppgaven bruker. I eksempelet over gir $N-1$ variansen $32/7\approx4{,}57$.
    """), kind="neutral")
    return


@app.cell(hide_code=True)
def _():
    where_used(r"""
    **Kvadratisk tap** (MSE, *mean squared error*) er gjennomsnittet av kvadrerte feil, $\frac1N\sum_i(y_i-\hat y_i)^2$. Det er samme oppskrift som variansen, bare med modellens prediksjon $\hat y_i$ i stedet for snittet $\bar x$. MSE er tapet i lineær regresjon (Emnekart §8), og kurset minimerer det med gradient descent. En direkte løsning med minste kvadrater omtales i notatbok 04, del 3.5. «Varians» i bias–varians (§8) betyr hvor mye modellen endrer seg når treningsdataene endres.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 5.3 Normalfordelingen og persentiler

    Mål høyden til tusen personer og tegn et histogram: du får en **klokkeformet** kurve. Den kalles **normalfordelingen** (*normal distribution*, også gaussisk fordeling). Den bestemmes av to tall:

    - $\mu$ («my»), midten (gjennomsnittet);
    - $\sigma$ («sigma»), bredden (standardavviket). (Ikke bland med sigmoid-funksjonen $\sigma(z)$; samme bokstav, helt ulike ting.)

    Tommelfingerregel: ca. **68 %** av dataene ligger innenfor $\mu\pm\sigma$, ca. **95 %** innenfor $\mu\pm2\sigma$ og ca. **99,7 %** innenfor $\mu\pm3\sigma$.

    En **persentil** (*percentile*) er en grense: **den 95. persentilen er verdien som 95 % av dataene er mindre enn eller lik** (notatene s. 54). Medianen er den 50. persentilen. I anomalideteksjon (Emnekart §11) setter notatene en terskel med `np.percentile(distances, 95)`: punktene med større avstand enn det, omtrent de 5 % mest ekstreme, flagges som avvik.
    """)
    return


@app.function(hide_code=True)
def normal_figure():
    """Left: standard normal density with ±1σ and ±2σ shaded. Right: histogram of skewed distances with the 95th percentile."""
    fig = Figure(figsize=(9.6, 3.8), layout="constrained")
    ax1, ax2 = fig.subplots(1, 2)
    x = np.linspace(-4, 4, 400)
    pdf = np.exp(-x**2 / 2) / np.sqrt(2 * np.pi)
    ax1.plot(x, pdf, color=COLORS[0])
    m2 = np.abs(x) <= 2
    m1 = np.abs(x) <= 1
    ax1.fill_between(x[m2], pdf[m2], color=COLORS[0], alpha=0.18, linewidth=0, label="μ ± 2σ: ca. 95 %")
    ax1.fill_between(x[m1], pdf[m1], color=COLORS[0], alpha=0.35, linewidth=0, label="μ ± σ: ca. 68 %")
    ax1.set_xticks([-3, -2, -1, 0, 1, 2, 3], ["μ−3σ", "μ−2σ", "μ−σ", "μ", "μ+σ", "μ+2σ", "μ+3σ"], fontsize=9)
    ax1.set_xlabel("verdi")
    ax1.set_ylabel("tetthet (hvor vanlig)")
    ax1.set_title("Normalfordelingen")
    ax1.set_ylim(0, 0.5)
    ax1.legend(loc="upper left", fontsize=9)

    rng = np.random.default_rng(4172)
    d = rng.gamma(shape=2.0, scale=1.0, size=1000)
    thr = np.percentile(d, 95)
    bins = np.linspace(0, d.max() + 0.1, 40)
    ax2.hist(d[d <= thr], bins=bins, color=COLORS[0], alpha=0.8, label="95 % av punktene")
    ax2.hist(d[d > thr], bins=bins, color=COLORS[1], alpha=0.9, label="over terskelen (avvik)")
    ax2.axvline(thr, color="#0b0b0b", linewidth=1.5, linestyle="--")
    ax2.text(thr + 0.15, ax2.get_ylim()[1] * 0.85, "95. persentil\n≈ " + f"{thr:.2f}".replace(".", ","), fontsize=9, color="#0b0b0b")
    ax2.set_xlabel("avstand til nærmeste klyngesenter")
    ax2.set_ylabel("antall punkter")
    ax2.set_title("Persentil som terskel for avvik")
    ax2.legend(loc="center right", fontsize=9)
    return fig


@app.cell(hide_code=True)
def _():
    mo.vstack([
        normal_figure(),
        mo.md(r"""
    *Figur 6.* Til venstre: normalfordelingen, med det mørke båndet ($\mu\pm\sigma$, ca. 68 %) og det lyse ($\mu\pm2\sigma$, ca. 95 %). Til høyre: 1000 oppdiktede avstander (skjev fordeling, ikke normal). Den stiplede linjen er den 95. persentilen. De 50 oransje punktene til høyre for den er de 5 % største avstandene. Persentilen fungerer for alle fordelinger, ikke bare normalfordelingen.
    """),
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 5.4 Kovarians: går de opp sammen?

    **Kovarians** (*covariance*) svarer på: når $x$ er over snittet sitt, er $y$ også over snittet sitt? For hvert datapunkt ganger vi de to avvikene:

    $$
    \operatorname{cov}(x,y)=\frac{1}{N-1}\sum_{k=1}^{N}(x_k-\bar x)(y_k-\bar y)\qquad\text{(notatene likn. 103)}.
    $$

    - Begge over snittet, eller begge under: produktet er **positivt**.
    - Én over og én under: produktet er **negativt**.

    Summen forteller hva som dominerer. **Positiv** kovarians: de går opp sammen (høyde og vekt). **Negativ**: når den ene går opp, går den andre ned (trening og hvilepuls). **Nær null**: ingen lineær sammenheng.

    **Regneeksempel fra notatene (s. 48).** $x_1=(1,2,3)$ og $x_2=(2,1,0)$.

    1. Snitt: $\bar x_1=2$, $\bar x_2=1$.
    2. Avvik: $x_1-\bar x_1=(-1,0,1)$ og $x_2-\bar x_2=(1,0,-1)$.
    3. Gang parvis og summer: $(-1)(1)+0\cdot0+(1)(-1)=-2$.
    4. Del på $N-1=2$: $\operatorname{cov}(x_1,x_2)=-1$. Negativ: når $x_1$ øker, minker $x_2$.

    **Kovariansmatrisen** samler alle par. På diagonalen står kovariansen til en variabel med seg selv, som er **variansen**. Her er $\operatorname{cov}(x_1,x_1)=\operatorname{cov}(x_2,x_2)=1$, så

    $$
    S=\begin{bmatrix}\operatorname{cov}(x_1,x_1)&\operatorname{cov}(x_1,x_2)\\\operatorname{cov}(x_2,x_1)&\operatorname{cov}(x_2,x_2)\end{bmatrix}=\begin{bmatrix}1&-1\\-1&1\end{bmatrix}.
    $$

    Det er matrisen fra egenvektor-eksempelet i del 4.5: PCA finner egenvektorene til akkurat denne matrisen. Kovariansens størrelse avhenger av enhetene (cm eller m), så man bruker ofte **korrelasjonen** $r$, som er kovariansen skalert til å ligge mellom $-1$ og $1$.

    Prøv selv: dra i glidebryteren og se hvordan punktene i de fire rutene bidrar.
    """)
    return


@app.function(hide_code=True)
def covariance_figure(rho, n=40, seed=7):
    """Scatter of hours studied vs exam points with target correlation rho.
    Points coloured by the sign of (x − x̄)(y − ȳ). Returns (fig, cov, r)."""
    rng = np.random.default_rng(seed)
    z1, z2 = rng.standard_normal(n), rng.standard_normal(n)
    x = 10 + 3 * z1
    y = 60 + 12 * (rho * z1 + np.sqrt(max(0.0, 1 - rho**2)) * z2)
    xm, ym = x.mean(), y.mean()
    prod = (x - xm) * (y - ym)
    cov = prod.sum() / (n - 1)
    r = cov / (x.std(ddof=1) * y.std(ddof=1))
    fig = Figure(figsize=(6.4, 4.6), layout="constrained")
    ax = fig.subplots()
    pos = prod >= 0
    ax.axvline(xm, color=INK_MUTED, linewidth=1, linestyle="--")
    ax.axhline(ym, color=INK_MUTED, linewidth=1, linestyle="--")
    ax.scatter(x[pos], y[pos], s=55, color=COLORS[0], edgecolor="#fcfcfb", linewidth=1.5,
               label=f"bidrar positivt ({pos.sum()} punkter)")
    ax.scatter(x[~pos], y[~pos], s=55, color=COLORS[1], edgecolor="#fcfcfb", linewidth=1.5,
               label=f"bidrar negativt ({(~pos).sum()} punkter)")
    ax.text(xm, 112, " x̄ (snitt)", color="#52514e", fontsize=9, va="top")
    ax.text(1.5, ym + 1, "ȳ (snitt)", color="#52514e", fontsize=9, va="bottom")
    ax.set_xlim(1, 19)
    ax.set_ylim(10, 112)
    ax.set_xlabel("x: timer lest per uke")
    ax.set_ylabel("y: poeng på prøven")
    ax.set_title(f"cov(x, y) = {cov:.1f}    korrelasjon r = {r:.2f}".replace(".", ","))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=9)
    return fig, cov, r


@app.cell(hide_code=True)
def _():
    cov_rho_slider = mo.ui.slider(-1, 1, step=0.05, value=0.7, label="**Styrken på sammenhengen**", show_value=True)
    return (cov_rho_slider,)


@app.cell(hide_code=True)
def _(cov_rho_slider):
    _fig, _cov, _r = covariance_figure(cov_rho_slider.value)
    if _r > 0.2:
        _verdict = "positiv: de går **opp sammen**. De fleste punktene ligger i rutene nede til venstre og oppe til høyre."
    elif _r < -0.2:
        _verdict = "negativ: når den ene går opp, går den andre **ned**. De fleste punktene ligger oppe til venstre og nede til høyre."
    else:
        _verdict = "nær null: positive og negative bidrag **nuller hverandre ut**. Ingen tydelig lineær sammenheng."
    mo.hstack([
        mo.vstack([
            cov_rho_slider,
            mo.md(rf"""
    $\operatorname{{cov}}(x,y)={tex(_cov, 1)}$

    Korrelasjon $r={tex(_r, 2)}$

    Kovariansen er {_verdict}
    """),
        ], gap=1),
        mo.vstack([
            _fig,
            mo.md(r"""
    *Figur 7.* De stiplede linjene er gjennomsnittene og deler planet i fire ruter. Blå punkter har begge avvik med samme fortegn (produkt $>0$), oransje har motsatt fortegn (produkt $<0$). Kovariansen er summen av alle produktene delt på $N-1$.
    """),
        ]),
    ], justify="start", gap=2, widths=[1, 2])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### Test deg selv (del 5)
    """)
    return


@app.cell(hide_code=True)
def _():
    calc_5_1 = mo.ui.number(label=r"$\sigma=$")
    quiz_5_2 = mc_quiz(
        {
            "Negativ": r"Når $x$ er over snittet, er $y$ under, og omvendt. Da er produktet $(x_k-\bar x)(y_k-\bar y)$ negativt for nesten alle punkter, og summen blir negativ.",
            "Positiv": r"Positiv kovarians betyr at begge er over (eller under) snittet samtidig. Her går de i hver sin retning.",
            "Null": r"Null betyr at positive og negative bidrag nuller hverandre ut, altså ingen lineær sammenheng. Her er det en tydelig sammenheng, bare motsatt vei.",
            "Kan ikke avgjøres uten å vite enhetene": r"Enhetene påvirker **størrelsen** på kovariansen, ikke **fortegnet**. Fortegnet avgjøres av om avvikene har samme eller motsatt fortegn.",
        },
        correct="Negativ",
    )
    quiz_5_3 = mc_quiz(
        {
            "Ca. 95 %": r"Tommelfingerregelen 68–95–99,7: ca. 95 % ligger innenfor to standardavvik fra midten.",
            "Ca. 68 %": r"68 % er andelen innenfor **ett** standardavvik, $\mu\pm\sigma$.",
            "Ca. 50 %": r"Halvparten ligger under $\mu$ (og halvparten over). Innenfor $\mu\pm2\sigma$ ligger langt mer.",
            "100 %": r"Normalfordelingen har haler som strekker seg uendelig langt ut. Litt under 5 % ligger utenfor $\mu\pm2\sigma$.",
        },
        correct="Ca. 95 %",
    )
    return calc_5_1, quiz_5_2, quiz_5_3


@app.cell(hide_code=True)
def _(calc_5_1):
    calc_block(
        r"**Spørsmål 5.1.** Finn standardavviket til tallene $1,1,7,7$. Del på $N$.",
        calc_5_1, 3, 0.01,
        r"""
    1. Snitt: $\bar x=(1+1+7+7)/4=4$.
    2. Avvik: $-3,-3,3,3$. Kvadrert: $9,9,9,9$, sum $36$.
    3. Varians: $36/4=9$. Standardavvik: $\sigma=\sqrt9=3$.

    Svarte du $9$? Det er variansen. Standardavviket er roten av den.
    """,
        hint="Regn variansen først, og husk å ta kvadratroten til slutt.",
    )
    return


@app.cell(hide_code=True)
def _(quiz_5_2):
    quiz_block(
        r"**Spørsmål 5.2.** For en gruppe personer er $x$ antall treningstimer per uke og $y$ hvilepuls. De som trener mer enn snittet, har nesten alltid lavere puls enn snittet. Hvilket fortegn har $\operatorname{cov}(x,y)$?",
        quiz_5_2,
    )
    return


@app.cell(hide_code=True)
def _(quiz_5_3):
    quiz_block(r"**Spørsmål 5.3.** Omtrent hvor stor andel av en normalfordeling ligger innenfor $\mu\pm2\sigma$?", quiz_5_3)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 6. Notasjon: å lese formlene i notatene

    ### 6.1 Sum $\sum$ og produkt $\prod$

    $\sum$ (stor gresk S, «sigma») betyr **legg sammen**. Les den som en løkke:

    $$
    \sum_{i=1}^{4}i=1+2+3+4=10 .
    $$

    Under står startverdien ($i=1$), over står sluttverdien ($4$), og til høyre står det som legges sammen. $\sum_{i=1}^n w_ix_i$ er prikkproduktet fra del 4.

    $\prod$ (stor gresk P, «pi») betyr **gang sammen**: $\prod_{i=1}^{3}i=1\cdot2\cdot3=6$. Likelihooden for hele datasettet er et produkt $\prod_i p_i$, og logaritmen gjør den om til en sum: $\ln\prod_i p_i=\sum_i\ln p_i$ (del 2.3).

    ### 6.2 $\min$ og $\arg\min$

    Se på $L(w)=(w-3)^2+1$. Den laveste verdien er $1$, og den nås når $w=3$.

    - $\min_w L(w)=1$: **hvor lavt** kommer vi? (en verdi)
    - $\arg\min_w L(w)=3$: **hvor** er vi da? (et punkt, «argumentet»)

    Notatene skriver treningen som $\hat\theta=\arg\min_\theta\frac1N\sum_iL(\dots)$ (likn. 12, s. 7): vi vil ha **parametrene** som gir lavest tap, ikke selve tapet. På samme måte betyr $\arg\max$ «hvilket alternativ gir størst verdi», for eksempel hvilken klasse som får høyest sannsynlighet, eller hvilken handling som har høyest $Q$-verdi i reinforcement learning.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 6.3 Mengder

    En **mengde** (*set*) er en samling ting uten rekkefølge, skrevet med krøllparenteser: $N=\{1,2,3\}$.

    | Symbol | Betyr | Eksempel med $A=\{1,2\}$, $B=\{2,3\}$ |
    |---|---|---|
    | $x\in A$ | $x$ er med i $A$ | $1\in A$ |
    | $A\cup B$ | union: alt som er i minst én av dem | $\{1,2,3\}$ |
    | $A\cap B$ | snitt: det som er i begge | $\{2\}$ |
    | $A\setminus B$ | $A$ minus $B$: det i $A$ som ikke er i $B$ | $\{1\}$ |
    | $S\subseteq A$ | $S$ er en delmengde av $A$ (alt i $S$ er også i $A$) | $\{2\}\subseteq A$ |
    | $\lvert A\rvert$ | antall elementer | $\lvert A\rvert=2$ |
    | $\varnothing$ | den tomme mengden | $\varnothing\subseteq A$ alltid |

    **Delmengder av $\{2,3\}$:** $\varnothing,\ \{2\},\ \{3\},\ \{2,3\}$. Fire stykker. En mengde med $k$ elementer har $2^k$ delmengder.

    ### 6.4 Fakultet og binomialkoeffisient

    **Fakultet** (*factorial*) $n!$ er produktet av alle hele tall fra $1$ til $n$: $3!=3\cdot2\cdot1=6$, $4!=24$. Det teller **hvor mange rekkefølger** $n$ ting kan stilles opp i. Tre venner kan stille seg i kø på $3!=6$ måter. Vi definerer $0!=1$ (det finnes nøyaktig én måte å stille opp ingen ting på).

    **Binomialkoeffisienten** $\binom nk=\dfrac{n!}{k!\,(n-k)!}$ teller hvor mange måter du kan **velge** $k$ ting blant $n$, når rekkefølgen ikke betyr noe: $\binom42=\frac{24}{2\cdot2}=6$.

    **Alt samlet: Shapley-formelen** (notatene likn. 116, s. 70), som du lærer i XAI-delen:

    $$
    \phi_i(v)=\sum_{S\subseteq N\setminus\{i\}}\frac{|S|!\,(|N|-|S|-1)!}{|N|!}\,\bigl(v(S\cup\{i\})-v(S)\bigr).
    $$

    Les den bit for bit: summen går over alle **delmengder** $S$ av spillerne **uten** spiller $i$. For hver $S$ ser vi hvor mye verdien øker når $i$ blir med ($v(S\cup\{i\})-v(S)$), og vekter med en brøk av **fakulteter**. Med tre spillere, $N=\{1,2,3\}$ og $i=1$, går summen over $S=\varnothing,\{2\},\{3\},\{2,3\}$, og vektene blir $\tfrac13,\tfrac16,\tfrac16,\tfrac13$, som summerer til $1$.

    Fakultet dukker også opp i k-means (notatene s. 44): sannsynligheten for at $k$ tilfeldige startpunkter havner i $k$ ulike klynger er $k!/k^k$. For $k=3$: $6/27\approx0{,}22$.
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
    calc_6_1 = mo.ui.number(label=r"$\sum_{i=1}^{3} i^2=$")
    quiz_6_2 = mc_quiz(
        {
            "3": r"$\arg\min$ spør **hvor** minimumet er. $L$ er minst når $(w-3)^2=0$, altså $w=3$.",
            "1": r"$1$ er den minste **verdien**, $\min_w L(w)$. $\arg\min$ spør etter $w$-en som gir den.",
            "0": r"$L(0)=(0-3)^2+1=10$, som ikke er minst. Kanskje du tenkte at minimum alltid er i $0$?",
            "(3, 1)": r"$\arg\min$ gir bare stedet ($w=3$), ikke verdien i tillegg. Paret $(3,1)$ er bunnpunktet på grafen.",
        },
        correct="3",
    )
    calc_6_3 = mo.ui.number(label="Vekten =")
    return calc_6_1, calc_6_3, quiz_6_2


@app.cell(hide_code=True)
def _(calc_6_1):
    calc_block(
        r"**Spørsmål 6.1.** Regn ut $\displaystyle\sum_{i=1}^{3} i^2$.",
        calc_6_1, 14, 0.01,
        r"""
    Sett inn $i=1,2,3$ og legg sammen: $1^2+2^2+3^2=1+4+9=14$.
    """,
    )
    return


@app.cell(hide_code=True)
def _(quiz_6_2):
    quiz_block(r"**Spørsmål 6.2.** $L(w)=(w-3)^2+1$. Hva er $\arg\min_w L(w)$?", quiz_6_2)
    return


@app.cell(hide_code=True)
def _(calc_6_3):
    calc_block(
        r"**Spørsmål 6.3.** I Shapley-formelen med $|N|=3$ spillere: hva er vekten $\dfrac{|S|!\,(|N|-|S|-1)!}{|N|!}$ for den tomme koalisjonen $S=\varnothing$? Svar med tre desimaler.",
        calc_6_3, 1 / 3, 0.005,
        r"""
    $|S|=0$, så telleren er $0!\cdot(3-0-1)!=1\cdot2!=2$. Nevneren er $3!=6$.

    $$\frac{0!\cdot2!}{3!}=\frac{1\cdot2}{6}=\frac13\approx0{,}333 .$$

    Fikk du $0$? Da satte du $0!=0$. Husk at $0!=1$.
    """,
        hint="Husk at 0! = 1, ikke 0.",
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 7. Python-verktøykassen: nok til å lese koden

    Eksamen har spørsmål der du får en kodesnutt og må si hva den gjør. Du trenger ikke kunne skrive alt selv, men du må kunne **lese** det. Her er de tre verktøyene kurset bruker. Koden under er synlig og kjører; resultatet står under hver celle.

    ### 7.1 numpy: regn på hele lister på én gang

    `numpy` (importert som `np`) har **arrays**: lister med tall der regneoperasjoner gjelder alle elementene samtidig (*vektorisering*). Ingen `for`-løkke trengs.
    """)
    return


@app.cell
def _():
    # np (numpy) er allerede importert øverst i notatboken: import numpy as np
    alder = np.array([22, 38, 26, 35])  # én feature for fire passasjerer
    print("shape:", alder.shape)  # (4,)  -> fire tall
    print("delt på 10:", alder / 10)  # gjelder alle elementene
    print("snitt:", alder.mean(), " std:", alder.std())  # std deler på N

    eldre_enn_30 = alder > 30  # boolsk maske: True/False per element
    print("maske:", eldre_enn_30, " -> utvalg:", alder[eldre_enn_30])

    X_demo = np.array([[1.0, 2.0], [0.0, 1.0], [-1.0, 3.0]])  # 3 datapunkter, 2 features: shape (3, 2)
    w_demo = np.array([2.0, 1.0])  # én vekt per feature: shape (2,)
    z_demo = X_demo @ w_demo  # @ er matrisemultiplikasjon: (3,2) @ (2,) -> (3,)
    p_demo = 1 / (1 + np.exp(-z_demo))  # sigmoid på alle tre samtidig
    print("z = X @ w:", z_demo, " sigmoid:", p_demo.round(3))
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Legg merke til at `X_demo @ w_demo` gir $(4,1,1)$, akkurat som regneeksempelet i del 4.3. `.shape` forteller dimensjonene: `(3, 2)` betyr 3 rader og 2 kolonner. Rader er **datapunkter**, kolonner er **features**.

    ### 7.2 pandas: tabeller med navn på kolonnene

    `pandas` (importert som `pd`) har **DataFrame**, en tabell der kolonnene har navn, som et regneark.
    """)
    return


@app.cell
def _():
    # pd (pandas) er allerede importert øverst: import pandas as pd
    df_demo = pd.DataFrame({
        "alder": [22, 38, 26, 35],
        "pris": [7.25, 71.28, 7.93, 53.10],
        "overlevde": [0, 1, 1, 1],
    })
    X_df = df_demo.drop(columns="overlevde")  # features: alle kolonner unntatt target
    y_df = df_demo["overlevde"]  # target: kolonnen vi vil predikere
    print("X:", X_df.shape, " y:", y_df.shape)  # (4, 2) og (4,)
    df_demo.describe().round(2)  # oppsummering per kolonne: antall, snitt, std, min, persentiler, maks
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    `describe()` viser blant annet `25%`, `50%` og `75%`: persentilene fra del 5.3. Merk at `std` i pandas deler på $N-1$.

    ### 7.3 scikit-learn: mønsteret `fit` / `predict` / `transform`

    Alle modeller og verktøy i `sklearn` følger samme oppskrift (notatene s. 9 sier selv at `fit` og `predict` er så standard at du bør bruke de navnene):

    | Metode | Hva den gjør |
    |---|---|
    | `modell = Klasse(...)` | Lager et tomt objekt. Argumentene er **hyperparametre** (innstillinger du velger selv). |
    | `.fit(X_train, y_train)` | **Lærer** fra treningsdata (finner vektene). |
    | `.predict(X_test)` | Bruker det som er lært til å gi svar på nye data. |
    | `.transform(X)` | For forbehandlere (som en skalerer): bruker en omregning som er lært med `fit`. |
    | `.fit_transform(X)` | `fit` og `transform` i ett. **Bare på treningsdata.** |
    """)
    return


@app.cell
def _():
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    rng_demo = np.random.default_rng(0)
    X_tr = rng_demo.normal(size=(20, 2)) * [10, 1] + [50, 0]  # 20 treningspunkter, 2 features
    y_tr = (X_tr[:, 0] + 10 * X_tr[:, 1] > 50).astype(int)
    X_te = rng_demo.normal(size=(5, 2)) * [10, 1] + [50, 0]  # 5 nye testpunkter

    scaler = StandardScaler()
    scaler.fit(X_tr)  # lærer snitt og standardavvik fra TRENINGSdata
    X_tr_s = scaler.transform(X_tr)  # samme omregning ...
    X_te_s = scaler.transform(X_te)  # ... på testdata. Ingen ny fit på test!

    model = LogisticRegression()
    model.fit(X_tr_s, y_tr)  # lærer vektene w og b
    print("prediksjoner på test:", model.predict(X_te_s))
    print("sannsynlighet for klasse 1:", model.predict_proba(X_te_s)[:, 1].round(2))
    return


@app.cell(hide_code=True)
def _():
    exam_trap(r"""
    Skaleren skal **`fit`-es bare på treningsdata**, og så brukes (`transform`) på både train og test. Kaller du `fit` eller `fit_transform` på testdata, lekker informasjon fra testsettet inn i modellen (*data leakage*). Dette er et yndet eksamenstema, og det er hovedtemaet i notatbok 01.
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
            "(100, 4)": r"Rader er datapunkter (100), kolonner er features (4 igjen etter at target er fjernet).",
            "(4, 100)": r"Konvensjonen er motsatt: **rader** er datapunkter, **kolonner** er features. Det er derfor koden i notatene skriver `x.shape = datapunkter, features`.",
            "(100, 5)": r'`drop(columns="overlevde")` fjerner target-kolonnen, så det er 4 features igjen, ikke 5.',
            "(400,)": r"`to_numpy()` beholder tabellformen (2D). En flat liste på 400 tall får du bare om du ber om det, f.eks. med `.ravel()`.",
        },
        correct="(100, 4)",
    )
    quiz_7_2 = mc_quiz(
        {
            "Andelen prediksjoner som er riktige (accuracy)": r"`y_true == y_pred` gir `True`/`False` per datapunkt. Gjennomsnittet av slike verdier er andelen `True` (True teller som 1, False som 0). Notatene bruker nettopp denne linjen på s. 9.",
            "Gjennomsnittlig feil per datapunkt": r"Det ville vært `np.mean(np.abs(y_true - y_pred))` eller lignende. `==` sammenligner, det trekker ikke fra.",
            "Gjennomsnittet av prediksjonene": r"Det er `np.mean(y_pred)`. Her sammenlignes prediksjonene først med fasiten.",
            "True hvis alle prediksjonene er riktige, ellers False": r"Det er `np.all(y_true == y_pred)`. `np.mean` gir et tall mellom 0 og 1, ikke en sannhetsverdi.",
        },
        correct="Andelen prediksjoner som er riktige (accuracy)",
    )
    return quiz_7_1, quiz_7_2


@app.cell(hide_code=True)
def _(quiz_7_1):
    quiz_block(
        r"""**Spørsmål 7.1.** En DataFrame `df` har 100 rader og 5 kolonner, der én kolonne er `"overlevde"`. Hva er `X.shape` etter

    ```python
    X = df.drop(columns="overlevde").to_numpy()
    ```
    """,
        quiz_7_1,
    )
    return


@app.cell(hide_code=True)
def _(quiz_7_2):
    quiz_block(
        r"""**Spørsmål 7.2.** `y_true` og `y_pred` er numpy-arrays med 0 og 1. Hva regner denne linjen ut?

    ```python
    np.mean(y_true == y_pred)
    ```
    """,
        quiz_7_2,
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Eksamenstrening

    Eksamen i TDT4172 er flervalg, de fleste med fire alternativer og ett riktig svar. Det finnes ingen eksamensoppgaver som bare handler om forkunnskapene, men de dukker opp **inni** nesten alle regneoppgavene. Spørsmålene under er laget i samme stil. Regneoppgavene har tallsvar, så du øver på selve regningen.

    **Strategitips** (Emnekart §17): I 2025 ga riktig svar $+2{,}5$ og feil svar $-0{,}83$. Blind gjetting lønner seg da ikke i snitt, men kan du stryke ett alternativ med sikkerhet, lønner det seg å svare.
    """)
    return


@app.cell(hide_code=True)
def _():
    exam_1 = mo.ui.number(label="$g'(1)=$")
    exam_2 = mc_quiz(
        {
            "0,25": r"$\sigma(0)=\tfrac12$, så $\sigma'(0)=\tfrac12(1-\tfrac12)=\tfrac14$. Det er den største stigningen sigmoid har.",
            "0,5": r"$0{,}5$ er **funksjonsverdien** $\sigma(0)$, ikke stigningen. Bruk $\sigma'(z)=\sigma(z)(1-\sigma(z))$.",
            "1": r"Stigningen til sigmoid er aldri større enn $0{,}25$. Kanskje du tenkte på den deriverte av $z$ selv?",
            "0": r"Sigmoid er aldri helt flat. Den er tvert imot **brattest** i $z=0$ (se figur 2).",
        },
        correct="0,25",
    )
    exam_3 = mo.ui.number(label=r"$\log_2(\text{likelihood})=$")
    exam_4 = mo.ui.number(label=r"$P(\text{spam}\mid\text{«gratis»})=$")
    exam_5 = mo.ui.number(label="$z=$")
    exam_6 = mc_quiz(
        {
            "3 × 4": r"$W\mathbf x$ må gi $3\times1$ og $\mathbf x$ er $4\times1$. Da må $W$ være $3\times4$: $(3\times4)(4\times1)=(3\times1)$. Som i notatene likn. 99, der 2 input og 3 noder gir $3\times2$.",
            "4 × 3": r"Med $4\times3$ ville $W\mathbf x$ kreve at $\mathbf x$ har 3 rader, men den har 4. Dimensjonssjekken: innerst må være like. (I kode skrives det ofte omvendt, `X @ W` med $W$ som $4\times3$, så les alltid hvilken rekkefølge formelen bruker.)",
            "3 × 1": r"Det er størrelsen på **resultatet** $W\mathbf x$, ikke på vektmatrisen.",
            "4 × 4": r"Da ville laget gitt ut 4 tall, men det har 3 noder. Antall rader i $W$ = antall noder i laget.",
        },
        correct="3 × 4",
    )
    exam_7 = mo.ui.number(label=r"$\operatorname{Var}(x)=$")
    exam_8 = mc_quiz(
        {
            "Variansen til hver feature": r"$\operatorname{cov}(x_i,x_i)=\operatorname{Var}(x_i)$. Notatene s. 48: «de diagonale elementene … er bare varianser».",
            "Kovariansen mellom alle par av ulike features": r"Kovariansen mellom **ulike** features står **utenfor** diagonalen.",
            "Alltid 1": r"Det gjelder **korrelasjons**matrisen, der alt er skalert. I kovariansmatrisen står variansene, som kan være hvilke som helst positive tall.",
            "Egenverdiene til matrisen": r"Egenverdiene må regnes ut (f.eks. med $\det(S-\lambda I)=0$). De står ikke rett på diagonalen, med mindre matrisen er diagonal.",
        },
        correct="Variansen til hver feature",
    )
    exam_9 = mc_quiz(
        {
            "Fordi ln er strengt voksende, så den samme θ gir maksimum": r"Logaritmen endrer verdien, men ikke **hvor** maksimumet ligger: $\arg\max_\theta L=\arg\max_\theta\ln L$. I tillegg blir produktet en sum.",
            "Fordi ln gjør likelihooden konveks": r"Det er ikke grunnen notatene gir, og det er ikke sant generelt at logaritmen gjør en funksjon konveks. Grunnen er monotonitet (og at produkt blir sum).",
            "Fordi log-likelihood og likelihood har samme verdi": r"Verdiene er forskjellige (f.eks. $L=0{,}08$ men $\ln L\approx-2{,}53$). Det er bare **plasseringen** av maksimumet som er lik.",
            "Fordi ln fjerner støy fra dataene": r"Logaritmen gjør ingenting med dataene. Den er bare en omskriving av funksjonen vi optimerer.",
        },
        correct="Fordi ln er strengt voksende, så den samme θ gir maksimum",
    )
    exam_10 = mc_quiz(
        {
            "Omtrent 5 % av datapunktene, de med størst avstand": r"Den 95. persentilen er verdien som 95 % av avstandene er mindre enn eller lik. Strengt større enn den er derfor omtrent de øverste 5 %.",
            "Omtrent 95 % av datapunktene": r"Det er motsatt: 95 % ligger **under** terskelen. Bare de som er større, flagges.",
            "Alle punkter med avstand større enn 95": r"`95` er en prosentandel, ikke en avstand. Terskelen er en avstand som regnes ut fra dataene.",
            "Punkter med avstand større enn 95 % av den største avstanden": r"Persentilen bygger på **rangering** av alle punktene, ikke på en brøkdel av maksimum.",
        },
        correct="Omtrent 5 % av datapunktene, de med størst avstand",
    )
    return (
        exam_1,
        exam_10,
        exam_2,
        exam_3,
        exam_4,
        exam_5,
        exam_6,
        exam_7,
        exam_8,
        exam_9,
    )


@app.cell(hide_code=True)
def _(exam_1):
    calc_block(
        r"**E1.** La $g(w)=(2w-1)^2$. Hva er $g'(1)$?",
        exam_1, 4, 0.01,
        r"""
    Kjerneregelen med indre $u=2w-1$ ($u'=2$) og ytre $u^2$ (derivert $2u$):

    $$g'(w)=2(2w-1)\cdot2=4(2w-1),\qquad g'(1)=4\cdot1=4 .$$
    """,
        hint="Ytre derivert ganger indre derivert.",
    )
    return


@app.cell(hide_code=True)
def _(exam_2):
    quiz_block(r"**E2.** Hva er den deriverte av sigmoid-funksjonen, $\sigma'(z)$, i $z=0$?", exam_2)
    return


@app.cell(hide_code=True)
def _(exam_3):
    calc_block(
        r"**E3.** En modell gir sannsynlighetene $0{,}5$, $0{,}25$ og $0{,}5$ til riktig klasse for tre datapunkter. Likelihooden er produktet av dem. Hva er $\log_2$ av likelihooden?",
        exam_3, -4, 0.01,
        r"""
    Logaritmen av et produkt er summen av logaritmene:

    $$\log_2(0{,}5\cdot0{,}25\cdot0{,}5)=\log_2 0{,}5+\log_2 0{,}25+\log_2 0{,}5=-1-2-1=-4 .$$

    ($0{,}5=2^{-1}$ og $0{,}25=2^{-2}$.) Kontroll: produktet er $0{,}0625=2^{-4}$.
    """,
        hint="Gjør produktet om til en sum, og husk at 0,5 = 2⁻¹.",
    )
    return


@app.cell(hide_code=True)
def _(exam_4):
    calc_block(
        r"""**E4.** 200 e-poster er sortert slik:

    | | Inneholder «gratis» | Inneholder ikke «gratis» | Sum |
    |---|---|---|---|
    | **Spam** | 40 | 10 | 50 |
    | **Ikke spam** | 20 | 130 | 150 |

    Hva er $P(\text{spam}\mid\text{«gratis»})$? Svar med tre desimaler.""",
        exam_4, 40 / 60, 0.005,
        r"""
    «Gitt at e-posten inneholder "gratis"» betyr at vi zoomer inn på den kolonnen: $40+20=60$ e-poster. Av dem er 40 spam.

    $$P(\text{spam}\mid\text{«gratis»})=\frac{40}{60}\approx0{,}667 .$$

    Vanlige feil: $40/50=0{,}8$ er $P(\text{«gratis»}\mid\text{spam})$, motsatt betingelse. $40/200=0{,}2$ er den simultane sannsynligheten.
    """,
        hint="Hvilken gruppe står bak streken? Tell bare e-postene i den gruppen.",
    )
    return


@app.cell(hide_code=True)
def _(exam_5):
    calc_block(
        r"**E5.** En logistisk regresjonsmodell har vekter $\mathbf w=(0{,}5,\,-1,\,2)$ og $b=1$. Et datapunkt har $\mathbf x=(4,\,1,\,0{,}5)$. Hva er $z=\mathbf w\cdot\mathbf x+b$?",
        exam_5, 3, 0.01,
        r"""
    $$z=0{,}5\cdot4+(-1)\cdot1+2\cdot0{,}5+1=2-1+1+1=3 .$$

    Modellens prediksjon blir $\sigma(3)\approx0{,}95$. Glemte du $b$, fikk du $2$.
    """,
    )
    return


@app.cell(hide_code=True)
def _(exam_6):
    quiz_block(
        r"**E6.** Et nevralt nett har 4 input-features og et skjult lag med 3 noder. Laget regner ut $\mathbf a=g(W\mathbf x+\mathbf b)$, der $\mathbf x$ er en $4\times1$-vektor. Hvilken dimensjon har vektmatrisen $W$?",
        exam_6,
    )
    return


@app.cell(hide_code=True)
def _(exam_7):
    calc_block(
        r"**E7.** Finn variansen til tallene $1,3,5,7$. Del på $N$.",
        exam_7, 5, 0.01,
        r"""
    1. Snitt: $\bar x=16/4=4$.
    2. Avvik: $-3,-1,1,3$. Kvadrert: $9,1,1,9$, sum $20$.
    3. Varians: $20/4=5$.

    Med $N-1$ (utvalgsvarians) ville svaret vært $20/3\approx6{,}67$. Les alltid hvilken versjon oppgaven ber om.
    """,
    )
    return


@app.cell(hide_code=True)
def _(exam_8):
    quiz_block(r"**E8.** Hva står på diagonalen i kovariansmatrisen til et datasett?", exam_8)
    return


@app.cell(hide_code=True)
def _(exam_9):
    quiz_block(r"**E9.** I logistisk regresjon maksimerer vi $\ln L(\theta)$ i stedet for likelihooden $L(\theta)$. Hvorfor gir det de samme parametrene?", exam_9)
    return


@app.cell(hide_code=True)
def _(exam_10):
    quiz_block(
        r"""**E10.** `distances` inneholder avstanden fra hvert datapunkt til nærmeste klyngesenter. Hvilke punkter flagges som avvik?

    ```python
    threshold = np.percentile(distances, 95)
    outliers = distances > threshold
    ```
    """,
        exam_10,
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Det viktigste å huske

    - **Den deriverte** er stigningen i et punkt. Regler: $(x^n)'=nx^{n-1}$, $(e^x)'=e^x$, $(\ln x)'=1/x$.
    - **Kjerneregelen:** ytre derivert ganger indre derivert, som tannhjul i en kjede. Den er motoren i backpropagation.
    - **Sigmoid:** $\sigma(z)=1/(1+e^{-z})$ og $\sigma'(z)=\sigma(z)(1-\sigma(z))$, største verdi $0{,}25$ i $z=0$.
    - **Gradienten** peker brattest oppover. Gradient descent går i retning $-\nabla L$. Bare konvekse funksjoner gir garantert globalt minimum.
    - **Logaritmer** gjør produkt til sum, bevarer hvor maksimumet ligger, og $-\ln p$ blir enorm når $p\to0$. $\ln$ har grunntall $e$, $\log_2$ grunntall $2$.
    - **Betinget sannsynlighet** $P(A\mid B)$: zoom inn på gruppen $B$. $P(A\mid B)\neq P(B\mid A)$. Uavhengig betyr $P(A\cap B)=P(A)P(B)$.
    - **Prikkprodukt** $\mathbf w\cdot\mathbf x=\sum_iw_ix_i$ er en vektet sum og gir ett tall. **Dimensjonssjekk:** $(m\times n)(n\times p)=(m\times p)$.
    - **Varians** er snittet av kvadrerte avvik, **standardavvik** er roten. **Kovarians** sier om to variabler går opp sammen; diagonalen i kovariansmatrisen er variansene.
    - **Persentil:** den 95. persentilen er verdien 95 % av dataene er mindre enn eller lik.
    - **$\arg\min$** gir stedet, $\min$ gir verdien. $0!=1$.
    - **sklearn:** `fit` på train, `transform`/`predict` på test.

    ## Sjekkliste (Emnekart §2)

    Kryss av når du klarer punktet uten å se på eksemplene:

    - [ ] Jeg kan derivere med kjerneregelen og bruke $(\ln x)'=1/x$ (del 1, spørsmål 1.1, E1).
    - [ ] Jeg kan utlede $\sigma'(z)=\sigma(z)(1-\sigma(z))$ (del 1.5, E2).
    - [ ] Jeg kan finne partielle deriverte og forklare hva gradienten peker mot (del 1.6, spørsmål 1.2).
    - [ ] Jeg vet hva konveks betyr, og hva lokalt og globalt minimum er (del 1.7).
    - [ ] Jeg kan logaritmereglene, forskjellen på $\ln$ og $\log_2$, og hvorfor monotonitet gjør at $\arg\max$ ikke endres (del 2, spørsmål 2.1–2.3, E3, E9).
    - [ ] Jeg kan regne betinget og simultan sannsynlighet fra en tabell og sjekke uavhengighet (del 3, spørsmål 3.1–3.3, E4).
    - [ ] Jeg kan regne prikkprodukt og matrise ganger vektor, og gjøre dimensjonssjekken (del 4, spørsmål 4.1–4.2, E5, E6).
    - [ ] Jeg vet hva en egenvektor er i én setning (del 4.5).
    - [ ] Jeg kan regne gjennomsnitt, varians og standardavvik, og vet hva forventningsverdi er (del 5, spørsmål 5.1, E7).
    - [ ] Jeg kjenner normalfordelingen og vet hva en persentil er (del 5.3, spørsmål 5.3, E10).
    - [ ] Jeg kan regne kovarians og vet hva som står i kovariansmatrisen (del 5.4, spørsmål 5.2, E8).
    - [ ] Jeg kan lese $\sum$, $\prod$, $\arg\min$, mengdenotasjon og fakultet, også i Shapley-formelen (del 6, spørsmål 6.1–6.3).
    - [ ] Jeg kan lese enkel numpy-, pandas- og sklearn-kode (del 7, spørsmål 7.1–7.2).

    ## Neste steg

    Gå videre til **notatbok 01** (Emnekart §3: data, preprosessering og lekkasje). Der bruker du `fit`/`transform` fra del 7 for alvor. I **notatbok 02** (logistisk regresjon) kommer sigmoid, logaritmer, kjerneregelen og gradienten sammen: du skal utlede gradienten $(\hat y-y)x_j$ og ta et gradient descent-steg for hånd. Kom tilbake hit når du trenger å friske opp noe.
    """)
    return


if __name__ == "__main__":
    app.run()
