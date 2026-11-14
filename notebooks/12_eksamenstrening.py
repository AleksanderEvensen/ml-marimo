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
    # 12 Eksamenstrening: generalprøven

    Du har gått gjennom hele pensum i notatbok 00–11. Denne siste notatboken lærer deg ikke noe nytt fagstoff. Den er **generalprøven** før eksamen: som en fotballkamp mot reservelaget uka før cupfinalen. Du øver på formatet, på poengreglene, på fellene og på regnestykkene, slik at ingenting overrasker deg på eksamensdagen.

    **Hva lærer du her?**

    - Hvordan eksamen er bygd opp, og hva poengreglene $+2{,}5$ / $-0{,}83$ / $0$ og **null-grensen** betyr for når du bør svare og når du bør la stå blankt.
    - Hvor poengene ligger: hvilke temaer som har gitt flest spørsmål de to siste årene.
    - De gjentakende **fellene** i alle temaene, regelen om «alltid / garantert / kun / aldri», og hvordan du velger det mest presise av to nesten riktige svar.
    - Formlene og tallene du må kunne utenat, fordi du ikke får noe formelark.
    - Tolv nye regneoppgaver i eksamensstil, med full løsning.
    - En **hel prøveeksamen** i 2025-formatet: 40 nye spørsmål med ekte poengregler, poengsum og karakter, pluss en bonusdel om XAI i 2024-stil.
    - En repetisjonsplan for den siste uka.

    | | |
    |---|---|
    | **Emnekart** | §17 «Eksamensformat og strategi». Støtte fra §16 (koblinger på tvers), §18 (hull i notatene) og §20 (læringsrekkefølge). Spørsmålene dekker §3–§15. |
    | **Notatene** | Hele notatene (s. 3–79). Hvert spørsmål viser til notatboken og delen der temaet er forklart. |
    | **Eksamenene** | `2024-exam-solutions.pdf` (E24) og `2025-exam-solutions.pdf` (E25) i `source-material/`. De ekte spørsmålene er allerede brukt i notatbok 01–11; her er alle spørsmålene **nye**. |
    | **Forkunnskaper** | Notatbok 00–11. Står du fast, følg henvisningen til notatboken i forklaringen. |

    **Slik bruker du notatboken.** Les del 1–4 først (strategi, temavekt, feller og formler). Regn så del 5 med kalkulator. Ta prøveeksamen i del 6 **på tid og uten hjelp**, akkurat som på eksamen. Bruk til slutt resultatet og planen i del 7 til å bestemme hva du skal repetere.

    **Slik fungerer quizene.** Velger du et alternativ, får du straks vite om det er riktig, **og hvorfor**. På regneoppgaver skriver du inn et tall (bruk punktum som desimaltegn, for eksempel `0.75`) og kan åpne «Vis løsning». Prøveeksamen i del 6 er annerledes: der får du ingen tilbakemelding før du trykker «Lever», som på ekte.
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
def sigmoid(z):
    """The sigmoid (logistic) function σ(z) = 1 / (1 + e^(-z)) (notes eq. 3)."""
    return 1.0 / (1.0 + np.exp(-z))


@app.function(hide_code=True)
def guess_ev(eliminated, right=2.5, wrong=0.83):
    """Expected points (E25 rules) for one guessed question with 4 options,
    after striking `eliminated` wrong options and guessing among the rest."""
    p = 1 / (4 - eliminated)
    return p * right - (1 - p) * wrong


@app.function(hide_code=True)
def group_distribution(sure, guesses, eliminated, right=2.5, wrong=0.83):
    """One E25 group of 4: `sure` certain right answers, `guesses` guessed questions
    (each with `eliminated` options struck), the rest blank.
    Returns (number of right guesses, raw group score, score after the zero floor,
    probability) as numpy arrays, one entry per possible number of right guesses."""
    from math import comb

    p = 1 / (4 - eliminated)
    c = np.arange(guesses + 1)
    probs = np.array([comb(guesses, int(k)) * p**k * (1 - p) ** (guesses - k) for k in c])
    raw = right * sure + right * c - wrong * (guesses - c)
    return c, raw, np.maximum(raw, 0.0), probs


@app.function(hide_code=True)
def guess_figure(sure, guesses, eliminated):
    """Left: expected points of one guess vs options struck. Right: distribution of the
    group score for the chosen situation, with the zero floor marked."""
    fig = Figure(figsize=(10.4, 3.9), layout="constrained")
    ax, ax2 = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1, 1.25]})

    ks = np.arange(4)
    evs = np.array([guess_ev(k) for k in ks])
    cols = [COLORS[0] if k == eliminated else "#c3c2b7" for k in ks]
    ax.bar(ks, evs, color=cols, width=0.62, edgecolor="#fcfcfb", linewidth=2)
    for k, e in zip(ks, evs):
        ax.text(k, e + 0.06, f"{e + 1e-9:+.2f}".replace(".", ","), ha="center", va="bottom", fontsize=10, color="#52514e")
    ax.axhline(0, color="#c3c2b7", linewidth=1)
    ax.set_xticks(ks, ["0\n(blind)", "1", "2", "3\n(sikker)"])
    ax.set_ylim(-0.2, 2.9)
    ax.set_xlabel("Alternativer du kan stryke med sikkerhet")
    ax.set_ylabel("Forventet poeng per gjetning")
    ax.set_title("Ett spørsmål: hva er en gjetning verdt?")
    ax.get_xticklabels()[eliminated].set_color(COLORS[0])
    ax.get_xticklabels()[eliminated].set_fontweight("bold")
    ax.grid(axis="x", visible=False)
    ax.set_axisbelow(True)

    c, raw, floored, probs = group_distribution(sure, guesses, eliminated)
    bar_cols = [COLORS[1] if r < 0 else COLORS[0] for r in raw]
    ax2.bar(c, probs, color=bar_cols, width=0.62, edgecolor="#fcfcfb", linewidth=2)
    for ci, r, f, pr in zip(c, raw, floored, probs):
        label = f"{f:.2f}".replace(".", ",") + " p"
        if r < 0:
            label = f"{r:.2f}".replace(".", ",") + " → 0 p"
        ax2.text(ci, pr + 0.015, label, ha="center", va="bottom", fontsize=9, color="#52514e")
    ax2.set_xticks(c, [str(int(ci)) for ci in c])
    ax2.set_ylim(0, max(1.0, probs.max() + 0.12) if guesses == 0 else probs.max() + 0.12)
    ax2.set_xlabel("Antall riktige blant gjetningene")
    ax2.set_ylabel("Sannsynlighet")
    ax2.set_title(f"Gruppen: {sure} sikre + {guesses} {'gjetning' if guesses == 1 else 'gjetninger'}")
    ax2.grid(axis="x", visible=False)
    ax2.set_axisbelow(True)
    if (raw < 0).any():
        ax2.text(0.98, 0.95, "oransje = negativ sum,\nsatt til 0 av null-grensen", transform=ax2.transAxes,
                 ha="right", va="top", fontsize=9, color="#52514e")
    return fig


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Del 1: Slik fungerer eksamen

    ## 1. Formatet, poengreglene og strategien

    ### 1.1 Formatet

    Eksamen er **ren flervalg** i Inspera. Du skriver ingen tekst og tegner ingenting. Du har **ingen hjelpemidler** (kode D: ingen trykte eller håndskrevne hjelpemidler), bare en bestemt, enkel kalkulator. Det betyr at du må kunne formlene utenat (del 4).

    | | Eksamen 2024 (E24) | Eksamen 2025 (E25) |
    |---|---|---|
    | Tid | Ikke oppgitt i PDF-en (start 09:00) | 4 timer (15.00–19.00) |
    | Spørsmål | 39 hovedspørsmål, noen med delspørsmål | 10 grupper («Part 1–10») à 4 spørsmål = 40 |
    | Type | Flervalg, de fleste «velg ett». Oppgave 2, 5, 37 og 39 var **«velg ett eller flere»** | Alle «velg ett», alltid 4 alternativer |
    | Figurer | ROC-kurve, DBSCAN-figur, SHAP-beeswarm | Ingen |
    | Poeng | Ikke oppgitt i PDF-en | Riktig $+2{,}5$, feil $-0{,}83$, blankt $0$; null-grense per gruppe |
    | Karakter | **92 % for A, 82 % for B** (strengere enn NTNUs vanlige 89 % og 77 %) | Ikke oppgitt |

    De fleste spørsmålene tester **forståelse** av et begrep. Noen få er regning (E24: oppgave 2, 5, 8, 11, 14 og 36), noen er **kodelesing** (E24: 4, 9, 10; hele Part 10 i E25), og noen er tabellesing uten egentlig regning (E25: 2.4, 4.3, 4.4).

    Vi vet ikke hvordan eksamen i år ser ut. Den siste var i 2025-formatet, så prøveeksamen i del 6 følger det. Men forbered deg på begge: figurer og «velg ett eller flere» kan komme tilbake, og XAI var 15 % av eksamen i 2024.

    ### 1.2 Poengreglene i 2025

    Hver gruppe har fire spørsmål. For hvert spørsmål får du:

    | Ditt svar | Poeng |
    |---|---|
    | Riktig | $+2{,}5$ |
    | Feil (et alternativ er valgt, men ikke det riktige) | $-0{,}83$ |
    | Ikke besvart | $0$ |

    To regler til er viktige:

    1. **Du kan ikke angre et klikk.** Har du først valgt et alternativ, kan du bytte til et annet, men ikke tilbake til blankt. Bestem deg derfor *før* du klikker. Ikke klikk «for å se hvordan det ser ut».
    2. **Null-grensen.** Poengene i en gruppe legges sammen. Blir summen negativ, settes den til $0$. Hver gruppe gir altså mellom $0$ og $10$ poeng, og hele eksamen mellom $0$ og $100$.

    **Eksempel.** I Part 3 har du $2$ riktige, $1$ feil og $1$ blank: $2\cdot2{,}5-0{,}83=4{,}17$ poeng. I Part 4 har du $0$ riktige og $2$ feil: $-1{,}66$, som blir $0$.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 1.3 Lønner det seg å gjette?

    Tenk deg et lotteri: et lodd koster $0{,}83$ kroner hvis du taper, og gir $2{,}5$ kroner hvis du vinner. Om det lønner seg, avhenger av **vinnersjansen**. Det samme gjelder et spørsmål du er usikker på.

    **Forventet poeng** (*expected value*) er hva du får **i snitt** hvis du gjorde det samme valget mange ganger:

    $$
    E=p\cdot2{,}5-(1-p)\cdot0{,}83 ,
    $$

    der $p$ er sannsynligheten for å treffe. Gjetter du tilfeldig blant alternativene som er igjen etter at du har strøket $k$ av dem, er $p=\dfrac{1}{4-k}$.

    | Du kan stryke | Sjanse $p$ | Forventet poeng $E$ | Hva betyr det? |
    |---|---|---|---|
    | $0$ (blind gjetting) | $\tfrac14$ | $0{,}625-0{,}6225\approx\mathbf{0{,}00}$ | Like bra som blankt, i snitt |
    | $1$ alternativ | $\tfrac13$ | $0{,}833-0{,}553\approx\mathbf{+0{,}28}$ | Lønner seg |
    | $2$ alternativer | $\tfrac12$ | $1{,}25-0{,}415\approx\mathbf{+0{,}84}$ | Lønner seg klart |
    | $3$ alternativer | $1$ | $\mathbf{+2{,}5}$ | Da vet du svaret |

    Straffen $-0{,}83$ er valgt med vilje: den er omtrent $-2{,}5/3$, slik at **blind gjetting gir $0$ i snitt**. Faglærerne vil ikke belønne flaks, men de belønner deg for å vite *litt*.

    **Regelen:** svar hvis du kan stryke **minst ett** alternativ med god grunn. La stå blankt hvis du ikke aner. Strykingen må være ekte: stryker du ved en feil det riktige alternativet, er sjansen $0$. På eksamen er det nesten alltid mulig å stryke noe. Fellekatalogen i del 3 trener deg på akkurat det.

    ### 1.4 Null-grensen endrer regnestykket

    Null-grensen virker som et sikkerhetsnett under hver gruppe. Den hjelper bare når gruppesummen ellers ville blitt **negativ**.

    - **En gruppe der du ikke kan noe sikkert.** Gjetter du på ett spørsmål og resten står blankt, får du $+2{,}5$ med sjanse $\tfrac14$ og ellers $-0{,}83\to0$. Forventet poeng blir $\tfrac14\cdot2{,}5=+0{,}625$, ikke $0$. Gjetter du blindt på **alle fire**, blir forventningen omtrent $+1{,}06$ (regn det ut i kalkulatoren under).
    - **En gruppe der du har sikre poeng.** Har du for eksempel $3$ sikre riktige ($7{,}5$ poeng), blir summen aldri negativ. Da koster en feil gjetning fullt $0{,}83$, og regelen fra 1.3 gjelder: svar bare hvis du kan stryke noe.

    Allerede med **ett** sikkert riktig svar i gruppen hjelper nettet nesten ikke lenger. Strategien blir derfor:

    1. **Normalt:** bruk regelen «stryk minst ett alternativ, så svar».
    2. **En gruppe der du står helt fast:** gjett på alle spørsmålene. Nettet beskytter deg, og forventningen er positiv.
    3. Nettet beskytter deg også mot «sikre» svar som var feil. Det er en grunn til ikke å være redd for et tema du føler deg svak på: svar så godt du kan.

    ### 1.5 Kalkulator: hva gir gruppen i snitt?

    Velg hvor mange alternativer du kan stryke på hvert gjettet spørsmål, hvor mange sikre riktige svar du har i gruppen, og hvor mange av de andre du gjetter på. Resten står blankt.
    """)
    return


@app.cell(hide_code=True)
def _():
    guess_eliminated = mo.ui.slider(0, 3, step=1, value=0, label="**Alternativer du kan stryke** per gjetning", show_value=True)
    guess_sure = mo.ui.slider(0, 4, step=1, value=0, label="**Sikre riktige** i gruppen", show_value=True)
    guess_count = mo.ui.slider(0, 4, step=1, value=4, label="**Gjetninger** blant de andre", show_value=True)
    return guess_count, guess_eliminated, guess_sure


@app.cell(hide_code=True)
def _(guess_count, guess_eliminated, guess_sure):
    _k, _s = guess_eliminated.value, guess_sure.value
    _g = min(guess_count.value, 4 - _s)
    _c, _raw, _floored, _probs = group_distribution(_s, _g, _k)
    _ev = float(np.sum(_floored * _probs))
    _ev_nofloor = float(np.sum(_raw * _probs))
    _blank = 2.5 * _s
    _gain = _ev - _blank
    _note = ""
    if guess_count.value > 4 - _s:
        _note = f" (Du har bare {4 - _s} spørsmål igjen, så kalkulatoren bruker {_g} gjetninger.)"
    _kind = "success" if _gain > 0.05 else ("warn" if _gain < -0.05 else "neutral")
    _verdict = (
        "Gjetningene lønner seg i snitt." if _gain > 0.05
        else ("Gjetningene taper i snitt." if _gain < -0.05 else "Det er omtrent likegyldig i snitt.")
    )
    _fmt = lambda x: f"{x:.2f}".replace(".", ",")
    mo.vstack([
        mo.hstack([guess_eliminated, guess_sure, guess_count], justify="start", gap=2, wrap=True),
        guess_figure(_s, _g, _k),
        mo.md(r"""
    *Figur 1.* Til venstre: forventet poeng for **ett** gjettet spørsmål, uten null-grense. Blind gjetting gir $0$, og hvert alternativ du stryker, gjør gjetningen mer verdt. Til høyre: alle mulige utfall for gruppen du har valgt. Oransje søyler er utfall der summen ville blitt negativ, men null-grensen setter den til $0$. Se at oransje søyler bare finnes når du har **få sikre** svar.
    """),
        mo.callout(mo.md(
            f"**Forventet gruppepoeng:** {_fmt(_ev)} (uten null-grensen ville det vært {_fmt(_ev_nofloor)}). "
            f"**Hvis gjetningene står blanke:** {_fmt(_blank)}. **Gevinst ved å gjette:** " + f"{_gain:+.2f}".replace(".", ",")
            + f". {_verdict}{_note}"
        ), kind=_kind),
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    **Prøv dette:**

    1. $0$ sikre, $4$ gjetninger, stryk $0$. Hvorfor er forventningen positiv, når blind gjetting på ett spørsmål gir $0$?
    2. Behold $4$ gjetninger og øk «Sikre riktige» til $1$. Hva skjer med de oransje søylene?
    3. $3$ sikre, $1$ gjetning. Sammenlign «stryk 0» med «stryk 1».
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.accordion({"Svar på prøv dette": mo.md(r"""
    1. Uten null-grensen ville forventningen vært $4\cdot0{,}0025\approx0{,}01$. Men utfallet «ingen riktige» ($-3{,}32$) settes til $0$. Det fjerner det verste utfallet, og snittet blir omtrent $+1{,}06$.
    2. De forsvinner. Med ett sikkert svar ($2{,}5$) blir summen aldri negativ (det verste er $2{,}5-3\cdot0{,}83=0{,}01$), så null-grensen gjør ingenting. Gevinsten ved å gjette blindt faller til nesten $0$.
    3. Stryk $0$: gevinst $\approx0{,}00$. Stryk $1$: gevinst $\approx+0{,}28$. I en sterk gruppe gjelder regelen fra 1.3.
    """)})
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 1.6 Tidsbudsjett

    I 2025 hadde du $4$ timer til $40$ spørsmål, altså $6$ minutter per spørsmål i snitt. Det er god tid, så tidspress er sjelden problemet. Problemet er å **lese for fort** og gå i en felle. Bruk tiden slik:

    | Runde | Tid | Hva du gjør |
    |---|---|---|
    | 1 | ca. 90 min | Gå gjennom alle 40. Svar på dem du er **sikker** på. Noter nummeret på resten. Ikke regn lenge ennå. |
    | 2 | ca. 90 min | Regneoppgavene og de usikre. Les **hvert** alternativ og stryk det som er feil. Svar når du har strøket minst ett. |
    | 3 | ca. 30 min | Gå gjennom gruppe for gruppe. Står du helt fast i en gruppe, gjett (null-grensen, del 1.4). |
    | Buffer | ca. 30 min | Les spørsmålsteksten på nytt for dem du har svart på: «ikke», «mest», «hvorfor», «hvilken av disse». |

    **Lesetips for hvert spørsmål:** (1) Les spørsmålet og si svaret for deg selv **før** du ser på alternativene. (2) Les alle fire alternativene, også når det første ser riktig ut. (3) Spør: hva spør de egentlig om, *hva*, *hvorfor* eller *hva skjer*? (4) Stryk, og velg.

    ### 1.7 Det som var annerledes i 2024

    - **«Velg ett eller flere»:** se på hvert alternativ som et eget sant/usant-spørsmål. Kryss av alt som er sant, og bare det. Poengreglene for slike spørsmål står ikke i PDF-en.
    - **92 % for A:** hvis alle 39 spørsmål veide likt, tålte du omtrent tre feil. Det er presisjon i detaljene, ikke dybde, som avgjør.
    - **Figurer:** les aksene og fargeforklaringen før du leser spørsmålet (ROC-punkter, DBSCAN-støy, beeswarm-farger). Notatbok 03, 08 og 11 har gjenskapt alle tre figurene.
    """)
    return


@app.cell(hide_code=True)
def _():
    calc_1_1 = mo.ui.number(label="Forventet poeng =")
    quiz_1_2 = mc_quiz(
        {
            "Gjett: null-grensen gjør at en feil ikke koster noe.": r"Null-grensen virker bare når gruppesummen blir **negativ**. Med $3$ sikre er summen $7{,}5$, og en feil trekker den til $6{,}67$. Feilen koster fullt.",
            "Det er omtrent likegyldig i snitt (gevinst ≈ 0), og blankt er tryggest. Null-grensen hjelper ikke, fordi summen uansett er positiv.": r"Riktig. Blind gjetting gir $0{,}25\cdot2{,}5-0{,}75\cdot0{,}83\approx0{,}00$, og nettet hjelper ikke i en sterk gruppe. Kan du stryke ett alternativ, snur det: da er gevinsten $+0{,}28$.",
            "Gjett: forventet gevinst er +0,28.": r"$+0{,}28$ gjelder når du kan stryke **ett** alternativ. Her kan du ikke stryke noe.",
            "La stå blankt: ett feil svar setter hele gruppen til 0.": r"Null-grensen setter bare en **negativ** sum til $0$. Et feil svar trekker bare fra $0{,}83$.",
        },
        correct="Det er omtrent likegyldig i snitt (gevinst ≈ 0), og blankt er tryggest. Null-grensen hjelper ikke, fordi summen uansett er positiv.",
    )
    quiz_1_3 = mc_quiz(
        {
            "La alle stå blanke: blind gjetting har forventning 0.": r"Det gjelder **ett** spørsmål uten null-grense. Når du ikke har noen sikre poeng i gruppen, fjerner null-grensen de negative utfallene.",
            "Gjett på nøyaktig ett, så risikerer du minst mulig.": r"Det gir $\tfrac14\cdot2{,}5=0{,}625$ i snitt. Bedre enn blankt, men ikke best.",
            "Gjett på alle fire: gruppen kan ikke bli negativ, så forventningen blir omtrent +1,06.": r"Riktig. Uten sikre svar i gruppen er null-grensen et rent sikkerhetsnett. Sjekk med kalkulatoren: $0$ sikre, $4$ gjetninger, stryk $0$.",
            "Gjett på to og la to stå blanke, så balanserer du risikoen.": r"To gjetninger gir omtrent $+0{,}94$. Fire gir mer, fordi nettet tar de dårlige utfallene uansett.",
        },
        correct="Gjett på alle fire: gruppen kan ikke bli negativ, så forventningen blir omtrent +1,06.",
    )
    return calc_1_1, quiz_1_2, quiz_1_3


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### Test deg selv (del 1)
    """)
    return


@app.cell(hide_code=True)
def _(calc_1_1):
    calc_block(
        r"**Spørsmål 1.1.** Med poengreglene fra 2025: du kan stryke $2$ av $4$ alternativer med sikkerhet og gjetter mellom de to siste. Hva er forventet poeng for spørsmålet (uten null-grensen)? Svar med to desimaler.",
        calc_1_1, guess_ev(2), 0.01,
        r"""
    To alternativer igjen gir $p=\tfrac12$.

    $$E=\tfrac12\cdot2{,}5-\tfrac12\cdot0{,}83=1{,}25-0{,}415=0{,}835\approx0{,}84 .$$

    Det er nesten en tredjedel av et riktig svar, i snitt. Svar!
    """,
        hint="Sjansen er 1/2. Regn p · 2,5 − (1 − p) · 0,83.",
    )
    return


@app.cell(hide_code=True)
def _(quiz_1_2):
    quiz_block(r"**Spørsmål 1.2.** I Part 7 er du sikker på tre av svarene. På det fjerde aner du ikke, og du kan ikke stryke noe alternativ. Hva er riktig?", quiz_1_2)
    return


@app.cell(hide_code=True)
def _(quiz_1_3):
    quiz_block(r"**Spørsmål 1.3.** I Part 9 kan du ikke noe sikkert, og på ingen av de fire spørsmålene kan du stryke et alternativ. Hva gir høyest forventet poeng for gruppen?", quiz_1_3)
    return


@app.function(hide_code=True)
def topic_weight_figure():
    """Questions per Emnekart section in E24 and E25 (Emnekart §17), stacked, with the notebook that teaches it."""
    rows = [  # (section label, E24, E25, notebook)
        ("§11 Klynging og anomalier", 6, 5, "08"),
        ("§4 Logistisk regresjon og GD", 4, 3, "02"),
        ("§5 Evaluering og ubalanse", 6, 1, "03"),
        ("§10 Nevrale nett", 3, 4, "07"),
        ("§12 PCA og t-SNE", 4, 3, "09"),
        ("§8 Regresjon og bias–varians", 3, 3, "04"),
        ("§9 Ensembler", 2, 4, "06"),
        ("§13 RL: MDP og Q-læring", 2, 4, "10"),
        ("§14 Deep Q-learning", 1, 5, "10"),
        ("§15 XAI og etikk", 6, 0, "11"),
        ("§3 Data og preprosessering", 1, 4, "01"),
        ("§7 Beslutningstrær", 1, 2, "06"),
        ("§6 Bayes og Naiv Bayes", 0, 2, "05"),
    ]
    rows = rows[::-1]
    labels = [r[0] for r in rows]
    e24 = np.array([r[1] for r in rows])
    e25 = np.array([r[2] for r in rows])
    y = np.arange(len(rows))
    fig = Figure(figsize=(9.6, 5.4), layout="constrained")
    ax = fig.subplots()
    ax.barh(y, e24, color=COLORS[0], height=0.66, edgecolor="#fcfcfb", linewidth=2, label="Eksamen 2024")
    ax.barh(y, e25, left=e24, color=COLORS[1], height=0.66, edgecolor="#fcfcfb", linewidth=2, label="Eksamen 2025")
    for yi, a, b, r in zip(y, e24, e25, rows):
        ax.text(a + b + 0.15, yi, f"{a + b}   → notatbok {r[3]}", va="center", fontsize=9.5, color="#52514e")
    ax.set_yticks(y, labels)
    ax.set_xlim(0, 14.5)
    ax.set_xlabel("Antall spørsmål (E24: 39, E25: 40)")
    ax.set_title("Hvor poengene ligger: spørsmål per tema i 2024 og 2025")
    ax.grid(axis="y", visible=False)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right")
    return fig


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Del 2: Hvor poengene ligger

    ## 2. Temavekt og prioritering

    Ikke alle temaer gir like mange spørsmål. Figuren under teller spørsmålene i E24 og E25 per tema (Emnekart §17). Hvert spørsmål er plassert i ett tema, og tallet til høyre viser hvilken notatbok som lærer temaet.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack([
        topic_weight_figure(),
        mo.md(r"""
    *Figur 2.* Klynging og anomalideteksjon (notatbok 08) er det største enkelttemaet med $11$ av $79$ spørsmål. Se også på **fargene**: RL og DQN (notatbok 10) gikk fra $3$ spørsmål i 2024 til $9$ i 2025, mens XAI (notatbok 11) gikk fra $6$ til $0$. Evaluering (notatbok 03) var det tyngste temaet i 2024.
    """),
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    **Per kapittel i notatene:**

    | Kapittel | Spørsmål (E24 + E25) | Andel | Notatbøker |
    |---|---|---|---|
    | 1 Veiledet læring | $17+19=36$ | $46\,\%$ | 01, 02, 03, 04, 05, 06 |
    | 2 Nevrale nettverk | $3+4=7$ | $9\,\%$ | 07 |
    | 3 Uveiledet læring | $10+8=18$ | $23\,\%$ | 08, 09 |
    | 4 Reinforcement learning | $3+9=12$ | $15\,\%$ | 10 |
    | 5 Forklarbar AI | $6+0=6$ | $8\,\%$ | 11 |

    **Prioriter dette (Emnekart §17):**

    1. **Kapittel 1 (nesten halvparten):** ubalanse og metrikker, datalekkasje og `fit`/`transform`, BCE og ett GD-steg, bias–varians og overfit-diagnose, ensembler, Gini/varians-valg, Bayes og Naiv Bayes.
    2. **Kapittel 3 (en fjerdedel):** k-means (hva den minimerer, k-means++, valg av $k$, når den passer), DBSCAN (parametre, kjernepunkt, figur), PCA (egenvektorer, ortogonale), t-SNE (ingen nye data), Isolation Forest.
    3. **Kapittel 4 (økende):** Markov, policy, $\epsilon$-greedy, $\gamma$, Bellman, DQN (target network, replay, vektdeling), reward hacking.
    4. **Kapittel 2:** perceptron og XOR, Heaviside mot sigmoid, backprop, batch/epoke/SGD, parametertelling.
    5. **Kapittel 5:** Shapley for $N=3$, beeswarm, LIME er lokal, AI Act. Ikke dropp det: det var $15\,\%$ av 2024.
    6. **Kode:** `scaler.fit`/`transform`, `train_test_split`, sigmoid og BCE i numpy, `random.sample`.
    7. **Distraktorer:** tren på feller (del 3). Det er der A-en avgjøres.
    """)
    return


@app.cell(hide_code=True)
def _():
    quiz_2_1 = mc_quiz(
        {
            "Forklarbar AI og etikk": r"Tvert imot: XAI gikk fra $6$ spørsmål i 2024 til $0$ i 2025.",
            "Evaluering og ubalanserte data": r"Evaluering gikk **ned**, fra $6$ til $1$.",
            "Reinforcement learning og Deep Q-learning": r"Riktig. RL og DQN gikk fra $2+1=3$ til $4+5=9$ spørsmål, nesten en fjerdedel av 2025-eksamen.",
            "Klynging og anomalideteksjon": r"Klynging er det største temaet totalt ($11$), men det gikk litt **ned**, fra $6$ til $5$.",
        },
        correct="Reinforcement learning og Deep Q-learning",
    )
    return (quiz_2_1,)


@app.cell(hide_code=True)
def _(quiz_2_1):
    quiz_block(r"**Spørsmål 2.1.** Bruk figur 2. Hvilket tema fikk **flere** spørsmål i 2025 enn i 2024, med størst økning?", quiz_2_1)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Del 3: Fellekatalogen

    ## 3. Fellene som går igjen

    En **distraktor** er et galt alternativ som er laget for å se riktig ut. Eksamen er full av dem, og de samme fellene kommer igjen år etter år. Kjenner du fellen, kan du stryke alternativet, og da lønner det seg å svare (del 1.3).

    ### 3.1 Katalogen, tema for tema

    Hver rad er en felle: det **gale** tankegangen til venstre, den **riktige** til høyre. Velg kapittel i fanene. Notatboken og delen står i overskriften.
    """)
    return


@app.cell(hide_code=True)
def _():
    _veiledet = mo.md(r"""
    **§3 Data og lekkasje** (notatbok 01, del 3 og 7)

    | Felle | Riktig tenkning |
    |---|---|
    | `fit_transform(X_test)`, eller «fit skaleren på hele datasettet før splitt» | Alltid lekkasje. Splitt først, `fit` **bare** på `X_train`, `transform` på alt. Gjelder også `StandardScaler`, `PolynomialFeatures` og PCA. |
    | «Normaliser target» / «fjern de kategoriske variablene» | Kategorier **enkodes** til tall. Target i klassifisering skal ikke skaleres. |

    **§4 Logistisk regresjon og gradient descent** (notatbok 02, del 3–7)

    | Felle | Riktig tenkning |
    |---|---|
    | «Sigmoid gir alltid 0 eller 1» / «garantert lik den sanne sannsynligheten» | $\hat y\in(0,1)$ er modellens **estimerte** sannsynlighet. |
    | Oscillerende tap skyldes sigmoid eller separerbare data | For **høy læringsrate**. |
    | «GD finner alltid det globale minimumet» | Bare for **konvekse** tap (logistisk regresjon med BCE er konveks, nevrale nett er ikke). |
    | Læringsraten er en modellparameter | Den er en **hyperparameter**; $\mathbf w$ og $b$ er parametre. |
    | Fortegn i gradienten | $\partial L/\partial w_j=(\hat y-y)x_j$, og $\theta\leftarrow\theta-\eta\cdot$gradient. Med $L=\tfrac12(y-f)^2$ er $\partial L/\partial w=-(y-f)x$. |
    | Vektet BCE med byttede vekter | $w_1$ står på $y\ln\hat y$, $w_0$ på $(1-y)\ln(1-\hat y)$. |

    **§5 Evaluering og ubalanse** (notatbok 03, del 1–7)

    | Felle | Riktig tenkning |
    |---|---|
    | «99 % accuracy, altså en god modell» | Sammenlign med «alltid den vanligste klassen». Se på **recall** for den sjeldne klassen. |
    | Spesifisitet når falske positive er dyre | «Når modellen sier ja, stemmer det?» er **precision** $=TP/(TP+FP)$. |
    | Lav terskel gir punkt nede til venstre i ROC | Lav terskel = flere positive = **opp og til høyre**. |
    | AUC = accuracy, eller «riktig for enhver terskel» | AUC = sannsynligheten for at en tilfeldig positiv rangeres over en tilfeldig negativ. |
    | Vekter $10$ mot $1$ for $9000$ mot $1000$ | **Omvendt** av frekvens: $w_A=0{,}1$, $w_B=1$. |
    | «Oversampling gir mindre overtilpasning» | Duplikater gir **overtilpasning**; undersampling kan gi **undertilpasning**. |
    | «En ny terskel forbedrer modellen» | Den flytter bare avveiningen mellom precision og recall. |

    **§6 Bayes og Naiv Bayes** (notatbok 05, del 1–3)

    | Felle | Riktig tenkning |
    |---|---|
    | $p(x)$ er «sannsynligheten for $x$ når $C=1$» | Det er likelihood. $p(x)$ er **normaliseringen** som gjør at posteriorene summerer til 1. |
    | «Featurene må være uavhengige i dataene» | Naiv Bayes **antar** betinget uavhengighet; antakelsen trenger ikke holde. Svaret er ikke kalibrert. |
    | $P(A\mid B)=P(B\mid A)$ | Snu med Bayes. Liten prior gir lav posterior, selv med en god test. |

    **§7 Beslutningstrær** (notatbok 06, del 2–6)

    | Felle | Riktig tenkning |
    |---|---|
    | «Velg splitten med høyest varians/Gini» | **Lavest** vektet Gini, **lavest** vektet varians, **størst** informasjonsgevinst. |
    | «Gini ligger alltid i $[0;\,0{,}5]$» | Bare for to klasser. Generelt er maks $1-1/k$. |
    | Trær trenger skalerte features | Nei, trær splitter på terskler. Gradientbaserte modeller trenger skalering. |

    **§8 Regresjon, validering og bias–varians** (notatbok 04, del 4–9)

    | Felle | Riktig tenkning |
    |---|---|
    | Lav treningsfeil + høy valideringsfeil = høy bias | Det er **høy varians** (overtilpasning). Begge høye = høy bias (undertilpasning). |
    | Tre ting heter «bias» | $\beta_0$ (konstantledd), bias i bias–varians (systematisk bom), induktiv bias (antakelsene). |
    | «Lineær modell antar høy bias» (E24 oppgave 1) | Den antar **ingen vekselvirkninger** mellom features. |
    | MSE er valgt fordi den er robust eller gir sparse parametre | Minimere MSE = maksimere likelihood under **gaussisk støy**. MSE er **følsom** for uteliggere. |
    | Kryssvalidering og bootstrap er det samme | k-fold: ikke-overlappende deler. Bootstrap: trekking **med tilbakelegging**. |

    **§9 Ensembler** (notatbok 06, del 7–12)

    | Felle | Riktig tenkning |
    |---|---|
    | «Bagging reduserer bias» | Bagging og random forest reduserer **varians**. Boosting retter opp feil (bias). |
    | Random forest: «alle trær ser alle features like ofte» | Tilfeldig feature-utvalg i hver splitt gjør trærne **mindre korrelerte**. |
    | AdaBoost øker vekten på riktige punkter | Vekten øker på **feilklassifiserte** punkter. |
    | Gradient boosting trener på nye tilfeldige utvalg | Hvert tre lærer **residualene** $y-F$, og $F\leftarrow F+\eta h$. Notatenes minus passer bare hvis treet lærer gradienten $-(y-F)$. |
    """)
    _nevrale = mo.md(r"""
    **§10 Nevrale nettverk** (notatbok 07)

    | Felle | Riktig tenkning |
    |---|---|
    | «Backpropagation er forward pass» / «tilfeldig søk etter vekter» | Backprop regner ut gradienten av tapet for **alle** vekter med **kjerneregelen bakover** (del 7). |
    | Heaviside er dårlig fordi den gir negative verdier | Den er ikke deriverbar i $0$ og har **derivert 0** ellers, så gradienten sier ingenting (del 4). |
    | «Med sigmoid gir nevronet alltid 0 eller 1» / «blir lineært» | Sigmoid gjør nevronet **deriverbart**, så det kan trenes med GD (del 4). |
    | Perceptronet klarer ikke XOR fordi det har for få features | XOR er ikke **lineært separerbart**. Ett skjult lag løser det (del 3). |
    | Batch size = antall oppdateringer per epoke | Batch size = **punkter per oppdatering**. Oppdateringer per epoke: full-batch $1$, SGD $N$, mini-batch $N/B$ (del 8). |
    | Parametre = vekter | $nm+m$ per lag: husk **biasene** (del 6). |
    | Rosenblatt uten $x_i$ (notatenes likn. 90) | $w_i\leftarrow w_i+\eta(y-\hat y)x_i$ (del 2). |
    """)
    _uveiledet = mo.md(r"""
    **§11 Klynging og anomalideteksjon** (notatbok 08)

    | Felle | Riktig tenkning |
    |---|---|
    | k-means minimerer silhouette eller Calinski–Harabasz | Den minimerer **inertia** (sum av kvadrerte avstander til egen sentroide). De andre er evalueringsmetrikker (del 2.5). |
    | k-means++ velger alltid punktet lengst unna | Sannsynlighet **proporsjonal med $D^2$**: spredt, men med tilfeldighet (del 3.4). |
    | «Lavest inertia = beste $k$» | Inertia faller alltid med $k$. Se etter albuen, bruk silhouette. Metrikkene kan være uenige (del 4). |
    | Bruk k-means når du ikke vet antall klynger | Bruk k-means når avstanden **innad** er mindre enn **mellom** klyngene (del 5). |
    | DBSCAN har en parameter for antall klynger | Bare $\varepsilon$ og `min_samples`. Mange små klynger + mye støy = for **lav** $\varepsilon$ (del 6.6). |
    | Kjernepunkt: tell feil | sklearn teller punktet selv med, og krever $\ge$ `min_samples`. Les hvordan oppgaven definerer det (del 6.2). |
    | Isolation Forest bruker dimensjonsreduksjon eller avstand | Den bruker **tilfeldige trær**: anomalier isoleres tidlig, **kort sti** = høy score (del 8.4). |
    | Persentil-terskelen finner «de ekte» anomaliene | Den flagger alltid en fast andel. Terskelen må tilpasses (del 8.2). |
    | Mer data løser dimensjonsforbannelsen | Nei. **Dimensjonsreduksjon** gjør det (del 7.2). |

    **§12 PCA og t-SNE** (notatbok 09)

    | Felle | Riktig tenkning |
    |---|---|
    | PCA-komponentene er korrelerte eller like store | De er **ortogonale og ukorrelerte**, sortert etter varians (del 2–3). |
    | PC-ene er egenvektorene til datamatrisen | De er egenvektorene til **kovariansmatrisen** (del 3). |
    | `pca.fit_transform(x_test)` (notatenes MNIST-kode) | `fit` på train, `transform` på test (del 4). |
    | t-SNE brukes til klassifisering eller på nye data | t-SNE er for **visualisering** og har ingen `transform`: den optimerer posisjonene direkte (del 5–6). |
    | KL-minimeringen skal «endre nabolagene mest mulig» | Den skal **bevare nabolag**. $D_{KL}\ge0$ og er **asymmetrisk** (del 5). |
    """)
    _rl = mo.md(r"""
    **§13 RL og Q-læring** (notatbok 10, del 1–6)

    | Felle | Riktig tenkning |
    |---|---|
    | Policy = «verdien for hvert par av tilstand og handling» | Det er $Q$. Policy = **strategien** for å velge handling, $\pi(S)=\arg\max_AQ(S,A)$. |
    | Markov: «avhenger av hele historien» / «bare av belønningen» | Neste tilstand avhenger **bare av nåværende tilstand og handling**. |
    | $\gamma$ styrer hvor ofte agenten utforsker | $\gamma$ = hvor mye **framtiden** teller. Utforsking styres av $\epsilon$. |
    | «$\epsilon$-greedy garanterer optimal policy» | Ingen garanti. Avveiningen utforske/utnytte har ingen universell løsning. |
    | Glemme terminal tilstand | Ved `done=True` er målet bare $R$, uten $\gamma\max Q'$. |
    | Belønning og Q-verdi er det samme | Belønning gis av miljøet; $Q$ må **læres** og inkluderer framtiden. |

    **§14 Deep Q-learning** (notatbok 10, del 7–9)

    | Felle | Riktig tenkning |
    |---|---|
    | Target network gir utforsking / hindrer overtilpasning | Target network gir **stabile mål**. |
    | Replay buffer: «aldri se gamle overganger» / «utforsking blir unødvendig» | Replay gir **mindre korrelerte** treningseksempler. |
    | Én Q-verdi kan oppdateres alene, som i tabellen | **Vektdeling**: én oppdatering endrer mange Q-verdier → moving target. |
    | Reward hacking skyldes tilfeldighet eller lav læringsrate | Agenten utnytter **svakheter i belønningsfunksjonen**. |
    | «Lavt tap = høy belønning» | Tap og belønning henger ikke nødvendigvis sammen. |
    | DQN-målet uten $\gamma$ (notatenes tekst) | $y=R+\gamma\max_AQ_{\text{target}}(S',A)$, som i koden. |
    """)
    _xai = mo.md(r"""
    **§15 Forklarbar AI og etikk** (notatbok 11)

    | Felle | Riktig tenkning |
    |---|---|
    | «LIME gir globale feature importances» | LIME er **lokal**: én prediksjon om gangen. Nabopunktene merkes med $f$, ikke med targets (del 4). |
    | Beeswarm: rød = trekker opp | Farge = **featureverdi** (rød høy). Plassering = effekt (høyre opp). Rød til venstre = høy verdi trekker **ned** (del 3.7). |
    | Shapley-verdier som ikke summerer til $v(N)$ | Bruk **effektivitet** $\sum\phi_i=v(N)$ til å stryke alternativer (del 2.5). |
    | AI Act forbyr høy risiko / har egen helsekategori | Bare **uakseptabel** risiko forbys. Høy risiko er tillatt med strenge krav. Nivåene handler om risiko, ikke bransje (del 6). |
    | Autonomi brytes av «krav om menneskelig godkjenning» | Autonomi brytes ved **tvang eller skjult manipulering** (del 6.2). |
    """)
    mo.ui.tabs({
        "Veiledet læring (§3–§9)": _veiledet,
        "Nevrale nett (§10)": _nevrale,
        "Uveiledet (§11–§12)": _uveiledet,
        "RL (§13–§14)": _rl,
        "XAI (§15)": _xai,
    })
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 3.2 Regelen om «alltid, garantert, kun, aldri»

    Maskinlæring er full av avveininger og «det kommer an på». Derfor er **absolutte ord** et faresignal i et svaralternativ: *alltid, garantert, aldri, kun, umulig, alle, ingen*. Se hvor ofte de var feil i 2025:

    | Eksamen 2025 | Alternativ med absolutt ord | Riktig? |
    |---|---|---|
    | 1.2 | «Outputen er **alltid** nøyaktig 0 eller 1» / «**garantert** lik den sanne sannsynligheten» | Nei |
    | 4.1 | «MSE **alltid** gir sparse parameterverdier» / «**garanterer** at outliers har liten innflytelse» | Nei |
    | 5.3 | «Nevronet gir **alltid** enten 0 eller 1» | Nei |
    | 6.2 | «Den **garanterer** lik avstand mellom alle sentroider» | Nei |
    | 6.3 | «Én enkelt metrikk som **alltid** gir det optimale $k$» / «**alltid** lik antall klasser» | Nei |
    | 7.3 | «**Garantere** at alle klynger blir strengt lineært separerbare» | Nei |
    | 8.3 | «**Garantere** … uten **noen gang** å gjøre feil» / «**alltid** velge høyest Q» | Nei |
    | 9.1 | «**Alltid** utforsker» / «**garantere** at nettverket **aldri** overtilpasser» | Nei |
    | 9.2 | «**Aldri** ser gamle overganger» / «**garanterer** … like mange ganger» | Nei |
    | 8.1 | «Den neste tilstanden avhenger **kun** av den nåværende tilstanden og handlingen» | **Ja!** |

    Den siste raden er viktig: regelen er et **faresignal, ikke et forbud**. Noen ting *er* absolutte, fordi de er definisjoner eller matematikk: Markov-egenskapen (8.1), «`fit_transform` på testdata er alltid lekkasje», «KL-divergensen er alltid $\ge0$», «den lavest mulige inertia blir aldri høyere når $k$ øker». Slik bruker du regelen:

    > Ser du et absolutt ord, prøv å finne **ett moteksempel**. Finner du et, stryk alternativet. Finner du ikke noe, og påstanden er en definisjon eller et matematisk faktum, kan den godt være riktig.

    ### 3.3 To nesten riktige svar: velg det mest presise

    Den vanskeligste typen distraktor er et **sant utsagn som ikke svarer på spørsmålet**. I E25 6.4 og 7.4 var to alternativer så nær riktig at sensorene godkjente begge. Ofte er du ikke så heldig. Fire knep:

    1. **Hva spør de om?** «Hvorfor brukes X?» vil ha et **formål** (target network: *stabile mål*), ikke en beskrivelse av hva X er (*en kopi som oppdateres sjeldnere*).
    2. **Mekanisme framfor egenskap.** «Hvorfor får anomalier høy score i Isolation Forest?» Det presise svaret er metodens mekanisme (*isoleres tidligere, kortere sti*). «Ligger i områder med lav tetthet» er sant, men beskriver ikke hva metoden måler.
    3. **Den generelle betingelsen slår spesialtilfellet.** E24 oppgave 20: «Når vet vi at GD finner et globalt minimum?» Lineær regresjon er et tilfelle der det skjer, men det **generelle** svaret er *konvekse funksjoner*.
    4. **Les nevneren.** Precision og spesifisitet handler begge om falske positive, men precision deler på *alle ganger modellen sa ja*, spesifisitet på *alle ekte negative*. Spørsmålet forteller deg hvilken nevner du trenger (E24 oppgave 7c).

    ### 3.4 Felledrill

    Ti nye spørsmål som hver tester en felle fra katalogen. Noen har to nesten riktige alternativer.
    """)
    return


@app.cell(hide_code=True)
def _():
    quiz_3_1 = mc_quiz(
        {
            "GD finner alltid det globale minimumet, så lenge du trener lenge nok.": r"«Alltid» er fellen. Har tapet flere daler, som i nevrale nett, kan GD stoppe i et lokalt minimum.",
            "For et konvekst tap og en passe liten læringsrate går GD mot det globale minimumet.": r"Riktig. Konveks betyr én dal. Det er den generelle betingelsen fra eksamen 2024, oppgave 20. BCE for logistisk regresjon er konveks.",
            "Med høy nok læringsrate er GD garantert å komme raskere fram.": r"For høy læringsrate gir oscillering eller divergens (eksamen 2025, oppgave 1.3). Og «garantert» er et faresignal.",
            "GD kan aldri brukes på nevrale nett, fordi tapet ikke er konvekst.": r"«Aldri» er feil: nevrale nett trenes nettopp med GD. Det du mister, er bare garantien om et globalt minimum.",
        },
        correct="For et konvekst tap og en passe liten læringsrate går GD mot det globale minimumet.",
    )
    quiz_3_2 = mc_quiz(
        {
            "Recall (TPR)": r"Recall spør: av alle **ekte** innbrudd, hvor mange varslet modellen om? Det handler om falske **negative**.",
            "Spesifisitet (TNR)": r"Nesten, og derfor fellen. Spesifisitet spør: av alle **rolige** netter, hvor mange var uten varsel? Den deler på antall ekte negative. Spørsmålet gjelder **varslene** modellen gir.",
            "Precision": r"Riktig. Precision $=\frac{TP}{TP+FP}$ deler på alle gangene modellen sa ja: «når den varsler, stemmer det?». Samme felle som eksamen 2024, oppgave 7c.",
            "Accuracy": r"Accuracy blander alle fire utfallene og er misvisende når innbrudd er sjeldne.",
        },
        correct="Precision",
    )
    quiz_3_3 = mc_quiz(
        {
            "Ned og til venstre: modellen blir strengere.": r"Omvendt. Lavere terskel betyr at **flere** punkter blir kalt positive.",
            "Langs diagonalen, fordi terskelen ikke påvirker modellen.": r"Diagonalen er tilfeldig gjetting. Terskelen flytter punktet **langs modellens ROC-kurve**.",
            "Ingen steder: ROC AUC er den samme, så punktet står stille.": r"AUC er arealet under **hele** kurven og endres ikke. Men punktet for den valgte terskelen flytter seg.",
            "Opp og/eller til høyre: TPR og FPR kan bare øke eller stå stille.": r"Riktig. Flere positive prediksjoner gir flere TP **og** flere FP. Terskel $0$ gir hjørnet $(1,1)$.",
        },
        correct="Opp og/eller til høyre: TPR og FPR kan bare øke eller stå stille.",
    )
    quiz_3_4 = mc_quiz(
        {
            "Modellen er utmerket, fordi 98 % er nær 100 %.": r"En modell som **alltid** sier «ikke svindel», får også $98\,\%$. Accuracy alene sier ingenting her.",
            "Modellen har 98 % recall.": r"Recall og accuracy er ulike tall. Recall for svindel kan godt være $0$.",
            "Du vet nesten ingenting ennå. Sammenlign med «alltid ikke svindel», og se på recall og precision for svindel.": r"Riktig. Ved ubalanse må du sammenligne med baseline og se på metrikkene for den **sjeldne** klassen (notatene s. 17).",
            "Modellen overtilpasser, fordi accuracy er så høy.": r"Overtilpasning ser du på gapet mellom trenings- og valideringsfeil, ikke på accuracy alene.",
        },
        correct="Du vet nesten ingenting ennå. Sammenlign med «alltid ikke svindel», og se på recall og precision for svindel.",
    )
    quiz_3_5 = mc_quiz(
        {
            "Det er en kopi av Q-nettet som oppdateres sjeldnere.": r"Sant, men det sier **hva** target-nettet er, ikke **hvorfor** vi har det. Et sant utsagn som ikke svarer på spørsmålet, er en distraktor.",
            "Det holder målverdiene stabile, så Q-nettet ikke jager et mål som flytter seg ved hver oppdatering.": r"Riktig. Det er **formålet** (eksamen 2025, oppgave 9.1). Et «hvorfor» skal ha et svar om formål.",
            "Det gjør at agenten alltid utforsker.": r"Utforsking styres av $\epsilon$. Og «alltid» er et faresignal.",
            "Det garanterer at Q-nettet aldri overtilpasser replay-bufferet.": r"«Garanterer … aldri» er et dobbelt faresignal, og det er ikke det target-nettet gjør.",
        },
        correct="Det holder målverdiene stabile, så Q-nettet ikke jager et mål som flytter seg ved hver oppdatering.",
    )
    quiz_3_6 = mc_quiz(
        {
            "Hvor kort stien fra roten til punktets løvnode er, i snitt over mange tilfeldige trær.": r"Riktig. Det er **mekanismen**: anomalier er få og annerledes, så tilfeldige splitter isolerer dem tidlig. Kort sti gir høy score.",
            "At anomalier ligger i områder med lav tetthet.": r"Sant om anomalier, og i eksamen 2025, oppgave 7.4 ble det også godkjent. Men Isolation Forest regner ikke ut tetthet. Spørsmålet ber om hva metoden **måler**.",
            "Avstanden fra punktet til nærmeste klyngesentroide.": r"Det er k-means-metoden for anomalier, ikke Isolation Forest.",
            "Hvor stor feil punktet får når det gjenskapes etter PCA.": r"Isolation Forest bruker trær, ikke dimensjonsreduksjon.",
        },
        correct="Hvor kort stien fra roten til punktets løvnode er, i snitt over mange tilfeldige trær.",
    )
    quiz_3_7 = mc_quiz(
        {
            "Det er nøyaktig 97 % sannsynlig at e-posten er spam.": r"Naiv Bayes er **ikke kalibrert** (notatene s. 15). Tallet egner seg til å rangere klassene, men er ikke en sikker sannsynlighet.",
            "Resultatet er ugyldig, fordi ordene i en e-post ikke er uavhengige.": r"Modellen **antar** uavhengighet; antakelsen trenger ikke holde for at modellen skal være nyttig (eksamen 2025, oppgave 2.2).",
            "Evidensen p(x) er 0,97.": r"$p(x)$ er normaliseringen, som er lik for begge klassene. $0{,}97$ er posterior for spam.",
            "Modellen mener at spam er klart mest sannsynlig, men 0,97 er ikke nødvendigvis en kalibrert sannsynlighet.": r"Riktig. Uavhengighetsantakelsen holder sjelden helt, så tallene blir ofte for ekstreme. Klassevalget kan likevel være godt.",
        },
        correct="Modellen mener at spam er klart mest sannsynlig, men 0,97 er ikke nødvendigvis en kalibrert sannsynlighet.",
    )
    quiz_3_8 = mc_quiz(
        {
            "Regelen: velg i hver tilstand handlingen med høyest Q-verdi.": r"Riktig. $\pi(S)=\arg\max_AQ(S,A)$. Policy = handlingsstrategi (eksamen 2025, oppgave 8.2).",
            "Q-tabellen selv, med en verdi for hvert par av tilstand og handling.": r"Det er **Q-funksjonen**. Policyen er regelen som bruker den til å velge handling.",
            "Summen av alle belønningene agenten fikk under treningen.": r"Det er en kumulativ belønning, ikke en strategi.",
            "Belønningen miljøet gir for hver handling.": r"Belønningen kommer fra miljøet. Q-verdiene og policyen må agenten lære selv.",
        },
        correct="Regelen: velg i hver tilstand handlingen med høyest Q-verdi.",
    )
    quiz_3_9 = mc_quiz(
        {
            "Modellen har høy varians.": r"Høy varians gir **lav** treningsfeil og høy valideringsfeil. Her er begge høye.",
            "Konstantleddet β₀ (biasen) er for stort.": r"Ordet «bias» betyr tre ting. $\beta_0$ er en parameter og har ingenting med diagnosen å gjøre.",
            "Modellen har høy bias: antakelsen om en rett linje (den induktive biasen) passer ikke dataene.": r"Riktig. Undertilpasning = høy bias, fordi modellens antakelse er for enkel. Polynomfeatures kan hjelpe (notatbok 04, del 6).",
            "Det er datalekkasje.": r"Lekkasje gir mistenkelig **gode** resultater, ikke dårlige.",
        },
        correct="Modellen har høy bias: antakelsen om en rett linje (den induktive biasen) passer ikke dataene.",
    )
    quiz_3_10 = mc_quiz(
        {
            "Bagging av mange stumper.": r"Bagging demper **varians**. Gjennomsnittet av mange stumper har fortsatt høy bias.",
            "Random forest med stumper, så trærne blir mindre korrelerte.": r"Mindre korrelerte trær gir lavere **varians**, ikke lavere bias.",
            "Boosting: tren stumper etter hverandre, der hver ny retter opp feilene til de forrige.": r"Riktig. Boosting setter mange svake modeller sammen til én sterk (notatene s. 32). Det angriper bias.",
            "Flere bootstrap-utvalg av treningsdataene.": r"Det er bare mer bagging. Problemet er bias, ikke varians.",
        },
        correct="Boosting: tren stumper etter hverandre, der hver ny retter opp feilene til de forrige.",
    )
    return (
        quiz_3_1,
        quiz_3_10,
        quiz_3_2,
        quiz_3_3,
        quiz_3_4,
        quiz_3_5,
        quiz_3_6,
        quiz_3_7,
        quiz_3_8,
        quiz_3_9,
    )


@app.cell(hide_code=True)
def _(quiz_3_1):
    quiz_block(r"**Spørsmål 3.1.** *(Felle: «alltid»)* Hvilket utsagn om gradient descent er riktig?", quiz_3_1)
    return


@app.cell(hide_code=True)
def _(quiz_3_2):
    quiz_block(r"**Spørsmål 3.2.** *(Felle: precision eller spesifisitet)* Politiet rykker ut hver gang en modell varsler om innbrudd. Utrykninger er dyre, så **når modellen varsler, skal det nesten alltid være et ekte innbrudd**. Hvilken metrikk måler akkurat dette?", quiz_3_2)
    return


@app.cell(hide_code=True)
def _(quiz_3_3):
    quiz_block(r"**Spørsmål 3.3.** *(Felle: ROC-retning)* Du senker klassifiseringsterskelen fra $0{,}5$ til $0{,}2$. Hvor flytter punktet seg i ROC-rommet (FPR på $x$-aksen, TPR på $y$-aksen)?", quiz_3_3)
    return


@app.cell(hide_code=True)
def _(quiz_3_4):
    quiz_block(r"**Spørsmål 3.4.** *(Felle: accuracy ved ubalanse)* En svindelmodell har $98\,\%$ accuracy på data der $2\,\%$ av transaksjonene er svindel. Hva er den beste konklusjonen?", quiz_3_4)
    return


@app.cell(hide_code=True)
def _(quiz_3_5):
    quiz_block(r"**Spørsmål 3.5.** *(To nesten riktige)* **Hvorfor** bruker DQN et target network? To av alternativene er sanne utsagn. Velg det som svarer på spørsmålet.", quiz_3_5)
    return


@app.cell(hide_code=True)
def _(quiz_3_6):
    quiz_block(r"**Spørsmål 3.6.** *(To nesten riktige)* Hva er det Isolation Forest faktisk **måler** for å avgjøre om et punkt er en anomali?", quiz_3_6)
    return


@app.cell(hide_code=True)
def _(quiz_3_7):
    quiz_block(r"**Spørsmål 3.7.** *(Felle: Naiv Bayes)* Et Naiv Bayes-filter gir $p(\text{spam}\mid x)=0{,}97$ for en e-post. Hva er mest presist?", quiz_3_7)
    return


@app.cell(hide_code=True)
def _(quiz_3_8):
    quiz_block(r"**Spørsmål 3.8.** *(Felle: policy eller Q)* En agent har en ferdig lært Q-tabell. Hva er den grådige policyen?", quiz_3_8)
    return


@app.cell(hide_code=True)
def _(quiz_3_9):
    quiz_block(r"**Spørsmål 3.9.** *(Felle: tre slags bias)* En rett linje tilpasses data som tydelig følger en bue. Både trenings- og valideringsfeilen er høye. Hvilket utsagn er mest presist?", quiz_3_9)
    return


@app.cell(hide_code=True)
def _(quiz_3_10):
    quiz_block(r"**Spørsmål 3.10.** *(Felle: bagging mot bias)* En trestump (dybde 1) undertilpasser. Hva hjelper mest?", quiz_3_10)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Del 4: Huskelisten

    ## 4. Formelarket i hodet

    Du får ikke noe formelark på eksamen. Her er alt du bør kunne skrive ned fra hukommelsen, med et **kontrolltall** du kan bruke til å sjekke at du husker formelen riktig. Øv slik: dekk til midtkolonnen, skriv formelen på et ark, og sjekk.

    ### Kapittel 1: Veiledet læring

    | Hva | Formel | Kontrolltall |
    |---|---|---|
    | Sigmoid (02) | $\sigma(z)=\dfrac{1}{1+e^{-z}}$, $z=\mathbf w\cdot\mathbf x+b$ | $\sigma(0)=0{,}5$; $\sigma(2)\approx0{,}88$; $\sigma(-2)\approx0{,}12$ |
    | Sigmoid derivert (00) | $\sigma'(z)=\sigma(z)\bigl(1-\sigma(z)\bigr)$ | størst i $z=0$: $0{,}25$ |
    | BCE (02) | $L=-y\ln\hat y-(1-y)\ln(1-\hat y)$ | $y=1$, $\hat y=0{,}8$: $0{,}223$ |
    | Vektet BCE (03) | $L=-w_1\,y\ln\hat y-w_0\,(1-y)\ln(1-\hat y)$ | vekter omvendt av antall |
    | Gradient descent (02) | $\theta\leftarrow\theta-\eta\,\dfrac{\partial L}{\partial\theta}$ | |
    | Gradient, logistisk (02) | $\dfrac{\partial L}{\partial w_j}=(\hat y-y)\,x_j$, $\dfrac{\partial L}{\partial b}=\hat y-y$ | «feil ganger input» |
    | Gradient, $L=\tfrac12(y-f)^2$ (02) | $\dfrac{\partial L}{\partial w}=-(y-f)\,x$, $\dfrac{\partial L}{\partial b}=-(y-f)$ | E24 oppg. 2: $w=1{,}4$, $b=0{,}2$ |
    | Entropi, kryss-entropi (02) | $H(p)=-\sum p_i\log p_i$, $H(p,q)=-\sum p_i\log q_i$ | $p$ = data, $q$ = modell |
    | Metrikker (03) | $\text{TPR}=\dfrac{TP}{TP+FN}$, $\text{FPR}=\dfrac{FP}{FP+TN}$, $\text{TNR}=\dfrac{TN}{TN+FP}$, $\text{Precision}=\dfrac{TP}{TP+FP}$ | TPR, FPR, TNR deler på en **rad**; precision på en **kolonne** |
    | Accuracy, F1 (03) | $\dfrac{TP+TN}{\text{alle}}$, $\quad F_1=\dfrac{2PR}{P+R}$ | |
    | ROC (03) | punkt $(\text{FPR},\text{TPR})$; terskel $1\to(0,0)$, terskel $0\to(1,1)$ | E24 oppg. 5: $(0{,}6;\,0{,}8)$ og $(0{,}2;\,0{,}5)$ |
    | Resampling (03) | under: behold $n_{\text{liten}}$ fra den store; over: legg til $n_{\text{stor}}-n_{\text{liten}}$ | 2000, $90\,\%$ A: $200$ og $1600$ |
    | Bayes (05) | $P(A\mid B)=\dfrac{P(B\mid A)\,P(A)}{P(B)}$, $\;p(x)=\sum_kp(x\mid C_k)p(C_k)$ | |
    | Naiv Bayes (05) | $\hat y=\arg\max_k\,p(C_k)\prod_ip(x_i\mid C_k)$; Laplace: $\dfrac{\text{antall}+1}{N_k+K}$ | |
    | Dimensjonsforbannelsen (05) | $10^d$ bins, $10^{d+1}$ punkter | $d=784$: $10^{785}$ |
    | Gini (06) | $1-\sum p_i^2$; vektet: $\tfrac{n_1}{n}G_1+\tfrac{n_2}{n}G_2$ | $(3,7)\to0{,}42$; maks $0{,}5$ (2 klasser), $1-1/k$ |
    | Entropi i trær (06) | $I=-\sum p_i\log_2p_i$; $\Delta I=I_{\text{før}}-\sum_j\tfrac{n_j}{n}I_j$ | $(3,7)\to0{,}881$ bit; maks $1$ bit |
    | Regresjonstre (06) | velg splitten med **lavest vektet varians** | |
    | MSE (04) | $\dfrac{1}{2N}\sum(y-f)^2$ i notatene ($\tfrac12$ forenkler deriveringen); sklearn og E25 uten $\tfrac12$ | |
    | Bias–varians (04) | $\mathbb E[(y-f)^2]=\text{Bias}^2+\text{Var}+\sigma^2$ | $\sigma^2$ kan ingen modell fjerne |
    | Lineær modell (04) | $n$ features $\to$ $n+1$ parametre | |
    | Kryssvalidering (04) | k-fold: $k$ tilpasninger; LOOCV: $N$ tilpasninger | |
    | AdaBoost (06) | $\alpha=\tfrac12\ln\dfrac{1-\varepsilon}{\varepsilon}$ | $\varepsilon=0{,}25$: $0{,}549$ |
    | Gradient boosting (06) | $F_0=\bar y$, $\;F_{m}=F_{m-1}+\eta\,h_m$ med $h_m\approx y-F_{m-1}$ | |

    ### Kapittel 2: Nevrale nettverk

    | Hva | Formel | Kontrolltall |
    |---|---|---|
    | Perceptron (07) | $\hat y=H(\mathbf w\cdot\mathbf x+b)$; $w_i\leftarrow w_i+\eta(y-\hat y)x_i$, $b\leftarrow b+\eta(y-\hat y)$ | NOT $(-1;\,0{,}5)$, AND $(1,1;\,-1{,}5)$, OR $(1,1;\,-0{,}5)$ |
    | Aktivering (07) | $\text{ReLU}(z)=\max(0,z)$, $\;\text{softmax}(z)_i=\dfrac{e^{z_i}}{\sum_je^{z_j}}$ | softmax$(2,1,0)=(0{,}665;\,0{,}245;\,0{,}090)$ |
    | Lag (07) | $\mathbf a^{(l)}=g\bigl(W^{(l)}\mathbf a^{(l-1)}+\mathbf b^{(l)}\bigr)$; $(m\times n)(n\times1)=(m\times1)$ | |
    | Parametre per lag (07) | $n$ inn, $m$ ut: $\;nm+m$ | $3\to6$: $24$; $16\to16\to32\to16\to4$: $1412$ |
    | Oppdateringer per epoke (07) | full-batch $1$, SGD $N$, mini-batch $N/B$ | $10\,000/500=20$ |

    ### Kapittel 3: Uveiledet læring

    | Hva | Formel | Kontrolltall |
    |---|---|---|
    | Avstand i k-means (08) | $d^2(\mathbf p,\mathbf q)=\sum_j(p_j-q_j)^2$; ny sentroide = gjennomsnittet | |
    | Tilfeldig start lykkes (08) | $k!/k^k$ | $k=2$: $0{,}5$; $3$: $0{,}222$; $5$: $0{,}0384$ |
    | k-means++ (08) | $P(\text{punkt})\propto D^2$ (avstand til nærmeste valgte sentroide) | |
    | Silhouette (08) | $s=\dfrac{b-a}{\max(a,b)}\in[-1,1]$ | $a=2$, $b=5$: $0{,}6$ |
    | DBSCAN (08) | kjernepunkt: minst `min_samples` punkter innenfor $\varepsilon$ (sklearn: punktet selv teller) | støy får label $-1$ |
    | Kovarians (09) | $\text{cov}(x_i,x_j)=\dfrac{1}{N-1}\sum_k(x_{i,k}-\bar x_i)(x_{j,k}-\bar x_j)$ | |
    | Egenverdier $2\times2$ (09) | $\lambda^2-\text{spor}(S)\,\lambda+\det S=0$; $\;S\mathbf e=\lambda\mathbf e$ | $\begin{pmatrix}1&-1\\-1&1\end{pmatrix}$: $\lambda=2,0$ |
    | Forklart varians (09) | $\lambda_k/\sum_j\lambda_j$; projeksjon $z=(\mathbf x-\bar{\mathbf x})\cdot\mathbf e_1$ | |
    | KL-divergens (09) | $D_{KL}(P\Vert Q)=\sum P\log\dfrac PQ\ \ge0$, asymmetrisk | |

    ### Kapittel 4: Reinforcement learning

    | Hva | Formel | Kontrolltall |
    |---|---|---|
    | Q-oppdatering (10) | $Q_{\text{ny}}=(1-\alpha)\,Q+\alpha\bigl(R+\gamma\max_AQ(S',A)\bigr)$; ved `done`: målet er $R$ | $Q=0{,}2$, $R=0$, $\max Q'=0{,}6$, $\alpha=0{,}5$, $\gamma=0{,}9$: $0{,}37$ |
    | $\epsilon$-greedy (10) | beste handling med sannsynlighet $1-\epsilon+\epsilon/\lvert A\rvert$ | |
    | $\epsilon$-decay (10) | $\epsilon_k=\epsilon_0\cdot\text{decay}^k$; $\;k=\dfrac{\ln(\epsilon_{\min}/\epsilon_0)}{\ln\text{decay}}$ | $0{,}999\to0{,}01$: ca. $4600$ |
    | DQN-mål og tap (10) | $y=R+\gamma\max_AQ_{\text{target}}(S',A)$; MSE mot $Q(S,A)$ for **utført** handling | |
    | Notatenes DQN-verdier (10) | `discount=0.95`, `batch_size=32`, target hvert 10. steg, `replay_size=1000`, `lr=0.001` | |

    ### Kapittel 5: Forklarbar AI

    | Hva | Formel | Kontrolltall |
    |---|---|---|
    | Shapley (11) | $\phi_i=\sum_{S\subseteq N\setminus\{i\}}\dfrac{\lvert S\rvert!\,(\lvert N\rvert-\lvert S\rvert-1)!}{\lvert N\rvert!}\bigl(v(S\cup\{i\})-v(S)\bigr)$ | $N=3$: vekter $\tfrac13,\tfrac16,\tfrac16,\tfrac13$ for $\varnothing$, $\{j\}$, $\{k\}$, $\{j,k\}$ |
    | Effektivitet (11) | $\sum_i\phi_i=v(N)$ | E24 oppg. 36: $(\tfrac12,1,\tfrac32)$, sum $3$ |
    | SHAP-additivitet (11) | $f(\mathbf x)=\phi_0+\sum_j\phi_j$, $\phi_0$ = snittprediksjon på bakgrunnsdata | |
    | LIME (11) | $\arg\min_g\,L(f,g,\pi_x)+\Omega(g)$ | |
    | Kostnad (11) | $2^{\lvert N\rvert}$ koalisjoner | |
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Del 5: Regneøkt

    ## 5. Tolv regnestykker i eksamensstil

    Regning gir sikre poeng: når du har regnet riktig, kan du stryke tre alternativer på én gang. Her er tolv nye oppgaver, én av hver regnetype som har vært på eksamen eller som Emnekart §18 peker ut som naturlige kandidater. Bruk kalkulator, skriv mellomregningene, og åpne «Vis løsning» først når du har et svar. Alle fasitsvarene er kontrollregnet i koden til notatboken.

    | Oppgave | Type | Repeter i |
    |---|---|---|
    | 5.1 | Ett gradient descent-steg (logistisk regresjon) | 02, del 6–7 |
    | 5.2 | Forvirringsmatrise → metrikker → ROC-punkt | 03, del 2–5 |
    | 5.3 | Oversampling, undersampling og klassevekter | 03, del 7 |
    | 5.4 | Vektet Gini | 06, del 2 |
    | 5.5 | Informasjonsgevinst | 06, del 3 |
    | 5.6 | Regresjonstre: splitt ved varians | 06, del 6 |
    | 5.7 | Forward pass i et lite nett | 07, del 5 |
    | 5.8 | Én k-means-iterasjon | 08, del 2 |
    | 5.9 | DBSCAN: kjerne, kant og støy | 08, del 6 |
    | 5.10 | PCA: egenverdier og forklart varians | 09, del 3 |
    | 5.11 | Q-oppdatering | 10, del 3 |
    | 5.12 | Shapley-verdi for tre spillere | 11, del 2 |
    """)
    return


@app.cell(hide_code=True)
def _():
    # Every answer in the drills is computed here, and checked against the numbers written in the
    # solutions, so the text and the answer key cannot drift apart.
    from itertools import combinations as _combinations
    from math import factorial as _factorial

    from sklearn.cluster import DBSCAN as _DBSCAN

    # 5.1 logistic GD step
    _x, _w, _b, _y, _eta = np.array([2.0, -1.0]), np.array([0.5, 0.5]), 0.0, 1, 0.1
    _yh = sigmoid(_w @ _x + _b)
    _w_new = _w - _eta * (_yh - _y) * _x
    assert abs(_yh - 0.622) < 5e-4 and abs(_w_new[0] - 0.576) < 5e-4 and abs(_w_new[1] - 0.462) < 5e-4

    # 5.2 confusion matrix
    _TP, _FN, _FP, _TN = 30, 10, 24, 136
    _fpr = _FP / (_FP + _TN)
    _prec = _TP / (_TP + _FP)
    _f1 = 2 * _TP / (2 * _TP + _FP + _FN)
    assert _fpr == 0.15 and _TP / (_TP + _FN) == 0.75 and abs(_prec - 0.556) < 5e-4 and abs(_f1 - 0.638) < 5e-4

    # 5.3 resampling
    _n, _share = 12000, 0.05
    _pos, _neg = round(_n * _share), round(_n * (1 - _share))
    assert (_pos, _neg, _neg - _pos) == (600, 11400, 10800) and abs(_pos / _neg - 0.0526) < 1e-4

    # 5.4 weighted Gini
    _gini = lambda c: 1 - np.sum((np.array(c) / np.sum(c)) ** 2)
    _wg = 5 / 12 * _gini([4, 1]) + 7 / 12 * _gini([2, 5])
    assert abs(_gini([4, 1]) - 0.32) < 1e-9 and abs(_gini([2, 5]) - 0.408) < 5e-4 and abs(_wg - 0.371) < 5e-4

    # 5.5 information gain (bits)
    _H = lambda c: -sum(p * np.log2(p) for p in np.array(c) / np.sum(c) if p > 0)
    _ig = _H([3, 7]) - (4 / 10 * _H([3, 1]) + 6 / 10 * _H([0, 6]))
    assert abs(_H([3, 7]) - 0.881) < 5e-4 and abs(_H([3, 1]) - 0.811) < 5e-4 and abs(_ig - 0.557) < 5e-4

    # 5.6 regression tree split (population variance, as in notebook 06)
    _vx = 2 / 5 * np.var([2, 4]) + 3 / 5 * np.var([9, 11, 13])
    _vy = 3 / 5 * np.var([2, 4, 9]) + 2 / 5 * np.var([11, 13])
    assert abs(_vx - 2.0) < 1e-9 and abs(_vy - 5.6) < 1e-9

    # 5.7 forward pass 2 -> 2 (ReLU) -> 1 (sigmoid)
    _W1, _b1 = np.array([[1.0, -1.0], [0.5, 0.5]]), np.array([0.5, -1.0])
    _h = np.maximum(0, _W1 @ np.array([1.0, 2.0]) + _b1)
    _out = sigmoid(np.array([2.0, 3.0]) @ _h - 0.5)
    assert np.allclose(_h, [0.0, 0.5]) and abs(_out - 0.731) < 5e-4

    # 5.8 one k-means iteration
    _P = np.array([[1, 1], [2, 1], [1, 3], [3, 4], [6, 5], [7, 7]], dtype=float)
    _C = np.array([[2, 2], [6, 6]], dtype=float)
    _lab = (((_P[:, None, :] - _C[None, :, :]) ** 2).sum(axis=2)).argmin(axis=1)
    _mu1, _mu2 = _P[_lab == 0].mean(axis=0), _P[_lab == 1].mean(axis=0)
    assert list(_lab) == [0, 0, 0, 0, 1, 1] and np.allclose(_mu1, [1.75, 2.25]) and np.allclose(_mu2, [6.5, 6.0])

    # 5.9 DBSCAN on a number line (sklearn rule: the point itself counts, >= min_samples)
    _X = np.array([0, 1, 1.5, 2, 5, 5.8, 6.4, 10]).reshape(-1, 1)
    _db = _DBSCAN(eps=1.0, min_samples=3).fit(_X)
    _n_core = len(_db.core_sample_indices_)
    assert _n_core == 4 and list(_db.labels_) == [0, 0, 0, 0, 1, 1, 1, -1]

    # 5.10 PCA eigenvalues of a 2x2 covariance matrix
    _lam = np.sort(np.linalg.eigvalsh(np.array([[6.0, 2.0], [2.0, 3.0]])))[::-1]
    assert np.allclose(_lam, [7, 2]) and abs(_lam[0] / _lam.sum() - 0.778) < 5e-4

    # 5.11 Q-update
    _q = (1 - 0.5) * 0.3 + 0.5 * (-0.1 + 0.9 * 0.8)
    assert abs(_q - 0.46) < 1e-9

    # 5.12 Shapley for N = 3
    _v = {(): 0, (1,): 4, (2,): 2, (3,): 0, (1, 2): 8, (1, 3): 6, (2, 3): 4, (1, 2, 3): 12}

    def _phi(i):
        _others = [j for j in (1, 2, 3) if j != i]
        _tot = 0.0
        for _r in range(3):
            for _S in _combinations(_others, _r):
                _wt = _factorial(_r) * _factorial(3 - _r - 1) / _factorial(3)
                _tot += _wt * (_v[tuple(sorted(_S + (i,)))] - _v[_S])
        return _tot

    _phis = [_phi(i) for i in (1, 2, 3)]
    assert np.allclose(_phis, [6, 4, 2]) and abs(sum(_phis) - 12) < 1e-9

    DRILL = {
        "5.1": float(_w_new[0]), "5.2": _fpr, "5.3": _neg - _pos, "5.4": float(_wg), "5.5": float(_ig),
        "5.6": float(min(_vx, _vy)), "5.7": float(_out), "5.8": float(_mu1[1]), "5.9": _n_core,
        "5.10": float(_lam[0] / _lam.sum()), "5.11": _q, "5.12": _phis[0],
    }
    return (DRILL,)


@app.cell(hide_code=True)
def _():
    calc_5_1 = mo.ui.number(label="w₁ =")
    calc_5_2 = mo.ui.number(label="FPR =")
    calc_5_3 = mo.ui.number(label="Antall kopier =")
    calc_5_4 = mo.ui.number(label="Vektet Gini =")
    calc_5_5 = mo.ui.number(label="ΔI =")
    calc_5_6 = mo.ui.number(label="Vektet varians =")
    calc_5_7 = mo.ui.number(label="ŷ =")
    calc_5_8 = mo.ui.number(label="y-koordinat =")
    calc_5_9 = mo.ui.number(label="Kjernepunkter =")
    calc_5_10 = mo.ui.number(label="Andel =")
    calc_5_11 = mo.ui.number(label="Q_ny =")
    calc_5_12 = mo.ui.number(label="φ₁ =")
    return (
        calc_5_1,
        calc_5_10,
        calc_5_11,
        calc_5_12,
        calc_5_2,
        calc_5_3,
        calc_5_4,
        calc_5_5,
        calc_5_6,
        calc_5_7,
        calc_5_8,
        calc_5_9,
    )


@app.cell(hide_code=True)
def _(DRILL, calc_5_1):
    calc_block(
        r"""**Spørsmål 5.1.** *(Gradient descent)* Logistisk regresjon med BCE. Ett datapunkt $\mathbf x=(2,\,-1)$ med $y=1$. Start i $\mathbf w=(0{,}5;\ 0{,}5)$, $b=0$, og bruk $\eta=0{,}1$. Hva blir $w_1$ etter ett gradient descent-steg? Svar med tre desimaler.""",
        calc_5_1, DRILL["5.1"], 0.002,
        r"""
    **1. Prediksjon.** $z=0{,}5\cdot2+0{,}5\cdot(-1)+0=0{,}5$, så $\hat y=\sigma(0{,}5)=\dfrac1{1+e^{-0{,}5}}\approx0{,}622$.

    **2. Feil.** $\hat y-y=0{,}622-1=-0{,}378$.

    **3. Gradient** («feil ganger input»): $\dfrac{\partial L}{\partial w_1}=-0{,}378\cdot2=-0{,}755$, $\;\dfrac{\partial L}{\partial w_2}=-0{,}378\cdot(-1)=0{,}378$, $\;\dfrac{\partial L}{\partial b}=-0{,}378$.

    **4. Steg.** $w_1=0{,}5-0{,}1\cdot(-0{,}755)=0{,}576$. Tilsvarende $w_2=0{,}5-0{,}0378=0{,}462$ og $b=0{,}038$.

    **Fornuftssjekk:** $\hat y$ var for lav for et punkt med $y=1$. Steget øker $z$ for dette punktet: $w_1$ går opp (fordi $x_1>0$) og $w_2$ ned (fordi $x_2<0$). Vanligste feil: å bruke $(y-\hat y)$ og så trekke fra, slik at steget går feil vei.
    """,
        hint="Regn først ŷ = σ(z). Gradienten er (ŷ − y)·x₁, og steget er w₁ − η·gradient.",
    )
    return


@app.cell(hide_code=True)
def _(DRILL, calc_5_2):
    calc_block(
        r"""**Spørsmål 5.2.** *(Forvirringsmatrise og ROC)* En hurtigtest prøves på $200$ personer, og $40$ av dem er syke (positiv klasse). Ved terskelen $0{,}5$ får du $TP=30$, $FN=10$, $FP=24$ og $TN=136$. Regn ut **FPR**. Bruk løsningen til å finne resten av metrikkene og ROC-punktet.""",
        calc_5_2, DRILL["5.2"], 0.002,
        r"""
    | | Predikert syk | Predikert frisk | Sum |
    |---|---|---|---|
    | **Syk** | $TP=30$ | $FN=10$ | $40$ |
    | **Frisk** | $FP=24$ | $TN=136$ | $160$ |

    - $\text{FPR}=\dfrac{FP}{FP+TN}=\dfrac{24}{160}=0{,}15$ (del på antall **friske**).
    - $\text{TPR}=\text{recall}=\dfrac{30}{40}=0{,}75$, og spesifisitet $=1-0{,}15=0{,}85$.
    - $\text{Precision}=\dfrac{30}{30+24}=\dfrac{30}{54}\approx0{,}556$ (del på alle som fikk **positivt** svar).
    - $F_1=\dfrac{2\cdot0{,}556\cdot0{,}75}{0{,}556+0{,}75}\approx0{,}638$, og accuracy $=\dfrac{30+136}{200}=0{,}83$.

    **ROC-punktet** er $(\text{FPR},\text{TPR})=(0{,}15;\ 0{,}75)$. Senker du terskelen, flytter punktet seg opp og/eller til høyre.

    **Vanligste feil:** å dele $FP$ på alle $200$, eller på $TP+FP$ (det er $1-\text{precision}$).
    """,
        hint="FPR = FP / (FP + TN): del på antall friske.",
    )
    return


@app.cell(hide_code=True)
def _(DRILL, calc_5_3):
    calc_block(
        r"""**Spørsmål 5.3.** *(Ubalanse)* Et datasett har $12\,000$ transaksjoner, og $5\,\%$ av dem er svindel. Du gjør **random oversampling** av svindelklassen til begge klassene er like store. Hvor mange kopier må du legge til?""",
        calc_5_3, DRILL["5.3"], 0.5,
        r"""
    **Klassene:** svindel $=0{,}05\cdot12\,000=600$, normale $=12\,000-600=11\,400$.

    **Oversampling:** svindelklassen skal opp til $11\,400$, så du legger til $11\,400-600=10\,800$ kopier. Risiko: duplikatene kan gi **overtilpasning**.

    **Undersampling** (til sammenligning): behold $600$ normale, så datasettet blir $1\,200$ punkter. Risiko: få data, **undertilpasning**.

    **Klassevekter** i stedet: med $w_{\text{svindel}}=1$ blir $w_{\text{normal}}=600/11\,400\approx0{,}053$ (omvendt av antall).
    """,
        hint="Finn først antall i hver klasse. Den lille klassen skal opp til samme størrelse som den store.",
    )
    return


@app.cell(hide_code=True)
def _(DRILL, calc_5_4):
    calc_block(
        r"""**Spørsmål 5.4.** *(Vektet Gini)* En node har $12$ punkter: $6$ av klasse A og $6$ av klasse B. En splitt gir venstre node $5$ punkter $(4\,A,\ 1\,B)$ og høyre node $7$ punkter $(2\,A,\ 5\,B)$. Hva er den vektede Gini-urenheten etter splitten? Svar med tre desimaler.""",
        calc_5_4, DRILL["5.4"], 0.002,
        r"""
    **Venstre:** $G_V=1-\bigl(\tfrac45\bigr)^2-\bigl(\tfrac15\bigr)^2=1-0{,}64-0{,}04=0{,}32$.

    **Høyre:** $G_H=1-\bigl(\tfrac27\bigr)^2-\bigl(\tfrac57\bigr)^2=1-\tfrac{4+25}{49}=\tfrac{20}{49}\approx0{,}408$.

    **Vektet:** $\tfrac5{12}\cdot0{,}32+\tfrac7{12}\cdot0{,}408=0{,}133+0{,}238=0{,}371$.

    Foreldrenoden har $\text{Gini}=0{,}5$, så splitten senker urenheten. Treet velger splitten med **lavest** vektet Gini.
    """,
        hint="Regn Gini = 1 − Σp² i hvert barn, og vekt med 5/12 og 7/12.",
    )
    return


@app.cell(hide_code=True)
def _(DRILL, calc_5_5):
    calc_block(
        r"""**Spørsmål 5.5.** *(Informasjonsgevinst)* En node har $10$ punkter: $3$ positive og $7$ negative. En splitt gir venstre node $(3$ positive, $1$ negativ$)$ og høyre node $(0$ positive, $6$ negative$)$. Hva er informasjonsgevinsten $\Delta I$ i bit? Svar med tre desimaler.""",
        calc_5_5, DRILL["5.5"], 0.002,
        r"""
    **Før:** $I(\tfrac3{10},\tfrac7{10})=-0{,}3\log_20{,}3-0{,}7\log_20{,}7=0{,}521+0{,}360=0{,}881$ bit.

    **Venstre** (4 punkter): $I(\tfrac34,\tfrac14)=-0{,}75\log_20{,}75-0{,}25\log_20{,}25=0{,}311+0{,}5=0{,}811$ bit.

    **Høyre** (6 punkter): ren node, $I=0$.

    **Etter** (vektet): $\tfrac4{10}\cdot0{,}8113+\tfrac6{10}\cdot0=0{,}3245$.

    $$\Delta I=0{,}8813-0{,}3245\approx0{,}557\text{ bit}.$$

    Treet velger splitten med **størst** informasjonsgevinst. Bruk $\log_2$, ikke $\ln$, når svaret skal være i bit.
    """,
        hint="ΔI = I(før) − vektet snitt av I(etter). Bruk log₂.",
    )
    return


@app.cell(hide_code=True)
def _(DRILL, calc_5_6):
    calc_block(
        r"""**Spørsmål 5.6.** *(Regresjonstre)* Fem punkter har $x=1,2,3,4,5$ og target $y=2,\,4,\,9,\,11,\,13$. Treet vurderer to splitter: $X$: «$x\le2$» og $Y$: «$x\le3$». Regn ut den vektede variansen (del på $n$ i hver node) for begge, og oppgi verdien for splitten treet **velger**.""",
        calc_5_6, DRILL["5.6"], 0.01,
        r"""
    **Splitt $X$** gir $\{2,4\}$ og $\{9,11,13\}$.
    Venstre: snitt $3$, varians $\tfrac{1+1}{2}=1$. Høyre: snitt $11$, varians $\tfrac{4+0+4}{3}=2{,}667$.
    Vektet: $\tfrac25\cdot1+\tfrac35\cdot2{,}667=0{,}4+1{,}6=2{,}0$.

    **Splitt $Y$** gir $\{2,4,9\}$ og $\{11,13\}$.
    Venstre: snitt $5$, varians $\tfrac{9+1+16}{3}=8{,}667$. Høyre: snitt $12$, varians $1$.
    Vektet: $\tfrac35\cdot8{,}667+\tfrac25\cdot1=5{,}2+0{,}4=5{,}6$.

    **Treet velger $X$** med lavest vektet varians, $2{,}0$. Splitten havner i det store hoppet mellom $4$ og $9$. Hvert løv predikerer gjennomsnittet sitt: $3$ og $11$.
    """,
        hint="Lavest vektet varians vinner. Regn snitt og varians i hver node, og vekt med andelen punkter.",
    )
    return


@app.cell(hide_code=True)
def _(DRILL, calc_5_7):
    calc_block(
        r"""**Spørsmål 5.7.** *(Forward pass)* Et $2\to2\to1$-nett har ReLU i det skjulte laget og sigmoid i output. Input er $\mathbf x=(1,\,2)$.
    Skjult lag: $W^{(1)}=\begin{pmatrix}1&-1\\0{,}5&0{,}5\end{pmatrix}$, $\mathbf b^{(1)}=(0{,}5;\ -1)$. Output: $\mathbf w^{(2)}=(2,\,3)$, $b^{(2)}=-0{,}5$.
    Hva er $\hat y$? Svar med tre desimaler.""",
        calc_5_7, DRILL["5.7"], 0.002,
        r"""
    **Skjult lag.** Én rad i $W^{(1)}$ per node:

    - Node 1: $1\cdot1+(-1)\cdot2+0{,}5=-0{,}5$, og $\text{ReLU}(-0{,}5)=0$.
    - Node 2: $0{,}5\cdot1+0{,}5\cdot2-1=0{,}5$, og $\text{ReLU}(0{,}5)=0{,}5$.

    **Output.** $z=2\cdot0+3\cdot0{,}5-0{,}5=1{,}0$, så $\hat y=\sigma(1)=\dfrac1{1+e^{-1}}\approx0{,}731$.

    **Dimensjonssjekk:** $(2\times2)(2\times1)=(2\times1)$, så $(1\times2)(2\times1)=(1\times1)$. **Parametre:** $(2\cdot2+2)+(2\cdot1+1)=9$.
    """,
        hint="Regn de to skjulte nodene, bruk ReLU (negative blir 0), og så sigmoid på output.",
    )
    return


@app.cell(hide_code=True)
def _(DRILL, calc_5_8):
    calc_block(
        r"""**Spørsmål 5.8.** *(k-means)* Seks punkter: $A(1,1)$, $B(2,1)$, $C(1,3)$, $D(3,4)$, $E(6,5)$, $F(7,7)$. Startsentroidene er $\boldsymbol\mu_1=(2,2)$ og $\boldsymbol\mu_2=(6,6)$. Gjør **én** runde (tildel, oppdater). Hva er $y$-koordinaten til den nye $\boldsymbol\mu_1$?""",
        calc_5_8, DRILL["5.8"], 0.01,
        r"""
    **Tildel** med $d^2=\sum_j(p_j-q_j)^2$:

    | Punkt | $d^2$ til $\boldsymbol\mu_1=(2,2)$ | $d^2$ til $\boldsymbol\mu_2=(6,6)$ | Klynge |
    |---|---|---|---|
    | $A(1,1)$ | $1+1=2$ | $25+25=50$ | 1 |
    | $B(2,1)$ | $0+1=1$ | $16+25=41$ | 1 |
    | $C(1,3)$ | $1+1=2$ | $25+9=34$ | 1 |
    | $D(3,4)$ | $1+4=5$ | $9+4=13$ | 1 |
    | $E(6,5)$ | $16+9=25$ | $0+1=1$ | 2 |
    | $F(7,7)$ | $25+25=50$ | $1+1=2$ | 2 |

    **Oppdater** til gjennomsnittet: $\boldsymbol\mu_1=\bigl(\tfrac{1+2+1+3}{4},\ \tfrac{1+1+3+4}{4}\bigr)=(1{,}75;\ 2{,}25)$ og $\boldsymbol\mu_2=(6{,}5;\ 6)$.

    Punktet $D$ er det eneste som er «i midten», men det er likevel nærmest $\boldsymbol\mu_1$. Neste runde ville gitt samme tildeling, så algoritmen stopper.
    """,
        hint="Tildel hvert punkt til nærmeste sentroide med d², og ta gjennomsnittet av y-koordinatene i klynge 1.",
    )
    return


@app.cell(hide_code=True)
def _(DRILL, calc_5_9):
    calc_block(
        r"""**Spørsmål 5.9.** *(DBSCAN)* Åtte punkter på en tallinje: $0;\ 1;\ 1{,}5;\ 2;\ 5;\ 5{,}8;\ 6{,}4;\ 10$. Kjør DBSCAN med $\varepsilon=1$ og `min_samples` $=3$, der punktet selv teller med (som i scikit-learn). Hvor mange **kjernepunkter** blir det?""",
        calc_5_9, DRILL["5.9"], 0.5,
        r"""
    Tell punktene innenfor avstand $1$ (punktet selv inkludert):

    | Punkt | Naboer innenfor $\varepsilon=1$ | Antall | Type |
    |---|---|---|---|
    | $0$ | $0,\ 1$ | $2$ | kant (nær kjernen $1$) |
    | $1$ | $0,\ 1,\ 1{,}5,\ 2$ | $4$ | **kjerne** |
    | $1{,}5$ | $1,\ 1{,}5,\ 2$ | $3$ | **kjerne** |
    | $2$ | $1,\ 1{,}5,\ 2$ | $3$ | **kjerne** |
    | $5$ | $5,\ 5{,}8$ | $2$ | kant (nær kjernen $5{,}8$) |
    | $5{,}8$ | $5,\ 5{,}8,\ 6{,}4$ | $3$ | **kjerne** |
    | $6{,}4$ | $5{,}8,\ 6{,}4$ | $2$ | kant (nær kjernen $5{,}8$) |
    | $10$ | $10$ | $1$ | **støy** (label $-1$) |

    **Fire kjernepunkter**, to klynger ($\{0;\,1;\,1{,}5;\,2\}$ og $\{5;\,5{,}8;\,6{,}4\}$) og ett støypunkt. Merk at $2$ og $1$ har avstand nøyaktig $1$, og det teller ($\le\varepsilon$).

    Notatene (s. 45) sier «større enn `min_samples`» uten å si om punktet selv teller. Les alltid hvordan en oppgave definerer det.
    """,
        hint="Tell punkter innenfor avstand 1, inkludert punktet selv. Kjernepunkt: minst 3.",
    )
    return


@app.cell(hide_code=True)
def _(DRILL, calc_5_10):
    calc_block(
        r"""**Spørsmål 5.10.** *(PCA)* Kovariansmatrisen til et datasett er $S=\begin{pmatrix}6&2\\2&3\end{pmatrix}$. Hvor stor andel av variansen forklarer PC1? Svar som desimaltall med tre desimaler.""",
        calc_5_10, DRILL["5.10"], 0.002,
        r"""
    **Egenverdier.** $\det(S-\lambda I)=(6-\lambda)(3-\lambda)-4=0$ gir $\lambda^2-9\lambda+14=0$ (spor $9$, determinant $18-4=14$).

    $$\lambda=\frac{9\pm\sqrt{81-56}}{2}=\frac{9\pm5}{2}\quad\Rightarrow\quad\lambda_1=7,\ \lambda_2=2 .$$

    **Andel:** $\dfrac{7}{7+2}=\dfrac79\approx0{,}778$.

    **Retningen (PC1):** $(S-7I)\mathbf e=0$ gir $-e_1+2e_2=0$, så $\mathbf e_1=\tfrac1{\sqrt5}(2,1)$. PC2 står vinkelrett på den: $\tfrac1{\sqrt5}(1,-2)$. Kontroll: $\lambda_1+\lambda_2=9=$ summen av variansene på diagonalen.
    """,
        hint="For 2×2: λ² − spor·λ + det = 0. Andelen er λ₁ / (λ₁ + λ₂).",
    )
    return


@app.cell(hide_code=True)
def _(DRILL, calc_5_11):
    calc_block(
        r"""**Spørsmål 5.11.** *(Q-læring)* Hvert steg koster litt: $R=-0{,}1$. Gammel verdi $Q(S,A)=0{,}3$, og den beste Q-verdien i neste tilstand er $\max_AQ(S',A)=0{,}8$. Episoden fortsetter. Med $\alpha=0{,}5$ og $\gamma=0{,}9$: hva er $Q_{\text{ny}}(S,A)$? Svar med to desimaler.""",
        calc_5_11, DRILL["5.11"], 0.005,
        r"""
    **Målet:** $R+\gamma\max_AQ(S',A)=-0{,}1+0{,}9\cdot0{,}8=-0{,}1+0{,}72=0{,}62$.

    **Oppdateringen:** $Q_{\text{ny}}=(1-0{,}5)\cdot0{,}3+0{,}5\cdot0{,}62=0{,}15+0{,}31=0{,}46$.

    Samme svar med gradient descent-formen: $Q+\alpha(\text{mål}-Q)=0{,}3+0{,}5\cdot(0{,}62-0{,}3)=0{,}46$.

    Hadde episoden sluttet her (`done=True`), ville målet bare vært $R=-0{,}1$, og $Q_{\text{ny}}=0{,}15-0{,}05=0{,}10$.
    """,
        hint="Regn målet R + γ·maxQ′ først, og bland så med (1 − α)·Q.",
    )
    return


@app.cell(hide_code=True)
def _(DRILL, calc_5_12):
    calc_block(
        r"""**Spørsmål 5.12.** *(Shapley)* Tre spillere har $v(\varnothing)=0$, $v(1)=4$, $v(2)=2$, $v(3)=0$, $v(\{1,2\})=8$, $v(\{1,3\})=6$, $v(\{2,3\})=4$ og $v(\{1,2,3\})=12$. Regn ut $\phi_1$.""",
        calc_5_12, DRILL["5.12"], 0.01,
        r"""
    Koalisjonene uten spiller 1 er $\varnothing,\{2\},\{3\},\{2,3\}$ med vektene $\tfrac13,\tfrac16,\tfrac16,\tfrac13$.

    $$\phi_1=\tfrac13(4-0)+\tfrac16(8-2)+\tfrac16(6-0)+\tfrac13(12-4)=\tfrac43+1+1+\tfrac83=6 .$$

    På samme måte er $\phi_2=\tfrac13\cdot2+\tfrac16\cdot4+\tfrac16\cdot4+\tfrac13\cdot6=4$ og $\phi_3=12-6-4=2$.

    **Kontroll (effektivitet):** $6+4+2=12=v(\{1,2,3\})$. På eksamen kan denne kontrollen alene ofte stryke to eller tre alternativer.
    """,
        hint="Fire marginale bidrag v(S ∪ {1}) − v(S), med vektene 1/3, 1/6, 1/6, 1/3.",
    )
    return


@app.cell(hide_code=True)
def _():
    # The mock exam. Each question: id, part, topic, nb (where to review), stem (markdown),
    # options [(plain-text label, note shown after «Lever»)], correct (index 0-3).
    # Part 11 is a bonus in the 2024 style and does not count in the score.
    PART_TITLES = {
        1: "Data, preprosessering og logistisk regresjon",
        2: "Bayes, ubalanserte data og beslutningstrær",
        3: "Ensemble-modeller",
        4: "Regresjon, validering og bias–varians",
        5: "Nevrale nettverk",
        6: "Klynging",
        7: "Dimensjonsreduksjon og anomalideteksjon",
        8: "Reinforcement learning og Q-læring",
        9: "Deep Q-learning",
        10: "Kodelesing",
        11: "Bonus i 2024-stil: forklarbar AI og etikk (teller ikke)",
    }
    MOCK = [
        # ---------------- Part 1 ----------------
        dict(id="1.1", part=1, topic="§3 Datalekkasje", nb="01, del 7 (og 04, del 7)", correct=2,
             stem=r"Du skal velge hyperparametre med et valideringssett og til slutt rapportere resultatet på et testsett. Featurene skal min–maks-skaleres. Hvilken framgangsmåte er riktig?",
             options=[
                 ("Skaler hele datasettet først, så alle delene får nøyaktig samme skala, og splitt deretter i trening, validering og test.",
                  r"Skaleren ser da min og maks fra validerings- og testdataene. Det er datalekkasje, selv om skalaen blir «lik»."),
                 ("Fit en egen skaler på hver av de tre delene, slik at hver del havner pent i [0, 1].",
                  r"Da betyr samme råverdi ulike ting i de tre delene. Testdata skal skaleres med treningsdataenes regel."),
                 ("Splitt først. Fit skaleren bare på treningsdelen, og bruk den (transform) på trening, validering og test.",
                  r"Alt modellen lærer, også skalerens min og maks, skal komme fra treningsdataene. Validering og test behandles som nye data. Samme regel gjelder `StandardScaler`, `PolynomialFeatures` og PCA."),
                 ("Splitt først, og fit skaleren på testdelen, siden modellen til slutt skal vurderes på testdataene.",
                  r"Testdata skal aldri brukes til å lære noe. Da lekker testinformasjon inn, og testresultatet blir for optimistisk."),
             ]),
        dict(id="1.2", part=1, topic="§4 Sigmoid", nb="02, del 3", correct=0,
             stem=r"En logistisk regresjonsmodell regner ut $z=\mathbf w\cdot\mathbf x+b=-2$ for en passasjer. Klassifiseringsterskelen er $0{,}5$. Hva er riktig?",
             options=[
                 ("ŷ = σ(−2) ≈ 0,12, så modellen predikerer klasse 0.",
                  r"$\sigma(-2)=1/(1+e^{2})\approx0{,}12<0{,}5$. Negativ $z$ gir $\hat y$ under $0{,}5$, men aldri nøyaktig $0$."),
                 ("ŷ = −2, så modellen predikerer klasse 0.",
                  r"$z$ er poengsummen **før** sigmoid. $\hat y=\sigma(z)$ ligger alltid i $(0,1)$."),
                 ("ŷ = σ(−2) ≈ 0,88, så modellen predikerer klasse 1.",
                  r"$0{,}88$ er $\sigma(+2)$. Fortegnet er byttet: negativ $z$ gir $\hat y<0{,}5$."),
                 ("ŷ = 0, fordi sigmoid gir 0 for alle negative verdier av z.",
                  r"Det er Heaviside-funksjonen som hopper. Sigmoid er glatt og gir et tall strengt mellom 0 og 1."),
             ]),
        dict(id="1.3", part=1, topic="§4 Gradient for logistisk regresjon", nb="02, del 6", correct=3,
             stem=r"Logistisk regresjon trenes med BCE-tap. Hva er den partielle deriverte $\partial L/\partial w_j$ for ett datapunkt?",
             options=[
                 ("ŷ(1 − ŷ) · xⱼ",
                  r"$\hat y(1-\hat y)$ er den deriverte av sigmoid. I utledningen forkortes den bort mot BCE-leddet."),
                 ("(y − ŷ) · xⱼ",
                  r"Fortegnet er snudd. $(y-\hat y)x_j$ er **minus** gradienten. Spørsmålet ber om gradienten selv."),
                 ("−y · ln(ŷ) · xⱼ",
                  r"Det er en del av tapet ganget med $x_j$, ikke en derivert."),
                 ("(ŷ − y) · xⱼ",
                  r"«Feil ganger input»: $\partial L/\partial w_j=(\hat y-y)x_j$ og $\partial L/\partial b=\hat y-y$. Steget blir $w_j\leftarrow w_j-\eta(\hat y-y)x_j$."),
             ]),
        dict(id="1.4", part=1, topic="§4 BCE", nb="02, del 4", correct=1,
             stem=r"Et datapunkt har $y=0$, men modellen gir $\hat y=0{,}99$. Hva kan du si om BCE-tapet $L=-y\ln\hat y-(1-y)\ln(1-\hat y)$ for dette punktet?",
             options=[
                 ("L ≈ 0,01, fordi bare det ene leddet er med.",
                  r"Det er riktig at bare leddet $-(1-y)\ln(1-\hat y)$ er med, men det er $-\ln0{,}01\approx4{,}6$, ikke $0{,}01$."),
                 ("L ≈ 4,6: modellen er svært sikker og tar feil, og det straffes hardt.",
                  r"$y=0$ gir $L=-\ln(1-0{,}99)=-\ln0{,}01\approx4{,}6$. Logaritmen gjør at sikre feil koster mye."),
                 ("L er negativ, fordi logaritmen av et tall mellom 0 og 1 alltid er negativ.",
                  r"Minustegnet foran snur fortegnet. BCE er aldri negativ."),
                 ("L = 0,99, fordi tapet er lik den predikerte sannsynligheten.",
                  r"Tapet er minus logaritmen av sannsynligheten for den **riktige** klassen, ikke $\hat y$ selv."),
             ]),
        # ---------------- Part 2 ----------------
        dict(id="2.1", part=2, topic="§6 Bayes' teorem", nb="05, del 1", correct=1,
             stem=r"En sykdom rammer $1\,\%$ av befolkningen. En test er positiv for $99\,\%$ av de syke og for $2\,\%$ av de friske. Omtrent hvor stor er $P(\text{syk}\mid\text{positiv test})$?",
             options=[
                 ("0,99",
                  r"Det er $P(\text{positiv}\mid\text{syk})$. Å bytte om på «gitt» er den klassiske Bayes-feilen."),
                 ("0,33",
                  r"$P(+)=0{,}01\cdot0{,}99+0{,}99\cdot0{,}02=0{,}0099+0{,}0198=0{,}0297$, så $P(\text{syk}\mid+)=0{,}0099/0{,}0297=\tfrac13$. Den lille prioren drar posterior ned."),
                 ("0,98",
                  r"$0{,}98$ er andelen friske som tester **negativt** (spesifisiteten). Det svarer ikke på spørsmålet."),
                 ("0,01",
                  r"Det er prioren, sannsynligheten **før** du kjenner testsvaret. Et positivt svar skal øke den."),
             ]),
        dict(id="2.2", part=2, topic="§6 Naiv Bayes og glatting", nb="05, del 3", correct=0,
             stem=r"I treningsdataene til et Naiv Bayes-spamfilter står ordet «lotteri» aldri i en vanlig e-post. Det brukes ingen glatting. En ny e-post inneholder «lotteri» og ellers mange typiske ord fra vanlige e-poster. Hva skjer?",
             options=[
                 ("Produktet p(vanlig) · ∏ p(xᵢ | vanlig) blir 0, så klassen «vanlig» kan ikke vinne, uansett de andre ordene.",
                  r"Én faktor lik $0$ gjør hele produktet $0$. Derfor bruker man Laplace-glatting: $(\text{antall}+1)/(N_k+K)$."),
                 ("Modellen hopper over «lotteri», fordi ordet ikke finnes i klassen «vanlig».",
                  r"Naiv Bayes hopper ikke over noe. Faktoren for ordet er $0$, og den ganges inn."),
                 ("Evidensen p(x) blir 0 for denne e-posten, så posterior kan ikke regnes ut for noen av de to klassene.",
                  r"$p(x)$ er summen over **begge** klassene. Spam-leddet er fortsatt positivt, så $p(x)>0$."),
                 ("Svaret blir kalibrert, fordi en sannsynlighet på 0 fjerner all usikkerhet om hvilken klasse e-posten hører til.",
                  r"Naiv Bayes er ikke kalibrert, og en tilfeldig null gjør ikke svaret mer pålitelig, tvert imot."),
             ]),
        dict(id="2.3", part=2, topic="§5 Klassevekter", nb="03, del 7", correct=3,
             stem=r"Et treningssett har $4000$ negative og $1000$ positive eksempler. Du bruker vektet BCE, $L=-w_1\,y\ln\hat y-w_0(1-y)\ln(1-\hat y)$, og gir den positive klassen $w_1=1$. Hvilken $w_0$ er omvendt proporsjonal med klassestørrelsen?",
             options=[
                 ("w₀ = 4",
                  r"Feil retning: da får den **store** klassen mest vekt. Vektene skal gå omvendt av antall."),
                 ("w₀ = 0,8",
                  r"$0{,}8$ er andelen negative ($4000/5000$). Vekten skal være forholdet $1000/4000$."),
                 ("w₀ = 1",
                  r"Like vekter gjør ingenting med ubalansen."),
                 ("w₀ = 0,25",
                  r"$w_0/w_1=1000/4000=0{,}25$. Hver positiv teller fire ganger så mye som en negativ, så klassene bidrar like mye totalt."),
             ]),
        dict(id="2.4", part=2, topic="§7 Gini og informasjonsgevinst", nb="06, del 2–3", correct=2,
             stem=r"En node har $4$ punkter av klasse A og $4$ av klasse B. Splitt $S_1$ gir barna $(4\,A,\ 0\,B)$ og $(0\,A,\ 4\,B)$. Splitt $S_2$ gir $(2\,A,\ 2\,B)$ og $(2\,A,\ 2\,B)$. Hva er riktig?",
             options=[
                 ("S₂ er best, fordi begge barna har nøyaktig like mange punkter av hver klasse, akkurat som foreldrenoden.",
                  r"Like mange av hver klasse er **mest** blandet ($\text{Gini}=0{,}5$). Treet vil ha rene barn."),
                 ("Splittene er like gode, fordi begge deler noden i to like store barn.",
                  r"Størrelsen på barna avgjør ikke. Det er hvor rene de blir."),
                 ("S₁ gir vektet Gini 0 og informasjonsgevinst 1 bit; S₂ gir informasjonsgevinst 0.",
                  r"Foreldrenoden har $\text{Gini}=0{,}5$ og entropi $1$ bit. $S_1$ gir rene barn, så gevinsten er $1$ bit. $S_2$ gir barn som er like blandet som foreldrenoden, så gevinsten er $0$."),
                 ("S₁ gir vektet Gini 0,5, fordi foreldrenoden har Gini 0,5.",
                  r"$0{,}5$ er Gini **før** splitten. Etter $S_1$ er begge barna rene, så den vektede Gini er $0$."),
             ]),
        # ---------------- Part 3 ----------------
        dict(id="3.1", part=3, topic="§9 Bagging og varians", nb="06, del 8", correct=0,
             stem=r"Hvilken modell har mest å tjene på bagging?",
             options=[
                 ("Et dypt beslutningstre som får helt ulik form når treningsdataene endres litt.",
                  r"Bagging tar gjennomsnittet av mange modeller trent på bootstrap-utvalg, og det demper **varians**. Et dypt tre har høy varians."),
                 ("En lineær modell som undertilpasser fordi dataene er sterkt krumme.",
                  r"Undertilpasning er høy **bias**. Gjennomsnittet av mange rette linjer er fortsatt en rett linje."),
                 ("En trestump (dybde 1) med høy feil både på trening og validering.",
                  r"Også høy bias. Mot bias hjelper boosting, ikke bagging."),
                 ("En modell som gir nesten de samme prediksjonene uansett hvilket treningssett den får.",
                  r"Den har allerede lav varians. Det er lite å vinne på å ta snittet av nesten like modeller."),
             ]),
        dict(id="3.2", part=3, topic="§9 Bootstrap", nb="06, del 8 (og 04, del 8)", correct=2,
             stem=r"Du trekker et bootstrap-utvalg med $N$ punkter fra et treningssett med $N$ punkter. Hva er riktig?",
             options=[
                 ("Hvert punkt kommer med nøyaktig én gang, bare i en ny tilfeldig rekkefølge, så ingen informasjon går tapt.",
                  r"Det er en stokking. Bootstrap trekker **med tilbakelegging**."),
                 ("Utvalget er én av k ikke-overlappende deler, som i k-fold kryssvalidering.",
                  r"Det er kryssvalidering. Bootstrap-utvalg overlapper og kan ha duplikater."),
                 ("Noen punkter kan komme med flere ganger, mens andre ikke kommer med i det hele tatt.",
                  r"Trekking med tilbakelegging gir duplikater og «hull». Derfor blir modellene i bagging ulike."),
                 ("Utvalget består bare av punktene som den forrige modellen klassifiserte feil.",
                  r"Det minner om boosting. Bootstrap trekker tilfeldig fra alle punktene."),
             ]),
        dict(id="3.3", part=3, topic="§9 Boosting mot bagging", nb="06, del 10–12", correct=1,
             stem=r"Hva skiller boosting fra bagging?",
             options=[
                 ("Boosting trener modellene parallelt på bootstrap-utvalg og tar gjennomsnittet til slutt.",
                  r"Dette er en beskrivelse av bagging."),
                 ("Boosting trener modellene etter hverandre, og hver ny modell fokuserer på det de forrige gjorde feil.",
                  r"Boosting er **sekvensielt**: AdaBoost øker vekten på feilklassifiserte punkter, gradient boosting lærer restfeilen. Bagging er parallelt."),
                 ("Boosting bruker bare dype trær, mens bagging bare bruker trestumper.",
                  r"Snarere omvendt: boosting bruker ofte svake modeller som stumper. Ingen av metodene krever én bestemt dybde."),
                 ("Boosting reduserer først og fremst variansen ved å gjøre modellene så uavhengige av hverandre som mulig.",
                  r"Uavhengige modeller og lavere varians er bagging og random forest. I boosting avhenger hver modell av de forrige."),
             ]),
        dict(id="3.4", part=3, topic="§9 Gradient boosting", nb="06, del 11", correct=1,
             stem=r"Gradient boosting for regresjon starter med $F_0=10$ (gjennomsnittet av targets). For et punkt med $y=16$ er residualen $y-F_0=6$, og det første treet, som er tilpasset residualene, predikerer $h_1=6$ for punktet. Læringsraten er $\eta=0{,}1$. Hva blir $F_1$ for punktet?",
             options=[
                 ("16",
                  r"Det ville vært riktig med $\eta=1$. Læringsraten gjør at hvert tre bare tar et lite steg."),
                 ("10,6",
                  r"$F_1=F_0+\eta h_1=10+0{,}1\cdot6=10{,}6$. Treet lærte residualen, så du **legger til**."),
                 ("9,4",
                  r"Minus passer bare når treet lærer gradienten $-(y-F)$. Notatene skriver `previous_ensemble - learning_rate * new_tree`, men her er treet tilpasset residualen $y-F$, så fortegnet er pluss."),
                 ("6,6",
                  r"Du har lagt $\eta h_1$ til residualen i stedet for til prediksjonen $F_0$."),
             ]),
        # ---------------- Part 4 ----------------
        dict(id="4.1", part=4, topic="§8 Bias–varians-dekomponering", nb="04, del 9", correct=2,
             stem=r"Forventet kvadratfeil kan deles opp som $\mathbb E[(y-f)^2]=\text{Bias}^2+\text{Var}+\sigma^2$. Hvilket ledd kan **ingen** modell gjøre mindre, uansett hvor mye data du har?",
             options=[
                 ("Bias², fordi den induktive biasen er bestemt av dataene.",
                  r"Bias kan senkes med en mer fleksibel modell. Den induktive biasen er bestemt av **modellen**, ikke av dataene."),
                 ("Var, fordi det alltid er tilfeldig hvilket treningssett du får.",
                  r"Varians kan senkes med mer data, en enklere modell eller bagging."),
                 ("σ², støyen i selve targetverdiene.",
                  r"$\sigma^2$ er tilfeldigheten i $y$ selv. Selv den sanne funksjonen $F(x)$ bommer med $\sigma^2$ i snitt."),
                 ("Ingen av dem: med uendelig mye data går alle tre leddene mot null.",
                  r"Mer data hjelper på varians, men støyen i målingene forsvinner ikke."),
             ]),
        dict(id="4.2", part=4, topic="§8 Kryssvalidering", nb="04, del 8", correct=0,
             stem=r"Hva er riktig om 5-fold kryssvalidering?",
             options=[
                 ("Dataene deles i 5 ikke-overlappende deler; hver del er validering én gang, og modellen trenes 5 ganger.",
                  r"Snittet (± standardavvik) av de fem valideringsfeilene er anslaget. Testsettet røres ikke."),
                 ("Det trekkes 5 utvalg med tilbakelegging, og modellen trenes én gang på hvert av dem.",
                  r"Med tilbakelegging er bootstrap. k-fold bruker **ikke-overlappende** deler."),
                 ("Testsettet deles i 5 deler, og hyperparameteren velges ut fra snittet på testdelene.",
                  r"Testsettet skal ikke brukes til å velge noe. Kryssvalidering deler **treningsdataene**."),
                 ("Modellen tilpasses én gang på alle treningsdataene og evalueres deretter på 5 ulike deler av de samme dataene.",
                  r"Da har modellen sett alle delene under treningen. I k-fold trenes en ny modell uten valideringsdelen hver gang."),
             ]),
        dict(id="4.3", part=4, topic="§8 Over- og undertilpasning", nb="04, del 7", correct=3,
             stem=r"En regresjonsmodell har trenings-MSE $40$ og validerings-MSE $42$. Andre modeller på de samme dataene får validerings-MSE rundt $10$. Hva er den beste diagnosen?",
             options=[
                 ("Overtilpasning (høy varians), fordi valideringsfeilen er høyere enn treningsfeilen.",
                  r"Valideringsfeilen er nesten alltid litt høyere. Overtilpasning er et **stort** gap med lav treningsfeil."),
                 ("Datalekkasje, fordi trenings- og valideringsfeilen er nesten like.",
                  r"Lekkasje gir mistenkelig **gode** resultater. Her er begge feilene dårlige."),
                 ("Modellen generaliserer perfekt, fordi gapet mellom feilene er lite.",
                  r"Et lite gap betyr bare at den er like dårlig på nye data som på treningsdataene."),
                 ("Undertilpasning (høy bias): begge feilene er høye og nesten like.",
                  r"Høy feil på **både** trening og validering betyr at modellen er for enkel, som modell A i eksamen 2025, oppgave 4.3."),
             ]),
        dict(id="4.4", part=4, topic="§8 Polynomregresjon", nb="04, del 6", correct=1,
             stem=r"Du lager modellen $f(x)=\beta_0+\beta_1x+\beta_2x^2$ ved å legge til $x^2$ som en ny feature, og trener med MSE. Hva er riktig?",
             options=[
                 ("Modellen er ikke lenger lineær i parametrene når x² er med, så MSE-tapet er ikke lenger konvekst.",
                  r"$x^2$ er bare et tall du regner ut fra dataene. Modellen er $\beta_0+\beta_1x_1+\beta_2x_2$ med $x_2=x^2$, altså lineær i $\beta$."),
                 ("Den er fortsatt lineær i parametrene, så den trenes som vanlig lineær regresjon med én ekstra feature.",
                  r"Det er feature engineering. Kurven blir krum i $x$, men tapet er like konvekst som før."),
                 ("Kvadratleddet gjør at modellen alltid overtilpasser.",
                  r"Grad 2 kan godt være riktig kompleksitet. Om den overtilpasser, ser du på valideringsfeilen."),
                 ("Modellen kan fortsatt bare lage rette linjer, fordi den formelt sett fortsatt er en lineær regresjonsmodell.",
                  r"«Lineær» gjelder parametrene. Som funksjon av $x$ er dette en parabel."),
             ]),
        # ---------------- Part 5 ----------------
        dict(id="5.1", part=5, topic="§10 Parametertelling", nb="07, del 6", correct=2,
             stem=r"Et fully connected nett har arkitekturen $4\to8\to3$ (4 inputs, ett skjult lag med 8 noder og 3 outputs). Hvor mange parametre (vekter og bias) har nettet?",
             options=[
                 ("56", r"$4\cdot8+8\cdot3=56$ er bare vektene. Hver node i det skjulte laget og i output-laget har også en bias."),
                 ("59", r"Du har tatt med biasene i output-laget, men glemt de $8$ i det skjulte laget."),
                 ("67", r"$(4\cdot8+8)+(8\cdot3+3)=40+27=67$. Regelen er $nm+m$ per lag."),
                 ("15", r"$15$ er antall noder ($4+8+3$), ikke antall parametre."),
             ]),
        dict(id="5.2", part=5, topic="§10 Mini-batch og epoker", nb="07, del 8", correct=0,
             stem=r"Du har $N=3000$ treningspunkter, bruker mini-batch med batch size $B=100$, og trener i $5$ epoker. Hvor mange ganger oppdateres vektene totalt?",
             options=[
                 ("150", r"$N/B=30$ oppdateringer per epoke, ganger $5$ epoker $=150$."),
                 ("30", r"$30$ er per epoke. Du trener i $5$ epoker."),
                 ("15 000", r"Det er antall oppdateringer med SGD (ett punkt per oppdatering) over $5$ epoker."),
                 ("5", r"Én oppdatering per epoke er full-batch gradient descent."),
             ]),
        dict(id="5.3", part=5, topic="§10 Aktivering i output-laget", nb="07, del 4", correct=3,
             stem=r"Et nett skal sortere bilder i $10$ klasser, og hvert bilde hører til nøyaktig én klasse. Hvilken aktiveringsfunksjon passer i output-laget?",
             options=[
                 ("ReLU, fordi den er standard i nevrale nett.",
                  r"ReLU er standard i **skjulte** lag. Den gir ikke sannsynligheter som summerer til 1."),
                 ("Heaviside, fordi svaret skal være én bestemt klasse.",
                  r"Heaviside har derivert $0$ nesten overalt og kan ikke trenes med gradient descent."),
                 ("Ingen aktivering, fordi output-laget gir ett tall per klasse.",
                  r"Ingen aktivering brukes ved **regresjon**. Ved klassifisering vil vi ha sannsynligheter."),
                 ("Softmax, som gir 10 tall mellom 0 og 1 som summerer til 1.",
                  r"Softmax gjør ti tall om til en sannsynlighetsfordeling, og passer med kryss-entropi for flere klasser."),
             ]),
        dict(id="5.4", part=5, topic="§10 Perceptron og Rosenblatt", nb="07, del 2", correct=1,
             stem=r"Et perceptron har $\mathbf w=(1,\,-1)$, $b=0$ og læringsrate $\eta=0{,}5$. Treningspunktet er $\mathbf x=(1,\,2)$ med fasit $y=1$. Hva gir ett steg med Rosenblatts regel $w_i\leftarrow w_i+\eta(y-\hat y)x_i$ og $b\leftarrow b+\eta(y-\hat y)$?",
             options=[
                 ("Ingen endring, fordi perceptronet allerede svarer riktig.",
                  r"Sjekk prediksjonen: $z=1\cdot1+(-1)\cdot2+0=-1<0$, så $\hat y=0\neq y$."),
                 ("w = (1,5; 0) og b = 0,5",
                  r"$\hat y=H(-1)=0$, så $y-\hat y=1$. $w_1=1+0{,}5\cdot1\cdot1=1{,}5$, $w_2=-1+0{,}5\cdot1\cdot2=0$ og $b=0{,}5$."),
                 ("w = (1,5; −0,5) og b = 0,5",
                  r"Du har glemt å gange med $x_i$ (samme feil som i notatenes likn. 90). $w_2$ skal endres med $0{,}5\cdot1\cdot2=1$."),
                 ("w = (0,5; −2) og b = −0,5",
                  r"Fortegnet er snudd. Når $y-\hat y=+1$, skal vektene flyttes **mot** $\mathbf x$."),
             ]),
        # ---------------- Part 6 ----------------
        dict(id="6.1", part=6, topic="§11 k-means og initialisering", nb="08, del 3", correct=1,
             stem=r"Du kjører k-means to ganger på de samme dataene med samme $k$, og får ulike klynger. Hva er den mest sannsynlige forklaringen?",
             options=[
                 ("k-means maksimerer silhouette, og silhouette regnes ut fra et tilfeldig utvalg av punkter.",
                  r"k-means minimerer **inertia** (sum av kvadrerte avstander til egen sentroide), ikke silhouette."),
                 ("Startsentroidene velges tilfeldig, og algoritmen kan stoppe i et lokalt minimum av inertia.",
                  r"Ulike starter kan gi ulike sluttklynger. Derfor bruker man k-means++ og flere starter."),
                 ("k-means trekker et nytt bootstrap-utvalg av dataene i hver kjøring, slik random forest gjør.",
                  r"Bootstrap hører til bagging. Vanlig k-means bruker alle punktene."),
                 ("k-means velger selv en ny verdi av k i hver kjøring.",
                  r"Spørsmålet sier at $k$ er den samme. $k$ er en hyperparameter du bestemmer."),
             ]),
        dict(id="6.2", part=6, topic="§11 Silhouette", nb="08, del 4.2", correct=2,
             stem=r"For et punkt er gjennomsnittlig avstand til de andre punktene i egen klynge $a=4$, og gjennomsnittlig avstand til punktene i nærmeste andre klynge $b=2$. Hva er silhouette-verdien $s=\frac{b-a}{\max(a,b)}$, og hva betyr den?",
             options=[
                 ("s = 0,5: punktet ligger godt inne i sin egen klynge, langt fra naboklyngen.",
                  r"Du har byttet om $a$ og $b$. Her er punktet **nærmere** naboklyngen ($b<a$)."),
                 ("s = −2: punktet er en uteligger.",
                  r"Du har glemt å dele på $\max(a,b)$. Silhouette ligger alltid mellom $-1$ og $1$."),
                 ("s = −0,5: punktet ligger nærmere naboklyngen enn sin egen klynge.",
                  r"$s=(2-4)/4=-0{,}5$. Negativ silhouette betyr at punktet trolig er i feil klynge."),
                 ("s = 2: klyngene er godt separert.",
                  r"Silhouette kan ikke bli større enn $1$, og fortegnet er feil."),
             ]),
        dict(id="6.3", part=6, topic="§11 DBSCAN-punkttyper", nb="08, del 6.2–6.4", correct=3,
             stem=r"DBSCAN kjøres med `min_samples` $=4$ (punktet selv teller med, som i scikit-learn). Punktet $P$ har $2$ andre punkter innenfor avstanden $\varepsilon$, og ett av dem er et kjernepunkt. Hva er $P$?",
             options=[
                 ("Et kjernepunkt, fordi det har naboer innenfor ε.",
                  r"Med seg selv har $P$ bare $3$ punkter innenfor $\varepsilon$. Kravet er $4$."),
                 ("Støy, fordi det har færre enn min_samples punkter innenfor ε og derfor ikke kan høre til en klynge.",
                  r"For få naboer betyr bare at $P$ ikke er **kjernepunkt**. Ligger det innenfor $\varepsilon$ av et kjernepunkt, er det med i klyngen."),
                 ("Startpunktet for en ny klynge sammen med de to naboene sine.",
                  r"Bare kjernepunkter kan starte og utvide en klynge."),
                 ("Et kantpunkt: ikke kjernepunkt selv, men innenfor ε av et kjernepunkt.",
                  r"$P$ hører til klyngen, men utvider den ikke. Notatene kaller det et ikke-kjernepunkt."),
             ]),
        dict(id="6.4", part=6, topic="§11 Valg av k og inertia", nb="08, del 4", correct=0,
             stem=r"Du kjører k-means for $k=1,2,\dots,10$ og ser at inertia blir lavere for hver økning i $k$. Hva er riktig konklusjon?",
             options=[
                 ("Det skjer uansett hvor mange ekte klynger det er; se etter en «albue», eller bruk for eksempel silhouette.",
                  r"Flere sentroider gir kortere avstander; med én sentroide per punkt blir inertia $0$ (notatene s. 44). Inertia alene kan ikke velge $k$."),
                 ("k = 10 er best, fordi inertia er lavest der.",
                  r"Da ville $k=N$ vært enda bedre. Lav inertia ved stor $k$ er ikke et tegn på gode klynger."),
                 ("Algoritmen har ikke konvergert, for ellers ville inertia ha vært omtrent lik for alle verdiene av k.",
                  r"Konvergens handler om én kjøring. Ulike $k$ gir naturlig ulik inertia."),
                 ("Dataene har ingen naturlige klynger, ellers ville inertia ha sluttet å synke når k passerte det riktige antallet.",
                  r"Inertia synker også for data med tydelige klynger. Det sier ikke om klynger finnes."),
             ]),
        # ---------------- Part 7 ----------------
        dict(id="7.1", part=7, topic="§12 Forklart varians", nb="09, del 3", correct=1,
             stem=r"PCA på et datasett med tre features gir egenverdiene $5$, $3$ og $2$. Hvor mange hovedkomponenter må du beholde for å forklare minst $80\,\%$ av variansen?",
             options=[
                 ("1", r"PC1 forklarer $5/10=50\,\%$. Det er for lite."),
                 ("2", r"$(5+3)/(5+3+2)=8/10=80\,\%$."),
                 ("3", r"Tre komponenter gir $100\,\%$, men to holder allerede."),
                 ("Det kan ikke avgjøres uten egenvektorene.",
                  r"Egenverdiene **er** variansen langs hver komponent. Andelen er $\lambda_k/\sum\lambda$."),
             ]),
        dict(id="7.2", part=7, topic="§12 Egenverdi null", nb="09, del 3", correct=0,
             stem=r"Kovariansmatrisen til et datasett i to dimensjoner har egenverdiene $3{,}2$ og $0$. Hva betyr egenverdien $0$?",
             options=[
                 ("Dataene har ingen spredning langs den retningen: alle punktene ligger på en rett linje.",
                  r"Egenverdien er variansen langs egenvektoren. Varians $0$ betyr at all variasjon ligger langs PC1, som i notatenes eksempel 1."),
                 ("Den tilhørende komponenten er den viktigste, fordi en egenverdi på 0 betyr at den har lavest feil.",
                  r"Komponentene sorteres etter **størst** egenverdi. Egenverdi $0$ er den minst viktige."),
                 ("De to featurene er helt uavhengige av hverandre.",
                  r"Tvert imot: i notatenes eksempel 1 henger featurene perfekt sammen (korrelasjon $-1$), og derfor er den ene egenverdien $0$."),
                 ("PCA har feilet, fordi egenverdiene til en kovariansmatrise alltid er positive.",
                  r"Egenverdiene er alltid $\ge0$. Null er lov, og betyr ingen varians i den retningen."),
             ]),
        dict(id="7.3", part=7, topic="§12 PCA mot t-SNE", nb="09, del 6–7", correct=3,
             stem=r"Du skal lage nye features til en klassifikator som hver dag skal brukes på nye kunder. Hvilken metode passer, og hvorfor?",
             options=[
                 ("t-SNE, fordi den bevarer nabolagene best av alle metodene i kurset og derfor gir de mest informative featurene.",
                  r"t-SNE lærer ingen funksjon. Nye kunder kan ikke legges inn i kartet uten å regne alt på nytt."),
                 ("t-SNE, fordi den er raskere enn PCA på store datasett.",
                  r"Omvendt: t-SNE er treg, PCA er rask (notatene s. 54)."),
                 ("PCA, fordi den alltid gjør klassene lineært separerbare.",
                  r"PCA finner retninger med mye varians. Den lover ingenting om separerbare klasser, og «alltid» er et faresignal."),
                 ("PCA, fordi den lærer en transformasjon på treningsdata som kan brukes på nye data med transform.",
                  r"PCA er parametrisk: `pca.fit(X_train)`, så `pca.transform(X_ny)`. t-SNE er ikke-parametrisk og har ingen `transform`."),
             ]),
        dict(id="7.4", part=7, topic="§11 Anomalier med persentil-terskel", nb="08, del 8.2", correct=3,
             stem=r"Du bruker k-means til anomalideteksjon: `threshold = np.percentile(distances, 95)` og `outliers = distances > threshold`, der `distances` er avstanden fra hvert punkt til nærmeste sentroide. Hva er en viktig svakhet ved denne regelen?",
             options=[
                 ("Den kan bare brukes hvis du har labels som viser hvilke av punktene i treningsdataene som er anomalier.",
                  r"Metoden er uveiledet. Den trenger ingen labels."),
                 ("Den flagger punktene som ligger nærmest en sentroide.",
                  r"Omvendt: den flagger punktene med **størst** avstand."),
                 ("Den krever at k er lik antall anomalier i datasettet.",
                  r"$k$ er antall klynger av **normale** punkter, ikke antall anomalier."),
                 ("Den flagger alltid omtrent 5 % av punktene, også hvis dataene nesten ikke har anomalier.",
                  r"En persentil-terskel gir alltid den samme andelen. Notatene sier at terskelen må tilpasses dataene."),
             ]),
        # ---------------- Part 8 ----------------
        dict(id="8.1", part=8, topic="§13 Q-oppdatering", nb="10, del 3", correct=2,
             stem=r"Q-oppdatering med $Q(S,A)=0{,}5$, $R=1$, $\max_AQ(S',A)=2$, $\alpha=0{,}2$ og $\gamma=0{,}9$. Episoden er ikke slutt. Hva blir $Q_{\text{ny}}=(1-\alpha)Q+\alpha\bigl(R+\gamma\max_AQ(S',A)\bigr)$?",
             options=[
                 ("1,06", r"Du har beholdt hele den gamle verdien ($0{,}5$) i stedet for $(1-\alpha)\cdot0{,}5=0{,}4$."),
                 ("2,34", r"Du har byttet om $\alpha$ og $1-\alpha$: $0{,}2\cdot0{,}5+0{,}8\cdot2{,}8$."),
                 ("0,96", r"Målet er $1+0{,}9\cdot2=2{,}8$. $Q_{\text{ny}}=0{,}8\cdot0{,}5+0{,}2\cdot2{,}8=0{,}4+0{,}56=0{,}96$."),
                 ("2,80", r"$2{,}8$ er målet. Med $\alpha=0{,}2$ flytter Q-verdien seg bare $20\,\%$ av veien dit."),
             ]),
        dict(id="8.2", part=8, topic="§13 Terminal tilstand", nb="10, del 3", correct=0,
             stem=r"Agenten går inn på målet, får $R=1$, og episoden avsluttes (`done=True`). Gammel verdi $Q(S,A)=0{,}4$, $\alpha=0{,}5$ og $\gamma=0{,}9$. Q-tabellen ble startet med tilfeldige små tall, så raden for målruta har maksimum $0{,}6$. Hva blir $Q_{\text{ny}}(S,A)$?",
             options=[
                 ("0,70", r"Etter en terminal tilstand finnes ingen framtid, så målet er bare $R=1$. $Q_{\text{ny}}=0{,}5\cdot0{,}4+0{,}5\cdot1=0{,}7$."),
                 ("0,97", r"Du har tatt med $\gamma\cdot0{,}6$. Ved `done=True` skal fremtidsleddet ikke være med, uansett hva som står i tabellen."),
                 ("1,00", r"$1$ er målet. Med $\alpha=0{,}5$ går Q-verdien bare halvveis dit."),
                 ("0,20", r"Du har glemt belønningen: $\alpha\cdot R=0{,}5$ skal legges til."),
             ]),
        dict(id="8.3", part=8, topic="§13 Utforsking", nb="10, del 4 og 6", correct=2,
             stem=r"En agent har en Q-tabell med bare nuller og bruker $\epsilon=0$ hele tiden, i et miljø der den bare får belønning når den når målet. Hva er mest sannsynlig?",
             options=[
                 ("Den finner den optimale policyen raskest, fordi den aldri kaster bort steg på tilfeldige handlinger.",
                  r"Uten utforsking prøver den aldri noe nytt. Med bare nuller velger $\arg\max$ den samme handlingen hver gang."),
                 ("Den lærer bare den umiddelbare belønningen, fordi γ blir 0.",
                  r"$\epsilon$ og $\gamma$ er to ulike knapper. $\epsilon=0$ endrer ikke $\gamma$."),
                 ("Den kan bli sittende fast i de samme handlingene og aldri finne målet, fordi den aldri utforsker.",
                  r"Uten belønning endres ingen Q-verdier, og uten tilfeldige handlinger finner den aldri målet. Det så du i prosjekt 4."),
                 ("Q-verdiene vokser uten grense, fordi ingen tilfeldige handlinger demper dem.",
                  r"Uten belønning er alle mål $0$, så Q-verdiene blir værende på $0$."),
             ]),
        dict(id="8.4", part=8, topic="§13 ε-greedy", nb="10, del 4", correct=1,
             stem=r"En agent bruker $\epsilon$-greedy med $\epsilon=0{,}2$ og har $4$ handlinger. Den tilfeldige handlingen trekkes blant **alle** fire (også den beste). I tilstanden $S$ er Q-verdiene $(0{,}2;\ 0{,}5;\ 0{,}9;\ 0{,}1)$. Hva er sannsynligheten for at agenten velger handlingen med $Q=0{,}9$?",
             options=[
                 ("0,80", r"Du har glemt at den tilfeldige trekningen også kan treffe den beste handlingen: $0{,}2\cdot\tfrac14=0{,}05$ ekstra."),
                 ("0,85", r"$1-\epsilon+\epsilon/4=0{,}8+0{,}05=0{,}85$."),
                 ("0,90", r"$0{,}9$ er Q-verdien, ikke en sannsynlighet."),
                 ("0,20", r"$0{,}2$ er sannsynligheten for å gjøre en **tilfeldig** handling."),
             ]),
        # ---------------- Part 9 ----------------
        dict(id="9.1", part=9, topic="§14 Funksjonsapproksimasjon", nb="10, del 7", correct=0,
             stem=r"Hvorfor kan et Deep Q-nettverk gi et anslag på Q-verdiene i tilstander agenten aldri har besøkt, mens en Q-tabell ikke kan det?",
             options=[
                 ("Nettet er en funksjon av tilstanden med felles vekter, så det lærte overføres til lignende tilstander.",
                  r"En tabell har én uavhengig celle per tilstand og handling. Nettet deler vektene. Det er også grunnen til moving target-problemet."),
                 ("Replay buffer lagrer alle mulige tilstander i miljøet før treningen begynner, så nettet har sett alt.",
                  r"Bufferet lagrer bare overganger agenten faktisk har opplevd."),
                 ("Target-nettet kopierer hele Q-tabellen inn i nettet.",
                  r"Target-nettet er en kopi av **Q-nettet**, ikke av en tabell. Det gir stabile mål."),
                 ("DQN bruker ε = 1 gjennom hele treningen og besøker derfor alle tilstander minst én gang.",
                  r"DQN bruker $\epsilon$-decay som tabellversjonen. I store miljøer kan ingen agent besøke alt."),
             ]),
        dict(id="9.2", part=9, topic="§14 DQN-tapet", nb="10, del 7", correct=3,
             stem=r"I DQN regnes målet $y=R+\gamma\max_AQ_{\text{target}}(S',A)$ ut for en overgang $(S,A,R,S')$ fra replay-bufferet. Hva sammenlignes $y$ med i tapsfunksjonen?",
             options=[
                 ("Alle Q-verdiene Q(S, ·) som Q-nettet gir for tilstanden S.",
                  r"Vi har bare et mål for **den ene** handlingen som ble utført. De andre handlingene har ingen ny informasjon."),
                 ("Belønningen R alene.",
                  r"$R$ er en del av målet $y$. Tapet sammenligner målet med nettets prediksjon."),
                 ("Target-nettets verdi Q_target(S, A) for den samme tilstanden og handlingen.",
                  r"Det er **Q-nettet** som trenes, så det er dets prediksjon som skal nærme seg $y$."),
                 ("Q-nettets verdi Q(S, A), bare for handlingen A som faktisk ble utført.",
                  r"Tapet er MSE mellom $y$ og $Q(S,A)$ for den utførte handlingen. I notatenes kode plukkes den ut med `torch.gather`."),
             ]),
        dict(id="9.3", part=9, topic="§14 Target network", nb="10, del 8", correct=1,
             stem=r"I en DQN-implementasjon kopieres vektene fra Q-nettet til target-nettet etter hvert eneste treningssteg. Hva er den mest sannsynlige følgen?",
             options=[
                 ("Agenten utforsker mer, fordi target-nettet legger til støy i handlingene.",
                  r"Target-nettet velger ikke handlinger og legger ikke til støy. Utforsking styres av $\epsilon$."),
                 ("Målene flytter seg like mye som Q-nettet (moving target), så treningen kan bli ustabil.",
                  r"Poenget med target-nettet er at det oppdateres **sjeldnere** (notatene: hvert 10. steg), så målene står stille en stund. Kopierer du hver gang, er du tilbake til moving target."),
                 ("Replay buffer blir unødvendig, fordi målene allerede er oppdatert.",
                  r"Replay løser et annet problem (korrelerte eksempler), og det blir ikke borte."),
                 ("Treningen blir garantert raskere og mer stabil, fordi målene da alltid er beregnet med de nyeste vektene.",
                  r"«Garantert» er et faresignal. Ferske mål er nettopp de bevegelige målene som gjør treningen ustabil."),
             ]),
        dict(id="9.4", part=9, topic="§14 Reward hacking", nb="10, del 8", correct=2,
             stem=r"En agent i et båtrace-spill får poeng hver gang den treffer et mål på banen, og målene dukker opp igjen etter en stund. Agenten lærer å kjøre i ring og treffe de samme målene om og om igjen. Den fullfører aldri løpet, men får flere poeng enn spillere som vinner. Hva kalles dette?",
             options=[
                 ("Catastrophic forgetting",
                  r"Det er når agenten plutselig glemmer det den har lært, og belønningen kollapser. Her er belønningen tvert imot høy."),
                 ("Moving target",
                  r"Moving target handler om ustabile mål under treningen av Q-nettet, ikke om hva agenten ender opp med å gjøre."),
                 ("Reward hacking",
                  r"Agenten utnytter en svakhet i belønningsfunksjonen: den maksimerer poengene, ikke det designeren egentlig ville (vinne løpet)."),
                 ("For lite utforsking (exploration)",
                  r"Agenten har funnet en strategi som gir mye belønning. Problemet er hva belønningen måler, ikke hvor mye agenten utforsker."),
             ]),
        # ---------------- Part 10 (code) ----------------
        dict(id="10.1", part=10, topic="§4 BCE i numpy", nb="02, del 4 og 8", correct=2,
             stem="""Se på koden:

    ```python
    import numpy as np
    y      = np.array([1, 0, 1])
    y_pred = np.array([0.9, 0.2, 0.6])
    loss = np.mean(-y*np.log(y_pred) - (1-y)*np.log(1-y_pred))
    ```

    Hvilken verdi er `loss` nærmest?""",
             options=[
                 ("0,84", r"$0{,}84$ er **summen** av de tre tapene. `np.mean` deler på $3$."),
                 ("−0,28", r"Minustegnene gjør hvert tap positivt. BCE er aldri negativ."),
                 ("0,28", r"Tapene er $-\ln0{,}9=0{,}105$, $-\ln(1-0{,}2)=0{,}223$ og $-\ln0{,}6=0{,}511$. Snittet er $0{,}839/3\approx0{,}28$."),
                 ("0,74", r"Du har brukt $-\ln\hat y$ for alle tre. For punktet med $y=0$ er det $-\ln(1-\hat y)$ som gjelder."),
             ]),
        dict(id="10.2", part=10, topic="§7 Gini i kode", nb="06, del 2", correct=0,
             stem="""Se på koden:

    ```python
    import numpy as np

    def gini(counts):
        p = np.array(counts) / sum(counts)
        return 1 - np.sum(p**2)

    print(gini([2, 6]))
    ```

    Hva skrives ut?""",
             options=[
                 ("0.375", r"$p=(0{,}25;\ 0{,}75)$, $\sum p^2=0{,}0625+0{,}5625=0{,}625$, og $1-0{,}625=0{,}375$."),
                 ("0.625", r"Det er $\sum p_i^2$. Funksjonen returnerer $1$ minus dette."),
                 ("0.811", r"$0{,}811$ er **entropien** til $(2,6)$ i bit, ikke Gini."),
                 ("0.5", r"$0{,}5$ er den største mulige Gini for to klasser, ved $(4,4)$."),
             ]),
        dict(id="10.3", part=10, topic="§10 Batcher og epoker i kode", nb="07, del 8", correct=3,
             stem="""Se på koden:

    ```python
    X = np.zeros((320, 5))          # 320 treningspunkter
    for epoch in range(10):
        for i in range(0, len(X), 32):
            batch = X[i:i+32]
            update(batch)            # ett gradientsteg
    ```

    Hvor mange ganger kalles `update`?""",
             options=[
                 ("10", r"$10$ er antall epoker, eller antall batcher i én epoke. Du må gange dem."),
                 ("320", r"$320$ er antall punkter. Hvert kall bruker $32$ av dem."),
                 ("3 200", r"Det ville vært SGD med ett punkt per steg i $10$ epoker."),
                 ("100", r"`range(0, 320, 32)` gir $10$ batcher per epoke, og det er $10$ epoker: $10\cdot10=100$."),
             ]),
        dict(id="10.4", part=10, topic="§14 Terminale overganger i DQN-kode", nb="10, del 9", correct=1,
             stem="""Utdrag fra `learn()` i notatenes DQN-agent (s. 66):

    ```python
    next_q = target_network(next_states).max(dim=1, keepdim=True).values
    next_q = torch.where(dones, torch.zeros_like(next_q), next_q)
    y_train = rewards + discount * next_q
    ```

    Hvorfor settes `next_q` til 0 der `dones` er `True`?""",
             options=[
                 ("For at agenten skal utforske mer etter at en episode er slutt.",
                  r"Utforsking styres av $\epsilon$ når handlingen velges, ikke av målet."),
                 ("Etter en terminal tilstand finnes ingen framtid, så målet skal bare være belønningen.",
                  r"Ved `done` er målet $y=R$. Det er samme regel som for Q-tabellen."),
                 ("For å hindre at tapet blir negativt.",
                  r"MSE er aldri negativ uansett. Nullingen handler om hva målet skal være."),
                 ("Fordi target-nettet bare skal oppdateres i terminale tilstander, og aldri midt i en episode.",
                  r"Target-nettet kopieres med fast frekvens (hvert 10. steg i notatene), uavhengig av `done`."),
             ]),
        # ---------------- Part 11 (bonus, 2024 style, not scored) ----------------
        dict(id="11.1", part=11, topic="§15 SHAP-additivitet", nb="11, del 3", correct=1,
             stem=r"En modell har $\phi_0=0{,}40$ (gjennomsnittsprediksjonen over bakgrunnsdataene). For ett punkt er SHAP-verdiene $+0{,}25$, $-0{,}10$ og $+0{,}05$. Hva predikerer modellen for punktet?",
             options=[
                 ("0,20", r"$0{,}20$ er bare summen av SHAP-verdiene. Du må starte i $\phi_0$."),
                 ("0,60", r"Additivitet: $f(\mathbf x)=\phi_0+\sum\phi_j=0{,}40+0{,}25-0{,}10+0{,}05=0{,}60$."),
                 ("0,40", r"$\phi_0$ er utgangspunktet. SHAP-verdiene flytter prediksjonen bort fra det."),
                 ("0,80", r"Du har lagt sammen absoluttverdiene. $-0{,}10$ trekker ned."),
             ]),
        dict(id="11.2", part=11, topic="§15 Shapley-vekter", nb="11, del 2", correct=0,
             stem=r"Du regner ut Shapley-verdien til spiller $1$ i et spill med $N=3$ spillere. Hvilken vekt får det marginale bidraget $v(\{1,2\})-v(\{2\})$, altså koalisjonen $S=\{2\}$?",
             options=[
                 ("1/6", r"$\frac{|S|!\,(N-|S|-1)!}{N!}=\frac{1!\cdot1!}{3!}=\frac16$. Vektene for $\varnothing,\{2\},\{3\},\{2,3\}$ er $\tfrac13,\tfrac16,\tfrac16,\tfrac13$."),
                 ("1/3", r"$\tfrac13$ er vekten for den tomme koalisjonen og for $\{2,3\}$."),
                 ("1/4", r"Vektene er ikke like. De er $\tfrac13,\tfrac16,\tfrac16,\tfrac13$."),
                 ("1/2", r"Ingen av de fire vektene er $\tfrac12$; de summerer til $1$."),
             ]),
        dict(id="11.3", part=11, topic="§15 LIME", nb="11, del 4", correct=3,
             stem=r"LIME skal forklare én prediksjon. Den trekker mange nabopunkter rundt punktet. Hvor kommer labelene til nabopunktene fra?",
             options=[
                 ("Fra de sanne targetverdiene i datasettet.",
                  r"Nabopunktene er nye, kunstige punkter uten targets. Og LIME skal forklare **modellen**, ikke dataene."),
                 ("Fra det nærmeste ekte treningspunktet.",
                  r"LIME låner ikke labels fra treningsdata. Den spør modellen."),
                 ("Alle får samme label som punktet som skal forklares.",
                  r"Da ville surrogatmodellen ikke hatt noe å lære."),
                 ("Fra den svarte boksen: LIME spør modellen f om prediksjonen for hvert nabopunkt.",
                  r"$g$ tilpasses $f$ sine svar i nabolaget, vektet med $\pi_x$. Forklaringen er lokal."),
             ]),
        dict(id="11.4", part=11, topic="§15 AI Act", nb="11, del 6", correct=2,
             stem=r"Hvilket av disse AI-systemene er **forbudt** etter EUs AI Act?",
             options=[
                 ("Et system som vurderer kredittverdigheten til lånesøkere.",
                  r"Kredittvurdering er **høy risiko**: tillatt, men med strenge krav."),
                 ("En chatbot i en nettbutikk.",
                  r"Begrenset risiko: den må si at den er en maskin."),
                 ("Et system som gir innbyggerne en «samfunnsscore» basert på hvordan de oppfører seg.",
                  r"Sosial poengsetting (*social scoring*) er uakseptabel risiko og forbudt. Bare dette øverste nivået forbys."),
                 ("Et spamfilter i e-posten.",
                  r"Minimal risiko: ingen nye krav."),
             ]),
    ]
    # Shuffle in the defining cell and remap the key so grading and A–D feedback agree.
    for _q in MOCK:
        _correct_option = _q["options"][_q["correct"]]
        _q["options"] = shuffled_options(_q["options"])
        _q["correct"] = _q["options"].index(_correct_option)
    assert len(MOCK) == 44 and all(len(q["options"]) == 4 for q in MOCK)
    assert [sum(q["part"] == p for q in MOCK) for p in range(1, 12)] == [4] * 11
    return MOCK, PART_TITLES


@app.function(hide_code=True)
def mock_radio(q):
    """Radio for one mock question: «Ikke besvart» (value -1, selected by default) + options A–D (values 0–3)."""
    opts = {"Ikke besvart": -1}
    for i, (text, _note) in enumerate(q["options"]):
        opts[f"{'ABCD'[i]}. {text}"] = i
    return mo.ui.radio(options=opts, value="Ikke besvart")


@app.function(hide_code=True)
def grade_letter(pct):
    """Letter grade: A and B from the E24 limits (92 % and 82 %); C–E from NTNU's usual scale (65/53/41 %)."""
    for limit, letter in [(92, "A"), (82, "B"), (65, "C"), (53, "D"), (41, "E")]:
        if pct >= limit - 1e-9:
            return letter
    return "F"


@app.function(hide_code=True)
def score_mock(questions, answers, right=2.5, wrong=0.83):
    """Score the mock with the E25 rules. answers: {id: chosen index, -1 = blank}.
    Parts 1–10 count (+2.5 / −0.83 / 0, each part floored at 0); part 11 is a bonus."""
    rows = []
    for q in questions:
        a = answers.get(q["id"], -1)
        pts = 0.0 if a == -1 else (right if a == q["correct"] else -wrong)
        rows.append({"id": q["id"], "part": q["part"], "answer": a, "points": pts})
    part_raw = {p: sum(r["points"] for r in rows if r["part"] == p) for p in range(1, 11)}
    part_score = {p: max(0.0, s) for p, s in part_raw.items()}
    total = sum(part_score.values())
    bonus = [r for r in rows if r["part"] == 11]
    return {
        "answers": dict(answers),
        "rows": rows,
        "part_raw": part_raw,
        "part_score": part_score,
        "total": total,
        "pct": total,  # maximum is 100, so points = percent
        "grade": grade_letter(total),
        "n_right": sum(r["points"] > 0 for r in rows if r["part"] <= 10),
        "n_wrong": sum(r["points"] < 0 for r in rows if r["part"] <= 10),
        "n_blank": sum(r["answer"] == -1 for r in rows if r["part"] <= 10),
        "bonus_right": sum(r["points"] > 0 for r in bonus),
        "bonus_answered": sum(r["answer"] != -1 for r in bonus),
    }


@app.function(hide_code=True)
def mock_part_figure(result):
    """Bar chart of the points per part after the zero floor, with the A level (9.2 of 10) marked."""
    parts = np.arange(1, 11)
    scores = np.array([result["part_score"][p] for p in parts])
    fig = Figure(figsize=(9.6, 3.4), layout="constrained")
    ax = fig.subplots()
    ax.bar(parts, scores, color=COLORS[0], width=0.62, edgecolor="#fcfcfb", linewidth=2)
    for p, s in zip(parts, scores):
        ax.text(p, s + 0.15, f"{s:.2f}".replace(".", ","), ha="center", va="bottom", fontsize=9.5, color="#52514e")
    ax.axhline(9.2, color=INK_MUTED, linewidth=1.2, linestyle="--")
    ax.text(10.45, 9.35, "A-nivå (92 %)", va="bottom", ha="left", fontsize=9, color="#52514e")
    ax.set_xticks(parts, [f"Part {p}" for p in parts], fontsize=9.5)
    ax.set_xlim(0.4, 11.9)
    ax.set_ylim(0, 11.2)
    ax.set_ylabel("Poeng (maks 10)")
    ax.set_title("Prøveeksamen: poeng per del etter null-grensen")
    ax.grid(axis="x", visible=False)
    ax.set_axisbelow(True)
    return fig


@app.function(hide_code=True)
def mock_report(questions, part_titles, result):
    """Score summary, per-part table and figure, and per-question feedback after «Lever»."""
    fmt = lambda x: f"{x:.2f}".replace(".", ",")
    kind = "success" if result["grade"] in ("A", "B") else ("warn" if result["grade"] in ("C", "D") else "danger")
    summary = mo.callout(mo.md(
        f"**Poengsum: {fmt(result['total'])} av 100 ({fmt(result['pct'])} %). Karakter: {result['grade']}.**\n\n"
        f"{result['n_right']} riktige, {result['n_wrong']} feil og {result['n_blank']} blanke av 40 tellende spørsmål. "
        f"Bonus (XAI, teller ikke): {result['bonus_right']} riktige av {result['bonus_answered']} besvarte.\n\n"
        "Grensene: A ≥ 92 % og B ≥ 82 % (som i 2024). C ≥ 65 %, D ≥ 53 % og E ≥ 41 % er NTNUs vanlige skala; "
        "faget har ikke oppgitt egne grenser for dem."
    ), kind=kind)

    table = "| Del | Tema | Sum før null-grensen | Poeng |\n|---|---|---|---|\n"
    for p in range(1, 11):
        table += f"| Part {p} | {part_titles[p]} | {fmt(result['part_raw'][p])} | **{fmt(result['part_score'][p])}** |\n"
    weakest = sorted(range(1, 11), key=lambda p: result["part_score"][p])[:3]

    by_part = {}
    for q, row in zip(questions, result["rows"]):
        a, c = row["answer"], q["correct"]
        letters = "ABCD"
        if a == -1:
            status = "Ikke besvart (0)"
        elif a == c:
            status = "Riktig (+2,5)"
        else:
            status = "Feil (−0,83)"
        lines = [f"**{q['id']}** · {q['topic']} · **{status}**", ""]
        if a != -1:
            lines.append(f"- Ditt svar: {letters[a]}. {q['options'][a][0]}")
        lines.append(f"- Riktig svar: **{letters[c]}. {q['options'][c][0]}**")
        lines.append(f"- Hvorfor: {q['options'][c][1]}")
        if a not in (-1, c):
            lines.append(f"- Hvorfor ditt svar er feil: {q['options'][a][1]}")
        lines.append(f"- Repeter: notatbok {q['nb']}.")
        by_part.setdefault(q["part"], []).append("\n".join(lines))

    acc = {}
    for p, items in by_part.items():
        if p <= 10:
            key = f"Part {p}: {part_titles[p]} ({fmt(result['part_score'][p])} av 10)"
        else:
            key = f"Bonus: {part_titles[p]}"
        acc[key] = mo.md("\n\n---\n\n".join(items))

    return mo.vstack([
        summary,
        mock_part_figure(result),
        mo.md(r"""
    *Figur 3.* Poengene dine per del, etter null-grensen. Den stiplede linjen er $9{,}2$ av $10$, altså A-nivå. Delene med lavest søyle er de du har mest å hente på.
    """),
        mo.md(table),
        mo.md("**Repeter først:** " + ", ".join(f"Part {p} ({part_titles[p].lower()})" for p in weakest)
              + ". Åpne delene under for forklaring til hvert spørsmål og hvilken notatbok du skal repetere."),
        mo.accordion(acc),
    ])


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Del 6: Prøveeksamen

    ## 6. En hel eksamen i 2025-formatet

    Her er en komplett prøveeksamen: **10 deler à 4 spørsmål**, i samme temarekkefølge som i 2025, og med de samme poengreglene. Alle 40 spørsmålene er nye. Til slutt kommer en **bonusdel** om forklarbar AI og etikk i 2024-stil, fordi XAI ikke var med i 2025. Bonusdelen teller ikke i poengsummen.

    **Slik gjør du det:**

    1. Sett av **2–3 timer** uten avbrudd. Ingen notater, ingen andre notatbøker, bare en enkel kalkulator. (Eksamen gir deg 4 timer, men du vil merke at du trenger mindre.)
    2. Gå gjennom delene i fanene. Hvert spørsmål starter på **«Ikke besvart»**. Velg et alternativ bare når du har bestemt deg: på ekte eksamen kan du ikke gå tilbake til blankt. Her kan du det, men øv deg på å la være.
    3. Bruk strategien fra del 1: svar når du kan stryke minst ett alternativ, og gjett på alt i en del der du står helt fast.
    4. Trykk **«Lever prøveeksamen»** under fanene. Du får poengsum med de ekte reglene ($+2{,}5$ / $-0{,}83$ / $0$, null-grense per del), prosent og karakter, og en forklaring til hvert spørsmål.
    5. Endrer du svar etter at du har levert, står resultatet fra forrige levering til du trykker «Lever» på nytt.

    | Del | Tema | Notatbok |
    |---|---|---|
    | Part 1 | Data, preprosessering og logistisk regresjon | 01, 02 |
    | Part 2 | Bayes, ubalanserte data og beslutningstrær | 03, 05, 06 |
    | Part 3 | Ensemble-modeller | 06 |
    | Part 4 | Regresjon, validering og bias–varians | 04 |
    | Part 5 | Nevrale nettverk | 07 |
    | Part 6 | Klynging | 08 |
    | Part 7 | Dimensjonsreduksjon og anomalideteksjon | 08, 09 |
    | Part 8 | Reinforcement learning og Q-læring | 10 |
    | Part 9 | Deep Q-learning | 10 |
    | Part 10 | Kodelesing | 02, 06, 07, 10 |
    | Bonus | Forklarbar AI og etikk (2024-stil, teller ikke) | 11 |
    """)
    return


@app.cell(hide_code=True)
def _(MOCK):
    # Every numeric answer in the mock is recomputed here and compared with the option text.
    _by = {q["id"]: q for q in MOCK}
    _ans = lambda i: _by[i]["options"][_by[i]["correct"]][0]
    _num = lambda s: float(s.replace(" ", "").replace(",", ".").replace("−", "-"))
    assert "0,12" in _ans("1.2") and round(float(sigmoid(-2.0)), 2) == 0.12
    assert "4,6" in _ans("1.4") and round(float(-np.log(1 - 0.99)), 1) == 4.6
    assert _num(_ans("2.1")) == round(0.01 * 0.99 / (0.01 * 0.99 + 0.99 * 0.02), 2)
    assert _ans("2.3").endswith("0,25") and 1000 / 4000 == 0.25
    _gini = lambda c: 1 - np.sum((np.array(c) / np.sum(c)) ** 2)
    assert _gini([4, 4]) == 0.5 and _gini([4, 0]) == 0 and _gini([2, 2]) == 0.5
    assert _num(_ans("3.4")) == round(10 + 0.1 * 6, 2)
    assert _num(_ans("5.1")) == (4 * 8 + 8) + (8 * 3 + 3)
    assert _num(_ans("5.2")) == 3000 / 100 * 5
    _w, _b, _x, _y, _eta = np.array([1.0, -1.0]), 0.0, np.array([1.0, 2.0]), 1, 0.5
    _yh = 1 if _w @ _x + _b >= 0 else 0
    _w_new, _b_new = _w + _eta * (_y - _yh) * _x, _b + _eta * (_y - _yh)
    assert np.allclose(_w_new, [1.5, 0.0]) and _b_new == 0.5 and "(1,5; 0)" in _ans("5.4")
    assert "−0,5" in _ans("6.2") and (2 - 4) / max(2, 4) == -0.5
    assert _num(_ans("7.1")) == 1 + int(np.argmax(np.cumsum([5, 3, 2]) / 10 >= 0.8))
    assert _num(_ans("8.1")) == round(0.8 * 0.5 + 0.2 * (1 + 0.9 * 2), 2)
    assert _num(_ans("8.2")) == round(0.5 * 0.4 + 0.5 * 1, 2)
    assert _num(_ans("8.4")) == round(1 - 0.2 + 0.2 / 4, 2)
    _yv, _yp = np.array([1, 0, 1]), np.array([0.9, 0.2, 0.6])
    assert _num(_ans("10.1")) == round(float(np.mean(-_yv * np.log(_yp) - (1 - _yv) * np.log(1 - _yp))), 2)
    assert _num(_ans("10.2")) == float(_gini([2, 6]))
    assert _num(_ans("10.3")) == 10 * len(range(0, 320, 32))
    assert _num(_ans("11.1")) == round(0.40 + 0.25 - 0.10 + 0.05, 2)
    assert _ans("11.2") == "1/6"
    return


@app.cell(hide_code=True)
def _(MOCK, PART_TITLES):
    mock_radios = mo.ui.dictionary({q["id"]: mock_radio(q) for q in MOCK})
    _tabs = {}
    for _p, _title in PART_TITLES.items():
        _items = [mo.md(f"### Part {_p}: {_title}" if _p <= 10 else f"### {_title}")]
        if _p == 11:
            _items.append(mo.callout(mo.md(
                "XAI og etikk var ikke med i 2025, men utgjorde 15 % av eksamen i 2024. "
                "Disse fire spørsmålene teller **ikke** i poengsummen, men du får forklaring etter «Lever»."
            ), kind="info"))
        for _q in MOCK:
            if _q["part"] == _p:
                _items.append(mo.md(f"**Spørsmål {_q['id']}.** " + _q["stem"]))
                _items.append(mock_radios[_q["id"]])
        _tabs[f"Part {_p}" if _p <= 10 else "Bonus"] = mo.vstack(_items, gap=1.2)
    mo.ui.tabs(_tabs)
    return (mock_radios,)


@app.cell(hide_code=True)
def _():
    get_mock_result, set_mock_result = mo.state(None)
    return get_mock_result, set_mock_result


@app.cell(hide_code=True)
def _():
    lever_button = mo.ui.run_button(label="Lever prøveeksamen", kind="success")
    return (lever_button,)


@app.cell(hide_code=True)
def _(lever_button, mock_radios):
    _vals = mock_radios.value
    _n = sum(1 for _k, _v in _vals.items() if _v != -1 and not _k.startswith("11."))
    _nb = sum(1 for _k, _v in _vals.items() if _v != -1 and _k.startswith("11."))
    mo.hstack([
        lever_button,
        mo.md(f"Du har svart på **{_n} av 40** tellende spørsmål og {_nb} av 4 bonusspørsmål."),
    ], justify="start", align="center", gap=1.5)
    return


@app.cell(hide_code=True)
def _(MOCK, lever_button, mock_radios, set_mock_result):
    if lever_button.value:
        set_mock_result(score_mock(MOCK, dict(mock_radios.value)))
    return


@app.cell(hide_code=True)
def _(MOCK, PART_TITLES, get_mock_result):
    _res = get_mock_result()
    if _res is None:
        _out = mo.callout(mo.md(
            "**Ikke levert ennå.** Svar på spørsmålene i fanene over, og trykk «Lever prøveeksamen». "
            "Da ser du poengsum, karakter og en forklaring til hvert spørsmål."
        ), kind="neutral")
    else:
        _out = mock_report(MOCK, PART_TITLES, _res)
    _out
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Del 7: Repetisjonsplan

    ## 7. Fra nå og fram til eksamen

    ### 7.1 Læringsrekkefølgen (Emnekart §20)

    Bruk tabellen som en sjekkliste. Kan du kravet i siste kolonne uten å se i notatboken, er trinnet ferdig. Hvis ikke: åpne notatboken, gå rett til «Det viktigste å huske» og «Eksamenstrening», og regn de ekte eksamensoppgavene der.

    | Trinn | Notatbok | Ferdig når du kan … |
    |---|---|---|
    | 1 | **`00_forkunnskaper.py`**, **`01_hva_er_maskinlaering_og_data.py`** | forklare og skrive riktig `fit`/`transform`, og skille features, target, train og test. |
    | 2 | **`02_logistisk_regresjon_og_gradient_descent.py`** | utlede $(\hat y-y)x_j$, regne ett GD-steg for hånd (E24 oppgave 2) og forklare hva læringsraten gjør. |
    | 3 | **`03_evaluering_og_ubalanserte_data.py`** | regne TPR, FPR og precision fra en forvirringsmatrise, plassere ROC-punkter og regne resampling og vekter. |
    | 4 | **`04_regresjon_overtilpasning_bias_varians.py`** | diagnostisere over- og undertilpasning fra tall og kurver, og forklare Bias² + Var + σ². |
    | 5 | **`05_bayes_naiv_bayes_dimensjonsforbannelsen.py`** | regne Naiv Bayes ved telling og forklare hvorfor $p(x)$ kan droppes. |
    | 6 | **`06_beslutningstraer_og_ensembler.py`** (del 1–6) | regne vektet Gini og informasjonsgevinst og skrive pseudokoden for et tre. |
    | 7 | **`06_beslutningstraer_og_ensembler.py`** (del 7–12) | skille bagging, random forest, AdaBoost og gradient boosting. |
    | 8 | **`07_nevrale_nettverk.py`** | regne en forward pass, telle parametre, forklare backprop og regne oppdateringer per epoke. |
    | 9 | **`08_klynging_og_anomalideteksjon.py`** | gjøre en k-means-runde, klassifisere DBSCAN-punkter og tolke en DBSCAN-figur. |
    | 10 | **`09_pca_og_tsne.py`** | finne PC-ene til en $2\times2$ kovariansmatrise og forklare hvorfor t-SNE ikke kan brukes på nye data. |
    | 11 | **`10_reinforcement_learning.py`** (del 1–6) | gjøre en Q-oppdatering for hånd og forklare $\alpha$, $\gamma$ og $\epsilon$. |
    | 12 | **`10_reinforcement_learning.py`** (del 7–9) | forklare target network, replay buffer, moving target og reward hacking. |
    | 13 | **`11_forklarbar_ai_og_etikk.py`** | regne Shapley for $N=3$, lese en beeswarm og forklare LIME. |
    | 14 | **`12_eksamenstrening.py`** (denne) | gjennomføre E24 og E25 med elimineringsstrategi og forklare hver distraktor. |

    Hele kartet over pensum, med sidetall i notatene for hvert punkt, finner du i **`Emnekart og leseveiviser.md`** i prosjektmappen.

    ### 7.2 Den siste uka

    Tenk på det som nedtrapping før et løp: mye trening tidlig i uka, lett trening de siste dagene, og hvile dagen før.

    - [ ] **7 dager før:** Ta prøveeksamen i del 6 på tid. Skriv ned de tre svakeste delene.
    - [ ] **6 dager før:** Repeter de tre svakeste delene i notatbøkene (lenkene står i tilbakemeldingen etter «Lever»). Regn eksamenstreningen i slutten av hver.
    - [ ] **5 dager før:** Ta **E24** (`source-material/2024-exam-solutions.pdf`) på tid. Dekk til fasiten. Rett, og forklar for deg selv hvorfor hver distraktor er feil.
    - [ ] **4 dager før:** Ta **E25** (`source-material/2025-exam-solutions.pdf`) på samme måte. Regn ut poengsummen med de ekte reglene.
    - [ ] **3 dager før:** Regneøkten i del 5 uten å se på løsningene. Skriv huskelisten i del 4 fra hukommelsen, og sjekk.
    - [ ] **2 dager før:** Fellekatalogen og felledrillen i del 3. Les «Typisk eksamensfelle»-boksene i notatbøkene der du var usikker.
    - [ ] **Dagen før:** Lett repetisjon: «Det viktigste å huske» i hver notatbok, og huskelisten. Ikke nytt stoff. Legg deg tidlig.
    - [ ] **Eksamensdagen:** Ta med en godkjent kalkulator. Følg tidsplanen fra del 1.6. Les alle alternativene. Ikke klikk før du har bestemt deg.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Det viktigste å huske

    - **Formatet:** ren flervalg i Inspera, ingen hjelpemidler, enkel kalkulator. 2025: 10 deler à 4 spørsmål, 4 timer. 2024: 39 spørsmål, noen «velg ett eller flere» og figurer. Kravet i 2024 var **92 % for A og 82 % for B**.
    - **Poengene (2025):** riktig $+2{,}5$, feil $-0{,}83$, blankt $0$. Et klikk kan ikke angres. Negativ sum i en del settes til $0$.
    - **Gjetting:** blind gjetting gir $\approx0$ i snitt. Stryk ett alternativ: $+0{,}28$. Stryk to: $+0{,}84$. **Svar når du kan stryke minst ett.**
    - **Null-grensen** hjelper bare i deler der du nesten ikke har sikre poeng. Står du helt fast i en del, gjett på alle fire (forventning $\approx+1{,}06$). Har du sikre poeng i delen, koster hver feil fullt.
    - **Tid:** $6$ minutter per spørsmål. Tre runder: sikre svar, regning og eliminering, så gjetting per del. Les spørsmålet på nytt til slutt.
    - **Temavekt:** kapittel 1 (veiledet) er nesten halvparten. Klynging er det største enkelttemaet. RL og DQN økte kraftig fra 2024 til 2025.
    - **Feller:** de samme distraktorene kommer igjen (lekkasje, accuracy ved ubalanse, precision mot spesifisitet, ROC-retning, varians mot bias, policy mot Q, target network = stabile mål, t-SNE uten `transform`). Se katalogen i del 3.
    - **Absolutte ord** («alltid», «garantert», «aldri», «kun») er et faresignal. Finn ett moteksempel og stryk. Men definisjoner kan være absolutte (Markov: «avhenger **kun** av nåværende tilstand og handling»).
    - **To nesten riktige:** svar på det som **spørres om** (formål, mekanisme eller den generelle betingelsen), ikke på et sant utsagn ved siden av.
    - **Formlene** må sitte (del 4). Bruk kontrolltallene: $\sigma(0)=0{,}5$, Gini$(3,7)=0{,}42$, entropi$(3,7)=0{,}881$, $3\to6$ gir $24$ parametre, Shapley-vektene $\tfrac13,\tfrac16,\tfrac16,\tfrac13$.

    ## Sjekkliste (Emnekart §17 og §20, trinn 14)

    Kryss av når du klarer punktet uten å se på eksemplene.

    - [ ] Jeg kan formatet og poengreglene for 2024 og 2025, inkludert at et klikk ikke kan angres (del 1.1–1.2).
    - [ ] Jeg kan regne forventet poeng for en gjetning, og vet at jeg skal svare når jeg kan stryke minst ett alternativ (del 1.3, spørsmål 1.1).
    - [ ] Jeg kan forklare hvordan null-grensen endrer strategien i svake og sterke deler (del 1.4–1.5, figur 1, spørsmål 1.2 og 1.3).
    - [ ] Jeg har en tidsplan for eksamensdagen (del 1.6).
    - [ ] Jeg vet hvilke temaer som har gitt flest spørsmål, og hva jeg skal prioritere (del 2, figur 2, spørsmål 2.1).
    - [ ] Jeg kjenner de gjentakende fellene i hvert tema og kan si hvorfor hver distraktor er feil (del 3.1, felledrillen 3.1–3.10).
    - [ ] Jeg bruker regelen om absolutte ord med vett, og velger det mest presise av to nesten riktige svar (del 3.2–3.3, spørsmål 3.5 og 3.6).
    - [ ] Jeg kan formlene og kontrolltallene i huskelisten uten formelark (del 4).
    - [ ] Jeg kan regne alle tolv regnetypene for hånd (del 5, spørsmål 5.1–5.12).
    - [ ] Jeg har tatt prøveeksamen på tid og forstått forklaringen til hvert spørsmål jeg bommet på (del 6).
    - [ ] Jeg har tatt E24 og E25 på tid med elimineringsstrategi (del 7.2).

    ## Neste steg

    Dette er den siste notatboken i serien. Neste steg er **eksamen**.

    Fram til da: følg planen i del 7.2. Ta prøveeksamen først, så du vet hvor du står, og bruk tilbakemeldingen til å velge hvilke notatbøker du åpner igjen. De ekte eksamenene ligger i `source-material/`, og alle de ekte spørsmålene er gjennomgått med forklaring i eksamenstreningen i notatbok 01–11. Lykke til!
    """)
    return


if __name__ == "__main__":
    app.run()
