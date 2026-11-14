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
    # 04 Regresjon, overtilpasning, validering og bias–varians

    I notatbok 02 lærte modellen å svare **ja eller nei**: overlevde passasjeren? I 03 lærte du å måle hvor gode slike svar er. Nå skal modellen svare med et **tall**, for eksempel prisen på en bolig. Det kalles regresjon. Gradient descent fra 02 gjør jobben igjen, nesten uten endringer.

    Så kommer det viktigste spørsmålet i hele maskinlæring: **virker modellen på data den aldri har sett?** En modell kan være perfekt på treningsdataene og likevel ubrukelig. Du lærer å oppdage det (validering og kryssvalidering), å forklare det (bias–varians) og å gjøre noe med det.

    **Hva lærer du her?**

    - Hva **regresjon** er, og den **lineære modellen** $f(\mathbf x)=\beta_0+\beta_1x_1+\dots+\beta_nx_n$ med $n+1$ parametre.
    - At ordet **«bias»** betyr tre forskjellige ting i kurset, og hvordan du holder dem fra hverandre.
    - Å regne **MSE** for hånd, hvorfor det står $\tfrac12$ foran, og å ta ett **gradient descent-steg** for lineær regresjon.
    - **Hvorfor** MSE er det naturlige tapet: det er maksimum likelihood når støyen er normalfordelt (eksamen 2025, oppgave 4.1). Dette står ikke i notatene.
    - **Induktiv bias**: antakelsene en modell gjør for å kunne generalisere, og at en lineær modell antar **ingen vekselvirkninger** mellom features (eksamen 2024, oppgave 1 og 3). Heller ikke dette står i notatene.
    - **Polynomregresjon** med `PolynomialFeatures`, og hvorfor modellen likevel er **lineær**.
    - Å kjenne igjen **overtilpasning** og **undertilpasning** fra tall og kurver, og hva **trenings-, validerings- og testdata** og **early stopping** brukes til.
    - **LOOCV** og **k-fold kryssvalidering**, og forskjellen fra **bootstrap** (eksamen 2024, oppgave 18).
    - **Bias–varians-dekomponeringen** $\text{Bias}^2+\text{Varians}+\sigma^2$, med hele utledningen forklart steg for steg (eksamen 2025, oppgave 4.2 og 4.3).

    | | |
    |---|---|
    | **Emnekart** | §8 «Regresjon, overtilpasning, validering og bias–varians» (alle punktene i sjekklisten), og hull nr. 2, 3 og 4 i §18 (induktiv bias, ingen vekselvirkninger, MSE = Gauss-likelihood). |
    | **Notatene** | s. 21–23 (regresjon, lineær modell, MSE, gradienter, likn. 50–56, Tabell 7), s. 23–24 (polynomregresjon og feature engineering, likn. 57–58, Fig. 11–13), s. 24–26 (trening, validering, test, early stopping, Fig. 14), s. 26 (kryssvalidering), s. 26–29 (bias–varians, likn. 59–87). |
    | **Forkunnskaper** | `02_logistisk_regresjon_og_gradient_descent.py`: likelihood og BCE (del 4), gradient descent og læringsrate (del 5), «feil ganger input» (del 6), eksamen 2024 oppgave 2 (del 7.1). `01_hva_er_maskinlaering_og_data.py`: trening, validering og test (del 5), `fit`/`transform` og lekkasje (del 7). `00_forkunnskaper.py`: partielle deriverte (del 1.6), forventningsverdi, varians og normalfordeling (del 5.1–5.3). |
    | **Eksamensvekt** | 6 av 79 spørsmål (8 %), og bias–varians brukes også i spørsmål om trær, ensembler og nevrale nett. |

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
def table7():
    """The 40 points of Table 7 in the notes (p. 21): x1 from −10 to 9.5 in steps of 0.5."""
    x = np.arange(-10.0, 10.0, 0.5)
    y = np.array([
        -6.359354964838024, -4.206219476164554, -11.127060105339346, -7.771131386305228,
        -8.124549343247278, -7.182177496316401, -6.037172478551233, -2.504149653937351,
        -5.026172414497464, -2.950079094157873, -1.4507431897248368, -5.336622551581822,
        -4.059330972662908, -4.327888761967305, -1.0623486580711823, -4.409261395640257,
        2.9475603563217945, -1.5395408141822513, 2.4622402587375745, 2.642472707669069,
        2.31891903693072, 3.2425842723044016, 3.537834860795493, 0.3798562973180845,
        4.140802310836296, 1.9614206593287309, 5.162903327838864, 3.5197438184133043,
        6.243395322509395, 5.141524420933673, 5.370176682456397, 10.254373431713347,
        5.43525345790149, 5.159899203707566, 8.114723631612268, 10.611562465835878,
        4.08003418246534, 12.898017911956575, 10.838245427992971, 9.886185758809033,
    ])
    return x, y


@app.function(hide_code=True)
def true_curve(x):
    """The «unknown» true function F(x) behind the polynomial examples. Only the
    notebook knows it; the models only see noisy points."""
    return np.sin(3 * np.asarray(x) + 0.5)


@app.function(hide_code=True)
def poly_data(n=20, seed=0, sd=0.3):
    """One training set D from «reality»: n points spread over [−1, 1] (one random x
    in each of n equal slots) and y = F(x) + Gaussian noise with standard deviation sd."""
    rng = np.random.default_rng(seed)
    x = -1 + (np.arange(n) + rng.uniform(0, 1, n)) * 2 / n
    return x, true_curve(x) + rng.normal(0, sd, n)


@app.function(hide_code=True)
def poly_fit(x, y, degree):
    """Least-squares polynomial of the given degree, i.e. the same model as
    PolynomialFeatures(degree) + LinearRegression. Legendre columns are used instead of
    x, x², … only for numerical stability; they span the same polynomials, so the fitted
    curve is identical. Returns a predict function."""
    coef = np.linalg.lstsq(np.polynomial.legendre.legvander(np.asarray(x), degree), y, rcond=None)[0]
    return lambda x_new: np.polynomial.legendre.legvander(np.asarray(x_new), degree) @ coef


@app.function(hide_code=True)
def new_points(m=2000, sd=0.3):
    """m new points from the same «reality» as poly_data (x uniform on [−1, 1]), used as
    test data in figure 7 and in the lab."""
    rng = np.random.default_rng(99)
    x = rng.uniform(-1, 1, m)
    return x, true_curve(x) + rng.normal(0, sd, m)


@app.function(hide_code=True)
def mse(y, f):
    """Mean squared error WITHOUT the ½ (like sklearn's mean_squared_error and the exams' tables)."""
    return float(np.mean((np.asarray(y) - np.asarray(f)) ** 2))


@app.function(hide_code=True)
def regression_intro_figure():
    """Left: classification (target 0/1). Right: regression (target is a number), with the
    fitted line and each point's error drawn as a vertical line."""
    rng = np.random.default_rng(3)
    fig = Figure(figsize=(10.5, 3.8), layout="constrained")
    ax1, ax2 = fig.subplots(1, 2)

    age = rng.uniform(1, 70, 40)
    survived = (rng.random(40) < 1 / (1 + np.exp(0.08 * (age - 30)))).astype(int)
    ax1.scatter(age, survived + rng.uniform(-0.03, 0.03, 40), color=COLORS[0], alpha=0.75)
    ax1.set_yticks([0, 1], ["0 (døde)", "1 (overlevde)"])
    ax1.set_ylim(-0.4, 1.4)
    ax1.set_xlabel("alder (feature x)")
    ax1.set_ylabel("target y")
    ax1.set_title("Klassifisering: y er en kategori")

    size = rng.uniform(40, 140, 14)
    price = 1.0 + 0.05 * size + rng.normal(0, 0.6, 14)
    b1, b0 = np.polyfit(size, price, 1)
    pred = b0 + b1 * size
    xs = np.array([35.0, 145.0])
    ax2.plot(xs, b0 + b1 * xs, color=COLORS[1], label="modellen f(x)")
    ax2.vlines(size, np.minimum(price, pred), np.maximum(price, pred), color=COLORS[7], linewidth=1.5,
               label="feilen y − f(x)")
    ax2.scatter(size, price, color=COLORS[0], zorder=3, label="salg (data)")
    ax2.set_xlabel("størrelse i m² (feature x)")
    ax2.set_ylabel("pris i millioner kr (target y)")
    ax2.set_title("Regresjon: y er et tall")
    ax2.legend(loc="upper left", fontsize=9)
    return fig


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 1. Fra klassifisering til regresjon

    ### 1.1 Et tall i stedet for ja eller nei

    I 02 svarte modellen på et ja/nei-spørsmål: overlevde passasjeren? Når target er en **kategori**, kalles oppgaven **klassifisering** (*classification*).

    Mange spørsmål har et **tall** som svar. Notatene (s. 21) nevner disse:

    - Hva er boligen verdt?
    - Hvor mange sykedager får en ansatt?
    - Hvilken skår får en film?

    Å predikere et tall som kan ta mange verdier (et **kontinuerlig** tall), kalles **regresjon** (*regression*). Det er fortsatt **veiledet læring** (*supervised learning*): vi har fasiten $y$ for hvert datapunkt og lærer av den.

    **Hverdagsbilde.** En eiendomsmegler skal anslå prisen på en leilighet. Hun har sett hundrevis av salg og har en tommelfingerregel: «omtrent én million i bunn, pluss rundt $50\,000$ kroner per kvadratmeter». Det er en regresjonsmodell. Den gjør et tall (størrelsen) om til et annet tall (prisen).
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack([
        regression_intro_figure(),
        mo.md(r"""
    *Figur 1.* Venstre: klassifisering, der target bare kan være $0$ eller $1$ (som Titanic i 02). Høyre: regresjon, der target er en pris som kan ta alle mulige verdier. Den oransje linjen er modellen. De røde strekene er **feilen** for hvert punkt: hvor langt fasiten ligger fra linjen. Hele del 2 handler om å gjøre disse strekene korte.
    """),
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 1.2 Den lineære modellen

    Den enkleste regresjonsmodellen er en **lineær modell** (notatene likn. 50):

    $$
    f(\mathbf x)=\beta_0+\beta_1x_1+\beta_2x_2+\dots+\beta_nx_n .
    $$

    - $x_1,\dots,x_n$ er de $n$ **featurene** (kolonnene i datasettet), for eksempel størrelse, antall soverom og avstand til sentrum.
    - $\beta_j$ («beta $j$») er en **parameter** for feature $j$. Den sier hvor mye prediksjonen endrer seg når $x_j$ øker med $1$ og alt annet står stille.
    - $\beta_0$ er **konstantleddet** (*intercept*): prediksjonen når alle features er $0$. Notatene (s. 22) kaller det en «baseline»: et startpunkt før vi ser på featurene.
    - $f(\mathbf x)$ er prediksjonen, modellens gjetning på $y$.

    **Tell parametrene:** én $\beta_j$ per feature, pluss $\beta_0$. Med $n$ features har modellen $\boxed{n+1}$ parametre. Boligmodellen med tre features (størrelse, soverom, avstand) har altså fire parametre.

    **Kjenner du den igjen?** Det er nøyaktig poengsummen $z=\mathbf w\cdot\mathbf x+b$ fra 02 (del 2), bare med andre navn: $\beta_j$ spiller rollen til $w_j$, og $\beta_0$ rollen til $b$. Forskjellen er at vi **ikke** sender svaret gjennom sigmoid. Tallet $f(\mathbf x)$ er selve prediksjonen.

    Med **én** feature blir modellen en rett linje (likn. 52):

    $$
    f(x)=\beta_0+\beta_1x_1 .
    $$

    $\beta_0$ er der linjen krysser $y$-aksen, og $\beta_1$ er **stigningstallet**: hvor mye linjen stiger når $x_1$ øker med $1$. Megleren over har $\beta_0\approx1$ (million) og $\beta_1\approx0{,}05$ (million per m²).

    ### 1.3 Ett ord, tre betydninger: «bias»

    Her kommer en ordfelle. Notatene kaller $\beta_0$ for **bias** (s. 22), på samme måte som $b$ i 02. Men senere i denne notatboken handler **bias–varians** om noe helt annet. Notatene sier det selv, med glimt i øyet (s. 27): bias i bias–varians «har ingenting med det konstante leddet i lineære modeller å gjøre, og heter det samme kun for å forvirre studenter».

    Og i del 5 kommer en tredje betydning. Her er alle tre:

    | Ordet | Hva det er | Eksempel |
    |---|---|---|
    | **Bias** som parameter ($\beta_0$, $b$) | Et tall **i** modellen som læres med `fit`. Flytter alle prediksjoner opp eller ned. | «Én million i bunn» |
    | **Bias** i bias–varians (del 9) | Hvor mye læringsmetoden **bommer systematisk**, i snitt over mange treningssett. | En rett linje som alltid bommer på toppen av en bue |
    | **Induktiv bias** (del 5) | **Antakelsene** modellen gjør for å kunne si noe om nye data. | «Sammenhengen er en rett linje» |

    I resten av notatboken sier vi **konstantledd** om $\beta_0$, og bruker «bias» bare i de to siste betydningene.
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
            "Anslå hvor mange kWh en bolig bruker neste måned": r"Target er et tall som kan ta mange verdier, altså regresjon. Du gjorde nesten dette i **prosjekt 1**: strømforbruk fra nettverksaktivitet.",
            "Avgjøre om en e-post er spam eller ikke": r"To kategorier (spam, ikke spam) betyr klassifisering, som Titanic i 02.",
            "Sortere bilder i katt, hund eller fugl": r"Tre kategorier er fortsatt klassifisering. Antallet klasser endrer ikke det.",
            "Anslå sannsynligheten for at en passasjer overlevde": r"En lur en. Modellen gir ut et tall ($\hat y$), men **target** er fortsatt $0$ eller $1$. Det er logistisk regresjon, og det er **klassifisering** (02, del 1). Navnet «regresjon» i «logistisk regresjon» lurer mange.",
        },
        correct="Anslå hvor mange kWh en bolig bruker neste måned",
    )
    calc_1_2 = mo.ui.number(label="Antall parametre =")
    quiz_1_3 = mc_quiz(
        {
            "Ingen: β₀ er et tall i modellen, mens bias i bias–varians er hvor mye metoden bommer systematisk": r"Akkurat. Samme ord, to helt ulike ting. Notatene (s. 27) sier at de heter det samme «kun for å forvirre studenter».",
            "Høy bias betyr at β₀ er et stort tall": r"Størrelsen på $\beta_0$ sier bare hvor linjen krysser $y$-aksen. En modell kan ha stor $\beta_0$ og treffe perfekt.",
            "Høy bias betyr at modellen mangler β₀": r"Å fjerne konstantleddet kan gjøre en modell dårligere, men bias i bias–varians handler om **systematisk bom over mange treningssett**, ikke om ett bestemt ledd.",
            "Bias er β₀ målt på testdata": r"$\beta_0$ er en parameter. Den læres på treningsdata og har samme verdi uansett hvilke data du tester på.",
        },
        correct="Ingen: β₀ er et tall i modellen, mens bias i bias–varians er hvor mye metoden bommer systematisk",
    )
    return calc_1_2, quiz_1_1, quiz_1_3


@app.cell(hide_code=True)
def _(quiz_1_1):
    quiz_block(r"**Spørsmål 1.1.** Hvilken av oppgavene er **regresjon**?", quiz_1_1)
    return


@app.cell(hide_code=True)
def _(calc_1_2):
    calc_block(
        r"**Spørsmål 1.2.** En lineær regresjonsmodell for boligpriser bruker $7$ features. Hvor mange parametre har modellen?",
        calc_1_2, 8, 0.01,
        r"""
    Én parameter per feature ($\beta_1,\dots,\beta_7$) pluss konstantleddet $\beta_0$:

    $$7+1=8 .$$
    """,
        hint="Husk konstantleddet β₀.",
    )
    return


@app.cell(hide_code=True)
def _(quiz_1_3):
    quiz_block(r"**Spørsmål 1.3.** I $f(x)=\beta_0+\beta_1x_1$ kalles $\beta_0$ ofte «bias». Hva har det med «høy bias» i bias–varians å gjøre?", quiz_1_3)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 2. Hvor feil tar modellen? Tapsfunksjonen MSE

    ### 2.1 Feilen for ett punkt

    For hvert datapunkt kan vi se hvor mye modellen bommer: $y^{(i)}-f(x^{(i)})$, fasit minus gjetning. Det er de røde strekene i figur 1. Feilen kalles også **residual** (*residual*).

    - Positiv feil: modellen gjettet for **lavt**.
    - Negativ feil: modellen gjettet for **høyt**.

    Vi trenger **ett** tall for hele datasettet, slik at gradient descent har noe å minimere. Kan vi bare legge sammen feilene? Nei. Bommer modellen med $+3$ på ett punkt og $-3$ på et annet, blir summen $0$, selv om den tok feil begge gangene. Pluss og minus spiser hverandre opp.

    Løsningen er å **kvadrere** feilene først. Da blir alle positive, og store feil teller mye mer enn små: en feil på $2$ gir $4$, en feil på $10$ gir $100$.

    ### 2.2 Mean squared error

    Det vanligste tapet for regresjon er **mean squared error** (*MSE*, gjennomsnittlig kvadratfeil), notatene likn. 51:

    $$
    \boxed{\text{MSE}=\frac{1}{2N}\sum_{i=1}^{N}\bigl(y^{(i)}-f(x^{(i)})\bigr)^2}
    $$

    - $N$ er antall datapunkter (rader).
    - $y^{(i)}$ er fasiten og $f(x^{(i)})$ er gjetningen for punkt nummer $i$.
    - $\sum$ legger sammen alle de kvadrerte feilene (00, del 6.1), og $\frac1N$ gjør summen til et gjennomsnitt.

    Les den som en oppskrift: **ta feilen for hvert punkt, kvadrer den, ta gjennomsnittet, og del på 2.**

    **Hvorfor $\tfrac12$?** Den er der «kun for convenience» (notatene s. 22). Når vi deriverer et kvadrat, kommer det ned et $2$-tall: $\frac{d}{du}u^2=2u$. Halvdelen forkorter det bort, så gradienten blir penere (du så det i 02, del 7.1). Halvdelen endrer **ikke** hvilken modell som er best. Tenk på et landskap: halverer du høyden overalt, ligger bunnen av dalen på nøyaktig samme sted.

    Mange bruker MSE **uten** $\tfrac12$, blant annet `sklearn.metrics.mean_squared_error` og tabellene på eksamen 2025. Den er da dobbelt så stor. Sjekk alltid hvilken definisjon oppgaven bruker.

    ### 2.3 Regneeksempel

    En megler har fire salg. $x$ er antall soverom og $y$ prisen i millioner. Modellen er $f(x)=1+2x$: «én million i bunn, pluss to millioner per soverom».

    | $i$ | $x$ | $y$ | $f(x)=1+2x$ | feil $y-f$ | kvadrert $(y-f)^2$ |
    |---|---|---|---|---|---|
    | 1 | 1 | 3 | 3 | 0 | 0 |
    | 2 | 2 | 6 | 5 | 1 | 1 |
    | 3 | 3 | 6 | 7 | −1 | 1 |
    | 4 | 4 | 10 | 9 | 1 | 1 |

    Summen av kvadratene er $0+1+1+1=3$, og $N=4$:

    $$
    \text{MSE}=\frac{1}{2\cdot4}\cdot3=\frac38=0{,}375 .
    $$

    Uten $\tfrac12$ hadde svaret blitt $\frac34=0{,}75$.

    ### 2.4 I numpy

    Hele formelen er én linje. Numpy regner på alle punktene samtidig (00, del 7.1):
    """)
    return


@app.cell
def _():
    x_hus = np.array([1, 2, 3, 4])  # antall soverom
    y_hus = np.array([3, 6, 6, 10])  # pris i millioner (fasit)
    f_hus = 1 + 2 * x_hus  # modellens gjetning, f(x) = 1 + 2x

    mse_hus = np.mean((y_hus - f_hus) ** 2) / 2  # notatenes MSE, med ½
    print("feil y - f:", y_hus - f_hus)
    print("MSE med ½: ", mse_hus)
    print("MSE uten ½:", np.mean((y_hus - f_hus) ** 2))
    return f_hus, x_hus, y_hus


@app.cell(hide_code=True)
def _():
    exam_trap(r"""
    **Kvadratet gjør MSE følsom for uteliggere** (*outliers*, punkter som ligger langt unna resten). Én feil på $10$ teller $100$, like mye som hundre feil på $1$. En linje tilpasset med MSE blir derfor **dratt mot** uteliggere. På eksamen 2025 (oppgave 4.1) var «MSE garanterer at outliers har liten innflytelse» et feil alternativ. Det er omvendt.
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
    calc_2_1 = mo.ui.number(label="MSE =")
    quiz_2_2 = mc_quiz(
        {
            "Den gjør derivasjonen penere: 2-tallet fra kvadratet forkortes bort": r"Ja. $\frac{d}{du}\tfrac12u^2=u$. Notatene sier at faktoren er «kun for convenience».",
            "Den gjør at store feil teller mindre": r"Alle feilene ganges med det samme tallet $\tfrac12$. Forholdet mellom store og små feil er uendret.",
            "Den gir en annen og bedre løsning for β-ene": r"Å halvere hele tapet flytter ikke bunnen av dalen. Samme $\beta$-er er best med og uten $\tfrac12$.",
            "Den gjør MSE til en sannsynlighet mellom 0 og 1": r"MSE kan bli så stor den vil. $\tfrac12$ er bare en skalering.",
        },
        correct="Den gjør derivasjonen penere: 2-tallet fra kvadratet forkortes bort",
    )
    quiz_2_3 = mc_quiz(
        {
            "Modell B, med ti ganger så stor MSE som A": r"A: $10\cdot1^2=10$. B: $9\cdot0^2+10^2=100$. Kvadratet gjør den ene store feilen dyr.",
            "Like store, begge bommer med 10 til sammen": r"Det ville vært riktig hvis vi summerte **absolutte** feil. MSE kvadrerer: $10\cdot1^2=10$ mot $1\cdot10^2=100$.",
            "Modell A, fordi den bommer på flere punkter": r"MSE bryr seg mer om **hvor mye** du bommer enn hvor **ofte**. Én feil på $10$ koster like mye som hundre feil på $1$.",
            "Modell B, med dobbelt så stor MSE som A": r"Regn kvadratene: $10\cdot1^2=10$ og $10^2=100$. Forholdet er $10$, ikke $2$.",
        },
        correct="Modell B, med ti ganger så stor MSE som A",
    )
    return calc_2_1, quiz_2_2, quiz_2_3


@app.cell(hide_code=True)
def _(calc_2_1):
    calc_block(
        r"""**Spørsmål 2.1.** Modellen er $f(x)=1+2x$. Regn ut MSE **med** $\tfrac12$ (notatenes definisjon) for tabellen under. Svar med tre desimaler.

    | $x$ | 0 | 1 | 2 |
    |---|---|---|---|
    | $y$ | 1 | 2 | 7 |
    """,
        calc_2_1, 5 / 6, 0.002,
        r"""
    | $x$ | $y$ | $f(x)=1+2x$ | $y-f$ | $(y-f)^2$ |
    |---|---|---|---|---|
    | 0 | 1 | 1 | 0 | 0 |
    | 1 | 2 | 3 | −1 | 1 |
    | 2 | 7 | 5 | 2 | 4 |

    Summen er $0+1+4=5$ og $N=3$:

    $$\text{MSE}=\frac{1}{2\cdot3}\cdot5=\frac56\approx0{,}833 .$$

    (Uten $\tfrac12$ blir det $\frac53\approx1{,}667$.)
    """,
        hint="Regn f(x) for hver rad, kvadrer feilene, summer, og del på 2N = 6.",
    )
    return


@app.cell(hide_code=True)
def _(quiz_2_2):
    quiz_block(r"**Spørsmål 2.2.** Hvorfor står det $\tfrac{1}{2}$ foran summen i notatenes MSE?", quiz_2_2)
    return


@app.cell(hide_code=True)
def _(quiz_2_3):
    quiz_block(r"**Spørsmål 2.3.** Modell A bommer med $1$ på hvert av $10$ punkter. Modell B treffer perfekt på $9$ av punktene og bommer med $10$ på det siste. Hvilken har størst MSE?", quiz_2_3)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 3. Gradient descent for lineær regresjon

    ### 3.1 Samme løkke som i 02

    Du kan allerede gradient descent (02, del 5): stå i tåken, kjenn hvor bakken heller, og ta et skritt nedover.

    $$
    \theta\leftarrow\theta-\eta\,\frac{\partial L}{\partial\theta}.
    $$

    Det eneste som er nytt, er **tapet** (MSE i stedet for BCE) og **modellen** (ingen sigmoid). Vi trenger altså de deriverte av MSE med hensyn på $\beta_0$ og $\beta_1$.

    ### 3.2 Gradientene med kjerneregelen

    Vi tar én feature, $f(x)=\beta_0+\beta_1x$. Se først på ett ledd i summen, $\tfrac12\bigl(y-\beta_0-\beta_1x\bigr)^2$, og kall det som står inni parentesen for $u=y-\beta_0-\beta_1x$ (feilen).

    - Ytre funksjon: $\tfrac12u^2$ har derivert $u$. (Her forsvinner $2$-tallet takket være $\tfrac12$.)
    - Indre funksjon: $\dfrac{\partial u}{\partial\beta_0}=-1$ og $\dfrac{\partial u}{\partial\beta_1}=-x$.

    Kjerneregelen (00, del 1.4) gir ytre ganger indre: $u\cdot(-1)=f-y$ og $u\cdot(-x)=x\,(f-y)$. Gjennomsnittet over alle punktene gir notatenes likn. 54–55:

    $$
    \frac{\partial L}{\partial\beta_0}=\frac1N\sum_{i=1}^N\bigl(f(x^{(i)})-y^{(i)}\bigr),
    \qquad
    \frac{\partial L}{\partial\beta_1}=\frac1N\sum_{i=1}^N x^{(i)}\bigl(f(x^{(i)})-y^{(i)}\bigr).
    $$

    Og oppdateringsregelen (likn. 56):

    $$
    \boxed{\beta_0\leftarrow\beta_0-\eta\,\frac1N\sum_{i}\bigl(f(x^{(i)})-y^{(i)}\bigr),
    \qquad
    \beta_1\leftarrow\beta_1-\eta\,\frac1N\sum_{i}x^{(i)}\bigl(f(x^{(i)})-y^{(i)}\bigr)}
    $$

    **Feil ganger input**, igjen. Akkurat samme form som for logistisk regresjon (02, del 6.3). Konstantleddet har «input» $1$. I eksamen 2024, oppgave 2 (02, del 7.1) var det bare ett datapunkt, $N=1$, så summen forsvant.

    ### 3.3 Regneeksempel: ett steg på boligtabellen

    Vi tar tabellen fra del 2.3. Start i $\beta_0=1$, $\beta_1=2$ og bruk $\eta=0{,}1$.

    **Steg 1: feilene $f-y$** (merk: gjetning minus fasit, motsatt av i MSE-tabellen): $0,\;-1,\;1,\;-1$.

    **Steg 2: gradientene.**

    $$
    \frac{\partial L}{\partial\beta_0}=\frac{0-1+1-1}{4}=-0{,}25,
    \qquad
    \frac{\partial L}{\partial\beta_1}=\frac{1\cdot0+2\cdot(-1)+3\cdot1+4\cdot(-1)}{4}=\frac{-3}{4}=-0{,}75 .
    $$

    **Steg 3: oppdater.**

    $$
    \beta_0=1-0{,}1\cdot(-0{,}25)=1{,}025,
    \qquad
    \beta_1=2-0{,}1\cdot(-0{,}75)=2{,}075 .
    $$

    Begge gradientene er negative: i snitt gjetter modellen litt for lavt, så begge parametrene **øker**. Sjekk i koden under at MSE faktisk sank:
    """)
    return


@app.cell
def _(f_hus, x_hus, y_hus):
    feil_hus = f_hus - y_hus  # f - y for hvert punkt
    grad_b0 = np.mean(feil_hus)  # likn. 54
    grad_b1 = np.mean(x_hus * feil_hus)  # likn. 55: feil ganger input
    eta_hus = 0.1
    b0_ny = 1 - eta_hus * grad_b0  # likn. 56
    b1_ny = 2 - eta_hus * grad_b1

    print("gradienter:", grad_b0, grad_b1)
    print("nye parametre:", b0_ny, b1_ny)
    print("MSE før:", np.mean((y_hus - f_hus) ** 2) / 2, " MSE etter:", round(np.mean((y_hus - (b0_ny + b1_ny * x_hus)) ** 2) / 2, 4))
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 3.4 Hele treningen: Tabell 7 i notatene

    Notatene (s. 21) gir et datasett med $40$ punkter som ligger omtrent på en rett linje (Tabell 7, Fig. 10a). Her er hele treningsløkken. Den er nesten lik `fit` fra 02. Vi starter i null, som i notatene.
    """)
    return


@app.cell
def _():
    x7, y7 = table7()  # de 40 punktene fra Tabell 7
    beta0, beta1 = 0.0, 0.0  # start i null
    eta7 = 0.01  # læringsrate
    losses7 = []
    for _epoch in range(2000):
        f7 = beta0 + beta1 * x7  # prediksjoner for alle punktene (likn. 52)
        losses7.append(np.mean((y7 - f7) ** 2) / 2)  # MSE med ½ (likn. 51)
        beta0 = beta0 - eta7 * np.mean(f7 - y7)  # likn. 56
        beta1 = beta1 - eta7 * np.mean(x7 * (f7 - y7))  # likn. 56

    # Kontroll: den eksakte løsningen fra normalligningene (minste kvadrater)
    beta_exact = np.linalg.lstsq(np.c_[np.ones_like(x7), x7], y7, rcond=None)[0]
    print(f"gradient descent:  beta0 = {beta0:.4f}, beta1 = {beta1:.4f}, MSE = {losses7[-1]:.3f}")
    print(f"normalligningene:  beta0 = {beta_exact[0]:.4f}, beta1 = {beta_exact[1]:.4f}")
    return beta0, beta1, losses7, x7, y7


@app.function(hide_code=True)
def table7_figure(x, y, b0, b1, losses):
    """Left: Table 7 with the line found by gradient descent. Right: MSE per epoch."""
    fig = Figure(figsize=(10.5, 3.8), layout="constrained")
    ax1, ax2 = fig.subplots(1, 2)
    ax1.scatter(x, y, color=COLORS[0], label="Tabell 7 (40 punkter)")
    xs = np.array([-10.5, 10.0])
    ax1.plot(xs, b0 + b1 * xs, color=COLORS[1],
             label=f"f(x) = {b0:.2f} + {b1:.2f}·x".replace(".", ","))
    ax1.set_xlabel("x₁")
    ax1.set_ylabel("y")
    ax1.set_title("Lineær regresjon tilpasset med gradient descent")
    ax1.legend(loc="upper left", fontsize=9)

    ax2.plot(np.arange(1, len(losses) + 1), losses, color=COLORS[7])
    ax2.set_xscale("log")
    ax2.set_xlabel("epoke (logaritmisk akse, første epoke = 1)")
    ax2.set_ylabel("MSE (med ½)")
    ax2.set_title("Tapet under treningen")
    ax2.axhline(losses[-1], color=INK_MUTED, linestyle="--", linewidth=1)
    ax2.annotate(f"flater ut på {losses[-1]:.2f}".replace(".", ","), (len(losses) * 0.5, losses[-1]),
                 xytext=(0, 12), textcoords="offset points", ha="center", fontsize=9, color="#52514e")
    return fig


@app.cell(hide_code=True)
def _(beta0, beta1, losses7, x7, y7):
    mo.vstack([
        table7_figure(x7, y7, beta0, beta1, losses7),
        mo.md(rf"""
    *Figur 2.* Venstre: de $40$ punktene og linjen gradient descent fant, $f(x)={tex(beta0, 2)}+{tex(beta1, 2)}\,x$. Høyre: MSE per epoke (merk den logaritmiske $x$-aksen). Tapet faller fra ${tex(losses7[0], 1)}$ til ${tex(losses7[-1], 2)}$ og flater ut. Det blir **ikke** null: punktene spretter rundt linjen på grunn av støy, og ingen rett linje kan treffe alle.
    """),
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    **Læringsraten igjen.** Her er $\eta=0{,}01$. Prøver du $\eta=0{,}07$, eksploderer tapet (02, del 5.3). Grunnen er at $x$ går helt til $\pm10$. Gradienten for $\beta_1$ ganges med $x$, så den blir stor, og skrittene blir for lange. Det er en av grunnene til at vi skalerer features (01, del 6).

    ### 3.5 En snarvei: normalligningene

    Koden over sjekket svaret mot `np.linalg.lstsq`, og tallene er like. For lineær regresjon med MSE finnes nemlig en **formel** som gir de beste $\beta$-ene direkte, **normalligningene** $X^TX\boldsymbol\beta=X^T\mathbf y$.

    Kurset bruker likevel gradient descent, fordi den samme løkken virker for alle modellene vi møter: logistisk regresjon, nevrale nett og deep Q-learning. Normalligningene virker bare for lineære modeller med kvadratisk tap.

    **Ett minimum.** MSE for en lineær modell er **konveks**, en skål med bare én bunn (02, del 5.4). Gradient descent finner derfor det **globale** minimumet. Det er der gradienten blir (nesten) null.

    **Fra prosjekt 1.** Der skrev du lineær regresjon med gradient descent fra bunnen og fant $f(x)=3{,}114x+2{,}643$ for strømforbruk. Du svarte også at gradienten nær null betyr at vi er nær minimumet, og at det er globalt for lineær regresjon. Det er nøyaktig det vi har gjort her.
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
    calc_3_1 = mo.ui.number(label="Ny β₁ =")
    quiz_3_2 = mc_quiz(
        {
            "Vi er nær bunnen av tapet, og siden MSE er konveks for lineær regresjon, er det globale minimumet nådd": r"Riktig, og dette var spørsmålet i prosjekt 1. Gradient nær null betyr at bakken er flat. Med en skål (konveks) finnes bare én slik bunn.",
            "Læringsraten er for liten, så modellen har sluttet å lære": r"En liten $\eta$ gir korte **skritt**, men gjør ikke gradienten liten. Gradienten måler hvor bratt bakken er der du står.",
            "Modellen er overtilpasset": r"Gradienten på treningsdata sier ingenting om hvordan modellen gjør det på nye data. Overtilpasning oppdager du med valideringsdata (del 7).",
            "Tapet er null, så modellen treffer alle punktene": r"Bunnen av tapet er sjelden null. På Tabell 7 flater MSE ut rundt $2{,}2$, fordi dataene har støy.",
        },
        correct="Vi er nær bunnen av tapet, og siden MSE er konveks for lineær regresjon, er det globale minimumet nådd",
    )
    return calc_3_1, quiz_3_2


@app.cell(hide_code=True)
def _(calc_3_1):
    calc_block(
        r"""**Spørsmål 3.1.** Modellen $f(x)=\beta_0+\beta_1x$ starter i $\beta_0=0$, $\beta_1=1$. Datasettet har to punkter, $(x,y)=(1,3)$ og $(3,5)$. Ta **ett** gradient descent-steg med MSE (med $\tfrac12$) og $\eta=0{,}05$. Hva blir ny $\beta_1$?""",
        calc_3_1, 1.2, 0.001,
        r"""
    **Prediksjoner:** $f(1)=0+1\cdot1=1$ og $f(3)=0+1\cdot3=3$.

    **Feil $f-y$:** $1-3=-2$ og $3-5=-2$.

    **Gradienter:**

    $$\frac{\partial L}{\partial\beta_0}=\frac{-2+(-2)}{2}=-2,\qquad
    \frac{\partial L}{\partial\beta_1}=\frac{1\cdot(-2)+3\cdot(-2)}{2}=\frac{-8}{2}=-4 .$$

    **Oppdatering:**

    $$\beta_1=1-0{,}05\cdot(-4)=1+0{,}2=1{,}2,\qquad \beta_0=0-0{,}05\cdot(-2)=0{,}1 .$$

    Modellen gjettet for lavt på begge punktene, så begge parametrene øker.
    """,
        hint="Regn f − y for begge punktene, gang med x, ta gjennomsnittet, og trekk fra η ganger det.",
    )
    return


@app.cell(hide_code=True)
def _(quiz_3_2):
    quiz_block(r"**Spørsmål 3.2.** *(Fra prosjekt 1)* Under treningen av en lineær regresjonsmodell blir gradienten nesten null. Hva forteller det deg?", quiz_3_2)
    return


@app.function(hide_code=True)
def gauss_figure(x, y, b0, b1, sd):
    """Table 7 with the fitted line and a sideways bell curve (the assumed noise) at three x-values."""
    fig = Figure(figsize=(7.6, 4.2), layout="constrained")
    ax = fig.subplots()
    ax.scatter(x, y, color=COLORS[0], alpha=0.8, label="data")
    xs = np.array([-10.5, 10.0])
    ax.plot(xs, b0 + b1 * xs, color=COLORS[1], label="modellen f(x)")
    u = np.linspace(-3.2 * sd, 3.2 * sd, 200)
    dens = np.exp(-u**2 / (2 * sd**2))
    for k, x0 in enumerate((-7.0, 0.0, 7.0)):
        c = b0 + b1 * x0
        ax.fill_betweenx(c + u, x0, x0 + 2.3 * dens, color=COLORS[2], alpha=0.25, linewidth=0,
                         label="antatt støy (normalfordeling)" if k == 0 else None)
        ax.plot(x0 + 2.3 * dens, c + u, color=COLORS[2], linewidth=1.5)
        ax.plot([x0, x0], [c + u[0], c + u[-1]], color=COLORS[2], linewidth=1, linestyle=":")
    ax.set_xlabel("x₁")
    ax.set_ylabel("y")
    ax.set_title("Hver måling = linjen + litt normalfordelt støy")
    ax.legend(loc="upper left", fontsize=9)
    return fig


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 4. Hvorfor akkurat MSE? Normalfordelt støy og likelihood

    Notatene velger MSE uten å begrunne det. Men eksamen 2025 (oppgave 4.1) spurte nettopp **hvorfor** MSE er et naturlig valg. Svaret er en kjent idé fra 02: **maksimum likelihood**.

    ### 4.1 Intuisjon: små feil er vanlige, store feil er sjeldne

    Tenk på en badevekt. Den viser litt feil hver gang: ofte $0{,}1$ kg for mye eller for lite, sjelden $0{,}5$ kg, og nesten aldri $5$ kg. Slike målefeil følger ofte en **normalfordeling** (*normal distribution*, også kalt **Gauss-fordeling**), klokkekurven fra 00 (del 5.3).

    Notatene antar det samme (likn. 59): hver måling er en sann verdi pluss tilfeldig **støy** (*noise*),

    $$
    y=F(x)+\varepsilon ,
    $$

    der $\varepsilon$ («epsilon») er normalfordelt med gjennomsnitt $0$ og standardavvik $\sigma$. I lineær regresjon gjetter vi at den sanne sammenhengen $F$ er en rett linje.

    Figuren viser hva antakelsen betyr: rundt linjen står en klokkekurve. Punkter nær linjen, der klokken er høy, er **sannsynlige**. Punkter langt unna, ute i halen, er **usannsynlige**.
    """)
    return


@app.cell(hide_code=True)
def _(beta0, beta1, losses7, x7, y7):
    mo.vstack([
        gauss_figure(x7, y7, beta0, beta1, float(np.sqrt(2 * losses7[-1]))),
        mo.md(r"""
    *Figur 3.* Tabell 7 med linjen fra del 3.4. De grønne klokkene viser normalfordelingen modellen antar for støyen, tegnet på siden, ved tre $x$-verdier. Klokken er høy nær linjen og flat langt unna. Den beste linjen er den som gjør de **observerte** punktene mest sannsynlige: den som får flest punkter der klokken er høy.
    """),
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 4.2 En lett utledning

    **Steg 1: sannsynligheten for ett punkt.** Normalfordelingen sier hvor sannsynlig det er å måle $y$ når linjen sier $f(x)$:

    $$
    p\bigl(y\mid x\bigr)=\frac{1}{\sqrt{2\pi\sigma^2}}\;e^{-\frac{(y-f(x))^2}{2\sigma^2}} .
    $$

    Du trenger ikke pugge den. Det viktige er eksponenten: høyden faller som $e^{-(\text{feil})^2}$. Feilen **kvadreres** allerede her.

    **Steg 2: likelihood for alle punktene.** Som i 02 (del 4.2) antar vi at punktene er uavhengige, så vi ganger sannsynlighetene. Produktet kalles **likelihood** (*likelihood*): hvor sannsynlige dataene våre er, gitt parametrene.

    **Steg 3: ta logaritmen.** Logaritmen gjør produkt til sum og $e^{\dots}$ til eksponenten (00, del 2.3):

    $$
    \ln\text{likelihood}=\sum_{i=1}^N\Bigl[-\tfrac12\ln(2\pi\sigma^2)-\frac{(y^{(i)}-f(x^{(i)}))^2}{2\sigma^2}\Bigr]
    =\underbrace{-\tfrac N2\ln(2\pi\sigma^2)}_{\text{avhenger ikke av }\beta}\;-\;\underbrace{\frac{1}{2\sigma^2}}_{\text{positivt tall}}\sum_{i=1}^N\bigl(y^{(i)}-f(x^{(i)})\bigr)^2 .
    $$

    **Steg 4: les av.** Det første leddet er det samme uansett hvilke $\beta$-er vi velger. Det andre er et positivt tall ganger **summen av kvadrerte feil**, med minus foran. Å gjøre log-likelihood **størst** er altså det samme som å gjøre $\sum(y-f)^2$ **minst**. Og det er det samme som å minimere MSE, for å dele på $2N$ flytter ikke bunnen.

    $$
    \boxed{\text{maksimere likelihood med normalfordelt støy}\iff\text{minimere MSE}}
    $$

    **Samme oppskrift som i 02:**

    | | Logistisk regresjon (02) | Lineær regresjon (her) |
    |---|---|---|
    | Hva vi antar om $y$ | ja/nei-utfall (Bernoulli): $\hat y^{\,y}(1-\hat y)^{1-y}$ | linjen pluss normalfordelt støy |
    | Likelihood → $-\ln$ → tap | **BCE** | **MSE** |

    **Konsekvensen for uteliggere.** Normalfordelingen mener at store feil er nesten umulige. En feil på $4\sigma$ har høyde $e^{-8}\approx0{,}0003$ av toppen. Ser modellen et slikt punkt, vrir den heller hele linjen for å unngå det. Det er derfor MSE er følsom for uteliggere.
    """)
    return


@app.cell(hide_code=True)
def _():
    exam_trap(r"""
    **Eksamen 2025, oppgave 4.1:** «Hvorfor er MSE et naturlig valg under standardantakelsene for lineær regresjon?» Riktig: **fordi det å minimere MSE tilsvarer å maksimere likelihood under Gaussisk støy.** Distraktorene: «slipper å beregne deriverte» (vi deriverer MSE hele tiden, del 3), «gir alltid sparse parameterverdier» (MSE gir ingen grunn til at mange $\beta$ blir $0$) og «garanterer at outliers har liten innflytelse» (stikk motsatt, se over). Ordene «alltid» og «garanterer» er faresignaler.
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
    quiz_4_1 = mc_quiz(
        {
            "MSE, summen av kvadrerte feil": r"Normalfordelingens høyde faller som $e^{-(y-f)^2/(2\sigma^2)}$. Tar du $-\ln$, står kvadratfeilen igjen.",
            "Binary cross-entropy (BCE)": r"BCE kommer fra en ja/nei-antakelse (Bernoulli), der $y$ er $0$ eller $1$ (02, del 4). Her er $y$ et tall med normalfordelt støy.",
            "Accuracy": r"Accuracy er en metrikk for klassifisering, og den er ikke deriverbar på en nyttig måte (02, del 5.5).",
            "Det spiller ingen rolle, alle tap gir samme parametre": r"Ulike tap gir som regel ulike løsninger. Tapet bør passe til det du antar om støyen.",
        },
        correct="MSE, summen av kvadrerte feil",
    )
    quiz_4_2 = mc_quiz(
        {
            "Linjen dras kraftig mot dem, fordi kvadratet gjør store feil svært dyre": r"Ja. Én feil på $20$ koster $400$. Gradient descent flytter linjen for å krympe den ene store feilen, selv om de andre punktene får det verre.",
            "MSE ignorerer dem, fordi den tar gjennomsnittet": r"Gjennomsnittet av **kvadrerte** feil blir dominert av de største feilene. Gjennomsnitt beskytter ikke mot uteliggere.",
            "Ingenting, positive og negative feil utligner hverandre": r"Kvadratet gjør alle feil positive, så ingenting utligner seg (del 2.1).",
            "Gradient descent slutter å virke": r"Gradient descent virker fint. Den finner bare en linje som er dratt skjevt av uteliggerne.",
        },
        correct="Linjen dras kraftig mot dem, fordi kvadratet gjør store feil svært dyre",
    )
    return quiz_4_1, quiz_4_2


@app.cell(hide_code=True)
def _(quiz_4_1):
    quiz_block(r"**Spørsmål 4.1.** Du antar at $y=\beta_0+\beta_1x+\varepsilon$, der støyen $\varepsilon$ er normalfordelt. Hvilket tap gir de parametrene som gjør dataene **mest sannsynlige** (maksimum likelihood)?", quiz_4_1)
    return


@app.cell(hide_code=True)
def _(quiz_4_2):
    quiz_block(r"**Spørsmål 4.2.** Noen få av målingene dine er feiltastet og ligger langt unna resten. Hva skjer med en linje tilpasset med MSE?", quiz_4_2)
    return


@app.function(hide_code=True)
def many_curves_figure():
    """Five points and three very different functions that all fit them well."""
    x = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    y = np.array([1.0, 2.1, 2.7, 4.2, 4.9])
    xs = np.linspace(-0.3, 5.0, 300)
    fig = Figure(figsize=(7.0, 3.9), layout="constrained")
    ax = fig.subplots()
    b1, b0 = np.polyfit(x, y, 1)
    ax.plot(xs, b0 + b1 * xs, color=COLORS[1], label="rett linje (antar: lineært)")
    ax.plot(xs, np.polyval(np.polyfit(x, y, 4), xs), color=COLORS[6], label="grad 4 (treffer alle punktene)")
    ax.step(xs, y[np.clip(np.round(xs).astype(int), 0, 4)], where="mid", color=COLORS[2],
            label="trapp (antar: likt nær hverandre)")
    ax.scatter(x, y, color=COLORS[0], zorder=4, s=60, label="data")
    ax.axvspan(4.4, 5.0, color="#e1e0d9", alpha=0.6, linewidth=0)
    ax.text(4.7, 0.6, "nye x", ha="center", fontsize=9, color="#52514e")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_ylim(0.3, 7.0)
    ax.set_title("Fem punkter, mange funksjoner som passer")
    ax.legend(loc="upper left", fontsize=9)
    return fig


@app.function(hide_code=True)
def interaction_figure():
    """House price vs size in and outside the city centre. Left: what a linear model can
    draw (parallel lines). Right: a world with an interaction (the lines spread out)."""
    size = np.linspace(30, 130, 2)
    fig = Figure(figsize=(10.5, 3.8), layout="constrained")
    ax1, ax2 = fig.subplots(1, 2, sharey=True)
    ax1.plot(size, 0.5 + 0.035 * size + 1.5, color=COLORS[1], label="sentrum")
    ax1.plot(size, 0.5 + 0.035 * size, color=COLORS[0], label="utenfor sentrum")
    ax1.annotate("", xy=(110, 0.5 + 0.035 * 110 + 1.5), xytext=(110, 0.5 + 0.035 * 110),
                 arrowprops=dict(arrowstyle="<->", color=INK_MUTED))
    ax1.text(112, 0.5 + 0.035 * 110 + 0.75, "alltid\n+β₂", fontsize=9, color="#52514e", va="center")
    ax1.set_title("Lineær modell: parallelle linjer")
    ax1.set_xlabel("størrelse (m²)")
    ax1.set_ylabel("pris (millioner kr)")
    ax1.legend(loc="upper left", fontsize=9)

    ax2.plot(size, 0.5 + 0.06 * size, color=COLORS[1], label="sentrum")
    ax2.plot(size, 1.0 + 0.025 * size, color=COLORS[0], label="utenfor sentrum")
    ax2.set_title("Med vekselvirkning: ulik stigning")
    ax2.set_xlabel("størrelse (m²)")
    ax2.legend(loc="upper left", fontsize=9)
    return fig


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 5. Induktiv bias: brillene modellen ser verden gjennom

    Dette står ikke i notatene, men det ble spurt om på eksamen 2024 (oppgave 1 og 3) og i prosjekt 1.

    ### 5.1 Uten antakelser kan ingen modell generalisere

    Se på figuren under. Fem punkter, og tre funksjoner som alle passer godt. Hvilken er riktig? **Dataene alene kan ikke svare.** Alle tre er enige der vi har data, men de spår helt forskjellige ting for en ny $x$ (det grå feltet).

    For å si noe om nye punkter **må** modellen anta noe. For eksempel «sammenhengen er en rett linje» eller «punkter som ligger nær hverandre, har lik $y$». Slike antakelser kalles **induktiv bias** (*inductive bias*):

    > **Induktiv bias er antakelsene en modell gjør for å generalisere fra treningsdata til usette data** (eksamen 2024, oppgave 3).

    «Induktiv» kommer av **induksjon**: å gå fra noen eksempler til en generell regel.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack([
        many_curves_figure(),
        mo.md(r"""
    *Figur 4.* Tre modeller med hver sin antakelse. Den rette linjen antar at sammenhengen er lineær. Polynomet av grad 4 antar ingenting om formen og går gjennom alle punktene. Trappen antar at nye punkter ligner på nærmeste kjente punkt. I det grå feltet til høyre spår de tre helt forskjellige verdier. Hvilken som har rett, avgjøres av antakelsen, ikke av dataene.
    """),
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    **Metafor: fargede briller.** Hver modell ser dataene gjennom et par briller.

    - Den **lineære modellen** har briller som får alt til å se ut som rette linjer (eller flate plan).
    - Et **beslutningstre** (notatbok 06) ser verden som rektangulære bokser.

    Brillene er ikke noe galt. Uten dem ser modellen bare en haug med punkter og kan ikke si noe om resten. Men har modellen **feil** briller, for eksempel rette-linje-briller på data som ligger på en bue, bommer den på samme måte hver gang. Det er der **høy bias** i bias–varians kommer fra (del 9). Metaforen svikter på ett punkt: du kan bytte briller. Gir du modellen nye features (del 6), endrer du hva den kan se.

    **To ulike ting:** induktiv bias er **antakelsen** (en egenskap ved modelltypen). Bias i bias–varians er den **målte feilen** som antakelsen gir på et bestemt problem. En rett linje har samme induktive bias overalt, men den får bare høy bias der dataene faktisk er krumme.

    ### 5.2 Hva antar en lineær modell? Ingen vekselvirkninger

    Se på $y=w_1x_1+w_2x_2+w_3x_3+b$. Øker $x_1$ med $1$, øker $y$ med $w_1$. **Alltid.** Det spiller ingen rolle hva $x_2$ og $x_3$ er. Effekten av hver feature er den samme uansett verdien av de andre.

    Det kalles at modellen antar **ingen vekselvirkninger** (*no interactions*) mellom features. En **vekselvirkning** betyr at effekten av én feature **avhenger av** en annen.

    **Eksempel.** Boligpris $=\beta_0+\beta_1\cdot\text{størrelse}+\beta_2\cdot\text{sentrum}$, der «sentrum» er $1$ for sentrum og $0$ ellers. Modellen sier at én ekstra kvadratmeter er verdt $\beta_1$ kroner, både i sentrum og på landet. Sentrum legger bare til et fast beløp $\beta_2$. I virkeligheten er en kvadratmeter i sentrum verdt **mer** enn en kvadratmeter på landet. Effekten av størrelse **avhenger** av beliggenheten. Det er en vekselvirkning, og modellen kan ikke se den.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack([
        interaction_figure(),
        mo.md(r"""
    *Figur 5.* Venstre: alt en lineær modell kan tegne. Linjene for sentrum og utenfor sentrum er **parallelle**, fordi sentrum bare legger til det samme beløpet $\beta_2$ uansett størrelse. Høyre: en verden med vekselvirkning, der prisen stiger brattere med størrelsen i sentrum. Den lineære modellen kan ikke lage linjer som sprer seg slik.
    """),
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    **Kan vi fikse det?** Ja, med en ny feature: produktet $x_1x_2$. Modellen $f=\beta_0+\beta_1x_1+\beta_2x_2+\beta_3x_1x_2$ gir effekten $\beta_1+\beta_3x_2$ når $x_1$ øker med én. Nå avhenger den av $x_2$. Hvordan du lager slike features automatisk, ser du i del 6.3.

    **Fra prosjekt 1.** Der spurte oppgaven: «What is the model's inductive bias?» Du svarte at logistisk regresjon antar at klassene kan skilles med en **lineær grense** i feature-rommet, og at polynomfeatures lar modellen lage **ikke-lineære** grenser. Accuracy gikk fra $0{,}482$ til $0{,}906$. Det var å bytte briller.
    """)
    return


@app.cell(hide_code=True)
def _():
    exam_trap(r"""
    **Eksamen 2024, oppgave 1:** «Hvilken antakelse gjør en lineær modell på formen $y=w_1x_1+w_2x_2+w_3x_3+b$ om dataene?» Riktig: **ingen vekselvirkninger mellom features.** «Modellen antar at den har høy bias» høres riktig ut, fordi lineære modeller **ofte får** høy bias. Men det er en mulig **følge**, ikke en antakelse om dataene. Det samme gjelder «antar at den vil undertilpasse». Og «effekten av hver inputvariabel er avhengig av andre» er nøyaktig det motsatte av det riktige svaret.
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
    quiz_5_1 = mc_quiz(
        {
            "Én ekstra kvadratmeter øker prisen like mye i og utenfor sentrum": r"Ja. Effekten av størrelse er alltid $\beta_1$, uansett verdien av «sentrum». Ingen vekselvirkning.",
            "Modellen lærer selv at kvadratmeter er mer verdt i sentrum": r"Det ville krevd et ledd som $\beta_3\cdot\text{størrelse}\cdot\text{sentrum}$. Uten det kan modellen bare flytte hele linjen opp med $\beta_2$ (figur 5, venstre).",
            "Modellen har tre features og dermed fire parametre": r"Den har **to** features (størrelse og sentrum) og dermed **tre** parametre: $\beta_0,\beta_1,\beta_2$.",
            "Modellen kan ikke brukes, fordi sentrum bare er 0 eller 1": r"En feature med verdiene $0$ og $1$ fungerer fint i en lineær modell. Den legger til $\beta_2$ når den er $1$.",
        },
        correct="Én ekstra kvadratmeter øker prisen like mye i og utenfor sentrum",
    )
    quiz_5_2 = mc_quiz(
        {
            "Alle modeller har induktiv bias, for uten antakelser kan ingen modell si noe om usette data": r"Akkurat. Figur 4 viser hvorfor: dataene alene velger ikke mellom funksjonene.",
            "Induktiv bias er en feil vi bør fjerne helt": r"Uten antakelser kan modellen ikke generalisere i det hele tatt. Målet er å velge **gode** antakelser, ikke ingen.",
            "Induktiv bias er det samme som konstantleddet β₀": r"Konstantleddet er en parameter i modellen (del 1.3). Induktiv bias er antakelsene modellen bygger på.",
            "Induktiv bias er en egenskap ved treningsdataene": r"Det er en egenskap ved **modellen**: hva den antar. Det var også en distraktor på eksamen 2024, oppgave 3.",
        },
        correct="Alle modeller har induktiv bias, for uten antakelser kan ingen modell si noe om usette data",
    )
    return quiz_5_1, quiz_5_2


@app.cell(hide_code=True)
def _(quiz_5_1):
    quiz_block(r"**Spørsmål 5.1.** Modellen er $\text{pris}=\beta_0+\beta_1\cdot\text{størrelse}+\beta_2\cdot\text{sentrum}$, der sentrum er $0$ eller $1$. Hvilket utsagn er riktig?", quiz_5_1)
    return


@app.cell(hide_code=True)
def _(quiz_5_2):
    quiz_block(r"**Spørsmål 5.2.** Hvilket utsagn om induktiv bias er riktig?", quiz_5_2)
    return


@app.function(hide_code=True)
def parabola_figure():
    """Data from a second-degree polynomial with Gaussian noise (σ = 0.5), like Fig. 11 in the
    notes. Left: a straight line. Right: linear regression with the extra feature x²."""
    rng = np.random.default_rng(11)
    x = np.sort(rng.uniform(-3, 3, 30))
    y = 0.5 * x**2 - x + 1 + rng.normal(0, 0.5, 30)
    xs = np.linspace(-3.2, 3.2, 200)
    fig = Figure(figsize=(10.5, 3.8), layout="constrained")
    axes = fig.subplots(1, 2, sharey=True)
    for ax, deg, title, color in ((axes[0], 1, "Én feature x: rett linje", COLORS[7]),
                                  (axes[1], 2, "To features x og x²: parabel", COLORS[2])):
        coef = np.polyfit(x, y, deg)
        err = mse(y, np.polyval(coef, x))
        ax.plot(xs, 0.5 * xs**2 - xs + 1, color=INK_MUTED, linestyle="--", linewidth=1.5, label="sann sammenheng")
        ax.plot(xs, np.polyval(coef, xs), color=color, label=f"modellen (MSE = {err:.2f})".replace(".", ","))
        ax.scatter(x, y, color=COLORS[0], zorder=3, label="data")
        ax.set_title(title)
        ax.set_xlabel("x")
        ax.legend(loc="upper center", fontsize=9)
    axes[0].set_ylabel("y")
    return fig


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 6. Polynomregresjon og feature engineering

    ### 6.1 En rett linje på en bue

    Notatene (s. 23, Fig. 11) lager data fra en parabel og legger til normalfordelt støy med $\sigma=0{,}5$. En rett linje passer dårlig, uansett hvordan gradient descent vrir på den. Det er feil briller.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack([
        parabola_figure(),
        mo.md(r"""
    *Figur 6.* Samme data i begge panelene. Venstre: den beste rette linjen bommer systematisk, for lavt i begge ender og for høyt i midten. Høyre: med den ekstra featuren $x^2$ følger modellen buen, og MSE (uten $\tfrac12$) faller kraftig. Den stiplede kurven er sannheten, som modellen ikke kjenner.
    """),
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 6.2 Trikset: lag en ny feature

    Vi lager en ny kolonne med $x^2$ og gir den til den samme lineære modellen. Der vi før hadde én feature $x$, har vi nå to: $\{x_1,x_2\}=\{x,x^2\}$. Modellen blir (likn. 57)

    $$
    f(x)=\beta_0+\beta_1x+\beta_2x^2 .
    $$

    **Er dette fortsatt lineær regresjon? Ja.** «Lineær» handler om hvordan **parametrene** inngår: hver $\beta_j$ ganges med et tall, og alt legges sammen. At $x^2$ er krum, spiller ingen rolle. For modellen er $x^2$ bare en kolonne med tall, akkurat som alder eller størrelse. Notatene sier det rett ut (s. 23): «Merk at vi fremdeles gjør lineær regresjon, men nå med en generert feature.» Derfor virker gradientene fra del 3 uendret. $\beta_2$ får bare $x^2$ som sin «input».

    Generelt, med grad $M$ (likn. 58):

    $$
    f(x)=\beta_0+\beta_1x+\beta_2x^2+\dots+\beta_Mx^M ,
    $$

    som har $M+1$ parametre. Dette kalles **polynomregresjon** (*polynomial regression*).

    Å lage nye features kalles **feature engineering**. Notatene (s. 23–24) deler det i tre:

    - **Feature selection** (utvelgelse): velge hvilke kolonner som skal være med, som da `Name` ble fjernet fra Titanic (01, del 3.1).
    - **Feature preprocessing** (preprosessering): for eksempel å skalere `Age` til $[0,1]$ (01, del 6).
    - **Feature extraction** (utvinning): lage nye features, som $x^2$ fra $x$, eller $x_1x_2$ fra to features.

    ### 6.3 `PolynomialFeatures`: `fit` på trening, `transform` på test

    scikit-learn lager polynomfeatures for deg. Les koden, den er eksamensrelevant:
    """)
    return


@app.cell
def _():
    from sklearn.preprocessing import PolynomialFeatures

    X_train_demo = np.array([[1.0], [2.0], [3.0]])  # tre treningspunkter, én feature
    X_test_demo = np.array([[4.0]])  # ett testpunkt

    poly = PolynomialFeatures(degree=2)
    X_train_poly = poly.fit_transform(X_train_demo)  # fit + transform på treningsdata
    X_test_poly = poly.transform(X_test_demo)  # bare transform på testdata

    print("kolonner:", poly.get_feature_names_out(["x"]))
    print("trening:\n", X_train_poly)
    print("test:", X_test_poly)

    # Med to features kommer også produktet x1·x2, altså vekselvirkningen fra del 5.2:
    poly2 = PolynomialFeatures(degree=2).fit(np.zeros((1, 2)))
    print("to features:", poly2.get_feature_names_out(["x1", "x2"]))
    return (PolynomialFeatures,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Hva du ser:

    - Første kolonne er bare **enere**. Det er «featuren» til konstantleddet $\beta_0$ ($\beta_0\cdot1=\beta_0$). Så kommer $x$ og $x^2$.
    - Med **to** features og grad 2 får du **seks** kolonner: $1,\;x_1,\;x_2,\;x_1^2,\;x_1x_2,\;x_2^2$. Leddet $x_1x_2$ er nøyaktig **vekselvirkningen** fra del 5.2. Polynomfeatures lar altså en lineær modell se vekselvirkninger.
    - **`fit` på trening, `transform` på test.** Notatene (s. 23): «Det er viktig at vi ikke lager (`.fit`) transformasjonen på testdataene, siden hele analysen skal være uavhengig av testdataene.» Det er samme regel som for skaleren i 01 (del 7).

    **Ærlig fotnote:** for akkurat `PolynomialFeatures` lærer `fit` nesten ingenting, bare hvor mange kolonner det er. Tallene ville blitt like uansett. Men for en skaler lærer `fit` minimum og maksimum, og for PCA (notatbok 09) lærer den retninger. Der gir `fit` på testdata **datalekkasje**. Lær deg vanen én gang, så gjør du det riktig overalt.

    ### 6.4 For enkel, passe og for komplisert

    Hvilken grad skal vi velge? Notatene (s. 24, Fig. 12–13) tilpasser polynomer av grad 1, 3 og 15 til data fra et ukjent polynom. Figuren under gjør det samme med våre egne data: $20$ treningspunkter fra en bølgeformet sammenheng med normalfordelt støy.
    """)
    return


@app.function(hide_code=True)
def fit_figure(degrees=(1, 3, 15)):
    """The same 20 training points fitted with three polynomial degrees. Each title shows the
    training error and the error on 2000 new points (both MSE without ½)."""
    x, y = poly_data(20, seed=0)
    x_new, y_new = new_points()
    xs = np.linspace(-1, 1, 400)
    names = {1: "for enkel", 3: "passe", 15: "for komplisert"}
    fig = Figure(figsize=(11, 3.7), layout="constrained")
    axes = fig.subplots(1, 3, sharey=True)
    for ax, d, color in zip(axes, degrees, (COLORS[7], COLORS[2], COLORS[6])):
        f = poly_fit(x, y, d)
        ax.plot(xs, true_curve(xs), color=INK_MUTED, linestyle="--", linewidth=1.5, label="sann F(x)")
        ax.plot(xs, f(xs), color=color, label=f"grad {d}")
        ax.scatter(x, y, color=COLORS[0], zorder=3, s=30, label="treningsdata")
        ax.set_ylim(-2.2, 2.2)
        ax.set_xlabel("x")
        ax.set_title(f"Grad {d} ({names.get(d, '')})\ntrening {mse(y, f(x)):.3f} · nye data {mse(y_new, f(x_new)):.3f}".replace(".", ","),
                     fontsize=11)
        ax.legend(loc="lower left", fontsize=8)
    axes[0].set_ylabel("y")
    return fig


@app.cell(hide_code=True)
def _():
    mo.vstack([
        fit_figure(),
        mo.md(r"""
    *Figur 7.* Samme $20$ treningspunkter, tre grader. Tallene i titlene er MSE på treningsdataene og på $2000$ **nye** punkter fra samme virkelighet. **Grad 1** bommer systematisk, både på trening og på nye data (undertilpasning). **Grad 3** følger bølgen og gjør det like bra på nye data. **Grad 15** har lavest treningsfeil, men den vrir seg for å treffe støyen, særlig i kantene, og feilen på nye data er mye større (overtilpasning).
    """),
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    **Metafor: tre elever og fjorårets eksamen** (som i 01, del 5.1).

    - **Elev A** lærer én tommelfingerregel: «svaret er alltid C». Hun gjør det dårlig på øvingsoppgavene **og** på eksamen. Det er **undertilpasning** (*underfitting*): modellen er for enkel til å fange mønsteret. Kjennetegn: **høy feil allerede på treningsdata**.
    - **Elev B** forstår faget. Hun gjør det bra på begge.
    - **Elev C** pugger fasiten ord for ord. Hun får alt riktig på øvingsoppgavene, men står fast på nye spørsmål. Det er **overtilpasning** (*overfitting*): modellen tilpasser seg treningsdataene så godt, støyen inkludert, at det går utover hvor godt den virker på nye data (notatene s. 24). Kjennetegn: **lav treningsfeil, mye høyere feil på nye data.**

    Notatene (s. 24) oppsummerer: en mer kompleks modell gir ikke nødvendigvis lavere tap på nye data. Både for lav og for høy kompleksitet er et problem. **Polynomgraden er kompleksitetsknappen** her. I notatbok 06 er det dybden på et tre.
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
            "Ja, den er lineær i parametrene β₀, β₁, β₂, og x² er bare en ekstra feature": r"Riktig. «Lineær» handler om parametrene. Gradientene fra del 3 virker uendret, med $x^2$ som input til $\beta_2$.",
            "Nei, den er ikke lineær fordi kurven er krum": r"Kurven i $x$ er krum, men modellen er lineær i **parametrene**. Notatene: «vi fremdeles gjør lineær regresjon, men nå med en generert feature».",
            "Nei, polynomer krever et nevralt nett": r"Et polynom er bare en lineær modell med ekstra features. Ingen nevralt nett trengs.",
            "Ja, men bare hvis β₂ = 0": r"Med $\beta_2=0$ er det en rett linje, men modellen er lineær i parametrene uansett verdien av $\beta_2$.",
        },
        correct="Ja, den er lineær i parametrene β₀, β₁, β₂, og x² er bare en ekstra feature",
    )
    quiz_6_2 = mc_quiz(
        {
            "poly.fit_transform(X_train), deretter poly.transform(X_test)": r"Riktig. Transformasjonen lages på treningsdata og brukes på testdata, akkurat som skaleren i 01.",
            "poly.fit_transform(X_train) og poly.fit_transform(X_test)": r"Da lages transformasjonen på nytt på testdataene. Notatene sier eksplisitt at vi ikke skal `fit`-e på testdata. Samme feil som i notatenes PCA-kode (s. 52).",
            "poly.fit(X_test), deretter transform på begge": r"Omvendt. Testdataene skal ikke brukes til å lage noen transformasjon.",
            "poly.fit på hele datasettet før splitten, deretter transform på begge": r"For akkurat `PolynomialFeatures` blir tallene like, men vanen gir lekkasje for skalering og PCA. Regelen er: alt som `fit`-es, `fit`-es på treningsdata.",
        },
        correct="poly.fit_transform(X_train), deretter poly.transform(X_test)",
    )
    calc_6_3 = mo.ui.number(label="Antall kolonner =")
    quiz_6_4 = mc_quiz(
        {
            "Overtilpasning: modellen har lært støyen i treningsdataene": r"Lav treningsfeil og mye høyere feil på nye data er kjennetegnet. Eleven som pugget fasiten.",
            "Undertilpasning: modellen er for enkel": r"Undertilpasning gir **høy** treningsfeil. Her er treningsfeilen nesten null.",
            "God generalisering, siden treningsfeilen er nesten null": r"Lav treningsfeil sier ingenting om nye data. Det er testfeilen som avslører modellen.",
            "Datalekkasje fra testdata": r"Lekkasje gir typisk en **for optimistisk** testfeil. Her er testfeilen høy, og ingen testdata ble brukt i treningen.",
        },
        correct="Overtilpasning: modellen har lært støyen i treningsdataene",
    )
    return calc_6_3, quiz_6_1, quiz_6_2, quiz_6_4


@app.cell(hide_code=True)
def _(quiz_6_1):
    quiz_block(r"**Spørsmål 6.1.** Er $f(x)=\beta_0+\beta_1x+\beta_2x^2$ en **lineær** modell?", quiz_6_1)
    return


@app.cell(hide_code=True)
def _(quiz_6_2):
    quiz_block(r"**Spørsmål 6.2.** Du har `poly = PolynomialFeatures(degree=3)`. Hvilken bruk er riktig?", quiz_6_2)
    return


@app.cell(hide_code=True)
def _(calc_6_3):
    calc_block(
        r"**Spørsmål 6.3.** Du bruker `PolynomialFeatures(degree=2)` på data med **to** features, $x_1$ og $x_2$. Hvor mange kolonner får du ut (med kolonnen av enere)?",
        calc_6_3, 6, 0.01,
        r"""
    Alle ledd med grad **høyst 2**:

    - grad 0: $1$
    - grad 1: $x_1,\;x_2$
    - grad 2: $x_1^2,\;x_1x_2,\;x_2^2$

    Til sammen $1+2+3=6$ kolonner. Leddet $x_1x_2$ er vekselvirkningen (del 5.2). Koden i del 6.3 skrev ut nøyaktig disse navnene.
    """,
        hint="Skriv opp alle ledd av grad 0, 1 og 2. Ikke glem produktet x₁x₂.",
    )
    return


@app.cell(hide_code=True)
def _(quiz_6_4):
    quiz_block(r"**Spørsmål 6.4.** I figur 7 har grad 15-modellen nesten null treningsfeil, men mye større feil på nye data enn grad 3. Hva kalles dette?", quiz_6_4)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 7. Trening, validering og test

    ### 7.1 Tre datasett, tre jobber

    Du møtte tre-delingen i 01 (del 5.2). Nå ser vi **hvorfor** vi trenger alle tre (notatene s. 24–25):

    | Del | Hverdagsbilde | Brukes til |
    |---|---|---|
    | **Treningsdata** | øvingsoppgaver | tilpasse modellparametrene ($\beta$-ene), altså det `fit` gjør |
    | **Valideringsdata** | prøveeksamen | følge med på modellen under treningen og velge **hyperparametre** (grad, læringsrate, antall epoker) |
    | **Testdata** | den ekte eksamenen, én gang | rapportere hvor god den **ferdige** modellen er. Ingen justering. |

    **Hvorfor ikke bruke treningsdata til å oppdage overtilpasning?** Fordi treningen nettopp prøver å gjøre modellen god på dem. Grad 15 i figur 7 ser fantastisk ut på treningsdata.

    **Hvorfor ikke bruke testdata til å velge grad?** Fordi da har testdataene vært med på å forme modellen. De er ikke lenger «usette», og tallet du rapporterer blir for optimistisk. Notatene (s. 24): «Om vi bruker testdata for å tilpasse hyperparametre, har vi ikke usette data å teste den endelige modellen på lenger.» Det er som å se eksamen før du tar den.

    Du lager de tre delene ved å kalle `train_test_split` **to ganger** (01, del 5.2).

    ### 7.2 Les treningskurvene

    Under treningen regner vi tapet på **både** trenings- og valideringsdata, for eksempel etter hver epoke. Notatene (s. 25) viser denne løkken med `SGDRegressor` fra sklearn:

    ```python
    model = sklearn.linear_model.SGDRegressor(learning_rate="constant", eta0=0.01)
    train_losses, val_losses = [], []
    for epoch in range(100):
        model.partial_fit(X_train, y_train)          # én epoke med gradient descent
        train_losses.append(mean_squared_error(y_train, model.predict(X_train)))
        val_losses.append(mean_squared_error(y_val, model.predict(X_val)))
    ```

    `partial_fit` tar én runde med gradient descent. Etterpå måler vi tapet på begge datasettene og lagrer det. Plotter vi listene, får vi kurver som dette:
    """)
    return


@app.function(hide_code=True)
def curves_figure(patience=10):
    """Sketch of training and validation loss for three models, like Fig. 14a–c in the notes.
    Panel (a) also marks the best epoch and where early stopping with the given patience stops."""
    t = np.arange(0, 121)
    rng = np.random.default_rng(5)
    wiggle = lambda: rng.normal(0, 0.02, t.size)
    cases = [
        ("(a) Overtilpasning", 0.10 + 2.0 * np.exp(-t / 12) + 0.25 * np.exp(-t / 70),
         0.55 + 2.0 * np.exp(-t / 12) + 0.0035 * t),
        ("(b) Undertilpasning", 1.55 + 0.9 * np.exp(-t / 10), 1.65 + 0.9 * np.exp(-t / 10)),
        ("(c) God tilpasning", 0.30 + 2.0 * np.exp(-t / 14), 0.40 + 2.0 * np.exp(-t / 14)),
    ]
    fig = Figure(figsize=(11, 3.7), layout="constrained")
    axes = fig.subplots(1, 3, sharey=True)
    for ax, (title, train, val) in zip(axes, cases):
        val = val + wiggle()
        train = train + 0.5 * wiggle()
        ax.plot(t, train, color=COLORS[0], label="treningstap")
        ax.plot(t, val, color=COLORS[1], label="valideringstap")
        ax.set_title(title)
        ax.set_xlabel("epoke")
        ax.set_ylim(0, 2.8)
        if title.startswith("(a)"):
            best = int(np.argmin(val[:80]))
            stop = best + patience
            ax.axvline(best, color=COLORS[2], linestyle="--", linewidth=1.5)
            ax.axvline(stop, color=INK_MUTED, linestyle=":", linewidth=1.5)
            ax.text(best - 2, 2.55, "beste\nepoke", ha="right", fontsize=9, color=COLORS[2])
            ax.text(stop + 2, 2.55, f"stopp\n({patience} uten\nforbedring)", ha="left", va="top", fontsize=9, color="#52514e")
    axes[0].set_ylabel("tap (MSE)")
    axes[0].legend(loc="center right", fontsize=9)
    return fig


@app.cell(hide_code=True)
def _():
    mo.vstack([
        curves_figure(),
        mo.md(r"""
    *Figur 8.* Skisse av de tre mønstrene i notatenes Fig. 14a–c (tegnet for å vise formen, ikke målt). **(a)** Treningstapet fortsetter å synke, mens valideringstapet flater ut og så stiger: **overtilpasning**. Den grønne linjen er epoken med lavest valideringstap. Den grå er der early stopping stopper (del 7.3). **(b)** Begge flater ut på et **høyt** nivå: **undertilpasning**. **(c)** Begge synker og flater ut lavt og nær hverandre: modellen har lært det den kan, uten å overtilpasse.
    """),
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Reglene fra notatene (s. 25–26):

    | Kurvene | Diagnose |
    |---|---|
    | Treningstapet synker jevnt, valideringstapet er høyere og flater ut eller stiger | **overtilpasning** |
    | Begge flater ut med **høyt** tap | **undertilpasning**. Det tydeligste tegnet er høyt tap allerede på treningsdata. |
    | Begge synker jevnt og flater ut lavt | modellen lærer og generaliserer |

    ### 7.3 Early stopping

    Hvor mange epoker skal vi trene? Vi trenger ikke bestemme det på forhånd. Vi kan bruke valideringskurven som **stoppsignal** (notatene s. 26):

    > **Early stopping:** stopp treningen når valideringstapet ikke har minket (med mer enn en liten toleranse) i løpet av de siste $n$ epokene.

    Tallet $n$ kalles ofte **patience** (tålmodighet). Vi venter litt, fordi valideringstapet hopper litt opp og ned, og en enkelt dårlig epoke betyr ikke at det er over. Til slutt **beholder** vi parametrene fra den beste epoken, ikke fra den siste. I figur 8a stopper vi ved den grå linjen og går tilbake til den grønne.

    I kode kan det se slik ut:

    ```python
    best_val, best_epoch, patience = float("inf"), 0, 10
    for epoch in range(1000):
        model.partial_fit(X_train, y_train)
        val_loss = mean_squared_error(y_val, model.predict(X_val))
        if val_loss < best_val - tol:          # ble det bedre (mer enn toleransen)?
            best_val, best_epoch = val_loss, epoch
            best_model = copy.deepcopy(model)  # ta vare på den beste modellen
        elif epoch - best_epoch >= patience:   # n epoker uten forbedring
            break
    ```

    Early stopping er et valg av en **hyperparameter** (antall epoker) ved hjelp av valideringsdata. Testdataene er fortsatt urørt. Du møter det igjen i notatbok 07, der nevrale nett trenes i mange epoker.

    **Fra prosjekt 3.** Der plottet du trenings- og held-out-tap for et regresjonsnett. Held-out-tapet var flatt etter epoke 200, mens den ekte feilen (RMSE) fortsatt sank fra $0{,}50$ til $0{,}218$. Du skrev at early stopping på held-out-tapet ville ha **feilet**, fordi mesteparten av tapet var **støy i fasiten** (*label noise*) som ingen modell kan fjerne. Lærdommen: en flat valideringskurve betyr ikke alltid at modellen har sluttet å bli bedre. Når støyen dominerer tapet, kan den skjule små forbedringer. Den støyen får et navn i del 9: $\sigma^2$.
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
            "Valideringsdata": r"Riktig. Valideringsdata er «prøveeksamenen» der du sammenligner innstillinger. Testdata holdes urørt.",
            "Testdata, for de er usett": r"Bruker du testdata til å velge, er de ikke usette lenger, og den rapporterte feilen blir for optimistisk (notatene s. 24).",
            "Treningsdata, for der har vi mest data": r"På treningsdata vinner alltid den mest komplekse modellen (grad 15 i figur 7). Du ville valgt en overtilpasset modell.",
            "Alle tre slått sammen": r"Da finnes det ingen usette data igjen, verken til å velge eller til å teste.",
        },
        correct="Valideringsdata",
    )
    quiz_7_2 = mc_quiz(
        {
            "Overtilpasning fra rundt epoke 40": r"Treningstapet synker, valideringstapet snur. Modellen begynner å lære støy. Early stopping ville stoppet litt etter epoke 40 og beholdt modellen derfra.",
            "Undertilpasning, fordi valideringstapet er høyt": r"Ved undertilpasning er **begge** tapene høye og flate. Her synker treningstapet hele tiden.",
            "For høy læringsrate": r"For høy læringsrate gir et tap som hopper opp og ned eller eksploderer (02, del 5.3), også på treningsdata. Her synker treningstapet jevnt.",
            "Alt er i orden, treningstapet synker jo": r"Det er valideringstapet som sier noe om nye data. Når det stiger, blir modellen dårligere på det som teller.",
        },
        correct="Overtilpasning fra rundt epoke 40",
    )
    calc_7_3 = mo.ui.number(label="Stopper etter epoke")
    return calc_7_3, quiz_7_1, quiz_7_2


@app.cell(hide_code=True)
def _(quiz_7_1):
    quiz_block(r"**Spørsmål 7.1.** Du vil velge polynomgrad ved å sammenligne grad 1 til 15. Hvilke data bruker du til å sammenligne dem?", quiz_7_1)
    return


@app.cell(hide_code=True)
def _(quiz_7_2):
    quiz_block(r"**Spørsmål 7.2.** Treningstapet synker gjennom hele treningen. Valideringstapet synker fram til omtrent epoke 40, og stiger svakt etterpå. Hva ser du?", quiz_7_2)
    return


@app.cell(hide_code=True)
def _(calc_7_3):
    calc_block(
        r"""**Spørsmål 7.3.** Du bruker early stopping med patience $n=3$ og toleranse $0$: treningen stopper når valideringstapet ikke har blitt lavere enn det beste så langt i $3$ epoker på rad. Valideringstapet var:

    | Epoke | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
    |---|---|---|---|---|---|---|---|---|---|---|
    | Tap | 5,0 | 4,1 | 3,6 | 3,4 | 3,5 | 3,45 | 3,6 | 3,7 | 3,9 | 4,0 |

    Etter hvilken epoke stopper treningen?""",
        calc_7_3, 7, 0.01,
        r"""
    Følg det beste tapet så langt:

    - Epoke 1–4: tapet blir lavere hver gang. Beste er $3{,}4$ i epoke **4**.
    - Epoke 5: $3{,}5$, ikke lavere enn $3{,}4$. Én uten forbedring.
    - Epoke 6: $3{,}45$. Lavere enn epoke 5, men **ikke** lavere enn det beste ($3{,}4$). To uten forbedring.
    - Epoke 7: $3{,}6$. Tre uten forbedring, så treningen **stopper etter epoke 7**.

    Modellen du beholder, er den fra epoke **4**. Fellen er epoke 6: tapet gikk ned fra forrige epoke, men det teller ikke, for det slo ikke rekorden.
    """,
        hint="Sammenlign med det beste tapet så langt, ikke med forrige epoke.",
    )
    return


@app.function(hide_code=True)
def cv_figure(k=5):
    """Top: k-fold cross-validation (one row per round) with the test set kept aside.
    Bottom: one bootstrap sample of 10 numbered points (drawn with replacement)."""
    from matplotlib.patches import Rectangle

    fig = Figure(figsize=(10.5, 5.6), layout="constrained")
    ax1, ax2 = fig.subplots(2, 1, height_ratios=[1.35, 1])
    for r in range(k):
        y = k - 1 - r
        for c in range(k):
            is_val = c == r
            ax1.add_patch(Rectangle((c, y + 0.12), 0.96, 0.76, facecolor=COLORS[1] if is_val else COLORS[0],
                                    alpha=0.85 if is_val else 0.35, edgecolor="#fcfcfb"))
            ax1.text(c + 0.48, y + 0.5, "validering" if is_val else "trening", ha="center", va="center", fontsize=9,
                     color="#0b0b0b")
        ax1.add_patch(Rectangle((k + 0.3, y + 0.12), 0.96, 0.76, facecolor="#e1e0d9", edgecolor="#fcfcfb", hatch="//"))
        ax1.text(-0.12, y + 0.5, f"runde {r + 1}", ha="right", va="center", fontsize=10, color="#52514e")
        ax1.text(k + 1.4, y + 0.5, f"→ feil nr. {r + 1}", ha="left", va="center", fontsize=10, color="#52514e")
    ax1.text(k + 0.78, k + 0.05, "test\n(røres ikke)", ha="center", va="bottom", fontsize=9, color="#52514e")
    ax1.set_xlim(-1.1, k + 2.9)
    ax1.set_ylim(-0.1, k + 0.9)
    ax1.axis("off")
    ax1.set_title(f"{k}-fold kryssvalidering: hver del er validering nøyaktig én gang, snittet av {k} feil er estimatet")

    rng = np.random.default_rng(4)
    sample = np.sort(rng.choice(np.arange(1, 11), size=10, replace=True))
    counts = {i: int(np.sum(sample == i)) for i in range(1, 11)}
    for i in range(1, 11):
        ax2.add_patch(Rectangle((i - 1, 1.15), 0.9, 0.7, facecolor=COLORS[0] if counts[i] else "#e1e0d9",
                                alpha=0.35 if counts[i] else 1.0, edgecolor="#fcfcfb"))
        ax2.text(i - 0.55, 1.5, str(i), ha="center", va="center", fontsize=11)
        ax2.text(i - 0.55, 0.7, f"×{counts[i]}" if counts[i] else "ikke\ntrukket", ha="center", va="center", fontsize=9,
                 color="#0b0b0b" if counts[i] else "#52514e")
    ax2.text(-0.2, 1.5, "originalt\ndatasett", ha="right", va="center", fontsize=10, color="#52514e")
    ax2.text(-0.2, 0.7, "antall ganger\ntrukket", ha="right", va="center", fontsize=10, color="#52514e")
    ax2.set_xlim(-2.2, 10.2)
    ax2.set_ylim(-0.1, 2.1)
    ax2.axis("off")
    ax2.set_title("Bootstrap: 10 trekninger med tilbakelegging. Trekning: " + ", ".join(str(s) for s in sample))
    return fig


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 8. Kryssvalidering og bootstrap

    ### 8.1 Problemet med én splitt

    Delingen i trening og validering skjer **tilfeldig**. Er du uheldig, havner de «lette» punktene i valideringssettet, og modellen ser bedre ut enn den er. Med en annen splitt får du et annet tall. Dessuten mister du treningsdata til hver del du setter av, og vi vil gjerne trene på så mye som mulig (notatene s. 26).

    Du så dette selv i **prosjekt 2**: testsettet hadde bare $100$ vikinger, så én feil var et helt prosentpoeng, og resultatet hoppet med splitten.

    Løsningen er **kryssvalidering** (*cross-validation*): gjør splitten **mange ganger** og ta gjennomsnittet.

    ### 8.2 Leave-one-out (LOOCV)

    Den enkleste formen er **leave-one-out cross-validation** (LOOCV, «utelat én»):

    1. Ta ut **ett** punkt. Tren på de andre $n-1$.
    2. Mål feilen på punktet du tok ut.
    3. Gjenta for **hvert** av de $n$ punktene.
    4. Ta gjennomsnittet av de $n$ feilene.

    Alle punktene blir brukt både til trening og til testing, så dette er det beste estimatet vi kan lage (notatene s. 26). Men modellen må tilpasses **$n$ ganger**. Med Tabell 7 er det $40$ treninger, med en million rader en million treninger.

    ### 8.3 k-fold kryssvalidering

    Billigere og mer brukt er **k-fold kryssvalidering** (*k-fold cross-validation*):

    1. Del dataene i $k$ like store deler (*folds*).
    2. I hver runde er én del valideringsdata, og de andre $k-1$ er treningsdata.
    3. Gjør det $k$ ganger, så hver del er validering **nøyaktig én gang**.
    4. Estimatet er gjennomsnittet av de $k$ feilene. Standardavviket (00, del 5.2) viser hvor mye de varierer.

    Modellen tilpasses **$k$ ganger**. Vanlige valg er $k=5$ eller $k=10$. LOOCV er k-fold med $k=n$.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack([
        cv_figure(),
        mo.md(r"""
    *Figur 9.* Øverst: 5-fold kryssvalidering. Hver rad er én runde der modellen trenes på de blå delene og måles på den oransje. Delene overlapper ikke, og hver del er validering én gang. Testsettet (skravert) er satt til side **før** kryssvalideringen og brukes bare helt til slutt. Nederst: en bootstrap-trekning fra ti punkter (del 8.4). Noen punkter er trukket flere ganger, andre ikke i det hele tatt.
    """),
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Her er 5-fold kryssvalidering skrevet ut, slik at du ser hver runde. Vi har $60$ punkter fra den bølgeformede sammenhengen i figur 7 og sammenligner grad 1, 3 og 12. `make_pipeline` setter `PolynomialFeatures` og `LinearRegression` sammen til én modell. Da `fit`-es polynomfeaturene bare på treningsdelen i hver runde.
    """)
    return


@app.cell
def _(PolynomialFeatures):
    from sklearn.linear_model import LinearRegression
    from sklearn.model_selection import KFold
    from sklearn.pipeline import make_pipeline

    x_cv, y_cv = poly_data(n=60, seed=7)  # 60 punkter fra samme virkelighet som figur 7
    X_cv = x_cv.reshape(-1, 1)  # sklearn vil ha en kolonne

    kfold = KFold(n_splits=5, shuffle=True, random_state=0)
    cv_results = {}
    for degree in [1, 3, 12]:
        val_mse = []
        for train_idx, val_idx in kfold.split(X_cv):  # 5 runder
            model = make_pipeline(PolynomialFeatures(degree), LinearRegression())
            model.fit(X_cv[train_idx], y_cv[train_idx])  # tren på 4 deler
            pred = model.predict(X_cv[val_idx])  # mål på den femte
            val_mse.append(np.mean((y_cv[val_idx] - pred) ** 2))
        cv_results[degree] = (np.mean(val_mse), np.std(val_mse))
        print(f"grad {degree:2d}: validerings-MSE = {np.mean(val_mse):.3f} ± {np.std(val_mse):.3f}")
    return (cv_results,)


@app.cell(hide_code=True)
def _(cv_results):
    _best = min(cv_results, key=lambda d: cv_results[d][0])
    mo.md(rf"""
    Kryssvalideringen velger **grad {_best}**: lavest gjennomsnittlig valideringsfeil, ${tex(cv_results[_best][0])}$. Grad 1 bommer systematisk (${tex(cv_results[1][0])}$), og grad 12 har både høyere snitt (${tex(cv_results[12][0])}$) og større **spredning** mellom rundene (± ${tex(cv_results[12][1])}$ mot ± ${tex(cv_results[3][1])}$). Den store spredningen er et tegn på **høy varians**: modellen endrer seg mye med hvilke punkter den får (del 9). Totalt ble modellen tilpasset $3\cdot5=15$ ganger.

    **Fra prosjekt 2.** Der gjorde du det samme med én linje: `cross_val_score(model, X_train, y_train, cv=5)`, og rapporterte snitt ± standardavvik for å velge dybde og splittkriterium. Du la merke til at forskjellen mellom kriteriene var **mindre enn standardavviket**, og derfor ikke en ekte forskjell. Det er riktig måte å lese kryssvalidering på. Og du kjørte den på `X_train`, ikke på testdataene.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 8.4 Bootstrap: trekking med tilbakelegging

    **Bootstrap** (*bootstrapping*) lager nye datasett på en annen måte. Tenk deg en pose med ti nummererte kuler:

    1. Trekk en kule og skriv ned nummeret.
    2. **Legg kulen tilbake** i posen.
    3. Gjenta til du har trukket like mange som det er kuler.

    Fordi kulen legges tilbake, kan samme nummer komme flere ganger, og noen numre kommer aldri. Dette kalles **trekking med tilbakelegging** (*sampling with replacement*). Ofte blir omtrent en tredjedel av punktene ikke trukket.
    """)
    return


@app.cell
def _():
    rng_boot = np.random.default_rng(4)
    data_boot = np.arange(1, 11)  # ti datapunkter, nummerert 1–10
    sample_boot = rng_boot.choice(data_boot, size=10, replace=True)  # med tilbakelegging
    print("bootstrap-trekning:", np.sort(sample_boot))
    print("ikke trukket:      ", sorted(set(data_boot.tolist()) - set(sample_boot.tolist())))
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    **Forskjellen fra kryssvalidering** (eksamen 2024, oppgave 18):

    | | Kryssvalidering | Bootstrap |
    |---|---|---|
    | Hvordan dataene deles | i **ikke-overlappende** deler | **tilfeldig trekking med tilbakelegging** |
    | Kan samme punkt komme to ganger? | nei, hvert punkt er i nøyaktig én del | ja, delsettene kan overlappe og ha duplikater |
    | Typisk bruk i kurset | estimere generaliseringsfeil, velge hyperparametre | lage mange litt ulike treningssett, som i **bagging** og **random forest** |

    Bootstrap kommer tilbake i notatbok 06: random forest trener hvert tre på sin egen bootstrap-trekning.
    """)
    return


@app.cell(hide_code=True)
def _():
    exam_trap(r"""
    **Eksamen 2024, oppgave 18** spurte etter **hovedforskjellen i hvordan data deles opp**. Riktig: kryssvalidering deler i **ikke-overlappende** delsett, bootstrap bruker **trekking med tilbakelegging**, som kan gi overlappende datapunkter. Distraktorene byttet om på overlappende og ikke-overlappende, eller påsto at metodene hører til bestemte modelltyper («bootstrap brukes for trær og skoger») eller datastørrelser («kryssvalidering på store datasett»). Les etter **hvordan dataene deles**.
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
    calc_8_1 = mo.ui.number(label="Antall tilpasninger =")
    calc_8_2 = mo.ui.number(label="Antall tilpasninger =")
    quiz_8_3 = mc_quiz(
        {
            "A, A, C, D, F, F": r"Riktig. Med tilbakelegging kan A og F trekkes to ganger, og B og E kan bli igjen i posen.",
            "Tre ikke-overlappende deler: {A, B}, {C, D} og {E, F}": r"Det er en oppdeling for kryssvalidering (3-fold), ikke en trekning med tilbakelegging.",
            "Fem punkter til trening og ett til test, gjentatt for hvert punkt": r"Det er LOOCV, en form for kryssvalidering.",
            "B, D, F (annethvert punkt)": r"Bootstrap trekker **tilfeldig** og **med tilbakelegging**, og vanligvis like mange punkter som i originalen. Annethvert punkt er verken tilfeldig eller med tilbakelegging.",
        },
        correct="A, A, C, D, F, F",
    )
    return calc_8_1, calc_8_2, quiz_8_3


@app.cell(hide_code=True)
def _(calc_8_1):
    calc_block(
        r"**Spørsmål 8.1.** Du bruker 5-fold kryssvalidering for å sammenligne fire polynomgrader. Hvor mange ganger blir en modell tilpasset (`fit`) under kryssvalideringen?",
        calc_8_1, 20, 0.01,
        r"""
    Hver grad trenger $5$ tilpasninger, én per runde:

    $$4\text{ grader}\cdot5\text{ runder}=20 .$$
    """,
        hint="Én tilpasning per runde, og like mange runder for hver grad.",
    )
    return


@app.cell(hide_code=True)
def _(calc_8_2):
    calc_block(
        r"**Spørsmål 8.2.** Du kjører LOOCV på de $40$ punktene i Tabell 7, for én modell. Hvor mange ganger blir modellen tilpasset?",
        calc_8_2, 40, 0.01,
        r"""
    LOOCV tar ut hvert punkt én gang og trener på resten: $n=40$ tilpasninger, hver på $39$ punkter. Det er k-fold med $k=n$.
    """,
        hint="Hvor mange punkter kan tas ut, ett om gangen?",
    )
    return


@app.cell(hide_code=True)
def _(quiz_8_3):
    quiz_block(r"**Spørsmål 8.3.** Datasettet har seks punkter, A–F. Hvilken av disse kan være en **bootstrap**-trekning?", quiz_8_3)
    return


@app.function(hide_code=True)
def dart_figure():
    """Four dartboards: low/high bias × low/high variance. The bullseye is the true value F(x);
    each dart is the prediction of one model trained on its own training set."""
    from matplotlib.patches import Circle

    rng = np.random.default_rng(8)
    cases = [
        ("Lav bias, lav varians", (0.0, 0.0), 0.12),
        ("Lav bias, høy varians", (0.0, 0.0), 0.38),
        ("Høy bias, lav varians", (0.55, 0.45), 0.12),
        ("Høy bias, høy varians", (0.55, 0.45), 0.38),
    ]
    fig = Figure(figsize=(8.4, 8.0), layout="constrained")
    axes = fig.subplots(2, 2)
    for ax, (title, centre, spread) in zip(axes.flat, cases):
        for r, shade in ((1.2, "#e1e0d9"), (0.85, "#fcfcfb"), (0.5, "#e1e0d9"), (0.18, COLORS[7])):
            ax.add_patch(Circle((0, 0), r, facecolor=shade, edgecolor="#c3c2b7", alpha=0.5 if shade == COLORS[7] else 1.0))
        darts = np.array(centre) + rng.normal(0, spread, (12, 2))
        ax.scatter(darts[:, 0], darts[:, 1], color=COLORS[0], s=36, zorder=4, edgecolor="#fcfcfb", linewidth=0.8)
        ax.scatter([darts[:, 0].mean()], [darts[:, 1].mean()], marker="X", color=COLORS[1], s=120, zorder=5)
        ax.set_xlim(-1.5, 1.5)
        ax.set_ylim(-1.5, 1.5)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(title)
    fig.suptitle("Blinken = sann verdi F(x). Blå prikk = én modells prediksjon. Oransje kryss = gjennomsnittet.", fontsize=11)
    return fig


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 9. Bias–varians: hvorfor modeller bommer

    Nå skal vi forklare **hvorfor** grad 1 og grad 15 i figur 7 gjør det dårlig på nye data. De bommer av to helt ulike grunner.

    ### 9.1 Dartskiven

    Tenk deg at du kunne samle inn et **nytt** treningssett mange ganger fra den samme virkeligheten, og trene en ny modell på hvert av dem. Så ber du alle modellene spå $y$ for det **samme** punktet $x$. Hver spådom er en pil på en dartskive, og blinken er den sanne verdien.

    - **Bias** er hvor langt **midten** av pilene ligger fra blinken. Det er en **systematisk** bom, i samme retning hver gang (notatene s. 27).
    - **Varians** er hvor **spredt** pilene er. Den måler hvor mye modellen endrer seg når treningsdataene endrer seg (s. 27–28).
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack([
        dart_figure(),
        mo.md(r"""
    *Figur 10.* Hver blå prikk er en pil: prediksjonen fra én modell trent på sitt eget treningssett. Det oransje krysset er gjennomsnittet av pilene. **Bias** er avstanden fra krysset til blinken. **Varians** er hvor spredt pilene er rundt krysset. En rett linje på krumme data havner i panelet «Høy bias, lav varians». Et polynom med høy grad havner i «Lav bias, høy varians».
    """),
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Hvor metaforen svikter: i virkeligheten har du bare **ett** treningssett, altså én pil. Du kan ikke se bias og varians direkte. Du ser bare **sporene** av dem i trenings- og valideringsfeilen (del 9.5). I laboratoriet i del 10 kan vi jukse, fordi vi selv bestemmer virkeligheten.

    ### 9.2 Oppsettet i notatene

    Notatene (s. 26–27) bruker disse symbolene:

    - $F(x)$ er den **sanne** funksjonen, som «ingen unntatt universet kjenner til».
    - $\varepsilon$ er **støy** med forventning $0$ og varians $\sigma^2$. Den er **irredusibel** (*irreducible*): ingen modell kan bli kvitt den. Målingen er $y=F(x)+\varepsilon$ (likn. 59).
    - $D$ er **ett** tilfeldig treningssett med $n$ punkter.
    - $f(x;D)$ er modellen vi trener på $D$. «$;D$» minner oss om at modellen avhenger av hvilket treningssett vi fikk.
    - $\mathbb E_D[\dots]$ betyr gjennomsnitt over **mange** treningssett (forventningsverdi, 00 del 5.1). $\mathbb E_D[f(x;D)]$ er altså «gjennomsnittsmodellen», det oransje krysset i figur 10.

    ### 9.3 Bias og varians som formler

    **Bias** (likn. 63–64): hvor langt gjennomsnittsmodellen ligger fra sannheten.

    $$
    \text{Bias}_D\bigl[f(x;D)\bigr]=\mathbb E_D\bigl[f(x;D)\bigr]-F(x).
    $$

    Notatene (s. 27): «feilen som følger av de innebyggede forenklingene i modellen», og «en tendens til å alltid bomme i samme retning». Høy bias betyr at modellen ikke klarer å fange alle sammenhengene. Det henger sammen med **undertilpasning**.

    **Varians** (likn. 65): hvor mye modellene spres rundt sitt eget gjennomsnitt.

    $$
    \text{Var}_D\bigl[f(x;D)\bigr]=\mathbb E_D\Bigl[\bigl(\mathbb E_D[f(x;D)]-f(x;D)\bigr)^2\Bigr].
    $$

    Det er den vanlige variansen fra 00 (del 5.2): gjennomsnittlig kvadrert avstand fra gjennomsnittet. Høy varians betyr at modellen er for følsom for små endringer i treningsdataene og kanskje har lært støy. Det henger sammen med **overtilpasning**. Modeller med mange parametre får ofte helt ulike parameterverdier for hvert treningssett (s. 28).

    ### 9.4 Dekomponeringen

    Den forventede kvadratfeilen på et nytt punkt $x$ kan alltid deles i tre (likn. 62 og 87):

    $$
    \boxed{\mathbb E_D\Bigl[\bigl(y-f(x;D)\bigr)^2\Bigr]=\Bigl(\text{Bias}_D\bigl[f(x;D)\bigr]\Bigr)^2+\text{Var}_D\bigl[f(x;D)\bigr]+\sigma^2}
    $$

    | Ledd | Hva det er | Hvem kan gjøre noe med det? |
    |---|---|---|
    | $\text{Bias}^2$ | systematisk bom fra forenklede antakelser | du, med en mer fleksibel modell eller bedre features |
    | $\text{Varians}$ | hvor mye modellen hopper med treningsdataene | du, med enklere modell, mer data, early stopping eller ensembler |
    | $\sigma^2$ | støyen i selve målingene | **ingen**. Det er gulvet. |

    **Avveiningen** (*bias–variance tradeoff*): en mer kompleks modell får som regel **lavere bias** og **høyere varians**. En enklere modell får det motsatte. Når den ene minker, øker den andre (s. 28). Vi leter etter graden der **summen** er minst. Laboratoriet i del 10 lar deg se det.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.accordion({
        "Utledningen steg for steg (likn. 71–87)": mo.md(r"""
    Målet er å vise likn. 87 for ett fast punkt $x$. Som notatene dropper vi $\tfrac12$ og indeksen $D$, og vi forkorter:

    - $F=F(x)$, den sanne verdien. **Et fast tall.**
    - $f=f(x;D)$, modellens prediksjon. **Tilfeldig**, fordi den avhenger av treningssettet.
    - $\bar f=\mathbb E[f]$, gjennomsnittsmodellen. **Et fast tall.**
    - $\varepsilon$, støyen på det nye punktet. **Tilfeldig**, og **uavhengig** av treningssettet. Støyen på punktet du skal spå, vet ingenting om hvilke treningspunkter du fikk.

    **Regnereglene** vi trenger (likn. 66–70): $\mathbb E[\varepsilon]=0$. Forventningen av en konstant er konstanten. Konstanter kan flyttes ut: $\mathbb E[cX]=c\,\mathbb E[X]$. Forventningen av en sum er summen av forventningene. Og for **uavhengige** $X$ og $Y$ er $\mathbb E[XY]=\mathbb E[X]\,\mathbb E[Y]$.

    ---

    **Steg 1 (likn. 71–72): sett inn $y=F+\varepsilon$.**

    $$\text{MSE}=\mathbb E\bigl[(y-f)^2\bigr]=\mathbb E\bigl[(F+\varepsilon-f)^2\bigr].$$

    **Steg 2 (likn. 73): gang ut kvadratet.** Skriv det som $\bigl((F-f)+\varepsilon\bigr)^2$ og bruk $(a+b)^2=a^2+2ab+b^2$:

    $$\mathbb E\bigl[(F-f)^2\bigr]+2\,\mathbb E\bigl[(F-f)\,\varepsilon\bigr]+\mathbb E\bigl[\varepsilon^2\bigr].$$

    **Steg 3 (likn. 74): det første kryssleddet er null.** $F-f$ avhenger bare av treningssettet, og $\varepsilon$ er uavhengig av det. Derfor er $\mathbb E\bigl[(F-f)\varepsilon\bigr]=\mathbb E[F-f]\cdot\mathbb E[\varepsilon]=\mathbb E[F-f]\cdot0=0$. Med ord: støyen er like ofte positiv som negativ, uansett hva modellen gjør, så i snitt forsvinner produktet. Igjen står

    $$\mathbb E\bigl[(F-f)^2\bigr]+\mathbb E\bigl[\varepsilon^2\bigr].$$

    **Steg 4 (likn. 74): legg til null på en lur måte.** Skriv $F-f=(F-\bar f)+(\bar f-f)$. Vi har bare lagt til og trukket fra $\bar f$. Første del er **avstanden fra sannheten til gjennomsnittsmodellen**, andre del er **avstanden fra gjennomsnittsmodellen til akkurat denne modellen**.

    **Steg 5 (likn. 75–76): kvadrer igjen** med $(a+b)^2=a^2+2ab+b^2$:

    $$\mathbb E\bigl[(F-\bar f)^2\bigr]+\mathbb E\bigl[(\bar f-f)^2\bigr]+2\,\mathbb E\bigl[(F-\bar f)(\bar f-f)\bigr]+\mathbb E\bigl[\varepsilon^2\bigr].$$

    **Steg 6 (likn. 77–80): første ledd er bias².** $F-\bar f$ er et fast tall, og forventningen av et fast tall er tallet selv: $\mathbb E\bigl[(F-\bar f)^2\bigr]=(F-\bar f)^2=\text{Bias}^2$. Fortegnet forsvinner når vi kvadrerer, så det spiller ingen rolle om vi skriver $F-\bar f$ eller $\bar f-F$. Notatene ganger ut kvadratet først og får det samme. (I likn. 77 står en ekstra venstreparentes etter $-2$. Den skal ikke være der.)

    **Steg 7 (likn. 81): andre ledd er variansen.** $\mathbb E\bigl[(\bar f-f)^2\bigr]$ er nøyaktig definisjonen i likn. 65.

    **Steg 8 (likn. 82–85): kryssleddet er null.** Dette er nøkkelsteget. $F-\bar f$ er et fast tall, så det kan flyttes ut av forventningen:

    $$2\,\mathbb E\bigl[(F-\bar f)(\bar f-f)\bigr]=2\,(F-\bar f)\cdot\mathbb E\bigl[\bar f-f\bigr]=2\,(F-\bar f)\cdot\bigl(\bar f-\mathbb E[f]\bigr)=2\,(F-\bar f)\cdot(\bar f-\bar f)=0 .$$

    **Med ord:** modellene spres rundt sitt eget gjennomsnitt. Noen ligger over, noen under, og **i snitt** er avviket fra gjennomsnittet null. Det er selve definisjonen av et gjennomsnitt. Notatene ganger ut alle fire produktene i likn. 83–84 og ser at de kansellerer to og to. Det er den samme regningen, bare lengre.

    **Steg 9 (likn. 86): siste ledd er støyen.** Siden $\mathbb E[\varepsilon]=0$, er $\mathbb E[\varepsilon^2]=\text{Var}[\varepsilon]+(\mathbb E[\varepsilon])^2=\sigma^2+0=\sigma^2$.

    **Resultat (likn. 87):**

    $$\text{MSE}(x)=\text{Bias}^2+\text{Var}+\sigma^2 .$$

    Vi brukte uavhengighet **to** steder. Kryssleddet med $\varepsilon$ (steg 3) forsvinner fordi støyen har snitt null og er uavhengig av modellen. Kryssleddet mellom bias og varians (steg 8) forsvinner fordi avvik fra et gjennomsnitt har snitt null.
    """),
    })
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 9.5 Diagnose: les trenings- og valideringsfeilen

    I praksis har du ett treningssett, og du ser to tall: treningsfeil og valideringsfeil. Slik leser du dem:

    | Treningsfeil | Valideringsfeil | Diagnose | Hva du kan gjøre |
    |---|---|---|---|
    | **høy** | høy, omtrent lik | **undertilpasning**, høy bias | mer fleksibel modell (høyere grad), bedre features |
    | **lav** | **mye** høyere, eller stiger under treningen | **overtilpasning**, høy varians | enklere modell, mer data, early stopping, ensembler (06) |
    | lav | litt høyere | god balanse | behold |

    **Eksempel (eksamen 2025, oppgave 4.3).** Polynomer av ulik grad, trenings- og validerings-MSE:

    | Modell | Grad | Trenings-MSE | Validerings-MSE |
    |---|---|---|---|
    | A | 1 | 34 | 34 |
    | B | 3 | 12 | 14 |
    | C | 12 | 0,02 | 110 |

    - **A:** begge feilene er høye og like. Modellen er for enkel: **undertilpasning**.
    - **B:** begge er lave, med lite gap. Det beste valget.
    - **C:** nesten null på trening, men **høyest** på validering. Det enorme gapet betyr **overtilpasning**. C har pugget fasiten.

    **Eksempel (eksamen 2025, oppgave 4.2).** En regresjonsmodell viser tre tegn:

    1. Treningsfeilen blir svært liten.
    2. Valideringsfeilen slutter å bli bedre, og øker deretter.
    3. Prediksjonene endrer seg merkbart når modellen trenes på en annen tilfeldig splitt.

    Tegn 1 og 2 er figur 8a: overtilpasning. Tegn 3 er **definisjonen av varians**: modellen endrer seg med treningsdataene. Diagnosen er **høy varians**.
    """)
    return


@app.cell(hide_code=True)
def _():
    exam_trap(r"""
    **Lav treningsfeil + høy (eller økende) valideringsfeil = høy varians = overtilpasning.** Begge høye = høy bias = undertilpasning. Bytt aldri om på dem. Og husk fra notatbok 06: **bagging og random forest reduserer varians, ikke bias.** Gjennomsnittet av mange urolige modeller blir roligere, men gjennomsnittet av mange modeller som alle bommer i samme retning, bommer fortsatt.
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
            "Høy bias, lav varians": r"Linjene ligner hverandre (lav varians), men de bommer på samme måte hver gang (høy bias). Rette-linje-briller på krumme data.",
            "Lav bias, høy varians": r"Høy varians betyr at modellene er **ulike** fra treningssett til treningssett. Her er de nesten like.",
            "Høy bias og høy varians": r"Linjene ligner nesten helt på hverandre, så variansen er lav.",
            "Lav bias og lav varians": r"De bommer alle på toppen av kurven, og det er nettopp systematisk bom: høy bias.",
        },
        correct="Høy bias, lav varians",
    )
    quiz_9_2 = mc_quiz(
        {
            "Lav bias, høy varians": r"Gjennomsnittet treffer (lav bias), men hver enkelt modell hopper mye (høy varians). Typisk for et polynom med høy grad.",
            "Høy bias, lav varians": r"Høy bias ville gitt et gjennomsnitt som ligger **unna** sannheten. Her ligger det nær.",
            "Lav bias, lav varians": r"Prediksjonene er svært ulike fra treningssett til treningssett, og det er høy varians.",
            "Det sier ingenting, bias og varians kan bare måles på testdata": r"Bias og varians er definert over **mange treningssett** (likn. 63–65). Beskrivelsen er nettopp et slikt eksperiment.",
        },
        correct="Lav bias, høy varians",
    )
    quiz_9_3 = mc_quiz(
        {
            "σ², støyen i selve målingene": r"Riktig. Den irredusible støyen er der uansett modell. Den er gulvet for forventet feil.",
            "Bias²": r"Bias kan reduseres med en mer fleksibel modell eller bedre features.",
            "Variansen": r"Varians kan reduseres med mer data, enklere modell eller ensembler.",
            "Ingen av dem, med nok data går alt mot null": r"Mer data kan senke variansen, men støyen i målingene forsvinner aldri. Fasiten selv er støyete (som i prosjekt 3).",
        },
        correct="σ², støyen i selve målingene",
    )
    quiz_9_4 = mc_quiz(
        {
            "F − f̄ er et fast tall, og modellene avviker i snitt null fra sitt eget gjennomsnitt": r"Riktig. $\mathbb E[\bar f-f]=\bar f-\bar f=0$, og da blir hele produktet null.",
            "Fordi støyen ε har forventning null": r"Det var grunnen til at det **første** kryssleddet, med $\varepsilon$, forsvant (steg 3). Dette leddet inneholder ingen $\varepsilon$.",
            "Fordi bias og varians alltid er like store": r"Bias og varians kan være helt ulike. Kryssleddet forsvinner uansett størrelsen.",
            "Fordi vi droppet faktoren ½": r"$\tfrac12$ er bare en skalering og påvirker ikke om et ledd er null.",
        },
        correct="F − f̄ er et fast tall, og modellene avviker i snitt null fra sitt eget gjennomsnitt",
    )
    calc_9_5 = mo.ui.number(label="Varians =")
    quiz_9_6 = mc_quiz(
        {
            "Samle inn flere treningsdata eller bruke en enklere modell": r"Gapet tyder på høy varians. Flere data og en enklere modell gjør begge modellen mindre følsom for akkurat dette treningssettet.",
            "Bruke en mer kompleks modell": r"Det øker variansen og gjør gapet større. Mer kompleksitet hjelper mot **høy bias**.",
            "Trene flere epoker": r"Flere epoker lar modellen tilpasse seg treningsdataene enda bedre, og det gjør overtilpasningen verre. Early stopping gjør det motsatte.",
            "Velge modell ut fra testfeilen i stedet": r"Da bruker du testdataene til justering, og den rapporterte feilen blir for optimistisk. Det løser ikke problemet.",
        },
        correct="Samle inn flere treningsdata eller bruke en enklere modell",
    )
    return calc_9_5, quiz_9_1, quiz_9_2, quiz_9_3, quiz_9_4, quiz_9_6


@app.cell(hide_code=True)
def _(quiz_9_1):
    quiz_block(r"**Spørsmål 9.1.** Du trener en rett linje på $50$ ulike treningssett fra en kraftig krum sammenheng. Linjene ligner nesten helt på hverandre, men alle bommer på toppen av kurven på samme måte. Hva beskriver dette?", quiz_9_1)
    return


@app.cell(hide_code=True)
def _(quiz_9_2):
    quiz_block(r"**Spørsmål 9.2.** En modell gir svært ulike prediksjoner for den samme $x$, avhengig av hvilket treningssett den fikk. Men **gjennomsnittet** av prediksjonene ligger nær den sanne verdien. Hva beskriver dette?", quiz_9_2)
    return


@app.cell(hide_code=True)
def _(quiz_9_3):
    quiz_block(r"**Spørsmål 9.3.** Hvilken del av den forventede feilen kan **ingen** modell fjerne, uansett hvor mye data du har?", quiz_9_3)
    return


@app.cell(hide_code=True)
def _(quiz_9_4):
    quiz_block(r"**Spørsmål 9.4.** I utledningen forsvinner kryssleddet $2\,\mathbb E\bigl[(F-\bar f)(\bar f-f)\bigr]$. Hvorfor?", quiz_9_4)
    return


@app.cell(hide_code=True)
def _(calc_9_5):
    calc_block(
        r"**Spørsmål 9.5.** For en modell i et punkt $x$ er den forventede kvadratfeilen $1{,}2$. Støyen har varians $\sigma^2=0{,}25$, og $\text{Bias}^2=0{,}15$. Hvor stor er variansen?",
        calc_9_5, 0.8, 0.001,
        r"""
    $$\text{Feil}=\text{Bias}^2+\text{Var}+\sigma^2\quad\Rightarrow\quad\text{Var}=1{,}2-0{,}15-0{,}25=0{,}8 .$$

    Variansen er den største delen. Modellen er for følsom for treningsdataene, så en enklere modell eller mer data er det naturlige neste steget.
    """,
        hint="Feil = Bias² + Var + σ². Løs for Var.",
    )
    return


@app.cell(hide_code=True)
def _(quiz_9_6):
    quiz_block(r"**Spørsmål 9.6.** Treningsfeilen er $0{,}05$ og valideringsfeilen er $3{,}1$. Hvilket tiltak hjelper mest sannsynlig?", quiz_9_6)
    return


@app.function(hide_code=True)
def lab_runs(max_degree=12, n=20, sd=0.3, n_sets=400, n_show=30):
    """Precompute everything the lab shows, for every degree (runs once, well under a second).
    single: the one training set from figure 7: fitted curve, training MSE and test MSE on the
        2000 new points. many: n_sets independent training sets from the same reality:
        n_show curves to draw, the mean curve, and bias², variance and the measured test error
        (fresh noisy y at every grid x), all averaged over x in [−1, 1]. MSE without ½."""
    xg = np.linspace(-1, 1, 201)
    Fg = true_curve(xg)
    x1, y1 = poly_data(n, seed=0, sd=sd)
    x_test, y_test = new_points(sd=sd)
    sets = [poly_data(n, seed=1000 + k, sd=sd) for k in range(n_sets)]
    y_fresh = Fg + np.random.default_rng(42).normal(0, sd, (n_sets, xg.size))
    degrees = list(range(1, max_degree + 1))
    out = {"xg": xg, "F": Fg, "x1": x1, "y1": y1, "sd": sd, "n": n, "n_sets": n_sets,
           "degrees": degrees, "single": {}, "many": {}}
    for d in degrees:
        f1 = poly_fit(x1, y1, d)
        out["single"][d] = {"curve": f1(xg), "train": mse(y1, f1(x1)), "test": mse(y_test, f1(x_test))}
        P = np.empty((n_sets, xg.size))
        train = np.empty(n_sets)
        for k, (xs, ys) in enumerate(sets):
            f = poly_fit(xs, ys, d)
            P[k] = f(xg)
            train[k] = mse(ys, f(xs))
        mean_f = P.mean(axis=0)
        bias2 = float(np.mean((mean_f - Fg) ** 2))
        var = float(np.mean(P.var(axis=0)))
        out["many"][d] = {"curves": P[:n_show], "mean": mean_f, "bias2": bias2, "var": var,
                          "total": bias2 + var + sd**2, "train": float(train.mean()), "test": mse(y_fresh, P)}
    out["best"] = min(degrees, key=lambda d: out["many"][d]["total"])
    return out


@app.function(hide_code=True)
def lab_figure(lab, degree, many):
    """Left: the fitted curve(s) for the chosen degree. Right: errors against degree (log axis).
    many=False: one training set, training and test error. many=True: many training sets,
    the error split into bias², variance and noise."""
    xg, degs = lab["xg"], lab["degrees"]
    fig = Figure(figsize=(11, 4.3), layout="constrained")
    ax1, ax2 = fig.subplots(1, 2, width_ratios=[1.1, 1])
    if many:
        m = lab["many"][degree]
        for k, curve in enumerate(m["curves"]):
            ax1.plot(xg, curve, color=COLORS[0], alpha=0.25, linewidth=1,
                     label=f"{len(m['curves'])} av {lab['n_sets']} modeller" if k == 0 else None)
        ax1.plot(xg, m["mean"], color=COLORS[1], linewidth=2.5, label="gjennomsnittsmodellen")
        ax1.plot(xg, lab["F"], color="#0b0b0b", linestyle="--", linewidth=1.5, label="sann F(x)")
        ax1.set_title(f"Grad {degree}: én modell per treningssett")
        many_stats = [lab["many"][d] for d in degs]
        ax2.plot(degs, [s["bias2"] for s in many_stats], "-o", color=COLORS[0], markersize=4, label="bias²")
        ax2.plot(degs, [s["var"] for s in many_stats], "-o", color=COLORS[1], markersize=4, label="varians")
        ax2.axhline(lab["sd"] ** 2, color=INK_MUTED, linestyle="--", linewidth=1.5, label="σ² (støy)")
        ax2.plot(degs, [s["total"] for s in many_stats], color=COLORS[7], linewidth=2.5, label="bias² + varians + σ²")
        ax2.plot(degs, [s["test"] for s in many_stats], "o", color="#0b0b0b", markerfacecolor="none",
                 markersize=7, label="målt testfeil")
        ax2.set_title("Forventet testfeil, delt i tre")
        ax2.set_ylim(1e-5, max(s["total"] for s in many_stats) * 3)
        ax2.legend(loc="upper center", fontsize=8)
    else:
        s1 = lab["single"][degree]
        ax1.scatter(lab["x1"], lab["y1"], color=COLORS[0], zorder=3, s=30, label=f"treningsdata ({lab['n']} punkter)")
        ax1.plot(xg, lab["F"], color="#0b0b0b", linestyle="--", linewidth=1.5, label="sann F(x)")
        ax1.plot(xg, s1["curve"], color=COLORS[1], label=f"modellen, grad {degree}")
        ax1.set_title(f"Grad {degree}: ett treningssett")
        ax2.plot(degs, [lab["single"][d]["train"] for d in degs], "-o", color=COLORS[0], markersize=4, label="treningsfeil")
        ax2.plot(degs, [lab["single"][d]["test"] for d in degs], "-o", color=COLORS[1], markersize=4,
                 label="testfeil (2000 nye punkter)")
        ax2.set_title("Trenings- og testfeil for dette treningssettet")
        ax2.legend(loc="lower left", fontsize=8)
    ax1.set_ylim(-2.5, 2.5)
    ax1.set_xlabel("x")
    ax1.set_ylabel("y")
    ax1.legend(loc="lower left", fontsize=8)
    ax2.set_yscale("log")
    ax2.axvline(degree, color=COLORS[2], linewidth=6, alpha=0.25)
    ax2.set_xticks(degs)
    ax2.set_xlabel("polynomgrad")
    ax2.set_ylabel("MSE (logaritmisk akse)")
    return fig


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 10. Laboratoriet: polynomgrad, overtilpasning og bias–varians

    Her samler vi alt i én figur, slik notatene foreslår. Virkeligheten er den bølgeformede sammenhengen fra figur 7, med normalfordelt støy ($\sigma=0{,}3$, så $\sigma^2=0{,}09$). Hvert treningssett har $20$ punkter. Feilene er MSE **uten** $\tfrac12$, som i sklearn og på eksamen 2025.

    - **Polynomgrad** er kompleksitetsknappen, fra $1$ til $12$ (som modell C på eksamen 2025, oppgave 4.3).
    - **Av:** du ser **ett** treningssett, slik du har det i virkeligheten, med treningsfeil og testfeil for alle grader.
    - **På («trekk mange treningssett»):** vi trekker $400$ treningssett fra den samme virkeligheten og trener én modell på hvert. Det er dartskiven fra del 9.1. Da kan vi måle bias², varians og støy hver for seg, og se at de summerer til testfeilen.
    """)
    return


@app.cell(hide_code=True)
def _():
    lab = lab_runs()  # alle grader og alle treningssett, regnet ut én gang
    return (lab,)


@app.cell(hide_code=True)
def _():
    lab_degree = mo.ui.slider(1, 12, step=1, value=3, label="**Polynomgrad**", show_value=True)
    lab_many = mo.ui.switch(value=False, label="**Trekk mange treningssett**")
    return lab_degree, lab_many


@app.cell(hide_code=True)
def _(lab, lab_degree, lab_many):
    _d = lab_degree.value
    _s = lab["single"][_d]
    _m = lab["many"][_d]
    _best_total = lab["many"][lab["best"]]["total"]
    if lab_many.value:
        _table = mo.md(rf"""
    | Del (grad {_d}) | Verdi |
    |---|---|
    | Bias² | ${tex(_m['bias2'], 4)}$ |
    | Varians | ${tex(_m['var'], 4)}$ |
    | Støy $\sigma^2$ | ${tex(lab['sd'] ** 2, 4)}$ |
    | **Sum** | **${tex(_m['total'], 4)}$** |
    | Målt testfeil, snitt over {lab['n_sets']} sett | ${tex(_m['test'], 4)}$ |
    | Treningsfeil, snitt | ${tex(_m['train'], 4)}$ |
    """)
    else:
        _table = mo.md(rf"""
    | Ett treningssett, grad {_d} | Verdi |
    |---|---|
    | Treningsfeil | ${tex(_s['train'], 4)}$ |
    | Testfeil | ${tex(_s['test'], 4)}$ |
    | Gap (test − trening) | ${tex(_s['test'] - _s['train'], 4)}$ |
    """)
    if _m["bias2"] > _m["var"] and _m["bias2"] > 0.02:
        _verdict = mo.callout(mo.md(
            "**Undertilpasning (høy bias).** Modellen er for stiv til å følge bølgen. Den bommer på samme måte for alle treningssett, "
            "og treningsfeilen er høy. Prøv en høyere grad."), kind="warn")
    elif _m["total"] > 1.5 * _best_total:
        _verdict = mo.callout(mo.md(
            "**Overtilpasning (høy varians).** Modellen er så fleksibel at den følger støyen. Treningsfeilen er lav, men modellen endrer seg "
            "mye fra treningssett til treningssett, og testfeilen vokser. Prøv en lavere grad."), kind="danger")
    else:
        _verdict = mo.callout(mo.md(
            f"**Nær den beste balansen.** Bias² er liten, og variansen har ikke vokst seg stor ennå. Lavest forventet testfeil har grad {lab['best']}."),
            kind="success")
    mo.vstack([
        mo.hstack([mo.vstack([lab_degree, lab_many, _verdict], gap=1), _table], justify="start", gap=2, widths=[1.2, 1]),
        lab_figure(lab, _d, lab_many.value),
        mo.md(r"""
    *Figur 11.* **Av:** venstre viser treningspunktene, sannheten (stiplet) og modellen. Høyre viser trenings- og testfeil for alle grader, med valgt grad markert i grønt. **På:** venstre viser $30$ av de $400$ modellene (blå), gjennomsnittsmodellen (oransje) og sannheten. Avstanden mellom oransje og stiplet er **bias**, spredningen av de blå er **varians**. Høyre deler den forventede testfeilen i bias², varians og støy. De åpne sirklene er testfeilen målt direkte, og de ligger på den røde summen.
    """),
    ])
    return


@app.cell(hide_code=True)
def _(lab):
    _m, _s = lab["many"], lab["single"]
    _b = lab["best"]
    _single_best = min(lab["degrees"], key=lambda d: _s[d]["test"])
    mo.vstack([
        mo.md(r"""
    **Prøv dette:**

    1. Bryteren **av**. Dra graden fra $1$ til $12$ og følg treningsfeilen. Går den noen gang opp?
    2. Følg testfeilen på samme måte. Hvor er den lavest, og hva skjer etterpå?
    3. Slå bryteren **på**. Sett graden til $1$. Ligner de blå kurvene på hverandre? Treffer gjennomsnittet sannheten?
    4. Dra graden opp til $12$. Hva skjer med de blå kurvene, og med gjennomsnittet?
    5. Se på høyre panel. Hvilken del av feilen dominerer ved lav grad, og hvilken ved høy?
    6. Sammenlign den røde summen med de åpne sirklene. Stemmer dekomponeringen?
    """),
        mo.accordion({"Hva du bør se": mo.md(rf"""
    1. Treningsfeilen **synker hele veien**, fra ${tex(_s[1]['train'], 3)}$ ved grad 1 til ${tex(_s[12]['train'], 3)}$ ved grad 12. Et mer fleksibelt polynom kan alltid treffe treningspunktene minst like godt. Derfor kan du aldri velge grad ut fra treningsfeilen.
    2. Testfeilen er lavest ved grad {_single_best} (${tex(_s[_single_best]['test'], 3)}$) og stiger kraftig mot høye grader (${tex(_s[12]['test'], 3)}$ ved grad 12). Det er U-formen: undertilpasning til venstre, overtilpasning til høyre.
    3. Ved grad 1 er linjene nesten like (varians ${tex(_m[1]['var'], 3)}$), men gjennomsnittet bommer på bølgen (bias² ${tex(_m[1]['bias2'], 3)}$). **Høy bias, lav varians.**
    4. Ved grad 12 spriker kurvene vilt, særlig i kantene der det er få punkter (varians ${tex(_m[12]['var'], 2)}$). Gjennomsnittsmodellen ligger likevel nær sannheten (bias² ${tex(_m[12]['bias2'], 3)}$). **Lav bias, høy varians.**
    5. Bias² dominerer til venstre og faller raskt. Variansen vokser jevnt mot høyre. Summen er lavest ved grad {_b} (${tex(_m[_b]['total'], 3)}$), litt over gulvet $\sigma^2=0{{,}}09$. Det er avveiningen mellom bias og varians. (At bias² kryper litt opp igjen ved de høyeste gradene, skyldes mest at $400$ treningssett ikke er nok til å finne gjennomsnittsmodellen helt nøyaktig når modellene spriker så mye.)
    6. Ja. For eksempel ved grad {_b}: ${tex(_m[_b]['bias2'], 4)}+{tex(_m[_b]['var'], 4)}+0{{,}}09={tex(_m[_b]['total'], 4)}$, og målt testfeil er ${tex(_m[_b]['test'], 4)}$. Den lille forskjellen kommer bare av at støyen er trukket tilfeldig.
    """)}),
    ])
    return


@app.cell(hide_code=True)
def _():
    quiz_10_1 = mc_quiz(
        {
            "Bias² synker mot nesten null, og variansen stiger": r"Det er avveiningen. Mer fleksibilitet gjør at gjennomsnittsmodellen treffer bedre, men hver enkelt modell blir mer urolig.",
            "Begge synker": r"Se på den oransje kurven i høyre panel: variansen vokser med graden.",
            "Bias² stiger og variansen synker": r"Omvendt. Grad 1 har størst bias og minst varians.",
            "Begge er omtrent konstante, det er bare støyen som endrer seg": r"Støyen $\sigma^2$ er den eneste som er konstant (grå stiplet linje). Den avhenger ikke av modellen.",
        },
        correct="Bias² synker mot nesten null, og variansen stiger",
    )
    return (quiz_10_1,)


@app.cell(hide_code=True)
def _(lab):
    _b = lab["best"]
    _opts = {
        "Grad 1": r"Grad 1 har lav varians, men bias² er stor. Linjen kan ikke følge bølgen.",
        "Grad 3–5": rf"Riktig. Lavest sum er ved grad {_b}. Der er bias² nesten borte, og variansen har ikke rukket å vokse.",
        "Grad 8–9": r"Her har variansen begynt å vokse, og summen er høyere enn ved grad 3–5.",
        "Grad 12": r"Grad 12 har lavest **treningsfeil**, men den høyeste variansen og den høyeste testfeilen.",
    }
    assert 3 <= _b <= 5, "laboratoriets beste grad har flyttet seg; oppdater alternativene"
    _correct = "Grad 3–5"
    quiz_10_2 = mc_quiz(_opts, correct=_correct)
    return (quiz_10_2,)


@app.cell(hide_code=True)
def _(quiz_10_1):
    quiz_block(r"**Spørsmål 10.1.** Slå på «Trekk mange treningssett» og dra graden fra $1$ til $12$. Hva skjer med bias² og variansen?", quiz_10_1)
    return


@app.cell(hide_code=True)
def _(quiz_10_2):
    quiz_block(r"**Spørsmål 10.2.** Hvilken grad gir lavest **forventet testfeil** (den røde summen) i laboratoriet?", quiz_10_2)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Eksamenstrening

    Her er **alle** eksamensspørsmålene om dette temaet fra 2024 og 2025, med de ekte svaralternativene, og noen nye i samme stil. Svar som på eksamen: les alle alternativene før du velger, og se etter ord som «alltid», «garanterer» og «kun».

    **Strategitips** (Emnekart §17): i 2025 ga riktig svar $+2{,}5$ og feil svar $-0{,}83$. Blind gjetting lønner seg da ikke i snitt. Men kan du stryke ett alternativ med sikkerhet, lønner det seg å svare. På dette temaet kan du nesten alltid stryke noe: lær deg tabellen i del 9.5.
    """)
    return


@app.cell(hide_code=True)
def _():
    exam_1 = mc_quiz(
        {
            "Modellen antar at det ikke er vekselvirkninger mellom features.": r"Effekten av $x_1$ er alltid $w_1$, uansett verdien av $x_2$ og $x_3$ (del 5.2).",
            "Modellen antar at den har høy bias.": r"En lineær modell **får** ofte høy bias på krumme data, men det er en mulig følge, ikke en antakelse om dataene. Den vanligste fellen på dette spørsmålet.",
            "Modellen antar at den vil undertilpasse treningsdataene.": r"Undertilpasning er et mulig **resultat**, ikke en antakelse. På data som faktisk er lineære, undertilpasser modellen ikke.",
            "Modellen antar at effekten av hver inputvariabel er avhengig av andre inputvariabler.": r"Det er nøyaktig det motsatte. «Avhengig av andre» er en vekselvirkning, og den kan modellen ikke uttrykke uten et ledd som $x_1x_2$.",
        },
        correct="Modellen antar at det ikke er vekselvirkninger mellom features.",
    )
    exam_2 = mc_quiz(
        {
            "Et resultat av vilkårlige prosesser som kan oppstå i treningsfasen og fører til bias i den resulterende modellen.": r"Induktiv bias er ikke tilfeldig. Den er **bevisst bygget inn** i modelltypen, som «sammenhengen er lineær».",
            "En fellesbetegnelse for over- og undertilpasningen en gitt modell gjør.": r"Over- og undertilpasning er **følger** man kan måle. Induktiv bias er antakelsene som ligger bak.",
            "Antakelsene en modell gjør for å generalisere fra treningsdata til usette data.": r"Riktig, definisjonen fra del 5.1. Uten antakelser kan ingen modell si noe om nye punkter (figur 4).",
            "En egenskap ved treningsdataene som gir en modell vi tilpasser til dataene en spesifikk type bias.": r"Induktiv bias er en egenskap ved **modellen**, ikke ved dataene. Skjeve data er et annet problem.",
        },
        correct="Antakelsene en modell gjør for å generalisere fra treningsdata til usette data.",
    )
    exam_3 = mc_quiz(
        {
            "Kryssvalidering kan brukes for alle typer modeller, mens boostrapping brukes for beslutningstrær og skoger.": r"Begge kan brukes med alle modelltyper. Bootstrap er kjent fra random forest, men spørsmålet gjelder **hvordan dataene deles**.",
            "Kryssvalidering brukes på store datasett, mens bootstrapping er basert på tilfeldig sampling med tilbakelegging, og derfor brukes på små datasett.": r"Halvt riktig: bootstrap trekker med tilbakelegging. Men påstanden om datastørrelse er ikke hovedforskjellen, og «derfor» henger ikke på greip. Det nesten riktige alternativet er en klassisk felle.",
            "Kryssvalidering bruker kun treningsdata, mens bootstrapping bruker kun testdata.": r"Ingen av metodene er bundet til testdata. Testdata skal uansett bare brukes helt til slutt.",
            "Kryssvalidering deler datasettet i ikke-overlappende delsett, mens bootstrapping bruker tilfeldig sampling med tilbakelegging, som kan inkludere overlappende datapunkter.": r"Riktig. Figur 9: i k-fold er hvert punkt validering nøyaktig én gang, i bootstrap kan samme punkt trekkes flere ganger.",
            "Kryssvalidering deler datasettet i overlappende delsett, mens bootstrapping deler i ikke-overlappende delsett.": r"Byttet om. Det er bootstrap som kan gi overlapp (trekking med tilbakelegging).",
        },
        correct="Kryssvalidering deler datasettet i ikke-overlappende delsett, mens bootstrapping bruker tilfeldig sampling med tilbakelegging, som kan inkludere overlappende datapunkter.",
    )
    return exam_1, exam_2, exam_3


@app.cell(hide_code=True)
def _(exam_1):
    quiz_block(r"**E1.** *(Eksamen 2024, oppgave 1)* Hvilken antakelse gjør en lineær modell på formen $y=w_1x_1+w_2x_2+w_3x_3+b$ om dataene den modellerer?", exam_1)
    return


@app.cell(hide_code=True)
def _(exam_2):
    quiz_block(r"**E2.** *(Eksamen 2024, oppgave 3)* Hva er induktivt bias?", exam_2)
    return


@app.cell(hide_code=True)
def _(exam_3):
    quiz_block(r"**E3.** *(Eksamen 2024, oppgave 18)* Hva er hovedforskjellen i hvordan data deles opp mellom kryssvalidering og bootstrapping?", exam_3)
    return


@app.cell(hide_code=True)
def _():
    exam_4 = mc_quiz(
        {
            "Fordi det å minimere MSE tilsvarer å maksimere likelihood under Gaussisk støy": r"Riktig. Normalfordelingen faller som $e^{-(y-f)^2/(2\sigma^2)}$, og $-\ln$ av likelihood gir summen av kvadratfeil (del 4.2).",
            "Fordi MSE gjør at man slipper å beregne deriverte": r"Vi deriverer MSE hele tiden for gradient descent (del 3). $\tfrac12$ er der nettopp for at derivasjonen skal bli pen.",
            "Fordi MSE alltid gir sparse parameterverdier (dvs mange verdier blir 0)": r"MSE har ingen slik egenskap. «Alltid» er et faresignal.",
            "Fordi MSE garanterer at outliers har liten innflytelse": r"Stikk motsatt. Kvadratet gjør store feil svært dyre, så uteliggere drar i linjen (del 2.4 og 4.2).",
        },
        correct="Fordi det å minimere MSE tilsvarer å maksimere likelihood under Gaussisk støy",
    )
    exam_5 = mc_quiz(
        {
            "Lav varians, fordi modellen er stabil på tvers av ulike treningssett": r"Teksten sier at prediksjonene **endrer seg merkbart** med splitten. Det er det motsatte av stabil.",
            "Høy bias, fordi modellen er systematisk forskjøvet bort fra de sanne verdiene": r"Høy bias gir høy **treningsfeil**. Her blir treningsfeilen svært liten.",
            "Høy varians, fordi modellen overtilpasser seg treningsdataene og dermed generaliserer dårlig": r"Riktig. Liten treningsfeil, økende valideringsfeil og prediksjoner som hopper med splitten er de tre tegnene på høy varians (del 9.5).",
            "Undertilpasning, fordi både trenings- og valideringsfeil forblir høye": r"Treningsfeilen er svært **liten**, så det er ikke undertilpasning.",
        },
        correct="Høy varians, fordi modellen overtilpasser seg treningsdataene og dermed generaliserer dårlig",
    )
    exam_6 = mc_quiz(
        {
            "Modell B": r"B har lite gap mellom trening ($12$) og validering ($14$). Det er den beste modellen, ikke en overtilpasset en.",
            "Ingen": r"Se på C: $0{,}02$ på trening og $110$ på validering. Et så stort gap er overtilpasning.",
            "Modell A": r"A har høy feil på **både** trening og validering. Det er **under**tilpasning.",
            "Modell C": r"Riktig. Nesten null treningsfeil og den klart høyeste valideringsfeilen: C har pugget treningsdataene.",
        },
        correct="Modell C",
    )
    exam_7 = mc_quiz(
        {
            "Modell A": r"Riktig. $34$ på både trening og validering: modellen klarer ikke engang å tilpasse seg treningsdataene. Grad 1 er for stiv.",
            "Modell B": r"B har lav feil og lite gap. Det er balansen vi leter etter.",
            "Modell C": r"C har den **laveste** treningsfeilen. Den overtilpasser.",
            "Ingen": r"Høy treningsfeil er det tydeligste tegnet på undertilpasning (notatene s. 25), og A har det.",
        },
        correct="Modell A",
    )
    return exam_4, exam_5, exam_6, exam_7


@app.cell(hide_code=True)
def _(exam_4):
    quiz_block(r"**E4.** *(Eksamen 2025, oppgave 4.1)* Lineær regresjon trenes ofte ved å minimere mean squared error (MSE). Hvorfor er MSE et naturlig valg under standardantakelsene for lineær regresjon?", exam_4)
    return


@app.cell(hide_code=True)
def _(exam_5):
    quiz_block(r"""**E5.** *(Eksamen 2025, oppgave 4.2)* En regresjonsmodell trenes og evalueres på et treningssett og et separat valideringssett. Følgende oppførsel observeres:

    - Treningsfeilen blir svært liten.
    - Valideringsfeilen slutter å forbedre seg og øker deretter.
    - Modellens prediksjoner endrer seg merkbart når den trenes på en annen tilfeldig datasplitt.

    Hva indikerer denne oppførselen i henhold til definisjonene av bias og varians?""", exam_5)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    **E6–E7** gjelder eksamen 2025, oppgave 4.3. Et regresjonsproblem modelleres med polynomer av ulike grader. For hver modell måles treningsfeil og valideringsfeil:

    | Modell | Maks orden på polynom | Trenings-MSE | Validerings-MSE |
    |---|---|---|---|
    | A | 1 | 34 | 34 |
    | B | 3 | 12 | 14 |
    | C | 12 | 0,02 | 110 |
    """)
    return


@app.cell(hide_code=True)
def _(exam_6):
    quiz_block(r"**E6.** *(Eksamen 2025, oppgave 4.3)* Hvilken modell overtilpasser?", exam_6)
    return


@app.cell(hide_code=True)
def _(exam_7):
    quiz_block(r"**E7.** *(Ny, samme tabell)* Hvilken modell **under**tilpasser?", exam_7)
    return


@app.cell(hide_code=True)
def _():
    exam_8 = mo.ui.number(label="MSE =")
    exam_9 = mo.ui.number(label="Ny β₁ =")
    return exam_8, exam_9


@app.cell(hide_code=True)
def _(exam_8):
    calc_block(
        r"""**E8.** *(Ny)* Modellen er $f(x)=2+0{,}5x$. Regn ut MSE **med** $\tfrac12$ (notatenes likn. 51). Svar med tre desimaler.

    | $x$ | 2 | 4 | 6 |
    |---|---|---|---|
    | $y$ | 3 | 5 | 4 |
    """,
        exam_8, 1 / 3, 0.002,
        r"""
    | $x$ | $y$ | $f(x)=2+0{,}5x$ | $y-f$ | $(y-f)^2$ |
    |---|---|---|---|---|
    | 2 | 3 | 3 | 0 | 0 |
    | 4 | 5 | 4 | 1 | 1 |
    | 6 | 4 | 5 | −1 | 1 |

    $$\text{MSE}=\frac{1}{2\cdot3}(0+1+1)=\frac26=\frac13\approx0{,}333 .$$

    Uten $\tfrac12$ hadde svaret vært $\frac23\approx0{,}667$. Det er sannsynligvis et av de gale alternativene på en eksamen.
    """,
        hint="Del summen av kvadratene på 2N = 6, ikke på N = 3.",
    )
    return


@app.cell(hide_code=True)
def _(exam_9):
    calc_block(
        r"""**E9.** *(Ny)* Modellen $f(x)=\beta_0+\beta_1x$ starter i $\beta_0=1$, $\beta_1=0$. Datasettet er $(x,y)=(2,5)$ og $(4,7)$. Ta **ett** gradient descent-steg på MSE (med $\tfrac12$) med læringsrate $\eta=0{,}01$. Hva blir ny $\beta_1$?""",
        exam_9, 0.16, 0.001,
        r"""
    **Prediksjoner:** $f(2)=1+0\cdot2=1$ og $f(4)=1$.

    **Feil $f-y$:** $1-5=-4$ og $1-7=-6$.

    **Gradienter (likn. 54–55):**

    $$\frac{\partial L}{\partial\beta_0}=\frac{-4+(-6)}{2}=-5,\qquad
    \frac{\partial L}{\partial\beta_1}=\frac{2\cdot(-4)+4\cdot(-6)}{2}=\frac{-32}{2}=-16 .$$

    **Oppdatering (likn. 56):**

    $$\beta_1=0-0{,}01\cdot(-16)=0{,}16,\qquad \beta_0=1-0{,}01\cdot(-5)=1{,}05 .$$

    Vanlige feil: å glemme å gange med $x$ (gir $0{,}05$), eller å gå **med** gradienten i stedet for mot den (gir $-0{,}16$).
    """,
        hint="Feil ganger input: gjennomsnittet av x·(f − y). Trekk fra η ganger gradienten.",
    )
    return


@app.cell(hide_code=True)
def _():
    exam_10 = mc_quiz(
        {
            "Modell P": r"Riktig. Begge tapene flater ut på et **høyt** nivå og ligger nær hverandre: modellen har for lav kapasitet (figur 8b).",
            "Modell Q": r"Q har svært lavt treningstap og et valideringstap som har snudd og stiger. Det er **over**tilpasning (figur 8a).",
            "Modell R": r"R har lavt tap på begge og lite gap. Den er god (figur 8c).",
            "Ingen av dem": r"Se på P: høyt tap allerede på treningsdata er det tydeligste tegnet på undertilpasning.",
        },
        correct="Modell P",
    )
    exam_11 = mo.ui.number(label="Antall tilpasninger =")
    exam_12 = mc_quiz(
        {
            "Høy varians": r"Riktig. Modellen endrer seg mye med treningsdataene. Det er definisjonen av varians (likn. 65). Dype trær er kjent for dette, og det er grunnen til random forest (notatbok 06).",
            "Høy bias": r"Høy bias er systematisk bom i samme retning. Her er problemet at prediksjonene hopper, ikke at de bommer likt.",
            "Lav varians": r"Prediksjoner fra $0{,}1$ til $0{,}9$ for den samme passasjeren er stor spredning.",
            "Irredusibel støy": r"Støyen ligger i dataene, ikke i modellen. Den får ikke modellene til å bli ulike fra trekning til trekning.",
        },
        correct="Høy varians",
    )
    return exam_10, exam_11, exam_12


@app.cell(hide_code=True)
def _(exam_10):
    quiz_block(r"""**E10.** *(Ny)* Tre modeller trenes i $100$ epoker. Hvilken **under**tilpasser?

    - **P:** treningstapet og valideringstapet flater ut ved henholdsvis $0{,}90$ og $0{,}95$ etter epoke $20$.
    - **Q:** treningstapet synker til $0{,}05$. Valideringstapet var lavest ($0{,}40$) ved epoke $30$ og er nå $0{,}70$.
    - **R:** treningstapet og valideringstapet flater ut ved henholdsvis $0{,}20$ og $0{,}24$.""", exam_10)
    return


@app.cell(hide_code=True)
def _(exam_11):
    calc_block(
        r"**E11.** *(Ny)* Du bruker 10-fold kryssvalidering for å velge mellom tre verdier av en hyperparameter. Etterpå trener du den beste modellen **én gang til** på alle treningsdataene. Hvor mange tilpasninger (`fit`) blir det til sammen?",
        exam_11, 31, 0.01,
        r"""
    Kryssvalideringen: $3$ verdier $\cdot$ $10$ runder $=30$ tilpasninger.

    Den endelige modellen: $1$ tilpasning til.

    Til sammen $30+1=31$. Testsettet brukes deretter én gang for å rapportere resultatet.
    """,
        hint="k runder per verdi, og husk den siste treningen.",
    )
    return


@app.cell(hide_code=True)
def _(exam_12):
    quiz_block(r"**E12.** *(Ny)* Du trener et svært dypt beslutningstre fem ganger, på fem tilfeldige utvalg av de samme dataene. Trærne blir helt forskjellige, og prediksjonen for den samme passasjeren varierer fra $0{,}1$ til $0{,}9$. Hva beskriver dette?", exam_12)
    return


@app.cell(hide_code=True)
def _():
    exam_13 = mc_quiz(
        {
            "Samle inn flere treningsdata": r"Riktig. Med flere data blir modellen mindre avhengig av tilfeldighetene i ett lite treningssett, og variansen synker.",
            "Øke polynomgraden fra 12 til 15": r"Høyere grad gir enda mer fleksibilitet og enda høyere varians (laboratoriet, del 10).",
            "Trene flere epoker og slå av early stopping": r"Lenger trening lar modellen tilpasse seg treningsdataene enda mer. Early stopping er et tiltak **mot** overtilpasning.",
            "Måle feilen på testdata etter hver epoke og stoppe der den er lavest": r"Det er early stopping med **testdata**. Da brukes testdataene til justering, og den rapporterte feilen blir for optimistisk. Bruk valideringsdata.",
        },
        correct="Samle inn flere treningsdata",
    )
    exam_14 = mc_quiz(
        {
            "Den er lineær i parametrene og kan trenes med de samme gradientene som lineær regresjon": r"Riktig. $x^2$ og $x^3$ er bare ekstra features (del 6.2).",
            "Den er ikke-lineær i parametrene og krever et nevralt nett": r"Den er krum i $x$, men lineær i $\beta$-ene. Ingen nevralt nett trengs.",
            "Den har tre parametre": r"Grad $3$ gir $M+1=4$ parametre: $\beta_0,\beta_1,\beta_2,\beta_3$.",
            "PolynomialFeatures bør fit-es på testdataene, så transformasjonen passer til dem": r"Aldri. Transformasjonen `fit`-es på treningsdata og brukes på testdata (notatene s. 23).",
        },
        correct="Den er lineær i parametrene og kan trenes med de samme gradientene som lineær regresjon",
    )
    exam_15 = mc_quiz(
        {
            "Med n datapunkter tilpasses modellen n ganger, hver gang med ett punkt holdt utenfor": r"Riktig. Det er k-fold med $k=n$. Det beste estimatet, men dyrt.",
            "LOOCV trekker datapunkter med tilbakelegging": r"Det er bootstrap. LOOCV holder ut ett punkt om gangen, uten overlapp.",
            "LOOCV er billigere enn 5-fold kryssvalidering": r"Omvendt. LOOCV krever $n$ tilpasninger, 5-fold bare $5$.",
            "LOOCV bruker testsettet til å velge hyperparametre": r"Kryssvalidering skjer på treningsdata. Testsettet er urørt til slutt.",
        },
        correct="Med n datapunkter tilpasses modellen n ganger, hver gang med ett punkt holdt utenfor",
    )
    return exam_13, exam_14, exam_15


@app.cell(hide_code=True)
def _(exam_13):
    quiz_block(r"**E13.** *(Ny)* Et polynom av grad $12$ har treningsfeil $0{,}02$ og valideringsfeil $110$. Hvilket tiltak vil mest sannsynlig redusere valideringsfeilen?", exam_13)
    return


@app.cell(hide_code=True)
def _(exam_14):
    quiz_block(r"**E14.** *(Ny)* Hvilket utsagn om polynomregresjonen $f(x)=\beta_0+\beta_1x+\beta_2x^2+\beta_3x^3$ er riktig?", exam_14)
    return


@app.cell(hide_code=True)
def _(exam_15):
    quiz_block(r"**E15.** *(Ny)* Hvilket utsagn om leave-one-out kryssvalidering (LOOCV) er riktig?", exam_15)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Det viktigste å huske

    - **Regresjon** = predikere et tall. **Lineær modell** $f(\mathbf x)=\beta_0+\beta_1x_1+\dots+\beta_nx_n$ har $n+1$ parametre. Samme form som $\mathbf w\cdot\mathbf x+b$ i 02, uten sigmoid.
    - **Tre slags «bias»:** konstantleddet $\beta_0$ (en parameter), bias i bias–varians (systematisk bom over mange treningssett) og induktiv bias (antakelsene). Ikke bland dem.
    - **MSE** $=\frac{1}{2N}\sum(y-f)^2$. $\tfrac12$ forkorter bort $2$-tallet ved derivasjon og flytter ikke minimumet. sklearn og eksamen 2025 bruker MSE uten $\tfrac12$. Kvadratet gjør MSE **følsom** for uteliggere.
    - **Gradientene:** $\partial L/\partial\beta_0=\frac1N\sum(f-y)$ og $\partial L/\partial\beta_1=\frac1N\sum x\,(f-y)$: **feil ganger input**. Oppdater med $\beta\leftarrow\beta-\eta\cdot$gradient. MSE er konveks for lineær regresjon: ett globalt minimum. Normalligningene gir samme svar direkte.
    - **Hvorfor MSE:** å minimere MSE = å maksimere likelihood når støyen er **normalfordelt** (E25 4.1). Samme oppskrift som BCE fra Bernoulli i 02.
    - **Induktiv bias** = antakelsene en modell gjør for å generalisere til usette data (E24 Q3). En lineær modell antar **ingen vekselvirkninger** mellom features (E24 Q1). Ikke «høy bias».
    - **Polynomregresjon:** lag features $x^2,\dots,x^M$ (eller $x_1x_2$) med `PolynomialFeatures`. Modellen er fortsatt **lineær i parametrene**. `fit` på trening, `transform` på test.
    - **Trening** tilpasser parametrene, **validering** velger hyperparametre og oppdager overtilpasning, **test** brukes én gang til slutt.
    - **Diagnose:** lav treningsfeil + høy/økende valideringsfeil = **overtilpasning / høy varians**. Begge høye = **undertilpasning / høy bias** (E25 4.3: A under, B best, C over).
    - **Early stopping:** stopp når valideringstapet ikke har blitt bedre på $n$ epoker, og behold den beste modellen.
    - **LOOCV:** $n$ tilpasninger, én utelatt hver gang. **k-fold:** $k$ ikke-overlappende deler, $k$ tilpasninger, snitt ± standardavvik. **Bootstrap:** trekking **med tilbakelegging**, overlapp og duplikater (E24 Q18).
    - **Bias–varians:** $\mathbb E\bigl[(y-f)^2\bigr]=\text{Bias}^2+\text{Var}+\sigma^2$. Kryssleddene forsvinner fordi støyen har snitt null og er uavhengig av modellen, og fordi avvik fra et gjennomsnitt har snitt null. $\sigma^2$ kan ingen modell fjerne.
    - **Avveiningen:** mer kompleks modell → lavere bias, høyere varians. Prediksjoner som hopper med splitten = **høy varians** (E25 4.2). Tiltak mot varians: enklere modell, mer data, early stopping, bagging.

    ## Sjekkliste (Emnekart §8)

    Kryss av når du klarer punktet uten å se på eksemplene:

    - [ ] Jeg kan skrive $f(\mathbf x)=\beta_0+\beta_1x_1+\dots+\beta_nx_n$, telle $n+1$ parametre og skille konstantleddet $\beta_0$ fra «bias» i bias–varians (del 1.2–1.3, spørsmål 1.2, 1.3).
    - [ ] Jeg kan regne MSE med $\tfrac{1}{2N}$ for en liten tabell og forklare at $\tfrac12$ bare forenkler derivasjonen (del 2, spørsmål 2.1–2.3, E8).
    - [ ] Jeg kan utlede $\partial L/\partial\beta_0$ og $\partial L/\partial\beta_1$ og skrive oppdateringsregelen (likn. 53–56) (del 3, figur 2, spørsmål 3.1, 3.2, E9).
    - [ ] Jeg kan forklare at å minimere MSE tilsvarer å maksimere likelihood under normalfordelt støy (del 4, figur 3, spørsmål 4.1, 4.2, E4).
    - [ ] Jeg kan lage polynomfeatures med `PolynomialFeatures`, forklare at modellen fortsatt er lineær i parametrene, og `fit`-e transformasjonen på treningsdata (del 6.1–6.3, figur 6, spørsmål 6.1–6.3, E14).
    - [ ] Jeg kan diagnostisere over- og undertilpasning fra en tabell med trenings- og valideringsfeil og fra kurver (del 6.4, 7.2, 9.5, figur 7, 8 og 11, spørsmål 6.4, 7.2, E6, E7, E10).
    - [ ] Jeg kan forklare hva trenings-, validerings- og testdata brukes til, og hvorfor testdata ikke røres før til slutt (del 7.1, spørsmål 7.1, E13).
    - [ ] Jeg kan forklare early stopping (stopp når valideringstapet ikke har minket de siste $n$ epokene) (del 7.3, figur 8a, spørsmål 7.3).
    - [ ] Jeg kan beskrive LOOCV og k-fold kryssvalidering, og forskjellen fra bootstrap (del 8, figur 9, spørsmål 8.1–8.3, E3, E11, E15).
    - [ ] Jeg kan skrive og forklare $\mathbb E\bigl[(y-f)^2\bigr]=\text{Bias}^2+\text{Var}+\sigma^2$ og følge utledningen, inkludert hvorfor kryssleddet er null (del 9.2–9.4 med utledningen, laboratoriet i del 10, spørsmål 9.3–9.5, 10.1, 10.2).
    - [ ] Jeg kan tolke «treningsfeil svært liten, valideringsfeil øker, prediksjoner varierer med splitt» som høy varians / overtilpasning (del 9.5, spørsmål 9.1, 9.2, 9.6, E5, E12).
    - [ ] Jeg kan forklare induktiv bias som antakelsene en modell gjør for å generalisere, og at en lineær modell antar ingen vekselvirkninger mellom features (del 5, figur 4–5, spørsmål 5.1, 5.2, E1, E2).

    ## Neste steg

    Gå videre til **`05_bayes_naiv_bayes_dimensjonsforbannelsen.py`** (Emnekart §6). Der møter du Bayes' teorem og Naiv Bayes, og **dimensjonsforbannelsen**: med mange features trenger du enormt mye data. Det er en slektning av variansproblemet du nettopp lærte om.

    Bias–varians følger deg resten av kurset. I **`06_beslutningstraer_og_ensembler.py`** er **dybden** på treet kompleksitetsknappen i stedet for polynomgraden. Regresjonstrær splitter for å gjøre **variansen** (MSE) i nodene minst mulig (eksamen 2025, oppgave 4.4). Og **bagging** og **random forest** bruker **bootstrap** fra del 8.4 for å redusere **varians**, ikke bias. I **`07_nevrale_nettverk.py`** kommer **early stopping** og trenings-/valideringskurvene tilbake når nevrale nett trenes i mange epoker. MSE kommer igjen som tapet i deep Q-learning (**10**).
    """)
    return


if __name__ == "__main__":
    app.run()
