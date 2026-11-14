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
    # 01 Hva er maskinlæring? Data, preprosessering og lekkasje

    Dette er starten på selve kurset. Først ser vi på **hva maskinlæring er** og hvordan kurset henger sammen. Deretter lærer du å jobbe med **data**: hvordan et datasett er bygget opp, hvordan det gjøres klart for en modell, og den viktigste regelen av alle: **testdata skal ikke røres før til slutt**. Den regelen gir rene «gratispoeng» på eksamen.

    **Hva lærer du her?**

    - Hva maskinlæring er, og de tre store familiene: veiledet læring, uveiledet læring og reinforcement learning (pluss forklarbar AI).
    - Hvor eksamenspoengene ligger, og hvilken notatbok som dekker hva.
    - Å skille **features**, **target**, **datapunkter** (rader) og **kolonner**, og å lese notasjonen $\mathbf x^{(i)}$, $x^{(i)}_j$ og $y^{(i)}$.
    - Forskjellen på **kvalitative** og **kvantitative** variabler, og hvorfor tekst må gjøres om til tall.
    - Hva `dropna()`, `LabelEncoder`, one-hot-koding og `MinMaxScaler` gjør, og hvorfor `PassengerId` og `Name` fjernes.
    - Å lese et **bar-plott** og et **histogram**, og hvorfor antall **bins** endrer inntrykket.
    - Hvorfor vi deler data i **trening**, **validering** og **test**, og hvordan `train_test_split` brukes.
    - **Min–maks-skalering**, regelen «`fit` på train, `transform` på test», og hvorfor brudd på den gir **datalekkasje**.

    | | |
    |---|---|
    | **Emnekart** | §1 «Det store bildet» og §3 «Data, preprosessering og lekkasje» (alle punktene i sjekklisten). |
    | **Notatene** | s. 3–5 (data, Titanic, preprosessering, plott), s. 10 (train/test), s. 23–25 (`fit`/`transform`, tre-deling), s. 31 (Tabell 8: trær trenger ikke skalering), s. 50–52 (PCA med `fit`/`transform`). |
    | **Forkunnskaper** | `00_forkunnskaper.py`: del 3 (betinget sannsynlighet), del 5.1–5.2 (gjennomsnitt og standardavvik) og del 7 (numpy, pandas og sklearn sitt `fit`/`transform`-mønster). |

    **Slik fungerer quizene.** Etter hver del kommer noen korte spørsmål. Velger du et alternativ, får du straks vite om det er riktig, **og hvorfor**. Prøv gjerne de gale alternativene også: forklaringene viser de vanligste misforståelsene, og det er akkurat dem eksamen prøver å lure deg med. På regneoppgaver skriver du inn et tall (bruk punktum som desimaltegn, f.eks. `0.75`) og kan åpne «Vis løsning». Helt til slutt kommer en **eksamenstrening** med de ekte eksamensspørsmålene om dette temaet.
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
def families_figure():
    """Three panels: supervised (labelled points + boundary), unsupervised (unlabelled
    points, groups found), reinforcement learning (agent on a grid with rewards)."""
    from matplotlib.patches import Ellipse, Rectangle

    rng = np.random.default_rng(3)
    a = rng.normal([1.5, 1.5], 0.55, size=(18, 2))
    b = rng.normal([3.5, 3.2], 0.55, size=(18, 2))

    fig = Figure(figsize=(11.5, 3.7), layout="constrained")
    ax1, ax2, ax3 = fig.subplots(1, 3)

    ax1.scatter(a[:, 0], a[:, 1], color=COLORS[0], label="fasit: døde (0)")
    ax1.scatter(b[:, 0], b[:, 1], color=COLORS[1], marker="s", label="fasit: overlevde (1)")
    xs = np.linspace(0, 5, 2)
    ax1.plot(xs, 5 - xs, color=INK_MUTED, linestyle="--", linewidth=1.5, label="lært skillelinje")
    ax1.set_title("Veiledet: lær av eksempler med fasit")
    ax1.legend(loc="upper left", fontsize=8.5)

    pts = np.vstack([a, b])
    ax2.scatter(pts[:, 0], pts[:, 1], color=INK_MUTED)
    for centre in ([1.5, 1.5], [3.5, 3.2]):
        ax2.add_patch(Ellipse(centre, 2.6, 2.4, fill=False, linestyle="--", linewidth=1.5, edgecolor=COLORS[2]))
    ax2.text(0.15, 4.75, "ingen fasit:\nmodellen finner\nselv to grupper", fontsize=9, color="#52514e", va="top")
    ax2.set_title("Uveiledet: finn mønster uten fasit")

    for ax in (ax1, ax2):
        ax.set_xlim(0, 5)
        ax.set_ylim(0, 5)
        ax.set_xlabel("feature x₁")
        ax.set_ylabel("feature x₂")

    ax3.set_xlim(0, 4)
    ax3.set_ylim(0, 4)
    ax3.set_xticks(range(5))
    ax3.set_yticks(range(5))
    ax3.add_patch(Rectangle((3, 3), 1, 1, color=COLORS[2], alpha=0.35))
    ax3.text(3.5, 3.5, "godbit\n+1", ha="center", va="center", fontsize=9)
    ax3.add_patch(Rectangle((2, 1), 1, 1, color=COLORS[7], alpha=0.30))
    ax3.text(2.5, 1.5, "hull\n−1", ha="center", va="center", fontsize=9)
    path = [(0.5, 0.5), (0.5, 1.5), (0.5, 2.5), (1.5, 2.5), (2.5, 2.5), (2.5, 3.5), (3.5, 3.5)]
    for (x0, y0), (x1, y1) in zip(path[:-1], path[1:-1] + [(3.25, 3.5)]):
        ax3.annotate("", xy=(x1, y1), xytext=(x0, y0),
                     arrowprops=dict(arrowstyle="->", color=COLORS[0], lw=1.6))
    ax3.plot([0.5], [0.5], "o", color=COLORS[0], markersize=11)
    ax3.text(0.5, 0.12, "agent", ha="center", fontsize=9, color="#52514e")
    ax3.set_title("Reinforcement: prøv, feil, få belønning")
    ax3.set_xlabel("kolonne i rutenettet")
    ax3.set_ylabel("rad i rutenettet")
    return fig


@app.function(hide_code=True)
def exam_weight_figure():
    """Horizontal bars: exam questions per Emnekart section (E24 + E25, Emnekart §17),
    coloured by course track, with the notebook number in the label."""
    rows = [
        ("§11 Klynging og anomalier", "08", 11, "Uveiledet læring"),
        ("§4 Logistisk regresjon og GD", "02", 7, "Veiledet læring"),
        ("§5 Evaluering og ubalanse", "03", 7, "Veiledet læring"),
        ("§10 Nevrale nettverk", "07", 7, "Nevrale nettverk"),
        ("§12 PCA og t-SNE", "09", 7, "Uveiledet læring"),
        ("§8 Regresjon og bias–varians", "04", 6, "Veiledet læring"),
        ("§9 Ensembler", "06", 6, "Veiledet læring"),
        ("§13 RL: MDP og Q-læring", "10", 6, "Reinforcement learning"),
        ("§14 Deep Q-learning", "10", 6, "Reinforcement learning"),
        ("§15 Forklarbar AI og etikk", "11", 6, "Forklarbar AI"),
        ("§3 Data og lekkasje", "01", 5, "Veiledet læring"),
        ("§7 Beslutningstrær", "06", 3, "Veiledet læring"),
        ("§6 Bayes og Naiv Bayes", "05", 2, "Veiledet læring"),
    ]
    tracks = ["Veiledet læring", "Nevrale nettverk", "Uveiledet læring", "Reinforcement learning", "Forklarbar AI"]
    colour = {t: COLORS[k] for k, t in enumerate(tracks)}

    fig = Figure(figsize=(9.6, 4.8), layout="constrained")
    ax = fig.subplots()
    ys = np.arange(len(rows))[::-1]
    for y, (name, nb, n, track) in zip(ys, rows):
        ax.barh(y, n, color=colour[track], height=0.7, edgecolor="#fcfcfb", linewidth=2)
        ax.text(n + 0.15, y, str(n), va="center", fontsize=9, color="#52514e")
    ax.set_yticks(ys, [f"{name}  (nb {nb})" for name, nb, _, _ in rows], fontsize=9.5)
    y3 = ys[[r[0] for r in rows].index("§3 Data og lekkasje")]
    ax.annotate("← denne notatboken: 5 «gratispoeng»", xy=(5.9, y3), xytext=(6.6, y3),
                va="center", fontsize=9, color="#0b0b0b")
    ax.set_xlim(0, 12.5)
    ax.set_xlabel("Antall eksamensspørsmål i E24 + E25 (av 79)")
    ax.set_title("Hvor ligger eksamenspoengene? (Emnekart §17)")
    ax.grid(axis="y", visible=False)
    from matplotlib.patches import Patch

    ax.legend([Patch(color=colour[t]) for t in tracks], tracks, loc="upper right",
              bbox_to_anchor=(1.0, 0.9), fontsize=9)
    return fig


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 1. Hva er maskinlæring?

    ### 1.1 Regler eller eksempler?

    Tenk deg at du skal lære en datamaskin å kjenne igjen hunder på bilder. Du kan prøve å skrive **regler**: «fire bein, pels, hale, snute». Men en katt har også fire bein, pels og hale. Og en hund som ligger med halen skjult, har plutselig «ingen hale». Reglene blir aldri ferdige.

    Et lite barn lærer det på en helt annen måte. Det ser mange hunder, og noen sier «hund!». Etter en stund kjenner barnet igjen hunder det aldri har sett før. Ingen ga barnet en regel. Det fant mønsteret selv **fra eksempler**.

    **Maskinlæring** (*machine learning*) er den andre måten: vi gir datamaskinen eksempler (data), og den finner regelen selv. Notatene (s. 3) gir to definisjoner:

    - Arthur Samuel (1959): maskinlæring gir datamaskiner evnen til å lære **uten å bli eksplisitt programmert**.
    - Tom Mitchell (1997): et program **lærer** fra erfaring $E$ på en oppgave $T$, målt med et mål $P$, hvis det blir bedre på $T$ (målt med $P$) etter hvert som det får mer $E$.

    Mitchells definisjon er nyttig fordi den tvinger deg til å si tre ting. Eksempel med et spamfilter:

    | Bokstav | Betyr | Spamfilteret |
    |---|---|---|
    | $T$ (*task*) | oppgaven | sortere e-post i «spam» og «ikke spam» |
    | $P$ (*performance*) | hvordan vi måler hvor godt det går | andelen e-poster som sorteres riktig |
    | $E$ (*experience*) | erfaringen, altså **dataene** | tusenvis av e-poster som brukere har merket som spam eller ikke spam |
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 1.2 Tre måter å lære på, pluss én måte å forstå på

    Kurset har tre store familier av maskinlæring. Hver har sitt hverdagsbilde:

    | Familie | Hverdagsbilde | Hva dataene inneholder | Eksempler i kurset |
    |---|---|---|---|
    | **Veiledet læring** (*supervised learning*) | Du løser oppgaver og sjekker mot **fasiten** bak i boka. | Opplysninger **og** fasit for hvert eksempel. | Titanic: overlevde passasjeren? Logistisk regresjon, trær, nevrale nett. |
    | **Uveiledet læring** (*unsupervised learning*) | Du får en haug feriebilder **uten** navn og sorterer dem i bunker som ligner. | Bare opplysninger, **ingen fasit**. | Finne grupper av kunder (klynging), finne avvik, krympe data til færre tall. |
    | **Reinforcement learning** (forsterkende læring) | En hund som lærer triks: den prøver noe, og får **godbit** når det var riktig. | Ingen fasit, men **belønning** etter handlinger. | En agent som lærer å finne veien gjennom en labyrint. |
    | **Forklarbar AI** (*explainable AI*, XAI) | Du ber læreren **begrunne** karakteren: «hvorfor fikk jeg 4?» | En ferdig trent modell vi vil forstå. | «Hvorfor sa modellen at akkurat denne passasjeren overlevde?» |

    **Hvor bildene halter.** I veiledet læring er «læreren» bare en kolonne med riktige svar i tabellen, ikke en person. I reinforcement learning kommer belønningen ofte **sent**: hunden får godbiten først etter hele trikset, og må selv finne ut hvilke steg som var de gode.

    Veiledet læring har to typer oppgaver:

    - **Klassifisering** (*classification*): svaret er en kategori, for eksempel «overlevde / døde» eller «spam / ikke spam».
    - **Regresjon** (*regression*): svaret er et tall, for eksempel prisen på et hus.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack([
        families_figure(),
        mo.md(r"""
    *Figur 1.* Til venstre har hvert punkt en farge (fasiten), og modellen lærer en linje som skiller dem. I midten er de **samme** punktene grå: ingen fasit, men modellen kan likevel oppdage at de ligger i to grupper. Til høyre finnes ingen punkter i det hele tatt: agenten lærer ved å gå rundt, få $-1$ i hullet og $+1$ ved godbiten.
    """),
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 1.3 Kartet over kurset, og hvor poengene ligger

    Notatene har fem kapitler, og hver notatbok i denne serien dekker ett eller to temaer:

    | Spor (kapittel i notatene) | Hovedspørsmål | Notatbøker | Andel av eksamen (E24 + E25) |
    |---|---|---|---|
    | Veiledet læring (kap. 1) | Hvordan lærer vi fra data med fasit, og hvordan vet vi at modellen virker på nye data? | 01–06 | 36 av 79 spørsmål (46 %) |
    | Nevrale nettverk (kap. 2) | Hvordan bygger og trener vi fleksible modeller av mange små «nevroner»? | 07 | 7 av 79 (9 %) |
    | Uveiledet læring (kap. 3) | Hva finner vi i data uten fasit: grupper, færre dimensjoner, avvik? | 08–09 | 18 av 79 (23 %) |
    | Reinforcement learning (kap. 4) | Hvordan lærer en agent å handle ved å prøve og feile? | 10 | 12 av 79 (15 %) |
    | Forklarbar AI (kap. 5) | Hvorfor svarer en modell som den gjør? | 11 | 6 av 79 (8 %) |

    Notatbok `00_forkunnskaper.py` dekker matematikken, og `12_eksamenstrening.py` er blandet eksamensøving til slutt.

    **Eksamensformatet** (Emnekart §17): ren flervalg på norsk, vanligvis fire alternativer og ett riktig svar, og ingen hjelpemidler bortsett fra en enkel kalkulator. I 2025 ga riktig svar $+2{,}5$ og feil svar $-0{,}83$ poeng. Mer om strategi kommer i notatbok 12.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack([
        exam_weight_figure(),
        mo.md(r"""
    *Figur 2.* Hver stolpe er antall eksamensspørsmål om ett tema i 2024 og 2025 til sammen, og fargen viser sporet. Klynging (§11) er størst alene, men veiledet læring (blå) er nesten halvparten av eksamen til sammen. Temaet i denne notatboken (§3) har bare 5 spørsmål, men de er lette poeng **hvis** du kan én regel: `fit` på treningsdata, `transform` på testdata.
    """),
    ])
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
            "Uveiledet læring": r"Det finnes ingen fasit («denne kunden hører til gruppe 2»). Modellen skal selv finne grupper som ligner. Det er **klynging**, som du lærer i notatbok 08.",
            "Veiledet læring (klassifisering)": r"Klassifisering krever en fasit-kolonne med riktig gruppe for hvert eksempel. Her finnes ingen slik kolonne. Butikken vet ikke hvilke grupper som finnes, det er det de vil finne ut.",
            "Reinforcement learning": r"I reinforcement learning handler en agent og får belønning. Her er det ingen som handler og ingen belønning, bare en tabell med kjøpshistorikk.",
            "Forklarbar AI": r"Forklarbar AI forklarer en modell som allerede finnes. Her er oppgaven å finne mønsteret i utgangspunktet.",
        },
        correct="Uveiledet læring",
    )
    quiz_1_2 = mc_quiz(
        {
            "Bildene som brukerne allerede har merket som «hund» eller «katt»": r"Erfaringen $E$ er **dataene** programmet lærer av. Jo flere merkede bilder, jo bedre skal det bli.",
            "Å sortere nye bilder i «hund» og «katt»": r"Det er oppgaven $T$ (*task*), det programmet skal gjøre.",
            "Andelen bilder som sorteres riktig": r"Det er ytelsesmålet $P$ (*performance*), det vi måler fremgangen med.",
            "Programmereren som skriver reglene": r"I maskinlæring skriver vi nettopp **ikke** reglene selv (Samuels definisjon). Erfaringen kommer fra data.",
        },
        correct="Bildene som brukerne allerede har merket som «hund» eller «katt»",
    )
    return quiz_1_1, quiz_1_2


@app.cell(hide_code=True)
def _(quiz_1_1):
    quiz_block(
        r"**Spørsmål 1.1.** En nettbutikk har kjøpshistorikken til 10 000 kunder, men ingen merkelapper på kundene. De vil finne grupper av kunder som handler likt. Hvilken type maskinlæring passer?",
        quiz_1_1,
    )
    return


@app.cell(hide_code=True)
def _(quiz_1_2):
    quiz_block(
        r"**Spørsmål 1.2.** Et program skal lære å skille bilder av hunder og katter. Hva er **erfaringen** $E$ i Mitchells definisjon?",
        quiz_1_2,
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 2. Data: rader, kolonner, features og target

    ### 2.1 Et datasett er et regneark

    Maskinlæring starter alltid med data. Et **datasett** (*dataset*) ser ut som et regneark. Notatene bruker passasjerlisten fra Titanic (s. 3–4). Her er de ni første passasjerene, nøyaktig som i notatenes tabell 2:
    """)
    return


@app.cell(hide_code=True)
def _():
    titanic_notes = pd.DataFrame({
        "PassengerId": [1, 2, 3, 4, 5, 6, 7, 8, 9],
        "Pclass": [3, 1, 3, 1, 3, 3, 1, 3, 2],
        "Name": [
            "Braund, Mr. Owen Harris", "Cumings, Mrs. John Bradley", "Heikkinen, Miss. Laina",
            "Futrelle, Mrs. Jacques Heath", "Allen, Mr. William Henry", "Moran, Mr. James",
            "McCarthy, Mr. Timothy J", "Palsson, Master. Gosta Leonard", "Montvila, Rev. Juozas",
        ],
        "Sex": ["male", "female", "female", "female", "male", "male", "male", "male", "male"],
        "Age": [22, 38, 26, 35, 35, np.nan, 54, 2, 27],
        "Survived": [0, 1, 1, 1, 0, 0, 0, 0, 1],
    })
    mo.vstack([
        mo.ui.table(titanic_notes, selection=None, pagination=False, show_column_summaries=False,
                    show_download=False, show_search=False, show_data_types=False),
        mo.md("*Tabell 1.* Titanic-dataene fra notatene (tabell 2, s. 4). `NaN` betyr at verdien mangler: vi vet ikke hvor gammel Mr. Moran var."),
    ])
    return (titanic_notes,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Tenk på tabellen som et kartotek over passasjerer:

    - Hver **rad** er én passasjer. En rad kalles et **datapunkt** (*data point* eller *sample*).
    - Hver **kolonne** er én opplysning om passasjerene. En kolonne kalles en **feature** (på norsk ofte *variabel*; notatene bruker begge ordene).
    - Kolonnen vi vil at modellen skal **gjette**, kalles **target** (målvariabel). Her er det `Survived`: $1$ betyr overlevde, $0$ betyr døde.

    Fordi vi har en target-kolonne (en fasit) for hvert datapunkt, kan vi gjøre **veiledet læring**. Features er det modellen får se; target er det den skal lære å gjette.

    ### 2.2 Notasjonen: $\mathbf x^{(i)}$, $x^{(i)}_j$ og $y^{(i)}$

    Etter at vi har valgt ut tre features (hvorfor de andre fjernes, kommer i del 3), ser tabellen slik ut (notatenes tabell 3):

    | | $x_1$ (Pclass) | $x_2$ (Sex) | $x_3$ (Age) | $y$ (Survived) |
    |---|---|---|---|---|
    | $\mathbf x^{(1)}$ | 3 | male | 22 | 0 |
    | $\mathbf x^{(2)}$ | 1 | female | 38 | 1 |
    | $\mathbf x^{(3)}$ | 3 | female | 26 | 1 |
    | $\mathbf x^{(4)}$ | 1 | female | 35 | 1 |
    | $\mathbf x^{(5)}$ | 3 | male | 35 | 0 |
    | $\mathbf x^{(6)}$ | 3 | male | | 0 |
    | $\mathbf x^{(7)}$ | 1 | male | 54 | 0 |
    | $\mathbf x^{(8)}$ | 3 | male | 2 | 0 |
    | $\mathbf x^{(9)}$ | 2 | male | 27 | 1 |

    Huskeregel: **oppe = hvem** (hvilken rad), **nede = hva** (hvilken kolonne).

    - $\mathbf x^{(i)}$ (fet x) er **alle** feature-verdiene til datapunkt nummer $i$, samlet i en vektor (en liste med tall, se `00_forkunnskaper`, del 4). For eksempel er $\mathbf x^{(2)}=(1,\ \text{female},\ 38)$.
    - $x^{(i)}_j$ er **én** verdi: feature nummer $j$ for datapunkt nummer $i$. For eksempel er $x^{(5)}_3=35$ (alderen til passasjer 5).
    - $y^{(i)}$ er target for datapunkt $i$. For eksempel er $y^{(2)}=1$.
    - Med $n$ features skriver vi generelt $\mathbf x^{(i)}=(x^{(i)}_1,\,x^{(i)}_2,\dots,x^{(i)}_n)$. Her er $n=3$.

    **Parentesen er viktig.** $\mathbf x^{(2)}$ betyr «datapunkt nummer 2», ikke «$\mathbf x$ i andre». Parentesen skiller indeksen fra en eksponent.

    Hele oppgaven kan skrives som en pil fra features til target (notatene, likn. 1):

    $$\underbrace{(\text{Pclass},\ \text{Sex},\ \text{Age})}_{\text{features }\mathbf x^{(i)}=(x^{(i)}_1,\,x^{(i)}_2,\,x^{(i)}_3)}\ \longrightarrow\ \underbrace{\text{Survived}}_{\text{target }y^{(i)}}$$

    **Målet.** Vi vil lage en modell $f$ som, for en ny passasjer med features $\mathbf x$, anslår sannsynligheten for å overleve, $p(y\mid\mathbf x)$. Det leses «sannsynligheten for $y$ **gitt** $\mathbf x$» (betinget sannsynlighet, se `00_forkunnskaper`, del 3). Modellens svar kalles en **prediksjon** (*prediction*): $f(\mathbf x)=y_{\text{pred}}$.

    ### 2.3 Kvalitative og kvantitative variabler

    Features finnes i to typer (notatenes tabell 1):

    | | **Kvalitative** variabler (kategoriske) | **Kvantitative** variabler (numeriske) |
    |---|---|---|
    | Representerer | kategorier, et tellbart antall mulige verdier | målbare tall |
    | Eksempler | sjanger {action, komedie, …}, aldersgruppe {ung, …, gammel}, fruktsort {eple, banan, …}, `Sex` | inntekt, alder, antall lyttere, areal, nedbørsmengde, temperatur, `Age` |
    | Kan du regne med dem? | nei, «snittet av eple og banan» gir ingen mening | ja, du kan legge sammen, trekke fra og sortere |

    Kvantitative variabler kan være **diskrete** (hele tall, som antall lyttere) eller **kontinuerlige** (hvilken som helst verdi, som temperatur).

    **En enkel test:** gir det mening å regne gjennomsnittet? Snittalder: ja. «Snittkjønn»: nei. Da er alder kvantitativ og kjønn kvalitativ.

    `Pclass` er et grensetilfelle: den er skrevet som tallene 1, 2 og 3, men egentlig er det en kategori (billettklasse) med en rekkefølge. Notatene behandler den som et tall, og det fungerer fordi rekkefølgen gir mening (1. klasse er «best»).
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
    calc_2_1 = mo.ui.number(label=r"$x^{(7)}_3=$")
    quiz_2_2 = mc_quiz(
        {
            "Fruktsort {eple, banan, …}": r"Fruktsort er en kategori. Det finnes et tellbart antall sorter, og du kan ikke regne snittet av «eple» og «banan». Den må enkodes til tall før en modell kan bruke den.",
            "Nedbørsmengde": r"Nedbørsmengde måles i millimeter. Du kan legge sammen og regne snitt, så den er **kvantitativ** (og kontinuerlig).",
            "Inntekt": r"Inntekt er et målbart tall du kan regne med. Den står i kolonnen for **kvantitative** variabler i notatenes tabell 1.",
            "Antall lyttere": r"Antall lyttere er et tall (diskret, men fortsatt **kvantitativt**). Du kan regne snittet av antall lyttere.",
        },
        correct="Fruktsort {eple, banan, …}",
    )
    quiz_2_3 = mc_quiz(
        {
            "Alle feature-verdiene til datapunkt nummer 3 (rad 3)": r"Fet $\mathbf x$ er en vektor, og tallet oppe i parentes sier **hvilken rad**. I tabellen er $\mathbf x^{(3)}=(3,\ \text{female},\ 26)$.",
            "x opphøyd i tredje": r"Det er nettopp derfor notatene setter **parentes** rundt indeksen: $\mathbf x^{(3)}$ er datapunkt 3, mens $x^3$ ville vært en potens.",
            "Feature nummer 3 for alle datapunktene (kolonne 3)": r"Kolonnenummeret står **nede**: $x_3$. Oppe står radnummeret. Huskeregel: oppe = hvem, nede = hva.",
            "Target-verdien til datapunkt 3": r"Target skrives med $y$: $y^{(3)}=1$. $\mathbf x^{(3)}$ inneholder bare features.",
        },
        correct="Alle feature-verdiene til datapunkt nummer 3 (rad 3)",
    )
    return calc_2_1, quiz_2_2, quiz_2_3


@app.cell(hide_code=True)
def _(calc_2_1):
    calc_block(
        r"**Spørsmål 2.1.** Bruk tabellen i del 2.2. Hva er $x^{(7)}_3$?",
        calc_2_1, 54, 0.01,
        r"""
    Oppe står $7$: rad 7 (Mr. McCarthy). Nede står $3$: feature 3, som er `Age`.

    $$x^{(7)}_3=54.$$

    Fikk du $3$? Da byttet du om rad og kolonne: $x^{(3)}_7$ finnes ikke engang, fordi det bare er 3 features.
    """,
        hint="Oppe = hvilken rad, nede = hvilken kolonne.",
    )
    return


@app.cell(hide_code=True)
def _(quiz_2_2):
    quiz_block(r"**Spørsmål 2.2.** Hvilken av disse variablene er **kvalitativ** (kategorisk)?", quiz_2_2)
    return


@app.cell(hide_code=True)
def _(quiz_2_3):
    quiz_block(r"**Spørsmål 2.3.** Hva betyr $\mathbf x^{(3)}$ i notatene?", quiz_2_3)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 3. Preprosessering: gjør dataene klare for modellen

    Før du lager middag, vasker du grønnsakene, fjerner det som er råttent og kutter alt i biter som passer i kjelen. Det samme gjør vi med data før vi trener en modell. Notatene (s. 4) kaller det **preprosessering** (*preprocessing*): vi **fjerner** rader eller kolonner, **enkoder** (gjør tekst om til tall) og **skalerer** verdier. Skalering får en egen del (del 6), fordi den har en felle.

    ### 3.1 Velg features: hvorfor `PassengerId` og `Name` fjernes

    Ikke alle kolonner hjelper modellen. Å velge hvilke kolonner som skal være med, kalles **feature selection** (utvelgelse av features, notatene s. 23).

    - **`PassengerId`** er bare et løpenummer, som kølappen du trekker på posten. Det sier ingenting om passasjeren, og er sannsynligvis tilfeldig valgt. Tar vi det med, kan modellen finne tilfeldige «mønstre» i nummeret som ikke gjelder for nye passasjerer.
    - **`Name`** ville bare vært nyttig for en modell som forstår språk godt nok til å koble navn til for eksempel hvem som kom seg i livbåtene. For modellene vi lager, inneholder navnet ingen relevant informasjon.

    ### 3.2 Manglende verdier: `dropna()`

    Mr. Moran (rad 6) mangler alder. En modell kan ikke regne med et tomt felt. Den enkleste løsningen er pandas-metoden `dropna()`, som **fjerner hver rad der minst én verdi mangler**.

    Under er koden synlig, fordi eksamen kan be deg lese slik kode:
    """)
    return


@app.cell
def _(titanic_notes):
    data_dropped = titanic_notes.drop(columns=["PassengerId", "Name"])  # feature selection: fjern to kolonner
    data_dropped = data_dropped.dropna()  # fjern alle rader der minst én verdi mangler
    print(len(titanic_notes), "rader før,", len(data_dropped), "rader etter dropna()")
    data_dropped
    return (data_dropped,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Rad 6 er borte, og vi har 8 passasjerer igjen. Prisen er at vi mister data. Har mange rader manglende verdier, kan det være bedre å **fylle inn** en verdi. I prosjekt 2 tolket du for eksempel en manglende `armor`-verdi som kategorien «None» i stedet for å slette raden.

    ### 3.3 Fra tekst til tall: `LabelEncoder` og one-hot

    **Hvorfor tall?** En modell som logistisk regresjon (notatbok 02) regner ut en vektet sum av featurene:

    $$z=w_1x_1+w_2x_2+w_3x_3+b .$$

    Prøv å regne ut $w_2\cdot\text{"male"}$. Det går ikke, akkurat som en kalkulator ikke kan regne ut $3\cdot\text{eple}$. Alle kvalitative variabler som er lagret som tekst, må derfor gjøres om til tall. Det kalles **enkoding** (*encoding*).

    **`LabelEncoder`** (fra sklearn) gir hver kategori sitt eget heltall. sklearn sorterer kategoriene alfabetisk, så «female» blir $0$ og «male» blir $1$:
    """)
    return


@app.cell
def _(data_dropped):
    from sklearn.preprocessing import LabelEncoder

    sex_encoder = LabelEncoder()
    data_encoded = data_dropped.assign(Sex=sex_encoder.fit_transform(data_dropped["Sex"]))
    print("Kategoriene i rekkefølge:", list(sex_encoder.classes_), "-> blir 0, 1")
    data_encoded
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    **Med flere enn to kategorier** må vi passe på. Si at en kolonne `Embarked` (hvor passasjeren gikk om bord) har verdiene C, Q og S. `LabelEncoder` gir C $=0$, Q $=1$ og S $=2$. En lineær modell tror da at S er «dobbelt så mye» som Q, og at Q ligger «mellom» C og S. Det er tull: havnene har ingen slik rekkefølge.

    **One-hot-koding** (*one-hot encoding*) løser dette. Hver kategori får sin egen kolonne med $1$ («ja, denne») eller $0$ («nei»). Det er som et skjema med én avkrysningsboks per havn, der nøyaktig én boks er krysset av:
    """)
    return


@app.cell
def _():
    embarked_demo = pd.Series(["S", "C", "Q", "S"], name="Embarked")
    pd.get_dummies(embarked_demo, prefix="Embarked", dtype=int)  # én 0/1-kolonne per kategori
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    I prosjekt 2 brukte du `OneHotEncoder` fra sklearn (inne i en `ColumnTransformer`), som gjør det samme. For en variabel med bare **to** kategorier, som `Sex`, gir `LabelEncoder` og one-hot den samme informasjonen, så der holder det med 0 og 1, slik notatene gjør.

    Eksamen spør om dette (E25 1.1, du møter den i eksamenstreningen): med kategoriske variabler og logistisk regresjon er det riktige å **gjøre dem om til tall**. Å **fjerne** dem er feil, for da kaster du bort informasjon. På Titanic er kjønn en av de sterkeste ledetrådene til hvem som overlevde.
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
    quiz_3_1 = mc_quiz(
        {
            "Fjerner hver rad der minst én verdi mangler": r"Riktig, slik notatene sier på s. 4. I Titanic-eksempelet forsvinner rad 6 fordi alderen mangler, selv om resten av raden er fin.",
            "Fjerner hver kolonne der minst én verdi mangler": r"Standard for `dropna()` er **rader**, ikke kolonner. (Du kan be om kolonner med `dropna(axis=1)`, men det er ikke det notatene bruker.)",
            "Erstatter manglende verdier med 0": r"Det gjør `fillna(0)`. `dropna()` sletter, den fyller ikke inn noe.",
            "Fjerner bare rader der alle verdiene mangler": r"Det må du be om spesielt (`how='all'`). Standard er at **én** manglende verdi er nok til at raden fjernes.",
        },
        correct="Fjerner hver rad der minst én verdi mangler",
    )
    quiz_3_2 = mc_quiz(
        {
            "Det er et løpenummer som ikke sier noe om passasjeren": r"Notatene (s. 3): variabelen inneholder ikke informasjon om egenskapene til en passasjer, og er sannsynligvis tilfeldig valgt.",
            "Det er en tekstkolonne som ikke kan gjøres om til tall": r"`PassengerId` er allerede et tall. Problemet er ikke typen, men at tallet ikke betyr noe.",
            "Den har manglende verdier": r"Alle passasjerene har en ID. Det er `Age` som mangler for Mr. Moran.",
            "Det er target-kolonnen": r"Target er `Survived`, det vi vil gjette. `PassengerId` er en (ubrukelig) feature.",
        },
        correct="Det er et løpenummer som ikke sier noe om passasjeren",
    )
    quiz_3_3 = mc_quiz(
        {
            "Modellen kan tro at tallene har en rekkefølge og avstand som ikke finnes": r"Med 0–4 tror en lineær modell at region 4 er «fire ganger» region 1, og at region 2 ligger midt mellom 0 og 4. Regioner har ingen slik rekkefølge. One-hot-koding (én 0/1-kolonne per region) unngår problemet.",
            "LabelEncoder fungerer bare når det er nøyaktig to kategorier": r"`LabelEncoder` fungerer for så mange kategorier du vil. Den gir bare hver kategori et heltall. Problemet er hvordan **modellen** tolker heltallene.",
            "Tallene 0–4 er for store, så de må skaleres først": r"Størrelsen er ikke hovedproblemet. Selv skalert til $[0,1]$ ville rekkefølgen vært like oppdiktet.",
            "Det er ikke noe problem; alle kategorier er nå tall": r"Teknisk sett kan modellen nå regne, men den regner med en **falsk rekkefølge**. For en lineær modell som logistisk regresjon gir det dårligere og misvisende vekter.",
        },
        correct="Modellen kan tro at tallene har en rekkefølge og avstand som ikke finnes",
    )
    return quiz_3_1, quiz_3_2, quiz_3_3


@app.cell(hide_code=True)
def _(quiz_3_1):
    quiz_block(r"**Spørsmål 3.1.** Hva gjør `df.dropna()`?", quiz_3_1)
    return


@app.cell(hide_code=True)
def _(quiz_3_2):
    quiz_block(r"**Spørsmål 3.2.** Hvorfor fjerner notatene `PassengerId` før modelleringen?", quiz_3_2)
    return


@app.cell(hide_code=True)
def _(quiz_3_3):
    quiz_block(
        r"**Spørsmål 3.3.** En feature `Region` har fem verdier: Nord, Sør, Øst, Vest og Midt. Du bruker `LabelEncoder`, som gjør dem om til tallene 0–4, og trener en logistisk regresjon. Hva er problemet?",
        quiz_3_3,
    )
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


@app.function(hide_code=True)
def bar_figure(df):
    """Two bar plots: mean of Survived (= share who survived) per Pclass and per Sex."""
    fig = Figure(figsize=(9.6, 3.6), layout="constrained")
    ax1, ax2 = fig.subplots(1, 2, sharey=True)
    by_class = df.groupby("Pclass")["Survived"].mean()
    by_sex = df.groupby("Sex")["Survived"].mean().rename({"female": "kvinne", "male": "mann"})
    for ax, s, xlabel, title in (
        (ax1, by_class, "Billettklasse (Pclass)", "Andel som overlevde per klasse"),
        (ax2, by_sex, "Kjønn (Sex)", "Andel som overlevde per kjønn"),
    ):
        labels = [str(k) for k in s.index]
        ax.bar(labels, s.values, color=COLORS[0], width=0.6, edgecolor="#fcfcfb", linewidth=2)
        for k, v in enumerate(s.values):
            ax.text(k, v + 0.02, f"{v:.2f}".replace(".", ","), ha="center", va="bottom", fontsize=10, color="#52514e")
        ax.set_ylim(0, 1)
        ax.set_xlabel(xlabel)
        ax.set_title(title)
        ax.grid(axis="x", visible=False)
    ax1.set_ylabel("Snitt av Survived (= andel overlevde)")
    return fig


@app.function(hide_code=True)
def hist_figure(df, bins):
    """Histogram of Age for Survived = 0 and Survived = 1, with `bins` equal-width bins on [0, 80]."""
    d = df.dropna(subset=["Age"])
    edges = np.linspace(0, 80, bins + 1)
    fig = Figure(figsize=(9.6, 3.7), layout="constrained")
    ax = fig.subplots()
    for val, colour, label in ((0, COLORS[1], "døde (Survived = 0)"), (1, COLORS[0], "overlevde (Survived = 1)")):
        ages = d.loc[d["Survived"] == val, "Age"]
        ax.hist(ages, bins=edges, histtype="stepfilled", alpha=0.25, color=colour)
        ax.hist(ages, bins=edges, histtype="step", linewidth=1.8, color=colour, label=label)
    ax.set_xlim(0, 80)
    ax.set_xlabel("Alder (år)")
    ax.set_ylabel("Antall passasjerer i bin-en")
    ax.set_title(f"Aldersfordeling i hver klasse, {bins} bins (hver bin er {80 / bins:.1f} år bred)".replace(".", ","))
    ax.legend(loc="upper right", fontsize=9.5)
    return fig


@app.function(hide_code=True)
def split_figure():
    """Two stacked horizontal bars: train/test split (80/20) and train/val/test split (60/20/20)."""
    fig = Figure(figsize=(9.6, 2.5), layout="constrained")
    ax = fig.subplots()
    rows = [
        ("Tre-deling", [("trening", 60, COLORS[0]), ("validering", 20, COLORS[3]), ("test", 20, COLORS[1])]),
        ("To-deling", [("trening", 80, COLORS[0]), ("test", 20, COLORS[1])]),
    ]
    for y, (_, parts) in enumerate(rows):
        left = 0
        for name, width, colour in parts:
            ax.barh(y, width, left=left, color=colour, height=0.6, edgecolor="#fcfcfb", linewidth=2)
            ax.text(left + width / 2, y, f"{name} {width} %", ha="center", va="center", fontsize=10.5,
                    color="#0b0b0b" if name == "validering" else "white")
            left += width
    ax.set_yticks([0, 1], [r[0] for r in rows])
    ax.set_xlim(0, 100)
    ax.set_xlabel("Andel av datasettet (%)")
    ax.set_title("Slik deles et datasett")
    ax.grid(visible=False)
    return fig


@app.function(hide_code=True)
def ruler_figure():
    """Three number lines: original ages (train and test), test scaled with the train-fitted
    MinMaxScaler (correct) and test scaled with a scaler fitted on the test set (wrong)."""
    train = np.array([22, 38, 26, 35, 35, 54, 2, 27], dtype=float)
    test = np.array([16, 40, 62, 70], dtype=float)
    tr_min, tr_max = train.min(), train.max()
    te_min, te_max = test.min(), test.max()

    fig = Figure(figsize=(9.6, 5.0), layout="constrained")
    axes = fig.subplots(3, 1)
    panels = [
        ("Originale aldre (år)", train, test, (-2, 82)),
        ("Riktig: testdata skalert med linjalen fra train (min 2, maks 54)",
         (train - tr_min) / (tr_max - tr_min), (test - tr_min) / (tr_max - tr_min), (-0.08, 1.45)),
        ("Feil: fit_transform(X_test) lager en ny linjal fra test (min 16, maks 70)",
         (train - tr_min) / (tr_max - tr_min), (test - te_min) / (te_max - te_min), (-0.08, 1.45)),
    ]
    for k, (ax, (title, tr, te, xlim)) in enumerate(zip(axes, panels)):
        ax.scatter(tr, np.zeros_like(tr), color=COLORS[0], alpha=0.45 if k == 2 else 1.0, s=55, label="treningsdata")
        ax.scatter(te, np.zeros_like(te), color=COLORS[1], marker="D", s=60, label="testdata")
        i40 = int(np.where(test == 40)[0][0])
        txt = "40 år" if k == 0 else f"40 år → {te[i40]:.2f}".replace(".", ",")
        ax.annotate(txt, xy=(te[i40], 0), xytext=(te[i40], 0.55), ha="center", fontsize=10,
                    arrowprops=dict(arrowstyle="-", color=INK_MUTED, lw=1))
        if k > 0:
            ax.axvspan(0, 1, color="#e1e0d9", alpha=0.5, zorder=0)
        ax.set_xlim(*xlim)
        ax.set_ylim(-0.5, 1.0)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.grid(axis="y", visible=False)
        ax.set_title(title, fontsize=11, loc="left")
        ax.set_xlabel("alder (år)" if k == 0 else "skalert verdi (grått felt = [0, 1])")
    axes[0].legend(loc="upper right", fontsize=9, ncols=2)
    return fig


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 4. Se på dataene: bar-plott og histogram

    Før vi lager en modell, bør vi **se** på dataene (notatene s. 4–5). Plott gir idéer, avslører rare verdier og viser hvilke features som henger sammen med target.

    Ni passasjerer er for lite til å se mønstre. Derfor bruker vi nå et **oppdiktet, Titanic-lignende** datasett med 800 passasjerer. Det er simulert med en fast startverdi (*seed*), så tallene er de samme hver gang, men de er **ikke** de ekte Titanic-tallene. Mønstrene ligner på de ekte.
    """)
    return


@app.cell(hide_code=True)
def _():
    titanic_sim = make_titanic_like()
    mo.vstack([
        mo.md(f"De fem første radene av {len(titanic_sim)}. `Age` mangler for {int(titanic_sim['Age'].isna().sum())} passasjerer:"),
        mo.ui.table(titanic_sim.head(), selection=None, pagination=False, show_column_summaries=False,
                    show_download=False, show_search=False, show_data_types=False),
    ])
    return (titanic_sim,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 4.1 Bar-plott: gjennomsnitt per kategori

    Et **bar-plott** (stolpediagram, *bar plot*) viser **gjennomsnittet** av en variabel for hver kategori. Det brukes til å sammenligne kategorier.

    Her er et lite triks som gjør bar-plottet lett å lese: **gjennomsnittet av en 0/1-kolonne er andelen 1-ere.** Fire passasjerer med `Survived` $=1,0,1,1$ har snitt $\tfrac{3}{4}=0{,}75$, og det er nettopp andelen som overlevde. Når stolpen viser snittet av `Survived` for kvinner, viser den altså **andelen kvinner som overlevde**.
    """)
    return


@app.cell(hide_code=True)
def _(titanic_sim):
    mo.vstack([
        bar_figure(titanic_sim),
        mo.md(r"""
    *Figur 3.* Hver stolpe er gjennomsnittet av `Survived` i én gruppe, altså andelen i gruppen som overlevde. Se hvor mye høyere stolpen er for kvinner enn for menn, og hvordan andelen faller fra 1. til 3. klasse. Allerede her ser vi at kjønn og klasse er sterke ledetråder.
    """),
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    **En merknad om notatene.** På s. 5 står det at passasjerer i «Pclass=0» ofte overlevde, selv om klassene heter 1, 2 og 3. Det er ikke en feil: i notatenes figur 1 er `Pclass` min–maks-skalert, så 1. klasse er blitt $0$, 2. klasse $0{,}5$ og 3. klasse $1$. Du regner ut dette selv i del 6.

    ### 4.2 Histogram: hvordan er verdiene fordelt?

    Et **histogram** viser **fordelingen** av en variabel: hvilke verdier som er vanlige og hvilke som er sjeldne. Aldersaksen deles i like brede intervaller, som kalles **bins** (bøtter). Høyden på hver stolpe er antall passasjerer med alder i den bøtta. Som i notatene tegner vi ett histogram per klasse: ett for dem som døde og ett for dem som overlevde.

    Antall bins er et valg **du** gjør, og det endrer inntrykket. Prøv selv med glidebryteren:
    """)
    return


@app.cell(hide_code=True)
def _():
    bins_slider = mo.ui.slider(2, 80, step=1, value=16, label="**Antall bins**", show_value=True)
    return (bins_slider,)


@app.cell(hide_code=True)
def _(bins_slider, titanic_sim):
    mo.vstack([
        bins_slider,
        hist_figure(titanic_sim, bins_slider.value),
        mo.md(r"""
    *Figur 4.* Prøv 3 bins, rundt 16 bins og 80 bins. Med **3** bins ser du nesten ingen form, og du ser ikke at **barn** (helt til venstre) oftere overlevde. Med rundt **16** bins kommer formen fram. Med **80** bins blir histogrammet hakkete: hver bøtte har så få passasjerer at tilfeldigheter dominerer.
    """),
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Notatene (s. 5) sier det slik:

    - **Hakkete histogram** → ofte **for mange** bins. Hver bin har for få datapunkter.
    - **Vanskelig å se en form** → ofte **for få** bins. Hver bin har for mange datapunkter, og detaljene smelter sammen.
    - Det finnes **ingen fast regel** for antall bins. Det riktige valget avhenger av dataene.

    Kort sagt: bar-plott sammenligner **snitt mellom kategorier**; histogram viser **fordelingen av verdier**.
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
            "74 % av kvinnene overlevde": r"Stolpen er snittet av 0/1-kolonnen `Survived` blant kvinnene, og snittet av 0 og 1 er andelen 1-ere. Altså $P(\text{overlevde}\mid\text{kvinne})=0{,}74$.",
            "74 % av dem som overlevde, var kvinner": r"Dette er den **motsatte betingelsen**, $P(\text{kvinne}\mid\text{overlevde})$. Stolpen er regnet ut **innenfor** gruppen kvinner. Sammenlign med `00_forkunnskaper`, del 3: $P(A\mid B)\neq P(B\mid A)$.",
            "74 kvinner overlevde": r"Bar-plottet viser et **gjennomsnitt**, ikke et antall. Antall kvinner som overlevde, avhenger også av hvor mange kvinner som var med.",
            "Kvinner var 74 % av passasjerene": r"Det ville vært andelen kvinner i hele datasettet. Stolpen sier noe om `Survived` blant kvinner, ikke om hvor mange kvinner det var.",
        },
        correct="74 % av kvinnene overlevde",
    )
    quiz_4_2 = mc_quiz(
        {
            "For mange bins, så hver bin har for få datapunkter": r"Notatene s. 5: et hakkete histogram betyr ofte for mange bins. Med få punkter per bin blir tilfeldige svingninger synlige som topper og hull.",
            "For få bins, så hver bin har for mange datapunkter": r"For få bins gir det motsatte: et grovt og glatt histogram der formen forsvinner, ikke et hakkete et.",
            "Dataene må skaleres før de plottes": r"Skalering flytter og strekker aksen, men endrer ikke formen på histogrammet. Hakkene ville vært der likevel.",
            "Histogrammet viser feil target": r"Histogrammet viser fordelingen av en feature innen hver klasse. Hakkene kommer av valget av bins, ikke av target.",
        },
        correct="For mange bins, så hver bin har for få datapunkter",
    )
    return quiz_4_1, quiz_4_2


@app.cell(hide_code=True)
def _(quiz_4_1):
    quiz_block(
        r"**Spørsmål 4.1.** Et bar-plott viser snittet av `Survived` per kjønn. Stolpen for kvinner har høyde $0{,}74$. Hva betyr det?",
        quiz_4_1,
    )
    return


@app.cell(hide_code=True)
def _(quiz_4_2):
    quiz_block(
        r"**Spørsmål 4.2.** Et histogram av alder ser veldig hakkete ut, med mange smale topper og hull. Hva er den mest sannsynlige grunnen?",
        quiz_4_2,
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 5. Trening og testing: lærte modellen, eller pugget den?

    ### 5.1 Generalisering: eksamen med fasit

    Tenk deg at du får **nøyaktig den eksamenen** du skal ta, sammen med fasiten, en uke før. Du pugger svarene og får 100 %. Betyr det at du kan faget? Nei. Du har bare pugget de spørsmålene. På en ny eksamen ville du vist hva du faktisk kan.

    Det samme gjelder en modell. Den kan bli flink på dataene den har trent på uten å ha lært noe som gjelder for nye data. Det vi egentlig vil ha, er at modellen **generaliserer** (*generalizes*): at den gjør det godt på data den **aldri har sett**.

    Derfor deler vi datasettet i minst to deler (notatene s. 10):

    - **Treningsdata** (*training data*), den største delen: brukes til å tilpasse modellen («øvingsoppgavene»).
    - **Testdata** (*test data*), en mindre del: **røres ikke** før modellen er helt ferdig, og brukes til å måle hvor god den er («den ekte eksamenen»).

    Funksjonen som deler data er `train_test_split` fra `sklearn.model_selection`. Her gjør vi det synlige datasettet klart (stegene fra del 3) og deler det:
    """)
    return


@app.cell
def _(titanic_sim):
    from sklearn.model_selection import train_test_split

    # Preprosessering fra del 3: fjern ID, fjern rader med manglende verdier, gjør tekst om til tall
    sim_clean = titanic_sim.drop(columns=["PassengerId"]).dropna()
    sim_clean = sim_clean.assign(Sex=(sim_clean["Sex"] == "male").astype(int))  # female -> 0, male -> 1
    sim_clean = pd.get_dummies(sim_clean, columns=["Embarked"], dtype=int)  # one-hot for C, Q, S

    X = sim_clean.drop(columns="Survived")  # features
    y = sim_clean["Survived"]  # target

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0, stratify=y)
    print("Alle data:", X.shape, " trening:", X_train.shape, " test:", X_test.shape)
    print("Andel som overlevde  - trening:", round(y_train.mean(), 3), " test:", round(y_test.mean(), 3))
    return X, X_test, X_train, train_test_split, y, y_test, y_train


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Les linjen med `train_test_split` nøye, for eksamen bruker den:

    - Den returnerer **fire** ting i rekkefølgen `X_train, X_test, y_train, y_test`: først features (trening, test), så target (trening, test).
    - `test_size=0.2` legger 20 % i testsettet. Uten den blir standarden 25 %.
    - `random_state=0` gjør den tilfeldige delingen lik hver gang, så resultatene kan gjenskapes.
    - `stratify=y` sørger for at andelen som overlevde er (nesten) lik i trenings- og testsettet. Det brukte du i prosjekt 2.

    ### 5.2 Tre-deling: trening, validering og test

    Ofte vil vi prøve flere innstillinger og velge den beste, for eksempel hvor dypt et beslutningstre får bli. Slike innstillinger, som du velger selv i stedet for at `fit` lærer dem, kalles **hyperparametre** (*hyperparameters*).

    Men hvilke data skal vi bruke til å velge? Ikke testdataene: da har vi «sett eksamen» før vi tar den. Og ikke treningsdataene: der ser modellen alltid flink ut. Løsningen er en tredje del (notatene s. 24–25):

    | Del | Hverdagsbilde | Brukes til |
    |---|---|---|
    | **Treningsdata** | øvingsoppgaver | tilpasse modellparametrene (det `fit` gjør) |
    | **Valideringsdata** (*validation data*) | prøveeksamen | følge med på modellen under trening og velge hyperparametre |
    | **Testdata** | den ekte eksamenen, tas én gang | rapportere ytelsen til den **ferdige** modellen, ingen justering |

    Du får tre deler ved å kalle `train_test_split` **to ganger**: først skiller du ut testsettet, så deler du resten i trening og validering.
    """)
    return


@app.cell
def _(X, train_test_split, y):
    _X_rest, _X_te, _y_rest, _y_te = train_test_split(X, y, test_size=0.2, random_state=0)  # 20 % til test
    _X_tr, _X_val, _y_tr, _y_val = train_test_split(_X_rest, _y_rest, test_size=0.25, random_state=0)  # 25 % av resten
    print("trening:", len(_X_tr), " validering:", len(_X_val), " test:", len(_X_te))
    return


@app.cell(hide_code=True)
def _():
    mo.vstack([
        split_figure(),
        mo.md(r"""
    *Figur 5.* Øverst den enkle delingen fra del 5.1, nederst tre-delingen. I koden over ga $25\,\%$ av de resterende $80\,\%$ en valideringsdel på $20\,\%$ av alt. De fleste datapunktene settes av til trening.
    """),
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Hvordan du faktisk bruker valideringsdata til å oppdage **overtilpasning** (når modellen pugger treningsdataene), og den smartere varianten **kryssvalidering** (*cross-validation*), lærer du i notatbok 04. Her holder det å kunne regelen: **testdata brukes til ingenting annet enn den endelige målingen.**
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
            "Å følge med på modellen under trening og velge hyperparametre": r"Notatene s. 25: valideringsdata brukes til å monitorere modellen under trening og justere hyperparametrene. Det er «prøveeksamenen».",
            "Å tilpasse vektene i modellen": r"Det er jobben til **treningsdata**. Valideringsdata brukes ikke av `fit`.",
            "Å rapportere hvor god den ferdige modellen er": r"Det er jobben til **testdata**. Har du brukt valideringsdata til å velge, er de ikke lenger «usette», så tallet derfra blir for optimistisk.",
            "Ingenting; det er bare et ekstra testsett for sikkerhets skyld": r"Valideringsdata har en klar jobb: å velge hyperparametre **uten** å røre testsettet.",
        },
        correct="Å følge med på modellen under trening og velge hyperparametre",
    )
    quiz_5_2 = mc_quiz(
        {
            "X_train, X_test, y_train, y_test = train_test_split(X, y)": r"Rekkefølgen er alltid: features (trening, test), så target (trening, test).",
            "X_train, y_train, X_test, y_test = train_test_split(X, y)": r"Python feiler ikke, men variablene får **feil innhold**: `y_train` ville da inneholde testfeaturene. Rekkefølgen er `X_train, X_test, y_train, y_test`.",
            "X_train, X_test = train_test_split(X, y)": r"Med både `X` og `y` som input får du **fire** deler tilbake, ikke to. Python ville gitt en feilmelding her.",
            "train, test = train_test_split(X + y)": r"`X + y` slår ikke sammen tabellen og target-kolonnen; det prøver å legge tallene sammen. Send `X` og `y` som to argumenter.",
        },
        correct="X_train, X_test, y_train, y_test = train_test_split(X, y)",
    )
    return quiz_5_1, quiz_5_2


@app.cell(hide_code=True)
def _(quiz_5_1):
    quiz_block(r"**Spørsmål 5.1.** Hva brukes **valideringsdata** til?", quiz_5_1)
    return


@app.cell(hide_code=True)
def _(quiz_5_2):
    quiz_block(r"**Spørsmål 5.2.** Hvilken linje deler `X` og `y` riktig og gir variablene riktig innhold?", quiz_5_2)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 6. Skalering: få features på samme skala

    ### 6.1 Hvorfor skalere?

    Se på featurene våre: `Age` går fra 0 til 80, `Pclass` fra 1 til 3, og `Sex` er 0 eller 1. I et datasett med billettpris kunne én feature gått helt opp til 500.

    Tenk på et kor der én sanger har megafon. Uansett hvor fint de andre synger, er det megafonen du hører. På samme måte kan en feature med store tall dominere når en modell trenes med **gradient descent** (å gå nedover en bakke i små steg, notatbok 02): store tall gir store gradienter (bratte bakker), og treningen blir ustabil. Notatenes tabell 8 (s. 31) sier at features for regresjonsmodeller bør ha **samme størrelsesorden, helst rundt 1**.

    **Trær trenger ikke skalering** (også tabell 8). Et beslutningstre (notatbok 06) stiller bare ja/nei-spørsmål som «Er Age < 30?». Om du måler alder i år eller i måneder, havner de samme passasjerene på hver side av spørsmålet. Treet deler dataene i områder, og det bryr seg ikke om skalaen.

    ### 6.2 Min–maks-skalering

    **Min–maks-skalering** (*min–max scaling*) klemmer hver feature inn i intervallet $[0,1]$, som å gjøre om en temperatur til «hvor langt opp på termometeret». Notatene sier bare at `MinMaxScaler` skalerer til $[0,1]$. Formelen den bruker er standard:

    $$x'=\frac{x-x_{\min}}{x_{\max}-x_{\min}}$$

    - $x$ er den opprinnelige verdien.
    - $x_{\min}$ og $x_{\max}$ er den minste og største verdien av featuren i **treningsdataene**.
    - Telleren $x-x_{\min}$ er hvor langt over minimum verdien ligger. Nevneren $x_{\max}-x_{\min}$ er hele spennet.
    - $x'$ er den skalerte verdien: $0$ for minimum, $1$ for maksimum, og en brøkdel imellom.

    **Regneeksempel 1: `Pclass`.** Her er $x_{\min}=1$ og $x_{\max}=3$, så nevneren er $2$:

    $$1\mapsto\frac{1-1}{2}=0,\qquad 2\mapsto\frac{2-1}{2}=0{,}5,\qquad 3\mapsto\frac{3-1}{2}=1 .$$

    Det er derfor notatene snakker om «Pclass=0» om 1. klasse.

    **Regneeksempel 2: `Age`** for de 8 passasjerene etter `dropna()` (del 3.2): aldrene er $22, 38, 26, 35, 35, 54, 2, 27$, så $x_{\min}=2$ og $x_{\max}=54$. For $x=27$:

    $$x'=\frac{27-2}{54-2}=\frac{25}{52}\approx0{,}481 .$$

    **Standardisering** er det andre vanlige valget, med `StandardScaler`. Den trekker fra gjennomsnittet $\bar x$ og deler på standardavviket $s$ (se `00_forkunnskaper`, del 5.2):

    $$x'=\frac{x-\bar x}{s} .$$

    Etterpå har featuren snitt $0$ og standardavvik $1$, men verdiene er ikke låst til $[0,1]$. Eksamen 2025 bruker `StandardScaler`, notatene bruker `MinMaxScaler`. **Mønsteret for bruk er nøyaktig det samme**, og det er det neste del handler om.

    | Skaler | Hva `fit` lærer (per feature) | Hva `transform` gjør |
    |---|---|---|
    | `MinMaxScaler` | $x_{\min}$ og $x_{\max}$ | regner ut $(x-x_{\min})/(x_{\max}-x_{\min})$ |
    | `StandardScaler` | snitt $\bar x$ og standardavvik $s$ | regner ut $(x-\bar x)/s$ |

    ### 6.3 Ikke skaler target

    Skalering gjelder **features**, ikke target. I klassifisering er target en klasse: `Survived` er $0$ eller $1$. Modellen i notatbok 02 gir en sannsynlighet mellom 0 og 1 og sammenligner den med nettopp $0$ eller $1$. «Normaliserer» du target så snittet blir $0$, blir $0$ og $1$ til for eksempel $-0{,}4$ og $0{,}6$. Da er det ikke klasser lenger, og tapsfunksjonen gir ikke mening. Det er en av distraktorene i E25 1.1.

    (I prosjekt 3 standardiserte du target for et nevralt nett som skulle gjette et **tall** (regresjon). Det er et teknisk triks der du må regne prediksjonene tilbake etterpå. For klassifisering skal target alltid være klassene.)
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
    calc_6_1 = mo.ui.number(label=r"$x'=$")
    calc_6_2 = mo.ui.number(label=r"$x'=$")
    quiz_6_3 = mc_quiz(
        {
            "Et beslutningstre": r"Tabell 8 (s. 31): trær deler dataene i regioner med terskler som «Age < 30?», så skalaen spiller ingen rolle.",
            "Logistisk regresjon trent med gradient descent": r"Logistisk regresjon trenes med gradienter, og store features gir store gradienter. Tabell 8: features bør ha samme størrelsesorden.",
            "Et nevralt nettverk": r"Nevrale nett trenes også med gradient descent (notatbok 07), så skalering hjelper.",
            "Lineær regresjon trent med gradient descent": r"Det er nettopp regresjonsmodellen tabell 8 sier bør ha features i samme størrelsesorden.",
        },
        correct="Et beslutningstre",
    )
    return calc_6_1, calc_6_2, quiz_6_3


@app.cell(hide_code=True)
def _(calc_6_1):
    calc_block(
        r"**Spørsmål 6.1.** I treningsdataene går en feature fra $x_{\min}=10$ til $x_{\max}=60$. Hva blir $x=35$ etter min–maks-skalering?",
        calc_6_1, 0.5, 0.005,
        r"""
    $$x'=\frac{35-10}{60-10}=\frac{25}{50}=0{,}5 .$$

    $35$ ligger midt mellom $10$ og $60$, så den havner midt i $[0,1]$.
    """,
        hint="Trekk fra minimum, og del på spennet maks − min.",
    )
    return


@app.cell(hide_code=True)
def _(calc_6_2):
    calc_block(
        r"**Spørsmål 6.2.** Samme skaler som i 6.1 (fittet på treningsdata med $x_{\min}=10$, $x_{\max}=60$). Et datapunkt i **testsettet** har $x=70$. Hva blir $x'$?",
        calc_6_2, 1.2, 0.005,
        r"""
    Testdata skal bruke **samme** $x_{\min}$ og $x_{\max}$ som ble lært fra treningsdata:

    $$x'=\frac{70-10}{60-10}=\frac{60}{50}=1{,}2 .$$

    Verdien havner **utenfor** $[0,1]$, og det er helt i orden. Det betyr bare at testpunktet er større enn alt i treningsdataene. Å «fikse» dette ved å fitte skaleren på nytt på testdata er nettopp feilen del 7 handler om.
    """,
        hint="Bruk min og maks fra treningsdata, selv om svaret blir større enn 1.",
    )
    return


@app.cell(hide_code=True)
def _(quiz_6_3):
    quiz_block(r"**Spørsmål 6.3.** Hvilken modell trenger **ikke** at du skalerer featurene?", quiz_6_3)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 7. Datalekkasje: `fit` på train, `transform` på test

    Dette er den viktigste delen av notatboken. Den er testet i **begge** eksamenene, og tre ganger i 2025.

    ### 7.1 Hva er datalekkasje?

    Husk eksamen-med-fasit fra del 5. **Datalekkasje** (*data leakage*) er når informasjon fra testdataene sniker seg inn i treningen eller i forbehandlingen. Da er testdataene ikke lenger «usette», og testresultatet blir **for godt** til å være sant. Du måler ikke lenger hvordan modellen gjør det på helt nye data.

    Hvor kan det skje med en skaler? Tenk på skaleren som en **linjal**. `fit` lager linjalen: den finner $x_{\min}$ og $x_{\max}$ (eller snitt og standardavvik). `transform` måler med linjalen. Regelen er:

    > **Linjalen lages én gang, av treningsdataene. Deretter måler du alt, både trening og test, med den samme linjalen.**

    Det gir to måter å gjøre feil på:

    1. **Fit på hele datasettet før splitten.** Da er $x_{\min}$ og $x_{\max}$ regnet ut med testdataene inkludert. Linjalen «vet» hvor testdataene ligger. Det er lekkasje.
    2. **`fit` eller `fit_transform` på testdataene.** Da lages en **ny** linjal av testdataene. Testdataene brukes til å tilpasse forbehandlingen, og den samme alderen får et annet tall enn modellen lærte på (se figur 6).

    Ærlig talt: med en enkel `MinMaxScaler` er den målte effekten av lekkasje ofte liten. Men med kraftigere forbehandling (PCA, utvalg av features, valg av hyperparametre) kan den bli stor, og regelen er den samme. På eksamen er disse alternativene **alltid** feil.

    ### 7.2 Oppskriften i kode

    1. Splitt først (`train_test_split`).
    2. `fit` skaleren **bare** på `X_train`.
    3. `transform` både `X_train` og `X_test` med **samme** skaler.

    (`scaler.fit_transform(X_train)` er en snarvei for steg 2 og 3 på treningsdata, og er helt greit. Bare aldri på testdata.)
    """)
    return


@app.cell
def _(X_test, X_train):
    from sklearn.preprocessing import MinMaxScaler

    scaler = MinMaxScaler()
    scaler.fit(X_train)  # 1) lag linjalen: lær min og maks fra TRENINGSdata
    X_train_scaled = scaler.transform(X_train)  # 2) mål treningsdata med linjalen
    X_test_scaled = scaler.transform(X_test)  # 3) mål testdata med SAMME linjal

    pd.DataFrame(
        {
            "min lært fra train": scaler.data_min_,
            "maks lært fra train": scaler.data_max_,
            "skalert test: laveste": X_test_scaled.min(axis=0),
            "skalert test: høyeste": X_test_scaled.max(axis=0),
        },
        index=X_train.columns,
    ).round(3)
    return X_test_scaled, X_train_scaled


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    De to første kolonnene er det skaleren lærte. De to siste viser at skalerte testdata **kan** havne litt utenfor $[0,1]$ hvis en testverdi er mindre enn treningsminimum eller større enn treningsmaksimum. Det er riktig oppførsel, ikke en feil (spørsmål 6.2).

    Og her er hele oppskriften fra data til testresultat. Modellen, logistisk regresjon, lærer du i notatbok 02:
    """)
    return


@app.cell
def _(X_test_scaled, X_train_scaled, y_test, y_train):
    from sklearn.linear_model import LogisticRegression

    model = LogisticRegression()
    model.fit(X_train_scaled, y_train)  # modellen lærer bare av treningsdata
    test_accuracy = np.mean(model.predict(X_test_scaled) == y_test)  # testdata brukes én gang, til slutt
    print("Andel riktige på testdata (accuracy):", round(test_accuracy, 3))
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    **Sjekkliste for å lese kode** (slik eksamen spør):

    | Kode | Riktig? | Hvorfor |
    |---|---|---|
    | `scaler.fit(X_train)` + `scaler.transform(X_test)` | ✔ | Linjalen fra train brukes på test. |
    | `scaler.fit_transform(X_train)` | ✔ | Snarvei for `fit` + `transform` på **treningsdata**. |
    | `scaler.fit_transform(X_test)` eller `StandardScaler().fit_transform(X_test)` | ✘ | Lager en ny linjal av testdata. Ikke «samme skalering». |
    | `scaler.fit(X_test)` | ✘ | Overskriver linjalen fra train med en linjal fra test. Og `fit` returnerer skaler-objektet, ikke skalerte data. |
    | `scaler.fit(X)` før `train_test_split` | ✘ | Lekkasje: min og maks er regnet med testdataene. |
    | Én skaler for train og en egen for test | ✘ | To forskjellige linjaler. Den for test er fittet på testdata. |
    | Fit på test og bruk den på train | ✘ | Baklengs: testdata skal aldri brukes til å tilpasse noe. |

    **Kjennetegn på feil kode:** `X_test` står inne i `fit(...)` eller `fit_transform(...)`, eller `fit` kalles før `train_test_split`.

    Figuren under viser hvorfor en ny linjal for testdata er feil, med fire testpassasjerer på 16, 40, 62 og 70 år:
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack([
        ruler_figure(),
        mo.md(r"""
    *Figur 6.* Følg passasjeren på **40 år**. Med linjalen fra train blir 40 år til $0{,}73$, akkurat som en 40-åring i treningsdataene ville blitt, og modellen tolker tallet riktig. Med en ny linjal fra testdata blir den samme passasjeren $0{,}44$. Men for modellen betyr $0{,}44$ omtrent $0{,}44\cdot52+2\approx25$ år, fordi det var linjalen den lærte. Modellen tror at en 40-åring er 25 år gammel. (De bleke blå punktene nederst er treningsdataene slik modellen lærte dem.)
    """),
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 7.3 Det samme mønsteret overalt

    `fit`/`transform`-regelen gjelder **alt** som lærer en omregning fra data, ikke bare skalere:

    - `PolynomialFeatures` (lager nye features som $x^2$, notatbok 04). Notatene s. 23: «Det er viktig at vi ikke lager (`.fit`) transformasjonen på testdataene.»
    - **PCA** (krymper data til færre dimensjoner, notatbok 09). Notatene s. 51 gjør det riktig: `pca.fit(X_train)` og `pca.transform(X_test)`.
    - **t-SNE** og **DBSCAN** (notatbok 08–09) har **ingen** `transform` for nye data i det hele tatt, så der finnes ikke noe «riktig» `transform` på testdata.

    **En liten feil i notatene.** I MNIST-koden på s. 52 står det `pca.fit(x_train)` etterfulgt av `pca.fit_transform(x_test)`. Riktig er `pca.transform(x_test)`. Med `fit_transform` blir PCA fittet på nytt på testdataene. Notatene advarer selv mot dette på s. 51, så bruk regelen, ikke den kodelinjen.

    I **prosjekt 1** standardiserte du med gjennomsnittet og standardavviket fra treningsdata «for å unngå lekkasje». Det er nøyaktig denne regelen, bare skrevet for hånd.
    """)
    return


@app.cell(hide_code=True)
def _():
    exam_trap(r"""
    `fit_transform(X_test)` og «fit på hele datasettet før splitt» er **alltid** feil. Begge dukker opp som distraktorer, ofte med en begrunnelse som høres fornuftig ut: «slik at preprosesseringen tilpasses testdataene» eller «for å sikre konsistent skalering». Konsistent skalering får du nettopp ved å bruke **samme** skaler (fittet på train) på begge. Og husk at eksamen kan bruke `StandardScaler` i stedet for `MinMaxScaler`: regelen er den samme.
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
            "X_test_s = mm.transform(X_test)": r"`mm` har allerede lært min og maks fra treningsdata. `transform` bruker den samme linjalen på testdata.",
            "X_test_s = mm.fit_transform(X_test)": r"`fit_transform` på testdata lærer nye min- og maksverdier fra **testsettet**. Det overskriver linjalen fra train, og samme verdi får et annet tall enn modellen lærte på.",
            "X_test_s = MinMaxScaler().fit(X_test).transform(X_test)": r"Dette er bare `fit_transform` på testdata skrevet i to steg, med en ny skaler. Ny linjal fra testdata: feil.",
            "X_test_s = (X_test - X_test.min()) / (X_test.max() - X_test.min())": r"Formelen er riktig, men min og maks er hentet fra **testdata**. Det er å fitte på testdata for hånd. Bruk treningsdataens min og maks.",
        },
        correct="X_test_s = mm.transform(X_test)",
    )
    quiz_7_2 = mc_quiz(
        {
            "Skaleren har sett testdataene, så testresultatet kan bli for optimistisk": r"`fit_transform(X)` kjøres **før** splitten, så min og maks er regnet med testpunktene. Testdataene har påvirket forbehandlingen. Det er datalekkasje.",
            "Ingenting: alle data får nøyaktig samme skalering, og det er det vi vil": r"Samme skalering for alle er riktig, men linjalen må lages **bare** av treningsdata. Det er denne «konsistent skalering»-tanken som er distraktoren i E25 1.1.",
            "MinMaxScaler kan ikke brukes sammen med logistisk regresjon": r"Det går fint. Problemet er **rekkefølgen**: skaleren fittes før splitten.",
            "train_test_split må alltid kalles før man importerer MinMaxScaler": r"Rekkefølgen på `import`-linjene spiller ingen rolle. Det som teller, er at `fit` skjer **etter** splitten og **bare** på treningsdata.",
        },
        correct="Skaleren har sett testdataene, så testresultatet kan bli for optimistisk",
    )
    quiz_7_3 = mc_quiz(
        {
            "Minste og største verdi av hver feature i treningsdataene": r"Det er alt `MinMaxScaler` trenger for formelen $x'=(x-x_{\min})/(x_{\max}-x_{\min})$. De lagres som `data_min_` og `data_max_`.",
            "Gjennomsnitt og standardavvik for hver feature": r"Det er det `StandardScaler` lærer. `MinMaxScaler` trenger minimum og maksimum.",
            "Vektene w og b i modellen": r"Vekter lærer **modellen** i `model.fit(...)`. Skaleren er bare en forbehandler; den vet ingenting om target.",
            "De skalerte treningsdataene": r"`fit` lærer bare tallene den trenger og returnerer selve skaler-objektet. Skalerte data får du først med `transform`.",
        },
        correct="Minste og største verdi av hver feature i treningsdataene",
    )
    return quiz_7_1, quiz_7_2, quiz_7_3


@app.cell(hide_code=True)
def _(quiz_7_1):
    quiz_block(
        r"""**Spørsmål 7.1.** Du har kjørt

    ```python
    mm = MinMaxScaler()
    X_train_s = mm.fit_transform(X_train)
    ```

    Hvilken linje skalerer testdataene riktig?""",
        quiz_7_1,
    )
    return


@app.cell(hide_code=True)
def _(quiz_7_2):
    quiz_block(
        r"""**Spørsmål 7.2.** Hva er galt med denne koden?

    ```python
    X_scaled = MinMaxScaler().fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y)
    model = LogisticRegression().fit(X_train, y_train)
    ```
    """,
        quiz_7_2,
    )
    return


@app.cell(hide_code=True)
def _(quiz_7_3):
    quiz_block(r"**Spørsmål 7.3.** Hva **lærer** `MinMaxScaler` når du kaller `scaler.fit(X_train)`?", quiz_7_3)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Eksamenstrening

    Her er **alle** eksamensspørsmålene om dette temaet fra 2024 og 2025, med de ekte svaralternativene, og noen nye i samme stil. Svar som på eksamen: les alle alternativene før du velger, og se etter ord som «alltid», «hele datasettet» og «tilpasses testdataene».

    **Strategitips** (Emnekart §17): I 2025 ga riktig svar $+2{,}5$ og feil svar $-0{,}83$. Blind gjetting lønner seg da ikke i snitt, men kan du stryke ett alternativ med sikkerhet, lønner det seg å svare. Disse spørsmålene skal du ikke trenge å gjette på.
    """)
    return


@app.cell(hide_code=True)
def _():
    exam_1 = mc_quiz(
        {
            "Transformer de kategoriske variablene Region og Paid_user til numeriske verdier før trening": r"Logistisk regresjon regner $z=\mathbf w\cdot\mathbf x+b$, så alle features må være tall. `Paid_user` (yes/no) kan bli 0/1, og `Region` (5 verdier) bør one-hot-kodes. Dette er både **korrekt** og **nødvendig**.",
            "Normaliser Converted slik at gjennomsnittet er 0 før trening": r"`Converted` er **target**, og target i klassifisering skal være klassene 0 og 1. Modellen gir en sannsynlighet som sammenlignes med 0 eller 1. Normalisert target ville ikke lenger vært klasser.",
            "Tilpass skaleringen av Daily_usage på hele datasettet for å sikre konsistent skalering": r"«Hele datasettet» betyr at testdataene er med når skaleren fittes: **datalekkasje**. Konsistent skalering får du ved å fitte på train og bruke `transform` på test.",
            "Fjern alle kategoriske variabler fordi logistisk regresjon kun støtter numeriske input": r"Halvt sant: modellen trenger tall. Men løsningen er å **enkode** variablene, ikke å kaste dem. Da mister du informasjon.",
        },
        correct="Transformer de kategoriske variablene Region og Paid_user til numeriske verdier før trening",
    )
    exam_2 = mc_quiz(
        {
            "Tilpass skaleringen på hele datasettet, og splitt deretter i trening og test": r"Da er min og maks regnet ut med testdataene inkludert. Testdataene har påvirket forbehandlingen: **lekkasje**.",
            "Tilpass skaleringen kun på testdatasettet, og bruk den deretter på treningsdatasettet": r"Baklengs. Testdata skal aldri brukes til å tilpasse noe, verken modell eller forbehandling.",
            "Splitt datasettet i trening og test, tilpass skaleringen kun på treningsdatasettet, og bruk den på testdatasettet": r"Oppskriften: splitt, `fit` på train, `transform` på test. Én linjal, laget av treningsdata.",
            "Tilpass separate skaleringer uavhengig på treningsdatasettet og testdatasettet": r"To linjaler: samme verdi får forskjellige tall i train og test, og skaleren for test er fittet på testdata. Feil på to måter.",
        },
        correct="Splitt datasettet i trening og test, tilpass skaleringen kun på treningsdatasettet, og bruk den på testdatasettet",
    )
    exam_3 = mc_quiz(
        {
            "Scaler.transform(x_test), der Scaler-objektet først ble tilpasset på treningsdataene.": r"Riktig mønster: skaleren er fittet på train, og testdata bare transformeres.",
            "Scaler.fit(x_test), slik at Scaler-objektet kan gjenbrukes": r"`fit` på testdata tilpasser skaleren til **testsettet**, og den returnerer ikke engang skalerte data. Begrunnelsen «kan gjenbrukes» er et lokkemiddel.",
            "Scaler().fit_transform(x_test), slik at preprosesseringen tilpasses til testdataene før disse transformeres": r"Forbehandlingen skal **ikke** tilpasses testdataene. Det er nettopp definisjonen på å bruke testdata til tilpasning.",
        },
        correct="Scaler.transform(x_test), der Scaler-objektet først ble tilpasset på treningsdataene.",
    )
    exam_4 = mc_quiz(
        {
            "X_test_scaled = StandardScaler().fit_transform(X_test)": r"En **ny** `StandardScaler` fittes på testdata og får testsettets snitt og standardavvik. Det er ikke «samme skalering».",
            "X_test_scaled = X_test / X_train.mean(axis=0)": r"`StandardScaler` trekker fra snittet **og** deler på standardavviket. Å dele på snittet er en helt annen omregning.",
            "X_test_scaled = scaler.transform(X_test)": r"`scaler` har lært snitt og standardavvik fra `X_train`. `transform` bruker de samme tallene på testdata.",
            "X_test_scaled = scaler.fit(X_test)": r"Dobbelt feil: `fit` overskriver det skaleren lærte fra train med tall fra test, og `fit` returnerer skaler-objektet, ikke skalerte data.",
        },
        correct="X_test_scaled = scaler.transform(X_test)",
    )
    exam_5 = mc_quiz(
        {
            "numpy.random.separate(X, y)": r"Den funksjonen finnes ikke. `numpy.random` lager tilfeldige tall, men har ingen ferdig train/test-splitt.",
            "sklearn.model_selection.train_test_split(X, y)": r"Notatene s. 10 og 25: `train_test_split` fra `sklearn.model_selection`. Den gir `X_train, X_test, y_train, y_test`.",
            "pandas.Series.split_dataset(X, y)": r"Finnes ikke. pandas har mye, men ikke en slik funksjon.",
            "matplotlib.pyplot.partition(X, y)": r"`matplotlib` er et bibliotek for **plotting**. Det deler ikke data.",
        },
        correct="sklearn.model_selection.train_test_split(X, y)",
    )
    exam_6 = mo.ui.number(label=r"$x'=$")
    exam_7 = mo.ui.number(label="Antall rader =")
    exam_8 = mc_quiz(
        {
            "Fitte StandardScaler på X_train og bruke transform på X_test": r"Dette er den riktige oppskriften. Testdataene brukes bare til å bli transformert, ikke til å tilpasse noe.",
            "Velge tredybden som gir best score på testsettet": r"Da er testsettet brukt til å velge en hyperparameter. Testresultatet blir for optimistisk. Bruk valideringsdata (del 5.2).",
            "Fitte PCA på hele datasettet før train_test_split": r"Samme feil som med skaleren: PCA lærer retninger fra testdataene også. Lekkasje.",
            "Kjøre MinMaxScaler().fit_transform(X_test) før evalueringen": r"Ny skaler fittet på testdata. Testdataene brukes til å tilpasse forbehandlingen.",
        },
        correct="Fitte StandardScaler på X_train og bruke transform på X_test",
    )
    exam_9 = mc_quiz(
        {
            "Min–maks-skalering av featurene": r"Tabell 8 (s. 31): trær deler dataene med terskler, så skalering er ikke nødvendig. (Det skader ikke heller.)",
            "Å gjøre tekstkategorier om til tall": r"sklearn sine trær regner også med tall, så tekst må fortsatt enkodes. Det er skalering trær ikke trenger.",
            "Å dele i trenings- og testdata": r"Alle modeller trenger usette testdata for å måle generalisering. Det har ingenting med modelltypen å gjøre.",
            "Å fjerne PassengerId": r"Et løpenummer er like uten informasjon for et tre. Et tre kan til og med lage splitter på det som bare passer på treningsdataene.",
        },
        correct="Min–maks-skalering av featurene",
    )
    exam_10 = mc_quiz(
        {
            "(3, male, 35)": r"Rad 5 i tabellen: Pclass $3$, Sex male, Age $35$. Target $y^{(5)}=0$ er **ikke** med i $\mathbf x^{(5)}$.",
            "(3, male, 35, 0)": r"Den siste verdien er target $y^{(5)}$. Fet $\mathbf x$ inneholder bare features.",
            "(3, female, 26)": r"Det er $\mathbf x^{(3)}$. Indeksen oppe er radnummeret, og her spørres det om rad 5.",
            "Alle verdiene i kolonne 5": r"Det finnes bare 3 feature-kolonner, og kolonner skrives med indeks **nede**: $x_j$. Oppe = rad.",
        },
        correct="(3, male, 35)",
    )
    exam_11 = mc_quiz(
        {
            "Formen på fordelingen kan forsvinne fordi hver bin samler for mange datapunkter": r"Notatene s. 5: er det vanskelig å se en form, har du ofte for få bins. Detaljer, som at barn oftere overlevde, smelter sammen.",
            "Histogrammet blir hakkete fordi hver bin har for få datapunkter": r"Hakkete blir det med **for mange** bins, ikke for få.",
            "Gjennomsnittet av variabelen endres": r"Antall bins endrer bare hvordan fordelingen **vises**. Selve dataene og gjennomsnittet er de samme.",
            "Det spiller ingen rolle; histogrammet ser likt ut uansett antall bins": r"Prøv glidebryteren i figur 4: inntrykket endrer seg mye. Det finnes ingen fast regel for antall bins.",
        },
        correct="Formen på fordelingen kan forsvinne fordi hver bin samler for mange datapunkter",
    )
    exam_12 = mc_quiz(
        {
            "Testsettet er brukt til å velge modellen, så 0,91 er sannsynligvis for optimistisk": r"Når testsettet brukes til å velge blant 10 modeller, er det ikke lenger «usett». Den beste av 10 er delvis heldig på akkurat disse testdataene. Velg på valideringsdata, og test til slutt.",
            "Ingenting; høyest testscore betyr best modell": r"Den velger riktignok den som passer best til **dette** testsettet, men da kan du ikke bruke det samme tallet som et ærlig mål på nye data.",
            "Problemet er at hun burde valgt på treningsscore i stedet": r"Treningsscore premierer modeller som pugger treningsdataene (overtilpasning). Riktig er en egen **valideringsdel**.",
            "Problemet er bare at 10 dybder er for få å prøve": r"Antall forsøk er ikke problemet. Problemet er **hvilke data** som brukes til å velge.",
        },
        correct="Testsettet er brukt til å velge modellen, så 0,91 er sannsynligvis for optimistisk",
    )
    return (
        exam_1,
        exam_10,
        exam_11,
        exam_12,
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
    quiz_block(
        r"""**E1.** *(Eksamen 2025, oppgave 1.1)* Du har et datasett som inneholder:

    - *Region* (kategorisk, 5 mulige verdier)
    - *Daily_usage* (kontinuerlig)
    - *Paid_user* (kategorisk, verdier = {yes, no})
    - *Converted* (target, {0,1})

    Du planlegger å trene en logistisk regresjonsmodell. Hvilket av følgende preprosesseringssteg er **korrekt** og **nødvendig**?""",
        exam_1,
    )
    return


@app.cell(hide_code=True)
def _(exam_2):
    quiz_block(
        r"**E2.** *(Eksamen 2025, oppgave 1.4)* Hvis du bruker min–maks-skalering på en feature $x$, hva er riktig måte å utføre skaleringen på når du trener og evaluerer en modell?",
        exam_2,
    )
    return


@app.cell(hide_code=True)
def _(exam_3):
    quiz_block(
        r"**E3.** *(Eksamen 2024, oppgave 4)* Du har laget en maskinlæringsmodell, og skal nå teste den. Hvilken av disse funksjonene vil du bruke til å preprosessere testdataene? (På eksamen var det bare tre alternativer her.)",
        exam_3,
    )
    return


@app.cell(hide_code=True)
def _(exam_4):
    quiz_block(
        r"""**E4.** *(Eksamen 2025, oppgave 10.1)* Du har trent en modell med koden under. Du ønsker nå å evaluere modellen på `X_test`.

    ```python
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    scaler.fit(X_train)
    X_train_scaled = scaler.transform(X_train)
    ```

    Hvilken kodelinje bruker samme skalering på testdataene?""",
        exam_4,
    )
    return


@app.cell(hide_code=True)
def _(exam_5):
    quiz_block(
        r"**E5.** *(Eksamen 2025, oppgave 10.3)* Du ønsker å splitte datasettet i en treningsdel og en testdel. Hvilken funksjon gjør dette?",
        exam_5,
    )
    return


@app.cell(hide_code=True)
def _(exam_6):
    calc_block(
        r"**E6.** *(Ny)* En `MinMaxScaler` er fittet på treningsaldrene $22, 38, 26, 35, 35, 54, 2, 27$. En testpassasjer er $80$ år. Hva blir den skalerte alderen?",
        exam_6, 1.5, 0.005,
        r"""
    Fra treningsdata: $x_{\min}=2$ og $x_{\max}=54$, så spennet er $52$.

    $$x'=\frac{80-2}{54-2}=\frac{78}{52}=1{,}5 .$$

    Større enn 1 fordi passasjeren er eldre enn alle i treningsdataene. Det er riktig. Svarte du $1$? Da fittet du skaleren på nytt slik at $80$ ble ny maksimum, og det er nettopp lekkasjefeilen.
    """,
        hint="Bruk min og maks fra treningsdataene, ikke fra testpassasjeren.",
    )
    return


@app.cell(hide_code=True)
def _(exam_7):
    calc_block(
        r"**E7.** *(Ny)* Et datasett har 1000 rader. `Age` mangler i 150 rader og `Embarked` mangler i 20 rader. I 5 av radene mangler **begge**. Ingen andre verdier mangler. Hvor mange rader er igjen etter `df.dropna()`?",
        exam_7, 835, 0.5,
        r"""
    `dropna()` fjerner hver rad der **minst én** verdi mangler. Hvor mange slike rader er det? De 5 radene der begge mangler, er talt med i både 150 og 20, så de må bare trekkes fra én gang:

    $$150+20-5=165 \text{ rader med minst én manglende verdi.}$$

    $$1000-165=835 .$$

    Fikk du $830$? Da talte du de 5 radene to ganger.
    """,
        hint="Hvor mange rader har minst én manglende verdi? Pass på radene som er talt med to ganger.",
    )
    return


@app.cell(hide_code=True)
def _(exam_8):
    quiz_block(r"**E8.** *(Ny)* Hvilken av disse er **ikke** datalekkasje?", exam_8)
    return


@app.cell(hide_code=True)
def _(exam_9):
    quiz_block(
        r"**E9.** *(Ny)* Du bytter fra logistisk regresjon til et beslutningstre. Hvilket preprosesseringssteg er ikke lenger nødvendig?",
        exam_9,
    )
    return


@app.cell(hide_code=True)
def _(exam_10):
    quiz_block(r"**E10.** *(Ny)* Bruk Titanic-tabellen i del 2.2. Hva er $\mathbf x^{(5)}$?", exam_10)
    return


@app.cell(hide_code=True)
def _(exam_11):
    quiz_block(r"**E11.** *(Ny)* Hva skjer typisk hvis du velger **for få** bins i et histogram?", exam_11)
    return


@app.cell(hide_code=True)
def _(exam_12):
    quiz_block(
        r"**E12.** *(Ny)* En student trener beslutningstrær med 10 ulike dybder, velger den som gir best accuracy på **testsettet**, og rapporterer den: $0{,}91$. Hva er problemet?",
        exam_12,
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Det viktigste å huske

    - **Maskinlæring** = å lære en regel fra eksempler i stedet for å skrive den selv. **Veiledet** læring har fasit (target), **uveiledet** har ingen fasit, **reinforcement learning** lærer av belønning, og **forklarbar AI** forklarer en ferdig modell.
    - **Rader** er datapunkter, **kolonner** er features, **target** er kolonnen vi vil gjette. $\mathbf x^{(i)}$ er rad $i$, $x^{(i)}_j$ er feature $j$ i rad $i$, $y^{(i)}$ er target. Oppe = hvem, nede = hva.
    - **Kvalitative** variabler er kategorier, **kvantitative** er tall du kan regne med. Tekstkategorier må **enkodes** (`LabelEncoder`, one-hot), ikke fjernes.
    - `dropna()` fjerner rader med minst én manglende verdi. `PassengerId` og `Name` fjernes fordi de ikke sier noe nyttig om passasjeren.
    - **Bar-plott** viser snitt per kategori (snitt av 0/1 = andel). **Histogram** viser fordeling; for mange bins gir hakkete bilde, for få skjuler formen.
    - **Trening** til å lære, **validering** til å velge hyperparametre, **test** bare til den endelige målingen. `train_test_split(X, y)` gir `X_train, X_test, y_train, y_test`.
    - **Min–maks:** $x'=(x-x_{\min})/(x_{\max}-x_{\min})$. **Standardisering:** $x'=(x-\bar x)/s$. Skaler features for gradientbaserte modeller, **ikke** for trær, og **aldri** target i klassifisering.
    - **Regelen:** splitt først, `fit` **bare** på `X_train`, `transform` på både train og test. `fit_transform(X_test)` og «fit på hele datasettet» er alltid feil (datalekkasje).

    ## Sjekkliste (Emnekart §3)

    Kryss av når du klarer punktet uten å se på eksemplene:

    - [ ] Jeg kan skille features, datapunkter og target, og skrive $\mathbf x^{(i)}=(x^{(i)}_1,\dots,x^{(i)}_n)$ og $y^{(i)}$ (del 2.1–2.2, spørsmål 2.1 og 2.3, E10).
    - [ ] Jeg kan skille kvalitative og kvantitative variabler, og si hvorfor kategoriske strenger må gjøres om til tall før logistisk regresjon (del 2.3 og 3.3, spørsmål 2.2 og 3.3, E1).
    - [ ] Jeg kan forklare hva `dropna()`, `LabelEncoder` og `MinMaxScaler` gjør, og hvorfor `PassengerId` og `Name` fjernes (del 3 og 6.2, spørsmål 3.1, 3.2 og 7.3, E7).
    - [ ] Jeg kan oppskriften for min–maks: splitt først, fit **bare** på treningsdata, `transform` på testdata (del 7, spørsmål 6.2 og 7.2, E2, E6, E8).
    - [ ] Jeg velger `scaler.transform(X_test)` og avviser `fit_transform(X_test)`, `StandardScaler().fit_transform(X_test)` og «fit på hele datasettet før splitt» (del 7.2, spørsmål 7.1, E3, E4).
    - [ ] Jeg kan forklare hvorfor target ikke skal normaliseres, og at skalering hjelper gradientbaserte modeller, men ikke trær (del 6.1 og 6.3, spørsmål 6.3, E1, E9).
    - [ ] Jeg velger `sklearn.model_selection.train_test_split(X, y)` for å dele data (del 5, spørsmål 5.2, E5, E12).
    - [ ] Jeg kan tolke et bar-plott og et histogram, og forklare hvorfor antall bins endrer inntrykket (del 4, spørsmål 4.1–4.2, E11).

    Fra Emnekart §1: jeg kan forklare de tre familiene av maskinlæring og hvor eksamenspoengene ligger (del 1, spørsmål 1.1–1.2).

    ## Neste steg

    Gå videre til **`02_logistisk_regresjon_og_gradient_descent.py`** (Emnekart §4). Der bygger du modellen vi brukte i del 7: logistisk regresjon. Du får se hvorfor features skal være tall og på samme skala, når vektene $\mathbf w$ og $b$ læres med gradient descent. Train/test-skillet fra denne notatboken kommer tilbake i **03** (evaluering) og **04** (validering, kryssvalidering og overtilpasning), og `fit`/`transform`-regelen kommer tilbake med `PolynomialFeatures` (04) og PCA (09).
    """)
    return


if __name__ == "__main__":
    app.run()
