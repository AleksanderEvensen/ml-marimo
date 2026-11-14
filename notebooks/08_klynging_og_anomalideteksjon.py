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
    # 08 Klynging og anomalideteksjon: å sortere uten fasit

    Til nå har alle modellene hatt en **fasit** å lære av: overlevde passasjeren eller ikke, hvilken klasse er bildet. Nå tar vi bort fasiten. Vi har bare dataene, og spør: **finnes det grupper her?** og **er det noe som ikke passer inn?** Det er uveiledet læring.

    Dette er det **største enkelttemaet på eksamen**: 11 av 79 spørsmål i 2024 og 2025 (14 %). Spørsmålene er stort sett «forstår du ideen?», men med lure distraktorer. Derfor øver vi mye her.

    **Hva lærer du her?**

    - Hva **klynging** (*clustering*) er, og de fire kategoriene av klyngealgoritmer: sentroidebasert, tetthetsbasert, fordelingsbasert og hierarkisk (eksamen 2024, oppgave 22).
    - **k-means**: algoritmen, stoppkriteriet, og at den minimerer **summen av kvadrerte avstander** (inertia), ikke silhouette (eksamen 2025, oppgave 6.1). Du regner én hel runde for hånd.
    - **Initialisering**: hvorfor tilfeldig start ofte går galt ($k!/k^k$), og hvordan **farthest-first** og **k-means++** hjelper (eksamen 2025, oppgave 6.2).
    - Å **velge $k$** med inertia, **silhouette** og **Calinski–Harabasz**, og hvorfor de kan være uenige (eksamen 2025, oppgave 6.3).
    - **Når k-means virker** og når den feiler, selv med riktig $k$ (eksamen 2024, oppgave 29).
    - **DBSCAN**: $\varepsilon$, `min_samples`, kjernepunkter, kantpunkter og støy, og å **lese en DBSCAN-figur** (eksamen 2024, oppgave 27 og 30; eksamen 2025, oppgave 6.4).
    - k-means mot DBSCAN, og hvorfor **begge svikter i høye dimensjoner**.
    - **Anomalideteksjon** med k-means, DBSCAN og **Isolation Forest**, og hva «mange falske positive» betyr (eksamen 2024, oppgave 21 og 23; eksamen 2025, oppgave 7.4).

    | | |
    |---|---|
    | **Emnekart** | §11 «Klynging og anomalideteksjon» (alle punktene i sjekklisten). Hull nr. 14 og 15 i §18, feil nr. 10, 11 og 12 i §19. |
    | **Notatene** | s. 43–47 (kap. 3.1: k-means, initialisering, metrikker, DBSCAN, kategorier, dimensjonsforbannelsen igjen) og s. 54–55 (kap. 3.3: anomalideteksjon). |
    | **Forkunnskaper** | `00_forkunnskaper.py`: avstand og vektorer (del 4), gjennomsnitt og **persentiler** (del 5.3), fakultet $n!$ (del 6). `03_evaluering_og_ubalanserte_data.py`: **falske positive** (del 2). `05_bayes_naiv_bayes_dimensjonsforbannelsen.py`: dimensjonsforbannelsen og konsentrasjon av avstander (del 5.3). `06_beslutningstraer_og_ensembler.py`: beslutningstrær og random forest (del 1 og 9). |
    | **Eksamensvekt** | 11 av 79 spørsmål (14 %), det største enkelttemaet. Ingen regneoppgaver på eksamen så langt, men tallregning er den raskeste veien til å forstå ideene. |

    **Slik fungerer quizene.** Etter hver del kommer noen korte spørsmål. Velger du et alternativ, får du straks vite om det er riktig, **og hvorfor**. Prøv gjerne de gale alternativene også: forklaringene viser de vanligste misforståelsene, og det er akkurat dem eksamen prøver å lure deg med. På regneoppgaver skriver du inn et tall (bruk punktum som desimaltegn, f.eks. `0.75`) og kan åpne «Vis løsning» for utregningen steg for steg. Helt til slutt kommer en **eksamenstrening** med alle de ekte eksamensspørsmålene om klynging og anomalier.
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
def mc_quiz_accepted(options, correct, accepted):
    """Like mc_quiz, for exam questions where the sensor also accepted other options.

    accepted: option texts (keys of `options`) that were accepted at grading but
        are not the official key. The radio value is (status, explanation) with
        status "right" | "accepted" | "wrong". Show it with quiz_block_accepted.
    """
    if correct not in options or any(a not in options for a in accepted):
        raise ValueError("correct/accepted must be keys of options")
    status = lambda t: "right" if t == correct else ("accepted" if t in accepted else "wrong")
    return mo.ui.radio(
        options={text: (status(text), options[text]) for text in shuffled_options(options)},
        label="Velg ett svar:",
    )


@app.function(hide_code=True)
def quiz_block_accepted(question, radio):
    """Question + radio + three-way feedback (right / accepted at grading / wrong)."""
    if radio.value is None:
        feedback = mo.callout(mo.md("Velg et svar for å få tilbakemelding."), kind="neutral")
    else:
        status, explanation = radio.value
        head, kind = {
            "right": ("**Riktig!** ", "success"),
            "accepted": ("**Godkjent ved sensur, men ikke fasitsvaret.** ", "info"),
            "wrong": ("**Ikke helt.** ", "warn"),
        }[status]
        feedback = mo.callout(mo.md(head + explanation), kind=kind)
    return mo.vstack([mo.md(question), radio, feedback])


@app.function(hide_code=True)
def sq_dist(p, q):
    """Squared Euclidean distance d² = Σ (p_j − q_j)² (notes p. 43)."""
    return float(np.sum((np.asarray(p, float) - np.asarray(q, float)) ** 2))


@app.function(hide_code=True)
def km_assign(X, C):
    """k-means assignment step: index of the nearest centroid (squared distance) for each row of X."""
    return ((X[:, None, :] - C[None, :, :]) ** 2).sum(-1).argmin(1)


@app.function(hide_code=True)
def km_update(X, labels, C):
    """k-means update step: each centroid moves to the mean of its points (an empty cluster keeps its old centroid)."""
    return np.array([X[labels == j].mean(0) if np.any(labels == j) else C[j] for j in range(len(C))])


@app.function(hide_code=True)
def inertia(X, C, labels):
    """Inertia / SSE: sum of squared distances from each point to its assigned centroid."""
    return float(((X - C[labels]) ** 2).sum())


@app.function(hide_code=True)
def km_init(X, k, method, seed):
    """Initial centroids. method: 'random' (k random data points), 'farthest'
    (farthest-first / maximin) or 'kmeans++' (sample ∝ squared distance to nearest centroid).
    The first centroid is a random data point in all three."""
    rng = np.random.default_rng(seed)
    if method == "random":
        return X[rng.choice(len(X), k, replace=False)].copy()
    C = [X[rng.integers(len(X))]]
    for _ in range(k - 1):
        d2 = ((X[:, None, :] - np.array(C)[None, :, :]) ** 2).sum(-1).min(1)
        if method == "farthest":
            C.append(X[np.argmax(d2)])
        else:
            C.append(X[rng.choice(len(X), p=d2 / d2.sum())])
    return np.array(C, dtype=float)


@app.function(hide_code=True)
def km_states(X, C0, max_iter=50):
    """Run k-means from C0 and record every half-step for the step-by-step figure.
    Each state: dict(phase='init'|'assign'|'move'|'done', C, labels, changed, inertia)."""
    states = [dict(phase="init", C=C0, labels=None, changed=None, inertia=None)]
    C, prev = C0, None
    for _ in range(max_iter):
        lab = km_assign(X, C)
        changed = None if prev is None else int((lab != prev).sum())
        if changed == 0:
            states.append(dict(phase="done", C=C, labels=lab, changed=0, inertia=inertia(X, C, lab)))
            break
        states.append(dict(phase="assign", C=C, labels=lab, changed=changed, inertia=inertia(X, C, lab)))
        C = km_update(X, lab, C)
        states.append(dict(phase="move", C=C, labels=lab, changed=None, inertia=inertia(X, C, lab)))
        prev = lab
    return states


@app.function(hide_code=True)
def km_final_inertia(X, C0):
    """Final inertia of plain k-means started from C0."""
    C, prev = C0, None
    for _ in range(100):
        lab = km_assign(X, C)
        if prev is not None and np.array_equal(lab, prev):
            break
        C, prev = km_update(X, lab, C), lab
    return inertia(X, C, lab)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 1. Uveiledet læring: å sortere uten fasit

    ### 1.1 Fra veiledet til uveiledet

    Tenk deg at du får en stor eske med blandede LEGO-klosser, men **uten bruksanvisning og uten bilde på esken**. Ingen forteller deg hvilke grupper som er «riktige». Likevel kan du sortere: like farger sammen, like former sammen. Det er **uveiledet læring** (*unsupervised learning*): å finne mønstre i data **uten targets**, altså uten fasit (notatene s. 43).

    Notatene deler uveiledet læring i tre typer, og denne notatboken handler om to av dem:

    | Type | Spørsmålet den svarer på | Hvor |
    |---|---|---|
    | **Klynging** (*clustering*) | Hvilke punkter hører sammen i grupper? | her, del 1–7 |
    | **Dimensjonsreduksjon** (*dimensionality reduction*) | Kan vi beskrive dataene med færre tall? | `09_pca_og_tsne.py` |
    | **Anomalideteksjon** (*outlier / anomaly detection*) | Hvilke punkter ligner ikke på resten? | her, del 8 |

    ### 1.2 Klynging er «klassifisering uten labels»

    Notatene (s. 43) beskriver klynging som **«klassifisering uten labels»**. I klassifisering (02) vet vi klassen til hvert treningspunkt, og modellen lærer en grense. I klynging har vi bare punktene, og algoritmen må selv finne grupper der **like punkter havner sammen**. Gruppene kalles **klynger** (*clusters*).

    For å finne «like» punkter trenger vi et mål på **likhet**. Kurset ser på to:

    - **k-means** sier at to punkter er like hvis de er **nær hverandre** (avstand).
    - **DBSCAN** sier at punkter hører sammen hvis de ligger i et **tett område** (tetthet).

    Og som alltid i maskinlæring trenger vi et **læringssignal**: et tall å gjøre så lite som mulig. Uten fasit kan det ikke være «antall feil». For k-means blir det en sum av avstander (del 2).
    """)
    return


@app.function(hide_code=True)
def blobs3(seed=4):
    """Three well separated 2D blobs (60 points each) with their true group."""
    rng = np.random.default_rng(seed)
    centers = np.array([[1.0, 1.0], [5.0, 1.8], [2.8, 5.0]])
    X = np.vstack([rng.normal(c, 0.7, (60, 2)) for c in centers])
    return X, np.repeat(np.arange(3), 60)


@app.function(hide_code=True)
def supervised_vs_unsupervised_figure():
    """Same data twice: with labels (classification) and without (clustering)."""
    X, y = blobs3()
    fig = Figure(figsize=(10, 4.0), layout="constrained")
    ax1, ax2 = fig.subplots(1, 2, sharex=True, sharey=True)
    names = ["klasse A", "klasse B", "klasse C"]
    for j in range(3):
        ax1.scatter(*X[y == j].T, s=24, color=COLORS[j], label=names[j], edgecolors="white", linewidths=0.4)
    ax1.legend(loc="upper right", fontsize=9)
    ax1.set_title("Veiledet: hvert punkt har en label")
    ax2.scatter(*X.T, s=24, color="#a8a79f", edgecolors="white", linewidths=0.4)
    ax2.set_title("Uveiledet: bare punktene, ingen fasit")
    for ax in (ax1, ax2):
        ax.set_xlabel("feature $x_1$")
        ax.set_aspect("equal")
    ax1.set_ylabel("feature $x_2$")
    return fig


@app.cell(hide_code=True)
def _():
    mo.vstack([
        supervised_vs_unsupervised_figure(),
        mo.md(r"""
    *Figur 1.* De samme $180$ punktene to ganger. Til venstre vet vi klassen til hvert punkt (fargen), og en klassifiseringsmodell kan lære av den. Til høyre har vi bare punktene. Du ser likevel tre grupper med øynene. Klynging er å la en algoritme finne slike grupper selv.
    """),
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 1.3 Fire familier av klyngealgoritmer

    Det finnes mange klyngealgoritmer. Notatene (s. 45–46) sorterer dem i **fire hovedkategorier**. Lær navnene, eksamen 2024 spurte direkte om dem (oppgave 22):

    | Kategori | Idé | Hverdagsbilde | Eksempel i kurset |
    |---|---|---|---|
    | **Sentroidebasert** (*centroid-based*) | Start med noen midtpunkter (**sentroider**), knytt hvert punkt til nærmeste midtpunkt, juster midtpunktene til det stabiliserer seg. | Elevene stiller seg ved nærmeste lærer. | **k-means** |
    | **Tetthetsbasert** (*density-based*) | En klynge er et område der punktene står **tett**. Isolerte punkter er utliggere (*outliers*). | Folk som klumper seg sammen på en fest. | **DBSCAN** |
    | **Fordelingsbasert** (*distribution-based*) | Hver klynge er punkter trukket fra en sannsynlighetsfordeling, vanligvis en **Gauss** (normalfordeling). Finn parameterne til fordelingene. | Høyden til jenter og gutter som to klokkekurver. | (bare definisjonen) |
    | **Hierarkisk** (*hierarchy-based*) | Start med hvert punkt som sin egen klynge, slå sammen steg for steg til alt er én klynge. Velg et nivå i hierarkiet. | Et slektstre: søsken, søskenbarn, tremenninger. | (bare definisjonen) |

    En **sentroide** (*centroid*) er **midten** av en klynge, gjennomsnittet av punktene. Den er et punkt i rommet, men trenger ikke være et av datapunktene (notatene s. 43).

    Fordelingsbasert og hierarkisk klynging er bare med som definisjoner (Emnekart §21). Resten av notatboken handler om k-means og DBSCAN.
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
            "Å finne grupper av like datapunkter når vi ikke har targets": r"Riktig. Klynging er «klassifisering uten labels» (notatene s. 43). Algoritmen må selv finne gruppene.",
            "Å lære en grense mellom klasser fra datapunkter med kjent klasse": r"Det er **klassifisering**, som er veiledet læring (02). I klynging har vi ingen kjent klasse.",
            "Å redusere antall features i et datasett": r"Det er **dimensjonsreduksjon**, en annen type uveiledet læring (09).",
            "Å fjerne støy før vi trener en klassifiseringsmodell": r"Klynging kan brukes til mye, men målet er å finne **grupper**, ikke å rense data.",
        },
        correct="Å finne grupper av like datapunkter når vi ikke har targets",
    )
    quiz_1_2 = mc_quiz(
        {
            "Sentroidebasert": r"Sentroidebaserte algoritmer (k-means) starter med midtpunkter. Beskrivelsen handler om å slå sammen klynger trinn for trinn.",
            "Tetthetsbasert": r"Tetthetsbaserte algoritmer (DBSCAN) ser på hvor tett punktene ligger. Her slås klynger sammen trinn for trinn.",
            "Fordelingsbasert": r"Fordelingsbasert klynging antar at hver klynge er en sannsynlighetsfordeling, ofte en Gauss. Det står ikke noe om det her.",
            "Hierarkisk": r"Riktig. Fra «hvert punkt er sin egen klynge» til «alt er én klynge», og så velger man et nivå i hierarkiet (notatene s. 46).",
        },
        correct="Hierarkisk",
    )
    return quiz_1_1, quiz_1_2


@app.cell(hide_code=True)
def _(quiz_1_1):
    quiz_block(r"**Spørsmål 1.1.** Hva er klynging?", quiz_1_1)
    return


@app.cell(hide_code=True)
def _(quiz_1_2):
    quiz_block(r"**Spørsmål 1.2.** En algoritme starter med at hvert datapunkt er sin egen klynge. I hvert steg slås de to nærmeste klyngene sammen, helt til alle punktene er i én klynge. Hvilken kategori tilhører den?", quiz_1_2)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 2. k-means: klynger rundt midtpunkter

    ### 2.1 Metafor: pizzasjapper i en ny by

    Du skal åpne $k=2$ pizzasjapper i en by, og vil at kundene skal gå så kort som mulig. Du vet ikke hvor de bor i grupper, så du gjør slik:

    1. Sett ned de to sjappene et sted, på måfå.
    2. Hver kunde går til **nærmeste** sjappe.
    3. Hver sjappe flytter til **midten** av sine egne kunder.
    4. Nå er noen kunder kanskje nærmere den andre sjappa. De bytter. Gjenta 2 og 3.
    5. Når ingen kunder bytter sjappe lenger, er du ferdig.

    Det er hele **k-means**. Sjappene er **sentroidene**, kundene er datapunktene, og «gå kort» betyr **liten avstand**. Metaforen halter på ett punkt: ekte sjapper flytter ikke rundt. Men den viser også det viktigste problemet: **hvor du setter sjappene først, påvirker hvor de ender** (del 3).

    ### 2.2 Algoritmen

    k-means (*k-means clustering*) deler $n$ datapunkter i $k$ klynger. Hvert punkt hører til klyngen med **nærmest sentroide** (notatene s. 43):

    1. Velg antall klynger $k$. Det er en **hyperparameter**: du må bestemme den selv.
    2. Velg $k$ startsentroider, for eksempel $k$ tilfeldige datapunkter.
    3. **Tildel** (*assign*): regn ut avstanden fra hvert punkt til hver sentroide, og gi punktet klyngen til den nærmeste.
    4. **Oppdater** (*update*): flytt hver sentroide til **gjennomsnittet** av punktene i klyngen (`np.mean`).
    5. Gjenta 3 og 4 til **klyngene ikke endrer seg**. Det er **stoppkriteriet**.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.callout(mo.md(r"""
    **En presisering av notatene (s. 43).** Notatene har sju steg. Steg 2 sier «velg $k$ tilfeldige klyngesentroider», og steg 3 sier «tildel hvert datapunkt en tilfeldig klynge». Det er egentlig **to ulike måter å starte på**, og du trenger bare én av dem. Den vanlige er den over: velg startsentroider, og gå rett til «tildel nærmeste». (Den andre varianten gir hvert punkt en tilfeldig klynge og regner sentroidene fra det.) Tenk på det slik: **tilfeldig start, så nærmeste sentroide, så gjennomsnitt, om igjen**.
    """), kind="info")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 2.3 Avstanden: kvadrert euklidsk avstand

    «Nærmest» måles med **euklidsk avstand** (*Euclidean distance*), den vanlige avstanden med linjal, kjent fra Pytagoras. k-means bruker gjerne **kvadratet** av den, fordi vi slipper kvadratroten (notatene s. 43):

    $$d^2(\mathbf p,\mathbf q)=(p_1-q_1)^2+(p_2-q_2)^2+\dots+(p_n-q_n)^2=\sum_{j=1}^{n}(p_j-q_j)^2 .$$

    - $\mathbf p$ og $\mathbf q$ er to punkter (for eksempel et datapunkt og en sentroide).
    - $p_j$ og $q_j$ er koordinat nummer $j$ (feature nummer $j$).
    - Vi trekker fra koordinat for koordinat, kvadrerer og summerer.

    **Eksempel.** $\mathbf p=(1,1)$ og $\mathbf q=(4,3)$: $d^2=(1-4)^2+(1-3)^2=9+4=13$. Selve avstanden er $d=\sqrt{13}\approx3{,}6$.

    Hvorfor går det bra å droppe roten? Fordi $\sqrt{\phantom{x}}$ ikke endrer **rekkefølgen**: er $d^2$ minst, er $d$ også minst. Nærmeste sentroide blir den samme.

    ### 2.4 Én hel runde for hånd

    Notatene har ingen tallregning for k-means, så her er en. Vi har seks punkter og $k=2$, med startsentroidene $\boldsymbol\mu_1=(2,2)$ og $\boldsymbol\mu_2=(4,3)$:

    $$A=(1,1),\quad B=(2,1),\quad C=(1,2),\quad D=(5,4),\quad E=(6,5),\quad F=(3,3).$$

    **Steg 3, tildel.** Regn $d^2$ fra hvert punkt til begge sentroidene, og velg den minste:

    | Punkt | $d^2$ til $\boldsymbol\mu_1=(2,2)$ | $d^2$ til $\boldsymbol\mu_2=(4,3)$ | Nærmest |
    |---|---|---|---|
    | $A=(1,1)$ | $1+1=\mathbf 2$ | $9+4=13$ | $\boldsymbol\mu_1$ |
    | $B=(2,1)$ | $0+1=\mathbf 1$ | $4+4=8$ | $\boldsymbol\mu_1$ |
    | $C=(1,2)$ | $1+0=\mathbf 1$ | $9+1=10$ | $\boldsymbol\mu_1$ |
    | $D=(5,4)$ | $9+4=13$ | $1+1=\mathbf 2$ | $\boldsymbol\mu_2$ |
    | $E=(6,5)$ | $16+9=25$ | $4+4=\mathbf 8$ | $\boldsymbol\mu_2$ |
    | $F=(3,3)$ | $1+1=2$ | $1+0=\mathbf 1$ | $\boldsymbol\mu_2$ |

    Klynge 1 er $\{A,B,C\}$, klynge 2 er $\{D,E,F\}$. Punkt $F$ var nesten likt, men $1<2$.

    **Steg 4, oppdater.** Ny sentroide = gjennomsnittet av koordinatene i klyngen, én koordinat om gangen:

    $$\boldsymbol\mu_1=\left(\tfrac{1+2+1}{3},\ \tfrac{1+1+2}{3}\right)=\left(\tfrac43,\ \tfrac43\right)\approx(1{,}33;\ 1{,}33),\qquad \boldsymbol\mu_2=\left(\tfrac{5+6+3}{3},\ \tfrac{4+5+3}{3}\right)=\left(\tfrac{14}{3},\ 4\right)\approx(4{,}67;\ 4) .$$

    **Steg 5, ny runde.** Det eneste punktet som kunne byttet, er $F$. Til $\boldsymbol\mu_1$: $(3-\tfrac43)^2+(3-\tfrac43)^2=\tfrac{50}{9}\approx5{,}56$. Til $\boldsymbol\mu_2$: $(3-\tfrac{14}3)^2+(3-4)^2=\tfrac{34}{9}\approx3{,}78$. $F$ blir i klynge 2, og ingen andre bytter heller. **Klyngene endret seg ikke, så k-means stopper.**
    """)
    return


@app.function(hide_code=True)
def hand_kmeans_figure():
    """Notebook example: six points A–F, k=2, one full k-means round in three panels."""
    X = np.array([[1, 1], [2, 1], [1, 2], [5, 4], [6, 5], [3, 3]], dtype=float)
    names = list("ABCDEF")
    C0 = np.array([[2.0, 2.0], [4.0, 3.0]])
    lab = km_assign(X, C0)
    C1 = km_update(X, lab, C0)
    fig = Figure(figsize=(11, 3.9), layout="constrained")
    axes = fig.subplots(1, 3, sharex=True, sharey=True)
    titles = ["(a) Start: to sentroider", "(b) Tildel: nærmeste sentroide", "(c) Oppdater: flytt til midten"]
    for p, ax in enumerate(axes):
        cols = ["#a8a79f"] * 6 if p == 0 else [COLORS[l] for l in lab]
        if p == 1:
            for i in range(6):
                ax.plot([X[i, 0], C0[lab[i], 0]], [X[i, 1], C0[lab[i], 1]], color=COLORS[lab[i]], lw=1, ls=":", zorder=1)
                dx, ha = (-0.12, "right") if lab[i] == 0 else (0.15, "left")
                ax.text(X[i, 0] + dx, X[i, 1] - 0.42, f"d²={sq_dist(X[i], C0[lab[i]]):.0f}", fontsize=8.5, color="#52514e", ha=ha)
        ax.scatter(*X.T, s=70, c=cols, edgecolors="white", linewidths=0.8, zorder=3)
        for i, nm in enumerate(names):
            right = nm == "D"
            ax.text(X[i, 0] + (0.15 if right else -0.15), X[i, 1] + 0.15, nm, fontsize=10, color="#0b0b0b", ha="left" if right else "right")
        C = C1 if p == 2 else C0
        if p == 2:
            for j in range(2):
                ax.annotate("", xy=C1[j], xytext=C0[j], arrowprops=dict(arrowstyle="-|>", color=COLORS[j], lw=1.5))
                ax.scatter(*C0[j], marker="X", s=140, facecolors="none", edgecolors=COLORS[j], linewidths=1.2, zorder=2)
        for j in range(2):
            ax.scatter(*C[j], marker="X", s=220, color=COLORS[j], edgecolors="#0b0b0b", linewidths=1.2, zorder=4,
                       label=f"sentroide μ{j + 1}" if p == 0 else None)
        if p == 0:
            ax.legend(loc="upper left", fontsize=9)
        ax.set_title(titles[p], fontsize=11)
        ax.set_xlim(0, 7)
        ax.set_ylim(0, 6)
        ax.set_aspect("equal")
        ax.set_xlabel("$x_1$")
    axes[0].set_ylabel("$x_2$")
    return fig


@app.cell(hide_code=True)
def _():
    mo.vstack([
        hand_kmeans_figure(),
        mo.md(r"""
    *Figur 2.* Regneeksempelet over. (a) Seks punkter og to startsentroider: det blå krysset er $\boldsymbol\mu_1$, det oransje $\boldsymbol\mu_2$. (b) Hvert punkt får fargen til nærmeste sentroide; tallet under hvert punkt er $d^2$ til den. Se på $F$: $d^2=1$ til $\boldsymbol\mu_2$ mot $2$ til $\boldsymbol\mu_1$. (c) Hver sentroide flytter seg til gjennomsnittet av punktene sine (pilene). Et nytt tildelingssteg gir de samme fargene, så algoritmen stopper.
    """),
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 2.5 Hva minimerer k-means? Inertia

    k-means har et tall den prøver å gjøre så lite som mulig: **summen av kvadrerte avstander fra hvert punkt til sin egen sentroide**. Det kalles **inertia**, eller **SSE** (*sum of squared errors*):

    $$\text{inertia}=\sum_{i=1}^{n}d^2\!\left(\mathbf x^{(i)},\ \boldsymbol\mu_{c(i)}\right).$$

    - $\mathbf x^{(i)}$ er datapunkt nummer $i$, og $n$ er antall punkter.
    - $c(i)$ er klyngen punktet er tildelt, og $\boldsymbol\mu_{c(i)}$ er sentroiden til den klyngen.

    Liten inertia betyr **kompakte** klynger: punktene ligger tett rundt sentroidene sine.

    **I regneeksempelet:** etter tildelingen (med de gamle sentroidene) er inertia $2+1+1+2+8+1=15$. Etter oppdateringen er den $\tfrac{12}{9}+\tfrac{60}{9}=8$. Den falt.

    **Hvorfor faller den alltid (eller står stille)?**

    - **Tildel-steget:** hvert punkt velger den nærmeste sentroiden. Da kan leddet for punktet bare bli mindre eller likt.
    - **Oppdater-steget:** gjennomsnittet er det punktet som har **minst** sum av kvadrerte avstander til en gruppe punkter. Flytter vi sentroiden dit, kan summen bare bli mindre eller lik.

    Inertia kan altså aldri øke. Og det finnes bare endelig mange måter å dele punktene i $k$ grupper på, så k-means **må** stoppe. Men den stopper i det første «hullet» den finner, et **lokalt minimum**, ikke nødvendigvis den beste løsningen. Det minner om gradient descent som blir stående i en dal (02). Hvor den havner, avhenger av starten (del 3).
    """)
    return


@app.cell(hide_code=True)
def _():
    exam_trap(r"""
    *(Eksamen 2025, oppgave 6.1)* «Hvilken størrelse forsøker k-means å minimere?» Svaret er **summen av kvadrerte avstander mellom hvert punkt og den tildelte sentroiden** (inertia/SSE). **Silhouette** og **Calinski–Harabasz** er også alternativer, men de er **evalueringsmetrikker** som vi regner ut *etterpå* for å sammenligne løsninger (del 4). k-means bruker dem aldri underveis. Og avstanden *mellom sentroidene* er heller ikke det den minimerer.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 2.6 Det samme i scikit-learn

    I praksis skriver vi ikke k-means selv. Her er regneeksempelet med `sklearn.cluster.KMeans`. Vi gir den de samme startsentroidene, så vi kan sammenligne med svaret for hånd. Klyngene heter $0$ og $1$ i stedet for $1$ og $2$.
    """)
    return


@app.cell
def _():
    from sklearn.cluster import KMeans

    X_hand = np.array([[1, 1], [2, 1], [1, 2], [5, 4], [6, 5], [3, 3]])  # A, B, C, D, E, F
    start_hand = np.array([[2.0, 2.0], [4.0, 3.0]])                        # μ1 og μ2

    kmeans_hand = KMeans(n_clusters=2, init=start_hand, n_init=1).fit(X_hand)
    kmeans_hand.labels_, kmeans_hand.cluster_centers_.round(2), round(kmeans_hand.inertia_, 2)
    return (KMeans,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Samme svar som for hånd: $A,B,C$ i klynge $0$, $D,E,F$ i klynge $1$, sentroidene $(1{,}33;\ 1{,}33)$ og $(4{,}67;\ 4)$, og inertia $8$.

    Tre ting å vite om koden:

    - `n_clusters` er $k$. Du **må** velge den. I sklearn er standardverdien $8$, og algoritmen prøver **ikke** selv å finne den beste $k$.
    - `init` velger hvordan startsentroidene plasseres. Standard er `"k-means++"` (del 3). Med `"random"` får du tilfeldige datapunkter.
    - `n_init` sier hvor mange ganger k-means kjøres med ulike starter. sklearn beholder kjøringen med **lavest inertia**. Det er et enkelt botemiddel mot dårlige starter.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.callout(mo.md(r"""
    **En rettelse av notatene (s. 44).** Notatene anbefaler `keras.cluster.MiniBatchKmeans` for store datasett. Riktig navn er **`sklearn.cluster.MiniBatchKMeans`** (Keras har ingen `cluster`-modul). Ideen er riktig: i stedet for å bruke alle punktene i hver runde, bruker den en liten tilfeldig trekning, en **mini batch**, slik som mini-batch gradient descent (02). Det gjør k-means rask også for veldig store $n$. Notatene skriver også at algoritmen prøver å velge $k$ selv hvis du ikke oppgir den. I sklearn stemmer ikke det: da brukes bare standardverdien $k=8$.
    """), kind="info")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### Test deg selv (del 2)
    """)
    return


@app.cell(hide_code=True)
def _():
    calc_2_1 = mo.ui.number(label="d² =")
    calc_2_2 = mo.ui.number(label="y-koordinat =")
    quiz_2_3 = mc_quiz(
        {
            "Når ingen datapunkter bytter klynge fra én runde til den neste": r"Riktig. Da gir oppdateringen de samme sentroidene, og ingenting mer kan skje (notatene s. 43, steg 7).",
            "Når inertia har blitt 0": r"Inertia blir bare $0$ hvis hvert punkt ligger oppå sin sentroide, for eksempel med $k=n$. Vanligvis stopper k-means med inertia større enn $0$.",
            "Når silhouette-koeffisienten er størst mulig": r"Silhouette er en evalueringsmetrikk vi regner ut **etterpå** (del 4). k-means ser aldri på den.",
            "Etter nøyaktig k runder": r"Antall runder har ingenting med $k$ å gjøre. Det kan ta to runder eller tjue.",
        },
        correct="Når ingen datapunkter bytter klynge fra én runde til den neste",
    )
    quiz_2_4 = mc_quiz(
        {
            "Den øker når sentroidene flyttes til midten av klyngene sine": r"Motsatt. Gjennomsnittet er punktet med **minst** sum av kvadrerte avstander til gruppen, så flyttingen kan bare senke inertia.",
            "Den kan aldri øke fra ett steg til det neste": r"Riktig. Både tildelingen (nærmeste sentroide) og oppdateringen (gjennomsnitt) kan bare senke den eller la den stå (del 2.5).",
            "Den ender alltid på den lavest mulige verdien for datasettet": r"Nei. k-means kan stoppe i et **lokalt** minimum. Hvor den ender, avhenger av startsentroidene (del 3).",
            "Den måler hvor langt det er mellom klyngene": r"Inertia måler avstanden fra punktene til **sin egen** sentroide, altså hvor kompakte klyngene er. Avstand mellom klynger er en del av Calinski–Harabasz (del 4).",
        },
        correct="Den kan aldri øke fra ett steg til det neste",
    )
    return calc_2_1, calc_2_2, quiz_2_3, quiz_2_4


@app.cell(hide_code=True)
def _(calc_2_1):
    calc_block(
        r"**Spørsmål 2.1.** Hva er den kvadrerte euklidske avstanden $d^2$ mellom punktet $(2,5)$ og sentroiden $(4,1)$?",
        calc_2_1, 20, 0.01,
        r"""
    $$d^2=(2-4)^2+(5-1)^2=(-2)^2+4^2=4+16=20 .$$

    Selve avstanden er $d=\sqrt{20}\approx4{,}47$, men k-means trenger bare $d^2$. Husk at $(-2)^2=+4$: kvadratet er alltid positivt.
    """,
        hint="Trekk fra koordinat for koordinat, kvadrer, og summer.",
    )
    return


@app.cell(hide_code=True)
def _(calc_2_2):
    calc_block(
        r"**Spørsmål 2.2.** En klynge består av punktene $(2,1)$, $(4,3)$ og $(6,8)$. Hva blir $y$-koordinaten til den nye sentroiden?",
        calc_2_2, 4, 0.01,
        r"""
    Sentroiden er gjennomsnittet, én koordinat om gangen:

    $$x=\frac{2+4+6}{3}=4,\qquad y=\frac{1+3+8}{3}=\frac{12}{3}=4 .$$

    Den nye sentroiden er $(4,4)$. Den er ikke et av datapunktene, og det trenger den ikke være.
    """,
        hint="Gjennomsnittet av y-koordinatene.",
    )
    return


@app.cell(hide_code=True)
def _(quiz_2_3):
    quiz_block(r"**Spørsmål 2.3.** Når stopper k-means?", quiz_2_3)
    return


@app.cell(hide_code=True)
def _(quiz_2_4):
    quiz_block(r"**Spørsmål 2.4.** Hvilket utsagn om inertia (summen av kvadrerte avstander til egen sentroide) er riktig når k-means kjører?", quiz_2_4)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 3. Initialisering: hvor skal sentroidene starte?

    ### 3.1 Problemet: en dårlig start gir et dårlig svar

    k-means stopper i det første «hullet» den finner (del 2.5). Starter to sentroider i **samme** sanne klynge, deler de ofte den klyngen mellom seg, mens en annen klynge må dele sentroide med en nabo. Algoritmen blir fornøyd, ingen punkter bytter, og den stopper med et dårlig svar. Du ser det selv i figur 4 litt lenger ned.

    ### 3.2 Hvor ofte går en tilfeldig start bra? $k!/k^k$

    Notatene (s. 43–44) regner ut sannsynligheten for at $k$ tilfeldige startsentroider havner **én i hver sanne klynge**. To antakelser: vi har valgt riktig $k$, og alle de sanne klyngene er like store. Tenk deg at du plasserer én sentroide om gangen:

    - Den første kan havne hvor som helst: sannsynlighet $\tfrac{k}{k}=1$.
    - Den andre må unngå klyngen som er tatt: $\tfrac{k-1}{k}$.
    - Den tredje må unngå to tatte klynger: $\tfrac{k-2}{k}$.
    - … og den siste har bare én ledig klynge: $\tfrac1k$.

    Gang sammen (uavhengige trekninger):

    $$P(\text{én sentroide i hver klynge})=\frac kk\cdot\frac{k-1}{k}\cdots\frac1k=\frac{k\cdot(k-1)\cdots1}{k\cdot k\cdots k}=\frac{k!}{k^k}.$$

    Telleforklaringen gir det samme: det er $k^k$ like sannsynlige måter å legge $k$ sentroider i $k$ klynger på, og $k!$ av dem har alle i ulike klynger (fakultet $k!$: se 00, del 6).

    | $k$ | $2$ | $3$ | $4$ | $5$ | $10$ |
    |---|---|---|---|---|---|
    | $k!/k^k$ | $\tfrac24=0{,}5$ | $\tfrac{6}{27}\approx0{,}222$ | $\tfrac{24}{256}\approx0{,}094$ | $\tfrac{120}{3125}\approx0{,}0384$ | $\approx0{,}00036$ |

    Med $k=10$ klynger lykkes en tilfeldig start bare i omtrent $4$ av $10\,000$ forsøk.
    """)
    return


@app.function(hide_code=True)
def kk_figure():
    """k!/k^k for k = 1..12 on a log axis, with the values from the Emnekart marked."""
    from math import factorial

    ks = np.arange(1, 13)
    p = np.array([factorial(k) / k**k for k in ks])
    fig = Figure(figsize=(8.5, 3.6), layout="constrained")
    ax = fig.subplots()
    ax.plot(ks, p, "o-", color=COLORS[0])
    for k in (2, 3, 5, 10):
        val = factorial(k) / k**k
        txt = f"{val:.3f}" if val > 0.1 else (f"{val:.4f}" if val > 0.01 else f"{val:.5f}")
        ax.annotate(txt.replace(".", ","), (k, val), xytext=(8, 6), textcoords="offset points", fontsize=9.5, color="#0b0b0b")
    ax.set_yscale("log")
    ax.set_xticks(ks)
    ax.set_xlabel("antall klynger $k$")
    ax.set_ylabel("$P$ (log-skala)")
    ax.set_title("Sannsynlighet for én startsentroide i hver sanne klynge: $k!/k^k$")
    return fig


@app.cell(hide_code=True)
def _():
    mo.vstack([
        kk_figure(),
        mo.md(r"""
    *Figur 3.* Sannsynligheten $k!/k^k$ for en perfekt tilfeldig start. $y$-aksen er logaritmisk: hvert merke nedover er en faktor $10$ mindre. Kurven er nesten en rett linje nedover, og det betyr at sannsynligheten faller **eksponentielt** med $k$.
    """),
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.accordion({
        "Fordypning: hvorfor «eksponentielt»? (Stirlings formel, notatene s. 44)": mo.md(r"""
    Stirlings tilnærming sier at $k!\approx\sqrt{2\pi k}\,e^{-k}\,k^k$. Setter vi den inn, forsvinner $k^k$:

    $$\frac{k!}{k^k}\approx\frac{\sqrt{2\pi k}\,e^{-k}\,k^k}{k^k}=\sqrt{2\pi k}\;e^{-k}.$$

    Faktoren $e^{-k}$ krymper eksponentielt, mens $\sqrt{2\pi k}$ bare vokser sakte. Derfor faller sannsynligheten eksponentielt med $k$. Sjekk for $k=10$: $\sqrt{20\pi}\,e^{-10}\approx7{,}93\cdot0{,}0000454\approx0{,}00036$.
    """)
    })
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 3.3 Farthest-first: legg neste sentroide lengst unna

    En enkel forbedring (notatene s. 44): plasser den første sentroiden på et tilfeldig datapunkt. Plasser den neste på datapunktet som er **lengst unna**. Generelt: sentroide nummer $j$ legges på datapunktet der **avstanden til nærmeste eksisterende sentroide er størst**. Det kalles *farthest-first*.

    Det sprer sentroidene godt utover. Men tenk på pizzasjappene igjen: hvis én kunde bor alene på en fjelltopp langt utenfor byen, legger farthest-first en hel sjappe **hos den ene kunden**. Notatene sier det slik: metoden plasserer oftest sentroiden **i utkanten av en klynge**, og den trekkes mot **utliggere** (*outliers*).

    ### 3.4 k-means++: lengst unna, men med litt tilfeldighet

    **k-means++** gjør nesten det samme, men **trekker** neste sentroide tilfeldig, med sannsynlighet **proporsjonal med kvadrert avstand** til nærmeste eksisterende sentroide (notatene s. 44):

    $$P(\mathbf x^{(i)}\text{ blir neste sentroide})=\frac{D(\mathbf x^{(i)})^2}{\sum_{m=1}^{n}D(\mathbf x^{(m)})^2},$$

    der $D(\mathbf x)$ er avstanden fra $\mathbf x$ til **nærmeste** sentroide som allerede er valgt.

    **Eksempel.** Tre kandidatpunkter har avstand $D=1$, $2$ og $3$ til nærmeste sentroide. Da er $D^2=1$, $4$ og $9$, med sum $14$:

    $$P=\tfrac{1}{14}\approx0{,}07,\qquad P=\tfrac{4}{14}\approx0{,}29,\qquad P=\tfrac{9}{14}\approx0{,}64 .$$

    Farthest-first ville **alltid** valgt det tredje punktet. k-means++ velger det oftest, men ikke alltid.

    **Hvorfor er det lurt?** En ensom utligger er **ett** punkt, så den har bare én «lodd» i trekningen, selv om loddet er stort. En hel klynge langt unna har **mange** punkter, og til sammen har de mange lodd. Derfor havner neste sentroide oftest **et sted inne i en ny klynge**, ikke ute på kanten. k-means++ sprer sentroidene, men beholder litt tilfeldighet. Det finnes også et bevis for at resultatet i forventning er høyst omtrent en faktor $\log k$ dårligere enn den beste mulige løsningen (notatene s. 44).
    """)
    return


@app.cell(hide_code=True)
def _():
    exam_trap(r"""
    *(Eksamen 2025, oppgave 6.2)* «Hvorfor er k-means++ å foretrekke fremfor å alltid velge punktet som ligger lengst unna?» Riktig: den **sprer sentroidene samtidig som den beholder tilfeldighet**, så de oftere havner **nær sentrum av de ekte klyngene** i stedet for ute ved kantene. Feller: «garanterer lik avstand» (ingenting er garantert, og lik avstand er ikke målet), «foretrekker punkter **nær** allerede valgte sentroider» (motsatt: langt unna er mest sannsynlig), «velger punkter med lav varians» (varians har ingenting med trekningen å gjøre).
    """)
    return


@app.function(hide_code=True)
def km_data(seed=3):
    """Four equal 2D blobs (40 points each) and one far-away outlier; returns X and the true group (−1 = outlier)."""
    rng = np.random.default_rng(seed)
    centers = np.array([[1.0, 1.0], [7.0, 1.5], [1.5, 7.0], [7.5, 7.0]])
    X = np.vstack([rng.normal(c, 0.65, (40, 2)) for c in centers] + [np.array([[13.0, 12.5]])])
    y = np.r_[np.repeat(np.arange(4), 40), -1]
    return X, y


@app.function(hide_code=True)
def init_statistics(n_starts=500, k=4):
    """For each start method: share of starts with one centroid per true cluster, share that end
    in the best solution, and the start numbers (0–19) that get stuck. Used by figure 5 and the widget."""
    X, y = km_data()
    out = {}
    finals = {}
    for m in ("random", "farthest", "kmeans++"):
        perfect, final = [], []
        for s in range(n_starts):
            C0 = km_init(X, k, m, s)
            nearest = [int(np.argmin(((X - c) ** 2).sum(1))) for c in C0]
            groups = set(int(y[i]) for i in nearest)
            perfect.append(len(groups) == k and -1 not in groups)
            final.append(km_final_inertia(X, C0))
        out[m] = dict(perfect=float(np.mean(perfect)))
        finals[m] = np.array(final)
    best = min(f.min() for f in finals.values())
    for m in finals:
        out[m]["best"] = float(np.mean(finals[m] < best * 1.01))
        out[m]["stuck_seeds"] = [s for s in range(20) if finals[m][s] >= best * 1.01]
    out["best_inertia"] = best
    return out


@app.cell(hide_code=True)
def _():
    init_stats = init_statistics()
    return (init_stats,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 3.5 Se k-means jobbe, steg for steg

    Under er $160$ punkter i fire like store, runde klynger, pluss **én utligger** langt oppe til høyre. Vi bruker $k=4$. Velg en **startmetode** og et **startforsøk** (hvert nummer gir en ny tilfeldig start). Dra så **steg**-slideren fra $0$: steg $0$ viser startsentroidene (tallene viser rekkefølgen de ble valgt i), og deretter veksler algoritmen mellom **tildel** og **flytt**. Til høyre ser du inertia etter hvert steg.
    """)
    return


@app.cell(hide_code=True)
def _(init_stats):
    _stuck = init_stats["random"]["stuck_seeds"]
    km_method = mo.ui.radio(
        options={"Tilfeldig": "random", "Farthest-first": "farthest", "k-means++": "kmeans++"},
        value="Tilfeldig", label="**Startmetode**", inline=True,
    )
    km_seed = mo.ui.slider(0, 19, step=1, value=_stuck[0] if _stuck else 0, label="**Startforsøk nr.**", show_value=True)
    km_step = mo.ui.slider(0, 18, step=1, value=0, label="**Steg**", show_value=True)
    return km_method, km_seed, km_step


@app.function(hide_code=True)
def kmeans_step_figure(X, states, step):
    """Left: points coloured by current assignment, centroids (X) with their trail. Right: inertia per step."""
    s = states[step]
    k = len(s["C"])
    fig = Figure(figsize=(10.8, 4.6), layout="constrained")
    ax, ax2 = fig.subplots(1, 2, width_ratios=[1.45, 1])
    if s["labels"] is None:
        ax.scatter(*X.T, s=22, color="#a8a79f", edgecolors="white", linewidths=0.4)
    else:
        ax.scatter(*X.T, s=22, c=[COLORS[l] for l in s["labels"]], alpha=0.75, edgecolors="white", linewidths=0.4)
    trail = np.array([st["C"] for st in states[: step + 1]])
    for j in range(k):
        ax.plot(trail[:, j, 0], trail[:, j, 1], color=COLORS[j], lw=1.3, ls=":", zorder=3)
    ax.scatter(*s["C"].T, marker="X", s=260, c=COLORS[:k], edgecolors="#0b0b0b", linewidths=1.3, zorder=5)
    if step == 0:
        for j in range(k):
            ax.annotate(str(j + 1), s["C"][j], xytext=(9, 7), textcoords="offset points", fontsize=12, fontweight="bold", color="#0b0b0b")
    ax.set_xlim(-1.5, 14.5)
    ax.set_ylim(-1.5, 13.5)
    ax.set_aspect("equal")
    ax.set_xlabel("$x_1$")
    ax.set_ylabel("$x_2$")
    names = {"init": "start", "assign": "tildel", "move": "flytt", "done": "ferdig"}
    ax.set_title(f"Steg {step}: {names[s['phase']]}")
    steps = [i for i, st in enumerate(states) if st["inertia"] is not None]
    vals = [states[i]["inertia"] for i in steps]
    shown = [i for i in steps if i <= step]
    ax2.plot(shown, [states[i]["inertia"] for i in shown], "o-", color=INK_MUTED, lw=1.5, markersize=5)
    if s["inertia"] is not None:
        ax2.plot([step], [s["inertia"]], "o", color=COLORS[1], markersize=10, zorder=4)
    else:
        ax2.text(0.5, 0.5, "Ingen punkter er tildelt ennå", transform=ax2.transAxes, ha="center", color=INK_MUTED)
    from matplotlib.ticker import MaxNLocator

    ax2.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax2.set_xlabel("steg")
    ax2.set_ylabel("inertia (sum av $d^2$)")
    ax2.set_title("Inertia faller eller står stille")
    ax2.set_xlim(0, max(steps) + 1)
    ax2.set_ylim(0, max(vals) * 1.1)
    return fig


@app.cell(hide_code=True)
def _(init_stats, km_method, km_seed, km_step):
    _X, _ = km_data()
    _states = km_states(_X, km_init(_X, 4, km_method.value, km_seed.value))
    _last = len(_states) - 1
    _step = min(km_step.value, _last)
    _s = _states[_step]
    _best = init_stats["best_inertia"]
    if _s["phase"] == "init":
        _txt = "**Start.** Ingen punkter er tildelt ennå. Tallene viser rekkefølgen sentroidene ble valgt i."
    elif _s["phase"] == "assign":
        _ch = "" if _s["changed"] is None else f" {_s['changed']} punkt(er) byttet klynge siden forrige tildeling."
        _txt = "**Tildel.** Hvert punkt får fargen til nærmeste sentroide." + _ch
    elif _s["phase"] == "move":
        _txt = "**Flytt.** Hver sentroide flyttes til gjennomsnittet av punktene sine (den prikkete streken viser veien)."
    else:
        _txt = "**Ferdig.** Ny tildeling ga nøyaktig de samme klyngene, så k-means stopper."
    _end = _states[-1]["inertia"]
    _verdict = (
        "Det er den **beste** løsningen for disse dataene."
        if _end < _best * 1.01
        else f"Den beste løsningen har inertia ${tex(_best, 0)}$. Denne kjøringen har **satt seg fast** i et lokalt minimum."
    )
    _extra = f" *(Steg-slideren går forbi slutten: siste steg er {_last}.)*" if km_step.value > _last else ""
    mo.vstack([
        mo.hstack([km_method, km_seed], justify="start", gap=2),
        km_step,
        kmeans_step_figure(_X, _states, _step),
        mo.md(_txt + _extra + rf" Ferdig etter {_last} steg med inertia ${tex(_end, 0)}$. " + _verdict),
        mo.md(r"""
    *Figur 4.* k-means steg for steg. Kryssene er sentroidene, og den prikkete streken viser hvor hver sentroide har vandret. Fargen på et punkt er klyngen det er tildelt. Til høyre: inertia etter hvert tildel- og flytt-steg; den kan aldri gå opp.
    """),
    ])
    return


@app.cell(hide_code=True)
def _(init_stats):
    _r = init_stats["random"]["stuck_seeds"]
    _f = init_stats["farthest"]["stuck_seeds"]
    _p = init_stats["kmeans++"]["stuck_seeds"]
    _fmt = lambda xs: ", ".join(str(v) for v in xs[:4]) if xs else "ingen"
    mo.vstack([
        mo.md(rf"""
    **Prøv dette:**

    1. *Tilfeldig*, startforsøk nr. {_r[0] if _r else 0}. Dra steg-slideren til slutten. Hvor mange sentroider havnet i samme klynge? Hva skjedde med klyngen som ikke fikk sin egen?
    2. Bytt til *Farthest-first* (prøv flere startforsøk). Hvor havner sentroide nummer $2$?
    3. Bytt til *k-means++* og bla gjennom startforsøkene. Hvor ofte setter den seg fast, sammenlignet med de to andre?
    4. Følg inertia-kurven til høyre. Går den noen gang opp?
    """),
        mo.accordion({"Hva du bør se": mo.md(rf"""
    1. To sentroider deler en sann klynge, mens to andre sanne klynger må dele **én** sentroide. Ingen punkter har grunn til å bytte, så k-means stopper med høy inertia. Startforsøk der tilfeldig start setter seg fast (blant $0$–$19$): {_fmt(_r)}.
    2. Sentroide $2$ legges nesten alltid på **utliggeren** oppe til høyre, fordi den er lengst unna alt. Da er én av fire sentroider «brukt opp» på ett eneste punkt. Fast blant $0$–$19$: {_fmt(_f)}.
    3. k-means++ setter seg sjeldnere fast ({len(_p)} av $20$ startforsøk), men ikke aldri. Den kan også trekke utliggeren, bare ikke like ofte.
    4. Aldri. Både tildel og flytt kan bare senke inertia (del 2.5). Den flater ut når algoritmen er ferdig.
    """)}),
    ])
    return


@app.function(hide_code=True)
def init_stats_figure(stats):
    """Grouped bars: share of perfect starts and share of runs ending at the best solution, per start method."""
    from math import factorial

    methods = ["random", "farthest", "kmeans++"]
    labels = ["Tilfeldig", "Farthest-first", "k-means++"]
    perfect = [stats[m]["perfect"] for m in methods]
    best = [stats[m]["best"] for m in methods]
    fig = Figure(figsize=(8.5, 3.8), layout="constrained")
    ax = fig.subplots()
    xs = np.arange(3)
    b1 = ax.bar(xs - 0.19, perfect, 0.36, color=COLORS[0], label="perfekt start (én sentroide i hver klynge)")
    b2 = ax.bar(xs + 0.19, best, 0.36, color=COLORS[2], label="ender i den beste løsningen")
    for bars in (b1, b2):
        for r in bars:
            ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.015, f"{r.get_height():.0%}".replace(".", ","), ha="center", fontsize=9.5)
    ax.axhline(factorial(4) / 4**4, color=INK_MUTED, ls="--", lw=1.2)
    ax.text(0.42, factorial(4) / 4**4 + 0.02, "4!/4⁴ ≈ 9 %", color=INK_MUTED, fontsize=9, ha="left")
    ax.set_xticks(xs, labels)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("andel av 500 starter")
    ax.set_title("Startmetode og resultat for dataene i figur 4 (k = 4)")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(axis="x", visible=False)
    return fig


@app.cell(hide_code=True)
def _(init_stats):
    _s = init_stats
    mo.vstack([
        mo.md(r"""
    ### 3.6 Hvor ofte går det galt? 500 starter av hver

    Vi kjører k-means $500$ ganger med hver startmetode på dataene over, og teller to ting: hvor ofte **starten** er perfekt (én sentroide i hver sann klynge, ingen på utliggeren), og hvor ofte k-means **ender** i den beste løsningen.
    """),
        init_stats_figure(_s),
        mo.md(rf"""
    *Figur 5.* Blå søyler: perfekt start. Grønne søyler: ender i den beste løsningen. Den stiplede linjen er formelen $4!/4^4\approx0{{,}}094$. Tilfeldig start er perfekt i ${tex(100 * _s['random']['perfect'], 0)}\,\%$ av forsøkene, nesten som formelen. Farthest-first er nesten aldri perfekt (${tex(100 * _s['farthest']['perfect'], 0)}\,\%$), fordi den nesten alltid legger en sentroide på utliggeren. k-means++ er best på begge (${tex(100 * _s['kmeans++']['perfect'], 0)}\,\%$ og ${tex(100 * _s['kmeans++']['best'], 0)}\,\%$).

    Legg merke til at den grønne søylen for tilfeldig start er mye høyere enn den blå: k-means klarer ofte å **reparere** en dårlig start ved at sentroidene vandrer. Men ikke alltid. Derfor bruker sklearn k-means++ som standard, og kjører gjerne flere starter (`n_init`) og beholder den med lavest inertia.
    """),
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### Test deg selv (del 3)
    """)
    return


@app.cell(hide_code=True)
def _():
    calc_3_1 = mo.ui.number(label="P =")
    calc_3_2 = mo.ui.number(label="P =")
    quiz_3_3 = mc_quiz(
        {
            "Den kan legge en sentroide på en ensom utligger eller ute på kanten av en klynge": r"Riktig. Punktet lengst unna er ofte en utligger eller et kantpunkt, ikke midten av en ny klynge (notatene s. 44).",
            "Den gir alltid to sentroider i samme klynge": r"Det er problemet med **tilfeldig** start. Farthest-first sprer sentroidene tvert imot godt utover.",
            "Den er for treg for store datasett": r"Farthest-first er omtrent like rask som k-means++. Problemet er **hvor** sentroidene havner.",
            "Den krever at vi vet de sanne klyngene på forhånd": r"Ingen startmetode krever fasit. Farthest-first bruker bare avstander.",
        },
        correct="Den kan legge en sentroide på en ensom utligger eller ute på kanten av en klynge",
    )
    return calc_3_1, calc_3_2, quiz_3_3


@app.cell(hide_code=True)
def _(calc_3_1):
    calc_block(
        r"**Spørsmål 3.1.** Du har $k=4$ like store sanne klynger og velger $4$ tilfeldige startsentroider. Hva er sannsynligheten for at det havner nøyaktig én i hver klynge? Svar med tre desimaler.",
        calc_3_1, 24 / 256, 0.001,
        r"""
    $$\frac{k!}{k^k}=\frac{4!}{4^4}=\frac{4\cdot3\cdot2\cdot1}{4\cdot4\cdot4\cdot4}=\frac{24}{256}\approx0{,}094 .$$

    Eller steg for steg: $1\cdot\tfrac34\cdot\tfrac24\cdot\tfrac14=\tfrac{6}{64}\approx0{,}094$. Under én av ti tilfeldige starter er perfekt.
    """,
        hint="k!/k^k med k = 4.",
    )
    return


@app.cell(hide_code=True)
def _(calc_3_2):
    calc_block(
        r"**Spørsmål 3.2.** I k-means++ har fire kandidatpunkter avstand $D=1$, $1$, $2$ og $4$ til nærmeste allerede valgte sentroide. Hva er sannsynligheten for at punktet med $D=4$ blir neste sentroide? Svar med tre desimaler.",
        calc_3_2, 16 / 22, 0.001,
        r"""
    Kvadrer avstandene: $D^2=1,\ 1,\ 4,\ 16$. Summen er $22$.

    $$P(D=4)=\frac{16}{22}\approx0{,}727 .$$

    Merk: med $D$ i stedet for $D^2$ ville svaret blitt $\tfrac48=0{,}5$. Kvadratet gjør at punkter langt unna får **mye** større sjanse. Farthest-first ville valgt dette punktet med sannsynlighet $1$.
    """,
        hint="Bruk D², ikke D, og del på summen av alle D².",
    )
    return


@app.cell(hide_code=True)
def _(quiz_3_3):
    quiz_block(r"**Spørsmål 3.3.** Hva er svakheten ved *farthest-first*-initialisering (alltid velge punktet lengst unna)?", quiz_3_3)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 4. Hvor mange klynger? Å velge $k$

    k-means trenger $k$, men uten fasit vet vi ikke hvor mange klynger som finnes. Notatene (s. 44) kaller valg av $k$ «blant de store utfordringene innen clustering». Oppskriften: kjør k-means for flere verdier av $k$, regn ut en eller flere **metrikker** for hver, og se hvilken $k$ som ser best ut. Notatene sier at dere «bør ha hørt om tre» metrikker.

    ### 4.1 Inertia, og hvorfor den alltid vil ha flere klynger

    **Inertia** er summen av kvadrerte avstander til egen sentroide (del 2.5). Lav er bra. Men den har en stor svakhet: **mer $k$ gir alltid lavere inertia**. Med $k=n$ får hvert punkt sin egen sentroide, og inertia blir $0$. Tenk på pizzasjappene: én sjappe per kunde gir null gåavstand, men det er ikke en god plan.

    Derfor ser vi etter en **albue** (*elbow*): punktet der kurven går fra å falle bratt til å flate ut. Etter albuen gir flere klynger lite gevinst.

    ### 4.2 Silhouette: er punktet nærmere sin egen klynge enn naboklyngen?

    **Silhouette-koeffisienten** (*silhouette coefficient*) regnes for **ett punkt** om gangen (notatene s. 44):

    $$s=\frac{b-a}{\max(a,b)}\qquad\text{der}\qquad
    \begin{aligned}
    a&=\text{gjennomsnittlig avstand til de \textit{andre} punktene i egen klynge},\\
    b&=\text{gjennomsnittlig avstand til punktene i \textit{nærmeste andre} klynge}.
    \end{aligned}$$

    - $\max(a,b)$ betyr «den største av $a$ og $b$». Den sørger for at $s$ alltid ligger mellom $-1$ og $1$.
    - $s$ nær $1$: punktet ligger godt inne i sin egen klynge ($a$ mye mindre enn $b$). **Best.**
    - $s$ nær $0$: punktet ligger på grensen mellom to klynger, eller klyngene overlapper.
    - $s$ nær $-1$: punktet er nærmere en annen klynge enn sin egen. Det ligger trolig i **feil klynge**.

    For hele klyngingen tar vi **gjennomsnittet** av $s$ over alle punktene. Høyere er bedre. Merk at silhouette bruker vanlig avstand $d$, ikke $d^2$.

    **Regneeksempel.** På en tallinje er klynge 1 punktene $\{1,2,3\}$ og klynge 2 punktene $\{7,8\}$. Silhouette for punktet $3$:

    - $a=\dfrac{|3-1|+|3-2|}{2}=\dfrac{2+1}{2}=1{,}5$ (bare de **andre** punktene i egen klynge).
    - $b=\dfrac{|3-7|+|3-8|}{2}=\dfrac{4+5}{2}=4{,}5$.
    - $s=\dfrac{4{,}5-1{,}5}{\max(1{,}5;\ 4{,}5)}=\dfrac{3}{4{,}5}\approx0{,}667$.
    """)
    return


@app.function(hide_code=True)
def silhouette_figure():
    """Number-line example for the silhouette of the point 3 (own cluster {1,2,3}, other {7,8})."""
    fig = Figure(figsize=(9, 3.0), layout="constrained")
    ax = fig.subplots()
    ax.axhline(0, color="#c3c2b7", lw=1, zorder=0)
    t = np.linspace(0, np.pi, 60)
    for q, sign, col in [(1, 1, COLORS[0]), (2, 1, COLORS[0]), (7, -1, COLORS[1]), (8, -1, COLORS[1])]:
        c, r = (3 + q) / 2, abs(3 - q) / 2
        ax.plot(c + r * np.cos(t), sign * (0.08 + 0.22 * r * np.sin(t)), color=col, lw=1.4, zorder=1)
    ax.scatter([1, 2, 3], [0, 0, 0], s=110, color=COLORS[0], zorder=3, label="klynge 1")
    ax.scatter([7, 8], [0, 0], s=110, color=COLORS[1], zorder=3, label="klynge 2")
    ax.scatter([3], [0], s=280, facecolors="none", edgecolors="#0b0b0b", linewidths=1.6, zorder=4)
    ax.text(2.0, 0.45, "a = (2 + 1)/2 = 1,5", ha="center", color=COLORS[0], fontsize=10)
    ax.text(5.5, -0.82, "b = (4 + 5)/2 = 4,5", ha="center", color=COLORS[1], fontsize=10)
    ax.text(10.9, 0.45, "s = (4,5 − 1,5)/4,5 ≈ 0,67", ha="center", va="center", fontsize=10.5, color="#0b0b0b",
            bbox=dict(boxstyle="round,pad=0.35", fc="#fcfcfb", ec="#c3c2b7"))
    ax.set_xlim(0, 13)
    ax.set_ylim(-1.05, 0.75)
    ax.set_yticks([])
    ax.set_xticks(range(0, 10))
    ax.set_xlabel("verdi på tallinjen")
    ax.set_title("Silhouette for punktet 3 (ringen)")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(False)
    return fig


@app.cell(hide_code=True)
def _():
    mo.vstack([
        silhouette_figure(),
        mo.md(r"""
    *Figur 6.* Silhouette for punktet $3$. De blå pilene går til de andre punktene i egen klynge (gjennomsnitt $a$), de oransje til punktene i nærmeste andre klynge (gjennomsnitt $b$). Fordi $b$ er tre ganger så stor som $a$, er $s$ godt over $0$: punktet ligger trygt i riktig klynge.
    """),
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 4.3 Calinski–Harabasz: avstand mellom klynger delt på størrelsen av klyngene

    **Calinski–Harabasz-scoren** (*Calinski–Harabasz score*, CH) er et **forhold** (notatene s. 44):

    $$\text{CH}\ \propto\ \frac{\text{spredning mellom klyngene (stor er bra)}}{\text{spredning inne i klyngene (liten er bra)}} .$$

    Telleren måler hvor langt klyngesentrene ligger fra hverandre (fra midten av alle dataene). Nevneren er i praksis inertia. **Høy CH** betyr tette klynger som ligger godt fra hverandre. Tegnet $\propto$ betyr «proporsjonal med»: det er også en justering for $k$ og $n$, se under.

    | Metrikk | Hva den måler | Best |
    |---|---|---|
    | Inertia | sum av $d^2$ til egen sentroide | **lav**, men faller alltid med $k$ |
    | Silhouette | egen klynge mot nærmeste naboklynge, per punkt | **høy**, maks $1$ |
    | Calinski–Harabasz | mellom-klynge mot inne-i-klynge | **høy** |
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.accordion({
        "Fordypning: formelen for Calinski–Harabasz (ikke i notatene)": mo.md(r"""
    $$\text{CH}=\frac{B/(k-1)}{W/(n-k)},\qquad B=\sum_{j=1}^{k}n_j\,d^2(\boldsymbol\mu_j,\boldsymbol\mu),\qquad W=\text{inertia}.$$

    $\boldsymbol\mu$ er midten av hele datasettet, $\boldsymbol\mu_j$ er sentroiden til klynge $j$, og $n_j$ er antall punkter i den. Delingen på $k-1$ og $n-k$ hindrer at CH bare vokser med $k$, slik inertia faller. Du trenger ikke kunne formelen. Det viktige er ideen: stor avstand mellom, liten avstand inne i.
    """)
    })
    return


@app.function(hide_code=True)
def choose_k_data(seed=0):
    """Five blobs where two lie close together, so different metrics prefer different k."""
    rng = np.random.default_rng(seed)
    centers = np.array([[0.0, 0.0], [1.6, 0.3], [6.0, 0.0], [6.5, 5.0], [1.0, 5.5]])
    return np.vstack([rng.normal(c, 0.6, (50, 2)) for c in centers])


@app.function(hide_code=True)
def choose_k_results():
    """Inertia, silhouette and Calinski–Harabasz for k = 2..8 on choose_k_data(), plus the labels."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import calinski_harabasz_score, silhouette_score

    X = choose_k_data()
    rows, labels = [], {}
    for k in range(2, 9):
        km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(X)
        labels[k] = km.labels_
        rows.append(dict(k=k, inertia=km.inertia_, silhouette=silhouette_score(X, km.labels_),
                         ch=calinski_harabasz_score(X, km.labels_)))
    return X, pd.DataFrame(rows), labels


@app.function(hide_code=True)
def choose_k_figure():
    """Top: inertia, silhouette and CH against k. Bottom: the data clustered with k = 4 and k = 5."""
    X, df, labels = choose_k_results()
    fig = Figure(figsize=(11, 7.0), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=[1, 1.15])
    axes = top.subplots(1, 3)
    specs = [("inertia", "Inertia (lav er bra)", "min"), ("silhouette", "Silhouette (høy er bra)", "max"),
             ("ch", "Calinski–Harabasz (høy er bra)", "max")]
    for ax, (col, title, kind) in zip(axes, specs):
        ax.plot(df["k"], df[col], "o-", color=INK_MUTED, lw=1.5, markersize=5)
        if kind == "max":
            kb = int(df.loc[df[col].idxmax(), "k"])
            ax.plot([kb], [df[col].max()], "o", color=COLORS[1], markersize=11, zorder=4)
            ax.annotate(f"beste: k = {kb}", (kb, df[col].max()), xytext=(10, -14), textcoords="offset points", fontsize=9.5, color=COLORS[1])
        else:
            v4 = float(df.loc[df["k"] == 4, col].iloc[0])
            ax.annotate("albue ved k = 4?", (4, v4), xytext=(25, 40), textcoords="offset points", fontsize=9.5, color=COLORS[1],
                        arrowprops=dict(arrowstyle="-|>", color=COLORS[1], lw=1.2))
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("$k$")
        ax.set_xticks(df["k"])
    bx = bottom.subplots(1, 2, sharex=True, sharey=True)
    for ax, k in zip(bx, (4, 5)):
        ax.scatter(*X.T, s=18, c=[COLORS[l] for l in labels[k]], edgecolors="white", linewidths=0.3)
        ax.set_title(f"k-means med k = {k}", fontsize=11)
        ax.set_aspect("equal")
        ax.set_xlabel("$x_1$")
    bx[0].set_ylabel("$x_2$")
    return fig


@app.cell(hide_code=True)
def _():
    _X, _df, _ = choose_k_results()
    _sil = _df.set_index("k")["silhouette"]
    _ch = _df.set_index("k")["ch"]
    mo.vstack([
        mo.md(r"""
    ### 4.4 Metrikkene kan være uenige

    Her er et datasett med fem grupper, der to av dem (nede til venstre) ligger tett inntil hverandre. Vi kjører k-means for $k=2,\dots,8$ og regner ut alle tre metrikkene.
    """),
        choose_k_figure(),
        mo.md(rf"""
    *Figur 7.* Øverst: de tre metrikkene for hver $k$. Inertia faller hele veien; albuen er tydeligst ved $k=4$. Silhouette er høyest for $k=4$ (${tex(_sil[4], 2)}$ mot ${tex(_sil[5], 2)}$ for $k=5$). Calinski–Harabasz er høyest for $k=5$ (${tex(_ch[5], 0)}$ mot ${tex(_ch[4], 0)}$). Nederst: de to løsningene. Med $k=4$ er de to nære gruppene slått sammen; med $k=5$ er de delt.
    """),
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Hvem har rett, $k=4$ eller $k=5$? **Begge svarene kan forsvares.** Er de to nære gruppene én klynge eller to? Det avhenger av hva dataene betyr, og ingen metrikk kan vite det. Derfor er valg av $k$ vanskelig: **ulike metrikker kan foreslå ulike verdier for $k$**. I praksis ser vi på flere metrikker, plotter dataene (gjerne etter PCA eller t-SNE, 09) og bruker kunnskap om problemet.
    """)
    return


@app.cell(hide_code=True)
def _():
    exam_trap(r"""
    *(Eksamen 2025, oppgave 6.3)* «Hvorfor er det vanskelig å velge antall klynger $k$ i k-means?» Riktig: **ulike metrikker kan foreslå ulike verdier for $k$**. Feller: «det finnes én enkelt metrikk som alltid gir det optimale $k$» (finnes ikke; figur 7 viser uenighet), «k-means velger automatisk det beste $k$ under trening» (nei, $k$ er en hyperparameter du må velge), «den optimale $k$ er alltid lik antall klasser i datasettet» (vi har ingen klasser i uveiledet læring, og klynger trenger ikke svare til klasser). Husk også: inertia alene vil **alltid** foretrekke størst mulig $k$.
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
    calc_4_1 = mo.ui.number(label="s =")
    quiz_4_2 = mc_quiz(
        {
            "Fordi inertia alltid blir lavere når k øker, og blir 0 når hvert punkt har sin egen sentroide": r"Riktig. Laveste inertia vil alltid peke på størst mulig $k$, som er meningsløst (notatene s. 44). Se etter albuen, eller bruk silhouette/CH.",
            "Fordi inertia er tregere å regne ut enn silhouette": r"Inertia er tvert imot den billigste metrikken. Problemet er hva den belønner.",
            "Fordi inertia bare kan brukes på DBSCAN": r"Inertia hører til k-means (sentroider). DBSCAN har ingen sentroider.",
            "Fordi inertia blir høyere når klyngene er kompakte": r"Motsatt: kompakte klynger gir **lav** inertia.",
        },
        correct="Fordi inertia alltid blir lavere når k øker, og blir 0 når hvert punkt har sin egen sentroide",
    )
    quiz_4_3 = mc_quiz(
        {
            "Punktet ligger trolig i feil klynge: det er nærmere naboklyngen enn sin egen": r"Riktig. Negativ $s$ betyr $b<a$: snittavstanden til naboklyngen er mindre enn til egen klynge. $-1$ er dårligst mulig.",
            "Punktet ligger midt i sin klynge, langt fra alle andre": r"Det gir $s$ nær $+1$ (liten $a$, stor $b$).",
            "Punktet ligger nøyaktig på grensen mellom to klynger": r"På grensen er $a\approx b$, og da er $s\approx0$.",
            "Klyngingen er perfekt, fordi silhouette skal være så lav som mulig": r"Silhouette skal være **høy** (best er $1$). Det er inertia som skal være lav.",
        },
        correct="Punktet ligger trolig i feil klynge: det er nærmere naboklyngen enn sin egen",
    )
    return calc_4_1, quiz_4_2, quiz_4_3


@app.cell(hide_code=True)
def _(calc_4_1):
    calc_block(
        r"**Spørsmål 4.1.** For et punkt er gjennomsnittlig avstand til de andre punktene i egen klynge $a=2$, og gjennomsnittlig avstand til punktene i nærmeste andre klynge $b=5$. Hva er silhouette-koeffisienten $s$?",
        calc_4_1, 0.6, 0.005,
        r"""
    $$s=\frac{b-a}{\max(a,b)}=\frac{5-2}{\max(2,5)}=\frac{3}{5}=0{,}6 .$$

    $s$ er positiv, så punktet ligger i riktig klynge, men ikke helt trygt (best er $1$).
    """,
        hint="Del på den største av a og b.",
    )
    return


@app.cell(hide_code=True)
def _(quiz_4_2):
    quiz_block(r"**Spørsmål 4.2.** Hvorfor kan vi ikke bare velge den $k$ som gir lavest inertia?", quiz_4_2)
    return


@app.cell(hide_code=True)
def _(quiz_4_3):
    quiz_block(r"**Spørsmål 4.3.** Et punkt har silhouette-koeffisient $s=-0{,}6$. Hva betyr det?", quiz_4_3)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 5. Når virker k-means, og når feiler den?

    ### 5.1 Den skjulte antakelsen

    k-means gir hvert punkt til **nærmeste sentroide**. Det betyr at grensen mellom to klynger alltid er en **rett strek midt mellom** to sentroider. Hver klynge blir et område rundt ett midtpunkt. k-means fungerer derfor godt når klyngene er **runde klumper**, og når

    $$\text{avstanden innad i en klynge}\ <\ \text{avstanden mellom klyngene}.$$

    Er det motsatt, feiler k-means **selv om du har valgt riktig $k$** (notatene s. 44–45). Notatene trekker en viktig lærdom av dette: **alle læringsalgoritmer har innebygde antakelser** om problemet de skal løse. Antakelsen til k-means er «klynger er klumper rundt et midtpunkt».

    Figur 8 viser fire datasett. Alle har riktig $k$.
    """)
    return


@app.function(hide_code=True)
def compare_datasets():
    """Four 2D datasets for the k-means/DBSCAN comparison: (name, X, k, eps, min_samples).
    eps is chosen so that DBSCAN finds the true groups."""
    from sklearn.datasets import make_circles, make_moons

    rng = np.random.default_rng(4)
    centers = np.array([[1.0, 1.0], [5.0, 1.8], [2.8, 5.0]])
    outl = np.array([[8.5, 7.5], [9.0, 6.8], [-2.5, 6.5], [8.2, -1.5]])
    Xb = np.vstack([rng.normal(c, 0.7, (60, 2)) for c in centers] + [outl])
    rng = np.random.default_rng(5)
    Xs = np.vstack([np.c_[rng.uniform(0, 8, 90), yc + rng.normal(0, 0.15, 90)] for yc in (0.0, 1.3, 2.6)])
    Xm, _ = make_moons(300, noise=0.07, random_state=0)
    Xc, _ = make_circles(300, factor=0.45, noise=0.06, random_state=0)
    return [
        ("Runde klumper (+ 4 utliggere)", Xb, 3, 0.8, 5),
        ("Lange, parallelle bånd", Xs, 3, 0.5, 5),
        ("To måner", Xm, 2, 0.2, 5),
        ("To ringer", Xc, 2, 0.2, 5),
    ]


@app.function(hide_code=True)
def draw_kmeans_panel(ax, X, k):
    """k-means (k-means++, 10 starts) on X, points coloured by cluster, centroids as black-edged X."""
    from sklearn.cluster import KMeans

    km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(X)
    ax.scatter(*X.T, s=12, c=[COLORS[l] for l in km.labels_], edgecolors="none")
    ax.scatter(*km.cluster_centers_.T, marker="X", s=170, c=COLORS[:k], edgecolors="#0b0b0b", linewidths=1.2, zorder=4)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xticks([])
    ax.set_yticks([])


@app.function(hide_code=True)
def kmeans_fail_figure():
    """k-means with the right k on the four comparison datasets."""
    data = compare_datasets()
    fig = Figure(figsize=(11.5, 3.4), layout="constrained")
    axes = fig.subplots(1, 4)
    verdict = ["fungerer", "feiler", "feiler", "feiler"]
    for ax, (name, X, k, _, _), v in zip(axes, data, verdict):
        draw_kmeans_panel(ax, X, k)
        ax.set_title(f"{name}\nk = {k}: {v}", fontsize=10)
    return fig


@app.cell(hide_code=True)
def _():
    mo.vstack([
        kmeans_fail_figure(),
        mo.md(r"""
    *Figur 8.* k-means med **riktig** $k$ på fire datasett. Fargene er klyngene k-means fant, kryssene er sentroidene. Bare de runde klumpene blir riktige, og selv der blir de fire utliggerne puttet inn i en klynge. De lange båndene kuttes på tvers: punktene i hvert bånd ligger **lenger fra hverandre** (opptil $8$) enn båndene ligger fra hverandre ($1{,}3$), så antakelsen bryter sammen. Månene og ringene får rette grenser der de skulle hatt buede.
    """),
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 5.2 Fordeler og ulemper (notatene s. 45)

    | Fordeler | Ulemper |
    |---|---|
    | Lett å forstå og implementere. | Du **må** velge $k$, og automatisk valg fungerer ofte dårlig (del 4). |
    | Rask, også for store datasett (stor $n$), særlig med `MiniBatchKMeans`. | **Svak med utliggere**: de må havne i en klynge og trekker sentroiden bort fra klyngens ekte midte. |
    | | Antar runde, kompakte klynger (figur 8). |
    | | Svak i høye dimensjoner, fordi euklidsk avstand blir nesten lik for alle par (del 7). |

    Én ting til, som eksamen liker: k-means bruker avstand, så en feature målt i store tall (for eksempel inntekt i kroner) **overdøver** en feature målt i små tall (for eksempel alder). **Skaler** featurene først, slik du lærte i 01 (del 6).
    """)
    return


@app.cell(hide_code=True)
def _():
    exam_trap(r"""
    *(Eksamen 2024, oppgave 29)* «Når bør vi bruke k-means?» Riktig: **når avstanden innad i klyngen er mindre enn avstandene mellom klyngene**. De tre andre alternativene er snudd på hodet:

    - «Når vi **ikke** har en god hypotese om hvor mange klynger som finnes»: k-means **krever** $k$. Uten en idé om $k$ er DBSCAN et bedre valg.
    - «Når features har **ulike størrelsesordener**»: da blir avstandene skjeve. Det er et argument for å skalere, ikke for k-means.
    - «Når klyngene **ikke** er lineært separerbare»: k-means lager rette grenser, så den passer nettopp **dårlig** her (månene i figur 8).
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
            "Tre runde, godt adskilte grupper av omtrent samme størrelse": r"Riktig. Avstand innad er liten og avstand mellom er stor, akkurat det k-means antar.",
            "To ringer, den ene inni den andre": r"Ringene har samme midtpunkt. Det finnes ingen rett strek som skiller dem, og k-means deler dem i to halvdeler (figur 8).",
            "To lange bånd som ligger tett side om side": r"Punktene i hvert bånd ligger lenger fra hverandre enn båndene ligger fra hverandre. Da kutter k-means på tvers (figur 8).",
            "Et datasett der vi ikke aner hvor mange grupper det finnes": r"k-means trenger $k$. Uten noen idé om $k$ må du prøve mange verdier og stole på metrikker som kan være uenige (del 4).",
        },
        correct="Tre runde, godt adskilte grupper av omtrent samme størrelse",
    )
    quiz_5_2 = mc_quiz(
        {
            "Den blir automatisk ignorert av k-means": r"k-means ignorerer aldri et punkt. **Alle** punkter må tildeles en klynge.",
            "Den havner i en klynge og trekker sentroiden mot seg": r"Riktig. Sentroiden er et gjennomsnitt, og et gjennomsnitt dras mot ekstreme verdier (notatene s. 45). DBSCAN kan i stedet merke den som støy.",
            "Den får label −1": r"Label $-1$ (støy) er DBSCAN sin måte. k-means har ikke noe begrep om støy.",
            "Den gjør at k-means velger en større k": r"$k$ velger du selv. k-means endrer den aldri.",
        },
        correct="Den havner i en klynge og trekker sentroiden mot seg",
    )
    return quiz_5_1, quiz_5_2


@app.cell(hide_code=True)
def _(quiz_5_1):
    quiz_block(r"**Spørsmål 5.1.** For hvilket datasett vil k-means med riktig $k$ mest sannsynlig gi gode klynger?", quiz_5_1)
    return


@app.cell(hide_code=True)
def _(quiz_5_2):
    quiz_block(r"**Spørsmål 5.2.** Hva skjer med en ekstrem utligger når vi kjører k-means?", quiz_5_2)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 6. DBSCAN: klynger er tette områder

    ### 6.1 Metafor: folk på en fest

    Se for deg en fest sett ovenfra. Folk klumper seg sammen i grupper. Strekk ut armen: hvor mange står innenfor rekkevidde?

    - Har du **mange** innenfor armlengde, står du **midt i en klump**. Du er et **kjernepunkt**.
    - Har du **få** rundt deg, men står rett ved siden av noen som er midt i en klump, er du **i utkanten** av klumpen. Du er et **kantpunkt**.
    - Står du **alene** i et hjørne, uten noen fra en klump innen rekkevidde, hører du ikke til noen gruppe. Du er **støy**.

    En gruppe er alle som kan nås ved å gå fra person til person, med maks én armlengde per steg, gjennom folk som står midt i klumpen.

    Det er **DBSCAN** (*Density-Based Spatial Clustering of Applications with Noise*, Ester og medforfattere, 1996). Der k-means måler likhet som **avstand til et midtpunkt**, måler DBSCAN likhet som **tetthet** (notatene s. 43 og 45).

    ### 6.2 To hyperparametre og tre typer punkter

    - $\varepsilon$ (`eps`, epsilon): «armlengden». Den **største avstanden** mellom to punkter for at de skal regnes som **naboer**.
    - `min_samples`: hvor mange naboer et punkt må ha innenfor $\varepsilon$ for å være et kjernepunkt.

    Med disse to deler DBSCAN punktene i tre typer (notatene s. 45):

    | Type | Regel | På festen |
    |---|---|---|
    | **Kjernepunkt** (*core point*) | har minst `min_samples` punkter innenfor $\varepsilon$ | midt i klumpen |
    | **Kantpunkt** (*border point*, notatene: ikke-kjernepunkt) | er **ikke** kjernepunkt selv, men ligger innenfor $\varepsilon$ av et kjernepunkt | i utkanten |
    | **Støy** (*noise*, *outlier*) | verken kjernepunkt eller innenfor $\varepsilon$ av et kjernepunkt | alene i hjørnet |

    Kantpunkter **hører til** klyngen, men de **utvider den ikke**: man kan ikke gå videre fra et kantpunkt til nye punkter. Støypunkter får label $-1$ i sklearn.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.callout(mo.md(r"""
    **En presisering av notatene (s. 45).** Notatene sier at et punkt er kjernepunkt hvis antall naboer innenfor $\varepsilon$ er «**større enn** min_samples». I scikit-learn er regelen litt annerledes: **punktet selv teller med**, og kravet er **minst** (≥) `min_samples`. Med `min_samples=5` må punktet altså ha minst $4$ **andre** punkter innenfor $\varepsilon$. Vi bruker sklearn-regelen i hele notatboken. Ideen er den samme, og det er ideen eksamen spør om. Hvis en oppgave skulle be deg telle, les nøye hvordan den definerer det.
    """), kind="info")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 6.3 Hvordan klyngene vokser: en kjede av korte steg

    DBSCAN går gjennom kjernepunktene. Fra hvert kjernepunkt sprer klyngen seg til alle naboer innenfor $\varepsilon$. Er naboen også et kjernepunkt, sprer den seg videre derfra. Er naboen et kantpunkt, blir den med, men spredningen stopper der. Punktene som aldri blir nådd, er støy (notatene s. 45).

    Resultatet er en enkel regel: **to punkter er i samme klynge hvis du kan gå fra det ene til det andre gjennom en kjede av punkter der hvert steg er høyst $\varepsilon$** (og stegene går via kjernepunkter). Derfor kan en DBSCAN-klynge ha **hvilken som helst form**, for eksempel en ring eller en måne: den følger bare de tette områdene.

    Legg merke til hva som **ikke** er en hyperparameter: **antall klynger**. Det er et **resultat** av $\varepsilon$ og `min_samples`, ikke noe du velger.

    ### 6.4 Regneeksempel: kjerne, kant eller støy?

    Åtte punkter, $\varepsilon=1{,}2$ og `min_samples` $=3$ (punktet selv teller med):

    $$A=(0,0),\ B=(1,0),\ C=(2,0),\ D=(3,0),\ E=(2,1),\ F=(5,0),\ G=(6,0),\ H=(5,3).$$

    Naboavstander: rett til siden eller rett opp er avstanden $1\le1{,}2$, så de er naboer. På skrå er avstanden $\sqrt2\approx1{,}41>1{,}2$, så de er **ikke** naboer.

    | Punkt | Punkter innenfor $\varepsilon$ (inkl. seg selv) | Antall | Kjerne? | Type |
    |---|---|---|---|---|
    | $A$ | $A, B$ | $2$ | nei | **kant** (nabo til kjernen $B$) |
    | $B$ | $A, B, C$ | $3$ | **ja** | **kjerne** |
    | $C$ | $B, C, D, E$ | $4$ | **ja** | **kjerne** |
    | $D$ | $C, D$ | $2$ | nei | **kant** (nabo til kjernen $C$) |
    | $E$ | $C, E$ | $2$ | nei | **kant** (nabo til kjernen $C$) |
    | $F$ | $F, G$ | $2$ | nei | **støy** |
    | $G$ | $F, G$ | $2$ | nei | **støy** |
    | $H$ | $H$ | $1$ | nei | **støy** |

    Resultat: **én klynge** $\{A,B,C,D,E\}$ med kjernepunktene $B$ og $C$, og **tre støypunkter**. Se spesielt på $F$ og $G$: de er naboer, men **ingen av dem er kjernepunkt**, så de kan ikke starte en klynge. To punkter alene er ikke en «tett» gruppe når `min_samples` er $3$.
    """)
    return


@app.function(hide_code=True)
def dbscan_parts(X, eps, min_samples):
    """sklearn DBSCAN: returns (labels, core mask). Border = label ≥ 0 and not core; noise = label −1."""
    from sklearn.cluster import DBSCAN

    db = DBSCAN(eps=eps, min_samples=min_samples).fit(X)
    core = np.zeros(len(X), dtype=bool)
    core[db.core_sample_indices_] = True
    return db.labels_, core


@app.function(hide_code=True)
def draw_dbscan(ax, X, labels, core, s_core=26, eps_circle=None):
    """Core = filled in the cluster colour, border = hollow ring in the cluster colour, noise = grey x.
    eps_circle: (x, y, eps) draws a dashed reference circle with radius eps."""
    border = (labels >= 0) & ~core
    noise = labels == -1
    cc = [COLORS[l % len(COLORS)] for l in labels[core]]
    bc = [COLORS[l % len(COLORS)] for l in labels[border]]
    ax.scatter(*X[core].T, s=s_core, c=cc, edgecolors="white", linewidths=0.4, zorder=3)
    ax.scatter(*X[border].T, s=s_core, facecolors="white", edgecolors=bc, linewidths=1.4, zorder=3)
    ax.scatter(*X[noise].T, s=s_core * 0.9, marker="x", color="#52514e", linewidths=1.1, zorder=2)
    if eps_circle is not None:
        x0, y0, r = eps_circle
        from matplotlib.patches import Circle

        ax.add_patch(Circle((x0, y0), r, fill=False, ls="--", lw=1.2, ec="#0b0b0b", zorder=4))
        ax.plot([x0], [y0], "o", color="#0b0b0b", markersize=2.5, zorder=4)
        ax.text(x0, y0 - r - 0.04, "ε", ha="center", va="top", fontsize=11, color="#0b0b0b")


@app.function(hide_code=True)
def dbscan_hand_figure():
    """The eight-point example with ε-circles: core, border and noise points."""
    from matplotlib.patches import Circle

    pts = {"A": (0, 0), "B": (1, 0), "C": (2, 0), "D": (3, 0), "E": (2, 1), "F": (5, 0), "G": (6, 0), "H": (5, 3)}
    X = np.array(list(pts.values()), dtype=float)
    labels, core = dbscan_parts(X, 1.2, 3)
    fig = Figure(figsize=(9.5, 4.2), layout="constrained")
    ax = fig.subplots()
    for (nm, (x, y)), c in zip(pts.items(), core):
        ax.add_patch(Circle((x, y), 1.2, fill=True, fc=COLORS[0] if c else "#e1e0d9", alpha=0.10 if c else 0.35,
                            ec=COLORS[0] if c else "#c3c2b7", lw=1.0, ls="-" if c else ":"))
    draw_dbscan(ax, X, labels, core, s_core=150)
    for nm, (x, y) in pts.items():
        ax.text(x + 0.17, y + 0.2, nm, fontsize=12, fontweight="bold", color="#0b0b0b")
    ax.scatter([], [], s=80, color=COLORS[0], label="kjernepunkt")
    ax.scatter([], [], s=80, facecolors="white", edgecolors=COLORS[0], linewidths=1.4, label="kantpunkt")
    ax.scatter([], [], s=70, marker="x", color="#52514e", label="støy")
    ax.legend(loc="upper right", fontsize=9.5)
    ax.set_xlim(-1.5, 8.5)
    ax.set_ylim(-1.5, 4.4)
    ax.set_aspect("equal")
    ax.set_xlabel("$x_1$")
    ax.set_ylabel("$x_2$")
    ax.set_title("DBSCAN for hånd: ε = 1,2 og min_samples = 3")
    return fig


@app.cell(hide_code=True)
def _():
    mo.vstack([
        dbscan_hand_figure(),
        mo.md(r"""
    *Figur 9.* Regneeksempelet. Hver sirkel har radius $\varepsilon=1{,}2$ rundt et punkt (blå sirkel rundt kjernepunkter, grå rundt de andre). $B$ og $C$ har minst tre punkter i sirkelen sin og er kjernepunkter (fylt). $A$, $D$ og $E$ ligger i sirkelen til et kjernepunkt og blir kantpunkter (ring). $F$, $G$ og $H$ er støy (kryss): $F$ og $G$ ser hverandre, men ingen av dem har nok naboer.
    """),
    ])
    return


@app.cell(hide_code=True)
def _():
    exam_trap(r"""
    *(Eksamen 2025, oppgave 6.4)* «Ifølge DBSCAN tilhører to punkter samme klynge dersom …» Riktig: **det ene kan nås fra det andre gjennom en kjede av punkter der hvert skritt har lengde som ikke overstiger $\varepsilon$**. Feller: «de begge ligger langt unna sin nærmeste sentroide» og «samme Voronoi-region fra k-means» handler om **k-means** (DBSCAN har ingen sentroider). Et Voronoi-område er bare området nærmest én sentroide, altså en k-means-klynge. Alternativet «de har identiske feature-vektorer» ble også godkjent ved sensur (to like punkter har avstand $0\le\varepsilon$), men det er ikke definisjonen: lær kjede-svaret.
    """)
    return


@app.function(hide_code=True)
def make_smiley(seed=0):
    """Smiley dataset like the figure in exam 2024, task 30: face ring, two eyes, mouth and 25 random noise points."""
    rng = np.random.default_rng(seed)
    t = rng.uniform(0, 2 * np.pi, 240)
    face = np.c_[np.cos(t), np.sin(t)] + rng.normal(0, 0.035, (240, 2))
    eye_l = rng.normal([-0.38, 0.35], 0.06, (30, 2))
    eye_r = rng.normal([0.38, 0.35], 0.06, (30, 2))
    tm = rng.uniform(np.pi * 1.15, np.pi * 1.85, 80)
    mouth = np.c_[0.55 * np.cos(tm), 0.55 * np.sin(tm) - 0.05] + rng.normal(0, 0.03, (80, 2))
    noise = rng.uniform(-1.1, 1.1, (25, 2))
    return np.vstack([face, eye_l, eye_r, mouth, noise])


@app.function(hide_code=True)
def density_data(seed=1):
    """Two dense blobs close together and one sparse blob: no single ε fits all three."""
    rng = np.random.default_rng(seed)
    a = rng.normal([-0.75, 0.5], 0.06, (90, 2))
    b = rng.normal([-0.4, 0.5], 0.06, (90, 2))
    s = rng.normal([0.45, -0.35], 0.3, (60, 2))
    return np.vstack([a, b, s])


@app.function(hide_code=True)
def moons_data():
    """Two moons, centred and scaled to about the same size as the smiley."""
    from sklearn.datasets import make_moons

    X, _ = make_moons(300, noise=0.07, random_state=0)
    return (X - X.mean(0)) * 0.8


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 6.5 Prøv DBSCAN selv

    Velg et datasett og still på $\varepsilon$ og `min_samples`. **Fylte** punkter er kjernepunkter, **ringer** er kantpunkter, og **grå kryss** er støy. Fargen viser klyngen. Den stiplede sirkelen nede til høyre har radius $\varepsilon$, så du ser hvor lang «armen» er.
    """)
    return


@app.cell(hide_code=True)
def _():
    db_data = mo.ui.radio(
        options={"Smiley (eksamen 2024)": "smiley", "To måner": "moons", "Ulik tetthet": "density"},
        value="Smiley (eksamen 2024)", label="**Datasett**", inline=True,
    )
    db_eps = mo.ui.slider(0.02, 0.5, step=0.005, value=0.065, label="**ε (eps)**", show_value=True)
    db_min = mo.ui.slider(2, 30, step=1, value=5, label="**min_samples**", show_value=True)
    return db_data, db_eps, db_min


@app.cell(hide_code=True)
def _(db_data, db_eps, db_min):
    _X = {"smiley": make_smiley, "moons": moons_data, "density": density_data}[db_data.value]()
    _labels, _core = dbscan_parts(_X, db_eps.value, db_min.value)
    _n_cl = int(_labels.max() + 1)
    _n_core = int(_core.sum())
    _n_noise = int((_labels == -1).sum())
    _n_border = len(_X) - _n_core - _n_noise
    _fig = Figure(figsize=(7.2, 6.0), layout="constrained")
    _ax = _fig.subplots()
    draw_dbscan(_ax, _X, _labels, _core, s_core=22, eps_circle=(1.05, -1.0, db_eps.value))
    _ax.set_xlim(-1.35, 1.45)
    _ax.set_ylim(-1.35, 1.25)
    _ax.set_aspect("equal")
    _ax.set_xlabel("$x_1$")
    _ax.set_ylabel("$x_2$")
    _ax.set_title(f"{_n_cl} {'klynge' if _n_cl == 1 else 'klynger'} · {_n_core} kjerne · {_n_border} kant · {_n_noise} støy")
    mo.vstack([
        db_data,
        mo.hstack([db_eps, db_min], justify="start", gap=2),
        _fig,
        mo.md(r"""
    *Figur 10.* DBSCAN med valgte parametre. Tittelen teller klynger og punkttyper. Fargene gjentas hvis det er flere enn åtte klynger.
    """),
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.vstack([
        mo.md(r"""
    **Prøv dette:**

    1. *Smiley* med startverdiene ($\varepsilon=0{,}065$, `min_samples` $=5$). Hvor mange klynger og støypunkter får du? Ligner det på figuren i eksamen 2024, oppgave 30?
    2. Øk $\varepsilon$ sakte til ansiktet blir **fire** klynger (ring, to øyne, munn). Hvilken $\varepsilon$ trengs? Hva skjer når du fortsetter helt opp til $0{,}3$?
    3. Sett $\varepsilon=0{,}15$ og øk `min_samples` til $25$. Hva skjer med ringen?
    4. *To måner*: finn en $\varepsilon$ som gir to klynger. Klarte k-means det i figur 8?
    5. *Ulik tetthet*: prøv å få **tre** klynger med lite støy. Går det?
    """),
        mo.accordion({"Hva du bør se": mo.md(r"""
    1. Rundt $20$ små klynger og over $100$ støypunkter. Ringen er hakket opp i mange biter. Det er nettopp eksamensfiguren: **for lav $\varepsilon$**. Armen er så kort at kjeden brytes ved hvert lille hull.
    2. Mellom omtrent $\varepsilon=0{,}13$ og $0{,}17$ får du ring, to øyne og munn, og nesten bare de tilfeldige punktene er støy. Rundt $0{,}2$ vokser munnen sammen med ringen. Ved $\varepsilon=0{,}3$ blir **alt én klynge**: armen er så lang at kjeden når fra ringen til øynene og munnen. For **høy $\varepsilon$** slår sammen klynger som skulle vært adskilt.
    3. Nesten hele ringen blir **støy**, og bare de tetteste delene (øynene og en del av munnen) overlever. For **høy** `min_samples` gir mye støy, men på en annen måte: tynne områder forsvinner, og du får **få**, ikke mange, klynger.
    4. Med $\varepsilon$ mellom omtrent $0{,}1$ og $0{,}2$ følger DBSCAN de buede formene og finner to klynger. k-means kunne ikke, fordi den lager rette grenser.
    5. Nei. Med liten $\varepsilon$ (under ca. $0{,}08$) er de to tette klumpene adskilt, men hele den spredte klumpen blir støy. Med større $\varepsilon$ dukker den spredte klumpen opp, men da smelter de to tette klumpene sammen. **Én global $\varepsilon$ passer ikke når tettheten varierer** (notatene s. 45).
    """)}),
    ])
    return


@app.function(hide_code=True)
def smiley_diagnosis_figure():
    """2×2 panels on the smiley: ε too low, ε too high, min_samples too high, good choice."""
    X = make_smiley()
    cases = [(0.065, 5, "(a) For lav ε (0,065)"), (0.30, 5, "(b) For høy ε (0,30)"),
             (0.15, 25, "(c) For høy min_samples (25)"), (0.15, 5, "(d) Godt valg: ε = 0,15, min_samples = 5")]
    fig = Figure(figsize=(9.5, 9.0), layout="constrained")
    axes = fig.subplots(2, 2).ravel()
    for ax, (eps, ms, title) in zip(axes, cases):
        labels, core = dbscan_parts(X, eps, ms)
        draw_dbscan(ax, X, labels, core, s_core=16)
        n_cl = labels.max() + 1
        ax.set_title(f"{title}\n{n_cl} {'klynge' if n_cl == 1 else 'klynger'}, {(labels == -1).sum()} støypunkter", fontsize=10.5)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
    return fig


@app.cell(hide_code=True)
def _():
    mo.vstack([
        mo.md(r"""
    ### 6.6 Les en DBSCAN-figur: hva er feil?

    Eksamen 2024 viste en figur av en DBSCAN-klynging og spurte hvilken parameter som var valgt dårlig. Figur 11 viser de fire typiske bildene på smiley-dataene. Lær deg «signaturen» til hvert av dem.
    """),
        smiley_diagnosis_figure(),
        mo.md(r"""
    *Figur 11.* Samme data, fire parametervalg. Fargene er klynger, grå kryss er støy. (a) Mange **små, oppstykkede** klynger og **mye støy**. (b) **Én** stor klynge og nesten ingen støy: alt er slått sammen. (c) Mye støy, men **få** klynger: bare de tetteste områdene overlever. (d) Fire riktige klynger og bare de tilfeldige punktene som støy.
    """),
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    | Det du ser i figuren | Diagnose | Hvorfor |
    |---|---|---|
    | Mange små, oppstykkede klynger + mye støy | **for lav $\varepsilon$** | Kjeden av steg $\le\varepsilon$ brytes ved hvert lille hull. |
    | Én eller få store klynger, nesten ingen støy, ting som skulle vært adskilt er slått sammen | **for høy $\varepsilon$** | Kjeden når over gapene mellom klyngene. |
    | Mye støy, men få klynger; tynne deler forsvinner | **for høy `min_samples`** | Få punkter har nok naboer til å bli kjernepunkter. |
    | Nesten ingen støy; tilfeldige punktpar blir egne mini-klynger, og klynger henger sammen via tynne «broer» | **for lav `min_samples`** | Nesten alle punkter blir kjernepunkter. |
    """)
    return


@app.cell(hide_code=True)
def _():
    exam_trap(r"""
    *(Eksamen 2024, oppgave 30)* Smiley-figuren med **mange små fragmenterte klynger og mange støypunkter** betyr **for lav $\varepsilon$**. Både for lav $\varepsilon$ og for høy `min_samples` gir mer støy, men det er **oppstykkingen** av ringen i mange små biter som peker på $\varepsilon$ (sammenlign (a) og (c) i figur 11). For høy $\varepsilon$ gir det motsatte: få, store klynger.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 6.7 Fordeler og ulemper (notatene s. 45)

    | Fordeler | Ulemper |
    |---|---|
    | Du trenger **ikke** oppgi antall klynger, og algoritmen antar ikke noe om det. | Følsom for valget av $\varepsilon$ og `min_samples` (figur 11). |
    | Finner klynger med **vilkårlig form** (måner, ringer, bånd). | $\varepsilon$ og `min_samples` er **globale**: samme verdi for hele datasettet. Svak når tettheten varierer (datasettet «Ulik tetthet»). |
    | **Robust mot utliggere**: den finner dem og prøver **ikke** å putte dem i klynger. | **Treg for store datasett** (stor $n$): den må finne naboene til alle punktene, i verste fall avstanden mellom alle par. |
    | | Svak i høye dimensjoner, fordi den bygger på avstand (del 7). |
    """)
    return


@app.cell(hide_code=True)
def _():
    exam_trap(r"""
    *(Eksamen 2024, oppgave 27)* «Hvilken egenskap gjør DBSCAN særlig robust?» Riktig: **den identifiserer outliers og prøver ikke å putte disse i klynger**. Feller: «kan bruke ulike hyperparametre i ulike klynger» (nei, de er **globale**), «om et punkt er kjernepunkt er ikke sensitivt for valg av epsilon» (det er helt avhengig av $\varepsilon$), og «hyperparameteren som angir antall klynger er valgfri» (den **finnes ikke**; antall klynger er et resultat).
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
    calc_6_1 = mo.ui.number(label="Antall støypunkter =")
    quiz_6_2 = mc_quiz(
        {
            "Et punkt med færre enn min_samples naboer, men som ligger innenfor ε av et kjernepunkt": r"Riktig. Det hører til klyngen, men utvider den ikke (notatene s. 45).",
            "Et punkt med færre enn min_samples naboer og ingen kjernepunkt innenfor ε": r"Det er **støy**. Et kantpunkt må ha et kjernepunkt innenfor $\varepsilon$.",
            "Et punkt som ligger nøyaktig ε fra sentroiden": r"DBSCAN har ingen sentroider. Det er k-means som har det.",
            "Et kjernepunkt som ligger ytterst i klyngen": r"Et kjernepunkt er et kjernepunkt uansett hvor det ligger. Kantpunkter er **ikke** kjernepunkter.",
        },
        correct="Et punkt med færre enn min_samples naboer, men som ligger innenfor ε av et kjernepunkt",
    )
    quiz_6_3 = mc_quiz(
        {
            "Flere og mindre klynger": r"Det skjer når $\varepsilon$ blir **mindre**. Større $\varepsilon$ gjør det lettere å henge sammen.",
            "Klyngene slås sammen, og det blir mindre støy": r"Riktig. Med stor nok $\varepsilon$ blir alle punktene én klynge (figur 11 b).",
            "Antall klynger øker, fordi k økes automatisk": r"DBSCAN har ingen $k$. Antall klynger er et resultat av $\varepsilon$ og `min_samples`.",
            "Ingenting, fordi bare min_samples avgjør hvem som er kjernepunkt": r"Kjernepunkt avgjøres av **begge**: hvor mange naboer (`min_samples`) **innenfor $\varepsilon$**.",
        },
        correct="Klyngene slås sammen, og det blir mindre støy",
    )
    return calc_6_1, quiz_6_2, quiz_6_3


@app.cell(hide_code=True)
def _(calc_6_1):
    calc_block(
        r"""**Spørsmål 6.1.** Sju punkter ligger på en tallinje: $0;\ 0{,}5;\ 1;\ 1{,}5;\ 4;\ 4{,}4;\ 9$. Vi kjører DBSCAN med $\varepsilon=0{,}6$ og `min_samples` $=3$ (punktet selv teller med). Hvor mange punkter blir **støy**?""",
        calc_6_1, 3, 0.01,
        r"""
    Tell punktene innenfor $0{,}6$ (inkludert punktet selv):

    | Punkt | Innenfor $0{,}6$ | Antall | Type |
    |---|---|---|---|
    | $0$ | $0;\ 0{,}5$ | $2$ | kant (nabo til kjernen $0{,}5$) |
    | $0{,}5$ | $0;\ 0{,}5;\ 1$ | $3$ | **kjerne** |
    | $1$ | $0{,}5;\ 1;\ 1{,}5$ | $3$ | **kjerne** |
    | $1{,}5$ | $1;\ 1{,}5$ | $2$ | kant (nabo til kjernen $1$) |
    | $4$ | $4;\ 4{,}4$ | $2$ | **støy** |
    | $4{,}4$ | $4;\ 4{,}4$ | $2$ | **støy** |
    | $9$ | $9$ | $1$ | **støy** |

    Svaret er $3$. Fellen er $4$ og $4{,}4$: de er naboer, men ingen av dem er kjernepunkt, og de ligger ikke nær noe kjernepunkt.
    """,
        hint="Finn kjernepunktene først. Et punkt som ikke er kjerne, er bare kant hvis et kjernepunkt ligger innenfor ε.",
    )
    return


@app.cell(hide_code=True)
def _(quiz_6_2):
    quiz_block(r"**Spørsmål 6.2.** Hva er et **kantpunkt** i DBSCAN?", quiz_6_2)
    return


@app.cell(hide_code=True)
def _(quiz_6_3):
    quiz_block(r"**Spørsmål 6.3.** Du har en god DBSCAN-klynging og gjør $\varepsilon$ mye **større**. Hva skjer typisk?", quiz_6_3)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 7. k-means mot DBSCAN, og et felles problem

    ### 7.1 Side om side

    | | k-means | DBSCAN |
    |---|---|---|
    | **Kategori** | sentroidebasert | tetthetsbasert |
    | **Likhet** | avstand til nærmeste sentroide | tetthet: naboer innenfor $\varepsilon$ |
    | **Du må velge** | $k$ (antall klynger) | $\varepsilon$ og `min_samples` |
    | **Antall klynger** | bestemmer du | blir et **resultat** |
    | **Klyngeform** | runde klumper, rette grenser | vilkårlig form |
    | **Utliggere** | må inn i en klynge og trekker sentroiden | merkes som **støy** (label $-1$) |
    | **Ulik tetthet** | greit så lenge klumpene er runde og adskilt | svakt: én global $\varepsilon$ |
    | **Stor $n$** | rask (særlig `MiniBatchKMeans`) | **treg** (naboer for alle punkter) |
    | **Høy dimensjon** | svak | svak |
    | **Nye data** | `predict`: nærmeste sentroide | ingen `predict`/`transform`: må kjøre `fit_predict` på alle dataene på nytt |

    Den siste raden kommer fra notatene (s. 55): DBSCAN er **ikke-parametrisk**. Den lager ingen formel du kan ta med deg til nye punkter. Det samme gjelder t-SNE (09).
    """)
    return


@app.function(hide_code=True)
def compare_figure():
    """2×4 panels: k-means (top) and DBSCAN (bottom) on the four comparison datasets."""
    data = compare_datasets()
    fig = Figure(figsize=(11.5, 6.4), layout="constrained")
    axes = fig.subplots(2, 4)
    for j, (name, X, k, eps, ms) in enumerate(data):
        draw_kmeans_panel(axes[0, j], X, k)
        axes[0, j].set_title(f"{name}\nk-means, k = {k}", fontsize=10)
        labels, core = dbscan_parts(X, eps, ms)
        draw_dbscan(axes[1, j], X, labels, core, s_core=12)
        axes[1, j].set_title(f"DBSCAN, ε = {eps}".replace(".", ",") + f": {labels.max() + 1} klynger, {(labels == -1).sum()} støy", fontsize=10)
        axes[1, j].set_aspect("equal", adjustable="datalim")
        axes[1, j].set_xticks([])
        axes[1, j].set_yticks([])
    return fig


@app.cell(hide_code=True)
def _():
    mo.vstack([
        compare_figure(),
        mo.md(r"""
    *Figur 12.* Øverst k-means (med riktig $k$), nederst DBSCAN (med `min_samples` $=5$ og en passende $\varepsilon$). DBSCAN finner båndene, månene og ringene, fordi den følger tette områder i stedet for å tegne rette grenser. I klumpene til venstre merker DBSCAN de fire utliggerne (og tre punkter helt i utkanten av klumpene) som støy (grå kryss), mens k-means må putte dem i en klynge. Husk: her har vi **valgt** gode parametre for begge. Med dårlig $\varepsilon$ ser DBSCAN ut som figur 11.
    """),
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 7.2 Begge svikter i høye dimensjoner: konsentrasjon av avstander

    Du så dette første gang i 05 (del 5.3): når antall features $d$ blir stort, blir avstandene mellom tilfeldige punkter **store, men nesten like store**. Notatene (s. 46–47) kaller det **konsentrasjon av avstander** (*concentration of distances*). De **relative** forskjellene forsvinner.

    Tenk deg å skulle finne bestevennen din i en skolegård der alle står nøyaktig like langt fra deg. «Nærmest» betyr ingenting lenger. Både k-means (nærmeste sentroide) og DBSCAN (naboer innenfor $\varepsilon$) bygger på at noen punkter er **nærmere** enn andre. Når alle avstander er omtrent like, kan de ikke lenger skille «samme klynge» fra «annen klynge».

    Figur 13 viser det på en ny måte: vi trekker $500$ tilfeldige punkter i en $d$-dimensjonal kube og sammenligner avstanden til den **nærmeste** og den **fjerneste** naboen fra et punkt.
    """)
    return


@app.function(hide_code=True)
def concentration_figure():
    """Ratio nearest/farthest neighbour distance for 500 uniform points in [0,1]^d, averaged over 20 query points."""
    rng = np.random.default_rng(0)
    dims = [1, 2, 3, 5, 10, 20, 50, 100, 200, 500, 1000]
    ratios = []
    for d in dims:
        X = rng.uniform(size=(500, d))
        r = []
        for q in range(20):
            dist = np.linalg.norm(X - X[q], axis=1)
            dist = np.delete(dist, q)
            r.append(dist.min() / dist.max())
        ratios.append(np.mean(r))
    fig = Figure(figsize=(8.5, 3.6), layout="constrained")
    ax = fig.subplots()
    ax.plot(dims, ratios, "o-", color=COLORS[0])
    ax.axhline(1, color=INK_MUTED, ls="--", lw=1.2)
    ax.text(1.1, 0.95, "1 = nærmeste er like langt unna som fjerneste", color=INK_MUTED, fontsize=9, va="top")
    for d, r in zip(dims, ratios):
        if d in (2, 10, 100, 1000):
            ax.annotate(f"{r:.2f}".replace(".", ","), (d, r), xytext=(-5, 9), textcoords="offset points", fontsize=9.5, ha="right")
    ax.set_xscale("log")
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("antall dimensjoner $d$ (log-skala)")
    ax.set_ylabel("nærmeste / fjerneste avstand")
    ax.set_title("Avstandene konsentrerer seg når d vokser")
    return fig


@app.cell(hide_code=True)
def _():
    mo.vstack([
        concentration_figure(),
        mo.md(r"""
    *Figur 13.* Forholdet mellom avstanden til nærmeste og fjerneste nabo (snitt over $20$ startpunkter, $500$ tilfeldige punkter). I $2$ dimensjoner er forholdet rundt $0{,}02$: nærmeste nabo er omtrent **50 ganger** nærmere enn fjerneste. I $1000$ dimensjoner er forholdet rundt $0{,}9$: den nærmeste naboen er nesten like langt unna som den fjerneste. Da finnes det ikke lenger noen «nære» punkter å bygge klynger av.
    """),
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    To ting du må huske (notatene s. 46–47):

    - **Flere datapunkter hjelper ikke.** Problemet ligger i hvordan avstander oppfører seg i et rom med mange dimensjoner, ikke i hvor mye data vi har.
    - **Løsningen er dimensjonsreduksjon**: gå ned til færre dimensjoner som beholder strukturen i dataene, med PCA eller t-SNE (`09_pca_og_tsne.py`), og klyng **deretter**.

    **Fra prosjekt 3.** Du fikk $4000$ bilder med $16\,384$ piksler hver. Både k-means og DBSCAN **feilet på de rå pikslene**, nettopp av denne grunnen (og fordi bildene var rotert). Etter at du laget rotasjonsfrie features, fant begge de fire stedene, og PCA av de nye featurene viste deg fire tydelige grupper. Mer om det i del 8.7.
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
            "Samle mange flere datapunkter": r"Det er den vanlige misforståelsen. Konsentrasjon av avstander er en egenskap ved rommet, ikke ved datamengden (notatene s. 46).",
            "Redusere antall dimensjoner, for eksempel med PCA, før vi klynger": r"Riktig. I færre dimensjoner får avstandene igjen mening (09).",
            "Bytte fra k-means til DBSCAN": r"DBSCAN bygger også på avstand ($\varepsilon$), så den har det samme problemet.",
            "Bruke kvadrert avstand i stedet for vanlig avstand": r"Kvadrering endrer ikke rekkefølgen, så «nærmest» blir like meningsløst.",
        },
        correct="Redusere antall dimensjoner, for eksempel med PCA, før vi klynger",
    )
    quiz_7_2 = mc_quiz(
        {
            "k-means, fordi den er raskest": r"Rask, ja, men den trenger $k$, og den vil putte utliggerne inn i klyngene.",
            "DBSCAN, fordi den ikke trenger antall klynger og kan merke utliggere som støy": r"Riktig. Begge kravene peker mot DBSCAN, og $n=2000$ er lite nok til at farten ikke er et problem.",
            "k-means med k = 1, fordi alt da er én klynge": r"Da har du ingen grupper, og ingen utliggere blir funnet.",
            "Ingen av dem, fordi klynging krever labels": r"Klynging er uveiledet: den trenger nettopp **ikke** labels.",
        },
        correct="DBSCAN, fordi den ikke trenger antall klynger og kan merke utliggere som støy",
    )
    quiz_7_3 = mc_quiz(
        {
            "DBSCAN har ingen predict/transform; den må kjøres på nytt på alle dataene": r"Riktig. DBSCAN er ikke-parametrisk og lager ingen funksjon for nye punkter (notatene s. 55). k-means kan bruke `predict`.",
            "DBSCAN gir alltid nye punkter label −1": r"Det finnes ikke noe steg som gir nye punkter label i det hele tatt. Du må kjøre algoritmen på nytt.",
            "DBSCAN bruker sentroidene fra treningen og tildeler nærmeste": r"Det er k-means. DBSCAN har ingen sentroider.",
            "DBSCAN kan bare brukes på data med to features": r"DBSCAN virker i alle dimensjoner (men blir svak i svært mange, del 7.2).",
        },
        correct="DBSCAN har ingen predict/transform; den må kjøres på nytt på alle dataene",
    )
    return quiz_7_1, quiz_7_2, quiz_7_3


@app.cell(hide_code=True)
def _(quiz_7_1):
    quiz_block(r"**Spørsmål 7.1.** Klyngingen din virker dårlig på et datasett med $5000$ features. Hva hjelper mot konsentrasjon av avstander?", quiz_7_1)
    return


@app.cell(hide_code=True)
def _(quiz_7_2):
    quiz_block(r"**Spørsmål 7.2.** Du har $2000$ punkter i 2D. Du vet ikke hvor mange grupper det er, og du mistenker at noen punkter er målefeil som ikke hører til noen gruppe. Hvilken metode passer best?", quiz_7_2)
    return


@app.cell(hide_code=True)
def _(quiz_7_3):
    quiz_block(r"**Spørsmål 7.3.** Du har klynget $10\,000$ kunder med DBSCAN. I morgen kommer $50$ nye kunder. Hva er riktig?", quiz_7_3)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 8. Anomalideteksjon: finn det som ikke passer inn

    ### 8.1 Hva og hvorfor?

    En vekter på et kjøpesenter vet hvordan vanlige kunder oppfører seg. Hun vet ikke nøyaktig hvordan en tyv ser ut, men hun legger merke til den som **oppfører seg annerledes enn alle de andre**. Det er **anomalideteksjon** (*anomaly detection* eller *outlier detection*): å finne datapunktene som ikke ligner majoriteten (notatene s. 54).

    Typiske bruksområder: kredittkortsvindel, hvitvasking og dataangrep på servere. Felles for dem: vi har **mange** eksempler på normale data, men **få eller ingen** eksempler på avvik, og vi vet ikke hvordan neste avvik vil se ut. Notatene kaller det et klassifiseringsproblem **uten labels** og med **ekstrem skjevfordeling** mellom klassene (husk ubalanserte data fra 03, del 7). Derfor behandles det oftest som **uveiledet** læring.

    Kurset ser på tre metoder. To av dem kjenner du allerede.

    ### 8.2 Metode 1: k-means og en persentil-terskel

    **Idé:** normale punkter ligger nær en sentroide. Et punkt som ligger **langt fra alle sentroidene**, er mistenkelig (notatene s. 54).

    1. Tilpass k-means på treningsdataene, med en passende $k$.
    2. Regn ut avstanden fra hvert testpunkt til **nærmeste** sentroide.
    3. Velg en **terskel**, for eksempel den **95. persentilen** av avstandene: verdien som 95 % av avstandene er mindre enn eller lik (se 00, del 5.3).
    4. Punkter med avstand **større enn terskelen** flagges som anomalier.

    I kode (fra notatene):

    ```python
    distances = kmeans.transform(X_test).min(axis=1)   # avstand til hver sentroide, behold den minste
    threshold = np.percentile(distances, 95)           # 95. persentil
    outliers = distances > threshold                   # True = anomali
    ```

    `kmeans.transform(X)` gir en tabell med én rad per punkt og én kolonne per sentroide: avstanden fra punktet til hver sentroide. `.min(axis=1)` tar den minste i hver rad, altså avstanden til **nærmeste** sentroide.

    **Lite eksempel.** Ti testpunkter har disse avstandene til nærmeste sentroide: $0{,}4;\ 0{,}7;\ 0{,}5;\ 2{,}9;\ 0{,}6;\ 0{,}8;\ 0{,}3;\ 1{,}1;\ 0{,}9;\ 0{,}5$. Med terskel $1{,}5$ blir bare punktet med avstand $2{,}9$ flagget.

    **Viktig egenskap:** en persentil-terskel flagger **alltid omtrent samme andel**. Den 95. persentilen flagger omtrent $5\,\%$ av punktene, enten det finnes $5\,\%$ ekte avvik, $0{,}5\,\%$ eller ingen i det hele tatt. Notatene sier det rett ut: det finnes ingen terskel som fungerer generelt, og du må ofte justere den.

    ### 8.3 Metode 2: DBSCAN og label $-1$

    DBSCAN finner utliggere **som en del av klyngingen**: støypunktene får label $-1$ (notatene s. 55). Vi trenger ingen egen terskel:

    ```python
    outliers = dbscan.labels_ == -1
    ```

    Men husk fra del 7.1: DBSCAN har ingen `transform` for nye data. Vi kan ikke trene på ett datasett og teste på et annet, men må kjøre på **alle** dataene samtidig. Og vi må velge $\varepsilon$ og `min_samples`.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 8.4 Metode 3: Isolation Forest

    **Metafor: «Gjett hvem».** I spillet gjetter du en person ved å stille spørsmål som deler gruppen. Er personen helt spesiell (den eneste med hatt), trenger du **ett** spørsmål. Er personen helt vanlig, trenger du **mange** spørsmål før hen står alene. Isolation Forest stiller **tilfeldige** spørsmål og teller **hvor mange som trengs for å isolere hvert punkt**.

    **Et isolasjonstre** (*isolation tree*, iTree) bygges slik (notatene s. 55):

    1. Velg en **tilfeldig feature** og en **tilfeldig splittverdi** mellom minste og største verdi i noden.
    2. Del dataene i to. Gjenta i hver del.
    3. Fortsett til **hvert punkt står alene** i sin egen løvnode.

    Antall splitter fra **roten** ned til punktets løvnode kalles **stilengden** (*path length*). Anomalier er **få og annerledes**. De ligger alene i tomme områder, så en tilfeldig strek isolerer dem raskt. De havner **nær roten**, med **kort sti**. Normale punkter ligger i tette klumper, og det trengs mange streker før de står alene.

    **En skog** (*forest*): ett tre er veldig tilfeldig. Derfor bygges **mange** trær, hvert på et tilfeldig utvalg av treningsdataene (trukket uten tilbakelegging), og stilengdene **kombineres** (gjennomsnitt). Kort gjennomsnittlig sti gir **høy anomali-score**.

    Du kjenner trær fra 06, men legg merke til forskjellen: et beslutningstre velger den **beste** splitten med Gini og trenger **labels**. Et isolasjonstre velger splitten **tilfeldig** og trenger **ingen labels**. Ideen «mange tilfeldige trær er mer robuste enn ett» er den samme som i random forest (06, del 9).
    """)
    return


@app.function(hide_code=True)
def isolation_data(seed=2):
    """One blob of 120 points plus a single anomaly at (3.2, 3.0)."""
    rng = np.random.default_rng(seed)
    return np.vstack([rng.normal([0.0, 0.0], 0.7, (120, 2)), [[3.2, 3.0]]])


@app.function(hide_code=True)
def isolation_path(X, i, rng, box=None, max_depth=100):
    """Grow one random isolation-tree branch until point i is alone.
    Returns (path length, list of (feature, value, box)) where box is the region being split."""
    idx = np.arange(len(X))
    box = [list(b) for b in (box if box is not None else [[X[:, 0].min(), X[:, 0].max()], [X[:, 1].min(), X[:, 1].max()]])]
    splits = []
    while len(idx) > 1 and len(splits) < max_depth:
        f = int(rng.integers(X.shape[1]))
        lo, hi = X[idx, f].min(), X[idx, f].max()
        if lo == hi:
            break
        t = rng.uniform(lo, hi)
        splits.append((f, t, [list(b) for b in box]))
        if X[i, f] < t:
            idx = idx[X[idx, f] < t]
            box[f][1] = t
        else:
            idx = idx[X[idx, f] >= t]
            box[f][0] = t
    return len(splits), splits


@app.function(hide_code=True)
def isolation_figure():
    """(a) splits isolating the anomaly, (b) splits isolating a normal point, (c) path lengths over 300 random trees."""
    X = isolation_data()
    i_anom = len(X) - 1
    i_norm = int(np.argmin(np.linalg.norm(X[:-1] - X[:-1].mean(0), axis=1)))
    lim = [[-2.6, 4.0], [-2.6, 3.8]]
    fig = Figure(figsize=(11.5, 4.0), layout="constrained")
    axes = fig.subplots(1, 3, width_ratios=[1, 1, 1.15])
    for ax, i, name, seed in [(axes[0], i_anom, "anomalien", 11), (axes[1], i_norm, "et normalt punkt", 11)]:
        h, splits = isolation_path(X, i, np.random.default_rng(seed), box=lim)
        for f, t, box in splits:
            if f == 0:
                ax.plot([t, t], box[1], color=COLORS[0], lw=1.0, alpha=0.8)
            else:
                ax.plot(box[0], [t, t], color=COLORS[0], lw=1.0, alpha=0.8)
        ax.scatter(*X.T, s=14, color="#a8a79f", edgecolors="none", zorder=3)
        ax.scatter(*X[i], s=120, color=COLORS[7], edgecolors="#0b0b0b", linewidths=1.2, zorder=4)
        ax.set_xlim(*lim[0])
        ax.set_ylim(*lim[1])
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"Isolere {name}: {h} splitter", fontsize=10.5)
    rng = np.random.default_rng(0)
    h_a = [isolation_path(X, i_anom, rng)[0] for _ in range(300)]
    h_n = [isolation_path(X, i_norm, rng)[0] for _ in range(300)]
    bins = np.arange(0, max(max(h_a), max(h_n)) + 2) - 0.5
    axes[2].hist(h_n, bins=bins, color=COLORS[0], alpha=0.75, label=f"normalt punkt (snitt {np.mean(h_n):.1f})".replace(".", ","))
    axes[2].hist(h_a, bins=bins, color=COLORS[7], alpha=0.75, label=f"anomali (snitt {np.mean(h_a):.1f})".replace(".", ","))
    axes[2].set_xlabel("stilengde (antall splitter)")
    axes[2].set_ylabel("antall trær (av 300)")
    axes[2].set_title("Stilengde over 300 tilfeldige trær", fontsize=10.5)
    axes[2].legend(fontsize=9)
    return fig, float(np.mean(h_a)), float(np.mean(h_n))


@app.cell(hide_code=True)
def _():
    _fig, _ha, _hn = isolation_figure()
    mo.vstack([
        _fig,
        mo.md(rf"""
    *Figur 14.* (a) og (b): tilfeldige splitter (blå streker) i ett isolasjonstre, til det røde punktet står alene i sin egen boks. Anomalien oppe til høyre isoleres med få streker; det normale punktet midt i klumpen trenger mange. (c): stilengden over $300$ tilfeldige trær. Anomalien trenger i snitt ${tex(_ha, 1)}$ splitter, det normale punktet ${tex(_hn, 1)}$. Det er denne forskjellen Isolation Forest bruker.
    """),
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    I kode (fra notatene s. 55):

    ```python
    iso_forest = IsolationForest(n_estimators=100, contamination=0.05)
    iso_forest.fit(X_train)
    outliers = iso_forest.predict(X_test) == -1      # -1 = anomali, 1 = normal
    ```

    - `n_estimators=100`: antall isolasjonstrær i skogen.
    - `contamination=0.05`: hvor stor **andel** av dataene vi **tror** er anomalier (her $5\,\%$). Den bestemmer terskelen, omtrent som persentilen i k-means-metoden.
    - `predict` gir $-1$ for anomalier og $1$ for normale punkter, samme tegn som støy i DBSCAN.

    Notatene oppsummerer: anomalier er punkter med **kort gjennomsnittlig avstand fra rotnoden**, altså punkter som er **lettere å isolere** enn resten.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.accordion({
        "Fordypning: selve scoreformelen (ikke i notatene, ikke pensum)": mo.md(r"""
    Den opprinnelige artikkelen definerer anomali-scoren

    $$s(\mathbf x)=2^{-\,\mathbb E[h(\mathbf x)]\,/\,c(n)},$$

    der $\mathbb E[h(\mathbf x)]$ er gjennomsnittlig stilengde over trærne, og $c(n)$ er den typiske stilengden i et tilfeldig tre med $n$ punkter (bare en normalisering). Kort sti gir eksponent nær $0$ og $s$ nær $1$: **anomali**. Lang sti gir $s$ godt under $0{,}5$: **normal**. Du trenger bare å kunne ideen: **kortere sti, høyere score**.
    """)
    })
    return


@app.cell(hide_code=True)
def _():
    exam_trap(r"""
    *(Eksamen 2024, oppgave 23, og 2025, oppgave 7.4)* Isolation Forest **isolerer datapunkter ved å dele opp dataene gjennom beslutningstrær**. Det er **ikke** dimensjonsreduksjon, **ikke** lineære modeller, og **ikke** vanlig klassifisering med flere trær (det er random forest, som trenger labels). Anomalier får **høyere** score fordi de **isoleres tidligere** i oppdelingen og får **kortere stier**. Fellen i 2025 er «anomalier krever **dypere** trær»: det er motsatt. (Alternativet om at anomalier ligger i områder med **lav tetthet** ble også godkjent ved sensur.)
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 8.5 Alle tre metodene på de samme dataene

    Her er $306$ punkter: tre klumper med $100$ normale punkter hver, og $6$ anomalier vi har plantet selv. Fordi vi vet hvilke som er anomalier, kan vi sjekke metodene. (For enkelhets skyld tilpasser og tester vi på de samme dataene. Notatene trener k-means og Isolation Forest på `X_train` og tester på `X_test`.) Koden er nesten ordrett fra notatene:
    """)
    return


@app.function(hide_code=True)
def anomaly_data(seed=7):
    """Three blobs of 100 normal points and 6 planted anomalies (the last six rows). Returns X and a bool mask of true anomalies."""
    rng = np.random.default_rng(seed)
    centers = np.array([[0.0, 0.0], [4.0, 0.5], [2.0, 3.5]])
    planted = np.array([[6.5, 4.5], [-2.5, 3.8], [2.0, -2.8], [6.8, -2.0], [-2.8, -1.5], [2.0, 1.3]])
    X = np.vstack([rng.normal(c, 0.6, (100, 2)) for c in centers] + [planted])
    return X, np.r_[np.zeros(300, dtype=bool), np.ones(6, dtype=bool)]


@app.cell
def _(KMeans):
    from sklearn.cluster import DBSCAN
    from sklearn.ensemble import IsolationForest

    X_anom, is_anomaly = anomaly_data()

    # 1) k-means: avstand til nærmeste sentroide, terskel = 95. persentil
    kmeans_an = KMeans(n_clusters=3, n_init=10, random_state=0).fit(X_anom)
    distances = kmeans_an.transform(X_anom).min(axis=1)
    threshold = np.percentile(distances, 95)
    outliers_km = distances > threshold

    # 2) DBSCAN: støypunktene har label -1
    dbscan_an = DBSCAN(eps=0.6, min_samples=5).fit(X_anom)
    outliers_db = dbscan_an.labels_ == -1

    # 3) Isolation Forest: predict gir -1 for anomalier
    iso_forest = IsolationForest(n_estimators=100, contamination=0.05, random_state=0).fit(X_anom)
    outliers_if = iso_forest.predict(X_anom) == -1
    return X_anom, is_anomaly, outliers_db, outliers_if, outliers_km


@app.function(hide_code=True)
def anomaly_figure(X, truth, results):
    """One panel per method: caught anomalies, false positives and missed anomalies marked."""
    fig = Figure(figsize=(11.5, 4.1), layout="constrained")
    axes = fig.subplots(1, 3, sharex=True, sharey=True)
    for ax, (name, flag) in zip(axes, results.items()):
        tp, fp, fn = flag & truth, flag & ~truth, ~flag & truth
        ok = ~flag & ~truth
        ax.scatter(*X[ok].T, s=12, color="#c3c2b7", edgecolors="none", label="normal, ikke flagget")
        ax.scatter(*X[fp].T, s=46, facecolors="none", edgecolors=COLORS[1], linewidths=1.5, label="falsk positiv (normal, flagget)")
        ax.scatter(*X[tp].T, s=70, color=COLORS[7], edgecolors="#0b0b0b", linewidths=0.8, label="anomali funnet")
        ax.scatter(*X[fn].T, s=80, marker="s", facecolors="none", edgecolors="#0b0b0b", linewidths=1.5, label="anomali oversett")
        ax.set_title(f"{name}\nflagget {flag.sum()}: {tp.sum()} av {truth.sum()} anomalier, {fp.sum()} falske positive", fontsize=10)
        ax.set_aspect("equal")
        ax.set_xlabel("$x_1$")
    axes[0].set_ylabel("$x_2$")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=4, fontsize=9)
    return fig


@app.cell(hide_code=True)
def _(X_anom, is_anomaly, outliers_db, outliers_if, outliers_km):
    _res = {"k-means + 95. persentil": outliers_km, "DBSCAN (ε = 0,6): label −1": outliers_db, "Isolation Forest (contamination = 0,05)": outliers_if}
    _rows = "\n".join(
        f"| {n} | {int(f.sum())} | {int((f & is_anomaly).sum())} av {int(is_anomaly.sum())} | {int((f & ~is_anomaly).sum())} |"
        for n, f in _res.items()
    )
    mo.vstack([
        anomaly_figure(X_anom, is_anomaly, _res),
        mo.md(r"""
    *Figur 15.* De tre metodene på samme data. Røde punkter er anomalier som ble funnet, oransje ringer er **falske positive** (normale punkter som ble flagget), og svarte firkanter er anomalier som ble oversett. Anomalien midt mellom de tre klumpene er vanskeligst, fordi den ikke ligger langt fra alt. Her overså Isolation Forest den.

    | Metode | Flagget | Ekte anomalier funnet | Falske positive |
    |---|---|---|---|
    """ + _rows + r"""

    k-means med 95. persentil flagger $5\,\%$ av $306\approx16$ punkter, men det finnes bare $6$ anomalier. Da **må** minst $10$ av de flaggede være normale. `contamination=0.05` gjør det samme for Isolation Forest. DBSCAN har ingen fast andel; den flagger det som ligger i tynne områder.
    """),
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 8.6 Hva betyr «mange falske positive»?

    I anomalideteksjon er **positiv** = «modellen sier anomali» (som i 03, del 2, der positiv = «testen sier syk»).

    - **Falsk positiv** (FP): modellen sier anomali, men punktet er **normalt**. Falsk alarm.
    - **Falsk negativ** (FN): modellen sier normal, men punktet er en **anomali**. Oversett avvik.

    «Mange falske positive» betyr altså at **modellen identifiserer mange normale datapunkter som anomalier**. Røykvarsleren som piper hver gang du steker egg. I figur 15 er det de oransje ringene. Typisk årsak: terskelen er for lav (for eksempel 80. persentil i stedet for 99.), eller `contamination` er satt høyere enn den ekte andelen avvik. Hever du terskelen, får du færre falske positive, men risikerer flere falske negative. Det er den samme avveiningen som med klassifiseringsterskelen i 03 (del 4).

    ### 8.7 Fra prosjekt 3

    I prosjekt 3 (Problem 2) hadde du $4000$ kartbilder av fire steder i Trondheim, med stokkede piksler og tilfeldig rotasjon, og noen bilder som «ikke hørte hjemme». Det du gjorde, er hele denne notatboken i praksis:

    - På **rå piksler** ($16\,384$ features) feilet både k-means og DBSCAN: konsentrasjon av avstander og rotasjon (del 7.2).
    - På **rotasjonsfrie features** viste **PCA** fire grupper og tre enkeltpunkter.
    - `DBSCAN(eps=50, min_samples=5)` fant **4 klynger** og merket **3 anomalier som støy** (label $-1$). Resultatet var stabilt for $\varepsilon$ fra omtrent $30$ til $80$.
    - `KMeans` med $k=4$ fant de **samme fire gruppene**, men den måtte få $k$ oppgitt og **kunne ikke** merke utliggerne. De tre falske bildene havnet i en vanlig klynge.

    Det er hele forskjellen fra tabellen i del 7.1, på ekte data.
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
    calc_8_1 = mo.ui.number(label="Falske positive =")
    quiz_8_2 = mc_quiz(
        {
            "Fordi de ligger alene i tomme områder, så tilfeldige splitter isolerer dem etter få steg": r"Riktig. Få og annerledes → isoleres tidlig → kort sti fra roten → høy score.",
            "Fordi trærne trenes med labels som sier hvilke punkter som er anomalier": r"Isolation Forest er **uveiledet**. Splittene er tilfeldige, og ingen labels brukes.",
            "Fordi de ligger langt fra sentroidene som trærne regner ut": r"Trærne har ingen sentroider. Det er k-means-metoden som bruker avstand til sentroide.",
            "Fordi de krever dypere trær for å bli skilt fra resten": r"Motsatt. Anomalier trenger **færre** splitter, så stien er **kortere**.",
        },
        correct="Fordi de ligger alene i tomme områder, så tilfeldige splitter isolerer dem etter få steg",
    )
    quiz_8_3 = mc_quiz(
        {
            "Det gir en tabell med avstanden fra hvert punkt til hver sentroide, og min(axis=1) velger avstanden til nærmeste sentroide": r"Riktig. Én rad per punkt, én kolonne per sentroide. `axis=1` betyr «langs radene», altså minste verdi per punkt.",
            "Det skalerer dataene til verdier mellom 0 og 1": r"Det er `MinMaxScaler.transform` (01). `KMeans.transform` gir avstander til sentroidene.",
            "Det gir klyngen hvert punkt tilhører": r"Det er `kmeans.predict(X_test)` (eller `labels_` for treningsdataene).",
            "Det gir den minste sentroiden": r"`min(axis=1)` tar minimum **per rad** (per punkt), ikke over sentroidene som objekter.",
        },
        correct="Det gir en tabell med avstanden fra hvert punkt til hver sentroide, og min(axis=1) velger avstanden til nærmeste sentroide",
    )
    return calc_8_1, quiz_8_2, quiz_8_3


@app.cell(hide_code=True)
def _(calc_8_1):
    calc_block(
        r"""**Spørsmål 8.1.** En bank har $1000$ transaksjoner. Bare $8$ av dem er svindel. Banken bruker k-means med den **95. persentilen** av avstandene som terskel, og alle de $8$ svindeltransaksjonene blir flagget. Hvor mange **falske positive** gir modellen?""",
        calc_8_1, 42, 0.01,
        r"""
    Den 95. persentilen flagger de $5\,\%$ største avstandene: $0{,}05\cdot1000=50$ transaksjoner.

    Av disse er $8$ ekte svindel (sanne positive). Resten er normale transaksjoner som ble flagget:

    $$\text{FP}=50-8=42 .$$

    Over fem av seks alarmer er falske. Persentil-terskelen flagger alltid samme andel, uansett hvor mange ekte avvik det finnes. Her burde banken heve terskelen (for eksempel til 99. persentil, som flagger $10$).
    """,
        hint="Hvor mange flagger den 95. persentilen totalt? Trekk fra de ekte svindeltilfellene.",
    )
    return


@app.cell(hide_code=True)
def _(quiz_8_2):
    quiz_block(r"**Spørsmål 8.2.** Hvorfor får anomalier kort stilengde i et isolasjonstre?", quiz_8_2)
    return


@app.cell(hide_code=True)
def _(quiz_8_3):
    quiz_block(r"**Spørsmål 8.3.** Hva gjør linjen `distances = kmeans.transform(X_test).min(axis=1)`?", quiz_8_3)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Eksamenstrening

    Her er **alle** eksamensspørsmålene om klynging og anomalideteksjon fra 2024 og 2025, med de ekte svaralternativene, og nye spørsmål i samme stil, også regneoppgaver. Svar som på eksamen: les alle alternativene før du velger, og se etter ord som «alltid», «garanterer» og «kun».

    **Strategitips** (Emnekart §17): i 2025 ga riktig svar $+2{,}5$ og feil svar $-0{,}83$. Blind gjetting lønner seg ikke i snitt, men kan du stryke ett alternativ med sikkerhet, lønner det seg å svare. På dette temaet kan du nesten alltid stryke noe: alternativer som blander k-means-ord (sentroide, $k$, Voronoi) inn i DBSCAN-spørsmål, eller omvendt, er nesten alltid feil.
    """)
    return


@app.cell(hide_code=True)
def _():
    exam_1 = mc_quiz(
        {
            "Modellen identifiserer mange normale datapunkter som anomalier.": r"Riktig. Positiv = «anomali». En falsk positiv er et normalt punkt som feilaktig flagges (del 8.6).",
            "Modellen har høy accuracy, men lav recall.": r"Lav recall betyr mange **falske negative** (oversette anomalier). Mange falske positive senker **precision**, ikke recall (03, del 3).",
            "Modellen er trent på for få anomalier.": r"Det beskriver ikke hva en falsk positiv **er**. Anomalideteksjon trenes ofte helt uten anomalier, og det er helt vanlig.",
            "Modellen klarer ikke å identifisere alle anomaliene.": r"Det er **falske negative**: anomalier som blir oversett. Byttet om.",
        },
        correct="Modellen identifiserer mange normale datapunkter som anomalier.",
    )
    exam_2 = mc_quiz(
        {
            "Sentroidebasert": r"Riktig. k-means starter med sentroider, tildeler punktene til nærmeste og justerer til konvergens (del 1.3).",
            "Tetthetsbasert": r"Det er DBSCAN. k-means ser ikke på tetthet, bare avstand til sentroider.",
            "Hierarkibasert": r"Hierarkisk klynging slår sammen klynger trinn for trinn. k-means har en fast $k$ fra start.",
            "Fordelingsbasert": r"Fordelingsbasert klynging antar en sannsynlighetsfordeling (ofte Gauss) per klynge. k-means bruker bare avstand.",
        },
        correct="Sentroidebasert",
    )
    exam_3 = mc_quiz(
        {
            "Tetthetsbasert": r"Riktig. DBSCAN = *Density-Based* Spatial Clustering of Applications with Noise (del 6).",
            "Sentroidebasert": r"DBSCAN har ingen sentroider. Det er k-means.",
            "Hierarkibasert": r"DBSCAN bygger ikke et hierarki. Den sprer klynger fra kjernepunkter.",
            "Fordelingsbasert": r"DBSCAN antar ingen sannsynlighetsfordeling. Den teller naboer innenfor $\varepsilon$.",
        },
        correct="Tetthetsbasert",
    )
    exam_4 = mc_quiz(
        {
            "Klassifisering av data gjennom flere beslutningstrær.": r"Det er **random forest** (06), som trenger labels. Isolation Forest er uveiledet og klassifiserer ikke.",
            "Å bygge lineære modeller for å separere normale data fra anomalier.": r"Isolation Forest bruker **trær** med tilfeldige splitter, ingen lineære modeller.",
            "Dimensjonsreduksjon for identifisering av outliers.": r"Dimensjonsreduksjon er PCA og t-SNE (09). Isolation Forest beholder alle features.",
            "Å isolere datapunkter ved å dele opp dataene gjennom beslutningstrær.": r"Riktig. Tilfeldige splitter til hvert punkt står alene; kort sti = anomali (del 8.4).",
        },
        correct="Å isolere datapunkter ved å dele opp dataene gjennom beslutningstrær.",
    )
    return exam_1, exam_2, exam_3, exam_4


@app.cell(hide_code=True)
def _(exam_1):
    quiz_block(r"**E1.** *(Eksamen 2024, oppgave 21)* Hva betyr det hvis en modell for anomalideteksjon gir mange falske positive?", exam_1)
    return


@app.cell(hide_code=True)
def _(exam_2):
    quiz_block(r"**E2.** *(Eksamen 2024, oppgave 22, del 1)* Hvilken kategori tilhører k-means?", exam_2)
    return


@app.cell(hide_code=True)
def _(exam_3):
    quiz_block(r"**E3.** *(Eksamen 2024, oppgave 22, del 2)* Hvilken kategori tilhører DBSCAN?", exam_3)
    return


@app.cell(hide_code=True)
def _(exam_4):
    quiz_block(r"**E4.** *(Eksamen 2024, oppgave 23)* Hva brukes Isolation Forest til i konteksten av anomalideteksjon?", exam_4)
    return


@app.cell(hide_code=True)
def _():
    exam_5 = mc_quiz(
        {
            "Den kan bruke ulike hyperparametre i ulike klynger.": r"Nei, $\varepsilon$ og `min_samples` er **globale**. Det er nettopp en svakhet når tettheten varierer (del 6.7).",
            "Hvorvidt et punkt identifiseres som kjernepunkt er ikke sensitivt for valg av epsilon.": r"Kjernepunkt = minst `min_samples` naboer **innenfor $\varepsilon$**. Endrer du $\varepsilon$, endres hvem som er kjernepunkt.",
            "Den identifiserer outliers og prøver ikke å putte disse i klynger.": r"Riktig. Støy får label $-1$ og trekker ikke klyngene skjeve, slik utliggere gjør med k-means-sentroider (notatene s. 45).",
            "Hyperparameteren som angir antall klynger er valgfri.": r"DBSCAN **har ingen** slik hyperparameter. Antall klynger er et resultat. «Valgfri» er en felle.",
        },
        correct="Den identifiserer outliers og prøver ikke å putte disse i klynger.",
    )
    exam_6 = mc_quiz(
        {
            "Når vi ikke har en god hypotese om hvor mange klynger som finnes.": r"k-means **krever** $k$. Uten en idé om $k$ passer DBSCAN bedre.",
            "Når features har ulike størrelsesordener.": r"Ulike skalaer gjør euklidsk avstand skjev. Det er et argument for å **skalere** først, ikke for å velge k-means.",
            "Når klyngene ikke er lineært separerbart.": r"k-means lager rette grenser mellom sentroider, så den er **dårlig** her (måner og ringer i figur 8).",
            "Når avstanden innad i klyngen er mindre enn avstandene mellom klyngene.": r"Riktig. Da er klyngene kompakte og adskilte, slik k-means antar (notatene s. 44–45).",
        },
        correct="Når avstanden innad i klyngen er mindre enn avstandene mellom klyngene.",
    )
    return exam_5, exam_6


@app.cell(hide_code=True)
def _(exam_5):
    quiz_block(r"**E5.** *(Eksamen 2024, oppgave 27)* Hvilken av disse egenskapene gjør DBSCAN særlig robust?", exam_5)
    return


@app.cell(hide_code=True)
def _(exam_6):
    quiz_block(r"**E6.** *(Eksamen 2024, oppgave 29)* Når bør vi bruke k-means?", exam_6)
    return


@app.function(hide_code=True)
def smiley_exam_figure():
    """Recreation of the exam 2024 task 30 figure: clusters in colour, noise as white circles (no answer in the title)."""
    X = make_smiley()
    labels, _ = dbscan_parts(X, 0.065, 5)
    fig = Figure(figsize=(6.2, 6.0), layout="constrained")
    ax = fig.subplots()
    noise = labels == -1
    for l in range(labels.max() + 1):
        m = labels == l
        ax.scatter(*X[m].T, s=170, color=COLORS[l % len(COLORS)], alpha=0.22, edgecolors="none", zorder=1)
        ax.scatter(*X[m].T, s=22, color=COLORS[l % len(COLORS)], edgecolors="#0b0b0b", linewidths=0.6, zorder=3)
    ax.scatter(*X[noise].T, s=22, color="white", edgecolors="#0b0b0b", linewidths=0.8, zorder=3)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("Resultatet av en DBSCAN-modell")
    return fig


@app.cell(hide_code=True)
def _():
    exam_7 = mc_quiz(
        {
            "For lav verdi av epsilon.": r"Riktig. Mange små, oppstykkede klynger og mange hvite støypunkter: armen er for kort, så kjeden av steg $\le\varepsilon$ brytes ved hvert lille hull (figur 11 a).",
            "For lav verdi av min_points.": r"For lav `min_samples` gjør nesten alle punkter til kjernepunkter. Da får du **lite** støy og sammenslåtte klynger, ikke dette bildet.",
            "For høy verdi av min_points.": r"Den lure. For høy `min_samples` gir også mye støy, men da forsvinner tynne områder og du får **få** klynger (figur 11 c). Her er ringen hakket opp i **mange** små biter, og det er signaturen til for lav $\varepsilon$.",
            "For høy verdi av epsilon.": r"For høy $\varepsilon$ slår klynger **sammen** og gir nesten ingen støy (figur 11 b). Her ser vi det motsatte.",
        },
        correct="For lav verdi av epsilon.",
    )
    return (exam_7,)


@app.cell(hide_code=True)
def _(exam_7):
    mo.vstack([
        mo.md(r"**E7.** *(Eksamen 2024, oppgave 30, figuren gjenskapt)* Se på figuren under. Dette er resultatet av en DBSCAN-modell med dårlig valg av parameter. Fargene er klynger, og hvite punkter er støy. Hvilket dårlig parametervalg har skjedd her?"),
        smiley_exam_figure(),
        exam_7,
        quiz_feedback(exam_7),
    ])
    return


@app.cell(hide_code=True)
def _():
    exam_8 = mc_quiz(
        {
            "Den gjennomsnittlige avstanden mellom ulike cluster-sentroider": r"Avstanden **mellom** sentroidene minimeres ikke. Hvis noe, vil vi ha klynger langt fra hverandre.",
            "Summen av kvadrerte avstander mellom hvert punkt og den tildelte sentroiden": r"Riktig. Inertia/SSE. Både tildel- og oppdater-steget senker den (del 2.5).",
            "Silhouette-koeffisienten": r"Silhouette er en **evalueringsmetrikk** vi regner ut etterpå, og den skal være **høy**, ikke lav.",
            "Calinski–Harabasz-scoren": r"Også en evalueringsmetrikk, og høy er bra. k-means bruker den ikke underveis.",
        },
        correct="Summen av kvadrerte avstander mellom hvert punkt og den tildelte sentroiden",
    )
    exam_9 = mc_quiz(
        {
            "Den garanterer lik avstand mellom alle sentroider": r"Ingenting er garantert i en tilfeldig trekning, og lik avstand er ikke målet.",
            "Den velger kun punkter med lav varians": r"Trekningen ser bare på avstand til nærmeste sentroide. Varians er ikke med.",
            "Den foretrekker punkter som ligger nær allerede valgte sentroider": r"Motsatt. Sannsynligheten er proporsjonal med $D^2$, så punkter **langt unna** er mest sannsynlige.",
            "Den sprer sentroidene samtidig som den beholder tilfeldighet, noe som gjør det mer sannsynlig at sentroidene plasseres nær sentrum av de ekte klyngene i stedet for ute ved kantene": r"Riktig. En hel klynge har mange «lodd», en ensom utligger bare ett (del 3.4).",
        },
        correct="Den sprer sentroidene samtidig som den beholder tilfeldighet, noe som gjør det mer sannsynlig at sentroidene plasseres nær sentrum av de ekte klyngene i stedet for ute ved kantene",
    )
    exam_10 = mc_quiz(
        {
            "Det finnes én enkelt metrikk som alltid gir det optimale k, men denne er beregningstung og det er vanskelig å approksimere den": r"Det finnes ingen slik metrikk. Figur 7 viser silhouette og CH som er uenige.",
            "K-means velger automatisk det beste k under trening": r"$k$ er en hyperparameter du velger **før** trening. k-means endrer den aldri.",
            "Ulike metrikker kan foreslå ulike verdier for k": r"Riktig. Silhouette sa $4$ og Calinski–Harabasz sa $5$ i figur 7, og inertia vil alltid ha flere (del 4.4).",
            "Den optimale verdien av k er alltid lik antall klasser i datasettet, men dette tallet er ukjent": r"I uveiledet læring finnes ingen klasser, og klynger trenger ikke svare til klasser. «Alltid» er et faresignal.",
        },
        correct="Ulike metrikker kan foreslå ulike verdier for k",
    )
    return exam_10, exam_8, exam_9


@app.cell(hide_code=True)
def _(exam_8):
    quiz_block(r"**E8.** *(Eksamen 2025, oppgave 6.1)* Hvilken størrelse forsøker k-means å minimere?", exam_8)
    return


@app.cell(hide_code=True)
def _(exam_9):
    quiz_block(r"**E9.** *(Eksamen 2025, oppgave 6.2)* Ved sentroid-initialisering i k-means++ velges neste sentroid ved å sample et datapunkt med sannsynlighet proporsjonal med kvadratet av avstanden til den nærmeste eksisterende sentroiden. Hvorfor er denne strategien å foretrekke fremfor å alltid velge punktet som ligger lengst unna?", exam_9)
    return


@app.cell(hide_code=True)
def _(exam_10):
    quiz_block(r"**E10.** *(Eksamen 2025, oppgave 6.3)* Hvorfor er det vanskelig å velge antall klynger $k$ i K-means?", exam_10)
    return


@app.cell(hide_code=True)
def _():
    exam_11 = mc_quiz_accepted(
        {
            "De har identiske feature-vektorer": r"Ble godkjent ved sensur i 2025: to like punkter har avstand $0\le\varepsilon$. Men det er ikke definisjonen. To like punkter kan godt være støy begge to, og to **ulike** punkter er ofte i samme klynge. Lær kjede-svaret.",
            "De begge ligger langt unna sin nærmeste sentroid": r"DBSCAN har ingen sentroider. «Langt fra sentroide» er k-means-språk, og det beskriver dessuten en **anomali**, ikke klyngetilhørighet.",
            "De befinner seg i samme Voronoi-region fra k-means": r"En Voronoi-region er området nærmest én sentroide, altså en k-means-klynge. Feil algoritme.",
            "Det ene kan nås fra det andre gjennom en kjede av punkter der hvert skritt i kjeden har lengde som ikke overstiger ε": r"Riktig. Kjeden går via kjernepunkter, og hvert steg er høyst $\varepsilon$ (del 6.3).",
        },
        correct="Det ene kan nås fra det andre gjennom en kjede av punkter der hvert skritt i kjeden har lengde som ikke overstiger ε",
        accepted=["De har identiske feature-vektorer"],
    )
    exam_12 = mc_quiz_accepted(
        {
            "Fordi anomalier har en tendens til å bli isolert tidligere i den rekursive oppdelingen, noe som gir kortere sti-lengder": r"Riktig. Det er selve mekanismen: færre splitter → kortere sti → høyere score (del 8.4).",
            "Fordi anomalier krever dypere trær for å separeres på grunn av avstanden fra klynge-sentrene": r"Motsatt: anomalier trenger **grunnere** trær. Og Isolation Forest har ingen klyngesentre.",
            "Fordi anomalier ofte ligger i områder med lav data-tetthet, noe som gjør dem enklere å isolere med få splitt": r"Ble godkjent ved sensur i 2025, og det er en god forklaring på **hvorfor** de isoleres lett. Men fasitsvaret navngir selve mekanismen spørsmålet handler om: tidlig isolering og **kortere stilengde**.",
            "Fordi anomalier generelt har færre naboer, noe som bidrar til kortere isolasjonsstier": r"Ble ikke godkjent. Isolation Forest teller ingen naboer (det er DBSCAN-tankegang). Svaret sier heller ikke noe om **splittene**, som er mekanismen. Velg det alternativet som beskriver hva algoritmen faktisk gjør.",
        },
        correct="Fordi anomalier har en tendens til å bli isolert tidligere i den rekursive oppdelingen, noe som gir kortere sti-lengder",
        accepted=["Fordi anomalier ofte ligger i områder med lav data-tetthet, noe som gjør dem enklere å isolere med få splitt"],
    )
    return exam_11, exam_12


@app.cell(hide_code=True)
def _(exam_11):
    quiz_block_accepted(r"**E11.** *(Eksamen 2025, oppgave 6.4)* Ifølge DBSCAN, tilhører to punkter samme klynge dersom:", exam_11)
    return


@app.cell(hide_code=True)
def _(exam_12):
    quiz_block_accepted(r"**E12.** *(Eksamen 2025, oppgave 7.4)* Isolation Forest tilordner anomali-score basert på antall splitt som trengs for å isolere et punkt i trærne: punkter som isoleres med færre splitt får høyere score. Hvorfor får anomalier typisk høyere anomalipoeng?", exam_12)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### Nye regneoppgaver i eksamensstil

    Eksamen har så langt ikke hatt regneoppgaver om klynging, men det er lett å lage dem, og regningen sikrer at du forstår ideene. Svar med punktum som desimaltegn.
    """)
    return


@app.cell(hide_code=True)
def _():
    exam_13 = mo.ui.number(label="d² =")
    exam_14 = mo.ui.number(label="SSE =")
    exam_15 = mo.ui.number(label="s =")
    exam_16 = mo.ui.number(label="P =")
    exam_17 = mo.ui.number(label="Antall kjernepunkter =")
    exam_18 = mo.ui.number(label="Antall flaggede =")
    return exam_13, exam_14, exam_15, exam_16, exam_17, exam_18


@app.cell(hide_code=True)
def _(exam_13):
    calc_block(
        r"""**E13.** *(Ny)* Et punkt $\mathbf p=(4,2)$ skal tildeles en av tre sentroider: $\boldsymbol\mu_1=(1,1)$, $\boldsymbol\mu_2=(5,5)$ og $\boldsymbol\mu_3=(6,1)$. Hva er den kvadrerte avstanden $d^2$ fra $\mathbf p$ til sentroiden det blir tildelt?""",
        exam_13, 5, 0.01,
        r"""
    | Sentroide | $d^2$ |
    |---|---|
    | $\boldsymbol\mu_1=(1,1)$ | $(4-1)^2+(2-1)^2=9+1=10$ |
    | $\boldsymbol\mu_2=(5,5)$ | $(4-5)^2+(2-5)^2=1+9=10$ |
    | $\boldsymbol\mu_3=(6,1)$ | $(4-6)^2+(2-1)^2=4+1=\mathbf 5$ |

    Minst er $5$, så punktet tildeles $\boldsymbol\mu_3$. Legg merke til at $\boldsymbol\mu_1$ og $\boldsymbol\mu_2$ er like langt unna. Det spiller ingen rolle her, fordi $\boldsymbol\mu_3$ er nærmere enn begge.
    """,
        hint="Regn d² til alle tre og velg den minste.",
    )
    return


@app.cell(hide_code=True)
def _(exam_14):
    calc_block(
        r"""**E14.** *(Ny)* En klynge har punktene $(2,3)$, $(4,7)$, $(6,2)$ og $(8,4)$. Regn ut den nye sentroiden, og deretter klyngens bidrag til inertia (summen av kvadrerte avstander til den nye sentroiden).""",
        exam_14, 34, 0.01,
        r"""
    **Ny sentroide:** $\left(\tfrac{2+4+6+8}{4},\ \tfrac{3+7+2+4}{4}\right)=(5,\ 4)$.

    | Punkt | $d^2$ til $(5,4)$ |
    |---|---|
    | $(2,3)$ | $9+1=10$ |
    | $(4,7)$ | $1+9=10$ |
    | $(6,2)$ | $1+4=5$ |
    | $(8,4)$ | $9+0=9$ |

    **Sum:** $10+10+5+9=34$.
    """,
        hint="Finn gjennomsnittet først, og summer så d² fra hvert punkt.",
    )
    return


@app.cell(hide_code=True)
def _(exam_15):
    calc_block(
        r"""**E15.** *(Ny)* For et punkt er $a=3$ (gjennomsnittlig avstand til de andre punktene i egen klynge) og $b=2$ (gjennomsnittlig avstand til punktene i nærmeste andre klynge). Hva er silhouette-koeffisienten? Svar med tre desimaler.""",
        exam_15, -1 / 3, 0.002,
        r"""
    $$s=\frac{b-a}{\max(a,b)}=\frac{2-3}{\max(3,2)}=\frac{-1}{3}\approx-0{,}333 .$$

    Negativ: punktet ligger nærmere naboklyngen enn sin egen, så det er trolig i **feil klynge**. Pass på å dele på den **største** av $a$ og $b$, her $a=3$.
    """,
        hint="Silhouette kan være negativ. Del på den største av a og b.",
    )
    return


@app.cell(hide_code=True)
def _(exam_16):
    calc_block(
        r"""**E16.** *(Ny)* Du har $k=6$ like store sanne klynger og plasserer $6$ startsentroider tilfeldig. Hva er sannsynligheten for nøyaktig én sentroide i hver klynge? Svar med fire desimaler.""",
        exam_16, 720 / 6**6, 0.0003,
        r"""
    $$\frac{6!}{6^6}=\frac{720}{46\,656}\approx0{,}0154 .$$

    Omtrent $1{,}5\,\%$. Sammenlign med $k=5$ ($0{,}0384$) og $k=10$ ($0{,}00036$): den faller raskt.
    """,
        hint="6! = 720 og 6⁶ = 46 656.",
    )
    return


@app.cell(hide_code=True)
def _(exam_17):
    calc_block(
        r"""**E17.** *(Ny)* Åtte punkter på en tallinje: $1;\ 2;\ 3;\ 3{,}5;\ 6;\ 6{,}8;\ 7{,}5;\ 12$. DBSCAN med $\varepsilon=1{,}2$ og `min_samples` $=3$ (punktet selv teller med). Hvor mange **kjernepunkter** blir det?""",
        exam_17, 3, 0.01,
        r"""
    | Punkt | Innenfor $1{,}2$ (inkl. seg selv) | Antall | Type |
    |---|---|---|---|
    | $1$ | $1;\ 2$ | $2$ | kant |
    | $2$ | $1;\ 2;\ 3$ | $3$ | **kjerne** |
    | $3$ | $2;\ 3;\ 3{,}5$ | $3$ | **kjerne** |
    | $3{,}5$ | $3;\ 3{,}5$ | $2$ | kant |
    | $6$ | $6;\ 6{,}8$ | $2$ | kant |
    | $6{,}8$ | $6;\ 6{,}8;\ 7{,}5$ | $3$ | **kjerne** |
    | $7{,}5$ | $6{,}8;\ 7{,}5$ | $2$ | kant |
    | $12$ | $12$ | $1$ | støy |

    **Tre** kjernepunkter ($2$, $3$ og $6{,}8$). Resultatet blir **to klynger**, $\{1;\ 2;\ 3;\ 3{,}5\}$ og $\{6;\ 6{,}8;\ 7{,}5\}$, og ett støypunkt ($12$). Merk: $2$ og $3{,}5$ er $1{,}5$ fra hverandre, så de er ikke naboer.
    """,
        hint="Tell punktene innenfor 1,2 for hvert punkt, inkludert punktet selv. Kjerne = minst 3.",
    )
    return


@app.cell(hide_code=True)
def _(exam_18):
    calc_block(
        r"""**E18.** *(Ny)* Du har $2000$ testpunkter og bruker k-means til anomalideteksjon med koden `threshold = np.percentile(distances, 99)` og `outliers = distances > threshold`. Omtrent hvor mange punkter flagges?""",
        exam_18, 20, 0.5,
        r"""
    Den 99. persentilen er verdien som $99\,\%$ av avstandene er mindre enn eller lik. Punktene **over** den er de $1\,\%$ største:

    $$0{,}01\cdot2000=20 .$$

    Det blir $20$ uansett hvor mange ekte anomalier det finnes. Er det bare $5$ ekte, gir det minst $15$ falske positive.
    """,
        hint="Hvor stor andel ligger over den 99. persentilen?",
    )
    return


@app.cell(hide_code=True)
def _():
    exam_19 = mc_quiz(
        {
            "At vi forventer at omtrent 5 % av dataene er anomalier, og modellen setter terskelen etter det": r"Riktig. `contamination` er vår gjetning på andelen avvik. Den virker som persentil-terskelen i k-means-metoden (del 8.4).",
            "At 5 % av trærne trenes på anomalier": r"Alle trærne trenes på tilfeldige utvalg av data, uten labels. Ingen trær er «anomali-trær».",
            "At 5 % av featurene fjernes før treningen": r"Isolation Forest fjerner ingen features. `contamination` handler om andelen **punkter**.",
            "At modellen har 5 % feilrate på testdataene": r"Feilraten vet vi ikke uten fasit. `contamination` er en hyperparameter vi selv velger.",
        },
        correct="At vi forventer at omtrent 5 % av dataene er anomalier, og modellen setter terskelen etter det",
    )
    exam_20 = mc_quiz(
        {
            "DBSCAN krever at du oppgir antall klynger, mens k-means finner det selv": r"Byttet om. k-means krever $k$; DBSCAN finner antall klynger som et resultat.",
            "k-means gir alle punkter en klynge, mens DBSCAN kan la punkter stå utenfor alle klynger (label −1)": r"Riktig. Derfor kan DBSCAN brukes direkte til anomalideteksjon, mens k-means trenger en egen terskel.",
            "k-means er tetthetsbasert, og DBSCAN er sentroidebasert": r"Byttet om (E2 og E3).",
            "DBSCAN er raskere enn k-means for svært store datasett": r"Motsatt. DBSCAN må finne naboene til alle punktene og er treg for stor $n$. k-means (særlig `MiniBatchKMeans`) er rask.",
        },
        correct="k-means gir alle punkter en klynge, mens DBSCAN kan la punkter stå utenfor alle klynger (label −1)",
    )
    return exam_19, exam_20


@app.cell(hide_code=True)
def _(exam_19):
    quiz_block(r"**E19.** *(Ny)* Hva betyr `contamination=0.05` i `IsolationForest(n_estimators=100, contamination=0.05)`?", exam_19)
    return


@app.cell(hide_code=True)
def _(exam_20):
    quiz_block(r"**E20.** *(Ny)* Hvilket utsagn om k-means og DBSCAN er riktig?", exam_20)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Det viktigste å huske

    - **Klynging** = «klassifisering uten labels»: finn grupper av like punkter uten fasit. Fire kategorier: **sentroidebasert** (k-means), **tetthetsbasert** (DBSCAN), **fordelingsbasert** (Gauss), **hierarkisk** (slå sammen trinn for trinn).
    - **k-means:** velg $k$ → startsentroider → **tildel** nærmeste ($d^2=\sum_j(p_j-q_j)^2$) → **oppdater** til gjennomsnittet → gjenta til ingen bytter. Den minimerer **inertia/SSE** (sum av $d^2$ til egen sentroide), aldri silhouette eller CH (E25 6.1). Inertia kan ikke øke, men k-means kan stoppe i et lokalt minimum.
    - **Tilfeldig start** lykkes med sannsynlighet $k!/k^k$: $0{,}5$ ($k=2$), $0{,}222$ ($3$), $0{,}0384$ ($5$), $0{,}00036$ ($10$). Faller eksponentielt.
    - **Farthest-first** tar punktet lengst unna, og havner på utliggere og kanter. **k-means++** trekker med sannsynlighet $\propto D^2$: sprer sentroidene, men beholder tilfeldighet, og havner oftere midt i ekte klynger (E25 6.2). Høyst omtrent faktor $\log k$ fra det beste.
    - **Valg av $k$:** inertia faller **alltid** med $k$ (se etter albuen). **Silhouette** $s=\frac{b-a}{\max(a,b)}\in[-1,1]$, høy er bra, negativ = feil klynge. **Calinski–Harabasz**: mellom delt på innad, høy er bra. **Metrikkene kan være uenige** (E25 6.3).
    - **k-means passer** når avstanden innad i klyngen er **mindre** enn mellom klyngene (E24 Q29). Feiler på måner, ringer, lange bånd, og utliggere trekker sentroidene. Skaler featurene først.
    - **DBSCAN:** $\varepsilon$ = armlengde, `min_samples` = antall naboer for kjernepunkt (sklearn: punktet selv teller med, $\ge$). **Kjerne**, **kant** (nær en kjerne), **støy** (label $-1$). Samme klynge = kjede av steg $\le\varepsilon$ (E25 6.4). **Ingen** parameter for antall klynger; robust fordi utliggere ikke tvinges inn (E24 Q27).
    - **Les figuren:** mange små biter + mye støy = **for lav $\varepsilon$** (E24 Q30). Én stor klump = for høy $\varepsilon$. Mye støy, få klynger = for høy `min_samples`.
    - **Begge** svikter i høye dimensjoner (konsentrasjon av avstander). Mer data hjelper **ikke**; dimensjonsreduksjon gjør det (09). DBSCAN er treg for stor $n$ og har ingen `predict` for nye data.
    - **Anomalier:** k-means + avstand til nærmeste sentroide over en **persentil-terskel** (flagger alltid samme andel), DBSCAN **label $-1$**, **Isolation Forest**: tilfeldige splitter, anomalier isoleres **tidlig** → **kort sti** → **høy score** (E24 Q23, E25 7.4).
    - **Mange falske positive** = mange **normale** punkter flagges som anomalier (E24 Q21). Hev terskelen, eller senk `contamination`.

    ## Sjekkliste (Emnekart §11)

    Kryss av når du klarer punktet uten å se på eksemplene:

    - [ ] Jeg kan gjøre én k-means-iterasjon for hånd: $d^2$ til hver sentroide, tildel nærmeste, ny sentroide = gjennomsnitt (del 2.3–2.4, figur 2, spørsmål 2.1, 2.2, E13, E14).
    - [ ] Jeg kan skrive k-means-algoritmen og stoppkriteriet, og vet at den minimerer inertia, ikke silhouette eller Calinski–Harabasz (del 2.2, 2.5, figur 4, spørsmål 2.3, 2.4, E8).
    - [ ] Jeg kan forklare at sannsynligheten for én startsentroide i hver sann klynge er $k!/k^k$, og at den faller eksponentielt (del 3.2, figur 3 og 5, spørsmål 3.1, E16).
    - [ ] Jeg kan forklare farthest-first og k-means++ ($\propto D^2$), og hvorfor k-means++ ikke bare velger lengst unna (del 3.3–3.6, figur 4–5, spørsmål 3.2, 3.3, E9).
    - [ ] Jeg kan definere inertia, silhouette og Calinski–Harabasz, forklare hvorfor inertia alene alltid vil ha stor $k$, og hvorfor metrikker kan være uenige (del 4, figur 6–7, spørsmål 4.1–4.3, E10, E15).
    - [ ] Jeg kan avgjøre når k-means passer og når den feiler selv med riktig $k$ (del 5, figur 8, spørsmål 5.1, 5.2, E6).
    - [ ] Jeg kan forklare DBSCAN: $\varepsilon$, `min_samples`, kjerne/kant/støy og kjeden av steg $\le\varepsilon$ (del 6.1–6.3, spørsmål 6.2, 6.3, E5, E11).
    - [ ] Jeg kan klassifisere punkter som kjerne, kant eller støy i et lite punktsett (del 6.4, figur 9, spørsmål 6.1, E17).
    - [ ] Jeg kan diagnostisere en DBSCAN-figur, inkludert smiley-figuren (del 6.5–6.6, figur 10–11, E7).
    - [ ] Jeg kan navngi de fire klyngekategoriene (del 1.3, spørsmål 1.2, E2, E3).
    - [ ] Jeg kan sammenligne k-means og DBSCAN: $k$ eller ikke, utliggere, avstand mot tetthet, høy dimensjon, stor $n$ (del 7.1, figur 12, spørsmål 7.2, 7.3, E20).
    - [ ] Jeg kan forklare konsentrasjon av avstander, at mer data ikke hjelper, og at dimensjonsreduksjon er løsningen (del 7.2, figur 13, spørsmål 7.1).
    - [ ] Jeg kan beskrive de tre anomalimetodene: k-means med persentil-terskel, DBSCAN med label $-1$, og Isolation Forest (del 8.2–8.5, figur 15, spørsmål 8.3, E4, E18, E19).
    - [ ] Jeg kan forklare hvorfor anomalier får høyere Isolation Forest-score, og hva «mange falske positive» betyr (del 8.4, 8.6, figur 14, spørsmål 8.1, 8.2, E1, E12).

    ## Neste steg

    Gå videre til **`09_pca_og_tsne.py`** (Emnekart §12). Der får du kuren mot konsentrasjon av avstander fra del 7.2: **dimensjonsreduksjon**. PCA finner de retningene der dataene varierer mest, og t-SNE lager kart der naboer forblir naboer. Det var PCA som viste deg de fire gruppene og de tre enkeltpunktene i prosjekt 3. Du møter også igjen et poeng fra del 7.1: t-SNE er, som DBSCAN, ikke-parametrisk og kan ikke brukes direkte på nye data.
    """)
    return


if __name__ == "__main__":
    app.run()
