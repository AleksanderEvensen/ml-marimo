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

    # Extra imports and colours for this notebook (XAI).
    from fractions import Fraction
    from itertools import combinations, permutations
    from math import comb, factorial
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle
    from sklearn.ensemble import GradientBoostingRegressor
    from sklearn.linear_model import LogisticRegression

    # SHAP convention: red = pushes the prediction up / high feature value, blue = down / low value.
    RED, BLUE = COLORS[7], COLORS[0]
    SHAP_CMAP = LinearSegmentedColormap.from_list("shap_bluered", [BLUE, "#8a5cc7", RED])


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # 11 Forklarbar AI og etikk: Shapley, SHAP, LIME og konsepter

    Alle modellene du har laget i kurset, gir et **svar**: «overlever», «5», «3,1 i boligpris». Ingen av dem gir en **begrunnelse**. For en lineær modell eller et lite tre kan du lese begrunnelsen selv. For en boosting-modell med hundre trær eller et nevralt nett med tusenvis av vekter går ikke det. Denne notatboken handler om hvordan vi likevel kan finne ut **hvorfor** en modell svarer som den gjør. Fagfeltet heter **forklarbar kunstig intelligens** (*explainable AI*, XAI).

    På eksamen 2024 var 6 av 39 spørsmål (15 %) fra dette temaet: LIME, å lese et SHAP-plott, en Shapley-utregning og tre spørsmål om etikk og EU sin AI Act. I 2025 kom det ingen. Det er altså ikke sikkert det kommer, men kommer det, er det lette poeng hvis du har øvd. Shapley-utregningen er ren mekanikk, og etikkspørsmålene handler om noen få fakta.

    **Hva lærer du her?**

    - Hvorfor vi trenger forklaringer, og forskjellen på **tolkbarhet** og **forklarbarhet**.
    - Ordene **post-hoc**, **lokal/global** og **modellspesifikk/modellagnostisk**, og hvor SHAP, LIME og konseptdeteksjon hører hjemme (Tabell 10 i notatene).
    - **Shapley-verdier** for tre spillere, for hånd, med effektivitet som kontroll (eksamen 2024, oppgave 36).
    - **SHAP**: hvordan Shapley-verdier forklarer en ML-modell, hva **bakgrunnsdata** er, og hvordan du leser **waterfall**, **force plot** og **beeswarm** (eksamen 2024, oppgave 35).
    - **LIME**: en enkel modell som etterligner den kompliserte i et lite nabolag (eksamen 2024, oppgave 34).
    - **Konseptdeteksjon** med CAV og TCAV: «bruker sebra-detektoren striper?».
    - **Etikk og AI Act** (eksamen 2024, oppgave 37–39). Dette står ikke i notatene.

    | | |
    |---|---|
    | **Emnekart** | §15 «Forklarbar AI (XAI): Shapley, SHAP, LIME og konsepter» (alle punktene i sjekklisten), og hull nr. 1 i §18 (AI Act og etikk). |
    | **Notatene** | Kap. 5, s. 69–79: motivasjon og Tabell 10 (s. 69–70), Shapley (s. 70–72), SHAP (s. 72–74), Image SHAP og tekst (s. 74–76), LIME (s. 77–78), konseptdeteksjon (s. 78–79), begrepene oppsummert (s. 79). |
    | **Forkunnskaper** | `00_forkunnskaper.py`: mengder, fakultet og hvordan du leser Shapley-formelen (del 6.3–6.4), gjennomsnitt (del 5.1). `04_regresjon_overtilpasning_bias_varians.py`: lineær regresjon og overtilpasning. `06_beslutningstraer_og_ensembler.py`: gradient boosting (del 11). `07_nevrale_nettverk.py`: lag, aktiveringer og backpropagation (del 5 og 7). |
    | **Prosjekt** | Prosjekt 4, XAI-delen: SHAP på California-boligpriser (lineær modell mot `GradientBoostingRegressor`) og `DeepExplainer` på MNIST, der en skjult snarvei ble avslørt. |

    **Slik fungerer quizene.** Etter hver del kommer noen korte spørsmål. Velger du et alternativ, får du straks vite om det er riktig, **og hvorfor**. Prøv gjerne de gale alternativene også: forklaringene viser de vanligste misforståelsene, og det er akkurat dem eksamen prøver å lure deg med. På regneoppgaver skriver du inn et tall (bruk punktum som desimaltegn, f.eks. `0.5`) og kan åpne «Vis løsning» for utregningen steg for steg. Helt til slutt kommer en **eksamenstrening** med alle de ekte eksamensspørsmålene om temaet.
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
def black_box(ax, x, y, w=0.24, h=0.2, text="f(x, θ)"):
    """A dark 'black box' model drawn at centre (x, y) in axes coordinates 0..1."""
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.01,rounding_size=0.02",
                                fc="#2b2b2b", ec="#0b0b0b", lw=1.2, zorder=3))
    ax.text(x, y, text, ha="center", va="center", color="white", fontsize=10.5, zorder=4)


@app.function(hide_code=True)
def taxonomy_figure():
    """Notes Table 10 drawn: three ways to investigate a black box f(x, θ)."""
    fig = Figure(figsize=(11, 3.9), layout="constrained")
    axes = fig.subplots(1, 3)
    for ax in axes:
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")
    arrow = dict(arrowstyle="-|>", color=INK_MUTED, lw=1.3)

    # (a) push on the box: vary x, watch the output
    ax = axes[0]
    black_box(ax, 0.5, 0.58)
    for dy, lab in [(0.07, "x₁"), (0.0, "x₂ ± litt"), (-0.07, "x₃")]:
        col = RED if "±" in lab else INK_MUTED
        ax.annotate("", xy=(0.37, 0.58 + dy), xytext=(0.12, 0.58 + dy), arrowprops={**arrow, "color": col})
        ax.text(0.1, 0.58 + dy, lab, ha="right", va="center", fontsize=9, color=col)
    ax.annotate("", xy=(0.9, 0.58), xytext=(0.63, 0.58), arrowprops=arrow)
    ax.text(0.92, 0.58, "ŷ endres?", ha="left", va="center", fontsize=9, color="#52514e")
    ax.set_title("(a) Dytt på boksen og se hva som skjer", fontsize=11)
    ax.text(0.5, 0.22, "Følsomhet for endringer i x\nModellagnostisk  →  SHAP", ha="center", va="center",
            fontsize=10, color=COLORS[0], fontweight="bold")

    # (b) find a phenomenon you understand: a simple g next to the box
    ax = axes[1]
    black_box(ax, 0.27, 0.58)
    ax.text(0.5, 0.58, "≈", ha="center", va="center", fontsize=22, color="#52514e")
    ax.add_patch(Rectangle((0.6, 0.47), 0.3, 0.22, fc="#ffffff", ec="#c3c2b7", lw=1.2, zorder=2))
    _t = np.linspace(0.62, 0.88, 2)
    ax.plot(_t, 0.5 + 0.6 * (_t - 0.62), color=COLORS[1], lw=2, zorder=3)
    ax.text(0.75, 0.73, "enkel g", ha="center", va="bottom", fontsize=9, color=COLORS[1])
    ax.set_title("(b) Finn et lignende fenomen du forstår", fontsize=11)
    ax.text(0.5, 0.22, "Erstatt f med en tolkbar g\nSurrogatmodell  →  LIME", ha="center", va="center",
            fontsize=10, color=COLORS[1], fontweight="bold")

    # (c) smash the box and look inside: layers and activations
    ax = axes[2]
    ax.add_patch(FancyBboxPatch((0.18, 0.4), 0.64, 0.36, boxstyle="round,pad=0.01,rounding_size=0.02",
                                fc="#ffffff", ec="#2b2b2b", lw=1.5, ls="--", zorder=1))
    layers = [(0.3, 3), (0.5, 4), (0.7, 2)]
    pos = []
    for lx, k in layers:
        ys = np.linspace(0.47, 0.69, k)
        pos.append([(lx, yy) for yy in ys])
    for a, b in zip(pos[:-1], pos[1:]):
        for p in a:
            for q in b:
                ax.plot([p[0], q[0]], [p[1], q[1]], color="#c3c2b7", lw=0.8, zorder=2)
    for i, layer in enumerate(pos):
        for p in layer:
            ax.scatter(*p, s=55, color=COLORS[2] if i == 1 else "#52514e", zorder=3)
    ax.text(0.5, 0.8, "lag l: aktiveringer", ha="center", va="bottom", fontsize=9, color=COLORS[2])
    ax.set_title("(c) Knus boksen og se inni", fontsize=11)
    ax.text(0.5, 0.22, "Bruk θ, lag og gradienter\nModellspesifikk  →  konseptdeteksjon", ha="center",
            va="center", fontsize=10, color=COLORS[2], fontweight="bold")
    fig.suptitle("Tre måter å undersøke en modell f(x, θ) på (Tabell 10 i notatene)", fontsize=12.5)
    return fig


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Del 1: Hva er en god forklaring?

    ## 1. Hvorfor forklare en svart boks?

    ### 1.1 Legen og banken

    Tenk deg en lege som bruker et AI-system på røntgenbilder. Systemet sier: «Lungebetennelse, 92 %». Før legen starter behandling, må hun kunne **begrunne** diagnosen, overfor pasienten, kollegene og kanskje i retten. «Fordi datamaskinen sa det» holder ikke. Eller tenk på en bank der en modell avslår et lån. Kunden har krav på å få vite **hvorfor**.

    En modell vi ikke kan se inn i, kaller vi en **svart boks** (*black box*): data går inn, et svar kommer ut, men hva som skjer inni, er skjult. Notatene (s. 69) gir tre grunner til at vi vil åpne boksen:

    1. **Forstå** hva modellen har lært.
    2. **Avsløre** om den bruker sammenhenger den ikke burde. En **spuriøs korrelasjon** (*spurious correlation*) er en sammenheng som tilfeldigvis finnes i treningsdataene, men ikke i virkeligheten.
    3. **Etterlevelse** (*compliance*), for eksempel juridiske krav om å kunne forklare en avgjørelse.

    Punkt 2 er det skumleste. I et kjent forsøk trente forskere en modell til å skille bilder av ulv fra bilder av husky. En forklaringsmetode viste at modellen så på **snøen** i bakgrunnen, ikke på dyret: i treningsbildene sto ulvene i snø. Modellen hadde lært en snarvei som virket på bildene den hadde sett, men som ville feilet i virkeligheten (en husky i snø blir «ulv»). Det er beslektet med **overtilpasning** fra notatbok 04: modellen lærer noe som stemmer i dataene den har sett, men som ikke generaliserer. Du gjorde selv en slik oppdagelse i prosjekt 4 (del 3.9).

    ### 1.2 Symbolsk og subsymbolsk AI

    Fra AI-feltet startet i 1956 og fram til omtrent 1990 var det meste av AI **symbolsk** (*symbolic AI*). Mennesker skrev reglene selv, med ord og symboler som betyr noe for oss, for eksempel i ekspertsystemer: «HVIS feber OG hoste, SÅ undersøk lungene». Det er som en **oppskrift**: hvert steg kan leses og forstås.

    Problemet var at virkeligheten er for rotete for håndskrevne regler: bilder, lyd og tekst varierer uendelig. Derfor vokste **subsymbolsk** AI (*subsymbolic AI*) fram. Her lærer vi reglene fra data, med metodene du har lært i kurset. Det ytterste tilfellet er nevrale nett. Kunnskapen ligger i millioner av tall (vekter og aktiveringer) som ikke betyr noe for oss hver for seg. Den ligger «under symbolene», derav navnet. Tenk på en kokk som har smakt tusenvis av retter og bare **vet** hva som mangler, men som ikke kan skrive ned oppskriften.

    Dette fungerer spektakulært godt. AlphaFold, som forutsier hvordan proteiner foldes, var grunnlaget for halve nobelprisen i kjemi i 2024. Men vi forstår ikke fullt ut **hvorfor** store nett generaliserer så godt.

    ### 1.3 Gjennomsiktig er ikke det samme som forståelig

    Et nevralt nett er faktisk helt **transparent**: du kan skrive ut hver eneste vekt og aktivering. Men det er ikke **tolkbart**: tallene gir ingen mening for oss. Det er som å få en utskrift på 500 sider med maskinkoden til mobilen din. Alt står der, men du forstår ingenting.

    Notatene skiller mellom to begreper som ofte blandes sammen:

    | Begrep | Hva det betyr | Eksempel |
    |---|---|---|
    | **Tolkbarhet** (*interpretability*) | En **passiv** egenskap. Modellen gir mening for mennesker **i seg selv**. | Lineær regresjon med få features, et lite beslutningstre (notatbok 06). |
    | **Forklarbarhet** (*explainability*) | En **aktiv** egenskap. Vi legger til en **ekstra metode** for å forklare en modell som ikke er tolkbar i seg selv. | SHAP eller LIME på et nevralt nett eller en boosting-modell. |

    **XAI** er samlingen av verktøy og metoder for forklarbarhet.

    **Hva er en god forklaring?** En forklaring er et grensesnitt mellom mennesket og modellen. Den må oppfylle **to krav** samtidig:

    1. Den må være **trofast** (*faithful*): den må speile hva modellen faktisk gjør.
    2. Den må være **forståelig** for mennesker.

    Tenk på et kart. Et kart i målestokk 1:1 er helt riktig, men like stort som landskapet, så det er ubrukelig. Et pent, enkelt kart over **feil** by er lett å lese, men verdiløst. Notatene sier det slik: en forklaring som er lett å forstå, men som ikke speiler modellen, er verdiløs; en forklaring som speiler modellen perfekt, er bare modellen selv.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 1.4 Tre måter å undersøke en svart boks (Tabell 10)

    Notatene ser på modellen som en funksjon $f(\mathbf x,\theta)$, der $\mathbf x$ er input (featurene) og $\theta$ er parametrene (vektene). Da kan vi stille tre spørsmål:

    1. Hvor **følsom** er $f$ for endringer i $\mathbf x$?
    2. Kan $f$ **erstattes** av en tolkbar modell?
    3. Hva forteller **parametrene** $\theta$ oss?

    Notatene bruker et bilde: en svart boks har falt ned fra himmelen. Du kan **dytte på den** og se hva som skjer, **finne noe lignende** som du forstår, eller **knuse den** og se inni. Kurset tar én metode fra hver kategori.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack([
        taxonomy_figure(),
        mo.md(r"""
    *Figur 1.* Tabell 10 i notatene som bilde. (a) SHAP endrer input systematisk og ser hvordan prediksjonen endres. Den trenger bare input og output, så den virker på **alle** modeller (modellagnostisk). (b) LIME lager en enkel modell $g$ som oppfører seg som $f$ rundt ett punkt (surrogatmodell). (c) Konseptdeteksjon ser på aktiveringene **inne i** et nevralt nett og virker derfor bare på slike modeller (modellspesifikk).
    """),
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    **Ordene du må kunne** (notatene s. 69–70 og oppsummeringen på s. 79):

    | Ord | Betyr | Hverdagsbilde |
    |---|---|---|
    | **Post-hoc** | Forklaringen lages **etter** at modellen er ferdig trent. Gjelder **alle** metodene i kurset. | Obduksjon: du undersøker etterpå. |
    | **Lokal** | Forklaringen gjelder **én** prediksjon, eller modellen i et lite område. | «Hvorfor fikk **Ola** avslag?» |
    | **Global** | Forklaringen gjelder **hele** modellen. | «Hva legger banken vekt på **generelt**?» |
    | **Modellagnostisk** | Trenger bare å gi modellen input og lese output. Virker på **enhver** modell. | En prøvekjøring: du trenger ikke åpne panseret. |
    | **Modellspesifikk** | Bruker modellens parametre, arkitektur eller gradienter. Virker bare på én type modell. | En mekaniker som åpner panseret på akkurat din bilmodell. |
    | **Surrogatmodell** | En tolkbar modell som etterligner den ekte, ofte bare lokalt. | En stuntdobbel: ligner nok i akkurat den scenen. |

    Plassert i tabellen:

    | Metode | Kategori i Tabell 10 | Lokal eller global? | Agnostisk eller spesifikk? |
    |---|---|---|---|
    | **SHAP** | Følsomhet for $\mathbf x$ | Lokal (én prediksjon), men mange lokale kan settes sammen til et globalt bilde | Modellagnostisk |
    | **LIME** | Surrogatmodell | Lokal | Modellagnostisk (L-en i navnet står for *local*, M-en for *model-agnostic*) |
    | **Konseptdeteksjon** (CAV/TCAV) | Betydningen av $\theta$ | TCAV-skåren gjelder en hel klasse | Modellspesifikk |

    Legg merke til at lokal/global og agnostisk/spesifikk er **to forskjellige spørsmål**. En metode kan godt være både lokal og modellagnostisk (SHAP og LIME er det).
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
            "Tolkbarhet: modellen gir mening i seg selv": r"Et lite tre kan leses direkte, uten noen ekstra metode. Det er en **passiv** egenskap ved modellen.",
            "Forklarbarhet: vi har lagt til en forklaringsmetode": r"Forklarbarhet betyr at vi legger til en **ekstra** metode, som SHAP eller LIME. Her trenger legen ingen ekstra metode; hun leser treet selv.",
            "En post-hoc forklaring": r"Post-hoc betyr en forklaring laget **etter** treningen med en egen metode. Her leser legen bare modellen.",
            "En modellagnostisk forklaring": r"Modellagnostisk handler om en **forklaringsmetode** som virker på alle modeller. Her er det ingen forklaringsmetode, bare en modell som er lett å lese.",
        },
        correct="Tolkbarhet: modellen gir mening i seg selv",
    )
    quiz_1_2 = mc_quiz(
        {
            "Fordi vektene i et nevralt nett er skjult og ikke kan leses ut": r"Det er motsatt: nettet er helt **transparent**. Du kan skrive ut hver vekt. Problemet er at tallene ikke betyr noe for oss.",
            "Fordi tallene i nettet ikke gir mening for mennesker, selv om vi kan se dem": r"Riktig. Transparent er ikke det samme som tolkbart (notatene s. 69).",
            "Fordi nevrale nett alltid overtilpasser": r"Et godt trent nett trenger ikke overtilpasse. XAI trengs fordi vi ikke forstår **hva** det har lært, selv når det er treffsikkert.",
            "Fordi nevrale nett gir tilfeldige svar": r"Et ferdig trent nett gir samme svar for samme input. Svarene er ikke tilfeldige, bare vanskelige å begrunne.",
        },
        correct="Fordi tallene i nettet ikke gir mening for mennesker, selv om vi kan se dem",
    )
    quiz_1_3 = mc_quiz(
        {
            "Modellagnostisk": r"Riktig. Den trenger bare input og output, så den virker på alle modeller. SHAP og LIME er slik.",
            "Modellspesifikk": r"Modellspesifikke metoder bruker **innsiden** av modellen: vekter, lag eller gradienter. Denne metoden ser bare på input og output.",
            "Global": r"Global/lokal handler om **hvor mye** forklaringen gjelder for (hele modellen eller én prediksjon), ikke om hvilken informasjon metoden bruker.",
            "Tolkbar": r"Tolkbar er en egenskap ved **modellen**, ikke ved forklaringsmetoden.",
        },
        correct="Modellagnostisk",
    )
    return quiz_1_1, quiz_1_2, quiz_1_3


@app.cell(hide_code=True)
def _(quiz_1_1):
    quiz_block(r"**Spørsmål 1.1.** En lege bruker et beslutningstre med dybde 2, som hun kan lese direkte: «Er feberen over 39? Er CRP over 100?». Hva er dette et eksempel på?", quiz_1_1)
    return


@app.cell(hide_code=True)
def _(quiz_1_2):
    quiz_block(r"**Spørsmål 1.2.** Hvorfor trenger vi forklaringsmetoder for et nevralt nett?", quiz_1_2)
    return


@app.cell(hide_code=True)
def _(quiz_1_3):
    quiz_block(r"**Spørsmål 1.3.** En forklaringsmetode trenger bare å kunne sende input inn i modellen og lese output. Den bruker ingenting fra innsiden av modellen. Hvilket ord passer best?", quiz_1_3)
    return


@app.function(hide_code=True)
def coalition_key(S):
    """Dictionary key for a coalition of players 1..3: {2, 1} -> "12", empty set -> ""."""
    return "".join(str(p) for p in sorted(S))


@app.function(hide_code=True)
def shapley_3(v):
    """Exact Shapley values for three players by averaging over all 3! = 6 join orders.

    v: dict {"": 0, "1": .., "2": .., "3": .., "12": .., "13": .., "23": .., "123": ..}.
    Returns (phi, rows): phi = {1: φ1, 2: φ2, 3: φ3} and one row per order with
    the marginal contribution of each player when it joins."""
    phi = {1: 0.0, 2: 0.0, 3: 0.0}
    rows = []
    for order in permutations([1, 2, 3]):
        before, contrib = set(), {}
        for p in order:
            contrib[p] = v[coalition_key(before | {p})] - v[coalition_key(before)]
            before = before | {p}
        rows.append((order, contrib))
        for p in contrib:
            phi[p] += contrib[p] / 6
    return phi, rows


@app.function(hide_code=True)
def num_tex(x, d=2):
    """A number for LaTeX: integers without decimals, otherwise up to d decimals with a decimal comma."""
    if abs(x - round(x)) < 1e-9:
        return str(int(round(x)))
    s = f"{x:.{d}f}".rstrip("0").rstrip(".")
    return s.replace(".", "{,}")


@app.function(hide_code=True)
def frac_tex(x):
    """A value as a LaTeX fraction when it is a simple one (denominator ≤ 12), else as a decimal."""
    f = Fraction(x).limit_denominator(12)
    if abs(float(f) - x) > 1e-9 or f.denominator == 1:
        return num_tex(x, 3)
    sign = "-" if f < 0 else ""
    return rf"{sign}\tfrac{{{abs(f.numerator)}}}{{{f.denominator}}}"


@app.function(hide_code=True)
def shapley_formula_tex(v, i):
    """The Shapley sum for player i written out term by term (|N| = 3), as one LaTeX line."""
    others = [p for p in (1, 2, 3) if p != i]
    subsets = [(), (others[0],), (others[1],), tuple(others)]
    weights = {0: r"\tfrac13", 1: r"\tfrac16", 2: r"\tfrac13"}
    terms, total = [], 0.0
    for S in subsets:
        with_i = v[coalition_key(set(S) | {i})]
        without = v[coalition_key(set(S))]
        w = factorial(len(S)) * factorial(3 - len(S) - 1) / factorial(3)
        total += w * (with_i - without)
        b = num_tex(without) if without >= 0 else f"({num_tex(without)})"
        terms.append(rf"{weights[len(S)]}({num_tex(with_i)}-{b})")
    return rf"\phi_{i}=" + "+".join(terms) + rf"={frac_tex(total)}"


@app.function(hide_code=True)
def taxi_figure():
    """The taxi example: who rides which kilometres, and the fair split φ = (1, 3, 6)."""
    fig = Figure(figsize=(9.6, 3.6), layout="constrained")
    ax = fig.subplots()
    dests = {1: 3, 2: 7, 3: 10}
    seg_cols = [COLORS[0], COLORS[1], COLORS[2]]
    segments = [(0, 3), (3, 7), (7, 10)]
    for p, d in dests.items():
        y = 4 - p
        for (a, b), col in zip(segments, seg_cols):
            if b <= d:
                ax.add_patch(Rectangle((a, y - 0.3), b - a, 0.6, fc=col, ec="white", lw=2, alpha=0.85))
        ax.text(-0.2, y, f"Passasjer {p}\n(skal {d} km)", ha="right", va="center", fontsize=10, color="#52514e")
    notes = [("3 km delt på 3\n= 1 km hver", 1.5), ("4 km delt på 2\n= 2 km hver", 5), ("3 km, bare passasjer 3\n= 3 km", 8.5)]
    for (text, xm), col in zip(notes, seg_cols):
        ax.text(xm, 3.65, text, ha="center", va="bottom", fontsize=9.5, color=col, fontweight="bold")
    for x in (3, 7):
        ax.axvline(x, color=INK_MUTED, ls="--", lw=1)
    ax.text(10.3, 3, "φ₁ = 1", va="center", fontsize=11, color="#0b0b0b")
    ax.text(10.3, 2, "φ₂ = 1 + 2 = 3", va="center", fontsize=11, color="#0b0b0b")
    ax.text(10.3, 1, "φ₃ = 1 + 2 + 3 = 6", va="center", fontsize=11, color="#0b0b0b")
    ax.set_xlim(-0.1, 13.2)
    ax.set_ylim(0.4, 4.5)
    ax.set_yticks([])
    ax.set_xticks(range(0, 11))
    ax.set_xlabel("kilometer langs ruten")
    ax.grid(False)
    ax.spines["left"].set_visible(False)
    ax.set_title("Taxituren: hver strekning deles likt av dem som sitter i bilen")
    return fig


@app.function(hide_code=True)
def shapley_weights_figure():
    """(a) The four weights for player 1 when N = 3. (b) Notes Fig. 33: 1/C(N-1, |S|) for N = 10."""
    fig = Figure(figsize=(10.4, 3.7), layout="constrained")
    ax, ax2 = fig.subplots(1, 2, width_ratios=[1, 1.3])
    labels = ["∅", "{2}", "{3}", "{2,3}"]
    weights = [1 / 3, 1 / 6, 1 / 6, 1 / 3]
    cols = [COLORS[0], COLORS[1], COLORS[1], COLORS[2]]
    ax.bar(labels, weights, color=cols, width=0.6)
    for k, w in enumerate(weights):
        ax.text(k, w + 0.01, ["1/3", "1/6", "1/6", "1/3"][k], ha="center", va="bottom", fontsize=10)
    ax.set_ylim(0, 0.42)
    ax.set_xlabel("koalisjon S (uten spiller 1)")
    ax.set_ylabel("vekt")
    ax.set_title("(a) N = 3, spiller 1: vektene summerer til 1")

    n = 10
    s = np.arange(n)
    f = 1 / np.array([comb(n - 1, k) for k in s])
    ax2.plot(s, f, "o-", color=COLORS[0])
    for k in s:
        ax2.text(k + 0.12, f[k] + 0.05, f"{comb(n - 1, k)}", ha="center", va="bottom", fontsize=8.5, color=INK_MUTED)
    ax2.set_ylim(0, 1.15)
    ax2.set_xticks(s)
    ax2.set_xlabel("|S| = antall spillere i koalisjonen")
    ax2.set_ylabel("1 / C(N−1, |S|)")
    ax2.set_title("(b) N = 10 (som figur 33): grå tall = antall koalisjoner")
    return fig


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Del 2: Shapley-verdier

    ## 2. Å dele en regning rettferdig

    Før vi forklarer modeller, tar vi en omvei om **spillteori** (*game theory*). Det høres langt unna, men det er nøyaktig matematikken bak SHAP, verdens mest brukte forklaringsmetode. Lloyd Shapley fant den opp i 1953 og fikk Nobelprisen i økonomi i 2012.

    ### 2.1 Taxituren

    Tre venner deler taxi fra samme sted, langs samme rute. Passasjer 1 skal 3 km, passasjer 2 skal 7 km og passasjer 3 skal 10 km. Taxien kjører altså 10 km totalt. Hvor mye bør hver betale?

    - **Dele likt**, $\tfrac{10}{3}$ km hver? Urettferdig mot passasjer 1, som bare skulle 3 km.
    - Det finnes flere forslag. Shapley-verdien er **den eneste** fordelingen som oppfyller fire rimelige krav om rettferdighet (del 2.5).

    Vi beskriver turen som et **spill** (*game*):

    - **Spillerne** (*players*) er passasjerene $N=\{1,2,3\}$. $|N|=3$ er antall spillere.
    - En **koalisjon** (*coalition*) $S$ er en gruppe spillere som samarbeider, her: som deler taxi. Den tomme koalisjonen skrives $\varnothing$ eller $\{\}$.
    - Den **karakteristiske funksjonen** (*characteristic function*) $v(S)$ gir verdien (her: kostnaden) for koalisjonen $S$. Her er det hvor mange km taxien må kjøre hvis bare $S$ er med.
    - **Storkoalisjonen** (*grand coalition*) er alle spillerne sammen, $N$.

    | Koalisjon $S$ | $\{\}$ | $\{1\}$ | $\{2\}$ | $\{3\}$ | $\{1,2\}$ | $\{1,3\}$ | $\{2,3\}$ | $\{1,2,3\}$ |
    |---|---|---|---|---|---|---|---|---|
    | $v(S)$, km | 0 | 3 | 7 | 10 | 7 | 10 | 10 | 10 |

    Les for eksempel $v(\{1,2\})=7$: deler bare passasjer 1 og 2 taxi, må den kjøre til den som skal lengst, altså 7 km. Disse åtte tallene beskriver spillet fullstendig.

    ### 2.2 Idéen: gjennomsnittlig marginalt bidrag

    Tenk deg at vennene setter seg inn i taxien **én om gangen**, og at hver betaler for de **ekstra** kilometerne hun legger til. Det ekstra kalles spillerens **marginale bidrag** (*marginal contribution*): $v(\text{med henne})-v(\text{uten henne})$.

    Problemet er at rekkefølgen betyr mye. Setter passasjer 3 seg inn først, betaler hun alle 10 km, og de to andre slipper unna gratis (de skal jo samme vei). Løsningen: ta **gjennomsnittet over alle rekkefølger**. Med 3 spillere er det $3!=6$ rekkefølger (se `00_forkunnskaper.py`, del 6.4).

    | Rekkefølge | Bidrag passasjer 1 | Bidrag passasjer 2 | Bidrag passasjer 3 | Sum |
    |---|---|---|---|---|
    | 1, 2, 3 | $v(1)-v(\varnothing)=3$ | $v(12)-v(1)=7-3=4$ | $v(123)-v(12)=10-7=3$ | 10 |
    | 1, 3, 2 | $3$ | $v(123)-v(13)=10-10=0$ | $v(13)-v(1)=10-3=7$ | 10 |
    | 2, 1, 3 | $v(12)-v(2)=7-7=0$ | $7$ | $10-7=3$ | 10 |
    | 2, 3, 1 | $v(123)-v(23)=0$ | $7$ | $v(23)-v(2)=3$ | 10 |
    | 3, 1, 2 | $v(13)-v(3)=0$ | $v(123)-v(13)=0$ | $10$ | 10 |
    | 3, 2, 1 | $0$ | $v(23)-v(3)=0$ | $10$ | 10 |
    | **Gjennomsnitt** | $\tfrac{6}{6}=\mathbf{1}$ | $\tfrac{18}{6}=\mathbf{3}$ | $\tfrac{36}{6}=\mathbf{6}$ | 10 |

    (Kortform: $v(12)$ betyr $v(\{1,2\})$.) Gjennomsnittet er **Shapley-verdien** $\phi_i$ (*phi*): $\phi_1=1$, $\phi_2=3$ og $\phi_3=6$. Passasjer 1 betaler for 1 km, passasjer 2 for 3 km og passasjer 3 for 6 km. Legg merke til at **hver rad summerer til 10**, og derfor gjør gjennomsnittet det også.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack([
        taxi_figure(),
        mo.md(r"""
    *Figur 2.* Hvorfor $(1,3,6)$ er rettferdig. De første 3 km sitter alle tre i bilen, så de deler likt: 1 km hver. De neste 4 km sitter bare passasjer 2 og 3 i bilen: 2 km hver. De siste 3 km kjører passasjer 3 alene. Summer kolonnene for hver passasjer, og du får Shapley-verdiene (notatene s. 71).
    """),
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 2.3 Formelen

    Å liste alle rekkefølgene blir fort tungvint. Notatene (likning 116, s. 70) gir en formel som gjør det samme, men grupperer rekkefølgene smart:

    $$
    \phi_i(v)=\sum_{S\subseteq N\setminus\{i\}}\frac{|S|!\,(|N|-|S|-1)!}{|N|!}\,\bigl(v(S\cup\{i\})-v(S)\bigr).
    $$

    Bit for bit (repetisjon fra `00_forkunnskaper.py`, del 6.4):

    - $\sum_{S\subseteq N\setminus\{i\}}$: summer over alle koalisjoner $S$ **uten** spiller $i$. For $i=1$ er det $\varnothing$, $\{2\}$, $\{3\}$ og $\{2,3\}$.
    - $v(S\cup\{i\})-v(S)$: det **marginale bidraget**, hvor mye verdien endres når $i$ blir med i $S$.
    - $\dfrac{|S|!\,(|N|-|S|-1)!}{|N|!}$: **vekten**, som gjør summen til et gjennomsnitt.

    **Hvor kommer vekten fra?** Den er andelen av alle rekkefølger der akkurat spillerne i $S$ står **foran** $i$. Spillerne i $S$ kan stå i $|S|!$ ulike rekkefølger foran $i$, og de andre $|N|-|S|-1$ spillerne kan stå i $(|N|-|S|-1)!$ rekkefølger bak. Totalt finnes $|N|!$ rekkefølger. Med $|N|=3$ og $i=1$:

    | $S$ | Rekkefølger der akkurat $S$ står foran 1 | Vekt |
    |---|---|---|
    | $\varnothing$ | (1,2,3) og (1,3,2) | $\frac{0!\cdot2!}{3!}=\frac{2}{6}=\frac13$ |
    | $\{2\}$ | (2,1,3) | $\frac{1!\cdot1!}{3!}=\frac16$ |
    | $\{3\}$ | (3,1,2) | $\frac16$ |
    | $\{2,3\}$ | (2,3,1) og (3,2,1) | $\frac{2!\cdot0!}{3!}=\frac{2}{6}=\frac13$ |

    **Pugg dette for eksamen:** med tre spillere er vektene alltid $\tfrac13,\tfrac16,\tfrac16,\tfrac13$ for $S$ med henholdsvis $0, 1, 1$ og $2$ spillere. De summerer til $1$. Husk at $0!=1$.

    ### 2.4 Regn ut for hånd: $\phi_1$, $\phi_2$ og $\phi_3$ i taxieksempelet

    Notatene regner ut $\phi_1$ og ber deg verifisere $\phi_2$ og $\phi_3$. Her er alle tre. Fremgangsmåten er alltid den samme: (1) list koalisjonene uten spilleren, (2) slå opp $v$ med og uten spilleren, (3) gang med vekten og summer.

    **Passasjer 1.** Koalisjoner uten 1: $\varnothing,\{2\},\{3\},\{2,3\}$.

    $$\phi_1=\tfrac13\bigl(v(1)-v(\varnothing)\bigr)+\tfrac16\bigl(v(12)-v(2)\bigr)+\tfrac16\bigl(v(13)-v(3)\bigr)+\tfrac13\bigl(v(123)-v(23)\bigr)$$
    $$=\tfrac13(3-0)+\tfrac16(7-7)+\tfrac16(10-10)+\tfrac13(10-10)=1+0+0+0=1 .$$

    **Passasjer 2.** Koalisjoner uten 2: $\varnothing,\{1\},\{3\},\{1,3\}$.

    $$\phi_2=\tfrac13(7-0)+\tfrac16\bigl(v(12)-v(1)\bigr)+\tfrac16\bigl(v(23)-v(3)\bigr)+\tfrac13\bigl(v(123)-v(13)\bigr)$$
    $$=\tfrac73+\tfrac16(7-3)+\tfrac16(10-10)+\tfrac13(10-10)=\tfrac73+\tfrac46=\tfrac{14}{6}+\tfrac46=3 .$$

    **Passasjer 3.** Koalisjoner uten 3: $\varnothing,\{1\},\{2\},\{1,2\}$.

    $$\phi_3=\tfrac13(10-0)+\tfrac16\bigl(v(13)-v(1)\bigr)+\tfrac16\bigl(v(23)-v(2)\bigr)+\tfrac13\bigl(v(123)-v(12)\bigr)$$
    $$=\tfrac{10}3+\tfrac16(10-3)+\tfrac16(10-7)+\tfrac13(10-7)=\tfrac{20}6+\tfrac76+\tfrac36+\tfrac66=\tfrac{36}6=6 .$$

    Samme svar som tabellen over rekkefølger, som det skal være.

    ### 2.5 Kontrollen, og de fire aksiomene

    **Effektivitet som regnekontroll.** Shapley-verdiene summerer alltid til verdien av storkoalisjonen:

    $$\sum_i\phi_i=v(N).\qquad\text{Taxi: }1+3+6=10=v(\{1,2,3\})\ \checkmark$$

    Bruk det **hver gang** du regner Shapley på eksamen. Har du regnet ut to av verdiene, får du den tredje gratis: $\phi_3=v(N)-\phi_1-\phi_2$. Og regner du ut alle tre, ser du straks om du har gjort en feil.

    Notatene (s. 71) lister fire egenskaper, kalt **aksiomer** (*axioms*), som Shapley-verdien oppfyller:

    | Aksiom | Med enkle ord | I taxien |
    |---|---|---|
    | **Symmetri** (*symmetry*) | To spillere som bidrar likt til **alle** koalisjoner, får samme verdi. | To venner som skal til samme adresse, betaler det samme. |
    | **Effektivitet** (*efficiency*) | Alle verdiene summerer til $v(N)$. Ingenting blir borte, ingenting blir til overs. | Hele regningen på 10 km blir betalt. |
    | **Nullspiller** (*null player, dummy*) | En spiller som **aldri** endrer verdien av noen koalisjon, får $0$. | En venn som bare sitter på og går av ved start, betaler ingenting. |
    | **Additivitet** (*additivity*) | For to spill $v$ og $w$ med de samme spillerne er verdien i det sammenlagte spillet $v+w$ lik summen av verdiene i hvert spill. | Deler dere først taxi og så bompenger, kan du regne Shapley for hver regning og legge sammen. |

    Det kan bevises at Shapley-verdien er **den eneste** fordelingen som oppfyller alle fire. Det er dette solide fundamentet som har gjort den så populær i XAI.
    """)
    return


@app.cell(hide_code=True)
def _():
    exam_trap(r"På eksamen 2024, oppgave 36 hadde alle fire svaralternativene $\phi_1=\tfrac12$, så $\phi_1$ alene hjalp ikke. Effektivitetskontrollen ($\phi_1+\phi_2+\phi_3=v(\{1,2,3\})=3$) strøk to av alternativene med en gang. For å velge mellom de to siste måtte du regne ut $\phi_2$ (eller $\phi_3$). Regn alltid ut minst to verdier, og bruk summen som kontroll.")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 2.6 En annen måte å se vektene på (figur 33 i notatene)

    Notatene (likning 117–119, s. 71) skriver vekten om slik:

    $$
    \frac{|S|!\,(|N|-|S|-1)!}{|N|!}=\frac{1}{|N|}\cdot\frac{1}{\binom{|N|-1}{|S|}} .
    $$

    Les det som et loddtrekningseksperiment for spiller $i$:

    1. Trekk **hvor mange** spillere som står foran $i$: $0, 1, \dots, |N|-1$. Det er $|N|$ muligheter, like sannsynlige. Det gir faktoren $\frac{1}{|N|}$.
    2. Trekk **hvilke** spillere det er. Det finnes $\binom{|N|-1}{|S|}$ grupper av den størrelsen, like sannsynlige. Det gir faktoren $\frac{1}{\binom{|N|-1}{|S|}}$.

    Hver **størrelse** på koalisjonen får altså samme totale vekt, $\frac{1}{|N|}$, som deles likt på alle koalisjonene av den størrelsen. Med $|N|=3$: størrelse 0 har én koalisjon ($\tfrac13$), størrelse 1 har to ($\tfrac16$ hver), størrelse 2 har én ($\tfrac13$).
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack([
        shapley_weights_figure(),
        mo.md(r"""
    *Figur 3.* (a) De fire vektene for spiller 1 med tre spillere. (b) Den andre faktoren $1/\binom{N-1}{|S|}$ for $N=10$, som i figur 33 i notatene. Små og store koalisjoner får stor vekt hver, fordi det finnes få av dem. Midt på finnes det mange koalisjoner (126 med 4 spillere), så hver enkelt teller lite. Men **summen** for hver størrelse er den samme.
    """),
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 2.7 Prisen: $2^{|N|}$ koalisjoner

    For å regne Shapley eksakt trenger vi $v$ for **alle** koalisjoner. En mengde med $|N|$ elementer har $2^{|N|}$ delmengder (`00_forkunnskaper.py`, del 6.3).

    | Antall spillere (features) $|N|$ | 3 | 10 | 20 | 30 |
    |---|---|---|---|---|
    | Antall koalisjoner $2^{|N|}$ | 8 | 1 024 | ca. 1 million | over 1 milliard |

    Hver spiller summerer over $2^{|N|-1}$ koalisjoner uten seg selv, og hvert ledd trenger to verdier av $v$. Antallet **dobles** for hver ny feature. Foreleserens tommelfingerregel er maks rundt 20 features for eksakt utregning. For større problemer må vi **tilnærme** (*approximate*) Shapley-verdiene, for eksempel ved å trekke et tilfeldig utvalg av koalisjoner. Det er en av to store begrensninger ved Shapley i XAI. Den andre kommer i del 3: hva er egentlig $v(S)$ for en modell?

    ### 2.8 Prøv selv: Shapley-kalkulatoren

    Velg et spill å starte fra, og endre gjerne tallene. Kalkulatoren viser alle seks rekkefølgene med marginale bidrag, formelen med vektene for hver spiller, og effektivitetskontrollen. $v(\varnothing)=0$ hele tiden. Prøv dette:

    1. **Taxi:** Sjekk at du får $(1,3,6)$.
    2. **Eksamen 2024, oppgave 36:** Her er noen marginale bidrag **negative**. Spiller 2 og 3 får til sammen mindre enn hver for seg ($v(23)=2<v(2)=4$). Shapley tåler det fint.
    3. **Nullspiller:** Start fra taxi og sett $v(3)=0$, $v(13)=3$, $v(23)=7$ og $v(123)=7$, så spiller 3 aldri endrer noe. Da blir $\phi_3=0$.
    4. **Symmetri:** Gi spiller 1 og 2 samme tall overalt ($v(1)=v(2)$ og $v(13)=v(23)$). Da får de samme $\phi$.
    """)
    return


@app.cell(hide_code=True)
def _():
    shap_preset = mo.ui.radio(
        options=["Taxi (notatene)", "Eksamen 2024, oppgave 36", "Eget spill (alle 0)"],
        value="Taxi (notatene)",
        label="**Start fra**",
        inline=True,
    )
    return (shap_preset,)


@app.cell(hide_code=True)
def _(shap_preset):
    _presets = {
        "Taxi (notatene)": {"1": 3, "2": 7, "3": 10, "12": 7, "13": 10, "23": 10, "123": 10},
        "Eksamen 2024, oppgave 36": {"1": 2, "2": 4, "3": 5, "12": 3, "13": 3, "23": 2, "123": 3},
        "Eget spill (alle 0)": {"1": 0, "2": 0, "3": 0, "12": 0, "13": 0, "23": 0, "123": 0},
    }
    _start = _presets[shap_preset.value]
    _label = {"1": "v({1})", "2": "v({2})", "3": "v({3})", "12": "v({1,2})", "13": "v({1,3})", "23": "v({2,3})", "123": "v({1,2,3})"}
    shap_inputs = mo.ui.dictionary(
        {k: mo.ui.number(start=-50, stop=50, step=0.5, value=_start[k], label=_label[k]) for k in _start}
    )
    return (shap_inputs,)


@app.cell(hide_code=True)
def _(shap_inputs, shap_preset):
    _v = {"": 0.0, **{k: float(x) for k, x in shap_inputs.value.items()}}
    _phi, _rows = shapley_3(_v)
    _order_rows = "\n".join(
        f"| {', '.join(map(str, o))} | ${num_tex(c[1])}$ | ${num_tex(c[2])}$ | ${num_tex(c[3])}$ | ${num_tex(sum(c.values()))}$ |"
        for o, c in _rows
    )
    _table = (
        "| Rekkefølge | Bidrag spiller 1 | Bidrag spiller 2 | Bidrag spiller 3 | Sum |\n|---|---|---|---|---|\n"
        + _order_rows
        + f"\n| **Gjennomsnitt = φ** | ${frac_tex(_phi[1])}$ | ${frac_tex(_phi[2])}$ | ${frac_tex(_phi[3])}$ | ${num_tex(sum(_phi.values()), 3)}$ |"
    )
    _formulas = "\n\n".join(f"$${shapley_formula_tex(_v, i)}$$" for i in (1, 2, 3))
    _total = sum(_phi.values())
    _ok = abs(_total - _v["123"]) < 1e-9
    _check = mo.callout(
        mo.md(
            rf"**Effektivitet:** $\phi_1+\phi_2+\phi_3={frac_tex(_phi[1])}+{frac_tex(_phi[2])}+{frac_tex(_phi[3])}={num_tex(_total, 3)}$"
            rf" og $v(\{{1,2,3\}})={num_tex(_v['123'])}$. " + ("Summen stemmer, som den alltid gjør." if _ok else "")
        ),
        kind="success" if _ok else "warn",
    )
    _grid = mo.vstack([
        mo.hstack([shap_inputs["1"], shap_inputs["2"], shap_inputs["3"]], justify="start", gap=1.5),
        mo.hstack([shap_inputs["12"], shap_inputs["13"], shap_inputs["23"], shap_inputs["123"]], justify="start", gap=1.5),
    ])
    mo.vstack([
        shap_preset,
        _grid,
        mo.md("**Rekkefølgene** (hver rad: hvor mye hver spiller legger til når den kommer inn):\n\n" + _table),
        mo.md("**Formelen** med vektene $\\tfrac13,\\tfrac16,\\tfrac16,\\tfrac13$:\n\n" + _formulas),
        _check,
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    *Kalkulatoren.* Tabellen og formelen gir alltid det samme svaret: formelen er bare tabellen gruppert etter hvem som står foran spilleren. Legg merke til at summen i hver rad er $v(\{1,2,3\})$, uansett tall. Det er grunnen til at effektivitet alltid holder.

    ### Test deg selv (del 2)
    """)
    return


@app.cell(hide_code=True)
def _():
    calc_2_1 = mo.ui.number(label="φ₃ =")
    calc_2_2 = mo.ui.number(label="φ₃ =")
    quiz_2_3 = mc_quiz(
        {
            "0, fordi spiller 3 aldri endrer verdien av noen koalisjon": r"Riktig. Det er **nullspiller**-aksiomet. Sjekk selv: $v(3)-v(\varnothing)=0$, $v(13)-v(1)=0$, $v(23)-v(2)=0$ og $v(123)-v(12)=0$. Alle marginale bidrag er $0$.",
            "8/3, fordi v(N) = 8 deles likt på tre": r"Lik deling ignorerer hvem som bidrar. Shapley gir bare noe til spillere som faktisk endrer verdien.",
            "Et negativt tall, fordi spiller 3 ikke bidrar": r"Shapley-verdien er et gjennomsnitt av marginale bidrag. Er alle bidragene $0$, blir gjennomsnittet $0$, ikke negativt.",
            "Det kan vi ikke vite uten å regne ut hele formelen": r"Du kan, men du trenger ikke. Nullspiller-aksiomet gir svaret direkte når alle marginale bidrag er $0$.",
        },
        correct="0, fordi spiller 3 aldri endrer verdien av noen koalisjon",
    )
    quiz_2_4 = mc_quiz(
        {
            "2²⁰, omtrent 1 million": r"Riktig. Eksakt Shapley trenger $v$ for alle $2^{|N|}$ koalisjoner. Med 20 features er det $2^{20}=1\,048\,576$.",
            "20": r"Det er antall **features**, ikke antall koalisjoner. Hver feature kan være med eller ikke, så antallet dobles for hver ny feature.",
            "20² = 400": r"Antallet vokser **eksponentielt** ($2^{|N|}$), ikke som et kvadrat.",
            "20!, omtrent 2,4 · 10¹⁸": r"$20!$ er antall **rekkefølger**. Formelen grupperer rekkefølgene etter koalisjon, så du trenger bare $v$ for de $2^{20}$ koalisjonene.",
        },
        correct="2²⁰, omtrent 1 million",
    )
    return calc_2_1, calc_2_2, quiz_2_3, quiz_2_4


@app.cell(hide_code=True)
def _(calc_2_1):
    calc_block(
        r"""**Spørsmål 2.1.** Et spill med tre spillere har $v(1)=1$, $v(2)=1$, $v(3)=2$, $v(12)=4$, $v(13)=5$, $v(23)=5$ og $v(123)=10$. Regn ut $\phi_3$.""",
        calc_2_1, 4, 0.01,
        r"""
    Koalisjoner uten spiller 3: $\varnothing,\{1\},\{2\},\{1,2\}$ med vekter $\tfrac13,\tfrac16,\tfrac16,\tfrac13$.

    $$\phi_3=\tfrac13(2-0)+\tfrac16(5-1)+\tfrac16(5-1)+\tfrac13(10-4)=\tfrac23+\tfrac46+\tfrac46+2=\tfrac23+\tfrac23+\tfrac23+2=4 .$$

    **Bonus:** spiller 1 og 2 er symmetriske (de har samme tall overalt), så de får samme verdi. Effektivitet gir da $\phi_1=\phi_2=\tfrac{10-4}{2}=3$. Sjekk: $3+3+4=10=v(123)$.
    """,
        hint="Bruk koalisjonene uten spiller 3 og vektene 1/3, 1/6, 1/6, 1/3.",
    )
    return


@app.cell(hide_code=True)
def _(calc_2_2):
    calc_block(
        r"""**Spørsmål 2.2.** I et spill med tre spillere er $v(\{1,2,3\})=12$. Du har regnet ut $\phi_1=4$ og $\phi_2=5$. Hva er $\phi_3$?""",
        calc_2_2, 3, 0.01,
        r"""
    Effektivitet: $\phi_1+\phi_2+\phi_3=v(N)$, så

    $$\phi_3=12-4-5=3 .$$

    Ingen formel trengs. Dette er også den raskeste kontrollen når du har regnet ut alle tre.
    """,
        hint="Hvilket aksiom sier noe om summen av alle φ?",
    )
    return


@app.cell(hide_code=True)
def _(quiz_2_3):
    quiz_block(r"**Spørsmål 2.3.** Et spill har $v(1)=2$, $v(2)=4$, $v(3)=0$, $v(12)=8$, $v(13)=2$, $v(23)=4$ og $v(123)=8$. Hva er $\phi_3$?", quiz_2_3)
    return


@app.cell(hide_code=True)
def _(quiz_2_4):
    quiz_block(r"**Spørsmål 2.4.** En modell har 20 features. Hvor mange koalisjoner må du evaluere $v$ for å regne ut eksakte Shapley-verdier?", quiz_2_4)
    return


@app.function(hide_code=True)
def make_housing(n=600, seed=4):
    """Synthetic California-like housing data with three features (like Project 4, but small).

    MedInc = median income (10 000 USD), HouseAge = age in years, AveRooms = rooms per home.
    Target = house value in 100 000 USD. The true relationship is non-linear on purpose:
    income saturates above 7, and both very small and very large homes are worth more."""
    rng = np.random.default_rng(seed)
    inc = np.clip(rng.lognormal(np.log(3.5), 0.45, n), 0.8, 12)
    age = rng.uniform(2, 52, n)
    rooms = np.clip(rng.normal(5.2, 1.0, n) + 0.15 * (inc - 3.5), 2.5, 9)
    X = np.c_[inc, age, rooms]
    y = 0.35 + 0.42 * np.minimum(inc, 7) + 0.012 * age + 0.09 * (rooms - 5) ** 2 + rng.normal(0, 0.25, n)
    return X, y, ["MedInc", "HouseAge", "AveRooms"]


@app.function(hide_code=True)
def shap_many(predict, X_explain, background):
    """The same exact SHAP values as exact_shap, for many points at once (vectorised, for the beeswarm)."""
    n, M = X_explain.shape
    B = len(background)
    vals = {}
    for size in range(M + 1):
        for S in combinations(range(M), size):
            Z = np.repeat(background[None], n, axis=0)
            Z[:, :, list(S)] = X_explain[:, None, list(S)]
            vals[S] = predict(Z.reshape(-1, M)).reshape(n, B).mean(axis=1)
    phi = np.zeros((n, M))
    for i in range(M):
        others = [j for j in range(M) if j != i]
        for size in range(M):
            for S in combinations(others, size):
                w = factorial(size) * factorial(M - size - 1) / factorial(M)
                phi[:, i] += w * (vals[tuple(sorted(S + (i,)))] - vals[S])
    return vals[()], phi


@app.function(hide_code=True)
def waterfall_force_figure(phi0, phi, names, x_star, fx):
    """(a) A SHAP waterfall plot and (b) a force plot for one prediction, in the shap library's style."""
    fig = Figure(figsize=(10.8, 4.6), layout="constrained")
    ax, ax2 = fig.subplots(1, 2, width_ratios=[1.25, 1])
    order = np.argsort(np.abs(phi))            # smallest at the bottom, largest on top
    start = phi0
    span = max(abs(phi).sum(), 1e-9)
    for row, j in enumerate(order):
        col = RED if phi[j] > 0 else BLUE
        ax.barh(row, phi[j], left=start, color=col, height=0.55)
        ax.text(start + phi[j] + (0.02 if phi[j] > 0 else -0.02) * span, row,
                f"{phi[j]:+.2f}".replace(".", ","), ha="left" if phi[j] > 0 else "right",
                va="center", fontsize=10, color=col, fontweight="bold")
        if row < len(order) - 1:
            ax.plot([start + phi[j]] * 2, [row + 0.28, row + 0.72], color=INK_MUTED, lw=1)
        start += phi[j]
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([f"{names[j]} = {x_star[j]:g}".replace(".", ",") for j in order])
    ax.axvline(phi0, color=INK_MUTED, ls="--", lw=1)
    ax.axvline(fx, color="#0b0b0b", ls=":", lw=1)
    ax.text(phi0, -0.75, f"E[f(X)] = φ₀ = {phi0:.2f}".replace(".", ","), ha="center", va="top", fontsize=9.5, color=INK_MUTED)
    ax.text(fx, len(order) - 0.35, f"f(x) = {fx:.2f}".replace(".", ","), ha="center", va="bottom", fontsize=9.5)
    ax.set_ylim(-1.2, len(order) + 0.1)
    lo, hi = min(phi0, fx, phi0 + np.minimum(phi, 0).sum()), max(phi0, fx, phi0 + np.maximum(phi, 0).sum())
    ax.set_xlim(lo - 0.25 * span, hi + 0.25 * span)
    ax.set_xlabel("prediksjon (boligverdi, 100 000 USD)")
    ax.set_title("(a) Waterfall: fra gjennomsnitt til prediksjon")
    ax.grid(axis="y", visible=False)

    # (b) force plot: red pushes up (from the left), blue pushes down (from the right)
    pos = [j for j in np.argsort(-phi) if phi[j] > 0]
    neg = [j for j in np.argsort(phi) if phi[j] < 0]
    left = fx - sum(phi[j] for j in pos)
    for k, j in enumerate(pos):
        ax2.barh(0, phi[j], left=left, color=RED, height=0.3, edgecolor="white")
        xm, ym = left + phi[j] / 2, -0.3 - 0.2 * k
        ax2.plot([xm, xm], [-0.15, ym + 0.05], color=RED, lw=0.8)
        ax2.text(xm, ym, f"{names[j]} {phi[j]:+.2f}".replace(".", ","), ha="center", va="top", fontsize=9, color=RED)
        left += phi[j]
    right = fx
    for k, j in enumerate(neg):
        ax2.barh(0, -phi[j], left=right, color=BLUE, height=0.3, edgecolor="white")
        xm, ym = right - phi[j] / 2, 0.3 + 0.2 * k
        ax2.plot([xm, xm], [0.15, ym - 0.05], color=BLUE, lw=0.8)
        ax2.text(xm, ym, f"{names[j]} {phi[j]:+.2f}".replace(".", ","), ha="left", va="bottom", fontsize=9, color=BLUE)
        right -= phi[j]
    ax2.axvline(fx, color="#0b0b0b", lw=1.5)
    ax2.axvline(phi0, color=INK_MUTED, ls="--", lw=1)
    ax2.text(fx, 0.9, f"f(x) = {fx:.2f}".replace(".", ","), ha="center", fontsize=10, fontweight="bold")
    ax2.text(phi0, -0.9, f"basisverdi φ₀ = {phi0:.2f}".replace(".", ","), ha="center", va="bottom", fontsize=9.5, color=INK_MUTED)
    ax2.set_ylim(-1, 1.05)
    ax2.set_yticks([])
    ax2.set_xlim(lo - 0.15 * span, hi + 0.15 * span)
    ax2.set_xlabel("prediksjon")
    ax2.set_title("(b) Force plot: rødt dytter opp, blått dytter ned")
    ax2.grid(axis="y", visible=False)
    ax2.spines["left"].set_visible(False)
    return fig


@app.function(hide_code=True)
def swarm_offsets(x, step, max_half_width=0.4, bins=160, lo=None, hi=None, seed=0):
    """Vertical offsets so points with similar x are stacked side by side (a simple beeswarm)."""
    x = np.asarray(x, dtype=float)
    lo = x.min() if lo is None else lo
    hi = x.max() if hi is None else hi
    idx = np.clip(((x - lo) / max(hi - lo, 1e-9) * bins).astype(int), 0, bins - 1)
    rng = np.random.default_rng(seed)
    off = np.zeros(len(x))
    for b in np.unique(idx):
        members = rng.permutation(np.where(idx == b)[0])
        k = np.arange(len(members))
        off[members] = np.where(k % 2 == 0, 1, -1) * ((k + 1) // 2) * step
    return np.clip(off, -max_half_width, max_half_width)


@app.function(hide_code=True)
def draw_beeswarm(fig, ax, shap_vals, feat_vals, names, xlabel="SHAP-verdi (påvirkning på modellens output)"):
    """A beeswarm plot like shap.plots.beeswarm: one row per feature, most important (mean |SHAP|) on top,
    x = SHAP value, colour = the feature's value (blue = low, red = high)."""
    order = np.argsort(np.abs(shap_vals).mean(axis=0))      # least important first (bottom)
    lo, hi = shap_vals.min(), shap_vals.max()
    for row, j in enumerate(order):
        fv = feat_vals[:, j].astype(float)
        p5, p95 = np.percentile(fv, [5, 95])
        c = np.clip((fv - p5) / max(p95 - p5, 1e-9), 0, 1)
        off = swarm_offsets(shap_vals[:, j], step=min(0.04, 9.0 / len(shap_vals)), lo=lo, hi=hi, seed=j)
        ax.scatter(shap_vals[:, j], row + off, c=c, cmap=SHAP_CMAP, vmin=0, vmax=1, s=11, alpha=0.9, lw=0)
    ax.axvline(0, color=INK_MUTED, lw=1)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([names[j] for j in order])
    ax.set_xlabel(xlabel)
    ax.grid(axis="y", ls=":", alpha=0.6)
    sm = plt.cm.ScalarMappable(cmap=SHAP_CMAP)
    cb = fig.colorbar(sm, ax=ax, ticks=[0, 1], shrink=0.85, aspect=30, pad=0.02)
    cb.ax.set_yticklabels(["Lav", "Høy"])
    cb.set_label("Featureverdi")
    cb.outline.set_visible(False)


@app.function(hide_code=True)
def beeswarm_figure(shap_vals, feat_vals, names, title):
    """A whole beeswarm figure for a matrix of SHAP values (rows = data points)."""
    fig = Figure(figsize=(8.2, 0.65 * len(names) + 1.6), layout="constrained")
    ax = fig.subplots()
    draw_beeswarm(fig, ax, shap_vals, feat_vals, names)
    ax.set_title(title)
    return fig


@app.function(hide_code=True)
def titanic_like_shap(n=420, seed=7):
    """SHAP values and feature values (0..1) made to look like the beeswarm in exam 2024, task 35.
    Not computed from a model: it is a redrawing of the exam figure, so you can practise reading it."""
    rng = np.random.default_rng(seed)
    out = {}
    female = rng.random(n) < 0.35                                   # Sex: 1 = female (red)
    s = np.where(female, np.clip(rng.normal(1.55, 0.38, n), 0.4, 2.3), np.clip(rng.normal(-0.95, 0.15, n), -1.45, -0.3))
    out["Sex"] = (female.astype(float), s)
    cls = rng.choice([0.0, 0.5, 1.0], n, p=[0.25, 0.2, 0.55])       # Pclass: 1st = 0 (blue), 3rd = 1 (red)
    s = np.select([cls == 0, cls == 0.5], [np.clip(rng.normal(1.1, 0.3, n), 0.5, 1.75), np.clip(rng.normal(0.15, 0.25, n), -0.3, 0.7)],
                  np.clip(rng.normal(-0.45, 0.15, n) - 0.6 * (rng.random(n) < 0.12), -1.25, -0.2))
    out["Pclass"] = (cls, s)
    age = np.clip(rng.normal(30, 13, n), 0.5, 75)
    child = age < 10
    s = np.where(child, rng.uniform(0.5, 2.5, n), np.clip(0.08 - 0.022 * (age - 28) + rng.normal(0, 0.12, n), -0.95, 0.5))
    out["Age"] = (age, s)
    fare = rng.lognormal(2.8, 0.9, n)
    out["Fare"] = (fare, np.clip(0.12 * (np.log(fare) - 2.8) + rng.normal(-0.02, 0.28, n), -1.0, 0.9))
    emb_s = (rng.random(n) < 0.7).astype(float)
    out["Embarked_S"] = (emb_s, np.where(emb_s == 1, rng.normal(-0.12, 0.04, n), rng.normal(0.22, 0.08, n)))
    sib = rng.choice([0, 1, 2, 4], n, p=[0.66, 0.25, 0.05, 0.04]).astype(float)
    s = np.select([sib == 0, sib == 1, sib == 2], [rng.normal(0.02, 0.03, n), rng.normal(-0.1, 0.15, n), rng.normal(-0.4, 0.15, n)], rng.uniform(-1.7, -0.6, n))
    out["SibSp"] = (sib, s)
    parch = (rng.random(n) < 0.08).astype(float)
    out["Parch"] = (parch, np.where(parch == 1, rng.normal(-0.08, 0.03, n), rng.normal(0.0, 0.012, n)))
    emb_q = (rng.random(n) < 0.08).astype(float)
    out["Embarked_Q"] = (emb_q, np.where(emb_q == 1, rng.normal(0.06, 0.02, n), rng.normal(0.0, 0.01, n)))
    names = list(out)
    feats = np.column_stack([out[k][0] for k in names])
    shaps = np.column_stack([out[k][1] for k in names])
    return shaps, feats, names


@app.function(hide_code=True)
def titanic_beeswarm_figure():
    """The beeswarm from exam 2024, task 35, redrawn (Titanic, prediction = survival)."""
    shaps, feats, names = titanic_like_shap()
    return beeswarm_figure(shaps, feats, names, "Titanic-modellen fra eksamen 2024, oppgave 35 (gjenskapt)")


@app.function(hide_code=True)
def digit_images():
    """A 12×12 «2» with a white line in the top row (the Project 4 shortcut), and the same «2» without it.
    Also returns the toy model's pixel weights for the class «5»."""
    two, five = np.zeros((12, 12)), np.zeros((12, 12))
    for img in (two, five):
        img[2, 3:9] = img[6, 3:9] = img[9, 3:9] = 1      # top, middle and bottom bars (shared)
    two[3:6, 8] = 1                                       # «2»: right side at the top ...
    two[7:9, 3] = 1                                       # ... and left side at the bottom
    five[3:6, 3] = 1                                      # «5»: left side at the top ...
    five[7:9, 8] = 1                                      # ... and right side at the bottom
    W = 1.0 * ((five == 1) & (two == 0)) - 1.0 * ((two == 1) & (five == 0))
    W[0, :] += 1.2                                        # the shortcut: a white top row means «5»
    with_line = two.copy()
    with_line[0, :] = 1
    return with_line, two, W


@app.function(hide_code=True)
def toy_p5(images, W, b=-3.0):
    """Toy «is this a 5?» model: p(5) = σ(b + Σ W·pixels). images: array (..., 12, 12)."""
    z = b + (images * W).sum(axis=(-2, -1))
    return 1 / (1 + np.exp(-z))


@app.function(hide_code=True)
def superpixel_shap(img, W):
    """Exact SHAP values for 3×3 = 9 superpixels (blocks of 4×4 pixels). An absent superpixel is black."""
    blocks = np.arange(144).reshape(12, 12)
    block_id = (blocks // 12) // 4 * 3 + (blocks % 12) // 4      # 0..8, row by row
    M = 9
    masks = np.array([[(c >> k) & 1 for k in range(M)] for c in range(2 ** M)], dtype=bool)
    pix_keep = masks[:, block_id]                                  # (512, 12, 12)
    vals = toy_p5(img[None] * pix_keep, W)
    code = lambda S: sum(1 << k for k in S)
    phi = np.zeros(M)
    for i in range(M):
        others = [j for j in range(M) if j != i]
        for size in range(M):
            for S in combinations(others, size):
                w = factorial(size) * factorial(M - size - 1) / factorial(M)
                phi[i] += w * (vals[code(S) | (1 << i)] - vals[code(S)])
    return vals[0], phi.reshape(3, 3)


@app.function(hide_code=True)
def superpixel_figure():
    """(a) The digit with the shortcut line and the 3×3 superpixel grid, (b) SHAP per superpixel for p(5)."""
    img, clean, W = digit_images()
    p_line, p_clean = float(toy_p5(img, W)), float(toy_p5(clean, W))
    phi0, phi = superpixel_shap(img, W)
    fig = Figure(figsize=(10, 4.4), layout="constrained")
    ax, ax2 = fig.subplots(1, 2)
    ax.imshow(img, cmap="gray", vmin=0, vmax=1)
    for t in (3.5, 7.5):
        ax.axhline(t, color=COLORS[3], lw=2)
        ax.axvline(t, color=COLORS[3], lw=2)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    ax.set_title(f"(a) En «2» med hvit strek øverst\nmodellen: p(5) = {p_line:.3f} (uten strek: {p_clean:.4f})".replace(".", ","), fontsize=11)
    lim = np.abs(phi).max()
    ax2.imshow(phi, cmap=LinearSegmentedColormap.from_list("div", [BLUE, "#fcfcfb", RED]), vmin=-lim, vmax=lim)
    for r in range(3):
        for c in range(3):
            ax2.text(c, r, f"{phi[r, c]:+.2f}".replace(".", ","), ha="center", va="center", fontsize=12,
                     color="#0b0b0b", fontweight="bold")
    ax2.set_xticks([])
    ax2.set_yticks([])
    ax2.grid(False)
    ax2.set_title("(b) SHAP-verdi per superpiksel for klassen «5»\nrødt = trekker mot «5», blått = trekker bort", fontsize=11)
    return fig, phi0, phi, p_line


@app.function(hide_code=True)
def text_shap_figure():
    """Token SHAP values for the class «sinne» (anger) in two sentences, in the style of shap.plots.text.
    The numbers are made up to illustrate (no language model is run here)."""
    sentences = [
        [("jeg", 0.01), ("er", 0.0), ("så", 0.09), ("sint", 0.58), ("på", 0.01), ("den", 0.0), ("trege", 0.17), ("bussen", 0.03)],
        [("jeg", 0.0), ("er", 0.0), ("glad", -0.41), ("for", 0.0), ("at", 0.0), ("bussen", 0.02), ("kom", -0.02), ("tidlig", -0.06)],
    ]
    fig = Figure(figsize=(10, 2.6), layout="constrained")
    ax = fig.subplots()
    ax.set_xlim(0, 10)
    ax.set_ylim(-0.2, 2.2)
    ax.axis("off")
    cmap = LinearSegmentedColormap.from_list("div", [BLUE, "#fcfcfb", RED])
    for row, sent in enumerate(sentences):
        y = 1.55 - row * 1.15
        x = 0.1
        for word, val in sent:
            w = 0.16 * len(word) + 0.35
            ax.add_patch(FancyBboxPatch((x, y - 0.22), w, 0.44, boxstyle="round,pad=0.02,rounding_size=0.08",
                                        fc=cmap(0.5 + val / 1.2), ec="#c3c2b7", lw=0.8))
            ax.text(x + w / 2, y, word, ha="center", va="center", fontsize=12)
            ax.text(x + w / 2, y - 0.36, f"{val:+.2f}".replace(".", ","), ha="center", va="top", fontsize=8.5,
                    color=RED if val > 0.005 else (BLUE if val < -0.005 else INK_MUTED))
            x += w + 0.12
    ax.set_title("SHAP for tekst: hvert ord (token) er en spiller. Klasse: «sinne» (illustrasjon)", fontsize=11.5)
    return fig


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Del 3: SHAP

    ## 3. SHAP: Shapley-verdier for maskinlæringsmodeller

    ### 3.1 Oversettelsen

    Nå bruker vi taxiregningen på en modell. Spørsmålet er: modellen spår at et hus er verdt 2,96 (i 100 000 dollar). **Hvor mye av dette skyldes inntekten i området, alderen på huset og antall rom?** Vi later som featurene er spillere som samarbeider om prediksjonen, og deler den rettferdig mellom dem (notatene s. 72):

    | Spillteori | Maskinlæring |
    |---|---|
    | spiller $i$ | feature $i$ |
    | koalisjon $S$ | en delmengde av featurene |
    | alle spillerne $N$ | alle featurene |
    | spillet $v$ | modellen, evaluert på en delmengde av featurene |
    | $\phi_i$: spillerens andel av utfallet | featurens bidrag til prediksjonen |

    Metoden heter **SHAP**, kort for *SHapley Additive exPlanations*.

    ### 3.2 Hva er $v(S)$ for en modell? Bakgrunnsdata

    Her er det et problem. En modell vil ha **alle** featurene. Et nevralt nett med tre input-noder kan ikke få bare to tall (det gir en *shape error*, se notatbok 07). Hva betyr det da at en feature er «fraværende»?

    SHAP definerer $v(S)$ som prediksjonen vi kan **forvente** for punktet når modellen bare kjenner featurene i $S$ (notatene, likning 120):

    $$v(S)=\mathbb E\bigl[f(\mathbf x)\mid \mathbf x_S=\mathbf x^*_S\bigr].$$

    Her er $\mathbf x^*$ punktet vi vil forklare, og $\mathbf x_S=\mathbf x^*_S$ betyr «featurene i $S$ har samme verdi som i $\mathbf x^*$». $\mathbb E$ er forventningsverdien, et gjennomsnitt (`00_forkunnskaper.py`, del 5.1).

    I kurset regner vi det ut på den enkleste måten: vi **fyller inn de fraværende featurene med verdier fra et bakgrunnsdatasett** (*background dataset*), for eksempel 50–100 tilfeldige rader fra treningsdataene, kjører modellen på hver rad og tar gjennomsnittet.

    **Et lite eksempel.** Vi vil forklare huset $\mathbf x^*=(\text{MedInc}=6,\ \text{HouseAge}=12,\ \text{AveRooms}=5)$ og har tre bakgrunnshus. For $S=\{\text{MedInc}\}$ beholder vi husets inntekt og låner resten fra bakgrunnen:

    | Bakgrunnsrad | Raden selv | Raden vi sender inn i modellen |
    |---|---|---|
    | 1 | $(3{,}0;\ 40;\ 5{,}0)$ | $(\mathbf{6};\ 40;\ 5{,}0)$ |
    | 2 | $(4{,}0;\ 15;\ 4{,}5)$ | $(\mathbf{6};\ 15;\ 4{,}5)$ |
    | 3 | $(2{,}5;\ 30;\ 5{,}5)$ | $(\mathbf{6};\ 30;\ 5{,}5)$ |

    $v(\{\text{MedInc}\})$ er gjennomsnittet av de tre prediksjonene. Tenk på det som **vikarer**: de fraværende featurene får «vanlige» verdier fra tilfeldige andre hus.

    **Antakelsen som skjuler seg her: uavhengige features.** Vi kombinerer husets inntekt med alder og rom fra **helt andre** hus, som om featurene ikke hadde noe med hverandre å gjøre. Er to features **korrelerte** (henger sammen), kan vi lage kombinasjoner som aldri finnes i virkeligheten. Antall rom og antall soverom henger tett sammen. Bytter vi bare den ene, kan vi få et hus med 2 rom og 4 soverom. Modellen har aldri sett noe slikt, og prediksjonen der er ikke til å stole på. En forklaring bygd på slike prediksjoner kan derfor også være feil. **Valget av bakgrunnsdata er et modelleringsvalg** som påvirker svaret.
    """)
    return


@app.cell(hide_code=True)
def _():
    exam_trap(r"SHAP med bakgrunnsdata **antar uavhengige features**. Påstander som «SHAP tar automatisk hensyn til korrelasjon mellom features» er feil i den versjonen kurset bruker. Med korrelerte features kan bakgrunnsdataene gi urealistiske kombinasjoner.")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 3.3 Additivitet: fra gjennomsnitt til prediksjon

    Hva er $v(\varnothing)$, verdien når modellen ikke kjenner **noen** av featurene? Da kommer alle verdiene fra bakgrunnen, så $v(\varnothing)$ er **gjennomsnittsprediksjonen over bakgrunnsdatasettet**. Den kalles $\phi_0$ eller basisverdien (*base value*), og skrives ofte $\mathbb E[f(X)]$. Og $v(N)$, der alle featurene er kjent, er bare modellens prediksjon $f(\mathbf x^*)$.

    Effektivitetsaksiomet sier at Shapley-verdiene fordeler hele forskjellen $v(N)-v(\varnothing)$. (I taxien var $v(\varnothing)=0$, så det var hele $v(N)$.) Flytter vi $\phi_0$ over, får vi SHAP sin viktigste likning (notatene, likning 121):

    $$
    f(\mathbf x^*)=\phi_0+\sum_{j=1}^{M}\phi_j .
    $$

    - $f(\mathbf x^*)$: modellens prediksjon for punktet vi forklarer.
    - $\phi_0$: gjennomsnittsprediksjonen over bakgrunnsdataene, «den tomme prediksjonen».
    - $\phi_j$: **SHAP-verdien** til feature $j$, hvor mye den **dytter** prediksjonen bort fra gjennomsnittet, opp (positiv) eller ned (negativ).
    - $M$: antall features.

    Tenk på en handlekurv: $\phi_0$ er hva en vanlig kurv koster, og hver $\phi_j$ forteller hvor mye dyrere eller billigere **din** kurv ble på grunn av én vare. SHAP-verdiene er en **lokal** forklaring: de forklarer **én** prediksjon.

    ### 3.4 Et spesialtilfelle: lineær modell, og en felle fra prosjekt 4

    For en lineær modell $f(\mathbf x)=b+w_1x_1+\dots+w_Mx_M$ blir SHAP enkelt. Når feature $j$ blir med i en koalisjon, byttes $\bar x_j$ (gjennomsnittet i bakgrunnen) ut med $x^*_j$. Prediksjonen øker da med $w_j(x^*_j-\bar x_j)$, **uansett** hvem andre som er med. Alle marginale bidrag er like, så gjennomsnittet blir:

    $$\phi_j=w_j\,(x^*_j-\bar x_j).$$

    En stor koeffisient $w_j$ betyr altså **ikke** automatisk et stort bidrag. Featuren må også **variere**. Det så du i prosjekt 4: i den lineære modellen hadde `AveBedrms` (soverom per bolig) den største koeffisienten, men nesten alle områder har rundt 1 soverom per bolig. Avviket $x^*_j-\bar x_j$ blir lite, og SHAP-verdiene ble små. `MedInc` hadde en mindre koeffisient, men varierer mye, og var derfor mye viktigere.

    Med tall: si at $w_{\text{bed}}=0{,}8$ og et typisk avvik er $0{,}05$ soverom. Da er $\phi\approx0{,}8\cdot0{,}05=0{,}04$. For inntekten: $w_{\text{inc}}=0{,}4$ og et typisk avvik på $2$ gir $\phi\approx0{,}8$, tjue ganger mer.

    ### 3.5 Eksakt SHAP i numpy

    Nå regner vi ut SHAP-verdier for en ekte (men liten) modell. Vi lager syntetiske boligdata med tre features som i California-dataene fra prosjekt 4: `MedInc` (medianinntekt i området, 10 000 dollar), `HouseAge` (husets alder i år) og `AveRooms` (rom per bolig). Target er boligverdien i 100 000 dollar. Modellen er en `GradientBoostingRegressor`, som i prosjekt 4 (se notatbok 06, del 11). Vi kan ikke lese hundrevis av trær, så modellen er en svart boks for oss.
    """)
    return


@app.cell
def _():
    X_house, y_house, house_names = make_housing()          # 600 hus, 3 features
    house_model = GradientBoostingRegressor(max_depth=3, n_estimators=150, random_state=0)
    house_model.fit(X_house, y_house)

    _rng = np.random.default_rng(0)
    background = X_house[_rng.choice(len(X_house), size=50, replace=False)]   # bakgrunnsdatasett
    return X_house, background, house_model, house_names


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Funksjonen under er hele SHAP-oppskriften. Den er kort, så les den linje for linje. `v(S)` gjør nøyaktig det tabellen i del 3.2 viste: kopier bakgrunnen, sett inn verdiene til $\mathbf x^*$ for featurene i $S$, prediker og ta gjennomsnittet. Løkkene er Shapley-formelen fra del 2.3.
    """)
    return


@app.function
def exact_shap(predict, x_star, background):
    """Eksakte SHAP-verdier for ett punkt x_star, ved å gå gjennom alle koalisjoner.

    v(S) = gjennomsnittlig prediksjon når featurene i S får verdiene til x_star,
    og de andre featurene beholder verdiene fra hver rad i bakgrunnsdataene (likning 120)."""
    M = len(x_star)                           # antall features

    def v(S):
        X = background.copy()                 # én rad per bakgrunnspunkt
        X[:, list(S)] = x_star[list(S)]       # featurene i S er «til stede»
        return predict(X).mean()              # gjennomsnitt over bakgrunnen

    phi = np.zeros(M)
    for i in range(M):
        others = [j for j in range(M) if j != i]
        for size in range(M):                              # |S| = 0, 1, ..., M-1
            for S in combinations(others, size):           # alle S uten i
                weight = factorial(size) * factorial(M - size - 1) / factorial(M)
                phi[i] += weight * (v(S + (i,)) - v(S))    # vekt · marginalt bidrag
    return v(()), phi


@app.cell
def _(background, house_model):
    x_star = np.array([6.0, 12.0, 5.0])           # huset vi vil forklare
    phi0_star, phi_star = exact_shap(house_model.predict, x_star, background)
    fx_star = house_model.predict(x_star.reshape(1, -1))[0]

    print("φ0 (gjennomsnittsprediksjon):", round(phi0_star, 3))
    print("SHAP-verdier φ1, φ2, φ3:     ", phi_star.round(3))
    print("φ0 + sum(φ):                 ", round(phi0_star + phi_star.sum(), 3))
    print("f(x*) (modellens prediksjon):", round(fx_star, 3))
    return fx_star, phi0_star, phi_star, x_star


@app.cell(hide_code=True)
def _(house_names, phi0_star, phi_star, x_star):
    _rows = "\n".join(
        f"| `{n}` | ${num_tex(x)}$ | ${phi:+.2f}$ |".replace(".", "{,}") for n, x, phi in zip(house_names, x_star, phi_star)
    )
    _table = mo.md("| Feature | Verdi for huset | SHAP-verdi $\\phi_j$ |\n|---|---|---|\n" + _rows)
    _text = mo.md(
        rf"""
    Les resultatet: et vanlig hus i bakgrunnen er verdt $\phi_0={tex(phi0_star, 2)}$. Den høye inntekten i området ($6$) dytter verdien **opp** med ${tex(phi_star[0], 2)}$. At huset er ganske nytt (12 år), dytter den **ned** med ${tex(abs(phi_star[1]), 2)}$ (i disse dataene er eldre hus litt dyrere). Antall rom betyr lite. Og additiviteten holder:

    $$\phi_0+\phi_1+\phi_2+\phi_3={tex(phi0_star, 2)}+({tex(phi_star[0], 2)})+({tex(phi_star[1], 2)})+({tex(phi_star[2], 2)})={tex(phi0_star + phi_star.sum(), 2)}=f(\mathbf x^*) .$$

    Med 3 features trengte vi $v$ for $2^3=8$ koalisjoner, hver et gjennomsnitt over 50 bakgrunnsrader: $400$ prediksjoner. Med 30 features ville det vært over 50 milliarder.
    """
    )
    mo.vstack([_table, _text])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 3.6 Waterfall og force plot: én prediksjon forklart

    SHAP-biblioteket har to plott for **én** prediksjon. Begge tegner likningen $f(\mathbf x^*)=\phi_0+\sum_j\phi_j$:

    - **Waterfall** (fossefall): start nederst i $\phi_0=\mathbb E[f(X)]$. Hver rad er én feature, sortert med størst $|\phi_j|$ øverst. Rød stolpe går mot høyre (opp), blå mot venstre (ned). Øverst ender du i $f(\mathbf x)$.
    - **Force plot** (kraftplott): de samme bidragene som krefter på en linje. **Røde** features **dytter prediksjonen opp**, **blå** dytter den **ned** (notatene s. 73). Der kreftene møtes, står prediksjonen.
    """)
    return


@app.cell(hide_code=True)
def _(fx_star, house_names, phi0_star, phi_star, x_star):
    mo.vstack([
        waterfall_force_figure(phi0_star, phi_star, house_names, x_star, fx_star),
        mo.md(rf"""
    *Figur 4.* Huset med `MedInc` $=6$ forklart. (a) Waterfall: start i gjennomsnittet ${tex(phi0_star, 2)}$ nederst, legg til én feature om gangen oppover, og du ender i prediksjonen ${tex(fx_star, 2)}$. (b) Force plot: den røde inntekts-kraften dytter opp, de blå dytter ned. Se at stolpene i (a) og bitene i (b) er de samme tallene.
    """),
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    **Fra prosjekt 4.** Du sammenlignet to hus med waterfall-plott fra `GradientBoostingRegressor`:

    - Begge startet i samme basisverdi, $\mathbb E[f(X)]=2{,}07$, siden den er lik for alle punkter.
    - **houseA** endte på $3{,}08$. Den høye inntekten (`MedInc` $=6{,}6$) la til $+1{,}08$ og var hovedgrunnen.
    - **houseB** endte på $2{,}96$. Beliggenheten (`Latitude` og `Longitude`) la til omtrent $+1{,}15$ til sammen og veide opp for lav inntekt ($-0{,}32$).
    - Spørsmålet «hva om modellen var blind for `MedInc`?» besvarte du ved å trekke fra inntektsbidraget: houseA $\approx3{,}08-1{,}08=2{,}00$ og houseB $\approx2{,}96+0{,}32=3{,}28$. Det er en grov tommelfingerregel, men den viser at SHAP-verdier kan **legges sammen og trekkes fra**, takket være additiviteten.

    ### 3.7 Beeswarm: mange lokale forklaringer i ett bilde

    Regner vi ut SHAP-verdier for **mange** punkter, kan vi tegne dem alle i ett **beeswarm-plott** (bisverm). Slik leser du det (notatene s. 73):

    - **Én rad per feature.** Radene er sortert etter **gjennomsnittlig absolutt SHAP-verdi**: den **viktigste** featuren står **øverst**. Viktig betyr at den flytter prediksjonene mye, altså at radens punkter er **bredest spredt**.
    - **Hvert punkt er ett datapunkt** (én passasjer, ett hus).
    - **Den vannrette aksen er SHAP-verdien.** Til **høyre** for den loddrette streken ved $0$: featuren **trekker prediksjonen opp** sammenlignet med gjennomsnittsprediksjonen. Til **venstre**: trekker den **ned**.
    - **Fargen er featurens verdi** for det punktet: **rød = høy**, **blå = lav**, lilla = midt imellom.

    Så **rød til høyre** betyr «høy verdi gir høyere prediksjon». **Rød til venstre** betyr «høy verdi gir lavere prediksjon».
    """)
    return


@app.cell(hide_code=True)
def _(X_house, background, house_model, house_names):
    _X_explain = X_house[:250]
    _, _shap_vals = shap_many(house_model.predict, _X_explain, background)
    mo.vstack([
        beeswarm_figure(_shap_vals, _X_explain, house_names, "Beeswarm for boligmodellen (250 hus, eksakte SHAP-verdier)"),
        mo.md(r"""
    *Figur 5.* Hvert punkt er ett hus. `MedInc` står øverst og har bredest spredning, så den er viktigst. Rødt (høy inntekt) ligger til høyre: høy inntekt trekker verdien **opp**. Blått til venstre: lav inntekt trekker **ned**. `HouseAge` er motsatt av det du kanskje gjetter: røde (gamle hus) til høyre. Se på `AveRooms`: de røde punktene (mange rom) ligger til høyre, men også noen blå (få rom), mens de lilla (middels) ligger rundt null. Både små og store boliger kan trekke opp. Sammenhengen er **ikke monoton** (ikke «jo mer, jo bedre»). Det fant du også for `AveRooms` i prosjekt 4 med `shap.plots.scatter`.
    """),
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    **Fra lokalt til globalt.** Et beeswarm-plott (og et søylediagram over gjennomsnittlig $|\phi_j|$, `shap.plots.bar` i prosjekt 4) gir et **globalt** bilde av modellen. Men husk at bildet er **satt sammen av lokale forklaringer**, og at det bare beskriver modellen i de punktene du har regnet på (notatene s. 74).

    **Eksamensfiguren.** Figur 6 er en gjenskaping av beeswarm-plottet fra eksamen 2024, oppgave 35. Modellen predikerer overlevelse på Titanic. Featurene er min–maks-skalert, slik at `Sex` er $0$ eller $1$ og `Pclass` er $0$ (1. klasse), $0{,}5$ (2. klasse) eller $1$ (3. klasse). Prøv å lese den selv. Eksamensspørsmålene kommer i eksamenstreningen til slutt (E2 og E3).
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack([
        titanic_beeswarm_figure(),
        mo.md(r"""
    *Figur 6.* Beeswarm for en Titanic-modell, tegnet etter figuren i eksamen 2024, oppgave 35 (punktene er laget for å ligne, ikke regnet ut fra en modell). Et eksempel som ikke blir spurt om: på `Age`-raden ligger de blå punktene (lav alder, altså barn) langt til høyre. Å være barn trakk overlevelsessannsynligheten tydelig **opp**. Røde punkter (eldre) ligger stort sett litt til venstre.
    """),
    ])
    return


@app.cell(hide_code=True)
def _():
    exam_trap(r"Et beeswarm-plott viser **hvor mye og i hvilken retning** en feature flytter prediksjonen **sammenlignet med gjennomsnittet**. Det viser **ikke** den absolutte prediksjonen: «høy Pclass gir lav sannsynlighet for overlevelse» er for sterkt, for en kvinne på 3. klasse kan fortsatt få høy sannsynlighet fordi `Sex` trekker opp. Det viser heller **ikke** sammenhenger **mellom** features («passasjerer med høy Pclass har ofte lav Sex» kan ikke leses ut av plottet), og ingenting skjer «alltid». Og pass på fargene: **rød til venstre = høy verdi trekker ned**.")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 3.8 Explainers: KernelExplainer, TreeExplainer og DeepExplainer

    I praksis bruker du biblioteket `shap` (det er ikke installert her, så koden vises bare som tekst). Mønsteret er alltid det samme: lag en *explainer* med modellen og bakgrunnsdata, regn ut SHAP-verdier, og plott:

    ```python
    import shap

    explainer = shap.TreeExplainer(regressor, data=X_train)     # trær og skoger
    shap_values = explainer.shap_values(X_test)                 # én rad per punkt, én kolonne per feature

    shap.force_plot(explainer.expected_value, shap_values[6, :], X_test.iloc[6], matplotlib=True)
    shap.plots.beeswarm(explainer(X_test))                      # globalt bilde

    # Prosjekt 4:
    explainer = shap.Explainer(linear_model, background)        # velger riktig explainer selv
    shap.plots.waterfall(explainer(houseA)[0])
    ```

    `explainer.expected_value` er $\phi_0$. Det finnes flere explainers for ulike modeller (notatene s. 73):

    | Explainer | Virker på | Slik regner den | Modellagnostisk? |
    |---|---|---|---|
    | `KernelExplainer` | **alle** modeller | Trekker tilfeldige koalisjoner og tilpasser en lineær modell. Tilnærmet, og treg. | Ja |
    | `TreeExplainer` | trær og skoger (beslutningstre, random forest, boosting) | Utnytter **trestrukturen** (notatbok 06). Gir **eksakte** SHAP-verdier i polynomisk tid, altså raskt. | Nei |
    | `DeepExplainer` | nevrale nett | Bruker **backpropagation** (notatbok 07) for å tilnærme SHAP-verdiene raskt. | Nei |
    | `GradientExplainer` | nevrale nett | Bruker **gradientene** i nettet direkte. | Nei |

    **Så hvorfor kalles SHAP modellagnostisk?** Fordi selve **størrelsen** som regnes ut, Shapley-verdien med $v(S)$ fra input og output, er definert **uten** å se inni modellen. `TreeExplainer` og `DeepExplainer` er bare **raskere måter å regne ut** (eller tilnærme) den samme størrelsen for bestemte modelltyper. Sammenlign med å regne ut et areal: du kan telle ruter (virker alltid) eller bruke en formel for sirkler (raskere, men bare for sirkler). Arealet er det samme. Derfor sier notatene at SHAP er modellagnostisk, selv om noen explainers strengt tatt er modellspesifikke.

    I prosjekt 4 spurte oppgaven: «Hvorfor er `DeepExplainer` ikke en modellagnostisk metode?» Svaret er at den bare virker på nevrale nett, fordi den bruker lagene og gradientene i nettet. `KernelExplainer` trenger bare input og output.

    ### 3.9 Image SHAP: superpiksler, og snarveien du fant i prosjekt 4

    SHAP virker på alle datatyper. Et bilde er et rutenett av piksler, og hver piksel er en feature. Men et ekte bilde har tusenvis til millioner av piksler. $2^{\text{millioner}}$ koalisjoner er umulig, og viktigheten til én enkelt piksel er heller ikke særlig meningsfull.

    **Image SHAP** deler derfor bildet inn i **superpiksler** (*superpixels*): grupper av piksler som behandles som **én** spiller. Notatene (s. 75) forklarer det med spillere: har du spillerne $1,\dots,9$, kan du regne Shapley-verdier for de tre gruppene $[1,2,3]$, $[4,5,6]$ og $[7,8,9]$, altså bare tre verdier. Modellene bak Image SHAP er **ikke pensum**. Du skal bare forstå hva verdiene betyr.

    **Snarveien i prosjekt 4.** Oppgaveteksten skjulte et triks i koden («Super secret AI stuff. Just ignore this»): 1000 treningsbilder fikk en **hvit strek øverst** og fikk alle merkelappen **5**. Nettet lærte at «hvit strek = 5». Testnøyaktigheten så helt normal ut (omtrent 94 %), så ingen ville merket noe. Men da du ga nettet et bilde av en **2** med hvit strek (`encrypted_image`), svarte det **5 med 99,7 %**. `DeepExplainer` avslørte grunnen: pikslene i streken var sterkt **røde** for klassen 5. Modellen var sikker av feil grunn, en **snarvei** (*shortcut*), som husky-og-ulv-eksempelet i del 1.1. Det er hovedgrunnen til at XAI finnes: en høy testnøyaktighet forteller ikke **hva** modellen har lært.

    Figur 7 gjenskaper historien i liten skala. Vi har laget en leketøysmodell for «er dette en 5?» med den samme innebygde snarveien, og regner ut **eksakte** SHAP-verdier for $3\times3=9$ superpiksler. En fraværende superpiksel blir svart (bakgrunnen er et svart bilde).
    """)
    return


@app.cell(hide_code=True)
def _():
    _fig, _phi0, _phi, _p = superpixel_figure()
    mo.vstack([
        _fig,
        mo.md(rf"""
    *Figur 7.* (a) Et 12×12-bilde av en «2» med en hvit strek i øverste rad. De oransje linjene deler bildet i 9 superpiksler. Modellen sier «5» med sannsynlighet ${tex(_p, 3)}$, men bare ${tex(float(toy_p5(digit_images()[1], digit_images()[2])), 4)}$ uten streken. (b) SHAP-verdien til hver superpiksel for klassen «5». De tre øverste, der streken ligger, er sterkt **røde**: de er grunnen til svaret. Superpikslene med de delene som skiller en 2 fra en 5 (oppe til høyre, nede til venstre), er svakt **blå**. Kontroll: $\phi_0+\sum\phi={tex(_phi0, 3)}+{tex(_phi.sum(), 3)}={tex(_phi0 + _phi.sum(), 3)}$, som er prediksjonen.
    """),
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 3.10 SHAP for tekst

    For en språkmodell er spillerne **ordene** (eller ordbitene, kalt *tokens*) i setningen. SHAP-verdien til et ord sier hvor mye det dytter modellen mot en klasse, for eksempel følelsen «sinne». Notatene (s. 75–76) bruker en ferdigtrent transformer-modell for følelsesanalyse. Du trenger **ikke** kunne noe om transformere. Koden ligner på den for tabeller:

    ```python
    explainer = shap.Explainer(model)                  # model = ferdigtrent språkmodell
    shap_values = explainer(data["text"][0:3])         # tre setninger
    shap.plots.text(shap_values[:, :, "anger"])        # farg ordene for klassen "anger"
    ```
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack([
        text_shap_figure(),
        mo.md(r"""
    *Figur 8.* Slik ser SHAP for tekst ut (tallene er laget for å illustrere). Rødt dytter mot «sinne», blått bort fra det. I første setning er «sint» den klart viktigste spilleren, og «trege» hjelper litt. I andre setning trekker «glad» kraftig bort fra sinne. Småord som «jeg» og «er» har nesten ingenting å si.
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
    quiz_3_1 = mc_quiz(
        {
            "Modellens gjennomsnittsprediksjon over bakgrunnsdatasettet": r"Riktig. $\phi_0=v(\varnothing)=\mathbb E[f(X)]$, det modellen spår «uten informasjon» om punktet (notatene s. 73).",
            "Gjennomsnittet av de sanne target-verdiene y i treningsdataene": r"Nesten, men det er **modellens prediksjoner** som snittes, ikke fasiten. SHAP forklarer modellen, ikke dataene. For en god modell er tallene ofte nær hverandre, men de er ikke det samme.",
            "Modellens prediksjon for punktet vi forklarer": r"Det er $f(\mathbf x^*)$, toppen av waterfall-plottet. $\phi_0$ er startpunktet nederst.",
            "Summen av SHAP-verdiene til alle featurene": r"Summen av SHAP-verdiene er $f(\mathbf x^*)-\phi_0$, avstanden fra startpunktet til prediksjonen.",
        },
        correct="Modellens gjennomsnittsprediksjon over bakgrunnsdatasettet",
    )
    calc_3_2 = mo.ui.number(label="f(x*) =")
    calc_3_3 = mo.ui.number(label="φ =")
    quiz_3_4 = mc_quiz(
        {
            "Vi fyller inn fraværende features med verdier fra andre punkter, som om featurene var uavhengige, og kan få kombinasjoner som aldri finnes": r"Riktig. Antakelsen om uavhengige features gjør at bakgrunnsdataene kan gi urealistiske punkter, og prediksjonene der er ikke til å stole på (notatene s. 73).",
            "SHAP kan ikke regnes ut når features er korrelerte": r"Det går helt fint å regne ut. Problemet er at svaret kan bli **misvisende**.",
            "Korrelerte features får alltid SHAP-verdi 0": r"Det finnes ingen slik regel. Korrelerte features kan få store SHAP-verdier.",
            "Bakgrunnsdatasettet må da være hele treningssettet": r"Størrelsen på bakgrunnen løser ikke problemet. Alle radene kombineres fortsatt med $\mathbf x^*$ som om featurene var uavhengige.",
        },
        correct="Vi fyller inn fraværende features med verdier fra andre punkter, som om featurene var uavhengige, og kan få kombinasjoner som aldri finnes",
    )
    quiz_3_5 = mc_quiz(
        {
            "Høy inntekt trekker boligverdien opp sammenlignet med gjennomsnittsprediksjonen": r"Riktig. Rød = høy verdi, høyre = positiv SHAP-verdi = trekker opp.",
            "De fleste husene i dataene har høy inntekt": r"Plottet viser ikke hvor mange som har høy eller lav inntekt. Det viser hvordan **verdien** påvirker prediksjonen.",
            "Hus med høy inntekt er alltid de dyreste": r"«Alltid» er et faresignal. SHAP viser bidraget fra én feature; andre features kan trekke ned.",
            "MedInc er korrelert med HouseAge": r"Et beeswarm-plott viser ikke sammenhenger mellom features.",
        },
        correct="Høy inntekt trekker boligverdien opp sammenlignet med gjennomsnittsprediksjonen",
    )
    quiz_3_6 = mc_quiz(
        {
            "Fordi et bilde har for mange piksler til å regne med hver piksel som spiller, og én piksel alene er lite meningsfull": r"Riktig. $2^{\text{antall piksler}}$ koalisjoner er umulig. Superpiksler gjør antall spillere lite, og grupper av piksler gir mer mening for oss.",
            "Fordi SHAP bare virker på svart-hvitt-bilder": r"SHAP virker på alle bilder (figur 35 i notatene viser fargebilder). Superpiksler handler om antall spillere.",
            "Fordi superpiksler gjør modellen mer treffsikker": r"Superpiksler endrer ikke modellen. De brukes bare i **forklaringen**.",
            "Fordi DeepExplainer krever at bildet er delt i ni deler": r"Det finnes ingen slik regel. Antall og form på superpiksler velger du.",
        },
        correct="Fordi et bilde har for mange piksler til å regne med hver piksel som spiller, og én piksel alene er lite meningsfull",
    )
    return calc_3_2, calc_3_3, quiz_3_1, quiz_3_4, quiz_3_5, quiz_3_6


@app.cell(hide_code=True)
def _(quiz_3_1):
    quiz_block(r"**Spørsmål 3.1.** Hva er $\phi_0$ (basisverdien, `explainer.expected_value`) i SHAP?", quiz_3_1)
    return


@app.cell(hide_code=True)
def _(calc_3_2):
    calc_block(
        r"""**Spørsmål 3.2.** En modell for boligverdi har $\phi_0=2{,}07$. For et hus er SHAP-verdiene $\phi_{\text{MedInc}}=+0{,}90$, $\phi_{\text{HouseAge}}=-0{,}25$ og $\phi_{\text{AveRooms}}=+0{,}10$. Hva predikerer modellen for huset?""",
        calc_3_2, 2.82, 0.005,
        r"""
    Additivitet (likning 121): $f(\mathbf x^*)=\phi_0+\sum_j\phi_j$.

    $$f(\mathbf x^*)=2{,}07+0{,}90-0{,}25+0{,}10=2{,}82 .$$
    """,
        hint="Start i φ₀ og legg til alle SHAP-verdiene, med fortegn.",
    )
    return


@app.cell(hide_code=True)
def _(calc_3_3):
    calc_block(
        r"""**Spørsmål 3.3.** En **lineær** modell har koeffisienten $w=0{,}4$ for `MedInc`. Gjennomsnittet av `MedInc` i bakgrunnsdataene er $3{,}9$. Hva er SHAP-verdien til `MedInc` for et hus med `MedInc` $=6{,}0$?""",
        calc_3_3, 0.84, 0.005,
        r"""
    For en lineær modell er $\phi_j=w_j(x^*_j-\bar x_j)$ (del 3.4):

    $$\phi=0{,}4\cdot(6{,}0-3{,}9)=0{,}4\cdot2{,}1=0{,}84 .$$

    Svarte du $2{,}4$? Da regnet du $w\cdot x^*$. SHAP måler bidraget **sammenlignet med gjennomsnittet**, så det er avviket $x^*-\bar x$ som teller.
    """,
        hint="Det er avviket fra gjennomsnittet som ganges med koeffisienten.",
    )
    return


@app.cell(hide_code=True)
def _(quiz_3_4):
    quiz_block(r"**Spørsmål 3.4.** Hvorfor kan SHAP gi misvisende forklaringer når to features er sterkt korrelerte?", quiz_3_4)
    return


@app.cell(hide_code=True)
def _(quiz_3_5):
    quiz_block(r"**Spørsmål 3.5.** I figur 5 ligger de røde punktene for `MedInc` til høyre. Hva betyr det?", quiz_3_5)
    return


@app.cell(hide_code=True)
def _(quiz_3_6):
    quiz_block(r"**Spørsmål 3.6.** Hvorfor deler Image SHAP bildet inn i superpiksler?", quiz_3_6)
    return


@app.function(hide_code=True)
def lime_f(x):
    """The 'black box' f for the LIME demo: a wavy curve on [0, 10]."""
    return 1.5 * np.sin(1.2 * x) + 0.3 * x


@app.function(hide_code=True)
def lime_f_slope(x):
    """The true slope f'(x), to compare the LIME explanation with."""
    return 1.8 * np.cos(1.2 * x) + 0.3


@app.function(hide_code=True)
def lime_1d(x0, width, seed, n=25):
    """LIME in 1D. Step 2: sample n points over the whole data range; step 3: label them with f;
    step 1: weight π_x(z) = exp(−(z − x0)² / width²); step 4: weighted least squares line g.
    Returns (z, f(z), weights, intercept at x0, slope)."""
    rng = np.random.default_rng(seed)
    z = rng.uniform(0, 10, n)
    fz = lime_f(z)
    w = np.exp(-((z - x0) ** 2) / width**2)
    A = np.c_[np.ones(n), z - x0]
    AtW = A.T * w
    coef = np.linalg.solve(AtW @ A + 1e-6 * np.eye(2), AtW @ fz)
    return z, fz, w, coef[0], coef[1]


@app.function(hide_code=True)
def lime_figure(x0, width, seed):
    """(a) f, the weighted samples and the LIME line g around x0. (b) The slope of g in 30 runs."""
    z, fz, w, a, b = lime_1d(x0, width, seed)
    fig = Figure(figsize=(10.6, 4.3), layout="constrained")
    ax, ax2 = fig.subplots(1, 2, width_ratios=[2.1, 1])
    xs = np.linspace(0, 10, 400)
    ax.plot(xs, lime_f(xs), color="#52514e", lw=2, label="modellen f (svart boks)")
    ax.scatter(z, fz, s=12 + 140 * w, color=COLORS[1], alpha=0.25 + 0.75 * w, lw=0, zorder=3,
               label="nabopunkter z, merket med f(z)")
    half = min(2.2, 2.5 * width)
    xl = np.linspace(max(0, x0 - half), min(10, x0 + half), 50)
    ax.plot(xl, a + b * (xl - x0), color=COLORS[0], lw=2.5, label="LIME-forklaring g")
    ax.plot(xl, lime_f(x0) + lime_f_slope(x0) * (xl - x0), color=COLORS[2], lw=1.5, ls="--",
            label="sann helning i x (tangent)")
    ax.scatter([x0], [lime_f(x0)], s=90, color="#0b0b0b", zorder=5, marker="*")
    bump = np.exp(-((xs - x0) ** 2) / width**2)
    ax.fill_between(xs, -3, -3 + 0.9 * bump, color=COLORS[1], alpha=0.25, lw=0)
    ax.text(x0, -2.0, "π_x (vekt)", ha="center", fontsize=9, color=COLORS[1])
    ax.set_ylim(-3, 5)
    ax.set_xlim(0, 10)
    ax.set_xlabel("feature x")
    ax.set_ylabel("prediksjon")
    ax.set_title(f"(a) LIME rundt x = {x0:g}, bredde {width:g}, kjøring {seed}".replace(".", ","))
    ax.legend(loc="upper left", fontsize=8.5)

    slopes = np.array([lime_1d(x0, width, s)[4] for s in range(1, 31)])
    jit = np.random.default_rng(0).uniform(-0.15, 0.15, 30)
    ax2.scatter(jit, slopes, color=COLORS[0], alpha=0.6, s=28, lw=0)
    ax2.scatter([0], [b], color=COLORS[1], s=90, zorder=4, label="denne kjøringen")
    ax2.axhline(lime_f_slope(x0), color=COLORS[2], ls="--", lw=1.5, label="sann helning")
    ax2.set_xlim(-0.6, 0.6)
    ax2.set_xticks([])
    ax2.set_ylim(min(-2.5, slopes.min() - 0.2), max(2.5, slopes.max() + 0.2))
    ax2.set_ylabel("helningen til g (forklaringen)")
    ax2.set_title("(b) Samme punkt, 30 kjøringer")
    ax2.legend(loc="lower center", fontsize=8.5)
    n_eff = w.sum() ** 2 / max((w**2).sum(), 1e-12)
    return fig, b, slopes.std(), n_eff


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Del 4: LIME

    ## 4. LIME: en enkel modell som etterligner den kompliserte, lokalt

    ### 4.1 Jorden er flat i bakgården din

    En **surrogatmodell** (*surrogate model*) er en modell som erstatter en annen. I XAI lager vi en **tolkbar** modell $g$ som etterligner den kompliserte modellen $f$ vi vil forklare. Det vanligste er en **lokal** surrogatmodell: $g$ skal bare ligne $f$ i et lite **nabolag** rundt punktet vi vil forklare.

    Notatene (s. 77) bruker dette bildet: vi vet at jorden er rund, men i hagen din er bakken flat nok til at du kan bruke vanlig plangeometri. En komplisert $f$ kan på samme måte oppføre seg nesten **lineært** hvis du bare ser på et lite nok område. Metaforen sprekker hvis du zoomer for langt ut (da merker du krumningen), eller hvis du står ved en klippekant (da er ikke engang et lite område flatt).

    Metoden heter **LIME**, kort for *Local Interpretable Model-agnostic Explanations* (2016). Det var forfatterne av LIME som avslørte at husky-og-ulv-modellen i del 1.1 så på snøen.

    ### 4.2 De fem stegene

    1. **Velg punktet** $x$ som skal forklares, og definer et nabolag med en **vektfunksjon** $\pi_x$ som gir punkter nær $x$ høy vekt og punkter langt unna lav vekt. Et vanlig valg er $\pi_x(z)=e^{-d(x,z)^2/\sigma^2}$, der $d(x,z)$ er avstanden og $\sigma$ er **bredden** på nabolaget.
    2. **Lag $n$ tilfeldige punkter** $z_i$. For tabelldata trekkes de typisk fra en normalfordeling basert på statistikken til treningsdataene.
    3. **Merk punktene med modellen**: label $=f(z_i)$. **Ikke** target-verdier fra dataene! Hele poenget er at $g$ skal etterligne **modellen** $f$, ikke virkeligheten. De nye punktene er dessuten oppdiktet og har ingen fasit. Tenk på en parodist som skal herme etter en kjendis: hun lytter til **kjendisen**, ikke til hva som hadde vært riktig å si.
    4. **Tilpass en tolkbar modell** $g$ fra en klasse $G$ av enkle modeller (for eksempel lineære modeller eller små beslutningstrær) til de **vektede** punktene.
    5. **Bruk $g$ som forklaring.** Er $g$ lineær, leser du koeffisientene: «rundt dette punktet øker prediksjonen med 0,4 for hver ekstra enhet av feature 1».

    ### 4.3 Målet: likne $f$, men holde $g$ enkel

    Formelt løser LIME (notatene, likning 122):

    $$
    \arg\min_{g\in G}\ L(f,g,\pi_x)+\Omega(g).
    $$

    - $\arg\min_{g\in G}$: finn den modellen $g$ blant de enkle modellene $G$ som gjør uttrykket minst (`00_forkunnskaper.py`, del 6.2).
    - $L(f,g,\pi_x)$: **tapet**, hvor dårlig $g$ etterligner $f$ i nabolaget, vektet med $\pi_x$. Et vanlig valg er en vektet kvadratsum $\sum_i\pi_x(z_i)\bigl(f(z_i)-g(z_i)\bigr)^2$, som MSE fra notatbok 04, bare med vekter.
    - $\Omega(g)$: **kompleksiteten** til $g$, for eksempel antall features med koeffisient ulik null, eller dybden på et tre.

    Det er en avveining mellom **trofast** (lite $L$) og **forståelig** (lite $\Omega$), altså de to kravene til en god forklaring fra del 1.3.

    ### 4.4 Prøv selv: LIME på en kurve

    Modellen $f$ er en bølgete kurve med én feature. Vi forklarer den rundt punktet $x$ (stjernen). LIME trekker 25 tilfeldige punkter over hele området, merker dem med $f$, vekter dem med $\pi_x$ (store, mørke punkter teller mest) og tilpasser en rett linje $g$. **Helningen til $g$ er forklaringen**: «rundt $x$ øker prediksjonen med så mye per enhet». Den grønne stiplede linjen er den sanne helningen, fasiten vi håper på.

    Prøv dette:

    1. Start med bredde $0{,}5$. Ligger den blå linjen nær den grønne?
    2. Øk bredden til $4$–$5$. Nå blir $g$ en linje gjennom **hele** kurven, og helningen kan få feil fortegn. Forklaringen er ikke lenger lokal, og ikke trofast.
    3. Sett bredden ned til $0{,}15$ og bytt kjøring. Nå er det bare noen få punkter nær $x$, og forklaringen hopper fra kjøring til kjøring (se panel b).
    4. Flytt $x$ til en topp (for eksempel $x\approx1{,}4$). Der er den sanne helningen nær $0$.
    """)
    return


@app.cell(hide_code=True)
def _():
    lime_x0 = mo.ui.slider(0.5, 9.5, step=0.1, value=3.0, label="**Punktet x** som forklares", show_value=True)
    lime_width = mo.ui.slider(0.15, 5.0, step=0.05, value=0.5, label="**Bredde** på nabolaget (σ i π_x)", show_value=True)
    lime_seed = mo.ui.slider(1, 30, step=1, value=1, label="**Kjøring nr.** (nye tilfeldige punkter)", show_value=True)
    return lime_seed, lime_width, lime_x0


@app.cell(hide_code=True)
def _(lime_seed, lime_width, lime_x0):
    _fig, _b, _sd, _neff = lime_figure(lime_x0.value, lime_width.value, lime_seed.value)
    _true = lime_f_slope(lime_x0.value)
    _err = abs(_b - _true)
    if lime_width.value >= 2.5:
        _msg, _kind = (f"**Nabolaget er stort.** Forklaringen er en linje gjennom nesten hele kurven, ikke rundt punktet. LIME sier helning ${tex(_b, 2)}$, men den sanne helningen er ${tex(_true, 2)}$. En forklaring som ikke er lokal, er ikke trofast mot $f$ rundt $x$.", "warn")
    elif _neff < 3.5:
        _msg, _kind = (f"**Nabolaget er lite.** Bare omtrent ${tex(_neff, 1)}$ punkter teller noe særlig. LIME sier ${tex(_b, 2)}$ (sann: ${tex(_true, 2)}$). Bytt kjøring: forklaringen varierer mye, standardavviket over 30 kjøringer er ${tex(_sd, 2)}$.", "warn")
    else:
        _msg, _kind = (f"LIME sier at prediksjonen endres med ${tex(_b, 2)}$ per enhet rundt $x$. Den sanne helningen er ${tex(_true, 2)}$ (avvik ${tex(_err, 2)}$). Omtrent ${_neff:.0f}$ punkter teller i tilpasningen, og standardavviket over 30 kjøringer er ${tex(_sd, 2)}$.", "success" if _err < 0.4 else "info")
    mo.vstack([
        mo.hstack([lime_x0, lime_width, lime_seed], justify="start", gap=1.5, wrap=True),
        _fig,
        mo.callout(mo.md(_msg), kind=_kind),
        mo.md(r"""
    *Figur 9.* (a) Den grå kurven er modellen $f$. De oransje punktene er de tilfeldige nabopunktene, merket med $f$; jo større og mørkere, jo høyere vekt $\pi_x$ (den oransje haugen nederst viser vektfunksjonen). Den blå linjen er LIME-forklaringen $g$, og den grønne stiplede er den sanne helningen. (b) Helningen til $g$ i 30 kjøringer med samme $x$ og bredde: jo mer spredning, jo mindre kan du stole på én enkelt kjøring.
    """),
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 4.5 Svakheter, og hva LIME **ikke** er

    Notatene (s. 77) nevner tre forbehold. Du så alle tre i figur 9:

    1. **Forklaringen avhenger av hvordan nabolaget $\pi_x$ defineres.** Ulik bredde gir ulik forklaring.
    2. **Ingen garanti for at $g$ er en god surrogat** for $f$. Kvaliteten må sjekkes i praksis, for eksempel ved å se hvor godt $g$ treffer $f$ i nabolaget.
    3. **Ulike kjøringer kan gi ulike forklaringer**, fordi nabopunktene trekkes tilfeldig.

    Og så det eksamen spurte om: **LIME er lokal.** Den forklarer **ett** punkt. Den gir **ikke** globale feature importances, den gjør ikke modellen $f$ enklere, og den **erstatter** ikke modellen. $f$ brukes fortsatt til prediksjonene; $g$ brukes bare til å forklare én av dem.

    **Koden** fra notatene (s. 77–78), med Titanic-passasjerene Jack og Rose:

    ```python
    from lime.lime_tabular import LimeTabularExplainer

    lime_classifier = LimeTabularExplainer(X_train, feature_names=features, mode="classification")
    X_jack = np.array([3, 1, 21])            # Pclass, Sex, Age
    exp_lime = lime_classifier.explain_instance(X_jack, classifier.predict_proba, num_features=3)
    ```

    Legg merke til at `explain_instance` får **ett** punkt (`X_jack`) og **modellens** prediksjonsfunksjon (`classifier.predict_proba`), ikke `y_train`. Det er steg 1 og steg 3.

    **SHAP og LIME side om side:**

    | | SHAP | LIME |
    |---|---|---|
    | Idé | Rettferdig fordeling av prediksjonen (spillteori) | Enkel modell som etterligner $f$ lokalt |
    | Lokal eller global? | Lokal, kan settes sammen til et globalt bilde | Lokal |
    | Modellagnostisk? | Ja (via `KernelExplainer`) | Ja |
    | Garantier | Effektivitet: $\phi_0+\sum\phi_j=f(\mathbf x^*)$, og de fire aksiomene | Ingen formell garanti |
    | Tilfeldighet | Eksakt for små problemer; tilnærmet ellers | Tilfeldige nabopunkter |
    """)
    return


@app.cell(hide_code=True)
def _():
    exam_trap(r"«LIME produserer globale feature importances for en hvilken som helst modell» er **feil** (eksamen 2024, oppgave 34). LIME tilpasser en tolkbar modell i nabolaget rundt **ett** datapunkt. Det er også feil at LIME «erstatter nevrale nett med beslutningstrær» eller «minimerer kompleksiteten til modellen»: det er $g$ som holdes enkel, ikke $f$.")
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
            "Modellens prediksjoner f(zᵢ)": r"Riktig. $g$ skal etterligne **modellen**, så nabopunktene merkes med $f$ (steg 3).",
            "De sanne target-verdiene fra treningsdataene": r"Nabopunktene er nye, oppdiktede punkter. De **har** ingen target-verdier. Og selv om de hadde det, skal LIME forklare modellen, ikke virkeligheten.",
            "Target-verdien til det nærmeste punktet i treningsdataene": r"Da ville $g$ etterlignet dataene, ikke modellen. En forklaring skal være trofast mot **modellen**.",
            "Prediksjonene fra den enkle modellen g": r"$g$ er det vi skal **tilpasse**. Vi kan ikke bruke $g$ til å lage sine egne labels.",
        },
        correct="Modellens prediksjoner f(zᵢ)",
    )
    quiz_4_2 = mc_quiz(
        {
            "g blir en tilpasning til hele datasettet, og forklaringen er ikke lenger trofast rundt punktet": r"Riktig. Med svært bredt nabolag får alle punkter omtrent samme vekt, og $g$ blir en global linje. Den kan til og med få feil fortegn lokalt (prøv bredde 5 i figur 9).",
            "Forklaringen blir mer nøyaktig, fordi flere punkter brukes": r"Flere punkter gir mindre tilfeldig variasjon, men $g$ forklarer da et mye større område enn punktet. Det er ikke det vi spurte om.",
            "LIME gir da globale feature importances som er garantert riktige": r"LIME gir ingen garantier, og en rett linje gjennom en bølgete kurve er ingen god global forklaring heller.",
            "Ingenting, bredden påvirker bare hvor mange punkter som trekkes": r"Bredden påvirker **vektene** $\pi_x$, og dermed hvilken $g$ som passer best. Det så du i figur 9.",
        },
        correct="g blir en tilpasning til hele datasettet, og forklaringen er ikke lenger trofast rundt punktet",
    )
    quiz_4_3 = mc_quiz(
        {
            "Nabopunktene trekkes tilfeldig, så hver kjøring tilpasser g til litt andre punkter": r"Riktig. Det er en av LIMEs kjente svakheter (notatene s. 77).",
            "Modellen f endrer seg mellom kjøringene": r"$f$ er ferdig trent og gir samme svar for samme input. Det er nabopunktene som er forskjellige.",
            "LIME er en global metode, og globale metoder varierer alltid": r"LIME er **lokal**. Og variasjonen kommer fra tilfeldig trekning, ikke fra lokal/global.",
            "Det er en feil i koden; LIME skal alltid gi samme svar": r"Det er forventet oppførsel. Vil du ha samme svar hver gang, må du låse det tilfeldige frøet (`random_state`), men da har du bare valgt én av mange mulige forklaringer.",
        },
        correct="Nabopunktene trekkes tilfeldig, så hver kjøring tilpasser g til litt andre punkter",
    )
    return quiz_4_1, quiz_4_2, quiz_4_3


@app.cell(hide_code=True)
def _(quiz_4_1):
    quiz_block(r"**Spørsmål 4.1.** I steg 3 av LIME lager vi labels for de tilfeldige nabopunktene $z_i$. Hva brukes som label?", quiz_4_1)
    return


@app.cell(hide_code=True)
def _(quiz_4_2):
    quiz_block(r"**Spørsmål 4.2.** Hva skjer hvis du gjør nabolaget (bredden i $\pi_x$) veldig stort?", quiz_4_2)
    return


@app.cell(hide_code=True)
def _(quiz_4_3):
    quiz_block(r"**Spørsmål 4.3.** Du kjører LIME to ganger på samme punkt og samme modell, og får litt ulike koeffisienter. Hvorfor?", quiz_4_3)
    return


@app.function(hide_code=True)
def cav_figure():
    """(a) A linear probe in a 2D activation space and the CAV orthogonal to its boundary.
    (b) Concept sensitivity for zebra images: the gradient of the zebra score · CAV, and the TCAV score."""
    rng = np.random.default_rng(3)
    concept = rng.normal([1.6, 1.4], 0.45, size=(40, 2))         # activations for «striper» images
    random_ = rng.normal([-0.6, -0.4], 0.75, size=(40, 2))      # activations for random images
    A = np.vstack([concept, random_])
    t = np.r_[np.ones(40), np.zeros(40)]
    probe = LogisticRegression().fit(A, t)
    w, b = probe.coef_[0], probe.intercept_[0]
    cav = w / np.linalg.norm(w)
    acc = probe.score(A, t)

    fig = Figure(figsize=(10.6, 4.4), layout="constrained")
    ax, ax2 = fig.subplots(1, 2)
    ax.scatter(*random_.T, color=INK_MUTED, s=22, alpha=0.7, label="tilfeldige bilder")
    ax.scatter(*concept.T, color=COLORS[3], s=26, alpha=0.9, label="bilder med striper")
    xs = np.linspace(-3, 3.5, 2)
    ax.plot(xs, -(w[0] * xs + b) / w[1], color="#52514e", lw=1.5, ls="--", label="lineær probe (beslutningsgrense)")
    p0 = np.array([0.5, -(w[0] * 0.5 + b) / w[1]])
    ax.annotate("", xy=p0 + 1.5 * cav, xytext=p0, arrowprops=dict(arrowstyle="-|>", color=COLORS[2], lw=3))
    ax.text(*(p0 + 1.6 * cav + np.array([0.05, 0.1])), "CAV $v_C^l$", color=COLORS[2], fontsize=11, fontweight="bold")
    ax.set_xlim(-3, 3.5)
    ax.set_ylim(-2.8, 3.2)
    ax.set_aspect("equal")
    ax.set_xlabel("aktivering, nevron 1 i lag l")
    ax.set_ylabel("aktivering, nevron 2 i lag l")
    ax.set_title(f"(a) Proben skiller striper fra tilfeldige\n(treffsikkerhet {acc:.0%}); CAV står vinkelrett på grensen".replace(".", ","), fontsize=11)
    ax.legend(loc="lower right", fontsize=8.5)

    zebra = rng.normal([0.6, 0.6], 1.0, size=(10, 2))
    grads = np.array([cav * 0.9 + rng.normal(0, 0.45, 2) for _ in range(10)])
    grads[[2, 7]] = -cav * 0.8 + rng.normal(0, 0.2, (2, 2))       # two images where stripes do not help
    grads = 0.9 * grads / np.linalg.norm(grads, axis=1, keepdims=True)   # same length, only the direction matters
    sens = grads @ cav
    for z, g, s in zip(zebra, grads, sens):
        col = COLORS[2] if s > 0 else COLORS[1]
        ax2.scatter(*z, color="#0b0b0b", s=22, zorder=3)
        ax2.annotate("", xy=z + 0.6 * g, xytext=z, arrowprops=dict(arrowstyle="-|>", color=col, lw=1.8))
    ax2.annotate("", xy=np.array([-2.2, -1.9]) + 1.2 * cav, xytext=(-2.2, -1.9),
                 arrowprops=dict(arrowstyle="-|>", color=COLORS[2], lw=3))
    ax2.text(-2.2, -2.35, "CAV-retningen", color=COLORS[2], fontsize=9.5)
    n_pos = int((sens > 0).sum())
    ax2.set_xlim(-3, 3.5)
    ax2.set_ylim(-2.8, 3.2)
    ax2.set_aspect("equal")
    ax2.set_xlabel("aktivering, nevron 1 i lag l")
    ax2.set_ylabel("aktivering, nevron 2 i lag l")
    ax2.set_title(f"(b) 10 sebrabilder: grønn pil = sebra-skåren øker\nmot striper. TCAV = {n_pos}/10 = {n_pos / 10:.1f}".replace(".", ","), fontsize=11)
    return fig


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Del 5: Konseptdeteksjon

    ## 5. Knus boksen og se inni

    SHAP og LIME dyttet på boksen fra utsiden. Nå åpner vi den. Konseptdeteksjon er **modellspesifikk**: den bruker aktiveringene og gradientene **inne i** et nevralt nett (notatbok 07), og virker derfor bare på slike modeller.

    ### 5.1 Hva kan modellen vite?

    Et nevralt nett behandler input **lag for lag**: $X\to Z_1\to Z_2$, der $Z_1$ og $Z_2$ er aktiveringene i to lag etter hverandre. Hvert lag avhenger bare av laget før. Fra informasjonsteorien kommer da **data processing inequality** (notatene, likning 123):

    $$I(X;Z_2)\le I(X;Z_1).$$

    $I$ er **gjensidig informasjon** (*mutual information*), et mål på hvor mye den ene variabelen forteller om den andre. Tenk på hviskeleken: en beskjed som sendes videre, kan bare miste detaljer, aldri få nye. Et senere lag kan aldri inneholde **mer** informasjon om input enn et tidligere lag. Teoremet sier bare at informasjonen **ikke øker**, ikke at den alltid minker.

    **Minimum Description Length** (MDL) sier at den beste modellen er den som gir den **korteste** samlede beskrivelsen av dataene. Å forstå er å komprimere: i stedet for å huske tallene $2, 4, 6, \dots, 1000$ husker du «partall opp til 1000». For XAI betyr det at vi bytter det uklare spørsmålet «hva vet modellen?» med det mer presise «**hvilken del av informasjonen i dataene bruker modellen?**». (Dette er bakgrunn; eksamen har ikke spurt om det.)

    ### 5.2 Konsepter er ikke features

    SHAP og LIME forklarer med **features**: kolonner som `Pclass` og `Age`, ord, piksler eller superpiksler. Men mennesker tenker i **konsepter** (*concepts*): «stripete», «skygge», «hjul» eller for bankdata «formue». Et konsept er ofte satt sammen av mange features på en komplisert måte. Viktig: dataene består **eksplisitt** av features, mens konsepter er **implisitte**. Alt kan være et konsept, så lenge vi kan finne data som viser det.

    ### 5.3 CAV: en retning i aktiveringsrommet

    Spørsmålet er: har nettet laget seg en egen «retning» for konseptet «striper» et sted inni seg? Vi kaller nettet $f$, og $f_l(\mathbf x)$ er aktiveringene i lag $l$ for input $\mathbf x$ (en vektor med ett tall per nevron). Oppskriften for en **konseptaktiveringsvektor** (*concept activation vector*, CAV) (notatene s. 78–79):

    1. **Samle probe-data:** bilder **med** konseptet (for eksempel striper) og **tilfeldige** bilder. Det er et vanlig binært klassifiseringsdatasett.
    2. **Send alle bildene gjennom nettet** og hent ut aktiveringene $f_l(\mathbf x)$ i lag $l$.
    3. **Tren en lineær klassifiseringsmodell** (for eksempel logistisk regresjon, notatbok 02) som skiller konsept-aktiveringene fra de tilfeldige. En slik modell kalles en **lineær probe** (*linear probe*). Ett lag om gangen.
    4. **Vektoren som står vinkelrett** (ortogonalt) på beslutningsgrensen og peker mot konseptdataene, er **CAV-en** $v_C^l$ for konsept $C$ i lag $l$. (For logistisk regresjon er det bare vektvektoren $\mathbf w$, normalisert.)

    Har proben **høy treffsikkerhet**, er konseptet (lineært) **representert** i laget: nettet har en «stripe-retning». CAV-er ble for eksempel brukt til å finne sjakkunnskap inne i AlphaZero.

    ### 5.4 TCAV: bruker modellen konseptet?

    At nettet **kjenner** striper, betyr ikke at det **bruker** striper når det sier «sebra». Det måler **TCAV** (*Testing with Concept Activation Vectors*).

    Tanken: ta et sebrabilde, og flytt aktiveringene i lag $l$ **litt** i stripe-retningen. Øker sebra-skåren? Da er bildet **positivt konseptsensitivt**. **TCAV-skåren** er **andelen** av sebrabildene der sebra-skåren øker. Er skåren for eksempel $0{,}8$, øker sebra-skåren for 8 av 10 sebrabilder når vi dytter mot striper. Konseptet betyr mye for klassen.

    Formlene (notatene, likning 124–125) er med for helhetens skyld. De har **ikke** vært spurt om på eksamen:

    $$S_{C,k,l}(\mathbf x)=\nabla h_{l,k}\bigl(f_l(\mathbf x)\bigr)\cdot v_C^l,\qquad \text{TCAVQ}_{C,k,l}=\frac{\bigl|\{\mathbf x\in X_k: S_{C,k,l}(\mathbf x)>0\}\bigr|}{|X_k|}.$$

    - $h_{l,k}$: resten av nettet, fra lag $l$ til skåren for klasse $k$ (her: sebra).
    - $\nabla h_{l,k}\cdot v_C^l$: den **retningsderiverte**: gradienten (fra backprop, notatbok 07) prikket med CAV-en. Positiv betyr «skåren øker hvis vi går mot konseptet».
    - $X_k$: alle input-ene i klasse $k$. TCAV-skåren teller hvor mange av dem som har positiv sensitivitet, og deler på antallet.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack([
        cav_figure(),
        mo.md(r"""
    *Figur 10.* (a) Aktiveringene i et lag (her bare to nevroner, så vi kan tegne dem). Den lineære proben (stiplet) skiller bilder med striper (gule) fra tilfeldige bilder (grå). CAV-en (grønn pil) står vinkelrett på grensen og peker mot stripene. (b) For hvert sebrabilde (svart punkt) viser pilen gradienten av sebra-skåren. Peker den omtrent samme vei som CAV-en (positivt prikkprodukt), er pilen grønn. For 8 av 10 bilder øker sebra-skåren mot striper, så TCAV-skåren er 0,8.
    """),
    ])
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
            "En vektor som står vinkelrett på beslutningsgrensen til en lineær probe trent på aktiveringene i et lag, og som peker mot konseptet": r"Riktig. Det er steg 4 i oppskriften (notatene s. 79).",
            "En ny feature som legges til i datasettet før treningen": r"Konseptdeteksjon er **post-hoc**: nettet er ferdig trent. CAV-en lages fra aktiveringene etterpå. Og konsepter er ikke features.",
            "Gradienten av tapet med hensyn på vektene i laget": r"Gradienten av tapet brukes i treningen (backprop). CAV-en kommer fra en **probe** på aktiveringene, ikke fra tapet.",
            "SHAP-verdien til konseptet": r"SHAP gir én verdi per feature. En CAV er en **retning** i aktiveringsrommet til et lag.",
        },
        correct="En vektor som står vinkelrett på beslutningsgrensen til en lineær probe trent på aktiveringene i et lag, og som peker mot konseptet",
    )
    calc_5_2 = mo.ui.number(label="TCAV =")
    quiz_5_3 = mc_quiz(
        {
            "Den bruker aktiveringene og gradientene inne i et nevralt nett": r"Riktig. Den «knuser boksen». Uten lag og gradienter finnes det ingen CAV.",
            "Den forklarer bare ett datapunkt": r"Det handler om lokal/global, ikke om spesifikk/agnostisk. TCAV-skåren gjelder dessuten en hel klasse.",
            "Den lages før modellen trenes": r"Konseptdeteksjon er post-hoc, som alle metodene i kurset.",
            "Den virker bare på tabelldata": r"Alle eksemplene i forelesningen var bilder. Konsepter kan finnes for alle datatyper.",
        },
        correct="Den bruker aktiveringene og gradientene inne i et nevralt nett",
    )
    return calc_5_2, quiz_5_1, quiz_5_3


@app.cell(hide_code=True)
def _(quiz_5_1):
    quiz_block(r"**Spørsmål 5.1.** Hva er en konseptaktiveringsvektor (CAV)?", quiz_5_1)
    return


@app.cell(hide_code=True)
def _(calc_5_2):
    calc_block(
        r"""**Spørsmål 5.2.** Du har 50 sebrabilder. For 42 av dem øker sebra-skåren når aktiveringene i lag $l$ flyttes litt i retning av CAV-en for «striper». Hva er TCAV-skåren?""",
        calc_5_2, 0.84, 0.005,
        r"""
    TCAV-skåren er andelen bilder i klassen med positiv konseptsensitivitet:

    $$\text{TCAV}=\frac{42}{50}=0{,}84 .$$

    Stripene betyr mye for hvordan nettet kjenner igjen sebraer.
    """,
        hint="Andel = antall med positiv sensitivitet delt på antall bilder i klassen.",
    )
    return


@app.cell(hide_code=True)
def _(quiz_5_3):
    quiz_block(r"**Spørsmål 5.3.** Hvorfor kalles konseptdeteksjon med CAV og TCAV en **modellspesifikk** metode?", quiz_5_3)
    return


@app.function(hide_code=True)
def ai_act_figure():
    """The AI Act's four risk levels as a pyramid, with what each level means and examples."""
    fig = Figure(figsize=(10.6, 4.8), layout="constrained")
    ax = fig.subplots()
    ax.set_xlim(0, 10.6)
    ax.set_ylim(0, 4.3)
    ax.axis("off")
    levels = [
        ("Minimal risiko", "ingen nye krav", "spamfilter, AI i dataspill", COLORS[2]),
        ("Begrenset risiko", "åpenhetsplikt", "chatboter må si at de er AI;\nKI-genererte bilder og deepfakes må merkes", COLORS[3]),
        ("Høy risiko", "tillatt, men strenge krav", "CV-sortering ved ansettelse, kredittvurdering,\neksamensvurdering, medisinsk utstyr", COLORS[1]),
        ("Uakseptabel risiko", "FORBUDT", "sosial poengsetting av borgere,\nmanipulering som utnytter sårbare grupper", COLORS[7]),
    ]
    h = 1.0
    for k, (name, rule, ex, col) in enumerate(levels):
        y0, y1 = 0.1 + k * h, 0.1 + (k + 1) * h
        half0, half1 = 2.4 * (1 - k / 4), 2.4 * (1 - (k + 1) / 4)
        cx = 2.6
        ax.add_patch(Polygon([[cx - half0, y0], [cx + half0, y0], [cx + half1, y1], [cx - half1, y1]],
                             closed=True, fc=col, ec="white", lw=2, alpha=0.9))
        ax.text(5.4, (y0 + y1) / 2 + 0.18, f"{name}: {rule}", ha="left", va="center", fontsize=11, color=col, fontweight="bold")
        ax.text(5.4, (y0 + y1) / 2 - 0.16, ex, ha="left", va="top", fontsize=9, color="#52514e")
        ax.plot([cx + (half0 + half1) / 2 + 0.1, 5.3], [(y0 + y1) / 2 + 0.18] * 2, color="#c3c2b7", lw=1)
    ax.set_title("AI Act: jo høyere risiko for samfunnet, jo strengere regler. Bare toppen er forbudt.", fontsize=12)
    return fig


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Del 6: Etikk og AI Act
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.callout(
        mo.md(r"""
    **Denne delen står ikke i notatene.** Eksamen 2024 hadde likevel tre spørsmål om den (oppgave 37–39). Innholdet her bygger på eksamensfasiten og på godt etablerte fakta om EU-loven. Det er kort med vilje: lær det som står her, så har du det eksamen har spurt om.
    """),
        kind="warn",
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 6. Etikk og regulering av AI

    ### 6.1 AI Act: regler etter risiko

    **AI Act** (på norsk ofte kalt KI-forordningen) er en EU-lov som ble vedtatt i 2024, og som trer i kraft gradvis over noen år. Den er **verdens første omfattende AI-spesifikke regulering**: andre lover (personvern, produktsikkerhet) gjaldt også AI fra før, men dette er den første store loven laget **for** AI.

    Loven regulerer AI-systemer etter hvor stor **risiko** de utgjør for mennesker og samfunnet. Tenk på trafikkregler: en sykkel, en lastebil og en tankbil med eksplosiver har ulike krav, fordi skaden kan bli ulik. Noe er så farlig at det ikke er lov i det hele tatt. AI Act har fire nivåer:

    | Nivå | Hva loven sier | Eksempler |
    |---|---|---|
    | **Uakseptabel risiko** | **Forbudt.** | Sosial poengsetting (*social scoring*) av mennesker; manipulering som utnytter sårbare grupper eller lurer folk til skadelige valg; følelsesgjenkjenning på arbeidsplassen og i skolen. |
    | **Høy risiko** | **Tillatt**, men med strenge krav: risikostyring, god datakvalitet, dokumentasjon, logging, **menneskelig tilsyn**, treffsikkerhet og robusthet. | AI som sorterer jobbsøkere, kredittvurdering, vurdering av eksamen og opptak, AI i medisinsk utstyr og kritisk infrastruktur. |
    | **Begrenset risiko** | **Åpenhetsplikt**: folk skal vite at de har med AI å gjøre. | En chatbot må si at den er en maskin; KI-genererte bilder, lyd og *deepfakes* skal merkes. |
    | **Minimal risiko** | **Ingen nye krav.** | Spamfilter, AI i dataspill. De fleste AI-systemer havner her. |

    Det er **risikoen**, ikke **bransjen**, som avgjør nivået. Det finnes **ingen egen kategori for helsesektoren**. En AI som stiller diagnoser, er høy risiko fordi feil kan skade pasienter (den regnes som medisinsk utstyr). En chatbot som bare booker legetimer, har åpenhetsplikt. Begge er «helse», men havner på forskjellige nivåer. (Loven har i tillegg egne regler for store, generelle AI-modeller, som språkmodellene bak chatboter. Det er heller ikke en bransjekategori.)
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack([
        ai_act_figure(),
        mo.md(r"""
    *Figur 11.* AI Act er risikobasert. Bare det **øverste** nivået, uakseptabel risiko, er forbudt. **Høy risiko er lov**, men med strenge krav. Jo lenger ned i pyramiden, jo færre krav, og jo flere systemer.
    """),
    ])
    return


@app.cell(hide_code=True)
def _():
    exam_trap(r"«AI-systemer som medfører **høy** samfunnsrisiko vil bli forbudt» er **feil** (eksamen 2024, oppgave 37). Bare **uakseptabel** risiko forbys; høy risiko er tillatt med strenge krav. Og «AI i helsesektoren har en egen kategori» er også feil: nivåene handler om risiko, ikke bransje.")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 6.2 Etiske prinsipper for AI

    Mange retningslinjer for AI-etikk bygger på de samme få prinsippene. En mye brukt oppsummering (Floridi og Cowls, 2019) har fem. Fire av dem er hentet fra medisinsk etikk, der legen skal gjøre godt, ikke skade, respektere pasientens valg og behandle alle rettferdig:

    | Prinsipp | Betyr | Brudd, eksempel |
    |---|---|---|
    | **Velgjørenhet** (*beneficence*) | AI skal **fremme menneskelig velferd og gjøre godt**. | Et system som er laget for å skape avhengighet, ikke for å hjelpe. |
    | **Ikke-skade** (*non-maleficence*) | AI skal ikke skade: personvern, sikkerhet, ikke misbrukes. | Lekker sensitive helsedata. |
    | **Autonomi** (*autonomy*) | Mennesker skal beholde **kontrollen over egne valg**, og selv bestemme hvilke avgjørelser de overlater til AI. | Tar beslutninger for deg **uten samtykke eller kontroll**; **manipulerer** deg uten at du vet du blir påvirket. |
    | **Rettferdighet** (*justice*) | Rettferdig fordeling av goder, ingen diskriminering. | En modell som avslår lån oftere for én etnisk gruppe. |
    | **Forklarbarhet** (*explicability*) | Vi må kunne **forstå** hvordan systemet virker og **hvem som har ansvaret**. | En svart boks ingen kan forklare. |

    Det siste prinsippet er grunnen til at resten av denne notatboken finnes: SHAP, LIME og konseptdeteksjon er verktøy for **forklarbarhet**.

    **Velgjørenhet** er ikke det samme som at AI må være gratis, tilgjengelig for alle (det er nærmere rettferdighet) eller feilfri (ingen modell er det). Den kan godt tjene penger. Kravet er at den skal **gjøre godt** for mennesker.

    **Autonomi** handler om at **du** bestemmer. Den brytes når et system **tvinger** beslutninger på deg uten samtykke eller kontroll, eller **manipulerer** deg i det skjulte, for eksempel med skjulte triks som presser deg til å kjøpe mer. Den brytes **ikke** av at systemet gir deg full kontroll over dataene dine (det styrker autonomien), eller av at det alltid krever menneskelig godkjenning før en beslutning (det holder mennesket i førersetet, selv om det kan være tregt). Å gjøre en organisasjon mindre effektiv kan være dumt, men det er ikke et brudd på autonomi.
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
            "Høy risiko: tillatt, men med strenge krav som menneskelig tilsyn og dokumentasjon": r"Riktig. Ansettelse er et typisk høyrisikoområde. Systemet er lov, men må oppfylle strenge krav.",
            "Uakseptabel risiko: forbudt": r"Forbud gjelder bare de farligste bruksområdene, som sosial poengsetting. Høy risiko er **ikke** forbudt.",
            "Minimal risiko: ingen nye krav": r"En avgjørelse om hvem som får jobb, har store konsekvenser for mennesker. Det er mer enn minimal risiko.",
            "Ingen kategori, fordi AI Act bare gjelder helsesektoren": r"AI Act gjelder alle bransjer, og har ingen egen helsekategori.",
        },
        correct="Høy risiko: tillatt, men med strenge krav som menneskelig tilsyn og dokumentasjon",
    )
    quiz_6_2 = mc_quiz(
        {
            "En nettbutikk bruker skjulte psykologiske triks som får kundene til å kjøpe mer, uten at de merker det": r"Riktig. Manipulering uten at brukeren vet at hun blir påvirket, er et brudd på autonomi.",
            "Et system lar brukerne se, laste ned og slette alle dataene sine": r"Det **styrker** autonomien: brukeren får mer kontroll.",
            "Et system krever alltid at en saksbehandler godkjenner forslaget før en avgjørelse": r"Det holder mennesket i kontroll. Det kan være tregt, men det er ikke et brudd på autonomi.",
            "Et system gjør saksbehandlingen litt tregere enn før": r"Effektivitet er ikke et etisk prinsipp. Tregere er ikke det samme som uetisk.",
        },
        correct="En nettbutikk bruker skjulte psykologiske triks som får kundene til å kjøpe mer, uten at de merker det",
    )
    return quiz_6_1, quiz_6_2


@app.cell(hide_code=True)
def _(quiz_6_1):
    quiz_block(r"**Spørsmål 6.1.** Et AI-system sorterer jobbsøknader og foreslår hvem som skal inn til intervju. Hvordan behandles det etter AI Act?", quiz_6_1)
    return


@app.cell(hide_code=True)
def _(quiz_6_2):
    quiz_block(r"**Spørsmål 6.2.** Hvilket eksempel bryter med det etiske prinsippet **autonomi**?", quiz_6_2)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Eksamenstrening

    Her er **alle** seks eksamensspørsmålene om XAI og etikk fra 2024, med de ekte svaralternativene, og nye spørsmål i samme stil. Svar som på eksamen: les alle alternativene før du velger. Noen spørsmål er «velg ett eller flere», som på eksamen.

    **Strategitips** (Emnekart §17): I 2025 ga riktig svar $+2{,}5$ og feil svar $-0{,}83$. Kan du stryke ett alternativ med sikkerhet, lønner det seg å svare. På dette temaet går det nesten alltid: ord som «globale», «alltid», «forbudt» og «uten feil» er faresignaler, og på Shapley-oppgaver stryker effektivitetskontrollen ofte halvparten av alternativene.
    """)
    return


@app.cell(hide_code=True)
def _():
    exam_1 = mc_quiz(
        {
            "LIME produserer globale feature importances for en hvilken som helst maskinlæringsmodell.": r"LIME er **lokal**: den forklarer ett punkt om gangen. «Globale» er fellen.",
            "LIME tilpasser en tolkbar modell i nabolaget rundt et enkelt datapunkt.": r"Riktig. Det er hele idéen: en lokal surrogatmodell $g$ rundt ett punkt (notatene s. 77).",
            "LIME kan brukes til å minimere kompleksiteten til en hvilken som helst maskinlæringsmodell, slik at denne kan tolkes direkte.": r"LIME endrer ikke modellen $f$. Leddet $\Omega(g)$ holder **surrogaten** $g$ enkel, ikke $f$.",
            "LIME brukes ofte til å erstatte nevrale nettverk med tolkbare modeller som beslutningstrær.": r"$g$ **forklarer** én prediksjon. Den erstatter ikke modellen, som fortsatt brukes til å predikere.",
        },
        correct="LIME tilpasser en tolkbar modell i nabolaget rundt et enkelt datapunkt.",
    )
    return (exam_1,)


@app.cell(hide_code=True)
def _(exam_1):
    quiz_block(r"**E1.** *(Eksamen 2024, oppgave 34)* Hvilket utsagn er korrekt om LIME?", exam_1)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack([
        titanic_beeswarm_figure(),
        mo.md(r"""
    *Figur 12.* Samme figur som figur 6: beeswarm-plottet fra eksamen 2024, oppgave 35, gjenskapt. Bruk den til E2 og E3.
    """),
    ])
    return


@app.cell(hide_code=True)
def _():
    exam_2 = mc_quiz(
        {
            "Embarked_S": r"`Embarked_S` har to tette klumper nær $0$. Den flytter prediksjonen lite. Den står femte øverst.",
            "Pclass": r"`Pclass` er nummer **to**. Den flytter prediksjonen mye, men `Sex` har enda bredere spredning og står øverst.",
            "Age": r"`Age` har noen punkter langt ut til høyre (barn), men de fleste ligger nær $0$. Gjennomsnittlig $|\text{SHAP}|$ er mindre enn for `Sex`.",
            "Sex": r"Riktig. Featurene er sortert etter gjennomsnittlig absolutt SHAP-verdi, med den viktigste øverst. `Sex` står øverst og har bredest spredning (fra omtrent $-1{,}4$ til $+2{,}3$).",
        },
        correct="Sex",
    )
    exam_3 = mc_quiz(
        {
            "Det driver modellprediksjonen opp sammenliknet med gjennomsnittsprediksjonen.": r"Se på fargene: de **røde** punktene (høy verdi) for `Pclass` ligger til **venstre**. Venstre betyr at prediksjonen trekkes **ned**.",
            "Det trekker modellprediksjonen ned sammenliknet med gjennomsnittsprediksjonen.": r"Riktig. Rød = høy verdi (3. klasse), og de røde punktene ligger til venstre for $0$: lavere predikert overlevelse enn gjennomsnittet.",
            "Det forteller oss at passasjerer med en høy verdi av Pclass ofte har en lav verdi av Sex.": r"Et beeswarm-plott viser hver feature for seg. Det sier ingenting om sammenhenger **mellom** features.",
            "Det gjør at modellen predikerer lav sannsynlighet for overlevelse.": r"For sterkt. SHAP viser bidraget **sammenlignet med gjennomsnittet**, ikke den endelige prediksjonen. En kvinne på 3. klasse kan fortsatt få høy sannsynlighet, fordi `Sex` trekker kraftig opp.",
            "Det fører alltid til en høy modellprediksjon.": r"Feil retning (rødt ligger til venstre), og «alltid» er et faresignal.",
        },
        correct="Det trekker modellprediksjonen ned sammenliknet med gjennomsnittsprediksjonen.",
    )
    return exam_2, exam_3


@app.cell(hide_code=True)
def _(exam_2):
    quiz_block(r"**E2.** *(Eksamen 2024, oppgave 35a)* Se på SHAP-plottet i figur 12. Hvilken feature påvirker modellprediksjonen mest?", exam_2)
    return


@app.cell(hide_code=True)
def _(exam_3):
    quiz_block(r"**E3.** *(Eksamen 2024, oppgave 35b)* Hvordan påvirker det modellprediksjonen om feature `Pclass` har en høy verdi?", exam_3)
    return


@app.cell(hide_code=True)
def _():
    exam_4 = mc_quiz(
        {
            "φ₁ = 1/2, φ₂ = 1, φ₃ = 2": r"Summen er $\tfrac12+1+2=3{,}5$, men $v(\{1,2,3\})=3$. Effektivitet er brutt, så dette kan ikke stemme.",
            "φ₁ = 1/2, φ₂ = 3/2, φ₃ = 1/2": r"Summen er $2{,}5\ne3$. Effektivitet er brutt.",
            "φ₁ = 1/2, φ₂ = 3/2, φ₃ = 1": r"Summen er $3$, så effektivitetskontrollen holder. Men regn ut $\phi_2$: $\tfrac13\cdot4+\tfrac16(3-2)+\tfrac16(2-5)+\tfrac13(3-3)=\tfrac86+\tfrac16-\tfrac36=1$, ikke $\tfrac32$.",
            "φ₁ = 1/2, φ₂ = 1, φ₃ = 3/2": r"Riktig. $\phi_1=\tfrac12$ og $\phi_2=1$ regnes ut med formelen, og $\phi_3=3-\tfrac12-1=\tfrac32$ (se løsningen i E5).",
        },
        correct="φ₁ = 1/2, φ₂ = 1, φ₃ = 3/2",
    )
    calc_e5 = mo.ui.number(label="φ₂ =")
    return calc_e5, exam_4


@app.cell(hide_code=True)
def _(exam_4):
    quiz_block(
        r"""**E4.** *(Eksamen 2024, oppgave 36)* Formelen for å beregne Shapley-verdien til en spiller $i$ i et spill med totalt $N$ spillere er
    $\phi_i(v)=\sum_{S\subseteq N\setminus\{i\}}\frac{|S|!\,(N-|S|-1)!}{N!}\bigl(v(S\cup\{i\})-v(S)\bigr)$.
    Gitt et spill med $N=3$ spillere og verdiene $v(1)=2$, $v(2)=4$, $v(3)=5$, $v(\{1,2\})=3$, $v(\{1,3\})=3$, $v(\{2,3\})=2$ og $v(\{1,2,3\})=3$. Hva er Shapley-verdiene til de tre spillerne?""",
        exam_4,
    )
    return


@app.cell(hide_code=True)
def _(calc_e5):
    calc_block(
        r"""**E5.** *(Eksamen 2024, oppgave 36, regn selv)* Regn ut $\phi_2$ i spillet fra E4. Kontroller svaret med Shapley-kalkulatoren i del 2.8 (velg «Eksamen 2024, oppgave 36»).""",
        calc_e5, 1, 0.01,
        r"""
    **Spiller 2.** Koalisjoner uten 2: $\varnothing,\{1\},\{3\},\{1,3\}$, vekter $\tfrac13,\tfrac16,\tfrac16,\tfrac13$.

    $$\phi_2=\tfrac13(4-0)+\tfrac16(3-2)+\tfrac16(2-5)+\tfrac13(3-3)=\tfrac86+\tfrac16-\tfrac36+0=\tfrac66=1 .$$

    **Spiller 1** (fasiten viser denne): $\phi_1=\tfrac13\cdot2+\tfrac16(3-4)+\tfrac16(3-5)+\tfrac13(3-2)=\tfrac46-\tfrac16-\tfrac26+\tfrac26=\tfrac36=\tfrac12$.

    **Spiller 3** med formelen: $\phi_3=\tfrac13\cdot5+\tfrac16(3-2)+\tfrac16(2-4)+\tfrac13(3-3)=\tfrac{10}6+\tfrac16-\tfrac26=\tfrac96=\tfrac32$.

    **Kontroll:** $\tfrac12+1+\tfrac32=3=v(\{1,2,3\})$. Legg merke til de **negative** marginale bidragene, som $v(23)-v(3)=2-5=-3$: spiller 2 gjør koalisjonen med spiller 3 **dårligere**. Det er lov, og formelen håndterer det helt fint. Pass bare på fortegnene.
    """,
        hint="Koalisjonene uten spiller 2 er ∅, {1}, {3} og {1,3}. Noen marginale bidrag er negative.",
    )
    return


@app.cell(hide_code=True)
def _():
    exam_6_options = {
        "AI Act er verdens første AI-spesifikke regulering.": r"Sant. Den er den første omfattende loven laget spesielt for AI.",
        "AI Act vil regulere AI-systemer basert på samfunnsrisiko.": r"Sant. Loven er risikobasert, med fire nivåer.",
        "AI Act deler AI-systemer inn i flere kategorier, hvor AI-systemer til bruk i helsesektoren har en egen kategori.": r"Usant. Kategoriene er **risikonivåer**, ikke bransjer. En AI i helsesektoren kan være høy risiko (diagnose) eller bare ha åpenhetsplikt (en chatbot for timebestilling).",
        "AI-systemer som medfører høy samfunnsrisiko vil bli forbudt av AI Act.": r"Usant. Bare **uakseptabel** risiko forbys. Høy risiko er tillatt med strenge krav.",
    }
    exam_6_correct = {
        "AI Act er verdens første AI-spesifikke regulering.",
        "AI Act vil regulere AI-systemer basert på samfunnsrisiko.",
    }
    exam_6 = multi_quiz(exam_6_options)
    exam_7 = mc_quiz(
        {
            "AI skal ikke fremme kommersielle mål.": r"Velgjørenhet forbyr ikke at AI tjener penger. Kravet er at den skal gjøre godt for mennesker.",
            "AI skal være tilgjengelig for alle.": r"Det handler mer om **rettferdighet** (rettferdig fordeling av goder) enn om velgjørenhet.",
            "AI-systemer skal fremme menneskelig velferd og gjøre godt.": r"Riktig. Velgjørenhet (*beneficence*) betyr å gjøre godt.",
            "AI-systemer skal operere uten feil.": r"Ingen modell er feilfri. Å unngå skade er nærmere **ikke-skade**, og det krever ikke null feil.",
        },
        correct="AI-systemer skal fremme menneskelig velferd og gjøre godt.",
    )
    exam_8_options = {
        "Ved å gi brukeren full kontroll over sine data.": r"Det **styrker** autonomien.",
        "Ved å alltid kreve menneskelig godkjenning før det tar en beslutning.": r"Det holder mennesket i kontroll. Det kan være tungvint, men det bryter ikke autonomi.",
        "Ved å tvinge beslutninger på brukeren uten deres samtykke eller kontroll.": r"Brudd: brukeren mister kontrollen over egne valg.",
        "Ved å manipulere brukere uten at disse vet at de blir påvirket.": r"Brudd: skjult påvirkning tar fra brukeren muligheten til å velge fritt.",
        "Ved å redusere effektiviteten i en organisasjon.": r"Effektivitet er ikke et etisk prinsipp, og har ingenting med autonomi å gjøre.",
    }
    exam_8_correct = {
        "Ved å tvinge beslutninger på brukeren uten deres samtykke eller kontroll.",
        "Ved å manipulere brukere uten at disse vet at de blir påvirket.",
    }
    exam_8 = multi_quiz(exam_8_options)
    return (
        exam_6,
        exam_6_correct,
        exam_6_options,
        exam_7,
        exam_8,
        exam_8_correct,
        exam_8_options,
    )


@app.cell(hide_code=True)
def _(exam_6, exam_6_correct, exam_6_options):
    multi_block(
        r"**E6.** *(Eksamen 2024, oppgave 37)* Hvilke utsagn er sanne om AI Act?",
        exam_6, exam_6_options, exam_6_correct,
        r"""
    AI Act er den første omfattende AI-spesifikke loven, og den regulerer etter **risiko**: uakseptabel (forbudt), høy (strenge krav), begrenset (åpenhetsplikt) og minimal (ingen nye krav). Den har ingen egen helsekategori, og høy risiko er **ikke** forbudt (del 6.1).
    """,
    )
    return


@app.cell(hide_code=True)
def _(exam_7):
    quiz_block(r"**E7.** *(Eksamen 2024, oppgave 38)* Hva betyr velgjørenhet som et etisk prinsipp for AI?", exam_7)
    return


@app.cell(hide_code=True)
def _(exam_8, exam_8_correct, exam_8_options):
    multi_block(
        r"**E8.** *(Eksamen 2024, oppgave 39)* Hvordan kan et AI-system bryte med det etiske prinsippet autonomi?",
        exam_8, exam_8_options, exam_8_correct,
        r"""
    Autonomi betyr at mennesker beholder kontrollen over egne valg. Den brytes ved **tvang** (beslutninger uten samtykke eller kontroll) og ved **manipulering** (skjult påvirkning). Full kontroll over egne data og krav om menneskelig godkjenning **styrker** autonomien. Effektivitet er ikke et etisk prinsipp (del 6.2).
    """,
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### Nye oppgaver i eksamensstil

    Svar med punktum som desimaltegn på regneoppgavene.
    """)
    return


@app.cell(hide_code=True)
def _():
    calc_e9 = mo.ui.number(label="φ₂ =")
    calc_e10 = mo.ui.number(label="φ_Longitude =")
    exam_11 = mc_quiz(
        {
            "Et waterfall-plott som forklarer prediksjonen for ett hus": r"Waterfall forklarer **én** prediksjon. Det er lokalt.",
            "LIME-forklaringen for passasjeren Jack": r"LIME forklarer ett punkt (Jack). Lokalt.",
            "Et søylediagram over gjennomsnittlig |SHAP-verdi| per feature, regnet over hele testsettet": r"Riktig. Det sier hvilke features som er viktigst for modellen **generelt**. Husk likevel at det er satt sammen av mange lokale forklaringer.",
            "Et force plot for den første passasjeren i testsettet": r"Force plot viser én prediksjon. Lokalt.",
        },
        correct="Et søylediagram over gjennomsnittlig |SHAP-verdi| per feature, regnet over hele testsettet",
    )
    exam_12 = mc_quiz(
        {
            "Trekk tilfeldige nabopunkter rundt punktet": r"Det er steg 2, og det stemmer.",
            "Merk nabopunktene med target-verdiene fra treningsdataene": r"Riktig, dette er feil. Nabopunktene skal merkes med **modellens** prediksjoner $f(z_i)$, fordi $g$ skal etterligne modellen. De oppdiktede punktene har dessuten ingen target-verdier.",
            "Gi punktene vekter med πₓ, høy vekt nær punktet": r"Det er steg 1, og det stemmer.",
            "Tilpass en lineær modell til de vektede punktene og les koeffisientene": r"Det er steg 4 og 5, og det stemmer.",
        },
        correct="Merk nabopunktene med target-verdiene fra treningsdataene",
    )
    exam_13 = mc_quiz(
        {
            "Høy inntekt trekker den predikerte sannsynligheten for mislighold ned sammenlignet med gjennomsnittet": r"Riktig. Rød = høy inntekt, venstre = lavere prediksjon enn gjennomsnittet.",
            "Høy inntekt øker sannsynligheten for mislighold": r"Du har byttet om retningen. Rødt (høy verdi) ligger til **venstre**, og venstre betyr at prediksjonen trekkes **ned**.",
            "Inntekt er den viktigste featuren i modellen": r"Viktigheten leser du av **rekkefølgen** og spredningen i plottet. Fargene og retningen alene sier ikke at inntekt er viktigst.",
            "Alle med lav inntekt misligholder lånet": r"SHAP viser bidraget til modellens prediksjon, ikke fasiten, og «alle» er et faresignal.",
        },
        correct="Høy inntekt trekker den predikerte sannsynligheten for mislighold ned sammenlignet med gjennomsnittet",
    )
    exam_14 = mc_quiz(
        {
            "Fordi Shapley-verdien med v(S) er definert bare ut fra input og output, og TreeExplainer bare er en raskere måte å regne den ut for trær": r"Riktig. Størrelsen er den samme uansett explainer; `TreeExplainer` utnytter trestrukturen for å regne den eksakt og raskt (notatene s. 74).",
            "Fordi TreeExplainer også virker på nevrale nett": r"`TreeExplainer` virker bare på trebaserte modeller. Nevrale nett bruker `DeepExplainer` eller `GradientExplainer`.",
            "Fordi SHAP ikke trenger modellen i det hele tatt, bare dataene": r"SHAP trenger modellen for å regne ut $v(S)$: den kjøres på punktene med bakgrunnsverdier.",
            "Fordi alle explainers i shap-biblioteket gir nøyaktig like raske utregninger": r"Nei, `KernelExplainer` er mye tregere. Det er nettopp derfor de modellspesifikke explainerne finnes.",
        },
        correct="Fordi Shapley-verdien med v(S) er definert bare ut fra input og output, og TreeExplainer bare er en raskere måte å regne den ut for trær",
    )
    exam_15 = mc_quiz(
        {
            "Et system for kredittvurdering i en bank": r"Høy risiko: tillatt, med strenge krav.",
            "En chatbot på en nettbutikk": r"Begrenset risiko: den må si at den er en maskin.",
            "Et system som gir innbyggerne en «samfunnspoengsum» basert på oppførselen deres": r"Riktig. Sosial poengsetting er uakseptabel risiko og forbudt.",
            "Et spamfilter i e-posten": r"Minimal risiko: ingen nye krav.",
        },
        correct="Et system som gir innbyggerne en «samfunnspoengsum» basert på oppførselen deres",
    )
    exam_16 = mc_quiz(
        {
            "De får samme Shapley-verdi (symmetri)": r"Riktig. To spillere som bidrar likt til alle koalisjoner, får samme verdi.",
            "Begge får Shapley-verdi 0 (nullspiller)": r"Nullspiller gjelder spillere som **aldri** endrer verdien. Her bidrar de, bare likt.",
            "Den som står først i datasettet, får størst verdi": r"Rekkefølgen av kolonnene spiller ingen rolle. Shapley tar gjennomsnittet over alle rekkefølger.",
            "Summen av de to verdiene er v(N)": r"Effektivitet sier at **alle** verdiene summerer til $v(N)$, ikke bare to av dem.",
        },
        correct="De får samme Shapley-verdi (symmetri)",
    )
    return (
        calc_e10,
        calc_e9,
        exam_11,
        exam_12,
        exam_13,
        exam_14,
        exam_15,
        exam_16,
    )


@app.cell(hide_code=True)
def _(calc_e9):
    calc_block(
        r"""**E9.** *(Ny)* Tre studenter gjør et gruppeprosjekt. $v(S)$ er poengsummen gruppen ville fått hvis bare studentene i $S$ jobbet: $v(1)=2$, $v(2)=3$, $v(3)=1$, $v(\{1,2\})=7$, $v(\{1,3\})=5$, $v(\{2,3\})=6$ og $v(\{1,2,3\})=12$. Hva er Shapley-verdien til student 2?""",
        calc_e9, 5, 0.01,
        r"""
    Koalisjoner uten student 2: $\varnothing,\{1\},\{3\},\{1,3\}$, vekter $\tfrac13,\tfrac16,\tfrac16,\tfrac13$.

    $$\phi_2=\tfrac13(3-0)+\tfrac16(7-2)+\tfrac16(6-1)+\tfrac13(12-5)=1+\tfrac56+\tfrac56+\tfrac73=\tfrac66+\tfrac56+\tfrac56+\tfrac{14}6=\tfrac{30}6=5 .$$

    Til kontroll: $\phi_1=4$ og $\phi_3=3$, og $4+5+3=12=v(\{1,2,3\})$.
    """,
        hint="Koalisjonene uten student 2 er ∅, {1}, {3} og {1,3}.",
    )
    return


@app.cell(hide_code=True)
def _(calc_e10):
    calc_block(
        r"""**E10.** *(Ny, tall inspirert av houseB i prosjekt 4)* En boligmodell har basisverdi $\phi_0=2{,}07$ og predikerer $2{,}96$ for et hus. SHAP-verdiene er $\phi_{\text{MedInc}}=-0{,}32$ og $\phi_{\text{Latitude}}=+0{,}58$, og alle de andre featurene unntatt `Longitude` bidrar til sammen med $+0{,}06$. Hva er $\phi_{\text{Longitude}}$?""",
        calc_e10, 0.57, 0.005,
        r"""
    Additivitet: $f(\mathbf x^*)=\phi_0+\sum_j\phi_j$, så

    $$\phi_{\text{Longitude}}=2{,}96-2{,}07-(-0{,}32)-0{,}58-0{,}06=0{,}57 .$$

    Beliggenheten (`Latitude` + `Longitude`) gir til sammen $+1{,}15$, som veier opp for den lave inntekten. Det var nøyaktig konklusjonen for houseB i prosjekt 4.
    """,
        hint="Prediksjon = φ₀ + summen av alle SHAP-verdier. Løs for den ukjente, og pass på minustegnet for MedInc.",
    )
    return


@app.cell(hide_code=True)
def _(exam_11):
    quiz_block(r"**E11.** *(Ny)* Hvilken av disse er en **global** forklaring?", exam_11)
    return


@app.cell(hide_code=True)
def _(exam_12):
    quiz_block(r"**E12.** *(Ny)* En student beskriver LIME i fire steg. Hvilket steg er **feil**?", exam_12)
    return


@app.cell(hide_code=True)
def _(exam_13):
    quiz_block(r"**E13.** *(Ny)* En modell predikerer sannsynligheten for at et lån ikke blir betalt tilbake (mislighold). I beeswarm-plottet ligger de **røde** punktene for `Inntekt` til **venstre** og de blå til høyre. Hva betyr det?", exam_13)
    return


@app.cell(hide_code=True)
def _(exam_14):
    quiz_block(r"**E14.** *(Ny)* `TreeExplainer` virker bare på trebaserte modeller. Hvorfor kalles SHAP likevel en modellagnostisk metode?", exam_14)
    return


@app.cell(hide_code=True)
def _(exam_15):
    quiz_block(r"**E15.** *(Ny)* Hvilket av disse AI-systemene er **forbudt** etter AI Act?", exam_15)
    return


@app.cell(hide_code=True)
def _(exam_16):
    quiz_block(r"**E16.** *(Ny)* To features bidrar nøyaktig like mye til **alle** koalisjoner i et SHAP-spill. Hva kan du si om Shapley-verdiene deres?", exam_16)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Det viktigste å huske

    - **Hvorfor XAI:** forstå modellen, avsløre spuriøse korrelasjoner og snarveier (husky i snø, hvit strek = «5» i prosjekt 4), og etterlevelse. Et nevralt nett er **transparent**, men ikke **tolkbart**.
    - **Tolkbarhet** er passiv (modellen er forståelig i seg selv, som et lite tre). **Forklarbarhet** er aktiv (en ekstra metode forklarer en svart boks). En god forklaring er både **trofast** mot modellen og **forståelig**.
    - **Begreper:** post-hoc (etter trening, gjelder alle metodene i kurset), lokal (én prediksjon) mot global (hele modellen), modellagnostisk (bare input og output) mot modellspesifikk (bruker parametre, lag, gradienter). **Tabell 10:** SHAP = følsomhet for $\mathbf x$ (modellagnostisk), LIME = surrogatmodell, konseptdeteksjon = modellspesifikk.
    - **Shapley:** $\phi_i=\sum_{S\subseteq N\setminus\{i\}}\frac{|S|!(|N|-|S|-1)!}{|N|!}\bigl(v(S\cup\{i\})-v(S)\bigr)$ = gjennomsnittlig marginalt bidrag over alle rekkefølger. Med $|N|=3$: vekter $\tfrac13,\tfrac16,\tfrac16,\tfrac13$. Taxi: $(1,3,6)$. Eksamen 2024: $(\tfrac12,1,\tfrac32)$.
    - **Kontroll:** $\sum_i\phi_i=v(N)$ (effektivitet). Fire aksiomer: **symmetri, effektivitet, nullspiller, additivitet**. Shapley er den eneste fordelingen med alle fire.
    - **Kostnad:** $2^{|N|}$ koalisjoner, så eksakt Shapley bare for små problemer (maks ca. 20 features); ellers tilnærming.
    - **SHAP:** spiller = feature, $v(S)$ = gjennomsnittlig prediksjon når fraværende features fylles inn fra **bakgrunnsdata**. Antar **uavhengige features**; korrelerte features kan gi urealistiske kombinasjoner.
    - **Additivitet:** $f(\mathbf x^*)=\phi_0+\sum_j\phi_j$, der $\phi_0$ = gjennomsnittsprediksjonen over bakgrunnsdataene. Lineær modell: $\phi_j=w_j(x^*_j-\bar x_j)$, så stor koeffisient ≠ viktig (`AveBedrms`).
    - **Plott:** waterfall og force plot forklarer én prediksjon (rødt dytter opp, blått ned). **Beeswarm:** viktigst øverst (bredest spredning), høyre = trekker opp, farge = featureverdi (rød høy, blå lav). **Rød til venstre = høy verdi trekker ned** (Pclass, eksamen 2024).
    - **Explainers:** `KernelExplainer` (alle modeller), `TreeExplainer` (trær, eksakt og raskt), `DeepExplainer`/`GradientExplainer` (nevrale nett, backprop/gradienter). SHAP er likevel **modellagnostisk**, fordi størrelsen er definert uten å se inni modellen.
    - **Image SHAP** bruker **superpiksler** (grupper av piksler som én spiller); **tekst-SHAP** bruker ord/tokens som spillere.
    - **LIME:** velg punkt → trekk nabopunkter → **merk med $f$, ikke targets** → tilpass enkel $g$ med vekter $\pi_x$ → tolk $g$. $\arg\min_g L(f,g,\pi_x)+\Omega(g)$. **Lokal, ikke global.** Svakheter: avhenger av nabolaget, ingen garanti, ulike kjøringer gir ulike svar.
    - **Konseptdeteksjon:** **CAV** = vektor vinkelrett på beslutningsgrensen til en lineær probe på aktiveringene i et lag, pekende mot konseptet. **TCAV-skår** = andelen input i klasse $k$ der prediksjonen øker i konseptets retning.
    - **AI Act** (ikke i notatene): verdens første AI-spesifikke regulering, **risikobasert**. Bare **uakseptabel** risiko forbys; høy risiko er tillatt med strenge krav; ingen egen helsekategori. **Velgjørenhet** = fremme velferd og gjøre godt. **Autonomi** brytes ved tvang og skjult manipulering, ikke ved krav om menneskelig godkjenning.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Sjekkliste (Emnekart §15)

    Kryss av når du klarer punktet uten å se på eksemplene.

    - [ ] Jeg kan skille tolkbarhet (passiv) fra forklarbarhet (aktiv), og forklare at en forklaring må være både trofast og forståelig (del 1.3, spørsmål 1.1, 1.2).
    - [ ] Jeg kan skille post-hoc, lokal/global og modellspesifikk/modellagnostisk, og plassere SHAP, LIME og konseptdeteksjon i Tabell 10 (del 1.4, figur 1, spørsmål 1.3, 5.3, E11).
    - [ ] Jeg kan regne Shapley-verdier for $N=3$ med vektene $\tfrac13,\tfrac16,\tfrac16,\tfrac13$ (del 2.2–2.4 og 2.8, spørsmål 2.1, E4, E5, E9).
    - [ ] Jeg kan bruke effektivitet $\sum_i\phi_i=v(N)$ som kontroll og nevne de fire aksiomene (del 2.5, spørsmål 2.2, 2.3, E16).
    - [ ] Jeg kan forklare at eksakt Shapley krever $2^{|N|}$ evalueringer og derfor tilnærmes (del 2.7, spørsmål 2.4).
    - [ ] Jeg kan oversette til ML (spiller = feature, $v(S)$ med bakgrunnsdata) og forklare antakelsen om uavhengige features (del 3.1–3.2, spørsmål 3.4).
    - [ ] Jeg kan bruke $f(\mathbf x^*)=\phi_0+\sum_j\phi_j$, der $\phi_0$ er gjennomsnittsprediksjonen, til å lese force plot og waterfall (del 3.3–3.6, figur 4, spørsmål 3.1, 3.2, 3.3, E10).
    - [ ] Jeg kan lese et beeswarm-plott: viktigst øverst, farge = featureverdi, høyre = øker prediksjonen (del 3.7, figur 5 og 6, spørsmål 3.5, E2, E3, E13).
    - [ ] Jeg kan forklare hvorfor SHAP er modellagnostisk selv om `TreeExplainer`/`DeepExplainer` er modellspesifikke, og når de brukes (del 3.8, E14).
    - [ ] Jeg kan beskrive LIME-stegene, at nabopunktene merkes med $f$ og ikke targets, og målet $L+\Omega$; LIME er lokal (del 4.2–4.3, spørsmål 4.1, E1, E12).
    - [ ] Jeg kan nevne LIMEs svakheter: nabolaget, ingen garanti, ulike kjøringer (del 4.4–4.5, figur 9, spørsmål 4.2, 4.3).
    - [ ] Jeg kan forklare CAV (vektor vinkelrett på en lineær probe i et lag) og TCAV-skår (andel med positiv konseptsensitivitet) (del 5.3–5.4, figur 10, spørsmål 5.1, 5.2).
    - [ ] Jeg kan forklare Image SHAP med superpiksler og SHAP for tekst på overordnet nivå (del 3.9–3.10, figur 7 og 8, spørsmål 3.6).
    - [ ] Jeg kan gjengi AI Act (risikobasert, bare uakseptabel risiko forbys) og prinsippene velgjørenhet og autonomi (del 6, figur 11, spørsmål 6.1, 6.2, E6, E7, E8, E15).

    ## Neste steg

    Du har nå gått gjennom hele pensum. Gå videre til **`12_eksamenstrening.py`** (Emnekart §17), som blander spørsmål fra alle temaene i ekte eksamensstil og øver strategien for minuspoeng.

    Vil du repetere noe fra denne notatboken, er de nærmeste koblingene: trær og gradient boosting (som `TreeExplainer` utnytter) i **`06_beslutningstraer_og_ensembler.py`**, backpropagation og aktiveringer (som `DeepExplainer` og TCAV bruker) i **`07_nevrale_nettverk.py`**, og overtilpasning og spuriøse sammenhenger i **`04_regresjon_overtilpasning_bias_varians.py`**. Mengder og fakultet til Shapley-formelen står i **`00_forkunnskaper.py`**, del 6.3–6.4.
    """)
    return


if __name__ == "__main__":
    app.run()
