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
    # 05 Bayes' teorem, Naiv Bayes og dimensjonsforbannelsen

    I notatbok 00 lærte du å regne betingede sannsynligheter fra en telletabell. I 03 så du at en modell trent på data med $1\,\%$ syke nesten alltid sier «frisk», og vi lovet å forklare hvorfor. Her kommer forklaringen: **Bayes' teorem**. Det er en liten formel som snur et «gitt»-spørsmål, og den gir en hel klassifikator: **Naiv Bayes**. Til slutt ser du hvorfor flere features ikke alltid er bedre: **dimensjonsforbannelsen**.

    Dette er en kort notatbok. Temaet ga 2 av 79 eksamensspørsmål, men ideene (prior, likelihood og dimensjonsforbannelsen) kommer igjen i flere senere notatbøker.

    **Hva lærer du her?**

    - Å **utlede** Bayes' teorem på to linjer, og hvorfor $P(A\mid B)$ og $P(B\mid A)$ kan være svært forskjellige.
    - De fire navnene **prior**, **likelihood**, **evidens** og **posterior**, og å regne dem ut ved **telling** i en tabell.
    - Hvorfor **evidensen** $p(x)$ bare er en normalisering, og hvorfor den kan droppes når du bare skal velge klasse (eksamen 2025, oppgave 2.1).
    - **Naiv Bayes** for hånd, med **Laplace-glatting** (+1) og **gaussisk likelihood** for tall-features. Dette står ikke med tall i notatene.
    - Hva **«naiv»** betyr: modellen **antar** uavhengighet, uten at det må stemme (eksamen 2025, oppgave 2.2), og hvorfor svaret **ikke er kalibrert**.
    - **Dimensjonsforbannelsen**: $10^d$ bins og $10^{d+1}$ datapunkter, MNIST med $d=784$, og en forsmak på hvorfor avstander slutter å virke.

    | | |
    |---|---|
    | **Emnekart** | §6 «Bayes' teorem, Naiv Bayes og dimensjonsforbannelsen» (alle punktene i sjekklisten), og hull nr. 10 i §18 (Naiv Bayes med tall). |
    | **Notatene** | s. 14–15 (Bayes' teorem, prior, likelihood, evidens, posterior, likn. 33–36), s. 15 (Naiv Bayes, likn. 37–39), s. 15–16 (ikke-uavhengige features, likn. 40–41), s. 16 (dimensjonsforbannelsen, Tabell 5), s. 46–47 (dimensjonsforbannelsen igjen, Fig. 22). |
    | **Forkunnskaper** | `00_forkunnskaper.py`: telletabell, betinget sannsynlighet og uavhengighet (del 3.2–3.3), logaritmer (del 2.3), normalfordelingen (del 5.3), produkttegnet $\prod$ og $\arg\max$ (del 6.1–6.2). `03_evaluering_og_ubalanserte_data.py`: TPR/FPR (del 3.1) og prior probability shift (del 7.1). |
    | **Eksamensvekt** | 2 av 79 spørsmål (3 %), begge i 2025. |

    **Slik fungerer quizene.** Etter hver del kommer noen korte spørsmål. Velger du et alternativ, får du straks vite om det er riktig, **og hvorfor**. Prøv gjerne de gale alternativene også: forklaringene viser de vanligste misforståelsene. På regneoppgaver skriver du inn et tall (bruk punktum som desimaltegn, f.eks. `0.75`) og kan åpne «Vis løsning». Helt til slutt kommer en **eksamenstrening** med de ekte eksamensspørsmålene og nye i samme stil.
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
    ## 1. Bayes' teorem: å snu et «gitt»-spørsmål

    ### 1.1 Hvorfor trenger vi det?

    **Sammenligning: basketball.** Nesten alle profesjonelle basketballspillere er høye. Betyr det at en høy person nesten helt sikkert er basketballspiller? Selvsagt ikke. Det finnes millioner av høye mennesker og bare noen få hundre proffspillere.

    Med symboler: $P(\text{høy}\mid\text{basketballspiller})$ er nær $1$, men $P(\text{basketballspiller}\mid\text{høy})$ er nær $0$. Husk fra 00 (del 3.2): streken $\mid$ leses «gitt», og gruppen bak streken er den du **zoomer inn på**.

    En klassifikator har akkurat dette problemet. Den vil vite $P(\text{klasse}\mid\text{data})$: «gitt det jeg ser hos denne passasjeren, hvor sannsynlig er det at hen overlever?» Men det som er lett å telle i treningsdataene, er ofte motsatt vei: $P(\text{data}\mid\text{klasse})$, «blant dem som overlevde, hvor mange var kvinner?» Bayes' teorem er oppskriften for å **snu** spørsmålet.

    ### 1.2 Utledningen på to linjer (notatene likn. 33–34)

    Se på to hendelser $A$ og $B$ som kan skje samtidig. Sannsynligheten for **begge**, $P(A\cap B)$, kan skrives på to måter (00, del 3.2): «først $B$, så $A$ gitt $B$», eller «først $A$, så $B$ gitt $A$».

    $$
    P(A\cap B)=P(A\mid B)\,P(B)=P(B\mid A)\,P(A).
    $$

    Behold de to siste uttrykkene og **del på $P(B)$** på begge sider:

    $$
    \boxed{\;P(A\mid B)=\frac{P(B\mid A)\,P(A)}{P(B)}\;}
    $$

    Det er hele **Bayes' teorem** (*Bayes' theorem*). Ingen antakelser er brukt, så det gjelder alltid (notatene s. 14).

    **Sjekk med tabellen fra 00** (100 passasjerer: 45 overlevde, 40 kvinner, 30 kvinner som overlevde). Vi vil finne $P(\text{overlevde}\mid\text{kvinne})$ og bruker den «motsatte» $P(\text{kvinne}\mid\text{overlevde})=\tfrac{30}{45}$:

    $$
    P(\text{overlevde}\mid\text{kvinne})=\frac{P(\text{kvinne}\mid\text{overlevde})\,P(\text{overlevde})}{P(\text{kvinne})}
    =\frac{\tfrac{30}{45}\cdot0{,}45}{0{,}40}=\frac{0{,}30}{0{,}40}=0{,}75 .
    $$

    Det er det samme som $\tfrac{30}{40}$, som du fikk ved å telle direkte i 00. Bayes' teorem er altså ikke magi: det er telling, skrevet om.

    ### 1.3 Et klassisk eksempel: positiv test, men trolig frisk

    En sjelden sykdom rammer $1\,\%$ av befolkningen. En test finner $90\,\%$ av de syke (det er **TPR** eller **recall** fra 03). Den gir også falsk alarm hos $5\,\%$ av de friske (det er **FPR**). Du tester positivt. Hvor sannsynlig er det at du er syk?

    Mange svarer $90\,\%$. Det riktige svaret er rundt $15\,\%$. Det blir lett å se hvis vi tenker på **10 000 personer** i stedet for prosenter:

    - $1\,\%$ er syke: $100$ personer. Testen finner $90\,\%$ av dem: **$90$ syke med positiv test**.
    - $9900$ er friske. $5\,\%$ av dem får falsk alarm: **$495$ friske med positiv test**.
    - Til sammen tester $90+495=585$ positivt. Bare $90$ av dem er syke:

    $$
    P(\text{syk}\mid\text{positiv})=\frac{90}{585}\approx0{,}15 .
    $$

    De friske er så mange at selv en liten andel falske alarmer blir flere enn alle de ekte funnene. Prøv selv under: hver rute er én person.
    """)
    return


@app.function(hide_code=True)
def disease_counts(prev, sens, fpr, n=10_000):
    """Natural frequencies for a test: (sick, healthy, TP, FN, FP, TN) among n people."""
    sick = int(round(n * prev))
    healthy = n - sick
    tp = int(round(sick * sens))
    fp = int(round(healthy * fpr))
    return sick, healthy, tp, sick - tp, fp, healthy - fp


@app.function(hide_code=True)
def disease_figure(prev, sens, fpr):
    """Left: 10 000 people as a 100×100 grid coloured by (sick/healthy, positive/negative).
    Right: only the people who tested positive, split into sick and healthy."""
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    sick, healthy, tp, fn, fp, tn = disease_counts(prev, sens, fpr)
    colors = [COLORS[1], "#f6c3a8", COLORS[0], "#e1e0d9"]
    order = np.concatenate([np.full(tp, 0), np.full(fn, 1), np.full(fp, 2), np.full(tn, 3)])
    # Fill block by block: 100 blocks of 10×10 people, so 1 % is exactly one block.
    px, gap = 4, 3
    side = 100 * px + 9 * gap
    img = np.full((side, side), 4)  # 4 = background between blocks
    for b in range(100):
        block = order[100 * b:100 * (b + 1)].reshape(10, 10)
        y0, x0 = (b // 10) * (10 * px + gap), (b % 10) * (10 * px + gap)
        img[y0:y0 + 10 * px, x0:x0 + 10 * px] = np.kron(block, np.ones((px, px), dtype=int))

    fig = Figure(figsize=(10.8, 5.0), layout="constrained")
    ax1, ax2 = fig.subplots(1, 2, width_ratios=[1, 1.1])
    ax1.imshow(img, cmap=ListedColormap(colors + ["#fcfcfb"]), vmin=-0.5, vmax=4.5, interpolation="nearest")
    ax1.set_xticks([])
    ax1.set_yticks([])
    ax1.grid(False)
    for s in ax1.spines.values():
        s.set_visible(False)
    ax1.set_title("10 000 personer: hver blokk er 100 personer")
    ax1.legend(
        handles=[
            Patch(color=colors[0], label=f"syk, positiv test ({tp})"),
            Patch(color=colors[1], label=f"syk, negativ test ({fn})"),
            Patch(color=colors[2], label=f"frisk, positiv test ({fp})"),
            Patch(color=colors[3], label=f"frisk, negativ test ({tn})"),
        ],
        loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2, fontsize=9,
    )

    pos = tp + fp
    ax2.barh([0], [tp], color=colors[0], height=0.5)
    ax2.barh([0], [fp], left=[tp], color=colors[2], height=0.5)
    ax2.text(tp / 2, 0.36, f"{tp} syke", ha="center", va="bottom", fontsize=10, color=COLORS[1])
    ax2.text(tp + fp / 2, -0.36, f"{fp} friske", ha="center", va="top", fontsize=10, color=COLORS[0])
    ax2.set_ylim(-0.9, 0.9)
    ax2.set_yticks([])
    ax2.set_xlim(0, max(pos, 1) * 1.02)
    ax2.set_xlabel("antall personer med positiv test")
    ax2.set_title(f"Bare de {pos} med positiv test: {100 * tp / pos:.0f} % er syke")
    ax2.grid(axis="y", visible=False)
    ax2.set_axisbelow(True)
    return fig


@app.cell(hide_code=True)
def _():
    prev_slider = mo.ui.slider(
        steps=[0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5], value=0.01,
        label="**Andel syke** (prior)", show_value=True,
    )
    sens_slider = mo.ui.slider(0.5, 1.0, step=0.01, value=0.9, label="**Testen finner** (TPR)", show_value=True)
    fpr_slider = mo.ui.slider(0.0, 0.2, step=0.005, value=0.05, label="**Falsk alarm** (FPR)", show_value=True)
    return fpr_slider, prev_slider, sens_slider


@app.cell(hide_code=True)
def _(fpr_slider, prev_slider, sens_slider):
    _p, _s, _f = prev_slider.value, sens_slider.value, fpr_slider.value
    _num = _s * _p
    _evid = _s * _p + _f * (1 - _p)
    _post = _num / _evid
    mo.vstack([
        mo.hstack([prev_slider, sens_slider, fpr_slider], justify="start", gap=2),
        disease_figure(_p, _s, _f),
        mo.md(rf"""
    *Figur 1.* Venstre: $10\,000$ personer i $100$ blokker à $100$. Mørk oransje er syke med positiv test, lys oransje er syke som testen ikke fant, blå er friske med falsk alarm, og grå er friske med negativ test. Med $1\,\%$ syke er det nøyaktig én oransje blokk, mens de falske alarmene fyller omtrent fem blå blokker. Høyre: vi ser **bare** på dem som testet positivt. Andelen oransje der er svaret på «hvor sannsynlig er det at jeg er syk, gitt positiv test?». Med Bayes' teorem:

    $$
    P(\text{{syk}}\mid\text{{pos}})=\frac{{P(\text{{pos}}\mid\text{{syk}})\,P(\text{{syk}})}}{{P(\text{{pos}})}}
    =\frac{{{tex(_s, 2)}\cdot{tex(_p, 3)}}}{{{tex(_s, 2)}\cdot{tex(_p, 3)}+{tex(_f, 3)}\cdot{tex(1 - _p, 3)}}}
    ={tex(_post, 3)} .
    $$

    **Prøv:** (1) Sett andelen syke til $0{{,}}5$. Nå er en positiv test et sterkt tegn på sykdom. (2) Sett den tilbake til $0{{,}}01$ og dra TPR helt til $1{{,}}0$. Posterior endrer seg nesten ikke. Det er de **falske alarmene hos de mange friske** som holder svaret nede. (3) Senk falsk alarm mot $0$. Først da blir en positiv test overbevisende.
    """),
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 1.4 De fire leddene har navn

    Når vi klassifiserer, er $A$ en **klasse** $C_k$ (for eksempel «syk», eller «overlevde» med $k=1$) og $B$ er **dataene** $x$ vi observerer (testresultatet, eller alle featurene til en passasjer). Da blir Bayes' teorem (notatene likn. 35):

    $$
    \underbrace{p(C_k\mid x)}_{\text{posterior}}=\frac{\overbrace{p(x\mid C_k)}^{\text{likelihood}}\;\overbrace{p(C_k)}^{\text{prior}}}{\underbrace{p(x)}_{\text{evidens}}}
    $$

    | Ledd | Navn | Med ord | I testeksemplet |
    |---|---|---|---|
    | $p(C_k)$ | **prior** (*prior*, «på forhånd») | Hvor vanlig klassen er **før** vi ser på dette datapunktet. I praksis: **klassefordelingen i treningsdataene**. Legg merke til at $x$ ikke er med. | $p(\text{syk})=\tfrac{100}{10\,000}=0{,}01$ |
    | $p(x\mid C_k)$ | **likelihood** (*likelihood*) | Hvor godt dataene **passer med** klassen: hvor vanlig er $x$ blant dem i klasse $k$? Én for hver klasse. | $p(\text{pos}\mid\text{syk})=\tfrac{90}{100}=0{,}90$ og $p(\text{pos}\mid\text{frisk})=\tfrac{495}{9900}=0{,}05$ |
    | $p(x)$ | **evidens** (*evidence*) | Hvor vanlig $x$ er **totalt**, uansett klasse. Legg merke til at $C_k$ ikke er med. | $p(\text{pos})=\tfrac{585}{10\,000}=0{,}0585$ |
    | $p(C_k\mid x)$ | **posterior** (*posterior*, «etterpå») | Det vi vil vite: sannsynligheten for klassen **etter** at vi har sett dataene. | $p(\text{syk}\mid\text{pos})=\tfrac{90}{585}\approx0{,}154$ |

    Alle fire kan **telles** fra samme tabell:

    | | Positiv test | Negativ test | Sum |
    |---|---|---|---|
    | **Syk** | $90$ | $10$ | $100$ |
    | **Frisk** | $495$ | $9405$ | $9900$ |
    | **Sum** | $585$ | $9415$ | $10\,000$ |

    - **Prior:** radsummen delt på alle: $\tfrac{100}{10\,000}$.
    - **Likelihood:** én celle delt på **radsummen** (vi zoomer inn på en klasse): $\tfrac{90}{100}$.
    - **Evidens:** kolonnesummen delt på alle: $\tfrac{585}{10\,000}$.
    - **Posterior:** én celle delt på **kolonnesummen** (vi zoomer inn på dataene vi så): $\tfrac{90}{585}$.

    Sett inn og sjekk: $\dfrac{0{,}90\cdot0{,}01}{0{,}0585}=\dfrac{0{,}009}{0{,}0585}\approx0{,}154$. Samme svar.

    **Metafor: en værmelding i hodet.** Prioren er det du tror før du ser ut av vinduet («i Bergen regner det ofte»). Likelihooden er hvor godt det du ser passer med hvert vær («mørke skyer er vanlig når det skal regne, uvanlig når det skal bli sol»). Posterior er det du tror etterpå. Bayes' teorem er regelen for å **oppdatere** troen din med nye observasjoner.
    """)
    return


@app.cell(hide_code=True)
def _():
    where_used(r"""
    Dette er forklaringen vi lovet i **03** (del 7.1, *prior probability shift*). Når bare $1\,\%$ er syke, er prioren $p(\text{syk})=0{,}01$ en liten faktor i telleren. Likelihooden må da være svært tydelig for å vippe posterior over $0{,}5$, akkurat som i figur 1. Derfor drar ubalanserte data prediksjonene mot majoritetsklassen. Oversampling og vektet tap i 03 er måter å endre den **effektive prioren** på.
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
            "Sett P(A ∩ B) = P(A)·P(B) og del på P(B)": r"$P(A\cap B)=P(A)P(B)$ gjelder bare hvis $A$ og $B$ er **uavhengige** (00, del 3.3). Bayes' teorem trenger ingen slik antakelse; da hadde vi bare fått $P(A\mid B)=P(A)$.",
            "Bytt plass på A og B, slik at P(A|B) = P(B|A)": r"Det er nettopp fellen Bayes' teorem redder oss fra. Basketballeksemplet viser at de to kan være helt forskjellige.",
            "Del begge sider av P(A|B)·P(B) = P(B|A)·P(A) på P(B)": r"Det er hele utledningen (notatene likn. 33–34). Begge uttrykkene er lik $P(A\cap B)$, så de er like hverandre.",
            "Gang begge sider av P(A|B) = P(A ∩ B)/P(B) med P(A)": r"Da får du $P(A\mid B)\,P(A)=P(A\cap B)\,P(A)/P(B)$, som ikke er noe nyttig. Nøkkelen er å skrive $P(A\cap B)$ på **to** måter og sette dem like.",
        },
        correct="Del begge sider av P(A|B)·P(B) = P(B|A)·P(A) på P(B)",
    )
    calc_1_2 = mo.ui.number(label=r"$P(\text{spam}\mid\text{«gratis»})=$")
    quiz_1_3 = mc_quiz(
        {
            "Prior": r"Prioren er $P(\text{spam})=\tfrac{50}{200}$: hvor vanlig klassen er **før** vi ser på e-posten. Den har ingen data $x$ i seg.",
            "Likelihood": r"$P(\text{«gratis»}\mid\text{spam})$ sier hvor godt dataene («inneholder gratis») **passer med** klassen spam. Dataene står foran streken, klassen bak.",
            "Evidens": r"Evidensen er $P(\text{«gratis»})=\tfrac{55}{200}$: hvor vanlig ordet er **totalt**, uansett klasse. Den har ingen klasse i seg.",
            "Posterior": r"Posterior er motsatt vei: $P(\text{spam}\mid\text{«gratis»})$, klassen **gitt** dataene. Se hva som står bak streken.",
        },
        correct="Likelihood",
    )
    return calc_1_2, quiz_1_1, quiz_1_3


@app.cell(hide_code=True)
def _(quiz_1_1):
    quiz_block(r"**Spørsmål 1.1.** Vi vet at $P(A\cap B)=P(A\mid B)P(B)=P(B\mid A)P(A)$. Hvilket steg gir Bayes' teorem?", quiz_1_1)
    return


@app.cell(hide_code=True)
def _(calc_1_2):
    calc_block(
        r"""**Spørsmål 1.2.** Et e-postfilter har sett $200$ e-poster: $50$ er spam og $150$ er vanlige. Ordet «gratis» står i $40$ av spam-e-postene og i $15$ av de vanlige. En ny e-post inneholder «gratis». Hva er $P(\text{spam}\mid\text{«gratis»})$? Svar med tre desimaler.""",
        calc_1_2, 40 / 55, 0.005,
        r"""
    **Ved telling:** zoom inn på e-postene som inneholder «gratis»: $40+15=55$. Av dem er $40$ spam.

    $$P(\text{spam}\mid\text{«gratis»})=\frac{40}{55}\approx0{,}727 .$$

    **Med Bayes' teorem**, ledd for ledd:

    - prior $P(\text{spam})=\tfrac{50}{200}=0{,}25$;
    - likelihood $P(\text{«gratis»}\mid\text{spam})=\tfrac{40}{50}=0{,}8$;
    - evidens $P(\text{«gratis»})=\tfrac{55}{200}=0{,}275$;
    - posterior $\dfrac{0{,}8\cdot0{,}25}{0{,}275}=\dfrac{0{,}2}{0{,}275}\approx0{,}727$.

    Fellen er å svare $0{,}8$: det er $P(\text{«gratis»}\mid\text{spam})$, spørsmålet snudd.
    """,
        hint="Hvilken gruppe står bak streken? Zoom inn på e-postene med «gratis».",
    )
    return


@app.cell(hide_code=True)
def _(quiz_1_3):
    quiz_block(r"**Spørsmål 1.3.** I e-posteksemplet over: hva kalles $P(\text{«gratis»}\mid\text{spam})=0{,}8$?", quiz_1_3)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 2. Evidensen $p(x)$: bare en normalisering

    ### 2.1 Den får posteriorene til å summere til 1

    Se på testeksemplet igjen. Telleren i Bayes' teorem, likelihood ganger prior, er en slags **poengsum** for hver klasse:

    | Klasse | $p(x\mid C_k)\,p(C_k)$ |
    |---|---|
    | syk | $0{,}90\cdot0{,}01=0{,}009$ |
    | frisk | $0{,}05\cdot0{,}99=0{,}0495$ |
    | **sum** | $0{,}0585$ |

    Summen er nøyaktig evidensen $p(\text{pos})$! Det er ingen tilfeldighet. Evidensen er alle måtene å få $x$ på, lagt sammen:

    $$
    p(x)=\sum_k p(x\mid C_k)\,p(C_k).
    $$

    Å dele på $p(x)$ gjør altså poengsummene om til **andeler** som summerer til $1$: $\tfrac{0{,}009}{0{,}0585}\approx0{,}154$ og $\tfrac{0{,}0495}{0{,}0585}\approx0{,}846$. Det er det eksamen 2025 (oppgave 2.1) mener med at $p(x)$ «sikrer at posterior-sannsynlighetene over alle klasser utgjør en gyldig sannsynlighetsfordeling».

    **Metafor: å dele en pizza etter poeng.** To lag har fått $9$ og $49{,}5$ poeng. Vil du dele pizzaen etter innsats, deler du hvert lags poeng på summen. Andelene blir $15\,\%$ og $85\,\%$. Men hvilket lag som vant, visste du allerede før du delte.

    ### 2.2 Vi kan droppe den når vi bare skal velge klasse

    Evidensen $p(x)$ er **den samme** for alle klassene: den har ingen $C_k$ i seg. Den skalerer alle poengsummene like mye, så den endrer aldri **hvilken** klasse som er størst. Notatene dropper den derfor og skriver en proporsjonalitet (likn. 36):

    $$
    p(C_k\mid x)\;\propto\;p(x\mid C_k)\,p(C_k).
    $$

    Tegnet $\propto$ leses «proporsjonal med»: lik, bortsett fra en felles faktor. Med to klasser kan du like gjerne se på **forholdet** (notatene likn. 41), der $p(x)$ forkortes bort:

    $$
    \frac{p(C_1\mid x)}{p(C_0\mid x)}=\frac{p(x\mid C_1)\,p(C_1)}{p(x\mid C_0)\,p(C_0)} .
    $$

    Er forholdet større enn $1$, vinner klasse $1$.

    **Hvorfor er dette så nyttig?** For ett testresultat er $p(x)$ lett å telle. Men når $x$ er **alle** featurene til en passasjer, er $p(x)$ en fordeling over alle mulige kombinasjoner av features. Den er svært vanskelig å skrive ned (notatene s. 14). Heldigvis trenger vi den ikke for å velge klasse. Vil vi likevel ha tall som summerer til $1$, deler vi poengsummene på summen deres, slik som over.
    """)
    return


@app.function(hide_code=True)
def score_figure():
    """Left: unnormalised scores p(x|C)p(C) for the disease test. Right: the same divided by p(x)."""
    names = ["syk", "frisk"]
    scores = np.array([0.9 * 0.01, 0.05 * 0.99])
    post = scores / scores.sum()
    fig = Figure(figsize=(9.6, 3.6), layout="constrained")
    ax1, ax2 = fig.subplots(1, 2)
    for ax, vals, title, fmt in [
        (ax1, scores, "Før: poengsum p(x | Cₖ)·p(Cₖ)", "{:.4f}"),
        (ax2, post, "Etter: delt på p(x) = 0,0585", "{:.3f}"),
    ]:
        bars = ax.bar(names, vals, color=[COLORS[1], COLORS[0]], width=0.55)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, fmt.format(v).replace(".", ","), ha="center", va="bottom", fontsize=10)
        ax.set_ylim(0, vals.max() * 1.2)
        ax.set_axisbelow(True)
        ax.set_title(title)
        ax.set_xlabel("klasse")
    ax1.set_ylabel("poengsum")
    ax2.set_ylabel("posterior p(Cₖ | pos)")
    return fig


@app.cell(hide_code=True)
def _():
    mo.vstack([
        score_figure(),
        mo.md(r"""
    *Figur 2.* Testeksemplet med positiv test. Venstre: poengsummene før normalisering. De summerer til $0{,}0585$, ikke til $1$. Høyre: etter deling på evidensen $p(x)=0{,}0585$ summerer de til $1$. Søylene har **samme form** i begge panelene. Det er derfor $p(x)$ ikke kan endre hvilken klasse som vinner.
    """),
    ])
    return


@app.cell(hide_code=True)
def _():
    exam_trap(r"""
    $p(x)$ er **ikke** «sannsynligheten for å observere $x$ når klassen er $C=1$». Det er **likelihooden** $p(x\mid C=1)$. Evidensen $p(x)$ har **ingen** klasse i seg, den er den samme for alle klassene, og den bestemmer **ikke** hvilken klasse som vinner (eksamen 2025, oppgave 2.1). Den normaliserer bare.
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
    calc_2_1 = mo.ui.number(label=r"$p(C_1\mid x)=$")
    quiz_2_2 = mc_quiz(
        {
            "Fordi p(x) alltid er 1": r"$p(x)$ er vanligvis langt under $1$; i testeksemplet er den $0{,}0585$. Poenget er at den er **lik for alle klasser**, ikke at den er $1$.",
            "Fordi p(x) er det samme som likelihooden p(x | C)": r"Dette er eksamensfellen. Likelihooden har en klasse bak streken og er forskjellig for hver klasse. $p(x)$ har ingen klasse i seg.",
            "Fordi p(x) er så liten at den ikke betyr noe": r"Størrelsen spiller ingen rolle. Å dele på et lite tall gjør tvert imot tallene **større**. Det som teller, er at alle klassene deles på det samme.",
            "Fordi p(x) er lik for alle klassene, så den skalerer alle poengsummene like mye": r"Akkurat. Deler du begge poengsummene på samme tall, vinner fortsatt den samme. Du mister bare at tallene summerer til $1$.",
        },
        correct="Fordi p(x) er lik for alle klassene, så den skalerer alle poengsummene like mye",
    )
    return calc_2_1, quiz_2_2


@app.cell(hide_code=True)
def _(calc_2_1):
    calc_block(
        r"""**Spørsmål 2.1.** En klassifikator med to klasser har regnet ut poengsummene $p(x\mid C_1)\,p(C_1)=0{,}006$ og $p(x\mid C_0)\,p(C_0)=0{,}002$. Hva er posterior $p(C_1\mid x)$?""",
        calc_2_1, 0.75, 0.005,
        r"""
    Evidensen er summen av poengsummene: $p(x)=0{,}006+0{,}002=0{,}008$.

    $$p(C_1\mid x)=\frac{0{,}006}{0{,}008}=0{,}75,\qquad p(C_0\mid x)=\frac{0{,}002}{0{,}008}=0{,}25 .$$

    De summerer til $1$, som de skal. Fellen er å svare $0{,}006$: det er bare telleren, ikke en sannsynlighet.
    """,
        hint="Evidensen p(x) er summen av poengsummene for alle klassene.",
    )
    return


@app.cell(hide_code=True)
def _(quiz_2_2):
    quiz_block(r"**Spørsmål 2.2.** Hvorfor kan vi droppe $p(x)$ når vi bare skal finne den mest sannsynlige klassen?", quiz_2_2)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 3. Naiv Bayes

    ### 3.1 Problemet: $x$ er mange features på en gang

    I testeksemplet var $x$ ett tall: positiv eller negativ. En passasjer har mange features: $x=(x_1,x_2,\dots,x_n)$, for eksempel kjønn, billettklasse og alder. Likelihooden $p(x\mid C_k)$ er da sannsynligheten for **hele kombinasjonen** på en gang, en **simultanfordeling** (*joint distribution*) over alle featurene. For å telle den trenger du mange passasjerer med **nøyaktig samme** kombinasjon. Det har du sjelden. Del 4 viser hvor ille det blir.

    ### 3.2 Den naive antakelsen

    Løsningen er å **anta** at featurene er uavhengige av hverandre **innenfor hver klasse**. Det kalles **betinget uavhengighet** (*conditional independence*): blant dem som overlevde, sier kjønnet ingenting om billettklassen, og omvendt. Da kan vi gange sammen én sannsynlighet per feature, akkurat som $P(A\cap B)=P(A)P(B)$ for uavhengige hendelser (00, del 3.3):

    $$
    p(x_1,\dots,x_n\mid C_k)=p(x_1\mid C_k)\cdot p(x_2\mid C_k)\cdots p(x_n\mid C_k)=\prod_{i=1}^{n}p(x_i\mid C_k).
    $$

    Satt inn i Bayes uten $p(x)$ (notatene likn. 37–38):

    $$
    p(C_k\mid x)\;\propto\;p(C_k)\prod_{i=1}^{n}p(x_i\mid C_k),
    \qquad
    \hat y=\arg\max_k\;p(C_k)\prod_{i=1}^{n}p(x_i\mid C_k).
    $$

    $\prod$ betyr «gang sammen» og $\arg\max_k$ betyr «den $k$-en som gir størst verdi» (00, del 6). I ord: **for hver klasse, ta prioren og gang med én likelihood per feature. Velg klassen med størst produkt.**

    **Metafor: en detektiv som vurderer ett spor om gangen.** Hvert spor (feature) gir sin egen «stemme» for eller mot hver mistenkt (klasse), og stemmene ganges sammen. Detektiven later som sporene ikke henger sammen. Det er naivt: to spor kan godt fortelle det samme. Men det gjør jobben mye enklere.

    ### 3.3 Regneeksempel ved telling

    Notatene (s. 15) overlater tallene til forelesningen. Her er et lite, oppdiktet Titanic-eksempel med $12$ passasjerer og to features: kjønn og billettklasse (1., 2. eller 3. klasse på skipet). Ikke bland billettklassen med **klassen** $C_k$ vi vil predikere (overlevde eller døde).

    | # | Kjønn | Billettklasse | Overlevde |
    |---|---|---|---|
    | 1 | kvinne | 1 | 1 |
    | 2 | kvinne | 1 | 1 |
    | 3 | kvinne | 2 | 1 |
    | 4 | kvinne | 2 | 1 |
    | 5 | mann | 1 | 1 |
    | 6 | kvinne | 3 | 0 |
    | 7 | mann | 1 | 0 |
    | 8 | mann | 2 | 0 |
    | 9 | mann | 2 | 0 |
    | 10 | mann | 3 | 0 |
    | 11 | mann | 3 | 0 |
    | 12 | mann | 3 | 0 |

    **Steg 1: tell opp innenfor hver klasse.**

    | | Overlevde ($C_1$, 5 stk.) | Døde ($C_0$, 7 stk.) |
    |---|---|---|
    | **Prior** $p(C_k)$ | $\tfrac{5}{12}$ | $\tfrac{7}{12}$ |
    | kvinne | $\tfrac45$ | $\tfrac17$ |
    | mann | $\tfrac15$ | $\tfrac67$ |
    | 1. klasse | $\tfrac35$ | $\tfrac17$ |
    | 2. klasse | $\tfrac25$ | $\tfrac27$ |
    | 3. klasse | $\tfrac05$ | $\tfrac47$ |

    Hver likelihood er «antall med denne verdien i klassen» delt på «antall i klassen». Nevneren er $5$ for overlevde og $7$ for døde.

    **Steg 2: en ny passasjer, mann i 2. klasse.** Gang prioren med én likelihood per feature:

    $$
    \begin{aligned}
    \text{overlevde:}\quad &\tfrac{5}{12}\cdot\tfrac15\cdot\tfrac25=\tfrac{2}{60}\approx0{,}0333\\
    \text{døde:}\quad &\tfrac{7}{12}\cdot\tfrac67\cdot\tfrac27=\tfrac{1}{7}\approx0{,}1429
    \end{aligned}
    $$

    **Steg 3: velg den største.** $0{,}1429>0{,}0333$, så $\hat y=$ **døde**. Vil du ha en sannsynlighet, normaliserer du som i del 2: $p(\text{overlevde}\mid x)\approx\dfrac{0{,}0333}{0{,}0333+0{,}1429}\approx0{,}19$.

    ### 3.4 Nullproblemet og Laplace-glatting

    Prøv en **kvinne i 3. klasse**. Ingen av de $5$ som overlevde reiste på 3. klasse, så $p(\text{3. klasse}\mid\text{overlevde})=\tfrac05=0$:

    $$
    \text{overlevde:}\quad\tfrac{5}{12}\cdot\tfrac45\cdot\mathbf 0=0,\qquad
    \text{døde:}\quad\tfrac{7}{12}\cdot\tfrac17\cdot\tfrac47\approx0{,}0476 .
    $$

    Modellen sier at hun dør med **100 % sikkerhet**. Én null i produktet visker ut alt annet, også at hun er kvinne, som er et sterkt tegn på overlevelse. Det er urimelig: vi har bare sett $12$ passasjerer, og «aldri sett» betyr ikke «umulig».

    **Laplace-glatting** (*Laplace smoothing*, «legg til én») fikser dette. Vi later som vi har sett **hver mulige verdi én ekstra gang** i hver klasse:

    $$
    p(x_i=v\mid C_k)=\frac{\text{antall med }x_i=v\text{ i klassen }C_k\;+\;1}{\text{antall i klassen }C_k\;+\;K},
    $$

    der $K$ er antall mulige verdier featuren kan ha. Vi legger til $K$ i nevneren fordi vi la til $1$ for **hver** av de $K$ verdiene; da summerer sannsynlighetene fortsatt til $1$. For kjønn er $K=2$, for billettklasse er $K=3$.

    Kvinne i 3. klasse med glatting:

    $$
    \begin{aligned}
    \text{overlevde:}\quad &\tfrac{5}{12}\cdot\tfrac{4+1}{5+2}\cdot\tfrac{0+1}{5+3}=\tfrac{5}{12}\cdot\tfrac57\cdot\tfrac18\approx0{,}0372\\
    \text{døde:}\quad &\tfrac{7}{12}\cdot\tfrac{1+1}{7+2}\cdot\tfrac{4+1}{7+3}=\tfrac{7}{12}\cdot\tfrac29\cdot\tfrac12\approx0{,}0648
    \end{aligned}
    $$

    Fortsatt **døde**, men nå med $p(\text{overlevde}\mid x)\approx\tfrac{0{,}0372}{0{,}0372+0{,}0648}\approx0{,}36$ i stedet for $0$. Kjønnet får være med i vurderingen igjen. Glattingen endrer tallene mest der vi har lite data, og nesten ikke der vi har mye.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 3.5 Det samme i kode

    Koden under gjør nøyaktig det vi gjorde for hånd. Les den linje for linje; den er kort.
    """)
    return


@app.cell
def _():
    passasjerer = pd.DataFrame({
        "kjønn":         ["kvinne"] * 4 + ["mann"] + ["kvinne"] + ["mann"] * 6,
        "billettklasse": [1, 1, 2, 2, 1, 3, 1, 2, 2, 3, 3, 3],
        "overlevde":     [1] * 5 + [0] * 7,
    })
    return (passasjerer,)


@app.function
def nb_score(df, person, c, glatting=False):
    """Naiv Bayes-poengsum p(C_k) · Π p(x_i | C_k), ved telling i df."""
    gruppe = df[df["overlevde"] == c]                   # passasjerene i klassen C_k (c = 0 eller 1)
    score = len(gruppe) / len(df)                       # prior p(C_k)
    for feature, verdi in person.items():
        antall = (gruppe[feature] == verdi).sum()
        if glatting:
            K = df[feature].nunique()                   # antall mulige verdier
            score *= (antall + 1) / (len(gruppe) + K)   # Laplace: +1 og +K
        else:
            score *= antall / len(gruppe)               # likelihood p(x_i | C_k)
    return score


@app.cell
def _(passasjerer):
    nye = {
        "mann, 2. klasse": {"kjønn": "mann", "billettklasse": 2},
        "kvinne, 3. klasse": {"kjønn": "kvinne", "billettklasse": 3},
    }
    rader = []
    for navn, person in nye.items():
        for glatt in (False, True):
            s1 = nb_score(passasjerer, person, 1, glatt)
            s0 = nb_score(passasjerer, person, 0, glatt)
            rader.append({
                "passasjer": navn,
                "glatting": glatt,
                "poeng overlevde": round(s1, 4),
                "poeng døde": round(s0, 4),
                "p(overlevde | x)": round(s1 / (s1 + s0), 3),
                "prediksjon": "overlevde" if s1 > s0 else "døde",
            })
    pd.DataFrame(rader)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Tallene stemmer med utregningene for hånd. Legg merke til at glatting også flytter mannen i 2. klasse litt (fra $0{,}189$ til $0{,}247$), selv om han ikke hadde noen null: med bare $5$ og $7$ passasjerer per klasse betyr én ekstra «late som»-observasjon mye. Prediksjonen er den samme. I praksis glatter man alltid, slik du gjorde i prosjekt 2.

    **Logaritmer mot bittesmå tall.** Med mange features ganger vi sammen mange tall under $1$, og produktet kan bli så lite at datamaskinen runder det til $0$ (00, del 2.3). Derfor summerer man **logaritmer** i stedet: $\ln\bigl(p(C_k)\prod_i p(x_i\mid C_k)\bigr)=\ln p(C_k)+\sum_i\ln p(x_i\mid C_k)$. Logaritmen bevarer rekkefølgen, så $\arg\max$ blir den samme. Du gjorde akkurat dette i **prosjekt 2**, og normaliserte til slutt med sigmoid av differansen:

    ```python
    p_overlevde = 1 / (1 + np.exp(log_score[0] - log_score[1]))
    ```

    Det er det samme som $\dfrac{s_1}{s_1+s_0}$, for $\dfrac{1}{1+e^{\ln s_0-\ln s_1}}=\dfrac{1}{1+s_0/s_1}=\dfrac{s_1}{s_1+s_0}$. Sigmoid-funksjonen fra 02 dukker opp igjen.

    ### 3.6 Tall-features: gaussisk likelihood

    Kjønn og billettklasse har få verdier, så vi kan telle. Men en feature som **alder** kan ha mange verdier, og det er kanskje ingen i treningsdataene som er nøyaktig $37$ år. Da antar vi at featuren er **normalfordelt** (00, del 5.3) innenfor hver klasse:

    1. For hver klasse: regn ut **gjennomsnittet** $\mu_k$ og **standardavviket** $\sigma_k$ av featuren.
    2. For en ny verdi $x_i$: bruk **høyden på klokkekurven** som likelihood,

    $$
    p(x_i\mid C_k)=\frac{1}{\sigma_k\sqrt{2\pi}}\,e^{-\frac{(x_i-\mu_k)^2}{2\sigma_k^2}} .
    $$

    Høyden kan godt være større enn $1$. Det gjør ingenting, for vi sammenligner bare klassene. Akkurat slik gjorde du det for `age`, `provisions_kg`, `family_aboard` og `prior_voyages` i **prosjekt 2**, med telling og +1-glatting for de kategoriske featurene.

    Figuren under bruker oppdiktede tall i samme ånd som prosjekt 2, for featuren «antall tidligere tokt».
    """)
    return


@app.function(hide_code=True)
def gauss_pdf(x, mu, sd):
    """Normal density N(x; mu, sd)."""
    return np.exp(-((x - mu) ** 2) / (2 * sd**2)) / (sd * np.sqrt(2 * np.pi))


@app.function(hide_code=True)
def gauss_nb_figure(mu1=4.0, sd1=2.5, mu0=2.5, sd0=1.5, x_ok=3, x_far=12, train_max=9):
    """Class-wise normal densities for one numeric feature. Left: linear y-axis with a typical
    value. Right: log y-axis showing how the ratio explodes far outside the training range."""
    xs = np.linspace(0, 14, 400)
    fig = Figure(figsize=(10.8, 3.9), layout="constrained")
    ax1, ax2 = fig.subplots(1, 2)
    for ax in (ax1, ax2):
        ax.axvspan(0, train_max, color="#e1e0d9", alpha=0.45, linewidth=0, label=f"treningsdata (0–{train_max})")
        ax.plot(xs, gauss_pdf(xs, mu1, sd1), color=COLORS[2], label=f"overlevde: μ={mu1:g}, σ={sd1:g}")
        ax.plot(xs, gauss_pdf(xs, mu0, sd0), color=COLORS[7], label=f"døde: μ={mu0:g}, σ={sd0:g}")
        ax.set_xlabel("antall tidligere tokt  xᵢ")
        ax.set_xlim(0, 14)
    for x, ax in [(x_ok, ax1), (x_far, ax2)]:
        h1, h0 = gauss_pdf(x, mu1, sd1), gauss_pdf(x, mu0, sd0)
        ax.axvline(x, color=INK_MUTED, linestyle="--", linewidth=1.2)
        ax.plot([x], [h1], "o", color=COLORS[2], zorder=5)
        ax.plot([x], [h0], "o", color=COLORS[7], zorder=5)
    ax1.set_ylabel("p(xᵢ | klasse)  (høyden på kurven)")
    ax1.set_title(f"Vanlig verdi xᵢ = {x_ok}: forholdet er moderat")
    ax1.legend(loc="upper right", fontsize=8.5)
    ax2.set_yscale("log")
    ax2.set_ylim(1e-12, 1)
    ax2.set_ylabel("p(xᵢ | klasse), logaritmisk akse")
    ax2.set_title(f"Langt ute, xᵢ = {x_far}: forholdet eksploderer")
    return fig


@app.cell(hide_code=True)
def _():
    _h1, _h0 = gauss_pdf(3, 4.0, 2.5), gauss_pdf(3, 2.5, 1.5)
    _f1, _f0 = gauss_pdf(12, 4.0, 2.5), gauss_pdf(12, 2.5, 1.5)
    mo.vstack([
        gauss_nb_figure(),
        mo.md(rf"""
    *Figur 3.* Én normalfordeling per klasse for featuren «antall tidligere tokt» (oppdiktede tall). Treningsdataene går fra $0$ til $9$ (grått felt). Venstre: for $x_i=3$ er høydene ${tex(_h1, 3)}$ (overlevde) og ${tex(_h0, 3)}$ (døde). Forholdet er ${tex(_h1 / _h0, 2)}$, så featuren vipper svaret bare litt (mot døde). Høyre (logaritmisk akse): for $x_i=12$, **utenfor** treningsdataene, er høydene ${tex(_f1 * 1e4, 1)}\cdot10^{{-4}}$ og ${tex(_f0 * 1e10, 1)}\cdot10^{{-10}}$. Forholdet blir omtrent ${tex(_f1 / _f0 / 1e6, 1)}\cdot10^6$: denne **ene** featuren overdøver alle de andre. Det er nøyaktig det du så i prosjekt 2.
    """),
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 3.7 Hva betyr «naiv», og hvorfor er svaret ikke kalibrert?

    **«Naiv» betyr at modellen *antar* betinget uavhengighet.** Den sjekker ikke om antakelsen holder, og den krever det heller ikke. Den regner bare **som om** den holdt (notatene s. 15). Antakelsen stemmer sjelden helt. I prosjekt 2 skrev du selv at noen features var korrelerte. Likevel virker Naiv Bayes ofte godt for å **velge klasse**, fordi det bare trengs at riktig klasse får **størst** poengsum. Tallene kan være feil, så lenge rekkefølgen blir riktig.

    **Hva skjer når antakelsen ikke holder?** Tenk deg spam-features som «inneholder *free*» og «inneholder *offer*». De dukker ofte opp **sammen**. Naiv Bayes teller dem som to uavhengige bevis, så samme informasjon telles **to ganger**. Klassifikatoren kan fortsatt regne ut et svar, og det er ofte riktig klasse. Men den blir **for sikker**.

    **Ikke kalibrert.** Notatene sier at tallet Naiv Bayes gir, «ikke er kalibrert, så den er ikke en ekte posterior» (s. 15). Kalibrert betyr at når modellen sier $90\,\%$, skjer det i omtrent $90\,\%$ av tilfellene. Naiv Bayes er bare god på **rekkefølgen**: hvilken klasse som er størst, «så lenge vi beregner begge på samme måte (og antakelsene våre holder!)».

    **Eksempelet fra prosjekt 2.** Endre hadde `prior_voyages = 12`, mens den største verdien i treningsdataene var $9$. Naiv Bayes ga $P(\text{overleve}\mid\text{Endre})\approx0{,}99999999995$. Uten `prior_voyages` ble det $0{,}938$. Begge sier «overlever», men det første tallet er åpenbart altfor sikkert: én gaussisk likelihood langt ute i halen (figur 3, høyre) dominerte hele produktet. Lærdommen: **les Naiv Bayes-tallet som en rangering, ikke som en presis sannsynlighet**, og vær ekstra skeptisk når en verdi ligger utenfor treningsdataene.
    """)
    return


@app.cell(hide_code=True)
def _():
    exam_trap(r"""
    «Feature-ene må være statistisk uavhengige i det faktiske datasettet» er **feil**. Naiv Bayes **antar** betinget uavhengighet, også når de sanne dataene bryter antakelsen. Den kan fortsatt regne ut en posterior med avhengige features; den blir bare mindre presis (eksamen 2025, oppgave 2.2).
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### Test deg selv (del 3)

    Bruk tabellen med $12$ passasjerer i del 3.3.
    """)
    return


@app.cell(hide_code=True)
def _():
    calc_3_1 = mo.ui.number(label=r"$p(\text{overlevde}\mid\text{kvinne, 1. klasse})=$")
    quiz_3_2 = mc_quiz(
        {
            "For å gjøre featurene uavhengige av hverandre": r"Glatting endrer ikke hvordan featurene henger sammen. Uavhengighet er en **antakelse** modellen gjør, ikke noe glattingen skaper.",
            "For at én verdi som aldri ble sett i en klasse ikke skal gjøre hele produktet til 0": r"Akkurat. Uten glatting overstyrer én null alle de andre featurene, som for kvinnen i 3. klasse.",
            "For å normalisere posterior slik at den summerer til 1": r"Det er jobben til evidensen $p(x)$ (del 2). Glatting virker på likelihoodene $p(x_i\mid C_k)$, før normaliseringen.",
            "For å gi den sjeldne klassen høyere prior": r"Glatting rører ikke prioren her, og den favoriserer ingen klasse. Å endre prioren er det resampling og vektet tap i 03 gjør.",
        },
        correct="For at én verdi som aldri ble sett i en klasse ikke skal gjøre hele produktet til 0",
    )
    calc_3_3 = mo.ui.number(label=r"$p(\text{1. klasse}\mid\text{døde})$ med glatting $=$")
    quiz_3_4 = mc_quiz(
        {
            "Modellen krever at featurene faktisk er uavhengige, ellers kan den ikke brukes": r"Den kan brukes uansett. Den regner som om antakelsen holdt. Med avhengige features blir svaret mindre presist, ikke umulig.",
            "Modellen ignorerer prioren og ser bare på likelihoodene": r"Prioren er med: $p(C_k)\prod_i p(x_i\mid C_k)$. Det er nettopp prioren som drar mot majoritetsklassen ved ubalanse.",
            "Modellen antar at featurene er uavhengige innenfor hver klasse, selv om det ikke trenger å stemme": r"Riktig. «Naiv» er antakelsen, ikke et krav til dataene (notatene s. 15, eksamen 2025, oppgave 2.2).",
            "Modellen ser bare på én feature om gangen og velger den beste": r"Den bruker **alle** featurene og ganger sammen bidragene deres. Å velge én feature om gangen likner mer på et beslutningstre (06).",
        },
        correct="Modellen antar at featurene er uavhengige innenfor hver klasse, selv om det ikke trenger å stemme",
    )
    quiz_3_5 = mc_quiz(
        {
            "Endre overlever med tilnærmet full sikkerhet": r"Tallet er ikke en ekte posterior (notatene s. 15). Uten `prior_voyages` ble det $0{,}938$; så stor forskjell fra én feature viser at tallet ikke kan tas bokstavelig.",
            "Tallet er evidensen p(x) for Endre": r"$p(x)$ er det vi deler på for å normalisere. Tallet er den normaliserte poengsummen for «overlever».",
            "Resultatet er ugyldig, fordi en posterior aldri kan være så nær 1": r"En posterior kan godt være nær $1$ når bevisene er sterke. Problemet her er at bevisene er **overvurdert**, ikke at tallet er nær $1$.",
            "Modellen mener at overlevelse er mest sannsynlig, men tallet er ikke kalibrert og er altfor sikkert": r"Riktig. Naiv Bayes er god på rekkefølgen, ikke på den presise sannsynligheten. Her drev en verdi utenfor treningsdataene og avhengige features tallet mot $1$.",
        },
        correct="Modellen mener at overlevelse er mest sannsynlig, men tallet er ikke kalibrert og er altfor sikkert",
    )
    return calc_3_1, calc_3_3, quiz_3_2, quiz_3_4, quiz_3_5


@app.cell(hide_code=True)
def _(calc_3_1):
    calc_block(
        r"""**Spørsmål 3.1.** En ny passasjer er **kvinne i 1. klasse**. Bruk Naiv Bayes **uten** glatting. Hva er $p(\text{overlevde}\mid x)$ etter normalisering? Svar med tre desimaler.""",
        calc_3_1, 0.2 / (0.2 + 1 / 84), 0.005,
        r"""
    **Poengsummer** (prior ganger én likelihood per feature):

    $$
    \begin{aligned}
    \text{overlevde:}\quad &\tfrac{5}{12}\cdot\tfrac45\cdot\tfrac35=\tfrac{60}{300}=0{,}2\\
    \text{døde:}\quad &\tfrac{7}{12}\cdot\tfrac17\cdot\tfrac17=\tfrac{1}{84}\approx0{,}0119
    \end{aligned}
    $$

    **Normaliser** (del 2): $p(\text{overlevde}\mid x)=\dfrac{0{,}2}{0{,}2+0{,}0119}\approx0{,}944$.

    Prediksjonen er **overlevde**. Både kjønn og billettklasse peker samme vei, og produktet forsterker det.
    """,
        hint="Regn poengsummen p(C)·p(kvinne|C)·p(1. klasse|C) for begge klasser, og del den ene på summen.",
    )
    return


@app.cell(hide_code=True)
def _(quiz_3_2):
    quiz_block(r"**Spørsmål 3.2.** Hvorfor bruker vi Laplace-glatting (+1 i telleren) i Naiv Bayes?", quiz_3_2)
    return


@app.cell(hide_code=True)
def _(calc_3_3):
    calc_block(
        r"""**Spørsmål 3.3.** Hva er $p(\text{1. klasse}\mid\text{døde})$ **med** Laplace-glatting? Svar med tre desimaler.""",
        calc_3_3, 0.2, 0.005,
        r"""
    Blant de $7$ som døde, reiste $1$ på 1. klasse. Featuren «billettklasse» har $K=3$ mulige verdier.

    $$p(\text{1. klasse}\mid\text{døde})=\frac{1+1}{7+3}=\frac{2}{10}=0{,}2 .$$

    Uten glatting var den $\tfrac17\approx0{,}143$. Fellen er å legge til $1$ i nevneren i stedet for $K$: da summerer ikke sannsynlighetene for de tre klassene til $1$.
    """,
        hint="+1 i telleren, + K i nevneren, der K er antall mulige verdier for featuren.",
    )
    return


@app.cell(hide_code=True)
def _(quiz_3_4):
    quiz_block(r"**Spørsmål 3.4.** Hva betyr «naiv» i Naiv Bayes?", quiz_3_4)
    return


@app.cell(hide_code=True)
def _(quiz_3_5):
    quiz_block(r"**Spørsmål 3.5.** I prosjekt 2 ga Naiv Bayes $P(\text{overleve}\mid\text{Endre})\approx0{,}99999999995$, med `prior_voyages = 12` (maks i treningsdataene var $9$). Hva er den beste tolkningen?", quiz_3_5)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 4. Hvorfor ikke bare telle hele kombinasjonen?

    Naiv Bayes er en snarvei. Hvorfor ikke regne ut den ekte likelihooden $p(x_1,\dots,x_n\mid C_k)$ direkte, uten antakelser? Notatene (s. 15–16) sier at det er «vanskelig (kanskje umulig)» når featurene er avhengige. Grunnen er **antall kombinasjoner**.

    **I det lille eksemplet.** Kjønn ($2$ verdier) og billettklasse ($3$ verdier) gir $2\cdot3=6$ kombinasjoner for hver av de to klassene. Vi har bare $5$ som overlevde å fordele på seks ruter. «Kvinne i 3. klasse» har null passasjerer blant de overlevende og bare én blant de døde. Å telle én rute med én passasjer i er ikke et estimat; det er flaks. Naiv Bayes trenger i stedet bare $2+3=5$ tall per klasse, og hvert av dem telles fra **alle** passasjerene i klassen.

    **Med tall-features.** Notatene tenker seg tre kontinuerlige features og lager et **histogram** med $10$ **bins** (søyler, *bins*) per akse. Et histogram i tre dimensjoner er en kube delt i $10\cdot10\cdot10=1000$ små bokser. Krever vi $10$ datapunkter per boks, trenger vi $10\cdot1000=10\,000$ datapunkter. Det går an. Men hva med flere features?

    | | Full simultanfordeling | Naiv Bayes |
    |---|---|---|
    | Hva estimeres | ett $d$-dimensjonalt histogram | $d$ separate histogrammer med én akse hver |
    | Antall bins, $10$ per feature | $10^d$ (ganges) | $10\cdot d$ (legges sammen) |
    | $d=3$ | $1000$ | $30$ |
    | $d=10$ | $10\,000\,000\,000$ | $100$ |

    Avhengighet mellom features er nettopp informasjon som bare finnes **i kombinasjonene**. For å fange den må vi fylle alle boksene. Det er dimensjonsforbannelsen.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 5. Dimensjonsforbannelsen

    ### 5.1 Metafor: å finne en venn

    Du skal møte en venn, men har bare avtalt «et sted på området».

    - **På en sti** på $100$ meter: du går stien fra ende til ende og finner vennen raskt.
    - **På en fotballbane** på $100\times100$ meter: nå er det $100$ ganger så mye å lete over.
    - **I et kontorbygg** med $100$ etasjer à $100\times100$ meter: igjen $100$ ganger mer.

    Hver nye retning **ganger** plassen med det samme tallet. Med like mange mennesker på området blir det stadig tommere. Data er det samme: hver ny feature er en ny retning, og den samme datamengden sprer seg tynnere og tynnere. (Metaforen halter på ett punkt: i maskinlæring er det ikke en venn du leter etter, men nok datapunkter i **hver** del av rommet til å kunne si noe om den.)

    ### 5.2 Regelen: $10^d$ bins og $10^{d+1}$ datapunkter

    Med $10$ bins per feature og $d$ features:

    $$
    \text{antall bins}=\underbrace{10\cdot10\cdots10}_{d\text{ ganger}}=10^d,
    \qquad
    \text{antall datapunkter}=10\ \text{per bin}\cdot10^d=10^{d+1}.
    $$

    Notatenes **Tabell 5** (s. 16):

    | Dimensjoner $d$ | Bins $10^d$ | Datapunkter $10^{d+1}$ |
    |---|---|---|
    | $1$ | $10$ | $10^2=100$ |
    | $3$ | $10^3=1000$ | $10^4=10\,000$ |
    | $10$ | $10^{10}$ | $10^{11}$ |
    | $784$ | $10^{784}$ | $10^{785}$ |

    **MNIST** er et kjent datasett med håndskrevne sifre. Hvert bilde er $28\times28=784$ piksler, og **hver piksel er en feature**. Så $d=784$. Til sammenligning finnes det omtrent $10^{82}$ atomer i universet (notatene s. 16). Vi kan aldri samle $10^{785}$ bilder. Likevel virker modeller på MNIST, fordi de ikke prøver å fylle hele rommet: bildene ligger på en liten del av det, og modellene gjør antakelser (som Naiv Bayes gjør).

    Ett eksempel til: $d=4$ gir $10^4=10\,000$ bins og $10^5=100\,000$ datapunkter. Fellen er å blande de to: datapunktene har **én ekstra** tierpotens, fordi det skal være $10$ i hver bin.
    """)
    return


@app.function(hide_code=True)
def empty_bins_figure(n=50, seed=3):
    """The same n random points in 1D (10 bins) and 2D (10×10 bins); empty bins shaded."""
    rng = np.random.default_rng(seed)
    pts = rng.uniform(0, 1, size=(n, 3))
    c1 = np.histogram(pts[:, 0], bins=10, range=(0, 1))[0]
    c2 = np.histogram2d(pts[:, 0], pts[:, 1], bins=10, range=[[0, 1], [0, 1]])[0]
    c3 = np.histogramdd(pts, bins=10, range=[(0, 1)] * 3)[0]
    fig = Figure(figsize=(10.4, 4.0), layout="constrained")
    ax1, ax2 = fig.subplots(1, 2, width_ratios=[1.2, 1])
    ax1.bar(np.arange(10) / 10 + 0.05, c1, width=0.09, color=COLORS[0])
    ax1.set_axisbelow(True)
    ax1.set_xlim(0, 1)
    ax1.set_xlabel("feature 1 (10 bins)")
    ax1.set_ylabel("antall punkter i binen")
    ax1.set_title(f"d = 1: {int((c1 == 0).sum())} av 10 bins tomme")
    for i in range(10):
        for j in range(10):
            if c2[i, j] == 0:
                ax2.add_patch(plt.Rectangle((i / 10, j / 10), 0.1, 0.1, color="#e1e0d9", alpha=0.7, linewidth=0))
    ax2.scatter(pts[:, 0], pts[:, 1], s=16, color=COLORS[0], zorder=3)
    ax2.set_xticks(np.linspace(0, 1, 11))
    ax2.set_yticks(np.linspace(0, 1, 11))
    ax2.set_xticklabels([])
    ax2.set_yticklabels([])
    ax2.grid(True, color="#c3c2b7")
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1)
    ax2.set_aspect("equal")
    ax2.set_xlabel("feature 1")
    ax2.set_ylabel("feature 2")
    ax2.set_title(f"d = 2: {int((c2 == 0).sum())} av 100 bins tomme (grå)")
    return fig, int((c3 == 0).sum())


@app.function(hide_code=True)
def growth_figure(dmax=90):
    """Log-scale growth: bins 10^d and data points 10^(d+1) for the full joint, versus 10·d bins
    for Naive Bayes, with Tabell 5 rows and reference lines."""
    d = np.arange(1, dmax + 1)
    fig = Figure(figsize=(9.6, 4.2), layout="constrained")
    ax = fig.subplots()
    ax.semilogy(d, 10.0 ** (d + 1), color=COLORS[1], label="datapunkter, full fordeling: 10^(d+1)")
    ax.semilogy(d, 10.0**d, color=COLORS[0], linestyle="--", label="bins, full fordeling: 10^d")
    ax.semilogy(d, 10.0 * d, color=COLORS[2], label="bins, Naiv Bayes: 10·d")
    ax.plot([1, 3, 10], [1e2, 1e4, 1e11], "o", color=COLORS[1], zorder=5, label="radene d = 1, 3, 10 i Tabell 5")
    for dd in (1, 3, 10):
        ax.annotate(str(dd), (dd, 10.0 ** (dd + 1)), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=9)
    ax.axhline(8e9, color=INK_MUTED, linewidth=1)
    ax.text(dmax, 8e9 * 3, "mennesker på jorda (≈ 8·10⁹)", ha="right", fontsize=9, color="#52514e")
    ax.axhline(1e82, color=INK_MUTED, linewidth=1)
    ax.text(1, 1e82 * 3, "atomer i universet (≈ 10⁸²)", ha="left", fontsize=9, color="#52514e")
    ax.set_xlim(0, dmax)
    ax.set_ylim(1, 1e93)
    ax.set_xlabel("antall features d")
    ax.set_ylabel("antall (logaritmisk akse)")
    ax.set_title("Bins og datapunkter vokser eksponentielt med d. MNIST (d = 784) er langt utenfor figuren")
    ax.legend(loc="center right", fontsize=9)
    return fig


@app.cell(hide_code=True)
def _():
    _fig, _empty3 = empty_bins_figure()
    mo.vstack([
        _fig,
        mo.md(rf"""
    *Figur 4.* De **samme** $50$ tilfeldige punktene, sett med én og med to features. Med én feature har nesten alle de $10$ binene flere punkter. Med to features er mange av de $100$ rutene tomme, og de fleste andre har bare ett eller to punkter. Legger vi til en tredje feature, er ${_empty3}$ av $1000$ bokser tomme. Mesteparten av rommet er tomt, selv om vi ikke har mistet ett eneste datapunkt.
    """),
        growth_figure(),
        mo.md(r"""
    *Figur 5.* $y$-aksen er logaritmisk: hvert merke er ti ganger det forrige, så en rett linje betyr **eksponentiell** vekst. Den oransje linjen er datapunktene i Tabell 5; punktene er radene $d=1$, $3$ og $10$. Den passerer antall mennesker på jorda ved $d=9$ og atomene i universet ved $d=81$. Den grønne linjen er de $10\cdot d$ binene Naiv Bayes trenger. Den ser flat ut på denne aksen.
    """),
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 5.3 Forsmak: avstander slutter å virke (notatene s. 46–47)

    Dimensjonsforbannelsen kommer tilbake i uveiledet læring, med et nytt ansikt. Notatene trekker to tilfeldige punkter i en $d$-dimensjonal kube (alle koordinater mellom $0$ og $1$) og måler avstanden mellom dem. Det gjentas $1000$ ganger for hver $d$.

    Resultatet (figur 6): når $d$ vokser, blir avstandene **store**, men nesten **like store**. Spredningen blir liten sammenlignet med gjennomsnittet. Det kalles **konsentrasjon av avstander** (*concentration of distances*). Hvis alle punkter er omtrent like langt fra hverandre, gir «nærmeste nabo» og «samme klynge» lite mening. Avstandsbaserte metoder som k-means og DBSCAN (notatbok **08**) svikter da.

    **Viktig forskjell:** hullene i histogrammet (del 5.2) kan i prinsippet fylles med mer data, bare helt urealistisk mye. Konsentrasjon av avstander løses **ikke** med mer data. Det er en egenskap ved selve rommet (notatene s. 46). Kuren er å **redusere antall dimensjoner**, med PCA og t-SNE i notatbok **09**.
    """)
    return


@app.function(hide_code=True)
def cube_distances(d, n=1000, seed=0):
    """Euclidean distances between n pairs of uniform random points in [0, 1]^d (notes p. 46)."""
    rng = np.random.default_rng(seed + d)
    return np.linalg.norm(rng.uniform(size=(n, d)) - rng.uniform(size=(n, d)), axis=1)


@app.function(hide_code=True)
def distance_figure(dims=(2, 10, 100, 1000)):
    """Histograms of pair distances in the unit cube for several d, x-axis from 0 (like notes Fig. 22)."""
    fig = Figure(figsize=(11, 3.3), layout="constrained")
    axes = fig.subplots(1, len(dims))
    for ax, d, c in zip(axes, dims, COLORS):
        dist = cube_distances(d)
        ax.hist(dist, bins=30, color=c)
        ax.set_axisbelow(True)
        ax.set_xlim(0, dist.max() * 1.05)
        ax.set_title(f"d = {d}\nsnitt {dist.mean():.2f}, std/snitt {dist.std() / dist.mean():.2f}".replace(".", ","), fontsize=10)
        ax.set_xlabel("avstand")
    axes[0].set_ylabel("antall par")
    return fig


@app.cell(hide_code=True)
def _():
    mo.vstack([
        distance_figure(),
        mo.md(r"""
    *Figur 6.* Som notatenes figur 22: avstanden mellom $1000$ par tilfeldige punkter i en $d$-dimensjonal kube. Alle $x$-aksene starter i $0$. For $d=2$ er noen par nære og andre langt fra hverandre. For $d=1000$ ligger **alle** avstandene i en smal topp langt fra null. Tallet «std/snitt» (spredning delt på gjennomsnitt) faller fra omtrent $0{,}5$ til omtrent $0{,}02$: forskjellen mellom «nær» og «langt unna» forsvinner.
    """),
    ])
    return


@app.cell(hide_code=True)
def _():
    where_used(r"""
    Dimensjonsforbannelsen er grunnen til at avstandsbasert klynging svikter i høye dimensjoner (**08**, Emnekart §11), og til at vi reduserer dimensjoner med PCA og t-SNE (**09**, Emnekart §12). I veiledet læring forklarer den hvorfor mange features krever mye data, en slektning av **variansproblemet** fra 04: med for lite data per region blir estimatene ustabile.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### Test deg selv (del 4 og 5)
    """)
    return


@app.cell(hide_code=True)
def _():
    quiz_4_1 = mc_quiz(
        {
            "Fordi p(x | Cₖ) avhenger av evidensen p(x)": r"Likelihooden avhenger ikke av $p(x)$. Problemet er at begge er flerdimensjonale fordelinger, og derfor er begge vanskelige å estimere.",
            "Vi må estimere en flerdimensjonal simultanfordeling, og antall kombinasjoner vokser eksponentielt med antall features": r"Riktig (notatene s. 15–16). Avhengigheten ligger i kombinasjonene, og for å telle dem må alle de $10^d$ boksene fylles.",
            "Fordi avhengige features gjør prioren p(Cₖ) umulig å telle": r"Prioren er bare klassefordelingen. Den er like lett å telle uansett hvordan featurene henger sammen.",
            "Det er ikke vanskelig: vi ganger bare sammen p(xᵢ | Cₖ) for hver feature": r"Det er nettopp **Naiv Bayes-antakelsen**, og den er bare riktig når featurene er betinget uavhengige. Med avhengige features er produktet bare en tilnærming.",
        },
        correct="Vi må estimere en flerdimensjonal simultanfordeling, og antall kombinasjoner vokser eksponentielt med antall features",
    )
    calc_5_1 = mo.ui.number(label="antall datapunkter =")
    quiz_5_2 = mc_quiz(
        {
            "10^784": r"Det er antall **bins**. Med $10$ datapunkter i hver bin får du én tierpotens til.",
            "7840": r"Det er $10\cdot784$: antall bins hvis hver feature hadde sitt **eget** histogram, slik Naiv Bayes antar. For den fulle fordelingen ganges binene, de legges ikke sammen.",
            "10^785": r"Riktig. $d=784$ gir $10^{784}$ bins, og med $10$ punkter per bin $10^{785}$ datapunkter (Tabell 5).",
            "784 · 10² = 78 400": r"Du har behandlet dimensjonene som om de ble lagt sammen. Hver ny feature **ganger** antall bins med $10$.",
        },
        correct="10^785",
    )
    quiz_5_3 = mc_quiz(
        {
            "Nei. Det skyldes hvordan avstander oppfører seg i mange dimensjoner, så vi må redusere antall dimensjoner": r"Riktig (notatene s. 46). Mer data fyller ikke rommet på en måte som gjør avstandene forskjellige igjen. PCA og t-SNE (09) er svaret.",
            "Ja. Med nok data blir rommet fylt opp, og avstandene blir forskjellige igjen": r"Det gjelder for de tomme binene i histogrammet, men **ikke** for konsentrasjon av avstander. Den er en egenskap ved rommet, ikke ved datamengden.",
            "Ja, hvis vi i tillegg bruker Laplace-glatting": r"Laplace-glatting hindrer nuller i Naiv Bayes. Den har ingenting med avstander å gjøre.",
            "Nei, fordi avstandene blir null i høye dimensjoner": r"Motsatt: avstandene blir **store**. Problemet er at de blir nesten like store (figur 6).",
        },
        correct="Nei. Det skyldes hvordan avstander oppfører seg i mange dimensjoner, så vi må redusere antall dimensjoner",
    )
    return calc_5_1, quiz_4_1, quiz_5_2, quiz_5_3


@app.cell(hide_code=True)
def _(quiz_4_1):
    quiz_block(r"**Spørsmål 4.1.** Hvorfor er den fulle likelihooden $p(x_1,\dots,x_n\mid C_k)$ vanskelig å estimere når featurene er avhengige?", quiz_4_1)
    return


@app.cell(hide_code=True)
def _(calc_5_1):
    calc_block(
        r"""**Spørsmål 5.1.** Et datasett har $d=5$ features. Vi vil estimere simultanfordelingen med $10$ bins per feature og $10$ datapunkter per bin. Hvor mange datapunkter trenger vi?""",
        calc_5_1, 1e6, 0.5,
        r"""
    Bins: $10^5=100\,000$. Datapunkter: $10\cdot10^5=10^{6}=1\,000\,000$.

    Fellen er å svare $100\,000$ (det er antall bins) eller $5\cdot10\cdot10=500$ (som om hver feature hadde sitt eget histogram).
    """,
        hint="Først antall bins (10 ganget med seg selv d ganger), så 10 punkter i hver.",
    )
    return


@app.cell(hide_code=True)
def _(quiz_5_2):
    quiz_block(r"**Spørsmål 5.2.** MNIST-bildene har $28\times28$ piksler. Med regelen i Tabell 5: hvor mange datapunkter trengs for å estimere fordelingen?", quiz_5_2)
    return


@app.cell(hide_code=True)
def _(quiz_5_3):
    quiz_block(r"**Spørsmål 5.3.** I høye dimensjoner blir avstandene mellom punkter nesten like store. Hjelper det å samle inn mange flere datapunkter?", quiz_5_3)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Eksamenstrening

    Først de to ekte eksamensspørsmålene om dette temaet (2025, del 2), med de ekte svaralternativene. Så nye spørsmål i samme stil. Les alle alternativene før du velger, og se etter ord som «må», «kun» og «alltid».

    **Strategitips** (Emnekart §17): i 2025 ga riktig svar $+2{,}5$ og feil svar $-0{,}83$. Kan du stryke ett alternativ med sikkerhet, lønner det seg å svare. På Bayes-spørsmål kan du nesten alltid stryke alternativer som blander $p(x)$ og $p(x\mid C)$, eller som sier at uavhengighet «må» holde.
    """)
    return


@app.cell(hide_code=True)
def _():
    exam_1 = mc_quiz(
        {
            "Det er avhengig av klasseverdien og må beregnes separat for hver klasse": r"$p(x)$ har **ingen** klasse i seg. Den er den samme for alle klassene. Det er likelihooden $p(x\mid C)$ som må beregnes per klasse.",
            "Det representerer sannsynligheten for å observere x når klassen er C = 1": r"Den klassiske fellen: det er definisjonen av **likelihooden** $p(x\mid C=1)$, ikke av evidensen.",
            "Det sikrer at posterior sannsynlighetene over alle klasser utgjør en gyldig sannsynlighetsfordeling": r"Riktig. $p(x)=\sum_k p(x\mid C_k)p(C_k)$, så å dele på den gjør at posteriorene summerer til $1$ (del 2.1).",
            "Det bestemmer hvilken klasse som har størst posterior sannsynlighet": r"Siden $p(x)$ er lik for alle klasser, kan den aldri endre hvilken som er størst. Derfor kan den droppes når vi bare skal velge klasse (likn. 36).",
        },
        correct="Det sikrer at posterior sannsynlighetene over alle klasser utgjør en gyldig sannsynlighetsfordeling",
    )
    exam_2 = mc_quiz(
        {
            "Uavhengighetsantakelsen kreves kun for numeriske features": r"Antakelsen gjelder **alle** featurene, både tall og kategorier. Det er den som lar oss skrive likelihooden som et produkt.",
            "Feature-ene må være statistisk uavhengige i det faktiske datasettet": r"Ordet «må» er fellen. Naiv Bayes **antar** uavhengighet; den krever ikke at det stemmer. *offer* og *free* henger trolig sammen, og modellen virker likevel.",
            "Modellen antar betinget uavhengighet selv om den sanne datadistribusjonen bryter denne antakelsen": r"Riktig. Det er hva «naiv» betyr (del 3.7).",
            "Hvis feature-ene er avhengige, kan klassifikatoren ikke beregne posterior": r"Den kan alltid regne ut produktet og normalisere det. Med avhengige features blir svaret mindre presist (og ikke kalibrert), men det kan beregnes.",
        },
        correct="Modellen antar betinget uavhengighet selv om den sanne datadistribusjonen bryter denne antakelsen",
    )
    exam_3 = mc_quiz(
        {
            "Omtrent 99 %": r"Det er $P(\text{positiv}\mid\text{syk})$, spørsmålet snudd. Du har glemt hvor sjelden sykdommen er (prioren).",
            "Omtrent 5 %": r"Riktig. Tenk på $100\,000$ personer: $100$ syke, hvorav $99$ tester positivt. $99\,900$ friske, hvorav $2\,\%$, altså $1998$, tester positivt. $\tfrac{99}{99+1998}\approx0{,}047$.",
            "Omtrent 2 %": r"$2\,\%$ er andelen falske alarmer blant de **friske**, $P(\text{positiv}\mid\text{frisk})$. Det er ikke det spørsmålet ber om.",
            "0,1 %, testen endrer ingenting": r"$0{,}1\,\%$ er prioren, det du visste **før** testen. En positiv test øker sannsynligheten nesten femti ganger, men fra et svært lavt utgangspunkt.",
        },
        correct="Omtrent 5 %",
    )
    calc_e4 = mo.ui.number(label=r"$P(\text{svindel}\mid\text{utland})=$")
    return calc_e4, exam_1, exam_2, exam_3


@app.cell(hide_code=True)
def _(exam_1):
    quiz_block(
        r"**E1.** *(Eksamen 2025, oppgave 2.1)* I en binær klassifikasjonssetting beregnes posterior-sannsynligheten som"
        "\n\n"
        r"$$p(C=1\mid x)=\frac{p(C=1)\,p(x\mid C=1)}{p(x)} .$$"
        "\n\n"
        r"Hva er hensikten med leddet $p(x)$?",
        exam_1,
    )
    return


@app.cell(hide_code=True)
def _(exam_2):
    quiz_block(
        r"**E2.** *(Eksamen 2025, oppgave 2.2)* En Naïve Bayes-klassifikator brukes på et datasett med e-poster med følgende features: "
        r"$x_1$: antall ganger ordet «offer» forekommer, $x_2$: antall ganger ordet «free» forekommer, $x_3$: antall lenker i e-posten. Likelihood beregnes som"
        "\n\n"
        r"$$p(x_1,x_2,x_3\mid C=\text{spam})=p(x_1\mid C=\text{spam})\,p(x_2\mid C=\text{spam})\,p(x_3\mid C=\text{spam}).$$"
        "\n\n"
        r"Hvilket utsagn er korrekt?",
        exam_2,
    )
    return


@app.cell(hide_code=True)
def _(exam_3):
    quiz_block(r"**E3.** *(Ny)* En sykdom rammer $1$ av $1000$. En test finner $99\,\%$ av de syke og gir falsk alarm hos $2\,\%$ av de friske. En tilfeldig valgt person tester positivt. Omtrent hvor sannsynlig er det at personen er syk?", exam_3)
    return


@app.cell(hide_code=True)
def _(calc_e4):
    calc_block(
        r"""**E4.** *(Ny)* En bank har $1000$ korttransaksjoner. $20$ er svindel. Av svindeltransaksjonene skjedde $15$ i utlandet; av de $980$ vanlige skjedde $98$ i utlandet. En ny transaksjon skjer i utlandet. Hva er $P(\text{svindel}\mid\text{utland})$? Svar med tre desimaler.""",
        calc_e4, 15 / 113, 0.005,
        r"""
    **Ved telling:** zoom inn på utlandstransaksjonene: $15+98=113$. Av dem er $15$ svindel: $\tfrac{15}{113}\approx0{,}133$.

    **Med navnene:** prior $P(\text{svindel})=\tfrac{20}{1000}=0{,}02$, likelihood $P(\text{utland}\mid\text{svindel})=\tfrac{15}{20}=0{,}75$, evidens $P(\text{utland})=\tfrac{113}{1000}=0{,}113$, posterior $\tfrac{0{,}75\cdot0{,}02}{0{,}113}=\tfrac{0{,}015}{0{,}113}\approx0{,}133$.

    Selv om $75\,\%$ av svindelen skjer i utlandet, er bare rundt $13\,\%$ av utlandstransaksjonene svindel. Prioren er liten.
    """,
        hint="Zoom inn på transaksjonene i utlandet. Hvor mange av dem er svindel?",
    )
    return


@app.cell(hide_code=True)
def _():
    exam_5 = mc_quiz(
        {
            "Spam, med posterior = 0,12": r"Riktig klasse, men $0{,}12$ er bare telleren (poengsummen). Du må dele på summen av poengsummene for begge klassene, $0{,}138$.",
            "Ikke spam, fordi prioren for ikke spam er størst": r"Prioren er bare én faktor. Begge likelihoodene peker sterkt mot spam og veier mer enn $0{,}6$ mot $0{,}4$.",
            "Spam, med posterior = 0,5 · 0,6 = 0,30": r"Du har glemt prioren $p(\text{spam})=0{,}4$ og normaliseringen. Naiv Bayes er prior **ganger** likelihoodene.",
            "Spam, med posterior ≈ 0,87": r"Riktig. Spam: $0{,}4\cdot0{,}5\cdot0{,}6=0{,}12$. Ikke spam: $0{,}6\cdot0{,}1\cdot0{,}3=0{,}018$. Normalisert: $\tfrac{0{,}12}{0{,}138}\approx0{,}87$.",
        },
        correct="Spam, med posterior ≈ 0,87",
    )
    exam_6 = mc_quiz(
        {
            "Evidensen p(x) blir 0, så ingen posterior kan regnes ut": r"$p(x)$ er summen av poengsummene for **alle** klassene. Er spam-poengsummen positiv, er $p(x)>0$. Posterior blir bare ekstrem: $1$ for spam.",
            "Poengsummen for «vanlig» blir 0 uansett hva de andre ordene i e-posten sier": r"Riktig. $p(\text{ordet}\mid\text{vanlig})=0$ gjør hele produktet null. Laplace-glatting (+1) hindrer dette.",
            "Ordet blir automatisk hoppet over": r"Ikke ved ren telling. Da blir sannsynligheten $0$, og den ganges inn. Det er nettopp derfor vi glatter.",
            "Prioren for «vanlig» settes til 0": r"Prioren er klassefordelingen i treningsdataene og påvirkes ikke av ett ord. Det er **likelihooden** for ordet som blir $0$.",
        },
        correct="Poengsummen for «vanlig» blir 0 uansett hva de andre ordene i e-posten sier",
    )
    exam_7 = mc_quiz(
        {
            "10⁷": r"Riktig. $10^6$ bins og $10$ punkter i hver: $10^{6+1}=10^7$.",
            "10⁶": r"Det er antall **bins**. Du mangler de $10$ punktene per bin.",
            "600": r"Det er $6\cdot10\cdot10$, som om hver feature hadde sitt eget histogram. For en simultanfordeling **ganges** binene.",
            "6¹⁰": r"Grunntall og eksponent er byttet om. Det er $10$ bins per feature, ganget med seg selv $6$ ganger: $10^6$.",
        },
        correct="10⁷",
    )
    return exam_5, exam_6, exam_7


@app.cell(hide_code=True)
def _(exam_5):
    quiz_block(r"""**E5.** *(Ny)* Et Naiv Bayes-filter har lært $p(\text{spam})=0{,}4$, $p(\text{«gratis»}\mid\text{spam})=0{,}5$, $p(\text{lenke}\mid\text{spam})=0{,}6$, og for vanlige e-poster $p(\text{«gratis»}\mid\text{vanlig})=0{,}1$ og $p(\text{lenke}\mid\text{vanlig})=0{,}3$. En ny e-post inneholder både «gratis» og en lenke. Hva predikerer filteret?""", exam_5)
    return


@app.cell(hide_code=True)
def _(exam_6):
    quiz_block(r"**E6.** *(Ny)* Et Naiv Bayes-filter er trent **uten** glatting. Ordet «kryptogevinst» forekom i noen spam-e-poster, men aldri i en vanlig e-post. Hva skjer når en ny e-post inneholder ordet?", exam_6)
    return


@app.cell(hide_code=True)
def _(exam_7):
    quiz_block(r"**E7.** *(Ny)* Et datasett har $d=6$ features. Med $10$ bins per feature og $10$ datapunkter per bin, omtrent hvor mange datapunkter trengs for å estimere simultanfordelingen?", exam_7)
    return


@app.cell(hide_code=True)
def _():
    exam_8 = mc_quiz(
        {
            "Evidensen p(x)": r"$p(x)$ er lik for begge klassene og kan derfor ikke dra mot noen av dem.",
            "Laplace-glattingen": r"Glattingen påvirker bare likelihoods med lave tellinger, og den gjør dem mindre ekstreme. Den skyver ikke mot majoritetsklassen.",
            "Uavhengighetsantakelsen": r"Antakelsen kan gjøre svaret for sikkert i begge retninger, men den favoriserer ikke den vanlige klassen i seg selv.",
            "Prioren p(Cₖ)": r"Riktig. $p(\text{syk})=0{,}01$ er en liten faktor i poengsummen for «syk». Bare svært tydelige målinger kan veie opp for den. Dette er *prior probability shift* fra 03 (del 7.1).",
        },
        correct="Prioren p(Cₖ)",
    )
    exam_9 = mc_quiz(
        {
            "Likelihoodene endres, men prioren er den samme": r"Motsatt. Prioren er klassefordelingen i treningsdataene, og den er det oversampling endrer.",
            "Prioren for «syk» går fra 0,01 til 0,5, mens likelihoodene p(xᵢ | syk) er omtrent uendret": r"Riktig. Kopier av de syke endrer ikke **andelene** blant de syke, så likelihoodene blir omtrent de samme. Men klassefordelingen, prioren, blir $50/50$. Det er derfor oversampling motvirker ubalanse.",
            "Evidensen p(x) blir 0,5": r"$p(x)$ er ikke klassefordelingen. Den er hvor vanlig målingene $x$ er totalt.",
            "Ingenting endres, fordi kopier ikke gir ny informasjon": r"Kopiene gir ingen ny informasjon om hvordan syke ser ut, men de endrer hvor vanlig klassen ser ut til å være. Prioren endres.",
        },
        correct="Prioren for «syk» går fra 0,01 til 0,5, mens likelihoodene p(xᵢ | syk) er omtrent uendret",
    )
    return exam_8, exam_9


@app.cell(hide_code=True)
def _(exam_8):
    quiz_block(r"**E8.** *(Ny, knytter til 03)* En Naiv Bayes-modell er trent på data der $1\,\%$ er syke. Den predikerer nesten alltid «frisk». Hvilket ledd forklarer dette best?", exam_8)
    return


@app.cell(hide_code=True)
def _(exam_9):
    quiz_block(r"**E9.** *(Ny, knytter til 03)* Du oversampler de syke i treningsdataene fra E8 ved å kopiere dem til klassene er like store. Hva skjer med leddene i Naiv Bayes?", exam_9)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Det viktigste å huske

    - **Bayes' teorem:** $P(A\cap B)=P(A\mid B)P(B)=P(B\mid A)P(A)$, del på $P(B)$: $P(A\mid B)=\dfrac{P(B\mid A)P(A)}{P(B)}$. Det snur et «gitt»-spørsmål. $P(A\mid B)\neq P(B\mid A)$.
    - **Navnene:** $p(C_k\mid x)=\dfrac{p(x\mid C_k)\,p(C_k)}{p(x)}$. **Prior** $p(C_k)$ = klassefordelingen. **Likelihood** $p(x\mid C_k)$ = hvor godt dataene passer med klassen. **Evidens** $p(x)$ = hvor vanlige dataene er totalt. **Posterior** $p(C_k\mid x)$ = det vi vil vite.
    - **Telling i tabell:** likelihood = celle / radsum (klassen), posterior = celle / kolonnesum (dataene).
    - **Sjelden klasse:** liten prior gir lav posterior selv med god test (90 av 585). Det er *prior probability shift* fra 03.
    - **Evidensen** $p(x)=\sum_k p(x\mid C_k)p(C_k)$ normaliserer, slik at posteriorene summerer til $1$. Den er lik for alle klasser og kan **droppes** når vi bare velger klasse: $p(C_k\mid x)\propto p(x\mid C_k)p(C_k)$. Den er **ikke** likelihooden (E25 2.1).
    - **Naiv Bayes:** $\hat y=\arg\max_k p(C_k)\prod_i p(x_i\mid C_k)$. Tell innenfor hver klasse, gang sammen, velg størst. Normaliser ved å dele på summen.
    - **Laplace-glatting:** $\dfrac{\text{antall}+1}{N_k+K}$, slik at én verdi som aldri er sett, ikke gjør produktet null.
    - **Tall-features:** gaussisk likelihood med $\mu_k$ og $\sigma_k$ per klasse. Verdier langt utenfor treningsdataene gir ekstreme forhold (prosjekt 2: `prior_voyages = 12`).
    - **«Naiv»:** modellen **antar** betinget uavhengighet; antakelsen trenger **ikke** holde (E25 2.2). Svaret er **ikke kalibrert**: bruk det til rangering.
    - **Full simultanfordeling** er vanskelig fordi avhengigheten ligger i kombinasjonene, og antall kombinasjoner vokser eksponentielt.
    - **Dimensjonsforbannelsen:** $10$ bins per feature gir $10^d$ bins og $10^{d+1}$ datapunkter. $d=1,3,10,784$ gir $10^2,10^4,10^{11},10^{785}$. MNIST: $28\times28=784$.
    - **Avstander** konsentreres i høye dimensjoner, og mer data hjelper ikke. Løsningen er dimensjonsreduksjon (09).

    ## Sjekkliste (Emnekart §6)

    Kryss av når du klarer punktet uten å se på eksemplene:

    - [ ] Jeg kan utlede $P(A\mid B)=\dfrac{P(B\mid A)P(A)}{P(B)}$ fra $P(A\cap B)=P(A\mid B)P(B)=P(B\mid A)P(A)$ (del 1.2, spørsmål 1.1).
    - [ ] Jeg kan navngi og regne ut prior, likelihood, evidens og posterior ved telling i en liten tabell (del 1.3–1.4, figur 1, spørsmål 1.2, 1.3, E3, E4).
    - [ ] Jeg kan forklare at evidensen $p(x)$ normaliserer posterior slik at den summerer til $1$, og at den kan droppes når man bare sammenligner klasser (del 2, figur 2, spørsmål 2.1, 2.2, E1).
    - [ ] Jeg kan gjennomføre Naiv Bayes: sammenligne $p(C_1)\prod_i p(x_i\mid C_1)$ med $p(C_0)\prod_i p(x_i\mid C_0)$ og velge $\arg\max$, med Laplace-glatting og gaussisk likelihood (del 3.3–3.6, figur 3, spørsmål 3.1–3.3, E5, E6, E8, E9).
    - [ ] Jeg kan forklare at «naiv» betyr at modellen *antar* betinget uavhengighet, at antakelsen ikke trenger å holde, og at resultatet ikke er kalibrert (del 3.7, spørsmål 3.4, 3.5, E2).
    - [ ] Jeg kan forklare hvorfor den fulle simultanfordelingen $p(\mathbf x\mid C_k)$ er vanskelig når features er avhengige (del 4, spørsmål 4.1).
    - [ ] Jeg kan regne bins ($10^d$) og datapunkter ($10^{d+1}$) for $d$ features og forklare dimensjonsforbannelsen, inkludert MNIST med $d=784$ (del 5, figur 4–6, spørsmål 5.1–5.3, E7).

    ## Neste steg

    Gå videre til **`06_beslutningstraer_og_ensembler.py`** (Emnekart §7 og §9). Der møter du en helt annen måte å klassifisere på: et tre av ja/nei-spørsmål, ett om gangen. Det er den andre metoden fra prosjekt 2. Bias–varians fra 04 kommer tilbake som dybden på treet.

    Dimensjonsforbannelsen dukker opp igjen i **`08_klynging_og_anomalideteksjon.py`**, der konsentrasjon av avstander får k-means og DBSCAN til å svikte, og i **`09_pca_og_tsne.py`**, som er kuren: færre dimensjoner som beholder strukturen i dataene.
    """)
    return


if __name__ == "__main__":
    app.run()
