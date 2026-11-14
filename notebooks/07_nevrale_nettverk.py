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
    # 07 Nevrale nettverk: perceptron, lag, backpropagation og trening

    Du kjenner allerede ett nevron. I notatbok 02 regnet du en vektet sum $z=\mathbf w\cdot\mathbf x+b$ og sendte den gjennom sigmoid: $\hat y=\sigma(z)$. Det er **logistisk regresjon**, og det er nøyaktig det én node i et nevralt nett gjør. Et nevralt nettverk er mange slike noder satt sammen i **lag**, der hvert lag sender svarene sine videre til neste. Det er alt. Resten av notatboken handler om hvorfor det hjelper, og hvordan vi trener det.

    **Hva lærer du her?**

    - Forskjellen på **parametrisk** og **ikke-parametrisk** modellering, og hva som er nytt med nevrale nett.
    - Å regne ut et **perceptron** $H(\mathbf w\mathbf x+b)$ for gitte tall, og ett steg av **Rosenblatts regel** $w_i\leftarrow w_i+\eta(y-\hat y)x_i$.
    - Å vise med sannhetstabell at perceptroner kan lage **NOT**, **AND** og **OR**, og hvorfor **XOR** er umulig for ett perceptron, men lett med ett skjult lag (eksamen 2025, oppgave 5.2).
    - Hvorfor **Heaviside** ikke kan trenes med gradienter, og hvorfor **sigmoid** løser det (eksamen 2025, oppgave 5.1 og 5.3).
    - Å velge **aktiveringsfunksjon** (ReLU, sigmoid, softmax, ingen) og å regne **softmax** for små tall.
    - Å regne en **forward pass** gjennom et lite nett, også på matriseform med dimensjonssjekk.
    - Å **telle parametre** i et nett: $n\cdot m+m$ per lag.
    - Hva **backpropagation** er (og ikke er), med intuisjonen fra notatene (eksamen 2024, oppgave 19; eksamen 2025, oppgave 5.4).
    - Forskjellen på **full-batch GD**, **SGD** og **mini-batch**, hva **batch size** og **epoke** betyr, og å regne **oppdateringer per epoke** (eksamen 2024, oppgave 13 og 14).
    - Å lese **Keras**-kode: `Sequential`, `Dense`, `compile`, `fit`, `predict`, `evaluate` og early stopping.

    | | |
    |---|---|
    | **Emnekart** | §10 «Nevrale nettverk: perceptron, arkitektur, backpropagation og trening» (alle punktene i sjekklisten). Hull nr. 5 i §18 (XOR og lineær separerbarhet) og feil nr. 2 i §19 (likn. 90). |
    | **Notatene** | Kapittel 2, s. 34–42: parametrisk og ikke-parametrisk (s. 34), perceptron og Rosenblatts regel (s. 34–35, likn. 88–91), logiske operasjoner og aktiveringsfunksjoner (s. 36, likn. 92–94), arkitektur og forward pass (s. 36–38, likn. 95–99), backpropagation (s. 38–39, likn. 100), SGD (s. 39–40) og Keras (s. 40–42). |
    | **Forkunnskaper** | `00_forkunnskaper.py`: kjerneregelen (del 1.4), $\sigma'=\sigma(1-\sigma)$ (del 1.5), matrise ganger vektor og dimensjonssjekk (del 4.3–4.4). `02_logistisk_regresjon_og_gradient_descent.py`: sigmoid (del 3), BCE (del 4), gradient descent og læringsrate (del 5), «feil ganger input» (del 6), epoker (del 8) og kryss-entropi for flere klasser (del 9.3). `04_regresjon_overtilpasning_bias_varians.py`: trening/validering og early stopping (del 7). |
    | **Eksamensvekt** | 7 av 79 spørsmål (9 %): 3 i 2024 og 4 i 2025. Alle er «forstår du ideen?»-spørsmål eller små regnestykker. Notatene sier at du skal ha **intuisjon** for backpropagation, ikke kunne utlede den. |

    **Slik fungerer quizene.** Etter hver del kommer noen korte spørsmål. Velger du et alternativ, får du straks vite om det er riktig, **og hvorfor**. Prøv gjerne de gale alternativene også: forklaringene viser de vanligste misforståelsene, og det er akkurat dem eksamen prøver å lure deg med. På regneoppgaver skriver du inn et tall (bruk punktum som desimaltegn, f.eks. `0.75`) og kan åpne «Vis løsning» for utregningen steg for steg. Helt til slutt kommer en **eksamenstrening** med alle de ekte eksamensspørsmålene om nevrale nett.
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
def heaviside(z):
    """Heaviside step function H(z): 1 when z >= 0, otherwise 0 (notes eq. 88 and the code on p. 34)."""
    return np.where(np.asarray(z, dtype=float) >= 0, 1.0, 0.0)


@app.function(hide_code=True)
def sigmoid(z):
    """The sigmoid function σ(z) = 1 / (1 + e^(-z)) (notes eq. 92)."""
    return 1.0 / (1.0 + np.exp(-np.asarray(z, dtype=float)))


@app.function(hide_code=True)
def relu(z):
    """ReLU(z) = max(0, z) (notes eq. 94)."""
    return np.maximum(0.0, np.asarray(z, dtype=float))


@app.function(hide_code=True)
def softmax(z):
    """softmax(z)_i = e^(z_i) / Σ_j e^(z_j) (notes eq. 93). Subtracting max(z) first changes nothing but avoids overflow."""
    z = np.asarray(z, dtype=float)
    e = np.exp(z - z.max())
    return e / e.sum()


@app.function(hide_code=True)
def count_params(sizes):
    """Parameters per Dense layer for layer sizes [n0, n1, ...]: n·m weights + m biases for each n → m."""
    return [n * m + m for n, m in zip(sizes[:-1], sizes[1:])]


@app.function(hide_code=True)
def draw_network(ax, sizes, node_text=None, node_fill=None, edge_text=None, layer_names=None,
                 xgap=2.6, ygap=1.25, node_size=1300, edge_color="#c3c2b7", fontsize=9, edge_t=0.3):
    """Draw a fully connected feed-forward net with layer sizes `sizes` on `ax`.

    node_text / node_fill: {(layer, k): str / colour}. edge_text: {(layer, i, j): str} labels the
    edge from node i in layer-1 to node j in layer, placed a fraction edge_t along the edge.
    Returns the node positions as a list (one list of (x, y) per layer)."""
    pos = []
    for l, n in enumerate(sizes):
        ys = (np.arange(n) - (n - 1) / 2) * -ygap
        pos.append([(l * xgap, float(y)) for y in ys])
    for l in range(1, len(sizes)):
        for x0, y0 in pos[l - 1]:
            for x1, y1 in pos[l]:
                ax.plot([x0, x1], [y0, y1], color=edge_color, lw=1.1, zorder=1)
    for (l, i, j), text in (edge_text or {}).items():
        (x0, y0), (x1, y1) = pos[l - 1][i], pos[l][j]
        ax.text(x0 + edge_t * (x1 - x0), y0 + edge_t * (y1 - y0), text, ha="center", va="center",
                fontsize=fontsize - 0.5, color="#52514e", zorder=2,
                bbox=dict(boxstyle="round,pad=0.12", fc="#fcfcfb", ec="none"))
    fills = node_fill or {}
    for l, layer in enumerate(pos):
        for k, (x, y) in enumerate(layer):
            ax.scatter([x], [y], s=node_size, color=fills.get((l, k), "#ffffff"), edgecolors=COLORS[0],
                       linewidths=1.4, zorder=3)
            if node_text and (l, k) in node_text:
                ax.text(x, y, node_text[(l, k)], ha="center", va="center", fontsize=fontsize, zorder=4,
                        color="#0b0b0b")
    if layer_names:
        top = max(y for layer in pos for _x, y in layer) + 0.95
        for l, name in enumerate(layer_names):
            ax.text(l * xgap, top, name, ha="center", va="bottom", fontsize=fontsize, color="#52514e")
    ax.axis("off")
    return pos


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 1. Hva er nytt? Tre måter å lage en modell på

    I veiledet læring vil vi finne en funksjon $f$ som gir et godt anslag $\hat y=f(\mathbf x)$ for target $y$ (notatene s. 34). Du har sett to helt ulike måter å gjøre det på.

    **Parametrisk modellering** (*parametric modelling*): **formen** på $f$ er bestemt på forhånd, og treningen justerer bare noen tall, **parametrene**. Tenk på en kakeoppskrift der ingrediensene står fast, og du bare justerer mengdene. Lineær regresjon ($\hat y=\mathbf w\cdot\mathbf x+b$, notatbok 04) og logistisk regresjon ($\hat y=\sigma(\mathbf w\cdot\mathbf x+b)$, notatbok 02) er parametriske.

    **Ikke-parametrisk modellering** (*non-parametric modelling*): formen på $f$ er **ikke** bestemt på forhånd. Den bygges ut fra dataene. Et beslutningstre (notatbok 06) har ingen fast formel; treningen bestemmer hvor mange spørsmål treet får, og hvilke.

    Notatene peker på en annen forskjell også, nemlig **hva som skjer med dataene inne i modellen**:

    | Modell | Hva skjer med dataene? |
    |---|---|
    | Regresjon | Dataene **ganges** med parametre og **legges sammen**. Det er lineært. |
    | Beslutningstre | Dataene **flyter gjennom** treet uten å endres. Hver node **splitter** dataene, men **transformerer** dem ikke. |
    | Nevralt nett (nytt!) | Hvert lag **transformerer** dataene **ikke-lineært** til nye tall, som neste lag jobber videre med. |

    Det siste er poenget med denne notatboken: et nevralt nett lager sine **egne nye features** underveis. Vi bygger det opp bit for bit, og starter med den enkleste byggeklossen: **perceptronet**.

    Et nevralt nett er forresten **parametrisk**: formelen (hvor mange lag og noder) bestemmer du før trening, og treningen justerer vektene. Men formelen er så fleksibel at den kan tilpasse seg nesten hva som helst.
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
            "Logistisk regresjon, fordi formen σ(w·x + b) er fast og bare w og b læres": r"Riktig. Formen er gitt på forhånd, og treningen tilpasser parametrene. Det er definisjonen på parametrisk modellering (notatene s. 34).",
            "Beslutningstre, fordi treet har parametre som terskelen i hver splitt": r"Et tre har riktignok terskler, men **formen** (hvor mange splitter, og hvilke) bestemmes av dataene under treningen. Notatene kaller trær **ikke-parametriske**.",
            "Begge, fordi begge lærer av data": r"Alle modeller i veiledet læring lærer av data. Forskjellen er om **formen** på $f$ er bestemt på forhånd (parametrisk) eller bygges av dataene (ikke-parametrisk).",
            "Ingen av dem, bare nevrale nett er parametriske": r"Nevrale nett er parametriske, men det er lineær og logistisk regresjon også.",
        },
        correct="Logistisk regresjon, fordi formen σ(w·x + b) er fast og bare w og b læres",
    )
    quiz_1_2 = mc_quiz(
        {
            "Det splitter dataene i hver node, men transformerer dem ikke": r"Riktig, slik notatene sier det (s. 34). Verdien til en feature endres aldri i et tre; treet bare spør «er $x_1\le 2$?» og sender punktet til venstre eller høyre.",
            "Det ganger dataene med vekter og legger sammen": r"Det er det **regresjon** gjør. Et tre ganger ikke med noe.",
            "Det transformerer dataene ikke-lineært lag for lag": r"Det er det **nevrale nett** gjør. Et tre har ikke lag som regner ut nye tall.",
            "Det skalerer dataene først, slik at alle features har samme størrelse": r"Trær trenger ikke skalering (notatbok 06, del 6.6), og de endrer ikke dataene.",
        },
        correct="Det splitter dataene i hver node, men transformerer dem ikke",
    )
    return quiz_1_1, quiz_1_2


@app.cell(hide_code=True)
def _(quiz_1_1):
    quiz_block(r"**Spørsmål 1.1.** Hvilken modell er et eksempel på **parametrisk** modellering?", quiz_1_1)
    return


@app.cell(hide_code=True)
def _(quiz_1_2):
    quiz_block(r"**Spørsmål 1.2.** Hva gjør et beslutningstre med dataene på vei gjennom modellen?", quiz_1_2)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 2. Perceptronet: en avstemning med en terskel

    ### 2.1 En lysbryter som lytter til flere stemmer

    Tenk deg en klubb som skal avgjøre om de drar på kino. Hvert medlem stemmer, men noen stemmer **teller mer** enn andre (leder: dobbel stemme), og noen **trekker ned** (han som alltid er sur). Har den vektede summen nådd en terskel, blir det kino: **ja (1)**. Ellers: **nei (0)**. Ingen «kanskje».

    Det er et **perceptron**. Det ble beskrevet av McCulloch og Pitts i 1943 og bygget som en ekte **maskin** av Rosenblatt i 1957 (notatene s. 34). Det er forgjengeren til moderne nevrale nett. Byggeklossen kalles en **node** (*node*) eller et **nevron** (*neuron*). Den gjør to ting:

    1. Regner ut en **vektet sum** av inputene, pluss en bias: $z=\mathbf w\mathbf x+b=w_1x_1+w_2x_2+\dots+b$. Det er akkurat poengsummen fra notatbok 02, del 2.
    2. Sender summen gjennom **Heaviside-funksjonen** (*Heaviside step function*) $H$, et trappetrinn:

    $$
    f(\mathbf x)=H(\mathbf w\mathbf x+b),\qquad H(z)=\begin{cases}1 & \text{hvis } z\ge0\\ 0 & \text{hvis } z<0\end{cases}
    $$

    Dette er likning 88 i notatene. Funksjonen $H$ kalles en **aktiveringsfunksjon** (*activation function*): den bestemmer om noden er «aktiv» (output $1$) eller ikke (output $0$). Bias $b$ fungerer som terskelen: $b=-2$ betyr at summen av stemmene må være minst $2$ for å få et ja.

    Notatenes kode sier det samme med ord:

    ```python
    activation = sum(weight_i * x_i) + bias
    prediction = 1.0 if activation >= 0.0 else 0.0
    ```

    Fordi output er $0$ eller $1$, gjør perceptronet **binær klassifisering**.
    """)
    return


@app.function(hide_code=True)
def perceptron_figure():
    """(a) Sketch of a perceptron with two inputs. (b) The Heaviside step H(z)."""
    fig = Figure(figsize=(10.4, 3.6), layout="constrained")
    ax, ax2 = fig.subplots(1, 2, width_ratios=[1.25, 1])
    nodes = {"x1": (0.0, 1.0, "$x_1$"), "x2": (0.0, -1.0, "$x_2$"), "one": (0.0, -2.6, "$1$")}
    for _k, (x, y, t) in nodes.items():
        ax.scatter([x], [y], s=1100, color="#ffffff", edgecolors=COLORS[0], linewidths=1.4, zorder=3)
        ax.text(x, y, t, ha="center", va="center", fontsize=12, zorder=4)
    sx, sy = 3.0, 0.0
    for (x, y, _t), lab in zip(nodes.values(), ["$w_1$", "$w_2$", "$b$"]):
        ax.annotate("", xy=(sx - 0.45, sy), xytext=(x + 0.35, y),
                    arrowprops=dict(arrowstyle="-|>", color=INK_MUTED, lw=1.3))
        ax.text(0.45 * x + 0.55 * sx - 0.25, 0.45 * y + 0.55 * sy + 0.18, lab, fontsize=11, color="#52514e",
                bbox=dict(boxstyle="round,pad=0.12", fc="#fcfcfb", ec="none"))
    ax.scatter([sx], [sy], s=2000, color="#e8f0fb", edgecolors=COLORS[0], linewidths=1.6, zorder=3)
    ax.text(sx, sy, r"$\Sigma$", ha="center", va="center", fontsize=16, zorder=4)
    ax.text(sx, sy - 0.85, r"$z=w_1x_1+w_2x_2+b$", ha="center", va="top", fontsize=9.5, color="#52514e")
    ax.annotate("", xy=(5.1, 0), xytext=(sx + 0.6, 0), arrowprops=dict(arrowstyle="-|>", color=INK_MUTED, lw=1.3))
    ax.text(4.35, 0.25, "$H(z)$", ha="center", fontsize=11, color="#52514e")
    ax.scatter([5.6], [0], s=1100, color="#e3f5ec", edgecolors=COLORS[2], linewidths=1.4, zorder=3)
    ax.text(5.6, 0, r"$\hat y$", ha="center", va="center", fontsize=12, zorder=4)
    ax.text(5.6, -0.75, "0 eller 1", ha="center", fontsize=9, color=INK_MUTED)
    ax.text(0.0, -3.35, "(bias-input)", ha="center", fontsize=8.5, color=INK_MUTED)
    ax.set_xlim(-0.8, 6.3)
    ax.set_ylim(-3.6, 1.8)
    ax.axis("off")
    ax.set_title("(a) Et perceptron: vektet sum, så trappetrinn")

    z = np.linspace(-3, 3, 601)
    ax2.plot(z[z < 0], np.zeros((z < 0).sum()), color=COLORS[0])
    ax2.plot(z[z >= 0], np.ones((z >= 0).sum()), color=COLORS[0])
    ax2.plot([0], [0], "o", mfc="#fcfcfb", mec=COLORS[0], ms=7, zorder=5)
    ax2.plot([0], [1], "o", color=COLORS[0], ms=7, zorder=5)
    ax2.annotate("H(0) = 1 (z ≥ 0 gir 1)", (0, 1), xytext=(0.3, 0.72), fontsize=9.5, color="#52514e")
    ax2.set_xlabel("z = wx + b")
    ax2.set_ylabel("H(z)")
    ax2.set_ylim(-0.15, 1.2)
    ax2.set_title("(b) Heaviside: av (0) eller på (1)")
    return fig


@app.cell(hide_code=True)
def _():
    mo.vstack([
        perceptron_figure(),
        mo.md(r"""
    *Figur 1.* **(a)** Inputene $x_1,x_2$ ganges med vektene og legges sammen med bias. Bias kan tegnes som en ekstra input som alltid er $1$, med vekt $b$. **(b)** Heaviside-funksjonen hopper fra $0$ til $1$ i $z=0$. Legg merke til at kurven er **helt flat** på begge sider av hoppet. Det blir viktig i del 4.
    """),
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 2.2 Regn ut et perceptron

    Vi tar perceptronet med $\mathbf w=(1{,}\;1)$ og $b=-1{,}5$, og sender inn $\mathbf x=(1,\;0)$:

    $$
    z=1\cdot1+1\cdot0+(-1{,}5)=-0{,}5 .
    $$

    $z<0$, så $\hat y=H(-0{,}5)=0$. Med $\mathbf x=(1,\;1)$ blir $z=1+1-1{,}5=0{,}5\ge0$, så $\hat y=1$.

    **Oppskrift:** (1) gang hver input med vekten sin, (2) legg sammen og legg til $b$, (3) sjekk fortegnet: $z\ge0$ gir $1$, $z<0$ gir $0$. Pass på: svaret er **0 eller 1**, aldri $z$ selv og aldri en sannsynlighet som $0{,}62$.

    ### 2.3 Læring: Rosenblatts regel

    Hvordan finner perceptronet gode vekter? Samme løkke som i notatbok 02: send ett treningspunkt inn, se på prediksjonen $\hat y$, sammenlign med fasiten $y$, og juster vektene litt. Rosenblatts regel for hvordan vektene justeres er:

    $$
    w_i\leftarrow w_i+\eta\,(y-\hat y)\,x_i,\qquad b\leftarrow b+\eta\,(y-\hat y).
    $$

    - $\eta$ («eta») er **læringsraten** (*learning rate*): hvor store skritt vi tar (notatbok 02, del 5.3).
    - $y-\hat y$ er **feilen**. Den kan bare være $0$, $+1$ eller $-1$.
    - $x_i$ er verdien til input nummer $i$ for dette punktet.

    Les regelen som tre tilfeller:

    | Tilfelle | $y-\hat y$ | Hva skjer |
    |---|---|---|
    | Riktig svar | $0$ | Ingenting. Vektene står stille. |
    | Sa 0, skulle sagt 1 | $+1$ | Legg til $\eta x_i$: vektene på inputene som var «på», blir større, så $z$ går **opp** neste gang. |
    | Sa 1, skulle sagt 0 | $-1$ | Trekk fra $\eta x_i$: $z$ går **ned** neste gang. |

    Og hvorfor ganger vi med $x_i$? En input som var $0$, bidro ikke til feilen, så vekten dens skal ikke endres. En stor input bidro mye, så den får mest av skylda.

    **Kjenner du igjen formen?** I notatbok 02, del 6.3, fant du gradienten for logistisk regresjon: $(\hat y-y)\,x_i$, «feil ganger input». Gradient descent trekker fra $\eta$ ganger gradienten: $w_i-\eta(\hat y-y)x_i=w_i+\eta(y-\hat y)x_i$. **Samme regel!** Forskjellen er bare at $\hat y$ her er $0$ eller $1$ fra Heaviside, ikke en sannsynlighet fra sigmoid.

    Hvorfor kunne ikke Rosenblatt bare bruke gradient descent? Fordi Heaviside ikke kan deriveres på en nyttig måte (mer i del 4). Notatene sier at Rosenblatt derfor **dropper leddet med den deriverte** og bruker regelen over direkte.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.callout(mo.md(r"""
    **En liten feil i notatene.** Likning 90 på s. 34 står som $w_i\leftarrow w_i+\eta\,(y_i-\hat y_i)$, **uten** $x_i$. Riktig er $w_i\leftarrow w_i+\eta\,(y-\hat y)\,x_i$, slik både likning 91 (s. 35) og koden i notatene har det: `w = w + learning_rate * (expected - predicted) * x`. Bruk alltid versjonen med $x_i$. (Emnekart §19, feil nr. 2.)
    """), kind="warn")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 2.4 Ett steg for hånd

    Start med $\mathbf w=(0{,}5;\;-0{,}5)$, $b=0$ og $\eta=0{,}1$. Treningspunktet er $\mathbf x=(1,\;2)$ med fasit $y=1$.

    1. **Prediksjon:** $z=0{,}5\cdot1+(-0{,}5)\cdot2+0=0{,}5-1=-0{,}5$. $z<0$, så $\hat y=0$.
    2. **Feil:** $y-\hat y=1-0=+1$. Perceptronet sa nei, men skulle sagt ja.
    3. **Oppdater:**
       - $w_1=0{,}5+0{,}1\cdot1\cdot1=0{,}6$
       - $w_2=-0{,}5+0{,}1\cdot1\cdot2=-0{,}3$ (størst endring, fordi $x_2=2$ er størst)
       - $b=0+0{,}1\cdot1=0{,}1$
    4. **Sjekk:** nå er $z=0{,}6\cdot1+(-0{,}3)\cdot2+0{,}1=0{,}1\ge0$, så $\hat y=1$. Ett steg var nok til å rette feilen for dette punktet.

    **Triks fra notatene:** i kode legger man ofte til en ekstra input $x_0=1$ først i $\mathbf x$, og lar $w_0$ spille rollen som $b$. Da blir hele oppdateringen én linje: `w = w + learning_rate * (expected - predicted) * x`.

    ### 2.5 Epoker, og flere klasser

    Treningen går gjennom treningspunktene **ett og ett** og oppdaterer etter hvert punkt. Én runde gjennom **alle** treningspunktene kalles en **epoke** (*epoch*), og vi kjører vanligvis mange epoker (notatene s. 34).

    Med flere klasser får vi én output-node per klasse, og regelen blir likning 91: $w_{ij}\leftarrow w_{ij}+\eta\,(y_j-\hat y_j)\,x_i$, der $w_{ij}$ er vekten fra input $i$ til output-node $j$. I scikit-learn heter modellen `Perceptron` (notatene s. 35):

    ```python
    from sklearn.linear_model import Perceptron
    perceptron = Perceptron().fit(X_train, y_train)
    y_pred = perceptron.predict(X_test)
    ws = perceptron.coef_        # vektene
    bs = perceptron.intercept_   # bias-verdiene
    ```

    Med to features og tre klasser har `coef_` formen $(3,2)$: seks vekter, og `intercept_` har tre bias-verdier. Mer om å telle parametre i del 6.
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
    quiz_2_1 = mc_quiz(
        {
            "z = 0,5 og ŷ = 1": r"$z=2\cdot1+(-1)\cdot1+(-0{,}5)=0{,}5\ge0$, så $\hat y=H(0{,}5)=1$.",
            "z = 0,5 og ŷ = 0,5": r"$z$ er riktig, men et perceptron gir aldri ut $z$ selv. Heaviside gjør $z$ om til $0$ eller $1$.",
            "z = 0,5 og ŷ = 0,62": r"$0{,}62\approx\sigma(0{,}5)$. Det er **sigmoid**, altså logistisk regresjon. Et perceptron bruker Heaviside og gir $0$ eller $1$.",
            "z = −0,5 og ŷ = 0": r"Sjekk fortegnet på bias: $2-1-0{,}5=+0{,}5$, ikke $-0{,}5$.",
        },
        correct="z = 0,5 og ŷ = 1",
    )
    calc_2_2 = mo.ui.number(label=r"$w_{1,\text{ny}}=$")
    quiz_2_3 = mc_quiz(
        {
            "Ingenting, fordi y − ŷ = 0": r"Riktig. Rosenblatts regel endrer bare vektene når perceptronet tar **feil**. Er svaret riktig, er feilen $0$ og hele oppdateringsleddet $\eta\cdot0\cdot x_i=0$.",
            "Vektene øker litt, så svaret blir enda sikrere": r"Perceptronet har ingen «sikkerhet», bare $0$ eller $1$. Og regelen ganger med feilen $y-\hat y=0$.",
            "Vektene minker litt for å unngå overtilpasning": r"Det finnes ikke noe slikt ledd i Rosenblatts regel. Oppdateringen er $\eta(y-\hat y)x_i$, og den er $0$ her.",
            "Bias endres, men vektene står stille": r"Bias oppdateres med $\eta(y-\hat y)$, som også er $0$.",
        },
        correct="Ingenting, fordi y − ŷ = 0",
    )
    return calc_2_2, quiz_2_1, quiz_2_3


@app.cell(hide_code=True)
def _(quiz_2_1):
    quiz_block(r"**Spørsmål 2.1.** Et perceptron har $\mathbf w=(2,\;-1)$ og $b=-0{,}5$. Hva er $z$ og $\hat y$ for $\mathbf x=(1,\;1)$?", quiz_2_1)
    return


@app.cell(hide_code=True)
def _(calc_2_2):
    calc_block(
        r"**Spørsmål 2.2.** Et perceptron har $\mathbf w=(1;\;0{,}5)$, $b=-1$ og læringsrate $\eta=0{,}2$. Treningspunktet er $\mathbf x=(2,\;1)$ med fasit $y=0$. Gjør ett steg med Rosenblatts regel. Hva blir $w_1$?",
        calc_2_2, 0.6, 0.001,
        r"""
    1. Prediksjon: $z=1\cdot2+0{,}5\cdot1+(-1)=1{,}5\ge0$, så $\hat y=1$.
    2. Feil: $y-\hat y=0-1=-1$. Perceptronet sa ja, men skulle sagt nei.
    3. $w_1=1+0{,}2\cdot(-1)\cdot2=1-0{,}4=0{,}6$.

    De andre: $w_2=0{,}5+0{,}2\cdot(-1)\cdot1=0{,}3$ og $b=-1+0{,}2\cdot(-1)=-1{,}2$. Ny $z=0{,}6\cdot2+0{,}3\cdot1-1{,}2=0{,}3$. Fortsatt $\ge0$, så det trengs flere steg. Fikk du $1{,}4$? Da brukte du feil fortegn på feilen. Fikk du $0{,}8$? Da glemte du å gange med $x_1=2$ (feilen i notatenes likning 90).
    """,
        hint="Regn ŷ først (0 eller 1). Feilen er y − ŷ. Gang med η og med x₁.",
    )
    return


@app.cell(hide_code=True)
def _(quiz_2_3):
    quiz_block(r"**Spørsmål 2.3.** Et perceptron klassifiserer et treningspunkt **riktig**. Hva gjør Rosenblatts regel med vektene?", quiz_2_3)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 3. Logiske porter, og XOR-problemet

    ### 3.1 NOT, AND og OR med ett perceptron

    Med riktige vekter kan et perceptron gjøre **logiske operasjoner** (notatene s. 36). Inputene er $0$ (usann) eller $1$ (sann).

    - **NOT** (ikke): snu verdien. $0\to1$ og $1\to0$.
    - **AND** (og): $1$ bare hvis **begge** er $1$. «Du får is hvis du har ryddet rommet **og** gjort lekser.»
    - **OR** (eller): $1$ hvis **minst én** er $1$. «Du får is hvis du har ryddet rommet **eller** gjort lekser (eller begge).»

    Notatene oppgir vektene. Vi sjekker dem med en **sannhetstabell** (*truth table*): regn $z$ for alle mulige input, og se om $H(z)$ blir riktig.

    **NOT** med $(w_1,b)=(-1;\;0{,}5)$:

    | $x_1$ | $z=-x_1+0{,}5$ | $H(z)$ | NOT $x_1$ |
    |---|---|---|---|
    | 0 | $0{,}5$ | 1 | 1 ✓ |
    | 1 | $-0{,}5$ | 0 | 0 ✓ |

    **AND** med $(w_1,w_2,b)=(1;\;1;\;-1{,}5)$ og **OR** med $(w_1,w_2,b)=(1;\;1;\;-0{,}5)$:

    | $x_1$ | $x_2$ | AND: $z=x_1+x_2-1{,}5$ | $H(z)$ | fasit AND | OR: $z=x_1+x_2-0{,}5$ | $H(z)$ | fasit OR |
    |---|---|---|---|---|---|---|---|
    | 0 | 0 | $-1{,}5$ | 0 | 0 ✓ | $-0{,}5$ | 0 | 0 ✓ |
    | 0 | 1 | $-0{,}5$ | 0 | 0 ✓ | $0{,}5$ | 1 | 1 ✓ |
    | 1 | 0 | $-0{,}5$ | 0 | 0 ✓ | $0{,}5$ | 1 | 1 ✓ |
    | 1 | 1 | $0{,}5$ | 1 | 1 ✓ | $1{,}5$ | 1 | 1 ✓ |

    Se at AND og OR har **de samme vektene**. Bare bias er forskjellig. Bias er terskelen: AND krever at summen $x_1+x_2$ er minst $1{,}5$ (begge må stemme ja), mens OR nøyer seg med $0{,}5$ (én stemme holder).

    ### 3.2 Beslutningsgrensen er en rett linje

    Perceptronet bytter svar der $z=0$, altså der $w_1x_1+w_2x_2+b=0$. Med to inputs er det likningen for en **rett linje**. Den kalles **beslutningsgrensen** (*decision boundary*). På den ene siden svarer perceptronet $1$, på den andre $0$. For AND er linjen $x_1+x_2=1{,}5$, og for OR er den $x_1+x_2=0{,}5$.

    Et perceptron kan altså bare gjøre én ting: **dele planet i to med en rett linje**. Det er nøkkelen til neste avsnitt.
    """)
    return


@app.function(hide_code=True)
def gate_points(gate):
    """The four inputs (0/1, 0/1) and the target for gate 'AND', 'OR' or 'XOR'."""
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
    y = {"AND": [0, 0, 0, 1], "OR": [0, 1, 1, 1], "XOR": [0, 1, 1, 0]}[gate]
    return X, np.array(y, dtype=float)


@app.function(hide_code=True)
def draw_gate_points(ax, X, y, wrong=None, size=150):
    """Class 1 as filled blue circles, class 0 as orange squares; wrong predictions get a red ring."""
    for xi, yi in zip(X, y):
        if yi == 1:
            ax.scatter([xi[0]], [xi[1]], s=size, color=COLORS[0], zorder=5, edgecolors="white", linewidths=1)
        else:
            ax.scatter([xi[0]], [xi[1]], s=size, marker="s", color=COLORS[1], zorder=5, edgecolors="white", linewidths=1)
    if wrong is not None:
        for xi in X[wrong]:
            ax.scatter([xi[0]], [xi[1]], s=size * 3.2, facecolors="none", edgecolors=COLORS[7], linewidths=2, zorder=6)


@app.function(hide_code=True)
def draw_perceptron_region(ax, w1, w2, b, color=COLORS[0], lim=(-0.5, 1.5), shade=True, line_style="-", label=None):
    """Shade where H(w1·x1 + w2·x2 + b) = 1 and draw the line w1·x1 + w2·x2 + b = 0."""
    g = np.linspace(lim[0], lim[1], 241)
    G1, G2 = np.meshgrid(g, g)
    Z = w1 * G1 + w2 * G2 + b
    if shade:
        ax.contourf(G1, G2, (Z >= 0).astype(float), levels=[0.5, 1.5], colors=[color], alpha=0.13)
    if np.any(Z > 0) and np.any(Z < 0):
        ax.contour(G1, G2, Z, levels=[0], colors=[color], linewidths=2, linestyles=line_style)
        if label:
            ax.plot([], [], color=color, linestyle=line_style, label=label)


@app.function(hide_code=True)
def style_unit_square(ax, title):
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylim(-0.5, 1.5)
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xlabel("$x_1$")
    ax.set_ylabel("$x_2$")
    ax.set_aspect("equal")
    ax.set_title(title)


@app.function(hide_code=True)
def gates_figure():
    """AND and OR with the notes' weights and their lines; XOR with three failed attempts."""
    fig = Figure(figsize=(10.4, 3.7), layout="constrained")
    axes = fig.subplots(1, 3)
    for ax, gate, (w1, w2, b) in zip(axes[:2], ["AND", "OR"], [(1, 1, -1.5), (1, 1, -0.5)]):
        X, y = gate_points(gate)
        draw_perceptron_region(ax, w1, w2, b)
        draw_gate_points(ax, X, y)
        style_unit_square(ax, f"{gate}: x₁ + x₂ − {abs(b):.1f} = 0".replace(".", ","))
    ax = axes[2]
    X, y = gate_points("XOR")
    for (w1, w2, b), col in zip([(1, 1, -0.5), (1, 1, -1.5), (1, -1, -0.5)], [COLORS[4], COLORS[3], COLORS[6]]):
        draw_perceptron_region(ax, w1, w2, b, color=col, shade=False, line_style="--")
    draw_gate_points(ax, X, y)
    style_unit_square(ax, "XOR: ingen rett linje virker")
    return fig


@app.cell(hide_code=True)
def _():
    mo.vstack([
        gates_figure(),
        mo.md(r"""
    *Figur 2.* De fire mulige inputene som punkter i planet. **Blå sirkel** = fasit $1$, **oransje firkant** = fasit $0$. Det blå feltet er der perceptronet svarer $1$. For AND og OR skiller én rett linje de blå fra de oransje. For XOR (til høyre) ligger de blå i to **motsatte hjørner**, og hver linje du prøver, får minst ett punkt på feil side.
    """),
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 3.3 XOR: når én linje ikke holder

    *Dette står ikke i notatene, men det ble spurt om på eksamen 2025 (oppgave 5.2), så vi går gjennom det fra bunnen.*

    **XOR** (*exclusive or*, «enten–eller») er $1$ når **nøyaktig én** av inputene er $1$, men ikke begge. «Du kan ta enten kake eller is til dessert, men ikke begge.»

    | $x_1$ | $x_2$ | XOR |
    |---|---|---|
    | 0 | 0 | 0 |
    | 0 | 1 | 1 |
    | 1 | 0 | 1 |
    | 1 | 1 | 0 |

    Se på figur 2, til høyre. Klassene ligger i et **sjakkbrettmønster**: de to blå punktene ligger i motsatte hjørner, og de to oransje i de to andre. Tenk på et lite sjakkbrett med fire ruter, der de to mørke rutene ligger på skrå. Du klarer ikke å skille mørkt fra lyst med ett rett knivkutt.

    > Et datasett er **lineært separerbart** (*linearly separable*) hvis du kan trekke **én rett linje** (med flere features: et flatt plan) slik at alle punktene fra den ene klassen havner på den ene siden, og alle fra den andre klassen på den andre siden.

    AND og OR er lineært separerbare. **XOR er ikke det.** Og siden et perceptron bare kan trekke én rett linje (del 3.2), **kan ikke ett perceptron lære XOR**, uansett vekter og uansett hvor lenge vi trener. Rosenblatts regel vil bare hoppe frem og tilbake for alltid.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.accordion({
        "Bevis med skolealgebra (for de nysgjerrige)": mo.md(r"""
    Anta at det finnes vekter $w_1,w_2,b$ som gir XOR. Da må alle fire radene stemme:

    1. $(0,0)\to0$: $\;b<0$
    2. $(0,1)\to1$: $\;w_2+b\ge0$
    3. $(1,0)\to1$: $\;w_1+b\ge0$
    4. $(1,1)\to0$: $\;w_1+w_2+b<0$

    Legg sammen 2 og 3: $w_1+w_2+2b\ge0$, altså $w_1+w_2+b\ge-b$. Fra 1 er $b<0$, så $-b>0$. Da er $w_1+w_2+b>0$. Men det strider mot 4. Altså finnes det **ingen** slike vekter.
    """)
    })
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 3.4 Ett skjult lag løser XOR

    Trikset er å bruke **flere perceptroner i to trinn**. XOR kan skrives med ord som: «**minst én** er sann (OR), men **ikke begge** (ikke AND)». Begge delene kan ett perceptron klare!

    - **Trinn 1, to noder side om side:** $h_1=\text{OR}(x_1,x_2)=H(x_1+x_2-0{,}5)$ og $h_2=\text{AND}(x_1,x_2)=H(x_1+x_2-1{,}5)$.
    - **Trinn 2, én node som ser på $h_1$ og $h_2$:** $\hat y=H(h_1-h_2-0{,}5)$. Den svarer $1$ bare hvis $h_1=1$ og $h_2=0$.

    | $x_1$ | $x_2$ | $h_1$ (OR) | $h_2$ (AND) | $z=h_1-h_2-0{,}5$ | $\hat y$ | XOR |
    |---|---|---|---|---|---|---|
    | 0 | 0 | 0 | 0 | $-0{,}5$ | 0 | 0 ✓ |
    | 0 | 1 | 1 | 0 | $0{,}5$ | 1 | 1 ✓ |
    | 1 | 0 | 1 | 0 | $0{,}5$ | 1 | 1 ✓ |
    | 1 | 1 | 1 | 1 | $-0{,}5$ | 0 | 0 ✓ |

    Nodene $h_1$ og $h_2$ ligger i et **skjult lag** (*hidden layer*): et lag mellom input og output, som vi ikke ser i dataene. Nettverket har nå arkitekturen $2\to2\to1$: to inputs, to skjulte noder, én output.

    **Hvorfor virker det?** Se på kolonnene $h_1$ og $h_2$. Det skjulte laget har **flyttet** de fire punktene til nye steder: $(0,1)$ og $(1,0)$ havner **begge** i $(h_1,h_2)=(1,0)$. I det nye rommet ligger de blå punktene ikke lenger i motsatte hjørner, og nå **kan** én linje skille dem (figur 3c). Det skjulte laget har laget nye features der problemet blir lett. Det er den viktigste ideen i hele kapitlet, og vi kommer tilbake til den i del 5.6.

    **Fra prosjekt 3.** Klassifiseringsdataene dine var XOR-aktige: klasse 1 når $x_0\cdot x_1<0$, altså i to motsatte kvadranter. En logistisk regresjon (én linje) har ingen sjanse der. Nettet ditt, $2\to10\,(\text{ReLU})\to1$, fikk $91{,}2\,\%$ på testdataene.
    """)
    return


@app.function(hide_code=True)
def xor_solution_figure():
    """(a) The 2-2-1 net that computes XOR. (b) Its two hidden lines in input space. (c) The hidden space."""
    fig = Figure(figsize=(10.4, 4.0), layout="constrained")
    ax0, ax1, ax2 = fig.subplots(1, 3, width_ratios=[1.15, 1, 1])
    draw_network(
        ax0, [2, 2, 1],
        node_text={(0, 0): "$x_1$", (0, 1): "$x_2$", (1, 0): "$h_1$", (1, 1): "$h_2$", (2, 0): r"$\hat y$"},
        node_fill={(1, 0): "#fdeee6", (1, 1): "#fdf3dc", (2, 0): "#e3f5ec"},
        edge_text={(1, 0, 0): "1", (1, 0, 1): "1", (1, 1, 0): "1", (1, 1, 1): "1", (2, 0, 0): "+1", (2, 1, 0): "−1"},
        layer_names=["input", "skjult lag", "output"], xgap=2.2, ygap=1.6, node_size=900, edge_t=0.32,
    )
    ax0.text(2.2, 1.22, "OR: b = −0,5", ha="center", va="bottom", fontsize=8.5, color=COLORS[1])
    ax0.text(2.2, -1.22, "AND: b = −1,5", ha="center", va="top", fontsize=8.5, color=COLORS[3])
    ax0.text(4.4, -0.45, "b = −0,5", ha="center", va="top", fontsize=8.5, color=COLORS[2])
    ax0.set_xlim(-0.6, 5.0)
    ax0.set_ylim(-1.75, 2.2)
    ax0.set_title("(a) Nettet 2 → 2 → 1")

    X, y = gate_points("XOR")
    g = np.linspace(-0.5, 1.5, 241)
    G1, G2 = np.meshgrid(g, g)
    band = (heaviside(G1 + G2 - 0.5) - heaviside(G1 + G2 - 1.5) - 0.5) >= 0
    ax1.contourf(G1, G2, band.astype(float), levels=[0.5, 1.5], colors=[COLORS[0]], alpha=0.13)
    draw_perceptron_region(ax1, 1, 1, -0.5, color=COLORS[1], shade=False, label="$h_1$: OR-linjen")
    draw_perceptron_region(ax1, 1, 1, -1.5, color=COLORS[3], shade=False, label="$h_2$: AND-linjen")
    draw_gate_points(ax1, X, y)
    style_unit_square(ax1, "(b) To linjer i input-rommet")
    ax1.legend(loc="lower left", fontsize=7.5)

    H1, H2 = heaviside(X.sum(1) - 0.5), heaviside(X.sum(1) - 1.5)
    draw_perceptron_region(ax2, 1, -1, -0.5, color=COLORS[2])
    draw_gate_points(ax2, np.c_[H1, H2], y)
    ax2.annotate("(0,1) og (1,0)\nhavner begge her", (1, 0), xytext=(-0.42, 0.42), fontsize=8.5, color="#52514e",
                 arrowprops=dict(arrowstyle="-|>", color=INK_MUTED, lw=1))
    ax2.annotate("(1,1)", (1, 1), xytext=(1.12, 1.18), fontsize=8.5, color="#52514e")
    ax2.annotate("(0,0)", (0, 0), xytext=(-0.42, -0.3), fontsize=8.5, color="#52514e")
    ax2.set_xlim(-0.5, 1.5)
    ax2.set_ylim(-0.5, 1.5)
    ax2.set_xticks([0, 1])
    ax2.set_yticks([0, 1])
    ax2.set_aspect("equal")
    ax2.set_xlabel("$h_1$ (OR)")
    ax2.set_ylabel("$h_2$ (AND)")
    ax2.set_title("(c) Det nye rommet: én linje holder")
    return fig


@app.cell(hide_code=True)
def _():
    mo.vstack([
        xor_solution_figure(),
        mo.md(r"""
    *Figur 3.* **(a)** Nettet som regner ut XOR. Tallene på pilene er vektene, og bias står ved hver node. **(b)** Hver skjult node er et perceptron med sin egen linje. Det blå båndet *mellom* linjene er der nettet svarer $1$: over OR-linjen, men under AND-linjen. To linjer klarer det én linje ikke kunne. **(c)** De samme fire punktene etter det skjulte laget. Nå ligger de to blå oppå hverandre i $(1,0)$, og den grønne linjen $h_1-h_2-0{,}5=0$ skiller klassene.
    """),
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 3.5 Prøv selv: perceptron-lekeplassen

    Velg en logisk port og dra i vektene. Klarer du å få alle fire punktene riktige? Prøv XOR også, og slå så på løsningen med ett skjult lag.
    """)
    return


@app.cell(hide_code=True)
def _():
    pg_gate = mo.ui.radio(options=["AND", "OR", "XOR"], value="AND", label="**Logisk port**", inline=True)
    pg_w1 = mo.ui.slider(-2, 2, step=0.1, value=1.0, label="$w_1$", show_value=True)
    pg_w2 = mo.ui.slider(-2, 2, step=0.1, value=1.0, label="$w_2$", show_value=True)
    pg_b = mo.ui.slider(-2, 2, step=0.1, value=-1.5, label="$b$", show_value=True)
    pg_hidden = mo.ui.switch(label="Vis XOR-løsningen med ett skjult lag (figur 3)")
    return pg_b, pg_gate, pg_hidden, pg_w1, pg_w2


@app.function(hide_code=True)
def playground_figure(gate, w1, w2, b, show_hidden):
    """Input space for a logic gate with a perceptron's line and region; optional XOR hidden-layer lines."""
    X, y = gate_points(gate)
    pred = heaviside(X @ np.array([w1, w2]) + b)
    wrong = pred != y
    fig = Figure(figsize=(5.4, 4.6), layout="constrained")
    ax = fig.subplots()
    if show_hidden:
        g = np.linspace(-0.5, 1.5, 241)
        G1, G2 = np.meshgrid(g, g)
        band = (heaviside(G1 + G2 - 0.5) - heaviside(G1 + G2 - 1.5) - 0.5) >= 0
        ax.contourf(G1, G2, band.astype(float), levels=[0.5, 1.5], colors=[COLORS[2]], alpha=0.16)
        draw_perceptron_region(ax, 1, 1, -0.5, color=COLORS[1], shade=False, line_style="--", label="$h_1$ (OR)")
        draw_perceptron_region(ax, 1, 1, -1.5, color=COLORS[3], shade=False, line_style="--", label="$h_2$ (AND)")
        draw_gate_points(ax, X, y)
        title = "Skjult lag: svaret er 1 i det grønne båndet"
    else:
        draw_perceptron_region(ax, w1, w2, b, label="din linje")
        draw_gate_points(ax, X, y, wrong=wrong)
        for xi, p in zip(X, pred):
            ax.text(xi[0] + 0.09, xi[1] + 0.09, f"ŷ={int(p)}", fontsize=9, color="#52514e", zorder=7)
        title = f"{gate}: {int((~wrong).sum())} av 4 riktige"
    style_unit_square(ax, title)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc="upper right", fontsize=8)
    return fig, int((~wrong).sum())


@app.cell(hide_code=True)
def _(pg_b, pg_gate, pg_hidden, pg_w1, pg_w2):
    _gate = pg_gate.value
    _w1, _w2, _b = round(pg_w1.value, 2), round(pg_w2.value, 2), round(pg_b.value, 2)
    _show = pg_hidden.value
    _fig, _n_right = playground_figure(_gate, _w1, _w2, _b, _show)
    if _show:
        _msg, _kind = (r"Med to skjulte noder (OR og AND) og en output-node som regner $H(h_1-h_2-0{,}5)$ får nettet **alle fire** XOR-punktene riktige. Glidebryterne styrer ikke dette nettet; slå av bryteren for å gå tilbake til ditt perceptron.", "success")
    elif _n_right == 4:
        _msg, _kind = (f"**Alle fire riktige!** Linjen ${tex(_w1, 1)}x_1{'+' if _w2 >= 0 else '-'}{tex(abs(_w2), 1)}x_2{'+' if _b >= 0 else '-'}{tex(abs(_b), 1)}=0$ skiller klassene. Det finnes mange linjer som virker; notatenes vekter er bare én av dem.", "success")
    elif _gate == "XOR":
        _msg, _kind = (f"**{_n_right} av 4.** Her vil du aldri klare 4 av 4: XOR er ikke lineært separerbart, så én linje får alltid minst ett punkt feil. Det beste ett perceptron kan gjøre, er 3 av 4. Slå på bryteren for å se hvordan ett skjult lag løser det.", "warn")
    else:
        _msg, _kind = (f"**{_n_right} av 4.** Punktene med rød ring er feil. Tips: AND og OR har samme $w_1=w_2=1$; det er $b$ som avgjør hvor mange «stemmer» som trengs.", "info")
    mo.vstack([
        mo.hstack([
            mo.vstack([pg_gate, pg_w1, pg_w2, pg_b, pg_hidden, mo.callout(mo.md(_msg), kind=_kind)], gap=0.6),
            _fig,
        ], widths=[1, 1.15], align="center"),
        mo.md(r"""
    *Figur 4.* Det blå feltet er der perceptronet $H(w_1x_1+w_2x_2+b)$ svarer $1$, og den blå linjen er beslutningsgrensen. Blå sirkel = fasit $1$, oransje firkant = fasit $0$, rød ring = feil svar. **Prøv dette:** (1) AND: endre bare $b$ fra $-1{,}5$ til $-0{,}5$. Nå har du OR. (2) Hva skjer med $b=0{,}5$? (3) XOR: finn en linje med 3 av 4 riktige. Kommer du lenger? (4) Slå på bryteren.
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
            "(w₁; w₂; b) = (1; 1; −0,5)": r"Riktig, slik notatene oppgir. $(0,0)$ gir $z=-0{,}5\to0$, og alle de andre gir $z\ge0{,}5\to1$.",
            "(w₁; w₂; b) = (1; 1; −1,5)": r"Det er **AND**. $(0,1)$ gir $z=-0{,}5\to0$, men OR skal gi $1$ der.",
            "(w₁; w₂; b) = (1; 1; 0,5)": r"Da blir $z\ge0{,}5$ for alle fire punktene, også $(0,0)$. Perceptronet svarer alltid $1$.",
            "(w₁; w₂; b) = (−1; −1; 0,5)": r"Dette er «verken eller» (NOR): $1$ bare for $(0,0)$. Det er det motsatte av OR.",
        },
        correct="(w₁; w₂; b) = (1; 1; −0,5)",
    )
    quiz_3_2 = mc_quiz(
        {
            "At én rett linje (eller et flatt plan) kan skille klassene helt": r"Riktig. Et perceptron trekker nettopp én slik linje, så det kan bare lære lineært separerbare problemer.",
            "At punktene ligger på en rett linje": r"Punktene kan ligge hvor som helst. Det er **grensen mellom klassene** som må kunne være en rett linje.",
            "At dataene har like mange punkter i hver klasse": r"Det kalles balanserte data (notatbok 03). Det har ingenting med linjer å gjøre.",
            "At hver feature hver for seg kan skille klassene": r"For AND kan ingen av featurene alene skille klassene, men AND er likevel lineært separerbart: linjen bruker begge.",
        },
        correct="At én rett linje (eller et flatt plan) kan skille klassene helt",
    )
    quiz_3_3 = mc_quiz(
        {
            "Det flytter punktene til et nytt rom der klassene kan skilles med én linje": r"Riktig. $(0,1)$ og $(1,0)$ havner begge i $(h_1,h_2)=(1,0)$, og da holder én linje (figur 3c).",
            "Det gjør at nettet kan bruke sigmoid i stedet for Heaviside": r"Nettet i figur 3 bruker Heaviside hele veien. Aktiveringsfunksjonen er ikke poenget; det er at det er **to trinn**.",
            "Det husker de fire punktene utenat": r"Nettet har ingen «hukommelse» av punkter. Det regner ut $h_1$ og $h_2$ med faste vekter for hvilken som helst input.",
            "Det splitter dataene slik et beslutningstre gjør": r"Et tre splitter uten å endre tallene. Det skjulte laget **regner ut nye tall** $h_1,h_2$: det transformerer dataene.",
        },
        correct="Det flytter punktene til et nytt rom der klassene kan skilles med én linje",
    )
    return quiz_3_1, quiz_3_2, quiz_3_3


@app.cell(hide_code=True)
def _(quiz_3_1):
    quiz_block(r"**Spørsmål 3.1.** Hvilke vekter gir **OR** med perceptronet $H(w_1x_1+w_2x_2+b)$?", quiz_3_1)
    return


@app.cell(hide_code=True)
def _(quiz_3_2):
    quiz_block(r"**Spørsmål 3.2.** Hva betyr det at et datasett med to klasser er **lineært separerbart**?", quiz_3_2)
    return


@app.cell(hide_code=True)
def _(quiz_3_3):
    quiz_block(r"**Spørsmål 3.3.** I XOR-nettet i figur 3: hva er det det skjulte laget gjør som ett perceptron ikke kan?", quiz_3_3)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 4. Aktiveringsfunksjoner: fra trappetrinn til myke kurver

    ### 4.1 Problemet med trappetrinnet

    Rosenblatts regel virker for ett perceptron. Men vi vil trene **mange lag** med gradient descent, slik vi trente logistisk regresjon i notatbok 02. Da trenger vi den **deriverte** av tapet, og tapet inneholder $H(z)$ (notatene s. 34). Her stopper det:

    - For $z<0$ og for $z>0$ er $H$ helt flat. Den deriverte er $H'(z)=0$ **nesten overalt**.
    - I $z=0$ hopper $H$ rett opp. Der er den **ikke deriverbar** (notatene: «0 overalt, og $\infty$ i ett punkt»).

    Tenk deg at du går ned et fjell i tåke og bare kan kjenne helningen under føttene (gradient descent, notatbok 02, del 5.1). På en trapp er hvert trinn helt flatt. Føttene kjenner ingen helning, så du vet ikke hvilken vei du skal gå. Og der trinnet bryter av, er det et stup, ikke en helning. Gradienten blir $0$, og ingenting lærer.

    Notatene nevner en ulempe til (s. 36): en **liten** endring i input kan gi en **stor** endring i output. $z=-0{,}01$ gir $0$, og $z=0{,}01$ gir $1$.

    ### 4.2 Sigmoid: et mykt trinn

    Løsningen er å bytte trappetrinnet med en **myk** kurve som gir kontinuerlige verdier. Den første du kjenner er **sigmoid** (likn. 92):

    $$
    \sigma(z)=\frac{1}{1+e^{-z}} .
    $$

    Sigmoid ligner på $H$ (lav til venstre, høy til høyre), men går **jevnt** fra $0$ til $1$. Den er deriverbar overalt, og den deriverte $\sigma'(z)=\sigma(z)\bigl(1-\sigma(z)\bigr)$ er aldri $0$ (00, del 1.5). Nå forteller gradienten hvilken vei vektene skal flyttes.

    **En node med sigmoid er nøyaktig logistisk regresjon** fra notatbok 02. Output er fortsatt mellom $0$ og $1$, men nå som en sannsynlighet ($0{,}73$), ikke et hardt ja/nei. Vil du ha en klasse, bruker du terskelen $0{,}5$ etterpå. Og noden er **ikke** lineær: sigmoid er en krum S-kurve.

    ### 4.3 ReLU: den enkle arbeidshesten

    I de **skjulte** lagene bruker kurset **ReLU** (*rectified linear unit*, likn. 94):

    $$
    \text{ReLU}(z)=\max(0,z).
    $$

    Negative tall blir $0$, positive tall slipper uendret gjennom. Det er som en **ventil** som bare slipper vann den ene veien. Den deriverte er $1$ for $z>0$ og $0$ for $z<0$, så gradienten kommer gjennom så lenge noden er «på». ReLU er også svært rask å regne ut.

    Hvorfor ikke bare la de skjulte nodene være lineære, uten aktivering? Fordi lineært etter lineært fortsatt er lineært: $3\cdot(2x)=6x$. Mange lineære lag på rad blir det samme som **ett** lineært lag, og da kan nettet ikke lære XOR. Det er den **ikke-lineære** aktiveringen som gjør lagene nyttige (notatene s. 38).

    ### 4.4 Softmax: sannsynligheter for flere klasser

    Med **flere enn to klasser** har output-laget én node per klasse. Hver node gir et tall (en *logit*), og vi vil gjøre tallene om til sannsynligheter som **summerer til 1**. Det gjør **softmax** (likn. 93):

    $$
    \text{softmax}(\mathbf z)_i=\frac{e^{z_i}}{\sum_j e^{z_j}} .
    $$

    Tenk på en kake som skal deles. Hver klasse får et stykke som er proporsjonalt med $e^{\text{poengsum}}$. Den med høyest poengsum får det største stykket, men alle får litt, og til sammen er det **hele kaken** ($=1$).

    **Regneeksempel.** Tre klasser med logits $\mathbf z=(2,\;1,\;0)$:

    1. Eksponer hver: $e^2\approx7{,}389$, $e^1\approx2{,}718$, $e^0=1$.
    2. Summen: $7{,}389+2{,}718+1=11{,}107$.
    3. Del hver på summen: $7{,}389/11{,}107\approx0{,}665$, $\;2{,}718/11{,}107\approx0{,}245$, $\;1/11{,}107\approx0{,}090$.

    Sjekk: $0{,}665+0{,}245+0{,}090=1{,}000$. ✓ Modellen tror mest på klasse 1, men er ikke helt sikker.

    Softmax passer sammen med **kryss-entropi for flere klasser**, $-\sum_i y_i\ln\hat y_i$, fra notatbok 02, del 9.3. Med to klasser blir softmax det samme som sigmoid.
    """)
    return


@app.function(hide_code=True)
def activation_figure():
    """(a) Heaviside, (b) sigmoid, (c) ReLU, each with its derivative dashed; (d) softmax of logits (2, 1, 0)."""
    fig = Figure(figsize=(10.4, 3.3), layout="constrained")
    axes = fig.subplots(1, 4, width_ratios=[1, 1, 1, 0.95])
    z = np.linspace(-4, 4, 801)
    neg, pos = z < 0, z >= 0
    ax = axes[0]
    ax.plot(z[neg], heaviside(z[neg]), color=COLORS[0], label="H(z)")
    ax.plot(z[pos], heaviside(z[pos]), color=COLORS[0])
    ax.plot(z, np.zeros_like(z), color=COLORS[1], linestyle="--", label="H′(z) = 0")
    ax.annotate("ikke deriverbar\ni z = 0", (0, 0.5), xytext=(0.5, 0.42), fontsize=8.5, color="#52514e")
    ax.set_title("(a) Heaviside")
    ax = axes[1]
    ax.plot(z, sigmoid(z), color=COLORS[0], label="σ(z)")
    ax.plot(z, sigmoid(z) * (1 - sigmoid(z)), color=COLORS[1], linestyle="--", label="σ′(z)")
    ax.set_title("(b) Sigmoid")
    ax = axes[2]
    ax.plot(z, relu(z), color=COLORS[0], label="ReLU(z)")
    ax.plot(z[neg], np.zeros(neg.sum()), color=COLORS[1], linestyle="--", label="ReLU′(z)")
    ax.plot(z[pos], np.ones(pos.sum()), color=COLORS[1], linestyle="--")
    ax.set_ylim(-0.3, 4.2)
    ax.set_title("(c) ReLU")
    for ax in axes[:3]:
        ax.set_xlabel("z")
        ax.legend(loc="upper left", fontsize=8)
    axes[0].set_ylim(-0.2, 1.35)
    axes[1].set_ylim(-0.2, 1.35)
    axes[0].set_ylabel("verdi")
    ax = axes[3]
    logits = np.array([2.0, 1.0, 0.0])
    p = softmax(logits)
    xs = np.arange(3)
    ax.bar(xs - 0.2, logits, width=0.38, color="#c3c2b7", label="logit z")
    ax.bar(xs + 0.2, p, width=0.38, color=COLORS[2], label="softmax")
    for xi, pi in zip(xs, p):
        ax.text(xi + 0.2, pi + 0.06, f"{pi:.3f}".replace(".", ","), ha="center", fontsize=8.5, color="#52514e")
    ax.set_xticks(xs, ["klasse 1", "klasse 2", "klasse 3"], fontsize=8.5)
    ax.set_ylim(0, 2.4)
    ax.legend(loc="upper right", fontsize=8)
    ax.set_title("(d) Softmax av (2, 1, 0)")
    return fig


@app.cell(hide_code=True)
def _():
    mo.vstack([
        activation_figure(),
        mo.md(r"""
    *Figur 5.* Heltrukken linje = funksjonen, stiplet = den deriverte. **(a)** Heaviside har derivert $0$ overalt unntatt i hoppet, der den ikke er definert: gradienten gir ingen retning. **(b)** Sigmoid har en derivert som aldri er $0$. **(c)** ReLU har derivert $1$ for positive $z$ og $0$ for negative. **(d)** Softmax gjør logits (grå) om til sannsynligheter (grønne) som summerer til $1$. Rekkefølgen er den samme; den største logiten får størst sannsynlighet.
    """),
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 4.5 Hvilken aktiveringsfunksjon hvor?

    Det viktigste valget er hva **output-laget** skal bruke. Det avhenger av hva du skal predikere (notatene s. 36):

    | Hvor / oppgave | Aktivering | Hvorfor |
    |---|---|---|
    | Skjulte lag (i dette kurset) | **ReLU** | Enkel, rask og ikke-lineær. |
    | Output, **binær** klassifisering | **sigmoid** (1 node) | Gir en sannsynlighet i $[0,1]$. |
    | Output, **flere klasser** | **softmax** (1 node per klasse) | Sannsynlighetene summerer til $1$. |
    | Output, **regresjon** (et tall) | **ingen** (lineær) | Prediksjonen må kunne bli hvilket som helst tall, ikke bare noe i $[0,1]$. |
    | Det opprinnelige perceptronet | Heaviside | Bare historisk. Kan ikke trenes med gradienter. |

    I notatene heter de skjulte lagene med mange noder **MLP** (*multi layer perceptron*), selv om nodene ikke lenger bruker Heaviside. I prosjekt 3 brukte du **GELU** i regresjonsnettet, en myk variant av ReLU. Det går fint; kurset holder seg til ReLU.
    """)
    return


@app.cell(hide_code=True)
def _():
    exam_trap(r"""
    Spørsmål om Heaviside og sigmoid har typiske feilsvar (eksamen 2025, oppgave 5.1 og 5.3). Heaviside er uegnet fordi den **ikke er deriverbar overalt og har derivert null nesten overalt**. «Den gir negative verdier» og «den gir verdier utenfor $[0,1]$» er feil: Heaviside gir bare $0$ eller $1$. Og sigmoid gjør nevronet **deriverbart**, så det kan trenes med gradient descent. «Sigmoid gjør at nevronet alltid gir 0 eller 1» er feil (det er Heaviside), og «nevronet blir lineært» er feil (sigmoid er krum).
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
            "0": r"Riktig. Heaviside er helt flat for $z>0$ (verdien er $1$ hele veien), så stigningen er $0$. Gradient descent får derfor ingen informasjon om hvilken vei vektene skal flyttes.",
            "1": r"$1$ er **verdien** $H(2)$, ikke den deriverte. Den deriverte er stigningen, og kurven er flat der.",
            "∞": r"Hoppet er i $z=0$, ikke i $z=2$. Bare der er Heaviside ikke deriverbar.",
            "0,5": r"Du tenker kanskje på $\sigma(0)=0{,}5$. Heaviside har ingen slik verdi.",
        },
        correct="0",
    )
    calc_4_2 = mo.ui.number(label=r"$\text{softmax}(\mathbf z)_1=$")
    quiz_4_3 = mc_quiz(
        {
            "Ingen (lineær) aktivering": r"Riktig. En pris kan være et hvilket som helst tall, så output-noden må kunne gi ut summen $\sum w_ia_i+b$ direkte (notatene s. 36).",
            "Sigmoid": r"Sigmoid gir bare tall mellom $0$ og $1$. Da kan ikke nettet predikere en pris på $3{,}5$ millioner.",
            "Softmax": r"Softmax er for flere klasser og gir tall som summerer til $1$. Med én output-node gir softmax alltid nøyaktig $1$.",
            "Heaviside": r"Heaviside gir bare $0$ eller $1$, og kan heller ikke trenes med gradienter.",
        },
        correct="Ingen (lineær) aktivering",
    )
    quiz_4_4 = mc_quiz(
        {
            "Softmax, med tre noder": r"Riktig. Én node per klasse, og softmax gjør tallene om til sannsynligheter som summerer til $1$.",
            "Sigmoid, med én node": r"Sigmoid med én node passer for **to** klasser. Med tre klasser trenger vi tre sannsynligheter.",
            "ReLU, med tre noder": r"ReLU brukes i skjulte lag. Den gir ikke sannsynligheter: $\text{ReLU}(5)=5$, og summen blir ikke $1$.",
            "Ingen aktivering, med én node": r"Det passer for regresjon. Her er target en av tre klasser.",
        },
        correct="Softmax, med tre noder",
    )
    return calc_4_2, quiz_4_1, quiz_4_3, quiz_4_4


@app.cell(hide_code=True)
def _(quiz_4_1):
    quiz_block(r"**Spørsmål 4.1.** Hva er den deriverte av Heaviside-funksjonen i $z=2$?", quiz_4_1)
    return


@app.cell(hide_code=True)
def _(calc_4_2):
    calc_block(
        r"**Spørsmål 4.2.** Et nett for tre klasser gir logits $\mathbf z=(3,\;1,\;0)$. Regn ut sannsynligheten for klasse 1, $\text{softmax}(\mathbf z)_1$, med tre desimaler.",
        calc_4_2, 0.844, 0.002,
        r"""
    1. $e^3\approx20{,}086$, $\;e^1\approx2{,}718$, $\;e^0=1$.
    2. Sum: $20{,}086+2{,}718+1=23{,}804$.
    3. $\text{softmax}(\mathbf z)_1=20{,}086/23{,}804\approx0{,}844$.

    De andre blir $0{,}114$ og $0{,}042$, og alle tre summerer til $1$. Sammenlign med eksempelet $(2,1,0)$, der klasse 1 fikk $0{,}665$: en større avstand mellom logitene gir en mer **sikker** modell. Fikk du $3/4=0{,}75$? Da delte du logitene direkte uten å ta $e^{z}$ først.
    """,
        hint="Ta e opphøyd i hver logit, legg sammen, og del e³ på summen.",
    )
    return


@app.cell(hide_code=True)
def _(quiz_4_3):
    quiz_block(r"**Spørsmål 4.3.** Et nevralt nett skal anslå **boligpriser** i kroner. Hvilken aktivering bør output-noden ha?", quiz_4_3)
    return


@app.cell(hide_code=True)
def _(quiz_4_4):
    quiz_block(r"**Spørsmål 4.4.** Et nett skal klassifisere bilder av **katt, hund eller fugl**. Hva bør output-laget være?", quiz_4_4)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 5. Arkitektur og forward pass

    ### 5.1 Lag på lag

    Hvordan nodene er satt sammen, kalles nettets **arkitektur** (*architecture*). Et nevralt nett består av **lag** (*layers*). Hvert lag er noen noder stablet i høyden, og noder i samme lag snakker ikke med hverandre. Informasjonen går bare fra ett lag til det neste (notatene s. 36–37):

    - **Input-laget** tar imot dataene. Det har like mange noder som dataene har **features**.
    - **Skjulte lag** (*hidden layers*, også kalt indre lag) ligger i midten. Her skjer transformasjonene.
    - **Output-laget** gir prediksjonen. Det har like mange noder som det er **targets** (for klassifisering med softmax: én per klasse).

    Tenk på et **samlebånd** i en fabrikk. Hver stasjon (lag) får alt som kom fra stasjonen før, bearbeider det, og sender resultatet videre. Ingen sender noe bakover, og ingen hopper over en stasjon.

    I kurset bruker vi nett der **hver** node i et lag er koblet til **hver** node i neste lag. De kalles **fully connected** (alle naboer er koblet) **feed-forward** (informasjonen går bare fremover, fra input mot output). Et annet navn er **MLP**. Andre arkitekturer, som konvolusjonsnett for bilder og transformere for språk, er ikke pensum.

    ### 5.2 Formelen for én node

    Hver node gjør det samme som perceptronet: vektet sum pluss bias, og så en aktiveringsfunksjon $g$. Likning 95 i notatene sier det for node $j$ i lag $l$:

    $$
    a^{(l)}_j=g\Bigl(\sum_i w^{(l)}_{ij}\,a^{(l-1)}_i+b^{(l)}_j\Bigr).
    $$

    Les det slik: «aktiveringen til node $j$ i lag $l$ er $g$ av den vektede summen av alle aktiveringene i laget før, pluss nodens bias».

    - $l$ er nummeret på laget. Input-laget er $l=0$, så $a^{(0)}_i=x_i$.
    - $i$ teller nodene i **forrige** lag, $j$ teller nodene i **dette** laget.
    - $w^{(l)}_{ij}$ er vekten på koblingen **fra** node $i$ **til** node $j$.
    - $a$ står for **aktivering** (*activation*): tallet en node sender videre.

    **Eksempel fra notatene (likn. 96–98).** To features $x_1,x_2$ og et skjult lag med tre noder:

    $$
    \begin{aligned}
    a^{(1)}_1&=g\bigl(w^{(1)}_{11}x_1+w^{(1)}_{21}x_2+b^{(1)}_1\bigr)\\
    a^{(1)}_2&=g\bigl(w^{(1)}_{12}x_1+w^{(1)}_{22}x_2+b^{(1)}_2\bigr)\\
    a^{(1)}_3&=g\bigl(w^{(1)}_{13}x_1+w^{(1)}_{23}x_2+b^{(1)}_3\bigr)
    \end{aligned}
    $$

    ### 5.3 Matriseform og dimensjonssjekk

    De tre likningene er tre prikkprodukter, og tre prikkprodukter på en gang er matrise ganger vektor (00, del 4.3). Likning 99:

    $$
    \underbrace{\begin{pmatrix}a^{(1)}_1\\a^{(1)}_2\\a^{(1)}_3\end{pmatrix}}_{3\times1}
    =g\left(
    \underbrace{\begin{pmatrix}w^{(1)}_{11}&w^{(1)}_{21}\\w^{(1)}_{12}&w^{(1)}_{22}\\w^{(1)}_{13}&w^{(1)}_{23}\end{pmatrix}}_{3\times2}
    \underbrace{\begin{pmatrix}x_1\\x_2\end{pmatrix}}_{2\times1}
    +\underbrace{\begin{pmatrix}b^{(1)}_1\\b^{(1)}_2\\b^{(1)}_3\end{pmatrix}}_{3\times1}
    \right)
    $$

    **Dimensjonssjekk:** $(3\times2)(2\times1)=(3\times1)$. De to indre tallene ($2$ og $2$) må være like, og svaret får de ytre tallene ($3\times1$): én verdi per node. Hver **rad** i vektmatrisen hører til én node i det nye laget. Kort skrevet: $\mathbf a^{(l)}=g\bigl(W^{(l)}\mathbf a^{(l-1)}+\mathbf b^{(l)}\bigr)$.

    Generelt: et lag med $m$ noder som får input fra $n$ noder, har en $m\times n$ vektmatrise og gjør $n$ tall om til $m$ nye tall. Å regne seg gjennom alle lagene fra input til output kalles en **forward pass** (*forward pass*): fra data til prediksjon.
    """)
    return


@app.function(hide_code=True)
def forward_figure():
    """The worked 2-2-1 example: x = (1, 2), ReLU hidden layer, sigmoid output, all numbers on the sketch."""
    fig = Figure(figsize=(9.0, 3.9), layout="constrained")
    ax = fig.subplots()
    draw_network(
        ax, [2, 2, 1],
        node_text={(0, 0): "$x_1=1$", (0, 1): "$x_2=2$", (1, 0): "$a_1=0$", (1, 1): "$a_2=0{,}5$",
                   (2, 0): r"$\hat y=0{,}62$"},
        node_fill={(1, 0): "#f1f0ec", (1, 1): "#fdeee6", (2, 0): "#e3f5ec"},
        edge_text={(1, 0, 0): "1", (1, 1, 0): "−1", (1, 0, 1): "0,5", (1, 1, 1): "0,5",
                   (2, 0, 0): "1", (2, 1, 0): "2"},
        layer_names=["input (lag 0)", "skjult lag, ReLU (lag 1)", "output, sigmoid (lag 2)"],
        xgap=3.6, ygap=1.9, node_size=2300, fontsize=9.5, edge_t=0.28,
    )
    ax.text(3.6, 1.55, "z₁ = 1·1 − 1·2 + 0 = −1  →  ReLU = 0", ha="center", fontsize=8.5, color="#52514e")
    ax.text(3.6, -1.55, "z₂ = 0,5·1 + 0,5·2 − 1 = 0,5  →  ReLU = 0,5", ha="center", fontsize=8.5, color="#52514e", va="top")
    ax.text(7.2, -0.62, "z = 1·0 + 2·0,5 − 0,5 = 0,5\nσ(0,5) ≈ 0,62", ha="center", fontsize=8.5, color="#52514e", va="top")
    ax.set_xlim(-1.0, 8.6)
    ax.set_ylim(-2.4, 2.4)
    ax.set_title("Forward pass gjennom et 2 → 2 → 1-nett")
    return fig


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 5.4 En hel forward pass for hånd

    Vi tar et lite nett: 2 inputs, et skjult lag med 2 ReLU-noder og én sigmoid-output (for binær klassifisering). Input er $\mathbf x=(1,\;2)$.

    **Lag 1 (skjult, ReLU).** Vektmatrisen har én rad per skjult node:

    $$
    W^{(1)}=\begin{pmatrix}1&-1\\0{,}5&0{,}5\end{pmatrix},\qquad \mathbf b^{(1)}=\begin{pmatrix}0\\-1\end{pmatrix}.
    $$

    1. Vektet sum: $W^{(1)}\mathbf x+\mathbf b^{(1)}=\begin{pmatrix}1\cdot1+(-1)\cdot2+0\\0{,}5\cdot1+0{,}5\cdot2-1\end{pmatrix}=\begin{pmatrix}-1\\0{,}5\end{pmatrix}$. Dimensjoner: $(2\times2)(2\times1)+(2\times1)=(2\times1)$.
    2. ReLU: $\mathbf a^{(1)}=\begin{pmatrix}\max(0,-1)\\\max(0;\;0{,}5)\end{pmatrix}=\begin{pmatrix}0\\0{,}5\end{pmatrix}$. Den første noden er «av» for denne inputen.

    **Lag 2 (output, sigmoid).** $W^{(2)}=\begin{pmatrix}1&2\end{pmatrix}$ (en $1\times2$-matrise) og $b^{(2)}=-0{,}5$.

    3. Vektet sum: $z=1\cdot0+2\cdot0{,}5-0{,}5=0{,}5$. Dimensjoner: $(1\times2)(2\times1)=(1\times1)$.
    4. Sigmoid: $\hat y=\sigma(0{,}5)=\dfrac{1}{1+e^{-0{,}5}}\approx0{,}622$.

    Nettet sier $62\,\%$ sjanse for klasse 1. Hele forward pass er bare del 2 og 3 fra notatbok 02, gjentatt lag for lag.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack([
        forward_figure(),
        mo.md(r"""
    *Figur 6.* Regnestykket fra del 5.4 tegnet som et nett. Tallene på pilene er vektene. Den øverste skjulte noden (grå) får negativ sum og blir slått av av ReLU, så bare den nederste sender noe videre. Informasjonen går bare fra venstre mot høyre: det er derfor det heter *feed-forward*.
    """),
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 5.5 Den samme forward pass i numpy

    I kode er hvert lag én linje: `@` er matrisemultiplikasjon. Les koden og sammenlign med utregningen over.
    """)
    return


@app.cell
def _():
    _x = np.array([1.0, 2.0])  # input, shape (2,)
    _W1 = np.array([[1.0, -1.0],
                    [0.5, 0.5]])  # 2 skjulte noder × 2 inputs
    _b1 = np.array([0.0, -1.0])
    _W2 = np.array([[1.0, 2.0]])  # 1 output-node × 2 skjulte noder
    _b2 = np.array([-0.5])

    _a1 = np.maximum(0, _W1 @ _x + _b1)  # skjult lag: ReLU(W1 x + b1)
    _y_hat = 1 / (1 + np.exp(-(_W2 @ _a1 + _b2)))  # output: sigmoid(W2 a1 + b2)
    print("a1    =", _a1, "  shape", _a1.shape)
    print("y_hat =", _y_hat.round(3), "  shape", _y_hat.shape)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 5.6 Hvert lag lager nye features

    Gå tilbake til tabellen i del 1. Et lag med $m$ noder tar inn $n$ tall og gir ut $m$ **nye** tall. Det er en transformasjon av dataene til et nytt rom med $m$ dimensjoner, og fordi $g$ er ikke-lineær, er transformasjonen **ikke-lineær** (notatene s. 38). Du så det i figur 3c: det skjulte laget flyttet XOR-punktene slik at én linje holdt.

    Husk **feature engineering** fra notatbok 04, del 6: der lagde **du** en ny feature $x^2$ for hånd, slik at en lineær modell kunne tilpasse en bue. Et nevralt nett gjør dette **selv**. De skjulte lagene lærer hvilke nye features som er nyttige, i takt med at nettet trenes. Notatene kaller det en **automatisk feature-transformasjon**.

    Figur 7 viser forskjellen på XOR-aktige data som i prosjekt 3 (klasse 1 når $x_1\cdot x_2<0$, med litt støy):

    - **Logistisk regresjon** ganger og legger sammen, og kan bare trekke **én rett linje**.
    - **Et beslutningstre** splitter langs aksene uten å endre dataene, og lager **trappetrinn**.
    - **Et nevralt nett** $2\to10\to1$ transformerer dataene og får en **myk, bøyd** grense som følger mønsteret.
    """)
    return


@app.function(hide_code=True)
def make_xor_data(n, seed, noise=0.08):
    """XOR-like data as in project 3: x uniform in [-1, 1]², class 1 when x1·x2 < 0, a share `noise` of labels flipped."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1, 1, size=(n, 2))
    y = (X[:, 0] * X[:, 1] < 0).astype(float)
    flip = rng.random(n) < noise
    y[flip] = 1 - y[flip]
    return X, y


@app.function(hide_code=True)
def mlp_init(n_in, n_hidden, seed):
    """Random start weights for a 2-layer MLP n_in → n_hidden (ReLU) → 1 (sigmoid). Rows of W = nodes."""
    rng = np.random.default_rng(seed)
    return {"W1": rng.normal(0, np.sqrt(2 / n_in), (n_hidden, n_in)), "b1": np.zeros(n_hidden),
            "W2": rng.normal(0, np.sqrt(1 / n_hidden), (1, n_hidden)), "b2": np.zeros(1)}


@app.function(hide_code=True)
def mlp_forward(params, X):
    """Forward pass for many points at once (X has one row per point). Returns (Z1, A1, y_hat)."""
    Z1 = X @ params["W1"].T + params["b1"]
    A1 = relu(Z1)
    y_hat = sigmoid(A1 @ params["W2"].T + params["b2"])[:, 0]
    return Z1, A1, y_hat


@app.function(hide_code=True)
def bce_loss(y, y_hat):
    """Mean binary cross-entropy (notebook 02, part 4)."""
    y_hat = np.clip(y_hat, 1e-12, 1 - 1e-12)
    return float(np.mean(-y * np.log(y_hat) - (1 - y) * np.log(1 - y_hat)))


@app.function(hide_code=True)
def mlp_gradients(params, X, y):
    """Backpropagation for the 2-layer MLP with BCE: the chain rule, from the output back to the first layer."""
    Z1, A1, y_hat = mlp_forward(params, X)
    d_out = (y_hat - y)[:, None] / len(y)  # «feil» i output-noden (sigmoid + BCE gir ŷ − y)
    grads = {"W2": d_out.T @ A1, "b2": d_out.sum(0)}  # feil ganger aktiveringen før
    d_hidden = (d_out @ params["W2"]) * (Z1 > 0)  # send feilen bakover via W2, ReLU′ = 1 eller 0
    grads["W1"] = d_hidden.T @ X
    grads["b1"] = d_hidden.sum(0)
    return grads


@app.function(hide_code=True)
def train_mlp(X, y, X_val, y_val, n_hidden=10, batch_size=None, epochs=60, lr=0.5, seed=0):
    """Train the MLP with (mini-batch) gradient descent. batch_size=None means full batch.
    Returns params and per-epoch train/val loss and val accuracy."""
    params = mlp_init(X.shape[1], n_hidden, seed)
    rng = np.random.default_rng(seed + 100)
    n = len(y)
    B = n if batch_size is None else batch_size
    hist = {"train": [], "val": [], "val_acc": [], "updates": 0}
    for _epoch in range(epochs):
        order = rng.permutation(n)  # stokk dataene hver epoke
        for start in range(0, n, B):
            idx = order[start:start + B]
            g = mlp_gradients(params, X[idx], y[idx])
            params = {k: params[k] - lr * g[k] for k in params}  # θ ← θ − η·gradient
            hist["updates"] += 1
        hist["train"].append(bce_loss(y, mlp_forward(params, X)[2]))
        val_pred = mlp_forward(params, X_val)[2]
        hist["val"].append(bce_loss(y_val, val_pred))
        hist["val_acc"].append(float(np.mean((val_pred > 0.5) == y_val)))
    return params, hist


@app.cell(hide_code=True)
def _():
    # Precomputed once (well under a second): the project-3-like data and the nets used in figures 7 and 9.
    xor_train = make_xor_data(400, seed=3)
    xor_val = make_xor_data(200, seed=4)
    xor_runs = {
        "mini": train_mlp(*xor_train, *xor_val, n_hidden=10, batch_size=32, epochs=60, lr=0.5, seed=0),
        "full": train_mlp(*xor_train, *xor_val, n_hidden=10, batch_size=None, epochs=60, lr=0.5, seed=0),
    }
    return xor_runs, xor_train, xor_val


@app.function(hide_code=True)
def three_models_figure(xor_train, xor_val, mlp_params):
    """Decision regions of logistic regression, a depth-4 tree and the trained MLP on the XOR-like data."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.tree import DecisionTreeClassifier

    X, y = xor_train
    Xv, yv = xor_val
    logreg = LogisticRegression().fit(X, y)
    tree = DecisionTreeClassifier(max_depth=4, random_state=0).fit(X, y)
    g = np.linspace(-1, 1, 201)
    G1, G2 = np.meshgrid(g, g)
    grid = np.c_[G1.ravel(), G2.ravel()]
    models = [
        ("(a) Logistisk regresjon", lambda P: logreg.predict_proba(P)[:, 1]),
        ("(b) Beslutningstre, dybde 4", lambda P: tree.predict_proba(P)[:, 1]),
        ("(c) Nevralt nett 2 → 10 → 1", lambda P: mlp_forward(mlp_params, P)[2]),
    ]
    fig = Figure(figsize=(10.4, 3.7), layout="constrained")
    axes = fig.subplots(1, 3)
    for ax, (title, prob) in zip(axes, models):
        P = prob(grid).reshape(G1.shape)
        ax.contourf(G1, G2, (P > 0.5).astype(float), levels=[-0.5, 0.5, 1.5], colors=[COLORS[1], COLORS[0]], alpha=0.16)
        ax.contour(G1, G2, P, levels=[0.5], colors=["#52514e"], linewidths=1.3)
        ax.grid(False)
        ax.scatter(X[y == 1, 0], X[y == 1, 1], s=10, color=COLORS[0], alpha=0.8, zorder=3)
        ax.scatter(X[y == 0, 0], X[y == 0, 1], s=10, color=COLORS[1], marker="s", alpha=0.8, zorder=3)
        acc = np.mean((prob(Xv) > 0.5) == yv)
        ax.set_title(f"{title}\nvaliderings-accuracy {acc:.0%}".replace("%", " %"), fontsize=10.5)
        ax.set_xlabel("$x_1$")
        ax.set_aspect("equal")
        ax.set_xlim(-1, 1)
        ax.set_ylim(-1, 1)
    axes[0].set_ylabel("$x_2$")
    return fig


@app.cell(hide_code=True)
def _(xor_runs, xor_train, xor_val):
    mo.vstack([
        three_models_figure(xor_train, xor_val, xor_runs["mini"][0]),
        mo.md(r"""
    *Figur 7.* Tre modeller på de samme XOR-aktige dataene (blå = klasse 1, oransje = klasse 0). Fargen i bakgrunnen er modellens svar, og den grå linjen er beslutningsgrensen. **(a)** Én rett linje: omtrent som å gjette. **(b)** Treet klarer mønsteret med trappetrinn langs aksene. Her er det faktisk litt bedre enn nettet, fordi grensen i dataene følger aksene, og det er akkurat det trær er gode på. **(c)** Nettet lager sin egen bøyde grense, uten at noen har fortalt det at aksene er viktige. Omtrent $8\,\%$ av fasitene er byttet om med vilje (støy), så ingen modell kan få $100\,\%$. Nettet er trent med mini-batch SGD som i del 8.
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
    calc_5_1 = mo.ui.number(label=r"$\hat y=$")
    quiz_5_2 = mc_quiz(
        {
            "5 × 1": r"Riktig. Vektmatrisen er $5\times4$, input er $4\times1$, og $(5\times4)(4\times1)=(5\times1)$: ett tall per node i laget.",
            "4 × 1": r"Laget har $5$ noder, og hver node gir ett tall. Output har derfor $5$ tall, ikke $4$.",
            "5 × 4": r"Det er formen på **vektmatrisen** $W$. Aktiveringene $\mathbf a$ er én verdi per node: $5\times1$.",
            "1 × 1": r"Det ville vært en enkelt node. Laget har fem.",
        },
        correct="5 × 1",
    )
    quiz_5_3 = mc_quiz(
        {
            "7 input-noder og 3 output-noder": r"Riktig. Input-laget har én node per feature, og output-laget med softmax har én node per klasse (notatene s. 36–37).",
            "3 input-noder og 7 output-noder": r"Det er motsatt. Input-laget følger **features**, output-laget følger **targets**.",
            "7 input-noder og 1 output-node": r"Én output-node holder for **to** klasser (med sigmoid). Med tre klasser og softmax trenger vi tre.",
            "Det kan vi velge fritt, som for de skjulte lagene": r"Bare de **skjulte** lagene kan velges fritt. Input og output er bestemt av dataene.",
        },
        correct="7 input-noder og 3 output-noder",
    )
    quiz_5_4 = mc_quiz(
        {
            "Det transformerer dataene ikke-lineært til et nytt rom, med én dimensjon per node": r"Riktig. Laget lager nye features automatisk (notatene s. 38).",
            "Det splitter dataene i to deler uten å endre dem": r"Det beskriver en node i et **beslutningstre**.",
            "Det ganger dataene med vekter og legger sammen, og ingenting mer": r"Det er **regresjon**. Et lag i et nevralt nett har i tillegg en ikke-lineær aktiveringsfunksjon $g$, og det er den som gjør det nyttig.",
            "Det velger ut de viktigste featurene og kaster resten": r"Laget kaster ingen features. Alle inputs er koblet til alle nodene, og hver node lager en ny kombinasjon.",
        },
        correct="Det transformerer dataene ikke-lineært til et nytt rom, med én dimensjon per node",
    )
    return calc_5_1, quiz_5_2, quiz_5_3, quiz_5_4


@app.cell(hide_code=True)
def _(calc_5_1):
    calc_block(
        r"""**Spørsmål 5.1.** Et $2\to2\to1$-nett har ReLU i det skjulte laget og sigmoid i output. Input er $\mathbf x=(2,\;1)$.

    $$W^{(1)}=\begin{pmatrix}1&1\\-1&2\end{pmatrix},\quad \mathbf b^{(1)}=\begin{pmatrix}-1\\0\end{pmatrix},\quad W^{(2)}=\begin{pmatrix}0{,}5&-1\end{pmatrix},\quad b^{(2)}=0 .$$

    Regn ut $\hat y$ med tre desimaler.""",
        calc_5_1, 0.731, 0.002,
        r"""
    1. Skjult lag, vektet sum: $\begin{pmatrix}1\cdot2+1\cdot1-1\\-1\cdot2+2\cdot1+0\end{pmatrix}=\begin{pmatrix}2\\0\end{pmatrix}$.
    2. ReLU: $\mathbf a^{(1)}=(2,\;0)$.
    3. Output: $z=0{,}5\cdot2+(-1)\cdot0+0=1$.
    4. $\hat y=\sigma(1)=1/(1+e^{-1})\approx0{,}731$.

    Fikk du et annet svar? Sjekk at du brukte **rad** $j$ i $W^{(1)}$ for node $j$ (rad 1 er vektene inn til skjult node 1). Fikk du $1$? Da glemte du sigmoid til slutt.
    """,
        hint="Regn W⁽¹⁾x + b⁽¹⁾ rad for rad, bruk ReLU, og så output-noden med sigmoid.",
    )
    return


@app.cell(hide_code=True)
def _(quiz_5_2):
    quiz_block(r"**Spørsmål 5.2.** Et lag har $5$ noder og får input fra et lag med $4$ noder. Hvilken dimensjon har aktiveringsvektoren $\mathbf a=g(W\mathbf x+\mathbf b)$ som laget gir ut?", quiz_5_2)
    return


@app.cell(hide_code=True)
def _(quiz_5_3):
    quiz_block(r"**Spørsmål 5.3.** Dataene har $7$ features, og target er én av $3$ klasser. Hvor mange noder må input-laget og output-laget ha?", quiz_5_3)
    return


@app.cell(hide_code=True)
def _(quiz_5_4):
    quiz_block(r"**Spørsmål 5.4.** Hva gjør et skjult lag i et nevralt nett med dataene, ifølge notatene?", quiz_5_4)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 6. Telle parametre

    Parametrene i et nett er alle **vektene** og alle **biasene**. Det er dem treningen justerer. Å telle dem er et typisk regnestykke, og oppskriften er enkel:

    > Et **Dense**-lag (fully connected) som går fra $n$ noder til $m$ noder har $n\cdot m$ vekter (én per kobling) og $m$ bias (én per ny node): $\;n\cdot m+m$ parametre.

    Tenk på det som ledninger: hver av de $n$ nodene til venstre har én ledning til hver av de $m$ nodene til høyre, altså $n\cdot m$ ledninger. Hver ledning har en vekt. I tillegg har hver av de $m$ nye nodene sin egen bias. Input-laget har **ingen** parametre; det bare sender dataene inn.

    **Eksempler fra notatene og prosjektene:**

    | Nett | Regnestykke | Parametre |
    |---|---|---|
    | `Input(3)` + `Dense(6)` (notatene s. 41) | $3\cdot6+6$ | $24$ |
    | Perceptron, 2 features og 3 klasser (s. 35) | $2\cdot3=6$ vekter, $3$ bias | $9$ |
    | Keras-nettet $3\to6\to7\to2$ (s. 40) | $24+(6\cdot7+7)+(7\cdot2+2)=24+49+16$ | $89$ |
    | XOR-nettet i figur 3: $2\to2\to1$ | $(2\cdot2+2)+(2\cdot1+1)=6+3$ | $9$ |
    | Prosjekt 3, klassifikator $2\to10\to1$ | $(2\cdot10+10)+(10\cdot1+1)=30+11$ | $41$ |
    | Prosjekt 3, regressor $2\to24\to1$, ensemble av 8 | $8\cdot\bigl((2\cdot24+24)+(24+1)\bigr)=8\cdot97$ | $776$ |

    **Vanlige feil:** å glemme biasene (da får du bare $n\cdot m$), å telle input-laget som et eget lag med parametre, eller å gange alle lagstørrelsene sammen. Gå alltid **lag for lag** og legg sammen til slutt.

    I Keras viser `model.summary()` antall parametre per lag. I sklearn ser du formen på vektene med `perceptron.coef_.shape`, som er $(3,2)$ for 3 klasser og 2 features.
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
    calc_6_1 = mo.ui.number(label="Antall parametre:")
    calc_6_2 = mo.ui.number(label="Antall parametre:")
    quiz_6_3 = mc_quiz(
        {
            "6 vekter og 3 bias": r"Riktig. To input-noder koblet til tre output-noder gir $2\cdot3=6$ koblinger, og hver output-node har sin bias (notatene s. 35).",
            "6 vekter og 2 bias": r"Bias hører til nodene vi går **til**, altså de tre output-nodene. Input-nodene har ingen bias.",
            "5 vekter og 3 bias": r"Det er ikke $2+3$ koblinger, men $2\cdot3$: hver input er koblet til hver output.",
            "3 vekter og 3 bias": r"Med bare tre vekter ville hver output-node bare sett **én** feature. Fully connected betyr at alle er koblet til alle.",
        },
        correct="6 vekter og 3 bias",
    )
    return calc_6_1, calc_6_2, quiz_6_3


@app.cell(hide_code=True)
def _(calc_6_1):
    calc_block(
        r"**Spørsmål 6.1.** Et fully connected nett har arkitekturen $4\to5\to3$ (4 inputs, et skjult lag med 5 noder og 3 outputs). Hvor mange parametre har det?",
        calc_6_1, 43, 0.5,
        r"""
    1. Lag 1, $4\to5$: $4\cdot5+5=25$.
    2. Lag 2, $5\to3$: $5\cdot3+3=18$.
    3. Totalt: $25+18=43$.

    Fikk du $35$? Da glemte du biasene ($20+15$). Fikk du $60$? Da ganget du $4\cdot5\cdot3$.
    """,
        hint="Regn n·m + m for hvert lag og legg sammen.",
    )
    return


@app.cell(hide_code=True)
def _(calc_6_2):
    calc_block(
        r"""**Spørsmål 6.2.** Hvor mange parametre viser `model.summary()` for denne Keras-modellen?

    ```python
    model = keras.Sequential()
    model.add(keras.Input(shape=(10,)))
    model.add(Dense(4, activation="relu"))
    model.add(Dense(2, activation="softmax"))
    ```""",
        calc_6_2, 54, 0.5,
        r"""
    1. `Input(shape=(10,))` er 10 features og har ingen parametre.
    2. `Dense(4)`: $10\cdot4+4=44$.
    3. `Dense(2)`: $4\cdot2+2=10$.
    4. Totalt: $44+10=54$.
    """,
        hint="Input-laget har ingen parametre. Start med 10 → 4.",
    )
    return


@app.cell(hide_code=True)
def _(quiz_6_3):
    quiz_block(r"**Spørsmål 6.3.** Et perceptron (uten skjulte lag) skal klassifisere data med **2 features** i **3 klasser**. Hvor mange vekter og bias har det?", quiz_6_3)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 7. Backpropagation: skylda sendes bakover

    ### 7.1 Problemet: de skjulte nodene har ingen fasit

    Vi vil trene nettet med gradient descent, akkurat som i notatbok 02: flytt hver parameter litt i den retningen som gjør tapet mindre. Da trenger vi **gradienten**, en vektor med like mange tall som nettet har parametre. Hvert tall sier hvor følsomt tapet er for den ene parameteren (notatene s. 38).

    For output-laget er det greit: vi vet hva output **skulle** vært (fasiten $y$). Men for de skjulte nodene finnes det ingen fasit. Ingen har fortalt oss hva $a^{(1)}_2$ «burde» være. Hvordan vet vi da hvilken vei vektene der skal flyttes?

    **Metafor: et bakeri med et samlebånd.** En kunde klager: kaken er for søt. Sjefen ved siste stasjon (pynten) sjekker sitt eget bidrag, og sender klagen bakover til stasjonene som leverte til ham, **i forhold til hvor mye hver av dem påvirket resultatet**. Den som tilsatte mest sukker, får mest av klagen. Slik går klagen stasjon for stasjon bakover, helt til starten. Til slutt vet **alle** stasjoner hvordan de bør justere seg. Metaforen halter litt: ingen er egentlig «skyldig», og «skyld» her er bare et tall (en derivert) som sier hvor mye tapet endrer seg når du skrur på noe.

    Det er **backpropagation** (*backpropagation*, tilbakepropagering): feilen sendes **bakover** gjennom nettet, lag for lag, og underveis finner vi gradienten for **alle** parametrene.
    """)
    return


@app.function(hide_code=True)
def backprop_figure():
    """The notes' example net 2 → 4 → 4 → 3 with ŷ = (0.1, 0.1, 0.8), y = (1, 0, 0) and the wished changes."""
    fig = Figure(figsize=(10.4, 4.6), layout="constrained")
    ax = fig.subplots()
    yhat, y = [0.1, 0.1, 0.8], [1, 0, 0]
    pos = draw_network(
        ax, [2, 4, 4, 3],
        node_text={(3, k): f"$\\hat y_{k + 1}$" for k in range(3)},
        node_fill={(3, 0): "#e8f0fb", (3, 1): "#f1f0ec", (3, 2): "#fdeee6"},
        layer_names=["lag 0: input", "lag 1: skjult", "lag 2: skjult", "lag 3: output"],
        xgap=2.5, ygap=1.0, node_size=900, fontsize=8.5,
    )
    for x0, y0 in pos[2]:
        x1, y1 = pos[3][0]
        ax.plot([x0, x1], [y0, y1], color=COLORS[0], lw=2.0, zorder=2)
    for k, ((x, yy), target, pred) in enumerate(zip(pos[3], y, yhat)):
        diff = target - pred
        arrow = "↑" if diff > 0 else "↓"
        size = "mye" if abs(diff) > 0.5 else "litt"
        col = COLORS[0] if diff > 0 else COLORS[1]
        ax.text(x + 0.5, yy, f"ŷ{k + 1} = {pred}, y{k + 1} = {target}:  {arrow} {size} ({diff:+.1f})".replace(".", ","),
                ha="left", va="center", fontsize=9, color=col)
    ax.annotate("", xy=(7.5, 3.25), xytext=(0, 3.25), arrowprops=dict(arrowstyle="-|>", color=COLORS[0], lw=2))
    ax.text(3.75, 3.4, "forward pass: data → prediksjon", ha="center", va="bottom", fontsize=9.5, color=COLORS[0])
    ax.annotate("", xy=(0, -2.75), xytext=(7.5, -2.75), arrowprops=dict(arrowstyle="-|>", color=COLORS[1], lw=2))
    ax.text(3.75, -2.9, "backpropagation: ønskede endringer sendes bakover, lag for lag", ha="center", va="top",
            fontsize=9.5, color=COLORS[1])
    ax.text(5.0, -2.25, "liste over ønskede\nendringer i lag 2", ha="center", fontsize=8, color="#52514e")
    ax.text(2.5, -2.25, "liste over ønskede\nendringer i lag 1", ha="center", fontsize=8, color="#52514e")
    ax.text(0, -1.55, "input = data:\nkan ikke endres", ha="center", fontsize=8, color=INK_MUTED)
    ax.set_xlim(-0.8, 10.6)
    ax.set_ylim(-3.5, 3.9)
    ax.set_title("Notatenes eksempel: hva vil hver output-node?")
    return fig


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 7.2 Notatenes eksempel: en liste med ønsker, lag for lag

    Notatene (s. 38–39) bruker et nett med 2 inputs, to skjulte lag med 4 noder hver, og 3 output-noder. For ett datapunkt med fasit $\mathbf y=(1,\;0,\;0)$ gir nettet $\hat{\mathbf y}=(0{,}1;\;0{,}1;\;0{,}8)$.

    **Steg 1: Hva vil hver output-node?**

    - $\hat y_1=0{,}1$, men skulle vært $1$. Den bør **øke mye**.
    - $\hat y_2=0{,}1$, og skulle vært $0$. Den bør **minke litt**.
    - $\hat y_3=0{,}8$, men skulle vært $0$. Den bør **minke mye**.

    **Steg 2: Hvordan kan vi få $\hat y_1$ til å øke?** Se på formelen for noden (likn. 100):

    $$
    \hat y_1=a^{(3)}_1=g\bigl(w^{(3)}_{11}a^{(2)}_1+w^{(3)}_{21}a^{(2)}_2+w^{(3)}_{31}a^{(2)}_3+w^{(3)}_{41}a^{(2)}_4+b\bigr).
    $$

    Vi har tre «knapper» å skru på:

    1. **Bias $b$**: øk den, så øker summen.
    2. **Vektene $w^{(3)}_{i1}$** (de blå koblingene i figur 8): styrk koblingene fra noder som er **aktive** (stor $a^{(2)}_i$). En vekt fra en node som er av ($a=0$), betyr ingenting. Notatene: *«Jo større a-ene er, jo større effekt har w-ene.»*
    3. **Aktiveringene $a^{(2)}_i$ i laget før**: gjør nodene med **positiv** vekt sterkere, og de med **negativ** vekt svakere. Notatene: *«Jo større w-ene er, jo større effekt har a-ene.»*

    Knapp 3 kan vi ikke skru på direkte. Aktiveringene i lag 2 bestemmes av vektene **i lag 2**. Vi kan bare skrive opp et **ønske**: «$a^{(2)}_1$ burde vært litt større».

    **Steg 3: Samle ønskene og gå et lag tilbake.** $\hat y_2$ og $\hat y_3$ har sine egne ønsker for lag 2, og de er ikke nødvendigvis enige med $\hat y_1$. Vi legger sammen alle ønskene til **én liste over ønskede endringer i lag 2**. Nå vet vi hvilken vei aktiveringene i lag 2 bør gå, akkurat som vi visste det for $\hat{\mathbf y}$. Da kan vi gjøre samme analyse for lag 2, og lage en liste for lag 1.

    **Steg 4: Stopp ved input-laget.** Lag 0 er dataene selv. Dem kan vi ikke endre, så der slutter vi.

    Underveis har vi funnet ut hvordan **hver eneste vekt og bias** bør endres. Det er gradienten. Til slutt: dette gjøres for **alle** treningspunktene (én epoke), og vanligvis mange epoker. Vi vil ikke at nettet alltid skal svare $(1,0,0)$, men at det skal svare riktig for hver input.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack([
        backprop_figure(),
        mo.md(r"""
    *Figur 8.* Nettet fra notatenes eksempel. Forward pass (blå pil øverst) går fra input til prediksjon. Backpropagation (oransje pil nederst) går motsatt vei: til høyre står hva hver output-node «ønsker», og ønskene samles til en liste for lag 2, så for lag 1. De blå koblingene er vektene $w^{(3)}_{i1}$ som kan få $\hat y_1$ til å øke.
    """),
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 7.3 Hva backpropagation er, og hva det ikke er

    Mer formelt (eksamen 2025, oppgave 5.4): **backpropagation beregner hvordan endringer i hver vekt påvirker tapet, ved å bruke kjerneregelen bakover gjennom nettet.** Kjerneregelen er tannhjulene fra 00, del 1.4: tapet avhenger av $\hat y$, som avhenger av lag 2, som avhenger av lag 1. For å finne hvor mye en vekt langt inne påvirker tapet, ganger vi sammen de deriverte bakover gjennom kjeden.

    Et treningssteg har fire deler. Det er lurt å kunne rekkefølgen:

    1. **Forward pass:** regn ut prediksjonen $\hat y$ fra input (del 5).
    2. **Tap:** sammenlign $\hat y$ med $y$, for eksempel med BCE eller MSE.
    3. **Backpropagation:** regn ut gradienten av tapet for alle parametrene, bakover.
    4. **Oppdatering:** gradient descent, $\theta\leftarrow\theta-\eta\,\partial L/\partial\theta$ (notatbok 02).

    Backprop **finner** gradienten. Gradient descent **bruker** den til å justere vektene. Ofte sier man bare «backprop justerer vektene for å minimere feilen», og det er svaret på eksamen 2024, oppgave 19.
    """)
    return


@app.cell(hide_code=True)
def _():
    exam_trap(r"""
    «Hva er hovedformålet med backpropagation?» Et fast feilsvar er **«å finne prediksjonen basert på input, også kjent som en forward pass»** (eksamen 2024, oppgave 19). Forward pass er steg 1; backprop er steg 3 og går **motsatt vei**. Andre feilsvar: å legge til flere lag, å initialisere vektene tilfeldig, å søke tilfeldig etter vekter, å gi alle nevroner samme output eller å fjerne skjulte lag. Ingen av dem har med gradienter å gjøre.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.accordion({
        "For de nysgjerrige: backpropagation med tall i en kjede av to noder": mo.md(r"""
    Dette kreves ikke på eksamen, men det viser at «ønskene» bare er deriverte. Nettet er en kjede: $x\to h\to\hat y$.

    - Skjult node: $h=\text{ReLU}(w_1x)$. Output (regresjon, ingen aktivering): $\hat y=w_2h$. Tap: $L=\tfrac12(\hat y-y)^2$.
    - Tall: $x=1$, $w_1=1$, $w_2=2$, fasit $y=1$.

    **Forward:** $h=\text{ReLU}(1)=1$, $\;\hat y=2\cdot1=2$, $\;L=\tfrac12(2-1)^2=0{,}5$.

    **Backward** (kjerneregelen, ett tannhjul av gangen):

    1. $\dfrac{\partial L}{\partial\hat y}=\hat y-y=1$. Output er for høy.
    2. $\dfrac{\partial L}{\partial w_2}=\dfrac{\partial L}{\partial\hat y}\cdot h=1\cdot1=1$. *Jo større $a$ ($=h$), jo større effekt har $w$.*
    3. $\dfrac{\partial L}{\partial h}=\dfrac{\partial L}{\partial\hat y}\cdot w_2=1\cdot2=2$. *Jo større $w$, jo større effekt har $a$.* Dette er «ønsket» for den skjulte noden.
    4. $\dfrac{\partial L}{\partial w_1}=\dfrac{\partial L}{\partial h}\cdot\text{ReLU}'(w_1x)\cdot x=2\cdot1\cdot1=2$.

    **Oppdatering** med $\eta=0{,}1$: $w_2=2-0{,}1\cdot1=1{,}9$ og $w_1=1-0{,}1\cdot2=0{,}8$.

    **Sjekk:** ny forward gir $h=0{,}8$, $\hat y=1{,}9\cdot0{,}8=1{,}52$ og $L=\tfrac12\cdot0{,}52^2\approx0{,}135$. Tapet gikk ned fra $0{,}5$. Funksjonen `mlp_gradients` i notatboken gjør det samme for et helt lag om gangen.
    """)
    })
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
            "Forward pass → tap → backpropagation → oppdatering av vektene": r"Riktig. Først en prediksjon, så hvor feil den er, så gradienten (bakover), og til slutt et gradient descent-steg.",
            "Backpropagation → forward pass → tap → oppdatering av vektene": r"Backprop trenger feilen, og feilen trenger en prediksjon. Forward pass må komme først.",
            "Forward pass → oppdatering av vektene → tap → backpropagation": r"Vi kan ikke oppdatere før vi vet hvilken vei. Det er backprop som gir retningen (gradienten).",
            "Tap → backpropagation → forward pass → oppdatering av vektene": r"Tapet sammenligner $\hat y$ med $y$, og $\hat y$ kommer fra forward pass. Den må komme først.",
        },
        correct="Forward pass → tap → backpropagation → oppdatering av vektene",
    )
    quiz_7_2 = mc_quiz(
        {
            "ŷ₁ bør øke mye, ŷ₂ bør minke litt og ŷ₃ bør minke mye": r"Riktig. Avvikene er $1-0{,}1=0{,}9$, $0-0{,}1=-0{,}1$ og $0-0{,}8=-0{,}8$.",
            "ŷ₃ bør øke, fordi den er størst": r"Størst prediksjon betyr ikke riktig. Fasit for klasse 3 er $0$, så $\hat y_3$ bør **ned**.",
            "Bare ŷ₁ betyr noe, fordi y₁ = 1": r"Alle tre outputene har ønsker. Notatene sier at ønskene fra $\hat y_1$, $\hat y_2$ og $\hat y_3$ samles i en liste.",
            "ŷ₂ bør øke, fordi den er like liten som ŷ₁": r"Fasit for klasse 2 er $0$. $\hat y_2=0{,}1$ er nesten riktig og bør minke litt.",
        },
        correct="ŷ₁ bør øke mye, ŷ₂ bør minke litt og ŷ₃ bør minke mye",
    )
    quiz_7_3 = mc_quiz(
        {
            "Fordi aktiveringene i input-laget er selve dataene, og dem kan vi ikke endre": r"Riktig (notatene s. 39). Vi kan endre vekter og bias, ikke datapunktene.",
            "Fordi gradienten alltid er null i input-laget": r"Gradienten for **vektene** i første lag er vanligvis ikke null. Grunnen er at input-verdiene er data, ikke parametre.",
            "Fordi input-laget har flest parametre": r"Input-laget har **ingen** parametre. Det sender bare dataene inn.",
            "Fordi backpropagation bare oppdaterer output-laget": r"Hele poenget er å finne gradienten for **alle** lagene, også de skjulte.",
        },
        correct="Fordi aktiveringene i input-laget er selve dataene, og dem kan vi ikke endre",
    )
    return quiz_7_1, quiz_7_2, quiz_7_3


@app.cell(hide_code=True)
def _(quiz_7_1):
    quiz_block(r"**Spørsmål 7.1.** I hvilken rekkefølge skjer delene i ett treningssteg for et nevralt nett?", quiz_7_1)
    return


@app.cell(hide_code=True)
def _(quiz_7_2):
    quiz_block(r"**Spørsmål 7.2.** I notatenes eksempel er $\hat{\mathbf y}=(0{,}1;\;0{,}1;\;0{,}8)$ og $\mathbf y=(1,\;0,\;0)$. Hva er de ønskede endringene i output-laget?", quiz_7_2)
    return


@app.cell(hide_code=True)
def _(quiz_7_3):
    quiz_block(r"**Spørsmål 7.3.** Hvorfor lager backpropagation ingen liste over ønskede endringer for input-laget (lag 0)?", quiz_7_3)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 8. Trening: full-batch, SGD og mini-batch

    ### 8.1 Spør alle, spør én, eller spør noen

    Gradient descent er å gå ned et fjell ett skritt om gangen, i den retningen det heller mest nedover (notatene s. 39, og notatbok 02, del 5). Men **hvor mange datapunkter** skal vi se på før hvert skritt? Tenk på en meningsmåling før et valg:

    - **Spør hele befolkningen** før hver beslutning: svaret er nøyaktig, men det tar lang tid. Det er **full-batch gradient descent**.
    - **Spør én tilfeldig person**: superraskt, men svaret kan være langt unna gjennomsnittet. Det er **stokastisk gradient descent (SGD)** med ett punkt.
    - **Spør et lite, tilfeldig utvalg** på for eksempel 32 personer: ganske nøyaktig og ganske raskt. Det er **mini-batch SGD**.

    | Variant | Gradienten regnes fra … | Oppdateringer per epoke | Egenskaper |
    |---|---|---|---|
    | Gradient descent (full-batch) | **alle** $N$ treningspunkter (gjennomsnittet) | $1$ | Nøyaktig gradient, færre iterasjoner totalt, men hver iterasjon er dyr. |
    | SGD (ett punkt) | **ett** tilfeldig punkt | $N$ | Hver iterasjon er rask, men gradienten er **støyete**, så det trengs mange flere. |
    | Mini-batch SGD | en tilfeldig **mini-batch** på $B$ punkter | $N/B$ | Mindre støy enn SGD, mye billigere enn full-batch. Det dyplæringsfolk mener med «SGD». |

    *Stokastisk* betyr tilfeldig. Gradienten fra et tilfeldig utvalg er ikke perfekt, men den peker **i snitt** riktig vei, og notatene sier at det holder: tar vi skritt som er nesten optimale, kommer vi likevel frem.

    ### 8.2 Batch size, iterasjon og epoke

    Tre ord du må holde fra hverandre:

    - **Batch size** $B$ (*batch size*): **antall treningspunkter som brukes per iterasjon** (per oppdatering av vektene). Det er en **hyperparameter**, ofte en toerpotens som 32, 64 eller 128.
    - **Iterasjon** (*iteration*, også kalt *steg*): én oppdatering av vektene.
    - **Epoke** (*epoch*): **én hel runde gjennom alle treningspunktene**, slik at hvert punkt har bidratt til gradienten én gang.

    Antall oppdateringer per epoke er derfor $N/B$, og regnestykket kommer på eksamen:

    $$
    \text{iterasjoner per epoke}=\frac{N}{B}.\qquad \text{Eksempel (eksamen 2024, oppgave 14): }\frac{10\,000}{500}=20 .
    $$

    Full-batch er det samme med $B=N$ (gir $1$), og SGD med ett punkt er $B=1$ (gir $N$). Går ikke divisjonen opp, blir siste batch litt mindre, og vi runder **opp**: $N=1000$ og $B=64$ gir $15{,}6$, altså $16$ iterasjoner.

    **Tenk over (notatene s. 40):** bør en støyete gradient ha høy eller lav læringsrate? Lav er tryggere. Med en støyete retning bør du ta kortere skritt, ellers hopper du rundt. Mindre batch gir mer støy, så små batcher passer ofte med en litt lavere læringsrate.
    """)
    return


@app.cell(hide_code=True)
def _():
    exam_trap(r"""
    «Hva angir batch size?» Svaret er **antall treningspunkter som brukes per iterasjon** (eksamen 2024, oppgave 13). Feilsvarene bytter om på begrepene: «antall ganger modellen oppdateres per epoke» er $N/B$, ikke $B$. «Antall ganger modellen trenes på hele datasettet» er antall **epoker**. «Antall features» har ingenting med batch å gjøre.
    """)
    return


@app.function(hide_code=True)
def batch_data():
    """64 points for a 2-parameter toy problem: y = 2x + 1 + noise. Used to compare GD, SGD and mini-batch."""
    rng = np.random.default_rng(0)
    x = rng.uniform(-1, 1, 64)
    return x, 2 * x + 1 + 0.3 * rng.standard_normal(64)


@app.function(hide_code=True)
def batch_loss(w, b):
    """Full-data loss ½·mean((w·x + b − y)²), vectorised over arrays of w and b."""
    x, y = batch_data()
    w = np.asarray(w, dtype=float)[..., None]
    b = np.asarray(b, dtype=float)[..., None]
    return 0.5 * np.mean((w * x + b - y) ** 2, axis=-1)


@app.function(hide_code=True)
def batch_path(batch_size, epochs, eta=0.3, seed=1, start=(-1.5, -1.5)):
    """(Mini-batch) gradient descent on batch_data. Returns w, b, epoch position and full loss after every update."""
    x, y = batch_data()
    n = len(x)
    rng = np.random.default_rng(seed)
    w, b = start
    ws, bs, ts = [w], [b], [0.0]
    n_updates = int(np.ceil(n / batch_size))
    for e in range(epochs):
        order = rng.permutation(n)
        for k, s in enumerate(range(0, n, batch_size)):
            idx = order[s:s + batch_size]
            r = w * x[idx] + b - y[idx]
            w, b = w - eta * np.mean(r * x[idx]), b - eta * np.mean(r)
            ws.append(w)
            bs.append(b)
            ts.append(e + (k + 1) / n_updates)
    ws, bs = np.array(ws), np.array(bs)
    return ws, bs, np.array(ts), batch_loss(ws, bs)


@app.function(hide_code=True)
def batch_figure(mini_size, epochs):
    """Left: loss contours over (w, b) with the paths of full-batch GD, SGD (B = 1) and mini-batch.
    Right: full-data loss after every update, against epochs."""
    runs = [("Full-batch GD (B = 64)", 64, COLORS[0]), ("SGD (B = 1)", 1, COLORS[1]),
            (f"Mini-batch (B = {mini_size})", mini_size, COLORS[2])]
    fig = Figure(figsize=(10.4, 4.4), layout="constrained")
    ax, ax2 = fig.subplots(1, 2, width_ratios=[1.1, 1])
    gw, gb = np.linspace(-2, 3.5, 121), np.linspace(-2, 2.5, 101)
    W, B = np.meshgrid(gw, gb)
    Z = batch_loss(W, B)
    levels = np.quantile(Z, np.linspace(0, 1, 16) ** 2)
    ax.contourf(W, B, Z, levels=levels, cmap="Blues", alpha=0.55)
    ax.contour(W, B, Z, levels=levels, colors="#c3c2b7", linewidths=0.6)
    best = np.unravel_index(np.argmin(Z), Z.shape)
    ax.plot([W[best]], [B[best]], "*", color="#0b0b0b", ms=13, zorder=7, label="minimum")
    for label, bsz, col in runs:
        ws, bs, ts, losses = batch_path(bsz, epochs)
        lw = 1.0 if bsz == 1 else 1.6
        ax.plot(ws, bs, "-", color=col, lw=lw, alpha=0.9, zorder=4)
        if bsz != 1:
            ax.plot(ws, bs, "o", color=col, ms=3.5, zorder=5)
        ax.plot([ws[-1]], [bs[-1]], "s", color=col, ms=7, zorder=6)
        n_upd = len(ws) - 1
        ax2.plot(ts, losses, "-", color=col, lw=lw, label=f"{label}: {n_upd} oppdateringer")
        if bsz != 1:
            ax2.plot(ts, losses, "o", color=col, ms=3)
    ax.plot([-1.5], [-1.5], "o", color="#52514e", ms=8, zorder=7, label="start")
    ax.set_xlabel("w")
    ax.set_ylabel("b")
    ax.set_title(f"Banene etter {epochs} epoke{'r' if epochs > 1 else ''}")
    ax.legend(loc="lower right", fontsize=8)
    ax2.set_xlabel("epoke")
    ax2.set_ylabel("tap på alle dataene")
    ax2.set_xlim(0, epochs)
    ax2.set_ylim(0, float(batch_loss(-1.5, -1.5)) * 1.05)
    ax2.set_title("Tapet etter hver oppdatering")
    ax2.legend(loc="upper right", fontsize=8)
    return fig


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 8.3 Se forskjellen

    Her trener vi en liten modell $\hat y=wx+b$ med bare to parametre, slik at vi kan tegne hele tapslandskapet som et kart (som figur 4 i notatbok 02). Dataene har $N=64$ punkter. Alle tre variantene får **like mange epoker** og samme læringsrate $\eta=0{,}3$, så alle har sett hvert datapunkt like mange ganger.
    """)
    return


@app.cell(hide_code=True)
def _():
    bp_epochs = mo.ui.slider(1, 10, step=1, value=2, label="**Antall epoker**", show_value=True)
    bp_batch = mo.ui.dropdown(options={"4": 4, "8": 8, "16": 16, "32": 32}, value="8", label="**Mini-batch size** $B$")
    return bp_batch, bp_epochs


@app.cell(hide_code=True)
def _(bp_batch, bp_epochs):
    _B, _E = bp_batch.value, bp_epochs.value
    _table = mo.md(rf"""
    | Variant | Oppdateringer per epoke | Totalt etter {_E} epoke{'r' if _E > 1 else ''} |
    |---|---|---|
    | Full-batch GD | $64/64=1$ | ${_E}$ |
    | SGD | $64/1=64$ | ${64 * _E}$ |
    | Mini-batch | $64/{_B}={64 // _B}$ | ${(64 // _B) * _E}$ |
    """)
    mo.vstack([
        mo.hstack([mo.vstack([bp_epochs, bp_batch]), _table], justify="start", gap=3, align="center"),
        batch_figure(_B, _E),
        mo.md(r"""
    *Figur 9.* Venstre: tapslandskapet sett ovenfra (lyst = lavt tap) med banen til hver variant fra samme start. Høyre: tapet på **alle** dataene etter hver oppdatering, plassert langs epoke-aksen. **Se etter:** (1) Etter 1 epoke har full-batch (blå) tatt **ett** skritt, mens SGD (oransje) har tatt 64. (2) SGD-banen er hakkete fordi hvert skritt bare ser ett punkt, og den blir aldri helt rolig nær minimum. (3) Mini-batch (grønn) er et kompromiss: få, ganske rette skritt. Endre $B$ og se at større $B$ gir færre og roligere skritt. (4) Sett 10 epoker: SGD og mini-batch er fremme, mens full-batch (bare 10 skritt) fortsatt er på vei. Til gjengjeld er hvert full-batch-skritt nøyaktig, og banen er helt jevn. Med tusenvis av datapunkter er det dyrt å regne hvert slikt skritt, og derfor bruker man mini-batch i praksis.
    """),
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 8.4 Et lite nett trent i numpy, som i prosjekt 3

    Nå trener vi et ekte nevralt nett: $2\to10\,(\text{ReLU})\to1\,(\text{sigmoid})$ med BCE-tap, på de XOR-aktige dataene fra figur 7 (400 treningspunkter og 200 valideringspunkter). Nettet har $41$ parametre, som klassifikatoren din i prosjekt 3. Vi trener det to ganger i $60$ epoker med samme læringsrate: én gang med **full batch** og én gang med **mini-batch** $B=32$.

    Koden ligger i funksjonene `mlp_forward`, `mlp_gradients` (backpropagation, kjerneregelen lag for lag) og `train_mlp` lenger opp (del 5.6). Trykk på dem for å se koden om du er nysgjerrig.
    """)
    return


@app.function(hide_code=True)
def mlp_training_figure(xor_runs):
    """Train and validation loss (a) and validation accuracy (b) per epoch for full-batch vs mini-batch training."""
    fig = Figure(figsize=(10.4, 3.8), layout="constrained")
    ax, ax2 = fig.subplots(1, 2)
    for key, label, col in [("full", "Full batch", COLORS[0]), ("mini", "Mini-batch, B = 32", COLORS[2])]:
        _params, hist = xor_runs[key]
        ep = np.arange(1, len(hist["train"]) + 1)
        ax.plot(ep, hist["train"], color=col, lw=1.6, label=f"{label}: trening")
        ax.plot(ep, hist["val"], color=col, lw=1.6, linestyle="--", label=f"{label}: validering")
        ax2.plot(ep, hist["val_acc"], color=col, lw=1.6,
                 label=f"{label} ({hist['updates']} oppdateringer): {hist['val_acc'][-1]:.0%}".replace("%", " %"))
    ax.set_xlabel("epoke")
    ax.set_ylabel("BCE-tap")
    ax.set_title("(a) Tap per epoke")
    ax.legend(fontsize=8)
    ax2.set_xlabel("epoke")
    ax2.set_ylabel("accuracy på valideringsdata")
    ax2.set_ylim(0.4, 1.0)
    ax2.set_title("(b) Validerings-accuracy per epoke")
    ax2.legend(fontsize=8, loc="lower right")
    return fig


@app.cell(hide_code=True)
def _(xor_runs):
    mo.vstack([
        mlp_training_figure(xor_runs),
        mo.md(r"""
    *Figur 10.* Samme nett, samme data, samme antall epoker. **(a)** Heltrukket = treningstap, stiplet = valideringstap. Mini-batch (grønn) faller mye raskere per epoke, fordi den gjør $400/32\to13$ oppdateringer per epoke mot én for full batch. **(b)** Mini-batch kommer opp mot taket (som er rundt $90\,\%$, siden $8\,\%$ av fasitene er støy) etter få epoker, mens full batch blir stående rundt $80\,\%$ og tapet bare synker sakte. Trenings- og valideringstapet følger hverandre tett, så her er det ingen overtilpasning ennå.
    """),
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    **Fra prosjekt 3.** Du så det samme: **mini-batch hjalp mest**, og full batch ga bare $82{,}9\,\%$ mot $91{,}2\,\%$. Du brukte **Adam**, en variant av gradient descent som selv tilpasser steglengden for hver parameter, og den var mest stabil. (Notatene bruker vanlig SGD; Adam er ikke pensum utover navnet.) Og du fant at bare **4 skjulte noder var for lite** ($83{,}9\,\%$): da har nettet for få nye features å jobbe med, og det blir **undertilpasset** (notatbok 04).
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 8.5 Det samme i Keras

    Kurset anbefaler **Keras** (med TensorFlow). Du trenger ikke kjøre koden, men du må kunne **lese** den. Slik bygger notatene (s. 40–41) et nett med to skjulte lag på 6 og 7 noder og et output-lag med 2 noder:

    ```python
    import keras
    from keras.layers import Dense

    model = keras.Sequential()
    model.add(keras.Input(shape=(3,)))                          # 3 features inn
    model.add(Dense(6, activation="relu", name="layer1"))     # 3·6 + 6 = 24 parametre
    model.add(Dense(7, activation="relu", name="layer2"))     # 6·7 + 7 = 49
    model.add(Dense(2, activation="softmax", name="output"))  # 7·2 + 2 = 16
    model.summary()                                           # totalt 89 parametre
    ```

    - **`Sequential`**: lagene kommer i en rekke, og dataene flyter fra det første til det siste.
    - **`Dense(m, activation=...)`**: et fully connected lag med $m$ noder. «Dense» betyr tett: alle er koblet til alle.
    - **`keras.Input(shape=(3,))`**: forteller modellen at det kommer 3 features. Uten den (og før modellen er kjørt på data) vet ikke Keras hvor mange vekter det første laget skal ha, så `model.weights` er en tom liste. Output-formen er alltid antall noder i **siste** lag: kjører du modellen på en tensor med form $(10,3)$, får du $(10,2)$ tilbake.

    Så **kompilerer** vi (velger optimizer, tapsfunksjon og metrikker), **trener**, **predikerer** og **evaluerer**:

    ```python
    model.compile(optimizer=keras.optimizers.SGD(learning_rate=0.01),
                  loss="sparse_categorical_crossentropy",   # passer til softmax med klasse-nummer som target
                  metrics=["accuracy"])

    history = model.fit(x_train, y_train, batch_size=64, epochs=10,
                        validation_data=(x_val, y_val))

    y_pred = model.predict(x_test)               # inferens: prediksjoner for nye data
    test_loss, test_acc = model.evaluate(x_test, y_test)
    model.save("modell.keras")                   # og keras.models.load_model("modell.keras") neste dag
    ```

    Les `fit` slik: hvert steg bruker **64** treningspunkter (batch size), modellen går gjennom alle treningsdataene **10** ganger (epoker), og den regner ut tap på **valideringsdataene** etter hver epoke. Valideringsdataene brukes **ikke** til å oppdatere vektene. Tapsfunksjonen må passe til oppgaven: `"binary_crossentropy"` med én sigmoid-node, `"categorical_crossentropy"` (eller `sparse_…`) med softmax, og `"mse"` for regresjon.

    Treningskurvene ligger i `history`:

    ```python
    train_losses = history.history["loss"]
    val_losses = history.history["val_loss"]
    epochs = np.arange(1, len(train_losses) + 1)
    plt.plot(epochs, train_losses, label="Train loss")
    plt.plot(epochs, val_losses, label="Validation loss")
    ```

    *Små skrivefeil i notatenes kode:* `from tensorflow.keras.models import Sequential()` skal være uten parenteser, `operimizer` skal være `optimizer`, og i plottekoden står `epohcs` og `len(losses)` der det skal være `epochs` og `len(train_losses)`. Versjonene over er rettet.

    ### 8.6 Early stopping

    Du kjenner ideen fra notatbok 04, del 7.3: **stopp når valideringstapet ikke har blitt bedre på en stund**, fordi treningstap som fortsetter å synke mens valideringstapet stiger, er tegn på overtilpasning. Hvor lenge vi venter, heter **patience** (tålmodighet). I Keras:

    ```python
    early_stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=5,
                                               restore_best_weights=True)
    history = model.fit(x_train, y_train, batch_size=64, epochs=200,
                        validation_data=(x_val, y_val), callbacks=[early_stop])
    ```

    `monitor="val_loss"` sier hva vi følger med på, `patience=5` betyr «stopp etter 5 epoker uten forbedring», og `restore_best_weights=True` tar oss tilbake til vektene fra den beste epoken. Vi følger med på **valideringstapet**, ikke treningstapet: treningstapet synker nesten alltid, også når modellen overtilpasser.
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
    calc_8_1 = mo.ui.number(label="Oppdateringer per epoke:")
    calc_8_2 = mo.ui.number(label="Oppdateringer per epoke:")
    calc_8_3 = mo.ui.number(label="Oppdateringer totalt:")
    quiz_8_4 = mc_quiz(
        {
            "val_loss, fordi tap på data modellen ikke trenes på avslører overtilpasning": r"Riktig. Når valideringstapet slutter å synke, lærer modellen ikke lenger noe som gjelder nye data.",
            "loss, fordi det er tapet modellen faktisk minimerer": r"Treningstapet fortsetter å synke selv når modellen overtilpasser. Det ville aldri stoppet treningen i tide.",
            "epochs, fordi vi vil stoppe etter et fast antall epoker": r"Antall epoker er det vi vil **finne** med early stopping. Det er ikke noe vi kan følge med på.",
            "test_loss, fordi testdata er det beste målet": r"Testdata skal være urørt til helt til slutt (notatbok 04, del 7.1). Bruker du dem til å velge når du stopper, er de ikke lenger en ærlig test.",
        },
        correct="val_loss, fordi tap på data modellen ikke trenes på avslører overtilpasning",
    )
    quiz_8_5 = mc_quiz(
        {
            "SGD med ett datapunkt per oppdatering": r"Riktig. Gradienten fra ett punkt kan peke ganske langt unna den sanne retningen. Den er riktig i **snitt** (unbiased), men støyete.",
            "Full-batch gradient descent": r"Full-batch bruker alle punktene, så gradienten er den **nøyaktige** gradienten for treningstapet. Ingen støy.",
            "Mini-batch med B = 128": r"Et gjennomsnitt over 128 punkter er mye mindre støyete enn ett punkt.",
            "Alle er like støyete, det er bare farten som er forskjellig": r"Nei. Jo færre punkter gradienten regnes fra, jo mer varierer den fra steg til steg. Se figur 9.",
        },
        correct="SGD med ett datapunkt per oppdatering",
    )
    return calc_8_1, calc_8_2, calc_8_3, quiz_8_4, quiz_8_5


@app.cell(hide_code=True)
def _(calc_8_1):
    calc_block(
        r"**Spørsmål 8.1.** Treningsdataene har $N=1200$ punkter. Hvor mange ganger oppdateres vektene i løpet av **én epoke** med SGD (ett punkt per oppdatering)?",
        calc_8_1, 1200, 0.5,
        r"""
    SGD bruker ett punkt per oppdatering, så $B=1$ og $N/B=1200/1=1200$. Med full-batch hadde svaret vært $1$.
    """,
        hint="Med SGD er batch size 1.",
    )
    return


@app.cell(hide_code=True)
def _(calc_8_2):
    calc_block(
        r"**Spørsmål 8.2.** Treningsdataene har $N=2048$ punkter, og du bruker mini-batch med batch size $B=64$. Hvor mange iterasjoner er det per epoke?",
        calc_8_2, 32, 0.5,
        r"""
    $N/B=2048/64=32$. Fikk du $64$? Det er batch size, ikke antall iterasjoner.
    """,
        hint="Iterasjoner per epoke = N / B.",
    )
    return


@app.cell(hide_code=True)
def _(calc_8_3):
    calc_block(
        r"""**Spørsmål 8.3.** `x_train` har $6400$ rader. Hvor mange ganger oppdateres vektene **totalt** når du kjører

    ```python
    model.fit(x_train, y_train, batch_size=64, epochs=10)
    ```""",
        calc_8_3, 1000, 0.5,
        r"""
    1. Per epoke: $6400/64=100$ oppdateringer.
    2. Totalt: $100\cdot10=1000$.

    Fikk du $100$? Det er bare én epoke. Fikk du $640$? Da delte du $6400$ på $10$ epoker i stedet for på batch size.
    """,
        hint="Først oppdateringer per epoke (N/B), så gang med antall epoker.",
    )
    return


@app.cell(hide_code=True)
def _(quiz_8_4):
    quiz_block(r"**Spørsmål 8.4.** Du bruker `EarlyStopping` i Keras. Hva bør `monitor` være, og hvorfor?", quiz_8_4)
    return


@app.cell(hide_code=True)
def _(quiz_8_5):
    quiz_block(r"**Spørsmål 8.5.** Hvilken variant gir den **mest støyete** gradienten i hvert steg?", quiz_8_5)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Eksamenstrening

    Her er **alle** eksamensspørsmålene om nevrale nett fra 2024 og 2025, med de ekte svaralternativene, og nye spørsmål i samme stil. Svar som på eksamen: les alle alternativene før du velger.

    **Strategitips** (Emnekart §17): I 2025 ga riktig svar $+2{,}5$ og feil svar $-0{,}83$. Blind gjetting lønner seg da ikke i snitt, men kan du stryke ett alternativ med sikkerhet, lønner det seg å svare. På dette temaet er det nesten alltid mulig: feilsvarene blander sammen forward pass og backprop, batch size og epoke, eller Heaviside og sigmoid.
    """)
    return


@app.cell(hide_code=True)
def _():
    exam_1 = mc_quiz(
        {
            "Antall ganger modellen oppdateres per epoke": r"Det er $N/B$, antall **iterasjoner** per epoke. Det avhenger av batch size, men er ikke det samme.",
            "Antall ganger modellen trenes på hele datasettet": r"Det er antall **epoker**.",
            "Antall treningsdatapunkter som brukes per iterasjon av treningen": r"Riktig. Batch size $B$ er hvor mange punkter gradienten regnes fra i hvert steg (notatene s. 40).",
            "Antall egenskaper (features) som brukes i treningen": r"Antall features bestemmer størrelsen på input-laget, ikke batch size.",
        },
        correct="Antall treningsdatapunkter som brukes per iterasjon av treningen",
    )
    exam_2 = mc_quiz(
        {
            "20": r"Riktig. $N/B=10\,000/500=20$ iterasjoner per epoke.",
            "50": r"$50$ ville vært riktig med batch size $200$. Del $10\,000$ på $500$.",
            "100": r"$100$ ville vært riktig med batch size $100$. Her er batch size $500$.",
            "5": r"Du har kanskje delt $500$ på $100$. Iterasjoner per epoke er $N/B$, antall datapunkter delt på batch size.",
        },
        correct="20",
    )
    exam_3 = mc_quiz(
        {
            "Å justere vektene i nettverket for å minimere feilen mellom predikert og faktisk verdi.": r"Riktig. Backprop finner gradienten av tapet for alle vektene, og den brukes til å justere vektene slik at feilen blir mindre.",
            "Å finne prediksjonen basert på input data i et nevralt nettverk, også kjent som en forward pass.": r"Dette er den klassiske fellen. Forward pass går **fremover** og gir prediksjonen. Backprop går **bakover** og gir gradienten.",
            "Å legge til flere lag i nettverket for å forbedre nøyaktigheten.": r"Arkitekturen (antall lag) velger du selv før trening. Backprop endrer ikke arkitekturen.",
            "Å initialisere vektene i nettverket tilfeldig.": r"Tilfeldig initialisering skjer én gang, før treningen. Backprop brukes i hvert treningssteg etterpå.",
        },
        correct="Å justere vektene i nettverket for å minimere feilen mellom predikert og faktisk verdi.",
    )
    exam_4 = mc_quiz(
        {
            "Den returnerer negative verdier for noen input": r"Heaviside returnerer bare $0$ eller $1$, aldri negative verdier.",
            "Den er avhengig av antall input-features": r"$H$ tar inn ett tall $z$, uansett hvor mange features som ble summert.",
            "Den er ikke deriverbar overalt, og har samtidig derivert null nesten overalt": r"Riktig. Den deriverte er $0$ på begge sider av hoppet og ikke definert i $z=0$, så gradienten gir ingen retning (figur 5a).",
            "Den produserer output-verdier utenfor intervallet [0,1]": r"Output er $0$ eller $1$, altså innenfor $[0,1]$.",
        },
        correct="Den er ikke deriverbar overalt, og har samtidig derivert null nesten overalt",
    )
    exam_5 = mc_quiz(
        {
            "Fordi et perceptron kun kan lære problemer med mer enn to features": r"Et perceptron lærer fint AND og OR med to features. Antall features er ikke problemet.",
            "Fordi XOR-mønsteret ikke er lineært separerbart": r"Riktig. Et perceptron trekker én rett linje, og ingen rett linje skiller $\{(0,1),(1,0)\}$ fra $\{(0,0),(1,1)\}$ (del 3.3).",
            "Fordi perceptroner krever kontinuerlige labels, ikke binære labels": r"Det er motsatt: perceptronet gir binær output og passer nettopp til binære labels.",
            "Fordi perceptronens bias må være null for binære input": r"Bias kan være hva som helst. NOT, AND og OR bruker bias $0{,}5$, $-1{,}5$ og $-0{,}5$.",
        },
        correct="Fordi XOR-mønsteret ikke er lineært separerbart",
    )
    exam_6 = mc_quiz(
        {
            "Modellen støtter ikke lenger binær klassifikasjon": r"Jo da. Sigmoid gir en sannsynlighet, og med terskel $0{,}5$ blir det en klasse. Det er logistisk regresjon.",
            "Nevronet blir deriverbart og kan trenes med gradient descent": r"Riktig. $\sigma'(z)=\sigma(z)(1-\sigma(z))$ finnes overalt, så gradienten kan regnes ut.",
            "Nevronet blir lineært både i parametrene og inputene": r"Sigmoid er en krum S-kurve. Nevronet er ikke lineært.",
            "Nevronet gir alltid enten 0 eller 1 som output": r"Det er Heaviside. Sigmoid gir alle verdier mellom $0$ og $1$.",
        },
        correct="Nevronet blir deriverbart og kan trenes med gradient descent",
    )
    exam_7 = mc_quiz(
        {
            "Å beregne hvordan endringer i hver vekt påvirker loss ved å bruke kjerneregelen bakover gjennom nettverket": r"Riktig. Det er nøyaktig definisjonen: gradienten av tapet for alle vektene, via kjerneregelen, bakover.",
            "Å søke tilfeldig etter vektverdier til modellen presterer godt": r"Tilfeldig søk bruker ingen gradient. Backprop regner ut retningen systematisk.",
            "Å sikre at alle nevroner aktiveres med samme output-verdi": r"Da ville alle nevronene vært like, og nettet ubrukelig. Backprop gir hver vekt sin egen gradient.",
            "Å fjerne skjulte lag som ikke forbedrer treningsnøyaktigheten": r"Backprop endrer ikke arkitekturen, bare finner gradienten for parametrene som finnes.",
        },
        correct="Å beregne hvordan endringer i hver vekt påvirker loss ved å bruke kjerneregelen bakover gjennom nettverket",
    )
    return exam_1, exam_2, exam_3, exam_4, exam_5, exam_6, exam_7


@app.cell(hide_code=True)
def _(exam_1):
    quiz_block(r"**E1.** *(Eksamen 2024, oppgave 13)* Hva angir batch size?", exam_1)
    return


@app.cell(hide_code=True)
def _(exam_2):
    quiz_block(r"**E2.** *(Eksamen 2024, oppgave 14)* Hvis du har et treningsdatasett bestående av $10\,000$ datapunkter og bruker en batch size på $500$, hvor mange iterasjoner vil det være i én epoke?", exam_2)
    return


@app.cell(hide_code=True)
def _(exam_3):
    quiz_block(r"**E3.** *(Eksamen 2024, oppgave 19)* Hva er hovedformålet med backpropagation i et nevralt nettverk?", exam_3)
    return


@app.cell(hide_code=True)
def _(exam_4):
    quiz_block(r"**E4.** *(Eksamen 2025, oppgave 5.1)* Et perceptron regner ut en vektet sum av inputene sine og bruker deretter Heaviside step-funksjonen. Hvilken egenskap ved Heaviside-funksjonen gjør den uegnet for gradientbasert optimalisering?", exam_4)
    return


@app.cell(hide_code=True)
def _(exam_5):
    quiz_block(r"""**E5.** *(Eksamen 2025, oppgave 5.2)* Se på følgende datasett med to binære input-features og en binær output:

    | $x_1$ | $x_2$ | $y$ |
    |---|---|---|
    | 0 | 0 | 0 |
    | 0 | 1 | 1 |
    | 1 | 0 | 1 |
    | 1 | 1 | 0 |

    Hvorfor kan ikke et enkelt perceptron lære denne sammenhengen?""", exam_5)
    return


@app.cell(hide_code=True)
def _(exam_6):
    quiz_block(r"**E6.** *(Eksamen 2025, oppgave 5.3)* Å erstatte Heaviside step-funksjonen med en sigmoid-aktivering i et nevron endrer modellens oppførsel. Hva er den viktigste konsekvensen av å bruke sigmoid i stedet for step-funksjonen?", exam_6)
    return


@app.cell(hide_code=True)
def _(exam_7):
    quiz_block(r"**E7.** *(Eksamen 2025, oppgave 5.4)* Under trening av et nevralt nettverk med gradient descent brukes backpropagation for å oppdatere vektene. Hva er hovedformålet med backpropagation-algoritmen?", exam_7)
    return


@app.cell(hide_code=True)
def _():
    exam_8 = mc_quiz(
        {
            "0": r"Riktig. $z=0{,}5\cdot2+(-1)\cdot1+2\cdot0{,}25+(-1)=1-1+0{,}5-1=-0{,}5<0$, så $H(z)=0$.",
            "1": r"Sjekk regnestykket: $z=-0{,}5$, som er negativt. Heaviside gir $1$ bare når $z\ge0$.",
            "−0,5": r"$-0{,}5$ er $z$, ikke output. Perceptronet sender $z$ gjennom Heaviside og gir $0$ eller $1$.",
            "0,38": r"$0{,}38\approx\sigma(-0{,}5)$. Det er sigmoid, ikke Heaviside.",
        },
        correct="0",
    )
    calc_e9 = mo.ui.number(label=r"$w_{2,\text{ny}}=$")
    calc_e10 = mo.ui.number(label=r"$\text{softmax}(\mathbf z)_1=$")
    calc_e11 = mo.ui.number(label=r"$\hat y=$")
    calc_e12 = mo.ui.number(label="Antall parametre:")
    return calc_e10, calc_e11, calc_e12, calc_e9, exam_8


@app.cell(hide_code=True)
def _(exam_8):
    quiz_block(r"**E8.** *(Ny)* Et perceptron har vektene $\mathbf w=(0{,}5;\;-1;\;2)$ og bias $b=-1$, og bruker Heaviside med $H(z)=1$ for $z\ge0$. Hva er output for $\mathbf x=(2;\;1;\;0{,}25)$?", exam_8)
    return


@app.cell(hide_code=True)
def _(calc_e9):
    calc_block(
        r"**E9.** *(Ny)* Et perceptron har $\mathbf w=(0{,}2;\;-0{,}4)$, $b=0{,}1$ og læringsrate $\eta=0{,}5$. Treningspunktet er $\mathbf x=(1,\;3)$ med $y=1$. Gjør ett steg med Rosenblatts regel $w_i\leftarrow w_i+\eta(y-\hat y)x_i$. Hva blir $w_2$?",
        calc_e9, 1.1, 0.001,
        r"""
    1. $z=0{,}2\cdot1+(-0{,}4)\cdot3+0{,}1=0{,}2-1{,}2+0{,}1=-0{,}9<0$, så $\hat y=0$.
    2. Feil: $y-\hat y=1$.
    3. $w_2=-0{,}4+0{,}5\cdot1\cdot3=-0{,}4+1{,}5=1{,}1$.

    (Og $w_1=0{,}2+0{,}5=0{,}7$, $b=0{,}1+0{,}5=0{,}6$.) Fikk du $0{,}1$? Da brukte du notatenes likning 90, som mangler $x_i$.
    """,
        hint="Regn først ŷ med Heaviside. Husk å gange med x₂ = 3.",
    )
    return


@app.cell(hide_code=True)
def _(calc_e10):
    calc_block(
        r"**E10.** *(Ny)* Output-laget i et nett for tre klasser gir logits $\mathbf z=(1,\;2,\;3)$. Hva er softmax-sannsynligheten for **klasse 1**? Svar med tre desimaler.",
        calc_e10, 0.090, 0.002,
        r"""
    1. $e^1\approx2{,}718$, $\;e^2\approx7{,}389$, $\;e^3\approx20{,}086$.
    2. Sum: $30{,}193$.
    3. $\text{softmax}(\mathbf z)_1=2{,}718/30{,}193\approx0{,}090$.

    Det er de samme tre sannsynlighetene som for $(2,1,0)$ i del 4.4, bare i motsatt rekkefølge. Softmax bryr seg bare om **avstanden** mellom logitene: å legge til det samme tallet på alle endrer ingenting. Fikk du $1/6\approx0{,}167$? Da delte du logitene direkte uten $e^{z}$.
    """,
        hint="Klasse 1 har den minste logiten, så svaret er lite.",
    )
    return


@app.cell(hide_code=True)
def _(calc_e11):
    calc_block(
        r"""**E11.** *(Ny)* Et $2\to2\to1$-nett har ReLU i det skjulte laget og sigmoid i output-laget. Input er $\mathbf x=(1,\;-1)$.

    $$W^{(1)}=\begin{pmatrix}2&1\\1&-1\end{pmatrix},\quad \mathbf b^{(1)}=\begin{pmatrix}0\\-1\end{pmatrix},\quad W^{(2)}=\begin{pmatrix}1&-2\end{pmatrix},\quad b^{(2)}=0{,}5 .$$

    Regn ut $\hat y$ med tre desimaler.""",
        calc_e11, 0.378, 0.002,
        r"""
    1. Skjult lag: $\begin{pmatrix}2\cdot1+1\cdot(-1)+0\\1\cdot1+(-1)\cdot(-1)-1\end{pmatrix}=\begin{pmatrix}1\\1\end{pmatrix}$, og ReLU gir $(1,\;1)$.
    2. Output: $z=1\cdot1+(-2)\cdot1+0{,}5=-0{,}5$.
    3. $\hat y=\sigma(-0{,}5)=1/(1+e^{0{,}5})\approx0{,}378$.

    Fikk du $0{,}622$? Da brukte du $\sigma(+0{,}5)$. Sjekk fortegnet på $z$.
    """,
        hint="Pass på fortegnene: (−1)·(−1) = +1.",
    )
    return


@app.cell(hide_code=True)
def _(calc_e12):
    calc_block(
        r"**E12.** *(Ny)* Deep Q-nettet for Frozen Lake i notatbok 10 har arkitekturen $16\to16\to32\to16\to4$ (fully connected). Hvor mange parametre har det?",
        calc_e12, 1412, 0.5,
        r"""
    | Lag | Regnestykke | Parametre |
    |---|---|---|
    | $16\to16$ | $16\cdot16+16$ | $272$ |
    | $16\to32$ | $16\cdot32+32$ | $544$ |
    | $32\to16$ | $32\cdot16+16$ | $528$ |
    | $16\to4$ | $16\cdot4+4$ | $68$ |
    | **Sum** | | $1412$ |

    Fikk du $1344$? Da glemte du biasene ($16+32+16+4=68$).
    """,
        hint="Fire lag. Regn n·m + m for hvert og legg sammen.",
    )
    return


@app.cell(hide_code=True)
def _():
    exam_13 = mc_quiz(
        {
            "50 000, 200 og 1": r"Riktig. SGD: $N/1=50\,000$. Mini-batch: $50\,000/250=200$. Full-batch: $1$.",
            "1, 200 og 50 000": r"Du har byttet om SGD og full-batch. Full-batch bruker alle punktene i **ett** steg; SGD tar ett steg per punkt.",
            "50 000, 250 og 1": r"$250$ er batch size. Antall oppdateringer er $N/B=200$.",
            "50 000, 200 og 50 000": r"Full-batch gjør **én** oppdatering per epoke, fordi gradienten regnes fra hele datasettet på en gang.",
        },
        correct="50 000, 200 og 1",
    )
    exam_14 = mc_quiz(
        {
            "Aktiveringene summerer til 1, og det er én output-node per klasse": r"Riktig (notatene s. 36). Hver node gir sannsynligheten for sin klasse.",
            "Hver output ligger mellom 0 og 1, men summen kan bli større enn 1": r"Det gjelder hvis du bruker **sigmoid** på hver node hver for seg. Softmax deler med summen, så den blir alltid $1$.",
            "Den største logiten blir nøyaktig 1 og de andre nøyaktig 0": r"Det er «argmax» (et hardt valg). Softmax gir alle klassene en positiv sannsynlighet, som $0{,}665$, $0{,}245$ og $0{,}090$ for $(2,1,0)$.",
            "Den brukes i de skjulte lagene, fordi den er ikke-lineær": r"I kurset bruker de skjulte lagene ReLU. Softmax hører hjemme i output-laget ved flerklasse-klassifisering.",
        },
        correct="Aktiveringene summerer til 1, og det er én output-node per klasse",
    )
    exam_15 = mc_quiz(
        {
            "Det skjulte laget transformerer dataene til et nytt rom der klassene er lineært separerbare": r"Riktig. Med to skjulte noder (OR og AND) havner $(0,1)$ og $(1,0)$ i samme punkt, og én linje skiller klassene (figur 3).",
            "Fordi nettet bruker sigmoid i stedet for Heaviside": r"Ett enkelt nevron med sigmoid har fortsatt en **rett** beslutningsgrense ($\sigma(z)=0{,}5$ der $z=0$). Det klarer heller ikke XOR. XOR-nettet i figur 3 bruker Heaviside og virker likevel.",
            "Fordi backpropagation kan flytte datapunktene": r"Backprop endrer vektene, aldri dataene. Det er det skjulte laget som regner ut nye verdier.",
            "Fordi nettet har flere parametre enn det er datapunkter": r"Nettet har riktignok $9$ parametre og bare $4$ punkter, men flere parametre alene hjelper ikke. Ett perceptron trekker bare én rett linje uansett hvor mange vekter det har. Det er de to **trinnene** (det skjulte laget) som gjør forskjellen.",
        },
        correct="Det skjulte laget transformerer dataene til et nytt rom der klassene er lineært separerbare",
    )
    exam_16 = mc_quiz(
        {
            "Hvert steg bruker 64 treningspunkter, og alle treningsdataene gås gjennom 10 ganger": r"Riktig. `batch_size=64` er punkter per iterasjon, og `epochs=10` er antall runder gjennom treningsdataene (notatene s. 41).",
            "Vektene oppdateres 64 ganger per epoke": r"Antall oppdateringer per epoke er $N/64$, ikke $64$.",
            "Modellen trenes i 64 epoker med 10 punkter i hver batch": r"Du har byttet om de to tallene.",
            "Valideringsdataene brukes til å oppdatere vektene etter hver epoke": r"Valideringsdataene brukes bare til å **måle** tapet underveis (`val_loss`). Vektene oppdateres bare med treningsdataene.",
        },
        correct="Hvert steg bruker 64 treningspunkter, og alle treningsdataene gås gjennom 10 ganger",
    )
    return exam_13, exam_14, exam_15, exam_16


@app.cell(hide_code=True)
def _(exam_13):
    quiz_block(r"**E13.** *(Ny)* Treningsdataene har $N=50\,000$ punkter. Hvor mange oppdateringer per epoke gjør henholdsvis SGD (ett punkt), mini-batch med $B=250$ og full-batch gradient descent?", exam_13)
    return


@app.cell(hide_code=True)
def _(exam_14):
    quiz_block(r"**E14.** *(Ny)* Hvilket utsagn om softmax i output-laget er riktig?", exam_14)
    return


@app.cell(hide_code=True)
def _(exam_15):
    quiz_block(r"**E15.** *(Ny)* Et nett med ett skjult lag kan lære XOR, men ett perceptron kan ikke. Hva er den beste forklaringen?", exam_15)
    return


@app.cell(hide_code=True)
def _(exam_16):
    quiz_block(r"""**E16.** *(Ny)* Hva betyr denne linjen?

    ```python
    history = model.fit(x_train, y_train, batch_size=64, epochs=10, validation_data=(x_val, y_val))
    ```""", exam_16)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Det viktigste å huske

    - **Tre slags modeller:** regresjon ganger og legger sammen (parametrisk), trær splitter uten å transformere (ikke-parametrisk), nevrale nett **transformerer** dataene ikke-lineært lag for lag. Én node med sigmoid er logistisk regresjon.
    - **Perceptron:** $f(\mathbf x)=H(\mathbf w\mathbf x+b)$, output $0$ eller $1$. **Rosenblatt:** $w_i\leftarrow w_i+\eta(y-\hat y)x_i$, $b\leftarrow b+\eta(y-\hat y)$. Ingen endring når svaret er riktig. Notatenes likn. 90 mangler $x_i$.
    - **Logiske porter:** NOT $(-1;\;0{,}5)$, AND $(1;\;1;\;-1{,}5)$, OR $(1;\;1;\;-0{,}5)$. Sjekk med sannhetstabell. Beslutningsgrensen er en rett linje.
    - **XOR** er ikke **lineært separerbart**, så ett perceptron kan ikke lære det (E25 5.2). Et skjult lag (OR og AND, så «OR og ikke AND») flytter punktene til et rom der én linje holder.
    - **Heaviside** er ikke deriverbar i $0$ og har derivert $0$ ellers: ingen gradient (E25 5.1). **Sigmoid** gjør nevronet deriverbart, så det kan trenes med gradient descent (E25 5.3).
    - **Aktivering:** ReLU $\max(0,z)$ i skjulte lag, sigmoid ved binær output, softmax ved flere klasser (summerer til $1$), ingen ved regresjon. Softmax av $(2,1,0)$ er $(0{,}665;\;0{,}245;\;0{,}090)$.
    - **Forward pass:** $\mathbf a^{(l)}=g\bigl(W^{(l)}\mathbf a^{(l-1)}+\mathbf b^{(l)}\bigr)$, én rad i $W$ per node. Dimensjoner $(3\times2)(2\times1)=(3\times1)$. Input-laget = antall features, output-laget = antall targets.
    - **Parametre:** $n\cdot m+m$ per Dense-lag. $3\to6$: $24$. 2 features og 3 klasser: $6+3$. $16\to16\to32\to16\to4$: $1412$.
    - **Backpropagation** regner ut gradienten av tapet for **alle** parametrene med **kjerneregelen bakover** (E24 Q19, E25 5.4). Det er ikke forward pass. Intuisjon: ønskede endringer samles lag for lag, fra output mot input.
    - **GD / SGD / mini-batch:** gradient fra alle / ett / $B$ punkter. Oppdateringer per epoke: $1$, $N$, $N/B$ ($10\,000/500=20$, E24 Q14). **Batch size** = punkter per iterasjon (E24 Q13). **Epoke** = én runde gjennom alle treningsdataene.
    - **Keras:** `Sequential` + `Dense`, `compile` (optimizer, loss, metrics), `fit(batch_size, epochs, validation_data)`, `predict`, `evaluate`. Early stopping med `monitor="val_loss"` og `patience`.

    ## Sjekkliste (Emnekart §10)

    Kryss av når du klarer punktet uten å se på eksemplene:

    - [ ] Jeg kan regne ut et perceptron $H(\mathbf w\mathbf x+b)$ og gjøre ett steg av Rosenblatts regel (del 2.2–2.4, figur 1, spørsmål 2.1–2.3, E8, E9).
    - [ ] Jeg kan verifisere NOT, AND og OR med sannhetstabell (del 3.1–3.2, figur 2 og 4, spørsmål 3.1).
    - [ ] Jeg kan forklare at ett perceptron ikke kan lære XOR fordi XOR ikke er lineært separerbart, og hvordan et skjult lag løser det (del 3.3–3.5, figur 2–4, spørsmål 3.2, 3.3, E5, E15).
    - [ ] Jeg kan forklare hvorfor Heaviside ikke egner seg for gradientoptimalisering, og at sigmoid gjør noden deriverbar (del 4.1–4.2, figur 5, spørsmål 4.1, E4, E6).
    - [ ] Jeg kan velge aktiveringsfunksjon og regne softmax for små logits (del 4.3–4.5, figur 5d, spørsmål 4.2–4.4, E10, E14).
    - [ ] Jeg kan regne en forward pass for et lite nett, også på matriseform med dimensjonssjekk (del 5.2–5.5, figur 6, spørsmål 5.1–5.3, E11).
    - [ ] Jeg kan telle parametre: $n\cdot m+m$ per lag (del 6, spørsmål 6.1–6.3, E12).
    - [ ] Jeg kan forklare backpropagation som gradientberegning med kjerneregelen bakover, skille den fra forward pass og resonnere om ønsket endring lag for lag (del 7, figur 8, spørsmål 7.1–7.3, E3, E7).
    - [ ] Jeg kan skille full-batch GD, SGD og mini-batch og regne oppdateringer per epoke (del 8.1–8.3, figur 9, spørsmål 8.1, 8.2, 8.5, E2, E13).
    - [ ] Jeg kan definere batch size og epoke (del 8.2, spørsmål 8.3, E1, E16).
    - [ ] Jeg kan lese Keras-kode for å bygge, kompilere, trene og evaluere et nett, lese train/val-kurver og bruke early stopping (del 8.4–8.6, figur 10, spørsmål 6.2, 8.3, 8.4, E16).
    - [ ] Jeg kan forklare at hvert lag transformerer dataene til et nytt rom, i motsetning til regresjon og trær (del 1, 3.4 og 5.6, figur 3 og 7, spørsmål 1.2, 3.3, 5.4).

    ## Neste steg

    Gå videre til **`08_klynging_og_anomalideteksjon.py`** (Emnekart §11). Der forlater vi veiledet læring: det finnes ingen fasit $y$, og modellen skal selv finne grupper i dataene med k-means og DBSCAN, og oppdage punkter som ikke passer inn. Det var del 2 av prosjekt 3.

    Nevrale nett kommer tilbake to steder. I **`10_reinforcement_learning.py`** er **deep Q-nettet** et vanlig feed-forward-nett som det i E12, trent med MSE-tap og den samme gradient-løkken. I **`11_forklarbar_ai_og_etikk.py`** lærer du å forklare slike «svarte bokser» med **SHAP**, og **konseptdeteksjon** ser på aktiveringene i de skjulte lagene. Vil du repetere steglengde og konveksitet i gradient descent, se notatbok 02, del 5.
    """)
    return


if __name__ == "__main__":
    app.run()
