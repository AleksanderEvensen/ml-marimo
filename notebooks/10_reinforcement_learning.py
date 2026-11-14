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
    # 10 Reinforcement learning: Q-læring og deep Q-learning

    Til nå har modellene lært av et datasett som lå ferdig: med fasit (veiledet læring) eller uten fasit (uveiledet læring). Nå skal vi se på en helt annen måte å lære på. En **agent** prøver seg fram i en verden, får **belønning** når noe går bra, og lærer av det. Ingen forteller den hva det riktige trekket er. Dataene lager den selv, ved det den gjør.

    Reinforcement learning (*forsterkningslæring*) er det temaet som har vokst mest på eksamen: fra **3** spørsmål i 2024 til **9** i 2025. Til sammen er det 12 av 79 spørsmål (15 %). Spørsmålene er konseptuelle, men fulle av feller: policy mot Q-verdi, hva $\gamma$ gjør og hva $\epsilon$ gjør, og hva target network og replay buffer egentlig løser. Derfor øver vi mye på nettopp dem.

    **Hva lærer du her?**

    *Del A: Q-læring (Emnekart §13)*

    - **RL-loopen**: agent, miljø, tilstand, handling og belønning, med $S_t$, $A_t$, $R_{t+1}$ og $S_{t+1}$.
    - **Markov-egenskapen** og hva en **MDP** er (eksamen 2025, oppgave 8.1).
    - Forskjellen på **belønning**, **Q-verdi** og **policy** (eksamen 2024, oppgave 31; eksamen 2025, oppgave 8.2).
    - **Bellman-oppdateringen** av en Q-verdi, med tall for hånd, også i siste steg av en episode. Hva $\alpha$ og $\gamma$ gjør (eksamen 2024, oppgave 32; eksamen 2025, oppgave 8.4).
    - **$\epsilon$-greedy** og **$\epsilon$-decay**: utforske eller utnytte (eksamen 2025, oppgave 8.3).
    - **Gym-API-et**, å lese en Q-tabell for tre-på-rad, og å trene en Q-tabell selv på et lite islandskap.

    *Del B: Deep Q-learning (Emnekart §14)*

    - Hvorfor en tabell ikke holder, og hvordan et **Q-nett** erstatter den.
    - Treningsmålet $y$ og tapet (MSE **bare for den utførte handlingen**).
    - Problemene og triksene: **vektdeling**, **moving target**, **target network**, **replay buffer**, **catastrophic forgetting**, **tap mot belønning** og **reward hacking** (eksamen 2024, oppgave 33; eksamen 2025, oppgave 9.1–9.4 og 10.4).
    - Hele **treningsløkken** og hvordan du leser **treningskurvene**.

    | | |
    |---|---|
    | **Emnekart** | §13 «Reinforcement learning I: MDP og Q-læring» og §14 «Reinforcement learning II: Deep Q-learning» (alle punktene i begge sjekklistene). Hull nr. 6 (reward hacking) og 12 (Q-oppdatering med tall) i §18. Feil nr. 7, 8 og 14 i §19. |
    | **Notatene** | Kap. 4.1–4.5, s. 56–62 (RL-loopen, MDP, Q-verdier, miljøer, agenter, Q-tabell, tre-på-rad). Kap. 4.6, s. 63–68 (deep Q-learning med Frozen Lake). Foreleseren skriver at eksamen bare har **konseptuelle** spørsmål om deep RL (s. 63). |
    | **Forkunnskaper** | `00_forkunnskaper.py`: logaritmer (del 2) og $\arg\max$ (del 6.2). `01_hva_er_maskinlaering_og_data.py`: one-hot-koding (del 3.3). `02_logistisk_regresjon_og_gradient_descent.py`: gradient descent og læringsrate (del 5). `04_regresjon_overtilpasning_bias_varians.py`: MSE (del 2). `07_nevrale_nettverk.py`: lag, ReLU, parametertelling og mini-batch (del 4–6 og 8). |
    | **Prosjekt** | Prosjekt 4: Q-tabell på et enkelt 12×12-rutenett og deretter på et større kart over Trondheim. |

    **Slik fungerer quizene.** Etter hver del kommer noen korte spørsmål. Velger du et alternativ, får du straks vite om det er riktig, **og hvorfor**. Prøv gjerne de gale alternativene også: forklaringene viser de vanligste misforståelsene, og det er akkurat dem eksamen prøver å lure deg med. På regneoppgaver skriver du inn et tall (bruk punktum som desimaltegn, f.eks. `0.75`) og kan åpne «Vis løsning» for utregningen steg for steg. Helt til slutt kommer en **eksamenstrening** med alle de ekte eksamensspørsmålene om reinforcement learning.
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
    # Del A: Q-læring

    ## 1. Å lære ved å prøve og feile

    ### 1.1 Hundetrening

    Tenk deg at du skal lære en hund å sitte. Du kan ikke forklare med ord hva «sitt» betyr. I stedet sier du «sitt» og venter. Hunden prøver ting: logrer, hopper, legger seg. Den dagen den tilfeldigvis setter seg, får den en godbit. Etter mange forsøk har hunden lært at det **lønner seg** å sette seg når du sier «sitt».

    Legg merke til hva hunden **ikke** fikk: ingen viste den fasiten på forhånd. Den fikk bare en godbit **etter** at den hadde gjort noe bra. Det er kjernen i **reinforcement learning** (RL, *forsterkningslæring*):

    | Måte å lære på | Hva får modellen? | Eksempel |
    |---|---|---|
    | Veiledet læring | Fasit for hvert eksempel | «Denne passasjeren overlevde» |
    | Uveiledet læring | Ingen fasit, bare data | «Finn grupper av kunder» |
    | **Reinforcement learning** | **Ingen fasit, men en belønning etter det den gjør.** Belønningen kommer ofte sent, og dataene oppstår mens agenten handler. | «Du vant spillet» (etter 30 trekk) |

    Hvor metaforen svikter: en hund husker hva som skjedde i går. Agentene vi lager, ser bare **situasjonen akkurat nå** (det kommer i del 2). Og i mange spill kommer «godbiten» først helt til slutt, lenge etter trekket som faktisk avgjorde det.

    ### 1.2 RL-loopen

    Notatene (s. 56, figur 29) beskriver RL som en løkke mellom to parter:

    - **Agenten** (*agent*) er den som bestemmer. I RL er en agent hva som helst som tar inn en tilstand og gir ut en handling: en tabell, et nevralt nett, en hund. (Notatene påpeker at dette er **ikke** det samme som «AI-agenter» som Copilot, som er språkmodeller som kjører i en løkke.)
    - **Miljøet** (*environment*) er verden agenten handler i: spillbrettet, labyrinten, kartet over Trondheim.
    - **Tilstanden** (*state*) $S_t$ beskriver situasjonen ved steg $t$: hvor brikkene står, hvilken rute agenten er på.
    - **Handlingen** (*action*) $A_t$ er det agenten velger å gjøre ved steg $t$: flytte opp, sette et kryss.
    - **Belønningen** (*reward*) $R_{t+1}$ er et tall miljøet gir tilbake etter handlingen: $+1$ for å vinne, $0$ ellers. Den har indeks $t+1$ fordi den kommer **etter** handlingen, sammen med den nye tilstanden.

    Løkken går slik:

    1. Miljøet viser agenten tilstanden $S_t$.
    2. Agenten velger en handling $A_t$.
    3. Miljøet svarer med en belønning $R_{t+1}$ og en ny tilstand $S_{t+1}$.
    4. Nå er $S_{t+1}$ den nye «nå-tilstanden», og vi går til punkt 2 igjen.

    Én runde fra start til slutt (spillet er over, agenten faller i et hull, eller den når målet) kalles en **episode** (*episode*). Målet til agenten er **ikke** å få størst mulig belønning i neste steg. Målet er å få størst mulig **total** belønning over hele episoden, det notatene kaller **kumulativ belønning** (*cumulative reward*).
    """)
    return


@app.function(hide_code=True)
def rl_loop_figure():
    """The RL loop (notes Fig. 29): agent box on top, environment box below, arrows for A_t, S_{t+1}, R_{t+1}."""
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    fig = Figure(figsize=(7.6, 4.0), layout="constrained")
    ax = fig.subplots()
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis("off")
    for (x, y, w, h, text, color) in [
        (3.4, 4.1, 3.2, 1.3, "Agent\n(velger handling)", COLORS[0]),
        (3.4, 0.6, 3.2, 1.3, "Miljø (environment)\n(gir tilstand og belønning)", COLORS[2]),
    ]:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08", facecolor=color, alpha=0.15,
                                    edgecolor=color, linewidth=2))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=11, color="#0b0b0b")

    def arrow(p, q, color, rad=0.0):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=18, color=color, linewidth=2,
                                     connectionstyle=f"arc3,rad={rad}"))

    # Action: from the agent's right side down to the environment's right side.
    arrow((6.7, 4.75), (6.7, 1.25), COLORS[1], rad=-0.6)
    ax.text(8.55, 3.0, "Handling $A_t$", ha="center", va="center", fontsize=11, color=COLORS[1])
    # State and reward: from the environment's left side up to the agent's left side.
    arrow((3.3, 1.45), (3.3, 4.55), COLORS[0], rad=-0.55)
    arrow((3.3, 1.05), (3.3, 4.95), COLORS[3], rad=-0.9)
    ax.text(1.75, 3.25, "Ny tilstand $S_{t+1}$", ha="center", va="center", fontsize=11, color=COLORS[0])
    ax.text(0.85, 2.55, "Belønning $R_{t+1}$", ha="center", va="center", fontsize=11, color="#a87300")
    ax.text(5.0, 3.0, "neste runde:\n$S_{t+1}$ blir den nye $S_t$", ha="center", va="center", fontsize=9.5,
            color=INK_MUTED, style="italic")
    ax.set_title("RL-loopen (som figur 29 i notatene)")
    return fig


@app.cell(hide_code=True)
def _():
    mo.vstack([
        rl_loop_figure(),
        mo.md(r"""
    *Figur 1.* Agenten gjør en handling $A_t$ (oransje). Miljøet svarer med to ting (blått og gult): den nye tilstanden $S_{t+1}$ og belønningen $R_{t+1}$. Så starter neste runde. Legg merke til at **belønningen kommer fra miljøet**, ikke fra agenten.
    """),
    ])
    return


@app.cell(hide_code=True)
def _():
    where_used(r"""
    Notatene nevner **AlphaZero** (s. 56): et nevralt nett som lærte sjakk og go bare ved å spille mot seg selv. Tilstanden er brettet, handlingene er trekk, og belønningen kommer først når partiet er slutt: $+1$ for seier, $-1$ for tap og $0$ for remis. I prosjekt 4 var miljøet et kart over Trondheim, og agenten fikk belønning når den kom fram til målet.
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
            "Miljøet": r"Belønningen er miljøets tilbakemelding på handlingen. Agenten kan ikke gi seg selv belønning; den kan bare prøve å få mest mulig av den.",
            "Agenten selv": r"Da kunne agenten bare gitt seg selv masse belønning. Belønningen kommer **utenfra**, fra miljøet (figur 1).",
            "Q-tabellen": r"Q-tabellen er agentens **egne anslag**, som den lærer (del 3). Belønningen er det faktiske tallet miljøet gir.",
            "Policyen": r"Policyen er agentens strategi for å **velge** handling (del 2.3). Den gir ingen belønning.",
        },
        correct="Miljøet",
    )
    quiz_1_2 = mc_quiz(
        {
            "En belønning Rₜ₊₁ og en ny tilstand Sₜ₊₁": r"Riktig. Begge får indeks $t+1$, fordi de kommer **etter** handlingen $A_t$.",
            "En ny handling Aₜ₊₁": r"Handlingene velges av **agenten**, ikke av miljøet.",
            "Fasiten: hvilken handling som var riktig": r"Nettopp det får agenten **ikke** i RL. Den får bare et tall som sier hvor bra det gikk, ofte først mye senere.",
            "Bare belønningen Rₜ₊₁; tilstanden må agenten finne ut av selv": r"Miljøet gir både belønning **og** ny tilstand. Uten tilstanden kunne agenten ikke vite hvor den er.",
        },
        correct="En belønning Rₜ₊₁ og en ny tilstand Sₜ₊₁",
    )
    return quiz_1_1, quiz_1_2


@app.cell(hide_code=True)
def _(quiz_1_1):
    quiz_block(r"**Spørsmål 1.1.** Hvem gir belønningen i RL-loopen?", quiz_1_1)
    return


@app.cell(hide_code=True)
def _(quiz_1_2):
    quiz_block(r"**Spørsmål 1.2.** Agenten er i tilstand $S_t$ og gjør handlingen $A_t$. Hva får den tilbake fra miljøet?", quiz_1_2)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 2. Markov-egenskapen, MDP og policy

    ### 2.1 Sjakk: brettet forteller alt

    Tenk deg at du kommer inn i et rom der noen spiller sjakk midt i et parti. Du får overta. Trenger du å vite **hvordan** brikkene havnet der de står? Nei. Du ser på brettet og velger neste trekk. Hele historien er «bakt inn» i stillingen.

    Det er **Markov-egenskapen** (*Markov property*, notatene s. 56):

    > Neste tilstand avhenger **bare av nåværende tilstand og valgt handling**, ikke av hvordan vi kom dit.

    Notatene sier det kort: *fremtiden er uavhengig av fortiden, gitt nåtiden*. Prosesser med denne egenskapen kalles også **hukommelsesløse** (*memoryless*). Agenten velger handling basert bare på $S_t$ og får ikke vite noe om tidligere tilstander.

    To ting Markov-egenskapen **ikke** sier, og som eksamen bruker som feller:

    - Den sier **ikke** at neste tilstand avhenger av **hele historien**. Det er det motsatte.
    - Den sier **ikke** at neste tilstand avhenger **bare av belønningen**. Det er tilstand **og handling** som bestemmer hva som skjer.

    Hvor metaforen svikter: noen sjakkregler (som rokade) avhenger faktisk av hva som har skjedd før. Da må tilstanden også inneholde den informasjonen. Poenget er at **tilstanden skal inneholde alt som betyr noe for fremtiden**. Et stillbilde av en bil på veien er for eksempel ikke nok, fordi du ikke ser farten. Tar du med farten i tilstanden, er du tilbake til Markov.

    ### 2.2 MDP: fire ting beskriver hele problemet

    En beslutningsprosess med Markov-egenskapen kalles en **Markov decision process** (MDP). Formelt er den en samling av fire ting, $(S, A, P_A, R_A)$:

    | Symbol | Betyr | I Frozen Lake (notatene s. 63) |
    |---|---|---|
    | $S$ | Alle mulige tilstander (*state space*) | De 16 rutene, nummerert $0$ til $15$ |
    | $A$ | Alle mulige handlinger (*action space*) | $0$ venstre, $1$ ned, $2$ høyre, $3$ opp |
    | $P_A(S_t,S_{t+1})$ | Sannsynligheten for at handling $A_t$ i $S_t$ fører til $S_{t+1}$ | Alltid $1$ for ruta du går til: miljøet er **deterministisk** |
    | $R_A(S_t,S_{t+1})$ | Den umiddelbare belønningen for overgangen | $1$ hvis du kommer til målet, ellers $0$ |

    I dette kurset ser vi **bare på deterministiske miljøer** (notatene s. 56): samme handling i samme tilstand gir alltid samme resultat. Overgangssannsynlighetene trenger du derfor ikke regne med.

    ### 2.3 Policy: strategien

    En **policy** (*policy*), skrevet $\pi(A_t\mid S_t)$, er agentens **strategi for å velge handling** i hver tilstand. Tenk på den som en huskelapp: «På rute 0: gå ned. På rute 4: gå ned. På rute 14: gå høyre.» En **optimal policy** er den som gir størst total (kumulativ) belønning (notatene s. 57).

    For å finne en god policy trenger agenten å vite hvor verdifull hver handling er **på lang sikt**, ikke bare hva den gir i neste steg. Det måler en **verdifunksjon** (*value function* eller *utility*). Den vi bruker i kurset, er **Q-funksjonen** (del 3).
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 2.4 Tre ting som lett blandes: belønning, Q-verdi og policy

    | | Hva er det? | Hvor kommer det fra? | Eksempel i Frozen Lake |
    |---|---|---|---|
    | **Belønning** $R$ | Tallet miljøet gir **rett etter** en handling | **Gis** av miljøet | $1$ når du går inn på målet, ellers $0$ |
    | **Q-verdi** $Q(S,A)$ | Hvor bra det er **på lang sikt** å gjøre $A$ i $S$: forventet kumulativ fremtidig belønning | **Må læres** av agenten | $Q(\text{rute }13,\text{høyre})\approx0{,}9$, selv om belønningen der er $0$ |
    | **Policy** $\pi$ | Strategien: hvilken handling i hver tilstand | Velges ut fra Q-verdiene: ta den med høyest $Q$ | «På rute 13: gå høyre» |

    **Metafor.** Belønningen er **dagens lønn**. Q-verdien er hvor mye du **forventer å tjene i hele resten av livet** hvis du tar en bestemt jobb nå og fortsetter å velge smart etterpå. Policyen er **planen** din: hva du gjør i hver situasjon. En jobb kan gi lav lønn i dag (lav belønning), men være et smart valg på sikt (høy Q-verdi).

    Notatene kaller forskjellen «subtil, men viktig» (s. 57): belønningen **får** agenten fra miljøet, mens Q-verdiene **må læres**.
    """)
    return


@app.cell(hide_code=True)
def _():
    exam_trap(r"""
    «Hva er en policy?» Svaret er **en strategi som bestemmer hvilken handling agenten skal ta i en gitt tilstand** (eksamen 2024, oppgave 31; eksamen 2025, oppgave 8.2). Distraktoren «en funksjon som gir en verdi for hvert tilstand–handling-par» beskriver **Q-funksjonen**, ikke policyen. «Et mål som agenten prøver å maksimere over tid» er den **kumulative belønningen**. Og «en regel som velger handling bare ut fra belønningen i forrige steg» er feil: policyen velger ut fra **tilstanden**.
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
            "Posisjonen og farten til bilen nå": r"Riktig. Med både posisjon og fart vet du alt som betyr noe for hvor bilen er i neste øyeblikk. Hvordan bilen fikk den farten, er uten betydning. Da har tilstanden Markov-egenskapen.",
            "Bare posisjonen til bilen nå (ett stillbilde)": r"Et stillbilde viser ikke om bilen står stille eller kjører i 80 km/t. Neste posisjon avhenger av farten, så tilstanden mangler noe viktig. Den er **ikke** Markov.",
            "Bare belønningen agenten fikk i forrige steg": r"Belønningen er et tall som sier hvor bra det gikk. Den forteller ikke hvor bilen er. Markov handler om **tilstand og handling**, ikke om belønningen.",
            "Ingen tilstand kan være Markov; agenten må alltid ha hele historien": r"Feil. Hvis tilstanden inneholder alt som betyr noe for fremtiden, trengs ikke historien. Det er hele poenget med Markov-egenskapen.",
        },
        correct="Posisjonen og farten til bilen nå",
    )
    quiz_2_2 = mc_quiz(
        {
            "«Å gå høyre fra rute 13 er verdt omtrent 0,9 på sikt»": r"Riktig. Et anslag på langsiktig verdi for et **tilstand–handling-par** er en Q-verdi.",
            "«Du fikk 1 poeng fordi du gikk inn på målet nå»": r"Dette er en **belønning**: et tall fra miljøet rett etter en handling.",
            "«På rute 13 går jeg alltid høyre»": r"Dette er en **policy**: en regel for hvilken handling som velges i en tilstand.",
            "«Rute 13 ligger rett ved siden av målet»": r"Dette er en beskrivelse av **tilstanden**. Den sier ingenting om hvor verdifull en handling er.",
        },
        correct="«Å gå høyre fra rute 13 er verdt omtrent 0,9 på sikt»",
    )
    quiz_2_3 = mc_quiz(
        {
            "Belønningen gis av miljøet; Q-verdiene må agenten lære": r"Riktig. Dette er den «springende forskjellen» notatene peker på (s. 57).",
            "Q-verdiene gis av miljøet; belønningen må agenten lære": r"Byttet om. Miljøet gir bare belønning. Q-verdiene er agentens egne anslag.",
            "Begge gis av miljøet": r"Da hadde det ikke vært noe å lære. Q-verdiene starter som $0$ (eller tilfeldige tall) og fylles inn gjennom erfaring.",
            "Begge må agenten lære": r"Belønningen trenger ikke læres: agenten får den servert etter hver handling.",
        },
        correct="Belønningen gis av miljøet; Q-verdiene må agenten lære",
    )
    return quiz_2_1, quiz_2_2, quiz_2_3


@app.cell(hide_code=True)
def _(quiz_2_1):
    quiz_block(r"**Spørsmål 2.1.** En agent skal lære å kjøre bil. Hvilken tilstandsbeskrivelse har Markov-egenskapen?", quiz_2_1)
    return


@app.cell(hide_code=True)
def _(quiz_2_2):
    quiz_block(r"**Spørsmål 2.2.** Hvilket utsagn beskriver en **Q-verdi**?", quiz_2_2)
    return


@app.cell(hide_code=True)
def _(quiz_2_3):
    quiz_block(r"**Spørsmål 2.3.** Hva får agenten fra miljøet, og hva må den lære selv?", quiz_2_3)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 3. Q-verdier og Bellman-oppdateringen

    ### 3.1 Q-tabellen: en notatbok over hvor bra hvert valg er

    **Q** står for *quality*. Q-funksjonen gir et tall for hvert par av tilstand og handling: hvor bra det er å gjøre handling $A$ i tilstand $S$, og deretter fortsette å spille godt. Notatene skriver $Q: S\times A\to\mathbb R$ (s. 57).

    Når det er få tilstander, kan vi lagre alle Q-verdiene i en **Q-tabell** (*Q-table*): én rad per tilstand og én kolonne per handling. Frozen Lake har 16 ruter og 4 handlinger, så tabellen er $16\times4$ og starter som `np.zeros((16, 4))`. I begynnelsen vet agenten ingenting. Notatene sier at den «spiller som en komplett idiot» (s. 60).

    Tenk på tabellen som en **notatbok** du har med deg i en ny by. For hvert gatehjørne og hver retning skriver du ned hvor bra det gikk å gå den veien. Hver gang du prøver noe, retter du litt på tallet.

    ### 3.2 Oppdateringsregelen (likn. 115)

    Hver gang agenten har gjort ett steg, oppdaterer den **én** celle i tabellen, nemlig den for tilstanden den var i og handlingen den gjorde. Notatene kaller regelen **Bellman-likningen** (s. 57):

    $$
    \boxed{Q_{\text{ny}}(S_t,A_t)\leftarrow(1-\alpha)\,Q(S_t,A_t)+\alpha\Bigl(R_{t+1}+\gamma\max_A Q(S_{t+1},A)\Bigr)}
    $$

    Ledd for ledd:

    - $Q(S_t,A_t)$ er den **gamle** verdien for handlingen vi nettopp gjorde.
    - $R_{t+1}$ er **belønningen** vi fikk for den.
    - $\max_A Q(S_{t+1},A)$ er den **beste** Q-verdien i den nye tilstanden: den største verdien i raden for $S_{t+1}$. Den sier hvor bra det er å stå der vi havnet, hvis vi spiller godt videre.
    - $\gamma$ (gamma) er **diskonteringsfaktoren** (*discount factor*): hvor mye fremtiden teller (del 3.4).
    - $\alpha$ (alfa) er **læringsraten** (*learning rate*): hvor mye vi flytter oss mot det nye anslaget (del 3.3).

    Hele parentesen kalles **målet** (*TD target*, `td_target` i notatenes kode): «det vi nå tror verdien burde være». Det er belønningen vi fikk nå, pluss den (diskonterte) beste verdien videre.

    **Samme form som gradient descent.** Gang ut parentesen: $(1-\alpha)Q+\alpha\cdot\text{mål}=Q-\alpha Q+\alpha\cdot\text{mål}$, altså

    $$
    Q\leftarrow Q+\alpha\,(\text{mål}-Q).
    $$

    «Ta et lite skritt fra der du er, mot der du burde vært.» Det er nøyaktig formen til gradient descent fra notatbok 02, del 5.2: $\theta\leftarrow\theta-\eta\,\partial L/\partial\theta$. Med tapet $L=\tfrac12(\text{mål}-Q)^2$ er $\partial L/\partial Q=-(\text{mål}-Q)$, så et gradient descent-steg med læringsrate $\alpha$ gir akkurat regelen over. Denne koblingen er broen til deep Q-learning i del B, der tapet blir MSE mellom mål og Q-verdi.

    Notatene beskriver hele prosessen i tre steg (s. 57):

    1. Q initialiseres (som regel med nuller).
    2. For hvert steg $t$: miljøet har tilstand $S_t$, agenten velger $A_t$, får $R_{t+1}$ og ny tilstand $S_{t+1}$.
    3. Q oppdateres med regelen over, og steg 2–3 gjentas til episoden er slutt.

    ### 3.3 $\alpha$: hvor mye stoler du på den nye erfaringen?

    Du har en mening om en restaurant. Så spiser du der igjen. Hvor mye skal det nye besøket endre meningen din?

    - $\alpha=0$: ingenting. Du lærer aldri noe.
    - $\alpha=1$: du kaster den gamle meningen og bruker bare det siste besøket.
    - $\alpha=0{,}1$: du beholder $90\,\%$ av den gamle meningen og flytter deg $10\,\%$ mot den nye.

    Notatene sier at $\alpha$ bestemmer «hvor mye av den gamle verdien av Q som beholdes». I prosjekt 4 lot du $\alpha$ synke gjennom treningen: stor i starten når agenten vet lite, mindre senere så den ikke overskriver det den har lært.
    """)
    return


@app.function(hide_code=True)
def gamma_figure():
    """Value now of a reward of 1 that arrives k steps later, γ^k, for a few γ."""
    k = np.arange(0, 11)
    fig = Figure(figsize=(7.4, 3.8), layout="constrained")
    ax = fig.subplots()
    for g, c, lbl in [(1.0, COLORS[4], "γ = 1"), (0.9, COLORS[0], "γ = 0,9"), (0.5, COLORS[1], "γ = 0,5"),
                      (0.0, COLORS[2], "γ = 0")]:
        ax.plot(k, g**k, "o-", color=c, label=lbl, markersize=5)
    ax.set_xlabel("antall ekstra steg før belønningen kommer (k = 0 er neste steg)")
    ax.set_ylabel("verdi i dag av belønningen 1  (γᵏ)")
    ax.set_title("Diskontering: hvor mye er en belønning i framtiden verdt nå?")
    ax.set_xticks(k)
    ax.set_ylim(-0.05, 1.1)
    ax.legend(loc="center right", fontsize=9)
    return fig


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 3.4 $\gamma$: hvor mye teller framtiden?

    Vil du ha én sjokolade nå, eller én sjokolade om en uke? De fleste vil helst ha den nå. **Diskonteringsfaktoren** $\gamma\in[0,1]$ sier hvor tålmodig agenten er: en belønning som kommer $k$ steg senere, er bare verdt $\gamma^k$ av sin fulle verdi i dag.

    Med $\gamma=0{,}9$: en belønning på $1$ i neste steg er verdt $1$, ett steg senere $0{,}9$, så $0{,}81$, $0{,}729$ og så videre. Hvis du vil ha det som en sum, er den totale verdien

    $$
    R_{t+1}+\gamma R_{t+2}+\gamma^2R_{t+3}+\dots
    $$

    Notatene skriver **ikke** denne formelen (Emnekart §21). Den står her bare som intuisjon for hva $\gamma$ gjør. På eksamen holder det å forstå ordene under.

    - **$\gamma=0$:** bare belønningen i neste steg teller. I et miljø der bare målet gir belønning, lærer agenten derfor **bare noe i ruta rett ved målet**. Alle andre Q-verdier forblir $0$ (prosjekt 4).
    - **Høy $\gamma$ (nær 1):** **framtiden dominerer**. Læringen domineres av anslaget for framtidige tilstander, $\max_AQ(S_{t+1},A)$, ikke av den umiddelbare belønningen (eksamen 2024, oppgave 32; eksamen 2025, oppgave 8.4).
    - **$\gamma=1$:** en belønning om 20 steg er like mye verdt som en belønning nå. En lang omvei til målet er da like bra som den korteste veien, og agenten får **ingen grunn til å velge korteste vei** (prosjekt 4).
    - **$\gamma$ litt under 1** (som $0{,}9$ eller $0{,}95$): målet er verdt mer jo nærmere det er. Derfor lærer agenten korteste vei selv om alle steg gir belønning $0$.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack([
        gamma_figure(),
        mo.md(r"""
    *Figur 2.* Hver kurve viser hvor mye en belønning på $1$ som kommer om $k$ steg, er verdt nå. Med $\gamma=0$ (grønn) teller bare $k=0$, altså neste belønning. Med $\gamma=1$ (rosa) er alt like mye verdt, uansett hvor langt unna. Med $\gamma=0{,}9$ (blå) faller verdien sakte: langt unna er litt mindre verdt enn nært.
    """),
    ])
    return


@app.cell(hide_code=True)
def _():
    exam_trap(r"""
    **$\gamma$ styrer ikke utforskningen.** Hvor ofte agenten velger tilfeldige handlinger, styres av $\epsilon$ (del 4). $\gamma$ bestemmer bare **hvor sterkt framtidige belønninger påvirker** Q-verdien (eksamen 2025, oppgave 8.4). Det samme gjelder $\alpha$: høy $\gamma$ betyr **ikke** at «de gamle Q-verdiene dominerer». Det er lav $\alpha$ som gjør at den gamle verdien beholdes.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 3.5 Regneeksempel 1: et vanlig steg

    Notatene har formelen, men ingen tallregning (Emnekart §18, hull 12). Her er én oppdatering for hånd. Agenten står på en rute, går ned og havner på en ny rute. Vi har:

    - gammel verdi $Q(S_t,A_t)=0{,}2$,
    - belønning $R_{t+1}=0$ (ingenting spesielt skjedde),
    - raden for den nye tilstanden $S_{t+1}$ i Q-tabellen er $(0{,}1;\ 0{,}6;\ 0{,}3;\ 0{,}0)$,
    - $\alpha=0{,}5$ og $\gamma=0{,}9$.

    **Steg 1: finn beste verdi videre.** $\max_AQ(S_{t+1},A)=\max(0{,}1;\ 0{,}6;\ 0{,}3;\ 0{,}0)=0{,}6$. Vi tar den **største** i raden, uansett hvilken handling agenten faktisk velger neste gang.

    **Steg 2: regn ut målet.** $\text{mål}=R_{t+1}+\gamma\max_AQ(S_{t+1},A)=0+0{,}9\cdot0{,}6=0{,}54$.

    **Steg 3: bland gammelt og nytt.**

    $$
    Q_{\text{ny}}=(1-0{,}5)\cdot0{,}2+0{,}5\cdot0{,}54=0{,}10+0{,}27=0{,}37 .
    $$

    **Kontroll med den andre formen:** $Q+\alpha(\text{mål}-Q)=0{,}2+0{,}5\cdot(0{,}54-0{,}2)=0{,}2+0{,}17=0{,}37$. Samme svar.

    Verdien gikk opp fra $0{,}2$ til $0{,}37$, fordi ruta vi kom til ser lovende ut ($0{,}6$), selv om vi ikke fikk noen belønning.

    ### 3.6 Regneeksempel 2: siste steg i en episode

    Når episoden er slutt (`done=True`), finnes det **ingen framtid**. Da er målet bare belønningen:

    $$
    \text{mål}=R_{t+1}\qquad\text{(ingen }\gamma\max\text{-ledd når episoden er slutt)}.
    $$

    **Eksempel.** Agenten står ved siden av målet, går inn på det og får $R_{t+1}=1$. Gammel verdi $Q(S_t,A_t)=0{,}5$ og $\alpha=0{,}5$.

    $$
    \text{mål}=1,\qquad Q_{\text{ny}}=(1-0{,}5)\cdot0{,}5+0{,}5\cdot1=0{,}25+0{,}5=0{,}75 .
    $$

    Faller agenten i et hull, er $R_{t+1}=0$ og episoden slutt, så målet er $0$. Da dras Q-verdien for den handlingen **ned** mot $0$.

    Notatene (s. 60) skriver det slik i koden: `td_target = reward + (0 if done else self.gamma*v_s_next)`. Med en tabell blir det:

    ```python
    def learn(Q, state, action, reward, new_state, done, alpha, gamma):
        if done:
            target = reward                                  # ingen framtid etter siste steg
        else:
            target = reward + gamma * Q[new_state].max()     # belønning nå + beste verdi videre
        Q[state, action] += alpha * (target - Q[state, action])
    ```

    Hvorfor ikke bare la $\max_AQ$ for sluttilstanden være med? I en tabell er den ofte $0$ uansett, fordi agenten aldri gjør noe derfra. Men et nevralt nett (del B) gir **alltid** et tall for hver tilstand, også for sluttilstander. Derfor må vi eksplisitt sette framtidsleddet til $0$ når `done` er sann.
    """)
    return


@app.function(hide_code=True)
def corridor_values(n_cells=5, episodes=5, alpha=1.0, gamma=0.9):
    """Q(cell, right) after each episode in a corridor where the agent always walks right.
    Entering the goal (to the right of the last cell) gives reward 1 and ends the episode."""
    q = np.zeros(n_cells)
    history = []
    for _ in range(episodes):
        for s in range(n_cells):  # cells are visited (and updated) from left to right
            if s == n_cells - 1:
                target = 1.0  # entering the goal: done, no future term
            else:
                target = 0.0 + gamma * q[s + 1]
            q[s] += alpha * (target - q[s])
        history.append(q.copy())
    return np.array(history)


@app.function(hide_code=True)
def propagation_figure():
    """Rows = episodes 1..5, columns = corridor cells + goal; colour and text = Q(cell, right)."""
    from matplotlib.patches import Rectangle

    vals = corridor_values()
    n_ep, n_cells = vals.shape
    fig = Figure(figsize=(8.4, 3.9), layout="constrained")
    ax = fig.subplots()
    grid = np.full((n_ep, n_cells + 1), np.nan)
    grid[:, :n_cells] = vals
    ax.imshow(np.where(np.isnan(grid), 0, grid), cmap="Blues", vmin=0, vmax=1.25, aspect="auto")
    for i in range(n_ep):
        for j in range(n_cells):
            v = vals[i, j]
            txt = "0" if v == 0 else f"{v:.3f}".rstrip("0").rstrip(".").replace(".", ",")
            ax.text(j, i, txt, ha="center", va="center", fontsize=11,
                    color="white" if v > 0.7 else "#0b0b0b")
        ax.add_patch(Rectangle((n_cells - 0.5, i - 0.5), 1, 1, facecolor=COLORS[3], alpha=0.55, edgecolor="white"))
        ax.text(n_cells, i, "MÅL", ha="center", va="center", fontsize=10, color="#0b0b0b", weight="bold")
    ax.set_xticks(range(n_cells + 1))
    ax.set_xticklabels([f"rute {j}" for j in range(n_cells)] + ["mål"])
    ax.set_yticks(range(n_ep))
    ax.set_yticklabels([f"etter episode {i + 1}" for i in range(n_ep)])
    ax.set_xticks(np.arange(-0.5, n_cells + 1, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n_ep, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.grid(which="major", visible=False)
    ax.tick_params(which="both", length=0)
    ax.set_title("Q(rute, høyre) i en korridor med α = 1 og γ = 0,9:\nverdien sprer seg ett steg bakover per episode")
    return fig


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 3.7 Sparsom belønning: verdien sprer seg bakover

    I tre-på-rad og Frozen Lake får agenten belønning **bare helt til slutt**. Alle andre steg gir $0$. Dette kalles **sparsom belønning** (*sparse reward*). Hvordan kan da det første trekket lære at det var lurt?

    Svaret ligger i leddet $\max_AQ(S_{t+1},A)$. Hver oppdatering «låner» verdi fra tilstanden etter. Verdien vandrer derfor **bakover** fra målet, ett steg per episode, som en stafettpinne som sendes bakover i rekka.

    Se på en korridor med fem ruter og målet til høyre. Agenten går alltid høyre, og vi bruker $\alpha=1$ og $\gamma=0{,}9$ for å gjøre tallene enkle:

    - **Episode 1:** rute 0–3 får mål $0+0{,}9\cdot0=0$. Bare rute 4 får noe: den går inn på målet og får mål $=1$.
    - **Episode 2:** rute 3 ser nå at rute 4 er verdt $1$, og får $0+0{,}9\cdot1=0{,}9$.
    - **Episode 3:** rute 2 får $0{,}9\cdot0{,}9=0{,}81$. Og så videre.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack([
        propagation_figure(),
        mo.md(r"""
    *Figur 3.* Hver rad er Q-tabellen (handlingen «høyre») etter en episode. Belønningen kommer bare ved målet, men verdien sprer seg ett steg bakover per episode. Den blir litt mindre for hvert steg bort fra målet (ganger med $\gamma=0{,}9$). Derfor peker «høyeste Q-verdi» alltid mot målet, og en grådig agent går korteste vei. Med $\alpha<1$ går spredningen saktere, fordi hver oppdatering bare tar et delvis skritt.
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
    calc_3_1 = mo.ui.number(label="Q_ny =")
    calc_3_2 = mo.ui.number(label="Q_ny =")
    quiz_3_3 = mc_quiz(
        {
            "Bare handlingen inn på målet får positiv Q-verdi; resten forblir 0": r"Riktig. Med $\gamma=0$ er målet bare $R_{t+1}$. Alle steg utenom det siste gir $R=0$, så verdien sprer seg aldri bakover. Akkurat dette så du i prosjekt 4.",
            "Agenten slutter å utforske og velger alltid samme handling": r"Utforskning styres av $\epsilon$, ikke av $\gamma$. Dette er den vanligste fellen.",
            "Agenten lærer korteste vei raskere, fordi den ikke blir distrahert av framtiden": r"Uten framtidsleddet vet ikke rutene langt fra målet at målet finnes. Agenten lærer ingen vei i det hele tatt, bortsett fra det aller siste steget.",
            "Alle Q-verdier blir 1, fordi framtiden teller fullt": r"Det er nærmere det som skjer med $\gamma=1$ (alle trygge veier blir like mye verdt). Med $\gamma=0$ teller framtiden **ikke** i det hele tatt.",
        },
        correct="Bare handlingen inn på målet får positiv Q-verdi; resten forblir 0",
    )
    quiz_3_4 = mc_quiz(
        {
            "Agenten får ingen grunn til å foretrekke den korteste veien": r"Riktig. Med $\gamma=1$ er en belønning om 20 steg like mye verdt som en om 6 steg. Alle veier som ender i målet, blir like bra (prosjekt 4).",
            "Agenten bryr seg bare om den umiddelbare belønningen": r"Det er $\gamma=0$. Med $\gamma=1$ teller framtiden **fullt**.",
            "Agenten utforsker hele tiden": r"Utforskning styres av $\epsilon$. $\gamma$ handler om hvor mye framtidige belønninger veier.",
            "Q-verdiene blir aldri oppdatert": r"De oppdateres helt fint. Det er $\alpha=0$ som stopper all læring.",
        },
        correct="Agenten får ingen grunn til å foretrekke den korteste veien",
    )
    return calc_3_1, calc_3_2, quiz_3_3, quiz_3_4


@app.cell(hide_code=True)
def _(calc_3_1):
    calc_block(
        r"""**Spørsmål 3.1.** Regn ut den nye Q-verdien. Gammel verdi $Q(S_t,A_t)=0{,}4$, belønning $R_{t+1}=0$, episoden er **ikke** slutt, og raden for den nye tilstanden er $(0{,}6;\ 0{,}1;\ 0{,}3;\ 0{,}2)$. Bruk $\alpha=0{,}2$ og $\gamma=0{,}9$.""",
        calc_3_1, 0.428, 0.0015,
        r"""
    1. Beste verdi videre: $\max(0{,}6;\ 0{,}1;\ 0{,}3;\ 0{,}2)=0{,}6$.
    2. Mål: $0+0{,}9\cdot0{,}6=0{,}54$.
    3. Ny verdi: $(1-0{,}2)\cdot0{,}4+0{,}2\cdot0{,}54=0{,}32+0{,}108=0{,}428$.

    Kontroll: $0{,}4+0{,}2\cdot(0{,}54-0{,}4)=0{,}4+0{,}028=0{,}428$.
    """,
        hint="Finn først den største verdien i raden for den nye tilstanden, og gang den med γ.",
    )
    return


@app.cell(hide_code=True)
def _(calc_3_2):
    calc_block(
        r"""**Spørsmål 3.2.** Agenten går inn på målet og får $R_{t+1}=1$, så `done=True`. Gammel verdi $Q(S_t,A_t)=0{,}6$, $\alpha=0{,}25$ og $\gamma=0{,}9$. Tabellen ble startet med tilfeldige små tall, så raden for målruta inneholder $(0{,}8;\ 0{,}1;\ 0{,}0;\ 0{,}3)$. Hva blir den nye Q-verdien?""",
        calc_3_2, 0.70, 0.0015,
        r"""
    Episoden er slutt, så det finnes ingen framtid. Raden for målruta skal **ikke** brukes.

    1. Mål: $R_{t+1}=1$.
    2. Ny verdi: $(1-0{,}25)\cdot0{,}6+0{,}25\cdot1=0{,}45+0{,}25=0{,}70$.

    Fikk du $0{,}88$? Da tok du med $\gamma\cdot0{,}8$ fra målruta: $0{,}45+0{,}25\cdot(1+0{,}72)=0{,}88$. Det er feil, fordi det ikke kommer noe etter siste steg. Dette er grunnen til at koden sjekker `done`.
    """,
        hint="Episoden er slutt (done=True). Hva skjer da med framtidsleddet?",
    )
    return


@app.cell(hide_code=True)
def _(quiz_3_3):
    quiz_block(r"**Spørsmål 3.3.** En agent i Frozen Lake trenes med $\gamma=0$. Bare målet gir belønning. Hva skjer med Q-tabellen?", quiz_3_3)
    return


@app.cell(hide_code=True)
def _(quiz_3_4):
    quiz_block(r"**Spørsmål 3.4.** Hva er ulempen med $\gamma=1$ når bare målet gir belønning?", quiz_3_4)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 4. Utforske eller utnytte? $\epsilon$-greedy

    ### 4.1 Favorittrestauranten

    Du har en favorittrestaurant. Går du **alltid** dit, får du et godt måltid hver gang, men du finner aldri ut om den nye plassen rundt hjørnet er enda bedre. Prøver du **alltid** noe nytt, spiser du mange dårlige måltider. Det lure er å gå til favoritten de fleste dagene, og av og til prøve noe nytt.

    Det er **$\epsilon$-greedy** (*epsilon-greedy*, notatene s. 59). Agenten har et tall $\epsilon\in[0,1]$, kalt **exploration factor** (utforskingsfaktor):

    - Med sannsynlighet $1-\epsilon$ velger den handlingen med **høyest Q-verdi**, $\arg\max_AQ(S_t,A)$. Det kalles **grådig** (*greedy*) valg, eller å **utnytte** (*exploit*) det den vet.
    - Med sannsynlighet $\epsilon$ velger den en **tilfeldig** handling fra hele handlingsrommet. Det er å **utforske** (*explore*).

    I praksis trekker agenten et tilfeldig tall mellom $0$ og $1$. Er det mindre enn $\epsilon$, gjør den noe tilfeldig. Ellers tar den den beste handlingen ifølge Q-tabellen.

    **Høy $\epsilon$ = mye utforsking. Lav $\epsilon$ = mye utnytting.** Formålet med $\epsilon$ er å sørge for at agenten **av og til** velger en tilfeldig handling, slik at den finner ut av ting den ellers aldri ville prøvd (eksamen 2025, oppgave 8.3).

    *En liten detalj:* den tilfeldige handlingen kan tilfeldigvis være den beste. Med $\epsilon=0{,}2$ og fire handlinger velger agenten den beste handlingen med sannsynlighet $0{,}8+0{,}2\cdot\tfrac14=0{,}85$.

    ### 4.2 Avveiningen har ingen fasit

    Valget mellom å utforske og å utnytte kalles **exploration–exploitation tradeoff**. Det ene går på bekostning av det andre. Notatene (s. 59) forklarer hvorfor det **ikke finnes en universell løsning**: utforsking betyr å prøve handlinger med **ukjent** utfall. For å vite den perfekte balansen måtte du allerede kjent utfallet av de ukjente handlingene, og da ville de ikke vært ukjente. Hva som fungerer, avhenger av miljøet og hvor mange tilstander og handlinger det har.

    **Hvorfor ikke bare $\epsilon=0$?** Da starter agenten med en Q-tabell full av nuller. `np.argmax` velger da alltid **første** handling, så agenten gjør det samme om og om igjen. Den kommer aldri til målet og får dermed aldri noen belønning å lære av. Akkurat det skrev du i prosjekt 4: *uten tilfeldige handlinger finner agenten aldri målet*.
    """)
    return


@app.function(hide_code=True)
def epsilon_schedule(eps0, decay, eps_min, n):
    """ε after 0..n updates, exactly like the notes' update_exp_factor (p. 61):
    if ε > ε_min: ε *= decay."""
    eps = [eps0]
    e = eps0
    for _ in range(n):
        if e > eps_min:
            e *= decay
        eps.append(e)
    return np.array(eps)


@app.function(hide_code=True)
def steps_to_min(eps0, decay, eps_min):
    """Number of multiplications by `decay` before ε ≤ ε_min (0 if it already is)."""
    k, e = 0, eps0
    while e > eps_min:
        e *= decay
        k += 1
    return k


@app.function(hide_code=True)
def epsilon_decay_figure(eps0, decay, eps_min):
    """ε_k = ε0 · decay^k with floor ε_min, k marked where ε first reaches ε_min."""
    k_star = steps_to_min(eps0, decay, eps_min)
    n = max(int(1.35 * k_star), 10)
    eps = epsilon_schedule(eps0, decay, eps_min, n)
    fig = Figure(figsize=(8.4, 3.6), layout="constrained")
    ax = fig.subplots()
    ax.plot(np.arange(n + 1), eps, color=COLORS[0], label="ε etter k oppdateringer")
    ax.axhline(eps_min, color=COLORS[1], linestyle="--", linewidth=1.5, label=f"ε_min = {eps_min:g}".replace(".", ","))
    ax.axvline(k_star, color=INK_MUTED, linestyle=":", linewidth=1.5)
    ax.annotate(f"ε ≤ ε_min etter k = {k_star} oppdateringer", (k_star, eps_min),
                xytext=(0.42, 0.62), textcoords="axes fraction", fontsize=10, color="#52514e",
                arrowprops=dict(arrowstyle="-", color=INK_MUTED, lw=1))
    ax.set_xlabel("antall oppdateringer k (i notatene: én per episode)")
    ax.set_ylabel("ε")
    ax.set_ylim(0, 1.05)
    ax.set_xlim(0, n)
    ax.set_title(f"ε-decay: ε₀ = {eps0:g}, decay = {decay:g}".replace(".", ","))
    ax.legend(loc="upper right", fontsize=9)
    return fig


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 4.3 $\epsilon$-decay: utforsk mye i starten, mindre etter hvert

    En mye brukt strategi er å **starte med høy $\epsilon$** (agenten vet ingenting, så den bør prøve mye) og **senke den gradvis** etter hvert som Q-verdiene blir gode. Det kalles **$\epsilon$-decay**. Notatene (s. 61) gjør det slik:

    ```python
    def update_exp_factor(self):
        if self.exp_factor > self.exp_min:
            self.exp_factor *= self.epsilon_decay
    ```

    Hver gang funksjonen kalles, ganges $\epsilon$ med `epsilon_decay` (et tall litt under $1$), men bare så lenge den er over minsteverdien `exp_min`. Etter $k$ oppdateringer er derfor

    $$
    \epsilon_k=\epsilon_0\cdot\text{decay}^k\qquad\text{(til den når }\epsilon_{\min}\text{)}.
    $$

    **Eksempel.** $\epsilon_0=1$ og decay $=0{,}9$: $1\to0{,}9\to0{,}81\to0{,}729\to\dots$, og etter $5$ oppdateringer er $\epsilon=0{,}9^5\approx0{,}590$.

    **Hvor mange oppdateringer før $\epsilon$ når $\epsilon_{\min}$?** Løs $\epsilon_0\cdot\text{decay}^k=\epsilon_{\min}$ med logaritmer (00, del 2):

    $$
    k=\frac{\ln(\epsilon_{\min}/\epsilon_0)}{\ln(\text{decay})},\quad\text{rundet opp til nærmeste hele tall.}
    $$

    Med $\epsilon_0=1$, decay $=0{,}95$ og $\epsilon_{\min}=0{,}1$: $k=\ln(0{,}1)/\ln(0{,}95)=-2{,}303/-0{,}0513\approx44{,}9$, altså $45$ oppdateringer. (Begge logaritmene er negative, så brøken blir positiv.)

    **Hvorfor beholde en liten $\epsilon>0$ etter treningen?** Notatene sier at det ofte fungerer bedre å la $\epsilon$ ligge på en liten verdi i stedet for nøyaktig $0$, fordi selv en godt trent agent kan «kjøre seg fast» og trenge et tilfeldig dytt for å komme videre. I prosjekt 4 satte du likevel $\epsilon=0$ da du **viste** den ferdige agenten. Det er også fornuftig: der ville du se nøyaktig hva den hadde lært, uten tilfeldige omveier.

    **En tommelfingerregel fra notatene:** har agenten ikke lært noe fornuftig i perioden der $\epsilon>\epsilon_{\min}$, lærer den sannsynligvis ikke noe ved å trene lenger. Da bør du heller endre noe annet, for eksempel tapsfunksjonen.

    Notatene foreslår å plotte $\epsilon$ for ulike verdier av `epsilon_decay`. Det kan du gjøre under.
    """)
    return


@app.cell(hide_code=True)
def _():
    eps_start = mo.ui.slider(0.1, 1.0, step=0.05, value=1.0, label="**Start-ε** (ε₀)", show_value=True)
    eps_decay = mo.ui.dropdown(
        options={"0,9": 0.9, "0,95": 0.95, "0,99": 0.99, "0,995": 0.995, "0,999 (notatene)": 0.999},
        value="0,99", label="**epsilon_decay**",
    )
    eps_min = mo.ui.dropdown(
        options={"0,01 (notatene)": 0.01, "0,05": 0.05, "0,1": 0.1},
        value="0,01 (notatene)", label="**epsilon_min**",
    )
    return eps_decay, eps_min, eps_start


@app.cell(hide_code=True)
def _(eps_decay, eps_min, eps_start):
    _k = steps_to_min(eps_start.value, eps_decay.value, eps_min.value)
    _half = steps_to_min(eps_start.value, eps_decay.value, eps_start.value / 2)
    mo.vstack([
        mo.hstack([eps_start, eps_decay, eps_min], justify="start", gap=2),
        epsilon_decay_figure(eps_start.value, eps_decay.value, eps_min.value),
        mo.md(rf"""
    *Figur 4.* $\epsilon$ ganges med decay-faktoren ved hver oppdatering til den når minsteverdien (stiplet). Med disse valgene halveres $\epsilon$ etter **{_half}** oppdateringer og når $\epsilon_{{\min}}$ etter **{_k}** oppdateringer. I notatenes DQN-kode oppdateres $\epsilon$ **én gang per episode**, så $k$ er da antall episoder.

    **Prøv dette:** Sammenlign decay $0{{,}}99$ og $0{{,}}999$. Hvor mange ganger flere oppdateringer trenger $0{{,}}999$? (Omtrent ti ganger så mange, fordi $\ln(0{{,}}999)$ er omtrent en tidel av $\ln(0{{,}}99)$.) Velg så notatenes verdier: start $1$ (de bruker $0{{,}}999$), decay $0{{,}}999$ og minimum $0{{,}}01$. Du får omtrent $4600$, et tall vi kommer tilbake til i del 9.
    """),
    ])
    return


@app.cell(hide_code=True)
def _():
    exam_trap(r"""
    **$\epsilon$-greedy garanterer ingenting.** Distraktorene på eksamen 2025, oppgave 8.3 var «å garantere at agenten lærer den optimale policyen uten noen gang å gjøre feil» (ingen garanti, og tilfeldige handlinger *er* ofte feil), «å tvinge agenten til alltid å velge handlingen med høyest Q-verdi» (det er det motsatte: $\epsilon$ er nettopp de gangene den **ikke** gjør det) og «å få agenten til å ignorere framtidige belønninger» (det ville vært $\gamma=0$). Ord som «alltid», «aldri» og «garantere» er nesten alltid feil.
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
    calc_4_1 = mo.ui.number(label="ε =")
    quiz_4_2 = mc_quiz(
        {
            "Lav ε: agenten utnytter det den allerede vet, og velger nesten alltid høyeste Q-verdi": r"Riktig. Lav $\epsilon$ betyr få tilfeldige handlinger.",
            "Lav ε: agenten utforsker mye og prøver nye handlinger": r"Byttet om. **Høy** $\epsilon$ gir mye utforsking.",
            "Lav ε: framtidige belønninger teller lite": r"Det er $\gamma$ som styrer hvor mye framtiden teller, ikke $\epsilon$.",
            "Lav ε: Q-verdiene oppdateres mindre ved hvert steg": r"Det er $\alpha$ (læringsraten) som bestemmer hvor store oppdateringene er.",
        },
        correct="Lav ε: agenten utnytter det den allerede vet, og velger nesten alltid høyeste Q-verdi",
    )
    quiz_4_3 = mc_quiz(
        {
            "Selv en godt trent agent kan kjøre seg fast, og et tilfeldig dytt kan hjelpe den videre": r"Riktig. Det er grunnen notatene gir (s. 59).",
            "For at Q-verdiene skal fortsette å vokse": r"$\epsilon$ påvirker hvilke handlinger som velges, ikke hvor store Q-verdiene blir.",
            "Fordi ε = 0 gjør at γ ikke virker": r"$\epsilon$ og $\gamma$ er uavhengige. $\gamma$ virker uansett hva $\epsilon$ er.",
            "Fordi en agent med ε = 0 alltid faller i hull": r"En godt trent agent med $\epsilon=0$ følger bare sin beste policy, og den kan godt være trygg. Problemet er at den kan bli stående fast i en løkke.",
        },
        correct="Selv en godt trent agent kan kjøre seg fast, og et tilfeldig dytt kan hjelpe den videre",
    )
    return calc_4_1, quiz_4_2, quiz_4_3


@app.cell(hide_code=True)
def _(calc_4_1):
    calc_block(
        r"""**Spørsmål 4.1.** En agent starter med $\epsilon_0=0{,}8$ og `epsilon_decay` $=0{,}9$. Minsteverdien er $0{,}01$. Hva er $\epsilon$ etter $5$ oppdateringer? Svar med tre desimaler.""",
        calc_4_1, 0.8 * 0.9**5, 0.0015,
        r"""
    $\epsilon_5=0{,}8\cdot0{,}9^5=0{,}8\cdot0{,}59049\approx0{,}472$.

    Den er fortsatt godt over minsteverdien $0{,}01$, så alle fem oppdateringene teller.
    """,
        hint="Gang startverdien med decay-faktoren opphøyd i antall oppdateringer.",
    )
    return


@app.cell(hide_code=True)
def _(quiz_4_2):
    quiz_block(r"**Spørsmål 4.2.** Hva betyr en **lav** verdi av $\epsilon$?", quiz_4_2)
    return


@app.cell(hide_code=True)
def _(quiz_4_3):
    quiz_block(r"**Spørsmål 4.3.** Hvorfor anbefaler notatene ofte å la $\epsilon$ ligge på en liten verdi over $0$, også etter at treningen er ferdig?", quiz_4_3)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 5. Miljø og agent i kode: Gym-API-et og tre-på-rad

    ### 5.1 Gym-API-et: to funksjoner er nok

    De fleste RL-miljøer følger oppskriften fra **OpenAI Gym** (i dag videreført som biblioteket *gymnasium*). Notatene (s. 58) viser at du bare trenger to funksjoner:

    | Kall | Hva skjer | Returnerer |
    |---|---|---|
    | `env.reset()` | Starter en ny episode («still opp brikkene på nytt») | `(initial_state, info)` |
    | `env.step(action)` | Gjør én handling («gjør et trekk og se hva som skjer») | `(state, reward, done, info)` |

    `done` er en sannhetsverdi (*boolean*) som sier om episoden er slutt. `info` er en ordbok med ekstra informasjon som vi som regel ignorerer. Med disse to kan du skrive hele RL-loopen fra figur 1:

    ```python
    state, info = env.reset()                    # start en ny episode
    done = False
    while not done:
        action = agent.choose_action(state)      # agenten velger A_t ut fra S_t
        new_state, reward, done, info = env.step(action)        # miljøet svarer med S_t+1 og R_t+1
        agent.learn(state, action, reward, new_state, done)     # oppdater Q (del 3)
        state = new_state                        # S_t+1 blir ny S_t
    ```

    I stedet for `while` kan du bruke en `for`-løkke med et maks antall steg som også stopper når `done` er sann. Det gjør notatenes DQN-kode (del 9).

    *Merk:* nyere versjoner av gymnasium returnerer **fem** verdier fra `step`: `(state, reward, terminated, truncated, info)`. Notatenes DQN-kode på s. 67 bruker den varianten. Forskjellen på `done` og `truncated` ser vi på i del 9.

    ### 5.2 Tre-på-rad som miljø

    Notatene bruker tre-på-rad som eksempel (s. 58). Brettet lagres som en tekststreng der tallene er ledige ruter:

    ```text
    '012345678'   tomt brett           0 | 1 | 2
    '0123X5678'   X i midten           3 | 4 | 5
                                       6 | 7 | 8
    ```

    For å lage miljøet trengs minst `__init__` (tomt brett, `winner=None`, `player_turn='X'`), `reset`, `step` (sett merket, sjekk vinner, bytt tur, returner ny tilstand, belønning og `done`), `check_winner` og eventuelt `render` for å tegne brettet. Spillet er slutt (`done=True`) når noen har tre på rad eller brettet er fullt. Vinneren får belønning $>0$, og ved uavgjort får begge $0$. **All belønning kommer altså i siste trekk**, så dette er sparsom belønning (del 3.7).

    ### 5.3 Agenten: en `Player` med en Q-tabell

    En agent som lærer tre-på-rad, trenger minst (s. 59): en **tag** (`'X'` eller `'O'`), en **Q-tabell** (en ordbok med tilstanden som nøkkel og én Q-verdi per handling), parametrene **$\alpha$, $\gamma$ og $\epsilon$**, og metoder for å **velge handling**, **lære** og **oppdatere $\epsilon$**.

    Notatene beskriver valget av handling i fire trinn (s. 60): (1) finn de ledige rutene; finnes ingen, returner `None`, og finnes bare én, ta den. (2) Står tilstanden ikke i Q-tabellen, legg den inn med Q-verdi $0$ for hver handling. (3) Trekk et tilfeldig tall; er det mindre enn $\epsilon$, velg en tilfeldig ledig rute. (4) Ellers velg ruta med høyest Q-verdi. Som kode for en tabell:

    ```python
    def choose_action(self, state):
        available = [i for i, s in enumerate(state) if s.isnumeric()]   # ledige ruter
        if len(available) == 0:
            return None
        if len(available) == 1:
            return available[0]
        if state not in self.Q:
            self.Q[state] = {a: 0.0 for a in available}                 # ukjent tilstand: start på 0
        if np.random.random() < self.epsilon:
            return random.choice(available)                             # utforsk
        return max(available, key=lambda a: self.Q[state][a])          # utnytt: argmax Q
    ```
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.callout(mo.md(r"""
    **En uklarhet i notatene.** Teksten på s. 60 beskriver tabellversjonen over, men koden for `choose_action` i notatene kaller `self.model.predict(...)`, som er en **nettverksvariant** (Emnekart §19, nr. 14). Det samme gjelder `learn` på s. 60, som bruker `self.train_model(...)`. Følg **teksten** når du tenker på Q-tabellen. Kodesnuttene hører egentlig hjemme i deep Q-learning, som du møter i del B.
    """), kind="neutral")
    return


@app.function(hide_code=True)
def tictactoe_q_figure():
    """The notes' Q-values for X on the empty board '012345678' (p. 61), drawn on the 3×3 board."""
    from matplotlib.patches import Rectangle

    q = [1.9331107015552194, 1.5491666935002169, 1.5605398816666645, 2.139988821719487, 2.4760838915510397,
         0.6561000000000463, 1.0237994971966147, 1.394265348233807, 1.6669174601240253]
    grid = np.array(q).reshape(3, 3)
    fig = Figure(figsize=(5.6, 4.6), layout="constrained")
    ax = fig.subplots()
    im = ax.imshow(grid, cmap="Greens", vmin=0, vmax=2.8)
    for i in range(9):
        r, c = divmod(i, 3)
        ax.text(c, r + 0.05, f"{q[i]:.3f}".replace(".", ","), ha="center", va="center", fontsize=14,
                color="white" if q[i] > 1.9 else "#0b0b0b", weight="bold" if i == 4 else "normal")
        ax.text(c - 0.42, r - 0.36, f"rute {i}", ha="left", va="center", fontsize=8,
                color="white" if q[i] > 1.9 else "#52514e")
    ax.add_patch(Rectangle((0.5, 0.5), 1, 1, fill=False, edgecolor=COLORS[1], linewidth=3))
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    ax.set_title("Q-verdier for X på tomt brett (notatene s. 61)")
    fig.colorbar(im, ax=ax, label="Q(tomt brett, rute)", shrink=0.85)
    return fig


@app.function(hide_code=True)
def tictactoe_game_figure():
    """The game walk-through behind the notes' Fig. 30 (a)-(d): board before X's move, X's chosen square marked."""
    from matplotlib.patches import Rectangle

    steps = [
        ("012345678", 4, "(a) Tomt brett\nX velger 4 (midten)"),
        ("0123XO678", 7, "(b) O har satt 5\nX velger 7"),
        ("0O23XO6X8", 6, "(c) O har satt 1\nX velger 6: to trusler"),
        ("0OO3XOXX8", 8, "(d) O har blokkert 2\nX velger 8 og vinner"),
    ]
    fig = Figure(figsize=(10.0, 3.2), layout="constrained")
    axes = fig.subplots(1, 4)
    for ax, (state, move, title) in zip(axes, steps):
        ax.set_xlim(-0.5, 2.5)
        ax.set_ylim(2.5, -0.5)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for k in (0.5, 1.5):
            ax.axhline(k, color="#c3c2b7", linewidth=2)
            ax.axvline(k, color="#c3c2b7", linewidth=2)
        for i, ch in enumerate(state):
            r, c = divmod(i, 3)
            if ch == "X":
                ax.text(c, r, "X", ha="center", va="center", fontsize=22, color=COLORS[0], weight="bold")
            elif ch == "O":
                ax.text(c, r, "O", ha="center", va="center", fontsize=22, color=COLORS[1], weight="bold")
            else:
                ax.text(c + 0.33, r + 0.33, ch, ha="center", va="center", fontsize=8, color=INK_MUTED)
        r, c = divmod(move, 3)
        ax.add_patch(Rectangle((c - 0.45, r - 0.45), 0.9, 0.9, facecolor=COLORS[2], alpha=0.25, edgecolor=COLORS[2]))
        ax.text(c, r, "X", ha="center", va="center", fontsize=22, color=COLORS[2], weight="bold", alpha=0.8)
        ax.set_title(title, fontsize=10)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.suptitle("Spillet bak figur 30 i notatene: grønn X er agentens valg (høyest Q-verdi)", fontsize=12)
    return fig


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 5.4 Les Q-tabellen: det tomme brettet

    Notatene (s. 61) laster inn Q-verdiene til en agent som har lært å spille optimalt som X, og ser på det tomme brettet `'012345678'`:

    | Rute | 0 | 1 | 2 | 3 | **4** | 5 | 6 | 7 | 8 |
    |---|---|---|---|---|---|---|---|---|---|
    | $Q$ | 1,933 | 1,549 | 1,561 | 2,140 | **2,476** | 0,656 | 1,024 | 1,394 | 1,667 |

    **Hvor setter agenten første X?** Policyen er å velge handlingen med høyest Q-verdi, $\arg\max_AQ(S,A)$. Den største er $2{,}476$ for rute 4, altså **midten**. Det er også det optimale trekket i tre-på-rad.

    Notatene ber deg se på **størrelsesforholdene**, ikke de nøyaktige tallene, fordi verdiene varierer fra trening til trening. Et eksempel: rute 3 og rute 5 er speilbilder av hverandre, så i en perfekt lært tabell skulle de vært like. Her er de $2{,}140$ og $0{,}656$. Q-verdiene er **anslag** fra erfaring, ikke eksakte sannheter.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack([
        tictactoe_q_figure(),
        mo.md(r"""
    *Figur 5.* Q-verdiene fra notatene tegnet på brettet, som figur 30a. Mørkere grønt er høyere verdi. Midten (rute 4, oransje ramme) har høyest verdi, så den grådige agenten setter første X der.
    """),
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.vstack([
        mo.md(r"""
    Notatene følger så ett helt parti (figur 30b–d). Vi tegner brettene her, slik at du kan følge med:
    """),
        tictactoe_game_figure(),
        mo.md(r"""
    *Figur 6.* (a) X starter i midten. (b) O setter en O i 5, og agentens Q-verdier peker på 7 (nederst i midten), som truer midtkolonnen. (c) O blokkerer i 1, og agenten setter X i 6. Nå truer X **to** linjer samtidig: diagonalen 2–4–6 og bunnraden 6–7–8. (d) O blokkerer diagonalen i 2, og agenten fullfører bunnraden med 8.

    Det viktigste poenget: agenten fikk **ingen belønning** før det siste trekket. Likevel visste den allerede i første trekk at midten var best. Det er fordi Q-verdiene representerer **forventet kumulativ fremtidig belønning** av å gjøre $A$ i $S$ og følge policyen etterpå (s. 61). Verdien fra seieren har spredd seg bakover gjennom mange partier, akkurat som i figur 3.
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
            "(state, reward, done, info)": r"Riktig. Ny tilstand, belønning, om episoden er slutt, og ekstra info (notatene s. 58).",
            "(initial_state, info)": r"Det er `env.reset()`, som starter en ny episode.",
            "Q-verdiene for alle handlinger": r"Miljøet vet ingenting om Q-verdier. De er agentens egne anslag.",
            "(action, reward)": r"Handlingen er det du **sender inn** til `step`. Du får tilbake det som skjedde etterpå.",
        },
        correct="(state, reward, done, info)",
    )
    quiz_5_2 = mc_quiz(
        {
            "Rute 4 (midten), fordi den har høyest Q-verdi": r"Riktig. Policyen er $\arg\max_AQ$, og $2{,}476$ er størst.",
            "Rute 5, fordi lav Q-verdi betyr lav risiko": r"Lav Q-verdi betyr lav **forventet belønning**. Agenten velger den **høyeste**, ikke den laveste.",
            "En tilfeldig rute, fordi agenten ikke får belønning før spillet er over": r"Med $\epsilon=0$ velger agenten grådig. At belønningen kommer sent, er ikke noe problem: verdien har spredd seg bakover til det tomme brettet.",
            "Rute 0, fordi hjørner alltid er best i tre-på-rad": r"Q-tabellen sier noe annet: $1{,}933<2{,}476$. Les tallene, ikke magefølelsen.",
        },
        correct="Rute 4 (midten), fordi den har høyest Q-verdi",
    )
    quiz_5_3 = mc_quiz(
        {
            "Verdien av seire har spredd seg bakover gjennom oppdateringene, via max Q i neste tilstand": r"Riktig. Hver oppdatering låner verdi fra neste tilstand, så verdien vandrer fra sluttrekket tilbake til åpningen (del 3.7).",
            "Miljøet gir små belønninger for hvert gode trekk underveis": r"I tre-på-rad er belønningen $0$ helt til spillet er over. Det er nettopp derfor dette er et godt eksempel.",
            "Fordi Q-tabellen ble startet med disse verdiene": r"Q-tabellen starter med nuller. Verdiene er **lært**.",
            "Fordi α er stor nok til at Q-verdiene vokser av seg selv": r"Q-verdier vokser ikke av seg selv. Uten en belønning et sted i kjeden ville alle forblitt $0$, uansett $\alpha$.",
        },
        correct="Verdien av seire har spredd seg bakover gjennom oppdateringene, via max Q i neste tilstand",
    )
    return quiz_5_1, quiz_5_2, quiz_5_3


@app.cell(hide_code=True)
def _(quiz_5_1):
    quiz_block(r"**Spørsmål 5.1.** Hva returnerer `env.step(action)` i Gym-API-et slik notatene beskriver det?", quiz_5_1)
    return


@app.cell(hide_code=True)
def _(quiz_5_2):
    quiz_block(r"**Spørsmål 5.2.** Med Q-verdiene i figur 5 og $\epsilon=0$: hvor setter agenten første X?", quiz_5_2)
    return


@app.cell(hide_code=True)
def _(quiz_5_3):
    quiz_block(r"**Spørsmål 5.3.** I tre-på-rad er belønningen $0$ helt til spillet er over. Hvorfor har likevel det tomme brettet Q-verdier langt over $0$?", quiz_5_3)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 6. Q-læring i praksis: et lite islandskap

    ### 6.1 Miljøet

    Nå trener vi en Q-tabell selv, i numpy. Miljøet er en **islagt innsjø** på $4\times4$ ruter, bygd som Frozen Lake fra notatene (s. 63):

    ```text
    S F F F      S = start (rute 0)      F = frossen is (trygt)
    F H F F      H = hull i isen         G = mål (rute 15)
    F F F H
    F F F G      rutene er nummerert 0–15, rad for rad
    ```

    - **Handlinger:** $0$ venstre, $1$ ned, $2$ høyre, $3$ opp (samme nummerering som Frozen Lake). Går du mot kanten, blir du stående.
    - **Belønning:** $1$ når du går inn på målet, ellers $0$. Sparsom belønning igjen.
    - **Slutt (`done`):** når du faller i et hull eller når målet. Etter $100$ steg avbryter vi episoden uansett.
    - **Deterministisk:** samme handling på samme rute gir alltid samme resultat (som `is_slippery=False` i notatene).

    Notatenes Frozen Lake har fire hull. Vår har to, slik at en nybegynner-agent faktisk finner målet innen rimelig tid. Q-tabellen er `np.zeros((16, 4))`.

    ### 6.2 Koden

    Her er hele treningen. Den følger Gym-loopen fra del 5.1, $\epsilon$-greedy fra del 4 og likn. 115 fra del 3. Legg merke til at `np.argmax` velger **første** handling (venstre) når alle Q-verdiene er like, slik som i notatene og i prosjekt 4.
    """)
    return


@app.function(hide_code=True)
def small_lake():
    """Our 4×4 lake for Part A: two holes (5 and 11), start 0, goal 15."""
    return ["SFFF", "FHFF", "FFFH", "FFFG"]


@app.function(hide_code=True)
def frozen_lake_4x4():
    """The notes' FrozenLake-v1 4×4 map (holes 5, 7, 11, 12), used for the DQN in Part B."""
    return ["SFFF", "FHFH", "FFFH", "HFFG"]


@app.function(hide_code=True)
def lake_step(rows, state, action):
    """Deterministic Frozen Lake step. Actions: 0 left, 1 down, 2 right, 3 up.
    Returns (new_state, reward, done): reward 1 on the goal, done on a hole or the goal."""
    n = len(rows)
    r, c = divmod(state, n)
    dr, dc = [(0, -1), (1, 0), (0, 1), (-1, 0)][action]
    r, c = min(max(r + dr, 0), n - 1), min(max(c + dc, 0), n - 1)  # walking into the edge: stay
    new_state = r * n + c
    tile = rows[r][c]
    if tile == "G":
        return new_state, 1.0, True
    return new_state, 0.0, tile == "H"


@app.function(hide_code=True)
def note_moment(moments, **info):
    """Keep two instructive updates for the step-by-step view: the first time the goal
    reward enters the table, and the first time value spreads one step backwards."""
    if "goal" not in moments and info["reward"] > 0:
        moments["goal"] = info
    if ("backup" not in moments and not info["done"] and info["reward"] == 0
            and info["gamma"] * info["best_next"] > 0):
        moments["backup"] = info


@app.function
def train_q_table(alpha, gamma, epsilon, episodes, seed=0, max_steps=100):
    """Tabular Q-learning on the small lake. Returns the Q-table, whether each episode
    reached the goal, and two recorded updates for the step-by-step view."""
    rows = small_lake()
    rng = np.random.default_rng(seed)
    Q = np.zeros((16, 4))                           # 16 ruter × 4 handlinger, alt starter på 0
    reached, moments = [], {}
    for episode in range(episodes):
        state = 0                                   # env.reset(): start øverst til venstre
        for step in range(max_steps):
            if rng.random() < epsilon:              # ε-greedy:
                action = int(rng.integers(4))       #   utforsk, tilfeldig handling
            else:
                action = int(np.argmax(Q[state]))   #   utnytt, høyest Q (første ved likhet)
            new_state, reward, done = lake_step(rows, state, action)    # env.step(action)
            best_next = 0.0 if done else Q[new_state].max()             # ingen framtid etter slutt
            target = reward + gamma * best_next     # målet
            old = Q[state, action]
            Q[state, action] = (1 - alpha) * old + alpha * target       # likn. 115
            note_moment(moments, episode=episode, state=state, action=action, reward=reward,
                        new_state=new_state, done=done, old=old, best_next=best_next,
                        target=target, new=Q[state, action], alpha=alpha, gamma=gamma)
            state = new_state
            if done:
                break
        reached.append(state == 15)
    return Q, np.array(reached), moments


@app.function(hide_code=True)
def greedy_path(rows, Q, max_steps=20):
    """Follow argmax Q from the start (ε = 0). Returns (path, outcome) with outcome
    'goal', 'hole' or 'stuck' (revisits a state or runs out of steps)."""
    state, path, seen = 0, [0], {0}
    for _ in range(max_steps):
        state, reward, done = lake_step(rows, state, int(np.argmax(Q[state])))
        path.append(state)
        if done:
            return path, "goal" if reward > 0 else "hole"
        if state in seen:
            return path, "stuck"
        seen.add(state)
    return path, "stuck"


@app.function(hide_code=True)
def draw_q_lake(ax, rows, Q, cmap="Blues", vmin=0.0, vmax=1.0, path=None, highlight=None, arrows=True, decimals=2):
    """Draw a 4×4 lake where each cell is split into four triangles (left, down, right, up),
    coloured and labelled by Q[state, action]. Optional greedy arrows, path and one highlighted triangle."""
    import matplotlib as mpl
    from matplotlib.patches import Polygon, Rectangle

    n = len(rows)
    cm = mpl.colormaps[cmap]
    norm = mpl.colors.Normalize(vmin=vmin, vmax=vmax)
    # Triangle corners (x = column, y = row, y pointing down) and label offsets per action.
    tri = {0: [(-0.5, -0.5), (-0.5, 0.5), (0, 0)], 1: [(-0.5, 0.5), (0.5, 0.5), (0, 0)],
           2: [(0.5, -0.5), (0.5, 0.5), (0, 0)], 3: [(-0.5, -0.5), (0.5, -0.5), (0, 0)]}
    off = {0: (-0.3, 0.0), 1: (0.0, 0.3), 2: (0.3, 0.0), 3: (0.0, -0.3)}

    def light(v):  # white text on dark triangles
        x = norm(v)
        return x > 0.65 if cmap == "Blues" else (x > 0.85 or x < 0.15)

    step = {0: (-1, 0), 1: (0, 1), 2: (1, 0), 3: (0, -1)}
    for s in range(n * n):
        r, c = divmod(s, n)
        tile = rows[r][c]
        if tile in "HG":
            color = "#52514e" if tile == "H" else COLORS[3]
            ax.add_patch(Rectangle((c - 0.5, r - 0.5), 1, 1, facecolor=color, edgecolor="white", linewidth=2,
                                   alpha=0.9 if tile == "H" else 0.7))
            ax.text(c, r, "hull" if tile == "H" else "MÅL", ha="center", va="center", fontsize=10,
                    color="white" if tile == "H" else "#0b0b0b", weight="bold")
            continue
        for a in range(4):
            v = Q[s, a]
            pts = [(c + dx, r + dy) for dx, dy in tri[a]]
            ax.add_patch(Polygon(pts, closed=True, facecolor=cm(norm(v)), edgecolor="white", linewidth=1))
            if decimals is not None:
                txt = "0" if abs(v) < 0.5 * 10 ** (-decimals) else f"{v:.{decimals}f}".replace(".", ",")
                ax.text(c + off[a][0], r + off[a][1], txt, ha="center", va="center", fontsize=7,
                        color="white" if light(v) else "#0b0b0b")
        if arrows and Q[s].max() > 0:
            dx, dy = step[int(np.argmax(Q[s]))]
            ax.annotate("", xy=(c + 0.15 * dx, r + 0.15 * dy), xytext=(c - 0.12 * dx, r - 0.12 * dy),
                        arrowprops=dict(arrowstyle="-|>", color="#0b0b0b", lw=1.6))
        if tile == "S":
            ax.text(c - 0.43, r - 0.43, "S", ha="left", va="top", fontsize=8, color="#0b0b0b", weight="bold",
                    bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.85))
    if highlight is not None:
        s, a = highlight
        r, c = divmod(s, n)
        ax.add_patch(Polygon([(c + dx, r + dy) for dx, dy in tri[a]], closed=True, fill=False,
                             edgecolor=COLORS[1], linewidth=2.5))
    if path is not None and len(path) > 1:
        xs = [p % n for p in path]
        ys = [p // n for p in path]
        ax.plot(xs, ys, color=COLORS[1], linewidth=3, alpha=0.6, zorder=5)
    ax.set_xlim(-0.5, n - 0.5)
    ax.set_ylim(n - 0.5, -0.5)
    ax.set_aspect("equal")
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels([f"kol. {c}" for c in range(n)], fontsize=8)
    ax.set_yticklabels([f"rad {r}" for r in range(n)], fontsize=8)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)


@app.function(hide_code=True)
def q_widget_figure(Q, reached, path):
    """Left: the learned Q-table on the lake with greedy arrows and greedy path.
    Right: share of training episodes that reached the goal (moving average)."""
    fig = Figure(figsize=(10.4, 4.6), layout="constrained")
    ax1, ax2 = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.05, 1]})
    draw_q_lake(ax1, small_lake(), Q, path=path)
    ax1.set_title("Q-tabellen etter treningen\n(pil = høyest Q, oransje = grådig vei fra S)", fontsize=11)
    n = len(reached)
    w = max(1, min(25, n // 4))
    ma = np.convolve(reached.astype(float), np.ones(w) / w, mode="valid")
    ax2.plot(np.arange(w, n + 1), ma, color=COLORS[0])
    ax2.set_ylim(-0.03, 1.03)
    ax2.set_xlim(0, n)
    ax2.set_xlabel("episode")
    ax2.set_ylabel(f"andel som nådde målet\n(glidende snitt over {w} episoder)")
    ax2.set_title(f"Under treningen: målet nådd i {reached.mean() * 100:.0f} % av episodene".replace(".", ","), fontsize=11)
    return fig


@app.function(hide_code=True)
def moment_markdown(m, title):
    """Step-by-step text for one recorded Bellman update."""
    names = ["venstre", "ned", "høyre", "opp"]
    a, g = m["alpha"], m["gamma"]
    if m["done"]:
        target_line = rf"Episoden er slutt (`done`), så målet er bare belønningen: $\text{{mål}}={tex(m['reward'], 0)}$."
    else:
        target_line = (rf"Beste Q-verdi på rute {m['new_state']} er ${tex(m['best_next'])}$, så "
                       rf"$\text{{mål}}={tex(m['reward'], 0)}+{tex(g, 2)}\cdot{tex(m['best_next'])}={tex(m['target'])}$.")
    return rf"""
    **{title}** (episode {m['episode'] + 1})

    Agenten står på rute {m['state']} og går **{names[m['action']]}** til rute {m['new_state']}. Belønning $R={tex(m['reward'], 0)}$.

    {target_line}

    $Q_{{\text{{ny}}}}=(1-{tex(a, 2)})\cdot{tex(m['old'])}+{tex(a, 2)}\cdot{tex(m['target'])}={tex(m['new'])}$
    """


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 6.3 Prøv selv

    Still på $\alpha$, $\gamma$, $\epsilon$ og antall episoder. Agenten trenes på nytt hver gang (det tar et øyeblikk). Hver rute er delt i fire trekanter, én per handling, med Q-verdien skrevet inn: venstre trekant er «venstre», nederste er «ned» og så videre. Mørkere blått er høyere verdi. Den svarte pilen viser handlingen med høyest Q-verdi, og den oransje linjen er veien en **grådig** agent ($\epsilon=0$) går fra start. Under figuren ser du to av oppdateringene steg for steg. $\epsilon$ holdes fast under hele treningen her, slik at du ser effekten tydelig.
    """)
    return


@app.cell(hide_code=True)
def _():
    q_alpha = mo.ui.slider(0.05, 1.0, step=0.05, value=0.5, label="**α** (læringsrate)", show_value=True)
    q_gamma = mo.ui.slider(0.0, 1.0, step=0.05, value=0.9, label="**γ** (diskontering)", show_value=True)
    q_eps = mo.ui.slider(0.0, 1.0, step=0.05, value=0.3, label="**ε** (utforsking)", show_value=True)
    q_episodes = mo.ui.slider(10, 1000, step=10, value=500, label="**Episoder**", show_value=True)
    return q_alpha, q_episodes, q_eps, q_gamma


@app.cell(hide_code=True)
def _(q_alpha, q_episodes, q_eps, q_gamma):
    _Q, _reached, _moments = train_q_table(q_alpha.value, q_gamma.value, q_eps.value, q_episodes.value)
    _path, _outcome = greedy_path(small_lake(), _Q)
    _result = {
        "goal": f"Den grådige agenten (ε = 0) når **målet på {len(_path) - 1} steg**. Korteste mulige vei er 6 steg.",
        "hole": "Den grådige agenten (ε = 0) **faller i et hull**.",
        "stuck": "Den grådige agenten (ε = 0) **kommer ikke fram**: den går i ring eller står og går inn i kanten.",
    }[_outcome]
    _m1 = (moment_markdown(_moments["goal"], "Øyeblikk 1: belønningen kommer inn i tabellen for første gang")
           if "goal" in _moments else
           "**Øyeblikk 1: belønningen kommer inn i tabellen.** Skjedde aldri: agenten nådde aldri målet, så hele tabellen er fortsatt $0$.")
    if "backup" in _moments:
        _m2 = moment_markdown(_moments["backup"], "Øyeblikk 2: verdien sprer seg ett steg bakover for første gang")
    elif q_gamma.value == 0:
        _m2 = r"**Øyeblikk 2: verdien sprer seg bakover.** Skjedde aldri: med $\gamma=0$ er målet bare $R$, og alle steg utenom det siste gir $R=0$."
    else:
        _m2 = "**Øyeblikk 2: verdien sprer seg bakover.** Skjedde aldri i denne treningen."
    mo.vstack([
        mo.hstack([q_alpha, q_gamma], justify="start", gap=2),
        mo.hstack([q_eps, q_episodes], justify="start", gap=2),
        q_widget_figure(_Q, _reached, _path),
        mo.md(r"""
    *Figur 7.* Venstre: den lærte Q-tabellen. Høyre: hvor ofte agenten nådde målet **mens den trente** (med tilfeldige handlinger). Q-verdiene og pilene viser hva den har **lært**; kurven viser hvor godt den **presterte** underveis.
    """),
        mo.callout(mo.md(_result), kind="info"),
        mo.hstack([mo.md(_m1), mo.md(_m2)], widths="equal", gap=2),
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.vstack([
        mo.md(r"""
    **Prøv dette:**

    1. Se på startverdiene ($\alpha=0{,}5$, $\gamma=0{,}9$, $\epsilon=0{,}3$, 500 episoder). Når når agenten målet for første gang? Les av Q-verdiene langs den oransje veien, fra start til mål.
    2. Sett $\epsilon=0$. Hva skjer? Prøv også $\epsilon=0{,}1$.
    3. Sett $\epsilon=1$ (bare tilfeldige handlinger). Har agenten lært noe? Hvor ofte nådde den målet under treningen? Sammenlign med $\epsilon=0{,}5$.
    4. Sett $\epsilon=0{,}3$ igjen og $\gamma=0$. Hvilke Q-verdier er ikke $0$?
    5. Sett $\gamma=1$ og $\epsilon=0{,}5$. Hva skjer med Q-verdiene, og hva gjør den grådige agenten?
    6. Sett $\gamma=0{,}9$, $\epsilon=0{,}3$ og bare 50 episoder.
    7. Sett $\alpha=0{,}05$ med 500 episoder. Sammenlign Q-verdiene med $\alpha=0{,}5$.
    """),
        mo.accordion({"Hva du bør se": mo.md(r"""
    1. Kurven til høyre er flat på $0$ i nesten 380 episoder: agenten snubler rundt uten å finne målet, og hele tabellen forblir $0$. **Øyeblikk 1** viser første gang målet nås (episode 378). Etter det går det raskt. Langs veien ned venstre kant og bortover bunnraden er verdiene $0{,}59\to0{,}66\to0{,}73\to0{,}81\to0{,}90\to1{,}00$, altså $\gamma^5,\gamma^4,\dots,\gamma^0$. Verdien har spredd seg bakover akkurat som i figur 3, og pilene peker korteste vei (6 steg).
    2. Med $\epsilon=0$ er hele tabellen $0$. `np.argmax` velger da alltid «venstre», og agenten går inn i kanten i alle 100 stegene, episode etter episode. Den får aldri noen belønning å lære av (prosjekt 4). Med $\epsilon=0{,}1$ går det heller ikke: for få tilfeldige steg til å snuble over målet på 500 episoder.
    3. Med $\epsilon=1$ har agenten lært en **perfekt** tabell: $0{,}59$ i start og $1{,}00$ ved målet. Men under treningen nådde den målet i bare 6 % av episodene, fordi den aldri brukte det den lærte. Med $\epsilon=0{,}5$ nådde den målet i 42 % av episodene. **Utforsking gir læring, utnytting gir resultater.** Det er avveiningen fra del 4.2, og grunnen til at vi bruker $\epsilon$-decay.
    4. Bare **én** verdi er ulik $0$: «høyre» fra rute 14, rett inn på målet. Med $\gamma=0$ sprer verdien seg aldri bakover, og den grådige agenten står fast i start. **Øyeblikk 2** skjer aldri.
    5. Nesten alle trygge handlinger får $Q\approx1$, uansett hvor langt fra målet de er. Også «venstre» i startruta (rett inn i kanten) får $Q\approx1$: med $\gamma=1$ koster det ingenting å vente. Den grådige agenten blir derfor stående og gå inn i kanten. **Ingen preferanse for korteste vei** (prosjekt 4).
    6. Etter 50 episoder har agenten ennå ikke funnet målet. Hele tabellen er $0$. Sparsom belønning krever tålmodighet.
    7. Med $\alpha=0{,}05$ er verdiene mye mindre (bare $0{,}12$ i start i stedet for $0{,}59$), fordi hver oppdatering bare tar et lite skritt mot målet. Pilene peker likevel riktig vei. Lav $\alpha$ lærer sakte, men stødig.
    """)}),
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 6.4 Fra prosjekt 4

    I prosjekt 4 gjorde du nøyaktig dette, bare større. I første oppgave var miljøet et enkelt $12\times12$-rutenett, så Q-tabellen var `np.zeros((144, 4))`: én rad per rute ($12\cdot12=144$) og én kolonne per handling. I andre oppgave var det et større kart over Trondheim med vann, bussfelt og busstopp. Du brukte $\epsilon$-greedy med **lineært** avtagende $\epsilon$ og $\alpha$ (i stedet for å gange med en decay-faktor), $\gamma=0{,}95$ og $0{,}98$, og 1000 og 2000 episoder.

    Du så de samme tingene som i figur 7:

    - **Q-varmekartet** viste høyere verdier nærmere målet, og veien fulgte stigende verdier.
    - **Uten tilfeldige handlinger** fant agenten aldri målet.
    - **$\gamma=0$** lærte bare rett ved målet, og **$\gamma=1$** ga ingen grunn til å velge korteste vei.
    - **Steg per episode** var en god konvergensdiagnose: på Trondheim-kartet fra 1000–2000 steg i starten til nær korteste vei på rundt 21 steg.
    - På det store kartet lærte agenten å bruke **busstoppene** (som teleporterte den nærmere målet), og `dead_allowed=True` (vann gir $-1$ og avslutter episoden) og `start_random=True` gjorde treningen tregere, men agenten mer allsidig.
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
    calc_6_1 = mo.ui.number(label="Antall Q-verdier =")
    quiz_6_2 = mc_quiz(
        {
            "Q-tabellen er bare nuller, så argmax velger alltid samme handling, og agenten får aldri belønning å lære av": r"Riktig. Uten utforsking kommer agenten aldri til målet, og en tabell med bare nuller endrer seg aldri (figur 7 med $\epsilon=0$).",
            "Fordi γ blir 0 når ε er 0": r"$\gamma$ og $\epsilon$ er to uavhengige parametre. $\gamma$ er uendret.",
            "Fordi læringsraten α automatisk settes til 0": r"$\alpha$ er uendret. Problemet er at alle målene blir $0$, så oppdateringene ikke endrer noe.",
            "Agenten finner målet, men bruker lengre vei": r"Den finner ikke målet i det hele tatt. Uten belønning har den ingenting å lære av.",
        },
        correct="Q-tabellen er bare nuller, så argmax velger alltid samme handling, og agenten får aldri belønning å lære av",
    )
    quiz_6_3 = mc_quiz(
        {
            "Fordi γ < 1 gjør at en belønning som er flere steg unna, er verdt mindre": r"Riktig. Hvert steg bort fra målet ganger verdien med $\gamma$, så $1\to0{,}9\to0{,}81\to\dots$. Derfor peker høyeste Q-verdi alltid nærmere målet.",
            "Fordi miljøet gir større belønning jo nærmere målet du er": r"Nei, alle steg utenom det siste gir belønning $0$. Forskjellene er **lært**, ikke gitt.",
            "Fordi α er større for ruter nær målet": r"$\alpha$ er den samme for alle ruter.",
            "Fordi agenten besøker rutene nær målet oftere": r"Hvor ofte en rute besøkes, påvirker hvor raskt verdien lærer, men ikke hvilken verdi den ender på. Med $\epsilon=1$ fikk vi nøyaktig $\gamma^k$ selv om agenten sjelden kom til målet.",
        },
        correct="Fordi γ < 1 gjør at en belønning som er flere steg unna, er verdt mindre",
    )
    return calc_6_1, quiz_6_2, quiz_6_3


@app.cell(hide_code=True)
def _(calc_6_1):
    calc_block(
        r"""**Spørsmål 6.1.** I første oppgave i prosjekt 4 var kartet $12\times12$ ruter, og agenten kunne gå opp, ned, venstre og høyre. Hvor mange **tall** (Q-verdier) inneholder Q-tabellen?""",
        calc_6_1, 576, 0.5,
        r"""
    Én rad per tilstand: $12\cdot12=144$ ruter. Én kolonne per handling: $4$. Tabellen er `np.zeros((144, 4))` med $144\cdot4=576$ tall.

    Svarte du $144$? Det er antall **rader** (tilstander). Hver rad har én verdi per handling.
    """,
        hint="Én rad per rute og én kolonne per handling.",
    )
    return


@app.cell(hide_code=True)
def _(quiz_6_2):
    quiz_block(r"**Spørsmål 6.2.** Hvorfor finner agenten aldri målet hvis $\epsilon=0$ fra starten av, med en Q-tabell full av nuller?", quiz_6_2)
    return


@app.cell(hide_code=True)
def _(quiz_6_3):
    quiz_block(r"**Spørsmål 6.3.** I figur 7 (og i varmekartene i prosjekt 4) blir Q-verdiene større jo nærmere målet du kommer, selv om bare målet gir belønning. Hvorfor?", quiz_6_3)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Del B: Deep Q-learning

    Foreleseren skriver at eksamen bare har **konseptuelle** spørsmål om deep reinforcement learning (notatene s. 63). Du skal ikke kunne skrive PyTorch-kode. Du skal forstå **hvorfor** vi bytter ut tabellen med et nett, **hvilke problemer** det skaper, og **hva triksene løser**. Det er der eksamenspoengene ligger: fem spørsmål i 2025.

    ## 7. Fra tabell til nevralt nett

    ### 7.1 Hvorfor tabellen ikke holder

    En Q-tabell trenger én rad for **hver** tilstand, og den vet bare noe om tilstander agenten faktisk har besøkt.

    - Frozen Lake: 16 tilstander. Helt greit.
    - Tre-på-rad: færre enn $3^9=19\,683$ brett. Fortsatt greit.
    - Sjakk: anslagsvis over $10^{40}$ stillinger. Ingen datamaskin kan lagre den tabellen, og agenten ville aldri besøkt mer enn en forsvinnende liten del.
    - Et bilde fra et kamera: astronomisk mange mulige tilstander.

    **Metafor: telefonkatalog mot taxisjåfør.** En telefonkatalog (tabellen) har bare de numrene noen har skrevet inn. Spør du etter en adresse som ikke står der, får du ingenting. En erfaren taxisjåfør (nettet) har aldri kjørt til akkurat din adresse, men kjenner byen så godt at hun gjetter en god vei likevel, fordi lignende gater oppfører seg likt.

    Det er hovedpoenget med **deep Q-learning** (notatene s. 63): i stedet for å slå opp Q-verdier i en tabell, lar vi et nevralt nett **anslå** dem, også for tilstander agenten **aldri har vært i**. Reinforcement learning med dype nett kalles **deep reinforcement learning** (DRL), og nettet kalles et **deep Q-network** (DQN).

    ### 7.2 Q-nettet for Frozen Lake

    Notatene bruker Frozen Lake med `is_slippery=False` (deterministisk). Vi må bestemme hva som går inn og hva som kommer ut:

    - **Input: one-hot med 16 tall.** Tilstanden er et rutenummer fra $0$ til $15$. Vi kunne gitt nettet tallet direkte, men rute $6$ er ikke «dobbelt så mye» som rute $3$. Derfor gjør vi tallet om til en vektor med $16$ plasser, der bare plassen for ruta er $1$ (one-hot-koding, notatbok 01, del 3.3). Rute $6$ blir $(0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0)$.
    - **Output: 4 tall, én Q-verdi per handling.** Én forward pass gir Q-verdiene for venstre, ned, høyre og opp på én gang. Agenten velger så den største (eller en tilfeldig, med $\epsilon$-greedy).
    - **I midten:** skjulte lag med $16$, $32$ og $16$ noder og ReLU. Det siste laget har **ingen** aktiveringsfunksjon, fordi en Q-verdi kan være et hvilket som helst tall. Det er regresjon (notatbok 07, del 4.5).

    Arkitekturen er altså $16\to16\to32\to16\to4$. I notatbok 07 (E12) regnet du ut at den har $1412$ parametre. Slik ser koden ut i notatene (PyTorch, s. 64). `nn.Linear` er det samme som `Dense` i Keras:

    ```python
    def preprocess_state(state, num_states):
        # num_states = env.observation_space.n   (= 16)
        onehot_vector = F.one_hot(torch.tensor(state, dtype=torch.long), num_states)
        return onehot_vector

    class MLP(nn.Module):
        def __init__(self, input, output):
            super().__init__()
            self._model = nn.Sequential(
                nn.Linear(input, 16), nn.ReLU(),     # 16 inn (one-hot) → 16
                nn.Linear(16, 32), nn.ReLU(),
                nn.Linear(32, 16), nn.ReLU(),
                nn.Linear(16, output),               # → 4 Q-verdier, ingen aktivering
            )

        def forward(self, x):
            return self._model(x.float())
    ```

    ### 7.3 Treningsmålet $y$

    Med tabellen flyttet vi én celle et lite stykke mot målet. Med et nett gjør vi det samme som i veiledet læring: vi lager et **mål** $y$ (en «fasit») og trener nettet til å treffe det. Målet er Bellman-målet fra del 3:

    $$
    \boxed{y=R_{t+1}+\gamma\max_AQ_{\text{target}}(S_{t+1},A)}\qquad\text{og }y=R_{t+1}\text{ hvis episoden er slutt (done).}
    $$

    $Q_{\text{target}}$ er en kopi av Q-nettet som vi forklarer i del 8.3. Inntil videre kan du tenke på den som «Q-nettet». Legg merke til at $\alpha$ fra tabellen er borte. Den rollen tar nå **læringsraten til optimizeren**: vi flytter ikke Q-verdien direkte, men tar et gradient descent-steg på vektene.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.callout(mo.md(r"""
    **En feil i notatene.** På s. 66 står det at målet er $R_{t+1}+\max_AQ(S_{t+1},A)$, **uten** $\gamma$ (Emnekart §19, nr. 7). Koden på samme side regner `y_train = rewards + (self.discount * next_target_q_value)`, der `discount` er $\gamma$. Riktig mål har med $\gamma$, som i boksen over.
    """), kind="neutral")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 7.4 Tapet: MSE, men bare for handlingen som ble gjort

    Nettet gir fire Q-verdier, men vi har et mål $y$ bare for **den ene** handlingen agenten faktisk gjorde. For de tre andre vet vi ingenting nytt. Derfor sammenligner vi $y$ bare med $Q(S_t,A_t)$, verdien for den utførte handlingen (notatene s. 66). De tre andre utgangene er ikke med i tapet.

    Tapet er **MSE** (notatbok 04, del 2) over en minibatch med $B$ eksempler:

    $$
    L=\frac1B\sum_{i=1}^{B}\bigl(y_i-Q(S_i,A_i)\bigr)^2 .
    $$

    (PyTorch sin `mse_loss` har ikke $\tfrac12$ foran. Formelen står ikke som likning i notatene; den er lest ut av koden.)

    **Regneeksempel med en batch på 2:**

    | Eksempel | Q-nettet gir (venstre; ned; høyre; opp) | Utført handling | Mål $y$ | Plukket ut $Q(S,A)$ | $(y-Q)^2$ |
    |---|---|---|---|---|---|
    | 1 | $(0{,}2;\ \mathbf{0{,}5};\ 0{,}1;\ 0{,}3)$ | 1 (ned) | $0{,}6$ | $0{,}5$ | $0{,}01$ |
    | 2 | $(0{,}0;\ 0{,}4;\ \mathbf{0{,}8};\ 0{,}2)$ | 2 (høyre) | $1{,}0$ | $0{,}8$ | $0{,}04$ |

    $L=\tfrac12(0{,}01+0{,}04)=0{,}025$. Resten av tallene i radene brukes ikke.

    I PyTorch gjøres utplukkingen med `torch.gather(predicted_q, 1, actions)`: for hver rad i batchen, ta kolonnen med nummeret til den utførte handlingen.

    **Se hva som har skjedd:** DQN er **veiledet regresjon** der «fasiten» $y$ lages av agenten selv, fra belønningen og sitt eget anslag for neste tilstand. Gradienten regnes ut med backpropagation, og vektene oppdateres med den samme gradient-løkken som i notatbok 02 og 07. Det er det eneste nye. Men det at fasiten lages av nettet selv, skaper problemer. Det er neste del.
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
            "Nettet kan anslå Q-verdier også for tilstander agenten aldri har besøkt": r"Riktig. Det er hovedpoenget i notatene (s. 63). En tabell vet ingenting om tilstander den ikke har sett.",
            "Nettet trenger ingen belønning for å lære": r"Nettet trenger belønning akkurat som tabellen. Målet $y$ bygger på $R_{t+1}$.",
            "Nettet gjør diskonteringsfaktoren γ unødvendig": r"$\gamma$ står fortsatt i målet $y$. (Dette var en distraktor på eksamen 2025, oppgave 9.3.)",
            "Nettet gir alltid eksakte Q-verdier": r"Et nett er en **funksjonsapproksimator**: det gir anslag, og treningen kan være ustabil (del 8).",
        },
        correct="Nettet kan anslå Q-verdier også for tilstander agenten aldri har besøkt",
    )
    calc_7_2 = mo.ui.number(label="L =")
    quiz_7_3 = mc_quiz(
        {
            "For hvert eksempel i batchen plukker den ut Q-verdien for handlingen som faktisk ble gjort": r"Riktig. Det er bare for den handlingen vi har et mål $y$.",
            "Den velger handlingen med høyest Q-verdi i hver tilstand": r"Det ville vært `max` eller `argmax`. `gather` plukker ut den **utførte** handlingen, også når den var tilfeldig (utforsking).",
            "Den samler erfaringer i replay bufferet": r"Bufferet fylles med `replay_buffer.add(...)`. `gather` er en tensoroperasjon i `learn()`.",
            "Den kopierer vektene til target-nettet": r"Det gjør `update_target_network()` (del 9).",
        },
        correct="For hvert eksempel i batchen plukker den ut Q-verdien for handlingen som faktisk ble gjort",
    )
    return calc_7_2, quiz_7_1, quiz_7_3


@app.cell(hide_code=True)
def _(quiz_7_1):
    quiz_block(r"**Spørsmål 7.1.** Hva er den viktigste fordelen med et Q-nett fremfor en Q-tabell?", quiz_7_1)
    return


@app.cell(hide_code=True)
def _(calc_7_2):
    calc_block(
        r"""**Spørsmål 7.2.** En batch har tre eksempler. Regn ut DQN-tapet (MSE uten $\tfrac12$). Svar med fire desimaler.

    | Eksempel | Q-nettet gir (venstre; ned; høyre; opp) | Utført handling | Mål $y$ |
    |---|---|---|---|
    | 1 | $(0{,}1;\ 0{,}4;\ 0{,}2;\ 0{,}0)$ | 1 (ned) | $0{,}5$ |
    | 2 | $(0{,}3;\ 0{,}0;\ 0{,}6;\ 0{,}1)$ | 0 (venstre) | $0{,}0$ |
    | 3 | $(0{,}2;\ 0{,}2;\ 0{,}9;\ 0{,}4)$ | 2 (høyre) | $1{,}0$ |
    """,
        calc_7_2, 0.11 / 3, 0.0006,
        r"""
    Plukk ut verdien for den **utførte** handlingen i hver rad:

    | Eksempel | $Q(S,A)$ | $y$ | $(y-Q)^2$ |
    |---|---|---|---|
    | 1 | $0{,}4$ (ned) | $0{,}5$ | $0{,}01$ |
    | 2 | $0{,}3$ (venstre) | $0{,}0$ | $0{,}09$ |
    | 3 | $0{,}9$ (høyre) | $1{,}0$ | $0{,}01$ |

    $L=\tfrac13(0{,}01+0{,}09+0{,}01)=\tfrac{0{,}11}{3}\approx0{,}0367$.

    Brukte du den **største** verdien i rad 2 ($0{,}6$)? Da fikk du $0{,}36$ i stedet for $0{,}09$. Men agenten gikk **venstre** (kanskje som en tilfeldig, utforskende handling), og det er den handlingen målet gjelder.
    """,
        hint="Bruk Q-verdien for handlingen som ble gjort, ikke den største i raden.",
    )
    return


@app.cell(hide_code=True)
def _(quiz_7_3):
    quiz_block(r"**Spørsmål 7.3.** Hva gjør `y_pred = torch.gather(predicted_q, 1, actions)` i notatenes `learn()`?", quiz_7_3)
    return


@app.function(hide_code=True)
def mlp_init(seed, sizes=(16, 16, 32, 16, 4)):
    """The notes' Q-network 16→16→32→16→4 in numpy: list of (W, b) with He-initialised W."""
    rng = np.random.default_rng(seed)
    return [(rng.normal(0, np.sqrt(2 / m), (m, n)), np.zeros(n)) for m, n in zip(sizes[:-1], sizes[1:])]


@app.function(hide_code=True)
def mlp_forward(params, X):
    """Forward pass with ReLU in the hidden layers and no activation on the output (Q-values).
    Returns the output and the list of layer activations needed for backprop."""
    acts, h = [X], X
    for i, (W, b) in enumerate(params):
        z = h @ W + b
        h = np.maximum(z, 0) if i < len(params) - 1 else z
        acts.append(h)
    return h, acts


@app.function(hide_code=True)
def mlp_backward(params, acts, dout):
    """Backpropagation: gradients (dW, db) for every layer, given dL/d(output)."""
    grads, d = [], dout
    for i in reversed(range(len(params))):
        W, _ = params[i]
        grads.append((acts[i].T @ d, d.sum(axis=0)))
        if i > 0:
            d = (d @ W.T) * (acts[i] > 0)
    return grads[::-1]


@app.function(hide_code=True)
def copy_params(params):
    return [(W.copy(), b.copy()) for W, b in params]


@app.function(hide_code=True)
def chase_demo(seed=4, state=10, action=1, next_state=14, gamma=0.95, lr=0.05, n=60, target_every=None):
    """Repeatedly push Q(state, action) towards y = γ·max Q(next_state, ·) with plain gradient descent.
    target_every=None: y comes from the same network (moving target).
    target_every=k: y comes from a frozen copy that is refreshed every k steps (target network)."""
    eye = np.eye(16)
    q = mlp_init(seed)
    target = copy_params(q)
    qs, ys, dq_first = [], [], None
    for k in range(n):
        source = q if target_every is None else target
        y = gamma * mlp_forward(source, eye[[next_state]])[0].max()
        out, acts = mlp_forward(q, eye[[state]])
        qs.append(out[0, action])
        ys.append(y)
        dout = np.zeros_like(out)
        dout[0, action] = 2 * (out[0, action] - y)
        before = mlp_forward(q, eye)[0] if k == 0 else None
        for (W, b), (gW, gb) in zip(q, mlp_backward(q, acts, dout)):
            W -= lr * gW
            b -= lr * gb
        if k == 0:
            dq_first = mlp_forward(q, eye)[0] - before  # change in all 16×4 Q-values after one step
        if target_every and (k + 1) % target_every == 0:
            target = copy_params(q)
    return np.array(qs), np.array(ys), dq_first


@app.function(hide_code=True)
def sharing_and_target_figure():
    """(a) ΔQ for all 64 state–action pairs after ONE gradient step on Q(10, ned).
    (b) Q(10, ned) chasing its target y with and without a target network."""
    q_live, y_live, dq = chase_demo()
    q_tn, y_tn, _ = chase_demo(target_every=15)
    fig = Figure(figsize=(10.8, 4.6), layout="constrained")
    ax1, ax2 = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1, 1.15]})
    m = float(np.abs(dq).max())
    draw_q_lake(ax1, frozen_lake_4x4(), dq, cmap="RdBu", vmin=-m, vmax=m, highlight=(10, 1), arrows=False, decimals=3)
    ax1.set_title("(a) Endring i ALLE Q-verdier etter ett steg\nsom bare skulle endre Q(rute 10, ned)", fontsize=11)
    steps = np.arange(len(q_live))
    ax2.plot(steps, y_live, color=COLORS[1], linestyle="--", label="mål y, uten target network")
    ax2.plot(steps, q_live, color=COLORS[1], label="Q(10, ned), uten target network")
    ax2.plot(steps, y_tn, color=COLORS[0], linestyle="--", label="mål y, med target network (kopi hvert 15. steg)")
    ax2.plot(steps, q_tn, color=COLORS[0], label="Q(10, ned), med target network")
    ax2.set_xlabel("treningssteg")
    ax2.set_ylabel("verdi")
    ax2.set_title("(b) Å jage et mål som flytter seg", fontsize=11)
    ax2.legend(loc="lower right", fontsize=8.5)
    return fig, dq, (q_live, y_live, q_tn, y_tn)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 8. Hvorfor DQN er vanskelig, og triksene som hjelper

    Notatene advarer (s. 64): trener du nettet fra del 7 rett fram, er sannsynligheten stor for at det går dårlig. Grunnen er forskjellen mellom en tabell og et nett.

    ### 8.1 Vektdeling: én endring flytter mange verdier

    I tabellen endrer en oppdatering av $Q(10,\text{ned})$ **bare** den ene cellen. Alt annet står stille.

    I et nett finnes ingen egen celle for $Q(10,\text{ned})$. Alle 64 Q-verdiene regnes ut fra **de samme vektene**. Vil vi endre én prediksjon, må vi endre vektene, og da endres også de andre prediksjonene (notatene s. 64). Det kalles **vektdeling** (*weight sharing*), og det er akkurat den utfordringen eksamen 2025, oppgave 9.3 spør om: *å oppdatere én Q-verdi i nettverket endrer også mange andre Q-verdier.*

    Vektdelingen er også det som gjør at nettet kan **generalisere** til tilstander det aldri har sett (del 7.1). Fordelen og problemet er to sider av samme sak.

    ### 8.2 Moving target: å jage sin egen skygge

    Husk målet: $y=R+\gamma\max_AQ(S_{t+1},A)$. Hvis $y$ regnes ut med **det samme nettet** som vi trener, skjer følgende: vi justerer vektene for å flytte $Q(S_t,A_t)$ mot $y$. Men vektene er delt, så også $Q(S_{t+1},\cdot)$ flytter seg, og dermed flytter $y$ seg. Nettet trener mot et **bevegelig mål** (*moving target*).

    **Metafor:** det er som å jage sin egen skygge. Hver gang du tar et skritt mot den, flytter den seg. Notatene gir en parallell til veiledet læring: det er som om noen endret $y$-verdiene i treningsdataene **mens** du trente. Den vanligste konsekvensen er **ustabil trening**.

    Figuren under viser begge deler i et lite numpy-nett med samme arkitektur som notatenes ($16\to16\to32\to16\to4$). Vi tar gradient descent-steg for å flytte $Q(10,\text{ned})$ mot målet $y=\gamma\max_AQ(14,A)$.
    """)
    return


@app.cell(hide_code=True)
def _():
    _fig, _dq, (_ql, _yl, _qt, _yt) = sharing_and_target_figure()
    _n_changed = int((np.abs(_dq) > 1e-9).sum())
    mo.vstack([
        _fig,
        mo.md(rf"""
    *Figur 8.* (a) Etter **ett** gradient descent-steg som bare skulle flytte $Q(10,\text{{ned}})$ (oransje ramme), har **{_n_changed} av 64** Q-verdier endret seg. Blått er opp, rødt er ned. Også verdiene i rute 14, som målet $y$ hentes fra, har flyttet seg. Det er vektdeling. (Vi tegner hull og mål som grå og gule ruter, men nettet gir Q-verdier for dem også.)

    (b) **Uten** target network (oransje) jager $Q(10,\text{{ned}})$ et mål som stadig flytter seg: $y$ starter på ${tex(_yl[0])}$, men hver gang $Q$ dyttes opp, dyttes $y$ med, og ender på ${tex(_yl[-1])}$. **Med** target network (blått) står målet helt stille i 15 steg om gangen. $Q$ rekker å nå det, og først da flyttes målet (trappetrinnene). Hvert trinn er et vanlig, stabilt regresjonsproblem.

    Her er det bare én overgang, så begge variantene ender på omtrent samme sted. Med tusenvis av overganger som drar i de samme vektene, kan et mål som flytter seg hele tiden gi svingninger og trening som aldri faller til ro. Det er det target network skal hindre.
    """),
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 8.3 Target network: et frossent fasitark

    Løsningen er et ekstra nett, **target network** (notatene s. 64–65). Det er en **kopi** av Q-nettet som oppdateres **sjeldnere**, ved at vi med jevne mellomrom kopierer vektene fra Q-nettet over i det (i notatene hvert 10. steg, `target_update_frequency=10`).

    - **Q-nettet** velger handlinger og er det som trenes.
    - **Target-nettet** brukes bare til å regne ut $\max_AQ_{\text{target}}(S_{t+1},A)$ i målet $y$.

    **Metafor:** i stedet for å jage skyggen din, tar du et bilde av hvor den er, og går mot bildet. Bildet flytter seg ikke. Etter en stund tar du et nytt bilde. Notatene kaller target-nettet «en mer konservativ versjon av Q-nettverket».

    **Hva det løser:** det holder **målverdiene stabile** under læringen (eksamen 2025, oppgave 9.1).
    """)
    return


@app.cell(hide_code=True)
def _():
    exam_trap(r"""
    Target network handler om **stabile mål**, og ingenting annet. Distraktorene på eksamen 2025, oppgave 9.1 var: «sørge for at agenten alltid utforsker ved å legge til tilfeldig støy» (utforsking er $\epsilon$ sin jobb), «garantere at nettverket aldri overtilpasser replay-bufferet» (ingen garanti, og det er ikke formålet) og «la agenten beregne neste handling uten å bruke policyen» (handlingene velges fortsatt av Q-nettet).
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 8.4 Replay buffer: en stokket dagbok

    Tenk på stegene i én episode: rute 0, så 4, så 8, så 9 ... To steg etter hverandre er nesten like. Trener vi nettet på stegene i den rekkefølgen de skjer, er treningseksemplene sterkt **korrelerte** (de ligner hverandre). Det er som å lese ett kapittel i læreboka ti ganger på rad: du blir god på det kapitlet og glemmer de andre. Nettet **overtilpasser seg de nyeste erfaringene**.

    Løsningen er en **replay buffer** (notatene s. 65). I stedet for å lære av hvert steg med en gang, lagrer agenten hver overgang i et minne:

    $$
    (\text{state},\ \text{action},\ \text{reward},\ \text{next\_state},\ \text{done})
    $$

    Under treningen **trekkes en tilfeldig minibatch** fra minnet. Det gjør treningseksemplene **mindre korrelerte**, så nettet ikke overtilpasser seg det som nettopp skjedde (eksamen 2025, oppgave 9.2). En bonus: hver erfaring kan brukes flere ganger.

    **Metafor:** en dagbok der du skriver ned alt som skjer. Når du skal lære av den, stokker du sidene og leser en tilfeldig håndfull, ikke bare de siste.

    I Python kan bufferet være en liste eller en `deque`, og minibatchen trekkes med `random.sample` (eksamen 2025, oppgave 10.4):

    ```python
    import random
    from collections import deque

    buffer = deque(maxlen=1000)            # replay_size: de eldste forsvinner når bufferet er fullt
    buffer.append((state, action, reward, next_state, done))
    batch = random.sample(buffer, k=32)    # 32 tilfeldige overganger, ingen trukket to ganger
    ```

    `random.sample(populasjon, k)` trekker `k` **forskjellige** elementer tilfeldig. Til sammenligning henter `np.take(buffer, 32)` bare ett enkelt element på en fast plass (indeks 32), altså verken tilfeldig eller en minibatch, og `buffer.sort()` sorterer lista og returnerer `None`.
    """)
    return


@app.cell(hide_code=True)
def _():
    exam_trap(r"""
    Replay buffer handler om **dekorrelasjon**. Distraktorene på eksamen 2025, oppgave 9.2: «forhindrer catastrophic forgetting ved å sikre at nettverket **aldri** ser gamle overganger på nytt» (motsatt: bufferet **gjenbruker** gamle overganger), «**garanterer** at hvert state–action-par samples like mange ganger» (trekningen er tilfeldig, og bufferet inneholder bare det agenten faktisk har opplevd) og «gjør utforskning **unødvendig**» (bufferet kan bare inneholde det agenten har prøvd, så utforsking trengs fortsatt).
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 8.5 Catastrophic forgetting: å glemme det man kunne

    Et kjent fenomen i RL (notatene s. 64): nettet lærer å løse oppgaven og får høy belønning en stund. Så **kollapser belønningen plutselig**, og nettet gjør dårlige valg igjen, **selv om både læringsraten og $\epsilon$ er lave**. Syklusen kan gjenta seg uansett hvor lenge du trener. Det kalles **catastrophic forgetting**.

    Hvorfor? Nettet overtilpasser seg de **nyeste** hendelsene. Lærdom fra langt tilbake (kanskje fra da agenten gjorde det riktig) forsvinner i nye vektoppdateringer. Notatene sier at nettet «glemmer i takt med at det lærer».

    **Metafor:** du pugger det siste kapitlet før eksamen så intenst at du glemmer de første kapitlene du kunne godt.

    Notatene sier at problemene med at det **samme nettet** både representerer policyen og oppdateres underveis, og at nettet **overtilpasser seg nylige hendelser**, kan løses med de to triksene over: **target network** og **replay buffer**. Bufferet blander gamle og nye erfaringer, slik at det gamle ikke glemmes så lett.

    ### 8.6 Tapet følger ikke belønningen

    I veiledet læring betyr et fallende tap at modellen blir bedre. **I Q-læring er det ikke slik** (eksamen 2024, oppgave 33). To grunner:

    - **Målene lages av agenten selv og endrer seg.** Når agenten når målet for første gang, dukker det opp nye, store mål ($y\approx1$) som nettet ikke har lært ennå. Tapet **hopper opp**, selv om agenten nettopp ble bedre.
    - **En agent som aldri lykkes, kan ha lite tap.** Får den aldri belønning, er nesten alle mål $y\approx0$. Det er lett å treffe, så tapet blir lite, selv om agenten er elendig.

    Svaret på eksamen var derfor: *det er ikke nødvendigvis en sammenheng mellom tapet i agentens trening og belønningen agenten mottar fra miljøet.* Du ser det i figur 11 i del 9.

    ### 8.7 Reward hacking: agenten gjør det du belønner, ikke det du mener

    Dette står **ikke** i notatene (Emnekart §18, hull 6), men ble testet på eksamen 2025, oppgave 9.4.

    **Reward hacking** betyr at agenten finner en måte å få høy belønning på som designeren **ikke mente**. Den **utnytter svakheter i hvordan belønningen er definert**. Agenten er ikke «slem» eller «dum»; den gjør nøyaktig det belønningen ber om.

    **Eksempel 1: vaskeroboten.** En robot får belønning for å «ikke se noe skitt». Den lærer å dekke til sitt eget kamera. Ingen skitt å se, full belønning, skittent gulv.

    **Eksempel 2: vår egen innsjø.** Vi vil at agenten skal holde seg unna hullene, og gir derfor $+0{,}1$ for hvert steg den «overlever», og $1$ for målet. Vi prøvde det i islandskapet fra del 6: agenten lærte å bli stående i startruta og gå inn i kanten i alle 100 stegene. Det gir $100\cdot0{,}1=10$ poeng, mye mer enn de $5\cdot0{,}1+1=1{,}5$ poengene den ville fått ved å gå korteste vei (6 steg) til målet. Belønningen sa «overlev lenge», ikke «kom deg til målet».

    **Hva det ikke er:** tilfeldighet, for lav læringsrate, at agenten «bare kan lære av umiddelbare belønninger», eller at oppdateringsregelen fjerner framtiden. Feilen ligger i **belønningsfunksjonen**. Løsningen er å designe belønningen nøye og å **se på** hva agenten faktisk gjør, slik notatene anbefaler med den siste kodesnutten på s. 68.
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
            "Den gjør at målverdiene y ikke endrer seg for hvert eneste treningssteg": r"Riktig. Target-nettet er frosset mellom kopieringene, så målet står stille (figur 8 b).",
            "Den gjør at agenten utforsker mer": r"Utforsking styres av $\epsilon$. Target-nettet påvirker bare hvordan målet $y$ regnes ut.",
            "Den lagrer gamle erfaringer så de kan brukes om igjen": r"Det er replay bufferet.",
            "Den velger handlingene agenten gjør i miljøet": r"Handlingene velges av **Q-nettet** (med $\epsilon$-greedy). Target-nettet brukes bare i målet.",
        },
        correct="Den gjør at målverdiene y ikke endrer seg for hvert eneste treningssteg",
    )
    quiz_8_2 = mc_quiz(
        {
            "Treningseksemplene blir mindre korrelerte, fordi minibatchen trekkes tilfeldig fra mange gamle og nye overganger": r"Riktig. Påfølgende steg ligner hverandre; tilfeldig trekning bryter opp den avhengigheten.",
            "Agenten slipper å utforske, fordi bufferet allerede inneholder alt": r"Bufferet inneholder bare det agenten **har gjort**. Uten utforsking blir det fullt av de samme overgangene.",
            "Nettet ser aldri samme overgang to ganger": r"Motsatt: bufferet gjør det mulig å **gjenbruke** overganger mange ganger.",
            "Target-nettet trenger ikke lenger å oppdateres": r"Replay buffer og target network løser to forskjellige problemer og brukes sammen.",
        },
        correct="Treningseksemplene blir mindre korrelerte, fordi minibatchen trekkes tilfeldig fra mange gamle og nye overganger",
    )
    quiz_8_3 = mc_quiz(
        {
            "Reward hacking: agenten utnytter en svakhet i hvordan belønningen er definert": r"Riktig. Belønningen sa «kjør gjennom sjekkpunkter», ikke «fullfør løpet». Agenten gjør det som belønnes.",
            "Catastrophic forgetting: agenten har glemt hvordan man fullfører løpet": r"Catastrophic forgetting er at belønningen **kollapser** etter at agenten har lært. Her får agenten **høy** belønning hele tiden.",
            "Moving target: målet y flytter seg under treningen": r"Moving target gir ustabil trening, ikke en bestemt uønsket strategi med høy belønning.",
            "For lav ε: agenten har ikke utforsket nok til å finne mållinjen": r"Problemet er ikke at agenten mangler kunnskap. Den har funnet noe som gir **mer** belønning enn det designeren ville.",
        },
        correct="Reward hacking: agenten utnytter en svakhet i hvordan belønningen er definert",
    )
    quiz_8_4 = mc_quiz(
        {
            "Alle Q-verdiene regnes ut fra de samme vektene, så en vektendring påvirker mange av dem": r"Riktig. Det er vektdeling (figur 8 a), og det er grunnen til moving target.",
            "Nettet oppdaterer alle 64 Q-verdier med vilje, for å spare tid": r"Det er ikke et valg. Vi **vil** bare endre én verdi, men et nett har ingen egen celle for den.",
            "Fordi γ sprer endringen til naboene": r"$\gamma$ står i målet, ikke i vektoppdateringen. Endringen sprer seg fordi vektene er delt.",
            "Fordi replay bufferet kopierer oppdateringen til alle tilstander": r"Bufferet lagrer bare overganger. Det endrer ingen Q-verdier.",
        },
        correct="Alle Q-verdiene regnes ut fra de samme vektene, så en vektendring påvirker mange av dem",
    )
    return quiz_8_1, quiz_8_2, quiz_8_3, quiz_8_4


@app.cell(hide_code=True)
def _(quiz_8_1):
    quiz_block(r"**Spørsmål 8.1.** Hvordan hjelper target network mot «moving target»?", quiz_8_1)
    return


@app.cell(hide_code=True)
def _(quiz_8_2):
    quiz_block(r"**Spørsmål 8.2.** Hva er hovedgevinsten ved å trekke minibatcher tilfeldig fra en replay buffer i stedet for å trene på hvert steg i rekkefølge?", quiz_8_2)
    return


@app.cell(hide_code=True)
def _(quiz_8_3):
    quiz_block(r"**Spørsmål 8.3.** I et bilspill får en agent poeng for å kjøre gjennom sjekkpunkter, og sjekkpunktene dukker opp igjen etter en stund. Agenten lærer å kjøre i ring gjennom de samme sjekkpunktene i stedet for å fullføre løpet. Hva er dette?", quiz_8_3)
    return


@app.cell(hide_code=True)
def _(quiz_8_4):
    quiz_block(r"**Spørsmål 8.4.** I figur 8 a endret ett gradient descent-steg nesten alle Q-verdiene, selv om vi bare ville endre $Q(10,\text{ned})$. Hvorfor?", quiz_8_4)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 9. Hele DQN-løkken

    Nå setter vi bitene sammen slik notatene gjør (s. 65–67). Du trenger ikke kunne skrive koden, men du bør kunne **lese** den og si hva hver linje gjør.

    ### 9.1 Agenten og hyperparametrene

    Notatenes `DQNAgent` (s. 65) har disse standardverdiene:

    | Parameter | Verdi | Betyr |
    |---|---|---|
    | `epsilon` | $0{,}999$ | Start-$\epsilon$: nesten bare tilfeldige handlinger i starten |
    | `epsilon_min` | $0{,}01$ | Minste $\epsilon$ |
    | `epsilon_decay` | $0{,}999$ | $\epsilon$ ganges med dette én gang per episode |
    | `discount` | $0{,}95$ | $\gamma$ |
    | `batch_size` | $32$ | Antall overganger per minibatch |
    | `target_update_frequency` | $10$ | Kopier vektene til target-nettet hvert 10. steg |
    | `learning_rate` | $0{,}001$ | Læringsraten til optimizeren |
    | `replay_size` | $1000$ | Hvor mange overganger bufferet holder |

    I tillegg setter agenten `criterion = torch.nn.functional.mse_loss` (tapet fra del 7.4), lager `q_network` og en `target_network` som starter som en eksakt kopi (`load_state_dict`), og velger optimizeren `torch.optim.Adam`.

    ### 9.2 `learn()`: én treningsrunde

    Funksjonen som trener Q-nettet (s. 66), med kommentarer:

    ```python
    def learn(self):
        # 1. Trekk en tilfeldig minibatch fra replay bufferet
        states, actions, rewards, next_states, dones = self.replay_buffer.sample(self.batch_size)

        with torch.no_grad():                     # målet skal ikke trenes, bare regnes ut
            # 2. Beste Q-verdi i neste tilstand, fra TARGET-nettet
            next_target_q_value = self.target_network(next_states).max(dim=1, keepdim=True).values
            # 3. Ingen framtid når episoden er slutt
            next_target_q_value = torch.where(dones, torch.zeros_like(next_target_q_value), next_target_q_value)
            # 4. Bellman-målet: y = R + γ · max Q_target(S', A)
            y_train = rewards + (self.discount * next_target_q_value)

        # 5. Q-nettets verdi for den UTFØRTE handlingen (også om den var tilfeldig)
        predicted_q = self.q_network(states)
        y_pred = torch.gather(predicted_q, 1, actions)

        # 6. MSE-tap, backpropagation og ett optimizer-steg
        self.optimizer.zero_grad()
        loss = self.criterion(y_train, y_pred)
        loss.backward()
        self.optimizer.step()
    ```

    Hvert steg kjenner du igjen: tilfeldig minibatch (8.4), target-nettet i målet (8.3), `done` gir ingen framtid (3.6), $\gamma$ i målet (7.3), `gather` (7.4), og til slutt den vanlige treningsløkken fra notatbok 07: nullstill gradientene, regn ut tapet, backpropagation, oppdater vektene.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.callout(mo.md(r"""
    **En uklarhet i notatene.** Teksten under `learn()` på s. 66 sier at optimizeren «tidligere ble valgt til å være SGD». Men koden på s. 65 bruker `torch.optim.Adam` (Emnekart §19, nr. 8). Følg koden: det er **Adam**. Begge er varianter av gradient descent; Adam justerer steglengden for hver vekt automatisk.
    """), kind="neutral")
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 9.3 Hovedløkken

    Slik kjører notatene RL-loopen med DQN-agenten (s. 67), litt forkortet (vi har fjernet utskrift og logging). Kommentarene er våre:

    ```python
    env = gym.make("FrozenLake-v1", map_name="4x4", is_slippery=False, render_mode="rgb_array")
    agent = DQNAgent(env)

    max_steps = 50
    episodes = 3000
    total_steps = 0

    for ep in range(episodes):                                   # ytre løkke: episoder
        state, _ = env.reset()
        state = preprocess_state(state, env.observation_space.n) # one-hot
        done = False
        truncated = False

        for step in range(max_steps):                            # indre løkke: steg
            total_steps += 1
            action = agent.select_action(state)                  # ε-greedy med Q-nettet

            next_state, reward, done, truncated, _ = env.step(action)
            next_state = preprocess_state(next_state, env.observation_space.n)

            agent.replay_buffer.add(state, action, reward, next_state, done)   # skriv i dagboka
            if agent.replay_buffer.size > agent.batch_size:      # lær først når det finnes nok data
                agent.learn()
                if total_steps % agent.target_update_frequency == 0:
                    agent.update_target_network()                # kopier vektene hvert 10. steg

            state = next_state
            if done or truncated:
                break

        agent.update_epsilon()                                   # ε-decay én gang per episode
    ```

    **`done` mot `truncated`.** Nyere gymnasium skiller mellom to måter en episode kan slutte på:

    - **`done`** (også kalt *terminated*): episoden er **naturlig slutt** i miljøet. Agenten falt i et hull eller nådde målet. Det finnes ingen framtid, så framtidsleddet i målet skal være $0$.
    - **`truncated`**: episoden ble **avbrutt** fordi den nådde en **steggrense** (Frozen Lake avbryter etter 100 steg). Agenten står på helt vanlig is og kunne fortsatt. Tilstanden er ikke en sluttilstand.

    Begge avslutter løkka (`if done or truncated: break`), men det er bare `done` som lagres i bufferet og brukes til å fjerne framtidsleddet. Et avbrudd på grunn av tid skal ikke lære agenten at ruta den sto på, er «verdiløs».

    **Rekkefølgen i løkka**, kort: velg handling → ta et steg → lagre overgangen → lær (hvis bufferet har mer enn `batch_size` overganger) → kopier til target-nettet hvert 10. steg → gå videre → etter episoden: oppdater $\epsilon$.

    ### 9.4 Tell oppdateringene

    Fordi bufferet aldri tømmes, øker størrelsen med $1$ per steg (opp til `replay_size`). Betingelsen `replay_buffer.size > batch_size` med `batch_size = 32` er derfor sann fra og med **steg 33**.

    **Eksempel:** etter $200$ steg totalt er `learn()` kalt for stegene $33,34,\dots,200$, altså $200-32=168$ ganger. Target-nettet oppdateres når `total_steps` er delelig med $10$ **og** vi er inne i `if`-blokken: stegene $40,50,\dots,200$, altså $17$ ganger. (Steg 10, 20 og 30 teller ikke, fordi da var bufferet for lite til at koden kom inn i blokken.)

    **Hvor lenge varer utforskingen?** $\epsilon$ starter på $0{,}999$ og ganges med $0{,}999$ én gang **per episode**. Den når $0{,}01$ etter

    $$
    k=\frac{\ln(0{,}01/0{,}999)}{\ln(0{,}999)}\approx\frac{-4{,}604}{-0{,}0010005}\approx4602\ \text{episoder.}
    $$

    Notatene trener bare $3000$ episoder. Da ender $\epsilon$ på $0{,}999\cdot0{,}999^{3000}\approx0{,}05$, og det er nettopp der kurven for $\epsilon$ i figur 32 i notatene slutter.
    """)
    return


@app.function(hide_code=True)
def dqn_diagram():
    """Boxes-and-arrows overview of DQN: acting loop on top, learning loop (replay buffer, target network, loss) below."""
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    fig = Figure(figsize=(10.4, 6.0), layout="constrained")
    ax = fig.subplots()
    ax.set_xlim(0, 10.4)
    ax.set_ylim(0, 6.9)
    ax.axis("off")
    boxes = {
        "env": (0.2, 4.3, 2.4, 1.3, "Miljø\n(Frozen Lake)", COLORS[2]),
        "q": (4.0, 4.3, 2.4, 1.3, "Q-nett\n16→16→32→16→4\n(trenes)", COLORS[0]),
        "eps": (7.8, 4.3, 2.4, 1.3, "ε-greedy\n(velg handling)", COLORS[3]),
        "buf": (0.2, 0.4, 2.4, 1.3, "Replay buffer\n(siste 1000 overganger)", COLORS[6]),
        "tgt": (4.0, 0.4, 2.4, 1.3, "Target-nett\n(frossen kopi)", COLORS[4]),
        "loss": (7.8, 2.0, 2.4, 1.3, "Tap: MSE\n(y − Q(S, A))²", COLORS[1]),
    }
    for x, y, w, h, text, color in boxes.values():
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06", facecolor=color, alpha=0.14,
                                    edgecolor=color, linewidth=2))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=10, color="#0b0b0b")

    def arrow(p, q, color="#52514e", style="-|>", rad=0.0, ls="-"):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=16, color=color, linewidth=1.8,
                                     linestyle=ls, connectionstyle=f"arc3,rad={rad}"))

    def label(x, y, text, color="#52514e", ha="center"):
        ax.text(x, y, text, ha=ha, va="center", fontsize=9.5, color=color)

    # Acting loop (top row).
    arrow((2.65, 4.95), (3.95, 4.95))
    label(3.3, 5.25, "$S_t$ (one-hot)")
    arrow((6.45, 4.95), (7.75, 4.95))
    label(7.1, 5.25, "4 Q-verdier")
    arrow((9.0, 5.65), (1.4, 5.65), color=COLORS[3], rad=0.18)
    label(5.2, 6.62, "handling $A_t$", color="#a87300")
    # Store transitions.
    arrow((1.4, 4.25), (1.4, 1.75))
    label(1.5, 3.0, "lagre\n$(S, A, R, S', done)$", ha="left")
    # Minibatch to both networks.
    arrow((2.65, 1.05), (3.95, 1.05))
    label(3.3, 1.4, "minibatch: $R$, $S'$, done")
    arrow((2.4, 1.75), (4.3, 4.25), rad=-0.1)
    label(3.75, 2.95, "minibatch: $S$, $A$", ha="right")
    # Target and prediction into the loss.
    arrow((6.45, 1.05), (8.4, 1.95), color=COLORS[4], rad=0.15)
    label(8.25, 1.15, "$y = R + γ\\,\\max\\,Q_{target}(S')$", color="#b04d78", ha="left")
    arrow((6.45, 4.45), (7.95, 3.35), color=COLORS[1], style="<|-|>")
    label(7.85, 3.95, "Q(S, A) inn,\nbackprop + Adam ut", color=COLORS[1], ha="left")
    # Copy weights.
    arrow((5.2, 4.25), (5.2, 1.75), color=COLORS[4], ls="--")
    label(5.3, 3.0, "kopier vektene\nhvert 10. steg", color="#b04d78", ha="left")
    ax.set_title("DQN: oversikt over alle delene", fontsize=12)
    return fig


@app.cell(hide_code=True)
def _():
    mo.vstack([
        mo.md(r"""
    ### 9.5 Hele maskineriet i én figur
    """),
        dqn_diagram(),
        mo.md(r"""
    *Figur 9.* **Øverste rad er handlingen:** miljøet gir tilstanden, Q-nettet gir fire Q-verdier, $\epsilon$-greedy velger handlingen, og miljøet svarer. **Resten er læringen:** hver overgang lagres i replay bufferet. En tilfeldig minibatch går til target-nettet (som lager målet $y$ fra $S'$) og til Q-nettet (som gir $Q(S,A)$ for den utførte handlingen). MSE-tapet mellom dem sendes tilbake gjennom Q-nettet med backpropagation. Hvert 10. steg kopieres Q-nettets vekter over i target-nettet (stiplet).
    """),
    ])
    return


@app.function(hide_code=True)
def train_dqn_numpy(seed=1, episodes=500, eps=1.0, eps_min=0.01, decay=0.99, gamma=0.95, batch=32,
                    target_every=10, lr=1e-3, replay=1000, max_steps=50):
    """A small DQN in numpy that follows the notes' main loop (p. 67) on the notes' Frozen Lake map:
    same network, MSE on the taken action, Adam, replay buffer, target network, ε-decay per episode.
    Only ε decays faster (0.99 per episode, 500 episodes) so the notebook stays fast."""
    rows = frozen_lake_4x4()
    rng = np.random.default_rng(seed)
    eye = np.eye(16)
    q = mlp_init(seed + 100)
    target = copy_params(q)
    adam_m = [(np.zeros_like(W), np.zeros_like(b)) for W, b in q]
    adam_v = [(np.zeros_like(W), np.zeros_like(b)) for W, b in q]
    adam_t = 0
    buffer, total_steps = [], 0
    log = {"eps": [], "steps": [], "goal": [], "loss": []}
    for _ in range(episodes):
        state, losses = 0, []
        for step in range(max_steps):
            total_steps += 1
            if rng.random() < eps:
                action = int(rng.integers(4))
            else:
                action = int(np.argmax(mlp_forward(q, eye[[state]])[0]))
            next_state, reward, done = lake_step(rows, state, action)
            buffer.append((state, action, reward, next_state, done))
            if len(buffer) > replay:
                buffer.pop(0)
            if len(buffer) > batch:                                   # learn()
                idx = rng.choice(len(buffer), batch, replace=False)     # random.sample
                S, A, R, S2, D = (np.array(v) for v in zip(*[buffer[i] for i in idx]))
                next_q = mlp_forward(target, eye[S2])[0].max(axis=1)
                y = R + gamma * np.where(D, 0.0, next_q)
                out, acts = mlp_forward(q, eye[S])
                pred = out[np.arange(batch), A]                          # gather
                losses.append(float(np.mean((y - pred) ** 2)))
                dout = np.zeros_like(out)
                dout[np.arange(batch), A] = 2 * (pred - y) / batch
                adam_t += 1
                for i, (g_w, g_b) in enumerate(mlp_backward(q, acts, dout)):
                    for j, g in enumerate((g_w, g_b)):
                        m, v = adam_m[i][j], adam_v[i][j]
                        m *= 0.9
                        m += 0.1 * g
                        v *= 0.999
                        v += 0.001 * g * g
                        q[i][j][...] -= lr * (m / (1 - 0.9**adam_t)) / (np.sqrt(v / (1 - 0.999**adam_t)) + 1e-8)
                if total_steps % target_every == 0:
                    target = copy_params(q)
            state = next_state
            if done:
                break
        log["eps"].append(eps)
        log["steps"].append(step + 1)
        log["goal"].append(float(state == 15))
        log["loss"].append(np.mean(losses) if losses else np.nan)
        if eps > eps_min:
            eps *= decay
    return {k: np.array(v) for k, v in log.items()}


@app.function(hide_code=True)
def moving_average(x, w=20):
    return np.convolve(x, np.ones(w) / w, mode="valid")


@app.function(hide_code=True)
def training_curves_figure(log):
    """Three panels like the notes' Fig. 32: ε, steps per episode, reached the goal."""
    ep = np.arange(1, len(log["eps"]) + 1)
    w = 20
    fig = Figure(figsize=(10.6, 3.4), layout="constrained")
    ax1, ax2, ax3 = fig.subplots(1, 3)
    ax1.plot(ep, log["eps"], color=COLORS[0])
    ax1.set_title("ε")
    ax1.set_ylabel("ε")
    ax2.plot(ep, log["steps"], color=COLORS[0], alpha=0.25, linewidth=1)
    ax2.plot(ep[w - 1:], moving_average(log["steps"], w), color=COLORS[0])
    ax2.axhline(6, color=COLORS[2], linestyle="--", linewidth=1.2, label="korteste vei (6 steg)")
    ax2.legend(loc="upper right", fontsize=8.5)
    ax2.set_title("Steg per episode")
    ax2.set_ylabel("antall steg")
    ax3.plot(ep[w - 1:], moving_average(log["goal"], w), color=COLORS[0])
    ax3.set_ylim(-0.03, 1.03)
    ax3.set_title("Nådde målet")
    ax3.set_ylabel(f"andel (glidende snitt, {w} ep.)")
    for ax in (ax1, ax2, ax3):
        ax.set_xlabel("episode")
    return fig


@app.function(hide_code=True)
def loss_reward_figure(log):
    """Belønning (andel som nådde målet) og tap per episode, begge som glidende snitt, over hverandre."""
    w = 20
    ep = np.arange(1, len(log["eps"]) + 1)[w - 1:]
    loss = log["loss"].copy()
    loss[np.isnan(loss)] = loss[~np.isnan(loss)][0]  # no learning yet in the first episodes
    fig = Figure(figsize=(8.8, 4.8), layout="constrained")
    ax1, ax2 = fig.subplots(2, 1, sharex=True)
    ax1.plot(ep, moving_average(log["goal"], w), color=COLORS[2])
    ax1.set_ylabel("belønning per episode\n(glidende snitt)")
    ax1.set_ylim(-0.03, 1.03)
    ax1.set_title("Belønning og tap under DQN-treningen")
    ax2.plot(ep, moving_average(loss, w), color=COLORS[1])
    ax2.set_yscale("log")
    ax2.set_ylabel("tap (MSE, log-skala)\n(glidende snitt)")
    ax2.set_xlabel("episode")
    return fig


@app.cell(hide_code=True)
def _():
    dqn_log = train_dqn_numpy()
    return (dqn_log,)


@app.cell(hide_code=True)
def _(dqn_log):
    _first = int(np.argmax(moving_average(dqn_log["goal"], 20) >= 0.5)) + 20
    _late = dqn_log["goal"][-100:].mean()
    mo.vstack([
        mo.md(r"""
    ### 9.6 Les treningskurvene

    Notatene anbefaler å plotte størrelser som $\epsilon$, steg per episode og om agenten nådde målet, og se dem i lys av hverandre (s. 67–68, figur 32). Vi har trent en liten DQN i numpy med **samme nett, samme tap, Adam, replay buffer og target network** som notatene, på notatenes Frozen Lake-kart med fire hull. Den eneste forskjellen er at $\epsilon$ ganges med $0{,}99$ per episode i stedet for $0{,}999$, og at vi trener 500 episoder i stedet for 3000, så notatboken holder seg rask. (Koden ligger skjult i notatboken; den følger løkka i del 9.3 linje for linje.)
    """),
        training_curves_figure(dqn_log),
        mo.md(rf"""
    *Figur 10.* Venstre: $\epsilon$ faller jevnt mot $0{{,}}01$. Midten: steg per episode (lys linje er hver episode, mørk er glidende snitt). Høyre: andelen episoder som nådde målet. Det glidende snittet passerer $50\,\%$ rundt episode {_first}, og i de siste 100 episodene nådde agenten målet i ${tex(_late * 100, 0)}\,\%$ av dem.

    **Slik leser du kurvene** (samme mønster som i notatenes figur 32):

    1. **Først** er episodene korte, men agenten når nesten aldri målet: den går stort sett tilfeldig og faller raskt i et hull.
    2. **Så** blir episodene **lengre**: agenten har lært å unngå hullene, men vandrer en stund før den finner målet eller faller i igjen.
    3. **Til slutt** blir episodene korte igjen, nær korteste vei på 6 steg, og målet nås i nesten hver episode. De få bommene som eventuelt er igjen, skyldes tilfeldige handlinger ($\epsilon$ blir aldri helt $0$).

    Kort sagt: **$\epsilon$ faller, steg per episode går ned og stabiliserer seg, og målet nås stadig oftere.** Da kan vi være ganske sikre på at agenten har lært en god policy. Notatene anbefaler til slutt å **se** på agenten spille (s. 68).

    *En liten skrivefeil:* teksten på s. 68 sier at agenten «først nesten alltid når målet», men plottet til høyre i figur 32 viser at den først nesten **aldri** gjør det. Stol på plottet.
    """),
    ])
    return


@app.cell(hide_code=True)
def _(dqn_log):
    mo.vstack([
        mo.md(r"""
    Og her er påstanden fra del 8.6, med de samme treningsdataene:
    """),
        loss_reward_figure(dqn_log),
        mo.md(r"""
    *Figur 11.* Øverst: belønningen (andelen episoder som nådde målet). Nederst: tapet, på log-skala. Se på tre faser:

    1. **I starten faller tapet kraftig**, mens belønningen står på nesten $0$. Agenten finner nesten aldri målet, så nesten alle mål er $y\approx0$, og de er lette å treffe. Lite tap, elendig agent.
    2. **Når agenten begynner å nå målet** (rundt episode 60–90), **stiger tapet** flere ganger, fordi nye, store mål ($y\approx1$) dukker opp. Belønningen og tapet går opp **samtidig**.
    3. **Senere** står belønningen nesten stille nær $1$, men tapet svinger likevel opp og ned med en faktor $10$ eller mer.

    Det er altså ingen fast sammenheng mellom tap og belønning i Q-læring (eksamen 2024, oppgave 33). Vil du vite om agenten blir bedre, må du se på **belønningen** (eller steg per episode), ikke på tapet.
    """),
    ])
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
            "done: episoden er naturlig slutt (hull eller mål); truncated: episoden ble avbrutt av en steggrense": r"Riktig. Bare ved `done` finnes det ingen framtid. Ved `truncated` kunne agenten fortsatt, så framtidsleddet skal ikke nulles på grunn av det.",
            "done: agenten nådde målet; truncated: agenten falt i et hull": r"Både hull og mål gir `done`. `truncated` handler om tid, ikke om hva som skjedde.",
            "done og truncated betyr det samme, og begge nuller framtidsleddet": r"Begge avslutter løkka, men i notatenes kode lagres bare `done` i bufferet og brukes i `torch.where(dones, ...)`.",
            "truncated betyr at replay bufferet er fullt": r"Når bufferet er fullt, forsvinner bare de eldste overgangene. Det har ingenting med episoden å gjøre.",
        },
        correct="done: episoden er naturlig slutt (hull eller mål); truncated: episoden ble avbrutt av en steggrense",
    )
    calc_9_2 = mo.ui.number(label="Antall learn()-kall =")
    quiz_9_3 = mc_quiz(
        {
            "Agenten har lært å unngå hullene, men bruker mange steg før den finner målet": r"Riktig. Episodene slutter ikke lenger raskt i et hull, men agenten har ennå ikke lært den korte veien (fase 2 i figur 10).",
            "Agenten har glemt alt den har lært (catastrophic forgetting)": r"Catastrophic forgetting viser seg som at belønningen **kollapser** etter å ha vært høy. Her har agenten aldri vært god ennå.",
            "Læringsraten er for høy": r"Ingenting i kurven tyder på det. Lengre episoder er et naturlig mellomstadium.",
            "ε har blitt 0": r"$\epsilon$ faller gradvis og når $0{,}01$, aldri $0$. Lengre episoder skyldes at agenten overlever lenger.",
        },
        correct="Agenten har lært å unngå hullene, men bruker mange steg før den finner målet",
    )
    return calc_9_2, quiz_9_1, quiz_9_3


@app.cell(hide_code=True)
def _(quiz_9_1):
    quiz_block(r"**Spørsmål 9.1.** Hva er forskjellen på `done` og `truncated` i `env.step(action)`?", quiz_9_1)
    return


@app.cell(hide_code=True)
def _(calc_9_2):
    calc_block(
        r"""**Spørsmål 9.2.** Agenten bruker notatenes hovedløkke med `batch_size = 32` og `replay_size = 1000`, og bufferet tømmes aldri. Hvor mange ganger er `learn()` kalt når agenten har tatt $300$ steg totalt?""",
        calc_9_2, 268, 0.5,
        r"""
    Bufferet har $t$ overganger etter steg $t$. Betingelsen `size > 32` er sann fra steg $33$. `learn()` kalles derfor for stegene $33,34,\dots,300$:

    $$300-32=268\ \text{ganger.}$$

    Svarte du $300$ eller $9$ ($300/32$)? `learn()` kalles **én gang per steg** (når bufferet er stort nok), ikke én gang per batch med nye data. Hver gang trekkes en ny tilfeldig minibatch fra hele bufferet.
    """,
        hint="learn() kalles én gang per steg, men først når bufferet har mer enn 32 overganger.",
    )
    return


@app.cell(hide_code=True)
def _(quiz_9_3):
    quiz_block(r"**Spørsmål 9.3.** I midten av treningen (figur 10, midten) blir episodene **lengre** en periode. Hva betyr det?", quiz_9_3)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Eksamenstrening

    Her er **alle** de ekte eksamensspørsmålene om reinforcement learning fra 2024 og 2025, med de ekte distraktorene, og deretter nye regneoppgaver og konseptspørsmål i samme stil. På eksamen 2025 ga riktig svar $+2{,}5$ og feil svar $-0{,}83$ poeng, så les alle fire alternativene før du velger. Ord som «alltid», «aldri», «kun» og «garantere» er nesten alltid feil.
    """)
    return


@app.cell(hide_code=True)
def _():
    exam_1 = mc_quiz(
        {
            "En funksjon som gir en verdi for hver tilstand-handling-par.": r"Det er **Q-funksjonen** (del 3.1). Den mest brukte fellen.",
            "Et mål som agenten prøver å maksimere over tid.": r"Det agenten maksimerer, er den **kumulative belønningen**. Policyen er **hvordan** den prøver å gjøre det.",
            "Et funksjonsestimat som representerer kvaliteten på en action basert på agentens umiddelbare belønning.": r"«Kvaliteten på en action» er Q, og Q handler om **langsiktig** verdi, ikke bare umiddelbar belønning. Dobbelt feil.",
            "En strategi som bestemmer hvilken handling agenten skal ta i en gitt tilstand.": r"Riktig. $\pi(A_t\mid S_t)$: strategien for å velge handling ut fra tilstand (del 2.3).",
        },
        correct="En strategi som bestemmer hvilken handling agenten skal ta i en gitt tilstand.",
    )
    exam_2 = mc_quiz(
        {
            "Læringen av Q-verdiene blir svak for såkalt «catastrophic forgetting», hvor agenten glemmer Q-verdier lært tidlig i treningen.": r"Catastrophic forgetting handler om at nettet overtilpasser seg nylige hendelser (del 8.5). Det er ikke noe $\gamma$ styrer.",
            "Læringen av Q-verdier domineres av estimatet av fremtidige tilstander.": r"Riktig. Høy $\gamma$ gir stor vekt på $\gamma\max_AQ(S_{t+1},A)$, altså anslaget for framtiden (del 3.4).",
            "Læringen av Q-verdier domineres av den umiddelbare rewarden fra environmentet.": r"Det er tilfellet med **lav** $\gamma$. Med $\gamma=0$ teller bare $R_{t+1}$.",
            "Læringen av Q-verdier domineres av de gamle Q-verdiene.": r"At den gamle verdien dominerer, skyldes **lav $\alpha$**: $(1-\alpha)Q$ blir stor. $\gamma$ påvirker bare framtidsleddet.",
        },
        correct="Læringen av Q-verdier domineres av estimatet av fremtidige tilstander.",
    )
    exam_3 = mc_quiz(
        {
            "Loss minker så lenge reward er slik at Q-verdien oppdateres under læring.": r"Tapet kan godt øke mens Q-verdiene oppdateres, for eksempel når agenten finner målet første gang (figur 11).",
            "Reward kan ikke øke uten at loss samtidig minker.": r"Figur 11 viser det motsatte: tapet steg mens belønningen steg.",
            "Loss er det samme som reward, med negativt fortegn.": r"Tapet er MSE mellom mål og Q-verdi (del 7.4). Det er et helt annet tall enn belønningen.",
            "Det er ikke nødvendigvis en sammenheng mellom loss i agentens trening og reward agenten mottar fra miljøet.": r"Riktig. Målene lages av agenten selv og endrer seg, så et lite tap betyr ikke at agenten er god, og omvendt (del 8.6).",
        },
        correct="Det er ikke nødvendigvis en sammenheng mellom loss i agentens trening og reward agenten mottar fra miljøet.",
    )
    return exam_1, exam_2, exam_3


@app.cell(hide_code=True)
def _(exam_1):
    quiz_block(r"**E1.** *(Eksamen 2024, oppgave 31)* Hva er en policy i reinforcement learning?", exam_1)
    return


@app.cell(hide_code=True)
def _(exam_2):
    quiz_block(r"**E2.** *(Eksamen 2024, oppgave 32)* Bellman-likningen er $Q_{\text{ny}}(S_t,A_t)\leftarrow(1-\alpha)\,Q(S_t,A_t)+\alpha\bigl(R_{t+1}+\gamma\max_AQ(S_{t+1},A)\bigr)$. Hva medfører en høy verdi av $\gamma$?", exam_2)
    return


@app.cell(hide_code=True)
def _(exam_3):
    quiz_block(r"**E3.** *(Eksamen 2024, oppgave 33)* Hva er forholdet mellom tapet (loss) under treningen i Q-learning og reward agenten mottar fra miljøet?", exam_3)
    return


@app.cell(hide_code=True)
def _():
    exam_4 = mc_quiz(
        {
            "Den neste tilstanden avhenger av hele sekvensen av tidligere tilstander og handlinger": r"Det er det motsatte av Markov. Markov-prosesser er **hukommelsesløse**.",
            "Den neste tilstanden er uforutsigbar uavhengig av agentens handling": r"Markov sier ingenting om at ting er uforutsigbare. I kurset er miljøene til og med **deterministiske**.",
            "Den neste tilstanden avhenger kun av den nåværende tilstanden og handlingen, og ikke av tidligere tilstander": r"Riktig. «Fremtiden er uavhengig av fortiden, gitt nåtiden» (del 2.1).",
            "Den neste tilstanden avhenger kun av belønningen og ikke av handlingen": r"Det er tilstand **og handling** som bestemmer neste tilstand. Belønningen er noe miljøet gir tilbake.",
        },
        correct="Den neste tilstanden avhenger kun av den nåværende tilstanden og handlingen, og ikke av tidligere tilstander",
    )
    exam_5 = mc_quiz(
        {
            "En regel som velger en handling kun basert på belønningen mottatt i forrige tidssteg": r"Policyen velger ut fra **tilstanden**, ikke ut fra forrige belønning.",
            "En mekanisme som oppdaterer Q-verdier basert på temporal-difference-feil": r"Det er **læringsregelen** (Bellman-oppdateringen, del 3.2), der $\text{mål}-Q$ er TD-feilen. Den forbedrer Q, men den er ikke selve policyen.",
            "En tabell eller funksjon som lagrer estimert retur for hver tilstand, uten å ta hensyn til handlinger": r"Det beskriver en **verdifunksjon** for tilstander. Den sier hvor bra en tilstand er, ikke hva du skal gjøre.",
            "En tabell eller funksjon som spesifiserer hvilken handling som skal tas i hver tilstand": r"Riktig. Det er nettopp en strategi: tilstand inn, handling ut.",
        },
        correct="En tabell eller funksjon som spesifiserer hvilken handling som skal tas i hver tilstand",
    )
    exam_6 = mc_quiz(
        {
            "Å garantere at agenten lærer den optimale policyen uten noen gang å gjøre feil": r"Ingen garanti, og tilfeldige handlinger **er** ofte feil. «Garantere» og «aldri» er faresignaler.",
            "Å tvinge agenten til alltid å velge handlingen med høyest Q-verdi": r"Det er det motsatte: $\epsilon$ er sannsynligheten for å **ikke** velge den beste.",
            "Å få agenten til å ignorere framtidige belønninger fullstendig": r"Det ville vært $\gamma=0$. $\epsilon$ handler om utforsking.",
            "Å sørge for at agenten av og til velger en tilfeldig handling for å utforske miljøet": r"Riktig. Med sannsynlighet $\epsilon$ en tilfeldig handling, ellers den beste (del 4.1).",
        },
        correct="Å sørge for at agenten av og til velger en tilfeldig handling for å utforske miljøet",
    )
    exam_7 = mc_quiz(
        {
            "Den styrer hvor ofte agenten velger tilfeldige utforskende handlinger": r"Det er $\epsilon$. Den vanligste fellen på $\gamma$-spørsmål.",
            "Den bestemmer om policyen er deterministisk eller stokastisk": r"$\gamma$ står i målet for Q-oppdateringen. Den sier ingenting om hvordan handlinger velges.",
            "Den bestemmer hvor sterkt framtidige belønninger påvirker den nåværende Q-verdien": r"Riktig. $\gamma$ ganges med $\max_AQ(S_{t+1},A)$ (del 3.4).",
            "Den tvinger agenten til å alltid ignorere framtidige konsekvenser fullstendig": r"Bare med $\gamma=0$. Generelt bestemmer $\gamma$ **hvor mye** framtiden teller, og «alltid» er et faresignal.",
        },
        correct="Den bestemmer hvor sterkt framtidige belønninger påvirker den nåværende Q-verdien",
    )
    return exam_4, exam_5, exam_6, exam_7


@app.cell(hide_code=True)
def _(exam_4):
    quiz_block(r"**E4.** *(Eksamen 2025, oppgave 8.1)* Hvilket utsagn beskriver best Markov-egenskapen slik den brukes i reinforcement learning?", exam_4)
    return


@app.cell(hide_code=True)
def _(exam_5):
    quiz_block(r"**E5.** *(Eksamen 2025, oppgave 8.2)* I reinforcement learning velger agenten handlinger i henhold til en policy. Hvilket av følgende beskriver best hva en policy er?", exam_5)
    return


@app.cell(hide_code=True)
def _(exam_6):
    quiz_block(r"**E6.** *(Eksamen 2025, oppgave 8.3)* Hva er hensikten med utforskingsfaktoren ($\epsilon$) i en $\epsilon$-greedy agent?", exam_6)
    return


@app.cell(hide_code=True)
def _(exam_7):
    quiz_block(r"**E7.** *(Eksamen 2025, oppgave 8.4)* Under Q-learning oppdaterer agenten estimatet sitt for verdien av å ta en gitt handling i en gitt tilstand. En del av denne oppdateringen bruker en diskonteringsfaktor $\gamma$. Hva er rollen til $\gamma$ i oppdateringen?", exam_7)
    return


@app.cell(hide_code=True)
def _():
    exam_8 = mc_quiz(
        {
            "Å sørge for at agenten alltid utforsker ved å legge til tilfeldig støy i den valgte handlingen": r"Utforsking er $\epsilon$-greedy sin jobb. Target-nettet påvirker bare målet $y$.",
            "Å holde Q-verdiene som brukes som treningsmål stabile under læring": r"Riktig. Target-nettet er en kopi som oppdateres sjelden, så målet står stille mellom kopieringene (del 8.3, figur 8 b).",
            "Å garantere at nettverket aldri overtilpasser replay-bufferet": r"Ingen garanti, og det er ikke det target-nettet er til for.",
            "Å la agenten beregne neste handling uten å bruke policyen": r"Handlingene velges fortsatt av Q-nettet med $\epsilon$-greedy, altså av policyen.",
        },
        correct="Å holde Q-verdiene som brukes som treningsmål stabile under læring",
    )
    exam_9 = mc_quiz(
        {
            "Den gjør at treningseksemplene blir mindre korrelerte slik at nettverket ikke overtilpasser de nyeste erfaringene": r"Riktig. Tilfeldige minibatcher fra mange overganger bryter opp avhengigheten mellom påfølgende steg (del 8.4).",
            "Den forhindrer «catastrophic forgetting» ved å sikre at nettverket aldri ser gamle overganger på nytt": r"Motsatt: bufferet **gjenbruker** gamle overganger. Det hjelper faktisk mot glemsel, men fordi gamle erfaringer **er** med.",
            "Den garanterer at hvert state–action-par blir samplet like mange ganger": r"Trekningen er tilfeldig, og bufferet inneholder bare det agenten har gjort. Ingen garanti.",
            "Den gjør utforskning unødvendig, siden tidligere overganger allerede inneholder all nyttig informasjon": r"Bufferet kan bare inneholde det agenten har prøvd. Uten utforsking kommer det aldri noe nytt inn.",
        },
        correct="Den gjør at treningseksemplene blir mindre korrelerte slik at nettverket ikke overtilpasser de nyeste erfaringene",
    )
    exam_10 = mc_quiz(
        {
            "Nettverket fjerner behovet for en diskonteringsfaktor γ": r"$\gamma$ står fortsatt i målet $y=R+\gamma\max_AQ_{\text{target}}(S',A)$ (del 7.3).",
            "Nettverket tvinger policyen til å bli deterministisk": r"Policyen er fortsatt $\epsilon$-greedy, med tilfeldige handlinger.",
            "Å oppdatere én Q-verdi i nettverket endrer også mange andre Q-verdier på grunn av vektdeling": r"Riktig. Figur 8 a viste at ett steg endret alle 64 Q-verdiene (del 8.1).",
            "Nettverket kan ikke representere Q-verdier for mer enn én handling om gangen": r"Tvert imot: Q-nettet gir Q-verdier for **alle fire** handlinger i én forward pass (del 7.2).",
        },
        correct="Å oppdatere én Q-verdi i nettverket endrer også mange andre Q-verdier på grunn av vektdeling",
    )
    exam_11 = mc_quiz(
        {
            "Fordi agenten utnytter utilsiktede svakheter i hvordan belønningen er definert.": r"Riktig. Det er **reward hacking** (del 8.7): agenten gjør det belønningen ber om, ikke det designeren mente.",
            "Fordi agenten bare kan lære av umiddelbare belønninger og ignorerer langsiktige konsekvenser.": r"Med $\gamma>0$ lærer agenten av framtidige belønninger. Og problemet her er ikke for lite læring, men at den har lært noe uønsket.",
            "Fordi agenten ikke kan håndtere situasjoner der mer enn ett mål er til stede.": r"Det er ikke en kjent begrensning, og forklarer ikke hvorfor belønningen blir **svært høy**.",
            "Fordi oppdateringsregelen fjerner innflytelsen fra fremtidige belønninger fullstendig.": r"Det gjør den ikke (med $\gamma>0$). Feilen ligger i belønningsfunksjonen, ikke i oppdateringsregelen.",
        },
        correct="Fordi agenten utnytter utilsiktede svakheter i hvordan belønningen er definert.",
    )
    exam_12 = mc_quiz(
        {
            "np.take(buffer, 32)": r"`np.take` med ett tall henter **ett** element på en fast plass. Det er verken tilfeldig eller en minibatch.",
            "random.sample(buffer, k=32)": r"Riktig. Trekker 32 forskjellige overganger tilfeldig, uten tilbakelegging (del 8.4).",
            "buffer[:32]": r"Gir de **32 første** (eldste) overgangene, hver gang. Ikke tilfeldig, og akkurat den korrelasjonen bufferet skal fjerne.",
            "buffer.sort()": r"Sorterer lista på stedet og returnerer `None`. Ingen minibatch.",
        },
        correct="random.sample(buffer, k=32)",
    )
    return exam_10, exam_11, exam_12, exam_8, exam_9


@app.cell(hide_code=True)
def _(exam_8):
    quiz_block(r"**E8.** *(Eksamen 2025, oppgave 9.1)* I Deep Q-Networks (DQN) erstatter vi Q-tabellen med et nevralt nettverk som predikerer Q-verdier. Under trening oppdaterer nettverket vektene sine ved hjelp av backpropagation. Hva er hovedgrunnen til at et target network brukes i DQN?", exam_8)
    return


@app.cell(hide_code=True)
def _(exam_9):
    quiz_block(r"**E9.** *(Eksamen 2025, oppgave 9.2)* I DQN lagres overgangene (state, action, reward, next-state, done) i en replay buffer, og minibatcher samples under treningen. Hvilket problem adresserer replay buffer primært?", exam_9)
    return


@app.cell(hide_code=True)
def _(exam_10):
    quiz_block(r"**E10.** *(Eksamen 2025, oppgave 9.3)* Tradisjonell Q-learning bruker en tabell med Q-verdier, mens DQN bruker et nevralt nettverk som funksjonsapproksimator. Hvilket av følgende beskriver korrekt en utfordring som oppstår når man bruker et nevralt nettverk i stedet for en tabell?", exam_10)
    return


@app.cell(hide_code=True)
def _(exam_11):
    quiz_block(r"**E11.** *(Eksamen 2025, oppgave 9.4)* En agent trenes til å maksimere en belønningsfunksjon i et forsterkningslæringsmiljø. Under treningen oppdager agenten en atferd som gir svært høy belønning, men som tydeligvis ikke er den atferden designeren hadde ment. Hvorfor skjer dette?", exam_11)
    return


@app.cell(hide_code=True)
def _(exam_12):
    quiz_block(r"**E12.** *(Eksamen 2025, oppgave 10.4)* Du har en replay-buffer lagret som en liste med transisjoner, `buffer = [...]`. Hvilken Python-funksjon brukes for å trekke en tilfeldig minibatch? *(På eksamen sto `np.take(buffer, 32)` to ganger. Her er duplikatet byttet ut med `buffer[:32]`.)*", exam_12)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### Nye regneoppgaver i eksamensstil

    Eksamen har så langt ikke hatt tallregning om RL, men formelen ble vist i 2024 og kalkulator er tillatt. Det er lett å lage slike oppgaver, og regningen sikrer at du forstår $\alpha$, $\gamma$, `done` og $\epsilon$-decay. Svar med punktum som desimaltegn.
    """)
    return


@app.cell(hide_code=True)
def _():
    exam_13 = mo.ui.number(label="Q_ny =")
    exam_14 = mo.ui.number(label="Q_ny =")
    exam_15 = mo.ui.number(label="Q(B, høyre) =")
    exam_16 = mo.ui.number(label="ε =")
    exam_17 = mo.ui.number(label="Antall episoder =")
    exam_18 = mo.ui.number(label="Antall learn()-kall =")
    exam_19 = mo.ui.number(label="Antall target-oppdateringer =")
    return exam_13, exam_14, exam_15, exam_16, exam_17, exam_18, exam_19


@app.cell(hide_code=True)
def _(exam_13):
    calc_block(
        r"""**E13.** *(Ny)* $Q(S_t,A_t)=0{,}5$, $R_{t+1}=0$, episoden fortsetter, og raden for $S_{t+1}$ er $(0{,}2;\ 0{,}7;\ 0{,}4;\ 0{,}6)$. Med $\alpha=0{,}1$ og $\gamma=0{,}95$: hva er $Q_{\text{ny}}(S_t,A_t)$? Svar med fire desimaler.""",
        exam_13, 0.5165, 0.0006,
        r"""
    1. $\max_AQ(S_{t+1},A)=0{,}7$.
    2. Mål: $0+0{,}95\cdot0{,}7=0{,}665$.
    3. $Q_{\text{ny}}=(1-0{,}1)\cdot0{,}5+0{,}1\cdot0{,}665=0{,}45+0{,}0665=0{,}5165$.

    Med liten $\alpha$ flytter verdien seg bare litt, fra $0{,}5$ til $0{,}5165$, selv om målet er $0{,}665$.
    """,
        hint="Mål = R + γ·(største verdi i neste rad). Så (1 − α)·gammel + α·mål.",
    )
    return


@app.cell(hide_code=True)
def _(exam_14):
    calc_block(
        r"""**E14.** *(Ny)* Agenten faller i et hull: $R_{t+1}=0$ og `done=True`. Gammel verdi $Q(S_t,A_t)=0{,}6$, $\alpha=0{,}1$, $\gamma=0{,}95$. Et Q-nett gir $(0{,}3;\ 0{,}5;\ 0{,}2;\ 0{,}1)$ for hullruta. Hva er $Q_{\text{ny}}(S_t,A_t)$?""",
        exam_14, 0.54, 0.0015,
        r"""
    Episoden er slutt, så det finnes ingen framtid: målet er bare $R_{t+1}=0$. Tallene nettet gir for hullruta skal **ikke** brukes (det er derfor koden har `torch.where(dones, 0, ...)`).

    $$Q_{\text{ny}}=(1-0{,}1)\cdot0{,}6+0{,}1\cdot0=0{,}54 .$$

    Verdien for handlingen som førte i hullet, går **ned**. Fikk du $0{,}5875$? Da tok du med $0{,}95\cdot0{,}5$.
    """,
        hint="done=True: hva blir målet når det ikke finnes noen framtid?",
    )
    return


@app.cell(hide_code=True)
def _(exam_15):
    calc_block(
        r"""**E15.** *(Ny)* En korridor har rutene A → B → C → mål. Å gå inn på målet gir $R=1$ og avslutter episoden; alle andre steg gir $R=0$. Q-tabellen starter med nuller, $\alpha=0{,}5$ og $\gamma=0{,}9$. I hver episode går agenten høyre fra A til målet, og Q oppdateres etter hvert steg (først A, så B, så C). Hva er $Q(B,\text{høyre})$ etter **to** episoder? (De andre handlingene har $Q=0$, så $\max_A Q$ er alltid verdien for «høyre».)""",
        exam_15, 0.225, 0.0015,
        r"""
    | | $Q(A,\text{h})$ | $Q(B,\text{h})$ | $Q(C,\text{h})$ |
    |---|---|---|---|
    | Start | $0$ | $0$ | $0$ |
    | Episode 1 | mål $0{,}9\cdot0=0$ → $0$ | mål $0{,}9\cdot0=0$ → $0$ | mål $1$ (done) → $0{,}5\cdot1=0{,}5$ |
    | Episode 2 | mål $0{,}9\cdot0=0$ → $0$ | mål $0{,}9\cdot0{,}5=0{,}45$ → $0{,}5\cdot0{,}45=0{,}225$ | mål $1$ → $0{,}5\cdot0{,}5+0{,}5\cdot1=0{,}75$ |

    $Q(B,\text{høyre})=0{,}225$.

    Poenget: i episode 2 oppdateres B **før** C, så B bruker verdien C fikk i episode 1 ($0{,}5$), ikke den nye ($0{,}75$). Verdien sprer seg ett steg bakover per episode (figur 3). Fikk du $0{,}3375$? Da brukte du C sin nye verdi $0{,}75$.
    """,
        hint="Gå episode for episode, og oppdater rutene i rekkefølgen agenten besøker dem.",
    )
    return


@app.cell(hide_code=True)
def _(exam_16):
    calc_block(
        r"""**E16.** *(Ny)* Notatenes DQN-agent starter med $\epsilon=0{,}999$ og ganger med `epsilon_decay` $=0{,}999$ én gang per episode (minimum $0{,}01$). Hva er $\epsilon$ etter $1000$ episoder? Svar med tre desimaler.""",
        exam_16, 0.999**1001, 0.0015,
        r"""
    $$\epsilon=0{,}999\cdot0{,}999^{1000}=0{,}999^{1001}=e^{1001\cdot\ln0{,}999}\approx e^{-1{,}0015}\approx0{,}367 .$$

    Etter 1000 episoder gjør agenten fortsatt en tilfeldig handling i over en tredel av stegene. Fikk du $0{,}368$? Da startet du på $1$ i stedet for $0{,}999$ (også godkjent her, forskjellen er liten).
    """,
        hint="Startverdien ganger decay opphøyd i antall episoder. Bruk ln eller kalkulatorens potensfunksjon.",
    )
    return


@app.cell(hide_code=True)
def _(exam_17):
    calc_block(
        r"""**E17.** *(Ny)* Med de samme verdiene ($\epsilon_0=0{,}999$, decay $=0{,}999$, $\epsilon_{\min}=0{,}01$): etter hvor mange episoder når $\epsilon$ minsteverdien for første gang?""",
        exam_17, 4602, 3,
        r"""
    Løs $0{,}999\cdot0{,}999^k=0{,}01$:

    $$k=\frac{\ln(0{,}01/0{,}999)}{\ln0{,}999}=\frac{-4{,}6042}{-0{,}0010005}\approx4601{,}9,$$

    altså $4602$ episoder (rund opp). Svar mellom $4599$ og $4605$ godtas, siden avrunding underveis gir litt ulike svar. Notatene trente bare $3000$ episoder, så der rakk $\epsilon$ aldri ned til $0{,}01$ (den endte på omtrent $0{,}05$).
    """,
        hint="k = ln(ε_min/ε₀) / ln(decay), rundet opp.",
    )
    return


@app.cell(hide_code=True)
def _(exam_18):
    calc_block(
        r"""**E18.** *(Ny)* Notatenes hovedløkke med `batch_size = 32`, `replay_size = 1000` og `target_update_frequency = 10`. Bufferet tømmes aldri. Hvor mange ganger er `learn()` kalt når `total_steps` $=500$?""",
        exam_18, 468, 0.5,
        r"""
    Etter steg $t$ har bufferet $t$ overganger (under $1000$). `size > 32` er sant fra steg $33$, så `learn()` kalles for stegene $33,\dots,500$:

    $$500-32=468 .$$
    """,
        hint="learn() kalles én gang per steg fra og med steg 33.",
    )
    return


@app.cell(hide_code=True)
def _(exam_19):
    calc_block(
        r"""**E19.** *(Ny)* Samme situasjon som E18. Hvor mange ganger er target-nettet oppdatert når `total_steps` $=500$? Husk at sjekken `total_steps % 10 == 0` står **inne i** `if replay_buffer.size > batch_size:`.""",
        exam_19, 47, 0.5,
        r"""
    Target-nettet oppdateres når `total_steps` er delelig med $10$ **og** `learn()` kalles, altså på stegene $40,50,\dots,500$:

    $$\frac{500-40}{10}+1=47 .$$

    Svarte du $50$? Da talte du med steg $10$, $20$ og $30$, men der var bufferet for lite til at koden kom inn i `if`-blokken.
    """,
        hint="Hvilke multipler av 10 er minst 33?",
    )
    return


@app.cell(hide_code=True)
def _():
    exam_20 = mc_quiz(
        {
            "Nettet gir alltid et tall for neste tilstand, også når episoden er slutt, men det finnes ingen framtid etter siste steg": r"Riktig. I en tabell er sluttilstandens rad ofte $0$ av seg selv, men et nett gir et vilkårlig tall. Det må nulles eksplisitt (del 3.6 og 9.2).",
            "For å spare regnetid": r"Det sparer nesten ingenting. Grunnen er at målet ellers blir **feil**.",
            "Fordi γ er 0 i sluttilstander": r"$\gamma$ er en fast hyperparameter (`discount=0.95`). Den endrer seg ikke med tilstanden.",
            "For at target-nettet skal oppdateres": r"Target-nettet oppdateres av `update_target_network()` hvert 10. steg, uavhengig av `done`.",
        },
        correct="Nettet gir alltid et tall for neste tilstand, også når episoden er slutt, men det finnes ingen framtid etter siste steg",
    )
    exam_21 = mc_quiz(
        {
            "Catastrophic forgetting: nettet overtilpasser seg nylige erfaringer og glemmer det det lærte tidligere": r"Riktig. Notatene beskriver nøyaktig dette: belønningen kollapser selv med lav læringsrate og lav $\epsilon$, og syklusen kan gjenta seg (del 8.5).",
            "Reward hacking: agenten har funnet en svakhet i belønningsfunksjonen": r"Ved reward hacking får agenten **høy** belønning for uønsket atferd. Her **faller** belønningen.",
            "For mye utforsking, fordi ε er for høy": r"Oppgaven sier at $\epsilon$ er lav. Utforsking forklarer ikke et plutselig fall.",
            "Markov-egenskapen er brutt, fordi miljøet har endret seg": r"Frozen Lake er det samme miljøet hele tiden. Det er **nettet** som har endret seg.",
        },
        correct="Catastrophic forgetting: nettet overtilpasser seg nylige erfaringer og glemmer det det lærte tidligere",
    )
    return exam_20, exam_21


@app.cell(hide_code=True)
def _(exam_20):
    quiz_block(r"**E20.** *(Ny)* Hvorfor setter `learn()` framtidsleddet til $0$ med `torch.where(dones, torch.zeros_like(...), ...)`?", exam_20)
    return


@app.cell(hide_code=True)
def _(exam_21):
    quiz_block(r"**E21.** *(Ny)* En DQN-agent i Frozen Lake har nådd målet i nesten hver episode i lang tid. Så faller belønningen plutselig til nesten $0$, selv om både læringsraten og $\epsilon$ er lave. Etter en stund lærer den igjen, og så skjer det samme på nytt. Hva er dette?", exam_21)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Det viktigste å huske

    - **RL-loopen:** miljøet gir $S_t$, agenten velger $A_t$, miljøet svarer med $R_{t+1}$ og $S_{t+1}$. Målet er størst mulig **kumulativ** belønning, ikke neste belønning.
    - **Markov:** neste tilstand avhenger **bare av nåværende tilstand og handling**, ikke av historien og ikke bare av belønningen (E25 8.1). **MDP** $=(S,A,P_A,R_A)$; i kurset er miljøene deterministiske.
    - **Belønning** gis av miljøet. **Q-verdi** må læres: forventet kumulativ fremtidig belønning for $(S,A)$. **Policy** $\pi(A_t\mid S_t)$ er **strategien** for å velge handling (E24 Q31, E25 8.2), typisk $\arg\max_AQ$.
    - **Bellman (likn. 115):** $Q_{\text{ny}}=(1-\alpha)Q+\alpha\bigl(R+\gamma\max_AQ(S',A)\bigr)=Q+\alpha(\text{mål}-Q)$, samme form som gradient descent. **Ved `done`: mål $=R$**, ingen framtid. Eksempel: $Q=0{,}2$, $R=0$, $\max Q'=0{,}6$, $\alpha=0{,}5$, $\gamma=0{,}9$ gir $0{,}37$.
    - **$\alpha$** = hvor mye det nye teller. **$\gamma$** = hvor mye framtiden teller: høy $\gamma$ → framtiden dominerer (E24 Q32, E25 8.4); $\gamma=0$ → lærer bare ved målet; $\gamma=1$ → ingen preferanse for korteste vei. **$\gamma$ styrer ikke utforsking.**
    - **Sparsom belønning:** verdien sprer seg bakover via $\max_AQ(S',A)$, ett steg per episode, og blir ganget med $\gamma$ for hvert steg.
    - **$\epsilon$-greedy:** sannsynlighet $1-\epsilon$ for beste handling, $\epsilon$ for tilfeldig. Høy $\epsilon$ = utforske, lav = utnytte (E25 8.3). **$\epsilon$-decay** $\epsilon_k=\epsilon_0\cdot\text{decay}^k$ ned til $\epsilon_{\min}$; $k=\ln(\epsilon_{\min}/\epsilon_0)/\ln(\text{decay})$. En liten $\epsilon>0$ hjelper en agent som har kjørt seg fast. Avveiningen har **ingen universell løsning**.
    - **Gym:** `env.reset()` → `(state, info)`; `env.step(action)` → `(state, reward, done, info)` (nyere: også `truncated`).
    - **Tre-på-rad:** tomt brett har høyest $Q$ i midten ($2{,}476$), så agenten starter der.
    - **DQN:** nett i stedet for tabell, kan anslå Q for **aldri besøkte** tilstander. Frozen Lake: one-hot $16$ inn, $4$ Q-verdier ut. Mål $y=R+\gamma\max_AQ_{\text{target}}(S',A)$ (notatenes tekst mangler $\gamma$). Tap = **MSE bare for den utførte handlingen** (`gather`). Optimizer: Adam (teksten sier SGD).
    - **Vektdeling:** én oppdatering endrer mange Q-verdier (E25 9.3) → **moving target**. **Target network:** kopi som oppdateres sjelden → **stabile mål** (E25 9.1). **Replay buffer:** lagre $(s,a,r,s',\text{done})$, trekk tilfeldig minibatch med `random.sample(buffer, k=32)` → **mindre korrelerte** eksempler (E25 9.2, 10.4).
    - **Catastrophic forgetting:** belønningen kollapser selv med lav læringsrate og lav $\epsilon$. **Tap og belønning** henger ikke nødvendigvis sammen (E24 Q33). **Reward hacking:** agenten utnytter svakheter i belønningsfunksjonen (E25 9.4).
    - **Løkka:** `learn()` hvert steg når bufferet har mer enn `batch_size` overganger, target-kopi hvert 10. steg, $\epsilon$-decay per episode. **`done`** = naturlig slutt (ingen framtid), **`truncated`** = steggrense. **Kurver:** $\epsilon$ faller, steg per episode går ned, målet nås oftere.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Sjekkliste (Emnekart §13 og §14)

    Kryss av når du klarer punktet uten å se på eksemplene.

    **§13 Reinforcement learning I: MDP og Q-læring**

    - [ ] Jeg kan tegne RL-loopen med $S_t$, $A_t$, $R_{t+1}$, $S_{t+1}$ og forklare agent, miljø, tilstand, handling og belønning (del 1.2, figur 1, spørsmål 1.1, 1.2).
    - [ ] Jeg kan definere Markov-egenskapen og MDP som $(S,A,P_A,R_A)$, og vet at kursets miljøer er deterministiske (del 2.1–2.2, spørsmål 2.1, E4).
    - [ ] Jeg kan skille policy (strategi) fra Q-funksjon og belønning (del 2.3–2.4, spørsmål 2.2, E1, E5).
    - [ ] Jeg kan forklare at belønning gis av miljøet, mens Q-verdier må læres og er forventet kumulativ fremtidig verdi (del 2.4 og 5.4, spørsmål 2.3, 5.3).
    - [ ] Jeg kan utføre én Q-oppdatering for hånd, også i en sluttilstand uten framtidsledd (del 3.5–3.6 og øyeblikkene under figur 7, spørsmål 3.1, 3.2, E13, E14).
    - [ ] Jeg kan forklare rollen til $\alpha$ og $\gamma$: høy $\gamma$ gir at framtiden dominerer, $\gamma=0$ lærer bare nærmeste belønning (del 3.3–3.4, figur 2 og 7, spørsmål 3.3, 3.4, E2, E7).
    - [ ] Jeg kan forklare $\epsilon$-greedy og at høy $\epsilon$ er utforsking og lav $\epsilon$ er utnytting (del 4.1, spørsmål 4.2, E6).
    - [ ] Jeg kan forklare $\epsilon$-decay $\epsilon_k=\epsilon_0\cdot\text{decay}^k$ og hvorfor en liten $\epsilon>0$ ofte beholdes (del 4.3, figur 4, spørsmål 4.1, 4.3, E16, E17).
    - [ ] Jeg kan forklare exploration–exploitation-avveiningen og hvorfor den ikke har en universell løsning (del 4.2 og 6.3, figur 7, spørsmål 6.2).
    - [ ] Jeg kan beskrive Gym-API-et: `env.reset()` og `env.step(action)` og hva de returnerer (del 5.1, spørsmål 5.1).
    - [ ] Jeg kan lese en Q-tabell (midten $2{,}476$ på tomt brett, policy $=\arg\max_AQ$) og forklare hvordan sparsom belønning likevel sprer seg bakover (del 3.7, 5.4, figur 3, 5, 6 og 7, spørsmål 5.2, 5.3, 6.3, E15).

    **§14 Reinforcement learning II: Deep Q-learning**

    - [ ] Jeg kan forklare hvorfor en tabell ikke skalerer og hva DQN gjør, med one-hot input 16 og output 4 for Frozen Lake (del 7.1–7.2, spørsmål 7.1).
    - [ ] Jeg kan skrive DQN-målet $y=R+\gamma\max_AQ_{\text{target}}(S',A)$ (uten framtidsledd ved `done`) og forklare at tapet er MSE bare for den utførte handlingen (del 7.3–7.4 og 9.2, spørsmål 7.2, 7.3, E20).
    - [ ] Jeg kan forklare «moving target» (del 8.2, figur 8 b, spørsmål 8.1).
    - [ ] Jeg kan forklare target network: en kopi som oppdateres sjeldnere og holder målene stabile (del 8.3, figur 8 b, spørsmål 8.1, E8).
    - [ ] Jeg kan forklare replay buffer, at det reduserer korrelasjon, og at minibatchen trekkes med `random.sample(buffer, k=32)` (del 8.4, spørsmål 8.2, E9, E12).
    - [ ] Jeg kan forklare at én oppdatering i nettet endrer mange Q-verdier på grunn av vektdeling (del 8.1, figur 8 a, spørsmål 8.4, E10).
    - [ ] Jeg kan forklare catastrophic forgetting (del 8.5, E21).
    - [ ] Jeg kan forklare at tapet i Q-læring ikke nødvendigvis henger sammen med belønningen (del 8.6, figur 11, E3).
    - [ ] Jeg kan forklare reward hacking (del 8.7, spørsmål 8.3, E11).
    - [ ] Jeg kan skille `done` fra `truncated` og forklare hovedløkken: episoder, steg, `learn()`, target-oppdatering og `update_epsilon` (del 9.3–9.4, spørsmål 9.1, 9.2, E18, E19).
    - [ ] Jeg kan tolke treningskurver: $\epsilon$ faller, steg per episode synker, målet nås stadig oftere (del 9.6, figur 10, spørsmål 9.3).

    ## Neste steg

    Gå videre til **`11_forklarbar_ai_og_etikk.py`** (Emnekart §15). Q-nettet du nettopp så, er en «svart boks»: vi ser at agenten går riktig vei, men ikke **hvorfor**. Kapittel 5 i notatene handler om å forklare slike modeller, med Shapley-verdier, SHAP og LIME. Prosjekt 4 hadde også en SHAP-del. Etter det samler **`12_eksamenstrening.py`** alle temaene i blandet eksamenstrening.

    Vil du friske opp gradient descent og læringsrate, som er motoren i både Q-oppdateringen og DQN, se notatbok 02 (del 5). Gradient og konveksitet kan du repetere i notatbok 00 (del 1.6–1.7).
    """)
    return


if __name__ == "__main__":
    app.run()
