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
    # 09 Dimensjonsreduksjon: PCA og t-SNE

    I notatbok 05 så du **dimensjonsforbannelsen**: med mange features blir rommet nesten tomt, og avstander slutter å virke. I 08 så du at k-means og DBSCAN svikter av samme grunn. Denne notatboken er **kuren**: vi lager færre, smartere features som beholder det viktigste i dataene.

    Du lærer to metoder. **PCA** finner de rette retningene der dataene sprer seg mest, og kan regnes for hånd med en $2\times2$-matrise. **t-SNE** lager et «kart» der naboer forblir naboer, og er laget for å se på data. Temaet ga 7 av 79 eksamensspørsmål (9 %), og alle var flervalg om **hva** metodene gjør og **ikke** gjør. Det er der poengene ligger.

    **Hva lærer du her?**

    - De tre grunnene til å redusere dimensjoner: **visualisering**, **støyfjerning** og **feature discovery**.
    - **PCA-idéen**: PC1 er den beste linjen gjennom punktskyen, PC2 står vinkelrett på den, og komponentene er **ukorrelerte** (eksamen 2024 oppgave 24, 2025 oppgave 7.1).
    - **PCA for hånd**: sentrer dataene, regn **kovariansmatrisen** $S$ med $\tfrac1{N-1}$, løs $\det(S-\lambda I)=0$, finn **normaliserte egenvektorer**, og **projiser** punktene på PC1. Hovedkomponentene **er egenvektorene** til $S$ (eksamen 2024 oppgave 25).
    - Hva **egenverdi 0** betyr, og hva **andel forklart varians** er.
    - PCA i **scikit-learn** med `fit` på train og `transform` på test, og hvorfor notatenes MNIST-kode ikke er god praksis.
    - Når PCA virker (S-kurven) og når den ikke strekker til (bilder av sifre), og hva «lineær» egentlig betyr for PCA.
    - **SNE og t-SNE**: nabosannsynligheter, tilfeldig start, **KL-divergens** minimert med gradient descent, t-fordelingen og **perplexity** (eksamen 2024 oppgave 28, 2025 oppgave 7.3).
    - Hvorfor **t-SNE ikke kan brukes på nye data** (eksamen 2025 oppgave 7.2), og at den er til **visualisering** (eksamen 2024 oppgave 26).
    - Å **sammenligne** PCA og t-SNE og velge riktig metode.

    | | |
    |---|---|
    | **Emnekart** | §12 «Dimensjonsreduksjon: PCA og t-SNE» (alle punktene i sjekklisten), og feilene nr. 3, 4, 5, 13 og 15 i §19. |
    | **Notatene** | s. 47 (hvorfor dimensjonsreduksjon), s. 47–50 (PCA, kovarians, egenvektorer, eksempel 1 og Tabell 9, likn. 103–113), s. 50–52 (PCA i sklearn, S-kurven, MNIST), s. 52–53 (SNE, KL-divergens, likn. 114), s. 53–54 (t-SNE, perplexity, sammenligning). |
    | **Forkunnskaper** | Kovarians og kovariansmatrisen (00, del 5.4), egenvektorer (00, del 4.5), prikkprodukt (00, del 4.2), `fit`/`transform` og lekkasje (01, del 7), gradient descent (02, del 5), entropi og kryss-entropi (02, del 9), dimensjonsforbannelsen (05, del 5). |

    **Slik fungerer quizene.** Etter hver del kommer noen korte spørsmål. Velger du et alternativ, får du straks vite om det er riktig, **og hvorfor**. Prøv gjerne de gale alternativene også: forklaringene viser de vanligste misforståelsene. På regneoppgaver skriver du inn et tall (bruk punktum som desimaltegn, f.eks. `0.75`) og kan åpne «Vis løsning» for utregningen steg for steg.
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
def comma(x, d=2):
    """Format a number for plain text in figures with a decimal comma."""
    return f"{x:.{d}f}".replace(".", ",")


@app.function(hide_code=True)
def pca_axes(S):
    """Eigen-decomposition of a symmetric matrix S, sorted by decreasing eigenvalue.
    Each eigenvector gets a fixed sign (second coordinate ≥ 0) so arrows and angles
    do not flip around. Returns (eigenvalues, matrix with eigenvectors as columns)."""
    lam, V = np.linalg.eigh(S)
    order = np.argsort(lam)[::-1]
    lam, V = lam[order], V[:, order]
    for k in range(V.shape[1]):
        if V[-1, k] < 0 or (abs(V[-1, k]) < 1e-12 and V[0, k] < 0):
            V[:, k] = -V[:, k]
    return np.clip(lam, 0, None), V


@app.function(hide_code=True)
def kl_divergence(p, q):
    """D_KL(P || Q) = Σ P log(P/Q) with the natural logarithm (notes eq. 114).
    Terms with P = 0 count as 0."""
    p, q = np.asarray(p, dtype=float), np.asarray(q, dtype=float)
    mask = p > 0
    return float(np.sum(p[mask] * np.log(p[mask] / q[mask])))


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 1. Hvorfor redusere antall dimensjoner?

    ### 1.1 Tre grunner (notatene s. 47)

    En **dimensjon** er bare en feature: en kolonne i datatabellen. Et bilde på $28\times28$ piksler har $784$ dimensjoner, én per piksel. **Dimensjonsreduksjon** (*dimensionality reduction*) betyr å gå fra mange features $n$ til færre features $n'$, og samtidig beholde så mye som mulig av informasjonen. Det er **uveiledet læring** (*unsupervised learning*): vi bruker ingen fasit (labels).

    Notatene gir tre grunner:

    | Grunn | Hva det betyr | Eksempel |
    |---|---|---|
    | **Visualisering** | Vi kan bare tegne 2 eller 3 dimensjoner. Mønstre som klynger og avvik er ofte usynlige i høye dimensjoner. | Tegne $784$-dimensjonale sifferbilder som punkter på et ark. |
    | **Støyfjerning** (*noise removal*) | Retninger med nesten ingen spredning er ofte bare støy. Kaster vi dem, får vi robustere modeller. | Små tilfeldige pikselvariasjoner forsvinner. |
    | **Feature discovery** | Vi får **færre, sammensatte** features som fanger det viktigste. Billigere å lagre og lettere å forstå. | «Størrelse» som én feature i stedet for høyde, vekt og skostørrelse. |

    Og så den fjerde, som du kjenner fra 05 og 08: **dimensjonsforbannelsen**. I høye dimensjoner blir avstander nesten like store, og mer data hjelper ikke. Færre dimensjoner hjelper.

    ### 1.2 Metafor: skyggen av en gjenstand

    Hold en tallerken opp mot en lampe. Skyggen på veggen er **todimensjonal**, selv om tallerkenen er tredimensjonal. Om skyggen er nyttig, avhenger av **vinkelen**:

    - Holder du tallerkenen **på kanten**, blir skyggen en tynn strek. Du ser nesten ingenting av formen.
    - Holder du den **flatt mot lampen**, blir skyggen en hel sirkel. Du ser formen.

    Dimensjonsreduksjon er å velge vinkelen der skyggen viser mest. **PCA** gjør nøyaktig dette: den velger retningene der skyggen blir **bredest**, altså der punktene sprer seg mest. (Metaforen halter på ett punkt: t-SNE, som du møter i del 5, lager ikke en skygge i det hele tatt, men tegner et nytt kart.)
    """)
    return


@app.function(hide_code=True)
def shadow_figure():
    """3D 'plate' of points with three groups, tilted in space. Middle: a bad 2D view
    (the two directions with least spread). Right: the PCA view (two most-spread directions)."""
    rng = np.random.default_rng(2)
    centers = np.array([(-3.0, 0.0), (0.0, 1.8), (3.0, 0.0)])
    flat = np.vstack([c + rng.normal(0, 0.55, (40, 2)) for c in centers])
    lab = np.repeat([0, 1, 2], 40)
    local = np.column_stack([flat, rng.normal(0, 0.12, len(flat))])
    a, b = np.radians(55), np.radians(30)
    Rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    Rz = np.array([[np.cos(b), -np.sin(b), 0], [np.sin(b), np.cos(b), 0], [0, 0, 1]])
    X = local @ (Rz @ Rx).T
    Xc = X - X.mean(axis=0)
    lam, V = pca_axes(np.cov(Xc.T))
    good = Xc @ V[:, [0, 1]]
    bad = Xc @ V[:, [1, 2]]
    share_good = (lam[0] + lam[1]) / lam.sum()
    share_bad = (lam[1] + lam[2]) / lam.sum()

    fig = Figure(figsize=(12, 4.1), layout="constrained")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.3, 1, 1])
    ax3 = fig.add_subplot(gs[0, 0], projection="3d")
    for k in range(3):
        m = lab == k
        ax3.scatter(Xc[m, 0], Xc[m, 1], Xc[m, 2], s=10, color=COLORS[k], depthshade=False)
    ax3.view_init(elev=18, azim=-60)
    ax3.set_xlabel("x₁")
    ax3.set_ylabel("x₂")
    ax3.set_zlabel("x₃", labelpad=2)
    ax3.set_box_aspect(None, zoom=0.88)
    ax3.set_xticks([-4, 0, 4])
    ax3.set_yticks([-2, 0, 2])
    ax3.set_zticks([-1, 0, 1, 2])
    ax3.set_title("Gjenstanden: en skrå «tallerken» i 3D")
    for ax, Z, title, xl, yl in [
        (fig.add_subplot(gs[0, 1]), bad, f"Dårlig vinkel: {comma(100 * share_bad, 0)} % av spredningen", "retning a", "retning b"),
        (fig.add_subplot(gs[0, 2]), good, f"PCA-vinkelen: {comma(100 * share_good, 1)} % av spredningen", "PC1", "PC2"),
    ]:
        for k in range(3):
            m = lab == k
            ax.scatter(Z[m, 0], Z[m, 1], s=14, color=COLORS[k], label=f"gruppe {k + 1}")
        ax.set_xlim(-5.5, 5.5)
        ax.set_ylim(-3.5, 3.5)
        ax.set_aspect("equal")
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.set_title(title)
    fig.axes[-1].legend(loc="lower right", fontsize=9)
    return fig


@app.cell(hide_code=True)
def _():
    mo.vstack([
        shadow_figure(),
        mo.md(r"""
    *Figur 1.* Venstre: $120$ punkter i tre dimensjoner. De ligger nesten i et flatt, skrått plan, som en tallerken, og danner tre grupper. Midten: «skyggen» fra en dårlig vinkel. Vi ser tallerkenen nesten på kanten, og gruppe 1 og 3 ligger oppå hverandre. Høyre: skyggen fra den vinkelen PCA velger. Alle tre gruppene er tydelige, og nesten all spredningen er med. Det er samme data, bare sett fra en bedre vinkel.
    """),
    ])
    return


@app.cell(hide_code=True)
def _():
    where_used(r"""
    Dimensjonsreduksjon er svaret på **dimensjonsforbannelsen** fra 05 (del 5.3) og 08: når avstander konsentrerer seg, svikter avstandsbaserte metoder som k-means og DBSCAN, og flere datapunkter løser det ikke. Derfor kjører man ofte PCA **før** klynging. Du gjorde det i **prosjekt 3** (del 8 her).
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
            "Visualisering av data med mange features": r"Dette er en av de tre grunnene i notatene. Vi kan bare tegne 2–3 dimensjoner.",
            "Støyfjerning": r"Dette er en av de tre grunnene. Retninger med nesten ingen spredning er ofte støy, og de kan kastes.",
            "Å gi modellen flere features, slik at den blir mer fleksibel": r"Riktig, dette er **ikke** en grunn. Dimensjonsreduksjon gir **færre** features. Flere features gjør dimensjonsforbannelsen verre (05).",
            "Feature discovery: færre, sammensatte features": r"Dette er en av de tre grunnene. De nye featurene er kombinasjoner av de gamle og fanger det viktigste.",
        },
        correct="Å gi modellen flere features, slik at den blir mer fleksibel",
    )
    quiz_1_2 = mc_quiz(
        {
            "Vinkelen der skyggen blir minst, så vi slipper støy": r"Motsatt. En liten skygge betyr at punktene havner oppå hverandre, og vi mister informasjon. Vi vil ha **mest** spredning.",
            "Vinkelen der punktene sprer seg mest i skyggen": r"Riktig. Stor spredning (varians) i skyggen betyr at vi beholder mest mulig av forskjellene mellom punktene.",
            "Vinkelen der punktene får samme farge": r"PCA bruker ikke farger eller labels i det hele tatt. Den ser bare på hvordan punktene ligger.",
            "En tilfeldig vinkel, siden alle skygger inneholder like mye informasjon": r"Figur 1 viser at det ikke stemmer: én vinkel blander gruppene, en annen viser dem.",
        },
        correct="Vinkelen der punktene sprer seg mest i skyggen",
    )
    return quiz_1_1, quiz_1_2


@app.cell(hide_code=True)
def _(quiz_1_1):
    quiz_block(r"**Spørsmål 1.1.** Hvilken av disse er **ikke** en grunn til dimensjonsreduksjon i notatene?", quiz_1_1)
    return


@app.cell(hide_code=True)
def _(quiz_1_2):
    quiz_block(r"**Spørsmål 1.2.** I skygge-metaforen: hvilken lysvinkel tilsvarer det PCA velger?", quiz_1_2)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 2. PCA-idéen: finn retningene med mest spredning

    **PCA** står for *principal component analysis*, på norsk **hovedkomponentanalyse**. Metoden er fra 1901, laget av Karl Pearson, lenge før maskinlæring fantes.

    ### 2.1 Den beste linjen gjennom skyen

    Se på en sky av punkter i to dimensjoner. Vi vil beskrive hvert punkt med **ett** tall i stedet for to. Da må vi velge en **retning** (en linje gjennom midten av skyen) og erstatte hvert punkt med **skyggen** sin på linjen. Skyggen kalles **projeksjonen** (*projection*).

    Hvilken linje er best? Den der skyggene sprer seg **mest**. Spredning måler vi med **varians** (00, del 5.2). Stor varians i skyggene betyr at punktene fortsatt er lette å skille fra hverandre. Liten varians betyr at mange punkter havner oppå hverandre.

    Den retningen med størst varians kalles **første hovedkomponent**, **PC1** (*first principal component*).
    """)
    return


@app.function(hide_code=True)
def pca_live_data(rho, n=80, seed=4, s1=1.5, s2=1.0):
    """A centred 2D point cloud whose sample covariance matrix is exactly
    S = [[s1², ρ·s1·s2], [ρ·s1·s2, s2²]]. The same random draw is reused for every ρ,
    so moving the slider only stretches and turns the cloud. Returns (X, S)."""
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal((n, 2))
    Z -= Z.mean(axis=0)
    Z = Z @ np.linalg.inv(np.linalg.cholesky(np.cov(Z.T))).T  # sample covariance exactly I
    S = np.array([[s1**2, rho * s1 * s2], [rho * s1 * s2, s2**2]])
    X = Z @ np.linalg.cholesky(S).T
    return X, S


@app.function(hide_code=True)
def best_line_figure():
    """A 2D cloud with three candidate directions (horizontal, vertical, PC1) and, on the
    right, the 1D shadows on each direction with their variance."""
    X, S = pca_live_data(0.7)
    lam, V = pca_axes(S)
    a1 = np.degrees(np.arctan2(V[1, 0], V[0, 0]))
    dirs = [
        (0.0, "vannrett (x₁-aksen)", COLORS[0]),
        (90.0, "loddrett (x₂-aksen)", COLORS[2]),
        (a1, "PC1 (beste linje)", COLORS[1]),
    ]
    fig = Figure(figsize=(11, 4.2), layout="constrained")
    ax, ax2 = fig.subplots(1, 2, width_ratios=[1, 1.35])
    ax.scatter(X[:, 0], X[:, 1], s=16, color="#52514e", alpha=0.55)
    t = np.array([-5, 5])
    for ang, name, c in dirs:
        u = np.array([np.cos(np.radians(ang)), np.sin(np.radians(ang))])
        ax.plot(t * u[0], t * u[1], color=c, linewidth=2, label=name)
    ax.set_xlim(-4.5, 4.5)
    ax.set_ylim(-3.5, 3.5)
    ax.set_aspect("equal")
    ax.set_xlabel("x₁ (sentrert)")
    ax.set_ylabel("x₂ (sentrert)")
    ax.set_title("Tre kandidater for «linjen gjennom skyen»")
    ax.legend(loc="upper left", fontsize=9)

    for row, (ang, name, c) in enumerate(dirs):
        u = np.array([np.cos(np.radians(ang)), np.sin(np.radians(ang))])
        z = X @ u
        jitter = np.random.default_rng(row).uniform(-0.12, 0.12, len(z))
        ax2.scatter(z, np.full(len(z), 2 - row) + jitter, s=14, color=c, alpha=0.75)
        ax2.text(4.6, 2 - row, f"varians {comma(z.var(ddof=1))}", va="center", fontsize=10, color="#52514e")
    ax2.set_yticks([2, 1, 0])
    ax2.set_yticklabels([d[1] for d in dirs])
    ax2.set_xlim(-4.5, 6.6)
    ax2.set_ylim(-0.6, 2.6)
    ax2.set_xlabel("posisjon langs linjen (skyggen av hvert punkt)")
    ax2.set_title("Skyggene på hver linje: PC1 gir størst spredning")
    ax2.grid(axis="y", visible=False)
    return fig


@app.cell(hide_code=True)
def _():
    mo.vstack([
        best_line_figure(),
        mo.md(r"""
    *Figur 2.* Venstre: en sky med $80$ punkter og tre mulige retninger. Høyre: skyggen av hvert punkt på hver av de tre linjene. Skyggen på **PC1** (oransje) er bredest: variansen er størst. På den loddrette linjen (grønn) havner punktene tettere sammen. PC1 er den skrå linjen som følger «lengden» av skyen.
    """),
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 2.2 PC2, PC3 og så videre: vinkelrett og ukorrelert

    Når PC1 er funnet, leter vi etter **PC2**: retningen med **nest mest** varians, med ett krav: den må stå **vinkelrett** på PC1. Vinkelrett heter **ortogonal** (*orthogonal*) i lineær algebra. Har dataene tre features, kommer **PC3** vinkelrett på både PC1 og PC2, og den tar resten av variansen. Med $d$ features finnes det $d$ hovedkomponenter.

    **Hvorfor vinkelrett?** Tenk på et kart. «Hvor langt øst» og «hvor langt nord» er to uavhengige opplysninger: å vite den ene sier ingenting om den andre. Hadde vi brukt «øst» og «nesten øst», ville den andre retningen stort sett gjentatt den første.

    Ortogonale komponenter gir det samme for data: PC-koordinatene til punktene er **ukorrelerte** (*uncorrelated*), altså har kovarians $0$ med hverandre. Hver komponent forklarer en **ulik del** av variansen, **uten overlappende informasjon**. Akkurat den formuleringen er svaret på to eksamensoppgaver (2024 oppgave 24, 2025 oppgave 7.1).

    **PCA lager nye features.** Hver hovedkomponent er en **lineær kombinasjon** (*linear combination*) av de gamle featurene: en vektet sum. Er dataene høyde, vekt og alder, kan PC1 for eksempel være omtrent «$0{,}6\cdot\text{høyde}+0{,}7\cdot\text{vekt}+0{,}4\cdot\text{alder}$», en slags «størrelse» (notatene s. 48).

    ### 2.3 Å projisere et punkt: prikkproduktet

    Skyggen av et punkt på en linje regner du ut med **prikkproduktet** (00, del 4.2). La $\mathbf e$ være en retning med lengde $1$ (en **enhetsvektor**, *unit vector*). Da er posisjonen langs linjen

    $$
    z=(\mathbf x-\bar{\mathbf x})\cdot\mathbf e .
    $$

    - $\mathbf x-\bar{\mathbf x}$ er punktet **sentrert**: vi flytter origo til midten av skyen. Alle linjene i figur 2 går gjennom midten.
    - Prikkproduktet med $\mathbf e$ er «hvor langt i retning $\mathbf e$» punktet ligger.

    **Eksempel.** Sentrert punkt $(3,\,4)$ og retning $\mathbf e=(0{,}6;\,0{,}8)$ (lengde $\sqrt{0{,}36+0{,}64}=1$): $z=3\cdot0{,}6+4\cdot0{,}8=1{,}8+3{,}2=5$. Punktet ligger $5$ enheter ut langs linjen.

    Å redusere fra $2$ til $1$ dimensjon med PCA betyr: regn ut $z$ med $\mathbf e=\text{PC1}$ for hvert punkt, og behold bare $z$.
    """)
    return


@app.cell(hide_code=True)
def _():
    exam_trap(r"""
    Hovedkomponentene er **ukorrelerte** og **ortogonale**. Eksamen har distraktorer som «alltid korrelerte», «så korrelerte som mulig» og «fanger like mye varians». Alle er feil. PC-ene er sortert: PC1 har **mest** varians, PC2 nest mest, og så videre. De er altså ikke like store.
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
            "Retningen med nest mest varians, vinkelrett på PC1": r"Riktig. PC2 er det beste du kan gjøre **etter** PC1, med kravet om å stå vinkelrett på den.",
            "Retningen med minst varians i hele datasettet": r"Med **tre** features er det PC3 som har minst varians. PC2 er nummer to. (Med bare to features er PC2 tilfeldigvis også den minste.)",
            "Retningen som er mest mulig korrelert med PC1": r"Motsatt. PC2 er **ukorrelert** med PC1, slik at den bærer ny informasjon.",
            "Den opprinnelige feature nummer 2": r"Hovedkomponentene er **nye** retninger, laget som kombinasjoner av alle featurene. De er ikke de gamle aksene.",
        },
        correct="Retningen med nest mest varians, vinkelrett på PC1",
    )
    quiz_2_2 = mc_quiz(
        {
            "0": r"Riktig. Hovedkomponentene er ukorrelerte: kovariansen mellom PC1-koordinatene og PC2-koordinatene er $0$. Ingen overlappende informasjon.",
            "1": r"Korrelasjon $1$ ville bety at PC2 bare gjentar PC1. Da hadde PC2 vært unyttig.",
            "Like stor som korrelasjonen mellom de opprinnelige featurene": r"PCA **fjerner** nettopp denne korrelasjonen. De opprinnelige featurene kan være sterkt korrelerte, men PC-koordinatene er det ikke.",
            "Den avhenger av datasettet": r"Den er alltid $0$, for alle datasett. Det følger av at egenvektorene til en symmetrisk matrise er ortogonale (del 3).",
        },
        correct="0",
    )
    return quiz_2_1, quiz_2_2


@app.cell(hide_code=True)
def _(quiz_2_1):
    quiz_block(r"**Spørsmål 2.1.** Et datasett har tre features. Hva er PC2?", quiz_2_1)
    return


@app.cell(hide_code=True)
def _(quiz_2_2):
    quiz_block(r"**Spørsmål 2.2.** Du regner ut PC1-koordinaten og PC2-koordinaten for alle punktene. Hva er korrelasjonen mellom disse to nye featurene?", quiz_2_2)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 3. PCA for hånd

    Notatene sier at «PC-ene er egenvektorene til dataenes kovariansmatrise», og ber deg skrive setningen for hånd. Her ser vi hvorfor den stemmer, ved å regne et eksempel fra start til slutt.

    ### 3.1 Oppskriften

    1. **Sentrer:** trekk gjennomsnittet fra hver feature.
    2. **Kovariansmatrisen** $S$: regn varians og kovarians med $\tfrac1{N-1}$.
    3. **Egenverdier:** løs $\det(S-\lambda I)=0$.
    4. **Egenvektorer:** løs $S\mathbf e=\lambda\mathbf e$ og gjør hver vektor **normalisert** (lengde $1$). Sorter etter egenverdi, størst først: det er PC1, PC2, …
    5. **Projiser:** $z=(\mathbf x-\bar{\mathbf x})\cdot\text{PC1}$ for hvert punkt.

    **Hvorfor egenvektorer?** Egenverdien $\lambda$ til en egenvektor $\mathbf e$ er nøyaktig **variansen i skyggen** langs $\mathbf e$. Den største egenverdien hører derfor til retningen med mest varians, altså PC1. (Variansen langs en enhetsvektor $\mathbf u$ er $\mathbf u^\top S\mathbf u$. For en egenvektor blir det $\mathbf e^\top\lambda\mathbf e=\lambda$. At dette faktisk er det største mulige, er en sats fra lineær algebra. Du ser det med egne øyne i figur 4.)

    ### 3.2 Steg 1–2: sentrer og regn kovariansmatrisen (notatene s. 48)

    To features og $N=3$ punkter: $x_1=(1,\,2,\,3)$ og $x_2=(2,\,1,\,0)$. Punktene er altså $(1,2)$, $(2,1)$ og $(3,0)$. Legg merke til at når $x_1$ øker, minker $x_2$.

    **Snitt:** $\bar x_1=2$ og $\bar x_2=1$. **Sentrert:** $x_1-\bar x_1=(-1,\,0,\,1)$ og $x_2-\bar x_2=(1,\,0,\,-1)$.

    **Kovarians** (notatene likn. 103, repetisjon fra 00 del 5.4):

    $$
    \operatorname{cov}(x_i,x_j)=\frac{1}{N-1}\sum_{k=1}^{N}(x_{i,k}-\bar x_i)(x_{j,k}-\bar x_j).
    $$

    Med ord: gang avvikene parvis, summer, og del på $N-1$.

    - $\operatorname{cov}(x_1,x_1)=\tfrac12\big((-1)^2+0^2+1^2\big)=\tfrac22=1$. Det er variansen til $x_1$.
    - $\operatorname{cov}(x_2,x_2)=\tfrac12\big(1^2+0^2+(-1)^2\big)=1$.
    - $\operatorname{cov}(x_1,x_2)=\tfrac12\big((-1)(1)+0\cdot0+(1)(-1)\big)=\tfrac{-2}{2}=-1$. Negativ: de går i hver sin retning.

    $$
    S=\begin{pmatrix}\operatorname{cov}(x_1,x_1)&\operatorname{cov}(x_1,x_2)\\\operatorname{cov}(x_2,x_1)&\operatorname{cov}(x_2,x_2)\end{pmatrix}=\begin{pmatrix}1&-1\\-1&1\end{pmatrix}.
    $$

    **Varians på diagonalen, kovarians utenfor.** Matrisen er alltid **symmetrisk**, fordi $\operatorname{cov}(x_1,x_2)=\operatorname{cov}(x_2,x_1)$.

    ### 3.3 Steg 3: egenverdiene fra $\det(S-\lambda I)=0$

    En **egenvektor** $\mathbf e$ blir bare strukket når vi ganger med $S$: $S\mathbf e=\lambda\mathbf e$ (00, del 4.5). Tallet $\lambda$ er **egenverdien**. Egenverdiene finner vi ved å trekke $\lambda$ fra diagonalen og sette **determinanten** lik null. For en $2\times2$-matrise er determinanten $\det\begin{pmatrix}a&b\\c&d\end{pmatrix}=ad-bc$.

    $$
    \det(S-\lambda I)=\det\begin{pmatrix}1-\lambda&-1\\-1&1-\lambda\end{pmatrix}=(1-\lambda)^2-(-1)(-1)=(1-\lambda)^2-1=0 .
    $$

    Gang ut: $1-2\lambda+\lambda^2-1=\lambda^2-2\lambda=\lambda(\lambda-2)=0$. Altså $\lambda=0$ eller $\lambda=2$.

    **En liten trykkfeil i notatene.** Likning 108 står som $(1-\lambda^2)-1=0$. Det skal være $(1-\lambda)^2-1=0$: det er hele $(1-\lambda)$ som kvadreres. Neste linje i notatene, $1+\lambda^2-2\lambda-1=0$, er riktig igjen, så svaret blir det samme.

    **Snarvei for $2\times2$.** Likningen er alltid $\lambda^2-(\text{sporet})\lambda+\det S=0$, der **sporet** (*trace*) er summen av diagonalen. Her: spor $=2$ og $\det S=1\cdot1-(-1)(-1)=0$, så $\lambda^2-2\lambda+0=0$. Kontroll: **summen av egenverdiene er lik summen av variansene**, $0+2=1+1$. Ingen varians forsvinner, den blir bare fordelt på nye akser.

    ### 3.4 Steg 4: egenvektorene, og hvilken som er PC1

    **For $\lambda=2$:** $S\mathbf e=2\mathbf e$ gir $v_1-v_2=2v_1$, altså $v_2=-v_1$. Retningen er $(1,\,-1)$. Den har lengde $\sqrt{1^2+(-1)^2}=\sqrt2$, så den **normaliserte** egenvektoren er $\tfrac1{\sqrt2}(1,\,-1)$.

    **For $\lambda=0$:** $S\mathbf e=0$ gir $v_1-v_2=0$, altså $v_2=v_1$. Normalisert: $\tfrac1{\sqrt2}(1,\,1)$.

    (Faktoren $\tfrac1{\sqrt2}$ er der fordi en retning skal ha lengde $1$. Fortegnet er fritt: $-\tfrac1{\sqrt2}(1,-1)$ er den samme linjen. sklearn kan derfor gi motsatt fortegn av det du regner for hånd.)

    **Sorter etter egenverdi.** PC1 er den med **størst** egenverdi:

    | | Egenverdi (varians) | Normalisert egenvektor |
    |---|---|---|
    | **PC1** | $\lambda=2$ | $\tfrac1{\sqrt2}(1,\,-1)$ |
    | **PC2** | $\lambda=0$ | $\tfrac1{\sqrt2}(1,\,1)$ |

    Pass på: notatene kaller vektorene $e_1$ og $e_2$ i den rekkefølgen de ble funnet, og der er $e_1=\tfrac1{\sqrt2}(1,1)$ den med $\lambda=0$. Det er **ikke** PC1. Rekkefølgen i PCA bestemmes alltid av egenverdien. (Figurteksten til notatenes figur 23 sier også «egenverdiene» der den mener egenvektorene.)

    Prikkproduktet $\tfrac1{\sqrt2}(1,-1)\cdot\tfrac1{\sqrt2}(1,1)=\tfrac12(1-1)=0$: vektorene står **vinkelrett** på hverandre. Egenvektorer med ulike egenverdier står alltid vinkelrett på hverandre når matrisen er symmetrisk, slik som $S$.

    **Hva betyr egenverdi $0$?** Det er **ingen varians** i den retningen. Se på punktene: $1+2=3$, $2+1=3$ og $3+0=3$. Alle tre ligger på linjen $x_1+x_2=3$, og den går i retning $(1,-1)$. Langs $(1,1)$ står de helt stille. Én komponent er derfor nok til å beskrive **all** variansen.

    ### 3.5 Steg 5: projiser på PC1

    Sentrerte punkter: $(-1,\,1)$, $(0,\,0)$, $(1,\,-1)$. Med $\text{PC1}=\tfrac1{\sqrt2}(1,-1)$:

    $$
    z_1=\tfrac{(-1)(1)+(1)(-1)}{\sqrt2}=-\tfrac{2}{\sqrt2}=-\sqrt2\approx-1{,}41,\qquad z_2=0,\qquad z_3=+\sqrt2\approx1{,}41 .
    $$

    De tre punktene er nå beskrevet med **ett** tall hver. Sjekk: variansen til $z$ er $\tfrac12\big(2+0+2\big)=2$, akkurat egenverdien til PC1.
    """)
    return


@app.function(hide_code=True)
def hand_examples_figure():
    """(a) Example 1 from the notes with PC1 and PC2 drawn from the mean.
    (b) Tabell 9 with its PCs and the projection of each point onto PC1.
    (c) The 1D result for Tabell 9: one number per point."""
    fig = Figure(figsize=(11.5, 4.3), layout="constrained")
    ax1, ax2, ax3 = fig.subplots(1, 3, width_ratios=[1, 1.05, 1.1])

    P = np.array([[1, 2], [2, 1], [3, 0]], dtype=float)
    m = P.mean(axis=0)
    ax1.plot([0, 4], [3, -1], color="#c3c2b7", linewidth=1, linestyle="--", zorder=1)
    ax1.scatter(P[:, 0], P[:, 1], s=60, color="#52514e", zorder=3)
    for (vx, vy), c, name, off in [((1, -1), COLORS[1], "PC1, λ = 2", (0.12, 0.22)), ((1, 1), COLORS[2], "PC2, λ = 0", (0.1, 0.0))]:
        u = np.array([vx, vy]) / np.sqrt(2)
        ax1.annotate("", xy=m + u, xytext=m, arrowprops=dict(arrowstyle="-|>", color=c, lw=2.2), zorder=4)
        ax1.text(*(m + u + np.array(off)), name, color=c, fontsize=10, ha="left", va="center")
    ax1.plot(*m, "x", color="#0b0b0b", markersize=9, mew=2, zorder=5)
    ax1.text(m[0] - 0.12, m[1] - 0.12, "snitt (2, 1)", fontsize=9, ha="right", va="top", color="#52514e")
    ax1.set_xlim(-0.2, 4.4)
    ax1.set_ylim(-1.0, 3.2)
    ax1.set_aspect("equal")
    ax1.set_xlabel("x₁")
    ax1.set_ylabel("x₂")
    ax1.set_title("(a) Eksempel 1: alle punkter på én linje")

    T = np.array([[1, 1.6], [2, 4.2], [3, 5.7], [4, 8.4], [5, 9.2]])
    mt = T.mean(axis=0)
    lam, V = pca_axes(np.cov(T.T))
    e1, e2 = V[:, 0], V[:, 1]
    z = (T - mt) @ e1
    proj = mt + np.outer(z, e1)
    t = np.array([-6.5, 6.5])
    ax2.plot(mt[0] + t * e1[0], mt[1] + t * e1[1], color=COLORS[1], linewidth=1.2, alpha=0.6, zorder=1)
    for p, q in zip(T, proj):
        ax2.plot([p[0], q[0]], [p[1], q[1]], color=INK_MUTED, linewidth=1, zorder=2)
    ax2.scatter(T[:, 0], T[:, 1], s=60, color="#52514e", zorder=3, label="datapunkt")
    ax2.scatter(proj[:, 0], proj[:, 1], s=30, color=COLORS[1], zorder=4, label="skygge på PC1")
    ax2.annotate("", xy=mt + 2.2 * e1, xytext=mt, arrowprops=dict(arrowstyle="-|>", color=COLORS[1], lw=2.2), zorder=5)
    ax2.annotate("", xy=mt + 1.2 * e2, xytext=mt, arrowprops=dict(arrowstyle="-|>", color=COLORS[2], lw=2.2), zorder=5)
    ax2.text(*(mt + 2.2 * e1 + np.array([0.15, 0])), "PC1", color=COLORS[1], fontsize=10, va="center")
    ax2.text(*(mt + 1.2 * e2 + np.array([-0.1, 0.25])), "PC2", color=COLORS[2], fontsize=10, ha="right")
    ax2.plot(*mt, "x", color="#0b0b0b", markersize=9, mew=2, zorder=6)
    ax2.set_xlim(-0.5, 6.5)
    ax2.set_ylim(0, 10.5)
    ax2.set_aspect("equal")
    ax2.set_xlabel("x₁")
    ax2.set_ylabel("x₂")
    ax2.set_title("(b) Tabell 9: nesten en rett linje")
    ax2.legend(loc="lower right", fontsize=9)

    ax3.axhline(0, color="#c3c2b7", linewidth=1)
    ax3.scatter(z, np.zeros_like(z), s=70, color=COLORS[1], zorder=3)
    for k, zk in enumerate(z):
        ax3.text(zk, 0.12 if k % 2 == 0 else -0.12, comma(zk), ha="center", va="bottom" if k % 2 == 0 else "top", fontsize=10, color="#52514e")
    ax3.set_ylim(-0.5, 0.5)
    ax3.set_yticks([])
    ax3.set_xlim(-5.5, 5.5)
    ax3.set_xlabel("z = posisjon langs PC1")
    ax3.set_title("(c) Tabell 9 i én dimensjon")
    ax3.grid(axis="y", visible=False)
    return fig


@app.cell(hide_code=True)
def _():
    mo.vstack([
        hand_examples_figure(),
        mo.md(r"""
    *Figur 3.* (a) Eksempel 1, som notatenes figur 23. Begge pilene starter i snittet $(2,1)$. PC1 (oransje) peker langs linjen der punktene ligger. PC2 (grønn) står vinkelrett på den, og der er det ingen spredning ($\lambda=0$). (b) Tabell 9 (neste del). De grå strekene viser hvordan hvert punkt «faller» ned på PC1-linjen. Strekene er korte: lite informasjon går tapt. (c) Resultatet: fem tall i stedet for fem par. Dette er notatenes figur 25.
    """),
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 3.6 Eksempel 2: Tabell 9 (notatene s. 49–50)

    Notatene gir dataene og kovariansmatrisen, men lar deg finne egenverdiene selv («Oppgave: Do it»). Prøv selv først, så kan du åpne løsningen.

    | $x_1$ | $1$ | $2$ | $3$ | $4$ | $5$ |
    |---|---|---|---|---|---|
    | $x_2$ | $1{,}6$ | $4{,}2$ | $5{,}7$ | $8{,}4$ | $9{,}2$ |

    $N=5$, $\bar x_1=3$ og $\bar x_2=5{,}82$. Notatene oppgir (likn. 113)

    $$
    S=\begin{pmatrix}2{,}5&4{,}85\\4{,}85&9{,}63\end{pmatrix}.
    $$
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.accordion({
        "Vis utregningen for Tabell 9": mo.md(r"""
    **Kovariansmatrisen.** Sentrert: $x_1-\bar x_1=(-2,-1,0,1,2)$ og $x_2-\bar x_2=(-4{,}22;\,-1{,}62;\,-0{,}12;\,2{,}58;\,3{,}38)$. Del på $N-1=4$:

    - $\operatorname{cov}(x_1,x_1)=\tfrac14(4+1+0+1+4)=2{,}5$
    - $\operatorname{cov}(x_1,x_2)=\tfrac14(8{,}44+1{,}62+0+2{,}58+6{,}76)=\tfrac{19{,}4}{4}=4{,}85$
    - $\operatorname{cov}(x_2,x_2)=\tfrac14(17{,}81+2{,}62+0{,}01+6{,}66+11{,}42)\approx\tfrac{38{,}53}{4}\approx9{,}63$

    **Egenverdiene.** Spor $=2{,}5+9{,}63=12{,}13$ og $\det S=2{,}5\cdot9{,}63-4{,}85^2=24{,}075-23{,}5225=0{,}5525$. Likningen er

    $$
    \lambda^2-12{,}13\,\lambda+0{,}5525=0\quad\Rightarrow\quad\lambda=\frac{12{,}13\pm\sqrt{12{,}13^2-4\cdot0{,}5525}}{2}=\frac{12{,}13\pm12{,}039}{2}.
    $$

    Altså $\lambda_1\approx12{,}08$ og $\lambda_2\approx0{,}046$.

    **PC1.** $(S-\lambda_1I)\mathbf e=0$ gir $(2{,}5-12{,}08)v_1+4{,}85\,v_2=0$, altså $v_2\approx1{,}976\,v_1$. Retningen $(1;\,1{,}976)$ har lengde $\sqrt{1+1{,}976^2}\approx2{,}215$, så

    $$
    \text{PC1}\approx(0{,}452;\;0{,}892),\qquad \text{PC2}\approx(-0{,}892;\;0{,}452).
    $$

    (PC2 får du gratis i 2D: bytt plass på tallene og skift fortegn på det ene. Sjekk: $0{,}452\cdot(-0{,}892)+0{,}892\cdot0{,}452=0$.)

    **Tolkning.** $\lambda_2\approx0{,}046$ er nesten null. Punktene ligger nesten på en rett linje, og nesten all variansen ligger langs PC1. Det er det figur 3b viser.

    **Projeksjon av første punkt** $(1;\,1{,}6)$: sentrert $(-2;\,-4{,}22)$, så $z=-2\cdot0{,}452-4{,}22\cdot0{,}892\approx-0{,}90-3{,}77=-4{,}67$.
    """),
    })
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 3.7 Andel forklart varians

    Hvor mye av informasjonen beholder vi? Hver egenverdi er variansen langs sin komponent, og summen av dem er den totale variansen. **Andelen forklart varians** (*explained variance ratio*) for komponent $k$ er

    $$
    \frac{\lambda_k}{\lambda_1+\lambda_2+\dots+\lambda_d}.
    $$

    - **Eksempel 1:** $\tfrac{2}{2+0}=100\,\%$ for PC1. Ingenting går tapt.
    - **Tabell 9:** $\tfrac{12{,}08}{12{,}08+0{,}046}=\tfrac{12{,}08}{12{,}13}\approx99{,}6\,\%$ for PC1.
    - **Flere komponenter:** egenverdier $6$, $3$ og $1$ gir $\tfrac{6+3}{10}=90\,\%$ med de to første.

    I sklearn heter dette `pca.explained_variance_ratio_`. Man velger ofte så mange komponenter at man har med for eksempel $90\,\%$ eller $95\,\%$ av variansen.

    ### 3.8 Det samme i numpy

    Her er hele oppskriften for Tabell 9 i fem linjer. `np.linalg.eigh` finner egenverdier og egenvektorer for en symmetrisk matrise (de kommer i stigende rekkefølge, så vi snur dem).
    """)
    return


@app.cell
def _():
    tab9 = np.array([[1, 1.6], [2, 4.2], [3, 5.7], [4, 8.4], [5, 9.2]])

    tab9_centred = tab9 - tab9.mean(axis=0)  # steg 1: sentrer
    tab9_S = tab9_centred.T @ tab9_centred / (len(tab9) - 1)  # steg 2: kovariansmatrisen, del på N−1
    tab9_eigvals, tab9_eigvecs = np.linalg.eigh(tab9_S)  # steg 3–4: egenverdier og normaliserte egenvektorer
    tab9_order = np.argsort(tab9_eigvals)[::-1]  # sorter: størst egenverdi først
    tab9_eigvals, tab9_eigvecs = tab9_eigvals[tab9_order], tab9_eigvecs[:, tab9_order]
    tab9_z = tab9_centred @ tab9_eigvecs[:, 0]  # steg 5: projiser på PC1

    print("S =\n", tab9_S.round(3))
    print("egenverdier:", tab9_eigvals.round(3))
    print("PC1:", tab9_eigvecs[:, 0].round(3), "  (fortegnet kan være snudd)")
    print("andel forklart varians:", (tab9_eigvals / tab9_eigvals.sum()).round(4))
    print("z (1D):", tab9_z.round(2))
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Tallene stemmer med håndregningen. (Den eksakte variansen til $x_2$ er $9{,}632$; notatene runder til $9{,}63$.)

    ### 3.9 Prøv selv: PCA live

    Her kan du endre punktskyen og se alt på én gang: kovariansmatrisen, egenvektorene som piler, andelen varians per komponent og projeksjonen på PC1. Med den andre glidebryteren velger du **din egen** retning. Prøv å finne en retning som gir mer varians enn PC1. Det går ikke.
    """)
    return


@app.function(hide_code=True)
def pca_live_figure(rho, theta_deg):
    """Interactive PCA view. Top left: the cloud with PC arrows (length 2·√λ) and the chosen
    direction with the shadows of the points. Top middle: variance of the shadow for every
    direction angle. Top right: share of variance per component. Bottom: the 1D shadows on
    PC1 and on the chosen direction. Returns (fig, S, eigenvalues, eigenvectors, var_u, angle_pc1)."""
    X, S = pca_live_data(rho)
    lam, V = pca_axes(S)
    th = np.radians(theta_deg)
    u = np.array([np.cos(th), np.sin(th)])
    var_u = float(u @ S @ u)
    a1 = float(np.degrees(np.arctan2(V[1, 0], V[0, 0])) % 180)

    fig = Figure(figsize=(11.5, 6.4), layout="constrained")
    gs = fig.add_gridspec(2, 3, height_ratios=[3.2, 1.45], width_ratios=[1.25, 1.2, 0.55])
    ax = fig.add_subplot(gs[0, 0])
    zu = X @ u
    ax.plot([-6 * u[0], 6 * u[0]], [-6 * u[1], 6 * u[1]], color="#52514e", linestyle="--", linewidth=1.4, label="din retning")
    ax.scatter(zu * u[0], zu * u[1], s=10, color="#52514e", alpha=0.6, zorder=2)
    ax.scatter(X[:, 0], X[:, 1], s=18, color=COLORS[0], alpha=0.6, zorder=3, label="datapunkt")
    for k, (c, name) in enumerate([(COLORS[1], "PC1"), (COLORS[2], "PC2")]):
        tip = 2 * np.sqrt(lam[k]) * V[:, k]
        ax.annotate("", xy=tip, xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=c, lw=2.6), zorder=5)
        ax.text(*(tip * 1.08 + np.array([0.05, 0.05])), name, color=c, fontsize=11, fontweight="bold", zorder=6)
    ax.set_xlim(-4.6, 4.6)
    ax.set_ylim(-3.6, 3.6)
    ax.set_aspect("equal")
    ax.set_xlabel("x₁ (sentrert)")
    ax.set_ylabel("x₂ (sentrert)")
    ax.set_title("Skyen, PC-pilene og din retning (stiplet)")

    ax2 = fig.add_subplot(gs[0, 1])
    angles = np.linspace(0, 180, 361)
    U = np.column_stack([np.cos(np.radians(angles)), np.sin(np.radians(angles))])
    var_curve = np.einsum("ij,jk,ik->i", U, S, U)
    ax2.plot(angles, var_curve, color=COLORS[0], label="varians langs retningen")
    ax2.axvline(a1, color=COLORS[1], linewidth=1.6, label=f"PC1 ({a1:.0f}°): maks = λ₁")
    ax2.axvline((a1 + 90) % 180, color=COLORS[2], linewidth=1.6, label=f"PC2 ({(a1 + 90) % 180:.0f}°): min = λ₂")
    ax2.plot([theta_deg % 180], [var_u], "o", color="#52514e", markersize=9, zorder=5, label=f"din retning: {comma(var_u)}")
    ax2.set_xlim(0, 180)
    ax2.set_ylim(0, 4.6)
    ax2.set_xticks([0, 45, 90, 135, 180])
    ax2.set_xlabel("retningens vinkel θ (grader)")
    ax2.set_ylabel("varians i skyggen")
    ax2.set_title("Varians for hver mulig retning")
    ax2.legend(loc="upper center", fontsize=8.5, ncol=2, columnspacing=1.0, handlelength=1.5)

    ax3 = fig.add_subplot(gs[0, 2])
    share = lam / lam.sum()
    ax3.bar([0, 1], share * 100, color=[COLORS[1], COLORS[2]], width=0.6)
    for k in range(2):
        ax3.text(k, share[k] * 100 + 2, f"{comma(100 * share[k], 0)} %", ha="center", fontsize=10)
    ax3.set_xticks([0, 1])
    ax3.set_xticklabels(["PC1", "PC2"])
    ax3.set_ylim(0, 110)
    ax3.set_ylabel("andel av variansen (%)")
    ax3.set_title("Forklart varians")
    ax3.set_axisbelow(True)
    ax3.grid(axis="x", visible=False)

    ax4 = fig.add_subplot(gs[1, :])
    z1 = X @ V[:, 0]
    jit = np.random.default_rng(1).uniform(-0.13, 0.13, len(z1))
    ax4.scatter(z1, 1 + jit, s=14, color=COLORS[1], alpha=0.8)
    ax4.scatter(zu, 0 + jit, s=14, color="#52514e", alpha=0.8)
    ax4.text(5.1, 1, f"varians {comma(lam[0])}", va="center", fontsize=10, color=COLORS[1])
    ax4.text(5.1, 0, f"varians {comma(var_u)}", va="center", fontsize=10, color="#52514e")
    ax4.set_yticks([1, 0])
    ax4.set_yticklabels(["projeksjon på PC1", "projeksjon på din retning"])
    ax4.set_xlim(-5.5, 6.6)
    ax4.set_ylim(-0.5, 1.5)
    ax4.set_xlabel("posisjon langs linjen (1D-versjonen av dataene)")
    ax4.grid(axis="y", visible=False)
    return fig, S, lam, V, var_u, a1


@app.cell(hide_code=True)
def _():
    pca_rho = mo.ui.slider(-0.95, 0.95, step=0.05, value=0.6, label="**Sammenheng mellom x₁ og x₂** (korrelasjon)", show_value=True)
    pca_theta = mo.ui.slider(0, 180, step=5, value=0, label="**Din retning** θ (grader)", show_value=True)
    return pca_rho, pca_theta


@app.cell(hide_code=True)
def _(pca_rho, pca_theta):
    _fig, _S, _lam, _V, _var_u, _a1 = pca_live_figure(pca_rho.value, pca_theta.value)
    _share = _lam / _lam.sum()
    _gap = _lam[0] - _var_u
    _verdict = (
        "Du har funnet PC1: ingen retning gir mer varians."
        if _gap < 0.01
        else rf"Din retning gir ${tex(_var_u, 2)}$, altså ${tex(_gap, 2)}$ **mindre** enn PC1. Prøv en annen vinkel."
    )
    mo.vstack([
        mo.hstack([pca_rho, pca_theta], justify="start", gap=2),
        mo.hstack([
            mo.md(rf"""
    **Kovariansmatrisen**

    $$S=\begin{{pmatrix}}{tex(_S[0, 0], 2)}&{tex(_S[0, 1], 2)}\\{tex(_S[1, 0], 2)}&{tex(_S[1, 1], 2)}\end{{pmatrix}}$$
    """),
            mo.md(rf"""
    **Egenverdier og egenvektorer**

    $\lambda_1={tex(_lam[0], 2)}$, $\;\text{{PC1}}=({tex(_V[0, 0], 2)};\,{tex(_V[1, 0], 2)})$

    $\lambda_2={tex(_lam[1], 2)}$, $\;\text{{PC2}}=({tex(_V[0, 1], 2)};\,{tex(_V[1, 1], 2)})$
    """),
            mo.md(rf"""
    **Forklart varians**

    PC1: ${tex(100 * _share[0], 1)}\,\%$, PC2: ${tex(100 * _share[1], 1)}\,\%$

    {_verdict}
    """),
        ], justify="start", gap=3, align="start"),
        _fig,
        mo.md(r"""
    *Figur 4.* Øverst til venstre: punktskyen (blå), PC1 og PC2 som piler fra midten (pilene er $2\sqrt{\lambda}$ lange, altså to standardavvik), og din retning som stiplet linje med skyggene av punktene (grå). Øverst i midten: variansen i skyggen for **alle** retninger fra $0°$ til $180°$. Toppen ligger nøyaktig ved PC1, og høyden der er $\lambda_1$. Bunnen ligger ved PC2, $90°$ unna, med høyde $\lambda_2$. Nederst: 1D-versjonen av dataene, på PC1 og på din retning.

    **Prøv:** (1) Dra $\theta$ til toppen av kurven: da ligger den stiplede linjen oppå PC1. (2) Sett sammenhengen til $0{,}95$. Skyen blir en smal pølse, PC1 forklarer nesten alt, og $\lambda_2$ nærmer seg $0$, som i Tabell 9. (3) Sett den til $-0{,}95$: PC1 snur og peker «nedover», som i eksempel 1. (4) Sett den til $0$: da er $S$ diagonal, og PC-ene er bare de gamle aksene $x_1$ og $x_2$. (5) Legg merke til at $\lambda_1+\lambda_2$ alltid er $2{,}25+1=3{,}25$, summen av diagonalen.
    """),
    ])
    return


@app.cell(hide_code=True)
def _():
    exam_trap(r"""
    **Hovedkomponentene er egenvektorene** til kovariansmatrisen (eksamen 2024 oppgave 25). Egenverdiene er **variansen** langs dem. Bland ikke sammen: «PC-ene er gjennomsnittet» (det er sentrum, steg 1), «PC-ene er antall features vi beholder» (det er `n_components`, et valg du gjør) og «PC-ene er egenverdiene» (det er tallene, ikke retningene).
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
    calc_3_1 = mo.ui.number(label=r"$\operatorname{cov}(x_1,x_2)=$")
    calc_3_2 = mo.ui.number(label=r"$\lambda_1=$")
    calc_3_3 = mo.ui.number(label="andel (desimaltall)")
    calc_3_4 = mo.ui.number(label=r"$z=$")
    quiz_3_5 = mc_quiz(
        {
            "Alle punktene ligger på en linje, så det er ingen spredning langs den egenvektoren": r"Riktig. Egenverdien er variansen i den retningen. $0$ betyr at punktene står helt stille langs den, som i eksempel 1 der alle punktene oppfyller $x_1+x_2=3$.",
            "Den egenvektoren er den viktigste komponenten": r"Motsatt. Den viktigste komponenten har **størst** egenverdi. Egenverdi $0$ er den minst viktige, den kan kastes uten å miste noe.",
            "Utregningen er feil, fordi en kovariansmatrise ikke kan ha egenverdi 0": r"Egenverdiene til en kovariansmatrise er aldri negative, men $0$ er helt lovlig. Det skjer når featurene henger perfekt lineært sammen.",
            "Egenvektoren er nullvektoren (0, 0)": r"En egenvektor er aldri nullvektoren, den skal ha lengde $1$. Det er **egenverdien** som er $0$: $S\mathbf e=0\cdot\mathbf e$. I eksempel 1 er $\mathbf e=\tfrac1{\sqrt2}(1,1)$.",
        },
        correct="Alle punktene ligger på en linje, så det er ingen spredning langs den egenvektoren",
    )
    quiz_3_6 = mc_quiz(
        {
            "(1/√2)·(1, 1)": r"Det er vektoren notatene kaller $e_1$, men den har egenverdi $\lambda=0$. PC1 er den med **størst** egenverdi.",
            "(1/√2)·(1, −1)": r"Riktig. Den har egenverdi $\lambda=2$, den største, og peker langs linjen der punktene ligger.",
            "(1, 0), fordi x₁ har størst varians": r"Begge featurene har varians $1$. PCA velger en ny retning som kombinerer dem, ikke en av de gamle aksene.",
            "(2, 1), gjennomsnittet": r"$(2,1)$ er **sentrum** av skyen, der pilene starter. En hovedkomponent er en retning, ikke et punkt.",
        },
        correct="(1/√2)·(1, −1)",
    )
    return calc_3_1, calc_3_2, calc_3_3, calc_3_4, quiz_3_5, quiz_3_6


@app.cell(hide_code=True)
def _(calc_3_1):
    calc_block(
        r"""**Spørsmål 3.1.** Fire datapunkter har $x_1=(2,\,4,\,6,\,8)$ og $x_2=(1,\,3,\,2,\,6)$. Regn ut $\operatorname{cov}(x_1,x_2)$ med $\tfrac1{N-1}$. Svar med tre desimaler.""",
        calc_3_1, 14 / 3, 0.005,
        r"""
    1. Snitt: $\bar x_1=\tfrac{20}{4}=5$ og $\bar x_2=\tfrac{12}{4}=3$.
    2. Avvik: $x_1-\bar x_1=(-3,\,-1,\,1,\,3)$ og $x_2-\bar x_2=(-2,\,0,\,-1,\,3)$.
    3. Gang parvis: $(-3)(-2)=6$, $(-1)(0)=0$, $(1)(-1)=-1$, $(3)(3)=9$. Sum: $14$.
    4. Del på $N-1=3$: $\operatorname{cov}(x_1,x_2)=\tfrac{14}{3}\approx4{,}667$.

    Fellen er å dele på $N=4$, som gir $3{,}5$. Notatene (likn. 103) bruker $N-1$.
    """,
        hint="Trekk fra snittene, gang avvikene parvis, summer, og del på N − 1 = 3.",
    )
    return


@app.cell(hide_code=True)
def _(calc_3_2):
    calc_block(
        r"""**Spørsmål 3.2.** En kovariansmatrise er $S=\begin{pmatrix}5&2\\2&2\end{pmatrix}$. Hva er den **største** egenverdien $\lambda_1$?""",
        calc_3_2, 6.0, 0.01,
        r"""
    $$
    \det(S-\lambda I)=(5-\lambda)(2-\lambda)-2\cdot2=\lambda^2-7\lambda+10-4=\lambda^2-7\lambda+6=0 .
    $$

    Dette faktoriseres som $(\lambda-6)(\lambda-1)=0$, så $\lambda_1=6$ og $\lambda_2=1$.

    **Snarveien:** spor $=5+2=7$ og $\det S=5\cdot2-2\cdot2=6$. To tall med sum $7$ og produkt $6$: $6$ og $1$.

    Kontroll: $6+1=7=5+2$, summen av variansene.
    """,
        hint="Løs (5 − λ)(2 − λ) − 2·2 = 0. To tall med sum 7 (sporet) og produkt 6 (determinanten).",
    )
    return


@app.cell(hide_code=True)
def _(calc_3_3):
    calc_block(
        r"""**Spørsmål 3.3.** Fortsatt $S=\begin{pmatrix}5&2\\2&2\end{pmatrix}$. Hvor stor andel av variansen forklarer PC1? Svar som desimaltall med tre desimaler.""",
        calc_3_3, 6 / 7, 0.005,
        r"""
    Egenverdiene er $6$ og $1$ (spørsmål 3.2). Andelen for PC1 er

    $$
    \frac{\lambda_1}{\lambda_1+\lambda_2}=\frac{6}{6+1}=\frac67\approx0{,}857,
    $$

    altså omtrent $86\,\%$. Nevneren er den totale variansen, som også er sporet $5+2=7$.
    """,
        hint="Andel = λ₁ / (λ₁ + λ₂). Summen av egenverdiene er lik sporet.",
    )
    return


@app.cell(hide_code=True)
def _(calc_3_4):
    calc_block(
        r"""**Spørsmål 3.4.** For samme $S$ er PC1 $=\tfrac1{\sqrt5}(2,\,1)$. Datasettet har snitt $\bar{\mathbf x}=(3,\,3)$. Hva blir 1D-koordinaten $z$ til punktet $\mathbf x=(4,\,5)$? Svar med tre desimaler.""",
        calc_3_4, 4 / np.sqrt(5), 0.005,
        r"""
    **Sjekk først at PC1 stemmer:** $S(2,1)=(5\cdot2+2\cdot1,\;2\cdot2+2\cdot1)=(12,\,6)=6\cdot(2,1)$. Egenverdi $6$, riktig. Lengden av $(2,1)$ er $\sqrt5$, så den normaliserte vektoren er $\tfrac1{\sqrt5}(2,1)$.

    1. Sentrer: $\mathbf x-\bar{\mathbf x}=(4-3,\;5-3)=(1,\,2)$.
    2. Prikkprodukt: $z=\tfrac{1\cdot2+2\cdot1}{\sqrt5}=\tfrac{4}{\sqrt5}\approx1{,}789$.

    Fellene: å glemme å sentrere gir $\tfrac{8+5}{\sqrt5}\approx5{,}814$, og å glemme $\tfrac1{\sqrt5}$ gir $4$.
    """,
        hint="Trekk fra snittet først, og ta så prikkproduktet med den normaliserte vektoren (2, 1)/√5.",
    )
    return


@app.cell(hide_code=True)
def _(quiz_3_5):
    quiz_block(r"**Spørsmål 3.5.** En kovariansmatrise har egenverdiene $2$ og $0$. Hva betyr egenverdien $0$?", quiz_3_5)
    return


@app.cell(hide_code=True)
def _(quiz_3_6):
    quiz_block(r"**Spørsmål 3.6.** I eksempel 1 ($S=\begin{pmatrix}1&-1\\-1&1\end{pmatrix}$) fant vi to normaliserte egenvektorer. Hvilken er PC1?", quiz_3_6)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 4. PCA i praksis med scikit-learn

    ### 4.1 `fit` på train, `transform` på test

    PCA **lærer** noe fra dataene: snittet og hovedkomponentene. Derfor gjelder samme regel som for skalering (01, del 7): **lær aksene på treningsdata, og bruk de samme aksene på testdata.** Tenk på PC-ene som en **kamera-vinkel**. `fit` velger vinkelen fra treningsbildene. `transform` tar bilder fra den vinkelen. Velger du en ny vinkel for testdataene, er tallene ikke lenger sammenlignbare.

    Vi bruker sklearns innebygde sifferdatasett `load_digits`: $1797$ håndskrevne sifre, hvert et bilde på $8\times8=64$ piksler. Det er en liten slektning av MNIST ($28\times28=784$ piksler), og det følger med sklearn, så ingenting må lastes ned. Dette er koden du skal kunne lese:
    """)
    return


@app.cell
def _():
    from sklearn.datasets import load_digits
    from sklearn.decomposition import PCA
    from sklearn.model_selection import train_test_split

    X_digits, y_digits = load_digits(return_X_y=True)  # 1797 bilder, hvert med 8×8 = 64 piksler (features)
    X_train, X_test, y_train, y_test = train_test_split(X_digits, y_digits, test_size=0.25, random_state=0)

    pca = PCA(n_components=2)
    pca.fit(X_train)  # 1) lær aksene (snitt, PC1 og PC2) fra TRENINGSdata
    Z_train = pca.transform(X_train)  # 2) nye koordinater for treningsdata
    Z_test = pca.transform(X_test)  # 3) SAMME akser brukt på testdata, ikke fit_transform!

    print("Form før:", X_test.shape, "   form etter:", Z_test.shape)
    print("Andel varians forklart av PC1 og PC2:", pca.explained_variance_ratio_.round(3))
    return X_digits, X_train, Z_test, y_digits, y_test


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    $64$ features er blitt til $2$. Men legg merke til tallene nederst: PC1 og PC2 forklarer til sammen bare rundt $29\,\%$ av variansen. Det kommer vi tilbake til i del 4.3.

    **En liten feil i notatene (s. 52).** MNIST-koden der er

    ```python
    pca = sklearn.decomposition.PCA(n_components=2)
    pca.fit(x_train)
    X_pca = pca.fit_transform(x_test)   # ← her
    ```

    `fit_transform(x_test)` **fitter PCA på nytt** på testdataene, så `fit(x_train)` på linjen over blir overskrevet. Testdataene brukes til å lære aksene, og det er datalekkasje. Riktig er `pca.transform(x_test)`. Notatene gjør det selv riktig i S-kurve-koden på s. 51 («vi holder oss til god maskinlæringspraksis»), så følg regelen, ikke den ene kodelinjen.

    I Tabell 9-koden (s. 50) brukes `pca.fit_transform(X)` på hele datasettet. Det er greit der, fordi målet bare er å se hva PCA gjør. Notatene sier selv at vi da ikke kunne brukt resultatet til å evaluere en modell.
    """)
    return


@app.cell(hide_code=True)
def _():
    exam_trap(r"""
    Se etter `X_test` inne i `fit(...)` eller `fit_transform(...)`. Det er **alltid** feil, også for PCA. `fit_transform` er bare greit på treningsdata. Riktig mønster: `pca.fit(X_train)`, deretter `pca.transform(X_train)` og `pca.transform(X_test)`.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 4.2 S-kurven: krumme data som PCA likevel klarer

    Notatene (s. 51) lager en «S-formet» flate i tre dimensjoner med `make_s_curve` og reduserer den til to dimensjoner med PCA, med `fit` på train og `transform` på test. Fargen viser hvor langt ut langs S-en hvert punkt ligger.
    """)
    return


@app.function(hide_code=True)
def scurve_figure():
    """make_s_curve in 3D (left) and its 2D PCA (fit on train, transform on test) (right)."""
    from sklearn.datasets import make_s_curve
    from sklearn.decomposition import PCA
    from sklearn.model_selection import train_test_split

    S_points, S_color = make_s_curve(n_samples=1000, random_state=0)
    Xtr, Xte, ctr, cte = train_test_split(S_points, S_color, random_state=0)
    pca = PCA(n_components=2).fit(Xtr)
    Z = pca.transform(Xte)
    r = pca.explained_variance_ratio_

    fig = Figure(figsize=(10.5, 4.2), layout="constrained")
    ax1 = fig.add_subplot(1, 2, 1, projection="3d")
    ax1.scatter(S_points[:, 0], S_points[:, 1], S_points[:, 2], c=S_color, cmap="viridis", s=6, depthshade=False)
    ax1.view_init(elev=12, azim=-70)
    ax1.set_xlabel("x")
    ax1.set_ylabel("y (bredden)")
    ax1.set_zlabel("z")
    ax1.set_title("S-kurven i 3D (1000 punkter)")
    ax2 = fig.add_subplot(1, 2, 2)
    sc = ax2.scatter(Z[:, 0], Z[:, 1], c=cte, cmap="viridis", s=12)
    ax2.set_aspect("equal")
    ax2.set_xlabel(f"PC1 ({comma(100 * r[0], 0)} % av variansen)")
    ax2.set_ylabel(f"PC2 ({comma(100 * r[1], 0)} %)")
    ax2.set_title(f"PCA av testdata: {comma(100 * r.sum(), 0)} % av variansen beholdt")
    fig.colorbar(sc, ax=ax2, label="posisjon langs S-en", shrink=0.85)
    return fig


@app.cell(hide_code=True)
def _():
    mo.vstack([
        scurve_figure(),
        mo.md(r"""
    *Figur 5.* Venstre: S-kurven, en bøyd flate i 3D. Høyre: PCA til 2D, fittet på treningsdata og brukt på testdata, som notatenes figur 26. PCA har valgt å se S-en **forfra** og kastet bredden (den retningen med minst spredning). S-en er fortsatt bøyd, men fargene ligger i riktig rekkefølge, og ingen deler av kurven havner oppå hverandre.
    """),
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Notatene konkluderer: **PCA kan fungere på ikke-lineære data, så lenge variansen kan representeres lineært**, altså langs rette retninger. S-en er krum, men den er nesten «flat» i én retning (bredden), og det er nok for PCA. PCA retter ikke ut S-en. Den finner bare den beste kameravinkelen.

    ### 4.3 Bilder av sifre: to komponenter er ikke nok

    Notatene (s. 52) gjør det samme med MNIST og ser at to komponenter **ikke** er nok: sifrene ligger oppå hverandre i figur 27b. Vi gjør det med de mindre sifferbildene fra del 4.1.
    """)
    return


@app.function(hide_code=True)
def digits_pca_figure(Z, y, X_fit):
    """Left: test digits in the 2D PCA space (coloured by true digit, labels at the medians).
    Right: cumulative explained variance for PCA fitted on X_fit, with 2 components and 90 % marked."""
    from sklearn.decomposition import PCA

    cmap = plt.get_cmap("tab10")
    cum = np.cumsum(PCA().fit(X_fit).explained_variance_ratio_)
    k90 = int(np.argmax(cum >= 0.9) + 1)
    fig = Figure(figsize=(11, 4.4), layout="constrained")
    ax1, ax2 = fig.subplots(1, 2)
    for d in range(10):
        m = y == d
        ax1.scatter(Z[m, 0], Z[m, 1], s=10, color=cmap(d), alpha=0.7)
        med = np.median(Z[m], axis=0)
        ax1.text(*med, str(d), fontsize=13, fontweight="bold", ha="center", va="center", color=cmap(d),
                 bbox=dict(boxstyle="circle,pad=0.15", fc="#fcfcfb", ec=cmap(d), alpha=0.9))
    ax1.set_xlabel("PC1")
    ax1.set_ylabel("PC2")
    ax1.set_title("Sifrene (testdata) etter PCA til 2D")
    ax2.plot(np.arange(1, len(cum) + 1), 100 * cum, color=COLORS[0])
    ax2.plot([2], [100 * cum[1]], "o", color=COLORS[1], zorder=5)
    ax2.annotate(f"2 komponenter: {comma(100 * cum[1], 0)} %", (2, 100 * cum[1]), xytext=(10, 22), textcoords="offset points",
                 ha="left", fontsize=10, color=COLORS[1], arrowprops=dict(arrowstyle="-", color=COLORS[1]))
    ax2.plot([k90], [100 * cum[k90 - 1]], "o", color=COLORS[2], zorder=5)
    ax2.annotate(f"{k90} komponenter: 90 %", (k90, 100 * cum[k90 - 1]), xytext=(18, -30), textcoords="offset points",
                 ha="left", fontsize=10, color=COLORS[2], arrowprops=dict(arrowstyle="-", color=COLORS[2]))
    ax2.axhline(90, color=INK_MUTED, linewidth=1, linestyle="--")
    ax2.set_xlim(0, 64)
    ax2.set_ylim(0, 102)
    ax2.set_xlabel("antall hovedkomponenter")
    ax2.set_ylabel("andel forklart varians, samlet (%)")
    ax2.set_title("Hvor mange komponenter trengs?")
    return fig, k90, cum[1]


@app.cell(hide_code=True)
def _(X_train, Z_test, y_test):
    _fig, _k90, _c2 = digits_pca_figure(Z_test, y_test, X_train)
    mo.vstack([
        _fig,
        mo.md(rf"""
    *Figur 6.* Venstre: testbildene etter PCA til 2D, farget etter hvilket siffer de egentlig er (PCA fikk **ikke** se fasiten). Noen sifre, som 0 og 4, ligger litt for seg selv, men de fleste overlapper. Høyre: hvor mye av variansen vi beholder med $1, 2, \dots, 64$ komponenter. To komponenter gir bare ${tex(100 * _c2, 0)}\,\%$. For å nå $90\,\%$ trengs ${_k90}$ komponenter.
    """),
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Variansen i sifferbilder er spredt over **mange** retninger: hvor tykk streken er, hvor skjev, hvor stor, om sløyfen er åpen. To rette retninger fanger bare en liten del av dette. For MNIST er det enda verre: notatene sier at PCA «fra 728 til to dimensjoner» ikke er egnet. **En liten skrivefeil:** det skal være $784$ ($28\times28$), som koden på s. 51 også bruker.

    Det betyr ikke at PCA er ubrukelig på bilder. Med for eksempel $20$–$50$ komponenter er PCA et godt **forarbeid**: støy fjernes, og dataene blir mye mindre. Men for å **se** sifrene i 2D trenger vi noe annet. Det er t-SNE (del 5).

    ### 4.4 Trenger PCA «lineære» data?

    Notatene sier to ting som kan virke motstridende:

    - s. 51: PCA «kan fungere på ikke-lineære data» så lenge variansen kan representeres lineært;
    - s. 54 (sammenligningen): «PCA trenger lineært separerbare data».

    **Det presise er s. 51.** PCA finner bare **rette** (lineære) retninger. Den bruker **ikke** klassene (den vet ikke hvilke punkter som hører sammen), så den krever ikke at klasser kan skilles med en rett linje. Det som avgjør, er om strukturen i dataene ligger langs rette retninger. Figur 7 viser begge tilfellene.
    """)
    return


@app.function(hide_code=True)
def linearity_figure():
    """Top: two classes that are NOT linearly separable (disc inside a ring) on a tilted
    plane in 3D; PCA to 2D keeps them perfectly. Bottom: an elliptical ring in 2D coloured by
    angle; PCA to 1D folds the ring, so opposite sides land on the same spot."""
    rng = np.random.default_rng(5)
    n = 300
    r = np.concatenate([rng.uniform(0, 1, n // 2), rng.uniform(2, 3, n // 2)])
    ang = rng.uniform(0, 2 * np.pi, n)
    lab = np.repeat([0, 1], n // 2)
    local = np.column_stack([r * np.cos(ang), r * np.sin(ang), rng.normal(0, 0.08, n)])
    a = np.radians(50)
    R = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    X3 = local @ R.T
    Xc = X3 - X3.mean(axis=0)
    lam, V = pca_axes(np.cov(Xc.T))
    Z2 = Xc @ V[:, :2]

    t = np.sort(rng.uniform(0, 2 * np.pi, 250))
    ring = np.column_stack([3 * np.cos(t), 1.4 * np.sin(t)]) + rng.normal(0, 0.08, (250, 2))
    rc = ring - ring.mean(axis=0)
    lam2, V2 = pca_axes(np.cov(rc.T))
    z1 = rc @ V2[:, 0]

    fig = Figure(figsize=(11, 7.4), layout="constrained")
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 0.9])
    ax1 = fig.add_subplot(gs[0, 0], projection="3d")
    for k, name in enumerate(["klasse A (indre skive)", "klasse B (ytre ring)"]):
        m = lab == k
        ax1.scatter(Xc[m, 0], Xc[m, 1], Xc[m, 2], s=7, color=COLORS[k], depthshade=False, label=name)
    ax1.view_init(elev=15, azim=-55)
    ax1.set_xlabel("x₁")
    ax1.set_ylabel("x₂")
    ax1.set_zlabel("x₃")
    ax1.set_title("(a) To klasser som IKKE kan skilles med en rett linje")
    ax1.legend(loc="upper left", fontsize=9)
    ax2 = fig.add_subplot(gs[0, 1])
    for k in range(2):
        m = lab == k
        ax2.scatter(Z2[m, 0], Z2[m, 1], s=9, color=COLORS[k])
    ax2.set_aspect("equal")
    ax2.set_xlabel("PC1")
    ax2.set_ylabel("PC2")
    ax2.set_title(f"(b) PCA til 2D: alt bevart ({comma(100 * lam[:2].sum() / lam.sum(), 1)} % av variansen)")

    ax3 = fig.add_subplot(gs[1, 0])
    ax3.scatter(rc[:, 0], rc[:, 1], c=t, cmap="twilight", s=14)
    ax3.annotate("", xy=2.8 * V2[:, 0], xytext=-2.8 * V2[:, 0], arrowprops=dict(arrowstyle="-|>", color=COLORS[1], lw=2))
    ax3.text(2.9, 0.15, "PC1", color=COLORS[1], fontsize=10)
    ax3.set_aspect("equal")
    ax3.set_xlim(-3.8, 3.8)
    ax3.set_xlabel("x₁")
    ax3.set_ylabel("x₂")
    ax3.set_title("(c) En ring: krum struktur, farge = plass på ringen")
    ax4 = fig.add_subplot(gs[1, 1])
    jit = np.random.default_rng(0).uniform(-0.3, 0.3, len(z1))
    ax4.scatter(z1, jit, c=t, cmap="twilight", s=14)
    ax4.set_ylim(-1.2, 1.2)
    ax4.set_yticks([])
    ax4.set_xlabel("posisjon langs PC1")
    ax4.set_title("(d) PCA til 1D: øvre og nedre halvdel blandes")
    ax4.grid(axis="y", visible=False)
    return fig


@app.cell(hide_code=True)
def _():
    mo.vstack([
        linearity_figure(),
        mo.md(r"""
    *Figur 7.* Øverst: klasse A er en skive, og klasse B er en ring rundt den. Ingen rett linje kan skille dem. Men alle punktene ligger nesten i et flatt, skrått plan, og PCA til 2D (b) bevarer bildet perfekt. PCA brydde seg ikke om klassene. Nederst: punktene ligger på en ring, en **krum** struktur. Fargen følger ringen rundt. Én rett retning kan ikke «rulle ut» en ring: i (d) havner punkter fra øvre og nedre halvdel (ulike farger) på samme sted. Her strekker PCA ikke til, fordi strukturen ikke ligger langs en rett retning.
    """),
    ])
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
            "pca.fit(X_train), deretter pca.transform(X_test)": r"Riktig. Aksene læres fra treningsdata og brukes uendret på testdata. Samme regel som for skalering (01, del 7).",
            "pca.fit(X_train), deretter pca.fit_transform(X_test)": r"Dette er linjen fra notatenes MNIST-kode. `fit_transform` fitter PCA **på nytt** på testdataene og overskriver aksene fra train. Det er lekkasje.",
            "pca.fit(X) på hele datasettet, deretter train_test_split": r"Da er aksene lært med testdataene inkludert. Testdataene er ikke lenger usette: lekkasje.",
            "pca.fit(X_test), deretter pca.transform(X_train)": r"Baklengs. Testdata skal aldri brukes til å tilpasse noe.",
        },
        correct="pca.fit(X_train), deretter pca.transform(X_test)",
    )
    quiz_4_2 = mc_quiz(
        {
            "PCA virker bare hvis klassene kan skilles med en rett linje": r"Dette er formuleringen på s. 54, og den er upresis. PCA bruker ikke klassene. Figur 7a–b viser at klasser som ikke kan skilles med en linje, bevares fint.",
            "PCA finner bare rette retninger, men bruker ikke klassene og krever ikke at de kan skilles med en linje": r"Riktig. Det som avgjør, er om **strukturen** (variansen) ligger langs rette retninger, som for S-kurven og skiven-i-ringen, men ikke for ringen i figur 7c–d.",
            "PCA virker like godt på alle krumme strukturer": r"Nei. PCA kan bare projisere langs rette retninger. En ring kan ikke rulles ut (figur 7d).",
            "PCA krever at featurene er ukorrelerte før man starter": r"Motsatt. PCA er nettopp nyttig når featurene er **korrelerte**: da kan få komponenter fange mye. Det er PC-ene som blir ukorrelerte.",
        },
        correct="PCA finner bare rette retninger, men bruker ikke klassene og krever ikke at de kan skilles med en linje",
    )
    quiz_4_3 = mc_quiz(
        {
            "S-kurven er egentlig lineær": r"S-kurven er krum. Den er bare nesten flat i én retning (bredden), og den retningen kan kastes.",
            "S-kurven har én retning med lite spredning, mens variansen i sifrene er fordelt over mange retninger": r"Riktig. To komponenter fanger $87\,\%$ av S-kurven, men bare rundt $29\,\%$ av sifrene (figur 5 og 6).",
            "Sifferdatasettet har for få datapunkter": r"$1797$ bilder er nok til å finne komponentene. Problemet er at to rette retninger ikke kan beskrive så mange måter å variere på.",
            "PCA ble fittet på testdata for sifrene": r"I vår kode ble PCA fittet på treningsdata (del 4.1). Lekkasje ville uansett ikke gjort figuren dårligere, bare evalueringen urettferdig.",
        },
        correct="S-kurven har én retning med lite spredning, mens variansen i sifrene er fordelt over mange retninger",
    )
    return quiz_4_1, quiz_4_2, quiz_4_3


@app.cell(hide_code=True)
def _(quiz_4_1):
    quiz_block(r"**Spørsmål 4.1.** Hvilken kode bruker PCA riktig når modellen skal evalueres på testdata?", quiz_4_1)
    return


@app.cell(hide_code=True)
def _(quiz_4_2):
    quiz_block(r"**Spørsmål 4.2.** Hva er det mest presise om PCA og linearitet?", quiz_4_2)
    return


@app.cell(hide_code=True)
def _(quiz_4_3):
    quiz_block(r"**Spørsmål 4.3.** To PCA-komponenter beskriver S-kurven godt, men ikke sifferbildene. Hvorfor?", quiz_4_3)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 5. SNE og t-SNE: behold naboene

    PCA spør «hvilke retninger har mest spredning?». **SNE** (*stochastic neighbor embedding*) spør noe helt annet: «hvem er naboer med hvem?». Den prøver ikke å bevare avstander eller varians, bare **nabolag** (*neighbourhoods*).

    ### 5.1 Metafor: en bordplassering

    Du skal lage bordplassering til et stort selskap. Du vet hvem som er gode venner. Målet: venner skal sitte **nær hverandre**. Om to fremmede sitter i hver sin ende av salen eller to bord unna, spiller mindre rolle.

    1. Først setter du alle på **tilfeldige** plasser.
    2. Så flytter du folk **litt og litt**, slik at venner kommer nærmere hverandre.
    3. Du stopper når plasseringen passer godt med vennskapene.

    Det er SNE. «Vennskapene» er nabolagene i de mange dimensjonene. «Salen» er 2D-kartet. Og «hvor misfornøyde gjestene er» måles med **KL-divergens**. (Metaforen halter litt: i SNE er vennskap ikke ja/nei, men en sannsynlighet mellom $0$ og $1$.)

    ### 5.2 Steg 1: nabosannsynligheter i høy dimensjon

    For hvert punkt $x_i$ legger SNE en **gausskurve** (normalfordeling, 00 del 5.3) over punktet. Nære punkter får høy verdi, fjerne punkter nesten null. Så normaliserer vi slik at verdiene summerer til $1$. Resultatet er $p_{j\mid i}$: sannsynligheten for at $x_i$ ville valgt $x_j$ som nabo.

    $$
    p_{j\mid i}=\frac{\exp\!\big(-d_{ij}^2/2\sigma_i^2\big)}{\sum_{k\neq i}\exp\!\big(-d_{ik}^2/2\sigma_i^2\big)} ,
    $$

    der $d_{ij}$ er avstanden mellom $x_i$ og $x_j$, og $\sigma_i$ er bredden på gausskurven rundt $x_i$.

    **Eksempel med tall.** Punktet $x_i$ har tre andre punkter, $A$, $B$ og $C$, i avstand $1$, $2$ og $3$. Med $\sigma=1$:

    | | $d$ | $e^{-d^2/2}$ | $p_{j\mid i}$ (del på summen $0{,}753$) |
    |---|---|---|---|
    | $A$ | $1$ | $0{,}607$ | $0{,}806$ |
    | $B$ | $2$ | $0{,}135$ | $0{,}180$ |
    | $C$ | $3$ | $0{,}011$ | $0{,}015$ |

    $A$ er nesten helt sikkert naboen, $C$ nesten aldri. Dette regnes i det opprinnelige rommet med alle dimensjonene, og fordelingen kalles $P$.

    (Notatene formulerer $p_{j\mid i}$ motsatt vei, som at $x_j$ velger $x_i$. Det vanlige er at $x_i$ velger $x_j$, som her, men det er ikke testet på eksamen.)
    """)
    return


@app.function(hide_code=True)
def neighbour_figure():
    """Left: the numeric example (point i and neighbours at distance 1, 2, 3 with Gaussian
    rings and p_{j|i}). Right: Gaussian similarity exp(-d²/2) versus the t-distribution
    similarity 1/(1 + d²), with the distances where each falls to 0.1 marked."""
    d = np.array([1.0, 2.0, 3.0])
    w = np.exp(-(d**2) / 2)
    p = w / w.sum()
    angs = np.radians([20, 150, 260])
    pts = np.column_stack([d * np.cos(angs), d * np.sin(angs)])

    fig = Figure(figsize=(11, 4.3), layout="constrained")
    ax1, ax2 = fig.subplots(1, 2, width_ratios=[1, 1.25])
    for rr, al in [(1, 0.35), (2, 0.2), (3, 0.1)]:
        ax1.add_patch(plt.Circle((0, 0), rr, color=COLORS[0], alpha=al, linewidth=0, zorder=1))
    ax1.plot(0, 0, "o", color="#0b0b0b", markersize=9, zorder=4)
    ax1.text(0.12, -0.3, "xᵢ", fontsize=12, zorder=5)
    for (x, y), name, pj in zip(pts, "ABC", p):
        ax1.plot(x, y, "o", color=COLORS[1], markersize=10, zorder=4)
        ax1.text(x + 0.18, y + 0.15, f"{name}: p = {comma(pj, 3)}", fontsize=10, zorder=5, color="#0b0b0b")
    ax1.set_xlim(-3.6, 3.6)
    ax1.set_ylim(-3.6, 3.0)
    ax1.set_aspect("equal")
    ax1.set_xlabel("dimensjon 1")
    ax1.set_ylabel("dimensjon 2")
    ax1.set_title("Gausskurven rundt xᵢ gir p for hver nabo")

    dd = np.linspace(0, 5, 400)
    g = np.exp(-(dd**2) / 2)
    tt = 1 / (1 + dd**2)
    ax2.plot(dd, g, color=COLORS[0], label="Gauss, exp(−d²/2): brukt i høy dimensjon (P)")
    ax2.plot(dd, tt, color=COLORS[1], label="t-fordeling, 1/(1 + d²): brukt i 2D-kartet (Q)")
    dg, dt = np.sqrt(2 * np.log(10)), 3.0
    ax2.axhline(0.1, color=INK_MUTED, linewidth=1, linestyle="--")
    ax2.plot([dg], [0.1], "o", color=COLORS[0], zorder=5)
    ax2.plot([dt], [0.1], "o", color=COLORS[1], zorder=5)
    ax2.annotate(f"likhet 0,1 ved d = {comma(dg)}", (dg, 0.1), xytext=(-8, 40), textcoords="offset points", ha="right",
                 fontsize=9.5, color=COLORS[0], arrowprops=dict(arrowstyle="-", color=COLORS[0]))
    ax2.annotate("... men først ved d = 3 i kartet", (dt, 0.1), xytext=(14, 36), textcoords="offset points", ha="left",
                 fontsize=9.5, color=COLORS[1], arrowprops=dict(arrowstyle="-", color=COLORS[1]))
    ax2.set_xlim(0, 5)
    ax2.set_ylim(0, 1.05)
    ax2.set_xlabel("avstand d")
    ax2.set_ylabel("likhet (før normalisering)")
    ax2.set_title("t-fordelingen har en tykkere hale")
    ax2.legend(loc="upper right", fontsize=9)
    return fig


@app.cell(hide_code=True)
def _():
    mo.vstack([
        neighbour_figure(),
        mo.md(r"""
    *Figur 8.* Venstre: tallene fra tabellen. De blå ringene viser gausskurven rundt $x_i$ (mørkest nærmest). $A$ ligger i den mørke ringen og får nesten all sannsynligheten. Høyre: de to «likhetskurvene» SNE og t-SNE bruker (del 5.5). Begge starter i $1$. Nær toppen synker t-fordelingen (oransje) faktisk litt raskere, som notatene sier, men langt ute synker den mye saktere: den har en **tykkere hale**.
    """),
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 5.3 Steg 2–3: tilfeldig start, og flytt punktene med gradient descent

    Nå lager vi kartet (notatene s. 53):

    1. Alle punktene får **tilfeldige** plasser i 2D.
    2. I kartet regner vi de samme nabosannsynlighetene, nå kalt $Q$.
    3. Punktene **flyttes litt og litt** slik at $Q$ blir mest mulig lik $P$. Det gjøres med **gradient descent** (02, del 5): regn ut hvilken vei hvert punkt bør flyttes for at tapet skal synke, og ta et lite steg.

    Merk hva som blir optimert: ikke vekter i en modell, men **posisjonene til punktene selv**. Hvert punkt har sine egne to koordinater som «parametre». Dette er grunnen til at t-SNE ikke kan brukes på nye data (del 6).

    Figur 9 viser dette i en liten t-SNE skrevet i numpy: $45$ punkter i $10$ dimensjoner, i tre grupper. Gruppene brukes bare til å fargelegge. Algoritmen ser dem ikke.
    """)
    return


@app.function(hide_code=True)
def neighbour_probs(D2, perplexity, tol=1e-5):
    """Conditional neighbour probabilities p_{j|i} from squared distances D2. For each point,
    the Gaussian width is found by bisection so that the perplexity 2^H (here e^H with ln)
    matches the requested value. Row i holds p_{j|i}."""
    n = len(D2)
    P = np.zeros((n, n))
    target = np.log(perplexity)
    for i in range(n):
        d = np.delete(D2[i], i)
        lo, hi, beta = 0.0, np.inf, 1.0  # beta = 1 / (2σ²)
        for _ in range(100):
            w = np.exp(-(d - d.min()) * beta)
            p = w / w.sum()
            H = -np.sum(p * np.log(p + 1e-300))
            if abs(H - target) < tol:
                break
            if H > target:
                lo = beta
                beta = beta * 2 if hi == np.inf else (beta + hi) / 2
            else:
                hi = beta
                beta = (beta + lo) / 2
        P[i, np.arange(n) != i] = p
    return P


@app.function(hide_code=True)
def mini_tsne(X, perplexity=5.0, n_iter=300, lr=20.0, seed=1, snaps=(0, 10, 40, 300)):
    """A tiny t-SNE: Gaussian P in the original space, Student-t Q in 2D, plain gradient
    descent with momentum on the 2D positions. Returns (snapshots {iteration: Y}, KL per iteration)."""
    n = len(X)
    D2 = ((X[:, None, :] - X[None, :, :]) ** 2).sum(-1)
    Pc = neighbour_probs(D2, perplexity)
    P = np.maximum((Pc + Pc.T) / (2 * n), 1e-12)
    rng = np.random.default_rng(seed)
    Y = rng.normal(0, 1.0, (n, 2))  # step 1: random positions
    vel = np.zeros_like(Y)
    off = ~np.eye(n, dtype=bool)
    snapshots, kls = {}, []
    for it in range(n_iter + 1):
        diff = Y[:, None, :] - Y[None, :, :]
        num = 1 / (1 + (diff**2).sum(-1))  # t-distribution similarity
        np.fill_diagonal(num, 0)
        Q = np.maximum(num / num.sum(), 1e-12)
        kls.append(float(np.sum(P[off] * np.log(P[off] / Q[off]))))
        if it in snaps:
            snapshots[it] = Y.copy()
        grad = 4 * (((P - Q) * num)[:, :, None] * diff).sum(axis=1)  # gradient of KL(P || Q)
        vel = 0.7 * vel - lr * grad
        Y = Y + vel
    return snapshots, np.array(kls)


@app.function(hide_code=True)
def mini_tsne_data():
    """45 points in 10 dimensions, three groups of 15 (labels only used for colour)."""
    rng = np.random.default_rng(3)
    centers = rng.normal(0, 4, (3, 10))
    X = np.vstack([c + rng.normal(0, 1, (15, 10)) for c in centers])
    return X, np.repeat([0, 1, 2], 15)


@app.function(hide_code=True)
def mini_tsne_figure():
    """Snapshots of the tiny t-SNE (top) and the KL divergence per iteration (bottom)."""
    X, lab = mini_tsne_data()
    snaps = (0, 10, 40, 300)
    shots, kls = mini_tsne(X, snaps=snaps)
    fig = Figure(figsize=(11.5, 6.2), layout="constrained")
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 0.8])
    names = {0: "tilfeldig start"}
    for col, it in enumerate(snaps):
        ax = fig.add_subplot(gs[0, col])
        Y = shots[it] - shots[it].mean(axis=0)
        for k in range(3):
            m = lab == k
            ax.scatter(Y[m, 0], Y[m, 1], s=16, color=COLORS[k])
        lim = np.abs(Y).max() * 1.15
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal")
        ax.set_xticklabels([])
        ax.set_yticklabels([])
        ax.set_title(f"Steg {it}" + (f" ({names[it]})" if it in names else "") + f"\nKL = {comma(kls[it], 2)}", fontsize=10.5)
        if col == 0:
            ax.set_ylabel("kartets dimensjon 2")
        ax.set_xlabel("dimensjon 1")
    ax = fig.add_subplot(gs[1, :])
    ax.plot(np.arange(len(kls)), kls, color=COLORS[0])
    for it in snaps:
        ax.plot([it], [kls[it]], "o", color="#52514e", zorder=5)
    ax.set_xlim(0, len(kls) - 1)
    ax.set_ylim(0, kls.max() * 1.08)
    ax.set_xlabel("gradient descent-steg")
    ax.set_ylabel("KL(P ‖ Q)")
    ax.set_title("Tapet synker mens punktene flyttes")
    return fig


@app.cell(hide_code=True)
def _():
    mo.vstack([
        mini_tsne_figure(),
        mo.md(r"""
    *Figur 9.* Øverst: kartet etter $0$, $10$, $40$ og $300$ steg med gradient descent. I starten ligger punktene tilfeldig, og KL-divergensen er stor. Steg for steg trekkes naboer mot hverandre, og de tre gruppene skilles. Nederst: KL-divergensen for hvert steg. Den synker raskt og flater ut. Fargene er bare for oss; algoritmen fikk aldri vite gruppene.
    """),
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 5.4 KL-divergens: hvor dårlig passer kartet?

    Vi trenger et tall som sier hvor ulik $Q$ (kartet) er $P$ (virkeligheten). SNE bruker **Kullback–Leibler-divergens** (*KL divergence*), også kalt **relativ entropi** (notatene likn. 114):

    $$
    D_{KL}(P\Vert Q)=\sum_x P(x)\log\frac{P(x)}{Q(x)} .
    $$

    Med ord: for hvert utfall, se på forholdet mellom det som **faktisk** er sant ($P$) og det kartet **sier** ($Q$), ta logaritmen, og vekt med hvor viktig utfallet er ifølge $P$. Notatenes tolkning: KL er hvor **overrasket** du blir hvis du bruker $Q$ når dataene egentlig følger $P$.

    **Slektskap med kryss-entropi (02, del 9).** $D_{KL}(P\Vert Q)=H(P,Q)-H(P)$: hvor mye større kryss-entropien er enn den minste mulige. Eksempelet fra 02, $p=(0{,}7;\,0{,}3)$ og $q=(0{,}6;\,0{,}4)$, ga $H(p,q)\approx0{,}632$ og $H(p)\approx0{,}611$, så $D_{KL}\approx0{,}021$.

    **Regneeksempel** (vi bruker naturlig logaritme $\ln$). $P=(0{,}5;\,0{,}5)$ og $Q=(0{,}8;\,0{,}2)$:

    $$
    D_{KL}(P\Vert Q)=0{,}5\ln\frac{0{,}5}{0{,}8}+0{,}5\ln\frac{0{,}5}{0{,}2}=0{,}5\cdot(-0{,}470)+0{,}5\cdot0{,}916\approx0{,}223 .
    $$

    Og motsatt vei:

    $$
    D_{KL}(Q\Vert P)=0{,}8\ln\frac{0{,}8}{0{,}5}+0{,}2\ln\frac{0{,}2}{0{,}5}=0{,}8\cdot0{,}470+0{,}2\cdot(-0{,}916)\approx0{,}193 .
    $$

    **To egenskaper du må kunne (notatene s. 53):**

    1. **Ikke-negativ:** $D_{KL}(P\Vert Q)\geq0$, og den er $0$ bare når $Q=P$. Enkeltledd kan være negative (som $-0{,}470$ over), men summen blir aldri det.
    2. **Asymmetrisk:** $D_{KL}(P\Vert Q)\neq D_{KL}(Q\Vert P)$ generelt ($0{,}223$ mot $0{,}193$). Derfor heter det «divergens» og ikke «avstand».

    **Hvorfor asymmetrien er nyttig i SNE.** Er $P$ stor (ekte naboer) men $Q$ liten (langt fra hverandre i kartet), blir $\log\tfrac PQ$ stort, og det vektes med den store $P$: **stor straff**. Er $P$ liten (ikke naboer) men $Q$ stor, blir straffen liten, fordi leddet vektes med den lille $P$. SNE straffer altså mest å **skille ekte naboer**. Det er derfor den bevarer nabolag så godt (eksamen 2025 oppgave 7.3).
    """)
    return


@app.cell(hide_code=True)
def _():
    exam_trap(r"""
    KL-divergensen måles mellom fordelingen i **høy** dimensjon ($P$) og fordelingen i **lav** dimensjon ($Q$) (eksamen 2024 oppgave 28). Den måler forskjell mellom **sannsynlighetsfordelinger**, ikke korrelasjon. Og det er **perplexity**, ikke KL, som bestemmer hvor mange naboer som teller. Formålet med å minimere den er å **bevare** nabolag, ikke å «endre nabolagene mest mulig» eller «garantere lineært separerbare klynger» (2025 oppgave 7.3).
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 5.5 t-SNE: en tykkere hale i kartet

    I 2008 forbedret Laurens van der Maaten og Geoffrey Hinton SNE med én liten endring: **Gauss i høy dimensjon, men t-fordeling i lav dimensjon**. Det kalles **t-SNE**. t-fordelingen ligner på gausskurven, men den har en **lengre, tykkere hale** (figur 8, høyre).

    **Hvorfor hjelper det?** I $784$ dimensjoner er det plass til at et punkt har mange naboer i «middels» avstand. I et 2D-kart er det ikke plass til alle: de blir **trengt sammen** i midten. Det kalles *crowding*-problemet. Med en tykk hale i kartet kan «middels nære» punkter plasseres **lenger unna** og likevel få samme likhet. I figur 8 har Gauss likhet $0{,}1$ ved avstand $2{,}15$, men t-fordelingen når $0{,}1$ først ved avstand $3$. Resultatet er at gruppene skilles tydeligere, og punktene får mindre like sannsynligheter (som notatene sier).

    ### 5.6 t-SNE på sifrene

    I sklearn er t-SNE én linje (notatene s. 53):

    ```python
    from sklearn.manifold import TSNE
    tsne = TSNE(n_components=2, perplexity=30, init="random", random_state=0)
    X_embedded = tsne.fit_transform(X)   # fit og transform i ett, på de SAMME dataene
    ```

    Figur 10 sammenligner PCA og t-SNE på de samme $600$ sifferbildene.
    """)
    return


@app.function(hide_code=True)
def run_tsne(X, perplexity, seed=0):
    """sklearn t-SNE to 2D with a fixed seed."""
    from sklearn.manifold import TSNE

    return TSNE(n_components=2, perplexity=perplexity, init="random", learning_rate="auto",
                random_state=seed, max_iter=750).fit_transform(X)


@app.cell(hide_code=True)
def _(X_digits, y_digits):
    # Precompute every t-SNE run once (about 2 s in total): 600 random digit images, fixed seeds.
    tsne_idx = np.random.default_rng(0).choice(len(X_digits), 600, replace=False)
    tsne_X, tsne_y = X_digits[tsne_idx], y_digits[tsne_idx]
    tsne_runs = {perp: run_tsne(tsne_X, perp) for perp in (2, 5, 30, 100)}
    return tsne_X, tsne_runs, tsne_y


@app.function(hide_code=True)
def scatter_digits(ax, Z, y, title, labels=True, s=9):
    """Scatter of a 2D embedding coloured by digit, with the digit written at each group's median."""
    cmap = plt.get_cmap("tab10")
    for d in range(10):
        m = y == d
        ax.scatter(Z[m, 0], Z[m, 1], s=s, color=cmap(d), alpha=0.75)
        if labels:
            med = np.median(Z[m], axis=0)
            ax.text(*med, str(d), fontsize=12, fontweight="bold", ha="center", va="center", color=cmap(d),
                    bbox=dict(boxstyle="circle,pad=0.15", fc="#fcfcfb", ec=cmap(d), alpha=0.9))
    ax.set_title(title)
    ax.set_xticklabels([])
    ax.set_yticklabels([])


@app.function(hide_code=True)
def pca_vs_tsne_figure(X, y, Z_tsne):
    """PCA (left) and t-SNE (right) of the same digit images."""
    from sklearn.decomposition import PCA

    Z_pca = PCA(n_components=2).fit_transform(X)
    fig = Figure(figsize=(11, 4.9), layout="constrained")
    ax1, ax2 = fig.subplots(1, 2)
    scatter_digits(ax1, Z_pca, y, "PCA: to rette retninger med mest varians")
    ax1.set_xlabel("PC1")
    ax1.set_ylabel("PC2")
    scatter_digits(ax2, Z_tsne, y, "t-SNE (perplexity 30): naboer holdes sammen")
    ax2.set_xlabel("t-SNE dimensjon 1 (ingen fast betydning)")
    ax2.set_ylabel("t-SNE dimensjon 2")
    return fig


@app.cell(hide_code=True)
def _(tsne_X, tsne_runs, tsne_y):
    mo.vstack([
        pca_vs_tsne_figure(tsne_X, tsne_y, tsne_runs[30]),
        mo.md(r"""
    *Figur 10.* De samme $600$ sifferbildene ($64$ dimensjoner), farget etter riktig siffer. Ingen av metodene fikk se fasiten. Venstre: PCA, som i figur 6. Sifrene overlapper mye. Høyre: t-SNE. De fleste sifrene danner sin egen øy, og noen få bilder havner hos «feil» øy (gjerne slurvete håndskrift). Aksene i t-SNE betyr ingenting i seg selv; det er bare **hvem som ligger nær hvem** som teller. Dette er tilsvarende notatenes figur 28 for MNIST.
    """),
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 5.7 Perplexity: hvor mange naboer bryr hvert punkt seg om?

    I steg 1 hadde hvert punkt sin egen bredde $\sigma_i$ på gausskurven. Hvordan velges den? Du oppgir **perplexity**, og algoritmen justerer $\sigma_i$ til den passer. Perplexity er knyttet til **entropien** (02, del 9) til nabofordelingen, og notatene gir den intuitive tolkningen:

    > **Perplexity ≈ det effektive antallet naboer hvert punkt bryr seg om.**

    - **Lav perplexity** (for eksempel $2$–$5$): hvert punkt ser bare sine aller nærmeste. Kartet blir mange små øyer.
    - **Høy perplexity** (for eksempel $100$): hvert punkt ser mange naboer. Kartet viser mer av helheten, men små grupper kan flyte sammen.
    - Vanlige verdier er $5$–$50$; sklearn bruker $30$ som standard. Notatene bruker `perplexity=3` i eksempelet sitt.

    Med tallene fra del 5.2: tre naboer med sannsynlighet $0{,}806$, $0{,}180$ og $0{,}015$ gir perplexity $e^{H}\approx1{,}7$. Punktet bryr seg i praksis om knapt to naboer, og nesten bare om $A$.
    """)
    return


@app.function(hide_code=True)
def perplexity_figure(y, runs):
    """One t-SNE map per perplexity value (same data, same seed)."""
    perps = sorted(runs)
    fig = Figure(figsize=(11.5, 3.5), layout="constrained")
    axes = fig.subplots(1, len(perps))
    for ax, perp in zip(axes, perps):
        scatter_digits(ax, runs[perp], y, f"perplexity = {perp}", labels=False, s=5)
        ax.set_xlabel("dimensjon 1")
    axes[0].set_ylabel("dimensjon 2")
    return fig


@app.cell(hide_code=True)
def _(tsne_runs, tsne_y):
    mo.vstack([
        perplexity_figure(tsne_y, tsne_runs),
        mo.md(r"""
    *Figur 11.* Samme $600$ bilder og samme startpunkt, bare ulik perplexity. Med perplexity $2$ ser hvert punkt nesten bare sin nærmeste nabo, og kartet blir mange små, løse biter: hvert siffer er delt opp. Med $5$ og $30$ kommer sifrene tydelig fram som øyer. Med $100$ (en sjettedel av alle punktene!) ser hvert punkt så mange naboer at øyene blir større og mer utflytende, og noen sifre glir over i hverandre. Det finnes ikke ett «riktig» kart; perplexity er et valg du gjør (en **hyperparameter**, 02 del 5.6).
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
    calc_5_1 = mo.ui.number(label=r"$D_{KL}(P\Vert Q)=$")
    quiz_5_2 = mc_quiz(
        {
            "Den er alltid ≥ 0 og er symmetrisk: KL(P‖Q) = KL(Q‖P)": r"Første del stemmer, men KL er **ikke** symmetrisk. Spørsmål 5.1 og del 5.4 viser to ulike tall.",
            "Den er alltid ≥ 0, og KL(P‖Q) er generelt ikke lik KL(Q‖P)": r"Riktig. Ikke-negativ og asymmetrisk (notatene s. 53). Den er $0$ bare når fordelingene er like.",
            "Den kan være negativ når Q er bedre enn P": r"Summen er aldri negativ. Enkeltledd kan være negative, men totalen blir $\geq0$. Og $P$ er fasiten her; $Q$ kan ikke være «bedre» enn den.",
            "Den måler korrelasjonen mellom to fordelinger": r"KL måler hvor **ulike** to sannsynlighetsfordelinger er, ikke korrelasjon. Den distraktoren står i eksamen 2024 oppgave 28.",
        },
        correct="Den er alltid ≥ 0, og KL(P‖Q) er generelt ikke lik KL(Q‖P)",
    )
    quiz_5_3 = mc_quiz(
        {
            "Hvor mange dimensjoner kartet skal ha": r"Det er `n_components` (vanligvis $2$).",
            "Omtrent hvor mange naboer hvert punkt bryr seg om": r"Riktig. Perplexity styrer bredden $\sigma_i$ på gausskurven rundt hvert punkt, og kan tolkes som det effektive antallet naboer.",
            "Hvor mange klynger t-SNE skal finne": r"t-SNE finner ingen klynger og har ingen parameter for antall klynger. Det er $k$ i k-means (08).",
            "Hvor lange steg gradient descent tar": r"Det er **læringsraten** (`learning_rate`).",
        },
        correct="Omtrent hvor mange naboer hvert punkt bryr seg om",
    )
    quiz_5_4 = mc_quiz(
        {
            "Den gjør algoritmen raskere enn PCA": r"t-SNE er fortsatt mye tregere enn PCA. Endringen handler om hvordan kartet ser ut.",
            "Den tykke halen lar middels nære punkter ligge lenger fra hverandre i kartet, så gruppene ikke trenges sammen": r"Riktig. Det løser *crowding*-problemet: i 2D er det ikke plass til alle naboene fra høy dimensjon.",
            "Den gjør at t-SNE kan brukes på nye datapunkter": r"Nei. t-SNE optimerer fortsatt posisjonene direkte, og lærer ingen funksjon (del 6).",
            "Den sjekker om dataene er t-fordelte": r"t-fordelingen er bare en «likhetskurve» i kartet. Den tester ingenting om dataene. (Distraktoren står i eksamen 2024 oppgave 26.)",
        },
        correct="Den tykke halen lar middels nære punkter ligge lenger fra hverandre i kartet, så gruppene ikke trenges sammen",
    )
    return calc_5_1, quiz_5_2, quiz_5_3, quiz_5_4


@app.cell(hide_code=True)
def _(calc_5_1):
    calc_block(
        r"""**Spørsmål 5.1.** $P=(0{,}8;\,0{,}2)$ og $Q=(0{,}5;\,0{,}5)$. Regn ut $D_{KL}(P\Vert Q)$ med naturlig logaritme. Svar med tre desimaler.""",
        calc_5_1, kl_divergence([0.8, 0.2], [0.5, 0.5]), 0.005,
        r"""
    $$
    D_{KL}(P\Vert Q)=0{,}8\ln\frac{0{,}8}{0{,}5}+0{,}2\ln\frac{0{,}2}{0{,}5}=0{,}8\ln1{,}6+0{,}2\ln0{,}4 .
    $$

    $\ln1{,}6\approx0{,}470$ og $\ln0{,}4\approx-0{,}916$, så

    $$
    D_{KL}\approx0{,}8\cdot0{,}470+0{,}2\cdot(-0{,}916)=0{,}376-0{,}183\approx0{,}193 .
    $$

    Sammenlign med del 5.4: der var $P$ og $Q$ byttet om, og svaret ble $0{,}223$. **Asymmetrisk.**
    """,
        hint="Regn P · ln(P/Q) for hvert av de to utfallene og legg sammen. Vekt med P, ikke Q.",
    )
    return


@app.cell(hide_code=True)
def _(quiz_5_2):
    quiz_block(r"**Spørsmål 5.2.** Hva stemmer om KL-divergensen?", quiz_5_2)
    return


@app.cell(hide_code=True)
def _(quiz_5_3):
    quiz_block(r"**Spørsmål 5.3.** Hva styrer `perplexity` i t-SNE?", quiz_5_3)
    return


@app.cell(hide_code=True)
def _(quiz_5_4):
    quiz_block(r"**Spørsmål 5.4.** Hvorfor bruker t-SNE en t-fordeling i lav dimensjon i stedet for en gausskurve?", quiz_5_4)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 6. Hvorfor kan ikke t-SNE brukes på nye data?

    Dette er det mest testede punktet om t-SNE (eksamen 2025 oppgave 7.2, og fellen i 2024 oppgave 26).

    **PCA lærer en funksjon.** Etter `fit` har PCA et snitt og noen retninger. Et nytt punkt kan alltid regnes om: $z=(\mathbf x-\bar{\mathbf x})\cdot\text{PC1}$. Det er en **oppskrift** som virker på hva som helst. Derfor finnes `pca.transform`.

    **t-SNE lærer ingen funksjon.** Se på figur 9 igjen: det som ble optimert, var **posisjonene til de $45$ punktene**, direkte. Det finnes ingen formel som sier «et bilde med disse pikslene skal havne her». Hvor et punkt havner, avhenger av **alle de andre punktene**: av hvem det er nabo med. Kommer et nytt punkt, endres nabolagene, og hele kartet måtte vært regnet ut på nytt (notatene s. 54).

    Tilbake til bordplasseringen: du har en ferdig plassering. En ny gjest kommer. Det finnes ingen regel som sier hvor hen skal sitte; du må stokke om på hele salen. Og etter omstokkingen sitter de andre kanskje på helt nye plasser.

    Derfor kalles t-SNE **ikke-parametrisk** (*non-parametric*): den lager ingen modell med parametre som kan tas med og brukes på nye data. I sklearn har `TSNE` bare `fit_transform`, **ingen** `transform`. Og det er derfor notatene, som ellers er nøye med `fit` på train og `transform` på test, bruker `tsne.fit_transform(X)` på alle dataene: «vi har ikke noe valg».

    **Hva betyr det i praksis?**

    - t-SNE brukes til **visualisering**: å se på data og oppdage mønstre (eksamen 2024 oppgave 26).
    - t-SNE er **ikke** en klassifikator (den bruker ingen labels og kan ikke predikere for nye punkter).
    - t-SNE er **ikke** en klyngealgoritme (den gir koordinater, ikke klyngenummer). Ser du øyer, må du bruke for eksempel k-means eller DBSCAN (08) hvis du vil gi dem nummer.
    - t-SNE-koordinater er dårlige **features** for en modell som skal brukes på nye data, fordi nye data ikke kan få koordinater.
    """)
    return


@app.cell(hide_code=True)
def _():
    exam_trap(r"""
    Svaret på «hvorfor kan ikke t-SNE brukes på nye data?» er: den **optimerer de lavdimensjonale posisjonene direkte** og **lærer ingen transformasjon**. Distraktorene i 2025 oppgave 7.2 er lure: «t-SNE lærer en global lineær mapping» (det er PCA), «projeksjonsmatrisen er for stor til å lagres» (det finnes ingen projeksjonsmatrise), og «t-SNE må beholde globale avstander» (t-SNE bryr seg om **lokale** nabolag, ikke globale avstander).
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
            "Kall tsne.transform(ny_kunde)": r"`TSNE` har ingen `transform`. Den har aldri lært en oppskrift som kan brukes på et nytt punkt.",
            "Kjør t-SNE på nytt på alle 1001 kundene": r"Riktig. Det er den eneste måten å få den nye kunden inn i et t-SNE-kart på. Men kartet kan da se annerledes ut, også for de gamle kundene.",
            "Plasser den nye kunden der den nærmeste gamle kunden ligger, så er det helt likt t-SNE": r"Det kan være et grovt triks, men det er ikke t-SNE. t-SNE-posisjonen avhenger av hele nabolaget, og ingen formel garanterer at det blir likt.",
            "Bruk de samme t-SNE-vektene som for de gamle kundene": r"t-SNE har ingen vekter. Det som ble optimert, var posisjonene til de $1000$ gamle punktene.",
        },
        correct="Kjør t-SNE på nytt på alle 1001 kundene",
    )
    quiz_6_2 = mc_quiz(
        {
            "Fordi t-SNE er for treg til å kjøre to ganger": r"Den er treg, men det er ikke grunnen. Selv med uendelig rask datamaskin finnes det ingen `transform` for testdata.",
            "Fordi t-SNE er ikke-parametrisk og ikke lager noen funksjon som kan brukes på nye data": r"Riktig (notatene s. 54). Da finnes det ingen måte å `fit`e på train og `transform`e test.",
            "Fordi t-SNE allerede bruker testdataene til å lære labelene": r"t-SNE bruker ingen labels i det hele tatt. Den er uveiledet.",
            "Det er en feil i notatene; man skal alltid fit på train også for t-SNE": r"Notatene sier selv at dette ikke er god praksis, men at det ikke finnes noe alternativ for t-SNE.",
        },
        correct="Fordi t-SNE er ikke-parametrisk og ikke lager noen funksjon som kan brukes på nye data",
    )
    return quiz_6_1, quiz_6_2


@app.cell(hide_code=True)
def _(quiz_6_1):
    quiz_block(r"**Spørsmål 6.1.** Du har laget et t-SNE-kart av $1000$ kunder. En ny kunde kommer. Hva må du gjøre for å se hvor hen havner i kartet?", quiz_6_1)
    return


@app.cell(hide_code=True)
def _(quiz_6_2):
    quiz_block(r"**Spørsmål 6.2.** Notatene bruker `tsne.fit_transform(X)` på hele datasettet, selv om de ellers advarer mot det. Hvorfor?", quiz_6_2)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 7. PCA og t-SNE side om side

    Notatenes sammenligning (s. 54), med linearitets-raden gjort presis (del 4.4):

    | | **PCA** | **t-SNE** |
    |---|---|---|
    | **Mål** | Bevare mest mulig **varians** | Bevare **nabolag**: minimere KL-divergensen mellom $P$ (høy dim.) og $Q$ (lav dim.) |
    | **Gjenbrukbarhet** | Lager nye basisvektorer (PC-ene). Kan `fit`es på train og `transform`e nye data | **Ikke-parametrisk**. Må tilpasses og brukes samtidig (`fit_transform`). Kan ikke gjenbrukes |
    | **Feature-generering** | Ja: PC-koordinatene er nye features for en modell | Nei: ingen funksjon for nye punkter |
    | **Linearitet** | Finner bare **rette** retninger. Virker når strukturen ligger langs slike (krever **ikke** lineært separerbare klasser) | Ingen antakelse om linearitet: kan «rulle ut» krumme strukturer |
    | **Beregningskost** | Rask: én kovariansmatrise og egenvektorene | Treg på store datasett: sannsynligheter for alle par, mange gradient descent-steg |
    | **Resultatet** | Akser med betydning (PC1 = mest varians); avstander kan tolkes | Akser uten betydning; bare hvem som er nær hvem teller |

    **Hvilken skal du velge?**

    - **Visualisering** av data med mange dimensjoner: **t-SNE** gir som regel det tydeligste bildet. PCA er et raskt første blikk.
    - **Støyfjerning** og **forarbeid før en modell** (som skal brukes på nye data): **PCA**. Den kan `transform`e testdata.
    - **Feature discovery** (få, nye, sammensatte features): **PCA**. PC-ene kan tolkes som vektede summer av de gamle featurene.
    - Et vanlig triks: PCA først (for eksempel til $50$ dimensjoner, mot støy og for fart), så t-SNE til 2D for å se på resultatet. Det gjorde du i prosjekt 3.
    """)
    return


@app.cell(hide_code=True)
def _():
    quiz_7_1 = mc_quiz(
        {
            "t-SNE, fordi den skiller gruppene best i figurene": r"Pene figurer hjelper ikke når modellen skal brukes på **nye** pasienter. t-SNE kan ikke regne om nye punkter.",
            "PCA, fordi den lærer akser som kan brukes på nye data med transform": r"Riktig. `pca.fit(X_train)` én gang, så `pca.transform` på hver ny pasient. PCA er også rask.",
            "Ingen av dem; dimensjonsreduksjon kan ikke brukes før en klassifikator": r"Jo da. Å redusere dimensjoner før en modell er et av hovedformålene (støyfjerning, feature discovery).",
            "t-SNE, fordi den ikke antar linearitet": r"At t-SNE ikke antar linearitet, hjelper ikke når den mangler `transform`. Den kan ikke lage features for nye pasienter.",
        },
        correct="PCA, fordi den lærer akser som kan brukes på nye data med transform",
    )
    return (quiz_7_1,)


@app.cell(hide_code=True)
def _(quiz_7_1):
    quiz_block(r"**Spørsmål 7.1.** Du har $500$ målinger per pasient og vil lage $20$ nye features til en klassifikator som skal brukes på nye pasienter hver dag. Hvilken metode velger du?", quiz_7_1)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 8. Fra prosjekt 3

    I **prosjekt 3** (uveiledet læring) fikk du et stort datasett med mange features og ingen labels. Du brukte `PCA(50)` som forarbeid og sammenlignet PCA og t-SNE i 2D. Det du fant, er en god oppsummering av hele denne notatboken:

    - **På rå piksler** ga **PCA én stor «blob»**. Bildene var kart over steder i Trondheim, dreid i tilfeldige vinkler. Et dreid bilde har helt andre piksler, så variansen var dominert av rotasjonen, ikke av stedet.
    - **t-SNE på rå piksler** ga rundt **18 kurver**: den holdt naboer sammen, men «naboer» var bilder med nesten samme rotasjon. Den splittet hvert sted etter rotasjon.
    - **Etter rotasjonsinvariante features** (polarkoordinater og FFT, som ikke endres når bildet dreies) viste **PCA 4 tydelige grupper og 3 enkeltpunkter**. Altså $k=4$ klynger, og 3 kandidater til avvik (anomalier, 08).

    **Lærdommen:** dimensjonsreduksjon finner strukturen som **faktisk** ligger i featurene. Er den viktigste variasjonen noe du ikke bryr deg om (rotasjon), viser både PCA og t-SNE den. Gode features først, så dimensjonsreduksjon. Og PCA bevarte de store gruppene hele, mens t-SNE ofte deler en gruppe i flere øyer: PCA bevarer **global** struktur, t-SNE **lokal**.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Eksamenstrening

    Først de sju ekte eksamensspørsmålene om dette temaet, med de ekte svaralternativene. Så nye spørsmål i samme stil, og regneoppgaver.

    **Strategitips** (Emnekart §17): i 2025 ga riktig svar $+2{,}5$ og feil svar $-0{,}83$. Kan du stryke ett alternativ med sikkerhet, lønner det seg å svare. På PCA-spørsmål kan du nesten alltid stryke alternativer med «korrelerte», «samme varians» eller «redundant». På t-SNE-spørsmål kan du stryke alt som nevner klassifisering, klynging, en mapping/projeksjonsmatrise eller «garantert lineært separerbare».
    """)
    return


@app.cell(hide_code=True)
def _():
    exam_1 = mc_quiz(
        {
            "Hovedkomponentene reduserer datasettets varians til et lavere antall dimensjoner for enklere visualisering.": r"PCA **reduserer** ikke variansen; den prøver å **beholde** mest mulig av den. Det er antall dimensjoner som reduseres.",
            "Hovedkomponentene bevarer informasjon om alle originale funksjoner i dataene.": r"Hver komponent er en kombinasjon av alle featurene, men når vi beholder bare noen få komponenter, går noe informasjon tapt. Beholder vi alle, har vi ikke redusert noe.",
            "Hovedkomponentene er ukorrelerte, og ved å bruke dem reduserer vi datasettets dimensjoner samtidig som mest mulig varians beholdes.": r"Riktig. Ukorrelerte komponenter (ingen overlappende informasjon), færre dimensjoner, mest mulig varians.",
            "Hovedkomponentene er alltid korrelerte og fanger opp maksimal informasjon om variasjoner i dataene.": r"Motsatt. Komponentene er **ukorrelerte**. «Korrelerte» er den klassiske distraktoren.",
        },
        correct="Hovedkomponentene er ukorrelerte, og ved å bruke dem reduserer vi datasettets dimensjoner samtidig som mest mulig varians beholdes.",
    )
    exam_2 = mc_quiz(
        {
            "De representerer de opprinnelige dataenes sentrale punkt.": r"Det sentrale punktet er **snittet** $\bar{\mathbf x}$, som vi trekker fra i steg 1. Komponentene er **retninger** ut fra det punktet.",
            "De er egenvektorene til kovariansmatrisen til dataene.": r"Riktig (notatene s. 48). Egenverdiene er variansen langs hver av dem.",
            "De representerer antall features som beholdes etter dimensjonsreduksjon.": r"Antallet er `n_components`, et tall du velger. Komponentene selv er vektorer.",
            "De representerer den lineære delen av kovariansen i datasettet.": r"Dette høres teknisk ut, men betyr ingenting presist. Komponentene er egenvektorer, altså retninger.",
        },
        correct="De er egenvektorene til kovariansmatrisen til dataene.",
    )
    exam_3 = mc_quiz(
        {
            "Å sikre at hver komponent fanger opp samme mengde varians som de andre": r"Komponentene er **sortert**: PC1 har mest varians, PC2 nest mest. De fanger ulik mengde.",
            "Å sikre at hver komponent forklarer en ulik del av variansen uten overlappende informasjon": r"Riktig. Ortogonale komponenter er ukorrelerte, så ingen av dem gjentar det en annen allerede har fanget.",
            "Å gjøre komponentene så korrelerte som mulig med hverandre": r"Motsatt. Ortogonalitet gir **ukorrelerte** komponenter.",
            "Å tvinge hovedkomponentene til å kode redundant informasjon": r"Redundant betyr «det samme en gang til». Ortogonalitet sikrer nettopp at informasjonen **ikke** er redundant.",
        },
        correct="Å sikre at hver komponent forklarer en ulik del av variansen uten overlappende informasjon",
    )
    return exam_1, exam_2, exam_3


@app.cell(hide_code=True)
def _(exam_1):
    quiz_block(r"**E1.** *(Eksamen 2024, oppgave 24)* Hva er fordelen ved å bruke PCA?", exam_1)
    return


@app.cell(hide_code=True)
def _(exam_2):
    quiz_block(r"**E2.** *(Eksamen 2024, oppgave 25)* Hva er prinsipalkomponentene vi finner når vi gjør PCA?", exam_2)
    return


@app.cell(hide_code=True)
def _(exam_3):
    quiz_block(
        r"**E3.** *(Eksamen 2025, oppgave 7.1)* PCA konstruerer nye akser (prinsipalkomponenter) som er lineære kombinasjoner av de opprinnelige feature-ene. Hva er hensikten med å tvinge disse komponentene til å være ortogonale?",
        exam_3,
    )
    return


@app.cell(hide_code=True)
def _():
    exam_4 = mc_quiz(
        {
            "t-SNE brukes til å klynge datapunkter, basert på sannsynlighet for naboskap.": r"t-SNE gir koordinater, ikke klyngenummer. Den bruker sannsynlighet for naboskap, men for å tegne et kart, ikke for å dele inn i klynger. Klynging er k-means/DBSCAN (08).",
            "t-SNE brukes for å finne ut hvilke høydimensjonale datapunkter som følger en t-fordeling i en lavere dimensjon.": r"t-fordelingen er bare likhetskurven t-SNE bruker i kartet. Den tester ikke dataene for noe.",
            "t-SNE brukes ofte til å redusere dimensjonene i datasett for visualisering.": r"Riktig. Visualisering er hovedbruken.",
            "t-SNE brukes hovedsakelig til klassifisering.": r"t-SNE bruker ingen labels og kan ikke regne om nye punkter. Den kan ikke klassifisere.",
        },
        correct="t-SNE brukes ofte til å redusere dimensjonene i datasett for visualisering.",
    )
    exam_5 = mc_quiz(
        {
            "Fordi t-SNE forsøker å lære en global lineær mapping fra høy til lav dimensjon": r"Det er en beskrivelse av **PCA**. t-SNE lærer ingen mapping i det hele tatt, verken lineær eller ikke-lineær.",
            "Fordi t-SNE optimaliserer de lavdimensjonale posisjonene til de opprinnelige datapunktene direkte i stedet for å lære en transformasjon": r"Riktig. Posisjonene er det som optimeres (figur 9). Det finnes ingen oppskrift for nye punkter.",
            "Fordi projeksjonsmatrisen som t-SNE beregner er for stor til å lagres, og derfor ikke kan gjenbrukes": r"t-SNE beregner ingen projeksjonsmatrise. (PCA har en, og den er liten.)",
            "Fordi t-SNE krever at alle punkter beholder globale avstander, noe som ikke kan håndheves for nye data": r"t-SNE bevarer **lokale nabolag**, ikke globale avstander. Avstander mellom øyene i et t-SNE-kart betyr lite.",
        },
        correct="Fordi t-SNE optimaliserer de lavdimensjonale posisjonene til de opprinnelige datapunktene direkte i stedet for å lære en transformasjon",
    )
    return exam_4, exam_5


@app.cell(hide_code=True)
def _(exam_4):
    quiz_block(r"**E4.** *(Eksamen 2024, oppgave 26)* Hva er vanlig bruk av t-SNE i maskinlæring?", exam_4)
    return


@app.cell(hide_code=True)
def _(exam_5):
    quiz_block(
        r"**E5.** *(Eksamen 2025, oppgave 7.2)* t-SNE produserer en lavdimensjonal embedding av treningsdatasettet. Hvorfor kan ikke denne embeddingen brukes direkte på nye, usette data?",
        exam_5,
    )
    return


@app.cell(hide_code=True)
def _():
    exam_6 = mc_quiz(
        {
            "KL-divergens brukes til å måle forskjellen mellom sannsynlighetsfordelingen i det høydimensjonale rommet og den projiserte sannsynlighetsfordelingen i det lavdimensjonale rommet.": r"Riktig. $P$ i høy dimensjon, $Q$ i lav dimensjon, og t-SNE minimerer $D_{KL}(P\Vert Q)$.",
            "KL-divergens brukes til å måle korrelasjonen mellom datapunkter i det høydimensjonale rommet, og representasjonen av dataene i det lavdimensjonale rommet.": r"KL måler ikke korrelasjon. Den sammenligner to **sannsynlighetsfordelinger**.",
            "KL-divergens brukes til å øke ytelsen til t-SNE sammenlignet med PCA.": r"KL er **tapsfunksjonen** t-SNE minimerer, ikke et triks for fart. t-SNE er tvert imot tregere enn PCA.",
            "KL-diversensen påvirker hvor mange nabopunkter som tas med i tilpasningen av den gaussiske fordelingen i det høydimensjonale rommet, og t-fordelingen i det lavdimensjonale rommet.": r"Det er **perplexity** som styrer hvor mange naboer som teller (del 5.7).",
        },
        correct="KL-divergens brukes til å måle forskjellen mellom sannsynlighetsfordelingen i det høydimensjonale rommet og den projiserte sannsynlighetsfordelingen i det lavdimensjonale rommet.",
    )
    exam_7 = mc_quiz(
        {
            "Å tvinge den lavdimensjonale mappingen til å forandre nabolagene mest mulig": r"Motsatt. Vi **minimerer** forskjellen, så nabolagene forandres minst mulig.",
            "Å sikre at punkter som er fjernt fra hverandre i høydimensjonalt rom havner tett sammen i lavdimensjonalt rom": r"Motsatt. Fjerne punkter skal ikke havne tett sammen; det er nære punkter som skal forbli nære.",
            "Å garantere at alle klynger blir strengt lineært separerbare i embedding-en": r"t-SNE gir ingen slik garanti, og bryr seg ikke om linjer i det hele tatt. Ordet «garantere» er et faresignal.",
            "Å bevare nabolagsrelasjoner ved å sørge for at like punkter forblir nære hverandre i lavdimensjonalt rom": r"Riktig. Og asymmetrien i KL gjør at det straffes mest å skille ekte naboer (del 5.4).",
        },
        correct="Å bevare nabolagsrelasjoner ved å sørge for at like punkter forblir nære hverandre i lavdimensjonalt rom",
    )
    return exam_6, exam_7


@app.cell(hide_code=True)
def _(exam_6):
    quiz_block(r"**E6.** *(Eksamen 2024, oppgave 28)* Hvilken rolle spiller Kullback-Leibler-divergens (KL-divergens) i t-SNE-algoritmen?", exam_6)
    return


@app.cell(hide_code=True)
def _(exam_7):
    quiz_block(
        r"**E7.** *(Eksamen 2025, oppgave 7.3)* I SNE og t-SNE minimeres KL-divergensen mellom den høydimensjonale fordelingen $P$ og den lavdimensjonale fordelingen $Q$. Hva er hensikten med denne minimeringen?",
        exam_7,
    )
    return


@app.cell(hide_code=True)
def _():
    calc_e8 = mo.ui.number(label=r"$S_{12}=\operatorname{cov}(x_1,x_2)=$")
    exam_9 = mc_quiz(
        {
            "λ = 4 og λ = 1": r"Det er bare tallene på diagonalen. Egenverdiene er lik diagonalen bare når matrisen er **diagonal** (kovarians $0$). Her er kovariansen $2$.",
            "λ = 5 og λ = 0": r"Riktig. $(4-\lambda)(1-\lambda)-4=\lambda^2-5\lambda=\lambda(\lambda-5)=0$. Egenverdi $0$: punktene ligger på en rett linje, og PC1 forklarer $100\,\%$.",
            "λ ≈ 4,56 og λ ≈ 0,44": r"Du har trukket fra $2$ i stedet for $2\cdot2=4$. Determinanten er $ad-bc$, så kovariansen ganges med seg selv.",
            "Matrisen har ingen reelle egenverdier": r"Da har du trolig brukt $ad+bc$ i stedet for $ad-bc$. En symmetrisk matrise har **alltid** reelle egenverdier.",
        },
        correct="λ = 5 og λ = 0",
    )
    calc_e10 = mo.ui.number(label="andel (desimaltall)")
    return calc_e10, calc_e8, exam_9


@app.cell(hide_code=True)
def _(calc_e8):
    calc_block(
        r"""**E8.** *(Ny)* Fire datapunkter: $x_1=(1,\,3,\,5,\,7)$ og $x_2=(2,\,2,\,4,\,4)$. Hva er elementet $S_{12}=\operatorname{cov}(x_1,x_2)$ i kovariansmatrisen (med $\tfrac1{N-1}$)? Svar med tre desimaler.""",
        calc_e8, 8 / 3, 0.005,
        r"""
    1. Snitt: $\bar x_1=\tfrac{16}{4}=4$ og $\bar x_2=\tfrac{12}{4}=3$.
    2. Avvik: $x_1-\bar x_1=(-3,\,-1,\,1,\,3)$ og $x_2-\bar x_2=(-1,\,-1,\,1,\,1)$.
    3. Produkter: $3,\;1,\;1,\;3$. Sum: $8$.
    4. Del på $N-1=3$: $S_{12}=\tfrac83\approx2{,}667$.

    (Hele matrisen er $S=\begin{pmatrix}6{,}667&2{,}667\\2{,}667&1{,}333\end{pmatrix}$.) Med $\tfrac1N$ ville du fått $2$, som er feil i dette kurset.
    """,
        hint="Trekk fra snittene (4 og 3), gang avvikene parvis, summer og del på N − 1.",
    )
    return


@app.cell(hide_code=True)
def _(exam_9):
    quiz_block(r"**E9.** *(Ny)* Hva er egenverdiene til kovariansmatrisen $S=\begin{pmatrix}4&2\\2&1\end{pmatrix}$?", exam_9)
    return


@app.cell(hide_code=True)
def _(calc_e10):
    calc_block(
        r"""**E10.** *(Ny)* PCA på et datasett med tre features gir egenverdiene $6$, $3$ og $1$. Hvor stor andel av variansen beholder du hvis du reduserer til **to** dimensjoner? Svar som desimaltall.""",
        calc_e10, 0.9, 0.005,
        r"""
    Vi beholder PC1 og PC2, de to med størst egenverdi:

    $$
    \frac{\lambda_1+\lambda_2}{\lambda_1+\lambda_2+\lambda_3}=\frac{6+3}{6+3+1}=\frac{9}{10}=0{,}9 .
    $$

    Altså $90\,\%$. Fellene: $\tfrac6{10}=0{,}6$ er bare PC1, og $\tfrac{3}{10}$ er bare PC2.
    """,
        hint="Andel = (summen av egenverdiene du beholder) / (summen av alle egenverdiene).",
    )
    return


@app.cell(hide_code=True)
def _():
    calc_e11 = mo.ui.number(label=r"$z=$")
    calc_e12 = mo.ui.number(label=r"$D_{KL}(P\Vert Q)=$")
    exam_13 = mc_quiz(
        {
            "pca = sklearn.decomposition.PCA(n_components=2)": r"Å velge $2$ komponenter er greit for visualisering. Linjen er ikke problemet.",
            "pca.fit(x_train)": r"Dette er riktig: aksene skal læres fra treningsdata.",
            "X_pca = pca.fit_transform(x_test)": r"Riktig. `fit_transform` fitter PCA på nytt på testdataene og overskriver aksene fra `x_train`. Det skal være `pca.transform(x_test)`.",
            "x_train = x_train.reshape(60000, 784).astype(\"float32\") / 255": r"Dette gjør hvert $28\times28$-bilde om til en rad med $784$ tall mellom $0$ og $1$. Helt greit.",
        },
        correct="X_pca = pca.fit_transform(x_test)",
    )
    exam_14 = mc_quiz(
        {
            "t-SNE, fordi den bevarer nabolag": r"Nabolag hjelper ikke når nye bilder ikke kan få koordinater. t-SNE har ingen `transform`.",
            "PCA, fordi den kan fit-es på treningsbildene og transform-e nye bilder": r"Riktig. Å fjerne støy før en modell som skal brukes på nye data er en PCA-jobb.",
            "t-SNE, fordi den er raskere enn PCA på store datasett": r"Motsatt: t-SNE er mye tregere. PCA er rask.",
            "Begge kan brukes likt, de gjør det samme": r"De har helt ulike mål (varians mot nabolag) og bare PCA kan brukes på nye data.",
        },
        correct="PCA, fordi den kan fit-es på treningsbildene og transform-e nye bilder",
    )
    return calc_e11, calc_e12, exam_13, exam_14


@app.cell(hide_code=True)
def _(calc_e11):
    calc_block(
        r"""**E11.** *(Ny)* PCA på et datasett med snitt $\bar{\mathbf x}=(2,\,1)$ ga $\text{PC1}=(0{,}6;\,0{,}8)$. Hva blir 1D-koordinaten $z$ til punktet $\mathbf x=(5,\,5)$ etter projeksjon på PC1?""",
        calc_e11, 5.0, 0.01,
        r"""
    1. Sentrer: $\mathbf x-\bar{\mathbf x}=(5-2,\;5-1)=(3,\,4)$.
    2. Prikkprodukt med PC1 (som allerede har lengde $1$, fordi $0{,}6^2+0{,}8^2=1$): $z=3\cdot0{,}6+4\cdot0{,}8=1{,}8+3{,}2=5$.

    Fellen er å glemme å sentrere: $5\cdot0{,}6+5\cdot0{,}8=7$.
    """,
        hint="Trekk fra snittet først, og ta så prikkproduktet med PC1.",
    )
    return


@app.cell(hide_code=True)
def _(calc_e12):
    calc_block(
        r"""**E12.** *(Ny)* I høy dimensjon er nabofordelingen for et punkt $P=(0{,}9;\,0{,}1)$, og i kartet er den $Q=(0{,}6;\,0{,}4)$. Regn ut $D_{KL}(P\Vert Q)$ med naturlig logaritme. Svar med tre desimaler.""",
        calc_e12, kl_divergence([0.9, 0.1], [0.6, 0.4]), 0.005,
        r"""
    $$
    D_{KL}(P\Vert Q)=0{,}9\ln\frac{0{,}9}{0{,}6}+0{,}1\ln\frac{0{,}1}{0{,}4}=0{,}9\ln1{,}5+0{,}1\ln0{,}25 .
    $$

    $\ln1{,}5\approx0{,}405$ og $\ln0{,}25\approx-1{,}386$:

    $$
    D_{KL}\approx0{,}9\cdot0{,}405+0{,}1\cdot(-1{,}386)=0{,}365-0{,}139\approx0{,}226 .
    $$

    Den nærmeste naboen (sannsynlighet $0{,}9$) har fått bare $0{,}6$ i kartet. Det gir det store positive leddet. Gradient descent vil flytte punktene slik at $Q$ nærmer seg $P$, og da går KL mot $0$.
    """,
        hint="Regn P · ln(P/Q) for begge utfall og legg sammen. ln(1,5) ≈ 0,405 og ln(0,25) ≈ −1,386.",
    )
    return


@app.cell(hide_code=True)
def _(exam_13):
    quiz_block(
        r"""**E13.** *(Ny, kodelesing)* Hvilken linje i denne MNIST-koden (fra notatene s. 51–52) gjør at testresultatet ikke kan stoles på?

    ```python
    x_train = x_train.reshape(60000, 784).astype("float32") / 255
    pca = sklearn.decomposition.PCA(n_components=2)
    pca.fit(x_train)
    X_pca = pca.fit_transform(x_test)
    ```""",
        exam_13,
    )
    return


@app.cell(hide_code=True)
def _(exam_14):
    quiz_block(r"**E14.** *(Ny)* Du skal fjerne støy fra bilder før de sendes til en klassifikator som skal brukes på nye bilder hver dag. Hvilken metode passer?", exam_14)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Det viktigste å huske

    - **Hvorfor:** visualisering, støyfjerning og feature discovery, og kuren mot dimensjonsforbannelsen (05, 08).
    - **PCA-idéen:** PC1 er retningen med **mest varians** (den bredeste skyggen). PC2 er vinkelrett på PC1 med nest mest varians, og så videre. Komponentene er **ortogonale og ukorrelerte**: hver forklarer en ulik del av variansen, uten overlapp (E24 Q24, E25 7.1). Hver PC er en lineær kombinasjon av de gamle featurene.
    - **For hånd:** sentrer, $S$ med $\tfrac1{N-1}$ (varians på diagonalen, kovarians utenfor), $\det(S-\lambda I)=0$ gir $\lambda$ (for $2\times2$: $\lambda^2-\text{spor}\cdot\lambda+\det S=0$), $S\mathbf e=\lambda\mathbf e$ gir retningen, normaliser til lengde $1$, sorter etter $\lambda$. **PC-ene er egenvektorene** til $S$ (E24 Q25), egenverdiene er variansen langs dem.
    - **Eksempel 1:** $S=\begin{pmatrix}1&-1\\-1&1\end{pmatrix}$ gir $\lambda=2$ med PC1 $=\tfrac1{\sqrt2}(1,-1)$ og $\lambda=0$ med $\tfrac1{\sqrt2}(1,1)$. Likn. 108 skal være $(1-\lambda)^2-1=0$.
    - **Egenverdi 0** betyr ingen varians i den retningen: punktene ligger på en linje.
    - **Projeksjon:** $z=(\mathbf x-\bar{\mathbf x})\cdot\text{PC1}$. Glem ikke å sentrere.
    - **Andel forklart varians:** $\lambda_k/\sum\lambda$. Tabell 9: $\lambda\approx12{,}08$ og $0{,}046$, så PC1 har $99{,}6\,\%$.
    - **sklearn:** `pca.fit(X_train)`, så `pca.transform(X_test)`. Aldri `fit_transform(X_test)` (feilen i notatenes MNIST-kode). MNIST har $784$ dimensjoner, ikke $728$.
    - **Linearitet:** PCA finner bare rette retninger. Den virker på krumme data som S-kurven når variansen ligger langs rette retninger, og den krever **ikke** lineært separerbare klasser. To komponenter er ikke nok for sifferbilder.
    - **SNE:** gaussiske nabosannsynligheter $P$ i høy dimensjon, tilfeldig start i 2D, så flyttes punktene med gradient descent til $Q$ ligner $P$. Tapet er $D_{KL}(P\Vert Q)=\sum P\log\tfrac PQ$.
    - **KL:** alltid $\geq0$ (null bare når $P=Q$) og **asymmetrisk**. Måler forskjellen mellom fordelingen i høy og lav dimensjon (E24 Q28). Formålet er å **bevare nabolag** (E25 7.3).
    - **t-SNE:** t-fordeling med tykkere hale i kartet mot *crowding*. **Perplexity** ≈ effektivt antall naboer.
    - **t-SNE og nye data:** den optimerer posisjonene direkte og lærer **ingen funksjon** (ikke-parametrisk), så den har ingen `transform` (E25 7.2). Brukes til **visualisering**, ikke klassifisering eller klynging (E24 Q26).
    - **Velg:** visualisering → t-SNE (eller PCA for et raskt blikk). Støyfjerning, forarbeid og nye features → PCA.

    ## Sjekkliste (Emnekart §12)

    Kryss av når du klarer punktet uten å se på eksemplene:

    - [ ] Jeg kan regne middelverdier, sentrerte verdier og kovariansmatrisen $S$ med $\tfrac1{N-1}$ for et lite 2D-datasett (del 3.2, 3.6, spørsmål 3.1, E8).
    - [ ] Jeg kan finne egenverdier fra $\det(S-\lambda I)=0$ og normaliserte egenvektorer fra $S\mathbf e=\lambda\mathbf e$, inkludert notatenes eksempel med $\lambda=0,2$ (del 3.3–3.4, 3.8, spørsmål 3.2, 3.6, E9).
    - [ ] Jeg kan forklare at hovedkomponentene er egenvektorene til kovariansmatrisen, sortert etter egenverdi, og at de er ortogonale slik at hver forklarer en ulik del av variansen (del 2.2, 3.1, 3.4, 3.7, figur 4, spørsmål 2.1, 2.2, 3.3, E1, E2, E3, E10).
    - [ ] Jeg kan projisere punkter på PC1 og forklare at egenverdi $0$ betyr ingen varians i den retningen (del 2.3, 3.4–3.5, figur 3, spørsmål 3.4, 3.5, E11).
    - [ ] Jeg kan gjøre `fit` på treningsdata og `transform` på test, og forklare hvorfor notatenes MNIST-kode ikke er god praksis (del 4.1, spørsmål 4.1, E13).
    - [ ] Jeg kan forklare at PCA kan fungere på ikke-lineære data (S-kurven) så lenge variansen kan representeres lineært, og at 2 komponenter ikke holder for MNIST (del 4.2–4.4, figur 5–7, spørsmål 4.2, 4.3).
    - [ ] Jeg kan forklare SNE: gaussisk nabolikhet i høy dimensjon, tilfeldig start i lav dimensjon, og minimering av KL-divergensen med gradient descent (del 5.2–5.4, figur 8–9, spørsmål 5.1, E12).
    - [ ] Jeg kan forklare at KL er ikke-negativ og asymmetrisk, og at formålet er å bevare nabolagsrelasjoner (del 5.4, spørsmål 5.2, E6, E7).
    - [ ] Jeg kan forklare t-SNE-forbedringen (t-fordeling med lengre hale) og hva perplexity styrer (del 5.5–5.7, figur 8, 10, 11, spørsmål 5.3, 5.4).
    - [ ] Jeg kan forklare hvorfor t-SNE ikke kan brukes på nye data (del 6, spørsmål 6.1, 6.2, E5).
    - [ ] Jeg kan sammenligne PCA og t-SNE (mål, gjenbrukbarhet, feature-generering, linearitet, beregningskost) og velge metode for visualisering, støyfjerning eller feature discovery (del 7, spørsmål 7.1, E4, E14).

    ## Neste steg

    Gå videre til **`10_reinforcement_learning.py`** (Emnekart §13 og §14). Der forlater vi data i tabeller helt: en **agent** lærer ved å prøve og feile i et miljø og få belønning. Gradient descent og nevrale nett (02, 07) kommer tilbake i Deep Q-learning.

    Vil du repetere klynging og anomalideteksjon, som ofte kjøres **etter** PCA, går du tilbake til **`08_klynging_og_anomalideteksjon.py`**. Egenverdier og ortogonale egenvektorer kan du repetere i del 3.3–3.4 i denne notatboken.
    """)
    return


if __name__ == "__main__":
    app.run()
