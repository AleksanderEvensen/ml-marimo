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
    # 03 Evaluering, terskel og ubalanserte data

    I notatbok 02 trente du en logistisk regresjonsmodell på Titanic-dataene. Den gir en sannsynlighet $\hat y$ for hver passasjer, og med **terskelen** $0{,}5$ blir sannsynligheten et ja eller nei. Modellen hadde rundt $74\,\%$ accuracy på testdata. Men er det bra? Og hva slags feil gjør den? Det er spørsmålene i denne notatboken.

    Temaet var **det tyngste i eksamen 2024** (6 av 39 spørsmål, pluss ett i 2025). Nesten alt er regning med fire tall i en tabell og noen få fallgruver. Det betyr at du kan hente mange sikre poeng her hvis du øver godt.

    **Hva lærer du her?**

    - Hvorfor **accuracy** (andel riktige) kan lure deg, særlig når den ene klassen er sjelden.
    - Å fylle inn en **forvirringsmatrise** (TP, FN, FP, TN) med rader = sann klasse og kolonner = predikert klasse, slik eksamen gjør.
    - Å regne **TPR/recall**, **FPR**, **TNR/spesifisitet**, **precision** og **accuracy**, og **F1** (som ikke står i notatene).
    - Å velge riktig metrikk ut fra hva en feil koster: dyre falske negative betyr **recall**, dyre falske positive betyr **precision**.
    - Hva **klassifiseringsterskelen** gjør, og hvorfor en ny terskel **ikke** gjør modellen bedre.
    - Å lese og tegne **ROC-kurven**, tolke **ROC AUC** som en rangeringssannsynlighet, og lese **precision–recall-kurven**. Eksamen 2024, oppgave 5 regnes helt for hånd.
    - Hvorfor en modell med $99\,\%$ accuracy kan være ubrukelig ved **ubalanserte data**, og tre verktøy mot det: ny terskel, **under-/oversampling** og **klassevekter** i vektet BCE.

    | | |
    |---|---|
    | **Emnekart** | §5 «Evaluering, terskel og ubalanserte data» (alle punktene i sjekklisten), og hull nr. 8 i §18 (accuracy-formel og F1). |
    | **Notatene** | s. 10–11 (accuracy og tap som kurver, metrikker, forvirringsmatrise, Tabell 4, Fig. 5), s. 11–12 (klassifiseringsterskel, ROC-kurve og AUC, Fig. 6), s. 12–13 (precision og recall, likn. 26–27, Fig. 7), s. 17–18 (ubalanserte data, prior probability shift, resampling, vektet tap, likn. 42–43). |
    | **Forkunnskaper** | `02_logistisk_regresjon_og_gradient_descent.py`: sigmoid, BCE og vektet BCE (del 3–4), terskelen $0{,}5$ og treningsløkken (del 8). `01_hva_er_maskinlaering_og_data.py`: trening og test (del 5). `00_forkunnskaper.py`: sannsynlighet som andel og betinget sannsynlighet (del 3). |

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
def sigmoid(z):
    """The sigmoid (logistic) function σ(z) = 1 / (1 + e^(-z)) (notes eq. 3)."""
    return 1.0 / (1.0 + np.exp(-z))


@app.function(hide_code=True)
def pct(x, d=1):
    """Format a share as a Norwegian percentage for prose, e.g. 0.9897 -> '99,0 %'."""
    if x != x:  # nan
        return "udefinert"
    return f"{100 * x:.{d}f}".replace(".", ",") + " %"


@app.function(hide_code=True)
def confusion_counts(y_true, scores, threshold):
    """TP, FN, FP, TN when «positive» means score > threshold (like `_y > 0.5` in the notes)."""
    y_true = np.asarray(y_true)
    pred = np.asarray(scores) > threshold
    tp = int(np.sum(pred & (y_true == 1)))
    fn = int(np.sum(~pred & (y_true == 1)))
    fp = int(np.sum(pred & (y_true == 0)))
    tn = int(np.sum(~pred & (y_true == 0)))
    return tp, fn, fp, tn


@app.function(hide_code=True)
def rates(tp, fn, fp, tn):
    """All metrics from a confusion matrix (nan when the denominator is 0)."""
    def div(a, b):
        return a / b if b else float("nan")
    return {
        "accuracy": div(tp + tn, tp + fn + fp + tn),
        "tpr": div(tp, tp + fn),  # recall, sensitivitet
        "fpr": div(fp, fp + tn),
        "tnr": div(tn, tn + fp),  # spesifisitet
        "precision": div(tp, tp + fp),  # PPV
        "f1": div(2 * tp, 2 * tp + fp + fn),  # = 2PR/(P+R)
    }


@app.function(hide_code=True)
def curve_points(y_true, scores):
    """ROC and precision–recall points for every threshold, from high to low.
    Tied scores are treated as one threshold. Returns fpr, tpr, recall, precision, auc."""
    order = np.argsort(-np.asarray(scores), kind="stable")
    s = np.asarray(scores)[order]
    y = np.asarray(y_true)[order]
    last_of_group = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]
    tp = np.cumsum(y)[last_of_group]
    fp = np.cumsum(1 - y)[last_of_group]
    fpr = np.r_[0.0, fp / fp[-1]]
    tpr = np.r_[0.0, tp / tp[-1]]
    recall = tp / tp[-1]
    precision = tp / (tp + fp)
    auc = float(np.trapezoid(tpr, fpr))
    return fpr, tpr, recall, precision, auc


@app.function(hide_code=True)
def draw_confusion(ax, tp, fn, fp, tn, title=None):
    """Draw a 2×2 confusion matrix in the exam layout: rows = true class (positive
    first), columns = predicted class. Correct cells green, errors red."""
    from matplotlib.patches import Rectangle

    cells = [
        (0, 0, "TP · sann positiv", tp, True),
        (0, 1, "FN · falsk negativ", fn, False),
        (1, 0, "FP · falsk positiv", fp, False),
        (1, 1, "TN · sann negativ", tn, True),
    ]
    for r, c, name, val, ok in cells:
        ax.add_patch(Rectangle((c, r), 1, 1, facecolor=COLORS[2] if ok else COLORS[7],
                               alpha=0.20, edgecolor="#fcfcfb", linewidth=4))
        ax.text(c + 0.5, r + 0.45, f"{val}", ha="center", va="center", fontsize=20, color="#0b0b0b")
        ax.text(c + 0.5, r + 0.78, name, ha="center", va="center", fontsize=9, color="#52514e")
    ax.set_xlim(0, 2)
    ax.set_ylim(2, 0)
    ax.set_xticks([0.5, 1.5], ["Predikert\npositiv", "Predikert\nnegativ"])
    ax.set_yticks([0.5, 1.5], ["Label\npositiv", "Label\nnegativ"])
    ax.xaxis.tick_top()
    ax.tick_params(length=0, labelsize=10, colors="#52514e")
    ax.grid(False)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_aspect("equal")
    if title:
        ax.set_title(title, pad=10)


@app.function(hide_code=True)
def confusion_figure(tp, fn, fp, tn, title):
    """One confusion matrix as a figure."""
    fig = Figure(figsize=(4.6, 4.2), layout="constrained")
    draw_confusion(fig.subplots(), tp, fn, fp, tn, title)
    return fig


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
def titanic_split():
    """Exactly the preprocessing from notebook 02 (del 8): drop ID/Embarked and missing
    rows, male -> 1, stratified 80/20 split, min–max scaling fitted on train only."""
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import MinMaxScaler

    df = make_titanic_like().drop(columns=["PassengerId", "Embarked"]).dropna()
    df = df.assign(Sex=(df["Sex"] == "male").astype(int))
    X_tr, X_te, y_tr, y_te = train_test_split(
        df[["Pclass", "Sex", "Age"]].to_numpy(float), df["Survived"].to_numpy(),
        test_size=0.2, random_state=0, stratify=df["Survived"],
    )
    scaler = MinMaxScaler().fit(X_tr)
    return scaler.transform(X_tr), scaler.transform(X_te), y_tr, y_te


@app.function(hide_code=True)
def train_logreg_gd(X, y, learning_rate=1.0, epochs=300):
    """The same gradient descent as LogisticRegressionGD.fit in notebook 02:
    start at zero, w ← w − η·mean((ŷ − y)·x), b ← b − η·mean(ŷ − y)."""
    w, b = np.zeros(X.shape[1]), 0.0
    for _ in range(epochs):
        error = sigmoid(X @ w + b) - y
        w = w - learning_rate * X.T @ error / len(y)
        b = b - learning_rate * np.mean(error)
    return w, b


@app.function(hide_code=True)
def screening_data(share, n=4000, seed=3):
    """Synthetic screening data: two features, positives («syke») shifted by 1.5 in both.
    `share` is the fraction of positives. Returns X_train, y_train, X_test, y_test,
    with the same share in both parts (n points each)."""
    rng = np.random.default_rng(seed)

    def draw(m):
        y = (rng.random(m) < share).astype(int)
        X = rng.normal(size=(m, 2)) + np.outer(y, [1.5, 1.5])
        return X, y

    X_tr, y_tr = draw(n)
    X_te, y_te = draw(n)
    return X_tr, y_tr, X_te, y_te


@app.function(hide_code=True)
def screening_runs(shares=(1, 2, 5, 10, 20, 30, 50)):
    """For each share of positives (in %): train a plain logistic regression on data with
    that share and return (y_test, scores on test data). Precomputed once for the lab."""
    from sklearn.linear_model import LogisticRegression

    runs = {}
    for p in shares:
        X_tr, y_tr, X_te, y_te = screening_data(p / 100)
        model = LogisticRegression().fit(X_tr, y_tr)
        runs[p] = (y_te, model.predict_proba(X_te)[:, 1])
    return runs


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 1. Hvorfor accuracy ikke er nok

    ### 1.1 Røykvarsleren som aldri piper

    Tenk deg en røykvarsler som er ødelagt: den piper **aldri**. Den henger i taket i $1000$ dager.

    - I $998$ av dagene brenner det ikke, og varsleren er stille. Det er riktig.
    - I $2$ av dagene brenner det, og varsleren er stille. Det er feil.

    Varsleren har rett $998$ av $1000$ ganger, altså $99{,}8\,\%$. Likevel er den helt ubrukelig. Den gjør aldri den ene jobben den har.

    Tallet vi nettopp regnet ut, heter **accuracy** (*accuracy*, på norsk også **treffsikkerhet**): andelen prediksjoner som er riktige.

    $$
    \text{Accuracy}=\frac{\text{antall riktige prediksjoner}}{\text{antall prediksjoner totalt}}.
    $$

    I notatene står accuracy bare som kode, `np.mean(true == pred)` (s. 9): sammenlign fasit og prediksjon, og ta gjennomsnittet av «riktig» (1) og «feil» (0).

    **Problemet:** accuracy teller alle feil likt, og den bryr seg ikke om **hvilken klasse** feilene havner i. Når den ene klassen er sjelden (brann, sjelden sykdom, svindel), kan en modell få høy accuracy bare ved å alltid gjette den vanlige klassen. Dette kommer vi tilbake til i del 7, og det er en av de vanligste fellene på eksamen.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 1.2 Titanic-modellen fra notatbok 02

    Vi henter fram modellen fra notatbok 02: samme syntetiske Titanic-data, samme forbehandling og samme gradient descent (læringsrate $1{,}0$, $300$ epoker). Funksjonene `titanic_split` og `train_logreg_gd` gjør nøyaktig det klassen `LogisticRegressionGD` gjorde der. Det nye er at vi tar vare på **sannsynlighetene** $\hat y$, ikke bare klassene. Dem trenger vi når vi skal leke med terskelen.

    Husk: **positiv** klasse ($y=1$) betyr «overlevde», negativ ($y=0$) betyr «overlevde ikke». «Positiv» betyr altså «klassen vi leter etter», ikke «noe bra». I et sykehus er «positiv» ofte «syk».
    """)
    return


@app.cell
def _():
    X_train_s, X_test_s, y_train, y_test = titanic_split()  # samme data og skalering som i 02
    titanic_w, titanic_b = train_logreg_gd(X_train_s, y_train)  # samme modell som i 02

    titanic_scores = sigmoid(X_test_s @ titanic_w + titanic_b)  # ŷ for hver testpassasjer
    titanic_pred = (titanic_scores > 0.5).astype(int)  # terskel 0,5, som i notatene

    print("antall testpassasjerer:", len(y_test), " overlevde:", y_test.sum())
    print("accuracy for modellen:     ", np.mean(titanic_pred == y_test).round(3))
    print("accuracy for «alltid døde»:", np.mean(y_test == 0).round(3))
    return titanic_pred, titanic_scores, y_test


@app.cell(hide_code=True)
def _(titanic_pred, y_test):
    _acc = np.mean(titanic_pred == y_test)
    _base = np.mean(y_test == 0)
    mo.md(rf"""
    Modellen har **{pct(_acc)}** accuracy. Men en «modell» som bare sier «døde» om alle, uten å se på dataene, får **{pct(_base)}**, fordi {int(np.sum(y_test == 0))} av {len(y_test)} testpassasjerer døde. En slik dum regel kalles en **baseline** (*baseline*, sammenligningsgrunnlag). En modell som ikke slår baseline, har ikke lært noe nyttig.

    Du gjorde nøyaktig dette i **prosjekt 2**: på vikingdataene ga «alltid døde» $55{{,}}6\,\%$, og treet ditt måtte slå det.

    Modellen slår baseline. Men vi vet fortsatt ikke **hvilke** feil den gjør. Overser den mange som overlevde? Eller spår den overlevelse for mange som døde? Notatene sier det slik (s. 10–11): tap og accuracy forteller «kun en liten del av historien». Vi trenger **metrikker** (*metrics*) som gir mening for mennesker. Som du lærte i 02 (del 5.5): en metrikk trenger ikke være deriverbar, det er bare tapsfunksjonen som må det.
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
    calc_1_1 = mo.ui.number(label="Accuracy =")
    quiz_1_2 = mc_quiz(
        {
            "Vi vet ikke om den finner noen syke i det hele tatt": r"Riktig tankegang. Å alltid si «frisk» gir også $95\,\%$. Accuracy alene sier ingenting om hvordan det går med den **sjeldne** klassen. Vi må se på flere metrikker (del 3).",
            "Den er svært god, 95 % er høyt": r"$95\,\%$ høres høyt ut, men det er nøyaktig det en modell som **alltid** sier «frisk» får. Sammenlign alltid med en baseline.",
            "Den finner 95 % av de syke": r"Det ville vært **recall** (del 3). Accuracy blander sammen begge klassene, så den sier ikke hvor mange av de syke som blir funnet.",
            "Den er overtilpasset": r"Overtilpasning måler vi ved å sammenligne trenings- og testfeil (notatbok 04). Her er problemet at accuracy er et dårlig mål når klassene er skjevt fordelt.",
        },
        correct="Vi vet ikke om den finner noen syke i det hele tatt",
    )
    return calc_1_1, quiz_1_2


@app.cell(hide_code=True)
def _(calc_1_1):
    calc_block(
        r"**Spørsmål 1.1.** En røykvarsler som aldri piper, henger oppe i $365$ dager. Det brenner én av dagene. Hva er accuracy? Svar som desimaltall med tre desimaler.",
        calc_1_1, 364 / 365, 0.0015,
        r"""
    Varsleren er stille hver dag. Den har rett de $364$ dagene uten brann og feil den ene dagen med brann:

    $$\text{Accuracy}=\frac{364}{365}\approx0{,}997 .$$

    Nesten $100\,\%$, og likevel oppdaget den $0$ av $1$ branner.
    """,
        hint="Hvor mange dager har varsleren rett når den alltid er stille?",
    )
    return


@app.cell(hide_code=True)
def _(quiz_1_2):
    quiz_block(r"**Spørsmål 1.2.** En modell for en sykdom får $95\,\%$ accuracy på testdata. I testdataene er $95\,\%$ av personene friske. Hva kan du si om modellen?", quiz_1_2)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 2. Forvirringsmatrisen: fire mulige utfall

    ### 2.1 Røykvarsleren igjen

    Hver gang modellen gjetter, skjer én av fire ting. Med røykvarsleren:

    | | **Varsleren piper** (predikert positiv) | **Varsleren er stille** (predikert negativ) |
    |---|---|---|
    | **Det brenner** (sann klasse positiv) | **TP**, sann positiv (*true positive*): piper, og det brenner. Bra. | **FN**, falsk negativ (*false negative*): stille mens det brenner. **Farlig!** |
    | **Det brenner ikke** (sann klasse negativ) | **FP**, falsk positiv (*false positive*): piper fordi du steker bacon. Falsk alarm. | **TN**, sann negativ (*true negative*): stille, og ingen brann. Bra. |

    **Huskeregel for navnene:**

    - **Siste ord** er hva modellen **sa**: «positiv» (piper) eller «negativ» (stille).
    - **Første ord** er om modellen hadde **rett**: «sann» (*true*) eller «falsk» (*false*).

    Så en **falsk negativ** er: modellen sa «negativ», og det var feil. Altså var den sanne klassen positiv. En **falsk positiv** er en falsk alarm.

    Tabellen over kalles en **forvirringsmatrise** (*confusion matrix*): den viser hvor modellen blir «forvirret» (notatene s. 11, Fig. 5). De riktige svarene ligger på **diagonalen** (TP og TN), feilene utenfor (FN og FP).
    """)
    return


@app.cell(hide_code=True)
def _():
    exam_trap(r"""
    **Les overskriftene før du regner.** Eksamen 2024 (oppgave 5) har **rader = sann klasse** («Label positiv», «Label negativ») og **kolonner = predikert klasse**, med **positiv først**. Notatenes Fig. 5 og `sklearn.metrics.confusion_matrix` har også rader = sann klasse, men **negativ først**: øverste rad er TN, FP. Plasseringen av TP varierer altså. Finn alltid cellen der *sann* og *predikert* er begge positive. I denne notatboken bruker vi eksamensoppsettet.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 2.2 Forvirringsmatrisen for Titanic-modellen

    Å fylle inn matrisen er bare telling: for hver testpassasjer, sjekk fasit og prediksjon, og legg til én i riktig celle. I numpy teller vi alle på en gang:
    """)
    return


@app.cell
def _(titanic_pred, y_test):
    from sklearn.metrics import confusion_matrix

    tp = np.sum((titanic_pred == 1) & (y_test == 1))  # sa «overlevde», og det stemte
    fn = np.sum((titanic_pred == 0) & (y_test == 1))  # sa «døde», men personen overlevde
    fp = np.sum((titanic_pred == 1) & (y_test == 0))  # sa «overlevde», men personen døde
    tn = np.sum((titanic_pred == 0) & (y_test == 0))  # sa «døde», og det stemte
    print("TP, FN, FP, TN =", tp, fn, fp, tn)

    # scikit-learn: rader = sann klasse, kolonner = predikert, men NEGATIV FØRST
    print(confusion_matrix(y_test, titanic_pred))  # [[TN, FP], [FN, TP]]
    return fn, fp, tn, tp


@app.cell(hide_code=True)
def _(fn, fp, tn, tp):
    mo.vstack([
        confusion_figure(tp, fn, fp, tn, "Titanic-modellen på testdata, terskel 0,5"),
        mo.md(rf"""
    *Figur 1.* Forvirringsmatrisen i eksamensoppsettet. Grønne celler er riktige svar, røde er feil. Diagonalen gir $TP+TN={tp}+{tn}={tp + tn}$ riktige av ${tp + fn + fp + tn}$, altså accuracy ${tex((tp + tn) / (tp + fn + fp + tn))}$. Men nå ser vi også **hvilke** feil modellen gjør: den overså ${fn}$ av de ${tp + fn}$ som overlevde (FN), og den spådde overlevelse for ${fp}$ som døde (FP).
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
    quiz_2_1 = mc_quiz(
        {
            "Falsk negativ (FN)": r"Varsleren sa «negativ» (stille), og det var feil, for det brant. Dette er den farlige feilen for en røykvarsler.",
            "Falsk positiv (FP)": r"En falsk positiv er en **falsk alarm**: varsleren piper uten brann. Her piper den ikke.",
            "Sann negativ (TN)": r"Sann negativ er stille **og** ingen brann. Her brant det, så stillheten var feil.",
            "Sann positiv (TP)": r"Sann positiv krever at varsleren **piper**. Siste ord er hva modellen sa.",
        },
        correct="Falsk negativ (FN)",
    )
    quiz_2_2 = mc_quiz(
        {
            "FP": r"Raden sier at sann klasse er negativ, kolonnen at modellen sa positiv. Modellen sa «positiv» og tok feil: falsk positiv.",
            "FN": r"FN er sann positiv, predikert negativ: raden «Label positiv», kolonnen «Predikert negativ». Du har byttet om rad og kolonne.",
            "TN": r"TN er sann negativ **og** predikert negativ. Her sa modellen positiv.",
            "TP": r"TP krever at den sanne klassen er positiv. Raden sier «Label negativ».",
        },
        correct="FP",
    )
    quiz_2_3 = mc_quiz(
        {
            "35": r"`confusion_matrix` gir `[[TN, FP], [FN, TP]]`: negativ først. TP er nederst til høyre.",
            "73": r"$73$ er øverst til venstre. I scikit-learn er det **TN**, fordi første rad og kolonne er klasse $0$ (negativ).",
            "16": r"$16$ står i rad «sann 0», kolonne «predikert 1». Det er FP.",
            "22": r"$22$ står i rad «sann 1», kolonne «predikert 0». Det er FN.",
        },
        correct="35",
    )
    return quiz_2_1, quiz_2_2, quiz_2_3


@app.cell(hide_code=True)
def _(quiz_2_1):
    quiz_block(r"**Spørsmål 2.1.** Det brenner på kjøkkenet, men røykvarsleren er stille. Hvilket utfall er dette?", quiz_2_1)
    return


@app.cell(hide_code=True)
def _(quiz_2_2):
    quiz_block(r"**Spørsmål 2.2.** I eksamensoppsettet (rader «Label positiv/negativ», kolonner «Predikert positiv/negativ»): hva står i cellen i raden **Label negativ** og kolonnen **Predikert positiv**?", quiz_2_2)
    return


@app.cell(hide_code=True)
def _(quiz_2_3):
    quiz_block(r"""**Spørsmål 2.3.** Du kjører `confusion_matrix(y_test, y_pred)` i scikit-learn og får `[[73, 16], [22, 35]]`. Hvor mange **sanne positive** er det?""", quiz_2_3)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 3. Metrikker: fire tall i matrisen, mange spørsmål

    ### 3.1 Et regneeksempel: hurtigtest på en skole

    En hurtigtest for en smittsom sykdom prøves på $200$ elever. $40$ er faktisk syke («positiv»), $160$ er friske. Resultatet:

    | | Predikert positiv (testen sier syk) | Predikert negativ (testen sier frisk) | Sum |
    |---|---|---|---|
    | **Label positiv** (er syk) | $TP=30$ | $FN=10$ | $P=40$ |
    | **Label negativ** (er frisk) | $FP=20$ | $TN=140$ | $N=160$ |

    Her er $P=TP+FN$ antallet som **faktisk er positive**, og $N=TN+FP$ antallet som **faktisk er negative**. Hver metrikk under er svaret på et vanlig spørsmål. Les spørsmålet først, så blir formelen opplagt.

    **True positive rate (TPR)**, også kalt **recall** og **sensitivitet** (*sensitivity*):
    «Av alle som **faktisk er syke**, hvor stor andel fant testen?»

    $$\text{TPR}=\text{Recall}=\frac{TP}{P}=\frac{TP}{TP+FN}=\frac{30}{40}=0{,}75 .$$

    **False positive rate (FPR)**, «sannsynlighet for falsk alarm»:
    «Av alle som **faktisk er friske**, hvor stor andel fikk feilaktig beskjed om at de er syke?»

    $$\text{FPR}=\frac{FP}{N}=\frac{FP}{FP+TN}=\frac{20}{160}=0{,}125 .$$

    **True negative rate (TNR)**, også kalt **spesifisitet** (*specificity*):
    «Av alle som **faktisk er friske**, hvor stor andel fikk riktig beskjed?»

    $$\text{TNR}=\frac{TN}{N}=\frac{TN}{TN+FP}=\frac{140}{160}=0{,}875=1-\text{FPR}.$$

    **Positive predictive value (PPV)**, også kalt **precision** (*presisjon*):
    «Av alle testen **slo alarm for**, hvor stor andel var faktisk syke?»

    $$\text{Precision}=\frac{TP}{TP+FP}=\frac{30}{50}=0{,}6 .$$

    **Accuracy:** «Hvor stor andel av alle svarene var riktige?»

    $$\text{Accuracy}=\frac{TP+TN}{TP+TN+FP+FN}=\frac{30+140}{200}=0{,}85 .$$

    De fire første står i notatenes **Tabell 4** (s. 11), og precision og recall igjen som likn. 26–27 (s. 12). **Accuracy-formelen står ikke i notatene** (bare som kode), men du må kunne den.

    **Det viktigste trikset:** se på **nevneren** (tallet du deler på).

    - Recall, FPR og spesifisitet deler på en **rad**: alle som *faktisk* er positive (eller negative). De spør: «Hvordan gikk det med denne gruppen?»
    - Precision deler på en **kolonne**: alle modellen *sa* var positive. Den spør: «Kan jeg stole på en alarm?»
    """)
    return


@app.function(hide_code=True)
def metric_map_figure():
    """Five mini confusion matrices showing which cells each metric uses:
    dark = numerator (over brøkstreken), light = the rest of the denominator."""
    from matplotlib.patches import Rectangle

    pos = {"TP": (0, 0), "FN": (0, 1), "FP": (1, 0), "TN": (1, 1)}
    panels = [
        ("Recall / TPR", "TP / (TP + FN)", {"TP"}, {"TP", "FN"}),
        ("FPR", "FP / (FP + TN)", {"FP"}, {"FP", "TN"}),
        ("Spesifisitet / TNR", "TN / (TN + FP)", {"TN"}, {"TN", "FP"}),
        ("Precision / PPV", "TP / (TP + FP)", {"TP"}, {"TP", "FP"}),
        ("Accuracy", "(TP + TN) / alle", {"TP", "TN"}, {"TP", "FN", "FP", "TN"}),
    ]
    fig = Figure(figsize=(11, 3.1), layout="constrained")
    axes = fig.subplots(1, 5)
    for ax, (name, formula, num, den) in zip(axes, panels):
        for cell, (r, c) in pos.items():
            if cell in num:
                face, alpha = COLORS[0], 0.75
            elif cell in den:
                face, alpha = COLORS[0], 0.22
            else:
                face, alpha = "#e1e0d9", 0.35
            ax.add_patch(Rectangle((c, r), 1, 1, facecolor=face, alpha=alpha, edgecolor="#fcfcfb", linewidth=3))
            ax.text(c + 0.5, r + 0.5, cell, ha="center", va="center", fontsize=13,
                    color="#fcfcfb" if cell in num else "#0b0b0b")
        ax.set_xlim(0, 2)
        ax.set_ylim(2, 0)
        ax.set_aspect("equal")
        ax.set_xticks([0.5, 1.5], ["pred.\npos.", "pred.\nneg."])
        ax.set_yticks([0.5, 1.5], ["label\npos.", "label\nneg."])
        ax.xaxis.tick_top()
        ax.tick_params(length=0, labelsize=8, colors="#52514e")
        ax.grid(False)
        for side in ax.spines.values():
            side.set_visible(False)
        ax.set_title(f"{name}\n{formula}", fontsize=10, pad=8)
    fig.suptitle("Hvilke celler bruker hver metrikk? Mørk = teller, mørk + lys = nevner", fontsize=12)
    return fig


@app.cell(hide_code=True)
def _():
    mo.vstack([
        metric_map_figure(),
        mo.md(r"""
    *Figur 2.* Hver lille matrise er i eksamensoppsettet (rad = sann klasse, kolonne = predikert). Mørke celler står **over** brøkstreken, mørke og lyse celler til sammen står **under**. Recall, FPR og spesifisitet bruker én **rad**. Precision bruker én **kolonne**. Accuracy bruker diagonalen over alle fire.
    """),
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 3.2 F1: ett tall som krever både precision og recall

    Precision og recall drar ofte i hver sin retning (det ser du i del 4). Noen ganger vil vi ha **ett** tall som bare blir høyt når **begge** er høye. Da bruker vi **F1-score** (*F1 score*):

    $$
    F_1=\frac{2\cdot\text{Precision}\cdot\text{Recall}}{\text{Precision}+\text{Recall}}.
    $$

    Dette er det **harmoniske gjennomsnittet** av de to. Det straffer et lavt tall mye hardere enn vanlig gjennomsnitt gjør.

    **Hurtigtesten:** $F_1=\dfrac{2\cdot0{,}6\cdot0{,}75}{0{,}6+0{,}75}=\dfrac{0{,}9}{1{,}35}\approx0{,}667$.

    **Hvorfor ikke bare vanlig gjennomsnitt?** Tenk på en «test» som sier «syk» om **alle** på en skole der $2\,\%$ er syke. Den finner alle de syke, så recall $=1$. Men bare $2\,\%$ av alarmene er ekte, så precision $=0{,}02$. Vanlig gjennomsnitt gir $0{,}51$, som høres greit ut. F1 gir $\dfrac{2\cdot0{,}02\cdot1}{1{,}02}\approx0{,}04$ og avslører at testen er ubrukelig.

    *F1 og accuracy-formelen står ikke i notatene* (Emnekart §18, hull nr. 8). F1 er ikke spurt om direkte på eksamen, men den er standard i faget, og den hjelper deg å forstå avveiningen mellom precision og recall.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 3.3 Det samme for Titanic-modellen i kode

    Formlene blir én linje hver. `tp`, `fn`, `fp` og `tn` er tellingene fra del 2.2:
    """)
    return


@app.cell
def _(fn, fp, tn, tp):
    recall = tp / (tp + fn)  # TPR/sensitivitet: av alle som overlevde, hvor mange fant vi?
    fpr = fp / (fp + tn)  # av alle som døde, hvor mange fikk feilaktig «overlevde»?
    specificity = tn / (tn + fp)  # TNR = 1 - FPR
    precision = tp / (tp + fp)  # PPV: av alle vi sa «overlevde» om, hvor mange gjorde det?
    accuracy = (tp + tn) / (tp + fn + fp + tn)
    f1 = 2 * precision * recall / (precision + recall)

    print(f"recall {recall:.3f}  FPR {fpr:.3f}  spesifisitet {specificity:.3f}")
    print(f"precision {precision:.3f}  accuracy {accuracy:.3f}  F1 {f1:.3f}")
    # scikit-learn har ferdige funksjoner: recall_score, precision_score, f1_score, accuracy_score
    return precision, recall


@app.cell(hide_code=True)
def _(precision, recall):
    mo.md(rf"""
    **Les tallene.** Recall er bare ${tex(recall)}$: modellen finner omtrent $6$ av $10$ som overlevde. Precision er ${tex(precision)}$: når modellen sier «overlevde», har den rett i omtrent $7$ av $10$ tilfeller. Accuracy skjulte denne forskjellen.

    **Fra prosjekt 2:** Der regnet du ut TN, FP, FN og TP fra `confusion_matrix` og laget TPR, FPR, TNR og FNR (falsk negativ rate, $FN/(FN+TP)=1-\text{{TPR}}$) **for hånd**, akkurat som over.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 3.4 Velg metrikk etter hva en feil koster

    Ingen modell er perfekt. Spørsmålet er **hvilken feil som er verst**. Notatene (s. 12) gir regelen:

    | Situasjon | Den dyre feilen | Metrikken som må være høy |
    |---|---|---|
    | Sjelden, dødelig sykdom (eksamen 2024, 7a). Røykvarsler. Kreftscreening. | **Falsk negativ:** en syk person blir sendt hjem. | **Recall** $=\dfrac{TP}{TP+FN}$, fordi FN står i nevneren. |
    | Politiet vurderer utrykning ut fra meldinger på X (eksamen 2024, 7c). Spamfilter som kan kaste viktig e-post. | **Falsk positiv:** en dyr utrykning for ingenting. | **Precision** $=\dfrac{TP}{TP+FP}$, fordi FP står i nevneren. |

    **Huskeregel:** den dyre feilen skal stå i **nevneren** til metrikken du velger. Da trekker hver dyr feil metrikken ned, og modellen må unngå dem for å score høyt.

    **Fella: spesifisitet.** Spesifisitet $=\dfrac{TN}{TN+FP}$ har også FP i nevneren. Hvorfor er ikke den svaret når falske alarmer er dyre? Fordi negative tilfeller ofte er **svært** mange. Et regneeksempel for politiet:

    - $100\,000$ meldinger, bare $50$ er ekte trusler.
    - Modellen slår alarm for $500$ meldinger. $45$ av dem er ekte ($TP=45$), $455$ er falske alarmer ($FP=455$).
    - De andre meldingene er $TN=100\,000-50-455=99\,495$ og $FN=5$.

    Da er spesifisiteten $\dfrac{99\,495}{99\,950}\approx0{,}995$. Det ser strålende ut! Men precision er $\dfrac{45}{500}=0{,}09$: **91 % av utrykningene er bortkastet**. De mange TN-ene «drukner» de falske alarmene i spesifiteten. Precision ser bare på alarmene, og der synes de.
    """)
    return


@app.cell(hide_code=True)
def _():
    exam_trap(r"""
    Når spørsmålet sier «det er viktig å unngå mange **falske positive**», er svaret **precision**, ikke spesifisitet (eksamen 2024, oppgave 7c). Når det sier «det er alvorlig med mange **falske negative**», er svaret **recall** (7a). Accuracy er aldri svaret når den ene klassen er sjelden.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### Test deg selv (del 3)

    Oppgave 3.1–3.3 bruker denne forvirringsmatrisen fra en modell som skal oppdage **svindel** i $1000$ korttransaksjoner (positiv = svindel):

    | | Predikert positiv | Predikert negativ |
    |---|---|---|
    | **Label positiv** | $TP=16$ | $FN=4$ |
    | **Label negativ** | $FP=24$ | $TN=956$ |
    """)
    return


@app.cell(hide_code=True)
def _():
    calc_3_1 = mo.ui.number(label="Recall =")
    calc_3_2 = mo.ui.number(label="Precision =")
    calc_3_3 = mo.ui.number(label="F1 =")
    quiz_3_4 = mc_quiz(
        {
            "Recall": r"En kreft som ikke blir oppdaget, er en falsk negativ, og FN står i nevneren til recall. Høy recall betyr at nesten alle syke blir funnet.",
            "Precision": r"Precision straffer falske **alarmer**. En ekstra kontroll for en frisk person er plagsom, men langt mindre alvorlig enn å overse kreft.",
            "Spesifisitet": r"Spesifisitet handler om de **friske** (TN og FP). Den sier ingenting om hvor mange syke vi overser.",
            "Accuracy": r"Kreft er sjeldent i en screening. Da kan accuracy være høy selv om modellen overser nesten alle syke.",
        },
        correct="Recall",
    )
    quiz_3_5 = mc_quiz(
        {
            "Precision": r"Den dyre feilen er at en viktig e-post havner i spam: en **falsk positiv**. Precision $=TP/(TP+FP)$ har FP i nevneren og måler hvor mye du kan stole på «spam»-stempelet.",
            "Spesifisitet": r"Spesifisitet har også FP i nevneren, men den deler på **alle** vanlige e-poster. Er de mange, blir den høy selv om mange spam-stempler er feil. Det er distraktoren eksamen bruker (2024, oppgave 7c).",
            "Recall": r"Recall straffer at spam slipper **gjennom** (FN). Det er irriterende, men ikke den dyre feilen her.",
            "Accuracy": r"Accuracy blander begge feiltypene og sier ikke hvilken feil som skjer.",
        },
        correct="Precision",
    )
    return calc_3_1, calc_3_2, calc_3_3, quiz_3_4, quiz_3_5


@app.cell(hide_code=True)
def _(calc_3_1):
    calc_block(
        r"**Spørsmål 3.1.** Regn ut **recall** for svindelmodellen.",
        calc_3_1, 0.8, 0.005,
        r"""
    Recall deler på raden **Label positiv**: alle som faktisk er svindel.

    $$\text{Recall}=\frac{TP}{TP+FN}=\frac{16}{16+4}=\frac{16}{20}=0{,}8 .$$

    Modellen fanger $80\,\%$ av svindelen.
    """,
        hint="Recall deler på alle som faktisk er positive: TP + FN.",
    )
    return


@app.cell(hide_code=True)
def _(calc_3_2):
    calc_block(
        r"**Spørsmål 3.2.** Regn ut **precision** for svindelmodellen.",
        calc_3_2, 0.4, 0.005,
        r"""
    Precision deler på kolonnen **Predikert positiv**: alle transaksjoner modellen stoppet.

    $$\text{Precision}=\frac{TP}{TP+FP}=\frac{16}{16+24}=\frac{16}{40}=0{,}4 .$$

    Bare $4$ av $10$ stoppede transaksjoner er faktisk svindel. Legg merke til at accuracy er $\frac{16+956}{1000}=0{,}972$. Den høye accuracy skjuler at de fleste alarmene er falske.
    """,
        hint="Precision deler på alle modellen sa var positive: TP + FP.",
    )
    return


@app.cell(hide_code=True)
def _(calc_3_3):
    calc_block(
        r"**Spørsmål 3.3.** Regn ut **F1** for svindelmodellen med tre desimaler.",
        calc_3_3, 2 * 0.4 * 0.8 / 1.2, 0.003,
        r"""
    Med precision $0{,}4$ og recall $0{,}8$:

    $$F_1=\frac{2\cdot0{,}4\cdot0{,}8}{0{,}4+0{,}8}=\frac{0{,}64}{1{,}2}\approx0{,}533 .$$

    Vanlig gjennomsnitt ville gitt $0{,}6$. F1 ligger nærmere det **laveste** av de to tallene.

    Kortversjon som gir det samme: $F_1=\dfrac{2TP}{2TP+FP+FN}=\dfrac{32}{32+24+4}=\dfrac{32}{60}\approx0{,}533$.
    """,
        hint="Regn ut precision og recall først (3.1 og 3.2), og sett inn i F1 = 2PR/(P+R).",
    )
    return


@app.cell(hide_code=True)
def _(quiz_3_4):
    quiz_block(r"**Spørsmål 3.4.** En modell skal brukes i **kreftscreening**. Det verste som kan skje, er at en pasient med kreft blir sendt hjem som frisk. Hvilken metrikk er viktigst at modellen skårer høyt på?", quiz_3_4)
    return


@app.cell(hide_code=True)
def _(quiz_3_5):
    quiz_block(r"**Spørsmål 3.5.** Et **spamfilter** (positiv = spam) flytter e-post til spam-mappen. Det verste som kan skje, er at en viktig jobbmail havner der og aldri blir lest. Hvilken metrikk er viktigst?", quiz_3_5)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 4. Klassifiseringsterskelen: en bryter du stiller selv

    ### 4.1 Fra sannsynlighet til ja/nei

    Modellen gir en sannsynlighet $\hat y$ mellom $0$ og $1$. For å få et ja/nei bruker notatene (s. 11) denne linjen:

    ```python
    [1 if _y > 0.5 else 0 for _y in y_pred]
    ```

    Tallet $0{,}5$ er **klassifiseringsterskelen** (*classification threshold*). Den er ikke lært av modellen. Det er et valg **du** tar. Husk paraplyen fra notatbok 02: tar du med paraply ved $30\,\%$ sjanse for regn, eller først ved $70\,\%$? Begge er fornuftige, alt etter hvor mye du hater å bli våt.

    Notatene gir et eksempel: vil vi være forsiktige og ikke si at en person overlever med mindre modellen er ganske sikker, kan vi bruke terskelen $0{,}7$ i stedet.

    **Hva skjer når du flytter terskelen?**

    - **Lavere terskel** (f.eks. $0{,}3$): flere får «positiv». Vi finner flere av de ekte positive (TP opp, FN ned, så **recall øker**), men vi får også flere falske alarmer (FP opp, så **precision synker som regel**).
    - **Høyere terskel** (f.eks. $0{,}7$): færre får «positiv». Færre falske alarmer (precision øker som regel), men vi overser flere (recall synker).

    Det er en **avveining** (*trade-off*): du kan ikke få mer av det ene uten å betale med det andre (notatene s. 12). Figuren under viser hvorfor.
    """)
    return


@app.function(hide_code=True)
def score_hills_figure(y_true, scores, thresholds=(0.3, 0.7)):
    """Histogram of ŷ for each true class ('two hills') with a threshold line per panel."""
    bins = np.linspace(0, 1, 26)
    fig = Figure(figsize=(10.5, 4.0), layout="constrained")
    axes = fig.subplots(1, len(thresholds), sharey=True)
    for ax, t in zip(axes, thresholds):
        ax.hist(scores[y_true == 0], bins=bins, color=COLORS[0], alpha=0.45, edgecolor=COLORS[0],
                linewidth=0.8, label="døde (sann negativ klasse)")
        ax.hist(scores[y_true == 1], bins=bins, color=COLORS[1], alpha=0.45, edgecolor=COLORS[1],
                linewidth=0.8, label="overlevde (sann positiv klasse)")
        ax.axvline(t, color="#0b0b0b", linewidth=2)
        top = ax.get_ylim()[1]
        ax.text(t - 0.02, top * 0.93, "← sier «døde»", ha="right", va="top", fontsize=9, color="#52514e")
        ax.text(t + 0.02, top * 0.93, "sier «overlevde» →", ha="left", va="top", fontsize=9, color="#52514e")
        tp, fn, fp, tn = confusion_counts(y_true, scores, t)
        r = rates(tp, fn, fp, tn)
        ax.set_title(
            f"Terskel {t:.1f}".replace(".", ",")
            + f":  TP={tp}, FN={fn}, FP={fp}, TN={tn}\n"
            + f"recall {r['tpr']:.2f}, precision {r['precision']:.2f}".replace(".", ","),
            fontsize=11,
        )
        ax.set_xlabel("modellens ŷ (sannsynlighet for å overleve)")
        ax.set_xlim(0, 1)
    axes[0].set_ylabel("antall testpassasjerer")
    axes[0].legend(loc="center right", fontsize=9)
    return fig


@app.cell(hide_code=True)
def _(titanic_scores, y_test):
    mo.vstack([
        score_hills_figure(y_test, titanic_scores),
        mo.md(r"""
    *Figur 3.* To «hauger»: $\hat y$ for passasjerene som døde (blå) og som overlevde (oransje). Den svarte streken er terskelen. Alt til høyre for streken får «overlevde». **Oransje til høyre** er TP, **oransje til venstre** er FN, **blått til høyre** er FP, **blått til venstre** er TN. Flytt streken til venstre (terskel $0{,}3$), og den fanger mer oransje (recall opp), men også mer blått (flere falske alarmer). Haugene overlapper, så **ingen** terskel skiller dem perfekt.
    """),
    ])
    return


@app.cell(hide_code=True)
def _(titanic_scores, y_test):
    _rows = []
    for _t in [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
        _tp, _fn, _fp, _tn = confusion_counts(y_test, titanic_scores, _t)
        _r = rates(_tp, _fn, _fp, _tn)
        _rows.append(
            f"| ${tex(_t, 1)}$ | {_tp} | {_fn} | {_fp} | {_tn} | ${tex(_r['tpr'], 2)}$ | ${tex(_r['fpr'], 2)}$ | ${tex(_r['precision'], 2)}$ | ${tex(_r['accuracy'], 2)}$ |"
        )
    mo.md(
        r"""
    Den samme modellen med sju forskjellige terskler:

    | Terskel | TP | FN | FP | TN | Recall | FPR | Precision | Accuracy |
    |---|---|---|---|---|---|---|---|---|
    """
        + "\n".join("    " + _row for _row in _rows)
        + r"""

    Les nedover tabellen (terskelen **øker**): TP og FP synker, recall og FPR synker, og precision øker stort sett. Accuracy er best rundt $0{,}5$ her, men det er ikke nødvendigvis terskelen du vil ha. Det avhenger av hva feilene koster (del 3.4).
    """
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 4.2 En ny terskel gjør ikke modellen bedre

    Se på figur 3 igjen. Når du flytter terskelen, flytter du bare **streken**. **Haugene står stille.** Modellen gir nøyaktig de samme sannsynlighetene som før.

    Notatene sier det rett ut (s. 17): å justere terskelen **forbedrer ikke modellen**, det endrer bare hvordan vi forholder oss til modellens prediksjoner. Du bytter bare én type feil mot en annen.

    En **bedre modell** er en modell der haugene ligger **lenger fra hverandre**, så det overlapper mindre. Det får du med bedre features, mer data eller en annen modell, ikke med en ny terskel.

    **Sammenligning:** Terskelen er som å flytte grensen for bestått på en eksamen. Flytter du grensen fra 40 til 30 poeng, består flere. Men ingen av studentene kan mer enn før.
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
            "Recall øker, og precision synker som regel": r"Flere får «positiv». Da fanger vi flere ekte positive (TP opp, FN ned), men får også flere falske alarmer (FP opp).",
            "Recall synker, og precision øker": r"Det er det som skjer når du **hever** terskelen. Lavere terskel betyr at det skal mindre til for å bli kalt positiv.",
            "Både recall og precision øker": r"Det ville vært en bedre modell, ikke en ny terskel. En ny terskel bytter bare én feiltype mot en annen.",
            "Ingenting endres, terskelen påvirker bare tapet": r"Terskelen påvirker ikke tapet (BCE bruker $\hat y$ direkte), men den bestemmer hvilke prediksjoner som blir 1 og 0. Da endres TP, FP, FN og TN.",
        },
        correct="Recall øker, og precision synker som regel",
    )
    quiz_4_2 = mc_quiz(
        {
            "Nei, den gir de samme sannsynlighetene; du har bare byttet én feiltype mot en annen": r"Riktig. Haugene i figur 3 står stille; bare streken flyttes (notatene s. 17). Recall gikk opp fordi du godtar flere falske alarmer.",
            "Ja, recall er høyere, så modellen er bedre": r"Recall gikk opp fordi flere får «positiv». Det koster flere falske positive. Modellen har ikke lært noe nytt.",
            "Ja, fordi terskelen er en parameter som modellen har lært": r"Terskelen er et valg du tar etter treningen. Den læres ikke av gradient descent.",
            "Nei, en lavere terskel gjør alltid modellen dårligere": r"«Alltid» er nesten alltid feil på eksamen. En lavere terskel kan passe godt når falske negative er dyre. Den gjør modellen verken bedre eller dårligere.",
        },
        correct="Nei, den gir de samme sannsynlighetene; du har bare byttet én feiltype mot en annen",
    )
    return quiz_4_1, quiz_4_2


@app.cell(hide_code=True)
def _(quiz_4_1):
    quiz_block(r"**Spørsmål 4.1.** Du senker terskelen fra $0{,}5$ til $0{,}2$. Hva skjer som regel?", quiz_4_1)
    return


@app.cell(hide_code=True)
def _(quiz_4_2):
    quiz_block(r"**Spørsmål 4.2.** Du senker terskelen fra $0{,}5$ til $0{,}3$, og recall går fra $0{,}61$ til $0{,}67$. Er modellen blitt bedre?", quiz_4_2)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 5. ROC-kurven, AUC og precision–recall-kurven

    ### 5.1 Alle tersklene på én gang

    Tabellen i del 4 viste sju terskler. Kan vi se **alle** terskler samtidig? Ja: hver terskel gir én forvirringsmatrise, og fra den regner vi ut to tall:

    - $\text{FPR}$ (andelen negative som får falsk alarm), langs $x$-aksen,
    - $\text{TPR}$ (recall, andelen positive vi finner), langs $y$-aksen.

    Hver terskel blir ett **punkt** $(\text{FPR},\,\text{TPR})$. Går vi gjennom alle tersklene fra $1$ ned til $0$ og trekker en strek gjennom punktene, får vi **ROC-kurven** (*Receiver Operating Characteristic*, notatene s. 11–12, Fig. 6).

    **Endepunktene:**

    - **Terskel $1$:** nesten ingen får «positiv». Da er TP og FP begge $0$, og vi står i $(0,\,0)$ nede til venstre.
    - **Terskel $0$:** alle får «positiv». Da finner vi alle positive (TPR $=1$), men alle negative får også alarm (FPR $=1$). Vi står i $(1,\,1)$ oppe til høyre.

    **Altså: lavere terskel flytter punktet opp og til høyre.** Flere positive prediksjoner gir høyere TPR **og** høyere FPR.

    **Drømmehjørnet** er $(0,\,1)$ oppe til venstre: alle positive funnet, ingen falske alarmer. Jo nærmere kurven går det hjørnet, jo bedre er modellen.

    **Diagonalen er tilfeldig gjetting.** Tenk deg en «modell» som kaster en mynt og sier «positiv» med sannsynlighet $q$. Den treffer en andel $q$ av de positive (TPR $=q$) og en andel $q$ av de negative (FPR $=q$). Punktet blir $(q,\,q)$, altså på diagonalen. En modell må ligge **over** diagonalen for å være bedre enn myntkast.
    """)
    return


@app.function(hide_code=True)
def roc_figure(y_true, scores, marks=(0.8, 0.7, 0.5, 0.3, 0.2)):
    """ROC curve with a few thresholds marked, the random diagonal and the ideal corner."""
    fpr, tpr, _, _, auc = curve_points(y_true, scores)
    fig = Figure(figsize=(5.6, 5.2), layout="constrained")
    ax = fig.subplots()
    ax.plot([0, 1], [0, 1], linestyle="--", color=INK_MUTED, linewidth=1.5, label="tilfeldig gjetting (AUC = 0,5)")
    ax.plot(fpr, tpr, color=COLORS[0], label=f"Titanic-modellen (AUC = {auc:.2f})".replace(".", ","))
    for t in marks:
        tp, fn, fp, tn = confusion_counts(y_true, scores, t)
        r = rates(tp, fn, fp, tn)
        ax.plot(r["fpr"], r["tpr"], "o", color=COLORS[1], markersize=8, markeredgecolor="#fcfcfb", markeredgewidth=1.5)
        ax.annotate(f"terskel {t:.1f}".replace(".", ","), (r["fpr"], r["tpr"]), xytext=(8, -12),
                    textcoords="offset points", fontsize=9, color="#52514e")
    ax.plot(0, 1, marker="*", color=COLORS[2], markersize=14, linestyle="none")
    ax.annotate("drømmehjørnet (0, 1)", (0, 1), xytext=(10, -4), textcoords="offset points", fontsize=9, color="#52514e")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.04)
    ax.set_aspect("equal")
    ax.set_xlabel("FPR = FP / (FP + TN)")
    ax.set_ylabel("TPR = recall = TP / (TP + FN)")
    ax.set_title("ROC-kurven for Titanic-modellen (testdata)")
    ax.legend(loc="lower right", fontsize=9)
    return fig


@app.cell(hide_code=True)
def _(titanic_scores, y_test):
    mo.vstack([
        roc_figure(y_test, titanic_scores),
        mo.md(r"""
    *Figur 4.* Hvert punkt på den blå kurven er én terskel. De oransje punktene er tersklene fra tabellen i del 4. Følg dem fra $0{,}8$ til $0{,}2$: punktet går **opp og til høyre**. Kurven ligger godt over den stiplede diagonalen, så modellen er klart bedre enn myntkast, men langt fra drømmehjørnet. Sammenlign med notatenes Fig. 6b, der AUC er $0{,}81$.
    """),
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 5.2 AUC: arealet under kurven

    **AUC** (*area under the curve*) er arealet under ROC-kurven. Begge aksene går fra $0$ til $1$, så arealet ligger mellom $0$ og $1$:

    - **AUC $=1$:** perfekt modell. Kurven går rett opp til $(0,1)$ og så bortover.
    - **AUC $=0{,}5$:** like god som myntkast (arealet under diagonalen er en halv trekant av et kvadrat, $0{,}5$).
    - **AUC $>0{,}5$:** bedre enn tilfeldig. Det er kravet notatene stiller (s. 12).

    **Hva betyr tallet?** Notatene (s. 12) sier: ROC AUC er **sannsynligheten for at modellen gir et tilfeldig valgt positivt datapunkt en høyere prediksjon enn et tilfeldig valgt negativt datapunkt**.

    **Sammenligning:** Trekk én tilfeldig passasjer som overlevde og én tilfeldig som døde. Spør modellen: «Hvem av disse to har størst sjanse for å overleve?» AUC er hvor ofte modellen svarer riktig på slike par. AUC $=0{,}9$ betyr at modellen rangerer paret riktig i $90\,\%$ av tilfellene.

    Legg merke til hva AUC **ikke** er:

    - Det er **ikke accuracy**. AUC bruker ingen terskel i det hele tatt. Den måler bare om de positive får høyere $\hat y$ enn de negative, altså **rekkefølgen**.
    - Det er **ikke** «$90\,\%$ riktig for enhver terskel». Ved en dårlig valgt terskel kan accuracy være lav selv om AUC er høy.

    Vi kan sjekke tolkningen med kode. Vi sammenligner **alle par** av en overlevende og en som døde, og teller hvor ofte den overlevende fikk høyest $\hat y$:
    """)
    return


@app.cell
def _(titanic_scores, y_test):
    from sklearn.metrics import roc_auc_score, roc_curve

    pos = titanic_scores[y_test == 1]  # ŷ for alle som overlevde
    neg = titanic_scores[y_test == 0]  # ŷ for alle som døde
    higher = pos[:, None] > neg[None, :]  # tabell med ett svar per par (overlevde, døde)
    ties = pos[:, None] == neg[None, :]  # helt like ŷ teller som et halvt riktig svar
    print("antall par:", higher.size)
    print("andel par der den overlevende får høyest ŷ:", (higher.mean() + 0.5 * ties.mean()).round(4))
    print("roc_auc_score fra scikit-learn:            ", round(roc_auc_score(y_test, titanic_scores), 4))

    fpr_list, tpr_list, thresholds = roc_curve(y_test, titanic_scores)  # punktene på ROC-kurven
    print("antall punkter på kurven:", len(fpr_list))
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    De to tallene er like. Arealet under kurven og «andelen par som rangeres riktig» er altså det samme.

    `pos[:, None] > neg[None, :]` sammenligner hver overlevende med hver som døde, og gir en tabell med $57\times89=5073$ sanne/usanne svar. Gjennomsnittet av en tabell med sant/usant er andelen sanne.

    **Fra prosjekt 1:** Der brukte du `roc_curve` og `roc_auc_score` på akkurat denne måten, og forklarte at AUC $=0{,}5$ er tilfeldig og AUC $=1{,}0$ er perfekt.
    """)
    return


@app.cell(hide_code=True)
def _():
    exam_trap(r"""
    «Hva betyr ROC AUC $=0{,}9$?» (eksamen 2024, oppgave 6). Riktig: **90 % sannsynlighet for at modellen rangerer et tilfeldig valgt positivt tilfelle høyere enn et tilfeldig valgt negativt**. Distraktorene er «predikerer riktig klasse i 90 % av tilfellene» (det er accuracy), «90 % nøyaktighet ved terskel 0,5» (også accuracy) og «90 % sannsynlighet for å predikere positive riktig **for enhver terskel**» (AUC sier ingenting om én bestemt terskel).
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 5.3 Precision–recall-kurven

    Notatene sier (s. 12) at vi kan plotte **hvilke som helst** metrikker mot terskelen. En annen vanlig kurve er **precision–recall-kurven** (Fig. 7): for hver terskel tegner vi punktet $(\text{recall},\,\text{precision})$.

    - Lav terskel: høy recall, men lavere precision (mange falske alarmer). Punktet ligger til **høyre** og ofte **lavt**.
    - Høy terskel: lav recall, men høyere precision. Punktet ligger til **venstre** og ofte **høyt**.

    Kurven viser avveiningen fra del 4 direkte: «når den ene øker, minker den andre» (notatene s. 12). Notatene foreslår også (s. 17) at du velger terskel ut fra dette plottet: finn punktet med den balansen bruken krever, og les av terskelen.

    **Tilfeldig gjetting** gir her en **vannrett** linje. Hvis du slår alarm helt tilfeldig, er andelen ekte positive blant alarmene lik andelen positive i dataene. For Titanic-testdataene er det $57/146\approx0{,}39$.
    """)
    return


@app.function(hide_code=True)
def pr_figure(y_true, scores, marks=(0.8, 0.7, 0.5, 0.3, 0.2)):
    """Precision–recall curve with the same thresholds marked as in roc_figure."""
    _, _, rec, prec, _ = curve_points(y_true, scores)
    share = float(np.mean(y_true))
    fig = Figure(figsize=(5.6, 4.6), layout="constrained")
    ax = fig.subplots()
    ax.axhline(share, linestyle="--", color=INK_MUTED, linewidth=1.5,
               label=f"tilfeldig gjetting (andel positive = {share:.2f})".replace(".", ","))
    ax.plot(rec, prec, color=COLORS[0], label="Titanic-modellen")
    for t in marks:
        tp, fn, fp, tn = confusion_counts(y_true, scores, t)
        r = rates(tp, fn, fp, tn)
        ax.plot(r["tpr"], r["precision"], "o", color=COLORS[1], markersize=8, markeredgecolor="#fcfcfb", markeredgewidth=1.5)
        ax.annotate(f"terskel {t:.1f}".replace(".", ","), (r["tpr"], r["precision"]), xytext=(6, 6),
                    textcoords="offset points", fontsize=9, color="#52514e")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("recall = TP / (TP + FN)")
    ax.set_ylabel("precision = TP / (TP + FP)")
    ax.set_title("Precision–recall-kurven for Titanic-modellen")
    ax.legend(loc="lower left", fontsize=9)
    return fig


@app.cell(hide_code=True)
def _(titanic_scores, y_test):
    mo.vstack([
        pr_figure(y_test, titanic_scores),
        mo.md(r"""
    *Figur 5.* Samme modell og samme terskler som i figur 4, men nå med recall langs $x$-aksen og precision langs $y$-aksen. Går du fra terskel $0{,}8$ til $0{,}2$, flytter punktet seg til **høyre** (recall opp) og stort sett **nedover** (precision ned). Kurven er hakkete helt til venstre, fordi der er det bare noen få passasjerer over terskelen, og én ekstra feil endrer precision mye.
    """),
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 5.4 Eksamen 2024, oppgave 5, løst for hånd

    Dette er den største regneoppgaven om temaet. Oppgaven gir to forvirringsmatriser for **samme modell** med to terskler:

    | Terskel $0{,}3$ | Predikert positiv | Predikert negativ |
    |---|---|---|
    | **Label positiv** | $40$ | $10$ |
    | **Label negativ** | $30$ | $20$ |

    | Terskel $0{,}7$ | Predikert positiv | Predikert negativ |
    |---|---|---|
    | **Label positiv** | $25$ | $25$ |
    | **Label negativ** | $10$ | $40$ |

    og denne ROC-kurven med fem punkter (gjenskapt fra eksamensoppgaven):
    """)
    return


@app.function(hide_code=True)
def e24q5_figure(solved=False):
    """The ROC figure from exam 2024, question 5 (points read off the exam PDF).
    With solved=True the two thresholds and the direction of lower thresholds are marked."""
    pts = [(0.1, 0.4), (0.2, 0.5), (0.3, 0.6), (0.6, 0.8), (0.8, 0.9)]
    markers = ["*", "s", "o", "^", "P"]
    fig = Figure(figsize=(5.6, 5.2), layout="constrained")
    ax = fig.subplots()
    ax.plot([0, 1], [0, 1], linestyle="--", color=INK_MUTED, linewidth=1.5)
    xs = [0.0] + [p[0] for p in pts] + [1.0]
    ys = [0.0] + [p[1] for p in pts] + [1.0]
    ax.plot(xs, ys, color=COLORS[0])
    for i, ((x, y), m) in enumerate(zip(pts, markers)):
        ax.plot(x, y, marker=m, color=COLORS[i + 1], markersize=17 if m == "*" else 12, linestyle="none",
                markeredgecolor="#fcfcfb", markeredgewidth=1, label=f"Punkt {i + 1}")
        ax.annotate(str(i + 1), (x, y), xytext=(-15, 5), textcoords="offset points", fontsize=11, color="#0b0b0b")
    if solved:
        ax.annotate("terskel 0,3\n(FPR, TPR) = (0,6; 0,8)", (0.6, 0.8), xytext=(0.52, 0.48), fontsize=9,
                    color="#0b0b0b", arrowprops={"arrowstyle": "->", "color": "#52514e"})
        ax.annotate("terskel 0,7\n(FPR, TPR) = (0,2; 0,5)", (0.2, 0.5), xytext=(0.3, 0.2), fontsize=9,
                    color="#0b0b0b", arrowprops={"arrowstyle": "->", "color": "#52514e"})
        ax.annotate("", xy=(0.75, 0.97), xytext=(0.15, 0.62),
                    arrowprops={"arrowstyle": "->", "color": COLORS[7], "linewidth": 1.5})
        ax.text(0.33, 0.86, "lavere terskel", rotation=24, fontsize=9, color="#52514e")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_xlabel("FPR")
    ax.set_ylabel("TPR")
    ax.set_title("Eksamen 2024, oppgave 5" + (": løsning" if solved else ""))
    ax.legend(loc="upper left", fontsize=9, frameon=True)
    return fig


@app.cell(hide_code=True)
def _():
    mo.vstack([
        e24q5_figure(),
        mo.md(r"""
    *Figur 6.* ROC-kurven fra eksamen 2024, oppgave 5. Punktene ligger i $(0{,}1;\,0{,}4)$, $(0{,}2;\,0{,}5)$, $(0{,}3;\,0{,}6)$, $(0{,}6;\,0{,}8)$ og $(0{,}8;\,0{,}9)$. Spørsmålene er: hvilket punkt hører til terskel $0{,}3$ og $0{,}7$, og hva svarer punkt 5 til?
    """),
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    **Steg 1: Finn $P$ og $N$.** I begge matrisene er det $40+10=50$ positive (første rad) og $30+20=50$ negative (andre rad).

    **Steg 2: Terskel $0{,}3$.** $TP=40$, $FN=10$, $FP=30$, $TN=20$.

    $$\text{TPR}=\frac{40}{40+10}=0{,}8,\qquad \text{FPR}=\frac{30}{30+20}=0{,}6 .$$

    Punktet er $(\text{FPR},\,\text{TPR})=(0{,}6;\,0{,}8)$: **punkt 4**.

    **Steg 3: Terskel $0{,}7$.** $TP=25$, $FN=25$, $FP=10$, $TN=40$.

    $$\text{TPR}=\frac{25}{25+25}=0{,}5,\qquad \text{FPR}=\frac{10}{10+40}=0{,}2 .$$

    Punktet er $(0{,}2;\,0{,}5)$: **punkt 2**.

    **Steg 4: Sjekk at det gir mening.** Terskel $0{,}3$ er lavere enn $0{,}7$, så punktet skal ligge lenger **opp og til høyre**. Punkt 4 ligger opp og til høyre for punkt 2. Det stemmer.

    **Steg 5: Hva er punkt 5?** Punkt 5 i $(0{,}8;\,0{,}9)$ ligger enda lenger opp og til høyre enn punkt 4 (terskel $0{,}3$). Det betyr enda flere positive prediksjoner, altså en terskel **lavere enn $0{,}3$**. Punkt 5 er **den laveste terskelen av alle punktene 1–5**. Vi vet ikke det nøyaktige tallet, men **rekkefølgen** langs kurven forteller oss nok.

    **Hvorfor de andre svarene om punkt 5 er feil:**

    - «Klassifiseringsterskel på 0,3»: nei, det er punkt 4.
    - «Den høyeste terskelen»: motsatt. Høyest terskel er punkt 1, nærmest $(0,0)$.
    - «Gir høy presisjon»: nei. Med FPR $0{,}8$ får $40$ av $50$ negative falsk alarm, mens $45$ av $50$ positive blir funnet. Da er precision $\frac{45}{45+40}\approx0{,}53$, den laveste av alle punktene.
    - «Det nest beste valget»: det finnes ikke noe «beste» punkt uten å vite hva feilene koster.
    - «Ikke mulig å si»: jo, plasseringen langs kurven gir rekkefølgen av tersklene.

    **Ekstra (ikke spurt om, men god trening):**

    | | Terskel $0{,}3$ (punkt 4) | Terskel $0{,}7$ (punkt 2) |
    |---|---|---|
    | Precision | $40/70\approx0{,}571$ | $25/35\approx0{,}714$ |
    | Accuracy | $60/100=0{,}60$ | $65/100=0{,}65$ |
    | Spesifisitet | $20/50=0{,}4$ | $40/50=0{,}8$ |

    Lavere terskel: høyere recall, lavere precision. Akkurat som i del 4.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.vstack([
        e24q5_figure(solved=True),
        mo.md(r"""
    *Figur 7.* Løsningen: terskel $0{,}3$ er punkt 4, terskel $0{,}7$ er punkt 2. Den røde pilen viser retningen der terskelen **synker**. Punkt 5 ligger lengst ut langs pilen og har derfor den laveste terskelen.
    """),
    ])
    return


@app.cell(hide_code=True)
def _():
    exam_trap(r"""
    **Lav terskel = oppe til høyre i ROC.** Mange tenker «lav terskel = lavt i figuren». Men lav terskel betyr at **flere** får «positiv», og da øker både TPR og FPR. Husk endepunktene: terskel $0$ gir $(1,\,1)$, terskel $1$ gir $(0,\,0)$.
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
            "(1, 1), oppe til høyre": r"Alle får «positiv». Da er alle positive funnet (TPR $=1$) og alle negative har fått falsk alarm (FPR $=1$).",
            "(0, 0), nede til venstre": r"Det er terskel $1$, der nesten ingen får «positiv».",
            "(0, 1), oppe til venstre": r"Det er drømmehjørnet for en perfekt modell, ikke et bestemt terskelvalg.",
            "(1, 0), nede til høyre": r"Der finner modellen ingen positive, men gir alarm til alle negative. Det er verre enn myntkast, og ingen terskel gir det for en fornuftig modell.",
        },
        correct="(1, 1), oppe til høyre",
    )
    quiz_5_2 = mc_quiz(
        {
            "Modellen rangerer positive og negative ikke bedre enn myntkast": r"AUC $=0{,}5$ betyr at et tilfeldig positivt punkt får høyere $\hat y$ enn et tilfeldig negativt bare halvparten av gangene. Kurven følger diagonalen.",
            "Modellen har 50 % accuracy": r"AUC er ikke accuracy. AUC bruker ingen terskel, bare rekkefølgen av $\hat y$.",
            "Modellen finner halvparten av de positive": r"Det er recall $=0{,}5$ ved én bestemt terskel. AUC oppsummerer **alle** terskler.",
            "Modellen er perfekt halvparten av tiden": r"Det betyr ingenting presist. Les definisjonen: sannsynligheten for at et tilfeldig positivt punkt rangeres over et tilfeldig negativt.",
        },
        correct="Modellen rangerer positive og negative ikke bedre enn myntkast",
    )
    quiz_5_3 = mc_quiz(
        {
            "AUC er uendret": r"AUC er arealet under **hele** kurven, som allerede inneholder alle terskler. Å velge en annen terskel er bare å velge et annet punkt på den samme kurven.",
            "AUC øker, fordi recall øker": r"Recall øker, men FPR øker også. Du flytter deg bare langs den samme kurven.",
            "AUC synker, fordi precision synker": r"AUC bruker ikke precision, og kurven er den samme uansett hvilket punkt du velger.",
            "Det kommer an på hvor mange positive det er": r"Kurven avhenger av modellens $\hat y$ og dataene, ikke av terskelen du velger. Samme modell og samme data gir samme AUC.",
        },
        correct="AUC er uendret",
    )
    return quiz_5_1, quiz_5_2, quiz_5_3


@app.cell(hide_code=True)
def _(quiz_5_1):
    quiz_block(r"**Spørsmål 5.1.** Hvor i ROC-rommet havner terskel $0$ (alle får «positiv»)?", quiz_5_1)
    return


@app.cell(hide_code=True)
def _(quiz_5_2):
    quiz_block(r"**Spørsmål 5.2.** En modell har ROC AUC $=0{,}5$. Hva betyr det?", quiz_5_2)
    return


@app.cell(hide_code=True)
def _(quiz_5_3):
    quiz_block(r"**Spørsmål 5.3.** Du endrer terskelen fra $0{,}5$ til $0{,}3$ for den samme modellen på de samme testdataene. Hva skjer med ROC AUC?", quiz_5_3)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 6. Laboratoriet: terskel, ROC, precision–recall og ubalanse

    Nå samler vi alt i én figur du kan styre selv. Vi bytter til et datasett der vi kan bestemme **hvor sjelden** den positive klassen er: en tenkt **screening** for en sykdom.

    - Hver person har to målinger (for eksempel to blodprøveverdier). Syke har i snitt høyere verdier, men gruppene overlapper.
    - **Andel positive** bestemmer hvor stor del av befolkningen som er syk.
    - For hver andel trener vi en logistisk regresjon på $4000$ personer med **den** andelen syke, og tester den på $4000$ nye personer med samme andel. Slik er det i virkeligheten også: er sykdommen sjelden, er den sjelden i treningsdataene.

    Terskel-slideren flytter punktet på ROC-kurven og precision–recall-kurven, og oppdaterer forvirringsmatrisen og alle metrikkene.
    """)
    return


@app.cell(hide_code=True)
def _():
    screening = screening_runs()  # én trent modell per andel positive, regnet ut én gang
    return (screening,)


@app.cell(hide_code=True)
def _():
    lab_threshold = mo.ui.slider(0.01, 0.99, step=0.01, value=0.5, label="**Terskel**", show_value=True)
    lab_share = mo.ui.slider(steps=[1, 2, 5, 10, 20, 30, 50], value=50, label="**Andel positive (syke), %**", show_value=True)
    return lab_share, lab_threshold


@app.function(hide_code=True)
def lab_figure(y_true, scores, threshold):
    """ROC curve, precision–recall curve and confusion matrix for one threshold."""
    fpr, tpr, rec, prec, auc = curve_points(y_true, scores)
    tp, fn, fp, tn = confusion_counts(y_true, scores, threshold)
    r = rates(tp, fn, fp, tn)
    share = float(np.mean(y_true))
    label = f"terskel {threshold:.2f}".replace(".", ",")
    fig = Figure(figsize=(11, 3.9), layout="constrained")
    ax_roc, ax_pr, ax_cm = fig.subplots(1, 3, width_ratios=[1, 1, 1.05])

    ax_roc.plot([0, 1], [0, 1], linestyle="--", color=INK_MUTED, linewidth=1.5, label="tilfeldig")
    ax_roc.plot(fpr, tpr, color=COLORS[0], label="modellen")
    ax_roc.plot(r["fpr"], r["tpr"], "o", color=COLORS[1], markersize=11, markeredgecolor="#fcfcfb",
                markeredgewidth=2, label=label)
    ax_roc.set_xlim(0, 1)
    ax_roc.set_ylim(0, 1.02)
    ax_roc.set_xlabel("FPR")
    ax_roc.set_ylabel("TPR (recall)")
    ax_roc.set_title(f"ROC-kurven (AUC = {auc:.3f})".replace(".", ","))
    ax_roc.legend(loc="lower right", fontsize=9)

    ax_pr.axhline(share, linestyle="--", color=INK_MUTED, linewidth=1.5, label="tilfeldig")
    ax_pr.plot(rec, prec, color=COLORS[0], label="modellen")
    if tp + fp > 0:
        ax_pr.plot(r["tpr"], r["precision"], "o", color=COLORS[1], markersize=11, markeredgecolor="#fcfcfb",
                   markeredgewidth=2, label=label)
    ax_pr.set_xlim(0, 1)
    ax_pr.set_ylim(0, 1.05)
    ax_pr.set_xlabel("recall")
    ax_pr.set_ylabel("precision")
    ax_pr.set_title("Precision–recall-kurven")
    ax_pr.legend(loc="lower left", fontsize=9)

    draw_confusion(ax_cm, tp, fn, fp, tn, f"Forvirringsmatrise, {label}")
    return fig


@app.cell(hide_code=True)
def _(lab_share, lab_threshold, screening):
    _y, _s = screening[lab_share.value]
    _t = lab_threshold.value
    _tp, _fn, _fp, _tn = confusion_counts(_y, _s, _t)
    _r = rates(_tp, _fn, _fp, _tn)
    _auc = curve_points(_y, _s)[4]
    _base = float(np.mean(_y == 0))
    _table = mo.md(rf"""
    | Metrikk | Verdi |
    |---|---|
    | Accuracy | **{pct(_r['accuracy'])}** |
    | Accuracy for «alltid frisk» | {pct(_base)} |
    | Recall (TPR) | **{pct(_r['tpr'])}** ({_tp} av {_tp + _fn} syke funnet) |
    | Precision | {pct(_r['precision'])} |
    | FPR | {pct(_r['fpr'])} |
    | Spesifisitet (TNR) | {pct(_r['tnr'])} |
    | F1 | {tex(_r['f1'], 3) if _r['f1'] == _r['f1'] else 'udefinert'} |
    | ROC AUC | {tex(_auc, 3)} |
    """)
    if _tp + _fp == 0:
        _verdict = mo.callout(mo.md(
            f"**Modellen sier aldri «syk».** Accuracy er {pct(_r['accuracy'])}, nøyaktig det samme som å alltid si «frisk», og recall er 0. "
            "Precision er udefinert, fordi det ikke finnes noen alarmer å regne andel av."), kind="danger")
    elif _r["tpr"] < 0.3 and _r["accuracy"] >= 0.95:
        _verdict = mo.callout(mo.md(
            f"**Høy accuracy, nesten ubrukelig modell.** Accuracy er {pct(_r['accuracy'])}, omtrent som å alltid si «frisk» ({pct(_base)}). "
            f"Men modellen finner bare **{_tp} av {_tp + _fn}** syke. Og ROC AUC er fortsatt {tex(_auc, 2)}: rangeringen er god, men terskelen passer ikke."), kind="danger")
    elif _r["precision"] < 0.2:
        _verdict = mo.callout(mo.md(
            f"**Mange falske alarmer.** Modellen finner {_tp} av {_tp + _fn} syke, men bare {pct(_r['precision'])} av alarmene er ekte. "
            "Du har kjøpt høy recall med lav precision."), kind="warn")
    else:
        _verdict = mo.callout(mo.md(
            f"Modellen finner {_tp} av {_tp + _fn} syke (recall {pct(_r['tpr'])}), og {pct(_r['precision'])} av alarmene er ekte (precision)."), kind="info")
    mo.vstack([
        mo.hstack([mo.vstack([lab_threshold, lab_share, _verdict], gap=1), _table], justify="start", gap=2, widths=[1.2, 1]),
        lab_figure(_y, _s, _t),
        mo.md(r"""
    *Figur 8.* Venstre: ROC-kurven, med terskelen som et oransje punkt. Midten: precision–recall-kurven med det samme punktet. Den stiplede linjen er tilfeldig gjetting, som her ligger på **andelen syke**. Høyre: forvirringsmatrisen for terskelen. Alle tre bygger på de samme $4000$ testpersonene.
    """),
    ])
    return


@app.cell(hide_code=True)
def _(screening):
    def _summary(share, t):
        _r = rates(*confusion_counts(*screening[share], t))
        return _r, curve_points(*screening[share])[4]

    _r50, _auc50 = _summary(50, 0.5)
    _r50lo, _ = _summary(50, 0.1)
    _r1, _auc1 = _summary(1, 0.5)
    _r1lo, _ = _summary(1, 0.05)
    _base1 = float(np.mean(screening[1][0] == 0))
    mo.vstack([
        mo.md(r"""
    **Prøv dette:**

    1. Andel positive $50\,\%$, terskel $0{,}5$. Dra terskelen **ned** mot $0{,}1$. Hvor går punktet i ROC? Hva skjer med recall og precision?
    2. Dra terskelen **opp** mot $0{,}9$. Hva skjer nå?
    3. Hva skjer med ROC AUC når du **bare** flytter terskelen?
    4. Sett terskelen tilbake til $0{,}5$. Senk andelen positive steg for steg til $1\,\%$. Følg accuracy og recall.
    5. Ved $1\,\%$: sammenlign accuracy med «alltid frisk». Se på ROC AUC. Er modellen god?
    6. Fortsatt ved $1\,\%$: senk terskelen til omtrent $0{,}05$. Hva skjer med recall, precision og accuracy?
    """),
        mo.accordion({"Hva du bør se": mo.md(rf"""
    1. Punktet går **opp og til høyre** i ROC, og **til høyre og ned** i precision–recall-kurven. Ved terskel $0{{,}}1$ er recall {pct(_r50lo['tpr'])} (mot {pct(_r50['tpr'])} ved $0{{,}}5$), men precision faller til {pct(_r50lo['precision'])}.
    2. Motsatt: punktet går ned mot $(0,0)$. Få falske alarmer, men mange syke blir oversett.
    3. **Ingenting.** Kurven og AUC er de samme. Du velger bare et annet punkt på den samme kurven. Terskelen forbedrer ikke modellen (del 4.2).
    4. Accuracy **stiger** (fra {pct(_r50['accuracy'])} til {pct(_r1['accuracy'])}), mens recall **faller** (fra {pct(_r50['tpr'])} til {pct(_r1['tpr'])}). Modellen ser bedre ut og blir dårligere på det den skal gjøre.
    5. Accuracy er {pct(_r1['accuracy'])}, omtrent det samme som «alltid frisk» ({pct(_base1)}). ROC AUC er {tex(_auc1, 2)}, minst like høy som ved $50\,\%$ ({tex(_auc50, 2)}). Rangeringen er god, men nesten alle syke får $\hat y$ under $0{{,}}5$. Dette er **akkurat** situasjonen i jobbintervjuet i notatene (del 7.1).
    6. Recall hopper til {pct(_r1lo['tpr'])}, men precision faller til {pct(_r1lo['precision'])}, og accuracy faller til {pct(_r1lo['accuracy'])}. Når sykdommen er sjelden, blir de fleste alarmene falske selv med en god modell. Om det er akseptabelt, avhenger av hva en oversett syk koster (del 3.4).
    """)}),
    ])
    return


@app.cell(hide_code=True)
def _():
    quiz_6_1 = mc_quiz(
        {
            "Accuracy omtrent 99 % og recall omtrent 10 %": r"Modellen sier «frisk» om nesten alle. Det gir like høy accuracy som å alltid si «frisk», men den finner nesten ingen syke.",
            "Accuracy omtrent 85 % og recall omtrent 85 %": r"Det er det du ser ved $50\,\%$ syke. Senk andelen til $1\,\%$ og se igjen.",
            "Accuracy omtrent 99 % og recall omtrent 99 %": r"Det hadde vært en nesten perfekt modell. Se på forvirringsmatrisen: hvor mange av de syke havner i FN-cellen?",
            "ROC AUC faller til omtrent 0,5": r"AUC holder seg rundt $0{,}95$. Rangeringen er fortsatt god; det er recall ved terskel $0{,}5$ som kollapser.",
        },
        correct="Accuracy omtrent 99 % og recall omtrent 10 %",
    )
    return (quiz_6_1,)


@app.cell(hide_code=True)
def _(quiz_6_1):
    quiz_block(r"**Spørsmål 6.1.** Bruk laboratoriet: andel positive $1\,\%$ og terskel $0{,}5$. Hva ser du?", quiz_6_1)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 7. Ubalanserte data

    ### 7.1 Jobbintervjuet: 99 % accuracy, men finner ingen syke

    Notatene (s. 17) forteller om en masterstudent på jobbintervju som får dette spørsmålet:

    > «Vi har et datasett fra det norske helsevesenet, og skal lage en modell som klassifiserer friske og syke personer. Modellen vår får en treffsikkerhet (accuracy) på 99 %, men den klarer nesten ikke å identifisere syke personer. Hva har skjedd?»

    **Svaret:** dataene er **ubalanserte** (*imbalanced*). Det er mye færre syke enn friske. Den syke klassen er **underrepresentert**, den friske **overrepresentert**. Da blir modellen **belønnet** for å si «frisk» om nesten alle: hver gang den gjør det, har den rett $99\,\%$ av gangene.

    **Sammenligning:** En lege i en by der nesten ingen er syke, har lært at «det er nesten alltid ingenting». Legen sender alle hjem og har rett $99$ av $100$ ganger. Men den ene syke blir også sendt hjem.

    **Prior probability shift.** Notatene kaller dette *prior probability shift*. «Prior» betyr **før**: hvor vanlig en klasse er **før** vi har sett på personen. Med Bayes' teorem (notatbok 05) kan modellens svar skrives som

    $$
    p(C_k\mid\mathbf x)=\frac{p(C_k)\;p(\mathbf x\mid C_k)}{p(\mathbf x)} ,
    $$

    der $p(C_k)$ er **prioren** (hvor vanlig klasse $k$ er), og $p(\mathbf x\mid C_k)$ er hvor godt målingene $\mathbf x$ passer med klassen. Når $p(\text{syk})=0{,}01$, må målingene være svært tydelige for å vippe svaret over $0{,}5$. Prediksjonen blir **dominert av prioren**, ikke av opplysningene om personen.

    **Hva svikter, og hva ser fint ut?** (notatene s. 17)

    - **Ser fint ut:** accuracy er høy. **ROC AUC er også høy**, fordi AUC bare måler rekkefølgen: de syke får fortsatt høyere $\hat y$ enn de friske, bare ikke over $0{,}5$.
    - **Svikter:** **recall** for den sjeldne klassen er «oppsiktsvekkende lav». Da blir også F1, som krever både precision og recall, lav.

    Lærdommen: **se alltid på flere metrikker**, og spesielt på recall for den sjeldne klassen. Du så det selv i laboratoriet.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 7.2 Tre verktøy mot ubalanse

    Notatene (s. 17–18) gir tre tiltak:

    | Verktøy | Hva endres? | Ulempe |
    |---|---|---|
    | **1. Endre terskelen** | Bare hvordan vi leser $\hat y$. Enklest. | Forbedrer ikke modellen; flere falske alarmer. |
    | **2. Resampling** | **Dataene** modellen trenes på | Undersampling: få data, kan undertilpasse. Oversampling: duplikater, kan overtilpasse. |
    | **3. Vektet tapsfunksjon** | **Tapet** modellen minimerer | Du må velge vektene. |

    Terskelen har du allerede prøvd (laboratoriet, oppgave 6). Nå tar vi de to andre.

    ### 7.3 Resampling: undersampling og oversampling

    Målet er et **balansert** datasett: like mange fra hver klasse.

    - **Undersampling:** trekk like mange datapunkter fra den **store** klassen som det finnes i den lille. Resten kastes. Du får like mange av hver, men **få data totalt**. Det kan gi **undertilpasning** (*underfit*): modellen har for lite å lære av.
    - **Oversampling:** **kopier** datapunkter fra den **lille** klassen til den er like stor som den store. Du får like mange av hver, men **mange duplikater**. Det kan gi **overtilpasning** (*overfit*): modellen pugger akkurat de få punktene som går igjen.
    - De to kan **kombineres**: undersample den store litt og oversample den lille litt.

    **Sammenligning med eksamenslesing:** Du har $1800$ øvingsoppgaver i emne A og $200$ i emne B.

    - Undersampling: du kaster $1600$ av A-oppgavene og øver på $200+200$. Balansert, men du har øvd lite.
    - Oversampling: du kopierer B-oppgavene til du har $1800$, altså de **samme** $200$ oppgavene ni ganger hver. Du lærer svarene utenat, men ikke emnet.

    **Regneeksempel (eksamen 2024, oppgave 8).** $2000$ datapunkter, $90\,\%$ i klasse A, resten i B.

    1. Antall i hver klasse: $A=0{,}9\cdot2000=1800$ og $B=2000-1800=200$.
    2. **Undersampling:** behold like mange A som det finnes B: **$200$** av A. Nytt datasett: $200+200=400$ punkter.
    3. **Oversampling:** B må opp til $1800$. Legg til $1800-200=$ **$1600$** kopier av B. Nytt datasett: $1800+1800=3600$ punkter.

    **Viktig:** resample bare **treningsdataene**. Testdataene skal ligne virkeligheten, ellers måler du noe annet enn det modellen vil møte (samme tankegang som datalekkasje i notatbok 01).
    """)
    return


@app.function(hide_code=True)
def resampling_figure():
    """Class counts for exam 2024 Q8: original, undersampled and oversampled (copies hatched)."""
    fig = Figure(figsize=(8.6, 4.0), layout="constrained")
    ax = fig.subplots()
    groups = ["Original", "Undersampling", "Oversampling"]
    a_counts = [1800, 200, 1800]
    b_orig = [200, 200, 200]
    b_copies = [0, 0, 1600]
    x = np.arange(3)
    width = 0.36
    ax.bar(x - width / 2 - 0.01, a_counts, width, color=COLORS[0], label="klasse A")
    ax.bar(x + width / 2 + 0.01, b_orig, width, color=COLORS[1], label="klasse B (originale)")
    ax.bar(x + width / 2 + 0.01, b_copies, width, bottom=b_orig, color=COLORS[1], alpha=0.35,
           hatch="///", edgecolor=COLORS[1], linewidth=0, label="klasse B (kopier)")
    for i in range(3):
        ax.text(x[i] - width / 2 - 0.01, a_counts[i] + 30, f"{a_counts[i]}", ha="center", fontsize=10, color="#0b0b0b")
        b_total = b_orig[i] + b_copies[i]
        b_text = f"{b_total}\n({b_orig[i]} + {b_copies[i]} kopier)" if b_copies[i] else f"{b_total}"
        ax.text(x[i] + width / 2 + 0.01, b_total + 30, b_text, ha="center", fontsize=9 if b_copies[i] else 10, color="#0b0b0b")
    ax.set_xticks(x, [f"{g}\n({a + b + c} punkter)" for g, a, b, c in zip(groups, a_counts, b_orig, b_copies)])
    ax.set_ylabel("antall datapunkter")
    ax.set_ylim(0, 2250)
    ax.set_title("Eksamen 2024, oppgave 8: 2000 punkter, 90 % i klasse A")
    ax.legend(loc="upper center", fontsize=9)
    return fig


@app.cell(hide_code=True)
def _():
    mo.vstack([
        resampling_figure(),
        mo.md(r"""
    *Figur 9.* Venstre: originaldataene, $1800$ A og $200$ B. Midten: undersampling beholder $200$ A, så det blir bare $400$ punkter igjen. Høyre: oversampling legger til $1600$ **kopier** av B (skravert). Begge gir balanse, men på hver sin måte: få data eller mange duplikater.
    """),
    ])
    return


@app.cell(hide_code=True)
def _():
    exam_trap(r"""
    **Oversampling ved duplisering** (eksamen 2025, oppgave 2.3): det mest sannsynlige utfallet er at klassifikatoren **kan overtilpasse**, fordi identiske eksempler fra minoritetsklassen går igjen. Distraktorene: «endrer den underliggende sannsynlighetsfordelingen til minoritetsklassen» (kopier legger ikke til noe nytt om hvordan klassen ser ut), «reduserer antall eksempler i majoritetsklassen» (det er undersampling) og «blir **mindre** tilbøyelig til å overtilpasse» (motsatt).
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 7.4 Vektet tapsfunksjon: gi den sjeldne klassen en sterkere stemme

    I stedet for å endre **dataene** kan vi endre **tapet**: si til modellen at feil på den sjeldne klassen skal koste mer. Start med BCE fra notatbok 02 (likn. 42 i notatene):

    $$
    L=-y\ln\hat y-(1-y)\ln(1-\hat y).
    $$

    Se på hva som skjer for hver klasse (notatene s. 17–18):

    - Når $y=1$, blir $(1-y)=0$. Bare **første ledd** $-\ln\hat y$ teller. Vekter vi det leddet, endrer vi tapet for **klasse 1**.
    - Når $y=0$, blir første ledd $0$. Bare **andre ledd** $-\ln(1-\hat y)$ teller. Vekter vi det, endrer vi tapet for **klasse 0**.

    Det gir **vektet BCE** (likn. 43):

    $$
    L=-w_1\,y\ln\hat y-w_0\,(1-y)\ln(1-\hat y),
    $$

    der $w_1$ er vekten for klasse $1$ og $w_0$ vekten for klasse $0$. **$w_1$ står sammen med $y$, $w_0$ sammen med $(1-y)$**, slik du så i notatbok 02. Er $w_0$ mye større enn $w_1$, prioriterer modellen å få klasse $0$ riktig, og omvendt.

    ```python
    loss = -w_1*y*np.log(y_pred) - w_0*(1-y)*np.log(1-y_pred)
    ```

    **Hvordan velger vi vektene? Omvendt proporsjonalt med hvor mange det er i klassen:**

    $$
    w_k\propto\frac{1}{n_k},
    $$

    der $n_k$ er antall datapunkter i klasse $k$. Den **sjeldne** klassen får **stor** vekt. Tenk på det som en avstemning der hver klasse skal ha like mye å si totalt: er det $9$ ganger så mange i klasse A, må hver A-stemme telle $\frac19$ så mye.

    **Regneeksempel (eksamen 2024, oppgave 11).** Klasse A har $9000$ punkter, klasse B har $1000$.

    1. B er den sjeldne klassen. Gi den vekt $w_B=1$.
    2. A er $9$ ganger så stor, så $w_A=\dfrac{1000}{9000}=\dfrac19\approx0{,}11$.
    3. Av alternativene på eksamen er $w_A=0{,}1$, $w_B=1$ det eneste med **riktig retning** (sjelden klasse får størst vekt) og **omtrent riktig forhold**. Det er fasit.

    Bare **forholdet** mellom vektene betyr noe. Ganger du begge med samme tall, blir tapet og gradienten bare skalert, omtrent som å endre læringsraten. scikit-learn sin `class_weight="balanced"` bruker $w_k=\dfrac{n}{2\,n_k}$, som her gir $w_A\approx0{,}56$ og $w_B=5$: samme forhold, $1:9$.

    **Hvorfor virker det?** Tenk deg at modellen ikke vet noe om personene og må gi **samme** $\hat y$ til alle. Hva er det beste tallet? Koden under prøver alle tall fra $0{,}01$ til $0{,}99$ på ti personer der én er syk:
    """)
    return


@app.cell
def _():
    y_small = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 0])  # 1 syk, 9 friske
    w_1, w_0 = 1.0, 1 / 9  # omvendt proporsjonalt med antall i klassen


    def bce(y_pred):  # vanlig BCE (likn. 42), gjennomsnitt over personene
        return np.mean(-y_small * np.log(y_pred) - (1 - y_small) * np.log(1 - y_pred))


    def weighted_bce(y_pred):  # vektet BCE (likn. 43)
        return np.mean(-w_1 * y_small * np.log(y_pred) - w_0 * (1 - y_small) * np.log(1 - y_pred))


    guesses = np.round(np.arange(0.01, 1.0, 0.01), 2)  # samme ŷ for alle ti personene
    best_plain = guesses[np.argmin([bce(np.full(10, g)) for g in guesses])]
    best_weighted = guesses[np.argmin([weighted_bce(np.full(10, g)) for g in guesses])]
    print("beste felles ŷ med vanlig BCE:", best_plain)
    print("beste felles ŷ med vektet BCE:", best_weighted)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    Med vanlig BCE er det beste felles svaret $\hat y=0{,}1$: akkurat **andelen syke**, altså prioren. Under terskelen $0{,}5$ betyr det «frisk» for alle. Med vektet BCE er det beste felles svaret $0{,}5$: nå teller de to klassene **like mye**, og prioren er nøytralisert. Modellen må bruke målingene $\mathbf x$ for å skille, i stedet for å lene seg på at «nesten alle er friske».
    """)
    return


@app.cell(hide_code=True)
def _():
    exam_trap(r"""
    **Vektene går omvendt av frekvensen.** Den sjeldne klassen skal ha **høy** vekt (eksamen 2024, oppgave 11: $w_A=0{,}1$, $w_B=1$, ikke $w_A=1$, $w_B=0{,}1$). Og i koden står **$w_1$ på leddet med `y`** og **$w_0$ på leddet med `(1-y)`** (oppgave 10). Bytter du vektene, forsterker du ubalansen i stedet for å rette den.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### 7.5 Alle tre verktøyene på screeningdataene med 1 % syke

    Nå prøver vi alle tiltakene på det vanskeligste tilfellet fra laboratoriet. Koden viser hvordan undersampling, oversampling og klassevekter ser ut i praksis:
    """)
    return


@app.cell
def _():
    from sklearn.linear_model import LogisticRegression

    Xs_train, ys_train, Xs_test, ys_test = screening_data(0.01)  # samme data som laboratoriet ved 1 %
    rng = np.random.default_rng(0)
    sick = np.flatnonzero(ys_train == 1)  # indeksene til de syke i treningsdataene
    healthy = np.flatnonzero(ys_train == 0)

    # Ingen tiltak
    plain = LogisticRegression().fit(Xs_train, ys_train)

    # Undersampling: trekk like mange friske som det finnes syke (uten tilbakelegging)
    keep = np.concatenate([sick, rng.choice(healthy, size=len(sick), replace=False)])
    under = LogisticRegression().fit(Xs_train[keep], ys_train[keep])

    # Oversampling: kopier tilfeldige syke (med tilbakelegging) til klassene er like store
    copies = rng.choice(sick, size=len(healthy) - len(sick), replace=True)
    idx = np.concatenate([healthy, sick, copies])
    over = LogisticRegression().fit(Xs_train[idx], ys_train[idx])

    # Klassevekter omvendt proporsjonalt med frekvensen
    weighted = LogisticRegression(class_weight="balanced").fit(Xs_train, ys_train)

    print("syke i treningsdata:", len(sick), " friske:", len(healthy))
    print("treningspunkter etter undersampling:", len(keep), " etter oversampling:", len(idx))
    return Xs_test, keep, over, plain, under, weighted, ys_test


@app.cell(hide_code=True)
def _(Xs_test, keep, over, plain, under, weighted, ys_test):
    _cases = [
        ("Ingen tiltak, terskel 0,5", plain, 0.5),
        ("Ingen tiltak, terskel 0,05", plain, 0.05),
        ("Undersampling, terskel 0,5", under, 0.5),
        ("Oversampling, terskel 0,5", over, 0.5),
        ("Klassevekter, terskel 0,5", weighted, 0.5),
    ]
    _rows = []
    for _name, _model, _t in _cases:
        _s = _model.predict_proba(Xs_test)[:, 1]
        _tp, _fn, _fp, _tn = confusion_counts(ys_test, _s, _t)
        _r = rates(_tp, _fn, _fp, _tn)
        _auc = curve_points(ys_test, _s)[4]
        _rows.append(f"| {_name} | {pct(_r['accuracy'])} | {pct(_r['tpr'])} ({_tp} av {_tp + _fn}) | {pct(_r['precision'])} | {tex(_auc, 3)} |")
    mo.md(
        r"""
    | Tiltak | Accuracy | Recall | Precision | ROC AUC |
    |---|---|---|---|---|
    """
        + "\n".join("    " + _row for _row in _rows)
        + rf"""

    **Les tabellen:**

    - **Uten tiltak** er accuracy høy og recall lav: jobbintervju-situasjonen.
    - **Alle tre tiltakene** løfter recall kraftig. Prisen er lavere precision og lavere accuracy. Når bare $1\,\%$ er syke, er de fleste alarmer falske, uansett tiltak.
    - **ROC AUC endrer seg nesten ikke.** Rangeringen var god fra før. Tiltakene flytter først og fremst **hvor grensen går**. I dette enkle eksempelet med logistisk regresjon gjør de tre verktøyene derfor nesten det samme. Med mer fleksible modeller kan forskjellene bli større, og da merkes ulempene: undersampling har bare ${len(keep)}$ treningspunkter igjen her, og oversampling har mange duplikater som kan pugges.
    """
    )
    return


@app.cell(hide_code=True)
def _():
    where_used(r"""
    **Bayes (notatbok 05):** prioren $p(C_k)$ i Bayes' teorem er nøyaktig det som «drar» modellen mot den vanlige klassen. Vektet tap og resampling er to måter å endre den effektive prioren på. **Valg av metrikk** styrer hvilken modell du velger i notatbok 04 (validering) og 06 (trær og ensembler). **Anomalideteksjon** (notatbok 08) bruker det samme språket: en metode som flagger for mye, gir «mange falske positive» (eksamen 2024, oppgave 21).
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
            "Recall for den syke klassen er svært lav": r"Modellen sier «frisk» om nesten alle. Den overser de syke, så FN er stor og recall liten. Accuracy og ROC AUC kan likevel være høye (notatene s. 17).",
            "ROC AUC er svært lav": r"Notatene sier tvert imot at ROC AUC kan være **høy**: rangeringen er god, men terskelen $0{,}5$ passer ikke når prioren er så skjev.",
            "Precision for den friske klassen er svært lav": r"Når modellen sier «frisk», har den nesten alltid rett, fordi nesten alle er friske. Problemet ligger hos den sjeldne klassen.",
            "Modellen har for høy læringsrate": r"For høy læringsrate gir et tap som hopper opp og ned (notatbok 02). Her lærte modellen helt fint, men av skjeve data.",
        },
        correct="Recall for den syke klassen er svært lav",
    )
    calc_7_2 = mo.ui.number(label="Antall A å beholde =")
    calc_7_3 = mo.ui.number(label="Antall B å legge til =")
    calc_7_4 = mo.ui.number(label="w_normal =")
    quiz_7_5 = mc_quiz(
        {
            "Modellen kan overtilpasse fordi de samme punktene går igjen mange ganger": r"Kopier gir ingen ny informasjon. Modellen kan pugge akkurat de få syke den har sett (notatene s. 17).",
            "Modellen kan undertilpasse fordi det blir for lite data": r"Det er risikoen ved **undersampling**, der vi kaster data. Oversampling gir **flere** treningspunkter.",
            "Testdataene blir ubalanserte": r"Vi resampler bare treningsdataene. Testdataene skal ha den ekte fordelingen.",
            "Ingen risiko, fordi klassene nå er balanserte": r"Balanse er målet, men duplikatene har en pris. «Ingen risiko» er nesten aldri riktig på eksamen.",
        },
        correct="Modellen kan overtilpasse fordi de samme punktene går igjen mange ganger",
    )
    quiz_7_6 = mc_quiz(
        {
            "Modellen prioriterer å få datapunktene med y = 0 riktig": r"$w_0$ står på leddet $-(1-y)\ln(1-\hat y)$, som bare er aktivt når $y=0$. Stor $w_0$ gjør feil på klasse $0$ dyre (notatene s. 18).",
            "Modellen prioriterer å få datapunktene med y = 1 riktig": r"Da måtte $w_1$ vært størst. $w_1$ står på leddet med $y$.",
            "Ingenting, vektene påvirker bare læringsraten": r"Å gange **begge** vektene med samme tall virker omtrent som en ny læringsrate. Men her er de **ulike**, og da endres balansen mellom klassene.",
            "Modellen blir bedre på begge klassene": r"Vekting flytter oppmerksomheten fra én klasse til den andre. Det er en avveining, ikke gratis forbedring.",
        },
        correct="Modellen prioriterer å få datapunktene med y = 0 riktig",
    )
    return calc_7_2, calc_7_3, calc_7_4, quiz_7_1, quiz_7_5, quiz_7_6


@app.cell(hide_code=True)
def _(quiz_7_1):
    quiz_block(r"**Spørsmål 7.1.** En modell for en sjelden sykdom har $99\,\%$ accuracy, men sykehuset er misfornøyd. Hva er mest sannsynlig galt?", quiz_7_1)
    return


@app.cell(hide_code=True)
def _(calc_7_2):
    calc_block(
        r"**Spørsmål 7.2.** Et datasett har $5000$ punkter, og $96\,\%$ tilhører klasse A. Du gjør **undersampling** for å få et balansert datasett. Hvor mange punkter fra klasse A kan du beholde?",
        calc_7_2, 200, 0.5,
        r"""
    1. $A=0{,}96\cdot5000=4800$, så $B=5000-4800=200$.
    2. Undersampling: behold like mange A som det finnes B, altså **$200$**.

    Det balanserte datasettet har bare $400$ punkter. Vi kastet $4600$ punkter.
    """,
        hint="Finn først hvor mange som er i den lille klassen B.",
    )
    return


@app.cell(hide_code=True)
def _(calc_7_3):
    calc_block(
        r"**Spørsmål 7.3.** Samme datasett ($5000$ punkter, $96\,\%$ i A). Du gjør heller **oversampling**. Hvor mange punkter må du **legge til** i klasse B?",
        calc_7_3, 4600, 0.5,
        r"""
    1. $A=4800$ og $B=200$.
    2. B skal opp til $4800$. Legg til $4800-200=$ **$4600$** kopier.

    Det balanserte datasettet har $9600$ punkter, men $4600$ av dem er kopier av de samme $200$ punktene. I snitt går hvert B-punkt igjen $24$ ganger.
    """,
        hint="B skal bli like stor som A. Hvor mye mangler?",
    )
    return


@app.cell(hide_code=True)
def _(calc_7_4):
    calc_block(
        r"**Spørsmål 7.4.** Et datasett har $800$ normale transaksjoner og $200$ svindeltransaksjoner. Du bruker vektet BCE og gir svindelklassen vekt $w_{\text{svindel}}=1$. Hvilken vekt bør den normale klassen få, hvis vektene skal være omvendt proporsjonale med antall?",
        calc_7_4, 0.25, 0.005,
        r"""
    Vektene er omvendt proporsjonale med antall, så

    $$\frac{w_{\text{normal}}}{w_{\text{svindel}}}=\frac{n_{\text{svindel}}}{n_{\text{normal}}}=\frac{200}{800}=0{,}25 .$$

    Med $w_{\text{svindel}}=1$ blir $w_{\text{normal}}=0{,}25$. Sjekk: $800\cdot0{,}25=200$ og $200\cdot1=200$. Begge klassene har like mye å si totalt.
    """,
        hint="Den store klassen skal ha den lille vekten. Hvor mange ganger større er den?",
    )
    return


@app.cell(hide_code=True)
def _(quiz_7_5):
    quiz_block(r"**Spørsmål 7.5.** Du har $50$ syke og $5000$ friske, og bruker **random oversampling** (kopierer syke) til klassene er like store. Hva er den største risikoen?", quiz_7_5)
    return


@app.cell(hide_code=True)
def _(quiz_7_6):
    quiz_block(r"**Spørsmål 7.6.** I vektet BCE, $L=-w_1\,y\ln\hat y-w_0\,(1-y)\ln(1-\hat y)$, setter du $w_0$ **mye større** enn $w_1$. Hva skjer?", quiz_7_6)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Eksamenstrening

    Her er **alle** eksamensspørsmålene om dette temaet fra 2024 og 2025, med de ekte svaralternativene, og noen nye i samme stil. Svar som på eksamen: les alle alternativene før du velger, og se etter ord som «alltid», «enhver» og «kun».

    **Strategitips** (Emnekart §17): I 2025 ga riktig svar $+2{,}5$ og feil svar $-0{,}83$. Blind gjetting lønner seg da ikke i snitt, men kan du stryke ett alternativ med sikkerhet, lønner det seg å svare. Oppgave 5 fra 2024 var «velg ett eller flere»: der må du krysse av for **alle** riktige.

    **E1–E2** gjelder eksamen 2024, oppgave 5. En maskinlæringsmodell gir følgende confusion matrix for klassifiseringsterskel $0{,}3$:

    | | Predikert positiv | Predikert negativ |
    |---|---|---|
    | **Label positiv** | $40$ | $10$ |
    | **Label negativ** | $30$ | $20$ |

    og følgende confusion matrix for klassifiseringsterskel $0{,}7$:

    | | Predikert positiv | Predikert negativ |
    |---|---|---|
    | **Label positiv** | $25$ | $25$ |
    | **Label negativ** | $10$ | $40$ |

    Se på ROC-kurven under.
    """)
    return


@app.cell(hide_code=True)
def _():
    e24q5_figure()
    return


@app.cell(hide_code=True)
def _():
    exam_1_options = {
        "Punkt 3 tilsvarer klassifiseringsterskel på 0.7": r"Punkt 3 er $(0{,}3;\,0{,}6)$. Terskel $0{,}7$ gir $\text{FPR}=10/50=0{,}2$ og $\text{TPR}=25/50=0{,}5$, altså punkt 2.",
        "Punkt 4 tilsvarer klassifiseringsterskel på 0.3": r"$\text{TPR}=40/50=0{,}8$ og $\text{FPR}=30/50=0{,}6$.",
        "Punkt 5 tilsvarer klassifiseringsterskel på 0.3": r"Punkt 5 er $(0{,}8;\,0{,}9)$. Terskel $0{,}3$ gir FPR $0{,}6$, ikke $0{,}8$. Sjekk at du deler FP på **raden** $FP+TN=50$.",
        "Punkt 2 tilsvarer klassifiseringsterskel på 0.7": r"$\text{TPR}=25/50=0{,}5$ og $\text{FPR}=10/50=0{,}2$.",
        "Punkt 4 tilsvarer klassifiseringsterskel på 0.7": r"Terskel $0{,}7$ er den **høyeste** av de to. Den må ligge lenger ned til venstre enn terskel $0{,}3$, ikke oppe til høyre.",
        "Punkt 5 tilsvarer klassifiseringsterskel på 0.7": r"Punkt 5 er lengst opp til høyre, altså den **laveste** terskelen. $0{,}7$ er en høy terskel og gir $(0{,}2;\,0{,}5)$.",
        "Punkt 1 tilsvarer klassifiseringsterskel på 0.3": r"Punkt 1 er nærmest $(0,0)$, altså den høyeste terskelen av punktene. Terskel $0{,}3$ gir $(0{,}6;\,0{,}8)$.",
    }
    exam_1_correct = {"Punkt 4 tilsvarer klassifiseringsterskel på 0.3", "Punkt 2 tilsvarer klassifiseringsterskel på 0.7"}
    exam_1 = multi_quiz(exam_1_options)
    exam_2_options = {
        "Den laveste klassifiseringsterskelen av alle punktene 1-5.": r"Punkt 5 ligger lengst opp til høyre. Flest positive prediksjoner betyr lavest terskel.",
        "En klassifiseringsterskel som gir høy presisjon.": r"Med FPR $0{,}8$ og TPR $0{,}9$ (50 positive og 50 negative) er $TP=45$ og $FP=40$, så precision er $45/85\approx0{,}53$, den laveste av punktene. Lav terskel gir mange falske alarmer.",
        "Det nest beste valget av klassifiseringsterskel.": r"Det finnes ikke noe «beste» punkt uten å vite hva feilene koster. ROC-kurven alene rangerer ikke punktene slik.",
        "Den høyeste klassifiseringsterskelen av alle punktene 1-5.": r"Motsatt. Høy terskel gir få positive prediksjoner og ligger nær $(0,0)$. Det er punkt 1.",
        "Klassifiseringsterskel på 0.3.": r"Terskel $0{,}3$ er punkt 4, $(0{,}6;\,0{,}8)$. Punkt 5 ligger enda lenger ut, så terskelen er **lavere** enn $0{,}3$.",
        "Det er ikke mulig å si uten å vite klassifiseringsterskelen.": r"Vi vet ikke det nøyaktige tallet, men **rekkefølgen** langs kurven forteller oss at punkt 5 har den laveste terskelen.",
    }
    exam_2_correct = {"Den laveste klassifiseringsterskelen av alle punktene 1-5."}
    exam_2 = multi_quiz(exam_2_options)
    return (
        exam_1,
        exam_1_correct,
        exam_1_options,
        exam_2,
        exam_2_correct,
        exam_2_options,
    )


@app.cell(hide_code=True)
def _(exam_1, exam_1_correct, exam_1_options):
    multi_block(
        r"**E1.** *(Eksamen 2024, oppgave 5a)* Hvilke utsagn er riktige?",
        exam_1, exam_1_options, exam_1_correct,
        r"""
    Begge matrisene har $P=50$ positive og $N=50$ negative.

    - Terskel $0{,}3$: $\text{TPR}=\frac{40}{50}=0{,}8$, $\text{FPR}=\frac{30}{50}=0{,}6$, punkt **4**.
    - Terskel $0{,}7$: $\text{TPR}=\frac{25}{50}=0{,}5$, $\text{FPR}=\frac{10}{50}=0{,}2$, punkt **2**.

    Kontroll: den lavere terskelen ($0{,}3$) ligger lenger opp til høyre. Hele utregningen står i del 5.4.
    """,
    )
    return


@app.cell(hide_code=True)
def _(exam_2, exam_2_correct, exam_2_options):
    multi_block(
        r"**E2.** *(Eksamen 2024, oppgave 5b)* Se igjen på ROC-kurven over. Hva svarer punkt 5 til?",
        exam_2, exam_2_options, exam_2_correct,
        r"""
    Lavere terskel gir flere positive prediksjoner, og punktet flytter seg opp og til høyre. Punkt 5, $(0{,}8;\,0{,}9)$, ligger lenger ut enn punkt 4 (terskel $0{,}3$), så terskelen er lavere enn $0{,}3$, og den laveste av alle fem punktene.
    """,
    )
    return


@app.cell(hide_code=True)
def _():
    exam_3 = mc_quiz(
        {
            "Modellen predikerer riktig klasse i 90% av tilfellene.": r"Det er **accuracy**, og den avhenger av terskelen. AUC bruker ingen terskel.",
            "Modellen har en 90% sannsynlighet for å korrekt predikere positive tilfeller for enhver klassifiseringsterskel.": r"«For enhver terskel» er feil. Ved terskel nær $1$ finner modellen nesten ingen positive, uansett AUC.",
            "Det er en 90% sannsynlighet for at modellen rangerer et tilfeldig valgt positivt tilfelle høyere enn et tilfeldig valgt negativt tilfelle.": r"Dette er definisjonen i notatene (s. 12). Du så den i kode i del 5.2: andelen riktige par er lik arealet under ROC-kurven.",
            "Modellen har 90% nøyaktighet ved terskelen 0.5.": r"Nøyaktighet (accuracy) ved én terskel er ikke det samme som arealet under hele kurven.",
        },
        correct="Det er en 90% sannsynlighet for at modellen rangerer et tilfeldig valgt positivt tilfelle høyere enn et tilfeldig valgt negativt tilfelle.",
    )
    exam_4 = mc_quiz(
        {
            "Treffsikkerhet / accuracy": r"Sykdommen er svært sjelden. En modell som sier «frisk» om alle, får nesten $100\,\%$ accuracy og finner ingen syke.",
            "Recall = TP/(TP+FN)": r"Falske negative er alvorlige, og FN står i nevneren til recall. Høy recall betyr at nesten alle syke blir funnet.",
            "Presisjon / precision = TP/(TP+FP)": r"Precision straffer falske **positive**. Her er det de falske **negative** som er alvorlige.",
        },
        correct="Recall = TP/(TP+FN)",
    )
    exam_5 = mc_quiz(
        {
            "Fordelingen mellom friske og syke pasienter i treningsdataene er ubalansert.": r"Høy treffsikkerhet, men ubrukelig: klassisk ubalanse. Modellen lærte at «nesten alle er friske» (prior probability shift, notatene s. 17).",
            "Modellen har for lav læringsrate, og uten bruk av valideringsdata har du ikke forsikret deg om at valg av hyperparametre er passende.": r"For lav læringsrate gir en modell som ikke har lært ferdig. Det forklarer ikke **høy** treffsikkerhet kombinert med en ubrukelig modell.",
            "Modellen har overtilpasset på pasienter fra det aktuelle sykehuset, og uten valideringsdata klarte du ikke å fange opp overtilpasningen.": r"Overtilpasning kan skje, men spørsmålet peker på at du ikke studerte **fordelingen** i treningsdataene, og at modellen har høy treffsikkerhet. Det passer med ubalanse.",
            "Du brukte cross entropy som tapsfunksjon, som kun bør brukes til lineær modellering.": r"Kryss-entropi er nettopp tapet for klassifisering (logistisk regresjon, nevrale nett). «Kun» er et faresignal.",
        },
        correct="Fordelingen mellom friske og syke pasienter i treningsdataene er ubalansert.",
    )
    exam_6 = mc_quiz(
        {
            "Spesifisitet / Specificity = TN/(TN+FP)": r"Spesifisitet har FP i nevneren, men deler også på det enorme antallet TN. Nesten alle meldinger er harmløse, så spesifisiteten blir høy selv om de fleste utrykningene er bortkastet (se politieksempelet i del 3.4).",
            "Recall = TP/(TP+FN)": r"Recall straffer at ekte trusler blir oversett (FN). Her er det de falske alarmene som er dyre.",
            "Presisjon / precision = TP/(TP+FP)": r"Precision svarer på «hvor mange av utrykningene var ekte?». Den straffer falske positive direkte.",
        },
        correct="Presisjon / precision = TP/(TP+FP)",
    )
    return exam_3, exam_4, exam_5, exam_6


@app.cell(hide_code=True)
def _(exam_3):
    quiz_block(r"**E3.** *(Eksamen 2024, oppgave 6)* Hva betyr det hvis en modell har en ROC AUC på $0{,}9$?", exam_3)
    return


@app.cell(hide_code=True)
def _(exam_4):
    quiz_block(r"**E4.** *(Eksamen 2024, oppgave 7a)* Du skal levere en avansert maskinlæringsmodell til et sykehus som vil finne ut hvilke pasienter som lider av en svært sjelden og dødelig sykdom. Det er altså alvorlig om modellen har mange falske negative. Hvilken av disse metrikkene er det viktigst at modellen skårer høyt på?", exam_4)
    return


@app.cell(hide_code=True)
def _(exam_5):
    quiz_block(r"**E5.** *(Eksamen 2024, oppgave 7b)* Det viser seg at den kompliserte maskinlæringsmodellen du laget har høy treffsikkerhet, men etter testing bestemmer sykehuset seg likevel for ikke å kjøpe modellen av deg. Du vet selv at du hadde det travelt da du laget modellen, og hverken studerte fordelingen i treningsdataene eller brukte et valideringsdatasett. Hva har sannsynligvis gått galt under modelleringen?", exam_5)
    return


@app.cell(hide_code=True)
def _(exam_6):
    quiz_block(r"**E6.** *(Eksamen 2024, oppgave 7c)* Du gir opp sykehuset som kunde, og velger å heller lage en avansert maskinlæringsmodell til politiet, som vil bruke den til å avgjøre om Twitter/X-meldinger er verdt en ressurskrevende og kostbar utrykning. Det er altså viktig å unngå at modellen har mange falske positive. Hvilken av disse metrikkene er det viktigst at modellen skårer høyt på?", exam_6)
    return


@app.cell(hide_code=True)
def _():
    exam_7 = mc_quiz(
        {
            "200": r"$B=10\,\%\cdot2000=200$. Undersampling: behold like mange A som det finnes B.",
            "100": r"$100$ er halvparten av B. Undersampling beholder like mange A som det finnes B, ikke færre.",
            "400": r"$400$ er størrelsen på hele det balanserte datasettet ($200$ A $+$ $200$ B), ikke antallet A.",
            "1800": r"$1800$ er alle A-punktene. Da har du ikke undersamplet i det hele tatt.",
            "900": r"$900$ er halvparten av A. Det gir fortsatt $900$ mot $200$: ikke balansert.",
        },
        correct="200",
    )
    exam_8 = mc_quiz(
        {
            "200": r"$200$ er antallet B du **har**. Det skal opp til $1800$.",
            "1800": r"$1800$ er hvor mange B du skal **ende** med. Spørsmålet er hvor mange du må **legge til**.",
            "100": r"Det gir bare $300$ B mot $1800$ A.",
            "1600": r"B skal fra $200$ til $1800$: legg til $1800-200=1600$.",
            "400": r"Det gir $600$ B mot $1800$ A: ikke balansert.",
            "2000": r"$2000$ er hele det opprinnelige datasettet. Da får du $2200$ B mot $1800$ A.",
        },
        correct="1600",
    )
    exam_9 = mc_quiz(
        {
            "-w_0*y*np.log(y_pred) - w_1*(1-y)*np.log(1-y_pred)": r"Formen er riktig, men vektene er **byttet**. Leddet med `y` gjelder klasse $1$ og skal ha `w_1`.",
            "-w_0*y_pred*np.log(y) - w_1*(1-y_pred)*np.log(1-y)": r"`y` er inni logaritmen ($\ln 0$ finnes ikke), og vektene er byttet.",
            "-w_1*y_pred*np.log(1-y) - w_0*(1-y_pred)*np.log(y)": r"`y` og `y_pred` har byttet plass, og fasiten havner inni logaritmen.",
            "-w_1*y*np.log(y_pred) - w_0*(1-y)*np.log(1-y_pred)": r"Vanlig BCE med `w_1` på leddet for klasse $1$ (`y`) og `w_0` på leddet for klasse $0$ (`1-y`). Dette er likn. 43.",
        },
        correct="-w_1*y*np.log(y_pred) - w_0*(1-y)*np.log(1-y_pred)",
    )
    exam_10 = mc_quiz(
        {
            "w_A = 0.0001, w_B = 0.009": r"Riktig retning, men forholdet er $0{,}009/0{,}0001=90$. B er bare $9$ ganger sjeldnere, så B ville fått altfor mye å si.",
            "w_A = 1, w_B = 0.1": r"Motsatt vei. Den **vanlige** klassen A får størst vekt, og ubalansen blir enda verre.",
            "w_A = 0.1, w_B = 1": r"Den sjeldne klassen B får størst vekt, og forholdet er omtrent $1000/9000\approx0{,}11$. Vektene går omvendt av frekvensen.",
        },
        correct="w_A = 0.1, w_B = 1",
    )
    exam_11 = mc_quiz(
        {
            "Oversampling endrer den underliggende sannsynlighetsfordelingen til minoritetsklassen": r"Kopier legger ikke til noe nytt om hvordan defekte enheter ser ut. Det er de samme $200$ punktene, bare mange ganger.",
            "Oversampling reduserer antall eksempler i majoritetsklassen": r"Det er **undersampling**. Oversampling legger til eksempler i minoritetsklassen.",
            "Klassifikatoren blir mindre tilbøyelig til å overtilpasse fordi klassene er numerisk balanserte": r"Motsatt. Balanse oppnådd med duplikater **øker** risikoen for overtilpasning.",
            "Klassifikatoren kan overtilpasse fordi identiske eksempler fra minoritetsklassen gjentas i treningsdataene": r"Hver defekt enhet går igjen omtrent $49$ ganger ($9800/200$). Modellen kan pugge akkurat disse (notatene s. 17).",
        },
        correct="Klassifikatoren kan overtilpasse fordi identiske eksempler fra minoritetsklassen gjentas i treningsdataene",
    )
    return exam_10, exam_11, exam_7, exam_8, exam_9


@app.cell(hide_code=True)
def _(exam_7):
    quiz_block(r"**E7.** *(Eksamen 2024, oppgave 8a)* Gitt et datasett bestående av $2000$ datapunkter, der $90\,\%$ tilhører klasse $A$, og resten klasse $B$. Du ønsker å gjøre undersampling for å få et balansert datasett. Hvor mange datapunkter kan du beholde fra klasse $A$?", exam_7)
    return


@app.cell(hide_code=True)
def _(exam_8):
    quiz_block(r"**E8.** *(Eksamen 2024, oppgave 8b)* Du ønsker å heller prøve oversampling. Hvor mange datapunkter må da legges til i klasse $B$?", exam_8)
    return


@app.cell(hide_code=True)
def _(exam_9):
    quiz_block(r"**E9.** *(Eksamen 2024, oppgave 10)* Hvilken av disse representerer en korrekt implementasjon av vektet cross entropy loss? Vekten $w_0$ representerer klassen med target-verdi $y=0$, og $w_1$ representerer vekten for klassen med target-verdi $y=1$.", exam_9)
    return


@app.cell(hide_code=True)
def _(exam_10):
    quiz_block(r"**E10.** *(Eksamen 2024, oppgave 11)* I et klassifiseringsproblem har du to klasser, hvor klasse A har $9000$ datapunkter og klasse B har $1000$ datapunkter. Hvilken kombinasjon av de følgende vektene bør du velge til en vektet versjon av tapsfunksjonen cross entropy loss?", exam_10)
    return


@app.cell(hide_code=True)
def _(exam_11):
    quiz_block(r"**E11.** *(Eksamen 2025, oppgave 2.3)* I et produksjonsdatasett med $10\,000$ enheter er $9\,800$ merket som *normale* og $200$ som *defekte*. Random oversampling brukes ved å duplisere minoritetsklassen til begge klasser har lik størrelse. Hvilket utfall er mest sannsynlig?", exam_11)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    **E12–E15** *(Nye regneoppgaver)* bruker denne forvirringsmatrisen for en modell som skal finne elever som trenger ekstra oppfølging (positiv = trenger oppfølging), testet på $200$ elever:

    | | Predikert positiv | Predikert negativ |
    |---|---|---|
    | **Label positiv** | $42$ | $18$ |
    | **Label negativ** | $14$ | $126$ |
    """)
    return


@app.cell(hide_code=True)
def _():
    exam_12 = mo.ui.number(label="TPR =")
    exam_13 = mo.ui.number(label="FPR =")
    exam_14 = mo.ui.number(label="Precision =")
    exam_15 = mo.ui.number(label="F1 =")
    exam_16 = mo.ui.number(label="w_A =")
    return exam_12, exam_13, exam_14, exam_15, exam_16


@app.cell(hide_code=True)
def _(exam_12):
    calc_block(
        r"**E12.** Regn ut **TPR** (recall).",
        exam_12, 0.7, 0.005,
        r"""
    $TP=42$, $FN=18$ (raden **Label positiv**).

    $$\text{TPR}=\frac{42}{42+18}=\frac{42}{60}=0{,}7 .$$
    """,
        hint="TPR deler på raden Label positiv: TP + FN.",
    )
    return


@app.cell(hide_code=True)
def _(exam_13):
    calc_block(
        r"**E13.** Regn ut **FPR**.",
        exam_13, 0.1, 0.005,
        r"""
    $FP=14$, $TN=126$ (raden **Label negativ**).

    $$\text{FPR}=\frac{14}{14+126}=\frac{14}{140}=0{,}1 .$$

    Modellen plasserer altså punktet $(0{,}1;\,0{,}7)$ i ROC-rommet.
    """,
        hint="FPR deler på raden Label negativ: FP + TN.",
    )
    return


@app.cell(hide_code=True)
def _(exam_14):
    calc_block(
        r"**E14.** Regn ut **precision**.",
        exam_14, 0.75, 0.005,
        r"""
    $TP=42$, $FP=14$ (kolonnen **Predikert positiv**).

    $$\text{Precision}=\frac{42}{42+14}=\frac{42}{56}=0{,}75 .$$
    """,
        hint="Precision deler på kolonnen Predikert positiv: TP + FP.",
    )
    return


@app.cell(hide_code=True)
def _(exam_15):
    calc_block(
        r"**E15.** Regn ut **F1** med tre desimaler.",
        exam_15, 2 * 0.75 * 0.7 / 1.45, 0.003,
        r"""
    $$F_1=\frac{2\cdot0{,}75\cdot0{,}7}{0{,}75+0{,}7}=\frac{1{,}05}{1{,}45}\approx0{,}724 .$$

    Kontroll med kortformelen: $\dfrac{2\cdot42}{2\cdot42+14+18}=\dfrac{84}{116}\approx0{,}724$.

    (Accuracy er $\frac{42+126}{200}=0{,}84$ og spesifisitet $\frac{126}{140}=0{,}9$, hvis du vil øve mer.)
    """,
        hint="Bruk precision fra E14 og recall fra E12 i F1 = 2PR/(P+R).",
    )
    return


@app.cell(hide_code=True)
def _(exam_16):
    calc_block(
        r"**E16.** *(Ny)* Klasse A har $9500$ datapunkter og klasse B har $500$. Du gir den sjeldne klassen vekten $w_B=1$. Hvilken vekt $w_A$ gir vekter som er omvendt proporsjonale med antall? Svar med tre desimaler.",
        exam_16, 500 / 9500, 0.002,
        r"""
    $$w_A=w_B\cdot\frac{n_B}{n_A}=1\cdot\frac{500}{9500}=\frac{1}{19}\approx0{,}053 .$$

    Sjekk: $9500\cdot\frac{1}{19}=500$ og $500\cdot1=500$, så begge klassene har like mye å si totalt.
    """,
        hint="Den store klassen skal ha den lille vekten: w_A = n_B / n_A.",
    )
    return


@app.cell(hide_code=True)
def _():
    exam_17 = mc_quiz(
        {
            "ROC AUC": r"AUC er arealet under hele kurven, som allerede inneholder alle tersklene. En ny terskel er bare et nytt punkt på samme kurve.",
            "Recall": r"Recall endres: lavere terskel gir flere positive prediksjoner og flere TP.",
            "Precision": r"Precision endres som regel: flere eller færre falske alarmer.",
            "Accuracy": r"Accuracy endres, fordi TP, FP, FN og TN alle kan endres.",
        },
        correct="ROC AUC",
    )
    exam_18 = mc_quiz(
        {
            "Se på recall og precision, og prøv lavere terskel, klassevekter eller resampling": r"Høy accuracy og høy AUC med svært lav recall er typisk for ubalanserte data. Rangeringen er god, så en annen terskel eller vektet tap kan gjøre modellen nyttig.",
            "Ingenting, både accuracy og ROC AUC er høye": r"Notatene (s. 17) bruker nettopp dette eksempelet: høy accuracy og høy AUC, men oppsiktsvekkende lav recall. Modellen finner nesten ingen syke.",
            "Tren flere epoker, så stiger recall av seg selv": r"Modellen har lært det dataene belønner: å si «frisk». Flere epoker endrer ikke det.",
            "Bruk accuracy som tapsfunksjon i stedet for BCE": r"Accuracy kan ikke brukes som tap (ikke deriverbar på en nyttig måte), og den belønner jo nettopp å alltid si «frisk».",
        },
        correct="Se på recall og precision, og prøv lavere terskel, klassevekter eller resampling",
    )
    return exam_17, exam_18


@app.cell(hide_code=True)
def _(exam_17):
    quiz_block(r"**E17.** *(Ny)* Du flytter klassifiseringsterskelen for en ferdig trent modell. Hvilken av disse metrikkene, målt på de samme testdataene, endres **ikke**?", exam_17)
    return


@app.cell(hide_code=True)
def _(exam_18):
    quiz_block(r"**E18.** *(Ny)* En modell for en sykdom som rammer $1\,\%$ har accuracy $0{,}99$, ROC AUC $0{,}95$ og recall $0{,}10$ ved terskel $0{,}5$. Hva bør du gjøre?", exam_18)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Det viktigste å huske

    - **Accuracy** $=\frac{TP+TN}{\text{alle}}$ er andel riktige. Den teller alle feil likt og kan lure deg når den ene klassen er sjelden: røykvarsleren som aldri piper har $99{,}8\,\%$. Sammenlign alltid med en **baseline** («alltid den vanligste klassen»).
    - **Forvirringsmatrisen:** TP, FN, FP, TN. Siste ord er hva modellen **sa**, første ord er om den hadde **rett**. Eksamen bruker **rader = sann klasse, kolonner = predikert**, positiv først. scikit-learn og notatenes Fig. 5 har **negativ** først. Les overskriftene.
    - **Metrikker:** recall/TPR/sensitivitet $=\frac{TP}{TP+FN}$, FPR $=\frac{FP}{FP+TN}$, spesifisitet/TNR $=\frac{TN}{TN+FP}=1-\text{FPR}$ (alle deler på en **rad**), precision/PPV $=\frac{TP}{TP+FP}$ (deler på en **kolonne**). $F_1=\frac{2PR}{P+R}$. Accuracy-formelen og F1 står ikke i notatene.
    - **Velg metrikk etter kostnad:** dyre falske negative (sjelden dødelig sykdom) → **recall**. Dyre falske positive (politiutrykning) → **precision**, ikke spesifisitet.
    - **Terskelen** er et valg, ikke en parameter. Lavere terskel: recall opp, precision som regel ned. En ny terskel **forbedrer ikke modellen**, den bytter én feiltype mot en annen.
    - **ROC-kurven:** $(\text{FPR},\text{TPR})$ for alle terskler. Terskel $1$ gir $(0,0)$, terskel $0$ gir $(1,1)$. **Lavere terskel = opp og til høyre.** Diagonalen er tilfeldig gjetting.
    - **ROC AUC** er sannsynligheten for at et tilfeldig positivt punkt får høyere $\hat y$ enn et tilfeldig negativt. $0{,}5$ = myntkast, $1$ = perfekt. **Ikke** accuracy, **ikke** «for enhver terskel», og uendret når du flytter terskelen.
    - **Precision–recall-kurven** viser avveiningen direkte. Tilfeldig gjetting er en vannrett linje i høyden «andel positive».
    - **E24 Q5:** terskel $0{,}3$ → $(0{,}6;\,0{,}8)$ = punkt 4; terskel $0{,}7$ → $(0{,}2;\,0{,}5)$ = punkt 2; punkt 5 = laveste terskel.
    - **Ubalanserte data:** høy accuracy og høy ROC AUC, men **recall for den sjeldne klassen kollapser**. Årsak: **prior probability shift**, prediksjonen domineres av $p(C_k)$.
    - **Tre tiltak:** ny terskel; **undersampling** (behold like mange fra den store klassen som i den lille; få data → underfit) og **oversampling** (kopier den lille; duplikater → overfit); **klassevekter** omvendt proporsjonale med frekvens i **vektet BCE**: $L=-w_1\,y\ln\hat y-w_0\,(1-y)\ln(1-\hat y)$.
    - **Tallene fra eksamen:** $2000$ punkter med $90\,\%$ A → behold $200$ A / legg til $1600$ B. $9000$ A og $1000$ B → $w_A=0{,}1$, $w_B=1$.

    ## Sjekkliste (Emnekart §5)

    Kryss av når du klarer punktet uten å se på eksemplene:

    - [ ] Jeg kan fylle inn en forvirringsmatrise (TP, FN, FP, TN) fra tall, med rader = sann klasse og kolonner = predikert klasse (del 2, figur 1, spørsmål 2.1–2.3, E1).
    - [ ] Jeg kan regne TPR (recall/sensitivitet), FPR, TNR (spesifisitet), precision (PPV) og accuracy fra forvirringsmatrisen (del 3.1–3.3, figur 2, spørsmål 1.1, 3.1–3.3, E12–E15).
    - [ ] Jeg kan plassere to terskler som punkter i ROC-rommet fra forvirringsmatrisene, som i eksamen 2024, oppgave 5 (del 5.4, figur 6–7, E1).
    - [ ] Jeg kan forklare at lavere terskel flytter punktet opp til høyre i ROC, og at diagonalen er tilfeldig gjetting (del 5.1, figur 4, laboratoriet, spørsmål 5.1, E2).
    - [ ] Jeg kan forklare ROC AUC som sannsynligheten for at et tilfeldig positivt punkt får høyere prediksjon enn et tilfeldig negativt (del 5.2, spørsmål 5.2, 5.3, E3, E17).
    - [ ] Jeg kan velge metrikk fra kostnadsprofilen: dyre falske negative → recall, dyre falske positive → precision (del 3.4, spørsmål 3.4, 3.5, E4, E6).
    - [ ] Jeg kan forklare hvorfor $99\,\%$ accuracy kan være ubrukelig ved klasseubalanse, og at recall på minoritetsklassen svikter selv når ROC AUC er høy (del 1, 6, 7.1, figur 8, spørsmål 1.2, 6.1, 7.1, E5, E18).
    - [ ] Jeg kan regne ut under- og oversampling (del 7.3, figur 9, spørsmål 7.2, 7.3, E7, E8).
    - [ ] Jeg kan velge klassevekter omvendt proporsjonalt med frekvens og skrive vektet BCE (del 7.4, spørsmål 7.4, 7.6, E9, E10, E16).
    - [ ] Jeg kan forklare risikoen ved oversampling (duplikater → overtilpasning) og undersampling (få data → undertilpasning) (del 7.3, spørsmål 7.5, E11).
    - [ ] Jeg kan forklare at en ny klassifiseringsterskel ikke forbedrer modellen, men flytter avveiningen mellom precision og recall (del 4, figur 3, spørsmål 4.1, 4.2, E17).

    ## Neste steg

    Gå videre til **`04_regresjon_overtilpasning_bias_varians.py`** (Emnekart §8). Der lærer du hvordan du måler om en modell **generaliserer**: validering, kryssvalidering, overtilpasning og bias–varians. Resampling dukker opp igjen der: oversampling kan overtilpasse, undersampling kan undertilpasse. I **`05_bayes_naiv_bayes_dimensjonsforbannelsen.py`** får du hele Bayes' teorem, og der ser du hvorfor prioren $p(C_k)$ drar modellen mot den vanlige klassen. Forvirringsmatrisen og TPR/FPR kommer igjen i **06** (trær, som i prosjekt 2) og i **08** (anomalideteksjon, «mange falske positive»).
    """)
    return


if __name__ == "__main__":
    app.run()
