import os

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from pyspark.ml.functions import vector_to_array
from pyspark.sql.functions import col, count, round as spark_round

from ml.feature_engineering import (
    GENRE_COL_PREFIX, MAX_RUNTIME_MINUTES, MIN_RUNTIME_MINUTES, NUMERIC_FEATURES, RATING_THRESHOLD,
)

OUTPUT_DIR = os.path.join("results", "ml_plots")

SURFACE = "#fcfcfb"
INK_PRIMARY = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRID = "#e1e0d9"
BASELINE = "#c3c2b7"
NEUTRAL = "#c3c2b7"

MODEL_COLORS = {
    "LinearRegression": "#2a78d6", "LogisticRegression": "#2a78d6",
    "DecisionTreeRegressor": "#eb6834", "DecisionTreeClassifier": "#eb6834",
    "RandomForestRegressor": "#1baf7a", "RandomForestClassifier": "#1baf7a",
}
TRAIN_COLOR = "#86b6ef"
TEST_COLOR = "#1c5cab"
POSITIVE_COLOR = "#2a78d6"
NEGATIVE_COLOR = "#e34948"
BLUE_RAMP = LinearSegmentedColormap.from_list(
    "blue_seq", ["#f4f8fe", "#cde2fb", "#86b6ef", "#3987e5", "#256abf", "#104281", "#0d366b"]
)

METRIC_LABELS = {
    "rmse": "RMSE (менше - краще)",
    "r2": "R² (більше - краще)",
    "accuracy": "Accuracy",
    "precision_1": "Precision (клас 1)",
    "recall_1": "Recall (клас 1)",
    "f1_1": "F1 (клас 1)",
    "auc_roc": "AUC-ROC",
}


def _apply_style():
    plt.rcParams.update({
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
        "font.size": 10,
        "text.color": INK_PRIMARY,
        "axes.labelcolor": INK_SECONDARY,
        "axes.titlecolor": INK_PRIMARY,
        "axes.titlesize": 11,
        "axes.titleweight": "semibold",
        "axes.titlelocation": "left",
        "axes.edgecolor": BASELINE,
        "axes.linewidth": 1,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 1,
        "grid.linestyle": "-",
        "axes.axisbelow": True,
        "xtick.color": INK_MUTED,
        "ytick.color": INK_MUTED,
        "xtick.labelcolor": INK_SECONDARY,
        "ytick.labelcolor": INK_SECONDARY,
        "legend.frameon": False,
        "legend.labelcolor": INK_SECONDARY,
        "lines.linewidth": 2,
        "lines.solid_capstyle": "round",
    })


def _suptitle(fig, title, subtitle=None):
    fig.suptitle(title, x=0.01, ha="left", fontsize=14, fontweight="semibold", color=INK_PRIMARY)
    if subtitle:
        fig.text(0.01, 0.905, subtitle, ha="left", fontsize=10, color=INK_SECONDARY)


def _save(fig, filename):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    path = os.path.join(OUTPUT_DIR, filename)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {path}")
    return path


def _short_model_name(name):
    return (name.replace("Regressor", "").replace("Classifier", "")
            .replace("Regression", " Regression").replace("Forest", " Forest").replace("Tree", " Tree")
            .strip())



def _collect_regression_predictions(model, data_df, label_col):
    rows = model.transform(data_df).select(label_col, "prediction").collect()
    arr = np.array(rows, dtype=float)
    return arr[:, 0], arr[:, 1]


def _collect_classification_predictions(model, data_df, label_col):
    rows = model.transform(data_df).select(
        col(label_col).cast("double"),
        col("prediction"),
        vector_to_array("probability")[1].alias("p1"),
    ).collect()
    arr = np.array(rows, dtype=float)
    return arr[:, 0], arr[:, 1], arr[:, 2]


def _feature_names(df):
    size = len(df.select("features").first()[0])
    names = [f"feature_{i}" for i in range(size)]
    attrs = df.schema["features"].metadata.get("ml_attr", {}).get("attrs", {})
    for group in attrs.values():
        for attr in group:
            names[attr["idx"]] = attr["name"]

    def pretty(name):
        if name.startswith("scaledNumericFeatures_"):
            idx = int(name.rsplit("_", 1)[1])
            return NUMERIC_FEATURES[idx] if idx < len(NUMERIC_FEATURES) else name
        if name.startswith("titleTypeVec_"):
            return "type: " + name[len("titleTypeVec_"):]
        if name.startswith(GENRE_COL_PREFIX):
            return "genre: " + name[len(GENRE_COL_PREFIX):].replace("_", "-")
        return name

    return [pretty(n) for n in names]



def plot_rating_distribution(train_df, test_df):
    data = train_df.select("averageRating").union(test_df.select("averageRating"))
    rows = (data.groupBy(spark_round("averageRating", 1).alias("r"))
            .agg(count("*").alias("n")).orderBy("r").collect())
    ratings = np.array([r["r"] for r in rows], dtype=float)
    counts = np.array([r["n"] for r in rows], dtype=float)
    total = counts.sum()
    high_share = counts[ratings >= RATING_THRESHOLD].sum() / total

    fig, ax = plt.subplots(figsize=(11, 5))
    colors = np.where(ratings >= RATING_THRESHOLD, POSITIVE_COLOR, NEUTRAL)
    ax.bar(ratings, counts, width=0.08, color=colors, linewidth=0)
    ax.axvline(RATING_THRESHOLD, color=INK_SECONDARY, linewidth=1)
    ymax = counts.max()
    ax.text(RATING_THRESHOLD - 0.1, ymax * 0.97, f"is_high_rated = 0\n{1 - high_share:.1%} тайтлів",
            ha="right", va="top", color=INK_SECONDARY)
    ax.text(RATING_THRESHOLD + 0.1, ymax * 0.97, f"is_high_rated = 1\n{high_share:.1%} тайтлів",
            ha="left", va="top", color=INK_SECONDARY)
    mean = np.average(ratings, weights=counts)
    ax.set_xlabel("averageRating")
    ax.set_ylabel("Кількість тайтлів")
    ax.set_xlim(0.8, 10.2)
    ax.grid(axis="x", visible=False)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
        lambda v, _: f"{v / 1000:.0f}K" if ymax >= 10_000 else f"{v:,.0f}"))
    _suptitle(fig, "Розподіл рейтингу у модельному датасеті",
              f"{int(total):,} тайтлів (≥ 1000 голосів, {MIN_RUNTIME_MINUTES}–{MAX_RUNTIME_MINUTES} хв) · середній рейтинг {mean:.2f} · "
              f"поріг класу «високий рейтинг» = {RATING_THRESHOLD}")
    fig.subplots_adjust(top=0.84)
    return _save(fig, "01_rating_distribution.png")


def _plot_train_test_dots(results_train, results_test, metrics, title, subtitle, filename):
    models = list(results_test.keys())
    fig, axes = plt.subplots(1, len(metrics), figsize=(4.2 * len(metrics), 0.9 * len(models) + 2.2),
                             sharey=True)
    axes = np.atleast_1d(axes)
    y = np.arange(len(models))[::-1]
    for ax, metric in zip(axes, metrics):
        tr = np.array([results_train[m][metric] for m in models])
        te = np.array([results_test[m][metric] for m in models])
        for yi, a, b in zip(y, tr, te):
            ax.plot([a, b], [yi, yi], color=BASELINE, linewidth=2, zorder=1)
        ax.scatter(tr, y, s=70, color=TRAIN_COLOR, edgecolor=SURFACE, linewidth=2, zorder=2, label="train")
        ax.scatter(te, y, s=70, color=TEST_COLOR, edgecolor=SURFACE, linewidth=2, zorder=3, label="test")
        for yi, b in zip(y, te):
            ax.annotate(f"{b:.3f}", (b, yi), xytext=(0, 9), textcoords="offset points",
                        ha="center", fontsize=9, color=INK_PRIMARY)
        lo, hi = min(tr.min(), te.min()), max(tr.max(), te.max())
        pad = max((hi - lo) * 0.35, 0.01)
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_ylim(-0.6, len(models) - 0.4)
        ax.set_title(METRIC_LABELS.get(metric, metric))
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([_short_model_name(m) for m in models])
    axes[0].legend(loc="upper left", bbox_to_anchor=(0, -0.12), ncol=2, handletextpad=0.3)
    _suptitle(fig, title, subtitle)
    fig.subplots_adjust(top=0.72 if len(models) <= 3 else 0.8, wspace=0.12)
    return _save(fig, filename)


def plot_regression_metrics(results_train, results_test):
    return _plot_train_test_dots(
        results_train, results_test, ["rmse", "r2"],
        "Регресія averageRating: якість моделей",
        "Підписано значення на test. Довгий відрізок між точками = перенавчання",
        "02_regression_metrics.png",
    )


def plot_classification_metrics(results_train, results_test):
    return _plot_train_test_dots(
        results_train, results_test, ["accuracy", "precision_1", "recall_1", "f1_1", "auc_roc"],
        f"Класифікація is_high_rated (averageRating ≥ {RATING_THRESHOLD}): якість моделей",
        "Підписано значення на test. Довгий відрізок між точками = перенавчання",
        "03_classification_metrics.png",
    )


def plot_predicted_vs_actual(predictions):
    fig, axes = plt.subplots(1, len(predictions), figsize=(5.2 * len(predictions), 5.4),
                             sharex=True, sharey=True)
    axes = np.atleast_1d(axes)
    hb = None
    for ax, (name, (y_true, y_pred)) in zip(axes, predictions.items()):
        hb = ax.hexbin(y_true, y_pred, gridsize=45, extent=(1, 10, 1, 10), cmap=BLUE_RAMP,
                       bins="log", mincnt=1, linewidths=0)
        ax.plot([1, 10], [1, 10], color=INK_SECONDARY, linewidth=1)
        ax.text(9.8, 9.55, "ідеальний прогноз", rotation=45, ha="right", va="top",
                fontsize=8, color=INK_SECONDARY, rotation_mode="anchor")
        rmse = np.sqrt(np.mean((y_pred - y_true) ** 2))
        r2 = 1 - np.sum((y_true - y_pred) ** 2) / np.sum((y_true - y_true.mean()) ** 2)
        ax.text(1.3, 9.6, f"RMSE {rmse:.3f}\nR² {r2:.3f}", va="top", fontsize=9, color=INK_PRIMARY)
        ax.set_title(_short_model_name(name))
        ax.set_xlim(1, 10)
        ax.set_ylim(1, 10)
        ax.set_aspect("equal")
        ax.set_xlabel("Фактичний рейтинг")
    axes[0].set_ylabel("Передбачений рейтинг")
    cbar = fig.colorbar(hb, ax=axes.tolist(), shrink=0.75, pad=0.02)
    cbar.set_label("Кількість тайтлів (лог. шкала)", color=INK_SECONDARY)
    cbar.outline.set_visible(False)
    _suptitle(fig, "Передбачений vs фактичний рейтинг (test)",
              "Моделі «стискають» прогнози до середнього: низькі рейтинги завищуються, високі - занижуються")
    return _save(fig, "04_predicted_vs_actual.png")


def plot_residuals_by_rating(predictions):
    bins = np.arange(1.0, 10.5, 0.5)
    centers = (bins[:-1] + bins[1:]) / 2
    fig, (ax, ax_n) = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True,
                                   gridspec_kw={"height_ratios": [3, 1], "hspace": 0.12})
    counts = None
    for name, (y_true, y_pred) in predictions.items():
        idx = np.digitize(y_true, bins) - 1
        means = np.array([(y_pred - y_true)[idx == i].mean() if np.any(idx == i) else np.nan
                          for i in range(len(centers))])
        counts = np.array([np.sum(idx == i) for i in range(len(centers))])
        mask = counts >= 20  # не показуємо шумні біни
        color = MODEL_COLORS.get(name, POSITIVE_COLOR)
        ax.plot(centers[mask], means[mask], color=color, marker="o", markersize=6,
                markeredgecolor=SURFACE, markeredgewidth=2, label=_short_model_name(name))
    ax.axhline(0, color=INK_SECONDARY, linewidth=1)
    ax.text(1.1, 0.05, "без зміщення", fontsize=8, color=INK_SECONDARY, va="bottom")
    ax.set_ylabel("Середня помилка, бали\n(+ завищує / − занижує)")
    ax.legend(loc="upper right")
    ax.set_title("Систематична помилка за діапазоном фактичного рейтингу")

    ax_n.bar(centers, counts, width=0.4, color=NEUTRAL, linewidth=0)
    ax_n.set_ylabel("Тайтлів\nу test")
    ax_n.set_xlabel("Фактичний рейтинг (біни по 0.5)")
    ax_n.grid(axis="x", visible=False)
    ax_n.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
        lambda v, _: f"{v / 1000:.0f}K" if counts.max() >= 10_000 else f"{v:,.0f}"))
    _suptitle(fig, "Де моделі помиляються найбільше",
              "Великі помилки - на «хвостах», де мало прикладів; нижня панель показує кількість тайтлів у біні")
    fig.subplots_adjust(top=0.86)
    return _save(fig, "05_residuals_by_rating.png")


def plot_confusion_matrices(cls_predictions):
    fig, axes = plt.subplots(1, len(cls_predictions), figsize=(4.6 * len(cls_predictions), 4.6))
    axes = np.atleast_1d(axes)
    labels = ["< 7.0", "≥ 7.0"]
    for ax, (name, (y_true, y_pred, _)) in zip(axes, cls_predictions.items()):
        cm = np.array([[np.sum((y_true == t) & (y_pred == p)) for p in (0, 1)] for t in (0, 1)])
        norm = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(norm, cmap=BLUE_RAMP, vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ink = "#ffffff" if norm[i, j] > 0.55 else INK_PRIMARY
                ax.text(j, i, f"{norm[i, j]:.1%}\n{cm[i, j]:,}", ha="center", va="center",
                        color=ink, fontsize=11)
        acc = np.trace(cm) / cm.sum()
        ax.set_title(f"{_short_model_name(name)} · accuracy {acc:.3f}")
        ax.set_xticks([0, 1], labels)
        ax.set_yticks([0, 1], labels)
        ax.set_xlabel("Передбачений клас")
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=0)
    axes[0].set_ylabel("Фактичний клас")
    _suptitle(fig, "Матриці помилок (test)",
              "У клітинці: частка від фактичного класу (рядка) та кількість тайтлів")
    fig.subplots_adjust(top=0.78, wspace=0.35)
    return _save(fig, "06_confusion_matrices.png")


def _roc_curve(y_true, scores):
    order = np.argsort(-scores, kind="mergesort")
    y = y_true[order]
    s = scores[order]
    distinct = np.r_[np.where(np.diff(s))[0], len(s) - 1]
    tps = np.cumsum(y)[distinct]
    fps = (1 + distinct) - tps
    tpr = np.r_[0, tps / max(tps[-1], 1)]
    fpr = np.r_[0, fps / max(fps[-1], 1)]
    precision = np.r_[1, tps / (tps + fps)]
    recall = tpr
    return fpr, tpr, precision, recall


def plot_roc_pr_curves(cls_predictions):
    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(12, 5.4))
    base_rate = None
    for name, (y_true, _, p1) in cls_predictions.items():
        fpr, tpr, precision, recall = _roc_curve(y_true, p1)
        roc_auc = np.trapezoid(tpr, fpr) if hasattr(np, "trapezoid") else np.trapz(tpr, fpr)
        ap = np.sum(np.diff(recall) * precision[1:])
        color = MODEL_COLORS.get(name, POSITIVE_COLOR)
        short = _short_model_name(name)
        ax_roc.plot(fpr, tpr, color=color, label=f"{short} · AUC {roc_auc:.3f}")
        ax_pr.plot(recall, precision, color=color, label=f"{short} · AP {ap:.3f}")
        base_rate = y_true.mean()

    ax_roc.plot([0, 1], [0, 1], color=BASELINE, linewidth=1)
    ax_roc.text(0.62, 0.55, "випадкове вгадування", rotation=45, fontsize=8, color=INK_MUTED,
                ha="center", rotation_mode="anchor")
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate")
    ax_roc.set_title("ROC-крива")
    ax_roc.legend(loc="lower right")

    ax_pr.axhline(base_rate, color=BASELINE, linewidth=1)
    ax_pr.text(0.02, base_rate + 0.015, f"частка класу ≥ 7.0 = {base_rate:.1%}",
               fontsize=8, color=INK_MUTED)
    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.set_title("Precision-Recall крива")
    ax_pr.legend(loc="lower left")
    for ax in (ax_roc, ax_pr):
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
    _suptitle(fig, "Наскільки добре класифікатори ранжують тайтли (test)",
              "За ймовірністю класу «високий рейтинг»: що вища крива, то краще")
    fig.subplots_adjust(top=0.8, wspace=0.22)
    return _save(fig, "07_roc_pr_curves.png")


def _barh_top(ax, names, values, top_n, colors=None, fmt="{:.3f}"):
    order = np.argsort(-np.abs(values))[:top_n][::-1]
    vals = values[order]
    labels = [names[i] for i in order]
    y = np.arange(len(order))
    bar_colors = colors[order] if colors is not None else POSITIVE_COLOR
    ax.barh(y, vals, height=0.55, color=bar_colors, linewidth=0)
    ax.set_yticks(y, labels)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    span = np.abs(vals).max()
    for yi, v in zip(y, vals):
        ax.text(v + (0.01 * span if v >= 0 else -0.01 * span), yi, fmt.format(v),
                va="center", ha="left" if v >= 0 else "right", fontsize=8, color=INK_SECONDARY)
    return span


def plot_feature_importance(reg_model, cls_model, feature_names, top_n=15):
    fig, axes = plt.subplots(1, 2, figsize=(13, 0.33 * top_n + 2.4))
    for ax, (title, model) in zip(axes, [("Random Forest · регресія", reg_model),
                                         ("Random Forest · класифікація", cls_model)]):
        imp = model.featureImportances.toArray()
        span = _barh_top(ax, feature_names, imp, top_n)
        ax.set_xlim(0, span * 1.18)
        ax.set_title(title)
        ax.set_xlabel("Feature importance (сума = 1)")
    _suptitle(fig, f"Топ-{top_n} ознак, які найбільше впливають на прогноз",
              "type: - one-hot тип тайтлу; genre: - multi-hot жанри (≥ 500 тайтлів у train); числові ознаки стандартизовані")
    fig.subplots_adjust(top=0.82, wspace=0.55)
    return _save(fig, "08_feature_importance.png")


def plot_linear_coefficients(lin_model, feature_names, top_n=15):
    coefs = lin_model.coefficients.toArray()
    colors = np.where(coefs >= 0, POSITIVE_COLOR, NEGATIVE_COLOR)
    fig, ax = plt.subplots(figsize=(10, 0.33 * top_n + 2.2))
    span = _barh_top(ax, feature_names, coefs, top_n, colors=colors, fmt="{:+.2f}")
    ax.axvline(0, color=INK_SECONDARY, linewidth=1)
    ax.set_xlim(-span * 1.25 if coefs.min() < 0 else 0, span * 1.25 if coefs.max() > 0 else 0)
    ax.set_xlabel("Зміна прогнозованого рейтингу, бали")
    handles = [matplotlib.patches.Patch(color=POSITIVE_COLOR, label="підвищує рейтинг"),
               matplotlib.patches.Patch(color=NEGATIVE_COLOR, label="знижує рейтинг")]
    ax.legend(handles=handles, loc="lower right")
    _suptitle(fig, f"LinearRegression: топ-{top_n} коефіцієнтів за модулем",
              "Числові ознаки - на 1 стандартне відхилення; тип - відносно базової категорії; жанр - наявність vs відсутність")
    fig.subplots_adjust(top=0.84)
    return _save(fig, "09_linear_regression_coefficients.png")


def plot_training_loss(lin_model, log_model):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, (title, model, color) in zip(axes, [
        ("LinearRegression (L-BFGS)", lin_model, MODEL_COLORS["LinearRegression"]),
        ("LogisticRegression", log_model, MODEL_COLORS["LogisticRegression"]),
    ]):
        history = np.array(model.summary.objectiveHistory, dtype=float)
        iters = np.arange(len(history))
        ax.plot(iters, history, color=color, marker="o", markersize=3.5,
                markeredgecolor=SURFACE, markeredgewidth=1)
        ax.annotate(f"{history[-1]:.4f}", (iters[-1], history[-1]), xytext=(0, 8),
                    textcoords="offset points", ha="right", fontsize=9, color=INK_PRIMARY)
        params = f"regParam={model.getRegParam()}, elasticNet={model.getElasticNetParam()}"
        ax.set_title(f"{title}\n{params} · {len(history) - 1} ітерацій")
        ax.set_xlabel("Ітерація оптимізатора")
        ax.set_ylabel("Значення цільової функції")
    _suptitle(fig, "Збіжність навчання найкращих лінійних моделей",
              "objectiveHistory з bestModel.summary: вихід на плато = оптимізатор збігся")
    fig.subplots_adjust(top=0.74, wspace=0.25)
    return _save(fig, "training_loss.png")


def plot_depth_curve(depth_curves):
    titles = {"regression": "DecisionTreeRegressor · RMSE (менше - краще)",
              "classification": "DecisionTreeClassifier · Accuracy (більше - краще)"}
    fig, axes = plt.subplots(1, len(depth_curves), figsize=(12, 4.8))
    axes = np.atleast_1d(axes)
    for ax, (task, curve) in zip(axes, depth_curves.items()):
        depths = np.array(curve["depths"])
        train, test = np.array(curve["train"]), np.array(curve["test"])
        ax.plot(depths, train, color=TRAIN_COLOR, marker="o", markersize=5,
                markeredgecolor=SURFACE, markeredgewidth=1.5, label="train")
        ax.plot(depths, test, color=TEST_COLOR, marker="o", markersize=5,
                markeredgecolor=SURFACE, markeredgewidth=1.5, label="test")
        best = np.argmin(test) if curve["metric"] == "rmse" else np.argmax(test)
        ax.axvline(depths[best], color=BASELINE, linewidth=1, zorder=0)
        ax.annotate(f"найкраще на test: depth={depths[best]}\n{test[best]:.4f}", (depths[best], test[best]),
                    xytext=(6, -26 if curve["metric"] == "accuracy" else 14),
                    textcoords="offset points", fontsize=8, color=INK_SECONDARY)
        ax.set_xticks(depths)
        ax.set_xlabel("maxDepth")
        ax.set_title(titles.get(task, task))
        ax.legend(loc="best")
    _suptitle(fig, "Недонавчання vs перенавчання DecisionTree",
              "Зліва обидві криві погані - недонавчання; праворуч train покращується, а test ні - перенавчання")
    fig.subplots_adjust(top=0.78, wspace=0.25)
    return _save(fig, "depth_curve.png")


def generate_all_plots(train_df, test_df, regression_models, classification_models,
                       regression_results, classification_results,
                       regression_label_col, classification_label_col, depth_curves=None):
    _apply_style()
    print(f"\n=== Генерація графіків у {OUTPUT_DIR} ===")

    plot_rating_distribution(train_df, test_df)
    plot_regression_metrics(regression_results["train"], regression_results["test"])
    plot_classification_metrics(classification_results["train"], classification_results["test"])

    reg_predictions = {
        name: _collect_regression_predictions(model, test_df, regression_label_col)
        for name, model in regression_models.items()
    }
    plot_predicted_vs_actual(reg_predictions)
    plot_residuals_by_rating(reg_predictions)

    cls_predictions = {
        name: _collect_classification_predictions(model, test_df, classification_label_col)
        for name, model in classification_models.items()
    }
    plot_confusion_matrices(cls_predictions)
    plot_roc_pr_curves(cls_predictions)

    feature_names = _feature_names(train_df)
    plot_feature_importance(regression_models["RandomForestRegressor"],
                            classification_models["RandomForestClassifier"], feature_names)
    plot_linear_coefficients(regression_models["LinearRegression"], feature_names)

    plot_training_loss(regression_models["LinearRegression"], classification_models["LogisticRegression"])
    if depth_curves:
        plot_depth_curve(depth_curves)
