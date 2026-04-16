"""
Predictive Win-Rate Model
Logistic regression model predicting sales deal outcomes from CRM pipeline data.

Author: Chad Harnish
Built with Claude Code
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report,
    roc_auc_score,
    precision_recall_curve,
    roc_curve,
    confusion_matrix,
)
import matplotlib.pyplot as plt
import seaborn as sns


def generate_synthetic_crm_data(n_deals=2000, seed=42):
    """
    Generate synthetic CRM deal data that mirrors a real B2B sales pipeline.
    Features are designed to reflect factors that typically drive win rates:
    deal size, sales cycle length, number of stakeholder touches, competitor
    presence, and product fit score.
    """
    rng = np.random.default_rng(seed)

    deal_size = rng.lognormal(mean=10, sigma=1.2, size=n_deals)
    sales_cycle_days = rng.normal(loc=60, scale=25, size=n_deals).clip(7, 300)
    stakeholder_touches = rng.poisson(lam=8, size=n_deals).clip(1, 40)
    competitor_count = rng.choice([0, 1, 2, 3, 4], size=n_deals, p=[0.1, 0.25, 0.35, 0.2, 0.1])
    product_fit_score = rng.uniform(0.2, 1.0, size=n_deals)
    has_champion = rng.binomial(1, 0.4, size=n_deals)
    discount_pct = rng.uniform(0, 0.35, size=n_deals)
    region = rng.choice(["Northeast", "Southeast", "Midwest", "West"], size=n_deals)

    # Win probability driven by a combination of features
    log_deal_size = np.log(deal_size)
    z = (
        -1.5
        + 0.3 * ((stakeholder_touches - 8) / 5)
        - 0.4 * ((sales_cycle_days - 60) / 25)
        - 0.5 * competitor_count
        + 1.2 * product_fit_score
        + 0.8 * has_champion
        - 0.6 * discount_pct
        + 0.1 * ((log_deal_size - 10) / 1.2)
        + rng.normal(0, 0.5, size=n_deals)
    )
    win_prob = 1 / (1 + np.exp(-z))
    won = rng.binomial(1, win_prob)

    df = pd.DataFrame({
        "deal_size": np.round(deal_size, 2),
        "sales_cycle_days": np.round(sales_cycle_days).astype(int),
        "stakeholder_touches": stakeholder_touches,
        "competitor_count": competitor_count,
        "product_fit_score": np.round(product_fit_score, 3),
        "has_champion": has_champion,
        "discount_pct": np.round(discount_pct, 3),
        "region": region,
        "won": won,
    })
    return df


def engineer_features(df):
    """
    Transform raw CRM fields into model-ready features.
    Includes derived features that capture business logic.
    """
    features = df.copy()

    # Log-transform deal size to reduce skew
    features["log_deal_size"] = np.log1p(features["deal_size"])

    # Engagement intensity: touches per day of sales cycle
    features["touches_per_day"] = (
        features["stakeholder_touches"] / features["sales_cycle_days"].clip(lower=1)
    )

    # Deal size buckets for interpretability
    features["deal_tier"] = pd.cut(
        features["deal_size"],
        bins=[0, 10000, 50000, 200000, float("inf")],
        labels=["small", "mid", "large", "enterprise"],
    )

    # One-hot encode categoricals
    features = pd.get_dummies(features, columns=["region", "deal_tier"], drop_first=True)

    # Drop raw fields replaced by engineered versions
    features = features.drop(columns=["deal_size"])

    return features


def evaluate_calibration(y_true, y_prob, n_bins=10):
    """
    Assess model calibration: do predicted probabilities match observed win rates?
    Returns a DataFrame comparing predicted vs. actual rates per bin.
    """
    bins = np.linspace(0, 1, n_bins + 1)
    bin_indices = np.digitize(y_prob, bins) - 1
    bin_indices = np.clip(bin_indices, 0, n_bins - 1)

    records = []
    for i in range(n_bins):
        mask = bin_indices == i
        if mask.sum() == 0:
            continue
        records.append({
            "bin_lower": bins[i],
            "bin_upper": bins[i + 1],
            "count": int(mask.sum()),
            "predicted_rate": float(y_prob[mask].mean()),
            "observed_rate": float(y_true[mask].mean()),
        })
    return pd.DataFrame(records)


def plot_results(y_test, y_prob, calibration_df, coef_df):
    """Generate evaluation plots: ROC curve, calibration plot, feature importance."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    # ROC Curve
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc = roc_auc_score(y_test, y_prob)
    axes[0].plot(fpr, tpr, linewidth=2, label=f"AUC = {auc:.3f}")
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.4)
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].set_title("ROC Curve")
    axes[0].legend()

    # Calibration Plot
    axes[1].bar(
        calibration_df["predicted_rate"],
        calibration_df["observed_rate"],
        width=0.06,
        alpha=0.7,
        label="Observed",
    )
    axes[1].plot([0, 1], [0, 1], "k--", alpha=0.4, label="Perfect calibration")
    axes[1].set_xlabel("Predicted Win Rate")
    axes[1].set_ylabel("Observed Win Rate")
    axes[1].set_title("Calibration Plot")
    axes[1].legend()

    # Feature Importance (top 10 by absolute coefficient)
    top = coef_df.head(10)
    colors = ["#2ecc71" if v > 0 else "#e74c3c" for v in top["coefficient"]]
    axes[2].barh(top["feature"], top["coefficient"], color=colors)
    axes[2].set_xlabel("Coefficient (log-odds)")
    axes[2].set_title("Top 10 Feature Importance")
    axes[2].invert_yaxis()

    plt.tight_layout()
    plt.savefig("win_rate_model_results.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("\nPlots saved to win_rate_model_results.png")


def main():
    print("=" * 60)
    print("PREDICTIVE WIN-RATE MODEL")
    print("=" * 60)

    # Generate data
    print("\n[1] Generating synthetic CRM pipeline data...")
    df = generate_synthetic_crm_data(n_deals=2000)
    print(f"    Deals: {len(df)}")
    print(f"    Win rate: {df['won'].mean():.1%}")
    print(f"    Features: {list(df.columns)}")

    # Feature engineering
    print("\n[2] Engineering features...")
    features = engineer_features(df)
    target = "won"
    feature_cols = [c for c in features.columns if c != target]
    print(f"    Model features ({len(feature_cols)}): {feature_cols}")

    X = features[feature_cols].values
    y = features[target].values

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    print(f"\n[3] Train/test split: {len(X_train)} train, {len(X_test)} test")

    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Train model
    print("\n[4] Training logistic regression...")
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train_scaled, y_train)

    # Predictions
    y_prob = model.predict_proba(X_test_scaled)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)

    # Evaluation
    print("\n[5] Model Evaluation")
    print("-" * 40)

    auc = roc_auc_score(y_test, y_prob)
    print(f"    AUC-ROC: {auc:.3f}")
    print(f"\n{classification_report(y_test, y_pred, target_names=['Lost', 'Won'])}")

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    print(f"    Confusion Matrix:")
    print(f"    {cm}")

    # Calibration
    print("\n[6] Calibration Analysis")
    print("-" * 40)
    cal_df = evaluate_calibration(y_test, y_prob)
    print(cal_df.to_string(index=False))

    # Feature importance
    print("\n[7] Feature Importance (by absolute coefficient)")
    print("-" * 40)
    coef_df = pd.DataFrame({
        "feature": feature_cols,
        "coefficient": model.coef_[0],
    })
    coef_df["abs_coef"] = coef_df["coefficient"].abs()
    coef_df = coef_df.sort_values("abs_coef", ascending=False).drop(columns="abs_coef")
    print(coef_df.to_string(index=False))

    # Business insights
    print("\n[8] Business Insights")
    print("-" * 40)
    top_positive = coef_df[coef_df["coefficient"] > 0].head(3)
    top_negative = coef_df[coef_df["coefficient"] < 0].head(3)
    print("    Strongest win drivers:")
    for _, row in top_positive.iterrows():
        print(f"      + {row['feature']}: {row['coefficient']:+.3f}")
    print("    Strongest loss drivers:")
    for _, row in top_negative.iterrows():
        print(f"      - {row['feature']}: {row['coefficient']:+.3f}")

    # Plot
    print("\n[9] Generating plots...")
    coef_df_sorted = coef_df.copy()
    coef_df_sorted["abs_coef"] = coef_df_sorted["coefficient"].abs()
    coef_df_sorted = coef_df_sorted.sort_values("abs_coef", ascending=False).drop(columns="abs_coef")
    plot_results(y_test, y_prob, cal_df, coef_df_sorted)

    print("\nDone.")


if __name__ == "__main__":
    main()
