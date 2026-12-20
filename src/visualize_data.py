"""Explore customer churn and create charts and a written report."""

import argparse
from pathlib import Path

import matplotlib

# Use a non-interactive backend so charts can be saved without opening windows.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.ticker import PercentFormatter


def summarize(data, column):
    """Count customers and calculate the share who churned in each group."""
    # groupby() collects rows with the same value. agg() calculates a count
    # and a sum for each group. Our churn flag is 1 for Yes and 0 for No.
    result = data.groupby(column, observed=True, sort=True).agg(
        customers=("churn_flag", "size"),
        churned=("churn_flag", "sum"),
    )
    result["rate"] = 100 * result["churned"] / result["customers"]
    return result.reset_index()


def save_group_chart(summary, column, title, filename, figures):
    """Draw a labeled bar chart using an already calculated summary."""
    fig, ax = plt.subplots(figsize=(9, 5))
    # Seaborn draws the bars. Each bar uses the group's calculated rate.
    sns.barplot(data=summary, x="rate", y=column, color="#187C83",
                errorbar=None, ax=ax)
    ax.set(title=title, xlabel="Customers who churned (%)", ylabel="")
    overall = 100 * summary["churned"].sum() / summary["customers"].sum()
    ax.axvline(overall, color="#B45309", linestyle="--", linewidth=1.5,
               label=f"Overall {overall:.1f}%")
    ax.legend(loc="lower right")
    # Leave space beside each bar for the percentage and sample size.
    ax.set_xlim(0, min(115, max(30, summary["rate"].max() + 28)))
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=100))
    for bar, (_, row) in zip(ax.patches, summary.iterrows()):
        ax.text(bar.get_width() + 0.8, bar.get_y() + bar.get_height() / 2,
                f"{row['rate']:.1f}%  (n={int(row['customers']):,})",
                va="center", fontsize=10)
    ax.set_axisbelow(True)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(figures / filename, dpi=180, bbox_inches="tight")
    plt.close(fig)


def markdown_table(summary, column):
    """Format the same numbers used in the charts as a Markdown table."""
    lines = [f"| {column} | Customers | Churned | Churn rate |",
             "|---|---:|---:|---:|"]
    for _, row in summary.iterrows():
        lines.append(f"| {row[column]} | {int(row['customers']):,} | "
                     f"{int(row['churned']):,} | {row['rate']:.1f}% |")
    return "\n".join(lines)


def main():
    project = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=project / "reports",
                        help="Folder for the report and figures")
    args = parser.parse_args()
    figures = args.output_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    # Read the cleaned table. Keep the original data file unchanged.
    data = pd.read_csv(project / "data" / "telco_churn_cleaned.csv")
    if not data["Churn"].isin(["Yes", "No"]).all():
        raise ValueError("Churn must contain only Yes or No.")
    if data[["tenure", "MonthlyCharges", "Contract", "TechSupport",
             "InternetService"]].isna().any().any():
        raise ValueError("EDA columns contain missing values.")

    # A Boolean comparison becomes 1 for Yes and 0 for No.
    data["churn_flag"] = data["Churn"].eq("Yes").astype(int)
    total = len(data)
    churned = int(data["churn_flag"].sum())
    rate = 100 * churned / total

    # cut() places numeric values into labeled ranges for easier comparison.
    data["Tenure group"] = pd.cut(
        data["tenure"], bins=[-1, 12, 24, 36, 48, 60, 72],
        labels=["0–12", "13–24", "25–36", "37–48", "49–60", "61–72"],
    )
    data["Monthly charge band"] = pd.cut(
        data["MonthlyCharges"], bins=[0, 35, 50, 70, 100, float("inf")],
        labels=["Under 35", "35–under 50", "50–under 70", "70–under 100", "100+"],
        right=False,
    )
    if data[["Tenure group", "Monthly charge band"]].isna().any().any():
        raise ValueError("Some values fall outside the chosen groups.")

    groups = {
        "Contract": summarize(data, "Contract"),
        "Tenure group": summarize(data, "Tenure group"),
        "Monthly charge band": summarize(data, "Monthly charge band"),
        "TechSupport": summarize(data, "TechSupport"),
        "InternetService": summarize(data, "InternetService"),
    }

    # Apply a consistent style to all figures.
    sns.set_theme(style="whitegrid", context="notebook")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.pie([total - churned, churned], colors=["#187C83", "#E58B54"],
           startangle=90, wedgeprops={"width": 0.38, "edgecolor": "white"})
    ax.text(0, 0, f"{rate:.1f}%\nchurn", ha="center", va="center",
            fontsize=16, fontweight="bold")
    ax.legend([f"Stayed: {total - churned:,}", f"Churned: {churned:,}"],
              loc="center left", bbox_to_anchor=(0.95, 0.5), frameon=False)
    ax.set_title("Overall customer churn")
    fig.tight_layout()
    fig.savefig(figures / "overall_churn.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    chart_specs = [
        ("Contract", "Churn by contract type", "churn_by_contract.png"),
        ("Tenure group", "Churn by tenure (months)", "churn_by_tenure.png"),
        ("Monthly charge band", "Churn by monthly charge band", "churn_by_charges.png"),
        ("TechSupport", "Churn by technical support", "churn_by_support.png"),
        ("InternetService", "Churn by internet service", "churn_by_internet.png"),
    ]
    for column, title, filename in chart_specs:
        save_group_chart(groups[column], column, title, filename, figures)

    # Compare charge distributions as well as the grouped churn rates.
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.boxplot(data=data, x="Churn", y="MonthlyCharges", order=["No", "Yes"],
                color="#187C83", ax=ax)
    ax.set(title="Monthly charges by churn status",
           xlabel="Churned", ylabel="Monthly charges")
    fig.tight_layout()
    fig.savefig(figures / "monthly_charges_distribution.png", dpi=180,
                bbox_inches="tight")
    plt.close(fig)

    # Build the report from the calculated values to avoid hand-copied numbers.
    sections = [
        "# Customer churn exploratory analysis",
        f"Overall, **{churned:,} of {total:,} customers ({rate:.1f}%)** "
        f"churned. {total - churned:,} stayed.",
        "![Overall churn](figures/overall_churn.png)",
        "Each rate is the number who churned divided by the number of customers "
        "in that group. Counts are shown alongside percentages.",
    ]
    for column, title, filename in chart_specs:
        sections.extend([f"## {title}", markdown_table(groups[column], column),
                         f"![{title}](figures/{filename})"])
    means = data.groupby("Churn")["MonthlyCharges"].mean()
    sections.extend([
        "## Monthly charge distribution",
        f"Mean monthly charges were {means['No']:.2f} for customers who stayed "
        f"and {means['Yes']:.2f} for customers who churned.",
        "![Monthly charge distribution](figures/monthly_charges_distribution.png)",
        "## Business interpretation and possible actions",
    ])
    for column, action in [
        ("Contract", "Test renewal or longer-contract offers with eligible customers."),
        ("Tenure group", "Consider testing early onboarding check-ins."),
        ("Monthly charge band", "Test clearer bill explanations or suitable plan reviews."),
        ("TechSupport", "Consider testing an offer of support onboarding."),
        ("InternetService", "Investigate service experience within the higher-rate group."),
    ]:
        table = groups[column]
        high = table.loc[table["rate"].idxmax()]
        low = table.loc[table["rate"].idxmin()]
        sections.append(
            f"- **{column}**: {high[column]} had the highest observed rate "
            f"({high['rate']:.1f}%, n={int(high['customers']):,}), compared with "
            f"{low[column]} ({low['rate']:.1f}%, n={int(low['customers']):,}). "
            + action
        )
    sections.extend([
        "## Limitations",
        "These are associations in one dataset. They do not establish that a "
        "contract, tenure, charge, support service or internet type causes churn. "
        "Groups can differ in other ways, and small groups give less stable rates. "
        "The charge bands and tenure groups are descriptive choices. "
        "Validate findings on newer data and use controlled experiments to assess "
        "whether any proposed action improves retention.",
    ])
    (args.output_dir / "eda_summary.md").write_text(
        "\n\n".join(sections) + "\n", encoding="utf-8"
    )
    print(f"Customers: {total:,}; churned: {churned:,}; rate: {rate:.1f}%")
    print(f"Saved {len(chart_specs) + 2} charts to {figures}")
    print(f"Saved summary to {args.output_dir / 'eda_summary.md'}")


if __name__ == "__main__":
    main()
