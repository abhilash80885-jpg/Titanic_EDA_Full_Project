from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "titanic.csv"
FIG = ROOT / "outputs" / "figures"
TAB = ROOT / "outputs" / "tables"
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)
sns.set_theme(style="whitegrid", palette="deep")

if not DATA.exists():
    raise FileNotFoundError("Dataset missing. Run: python src/download_data.py")

df = pd.read_csv(DATA)
print("\\nFIRST FIVE ROWS\\n", df.head())
print("\\nSHAPE:", df.shape)
print("\\nINFO:")
df.info()
print("\\nNUMERICAL DESCRIPTION\\n", df.describe())
print("\\nALL-COLUMN DESCRIPTION\\n", df.describe(include="all").T)
print("\\nMISSING VALUES\\n", df.isna().sum().sort_values(ascending=False))
print("\\nSURVIVAL COUNTS\\n", df["survived"].value_counts(dropna=False))
print("\\nSEX COUNTS\\n", df["sex"].value_counts(dropna=False))
print("\\nCLASS COUNTS\\n", df["class"].value_counts(dropna=False))

df.describe(include="all").T.to_csv(TAB / "descriptive_statistics.csv")
df.isna().sum().rename("missing_count").to_csv(TAB / "missing_values.csv")
df["survived"].value_counts(dropna=False).rename("count").to_csv(TAB / "survival_counts.csv")
df.groupby(["sex", "class"], observed=False)["survived"].agg(["count", "mean"]).to_csv(TAB / "survival_by_sex_class.csv")

# 1. Missing-value profile
plt.figure(figsize=(11, 5))
missing = df.isna().sum().sort_values(ascending=False)
sns.barplot(x=missing.index, y=missing.values)
plt.xticks(rotation=45, ha="right")
plt.ylabel("Missing values")
plt.title("Missing Values by Column")
plt.tight_layout()
plt.savefig(FIG / "01_missing_values.png", dpi=160)
plt.close()

# 2. Survival distribution
plt.figure(figsize=(6, 4))
sns.countplot(data=df, x="survived")
plt.xticks([0, 1], ["Did not survive", "Survived"])
plt.title("Passenger Survival Counts")
plt.tight_layout()
plt.savefig(FIG / "02_survival_counts.png", dpi=160)
plt.close()

# 3. Age distribution
plt.figure(figsize=(8, 5))
sns.histplot(data=df, x="age", bins=30, kde=True)
plt.title("Age Distribution")
plt.tight_layout()
plt.savefig(FIG / "03_age_histogram.png", dpi=160)
plt.close()

# 4. Fare distribution (limit display range so extreme values do not hide the main shape)
plt.figure(figsize=(8, 5))
sns.histplot(data=df, x="fare", bins=35, kde=True)
plt.title("Fare Distribution")
plt.tight_layout()
plt.savefig(FIG / "04_fare_histogram.png", dpi=160)
plt.close()

# 5. Survival by sex and class
plt.figure(figsize=(8, 5))
sns.barplot(data=df, x="class", y="survived", hue="sex", errorbar=None)
plt.ylabel("Survival proportion")
plt.title("Survival Proportion by Passenger Class and Sex")
plt.tight_layout()
plt.savefig(FIG / "05_survival_by_class_sex.png", dpi=160)
plt.close()

# 6. Age and fare boxplots
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
sns.boxplot(data=df, x="class", y="age", ax=axes[0])
axes[0].set_title("Age by Passenger Class")
sns.boxplot(data=df, x="class", y="fare", ax=axes[1])
axes[1].set_title("Fare by Passenger Class")
plt.tight_layout()
plt.savefig(FIG / "06_boxplots_age_fare.png", dpi=160)
plt.close()

# 7. Scatterplot
plt.figure(figsize=(8, 5))
sns.scatterplot(data=df, x="age", y="fare", hue="survived", alpha=0.65)
plt.title("Age vs Fare, Coloured by Survival")
plt.tight_layout()
plt.savefig(FIG / "07_age_fare_scatter.png", dpi=160)
plt.close()

# 8. Correlation heatmap for numeric columns
numeric = df.select_dtypes(include="number")
plt.figure(figsize=(9, 6))
sns.heatmap(numeric.corr(), annot=True, cmap="coolwarm", center=0, fmt=".2f")
plt.title("Correlation Heatmap (Numeric Features)")
plt.tight_layout()
plt.savefig(FIG / "08_correlation_heatmap.png", dpi=160)
plt.close()

# 9. Pairplot on a small subset to keep rendering fast
pair_cols = [c for c in ["survived", "pclass", "age", "sibsp", "parch", "fare"] if c in df.columns]
pair_data = df[pair_cols].dropna()
if len(pair_data) > 400:
    pair_data = pair_data.sample(400, random_state=42)
g = sns.pairplot(pair_data, corner=True, diag_kind="hist")
g.fig.suptitle("Pairplot of Selected Numeric Features", y=1.02)
g.savefig(FIG / "09_pairplot.png", dpi=150)
plt.close("all")

print(f"\\nAnalysis complete. Charts: {FIG}\\nTables: {TAB}")
