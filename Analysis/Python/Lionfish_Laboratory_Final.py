import pandas as pd
from pathlib import Path

DATA_DIR = Path(__file__).parent.parent.parent / "Data"
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm
from statsmodels.stats.multicomp import pairwise_tukeyhsd

# Load and prepare data
lionfish_lab = pd.read_csv(DATA_DIR / 'Lionfish.Lab.csv')
lionfish_lab.columns = lionfish_lab.columns.str.strip()
lionfish_length = lionfish_lab.copy()
lionfish_length['year'] = lionfish_length['year'].astype('category')
lionfish_length['depth'] = lionfish_length['depth'].astype('category')

female = pd.read_csv(DATA_DIR / 'female.data.csv')
female_lab = female.copy()
female_lab.columns = female_lab.columns.str.strip()
print("female labs ", female_lab.columns)
female_lab['stage'] = female_lab['stage'].astype('category')

# --- Standard length by depth ---
fig, ax = plt.subplots(figsize=(6, 4))
sns.barplot(
    data=lionfish_length, x='depth', y='standard', hue='depth',
    estimator='mean', errorbar='se',
    palette='YlGnBu', edgecolor='black', legend=False, ax=ax
)
ax.set_xlabel('Depth (m)', fontsize=14)
ax.set_ylabel('Standard length (cm)', fontsize=14)
ax.tick_params(labelsize=12)
sns.despine(ax=ax)
ax.legend_.remove() if ax.legend_ else None
plt.tight_layout()
plt.show()

lionfish_depth = lionfish_length.groupby('depth')['standard'].mean().reset_index()
print(lionfish_depth)

# --- Standard length by site ---
fig, ax = plt.subplots(figsize=(6, 4))
sns.barplot(
    data=lionfish_length, x='site', y='standard', hue='site',
    estimator='mean', errorbar='se',
    palette='YlGnBu', edgecolor='black', legend=False, ax=ax
)
ax.set_xlabel('Site', fontsize=14)
ax.set_ylabel('Standard length (cm)', fontsize=14)
ax.tick_params(labelsize=12)
sns.despine(ax=ax)
plt.tight_layout()
plt.show()

lionfish_site = lionfish_length.groupby('site')['standard'].mean().reset_index()
print(lionfish_site)

# --- Two-way ANOVA: depth * site on standard length ---
model_depth_site = smf.ols('standard ~ C(depth) * C(site)', data=lionfish_length).fit()
stat, p = stats.shapiro(model_depth_site.resid)
print(f"Shapiro-Wilk: W={stat:.4f}, p={p:.4f}")  # met if p > 0.05
print(anova_lm(model_depth_site, typ=2))

# Results:
# 1.) Depth and site do not impact the length of lionfish
# 2.) Even size class across the entire north shore reef platform
# 3.) Suggests no evidence of ontogenic migration or environmental impact on length

# --- Standard length by sex ---
# Note: original R code references 'sex.lab' which appears to be 'lionfish_length'
fig, ax = plt.subplots(figsize=(6, 4))
sns.barplot(
    data=lionfish_length, x='sex', y='standard', hue='sex',
    estimator='mean', errorbar='se',
    palette='YlGnBu', edgecolor='black', legend=False, ax=ax
)
ax.set_xlabel('Sex', fontsize=14)
ax.set_ylabel('Standard length (cm)', fontsize=14)
ax.tick_params(labelsize=12)
sns.despine(ax=ax)
plt.tight_layout()
plt.show()

lionfish_sex = lionfish_length.groupby('sex')['standard'].mean().reset_index()
print(lionfish_sex)

# --- One-way ANOVA: sex on standard length ---
model_sex = smf.ols('standard ~ C(sex)', data=lionfish_length).fit()
stat, p = stats.shapiro(model_sex.resid)
print(f"Shapiro-Wilk: W={stat:.4f}, p={p:.4f}")
print(anova_lm(model_sex, typ=1))
tukey_sex = pairwise_tukeyhsd(lionfish_length['standard'], lionfish_length['sex'])
print(tukey_sex)

# Results:
# 1.) Males significantly larger than females

# --- Female density by reproductive stage ---
fig, ax = plt.subplots(figsize=(6, 4))
sns.barplot(
    data=female_lab, x='stage', y='density', hue='stage',
    estimator='mean',
    palette='YlGnBu', edgecolor='black', legend=False, ax=ax
)
ax.set_xlabel('Reproductive stage', fontsize=14)
ax.set_ylabel('Female Lionfish Density', fontsize=14)
ax.tick_params(labelsize=12)
sns.despine(ax=ax)
plt.tight_layout()
plt.show()

# --- One-way ANOVA: stage on standard length (female) ---
model_stage = smf.ols('standard ~ C(stage)', data=female_lab).fit()
stat, p = stats.shapiro(model_stage.resid)
print(f"Shapiro-Wilk: W={stat:.4f}, p={p:.4f}")
print(anova_lm(model_stage, typ=1))

# Results:
# 1.) Reproductive stage does not significantly affect size
# 2.) Lionfish rapidly grow to ~20-25 cm then stay at that length through all reproductive cycles

# --- Standard length histogram ---
fig, ax = plt.subplots(figsize=(6, 4))
ax.hist(
    lionfish_length['standard'], bins=range(
        int(lionfish_length['standard'].min()),
        int(lionfish_length['standard'].max()) + 2, 2
    ),
    color='lightblue', edgecolor='darkblue', density=True, alpha=0.5
)
lionfish_length['standard'].plot.density(ax=ax, color='white', alpha=0.2)
ax.set_xlabel('Standard Length (cm)', fontsize=12)
ax.set_ylabel('Lionfish Density', fontsize=12)
sns.despine(ax=ax)
plt.tight_layout()
plt.savefig('length_histogram.eps', format='eps', dpi=600, bbox_inches='tight')
plt.show()


print("Analysis complete.")
