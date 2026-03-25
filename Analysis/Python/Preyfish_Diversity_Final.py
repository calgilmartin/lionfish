import pandas as pd
from pathlib import Path

DATA_DIR = Path(__file__).parent.parent.parent / "Data"
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.stats import entropy
import statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm

# Load and clean data
bzs_preyfish = pd.read_csv(DATA_DIR / 'preyfish_2019_raw.csv')
print(bzs_preyfish.head())

bzs_preyfish_clean = bzs_preyfish[
    (bzs_preyfish['size'] < 20) &
    (bzs_preyfish['density'] > 0) &
    (bzs_preyfish['depth'] != 45) &
    (bzs_preyfish['site'] != 'North Northeast')
].copy()
print(bzs_preyfish_clean.head())

bzs_preyfish_final = bzs_preyfish_clean.copy()
bzs_preyfish_final['year'] = bzs_preyfish_final['year'].astype('category')
bzs_preyfish_final['depth'] = bzs_preyfish_final['depth'].astype('category')
print(bzs_preyfish_final.head())

# Species richness (n_distinct equivalent)
preyfish_richness = (
    bzs_preyfish_final
    .groupby(['year', 'site', 'depth', 'transect'])['species']
    .nunique()
    .reset_index()
    .rename(columns={'species': 'richness'})
)
print(preyfish_richness.head())

# Shannon diversity
def shannon_diversity(x):
    x = x[x > 0]
    p = x / x.sum()
    return entropy(p)  # scipy entropy uses natural log by default

preyfish_diversity = (
    bzs_preyfish_final
    .groupby(['year', 'site', 'depth', 'transect'])['density']
    .apply(shannon_diversity)
    .reset_index()
    .rename(columns={'density': 'diversity'})
)
print(preyfish_diversity.head())

# --- Diversity facet plot ---
g = sns.FacetGrid(preyfish_diversity, row='depth', col='site', height=2.5, aspect=1.2)
g.map_dataframe(
    sns.barplot, x='year', y='diversity',
    estimator='mean', errorbar='se',
    palette='YlGnBu', edgecolor='black', alpha=0.8
)
g.set_axis_labels('', 'Mean Species Diversity (Shannon Index)')
g.set_titles(col_template='{col_name}', row_template='{row_name}')
for ax in g.axes.flat:
    ax.tick_params(axis='x', rotation=45, labelsize=12)
    ax.tick_params(labelsize=12)
plt.tight_layout()
plt.savefig('Diversity.png', dpi=600, bbox_inches='tight')
plt.show()

# --- Richness facet plot ---
g = sns.FacetGrid(preyfish_richness, row='depth', col='site', height=2.5, aspect=1.2)
g.map_dataframe(
    sns.barplot, x='year', y='richness',
    estimator='mean', errorbar='se',
    palette='YlGnBu', edgecolor='black', alpha=0.8
)
g.set_axis_labels('', 'Mean Species Richness')
g.set_titles(col_template='{col_name}', row_template='{row_name}')
for ax in g.axes.flat:
    ax.tick_params(axis='x', rotation=45, labelsize=12)
    ax.tick_params(labelsize=12)
plt.tight_layout()
plt.savefig('Richness.png', dpi=600, bbox_inches='tight')
plt.show()

# --- Mean diversity by depth, colored by year ---
fig, ax = plt.subplots(figsize=(6, 4))
sns.barplot(
    data=preyfish_diversity, x='depth', y='diversity', hue='year',
    estimator='mean', errorbar='se',
    palette='Paired', edgecolor='black', ax=ax
)
ax.set_xlabel('Depth (m)', fontsize=14)
ax.set_ylabel('Mean Species Diversity (Shannon Index)', fontsize=14)
ax.tick_params(labelsize=12)
handles, _ = ax.get_legend_handles_labels()
ax.legend(handles, ['2014', '2019'], title='Survey Year', title_fontsize=14, fontsize=12)
sns.despine(ax=ax)
plt.tight_layout()
plt.savefig('mean_diversity_depth.eps', format='eps', dpi=600, bbox_inches='tight')
plt.show()

diversity_depth_year = preyfish_diversity.groupby('year')['diversity'].mean().reset_index()
print(diversity_depth_year)

# --- Mean diversity by depth only ---
fig, ax = plt.subplots(figsize=(6, 4))
sns.barplot(
    data=preyfish_diversity, x='depth', y='diversity',
    estimator='mean', errorbar='se',
    palette='Blues', edgecolor='black', ax=ax
)
ax.set_xlabel('Depth (m)', fontsize=14)
ax.set_ylabel('Mean Species Diversity (Shannon Index)', fontsize=14)
ax.tick_params(labelsize=12)
sns.despine(ax=ax)
plt.tight_layout()
plt.savefig('mean_diversity.eps', format='eps', dpi=600, bbox_inches='tight')
plt.show()

diversity_depth = preyfish_diversity.groupby('depth')['diversity'].mean().reset_index()
print(diversity_depth)

# --- ANOVA: diversity ~ year * depth ---
model_div = smf.ols('diversity ~ C(year) * C(depth)', data=preyfish_diversity).fit()
stat, p = stats.shapiro(model_div.resid)
print(f"Shapiro-Wilk: W={stat:.4f}, p={p:.4f}")
print(anova_lm(model_div, typ=2))

# --- Mean richness by depth, colored by year ---
fig, ax = plt.subplots(figsize=(6, 4))
sns.barplot(
    data=preyfish_richness, x='depth', y='richness', hue='year',
    estimator='mean', errorbar='se',
    palette='Paired', edgecolor='black', ax=ax
)
ax.set_xlabel('Depth (m)', fontsize=14)
ax.set_ylabel('Mean Species Richness', fontsize=14)
ax.tick_params(labelsize=12)
handles, _ = ax.get_legend_handles_labels()
ax.legend(handles, ['2014', '2019'], title='Survey Year', title_fontsize=14, fontsize=12)
sns.despine(ax=ax)
plt.tight_layout()
plt.savefig('mean_richness_depth.eps', format='eps', dpi=600, bbox_inches='tight')
plt.show()

richness_depth_year = preyfish_richness.groupby('depth')['richness'].mean().reset_index()
print(richness_depth_year)

# --- Mean richness by depth only ---
fig, ax = plt.subplots(figsize=(6, 4))
sns.barplot(
    data=preyfish_richness, x='depth', y='richness',
    estimator='mean', errorbar='se',
    palette='Blues', edgecolor='black', ax=ax
)
ax.set_xlabel('Depth (m)', fontsize=14)
ax.set_ylabel('Mean Species Richness', fontsize=14)
ax.tick_params(labelsize=12)
sns.despine(ax=ax)
plt.tight_layout()
plt.savefig('mean_richness.eps', format='eps', dpi=600, bbox_inches='tight')
plt.show()

richness_depth = preyfish_richness.groupby('depth')['richness'].mean().reset_index()
print(richness_depth)

# --- Mean diversity by year ---
fig, ax = plt.subplots(figsize=(6, 4))
sns.barplot(
    data=preyfish_diversity, x='year', y='diversity',
    estimator='mean', errorbar='se',
    palette='Paired', edgecolor='black', ax=ax
)
ax.set_xlabel('Year', fontsize=12)
ax.set_ylabel('Mean Species Diversity (Shannon Index)', fontsize=12)
sns.despine(ax=ax)
plt.tight_layout()
plt.savefig('mean_diversity_year.eps', format='eps', dpi=600, bbox_inches='tight')
plt.show()

diversity_year = preyfish_diversity.groupby('year')['diversity'].mean().reset_index()
print(diversity_year)

# --- Mean richness by year ---
fig, ax = plt.subplots(figsize=(6, 4))
sns.barplot(
    data=preyfish_richness, x='year', y='richness',
    estimator='mean', errorbar='se',
    palette='Paired', edgecolor='black', ax=ax
)
ax.set_xlabel('Year', fontsize=12)
ax.set_ylabel('Mean Species Richness', fontsize=12)
sns.despine(ax=ax)
plt.tight_layout()
plt.savefig('mean_richness_year.eps', format='eps', dpi=600, bbox_inches='tight')
plt.show()

richness_year = preyfish_richness.groupby('year')['richness'].mean().reset_index()
print(richness_year)

# --- ANOVA: richness ~ year * depth (sqrt transform) ---
preyfish_richness['sqrt_richness'] = np.sqrt(preyfish_richness['richness'])
model_rich = smf.ols('sqrt_richness ~ C(year) * C(depth)', data=preyfish_richness).fit()
stat, p = stats.shapiro(model_rich.resid)
print(f"Shapiro-Wilk: W={stat:.4f}, p={p:.4f}")
print(anova_lm(model_rich, typ=2))

# --- GLM: diversity ~ site * depth * year ---
model_10 = smf.ols('diversity ~ C(site) * C(depth) * C(year)', data=preyfish_diversity).fit()
print(model_10.summary())
