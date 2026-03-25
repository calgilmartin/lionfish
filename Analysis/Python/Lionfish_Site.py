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
from statsmodels.genmod.families import Gaussian

# Load and prepare data
lion_site_data = pd.read_csv(DATA_DIR / 'lion.site.csv')
lion_site_data['survey'] = lion_site_data['survey'].astype(str)
lion_site_data['survey.depth'] = lion_site_data['survey.depth'].astype(str)

lionfish_clean = lion_site_data[lion_site_data['site'] != 'North Northeast'].copy()
lionfish_thirty_sixty = lionfish_clean[lionfish_clean['survey.depth'] != '20'].copy()
lionfish_sixty = lionfish_thirty_sixty[lionfish_thirty_sixty['survey.depth'] != '30'].copy()

lion_transect = pd.read_csv(DATA_DIR / '2019_lionfish.csv')
lion_transect['survey'] = lion_transect['survey'].astype(str)
lion_transect['depth'] = lion_transect['depth'].astype(str)
lionfish_transect = lion_transect[lion_transect['site'] != 'North Northeast'].copy()

# --- Plot 1: Lionfish per Ha faceted by depth and site ---
g = sns.FacetGrid(lionfish_clean, row='survey.depth', col='site', height=2.5, aspect=1.2)
g.map_dataframe(
    sns.barplot, x='survey', y='per.hec',
    estimator='mean', errorbar='se',
    palette='YlGnBu', edgecolor='black', alpha=0.8
)
g.set_axis_labels('', 'Lionfish per Ha')
g.set_titles(col_template='{col_name}', row_template='{row_name}')
for ax in g.axes.flat:
    ax.tick_params(axis='x', rotation=45, labelsize=12)
    ax.tick_params(labelsize=12)
plt.tight_layout()
plt.savefig('LION_plot1.png', dpi=600, bbox_inches='tight')
plt.show()

# --- Plot 2: Lionfish per Ha by depth, colored by year ---
fig, ax = plt.subplots(figsize=(6, 4))
sns.barplot(
    data=lionfish_clean, x='survey.depth', y='per.hec', hue='survey',
    estimator='mean', errorbar='se',
    palette='Paired', edgecolor='black', ax=ax
)
ax.set_xlabel('Depth (m)', fontsize=14)
ax.set_ylabel('Lionfish per Ha', fontsize=14)
ax.tick_params(labelsize=12)
handles, _ = ax.get_legend_handles_labels()
ax.legend(handles, ['2014', '2019'], title='Survey year', title_fontsize=14, fontsize=12)
sns.despine(ax=ax)
plt.tight_layout()
plt.savefig('LION_plot2.png', dpi=600, bbox_inches='tight')
plt.show()

# Results:
# 1.) Depth significantly impacts lionfish density
# 2.) 20-30m no difference, but difference between 20-60 and 30-60
# 3.) Survey year does not significantly impact lionfish density
# 4.) Interaction between survey year and depth does not impact lionfish density

# --- ANOVA: sqrt(log(per.hec+1)) ~ survey * survey.depth ---
lion_site_data['per_hec_trans'] = np.sqrt(np.log(lion_site_data['per.hec'] + 1))
model_anova = smf.ols(
    'per_hec_trans ~ C(survey) * C(Q("survey.depth"))',
    data=lion_site_data
).fit()
stat, p = stats.shapiro(model_anova.resid)
print(f"Shapiro-Wilk: W={stat:.4f}, p={p:.4f}")
print(anova_lm(model_anova, typ=2))
tukey = pairwise_tukeyhsd(lion_site_data['per_hec_trans'], lion_site_data['survey'])
print(tukey)

# --- Plot 3: Mean density by site, colored by year ---
fig, ax = plt.subplots(figsize=(6, 4))
sns.barplot(
    data=lionfish_clean, x='site', y='per.h', hue='survey',
    estimator='mean', errorbar='se',
    palette='Paired', edgecolor='black', ax=ax
)
ax.set_xlabel('Site', fontsize=14)
ax.set_ylabel('Mean density (#/30 m²)', fontsize=14)
ax.tick_params(labelsize=12)
ax.tick_params(axis='x', rotation=20)
handles, _ = ax.get_legend_handles_labels()
ax.legend(handles, ['2014', '2019'], title='Survey year', title_fontsize=14, fontsize=12)
sns.despine(ax=ax)
plt.tight_layout()
plt.savefig('LION_plot3.png', dpi=600, bbox_inches='tight')
plt.show()

# --- Load final site data ---
lion_site_final = pd.read_csv(DATA_DIR / 'lionfish_site_final.csv')
lion_site_final['survey'] = lion_site_final['survey'].astype(str)
lion_site_final['survey.depth'] = lion_site_final['survey.depth'].astype(str)

# --- Plot 4: Lionfish per Ha by site ---
fig, ax = plt.subplots(figsize=(6, 4))
sns.barplot(
    data=lion_site_final, x='site', y='per.h', hue='survey',
    estimator='mean', errorbar='se',
    palette='Paired', edgecolor='black', ax=ax
)
ax.set_xlabel('Site', fontsize=14)
ax.set_ylabel('Lionfish per Ha', fontsize=14)
ax.tick_params(labelsize=12)
ax.tick_params(axis='x', rotation=20)
handles, _ = ax.get_legend_handles_labels()
ax.legend(handles, ['2014', '2019'], title='Survey year', title_fontsize=14, fontsize=12)
sns.despine(ax=ax)
plt.tight_layout()
plt.savefig('LION_plot.png', dpi=600, bbox_inches='tight')
plt.show()

lion_site_final_agg = lion_site_final.groupby(['site', 'survey'])['per.h'].mean().reset_index()
print(lion_site_final_agg)

# --- ANOVA: transect density with site as error term ---
# R: aov(density ~ survey + Error(site), data=lion.transect)
# Python equivalent using mixed effects model
model_transect = smf.mixedlm(
    'density ~ C(survey)', data=lion_transect, groups=lion_transect['site']
).fit()
print(model_transect.summary())

# --- GLM models ---
site = lionfish_clean.copy()
site['survey'] = site['survey'].astype('category')
site['survey.depth'] = site['survey.depth'].astype('category')

stat, p = stats.shapiro(site['per.h'])
print(f"Shapiro-Wilk per.h: W={stat:.4f}, p={p:.4f}")

model_1 = smf.ols(
    'Q("per.h") ~ C(Q("survey.depth")) * C(survey)',
    data=site
).fit()
print(model_1.summary())

site_60 = site[site['survey.depth'] == '60']
model_2 = smf.ols('Q("per.h") ~ C(survey) * C(site)', data=site).fit()
print(model_2.summary())

model_3 = smf.ols('density ~ C(survey) * C(site)', data=lionfish_transect).fit()
print(model_3.summary())

# --- Lionfish per Ha facet plot (using site data) ---
g = sns.FacetGrid(site, row='survey.depth', col='site', height=2.5, aspect=1.2)
g.map_dataframe(
    sns.barplot, x='survey', y='per.hec',
    estimator='mean', errorbar='se',
    palette='YlGnBu', edgecolor='black'
)
g.set_axis_labels('', 'Lionfish per Ha')
g.set_titles(col_template='{col_name}', row_template='{row_name}')
for ax in g.axes.flat:
    ax.tick_params(axis='x', rotation=45, labelsize=12)
    ax.tick_params(labelsize=12)
plt.tight_layout()
plt.savefig('lionfish_site_year_depth.eps', format='eps', dpi=600, bbox_inches='tight')
plt.show()

# --- Lionfish per Ha by depth ---
fig, ax = plt.subplots(figsize=(6, 4))
sns.barplot(
    data=site, x='survey.depth', y='per.hec', hue='survey',
    estimator='mean', errorbar='se',
    palette='Paired', edgecolor='black', ax=ax
)
ax.set_xlabel('Depth (m)', fontsize=14)
ax.set_ylabel('Lionfish per Ha', fontsize=14)
ax.tick_params(labelsize=12)
handles, _ = ax.get_legend_handles_labels()
ax.legend(handles, ['2014', '2019'], title='Survey Year', title_fontsize=14, fontsize=12)
sns.despine(ax=ax)
plt.tight_layout()
plt.savefig('lionfish_depth_year.eps', format='eps', dpi=600, bbox_inches='tight')
plt.show()

lion_depth = site.groupby('survey.depth')['per.hec'].mean().reset_index()
print(lion_depth)

# --- Lionfish per Ha by site (location) ---
fig, ax = plt.subplots(figsize=(6, 4))
sns.barplot(
    data=site, x='site', y='per.quad', hue='survey',
    estimator='mean', errorbar='se',
    palette='Paired', edgecolor='black', ax=ax
)
ax.set_xlabel('Location', fontsize=14)
ax.set_ylabel('Lionfish per Ha', fontsize=14)
ax.tick_params(labelsize=12)
handles, _ = ax.get_legend_handles_labels()
ax.legend(handles, ['2014', '2019'], title='Survey year', title_fontsize=14, fontsize=12)
sns.despine(ax=ax)
plt.tight_layout()
plt.show()

lion_year = site.groupby(['survey', 'survey.depth'])['per.hec'].mean().reset_index()
print(lion_year)

# --- Lionfish per Ha by site ---
fig, ax = plt.subplots(figsize=(7, 4))
sns.barplot(
    data=site, x='site', y='per.hec', hue='survey',
    estimator='mean', errorbar='se',
    palette='Paired', edgecolor='black', ax=ax
)
ax.set_xlabel('Location', fontsize=14)
ax.set_ylabel('Lionfish per Ha', fontsize=14)
ax.tick_params(labelsize=12)
handles, _ = ax.get_legend_handles_labels()
ax.legend(handles, ['2014', '2019'], title='Survey Year', title_fontsize=14, fontsize=12)
sns.despine(ax=ax)
plt.tight_layout()
plt.savefig('lionfish_site_year.eps', format='eps', dpi=600, bbox_inches='tight')
plt.show()

lion_site = site.groupby(['site', 'survey'])['per.hec'].mean().reset_index()
print(lion_site)

# --- 60m depth subset ---
site_sixty_clean = lionfish_clean[lionfish_clean['survey.depth'] == '60'].copy()
site_sixty_clean['survey'] = site_sixty_clean['survey'].astype('category')

fig, ax = plt.subplots(figsize=(8, 4))
sns.barplot(
    data=site_sixty_clean, x='site', y='per.hec', hue='survey',
    estimator='mean', errorbar='se',
    palette='Paired', edgecolor='black', ax=ax
)
ax.set_xlabel('Site', fontsize=14)
ax.set_ylabel('Lionfish per Ha', fontsize=14)
ax.tick_params(labelsize=12)
handles, _ = ax.get_legend_handles_labels()
ax.legend(handles, ['2014', '2019'], title='Survey Year', title_fontsize=14, fontsize=12)
sns.despine(ax=ax)
plt.tight_layout()
plt.savefig('lionfish_site_sixty.eps', format='eps', dpi=600, bbox_inches='tight')
plt.show()

lion_sixty = site_sixty_clean.groupby(['site', 'survey'])['per.hec'].mean().reset_index()
print(lion_sixty)

# --- Transect 60m data ---
lion_transect_60 = pd.read_csv(DATA_DIR / 'lionfish_den_60m.csv')
transect_clean = lion_transect_60[lion_transect_60['site'] != 'North Northeast'].copy()
transect = transect_clean.copy()
transect['year'] = transect['survey'].astype('category')

fig, ax = plt.subplots(figsize=(7, 4))
sns.barplot(
    data=lionfish_transect, x='site', y='density', hue='survey',
    estimator='mean', errorbar='se',
    palette='Paired', edgecolor='black', ax=ax
)
ax.set_xlabel('Location', fontsize=14)
ax.set_ylabel('Mean Density (#/60 m²)', fontsize=14)
ax.tick_params(labelsize=12)
handles, _ = ax.get_legend_handles_labels()
ax.legend(handles, ['2014', '2019'], title='Survey Year', title_fontsize=14, fontsize=12)
sns.despine(ax=ax)
plt.tight_layout()
plt.savefig('lionfish_transect_60m.eps', format='eps', dpi=600, bbox_inches='tight')
plt.show()

lion_transect_agg = transect.groupby(['site', 'year'])['density'].mean().reset_index()
print(lion_transect_agg)
