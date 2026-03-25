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

# Summarize by transect
mean_preyfish = (
    bzs_preyfish_final
    .groupby(['year', 'site', 'depth', 'transect'])
    .agg(total_den=('density', 'sum'), total_bio=('biomass', 'sum'))
    .reset_index()
)
print(mean_preyfish.head())

mean_trophic = (
    bzs_preyfish_final
    .groupby(['year', 'site', 'depth', 'transect', 'trophic_guild'])
    .agg(total_den=('density', 'mean'), total_bio=('biomass', 'mean'))
    .reset_index()
)
print(mean_trophic.head())

# --- Biomass by trophic guild, proportional stacked bar by year ---
fig, ax = plt.subplots(figsize=(6, 4))
trophic_labels = ['Herbivore', 'Invertivore', 'Macrocarnivore', 'Omnivore', 'Planktivore']
sns.barplot(
    data=mean_trophic, x='year', y='total_bio', hue='trophic_guild',
    estimator='mean', errorbar=None,
    palette='YlGnBu', edgecolor='black', ax=ax
)
ax.set_xlabel('Survey Year', fontsize=14)
ax.set_ylabel('Mean % Contribution by Biomass', fontsize=14)
ax.tick_params(labelsize=12)
ax.legend(title='Trophic Guild', title_fontsize=14, fontsize=12, labels=trophic_labels)
sns.despine(ax=ax)
plt.tight_layout()
plt.savefig('biomass_trophicguild.eps', format='eps', dpi=600, bbox_inches='tight')
plt.show()

# --- Density by trophic guild, proportional stacked bar by year ---
fig, ax = plt.subplots(figsize=(6, 4))
sns.barplot(
    data=mean_trophic, x='year', y='total_den', hue='trophic_guild',
    estimator='mean', errorbar=None,
    palette='YlGnBu', edgecolor='black', ax=ax
)
ax.set_xlabel('Survey Year', fontsize=14)
ax.set_ylabel('Mean % Contribution by Density', fontsize=14)
ax.tick_params(labelsize=12)
ax.legend(title='Trophic guild', title_fontsize=14, fontsize=12, labels=trophic_labels)
sns.despine(ax=ax)
plt.tight_layout()
plt.savefig('density_trophicguild.eps', format='eps', dpi=600, bbox_inches='tight')
plt.show()

# --- Mean biomass by depth, colored by year ---
fig, ax = plt.subplots(figsize=(6, 4))
sns.barplot(
    data=mean_preyfish, x='depth', y='total_bio', hue='year',
    estimator='mean', errorbar='se',
    palette='Paired', edgecolor='black', ax=ax
)
ax.set_xlabel('Depth (m)', fontsize=14)
ax.set_ylabel('Mean Biomass (g)', fontsize=14)
ax.tick_params(labelsize=12)
handles, _ = ax.get_legend_handles_labels()
ax.legend(handles, ['2014', '2019'], title='Survey Year', title_fontsize=14, fontsize=12)
sns.despine(ax=ax)
plt.tight_layout()
plt.savefig('mean_biomass_depth.eps', format='eps', dpi=600, bbox_inches='tight')
plt.show()

biomass_depth = mean_preyfish.groupby(['depth', 'year'])['total_bio'].mean().reset_index()
print(biomass_depth)

# --- Mean density by depth, colored by year ---
fig, ax = plt.subplots(figsize=(6, 4))
sns.barplot(
    data=mean_preyfish, x='depth', y='total_den', hue='year',
    estimator='mean', errorbar='se',
    palette='Paired', edgecolor='black', ax=ax
)
ax.set_xlabel('Depth (m)', fontsize=14)
ax.set_ylabel('Mean Density (#/60m²)', fontsize=14)
ax.tick_params(labelsize=12)
handles, _ = ax.get_legend_handles_labels()
ax.legend(handles, ['2014', '2019'], title='Survey Year', title_fontsize=14, fontsize=12)
sns.despine(ax=ax)
plt.tight_layout()
plt.savefig('mean_density_depth.eps', format='eps', dpi=600, bbox_inches='tight')
plt.show()

density_depth = mean_preyfish.groupby(['depth', 'year'])['total_den'].mean().reset_index()
print(density_depth)

# --- Trophic density by depth (proportional) ---
fig, ax = plt.subplots(figsize=(6, 4))
sns.barplot(
    data=mean_trophic, x='depth', y='total_den', hue='trophic_guild',
    estimator='mean', errorbar=None,
    palette='YlGnBu', edgecolor='black', ax=ax
)
ax.set_xlabel('Depth (m)', fontsize=14)
ax.set_ylabel('Mean % Contribution by Density', fontsize=14)
ax.tick_params(labelsize=12)
ax.legend(title='Trophic guild', title_fontsize=14, fontsize=12, labels=trophic_labels)
sns.despine(ax=ax)
plt.tight_layout()
plt.show()

# --- Filter to 60m depth only ---
preyfish_thirty_sixty = mean_trophic[mean_trophic['depth'] != '20'].copy()
preyfish_sixty = preyfish_thirty_sixty[preyfish_thirty_sixty['depth'] != '30'].copy()

# --- Trophic biomass at 60m by site, faceted by year ---
g = sns.FacetGrid(preyfish_sixty, row='year', height=4, aspect=2)
g.map_dataframe(
    sns.barplot, x='site', y='total_bio', hue='trophic_guild',
    estimator='mean', errorbar=None,
    palette='YlGnBu', edgecolor='black'
)
g.set_axis_labels('Location', 'Mean Contribution by Biomass')
g.add_legend(title='Trophic Guild', labels=trophic_labels)
plt.tight_layout()
plt.savefig('trophic_biomass_depth_.eps', format='eps', dpi=600, bbox_inches='tight')
plt.show()

# --- Trophic biomass by depth, faceted by year ---
g = sns.FacetGrid(mean_trophic, row='year', height=4, aspect=1.75)
g.map_dataframe(
    sns.barplot, x='depth', y='total_bio', hue='trophic_guild',
    estimator='mean', errorbar=None,
    palette='YlGnBu', edgecolor='black'
)
g.set_axis_labels('Depth (m)', 'Mean Contribution by Biomass')
g.add_legend(title='Trophic Guild', labels=trophic_labels)
plt.tight_layout()
plt.savefig('trophic_biomass_depth_year.eps', format='eps', dpi=600, bbox_inches='tight')
plt.show()

# --- Density by depth, faceted by year ---
g = sns.FacetGrid(mean_preyfish, row='year', height=4, aspect=1.75)
g.map_dataframe(
    sns.barplot, x='depth', y='total_den',
    estimator='mean', errorbar='se',
    palette='Blues', edgecolor='black'
)
g.set_axis_labels('Depth (m)', 'Mean Density')
plt.tight_layout()
plt.show()

# --- Mean biomass by year ---
fig, ax = plt.subplots(figsize=(6, 4))
sns.barplot(
    data=mean_preyfish, x='year', y='total_bio',
    estimator='mean', errorbar='se',
    palette='Paired', edgecolor='black', ax=ax
)
ax.set_xlabel('Year', fontsize=14)
ax.set_ylabel('Mean Biomass (g)', fontsize=14)
ax.tick_params(labelsize=12)
sns.despine(ax=ax)
plt.tight_layout()
plt.savefig('mean_biomass_overall.eps', format='eps', dpi=600, bbox_inches='tight')
plt.show()

biomass_year = mean_preyfish.groupby('year')['total_bio'].mean().reset_index()
print(biomass_year)

# --- Mean density by year ---
fig, ax = plt.subplots(figsize=(6, 4))
sns.barplot(
    data=mean_preyfish, x='year', y='total_den',
    estimator='mean', errorbar='se',
    palette='Paired', edgecolor='black', ax=ax
)
ax.set_xlabel('Year', fontsize=14)
ax.set_ylabel('Mean Density (#/60m²)', fontsize=14)
ax.tick_params(labelsize=12)
sns.despine(ax=ax)
plt.tight_layout()
plt.savefig('mean_density_overall.eps', format='eps', dpi=600, bbox_inches='tight')
plt.show()

density_year = mean_preyfish.groupby('year')['total_den'].mean().reset_index()
print(density_year)

# --- Biomass facet by site and depth ---
g = sns.FacetGrid(mean_preyfish, row='depth', col='site', height=2.5, aspect=1.2)
g.map_dataframe(
    sns.barplot, x='year', y='total_bio',
    estimator='mean', errorbar='se',
    palette='YlGnBu', edgecolor='black', alpha=0.8
)
g.set_axis_labels('', 'Mean Biomass (g)')
g.set_titles(col_template='{col_name}', row_template='{row_name}')
for ax in g.axes.flat:
    ax.tick_params(axis='x', rotation=45, labelsize=12)
    ax.tick_params(labelsize=12)
plt.tight_layout()
plt.savefig('biomass_site_depth_year_.eps', format='eps', dpi=600, bbox_inches='tight')
plt.show()

# --- Biomass facet by site and size ---
g = sns.FacetGrid(bzs_preyfish_final, row='size', col='site', height=2.5, aspect=1.2)
g.map_dataframe(
    sns.barplot, x='year', y='biomass',
    estimator='mean', errorbar='se',
    palette='YlGnBu', edgecolor='black', alpha=0.8
)
g.set_axis_labels('', 'Mean Biomass (g)')
g.set_titles(col_template='{col_name}', row_template='{row_name}')
for ax in g.axes.flat:
    ax.tick_params(axis='x', rotation=45, labelsize=12)
    ax.tick_params(labelsize=12)
plt.tight_layout()
plt.savefig('biomass_site_size_year.eps', format='eps', dpi=600, bbox_inches='tight')
plt.show()

# --- Prey biomass by site ---
fig, ax = plt.subplots(figsize=(6, 4))
sns.barplot(
    data=mean_preyfish, x='site', y='total_bio', hue='year',
    estimator='mean', errorbar='se',
    palette='Paired', edgecolor='black', ax=ax
)
ax.set_xlabel('Site', fontsize=14)
ax.set_ylabel('Mean biomass (g)', fontsize=14)
ax.tick_params(labelsize=12)
ax.tick_params(axis='x', rotation=20)
handles, _ = ax.get_legend_handles_labels()
ax.legend(handles, ['2014', '2019'], title='Survey year', title_fontsize=14, fontsize=12)
sns.despine(ax=ax)
plt.tight_layout()
plt.show()

# --- 60m depth subset ---
preyfishsubset = mean_preyfish[mean_preyfish['depth'] == '60'].copy()
print(preyfishsubset.head())

fig, ax = plt.subplots(figsize=(7, 4))
sns.barplot(
    data=preyfishsubset, x='site', y='total_bio', hue='year',
    estimator='mean', errorbar='se',
    palette='Paired', edgecolor='black', ax=ax
)
ax.set_xlabel('Site', fontsize=14)
ax.set_ylabel('Mean Biomass (g)', fontsize=14)
ax.tick_params(labelsize=12)
handles, _ = ax.get_legend_handles_labels()
ax.legend(handles, ['2014', '2019'], title='Survey Year', title_fontsize=14, fontsize=12)
sns.despine(ax=ax)
plt.tight_layout()
plt.savefig('meso_prey_bio.eps', format='eps', dpi=600, bbox_inches='tight')
plt.show()

meso_biomass_site = preyfishsubset.groupby(['site', 'year'])['total_bio'].mean().reset_index()
print(meso_biomass_site)

fig, ax = plt.subplots(figsize=(7, 4))
sns.barplot(
    data=preyfishsubset, x='site', y='total_den', hue='year',
    estimator='mean', errorbar='se',
    palette='Paired', edgecolor='black', ax=ax
)
ax.set_xlabel('Site', fontsize=14)
ax.set_ylabel('Mean density (#60 m²)', fontsize=14)
ax.tick_params(labelsize=12)
handles, _ = ax.get_legend_handles_labels()
ax.legend(handles, ['2014', '2019'], title='Survey year', title_fontsize=14, fontsize=12)
sns.despine(ax=ax)
plt.tight_layout()
plt.savefig('meso_prey_den.eps', format='eps', dpi=600, bbox_inches='tight')
plt.show()

meso_density_site = preyfishsubset.groupby(['site', 'year'])['total_den'].mean().reset_index()
print(meso_density_site)

# --- Statistical models ---
# Total biomass ANOVA (sqrt-sqrt transform)
mean_preyfish['bio_trans'] = np.sqrt(np.sqrt(mean_preyfish['total_bio']))
model_bio = smf.ols('bio_trans ~ C(year) * C(site) * C(depth)', data=mean_preyfish).fit()
stat, p = stats.shapiro(model_bio.resid)
print(f"Shapiro-Wilk: W={stat:.4f}, p={p:.4f}")
print(anova_lm(model_bio, typ=2))
tukey_bio = pairwise_tukeyhsd(mean_preyfish['bio_trans'], mean_preyfish['year'].astype(str))
print(tukey_bio)

# Results:
# 1.) Year and depth impact the biomass of prey fish
# 2.) Significantly more fish in 2019 than 2014
# 3.) Significantly more fish at 60m than other depths
# 4.) 2014-2019 at 10m and 60m prey fish biomass significantly increased

# --- Herbivore biomass ---
herbivore_clean = mean_trophic[mean_trophic['trophic_guild'] == 'Herbivore'].copy()
herbivore_clean['bio_trans'] = np.log(np.sqrt(np.sqrt(herbivore_clean['total_bio'] + 1)))
model_herb = smf.ols('bio_trans ~ C(year) * C(site) * C(depth)', data=herbivore_clean).fit()
stat, p = stats.shapiro(model_herb.resid)
print(f"Shapiro-Wilk (herbivore): W={stat:.4f}, p={p:.4f}")
print(anova_lm(model_herb, typ=2))
tukey_herb = pairwise_tukeyhsd(herbivore_clean['bio_trans'], herbivore_clean['year'].astype(str))
print(tukey_herb)

fig, ax = plt.subplots(figsize=(6, 4))
sns.barplot(
    data=herbivore_clean, x='site', y='total_bio', hue='year',
    estimator='mean', errorbar='se',
    palette='Paired', edgecolor='black', ax=ax
)
ax.set_xlabel('Depth (m)', fontsize=14)
ax.set_ylabel('Mean Density (#/60m²)', fontsize=14)
ax.tick_params(labelsize=12)
handles, _ = ax.get_legend_handles_labels()
ax.legend(handles, ['2014', '2019'], title='Survey Year', title_fontsize=14, fontsize=12)
sns.despine(ax=ax)
plt.tight_layout()
plt.show()

herb_bio_site = herbivore_clean.groupby('site')['total_bio'].mean().reset_index()
print(herb_bio_site)

fig, ax = plt.subplots(figsize=(6, 4))
sns.barplot(
    data=herbivore_clean, x='depth', y='total_bio', hue='year',
    estimator='mean', errorbar='se',
    palette='Paired', edgecolor='black', ax=ax
)
ax.set_xlabel('Depth (m)', fontsize=14)
ax.set_ylabel('Mean Density (#/60m²)', fontsize=14)
ax.tick_params(labelsize=12)
handles, _ = ax.get_legend_handles_labels()
ax.legend(handles, ['2014', '2019'], title='Survey Year', title_fontsize=14, fontsize=12)
sns.despine(ax=ax)
plt.tight_layout()
plt.show()

herb_bio_depth = herbivore_clean.groupby(['depth', 'year'])['total_bio'].mean().reset_index()
print(herb_bio_depth)

# --- Macrocarnivore biomass ---
carnivore_clean = mean_trophic[mean_trophic['trophic_guild'] == 'Macrocarnivore'].copy()
carnivore_clean['bio_trans'] = np.sqrt(np.sqrt(carnivore_clean['total_bio']))
model_carn = smf.ols('bio_trans ~ C(year) * C(site) * C(depth)', data=carnivore_clean).fit()
stat, p = stats.shapiro(model_carn.resid)
print(f"Shapiro-Wilk (carnivore): W={stat:.4f}, p={p:.4f}")
print(anova_lm(model_carn, typ=2))

# --- Planktivore biomass ---
planktivore_clean = mean_trophic[mean_trophic['trophic_guild'] == 'Planktivore'].copy()
planktivore_clean['bio_trans'] = np.sqrt(np.sqrt(planktivore_clean['total_bio']))
model_plank = smf.ols('bio_trans ~ C(year) * C(site) * C(depth)', data=planktivore_clean).fit()
stat, p = stats.shapiro(model_plank.resid)
print(f"Shapiro-Wilk (planktivore): W={stat:.4f}, p={p:.4f}")
print(anova_lm(model_plank, typ=2))
tukey_plank = pairwise_tukeyhsd(planktivore_clean['bio_trans'], planktivore_clean['year'].astype(str))
print(tukey_plank)

plank_bio_depth = planktivore_clean.groupby('year')['total_bio'].mean().reset_index()
print(plank_bio_depth)

# --- Invertivore biomass ---
invertivore_clean = mean_trophic[mean_trophic['trophic_guild'] == 'Invertivore'].copy()
invertivore_clean['bio_trans'] = np.sqrt(np.sqrt(invertivore_clean['total_bio']))
model_invert = smf.ols('bio_trans ~ C(year) * C(site) * C(depth)', data=invertivore_clean).fit()
stat, p = stats.shapiro(model_invert.resid)
print(f"Shapiro-Wilk (invertivore): W={stat:.4f}, p={p:.4f}")
print(anova_lm(model_invert, typ=2))
tukey_invert = pairwise_tukeyhsd(planktivore_clean['bio_trans'], planktivore_clean['year'].astype(str))
print(tukey_invert)

invert_bio_depth = invertivore_clean.groupby('site')['total_bio'].mean().reset_index()
print(invert_bio_depth)

fig, ax = plt.subplots(figsize=(6, 4))
sns.barplot(
    data=invertivore_clean, x='depth', y='total_bio', hue='year',
    estimator='mean', errorbar='se',
    palette='Paired', edgecolor='black', ax=ax
)
ax.set_xlabel('Depth (m)', fontsize=14)
ax.set_ylabel('Mean Density (#/60m²)', fontsize=14)
ax.tick_params(labelsize=12)
handles, _ = ax.get_legend_handles_labels()
ax.legend(handles, ['2014', '2019'], title='Survey Year', title_fontsize=14, fontsize=12)
sns.despine(ax=ax)
plt.tight_layout()
plt.show()

# --- Omnivore biomass ---
omnivore_clean = mean_trophic[mean_trophic['trophic_guild'] == 'Omnivore'].copy()
omnivore_clean['bio_trans'] = np.sqrt(np.sqrt(omnivore_clean['total_bio']))
model_omni = smf.ols('bio_trans ~ C(year) * C(site) * C(depth)', data=omnivore_clean).fit()
stat, p = stats.shapiro(model_omni.resid)
print(f"Shapiro-Wilk (omnivore): W={stat:.4f}, p={p:.4f}")
print(anova_lm(model_omni, typ=2))
tukey_omni = pairwise_tukeyhsd(omnivore_clean['bio_trans'], omnivore_clean['year'].astype(str))
print(tukey_omni)

fig, ax = plt.subplots(figsize=(6, 4))
sns.barplot(
    data=omnivore_clean, x='year', y='total_bio',
    estimator='mean', errorbar='se',
    palette='Paired', edgecolor='black', ax=ax
)
ax.set_xlabel('Depth (m)', fontsize=14)
ax.set_ylabel('Mean Density (#/60m²)', fontsize=14)
ax.tick_params(labelsize=12)
sns.despine(ax=ax)
plt.tight_layout()
plt.show()

# --- GLM: total biomass ~ site * depth * year ---
stat, p = stats.shapiro(mean_preyfish['total_bio'])
print(f"Shapiro-Wilk total_bio: W={stat:.4f}, p={p:.4f}")
model_4 = smf.ols('total_bio ~ C(site) * C(depth) * C(year)', data=mean_preyfish).fit()
print(model_4.summary())
