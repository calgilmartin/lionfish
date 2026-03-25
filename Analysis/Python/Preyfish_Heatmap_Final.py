import pandas as pd
from pathlib import Path

DATA_DIR = Path(__file__).parent.parent.parent / "Data"
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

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

# --- Family-level heatmap data ---
matrix_preyfish_family = (
    bzs_preyfish_final
    .groupby(['year', 'site', 'depth', 'transect', 'family'])
    .agg(total_den=('density', 'sum'), total_bio=('biomass', 'sum'))
    .reset_index()
)
# Percent biomass and density per transect group
group_sums = matrix_preyfish_family.groupby(
    ['year', 'site', 'depth', 'transect']
)[['total_bio', 'total_den']].transform('sum')
matrix_family = matrix_preyfish_family.copy()
matrix_family['perc_bio'] = matrix_family['total_bio'] / group_sums['total_bio']
matrix_family['perc_den'] = matrix_family['total_den'] / group_sums['total_den']
print(matrix_family.head())

# Order families by mean perc_bio
family_order_bio = (
    matrix_family.groupby('family')['perc_bio'].mean()
    .sort_values(ascending=True).index.tolist()
)
family_order_den = (
    matrix_family.groupby('family')['perc_den'].mean()
    .sort_values(ascending=True).index.tolist()
)

# Mean percent per depth/year
heatmap_bio_fam = (
    matrix_family.groupby(['year', 'depth', 'family'])['perc_bio']
    .mean().reset_index()
)
heatmap_den_fam = (
    matrix_family.groupby(['year', 'depth', 'family'])['perc_den']
    .mean().reset_index()
)

# --- Heatmap: % biomass by family, faceted by year ---
years = heatmap_bio_fam['year'].cat.categories if hasattr(heatmap_bio_fam['year'], 'cat') else heatmap_bio_fam['year'].unique()
fig, axes = plt.subplots(1, len(years), figsize=(6, 4), sharey=True)
if len(years) == 1:
    axes = [axes]
for ax, yr in zip(axes, years):
    pivot = (
        heatmap_bio_fam[heatmap_bio_fam['year'] == yr]
        .pivot(index='family', columns='depth', values='perc_bio') * 100
    )
    pivot = pivot.reindex(family_order_bio)
    sns.heatmap(pivot, ax=ax, cmap='Reds', linecolor='darkred', linewidths=0.5,
                cbar_kws={'label': 'Mean % Biomass'})
    ax.set_title(str(yr))
    ax.set_xlabel('Depth (m)')
    ax.set_ylabel('Family' if ax == axes[0] else '')
    ax.tick_params(axis='y', labelstyle='italic')
plt.tight_layout()
plt.savefig('heatmap_bio_family.eps', format='eps', dpi=600, bbox_inches='tight')
plt.show()

# --- Heatmap: % density by family, faceted by year ---
fig, axes = plt.subplots(1, len(years), figsize=(6, 4), sharey=True)
if len(years) == 1:
    axes = [axes]
for ax, yr in zip(axes, years):
    pivot = (
        heatmap_den_fam[heatmap_den_fam['year'] == yr]
        .pivot(index='family', columns='depth', values='perc_den') * 100
    )
    pivot = pivot.reindex(family_order_den)
    sns.heatmap(pivot, ax=ax, cmap='Blues', linecolor='navy', linewidths=0.5,
                cbar_kws={'label': 'Mean % Density'})
    ax.set_title(str(yr))
    ax.set_xlabel('Depth (m)')
    ax.set_ylabel('Family' if ax == axes[0] else '')
    ax.tick_params(axis='y', labelstyle='italic')
plt.tight_layout()
plt.savefig('heatmap_den_family.eps', format='eps', dpi=600, bbox_inches='tight')
plt.show()

# --- Trophic guild heatmap data ---
matrix_preyfish_trophic = (
    bzs_preyfish_final
    .groupby(['year', 'site', 'depth', 'transect', 'trophic_guild'])
    .agg(total_den=('density', 'sum'), total_bio=('biomass', 'sum'))
    .reset_index()
)
group_sums_t = matrix_preyfish_trophic.groupby(
    ['year', 'site', 'depth', 'transect']
)[['total_bio', 'total_den']].transform('sum')
matrix_trophic = matrix_preyfish_trophic.copy()
matrix_trophic['perc_bio'] = matrix_trophic['total_bio'] / group_sums_t['total_bio']
matrix_trophic['perc_den'] = matrix_trophic['total_den'] / group_sums_t['total_den']
print(matrix_trophic.head())

trophic_order_bio = (
    matrix_trophic.groupby('trophic_guild')['perc_bio'].mean()
    .sort_values(ascending=True).index.tolist()
)
trophic_order_den = (
    matrix_trophic.groupby('trophic_guild')['perc_den'].mean()
    .sort_values(ascending=True).index.tolist()
)

heatmap_bio_troph = (
    matrix_trophic.groupby(['year', 'depth', 'trophic_guild'])['perc_bio']
    .mean().reset_index()
)
heatmap_den_troph = (
    matrix_trophic.groupby(['year', 'depth', 'trophic_guild'])['perc_den']
    .mean().reset_index()
)

# --- Heatmap: % biomass by trophic guild, faceted by year ---
fig, axes = plt.subplots(1, len(years), figsize=(6, 4), sharey=True)
if len(years) == 1:
    axes = [axes]
for ax, yr in zip(axes, years):
    pivot = (
        heatmap_bio_troph[heatmap_bio_troph['year'] == yr]
        .pivot(index='trophic_guild', columns='depth', values='perc_bio') * 100
    )
    pivot = pivot.reindex(trophic_order_bio)
    sns.heatmap(pivot, ax=ax, cmap='Reds', linecolor='darkred', linewidths=0.5,
                cbar_kws={'label': 'Mean % Biomass'})
    ax.set_title(str(yr))
    ax.set_xlabel('Depth')
    ax.set_ylabel('Trophic Guild' if ax == axes[0] else '')
    ax.tick_params(axis='y', labelstyle='italic')
plt.tight_layout()
plt.savefig('heatmap_bio_trophic.eps', format='eps', dpi=600, bbox_inches='tight')
plt.show()

# --- Heatmap: % density by trophic guild, faceted by year ---
fig, axes = plt.subplots(1, len(years), figsize=(6, 4), sharey=True)
if len(years) == 1:
    axes = [axes]
for ax, yr in zip(axes, years):
    pivot = (
        heatmap_den_troph[heatmap_den_troph['year'] == yr]
        .pivot(index='trophic_guild', columns='depth', values='perc_den') * 100
    )
    pivot = pivot.reindex(trophic_order_den)
    sns.heatmap(pivot, ax=ax, cmap='Blues', linecolor='navy', linewidths=0.5,
                cbar_kws={'label': 'Mean % Density'})
    ax.set_title(str(yr))
    ax.set_xlabel('Depth')
    ax.set_ylabel('Trophic Guild' if ax == axes[0] else '')
    ax.tick_params(axis='y', labelstyle='italic')
plt.tight_layout()
plt.savefig('heatmap_den_trophic.eps', format='eps', dpi=600, bbox_inches='tight')
plt.show()
