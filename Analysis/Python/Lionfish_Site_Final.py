import pandas as pd
from pathlib import Path

DATA_DIR = Path(__file__).parent.parent.parent / "Data"
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import seaborn as sns
from scipy import stats
import statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm
from statsmodels.genmod.families import Gamma
from statsmodels.genmod.families.links import Log

# Load and clean data
lion_site_data = pd.read_csv(DATA_DIR / 'lion.site.csv')
site_clean = lion_site_data[lion_site_data['site'] != 'North Northeast'].copy()
site = site_clean.copy()
site['year'] = site['year'].astype('category')
site['depth'] = site['depth'].astype('category')

# ============================================================
# Fig. 2 — Three-panel box plot figure
# ============================================================
fig2, axes = plt.subplots(1, 3, figsize=(16, 5))

# (A) Overall 2014 vs. 2019 — all sites and depths combined
sns.boxplot(
    data=site, x='year', y='per.hec', hue='year',
    palette='Paired', ax=axes[0], width=0.5, legend=False
)
axes[0].set_xlabel('Year', fontsize=13)
axes[0].set_ylabel('Lionfish per Ha', fontsize=13)
axes[0].set_title('(A) Overall Density', fontsize=13)
axes[0].set_ylim(top=200)
axes[0].tick_params(labelsize=11)
sns.despine(ax=axes[0])

# (B) Density by depth and year
sns.boxplot(
    data=site, x='depth', y='per.hec', hue='year',
    palette='Paired', ax=axes[1], width=0.6
)
axes[1].set_xlabel('Depth (m)', fontsize=13)
axes[1].set_ylabel('Lionfish per Ha', fontsize=13)
axes[1].set_title('(B) Density by Depth', fontsize=13)
axes[1].set_yscale('symlog', linthresh=1)
axes[1].tick_params(labelsize=11)
handles, _ = axes[1].get_legend_handles_labels()
axes[1].legend(handles, ['2014', '2019'], title='Year', fontsize=11, title_fontsize=11)
sns.despine(ax=axes[1])

# (C) Density by site and year
sns.boxplot(
    data=site, x='site', y='per.hec', hue='year',
    palette='Paired', ax=axes[2], width=0.6
)
axes[2].set_xlabel('Site', fontsize=13)
axes[2].set_ylabel('Lionfish per Ha', fontsize=13)
axes[2].set_title('(C) Density by Site', fontsize=13)
axes[2].tick_params(axis='x', rotation=30, labelsize=10)
axes[2].tick_params(labelsize=11)
handles, _ = axes[2].get_legend_handles_labels()
axes[2].legend(handles, ['2014', '2019'], title='Year', fontsize=11, title_fontsize=11)
sns.despine(ax=axes[2])

plt.tight_layout()
plt.savefig('fig2_lionfish_density_boxplots.eps', format='eps', dpi=600, bbox_inches='tight')
plt.show()

lion_depth = site.groupby('depth')['per.hec'].mean().reset_index()
print(lion_depth)

lion_site = site.groupby(['site', 'year'])['per.hec'].mean().reset_index()
print(lion_site)

lion_year = site.groupby(['year', 'depth'])['per.hec'].mean().reset_index()
print(lion_year)

# ============================================================
# 60m depth only — separate figure (discussed separately)
# ============================================================
site_sixty_clean = site_clean[site_clean['depth'] == 60].copy()
site_sixty_clean['year'] = site_sixty_clean['year'].astype('category')

fig, ax = plt.subplots(figsize=(8, 4))
sns.boxplot(
    data=site_sixty_clean, x='site', y='per.hec', hue='year',
    palette='Paired', ax=ax, width=0.6
)
ax.set_xlabel('Site', fontsize=14)
ax.set_ylabel('Lionfish per Ha', fontsize=14)
ax.set_title('Lionfish Density at 60 m', fontsize=14)
ax.tick_params(labelsize=12)
handles, _ = ax.get_legend_handles_labels()
ax.legend(handles, ['2014', '2019'], title='Survey Year', title_fontsize=13, fontsize=12)
sns.despine(ax=ax)
plt.tight_layout()
plt.savefig('lionfish_site_sixty.eps', format='eps', dpi=600, bbox_inches='tight')
plt.show()

lion_sixty = site_sixty_clean.groupby(['site', 'year'])['per.hec'].mean().reset_index()
print(lion_sixty)

# --- Transect 60m data ---
lion_transect = pd.read_csv(DATA_DIR / 'lionfish_den_60m.csv')
transect_clean = lion_transect[lion_transect['site'] != 'North Northeast'].copy()
transect = transect_clean.copy()
transect['year'] = transect['survey'].astype('category')

fig, ax = plt.subplots(figsize=(7, 4))
sns.barplot(
    data=transect, x='site', y='density', hue='year',
    estimator='mean', errorbar='se',
    palette='Paired', edgecolor='black', ax=ax
)
ax.set_xlabel('Site', fontsize=14)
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

# ============================================================
# Heatmap — % change in lionfish density and fish biomass
# (depth on y-axis: shallow on top, deep on bottom; site on x-axis)
# cool color = decrease, warm color = increase, white = no change
# ============================================================

def make_pct_change_pivot(df, value_col):
    """Mean value by year/depth/site, then compute % change 2014→2019."""
    agg = df.groupby(['year', 'depth', 'site'])[value_col].mean().reset_index()
    p14 = agg[agg['year'] == '2014'].pivot(index='depth', columns='site', values=value_col)
    p19 = agg[agg['year'] == '2019'].pivot(index='depth', columns='site', values=value_col)
    pct = ((p19 - p14) / p14) * 100
    # Sort depths so shallowest is on top (row 0 = top in imshow)
    pct.index = pct.index.astype(int)
    pct = pct.sort_index(ascending=True)
    return pct


def plot_pct_heatmap(ax, pivot, title):
    """Diverging heatmap: blue = decrease, white = no change, red = increase."""
    vals = pivot.values[~np.isnan(pivot.values)]
    if len(vals) == 0:
        return
    vmax = np.nanmax(np.abs(pivot.values))
    vmin = -vmax

    cmap = sns.diverging_palette(240, 10, as_cmap=True)  # blue → white → red
    im = ax.imshow(pivot.values, cmap=cmap, vmin=vmin, vmax=vmax, aspect='auto')

    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, rotation=30, ha='right', fontsize=11)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels([f'{d} m' for d in pivot.index], fontsize=11)
    ax.set_xlabel('Site', fontsize=12)
    ax.set_ylabel('Depth', fontsize=12)
    ax.set_title(title, fontsize=13, pad=10)

    # Annotate each cell with the % change value
    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            val = pivot.values[i, j]
            if not np.isnan(val):
                # Use white text on strongly saturated cells for readability
                text_color = 'white' if abs(val) > vmax * 0.65 else 'black'
                ax.text(j, i, f'{val:.0f}%',
                        ha='center', va='center', fontsize=9, color=text_color,
                        fontweight='bold')

    cb = plt.colorbar(im, ax=ax, shrink=0.85, pad=0.02)
    cb.set_label('% change (2014 → 2019)', fontsize=10)


# --- Lionfish density % change pivot ---
site_str = site.copy()
site_str['year'] = site_str['year'].astype(str)
site_str['depth'] = site_str['depth'].astype(str)

lion_pct_pivot = make_pct_change_pivot(site_str, 'per.hec')

# --- Total fish biomass % change pivot ---
prey = pd.read_csv(DATA_DIR / 'preyfish_2019_raw.csv', encoding='utf-8-sig')
prey_clean = prey[prey['site'] != 'North Northeast'].copy()
prey_clean['year'] = prey_clean['year'].astype(str)
prey_clean['depth'] = prey_clean['depth'].astype(str)

# Sum biomass per transect, then take mean across transects per site/depth/year
prey_transect = (
    prey_clean.groupby(['year', 'depth', 'site', 'transect'])['biomass']
    .sum()
    .reset_index()
)
prey_mean = prey_transect.groupby(['year', 'depth', 'site'])['biomass'].mean().reset_index()

fish_pct_pivot = make_pct_change_pivot(prey_mean, 'biomass')

# --- Plot side-by-side heatmaps ---
fig_heat, (ax_lion, ax_fish) = plt.subplots(1, 2, figsize=(18, 6))

plot_pct_heatmap(
    ax_lion, lion_pct_pivot,
    '(A) % Change in Lionfish Density\n(2014 → 2019)'
)
plot_pct_heatmap(
    ax_fish, fish_pct_pivot,
    '(B) % Change in Total Fish Biomass\n(2014 → 2019)'
)

plt.tight_layout()
plt.savefig('heatmap_pct_change.eps', format='eps', dpi=600, bbox_inches='tight')
plt.show()

# ============================================================
# Statistical models
# ============================================================
stat, p = stats.shapiro(site['per.h'])
print(f"Shapiro-Wilk per.h: W={stat:.4f}, p={p:.4f}")

model_1 = smf.glm(
    'Q("per.h") ~ C(depth) + C(year) + C(site)',
    data=site,
    family=Gamma(link=Log())
).fit()
print(model_1.summary())

site_60 = site[site['depth'] == 60]
model_2 = smf.glm(
    'Q("per.h") ~ C(year) * C(site)',
    data=site_60,
    family=Gamma(link=Log())
).fit()
print(model_2.summary())

stat, p = stats.shapiro(transect['den']) if 'den' in transect.columns else (None, None)
if stat:
    print(f"Shapiro-Wilk den: W={stat:.4f}, p={p:.4f}")

model_trans = smf.glm(
    'density ~ C(site) + C(year)',
    data=transect,
    family=Gamma(link=Log())
).fit()
print(model_trans.summary())
