import pandas as pd
from pathlib import Path

DATA_DIR = Path(__file__).parent.parent.parent / "Data"
import numpy as np
import matplotlib.pyplot as plt

# Load and clean data
map_df = pd.read_csv(DATA_DIR / 'map.csv')
map_clean = map_df[map_df['site'] != 'North Northeast']
lion_quad_data = pd.read_csv(DATA_DIR / 'lionfish_quadrat.csv')

# Inspect data
print(map_clean.head())
print(f"Max lionfish: {map_clean['lionfish'].max()}")

# Basic scatter plot
plt.figure(figsize=(6, 4))
plt.scatter(
    map_clean['long'], map_clean['lat'],
    s=np.log(map_clean['lionfish'] + 1) * 50,
    c='black', marker='o'
)
plt.xlabel('Longitude')
plt.ylabel('Latitude')
plt.tight_layout()
plt.show()


def make_lionfish_map(df, output_file):
    fig, ax = plt.subplots(figsize=(6, 4))
    colors = df['lionfish'].apply(lambda x: 'red' if x > 0 else 'blue')
    max_val = df['lionfish'].max() if df['lionfish'].max() > 0 else 1
    sizes = (df['lionfish'] / max_val) * (25 ** 2)
    ax.scatter(df['long'], df['lat'], s=sizes, c=colors, alpha=0.8, edgecolors='none')
    ax.set_xlim(-65, -64.55)
    ax.set_ylim(32.1, 32.6)
    ax.set_xlabel('Longitude')
    ax.set_ylabel('Latitude')
    for spine in ['top', 'right']:
        ax.spines[spine].set_visible(False)
    plt.tight_layout()
    plt.savefig(output_file, format='eps', dpi=600, bbox_inches='tight')
    plt.show()


make_lionfish_map(map_clean, 'lionfish_map.eps')
make_lionfish_map(lion_quad_data, 'lionfish_quadrat_map.eps')
