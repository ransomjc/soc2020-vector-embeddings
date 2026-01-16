"""Generate UMAP visualization of SOC 2020 occupations colored by mean AI exposure score."""

import pandas as pd
import numpy as np
import plotly.express as px
import umap

# Load cached embeddings and metadata
embeddings = np.load('embeddings_cache.npy')
metadata = pd.read_csv('soc2020_metadata.csv')

# Run UMAP (same params as original)
reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, metric='cosine', random_state=42)
coords = reducer.fit_transform(embeddings)

metadata['x'] = coords[:, 0]
metadata['y'] = coords[:, 1]

# Create visualization colored by mean score
fig = px.scatter(
    metadata,
    x='x', y='y',
    color='mean',
    color_continuous_scale='RdYlGn_r',  # Red=high, Green=low (AI exposure)
    hover_data=['soc_code', 'title', 'major_group', 'mean', 'stdev'],
    title='SOC 2020 Occupations - Colored by Mean AI Exposure Score'
)

fig.update_traces(marker=dict(size=8, opacity=0.7))
fig.update_layout(
    width=1200, height=800,
    xaxis_title='UMAP 1', yaxis_title='UMAP 2'
)

fig.write_html('soc2020_mean_score_visualization.html')
print("Saved: soc2020_mean_score_visualization.html")
