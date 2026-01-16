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

# Fix color scale range so colors are consistent regardless of filtering
fig.update_coloraxes(cmin=metadata['mean'].min(), cmax=metadata['mean'].max())

# Generate HTML with interactive filters
mean_min, mean_max = float(metadata['mean'].min()), float(metadata['mean'].max())
stdev_min, stdev_max = float(metadata['stdev'].min()), float(metadata['stdev'].max())

# Get the base HTML
html_content = fig.to_html(full_html=True, include_plotlyjs='cdn', div_id='plotDiv')

# Filter controls HTML (goes at top of body)
filter_controls = f'''
<div style="padding: 20px; background: #f8f9fa; border-radius: 8px; margin: 20px; font-family: Arial, sans-serif;">
    <h3 style="margin-top: 0;">Interactive Filters</h3>
    <div style="display: flex; gap: 40px; flex-wrap: wrap;">
        <div>
            <label><strong>Mean Range:</strong></label><br>
            <input type="number" id="meanMin" value="{mean_min:.2f}" step="0.1" min="{mean_min:.2f}" max="{mean_max:.2f}" style="width: 80px;">
            <span> to </span>
            <input type="number" id="meanMax" value="{mean_max:.2f}" step="0.1" min="{mean_min:.2f}" max="{mean_max:.2f}" style="width: 80px;">
        </div>
        <div>
            <label><strong>Stdev Range:</strong></label><br>
            <input type="number" id="stdevMin" value="{stdev_min:.2f}" step="0.05" min="{stdev_min:.2f}" max="{stdev_max:.2f}" style="width: 80px;">
            <span> to </span>
            <input type="number" id="stdevMax" value="{stdev_max:.2f}" step="0.05" min="{stdev_min:.2f}" max="{stdev_max:.2f}" style="width: 80px;">
        </div>
        <div style="display: flex; align-items: flex-end;">
            <button onclick="applyFilters()" style="padding: 8px 16px; background: #007bff; color: white; border: none; border-radius: 4px; cursor: pointer;">Apply</button>
            <button onclick="resetFilters()" style="padding: 8px 16px; margin-left: 8px; background: #6c757d; color: white; border: none; border-radius: 4px; cursor: pointer;">Reset</button>
        </div>
    </div>
    <p style="margin-top: 10px; color: #666; font-size: 0.9em;" id="filterStatus">Showing all 412 occupations</p>
</div>
'''

# Filter script (goes at end of body, after Plotly has rendered)
filter_script = f'''
<script>
var originalX = {metadata['x'].tolist()};
var originalY = {metadata['y'].tolist()};
var originalMean = {metadata['mean'].tolist()};
var originalStdev = {metadata['stdev'].tolist()};
var originalCustomData = {metadata[['soc_code', 'title', 'major_group', 'mean', 'stdev']].values.tolist()};

function applyFilters() {{
    var meanMin = parseFloat(document.getElementById('meanMin').value);
    var meanMax = parseFloat(document.getElementById('meanMax').value);
    var stdevMin = parseFloat(document.getElementById('stdevMin').value);
    var stdevMax = parseFloat(document.getElementById('stdevMax').value);

    console.log('Filtering: mean', meanMin, '-', meanMax, 'stdev', stdevMin, '-', stdevMax);

    var filteredX = [];
    var filteredY = [];
    var filteredMean = [];
    var filteredCustomData = [];

    for (var i = 0; i < originalMean.length; i++) {{
        if (originalMean[i] >= meanMin && originalMean[i] <= meanMax &&
            originalStdev[i] >= stdevMin && originalStdev[i] <= stdevMax) {{
            filteredX.push(originalX[i]);
            filteredY.push(originalY[i]);
            filteredMean.push(originalMean[i]);
            filteredCustomData.push(originalCustomData[i]);
        }}
    }}

    console.log('Found', filteredX.length, 'matching points');

    Plotly.restyle('plotDiv', {{
        x: [filteredX],
        y: [filteredY],
        'marker.color': [filteredMean],
        customdata: [filteredCustomData]
    }}, [0]);

    document.getElementById('filterStatus').textContent = 'Showing ' + filteredX.length + ' of 412 occupations';
}}

function resetFilters() {{
    document.getElementById('meanMin').value = {mean_min:.2f};
    document.getElementById('meanMax').value = {mean_max:.2f};
    document.getElementById('stdevMin').value = {stdev_min:.2f};
    document.getElementById('stdevMax').value = {stdev_max:.2f};

    Plotly.restyle('plotDiv', {{
        x: [originalX],
        y: [originalY],
        'marker.color': [originalMean],
        customdata: [originalCustomData]
    }}, [0]);

    document.getElementById('filterStatus').textContent = 'Showing all 412 occupations';
}}
</script>
'''

# Insert filter controls after <body>, and script before </body>
html_content = html_content.replace('<body>', '<body>\n' + filter_controls)
html_content = html_content.replace('</body>', filter_script + '\n</body>')

with open('soc2020_mean_score_visualization.html', 'w') as f:
    f.write(html_content)

print("Saved: soc2020_mean_score_visualization.html")
