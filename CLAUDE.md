# SOC 2020 Vector Embedding Visualization

Visualizes 412 UK SOC 2020 unit-level occupations (4-digit codes) as a 2D UMAP projection of text embeddings.

## Quick Start

```bash
pip install -r requirements.txt
# Add your OpenRouter API key to .env
python embed_and_visualize.py
```

## Files

- `config.yaml` - Model, UMAP params, output paths
- `embed_and_visualize.py` - Main script
- `embeddings_cache.npy` - Cached 412x1536 embedding vectors
- `soc2020_metadata.csv` - SOC code, title, major group, concatenated text (extensible for AI exposure scores etc.)
- `soc2020_embedding_visualization.html` - Interactive Plotly output

## Data

Source: `SOC2020_volume1_descriptionofunitgroups.csv`

Text for embedding concatenates columns E-I: Group Title, Groups Classified Within Sub-Groups, Group Description, Entry Routes & Qualifications, Tasks.

Colored by 9 major groups (first digit of SOC code).
