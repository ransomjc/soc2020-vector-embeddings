#!/usr/bin/env python3
"""
SOC 2020 Vector Embedding Visualization

Generates embeddings for 412 SOC 2020 unit-level occupations using OpenRouter,
reduces dimensionality with UMAP, and creates an interactive Plotly visualization.
"""

import os
import yaml
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI
import umap
import plotly.express as px

# Load environment variables from .env file
load_dotenv()


def load_config(config_path: str = "config.yaml") -> dict:
    """Load configuration from YAML file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def load_and_filter_csv(csv_path: str) -> pd.DataFrame:
    """Load CSV and filter to unit groups only (4-digit SOC codes)."""
    # Try UTF-8 first, fall back to Windows-1252 for smart quotes etc.
    try:
        df = pd.read_csv(csv_path, encoding="utf-8")
    except UnicodeDecodeError:
        df = pd.read_csv(csv_path, encoding="cp1252")

    # Clean column names (remove newlines, extra spaces)
    df.columns = df.columns.str.replace(r'\s+', ' ', regex=True).str.strip()

    # Filter to rows with 4-digit SOC codes (unit groups)
    # Exclude <blank> and NaN values, keep only numeric 4-digit codes
    soc_col = df["SOC 2020 Unit Group"].astype(str)
    is_valid = soc_col.str.match(r"^\d{4}(\.0)?$", na=False)
    unit_groups = df[is_valid].copy()
    unit_groups["SOC 2020 Unit Group"] = unit_groups["SOC 2020 Unit Group"].astype(float).astype(int).astype(str)

    # Extract major group (first digit) for coloring
    unit_groups["major_group"] = unit_groups["SOC 2020 Unit Group"].str[0]

    return unit_groups


def concatenate_text(row: pd.Series) -> str:
    """Concatenate columns E-I for embedding, cleaning up ~ separators."""
    columns = [
        "SOC 2020 Group Title",
        "Groups Classified Within Sub-Groups",
        "Group Description",
        "Typical Entry Routes And Associated Qualifications",
        "Tasks"
    ]

    parts = []
    for col in columns:
        value = row.get(col, "")
        if pd.notna(value) and str(value).strip():
            # Replace ~ with newlines for readability
            cleaned = str(value).replace("~", "\n").strip()
            parts.append(cleaned)

    return "\n\n".join(parts)


def get_embeddings_batched(texts: list[str], client: OpenAI, model: str, batch_size: int = 20) -> np.ndarray:
    """Get embeddings for texts in batches."""
    all_embeddings = []
    total_batches = (len(texts) + batch_size - 1) // batch_size

    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        batch_num = i // batch_size + 1
        print(f"  Processing batch {batch_num}/{total_batches} ({len(batch)} texts)...")

        response = client.embeddings.create(
            model=model,
            input=batch
        )

        # Extract embeddings in order
        batch_embeddings = [item.embedding for item in response.data]
        all_embeddings.extend(batch_embeddings)

    return np.array(all_embeddings)


def main():
    # Load configuration
    config = load_config()

    # Paths
    script_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(script_dir, "SOC2020_volume1_descriptionofunitgroups.csv")
    embeddings_path = os.path.join(script_dir, config["output"]["embeddings_cache"])
    metadata_path = os.path.join(script_dir, config["output"]["metadata_csv"])
    html_path = os.path.join(script_dir, config["output"]["html_file"])

    # Load and filter data
    print("Loading CSV data...")
    df = load_and_filter_csv(csv_path)
    print(f"Found {len(df)} unit groups")

    # Create concatenated text for each row
    print("Concatenating text fields...")
    df["concatenated_text"] = df.apply(concatenate_text, axis=1)

    # Check for cached embeddings
    if os.path.exists(embeddings_path):
        print(f"Loading cached embeddings from {embeddings_path}...")
        embeddings = np.load(embeddings_path)
    else:
        # Initialize OpenRouter client
        print("Generating embeddings via OpenRouter...")
        api_key = os.environ.get("OPENROUTER_API_KEY")
        if not api_key:
            raise ValueError("OPENROUTER_API_KEY environment variable not set")

        client = OpenAI(
            base_url=config["openrouter"]["base_url"],
            api_key=api_key
        )

        # Get embeddings in batches
        texts = df["concatenated_text"].tolist()
        embeddings = get_embeddings_batched(
            texts,
            client,
            config["openrouter"]["model"]
        )

        # Cache embeddings
        print(f"Saving embeddings to {embeddings_path}...")
        np.save(embeddings_path, embeddings)

    print(f"Embeddings shape: {embeddings.shape}")

    # Save metadata CSV
    print(f"Saving metadata to {metadata_path}...")
    metadata_df = df[["SOC 2020 Unit Group", "SOC 2020 Group Title", "major_group", "concatenated_text"]].copy()
    metadata_df.columns = ["soc_code", "title", "major_group", "concatenated_text"]
    metadata_df.to_csv(metadata_path, index=False)

    # Apply UMAP
    print("Applying UMAP dimensionality reduction...")
    reducer = umap.UMAP(
        n_neighbors=config["umap"]["n_neighbors"],
        min_dist=config["umap"]["min_dist"],
        metric=config["umap"]["metric"],
        random_state=42
    )
    embedding_2d = reducer.fit_transform(embeddings)

    # Major group labels for legend
    major_group_names = {
        "1": "1: Managers, directors, senior officials",
        "2": "2: Professional occupations",
        "3": "3: Associate professional occupations",
        "4": "4: Administrative and secretarial",
        "5": "5: Skilled trades",
        "6": "6: Caring, leisure, service",
        "7": "7: Sales and customer service",
        "8": "8: Process, plant, machine operatives",
        "9": "9: Elementary occupations"
    }

    # Create visualization dataframe
    viz_df = pd.DataFrame({
        "x": embedding_2d[:, 0],
        "y": embedding_2d[:, 1],
        "soc_code": df["SOC 2020 Unit Group"].values,
        "title": df["SOC 2020 Group Title"].values,
        "major_group": df["major_group"].map(major_group_names).values,
        "description": df["Group Description"].str[:200].fillna("").values + "..."
    })

    # Create Plotly figure
    print("Creating visualization...")
    fig = px.scatter(
        viz_df,
        x="x",
        y="y",
        color="major_group",
        hover_data={"soc_code": True, "title": True, "description": True, "x": False, "y": False},
        title="SOC 2020 Unit Groups - Vector Embedding Visualization (UMAP)",
        labels={"major_group": "Major Group"},
        category_orders={"major_group": [major_group_names[str(i)] for i in range(1, 10)]}
    )

    fig.update_traces(marker=dict(size=8, opacity=0.7))
    fig.update_layout(
        width=1200,
        height=800,
        hoverlabel=dict(bgcolor="white", font_size=12),
        legend=dict(
            yanchor="top",
            y=0.99,
            xanchor="left",
            x=1.02
        )
    )

    # Save HTML
    print(f"Saving visualization to {html_path}...")
    fig.write_html(html_path)

    print(f"\nDone! Open {html_path} in your browser to view the visualization.")


if __name__ == "__main__":
    main()
