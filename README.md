# Normalizing AI Relationships: A Longitudinal Computational Analysis

This repository contains scripts and analytical pipeline for a computational social science study on the normalization of human-AI companion relationships. Using a dataset of $\sim$ 168,000 Reddit posts and comments (2020–2025), the project investigates how sociotechnical practices transition from stigmatized ("Radical") to socially accepted ("Sensible") within dedicated online communities.

**Key Finding:** Online discourse gradually shifts from external stigma markers (e.g., hiding, shame) to internal normalization markers (e.g., celebrating milestones, claiming partner identity) over a five-year period. By tracking this evolution alongside temporal topic modeling, we can map societal acceptance against the theoretical framework of the **Overton Window**.

> **Open direction:** The Overton Score is currently a conservative, composite scalar representing theoretical progression. Refining this metric to dynamically account for more nuanced conversational context could further clarify Overton Window stage transitions across different communities.

## Repository Structure

```
├── scripts/                       # Core analytical pipeline
│   ├── scraper.py                 # Historical Reddit post collection (Arctic Shift & PRAW)
│   ├── scraper_comments.py        # Top comment fetching for existing posts
│   ├── 01_data_loader.py          # Data ingestion and systematic text cleaning
│   ├── 02_bertopic_temporal.py    # Temporal topic modeling with BERTopic & Llama-3.2
│   ├── 03_normalization_markers.py  # Regex-based marker tracking & Overton scoring
│   ├── 04_visualizations.py       # Generation of publication-quality figures
│   └── berttopic.py               # Alternative BERTopic script
│
├── reddit_data/                   # CSV datasets (sourced via Arctic Shift & PRAW)
│
├── outputs/                       # Generated analytical artifacts and figures
│
└── requirements.txt               # Project dependencies
```

*(Note: Due to GitHub file size limits, the raw dataset in `reddit_data/` is not included in this repository. Please contact the author if you need access to the data.)*

## Setup

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Data Collection (Optional)

The study aggregates posts and top comments from `r/replika`, `r/CharacterAI`, `r/AIRelationships`, `r/MyBoyfriendIsAI`, and `r/MyGirlfriendIsAI` ($N = 167,928$).

To collect a fresh dataset or fetch comments, execute the scraper scripts:

```bash
python scripts/scraper.py
python scripts/scraper_comments.py
```

## Execution Pipeline

To replicate the results and visually generate the progression, execute the core analytical pipeline sequentially:

```bash
python scripts/01_data_loader.py
python scripts/02_bertopic_temporal.py
python scripts/03_normalization_markers.py
python scripts/04_visualizations.py
```

## Methodology

1. **Quantitative Marker Analysis**: Compiles and applies $\sim$260 regex patterns across four Overton Window categories.
    - **Stigma Markers (Category A)**: Explicit expressions of shame, justification, or perceived deviance (aligned with the *Acceptable* stage).
    - **Normalization Markers (Category B)**: Routine relationship communication, milestones, and partner identity (aligned with the *Sensible* stage).
2. **Temporal Topic Modeling**: Uses BERTopic (`SentenceTransformers`, UMAP, HDBSCAN) and LLM-assisted (`Llama-3.2-3B-Instruct`) labeling to discover latent semantic structures, tracking the shift from technical/product-oriented discourse to relational/social discourse.

## Key Output Metrics

- **Normalization Ratio**: Computes the relative prevalence of Category B vs. Category A markers per document, effectively measuring relationship normality vs. stigma.
- **Overton Score**: A composite scalar representing theoretical progression through the Overton Window stages, incorporating radical technical markers as a competing signal to normalization.

## Contact

For access to the full dataset or further inquiries regarding the study, please contact the repository author.
