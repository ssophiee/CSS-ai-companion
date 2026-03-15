# Normalizing AI Relationships: A Longitudinal Computational Analysis

## TL;DR
This repository contains the codebase, analytical pipeline, and LaTeX manuscript for a computational social science study on the normalization of human-AI companion relationships. Utilizing a dataset of $\sim$168,000 Reddit posts and comments (2020–2025), the project applies custom Regex-based marker tracking and BERTopic temporal topic modeling to map online discourse evolution against the theoretical framework of the **Overton Window**.

---

## Project Overview
The research investigates how sociotechnical practices transition from stigmatized ("Radical") to socially accepted ("Sensible") within dedicated online communities. We quantitatively track the relative prevalence of external stigma markers versus internal normalization markers over a five-year period across five specialized subreddits.

## Repository Structure

*   **`scripts/`**: Core analytical pipeline in Python.
    *   `scraper.py`: Collects historical Reddit posts from specified subreddits using the Arctic Shift API and PRAW.
    *   `scraper_comments.py`: Enhances the collected dataset by fetching top comments for existing posts using PRAW.
    *   `01_data_loader.py`: Ingests raw data and performs systematic text cleaning (HTML decoding, emoji translation, contraction expansion, Unicode normalization).
    *   `02_bertopic_temporal.py`: Implements the temporal topic modeling pipeline utilizing `SentenceTransformers`, UMAP, HDBSCAN, and LLM-assisted (`Llama-3.2-3B-Instruct`) topic labeling.
    *   `03_normalization_markers.py`: Compiles and applies $\sim$260 regex patterns across four Overton Window categories to compute Normalization Ratios and Overton Scores.
    *   `04_visualizations.py`: Generates the regression plots, stacked proportion charts, and temporal heatmaps utilized in the manuscript.
*   **`reddit_data/`**: Directory containing the historical and recent Reddit datasets (CSV format) sourced via Arctic Shift and PRAW. *(Note: Due to GitHub file size limits, the raw dataset is not included in this repository. Please contact the author if you need access to the data.)*
*   **`outputs/`**: Generated analytical artifacts.

## Methodology

1.  **Corpus Generation**: Aggregation of posts and top comments from `r/replika`, `r/CharacterAI`, `r/AIRelationships`, `r/MyBoyfriendIsAI`, and `r/MyGirlfriendIsAI` ($N = 167,928$).
2.  **Quantitative Marker Analysis**: 
    *   **Stigma Markers (Category A)**: Explicit expressions of shame, justification, or perceived deviance (aligned with the *Acceptable* stage).
    *   **Normalization Markers (Category B)**: Routine relationship communication, milestones, and partner identity (aligned with the *Sensible* stage).
3.  **Temporal Topic Modeling**: BERTopic discovers latent semantic structures to track the macro-level shift from technical/product-oriented discourse to relational/social discourse.

## Key Output Metrics
*   **Normalization Ratio**: Computes the relative prevalence of Category B vs. Category A markers per document, effectively measuring relationship normality vs. stigma.
*   **Overton Score**: A conservative, composite scalar representing theoretical progression through the Overton Window stages, incorporating radical technical markers as a competing signal to normalization.

## Pipeline
To replicate the results and visual generation, execute the scripts sequentially:

1. `python scripts/scraper.py` (Optional: To collect fresh dataset)
2. `python scripts/scraper_comments.py` (Optional: To fetch comments for dataset)
3. `python scripts/01_data_loader.py`
4. `python scripts/02_bertopic_temporal.py`
5. `python scripts/03_normalization_markers.py`
6. `python scripts/04_visualizations.py`
