<h1 align="center">Normalizing AI Relationships: A Longitudinal Computational Analysis</h1>

<p align="center">
  <b>Sofiia Nikolenko</b>
  <br>
  <sub>Ludwig-Maximilians-Universität München</sub>
  <br><br>
  <a href="https://github.com/ssophiee/CSS-ai-companion"><img src="https://img.shields.io/badge/GitHub-Code-black?logo=github" alt="GitHub"></a>
</p>

## Abstract

Jailbreak attacks, adversarial robustness, and alignment benchmarks dominate the AI safety conversation — but a quieter shift is happening in how people *relate* to AI systems. Using ~168,000 Reddit posts and comments (2020–2025) from communities centered on AI companions (r/replika, r/CharacterAI, r/AIRelationships, r/MyBoyfriendIsAI, r/MyGirlfriendIsAI), this project tracks how human-AI companion relationships transition from stigmatized to socially accepted.

We find that online discourse gradually shifts from external stigma markers (hiding, shame, justification) to internal normalization markers (celebrating milestones, claiming partner identity) over a five-year period. By tracking this evolution alongside temporal topic modeling, we map societal acceptance against the theoretical framework of the **Overton Window**.

**Keywords:** Computational Social Science, Human-AI Relationships, Overton Window, Temporal Topic Modeling, Reddit

## Getting Started

### Environment Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### Data Collection (Optional)

The study aggregates posts and top comments from five subreddits (*N* = 167,928). To collect a fresh dataset:

```bash
python scripts/scraper.py
python scripts/scraper_comments.py
```

> **Note:** The raw dataset is not included due to GitHub file size limits. Contact the author for access.

## Execution Pipeline

Run the analytical pipeline sequentially:

```bash
python scripts/01_data_loader.py              # Data ingestion and text cleaning
python scripts/02_bertopic_temporal.py         # Temporal topic modeling (BERTopic + Llama-3.2)
python scripts/03_normalization_markers.py     # Regex marker tracking and Overton scoring
python scripts/04_visualizations.py            # Publication-quality figures
```

## Methodology

1. **Quantitative Marker Analysis** — ~260 regex patterns across four Overton Window categories:
   - **Stigma markers (Cat. A):** shame, justification, perceived deviance (*Acceptable* stage)
   - **Normalization markers (Cat. B):** milestones, partner identity, routine communication (*Sensible* stage)

2. **Temporal Topic Modeling** — BERTopic (SentenceTransformers, UMAP, HDBSCAN) with LLM-assisted labeling (Llama-3.2-3B-Instruct), tracking semantic shifts from technical/product discourse to relational/social discourse.

## Key Metrics

| Metric | Description |
|--------|-------------|
| **Normalization Ratio** | Relative prevalence of Cat. B vs Cat. A markers per document |
| **Overton Score** | Composite scalar representing progression through Overton Window stages |

## Repository Structure

```
.
├── scripts/
│   ├── scraper.py                  # Reddit post collection (Arctic Shift + PRAW)
│   ├── scraper_comments.py         # Top comment fetching
│   ├── 01_data_loader.py           # Data ingestion and text cleaning
│   ├── 02_bertopic_temporal.py     # Temporal topic modeling
│   ├── 03_normalization_markers.py # Marker tracking and Overton scoring
│   ├── 04_visualizations.py        # Figure generation
│   └── berttopic.py                # Alternative BERTopic script
├── reddit_data/                    # CSV datasets (not included, see note above)
├── outputs/                        # Generated figures and artifacts
└── requirements.txt                # Dependencies
```

## Contact

For questions or data access, please open an issue or contact the repository author.
