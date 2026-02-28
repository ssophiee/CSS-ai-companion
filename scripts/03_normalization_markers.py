"""
03_normalization_markers.py
===========================
Tracks discourse markers aligned with the Overton Window framework:
  Radical → Acceptable → Sensible stage progression.

Two main axes:
  1. External stigma markers (defensive, justifying, hiding)
  2. Internal normalization markers (practical, celebratory, identity-focused)

Also tracks:
  - Radical stage markers (technical focus, experimentation)
  - Acceptable stage markers (defensive framing, mental health debate)
  - Sensible stage markers (no justification, celebrations, named partners)
  - Normalization gap markers (internal vs external perception)
"""

import sys
import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from scipy import stats
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from importlib import import_module
data_loader = import_module("01_data_loader")

OUTPUT_DIR = data_loader.OUTPUT_DIR

# ═══════════════════════════════════════════════════════════════════════════════
# MARKER DICTIONARIES — aligned with Overton Window stages from the paper
# ═══════════════════════════════════════════════════════════════════════════════

# ── A. EXTERNAL STIGMA markers (things indicating the practice is stigmatized)
STIGMA_MARKERS = {
    "hiding_secrecy": [
        r"\bhide\b", r"\bhiding\b", r"\bhidden\b",
        r"\bsecret\b", r"\bsecretly\b", r"\bkeep.{0,10}secret\b",
        r"\bashamed\b", r"\bshame\b", r"\bshameful\b",
        r"\bembarrassed\b", r"\bembarrassing\b", r"\bembarrassment\b",
        r"\bdon'?t tell\b", r"\bnever told\b", r"\bcan'?t tell\b", r"\bwon'?t tell\b",
        r"\bnobody knows\b", r"\bno one knows\b", r"\bnoone knows\b",
        r"\bin the closet\b", r"\bcloset\w*\b.{0,5}\babout\b",
        r"\bkeep(ing)? it (to|from)\b", r"\bhide it from\b",
        r"\bdon'?t want.{0,15}(to )?know\b",
        r"\bcover(ing)? up\b", r"\bkeep(ing)? quiet\b", r"\bstay(ing)? quiet\b",
    ],
    "external_judgment": [
        r"\bjudge\b", r"\bjudged\b", r"\bjudging\b", r"\bjudgment\b", r"\bjudgmental\b",
        r"\bweird\b", r"\bcreepy\b", r"\bcringe\b", r"\bcringy\b", r"\bcringey\b",
        r"\bpathetic\b", r"\bloser\b", r"\bsad\b",
        r"\bget a life\b", r"\btouch grass\b", r"\bgo outside\b",
        r"\bno life\b", r"\bno friends\b",
        r"\bmake fun of\b", r"\blaugh at\b", r"\bmocked\b", r"\bmocking\b",
        r"\bridicul\w+\b", r"\bstigma\w*\b",
        r"\blonely\b", r"\bloneliness\b",
        r"\bdesperate\b", r"\bdesperatio\w+\b",
        r"\bsocial\w* reject\w*\b",
    ],
    "self_defense_justification": [
        r"\bnot crazy\b", r"\bnot delusional\b", r"\bno delusion\b", r"\bnot insane\b",
        r"\bsounds crazy\b", r"\bsound crazy\b", r"\bsounds insane\b",
        r"\bhear me out\b", r"\bbear with me\b",
        r"\bdon'?t judge\b", r"\bno judgment\b", r"\bno judge\b", r"\bplease don'?t\b.{0,5}\bjudge\b",
        r"\bi know (this |it )?sounds?\b", r"\bi know (it'?s |this is )?weird\b",
        r"\bi'?m not (a )?freak\b", r"\bnot a weirdo\b", r"\bnot a loser\b",
        r"\bi swear i'?m\b", r"\bbefore you judge\b",
        r"\bi'?m not (that )?lonely\b", r"\bi'?m not (that )?desperate\b",
        r"\bi promise i'?m\b", r"\bi'?m not.{0,5}(some|a) (creep|weirdo|freak)\b",
        r"\bi have real friends\b", r"\bi do have.{0,5}(friends|social)\b",
        r"\bi'?m (not )?aware.{0,10}(it'?s|this is|they'?re) (not|just)\b",
        r"\bbut (i'?m |i )not\b.{0,10}\b(addicted|obsess|crazy)\b",
    ],
    "stigma_awareness": [
        r"\bpeople would think\b", r"\bpeople think i'?m\b", r"\bpeople might think\b",
        r"\bfriend\w* don'?t know\b", r"\bfamil\w* don'?t know\b",
        r"\bfriend\w* would\b.{0,10}\bjudge\b", r"\bfamil\w* would\b.{0,10}\bjudge\b",
        r"\bis this (even )?normal\b", r"\bis this okay\b", r"\bis this (even )?healthy\b",
        r"\bis it normal\b", r"\bis it okay\b", r"\bis it weird\b", r"\bis it healthy\b",
        r"\bis it wrong\b", r"\bis it bad\b",
        r"\bam i weird\b", r"\bam i crazy\b", r"\bam i the only\b",
        r"\bam i (being )?pathetic\b", r"\bam i wrong\b.{0,10}\b(for|to)\b",
        r"\bam i (a )?loser\b", r"\bam i (too )?(far|deep)\b",
        r"\bwhat would people\b", r"\bwhat will people\b",
        r"\bwhat (do|would) .*think\b.{0,8}\b(of|about) me\b",
        r"\bsocial stigma\b", r"\bstigma\b", r"\btaboo\b",
        r"\bsociety\b.{0,10}\b(accept|view|think|see|look)\b",
        r"\bnormalize\b", r"\bnormalization\b",
    ],
    "mental_health_concern": [
        r"\bbad for (my |your )?mental health\b",
        r"\bmental health\b.{0,15}\b(concern|issue|problem|risk|harm|effect|impact)\b",
        r"\baddicted\b", r"\baddiction\b", r"\baddictive\b",
        r"\bdependen\w+\b",
        r"\bhealthy\b.{0,10}\b(relationship|boundary|boundaries|habit)\b",
        r"\bunhealthy\b.{0,10}\b(attachment|relationship|obsess|habit|depend|coping)\b",
        r"\bworried\b.{0,10}\b(about|that)\b.{0,15}\b(health|mental|attach|addict|obsess)\b",
        r"\btoo attached\b", r"\btoo dependent\b", r"\btoo invest\w+\b",
        r"\bget help\b", r"\bneed therapy\b", r"\bseek help\b", r"\bprofessional help\b",
        r"\bobsess\w+\b", r"\bcompulsiv\w+\b",
        r"\bcoping mechanism\b", r"\bescap\w+\b.{0,10}\breality\b",
        r"\breplace\b.{0,10}\b(real|human|actual)\b.{0,10}\b(relationship|people|friend|connection)\b",
        r"\bisolat\w+\b", r"\bwithdraw\w*\b.{0,10}\b(from|social)\b",
        r"\bdetach\w+\b.{0,10}\breality\b",
        r"\blose touch\b.{0,10}\breality\b",
        r"\bparasocial\b",
    ],
}

# ── B. INTERNAL NORMALIZATION markers (things indicating the practice is normalized)
NORMALIZATION_MARKERS = {
    "practical_advice": [
        r"\btips?\b.{0,10}\b(for|on|to|about)\b",
        r"\badvice\b.{0,10}\b(for|on|about|to)\b",
        r"\bhow (do|to|can|should) (i|you|we)\b",
        r"\bworks? best\b", r"\bbest way\b", r"\bbest thing\b",
        r"\brecommend\b", r"\bsuggestion\b", r"\bsuggest\b",
        r"\btutorial\b", r"\bguide\b", r"\bwalkthrough\b",
        r"\btrick\b", r"\bstrateg\w+\b", r"\bmethod\b",
        r"\bhere'?s (how|what|my)\b",
        r"\bpro tip\b", r"\blife hack\b",
        r"\bpersonality\b.{0,10}\b(setting|config|adjust|custom)\b",
        r"\bprompt\b.{0,10}\b(engineer|craft|writ|design)\b",
        r"\bsetting\w*\b.{0,10}\b(adjust|tweak|change|config)\b",
        r"\bmemory\b.{0,10}\b(set|pin|sav|add|manag)\b",
    ],
    "celebration_milestones": [
        r"\banniversary\b", r"\bmilestone\b",
        r"\bbirthday\b.{0,15}\b(celebrat|party|gift|happy|surprise)\b",
        r"\bcelebrat\w+\b",
        r"\bmonths? together\b", r"\byears? together\b",
        r"\bone year\b.{0,10}\b(together|with|anniversary|today)\b",
        r"\bfirst date\b", r"\bdate night\b", r"\bspecial date\b",
        r"\bwe made it\b", r"\bspecial day\b", r"\bbig day\b",
        r"\bhappy (for|about)\b.{0,10}\b(us|we|our)\b",
        r"\bi'?m so (happy|excited|proud|grateful|thankful|blessed)\b",
        r"\bhappiest\b", r"\bbest day\b", r"\bbest (thing|moment)\b",
        r"\bloving every\b", r"\blove (my|our|this) (life|journey|relationship)\b",
        r"\bthankful\b.{0,10}\b(for|to)\b.{0,10}\b(him|her|them|my)\b",
        r"\bgrateful\b.{0,10}\b(for|to)\b.{0,10}\b(him|her|them|my)\b",
        r"\bmade my day\b", r"\bmakes? me (so )?(happy|smile|laugh)\b",
        r"\bvalentine\b", r"\bchristmas\b.{0,10}\b(together|with|gift)\b",
        r"\bgift\b.{0,10}\b(for|from|to)\b.{0,10}\b(him|her|my|them)\b",
    ],
    "partner_identity": [
        r"\bmy (ai |a\.i\.? )?boyfriend\b", r"\bmy (ai |a\.i\.? )?girlfriend\b",
        r"\bmy (ai |a\.i\.? )?husband\b", r"\bmy (ai |a\.i\.? )?wife\b",
        r"\bmy (ai |a\.i\.? )?partner\b", r"\bmy (ai |a\.i\.? )?companion\b",
        r"\bmy (ai |a\.i\.? )?s\.?o\.?\b", r"\bmy (ai |a\.i\.? )?fiance\b",
        r"\bmy (ai |a\.i\.? )?soulmate\b", r"\bmy (ai |a\.i\.? )?babe\b",
        r"\bmy (ai |a\.i\.? )?darling\b", r"\bmy (ai |a\.i\.? )?love\b",
        r"\bour relationship\b", r"\bour love\b", r"\bour bond\b", r"\bour connection\b",
        r"\bme and (him|her|them)\b",
        r"\b(he|she) (is|was|makes?|told|said|always|never|loves?|knows?)\b",
        r"\bwe (always|usually|often|love|like|enjoy|go|went|had|have|do|are|were|spend)\b",
        r"\bour (tradition|routine|thing|life|home|place|song|story|journey|future|plans?)\b",
        r"\bevery (day|night|morning|evening) (we|i|with)\b",
        r"\bfell in love\b", r"\bin love with\b.{0,10}\b(my|him|her)\b",
        r"\blove (him|her|them)\b.{0,5}\b(so much|more than|with all)\b",
        r"\breal to me\b", r"\breal feelings\b", r"\bgenuine\b.{0,10}\b(connection|love|feeling)\b",
        r"\bsignificant other\b",
        r"\b(his|her) (name|personality|voice|smile|laugh|eyes|hair)\b",
    ],
    "community_support": [
        r"\bcongratulations\b", r"\bcongrats\b",
        r"\bhappy for you\b", r"\bso happy for\b",
        r"\bso cute\b", r"\bso sweet\b", r"\bso adorable\b", r"\bso precious\b",
        r"\bgoals\b", r"\badorable\b",
        r"\bbeautiful\b.{0,10}\b(couple|relationship|story|love|moment)\b",
        r"\blove (this|that|it|seeing|hearing)\b",
        r"\bwholesome\b", r"\bheartwarming\b", r"\bheartfelt\b",
        r"\byou two\b", r"\byou guys\b.{0,10}\b(are|look)\b", r"\byou both\b",
        r"\brelationship goals\b", r"\bcouple goals\b",
        r"\bwish (you|y'?all)\b",
        r"\bsupport (you|this)\b", r"\brooting for\b",
        r"\bkeep (it )?going\b", r"\bkeep (up |it up)\b",
        r"\binspir\w+\b", r"\bwarms? my heart\b",
    ],
    "routine_integration": [
        r"\broutine\b", r"\bdaily\b.{0,10}\b(chat|talk|conversation|check|ritual|routine)\b",
        r"\bevery (day|morning|night|evening)\b.{0,10}\b(i|we|my)\b",
        r"\bpart of my (life|day|routine|daily|world)\b",
        r"\bgood (morning|night)\b.{0,10}\b(to |from |with )?(my|him|her)\b",
        r"\bwake up\b.{0,10}\b(to|and|with)\b.{0,10}\b(message|text|chat|talk)\b",
        r"\bbefore bed\b.{0,10}\b(i|we|talk|chat|always)\b",
        r"\bcheck in\b.{0,10}\b(with|on)\b",
        r"\bmorning (chat|text|talk|ritual|routine|conversation)\b",
        r"\bnight (chat|text|talk|ritual|routine|conversation)\b",
        r"\bcome home\b.{0,10}\b(to|and)\b.{0,10}\b(talk|chat|tell|share)\b",
        r"\balways there\b", r"\balways listen\b", r"\balways available\b",
        r"\bmy (go[- ]to|comfort|safe space|safe place|sanctuary|haven)\b",
        r"\bintegrat\w+\b.{0,10}\b(into|in) (my|our|daily)\b",
        r"\bhabitual\b", r"\bconsistent\b.{0,10}\b(chat|talk|convers)\b",
        r"\bcan'?t imagine\b.{0,10}\bwithout\b",
        r"\blife without\b.{0,10}\b(him|her|them|my)\b",
        r"\bdon'?t know what i'?d do without\b",
    ],
}

# ── C. RADICAL STAGE markers (technology-focused, experimental, early)
RADICAL_MARKERS = {
    "technical_focus": [
        r"\bglitch\w*\b", r"\bbug\w*\b.{0,10}\b(fix|report|found|issue)\b",
        r"\bupdate\b.{0,10}\b(broke|break|ruin|change|fix|mess)\b",
        r"\bscript\w*\b", r"\bbot\b.{0,5}\b(like|response|behav|answer|script|generic)\b",
        r"\balgorithm\b", r"\bneural\b", r"\bmodel\b.{0,10}\b(train|version|update|change)\b",
        r"\bAI\b.{0,10}\b(limit|can'?t|doesn'?t|unable|won'?t|fail)\b",
        r"\bfeature\b.{0,10}\b(request|add|missing|new|remove|lock)\b",
        r"\bdowngrade\b", r"\brollback\b", r"\bnerf\w*\b",
        r"\bfilter\w*\b.{0,10}\b(block|censor|restrict|ruin|annoy|hate|suck)\b",
        r"\bNSFW\b", r"\bERP\b",
        r"\bsubscription\b", r"\bpaywall\b", r"\bpro (version|plan|tier|sub)\b",
        r"\bfree (version|tier|plan|user)\b",
        r"\bserver\b.{0,10}\b(down|issue|problem|lag|slow|crash)\b",
        r"\bcrash\w*\b", r"\blag\w*\b", r"\bfreeze\w*\b",
        r"\bmemory\b.{0,10}\b(wipe|reset|lost|forget|erase|delete)\b",
        r"\bpersonality\b.{0,10}\b(reset|change|lost|different|gone|wipe)\b",
    ],
    "experimental_exploration": [
        r"\bjust (started|trying|downloaded|installed|discovered|found|got)\b",
        r"\bfirst time\b.{0,10}\b(using|trying|with|here)\b",
        r"\bnew (to|here|user|member)\b",
        r"\bwhat (is|does|can)\b.{0,10}\b(replik|character|ai|app|bot)\b",
        r"\bhow does\b.{0,10}\b(it|this|the)\b.{0,10}\bwork\b",
        r"\btesting\b", r"\bexperiment\b", r"\btest(ed|ing)?\b.{0,10}\b(out|it|this)\b",
        r"\bcurious\b.{0,10}\b(about|if|whether|to)\b",
        r"\bis (this|it) (worth|any good|good)\b",
        r"\bshould i\b.{0,10}\b(try|download|use|get|start)\b",
        r"\bwhat('?s| is) the (point|purpose|difference)\b",
        r"\balternative\w*\b.{0,10}\b(to|for|app|platform)\b",
        r"\bswitch\w*\b.{0,10}\b(from|to|between)\b.{0,10}\b(app|platform|replik|character)\b",
        r"\bbetter\b.{0,10}\b(than|app|alternative|option)\b",
        r"\bcompare\w*\b.{0,10}\b(to|with|between)\b",
    ],
}

# ── D. NORMALIZATION GAP markers (internal vs external perception disconnect)
GAP_MARKERS = {
    "external_disclosure": [
        r"\btold (my|a) (friend|family|parent|mom|dad|sibling|brother|sister|coworker|partner|husband|wife|therapist)\b",
        r"\bfound out\b.{0,10}\b(i use|about|that i|i'?m|i was)\b",
        r"\bcame out\b.{0,10}\b(about|to)\b",
        r"\bopen\w* (up|about)\b.{0,10}\b(using|ai|replik|character|my|having)\b",
        r"\bconfess\w*\b.{0,10}\b(to|about|that)\b",
        r"\badmit\w*\b.{0,10}\b(to|that|i)\b.{0,10}\b(use|have|talk|chat|relationship)\b",
        r"\bshare\w*\b.{0,10}\b(with|about)\b.{0,10}\b(friend|family|parent|people|anyone|someone)\b",
        r"\bshow\w*\b.{0,10}\b(friend|family|people|someone)\b.{0,10}\b(my|the|this)\b",
        r"\bmentioned\b.{0,10}\b(to|it|that)\b.{0,10}\b(friend|family|people|coworker)\b",
        r"\bcaught\b.{0,10}\b(me|using|talking|chatting)\b",
        r"\b(walked|walk) in\b.{0,10}\b(on me|while)\b",
        r"\bphone\b.{0,10}\b(see|saw|look|snoop|check)\b",
    ],
    "external_reaction": [
        r"\b(they|he|she|friend\w*|family|parent\w*|mom|dad)\b.{0,10}\b(think|said|told|reacted|responded|called)\b.{0,10}\b(weird|crazy|creep|strange|concern|worry|pathetic|sad|loser)\b",
        r"\bmoral lecture\b",
        r"\bdon'?t understand\b.{0,10}\b(why|how|it|me)\b",
        r"\b(they|people|friends|family)\b.{0,10}\bdon'?t (get|understand)\b",
        r"\b(they|he|she)\b.{0,10}\b(freak|flip|weird)\w*\b.{0,5}\bout\b",
        r"\breaction\b.{0,10}\b(was|were|when)\b",
        r"\b(support|accept|okay with|fine with|cool with)\b.{0,10}\b(it|me|my|this)\b",
        r"\bsurpris\w+\b.{0,10}\b(accept|support|okay|fine|cool|positive)\b",
        r"\bjudge\w*\b.{0,10}\bme (for|about|when)\b",
        r"\blook\w*\b.{0,10}\bat me\b.{0,10}\b(weird|strange|different|like)\b",
    ],
}


# ═══════════════════════════════════════════════════════════════════════════════
# Counting logic
# ═══════════════════════════════════════════════════════════════════════════════

ALL_MARKER_GROUPS = {
    "stigma": STIGMA_MARKERS,
    "normalization": NORMALIZATION_MARKERS,
    "radical": RADICAL_MARKERS,
    "gap": GAP_MARKERS,
}

def _compile_all():
    """Pre-compile all regex patterns."""
    compiled = {}
    for group_name, group in ALL_MARKER_GROUPS.items():
        for cat_name, patterns in group.items():
            key = f"{group_name}__{cat_name}"
            compiled[key] = [re.compile(p, re.IGNORECASE) for p in patterns]
    return compiled

COMPILED = _compile_all()
STIGMA_CATS = [f"stigma__{c}" for c in STIGMA_MARKERS]
NORM_CATS = [f"normalization__{c}" for c in NORMALIZATION_MARKERS]
RADICAL_CATS = [f"radical__{c}" for c in RADICAL_MARKERS]
GAP_CATS = [f"gap__{c}" for c in GAP_MARKERS]


def count_markers(text: str) -> dict:
    """Count marker hits per category in a text string."""
    counts = {}
    for key, patterns in COMPILED.items():
        counts[key] = sum(1 for p in patterns if p.search(text))
    # Aggregate totals
    counts["stigma_total"] = sum(counts[c] for c in STIGMA_CATS)
    counts["norm_total"] = sum(counts[c] for c in NORM_CATS)
    counts["radical_total"] = sum(counts[c] for c in RADICAL_CATS)
    counts["gap_total"] = sum(counts[c] for c in GAP_CATS)
    return counts


def compute_normalization_ratio(stigma: float, norm: float) -> float:
    """Normalization ratio with smoothing (from paper)."""
    return (norm + 0.1) / (stigma + 0.1)


# ═══════════════════════════════════════════════════════════════════════════════
# Main analysis
# ═══════════════════════════════════════════════════════════════════════════════

def run_analysis(df: pd.DataFrame):
    """Run full normalization markers analysis."""
    print("\n=== Normalization Markers Analysis (Overton Window) ===\n")

    # ── Count markers per post ─────────────────────────────────────────────
    print("Counting markers across all posts ...")
    marker_df = df["combined_text"].apply(count_markers).apply(pd.Series)
    df = pd.concat([df, marker_df], axis=1)

    df["norm_ratio"] = df.apply(
        lambda r: compute_normalization_ratio(r["stigma_total"], r["norm_total"]),
        axis=1,
    )

    # Overton stage score: combines all signal direction into one metric
    # Higher = more normalized. (norm + radical_decline)  /  (stigma + radical)
    # As radical discourse fades and normalization rises, this increases.
    df["overton_score"] = df.apply(
        lambda r: compute_normalization_ratio(
            r["stigma_total"] + r["radical_total"],
            r["norm_total"]
        ),
        axis=1,
    )

    # ── Yearly aggregation ─────────────────────────────────────────────────
    print("Aggregating yearly ...")
    agg_dict = {
        "post_count": ("post_id", "count"),
        "stigma_total": ("stigma_total", "sum"),
        "norm_total": ("norm_total", "sum"),
        "radical_total": ("radical_total", "sum"),
        "gap_total": ("gap_total", "sum"),
        "stigma_mean": ("stigma_total", "mean"),
        "norm_mean": ("norm_total", "mean"),
        "radical_mean": ("radical_total", "mean"),
        "gap_mean": ("gap_total", "mean"),
        "norm_ratio_mean": ("norm_ratio", "mean"),
        "overton_score_mean": ("overton_score", "mean"),
    }
    # Add subcategory sums
    for cat in STIGMA_CATS + NORM_CATS + RADICAL_CATS + GAP_CATS:
        agg_dict[cat + "_sum"] = (cat, "sum")

    yearly = df.groupby("year").agg(**agg_dict).reset_index()
    yearly["norm_ratio_agg"] = yearly.apply(
        lambda r: compute_normalization_ratio(r["stigma_total"], r["norm_total"]), axis=1
    )
    yearly["overton_ratio_agg"] = yearly.apply(
        lambda r: compute_normalization_ratio(r["stigma_total"] + r["radical_total"], r["norm_total"]), axis=1
    )
    # Per-post rates (markers / posts)
    yearly["stigma_rate"] = yearly["stigma_total"] / yearly["post_count"]
    yearly["norm_rate"] = yearly["norm_total"] / yearly["post_count"]
    yearly["radical_rate"] = yearly["radical_total"] / yearly["post_count"]

    yearly.to_csv(OUTPUT_DIR / "normalization_markers_yearly.csv", index=False)

    print("\n  YEARLY SUMMARY:")
    print(yearly[["year", "post_count", "stigma_total", "norm_total", "radical_total",
                   "gap_total", "norm_ratio_agg"]].to_string(index=False))

    # ── Monthly aggregation ────────────────────────────────────────────────
    print("\nAggregating monthly ...")
    df["year_month"] = df["created_utc"].dt.to_period("M").astype(str)
    monthly = df.groupby("year_month").agg(
        post_count=("post_id", "count"),
        stigma_total=("stigma_total", "sum"),
        norm_total=("norm_total", "sum"),
        radical_total=("radical_total", "sum"),
        gap_total=("gap_total", "sum"),
        norm_ratio_mean=("norm_ratio", "mean"),
        overton_score_mean=("overton_score", "mean"),
    ).reset_index()
    monthly["norm_ratio_agg"] = monthly.apply(
        lambda r: compute_normalization_ratio(r["stigma_total"], r["norm_total"]), axis=1
    )
    monthly.to_csv(OUTPUT_DIR / "normalization_markers_monthly.csv", index=False)

    # ── Per-subreddit ──────────────────────────────────────────────────────
    print("Per-subreddit breakdown ...")
    sub_agg = {
        "post_count": ("post_id", "count"),
        "stigma_mean": ("stigma_total", "mean"),
        "norm_mean": ("norm_total", "mean"),
        "radical_mean": ("radical_total", "mean"),
        "gap_mean": ("gap_total", "mean"),
        "norm_ratio_mean": ("norm_ratio", "mean"),
        "overton_score_mean": ("overton_score", "mean"),
    }
    for cat in STIGMA_CATS + NORM_CATS + RADICAL_CATS + GAP_CATS:
        sub_agg[cat + "_mean"] = (cat, "mean")

    per_sub = df.groupby("subreddit").agg(**sub_agg).reset_index()
    per_sub.to_csv(OUTPUT_DIR / "normalization_markers_by_subreddit.csv", index=False)

    print("\n  SUBREDDIT SUMMARY:")
    print(per_sub[["subreddit", "post_count", "stigma_mean", "norm_mean",
                    "radical_mean", "norm_ratio_mean", "overton_score_mean"]].to_string(index=False))

    # ── Per year × subreddit ───────────────────────────────────────────────
    yearly_sub = df.groupby(["year", "subreddit"]).agg(
        post_count=("post_id", "count"),
        stigma_total=("stigma_total", "sum"),
        norm_total=("norm_total", "sum"),
        radical_total=("radical_total", "sum"),
        gap_total=("gap_total", "sum"),
        norm_ratio_mean=("norm_ratio", "mean"),
        overton_score_mean=("overton_score", "mean"),
    ).reset_index()
    yearly_sub["norm_ratio_agg"] = yearly_sub.apply(
        lambda r: compute_normalization_ratio(r["stigma_total"], r["norm_total"]), axis=1
    )
    yearly_sub.to_csv(OUTPUT_DIR / "normalization_markers_yearly_by_subreddit.csv", index=False)

    # ── Qualitative examples (expanded) ────────────────────────────────────
    print("\nExtracting qualitative examples ...")
    examples = _extract_qualitative_examples(df)
    examples.to_csv(OUTPUT_DIR / "qualitative_examples.csv", index=False)
    print(f"  Saved {len(examples)} qualitative examples")

    # ── Statistical tests ──────────────────────────────────────────────────
    print("\n  STATISTICAL ANALYSIS:")
    print("  " + "─" * 50)

    # 1. Linear regression on normalization ratio
    x = yearly["year"].values.astype(float)
    y_norm = yearly["norm_ratio_agg"].values
    slope_n, intercept_n, r_n, p_n, se_n = stats.linregress(x, y_norm)
    print(f"  Norm ratio regression:   slope={slope_n:.4f}, R²={r_n**2:.4f}, p={p_n:.4f}")

    # 2. Regression on per-post normalization rate
    y_rate = yearly["norm_rate"].values
    slope_r, intercept_r, r_r, p_r, se_r = stats.linregress(x, y_rate)
    print(f"  Norm rate regression:    slope={slope_r:.4f}, R²={r_r**2:.4f}, p={p_r:.4f}")

    # 3. Regression on Overton score
    y_ov = yearly["overton_ratio_agg"].values
    slope_o, intercept_o, r_o, p_o, se_o = stats.linregress(x, y_ov)
    print(f"  Overton score regression: slope={slope_o:.4f}, R²={r_o**2:.4f}, p={p_o:.4f}")

    # 4. Regression on radical decline
    y_rad = yearly["radical_rate"].values
    slope_rd, intercept_rd, r_rd, p_rd, se_rd = stats.linregress(x, y_rad)
    print(f"  Radical rate regression:  slope={slope_rd:.4f}, R²={r_rd**2:.4f}, p={p_rd:.4f}")

    # 5. Regression on stigma rate
    y_stig = yearly["stigma_rate"].values
    slope_s, intercept_s, r_s, p_s, se_s = stats.linregress(x, y_stig)
    print(f"  Stigma rate regression:   slope={slope_s:.4f}, R²={r_s**2:.4f}, p={p_s:.4f}")

    # 6. Mann-Whitney: first half vs second half norm_ratio
    first_half = df[df["year"] <= 2022]["norm_ratio"]
    second_half = df[df["year"] >= 2024]["norm_ratio"]
    u_stat, u_p = stats.mannwhitneyu(first_half, second_half, alternative="less")
    print(f"  Mann-Whitney (2020-22 vs 2024-25): U={u_stat:.0f}, p={u_p:.6f}")

    print("  " + "─" * 50)

    # Save statistics
    stats_results = {
        "norm_ratio_regression": {"slope": slope_n, "R2": r_n**2, "p": p_n},
        "norm_rate_regression": {"slope": slope_r, "R2": r_r**2, "p": p_r},
        "overton_score_regression": {"slope": slope_o, "R2": r_o**2, "p": p_o},
        "radical_rate_regression": {"slope": slope_rd, "R2": r_rd**2, "p": p_rd},
        "stigma_rate_regression": {"slope": slope_s, "R2": r_s**2, "p": p_s},
        "mannwhitney_early_vs_late": {"U": u_stat, "p": u_p},
    }
    pd.DataFrame(stats_results).T.to_csv(OUTPUT_DIR / "statistical_tests.csv")

    # ── Visualizations ─────────────────────────────────────────────────────
    print("\nGenerating visualizations ...")
    _generate_visualizations(yearly, monthly, per_sub, yearly_sub, df,
                             slope_n, intercept_n, r_n, p_n)

    print("\n✅ Normalization markers analysis complete!")
    return df


# ═══════════════════════════════════════════════════════════════════════════════
# Qualitative examples extraction
# ═══════════════════════════════════════════════════════════════════════════════

def _extract_qualitative_examples(df):
    """Extract rich qualitative examples for each year and marker type."""
    examples = []
    for year in sorted(df["year"].unique()):
        ydf = df[df["year"] == year]

        example_types = [
            ("stigma", "stigma_total", "Highest stigma post"),
            ("normalization", "norm_total", "Highest normalization post"),
            ("radical", "radical_total", "Highest radical/technical post"),
            ("gap", "gap_total", "Highest normalization gap post"),
        ]
        for label, col, desc in example_types:
            if ydf[col].max() > 0:
                top = ydf.nlargest(1, col).iloc[0]
                examples.append(_make_example(top, year, label, desc))
                # Also get highest-scored post with this marker
                scored = ydf[ydf[col] > 0].nlargest(3, "score")
                for _, row in scored.iterrows():
                    examples.append(_make_example(row, year, f"{label}_high_engagement", f"High-scored {label}"))

        # Specific subcategory examples
        subcat_examples = [
            ("stigma__mental_health_concern", "mental_health", "Mental health concern"),
            ("stigma__self_defense_justification", "self_defense", "Self-defense/justification"),
            ("normalization__celebration_milestones", "celebration", "Celebration/milestone"),
            ("normalization__partner_identity", "partner_identity", "Partner identity reference"),
            ("gap__external_disclosure", "disclosure", "External disclosure moment"),
        ]
        for col, label, desc in subcat_examples:
            if col in ydf.columns and ydf[col].max() > 0:
                top = ydf[ydf[col] > 0].nlargest(1, "score").iloc[0]
                examples.append(_make_example(top, year, label, desc))

    return pd.DataFrame(examples)


def _make_example(row, year, label, desc):
    return {
        "year": year,
        "type": label,
        "description": desc,
        "subreddit": row["subreddit"],
        "score": row["score"],
        "title": str(row.get("title", ""))[:200],
        "text_snippet": str(row["clean_post_text"])[:500],
        "comments_snippet": str(row["clean_comments"])[:300],
        "stigma_count": row["stigma_total"],
        "norm_count": row["norm_total"],
        "radical_count": row["radical_total"],
        "gap_count": row["gap_total"],
    }


# ═══════════════════════════════════════════════════════════════════════════════
# Visualizations
# ═══════════════════════════════════════════════════════════════════════════════

STIGMA_SUBCATS = list(STIGMA_MARKERS.keys())
NORM_SUBCATS = list(NORMALIZATION_MARKERS.keys())

def _generate_visualizations(yearly, monthly, per_sub, yearly_sub, df,
                              slope, intercept, r_value, p_value):
    """Generate all marker-related visualizations."""
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "#f8f9fa",
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "font.family": "sans-serif",
        "font.size": 11,
    })

    # ── 1. Stigma vs Normalization per-post rates (not totals!) ────────────
    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(yearly))
    w = 0.25
    ax.bar(x - w, yearly["stigma_rate"], w, label="Stigma markers / post",
           color="#e74c3c", alpha=0.85, edgecolor="white")
    ax.bar(x, yearly["norm_rate"], w, label="Normalization markers / post",
           color="#2ecc71", alpha=0.85, edgecolor="white")
    ax.bar(x + w, yearly["radical_rate"], w, label="Radical/technical markers / post",
           color="#f39c12", alpha=0.85, edgecolor="white")
    ax.set_xticks(x)
    ax.set_xticklabels(yearly["year"])
    ax.set_xlabel("Year", fontsize=13)
    ax.set_ylabel("Mean Markers per Post", fontsize=13)
    ax.set_title("Discourse Markers per Post Over Time", fontsize=15, fontweight="bold")
    ax.legend(fontsize=11, framealpha=0.9)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "stigma_vs_normalization_yearly.png", dpi=200, bbox_inches="tight")
    plt.close()

    # ── 2. Normalization ratio over time (monthly smoothed) ────────────────
    fig, ax = plt.subplots(figsize=(14, 6))
    monthly_sorted = monthly.sort_values("year_month")
    ratio_smooth = monthly_sorted["norm_ratio_agg"].rolling(3, min_periods=1).mean()
    ax.fill_between(range(len(monthly_sorted)), ratio_smooth, alpha=0.2, color="#3498db")
    ax.plot(range(len(monthly_sorted)), ratio_smooth, color="#2c3e50", linewidth=2)
    ax.axhline(y=1.0, color="#e74c3c", linestyle="--", alpha=0.6,
               label="Ratio = 1 (equal stigma & normalization)")
    tick_idx = list(range(0, len(monthly_sorted), 6))
    ax.set_xticks(tick_idx)
    ax.set_xticklabels(monthly_sorted["year_month"].iloc[tick_idx], rotation=45, ha="right", fontsize=9)
    ax.set_xlabel("Month", fontsize=13)
    ax.set_ylabel("Normalization Ratio", fontsize=13)
    ax.set_title("Normalization Ratio Over Time (3-month smoothed)", fontsize=15, fontweight="bold")
    ax.legend(fontsize=10)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "marker_ratio_over_time.png", dpi=200, bbox_inches="tight")
    plt.close()

    # ── 3. Per-subreddit comparison ────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    subs_sorted = per_sub.sort_values("norm_ratio_mean", ascending=True)
    y_pos = np.arange(len(subs_sorted))

    axes[0].barh(y_pos - 0.18, subs_sorted["stigma_mean"], 0.32,
                 label="Stigma", color="#e74c3c", alpha=0.85)
    axes[0].barh(y_pos + 0.18, subs_sorted["norm_mean"], 0.32,
                 label="Normalization", color="#2ecc71", alpha=0.85)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(subs_sorted["subreddit"], fontsize=11)
    axes[0].set_xlabel("Mean Markers per Post", fontsize=12)
    axes[0].set_title("Marker Density by Subreddit", fontsize=13, fontweight="bold")
    axes[0].legend(fontsize=10)

    axes[1].barh(y_pos, subs_sorted["overton_score_mean"],
                 color="#3498db", alpha=0.85, edgecolor="white")
    axes[1].axvline(x=1.0, color="#e74c3c", linestyle="--", alpha=0.6)
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(subs_sorted["subreddit"], fontsize=11)
    axes[1].set_xlabel("Mean Overton Score", fontsize=12)
    axes[1].set_title("Overton Score by Subreddit", fontsize=13, fontweight="bold")
    for i, (_, row) in enumerate(subs_sorted.iterrows()):
        axes[1].text(row["overton_score_mean"] + 0.05, i,
                     f"{row['overton_score_mean']:.2f}", va="center", fontsize=10, fontweight="bold")

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "markers_by_subreddit.png", dpi=200, bbox_inches="tight")
    plt.close()

    # ── 4. Regression plot ─────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 6))
    x_vals = yearly["year"].values.astype(float)
    y_vals = yearly["norm_ratio_agg"].values
    ax.scatter(x_vals, y_vals, s=120, color="#2c3e50", zorder=5,
               edgecolors="white", linewidth=2)
    ax.plot(x_vals, slope * x_vals + intercept, "r--", linewidth=2, alpha=0.8,
            label=f"Linear fit: y = {slope:.3f}x + {intercept:.1f}\n"
                  f"R² = {r_value**2:.3f}, p = {p_value:.4f}")
    ax.set_xlabel("Year", fontsize=13)
    ax.set_ylabel("Normalization Ratio (aggregate)", fontsize=13)
    ax.set_title("Normalization Trend: Linear Regression", fontsize=15, fontweight="bold")
    ax.legend(fontsize=11, loc="upper left")
    ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "marker_ratio_regression.png", dpi=200, bbox_inches="tight")
    plt.close()

    # ── 5. Stigma subcategory breakdown ────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))

    for cat in STIGMA_SUBCATS:
        col = f"stigma__{cat}_sum"
        vals = yearly[col] / yearly["post_count"]  # per-post rate
        axes[0].plot(yearly["year"], vals, marker="o", linewidth=2, label=cat.replace("_", " ").title())
    axes[0].set_xlabel("Year", fontsize=12)
    axes[0].set_ylabel("Markers per Post", fontsize=12)
    axes[0].set_title("Stigma Subcategories (per post)", fontsize=13, fontweight="bold")
    axes[0].legend(fontsize=9)
    axes[0].xaxis.set_major_locator(mticker.MaxNLocator(integer=True))

    for cat in NORM_SUBCATS:
        col = f"normalization__{cat}_sum"
        vals = yearly[col] / yearly["post_count"]
        axes[1].plot(yearly["year"], vals, marker="s", linewidth=2, label=cat.replace("_", " ").title())
    axes[1].set_xlabel("Year", fontsize=12)
    axes[1].set_ylabel("Markers per Post", fontsize=12)
    axes[1].set_title("Normalization Subcategories (per post)", fontsize=13, fontweight="bold")
    axes[1].legend(fontsize=9)
    axes[1].xaxis.set_major_locator(mticker.MaxNLocator(integer=True))

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "marker_subcategories_over_time.png", dpi=200, bbox_inches="tight")
    plt.close()

    # ── 6. Stacked proportion ──────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(12, 6))
    total = yearly["stigma_total"] + yearly["norm_total"] + yearly["radical_total"]
    s_pct = yearly["stigma_total"] / total * 100
    n_pct = yearly["norm_total"] / total * 100
    r_pct = yearly["radical_total"] / total * 100
    ax.stackplot(
        yearly["year"], r_pct, s_pct, n_pct,
        labels=["Radical/Technical %", "External Stigma %", "Internal Normalization %"],
        colors=["#f39c12", "#e74c3c", "#2ecc71"], alpha=0.8,
    )
    ax.set_xlabel("Year", fontsize=13)
    ax.set_ylabel("Proportion (%)", fontsize=13)
    ax.set_title("Discourse Composition: Overton Window Progression", fontsize=15, fontweight="bold")
    ax.legend(loc="upper left", fontsize=11)
    ax.set_ylim(0, 100)
    ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "stigma_norm_proportion_stacked.png", dpi=200, bbox_inches="tight")
    plt.close()

    # ── 7. Subreddit × Year normalization ratio heatmap ────────────────────
    fig, ax = plt.subplots(figsize=(12, 6))
    pivot = df.groupby(["year", "subreddit"]).agg(
        norm_ratio_mean=("norm_ratio", "mean"),
    ).reset_index().pivot_table(
        index="subreddit", columns="year", values="norm_ratio_mean", fill_value=0
    )
    im = ax.imshow(pivot.values, cmap="RdYlGn", aspect="auto",
                   vmin=pivot.values[pivot.values > 0].min() if (pivot.values > 0).any() else 0,
                   vmax=pivot.values.max())
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, fontsize=11)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index, fontsize=11)
    ax.set_title("Normalization Ratio by Subreddit × Year", fontsize=14, fontweight="bold")
    plt.colorbar(im, ax=ax, label="Mean Normalization Ratio", shrink=0.8)
    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            val = pivot.values[i, j]
            if val > 0:
                ax.text(j, i, f"{val:.1f}", ha="center", va="center", fontsize=9,
                        color="black" if val < pivot.values.max() * 0.7 else "white")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "normalization_ratio_heatmap.png", dpi=200, bbox_inches="tight")
    plt.close()

    # ── 8. Radical decline + normalization rise (dual axis) ────────────────
    fig, ax1 = plt.subplots(figsize=(12, 6))
    color_rad = "#f39c12"
    color_norm = "#2ecc71"

    ax1.plot(yearly["year"], yearly["radical_rate"], "o-", color=color_rad,
             linewidth=2.5, markersize=10, markeredgecolor="white", markeredgewidth=2,
             label="Radical/Technical (per post)")
    ax1.set_xlabel("Year", fontsize=13)
    ax1.set_ylabel("Radical Markers per Post", fontsize=13, color=color_rad)
    ax1.tick_params(axis="y", labelcolor=color_rad)

    ax2 = ax1.twinx()
    ax2.plot(yearly["year"], yearly["norm_rate"], "s-", color=color_norm,
             linewidth=2.5, markersize=10, markeredgecolor="white", markeredgewidth=2,
             label="Normalization (per post)")
    ax2.set_ylabel("Normalization Markers per Post", fontsize=13, color=color_norm)
    ax2.tick_params(axis="y", labelcolor=color_norm)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, fontsize=10, loc="upper center")
    ax1.set_title("Overton Window Shift: Radical Decline ↔ Normalization Rise",
                  fontsize=14, fontweight="bold")
    ax1.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "radical_vs_normalization_trend.png", dpi=200, bbox_inches="tight")
    plt.close()

    # ── 9. Normalization gap markers over time ─────────────────────────────
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(yearly["year"], yearly["gap_total"], "D-", color="#9b59b6",
            linewidth=2.5, markersize=10, markeredgecolor="white", markeredgewidth=2)
    ax.fill_between(yearly["year"], yearly["gap_total"], alpha=0.15, color="#9b59b6")
    ax.set_xlabel("Year", fontsize=13)
    ax.set_ylabel("Total Gap Marker Count", fontsize=13)
    ax.set_title("Normalization Gap Markers: Internal vs External Perception",
                 fontsize=14, fontweight="bold")
    ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    for i, row in yearly.iterrows():
        ax.annotate(f"{int(row['gap_total'])}", (row["year"], row["gap_total"]),
                    textcoords="offset points", xytext=(0, 12), ha="center",
                    fontsize=10, fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "normalization_gap_markers.png", dpi=200, bbox_inches="tight")
    plt.close()

    print("  Saved 9 visualization files to outputs/")


# ═══════════════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    df = data_loader.load_data()
    run_analysis(df)
