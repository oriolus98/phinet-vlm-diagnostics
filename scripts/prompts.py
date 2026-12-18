"""
Every prompt set used in the project, keyed by CLASS NAME (never by
position), so a prompt can never be paired with the wrong folder.

  table4         : prompts in the paper's Table 4. Used by TIPSv2 and OpenCLIP
                   everywhere, and by SigLIP models in combined prototypes
                   and Tip-Adapter.
  siglip_thisis  : zero-shot prompts of siglip_zero_shot_v2_longer_prompts.py
                   (siglip_base, siglip2_*): "this is ..." prefix and a
                   different spalling wording.
  siglip_short   : siglip_zero_shot.py short prompts (siglip_400M, 16 tokens)
  descriptive    : alternative prompts from earlier experiments
                   (physical description of spalling, "contains" for components)
"""

TABLE4 = {
    "task1": {
        "pixel": "a close-up photo of a structural surface showing texture or damage detail",
        "object": "a mid-range photo of a structural component like a column, a beam or a wall",
        "structure": "a photo of an entire building or structure from a distance",
    },
    "task2": {
        "damaged": "a photo of a damaged structure",
        "unharmed": "a photo of an undamaged structure",
    },
    "task3": {
        "non_spalling": "a photo of a damaged structure without spalling",
        "spalling": "a photo of a damaged structure with spalling",
    },
    "task4": {
        "other": "a photo of a concrete, masonry or wood structure",
        "steel": "a photo of a steel structure",
    },
    "task5": {
        "global": "a photo of a completely collapsed building reduced to rubble",
        "partial": "a photo of a building where part of the structure has collapsed while the rest stands",
        "none": "a photo of a building that is undamaged or only slightly damaged, but still has a fully standing structure",
    },
    "task6": {
        "beam": "a photo of a beam",
        "column": "a photo of a column",
        "other": "a photo of a secondary structural component",
        "wall": "a photo of a wall",
    },
    "task7": {
        "heavy": "a photo of a severely damaged structural component approaching failure",
        "minor": "a photo of a structural component with small narrow cracks on the surface",
        "moderate": "a photo of a structural component with wide cracks and visible spalling",
        "undamaged": "a photo of a structural component with no visible damage",
    },
    "task8": {
        "combined": "a photo of a structural component with irregular cracks and heavy spalling",
        "flexural": "a photo of a structural component with horizontal or vertical cracks at component edges",
        "shear": "a photo of a structural component with diagonal cracks forming X or V patterns",
        "undamaged": "a photo of a structural component with no visible damage or cracks",
    },
}

# "this is " + table4, except the spalling wording
SIGLIP_THISIS = {t: {c: "this is " + p for c, p in d.items()} for t, d in TABLE4.items()}
SIGLIP_THISIS["task3"] = {
    "non_spalling": "this is a photo of a structure without spalling",
    "spalling": "this is a photo of a structure with spalling",
}

SIGLIP_SHORT = {
    "task1": {
        "pixel": "close-up photo of a structural surface showing texture or damage detail",
        "object": "mid-range photo of a structural component like a column or wall",
        "structure": "a photo of an entire building or structure from a distance",
    },
    "task2": TABLE4["task2"],
    "task3": {
        "non_spalling": "a photo of a structure without spalling",
        "spalling": "a photo of a structure with spalling",
    },
    "task4": TABLE4["task4"],
    "task5": {
        "global": "a photo of a completely collapsed building reduced to rubble",
        "partial": "a building where part of the structure collapsed while the rest stands",
        "none": "a photo of a building with minor damage but fully standing structure",
    },
    "task6": TABLE4["task6"],
    "task7": {
        "heavy": "a photo of a severely damaged structural component approaching failure",
        "minor": "a structural component with small narrow cracks on the surface",
        "moderate": "a structural component with wide cracks and visible spalling",
        "undamaged": "a photo of a structural component with no visible damage",
    },
    "task8": {
        "combined": "a structural component with irregular cracks and heavy spalling",
        "flexural": "a structural component with horizontal or vertical cracks at component edges",
        "shear": "structural component with diagonal cracks forming X or V patterns",
        "undamaged": "a photo of a structural component with no visible damage or cracks",
    },
}

# exactly as in tip_adapter_siglip400M.py (published Tip-Adapter, siglip_400M):
# a mix of short prompts, Table 4 prompts (task3, task8; task8 truncated at
# 16 tokens) and one stray "this is" prefix (task5 global). Kept only to
# reproduce the published numbers.
SIGLIP400M_TA = {
    "task1": SIGLIP_SHORT["task1"],
    "task2": TABLE4["task2"],
    "task3": TABLE4["task3"],
    "task4": TABLE4["task4"],
    "task5": {
        "global": "this is a photo of a completely collapsed building reduced to rubble",
        "partial": "a building where part of the structure collapsed while the rest stands",
        "none": "a photo of a building with minor damage but fully standing structure",
    },
    "task6": TABLE4["task6"],
    "task7": SIGLIP_SHORT["task7"],
    "task8": TABLE4["task8"],
}

DESCRIPTIVE = {
    "task3": {
        "non_spalling": "a photo of a concrete surface with no loss of material or detached fragments",
        "spalling": "a photo of a concrete surface with fragments breaking off and exposed material underneath",
    },
    "task6": {
        "beam": "a photo that contains a beam",
        "column": "a photo that contains a column",
        "wall": "a photo that contains a wall",
        "other": "a photo that contains stairs, joints or non structural building elements",
    },
}

PROMPT_SETS = {
    "table4": TABLE4,
    "siglip_thisis": SIGLIP_THISIS,
    "siglip_short": SIGLIP_SHORT,
    "descriptive": DESCRIPTIVE,
    "siglip400m_ta": SIGLIP400M_TA,
}

# sets that only exist to reproduce a published result; not a prompt variant
# worth reporting in the sensitivity analysis
REPRODUCTION_ONLY = {"siglip400m_ta"}

# prompt set behind each model's PUBLISHED zero-shot result
PAPER_ZS_SET = {
    "siglip_400M": "siglip_short",
    "siglip_base": "siglip_thisis",
    "siglip2_86M": "siglip_thisis",
    "siglip2_400M": "siglip_thisis",
    "siglip2_giant": "siglip_thisis",
}  # all others: table4


def paper_zs_set(model):
    return PAPER_ZS_SET.get(model, "table4")
