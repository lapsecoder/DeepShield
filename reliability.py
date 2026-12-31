"""Post-processing only. The legacy model scores and verdict remain available."""

import math
import os

from scorer import verdict

LABELS = ("Human", "AI")
UNCLEAR = "Inconclusive"


def calibrated(score, params):
    if "slope" in params:
        return 1 / (1 + math.exp(-(params["slope"] * score + params["offset"])))
    import numpy as np

    return float(np.interp(score, params["x"], params["y"]))


def prediction_set(score, q):
    return [label for label, loss in zip(LABELS, (score, 1 - score)) if loss <= q]


def decision(score, labels):
    if len(labels) != 1:
        return UNCLEAR
    return (
        verdict(int(labels[0] == "AI"))
        if (score >= 0.5) == (labels[0] == "AI")
        else UNCLEAR
    )


def compressed_portrait_input(src):
    """Select small JPEGs with quantization close to or stronger than quality 55."""
    tables = getattr(src, "quantization", None) or {}
    luminance = tables.get(0, ())
    return (
        src.format == "JPEG"
        and 128 < max(src.size) < 384
        and len(luminance) == 64
        and sum(luminance) / 64 >= 45
    )


def annotate(result, *, portrait=False, tiny=False, compressed=False):
    mode = os.getenv("DEEPSHIELD_RELIABILITY", "diagnostics")
    if mode == "off" or tiny:
        return result

    wide = result["models"]["Detectra"]
    guard = result["models"]["Guard Small"]
    result["detectorGap"] = abs(wide - guard)
    result["disagree"] = (wide >= 0.5) != (guard >= 0.5)
    if result["verdict"] == UNCLEAR and not result.get("reason"):
        result["reason"] = (
            "The score remains between the decision thresholds after the JPEG check."
        )
    if compressed:
        result["compressionWarning"] = (
            "Strong JPEG compression can hide AI traces. Try scanning the original image."
        )
    if not portrait or (compressed and mode != "jpeg-experiment"):
        return result

    if compressed:
        from jpeg_params import JPEG_PLATT as params
    else:
        from reliability_params import PLATT as params
    score = calibrated(result["ai"], params)
    labels = prediction_set(score, params["q"])
    result["uncertainty"] = {"score": score, "labels": labels, "compressed": compressed}
    if (
        mode == "conformal"
        and result["verdict"] != UNCLEAR
        and decision(score, labels) != result["verdict"]
    ):
        result["reason"] = {
            0: "Neither label fits the portrait reference data closely enough.",
            1: "The portrait check conflicts with the original verdict.",
            2: "The portrait check leaves both labels possible.",
        }[len(labels)]
        result["verdict"] = UNCLEAR
    return result
