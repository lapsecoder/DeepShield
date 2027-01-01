"""Source statements and input limitations never enter the pixel classifier."""

import io
import json


def workflow_hint(src):
    """Only return a fixed label. Never echo arbitrary prompts or workflow data."""
    if src.format != "PNG":
        return None
    params = src.info.get("parameters")
    if isinstance(params, str) and all(
        field in params[:65536] for field in ("Steps: ", "Sampler: ", "Seed: ")
    ):
        return "diffusion sampler settings"
    prompt = src.info.get("prompt")
    if isinstance(prompt, str) and len(prompt) <= 65536:
        try:
            nodes = json.loads(prompt)
        except (ValueError, RecursionError):
            return None
        if isinstance(nodes, dict) and any(
            isinstance(node, dict)
            and node.get("class_type") in ("KSampler", "KSamplerAdvanced")
            and isinstance(node.get("inputs"), dict)
            for node in nodes.values()
        ):
            return "ComfyUI sampler workflow"
    return None


def summarize_manifest(state, manifest):
    status = {"Valid": "valid", "Trusted": "trusted", "Invalid": "invalid"}.get(
        state, "unavailable"
    )
    result = {"status": status}
    if status not in ("valid", "trusted") or not manifest:
        return result
    claims = set()
    for assertion in manifest.get("assertions", []):
        if assertion.get("label", "").split(".v")[0] != "c2pa.actions":
            continue
        for action in assertion.get("data", {}).get("actions", []):
            kind = action.get("digitalSourceType", "").rsplit("/", 1)[-1]
            if kind == "trainedAlgorithmicMedia":
                claims.add("AI generation")
            elif kind == "compositeWithTrainedAlgorithmicMedia":
                claims.add("AI components")
            elif kind == "digitalCapture":
                claims.add("digital capture")
            if action.get("action") == "c2pa.edited":
                claims.add("editing")
    result["claims"] = sorted(claims)
    return result


def credentials(raw, fmt):
    try:
        import c2pa

        with (
            c2pa.Settings.from_dict(
                {
                    "verify": {
                        "verify_after_reading": True,
                        "remote_manifest_fetch": False,
                        "ocsp_fetch": False,
                        "ocsp_fetch_should_override": False,
                    }
                }
            ) as settings,
            c2pa.Context(settings) as context,
        ):
            try:
                with c2pa.Reader(
                    "image/" + fmt.lower(), io.BytesIO(raw), context=context
                ) as reader:
                    return summarize_manifest(
                        reader.get_validation_state(), reader.get_active_manifest()
                    )
            except c2pa.C2paError.ManifestNotFound:
                return {"status": "absent"}
            except c2pa.C2paError.RemoteManifest:
                return {"status": "remote"}
    except Exception:  # noqa: BLE001
        # Optional metadata must never break the scan or imply a clean file.
        return {"status": "unavailable"}


def limitations(src):
    notes = []
    if min(src.size) < 224:
        notes.append("The short side is below 224 px. Fine detail may be missing.")
    table = (getattr(src, "quantization", None) or {}).get(0, ())
    if len(table) == 64 and sum(table) / 64 >= 45:
        notes.append("Heavy JPEG compression can hide generation traces.")
    if "A" in src.getbands() or "transparency" in src.info:
        notes.append("The detector renders transparency against white.")
    return notes
