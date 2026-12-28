"""Pinned RefVSR acceptance profile, shared with the offline GPU worker."""
from fractions import Fraction

MODEL = dict(backend="video-refvsr", code_revision="473f0d997fa844d999a633397bc6ea0a0796e4b2",
             weights_revision="af5609462769ef88096229319e75963ed65e4c79",
             base_revision="12253298adb81e36757eabebb81d2ba1c0cc70cc")
PROFILE = dict(backend="video-refvsr", target_width=1440, target_height=2560, quality_mode="standard")


def parameters(options):
    values = dict({"quality_mode": "standard", "seed": 42, "prompt": ""}, **options)
    if (values.keys() != PROFILE.keys() | {"prompt", "seed"}
            or any(type(values[k]) is not type(v) or values[k] != v for k, v in PROFILE.items())
            or type(values["seed"]) is not int or not 0 <= values["seed"] <= 4294967295
            or not isinstance(values["prompt"], str) or len(values["prompt"]) > 2000
            or "\x00" in values["prompt"]):
        raise ValueError("invalid_refvsr_parameters")
    return values


def verify_result(request, data):
    source = data["input_media"]
    expected = {k: request[k] for k in (*PROFILE, "seed", "prompt", "guides")}
    if (data["model"] != MODEL or data["parameters"] != expected
            or (source["width"], source["height"]) != (720, 1280)
            or source["frames"] not in (49, 121) or abs(Fraction(source["frame_rate"]) - 24) > Fraction(1, 4)):
        raise ValueError("refvsr_result_mismatch")
    return dict(model=dict(MODEL), parameters=dict(PROFILE, seed=request["seed"], steps=2, sigma=0.5))
