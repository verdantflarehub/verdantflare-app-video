"""Prepare the Tela v0.5.18 invocation inside an isolated job directory."""
from pathlib import Path
import json
import os


class MissingWeight(FileNotFoundError):
    pass


def render_command(directory: Path, models: Path, checkpoint: str, lora: str,
                   character: Path, guide: Path, environment: Path | None, prompt: str, seed: int, outfit: Path | None = None):
    if not models.is_absolute():
        raise ValueError("expected absolute model root")
    if not models.is_dir():
        raise MissingWeight("missing mounted model root")
    for name, folder in ((checkpoint, "diffusion_models"), (lora, "loras")):
        candidate = models / folder / name
        if Path(name).name != name or not candidate.resolve().is_relative_to(models.resolve()):
            raise ValueError("invalid locked weight path")
        if not candidate.is_file():
            raise MissingWeight(f"missing locked weight in {folder}")
    clothing = "<Picture 2>" if outfit else "<Picture 1>"
    identity = ("face and hair fully_preserved from <Picture 1>; build, proportions, clothing silhouette, " if outfit else
                "face, hair, build, clothing silhouette, ")
    scene_number = 3 if outfit else 2
    scene = f"Use <Picture {scene_number}> for the setting and lighting." if environment else "Use the setting and lighting specified for the target character."
    if outfit and not environment:
        scene = "Keep the room, background and lighting from <Video 1> throughout the shot."
    prompt_path = directory / "prompt.txt"
    with prompt_path.open("x", encoding="utf-8") as stream:
        stream.write(
            "subject_definitions:\n<Subject 1> is the person depicted in <Picture 1>.\n\n"
            "summary:\n<Subject 1> performs the choreography from <Video 1>.\n\n"
            f"retention_analysis:\n<Subject 1> (throughout [Shot 1]): {identity}"
            f"sleeve length, fabric pattern and shoes fully_preserved from {clothing}.\n"
            "<Video 1> (throughout [Shot 1]): gesture timing, arm direction, head turns and body orientation "
            "attribute_transfer from <Video 1>.\n\n"
            f"detailed_description:\n[Shot 1] The person dressed exactly as in {clothing} performs each gesture "
            "at the same instant as the dancer in <Video 1>, including changes between front and side views. "
            f"Keep the arms, fingers and feet visible. {scene} {prompt}\n\n"
            "overall_soundscape: None.\n\nnon_diegetic_music: None.\n"
        )
    output = directory / "render"
    output.mkdir()
    config = json.loads(Path(__file__).with_name("weights.json").read_bytes())["render"]
    args = ["tela", "render", "--models", str(models), "--checkpoint", checkpoint,
            "--lora", f"{lora}:{config['lora_strength']}:branch", "--quant", f"dit={config['dit_quant']}",
            "--quant", "vae-video-dec=int8", "--sampler", config["sampler"], "--steps", str(config["steps"]),
            "--vram-budget", config["vram_budget"],
            "--spark", "on", "--ref", f"{character.resolve()}:0.92mp"]
    if outfit:
        args.extend(["--ref", f"{outfit.resolve()}:0.92mp"])
    if environment:
        args.extend(["--ref", f"{environment.resolve()}:0.92mp"])
    # Match the reference workflow's Force Single Pass request for the padded clip.
    # The worker independently checks the executed count in the render log.
    frames = "345"
    args.extend(["--ref", str(guide.resolve()), "--size", "576x960", "--frames", frames, "--window-frames", frames,
                 "--audio", "none", "--seed", str(seed), "--prompt", f"@{prompt_path.resolve()}",
                 "-o", str((output / "raw.mp4").resolve())])
    env = {k: v for k, v in os.environ.items() if not k.startswith("TELA_")}
    env["COMFYUI_MODELS"] = "off"
    return args, env
