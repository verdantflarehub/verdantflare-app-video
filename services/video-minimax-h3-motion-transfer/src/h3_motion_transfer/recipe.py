"""Prepare the Tela v0.5.18 invocation inside an isolated job directory."""
from pathlib import Path
import json
import os


class MissingWeight(FileNotFoundError):
    pass


def render_command(directory: Path, models: Path, checkpoint: str, lora: str,
                   character: Path, guide: Path, environment: Path | None, prompt: str, seed: int):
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
    scene = "Use <Picture 2> for the setting and lighting." if environment else "Use the setting and lighting specified for the target character."
    prompt_path = directory / "prompt.txt"
    with prompt_path.open("x", encoding="utf-8") as stream:
        stream.write(
            "subject_definitions:\n<Subject 1> is the person depicted in <Picture 1>.\n\n"
            "summary:\n<Subject 1> performs the choreography from <Video 1>.\n\n"
            "retention_analysis:\n<Subject 1> (throughout [Shot 1]): face, hair, build, clothing silhouette, "
            "sleeve length, fabric pattern and shoes fully_preserved from <Picture 1>.\n"
            "<Video 1> (throughout [Shot 1]): gesture timing, arm direction, head turns and body orientation "
            "attribute_transfer from <Video 1>.\n\n"
            "detailed_description:\n[Shot 1] The person dressed exactly as in <Picture 1> performs each gesture "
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
