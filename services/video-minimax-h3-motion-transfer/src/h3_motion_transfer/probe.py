"""CPU-only admission probe shared with the motion worker."""
import json
from pathlib import Path
import sys

import av

from .media import probe_clip


def main():
    try:
        media = probe_clip(Path(sys.argv[1]), 336)
    except (ValueError, av.FFmpegError, OSError) as exc:
        print(json.dumps({"error": str(exc)[:200]}))
        return
    print(json.dumps(media))


if __name__ == "__main__":
    main()
