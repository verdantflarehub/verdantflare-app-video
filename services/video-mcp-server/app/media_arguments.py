"""Check client JSON before SDK validation can discard unknown transport fields."""
import re

from .imports import UUID7


_PRIVATE = frozenset("""
    content contentref sourcecontentref cref contentpath base64 datab64 bytes data blob chunks chunk
    returnfile includefile returnmedia includemedia
    inputstream outputstream filestream bytestream mediastream audiostream videostream imagestream
    chunkdata uploadchunk downloadchunk chunkbytes chunkb64
    audiobytes videobytes imagebytes filebytes mediabytes rawbytes contentbytes
    audiob64 videob64 imageb64 fileb64 mediab64 rawb64 contentb64
    chunkindex chunksize chunkoffset chunkcount uploadid importid original returnoriginal includeoriginal
    file filename url uri path dataurl sourceurl downloadurl uploadurl audiourl videourl imageurl
    downloadpath filepath localpath storeid fixedsourceid fixedaudioid fixedmotioninputs fixedswapinputs
    fixedinputs stationinputs inputsha256
""".split())
_TEXT = {"prompt", "negative_prompt", "text", "title", "caption", "description"}
_SHOTS = {"video.shot_preview", "video.shot_generate"}
_INLINE = re.compile(
    r"data:\s*(?:(?:(?:audio|image|video)/[^,;\s]+|application/octet-stream)"
    r"\s*(?:;[^,]*)?|[^,\s]*;\s*base64\s*),",
    re.I,
)
_LOCATION = re.compile(r"(?:https?|file|ftp|blob)://", re.I)


def _fixed(value):
    return isinstance(value, str) and value.startswith("vfa1_") and UUID7.fullmatch(value[5:]) is not None


def private_media_field(key: str) -> bool:
    key = key.lower()
    return (key.replace("_", "").replace("-", "") in _PRIVATE
            or key.endswith(("_url", "_uri", "_path", "base64", "_b64", "_bytes")))


def valid_arguments(name, args):
    if not isinstance(args, dict):
        return False
    target = args.get("tool") if name == "video.budget" else name
    shot = isinstance(target, str) and target in _SHOTS
    pending = [(args, "", 0)]
    while pending:
        value, field, depth = pending.pop()
        if depth > 64:
            return False
        if isinstance(value, dict):
            for key, child in value.items():
                if not isinstance(key, str):
                    return False
                key = key.lower()
                if private_media_field(key):
                    return False
                if child is None:
                    continue
                compact = key.replace("_", "").replace("-", "")
                if shot and key == "bindings":
                    if not isinstance(child, dict) or not all(_fixed(v) for v in child.values()):
                        return False
                elif compact.endswith("artifactid"):
                    if not _fixed(child):
                        return False
                elif compact.endswith("artifactids"):
                    if not isinstance(child, list) or not all(_fixed(v) for v in child):
                        return False
                else:
                    pending.append((child, key, depth + 1))
        elif isinstance(value, list):
            pending.extend((item, field, depth + 1) for item in value)
        elif isinstance(value, str):
            if _INLINE.search(value) or (field not in _TEXT and _LOCATION.search(value)):
                return False
    return True
