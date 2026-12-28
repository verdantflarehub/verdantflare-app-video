"""Preserve decoded frame order, input timestamps and original AAC packets."""
from fractions import Fraction
import hashlib
import av


def inspect(path, size):
    with av.open(str(path), format="mov") as container:
        video, = container.streams.video
        if ((video.width, video.height) != size or video.frames not in (49, 121)
                or len(container.streams.audio) > 1 or not video.duration
                or any(a.codec_context.name != "aac" for a in container.streams.audio)):
            raise ValueError("unsupported_media")
        duration = video.duration * video.time_base
        rate = video.frames / duration
        if abs(rate - 24) > Fraction(1, 4):
            raise ValueError("unsupported_timebase")
        times = []
        for frame in container.decode(video):
            stamp = frame.pts * frame.time_base
            if (len(times) >= video.frames or (frame.width, frame.height) != size
                    or abs(stamp - Fraction(len(times), 24)) > Fraction(1, 48)
                    or (times and stamp <= times[-1])):
                raise ValueError("unsupported_timestamps")
            times.append(stamp)
        if len(times) != video.frames or times[0] != 0 or times[-1] >= duration:
            raise ValueError("incomplete_media")
        info = dict(width=size[0], height=size[1], frames=len(times), frame_rate=str(rate),
                    duration_seconds=float(duration), audio=bool(container.streams.audio),
                    video_codec=video.codec_context.name)
        return info, times, duration


def audio_digest(path):
    with av.open(str(path), format="mov") as container:
        if not container.streams.audio:
            return []
        return [(p.pts * p.time_base, hashlib.sha256(bytes(p)).digest())
                for p in container.demux(audio=0) if p.pts is not None]


def synchronize(raw, original, output, times, duration):
    with av.open(str(raw)) as iv, av.open(str(original), format="mov") as src, \
            av.open(str(output), "w", options={"movflags": "+faststart"}) as out:
        video, = iv.streams.video
        vo = out.add_stream_from_template(video)
        ao = out.add_stream_from_template(src.streams.audio[0]) if src.streams.audio else None
        tb = src.streams.video[0].time_base
        vo.time_base = tb

        def tick(i):
            if i < 0:
                return round(Fraction(i, 24) / tb)
            return round((duration if i == len(times) else times[i]) / tb)

        packets = []
        indices = set()
        for packet in iv.demux(video):
            if packet.dts is None:
                continue
            i = round(packet.pts * packet.time_base * 24)
            j = round(packet.dts * packet.time_base * 24)
            if i in indices or not 0 <= i < len(times):
                raise ValueError("invalid_frame_order")
            indices.add(i)
            packet.pts, packet.dts = tick(i), tick(j)
            packet.duration = tick(i + 1) - tick(i)
            packet.time_base, packet.stream = tb, vo
            packets.append(packet)
        if len(indices) != len(times):
            raise ValueError("missing_frames")
        if ao:
            for packet in src.demux(audio=0):
                if packet.dts is not None:
                    packet.stream = ao
                    packets.append(packet)
        for packet in sorted(packets, key=lambda p: p.dts * p.time_base):
            out.mux(packet)
    if audio_digest(original) != audio_digest(output):
        raise ValueError("audio_mismatch")
