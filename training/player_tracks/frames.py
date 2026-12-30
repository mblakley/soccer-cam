"""Pictures of chosen frames of a recording, by frame number.

Boxes and tracks count frames. Cameras do not space them evenly, so a frame number
worked out from a time and an average rate can be several frames off, enough for a
running player to have left the box. The file's own packet times say which picture is
frame ``n``.
"""

import numpy as np


def frame_times(path):
    """Presentation time (stream units) of every frame, in display order."""
    import av

    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        times = [p.pts for p in container.demux(stream) if p.pts is not None]
    return np.array(sorted(times))


def pictures(path, wanted, jump=60):
    """Yield ``(n, picture)`` for the frame numbers ``wanted`` of one file, in order.

    Rotated recordings are refused: boxes would not fit their stored pixels.
    """
    import av

    from video_grouper.utils.video_rotation import refuse_rotated

    wanted = sorted({int(n) for n in wanted})
    if not wanted:
        return
    times = frame_times(path)
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        last, decoded = None, None
        for n in wanted:
            if n >= len(times):
                raise ValueError(f"frame {n} is past the end of {path}")
            if last is None or n - last > jump:
                container.seek(int(times[n]), stream=stream, backward=True)
                decoded = container.decode(stream)
            picture = next((p for p in decoded if p.pts >= times[n]), None)
            if picture is None or picture.pts != times[n]:
                raise ValueError(f"frame {n} of {path} could not be decoded")
            refuse_rotated(picture, path)
            last = n
            yield n, picture
