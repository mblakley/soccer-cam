"""Tries the app on a phone against a made-up camera that has a real Duo 3's habits.

python test/phone_check.py [--phone SERIAL] [--size 4096x1152] [--seconds 30]

Needs adb, ffmpeg, a phone on the cable, and a debug build of the app on it. Everything stays on this
computer and the phone; the clip is generated. The habits, all seen on a real camera:
- the small stream never says that its pictures come in order, in neither of its two headers;
- now and then two pictures have the same time, and the steps between the others are uneven;
- pictures arrive before the answer to PLAY.
Ends with an error when the app stops following the play, loses a picture, or gets slow.
"""

import argparse
import base64
import pathlib
import re
import socket
import struct
import subprocess
import sys
import threading
import time

APP = "org.soccercam.livesender"
SAMPLES = pathlib.Path(__file__).resolve().parent.parent / "build" / "samples"
OUTLINE = "0.02,0.6,0.45,0.8,0.92,0.6,0.67,0.12,0.47,0.07,0.28,0.1"
RATE = 16_000
AAC_CONFIG = "1408"


def ffmpeg(*options):
    subprocess.run(["ffmpeg", "-v", "error", "-y", *options], check=True)


def make_clip(size, seconds):
    """The full picture, the small one and the sound, made once."""
    SAMPLES.mkdir(parents=True, exist_ok=True)
    names = [
        SAMPLES / f"duo3-{size}-{seconds}.{end}" for end in ("h265", "h264", "aac")
    ]
    if not all(name.exists() for name in names):
        ffmpeg(
            *f"-f lavfi -i testsrc2=s={size}:r=20:d={seconds} -f lavfi -i anoisesrc=r={RATE}:a=0.2:d={seconds}".split(),
            *"-map 0:v -c:v libx265 -preset ultrafast -x265-params log-level=error:keyint=40:bframes=0:repeat-headers=1".split(),
            *["-b:v", "15M", "-pix_fmt", "yuv420p", str(names[0])],
            *"-map 0:v -vf scale=1536:432 -c:v libx264 -preset veryfast -profile:v high -level 5.1 -refs 1 -g 80 -x264-params bframes=1:b-adapt=1:b-bias=-100".split(),
            *["-b:v", "2M", "-pix_fmt", "yuv420p", str(names[1])],
            *[
                "-map",
                "1:a",
                "-ac",
                "1",
                "-c:a",
                "aac",
                "-b:a",
                "32k",
                "-f",
                "adts",
                str(names[2]),
            ],
        )
    return names


def without_order(sps):
    """The camera's two H.264 headers: one without any details, one with details but without the picture order."""
    raw = re.sub(rb"\x00\x00\x03", b"\x00\x00", sps[1:])
    bits = "".join(f"{byte:08b}" for byte in raw)
    at = 0

    def read(count):
        nonlocal at
        at += count
        return int(bits[at - count : at] or "0", 2)

    def exp():
        zeros = 0
        while not read(1):
            zeros += 1
        return (1 << zeros) - 1 + read(zeros)

    read(24)
    exp()
    assert (exp(), exp(), exp(), read(2)) == (1, 0, 0, 0), "an unusual H.264 header"
    exp()
    # x264 only numbers its pictures the way the camera does when it may use later pictures. It never does here
    # (see pictures_of), so one earlier picture is enough, and the header says so, like the camera's.
    assert exp() == 0, "the pictures are numbered in another way than the camera's"
    exp()
    assert exp() == 2, "an unusual number of earlier pictures"
    bits = bits[: at - 3] + "010" + bits[at:]
    read(1)
    exp()
    exp()
    assert read(2) == 3, "an unusual H.264 header"
    if read(1):
        for _ in range(4):
            exp()
    details = at
    assert read(1) == 1, "no details to change"
    if read(1) and read(8) == 255:
        read(32)
    if read(1):
        read(1)
    if read(1):
        read(4)
        if read(1):
            read(24)
    if read(1):
        exp()
        exp()
    if read(1):
        read(65)
    assert read(3) == 0, "buffer details"
    order = at
    assert read(1) == 1, "the order is already missing"

    def header(text):
        text += "01"
        text += "0" * (-len(text) % 8)
        body = bytes(int(text[i : i + 8], 2) for i in range(0, len(text), 8))
        return sps[:1] + re.sub(rb"\x00\x00(?=[\x00-\x03])", b"\x00\x00\x03", body)

    return header(bits[:details]), header(bits[:order])


def pictures_of(path, hevc):
    """The pictures of a raw stream, each as its units, headers included."""
    found, now = [], []
    later = 0
    for unit in re.split(rb"\x00\x00\x00?\x01", path.read_bytes())[1:]:
        now.append(unit)
        kind = unit[0] >> 1 & 63 if hevc else unit[0] & 31
        if kind < 32 if hevc else kind in (1, 5):
            later += not hevc and f"{unit[1]:08b}".startswith(("1010", "100111"))
            found.append(now)
            now = []
    assert not later, "the clip uses later pictures, which the camera never does"
    return found


def sound_of(path):
    data, blocks, at = path.read_bytes(), [], 0
    while at + 7 <= len(data):
        size = (data[at + 3] & 3) << 11 | data[at + 4] << 3 | data[at + 5] >> 5
        blocks.append(data[at + (7 if data[at + 1] & 1 else 9) : at + size])
        at += size
    return blocks


class Camera:
    def __init__(self, main, small, sound):
        self.main, self.small, self.sound = main, small, sound
        self.server = socket.create_server(("127.0.0.1", 0))
        self.port = self.server.getsockname()[1]
        threading.Thread(target=self.wait, daemon=True).start()

    def wait(self):
        while True:
            visitor, _ = self.server.accept()
            visitor.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            threading.Thread(target=self.talk, args=(visitor,), daemon=True).start()

    def talk(self, visitor):
        try:
            asked = visitor.makefile("rb")
            hevc = True
            while True:
                lines = []
                while (line := asked.readline().decode().strip()) or not lines:
                    if not line:
                        return
                    lines.append(line)
                method, url = lines[0].split()[:2]
                hevc = "small" not in url
                count = next(line for line in lines if line.lower().startswith("cseq"))
                extra, body = "Session: 1\r\n", ""
                if method == "DESCRIBE":
                    body = self.describe(hevc)
                    extra = f"Content-Base: {url}/\r\nContent-Length: {len(body)}\r\n"
                elif method == "SETUP":
                    extra += f"Transport: RTP/AVP/TCP;interleaved={'2-3' if url.endswith('track2') else '0-1'}\r\n"
                elif method == "PLAY":
                    # The first picture's headers come before the answer.
                    visitor.sendall(b"$\x01\x00\x04\x80\xc8\x00\x00")
                visitor.sendall(
                    f"RTSP/1.0 200 OK\r\n{count}\r\n{extra}\r\n{body}".encode()
                )
                if method == "PLAY":
                    self.play(visitor, hevc)
                    return
        except OSError:
            pass
        finally:
            visitor.close()

    def describe(self, hevc):
        def text(unit):
            return base64.b64encode(unit).decode()

        if hevc:
            sets = [text(unit) for unit in self.main[0][:3]]
            kind = f"H265/90000\r\na=fmtp:96 sprop-vps={sets[0]}; sprop-sps={sets[1]}; sprop-pps={sets[2]}"
        else:
            sps = next(unit for unit in self.small[0] if unit[0] & 31 == 7)
            pps = next(unit for unit in self.small[0] if unit[0] & 31 == 8)
            kind = (
                "H264/90000\r\na=fmtp:96 packetization-mode=1;sprop-parameter-sets="
                f"{text(without_order(sps)[0])},{text(pps)}"
            )
        return (
            f"v=0\r\nm=video 0 RTP/AVP 96\r\na=rtpmap:96 {kind}\r\na=control:track1\r\n"
            f"m=audio 0 RTP/AVP 97\r\na=rtpmap:97 MPEG4-GENERIC/{RATE}\r\n"
            f"a=fmtp:97 mode=AAC-hbr;sizelength=13;indexlength=3;indexdeltalength=3;config={AAC_CONFIG}\r\na=control:track2\r\n"
        )

    def play(self, visitor, hevc):
        start, sequence, block = time.time(), 0, 0

        def send(channel, kind, number, when, last, body):
            head = struct.pack(
                ">BBHII", 0x80, kind | last << 7, number & 0xFFFF, when, 7
            )
            visitor.sendall(
                b"$" + struct.pack(">BH", channel, len(body) + 12) + head + body
            )

        for number, units in enumerate(self.main if hevc else self.small):
            # Steps of 40 and 60 ms in turn; every 50th picture has the time of the one before it.
            when = number * 50 + (10 if number % 2 else 0)
            if number % 50 == 49:
                when = (number - 1) * 50
            time.sleep(max(0, start + number / 20 - time.time()))
            while block < len(self.sound) and block * 1024 / RATE <= number / 20:
                size = struct.pack(">HH", 16, len(self.sound[block]) << 3)
                send(2, 97, block, block * 1024, 1, size + self.sound[block])
                block += 1
            for unit in units:
                if not hevc and unit[0] & 31 == 7:
                    unit = without_order(unit)[1]
                last = unit is units[-1]
                head = 2 if hevc else 1
                if len(unit) <= 1400:
                    send(0, 96, sequence, when * 90, last, unit)
                    sequence += 1
                    continue
                for at in range(head, len(unit), 1390):
                    end = at + 1390 >= len(unit)
                    mark = (at == head) << 7 | end << 6
                    if hevc:
                        lead = bytes(
                            [
                                unit[0] & 0x81 | 49 << 1,
                                unit[1],
                                mark | unit[0] >> 1 & 63,
                            ]
                        )
                    else:
                        lead = bytes([unit[0] & 0xE0 | 28, mark | unit[0] & 31])
                    send(
                        0,
                        96,
                        sequence,
                        when * 90,
                        last and end,
                        lead + unit[at : at + 1390],
                    )
                    sequence += 1


class Taker:
    """Stands in for YouTube and counts what arrives."""

    def __init__(self):
        self.pictures = self.sounds = 0
        self.server = socket.create_server(("127.0.0.1", 0))
        self.port = self.server.getsockname()[1]
        threading.Thread(target=self.wait, daemon=True).start()

    def wait(self):
        while True:
            visitor, _ = self.server.accept()
            threading.Thread(target=self.take, args=(visitor,), daemon=True).start()

    def take(self, visitor):
        def text(value):
            return b"\x02" + struct.pack(">H", len(value)) + value.encode()

        def answer(body):
            visitor.sendall(
                b"\x03\0\0\0" + len(body).to_bytes(3, "big") + b"\x14\0\0\0\0" + body
            )

        number = b"\0" + struct.pack(">d", 1)
        source, chunk = visitor.makefile("rb"), 128
        try:
            if len(source.read(1537)) < 1537:
                return
            visitor.sendall(b"\x03" + bytes(3072))
            source.read(1536)
            while source.read(1):
                head = source.read(11)
                size, body = int.from_bytes(head[3:6], "big"), b""
                while len(body) < size:
                    if body:
                        source.read(1)
                    body += source.read(min(chunk, size - len(body)))
                if head[6] == 1:
                    chunk = int.from_bytes(body, "big")
                elif head[6] == 9 and body[1] == 1:
                    self.pictures += 1
                elif head[6] == 8 and body[1] == 1:
                    self.sounds += 1
                elif b"connect" in body[:12]:
                    answer(text("_result") + number)
                elif b"createStream" in body[:16]:
                    answer(
                        text("_result")
                        + b"\0"
                        + struct.pack(">d", 4)
                        + b"\x05"
                        + number
                    )
                elif b"publish" in body[:12]:
                    status = (
                        b"\x03"
                        + struct.pack(">H", 5)
                        + b"level"
                        + text("status")
                        + b"\0\0\x09"
                    )
                    answer(text("onStatus") + b"\0" + bytes(8) + b"\x05" + status)
                elif b"deleteStream" in body[:16]:
                    return
        except OSError:
            pass
        finally:
            visitor.close()


def main():
    options = argparse.ArgumentParser()
    options.add_argument(
        "--phone", help="serial number, when more than one is on a cable"
    )
    options.add_argument("--size", default="4096x1152")
    options.add_argument("--seconds", type=int, default=30)
    chosen = options.parse_args()
    adb = ["adb", *(["-s", chosen.phone] if chosen.phone else [])]

    def phone(command):
        return subprocess.run(
            [*adb, "shell", command], capture_output=True, text=True, encoding="utf-8"
        ).stdout

    main_path, small_path, sound_path = make_clip(chosen.size, chosen.seconds + 20)
    camera = Camera(
        pictures_of(main_path, True),
        pictures_of(small_path, False),
        sound_of(sound_path),
    )
    taker = Taker()
    ports = [f"tcp:{camera.port}", f"tcp:{taker.port}"]
    for port in ports:
        subprocess.run(
            [*adb, "reverse", port, port], check=True, stdout=subprocess.DEVNULL
        )
    try:
        phone("logcat -c")
        phone(
            f"input keyevent WAKEUP; am start -S -n {APP}/.MainActivity --ez overLock true --ez cut true --ei loginHelper 1"
            f" --es camera rtsp://127.0.0.1:{camera.port}/full --es small rtsp://127.0.0.1:{camera.port}/small"
            f" --es destination rtmp://127.0.0.1:{taker.port}/live/key --efa outline {OUTLINE}"
        )
        time.sleep(chosen.seconds)
        phone(f"am start -n {APP}/.MainActivity --ez stop true")
        last = ""
        for _ in range(40):
            lines = [
                line
                for line in phone("logcat -d -s SoccerCamLive:I").splitlines()
                if "stopping" in line
            ]
            if lines:
                last = lines[-1]
                break
            time.sleep(0.5)
    finally:
        phone(f"am force-stop {APP}; input keyevent SLEEP")
        for port in ports:
            subprocess.run(
                [*adb, "reverse", "--remove", port], stdout=subprocess.DEVNULL
            )

    print(last or "The app never ended")
    said = {
        name: int(value)
        for name, value in re.findall(r"\b(in|sent|looked|slowestStageMs)=(\d+)", last)
    }
    if len(said) < 4 or not said["in"]:
        sys.exit("FAILED: the app sent nothing")
    seconds = said["in"] / 20
    wrong = []
    if said["looked"] < 3 * (seconds - 3):
        wrong.append(
            f"it looked for the play {said['looked']} times in {seconds:.0f} seconds, not 4 times a second"
        )
    if not said["in"] == said["sent"] == taker.pictures:
        wrong.append(
            f"{said['in']} pictures came in, {said['sent']} went out, {taker.pictures} arrived"
        )
    if not taker.sounds:
        wrong.append("no sound arrived")
    if said["slowestStageMs"] > 800:
        wrong.append(f"a picture took {said['slowestStageMs']} ms")
    if wrong:
        sys.exit("FAILED: " + "; ".join(wrong))
    print(
        f"PASSED: {taker.pictures} pictures and {taker.sounds} blocks of sound, {said['looked']} looks for the play"
    )


if __name__ == "__main__":
    main()
