package org.soccercam.livesender;

import java.io.IOException;
import java.util.ArrayDeque;

/**
 * Passes the camera's stream on without opening it. Each side reconnects by itself. When the
 * internet is too slow, whole seconds are left out, so the stream never falls far behind.
 */
final class Relay {
    private static final long MAX_BEHIND_MS = 4_000;
    /** Every AAC block holds this many samples. */
    private static final int AAC_SAMPLES = 1024;
    private static final long MAX_AUDIO_DRIFT_MS = 150;

    private final String camera;
    private final String destination;
    private final RtspSource.Login login;
    private final ArrayDeque<Frame> queue = new ArrayDeque<>();
    private volatile boolean stopped;
    private boolean needKey = true;
    private volatile RtspSource source;
    private volatile RtmpSink sink;

    volatile String cameraState = "Not started";
    volatile String internetState = "Not started";
    volatile long framesIn;
    volatile long framesSent;
    volatile long framesSkipped;
    volatile long bytesSent;
    volatile int cameraConnections;
    volatile int internetConnections;

    Relay(String camera, String destination, RtspSource.Login login) {
        this.camera = camera;
        this.destination = destination;
        this.login = login;
    }

    void start() {
        new Thread(this::readCamera, "camera").start();
        new Thread(this::sendOut, "internet").start();
    }

    void stop() {
        stopped = true;
        synchronized (queue) {
            queue.notifyAll();
        }
        RtspSource from = source;
        if (from != null) {
            from.close();
        }
        RtmpSink to = sink;
        if (to != null) {
            to.close();
        }
    }

    private void readCamera() {
        int failures = 0;
        while (!stopped) {
            cameraState = "Connecting";
            try (RtspSource from = new RtspSource(camera, login)) {
                source = from;
                from.open();
                cameraConnections++;
                synchronized (queue) {
                    needKey = true;
                }
                cameraState = "Receiving";
                while (!stopped) {
                    for (Frame frame : from.read()) {
                        failures = 0;
                        add(frame);
                    }
                }
            } catch (IOException | RuntimeException e) {
                cameraState = "Lost: " + reason(e);
            }
            pause(++failures);
        }
        cameraState = "Stopped";
    }

    private void add(Frame frame) {
        synchronized (queue) {
            if (frame.video) {
                framesIn++;
            }
            if (!queue.isEmpty() && frame.timeMs - queue.peekFirst().timeMs > MAX_BEHIND_MS) {
                for (Frame old : queue) {
                    framesSkipped += old.video ? 1 : 0;
                }
                queue.clear();
                needKey = true;
            }
            if (needKey && !(frame.video && frame.key)) {
                framesSkipped += frame.video ? 1 : 0;
                return;
            }
            needKey = false;
            queue.add(frame);
            queue.notifyAll();
        }
    }

    private Frame next() {
        synchronized (queue) {
            while (queue.isEmpty() && !stopped) {
                try {
                    queue.wait(1_000);
                } catch (InterruptedException e) {
                    return null;
                }
            }
            return queue.poll();
        }
    }

    private void sendOut() {
        int failures = 0;
        while (!stopped) {
            // Wait for a picture first: a server may drop a sender that has nothing to send.
            Frame first = next();
            if (first == null) {
                continue;
            }
            if (!(first.video && first.key)) {
                framesSkipped += first.video ? 1 : 0;
                continue;
            }
            internetState = "Connecting";
            try (RtmpSink to = new RtmpSink(destination)) {
                sink = to;
                internetConnections++;
                internetState = "Sending";
                RtspSource from = source;
                byte[] sps = from.sps;
                byte[] pps = from.pps;
                if (sps == null || pps == null || sps.length < 4) {
                    throw new IOException("The camera did not describe its video");
                }
                to.videoSetup(sps, pps, 0);
                if (from.aacConfig != null) {
                    to.audioSetup(from.aacConfig, 0);
                }
                long start = first.timeMs;
                long lastVideo = 0;
                double nextAudio = -1;
                double audioStep = from.aacRate > 0 ? AAC_SAMPLES * 1000.0 / from.aacRate : 0;
                long before = bytesSent;
                for (Frame frame = first; !stopped; frame = next()) {
                    if (frame == null) {
                        continue;
                    }
                    byte[] newSps = source.sps;
                    byte[] newPps = source.pps;
                    if (frame.key && !(java.util.Arrays.equals(sps, newSps) && java.util.Arrays.equals(pps, newPps))) {
                        sps = newSps;
                        pps = newPps;
                        to.videoSetup(sps, pps, lastVideo);
                    }
                    long time = frame.timeMs - start;
                    if (frame.video) {
                        lastVideo = Math.max(lastVideo, time);
                        to.send(frame, lastVideo);
                        framesSent++;
                    } else if (time >= 0) {
                        // The camera's own sound times jitter and sometimes repeat: space the blocks evenly,
                        // and go back to the camera's time only after a gap or real drift.
                        if (nextAudio < 0 || time - nextAudio > MAX_AUDIO_DRIFT_MS) {
                            nextAudio = time;
                        } else if (nextAudio - time > MAX_AUDIO_DRIFT_MS) {
                            continue;
                        }
                        to.send(frame, Math.round(nextAudio));
                        nextAudio += audioStep;
                    }
                    bytesSent = before + to.bytesSent;
                    failures = 0;
                }
            } catch (IOException | RuntimeException e) {
                internetState = "Lost: " + reason(e);
            }
            pause(++failures);
        }
        internetState = "Stopped";
    }

    private static String reason(Exception e) {
        return e instanceof IOException && e.getMessage() != null ? e.getMessage() : e.getClass().getSimpleName();
    }

    private void pause(int failures) {
        long until = System.nanoTime() + Math.min(10_000L, 500L << Math.min(failures, 5)) * 1_000_000;
        while (!stopped && System.nanoTime() < until) {
            try {
                Thread.sleep(100);
            } catch (InterruptedException e) {
                return;
            }
        }
    }

    String summary() {
        return "camera=" + cameraState + " internet=" + internetState + " in=" + framesIn + " sent=" + framesSent
                + " skipped=" + framesSkipped + " kB=" + bytesSent / 1000 + " cameraConnections=" + cameraConnections
                + " internetConnections=" + internetConnections;
    }
}
