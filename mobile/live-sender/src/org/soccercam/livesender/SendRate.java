package org.soccercam.livesender;

/**
 * How many bits a second to send. A slow connection gets a softer picture that keeps moving, instead of a sharp one with seconds
 * left out. It goes straight to what gets through. Better again only after a calm while, and each time that fails, the next try waits longer.
 */
final class SendRate {
    private static final double[] STEPS = {1, 0.6, 0.35, 0.2, 0.12};
    private static final long TOO_FAR_BEHIND_MS = 800;
    private static final long CALM_MS = 300;
    /** What is already waiting must go out before the last step can be judged. */
    private static final long SETTLE_MS = 5_000;
    private static final long FIRST_WAIT_MS = 10_000;
    /** Too slow again this soon after a step up: that step was one too many. */
    private static final long TOO_SOON_MS = 30_000;
    private static final long LONGEST_WAIT_MS = 240_000;

    private final int full;
    private volatile int step;
    private long changedMs = Long.MIN_VALUE / 2;
    private long calmSinceMs = -1;
    private long waitMs = FIRST_WAIT_MS;
    private boolean wentUp;
    private long markMs = -1;
    private long markBytes;
    private double speed;

    SendRate(int full) {
        this.full = full;
    }

    int bitsPerSecond() {
        return (int) (full * STEPS[step]);
    }

    boolean lowered() {
        return step > 0;
    }

    /** behindMs: how long the oldest picture has been waiting to be sent. sentBytes: everything sent so far. True when the rate has changed. */
    boolean update(long nowMs, long behindMs, long sentBytes) {
        if (markMs < 0 || nowMs - markMs >= 1_000) {
            speed = markMs < 0 ? 0 : (sentBytes - markBytes) * 8_000.0 / (nowMs - markMs);
            markMs = nowMs;
            markBytes = sentBytes;
        }
        if (behindMs > CALM_MS) {
            calmSinceMs = -1;
        } else if (calmSinceMs < 0) {
            calmSinceMs = nowMs;
        }
        if (behindMs > TOO_FAR_BEHIND_MS && step < STEPS.length - 1 && nowMs - changedMs > SETTLE_MS) {
            if (wentUp && nowMs - changedMs < TOO_SOON_MS) {
                waitMs = Math.min(LONGEST_WAIT_MS, waitMs * 2);
            }
            do {
                step++;
            } while (step < STEPS.length - 1 && bitsPerSecond() > 0.75 * speed);
            wentUp = false;
            changedMs = nowMs;
            return true;
        }
        if (step > 0 && calmSinceMs >= 0 && nowMs - Math.max(calmSinceMs, changedMs) > waitMs) {
            step--;
            wentUp = true;
            changedMs = nowMs;
            return true;
        }
        return false;
    }
}
