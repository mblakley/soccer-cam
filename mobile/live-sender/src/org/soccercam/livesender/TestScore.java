package org.soccercam.livesender;

import java.util.Locale;

/** Counts the pictures of the phone test, minute by minute, and says whether the phone keeps up. */
final class TestScore {
    /** The camera makes 20 pictures a second: one in a hundred may be missing. */
    static final double ENOUGH = 0.99;
    static final long LATE_MS = 1_000;
    /** Android's "severe" level: from here on the phone slows itself down. */
    static final int TOO_HOT = 3;

    private long in;
    private long out;
    private long skipped;
    private long minuteIn;
    private long minuteOut;
    private long slowest;
    private int minutes;
    private int badMinutes;
    private int hottest;
    private String firstProblem;
    private final StringBuilder lines = new StringBuilder();

    synchronized void in() {
        in++;
        minuteIn++;
    }

    synchronized void out(long delayMs) {
        out++;
        minuteOut++;
        slowest = Math.max(slowest, delayMs);
    }

    synchronized void skipped(int pictures) {
        skipped += pictures;
    }

    /** Closes a minute. Heat is Android's thermal status, from 0 (none) to 6. */
    synchronized void minute(double seconds, int batteryPercent, double celsius, int heat) {
        minutes++;
        hottest = Math.max(hottest, heat);
        // The first second of the test goes to starting the video chip.
        boolean slow = minuteOut < ENOUGH * minuteIn - (minutes == 1 ? 20 : 0);
        boolean late = slowest > LATE_MS && minutes > 1;
        if (slow || late || heat >= TOO_HOT) {
            badMinutes++;
            if (firstProblem == null) {
                firstProblem = "minute " + minutes + (slow ? ", too slow" : late ? ", too late" : ", too hot");
            }
        }
        lines.insert(0, String.format(Locale.ROOT, "%3d  %4.1f/s  %4d ms  %3d%%  %.1f C  heat %d%n", minutes,
                minuteOut / seconds, slowest, batteryPercent, celsius, heat));
        minuteIn = 0;
        minuteOut = 0;
        slowest = 0;
    }

    synchronized boolean good() {
        return minutes > 0 && badMinutes == 0 && skipped == 0;
    }

    enum Stage { RUNNING, COMPLETE, CUT_SHORT }

    synchronized String text(Stage stage) {
        String verdict = minutes == 0 ? stage == Stage.RUNNING ? "The first result comes after one minute." : "No result: the test ended too early."
                : good() ? stage == Stage.RUNNING ? "PASS so far: this phone keeps up."
                        : stage == Stage.COMPLETE ? "PASS: this phone kept up for " + minutes + " minutes."
                        : "No problem in " + minutes + " minutes, but the test was not finished."
                : "FAIL: " + (firstProblem != null ? "first problem in " + firstProblem : "pictures left out") + ".";
        return verdict + "\n\nMinutes: " + minutes + ", with a problem: " + badMinutes + "\nPictures: " + in + " in, " + out + " out, "
                + skipped + " left out\nHottest level: " + hottest + " of 6\n\nminute, pictures, slowest, battery, battery heat (newest first)\n" + lines;
    }
}
