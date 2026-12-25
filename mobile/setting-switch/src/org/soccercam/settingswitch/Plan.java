package org.soccercam.settingswitch;

/**
 * Which value the camera should have at a moment after "Start". Only the clock decides, so a change that came late or an app that was
 * closed in between throws nothing off. The order runs forward and then backward, so that light and play even out, and starts again
 * until "Stop". In a game a second tap, at the start of the second half, moves the clock to the second half of the order; without it
 * the clock runs on. Times are the phone's, in milliseconds.
 */
final class Plan {
    /** After this many rounds it ends by itself, on normal. */
    private static final int ROUNDS = 2;

    private final Setting what;
    private final String[] order;
    private long blockMs;
    private boolean second;
    private long start;
    private String leftOut = "";

    Plan(Setting what, long blockMs) {
        this.what = what;
        this.blockMs = blockMs;
        order = what == Setting.PROFILE ? new String[] {"A", "B", "D", "C", "C", "D", "B", "A"}
                : new String[] {"145", "128", "128", "145", "145", "128", "128", "145"};
    }

    /** Four blocks in a half of a game, or three minutes outdoors. */
    static long blockMs(Setting what, int halfMinutes) {
        return what == Setting.PROFILE ? halfMinutes * 15_000L : 180_000;
    }

    String saved() {
        return start + ";" + blockMs + ";" + (second ? 2 : 1) + ";" + leftOut;
    }

    /** Goes on where saved() was. Anything else: not started. */
    Plan from(String saved) {
        if (saved.matches("\\d{1,15};\\d{4,9};[12];[A-D]*")) {
            String[] parts = saved.split(";", -1);
            leftOut = parts[3];
            start = Long.parseLong(parts[0]);
            if (running()) {
                // A plan that has begun keeps its own times, whatever was chosen since.
                blockMs = Long.parseLong(parts[1]);
                second = parts[2].equals("2");
            }
        }
        return this;
    }

    void start(long ms) {
        start = ms;
        second = false;
    }

    /** Not before the last block of the first half: a slip of the finger must not throw the first half away. */
    boolean canStartSecondHalf(long ms) {
        return what == Setting.PROFILE && running() && !second && block(ms) >= order.length / 2 - 1;
    }

    void startSecondHalf(long ms) {
        start = ms - order.length / 2 * blockMs;
        second = true;
    }

    boolean inSecondHalf() {
        return second;
    }

    private long blocks() {
        return (long) order.length * (second ? 1 : ROUNDS);
    }

    void stop() {
        start = 0;
    }

    boolean running() {
        return start > 0;
    }

    private long block(long ms) {
        return Math.max(0, ms - start) / blockMs;
    }

    boolean over(long ms) {
        return running() && block(ms) >= blocks();
    }

    private String at(long block) {
        String value = block >= blocks() ? what.normal : order[(int) (block % order.length)];
        return isLeftOut(value) ? what.normal : value;
    }

    /** What the camera should be on now. */
    String wanted(long ms) {
        return at(block(ms));
    }

    /** When the wanted value changes next, or Long.MAX_VALUE when it stays. */
    long nextChange(long ms) {
        for (long b = block(ms) + 1; b <= blocks(); b++) {
            if (!at(b).equals(at(b - 1))) {
                return start + b * blockMs;
            }
        }
        return Long.MAX_VALUE;
    }

    boolean isLeftOut(String value) {
        return what == Setting.PROFILE && leftOut.contains(value);
    }

    /** Its blocks stay on normal. Again: it is back in. */
    void leaveOut(String value) {
        leftOut = isLeftOut(value) ? leftOut.replace(value, "") : leftOut + value;
    }
}
