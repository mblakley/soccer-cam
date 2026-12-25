package org.soccercam.settingswitch;

/**
 * Which value the camera should have at a moment after "Start". Only the clock decides, so a change that came late or an app that was
 * closed in between throws nothing off. The order runs forward and then backward, so that light and play even out, and starts again
 * until "Stop". Times are the phone's, in milliseconds.
 */
final class Plan {
    /** After this many rounds it ends by itself, on normal. */
    private static final int ROUNDS = 2;

    private final Setting what;
    private final String[] order;
    private final long blockMs;
    private long start;
    private String leftOut = "";

    Plan(Setting what, long blockMs) {
        this.what = what;
        this.blockMs = blockMs;
        order = what == Setting.PROFILE ? new String[] {"A", "B", "D", "C", "C", "D", "B", "A"}
                : new String[] {"145", "128", "128", "145", "145", "128", "128", "145"};
    }

    static long usualBlockMs(Setting what) {
        return what == Setting.PROFILE ? 450_000 : 180_000;
    }

    String saved() {
        return start + ";" + leftOut;
    }

    /** Goes on where saved() was. Anything else: not started. */
    Plan from(String saved) {
        if (saved.matches("\\d{1,15};[A-D]*")) {
            start = Long.parseLong(saved.substring(0, saved.indexOf(';')));
            leftOut = saved.substring(saved.indexOf(';') + 1);
        }
        return this;
    }

    void start(long ms) {
        start = ms;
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
        return running() && block(ms) >= (long) order.length * ROUNDS;
    }

    private String at(long block) {
        String value = block >= (long) order.length * ROUNDS ? what.normal : order[(int) (block % order.length)];
        return isLeftOut(value) ? what.normal : value;
    }

    /** What the camera should be on now. */
    String wanted(long ms) {
        return at(block(ms));
    }

    /** When the wanted value changes next, or Long.MAX_VALUE when it stays. */
    long nextChange(long ms) {
        for (long b = block(ms) + 1; b <= (long) order.length * ROUNDS; b++) {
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
