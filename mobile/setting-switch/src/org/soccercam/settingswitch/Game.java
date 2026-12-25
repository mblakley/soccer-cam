package org.soccercam.settingswitch;

/** The order of the four profiles in a game, and when the next one is due. Times are the phone's, in milliseconds. */
final class Game {
    static final long BLOCK_MS = 450_000;
    /** Shorter only in a test build. */
    static long blockMs = BLOCK_MS;
    /** Before this, the second half can't have started: a slip of the finger must not throw the first half away. */
    private static long shortestHalf() {
        return blockMs * 8 / 3;
    }

    /** Warm-up, first half, second half. Each step changes one thing, and the game ends on A. */
    private static final String[] ORDER = {"ABDCA", "ABDC", "CDBA"};

    private int part;
    private int at;
    private long start;
    private String leftOut = "";
    private int waiting = -1;

    /** Goes on where saved() was. Anything else starts a new warm-up. */
    static Game from(String saved) {
        Game game = new Game();
        String[] parts = saved.split(";", -1);
        if (parts.length == 4 && parts[0].matches("[012]") && parts[1].matches("-1|[0-4]") && parts[2].matches("\\d{1,15}")) {
            game.part = Integer.parseInt(parts[0]);
            game.at = Integer.parseInt(parts[1]);
            game.start = Long.parseLong(parts[2]);
            game.leftOut = parts[3];
        }
        return game;
    }

    String saved() {
        return part + ";" + at + ";" + start + ";" + leftOut;
    }

    boolean warmUp() {
        return part == 0;
    }

    int half() {
        return part;
    }

    private String profile(int i) {
        String name = ORDER[part].substring(i, i + 1);
        return part > 0 && leftOut.contains(name) ? "A" : name;
    }

    /** The next step that changes something. A block whose time is over is not made up for. */
    private int step(String now, long ms) {
        for (int i = Math.max(0, at + 1); i < ORDER[part].length(); i++) {
            boolean over = part > 0 && i + 1 < ORDER[part].length() && ms >= start + (i + 1) * blockMs;
            if (!over && !profile(i).equals(now)) {
                return i;
            }
        }
        return -1;
    }

    /** Null when nothing is left to press. */
    String next(String now, long ms) {
        int i = step(now, ms);
        return i < 0 ? null : profile(i);
    }

    /** How long until the next press; negative when it is overdue, and Long.MAX_VALUE when no time is set. */
    long dueIn(String now, long ms) {
        int i = step(now, ms);
        return i < 0 || part == 0 ? Long.MAX_VALUE : start + i * blockMs - ms;
    }

    /** "Next" was pressed. It only counts once the camera has the profile. */
    void pressed(String now, long ms) {
        waiting = step(now, ms);
    }

    void normalPressed() {
        waiting = -1;
    }

    void reached(String value) {
        if (waiting >= 0 && value.equals(profile(waiting))) {
            at = waiting;
            waiting = -1;
        }
    }

    boolean canKickOff(String now, long ms) {
        return part == 0 || part == 1 && ms - start >= shortestHalf();
    }

    void kickOff(String now, long ms) {
        part++;
        start = ms;
        waiting = -1;
        at = now.equals(profile(0)) ? 0 : -1;
    }

    boolean isLeftOut(String name) {
        return leftOut.contains(name);
    }

    /** Its blocks stay on A. Again: it is back in. */
    void leaveOut(String name) {
        leftOut = isLeftOut(name) ? leftOut.replace(name, "") : leftOut + name;
    }
}
