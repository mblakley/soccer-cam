package org.soccercam.livesender;

/** The shirt colours to pick from, as the letters of a team's name on the video, and what goes behind them. */
enum Kit {
    WHITE(0xffffff),
    BLACK(0x111111),
    GREY(0x9aa0a6),
    RED(0xff4b4b),
    MAROON(0x7b1230),
    ORANGE(0xff8a1f),
    YELLOW(0xffd600),
    GREEN(0x0e7a34),
    LIGHT_BLUE(0x6cc4ff),
    BLUE(0x1f4fd8),
    NAVY(0x14235a),
    PURPLE(0x6a2bb8);

    private static final int DARK = 0xff0f0f12;
    private static final int LIGHT = 0xffffffff;

    final int color;

    Kit(int color) {
        this.color = 0xff000000 | color;
    }

    /** Dark or white, whichever these letters are easier to read on. */
    int behind() {
        return contrast(color, DARK) >= contrast(color, LIGHT) ? DARK : LIGHT;
    }

    /** How well one colour reads on the other, from 1 to 21, as the web's accessibility rules count it. */
    static double contrast(int one, int other) {
        double a = light(one) + 0.05;
        double b = light(other) + 0.05;
        return Math.max(a, b) / Math.min(a, b);
    }

    private static double light(int color) {
        return 0.2126 * part(color >> 16) + 0.7152 * part(color >> 8) + 0.0722 * part(color);
    }

    private static double part(int value) {
        double v = (value & 255) / 255.0;
        return v <= 0.03928 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4);
    }
}
