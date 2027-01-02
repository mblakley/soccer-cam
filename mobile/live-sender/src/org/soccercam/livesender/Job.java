package org.soccercam.livesender;

/** Something the service keeps running while the screen is off. */
interface Job {
    void start();

    void stop();

    /**
     * The person wants to end it: sends what is still on its way, then `finished` turns true. False when there is
     * nothing to wait for, or when the person asks again: then `stop` is right.
     */
    default boolean finish() {
        return false;
    }

    default boolean finishing() {
        return false;
    }

    /** One line for the log. */
    String summary();

    /** What the person sees. */
    String text();

    /** Whether viewers are getting pictures, for the sign at the top of the screen. */
    enum Air { NONE, STARTING, LIVE, RECONNECTING, FAILED }

    default Air air() {
        return Air.NONE;
    }

    /** How long ago the first picture went out. */
    default long airMs() {
        return 0;
    }

    /** The numbers behind {@link #text}, for the tiles of the live screen; null when a job has none. */
    final class Reading {
        String camera = "";
        String internet = "";
        boolean mobile;
        /** The connection is slow, and the picture softer for it. */
        boolean slow;
        /** The camera's pictures arrive late. */
        boolean late;
        long bytes;
    }

    default Reading reading() {
        return null;
    }

    /** True once nothing is left to do, so that the phone may sleep again. */
    default boolean finished() {
        return false;
    }
}
