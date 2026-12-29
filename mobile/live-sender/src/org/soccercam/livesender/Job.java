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

    /** True once nothing is left to do, so that the phone may sleep again. */
    default boolean finished() {
        return false;
    }
}
