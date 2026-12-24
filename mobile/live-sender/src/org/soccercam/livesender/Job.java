package org.soccercam.livesender;

/** Something the service keeps running while the screen is off. */
interface Job {
    void start();

    void stop();

    /** One line for the log. */
    String summary();

    /** What the person sees. */
    String text();
}
