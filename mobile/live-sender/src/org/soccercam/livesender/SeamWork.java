package org.soccercam.livesender;

import java.io.IOException;

/**
 * The work behind the screen: a fresh picture about every second, and a change as soon as one is wanted. Taps that come faster than
 * the camera answers are added up. After an error only what the camera says counts, and what was wanted is dropped.
 */
final class SeamWork implements Runnable {
    /** Told about everything on the worker's own thread. */
    interface Screen {
        void picture(byte[] jpeg);

        /** Something changed: look at the fields. */
        void news();

        /** Remembers the values from before the first change; null when they are no longer needed. */
        void remember(Seam.Values before);

        /** How long the camera took for a change, or for the first picture after one, and what it has now. */
        void took(String what, long ms, Seam.Values now);
    }

    enum State { CONNECTING, READY, LOST, REFUSED }

    private final Reolink camera;
    private final Seam seam;
    private final Screen screen;
    private final long pauseMs;
    private Seam.Values wanted;
    private boolean stopped;
    volatile State state = State.CONNECTING;
    volatile String wrong = "";
    /** The values from before the first change. */
    volatile Seam.Values before;

    SeamWork(Reolink camera, Seam.Values remembered, Screen screen, long pauseMs) {
        this.camera = camera;
        this.screen = screen;
        this.pauseMs = pauseMs;
        before = remembered;
        seam = new Seam(camera);
    }

    /** What the camera has, or null while that isn't known. */
    Seam.Values now() {
        return seam.now;
    }

    Seam.Values factory() {
        return seam.factory;
    }

    synchronized boolean changing() {
        return wanted != null && !wanted.equals(seam.now);
    }

    /** Adds to what is already wanted. */
    synchronized void move(double distance, int x, int y) {
        Seam.Values from = wanted != null ? wanted : seam.now;
        if (state == State.READY && from != null) {
            want(new Seam.Values(from.distance + distance, from.x + x, from.y + y));
        }
    }

    synchronized void want(Seam.Values values) {
        if (state == State.READY && values != null) {
            wanted = seam.within(values);
            notifyAll();
        }
    }

    synchronized void stop() {
        stopped = true;
        notifyAll();
    }

    @Override
    public void run() {
        while (!stopped()) {
            try {
                if (state != State.READY) {
                    seam.read();
                    if (before == null) {
                        before = seam.now;
                    }
                    wrong = "";
                    state = State.READY;
                    screen.news();
                }
                Seam.Values next = next();
                if (next != null) {
                    screen.remember(before);
                    screen.news();
                    long from = System.nanoTime();
                    seam.set(next);
                    screen.took("change", (System.nanoTime() - from) / 1_000_000, seam.now);
                    screen.news();
                }
                long from = System.nanoTime();
                screen.picture(camera.picture());
                if (next != null) {
                    screen.took("picture", (System.nanoTime() - from) / 1_000_000, seam.now);
                }
                pause(false);
            } catch (IOException | RuntimeException e) {
                synchronized (this) {
                    wanted = null;
                    // Asking again and again with a wrong password could lock the camera's login.
                    state = e instanceof Reolink.Refused ? State.REFUSED : State.LOST;
                }
                wrong = String.valueOf(e.getMessage());
                screen.news();
                if (state == State.REFUSED) {
                    break;
                }
                pause(true);
            }
        }
        camera.logout();
    }

    private synchronized boolean stopped() {
        return stopped;
    }

    private synchronized Seam.Values next() {
        return changing() ? wanted : null;
    }

    private synchronized void pause(boolean always) {
        try {
            if (!stopped && (always || !changing())) {
                wait(pauseMs);
            }
        } catch (InterruptedException e) {
            stopped = true;
        }
    }
}
