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

        /** The strip of a picture that the measuring needs. */
        SeamAuto.Strip strip(byte[] jpeg);

        /** Remembers what to go back to if the lining up is cut short; null when it is over. */
        void unfinished(Seam.Values backTo);

        /** How long the camera took for a change, or for the first picture after one, and what it has now. */
        void took(String what, long ms, Seam.Values now);
    }

    enum State { CONNECTING, READY, LOST, REFUSED }

    /** How the lining up by itself went. FITS: it already did. UNSURE: the camera is back on what it had. */
    enum Auto { NONE, RUNNING, DONE, FITS, UNSURE }

    private final Reolink camera;
    private final Seam seam;
    private final Screen screen;
    private final long pauseMs;
    /** The camera needs this long until its picture shows a change. */
    private final long settleMs;
    private Seam.Values wanted;
    private boolean lineUp;
    private boolean stopped;
    private Seam.Values backTo;
    volatile Auto auto = Auto.NONE;
    volatile State state = State.CONNECTING;
    volatile String wrong = "";
    /** The values from before the first change. */
    volatile Seam.Values before;

    SeamWork(Reolink camera, Seam.Values remembered, Seam.Values unfinished, Screen screen, long pauseMs, long settleMs) {
        this.camera = camera;
        this.screen = screen;
        this.pauseMs = pauseMs;
        this.settleMs = settleMs;
        before = remembered;
        backTo = unfinished;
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

    /** Lets the app find the values. Taps don't count until it is done. */
    synchronized void lineUp() {
        if (state == State.READY && auto != Auto.RUNNING) {
            lineUp = true;
            auto = Auto.RUNNING;
            wanted = null;
            notifyAll();
        }
    }

    /** Adds to what is already wanted. */
    synchronized void move(double distance, int x, int y) {
        Seam.Values from = wanted != null ? wanted : seam.now;
        if (state == State.READY && from != null) {
            want(new Seam.Values(from.distance + distance, from.x + x, from.y + y));
        }
    }

    synchronized void want(Seam.Values values) {
        if (state == State.READY && values != null && auto != Auto.RUNNING) {
            auto = Auto.NONE;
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
                    if (backTo != null) {
                        // Cut short last time, with the halves pushed apart: nobody wants to record that.
                        seam.set(backTo);
                        over();
                    }
                    if (before == null) {
                        before = seam.now;
                    }
                    wrong = "";
                    state = State.READY;
                    screen.news();
                }
                if (lineUpWanted()) {
                    screen.remember(before);
                    lineUpNow();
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
                    lineUp = false;
                    auto = auto == Auto.RUNNING ? Auto.UNSURE : auto;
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

    private synchronized boolean lineUpWanted() {
        boolean now = lineUp;
        lineUp = false;
        return now;
    }

    private void lineUpNow() throws IOException {
        Seam.Values from = seam.now;
        backTo = from;
        screen.unfinished(from);
        Seam.Values found = null;
        try {
            found = SeamAuto.find(from, this::look);
        } catch (Left e) {
            // Back to what it had.
        }
        boolean fits = found != null && found.equals(seam.within(found));
        boolean same = fits && Math.abs(found.x - from.x) <= 1 && Math.abs(found.y - from.y) <= 1;
        seam.set(fits && !same ? found : from);
        over();
        auto = same ? Auto.FITS : fits ? Auto.DONE : Auto.UNSURE;
    }

    private void over() {
        backTo = null;
        screen.unfinished(null);
    }

    /** The person left the screen. */
    private static final class Left extends IOException {
        private static final long serialVersionUID = 1;
    }

    private SeamAuto.Strip look(Seam.Values at) throws IOException {
        if (stopped()) {
            throw new Left();
        }
        seam.set(at);
        try {
            Thread.sleep(settleMs);
        } catch (InterruptedException e) {
            throw new Left();
        }
        byte[] jpeg = camera.picture();
        screen.picture(jpeg);
        return screen.strip(jpeg);
    }

    private synchronized boolean stopped() {
        return stopped;
    }

    private synchronized Seam.Values next() {
        return changing() ? wanted : null;
    }

    private synchronized void pause(boolean always) {
        try {
            if (!stopped && (always || !changing() && !lineUp)) {
                wait(pauseMs);
            }
        } catch (InterruptedException e) {
            stopped = true;
        }
    }
}
