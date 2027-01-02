package org.soccercam.livesender;

import java.io.IOException;
import java.nio.ByteBuffer;

/**
 * Watches the camera's small stream while the full picture is held back, finds the play in it and
 * points the view there. When the small stream fails, the view stays where it is and the live stream goes on.
 */
final class Scout implements Relay.Follower {
    /** Takes the small stream's pictures. */
    interface Pictures {
        /** False: skip this one, which is much cheaper. */
        boolean wanted(long timeMs);

        /** Brightness, one byte a pixel, `stride` bytes a row. False ends the reading. */
        boolean picture(ByteBuffer brightness, int stride, int width, int height, long timeMs);
    }

    /** Opens the small stream; on a phone that is SmallStream. */
    interface Reader {
        void read(RtspSource from, Pictures to) throws IOException;
    }

    /** Four pictures a second, as in the recorded games that the settings were chosen on. */
    private static final long EVERY_MS = 250;

    private final String address;
    private final RtspSource.Login login;
    private final Route route;
    private final Reader reader;
    private volatile boolean[] field;
    private boolean[] used;
    private final Relay.CutSettings view;
    private volatile RtspSource source;
    private volatile boolean stopped;
    private volatile String state = "looking for it";
    private PlayFinder finder;
    private long next;
    private volatile long looked;
    private final Pictures eyes = new Pictures() {
        @Override
        public boolean wanted(long timeMs) {
            if (timeMs < next) {
                return false;
            }
            next = Math.max(next + EVERY_MS, timeMs + EVERY_MS / 2);
            return true;
        }

        @Override
        public boolean picture(ByteBuffer brightness, int stride, int width, int height, long timeMs) {
            boolean[] now = field;
            if (now != used) {
                used = now;
                finder.field(now);
            }
            finder.picture(Shrink.grey(brightness, stride, width, height, Outline.WIDTH, Outline.HEIGHT), timeMs);
            looked++;
            if (finder.sure()) {
                view.follow(finder.goal());
            }
            state = finder.sure() ? "" : "nothing moves on the field";
            return !stopped;
        }
    };

    Scout(String address, RtspSource.Login login, Route route, Reader reader, boolean[] field, Relay.CutSettings view) {
        this.address = address;
        this.login = login;
        this.route = route;
        this.reader = reader;
        this.field = field;
        this.view = view;
    }

    @Override
    public void field(boolean[] to) {
        field = to;
    }

    @Override
    public void start() {
        new Thread(this::run, "scout").start();
    }

    private void run() {
        while (!stopped) {
            used = field;
            finder = new PlayFinder(Outline.WIDTH, Outline.HEIGHT, view.widest(), used, new PlayFinder.Settings());
            next = 0;
            try {
                RtspSource from = new RtspSource(address, login, route);
                source = from;
                reader.read(from, eyes);
            } catch (IOException | RuntimeException e) {
                if (stopped) {
                    return;
                }
                state = "can't see the play (" + (e.getMessage() == null ? e.getClass().getSimpleName() : e.getMessage()) + ")";
            }
            for (int i = 0; i < 20 && !stopped; i++) {
                try {
                    Thread.sleep(100);
                } catch (InterruptedException e) {
                    return;
                }
            }
        }
    }

    @Override
    public void stop() {
        stopped = true;
        RtspSource from = source;
        if (from != null) {
            from.close();
        }
        route.close();
    }

    @Override
    public String text() {
        return !view.following() ? "You point the view" : state.isEmpty() ? "Following the play" : "Following: " + state;
    }

    @Override
    public String summary() {
        return " looked=" + looked + " goal=" + String.format(java.util.Locale.ROOT, "%.2f", view.goal()) + (state.isEmpty() ? "" : " scout=" + state);
    }
}
