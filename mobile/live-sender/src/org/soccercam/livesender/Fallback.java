package org.soccercam.livesender;

import java.io.IOException;
import java.net.Socket;
import java.util.function.LongSupplier;

/**
 * One way out, and a second one for when it doesn't work: the stream goes over a Wi-Fi with internet, and over mobile data when that
 * Wi-Fi fails. The second way is taken when the first can't connect, or when a connection made over it was lost soon after it began.
 */
final class Fallback implements Route {
    /** A connection that was lost sooner than this says that its way doesn't work. */
    static final long SHORT_MS = 60_000;

    private final Route first;
    private final Route second;
    private final LongSupplier clockMs;
    private volatile Route used;
    private volatile long since;
    private volatile boolean secondNext;

    Fallback(Route first, Route second) {
        this(first, second, () -> System.nanoTime() / 1_000_000);
    }

    Fallback(Route first, Route second, LongSupplier clockMs) {
        this.first = first;
        this.second = second;
        this.clockMs = clockMs;
        used = first;
    }

    @Override
    public Socket connect(String host, int port, int timeoutMs) throws IOException {
        Route one = secondNext ? second : first;
        Route other = secondNext ? first : second;
        try {
            return connected(one, one.connect(host, port, timeoutMs));
        } catch (IOException failed) {
            try {
                return connected(other, other.connect(host, port, timeoutMs));
            } catch (IOException alsoFailed) {
                IOException both = new IOException(failed.getMessage() + " " + alsoFailed.getMessage(), alsoFailed);
                both.addSuppressed(failed);
                throw both;
            }
        }
    }

    private Socket connected(Route over, Socket socket) {
        used = over;
        since = clockMs.getAsLong();
        secondNext = false;
        return socket;
    }

    @Override
    public void lost() {
        secondNext = used == first && clockMs.getAsLong() - since < SHORT_MS;
    }

    @Override
    public boolean mobile() {
        return used.mobile();
    }

    @Override
    public void close() {
        first.close();
        second.close();
    }
}
