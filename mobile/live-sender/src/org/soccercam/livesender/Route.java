package org.soccercam.livesender;

import java.io.IOException;
import java.net.InetSocketAddress;
import java.net.Socket;

/** One way out of the phone. A connection made here uses this way or fails: it never switches to another one. */
interface Route {
    /** Whichever network the phone prefers. For a phone that has only one. */
    Route ANY = (host, port, timeoutMs) -> {
        Socket socket = new Socket();
        try {
            socket.connect(new InetSocketAddress(host, port), timeoutMs);
            return socket;
        } catch (IOException e) {
            socket.close();
            throw e;
        }
    };

    Socket connect(String host, int port, int timeoutMs) throws IOException;

    /** True when what is sent this way counts as mobile data. */
    default boolean mobile() {
        return false;
    }

    /** Says that a connection made this way has died. */
    default void lost() {}

    /** Ends every wait and gives the network back. */
    default void close() {}
}
