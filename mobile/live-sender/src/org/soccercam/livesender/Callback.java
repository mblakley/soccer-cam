package org.soccercam.livesender;

import java.io.BufferedReader;
import java.io.Closeable;
import java.io.IOException;
import java.io.InputStreamReader;
import java.io.OutputStream;
import java.net.InetAddress;
import java.net.ServerSocket;
import java.net.Socket;
import java.net.SocketTimeoutException;
import java.net.URLDecoder;
import java.nio.charset.StandardCharsets;

/**
 * Where the browser comes back to after signing in: a listener on this phone alone (RFC 8252), which takes one code, and only
 * with the state this sign-in made. Plain Java.
 */
final class Callback implements Closeable {
    private static final String PATH = "/ttt/callback";
    private final ServerSocket server;
    final String redirect;

    Callback() throws IOException {
        server = new ServerSocket(0, 8, InetAddress.getByName("127.0.0.1"));
        redirect = "http://127.0.0.1:" + server.getLocalPort() + PATH;
    }

    /**
     * Waits for the browser and returns the code. `back` is a link that opens the app again, shown on the page the browser gets.
     */
    String await(String state, String back, long timeoutMs) throws IOException {
        long until = System.currentTimeMillis() + timeoutMs;
        while (true) {
            long left = until - System.currentTimeMillis();
            if (left <= 0) {
                throw new SocketTimeoutException("Sign-in took too long. Try again.");
            }
            server.setSoTimeout((int) left);
            try (Socket browser = server.accept()) {
                browser.setSoTimeout(5_000);
                String line = new BufferedReader(new InputStreamReader(browser.getInputStream(), StandardCharsets.US_ASCII)).readLine();
                String[] part = line == null ? new String[0] : line.split(" ");
                String[] target = part.length < 2 || !part[0].equals("GET") ? new String[] {""} : part[1].split("\\?", 2);
                boolean ours = target[0].equals(PATH) && target.length == 2 && state.equals(value(target[1], "state"));
                String code = ours ? value(target[1], "code") : null;
                // Cancel on the sign-in page comes back with an error and no code.
                boolean refused = ours && code == null && value(target[1], "error") != null;
                answer(browser.getOutputStream(), code != null ? "Signed in." : refused ? "Not signed in." : null, back);
                if (code != null) {
                    return code;
                }
                if (refused) {
                    throw new Refused();
                }
            } catch (SocketTimeoutException e) {
                // Nothing came, or a connection that said nothing: the time left decides.
            } catch (IllegalArgumentException e) {
                // An address that can't be read is somebody else's.
            }
        }
    }

    /** The person said no, so there is nothing more to wait for. */
    static final class Refused extends IOException {
        Refused() {
            super("Sign-in was cancelled.");
        }
    }

    private static String value(String query, String name) throws IOException {
        for (String one : query.split("&")) {
            if (one.startsWith(name + "=")) {
                return URLDecoder.decode(one.substring(name.length() + 1), "UTF-8");
            }
        }
        return null;
    }

    /** `said` is what the page says over the link back, or null for a request that isn't this sign-in's. */
    private static void answer(OutputStream out, String said, String back) throws IOException {
        boolean ok = said != null;
        String page = ok ? "<!doctype html><meta name=viewport content=\"width=device-width\"><body style=\"font:20px sans-serif;"
                + "text-align:center;padding:40px 20px\"><p>" + said + "</p><p><a href=\"" + back + "\">Back to Soccer-Cam Live</a></p>"
                // Tried by itself; a browser that holds that back leaves the link.
                + "<script>location.href=\"" + back + "\"</script>"
                : "Not found";
        byte[] body = page.getBytes(StandardCharsets.UTF_8);
        out.write(("HTTP/1.1 " + (ok ? "200 OK" : "404 Not Found") + "\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: "
                + body.length + "\r\nCache-Control: no-store\r\nReferrer-Policy: no-referrer\r\nConnection: close\r\n\r\n")
                .getBytes(StandardCharsets.US_ASCII));
        out.write(body);
        out.flush();
    }

    @Override
    public void close() throws IOException {
        server.close();
    }
}
