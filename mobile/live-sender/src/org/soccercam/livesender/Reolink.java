package org.soccercam.livesender;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.net.Socket;
import java.nio.charset.StandardCharsets;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Asks a Reolink camera over its web address. The camera allows five logins at a time and keeps each for an hour, and it needs one
 * itself to switch its recording on. So every login is given back, and one that could not be given back is used again.
 */
final class Reolink {
    /** The camera answered, and the answer was no: nothing was done. */
    static final class Refused extends IOException {
        private static final long serialVersionUID = 1;
        final int code;

        Refused(String what, int code) {
            super(what);
            this.code = code;
        }
    }

    private static final int NOT_LOGGED_IN = -6;
    private static final int TOO_MANY_LOGINS = -5;
    private static final int MAX_ANSWER = 1 << 20;
    private static final int MAX_PICTURE = 16 << 20;

    private final Route route;
    private final String host;
    private final int port;
    private final String user;
    private final String password;
    private final int timeoutMs;
    private String token;

    Reolink(Route route, String host, int port, String user, String password, int timeoutMs) {
        this.route = route;
        this.host = host;
        this.port = port;
        this.user = user;
        this.password = password;
        this.timeoutMs = timeoutMs;
    }

    /** The picture of this moment in full size, as a JPEG. */
    byte[] picture() throws IOException {
        if (token == null) {
            login();
        }
        String ask = "GET /cgi-bin/api.cgi?cmd=Snap&channel=0&rs=now&token=" + token + " HTTP/1.0\r\nHost: " + host
                + "\r\nConnection: close\r\n\r\n";
        try (Socket socket = route.connect(host, port, timeoutMs)) {
            socket.setSoTimeout(timeoutMs);
            socket.getOutputStream().write(ask.getBytes(StandardCharsets.UTF_8));
            ByteArrayOutputStream got = new ByteArrayOutputStream();
            InputStream in = socket.getInputStream();
            byte[] part = new byte[1 << 16];
            for (int n = in.read(part); n >= 0 && got.size() < MAX_PICTURE; n = in.read(part)) {
                got.write(part, 0, n);
            }
            byte[] all = got.toByteArray();
            int start = new String(all, 0, Math.min(all.length, 4096), StandardCharsets.ISO_8859_1).indexOf("\r\n\r\n") + 4;
            if (start < 4 || all.length < start + 4 || (all[start] & 255) != 0xff || (all[start + 1] & 255) != 0xd8) {
                throw new IOException("The camera sent no picture");
            }
            return java.util.Arrays.copyOfRange(all, start, all.length);
        }
    }

    void logout() {
        if (token == null) {
            return;
        }
        try {
            post("Logout", 0, Map.of());
            token = null;
        } catch (Refused e) {
            token = null;
        } catch (IOException e) {
            // Not given back: the next call uses it again.
        }
    }

    /** The whole answer: the values are in it under `value`. */
    Map<?, ?> call(String command, int action, Object param) throws IOException {
        boolean fresh = token == null;
        if (fresh) {
            login();
        }
        try {
            return post(command, action, param);
        } catch (Refused e) {
            if (e.code != NOT_LOGGED_IN) {
                throw e;
            }
            token = null;
            if (fresh) {
                throw e;
            }
        }
        login();
        return post(command, action, param);
    }

    private void login() throws IOException {
        try {
            Object value = post("Login", 0, Map.of("User", Map.of("userName", user, "password", password))).get("value");
            Object box = value instanceof Map ? ((Map<?, ?>) value).get("Token") : null;
            Object given = box instanceof Map ? ((Map<?, ?>) box).get("name") : null;
            if (!(given instanceof String)) {
                throw new IOException("The camera's answer has no login");
            }
            token = (String) given;
        } catch (Refused e) {
            throw new Refused(e.code == TOO_MANY_LOGINS ? "The camera has too many logins at the moment."
                    : "The camera refused the login. Is the password right?", e.code);
        }
    }

    private Map<?, ?> post(String command, int action, Object param) throws IOException {
        byte[] body = Json.write(List.of(new LinkedHashMap<>(Map.of("cmd", command, "action", action, "param", param))))
                .getBytes(StandardCharsets.UTF_8);
        // HTTP 1.0 on purpose: to 1.1 this camera answers in chunks.
        String head = "POST /cgi-bin/api.cgi?cmd=" + command + "&token=" + (token == null ? "null" : token) + " HTTP/1.0\r\nHost: " + host
                + "\r\nContent-Type: application/json\r\nContent-Length: " + body.length + "\r\nConnection: close\r\n\r\n";
        String answer;
        try (Socket socket = route.connect(host, port, timeoutMs)) {
            socket.setSoTimeout(timeoutMs);
            ByteArrayOutputStream out = new ByteArrayOutputStream();
            out.write(head.getBytes(StandardCharsets.UTF_8));
            out.write(body);
            socket.getOutputStream().write(out.toByteArray());
            answer = answer(socket.getInputStream());
        }
        Object list = Json.read(answer);
        Object first = list instanceof List && !((List<?>) list).isEmpty() ? ((List<?>) list).get(0) : null;
        if (!(first instanceof Map) || !(((Map<?, ?>) first).get("code") instanceof Number)) {
            throw new IOException("Unexpected answer");
        }
        Map<?, ?> reply = (Map<?, ?>) first;
        if (((Number) reply.get("code")).intValue() != 0) {
            Object error = reply.get("error");
            Object code = error instanceof Map ? ((Map<?, ?>) error).get("rspCode") : null;
            int number = code instanceof Number ? ((Number) code).intValue() : 0;
            throw new Refused("The camera refused " + command + " (" + number + ").", number);
        }
        return reply;
    }

    /** The body of an answer. Half an answer is an error, never a short answer. */
    private static String answer(InputStream in) throws IOException {
        ByteArrayOutputStream all = new ByteArrayOutputStream();
        byte[] part = new byte[8192];
        for (int n = in.read(part); n >= 0; n = in.read(part)) {
            all.write(part, 0, n);
            if (all.size() > MAX_ANSWER) {
                throw new IOException("The answer is too long");
            }
            String text = new String(all.toByteArray(), StandardCharsets.ISO_8859_1);
            int end = text.indexOf("\r\n\r\n");
            if (end < 0) {
                continue;
            }
            String[] head = text.substring(0, end).split("\r\n");
            if (!head[0].matches("HTTP/1\\.\\d 200.*")) {
                throw new IOException("This is not the camera, or it is busy");
            }
            for (String line : head) {
                if (line.toLowerCase(java.util.Locale.ROOT).startsWith("content-length:")) {
                    int length = Integer.parseInt(line.substring(15).trim());
                    if (all.size() - end - 4 >= length) {
                        return new String(all.toByteArray(), end + 4, length, StandardCharsets.UTF_8);
                    }
                }
            }
        }
        // No length given: the whole answer has come when the camera closes. A cut-off one is not valid JSON.
        byte[] bytes = all.toByteArray();
        int end = new String(bytes, StandardCharsets.ISO_8859_1).indexOf("\r\n\r\n");
        if (end < 0) {
            throw new IOException("The camera closed the connection");
        }
        return new String(bytes, end + 4, bytes.length - end - 4, StandardCharsets.UTF_8);
    }
}
