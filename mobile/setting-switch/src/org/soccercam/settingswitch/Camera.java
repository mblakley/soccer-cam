package org.soccercam.settingswitch;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.net.Socket;
import java.nio.charset.StandardCharsets;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import org.soccercam.livesender.Route;

/**
 * A Reolink camera's settings. It can change the picture or the exposure settings, and has no call for any other.
 * The camera allows five logins at a time and keeps each for an hour, and it needs one itself to switch its recording on. So every
 * login is given back, and one that could not be given back is used again.
 */
final class Camera {
    /** The camera answered, and the answer was no: nothing was done. */
    static final class Refused extends IOException {
        private static final long serialVersionUID = 1;
        final int code;

        Refused(String what, int code) {
            super(what);
            this.code = code;
        }
    }

    /** Everything that must stay as it is, and the name of its block in the answer. */
    static final Map<String, String> BLOCKS = new LinkedHashMap<>();

    static {
        BLOCKS.put("GetImage", "Image");
        BLOCKS.put("GetIsp", "Isp");
        BLOCKS.put("GetEnc", "Enc");
        BLOCKS.put("GetRecV20", "Rec");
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

    Camera(Route route, String host, int port, String user, String password, int timeoutMs) {
        this.route = route;
        this.host = host;
        this.port = port;
        this.user = user;
        this.password = password;
        this.timeoutMs = timeoutMs;
    }

    /** Looks for the one camera on the phone's network, without sending a login. Address: the phone's own. */
    static String find(Route route, String address, int port) throws IOException {
        String net = address.substring(0, address.lastIndexOf('.') + 1);
        java.util.concurrent.ExecutorService many = java.util.concurrent.Executors.newFixedThreadPool(64);
        List<String> found = java.util.Collections.synchronizedList(new java.util.ArrayList<>());
        for (int i = 1; i < 255; i++) {
            String host = net + i;
            many.execute(() -> {
                try {
                    new Camera(route, host, port, "", "", 1_500).post("GetTime", Map.of());
                    found.add(host);
                } catch (Refused e) {
                    found.add(host);
                } catch (IOException | RuntimeException e) {
                    // Nothing there, or something else.
                }
            });
        }
        many.shutdown();
        try {
            many.awaitTermination(30, java.util.concurrent.TimeUnit.SECONDS);
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
        }
        if (found.size() != 1) {
            throw new IOException(found.isEmpty() ? "No camera found on this Wi-Fi. Is the camera on, and is the phone on the router's Wi-Fi?"
                    : "More than one camera found: " + String.join(", ", found) + ". Type the address.");
        }
        return found.get(0);
    }

    /** All settings that are compared, by block name. */
    Map<String, Object> read() throws IOException {
        Map<String, Object> all = new LinkedHashMap<>();
        for (Map.Entry<String, String> e : BLOCKS.entrySet()) {
            Object block = call(e.getKey(), Map.of("channel", 0)).get(e.getValue());
            if (!(block instanceof Map)) {
                throw new IOException("The camera's answer has no " + e.getValue() + " settings");
            }
            all.put(e.getValue(), block);
        }
        return all;
    }

    /** How the two pictures are lined up. This app only reads it. A camera with one lens refuses. */
    Object seam() throws IOException {
        return call("GetStitch", Map.of("channel", 0)).get("stitch");
    }

    void set(Setting what, Object block) throws IOException {
        call("Set" + what.block, Map.of(what.block, block));
    }

    /** The picture of this moment, as a JPEG. */
    byte[] picture() throws IOException {
        if (token == null) {
            login();
        }
        String ask = "GET /cgi-bin/api.cgi?cmd=Snap&channel=0&rs=now&width=1536&height=432&token=" + token + " HTTP/1.0\r\nHost: " + host
                + "\r\nConnection: close\r\n\r\n";
        try (Socket socket = route.connect(host, port, timeoutMs)) {
            socket.setSoTimeout(timeoutMs);
            socket.getOutputStream().write(ask.getBytes(StandardCharsets.UTF_8));
            byte[] all = socket.getInputStream().readNBytes(MAX_PICTURE);
            int start = new String(all, 0, Math.min(all.length, 4096), StandardCharsets.ISO_8859_1).indexOf("\r\n\r\n") + 4;
            if (start < 4 || all.length < start + 4 || (all[start] & 255) != 0xff || (all[start + 1] & 255) != 0xd8) {
                throw new IOException("The camera sent no picture");
            }
            return java.util.Arrays.copyOfRange(all, start, all.length);
        }
    }

    /** The camera's clock: year, month, day, hour, minute, second. */
    int[] clock() throws IOException {
        Object time = call("GetTime", Map.of()).get("Time");
        String[] names = {"year", "mon", "day", "hour", "min", "sec"};
        int[] out = new int[names.length];
        for (int i = 0; i < out.length; i++) {
            Object part = time instanceof Map ? ((Map<?, ?>) time).get(names[i]) : null;
            if (!(part instanceof Number)) {
                throw new IOException("The camera's answer has no time");
            }
            out[i] = ((Number) part).intValue();
        }
        return out;
    }

    /** The camera's time now, and until when its newest file of the last ten minutes goes: null when there is none. */
    java.time.LocalDateTime[] newest() throws IOException {
        int[] c = clock();
        java.time.LocalDateTime now = java.time.LocalDateTime.of(c[0], c[1], c[2], c[3], c[4], c[5]);
        java.time.LocalDateTime from = now.minusMinutes(10);
        if (from.toLocalDate().isBefore(now.toLocalDate())) {
            from = now.toLocalDate().atStartOfDay();
        }
        Object result = call("Search", Map.of("Search", Map.of("channel", 0, "onlyStatus", 0, "streamType", "main", "StartTime", time(from),
                "EndTime", time(now)))).get("SearchResult");
        Object files = result instanceof Map ? ((Map<?, ?>) result).get("File") : null;
        java.time.LocalDateTime newest = null;
        for (Object file : files instanceof List ? (List<?>) files : List.of()) {
            if (((Map<?, ?>) file).get("EndTime") instanceof Map) {
                Map<?, ?> e = (Map<?, ?>) ((Map<?, ?>) file).get("EndTime");
                java.time.LocalDateTime end = java.time.LocalDateTime.of(part(e, "year"), part(e, "mon"), part(e, "day"), part(e, "hour"),
                        part(e, "min"), part(e, "sec"));
                newest = newest == null || end.isAfter(newest) ? end : newest;
            }
        }
        return new java.time.LocalDateTime[] {now, newest};
    }

    private static int part(Map<?, ?> time, String name) throws IOException {
        if (!(time.get(name) instanceof Number)) {
            throw new IOException("The camera's answer has no time");
        }
        return ((Number) time.get(name)).intValue();
    }

    private static Map<String, Object> time(java.time.LocalDateTime t) {
        return Map.of("year", t.getYear(), "mon", t.getMonthValue(), "day", t.getDayOfMonth(), "hour", t.getHour(), "min", t.getMinute(),
                "sec", t.getSecond());
    }

    void logout() {
        if (token == null) {
            return;
        }
        try {
            post("Logout", Map.of());
            token = null;
        } catch (Refused e) {
            token = null;
        } catch (IOException e) {
            // Not given back: the next call uses it again.
        }
    }

    private Map<?, ?> call(String command, Object param) throws IOException {
        boolean fresh = token == null;
        if (fresh) {
            login();
        }
        try {
            return post(command, param);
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
        return post(command, param);
    }

    private void login() throws IOException {
        try {
            Map<?, ?> value = post("Login", Map.of("User", Map.of("userName", user, "password", password)));
            Object given = value.get("Token") instanceof Map ? ((Map<?, ?>) value.get("Token")).get("name") : null;
            if (!(given instanceof String)) {
                throw new IOException("The camera's answer has no login");
            }
            token = (String) given;
        } catch (Refused e) {
            throw new Refused(e.code == TOO_MANY_LOGINS ? "The camera has too many logins at the moment."
                    : "The camera refused the login. Is the password right?", e.code);
        }
    }

    private Map<?, ?> post(String command, Object param) throws IOException {
        byte[] body = Json.write(List.of(new LinkedHashMap<>(Map.of("cmd", command, "action", 0, "param", param))))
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
        return reply.get("value") instanceof Map ? (Map<?, ?>) reply.get("value") : Map.of();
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
