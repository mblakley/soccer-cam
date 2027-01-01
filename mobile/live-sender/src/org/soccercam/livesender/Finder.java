package org.soccercam.livesender;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.net.DatagramPacket;
import java.net.DatagramSocket;
import java.net.InetAddress;
import java.net.Socket;
import java.net.SocketTimeoutException;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.security.SecureRandom;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Finds Reolink and Dahua cameras on a Wi-Fi the way Soccer-Cam's setup does (`video_grouper/cameras/discovery.py`): every
 * address is knocked on and asked what it is, without a password, and ONVIF discovery is tried beside it, which also gives a
 * name but is off on a new Reolink. Plain Java, so that it can be checked on a computer.
 */
final class Finder {
    enum Make { REOLINK, DAHUA }

    static final class Found {
        final String host;
        final Make make;
        /** What the camera calls itself, or its model; empty until it has told. */
        final String name;
        /** Tells one camera from another after a login; empty before. */
        final String serial;

        Found(String host, Make make, String name, String serial) {
            this.host = host;
            this.make = make;
            this.name = name;
            this.serial = serial;
        }

        /** What goes in the camera address field: a Reolink's number is enough, a Dahua needs the path to its stream. */
        String address() {
            return make == Make.DAHUA ? "rtsp://" + host + ":554/cam/realmonitor?channel=1&subtype=0" : host;
        }
    }

    /** Binds a datagram socket to the Wi-Fi. */
    interface Binder {
        void bind(DatagramSocket socket) throws IOException;
    }

    private static final int KNOCK_MS = 1_000;
    private static final int ANSWER_MS = 4_000;
    private static final int AT_ONCE = 64;

    private Finder() {}

    /** Whether a camera that answered can be the saved one: unless both tell a serial number and they differ. */
    static boolean same(String saved, String found) {
        return saved == null || saved.isEmpty() || found.isEmpty() || saved.equalsIgnoreCase(found);
    }

    /** The other addresses of the phone's network; of a large one only the 256 around the phone, as a sweep of more is no use. */
    static List<String> hosts(String mine, int prefix) {
        String[] part = mine.split("\\.");
        int own = 0;
        for (String one : part) {
            own = own << 8 | Integer.parseInt(one);
        }
        int bits = 32 - (prefix >= 22 && prefix <= 30 ? prefix : 24);
        int first = own >>> bits << bits;
        List<String> all = new ArrayList<>();
        for (int at = first + 1; at < first + (1 << bits) - 1; at++) {
            if (at != own) {
                all.add((at >>> 24) + "." + (at >> 16 & 255) + "." + (at >> 8 & 255) + "." + (at & 255));
            }
        }
        return all;
    }

    /** Asks every one of these addresses; returns the cameras among them, by address. */
    static List<Found> sweep(Route route, List<String> hosts, int port) throws InterruptedException {
        Found[] found = new Found[hosts.size()];
        ExecutorService pool = Executors.newFixedThreadPool(AT_ONCE);
        for (int i = 0; i < found.length; i++) {
            int at = i;
            pool.execute(() -> found[at] = ask(route, hosts.get(at), port));
        }
        pool.shutdown();
        if (!pool.awaitTermination(60, TimeUnit.SECONDS)) {
            pool.shutdownNow();
        }
        List<Found> cameras = new ArrayList<>();
        for (Found one : found) {
            if (one != null) {
                cameras.add(one);
            }
        }
        return cameras;
    }

    /** What is at this address, asked without a password: both makes say what they are when they turn a stranger away. */
    static Found ask(Route route, String host, int port) {
        try {
            String reolink = get(route, host, port, KNOCK_MS, "POST /cgi-bin/api.cgi?cmd=GetDevInfo&token=null",
                    "[{\"cmd\":\"GetDevInfo\",\"action\":0,\"param\":{}}]", "");
            if (reolink.startsWith("HTTP/1.") && reolink.contains(" 200") && reolink.contains("rspCode")) {
                return new Found(host, Make.REOLINK, "", "");
            }
            String dahua = get(route, host, port, KNOCK_MS, "GET /cgi-bin/magicBox.cgi?action=getSystemInfo", "", "");
            if (dahua.matches("(?s)HTTP/1\\.\\d 401.*") && dahua.toLowerCase(Locale.ROOT).contains("www-authenticate: digest")) {
                return new Found(host, Make.DAHUA, "", "");
            }
        } catch (IOException e) {
            // Nothing there, or nothing that speaks to us.
        }
        return null;
    }

    /** Logs in and asks the camera for its own name; the login is given back. */
    static Found identify(Route route, String host, int port, Make make, String user, String password) throws IOException {
        if (make == Make.DAHUA) {
            Map<String, String> info = dahua(route, host, port, "/cgi-bin/magicBox.cgi?action=getSystemInfo", user, password);
            Map<String, String> named = dahua(route, host, port, "/cgi-bin/magicBox.cgi?action=getMachineName", user, password);
            String name = named.getOrDefault("name", "");
            return new Found(host, make, name.isEmpty() ? info.getOrDefault("deviceType", "") : name,
                    info.getOrDefault("serialNumber", ""));
        }
        Reolink camera = new Reolink(route, host, port, user, password, ANSWER_MS);
        try {
            Object value = camera.call("GetDevInfo", 0, Map.of("DevInfo", Map.of("channel", 0))).get("value");
            Object info = value instanceof Map ? ((Map<?, ?>) value).get("DevInfo") : null;
            Map<?, ?> said = info instanceof Map ? (Map<?, ?>) info : Map.of();
            String name = text(said.get("name"));
            return new Found(host, make, name.isEmpty() ? text(said.get("model")) : name, text(said.get("serial")));
        } finally {
            camera.logout();
        }
    }

    private static String text(Object value) {
        return value instanceof String ? (String) value : "";
    }

    /** One request; the whole answer with its headers. */
    private static String get(Route route, String host, int port, int connectMs, String line, String body, String header)
            throws IOException {
        byte[] sent = body.getBytes(StandardCharsets.UTF_8);
        try (Socket socket = route.connect(host, port, connectMs)) {
            socket.setSoTimeout(ANSWER_MS);
            String head = line + " HTTP/1.0\r\nHost: " + host + "\r\n" + header
                    + (sent.length > 0 ? "Content-Type: application/json\r\nContent-Length: " + sent.length + "\r\n" : "")
                    + "Connection: close\r\n\r\n";
            ByteArrayOutputStream out = new ByteArrayOutputStream();
            out.write(head.getBytes(StandardCharsets.UTF_8));
            out.write(sent);
            socket.getOutputStream().write(out.toByteArray());
            ByteArrayOutputStream got = new ByteArrayOutputStream();
            InputStream in = socket.getInputStream();
            byte[] part = new byte[4096];
            try {
                for (int n = in.read(part); n >= 0 && got.size() < 65_536; n = in.read(part)) {
                    got.write(part, 0, n);
                }
            } catch (SocketTimeoutException e) {
                // A device that keeps the connection open: what has come is the answer.
            }
            return new String(got.toByteArray(), StandardCharsets.UTF_8);
        }
    }

    /** Dahua's answers are lines of `name=value`, behind a digest login. */
    private static Map<String, String> dahua(Route route, String host, int port, String path, String user, String password)
            throws IOException {
        String first = get(route, host, port, ANSWER_MS, "GET " + path, "", "");
        String realm = quoted(first, "realm");
        String nonce = quoted(first, "nonce");
        boolean counted = quoted(first, "qop").contains("auth");
        byte[] random = new byte[8];
        new SecureRandom().nextBytes(random);
        String cnonce = hex(random);
        String start = md5(user + ":" + realm + ":" + password);
        String what = md5("GET:" + path);
        String response = md5(counted ? start + ":" + nonce + ":00000001:" + cnonce + ":auth:" + what : start + ":" + nonce + ":" + what);
        String opaque = quoted(first, "opaque");
        String header = "Authorization: Digest username=\"" + user + "\", realm=\"" + realm + "\", nonce=\"" + nonce + "\", uri=\""
                + path + "\", response=\"" + response + "\"" + (opaque.isEmpty() ? "" : ", opaque=\"" + opaque + "\"")
                + (counted ? ", qop=auth, nc=00000001, cnonce=\"" + cnonce + "\"" : "") + "\r\n";
        String answer = get(route, host, port, ANSWER_MS, "GET " + path, "", header);
        if (answer.matches("(?s)HTTP/1\\.\\d 401.*")) {
            throw new IOException("The camera refused the login. Is the password right?");
        }
        int body = answer.indexOf("\r\n\r\n");
        if (!answer.matches("(?s)HTTP/1\\.\\d 200.*") || body < 0) {
            throw new IOException("Unexpected answer");
        }
        Map<String, String> values = new LinkedHashMap<>();
        for (String line : answer.substring(body + 4).split("\r?\n")) {
            int equals = line.indexOf('=');
            if (equals > 0) {
                values.put(line.substring(0, equals).trim(), line.substring(equals + 1).trim());
            }
        }
        return values;
    }

    private static String quoted(String text, String name) {
        Matcher m = Pattern.compile("\\b" + name + "=\"([^\"]*)\"").matcher(text);
        return m.find() ? m.group(1) : "";
    }

    private static String md5(String text) {
        try {
            return hex(MessageDigest.getInstance("MD5").digest(text.getBytes(StandardCharsets.UTF_8)));
        } catch (NoSuchAlgorithmException e) {
            throw new IllegalStateException(e);
        }
    }

    private static String hex(byte[] bytes) {
        StringBuilder hex = new StringBuilder();
        for (byte b : bytes) {
            hex.append(String.format("%02x", b));
        }
        return hex.toString();
    }

    /** ONVIF discovery: one question to everybody, answered by cameras that have it switched on, with their names. */
    static List<Found> onvif(Binder binder, int waitMs) {
        String probe = "<?xml version=\"1.0\" encoding=\"UTF-8\"?><s:Envelope xmlns:s=\"http://www.w3.org/2003/05/soap-envelope\""
                + " xmlns:a=\"http://schemas.xmlsoap.org/ws/2004/08/addressing\""
                + " xmlns:d=\"http://schemas.xmlsoap.org/ws/2005/04/discovery\" xmlns:dn=\"http://www.onvif.org/ver10/network/wsdl\">"
                + "<s:Header><a:Action>http://schemas.xmlsoap.org/ws/2005/04/discovery/Probe</a:Action><a:MessageID>uuid:"
                + java.util.UUID.randomUUID() + "</a:MessageID><a:To>urn:schemas-xmlsoap-org:ws:2005:04:discovery</a:To></s:Header>"
                + "<s:Body><d:Probe><d:Types>dn:NetworkVideoTransmitter</d:Types></d:Probe></s:Body></s:Envelope>";
        List<Found> found = new ArrayList<>();
        try (DatagramSocket socket = new DatagramSocket()) {
            binder.bind(socket);
            byte[] ask = probe.getBytes(StandardCharsets.UTF_8);
            socket.send(new DatagramPacket(ask, ask.length, InetAddress.getByName("239.255.255.250"), 3702));
            long until = System.nanoTime() + waitMs * 1_000_000L;
            byte[] room = new byte[65_535];
            for (long left = waitMs; left > 0; left = (until - System.nanoTime()) / 1_000_000) {
                socket.setSoTimeout((int) left);
                DatagramPacket answer = new DatagramPacket(room, room.length);
                socket.receive(answer);
                Found one = probeMatch(answer.getAddress().getHostAddress(),
                        new String(room, 0, answer.getLength(), StandardCharsets.UTF_8));
                if (one != null) {
                    found.add(one);
                }
            }
        } catch (IOException e) {
            // The time is up, or this Wi-Fi does not pass such questions on: the sweep finds the cameras anyway.
        }
        return found;
    }

    /** The camera in an ONVIF answer from `host`, or null when it is not a Reolink or a Dahua. */
    static Found probeMatch(String host, String xml) {
        String lower = xml.toLowerCase(Locale.ROOT);
        Make make = lower.contains("reolink") ? Make.REOLINK
                : lower.contains("dahua") || lower.contains("amcrest") ? Make.DAHUA : null;
        if (make == null) {
            return null;
        }
        Matcher name = Pattern.compile("onvif://www\\.onvif\\.org/name/([^\\s<]+)").matcher(xml);
        Matcher model = Pattern.compile("onvif://www\\.onvif\\.org/hardware/([^\\s<]+)").matcher(xml);
        String said = name.find() ? name.group(1) : model.find() ? model.group(1) : "";
        try {
            said = java.net.URLDecoder.decode(said, "UTF-8");
        } catch (java.io.UnsupportedEncodingException | IllegalArgumentException e) {
            // Shown as it came.
        }
        return new Found(host, make, said, "");
    }

    /** One entry for each address: the sweep says what a camera is, ONVIF what it is called. */
    static List<Found> merge(List<Found> swept, List<Found> said) {
        Map<String, Found> all = new LinkedHashMap<>();
        for (Found one : said) {
            all.put(one.host, one);
        }
        for (Found one : swept) {
            Found other = all.get(one.host);
            all.put(one.host, other == null ? one : new Found(one.host, one.make, other.name, ""));
        }
        List<Found> sorted = new ArrayList<>(all.values());
        sorted.sort(java.util.Comparator.comparing((Found f) -> f.host.length()).thenComparing(f -> f.host));
        return sorted;
    }
}
