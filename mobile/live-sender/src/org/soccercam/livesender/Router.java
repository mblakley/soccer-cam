package org.soccercam.livesender;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.net.Socket;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.function.Consumer;
import javax.net.ssl.SSLParameters;
import javax.net.ssl.SSLSocket;
import javax.net.ssl.SSLSocketFactory;

/**
 * Asks a GL.iNet travel router (software 4.x) to join a Wi-Fi as a "repeater", over its own web interface at `/rpc`. The router
 * stays the router of the camera and the phone: only its way to the internet changes. Nothing else of it is ever set (while
 * someone signs in on the Wi-Fi's web page, the router itself pauses what would block that page), so the
 * camera keeps seeing the same router, and goes on recording. Neither the password nor anything made from it is logged.
 */
final class Router {
    /** The router answered, and the answer was no. */
    static final class Refused extends IOException {
        private static final long serialVersionUID = 1;
        final int code;

        Refused(String what, int code) {
            super(what);
            this.code = code;
        }
    }

    /** What answers at the router's address doesn't talk like a GL.iNet router. */
    static final class NotThisKind extends IOException {
        private static final long serialVersionUID = 1;

        NotThisKind(String what) {
            super(what);
        }
    }

    /** The phone is on the Wi-Fi of some other router: nothing is sent to it. */
    static final class OtherWifi extends IOException {
        private static final long serialVersionUID = 1;

        OtherWifi(String what) {
            super(what);
        }
    }

    /** The router's address, asked every time: it can change when the router joins a Wi-Fi. */
    interface Address {
        String get() throws IOException;
    }

    static final int DENIED = -32000;
    static final int LOCKED_OUT = -32003;

    /** A Wi-Fi the router sees. */
    static final class Seen {
        final String name;
        final int signal;
        final boolean locked;

        Seen(String name, int signal, boolean locked) {
            this.name = name;
            this.signal = signal;
            this.locked = locked;
        }
    }

    /** The Wi-Fi the router is joined to, or is trying to join. */
    static final class Joined {
        /** 0 not in use, 1 connecting, 2 connected, 3 failed, 4 resting because a cable or modem has internet. */
        int state;
        String name = "";
        String fail = "";
        String address = "";
        String gateway = "";
        boolean signInPage;
        /** Where the router found that page, or empty. */
        String signInAt = "";
        /** The router has paused its own name service settings, VPN and filters, so that the page can be reached. */
        boolean loginMode;
    }

    /** How joining ended. */
    enum End {
        /** The router is on it and the internet answers. */
        ONLINE,
        /** On it, but it wants someone to sign in on a web page first. */
        SIGN_IN,
        /** On it, and no internet. */
        NO_INTERNET,
        WRONG_PASSWORD,
        NOT_FOUND,
        NO_ADDRESS,
        /** Its addresses are the same as the router's own, so it was left again. */
        SAME_ADDRESSES,
        /** The router didn't say in time. */
        SILENT,
        /** The phone is not on the router's Wi-Fi, and didn't come back in time. */
        AWAY
    }

    private static final int MAX_ANSWER = 1 << 20;
    private static final String PROBE_HOST = "connectivitycheck.gstatic.com";
    /** Some places let the usual test page through before anyone has signed in, so this one is asked over TLS as well. */
    private static final String SECURE_PROBE_HOST = "www.google.com";
    /**
     * Opened in turn until one leads to the sign-in page. They are plain http: a place can't put its own page in front of an
     * https one. The second is for places that let the first one through, the third has no name, for when names are not answered
     * before the sign-in.
     */
    static final String[] SIGN_IN_TRIES = {"http://" + PROBE_HOST + "/generate_204", "http://neverssl.com/", "http://1.1.1.1/"};

    private final Route route;
    private final Address address;
    private final String password;
    /** How long the phone is waited for, in all, when it has left the router's Wi-Fi. */
    long waitMs = 4 * 60_000;
    /** How long a joining router is waited for, how often it is asked, and how long one answer may take. */
    long joinMs = 90_000;
    long internetMs = 20_000;
    long pollMs = 2_000;
    /** How long the router may take to get ready for a sign-in page. */
    long loginModeMs = 8_000;
    int answerMs = 8_000;
    int scanMs = 60_000;
    String probeHost = PROBE_HOST;
    int probePort = 80;
    /** Null: the plain page alone is believed. */
    String secureProbeHost = SECURE_PROBE_HOST;
    int webPort = 80;
    private volatile boolean stopped;
    private volatile String session;
    /** The first login's salt: it tells this router from any other the phone might drift to. */
    private String salt;

    Router(Route route, Address address, String password) {
        this.route = route;
        this.address = address;
        this.password = password;
    }

    void stop() {
        stopped = true;
    }

    void login() throws IOException {
        session = null;
        Map<?, ?> challenge = map(ask("challenge", Map.of("username", "root"), answerMs));
        Object kind = challenge.get("alg");
        Object given = challenge.get("salt");
        Object nonce = challenge.get("nonce");
        if (!(kind instanceof Number) || !(given instanceof String) || !(nonce instanceof String)) {
            throw new NotThisKind("This is not a GL.iNet router, or its software is too old.");
        }
        if (salt != null && !salt.equals(given)) {
            throw new OtherWifi("This phone is on another router's Wi-Fi now. Join the travel router's Wi-Fi again.");
        }
        // Newer software says which sum it wants; older software takes MD5.
        String sum = "sha256".equals(challenge.get("hash-method")) ? "SHA-256"
                : "sha512".equals(challenge.get("hash-method")) ? "SHA-512" : "MD5";
        String hashed = Crypt.of(((Number) kind).intValue(), password, (String) given);
        // The router takes the answer to its question only for a second or two.
        Object got = map(ask("login", Map.of("username", "root", "hash", hex(sum, "root:" + hashed + ":" + nonce)), answerMs))
                .get("sid");
        if (!(got instanceof String)) {
            throw new NotThisKind("This is not a GL.iNet router, or its software is too old.");
        }
        session = (String) got;
        salt = (String) given;
    }

    /** The Wi-Fi networks the router sees, the strongest first, each name once. Those that want a user name are left out. */
    List<Seen> scan() throws IOException {
        Map<?, ?> result = map(call("repeater", "scan", Map.of("refresh", true), scanMs));
        Map<String, Seen> seen = new LinkedHashMap<>();
        if (result.get("res") instanceof List) {
            for (Object one : (List<?>) result.get("res")) {
                Map<?, ?> network = map(one);
                String name = text(network.get("ssid"));
                Map<?, ?> encryption = map(network.get("encryption"));
                if (name.isEmpty() || text(encryption.get("description")).contains("802.1X")) {
                    continue;
                }
                int signal = network.get("signal") instanceof Number ? ((Number) network.get("signal")).intValue() : -100;
                Seen before = seen.get(name);
                if (before == null || before.signal < signal) {
                    seen.put(name, new Seen(name, signal, Boolean.TRUE.equals(encryption.get("enabled"))));
                }
            }
        }
        List<Seen> list = new ArrayList<>(seen.values());
        list.sort((a, b) -> b.signal - a.signal);
        return list;
    }

    Joined joined() throws IOException {
        Map<?, ?> result = map(call("repeater", "get_status", Map.of(), answerMs));
        Joined now = new Joined();
        now.state = result.get("state") instanceof Number ? ((Number) result.get("state")).intValue() : 0;
        now.name = text(result.get("ssid"));
        if (now.name.isEmpty()) {
            now.name = text(map(result.get("config")).get("ssid"));
        }
        now.fail = text(result.get("fail_type"));
        Map<?, ?> ipv4 = map(result.get("ipv4"));
        now.address = text(ipv4.get("ip")).split("/", 2)[0];
        now.gateway = text(ipv4.get("gateway"));
        now.signInPage = Boolean.TRUE.equals(result.get("portal"));
        now.signInAt = text(result.get("portal_url"));
        now.loginMode = Boolean.TRUE.equals(result.get("bare_mode"));
        return now;
    }

    /**
     * Gets the router ready for the sign-in page of the Wi-Fi it is on, and says which addresses to open for it, the best first.
     * In its login mode the router takes the place's own name service and lets it answer with private addresses, which sign-in
     * pages have. Routers with older software have no such mode: then the addresses are all there is.
     */
    List<String> signInPages() throws IOException {
        List<String> pages = new ArrayList<>();
        try {
            loginMode(true);
        } catch (Refused e) {
            // No such mode.
        }
        Joined now = joined();
        if (now.signInAt.matches("(?i)https?://.+")) {
            pages.add(now.signInAt);
        }
        pages.addAll(List.of(SIGN_IN_TRIES));
        return pages;
    }

    /**
     * After the sign-in page: the router goes back to its own settings, and it is checked that the internet still answers then.
     * If it only does in login mode, because the place lets no other name service through, the router stays in that mode.
     */
    End signedIn() throws IOException {
        End before = internet();
        if (!joined().loginMode) {
            return before;
        }
        loginMode(false);
        if (before != End.ONLINE) {
            return internet();
        }
        End after = internetSoon();
        if (after == End.ONLINE) {
            return after;
        }
        loginMode(true);
        return internetSoon();
    }

    /** Asks for the login mode or its end, and waits a while until the router says so. */
    private void loginMode(boolean on) throws IOException {
        call("repeater", on ? "enter_bare_mode" : "exit_bare_mode", Map.of(), answerMs);
        long until = now() + loginModeMs;
        while (joined().loginMode != on && !stopped && now() < until) {
            pause();
        }
    }

    /** Whether the internet answers, asked again for a while. */
    private End internetSoon() {
        long until = now() + internetMs;
        End end = internet();
        while (end != End.ONLINE && !stopped && now() < until) {
            pause();
            end = internet();
        }
        return end;
    }

    /** Whether the internet answers this phone over the router's Wi-Fi. */
    End internet() {
        End plain = plainPage();
        return plain == End.ONLINE && secureProbeHost != null && !securePage() ? End.NO_INTERNET : plain;
    }

    /** Whether a page with its own certificate answers: nobody can put another page in its place. */
    private boolean securePage() {
        try (Socket plain = route.connect(secureProbeHost, 443, answerMs)) {
            plain.setSoTimeout(answerMs);
            SSLSocketFactory factory = (SSLSocketFactory) SSLSocketFactory.getDefault();
            try (SSLSocket socket = (SSLSocket) factory.createSocket(plain, secureProbeHost, 443, true)) {
                SSLParameters strict = socket.getSSLParameters();
                strict.setEndpointIdentificationAlgorithm("HTTPS");
                socket.setSSLParameters(strict);
                socket.startHandshake();
                return true;
            }
        } catch (IOException e) {
            return false;
        }
    }

    private End plainPage() {
        try (Socket socket = route.connect(probeHost, probePort, answerMs)) {
            socket.setSoTimeout(answerMs);
            socket.getOutputStream().write(("GET /generate_204 HTTP/1.0\r\nHost: " + probeHost + "\r\nConnection: close\r\n\r\n")
                    .getBytes(StandardCharsets.US_ASCII));
            byte[] head = new byte[12];
            InputStream in = socket.getInputStream();
            for (int got = 0, n; got < head.length; got += n) {
                n = in.read(head, got, head.length - got);
                if (n < 0) {
                    return End.NO_INTERNET;
                }
            }
            String status = new String(head, StandardCharsets.US_ASCII);
            // Anything but the empty answer that was asked for is a page put in its place.
            return !status.startsWith("HTTP/") ? End.NO_INTERNET : status.endsWith(" 204") ? End.ONLINE : End.SIGN_IN;
        } catch (IOException e) {
            return End.NO_INTERNET;
        }
    }

    /** What joining is doing right now, for the screen. */
    enum Step {
        ASKING, JOINING, CHECKING,
        /** No answer: the router's Wi-Fi has dropped, or the phone has left it. */
        ROUTER_GONE,
        /** Something else answers: the phone is on another Wi-Fi. */
        OTHER_WIFI
    }

    /**
     * Joins the router to this Wi-Fi and waits until it is known how that went. The router's own Wi-Fi may drop for a moment while
     * it does, and the phone may move to another one: a missing answer is asked again, and the waiting goes on once the phone is back.
     */
    End join(String name, String key, Consumer<Step> progress) throws IOException {
        progress.accept(Step.ASKING);
        Map<?, ?> system = system();
        Object mode = system.get("mode");
        if (mode instanceof Number && ((Number) mode).intValue() != 0) {
            // In its other modes the router is no longer the camera's router.
            throw new IOException("The router isn't in router mode. Set it back to router mode in its web page first.");
        }
        Map<String, Object> wanted = new LinkedHashMap<>();
        wanted.put("ssid", name);
        if (!key.isEmpty()) {
            wanted.put("key", key);
        }
        wanted.put("remember", true);
        try {
            call("repeater", "connect", wanted, answerMs);
        } catch (Refused | NotThisKind e) {
            throw e;
        } catch (IOException e) {
            // The router may drop the Wi-Fi before it answers: what it did shows below.
        }
        progress.accept(Step.JOINING);
        long until = now() + waitMs;
        // Since when the router has been answering, and since when it has been on the Wi-Fi.
        long answering = now();
        long connected = 0;
        boolean away = false;
        while (!stopped && now() < until) {
            pause();
            Joined now;
            try {
                now = joined();
            } catch (Refused e) {
                throw e;
            } catch (IOException e) {
                away = true;
                connected = 0;
                progress.accept(e instanceof OtherWifi || e instanceof NotThisKind ? Step.OTHER_WIFI : Step.ROUTER_GONE);
                continue;
            }
            if (away) {
                away = false;
                answering = now();
                progress.accept(Step.JOINING);
            }
            boolean ours = now.name.equals(name);
            if (ours && now.state == 3 && !now.fail.isEmpty()) {
                // A wrong password would be tried again and again.
                leave(name);
                return now.fail.equals("key") ? End.WRONG_PASSWORD : now.fail.equals("not-found") ? End.NOT_FOUND : End.NO_ADDRESS;
            }
            if (ours && now.state == 2 && !now.address.isEmpty()) {
                if (overlaps(now.address, now.gateway, text(system.get("lan_ip")), text(system.get("lan_netmask")))) {
                    leave(name);
                    return End.SAME_ADDRESSES;
                }
                if (now.signInPage) {
                    return End.SIGN_IN;
                }
                if (connected == 0) {
                    connected = now();
                    progress.accept(Step.CHECKING);
                }
                // The internet takes a moment to answer after joining.
                End end = internet();
                if (end == End.ONLINE || now() - connected >= internetMs) {
                    return end;
                }
            } else if (now() - answering >= joinMs) {
                return End.SILENT;
            }
        }
        return away ? End.AWAY : End.SILENT;
    }

    private static long now() {
        return System.nanoTime() / 1_000_000;
    }

    /** The names of the router's own Wi-Fi, to say which one the phone belongs on. */
    List<String> ownNames() throws IOException {
        List<String> names = new ArrayList<>();
        Object wifi = map(call("system", "get_status", Map.of(), answerMs)).get("wifi");
        if (wifi instanceof List) {
            for (Object one : (List<?>) wifi) {
                Map<?, ?> radio = map(one);
                String name = text(radio.get("ssid"));
                if (!name.isEmpty() && !names.contains(name) && Boolean.TRUE.equals(radio.get("up"))
                        && !Boolean.TRUE.equals(radio.get("guest"))) {
                    names.add(name);
                }
            }
        }
        return names;
    }

    private Map<?, ?> system() throws IOException {
        return map(map(call("system", "get_status", Map.of(), answerMs)).get("system"));
    }

    /** Forgets a Wi-Fi that didn't work, and stops using it. */
    private void leave(String name) {
        try {
            call("repeater", "remove_saved_ap", Map.of("ssid", name), answerMs);
        } catch (IOException e) {
            // Not saved, or no answer: disconnecting is what matters.
        }
        try {
            disconnect();
        } catch (IOException e) {
            // The result still says what went wrong.
        }
    }

    /** The router stops using any other Wi-Fi. Its own Wi-Fi, and the camera's cable, stay as they are. */
    void disconnect() throws IOException {
        call("repeater", "disconnect", Map.of(), answerMs);
    }

    /** True when the joined Wi-Fi's addresses lie in the router's own network: then the router can't tell them apart. */
    static boolean overlaps(String address, String gateway, String lan, String mask) {
        long own = number(lan);
        long bits = number(mask);
        if (own < 0 || bits < 0) {
            return false;
        }
        for (String one : new String[] {address, gateway}) {
            long other = number(one);
            if (other >= 0 && (other & bits) == (own & bits)) {
                return true;
            }
        }
        return false;
    }

    /** An IPv4 address as a number, or -1. */
    private static long number(String address) {
        String[] parts = address.split("\\.", -1);
        if (parts.length != 4) {
            return -1;
        }
        long all = 0;
        for (String part : parts) {
            if (!part.matches("\\d{1,3}") || Integer.parseInt(part) > 255) {
                return -1;
            }
            all = all * 256 + Integer.parseInt(part);
        }
        return all;
    }

    private void pause() {
        try {
            Thread.sleep(pollMs);
        } catch (InterruptedException e) {
            stopped = true;
        }
    }

    /** One call with the login; a login that has run out is renewed once. */
    private Object call(String module, String function, Map<String, Object> args, int timeoutMs) throws IOException {
        if (session == null) {
            login();
        }
        try {
            return result(ask("call", List.of(session, module, function, args), timeoutMs));
        } catch (Refused e) {
            if (e.code != DENIED) {
                throw e;
            }
        }
        login();
        return result(ask("call", List.of(session, module, function, args), timeoutMs));
    }

    private static Object result(Object result) throws Refused {
        Object code = map(result).get("err_code");
        if (code instanceof Number && ((Number) code).intValue() != 0) {
            throw new Refused("The router couldn't do that: " + text(map(result).get("err_msg")), ((Number) code).intValue());
        }
        return result;
    }

    private Object ask(String method, Object params, int timeoutMs) throws IOException {
        Map<String, Object> request = new LinkedHashMap<>();
        request.put("jsonrpc", "2.0");
        request.put("id", 1);
        request.put("method", method);
        request.put("params", params);
        byte[] body = Json.write(request).getBytes(StandardCharsets.UTF_8);
        String host = address.get();
        String head = "POST /rpc HTTP/1.0\r\nHost: " + host + "\r\nContent-Type: application/json\r\nContent-Length: " + body.length
                + "\r\nConnection: close\r\n\r\n";
        byte[] got;
        try (Socket socket = route.connect(host, webPort, answerMs)) {
            socket.setSoTimeout(timeoutMs);
            ByteArrayOutputStream out = new ByteArrayOutputStream();
            out.write(head.getBytes(StandardCharsets.US_ASCII));
            out.write(body);
            socket.getOutputStream().write(out.toByteArray());
            ByteArrayOutputStream all = new ByteArrayOutputStream();
            InputStream in = socket.getInputStream();
            byte[] part = new byte[8192];
            for (int n = in.read(part); n >= 0; n = in.read(part)) {
                all.write(part, 0, n);
                if (all.size() > MAX_ANSWER) {
                    throw new NotThisKind("This is not a GL.iNet router.");
                }
            }
            got = all.toByteArray();
        }
        return answer(new String(got, StandardCharsets.UTF_8), method);
    }

    private static Object answer(String all, String method) throws IOException {
        int end = all.indexOf("\r\n\r\n");
        if (end < 0) {
            throw new IOException("The router's answer broke off");
        }
        String status = all.substring(0, all.indexOf("\r\n"));
        if (status.matches("HTTP/1\\.\\d 30[1278].*")) {
            throw new NotThisKind("The router only answers over https. Switch \"Force HTTPS\" off in its web page.");
        }
        Object reply;
        try {
            reply = status.matches("HTTP/1\\.\\d 200.*") ? Json.read(all.substring(end + 4).trim()) : null;
        } catch (IOException e) {
            reply = null;
        }
        Map<?, ?> box = map(reply);
        if (box.get("error") instanceof Map) {
            Map<?, ?> error = (Map<?, ?>) box.get("error");
            int code = error.get("code") instanceof Number ? ((Number) error.get("code")).intValue() : 0;
            throw new Refused(why(method, code, error), code);
        }
        if (!box.containsKey("result")) {
            throw new NotThisKind("This is not a GL.iNet router, or its software is too old.");
        }
        return box.get("result");
    }

    private static String why(String method, int code, Map<?, ?> error) {
        if (code == LOCKED_OUT) {
            Object wait = map(error.get("data")).get("wait");
            return "Too many wrong passwords: the router refuses logins"
                    + (wait instanceof Number ? " for " + (((Number) wait).intValue() + 59) / 60 + " more minutes." : " for a while.");
        }
        if (code == DENIED && method.equals("login")) {
            return "The router says the password is wrong.";
        }
        if (code == DENIED && method.equals("challenge")) {
            return "The router wants its admin password set up first, in its web page.";
        }
        return "The router refused (" + code + " " + text(error.get("message")) + ")";
    }

    /** An empty table comes from the router as an empty list. */
    private static Map<?, ?> map(Object value) {
        return value instanceof Map ? (Map<?, ?>) value : Map.of();
    }

    private static String text(Object value) {
        return value instanceof String ? (String) value : "";
    }

    static String hex(String sum, String text) {
        try {
            StringBuilder hex = new StringBuilder();
            for (byte b : MessageDigest.getInstance(sum).digest(text.getBytes(StandardCharsets.UTF_8))) {
                hex.append(String.format("%02x", b & 255));
            }
            return hex.toString();
        } catch (NoSuchAlgorithmException e) {
            throw new IllegalStateException(e);
        }
    }
}
