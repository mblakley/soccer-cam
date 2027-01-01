package org.soccercam.livesender;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.net.InetAddress;
import java.net.ServerSocket;
import java.net.Socket;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Map;

/**
 * A made-up travel router that answers like a GL.iNet 4.x one, and also stands in for the page on the internet that the app asks
 * for. Only reachable from this computer.
 */
final class FakeRouter implements AutoCloseable {
    static final String PASSWORD = "admin-pass-1";
    static final String KEY = "venue-pass";

    volatile int alg = 1;
    volatile String salt = "fakesalt";
    /** Empty for older software, which doesn't say. */
    volatile String hashMethod = "sha256";
    /** "": a GL.iNet router; "other": some other web page; "https": it sends everyone to https; "locked": too many tries. */
    volatile String kind = "";
    volatile int mode;
    /** What the internet's page answers: 204, or a sign-in page, or nothing. */
    volatile String internet = "204 No Content";
    volatile boolean portal;
    /** Login mode as in newer software; off: the router doesn't know it. */
    volatile boolean knowsLoginMode = true;
    volatile boolean loginMode;
    /** The place answers only while the router is in login mode. */
    volatile boolean onlyInLoginMode;
    /** The address the router gets on the venue's Wi-Fi; empty for none. */
    volatile String address = "10.20.30.40/24";
    /** So many calls after `connect` get no answer, as when the router's own Wi-Fi drops. */
    volatile int drops;
    /** A login that has run out, once. */
    volatile boolean expire;
    /** After `connect` the phone is on some other router's Wi-Fi: the login is unknown there, and its salt differs. */
    volatile boolean strangerAfterConnect;
    private boolean stranger;
    volatile int state;
    volatile String fail = "";
    volatile String ssid = "";
    final List<String> methods = Collections.synchronizedList(new ArrayList<>());
    final List<String> bodies = Collections.synchronizedList(new ArrayList<>());
    private final ServerSocket server;
    private int dropping;
    private int logins;
    private String session = "";

    FakeRouter() throws IOException {
        server = new ServerSocket(0, 20, InetAddress.getLoopbackAddress());
        Thread thread = new Thread(() -> {
            while (!server.isClosed()) {
                try (Socket socket = server.accept()) {
                    socket.setSoTimeout(2_000);
                    answer(socket);
                } catch (IOException | RuntimeException e) {
                    // The next one.
                }
            }
        });
        thread.setDaemon(true);
        thread.start();
    }

    int port() {
        return server.getLocalPort();
    }

    long count(String method) {
        synchronized (methods) {
            return methods.stream().filter(method::equals).count();
        }
    }

    private void answer(Socket socket) throws IOException {
        InputStream in = socket.getInputStream();
        ByteArrayOutputStream all = new ByteArrayOutputStream();
        while (!all.toString(StandardCharsets.UTF_8).endsWith("\r\n\r\n")) {
            int b = in.read();
            if (b < 0) {
                return;
            }
            all.write(b);
        }
        String head = all.toString(StandardCharsets.UTF_8);
        if (head.startsWith("GET /generate_204 ")) {
            if (!internet.isEmpty() && (loginMode || !onlyInLoginMode)) {
                send(socket, internet, "");
            }
            return;
        }
        String body = new String(in.readNBytes(Integer.parseInt(head.replaceAll("(?s).*Content-Length: (\\d+).*", "$1"))),
                StandardCharsets.UTF_8);
        if (kind.equals("other") || !head.startsWith("POST /rpc ")) {
            send(socket, "404 Not Found", "<html>Not found</html>");
            return;
        }
        if (kind.equals("https")) {
            send(socket, "301 Moved Permanently", "");
            return;
        }
        bodies.add(body);
        Map<?, ?> request = (Map<?, ?>) Json.read(body);
        String method = (String) request.get("method");
        Object params = request.get("params");
        if (method.equals("call")) {
            List<?> list = (List<?>) params;
            method = list.get(1) + "." + list.get(2);
        }
        methods.add(method);
        if (dropping > 0) {
            dropping--;
            return;
        }
        String reply;
        stranger &= strangerAfterConnect;
        if (stranger) {
            send(socket, "404 Not Found", "<html>Not found</html>");
            return;
        }
        if (kind.equals("locked")) {
            reply = error(-32003, "Login fail number over limit", ",\"data\":{\"wait\":540}");
        } else if (method.equals("challenge")) {
            reply = result("{\"alg\":" + alg + ",\"salt\":\"" + salt + "\",\"nonce\":\"nonce" + logins + "\""
                    + (hashMethod.isEmpty() ? "" : ",\"hash-method\":\"" + hashMethod + "\"") + "}");
        } else if (method.equals("login")) {
            String sum = hashMethod.equals("sha256") ? "SHA-256" : "MD5";
            String right = Router.hex(sum, "root:" + Crypt.of(alg, PASSWORD, salt) + ":nonce" + logins);
            if (right.equals(((Map<?, ?>) params).get("hash"))) {
                session = "sid" + ++logins;
                reply = result("{\"username\":\"root\",\"sid\":\"" + session + "\"}");
            } else {
                reply = error(-32000, "Access denied", "");
            }
        } else if (!session.equals(((List<?>) params).get(0)) || expire) {
            expire = false;
            reply = error(-32000, "Access denied", "");
        } else {
            reply = call(method, (Map<?, ?>) ((List<?>) params).get(3));
        }
        send(socket, "200 OK", reply);
    }

    private String call(String method, Map<?, ?> args) {
        switch (method) {
            case "system.get_status":
                return result("{\"wifi\":[{\"ssid\":\"Travel\",\"up\":true,\"guest\":false},"
                        + "{\"ssid\":\"Travel-5G\",\"up\":true,\"guest\":false},{\"ssid\":\"Travel-guest\",\"up\":true,\"guest\":true}],"
                        + "\"system\":{\"mode\":" + mode + ",\"lan_ip\":\"192.168.8.1\",\"lan_netmask\":\"255.255.255.0\"}}");
            case "repeater.scan":
                return result("{\"res\":[" + seen("Venue", -70, "{\"enabled\":true,\"description\":\"PSK\"}") + ","
                        + seen("Caf\\u00e9 guest", -80, "{\"description\":\"\"}") + ","
                        + seen("Venue", -50, "{\"enabled\":true,\"description\":\"PSK,SAE\"}") + ","
                        + seen("Office", -40, "{\"enabled\":true,\"description\":\"802.1X\"}") + ","
                        + "{\"signal\":-30,\"encryption\":{\"enabled\":true,\"description\":\"PSK\"}}]}");
            case "repeater.connect":
                ssid = (String) args.get("ssid");
                Object key = args.get("key");
                dropping = drops;
                stranger = strangerAfterConnect;
                boolean open = ssid.startsWith("Caf");
                fail = ssid.equals("Gone") ? "not-found" : !open && !KEY.equals(key) ? "key" : address.equals("none") ? "no-ip" : "";
                state = fail.isEmpty() ? 2 : 3;
                return result("[]");
            case "repeater.get_status":
                if (state == 0) {
                    return result("{\"state\":0,\"state_s\":\"idle\"}");
                }
                return result("{\"state\":" + state + ",\"fail_type\":\"" + fail + "\",\"config\":{\"ssid\":" + Json.write(ssid) + "}"
                        + (state == 2 && !address.isEmpty()
                                ? ",\"ipv4\":{\"ip\":\"" + address + "\",\"gateway\":\"" + address.replaceAll("\\d+/\\d+$", "1") + "\"}" : "")
                        + ",\"portal\":" + portal + ",\"bare_mode\":" + loginMode
                        + (portal ? ",\"portal_url\":\"http://10.20.30.1/login\"" : "") + "}");
            case "repeater.enter_bare_mode":
            case "repeater.exit_bare_mode":
                if (!knowsLoginMode) {
                    return error(-32601, "Method not found", "");
                }
                loginMode = method.contains("enter");
                return result("[]");
            case "repeater.disconnect":
                state = 0;
                return result("[]");
            case "repeater.remove_saved_ap":
                return result("[]");
            default:
                return error(-32601, "Method not found", "");
        }
    }

    private static String seen(String name, int signal, String encryption) {
        return "{\"ssid\":\"" + name + "\",\"signal\":" + signal + ",\"encryption\":" + encryption + "}";
    }

    private static String result(String value) {
        return "{\"jsonrpc\":\"2.0\",\"id\":1,\"result\":" + value + "}";
    }

    private static String error(int code, String message, String more) {
        return "{\"jsonrpc\":\"2.0\",\"id\":1,\"error\":{\"code\":" + code + ",\"message\":\"" + message + "\"" + more + "}}";
    }

    private static void send(Socket socket, String status, String body) throws IOException {
        socket.getOutputStream().write(("HTTP/1.1 " + status + "\r\nContent-Type: application/json\r\nConnection: close\r\n\r\n" + body)
                .getBytes(StandardCharsets.UTF_8));
    }

    @Override
    public void close() throws IOException {
        server.close();
    }
}
