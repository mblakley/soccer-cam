package org.soccercam.settingswitch;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.net.InetAddress;
import java.net.ServerSocket;
import java.net.Socket;
import java.nio.charset.StandardCharsets;
import java.time.LocalDateTime;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

/** A made-up camera that answers like a Reolink, with faults on request. Only reachable from this computer. */
final class FakeCamera implements AutoCloseable {
    static final String PASSWORD = "pa:ss\"w/rd";

    interface Fault {
        /** What to do instead of answering: "" answer as usual, "no" refuse, "deaf" do it but never answer, "lost" neither, "half", "gone". */
        String of(String command, int count);
    }

    volatile Fault fault = (command, count) -> "";
    volatile Runnable afterSet = () -> {};
    volatile boolean ignoresSet;
    volatile Map<String, Object> settings;
    /** Distance, sideways, up/down. */
    static final Map<String, Object> SEAM = Map.of("channel", 0, "distance", 20.0, "stitchXMove", 3, "stitchYMove", -2);
    final Set<String> logins = new HashSet<>();
    final List<String> requests = new ArrayList<>();
    final List<String> commands = new ArrayList<>();
    private final ServerSocket server;
    private int tokens;
    volatile byte[] picture = {(byte) 0xff, (byte) 0xd8, 1, 2, 3};
    private boolean silent;

    @SuppressWarnings("unchecked")
    FakeCamera(int port) throws IOException {
        settings = (Map<String, Object>) Json.read("{\"Image\":{\"bright\":118,\"channel\":0,\"contrast\":140,\"hue\":128,\"saturation\":150,"
                + "\"sharpen\":145},\"Isp\":{\"channel\":0,\"nr3d\":1,\"exposure\":\"Auto\",\"gain\":{\"min\":1,\"max\":62},\"shutter\":{\"min\":0,\"max\":125},\"drc\":150},"
                + "\"Enc\":{\"channel\":0,\"mainStream\":{\"bitRate\":20480,\"frameRate\":20,\"size\":\"7680*2160\"}},"
                + "\"Rec\":{\"channel\":0,\"enable\":1,\"schedule\":{\"table\":{\"TIMING\":\"111111111111111111111111\"}}}}");
        server = new ServerSocket(port, 20, InetAddress.getLoopbackAddress());
        Thread thread = new Thread(this::serve);
        thread.setDaemon(true);
        thread.start();
    }

    int port() {
        return server.getLocalPort();
    }

    private void serve() {
        while (!server.isClosed()) {
            try (Socket socket = server.accept()) {
                socket.setSoTimeout(2_000);
                answer(socket);
            } catch (IOException e) {
                // The next one.
            }
        }
    }

    @SuppressWarnings("unchecked")
    private void answer(Socket socket) throws IOException {
        InputStream in = socket.getInputStream();
        ByteArrayOutputStream all = new ByteArrayOutputStream();
        String text;
        int end;
        while (true) {
            int b = in.read();
            if (b < 0) {
                return;
            }
            all.write(b);
            text = all.toString(StandardCharsets.UTF_8);
            end = text.indexOf("\r\n\r\n");
            if (end >= 0) {
                break;
            }
        }
        if (text.startsWith("GET ")) {
            commands.add("GetPicture");
            requests.add(text.substring(0, text.indexOf('\r')));
            boolean in5 = logins.contains(text.replaceAll("(?s).*token=(\\S+) HTTP.*", "$1"));
            socket.getOutputStream().write("HTTP/1.1 200 OK\r\nContent-Type: image/jpeg\r\n\r\n".getBytes(StandardCharsets.UTF_8));
            socket.getOutputStream().write(in5 && fault.of("Snap", 1).isEmpty() ? picture : "[]".getBytes(StandardCharsets.UTF_8));
            return;
        }
        int length = Integer.parseInt(text.replaceAll("(?s).*Content-Length: (\\d+).*", "$1"));
        String body = new String(in.readNBytes(length), StandardCharsets.UTF_8);
        String line = text.substring(0, text.indexOf('\r'));
        Map<String, Object> ask = (Map<String, Object>) ((List<Object>) Json.read(body)).get(0);
        String command = (String) ask.get("cmd");
        Map<String, Object> param = (Map<String, Object>) ask.get("param");
        String token = line.replaceAll(".*token=(\\S+) HTTP.*", "$1");
        String wrong;
        synchronized (this) {
            requests.add(line + " " + body);
            commands.add(command);
            wrong = fault.of(command, (int) commands.stream().filter(command::equals).count());
        }
        if (wrong.equals("lost") || wrong.equals("gone")) {
            return;
        }
        String value = "{}";
        int refuse = wrong.equals("no") ? -13 : 0;
        if (command.equals("Login")) {
            Map<String, Object> user = (Map<String, Object>) param.get("User");
            if (!PASSWORD.equals(user.get("password"))) {
                refuse = -7;
            } else if (logins.size() >= 5) {
                refuse = -5;
            } else {
                String given = "t" + ++tokens;
                logins.add(given);
                value = "{\"Token\":{\"leaseTime\":3600,\"name\":\"" + given + "\"}}";
            }
        } else if (!logins.contains(token)) {
            refuse = -6;
        } else if (refuse == 0 && command.equals("Logout")) {
            logins.remove(token);
        } else if (refuse == 0 && command.matches("Set(Image|Isp)")) {
            if (!ignoresSet) {
                settings.put(command.substring(3), param.get(command.substring(3)));
            }
            afterSet.run();
        } else if (command.equals("GetTime")) {
            LocalDateTime t = LocalDateTime.now().plusSeconds(3);
            value = Json.write(Map.of("Time", Map.of("year", t.getYear(), "mon", t.getMonthValue(), "day", t.getDayOfMonth(),
                    "hour", t.getHour(), "min", t.getMinute(), "sec", t.getSecond())));
        } else if (command.equals("Search")) {
            LocalDateTime t = LocalDateTime.now().plusSeconds(3 - newestFileSeconds);
            value = newestFileSeconds > 600 ? "{\"SearchResult\":{}}" : "{\"SearchResult\":{\"File\":[" + file(t.minusMinutes(1)) + "," + file(t) + "]}}";
        } else if (command.equals("GetStitch")) {
            value = Json.write(Map.of("stitch", SEAM));
        } else if (command.startsWith("Get")) {
            String name = Camera.BLOCKS.get(command);
            value = Json.write(Map.of(name, settings.get(name)));
        }
        if (wrong.equals("deaf")) {
            return;
        }
        byte[] out = ("[{\"cmd\":\"" + command + "\",\"code\":" + (refuse == 0 ? "0,\"value\":" + value
                : "1,\"error\":{\"detail\":\"no\",\"rspCode\":" + refuse + "}") + "}]\n").getBytes(StandardCharsets.UTF_8);
        int send = wrong.equals("half") ? out.length / 2 : out.length;
        // Like the real one: chunks for HTTP 1.1, and for 1.0 no length at all.
        boolean chunks = line.endsWith("HTTP/1.1");
        socket.getOutputStream().write(("HTTP/1.1 200 OK\r\nContent-Type: text/html\r\n" + (chunks ? "Transfer-Encoding: chunked\r\n" : "")
                + "Connection: close\r\n\r\n" + (chunks ? Integer.toHexString(out.length) + "\r\n" : "")).getBytes(StandardCharsets.UTF_8));
        socket.getOutputStream().write(out, 0, send);
        if (chunks) {
            socket.getOutputStream().write("\r\n0\r\n\r\n".getBytes(StandardCharsets.UTF_8));
        }
        socket.getOutputStream().flush();
    }

    /** How long ago the newest recorded file ended. */
    volatile int newestFileSeconds = 20;

    private static String file(LocalDateTime t) {
        return "{\"name\":\"x.mp4\",\"size\":\"65399382\",\"EndTime\":" + Json.write(Map.of("year", t.getYear(), "mon", t.getMonthValue(), "day",
                t.getDayOfMonth(), "hour", t.getHour(), "min", t.getMinute(), "sec", t.getSecond())) + "}";
    }

    String exposure() {
        return ((Map<?, ?>) settings.get("Isp")).get("exposure") + " " + ((Map<?, ?>) settings.get("Isp")).get("nr3d");
    }

    int sharpen() {
        return Integer.parseInt(String.valueOf(((Map<?, ?>) settings.get("Image")).get("sharpen")));
    }

    @Override
    public void close() throws IOException {
        server.close();
    }

    /**
     * For a phone on a cable: adb reverse tcp:PORT tcp:PORT. Arguments: port, seconds, and a file whose text is the fault: ok, gone,
     * set-deaf, set-lost, set-no,
     * or silent: takes the change, then says nothing more until the order is something else.
     */
    public static void main(String[] args) throws Exception {
        java.nio.file.Path order = java.nio.file.Path.of(args[2]);
        FakeCamera camera = new FakeCamera(Integer.parseInt(args[0]));
        camera.fault = (command, count) -> {
            String now;
            try {
                now = java.nio.file.Files.readString(order).trim();
            } catch (IOException e) {
                now = "ok";
            }
            System.out.println(command + " " + now + " | sharpening " + camera.sharpen() + " exposure " + camera.exposure() + " | logins open " + camera.logins.size());
            if (now.equals("silent") && (command.startsWith("Set") || camera.silent)) {
                boolean first = !camera.silent;
                camera.silent = true;
                return first ? "deaf" : "gone";
            }
            camera.silent = false;
            camera.newestFileSeconds = now.equals("no-files") ? 700 : (int) (System.currentTimeMillis() / 1000 % 60);
            return now.equals("gone") ? "gone" : now.startsWith("set-") && command.startsWith("Set") ? now.substring(4) : "";
        };
        var image = new java.awt.image.BufferedImage(1536, 432, java.awt.image.BufferedImage.TYPE_INT_RGB);
        for (int x = 0; x < 1536; x++) {
            for (int y = 0; y < 432; y++) {
                image.setRGB(x, y, x / 256 % 2 == 0 ? 0x207020 : 0xd0d0d0);
            }
        }
        var jpeg = new ByteArrayOutputStream();
        javax.imageio.ImageIO.write(image, "jpg", jpeg);
        camera.picture = jpeg.toByteArray();
        System.out.println("made-up camera on 127.0.0.1:" + camera.port());
        Thread.sleep(Long.parseLong(args[1]) * 1_000);
    }
}
