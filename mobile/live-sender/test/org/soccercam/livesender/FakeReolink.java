package org.soccercam.livesender;

import java.awt.BasicStroke;
import java.awt.Color;
import java.awt.Graphics2D;
import java.awt.RenderingHints;
import java.awt.image.BufferedImage;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.net.InetAddress;
import java.net.ServerSocket;
import java.net.Socket;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

/** A made-up camera with two lenses that answers like a Reolink, with faults on request. Only reachable from this computer. */
final class FakeReolink implements AutoCloseable {
    static final String PASSWORD = "pass-1";

    interface Fault {
        /** What to do instead of answering: "" answer as usual, "no" refuse, "deaf" do it but never answer, "lost" neither, "half". */
        String of(String command);
    }

    volatile Fault fault = command -> "";
    volatile String stitch = "8.0 0 0";
    volatile boolean ignoresSet;
    volatile boolean oneLens;
    /** Whether the picture shows the values; a plain one is enough for the checks. */
    volatile boolean draws;
    /** Nothing to line up by: plain sky and grass. */
    volatile boolean empty;
    /** Of the real 7680 columns, so many around the middle. */
    volatile int columns = 7680;
    final Set<String> logins = new HashSet<>();
    final List<String> requests = java.util.Collections.synchronizedList(new ArrayList<>());
    private final ServerSocket server;
    private int tokens;

    FakeReolink(int port) throws IOException {
        server = new ServerSocket(port, 20, InetAddress.getLoopbackAddress());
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

    long count(String command) {
        synchronized (requests) {
            return requests.stream().filter(r -> r.startsWith(command + " ")).count();
        }
    }

    @SuppressWarnings("unchecked")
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
        String text = all.toString(StandardCharsets.UTF_8);
        String line = text.substring(0, text.indexOf('\r'));
        String token = line.replaceAll(".*token=(\\S+) HTTP.*", "$1");
        String body = "";
        String command = "Snap";
        Map<String, Object> param = Map.of();
        if (line.startsWith("POST")) {
            body = new String(in.readNBytes(Integer.parseInt(text.replaceAll("(?s).*Content-Length: (\\d+).*", "$1"))), StandardCharsets.UTF_8);
            Map<String, Object> ask = (Map<String, Object>) ((List<Object>) Json.read(body)).get(0);
            command = (String) ask.get("cmd");
            param = (Map<String, Object>) ask.get("param");
        }
        requests.add(command + " " + line + " " + body);
        String wrong = fault.of(command);
        if (wrong.equals("lost")) {
            return;
        }
        String more = "\"value\":{}";
        int refuse = wrong.equals("no") ? -13 : 0;
        if (command.equals("Login")) {
            if (!PASSWORD.equals(((Map<?, ?>) param.get("User")).get("password"))) {
                refuse = -7;
            } else if (logins.size() >= 5) {
                refuse = -5;
            } else {
                logins.add("t" + ++tokens);
                more = "\"value\":{\"Token\":{\"leaseTime\":3600,\"name\":\"t" + tokens + "\"}}";
            }
        } else if (!logins.contains(token)) {
            refuse = -6;
        } else if (refuse != 0) {
            more = "";
        } else if (command.equals("Snap")) {
            byte[] jpeg = draws ? picture() : new byte[] {(byte) 0xff, (byte) 0xd8, 1, 2};
            socket.getOutputStream().write("HTTP/1.1 200 OK\r\nContent-Type: image/jpeg\r\n\r\n".getBytes(StandardCharsets.UTF_8));
            socket.getOutputStream().write(jpeg);
            return;
        } else if (command.equals("GetDevInfo")) {
            more = "\"value\":{\"DevInfo\":{\"name\":\"Pole camera\",\"model\":\"Reolink Duo 3 PoE\",\"serial\":\"S-1\"}}";
        } else if (command.equals("Logout")) {
            logins.remove(token);
        } else if (command.equals("SetStitch")) {
            Map<?, ?> v = (Map<?, ?>) param.get("stitch");
            if (!ignoresSet) {
                stitch = ((Number) v.get("distance")).doubleValue() + " " + v.get("stitchXMove") + " " + v.get("stitchYMove");
            }
            more = "\"value\":{\"rspCode\":200}";
        } else if (command.equals("GetStitch") && !oneLens) {
            more = "\"value\":" + block(stitch) + ",\"initial\":" + block("8.0 0 0") + ",\"range\":{\"stitch\":{\"distance\":{\"max\":20.0,\"min\":2.0},"
                    + "\"stitchXMove\":{\"max\":100,\"min\":-100},\"stitchYMove\":{\"max\":100,\"min\":-100}}}";
        } else {
            refuse = -9;
        }
        if (wrong.equals("deaf")) {
            return;
        }
        byte[] out = ("[{\"cmd\":\"" + command + "\",\"code\":" + (refuse == 0 ? "0," + more : "1,\"error\":{\"detail\":\"no\",\"rspCode\":" + refuse + "}")
                + "}]\n").getBytes(StandardCharsets.UTF_8);
        socket.getOutputStream().write("HTTP/1.1 200 OK\r\nContent-Type: text/html\r\nConnection: close\r\n\r\n".getBytes(StandardCharsets.UTF_8));
        socket.getOutputStream().write(out, 0, wrong.equals("half") ? out.length / 2 : out.length);
    }

    private static String block(String values) {
        String[] v = values.split(" ");
        return "{\"stitch\":{\"distance\":" + v[0] + ",\"stitchXMove\":" + v[1] + ",\"stitchYMove\":" + v[2] + "}}";
    }

    /** A field with a person where the halves meet. They fit at up/down 9, sideways -6 and distance 20. One step moves as on a Duo 3. */
    private byte[] picture() throws IOException {
        Seam.Values v = Seam.Values.of(stitch);
        BufferedImage all = new BufferedImage(columns, 2160, BufferedImage.TYPE_INT_RGB);
        for (int half = -1; half <= 1; half += 2) {
            java.util.Random random = new java.util.Random(4);
            Graphics2D g = all.createGraphics();
            g.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
            g.translate(columns / 2 - 3840, 0);
            g.setClip(half < 0 ? 0 : 3840, 0, 3840, 2160);
            double apart = v.x + 6 + 61 * (1 / v.distance - 1 / 20.0);
            g.translate(-half * apart * Seam.COLUMNS_PER_STEP / 2, -half * (v.y - 9) * Seam.ROWS_PER_STEP / 2);
            g.setColor(new Color(0x9db8d0));
            g.fillRect(-200, -200, 8080, 700);
            g.setColor(new Color(0x3c5a34));
            g.fillRect(-200, 420, 8080, 130);
            g.setColor(new Color(0x4e8a3f));
            g.fillRect(-200, 550, 8080, 1900);
            if (empty) {
                g.dispose();
                continue;
            }
            // Trees, and grass that isn't even.
            for (int i = 0; i < 1500; i++) {
                int x = 3300 + random.nextInt(1080);
                int y = random.nextInt(1800);
                int size = 6 + random.nextInt(20 + y / 20);
                int dark = random.nextInt(50) - 25;
                g.setColor(y < 550 ? new Color(60 + dark, 90 + dark, 52 + dark) : new Color(78 + dark, 138 + dark, 63 + dark));
                g.fillOval(x, y < 550 ? 400 + y / 4 : y, size, size / 2 + 3);
            }
            g.setColor(Color.WHITE);
            g.setStroke(new BasicStroke(7));
            g.drawLine(-200, 600, 7880, 600);
            g.drawOval(3240, 740, 1200, 330);
            g.drawLine(3300, 2300, 3620, 600);
            g.setStroke(new BasicStroke(24, BasicStroke.CAP_ROUND, BasicStroke.JOIN_ROUND));
            g.setColor(new Color(0xc23b22));
            g.fillRoundRect(3806, 790, 68, 110, 20, 20);
            g.drawLine(3812, 806, 3780, 880);
            g.drawLine(3868, 806, 3900, 880);
            g.setColor(new Color(0x202840));
            g.drawLine(3824, 905, 3814, 1010);
            g.drawLine(3856, 905, 3866, 1010);
            g.setColor(new Color(0xe0b48c));
            g.fillOval(3816, 735, 48, 54);
            g.dispose();
        }
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        javax.imageio.ImageIO.write(all, "jpg", out);
        return out.toByteArray();
    }

    @Override
    public void close() throws IOException {
        server.close();
    }

    /** For a phone on a cable: adb reverse. Arguments: port, seconds, and a file whose text is the fault: ok, lost, set-deaf, set-lost, set-no. */
    public static void main(String[] args) throws Exception {
        FakeReolink camera = new FakeReolink(Integer.parseInt(args[0]));
        camera.draws = true;
        camera.fault = command -> {
            String now;
            try {
                now = Files.readString(Path.of(args[2])).trim();
            } catch (IOException e) {
                now = "ok";
            }
            System.out.println(command + " " + now + " | has " + camera.stitch + " | logins open " + camera.logins.size());
            return now.equals("lost") ? "lost" : now.startsWith("set-") && command.startsWith("Set") ? now.substring(4) : "";
        };
        System.out.println("made-up camera on 127.0.0.1:" + camera.port());
        Thread.sleep(Long.parseLong(args[1]) * 1_000);
    }
}
