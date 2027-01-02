package org.soccercam.livesender;

import java.io.BufferedReader;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStreamReader;
import java.io.OutputStream;
import java.net.InetAddress;
import java.net.InetSocketAddress;
import java.net.ServerSocket;
import java.net.Socket;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Base64;
import java.util.Collections;
import java.util.List;
import java.util.Random;
import java.util.Set;
import java.util.concurrent.CopyOnWriteArrayList;

/** Checks of the parts that need no phone. Run with test.sh, which also makes the sample videos. */
final class Checks {
    private static int passed;

    public static void main(String[] args) throws Exception {
        Path samples = Path.of(args[0]);
        size(samples.resolve("7680x2160.h265"), true, 33, 7680, 2160);
        size(samples.resolve("4096x1152.h265"), true, 33, 4096, 1152);
        size(samples.resolve("1536x432.h264"), false, 7, 1536, 432);
        size(samples.resolve("1920x1080.h264"), false, 7, 1920, 1080);
        startCodes();
        pictureTimes();
        inOrder(samples.resolve("1920x1080.h264"));
        view();
        viewStays();
        outlineLive();
        dewarp();
        wide();
        score();
        finder();
        lookAhead();
        h265(samples.resolve("4096x1152.h265"));
        gaps(samples.resolve("4096x1152.h265"));
        addresses();
        seam();
        seamByItself();
        seamDoubt();
        rate();
        routes(samples.resolve("4096x1152.h265"));
        dead(samples.resolve("4096x1152.h265"));
        crypt();
        router();
        routerJoins();
        fallback();
        onTheField();
        setup();
        finding();
        teamTechTools();
        youtube();
        keptPermission();
        comingBack();
        finishing(samples.resolve("4096x1152.h265"));
        withoutSound(samples.resolve("4096x1152.h265"));
        goals();
        clockAndCards();
        scoreOnWhole(samples.resolve("1920x1080.h264"));
        changedLive(samples.resolve("1920x1080.h264"));
        System.out.println(passed + " checks passed");
    }

    /** Lining up the two pictures, with a made-up camera. */
    private static void seam() throws Exception {
        check(Addresses.host("192.168.8.100").equals("192.168.8.100") && Addresses.host("rtsp://10.0.0.5:554/x").equals("10.0.0.5")
                && Addresses.host("").isEmpty(), "the camera's address");
        try (FakeReolink c = new FakeReolink(0)) {
            SeamTry t = new SeamTry(c, FakeReolink.PASSWORD, null);
            check(t.until(() -> t.pictures > 0) && t.work.now().text().equals("8.0 0 0") && t.kept.isEmpty(), "a picture, nothing changed");
            check(c.count("SetStitch") == 0, "only looking sends no change");
            for (int i = 0; i < 9; i++) {
                t.work.move(0, 0, 1);
            }
            check(t.until(() -> t.is("8.0 0 9")) && c.stitch.equals("8.0 0 9") && c.count("SetStitch") <= 2, "nine quick taps are one or two changes");
            for (int i = 0; i < 40; i++) {
                t.work.move(0, i % 2 == 0 ? 3 : -2, 0);
                Thread.sleep(i % 7);
            }
            check(t.until(() -> t.is("8.0 20 9")), "no tap is lost while the camera answers: " + t.work.now().text());
            t.work.move(0, -20, 0);
            check(t.until(() -> t.is("8.0 0 9")), "and back");
            check(t.kept.get(0).equals("8.0 0 0"), "the values from before are remembered first");
            t.work.move(500, 0, -500);
            check(t.until(() -> t.is("20.0 0 -100")), "never past the camera's limits");
            c.fault = command -> command.equals("SetStitch") ? "deaf" : "";
            t.work.move(0, 1, 0);
            check(t.until(() -> t.is("20.0 1 -100")) && t.work.state == SeamWork.State.READY, "done without an answer: seen by asking again");
            c.fault = command -> command.equals("SetStitch") ? "lost" : "";
            t.work.move(0, 1, 0);
            check(t.until(() -> !t.work.changing()) && c.stitch.equals("20.0 1 -100"), "a lost change is not repeated by itself");
            c.fault = command -> "lost";
            check(t.until(() -> t.work.state == SeamWork.State.LOST), "no connection is said");
            t.work.move(0, 1, 0);
            c.stitch = "9.0 3 4";
            c.fault = command -> "";
            check(t.until(() -> t.is("9.0 3 4")), "back again: shows what the camera has");
            check(t.until(() -> t.work.state == SeamWork.State.READY) && c.stitch.equals("9.0 3 4"), "and changes nothing by itself");
            t.work.want(t.work.before);
            check(t.until(() -> t.is("8.0 0 0")), "back to before");
            c.ignoresSet = true;
            t.work.move(0, 0, 1);
            check(t.until(() -> t.wrongs.contains("The camera didn't take the change")), "a change that didn't happen is said");
            c.ignoresSet = false;
            check(t.until(() -> t.work.state == SeamWork.State.READY), "and it goes on");
            c.fault = command -> command.equals("SetStitch") ? "no" : "";
            t.work.move(0, 0, 1);
            check(t.until(() -> t.work.state == SeamWork.State.REFUSED), "a refusal stops");
            t.thread.join(3_000);
            check(!t.thread.isAlive() && c.logins.isEmpty(), "and gives the login back");
            check(c.requests.stream().allMatch(r -> !r.contains(FakeReolink.PASSWORD) || r.startsWith("Login ")), "password only in the login");
            check(c.requests.stream().allMatch(r -> r.matches("(?s)(Login|Logout|Snap|GetStitch|SetStitch) .*")), "no other setting is touched");
            c.fault = command -> "";
            SeamTry later = new SeamTry(c, FakeReolink.PASSWORD, Seam.Values.of("7.0 1 2"));
            check(later.until(() -> later.pictures > 0) && later.work.before.text().equals("7.0 1 2"), "remembered from last time");
            later.work.stop();
            later.thread.join(3_000);
            check(c.logins.isEmpty(), "leaving gives the login back");
        }
        try (FakeReolink c = new FakeReolink(0)) {
            SeamTry t = new SeamTry(c, "wrong", null);
            t.thread.join(3_000);
            check(t.work.state == SeamWork.State.REFUSED && c.count("Login") == 1, "a wrong password is tried once");
            c.oneLens = true;
            SeamTry one = new SeamTry(c, FakeReolink.PASSWORD, null);
            one.thread.join(3_000);
            check(one.work.state == SeamWork.State.REFUSED && one.work.now() == null, "a camera with one lens");
        }
    }

    /** What the measuring must not fall for. It may say that it isn't sure; it may not be sure of something wrong. */
    private static void seamDoubt() throws Exception {
        String[] names = {"field", "two different pictures", "only a screen", "a screen before a field", "a fence before a field"};
        java.util.List<java.util.concurrent.Callable<String>> all = new java.util.ArrayList<>();
        for (int kind = 0; kind < names.length; kind++) {
            for (int apart : new int[] {105, 170}) {
                for (int lower : new int[] {0, 38}) {
                    int k = kind;
                    all.add(() -> {
                        SeamMatch.Result r = SeamMatch.find(strip(k, apart, lower), 800, 2160);
                        boolean right = Math.abs(r.apart - apart) <= 4 && Math.abs(r.lower - lower) <= 3;
                        return r.sure() && (k == 1 || k == 2 || !right) || k == 0 && !r.sure() ? names[k] + " " + apart + " " + lower + ": " + r.apart + " " + r.lower : "";
                    });
                }
            }
        }
        java.util.concurrent.ExecutorService some = java.util.concurrent.Executors.newFixedThreadPool(3);
        try {
            for (java.util.concurrent.Future<String> f : some.invokeAll(all)) {
                check(f.get().isEmpty(), "measured wrong: " + f.get());
            }
        } finally {
            some.shutdown();
        }
    }

    /** The scene shows twice, `apart` columns and `lower` rows from each other. A screen close by shows somewhere else than the field. */
    private static byte[] strip(int kind, int apart, int lower) {
        double[][] field = new double[2][];
        for (int i = 0; i < 2; i++) {
            field[i] = kind == 1 && i == 1 ? ground(77) : ground(5);
        }
        java.util.Random noise = new java.util.Random(9);
        byte[] out = new byte[800 * 2160];
        for (int y = 0; y < 2160; y++) {
            for (int x = 0; x < 800; x++) {
                boolean right = x >= 400;
                int fx = right ? x - apart / 2 : x + apart - apart / 2;
                int fy = right ? y - lower : y;
                double v = kind == 2 ? 200 : field[right ? 1 : 0][Math.floorMod(fy, 2160) * 1000 + fx];
                // Close by, so the lenses see it 60 columns further apart.
                int nx = right ? fx - 30 : fx + 30;
                if (kind == 2 || kind == 3) {
                    v -= nx % 10 < 3 || Math.floorMod(fy, 10) < 3 ? 60 : 0;
                } else if (kind == 4) {
                    v -= Math.floorMod(nx + fy, 64) < 7 || Math.floorMod(nx - fy, 64) < 7 ? 80 : 0;
                }
                out[y * 800 + x] = (byte) Math.max(0, Math.min(255, v + noise.nextGaussian() * 3));
            }
        }
        return out;
    }

    /** Uneven ground, 1000 columns wide. */
    private static double[] ground(int seed) {
        java.util.Random random = new java.util.Random(seed);
        double[] v = new double[1000 * 2160];
        java.util.Arrays.fill(v, 150);
        for (int i = 0; i < 5000; i++) {
            int cx = random.nextInt(1000);
            int cy = random.nextInt(2160);
            int size = 3 + random.nextInt(14);
            double much = random.nextGaussian() * 22;
            for (int y = Math.max(0, cy - size / 2); y < Math.min(2160, cy + size / 2 + 1); y++) {
                for (int x = Math.max(0, cx - size); x < Math.min(1000, cx + size); x++) {
                    v[y * 1000 + x] += much;
                }
            }
        }
        return v;
    }

    /** Lining up by itself. */
    private static void seamByItself() throws Exception {
        try (FakeReolink c = new FakeReolink(0)) {
            c.draws = true;
            c.columns = 1_000;
            c.stitch = "20.0 4 -3";
            SeamTry t = new SeamTry(c, FakeReolink.PASSWORD, null);
            check(t.until(() -> t.work.state == SeamWork.State.READY), "ready");
            t.work.lineUp();
            t.work.move(0, 5, 5);
            check(t.until(() -> t.work.auto != SeamWork.Auto.RUNNING, 60), "it comes to an end");
            Seam.Values v = t.work.now();
            check(t.work.auto == SeamWork.Auto.DONE && v.distance == 20 && Math.abs(v.x + 6) <= 1 && Math.abs(v.y - 9) <= 1,
                    "lined up by itself: " + t.work.auto + " " + v.text());
            check(c.stitch.equals(v.text()) && t.unfinished.isEmpty() && t.work.before.text().equals("20.0 4 -3"), "and the way back is kept");
            t.work.lineUp();
            check(t.until(() -> t.work.auto != SeamWork.Auto.RUNNING, 60) && t.work.auto == SeamWork.Auto.FITS && c.stitch.equals(v.text()),
                    "a second time changes nothing: " + t.work.auto + " " + c.stitch);
            c.empty = true;
            t.work.lineUp();
            check(t.until(() -> t.work.auto != SeamWork.Auto.RUNNING, 60) && t.work.auto == SeamWork.Auto.UNSURE && c.stitch.equals(v.text()),
                    "nothing to see: says so and goes back: " + t.work.auto + " " + c.stitch);
            c.empty = false;
            // The connection goes while the halves are apart, and comes back.
            c.fault = command -> command.equals("Snap") && c.stitch.contains(" -100 ") ? "lost" : c.stitch.contains(" -100 ") ? "lost" : "";
            t.work.lineUp();
            check(t.until(() -> t.work.state == SeamWork.State.LOST, 60) && t.unfinished.equals(v.text()), "cut off: it knows where to go back to");
            c.fault = command -> "";
            check(t.until(() -> t.work.state == SeamWork.State.READY, 60) && c.stitch.equals(v.text()) && t.unfinished.isEmpty()
                    && t.work.auto == SeamWork.Auto.UNSURE, "and goes back as soon as it can: " + c.stitch);
            // The person leaves in the middle.
            c.fault = command -> {
                if (command.equals("Snap") && c.stitch.contains(" -100 ")) {
                    t.work.stop();
                }
                return "";
            };
            t.work.lineUp();
            t.thread.join(60_000);
            check(!t.thread.isAlive() && c.stitch.equals(v.text()) && c.logins.isEmpty() && t.unfinished.isEmpty(), "leaving puts it back first: " + c.stitch);
            c.fault = command -> "";
            // The app was killed in the middle: the next time it starts, it cleans up.
            c.stitch = "20.0 -100 0";
            SeamTry later = new SeamTry(c, FakeReolink.PASSWORD, v, Seam.Values.of("20.0 1 2"));
            check(later.until(() -> later.pictures > 0, 60) && c.stitch.equals("20.0 1 2"), "killed in the middle: put back at the next start");
            later.work.stop();
            later.thread.join(3_000);
        }
    }

    private static final class SeamTry implements SeamWork.Screen {
        final SeamWork work;
        final Thread thread;
        final java.util.List<String> kept = new java.util.concurrent.CopyOnWriteArrayList<>();
        final java.util.List<String> wrongs = new java.util.concurrent.CopyOnWriteArrayList<>();
        volatile int pictures;

        volatile String unfinished = "";

        SeamTry(FakeReolink camera, String password, Seam.Values remembered) {
            this(camera, password, remembered, null);
        }

        @Override
        public SeamAuto.Strip strip(byte[] jpeg) {
            try {
                java.awt.image.BufferedImage all = javax.imageio.ImageIO.read(new java.io.ByteArrayInputStream(jpeg));
                int half = 400;
                byte[] grey = new byte[2 * half * all.getHeight()];
                for (int y = 0; y < all.getHeight(); y++) {
                    for (int x = 0; x < 2 * half; x++) {
                        int c = all.getRGB(all.getWidth() / 2 - half + x, y);
                        grey[y * 2 * half + x] = (byte) (((c >> 16 & 255) + 2 * (c >> 8 & 255) + (c & 255)) / 4);
                    }
                }
                return new SeamAuto.Strip(grey, 2 * half, all.getHeight());
            } catch (IOException e) {
                throw new IllegalStateException(e);
            }
        }

        @Override
        public void unfinished(Seam.Values backTo) {
            unfinished = backTo == null ? "" : backTo.text();
        }

        SeamTry(FakeReolink camera, String password, Seam.Values remembered, Seam.Values unfinished) {
            work = new SeamWork(new Reolink(Route.ANY, "127.0.0.1", camera.port(), "admin", password, camera.draws ? 10_000 : 1_000), remembered, unfinished, this, 50, 0);
            thread = new Thread(work);
            thread.start();
        }

        @Override
        public void picture(byte[] jpeg) {
            pictures++;
        }

        @Override
        public void news() {
            wrongs.add(work.wrong);
        }

        @Override
        public void remember(Seam.Values before) {
            kept.add(before.text());
        }

        @Override
        public void took(String what, long ms, Seam.Values now) {
            check(ms >= 0 && now != null, "a time");
        }

        boolean is(String values) {
            return work.now() != null && work.now().text().equals(values);
        }

        boolean until(java.util.function.BooleanSupplier done) throws InterruptedException {
            return until(done, 6);
        }

        boolean until(java.util.function.BooleanSupplier done, int seconds) throws InterruptedException {
            for (int i = 0; i < 50 * seconds; i++) {
                if (done.getAsBoolean()) {
                    return true;
                }
                Thread.sleep(20);
            }
            return false;
        }
    }

    private static Ttt.Camera account(String id, String serial, String name, String address, boolean hasPassword) {
        Ttt.Camera camera = new Ttt.Camera();
        camera.id = id;
        camera.serial = serial;
        camera.name = name;
        camera.address = address;
        camera.hasPassword = hasPassword;
        return camera;
    }

    /** What the setup still asks for, and the words of the live screen. */
    /** The screen can't run here, so its source is read: Google's permission must outlast a restart of the app. */
    private static void keptPermission() throws IOException {
        String screen = Files.readString(Path.of("src/org/soccercam/livesender/MainActivity.java"));
        check(!screen.contains("deleteSharedPreferences(") && !screen.contains("remove(\"allowed\")"),
                "what Google's permission is noted in is not wiped when the screen starts");
    }

    private static void setup() {
        check(Setup.missing(true, "", false, false, null) == Setup.Need.SIGN_IN
                && Setup.missing(false, "", false, false, null) == Setup.Need.CAMERA
                && Setup.missingCount(true, "", false, false, null) == 2, "signing in, then the camera");
        check(Setup.missing(false, "192.168.8.100", true, true, null) == Setup.Need.SILENT
                && Setup.missing(false, "192.168.8.100", false, true, null) == Setup.Need.PASSWORD
                && Setup.missingCount(false, "192.168.8.100", true, true, null) == 1,
                "a camera that does not answer comes before its password");
        check(Setup.missing(false, "192.168.8.100", false, false, Setup.Need.GOOGLE) == Setup.Need.GOOGLE,
                "then the YouTube side");
        check(Setup.missing(false, "192.168.8.100", false, false, null) == null
                && Setup.missingCount(false, "192.168.8.100", false, false, null) == 0, "then it can go live");
        Ttt.Options day = new Ttt.Options();
        for (String at : new String[] {"9:00", "1:30 PM", "11:00"}) {
            Ttt.Game game = new Ttt.Game();
            game.date = "2027-01-03";
            game.time = at;
            day.games.add(game);
        }
        check(day.likely("2027-01-03", 8 * 60) == 0 && day.likely("2027-01-03", 10 * 60) == 0
                && day.likely("2027-01-03", 10 * 60 + 30) == 2 && day.likely("2027-01-03", 13 * 60) == 1
                && day.likely("2027-01-03", 23 * 60) == 1, "the game by its kick-off");
        day.games.get(2).time = "10:15";
        check(day.likely("2027-01-03", 10 * 60 + 10) == 2 && day.likely("2027-01-03", 9 * 60 + 40) == 0,
                "the next game once it is about to kick off, not before");
        Ttt.Camera a = account("a", "S1", "North", null, true);
        Ttt.Camera b = account("b", null, "soccer-cam", "192.168.8.100", false);
        Ttt.Camera c = account("c", "", "soccer-cam", null, false);
        List<Ttt.Camera> all = List.of(a, b, c);
        check(Setup.mine(all, "", "s1", "x", "") == a && Setup.mine(all, "c", "", "", "") == c, "by serial number, or as tapped");
        check(Setup.mine(all, "a", "S2", "x", "") == null, "never a camera with another serial number");
        check(Setup.mine(all, "", "S2", "soccer-cam", "192.168.8.100") == b, "without its serial number, by where it was");
        check(Setup.mine(all, "", "", "soccer-cam", "") == null, "two of one name are not guessed between");
        check(Setup.mine(List.of(a, c), "", "S2", "Soccer-Cam", "") == c, "by its name");
        check(Setup.mine(List.of(c), "", "S2", "", "") == c && Setup.mine(List.of(a), "", "S2", "", "") == null
                && Setup.mine(List.of(account("d", "", "y", null, true)), "", "", "", "") == null,
                "the only camera, when nothing saved can be lost");
        check(Setup.link("Sending") == Setup.Link.OK && Setup.link("Receiving") == Setup.Link.OK && Setup.link("Connecting") == Setup.Link.WAIT
                && Setup.link("Lost: timed out") == Setup.Link.LOST && Setup.link("Not ready: refused") == Setup.Link.LOST
                && Setup.link("Stopped") == Setup.Link.OFF, "how a connection is doing");
        check(Setup.data(412_345_678L).equals("412 MB") && Setup.data(1_234_000_000L).equals("1.2 GB"), "data used");
        check(Setup.plain("Camera: Not ready: failed to connect to /192.168.8.237 (port 554) from /192.168.8.101 (port 40000) after 10000ms")
                .equals("Camera: Not ready: no answer"), "no address in a failed connection");
        check(Setup.plain("failed to connect to /10.0.0.5 (port 80). A VPN such as Tailscale is on\nInternet: Ready")
                .equals("no answer. A VPN such as Tailscale is on\nInternet: Ready"), "the rest is kept");
        check(Setup.plain("Lost: rtsp://10.0.0.5:554/x closed by 10.0.0.5:554").equals("Lost: the address closed by"), "nor any other");
        check(Setup.apart(List.of("Reolink camera", "Gym", "Reolink camera")).equals(List.of("Reolink camera 1", "Gym", "Reolink camera 2")),
                "two alike are numbered");
        check(Setup.watchLink("youtu.be/abc123").equals("https://youtu.be/abc123")
                && Setup.watchLink("Watch: https://youtube.com/live/abc?si=1 ").equals("https://youtube.com/live/abc?si=1")
                && Setup.watchLink("www.youtube.com/watch?v=abc").equals("https://www.youtube.com/watch?v=abc"), "a pasted watch link");
        check(Setup.watchLink("") == null && Setup.watchLink("abcd-efgh-ijkl") == null && Setup.watchLink("notyoutu.be/x") == null,
                "anything else is no link");
        check(Setup.verdict("Phone test: Finished\nmaker\nchip\n\nPASS so far: this phone keeps up.\n\nMinutes: 100")
                .equals("PASS so far: this phone keeps up.") && Setup.verdict("").isEmpty(), "the phone test in one line");
    }

    /** Finding the camera: a made-up one answers like a Reolink. */
    private static void finding() throws Exception {
        List<String> hosts = Finder.hosts("192.168.8.23", 24);
        check(hosts.size() == 253 && hosts.get(0).equals("192.168.8.1") && hosts.get(252).equals("192.168.8.254")
                && !hosts.contains("192.168.8.23"), "the other addresses of the Wi-Fi");
        check(Finder.hosts("10.1.2.3", 8).size() == 253 && Finder.hosts("10.1.5.3", 22).size() == 1021
                && Finder.hosts("10.1.5.3", 22).contains("10.1.7.254"), "a large network is not swept whole");
        try (FakeReolink c = new FakeReolink(0)) {
            List<Finder.Found> found = Finder.sweep(Route.ANY, List.of("127.0.0.1"), c.port());
            check(found.size() == 1 && found.get(0).make == Finder.Make.REOLINK && c.count("Login") == 0,
                    "a Reolink is known without a password");
            Finder.Found is = Finder.identify(Route.ANY, "127.0.0.1", c.port(), Finder.Make.REOLINK, "admin", FakeReolink.PASSWORD);
            check(is.name.equals("Pole camera") && is.serial.equals("S-1") && c.logins.isEmpty(),
                    "its name after the login, which is given back");
            String why = "";
            try {
                Finder.identify(Route.ANY, "127.0.0.1", c.port(), Finder.Make.REOLINK, "admin", "wrong");
            } catch (IOException e) {
                why = e.getMessage();
            }
            check(why.contains("password"), "a wrong password: " + why);
        }
        dahuaFound();
        Finder.Found said = Finder.probeMatch("10.0.0.9", "<d:Scopes>onvif://www.onvif.org/name/Back%20pole "
                + "onvif://www.onvif.org/hardware/RLC-810A onvif://www.onvif.org/manufacturer/Reolink</d:Scopes>");
        check(said != null && said.make == Finder.Make.REOLINK && said.name.equals("Back pole"), "a name from ONVIF");
        check(Finder.probeMatch("10.0.0.9", "<d:Scopes>onvif://www.onvif.org/name/Printer</d:Scopes>") == null, "not a camera we know");
        List<Finder.Found> merged = Finder.merge(List.of(new Finder.Found("10.0.0.10", Finder.Make.DAHUA, "", ""),
                new Finder.Found("10.0.0.9", Finder.Make.REOLINK, "", "")), List.of(said));
        check(merged.size() == 2 && merged.get(0).host.equals("10.0.0.9") && merged.get(0).name.equals("Back pole"), "one entry each");
        String dahua = merged.get(1).address();
        check(Addresses.camera(dahua, true).equals(dahua) && Addresses.small(dahua).endsWith("subtype=1")
                && Addresses.camera(dahua, false).endsWith("subtype=1") && Addresses.host(dahua).equals("10.0.0.10"), "a Dahua's address");
        check(Addresses.needsPassword(dahua) && Addresses.needsPassword("cam.local:8554")
                && !Addresses.needsPassword("rtsp://a:b@10.0.0.5/x"), "when the password is asked for");
        check(Addresses.camera("cam.local:8554", true).equals("rtsp://cam.local:8554/h264Preview_01_main")
                && Addresses.host("cam.local:8554").equals("cam.local"), "a typed name and port");
    }

    /** A made-up Dahua: refuses with a digest challenge, then checks the answer to it. */
    private static void dahuaFound() throws Exception {
        try (ServerSocket server = new ServerSocket(0, 20, InetAddress.getLoopbackAddress())) {
            Thread thread = new Thread(() -> {
                while (!server.isClosed()) {
                    try (Socket socket = server.accept()) {
                        BufferedReader in = new BufferedReader(new InputStreamReader(socket.getInputStream(), "UTF-8"));
                        String first = in.readLine();
                        String given = "";
                        for (String line = in.readLine(); line != null && !line.isEmpty(); line = in.readLine()) {
                            given = line.startsWith("Authorization:") ? line : given;
                        }
                        String path = first.split(" ")[1];
                        java.util.regex.Matcher m = java.util.regex.Pattern.compile("response=\"(\\w+)\".*cnonce=\"(\\w+)\"").matcher(given);
                        boolean right = m.find() && m.group(1).equals(md5(md5("admin:Login to x:pw") + ":n1:00000001:" + m.group(2)
                                + ":auth:" + md5("GET:" + path)));
                        String body = path.endsWith("getMachineName") ? "name=Gym\r\n" : "deviceType=IPC\r\nserialNumber=D-7\r\n";
                        String answer = !first.startsWith("GET") ? "HTTP/1.1 404 Not Found\r\n\r\n"
                                : right ? "HTTP/1.1 200 OK\r\n\r\n" + body
                                : "HTTP/1.1 401 Unauthorized\r\nWWW-Authenticate: Digest realm=\"Login to x\", qop=\"auth\", "
                                        + "nonce=\"n1\", opaque=\"o\"\r\n\r\n";
                        socket.getOutputStream().write(answer.getBytes("UTF-8"));
                    } catch (IOException e) {
                        // The next one.
                    }
                }
            });
            thread.setDaemon(true);
            thread.start();
            int port = server.getLocalPort();
            Finder.Found found = Finder.ask(Route.ANY, "127.0.0.1", port);
            check(found != null && found.make == Finder.Make.DAHUA, "a Dahua is known without a password");
            Finder.Found is = Finder.identify(Route.ANY, "127.0.0.1", port, Finder.Make.DAHUA, "admin", "pw");
            check(is.name.equals("Gym") && is.serial.equals("D-7"), "a Dahua's name after the login");
        }
    }

    private static String md5(String text) {
        try {
            StringBuilder hex = new StringBuilder();
            for (byte b : java.security.MessageDigest.getInstance("MD5").digest(text.getBytes(java.nio.charset.StandardCharsets.UTF_8))) {
                hex.append(String.format("%02x", b));
            }
            return hex.toString();
        } catch (java.security.NoSuchAlgorithmException e) {
            throw new IllegalStateException(e);
        }
    }

    /** The calls to Team Tech Tools, against a made-up service on this computer. */
    private static void teamTechTools() throws Exception {
        List<String> asked = Collections.synchronizedList(new ArrayList<>());
        int[] renewed = new int[1];
        boolean[] refuse = new boolean[1];
        com.sun.net.httpserver.HttpServer server = com.sun.net.httpserver.HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        String base = "http://127.0.0.1:" + server.getAddress().getPort();
        server.createContext("/", at -> {
            String path = at.getRequestURI().getPath();
            String body = new String(at.getRequestBody().readAllBytes(), java.nio.charset.StandardCharsets.UTF_8);
            String bearer = String.valueOf(at.getRequestHeaders().getFirst("Authorization"));
            asked.add(at.getRequestMethod() + " " + path + " " + body);
            int status = 200;
            String reply = "{}";
            if (path.equals("/api/device-auth/token")) {
                reply = "{\"access_token\":\"a1\",\"refresh_token\":\"r1\",\"expires_in\":3600,\"sync\":{\"token_url\":\""
                        + base + "/renew\",\"api_key\":\"public\",\"check_in_url\":\"x\"}}";
            } else if (path.equals("/renew")) {
                renewed[0]++;
                status = refuse[0] ? 400 : 200;
                reply = "{\"access_token\":\"a2\",\"refresh_token\":\"r2\",\"expires_in\":3600}";
            } else if (!bearer.equals("Bearer a2")) {
                status = 401;
            } else if (path.equals("/api/live-streams/setup")) {
                reply = "{\"setup_url\":\"https://web.example/connect/live-streaming\",\"quota_project_id\":\"made-up-project\","
                        + "\"teams\":[{\"team_id\":\"t1\",\"name\":\"BU15\",\"games\":["
                        + "{\"game_id\":\"g2\",\"date\":\"2027-01-09\",\"time\":null,\"opponent\":\"Rovers\"},"
                        + "{\"game_id\":\"g1\",\"date\":\"2027-01-03\",\"time\":\"10:00\",\"opponent\":\"Lakefront SC\",\"title\":\"BU15 vs Lakefront SC, January 3\"}]}],"
                        + "\"cameras\":[{\"camera_id\":\"c-1\",\"has_password\":true,\"name\":\"Field cam\",\"type\":\"reolink\",\"serial\":\"ABC\",\"address\":null}]}";
            } else if (path.equals("/api/live-streams/cameras/c-1/password")) {
                reply = "{\"password\":\"made-up\"}";
            } else if (path.equals("/api/live-streams/cameras/c-2/password")) {
                status = 404;
                reply = "{\"detail\":\"Camera not found\"}";
            } else if (path.equals("/api/live-streams")) {
                reply = "{\"id\":\"s-1\",\"watch_url\":\"https://www.youtube.com/watch?v=v\"}";
            }
            byte[] out = reply.getBytes(java.nio.charset.StandardCharsets.UTF_8);
            at.sendResponseHeaders(status, out.length);
            at.getResponseBody().write(out);
            at.close();
        });
        server.start();
        String[] kept = {""};
        Ttt.Store store = new Ttt.Store() {
            @Override
            public String get() {
                return kept[0];
            }

            @Override
            public void put(String session) {
                kept[0] = session;
            }
        };
        Ttt ttt = new Ttt(base + "/", store, Ttt.DEFAULT_WAY);
        Ttt.SignIn one = ttt.begin("http://127.0.0.1:5000/ttt/callback", "Pixel 9");
        check(one.url.endsWith("&device_name=Pixel+9") && !ttt.begin("http://127.0.0.1:5000/ttt/callback", " ").url.contains("device_name")
                && Ttt.deviceName("moto g(7) <play>").equals("moto g 7 play") && Ttt.deviceName("()").isEmpty()
                && Ttt.deviceName("x".repeat(50)).length() == 40, "the phone is named to the connect page");
        check(one.url.startsWith(base + "/api/device-auth/start?redirect_uri=http%3A%2F%2F127.0.0.1%3A5000%2Fttt%2Fcallback&state=")
                && one.verifier.length() >= 43 && !one.url.contains(one.verifier), "the sign-in page's address");
        check(!ttt.signedIn(), "not signed in yet");
        ttt.finish("c1", one.verifier, "http://127.0.0.1:5000/ttt/callback");
        check(ttt.signedIn() && !new Ttt("https://other.example", store, Ttt.DEFAULT_WAY).signedIn(),
                "signed in, and only at that address");
        Ttt.Options options = ttt.setup();
        check(renewed[0] == 1, "a refused token is renewed and the call made again");
        check("made-up-project".equals(options.project) && options.games.size() == 4 && options.games.get(0).gameId.equals("g1")
                && options.games.get(0).title().equals("BU15 vs Lakefront SC, 2027-01-03 10:00")
                && options.games.get(2).title().equals("BU15, no game") && options.games.get(3).teamId == null, "the games to pick");
        java.time.LocalDate day = java.time.LocalDate.of(2027, 1, 3);
        check(options.games.get(0).streamTitle(day).equals("BU15 vs Lakefront SC, January 3")
                && options.games.get(2).streamTitle(day).equals("BU15, January 3")
                && options.games.get(3).streamTitle(day).equals("Soccer-Cam live, January 3"), "the broadcast's title");
        check(options.likely("2027-01-09", 600) == 1 && options.likely("2027-02-01", 600) == 0, "today's game is offered");
        check(options.cameras.size() == 1 && options.cameras.get(0).address == null, "the saved cameras");
        check(options.cameras.get(0).id.equals("c-1") && options.cameras.get(0).hasPassword, "a camera with a saved password");
        check("made-up".equals(ttt.cameraPassword("c-1")) && ttt.cameraPassword("c-2") == null, "fetched, or none");
        ttt.saveCameraPassword("c-1", "made-up-2");
        check(asked.get(asked.size() - 1).startsWith("PUT ") && asked.get(asked.size() - 1).contains("\"password\":\"made-up-2\""), "saved");
        ttt.removeCameraPassword("c-1");
        check(asked.get(asked.size() - 1).startsWith("DELETE /api/live-streams/cameras/c-1/password"), "removed");
        ttt.report("req", "t1", "g2", "https://www.youtube.com/watch?v=v", "2027-01-03T15:00:05Z");
        String sent = asked.get(asked.size() - 1);
        check(sent.contains("\"request_id\":\"req\"") && sent.contains("\"watch_url\"") && !sent.contains("rtmp"),
                "where to watch is told, and no stream address");
        check(sent.contains("\"started_at\":\"2027-01-03T15:00:05Z\""), "with second 0 of the video");
        refuse[0] = true;
        kept[0] = kept[0].replaceAll("\"expires_at\":\\d+", "\"expires_at\":0");
        try {
            ttt.setup();
            check(false, "signed out");
        } catch (Ttt.SignedOut e) {
            check(!ttt.signedIn(), "a refused renewal signs out");
        }
        server.stop(0);
        check(Setup.videoLink("see youtu.be/abcdefghijk") != null
                && Setup.videoLink("https://www.youtube.com/live/abcdefghijk?si=x") != null
                && Setup.videoLink("https://youtube.com/watch?v=abc") == null
                && Setup.videoLink("https://other.example/watch?v=abcdefghijk") == null, "one YouTube video's link");
        check(Ttt.usable("https://api.example") && !Ttt.usable("http://api.example") && !Ttt.usable("https://a.example/@b"),
                "only an encrypted service");
        check(Addresses.local("192.168.8.20") && Addresses.local("10.0.0.5") && Addresses.local("cam.local")
                && !Addresses.local("8.8.8.8") && !Addresses.local("example.com") && !Addresses.local(""), "a camera on this network");
        check(Finder.same("ABC", "abc") && Finder.same(null, "x") && !Finder.same("ABC", "XYZ"), "the same camera");
    }

    /** The listener the browser comes back to. */
    private static void comingBack() throws Exception {
        try (Callback callback = new Callback()) {
            String[] code = new String[1];
            Thread waiting = new Thread(() -> {
                try {
                    code[0] = callback.await("st", "soccercamlive://signed-in", 5_000);
                } catch (java.io.IOException e) {
                    code[0] = e.getMessage();
                }
            });
            waiting.start();
            check(visit(callback.redirect + "?code=bad&state=other") == 404, "another state is not taken");
            check(visit(callback.redirect + "?code=the%2Bcode&state=st") == 200, "the browser gets a page");
            waiting.join(5_000);
            check("the+code".equals(code[0]), "the code comes back");
        }
        try (Callback callback = new Callback()) {
            String[] why = new String[1];
            Thread waiting = new Thread(() -> {
                try {
                    callback.await("st", "soccercamlive://signed-in", 5_000);
                } catch (java.io.IOException e) {
                    why[0] = e.getMessage();
                }
            });
            waiting.start();
            check(visit(callback.redirect + "?error=access_denied&state=other") == 404, "another's refusal is not taken");
            check(visit(callback.redirect + "?error=access_denied&state=st") == 200, "Cancel gets a page");
            waiting.join(2_000);
            check("Sign-in was cancelled.".equals(why[0]), "and the app stops waiting");
        }
    }

    private static int visit(String url) throws java.io.IOException {
        return ((java.net.HttpURLConnection) java.net.URI.create(url).toURL().openConnection()).getResponseCode();
    }

    private static void check(boolean ok, String what) {
        if (!ok) {
            throw new AssertionError(what);
        }
        passed++;
    }

    private static int type(byte[] unit, boolean hevc) {
        return hevc ? unit[0] >> 1 & 63 : unit[0] & 31;
    }

    private static void size(Path file, boolean hevc, int sps, int width, int height) throws Exception {
        for (byte[] unit : StartCodes.split(Files.readAllBytes(file))) {
            if (type(unit, hevc) == sps) {
                PictureSize size = PictureSize.of(unit, hevc);
                check(size.width == width && size.height == height, file + " read as " + size.width + "x" + size.height);
                return;
            }
        }
        throw new AssertionError("no header in " + file);
    }

    private static void pictureTimes() {
        RtspSource.Track track = new RtspSource.Track(90_000, 0);
        long first = track.pictureMs(4_294_967_000L);
        // 40 ms, then the same time again, then 80 ms; the camera's counter starts over in between.
        check(track.pictureMs(3_304) == first + 40 && track.pictureMs(3_310) == first + 41 && track.pictureMs(10_504) == first + 120,
                "every picture has its own time, and later ones are not moved");
    }

    private static byte[] hex(String text) {
        return java.util.HexFormat.of().parseHex(text);
    }

    /** A real Duo 3 describes its small stream twice, differently, and both leave out that the pictures come in order. */
    private static void inOrder(Path other) throws Exception {
        byte[] real = hex("67640033ac1312a0600de4");
        byte[] told = PictureSize.inOrder(real);
        PictureSize size = PictureSize.of(told, false);
        check(size.width == 1536 && size.height == 432, "same size: " + size.width + "x" + size.height);
        check(told.length > real.length && Arrays.equals(Arrays.copyOf(told, 10), Arrays.copyOf(real, 10)), "only the end changes");
        check(java.util.HexFormat.of().formatHex(told).equals("67640033ac1312a0600de807844235"), "as ffmpeg reads it: " + java.util.HexFormat.of().formatHex(told));
        check(PictureSize.inOrder(told) == told, "said once is enough");
        byte[] inside = hex("67640033ac1312a0600de84000013d8000319c0100");
        byte[] insideTold = PictureSize.inOrder(inside);
        size = PictureSize.of(insideTold, false);
        check(size.width == 1536 && size.height == 432 && PictureSize.inOrder(insideTold) == insideTold, "the one inside the stream too");
        check(java.util.HexFormat.of().formatHex(insideTold).equals("67640033ac1312a0600de84000013d8000319c03c2211a80"), java.util.HexFormat.of().formatHex(insideTold));
        for (byte[] unit : StartCodes.split(Files.readAllBytes(other))) {
            if (type(unit, false) == 7) {
                check(PictureSize.inOrder(unit) == unit, "a header that has it, or more earlier pictures, stays");
            }
        }
        check(Arrays.equals(PictureSize.inOrder(hex("6764")), hex("6764")), "a broken header stays as it is");
    }

    private static void startCodes() {
        byte[] data = {0, 0, 0, 1, 0x67, 1, 2, 0, 0, 1, 0x68, 3, 0, 0, 0, 1, 0x65, 9, 0, 0, 3, 1, 8};
        List<byte[]> units = StartCodes.split(data);
        check(units.size() == 3 && Arrays.equals(units.get(0), new byte[] {0x67, 1, 2})
                && Arrays.equals(units.get(1), new byte[] {0x68, 3}), "units");
        check(Arrays.equals(StartCodes.toLengths(data), new byte[] {0, 0, 0, 7, 0x65, 9, 0, 0, 3, 1, 8}), "lengths");
        check(StartCodes.split(new byte[] {0, 0}).isEmpty(), "nothing");
    }

    private static void view() {
        ViewPath path = new ViewPath(7680, 2160, 1920, 1080);
        ViewPath.Box box = path.at(0);
        check(near(box.left, 0.25) && near(box.right, 0.75) && near(box.top, 0) && near(box.bottom, 1), "widest view");
        path.lookAt(1, 1, 1);
        long time = 0;
        double before = 0.5;
        for (int i = 0; i < 400; i++) {
            box = path.at(time += 50);
            double x = (box.left + box.right) / 2;
            check(Math.abs(x - before) <= 0.25 * 0.05 + 1e-9, "moves too fast");
            before = x;
        }
        check(near(box.right, 1) && near(box.bottom, 1) && near(box.right - box.left, 0.25)
                && near(box.bottom - box.top, 0.5), "closest view in the corner is 1920x1080 of the camera's own pixels");
        ViewPath.Box same = path.at(time - 1000);
        check(near(same.left, box.left), "time going back moves nothing");
        path.lookAt(Double.NaN, 0.5, 0);
        check(near(path.at(time += 5000).left, box.left), "no number, no move");

        Random random = new Random(1);
        for (int[] in : new int[][] {{7680, 2160}, {1536, 432}, {1920, 1080}, {1080, 1920}}) {
            ViewPath any = new ViewPath(in[0], in[1], 1920, 1080);
            for (int i = 0; i < 3000; i++) {
                if (i % 7 == 0) {
                    any.lookAt(random.nextDouble() * 3 - 1, random.nextDouble() * 3 - 1, random.nextDouble() * 3 - 1);
                }
                ViewPath.Box b = any.at(i * (long) random.nextInt(200));
                double shape = (b.right - b.left) * in[0] / ((b.bottom - b.top) * in[1]);
                // Zoomed out past the widest, it reaches as far above the picture as below it.
                double over = b.right - b.left > any.widest + 1e-9 && Math.abs(b.top + b.bottom - 1) < 1e-9 ? 1 : 1e-9;
                if (b.left < -1e-9 || b.top < -over || b.right > 1 + 1e-9 || b.bottom > 1 + over
                        || Math.abs(shape - 16 / 9.0) > 1e-6) {
                    throw new AssertionError("view leaves the picture or changes shape: " + b.left + " " + b.top);
                }
            }
            check(true, "");
        }
    }

    /** With following switched off, or a new connection to the camera, the view is where it was. */
    private static void viewStays() {
        Relay.CutSettings view = new Relay.CutSettings(1920, 1080, 1, new Score());
        view.path = new ViewPath(7680, 2160, 1920, 1080);
        view.field = new double[] {0.2, 0.3, 0.8, 0.9};
        view.lookAt(0.5, 0.5, 0.4);
        view.following(true);
        view.follow(0.75);
        ViewPath.Box seen = null;
        for (int t = 0; t <= 1_000; t += 50) {
            seen = view.path.at(t);
        }
        view.following(false);
        view.follow(0.25);
        ViewPath.Box later = null;
        for (int t = 1_050; t <= 20_000; t += 50) {
            later = view.path.at(t);
        }
        check(same(seen, later), "following switched off on the way: the view stays exactly as it was");
        ViewPath again = new ViewPath(7680, 2160, 1920, 1080);
        view.path = again;
        view.apply();
        again.jump();
        check(same(seen, again.at(0)) && same(seen, again.at(5_000)), "a new connection to the camera shows the same view at once");
        double across = view.goal();
        double zoom = view.zoom();
        view.following(true);
        view.following(false);
        check(view.goal() == across && Math.abs(view.zoom() - zoom) < 1e-9, "on and off again without a picture changes nothing");
    }

    /** What the person changes during a stream: the outline, the zoom while it follows, and the whole picture. */
    private static void outlineLive() {
        ViewPath.Box whole = new ViewPath(7680, 2160, 1920, 1080).whole();
        check(whole.left == 0 && whole.right == 1 && same(whole, new ViewPath.Box(0, -0.5, 1, 1.5)), "the whole panorama, with bars");
        check(same(new ViewPath(1920, 1080, 1920, 1080).whole(), new ViewPath.Box(0, 0, 1, 1)), "the whole of a normal picture, without");

        for (boolean straight : new boolean[] {false, true}) {
            Dewarp dewarp = new Dewarp(7680, 2160, 1920, 1080);
            Relay.CutSettings view = new Relay.CutSettings(1920, 1080, 1, new Score());
            ViewPath path = new ViewPath(7680, 2160, 1920, 1080);
            double[][] last = {null};
            int[] worked = {0};
            if (straight) {
                path.reach((width, y, on) -> {
                    double[] now = dewarp.middles(width, y, 20, on);
                    worked[0] += now == last[0] ? 0 : 1;
                    return last[0] = now;
                });
            }
            view.path = path;
            view.field = Outline.bounds(Outline.whole());
            view.following(true);
            view.follow(0);
            path.jump();
            ViewPath.Box seen = path.at(0);
            double most = 0;
            int t = 0;
            // The field is marked, marked again elsewhere, seen wider, marked again, and the following is switched off.
            for (int step = 0; step < 6; step++) {
                if (step == 1) {
                    view.field = new double[] {0.3, 0.2, 0.9, 0.9};
                } else if (step == 2) {
                    view.field = new double[] {0.1, 0.3, 0.7, 0.95};
                } else if (step == 3) {
                    view.lookAt(view.goal(), view.down(), -1);
                } else if (step == 4) {
                    view.field = new double[] {0.04, 0.2, 0.9, 0.9};
                } else if (step == 5) {
                    view.following(false);
                }
                view.apply();
                for (int i = 0; i < 600; i++) {
                    ViewPath.Box next = path.at(t += 50);
                    most = Math.max(most, Math.max(Math.abs(next.left - seen.left), Math.abs(next.right - seen.right)));
                    seen = next;
                }
                double[] on = path.within();
                check(step == 5 ? on == null : on == view.field, "the view has the newest outline, step " + step);
                if (!straight && (step == 1 || step == 2)) {
                    double[] may = ViewPath.middles(view.field, seen.right - seen.left, path.widest);
                    check(Math.abs((seen.left + seen.right) / 2 - Math.max(0.25, may[0])) < 0.005, "and stays on it, step " + step);
                }
                if (step == 3) {
                    check(seen.right - seen.left > 0.59, "zoomed out while it follows: " + (seen.right - seen.left));
                }
            }
            check(most < 0.03, "never with a jump: " + most);
            check(worked[0] < 100, "the slow part is not worked out again for every picture: " + worked[0]);
        }

        // Players left and right; then only the right half is the field.
        Random random = new Random(5);
        boolean[] right = new boolean[480 * 135];
        for (int i = 0; i < right.length; i++) {
            right[i] = i % 480 > 300;
        }
        PlayFinder finder = new PlayFinder(480, 135, 0.5, Outline.whole(), new PlayFinder.Settings());
        for (int i = 0; i < 40; i++) {
            finder.picture(field(random, 0.2, false, 0, i), i * 250);
        }
        double before = finder.goal();
        finder.field(right);
        for (int i = 40; i < 80; i++) {
            finder.picture(field(random, 0.2, false, 0, i), i * 250);
        }
        check(before < 0.3 && finder.goal() == before && !finder.sure(), "what moves beside the new outline no longer counts");
        for (int i = 80; i < 120; i++) {
            finder.picture(field(random, 0.8, false, 0, i), i * 250);
        }
        check(finder.goal() > 0.7, "what moves on it does: " + finder.goal());
    }

    private static boolean same(ViewPath.Box a, ViewPath.Box b) {
        return Math.abs(a.left - b.left) + Math.abs(a.top - b.top) + Math.abs(a.right - b.right) + Math.abs(a.bottom - b.bottom) < 1e-9;
    }

    /** Straightening: the same points as the repo's own model, and nothing from outside the picture. */
    private static void dewarp() throws IOException {
        Dewarp dewarp = new Dewarp(7680, 2160, 1920, 1080);
        for (String line : Files.readAllLines(Path.of("test/dewarp_points.txt"))) {
            if (line.startsWith("#")) {
                continue;
            }
            double[] n = Arrays.stream(line.split(" ")).mapToDouble(Double::parseDouble).toArray();
            double[] from = dewarp.source(dewarp.place(n[0], n[1], n[2], n[3]), n[4], n[5]);
            check(Math.abs(from[0] - n[6]) < 2e-6 && Math.abs(from[1] - n[7]) < 2e-6, "not the repo's model: " + line);
        }
        ViewPath path = new ViewPath(7680, 2160, 1920, 1080);
        Random random = new Random(2);
        for (int i = 0; i < 600; i++) {
            double width = path.narrowest + random.nextDouble() * (path.widest - path.narrowest);
            double height = width * 2;
            double x = width / 2 + random.nextDouble() * (1 - width);
            double y = height / 2 + random.nextDouble() * Math.max(0, 1 - height);
            Dewarp.View view = dewarp.view(new ViewPath.Box(x - width / 2, y - height / 2, x + width / 2, y + height / 2),
                    random.nextInt(Dewarp.MAX_TILT + 1));
            for (int side = 0; side <= 40; side++) {
                double s = side / 20.0 - 1;
                for (double[] edge : new double[][] {{s, -1}, {s, 1}, {-1, s}, {1, s}}) {
                    double[] from = dewarp.source(view, edge[0], edge[1]);
                    if (from[0] < 0 || from[0] > 1 || from[1] < 0 || from[1] > 1) {
                        throw new AssertionError("black corner: " + x + " " + y + " " + width + " " + from[0] + " " + from[1]);
                    }
                }
            }
            check(view.across > Math.toRadians(30), "the view got too narrow");
        }
        Dewarp.View middle = dewarp.view(new ViewPath.Box(0.375, 0.25, 0.625, 0.75), 20);
        double[] centre = dewarp.source(middle, 0, 0);
        check(near(centre[0], 0.5) && near(centre[1], 0.5), "the middle of the view is the asked point");
        check(Dewarp.applies(7680, 2160) && !Dewarp.applies(1920, 1080), "only panoramas are straightened");
    }

    /** Zoomed out past the widest view that fills the screen: up to the whole panorama, without a jump and without a black corner. */
    private static void wide() {
        Dewarp dewarp = new Dewarp(7680, 2160, 1920, 1080);
        ViewPath path = new ViewPath(7680, 2160, 1920, 1080);
        path.lookAt(0.5, 0.5, 0);
        path.jump();
        Dewarp.View view = dewarp.view(path.at(0), 20, null);
        double[] seen = dewarp.seen(view);
        check(view.bend == 0 && view.top == -1 && view.bottom == 1 && Math.abs(Math.toDegrees(view.across) - 80) < 0.2
                && Math.abs((seen[2] - seen[0]) * 180 - 80) < 0.1, "the middle of the slider is the view as before: " + seen[0]);
        path.lookAt(0.9, 0.5, -1);
        path.jump();
        ViewPath.Box box = path.at(0);
        check(near(box.left, 0) && near(box.right, 1) && near(path.here()[2], -1), "the outer end is the whole width");
        for (int tilt = 0; tilt <= Dewarp.MAX_TILT; tilt += 5) {
            view = dewarp.view(box, tilt, null);
            check(Math.toDegrees(view.across) > 174, "nearly the whole panorama at tilt " + tilt + ": " + Math.toDegrees(view.across));
            check(view.top > -0.75 && view.bottom < 0.75 && near(view.top, -view.bottom), "bars, the same above and below: " + view.top);
        }
        // Goals of a small field, 30 m to each side and 25 m out, seen from 4.5 m up: in the view at the end, not before.
        for (double zoom : new double[] {0, -0.5, -1}) {
            path.lookAt(0.5, 0.5, zoom);
            path.jump();
            seen = dewarp.seen(dewarp.view(path.at(0), 20, null));
            double goal = Math.atan2(30, 4.5 * Math.sin(Math.toRadians(20)) + 25 * Math.cos(Math.toRadians(20))) / Math.PI;
            check(zoom == 0 ? seen[2] < 0.5 + goal : seen[0] < 0.5 - goal && seen[2] > 0.5 + goal, "both goals at zoom " + zoom);
        }
        // All the way out and back at every place, as a moving slider does.
        for (int tilt : new int[] {0, 20, 35}) {
            for (double at : new double[] {0, 0.3, 0.5, 0.8, 1}) {
                for (double[] on : new double[][] {null, {0.06, 0.2, 0.9, 0.95}}) {
                    double[] before = null;
                    for (int step = 0; step <= 400; step++) {
                        double width = path.narrowest + (1 - path.narrowest) * step / 400;
                        if (on != null) {
                            width = Math.min(width, on[2] - on[0]);
                        }
                        double from = on == null ? 0 : on[0];
                        double left = from + at * ((on == null ? 1 : on[2] - on[0]) - width);
                        view = dewarp.view(new ViewPath.Box(left, 0.5 - width, left + width, 0.5 + width), tilt, on);
                        seen = dewarp.seen(view);
                        check(seen[0] >= 0 && seen[1] >= 0 && seen[2] <= 1 && seen[3] <= 1 && view.top < view.bottom,
                                "a black corner at " + at + " " + width + " tilt " + tilt);
                        check(on == null || seen[0] > on[0] - 0.006 && seen[2] < on[2] + 0.006,
                                "beside the field: " + seen[0] + " " + seen[2] + " at " + at + " " + width + " tilt " + tilt);
                        double[] now = {seen[0], seen[2], view.top / 4, view.bottom / 4};
                        for (int i = 0; before != null && i < 4; i++) {
                            check(Math.abs(now[i] - before[i]) < 0.02, "a jump at " + at + " " + width + " tilt " + tilt + ": " + before[i]
                                    + " to " + now[i]);
                        }
                        before = now;
                    }
                }
            }
        }
        // Following keeps a wider view that the person chose, and not a closer one.
        Relay.CutSettings chosen = new Relay.CutSettings(1920, 1080, 1, new Score());
        chosen.path = path;
        for (double zoom : new double[] {0.6, -0.6}) {
            chosen.lookAt(0.5, 0.5, zoom);
            chosen.following(true);
            path.jump();
            check(Math.abs(path.here()[2] - Math.min(0, zoom)) < 1e-9 && chosen.zoom() == zoom, "following at zoom " + zoom);
            chosen.following(false);
        }
        check(new ViewPath(1920, 1080, 1920, 1080).widest == 1, "a normal camera's widest view is its whole picture");
    }

    /** A made-up field: noise everywhere, players around "play", a tree that always moves at the right. */
    private static byte[] field(Random random, double play, boolean tree, int light, long step) {
        byte[] grey = new byte[480 * 135];
        for (int i = 0; i < grey.length; i++) {
            grey[i] = (byte) (100 + light + random.nextInt(9) - 4);
        }
        for (int n = 0; n < 12 && play >= 0; n++) {
            int x = (int) (play * 480 + (n * 5 % 12 - 5.5) * 9 + Math.sin(step * 0.9 + n) * 4);
            int y = 30 + n * 7;
            for (int dy = 0; dy < 5; dy++) {
                for (int dx = 0; dx < 3; dx++) {
                    int at = (y + dy) * 480 + Math.max(0, Math.min(479, x + dx));
                    grey[at] = (byte) (200 + light);
                }
            }
        }
        for (int y = 5; tree && y < 60; y++) {
            for (int x = 440; x < 480; x++) {
                grey[y * 480 + x] = (byte) (60 + light + random.nextInt(120));
            }
        }
        return grey;
    }

    private static void finder() {
        Random random = new Random(2);
        PlayFinder finder = new PlayFinder(480, 135, 0.5, null, new PlayFinder.Settings());
        long step = 0;
        for (int i = 0; i < 60; i++) {
            finder.picture(field(random, 0.2, false, 0, step), step++ * 250);
        }
        check(finder.sure() && finder.goal() < 0.3, "finds the players: " + finder.goal());
        for (int i = 0; i < 40; i++) {
            finder.picture(field(random, 0.2 + i * 0.015, false, 0, step), step++ * 250);
        }
        check(finder.goal() > 0.7, "follows them: " + finder.goal());
        double before = finder.goal();
        finder.picture(field(random, 0.8, false, 60, step), step++ * 250);
        check(Math.abs(finder.goal() - before) < 0.05, "a brighter picture is no movement");
        for (int i = 0; i < 120; i++) {
            finder.picture(field(random, -1, false, 60, step), step++ * 250);
        }
        check(!finder.sure() && Math.abs(finder.goal() - before) < 0.1, "an empty field: stays where it was: " + finder.sure() + " " + before + " " + finder.goal());

        PlayFinder windy = new PlayFinder(480, 135, 0.5, null, new PlayFinder.Settings());
        for (int i = 0; i < 480; i++) {
            windy.picture(field(random, 0.2, true, 0, step), step++ * 250);
        }
        check(windy.goal() < 0.31, "a tree that always moves is ignored after a while: " + windy.goal());
        // Wind shakes the camera: grass on the left flickers as loose dots, the players are on the right.
        double[] found = new double[2];
        for (int way = 0; way < 2; way++) {
            PlayFinder.Settings settings = new PlayFinder.Settings();
            settings.blob = way == 0 ? settings.blob : 1;
            PlayFinder shaken = new PlayFinder(480, 135, 0.5, null, settings);
            for (int i = 0; i < 60; i++) {
                byte[] grey = field(random, 0.8, false, 0, step);
                for (int n = 0; n < 900; n++) {
                    grey[random.nextInt(135) * 480 + random.nextInt(200)] = (byte) 160;
                }
                shaken.picture(grey, step++ * 250);
            }
            found[way] = shaken.goal();
        }
        check(found[0] > 0.7 && found[1] < 0.6, "loose dots don't count: " + found[0] + " " + found[1]);
        // Small players in front of the left goal, one coach near the camera at the right.
        for (int way = 0; way < 2; way++) {
            PlayFinder.Settings settings = new PlayFinder.Settings();
            settings.size = way == 0 ? settings.size : 1;
            PlayFinder end = new PlayFinder(480, 135, 0.5, null, settings);
            for (int i = 0; i < 60; i++) {
                byte[] grey = field(random, 0.15, false, 0, step);
                for (int y = 60; y < 110; y++) {
                    for (int x = 0; x < 22; x++) {
                        grey[y * 480 + 350 + x + (int) (step % 2) * 14] = (byte) 220;
                    }
                }
                end.picture(grey, step++ * 250);
            }
            found[way] = end.goal();
        }
        check(found[0] < 0.3 && found[1] > 0.5, "people count, not pixels: " + found[0] + " " + found[1]);
        boolean[] left = new boolean[480 * 135];
        for (int i = 0; i < left.length; i++) {
            left[i] = i % 480 < 430;
        }
        PlayFinder outlined = new PlayFinder(480, 135, 0.5, left, new PlayFinder.Settings());
        for (int i = 0; i < 20; i++) {
            outlined.picture(field(random, 0.2, true, 0, step), step++ * 250);
        }
        check(outlined.goal() < 0.31, "outside the field nothing counts: " + outlined.goal());
    }

    private static void lookAhead() throws Exception {
        HoldBack hold = new HoldBack(5_000);
        int out = 0;
        for (int i = 0; i < 400; i++) {
            Frame in = new Frame(i % 3 != 0, false, i * 50L, new byte[0]);
            for (Frame ready : hold.add(in)) {
                check(ready.timeMs == out++ * 50L && in.timeMs - ready.timeMs == 5_000, "held for 5 seconds, in order");
            }
        }
        check(out == 300, "what is not old enough stays: " + out);
        check(new HoldBack(0).add(new Frame(true, true, 7, new byte[0])).size() == 1, "without a follower nothing waits");

        double[][] points = {{0.02, 0.6}, {0.5, 0.95}, {0.95, 0.6}, {0.7, 0.2}, {0.5, 0.1}, {0.3, 0.2}};
        check(Outline.possible(points), "a field");
        boolean[] field = Outline.field(points);
        check(field[60 * 480 + 240] && !field[5 * 480 + 240] && !field[125 * 480 + 240] && !field[30 * 480 + 20] && !field[60 * 480 + 475],
                "inside, above, near strip, beside");
        double[][] mixed = points.clone();
        mixed[0] = points[2];
        mixed[2] = points[0];
        check(!Outline.possible(mixed) && !Outline.possible(new double[3][2]), "tapped in another order, or too few");

        byte[] wide = new byte[2000 * 432];
        for (int i = 0; i < wide.length; i++) {
            wide[i] = (byte) (i % 2000 < 768 ? 200 : i % 2000 < 1536 ? 40 : 255);
        }
        byte[] small = Shrink.grey(java.nio.ByteBuffer.wrap(wide), 2000, 1536, 432, 480, 135);
        check((small[0] & 255) == 200 && small[479] == 40 && (small[134 * 480 + 100] & 255) == 200, "smaller, without the row's padding");

        // The follower: players at the right, then a person takes over, then gives it back.
        Relay.CutSettings view = new Relay.CutSettings(1920, 1080, 1, new Score());
        view.following(true);
        Random random = new Random(3);
        double[] seen = new double[3];
        java.util.concurrent.CountDownLatch done = new java.util.concurrent.CountDownLatch(1);
        Scout scout = new Scout("rtsp://127.0.0.1/x", null, Route.ANY, (from, to) -> {
            for (int i = 0; i < 1200; i++) {
                if (i == 400) {
                    seen[0] = view.goal();
                    view.following(false);
                    view.lookAt(0.3, 0.5, 0);
                }
                if (i == 800) {
                    seen[1] = view.goal();
                    view.following(true);
                }
                if (to.wanted(i * 50L)) {
                    to.picture(java.nio.ByteBuffer.wrap(field(random, 0.8, false, 0, i / 5)), 480, 480, 135, i * 50L);
                }
            }
            seen[2] = view.goal();
            done.countDown();
        }, null, view);
        scout.start();
        check(done.await(20, java.util.concurrent.TimeUnit.SECONDS), "the follower ran");
        scout.stop();
        check(seen[0] > 0.7 && seen[1] == 0.3 && seen[2] > 0.7, "follows, lets a person take over, follows again: " + java.util.Arrays.toString(seen));
        check(scout.summary().contains("looked=240"), "four pictures a second: " + scout.summary());
    }

    private static void minute(TestScore score, int in, int out, long delay, int heat) {
        for (int i = 0; i < in; i++) {
            score.in();
        }
        for (int i = 0; i < out; i++) {
            score.out(delay);
        }
        score.minute(60, 80, 30, heat);
    }

    private static void score() {
        TestScore good = new TestScore();
        check(!good.good(), "no verdict before the first minute");
        minute(good, 1200, 1185, 1500, 0);
        minute(good, 1200, 1200, 200, 2);
        check(good.good() && good.text(TestScore.Stage.RUNNING).startsWith("PASS so far"), "good phone");
        check(good.text(TestScore.Stage.COMPLETE).startsWith("PASS: "), "good phone at the end");
        check(!good.text(TestScore.Stage.CUT_SHORT).contains("PASS"), "stopped early is no pass");
        int[][] bad = {{1100, 200, 0}, {1200, 1500, 0}, {1200, 200, 3}};
        String[] why = {"too slow", "too late", "too hot"};
        for (int i = 0; i < bad.length; i++) {
            TestScore score = new TestScore();
            minute(score, 1200, 1200, 200, 0);
            minute(score, 1200, bad[i][0], bad[i][1], bad[i][2]);
            minute(score, 1200, 1200, 200, 0);
            check(!score.good() && score.text(TestScore.Stage.COMPLETE).startsWith("FAIL: first problem in minute 2, " + why[i]), why[i]);
        }
        TestScore left = new TestScore();
        left.skipped(1);
        minute(left, 1200, 1200, 200, 0);
        check(!left.good(), "left out");
    }

    private static boolean near(double a, double b) {
        return Math.abs(a - b) < 1e-3;
    }

    /** Sends an H.265 file as a camera would (single, joined and split units) and compares what is read. */
    private static void h265(Path file) throws Exception {
        List<byte[]> units = StartCodes.split(Files.readAllBytes(file));
        byte[][] sets = new byte[3][];
        for (byte[] unit : units) {
            int type = type(unit, true);
            if (type >= 32 && type <= 34) {
                sets[type - 32] = unit;
            }
        }
        List<byte[]> pictures = units.stream().filter(u -> type(u, true) < 32).toList();
        try (ServerSocket server = new ServerSocket(0, 1, InetAddress.getLoopbackAddress())) {
            Thread camera = new Thread(() -> {
                try (Socket socket = server.accept()) {
                    play(socket, sets, pictures);
                } catch (Exception e) {
                    e.printStackTrace();
                }
            });
            camera.start();
            try (RtspSource source = new RtspSource("rtsp://127.0.0.1:" + server.getLocalPort() + "/x", null, Route.ANY)) {
                source.open();
                check(source.headers.hevc && Arrays.equals(source.headers.sps, sets[1]), "description");
                for (int i = 0; i < pictures.size(); ) {
                    for (Frame frame : source.read()) {
                        byte[] unit = pictures.get(i);
                        check(frame.key == (type(unit, true) >= 16), "key picture " + i);
                        check(Arrays.equals(Arrays.copyOfRange(frame.data, 4, frame.data.length), unit), "picture " + i);
                        i++;
                    }
                }
                check(Arrays.equals(source.headers.vps, sets[0]) && Arrays.equals(source.headers.pps, sets[2]), "headers in the stream");
            }
            camera.join();
        }
    }

    /** A camera that leaves packets out: nothing comes through until the next complete key picture. */
    private static void gaps(Path file) throws Exception {
        List<byte[]> units = StartCodes.split(Files.readAllBytes(file));
        byte[][] sets = new byte[3][];
        for (byte[] unit : units) {
            int type = type(unit, true);
            if (type >= 32 && type <= 34) {
                sets[type - 32] = unit;
            }
        }
        List<byte[]> pictures = units.stream().filter(u -> type(u, true) < 32).toList();
        int key = 1;
        while (type(pictures.get(key), true) < 16) {
            key++;
        }
        check(key > 4 && key < pictures.size() - 1, "a second key picture in the sample: " + key);
        // A whole picture, only the start of one, and the picture right before the key picture.
        for (int[] missing : new int[][] {{3, 0}, {3, 1}, {key - 1, 0}}) {
            List<Integer> wanted = new ArrayList<>();
            for (int i = 0; i < pictures.size(); i++) {
                if (i < missing[0] || i >= key) {
                    wanted.add(i);
                }
            }
            String what = "without picture " + missing[0] + (missing[1] == 1 ? "'s start" : "") + ": ";
            try (ServerSocket server = new ServerSocket(0, 1, InetAddress.getLoopbackAddress())) {
                accept(server, new ArrayList<>(), socket -> play(socket, sets, pictures,
                        (picture, first) -> picture == missing[0] && (first || missing[1] == 0)));
                try (RtspSource source = new RtspSource("rtsp://127.0.0.1:" + server.getLocalPort() + "/x", null, Route.ANY)) {
                    source.open();
                    int got = 0;
                    while (got < wanted.size()) {
                        for (Frame frame : source.read()) {
                            byte[] unit = pictures.get(wanted.get(got));
                            check(Arrays.equals(Arrays.copyOfRange(frame.data, 4, frame.data.length), unit), what + "picture " + wanted.get(got));
                            got++;
                        }
                    }
                    int leftOut = source.takeLeftOut();
                    check(source.lostPackets == 1 && leftOut <= key - missing[0] && leftOut >= key - missing[0] - 1
                            && source.takeLeftOut() == 0, what + "left out " + leftOut);
                }
            }
        }
    }

    /** Sends over a connection of a given speed: what waits grows when more is made than gets through. */
    private static void rate() {
        SendRate rate = new SendRate(5_000_000);
        java.util.ArrayDeque<Double> made = new java.util.ArrayDeque<>();
        double buffer = 0;
        double sent = 0;
        double worst = 0;
        int tooMuch = 0;
        int changes = 0;
        // Two good minutes, five slow ones at 2.2 Mbit/s, then good again.
        for (int ms = 0; ms < 900_000; ms += 50) {
            double speed = ms > 120_000 && ms < 420_000 ? 2.2e6 : 9e6;
            made.add(rate.bitsPerSecond() * 0.05);
            // The phone's own buffer takes 4 Mbit before anything has to wait here.
            buffer = Math.max(0, buffer - speed * 0.05);
            while (!made.isEmpty() && buffer + made.peek() < 4e6) {
                buffer += made.peek();
                sent += made.poll() / 8;
            }
            long behind = made.size() * 50L;
            worst = Math.max(worst, behind);
            changes += rate.update(ms, behind, (long) sent) ? 1 : 0;
            if (ms == 119_000) {
                check(!rate.lowered(), "full while it is good");
            } else if (ms > 125_000 && ms < 420_000) {
                tooMuch += rate.bitsPerSecond() > 2_200_000 ? 50 : 0;
            }
        }
        check(tooMuch < 30_000, "low enough when it is slow, apart from short tries: " + tooMuch + " ms");
        check(worst < 4_000, "never so far behind that seconds are left out: " + worst);
        check(!rate.lowered() && changes < 18, "back to full, without much back and forth: " + changes);
        SendRate dead = new SendRate(5_000_000);
        for (int ms = 0; ms < 60_000; ms += 50) {
            dead.update(ms, 5_000, 0);
        }
        check(dead.bitsPerSecond() == 600_000, "never below the lowest step: " + dead.bitsPerSecond());
    }

    private static void addresses() {
        check(Addresses.camera("192.168.8.100", true).equals("rtsp://192.168.8.100:554/h264Preview_01_main"), "full picture");
        check(Addresses.camera("192.168.8.100:8554", false).equals("rtsp://192.168.8.100:8554/h264Preview_01_sub"), "small stream");
        check(Addresses.camera("rtsp://cam/x", true).equals("rtsp://cam/x") && Addresses.camera("", true).isEmpty(), "as typed");
        check(Addresses.destination("abcd-efgh").equals("rtmps://a.rtmps.youtube.com:443/live2/abcd-efgh"), "stream key");
        check(Addresses.destination("rtmp://s/app/k").equals("rtmp://s/app/k") && Addresses.destination("").isEmpty(), "as typed");
    }

    /** A route that can be recognised by the address it comes from, or that is missing. */
    private static Route from(String local) {
        return (host, port, timeoutMs) -> {
            if (local == null) {
                throw new IOException("No mobile data");
            }
            Socket socket = new Socket();
            socket.bind(new InetSocketAddress(local, 0));
            socket.connect(new InetSocketAddress(host, port), timeoutMs);
            return socket;
        };
    }

    /** The camera must see only the camera's route, and the internet only the other one, also after a reconnect. */
    private static void routes(Path file) throws Exception {
        byte[][] sets = new byte[3][];
        List<byte[]> pictures = new ArrayList<>();
        for (byte[] unit : StartCodes.split(Files.readAllBytes(file))) {
            int type = type(unit, true);
            if (type >= 32 && type <= 34) {
                sets[type - 32] = unit;
            } else if (type < 32) {
                pictures.add(unit);
            }
        }
        List<String> toCamera = Collections.synchronizedList(new ArrayList<>());
        List<String> toInternet = Collections.synchronizedList(new ArrayList<>());
        try (ServerSocket camera = new ServerSocket(0); ServerSocket internet = new ServerSocket(0)) {
            accept(camera, toCamera, socket -> play(socket, sets, pictures));
            accept(internet, toInternet, socket -> {});
            String cameraUrl = "rtsp://127.0.0.1:" + camera.getLocalPort() + "/x";
            String destination = "rtmp://127.0.0.1:" + internet.getLocalPort() + "/live/key";
            Relay.StageMaker same = (headers, out) -> new Relay.VideoStage() {
                @Override
                public void accept(Frame frame) {
                    out.setup(headers.sps, headers.pps);
                    out.video(frame);
                }

                @Override
                public void close() {}
            };
            Relay relay = new Relay(cameraUrl, destination, null, same, from("127.0.0.2"), from("127.0.0.3"));
            relay.start();
            for (int i = 0; i < 100 && (toInternet.size() < 3 || toCamera.size() < 2); i++) {
                Thread.sleep(100);
            }
            relay.stop();
            check(relay.air() == Job.Air.NONE, "stopped: not on the air");
            check(toCamera.size() >= 2 && Set.copyOf(toCamera).equals(Set.of("127.0.0.2")), "camera reached from " + toCamera);
            check(toInternet.size() >= 3 && Set.copyOf(toInternet).equals(Set.of("127.0.0.3")), "internet reached from " + toInternet);
            check(!relay.finished(), "both sides answered");
            Thread.sleep(500);

            toCamera.clear();
            toInternet.clear();
            Relay alone = new Relay(cameraUrl, destination, null, same, from("127.0.0.2"), from(null));
            alone.start();
            for (int i = 0; i < 50 && !alone.finished(); i++) {
                Thread.sleep(100);
            }
            Thread.sleep(500);
            alone.stop();
            check(alone.finished() && alone.text().startsWith("NOT STREAMING") && alone.text().contains("Internet: No mobile data")
                    && !alone.text().contains("Camera:"), "says what is missing: " + alone.text());
            check(toInternet.isEmpty() && toCamera.size() == 1, "nothing goes another way");
            check(alone.air() == Job.Air.FAILED, "says that it is not streaming");
        }
    }

    /** Hashes made by `openssl passwd`, which the router's own are the same as. */
    private static void crypt() throws Exception {
        check(Crypt.of(1, "pass-1", "saltSalt12345678").equals("$1$saltSalt$8uTr5J93iYIyHucc0Lcqw/"), "MD5 password hash");
        check(Crypt.of(5, "pass-1", "saltSalt12345678").equals("$5$saltSalt12345678$nADPYoI6tjgzULy2XXBmsX6cj0fnDRxhRLkFxKj5dNA"),
                "SHA-256 password hash");
        check(Crypt.of(6, "pass-1", "saltSalt12345678").equals("$6$saltSalt12345678$tjpU7MnHsKiYc4414bblZakU9XQNoR7tkugSe.QlvG."
                + "MkB6JBViSp7c973Wx0KIDA.EpPlyeXQdJ.tgcdk9p7/"), "SHA-512 password hash");
        String what = "";
        try {
            Crypt.of(7, "x", "y");
        } catch (IOException e) {
            what = e.getMessage();
        }
        check(what.contains("doesn't know"), "an unknown kind of hash is said");
    }

    private static Router to(FakeRouter fake, String password) {
        Router router = new Router(Route.ANY, () -> "127.0.0.1", password);
        router.webPort = fake.port();
        router.probeHost = "127.0.0.1";
        router.probePort = fake.port();
        router.secureProbeHost = null;
        router.pollMs = 10;
        router.joinMs = 2_000;
        router.internetMs = 100;
        router.answerMs = 2_000;
        return router;
    }

    private static String refusal(Router router) {
        try {
            router.login();
            return "";
        } catch (IOException e) {
            return e.getMessage();
        }
    }

    /** Logging in to a made-up router and looking for networks. */
    private static void router() throws Exception {
        try (FakeRouter fake = new FakeRouter()) {
            for (int alg : new int[] {1, 5, 6}) {
                for (String method : new String[] {"sha256", ""}) {
                    fake.alg = alg;
                    fake.hashMethod = method;
                    check(refusal(to(fake, FakeRouter.PASSWORD)).isEmpty(), "login, hash " + alg + " " + method);
                }
            }
            long tries = fake.count("login");
            check(refusal(to(fake, "wrong-one")).equals("The router says the password is wrong."), "a wrong router password");
            check(fake.count("login") == tries + 1, "tried once: too many lock the router");
            fake.kind = "locked";
            check(refusal(to(fake, FakeRouter.PASSWORD)).contains("9 more minutes"), "a locked router says how long");
            fake.kind = "other";
            check(refusal(to(fake, FakeRouter.PASSWORD)).startsWith("This is not a GL.iNet router"), "some other router");
            fake.kind = "https";
            check(refusal(to(fake, FakeRouter.PASSWORD)).contains("https"), "a router that only does https");
            fake.kind = "";

            Router router = to(fake, FakeRouter.PASSWORD);
            List<Router.Seen> seen = router.scan();
            check(seen.size() == 2 && seen.get(0).name.equals("Venue") && seen.get(0).signal == -50 && seen.get(0).locked
                    && seen.get(1).name.equals("Caf\u00e9 guest") && !seen.get(1).locked,
                    "each network once, strongest first, without hidden ones and those that want a user name");
            fake.expire = true;
            check(router.scan().size() == 2, "a login that ran out is renewed");
            fake.salt = "another1";
            fake.expire = true;
            long hashes = fake.count("login");
            String what = "";
            try {
                router.scan();
            } catch (IOException e) {
                what = e.getMessage();
            }
            check(what.contains("another router") && fake.count("login") == hashes, "nothing is sent to another router");
            check(fake.bodies.stream().noneMatch(b -> b.contains(FakeRouter.PASSWORD)), "the password itself is never sent");
        }
    }

    /** Joining a Wi-Fi with a made-up router. */
    private static void routerJoins() throws Exception {
        try (FakeRouter fake = new FakeRouter()) {
            Router router = to(fake, FakeRouter.PASSWORD);
            List<Router.Step> said = new ArrayList<>();
            check(router.ownNames().equals(List.of("Travel", "Travel-5G")), "the router's own Wi-Fi names");
            fake.drops = 3;
            check(router.join("Venue", FakeRouter.KEY, said::add) == Router.End.ONLINE, "joined, although the router's Wi-Fi dropped");
            check(fake.count("repeater.connect") == 1, "asked once");
            check(said.indexOf(Router.Step.ASKING) == 0 && said.contains(Router.Step.ROUTER_GONE)
                    && said.get(said.size() - 1) == Router.Step.CHECKING, "says what it is doing: " + said);
            fake.state = 0;
            router.waitMs = 300;
            said.clear();
            fake.strangerAfterConnect = true;
            check(router.join("Venue", FakeRouter.KEY, said::add) == Router.End.AWAY && said.contains(Router.Step.OTHER_WIFI),
                    "the phone left for another Wi-Fi and stayed there: " + said);
            fake.strangerAfterConnect = false;
            fake.salt = "fakesalt";
            router.waitMs = 5_000;
            Router.Joined now = router.joined();
            check(now.state == 2 && now.name.equals("Venue") && now.address.equals("10.20.30.40"), "what it is joined to");
            router.disconnect();
            check(router.joined().state == 0, "disconnected");
            fake.drops = 0;
            check(router.join("Caf\u00e9 guest", "", said::add) == Router.End.ONLINE, "an open network with a name of more than ASCII");
            check(router.join("Venue", "not-it", said::add) == Router.End.WRONG_PASSWORD, "a wrong Wi-Fi password");
            check(fake.state == 0 && fake.count("repeater.remove_saved_ap") == 1, "and it is not tried again and again");
            check(router.join("Gone", FakeRouter.KEY, said::add) == Router.End.NOT_FOUND, "a network that is gone");
            fake.address = "none";
            check(router.join("Venue", FakeRouter.KEY, said::add) == Router.End.NO_ADDRESS, "no address given");
            fake.address = "192.168.8.77/24";
            check(router.join("Venue", FakeRouter.KEY, said::add) == Router.End.SAME_ADDRESSES && fake.state == 0,
                    "the router's own addresses: left again");
            fake.address = "";
            router.joinMs = 200;
            check(router.join("Venue", FakeRouter.KEY, said::add) == Router.End.SILENT, "never an address: not claimed to be joined");
            fake.address = "10.20.30.40/24";
            router.joinMs = 2_000;
            fake.portal = true;
            check(router.join("Venue", FakeRouter.KEY, said::add) == Router.End.SIGN_IN, "the router sees a sign-in page");
            fake.portal = false;
            fake.internet = "302 Found";
            check(router.join("Venue", FakeRouter.KEY, said::add) == Router.End.SIGN_IN, "the phone sees a sign-in page");
            fake.internet = "";
            check(router.join("Venue", FakeRouter.KEY, said::add) == Router.End.NO_INTERNET, "no internet behind the Wi-Fi");
            // Signing in on the place's web page.
            fake.portal = true;
            check(router.signInPages().get(0).equals("http://10.20.30.1/login") && fake.loginMode, "the page the router found, in login mode");
            fake.portal = false;
            check(router.signInPages().equals(List.of(Router.SIGN_IN_TRIES))
                    && Arrays.stream(Router.SIGN_IN_TRIES).allMatch(p -> p.startsWith("http://")), "no page found: only plain addresses");
            fake.internet = "302 Found";
            check(router.signedIn() == Router.End.SIGN_IN && !fake.loginMode, "not signed in: the router is as it was before");
            router.signInPages();
            fake.internet = "204 No Content";
            check(router.signedIn() == Router.End.ONLINE && !fake.loginMode, "signed in: the router is as it was before");
            router.signInPages();
            fake.onlyInLoginMode = true;
            check(router.signedIn() == Router.End.ONLINE && fake.loginMode, "signed in, and it only works in login mode: it stays");
            fake.onlyInLoginMode = false;
            fake.loginMode = false;
            fake.knowsLoginMode = false;
            check(router.signInPages().size() == Router.SIGN_IN_TRIES.length && router.signedIn() == Router.End.ONLINE,
                    "older software without a login mode");
            router.secureProbeHost = "127.0.0.1";
            check(router.internet() == Router.End.NO_INTERNET, "only the test page is let through: no internet");
            router.secureProbeHost = null;
            fake.internet = "";
            long connects = fake.count("repeater.connect");
            fake.mode = 2;
            String what = "";
            try {
                router.join("Venue", FakeRouter.KEY, said::add);
            } catch (IOException e) {
                what = e.getMessage();
            }
            check(what.contains("router mode") && fake.count("repeater.connect") == connects, "only in router mode");
            java.util.Set<String> allowed = java.util.Set.of("challenge", "login", "system.get_status", "repeater.scan",
                    "repeater.connect", "repeater.get_status", "repeater.disconnect", "repeater.remove_saved_ap",
                    "repeater.enter_bare_mode", "repeater.exit_bare_mode");
            check(allowed.containsAll(fake.methods), "nothing else of the router is touched: " + fake.methods);
        }
        check(Router.overlaps("192.168.8.9", "192.168.8.254", "192.168.8.1", "255.255.255.0")
                && Router.overlaps("10.1.2.3", "192.168.8.1", "192.168.8.1", "255.255.255.0")
                && !Router.overlaps("192.168.1.23", "192.168.1.1", "192.168.8.1", "255.255.255.0")
                && !Router.overlaps("", "", "192.168.8.1", "255.255.255.0") && !Router.overlaps("10.0.0.1", "", "", ""),
                "which addresses are the router's own");
    }

    /** The stream's way out when there is a Wi-Fi and mobile data. */
    private static void fallback() throws Exception {
        long[] clock = {0};
        boolean[] works = {true, true};
        List<String> taken = new ArrayList<>();
        Route[] ways = new Route[2];
        for (int i = 0; i < 2; i++) {
            int n = i;
            ways[i] = new Route() {
                @Override
                public Socket connect(String host, int port, int timeoutMs) throws IOException {
                    if (!works[n]) {
                        throw new IOException("way " + n + " is down.");
                    }
                    taken.add("way " + n);
                    return new Socket();
                }

                @Override
                public boolean mobile() {
                    return n == 1;
                }
            };
        }
        Fallback out = new Fallback(ways[0], ways[1], () -> clock[0]);
        out.connect("x", 1, 1).close();
        check(!out.mobile(), "the Wi-Fi first");
        works[0] = false;
        out.connect("x", 1, 1).close();
        check(out.mobile(), "mobile data when the Wi-Fi can't connect");
        works[0] = true;
        clock[0] += Fallback.SHORT_MS * 2;
        out.lost();
        out.connect("x", 1, 1).close();
        check(!out.mobile(), "the Wi-Fi again after mobile data is lost");
        clock[0] += Fallback.SHORT_MS * 2;
        out.lost();
        out.connect("x", 1, 1).close();
        check(!out.mobile(), "a connection lost after a long time: the Wi-Fi once more");
        clock[0] += 5_000;
        out.lost();
        out.connect("x", 1, 1).close();
        check(out.mobile(), "lost soon after it began: mobile data");
        works[0] = false;
        works[1] = false;
        String what = "";
        try {
            out.connect("x", 1, 1);
        } catch (IOException e) {
            what = e.getMessage();
        }
        check(what.contains("way 0 is down.") && what.contains("way 1 is down."), "says why neither works: " + what);
    }

    /** While following, the view shows nothing beside the marked field, however far the follower leans. */
    private static void onTheField() {
        check(!Outline.recent(0, 5) && Outline.recent(1_000, 2_000) && !Outline.recent(1_000, 1_000 + 10 * 60_000),
                "a look at the outline counts for ten minutes");
        double[] all = Outline.bounds(Outline.whole());
        check(Arrays.equals(all, new double[] {0, 0, 1, 1}), "without an outline the whole picture counts: " + Arrays.toString(all));
        double[][] marks = {{0.08, 0.62}, {0.5, 0.8}, {0.92, 0.62}, {0.75, 0.38}, {0.5, 0.3}, {0.25, 0.38}};
        double[] on = Outline.bounds(Outline.field(marks));
        check(Math.abs(on[0] - 0.08) < 0.03 && Math.abs(on[2] - 0.92) < 0.03, "the field's ends: " + on[0] + " " + on[2]);
        ViewPath path = new ViewPath(7680, 2160, 1920, 1080);
        Dewarp dewarp = new Dewarp(7680, 2160, 1920, 1080);
        path.within(on);
        for (double goal : new double[] {0.25, 0.75, 0, 1, 0.5}) {
            path.lookAt(goal, 0.5, 0);
            ViewPath.Box box = null;
            for (int t = 0; t < 200; t++) {
                box = path.at((long) (goal * 1_000_000) + t * 100L + 10_000_000);
                check(box.left > on[0] - 1e-6 && box.right < on[2] + 1e-6, "on the field: " + box.left + " " + box.right);
            }
            for (int tilt : new int[] {0, 20, 35}) {
                double[] seen = dewarp.seen(dewarp.view(box, tilt, on));
                check(seen[0] > on[0] - 0.006 && seen[2] < on[2] + 0.006,
                        "straightened, on the field: " + seen[0] + " " + seen[2] + " at tilt " + tilt);
            }
        }
        // Outlines that are narrower than the view, as wide, or a little wider: the view still follows from end to end. Once one
        // of 39% of the picture held a view of 50% still for a whole game.
        for (double span : new double[] {0.1, 0.39, 0.5, 0.51, 0.6, 0.7, 0.75, 0.84}) {
            for (double middle : new double[] {0.4, 0.5, 0.6}) {
                double[] narrow = {Math.max(0, middle - span / 2), 0.3, Math.min(1, middle + span / 2), 0.8};
                for (double zoom : new double[] {0, -0.3}) {
                    double[][] ends = new double[2][];
                    double[][] straight = new double[2][];
                    for (int end = 0; end < 2; end++) {
                        ViewPath follow = new ViewPath(7680, 2160, 1920, 1080);
                        follow.within(narrow);
                        follow.lookAt(end, 0.5, zoom);
                        follow.jump();
                        ViewPath.Box box = follow.at(0);
                        ends[end] = new double[] {box.left, box.right};
                        double[] seen = dewarp.seen(dewarp.view(box, 20, narrow));
                        straight[end] = new double[] {seen[0], seen[2]};
                        double at = (box.left + box.right) / 2;
                        check(at > narrow[0] - 1e-6 && at < narrow[2] + 1e-6, "its middle is on the field");
                    }
                    String what = span + " around " + middle + ", zoom " + zoom + ": " + Arrays.deepToString(ends) + " " + Arrays.deepToString(straight);
                    if (zoom == 0) {
                        check(ends[0][1] - ends[0][0] > 0.499, "no closer because of a narrow outline, " + what);
                        double least = Math.min(0.2, span * 0.6);
                        check(ends[1][0] - ends[0][0] > least && straight[1][0] + straight[1][1] - straight[0][0] - straight[0][1] > 2 * least,
                                "room to follow on a field of " + what);
                    }
                    // Whatever lies on the field comes into view.
                    check(ends[0][0] < narrow[0] + 1e-6 && ends[1][1] > narrow[2] - 1e-6, "both ends are reached, " + what);
                    check(straight[0][0] < narrow[0] + 0.05 && straight[1][1] > narrow[2] - 0.05, "straightened too, but for the last bit, " + what);
                }
            }
        }
        // Straightened, the view shows less than half the picture. It still goes on until it really ends with the field or with the
        // picture, and comes back from there at once.
        double[][] fields = {null, all, {0.05, 0.3, 0.95, 0.9}, {0.2, 0.3, 0.9, 0.9}, {0.3, 0.3, 0.69, 0.8}};
        for (double[] marked : fields) {
            for (int tilt : new int[] {0, 20, 35}) {
                for (double zoom : new double[] {1, 0, -0.3, -1}) {
                    for (int end = 0; end < 2; end++) {
                        ViewPath follow = new ViewPath(7680, 2160, 1920, 1080);
                        follow.within(marked);
                        follow.reach((width, y, field) -> dewarp.middles(width, y, tilt, field));
                        follow.lookAt(end, 0.5, zoom);
                        follow.jump();
                        ViewPath.Box box = follow.at(0);
                        double[] seen = dewarp.seen(dewarp.view(box, tilt, marked));
                        double[] most = dewarp.seen(dewarp.view(new ViewPath.Box(end - (box.right - box.left) / 2, box.top,
                                end + (box.right - box.left) / 2, box.bottom), tilt, marked));
                        double gap = end == 0 ? seen[0] - most[0] : most[2] - seen[2];
                        String what = Arrays.toString(marked) + " tilt " + tilt + " zoom " + zoom + " end " + end + ": " + Arrays.toString(seen);
                        check(gap < (zoom > 0 ? 0.02 : 0.004), "as far as the view can go, " + what + " not " + Arrays.toString(most));
                        if (zoom == 0 && marked != null) {
                            check(end == 0 ? seen[0] < marked[0] + 0.01 : seen[2] > marked[2] - 0.01, "the end of the field is seen, " + what);
                        }
                        if (zoom == 0) {
                            follow.lookAt(0.5, 0.5, zoom);
                            double[] back = dewarp.seen(dewarp.view(follow.at(100), tilt, marked));
                            check(Math.abs(back[0] + back[2] - seen[0] - seen[2]) > 0.004, "comes back at once, " + what);
                        }
                    }
                }
            }
        }
        ViewPath close = new ViewPath(7680, 2160, 1920, 1080);
        close.within(new double[] {0.55, 0.4, 0.65, 0.6});
        ViewPath.Box box = close.at(0);
        close.within(null);
        close.lookAt(0, 0.5, 0);
        for (int t = 1; t < 200; t++) {
            box = close.at(t * 100L);
        }
        check(box.left < 0.01, "free again without a field");
    }

    /** Making and ending a broadcast, against a made-up YouTube. */
    private static void youtube() throws Exception {
        List<String> asked = Collections.synchronizedList(new ArrayList<>());
        String[] privacy = {"unlisted"};
        String[] stage = {"live"};
        String[] fault = {""};
        int[] unnamed = {0};
        com.sun.net.httpserver.HttpServer server = com.sun.net.httpserver.HttpServer.create(
                new InetSocketAddress(InetAddress.getLoopbackAddress(), 0), 0);
        server.createContext("/", exchange -> {
            String path = exchange.getRequestURI().toString().substring(1);
            String body = new String(exchange.getRequestBody().readAllBytes(), java.nio.charset.StandardCharsets.UTF_8);
            String token = exchange.getRequestHeaders().getFirst("Authorization");
            if (!"made-up-project".equals(exchange.getRequestHeaders().getFirst("x-goog-user-project"))) {
                unnamed[0]++;
            }
            asked.add(exchange.getRequestMethod() + " " + path.split("[?]")[0] + " " + body);
            int code = 200;
            String answer = "{}";
            if (!token.equals("Bearer good")) {
                code = 401;
            } else if (!fault[0].isEmpty() && path.startsWith(fault[0])) {
                code = 403;
                answer = "{\"error\":{\"errors\":[{\"reason\":\"liveStreamingNotEnabled\"}]}}";
            } else if (path.startsWith("liveBroadcasts/transition") && !stage[0].equals("live")) {
                code = 403;
                answer = "{\"error\":{\"errors\":[{\"reason\":\"invalidTransition\"}]}}";
            } else if (exchange.getRequestMethod().equals("GET")) {
                answer = "{\"items\":[{\"status\":{\"lifeCycleStatus\":\"" + stage[0] + "\"},"
                        + "\"snippet\":{\"actualStartTime\":\"2027-01-03T15:00:05Z\"}}]}";
            } else if (path.startsWith("liveBroadcasts?part")) {
                answer = "{\"id\":\"vid1\",\"status\":{\"privacyStatus\":\"" + privacy[0] + "\"}}";
            } else if (path.startsWith("liveStreams")) {
                answer = "{\"id\":\"str1\",\"cdn\":{\"ingestionInfo\":{\"streamName\":\"made-up-key\","
                        + "\"rtmpsIngestionAddress\":\"rtmps://in.example/live2\"}}}";
            }
            byte[] out = answer.getBytes(java.nio.charset.StandardCharsets.UTF_8);
            exchange.sendResponseHeaders(code, out.length);
            exchange.getResponseBody().write(out);
            exchange.close();
        });
        server.start();
        try {
            String at = "http://127.0.0.1:" + server.getAddress().getPort() + "/";
            for (String none : new String[] {null, "", " ", "Not An Id"}) {
                boolean stopped = false;
                try {
                    new YouTube(old -> "good", none, at, Ttt.DEFAULT_WAY).create("Game");
                } catch (YouTube.Refused e) {
                    stopped = true;
                }
                check(stopped && asked.isEmpty(), "without a project id nothing is asked of YouTube");
            }
            List<String> refused = new ArrayList<>();
            YouTube youtube = new YouTube(old -> {
                if (old != null) {
                    refused.add(old);
                }
                return old == null && refused.isEmpty() ? "stale" : "good";
            }, "made-up-project", at, Ttt.DEFAULT_WAY);
            YouTube.Broadcast made = youtube.create("Game");
            check(asked.get(1).contains("Follow this team on Team Tech Tools: https:"), "the description");
            check(made.video.equals("vid1") && made.destination.equals("rtmps://in.example/live2/made-up-key"), "a stream to send to");
            check(refused.equals(List.of("stale")), "an old token is given back and a new one used");
            check(asked.get(1).contains("\"privacyStatus\":\"unlisted\"") && asked.get(1).contains("\"selfDeclaredMadeForKids\":false")
                    && asked.get(1).contains("\"enableAutoStart\":true") && asked.get(1).contains("\"enableAutoStop\":false"),
                    "unlisted, not for kids, starts by itself, doesn't stop by itself: " + asked.get(1));
            check(asked.stream().anyMatch(a -> a.startsWith("POST liveBroadcasts/bind")), "bound");
            asked.clear();
            check(made.stream.equals("str1") && "2027-01-03T15:00:05Z".equals(youtube.startedAt("vid1")), "shown by YouTube");
            asked.clear();
            youtube.end("vid1");
            check(asked.size() == 1 && asked.get(0).startsWith("POST liveBroadcasts/transition"), "ended");
            stage[0] = "ready";
            asked.clear();
            youtube.end("vid1");
            check(asked.stream().anyMatch(a -> a.startsWith("DELETE liveBroadcasts")), "one that never went live is removed");
            fault[0] = "liveStreams";
            asked.clear();
            String what = "";
            try {
                youtube.create("Game");
            } catch (IOException e) {
                what = e.getMessage();
            }
            check(what.contains("isn't set up for live streaming")
                    && asked.stream().anyMatch(a -> a.startsWith("DELETE liveBroadcasts")), "a half made one is removed: " + what);
            fault[0] = "";
            privacy[0] = "public";
            asked.clear();
            what = "";
            try {
                youtube.create("Game");
            } catch (IOException e) {
                what = e.getMessage();
            }
            check(what.contains("unlisted") && asked.stream().anyMatch(a -> a.startsWith("DELETE"))
                    && asked.stream().noneMatch(a -> a.startsWith("POST liveStreams")), "never anything but unlisted");
            check(unnamed[0] == 0, "every request names the project");
        } finally {
            server.stop(0);
        }
    }

    /** A server that takes the stream and then stops reading, like a mobile connection that has died without a word. */
    private static void dead(Path file) throws Exception {
        List<byte[]> units = StartCodes.split(Files.readAllBytes(file));
        byte[][] sets = {units.get(0), units.get(1), units.get(2)};
        byte[] first = units.stream().filter(u -> type(u, true) >= 16 && type(u, true) < 32).findFirst().orElseThrow();
        List<String> visits = Collections.synchronizedList(new ArrayList<>());
        try (ServerSocket camera = new ServerSocket(0); ServerSocket internet = new ServerSocket(0)) {
            accept(camera, new ArrayList<>(), socket -> play(socket, sets, List.of(first)));
            Thread silent = new Thread(() -> {
                List<Socket> kept = new ArrayList<>();
                while (true) {
                    try {
                        Socket socket = internet.accept();
                        kept.add(socket);
                        visits.add("");
                        OutputStream out = socket.getOutputStream();
                        out.write(3);
                        out.write(new byte[3072]);
                        reply(out, new RtmpSink.Amf().text("_result").number(1).bytes());
                        reply(out, new RtmpSink.Amf().text("_result").number(4).nothing().number(1).bytes());
                        reply(out, new RtmpSink.Amf().text("onStatus").number(0).nothing().object().field("level").text("status").end().bytes());
                    } catch (IOException e) {
                        if (internet.isClosed()) {
                            return;
                        }
                    }
                }
            });
            silent.setDaemon(true);
            silent.start();
            Relay.StageMaker endless = (headers, out) -> new Relay.VideoStage() {
                private final Thread pictures = new Thread(() -> {
                    out.setup(new byte[] {0x67, 66, 0, 40}, new byte[] {0x68, 1});
                    while (!Thread.interrupted()) {
                        out.video(new Frame(true, true, System.nanoTime() / 1_000_000, new byte[1 << 20]));
                        try {
                            Thread.sleep(50);
                        } catch (InterruptedException e) {
                            return;
                        }
                    }
                });

                @Override
                public void accept(Frame frame) {
                    if (!pictures.isAlive()) {
                        pictures.start();
                    }
                }

                @Override
                public void close() {
                    pictures.interrupt();
                }
            };
            Relay relay = new Relay("rtsp://127.0.0.1:" + camera.getLocalPort() + "/x",
                    "rtmp://127.0.0.1:" + internet.getLocalPort() + "/live/key", null, endless, Route.ANY, Route.ANY);
            relay.stuckMs = 500;
            relay.start();
            String lost = "";
            for (int i = 0; i < 400 && visits.size() < 4; i++) {
                Thread.sleep(20);
                lost = relay.internetState.startsWith("Lost") ? relay.internetState : lost;
            }
            relay.stop();
            check(visits.size() >= 4, "connects again after a dead connection: " + visits.size() + " " + relay.summary());
            check(lost.contains("nothing got through"), "says why: " + lost);
        }
    }

    /** A server that counts what arrives, until the sender says that it is done. */
    private static final class Taker implements AutoCloseable {
        final ServerSocket server = new ServerSocket(0);
        final List<Integer> pictures = new CopyOnWriteArrayList<>();
        /** The sound blocks, as hex. */
        final List<String> sounds = new CopyOnWriteArrayList<>();
        final List<String> said = new CopyOnWriteArrayList<>();
        /** The video as it came: "headers" or "picture", and the last byte of what they hold. */
        final List<String> video = new CopyOnWriteArrayList<>();
        volatile boolean deaf;

        Taker() throws IOException {
            accept(server, new ArrayList<>(), this::take);
        }

        String url() {
            return "rtmp://127.0.0.1:" + server.getLocalPort() + "/live/key";
        }

        private void take(Socket socket) throws Exception {
            java.io.DataInputStream in = new java.io.DataInputStream(new java.io.BufferedInputStream(socket.getInputStream()));
            OutputStream out = socket.getOutputStream();
            in.readFully(new byte[1537]);
            out.write(3);
            out.write(new byte[3072]);
            in.readFully(new byte[1536]);
            reply(out, new RtmpSink.Amf().text("_result").number(1).bytes());
            reply(out, new RtmpSink.Amf().text("_result").number(4).nothing().number(1).bytes());
            reply(out, new RtmpSink.Amf().text("onStatus").number(0).nothing().object().field("level").text("status").end().bytes());
            int chunk = 128;
            while (true) {
                while (deaf) {
                    Thread.sleep(20);
                }
                in.readUnsignedByte();
                byte[] head = new byte[11];
                in.readFully(head);
                byte[] body = new byte[(head[3] & 255) << 16 | (head[4] & 255) << 8 | head[5] & 255];
                for (int at = 0; at < body.length; at += chunk) {
                    if (at > 0) {
                        in.readUnsignedByte();
                    }
                    in.readFully(body, at, Math.min(chunk, body.length - at));
                }
                if (head[6] == 9) {
                    video.add((body[1] == 0 ? "headers " : "picture ") + body[body.length - 1]);
                }
                if (head[6] == 1) {
                    chunk = java.nio.ByteBuffer.wrap(body).getInt();
                } else if (head[6] == 9 && body[1] == 1) {
                    pictures.add((head[0] & 255) << 16 | (head[1] & 255) << 8 | head[2] & 255);
                } else if (head[6] == 8 && body[1] == 1) {
                    sounds.add(java.util.HexFormat.of().formatHex(body, 2, body.length));
                } else if (head[6] == 20) {
                    said.add(new String(body, java.nio.charset.StandardCharsets.ISO_8859_1));
                    if (said.get(said.size() - 1).contains("deleteStream")) {
                        return;
                    }
                }
            }
        }

        boolean saidGoodbye() {
            return said.stream().anyMatch(t -> t.contains("deleteStream"));
        }

        @Override
        public void close() throws IOException {
            server.close();
        }
    }

    private static void until(java.util.function.BooleanSupplier done, int ms) throws InterruptedException {
        for (int i = 0; i < ms / 10 && !done.getAsBoolean(); i++) {
            Thread.sleep(10);
        }
    }

    /** Stop lets the last seconds out; a second tap ends at once; without internet it ends by itself. */
    private static void finishing(Path file) throws Exception {
        byte[][] sets = new byte[3][];
        List<byte[]> pictures = new ArrayList<>();
        for (byte[] unit : StartCodes.split(Files.readAllBytes(file))) {
            int type = type(unit, true);
            if (type >= 32 && type <= 34) {
                sets[type - 32] = unit;
            } else if (type < 32) {
                pictures.add(unit);
            }
        }
        // Like a video chip: always keeps three pictures, until it hears that nothing more comes.
        Relay.StageMaker chip = (headers, out) -> new Relay.VideoStage() {
            private final java.util.ArrayDeque<Frame> kept = new java.util.ArrayDeque<>();

            @Override
            public void accept(Frame frame) {
                out.setup(headers.sps, headers.pps);
                kept.add(frame);
                if (kept.size() > 3) {
                    out.video(kept.poll());
                }
            }

            @Override
            public void finish() {
                while (!kept.isEmpty()) {
                    out.video(kept.poll());
                }
            }

            @Override
            public void close() {}
        };
        for (String way : new String[] {"in order", "at once", "no internet"}) {
            int[] followerStops = {0};
            try (ServerSocket camera = new ServerSocket(0); Taker taker = new Taker()) {
                accept(camera, new ArrayList<>(), socket -> play(socket, sets, pictures));
                Relay relay = new Relay("rtsp://127.0.0.1:" + camera.getLocalPort() + "/x", taker.url(), null, chip, Route.ANY, Route.ANY);
                relay.lookAheadMs = way.equals("at once") ? 700 : 500;
                relay.finishMs = 1_200;
                relay.follower = new Relay.Follower() {
                    @Override
                    public void start() {}

                    @Override
                    public void stop() {
                        followerStops[0]++;
                    }

                    @Override
                    public String text() {
                        return "";
                    }

                    @Override
                    public String summary() {
                        return "";
                    }
                };
                check(!relay.finish(), "nothing to finish before the first picture");
                relay.start();
                until(() -> !taker.pictures.isEmpty() && relay.framesIn == pictures.size(), 4_000);
                Thread.sleep(200);
                check(relay.air() == Job.Air.LIVE && relay.airMs() >= 0, way + ": pictures going out are live: " + relay.air());
                int before = taker.pictures.size();
                check(before > 0 && before < pictures.size() - 3, way + ": some are held back: " + before + " of " + pictures.size());
                taker.deaf = way.equals("no internet");
                long pressed = System.nanoTime();
                check(relay.finish() && relay.finishing() && relay.text().startsWith("Finishing"), way + ": says that it is finishing");
                check(relay.finish() && relay.finishing(), way + ": a double tap changes nothing");
                if (way.equals("at once")) {
                    Thread.sleep(100);
                    relay.stop();
                    Thread.sleep(300);
                    check(!relay.finishing() && taker.pictures.size() < pictures.size(), "stop ends it at once: " + taker.pictures.size());
                    continue;
                }
                until(relay::finished, 5_000);
                long took = (System.nanoTime() - pressed) / 1_000_000;
                check(relay.finished() && !relay.finishing() && followerStops[0] >= 1, way + ": ended by itself after " + took + " ms");
                if (way.equals("no internet")) {
                    check(took < 3_500, "does not hang without internet: " + took);
                    continue;
                }
                check(taker.pictures.size() == pictures.size() && relay.framesSkipped == 0,
                        way + ": every picture arrived: " + taker.pictures.size() + " of " + pictures.size() + " " + relay.summary());
                check(taker.pictures.get(pictures.size() - 1) == (pictures.size() - 1) * 50, way + ": with its time " + taker.pictures);
                check(taker.saidGoodbye(), way + ": the server hears that it was the end");
                check(took >= 350 && took < 2_000, way + ": at normal speed: " + took + " ms");
                Thread.sleep(1_050);
                check(!relay.finish(), way + ": a later tap has nothing to wait for");
                relay.stop();
            }
        }
        HoldBack hold = new HoldBack(100);
        hold.add(new Frame(true, true, 1_000, new byte[0]));
        hold.add(new Frame(true, false, 1_050, new byte[0]));
        check(hold.later(49).isEmpty() && hold.later(1).size() == 1 && hold.later(49).isEmpty() && !hold.isEmpty()
                && hold.later(1).size() == 1 && hold.isEmpty(), "goes on at its own speed");
    }

    private static void reply(OutputStream out, byte[] body) throws IOException {
        out.write(new byte[] {3, 0, 0, 0, 0, 0, (byte) body.length, 20, 0, 0, 0, 0});
        out.write(body);
    }

    private interface Visit {
        void with(Socket socket) throws Exception;
    }

    private static void accept(ServerSocket server, List<String> from, Visit visit) {
        Thread thread = new Thread(() -> {
            while (true) {
                try (Socket socket = server.accept()) {
                    from.add(socket.getInetAddress().getHostAddress());
                    visit.with(socket);
                } catch (Exception e) {
                    if (server.isClosed()) {
                        return;
                    }
                }
            }
        });
        thread.setDaemon(true);
        thread.start();
    }

    /** Which packets the camera leaves out. */
    private interface Lost {
        boolean lost(int picture, boolean first);
    }

    private static void play(Socket socket, byte[][] sets, List<byte[]> pictures) throws Exception {
        play(socket, sets, pictures, (picture, first) -> false);
    }

    private static void play(Socket socket, byte[][] sets, List<byte[]> pictures, Lost lost) throws Exception {
        play(socket, sets, pictures, lost, false);
    }

    /** With `sound`, also an AAC track of one channel, a block of "abcd" beside each picture. */
    private static void play(Socket socket, byte[][] sets, List<byte[]> pictures, Lost lost, boolean sound) throws Exception {
        BufferedReader in = new BufferedReader(new InputStreamReader(socket.getInputStream()));
        OutputStream out = socket.getOutputStream();
        String sdp = "v=0\r\nm=video 0 RTP/AVP 96\r\na=rtpmap:96 H265/90000\r\na=fmtp:96 sprop-vps=" + b64(sets[0]) + "; sprop-sps="
                + b64(sets[1]) + "; sprop-pps=" + b64(sets[2]) + "\r\na=control:track1\r\n"
                + (sound ? "m=audio 0 RTP/AVP 97\r\na=rtpmap:97 MPEG4-GENERIC/16000/1\r\na=fmtp:97 config=1408\r\na=control:track2\r\n" : "");
        for (int step = 0; step < (sound ? 4 : 3); step++) {
            String cseq = "";
            for (String line = in.readLine(); !line.isEmpty(); line = in.readLine()) {
                cseq = line.startsWith("CSeq") ? line : cseq;
            }
            String more = step == 0 ? "Content-Length: " + sdp.length() + "\r\n\r\n" + sdp
                    : "Session: 1\r\nTransport: RTP/AVP/TCP;interleaved=" + (sound && step == 2 ? "2-3" : "0-1") + "\r\n\r\n";
            out.write(("RTSP/1.0 200 OK\r\n" + cseq + "\r\n" + more).getBytes());
        }
        int seq = 0;
        for (int i = 0; i < pictures.size(); i++) {
            byte[] unit = pictures.get(i);
            if (sound) {
                int time = i * 800;
                out.write(new byte[] {'$', 2, 0, 20, (byte) 0x80, (byte) 0xe1, (byte) (i >> 8), (byte) i, (byte) (time >> 24),
                        (byte) (time >> 16), (byte) (time >> 8), (byte) time, 0, 0, 0, 8, 0, 16, 0, 4 << 3, 'a', 'b', 'c', 'd'});
            }
            if (type(unit, true) >= 16) {
                ByteArrayOutputStream joined = new ByteArrayOutputStream();
                joined.write(new byte[] {48 << 1, 1});
                for (byte[] set : sets) {
                    joined.write(new byte[] {(byte) (set.length >> 8), (byte) set.length});
                    joined.write(set);
                }
                packet(out, seq++, i * 4500, false, joined.toByteArray());
            }
            if (unit.length <= 1400) {
                if (!lost.lost(i, true)) {
                    packet(out, seq, i * 4500, true, unit);
                }
                seq++;
                continue;
            }
            for (int at = 2; at < unit.length; at += 1400) {
                boolean last = at + 1400 >= unit.length;
                ByteArrayOutputStream part = new ByteArrayOutputStream();
                part.write(unit[0] & 0x81 | 49 << 1);
                part.write(unit[1]);
                part.write((at == 2 ? 0x80 : 0) | (last ? 0x40 : 0) | type(unit, true));
                part.write(unit, at, Math.min(1400, unit.length - at));
                if (!lost.lost(i, at == 2)) {
                    packet(out, seq, i * 4500, last, part.toByteArray());
                }
                seq++;
            }
        }
        out.flush();
        while (in.read() >= 0) {
            // Wait until the reader has everything and closes.
        }
    }

    /** "Stream without sound": silence goes out, never the camera's sound, also after the camera was lost. */
    private static void withoutSound(Path file) throws Exception {
        check(Relay.silence(new byte[] {0x14, 0x08}).length == 6 && Relay.silence(new byte[] {0x11, (byte) 0x90}).length == 9
                && Relay.silence(new byte[] {0x2b, (byte) 0x92}) == null && Relay.silence(null) == null, "silence for one or two channels");
        byte[][] sets = new byte[3][];
        List<byte[]> pictures = new ArrayList<>();
        for (byte[] unit : StartCodes.split(Files.readAllBytes(file))) {
            int type = type(unit, true);
            if (type >= 32 && type <= 34) {
                sets[type - 32] = unit;
            } else if (type < 32) {
                pictures.add(unit);
            }
        }
        String quiet = java.util.HexFormat.of().formatHex(Relay.silence(new byte[] {0x14, 0x08}));
        // The cut-out, as far as a computer can: pictures go through as they are.
        Relay.StageMaker same = (headers, out) -> new Relay.VideoStage() {
            @Override
            public void accept(Frame frame) {
                out.setup(headers.sps, headers.pps);
                out.video(frame);
            }

            @Override
            public void close() {}
        };
        for (boolean silent : new boolean[] {true, false}) {
            Relay.silent = silent;
            try (ServerSocket camera = new ServerSocket(0); Taker taker = new Taker()) {
                // Each connection plays once; the camera is lost and found again during the wait.
                accept(camera, new ArrayList<>(), socket -> play(socket, sets, pictures, (picture, first) -> false, true));
                Relay relay = new Relay("rtsp://127.0.0.1:" + camera.getLocalPort() + "/x", taker.url(), null, same, Route.ANY,
                        Route.ANY);
                relay.start();
                until(() -> taker.sounds.size() >= 5, 5_000);
                relay.stop();
                List<String> got = new ArrayList<>(taker.sounds);
                check(got.size() >= 5 && got.stream().allMatch((silent ? quiet : "61626364")::equals),
                        silent ? "only silence goes out: " + got : "the camera's sound goes out: " + got);
            }
        }
        Relay.silent = false;
    }

    private static String on(Score score, long pictureMs) {
        Score.Board board = score.board(pictureMs, 0);
        return board == null ? "" : board.home.name + " " + board.home.goals + "-" + board.away.goals + " " + board.away.name;
    }

    /** Counting goals, and which pictures show them. */
    private static void goals() {
        long day = 1_800_000_000_000L;
        Score score = new Score();
        check(!score.shown() && on(score, 1_000).isEmpty(), "no score before the first goal");
        score.goal(true, 1, 10_000, day);
        check(score.goals(true) == 1 && score.shown(), "the phone shows a goal at once");
        check(on(score, 5_000).isEmpty() && on(score, 11_999).isEmpty() && on(score, 12_000).equals("Us 1-0 Them"),
                "held back or not, the video shows it only on pictures from after the tap");
        score.goal(false, 1, 20_000, day);
        score.goal(false, 1, 21_000, day);
        score.goal(false, -1, 21_500, day);
        check(on(score, 21_999).equals("Us 1-0 Them") && on(score, 22_000).equals("Us 1-1 Them") && on(score, 60_000).equals("Us 1-1 Them"),
                "a goal taken back before it was on the video never gets there");
        score.goal(false, -1, 70_000, day);
        check(on(score, 71_999).equals("Us 1-1 Them") && on(score, 72_000).equals("Us 1-0 Them"), "one taken back later goes as it came");
        score.goal(false, -1, 73_000, day);
        check(score.goals(false) == 0, "never below 0");
        score.goal(true, 1, 80_000, day);
        score.goal(false, 1, 80_500, day);
        score.goal(true, -1, 80_900, day);
        check(on(score, 82_100).equals("Us 1-0 Them") && on(score, 90_000).equals("Us 1-1 Them"), "the other side's goal stays");
        score.show(false);
        check(on(score, 90_001).isEmpty() && !score.shown(), "switched off");
        score.goal(true, 1, 91_000, day);
        check(on(score, 99_000).isEmpty() && score.goals(true) == 2, "and a goal does not switch it on again");
        score.show(true);
        check(on(score, 99_001).equals("Us 2-1 Them"), "switched on again, with every goal");

        Score early = new Score();
        early.show(true);
        check(on(early, 1).equals("Us 0-0 Them"), "switched on before any goal");
        Score wrong = new Score();
        wrong.goal(true, 1, 1_000, day);
        on(wrong, 9_000);
        wrong.goal(true, -1, 9_000, day);
        check(on(wrong, 12_000).isEmpty() && !wrong.shown(), "the only goal taken back: no score again");

        // The same game or not.
        check(score.next("g1", "s1", day) == Score.Game.ASK, "a score without a game to go by is asked about");
        score.begin(true, "g1", "s1", "Flash", "Fairport", day);
        check(on(score, 100_000).equals("Flash 2-1 Fairport"), "the names come with the game");
        check(score.next("g1", "s2", day + 90_000_000) == Score.Game.SAME, "another stream of the same game");
        check(score.next(null, "s1", day) == Score.Game.SAME, "the same stream again");
        check(score.next("g2", "s2", day) == Score.Game.NEW, "another game");
        check(score.next(null, null, day + 3_600_000) == Score.Game.ASK && score.next(null, null, day + 5 * 3_600_000) == Score.Game.NEW,
                "nothing to go by: asked, or new after a few hours");
        Score kept = new Score();
        kept.restore(score.text());
        check(on(kept, 1).equals("Flash 2-1 Fairport") && kept.next("g1", null, day) == Score.Game.SAME && kept.next("g2", null, day) == Score.Game.NEW,
                "the app was killed: all of it is back at once");
        kept.begin(true, "g1", "s3", null, null, day);
        check(on(kept, 2).equals("Flash 2-1 Fairport"), "unknown names don't replace known ones");
        kept.begin(false, "g2", "s4", null, null, day);
        check(on(kept, 3).isEmpty() && kept.goals(true) == 0 && kept.name(true).equals("Us") && !kept.shown(), "a new game starts at nothing");

        // Television's order and the colours of the shirts.
        score.atHome(false);
        score.kit(true, Kit.NAVY);
        score.kit(false, Kit.YELLOW);
        Score.Board away = score.board(100_001, 0);
        check(on(score, 100_001).equals("Fairport 1-2 Flash") && away.home.kit == Kit.YELLOW && away.away.kit == Kit.NAVY,
                "away: on the right, with the goals and the colour");
        score.goal(true, 1, 110_000, day);
        check(on(score, 112_000).equals("Fairport 1-3 Flash"), "our goal still counts for us");
        kept.restore(score.text());
        check(on(kept, 4).equals("Fairport 1-3 Flash") && kept.kit(true) == Kit.NAVY && kept.kit(false) == Kit.YELLOW, "kept with the score");
        kept.begin(true, "g1", "s5", null, null, day);
        check(!kept.atHome() && kept.kit(false) == Kit.YELLOW, "the same game keeps them");
        kept.begin(false, "g3", "s6", null, null, day);
        check(kept.atHome() && kept.kit(true) == Kit.NAVY && kept.kit(false) == Kit.WHITE, "a new game keeps only our own shirts");
        Score before = new Score();
        before.restore("{\"game\":\"g\",\"stream\":\"\",\"us\":\"Flash\",\"them\":\"Them\",\"goals\":\"1 0\",\"show\":\"ON\",\"touched\":\"1\"}");
        check(on(before, 1).equals("Flash 1-0 Them") && before.kit(true) == Kit.WHITE, "a score that an earlier version kept");
        for (Kit kit : Kit.values()) {
            check(Kit.contrast(kit.color, kit.behind()) >= 4.5, kit + " can be read on the video");
        }

        Score none = new Score();
        for (String bad : new String[] {"", "{}", "[1]", "{\"goals\":\"1 x\"}", "{\"goals\":\"3 1\",\"show\":\"ON\"}"}) {
            none.restore(bad);
        }
        check(none.goals(true) == 0 && !none.shown() && none.next(null, null, day) == Score.Game.NEW, "what can't be read is left");

        check(names("Hilton Heat", "Upper 90 FC").equals("Hilton Heat/Upper 90 FC"), "short names stay");
        check(names("Western New York Flash 2013 Boys", "Cuyahoga Valley Soccer Academy").equals("Western New York/Cuyahoga Valley"), "long ones lose words");
        check(names("Lakefront Soccer Club B2013", null).equals("Lakefront/Them"), "no opponent known");
        check(names("Rochester Flash 2013", "Rochester Flash 2012").equals("Us/Them"), "never the same name twice");
        check(names("Wolverhamptonwanderers", "2013 Girls Soccer Club").equals("Wolverhamptonwa\u2026/2013 Girls"), "one long word, or only common ones");
    }

    /** The clock and the cards as the video shows them: "34' Us 0-0 Them Y18' / R34'". */
    private static String full(Score score, long pictureMs) {
        Score.Board board = score.board(pictureMs, 0);
        if (board == null) {
            return "";
        }
        StringBuilder all = new StringBuilder(board.minute + " " + on(score, pictureMs));
        for (Score.Side side : new Score.Side[] {board.home, board.away}) {
            all.append(side == board.home ? "" : " /");
            for (Score.Event card : side.cards) {
                all.append(card.red ? " R" : " Y").append(card.minute);
            }
        }
        return all.toString();
    }

    /** The game's clock and the cards. Here the calendar and the pictures' clock are the same. */
    private static void clockAndCards() {
        long min = 60_000;
        long start = 1_800_000_000_000L;
        long late = Score.LATER_MS;
        Score score = new Score();
        check(score.clock() == Score.Clock.KICK_OFF && score.newest() == null && score.minute(start).isEmpty(), "before the game");
        score.card(true, false, start - 5 * min);
        check(full(score, start).equals(" Us 0-0 Them Y /"), "a card without a kick-off has no minute: " + full(score, start));
        score.takeBack(start);
        check(full(score, start).isEmpty() && !score.shown(), "taken back: nothing is shown again");

        score.clock(start);
        check(score.clock() == Score.Clock.HALF_TIME && score.shown(), "kicked off");
        check(full(score, start + late - 1).isEmpty() && full(score, start + late).equals("1' Us 0-0 Them /"), "the video shows 0-0 from the kick-off on");
        check(full(score, start + late + min - 1).startsWith("1'") && full(score, start + late + min).startsWith("2'"), "minutes as they are counted");
        score.card(false, false, start + 17 * min + 1);
        check(full(score, start + 17 * min + late).equals("18' Us 0-0 Them /") && full(score, start + 17 * min + late + 1).equals("18' Us 0-0 Them / Y18'"),
                "a card on pictures from after it was given");
        score.card(true, true, start + 20 * min);
        check(score.newest().red && score.newest().ours, "what would be taken back");
        score.takeBack(start + 20 * min + 1_000);
        check(full(score, start + 20 * min + 5_000).equals("21' Us 0-0 Them / Y18'"), "a card taken back soon is never on the video");

        // 35 minutes and two more.
        score.clock(start + 37 * min);
        check(score.minute(start + 36 * min + 1).equals("37'") && score.minute(start + 40 * min).equals("HT"), "the half runs on until half-time");
        score.card(true, true, start + 40 * min);
        check(score.newest().minute.equals("35'"), "a card in the break: " + score.newest().minute);
        score.takeBack(start + 40 * min);
        score.takeBack(start + 41 * min);
        check(score.minute(start + 41 * min).equals("42'") && score.clock() == Score.Clock.HALF_TIME, "half-time taken back: the clock never stopped");
        score.clock(start + 42 * min);
        score.takeBack(start + 42 * min);
        score.clock(start + 37 * min);
        score.clock(start + 50 * min);
        check(score.minute(start + 50 * min).equals("36'") && score.minute(start + 60 * min).equals("46'"), "the second half starts after 35: "
                + score.minute(start + 50 * min));
        score.atHome(false);
        score.card(true, true, start + 60 * min);

        Score kept = new Score();
        kept.restore(score.text());
        check(full(kept, start + 61 * min).equals(full(score, start + 61 * min)) && full(kept, start + 60 * min + late).equals("46' Them 0-0 Us Y18' / R46'"),
                "closed and opened again, the clock went on: " + full(kept, start + 60 * min + late));
        check(kept.clock() == Score.Clock.FULL_TIME && kept.text().equals(score.text()), "and the button too");
        check(kept.next(null, null, start + 62 * min) == Score.Game.ASK, "a game without goals is asked about too");
        kept.clock(start + 86 * min);
        check(kept.minute(start + 99 * min).equals("FT") && kept.clock() == Score.Clock.OVER, "full time");
        kept.clock(start + 87 * min);
        kept.card(false, false, start + 88 * min);
        check(kept.newest().minute.equals("72'") && kept.clock() == Score.Clock.OVER, "a card after the end: " + kept.newest().minute);
        kept.begin(false, "g9", null, null, null, start + 99 * min);
        check(kept.clock() == Score.Clock.KICK_OFF && kept.newest() == null && full(kept, start + 99 * min).isEmpty(), "a new game, a new clock");

        for (int half : new int[] {25, 30, 35, 40, 45}) {
            for (int off = -2; off <= 2; off++) {
                Score one = new Score();
                one.clock(start);
                one.clock(start + (half + off) * min);
                one.clock(start + 60 * min);
                check(one.minute(start + 60 * min).equals(half + 1 + "'"), "halves of " + half + ", " + off + " minutes off");
            }
        }
    }

    private static String names(String us, String them) {
        return String.join("/", Score.brief(us, them));
    }

    /** A camera that is passed on unchanged gets the score by encoding it again, from a complete picture on, and only then. */
    private static void scoreOnWhole(Path file) throws Exception {
        byte[] sps = null;
        byte[] pps = null;
        for (byte[] unit : StartCodes.split(Files.readAllBytes(file))) {
            sps = (unit[0] & 31) == 7 ? unit : sps;
            pps = (unit[0] & 31) == 8 ? unit : pps;
        }
        byte[][] sets = {sps, pps};
        Relay.CutSettings all = Relay.CutSettings.whole(PictureSize.of(sps, false), new Score());
        ViewPath path = new ViewPath(1920, 1080, all.width, all.height);
        ViewPath.Box box = path.at(0);
        check(all.width == 1920 && all.height == 1080 && !all.straighten && box.left == 0 && box.top == 0 && box.right == 1 && box.bottom == 1,
                "the whole picture, at its own size");
        ViewPath.Box wide = new ViewPath(1536, 432, 1536, 432).at(0);
        check(wide.left == 0 && wide.right == 1 && wide.top == 0 && wide.bottom == 1, "also a panorama's");
        // Pictures 0 to 39, a complete one every ten; the score is wanted from the third of those on.
        for (String way : new String[] {"never wanted", "works", "refused at once", "breaks later"}) {
            int[] asked = {0};
            boolean[] failed = {false};
            try (ServerSocket camera = new ServerSocket(0); Taker taker = new Taker()) {
                accept(camera, new ArrayList<>(), socket -> playAvc(socket, sets));
                Relay relay = new Relay("rtsp://127.0.0.1:" + camera.getLocalPort() + "/x", taker.url(), null, null, Route.ANY, Route.ANY);
                relay.overlayWanted = () -> !way.equals("never wanted") && ++asked[0] >= 3;
                relay.overlayFailed = () -> failed[0] = true;
                relay.overlay = (headers, out) -> {
                    if (way.equals("refused at once")) {
                        throw new IOException("no");
                    }
                    byte[] own = headers.sps.clone();
                    own[own.length - 1] ^= 1;
                    return new Relay.VideoStage() {
                        private int count;

                        @Override
                        public void accept(Frame frame) throws IOException {
                            if (way.equals("breaks later") && ++count > 5) {
                                throw new IOException("broken");
                            }
                            byte[] data = frame.data.clone();
                            data[data.length - 1] += 100;
                            out.setup(own, new byte[] {headers.pps[0], 77});
                            out.video(new Frame(true, frame.key, frame.timeMs, data));
                        }

                        @Override
                        public void close() {}
                    };
                };
                // The check before the stream is one connection, the stream the next.
                relay.start();
                until(() -> taker.video.stream().filter(v -> v.startsWith("picture")).count() >= (way.equals("breaks later") ? 35 : 40), 5_000);
                Thread.sleep(50);
                relay.stop();
                List<String> want = new ArrayList<>(List.of("headers " + pps[pps.length - 1]));
                for (int i = 0; i < 40; i++) {
                    boolean scored = i >= 20 && (way.equals("works") || way.equals("breaks later") && i < 25);
                    if (way.equals("breaks later") && i >= 25 && i < 30) {
                        continue;
                    }
                    if (i == 20 && scored) {
                        want.add("headers 77");
                    } else if (i == 30 && way.equals("breaks later")) {
                        want.add("headers " + pps[pps.length - 1]);
                    }
                    want.add("picture " + (i + 1 + (scored ? 100 : 0)));
                }
                want.replaceAll(one -> one.startsWith("picture") ? "picture " + (byte) Integer.parseInt(one.substring(8)) : one);
                check(new ArrayList<>(taker.video).equals(want), "the score on a passed-on stream, " + way + ": " + taker.video);
                check(failed[0] == (way.equals("refused at once") || way.equals("breaks later")), way + ": the screen hears of it");
                check(relay.cameraConnections == 1 && relay.internetConnections == 1, way + ": nothing is connected again");
            }
        }
    }

    /** During a stream: other pictures from the camera, and following switched on. The connection to the internet stays. */
    private static void changedLive(Path file) throws Exception {
        byte[] sps = null;
        byte[] pps = null;
        for (byte[] unit : StartCodes.split(Files.readAllBytes(file))) {
            sps = (unit[0] & 31) == 7 ? unit : sps;
            pps = (unit[0] & 31) == 8 ? unit : pps;
        }
        byte[][] sets = {sps, pps};
        Relay.StageMaker made = (headers, out) -> new Relay.VideoStage() {
            @Override
            public void accept(Frame frame) {
                out.setup(headers.sps, new byte[] {headers.pps[0], 77});
                out.video(frame);
            }

            @Override
            public void close() {}
        };
        Relay.StageMaker refuses = (headers, out) -> {
            throw new IOException("no");
        };
        for (String way : new String[] {"works", "no camera there", "the phone can't"}) {
            try (ServerSocket small = new ServerSocket(0); ServerSocket large = new ServerSocket(0); Taker taker = new Taker()) {
                accept(small, new ArrayList<>(), socket -> playOn(socket, sets, 0));
                accept(large, new ArrayList<>(), socket -> playOn(socket, sets, 100));
                if (way.equals("no camera there")) {
                    large.close();
                }
                Relay relay = new Relay("rtsp://127.0.0.1:" + small.getLocalPort() + "/x", taker.url(), null, null, Route.ANY, Route.ANY);
                relay.start();
                until(() -> taker.pictures.size() > 30, 5_000);
                check(!relay.makes(), "passed on");
                relay.change("rtsp://127.0.0.1:" + large.getLocalPort() + "/x", way.equals("the phone can't") ? refuses : made);
                boolean works = way.equals("works");
                boolean[] told = {false};
                boolean[] live = {true};
                int had = taker.pictures.size();
                until(() -> {
                    live[0] &= relay.air() == Job.Air.LIVE;
                    told[0] |= relay.takeChangeFailed();
                    return taker.pictures.size() > had + 60 && (works || told[0]);
                }, 8_000);
                List<String> got = new ArrayList<>(taker.video);
                List<Integer> times = new ArrayList<>(taker.pictures);
                relay.stop();
                check(relay.makes() == works && told[0] == !works, way + ": the screen hears how it went");
                int last = Integer.parseInt(got.get(got.size() - 1).replaceAll("[^0-9]", ""));
                check(last > 100 == works, way + ": the right pictures go out in the end, " + got.get(got.size() - 1));
                check(got.contains("headers 77") == works, way + ": described anew when they change");
                check(relay.internetConnections == 1 && live[0], way + ": the stream is never connected again");
                for (int i = 1; i < times.size(); i++) {
                    check(times.get(i) >= times.get(i - 1), way + ": times go on");
                }
            }
        }

        try (ServerSocket camera = new ServerSocket(0); Taker taker = new Taker()) {
            accept(camera, new ArrayList<>(), socket -> playOn(socket, sets, 0));
            Relay relay = new Relay("rtsp://127.0.0.1:" + camera.getLocalPort() + "/x", taker.url(), null, made, Route.ANY, Route.ANY);
            relay.lookAheadMs = 4_000;
            relay.start();
            until(() -> taker.pictures.size() > 30, 5_000);
            boolean[] runs = {false};
            boolean[] live = {true};
            relay.follow(new Relay.Follower() {
                @Override
                public void start() {
                    runs[0] = true;
                }

                @Override
                public void stop() {
                    runs[0] = false;
                }

                @Override
                public String text() {
                    return "";
                }

                @Override
                public String summary() {
                    return "";
                }
            });
            check(runs[0], "the follower starts");
            int had = taker.pictures.size();
            long from = System.nanoTime();
            until(() -> {
                live[0] &= relay.air() == Job.Air.LIVE;
                return taker.pictures.size() > had + 5;
            }, 8_000);
            long ms = (System.nanoTime() - from) / 1_000_000;
            until(() -> taker.pictures.size() > had + 60, 5_000);
            List<String> got = new ArrayList<>(taker.video);
            relay.stop();
            check(ms > 3_500 && ms < 6_000 && live[0], "nothing new for that long, once, and the stream is still live: " + ms);
            got.removeIf(one -> one.startsWith("headers"));
            for (int i = 1; i < got.size(); i++) {
                int a = Integer.parseInt(got.get(i - 1).substring(8));
                int b = Integer.parseInt(got.get(i).substring(8));
                check(b == a % 90 + 1, "following switched on: no picture is lost, " + got);
            }
            check(relay.cameraConnections == 1 && relay.internetConnections == 1 && !runs[0], "nothing is connected again");
        }

        // The Wi-Fi to the camera gets only half of it through, then it is good again.
        try (ServerSocket camera = new ServerSocket(0); Taker taker = new Taker()) {
            int[] visits = {0};
            accept(camera, new ArrayList<>(), socket -> playOn(socket, sets, 0, visits[0]++ < 2 ? 40 : 20));
            Relay relay = new Relay("rtsp://127.0.0.1:" + camera.getLocalPort() + "/x", taker.url(), null, made, Route.ANY, Route.ANY);
            relay.behindMs = 900;
            relay.start();
            boolean[] told = {false};
            until(() -> {
                told[0] |= relay.reading().late;
                return relay.cameraConnections == 2 && taker.pictures.size() > 90;
            }, 10_000);
            int had = taker.pictures.size();
            until(() -> taker.pictures.size() > had + 60, 5_000);
            check(told[0] && !relay.reading().late, "a picture that arrives late is told, until it is on time again");
            check(relay.cameraConnections == 2 && relay.internetConnections == 1 && taker.pictures.size() > had + 60,
                    "the camera is asked anew once, and the stream goes on: " + relay.summary());
            relay.stop();
        }
    }

    /** A picture every 20 ms for as long as somebody reads, the last byte of each 1 to 90, or 101 to 120 with `from`. */
    private static void playOn(Socket socket, byte[][] sets, int from) throws Exception {
        playOn(socket, sets, from, 20);
    }

    /** Pictures of 20 ms each, one every `paceMs`. */
    private static void playOn(Socket socket, byte[][] sets, int from, long paceMs) throws Exception {
        describe(socket, sets);
        OutputStream out = socket.getOutputStream();
        long start = System.nanoTime();
        for (int i = 0; i < 2_000; i++) {
            byte[] body = {(byte) (i % 10 == 0 ? 0x65 : 0x41), 9, 9, 9, (byte) (from + i % (from == 0 ? 90 : 20) + 1)};
            packet(out, i, i * 1_800, true, body);
            out.flush();
            Thread.sleep(Math.max(0, i * paceMs - (System.nanoTime() - start) / 1_000_000));
        }
    }

    /** Forty small pictures, the last byte of each its number from 1 on. */
    private static void playAvc(Socket socket, byte[][] sets) throws Exception {
        BufferedReader in = describe(socket, sets);
        OutputStream out = socket.getOutputStream();
        for (int i = 0; i < 40; i++) {
            packet(out, i, i * 4500, true, new byte[] {(byte) (i % 10 == 0 ? 0x65 : 0x41), 9, 9, 9, (byte) (i + 1)});
        }
        out.flush();
        while (in.read() >= 0) {
            // Wait until the reader has everything and closes.
        }
    }

    /** Answers until the pictures may come. */
    private static BufferedReader describe(Socket socket, byte[][] sets) throws Exception {
        BufferedReader in = new BufferedReader(new InputStreamReader(socket.getInputStream()));
        OutputStream out = socket.getOutputStream();
        String sdp = "v=0\r\nm=video 0 RTP/AVP 96\r\na=rtpmap:96 H264/90000\r\na=fmtp:96 packetization-mode=1;sprop-parameter-sets="
                + b64(sets[0]) + "," + b64(sets[1]) + "\r\na=control:track1\r\n";
        for (int step = 0; step < 3; step++) {
            String cseq = "";
            for (String line = in.readLine(); !line.isEmpty(); line = in.readLine()) {
                cseq = line.startsWith("CSeq") ? line : cseq;
            }
            out.write(("RTSP/1.0 200 OK\r\n" + cseq + "\r\n" + (step == 0 ? "Content-Length: " + sdp.length() + "\r\n\r\n" + sdp
                    : "Session: 1\r\nTransport: RTP/AVP/TCP;interleaved=0-1\r\n\r\n")).getBytes());
        }
        return in;
    }

    private static void packet(OutputStream out, int seq, int time, boolean last, byte[] body) throws Exception {
        int size = body.length + 12;
        out.write(new byte[] {'$', 0, (byte) (size >> 8), (byte) size, (byte) 0x80, (byte) (96 | (last ? 0x80 : 0)),
                (byte) (seq >> 8), (byte) seq, (byte) (time >> 24), (byte) (time >> 16), (byte) (time >> 8), (byte) time, 0, 0, 0, 7});
        out.write(body);
    }

    private static String b64(byte[] b) {
        return Base64.getEncoder().encodeToString(b);
    }
}
