package org.soccercam.settingswitch;

import java.io.File;
import java.net.ServerSocket;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Map;
import java.util.function.Consumer;
import org.soccercam.livesender.Route;

/** Every fault a press can meet. Run with test.sh. */
final class Checks {
    private static int passed;
    private static File folder;
    private static int number;

    private static void check(boolean ok, String what) {
        if (!ok) {
            throw new AssertionError(what);
        }
        passed++;
    }

    private static Switch on(FakeCamera camera, PressLog log) {
        return new Switch(new Camera(Route.ANY, "127.0.0.1", camera.port(), "admin", FakeCamera.PASSWORD, 400), log, 1_200, 60);
    }

    private static PressLog log() {
        File mine = new File(folder, "" + ++number);
        mine.mkdirs();
        return new PressLog(mine);
    }

    private static void expect(Switch.Result r, Switch.Verdict verdict, int value, String text, String what) {
        check(r.verdict == verdict && r.value == value && r.text.contains(text), what + ": " + r.verdict + " " + r.value + " " + r.text);
        check(!r.text.contains(FakeCamera.PASSWORD) && !r.times.contains(FakeCamera.PASSWORD), what + ": password in the text");
    }

    /** One camera, one test, and what must hold after every test. */
    private static void with(String what, Consumer<FakeCamera> test) throws Exception {
        try (FakeCamera camera = new FakeCamera(0)) {
            String before = others(camera);
            test.accept(camera);
            check(camera.commands.stream().allMatch(c -> c.startsWith("Get") || c.matches("Log(in|out)|SetImage")), what + ": other commands");
            check(camera.requests.stream().allMatch(r -> !r.substring(0, r.indexOf(" HTTP")).contains("pa:")), what + ": password in an address");
            check(camera.requests.stream().allMatch(r -> !r.contains("w/rd") || r.contains("cmd=Login")), what + ": password outside the login");
            if (!what.startsWith("drift")) {
                check(before.equals(others(camera)), what + ": another setting changed");
            }
        }
    }

    private static String others(FakeCamera camera) {
        return Json.write(camera.settings).replaceAll("\"sharpen\":\\d+", "");
    }

    @SuppressWarnings("unchecked")
    private static void set(FakeCamera camera, String block, String name, Object value) {
        Map<String, Object> copy = new java.util.LinkedHashMap<>((Map<String, Object>) camera.settings.get(block));
        copy.put(name, value);
        camera.settings.put(block, copy);
    }

    private static long count(FakeCamera camera, String command) {
        return camera.commands.stream().filter(command::equals).count();
    }

    public static void main(String[] args) throws Exception {
        folder = new File(args[0]);
        String odd = "{\"a\":[1,-2.50,true,null,\"x\\\"\\\\\\u00e9\\n\"],\"b\":{},\"c\":[]}";
        check(Json.write(Json.read(odd)).equals(Json.write(Json.read(Json.write(Json.read(odd))))), "JSON there and back");
        check(Json.write(Json.read(odd)).contains("-2.50"), "numbers stay as they were");
        for (int i = 1; i < odd.length(); i++) {
            try {
                Json.read(odd.substring(0, i));
                check(false, "half an answer read at " + i);
            } catch (java.io.IOException e) {
                passed++;
            }
        }

        with("a game", c -> {
            Switch s = on(c, log());
            expect(s.look(), Switch.Verdict.READ, 145, "Recording is switched on", "first look");
            for (int i = 0; i < 3; i++) {
                Switch.Result r = s.press(128);
                expect(r, Switch.Verdict.DONE, 128, "", "changed");
                check(!r.other && r.times.matches("sent .*, answered .*, camera clock \\+[23]\\.\\d s"), "times: " + r.times);
                check(c.sharpen() == 128, "camera is on 128");
                expect(s.press(128), Switch.Verdict.DONE, 128, "already 128", "changed twice");
                expect(s.press(145), Switch.Verdict.DONE, 145, "Settings as saved", "normal");
                expect(s.press(145), Switch.Verdict.DONE, 145, "already 145", "normal twice");
                check(c.sharpen() == 145, "camera is on 145");
            }
            check(count(c, "SetImage") == 6, "a second press sends nothing");
            check(c.logins.isEmpty(), "no login left behind");
        });
        with("reopened", c -> {
            PressLog log = log();
            on(c, log).look();
            on(c, log).press(128);
            expect(on(c, log).press(145), Switch.Verdict.DONE, 145, "Settings as saved", "normal after the app was closed");
        });
        with("starts at 128", c -> {
            set(c, "Image", "sharpen", 128);
            Switch s = on(c, log());
            expect(s.look(), Switch.Verdict.READ, 128, "", "look");
            expect(s.press(145), Switch.Verdict.DONE, 145, "", "back without saved settings");
        });
        with("another value", c -> {
            set(c, "Image", "sharpen", 100);
            Switch s = on(c, log());
            expect(s.look(), Switch.Verdict.READ, 100, "No test today", "look");
            expect(s.press(128), Switch.Verdict.NOT_DONE, 100, "Nothing was changed", "changed");
            expect(s.press(145), Switch.Verdict.NOT_DONE, 100, "Nothing was changed", "normal");
            check(count(c, "SetImage") == 0, "nothing sent");
        });
        with("not there", c -> {
            Switch s = on(c, log());
            c.fault = (command, n) -> "gone";
            expect(s.look(), Switch.Verdict.NOT_DONE, 0, "Can't reach the camera. Nothing was changed", "look");
            expect(s.press(128), Switch.Verdict.NOT_DONE, 0, "Can't reach the camera. Nothing was changed", "press");
            check(count(c, "SetImage") == 0, "nothing sent");
            c.fault = (command, n) -> "";
            expect(s.press(128), Switch.Verdict.DONE, 128, "", "and again when it is back");
        });
        int closed;
        try (ServerSocket gone = new ServerSocket(0)) {
            closed = gone.getLocalPort();
        }
        expect(new Switch(new Camera(Route.ANY, "127.0.0.1", closed, "admin", "x", 400), log(), 1_200, 60).press(128),
                Switch.Verdict.NOT_DONE, 0, "Nothing was changed", "no camera at all");
        try (FakeCamera one = new FakeCamera(0)) {
            check(Camera.find(Route.ANY, "127.0.0.77", one.port()).equals("127.0.0.1"), "finds the camera");
            check(one.requests.stream().noneMatch(r -> r.contains("Login")), "without a login");
        }
        try {
            Camera.find(Route.ANY, "127.0.0.77", closed);
            check(false, "found nothing, but said so");
        } catch (java.io.IOException e) {
            check(e.getMessage().startsWith("No camera found"), "says that there is none");
        }
        with("wrong password", c -> {
            Switch s = new Switch(new Camera(Route.ANY, "127.0.0.1", c.port(), "admin", "no", 400), log(), 1_200, 60);
            Switch.Result r = s.press(128);
            expect(r, Switch.Verdict.NOT_DONE, 0, "Is the password right?", "wrong password");
            check(!r.mayAskAgain && count(c, "Login") == 1, "one try only, or the camera locks the account");
        });
        with("too many logins", c -> {
            for (int i = 0; i < 5; i++) {
                c.logins.add("other" + i);
            }
            expect(on(c, log()).press(128), Switch.Verdict.NOT_DONE, 0, "too many logins", "too many logins");
        });
        with("refused", c -> {
            c.fault = (command, n) -> command.equals("SetImage") ? "no" : "";
            expect(on(c, log()).press(128), Switch.Verdict.NOT_DONE, 145, "refused SetImage (-13). The camera is still on 145", "refused");
            check(c.logins.isEmpty(), "no login left behind");
        });
        with("ignored", c -> {
            c.ignoresSet = true;
            expect(on(c, log()).press(128), Switch.Verdict.NOT_DONE, 145, "still on 145", "a yes that did nothing");
        });
        for (String how : new String[] {"deaf", "half"}) {
            with(how, c -> {
                c.fault = (command, n) -> command.equals("SetImage") ? how : "";
                Switch.Result r = on(c, log()).press(128);
                expect(r, Switch.Verdict.DONE, 128, "", "done, but the answer got lost: " + how);
                check(r.times.contains("no answer"), "it says so: " + r.times);
                check(count(c, "SetImage") == 1, "sent once");
            });
        }
        with("lost", c -> {
            c.fault = (command, n) -> command.equals("SetImage") ? "lost" : "";
            expect(on(c, log()).press(128), Switch.Verdict.NOT_DONE, 145, "still on 145. Press again", "never arrived");
        });
        for (String how : new String[] {"deaf", "lost"}) {
            with("silence after " + how, c -> {
                Switch s = on(c, log());
                boolean[] sent = new boolean[1];
                c.fault = (command, n) -> {
                    boolean gone = sent[0];
                    sent[0] |= command.equals("SetImage");
                    return gone ? "gone" : command.equals("SetImage") ? how : "";
                };
                Switch.Result r = s.press(128);
                expect(r, Switch.Verdict.NOT_KNOWN, 0, "145 or 128", "not known");
                check(r.mayAskAgain, "keeps asking");
                expect(s.look(), Switch.Verdict.NOT_KNOWN, 0, "145 or 128", "still not known");
                expect(s.press(145), Switch.Verdict.NOT_KNOWN, 0, "145 or 128", "a press can't make it known either");
                c.fault = (command, n) -> "";
                r = s.look();
                check(r.times.matches("sent .*, no answer, camera clock .*"), "times of the press: " + r.times);
                expect(r, how.equals("deaf") ? Switch.Verdict.DONE : Switch.Verdict.NOT_DONE, how.equals("deaf") ? 128 : 145, "The last press did",
                        "known once it answers");
                expect(s.look(), Switch.Verdict.READ, how.equals("deaf") ? 128 : 145, "", "and settled");
                expect(s.press(145), Switch.Verdict.DONE, 145, "Settings as saved", "back to normal");
                check(c.logins.isEmpty(), "the lost login was given back: " + c.logins);
            });
        }
        with("login ran out", c -> {
            c.fault = (command, n) -> {
                if (command.equals("SetImage") && n == 1) {
                    c.logins.clear();
                }
                return "";
            };
            expect(on(c, log()).press(128), Switch.Verdict.DONE, 128, "", "logs in again");
            check(count(c, "Login") == 2 && c.logins.isEmpty(), "and gives it back");
        });
        with("logout fails", c -> {
            Switch s = on(c, log());
            c.fault = (command, n) -> command.equals("Logout") ? "lost" : "";
            for (int i = 0; i < 8; i++) {
                expect(s.press(i % 2 == 0 ? 128 : 145), Switch.Verdict.DONE, i % 2 == 0 ? 128 : 145, "", "press " + i);
            }
            check(c.logins.size() == 1, "one login at most, however many presses: " + c.logins.size());
        });
        with("drift in the picture settings", c -> {
            boolean[] once = new boolean[1];
            c.afterSet = () -> {
                if (!once[0]) {
                    once[0] = true;
                    set(c, "Image", "bright", 99);
                }
            };
            Switch.Result r = on(c, log()).press(128);
            expect(r, Switch.Verdict.DONE, 128, "", "put back");
            check(!r.other && String.valueOf(((Map<?, ?>) c.settings.get("Image")).get("bright")).equals("118"), "brightness as before");
        });
        with("drift elsewhere", c -> {
            Switch s = on(c, log());
            s.look();
            c.afterSet = () -> set(c, "Enc", "audio", 7);
            Switch.Result r = s.press(128);
            expect(r, Switch.Verdict.DONE, 128, "BUT something else is different. Different: Enc.audio null -> 7", "reported");
            check(r.other, "and marked");
            r = s.press(145);
            expect(r, Switch.Verdict.DONE, 145, "BUT not everything is as saved. Different: Enc.audio", "normal does not claim all is well");
            check(r.other, "and marked again");
        });
        with("recording switched off", c -> {
            set(c, "Rec", "enable", 0);
            expect(on(c, log()).look(), Switch.Verdict.READ, 145, "RECORDING IS SWITCHED OFF", "says so");
            set(c, "Rec", "enable", 1);
        });
        try {
            on(new FakeCamera(0), log()).press(200);
            check(false, "200 accepted");
        } catch (IllegalArgumentException e) {
            passed++;
        }
        PressLog log = log();
        log.add("one");
        log.add("two");
        check(log.last(1).matches("(?s)20\\d\\d-\\d\\d-\\d\\d \\d\\d:\\d\\d:\\d\\d\\.\\d{3}  two\n") && log.all().split("\n").length == 2, "the list of presses");
        try (var files = Files.walk(Path.of(args[0]))) {
            for (Path file : files.filter(Files::isRegularFile).toList()) {
                check(!Files.readString(file).contains("w/rd"), "password in " + file);
            }
        }
        System.out.println(passed + " checks passed");
    }
}
