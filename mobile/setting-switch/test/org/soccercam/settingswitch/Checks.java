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
    private static Setting what = Setting.SHARPENING;

    private static void check(boolean ok, String what) {
        if (!ok) {
            throw new AssertionError(what);
        }
        passed++;
    }

    private static Switch on(FakeCamera camera, PressLog log) {
        return new Switch(what, new Camera(Route.ANY, "127.0.0.1", camera.port(), "admin", FakeCamera.PASSWORD, 400), log, 1_200, 60);
    }

    private static PressLog log() {
        File mine = new File(folder, "" + ++number);
        mine.mkdirs();
        return new PressLog(mine);
    }

    private static void expect(Switch.Result r, Switch.Verdict verdict, Object wanted, String text, String what) {
        String value = wanted.equals(0) ? "" : String.valueOf(wanted);
        check(r.verdict == verdict && r.value.equals(value) && r.text.contains(text), what + ": " + r.verdict + " " + r.value + " " + r.text);
        check(!r.text.contains(FakeCamera.PASSWORD) && !r.times.contains(FakeCamera.PASSWORD), what + ": password in the text");
    }

    /** One camera, one test, and what must hold after every test. */
    private static void with(String name, Consumer<FakeCamera> test) throws Exception {
        try (FakeCamera camera = new FakeCamera(0)) {
            String before = others(camera);
            test.accept(camera);
            check(camera.commands.stream().allMatch(c -> c.startsWith("Get") || c.matches("Log(in|out)|Search|Set" + what.block)), name + ": other commands");
            check(camera.requests.stream().allMatch(r -> !r.substring(0, r.indexOf(" HTTP")).contains("pa:")), name + ": password in an address");
            check(camera.requests.stream().allMatch(r -> !r.contains("w/rd") || r.contains("cmd=Login")), name + ": password outside the login");
            if (!name.startsWith("drift")) {
                check(before.equals(others(camera)), name + ": another setting changed");
            }
        }
    }

    private static String others(FakeCamera camera) {
        return Json.write(camera.settings).replaceAll(what == Setting.SHARPENING ? "\"sharpen\":\\d+" : "\"(exposure|nr3d)\":[^,}]*", "");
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

    /** The other occasion: exposure instead of sharpening. */
    private static void exposure() throws Exception {
        what = Setting.PROFILE;
        String on = "B";
        with("exposure in a game", c -> {
            Switch s = on(c, log());
            expect(s.look(), Switch.Verdict.READ, "A", "Recording is switched on", "first look");
            for (int i = 0; i < 2; i++) {
                Switch.Result r = s.press(on);
                expect(r, Switch.Verdict.DONE, on, "", "changed");
                check(!r.other && r.times.contains("\"shutter\":{") && r.times.contains("\"gain\":{"), "limits: " + r.times);
                check(c.exposure().equals("Anti-Smearing 1") && c.sharpen() == 145, "camera is on " + on);
                expect(s.press("A"), Switch.Verdict.DONE, "A", "Settings as saved", "normal");
                check(c.exposure().equals("Auto 1"), "camera is on Auto");
            }
            check(count(c, "SetIsp") == 4 && c.logins.isEmpty(), "four changes, no login left behind");
        });
        with("another exposure", c -> {
            set(c, "Isp", "exposure", "Manual");
            expect(on(c, log()).press(on), Switch.Verdict.NOT_DONE, "Manual 1", "No test today", "changed");
            check(count(c, "SetIsp") == 0, "nothing sent");
        });
        for (String how : new String[] {"deaf", "lost", "no"}) {
            with("exposure " + how, c -> {
                c.fault = (command, n) -> command.equals("SetIsp") ? how : "";
                expect(on(c, log()).press(on), how.equals("deaf") ? Switch.Verdict.DONE : Switch.Verdict.NOT_DONE, how.equals("deaf") ? on : "A", "", how);
            });
        }
        with("silence in a game", c -> {
            Switch s = on(c, log());
            boolean[] sent = new boolean[1];
            c.fault = (command, n) -> {
                boolean gone = sent[0];
                sent[0] |= command.equals("SetIsp");
                return gone ? "gone" : command.equals("SetIsp") ? "deaf" : "";
            };
            expect(s.press(on), Switch.Verdict.NOT_KNOWN, 0, "A or B", "not known");
            c.fault = (command, n) -> "";
            expect(s.look(), Switch.Verdict.DONE, on, "The last press did work", "known once it answers");
            expect(s.press("A"), Switch.Verdict.DONE, "A", "Settings as saved", "back to normal");
        });
        with("drift in the exposure settings", c -> {
            Switch s = on(c, log());
            s.look();
            c.afterSet = () -> set(c, "Isp", "drc", c.exposure().startsWith("Anti") ? 99 : 150);
            check(s.press(on).other, "the camera moved something along, and it says so");
            expect(s.press("A"), Switch.Verdict.DONE, "A", "Settings as saved", "normal brings everything back");
        });
        with("a picture", c -> {
            Camera camera = new Camera(Route.ANY, "127.0.0.1", c.port(), "admin", FakeCamera.PASSWORD, 400);
            try {
                check(java.util.Arrays.equals(camera.picture(), c.picture), "the picture as sent");
                camera.logout();
                check(c.logins.isEmpty(), "no login left behind");
            } catch (java.io.IOException e) {
                throw new AssertionError(e);
            }
            c.fault = (command, n) -> command.equals("Snap") ? "no" : "";
            try {
                camera.picture();
                throw new AssertionError("something else taken for a picture");
            } catch (java.io.IOException e) {
                camera.logout();
            }
        });
        with("the whole game", c -> {
            Switch s = on(c, log());
            String[] all = {"Auto 1", "Anti-Smearing 1", "Anti-Smearing 0", "Auto 0", "Auto 0", "Anti-Smearing 0", "Anti-Smearing 1", "Auto 1"};
            for (int i = 1; i < 8; i++) {
                String name = "ABDCCDBA".substring(i, i + 1);
                expect(s.press(name), Switch.Verdict.DONE, name, "", "step " + i);
                check(c.exposure().equals(all[i]), "step " + i + ": " + c.exposure());
            }
            check(count(c, "SetIsp") == 6, "six changes");
        });
        with("files", c -> {
            Camera camera = new Camera(Route.ANY, "127.0.0.1", c.port(), "admin", FakeCamera.PASSWORD, 400);
            try {
                var times = camera.newest();
                long ago = java.time.Duration.between(times[1], times[0]).getSeconds();
                check(ago >= 19 && ago <= 21, "the newest file, not the first: " + ago);
                c.newestFileSeconds = 700;
                check(camera.newest()[1] == null, "no file");
            } catch (java.io.IOException e) {
                throw new AssertionError(e);
            }
            camera.logout();
        });
        order();
        what = Setting.SHARPENING;
    }

    /** Plays a game and an outdoor day with a clock of their own. */
    private static void order() {
        check(played(new Plan(Setting.PROFILE, 450_000), 450_000, 18).equals("A B D C C D B A A B D C C D B A A A "), "a game");
        check(played(new Plan(Setting.SHARPENING, 180_000), 180_000, 9).equals("145 128 128 145 145 128 128 145 145 "), "an outdoor day");
        Plan p = new Plan(Setting.PROFILE, 450_000);
        check(!p.running() && !p.over(5_000_000), "does nothing before Start");
        p.start(1_000);
        check(p.wanted(450_999).equals("A") && p.wanted(451_000).equals("B") && p.nextChange(1_000) == 451_000, "the first change at 7:30");
        check(p.nextChange(1_000 + 3 * 450_000) == 1_000 + 5 * 450_000, "C stays for two blocks");
        check(p.wanted(0).equals("A"), "a clock that went back");
        p = new Plan(Setting.PROFILE, 450_000).from(p.saved());
        check(p.running() && p.wanted(1_000 + 2 * 450_000).equals("D"), "goes on after the app was closed");
        check(!p.over(1_000 + 16 * 450_000 - 1) && p.over(1_000 + 16 * 450_000) && p.nextChange(1_000 + 16 * 450_000) == Long.MAX_VALUE, "ends");
        p.leaveOut("B");
        p.leaveOut("C");
        p.leaveOut("C");
        check(played(p, 450_000, 8).equals("A A D C C D A A "), "without B its blocks are A");
        p.stop();
        check(!p.running(), "stopped");
        long min = 60_000;
        Plan g = new Plan(Setting.PROFILE, Plan.blockMs(Setting.PROFILE, 25));
        g.start(1_000);
        check(g.nextChange(1_000) == 1_000 + 375_000, "blocks of 6:15 for halves of 25 minutes");
        check(!g.canStartSecondHalf(1_000 + 10 * min) && g.canStartSecondHalf(1_000 + 25 * min), "no second half after ten minutes");
        long half = 1_000 + 34 * min;
        check(g.call(1_000 + 25 * min - 1) == Plan.Call.NONE && g.call(1_000 + 25 * min) == Plan.Call.HALF_OVER, "a call when the half is over");
        check(g.call(1_000 + 27 * min - 1) == Plan.Call.HALF_OVER && g.call(1_000 + 27 * min) == Plan.Call.TAP_NOW, "and two minutes later");
        check(g.call(1_000 + 28 * min) == Plan.Call.START_ITSELF, "after another minute the app does it");
        Plan alone = new Plan(Setting.PROFILE, 375_000).from(g.saved());
        alone.startSecondHalf(1_000 + 28 * min, false);
        check(alone.call(1_000 + 29 * min) == Plan.Call.NONE && alone.wanted(1_000 + 29 * min).equals("C"), "started by itself, on C");
        alone = new Plan(Setting.PROFILE, 1_000).from(alone.saved());
        check(alone.canStartSecondHalf(1_000 + 30 * min) && !alone.canStartSecondHalf(1_000 + 36 * min), "a late tap still counts, for one block");
        alone.startSecondHalf(1_000 + 30 * min, true);
        check(!alone.canStartSecondHalf(1_000 + 31 * min) && alone.wanted(1_000 + 37 * min).equals("D"), "and moves the clock once");
        g.startSecondHalf(half, true);
        check(g.call(half) == Plan.Call.NONE, "no call after the tap");
        check(!g.canStartSecondHalf(half + 24 * min), "no third half");
        StringBuilder seen = new StringBuilder();
        for (int i = 0; i < 4; i++) {
            seen.append(g.wanted(half + i * 375_000 + 1_000));
        }
        check(new Plan(Setting.SHARPENING, 180_000).from("1;180000;1;").call(60 * min) == Plan.Call.NONE, "no calls outdoors");
        check(seen.toString().equals("CDBA"), "second half: " + seen);
        check(g.wanted(half + 26 * min).equals("A") && g.over(half + 25 * min) && !g.over(half + 24 * min), "ends on A after the second half");
        g = new Plan(Setting.PROFILE, Plan.blockMs(Setting.PROFILE, 30)).from(g.saved());
        check(g.inSecondHalf() && g.wanted(half + 7 * min).equals("D"), "a plan that has begun keeps its times after the app was closed");
        Plan forgotten = new Plan(Setting.PROFILE, 375_000);
        check(played(forgotten, 375_000, 10).equals("A B D C C D B A A B "), "without the second tap it runs on");
        check(!new Plan(Setting.PROFILE, 1).from("rubbish").running() && !new Plan(Setting.PROFILE, 1).from("").running(), "unreadable: not started");
    }

    private static String played(Plan p, long blockMs, int blocks) {
        p.start(1_000);
        StringBuilder seen = new StringBuilder();
        for (int i = 0; i < blocks; i++) {
            seen.append(p.wanted(1_000 + i * blockMs + blockMs / 2)).append(' ');
        }
        return seen.toString();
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
                Switch.Result r = s.press("128");
                expect(r, Switch.Verdict.DONE, 128, "", "changed");
                check(!r.other && r.times.matches("sent .*, answered .*, camera clock \\+[23]\\.\\d s"), "times: " + r.times);
                check(c.sharpen() == 128, "camera is on 128");
                expect(s.press("128"), Switch.Verdict.DONE, 128, "already 128", "changed twice");
                expect(s.press("145"), Switch.Verdict.DONE, 145, "Settings as saved", "normal");
                expect(s.press("145"), Switch.Verdict.DONE, 145, "already 145", "normal twice");
                check(c.sharpen() == 145, "camera is on 145");
            }
            check(count(c, "SetImage") == 6, "a second press sends nothing");
            check(c.logins.isEmpty(), "no login left behind");
        });
        with("reopened", c -> {
            PressLog log = log();
            on(c, log).look();
            on(c, log).press("128");
            expect(on(c, log).press("145"), Switch.Verdict.DONE, 145, "Settings as saved", "normal after the app was closed");
        });
        with("starts at 128", c -> {
            set(c, "Image", "sharpen", 128);
            Switch s = on(c, log());
            expect(s.look(), Switch.Verdict.READ, 128, "", "look");
            expect(s.press("145"), Switch.Verdict.DONE, 145, "", "back without saved settings");
        });
        with("another value", c -> {
            set(c, "Image", "sharpen", 100);
            Switch s = on(c, log());
            expect(s.look(), Switch.Verdict.READ, 100, "No test today", "look");
            expect(s.press("128"), Switch.Verdict.NOT_DONE, 100, "Nothing was changed", "changed");
            expect(s.press("145"), Switch.Verdict.NOT_DONE, 100, "Nothing was changed", "normal");
            check(count(c, "SetImage") == 0, "nothing sent");
        });
        with("not there", c -> {
            Switch s = on(c, log());
            c.fault = (command, n) -> "gone";
            expect(s.look(), Switch.Verdict.NOT_DONE, 0, "Can't reach the camera. Nothing was changed", "look");
            expect(s.press("128"), Switch.Verdict.NOT_DONE, 0, "Can't reach the camera. Nothing was changed", "press");
            check(count(c, "SetImage") == 0, "nothing sent");
            c.fault = (command, n) -> "";
            expect(s.press("128"), Switch.Verdict.DONE, 128, "", "and again when it is back");
        });
        int closed;
        try (ServerSocket gone = new ServerSocket(0)) {
            closed = gone.getLocalPort();
        }
        expect(new Switch(Setting.SHARPENING, new Camera(Route.ANY, "127.0.0.1", closed, "admin", "x", 400), log(), 1_200, 60).press("128"),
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
            Switch s = new Switch(Setting.SHARPENING, new Camera(Route.ANY, "127.0.0.1", c.port(), "admin", "no", 400), log(), 1_200, 60);
            Switch.Result r = s.press("128");
            expect(r, Switch.Verdict.NOT_DONE, 0, "Is the password right?", "wrong password");
            check(!r.mayAskAgain && count(c, "Login") == 1, "one try only, or the camera locks the account");
        });
        with("too many logins", c -> {
            for (int i = 0; i < 5; i++) {
                c.logins.add("other" + i);
            }
            expect(on(c, log()).press("128"), Switch.Verdict.NOT_DONE, 0, "too many logins", "too many logins");
        });
        with("refused", c -> {
            c.fault = (command, n) -> command.equals("SetImage") ? "no" : "";
            expect(on(c, log()).press("128"), Switch.Verdict.NOT_DONE, 145, "refused SetImage (-13). The camera is still on 145", "refused");
            check(c.logins.isEmpty(), "no login left behind");
        });
        with("ignored", c -> {
            c.ignoresSet = true;
            expect(on(c, log()).press("128"), Switch.Verdict.NOT_DONE, 145, "still on 145", "a yes that did nothing");
        });
        for (String how : new String[] {"deaf", "half"}) {
            with(how, c -> {
                c.fault = (command, n) -> command.equals("SetImage") ? how : "";
                Switch.Result r = on(c, log()).press("128");
                expect(r, Switch.Verdict.DONE, 128, "", "done, but the answer got lost: " + how);
                check(r.times.contains("no answer"), "it says so: " + r.times);
                check(count(c, "SetImage") == 1, "sent once");
            });
        }
        with("lost", c -> {
            c.fault = (command, n) -> command.equals("SetImage") ? "lost" : "";
            expect(on(c, log()).press("128"), Switch.Verdict.NOT_DONE, 145, "still on 145. Press again", "never arrived");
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
                Switch.Result r = s.press("128");
                expect(r, Switch.Verdict.NOT_KNOWN, 0, "145 or 128", "not known");
                check(r.mayAskAgain, "keeps asking");
                expect(s.look(), Switch.Verdict.NOT_KNOWN, 0, "145 or 128", "still not known");
                expect(s.press("145"), Switch.Verdict.NOT_KNOWN, 0, "145 or 128", "a press can't make it known either");
                c.fault = (command, n) -> "";
                r = s.look();
                check(r.times.matches("sent .*, no answer, camera clock .*"), "times of the press: " + r.times);
                expect(r, how.equals("deaf") ? Switch.Verdict.DONE : Switch.Verdict.NOT_DONE, how.equals("deaf") ? 128 : 145, "The last press did",
                        "known once it answers");
                expect(s.look(), Switch.Verdict.READ, how.equals("deaf") ? 128 : 145, "", "and settled");
                expect(s.press("145"), Switch.Verdict.DONE, 145, "Settings as saved", "back to normal");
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
            expect(on(c, log()).press("128"), Switch.Verdict.DONE, 128, "", "logs in again");
            check(count(c, "Login") == 2 && c.logins.isEmpty(), "and gives it back");
        });
        with("logout fails", c -> {
            Switch s = on(c, log());
            c.fault = (command, n) -> command.equals("Logout") ? "lost" : "";
            for (int i = 0; i < 8; i++) {
                expect(s.press(i % 2 == 0 ? "128" : "145"), Switch.Verdict.DONE, i % 2 == 0 ? 128 : 145, "", "press " + i);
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
            Switch.Result r = on(c, log()).press("128");
            expect(r, Switch.Verdict.DONE, 128, "", "put back");
            check(!r.other && String.valueOf(((Map<?, ?>) c.settings.get("Image")).get("bright")).equals("118"), "brightness as before");
        });
        with("drift elsewhere", c -> {
            Switch s = on(c, log());
            s.look();
            c.afterSet = () -> set(c, "Enc", "audio", 7);
            Switch.Result r = s.press("128");
            expect(r, Switch.Verdict.DONE, 128, "BUT something else is different. Different: Enc.audio null -> 7", "reported");
            check(r.other, "and marked");
            r = s.press("145");
            expect(r, Switch.Verdict.DONE, 145, "BUT not everything is as saved. Different: Enc.audio", "normal does not claim all is well");
            check(r.other, "and marked again");
        });
        with("recording switched off", c -> {
            set(c, "Rec", "enable", 0);
            expect(on(c, log()).look(), Switch.Verdict.READ, 145, "RECORDING IS SWITCHED OFF", "says so");
            set(c, "Rec", "enable", 1);
        });
        try {
            on(new FakeCamera(0), log()).press("200");
            check(false, "200 accepted");
        } catch (IllegalArgumentException e) {
            passed++;
        }
        exposure();
        PressLog log = log();
        log.add("one");
        log.add("two");
        log.add(PressLog.SETTINGS + "{}");
        check(log.all().contains("Settings {}") && !log.last(9).contains("Settings"), "long lines stay off the screen");
        try (FakeCamera c = new FakeCamera(0)) {
            Switch s = new Switch(Setting.PROFILE, new Camera(Route.ANY, "127.0.0.1", c.port(), "admin", FakeCamera.PASSWORD, 1_000),
                    new PressLog(java.nio.file.Files.createTempDirectory("settings").toFile()), 2_000, 50);
            check(s.settings().isEmpty(), "nothing read yet");
            s.look();
            Map<?, ?> all = (Map<?, ?>) Json.read(s.settings());
            check(all.keySet().equals(java.util.Set.of("Image", "Isp", "Enc", "Rec", "Stitch"))
                    && ((Map<?, ?>) all.get("Stitch")).get("stitchYMove").toString().startsWith("-2"), "every setting for the list: " + all);
            check(s.settings().isEmpty(), "once");
            for (String fault : new String[] {"no", "deaf", "lost", "half"}) {
                c.fault = (command, count) -> command.equals("GetStitch") ? fault : "";
                Switch.Result r = s.press(Setting.PROFILE.normal);
                all = (Map<?, ?>) Json.read(s.settings());
                check(r.verdict == Switch.Verdict.DONE && !all.containsKey("Stitch") && all.containsKey("Isp"), "a press never depends on it: " + fault);
            }
            check(c.commands.stream().noneMatch("SetStitch"::equals), "only read");
        }
        check(log.last(1).matches("(?s)20\\d\\d-\\d\\d-\\d\\d \\d\\d:\\d\\d:\\d\\d\\.\\d{3}  two\n") && log.all().split("\n").length == 3, "the list of presses");
        try (var files = Files.walk(Path.of(args[0]))) {
            for (Path file : files.filter(Files::isRegularFile).toList()) {
                check(!Files.readString(file).contains("w/rd"), "password in " + file);
            }
        }
        System.out.println(passed + " checks passed");
    }
}
