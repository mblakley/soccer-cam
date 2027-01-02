package org.soccercam.livesender;

import java.io.IOException;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * The goals of the game being streamed, as the person counts them on the phone. The video asks for the score by the time of the
 * picture it is about to show, so a goal counts on the video only after viewers have seen it, however long the video is held back.
 */
final class Score {
    /**
     * A change shows on pictures from this long after the tap. A picture's time is when it reached the phone, and a camera
     * takes up to a second to send one; its clock may also run a little apart from the phone's over a game.
     */
    static final long LATER_MS = 2_000;
    /** A name on the video is at most this long. */
    static final int LONGEST = 16;
    static final String US = "Us";
    static final String THEM = "Them";
    /** With nothing to tell the games apart: a score this old is of another game. */
    private static final long OLD_MS = 4 * 60 * 60 * 1000L;
    private static final int MOST = 99;

    /** Whether the score is on the video: from the first goal on, unless the person chose. */
    private enum Show { BY_ITSELF, ON, OFF }

    /** What a new stream is to the score that is there. */
    enum Game { SAME, NEW, ASK }

    /** One team on the video. */
    static final class Side {
        final String name;
        final Kit kit;
        final int goals;

        Side(String name, Kit kit, int goals) {
            this.name = name;
            this.kit = kit;
            this.goals = goals;
        }

        boolean same(Side other) {
            return goals == other.goals && kit == other.kit && name.equals(other.name);
        }
    }

    /** What is on the video at one moment: the home team is on the left, as on television. */
    static final class Board {
        final Side home;
        final Side away;

        Board(Side home, Side away) {
            this.home = home;
            this.away = away;
        }

        boolean same(Board other) {
            return other != null && home.same(other.home) && away.same(other.away);
        }
    }

    /** The score on pictures from this time on. */
    private static final class Step {
        final long fromMs;
        int us;
        int them;

        Step(long fromMs, int us, int them) {
            this.fromMs = fromMs;
            this.us = us;
            this.them = them;
        }

        int of(boolean ours) {
            return ours ? us : them;
        }

        void add(boolean ours, int by) {
            if (ours) {
                us += by;
            } else {
                them += by;
            }
        }
    }

    /** From the start of the game; the first one has no time. */
    private final List<Step> steps = new ArrayList<>(List.of(new Step(Long.MIN_VALUE, 0, 0)));
    /** The newest picture the score was asked for: what comes after it, no viewer has seen. */
    private long seenMs = Long.MIN_VALUE;
    private Show show = Show.BY_ITSELF;
    private String us = US;
    private String them = THEM;
    /** White letters on dark until the person picks the colour of the shirts. */
    private Kit usKit = Kit.WHITE;
    private Kit themKit = Kit.WHITE;
    private boolean atHome = true;
    private String game = "";
    private String stream = "";
    /** When this game's score was last touched, by the phone's calendar. */
    private long touched;
    /** This phone could not put the score on the video; the screen says so. */
    volatile boolean refused;

    private Step last() {
        return steps.get(steps.size() - 1);
    }

    synchronized int goals(boolean ours) {
        return last().of(ours);
    }

    synchronized String name(boolean ours) {
        return ours ? us : them;
    }

    synchronized Kit kit(boolean ours) {
        return ours ? usKit : themKit;
    }

    /** The colour of a team's shirts. Like the sides, it acts at once. */
    synchronized void kit(boolean ours, Kit kit) {
        if (ours) {
            usKit = kit;
        } else {
            themKit = kit;
        }
    }

    /** Whether our team plays at home, and so is on the left. */
    synchronized boolean atHome() {
        return atHome;
    }

    synchronized void atHome(boolean home) {
        atHome = home;
    }

    /** One goal more or, with -1, one less. `nowMs` is on the pictures' clock, `date` the calendar's milliseconds. */
    synchronized void goal(boolean ours, int by, long nowMs, long date) {
        int after = last().of(ours) + by;
        if (after < 0 || after > MOST) {
            return;
        }
        touched = date;
        // A goal taken back before it was on the video never gets there.
        for (int i = steps.size() - 1; by < 0 && i > 0 && steps.get(i).fromMs > seenMs; i--) {
            if (steps.get(i).of(ours) > steps.get(i - 1).of(ours)) {
                for (Step step : steps.subList(i, steps.size())) {
                    step.add(ours, by);
                }
                return;
            }
        }
        Step next = new Step(nowMs + LATER_MS, last().us, last().them);
        next.add(ours, by);
        steps.add(next);
    }

    /** What the picture of this time shows, or null for nothing. */
    synchronized Board board(long pictureMs) {
        seenMs = Math.max(seenMs, pictureMs);
        int at = steps.size() - 1;
        while (at > 0 && steps.get(at).fromMs > pictureMs) {
            at--;
        }
        Step now = steps.get(at);
        if (!shown(now)) {
            return null;
        }
        Side ours = new Side(us, usKit, now.us);
        Side theirs = new Side(them, themKit, now.them);
        return atHome ? new Board(ours, theirs) : new Board(theirs, ours);
    }

    private boolean shown(Step now) {
        return show == Show.ON || show == Show.BY_ITSELF && now.us + now.them > 0;
    }

    /** Whether the score is on the video, or is on its way there. */
    synchronized boolean shown() {
        return shown(last());
    }

    /** The person's own choice, which acts at once. */
    synchronized void show(boolean on) {
        show = on ? Show.ON : Show.OFF;
    }

    /**
     * Whether a stream about to start is of the game this score is of. `nextGame` is the game's id, `nextStream` the
     * broadcast's; null when not known. Without a game to go by only the person knows.
     */
    synchronized Game next(String nextGame, String nextStream, long date) {
        if (nextGame != null && nextGame.equals(game) || nextStream != null && nextStream.equals(stream)) {
            return Game.SAME;
        }
        boolean told = nextGame != null && !game.isEmpty();
        return told || last().us + last().them == 0 || date - touched > OLD_MS ? Game.NEW : Game.ASK;
    }

    /** A stream of the same game, or a new game from 0-0. The names are the teams' full ones, or null. */
    synchronized void begin(boolean same, String nextGame, String nextStream, String usName, String themName, long date) {
        if (!same) {
            steps.clear();
            steps.add(new Step(Long.MIN_VALUE, 0, 0));
            show = Show.BY_ITSELF;
            // Our own shirts stay as they were; the other team is another one.
            themKit = Kit.WHITE;
            atHome = true;
        }
        if (!same || usName != null || themName != null) {
            String[] brief = brief(usName, themName);
            us = brief[0];
            them = brief[1];
        }
        game = nextGame != null ? nextGame : same ? game : "";
        stream = nextStream == null ? "" : nextStream;
        touched = date;
    }

    /** Both names short enough for the video, and never the same one twice. */
    static String[] brief(String usName, String themName) {
        String ours = brief(usName);
        String theirs = brief(themName);
        ours = ours.isEmpty() ? US : ours;
        theirs = theirs.isEmpty() ? THEM : theirs;
        return ours.equalsIgnoreCase(theirs) ? new String[] {US, THEM} : new String[] {ours, theirs};
    }

    /** A long name loses what every club has in its name, then whole words from its end. */
    private static String brief(String name) {
        String plain = name == null ? "" : name.replaceAll("\\([^)]*\\)", " ").replaceAll("\\s+", " ").trim();
        if (plain.length() > LONGEST) {
            String less = plain.replaceAll("(?i)\\b(FC|SC|AFC|CF|Soccer|Football|Club|Academy|Youth|Team|Boys|Girls"
                    + "|[BGU]{0,2}-?(\\d{4}|\\d{2})[BGU]?)(?=\\s|$)", " ").replaceAll("\\s+", " ").trim();
            plain = less.isEmpty() ? plain : less;
        }
        while (plain.length() > LONGEST && plain.contains(" ")) {
            plain = plain.substring(0, plain.lastIndexOf(' '));
        }
        // Nothing left dangling, as in "Rush -".
        plain = plain.replaceAll("[\\s,/&-]+$", "");
        return plain.length() > LONGEST ? plain.substring(0, LONGEST - 1) + "\u2026" : plain;
    }

    /** To be kept on the phone, for when the app is closed during a game. */
    synchronized String text() {
        Map<String, Object> all = new LinkedHashMap<>();
        all.put("game", game);
        all.put("stream", stream);
        all.put("us", us);
        all.put("them", them);
        all.put("goals", last().us + " " + last().them);
        all.put("show", show.name());
        all.put("kits", usKit.name() + " " + themKit.name());
        all.put("atHome", String.valueOf(atHome));
        all.put("touched", String.valueOf(touched));
        return Json.write(all);
    }

    /** Takes back what `text` gave. Anything else leaves it at 0-0. */
    synchronized void restore(String text) {
        try {
            Map<?, ?> all = (Map<?, ?>) Json.read(text);
            String[] goals = ((String) all.get("goals")).split(" ");
            Step step = new Step(Long.MIN_VALUE, Integer.parseInt(goals[0]), Integer.parseInt(goals[1]));
            Show kept = Show.valueOf((String) all.get("show"));
            long when = Long.parseLong((String) all.get("touched"));
            us = String.valueOf(all.get("us"));
            them = String.valueOf(all.get("them"));
            game = String.valueOf(all.get("game"));
            stream = String.valueOf(all.get("stream"));
            show = kept;
            touched = when;
            // Not there in what an earlier version kept.
            if (all.get("kits") instanceof String) {
                String[] kits = ((String) all.get("kits")).split(" ");
                usKit = Kit.valueOf(kits[0]);
                themKit = Kit.valueOf(kits[1]);
                atHome = !"false".equals(all.get("atHome"));
            }
            steps.clear();
            steps.add(step);
        } catch (IOException | RuntimeException e) {
            // Nothing was kept yet.
        }
    }
}
