package org.soccercam.livesender;

import java.io.IOException;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * The goals, the game's clock and the cards of the game being streamed, as the person enters them on the phone. The video asks for the score by the time of the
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

    /** Whether the score is on the video: from the kick-off, the first goal or card on, unless the person chose. */
    private enum Show { BY_ITSELF, ON, OFF }

    /** What a new stream is to the score that is there. */
    enum Game { SAME, NEW, ASK }

    /** What the clock's button does next, in this order. */
    enum Clock { KICK_OFF, HALF_TIME, SECOND_HALF, FULL_TIME, OVER }

    /** The clock's button held, or a card given. */
    static final class Event {
        /** By the phone's calendar, which goes on while the phone sleeps or restarts. */
        final long date;
        /** What the clock's button did, or null for a card. */
        final Clock clock;
        final boolean ours;
        final boolean red;
        /** The card's minute as the video shows it, or empty when the clock had not been started. */
        final String minute;

        private Event(long date, Clock clock, boolean ours, boolean red, String minute) {
            this.date = date;
            this.clock = clock;
            this.ours = ours;
            this.red = red;
            this.minute = minute;
        }
    }

    /** One team on the video. */
    static final class Side {
        final String name;
        final Kit kit;
        final int goals;
        final List<Event> cards;

        Side(String name, Kit kit, int goals, List<Event> cards) {
            this.name = name;
            this.kit = kit;
            this.goals = goals;
            this.cards = cards;
        }

        boolean same(Side other) {
            return goals == other.goals && kit == other.kit && name.equals(other.name) && cards.equals(other.cards);
        }
    }

    /** What is on the video at one moment: the home team is on the left, as on television. */
    static final class Board {
        final Side home;
        final Side away;
        /** "34'", "HT", "FT", or empty before the kick-off. */
        final String minute;

        Board(Side home, Side away, String minute) {
            this.home = home;
            this.away = away;
            this.minute = minute;
        }

        boolean same(Board other) {
            return other != null && minute.equals(other.minute) && home.same(other.home) && away.same(other.away);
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
    /** The clock's button and the cards, in the order they came. */
    private final List<Event> events = new ArrayList<>();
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

    /** What the clock's button does next. */
    synchronized Clock clock() {
        return Clock.values()[pressed(Long.MAX_VALUE).size()];
    }

    /** The clock's button: kick-off, half-time, second half, full time. */
    synchronized void clock(long date) {
        Clock next = clock();
        if (next != Clock.OVER) {
            events.add(new Event(date, next, false, false, ""));
            touched = date;
        }
    }

    synchronized void card(boolean ours, boolean red, long date) {
        events.add(new Event(date, null, ours, red, playing(date)));
        touched = date;
    }

    /** What `takeBack` would undo, or null. */
    synchronized Event newest() {
        return events.isEmpty() ? null : events.get(events.size() - 1);
    }

    /** Undoes the newest card or press of the clock's button, at once. */
    synchronized void takeBack(long date) {
        if (!events.isEmpty()) {
            events.remove(events.size() - 1);
            touched = date;
        }
    }

    /** When the clock's button was held, up to this date. */
    private List<Long> pressed(long date) {
        List<Long> all = new ArrayList<>();
        for (Event event : events) {
            if (event.clock != null && event.date <= date) {
                all.add(event.date);
            }
        }
        return all;
    }

    /** What the clock shows at this date: "34'", "HT", "FT", or empty before the kick-off. */
    synchronized String minute(long date) {
        int past = pressed(date).size();
        return past == 2 ? "HT" : past > 3 ? "FT" : playing(date);
    }

    /** The minute of play, as it is counted: the first one is 1. During a break it is the last one before it. */
    private String playing(long date) {
        List<Long> at = pressed(date);
        if (at.isEmpty()) {
            return "";
        }
        int minute = at.size() == 1 ? whole(at.get(0), date) + 1 : half(at);
        if (at.size() > 2) {
            minute += whole(at.get(2), at.size() > 3 ? at.get(3) : date) + 1;
        }
        return Math.max(1, minute) + "'";
    }

    /**
     * How long a half is. Nobody is asked: halves are 25, 30, 35, 40 or 45 minutes, so the first one's own time to the nearest five,
     * without what was added. The second half starts from there, as on television.
     */
    private static int half(List<Long> at) {
        return (int) Math.round(Math.max(0, at.get(1) - at.get(0)) / 300_000.0) * 5;
    }

    private static int whole(long from, long to) {
        return (int) (Math.max(0, to - from) / 60_000);
    }

    /** How far the calendar is ahead of the pictures' clock. */
    static long ahead() {
        return System.currentTimeMillis() - System.nanoTime() / 1_000_000;
    }

    private List<Event> cards(boolean ours, long date) {
        List<Event> all = new ArrayList<>();
        for (Event event : events) {
            if (event.clock == null && event.ours == ours && event.date <= date) {
                all.add(event);
            }
        }
        return all;
    }

    /** What the picture of this time shows, or null for nothing. `aheadMs` is how far the calendar is ahead of the pictures' clock. */
    synchronized Board board(long pictureMs, long aheadMs) {
        seenMs = Math.max(seenMs, pictureMs);
        int at = steps.size() - 1;
        while (at > 0 && steps.get(at).fromMs > pictureMs) {
            at--;
        }
        Step now = steps.get(at);
        long date = pictureMs + aheadMs - LATER_MS;
        if (!shown(now, date)) {
            return null;
        }
        Side ours = new Side(us, usKit, now.us, cards(true, date));
        Side theirs = new Side(them, themKit, now.them, cards(false, date));
        return atHome ? new Board(ours, theirs, minute(date)) : new Board(theirs, ours, minute(date));
    }

    private boolean shown(Step now, long date) {
        return show == Show.ON || show == Show.BY_ITSELF && (now.us + now.them > 0 || !events.isEmpty() && events.get(0).date <= date);
    }

    /** Whether the score is on the video, or is on its way there. */
    synchronized boolean shown() {
        return shown(last(), Long.MAX_VALUE);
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
        return told || last().us + last().them == 0 && events.isEmpty() || date - touched > OLD_MS ? Game.NEW : Game.ASK;
    }

    /** A stream of the same game, or a new game from 0-0. The names are the teams' full ones, or null. */
    synchronized void begin(boolean same, String nextGame, String nextStream, String usName, String themName, long date) {
        if (!same) {
            steps.clear();
            steps.add(new Step(Long.MIN_VALUE, 0, 0));
            events.clear();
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
        all.put("events", String.join(" ", events.stream().map(e -> e.date + "," + (e.clock != null ? "clock"
                : (e.ours ? "us," : "them,") + (e.red ? "red," : "yellow,") + e.minute)).toArray(String[]::new)));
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
            List<Event> came = new ArrayList<>();
            // Not there in what an earlier version kept.
            String list = all.get("events") instanceof String ? (String) all.get("events") : "";
            for (String one : list.isEmpty() ? new String[0] : list.split(" ")) {
                String[] part = one.split(",", -1);
                boolean clock = part[1].equals("clock");
                long presses = came.stream().filter(e -> e.clock != null).count();
                came.add(new Event(Long.parseLong(part[0]), clock ? Clock.values()[(int) presses] : null, !clock && part[1].equals("us"),
                        !clock && part[2].equals("red"), clock ? "" : part[3]));
            }
            events.clear();
            events.addAll(came);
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
