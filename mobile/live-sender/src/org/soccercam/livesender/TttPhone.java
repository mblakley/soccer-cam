package org.soccercam.livesender;

import android.content.Context;
import android.content.SharedPreferences;
import android.net.Network;
import java.io.IOException;
import java.net.HttpURLConnection;
import java.net.URL;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/**
 * What the phone keeps and does for Team Tech Tools: the session (encrypted, see `Vault`), the service's address, and the
 * YouTube stream in hand, which the phone makes itself. The stream's address with its key is held in memory only and asked
 * for again after a restart.
 */
final class TttPhone {
    private static final String SESSION = "ttt";
    /** One call at a time, off the screen's thread. */
    static final ExecutorService WORK = Executors.newSingleThreadExecutor();

    /** The stream in hand, as far as it is written down. */
    static final class Chosen {
        /** The phone's own number for the stream, which Team Tech Tools knows it by. */
        String request = "";
        String teamId;
        String gameId;
        /** The broadcast's id at YouTube, which is its video's. */
        String id = "";
        String stream = "";
        /** Whose allowance it was made with, and is ended with. */
        String project = "";
        String title = "";
        /** The teams' names, for the score; null when not known. */
        String teamName;
        String opponent;
        String watchUrl = "";
        /** Pictures have gone out on it, so stopping the stream ends it. */
        boolean wentLive;
        /** The day it was made. */
        String day = "";
    }

    interface Call<T> {
        T with(Ttt ttt) throws IOException;
    }

    /** With the key: never written down, never logged. */
    private static volatile String ingest;
    private static volatile String ingestOf;
    /** The session as last read or written: the screen asks every second, and each reading decrypts it. */
    private static volatile String session;

    /** Camera passwords fetched or saved in this run of the app: in memory only. */
    private static final Map<String, String> PASSWORDS = new java.util.concurrent.ConcurrentHashMap<>();

    private TttPhone() {}

    /** The camera's saved password if this run has it, or null. */
    static String knownPassword(String cameraId) {
        return PASSWORDS.get(cameraId);
    }

    /** The camera's password as saved with the account, or null. On the work thread. */
    static String cameraPassword(Context context, String cameraId) throws IOException {
        String known = PASSWORDS.get(cameraId);
        if (known == null) {
            known = call(context, ttt -> ttt.cameraPassword(cameraId));
            if (known != null) {
                PASSWORDS.put(cameraId, known);
            }
        }
        return known;
    }

    static void saveCameraPassword(Context context, String cameraId, String password) throws IOException {
        call(context, ttt -> {
            ttt.saveCameraPassword(cameraId, password);
            return null;
        });
        PASSWORDS.put(cameraId, password);
    }

    static void removeCameraPassword(Context context, String cameraId) throws IOException {
        call(context, ttt -> {
            ttt.removeCameraPassword(cameraId);
            return null;
        });
        PASSWORDS.remove(cameraId);
    }

    /** A saved password the camera did not take: the next try asks for it. */
    static void forgetPassword(String cameraId) {
        PASSWORDS.remove(cameraId);
    }

    private static SharedPreferences prefs(Context context) {
        return context.getSharedPreferences("ttt", Context.MODE_PRIVATE);
    }

    static String base(Context context) {
        return prefs(context).getString("base", Ttt.DEFAULT_BASE);
    }

    /** Another service, such as a test site; empty for the usual one. The session of the other one is not used there. */
    static void setBase(Context context, String base) {
        if (base.equals(base(context)) || base.isEmpty() && !prefs(context).contains("base")) {
            return;
        }
        if (base.isEmpty()) {
            prefs(context).edit().remove("base").apply();
        } else if (Ttt.usable(base)) {
            prefs(context).edit().putString("base", base).apply();
        } else {
            return;
        }
        forget(context);
    }

    private static Ttt.Store store(Context context) {
        Vault vault = new Vault(context);
        return new Ttt.Store() {
            @Override
            public String get() {
                String now = session;
                if (now == null) {
                    now = vault.get(SESSION);
                    session = now;
                }
                return now;
            }

            @Override
            public void put(String next) {
                vault.put(SESSION, next);
                session = next;
            }
        };
    }

    static boolean signedIn(Context context) {
        return new Ttt(base(context), store(context), Ttt.DEFAULT_WAY).signedIn();
    }

    /**
     * Makes a call, over the network the phone prefers, or over mobile data when that can't connect: at a field the camera's
     * Wi-Fi has no internet.
     */
    static <T> T call(Context context, Call<T> call) throws IOException {
        Context app = context.getApplicationContext();
        try (Routes ways = new Routes(app)) {
            return call.with(new Ttt(base(app), store(app), ways));
        }
    }

    private static final class Routes implements Ttt.Ways, AutoCloseable {
        private final Context app;
        private PhoneRoute mobile;

        Routes(Context app) {
            this.app = app;
        }

        @Override
        public int count() {
            return 2;
        }

        @Override
        public HttpURLConnection open(int way, URL url) throws IOException {
            if (way == 0) {
                return (HttpURLConnection) url.openConnection();
            }
            if (mobile == null) {
                mobile = new PhoneRoute(app, true);
            }
            Network network = mobile.network();
            return (HttpURLConnection) network.openConnection(url);
        }

        @Override
        public void close() {
            if (mobile != null) {
                mobile.close();
            }
        }
    }

    interface Job<T> {
        T with(YouTube youtube) throws IOException;
    }

    /** Calls YouTube with the person's permission and their own project; without a project id nothing is sent. */
    private static <T> T youtube(Context context, String project, Job<T> job) throws IOException {
        Context app = context.getApplicationContext();
        try (Routes ways = new Routes(app)) {
            return job.with(new YouTube(GoogleAccess.tokens(app), project, YouTube.API, ways));
        }
    }

    static synchronized Chosen chosen(Context context) {
        SharedPreferences saved = prefs(context);
        String id = saved.getString("id", "");
        if (id.isEmpty()) {
            return null;
        }
        Chosen chosen = new Chosen();
        chosen.teamId = saved.getString("team", null);
        chosen.gameId = saved.getString("game", null);
        chosen.id = id;
        chosen.request = saved.getString("request", "");
        chosen.stream = saved.getString("stream", "");
        chosen.project = saved.getString("project", "");
        chosen.title = saved.getString("title", "");
        chosen.teamName = saved.getString("teamName", null);
        chosen.opponent = saved.getString("opponent", null);
        chosen.watchUrl = saved.getString("watch", "");
        chosen.wentLive = saved.getBoolean("live", false);
        chosen.day = saved.getString("day", "");
        return chosen;
    }

    private static synchronized void keep(Context context, Chosen chosen) {
        prefs(context).edit().putString("request", chosen.request).putString("team", chosen.teamId).putString("stream", chosen.stream)
                .putString("project", chosen.project)
                .putString("game", chosen.gameId).putString("id", chosen.id).putString("title", chosen.title)
                .putString("teamName", chosen.teamName).putString("opponent", chosen.opponent)
                .putString("watch", chosen.watchUrl).putBoolean("live", chosen.wentLive).putString("day", chosen.day).apply();
    }

    static synchronized void drop(Context context) {
        prefs(context).edit().remove("request").remove("stream").remove("project").remove("team").remove("game").remove("id").remove("title")
                .remove("teamName").remove("opponent").remove("watch").remove("live").remove("day").apply();
        ingest = null;
        ingestOf = null;
    }

    /** Signed out, or another service: what was in hand belongs to neither. */
    static void forget(Context context) {
        drop(context);
        PASSWORDS.clear();
        // What is still to be ended at YouTube needs no Team Tech Tools, and stays.
        prefs(context).edit().remove("reports").apply();
        store(context).put("");
    }

    /** The stream's address with its key, if this run of the app has it. */
    static String ingest(Chosen chosen) {
        return chosen != null && chosen.id.equals(ingestOf) ? ingest : null;
    }

    /** Makes the stream for a team and game, on the camera manager's own channel and allowance. On the work thread. */
    static void make(Context context, String project, Ttt.Game game) throws IOException {
        String title = game.streamTitle(java.time.LocalDate.now());
        YouTube.Broadcast made = youtube(context, project, youtube -> youtube.create(title));
        Chosen chosen = new Chosen();
        chosen.request = java.util.UUID.randomUUID().toString();
        chosen.teamId = game.teamId;
        chosen.gameId = game.gameId;
        chosen.id = made.video;
        chosen.stream = made.stream;
        chosen.project = project;
        chosen.title = title;
        chosen.teamName = game.teamName;
        chosen.opponent = game.opponent;
        chosen.watchUrl = YouTube.watch(made.video);
        chosen.day = java.time.LocalDate.now().toString();
        keep(context, chosen);
        ingest = made.destination;
        ingestOf = made.video;
    }

    /** Gets the address of the stream in hand again, as after a restart. On the work thread. */
    static void fetch(Context context) throws IOException {
        Chosen chosen = chosen(context);
        if (chosen == null) {
            return;
        }
        String to = youtube(context, chosen.project, youtube -> youtube.address(chosen.stream));
        ingest = to;
        ingestOf = chosen.id;
    }

    static synchronized void wentLive(Context context, String id) {
        Chosen chosen = chosen(context);
        if (chosen != null && chosen.id.equals(id) && !chosen.wentLive) {
            chosen.wentLive = true;
            keep(context, chosen);
            if (chosen.gameId != null) {
                Set<String> streamed = set(context, "streamed");
                streamed.add(chosen.gameId);
                prefs(context).edit().putStringSet("streamed", streamed).apply();
            }
        }
    }

    /** Whether pictures have gone out for this game from this phone. */
    static boolean streamed(Context context, String gameId) {
        return gameId != null && set(context, "streamed").contains(gameId);
    }

    /** A stream of an earlier day that never went live is over: its title and game are not today's. */
    static void expire(Context context) {
        Chosen chosen = chosen(context);
        if (chosen != null && !chosen.wentLive && !chosen.day.equals(java.time.LocalDate.now().toString())) {
            end(context);
        }
    }

    /** The stream in hand is over. It is ended at YouTube now, or when that can next be reached. */
    static void end(Context context) {
        Chosen chosen = chosen(context);
        drop(context);
        if (chosen != null && !chosen.id.isEmpty()) {
            synchronized (TttPhone.class) {
                Set<String> ends = set(context, "ends");
                ends.add(chosen.id + " " + chosen.project);
                prefs(context).edit().putStringSet("ends", ends).apply();
            }
        }
        sendPending(context);
    }

    /** Whether YouTube shows the stream in hand; if so, Team Tech Tools is told where. On the work thread. */
    static boolean tellWhenLive(Context context, String id) throws IOException {
        Chosen chosen = chosen(context);
        if (chosen == null || !chosen.id.equals(id)) {
            return true;
        }
        String startedAt = youtube(context, chosen.project, youtube -> youtube.startedAt(id));
        if (startedAt == null) {
            return false;
        }
        report(context, chosen.request, chosen.teamId, chosen.gameId, chosen.watchUrl, startedAt);
        return true;
    }

    /** Tells Team Tech Tools about a stream, now or when it can next be reached. */
    static synchronized void report(Context context, String request, String teamId, String gameId, String watch,
            String startedAt) {
        Map<String, Object> one = new LinkedHashMap<>();
        one.put("request", request);
        one.put("team", teamId);
        one.put("game", gameId);
        one.put("watch", watch);
        one.put("started", startedAt);
        Set<String> reports = set(context, "reports");
        reports.removeIf(other -> other.contains(request));
        reports.add(Json.write(one));
        prefs(context).edit().putStringSet("reports", reports).apply();
        sendPending(context);
    }

    private static Set<String> set(Context context, String name) {
        return new LinkedHashSet<>(prefs(context).getStringSet(name, new LinkedHashSet<>()));
    }

    private static synchronized void done(Context context, String name, String one) {
        Set<String> left = set(context, name);
        left.remove(one);
        prefs(context).edit().putStringSet(name, left).apply();
    }

    /** Ends at YouTube and reports to Team Tech Tools that could not be done at once. */
    static void sendPending(Context context) {
        Context app = context.getApplicationContext();
        WORK.execute(() -> {
            for (String one : set(app, "ends")) {
                String[] part = one.split(" ", 2);
                try {
                    youtube(app, part.length < 2 ? "" : part[1], youtube -> {
                        youtube.end(part[0]);
                        return null;
                    });
                } catch (YouTube.Refused e) {
                    // Gone, or not ours to end: asking again changes nothing. A used-up allowance is tried again.
                    if (e.reason.equals("quotaExceeded")) {
                        continue;
                    }
                } catch (IOException | RuntimeException e) {
                    continue;
                }
                done(app, "ends", one);
            }
            if (!signedIn(app)) {
                return;
            }
            for (String one : set(app, "reports")) {
                try {
                    Map<?, ?> kept = (Map<?, ?>) Json.read(one);
                    call(app, ttt -> {
                        ttt.report((String) kept.get("request"), (String) kept.get("team"), (String) kept.get("game"),
                                (String) kept.get("watch"), (String) kept.get("started"));
                        return null;
                    });
                } catch (Ttt.Refused e) {
                    // A value it does not take, or not for this account: asking again changes nothing.
                    if (e.status == 429 || e.status >= 500) {
                        continue;
                    }
                } catch (IOException | RuntimeException e) {
                    continue;
                }
                done(app, "reports", one);
            }
        });
    }

    /** For the screen: what a call's failure says. */
    static String why(Exception e) {
        return Setup.plain(String.valueOf(e.getMessage()));
    }
}
