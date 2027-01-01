package org.soccercam.livesender;

import android.content.Context;
import android.content.SharedPreferences;
import android.net.Network;
import java.io.IOException;
import java.net.HttpURLConnection;
import java.net.URL;
import java.util.LinkedHashSet;
import java.util.Set;
import java.util.UUID;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/**
 * What the phone keeps and does for Team Tech Tools: the session (encrypted, see `Vault`), the service's address, and the
 * YouTube stream in hand. The stream's address with its key is held in memory only and asked for again after a restart.
 */
final class TttPhone {
    private static final String SESSION = "ttt";
    /** One call at a time, off the screen's thread. */
    static final ExecutorService WORK = Executors.newSingleThreadExecutor();

    /** The stream in hand, as far as it is written down. */
    static final class Chosen {
        String request = "";
        String teamId;
        String gameId;
        /** Empty until the service has made the stream. */
        String id = "";
        String title = "";
        String watchUrl = "";
        /** Pictures have gone out on it, so stopping the stream ends it. */
        boolean wentLive;
    }

    interface Call<T> {
        T with(Ttt ttt) throws IOException;
    }

    /** With the key: never written down, never logged. */
    private static volatile String ingest;
    private static volatile String ingestOf;
    /** The session as last read or written: the screen asks every second, and each reading decrypts it. */
    private static volatile String session;

    private TttPhone() {}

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
        PhoneRoute[] mobile = new PhoneRoute[1];
        Ttt.Ways ways = new Ttt.Ways() {
            @Override
            public int count() {
                return 2;
            }

            @Override
            public HttpURLConnection open(int way, URL url) throws IOException {
                if (way == 0) {
                    return (HttpURLConnection) url.openConnection();
                }
                mobile[0] = new PhoneRoute(app, true);
                Network network = mobile[0].network();
                return (HttpURLConnection) network.openConnection(url);
            }
        };
        try {
            return call.with(new Ttt(base(app), store(app), ways));
        } finally {
            if (mobile[0] != null) {
                mobile[0].close();
            }
        }
    }

    static synchronized Chosen chosen(Context context) {
        SharedPreferences saved = prefs(context);
        String request = saved.getString("request", "");
        if (request.isEmpty()) {
            return null;
        }
        Chosen chosen = new Chosen();
        chosen.request = request;
        chosen.teamId = saved.getString("team", null);
        chosen.gameId = saved.getString("game", null);
        chosen.id = saved.getString("id", "");
        chosen.title = saved.getString("title", "");
        chosen.watchUrl = saved.getString("watch", "");
        chosen.wentLive = saved.getBoolean("live", false);
        return chosen;
    }

    private static synchronized void keep(Context context, Chosen chosen) {
        prefs(context).edit().putString("request", chosen.request).putString("team", chosen.teamId)
                .putString("game", chosen.gameId).putString("id", chosen.id).putString("title", chosen.title)
                .putString("watch", chosen.watchUrl).putBoolean("live", chosen.wentLive).apply();
    }

    static synchronized void drop(Context context) {
        prefs(context).edit().remove("request").remove("team").remove("game").remove("id").remove("title")
                .remove("watch").remove("live").apply();
        ingest = null;
        ingestOf = null;
    }

    /** Signed out, or another service: what was in hand belongs to neither. */
    static void forget(Context context) {
        drop(context);
        prefs(context).edit().remove("ends").apply();
        store(context).put("");
    }

    /** The stream's address with its key, if this run of the app has it. */
    static String ingest(Chosen chosen) {
        return chosen != null && chosen.request.equals(ingestOf) ? ingest : null;
    }

    /**
     * Makes the stream for a team and game, or gets the one in hand again with its address. The request's number is written down
     * first, so that a lost answer does not make a second stream. On the work thread.
     */
    static void make(Context context, String teamId, String gameId) throws IOException {
        Chosen chosen = chosen(context);
        if (chosen == null || chosen.id.isEmpty() && !(same(chosen.teamId, teamId) && same(chosen.gameId, gameId))) {
            chosen = new Chosen();
            chosen.request = UUID.randomUUID().toString();
            chosen.teamId = teamId;
            chosen.gameId = gameId;
            keep(context, chosen);
        }
        Chosen asked = chosen;
        Ttt.Stream stream;
        try {
            stream = call(context, ttt -> ttt.create(asked.request, asked.teamId, asked.gameId,
                    java.time.LocalDate.now().toString()));
        } catch (Ttt.Refused e) {
            if (e.code.equals("stream_ended")) {
                drop(context);
            }
            throw e;
        }
        asked.id = stream.id;
        asked.title = stream.title == null ? "YouTube stream" : stream.title;
        asked.watchUrl = stream.watchUrl == null ? "" : stream.watchUrl;
        keep(context, asked);
        ingest = stream.ingestUrl;
        ingestOf = asked.request;
    }

    private static boolean same(String a, String b) {
        return a == null ? b == null : a.equals(b);
    }

    static synchronized void wentLive(Context context, String id) {
        Chosen chosen = chosen(context);
        if (chosen != null && chosen.id.equals(id) && !chosen.wentLive) {
            chosen.wentLive = true;
            keep(context, chosen);
        }
    }

    /** The stream in hand is over. It is told to the service now, or when it can next be reached. */
    static void end(Context context) {
        Chosen chosen = chosen(context);
        drop(context);
        if (chosen != null && !chosen.id.isEmpty()) {
            synchronized (TttPhone.class) {
                Set<String> ends = ends(context);
                ends.add(chosen.id);
                prefs(context).edit().putStringSet("ends", ends).apply();
            }
        }
        sendEnds(context);
    }

    private static Set<String> ends(Context context) {
        return new LinkedHashSet<>(prefs(context).getStringSet("ends", new LinkedHashSet<>()));
    }

    static void sendEnds(Context context) {
        Context app = context.getApplicationContext();
        WORK.execute(() -> {
            for (String id : ends(app)) {
                try {
                    call(app, ttt -> {
                        ttt.end(id);
                        return null;
                    });
                } catch (Ttt.Refused e) {
                    // No such stream, or it can't be ended: asking again changes nothing.
                    if (e.status != 404 && e.status != 409 && e.status != 422) {
                        continue;
                    }
                } catch (IOException | RuntimeException e) {
                    continue;
                }
                synchronized (TttPhone.class) {
                    Set<String> left = ends(app);
                    left.remove(id);
                    prefs(app).edit().putStringSet("ends", left).apply();
                }
            }
        });
    }

    /** For the screen: what a call's failure says. */
    static String why(Exception e) {
        return Setup.plain(String.valueOf(e.getMessage()));
    }
}
