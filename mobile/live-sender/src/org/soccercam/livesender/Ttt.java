package org.soccercam.livesender;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.net.URLEncoder;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.security.SecureRandom;
import java.util.ArrayList;
import java.util.Base64;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * The few calls this app makes to Team Tech Tools: sign in (the same browser sign-in as Soccer-Cam's), what there is to stream,
 * and making, starting and ending a YouTube stream. Nothing here calls YouTube. Plain Java, so that it can be checked on a
 * computer. Nothing is logged: the answers hold tokens and the stream key.
 */
final class Ttt {
    /** The public service, as in Soccer-Cam. Another one can be set, such as a test site. */
    static final String DEFAULT_BASE = "https://api.teamtechtools.com";
    /** Renew the access token this long before it runs out. */
    private static final long MARGIN_MS = 60_000;
    private static final int CONNECT_MS = 10_000;
    private static final int ANSWER_MS = 30_000;

    /** Where the signed-in session is kept. */
    interface Store {
        String get();

        void put(String session);
    }

    /** The ways out of the phone, tried in turn when one can't connect. */
    interface Ways {
        int count();

        HttpURLConnection open(int way, URL url) throws IOException;
    }

    static final Ways DEFAULT_WAY = new Ways() {
        @Override
        public int count() {
            return 1;
        }

        @Override
        public HttpURLConnection open(int way, URL url) throws IOException {
            return (HttpURLConnection) url.openConnection();
        }
    };

    /** An answer that is not a success. `code` is the service's word for it, or empty. */
    static final class Refused extends IOException {
        final int status;
        final String code;

        Refused(int status, String code, String detail) {
            super(detail);
            this.status = status;
            this.code = code;
        }
    }

    /** There is no session, or the service no longer takes it. */
    static final class SignedOut extends IOException {
        SignedOut() {
            super("Sign in to Team Tech Tools again.");
        }
    }

    /** One sign-in on its way: open `url` in the browser and keep the rest until it comes back. */
    static final class SignIn {
        String url;
        String state;
        String verifier;
    }

    static final class Game {
        String teamId;
        String teamName;
        /** Null: a stream for the team that is not for a game. */
        String gameId;
        /** "2027-01-03", or null. */
        String date;
        String time;
        String opponent;

        /** How the game is listed. */
        String title() {
            if (gameId == null) {
                return teamName == null ? "No team, no game" : teamName + ", no game";
            }
            return (teamName + (opponent == null ? "" : " vs " + opponent) + (date == null ? "" : ", " + date)
                    + (time == null ? "" : " " + time)).trim();
        }
    }

    static final class Camera {
        String name;
        /** "reolink" or "dahua". */
        String type;
        String serial;
        /** Where it was last, or null. Never shown unless asked for. */
        String address;
    }

    static final class Options {
        String connectUrl;
        boolean ready;
        /** One of the service's error codes, or null. */
        String problem;
        String channel;
        final List<Game> games = new ArrayList<>();
        final List<Camera> cameras = new ArrayList<>();

        /** The game to offer: today's, else the first, which may be none. */
        int likely(String today) {
            for (int i = 0; i < games.size(); i++) {
                if (today.equals(games.get(i).date)) {
                    return i;
                }
            }
            return 0;
        }
    }

    static final class Stream {
        String id;
        String title;
        String watchUrl;
        /** Holds the stream key: send to it, never log or store it. */
        String ingestUrl;
    }

    final String base;
    private final Store store;
    private final Ways ways;

    Ttt(String base, Store store, Ways ways) {
        this.base = trim(base);
        this.store = store;
        this.ways = ways;
    }

    private static String trim(String base) {
        String plain = base.trim();
        while (plain.endsWith("/")) {
            plain = plain.substring(0, plain.length() - 1);
        }
        return plain.isEmpty() ? DEFAULT_BASE : plain;
    }

    /** An address the app will send a sign-in to: https, or this very phone (for a test over a cable). */
    static boolean usable(String base) {
        return base.matches("https://[A-Za-z0-9.-]+(:\\d+)?/*") || base.matches("http://127\\.0\\.0\\.1(:\\d+)?/*");
    }

    // ------------------------------------------------------------------ sign-in

    SignIn begin(String redirect) {
        byte[] random = new byte[48];
        SecureRandom maker = new SecureRandom();
        maker.nextBytes(random);
        SignIn one = new SignIn();
        one.verifier = base64(random);
        maker.nextBytes(random);
        one.state = base64(random).substring(0, 32);
        try {
            String challenge = base64(MessageDigest.getInstance("SHA-256").digest(one.verifier.getBytes(StandardCharsets.US_ASCII)));
            one.url = base + "/api/device-auth/start?redirect_uri=" + URLEncoder.encode(redirect, "UTF-8") + "&state=" + one.state
                    + "&code_challenge=" + challenge;
        } catch (NoSuchAlgorithmException | java.io.UnsupportedEncodingException e) {
            throw new IllegalStateException(e);
        }
        return one;
    }

    private static String base64(byte[] bytes) {
        return Base64.getUrlEncoder().withoutPadding().encodeToString(bytes);
    }

    void finish(String code, String verifier, String redirect) throws IOException {
        Map<String, Object> body = new LinkedHashMap<>();
        body.put("code", code);
        body.put("code_verifier", verifier);
        body.put("redirect_uri", redirect);
        Reply reply = send("POST", base + "/api/device-auth/token", null, null, Json.write(body));
        if (reply.status != 200) {
            throw refused(reply);
        }
        Map<?, ?> got = object(reply.body);
        Map<?, ?> sync = map(got.get("sync"));
        save(got, string(sync, "token_url"), string(sync, "api_key"));
    }

    private void save(Map<?, ?> got, String tokenUrl, String apiKey) throws IOException {
        String access = string(got, "access_token");
        String refresh = string(got, "refresh_token");
        if (access == null || refresh == null || tokenUrl == null || apiKey == null || !usable(origin(tokenUrl))) {
            throw new IOException("Sign-in answered with something unexpected");
        }
        Object lasts = got.get("expires_in");
        Map<String, Object> session = new LinkedHashMap<>();
        session.put("base", base);
        session.put("access_token", access);
        session.put("refresh_token", refresh);
        session.put("expires_at", System.currentTimeMillis() + (lasts instanceof Number ? ((Number) lasts).longValue() : 3600) * 1000);
        session.put("token_url", tokenUrl);
        session.put("api_key", apiKey);
        store.put(Json.write(session));
    }

    private static String origin(String url) {
        int path = url.indexOf('/', url.indexOf("//") + 2);
        return path < 0 ? url : url.substring(0, path);
    }

    /** The session kept for this address, or null: a session is never sent to another one. */
    private Map<?, ?> session() {
        try {
            String kept = store.get();
            if (kept.isEmpty()) {
                return null;
            }
            Map<?, ?> session = object(kept);
            return base.equals(session.get("base")) ? session : null;
        } catch (IOException e) {
            return null;
        }
    }

    boolean signedIn() {
        return session() != null;
    }

    synchronized void signOut() {
        store.put("");
    }

    /** The access token, renewed first when it is about to run out or `again` says the service refused `again`. */
    private synchronized String token(String again) throws IOException {
        Map<?, ?> session = session();
        if (session == null) {
            throw new SignedOut();
        }
        String access = string(session, "access_token");
        Object until = session.get("expires_at");
        boolean fresh = until instanceof Number && System.currentTimeMillis() < ((Number) until).longValue() - MARGIN_MS;
        if (fresh && !access.equals(again)) {
            return access;
        }
        String url = string(session, "token_url");
        String key = string(session, "api_key");
        Map<String, Object> body = new LinkedHashMap<>();
        body.put("refresh_token", string(session, "refresh_token"));
        Reply reply = send("POST", url, null, key, Json.write(body));
        if (reply.status == 400 || reply.status == 401 || reply.status == 403) {
            store.put("");
            throw new SignedOut();
        }
        if (reply.status != 200) {
            throw new IOException("Team Tech Tools didn't answer. Try again.");
        }
        save(object(reply.body), url, key);
        return string(session(), "access_token");
    }

    // ------------------------------------------------------------------ calls

    private String call(String method, String path, String body) throws IOException {
        String token = token(null);
        Reply reply = send(method, base + path, token, null, body);
        if (reply.status == 401) {
            token = token(token);
            reply = send(method, base + path, token, null, body);
        }
        if (reply.status == 401) {
            store.put("");
            throw new SignedOut();
        }
        if (reply.status < 200 || reply.status >= 300) {
            throw refused(reply);
        }
        return reply.body;
    }

    private static Refused refused(Reply reply) {
        String code = "";
        String detail = null;
        try {
            Map<?, ?> said = object(reply.body);
            code = string(said, "code") == null ? "" : string(said, "code");
            detail = string(said, "detail");
        } catch (IOException e) {
            // Not the service's own words, such as a gateway's page.
        }
        return new Refused(reply.status, code, detail != null ? detail : "Team Tech Tools answered " + reply.status + ". Try again.");
    }

    Options setup() throws IOException {
        Map<?, ?> got = object(call("GET", "/api/live-streams/setup", null));
        Options options = new Options();
        options.connectUrl = string(got, "connect_url");
        Map<?, ?> youtube = map(got.get("youtube"));
        options.ready = Boolean.TRUE.equals(youtube.get("ready"));
        options.problem = string(youtube, "problem");
        options.channel = string(youtube, "channel_title");
        for (Object one : list(got.get("teams"))) {
            Map<?, ?> team = map(one);
            for (Object at : list(team.get("games"))) {
                Map<?, ?> game = map(at);
                Game entry = team(team);
                entry.gameId = string(game, "game_id");
                entry.date = string(game, "date");
                entry.time = string(game, "time");
                entry.opponent = string(game, "opponent");
                options.games.add(entry);
            }
        }
        // By when they are, then each team without a game, then neither.
        options.games.sort(java.util.Comparator.comparing((Game g) -> g.date == null ? "" : g.date));
        for (Object one : list(got.get("teams"))) {
            options.games.add(team(map(one)));
        }
        options.games.add(new Game());
        for (Object one : list(got.get("cameras"))) {
            Map<?, ?> from = map(one);
            Camera camera = new Camera();
            camera.name = string(from, "name") == null ? "Camera" : string(from, "name");
            camera.type = string(from, "type");
            camera.serial = string(from, "serial");
            camera.address = string(from, "address");
            options.cameras.add(camera);
        }
        return options;
    }

    private static Game team(Map<?, ?> team) {
        Game entry = new Game();
        entry.teamId = string(team, "team_id");
        entry.teamName = string(team, "name");
        return entry;
    }

    /** The same `request` gives the same stream again, so it is kept over a lost connection or a restart. */
    Stream create(String request, String teamId, String gameId, String date) throws IOException {
        Map<String, Object> body = new LinkedHashMap<>();
        body.put("request_id", request);
        body.put("team_id", teamId);
        body.put("game_id", gameId);
        body.put("local_date", date);
        Map<?, ?> got = object(call("POST", "/api/live-streams", Json.write(body)));
        Stream stream = new Stream();
        stream.id = string(got, "id");
        stream.title = string(got, "title");
        stream.watchUrl = string(got, "watch_url");
        stream.ingestUrl = string(got, "ingest_url");
        if (stream.id == null || !stream.id.matches("[A-Za-z0-9-]+") || stream.ingestUrl == null
                || !stream.ingestUrl.matches("(?i)rtmps?://.+")) {
            throw new IOException("Team Tech Tools answered with something unexpected");
        }
        return stream;
    }

    /** True once YouTube shows the stream. */
    boolean live(String id) throws IOException {
        return Boolean.TRUE.equals(object(call("POST", "/api/live-streams/" + id + "/live", "")).get("live"));
    }

    void end(String id) throws IOException {
        call("POST", "/api/live-streams/" + id + "/end", "");
    }

    // ------------------------------------------------------------------ the wire

    private static final class Reply {
        int status;
        String body = "";
    }

    private Reply send(String method, String url, String token, String apiKey, String body) throws IOException {
        HttpURLConnection connection = null;
        IOException last = null;
        for (int way = 0; way < ways.count() && connection == null; way++) {
            try {
                HttpURLConnection one = ways.open(way, java.net.URI.create(url).toURL());
                one.setConnectTimeout(CONNECT_MS);
                one.setReadTimeout(ANSWER_MS);
                one.setInstanceFollowRedirects(false);
                one.setRequestMethod(method);
                one.setRequestProperty("Accept", "application/json");
                if (token != null) {
                    one.setRequestProperty("Authorization", "Bearer " + token);
                }
                if (apiKey != null) {
                    one.setRequestProperty("apikey", apiKey);
                }
                if (body != null) {
                    one.setDoOutput(true);
                    one.setRequestProperty("Content-Type", "application/json");
                }
                // Nothing has been sent yet: another way can still be tried.
                one.connect();
                connection = one;
            } catch (IOException e) {
                last = e;
            }
        }
        if (connection == null) {
            throw new IOException("Team Tech Tools can't be reached. Check the internet.", last);
        }
        try {
            if (body != null) {
                try (OutputStream out = connection.getOutputStream()) {
                    out.write(body.getBytes(StandardCharsets.UTF_8));
                }
            }
            Reply reply = new Reply();
            reply.status = connection.getResponseCode();
            InputStream in = reply.status < 400 ? connection.getInputStream() : connection.getErrorStream();
            if (in != null) {
                try (InputStream from = in) {
                    ByteArrayOutputStream all = new ByteArrayOutputStream();
                    byte[] some = new byte[4096];
                    for (int n = from.read(some); n >= 0 && all.size() < 1_000_000; n = from.read(some)) {
                        all.write(some, 0, n);
                    }
                    reply.body = new String(all.toByteArray(), StandardCharsets.UTF_8);
                }
            }
            return reply;
        } catch (IOException e) {
            throw new IOException("The connection to Team Tech Tools was lost. Try again.", e);
        }
    }

    // ------------------------------------------------------------------ reading answers

    private static Map<?, ?> object(String text) throws IOException {
        Object value = Json.read(text);
        if (!(value instanceof Map)) {
            throw new IOException("Unexpected answer");
        }
        return (Map<?, ?>) value;
    }

    private static Map<?, ?> map(Object value) {
        return value instanceof Map ? (Map<?, ?>) value : new LinkedHashMap<>();
    }

    private static List<?> list(Object value) {
        return value instanceof List ? (List<?>) value : new ArrayList<>();
    }

    private static String string(Map<?, ?> map, String key) {
        Object value = map == null ? null : map.get(key);
        return value instanceof String ? (String) value : null;
    }
}
