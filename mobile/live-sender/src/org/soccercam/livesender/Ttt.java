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
 * telling it where a stream can be watched, and whose YouTube allowance the account uses. The YouTube calls themselves are the phone's (`YouTube`). Plain Java, so that
 * it can be checked on a computer. Nothing is logged: the answers hold tokens.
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
        /** The service's own name for the game, or null. */
        String named;

        /** The broadcast's title on YouTube, at most 100 characters and without what YouTube refuses. */
        String streamTitle(java.time.LocalDate today) {
            String what = named;
            if (what == null) {
                what = (teamName == null ? "Soccer-Cam live" : teamName) + ", "
                        + today.format(java.time.format.DateTimeFormatter.ofPattern("MMMM d", java.util.Locale.US));
            }
            String plain = what.replace("<", "").replace(">", "");
            return plain.substring(0, Math.min(plain.length(), 100));
        }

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
        /** The service's id of it, or null. */
        String id;
        /** The account has its password saved. */
        boolean hasPassword;
        String name;
        /** "reolink" or "dahua". */
        String type;
        String serial;
        /** Where it was last, or null. Never shown unless asked for. */
        String address;
    }

    /** How long after its kick-off a game is still taken to be the one being filmed. */
    private static final int GAME_MINUTES = 75;
    /** A game this close to its kick-off is the one being set up for. */
    private static final int SOON_MINUTES = 15;

    static final class Options {
        /** Where the allowance is set up, on the web. */
        String setupUrl;
        /** The id of the camera manager's own Google project, or null while it isn't set up. */
        String project;
        final List<Game> games = new ArrayList<>();
        final List<Camera> cameras = new ArrayList<>();

        /**
         * The game to offer; `now` is the minute of the day. Of today's: the one that has kicked off or is about to, and is not
         * long over, the later of two; else the next one; else the last. Without times, the first. No game today: the first of
         * all, which may be none.
         */
        int likely(String today, int now) {
            int on = -1;
            int next = -1;
            int last = -1;
            int untimed = -1;
            for (int i = 0; i < games.size(); i++) {
                if (!today.equals(games.get(i).date)) {
                    continue;
                }
                int at = minute(games.get(i).time);
                if (at < 0) {
                    untimed = untimed < 0 ? i : untimed;
                    continue;
                }
                if (at <= now + SOON_MINUTES && at + GAME_MINUTES >= now && (on < 0 || at > minute(games.get(on).time))) {
                    on = i;
                }
                if (at > now && (next < 0 || at < minute(games.get(next).time))) {
                    next = i;
                }
                if (last < 0 || at > minute(games.get(last).time)) {
                    last = i;
                }
            }
            return on >= 0 ? on : next >= 0 ? next : last >= 0 ? last : Math.max(untimed, 0);
        }

        /** "10:00" or "1:30 PM" as the minute of the day, or -1. */
        private static int minute(String time) {
            java.util.regex.Matcher at = java.util.regex.Pattern.compile("(?i)^\\s*(\\d{1,2}):(\\d{2})(:\\d{2})?\\s*([ap])?")
                    .matcher(time == null ? "" : time);
            if (!at.find()) {
                return -1;
            }
            int hour = Integer.parseInt(at.group(1));
            if (at.group(4) != null) {
                hour = hour % 12 + (at.group(4).equalsIgnoreCase("p") ? 12 : 0);
            }
            return hour * 60 + Integer.parseInt(at.group(2));
        }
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

    /** What the connect page may call this phone: letters, digits, spaces, - _ and ', at most 40; empty when nothing is left. */
    static String deviceName(String model) {
        String plain = model == null ? "" : model.replaceAll("[^\\p{L}\\p{M}\\p{N} _'-]", " ").replaceAll(" +", " ").trim();
        plain = plain.substring(0, Math.min(plain.length(), 40)).trim();
        return plain.matches(".*[\\p{L}\\p{N}].*") ? plain : "";
    }

    /** `device` is what this phone is called, for the page to show; it may be empty or null. */
    SignIn begin(String redirect, String device) {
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
            String name = deviceName(device);
            if (!name.isEmpty()) {
                one.url += "&device_name=" + URLEncoder.encode(name, "UTF-8");
            }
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
        options.setupUrl = string(got, "setup_url");
        options.project = string(got, "quota_project_id");
        for (Object one : list(got.get("teams"))) {
            Map<?, ?> team = map(one);
            for (Object at : list(team.get("games"))) {
                Map<?, ?> game = map(at);
                Game entry = team(team);
                entry.gameId = string(game, "game_id");
                entry.date = string(game, "date");
                entry.time = string(game, "time");
                entry.opponent = string(game, "opponent");
                entry.named = string(game, "title");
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
            String id = string(from, "camera_id");
            camera.id = id != null && id.matches("[A-Za-z0-9-]+") ? id : null;
            camera.hasPassword = camera.id != null && Boolean.TRUE.equals(from.get("has_password"));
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

    /**
     * Where a stream can be watched, and for which game, once it is live. The same `request` changes that record, so sending it
     * again is safe. No stream address or key is ever part of it. `startedAt` is second 0 of the video, or null.
     */
    void report(String request, String teamId, String gameId, String watchUrl, String startedAt) throws IOException {
        Map<String, Object> body = new LinkedHashMap<>();
        body.put("request_id", request);
        body.put("team_id", teamId);
        body.put("game_id", gameId);
        body.put("watch_url", watchUrl);
        if (startedAt != null && !startedAt.isEmpty()) {
            body.put("started_at", startedAt);
        }
        call("POST", "/api/live-streams", Json.write(body));
    }

    // ------------------------------------------------------------------ camera passwords

    private static String passwordOf(String cameraId) {
        return "/api/live-streams/cameras/" + cameraId + "/password";
    }

    /** The camera's password as saved with the account, or null when there is none. Never to be logged. */
    String cameraPassword(String cameraId) throws IOException {
        try {
            return string(object(call("GET", passwordOf(cameraId), null)), "password");
        } catch (Refused e) {
            if (e.status == 404) {
                return null;
            }
            throw e;
        }
    }

    /** Only for a password the camera has accepted. */
    void saveCameraPassword(String cameraId, String password) throws IOException {
        Map<String, Object> body = new LinkedHashMap<>();
        body.put("password", password);
        call("PUT", passwordOf(cameraId), Json.write(body));
    }

    void removeCameraPassword(String cameraId) throws IOException {
        call("DELETE", passwordOf(cameraId), null);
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
