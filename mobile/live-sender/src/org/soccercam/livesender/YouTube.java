package org.soccercam.livesender;

import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.nio.charset.StandardCharsets;
import java.time.OffsetDateTime;
import java.time.ZoneOffset;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Makes an unlisted live broadcast on the signed-in person's YouTube channel, and ends it, with the YouTube Data API. The access
 * token and the stream key are never logged or put into a message.
 *
 * Every request names the camera manager's own Google project (`x-goog-user-project`), so that it uses their own daily
 * allowance and nobody else's. Without that project's id no request is made.
 */
final class YouTube {
    /** The one permission asked for: the same one that Soccer-Cam uses for its uploads. */
    static final String SCOPE = "https://www.googleapis.com/auth/youtube";

    /** Gives a Google access token; `refused` is one that YouTube no longer took, or null. */
    interface Tokens {
        String get(String refused) throws IOException;
    }

    /** What YouTube said no to, by its own word for it. */
    static final class Refused extends IOException {
        private static final long serialVersionUID = 1;
        final String reason;

        Refused(String what, String reason) {
            super(what);
            this.reason = reason;
        }
    }

    /** A broadcast that is ready for the stream. */
    static final class Broadcast {
        final String video;
        /** YouTube's id of the stream, to ask for its address again. */
        final String stream;
        /** Where to send, with the key in it. */
        final String destination;

        Broadcast(String video, String stream, String destination) {
            this.video = video;
            this.stream = stream;
            this.destination = destination;
        }
    }

    /** Under every broadcast made here: one is only made while signed in to Team Tech Tools. It names nobody. */
    static final String DESCRIPTION = "Follow this team on Team Tech Tools: https://www.teamtechtools.com";

    static String watch(String video) {
        return "https://www.youtube.com/watch?v=" + video;
    }

    static final String API = "https://www.googleapis.com/youtube/v3/";

    private final Tokens tokens;
    private final String project;
    private final String base;
    private final Ttt.Ways ways;

    YouTube(Tokens tokens, String project, String base, Ttt.Ways ways) throws IOException {
        if (!allowance(project)) {
            throw new Refused("Your own YouTube allowance is not set up yet.", "noProject");
        }
        this.tokens = tokens;
        this.project = project;
        this.base = base;
        this.ways = ways;
    }

    /** Whether this can be a Google project's id. */
    static boolean allowance(String project) {
        return project != null && project.matches("[a-z0-9][a-z0-9.:-]{3,100}");
    }

    /**
     * An unlisted broadcast, not made for kids, that goes live by itself when pictures arrive and does not end by itself when they
     * stop for a while. Nothing is left behind when a step fails.
     */
    Broadcast create(String title) throws IOException {
        Map<?, ?> broadcast = ask("POST", "liveBroadcasts?part=snippet,status,contentDetails", Map.of(
                "snippet", Map.of("title", title, "description", DESCRIPTION, "scheduledStartTime", OffsetDateTime.now(ZoneOffset.UTC).plusMinutes(1).toString()),
                "status", Map.of("privacyStatus", "unlisted", "selfDeclaredMadeForKids", false),
                "contentDetails", Map.of("enableAutoStart", true, "enableAutoStop", false, "latencyPreference", "low",
                        "monitorStream", Map.of("enableMonitorStream", false))));
        String video = text(broadcast.get("id"));
        try {
            if (!"unlisted".equals(map(broadcast.get("status")).get("privacyStatus"))) {
                throw new IOException("YouTube did not make the broadcast unlisted, so it was removed.");
            }
            Map<?, ?> stream = ask("POST", "liveStreams?part=snippet,cdn,contentDetails", Map.of(
                    "snippet", Map.of("title", title),
                    "cdn", Map.of("ingestionType", "rtmp", "resolution", "variable", "frameRate", "variable"),
                    "contentDetails", Map.of("isReusable", false)));
            String id = text(stream.get("id"));
            ask("POST", "liveBroadcasts/bind?part=id&id=" + video + "&streamId=" + id, null);
            String to = destination(stream);
            if (video.isEmpty() || id.isEmpty() || to.isEmpty()) {
                throw new IOException("YouTube gave no stream address");
            }
            return new Broadcast(video, id, to);
        } catch (IOException e) {
            try {
                ask("DELETE", "liveBroadcasts?id=" + video, null);
            } catch (IOException ignored) {
                // The first fault is the one to tell.
            }
            throw e;
        }
    }

    /** Where to send for a stream made before, with its key. */
    String address(String stream) throws IOException {
        Object items = ask("GET", "liveStreams?part=cdn&id=" + stream, null).get("items");
        String to = items instanceof List && !((List<?>) items).isEmpty() ? destination(map(((List<?>) items).get(0))) : "";
        if (to.isEmpty()) {
            throw new Refused("That stream is no longer on YouTube.", "gone");
        }
        return to;
    }

    private static String destination(Map<?, ?> stream) {
        Map<?, ?> to = map(map(stream.get("cdn")).get("ingestionInfo"));
        String address = text(to.get("rtmpsIngestionAddress"));
        String key = text(to.get("streamName"));
        return address.isEmpty() || key.isEmpty() ? "" : address + "/" + key;
    }

    /**
     * When the broadcast that YouTube is showing now began (ISO-8601, second 0 of its video), empty if YouTube does not say,
     * or null while it is not showing it.
     */
    String startedAt(String video) throws IOException {
        Object items = ask("GET", "liveBroadcasts?part=status,snippet&id=" + video, null).get("items");
        if (!(items instanceof List) || ((List<?>) items).isEmpty()) {
            return null;
        }
        Map<?, ?> broadcast = map(((List<?>) items).get(0));
        return "live".equals(map(broadcast.get("status")).get("lifeCycleStatus"))
                ? text(map(broadcast.get("snippet")).get("actualStartTime")) : null;
    }

    /** Ends a broadcast. One that never went live is removed instead. */
    void end(String video) throws IOException {
        try {
            ask("POST", "liveBroadcasts/transition?broadcastStatus=complete&part=status&id=" + video, null);
        } catch (Refused e) {
            Object items = ask("GET", "liveBroadcasts?part=status&id=" + video, null).get("items");
            if (!(items instanceof List) || ((List<?>) items).isEmpty()) {
                return;
            }
            String stage = text(map(map(((List<?>) items).get(0)).get("status")).get("lifeCycleStatus"));
            if (stage.equals("complete")) {
                return;
            }
            if (!stage.equals("created") && !stage.equals("ready")) {
                throw e;
            }
            ask("DELETE", "liveBroadcasts?id=" + video, null);
        }
    }

    private Map<?, ?> ask(String method, String path, Map<String, ?> body) throws IOException {
        String token = tokens.get(null);
        for (boolean again = false;; again = true) {
            HttpURLConnection to = connect(method, java.net.URI.create(base + path).toURL(), token,
                    body != null || method.equals("POST"));
            try {
                if (body != null || method.equals("POST")) {
                    byte[] bytes = body == null ? new byte[0] : Json.write(body).getBytes(StandardCharsets.UTF_8);
                    try (OutputStream out = to.getOutputStream()) {
                        out.write(bytes);
                    }
                }
                int code = to.getResponseCode();
                if (code == 401 && !again) {
                    token = tokens.get(token);
                    continue;
                }
                InputStream in = code < 400 ? to.getInputStream() : to.getErrorStream();
                String answer = in == null ? "" : new String(in.readAllBytes(), StandardCharsets.UTF_8).trim();
                Map<?, ?> read;
                try {
                    read = answer.isEmpty() ? Map.of() : map(Json.read(answer));
                } catch (IOException e) {
                    read = Map.of();
                }
                if (code >= 300) {
                    throw refused(code, read);
                }
                return read;
            } finally {
                to.disconnect();
            }
        }
    }

    /** Connects by the first way out of the phone that can, before anything is sent. */
    private HttpURLConnection connect(String method, URL url, String token, boolean sends) throws IOException {
        IOException last = null;
        for (int way = 0; way < ways.count(); way++) {
            try {
                HttpURLConnection to = ways.open(way, url);
                to.setConnectTimeout(15_000);
                to.setReadTimeout(20_000);
                to.setInstanceFollowRedirects(false);
                to.setRequestMethod(method);
                to.setRequestProperty("Authorization", "Bearer " + token);
                to.setRequestProperty("x-goog-user-project", project);
                if (sends) {
                    to.setDoOutput(true);
                    to.setRequestProperty("Content-Type", "application/json");
                }
                to.connect();
                return to;
            } catch (IOException e) {
                last = e;
            }
        }
        throw new IOException("YouTube can't be reached. Check the internet.", last);
    }

    private static Refused refused(int code, Map<?, ?> answer) {
        Object errors = map(answer.get("error")).get("errors");
        Map<?, ?> first = errors instanceof List && !((List<?>) errors).isEmpty() ? map(((List<?>) errors).get(0)) : Map.of();
        String reason = text(first.get("reason"));
        String said = reason.equals("liveStreamingNotEnabled")
                ? "This YouTube channel isn't set up for live streaming yet. Switch it on at youtube.com; the first time takes a day."
                : reason.equals("quotaExceeded") ? "Your YouTube allowance for today is used up. Try again tomorrow, or paste a stream key."
                : reason.equals("accessNotConfigured") || reason.equals("userProjectDenied") || reason.equals("forbidden")
                ? "Google refuses your YouTube allowance. Choose the Google account that owns it, with the YouTube API on, or paste a stream key."
                : code == 401 ? "Google no longer accepts the sign-in. Sign out and sign in again."
                : "YouTube said no (" + code + " " + reason + ")";
        return new Refused(said, reason);
    }

    private static Map<?, ?> map(Object value) {
        return value instanceof Map ? (Map<?, ?>) value : new LinkedHashMap<>();
    }

    private static String text(Object value) {
        return value instanceof String ? (String) value : "";
    }
}
