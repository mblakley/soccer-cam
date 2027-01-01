package org.soccercam.livesender;

import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.HttpURLConnection;
import java.nio.charset.StandardCharsets;
import java.time.OffsetDateTime;
import java.time.ZoneOffset;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Makes an unlisted live broadcast on the signed-in person's YouTube channel, and ends it, with the YouTube Data API. The access
 * token and the stream key are never logged or put into a message.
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
        /** Where to send, with the key in it. */
        final String destination;

        Broadcast(String video, String destination) {
            this.video = video;
            this.destination = destination;
        }
    }

    static String watch(String video) {
        return "https://www.youtube.com/watch?v=" + video;
    }

    private final Tokens tokens;
    private final String base;

    YouTube(Tokens tokens) {
        this(tokens, "https://www.googleapis.com/youtube/v3/");
    }

    YouTube(Tokens tokens, String base) {
        this.tokens = tokens;
        this.base = base;
    }

    /**
     * An unlisted broadcast, not made for kids, that goes live by itself when pictures arrive and does not end by itself when they
     * stop for a while. Nothing is left behind when a step fails.
     */
    Broadcast create(String title) throws IOException {
        Map<?, ?> broadcast = ask("POST", "liveBroadcasts?part=snippet,status,contentDetails", Map.of(
                "snippet", Map.of("title", title, "scheduledStartTime", OffsetDateTime.now(ZoneOffset.UTC).toString()),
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
            ask("POST", "liveBroadcasts/bind?part=id&id=" + video + "&streamId=" + text(stream.get("id")), null);
            Map<?, ?> to = map(map(stream.get("cdn")).get("ingestionInfo"));
            String address = text(to.get("rtmpsIngestionAddress"));
            String key = text(to.get("streamName"));
            if (video.isEmpty() || address.isEmpty() || key.isEmpty()) {
                throw new IOException("YouTube gave no stream address");
            }
            return new Broadcast(video, address + "/" + key);
        } catch (IOException e) {
            try {
                ask("DELETE", "liveBroadcasts?id=" + video, null);
            } catch (IOException ignored) {
                // The first fault is the one to tell.
            }
            throw e;
        }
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
            HttpURLConnection to = (HttpURLConnection) java.net.URI.create(base + path).toURL().openConnection();
            try {
                to.setConnectTimeout(15_000);
                to.setReadTimeout(20_000);
                to.setRequestMethod(method);
                to.setRequestProperty("Authorization", "Bearer " + token);
                if (body != null || method.equals("POST")) {
                    byte[] bytes = body == null ? new byte[0] : Json.write(body).getBytes(StandardCharsets.UTF_8);
                    to.setDoOutput(true);
                    to.setRequestProperty("Content-Type", "application/json");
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

    private static Refused refused(int code, Map<?, ?> answer) {
        Object errors = map(answer.get("error")).get("errors");
        Map<?, ?> first = errors instanceof List && !((List<?>) errors).isEmpty() ? map(((List<?>) errors).get(0)) : Map.of();
        String reason = text(first.get("reason"));
        String said = reason.equals("liveStreamingNotEnabled")
                ? "This YouTube channel isn't set up for live streaming yet. Switch it on at youtube.com; the first time takes a day."
                : reason.equals("quotaExceeded") ? "YouTube's daily limit is used up. Try again tomorrow, or type a stream key."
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
