package org.soccercam.livesender;

import java.io.BufferedInputStream;
import java.io.ByteArrayOutputStream;
import java.io.DataInputStream;
import java.io.EOFException;
import java.io.IOException;
import java.io.OutputStream;
import java.net.Socket;
import java.net.URI;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Base64;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/** Reads H.264 or H.265 video and AAC audio from a camera over RTSP, all on one TCP connection. */
final class RtspSource implements AutoCloseable {
    /** Answers the camera's login challenge, so that this class never holds the password. */
    interface Login {
        String authorization(String method, String uri, String challenge) throws IOException;
    }

    private static final int READ_TIMEOUT_MS = 10_000;
    private static final long KEEP_ALIVE_MS = 20_000;
    /** What is said when the camera does not take the name and password. */
    static final String REFUSED = "The camera refused the login";

    private final String url;
    private final Login login;
    private final Route route;
    private volatile Socket socket;
    private volatile boolean closed;
    private DataInputStream in;
    private OutputStream out;
    private int cseq;
    private String session;
    private String challenge;
    private String base;
    private long lastKeepAlive;

    final Relay.Headers headers = new Relay.Headers(false);
    /** AAC setup bytes, or null when the camera sends no sound. */
    byte[] aacConfig;
    int aacRate;

    private Track videoTrack;
    private Track audioTrack;
    private final ByteArrayOutputStream picture = new ByteArrayOutputStream();
    private ByteArrayOutputStream fragment;
    private boolean pictureKey;
    private boolean pictureDamaged;
    /** After a loss, every picture up to the next complete key picture would show the damage. */
    private boolean needKey;
    private int leftOut;
    private long pictureTime = -1;
    int lostPackets;

    /** Turns one track's RTP clock into milliseconds, starting at the time its first packet arrived. */
    static final class Track {
        final int clock;
        final int channel;
        private long offsetMs;
        private long lastRtp;
        private long total;
        private boolean started;
        private long lastPictureMs;
        int lastSequence = -1;

        Track(int clock, int channel) {
            this.clock = clock;
            this.channel = channel;
        }

        long timeMs(long rtp) {
            if (!started) {
                started = true;
                offsetMs = System.nanoTime() / 1_000_000;
            } else {
                total += (int) (rtp - lastRtp);
            }
            lastRtp = rtp;
            return offsetMs + total * 1000 / clock;
        }

        /** A Reolink sometimes gives two pictures the same time, and the phone's video chip would drop the second one. */
        long pictureMs(long rtp) {
            lastPictureMs = Math.max(timeMs(rtp), lastPictureMs + 1);
            return lastPictureMs;
        }
    }

    RtspSource(String url, Login login, Route route) {
        this.route = route;
        this.url = url;
        this.login = login;
    }

    void open() throws IOException {
        URI uri = URI.create(url);
        if (!"rtsp".equals(uri.getScheme()) || uri.getHost() == null) {
            throw new IOException("The camera address must start with rtsp://");
        }
        socket = route.connect(uri.getHost(), uri.getPort() < 0 ? 554 : uri.getPort(), 5_000);
        if (closed) {
            close();
        }
        socket.setSoTimeout(READ_TIMEOUT_MS);
        socket.setTcpNoDelay(true);
        in = new DataInputStream(new BufferedInputStream(socket.getInputStream(), 1 << 16));
        out = socket.getOutputStream();

        base = url;
        Reply reply = request("DESCRIBE", url, "Accept: application/sdp\r\n");
        base = reply.headers.getOrDefault("content-base", url);
        readSdp(reply.body);
        if (videoTrack == null) {
            throw new IOException("The camera's stream has no H.264 or H.265 video");
        }
        request("PLAY", base, "Range: npt=0.000-\r\n");
        lastKeepAlive = System.nanoTime();
    }

    private void readSdp(String sdp) throws IOException {
        for (String part : ("\n" + sdp.replace("\r", "")).split("\nm=")) {
            Matcher map = Pattern.compile("a=rtpmap:\\d+ ([\\w-]+)/(\\d+)", Pattern.CASE_INSENSITIVE).matcher(part);
            Matcher control = Pattern.compile("a=control:(\\S+)").matcher(part);
            if (!map.find() || !control.find()) {
                continue;
            }
            String codec = map.group(1).toUpperCase(Locale.ROOT);
            int clock = Integer.parseInt(map.group(2));
            if (part.startsWith("video") && codec.equals("H265") && videoTrack == null) {
                headers.hevc = true;
                headers.vps = parameter(part, "vps");
                headers.sps = parameter(part, "sps");
                headers.pps = parameter(part, "pps");
                videoTrack = setup(control.group(1), clock, 0);
            } else if (part.startsWith("video") && codec.equals("H264") && videoTrack == null) {
                Matcher sets = Pattern.compile("sprop-parameter-sets=([^,;\\s]+),([^,;\\s]+)").matcher(part);
                if (sets.find()) {
                    headers.sps = PictureSize.inOrder(Base64.getDecoder().decode(sets.group(1)));
                    headers.pps = Base64.getDecoder().decode(sets.group(2));
                }
                videoTrack = setup(control.group(1), clock, 0);
            } else if (part.startsWith("audio") && codec.equals("MPEG4-GENERIC") && audioTrack == null) {
                Matcher config = Pattern.compile("config=([0-9a-fA-F]+)").matcher(part);
                if (config.find()) {
                    aacConfig = unhex(config.group(1));
                    aacRate = clock;
                    audioTrack = setup(control.group(1), clock, 2);
                }
            }
        }
    }

    private static byte[] parameter(String part, String name) {
        Matcher set = Pattern.compile("sprop-" + name + "=([^,;\\s]+)").matcher(part);
        return set.find() ? Base64.getDecoder().decode(set.group(1)) : null;
    }

    private Track setup(String control, int clock, int channel) throws IOException {
        String uri = control.startsWith("rtsp://") ? control : base + (base.endsWith("/") ? "" : "/") + control;
        Reply reply = request("SETUP", uri,
                "Transport: RTP/AVP/TCP;unicast;interleaved=" + channel + "-" + (channel + 1) + "\r\n");
        session = reply.headers.getOrDefault("session", "").split(";")[0];
        Matcher given = Pattern.compile("interleaved=(\\d+)").matcher(reply.headers.getOrDefault("transport", ""));
        return new Track(clock, given.find() ? Integer.parseInt(given.group(1)) : channel);
    }

    private static final class Reply {
        int status;
        final Map<String, String> headers = new HashMap<>();
        String body = "";
    }

    private Reply request(String method, String uri, String extra) throws IOException {
        for (int attempt = 0; ; attempt++) {
            send(method, uri, extra);
            Reply reply = null;
            while (reply == null) {
                int first = in.readUnsignedByte();
                if (first == '$') {
                    in.readUnsignedByte();
                    in.readFully(new byte[in.readUnsignedShort()]);
                } else {
                    reply = readReply(first);
                }
            }
            if (reply.status == 401 && attempt == 0 && reply.headers.containsKey("www-authenticate")) {
                challenge = reply.headers.get("www-authenticate");
                continue;
            }
            if (reply.status == 401) {
                throw new IOException(REFUSED);
            }
            if (reply.status != 200) {
                throw new IOException("The camera answered " + reply.status + " to " + method);
            }
            return reply;
        }
    }

    private void send(String method, String uri, String extra) throws IOException {
        StringBuilder text = new StringBuilder(method + " " + uri + " RTSP/1.0\r\nCSeq: " + (++cseq) + "\r\n");
        if (session != null && !session.isEmpty()) {
            text.append("Session: ").append(session).append("\r\n");
        }
        if (challenge != null) {
            text.append("Authorization: ").append(login.authorization(method, uri, challenge)).append("\r\n");
        }
        out.write(text.append(extra).append("\r\n").toString().getBytes(StandardCharsets.UTF_8));
        out.flush();
    }

    private Reply readReply(int first) throws IOException {
        Reply reply = new Reply();
        String line = (char) first + readLine();
        String[] words = line.split(" ");
        if (!line.startsWith("RTSP/") || words.length < 2) {
            throw new IOException("The camera sent something that isn't RTSP");
        }
        reply.status = Integer.parseInt(words[1]);
        while (!(line = readLine()).isEmpty()) {
            int colon = line.indexOf(':');
            if (colon > 0) {
                String name = line.substring(0, colon).toLowerCase(Locale.ROOT);
                String value = line.substring(colon + 1).trim();
                // A camera may offer Basic and Digest: keep Digest.
                if (!name.equals("www-authenticate") || value.startsWith("Digest") || !reply.headers.containsKey(name)) {
                    reply.headers.put(name, value);
                }
            }
        }
        int length = Integer.parseInt(reply.headers.getOrDefault("content-length", "0"));
        if (length < 0 || length > 1 << 20) {
            throw new IOException("The camera sent a bad reply");
        }
        byte[] body = new byte[length];
        in.readFully(body);
        reply.body = new String(body, StandardCharsets.UTF_8);
        return reply;
    }

    private String readLine() throws IOException {
        ByteArrayOutputStream line = new ByteArrayOutputStream();
        int b;
        while ((b = in.read()) != '\n') {
            if (b < 0) {
                throw new EOFException("The camera closed the connection");
            }
            if (b != '\r') {
                line.write(b);
            }
            if (line.size() > 8192) {
                throw new IOException("The camera sent a bad reply");
            }
        }
        return new String(line.toByteArray(), StandardCharsets.UTF_8);
    }

    /** Waits for the next network packet and returns the frames that it completed, often none. */
    List<Frame> read() throws IOException {
        if (System.nanoTime() - lastKeepAlive > KEEP_ALIVE_MS * 1_000_000) {
            lastKeepAlive = System.nanoTime();
            send("GET_PARAMETER", base, "");
        }
        List<Frame> done = new ArrayList<>();
        int first = in.readUnsignedByte();
        if (first != '$') {
            Reply reply = readReply(first);
            if (reply.status == 401 && reply.headers.containsKey("www-authenticate")) {
                challenge = reply.headers.get("www-authenticate");
            }
            return done;
        }
        int channel = in.readUnsignedByte();
        byte[] packet = new byte[in.readUnsignedShort()];
        in.readFully(packet);
        if (packet.length < 12) {
            return done;
        }
        int start = 12 + 4 * (packet[0] & 15);
        if ((packet[0] & 0x10) != 0 && packet.length >= start + 4) {
            start += 4 + 4 * u16(packet, start + 2);
        }
        int end = packet.length - ((packet[0] & 0x20) != 0 ? packet[packet.length - 1] & 255 : 0);
        if (start >= end) {
            return done;
        }
        boolean marker = (packet[1] & 0x80) != 0;
        long rtp = ((long) u16(packet, 4) << 16) | u16(packet, 6);
        if (channel == videoTrack.channel) {
            video(packet, start, end, rtp, marker, done);
        } else if (audioTrack != null && channel == audioTrack.channel) {
            audio(packet, start, end, rtp, done);
        }
        return done;
    }

    private void video(byte[] p, int start, int end, long rtp, boolean marker, List<Frame> done) {
        int sequence = u16(p, 2);
        boolean gap = videoTrack.lastSequence >= 0 && sequence != ((videoTrack.lastSequence + 1) & 0xffff);
        if (gap) {
            lostPackets++;
            needKey = true;
            pictureDamaged = true;
            fragment = null;
        }
        videoTrack.lastSequence = sequence;
        boolean next = rtp != pictureTime;
        if (next) {
            finishPicture(done);
            pictureTime = rtp;
        }
        // H.265 has a 2-byte header in front of each unit, H.264 a 1-byte one (RFC 7798 and RFC 6184).
        int head = headers.hevc ? 2 : 1;
        int type = headers.hevc ? p[start] >> 1 & 63 : p[start] & 31;
        if (gap && next) {
            // The start of this picture may be among what was lost, unless the headers in front of it are here.
            pictureDamaged = headers.hevc ? type < 32 || type > 35 && type != 48 : (type < 7 || type > 9) && type != 24;
        }
        if (type == (headers.hevc ? 49 : 28) && end - start > head + 1) {
            int piece = p[start + head];
            boolean first = (piece & 0x80) != 0;
            boolean last = (piece & 0x40) != 0;
            if (first) {
                fragment = new ByteArrayOutputStream();
                if (headers.hevc) {
                    fragment.write((p[start] & 0x81) | (piece & 63) << 1);
                    fragment.write(p[start + 1]);
                } else {
                    fragment.write((p[start] & 0xe0) | (piece & 31));
                }
            }
            if (fragment != null) {
                fragment.write(p, start + head + 1, end - start - head - 1);
                if (last) {
                    byte[] nal = fragment.toByteArray();
                    fragment = null;
                    nal(nal, 0, nal.length);
                }
            }
        } else if (type == (headers.hevc ? 48 : 24)) {
            int at = start + head;
            while (at + 2 <= end) {
                int size = u16(p, at);
                if (at + 2 + size > end) {
                    pictureDamaged = true;
                    break;
                }
                nal(p, at + 2, size);
                at += 2 + size;
            }
        } else if (type < (headers.hevc ? 48 : 24)) {
            nal(p, start, end - start);
        }
        if (marker) {
            finishPicture(done);
        }
    }

    private void nal(byte[] b, int from, int size) {
        if (size < 2) {
            return;
        }
        int type = headers.hevc ? b[from] >> 1 & 63 : b[from] & 31;
        if (headers.hevc && type == 32) {
            headers.vps = java.util.Arrays.copyOfRange(b, from, from + size);
        } else if (type == (headers.hevc ? 33 : 7)) {
            byte[] sps = java.util.Arrays.copyOfRange(b, from, from + size);
            headers.sps = headers.hevc ? sps : PictureSize.inOrder(sps);
        } else if (type == (headers.hevc ? 34 : 8)) {
            headers.pps = java.util.Arrays.copyOfRange(b, from, from + size);
        } else if (headers.hevc ? type < 32 : type >= 1 && type <= 5) {
            pictureKey |= headers.hevc ? type >= 16 && type <= 23 : type == 5;
            picture.write(size >>> 24);
            picture.write(size >>> 16);
            picture.write(size >>> 8);
            picture.write(size);
            picture.write(b, from, size);
        }
    }

    private void finishPicture(List<Frame> done) {
        if (picture.size() > 0 && pictureTime >= 0) {
            long time = videoTrack.pictureMs(pictureTime);
            needKey = pictureDamaged || needKey && !pictureKey;
            if (needKey) {
                leftOut++;
            } else {
                done.add(new Frame(true, pictureKey, time, picture.toByteArray()));
            }
        }
        picture.reset();
        pictureKey = false;
        pictureDamaged = false;
    }

    /** Pictures left out because of a loss since the last time this was asked. */
    int takeLeftOut() {
        int count = leftOut;
        leftOut = 0;
        return count;
    }

    private void audio(byte[] p, int start, int end, long rtp, List<Frame> done) {
        // RFC 3640, "AAC-hbr": a 16-bit header for each block, 13 bits of it are the size.
        int headers = u16(p, start) / 16;
        int at = start + 2 + headers * 2;
        for (int i = 0; i < headers; i++) {
            int size = u16(p, start + 2 + i * 2) >> 3;
            if (at + size > end) {
                return;
            }
            done.add(new Frame(false, false, audioTrack.timeMs(rtp + i * 1024L),
                    java.util.Arrays.copyOfRange(p, at, at + size)));
            at += size;
        }
    }

    private static int u16(byte[] b, int at) {
        return ((b[at] & 255) << 8) | (b[at + 1] & 255);
    }

    private static byte[] unhex(String text) {
        byte[] b = new byte[text.length() / 2];
        for (int i = 0; i < b.length; i++) {
            b[i] = (byte) Integer.parseInt(text.substring(i * 2, i * 2 + 2), 16);
        }
        return b;
    }

    @Override
    public void close() {
        closed = true;
        Socket open = socket;
        try {
            if (open != null) {
                open.close();
            }
        } catch (IOException ignored) {
            // Nothing is left to release.
        }
    }
}
