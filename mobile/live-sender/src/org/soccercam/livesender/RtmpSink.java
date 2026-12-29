package org.soccercam.livesender;

import java.io.BufferedInputStream;
import java.io.BufferedOutputStream;
import java.io.ByteArrayOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.net.Socket;
import java.net.URI;
import java.nio.charset.StandardCharsets;
import java.util.Arrays;
import java.util.HashMap;
import java.util.Map;
import javax.net.ssl.HttpsURLConnection;
import javax.net.ssl.SSLSocket;
import javax.net.ssl.SSLSocketFactory;

/** Sends H.264 and AAC to an RTMP or RTMPS address. Messages never contain the stream key. */
final class RtmpSink implements AutoCloseable {
    private static final int CHUNK = 4096;
    /** About a second of video. A larger one would hide for longer that nothing gets through. */
    private static final int SEND_BUFFER = 512 * 1024;
    private static final String SHAPE = "The destination must look like rtmps://server/app/key";

    private final String app;
    private final String key;
    private final String tcUrl;
    private final Socket raw;
    private final Socket socket;
    private final DataInputStream in;
    private final DataOutputStream out;
    private int inChunk = 128;
    private final Map<Integer, Incoming> incoming = new HashMap<>();
    private int streamId;
    private volatile IOException failure;
    private Thread listener;
    long bytesSent;

    private static final class Incoming {
        int length;
        int type;
        boolean extended;
        ByteArrayOutputStream body = new ByteArrayOutputStream();
    }

    /** Finds out whether the server answers. Sends no key and starts no stream. */
    static void reach(String address, Route route) throws IOException {
        URI uri = URI.create(address);
        boolean tls = "rtmps".equals(uri.getScheme());
        if (uri.getHost() == null) {
            throw new IOException(SHAPE);
        }
        try (Socket raw = connect(uri, tls, route)) {
            secure(raw, uri, tls);
        }
    }

    private static int port(URI uri, boolean tls) {
        return uri.getPort() > 0 ? uri.getPort() : tls ? 443 : 1935;
    }

    private static Socket connect(URI uri, boolean tls, Route route) throws IOException {
        return route.connect(uri.getHost(), port(uri, tls), 8_000);
    }

    private static Socket secure(Socket raw, URI uri, boolean tls) throws IOException {
        raw.setSoTimeout(15_000);
        raw.setTcpNoDelay(true);
        raw.setSendBufferSize(SEND_BUFFER);
        if (!tls) {
            return raw;
        }
        SSLSocket secure = (SSLSocket) ((SSLSocketFactory) SSLSocketFactory.getDefault())
                .createSocket(raw, uri.getHost(), port(uri, tls), true);
        secure.startHandshake();
        if (!HttpsURLConnection.getDefaultHostnameVerifier().verify(uri.getHost(), secure.getSession())) {
            throw new IOException("The server's certificate is for another name");
        }
        return secure;
    }

    /** Ends the connection at once, also while a write is stuck. Closing an encrypted one normally would wait for that write. */
    void abort() {
        try {
            raw.close();
        } catch (IOException ignored) {
            // Nothing is left to release.
        }
    }

    RtmpSink(String address, Route route) throws IOException {
        URI uri = URI.create(address);
        boolean tls = "rtmps".equals(uri.getScheme());
        String path = uri.getRawPath() == null ? "" : uri.getRawPath();
        int slash = path.lastIndexOf('/');
        if (!(tls || "rtmp".equals(uri.getScheme())) || uri.getHost() == null || slash < 2 || slash == path.length() - 1) {
            throw new IOException(SHAPE);
        }
        app = path.substring(1, slash);
        key = path.substring(slash + 1) + (uri.getRawQuery() == null ? "" : "?" + uri.getRawQuery());
        int port = port(uri, tls);
        tcUrl = uri.getScheme() + "://" + uri.getHost() + ":" + port + "/" + app;
        raw = connect(uri, tls, route);
        try {
            socket = secure(raw, uri, tls);
            in = new DataInputStream(new BufferedInputStream(socket.getInputStream()));
            out = new DataOutputStream(new BufferedOutputStream(socket.getOutputStream(), 1 << 16));
            start();
        } catch (IOException e) {
            raw.close();
            throw e;
        }
    }

    private void start() throws IOException {
        byte[] hello = new byte[1537];
        new java.util.Random().nextBytes(hello);
        hello[0] = 3;
        Arrays.fill(hello, 1, 9, (byte) 0);
        out.write(hello);
        out.flush();
        byte[] answer = new byte[1537];
        in.readFully(answer);
        out.write(answer, 1, 1536);
        out.flush();
        in.readFully(new byte[1536]);

        message(2, 1, 0, 0, new byte[] {0, 0, CHUNK >> 8, (byte) CHUNK});
        outChunk = CHUNK;
        Amf connect = new Amf().text("connect").number(1).object();
        connect.field("app").text(app).field("type").text("nonprivate").field("flashVer").text("FMLE/3.0 (compatible)");
        connect.field("tcUrl").text(tcUrl).end();
        message(3, 20, 0, 0, connect.bytes());
        out.flush();
        waitFor("_result", 1);
        message(3, 20, 0, 0, new Amf().text("releaseStream").number(2).nothing().text(key).bytes());
        message(3, 20, 0, 0, new Amf().text("FCPublish").number(3).nothing().text(key).bytes());
        message(3, 20, 0, 0, new Amf().text("createStream").number(4).nothing().bytes());
        out.flush();
        streamId = waitFor("_result", 4);
        message(4, 20, streamId, 0, new Amf().text("publish").number(5).nothing().text(key).text("live").bytes());
        out.flush();
        waitFor("onStatus", -1);
        socket.setSoTimeout(0);
        listener = new Thread(this::listen, "rtmp-replies");
        listener.setDaemon(true);
        listener.start();
    }

    private void listen() {
        try {
            while (true) {
                byte[] command = nextCommand();
                if (new AmfReader(command).text().equals("onStatus")) {
                    checkStatus(command);
                }
            }
        } catch (IOException e) {
            failure = e;
        }
    }

    /** Reads until the wanted command arrives. For _result, returns its last number (the stream's id). */
    private int waitFor(String name, int transaction) throws IOException {
        while (true) {
            byte[] command = nextCommand();
            AmfReader reader = new AmfReader(command);
            String got = reader.text();
            boolean answer = got.equals("_result") || got.equals("_error");
            // Other commands may come without a number (ffmpeg's onFCPublish does).
            double id = answer ? reader.number() : -1;
            if (got.equals("_error") && (transaction == 1 || transaction == 4) && id == transaction) {
                throw new IOException("The server refused the connection");
            }
            if (!got.equals(name) || (transaction >= 0 && id != transaction)) {
                continue;
            }
            if (name.equals("onStatus")) {
                checkStatus(command);
                return 0;
            }
            return transaction == 4 ? (int) new AmfReader(command, command.length - 9).number() : 0;
        }
    }

    private static void checkStatus(byte[] command) throws IOException {
        String text = new String(command, StandardCharsets.ISO_8859_1);
        if (text.contains("NetStream.Publish.BadName") || text.contains("NetStream.Publish.Denied")
                || text.contains("NetStream.Publish.Rejected") || text.contains("NetConnection.Connect.Rejected")) {
            throw new IOException("The server refused the stream key");
        }
    }

    private byte[] nextCommand() throws IOException {
        while (true) {
            int first = in.readUnsignedByte();
            int stream = first & 63;
            if (stream == 0) {
                stream = 64 + in.readUnsignedByte();
            } else if (stream == 1) {
                stream = 64 + in.readUnsignedByte() + 256 * in.readUnsignedByte();
            }
            Incoming message = incoming.computeIfAbsent(stream, k -> new Incoming());
            int format = first >> 6;
            if (format < 3) {
                int time = u24();
                if (format < 2) {
                    message.length = u24();
                    message.type = in.readUnsignedByte();
                }
                if (format == 0) {
                    in.readInt();
                }
                message.extended = time == 0xffffff;
            }
            if (message.extended) {
                in.readInt();
            }
            if (message.length > 1 << 20) {
                throw new IOException("The server sent something unexpected");
            }
            byte[] part = new byte[Math.min(inChunk, message.length - message.body.size())];
            in.readFully(part);
            message.body.write(part);
            if (message.body.size() < message.length) {
                continue;
            }
            byte[] body = message.body.toByteArray();
            message.body.reset();
            if (message.type == 1 && body.length >= 4) {
                inChunk = Math.max(1, int32(body, 0));
            } else if (message.type == 4 && body.length >= 6 && body[1] == 6) {
                byte[] pong = body.clone();
                pong[1] = 7;
                message(2, 4, 0, 0, pong);
                flush();
            } else if (message.type == 20) {
                return body;
            }
        }
    }

    private int u24() throws IOException {
        return in.readUnsignedByte() << 16 | in.readUnsignedShort();
    }

    private static int int32(byte[] b, int at) {
        return (b[at] & 255) << 24 | (b[at + 1] & 255) << 16 | (b[at + 2] & 255) << 8 | (b[at + 3] & 255);
    }

    private int outChunk = 128;

    private synchronized void message(int channel, int type, int stream, long time, byte[]... parts) throws IOException {
        int length = 0;
        for (byte[] part : parts) {
            length += part.length;
        }
        byte[] body = new byte[length];
        int at = 0;
        for (byte[] part : parts) {
            System.arraycopy(part, 0, body, at, part.length);
            at += part.length;
        }
        boolean extended = time >= 0xffffff;
        out.writeByte(channel);
        writeU24(extended ? 0xffffff : (int) time);
        writeU24(length);
        out.writeByte(type);
        out.writeInt(Integer.reverseBytes(stream));
        for (at = 0; at == 0 || at < length; at += outChunk) {
            if (at > 0) {
                out.writeByte(0xc0 | channel);
            }
            if (extended) {
                out.writeInt((int) time);
            }
            out.write(body, at, Math.min(outChunk, length - at));
        }
        bytesSent += length;
    }

    private synchronized void flush() throws IOException {
        out.flush();
    }

    private void writeU24(int v) throws IOException {
        out.writeByte(v >> 16);
        out.writeShort(v);
    }

    void videoSetup(byte[] sps, byte[] pps, long time) throws IOException {
        ByteArrayOutputStream b = new ByteArrayOutputStream();
        b.write(new byte[] {0x17, 0, 0, 0, 0, 1, sps[1], sps[2], sps[3], (byte) 0xff, (byte) 0xe1});
        b.write(sps.length >> 8);
        b.write(sps.length);
        b.write(sps);
        b.write(1);
        b.write(pps.length >> 8);
        b.write(pps.length);
        b.write(pps);
        message(6, 9, streamId, time, b.toByteArray());
    }

    void audioSetup(byte[] config, long time) throws IOException {
        message(5, 8, streamId, time, new byte[] {(byte) 0xaf, 0}, config);
    }

    void send(Frame frame, long time) throws IOException {
        if (failure != null) {
            throw failure;
        }
        if (frame.video) {
            message(6, 9, streamId, time, new byte[] {(byte) (frame.key ? 0x17 : 0x27), 1, 0, 0, 0}, frame.data);
        } else {
            message(5, 8, streamId, time, new byte[] {(byte) 0xaf, 1}, frame.data);
        }
        flush();
    }

    /** Tells the server that this was the end and waits a moment for it to take everything. */
    void finish() throws IOException {
        message(3, 20, 0, 0, new Amf().text("FCUnpublish").number(6).nothing().text(key).bytes());
        message(3, 20, 0, 0, new Amf().text("deleteStream").number(7).nothing().number(streamId).bytes());
        flush();
        try {
            listener.join(1_500);
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
        }
    }

    @Override
    public void close() {
        try {
            socket.close();
        } catch (IOException ignored) {
            // Nothing is left to release.
        }
    }

    /** Writes the few AMF0 values that RTMP commands need. */
    static final class Amf {
        private final ByteArrayOutputStream b = new ByteArrayOutputStream();

        Amf text(String s) {
            b.write(2);
            return field(s);
        }

        Amf field(String s) {
            byte[] t = s.getBytes(StandardCharsets.UTF_8);
            b.write(t.length >> 8);
            b.write(t.length);
            b.write(t, 0, t.length);
            return this;
        }

        Amf number(double d) {
            b.write(0);
            byte[] t = java.nio.ByteBuffer.allocate(8).putDouble(d).array();
            b.write(t, 0, 8);
            return this;
        }

        Amf object() {
            b.write(3);
            return this;
        }

        Amf end() {
            b.write(0);
            b.write(0);
            b.write(9);
            return this;
        }

        Amf nothing() {
            b.write(5);
            return this;
        }

        byte[] bytes() {
            return b.toByteArray();
        }
    }

    private static final class AmfReader {
        private final java.nio.ByteBuffer b;

        AmfReader(byte[] bytes) {
            this(bytes, 0);
        }

        AmfReader(byte[] bytes, int from) {
            b = java.nio.ByteBuffer.wrap(bytes);
            b.position(Math.max(0, from));
        }

        String text() throws IOException {
            if (b.remaining() < 3 || b.get() != 2) {
                throw new IOException("The server sent something unexpected");
            }
            byte[] t = new byte[Math.min(b.getShort() & 0xffff, b.remaining())];
            b.get(t);
            return new String(t, StandardCharsets.UTF_8);
        }

        double number() throws IOException {
            if (b.remaining() < 9 || b.get() != 0) {
                throw new IOException("The server sent something unexpected");
            }
            return b.getDouble();
        }
    }
}
