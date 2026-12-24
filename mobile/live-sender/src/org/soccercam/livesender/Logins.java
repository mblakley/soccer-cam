package org.soccercam.livesender;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStreamReader;
import java.net.Socket;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.Base64;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/** The two ways to answer a camera's login challenge. */
final class Logins {
    private Logins() {}

    static RtspSource.Login password(String user, String password) {
        return (method, uri, challenge) -> {
            if (!challenge.startsWith("Digest")) {
                return "Basic " + Base64.getEncoder().encodeToString((user + ":" + password).getBytes(StandardCharsets.UTF_8));
            }
            String realm = value(challenge, "realm");
            String nonce = value(challenge, "nonce");
            String answer = md5(md5(user + ":" + realm + ":" + password) + ":" + nonce + ":" + md5(method + ":" + uri));
            return "Digest username=\"" + user + "\", realm=\"" + realm + "\", nonce=\"" + nonce + "\", uri=\"" + uri
                    + "\", response=\"" + answer + "\"";
        };
    }

    /** Test builds only: a helper on the developer's computer signs, so the password stays there. */
    static RtspSource.Login helper(int port) {
        return (method, uri, challenge) -> {
            try (Socket socket = new Socket("127.0.0.1", port)) {
                socket.setSoTimeout(5_000);
                socket.getOutputStream().write((method + "\t" + uri + "\t" + challenge + "\n").getBytes(StandardCharsets.UTF_8));
                String line = new BufferedReader(new InputStreamReader(socket.getInputStream(), StandardCharsets.UTF_8)).readLine();
                if (line == null) {
                    throw new IOException("The login helper did not answer");
                }
                return line;
            }
        };
    }

    private static String value(String challenge, String name) {
        Matcher m = Pattern.compile(name + "=\"([^\"]*)\"").matcher(challenge);
        return m.find() ? m.group(1) : "";
    }

    private static String md5(String text) {
        try {
            StringBuilder hex = new StringBuilder();
            for (byte b : MessageDigest.getInstance("MD5").digest(text.getBytes(StandardCharsets.UTF_8))) {
                hex.append(String.format("%02x", b));
            }
            return hex.toString();
        } catch (NoSuchAlgorithmException e) {
            throw new IllegalStateException(e);
        }
    }
}
