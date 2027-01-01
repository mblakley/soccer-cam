package org.soccercam.livesender;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;

/**
 * The Unix password hashes `$1$` (MD5), `$5$` (SHA-256) and `$6$` (SHA-512), with the usual 5000 rounds: a router's login asks for
 * one of them, and Java has none.
 */
final class Crypt {
    private static final String ALPHABET = "./0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";

    private Crypt() {}

    /** What `crypt(3)` makes of the password: "$type$salt$hash". */
    static String of(int type, String password, String salt) throws IOException {
        byte[] key = password.getBytes(StandardCharsets.UTF_8);
        byte[] s = salt.substring(0, Math.min(salt.length(), type == 1 ? 8 : 16)).getBytes(StandardCharsets.UTF_8);
        String head = "$" + type + "$" + new String(s, StandardCharsets.UTF_8) + "$";
        if (type == 1) {
            return head + md5(key, s);
        }
        if (type == 5 || type == 6) {
            return head + sha(type == 5 ? "SHA-256" : "SHA-512", key, s);
        }
        throw new IOException("The router asks for a way to log in that this app doesn't know (" + type + ")");
    }

    private static MessageDigest digest(String name) {
        try {
            return MessageDigest.getInstance(name);
        } catch (NoSuchAlgorithmException e) {
            throw new IllegalStateException(e);
        }
    }

    /** `from` repeated until it is `length` bytes. */
    private static byte[] repeated(byte[] from, int length) {
        byte[] out = new byte[length];
        for (int i = 0; i < length; i++) {
            out[i] = from[i % from.length];
        }
        return out;
    }

    private static String md5(byte[] key, byte[] salt) {
        MessageDigest d = digest("MD5");
        d.update(key);
        d.update(salt);
        d.update(key);
        byte[] other = d.digest();
        d.update(key);
        d.update("$1$".getBytes(StandardCharsets.UTF_8));
        d.update(salt);
        d.update(repeated(other, key.length));
        for (int n = key.length; n != 0; n >>= 1) {
            d.update((n & 1) != 0 ? 0 : key[0]);
        }
        byte[] sum = d.digest();
        for (int i = 0; i < 1000; i++) {
            d.update((i & 1) != 0 ? key : sum);
            if (i % 3 != 0) {
                d.update(salt);
            }
            if (i % 7 != 0) {
                d.update(key);
            }
            d.update((i & 1) != 0 ? sum : key);
            sum = d.digest();
        }
        StringBuilder out = new StringBuilder();
        for (int i = 0; i < 5; i++) {
            encode(out, sum[i], sum[i + 6], sum[i == 4 ? 5 : i + 12], 4);
        }
        encode(out, (byte) 0, (byte) 0, sum[11], 2);
        return out.toString();
    }

    private static String sha(String name, byte[] key, byte[] salt) {
        MessageDigest d = digest(name);
        d.update(key);
        d.update(salt);
        d.update(key);
        byte[] other = d.digest();
        d.update(key);
        d.update(salt);
        d.update(repeated(other, key.length));
        for (int n = key.length; n != 0; n >>= 1) {
            d.update((n & 1) != 0 ? other : key);
        }
        byte[] sum = d.digest();
        for (int i = 0; i < key.length; i++) {
            d.update(key);
        }
        byte[] p = repeated(d.digest(), key.length);
        for (int i = 0; i < 16 + (sum[0] & 255); i++) {
            d.update(salt);
        }
        byte[] s = repeated(d.digest(), salt.length);
        for (int i = 0; i < 5000; i++) {
            d.update((i & 1) != 0 ? p : sum);
            if (i % 3 != 0) {
                d.update(s);
            }
            if (i % 7 != 0) {
                d.update(p);
            }
            d.update((i & 1) != 0 ? sum : p);
            sum = d.digest();
        }
        // The bytes are read three at a time, one from each third, each time starting one third further on.
        int third = sum.length / 3;
        int turn = sum.length == 32 ? 2 : 1;
        StringBuilder out = new StringBuilder();
        for (int i = 0; i < third; i++) {
            int first = i * turn % 3;
            encode(out, sum[i + third * first], sum[i + third * ((first + 1) % 3)], sum[i + third * ((first + 2) % 3)], 4);
        }
        if (sum.length == 32) {
            encode(out, (byte) 0, sum[31], sum[30], 3);
        } else {
            encode(out, (byte) 0, (byte) 0, sum[63], 2);
        }
        return out.toString();
    }

    private static void encode(StringBuilder out, byte high, byte middle, byte low, int letters) {
        int bits = (high & 255) << 16 | (middle & 255) << 8 | low & 255;
        for (int i = 0; i < letters; i++) {
            out.append(ALPHABET.charAt(bits & 63));
            bits >>= 6;
        }
    }
}
