package org.soccercam.livesender;

import android.content.Context;
import android.content.SharedPreferences;
import android.security.keystore.KeyGenParameterSpec;
import android.security.keystore.KeyProperties;
import android.util.Base64;
import java.nio.charset.StandardCharsets;
import java.security.GeneralSecurityException;
import java.security.KeyStore;
import javax.crypto.Cipher;
import javax.crypto.KeyGenerator;
import javax.crypto.SecretKey;
import javax.crypto.spec.GCMParameterSpec;

/**
 * The stream key or address, kept on this phone only: encrypted with a key that stays inside the Android Keystore, in an app
 * that takes no part in backups. One that can't be kept or read back is simply asked for again.
 */
final class Vault {
    static final String STREAM = "stream";
    private static final String KEY = "secrets";
    private final SharedPreferences saved;

    Vault(Context context) {
        saved = context.getSharedPreferences("secrets", Context.MODE_PRIVATE);
    }

    /** What was kept under this name, or empty. */
    String get(String name) {
        try {
            String[] parts = saved.getString(name, "").split(":");
            if (parts.length != 2) {
                return "";
            }
            Cipher cipher = Cipher.getInstance("AES/GCM/NoPadding");
            cipher.init(Cipher.DECRYPT_MODE, key(), new GCMParameterSpec(128, Base64.decode(parts[0], Base64.NO_WRAP)));
            return new String(cipher.doFinal(Base64.decode(parts[1], Base64.NO_WRAP)), StandardCharsets.UTF_8);
        } catch (GeneralSecurityException | java.io.IOException | IllegalArgumentException e) {
            put(name, "");
            return "";
        }
    }

    /** Keeps it; an empty one is forgotten. */
    void put(String name, String secret) {
        if (!secret.isEmpty()) {
            try {
                Cipher cipher = Cipher.getInstance("AES/GCM/NoPadding");
                cipher.init(Cipher.ENCRYPT_MODE, key());
                byte[] sealed = cipher.doFinal(secret.getBytes(StandardCharsets.UTF_8));
                saved.edit().putString(name, Base64.encodeToString(cipher.getIV(), Base64.NO_WRAP) + ":"
                        + Base64.encodeToString(sealed, Base64.NO_WRAP)).apply();
                return;
            } catch (GeneralSecurityException | java.io.IOException e) {
                // Not kept: asked for again.
            }
        }
        saved.edit().remove(name).apply();
    }

    private static SecretKey key() throws GeneralSecurityException, java.io.IOException {
        KeyStore store = KeyStore.getInstance("AndroidKeyStore");
        store.load(null);
        if (store.containsAlias(KEY)) {
            return (SecretKey) store.getKey(KEY, null);
        }
        KeyGenerator maker = KeyGenerator.getInstance(KeyProperties.KEY_ALGORITHM_AES, "AndroidKeyStore");
        maker.init(new KeyGenParameterSpec.Builder(KEY, KeyProperties.PURPOSE_ENCRYPT | KeyProperties.PURPOSE_DECRYPT)
                .setBlockModes(KeyProperties.BLOCK_MODE_GCM)
                .setEncryptionPaddings(KeyProperties.ENCRYPTION_PADDING_NONE)
                .build());
        return maker.generateKey();
    }
}
