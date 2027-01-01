package org.soccercam.livesender;

import android.app.Activity;
import android.content.Intent;
import android.os.Bundle;

/**
 * The "Back to Soccer-Cam Live" link on the page after signing in: brings the app forward and nothing else. It carries no
 * data, so any page or app may open it.
 */
public final class ReturnActivity extends Activity {
    @Override
    protected void onCreate(Bundle saved) {
        super.onCreate(saved);
        startActivity(new Intent(this, MainActivity.class)
                .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK | Intent.FLAG_ACTIVITY_CLEAR_TOP | Intent.FLAG_ACTIVITY_SINGLE_TOP));
        finish();
    }
}
