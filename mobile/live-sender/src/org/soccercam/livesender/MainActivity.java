package org.soccercam.livesender;

import android.app.Activity;
import android.app.AlertDialog;
import android.content.Intent;
import android.content.SharedPreferences;
import android.content.pm.ApplicationInfo;
import android.graphics.drawable.GradientDrawable;
import android.os.Build;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.text.InputType;
import android.view.View;
import android.view.WindowInsets;
import android.view.Gravity;
import android.view.ViewGroup;
import android.widget.Button;
import android.widget.EditText;
import android.widget.FrameLayout;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.SeekBar;
import android.widget.Switch;
import android.widget.TextView;
import java.io.IOException;

/**
 * The main screen, in two shapes: before the game a card for each thing to set up and "Go live" at the bottom; while a stream
 * runs, the sign, three numbers, the view's controls and "Stop streaming".
 */
public final class MainActivity extends Activity {
    /** The last job on the screen: its result stays there when it has ended. */
    private Job shown;
    private final Handler handler = new Handler(Looper.getMainLooper());
    private EditText camera;
    private EditText user;
    private EditText password;
    private EditText destination;
    /** The watch page of the game's stream, if the person pasted it: a stream key does not tell it. */
    private EditText watchPage;
    private Switch cut;
    /** Whether the stream goes over mobile data while the camera is on the Wi-Fi. */
    private boolean split = true;
    private Switch follow;
    /** "Stream without sound": by itself, not in a card, so that it is found before going live and during a stream. */
    private Switch mute;
    private Switch straight;
    private SeekBar tilt;
    private Button show;
    private int webPort = 80;
    /** Test builds only: show the app over the lock screen. */
    static boolean overLock;
    /** Never saved: typed once each time the app runs. */
    private static String cameraPassword = "";
    /** The name, address and password that the camera last took, and those it last refused. Only in memory. */
    private static String takenLogin = "";
    private static String refusedLogin = "";
    /** What is being tried on the camera now, or null, and what was last tried without being asked to. */
    private String checking;
    private String tried = "";
    /** The person is choosing another camera than the one in hand. */
    private boolean switching;
    private Button switchCamera;
    private Button keepCamera;
    private LinearLayout passwordPart;
    private LinearLayout typingPart;
    /** For this long the last outline is offered as a start: later the camera most likely stands somewhere else. */
    private static final long FIELD_KEPT_MS = 12 * 60 * 60 * 1000L;
    private FieldView field;
    private TextView hint;
    /** Why there is no picture to set the field on, or null. */
    private String noPicture;
    /** "Yes, it fits", under an outline from before on a new picture. */
    private Button fits;
    /** What was saved is being put back: no switch is being tapped. */
    private boolean restoring;
    private volatile boolean fetching;
    private SeekBar pan;
    private SeekBar zoom;
    private Button button;
    private Button test;
    private TextView status;
    /** The phone test's full result, on the Tools card only: it runs to a hundred lines. */
    private TextView testResult;
    private Job tested;

    private Look look;
    private ScrollView scroll;
    private LinearLayout setup;
    private LinearLayout live;
    private boolean onAir;
    /** The sign at the top, outside the scrolling part: whether viewers get pictures. */
    private LinearLayout sign;
    private TextView air;
    private TextView under;
    private LinearLayout title;
    private LinearLayout result;
    private TextView resultName;
    private Card cameraCard;
    private Card internetCard;
    private Card pictureCard;
    private Card toolsCard;
    private Card moreCard;
    private Button mobileData;
    private Button placeWifi;
    private TextView internetHow;
    private LinearLayout viewCard;
    private LinearLayout followRow;
    private LinearLayout panPart;
    private LinearLayout zoomPart;
    private LinearLayout tunePart;
    private Button seam;
    /** "Watch" and "Share link", for a pasted watch link: on the YouTube card and on the live screen. */
    private LinearLayout watching;
    private final TextView[] tiles = new TextView[3];
    private TextView note;
    private Switch scoreShown;
    private TextView scoreHint;
    /** Ours first, then theirs. */
    private final TextView[] scoreNames = new TextView[2];
    private final LinearLayout[] scoreTeams = new LinearLayout[2];
    private LinearLayout scoreBoth;
    private TextView scoreMinute;
    private Button scoreClock;
    /** Yellow and red of our team, then of the other. */
    private final Button[] scoreCards = new Button[4];
    private Button scoreBack;
    private final TextView[] scoreGoals = new TextView[2];
    private final Button[] scoreMore = new Button[2];
    private final Button[] scoreLess = new Button[2];
    /** A button was only tapped: until then the hint says to hold it. */
    private long holdHintUntil;
    /** What the person answered about the score that is there; null while not asked. */
    private Boolean sameGame;
    private TextView still;
    private Button lock;
    private LinearLayout locked;
    private TextView lockedStatus;
    private FindCamera finder;
    /** Shown only while signed in to Team Tech Tools. */
    private TextView poweredBy;
    private TttPanel ttt;
    /** The pasted stream key and watch link, out of the way while a Team Tech Tools stream is in hand. */
    private LinearLayout pasted;
    /** The address and user name, closed until asked for. */
    private LinearLayout typing;
    private Button typingButton;
    /** While a found camera's address is put in the field, so that it does not count as typed. */
    private boolean filling;
    /** The part above the cards: sign in, the game, the watch link's buttons. */
    private LinearLayout top;
    private Button useKey;
    private LinearLayout settings;
    private Button settingsButton;
    /** In the settings during a stream: why some of them are grey. */
    private TextView liveNote;
    /** During a stream the field's picture is there only when asked for. */
    private boolean marking;
    private Button markDone;
    private Button signOutTtt;
    private Button signOutGoogle;
    private Button dropKey;
    private TextView keyHead;
    private LinearLayout footer;
    private boolean inSettings;
    private boolean resumed;
    /** Whether the camera answers, asked every few seconds while the setup is on the screen. */
    private String probed = "";
    private long probedAt;
    private boolean probing;
    private int misses;
    /** The person tapped to try the camera again: the button says that it is looking. */
    private boolean looking;
    /** A password could not be tried: once the camera answers it is tried again. */
    private boolean unanswered;
    private static final long PROBE_MS = 5_000;
    /** The failed job whose card has been opened already. */
    private Job told;

    @Override
    protected void onCreate(Bundle saved) {
        Look.apply(this);
        super.onCreate(saved);
        if (overLock && Build.VERSION.SDK_INT >= 27) {
            setShowWhenLocked(true);
        }
        look = new Look(this);
        setup = page();
        live = page();
        settings = page();
        setUp();
        liveScreen();
        LinearLayout both = look.column();
        both.addView(setup);
        both.addView(live);
        both.addView(settings);
        live.setVisibility(View.GONE);
        settings.setVisibility(View.GONE);
        scroll = new ScrollView(this);
        scroll.addView(both);

        LinearLayout middle = look.column();
        middle.addView(scroll, new LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, 0, 1));
        footer = foot();
        middle.addView(footer);
        FrameLayout layers = new FrameLayout(this);
        layers.addView(middle);
        layers.addView(lockScreen(), new FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.MATCH_PARENT, FrameLayout.LayoutParams.MATCH_PARENT));

        LinearLayout screen = look.column();
        screen.addView(sign());
        title = look.title(getString(R.string.title));
        settingsButton = look.button(getString(R.string.settings), Look.Kind.PLAIN, v -> showSettings(!inSettings));
        settingsButton.setTextSize(15);
        title.addView(settingsButton);
        screen.addView(title);
        screen.addView(layers, new LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, 0, 1));
        setContentView(screen);
        // On the whole screen, so that the sign stays clear of the status bar.
        Look.clearOfBars(findViewById(android.R.id.content));
        arrange(false);
        poweredBy = look.add(setup, poweredBy(), 8);
        restore();
        render();
        // A screen made anew, as after changing the look, must not start over what it was told when it opened.
        if (saved == null) {
            fromDeveloper(getIntent());
        }
    }

    private LinearLayout page() {
        LinearLayout page = look.column();
        page.setPadding(look.dp(16), look.dp(4), look.dp(16), look.dp(16));
        return page;
    }

    /** The cards of the setup. Views that the live screen needs too are only made here, and put in place by `arrange`. */
    private void setUp() {
        result = look.column();
        result.setPadding(look.dp(14), look.dp(12), look.dp(14), look.dp(12));
        top = look.add(setup, look.column(), 0);
        resultName = look.add(result, look.head(getString(R.string.last_stream), 18, look.text), 0);
        status = look.text("", 15, look.text);
        status.setTextIsSelectable(true);
        look.add(setup, result, 0);

        cameraCard = card(R.string.card_camera);
        keepCamera = look.add(cameraCard.body, look.button(getString(R.string.keep_camera), Look.Kind.PLAIN, v -> {
            switching = false;
            render();
        }), 2);
        finder = new FindCamera(this, look, cameraCard.body, new FindCamera.Chosen() {
            @Override
            public void camera(String address, String typed) {
                filling = true;
                camera.setText(address);
                filling = false;
                if (typed != null) {
                    password.setText(typed);
                }
                switching = false;
                keep();
            }

            @Override
            public String user() {
                return user.getText().toString().trim();
            }

            @Override
            public String password() {
                return password.getText().toString();
            }

            @Override
            public String address() {
                return camera.getText().toString().trim();
            }

            @Override
            public void accepted() {
                takenLogin = loginNow();
                refusedLogin = "";
                finder.taken(true);
                render();
            }

            @Override
            public boolean taken() {
                return loginNow().equals(takenLogin);
            }

            @Override
            public void reveal() {
                switching = true;
                render();
            }

            @Override
            public void showCamera() {
                showSettings(false);
                switching = true;
                cameraCard.open(true);
                render();
                scroll.post(() -> scroll.smoothScrollTo(0, cameraCard.getTop()));
            }

            @Override
            public void offerTyping() {
                openTyping(true);
            }

            @Override
            public void changed(boolean attention) {
                if (attention) {
                    cameraCard.open(true);
                }
                render();
            }
        });
        passwordPart = look.add(cameraCard.body, look.column(), 0);
        password = look.secretField(passwordPart, R.string.password, R.string.secret_camera);
        password.setImeOptions(android.view.inputmethod.EditorInfo.IME_ACTION_DONE);
        password.setOnEditorActionListener((view, action, event) -> {
            // Done typing: it is tried at once.
            view.clearFocus();
            render();
            return false;
        });
        switchCamera = look.add(cameraCard.body, look.button(getString(R.string.switch_camera), Look.Kind.PLAIN, v -> {
            switching = true;
            render();
        }), 6);
        typingPart = look.add(cameraCard.body, look.column(), 0);
        typingButton = look.add(typingPart,
                look.button("", Look.Kind.PLAIN, v -> openTyping(typing.getVisibility() != View.VISIBLE)), 10);
        typing = look.add(typingPart, look.column(), 0);
        look.add(typing, finder.where, 6);
        openTyping(false);
        camera = look.field(typing, R.string.camera, InputType.TYPE_TEXT_VARIATION_URI);
        camera.addTextChangedListener(new android.text.TextWatcher() {
            @Override
            public void beforeTextChanged(CharSequence s, int start, int count, int after) {}

            @Override
            public void onTextChanged(CharSequence s, int start, int before, int count) {}

            @Override
            public void afterTextChanged(android.text.Editable s) {
                // Only a person's typing has the focus here: what the app fills in on opening does not.
                if (!filling && camera.hasFocus()) {
                    finder.typed();
                    // Still being typed: the card must not fold away under the person's hands.
                    switching = true;
                }
            }
        });
        user = look.field(typing, R.string.user, InputType.TYPE_TEXT_FLAG_NO_SUGGESTIONS);
        user.setText("admin");

        internetCard = card(R.string.card_internet);
        LinearLayout choice = look.row();
        mobileData = look.button(getString(R.string.split), Look.Kind.PLAIN, v -> split(true));
        placeWifi = look.button(getString(R.string.wifi), Look.Kind.PLAIN, v -> split(false));
        LinearLayout.LayoutParams half = new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1);
        half.rightMargin = look.dp(8);
        choice.addView(mobileData, half);
        choice.addView(placeWifi, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1));
        look.add(internetCard.body, choice, 4);
        internetHow = look.add(internetCard.body, look.text("", 14, look.quiet), 6);
        look.add(internetCard.body, look.button(getString(R.string.router), Look.Kind.PLAIN,
                v -> startActivityForResult(new Intent(this, RouterActivity.class), 1)), 10);

        ttt = new TttPanel(this, look, top, new TttPanel.Screen() {
            @Override
            public void changed() {
                render();
            }

            @Override
            public boolean keyed() {
                return MainActivity.this.keyed();
            }
        });
        useKey = look.add(top, look.button(getString(R.string.use_key), Look.Kind.PLAIN, v -> showKey()), 2);

        // Settings: what is set once and seldom looked at.
        look.add(settings, look.button(getString(R.string.done), Look.Kind.OUTLINE, v -> showSettings(false)), 4);
        liveNote = look.add(settings, look.text(getString(R.string.settings_live), 16, look.text), 10);
        signOutTtt = look.add(settings, look.button(getString(R.string.ttt_sign_out), Look.Kind.PLAIN, v -> ttt.askSignOut()), 8);
        signOutGoogle = look.add(settings, look.button(getString(R.string.youtube_sign_out), Look.Kind.PLAIN,
                v -> ttt.signOutGoogle()), 8);
        keyHead = look.add(settings, look.head(getString(R.string.use_key), 18, look.text), 14);
        pasted = look.add(settings, look.column(), 0);
        destination = look.secretField(pasted, R.string.destination, R.string.secret_stream);
        look.add(pasted, look.text(getString(R.string.key_hint), 14, look.quiet), 4);
        watchPage = look.field(pasted, R.string.watch_page, InputType.TYPE_TEXT_VARIATION_URI);
        watchPage.addTextChangedListener(new android.text.TextWatcher() {
            @Override
            public void beforeTextChanged(CharSequence s, int start, int count, int after) {}

            @Override
            public void onTextChanged(CharSequence s, int start, int before, int count) {}

            @Override
            public void afterTextChanged(android.text.Editable s) {
                render();
            }
        });
        dropKey = look.add(settings, look.button(getString(R.string.drop_key), Look.Kind.PLAIN, v -> {
            destination.setText("");
            watchPage.setText("");
            keep();
            render();
        }), 8);
        // Made on the Camera card by `FindCamera`; it is shown here.
        cameraCard.body.removeView(finder.mine);
        look.add(settings, finder.mine, 12);
        look.add(settings, themeButton(), 16);
        watching = watching();

        pictureCard = card(R.string.card_picture);
        mute = toggle(R.string.mute);
        mute.setChecked(getSharedPreferences("settings", MODE_PRIVATE).getBoolean("silent", false));
        Relay.silent = mute.isChecked();
        mute.setOnCheckedChangeListener((box, on) -> {
            // Kept at once: it must hold whatever happens to the screen.
            getSharedPreferences("settings", MODE_PRIVATE).edit().putBoolean("silent", on).apply();
            Relay.silent = on;
            render();
        });
        cut = toggle(R.string.cut);
        cut.setChecked(true);
        cut.setOnCheckedChangeListener((box, on) -> {
            Relay relay = SendService.live();
            if (relay != null && !restoring) {
                SendService.closeUp(relay, on);
            }
            render();
        });
        follow = toggle(R.string.follow);
        followRow = look.column();
        followRow.addView(follow);
        followRow.addView(look.text(getString(R.string.follow_how), 14, look.quiet));
        // On a new picture it starts over; otherwise it gets one, with the last outline on it.
        show = look.button(getString(R.string.show_field), Look.Kind.OUTLINE, v -> askField(!Outline.recent(FieldView.takenMs, clock())));
        hint = look.text("", 15, look.text);
        fits = look.button(getString(R.string.field_fits), Look.Kind.MAIN, v -> fieldSet());
        markDone = look.button(getString(R.string.done), Look.Kind.PLAIN, v -> {
            marking = false;
            render();
        });
        field = new FieldView(this, () -> {
            boolean corrected = SendService.live() != null && SendService.outlined;
            if (Outline.possible(FieldView.points())
                    && (corrected || !FieldView.old && Outline.recent(FieldView.takenMs, clock()))) {
                // Six taps on this very picture.
                fieldSet();
            }
            tellPoints();
        });
        follow.setOnCheckedChangeListener((box, on) -> {
            Relay relay = SendService.live();
            if (on && relay != null && !restoring) {
                if (!SendService.follow(this, relay)) {
                    follow.setChecked(false);
                    say(R.string.no_small);
                    return;
                }
                if (!SendService.outlined) {
                    marking = true;
                    askField(true);
                }
            } else {
                SendService.VIEW.following(on);
            }
            showLook();
            tellPoints();
            render();
            if (on && !restoring && SendService.job == null) {
                Outline.checkedMs = 0;
                showCard(pictureCard);
                if (camera.length() > 0) {
                    askField(true);
                }
            }
        });
        panPart = look.column();
        pan = slider(panPart, R.string.pan, R.string.pan_left, R.string.pan_right, (int) Math.round(SendService.VIEW.goal() * 100));
        zoomPart = look.column();
        zoom = slider(zoomPart, R.string.zoom, R.string.zoom_out, R.string.zoom_in, zoomAt());
        tunePart = straighten();

        toolsCard = card(R.string.card_tools);
        seam = look.button(getString(R.string.seam), Look.Kind.PLAIN, v -> lineUp());
        test = look.button(getString(R.string.test), Look.Kind.PLAIN, v -> {
            askForNotifications();
            SendService.start(this, new PhoneTest(this, 60));
            render();
        });
        testResult = look.text("", 13, look.quiet);
        testResult.setTextIsSelectable(true);
        tellPoints();
    }

    private void openTyping(boolean open) {
        typing.setVisibility(open ? View.VISIBLE : View.GONE);
        typingButton.setText(getString(open ? R.string.typing_close : R.string.typing_open));
    }

    private Card card(int name) {
        return look.add(setup, new Card(look, name), 10);
    }

    private void liveScreen() {
        LinearLayout numbers = look.row();
        int[] names = {R.string.tile_camera, R.string.tile_internet, R.string.tile_data};
        for (int i = 0; i < names.length; i++) {
            LinearLayout tile = look.column();
            tile.setBackground(look.box(look.card, look.line, 8));
            tile.setPadding(look.dp(6), look.dp(10), look.dp(6), look.dp(10));
            TextView name = look.add(tile, look.text(getString(names[i]), 13, look.quiet), 0);
            name.setGravity(Gravity.CENTER);
            tiles[i] = look.add(tile, look.head("", 21, look.text), 2);
            tiles[i].setGravity(Gravity.CENTER);
            tiles[i].setSingleLine(true);
            LinearLayout.LayoutParams at = new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1);
            at.leftMargin = i == 0 ? 0 : look.dp(8);
            numbers.addView(tile, at);
        }
        look.add(live, numbers, 8);
        note = look.text("", 16, look.text);
        note.setBackground(look.box(look.card, look.warn, 10));
        note.setPadding(look.dp(14), look.dp(10), look.dp(14), look.dp(10));
        look.add(live, note, 10);
        scoreCard();
        viewCard = look.column();
        viewCard.setBackground(look.box(look.card, look.line, 12));
        viewCard.setPadding(look.dp(14), look.dp(2), look.dp(14), look.dp(8));
        look.add(live, viewCard, 10);
        moreCard = look.add(live, new Card(look, R.string.card_more), 10);
        moreCard.show(Card.Mark.NONE, getString(R.string.seam));
        LinearLayout last = look.row();
        last.addView(look.button(getString(R.string.settings), Look.Kind.PLAIN, v -> showSettings(true)),
                new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1));
        LinearLayout.LayoutParams beside = new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.MATCH_PARENT, 1);
        beside.leftMargin = look.dp(8);
        last.addView(themeButton(), beside);
        look.add(live, last, 10);
    }

    /**
     * The game's clock, and the goals and cards of both teams, a button for each. They must be held, so that a brush or a pocket
     * counts nothing; a hold also feels: the phone vibrates.
     */
    private void scoreCard() {
        LinearLayout card = look.column();
        card.setBackground(look.box(look.card, look.line, 12));
        card.setPadding(look.dp(14), look.dp(10), look.dp(14), look.dp(8));
        LinearLayout clock = look.row();
        scoreMinute = look.head("", 30, look.text);
        scoreMinute.setMinWidth(look.dp(72));
        scoreMinute.setGravity(Gravity.CENTER);
        clock.addView(scoreMinute);
        scoreClock = held("", Look.Kind.OUTLINE, (score, date) -> score.clock(date));
        clock.addView(scoreClock, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1));
        look.add(card, clock, 0);
        scoreBoth = look.row();
        for (int i = 0; i < 2; i++) {
            boolean ours = i == 0;
            LinearLayout team = look.column();
            scoreTeams[i] = team;
            scoreNames[i] = look.add(team, look.text("", 16, look.text), 0);
            // As wide as the name, so that the colour is right beside it.
            LinearLayout.LayoutParams name = (LinearLayout.LayoutParams) scoreNames[i].getLayoutParams();
            name.width = LinearLayout.LayoutParams.WRAP_CONTENT;
            name.gravity = Gravity.CENTER_HORIZONTAL;
            scoreNames[i].setSingleLine(true);
            scoreNames[i].setEllipsize(android.text.TextUtils.TruncateAt.END);
            scoreGoals[i] = look.add(team, look.head("", 48, look.text), 0);
            scoreGoals[i].setGravity(Gravity.CENTER);
            scoreGoals[i].setAccessibilityLiveRegion(View.ACCESSIBILITY_LIVE_REGION_POLITE);
            scoreMore[i] = look.add(team, goal(R.string.score_more, Look.Kind.MAIN, ours, 1), 4);
            scoreMore[i].setTextSize(30);
            scoreMore[i].setMinHeight(look.dp(84));
            scoreMore[i].setMinimumHeight(look.dp(84));
            scoreLess[i] = look.add(team, goal(R.string.score_less, Look.Kind.PLAIN, ours, -1), 10);
            LinearLayout cards = look.row();
            for (int c = 0; c < 2; c++) {
                boolean red = c == 1;
                Button one = held("", Look.Kind.PLAIN, (score, date) -> score.card(ours, red, date));
                one.setForeground(look.card(red));
                one.setMinWidth(0);
                one.setMinimumWidth(0);
                LinearLayout.LayoutParams half = new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1);
                half.leftMargin = red ? look.dp(8) : 0;
                cards.addView(one, half);
                scoreCards[2 * i + c] = one;
            }
            look.add(team, cards, 10);
        }
        look.add(card, scoreBoth, 10);
        scoreHint = look.add(card, look.text("", 14, look.quiet), 8);
        scoreHint.setGravity(Gravity.CENTER);
        scoreBack = look.add(card, held("", Look.Kind.PLAIN, (score, date) -> score.takeBack(date)), 10);
        look.add(card, look.button(getString(R.string.kits), Look.Kind.PLAIN, v -> askKits()), 10);
        scoreShown = look.add(card, toggle(R.string.score_show), 4);
        scoreShown.setOnCheckedChangeListener((box, on) -> {
            Score score = SendService.score(this);
            // Also called when the kick-off or the first goal turns it on.
            if (on != score.shown()) {
                score.show(on);
                SendService.keepScore(this);
            }
        });
        look.add(live, card, 10);
    }

    private Button goal(int label, Look.Kind kind, boolean ours, int by) {
        return held(getString(label), kind, (score, date) -> score.goal(ours, by, System.nanoTime() / 1_000_000, date));
    }

    private Button held(String label, Look.Kind kind, java.util.function.ObjLongConsumer<Score> does) {
        Button button = look.button(label, kind, v -> {
            holdHintUntil = android.os.SystemClock.elapsedRealtime() + 2_500;
            showScore();
        });
        button.setOnLongClickListener(v -> {
            does.accept(SendService.score(this), System.currentTimeMillis());
            SendService.keepScore(this);
            holdHintUntil = 0;
            showScore();
            return true;
        });
        return button;
    }

    /** The home team on the left, as on the video. */
    private void sides(boolean atHome) {
        LinearLayout left = scoreTeams[atHome ? 0 : 1];
        if (scoreBoth.getChildAt(0) == left) {
            return;
        }
        scoreBoth.removeAllViews();
        for (LinearLayout team : new LinearLayout[] {left, scoreTeams[atHome ? 1 : 0]}) {
            LinearLayout.LayoutParams half = new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1);
            half.leftMargin = team == left ? 0 : look.dp(14);
            scoreBoth.addView(team, half);
        }
    }

    /** Which side our team is on and the colours of both teams' shirts. Each tap counts at once. */
    private void askKits() {
        Score score = SendService.score(this);
        LinearLayout part = look.column();
        part.setPadding(look.dp(20), look.dp(8), look.dp(20), 0);
        look.add(part, look.text(getString(R.string.kits_side, score.name(true)), 15, look.text), 4);
        Button[] side = new Button[2];
        LinearLayout row = look.row();
        for (int i = 0; i < 2; i++) {
            boolean home = i == 0;
            side[i] = look.button(getString(home ? R.string.kits_home : R.string.kits_away), Look.Kind.PLAIN, v -> {
                score.atHome(home);
                SendService.keepScore(this);
                chosen(side, home ? 0 : 1);
                showScore();
            });
            LinearLayout.LayoutParams half = new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1);
            half.leftMargin = home ? 0 : look.dp(8);
            row.addView(side[i], half);
        }
        chosen(side, score.atHome() ? 0 : 1);
        look.add(part, row, 4);
        for (boolean ours : new boolean[] {true, false}) {
            look.add(part, look.text(getString(R.string.kits_shirts, score.name(ours)), 15, look.text), 16);
            swatches(part, score, ours);
        }
        ScrollView room = new ScrollView(this);
        room.addView(part);
        new AlertDialog.Builder(this).setTitle(R.string.kits).setView(room).setPositiveButton(R.string.done, null).show();
    }

    private void chosen(Button[] side, int which) {
        for (int i = 0; i < side.length; i++) {
            look.kind(side[i], i == which ? Look.Kind.MAIN : Look.Kind.PLAIN);
            side[i].setSelected(i == which);
        }
    }

    private void swatches(LinearLayout part, Score score, boolean ours) {
        String[] names = getResources().getStringArray(R.array.kit_names);
        Kit[] kits = Kit.values();
        Button[] all = new Button[kits.length];
        Runnable mark = () -> {
            for (int i = 0; i < all.length; i++) {
                boolean on = score.kit(ours) == kits[i];
                all[i].setText(on ? "\u2713" : "");
                all[i].setSelected(on);
            }
        };
        LinearLayout row = null;
        for (int i = 0; i < kits.length; i++) {
            Kit kit = kits[i];
            if (i % 6 == 0) {
                row = look.add(part, look.row(), 6);
            }
            all[i] = look.button("", Look.Kind.PLAIN, v -> {
                score.kit(ours, kit);
                SendService.keepScore(this);
                mark.run();
                showScore();
            });
            all[i].setBackground(look.box(kit.color, look.quiet, 10));
            all[i].setTextColor(kit.behind());
            all[i].setMinWidth(0);
            all[i].setMinimumWidth(0);
            all[i].setPadding(0, 0, 0, 0);
            all[i].setContentDescription(getString(R.string.kits_says, score.name(ours), names[i]));
            LinearLayout.LayoutParams at = new LinearLayout.LayoutParams(0, look.dp(48), 1);
            at.leftMargin = i % 6 == 0 ? 0 : look.dp(6);
            row.addView(all[i], at);
        }
        mark.run();
    }

    private void showScore() {
        Score score = SendService.score(this);
        sides(score.atHome());
        for (int i = 0; i < 2; i++) {
            String name = score.name(i == 0);
            String goals = String.valueOf(score.goals(i == 0));
            if (!name.contentEquals(scoreNames[i].getText())) {
                scoreNames[i].setText(name);
                scoreMore[i].setContentDescription(getString(R.string.score_more_says, name));
                scoreLess[i].setContentDescription(getString(R.string.score_less_says, name));
                scoreCards[2 * i].setContentDescription(getString(R.string.card_yellow_says, name));
                scoreCards[2 * i + 1].setContentDescription(getString(R.string.card_red_says, name));
            }
            if (!goals.contentEquals(scoreGoals[i].getText())) {
                scoreGoals[i].setText(goals);
            }
            scoreLess[i].setEnabled(score.goals(i == 0) > 0);
            Kit kit = score.kit(i == 0);
            if (scoreNames[i].getTag() != kit) {
                scoreNames[i].setTag(kit);
                GradientDrawable dot = look.box(kit.color, look.quiet, 9);
                dot.setBounds(0, 0, look.dp(18), look.dp(18));
                scoreNames[i].setCompoundDrawablesRelative(dot, null, null, null);
                scoreNames[i].setCompoundDrawablePadding(look.dp(6));
            }
        }
        showClock(score);
        boolean hold = android.os.SystemClock.elapsedRealtime() < holdHintUntil;
        String hint = getString(hold ? R.string.score_hold : score.refused ? R.string.score_refused : R.string.score_hint);
        if (!hint.contentEquals(scoreHint.getText())) {
            scoreHint.setText(hint);
            scoreHint.setTextColor(hold || score.refused ? look.warn : look.quiet);
        }
        scoreShown.setChecked(score.shown());
    }

    /** The minute, what the clock's button does next, and what "Take back" would undo. */
    private void showClock(Score score) {
        String minute = score.minute(System.currentTimeMillis());
        if (!minute.contentEquals(scoreMinute.getText())) {
            scoreMinute.setText(minute);
        }
        Score.Clock next = score.clock();
        scoreMinute.setVisibility(minute.isEmpty() ? View.GONE : View.VISIBLE);
        scoreClock.setEnabled(next != Score.Clock.OVER);
        say(scoreClock, getString(clockName(next)));
        Score.Event newest = score.newest();
        scoreBack.setVisibility(newest == null ? View.GONE : View.VISIBLE);
        if (newest != null) {
            say(scoreBack, newest.clock != null ? getString(R.string.back, getString(clockName(newest.clock)))
                    : getString(newest.red ? R.string.back_red : R.string.back_yellow, score.name(newest.ours), newest.minute).trim());
        }
    }

    private static int clockName(Score.Clock clock) {
        return clock == Score.Clock.KICK_OFF ? R.string.clock_kick_off : clock == Score.Clock.HALF_TIME ? R.string.clock_half_time
                : clock == Score.Clock.SECOND_HALF ? R.string.clock_second_half : clock == Score.Clock.FULL_TIME ? R.string.clock_full_time
                : R.string.clock_over;
    }

    private static void say(Button button, String text) {
        if (!text.contentEquals(button.getText())) {
            button.setText(text);
        }
    }

    /**
     * Before a stream starts: the score goes on for the same game and is 0-0 for a new one. False when the person is asked first,
     * because there is no game to go by; `startOrStop` is then called again.
     */
    private boolean scoreReady(TttPhone.Chosen made) {
        Score score = SendService.score(this);
        String game = made == null ? null : made.gameId;
        String stream = made == null ? null : made.id;
        long date = System.currentTimeMillis();
        Score.Game next = score.next(game, stream, date);
        if (next == Score.Game.ASK && sameGame == null) {
            android.content.DialogInterface.OnClickListener answer = (dialog, which) -> {
                sameGame = which == android.content.DialogInterface.BUTTON_POSITIVE;
                if (SendService.job == null && missing() == null) {
                    startOrStop();
                }
                sameGame = null;
            };
            new AlertDialog.Builder(this).setTitle(R.string.score_ask)
                    .setMessage(getString(R.string.score_ask_what, score.name(true), score.goals(true), score.name(false), score.goals(false)))
                    .setNegativeButton(R.string.score_new, answer).setPositiveButton(R.string.score_same, answer).show();
            return false;
        }
        score.begin(next == Score.Game.SAME || next == Score.Game.ASK && sameGame, game, stream,
                made == null ? null : made.teamName, made == null ? null : made.opponent, date);
        SendService.keepScore(this);
        return true;
    }

    private TextView poweredBy() {
        TextView line = look.text(getString(R.string.powered_by), 14, look.quiet);
        line.setGravity(Gravity.CENTER);
        line.setMinHeight(look.dp(48));
        line.setOnClickListener(v -> {
            try {
                startActivity(new Intent(Intent.ACTION_VIEW, android.net.Uri.parse("https://www.teamtechtools.com")));
            } catch (android.content.ActivityNotFoundException e) {
                // No browser: there is nothing to open it with.
            }
        });
        return line;
    }

    private LinearLayout watching() {
        LinearLayout part = look.column();
        LinearLayout row = look.row();
        LinearLayout.LayoutParams half = new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1);
        half.rightMargin = look.dp(8);
        row.addView(look.button(getString(R.string.watch), Look.Kind.OUTLINE, v -> watch()), half);
        row.addView(look.button(getString(R.string.share_short), Look.Kind.OUTLINE, v -> share()),
                new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1));
        look.add(part, row, 0);
        look.add(part, look.text(getString(R.string.watch_data), 13, look.quiet), 4).setGravity(Gravity.CENTER);
        return part;
    }

    /** The watch page of the stream in hand, else the pasted one; null when there is none. */
    private String watchLink() {
        TttPhone.Chosen made = made();
        return Setup.watchLink(made != null ? made.watchUrl : watchPage.getText().toString());
    }

    /** The Team Tech Tools stream in hand, once the service has made it. */
    private TttPhone.Chosen made() {
        TttPhone.Chosen chosen = TttPhone.chosen(this);
        return chosen == null || chosen.id.isEmpty() ? null : chosen;
    }

    /** A pasted stream key or address is there. */
    private boolean keyed() {
        return !destination.getText().toString().trim().isEmpty();
    }

    private void showSettings(boolean open) {
        if (inSettings == open) {
            return;
        }
        inSettings = open;
        if (!open) {
            keep();
            TttPhone.Chosen made = made();
            // A key was put in: it takes the place of a stream that was made and never used.
            if (keyed() && made != null && !made.wentLive && SendService.job == null) {
                TttPhone.end(this);
            }
        }
        if (open) {
            settingsDuringStream(onAir);
        }
        settings.setVisibility(open ? View.VISIBLE : View.GONE);
        setup.setVisibility(open || onAir ? View.GONE : View.VISIBLE);
        live.setVisibility(onAir && !open ? View.VISIBLE : View.GONE);
        // Stopping stays within reach.
        footer.setVisibility(open && !onAir ? View.GONE : View.VISIBLE);
        settingsButton.setText(getString(open ? R.string.done : R.string.settings));
        scroll.scrollTo(0, 0);
        render();
    }

    /**
     * A running stream keeps what it started with: what would interrupt it, or do nothing until the next one, can be seen but not
     * changed. The rest works: the watch link, the look, and the router's screen, which looks after itself.
     */
    private void settingsDuringStream(boolean on) {
        liveNote.setVisibility(on ? View.VISIBLE : View.GONE);
        if (on) {
            // On top and open: the place's Wi-Fi is what one comes here for during a stream.
            ((ViewGroup) internetCard.getParent()).removeView(internetCard);
            settings.addView(internetCard, settings.indexOfChild(liveNote) + 1, below(14));
            internetCard.open(true);
        }
        for (View fixed : new View[] {signOutTtt, signOutGoogle, (View) destination.getParent(), dropKey, finder.mine, mobileData, placeWifi}) {
            usable(fixed, !on);
            fixed.setAlpha(on ? 0.4f : 1);
        }
    }

    private static void usable(View view, boolean on) {
        view.setEnabled(on);
        for (int i = 0; view instanceof ViewGroup && i < ((ViewGroup) view).getChildCount(); i++) {
            usable(((ViewGroup) view).getChildAt(i), on);
        }
    }

    private void showKey() {
        showSettings(true);
        scroll.post(() -> scroll.smoothScrollTo(0, keyHead.getTop()));
    }

    @Override
    @SuppressWarnings("deprecation")
    public void onBackPressed() {
        if (inSettings) {
            showSettings(false);
            return;
        }
        super.onBackPressed();
    }

    /** Opens the watch page in the YouTube app or the browser. The stream goes on: its service does not need this screen. */
    private void watch() {
        String link = watchLink();
        if (link == null) {
            return;
        }
        try {
            startActivity(new Intent(Intent.ACTION_VIEW, android.net.Uri.parse(link)));
        } catch (android.content.ActivityNotFoundException e) {
            status.setText(link);
        }
    }

    private void share() {
        String link = watchLink();
        if (link != null) {
            startActivity(Intent.createChooser(
                    new Intent(Intent.ACTION_SEND).setType("text/plain").putExtra(Intent.EXTRA_TEXT, link), null));
        }
    }

    /** Puts the controls that both screens have where the one now showing wants them. */
    private void arrange(boolean streaming) {
        if (streaming) {
            if (watching.getParent() != null) {
                ((ViewGroup) watching.getParent()).removeView(watching);
            }
            // Right under the tiles and the note, above the view's controls.
            live.addView(watching, live.indexOfChild(viewCard), below(10));
            if (mute.getParent() != null) {
                ((ViewGroup) mute.getParent()).removeView(mute);
            }
            live.addView(mute, live.indexOfChild(viewCard), below(10));
            into(viewCard, cut, followRow, hint, field, fits, show, markDone, panPart, zoomPart, tunePart);
            into(moreCard.body, seam, status);
        } else {
            if (markDone.getParent() != null) {
                ((ViewGroup) markDone.getParent()).removeView(markDone);
            }
            into(pictureCard.body, cut, followRow, hint, field, fits, show, panPart, zoomPart, tunePart);
            into(toolsCard.body, seam, test, testResult);
            if (watching.getParent() != null) {
                ((ViewGroup) watching.getParent()).removeView(watching);
            }
            if (mute.getParent() != null) {
                ((ViewGroup) mute.getParent()).removeView(mute);
            }
            setup.addView(mute, setup.indexOfChild(pictureCard) + 1, below(10));
            // At the top, under the game or the stream in hand.
            top.addView(watching, below(8));
            into(result, status);
        }
    }

    private LinearLayout.LayoutParams below(int above) {
        LinearLayout.LayoutParams at = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        at.topMargin = look.dp(above);
        return at;
    }

    private void into(LinearLayout to, View... views) {
        for (View view : views) {
            if (view.getParent() != null) {
                ((ViewGroup) view.getParent()).removeView(view);
            }
            look.add(to, view, 8);
        }
    }

    private LinearLayout sign() {
        sign = look.column();
        sign.setPadding(look.dp(12), look.dp(10), look.dp(12), look.dp(14));
        air = look.add(sign, look.head("", 40, 0xffffffff), 0);
        air.setGravity(Gravity.CENTER);
        air.setFontFeatureSettings("tnum");
        under = look.add(sign, look.text("", 16, 0xffffffff), 0);
        under.setGravity(Gravity.CENTER);
        under.setAccessibilityLiveRegion(View.ACCESSIBILITY_LIVE_REGION_POLITE);
        sign.setVisibility(View.GONE);
        return sign;
    }

    private Button themeButton() {
        Button swap = look.button(getString(look.sun ? R.string.dark : R.string.sun), Look.Kind.PLAIN, v -> Look.swap(this));
        swap.setContentDescription(getString(look.sun ? R.string.dark_says : R.string.sun_says));
        swap.setTextSize(15);
        swap.setMinHeight(look.dp(48));
        swap.setMinimumHeight(look.dp(48));
        return swap;
    }

    private LinearLayout foot() {
        LinearLayout foot = look.column();
        foot.setPadding(look.dp(16), look.dp(6), look.dp(16), look.dp(12));
        still = look.add(foot, look.text("", 14, look.quiet), 0);
        still.setGravity(Gravity.CENTER);
        LinearLayout row = look.row();
        lock = look.button(getString(R.string.lock), Look.Kind.PLAIN, v -> locked.setVisibility(View.VISIBLE));
        LinearLayout.LayoutParams left = new LinearLayout.LayoutParams(0, look.dp(64), 2);
        left.rightMargin = look.dp(10);
        row.addView(lock, left);
        button = look.button("", Look.Kind.MAIN, v -> tapped());
        button.setTypeface(Look.condensed());
        row.addView(button, new LinearLayout.LayoutParams(0, look.dp(64), 3));
        look.add(foot, row, 4);
        return foot;
    }

    /** Over the controls, so that a phone in a pocket or a hand changes nothing. The sign stays in sight. */
    private LinearLayout lockScreen() {
        locked = look.column();
        locked.setGravity(Gravity.CENTER);
        locked.setPadding(look.dp(32), look.dp(32), look.dp(32), look.dp(32));
        locked.setBackgroundColor(look.background);
        locked.setClickable(true);
        TextView name = look.add(locked, look.head(getString(R.string.locked), 28, look.text), 0);
        name.setGravity(Gravity.CENTER);
        lockedStatus = look.add(locked, look.text("", 16, look.quiet), 10);
        lockedStatus.setGravity(Gravity.CENTER);
        Button unlock = look.add(locked, look.button(getString(R.string.unlock), Look.Kind.OUTLINE, null), 32);
        unlock.setOnLongClickListener(v -> {
            locked.setVisibility(View.GONE);
            return true;
        });
        locked.setVisibility(View.GONE);
        return locked;
    }

    @Override
    protected void onActivityResult(int request, int result, Intent data) {
        if (request == GoogleAccess.PICK) {
            GoogleAccess.answered(this, data);
            render();
        } else if (result == RESULT_OK && data != null && SendService.job == null) {
            split(data.getBooleanExtra(RouterActivity.SPLIT, true));
        }
    }

    @Override
    protected void onNewIntent(Intent intent) {
        super.onNewIntent(intent);
        fromDeveloper(intent);
    }

    /**
     * What was typed and ticked last time. The stream key is kept encrypted, see `Vault`; the camera password is not kept.
     */
    private void restore() {
        restoring = true;
        putBack();
        restoring = false;
    }

    private void putBack() {
        SharedPreferences saved = getSharedPreferences("settings", MODE_PRIVATE);
        camera.setText(saved.getString("camera", ""));
        user.setText(saved.getString("user", "admin"));
        password.setText(cameraPassword);
        destination.setText(new Vault(this).get(Vault.STREAM));
        watchPage.setText(saved.getString("watch", ""));
        // An earlier test build could sign in with Google. What it noted down is dropped, key by key: the file also holds
        // what `GoogleAccess` keeps now.
        getSharedPreferences("youtube", MODE_PRIVATE).edit().remove("account").remove("video").remove("for").apply();
        cut.setChecked(saved.getBoolean("cut", true));
        split(saved.getBoolean("split", true));
        if (FieldView.POINTS.isEmpty() && System.currentTimeMillis() - saved.getLong("marked", 0) < FIELD_KEPT_MS) {
            String[] marks = saved.getString("field", "").split(" ");
            for (int i = 0; marks.length == 2 * Outline.POINTS && i < marks.length; i += 2) {
                FieldView.POINTS.add(new double[] {Double.parseDouble(marks[i]), Double.parseDouble(marks[i + 1])});
            }
        }
        // A running stream knows better than what was saved.
        if (SendService.job != null) {
            follow.setChecked(SendService.VIEW.following());
        } else {
            straight.setChecked(saved.getBoolean("straighten", straight.isChecked()));
            tilt.setProgress(saved.getInt("tilt", tilt.getProgress()));
            follow.setChecked(saved.getBoolean("follow", false));
            SendService.VIEW.lookAt(saved.getFloat("lookX", 0.5f), saved.getFloat("lookY", 0.5f), saved.getFloat("lookZoom", 0));
            showLook();
        }
        tellPoints();
    }

    private void keep() {
        SharedPreferences.Editor editor = getSharedPreferences("settings", MODE_PRIVATE).edit()
                // A name and password written into the address are not kept either.
                .putString("camera", camera.getText().toString().replaceFirst("//[^/@]*@", "//"))
                .putString("user", user.getText().toString())
                .putString("watch", watchPage.getText().toString())
                .putBoolean("cut", cut.isChecked())
                .putBoolean("split", split)
                .putBoolean("follow", follow.isChecked())
                .putFloat("lookX", (float) SendService.VIEW.goal())
                .putFloat("lookY", (float) SendService.VIEW.down())
                .putFloat("lookZoom", (float) SendService.VIEW.zoom())
                .putBoolean("straighten", straight.isChecked())
                .putInt("tilt", tilt.getProgress());
        StringBuilder marks = new StringBuilder();
        for (double[] at : FieldView.points()) {
            marks.append(at[0]).append(' ').append(at[1]).append(' ');
        }
        if (!marks.toString().trim().equals(getSharedPreferences("settings", MODE_PRIVATE).getString("field", ""))) {
            editor.putString("field", marks.toString().trim()).putLong("marked", System.currentTimeMillis());
        }
        editor.apply();
        new Vault(this).put(Vault.STREAM, destination.getText().toString());
        cameraPassword = password.getText().toString();
    }

    private String loginNow() {
        return user.getText().toString().trim() + "\n" + camera.getText().toString().trim() + "\n" + password.getText().toString();
    }

    /** Whether the camera asks for a password and has not taken the one that is there. */
    private boolean passwordDue() {
        String address = camera.getText().toString().trim();
        return !address.isEmpty() && Addresses.needsPassword(address) && !loginNow().equals(takenLogin);
    }

    /** Goes on once the camera has taken the password: asks for one when there is none to try, else tries it. */
    private void checkPassword(Runnable then) {
        if (!passwordDue()) {
            then.run();
            return;
        }
        if (password.length() > 0 && !loginNow().equals(refusedLogin)) {
            tryPassword(then);
            return;
        }
        EditText typed = look.input(InputType.TYPE_TEXT_VARIATION_PASSWORD);
        look.askSecret(new AlertDialog.Builder(this).setTitle(R.string.password)
                .setNegativeButton(R.string.seam_not_now, null)
                .setPositiveButton(android.R.string.ok, (dialog, which) -> {
                    if (typed.length() > 0) {
                        password.setText(typed.getText());
                        cameraPassword = typed.getText().toString();
                        tryPassword(then);
                    }
                }), typed, R.string.secret_camera);
    }

    /**
     * Logs in to the camera's video with the password that is there. `then` runs when it is taken; it is null when nobody
     * asked, and then nothing is said.
     */
    private void tryPassword(Runnable then) {
        if (checking != null) {
            return;
        }
        String login = loginNow();
        String full = Addresses.camera(camera.getText().toString().trim(), true);
        String from = Addresses.small(full) != null ? Addresses.small(full) : full;
        RtspSource.Login with = login();
        boolean overWifi = split;
        checking = login;
        render();
        new Thread(() -> {
            Route route = SendService.toCamera(this, overWifi);
            String wrong = null;
            try (RtspSource video = new RtspSource(from, with, route)) {
                video.open();
            } catch (IOException | RuntimeException e) {
                wrong = String.valueOf(e.getMessage());
            }
            route.close();
            String failed = wrong;
            runOnUiThread(() -> {
                checking = null;
                if (isDestroyed() || !login.equals(loginNow())) {
                    return;
                }
                if (failed == null) {
                    takenLogin = login;
                    refusedLogin = "";
                    finder.taken(true);
                } else if (failed.equals(RtspSource.REFUSED)) {
                    refusedLogin = login;
                    finder.refused();
                } else {
                    unanswered = true;
                }
                render();
                if (failed == null && then != null) {
                    then.run();
                } else if (failed != null && then != null) {
                    new AlertDialog.Builder(this).setMessage(getString(R.string.password_unchecked, Setup.plain(failed)))
                            .setPositiveButton(android.R.string.ok, null).show();
                }
            });
        }, "camera password").start();
    }

    /**
     * Test builds take their settings from the developer's computer. A release build ignores them,
     * because any app on the phone could send them.
     */
    private void fromDeveloper(Intent intent) {
        if ((getApplicationInfo().flags & ApplicationInfo.FLAG_DEBUGGABLE) == 0) {
            return;
        }
        if (intent.getBooleanExtra("overLock", false) && Build.VERSION.SDK_INT >= 27) {
            setShowWhenLocked(true);
            overLock = true;
        }
        if (intent.getBooleanExtra("stop", false)) {
            SendService.end(this);
            return;
        }
        if (intent.hasExtra("testSeconds") && SendService.job == null) {
            SendService.start(this, new PhoneTest(this, intent.getIntExtra("testSeconds", 60)));
            return;
        }
        if (intent.hasExtra("lookX")) {
            SendService.VIEW.lookAt(intent.getFloatExtra("lookX", 0.5f), intent.getFloatExtra("lookY", 0.5f),
                    intent.getFloatExtra("zoom", 0));
        }
        if (intent.hasExtra("ttt")) {
            // Such as a test site; empty for the usual one.
            TttPhone.setBase(this, String.valueOf(intent.getStringExtra("ttt")));
            ttt.refresh();
        }
        if (intent.getBooleanExtra("google", false)) {
            // Google's permission sheet by itself, to try it without a Team Tech Tools account.
            GoogleAccess.ask(this, () -> {
                android.util.Log.i("SoccerCamLive", "Google: allowed=" + GoogleAccess.allowed(this) + " " + GoogleAccess.failed());
                render();
            });
        }
        webPort = intent.getIntExtra("webPort", webPort);
        String from = intent.getStringExtra("camera");
        String to = intent.getStringExtra("destination");
        int helper = intent.getIntExtra("loginHelper", 0);
        String small = intent.getStringExtra("small");
        float[] outline = intent.getFloatArrayExtra("outline");
        if (small != null && outline == null && helper > 0) {
            restoring = true;
            follow.setChecked(true);
            restoring = false;
            fetchField(small, Logins.helper(helper), intent.getBooleanExtra("split", false), intent.getBooleanExtra("keep", false));
            return;
        }
        if (from != null && to != null && helper > 0 && SendService.job == null) {
            boolean overWifi = intent.getBooleanExtra("split", false);
            Relay relay = SendService.relay(this, from, to, Logins.helper(helper), intent.getBooleanExtra("cut", false), overWifi);
            if (small != null) {
                double[][] points = new double[outline.length / 2][];
                for (int i = 0; i < points.length; i++) {
                    points[i] = new double[] {outline[2 * i], outline[2 * i + 1]};
                }
                restoring = true;
                follow.setChecked(true);
                restoring = false;
                SendService.following(this, relay, small, Logins.helper(helper), overWifi, Outline.field(points));
            }
            SendService.start(this, relay);
        }
    }

    private void split(boolean mobile) {
        split = mobile;
        look.kind(mobileData, mobile ? Look.Kind.MAIN : Look.Kind.PLAIN);
        look.kind(placeWifi, mobile ? Look.Kind.PLAIN : Look.Kind.MAIN);
        mobileData.setSelected(mobile);
        placeWifi.setSelected(!mobile);
        internetHow.setText(mobile ? R.string.internet_mobile_how : R.string.internet_wifi_how);
    }

    private Switch toggle(int label) {
        Switch box = new Switch(this);
        box.setText(label);
        box.setTextSize(17);
        box.setTextColor(look.text);
        box.setMinHeight(look.dp(48));
        box.setSaveEnabled(false);
        return box;
    }

    private SeekBar bar(int max, int value) {
        SeekBar bar = new SeekBar(this);
        bar.setId(View.generateViewId());
        bar.setMax(max);
        bar.setProgress(value);
        bar.setSaveEnabled(false);
        bar.setMinimumHeight(look.dp(48));
        bar.setPadding(look.dp(16), look.dp(12), look.dp(16), look.dp(12));
        return bar;
    }

    private SeekBar slider(LinearLayout part, int label, int low, int high, int value) {
        TextView text = look.add(part, look.text(getString(label), 14, look.quiet), 0);
        SeekBar bar = look.add(part, bar(100, value), 0);
        text.setLabelFor(bar.getId());
        LinearLayout ends = look.row();
        ends.addView(look.text(getString(low), 13, look.quiet), new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1));
        ends.addView(look.text(getString(high), 13, look.quiet));
        look.add(part, ends, 0);
        bar.setOnSeekBarChangeListener(new SeekBar.OnSeekBarChangeListener() {
            @Override
            public void onProgressChanged(SeekBar b, int now, boolean byHand) {
                if (byHand && b == zoom && follow.isChecked()) {
                    // It goes on following, as wide as the person wants; closer than the middle it would lose the play.
                    Relay.CutSettings view = SendService.VIEW;
                    view.lookAt(view.goal(), view.down(), Math.min(0, now / 50.0 - 1));
                    b.setProgress(Math.min(50, now));
                } else if (byHand) {
                    // First the view is taken over as it is; then only what this slider is for changes.
                    follow.setChecked(false);
                    b.setProgress(now);
                    Relay.CutSettings view = SendService.VIEW;
                    view.following(false);
                    view.lookAt(b == pan ? now / 100.0 : view.goal(), view.down(), b == zoom ? now / 50.0 - 1 : view.zoom());
                }
            }

            @Override
            public void onStartTrackingTouch(SeekBar b) {}

            @Override
            public void onStopTrackingTouch(SeekBar b) {}
        });
        return bar;
    }

    /** Whether a panorama is straightened, and how far the camera looks down. Both also act during a stream. */
    private LinearLayout straighten() {
        LinearLayout part = look.column();
        straight = look.add(part, toggle(R.string.straighten), 0);
        straight.setChecked(SendService.VIEW.straighten);
        TextView text = look.add(part, look.text(getString(R.string.tilt, SendService.VIEW.tilt), 14, look.quiet), 8);
        tilt = look.add(part, bar(Dewarp.MAX_TILT, SendService.VIEW.tilt), 0);
        tilt.setEnabled(straight.isChecked());
        text.setLabelFor(tilt.getId());
        tilt.setOnSeekBarChangeListener(new SeekBar.OnSeekBarChangeListener() {
            @Override
            public void onProgressChanged(SeekBar b, int now, boolean byHand) {
                SendService.VIEW.tilt = now;
                text.setText(getString(R.string.tilt, now));
            }

            @Override
            public void onStartTrackingTouch(SeekBar b) {}

            @Override
            public void onStopTrackingTouch(SeekBar b) {}
        });
        straight.setOnCheckedChangeListener((box, on) -> {
            SendService.VIEW.straighten = on;
            tilt.setEnabled(on);
        });
        return part;
    }

    /** Sets the two sliders to where the view is. */
    private void showLook() {
        // Null while the screen is still being built.
        if (zoom != null) {
            pan.setProgress((int) Math.round(SendService.VIEW.goal() * 100));
            zoom.setProgress(follow.isChecked() ? Math.min(50, zoomAt()) : zoomAt());
        }
    }

    /** The zoom slider's place: its middle is the widest view that fills the screen. */
    private static int zoomAt() {
        return (int) Math.round(SendService.VIEW.zoom() * 50 + 50);
    }

    private void askForNotifications() {
        if (Build.VERSION.SDK_INT >= 33) {
            requestPermissions(new String[] {"android.permission.POST_NOTIFICATIONS"}, 1);
        }
    }

    private void startOrStop() {
        if (SendService.job != null) {
            // Ended by the person: whatever comes next is another stream.
            getSharedPreferences("settings", MODE_PRIVATE).edit().remove("fieldStream").apply();
            SendService.end(this);
            render();
            return;
        }
        String from = Addresses.camera(camera.getText().toString().trim(), cut.isChecked());
        boolean following = follow.isChecked() && cut.isChecked();
        if (from.isEmpty()) {
            say(R.string.missing);
            return;
        }
        if (following && Addresses.small(from) == null) {
            say(R.string.no_small);
            return;
        }
        TttPhone.expire(this);
        String to = Addresses.destination(destination.getText().toString().trim());
        TttPhone.Chosen made = made();
        // Back from the network: only a screen that is in front may start the stream.
        Runnable goOn = () -> {
            if (resumed && SendService.job == null && missing() == null) {
                startOrStop();
            }
        };
        if (made != null) {
            to = TttPhone.ingest(made);
            if (to == null) {
                ttt.fetchAddress(goOn);
                return;
            }
        } else if (to.isEmpty()) {
            ttt.create(goOn);
            return;
        }
        if (!scoreReady(made)) {
            return;
        }
        askForNotifications();
        if (!following) {
            // The view stays as the person left it.
            SendService.VIEW.following(false);
        }
        // An outline that nobody has looked at for this stream is not used.
        boolean marked = fieldReady();
        noPicture = null;
        marking = false;
        Relay relay = SendService.relay(this, from, to, login(), cut.isChecked(), split);
        SendService.start(this, following ? SendService.following(this, relay, Addresses.small(from), login(), split,
                marked ? Outline.field(FieldView.points()) : Outline.whole()) : relay, made == null ? null : made.id);
        SendService.typed = camera.getText().toString().trim();
        SendService.outlined = following && marked;
        getSharedPreferences("settings", MODE_PRIVATE).edit()
                .putString("fieldStream", following && marked && made != null ? made.id : "").apply();
        render();
    }

    private static long clock() {
        return android.os.SystemClock.elapsedRealtime();
    }

    /** The person has set the outline on a live picture, or said that it fits. */
    private void fieldSet() {
        Outline.checkedMs = clock();
        SharedPreferences.Editor editor = getSharedPreferences("settings", MODE_PRIVATE).edit()
                .putLong("marked", System.currentTimeMillis());
        Relay relay = SendService.live();
        if (relay != null) {
            SendService.outline(relay, Outline.field(FieldView.points()));
            TttPhone.Chosen made = made();
            editor.putString("fieldStream", made == null ? "" : made.id);
        }
        editor.apply();
        tellPoints();
        render();
    }

    /** Whether the outline was set or checked for this stream. One that broke off goes on with the outline it had. */
    private boolean fieldReady() {
        if (!Outline.possible(FieldView.points())) {
            return false;
        }
        if (SendService.live() != null) {
            return SendService.outlined;
        }
        TttPhone.Chosen made = made();
        boolean same = made != null && made.wentLive
                && made.id.equals(getSharedPreferences("settings", MODE_PRIVATE).getString("fieldStream", ""));
        return same || Outline.recent(Outline.checkedMs, clock());
    }

    /** A new picture from the camera to set the field on; `keep` leaves the last outline on it, to be checked. */
    private void askField(boolean keep) {
        if (SendService.live() != null) {
            marking = true;
            fetchField(keep);
            return;
        }
        checkPassword(() -> fetchField(keep));
    }

    /** Why what was tapped can't be done, where it can't be missed. */
    private void say(int what) {
        new AlertDialog.Builder(this).setMessage(what).setPositiveButton(android.R.string.ok, null).show();
    }

    /** The big button at the bottom. */
    private void tapped() {
        Job job = SendService.job;
        if (job == null) {
            Setup.Need need = missing();
            if (need == null) {
                goLive();
            } else {
                take(need);
            }
            return;
        }
        // With viewers watching, one stray tap must not end it. A second tap while finishing ends at once, as before.
        Job.Air now = job.air();
        if (job.finishing() || (now != Job.Air.LIVE && now != Job.Air.RECONNECTING)) {
            startOrStop();
            return;
        }
        new AlertDialog.Builder(this).setTitle(R.string.stop_ask).setMessage(R.string.stop_ask_what)
                .setNegativeButton(R.string.keep_streaming, null)
                .setPositiveButton(R.string.stop, (dialog, which) -> {
                    if (SendService.job == job) {
                        startOrStop();
                    }
                }).show();
    }

    /** Starts the stream; a new one for a game that was already streamed only when the person says so. */
    private void goLive() {
        Ttt.Game game = made() == null && !keyed() ? TttPanel.shownGame() : null;
        if (game == null || !TttPhone.streamed(this, game.gameId)) {
            startOrStop();
            return;
        }
        new AlertDialog.Builder(this).setMessage(R.string.again_ask)
                .setNegativeButton(R.string.again_other, (dialog, which) -> ttt.pickGame())
                .setPositiveButton(R.string.again_yes, (dialog, which) -> {
                    if (SendService.job == null && missing() == null) {
                        startOrStop();
                    }
                }).show();
    }

    /** Does what the bottom button says. */
    private void take(Setup.Need need) {
        switch (need) {
            case SIGN_IN:
                ttt.signIn();
                break;
            case CAMERA:
                showCard(cameraCard);
                finder.find();
                break;
            case SILENT:
                showCard(cameraCard);
                looking = true;
                probedAt = 0;
                tried = "";
                finder.check();
                render();
                break;
            case PASSWORD:
                showCard(cameraCard);
                checkPassword(this::render);
                break;
            case STREAM:
                showKey();
                break;
            case AGAIN:
                ttt.again();
                break;
            case SET_UP:
                ttt.openSetUp();
                break;
            case GOOGLE:
                ttt.allowGoogle();
                break;
            default:
                break;
        }
    }

    private void showCard(Card card) {
        card.open(true);
        scroll.post(() -> scroll.smoothScrollTo(0, card.getTop()));
    }

    /** Nobody is signed in and there is no stream key: that comes before everything. */
    private boolean signInDue() {
        return !TttPhone.signedIn(this) && !keyed() && made() == null;
    }

    /** What the YouTube side still asks for. A pasted key asks for nothing. */
    private Setup.Need streamDue() {
        if (keyed() && made() == null) {
            return null;
        }
        return TttPhone.signedIn(this) ? ttt.need() : null;
    }

    private boolean silent() {
        return misses >= 2 && probed.equals(camera.getText().toString().trim());
    }

    private boolean answered() {
        return probedAt > 0 && misses == 0 && !probed.isEmpty() && probed.equals(camera.getText().toString().trim());
    }

    private Setup.Need missing() {
        return Setup.missing(signInDue(), camera.getText().toString(), silent(), passwordDue(), streamDue());
    }

    /** Opens a connection to the camera's video, only to see whether it answers. */
    private void probe(String address) {
        if (!address.equals(probed)) {
            probed = address;
            misses = 0;
            probedAt = 0;
        }
        if (address.isEmpty() || probing || fetching || checking != null
                || android.os.SystemClock.elapsedRealtime() - probedAt < PROBE_MS) {
            return;
        }
        java.net.URI at;
        try {
            at = java.net.URI.create(Addresses.camera(address, true));
        } catch (IllegalArgumentException e) {
            return;
        }
        String host = at.getHost();
        int port = at.getPort() < 0 ? 554 : at.getPort();
        if (host == null) {
            return;
        }
        probing = true;
        boolean overWifi = split;
        new Thread(() -> {
            boolean there = false;
            Route route = null;
            try {
                route = SendService.toCamera(this, overWifi);
                route.connect(host, port, 3_000).close();
                there = true;
            } catch (IOException | RuntimeException e) {
                // Counted below.
            }
            if (route != null) {
                route.close();
            }
            boolean answered = there;
            runOnUiThread(() -> {
                probing = false;
                probedAt = android.os.SystemClock.elapsedRealtime();
                looking = false;
                if (isDestroyed() || !address.equals(probed)) {
                    return;
                }
                if (answered && (misses >= 2 || unanswered)) {
                    tried = "";
                    unanswered = false;
                }
                misses = answered ? 0 : misses + 1;
                render();
            });
        }, "camera answers").start();
    }

    /** Whether the phone has a way to the internet, over any of its networks. */
    @SuppressWarnings("deprecation")
    private boolean online() {
        android.net.ConnectivityManager networks = getSystemService(android.net.ConnectivityManager.class);
        for (android.net.Network one : networks.getAllNetworks()) {
            android.net.NetworkCapabilities can = networks.getNetworkCapabilities(one);
            if (can != null && can.hasCapability(android.net.NetworkCapabilities.NET_CAPABILITY_INTERNET)
                    && can.hasCapability(android.net.NetworkCapabilities.NET_CAPABILITY_VALIDATED)) {
                return true;
            }
        }
        return false;
    }

    private void lineUp() {
        String host = Addresses.host(camera.getText().toString().trim());
        if (host.isEmpty()) {
            say(R.string.seam_missing);
            return;
        }
        checkPassword(() -> {
            if (password.length() == 0) {
                say(R.string.seam_missing);
                return;
            }
            SeamActivity.target = new SeamActivity.Target(host, webPort, user.getText().toString().trim(),
                    password.getText().toString(), split);
            startActivity(new Intent(this, SeamActivity.class));
        });
    }

    private RtspSource.Login login() {
        return Logins.password(user.getText().toString().trim(), password.getText().toString());
    }

    /** Gets one picture from the camera's small stream, to tap the field on. */
    private void fetchField(boolean keep) {
        boolean live = SendService.live() != null;
        String from = Addresses.small(Addresses.camera(live ? SendService.typed : camera.getText().toString().trim(), true));
        if (from == null) {
            noPicture = getString(R.string.no_small);
            tellPoints();
            return;
        }
        fetchField(from, live ? SendService.login : login(), live ? SendService.split : split, keep);
    }

    private void fetchField(String from, RtspSource.Login login, boolean overWifi, boolean keep) {
        if (fetching) {
            return;
        }
        fetching = true;
        noPicture = null;
        tellPoints();
        new Thread(() -> {
            Route route = SendService.toCamera(this, overWifi);
            String[] wrong = new String[1];
            try {
                SmallStream.read(new RtspSource(from, login, route), new Scout.Pictures() {
                    @Override
                    public boolean wanted(long timeMs) {
                        return true;
                    }

                    @Override
                    public boolean picture(java.nio.ByteBuffer brightness, int stride, int width, int height, long timeMs) {
                        byte[] grey = Shrink.grey(brightness, stride, width, height, width, height);
                        int[] colors = new int[grey.length];
                        for (int i = 0; i < colors.length; i++) {
                            colors[i] = 0xff000000 | (grey[i] & 255) * 0x010101;
                        }
                        FieldView.picture = android.graphics.Bitmap.createBitmap(colors, width, height, android.graphics.Bitmap.Config.ARGB_8888);
                        return false;
                    }
                });
            } catch (java.io.IOException | RuntimeException e) {
                wrong[0] = getString(R.string.no_picture, Setup.plain(String.valueOf(e.getMessage())));
            }
            route.close();
            fetching = false;
            runOnUiThread(() -> {
                // Only a new picture makes the old marks wrong.
                if (wrong[0] == null) {
                    Outline.checkedMs = 0;
                    FieldView.takenMs = clock();
                    FieldView.old = keep && Outline.possible(FieldView.points());
                    if (!FieldView.old) {
                        FieldView.POINTS.clear();
                    }
                }
                noPicture = wrong[0];
                field.requestLayout();
                field.invalidate();
                tellPoints();
                render();
            });
        }, "field picture").start();
    }

    /** Which point comes next, or that the field is ready. */
    private void tellPoints() {
        boolean streaming = SendService.live() != null;
        boolean follows = follow.isChecked() && (!streaming || cut.isChecked());
        int shown = follows && (!streaming || marking) ? View.VISIBLE : View.GONE;
        hint.setVisibility(shown);
        field.setVisibility(shown);
        show.setVisibility(follows ? View.VISIBLE : View.GONE);
        markDone.setVisibility(streaming ? shown : View.GONE);
        say(markDone, getString(fieldReady() ? R.string.done : R.string.seam_not_now));
        int next = FieldView.POINTS.size();
        boolean possible = Outline.possible(FieldView.points());
        boolean ready = fieldReady();
        boolean live = Outline.recent(FieldView.takenMs, clock());
        fits.setVisibility(shown == View.VISIBLE && possible && live && !ready && !fetching ? View.VISIBLE : View.GONE);
        say(show, getString(streaming && !marking ? ready ? R.string.field_change : R.string.field_set : live || ready ? R.string.field_again : possible ? R.string.field_check : R.string.show_field));
        say(hint, fetching ? getString(R.string.fetching) : noPicture != null ? noPicture : ready ? getString(R.string.field_ready)
                : !live ? getString(possible ? R.string.field_kept : R.string.point_the_camera)
                : next < Outline.POINTS ? getString(R.string.tap_next, next + 1, getResources().getStringArray(R.array.field_points)[next])
                : getString(possible ? R.string.field_fits_ask : R.string.field_wrong));
    }

    /** Only when it changes: this runs every second. */
    private static void say(TextView where, String what) {
        if (!what.contentEquals(where.getText())) {
            where.setText(what);
        }
    }

    @Override
    protected void onResume() {
        super.onResume();
        handler.post(ticker);
        // The camera may have been switched on meanwhile.
        tried = "";
        probedAt = 0;
        resumed = true;
        if (SendService.job == null) {
            TttPhone.expire(this);
            finder.check();
            ttt.refresh();
        }
    }

    @Override
    protected void onPause() {
        super.onPause();
        resumed = false;
        handler.removeCallbacksAndMessages(null);
        keep();
    }

    private final Runnable ticker = this::tick;

    private void tick() {
        // Only the tick itself: what `render` posts, such as a password check, must still run.
        handler.removeCallbacks(ticker);
        render();
        handler.postDelayed(ticker, 1_000);
    }

    /** Everything on the screen that follows from what is typed and from what the running job says. */
    private void render() {
        // Switches report changes while the screen is still being built.
        if (button == null) {
            return;
        }
        Job job = SendService.job;
        if (job instanceof PhoneTest) {
            tested = job;
        } else if (job != null) {
            shown = job;
        }
        if (shown != null) {
            status.setText(Setup.plain(shown.text()));
        }
        if (tested != null) {
            testResult.setText(tested.text());
        } else if (testResult.length() == 0 && PhoneTest.file(this).exists()) {
            try {
                testResult.setText(new String(java.nio.file.Files.readAllBytes(PhoneTest.file(this).toPath()),
                        java.nio.charset.StandardCharsets.UTF_8));
            } catch (java.io.IOException e) {
                testResult.setText(R.string.unreadable);
            }
        }
        boolean streaming = job != null && !(job instanceof PhoneTest) && !job.finished();
        if (streaming != onAir) {
            onAir = streaming;
            arrange(streaming);
            settingsDuringStream(streaming);
            showSettings(false);
            setup.setVisibility(streaming ? View.GONE : View.VISIBLE);
            footer.setVisibility(View.VISIBLE);
            live.setVisibility(streaming ? View.VISIBLE : View.GONE);
            title.setVisibility(streaming ? View.GONE : View.VISIBLE);
            locked.setVisibility(View.GONE);
            scroll.scrollTo(0, 0);
        }
        showSign(job != null ? job : shown);
        if (streaming) {
            showLive(job);
        } else {
            showSetup();
        }
        showButton(job);
    }

    private void showSign(Job job) {
        Job.Air now = job == null ? Job.Air.NONE : job.air();
        sign.setVisibility(now == Job.Air.NONE ? View.GONE : View.VISIBLE);
        if (now == Job.Air.NONE) {
            return;
        }
        boolean on = now == Job.Air.LIVE;
        boolean failed = now == Job.Air.FAILED;
        air.setText(on ? getString(R.string.air_live, android.text.format.DateUtils.formatElapsedTime(job.airMs() / 1_000))
                : getString(now == Job.Air.STARTING ? R.string.head_starting
                        : failed ? R.string.head_failed : R.string.head_reconnecting));
        air.setTextSize(on ? 44 : 32);
        int says = job.finishing() ? R.string.under_finishing : on ? R.string.under_live
                : now == Job.Air.STARTING ? R.string.under_starting : failed ? R.string.under_failed : R.string.under_reconnecting;
        under.setText(Relay.silent && !failed ? getString(R.string.and_mute, getString(says)) : getString(says));
        int ink = on || failed ? 0xffffffff : 0xff000000;
        air.setTextColor(ink);
        under.setTextColor(ink);
        sign.setBackgroundColor(getColor(on ? R.color.live : failed ? R.color.off : R.color.waiting));
    }

    private void showLive(Job job) {
        Relay relay = (Relay) job;
        boolean failed = relay.takeChangeFailed();
        // Also when the change was undone because the camera did not answer.
        if (cut.isChecked() != SendService.closeUp(relay)) {
            restoring = true;
            cut.setChecked(SendService.closeUp(relay));
            restoring = false;
        }
        if (failed) {
            say(R.string.cut_failed);
        }
        int close = cut.isChecked() ? View.VISIBLE : View.GONE;
        for (View part : new View[] {followRow, panPart, zoomPart, tunePart}) {
            part.setVisibility(close);
        }
        // Dimmed while the app points the view: moving it takes over.
        panPart.setAlpha(follow.isChecked() ? 0.5f : 1);
        if (!field.touched()) {
            tellPoints();
        }
        showScore();
        Job.Reading now = job.reading();
        if (now == null) {
            return;
        }
        Setup.Link from = Setup.link(now.camera);
        Setup.Link to = Setup.link(now.internet);
        tile(tiles[0], from, getString(R.string.tile_ok));
        tile(tiles[1], to, getString(now.mobile ? R.string.tile_mobile : R.string.wifi));
        tiles[2].setText(Setup.data(now.bytes));
        StringBuilder wrong = new StringBuilder();
        if (from == Setup.Link.LOST) {
            wrong.append(getString(R.string.tile_camera)).append(": ").append(now.camera);
        }
        if (to == Setup.Link.LOST) {
            wrong.append(wrong.length() == 0 ? "" : "\n").append(getString(R.string.tile_internet)).append(": ").append(now.internet);
        }
        if (now.late) {
            wrong.append(wrong.length() == 0 ? "" : "\n").append(getString(R.string.late));
        }
        if (now.slow) {
            wrong.append(wrong.length() == 0 ? "" : "\n").append(getString(R.string.slow));
        }
        note.setVisibility(wrong.length() == 0 ? View.GONE : View.VISIBLE);
        String plain = Setup.plain(wrong.toString());
        if (!plain.contentEquals(note.getText())) {
            note.setText(plain);
        }
        lockedStatus.setText(getString(R.string.locked_status, tiles[0].getText(), tiles[1].getText(), tiles[2].getText()));
    }

    private void tile(TextView tile, Setup.Link link, String fine) {
        tile.setText(link == Setup.Link.OK ? fine : getString(link == Setup.Link.LOST ? R.string.tile_lost
                : link == Setup.Link.OFF ? R.string.tile_off : R.string.tile_wait));
        tile.setTextColor(link == Setup.Link.OK ? look.ok : link == Setup.Link.LOST ? look.warn : look.quiet);
    }

    private void showSetup() {
        String from = camera.getText().toString().trim();
        TttPhone.Chosen made = made();
        SharedPreferences settled = getSharedPreferences("settings", MODE_PRIVATE);
        if (SendService.job == null && settled.getBoolean("watchDone", false)) {
            settled.edit().remove("watchDone").remove("watch").apply();
            watchPage.setText("");
        }
        ttt.render();
        boolean signedIn = TttPhone.signedIn(this);
        poweredBy.setVisibility(signedIn ? View.VISIBLE : View.GONE);
        useKey.setVisibility(!signedIn && !keyed() && made == null ? View.VISIBLE : View.GONE);
        signOutTtt.setVisibility(signedIn ? View.VISIBLE : View.GONE);
        signOutGoogle.setVisibility(GoogleAccess.allowed(this) ? View.VISIBLE : View.GONE);
        dropKey.setVisibility(keyed() ? View.VISIBLE : View.GONE);
        if (SendService.job == null) {
            probe(from);
        }
        // The Internet card is on the setup only when there is something to do about it; else it is in Settings.
        boolean noInternet = !online();
        finder.saved(ttt.options() == null ? java.util.Collections.emptyList() : ttt.options().cameras);
        Job.Reading failed = shown != null && shown.air() == Job.Air.FAILED ? shown.reading() : null;
        boolean badCamera = failed != null && Setup.link(failed.camera) == Setup.Link.LOST;
        boolean badInternet = failed != null && Setup.link(failed.internet) == Setup.Link.LOST;
        if (failed != null && told != shown) {
            told = shown;
            cameraCard.open(badCamera);
            internetCard.open(badInternet);
            probedAt = 0;
            if (badCamera) {
                finder.check();
            }
        }

        // By name, never by address.
        String name = finder.name(from).isEmpty() ? getString(R.string.camera_typed) : finder.name(from);
        boolean due = passwordDue();
        // A password that was filled in, or typed and left, is tried without a tap; each one once.
        if (due && password.length() > 0 && SendService.job == null && checking == null && !password.hasFocus()
                && !camera.hasFocus() && !loginNow().equals(tried)) {
            tried = loginNow();
            // Not from in here: it redraws the screen itself.
            handler.post(() -> {
                if (passwordDue()) {
                    tryPassword(null);
                }
            });
        }
        boolean no = due && loginNow().equals(refusedLogin);
        boolean silent = silent();
        cameraCard.show(badCamera || no ? Card.Mark.WRONG : from.isEmpty() || due || silent ? Card.Mark.TO_DO : Card.Mark.DONE,
                from.isEmpty() ? getString(R.string.camera_none) : silent ? getString(R.string.camera_silent, name) : !due ? name
                        : getString(loginNow().equals(checking) ? R.string.camera_checking : no ? R.string.camera_refused
                                : password.length() == 0 ? R.string.camera_asks : R.string.camera_unchecked, name));
        // With a camera in hand the card is about that one; the ways to another are behind "Switch camera".
        boolean others = from.isEmpty() || switching;
        finder.offer(others, from.isEmpty());
        typingPart.setVisibility(others ? View.VISIBLE : View.GONE);
        switchCamera.setVisibility(others ? View.GONE : View.VISIBLE);
        keepCamera.setVisibility(others && !from.isEmpty() ? View.VISIBLE : View.GONE);
        passwordPart.setVisibility(others || due ? View.VISIBLE : View.GONE);
        cameraCard.need(from.isEmpty() || due || silent || badCamera, !switching);
        LinearLayout place = noInternet || badInternet ? setup : settings;
        if (internetCard.getParent() != place) {
            ((ViewGroup) internetCard.getParent()).removeView(internetCard);
            if (place == setup) {
                setup.addView(internetCard, setup.indexOfChild(cameraCard) + 1, below(10));
            } else {
                look.add(settings, internetCard, 14);
            }
        }
        internetCard.need(noInternet, false);
        internetCard.show(badInternet || noInternet ? Card.Mark.WRONG : Card.Mark.DONE,
                getString(noInternet ? R.string.internet_none : split ? R.string.internet_mobile : R.string.internet_wifi));
        // A picture that was looked at too long ago no longer counts.
        if (!field.touched()) {
            tellPoints();
        }
        boolean marked = fieldReady();
        boolean following = follow.isChecked() && cut.isChecked();
        pictureCard.show(following && !marked ? Card.Mark.TO_DO : Card.Mark.DONE, getString(!cut.isChecked() ? R.string.picture_full
                : !follow.isChecked() ? R.string.picture_hand : marked ? R.string.picture_follow
                : Outline.possible(FieldView.points()) ? R.string.picture_check : R.string.picture_mark));
        pictureCard.need(following && !marked, false);
        // Setting up a stream: as soon as the camera answers, its picture is there to mark the field on. Once.
        if (following && !marked && FieldView.takenMs == 0 && noPicture == null && !fetching && SendService.job == null
                && answered() && !passwordDue()) {
            fetchField(true);
        }
        String verdict = Setup.verdict(testResult.getText().toString());
        toolsCard.show(Card.Mark.NONE, verdict.isEmpty() ? getString(R.string.tools_what) : getString(R.string.tools_tested, verdict));
        testResult.setVisibility(testResult.length() == 0 ? View.GONE : View.VISIBLE);

        followRow.setVisibility(View.VISIBLE);
        panPart.setVisibility(View.VISIBLE);
        zoomPart.setVisibility(View.VISIBLE);
        panPart.setAlpha(1);
        tunePart.setVisibility(View.VISIBLE);
        resultName.setVisibility(shown instanceof Relay && failed == null ? View.VISIBLE : View.GONE);
        result.setVisibility(status.length() == 0 ? View.GONE : View.VISIBLE);
        result.setBackground(look.box(look.card, failed != null ? look.danger : look.line, 12));
    }

    private void showButton(Job job) {
        watching.setVisibility(watchLink() == null ? View.GONE : View.VISIBLE);
        test.setEnabled(job == null);
        lock.setVisibility(onAir ? View.VISIBLE : View.GONE);
        still.setVisibility(job == null ? View.VISIBLE : View.GONE);
        Setup.Need need = missing();
        int label;
        Look.Kind kind;
        if (job instanceof PhoneTest) {
            label = R.string.stop_test;
            kind = Look.Kind.OUTLINE;
        } else if (job != null) {
            label = job.finishing() ? R.string.finishing : R.string.stop;
            kind = Look.Kind.STOP;
        } else if (need != null) {
            label = need == Setup.Need.SIGN_IN ? R.string.ttt_sign_in
                    : need == Setup.Need.CAMERA ? R.string.go_camera
                    : need == Setup.Need.SILENT ? looking ? R.string.go_looking : R.string.go_silent
                    : need == Setup.Need.PASSWORD ? checking != null ? R.string.go_checking : R.string.go_password
                    : need == Setup.Need.STREAM ? R.string.go_stream
                    : need == Setup.Need.ASKING ? R.string.ttt_asking
                    : need == Setup.Need.AGAIN ? R.string.go_ask_again
                    : need == Setup.Need.SET_UP ? R.string.ttt_set_up
                    : R.string.youtube_sign_in;
            kind = Look.Kind.OUTLINE;
        } else if (ttt.making()) {
            label = R.string.go_making;
            kind = Look.Kind.OUTLINE;
        } else {
            label = shown != null && shown.air() == Job.Air.FAILED ? R.string.go_again : R.string.start;
            kind = Look.Kind.MAIN;
        }
        // Only while there is nothing a tap could do, and the words say what is going on.
        button.setEnabled(job != null || need != Setup.Need.ASKING && !ttt.making());
        if (job == null) {
            int count = Setup.missingCount(signInDue(), camera.getText().toString(), silent(), passwordDue(), streamDue());
            boolean whole = follow.isChecked() && cut.isChecked() && !fieldReady();
            String left = count > 0 ? getString(R.string.still, count)
                    : need == null ? getString(whole ? R.string.ready_whole : R.string.ready) : "";
            still.setText(!Relay.silent ? left : left.isEmpty() ? getString(R.string.sound_off) : getString(R.string.and_mute, left));
            still.setTextColor(Relay.silent ? look.warn : look.quiet);
        }
        // Only when it changes, so that a press is not lost to the once-a-second redraw.
        if (!getString(label).contentEquals(button.getText())) {
            button.setText(label);
            button.setTextSize(job != null && job.finishing() || getString(label).length() > 24 ? 17 : 21);
            look.kind(button, kind);
        }
    }
}
