package org.soccercam.livesender;

import android.app.Activity;
import android.content.Context;
import android.content.res.ColorStateList;
import android.graphics.Typeface;
import android.graphics.drawable.GradientDrawable;
import android.graphics.drawable.RippleDrawable;
import android.text.InputType;
import android.text.method.HideReturnsTransformationMethod;
import android.text.method.PasswordTransformationMethod;
import android.view.Gravity;
import android.view.View;
import android.view.ViewGroup;
import android.view.WindowInsets;
import android.widget.Button;
import android.widget.EditText;
import android.widget.ImageButton;
import android.widget.LinearLayout;
import android.widget.TextView;

/**
 * How the app looks: the colours of docs/UI-DESIGN.md, a second set with more contrast for bright sun, and the few shapes all
 * screens are made of. Plain views and drawables, so that the app stays small.
 */
final class Look {
    enum Kind {
        /** The one thing to do next. */
        MAIN,
        /** Worth noticing, beside the main one. */
        OUTLINE,
        PLAIN,
        /** Stops the stream. */
        STOP,
        /** Cannot be taken back. */
        GRAVE
    }

    final Context context;
    final boolean sun;
    final int background;
    final int card;
    final int line;
    final int text;
    final int quiet;
    final int accent;
    final int onAccent;
    final int danger;
    final int ok;
    final int warn;

    Look(Context context) {
        this.context = context;
        sun = sun(context);
        background = color(sun ? R.color.sun_bg : R.color.dark_bg);
        card = color(sun ? R.color.sun_card : R.color.dark_card);
        line = color(sun ? R.color.sun_line : R.color.dark_line);
        text = color(sun ? R.color.sun_text : R.color.dark_text);
        quiet = color(sun ? R.color.sun_quiet : R.color.dark_quiet);
        accent = color(sun ? R.color.sun_accent : R.color.dark_accent);
        onAccent = color(sun ? R.color.sun_on_accent : R.color.dark_on_accent);
        danger = color(sun ? R.color.sun_danger : R.color.dark_danger);
        ok = color(sun ? R.color.sun_ok : R.color.dark_ok);
        warn = color(sun ? R.color.sun_warn : R.color.dark_warn);
    }

    static boolean sun(Context context) {
        return context.getSharedPreferences("look", Context.MODE_PRIVATE).getBoolean("sun", false);
    }

    /** Before `super.onCreate`: the theme, for dialogs, switches and sliders. */
    static void apply(Activity screen) {
        screen.setTheme(sun(screen) ? R.style.Sun : R.style.Dark);
    }

    /** The other look; the screen is made anew. */
    static void swap(Activity screen) {
        screen.getSharedPreferences("look", Context.MODE_PRIVATE).edit().putBoolean("sun", !sun(screen)).apply();
        screen.recreate();
    }

    /** From Android 11 on the app draws under the system's bars: keeps `root` clear of them and of the keyboard. */
    static void clearOfBars(View root) {
        if (android.os.Build.VERSION.SDK_INT >= 30) {
            root.setOnApplyWindowInsetsListener((v, insets) -> {
                android.graphics.Insets bars = insets.getInsets(
                        WindowInsets.Type.systemBars() | WindowInsets.Type.ime() | WindowInsets.Type.displayCutout());
                v.setPadding(bars.left, bars.top, bars.right, bars.bottom);
                return insets;
            });
        }
    }

    int color(int id) {
        return context.getColor(id);
    }

    int dp(float dp) {
        return Math.round(dp * context.getResources().getDisplayMetrics().density);
    }

    /** The two cards, on the video and on their buttons. */
    static final int YELLOW_CARD = 0xffffd600;
    static final int RED_CARD = 0xffe31b23;

    /** A yellow or red card in the middle of a button. */
    android.graphics.drawable.Drawable card(boolean red) {
        android.graphics.drawable.LayerDrawable card = new android.graphics.drawable.LayerDrawable(
                new android.graphics.drawable.Drawable[] {box(red ? RED_CARD : YELLOW_CARD, quiet, 3)});
        card.setLayerSize(0, dp(20), dp(28));
        card.setLayerGravity(0, android.view.Gravity.CENTER);
        return card;
    }

    GradientDrawable box(int fill, int stroke, float radius) {
        GradientDrawable box = new GradientDrawable();
        box.setColor(fill);
        box.setCornerRadius(dp(radius));
        if (stroke != 0) {
            box.setStroke(dp(1.5f), stroke);
        }
        return box;
    }

    LinearLayout column() {
        LinearLayout column = new LinearLayout(context);
        column.setOrientation(LinearLayout.VERTICAL);
        return column;
    }

    LinearLayout row() {
        LinearLayout row = new LinearLayout(context);
        row.setGravity(Gravity.CENTER_VERTICAL);
        return row;
    }

    /** Adds `view` over the whole width, this far below what is above it. */
    <T extends View> T add(LinearLayout to, T view, int above) {
        LinearLayout.LayoutParams at = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        at.topMargin = dp(above);
        to.addView(view, at);
        return view;
    }

    TextView text(CharSequence what, float size, int color) {
        TextView view = new TextView(context);
        view.setText(what);
        view.setTextSize(size);
        view.setTextColor(color);
        return view;
    }

    /** The condensed bold face of headings, which every phone has. */
    TextView head(CharSequence what, float size, int color) {
        TextView view = text(what, size, color);
        view.setTypeface(condensed());
        return view;
    }

    static Typeface condensed() {
        return Typeface.create("sans-serif-condensed", Typeface.BOLD);
    }

    Button button(CharSequence label, Kind kind, View.OnClickListener tap) {
        Button button = new Button(context);
        button.setText(label);
        button.setAllCaps(false);
        button.setTextSize(17);
        button.setTypeface(Typeface.create("sans-serif-medium", Typeface.NORMAL));
        button.setStateListAnimator(null);
        button.setMinHeight(dp(54));
        button.setMinimumHeight(dp(54));
        button.setPadding(dp(12), dp(8), dp(12), dp(8));
        button.setOnClickListener(tap);
        kind(button, kind);
        return button;
    }

    void kind(Button button, Kind kind) {
        int fill = kind == Kind.MAIN ? accent : kind == Kind.STOP ? color(R.color.live) : 0;
        int stroke = kind == Kind.MAIN || kind == Kind.OUTLINE ? accent : kind == Kind.STOP ? color(R.color.live)
                : kind == Kind.GRAVE ? danger : line;
        int ink = kind == Kind.MAIN ? onAccent : kind == Kind.STOP ? 0xffffffff : kind == Kind.OUTLINE ? accent
                : kind == Kind.GRAVE ? danger : text;
        button.setBackground(new RippleDrawable(ColorStateList.valueOf(0x40808080), box(fill, stroke, 10), box(0xffffffff, 0, 10)));
        button.setTextColor(new ColorStateList(new int[][] {{-android.R.attr.state_enabled}, {}},
                new int[] {ink & 0x00ffffff | 0x66000000, ink}));
    }

    EditText input(int type) {
        EditText edit = new EditText(context);
        edit.setId(View.generateViewId());
        edit.setInputType(InputType.TYPE_CLASS_TEXT | type);
        edit.setSaveEnabled(false);
        edit.setTextSize(17);
        edit.setTextColor(text);
        edit.setHintTextColor(quiet);
        edit.setBackground(box(background, line, 10));
        edit.setMinHeight(dp(52));
        edit.setPadding(dp(12), dp(8), dp(12), dp(8));
        return edit;
    }

    /**
     * A hidden field with an eye beside it that shows what is in it and hides it again. `what` names it for a screen reader.
     * It starts hidden, also when the screen is made anew.
     */
    LinearLayout hidden(EditText edit, int what) {
        LinearLayout row = row();
        row.addView(edit, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1));
        ImageButton eye = new ImageButton(context);
        eye.setBackground(new RippleDrawable(ColorStateList.valueOf(0x40808080), box(0, line, 10), box(0xffffffff, 0, 10)));
        eye.setImageResource(R.drawable.eye);
        eye.setImageTintList(ColorStateList.valueOf(text));
        eye.setContentDescription(context.getString(R.string.show_secret, context.getString(what)));
        eye.setOnClickListener(v -> {
            boolean show = edit.getTransformationMethod() instanceof PasswordTransformationMethod;
            int from = edit.getSelectionStart();
            int to = edit.getSelectionEnd();
            edit.setTransformationMethod(show ? HideReturnsTransformationMethod.getInstance() : PasswordTransformationMethod.getInstance());
            if (from >= 0 && to >= 0) {
                edit.setSelection(from, to);
            }
            eye.setImageResource(show ? R.drawable.eye_off : R.drawable.eye);
            eye.setContentDescription(context.getString(show ? R.string.hide_secret : R.string.show_secret, context.getString(what)));
        });
        LinearLayout.LayoutParams at = new LinearLayout.LayoutParams(dp(52), dp(52));
        at.leftMargin = dp(8);
        row.addView(eye, at);
        return row;
    }

    /** A text field with its name above it. */
    EditText field(LinearLayout to, int label, int type) {
        TextView name = add(to, text(context.getString(label), 13, quiet), 8);
        EditText edit = add(to, input(type), 4);
        name.setLabelFor(edit.getId());
        return edit;
    }

    /** A password or key field with its name above it, and the eye. */
    EditText secretField(LinearLayout to, int label, int what) {
        TextView name = add(to, text(context.getString(label), 13, quiet), 8);
        EditText edit = input(InputType.TYPE_TEXT_VARIATION_PASSWORD);
        add(to, hidden(edit, what), 4);
        name.setLabelFor(edit.getId());
        return edit;
    }

    /** Shows a dialog that asks for a password: with room around the field, and the keyboard already up. */
    void askSecret(android.app.AlertDialog.Builder dialog, EditText edit, int what) {
        LinearLayout room = column();
        room.setPadding(dp(20), dp(12), dp(20), dp(4));
        room.addView(hidden(edit, what));
        android.app.AlertDialog built = dialog.setView(room).create();
        built.getWindow().setSoftInputMode(android.view.WindowManager.LayoutParams.SOFT_INPUT_STATE_ALWAYS_VISIBLE);
        built.show();
        edit.requestFocus();
    }

    /** The app's or the screen's name, with room on the right. */
    LinearLayout title(CharSequence name) {
        LinearLayout row = row();
        row.setPadding(dp(16), dp(10), dp(16), dp(6));
        row.setMinimumHeight(dp(56));
        row.addView(head(name, 24, text), new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1));
        return row;
    }
}
