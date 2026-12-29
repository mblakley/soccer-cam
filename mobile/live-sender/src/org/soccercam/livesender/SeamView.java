package org.soccercam.livesender;

import android.content.Context;
import android.graphics.Bitmap;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.graphics.Rect;
import android.graphics.RectF;
import android.view.MotionEvent;
import android.view.ScaleGestureDetector;
import android.view.View;

/** The strip where the two pictures meet. One finger moves the right half against the left one, two fingers zoom and move the view. */
final class SeamView extends View {
    /** Told, in the picture's own columns and rows, how far the right half was moved. */
    interface Moved {
        void by(float right, float down);
    }

    private final Moved moved;
    /** How far the right half is drawn from where the camera shows it, until the camera has caught up. */
    private float right;
    private float down;
    private boolean dragging;
    private boolean locked = true;
    private final Paint paint = new Paint(Paint.ANTI_ALIAS_FLAG | Paint.FILTER_BITMAP_FLAG);
    private final ScaleGestureDetector pinch;
    private Bitmap picture;
    /** How many of the picture's columns fit in the view, and which point of the picture is in its middle. */
    private float columns = 700;
    private float middleX = -1;
    private float middleY;
    private float lastX;
    private float lastY;
    private int fingers;

    SeamView(Context context, Moved moved) {
        super(context);
        this.moved = moved;
        setContentDescription(context.getString(R.string.seam_picture));
        pinch = new ScaleGestureDetector(context, new ScaleGestureDetector.SimpleOnScaleGestureListener() {
            @Override
            public boolean onScale(ScaleGestureDetector d) {
                columns = Math.max(150, columns / d.getScaleFactor());
                invalidate();
                return true;
            }
        });
    }

    /** While locked, a finger doesn't move the right half. */
    void lock(boolean on) {
        locked = on;
        if (on && dragging) {
            dragging = false;
            settle();
        }
    }

    /** The camera shows what was wanted, or won't: draw its picture as it is. */
    void settle() {
        if (!dragging) {
            right = 0;
            down = 0;
            invalidate();
        }
    }

    void show(Bitmap strip) {
        if (middleX < 0) {
            // The middle of a field is above the middle of the picture.
            middleX = strip.getWidth() / 2f;
            middleY = strip.getHeight() * 0.4f;
        }
        picture = strip;
        invalidate();
    }

    @Override
    protected void onDraw(Canvas canvas) {
        Bitmap shown = picture;
        canvas.drawColor(Color.BLACK);
        if (shown == null) {
            return;
        }
        columns = Math.min(columns, shown.getWidth());
        float scale = getWidth() / columns;
        float rows = getHeight() / scale;
        middleX = Math.max(columns / 2, Math.min(shown.getWidth() - columns / 2, middleX));
        middleY = rows >= shown.getHeight() ? shown.getHeight() / 2f : Math.max(rows / 2, Math.min(shown.getHeight() - rows / 2, middleY));
        float left = getWidth() / 2f - middleX * scale;
        float top = getHeight() / 2f - middleY * scale;
        float seam = left + shown.getWidth() / 2f * scale;
        half(canvas, shown, 0, left, top, scale);
        canvas.save();
        canvas.clipRect(seam, 0, getWidth(), getHeight());
        canvas.drawColor(Color.BLACK);
        half(canvas, shown, right < 0 ? shown.getWidth() / 2 : 0, left + right * scale, top + down * scale, scale);
        canvas.restore();
        // Two marks at the edges show where the pictures meet, without covering it.
        float mark = 14 * getResources().getDisplayMetrics().density;
        paint.setColor(Color.YELLOW);
        paint.setStrokeWidth(mark / 4);
        canvas.drawLine(seam, 0, seam, mark, paint);
        canvas.drawLine(seam, getHeight() - mark, seam, getHeight(), paint);
    }

    /** Draws the picture from this column on. Moved to the left, the right half may cover the left one no further than the seam. */
    private void half(Canvas canvas, Bitmap shown, int from, float left, float top, float scale) {
        canvas.drawBitmap(shown, new Rect(from, 0, shown.getWidth(), shown.getHeight()),
                new RectF(left + from * scale, top, left + shown.getWidth() * scale, top + shown.getHeight() * scale), paint);
    }

    @Override
    public boolean onTouchEvent(MotionEvent event) {
        pinch.onTouchEvent(event);
        float x = 0;
        float y = 0;
        for (int i = 0; i < event.getPointerCount(); i++) {
            x += event.getX(i) / event.getPointerCount();
            y += event.getY(i) / event.getPointerCount();
        }
        float toRight = (x - lastX) * columns / getWidth();
        float toBottom = (y - lastY) * columns / getWidth();
        int action = event.getActionMasked();
        if (action == MotionEvent.ACTION_DOWN) {
            dragging = !locked && picture != null;
        } else if (action == MotionEvent.ACTION_POINTER_DOWN || action == MotionEvent.ACTION_CANCEL) {
            // It was meant for the view: nothing is moved.
            boolean was = dragging;
            dragging = false;
            if (was) {
                settle();
            }
        } else if (action == MotionEvent.ACTION_MOVE && fingers == event.getPointerCount()) {
            if (fingers > 1) {
                middleX -= toRight;
                middleY -= toBottom;
            } else if (dragging) {
                right += toRight;
                down += toBottom;
            }
            invalidate();
        } else if (action == MotionEvent.ACTION_UP && dragging) {
            dragging = false;
            moved.by(right, down);
        }
        // After a finger has left or come, the place jumps: start again from there.
        fingers = action == MotionEvent.ACTION_POINTER_UP ? 0 : event.getPointerCount();
        lastX = x;
        lastY = y;
        if (event.getActionMasked() == MotionEvent.ACTION_UP) {
            performClick();
        }
        return true;
    }

    @Override
    public boolean performClick() {
        return super.performClick();
    }
}
