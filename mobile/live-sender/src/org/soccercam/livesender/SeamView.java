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

/** The strip where the two pictures meet. One finger moves it, two fingers zoom. */
final class SeamView extends View {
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

    SeamView(Context context) {
        super(context);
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
        canvas.drawBitmap(shown, new Rect(0, 0, shown.getWidth(), shown.getHeight()),
                new RectF(left, top, left + shown.getWidth() * scale, top + shown.getHeight() * scale), paint);
        // Two marks at the edges show where the pictures meet, without covering it.
        float mark = 14 * getResources().getDisplayMetrics().density;
        float seam = left + shown.getWidth() / 2f * scale;
        paint.setColor(Color.YELLOW);
        paint.setStrokeWidth(mark / 4);
        canvas.drawLine(seam, 0, seam, mark, paint);
        canvas.drawLine(seam, getHeight() - mark, seam, getHeight(), paint);
    }

    @Override
    public boolean onTouchEvent(MotionEvent event) {
        pinch.onTouchEvent(event);
        if (event.getActionMasked() == MotionEvent.ACTION_MOVE && fingers == event.getPointerCount() && fingers == 1) {
            middleX -= (event.getX() - lastX) * columns / getWidth();
            middleY -= (event.getY() - lastY) * columns / getWidth();
            invalidate();
        }
        // After a finger has left or come, the place jumps: start again from there.
        fingers = event.getActionMasked() == MotionEvent.ACTION_POINTER_UP ? 0 : event.getPointerCount();
        lastX = event.getX();
        lastY = event.getY();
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
