package org.soccercam.livesender;

import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.List;

/**
 * Keeps the camera's pictures and sound for a few seconds before they are used, still encoded. By then
 * the follower has seen where the play went, so the view is there in time instead of arriving late.
 */
final class HoldBack {
    private long holdMs;
    private final ArrayDeque<Frame> kept = new ArrayDeque<>();
    private long newest = Long.MIN_VALUE;

    HoldBack(long holdMs) {
        this.holdMs = holdMs;
    }

    /** From now on keeps everything this long. Longer: nothing is lost, it only comes out later. */
    void hold(long ms) {
        holdMs = ms;
    }

    /** Takes what just arrived and gives back what is old enough now, in the order it came. */
    List<Frame> add(Frame frame) {
        List<Frame> ready = new ArrayList<>();
        kept.add(frame);
        newest = Math.max(newest, frame.timeMs);
        while (!kept.isEmpty() && kept.peekFirst().timeMs <= newest - holdMs) {
            ready.add(kept.poll());
        }
        return ready;
    }

    /** Nothing more arrives, but time goes on: gives back what is old enough after this many more milliseconds. */
    List<Frame> later(long ms) {
        List<Frame> ready = new ArrayList<>();
        newest += ms;
        while (!kept.isEmpty() && kept.peekFirst().timeMs <= newest - holdMs) {
            ready.add(kept.poll());
        }
        return ready;
    }

    boolean isEmpty() {
        return kept.isEmpty();
    }
}
