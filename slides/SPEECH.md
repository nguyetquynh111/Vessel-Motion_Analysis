# Speech — Tracking Contrast Density Through the Frames

## Slide 1 — Tracking contrast density through the frames

Hello everyone. Today I will show how we measure contrast in a coronary artery over time.

When contrast is injected, the artery turns dark on the angiogram, and a few seconds later it washes out. If we can measure how dark one spot of the vessel is in every frame, we get a curve of contrast over time at that spot. Getting that curve is the goal of this work.

We worked on six LAD videos. For each video we choose one reference frame, called t: the frame where the vessel tree looks biggest, so the frame with the most contrast. Around it we take a short window, five frames before and twenty-five frames after, thirty-one frames in total.

On the left is the review platform we built. Each card is one video: the original frame, the AI overlay in green, and the segmentation mask. The cyan points are the places we can follow. The amber circle is the exact area we measure, and the chart under it gives one density value for every frame. Clicking another cyan point switches the chart to that point.

Next I will go through the method, step by step.

## Slide 2 — Six steps from video to density curve

Here is the whole method in six steps.

One, pick t, the frame with the largest vessel area. We work from five frames before it to twenty-five frames after.

Two, segment. An nnU-Net model marks every vessel pixel in every frame. We remove tiny specks and fill tiny holes, under sixty-four pixels.

Three, centerline. We thin each vessel to a line one pixel wide, cut off short spurs, and place a point every five pixels along it.

Four, bifurcations. Wherever exactly three branches meet, we have a bifurcation. For each one we keep the direction and the width of its three branches, a kind of fingerprint.

Five, match. We link each bifurcation to the same bifurcation in the next frame, so it keeps the same ID over time. This is the hardest step, and I will come back to it.

Six, measure. Around the matched point we sum how dark the pixels are inside a small circle. That gives one value per frame, and all the values together give the curve.

Three notes at the bottom. We start at t because that is where the most bifurcations are visible. The videos are screen recordings, so about half of the frames are exact repeats, and a repeat simply reuses the result of the frame before. And we do not use optical flow: points are detected again in every frame and then matched.

## Slide 3 — From one video frame to a density value

This slide shows the same steps on one real frame, video B4 at frame fifty, which is t.

Picture one is the raw frame. The amber box marks the area we zoom into for pictures three and four.

Picture two is the segmentation. Everything green is vessel according to the model. The straight vertical line is the catheter.

Picture three is the zoom. The grey shape is the vessel mask, the white line is its centerline, and the cyan points are placed along that line every five pixels. The amber circle is around the point we follow, here a bifurcation where three branches meet.

Picture four is the same spot on the original image. The amber circle has a radius of ten pixels, about the width of the vessel. We take every pixel inside it, compute two hundred fifty-five minus its grey value, and add them up. A darker vessel, meaning more contrast, gives a bigger number.

So one frame gives one number. The difficult part is doing it on the same spot in the next frame, because the heart keeps moving.

## Slide 4 — Following one point from t − 5 to t + 25

This is the key slide: how we keep following the same point while the heart moves.

The eight pictures are the same point, B15 in video B4, from five frames before t to twenty-five frames after. Each picture is centred on the point. Amber means we found it again as a bifurcation in that frame. Violet, at t plus eighteen and t plus twenty-two, means we could not find it as a bifurcation, but we still found the same image patch.

Here is how we go from one frame to the next, in four steps.

One, detect. In every new frame we find all bifurcations again, from scratch.

Two, predict. Between t and t plus one, for example, the heart moved this point by about twenty-five pixels. So looking where it was is not enough. Instead, we look at the neighbouring points that are easy to match, because they are close and have the same shape. They tell us how this part of the heart moved, and we shift our point the same way. In that example the prediction ended up less than five pixels from the right answer.

Three, match. We only consider points within twenty-five pixels of the prediction, and we pick the one whose position, branch angles and branch widths are closest. All points are assigned together, so two tracks can never take the same point.

Four, if nothing matches. We search for the small image patch around its last position. If that also fails, we fill short gaps of up to ten frames, and otherwise we leave the frame empty rather than guess.

The chart shows the result: density in the amber circle for every frame. One last detail: only twelve of these thirty-one frames are new images. The rest are repeats from the screen recording and reuse the earlier result.

## Slide 5 — What one point on the chart means

What exactly is one point on the chart?

On the left: the value is the sum of two hundred fifty-five minus the grey value, over every pixel inside the amber circle. The circle has a radius of ten pixels, so twenty pixels across, about one vessel width. A darker vessel, meaning more contrast, gives a higher value. Because the circle is the same size in every frame, values can be compared over time.

On the right is where the position in each frame comes from. Detected: the bifurcation was found in that frame and matched. Template-tracked: no bifurcation matched, but the image patch from the last detection was found again with a high correlation. Interpolated: a short gap of up to ten frames, filled between two known positions; these are drawn as violet dots and the line does not go through them. Not tracked: the frame is left blank. We never invent a value.

## Slide 6 — Density through the frames, six videos

Finally, the results for all six videos, all on the same scale. The horizontal axis is frames counted from t, and the dashed line is t.

For each video we show the point that was followed the longest. In all six videos it was followed in all thirty-one frames. But how often it was really detected, rather than template-tracked or interpolated, ranges from about thirty percent in B1 to almost eighty percent in B4. In B3 you can see a stretch of violet dots: there the point was interpolated for several frames.

To sum up: we can follow one point on the vessel through the frames and turn it into a contrast curve. The hard part is matching the point to the next frame while the heart moves, and we handle that with motion prediction from neighbouring points, shape matching, and a careful fallback that leaves frames empty instead of guessing.

Identity switches can still happen, so every curve should be checked in the platform, where you can click any cyan point to see its curve.

Thank you. I am happy to take questions.
