"""Where things sit on the 1920x1080 frame. Shared by the HTML overlay, which leaves a transparent
hole for the source video, and by ffmpeg, which places the video under that hole."""

WIDTH, HEIGHT = 1920, 1080
# left, top, width, height of the source video while the speech plays (16:9)
VIDEO_BOX = (48, 36, 384, 216)
# The bottom 10% is kept clear of text: YouTube's controls cover it when the video is paused
SAFE_STRIP = 108
