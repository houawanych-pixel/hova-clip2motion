# Hova clip2motion

Turn a video or a screen recording into motion files (FBX and BVH), one per person.

**Start (Windows):** double-click `Start Hova clip2motion.bat`. The first run downloads what it needs, then the tool opens in your browser. Everything runs on your own computer.

1. Record your screen (box the area you want) or upload a video.
2. Set start and end, and draw a box around each person (up to four).
3. If the clip plays at half or quarter speed, pick that. The motion comes out at real speed.
4. Capture, check it beside the video, and download.

FBX export uses the Blender installed on the computer. Without it you still get BVH.

**Known limits (v0.2):** knees stay slightly bent from the side, feet can float a little, people crossing in front of each other is untested, and the Windows start file is untested.

Built on [Mocapy](https://github.com/justinjohn0306/Mocapy) (MIT, licence kept in `Mocapy/LICENSE`) and Google MediaPipe (Apache 2.0).
