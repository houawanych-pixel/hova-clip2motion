# Hova clip2motion

Turn a video or a screen recording into motion files (FBX and BVH), one per person.

**Start (Windows):** double-click `Start Hova clip2motion.bat`. The first run downloads what it needs, then the tool opens in your browser. Everything runs on your own computer.

1. Record your screen (box the area you want) or upload a video.
2. Set start and end, and draw a box around each person (up to four).
3. If the clip plays at half or quarter speed, pick that. The motion comes out at real speed.
4. Capture, check it beside the video, and download.
5. Press New clip or Delete the recording. The recording is deleted and only the motion files stay. If the window is closed first, leftovers are deleted the next time it starts. An uploaded video's original and any MP4 you saved are never touched.

FBX export uses the Blender installed on the computer. Without it you still get BVH.

**New in v0.4:** recordings are deleted once you have the motion.

**Since v0.3:** planted feet are pinned to the floor, and the false knee bend that comes from using one camera is taken out.

**Known limits (v0.4):** a clip shot with a moving camera or on a treadmill gets less foot pinning, people crossing in front of each other is untested, and so is game footage.

Built on [Mocapy](https://github.com/justinjohn0306/Mocapy) (MIT, licence kept in `Mocapy/LICENSE`) and Google MediaPipe (Apache 2.0).
