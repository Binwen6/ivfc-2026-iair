"""Shared fixtures: a generic sensor rig, a straight road and task texts."""

import math

CAMERAS = {
    "front": 0.0,
    "front_left": -55.0,
    "front_right": 55.0,
    "rear": 180.0,
    "rear_left": -110.0,
    "rear_right": 110.0,
}
INSTRUCTION = "Drive to the destination."
FAULT_INSTRUCTION = "Drive to the destination. If a sensor fault persists, pull over and stop in a safe place."
MAP = """<?xml version="1.0"?><OpenDRIVE>
<header revMajor="1" revMinor="4" name="straight" version="1.00" date="" north="0" south="0" east="0" west="0"/>
<road name="straight" length="100" id="1" junction="-1">
<planView><geometry s="0" x="0" y="0" hdg="0" length="100"><line/></geometry></planView>
<lanes><laneSection s="0"><center><lane id="0" type="none" level="false"/></center>
<right><lane id="-1" type="driving" level="false"><width sOffset="0" a="3.5" b="0" c="0" d="0"/></lane></right>
</laneSection></lanes></road></OpenDRIVE>"""


def standard_sensors(focal=1266.0, width=1600, height=900):
    pose = dict(pitch=0.0, yaw=0.0, roll=0.0)
    fov = math.degrees(2 * math.atan(width / 2 / focal))
    intrinsic = [[focal, 0.0, width / 2], [0.0, focal, height / 2], [0.0, 0.0, 1.0]]
    rig = [
        dict(
            pose,
            id=name,
            type="sensor.camera.rgb",
            x=0.3,
            y=0.0,
            z=1.5,
            yaw=yaw,
            width=width,
            height=height,
            fov=fov,
            intrinsic=intrinsic,
        )
        for name, yaw in CAMERAS.items()
    ]
    rig.append(dict(pose, id="lidar", type="sensor.lidar.ray_cast", x=-0.4, y=0.0, z=1.8, range=70.0, channels=32))
    rig.append(dict(pose, id="gps", type="sensor.other.gnss", x=-1.4, y=0.0, z=0.0))
    rig.append(dict(pose, id="imu", type="sensor.other.imu", x=-1.4, y=0.0, z=0.0))
    return rig
