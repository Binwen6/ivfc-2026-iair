# Interface

Coordinates follow CARLA: x forward, y to the right, yaw in degrees in the input. Distances are in meters and times in seconds.

## `Agent.reset(episode)`

| Field | Content |
|---|---|
| `sensors` | List of sensor specifications with `id`, `x`, `y`, `z`, `roll`, `pitch`, `yaw`. Cameras also need `width`, `height`, `fov` and `intrinsic` |
| `navigation.routes.dense.world` | Route points with `x`, `y`, `z` and `yaw` |
| `navigation.routes.dense.gps` | The same points with `lat`, `lon` and `z` |
| `map.content` | OpenDRIVE XML text |
| `task` | Optional task, see below |

Sensor ids: `front`, `front_left`, `front_right`, `rear`, `rear_left`, `rear_right`, `lidar`, `gps`, `imu`, `speed`. Radar ids (`radar_*`) are optional.

## `Agent.run_step(observation)`

| Field | Content |
|---|---|
| `simulation_time`, `frame_id` | Current time and frame |
| `sensors` | Map from sensor id to a packet with `data`, `timestamp`, `frame_id` and `valid` |
| `task` | Optional update of the current task |

| Sensor | `data` |
|---|---|
| Camera | `uint8` array of shape (height, width, 3), BGR |
| LiDAR | `float32` array of shape (N, 4): x, y, z, intensity in the sensor frame |
| GNSS | latitude, longitude, altitude |
| IMU | acceleration (3), angular velocity (3), compass |
| Speed | speed in m/s |

The return value has the keys `steer` (-1 to 1), `throttle` and `brake` (0 to 1), `reverse` and `hand_brake`.

## Tasks

| Field | Content |
|---|---|
| `type` | `navigate_to_destination`, `park_at_destination` or `find_legal_parking_space` |
| `destination` | `id`, `x`, `y`, `z` |
| `instruction` | Free text. The phrase "pull over" enables the fault behavior |
| `unavailable_destination_ids` | Bays that can no longer be used |
