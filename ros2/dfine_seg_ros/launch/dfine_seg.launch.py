"""Camera -> D-FINE-seg node.

  ros2 launch dfine_seg_ros dfine_seg.launch.py params_file:=/path/to/my.yaml [respawn:=false]

See config/example.yaml for the parameters. The node publishes from its own thread: Fast DDS can
block a publish() for ~300 ms (seen at startup with other participants on the domain), and that
must not stall the camera loop. Fast DDS transports come from the environment
(FASTDDS_BUILTIN_TRANSPORTS): set them for every ROS process on the machine or for none - a
LARGE_DATA participant and a default one discover each other but exchange no data (Fast DDS 2.14).
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description() -> LaunchDescription:
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "params_file",
                default_value=PathJoinSubstitution(
                    [FindPackageShare("dfine_seg_ros"), "config", "example.yaml"]
                ),
            ),
            DeclareLaunchArgument("name", default_value="dfine_seg"),
            # launch respawns on any exit, a clean one too: false for bench_frames
            DeclareLaunchArgument("respawn", default_value="true"),
            Node(
                package="dfine_seg_ros",
                executable="dfine_seg_node",
                name=LaunchConfiguration("name"),
                parameters=[LaunchConfiguration("params_file")],
                output="screen",
                emulate_tty=True,
                respawn=LaunchConfiguration("respawn"),  # a fatal CUDA/engine error exits
                respawn_delay=2.0,
            ),
        ]
    )
