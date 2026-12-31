import os

import yaml
from ament_index_python.packages import get_package_share_directory

from launch import LaunchDescription
from launch.actions import OpaqueFunction
from launch_ros.actions import Node


def _load_node_params(yaml_path: str, node_name: str) -> dict:
    with open(yaml_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    for key in (f"/{node_name}", node_name, "/**", "**"):
        params = cfg.get(key, {}).get("ros__parameters")
        if params is not None:
            return dict(params)

    raise RuntimeError(
        f"Cannot find ros__parameters for node '{node_name}' in {yaml_path}"
    )


def _resolve_model_path(bringup_share: str, model_path: str) -> str:
    if not model_path:
        raise RuntimeError("model_path is empty in mei_inference.yaml")

    if os.path.isabs(model_path):
        model_abs = model_path
    else:
        model_abs = os.path.join(bringup_share, "models", model_path)

    if not os.path.exists(model_abs):
        raise RuntimeError(f"model file not found: {model_abs}")

    return model_abs


def generate_launch_description():
    bringup_share = get_package_share_directory("mei_bringup")
    config_dir = os.path.join(bringup_share, "config")

    namespace = "mei"
    realsense_yaml = os.path.join(config_dir, "realsense.yaml")
    inference_yaml = os.path.join(config_dir, "mei_inference.yaml")
    postprocessor_yaml = os.path.join(config_dir, "mei_postprocessor.yaml")

    def launch_setup(context, *args, **kwargs):
        realsense_params = _load_node_params(
            realsense_yaml,
            "realsense2_camera_node",
        )
        inference_params = _load_node_params(
            inference_yaml,
            "mei_inference_node",
        )
        postprocessor_params = _load_node_params(
            postprocessor_yaml,
            "mei_postprocessor_node",
        )

        camera_type = postprocessor_params.get("camera", "realsense")
        if camera_type != "realsense":
            raise RuntimeError(
                "mei_camera.launch.py currently starts the RealSense camera node, "
                f"but mei_postprocessor.yaml sets camera='{camera_type}'"
            )

        inference_params["model_path"] = _resolve_model_path(
            bringup_share,
            inference_params.get("model_path", ""),
        )

        return [
            Node(
                package="realsense2_camera",
                executable="realsense2_camera_node",
                namespace=namespace,
                name="realsense",
                output="screen",
                parameters=[realsense_params],
            ),
            Node(
                package="mei_inference",
                executable="mei_inference_node",
                namespace=namespace,
                name="mei_inference_node",
                output="screen",
                parameters=[inference_params],
            ),
            Node(
                package="mei_postprocessor",
                executable="mei_postprocessor_node",
                namespace=namespace,
                name="mei_postprocessor_node",
                output="screen",
                parameters=[postprocessor_params],
            ),
        ]

    return LaunchDescription([OpaqueFunction(function=launch_setup)])
