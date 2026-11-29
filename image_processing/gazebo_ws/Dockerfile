# Supported, reproducible simulator environment for non-Ubuntu hosts.
# ROS 2 Jazzy and Gazebo Harmonic are the recommended LTS pairing.
FROM osrf/ros:jazzy-desktop-full

SHELL ["/bin/bash", "-o", "pipefail", "-c"]
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        python3-colcon-common-extensions \
        build-essential cmake qtbase5-dev qtdeclarative5-dev \
        python3-pyqt5 \
        python3-numpy \
        python3-opencv \
        ros-jazzy-cv-bridge \
        ros-jazzy-ros-gz \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace/image_processing/gazebo_ws
