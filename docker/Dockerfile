# ROSpider team environment.
#
#   Stage `ros`   : Ubuntu 22.04, ROS 2 Humble, Gazebo Fortress, Python 3.10
#   Stage `isaac` : `ros` plus Isaac Sim 5.1 in its own Python 3.11
#
# Humble needs the system Python 3.10, so the two Python environments stay separate.

FROM osrf/ros:humble-desktop-full@sha256:1db1e4e941d4f77fab55bcd479158a75273329335e86ec468bff280859e8178c AS ros

ARG USERNAME=dev
ARG UID=1000
ARG GID=1000

ENV DEBIAN_FRONTEND=noninteractive
ENV ROS_DISTRO=humble
ENV LANG=en_US.UTF-8

# Package list follows rospider/docker/Dockerfile so ROS packages from both repos can build here.
RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential cmake git curl wget nano vim sudo locales \
      python3-pip python3-colcon-common-extensions python3-rosdep python3-vcstool \
      python3-numpy python3-scipy python3-opencv python3-yaml \
      ros-humble-ros-gz \
      ros-humble-ign-ros2-control \
      ros-humble-ros2-control \
      ros-humble-ros2-controllers \
      ros-humble-topic-based-ros2-control \
      ros-humble-joint-state-publisher-gui \
      ros-humble-xacro \
      ros-humble-moveit \
      ros-humble-nav2-bringup \
      ros-humble-slam-toolbox \
      ros-humble-cartographer-ros \
      ros-humble-robot-localization \
      ros-humble-imu-filter-madgwick \
      ros-humble-laser-filters \
      ros-humble-rmw-cyclonedds-cpp \
      ros-humble-tf-transformations \
      ros-humble-apriltag-ros \
      mesa-utils libgl1-mesa-glx libgl1-mesa-dri x11-apps \
    && locale-gen en_US.UTF-8 \
    && rm -rf /var/lib/apt/lists/*

RUN groupadd -g ${GID} ${USERNAME} \
 && useradd -m -u ${UID} -g ${GID} -s /bin/bash ${USERNAME} \
 && echo "${USERNAME} ALL=(ALL) NOPASSWD:ALL" > /etc/sudoers.d/${USERNAME} \
 && chmod 0440 /etc/sudoers.d/${USERNAME}

# ROS is sourced only in the ROS environment. Isaac shells set ROSPIDER_ENV=isaac,
# because Humble's Python 3.10 paths must not leak into Isaac's Python 3.11.
COPY rospider_env.sh /etc/profile.d/10-rospider.sh
RUN echo 'source /etc/profile.d/10-rospider.sh' >> /home/${USERNAME}/.bashrc

USER ${USERNAME}
# compose overrides this with /home/dev/rospider/ws (the repository's ws/).
WORKDIR /home/${USERNAME}/ws
CMD ["/bin/bash"]


# Stage `isaac` : Isaac Sim 5.1 in its own Python 3.11 environment, on top of `ros`.
FROM ros AS isaac

ARG USERNAME=dev
ARG MICROMAMBA_VERSION=2.10.0

USER root

RUN apt-get update && apt-get install -y --no-install-recommends \
      bzip2 libglu1-mesa libxrandr2 libxinerama1 libxcursor1 libxi6 libxt6 libsm6 libice6 \
      libvulkan1 libegl1 vulkan-tools \
    && rm -rf /var/lib/apt/lists/*

RUN curl -fsSL "https://micro.mamba.pm/api/micromamba/linux-64/${MICROMAMBA_VERSION}" \
      | tar -xj -C /usr/local bin/micromamba \
 && install -d -o ${USERNAME} -g ${USERNAME} /opt/rospider

ENV ISAAC_ENV=/opt/rospider/isaac-env
ENV ISAAC_PY=/opt/rospider/isaac-env/bin/python

COPY isaac-torch.txt isaac-cuda.txt isaac-lock.txt /opt/rospider/pins/

USER ${USERNAME}

RUN MAMBA_ROOT_PREFIX=/tmp/mamba micromamba create -y -p ${ISAAC_ENV} \
      --override-channels -c conda-forge python=3.11.18 pip=26.2.2 setuptools=84.2.1 wheel=0.48.0 \
 && rm -rf /tmp/mamba

# One layer, so the replaced CUDA 12.6 packages do not stay in the image.
# Isaac Sim installs a CUDA 12.6 torch, which has no kernels for RTX 50 GPUs.
# See docs/ARCHITECTURE.md for why each step is needed.
RUN --mount=type=cache,target=/tmp/pip-cache,mode=0777,sharing=locked \
    export PIP_CACHE_DIR=/tmp/pip-cache \
 && grep -vE '^(starlette|numpy|packaging|torch|torchvision|torchaudio|nvidia-.*-cu12)==' \
      /opt/rospider/pins/isaac-lock.txt > /tmp/isaac-sim-lock.txt \
 && ${ISAAC_PY} -m pip install -c /tmp/isaac-sim-lock.txt "isaacsim[all,extscache]==5.1.0.0" \
      --extra-index-url https://pypi.nvidia.com \
 && ${ISAAC_PY} -m pip install --force-reinstall --no-deps \
      -r /opt/rospider/pins/isaac-torch.txt \
      --index-url https://download.pytorch.org/whl/cu128 \
 && ${ISAAC_PY} -m pip install --no-deps -r /opt/rospider/pins/isaac-cuda.txt \
 && ${ISAAC_PY} -m pip install --no-deps numpy==1.26.0 packaging==23.0 \
 && rm -f /tmp/isaac-sim-lock.txt

# Isaac Lab 2.3.1, pinned to the commit of tag v2.3.1.
ARG ISAACLAB_COMMIT=5c2ec81cb17532d32f7922dd7fcaae40d123b71a
ENV ISAACLAB_PATH=/opt/rospider/IsaacLab

# See docs/ARCHITECTURE.md for the starlette exception, the build-time setuptools limit,
# and the quadprog removal.
RUN --mount=type=cache,target=/tmp/pip-cache,mode=0777,sharing=locked \
    export PIP_CACHE_DIR=/tmp/pip-cache \
 && git init -q ${ISAACLAB_PATH} \
 && git -C ${ISAACLAB_PATH} remote add origin https://github.com/isaac-sim/IsaacLab.git \
 && git -C ${ISAACLAB_PATH} fetch -q --depth 1 origin ${ISAACLAB_COMMIT} \
 && git -C ${ISAACLAB_PATH} checkout -q FETCH_HEAD \
 && echo 'setuptools<81' > /tmp/build-constraints.txt \
 && PIP_BUILD_CONSTRAINT=/tmp/build-constraints.txt ${ISAAC_PY} -m pip install \
      -c /opt/rospider/pins/isaac-lock.txt \
      --extra-index-url https://pypi.nvidia.com \
      -e ${ISAACLAB_PATH}/source/isaaclab \
      -e ${ISAACLAB_PATH}/source/isaaclab_assets \
      -e ${ISAACLAB_PATH}/source/isaaclab_tasks \
      -e "${ISAACLAB_PATH}/source/isaaclab_rl[rsl-rl]" \
 && ${ISAAC_PY} -m pip uninstall -y quadprog \
 && ${ISAAC_PY} -m pip freeze --exclude-editable > /opt/rospider/isaac-freeze.txt \
 && rm -f /tmp/build-constraints.txt

# Caches are mounted as volumes. Creating them here gives the volumes the right owner.
RUN mkdir -p ~/.cache/ov ~/.nv ~/.nvidia-omniverse ~/.local/share/ov

# Keep Humble's Python 3.10 paths out of Isaac's Python 3.11, however the image is started.
# The base image's entrypoint sources ROS, and ROSPIDER_ENV stops the shell setup doing the same.
ENV ROSPIDER_ENV=isaac
ENTRYPOINT ["/usr/bin/env"]

# Isaac talks to ROS through its own Humble libraries, built for Python 3.11.
ENV LD_LIBRARY_PATH=/opt/rospider/isaac-env/lib/python3.11/site-packages/isaacsim/exts/isaacsim.ros2.bridge/humble/lib

# compose overrides this with /home/dev/rospider/ws (the repository's ws/).
WORKDIR /home/${USERNAME}/ws
CMD ["/bin/bash"]
