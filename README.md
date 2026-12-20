# MVIO — Monocular Bearing-Based Visual-Inertial Odometry

This repository contains the C++ implementation of MVIO, presented in:

**[Reduced Order Observers for Monocular Visual Inertial Odometry](https://arxiv.org/abs/2609.26612)**

MVIO combines monocular bearing measurements and IMU data to estimate the vehicle's pose, as well as linear velocity, gravity vector, and landmark positions expressed in the body frame. Its performance is evaluated on all eleven sequences of the EuRoC MAV dataset.

![MVIO visualizer showing V1_01_easy camera features, trajectories, and aligned position error](docs/images/mvio_v1_01_visualization.png)

## Related Implementation

[MBVIO — Mixed-Bearing Visual-Inertial Odometry](https://github.com/amelabi1/MBVIO), the reduced-order observer presented in the same paper.

## Supplementary Video

[MVIO — Experimental Results on the EuRoC MAV Dataset](https://youtu.be/P-Ux8n5l32g)

## Dependencies

On Ubuntu 24.04, install the build dependencies with:

- Git: `sudo apt install git`
- C++20 compiler: `sudo apt install build-essential`
- CMake 3.16 or newer: `sudo apt install cmake`
- Eigen3: `sudo apt install libeigen3-dev`
- OpenCV: `sudo apt install libopencv-dev`
- yaml-cpp: `sudo apt install libyaml-cpp-dev`
- OpenGL and GLU: `sudo apt install libgl-dev libglu1-mesa-dev`
- FreeGLUT: `sudo apt install libglut-dev`

Run `sudo apt update` before installing the packages on a fresh system.

## Clone and build

Clone the repository, enter its directory, and build in Release mode:

```bash
git clone https://github.com/amelabi1/MVIO.git
cd MVIO
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

## Dataset

Download and extract a sequence from the [EuRoC MAV dataset](https://projects.asl.ethz.ch/datasets/euroc-mav/). The directory should look like this:

```text
V1_01_easy/
└── mav0/
    ├── cam0/
    ├── imu0/
    └── state_groundtruth_estimate0/
```

MVIO uses the left camera (`cam0`) and the recorded ground-truth IMU biases.

The reported results for `V1_01_easy` use the [corrected ground-truth file provided by OpenVINS](https://github.com/rpng/open_vins/blob/master/ov_data/euroc_mav/V1_01_easy.csv) at `mav0/state_groundtruth_estimate0/data.csv`. This file supplies the IMU biases and reference positions used for RMSE evaluation. Results may differ if the original EuRoC file is used.

## Running MVIO

From the repository directory, replace `/path/to/V1_01_easy` with your sequence path:

```bash
./build/mvio_app /path/to/V1_01_easy config/settings.yaml
```

Keep `config/euroc_sequence_starts.yaml` beside `settings.yaml`; MVIO loads it automatically.

## Visualization

```bash
./build/mvio_app /path/to/V1_01_easy config/settings.yaml --visualizer
```

## Processing Time

To export per-frame processing times, run:
```bash
./build/mvio_app /path/to/V1_01_easy config/settings.yaml \
    --timing timing.csv
```

The mean times are saved in `timing.csv.summary.json`.

## Citation

If you use this implementation in your research, please cite [the paper](https://arxiv.org/abs/2609.26612) (arXiv:2609.26612).

## License

This project is released under the MIT License. See [LICENSE](LICENSE).

## Acknowledgments

This work was supported by the Natural Sciences and Engineering Research Council of Canada (NSERC), under grant RGPIN-2026-06037.

The authors acknowledge the use of OpenAI Codex as an AI-assisted programming tool during the experimental implementation of the proposed observer. All AI-assisted code was reviewed, tested and validated by the authors, who take full responsibility for the content and results of this paper.
