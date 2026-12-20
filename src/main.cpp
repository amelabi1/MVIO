#include <iostream>
#include <string>
#include <vector>
#include <algorithm>
#include <deque>
#include <iomanip>
#include <cmath>
#include <filesystem>
#include <stdexcept>
#include <memory>
#include <chrono>
#include <thread>
#include <fstream>
#include <limits>
#include <sys/wait.h>
#include <unistd.h>
#include <yaml-cpp/yaml.h>
#include "dataset/EurocReader.h"
#include "observer/Observer.h"
#include "observer/MonocularMeasurement.h"
#include "MonocularTracker.h"
#include "TrajectoryAlignment.h"
#include "visualization/TrajectoryVisualizer.h"
#include "GravityInitialization.h"
#include "timing/FrameTiming.h"
#include <Eigen/Dense>
#include <opencv2/opencv.hpp>
namespace fs = std::filesystem;
struct MonocularCameraCalibration {
    Eigen::Matrix3d K = Eigen::Matrix3d::Identity();
    Eigen::Matrix3d R_BC = Eigen::Matrix3d::Identity();
    Eigen::Vector3d p_BC = Eigen::Vector3d::Zero();
    cv::Mat K_cv;
    cv::Mat D_cv;
    Eigen::Matrix4d T_BC = Eigen::Matrix4d::Identity();  };
MonocularCameraCalibration loadCam0Calibration(const std::string& euroc_path) {
    const fs::path sensor_yaml = fs::path(euroc_path) / "mav0" / "cam0" / "sensor.yaml";
    const YAML::Node camera = YAML::LoadFile(sensor_yaml.string());
    if (!camera["intrinsics"] || !camera["T_BS"] || !camera["T_BS"]["data"]) {throw std::runtime_error("cam0 sensor.yaml must contain intrinsics and extrinsic parameters: " +
            sensor_yaml.string());}
    const std::vector<double> intrinsics = camera["intrinsics"].as<std::vector<double>>();
    const YAML::Node distortion_node = camera["distortion_coefficients"] ? camera["distortion_coefficients"] : camera["distortion_coeffs"];
    const std::vector<double> distortion = distortion_node ? distortion_node.as<std::vector<double>>() : std::vector<double>{0.0, 0.0, 0.0, 0.0};
    const std::vector<double> transform = camera["T_BS"]["data"].as<std::vector<double>>();
    if (intrinsics.size() != 4) {throw std::runtime_error("cam0 intrinsics must be [fu, fv, cu, cv]");}
    if (transform.size() != 16) {throw std::runtime_error("cam0 T_BS.data must contain 16 values");}
    MonocularCameraCalibration calibration;
    const double fu = intrinsics[0];
    const double fv = intrinsics[1];
    const double cu = intrinsics[2];
    const double cv = intrinsics[3];
    calibration.K << fu, 0.0, cu,
                     0.0, fv, cv,
                     0.0, 0.0, 1.0;
    calibration.K_cv = (cv::Mat_<double>(3, 3) << fu, 0.0, cu,
                                                 0.0, fv, cv,
                                                 0.0, 0.0, 1.0);
    calibration.D_cv = cv::Mat(distortion, true).reshape(1, 1);
    for (int row = 0; row < 3; ++row) {
        for (int col = 0; col < 3; ++col) {
            calibration.R_BC(row, col) = transform[4 * row + col];
            calibration.T_BC(row, col) = transform[4 * row + col];}
        calibration.p_BC(row) = transform[4 * row + 3];
        calibration.T_BC(row, 3) = transform[4 * row + 3];}
    return calibration;}
std::vector<MonocularMeasurement> buildMftMonocularMeasurements(
    const TrackerOutput& output) {
    std::vector<MonocularMeasurement> measurements;
    measurements.reserve(output.landmarks.size());
    for (const TrackedLandmark& landmark : output.landmarks) {
        MonocularMeasurement measurement;
        measurement.id = landmark.id;
        measurement.pixel = Eigen::Vector2d(
            static_cast<double>(landmark.px_left.x),
            static_cast<double>(landmark.px_left.y));
        measurement.bearing_C = landmark.bearing_C_rect.normalized();
        measurements.push_back(measurement);}
    return measurements;}
std::string resolveExistingPath(const std::string& input_path) {
    if (input_path.empty()) {return input_path;}
    const fs::path path(input_path);
    if (fs::exists(path)) {return path.string();}
    if (path.is_absolute()) {return input_path;}
    fs::path current = fs::current_path();
    while (true) {
        const fs::path candidate = current / path;
        if (fs::exists(candidate)) {return candidate.string();}
        if (!current.has_parent_path() || current == current.parent_path()) {break;}
        current = current.parent_path();}
    return input_path;}
void applyObserverGroupedSettings(const std::string& yaml_path, Observer& observer) {
    if (yaml_path.empty() || !fs::exists(yaml_path)) {
        throw std::runtime_error("Observer settings file not found: " + yaml_path);}
    try {
        const YAML::Node root = YAML::LoadFile(yaml_path);
        const YAML::Node config = root["Observer"];
        if (!config) {throw std::runtime_error("Missing Observer settings group");}
        const auto read_double = [](const YAML::Node& node,
                                    const char* key,
                                    const double fallback) {
            if (!node || !node[key]) {
                return fallback;
            }
            const double value = node[key].as<double>();
            if (!std::isfinite(value)) {
                throw std::runtime_error(std::string("Non-finite observer setting: ") + key);
            }
            return value;};
        const auto require_range = [](double value, const char* key, bool allow_zero) {
            if (value < 0.0 || (!allow_zero && value == 0.0)) {
                throw std::runtime_error(std::string("Invalid observer setting: ") + key);
            }
            return value;
        };
        observer.setRotationGain(require_range(
            read_double(config, "rotationGain", 3.0), "rotationGain", true));
        if (const YAML::Node process = config["processNoise"]) {
            const YAML::Node constant = process["constantModel"];
            observer.setConstantProcessNoise(
                require_range(read_double(constant, "velocity", 3e-7), "constantModel.velocity", false),
                require_range(read_double(constant, "eta", 1e-6), "constantModel.eta", false),
                require_range(read_double(constant, "landmark", 3e-6), "constantModel.landmark", false));
            const std::string model = process["model"]
                ? process["model"].as<std::string>() : "time_varying";
            if (model != "time_varying" && model != "constant") {
                throw std::runtime_error(
                    "Observer.processNoise.model must be 'time_varying' or 'constant'");
            }
            observer.setTimeVaryingProcessNoise(
                model == "time_varying",
                require_range(read_double(process, "gyroscopeNoiseDensity", 1.6968e-4), "gyroscopeNoiseDensity", true),
                require_range(read_double(process, "accelerometerNoiseDensity", 2.0e-3), "accelerometerNoiseDensity", true),
                require_range(read_double(process, "covarianceFloor", 1.0e-6), "processNoise.covarianceFloor", false));}
        if (const YAML::Node gate = config["reprojectionGate"]) {
            observer.setReprojectionGateSettings(
                require_range(read_double(gate, "absolutePx", 5.0), "reprojectionGate.absolutePx", false),
                require_range(read_double(gate, "mahalanobis", 9.21), "reprojectionGate.mahalanobis", false),
                require_range(read_double(gate, "measurementSigmaPx", 2.0), "reprojectionGate.measurementSigmaPx", false));}
        if (const YAML::Node bearing = config["bearingMeasurement"]) {
            observer.setMeasurementCovariance(
                require_range(read_double(bearing, "pixelNoiseStdPx", 0.5), "bearingMeasurement.pixelNoiseStdPx", false),
                require_range(read_double(bearing, "covarianceFloor", 1e-8), "bearingMeasurement.covarianceFloor", false));}
        if (config["initialSceneDepth"]) {
            observer.setInitialSceneDepth(require_range(
                read_double(config, "initialSceneDepth", 5.0), "initialSceneDepth", false));}
    } catch (const std::exception& error) {
        throw std::runtime_error("Invalid observer settings in " + yaml_path +
                                 ": " + error.what());}}
double readSequenceStartOffset(const std::string& yaml_path, const std::string& sequence_name) {
    if (yaml_path.empty() || sequence_name.empty()) {
        throw std::runtime_error("Sequence name or offset file path is empty");}
    const std::string resolved_yaml_path = resolveExistingPath(yaml_path);
    if (!fs::exists(resolved_yaml_path)) {
        throw std::runtime_error("Sequence offset file not found: " + resolved_yaml_path);}
    try {
        const YAML::Node root = YAML::LoadFile(resolved_yaml_path);
        const YAML::Node sequence_node = root[sequence_name];
        if (!sequence_node || !sequence_node["start"]) {
            throw std::runtime_error("Missing start offset for " + sequence_name);}
        const double offset = sequence_node["start"].as<double>();
        if (!std::isfinite(offset) || offset < 0.0) {
            throw std::runtime_error("Invalid start offset for " + sequence_name);}
        return offset;
    } catch (const std::exception& error) {
        throw std::runtime_error("Invalid sequence offsets in " + resolved_yaml_path +
                                 ": " + error.what());}}
std::string extractTrajectoryName(const std::string& euroc_path) {
    std::string path = euroc_path;
    if (!path.empty() && path.back() == '/') {path.pop_back();}
    size_t last_slash = path.find_last_of("/\\");
    if (last_slash != std::string::npos) {return path.substr(last_slash + 1);}
    return path; }
struct TrajectoryPreview {
    std::vector<Eigen::Vector3d> bounds;
    Sim3Alignment alignment;
    double error_axis_max = 0.0;
};
TrajectoryPreview previewTrajectory(int argc, char* argv[]) {
    char path[] = "/tmp/mvio_trajectory_XXXXXX";
    const int descriptor = mkstemp(path);
    if (descriptor < 0) throw std::runtime_error("Cannot create temporary trajectory preview");
    close(descriptor);
    const std::string preview_path(path);
    const pid_t child = fork();
    if (child < 0) {
        fs::remove(preview_path);
        throw std::runtime_error("Cannot start trajectory preview");
    }
    if (child == 0) {
        std::vector<char*> arguments(argv, argv + argc);
        char option[] = "--trajectory-preview-output";
        arguments.push_back(option);
        arguments.push_back(path);
        arguments.push_back(nullptr);
        execv(argv[0], arguments.data());
        _exit(127);
    }
    int status = 0;
    if (waitpid(child, &status, 0) < 0 || !WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        fs::remove(preview_path);
        throw std::runtime_error("Trajectory preview pass failed");
    }
    std::ifstream input(preview_path);
    TrajectoryPreview preview;
    preview.bounds.resize(2);
    bool valid = true;
    for (Eigen::Vector3d& point : preview.bounds)
        valid = valid && static_cast<bool>(input >> point.x() >> point.y() >> point.z());
    for (int row = 0; row < 3; ++row)
        for (int column = 0; column < 3; ++column)
            valid = valid && static_cast<bool>(input >> preview.alignment.R(row, column));
    valid = valid && static_cast<bool>(input >> preview.alignment.t.x()
                                           >> preview.alignment.t.y()
                                           >> preview.alignment.t.z());
    valid = valid && static_cast<bool>(input >> preview.alignment.scale);
    valid = valid && static_cast<bool>(input >> preview.error_axis_max);
    fs::remove(preview_path);
    if (!valid || !preview.bounds[0].allFinite() || !preview.bounds[1].allFinite() ||
        !preview.alignment.R.allFinite() || !preview.alignment.t.allFinite() ||
        !std::isfinite(preview.alignment.scale) || preview.alignment.scale <= 0.0 ||
        !std::isfinite(preview.error_axis_max) || preview.error_axis_max <= 0.0)
        throw std::runtime_error("Invalid trajectory preview");
    preview.alignment.valid = true;
    return preview;
}
int runMvio(int argc, char* argv[]) {
    if (argc == 2 && (std::string(argv[1]) == "--help" || std::string(argv[1]) == "-h")) {
        std::cout << "Usage: mvio_app <sequence_directory> <settings.yaml> [--visualizer] [--fixed-view] [--playback-speed factor] [--load-camera-view path] [--save-camera-view path] [--timing output.csv] [--feature-count-log output.csv] [--export-dir directory]\n";
        return 0;
    }
    if (argc < 3) {
        std::cerr << "Usage: ./mvio_app <path_to_euroc_folder> <path_to_settings> [--visualizer] [--fixed-view] [--playback-speed factor] [--load-camera-view path] [--save-camera-view path] [--timing output.csv] [--feature-count-log output.csv] [--export-dir directory]" << std::endl;
        return -1;}
    std::string euroc_path = argv[1];
    const std::string config_file = resolveExistingPath(argv[2]);
    bool enable_visualizer = false;
    std::string timing_path;
    std::string feature_count_path;
    std::string export_directory;
    std::string preview_output_path;
    bool fixed_view = false;
    double playback_speed = 1.0;
    std::string load_camera_view_path;
    std::string save_camera_view_path;
    const fs::path sequence_start_file =
        fs::path(config_file).parent_path() / "euroc_sequence_starts.yaml";
    if (!fs::is_regular_file(sequence_start_file)) {
        throw std::runtime_error("Sequence start offsets file not found beside settings: " +
                                 sequence_start_file.string());
    }
    for (int i = 3; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--visualizer") { enable_visualizer = true;}
        else if (arg == "--fixed-view") { fixed_view = true; }
        else if (arg == "--playback-speed") {
            if (++i >= argc) {throw std::runtime_error("--playback-speed requires a factor");}
            playback_speed = std::stod(argv[i]);
            if (!std::isfinite(playback_speed) || playback_speed <= 0.0 || playback_speed > 16.0)
                throw std::invalid_argument("playback-speed must be finite and in (0, 16]");}
        else if (arg == "--load-camera-view") {
            if (++i >= argc) {throw std::runtime_error("--load-camera-view requires a path");}
            load_camera_view_path = argv[i];}
        else if (arg == "--save-camera-view") {
            if (++i >= argc) {throw std::runtime_error("--save-camera-view requires a path");}
            save_camera_view_path = argv[i];}
        else if (arg == "--timing") {
            if (++i >= argc) {throw std::runtime_error("--timing requires an output path");}
            timing_path = argv[i];}
        else if (arg == "--feature-count-log") {
            if (++i >= argc) {throw std::runtime_error("--feature-count-log requires an output path");}
            feature_count_path = argv[i];}
        else if (arg == "--export-dir") {
            if (++i >= argc) {throw std::runtime_error("--export-dir requires a directory");}
            export_directory = argv[i];}
        else if (arg == "--trajectory-preview-output") {
            if (++i >= argc) {throw std::runtime_error("--trajectory-preview-output requires a path");}
            preview_output_path = argv[i];}
        else { throw std::runtime_error("Unknown argument: " + arg); }
    }
    if (!preview_output_path.empty()) {
        enable_visualizer = false;
        timing_path.clear();
        feature_count_path.clear();
        export_directory.clear();
    }
    const TrajectoryPreview preview = enable_visualizer
        ? previewTrajectory(argc, argv) : TrajectoryPreview{};
    if (!timing_path.empty() &&
        (fs::exists(timing_path) || fs::exists(timing_path + ".summary.json"))) {
        throw std::runtime_error("Timing output already exists; choose a new path");}
    if (!feature_count_path.empty() && fs::exists(feature_count_path)) {
        throw std::runtime_error("Feature-count output already exists; choose a new path");}
    std::ofstream feature_count_log;
    if (!feature_count_path.empty()) {
        feature_count_log.open(feature_count_path);
        if (!feature_count_log) {
            throw std::runtime_error("Cannot write feature-count CSV: " + feature_count_path);}
        feature_count_log << "frame,timestamp,active_features\n";}
    std::ofstream trajectory_log, velocity_log, gravity_log, attitude_log;
    if (!export_directory.empty()) {
        for (const char* filename : {"trajectory.csv", "velocity.csv", "gravity.csv", "attitude.csv"}) {
            if (fs::exists(fs::path(export_directory) / filename)) {
                throw std::runtime_error("Export file already exists: " +
                                         (fs::path(export_directory) / filename).string());
            }
        }
        fs::create_directories(export_directory);
        trajectory_log.open(fs::path(export_directory) / "trajectory.csv");
        velocity_log.open(fs::path(export_directory) / "velocity.csv");
        gravity_log.open(fs::path(export_directory) / "gravity.csv");
        attitude_log.open(fs::path(export_directory) / "attitude.csv");
        if (!trajectory_log || !velocity_log || !gravity_log || !attitude_log) {
            throw std::runtime_error("Cannot create experimental CSV files in: " + export_directory);}
        trajectory_log << "timestamp,px,py,pz,px_gt,py_gt,pz_gt\n";
        velocity_log << "timestamp,vx_hat,vy_hat,vz_hat,vx_gt,vy_gt,vz_gt\n";
        gravity_log << "timestamp,eta_x_hat,eta_y_hat,eta_z_hat,eta_x_gt,eta_y_gt,eta_z_gt\n";
        attitude_log << "timestamp,Rhat_11,Rhat_12,Rhat_13,Rhat_21,Rhat_22,Rhat_23,Rhat_31,Rhat_32,Rhat_33,Rgt_11,Rgt_12,Rgt_13,Rgt_21,Rgt_22,Rgt_23,Rgt_31,Rgt_32,Rgt_33\n";
        trajectory_log << std::setprecision(17);
        velocity_log << std::setprecision(17);
        gravity_log << std::setprecision(17);
        attitude_log << std::setprecision(17);}
    if (!euroc_path.empty() && euroc_path.back() == '/') euroc_path.pop_back();
    const MonocularCameraCalibration cam0_calibration = loadCam0Calibration(euroc_path);
    const Eigen::Matrix3d& R_BC = cam0_calibration.R_BC;
    const Eigen::Vector3d& p_BC = cam0_calibration.p_BC;
    const Observer::CameraProjector project_point =
        [&cam0_calibration](const Eigen::Vector3d& point_C) {
            const double z = std::abs(point_C.z()) > 1e-12 ? point_C.z() : 1e-12;
            return Eigen::Vector2d(
                cam0_calibration.K(0, 0) * point_C.x() / z + cam0_calibration.K(0, 2),
                cam0_calibration.K(1, 1) * point_C.y() / z + cam0_calibration.K(1, 2));};
    std::string traj_name = extractTrajectoryName(euroc_path);
    const double sequence_start_offset = readSequenceStartOffset(sequence_start_file.string(), traj_name);
    EurocReader reader(euroc_path);
    const auto& ground_truth_samples = reader.getAllGroundTruth();
    if (ground_truth_samples.empty()) {
        throw std::runtime_error("Cannot evaluate position RMSE: no ground-truth samples");
    }
    const double first_ground_truth_time = ground_truth_samples.front().timestamp;
    const double last_ground_truth_time = ground_truth_samples.back().timestamp;
    MonocularTracker frontend;
    if (!frontend.loadConfig(config_file)) return -1;
    Observer observer;
    applyObserverGroupedSettings(config_file, observer);
    constexpr double gravity_window_seconds = 0.5;
    constexpr double gravity_tilt_sigma_degrees = 1.0;
    std::deque<IMUMeasurement> imu_buf;
    std::deque<ImageMeasurement> img_buf;
    ImageMeasurement first_img_left;
    if (!reader.getNextImage(first_img_left)) return -1;
    const double dataset_start_timestamp = first_img_left.timestamp;
    const double requested_start_timestamp = dataset_start_timestamp + sequence_start_offset;
    while (first_img_left.timestamp < requested_start_timestamp) {
        if (!reader.getNextImage(first_img_left)) {
            std::cerr << "[Error] Reached end of image stream before the requested sequence start." << std::endl;
            return -1;}}
    frontend.setCameraParams(cam0_calibration.K_cv,
                             cam0_calibration.D_cv,
                             cam0_calibration.T_BC,
                             first_img_left.image.size());
    img_buf.push_back(first_img_left);
    IMUMeasurement imu_data;
    while(reader.getNextIMU(imu_data)) {
        if (imu_data.timestamp <= first_img_left.timestamp) {
            continue;}
        imu_buf.push_back(imu_data);
        break;}
    const double t0 = first_img_left.timestamp;
    const Eigen::Vector3d g_inertial(0.0, 0.0, -9.81);
    State initial_state;
    while (imu_buf.empty() || imu_buf.back().timestamp < t0 + gravity_window_seconds) {
        if (!reader.getNextIMU(imu_data)) break;
        imu_buf.push_back(imu_data);}
    const GravityInitialization gravity = initializeGravity(imu_buf, t0, gravity_window_seconds);
    if (!gravity.valid || !gravity.mean.allFinite() || gravity.mean.norm() <= 1e-6) {
        std::cerr << "[Error] Cannot initialize attitude from IMU acceleration.\n"
                  << "Reason: " << gravity.reason << "\n"
                  << "Samples: " << gravity.samples << "\n"
                  << "Observed span: " << gravity.observed_span << " s\n"
                  << "Gyro RMS: " << gravity.gyro_rms << " rad/s\n"
                  << "Mean acceleration norm: " << gravity.mean.norm() << " m/s^2\n"
                  << "Acceleration block std: " << gravity.block_std << " m/s^2\n";
        return 1;
    }
    const double eta_sigma = 9.81 * std::sin(gravity_tilt_sigma_degrees * std::acos(-1.0) / 180.0);
    observer.setInitialUncertainty(0.05, eta_sigma);
    const Eigen::Matrix3d initial_rotation = Eigen::Quaterniond::FromTwoVectors(gravity.mean.normalized(), Eigen::Vector3d::UnitZ()).normalized().toRotationMatrix();
    initial_state.R = initial_rotation;
    initial_state.eta = initial_state.R.transpose() * g_inertial;
    std::vector<Eigen::Vector3d> initial_bearings_B;
    const TrackerOutput initial_mft_output = frontend.processMonocular(first_img_left.image, t0);
    const std::vector<MonocularMeasurement> initial_features = buildMftMonocularMeasurements(initial_mft_output);
    initial_bearings_B.reserve(initial_features.size());
    const double initial_scene_depth = observer.getInitialSceneDepth();
    for (const MonocularMeasurement& feature : initial_features) {
        const Eigen::Vector3d bearing_B = (R_BC * feature.bearing_C).normalized();
        initial_state.y_landmarks.push_back(p_BC + initial_scene_depth * bearing_B);
        initial_state.landmark_ids.push_back(feature.id);
        initial_bearings_B.push_back(bearing_B);}
    observer.setInitialState(initial_state, t0, initial_bearings_B);
    std::deque<IMUMeasurement> mft_imu_buffer;
    std::vector<Eigen::Vector3d> estimated_positions;
    std::vector<Eigen::Vector3d> ground_truth_positions;
    std::vector<Eigen::Vector3d> preview_estimated_positions, preview_truth_positions;
    std::vector<bool> preview_valid;
    std::vector<frame_timing::Row> timing_rows;
    frame_timing::Frame frame_timing_record(!timing_path.empty());
    frame_timing::Frame* timing = timing_path.empty()
        ? nullptr : &frame_timing_record;
    bool first_image_pending = true;
    std::size_t processed_camera_frames = 0;
    double previous_visual_timestamp = t0;
    std::unique_ptr<TrajectoryVisualizer> visualizer;
    if (enable_visualizer) {
        visualizer = std::make_unique<TrajectoryVisualizer>();
        visualizer->setFullTrajectoryView(preview.bounds, fixed_view);
        visualizer->setDisplayAlignment(preview.alignment);
        visualizer->setPositionErrorAxisMaximum(preview.error_axis_max);
        if (!save_camera_view_path.empty())
            visualizer->setCameraViewSavePath(save_camera_view_path);
        if (!load_camera_view_path.empty()) {
            if (save_camera_view_path.empty())
                visualizer->setCameraViewSavePath(load_camera_view_path);
            if (!visualizer->loadCameraView(load_camera_view_path, true))
                throw std::runtime_error("Cannot load camera view: " + load_camera_view_path);
        }
    }
    const auto visualization_start = std::chrono::steady_clock::now();
    const bool show_terminal_progress = timing_path.empty() && preview_output_path.empty();
    if (show_terminal_progress) {
        std::cout << "Running MVIO on " << traj_name << "..." << std::endl;
    }
    bool running = true;
    while (running) {
        if (imu_buf.empty()) {
            IMUMeasurement measurement;
            if (reader.getNextIMU(measurement)) {
                imu_buf.push_back(measurement);
            } else {
                running = false;}}
        if (img_buf.empty()) {
            ImageMeasurement image;
            if (reader.getNextImage(image)) {
                img_buf.push_back(image);}}
        if (!running) break;
        const bool process_imu = !imu_buf.empty() &&
            (img_buf.empty() || imu_buf.front().timestamp <= img_buf.front().timestamp);
        if (process_imu) {
            const IMUMeasurement measurement = imu_buf.front();
            imu_buf.pop_front();
            {
                frame_timing::Frame::Scope propagation(
                    timing, frame_timing::Phase::Propagation);
                observer.predict(measurement);
            }
            {
                frame_timing::Frame::Scope preprocessing(
                    timing, frame_timing::Phase::Preprocessing);
                mft_imu_buffer.push_back(measurement);
            }
            continue;}
        const ImageMeasurement image = img_buf.front();
        img_buf.pop_front();
        {
            frame_timing::Frame::Scope preprocessing(
                timing, frame_timing::Phase::Preprocessing);
            if (observer.getCurrentTime() < image.timestamp) {
                std::cerr << "[Error] Missing IMU coverage at image time; future interpolation is disabled."
                          << std::endl;
                return 1;}
            if (std::abs(observer.getCurrentTime() - image.timestamp) > 1e-10 ||
                image.timestamp < previous_visual_timestamp) {
                std::cerr << "[Error] Visual/observer timestamp mismatch." << std::endl;
                return 1;}
            previous_visual_timestamp = image.timestamp;
        }
        TrackerOutput tracker_output;
        std::vector<MonocularMeasurement> features;
        std::vector<int> ids;
        std::vector<Eigen::Vector3d> bearings_body;
        std::vector<Eigen::Vector2d> measured_pixels;
        {
            frame_timing::Frame::Scope feature_timing(
                timing, frame_timing::Phase::Features);
            frontend.setIMUBuffer(mft_imu_buffer);
            tracker_output = first_image_pending
                ? initial_mft_output
                : frontend.processMonocular(image.image, image.timestamp);
            mft_imu_buffer.clear();
            features = buildMftMonocularMeasurements(tracker_output);
            if (feature_count_log) {
                feature_count_log << processed_camera_frames << ','
                                  << std::setprecision(17) << image.timestamp << ','
                                  << features.size() << '\n';}
            ++processed_camera_frames;
            ids.reserve(features.size());
            bearings_body.reserve(features.size());
            measured_pixels.reserve(features.size());
            for (const MonocularMeasurement& feature : features) {
                ids.push_back(feature.id);
                bearings_body.push_back((R_BC * feature.bearing_C).normalized());
                measured_pixels.push_back(feature.pixel);}
        }
        if (!first_image_pending) {
            observer.updateBearings(
                ids, bearings_body, measured_pixels,
                p_BC, R_BC, cam0_calibration.K, project_point, timing);}
        first_image_pending = false;
        if (timing) {
            timing_rows.push_back({image.timestamp, frame_timing_record.milliseconds()});
            frame_timing_record.reset();
        }
        const State& estimate = observer.getCurrentState();
        const State ground_truth = reader.getGroundTruthState(image.timestamp);
        const bool valid_ground_truth = image.timestamp >= first_ground_truth_time &&
            image.timestamp <= last_ground_truth_time;
        if (valid_ground_truth) {
            estimated_positions.push_back(estimate.p);
            ground_truth_positions.push_back(ground_truth.p);
        }
        if (!preview_output_path.empty()) {
            preview_estimated_positions.push_back(estimate.p);
            preview_truth_positions.push_back(ground_truth.p);
            preview_valid.push_back(valid_ground_truth);
        }
        if (trajectory_log) {
            const double relative_time = image.timestamp - dataset_start_timestamp;
            const Eigen::Vector3d velocity_gt_body = ground_truth.R.transpose() * ground_truth.v;
            const Eigen::Vector3d eta_gt_body = ground_truth.R.transpose() * g_inertial;
            if (!estimate.p.allFinite() || !estimate.v.allFinite() || !estimate.eta.allFinite() ||
                !estimate.R.allFinite() || !ground_truth.p.allFinite() ||
                !velocity_gt_body.allFinite() || !eta_gt_body.allFinite() ||
                !ground_truth.R.allFinite()) {
                throw std::runtime_error("Non-finite experimental sample at timestamp " + std::to_string(image.timestamp));}
            trajectory_log << relative_time << ',' << estimate.p.x() << ',' << estimate.p.y() << ','
                           << estimate.p.z() << ',' << ground_truth.p.x() << ',' << ground_truth.p.y()
                           << ',' << ground_truth.p.z() << '\n';
            velocity_log << relative_time << ',' << estimate.v.x() << ',' << estimate.v.y() << ','
                         << estimate.v.z() << ',' << velocity_gt_body.x() << ',' << velocity_gt_body.y()
                         << ',' << velocity_gt_body.z() << '\n';
            gravity_log << relative_time << ',' << estimate.eta.x() << ',' << estimate.eta.y() << ','
                        << estimate.eta.z() << ',' << eta_gt_body.x() << ',' << eta_gt_body.y()
                        << ',' << eta_gt_body.z() << '\n';
            attitude_log << relative_time;
            for (int row = 0; row < 3; ++row) for (int col = 0; col < 3; ++col)
                attitude_log << ',' << estimate.R(row, col);
            for (int row = 0; row < 3; ++row) for (int col = 0; col < 3; ++col)
                attitude_log << ',' << ground_truth.R(row, col);
            attitude_log << '\n';}
        if (visualizer) {
            const auto presentation_time = visualization_start +
                std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                    std::chrono::duration<double>((image.timestamp - t0) / playback_speed));
            std::this_thread::sleep_until(presentation_time);
            std::vector<cv::Point2f> tracked_pixels;
            tracked_pixels.reserve(tracker_output.landmarks.size());
            for (const auto& landmark : tracker_output.landmarks)
                tracked_pixels.push_back(landmark.px_left);
            visualizer->update(estimate.p, estimate.R,
                ground_truth.p, ground_truth.R, frontend.rectifiedImage(),
                tracked_pixels, traj_name, image.timestamp - dataset_start_timestamp,
                cam0_calibration.T_BC, valid_ground_truth);
        }
        if (show_terminal_progress && !visualizer && processed_camera_frames % 500 == 0) {
            std::cout << "Processed " << processed_camera_frames << " camera frames..." << std::endl;
        }
    }
    if (visualizer) std::this_thread::sleep_for(std::chrono::seconds(3));
    if (estimated_positions.empty() || estimated_positions.size() != ground_truth_positions.size()) {
        throw std::runtime_error("Cannot compute position RMSE: no matched trajectory positions");
    }
    const Sim3Alignment alignment = alignUmeyamaSim3(estimated_positions, ground_truth_positions);
    if (!alignment.valid) {
        throw std::runtime_error("Cannot compute position RMSE: Sim(3) alignment failed");
    }
    if (!preview_output_path.empty()) {
        Eigen::Vector3d low = Eigen::Vector3d::Constant(std::numeric_limits<double>::infinity());
        Eigen::Vector3d high = -low;
        double maximum_error = 0.0;
        for (std::size_t i = 0; i < preview_estimated_positions.size(); ++i) {
            const Eigen::Vector3d aligned = alignment.scale * alignment.R *
                preview_estimated_positions[i] + alignment.t;
            low = low.cwiseMin(aligned).cwiseMin(preview_truth_positions[i]);
            high = high.cwiseMax(aligned).cwiseMax(preview_truth_positions[i]);
            if (preview_valid[i])
                maximum_error = std::max(maximum_error,
                    (aligned - preview_truth_positions[i]).norm());
        }
        const double padded_error = maximum_error * 1.05;
        const double error_tick = padded_error <= 1.0 ? 0.1 :
                                  padded_error <= 2.0 ? 0.2 :
                                  padded_error <= 5.0 ? 0.5 : 1.0;
        const double error_axis_max = error_tick *
            std::max(1.0, std::ceil(padded_error / error_tick));
        std::ofstream output(preview_output_path);
        if (!output) throw std::runtime_error("Cannot write trajectory preview bounds");
        output << std::setprecision(17) << low.transpose() << '\n' << high.transpose() << '\n';
        for (int row = 0; row < 3; ++row)
            for (int column = 0; column < 3; ++column)
                output << alignment.R(row, column) << ' ';
        output << '\n' << alignment.t.transpose() << '\n' << alignment.scale
               << '\n' << error_axis_max << '\n';
        return 0;
    }
    const int sample_count = static_cast<int>(estimated_positions.size());
    double squared_error_sum = 0.0;
    for (size_t i = 0; i < estimated_positions.size(); ++i) {
        const Eigen::Vector3d aligned_estimate = alignment.scale * alignment.R * estimated_positions[i] + alignment.t;
        squared_error_sum += (aligned_estimate - ground_truth_positions[i]).squaredNorm();
    }
    const double rmse = std::sqrt(squared_error_sum / static_cast<double>(sample_count));
    if (!std::isfinite(rmse)) {
        throw std::runtime_error("Cannot compute position RMSE: non-finite result");
    }
    std::cout << " Position RMSE value after alignment =" << std::fixed << std::setprecision(4)
              << rmse << " m" << std::endl;
    if (!timing_path.empty()) {frame_timing::write(timing_path, timing_rows);}
    return 0;}
int main(int argc, char* argv[]) {
    try {
        return runMvio(argc, argv);
    } catch (const std::exception& error) {
        std::cerr << "[Error] " << error.what() << '\n';
        return 1;
    }
}
