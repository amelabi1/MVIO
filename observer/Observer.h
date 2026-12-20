#pragma once
#include "State.h"
#include "dataset/EurocTypes.h"
#include "timing/FrameTiming.h"
#include <Eigen/Dense>
#include <vector>
#include <set>
#include <functional>
class Observer {
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    using CameraProjector = std::function<Eigen::Vector2d(const Eigen::Vector3d&)>;
    Observer();
    void predict(const IMUMeasurement& measurement);
    void updateBearings(
        const std::vector<int>& measured_ids,
        const std::vector<Eigen::Vector3d>& bearings_B,
        const std::vector<Eigen::Vector2d>& measured_pixels,
        const Eigen::Vector3d& p_BC,
        const Eigen::Matrix3d& R_BC,
        const Eigen::Matrix3d& K_C,
        const CameraProjector& project_point,
        frame_timing::Frame* timing = nullptr);
    const State& getCurrentState() const { return state; }
    double getCurrentTime() const { return currentTime; }
    void setInitialState(const State& initial_state, double timestamp,
                         const std::vector<Eigen::Vector3d>& initial_bearings_B);
    void setRotationGain(double rotation_gain);
    void setConstantProcessNoise(double velocity_noise, double eta_noise, double landmark_noise);
    void setTimeVaryingProcessNoise(bool enabled, double gyroscope_noise_density,
                                    double accelerometer_noise_density, double covariance_floor);
    void setInitialUncertainty(double velocity_sigma, double eta_sigma);
    void setReprojectionGateSettings(double absolute_gate_px, double mahalanobis_gate,
                                     double measurement_sigma_px);
    void setMeasurementCovariance(double pixel_noise_std, double covariance_floor);
    void setInitialSceneDepth(double scene_depth);
    double getInitialSceneDepth() const { return initial_scene_depth; }
private:
    State state;
    double currentTime;
    bool initialized;
    Eigen::Vector3d g_inertial;
    double noise_v;
    double noise_eta;
    double noise_y;
    bool use_time_varying_process_noise;
    double gyroscope_noise_density;
    double accelerometer_noise_density;
    double process_noise_covariance_floor;
    double initial_velocity_sigma;
    double initial_eta_sigma;
    double bearing_gate_retention;
    double reprojection_gate_absolute;
    double pixel_noise_std;
    double measurement_covariance_floor;
    double k_R;
    double initial_scene_depth;
    double reprojection_gate_mahalanobis;
    double reprojection_measurement_sigma_px;
#ifdef MVIO_REUSE_PROPAGATION_BUFFERS
#ifndef MVIO_BLOCK_PROPAGATION
    Eigen::MatrixXd propagation_A;
#endif
    Eigen::MatrixXd propagation_G;
    Eigen::MatrixXd propagation_V;
    Eigen::MatrixXd accumulated_process_covariance;
#ifdef MVIO_BLOCK_PROPAGATION
    Eigen::MatrixXd propagation_left;
    Eigen::MatrixXd propagated_covariance;
#else
    Eigen::MatrixXd propagation_F;
#endif
#endif
    void propagate(const Eigen::Vector3d& gyro, const Eigen::Vector3d& acceleration, double dt);
    Eigen::Matrix3d skew(const Eigen::Vector3d& v);
    double medianSceneDepth(const Eigen::Vector3d& p_BC) const;
    Eigen::Matrix3d initialLandmarkCovariance(const Eigen::Vector3d& bearing_B) const;
    void removeRowsCols(Eigen::MatrixXd& matrix, int start_idx, int block_size);
    int getLandmarkIndex(int id);
    void augment(const std::vector<int>& new_ids,
                 const std::vector<Eigen::Vector3d>& new_points,
                 const std::vector<Eigen::Vector3d>& new_bearings_B);
    void marginalize(const std::vector<int>& lost_ids);
    void removeReprojectionOutliers(
        std::vector<int>& measured_ids,
        std::vector<Eigen::Vector3d>& bearings_B,
        std::vector<Eigen::Vector2d>& pixels,
        const Eigen::Vector3d& p_BC,
        const Eigen::Matrix3d& R_BC,
        const CameraProjector& project_point,
        double absolute_threshold_pixels,
        double mahalanobis_threshold,
        double feature_retention,
        std::set<int>& rejected_ids);
    void removeInvalidLandmarks();
    Eigen::MatrixXd constructA(const Eigen::Vector3d& w, int N);
    Eigen::MatrixXd constructV();
    Eigen::MatrixXd constructQ(
        const std::vector<Eigen::Vector3d>& bearings_B,
        const std::vector<Eigen::Vector2d>& pixels,
        const Eigen::Vector3d& p_BC,
        const Eigen::Matrix3d& R_BC,
        const Eigen::Matrix3d& K_C) const;
};
