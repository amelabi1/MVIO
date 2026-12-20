#include "Observer.h"
#include "PixelMeasurementCovariance.h"
#include <algorithm>
#include <map>
#include <limits>
#include <set>
#include <stdexcept>
#include <unordered_set>
#include <cmath>
#include <unsupported/Eigen/MatrixFunctions>
namespace {
bool hasDuplicateIds(const std::vector<int>& ids) {
    std::unordered_set<int> seen;
    seen.reserve(ids.size());
    for (const int id : ids) {
        if (!seen.insert(id).second) {return true;}}
    return false;}}
Observer::Observer() {
    currentTime = 0.0;
    initialized = false;
    g_inertial << 0.0, 0.0, -9.81;
    noise_v = 3e-7;
    noise_eta = 1e-6;
    noise_y = 3e-6;
    pixel_noise_std = 0.5;
    measurement_covariance_floor = 1.0e-8;
    use_time_varying_process_noise = true;
    gyroscope_noise_density = 1.6968e-4;
    accelerometer_noise_density = 2.0e-3;
    process_noise_covariance_floor = 1.0e-6;
    initial_velocity_sigma = 0.05;
    initial_eta_sigma = 0.005;
    reprojection_gate_absolute = 5.0;
    reprojection_gate_mahalanobis = 9.21;
    reprojection_measurement_sigma_px = 2.0;
    bearing_gate_retention = 0.8;
    k_R = 0.25;
    initial_scene_depth = 5.0;
}
void Observer::setRotationGain(const double rotation_gain) {
    if (std::isfinite(rotation_gain) && rotation_gain >= 0.0) {k_R = rotation_gain;}}
void Observer::setConstantProcessNoise(const double velocity_noise,
                                       const double eta_noise,
                                       const double landmark_noise) {
    if (std::isfinite(velocity_noise) && velocity_noise > 0.0) {noise_v = velocity_noise;}
    if (std::isfinite(eta_noise) && eta_noise > 0.0) {noise_eta = eta_noise;}
    if (std::isfinite(landmark_noise) && landmark_noise > 0.0) {noise_y = landmark_noise;}}
void Observer::setTimeVaryingProcessNoise(
    const bool enabled,
    const double gyroscope_density,
    const double accelerometer_density,
    const double covariance_floor) {
    use_time_varying_process_noise = enabled;
    if (std::isfinite(gyroscope_density) && gyroscope_density >= 0.0) {gyroscope_noise_density = gyroscope_density;}
    if (std::isfinite(accelerometer_density) && accelerometer_density >= 0.0) {accelerometer_noise_density = accelerometer_density;}
    if (std::isfinite(covariance_floor) && covariance_floor > 0.0) {process_noise_covariance_floor = covariance_floor;}}
void Observer::setInitialUncertainty(const double velocity_sigma,
                                     const double eta_sigma) {
    if (std::isfinite(velocity_sigma) && velocity_sigma > 0.0) {initial_velocity_sigma = velocity_sigma;}
    if (std::isfinite(eta_sigma) && eta_sigma > 0.0) {initial_eta_sigma = eta_sigma;}}
void Observer::setReprojectionGateSettings(const double absolute_gate_px,
                                           const double mahalanobis_gate,
                                           const double measurement_sigma_px) {
    if (std::isfinite(absolute_gate_px) && absolute_gate_px > 0.0) {reprojection_gate_absolute = absolute_gate_px;}
    if (std::isfinite(mahalanobis_gate) && mahalanobis_gate > 0.0) {reprojection_gate_mahalanobis = mahalanobis_gate;}
    if (std::isfinite(measurement_sigma_px) && measurement_sigma_px > 0.0) {reprojection_measurement_sigma_px = measurement_sigma_px;}}
void Observer::setMeasurementCovariance(
    const double configured_pixel_noise_std,
    const double covariance_floor) { if (std::isfinite(configured_pixel_noise_std) &&
        configured_pixel_noise_std > 0.0) {pixel_noise_std = configured_pixel_noise_std;}
    if (std::isfinite(covariance_floor) && covariance_floor > 0.0) {measurement_covariance_floor = covariance_floor;}}
void Observer::setInitialSceneDepth(const double scene_depth) {
    if (std::isfinite(scene_depth) && scene_depth > 0.0) {initial_scene_depth = scene_depth;}}
double Observer::medianSceneDepth(const Eigen::Vector3d& p_BC) const {
    std::vector<double> ranges;
    ranges.reserve(state.y_landmarks.size());
    for (const Eigen::Vector3d& landmark_B : state.y_landmarks) {
        const double range = (landmark_B - p_BC).norm();
        if (std::isfinite(range) && range > 1e-3) {ranges.push_back(range);}}
    if (ranges.empty()) {return initial_scene_depth;}
    const auto middle = ranges.begin() + static_cast<std::ptrdiff_t>(ranges.size() / 2);
    std::nth_element(ranges.begin(), middle, ranges.end());
    return *middle;
}
Eigen::Matrix3d Observer::initialLandmarkCovariance(
    const Eigen::Vector3d& bearing_B) const {
    const Eigen::Vector3d beta = bearing_B.normalized();
    const Eigen::Matrix3d parallel = beta * beta.transpose();
    constexpr double perpendicular_sigma = 0.1;
    constexpr double depth_sigma = 4.0;
    return perpendicular_sigma * perpendicular_sigma * (Eigen::Matrix3d::Identity() - parallel) + depth_sigma * depth_sigma * parallel;
}
Eigen::Matrix3d Observer::skew(const Eigen::Vector3d& v) {
    Eigen::Matrix3d m;
    m <<   0, -v(2),  v(1),
         v(2),    0, -v(0),
        -v(1),  v(0),    0;
    return m;
}
Eigen::MatrixXd Observer::constructA(const Eigen::Vector3d& w, int N) {
    int dim = 6 + 3 * N;
    Eigen::MatrixXd A = Eigen::MatrixXd::Zero(dim, dim);
    Eigen::Matrix3d w_skew = skew(w);
    Eigen::Matrix3d I = Eigen::Matrix3d::Identity();
    A.block<3,3>(0,0) = -w_skew;
    A.block<3,3>(0,3) = I;
    A.block<3,3>(3,3) = -w_skew;
    for(int i=0; i<N; i++){
        int idx = 6 + 3*i;
        A.block<3,3>(idx,0) = -I;
        A.block<3,3>(idx,idx) = -w_skew;}
    return A;}
Eigen::MatrixXd Observer::constructV() {
    const int N = static_cast<int>(state.y_landmarks.size());
    const int dim = 6 + 3 * N;
    if (use_time_varying_process_noise) {
        Eigen::MatrixXd G = Eigen::MatrixXd::Zero(dim, 6);
        G.block<3, 3>(0, 0) = -skew(state.v);
        G.block<3, 3>(0, 3) = -Eigen::Matrix3d::Identity();
        G.block<3, 3>(3, 0) = -skew(state.eta);
        for (int i = 0; i < N; ++i) {
            G.block<3, 3>(6 + 3 * i, 0) = -skew(state.y_landmarks[i]);}
        Eigen::Matrix<double, 6, 6> imu_covariance = Eigen::Matrix<double, 6, 6>::Zero();
        imu_covariance.block<3, 3>(0, 0) = gyroscope_noise_density * gyroscope_noise_density * Eigen::Matrix3d::Identity();
        imu_covariance.block<3, 3>(3, 3) = accelerometer_noise_density * accelerometer_noise_density * Eigen::Matrix3d::Identity();
        Eigen::MatrixXd V = G * imu_covariance * G.transpose();
        V.diagonal().array() += process_noise_covariance_floor;
        V = 0.5 * (V + V.transpose());
        if (V.rows() != dim || V.cols() != dim || !V.allFinite()) {throw std::runtime_error("Invalid process covariance");}
        return V;}
    Eigen::MatrixXd V = Eigen::MatrixXd::Zero(dim,dim);
    const Eigen::Matrix3d I = Eigen::Matrix3d::Identity();
    V.block<3,3>(0,0) = I * noise_v;
    V.block<3,3>(3,3) = I * noise_eta;
    for (int i = 0; i < N; ++i) { const int idx = 6 + 3*i;
        V.block<3,3>(idx,idx) = I * noise_y;}
    return V;}
Eigen::MatrixXd Observer::constructQ(
    const std::vector<Eigen::Vector3d>& bearings_B,
    const std::vector<Eigen::Vector2d>& pixels,
    const Eigen::Vector3d& p_BC,
    const Eigen::Matrix3d& R_BC,
    const Eigen::Matrix3d& K_C) const {
    const int N = static_cast<int>(bearings_B.size());
    const int measurement_dimension = 3 * N;
    if (pixels.size() != bearings_B.size() ||
        state.y_landmarks.size() != bearings_B.size()) {
        throw std::runtime_error("Invalid measurement dimensions");}
    Eigen::MatrixXd Q = Eigen::MatrixXd::Zero(measurement_dimension, measurement_dimension);
    for (int i = 0; i < N; ++i) {
        const auto bearing_linearization =pixel_measurement::linearizeBearing(K_C, pixels[i]);
        const Eigen::Matrix<double, 3, 2> L =
            pixel_measurement::residualJacobian(
                bearing_linearization.bearing,
                bearing_linearization.jacobian,
                R_BC, state.y_landmarks[i], p_BC);
        const Eigen::Matrix3d Q_i = pixel_measurement::covariance(
            L, pixel_noise_std, measurement_covariance_floor);
        if (!Q_i.allFinite() || Eigen::LLT<Eigen::Matrix3d>(Q_i).info() != Eigen::Success) {
            throw std::runtime_error("Invalid measurement covariance");}
        Q.block<3, 3>(3 * i, 3 * i) = Q_i;}
    return Q;}
int Observer::getLandmarkIndex(int id){
    for(size_t i=0;i<state.landmark_ids.size();i++){
        if(state.landmark_ids[i] == id) return static_cast<int>(i);}
    return -1;}
void Observer::removeRowsCols(Eigen::MatrixXd& mat,int start_idx,int block_size){
    int rows = mat.rows(), cols = mat.cols();
    int rows_to_move = rows - (start_idx+block_size);
    if(rows_to_move>0)
        mat.block(start_idx,0,rows_to_move,cols) = mat.block(start_idx+block_size,0,rows_to_move,cols);
    int cols_to_move = cols - (start_idx+block_size);
    if(cols_to_move>0)
        mat.block(0,start_idx,rows,cols_to_move) = mat.block(0,start_idx+block_size,rows,cols_to_move);
    mat.conservativeResize(rows-block_size, cols-block_size); }
void Observer::marginalize(const std::vector<int>& lost_ids){
    if(lost_ids.empty()) return;
    std::vector<int> indices;
    for(int id: lost_ids){
        int idx = getLandmarkIndex(id);
        if(idx!=-1) indices.push_back(idx);}
    std::sort(indices.begin(),indices.end(),std::greater<int>());
    for(int idx: indices){
        removeRowsCols(state.P_cov, 6+3*idx,3);
        state.y_landmarks.erase(state.y_landmarks.begin()+idx);
        state.landmark_ids.erase(state.landmark_ids.begin()+idx);}}
void Observer::augment(
    const std::vector<int>& new_ids,
    const std::vector<Eigen::Vector3d>& new_points,
    const std::vector<Eigen::Vector3d>& new_bearings_B) {
    if(new_ids.empty()) return;
    int k = new_ids.size(), N_old = state.y_landmarks.size();
    int old_dim = 6 + 3*N_old;
    state.P_cov.conservativeResize(old_dim + 3*k, old_dim + 3*k);
    state.P_cov.block(0, old_dim, old_dim, 3*k).setZero();
    state.P_cov.block(old_dim,0,3*k, old_dim).setZero();
    state.P_cov.block(old_dim, old_dim, 3*k, 3*k).setZero();
    for (int i = 0; i < k; ++i) {
        state.P_cov.block<3, 3>(old_dim + 3*i, old_dim + 3*i) = initialLandmarkCovariance(new_bearings_B[i]); }
    for(int i=0;i<k;i++){
        const int id = new_ids[i];
        state.y_landmarks.push_back(new_points[i]);
        state.landmark_ids.push_back(id);}}
void Observer::setInitialState(
    const State& initial_state,
    double timestamp,
    const std::vector<Eigen::Vector3d>& initial_bearings_B) {
    state = initial_state;
    int N = state.y_landmarks.size();
    int dim = 6 + 3*N;
    state.P_cov.resize(dim,dim);
    state.P_cov.setZero();
    state.P_cov.block<3,3>(0,0) =Eigen::Matrix3d::Identity() * initial_velocity_sigma * initial_velocity_sigma;
    state.P_cov.block<3,3>(3,3) = Eigen::Matrix3d::Identity() * initial_eta_sigma * initial_eta_sigma;
    if(N>0){
        for (int i = 0; i < N; ++i) {
            state.P_cov.block<3, 3>(6 + 3*i, 6 + 3*i) = initialLandmarkCovariance(initial_bearings_B[i]);}}
    currentTime = timestamp;
    initialized = true;
}
void Observer::predict(const IMUMeasurement& measurement) {
    if (!initialized || !std::isfinite(measurement.timestamp) || !measurement.gyr.allFinite() || !measurement.acc.allFinite()) {
        throw std::invalid_argument("Invalid IMU input");}
    const double dt = measurement.timestamp - currentTime;
    if (dt < 0.0) {throw std::invalid_argument("Backward IMU timestamp");}
    if (dt > 0.0) {propagate(measurement.gyr, measurement.acc, dt);}
    currentTime = measurement.timestamp;}
void Observer::propagate(const Eigen::Vector3d& gyro, const Eigen::Vector3d& acceleration, double dt) {
    if (dt <= 0.0) return;
    Eigen::Vector3d w = gyro;
    Eigen::Vector3d a = acceleration;
    Eigen::Vector3d Rg = state.R.transpose() * g_inertial;
    Eigen::Vector3d sigma_R = k_R * state.eta.cross(Rg);
    const Eigen::Matrix3d w_skew = skew(w);
    const Eigen::Matrix3d R_exp_corrected = (skew(w + sigma_R) * dt).exp();
    const Eigen::Matrix3d R_exp_imu = (skew(w) * dt).exp();
    const Eigen::Vector3d v_dot = -w_skew * state.v + state.eta + a;
    const Eigen::Vector3d p_dot = state.R * state.v;
    const int N = static_cast<int>(state.y_landmarks.size());
#ifdef MVIO_REUSE_PROPAGATION_BUFFERS
    const int dimension = 6 + 3 * N;
#ifndef MVIO_BLOCK_PROPAGATION
    propagation_A.resize(dimension, dimension);
    propagation_A.setZero();
#endif
    const Eigen::Matrix3d identity = Eigen::Matrix3d::Identity();
#ifndef MVIO_BLOCK_PROPAGATION
    propagation_A.block<3, 3>(0, 0) = -w_skew;
    propagation_A.block<3, 3>(0, 3) = identity;
    propagation_A.block<3, 3>(3, 3) = -w_skew;
    for (int i = 0; i < N; ++i) {
        const int index = 6 + 3 * i;
        propagation_A.block<3, 3>(index, 0) = -identity;
        propagation_A.block<3, 3>(index, index) = -w_skew;
    }
#endif
    propagation_V.resize(dimension, dimension);
    if (use_time_varying_process_noise) {
        propagation_G.resize(dimension, 6);
        propagation_G.setZero();
        propagation_G.block<3, 3>(0, 0) = -skew(state.v);
        propagation_G.block<3, 3>(0, 3) = -identity;
        propagation_G.block<3, 3>(3, 0) = -skew(state.eta);
        for (int i = 0; i < N; ++i) {
            propagation_G.block<3, 3>(6 + 3 * i, 0) =
                -skew(state.y_landmarks[i]);
        }
        Eigen::Matrix<double, 6, 6> imu_covariance =
            Eigen::Matrix<double, 6, 6>::Zero();
        imu_covariance.block<3, 3>(0, 0) =
            gyroscope_noise_density * gyroscope_noise_density * identity;
        imu_covariance.block<3, 3>(3, 3) =
            accelerometer_noise_density * accelerometer_noise_density * identity;
        propagation_V =
            propagation_G * imu_covariance * propagation_G.transpose();
        propagation_V.diagonal().array() += process_noise_covariance_floor;
        propagation_V =
            0.5 * (propagation_V + propagation_V.transpose());
    } else {
        propagation_V.setZero();
        propagation_V.block<3, 3>(0, 0) = identity * noise_v;
        propagation_V.block<3, 3>(3, 3) = identity * noise_eta;
        for (int i = 0; i < N; ++i) {
            propagation_V.block<3, 3>(6 + 3 * i, 6 + 3 * i) =
                identity * noise_y;
        }
    }
#else
    const Eigen::MatrixXd A = constructA(w, N);
    const Eigen::MatrixXd V = constructV();
#endif
    for (Eigen::Vector3d& y : state.y_landmarks) {y += (-w_skew * y - state.v) * dt;}
    state.R = state.R * R_exp_corrected;
    state.v += v_dot * dt;
    state.p += p_dot * dt;
    state.eta = R_exp_imu.transpose() * state.eta;
#ifdef MVIO_REUSE_PROPAGATION_BUFFERS
    accumulated_process_covariance = propagation_V * dt;
#ifdef MVIO_BLOCK_PROPAGATION
    const int block_count = N + 2;
    const Eigen::Matrix3d rotation_block = identity - w_skew * dt;
    propagation_left.resize(dimension, dimension);
    propagated_covariance.resize(dimension, dimension);
    for (int column = 0; column < block_count; ++column) {
        const int column_index = 3 * column;
        propagation_left.block<3, 3>(0, column_index) =
            rotation_block * state.P_cov.block<3, 3>(0, column_index) +
            dt * state.P_cov.block<3, 3>(3, column_index);
        propagation_left.block<3, 3>(3, column_index) =
            rotation_block * state.P_cov.block<3, 3>(3, column_index);
        for (int row = 2; row < block_count; ++row) {
            const int row_index = 3 * row;
            propagation_left.block<3, 3>(row_index, column_index) =
                rotation_block *
                    state.P_cov.block<3, 3>(row_index, column_index) -
                dt * state.P_cov.block<3, 3>(0, column_index);
        }
    }
    for (int row = 0; row < block_count; ++row) {
        const int row_index = 3 * row;
        propagated_covariance.block<3, 3>(row_index, 0) =
            propagation_left.block<3, 3>(row_index, 0) *
                rotation_block.transpose() +
            dt * propagation_left.block<3, 3>(row_index, 3);
        propagated_covariance.block<3, 3>(row_index, 3) =
            propagation_left.block<3, 3>(row_index, 3) *
                rotation_block.transpose();
        for (int column = 2; column < block_count; ++column) {
            const int column_index = 3 * column;
            propagated_covariance.block<3, 3>(row_index, column_index) =
                propagation_left.block<3, 3>(row_index, column_index) *
                    rotation_block.transpose() -
                dt * propagation_left.block<3, 3>(row_index, 0);
        }
    }
    state.P_cov = propagated_covariance + accumulated_process_covariance;
#else
    propagation_F = Eigen::MatrixXd::Identity(dimension, dimension) +
        propagation_A * dt;
    state.P_cov = propagation_F * state.P_cov * propagation_F.transpose() +
        accumulated_process_covariance;
#endif
#else
    const Eigen::MatrixXd F = Eigen::MatrixXd::Identity(state.P_cov.rows(), state.P_cov.cols()) + A * dt;
    const Eigen::MatrixXd accumulated_process_covariance = V * dt;
    state.P_cov = F * state.P_cov * F.transpose() + accumulated_process_covariance;
#endif
    state.P_cov = 0.5*(state.P_cov + state.P_cov.transpose());}
void Observer::removeReprojectionOutliers(
    std::vector<int>& measured_ids,
    std::vector<Eigen::Vector3d>& bearings_B,
    std::vector<Eigen::Vector2d>& pixels,
    const Eigen::Vector3d& p_BC,
    const Eigen::Matrix3d& R_BC,
    const CameraProjector& project_point,
    const double absolute_threshold_pixels,
    const double mahalanobis_threshold,
    const double feature_retention,
    std::set<int>& rejected_ids) {
    std::map<int, double> absolute_outliers;
    std::map<int, double> probabilistic_outliers;
    std::vector<int> proposed_outliers;
    for (size_t i = 0; i < measured_ids.size(); ++i) {
        const int landmark_index = getLandmarkIndex(measured_ids[i]);
        if (landmark_index < 0) { continue;}
        const Eigen::Vector3d q_B = state.y_landmarks[landmark_index] - p_BC;
        if (!q_B.allFinite()) {continue;}
        const Eigen::Vector3d q_C = R_BC.transpose() * q_B;
        if (!q_C.allFinite() || q_C.z() <= 1e-6) {absolute_outliers[measured_ids[i]] =std::numeric_limits<double>::infinity();
        proposed_outliers.push_back(measured_ids[i]);
        continue;}
        const Eigen::Vector2d predicted_pixel( project_point(q_C));
        const Eigen::Vector2d residual =pixels[i] - predicted_pixel;
        const double reprojection_error = residual.norm();
        if (reprojection_error >absolute_threshold_pixels) {
            absolute_outliers[measured_ids[i]] =reprojection_error;
            proposed_outliers.push_back(measured_ids[i]);
            continue; }
        const double eps = 1e-5;
        Eigen::Matrix<double, 2, 3> J_proj;
        for (int k = 0; k < 3; ++k) {
            Eigen::Vector3d q_plus = q_C;
            Eigen::Vector3d q_minus = q_C;
            q_plus(k) += eps;
            q_minus(k) -= eps;
            const Eigen::Vector2d z_plus =project_point(q_plus);
            const Eigen::Vector2d z_minus = project_point(q_minus);
            J_proj.col(k) =(z_plus - z_minus) / (2.0 * eps);}
        const int covariance_index =6 + 3 * landmark_index;
        const Eigen::Matrix3d P_ii = state.P_cov.block<3, 3>( covariance_index,covariance_index);
        const Eigen::Matrix<double, 2, 3> J_body =J_proj * R_BC.transpose();
        const Eigen::Matrix2d R_pixel = Eigen::Matrix2d::Identity() * reprojection_measurement_sigma_px * reprojection_measurement_sigma_px;
        const Eigen::Matrix2d output_covariance = J_body * P_ii * J_body.transpose() + R_pixel;
        const Eigen::LDLT<Eigen::Matrix2d> ldlt(output_covariance);
        double mahalanobis_error = std::numeric_limits<double>::infinity();
        if (ldlt.info() == Eigen::Success && output_covariance.allFinite()) {
            mahalanobis_error =residual.dot(ldlt.solve(residual));}
        if (!std::isfinite(mahalanobis_error) || mahalanobis_error > mahalanobis_threshold) {
            probabilistic_outliers[measured_ids[i]] = mahalanobis_error;
            proposed_outliers.push_back(measured_ids[i]);}}
    std::sort(proposed_outliers.begin(), proposed_outliers.end(),
    [&absolute_outliers,
     &probabilistic_outliers](const int& id1,
                              const int& id2) {
        if (absolute_outliers.count(id1)) {
            if (absolute_outliers.count(id2)) {
                return absolute_outliers.at(id1) < absolute_outliers.at(id2);
            } else {
                return false;}
        } else {
            if (absolute_outliers.count(id2)) {
                return true;
            } else {
                return probabilistic_outliers.at(id1) < probabilistic_outliers.at(id2);}} });
std::reverse(proposed_outliers.begin(), proposed_outliers.end());
const size_t maximum_rejections = static_cast<size_t>(
        std::floor((1.0 - feature_retention) * measured_ids.size()));
if (proposed_outliers.size() > maximum_rejections) {
    proposed_outliers.erase( proposed_outliers.begin() + maximum_rejections, proposed_outliers.end()); }
std::set<int> rejected_id_set( proposed_outliers.begin(), proposed_outliers.end());
for (int i = static_cast<int>(measured_ids.size()) - 1; i >= 0; --i) {
    if (!rejected_id_set.count(measured_ids[i])) {
        continue;}
    rejected_ids.insert(measured_ids[i]);
    measured_ids.erase(measured_ids.begin() + i);
    bearings_B.erase(bearings_B.begin() + i);
    pixels.erase(pixels.begin() + i);}}
void Observer::removeInvalidLandmarks() {
    std::vector<int> to_remove;
    for(size_t i = 0; i < state.y_landmarks.size(); ++i) {
        int state_idx = 6 + 3*i;
        double var_x = state.P_cov(state_idx, state_idx);
        double var_y = state.P_cov(state_idx+1, state_idx+1);
        double var_z = state.P_cov(state_idx+2, state_idx+2);
        if (std::isnan(var_x) || std::isnan(var_y) || std::isnan(var_z)) {
            to_remove.push_back(state.landmark_ids[i]);
            continue;}
        if (var_x > 1e4 || var_y > 1e4 || var_z > 1e4) {
            to_remove.push_back(state.landmark_ids[i]);
            continue;}
        if (var_x < 1e-12 || var_y < 1e-12 || var_z < 1e-12) {
            to_remove.push_back(state.landmark_ids[i]);}}
    if(!to_remove.empty()) {
        marginalize(to_remove);
    }}
void Observer::updateBearings(
    const std::vector<int>& input_ids,
    const std::vector<Eigen::Vector3d>& input_bearings_B,
    const std::vector<Eigen::Vector2d>& measured_pixels,
    const Eigen::Vector3d& p_BC,
    const Eigen::Matrix3d& R_BC,
    const Eigen::Matrix3d& K_C,
    const CameraProjector& project_point,
    frame_timing::Frame* timing) {
    frame_timing::Frame::Scope update_timing(
        timing, frame_timing::Phase::Preprocessing);
    if (!initialized || !p_BC.allFinite() ||!R_BC.allFinite() || !K_C.allFinite()) {
        return;}
    std::vector<int> measured_ids;
    std::vector<Eigen::Vector3d> bearings_B;
    std::vector<Eigen::Vector2d> pixels;
    const size_t count = std::min({input_ids.size(), input_bearings_B.size(), measured_pixels.size()});
    measured_ids.reserve(count);
    bearings_B.reserve(count);
    pixels.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        if (!input_bearings_B[i].allFinite() || input_bearings_B[i].norm() <= 1e-12 || !measured_pixels[i].allFinite()) {
            continue;}
        measured_ids.push_back(input_ids[i]);
        bearings_B.push_back(input_bearings_B[i].normalized());
        pixels.push_back(measured_pixels[i]);}
    if (hasDuplicateIds(measured_ids)) { throw std::invalid_argument("Duplicate feature IDs");}
    std::set<int> rejected_ids;
    removeReprojectionOutliers( measured_ids, bearings_B, pixels, p_BC, R_BC, project_point, reprojection_gate_absolute, reprojection_gate_mahalanobis,bearing_gate_retention, rejected_ids);
    std::vector<int> rejected_existing_ids;
    rejected_existing_ids.reserve(rejected_ids.size());
    for (const int rejected_id : rejected_ids) {
        if (getLandmarkIndex(rejected_id) >= 0) {
            rejected_existing_ids.push_back(rejected_id);}}
    if (!rejected_existing_ids.empty()) {marginalize(rejected_existing_ids);}
    std::set<int> measured_set(measured_ids.begin(), measured_ids.end());
    std::vector<int> lost_ids;
    for (const int id : state.landmark_ids) { if (measured_set.count(id) == 0) { lost_ids.push_back(id);}}
    if (!lost_ids.empty()) marginalize(lost_ids);
    const double augmentation_depth = medianSceneDepth(p_BC);
    std::vector<int> new_ids;
    std::vector<Eigen::Vector3d> new_points_B;
    std::vector<Eigen::Vector3d> new_bearings_B;
    std::map<int, Eigen::Vector3d> bearing_map;
    std::map<int, Eigen::Vector2d> pixel_map;
    for (size_t i = 0; i < measured_ids.size(); ++i) {
        bearing_map[measured_ids[i]] = bearings_B[i];
        pixel_map[measured_ids[i]] = pixels[i];
        if (getLandmarkIndex(measured_ids[i]) == -1) {
            new_ids.push_back(measured_ids[i]);
            new_points_B.push_back(p_BC + augmentation_depth * bearings_B[i]);
            new_bearings_B.push_back(bearings_B[i]);}}
    if (!new_ids.empty()) augment(new_ids, new_points_B, new_bearings_B);
    const int N = static_cast<int>(state.y_landmarks.size());
    if (N == 0) {return;}
    std::vector<Eigen::Vector3d> ordered_bearings_B;
    std::vector<Eigen::Vector2d> ordered_pixels;
    ordered_bearings_B.reserve(N);
    ordered_pixels.reserve(N);
    for (const int id : state.landmark_ids) {
        ordered_bearings_B.push_back(bearing_map.at(id));
        ordered_pixels.push_back(pixel_map.at(id));}
    update_timing.switchTo(frame_timing::Phase::Correction);
    std::vector<Eigen::Matrix3d> projectors;
    projectors.reserve(N);
    Eigen::VectorXd innovation = Eigen::VectorXd::Zero(3 * N);
    for (int i = 0; i < N; ++i) {
        const Eigen::Vector3d beta_i = ordered_bearings_B[i].normalized();
        const Eigen::Matrix3d pi_i =
            Eigen::Matrix3d::Identity() - beta_i * beta_i.transpose();
        projectors.push_back(pi_i);
        innovation.segment<3>(3 * i) =
            pi_i * (p_BC - state.y_landmarks[i]);
    }
    const Eigen::MatrixXd Q = constructQ( ordered_bearings_B, ordered_pixels, p_BC, R_BC, K_C);
    const Eigen::MatrixXd P = state.P_cov;
    const int state_dimension = static_cast<int>(P.cols());
    Eigen::MatrixXd CP = Eigen::MatrixXd::Zero(3 * N, state_dimension);
    for (int i = 0; i < N; ++i) {
        CP.block(3 * i, 0, 3, state_dimension).noalias() =
            projectors[i] * P.block(6 + 3 * i, 0, 3, state_dimension);
    }
    Eigen::MatrixXd S = Q;
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            S.block<3, 3>(3 * i, 3 * j).noalias() +=
                CP.block<3, 3>(3 * i, 6 + 3 * j) * projectors[j].transpose();
        }
    }
    const Eigen::LDLT<Eigen::MatrixXd> innovation_solver(S);
    if (innovation_solver.info() != Eigen::Success) {throw std::runtime_error("Invalid innovation covariance");}
    const Eigen::MatrixXd K = innovation_solver.solve(CP).transpose();
    if (!K.allFinite()) {throw std::runtime_error("Invalid observer gain");}
    const Eigen::VectorXd dx = K * innovation;
    state.v += dx.segment<3>(0);
    state.eta += dx.segment<3>(3);
    for (int i = 0; i < N; ++i) { state.y_landmarks[i] += dx.segment<3>(6 + 3 * i);}
    state.P_cov = P - K * CP;
    state.P_cov = 0.5 * (state.P_cov + state.P_cov.transpose());
    removeInvalidLandmarks();
}
