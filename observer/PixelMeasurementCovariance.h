#pragma once
#include <Eigen/Dense>
#include <cmath>
#include <stdexcept>
namespace pixel_measurement {
struct BearingLinearization {
    Eigen::Vector3d bearing;
    Eigen::Matrix<double, 3, 2> jacobian;
};
inline BearingLinearization linearizeBearing(
    const Eigen::Matrix3d& K,
    const Eigen::Vector2d& pixel) {
    if (!K.allFinite() || !pixel.allFinite()) {
        throw std::runtime_error("Non-finite camera matrix or pixel");
    }
    const Eigen::FullPivLU<Eigen::Matrix3d> solver(K);
    if (!solver.isInvertible()) {
        throw std::runtime_error("Camera matrix is singular");
    }
    const Eigen::Vector3d z(pixel.x(), pixel.y(), 1.0);
    const Eigen::Vector3d ray = solver.solve(z);
    const double ray_norm = ray.norm();
    if (!ray.allFinite() || !std::isfinite(ray_norm) || ray_norm <= 1e-12) {
        throw std::runtime_error("Invalid camera ray");
    }
    Eigen::Matrix<double, 3, 2> pixel_directions;
    pixel_directions << 1.0, 0.0,
                        0.0, 1.0,
                        0.0, 0.0;
    const Eigen::Matrix<double, 3, 2> D = solver.solve(pixel_directions);
    const Eigen::Vector3d bearing = ray / ray_norm;
    const Eigen::Matrix<double, 3, 2> jacobian =
        (Eigen::Matrix3d::Identity() - bearing * bearing.transpose()) * D / ray_norm;
    if (!bearing.allFinite() || !jacobian.allFinite()) {
        throw std::runtime_error("Invalid bearing linearization");
    }
    return {bearing, jacobian};
}
inline Eigen::Matrix<double, 3, 2> residualJacobian(
    const Eigen::Vector3d& bearing_camera,
    const Eigen::Matrix<double, 3, 2>& bearing_jacobian,
    const Eigen::Matrix3d& R_BC,
    const Eigen::Vector3d& landmark_body,
    const Eigen::Vector3d& camera_position_body) {
    const Eigen::Vector3d beta = R_BC * bearing_camera;
    const Eigen::Vector3d s = landmark_body - camera_position_body;
    const Eigen::Matrix3d H = beta * s.transpose() + beta.dot(s) * Eigen::Matrix3d::Identity();
    return H * R_BC * bearing_jacobian;
}
inline Eigen::Matrix3d covariance(
    const Eigen::Matrix<double, 3, 2>& residual_jacobian,
    const double pixel_noise_std,
    const double covariance_floor) {
    if (!std::isfinite(pixel_noise_std) || pixel_noise_std <= 0.0 ||
        !std::isfinite(covariance_floor) || covariance_floor <= 0.0) {
        throw std::runtime_error("Invalid pixel covariance parameters");
    }
    Eigen::Matrix3d result = pixel_noise_std * pixel_noise_std * residual_jacobian * residual_jacobian.transpose();
    result.diagonal().array() += covariance_floor;
    return 0.5 * (result + result.transpose());
}
}
