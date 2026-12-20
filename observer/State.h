#pragma once
#include <Eigen/Core>
#include <Eigen/Geometry>
#include <vector>
#include <Eigen/StdVector>
class State {
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    Eigen::Matrix3d R;
    Eigen::Vector3d p;
    Eigen::Vector3d v;
    Eigen::Vector3d eta;
    std::vector<Eigen::Vector3d, Eigen::aligned_allocator<Eigen::Vector3d>> y_landmarks;
    std::vector<int> landmark_ids;
    Eigen::MatrixXd P_cov;
    State() {
        R.setIdentity();
        p.setZero();
        v.setZero();
        eta.setZero();
    }
};
