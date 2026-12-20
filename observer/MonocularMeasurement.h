#pragma once
#include <Eigen/Core>
struct MonocularMeasurement {
    int id = -1;
    Eigen::Vector2d pixel = Eigen::Vector2d::Zero();
    Eigen::Vector3d bearing_C = Eigen::Vector3d::UnitZ();
};
