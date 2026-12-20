#pragma once
#include <opencv2/opencv.hpp>
#include <Eigen/Dense>
#include <vector>
#include <unordered_map>
#include <deque>
#include <limits>
#include "MonocularTrackerConfig.h"
#include "dataset/EurocTypes.h"
struct TrackedLandmark {
    int id;
    cv::Point2f px_left;
    Eigen::Vector3d bearing_C_rect;
};
struct TrackerOutput {
    std::vector<TrackedLandmark> landmarks;
};
struct Feature {
    enum Status { CANDIDATE, ACTIVE } status;
    int id;
    cv::Point2f px_left;
    Eigen::Vector3d bearing_C_rect;
    int lifetime;
    bool has_bearing;
    float detector_response = 0.0f;
    float last_fb_error = std::numeric_limits<float>::quiet_NaN();
    bool has_fb_error = false;
};
class MonocularTracker {
public:
    MonocularTracker();
    bool loadConfig(const std::string& config_file_path);
    void setCameraParams(const cv::Mat& K_l, const cv::Mat& D_l,
                         const Eigen::Matrix4d& T_body_left,
                         const cv::Size& img_size);
    TrackerOutput processMonocular(const cv::Mat& img_left, double timestamp);
    const cv::Mat& rectifiedImage() const { return cur_left_; }
    void setIMUBuffer(const std::deque<IMUMeasurement>& buffer) { imu_buffer_ = buffer; }
private:
    void manageActiveSetSelective();
    void detectNewFeatures(int max_to_add = -1);
    void trackFeaturesTemporal();
    void updateMonocularBearings();
    void removeLandmarksTooClose();
    void activateCandidatesWithBearings();
    void integrateGyroBuffer(const std::deque<IMUMeasurement>& imu_buffer,
                             double t_prev, double t_curr);
    std::vector<cv::Point2f> predictPixelsFromIMU(const std::vector<cv::Point2f>& prev_pts) const;
    std::vector<TrackedLandmark> collectActiveLandmarks() const;
    Eigen::Matrix3d R_cam_prev_to_cur_rect_ = Eigen::Matrix3d::Identity();
    double prev_frame_timestamp_ = 0.0;
    std::deque<IMUMeasurement> imu_buffer_;
    MonocularTrackerConfig config_;
    cv::Mat cur_left_;
    cv::Mat prev_left_;
    std::unordered_map<int, Feature> features_;
    int next_feature_id_;
    Eigen::Matrix4d T_body_left_;
    cv::Mat map_l1_, map_l2_;
    Eigen::Matrix3d P_l_K_;
    Eigen::Matrix3d P_l_K_inv_;
    Eigen::Matrix3d R_rect_to_physical_;
    bool low_feature_mode_active_ = false;
    int current_klt_win_size_ = -1;
};
